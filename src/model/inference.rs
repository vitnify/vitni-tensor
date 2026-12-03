//! High-level inference driver: load → forward N steps → bind output
//! into an ExCert.
//!
//! Mirrors `the reference`'s cert format exactly so software-computed
//! certs (host tests) and runtime-issued certs (the host runtime)
//! produce identical binding digests for the same inputs/outputs.

use super::{
    config::Config,
    forward::{self, RunState},
    weights::Weights,
};
use crate::{
    cert::{Cert, CertBuilder, CertSink},
    error::Result,
    storage::Storage,
    tensor::Tensor,
};
use alloc::{format, string::String, vec::Vec};

/// Inference request: the inputs the cert will bind to.
pub struct Request<'a> {
    /// Model architecture identifier — short string id like
    /// `"stories15M-llama2c"`. Doesn't change per inference; binds the
    /// cert to a specific model family.
    pub model_id: &'a str,
    /// Initial token IDs (the prompt). For the cert we include the
    /// prompt bytes themselves (small).
    pub prompt_tokens: &'a [u32],
    /// Number of NEW tokens to generate beyond the prompt.
    pub n_new_tokens: usize,
}

/// Inference output: generated tokens plus the cert binding them to
/// the inputs.
pub struct Outcome {
    /// All tokens generated (the new ones — does NOT include the prompt).
    pub generated_tokens: Vec<u32>,
    /// Execution certificate.
    pub cert: Cert,
}

/// Canonical architecture string used as the `arch_hash` input.
/// Format matches `the reference`'s `Config::arch_string`.
pub fn arch_string(cfg: &Config) -> String {
    format!(
        "llama2c:dim={},hidden={},layers={},heads={},kv_heads={},vocab={},seq={},shared={}",
        cfg.dim,
        cfg.hidden_dim,
        cfg.n_layers,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.vocab_size,
        cfg.seq_len,
        cfg.shared_weights,
    )
}

/// Run a full prompt+generate cycle and emit an ExCert.
///
/// Cert fields (matching `the reference`):
///
///   inputs:
///     - model_id        (utf-8 bytes)
///     - weights_hash    (32 bytes, BLAKE3 of the full weights blob)
///     - arch_hash       (32 bytes, BLAKE3 of `arch_string(cfg)`)
///     - prompt_tokens   (4 × len bytes, U32 LE token IDs)
///     - n_new_tokens    (4 bytes, U32 LE)
///
///   outputs:
///     - output_tokens   (4 × len bytes, U32 LE generated token IDs)
///     - output_tokens_hash (32 bytes, BLAKE3 of output_tokens for
///                          quick digest comparison without unpacking)
///
/// Note: `weights_hash` is required from the caller, not computed
/// here, because the framework only sees the parsed `Weights` views,
/// not the original blob. The caller (which loaded the blob from
/// disk / CAS / include_bytes!) is the right place to compute it.
pub fn run(
    cfg: &Config,
    weights: &Weights,
    weights_blob_hash: &[u8; 32],
    req: &Request,
) -> Result<Outcome> {
    run_with_sink(
        cfg,
        weights,
        weights_blob_hash,
        req,
        &mut crate::cert::NullSink,
        0,
    )
    .map(|(outcome, _id)| outcome)
    .map_err(|e| match e {
        RunError::Inference(e) => e,
        RunError::Sink(_) => unreachable!("NullSink is infallible"),
    })
}

/// Inference + ExCert with runtime submission.
///
/// Identical to `run` except every cert declaration is also replayed
/// into `sink`. On the host runtime with a `RuntimeSink`, this issues a real
/// kernel cert; the returned software `Cert.digest` equals the
/// kernel-issued digest by construction.
///
/// Returns `(Outcome, substrate_cert_id)` on success; the second value
/// is whatever the sink's `on_finalize` returned (0 for `NullSink`,
/// the real kernel cert id for `RuntimeSink`).
pub fn run_with_sink<S: CertSink>(
    cfg: &Config,
    weights: &Weights,
    weights_blob_hash: &[u8; 32],
    req: &Request,
    sink: &mut S,
    tier: u8,
) -> core::result::Result<(Outcome, u64), RunError<S::Error>> {
    // ---- collect inputs into the cert ----
    let mut builder = CertBuilder::new();
    builder.declare_input("model_id", req.model_id.as_bytes());
    builder.declare_input("weights_hash", weights_blob_hash);

    let arch_str = arch_string(cfg);
    let arch_hash = *::blake3::hash(arch_str.as_bytes()).as_bytes();
    builder.declare_input("arch_hash", &arch_hash);

    let prompt_bytes = u32_slice_to_le_bytes(req.prompt_tokens);
    builder.declare_input("prompt_tokens", &prompt_bytes);

    let n_new_bytes = (req.n_new_tokens as u32).to_le_bytes();
    builder.declare_input("n_new_tokens", &n_new_bytes);

    // ---- run the inference ----
    let mut state = RunState::new(cfg);
    let generated = generate_greedy(cfg, req, OutputRule::FromFirst, |cur, pos| {
        forward::step(cfg, weights, &mut state, cur, pos)
    })
    .map_err(RunError::Inference)?;

    // ---- bind outputs ----
    let output_bytes = u32_slice_to_le_bytes(&generated);
    let output_hash = *::blake3::hash(&output_bytes).as_bytes();
    builder.declare_output("output_tokens", &output_bytes);
    builder.declare_output("output_tokens_hash", &output_hash);

    // Finalize: replays every declaration into the sink, then computes
    // the software digest. On the host runtime the sink issues the real kernel
    // cert here; the digest the kernel computes equals the one we
    // return because both bind the same length-prefixed pairs.
    let (cert, cert_id) = builder
        .finalize_with_sink(sink, tier)
        .map_err(RunError::Sink)?;

    Ok((
        Outcome {
            generated_tokens: generated,
            cert,
        },
        cert_id,
    ))
}

/// Composite error from `run_with_sink`: either the inference itself
/// failed (shape mismatch, op error) or the sink rejected a call.
#[derive(Debug)]
pub enum RunError<S> {
    /// Forward pass / tensor op failure.
    Inference(crate::error::Error),
    /// Runtime sink rejected a call (e.g. `the runtime's cert syscall` failed).
    Sink(S),
}

fn u32_slice_to_le_bytes(ts: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ts.len() * 4);
    for &t in ts {
        out.extend_from_slice(&t.to_le_bytes());
    }
    out
}

fn argmax_u32(t: &Tensor) -> u32 {
    let Storage::Cpu(s) = t.storage() else {
        panic!("argmax tensor not on CPU");
    };
    u32::from_le_bytes(s.as_bytes()[..4].try_into().unwrap())
}

// ============================================================================
// Quantized inference — parallel to `run` / `run_with_sink` but takes a
// `QuantizedWeights` (from a parsed GGUF) and dispatches into
// `forward_quantized::step` which routes projections through
// `linear_q4_0` instead of plain f32 matmul.
//
// Cert binding is identical to the F32 path so a runtime-issued
// receipt for a Q4_0 run can be cross-verified against a reference
// implementation that dequantizes the same GGUF and runs the F32
// forward — the inputs/outputs hash the same byte sequences.
// ============================================================================

use super::forward_quantized;
use super::quant_weights::QuantizedWeights;

/// Run a full prompt+generate cycle on Q4_0 / Q8_0 / mixed-dtype
/// quantized weights and emit an ExCert. CPU-only convenience
/// wrapper around `run_quantized_with_sink` with `NullSink`.
pub fn run_quantized(
    cfg: &Config,
    weights: &QuantizedWeights<'_>,
    weights_blob_hash: &[u8; 32],
    req: &Request,
) -> Result<Outcome> {
    run_quantized_with_sink(
        cfg,
        weights,
        weights_blob_hash,
        req,
        &mut crate::cert::NullSink,
        0,
    )
    .map(|(o, _)| o)
    .map_err(|e| match e {
        RunError::Inference(e) => e,
        RunError::Sink(_) => unreachable!("NullSink is infallible"),
    })
}

/// Quantized inference + runtime-issued ExCert.
///
/// Bound to the SAME cert input/output schema as `run_with_sink`:
/// model_id, weights_hash, arch_hash, prompt_tokens, n_new_tokens →
/// output_tokens, output_tokens_hash. A verifier with the GGUF
/// blob can recompute weights_hash + arch_hash and recheck the cert
/// against a reference implementation (llama.cpp, etc.) — the
/// digests must match because both sides bind the same bytes.
pub fn run_quantized_with_sink<S: CertSink>(
    cfg: &Config,
    weights: &QuantizedWeights<'_>,
    weights_blob_hash: &[u8; 32],
    req: &Request,
    sink: &mut S,
    tier: u8,
) -> core::result::Result<(Outcome, u64), RunError<S::Error>> {
    let mut state = RunState::new(cfg);
    run_quantized_with_forward(cfg, weights_blob_hash, req, sink, tier, move |cur, pos| {
        forward_quantized::step(cfg, weights, &mut state, cur, pos)
    })
}

/// Regime-3 CPU reference: the same forward, but the k-quant linears use the
/// integer-activation + running-sum path. UNPUBLISHED regime — this exists so a
/// regime-3 GPU backend can be validated against a CPU cert computed the same way.
/// It does not change `run_quantized` (the shipped regime) or the bound REGIME string;
/// shipping regime-3 (the REGIME-string + anchor change) is a separate re-anchor step.
pub fn run_quantized_regime3(
    cfg: &Config,
    weights: &QuantizedWeights<'_>,
    weights_blob_hash: &[u8; 32],
    req: &Request,
) -> Result<Outcome> {
    let mut state = RunState::new(cfg);
    state.set_regime(3);
    run_quantized_with_forward(cfg, weights_blob_hash, req, &mut crate::cert::NullSink, 0, move |cur, pos| {
        forward_quantized::step(cfg, weights, &mut state, cur, pos)
    })
    .map(|(o, _)| o)
    .map_err(|e| match e {
        RunError::Inference(e) => e,
        RunError::Sink(_) => unreachable!("NullSink is infallible"),
    })
}

/// The cert-issuing generation loop, parameterized on the per-step forward.
///
/// The CPU path (`run_quantized_with_sink`) passes `forward_quantized::step`; a
/// GPU backend (a separate host crate — the `no_std` engine can't link Metal or
/// CUDA) passes its own step producing the same logits, so the certificate is
/// **identical** (it binds inputs + output tokens, both backend-independent).
/// `forward(token, pos)` returns the logits for `token` at that position; the
/// KV-cache state belongs to the closure.
pub fn run_quantized_with_forward<S, F>(
    cfg: &Config,
    weights_blob_hash: &[u8; 32],
    req: &Request,
    sink: &mut S,
    tier: u8,
    forward: F,
) -> core::result::Result<(Outcome, u64), RunError<S::Error>>
where
    S: CertSink,
    F: FnMut(u32, usize) -> crate::error::Result<Tensor>,
{
    run_forward_with_rule(cfg, weights_blob_hash, req, sink, tier, OutputRule::FromFirst, forward)
}

/// Re-run a receipt issued under `vitni-regime-2`, for verification only.
///
/// That regime left the first generated token out of `output_tokens` and recorded the
/// `n_new_tokens` after it. This reproduces those tokens and that digest exactly, bound to
/// the old regime name. `Outcome::cert.digest` is the regime-2 digest, and
/// `compute_digest_v1` over the same cert gives the matching v1 digest. Do not issue new
/// receipts with it: the first token is not committed.
pub fn run_quantized_legacy_regime2(
    cfg: &Config,
    weights: &QuantizedWeights<'_>,
    weights_blob_hash: &[u8; 32],
    req: &Request,
) -> Result<Outcome> {
    let mut state = RunState::new(cfg);
    let r = run_forward_with_rule(
        cfg, weights_blob_hash, req, &mut crate::cert::NullSink, 0, OutputRule::LegacySkipFirst,
        move |cur, pos| forward_quantized::step(cfg, weights, &mut state, cur, pos),
    );
    let (mut out, _) = r.map_err(|e| match e {
        RunError::Inference(e) => e,
        RunError::Sink(_) => unreachable!("NullSink is infallible"),
    })?;
    bind_legacy_regime2(&mut out.cert);
    Ok(out)
}

fn bind_legacy_regime2(cert: &mut Cert) {
    cert.digest = crate::cert::builder::compute_digest_for_regime(
        crate::cert::builder::LEGACY_REGIME_2,
        &cert.inputs, &cert.outputs, &cert.ops, &cert.activations, &cert.interventions,
    );
}

/// Which generated tokens a receipt records.
#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputRule {
    /// Current: every generated token, starting with the one predicted by the last
    /// prompt token.
    FromFirst,
    /// `vitni-regime-2` and earlier: skips that first token.
    LegacySkipFirst,
}

/// The one greedy loop behind every per-token driver.
fn generate_greedy<F>(cfg: &Config, req: &Request, rule: OutputRule, mut forward: F) -> Result<Vec<u32>>
where
    F: FnMut(u32, usize) -> Result<Tensor>,
{
    let prompt_len = req.prompt_tokens.len();
    let n = req.n_new_tokens;
    check_lengths(cfg, req)?;
    // The last prompt position already predicts new token 1, so n new tokens need
    // prompt_len + n - 1 steps. n = 0 still runs the whole prompt, as prefill does.
    let (steps, first_recorded) = match rule {
        OutputRule::FromFirst => (prompt_len + n.max(1) - 1, prompt_len - 1),
        OutputRule::LegacySkipFirst => (prompt_len + n, prompt_len),
    };
    let mut generated = Vec::with_capacity(n);
    let mut cur = req.prompt_tokens[0];
    for pos in 0..steps {
        let picked = argmax_u32(&forward(cur, pos)?.argmax_last_dim()?);
        if pos >= first_recorded && generated.len() < n {
            generated.push(picked);
        }
        cur = if pos + 1 < prompt_len { req.prompt_tokens[pos + 1] } else { picked };
    }
    Ok(generated)
}

fn check_lengths(cfg: &Config, req: &Request) -> Result<()> {
    if req.prompt_tokens.is_empty() {
        return Err(crate::error::Error::InvalidShape("prompt_tokens must not be empty"));
    }
    if req.prompt_tokens.len() + req.n_new_tokens > cfg.seq_len {
        return Err(crate::error::Error::InvalidShape("prompt + n_new_tokens exceeds seq_len"));
    }
    Ok(())
}

fn run_forward_with_rule<S, F>(
    cfg: &Config,
    weights_blob_hash: &[u8; 32],
    req: &Request,
    sink: &mut S,
    tier: u8,
    rule: OutputRule,
    forward: F,
) -> core::result::Result<(Outcome, u64), RunError<S::Error>>
where
    S: CertSink,
    F: FnMut(u32, usize) -> crate::error::Result<Tensor>,
{
    let mut builder = CertBuilder::new();
    builder.declare_input("model_id", req.model_id.as_bytes());
    builder.declare_input("weights_hash", weights_blob_hash);

    let arch_str = arch_string(cfg);
    let arch_hash = *::blake3::hash(arch_str.as_bytes()).as_bytes();
    builder.declare_input("arch_hash", &arch_hash);

    let prompt_bytes = u32_slice_to_le_bytes(req.prompt_tokens);
    builder.declare_input("prompt_tokens", &prompt_bytes);

    let n_new_bytes = (req.n_new_tokens as u32).to_le_bytes();
    builder.declare_input("n_new_tokens", &n_new_bytes);

    let generated = generate_greedy(cfg, req, rule, forward).map_err(RunError::Inference)?;

    let output_bytes = u32_slice_to_le_bytes(&generated);
    let output_hash = *::blake3::hash(&output_bytes).as_bytes();
    builder.declare_output("output_tokens", &output_bytes);
    builder.declare_output("output_tokens_hash", &output_hash);

    let (cert, cert_id) = builder
        .finalize_with_sink(sink, tier)
        .map_err(RunError::Sink)?;

    Ok((Outcome { generated_tokens: generated, cert }, cert_id))
}

/// Like `run_quantized_with_forward`, but the prompt is processed as a BATCH (prefill) in a
/// single `prefill` call instead of token-by-token, then generation proceeds per token via
/// `decode`. `prefill(prompt_tokens)` must prime the KV cache for positions `0..P-1` and
/// return the logits at the LAST prompt position; `decode(token, pos)` returns the logits for
/// `token` at `pos`. The certificate is byte-identical to the per-token path whenever the
/// batched prefill primes the cache and the last-position logits bit-identically — batching is
/// a pure throughput optimization (tensor cores / dp4a GEMM win at N>1), transparent to the cert.
pub fn run_quantized_with_prefill<S, PF, DF>(
    cfg: &Config,
    weights_blob_hash: &[u8; 32],
    req: &Request,
    sink: &mut S,
    tier: u8,
    mut prefill: PF,
    mut decode: DF,
) -> core::result::Result<(Outcome, u64), RunError<S::Error>>
where
    S: CertSink,
    PF: FnMut(&[u32]) -> crate::error::Result<Tensor>,
    DF: FnMut(u32, usize) -> crate::error::Result<Tensor>,
{
    let mut builder = CertBuilder::new();
    builder.declare_input("model_id", req.model_id.as_bytes());
    builder.declare_input("weights_hash", weights_blob_hash);
    let arch_str = arch_string(cfg);
    let arch_hash = *::blake3::hash(arch_str.as_bytes()).as_bytes();
    builder.declare_input("arch_hash", &arch_hash);
    let prompt_bytes = u32_slice_to_le_bytes(req.prompt_tokens);
    builder.declare_input("prompt_tokens", &prompt_bytes);
    let n_new_bytes = (req.n_new_tokens as u32).to_le_bytes();
    builder.declare_input("n_new_tokens", &n_new_bytes);

    check_lengths(cfg, req).map_err(RunError::Inference)?;
    let prompt_len = req.prompt_tokens.len();

    // Prefill primes the cache for 0..P-1 and returns the logits at P-1, whose argmax is
    // new token 1. It is recorded, exactly as in the per-token loop.
    let last_prompt = prefill(req.prompt_tokens).map_err(RunError::Inference)?;
    let mut cur = argmax_u32(&last_prompt.argmax_last_dim().map_err(RunError::Inference)?);
    let mut generated: Vec<u32> = Vec::with_capacity(req.n_new_tokens);
    if req.n_new_tokens > 0 {
        generated.push(cur);
    }
    for i in 1..req.n_new_tokens {
        let logits = decode(cur, prompt_len + i - 1).map_err(RunError::Inference)?;
        cur = argmax_u32(&logits.argmax_last_dim().map_err(RunError::Inference)?);
        generated.push(cur);
    }

    let output_bytes = u32_slice_to_le_bytes(&generated);
    let output_hash = *::blake3::hash(&output_bytes).as_bytes();
    builder.declare_output("output_tokens", &output_bytes);
    builder.declare_output("output_tokens_hash", &output_hash);
    let (cert, cert_id) = builder.finalize_with_sink(sink, tier).map_err(RunError::Sink)?;
    Ok((Outcome { generated_tokens: generated, cert }, cert_id))
}

#[cfg(test)]
mod regime3_tests {
    use super::{run_quantized, run_quantized_regime3, run_quantized_with_prefill, Request};
    use crate::model::config::Config;
    use crate::model::forward::RunState;
    use crate::model::forward_quantized;
    use crate::model::gguf::GgufFile;
    use crate::model::quant_weights::QuantizedWeights;

    /// The prefill driver (prompt processed as a batch) yields a certificate byte-identical to
    /// the per-token path. Here `prefill` is a simple loop over the SAME RunState — proving the
    /// driver itself is cert-transparent; a real batched GPU prefill plugs into the same seam.
    #[test]
    #[ignore = "needs a Q4_K model; set VITNI_GGUF"]
    fn prefill_driver_matches_per_token() {
        let path = std::env::var("VITNI_GGUF").expect("set VITNI_GGUF");
        let blob = std::fs::read(&path).expect("read gguf");
        let hash = *blake3::hash(&blob).as_bytes();
        let gguf = GgufFile::parse(&blob).unwrap();
        let cfg = Config::from_gguf(&gguf).unwrap();
        let w = QuantizedWeights::from_gguf(&gguf, &cfg).unwrap();
        let prompt: std::vec::Vec<u32> = std::vec![1, 9038, 2501, 263, 931, 29892, 14332, 2983];
        let req = Request { model_id: "prefill-check", prompt_tokens: &prompt, n_new_tokens: 8 };

        let per_token = run_quantized(&cfg, &w, &hash, &req).unwrap();

        let state = core::cell::RefCell::new(RunState::new(&cfg));
        let (batched, _) = run_quantized_with_prefill(
            &cfg, &hash, &req, &mut crate::cert::NullSink, 0,
            |prompt| {
                let mut st = state.borrow_mut();
                let mut last = forward_quantized::step(&cfg, &w, &mut st, prompt[0], 0)?;
                for pos in 1..prompt.len() { last = forward_quantized::step(&cfg, &w, &mut st, prompt[pos], pos)?; }
                Ok(last)
            },
            |tok, pos| forward_quantized::step(&cfg, &w, &mut state.borrow_mut(), tok, pos),
        ).unwrap();

        assert_eq!(per_token.generated_tokens, batched.generated_tokens, "prefill-driver tokens != per-token");
        assert_eq!(per_token.cert.digest, batched.cert.digest, "prefill-driver cert != per-token cert");
        std::eprintln!("PASS: prefill driver cert == per-token cert, bit-for-bit");
    }

    /// End-to-end forward integration: the regime-3 forward RUNS, is deterministic, and
    /// produces a DIFFERENT certificate than regime-2 (because the k-quant linears use the
    /// integer + running-sum path). Run with a Q4_K model: VITNI_GGUF=/path cargo test
    /// --release -- --ignored --nocapture regime3_forward_runs_and_differs
    #[test]
    #[ignore = "needs a Q4_K model; set VITNI_GGUF"]
    fn regime3_forward_runs_and_differs() {
        let path = std::env::var("VITNI_GGUF").expect("set VITNI_GGUF");
        let blob = std::fs::read(&path).expect("read gguf");
        let hash = *blake3::hash(&blob).as_bytes();
        let gguf = GgufFile::parse(&blob).unwrap();
        let cfg = Config::from_gguf(&gguf).unwrap();
        let w = QuantizedWeights::from_gguf(&gguf, &cfg).unwrap();
        let prompt: std::vec::Vec<u32> = std::vec![1, 9038, 2501, 263, 931, 29892];
        let req = Request { model_id: "regime3-check", prompt_tokens: &prompt, n_new_tokens: 8 };

        // End-to-end cert: regime-3 runs and is deterministic. (The cert binds generated
        // TOKENS, so it may or may not differ from regime-2 — integer activation is lossy
        // but close, and on a small model the argmax need not flip. So engagement is checked
        // at the LOGITS level below, not via the cert.)
        let r3a = run_quantized_regime3(&cfg, &w, &hash, &req).unwrap();
        let r3b = run_quantized_regime3(&cfg, &w, &hash, &req).unwrap();
        assert_eq!(r3a.cert.digest, r3b.cert.digest, "regime-3 forward is not deterministic (cert)");
        assert_eq!(r3a.generated_tokens, r3b.generated_tokens, "regime-3 tokens not deterministic");

        // Engagement + determinism at the logits level: a regime-3 step must DIFFER from a
        // regime-2 step (the integer linears are actually used) and be reproducible.
        use crate::model::forward::RunState;
        use crate::model::forward_quantized;
        let bits = |t: &crate::Tensor| -> std::vec::Vec<u32> {
            let b = t.storage_cpu_bytes().unwrap();
            (0..b.len() / 4).map(|i| u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]])).collect()
        };
        let mut s2 = RunState::new(&cfg);
        let mut s3 = RunState::new(&cfg); s3.set_regime(3);
        let mut s3b = RunState::new(&cfg); s3b.set_regime(3);
        let l2 = bits(&forward_quantized::step(&cfg, &w, &mut s2, prompt[0], 0).unwrap());
        let l3 = bits(&forward_quantized::step(&cfg, &w, &mut s3, prompt[0], 0).unwrap());
        let l3b = bits(&forward_quantized::step(&cfg, &w, &mut s3b, prompt[0], 0).unwrap());
        let diffs = (0..l2.len()).filter(|&i| l2[i] != l3[i]).count();
        std::eprintln!("regime-3 logits: {}/{} differ from regime-2; deterministic={}", diffs, l2.len(), l3 == l3b);
        assert_eq!(l3, l3b, "regime-3 step not deterministic (logits)");
        assert!(diffs > 0, "regime-3 logits == regime-2 — the integer linears are NOT engaged");
        std::eprintln!("PASS: regime-3 forward runs, deterministic, and the integer linears are engaged");
    }
}

/// Model-free tests of which tokens a receipt commits. The stand-in model predicts
/// `token + 1`, so prompt [5, 6] must generate 7, 8, 9, ...
#[cfg(test)]
mod output_rule_tests {
    use super::*;
    use crate::cert::NullSink;
    use crate::shape::Shape;

    fn cfg() -> Config {
        Config {
            dim: 8, hidden_dim: 16, n_layers: 1, n_heads: 2, n_kv_heads: 2,
            vocab_size: 32, seq_len: 16, shared_weights: true,
        }
    }
    fn next(tok: u32, _pos: usize) -> Result<Tensor> {
        let mut v = alloc::vec![0f32; 32];
        v[(tok as usize + 1) % 32] = 1.0;
        Tensor::from_f32(v, Shape::new(&[32])?)
    }
    fn req(n: usize) -> Request<'static> {
        Request { model_id: "t", prompt_tokens: &[5, 6], n_new_tokens: n }
    }
    fn per_token(n: usize) -> Outcome {
        run_quantized_with_forward(&cfg(), &[0; 32], &req(n), &mut NullSink, 0, next).unwrap().0
    }

    #[test]
    fn one_token_answer_is_the_one_recorded() {
        let o = per_token(1);
        assert_eq!(o.generated_tokens, [7]);
        assert_eq!(o.cert.output("output_tokens"), Some(&7u32.to_le_bytes()[..]));
    }

    #[test]
    fn records_every_token_from_the_first() {
        assert_eq!(per_token(3).generated_tokens, [7, 8, 9]);
        assert!(per_token(0).generated_tokens.is_empty());
    }

    #[test]
    fn single_token_prompt_records_first() {
        let r = Request { model_id: "t", prompt_tokens: &[5], n_new_tokens: 2 };
        let o = run_quantized_with_forward(&cfg(), &[0; 32], &r, &mut NullSink, 0, next).unwrap().0;
        assert_eq!(o.generated_tokens, [6, 7]);
    }

    #[test]
    fn prefill_matches_per_token() {
        for n in 0..5 {
            let mut positions = Vec::new();
            let (p, _) = run_quantized_with_prefill(
                &cfg(), &[0; 32], &req(n), &mut NullSink, 0,
                |prompt| next(*prompt.last().unwrap(), prompt.len() - 1),
                |t, pos| { positions.push(pos); next(t, pos) },
            ).unwrap();
            let s = per_token(n);
            assert_eq!(p.generated_tokens, s.generated_tokens);
            assert_eq!(p.cert.digest, s.cert.digest);
            assert_eq!(positions, (2..2 + n.saturating_sub(1)).collect::<Vec<_>>());
        }
    }

    #[test]
    fn legacy_rule_skips_first_and_differs() {
        let (mut old, _) = run_forward_with_rule(
            &cfg(), &[0; 32], &req(2), &mut NullSink, 0, OutputRule::LegacySkipFirst, next,
        ).unwrap();
        bind_legacy_regime2(&mut old.cert);
        assert_eq!(old.generated_tokens, [8, 9]);
        assert_ne!(old.cert.digest, per_token(2).cert.digest);
    }

    #[test]
    fn length_limits_unchanged() {
        let run = |p: &[u32], n| {
            let r = Request { model_id: "t", prompt_tokens: p, n_new_tokens: n };
            run_quantized_with_forward(&cfg(), &[0; 32], &r, &mut NullSink, 0, next).is_ok()
        };
        assert!(run(&[5, 6], 14));
        assert!(!run(&[5, 6], 15));
        assert!(!run(&[], 1));
    }
}
