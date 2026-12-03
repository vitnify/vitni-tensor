//! vitni-receipt — emit a `vitnify-receipt v2` model-computation digest for a run.
//!
//! Given a GGUF model and a prompt (comma-separated token IDs), run the deterministic
//! engine and print, as JSON, the generated tokens and the model-computation digest.
//! The vitnify SDK calls this and records the digest into the run's `llm_call` event,
//! so the signed execution receipt binds what the model actually computed.
//!
//! Usage: vitni-receipt --gguf PATH --prompt "1,9038,2501" [--n 16] [--regime R]
extern crate alloc;
use vitni_tensor::cert::builder::{LEGACY_REGIME_2, REGIME};
use vitni_tensor::model::{config::Config, gguf::GgufFile, inference, quant_weights::QuantizedWeights};

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{:02x}", x)).collect()
}

fn arg(flag: &str) -> Option<String> {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == flag).and_then(|i| a.get(i + 1)).cloned()
}

fn main() {
    let path = arg("--gguf").expect("usage: --gguf PATH --prompt \"1,2,3\" [--n 16]");
    let prompt: Vec<u32> = arg("--prompt")
        .expect("--prompt \"comma,separated,token,ids\"")
        .split(',')
        .map(|s| s.trim().parse().expect("token ids must be integers"))
        .collect();
    let n: usize = arg("--n").unwrap_or_else(|| "16".to_string()).parse().expect("--n integer");

    let blob = std::fs::read(&path).expect("read gguf");
    let weights_hash = *blake3::hash(&blob).as_bytes();
    let gguf = GgufFile::parse(&blob).expect("parse gguf");
    let cfg = Config::from_gguf(&gguf).expect("config from gguf");
    let weights = QuantizedWeights::from_gguf(&gguf, &cfg).expect("weights from gguf");

    let model_id = arg("--model-id").unwrap_or_else(|| "vitni-receipt".to_string());
    let req = inference::Request { model_id: &model_id, prompt_tokens: &prompt, n_new_tokens: n };
    // `--regime vitni-regime-2` re-runs an old receipt so it can be checked. Anything
    // unrecognised is an error: never answer under a different regime than was asked for.
    let regime = arg("--regime").unwrap_or_else(|| REGIME.to_string());
    let a = match regime.as_str() {
        REGIME => inference::run_quantized(&cfg, &weights, &weights_hash, &req),
        LEGACY_REGIME_2 => inference::run_quantized_legacy_regime2(&cfg, &weights, &weights_hash, &req),
        other => {
            eprintln!("unsupported --regime {other} (supported: {REGIME}, {LEGACY_REGIME_2})");
            std::process::exit(2);
        }
    }
    .expect("run");

    // The shipped `model_digest` is v2 (binds the numerical REGIME). The frozen v1
    // digest for the same run is emitted too, so a pre-regime (v1) receipt stays
    // reproducible and the two are never confused.
    let c = &a.cert;
    let digest_v1 = vitni_tensor::cert::builder::compute_digest_v1(
        &c.inputs, &c.outputs, &c.ops, &c.activations, &c.interventions);

    let toks: Vec<String> = a.generated_tokens.iter().map(|t| t.to_string()).collect();
    println!(
        "{{\"model_digest\":\"{}\",\"regime\":\"{}\",\"model_digest_v1\":\"{}\",\"weights_hash\":\"{}\",\"tokens\":[{}]}}",
        hex(&c.digest),
        regime,
        hex(&digest_v1),
        hex(&weights_hash),
        toks.join(",")
    );
}
