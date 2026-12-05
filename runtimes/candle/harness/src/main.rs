use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};
use candle_transformers::models::quantized_llama::ModelWeights as LlamaWeights;
use candle_transformers::models::quantized_qwen2::ModelWeights as Qwen2Weights;
use serde::Serialize;

#[derive(Serialize)]
struct CandleBenchOutput {
    supported: bool,
    status: String,
    diagnostic: Option<String>,
    load_ms: f64,
    ttft_ms_mean: f64,
    ttft_ms_std: f64,
    prefill_tok_per_s_mean: f64,
    prefill_tok_per_s_std: f64,
    decode_tok_per_s_mean: f64,
    decode_tok_per_s_std: f64,
    peak_rss_mib: f64,
    repeats: usize,
}

enum QuantBackend {
    Llama(LlamaWeights),
    Qwen2(Qwen2Weights),
}

impl QuantBackend {
    fn forward(&mut self, x: &Tensor, index_pos: usize) -> candle_core::Result<Tensor> {
        match self {
            Self::Llama(m) => m.forward(x, index_pos),
            Self::Qwen2(m) => m.forward(x, index_pos),
        }
    }
}

fn read_vm_hwm_mib() -> f64 {
    if let Ok(txt) = fs::read_to_string("/proc/self/status") {
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<f64>() {
                        return kb / 1024.0;
                    }
                }
            }
        }
    }
    0.0
}

fn mean_std(vals: &[f64]) -> (f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    let n = vals.len() as f64;
    let m = vals.iter().sum::<f64>() / n;
    let sd = if vals.len() > 1 {
        let v = vals.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / ((vals.len() - 1) as f64);
        v.max(0.0).sqrt()
    } else {
        0.0
    };
    (m, sd)
}

fn emit_err(status: &str, msg: &str) {
    let out = CandleBenchOutput {
        supported: false,
        status: status.to_string(),
        diagnostic: Some(msg.chars().take(320).collect()),
        load_ms: 0.0,
        ttft_ms_mean: 0.0,
        ttft_ms_std: 0.0,
        prefill_tok_per_s_mean: 0.0,
        prefill_tok_per_s_std: 0.0,
        decode_tok_per_s_mean: 0.0,
        decode_tok_per_s_std: 0.0,
        peak_rss_mib: read_vm_hwm_mib(),
        repeats: 0,
    };
    println!("{}", serde_json::to_string(&out).unwrap_or_default());
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut model_path = PathBuf::new();
    let mut prompt_tokens: usize = 128;
    let mut gen_tokens: usize = 64;
    let mut repeats: usize = 3;
    let mut threads: usize = 8;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                model_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--prompt-tokens" if i + 1 < args.len() => {
                prompt_tokens = args[i + 1].parse().unwrap_or(128).max(1);
                i += 2;
            }
            "--gen-tokens" if i + 1 < args.len() => {
                gen_tokens = args[i + 1].parse().unwrap_or(64).max(1);
                i += 2;
            }
            "--repeats" if i + 1 < args.len() => {
                repeats = args[i + 1].parse().unwrap_or(3).max(1);
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().unwrap_or(8).max(1);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let _ = rayon::ThreadPoolBuilder::new().num_threads(threads).build_global();
    let device = Device::Cpu;
    let t_load = Instant::now();
    let mut file = match fs::File::open(&model_path) {
        Ok(f) => f,
        Err(e) => {
            emit_err("runtime_error", &format!("failed to open checkpoint: {e}"));
            return;
        }
    };
    let content = match gguf_file::Content::read(&mut file) {
        Ok(c) => c,
        Err(e) => {
            emit_err("unsupported_arch", &format!("invalid gguf header: {e}"));
            return;
        }
    };
    let arch = content
        .metadata
        .get("general.architecture")
        .and_then(|v| v.to_string().ok())
        .map(|s| s.to_string())
        .unwrap_or_else(|| "llama".to_string());

    let mut backend = match arch.as_str() {
        "qwen2" => match Qwen2Weights::from_gguf(content, &mut file, &device) {
            Ok(w) => QuantBackend::Qwen2(w),
            Err(e) => {
                emit_err("unsupported_quant", &format!("qwen2 gguf load failed: {e}"));
                return;
            }
        },
        "llama" | "mistral" => match LlamaWeights::from_gguf(content, &mut file, &device) {
            Ok(w) => QuantBackend::Llama(w),
            Err(e) => {
                emit_err("unsupported_quant", &format!("llama gguf load failed: {e}"));
                return;
            }
        },
        other => {
            emit_err(
                "unsupported_arch",
                &format!("candle harness does not yet support architecture '{other}'"),
            );
            return;
        }
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let prompt_ids: Vec<u32> = (0..prompt_tokens).map(|x| ((x % 200) + 1) as u32).collect();
    let mut ttfts = Vec::with_capacity(repeats);
    let mut prefills = Vec::with_capacity(repeats);
    let mut decodes = Vec::with_capacity(repeats);

    for _ in 0..repeats {
        let input = match Tensor::new(prompt_ids.as_slice(), &device).and_then(|t| t.unsqueeze(0)) {
            Ok(t) => t,
            Err(e) => {
                emit_err("runtime_error", &format!("tensor init failed: {e}"));
                return;
            }
        };
        let t_pref = Instant::now();
        let logits = match backend.forward(&input, 0) {
            Ok(l) => l,
            Err(e) => {
                emit_err("runtime_error", &format!("prefill failed: {e}"));
                return;
            }
        };
        let pref_s = t_pref.elapsed().as_secs_f64().max(1e-6);
        ttfts.push(pref_s * 1000.0);
        prefills.push(prompt_tokens as f64 / pref_s);

        let mut next_tok: u32 = logits
            .squeeze(0)
            .and_then(|t| t.argmax(0))
            .and_then(|t| t.to_scalar::<u32>())
            .unwrap_or(1);

        let t_dec = Instant::now();
        for step in 0..gen_tokens {
            let tok_t = Tensor::new(&[next_tok], &device).unwrap().unsqueeze(0).unwrap();
            let out = match backend.forward(&tok_t, prompt_tokens + step) {
                Ok(l) => l,
                Err(e) => {
                    emit_err("runtime_error", &format!("decode failed: {e}"));
                    return;
                }
            };
            next_tok = out
                .squeeze(0)
                .and_then(|t| t.argmax(0))
                .and_then(|t| t.to_scalar::<u32>())
                .unwrap_or(1);
        }
        let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
        decodes.push(gen_tokens as f64 / dec_s);
    }

    let (ttft_m, ttft_sd) = mean_std(&ttfts);
    let (pref_m, pref_sd) = mean_std(&prefills);
    let (dec_m, dec_sd) = mean_std(&decodes);
    let out = CandleBenchOutput {
        supported: true,
        status: "supported".to_string(),
        diagnostic: None,
        load_ms,
        ttft_ms_mean: ttft_m,
        ttft_ms_std: ttft_sd,
        prefill_tok_per_s_mean: pref_m,
        prefill_tok_per_s_std: pref_sd,
        decode_tok_per_s_mean: dec_m,
        decode_tok_per_s_std: dec_sd,
        peak_rss_mib: read_vm_hwm_mib(),
        repeats,
    };
    println!("{}", serde_json::to_string(&out).unwrap_or_default());
}
