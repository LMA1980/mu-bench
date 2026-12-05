use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};
use candle_transformers::models::quantized_llama::ModelWeights as LlamaWeights;
use candle_transformers::models::quantized_qwen2::ModelWeights as Qwen2Weights;
use serde::{Deserialize, Serialize};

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
    deterministic: bool,
    greedy_token_digest: Option<String>,
}

#[derive(Deserialize)]
struct EvalDatasetRow {
    id: String,
    prompt: String,
}

#[derive(Serialize)]
struct EvalResponseRow {
    id: String,
    output: String,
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum TokKind {
    Gpt2,
    LlamaSpm,
}

struct GgufTokenizer {
    kind: TokKind,
    tokens: Vec<String>,
    tok_to_id: HashMap<String, u32>,
    merges: HashMap<(String, String), usize>,
    scores: Vec<f32>,
    bos_id: Option<u32>,
    stop_ids: HashSet<u32>,
    chat_template: Option<String>,
    byte_to_unicode: [char; 256],
    unicode_to_byte: HashMap<char, u8>,
}

impl GgufTokenizer {
    fn from_gguf(content: &gguf_file::Content) -> Option<Self> {
        let model_kind = content
            .metadata
            .get("tokenizer.ggml.model")
            .and_then(|v| v.to_string().ok())
            .map(|s| s.as_str())
            .unwrap_or("llama");
        let kind = match model_kind {
            "gpt2" => TokKind::Gpt2,
            "llama" => TokKind::LlamaSpm,
            _ => TokKind::Gpt2,
        };
        let raw_tokens = content.metadata.get("tokenizer.ggml.tokens")?.to_vec().ok()?;
        if raw_tokens.is_empty() {
            return None;
        }
        let mut tokens = Vec::with_capacity(raw_tokens.len());
        let mut tok_to_id = HashMap::with_capacity(raw_tokens.len());
        for (idx, v) in raw_tokens.iter().enumerate() {
            let s = v.to_string().ok()?.clone();
            tok_to_id.insert(s.clone(), idx as u32);
            tokens.push(s);
        }

        let mut merges = HashMap::new();
        if let Some(raw_merges) = content
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.to_vec().ok())
        {
            for (rank, mv) in raw_merges.iter().enumerate() {
                if let Ok(mstr) = mv.to_string() {
                    if let Some((a, b)) = mstr.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }

        let scores = content
            .metadata
            .get("tokenizer.ggml.scores")
            .and_then(|v| v.to_vec().ok())
            .map(|vec| {
                vec.iter()
                    .map(|item| match item {
                        gguf_file::Value::F32(f) => *f,
                        gguf_file::Value::F64(f) => *f as f32,
                        _ => 0.0,
                    })
                    .collect()
            })
            .unwrap_or_default();

        let bos_id = content
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.to_u32().ok());
        let mut stop_ids = HashSet::new();
        if let Some(eos) = content
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.to_u32().ok())
        {
            stop_ids.insert(eos);
        }
        for special in ["<|im_end|>", "<|eot_id|>", "</s>", "<|endoftext|>"] {
            if let Some(&id) = tok_to_id.get(special) {
                stop_ids.insert(id);
            }
        }
        let chat_template = content
            .metadata
            .get("tokenizer.chat_template")
            .and_then(|v| v.to_string().ok())
            .cloned();

        let (byte_to_unicode, unicode_to_byte) = build_gpt2_byte_tables();
        Some(Self {
            kind,
            tokens,
            tok_to_id,
            merges,
            scores,
            bos_id,
            stop_ids,
            chat_template,
            byte_to_unicode,
            unicode_to_byte,
        })
    }

    fn format_prompt(&self, prompt: &str) -> String {
        match self.chat_template.as_deref() {
            Some(tpl) if tpl.contains("<|im_start|>") => {
                format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
            }
            Some(tpl) if tpl.contains("<|start_header_id|>") => {
                format!("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
            }
            Some(tpl) if tpl.contains("[INST]") => {
                format!("[INST] {prompt} [/INST]")
            }
            _ => prompt.to_string(),
        }
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        if let Some(bos) = self.bos_id {
            if self.kind == TokKind::LlamaSpm {
                ids.push(bos);
            }
        }
        let formatted = self.format_prompt(text);
        if self.kind == TokKind::Gpt2 && formatted.starts_with("<|") {
            // Encode special markers cleanly if present in vocabulary
            let mut rest = formatted.as_str();
            let markers = [
                "<|begin_of_text|>",
                "<|im_start|>",
                "<|im_end|>",
                "<|start_header_id|>",
                "<|end_header_id|>",
                "<|eot_id|>",
            ];
            while !rest.is_empty() {
                let mut earliest: Option<(usize, &str)> = None;
                for m in markers {
                    if let Some(pos) = rest.find(m) {
                        if self.tok_to_id.contains_key(m)
                            && earliest.map_or(true, |(cur, _)| pos < cur)
                        {
                            earliest = Some((pos, m));
                        }
                    }
                }
                match earliest {
                    Some((pos, m)) => {
                        if pos > 0 {
                            ids.extend(self.encode_gpt2_chunk(&rest[..pos]));
                        }
                        if let Some(&id) = self.tok_to_id.get(m) {
                            ids.push(id);
                        }
                        rest = &rest[pos + m.len()..];
                    }
                    None => {
                        ids.extend(self.encode_gpt2_chunk(rest));
                        break;
                    }
                }
            }
            return ids;
        }
        match self.kind {
            TokKind::Gpt2 => ids.extend(self.encode_gpt2_chunk(&formatted)),
            TokKind::LlamaSpm => ids.extend(self.encode_spm(&formatted)),
        }
        ids
    }

    fn encode_gpt2_chunk(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut pieces: Vec<String> = text
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_unicode[b as usize].to_string())
            .collect();
        while pieces.len() >= 2 {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..(pieces.len() - 1) {
                if let Some(&rank) = self
                    .merges
                    .get(&(pieces[i].clone(), pieces[i + 1].clone()))
                {
                    if best.map_or(true, |(br, _)| rank < br) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, idx)) = best else {
                break;
            };
            let merged = format!("{}{}", pieces[idx], pieces[idx + 1]);
            pieces[idx] = merged;
            pieces.remove(idx + 1);
        }
        let mut out = Vec::new();
        for p in pieces {
            if let Some(&id) = self.tok_to_id.get(&p) {
                out.push(id);
            }
        }
        out
    }

    fn encode_spm(&self, text: &str) -> Vec<u32> {
        let normalized = format!("▁{}", text.replace(' ', "▁"));
        let mut pieces: Vec<String> = normalized.chars().map(|c| c.to_string()).collect();
        while pieces.len() >= 2 {
            let mut best: Option<(f32, usize)> = None;
            for i in 0..(pieces.len() - 1) {
                let cand = format!("{}{}", pieces[i], pieces[i + 1]);
                if let Some(&id) = self.tok_to_id.get(&cand) {
                    let score = self.scores.get(id as usize).copied().unwrap_or(0.0);
                    if best.map_or(true, |(bs, _)| score > bs) {
                        best = Some((score, i));
                    }
                }
            }
            let Some((_, idx)) = best else {
                break;
            };
            let merged = format!("{}{}", pieces[idx], pieces[idx + 1]);
            pieces[idx] = merged;
            pieces.remove(idx + 1);
        }
        let mut out = Vec::new();
        for p in pieces {
            if let Some(&id) = self.tok_to_id.get(&p) {
                out.push(id);
            } else {
                for b in p.as_bytes() {
                    let hex_tok = format!("<0x{b:02X}>");
                    if let Some(&id) = self.tok_to_id.get(&hex_tok) {
                        out.push(id);
                    }
                }
            }
        }
        out
    }

    fn decode(&self, token_ids: &[u32]) -> String {
        match self.kind {
            TokKind::Gpt2 => {
                let mut bytes = Vec::new();
                for &id in token_ids {
                    if let Some(tok) = self.tokens.get(id as usize) {
                        for ch in tok.chars() {
                            if let Some(&b) = self.unicode_to_byte.get(&ch) {
                                bytes.push(b);
                            } else {
                                bytes.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes());
                            }
                        }
                    }
                }
                String::from_utf8_lossy(&bytes).to_string()
            }
            TokKind::LlamaSpm => {
                let mut bytes = Vec::new();
                for &id in token_ids {
                    if let Some(tok) = self.tokens.get(id as usize) {
                        if tok.starts_with("<0x") && tok.ends_with('>') && tok.len() == 6 {
                            if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                                bytes.push(b);
                                continue;
                            }
                        }
                        let replaced = tok.replace('▁', " ");
                        bytes.extend_from_slice(replaced.as_bytes());
                    }
                }
                String::from_utf8_lossy(&bytes).trim_start().to_string()
            }
        }
    }
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = (b'!'..=b'~')
        .chain(0xA1_u8..=0xAC_u8)
        .chain(0xAE_u8..=0xFF_u8)
        .collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0_u32;
    for b in 0_u16..=255 {
        let b8 = b as u8;
        if !bs.contains(&b8) {
            bs.push(b8);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2u = [' '; 256];
    let mut u2b = HashMap::with_capacity(256);
    for (b, c_code) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c_code).unwrap_or(' ');
        b2u[b as usize] = ch;
        u2b.insert(ch, b);
    }
    (b2u, u2b)
}

fn token_digest_hex(tokens: &[u32]) -> Option<String> {
    if tokens.is_empty() {
        return None;
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    Some(format!("{hash:016x}"))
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
        deterministic: false,
        greedy_token_digest: None,
    };
    println!("{}", serde_json::to_string(&out).unwrap_or_default());
}

fn run_eval_dataset(
    dataset_path: &Path,
    eval_out_path: &Path,
    tok: &GgufTokenizer,
    backend: &mut QuantBackend,
    device: &Device,
) {
    let Ok(raw_ds) = fs::read_to_string(dataset_path) else {
        return;
    };
    let mut rows = Vec::new();
    for line in raw_ds.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Ok(item) = serde_json::from_str::<EvalDatasetRow>(trimmed) else {
            continue;
        };
        let prompt_ids = tok.encode(&item.prompt);
        if prompt_ids.is_empty() {
            rows.push(EvalResponseRow {
                id: item.id,
                output: String::new(),
            });
            continue;
        }
        let Ok(input) = Tensor::new(prompt_ids.as_slice(), device).and_then(|t| t.unsqueeze(0))
        else {
            rows.push(EvalResponseRow {
                id: item.id,
                output: String::new(),
            });
            continue;
        };
        let Ok(logits) = backend.forward(&input, 0) else {
            rows.push(EvalResponseRow {
                id: item.id,
                output: String::new(),
            });
            continue;
        };
        let mut next_tok = logits
            .squeeze(0)
            .and_then(|t| t.argmax(0))
            .and_then(|t| t.to_scalar::<u32>())
            .unwrap_or(1);

        let mut generated = Vec::new();
        for step in 0..48_usize {
            if tok.stop_ids.contains(&next_tok) {
                break;
            }
            generated.push(next_tok);
            let Ok(tok_t) = Tensor::new(&[next_tok], device).and_then(|t| t.unsqueeze(0)) else {
                break;
            };
            let Ok(out) = backend.forward(&tok_t, prompt_ids.len() + step) else {
                break;
            };
            next_tok = match out
                .squeeze(0)
                .and_then(|t| t.argmax(0))
                .and_then(|t| t.to_scalar::<u32>())
            {
                Ok(t) => t,
                Err(_) => break,
            };
        }
        let decoded = tok.decode(&generated);
        rows.push(EvalResponseRow {
            id: item.id,
            output: decoded,
        });
    }
    if !rows.is_empty() {
        if let Ok(json_str) = serde_json::to_string_pretty(&rows) {
            let _ = fs::write(eval_out_path, json_str);
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut model_path = PathBuf::new();
    let mut prompt_tokens: usize = 128;
    let mut gen_tokens: usize = 64;
    let mut repeats: usize = 3;
    let mut threads: usize = 8;
    let mut eval_dataset: Option<PathBuf> = None;
    let mut eval_out: Option<PathBuf> = None;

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
            "--eval-dataset" if i + 1 < args.len() => {
                eval_dataset = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--eval-out" if i + 1 < args.len() => {
                eval_out = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => i += 1,
        }
    }

    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global();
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
    let tokenizer = GgufTokenizer::from_gguf(&content);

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
    let mut token_runs: Vec<Vec<u32>> = Vec::with_capacity(repeats);

    for _ in 0..repeats {
        let input = match Tensor::new(prompt_ids.as_slice(), &device).and_then(|t| t.unsqueeze(0))
        {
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

        let mut seq = Vec::with_capacity(gen_tokens);
        let t_dec = Instant::now();
        for step in 0..gen_tokens {
            seq.push(next_tok);
            let tok_t = Tensor::new(&[next_tok], &device)
                .unwrap()
                .unsqueeze(0)
                .unwrap();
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
        token_runs.push(seq);
    }

    let deterministic = token_runs
        .first()
        .is_some_and(|first| !first.is_empty() && token_runs.iter().all(|r| r == first));
    let greedy_token_digest = token_runs.first().and_then(|r| token_digest_hex(r));

    if let (Some(ds_path), Some(out_path), Some(tok)) = (eval_dataset, eval_out, tokenizer) {
        run_eval_dataset(&ds_path, &out_path, &tok, &mut backend, &device);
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
        deterministic,
        greedy_token_digest,
    };
    println!("{}", serde_json::to_string(&out).unwrap_or_default());
}
