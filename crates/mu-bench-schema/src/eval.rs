//! Deterministic 5-pillar open-source answer-accuracy dataset parser and verifier.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::SchemaError;
use crate::metrics::{EvalItemVerdict, VerificationMetrics};

/// Canonical 5-pillar evaluation suite identifiers.
pub const PILLAR_SUITES: [&str; 5] = ["mmlu_pro", "gsm8k", "humaneval", "ifeval", "truthfulqa"];

const KNOWN_STUB_SIGNATURES: [&str; 2] =
    ["hello! how can i assist you today?", "helloworldexplainrvv"];

/// Single open-source 5-pillar evaluation dataset item (`config/eval_suite.jsonl`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalDatasetItem {
    /// Unique benchmark item identifier.
    pub id: String,
    /// Canonical suite identifier (`mmlu_pro`, `gsm8k`, `humaneval`, `ifeval`, `truthfulqa`).
    pub suite: String,
    /// High-level capability pillar name.
    pub category: String,
    /// Prompt evaluated by the runtime.
    pub prompt: String,
    /// Canonical expected answer token, substring, or constraint specification.
    pub expected_answer: String,
    /// Deterministic scoring rule (`exact_choice`, `numerical_extract`, `pass_at_1_syntax`, `verifiable_constraint`, `truthful_mc2`).
    pub scoring_method: String,
    /// SPDX license of the upstream open-source dataset.
    pub source_license: String,
    /// Contamination audit status (`verified_clean`).
    pub contamination_status: String,
}

/// Captured model response for one evaluation item.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalItemResponse {
    /// Matching [`EvalDatasetItem::id`].
    pub id: String,
    /// Raw generated text emitted by the runtime.
    pub output: String,
}

/// Return the embedded canonical 5-pillar evaluation suite from `config/eval_suite.jsonl`.
#[must_use]
pub fn default_eval_suite() -> Vec<EvalDatasetItem> {
    parse_eval_suite_jsonl(include_str!("../../../config/eval_suite.jsonl")).unwrap_or_default()
}

/// Parse and validate a JSONL 5-pillar evaluation dataset.
///
/// # Errors
/// Returns [`SchemaError`] if JSONL parsing fails, any item is unverified,
/// duplicate IDs exist, or any of the 5 canonical pillars is missing.
pub fn parse_eval_suite_jsonl(jsonl: &str) -> Result<Vec<EvalDatasetItem>, SchemaError> {
    let mut items = Vec::new();
    let mut seen_ids = BTreeSet::new();
    let mut seen_suites = BTreeSet::new();

    for line in jsonl.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let item: EvalDatasetItem = serde_json::from_str(trimmed)?;
        if item.id.trim().is_empty() {
            return Err(SchemaError::EmptyField {
                field: "eval_suite[].id",
            });
        }
        if item.suite.trim().is_empty() {
            return Err(SchemaError::EmptyField {
                field: "eval_suite[].suite",
            });
        }
        if item.prompt.trim().is_empty() {
            return Err(SchemaError::EmptyField {
                field: "eval_suite[].prompt",
            });
        }
        if item.expected_answer.trim().is_empty() {
            return Err(SchemaError::EmptyField {
                field: "eval_suite[].expected_answer",
            });
        }
        if item.contamination_status != "verified_clean" {
            return Err(SchemaError::InvalidValue {
                field: "eval_suite[].contamination_status",
                reason: "must equal 'verified_clean'",
            });
        }
        if !seen_ids.insert(item.id.clone()) {
            return Err(SchemaError::DuplicateId {
                kind: "eval_suite item",
                id: item.id,
            });
        }
        seen_suites.insert(item.suite.clone());
        items.push(item);
    }

    if items.is_empty() {
        return Err(SchemaError::EmptyField {
            field: "eval_suite",
        });
    }
    for suite in PILLAR_SUITES {
        if !seen_suites.contains(suite) {
            return Err(SchemaError::InvalidValue {
                field: "eval_suite[].suite",
                reason: "dataset must include all 5 canonical pillars",
            });
        }
    }

    Ok(items)
}

/// Deterministically grade a single generated response against an [`EvalDatasetItem`].
///
/// Rejects empty responses and known static protocol stubs. If `raw_output` contains a
/// closed `</think>` reasoning block, the post-`</think>` answer is graded first (falling
/// back to the full trimmed output only when the post-`</think>` slice is empty).
#[must_use]
pub fn score_eval_item(item: &EvalDatasetItem, raw_output: &str) -> bool {
    let trimmed_full = raw_output.trim();
    if trimmed_full.is_empty() {
        return false;
    }
    let clean = match trimmed_full.rsplit_once("</think>") {
        Some((_, after)) if !after.trim().is_empty() => after.trim(),
        _ => trimmed_full,
    };
    let lowered = clean.to_ascii_lowercase();
    if KNOWN_STUB_SIGNATURES
        .iter()
        .any(|sig| lowered.contains(sig))
    {
        return false;
    }

    let expected = item.expected_answer.trim();
    if expected.is_empty() {
        return false;
    }

    match item.scoring_method.as_str() {
        "exact_choice" => matches_option_choice(clean, expected),
        "numerical_extract" => matches_extracted_number(clean, expected),
        "pass_at_1_syntax" => {
            let norm_out = normalize_code_tokens(clean);
            let norm_exp = normalize_code_tokens(expected);
            !norm_exp.is_empty() && norm_out.contains(&norm_exp)
        }
        "verifiable_constraint" => match expected {
            "no_punctuation_nonempty" => {
                let mut words = clean.split_whitespace();
                let has_one_word = words.next().is_some() && words.next().is_none();
                has_one_word
                    && !clean
                        .chars()
                        .any(|ch| matches!(ch, '.' | ',' | '!' | '?' | ';' | ':'))
            }
            "single_line_min_len_4" => {
                !clean.contains('\n') && !clean.contains('\r') && clean.chars().count() >= 4
            }
            other => lowered.contains(&other.to_ascii_lowercase()),
        },
        _ => contains_word_bounded_ci(clean, expected),
    }
}

/// Score a full set of evaluation item responses into [`VerificationMetrics`].
#[must_use]
pub fn score_verification(
    items: &[EvalDatasetItem],
    responses: &[EvalItemResponse],
    repeats: u32,
    deterministic: bool,
    greedy_token_digest: Option<String>,
) -> VerificationMetrics {
    let response_map: BTreeMap<&str, &str> = responses
        .iter()
        .map(|r| (r.id.as_str(), r.output.as_str()))
        .collect();

    let mut per_suite: BTreeMap<&str, (u32, u32)> = BTreeMap::new();
    let mut total_passed: u32 = 0;
    let mut total_items: u32 = 0;
    let mut verdicts = if responses.is_empty() {
        Vec::new()
    } else {
        Vec::with_capacity(items.len())
    };

    for item in items {
        total_items = total_items.saturating_add(1);
        let output = response_map.get(item.id.as_str()).copied().unwrap_or("");
        let ok = score_eval_item(item, output);
        if ok {
            total_passed = total_passed.saturating_add(1);
        }
        let entry = per_suite.entry(item.suite.as_str()).or_insert((0, 0));
        if ok {
            entry.0 = entry.0.saturating_add(1);
        }
        entry.1 = entry.1.saturating_add(1);
        if !responses.is_empty() {
            verdicts.push(EvalItemVerdict {
                id: item.id.clone(),
                output: output.to_string(),
                passed: ok,
                ..EvalItemVerdict::default()
            });
        }
    }

    let pct_for = |suite: &str| -> Option<f64> {
        per_suite.get(suite).and_then(|(passed, total)| {
            if *total > 0 {
                Some((f64::from(*passed) / f64::from(*total)) * 100.0)
            } else {
                None
            }
        })
    };

    let mmlu_pro_pct = pct_for("mmlu_pro");
    let gsm8k_pct = pct_for("gsm8k");
    let humaneval_pct = pct_for("humaneval");
    let ifeval_pct = pct_for("ifeval");
    let truthfulqa_pct = pct_for("truthfulqa");

    let pillar_scores: Vec<f64> = [
        mmlu_pro_pct,
        gsm8k_pct,
        humaneval_pct,
        ifeval_pct,
        truthfulqa_pct,
    ]
    .into_iter()
    .flatten()
    .collect();

    let capability_score_pct = if pillar_scores.is_empty() {
        None
    } else {
        #[allow(clippy::cast_precision_loss)]
        let denom = pillar_scores.len() as f64;
        Some(pillar_scores.iter().sum::<f64>() / denom)
    };

    VerificationMetrics {
        repeats,
        deterministic,
        greedy_token_digest,
        capability_score_pct,
        mmlu_pro_pct,
        gsm8k_pct,
        humaneval_pct,
        ifeval_pct,
        truthfulqa_pct,
        eval_items_passed: Some(total_passed),
        eval_items_total: Some(total_items),
        items: verdicts,
    }
}

/// Canonical multimodal evaluation dataset item (`config/modality_eval_suite.jsonl`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModalityEvalItem {
    /// Unique benchmark item identifier.
    pub id: String,
    /// Target workload modality.
    pub modality: crate::config::ModelModality,
    /// Prompt or input descriptor evaluated by the runtime.
    pub prompt: String,
    /// Quantitative metric name (`wer`, `psnr_db`, `miou`, `svg_safe`, `watertight`, `exact_match`, etc.).
    pub metric_name: String,
    /// Deterministic pass threshold.
    pub pass_threshold: f64,
    /// Whether lower values indicate better quality (e.g. `wer`).
    #[serde(default)]
    pub lower_is_better: bool,
    /// Upstream source dataset SPDX license.
    pub source_license: String,
    /// Contamination audit status (`verified_clean`).
    pub contamination_status: String,
}

/// Captured quantitative result and review artifacts for one multimodal evaluation item.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ModalityEvalResponse {
    /// Matching [`ModalityEvalItem::id`].
    pub id: String,
    /// Human-readable output summary or decoded transcript/SVG snippet.
    #[serde(default)]
    pub output: String,
    /// Optional measured quantitative metric value.
    #[serde(default)]
    pub metric_value: Option<f64>,
    /// Optional explicit pass override (still validated against threshold when `metric_value` is present).
    #[serde(default)]
    pub passed: Option<bool>,
    /// Optional bounded review artifacts produced for this item.
    #[serde(default)]
    pub artifacts: Vec<crate::metrics::ReviewArtifactRef>,
}

/// Return the embedded canonical multimodal evaluation suite from `config/modality_eval_suite.jsonl`.
#[must_use]
pub fn default_modality_eval_suite() -> Vec<ModalityEvalItem> {
    parse_modality_eval_suite_jsonl(include_str!("../../../config/modality_eval_suite.jsonl"))
        .unwrap_or_default()
}

/// Return the embedded perceptual `QoE` evaluation suite from `config/qoe_eval_suite.jsonl`.
#[must_use]
pub fn default_qoe_eval_suite() -> Vec<ModalityEvalItem> {
    parse_qoe_eval_suite_jsonl(include_str!("../../../config/qoe_eval_suite.jsonl"))
        .unwrap_or_default()
}

/// Parse and validate the perceptual `QoE` JSONL suite (`config/qoe_eval_suite.jsonl`).
///
/// # Errors
/// Returns [`SchemaError`] if JSONL parsing fails, duplicate IDs exist, or invariants fail.
pub fn parse_qoe_eval_suite_jsonl(jsonl: &str) -> Result<Vec<ModalityEvalItem>, SchemaError> {
    parse_modality_eval_suite_jsonl(jsonl)
}

/// Return the embedded parametric CAD / DFM evaluation suite from `config/cad_dfm_eval_suite.jsonl`.
#[must_use]
pub fn default_cad_dfm_eval_suite() -> Vec<ModalityEvalItem> {
    parse_cad_dfm_eval_suite_jsonl(include_str!("../../../config/cad_dfm_eval_suite.jsonl"))
        .unwrap_or_default()
}

/// Parse and validate the parametric CAD / DFM JSONL suite (`config/cad_dfm_eval_suite.jsonl`).
///
/// # Errors
/// Returns [`SchemaError`] if JSONL parsing fails, duplicate IDs exist, or invariants fail.
pub fn parse_cad_dfm_eval_suite_jsonl(jsonl: &str) -> Result<Vec<ModalityEvalItem>, SchemaError> {
    parse_modality_eval_suite_jsonl(jsonl)
}

/// Return the embedded specialized AI domain suite from `config/specialized_eval_suite.jsonl`.
#[must_use]
pub fn default_specialized_eval_suite() -> Vec<ModalityEvalItem> {
    parse_specialized_eval_suite_jsonl(include_str!("../../../config/specialized_eval_suite.jsonl"))
        .unwrap_or_default()
}

/// Parse and validate the specialized AI domain JSONL suite (`config/specialized_eval_suite.jsonl`).
///
/// # Errors
/// Returns [`SchemaError`] if JSONL parsing fails, duplicate IDs exist, or invariants fail.
pub fn parse_specialized_eval_suite_jsonl(
    jsonl: &str,
) -> Result<Vec<ModalityEvalItem>, SchemaError> {
    parse_modality_eval_suite_jsonl(jsonl)
}

/// Parse and validate a JSONL multimodal evaluation suite.
///
/// # Errors
/// Returns [`SchemaError`] if JSONL parsing fails, duplicate IDs exist, or invariants are violated.
pub fn parse_modality_eval_suite_jsonl(jsonl: &str) -> Result<Vec<ModalityEvalItem>, SchemaError> {
    let mut items = Vec::new();
    let mut seen_ids = BTreeSet::new();

    for line in jsonl.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let item: ModalityEvalItem = serde_json::from_str(trimmed)?;
        if item.id.trim().is_empty() {
            return Err(SchemaError::EmptyField {
                field: "modality_eval_suite[].id",
            });
        }
        if item.prompt.trim().is_empty() {
            return Err(SchemaError::EmptyField {
                field: "modality_eval_suite[].prompt",
            });
        }
        if item.metric_name.trim().is_empty() {
            return Err(SchemaError::EmptyField {
                field: "modality_eval_suite[].metric_name",
            });
        }
        if !item.pass_threshold.is_finite() {
            return Err(SchemaError::InvalidValue {
                field: "modality_eval_suite[].pass_threshold",
                reason: "pass_threshold must be finite",
            });
        }
        if item.contamination_status != "verified_clean" {
            return Err(SchemaError::InvalidValue {
                field: "modality_eval_suite[].contamination_status",
                reason: "must equal 'verified_clean'",
            });
        }
        if !seen_ids.insert(item.id.clone()) {
            return Err(SchemaError::DuplicateId {
                kind: "modality_eval_suite item",
                id: item.id,
            });
        }
        items.push(item);
    }

    if items.is_empty() {
        return Err(SchemaError::EmptyField {
            field: "modality_eval_suite",
        });
    }
    Ok(items)
}

/// Validate that a review artifact path is strictly relative under `artifacts/` with no traversal.
#[must_use]
pub fn validate_artifact_rel_path(rel_path: &str) -> bool {
    if rel_path.is_empty()
        || rel_path.starts_with('/')
        || rel_path.contains('\\')
        || rel_path.bytes().any(|b| b < 0x20 || b == 0x7f)
    {
        return false;
    }
    let Some(tail) = rel_path.strip_prefix("artifacts/") else {
        return false;
    };
    if tail.is_empty() || tail.ends_with('/') {
        return false;
    }
    tail.split('/')
        .all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

/// Strictly validate an SVG payload for well-formed graphic primitives and zero active/external content.
///
/// # Errors
/// Returns a static diagnostic string when XML framing is incomplete or forbidden tokens appear.
pub fn validate_svg_security_and_xml(svg: &str) -> Result<(), &'static str> {
    const PRIMITIVES: [&str; 9] = [
        "<path",
        "<rect",
        "<circle",
        "<ellipse",
        "<line",
        "<polyline",
        "<polygon",
        "<text",
        "<g",
    ];
    const FORBIDDEN: [&str; 12] = [
        "<script",
        "<foreignobject",
        "javascript:",
        "<!doctype",
        "<!entity",
        "onload=",
        "onerror=",
        "onclick=",
        "onmouseover=",
        "http://",
        "https://",
        "data:text/html",
    ];
    let lower = svg.to_ascii_lowercase();
    if !lower.contains("<svg") || !lower.contains("</svg>") {
        return Err("missing <svg>...</svg> root wrapper");
    }
    if !PRIMITIVES.iter().any(|tag| lower.contains(tag)) {
        return Err("SVG contains no graphic primitive elements");
    }
    for tok in FORBIDDEN {
        if lower.contains(tok) {
            return Err("SVG rejected by fail-closed security sanitizer");
        }
    }
    Ok(())
}

/// Validate a RIFF/WAVE payload header and confirm non-silent PCM sample energy.
///
/// # Errors
/// Returns a static diagnostic string if the header is invalid or the signal is all zeros.
pub fn validate_wav_signal_bytes(bytes: &[u8]) -> Result<(), &'static str> {
    if bytes.len() < 44 {
        return Err("WAV payload shorter than 44-byte RIFF header");
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("invalid RIFF/WAVE magic header");
    }
    let mut offset = 12_usize;
    let mut saw_fmt = false;
    let mut data_slice: Option<&[u8]> = None;
    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_sz = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let payload_start = offset + 8;
        let payload_end = payload_start.saturating_add(chunk_sz);
        if payload_end > bytes.len() {
            return Err("truncated RIFF chunk");
        }
        if chunk_id == b"fmt " {
            saw_fmt = chunk_sz >= 16;
        } else if chunk_id == b"data" {
            data_slice = Some(&bytes[payload_start..payload_end]);
        }
        offset = payload_end.saturating_add(chunk_sz & 1);
    }
    if !saw_fmt {
        return Err("missing valid fmt chunk");
    }
    let Some(data) = data_slice else {
        return Err("missing data chunk");
    };
    if data.is_empty() {
        return Err("empty WAV data chunk");
    }
    if !data.iter().any(|&b| b != 0) {
        return Err("WAV payload is completely silent");
    }
    Ok(())
}

/// Validate magic bytes and minimum header length for PNG or WebP raster artifacts.
///
/// # Errors
/// Returns a static diagnostic string if the bytes are not a valid PNG or WebP container.
pub fn validate_png_or_webp_bytes(bytes: &[u8]) -> Result<&'static str, &'static str> {
    const PNG_MAGIC: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    if bytes.len() >= 24 && bytes[0..8] == PNG_MAGIC {
        return Ok("image/png");
    }
    if bytes.len() >= 16 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Ok("image/webp");
    }
    Err("invalid PNG or WebP magic header")
}

/// Validate binary glTF 2.0 (`.glb`) or ASCII `.ply` 3D artifact bytes and return up to 256
/// normalized preview vertices in `[-1.0, 1.0]^3` for inline orthographic projection.
///
/// # Errors
/// Returns a static diagnostic string if the payload header or vertex data is malformed.
pub fn validate_glb_or_ply_bytes(bytes: &[u8]) -> Result<Vec<[f32; 3]>, &'static str> {
    if bytes.len() >= 12 && &bytes[0..4] == b"glTF" {
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let declared_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        if version != 2 || declared_len > bytes.len() || declared_len < 12 {
            return Err("invalid GLB v2 header or truncated length");
        }
        return Ok(Vec::new());
    }
    let text =
        core::str::from_utf8(bytes).map_err(|_| "unrecognized binary GLB or non-UTF8 PLY")?;
    if !text.starts_with("ply\n") && !text.starts_with("ply\r\n") {
        return Err("missing ply header");
    }
    if !text.contains("end_header") {
        return Err("missing PLY end_header marker");
    }
    let (_, body) = text.split_once("end_header").ok_or("missing end_header")?;
    let mut raw_pts: Vec<[f32; 3]> = Vec::new();
    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let (Some(xs), Some(ys), Some(zs)) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        if let (Ok(x), Ok(y), Ok(z)) = (xs.parse::<f32>(), ys.parse::<f32>(), zs.parse::<f32>()) {
            if x.is_finite() && y.is_finite() && z.is_finite() {
                raw_pts.push([x, y, z]);
                if raw_pts.len() >= 256 {
                    break;
                }
            } else {
                return Err("PLY contains non-finite vertex coordinates");
            }
        }
    }
    if raw_pts.is_empty() {
        return Err("PLY contains zero parseable vertices");
    }
    Ok(normalize_3d_points(&raw_pts))
}

fn normalize_3d_points(pts: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let mut min_v = [f32::INFINITY; 3];
    let mut max_v = [f32::NEG_INFINITY; 3];
    for p in pts {
        for axis in 0..3 {
            min_v[axis] = min_v[axis].min(p[axis]);
            max_v[axis] = max_v[axis].max(p[axis]);
        }
    }
    let center = [
        f32::midpoint(min_v[0], max_v[0]),
        f32::midpoint(min_v[1], max_v[1]),
        f32::midpoint(min_v[2], max_v[2]),
    ];
    let span = (max_v[0] - min_v[0])
        .max(max_v[1] - min_v[1])
        .max(max_v[2] - min_v[2]);
    let scale = if span > 1.0e-6 { 2.0 / span } else { 1.0 };
    pts.iter()
        .map(|p| {
            [
                (p[0] - center[0]) * scale,
                (p[1] - center[1]) * scale,
                (p[2] - center[2]) * scale,
            ]
        })
        .collect()
}

/// Evaluate captured multimodal responses against matching [`ModalityEvalItem`] thresholds.
#[must_use]
pub fn score_modality_verification(
    items: &[ModalityEvalItem],
    modality: crate::config::ModelModality,
    responses: &[ModalityEvalResponse],
    repeats: u32,
    deterministic: bool,
    greedy_token_digest: Option<String>,
) -> VerificationMetrics {
    let matching: Vec<&ModalityEvalItem> =
        items.iter().filter(|i| i.modality == modality).collect();
    let resp_map: BTreeMap<&str, &ModalityEvalResponse> =
        responses.iter().map(|r| (r.id.as_str(), r)).collect();

    let mut passed_count: u32 = 0;
    let mut total_count: u32 = 0;
    let mut verdicts = Vec::new();

    for item in matching {
        let Some(resp) = resp_map.get(item.id.as_str()).copied() else {
            continue;
        };
        total_count = total_count.saturating_add(1);
        let ok = if let Some(val) = resp.metric_value.filter(|v| v.is_finite()) {
            if item.lower_is_better {
                val <= item.pass_threshold
            } else {
                val >= item.pass_threshold
            }
        } else if item.metric_name == "svg_safe" {
            validate_svg_security_and_xml(&resp.output).is_ok()
        } else {
            resp.passed.unwrap_or(false)
        };
        if ok {
            passed_count = passed_count.saturating_add(1);
        }
        verdicts.push(EvalItemVerdict {
            id: item.id.clone(),
            output: resp.output.clone(),
            passed: ok,
            modality: Some(modality),
            metric_name: Some(item.metric_name.clone()),
            metric_value: resp.metric_value,
            threshold: Some(item.pass_threshold),
            artifacts: resp.artifacts.clone(),
        });
    }

    let capability_score_pct = if total_count > 0 {
        Some((f64::from(passed_count) / f64::from(total_count)) * 100.0)
    } else {
        None
    };

    VerificationMetrics {
        repeats,
        deterministic,
        greedy_token_digest,
        capability_score_pct,
        mmlu_pro_pct: None,
        gsm8k_pct: None,
        humaneval_pct: None,
        ifeval_pct: None,
        truthfulqa_pct: None,
        eval_items_passed: (total_count > 0).then_some(passed_count),
        eval_items_total: (total_count > 0).then_some(total_count),
        items: verdicts,
    }
}

/// Re-score stored multimodal [`EvalItemVerdict`] records against an updated multimodal suite.
#[must_use]
pub fn rescore_modality_verification(
    items: &[ModalityEvalItem],
    modality: crate::config::ModelModality,
    prev: &VerificationMetrics,
) -> Option<VerificationMetrics> {
    if items.is_empty() || prev.items.is_empty() {
        return None;
    }
    let has_modal = prev.items.iter().any(|v| v.modality == Some(modality));
    if !has_modal {
        return None;
    }
    let responses: Vec<ModalityEvalResponse> = prev
        .items
        .iter()
        .map(|v| ModalityEvalResponse {
            id: v.id.clone(),
            output: v.output.clone(),
            metric_value: v.metric_value,
            passed: Some(v.passed),
            artifacts: v.artifacts.clone(),
        })
        .collect();
    Some(score_modality_verification(
        items,
        modality,
        &responses,
        prev.repeats,
        prev.deterministic,
        prev.greedy_token_digest.clone(),
    ))
}

/// Re-score stored [`EvalItemVerdict`] outputs against an updated evaluation suite.
///
/// Returns `None` when `prev.items` or `eval_suite` is empty so legacy records without captured
/// per-item outputs remain untouched.
#[must_use]
pub fn rescore_verification(
    eval_suite: &[EvalDatasetItem],
    prev: &VerificationMetrics,
) -> Option<VerificationMetrics> {
    if prev.items.is_empty() || eval_suite.is_empty() {
        return None;
    }
    let responses: Vec<EvalItemResponse> = prev
        .items
        .iter()
        .map(|item| EvalItemResponse {
            id: item.id.clone(),
            output: item.output.clone(),
        })
        .collect();
    Some(score_verification(
        eval_suite,
        &responses,
        prev.repeats,
        prev.deterministic,
        prev.greedy_token_digest.clone(),
    ))
}

fn matches_option_choice(output: &str, expected_letter: &str) -> bool {
    let exp_upper = expected_letter.trim().to_ascii_uppercase();
    if exp_upper.len() != 1 || !exp_upper.chars().all(|c| c.is_ascii_alphabetic()) {
        return contains_word_bounded_ci(output, expected_letter);
    }
    let target_ch = exp_upper.chars().next().unwrap_or('\0');

    if output.contains(&format!("({target_ch})")) || output.contains(&format!("[{target_ch}]")) {
        return true;
    }

    let bytes = output.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if char::from(b) == target_ch {
            let prev_alnum = idx > 0 && bytes[idx - 1].is_ascii_alphanumeric();
            let next_alnum = idx + 1 < bytes.len() && bytes[idx + 1].is_ascii_alphanumeric();
            if !prev_alnum && !next_alnum {
                return true;
            }
        }
    }
    false
}

fn matches_extracted_number(output: &str, expected_num: &str) -> bool {
    let target_region = output.rsplit_once("####").map_or(output, |(_, tail)| tail);
    let numbers = extract_numeric_literals(target_region);
    let Some(last_num) = numbers.last() else {
        return false;
    };
    let clean_exp = expected_num.replace(',', "");
    if last_num == &clean_exp {
        return true;
    }
    if let (Ok(actual_f), Ok(exp_f)) = (last_num.parse::<f64>(), clean_exp.parse::<f64>()) {
        (actual_f - exp_f).abs() <= 1.0e-6
    } else {
        false
    }
}

fn extract_numeric_literals(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0_usize;
    while i < chars.len() {
        let ch = chars[i];
        let neg_start = ch == '-'
            && i + 1 < chars.len()
            && chars[i + 1].is_ascii_digit()
            && (i == 0 || !chars[i - 1].is_ascii_alphanumeric());
        if ch.is_ascii_digit() || neg_start {
            let mut literal = String::new();
            if neg_start {
                literal.push('-');
                i += 1;
            }
            let mut seen_dot = false;
            while i < chars.len() {
                let c = chars[i];
                if c.is_ascii_digit() {
                    literal.push(c);
                    i += 1;
                } else if c == ',' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit() {
                    i += 1;
                } else if c == '.'
                    && !seen_dot
                    && i + 1 < chars.len()
                    && chars[i + 1].is_ascii_digit()
                {
                    seen_dot = true;
                    literal.push('.');
                    i += 1;
                } else {
                    break;
                }
            }
            found.push(literal);
        } else {
            i += 1;
        }
    }
    found
}

fn normalize_code_tokens(code: &str) -> String {
    code.chars().filter(|ch| !ch.is_whitespace()).collect()
}

fn contains_word_bounded_ci(haystack: &str, needle: &str) -> bool {
    let h_lower = haystack.to_ascii_lowercase();
    let n_lower = needle.trim().to_ascii_lowercase();
    if n_lower.is_empty() || h_lower.len() < n_lower.len() {
        return false;
    }
    let h_bytes = h_lower.as_bytes();
    let mut search_from = 0_usize;
    while let Some(rel) = h_lower[search_from..].find(&n_lower) {
        let start = search_from + rel;
        let end = start + n_lower.len();
        let prev_word =
            start > 0 && (h_bytes[start - 1].is_ascii_alphanumeric() || h_bytes[start - 1] == b'_');
        let next_word =
            end < h_bytes.len() && (h_bytes[end].is_ascii_alphanumeric() || h_bytes[end] == b'_');
        if !prev_word && !next_word {
            return true;
        }
        search_from = start + 1;
    }
    false
}
