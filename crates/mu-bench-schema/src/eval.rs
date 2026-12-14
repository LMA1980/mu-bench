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
