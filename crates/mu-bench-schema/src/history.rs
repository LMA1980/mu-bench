//! Batch index metadata, monthly improvement vs. regression comparison, and CSV export.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::filter::FilterState;
use crate::metrics::ResultStatus;
use crate::provenance::{BatchReport, RuntimeModelResult};

/// Summary entry for a published benchmark batch inside `batches/index.json`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BatchSummary {
    /// Batch identifier (e.g. `2026-12`).
    pub batch_id: String,
    /// UTC timestamp when the batch was published (`RFC 3339`).
    pub generated_at_utc: String,
    /// Total models in the catalog for this batch.
    pub total_models: usize,
    /// Total runtime/profile configurations evaluated.
    pub runtimes_count: usize,
    /// Count of `(model, runtime, profile)` pairs with `Supported` status.
    pub supported_pairs: usize,
    /// Relative path to `manifest.json` (`batches/<batch_id>/manifest.json`).
    pub manifest_path: String,
    /// Relative path to `results.json` (`batches/<batch_id>/results.json`).
    pub results_path: String,
    /// Relative path to `results.csv` (`batches/<batch_id>/results.csv`).
    pub csv_path: String,
}

/// Top-level batch index published at `batches/index.json`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BatchIndex {
    /// Index schema version (`1.0.0`).
    pub schema_version: String,
    /// Identifier of the default latest batch shown on load.
    pub latest_batch_id: String,
    /// Ordered list of published batches (newest first).
    pub batches: Vec<BatchSummary>,
}

/// Classification of performance/support change between current and baseline batches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComparisonTransition {
    /// Newly supported in the current batch.
    NewlySupported,
    /// Supported previously, now failing or unsupported.
    NewlyBroken,
    /// Supported in both batches with > +3% throughput gain.
    Improved,
    /// Supported in both batches with > 3% throughput slowdown.
    Regressed,
    /// Supported in both batches within ±3% noise margin.
    Stable,
    /// Unsupported in both batches.
    UnchangedUnsupported,
}

/// Per-`(model, runtime, profile)` historical comparison delta.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelRegressionDelta {
    /// Model ID.
    pub model_id: String,
    /// Model display name.
    pub display_name: String,
    /// Runtime ID.
    pub runtime_id: String,
    /// Profile ID.
    pub profile_id: String,
    /// Current batch status.
    pub current_status: ResultStatus,
    /// Baseline batch status.
    pub baseline_status: ResultStatus,
    /// Current decode throughput (`tok/s`).
    pub current_decode_tps: Option<f64>,
    /// Baseline decode throughput (`tok/s`).
    pub baseline_decode_tps: Option<f64>,
    /// Relative decode delta percentage (`(cur - base) / base * 100.0`).
    pub decode_delta_pct: Option<f64>,
    /// Current prefill throughput (`tok/s`).
    pub current_prefill_tps: Option<f64>,
    /// Baseline prefill throughput (`tok/s`).
    pub baseline_prefill_tps: Option<f64>,
    /// Relative prefill delta percentage (`(cur - base) / base * 100.0`).
    pub prefill_delta_pct: Option<f64>,
    /// Relative TTFT change percentage (`(cur - base) / base * 100.0`; negative is faster).
    pub ttft_delta_pct: Option<f64>,
    /// Relative peak RSS change percentage.
    pub rss_delta_pct: Option<f64>,
    /// Classified transition.
    pub transition: ComparisonTransition,
}

/// Summary comparison report between a current batch and a baseline batch.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct BatchComparison {
    /// Current batch ID.
    pub current_batch_id: String,
    /// Baseline batch ID.
    pub baseline_batch_id: String,
    /// Count of improved pairs.
    pub improved_count: usize,
    /// Count of regressed pairs.
    pub regressed_count: usize,
    /// Count of newly supported pairs.
    pub newly_supported_count: usize,
    /// Count of newly broken pairs.
    pub newly_broken_count: usize,
    /// All per-pair deltas.
    pub deltas: Vec<ModelRegressionDelta>,
}

const NOISE_BAND_PCT: f64 = 3.0;

/// Compute month-over-month improvement vs. regression deltas between `current` and `baseline`.
#[must_use]
pub fn compute_regression_report(current: &BatchReport, baseline: &BatchReport) -> BatchComparison {
    let mut base_map: BTreeMap<(&str, &str, &str), &RuntimeModelResult> = BTreeMap::new();
    for res in &baseline.results {
        base_map.insert((&res.model_id, &res.runtime_id, &res.profile_id), res);
    }

    let mut report = BatchComparison {
        current_batch_id: current.batch_id.clone(),
        baseline_batch_id: baseline.batch_id.clone(),
        ..BatchComparison::default()
    };

    for cur in &current.results {
        let Some(prev) = base_map.get(&(
            cur.model_id.as_str(),
            cur.runtime_id.as_str(),
            cur.profile_id.as_str(),
        )) else {
            continue;
        };

        let cur_dec = cur
            .stages
            .as_ref()
            .map(|s| s.decode.decode_tok_per_s.mean)
            .filter(|v| *v > 0.0);
        let prev_dec = prev
            .stages
            .as_ref()
            .map(|s| s.decode.decode_tok_per_s.mean)
            .filter(|v| *v > 0.0);

        let cur_pref = cur
            .stages
            .as_ref()
            .map(|s| s.prefill.prefill_tok_per_s.mean)
            .filter(|v| *v > 0.0);
        let prev_pref = prev
            .stages
            .as_ref()
            .map(|s| s.prefill.prefill_tok_per_s.mean)
            .filter(|v| *v > 0.0);

        let cur_ttft = cur
            .stages
            .as_ref()
            .map(|s| s.prefill.ttft_ms.mean)
            .filter(|v| *v > 0.0);
        let prev_ttft = prev
            .stages
            .as_ref()
            .map(|s| s.prefill.ttft_ms.mean)
            .filter(|v| *v > 0.0);

        let cur_rss = cur
            .stages
            .as_ref()
            .map(|s| s.load.peak_rss_mib)
            .filter(|v| *v > 0.0);
        let prev_rss = prev
            .stages
            .as_ref()
            .map(|s| s.load.peak_rss_mib)
            .filter(|v| *v > 0.0);

        let decode_delta_pct = pct_delta(cur_dec, prev_dec);
        let prefill_delta_pct = pct_delta(cur_pref, prev_pref);
        let ttft_delta_pct = pct_delta(cur_ttft, prev_ttft);
        let rss_delta_pct = pct_delta(cur_rss, prev_rss);

        let transition = classify_transition(
            cur.status,
            prev.status,
            decode_delta_pct.or(prefill_delta_pct),
        );
        match transition {
            ComparisonTransition::Improved => report.improved_count += 1,
            ComparisonTransition::Regressed => report.regressed_count += 1,
            ComparisonTransition::NewlySupported => report.newly_supported_count += 1,
            ComparisonTransition::NewlyBroken => report.newly_broken_count += 1,
            ComparisonTransition::Stable | ComparisonTransition::UnchangedUnsupported => {}
        }

        report.deltas.push(ModelRegressionDelta {
            model_id: cur.model_id.clone(),
            display_name: cur.display_name.clone(),
            runtime_id: cur.runtime_id.clone(),
            profile_id: cur.profile_id.clone(),
            current_status: cur.status,
            baseline_status: prev.status,
            current_decode_tps: cur_dec,
            baseline_decode_tps: prev_dec,
            decode_delta_pct,
            current_prefill_tps: cur_pref,
            baseline_prefill_tps: prev_pref,
            prefill_delta_pct,
            ttft_delta_pct,
            rss_delta_pct,
            transition,
        });
    }

    report
}

fn pct_delta(cur: Option<f64>, prev: Option<f64>) -> Option<f64> {
    match (cur, prev) {
        (Some(c), Some(p)) if p > 0.0 => Some(((c - p) / p) * 100.0),
        _ => None,
    }
}

fn classify_transition(
    cur: ResultStatus,
    prev: ResultStatus,
    throughput_delta: Option<f64>,
) -> ComparisonTransition {
    match (cur.is_supported(), prev.is_supported()) {
        (true, false) => ComparisonTransition::NewlySupported,
        (false, true) => ComparisonTransition::NewlyBroken,
        (false, false) => ComparisonTransition::UnchangedUnsupported,
        (true, true) => match throughput_delta {
            Some(delta) if delta > NOISE_BAND_PCT => ComparisonTransition::Improved,
            Some(delta) if delta < -NOISE_BAND_PCT => ComparisonTransition::Regressed,
            _ => ComparisonTransition::Stable,
        },
    }
}

/// Export filtered stage-split results to RFC 4180 CSV for community analysis.
#[must_use]
pub fn export_results_csv(report: &BatchReport, filter: &FilterState) -> String {
    let mut out = String::from(
        "batch_id,wave,model_id,display_name,architecture,quantization,size_gib,runtime_id,profile_id,status,load_ms_mean,peak_rss_mib,ttft_ms_mean,prefill_tok_per_s_mean,prefill_tok_per_s_std,forward_ms_per_token,effective_mem_bw_gbps,estimated_gops,decode_tok_per_s_mean,decode_tok_per_s_std,build_and_install_ms,runtime_only_ms,commit_sha,repo_url\n",
    );

    let rt_lookup: BTreeMap<(&str, &str), (&str, &str)> = report
        .runtimes
        .iter()
        .map(|r| {
            (
                (r.runtime_id.as_str(), r.profile_id.as_str()),
                (
                    r.provenance.commit_sha.as_str(),
                    r.provenance.repo_url.as_str(),
                ),
            )
        })
        .collect();

    for row in filter.filter_results(report) {
        let (commit_sha, repo_url) = rt_lookup
            .get(&(row.runtime_id.as_str(), row.profile_id.as_str()))
            .copied()
            .unwrap_or(("", ""));
        let (load_ms, rss_mib, ttft_ms, pref_tps, pref_std, fwd_ms, mem_bw, gops, dec_tps, dec_std) =
            match &row.stages {
                Some(s) => (
                    format!("{:.3}", s.load.load_ms.mean),
                    format!("{:.2}", s.load.peak_rss_mib),
                    format!("{:.3}", s.prefill.ttft_ms.mean),
                    format!("{:.3}", s.prefill.prefill_tok_per_s.mean),
                    format!("{:.3}", s.prefill.prefill_tok_per_s.stddev),
                    format!("{:.3}", s.compute.forward_ms_per_token),
                    format!("{:.3}", s.compute.effective_mem_bw_gbps),
                    format!("{:.3}", s.compute.estimated_gops),
                    format!("{:.3}", s.decode.decode_tok_per_s.mean),
                    format!("{:.3}", s.decode.decode_tok_per_s.stddev),
                ),
                None => (
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                ),
            };
        let line = format!(
            "{},{},{},{},{},{},{:.2},{},{},{:?},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
            csv_cell(&report.batch_id),
            row.wave,
            csv_cell(&row.model_id),
            csv_cell(&row.display_name),
            csv_cell(&row.architecture),
            csv_cell(&row.quantization),
            row.size_gib,
            csv_cell(&row.runtime_id),
            csv_cell(&row.profile_id),
            row.status,
            load_ms,
            rss_mib,
            ttft_ms,
            pref_tps,
            pref_std,
            fwd_ms,
            mem_bw,
            gops,
            dec_tps,
            dec_std,
            row.run_timing.build_and_install_ms(),
            row.run_timing.runtime_only_ms(),
            csv_cell(commit_sha),
            csv_cell(repo_url),
        );
        out.push_str(&line);
    }

    out
}

fn csv_cell(raw: &str) -> String {
    if raw.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", raw.replace('"', "\"\""))
    } else {
        raw.to_string()
    }
}
