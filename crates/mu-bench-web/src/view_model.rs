//! Pure view-model helpers, KPI aggregation, and formatting for `mu-bench-web`.

use std::collections::BTreeMap;

use mu_bench_schema::{
    BatchComparison, BatchProgressReport, BatchReport, CellProgressStatus, ComparisonTransition,
    EvalDatasetItem, FilterState, ModalityEvalItem, ModalityPipelineMetrics, ModelModality,
    ProgressCell, ProgressModelRow, ResultStatus, ReviewArtifactRef, RuntimeBuildRecord,
    RuntimeColumnProgress, RuntimeModelResult, ThroughputUnit, VerificationMetrics,
    cmp_model_runtime_key, default_cad_dfm_eval_suite, default_eval_suite,
    default_modality_eval_suite, default_qoe_eval_suite, default_specialized_eval_suite,
    validate_artifact_rel_path,
};

/// Active navigation tab in the benchmark portal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PortalTab {
    /// Stage-split (`Load · Prefill · Compute · Decode`) table & accuracy summary.
    #[default]
    Stages,
    /// Modality x Runtime/Profile capability coverage, quality & normalized throughput matrix.
    Capabilities,
    /// Live batch execution progress matrix (`models x runtime/profiles`).
    Progress,
    /// Five-pillar open-source answer accuracy & greedy determinism matrix.
    Accuracy,
    /// Monthly improvements vs. regressions across batches.
    History,
    /// Source provenance, technical configurations, and reproduction commands.
    Reproduce,
    /// Raw JSON/CSV downloads and lockfile inspector.
    RawData,
}

impl PortalTab {
    /// Query-string representation for deep links (`?tab=...`).
    #[must_use]
    pub const fn as_query_str(self) -> &'static str {
        match self {
            Self::Stages => "stages",
            Self::Capabilities => "capabilities",
            Self::Progress => "progress",
            Self::Accuracy => "accuracy",
            Self::History => "history",
            Self::Reproduce => "reproduce",
            Self::RawData => "raw",
        }
    }

    /// Parse query-string tab selector (`?tab=...`), defaulting to [`PortalTab::Stages`].
    #[must_use]
    pub fn from_query_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "capabilities" | "matrix" => Self::Capabilities,
            "progress" => Self::Progress,
            "accuracy" | "pillars" => Self::Accuracy,
            "history" => Self::History,
            "reproduce" => Self::Reproduce,
            "raw" | "rawdata" => Self::RawData,
            _ => Self::Stages,
        }
    }
}

/// Row status filter for the live batch progress matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProgressRowFilter {
    /// Show all matching models.
    #[default]
    All,
    /// Show models with at least one `pending` visible cell.
    PendingOnly,
    /// Show models with at least one `processing` visible cell.
    ProcessingOnly,
    /// Show models where every visible cell is `finished`.
    FinishedOnly,
    /// Show models with at least one non-finished (`pending` or `processing`) visible cell.
    IncompleteOnly,
}

/// Filtered slice of a [`BatchProgressReport`] matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct FilteredProgressMatrix<'a> {
    /// Visible runtime/profile columns `(original_col_index, column)`.
    pub columns: Vec<(usize, &'a RuntimeColumnProgress)>,
    /// Visible rows paired with cells aligned to `columns`.
    pub rows: Vec<(&'a ProgressModelRow, Vec<Option<&'a ProgressCell>>)>,
}

/// Filtered batch-level overview KPI summary (execution success, accuracy, determinism).
#[derive(Debug, Clone, PartialEq)]
pub struct BatchOverviewKpi {
    /// Total filtered `(model, runtime, profile)` cells.
    pub evaluated_cells: usize,
    /// Cells with `Supported` status.
    pub supported_cells: usize,
    /// Cells that were refused, unsupported, skipped, or failed.
    pub refused_or_failed_cells: usize,
    /// Percentage of evaluated cells with `Supported` status (`0..=100`).
    pub success_rate_pct: f64,
    /// Number of supported cells with populated answer accuracy scores.
    pub scored_cells: usize,
    /// Arithmetic mean answer accuracy across `scored_cells`.
    pub mean_accuracy_pct: Option<f64>,
    /// Median answer accuracy across `scored_cells`.
    pub median_accuracy_pct: Option<f64>,
    /// Number of verified cells whose greedy `T=0` repeats matched deterministically.
    pub deterministic_cells: usize,
    /// Number of supported cells with a `verification` payload.
    pub verified_cells: usize,
}

/// Summary KPI metrics for one `(runtime_id, profile_id)` inside a batch.
#[derive(Debug, Clone, PartialEq)]
pub struct RuntimeKpi {
    /// Runtime ID.
    pub runtime_id: String,
    /// Profile ID.
    pub profile_id: String,
    /// Display name.
    pub display_name: String,
    /// Profile name.
    pub profile_name: String,
    /// Short source commit/package version.
    pub short_sha: String,
    /// Browsable source URL.
    pub tree_url: String,
    /// Count of supported models.
    pub supported_count: usize,
    /// Total evaluated models.
    pub total_count: usize,
    /// Percentage of evaluated models supported cleanly (`0..=100`).
    pub success_rate_pct: f64,
    /// Mean 5-pillar answer accuracy percentage across supported scored models.
    pub mean_accuracy_pct: Option<f64>,
    /// Median 5-pillar answer accuracy percentage across supported scored models.
    pub median_accuracy_pct: Option<f64>,
    /// Count of supported models verified deterministic at `T=0`.
    pub deterministic_count: usize,
    /// Count of supported models with verification records.
    pub verified_count: usize,
    /// Median decode throughput (`tok/s`).
    pub median_decode_tps: f64,
    /// Median prefill throughput (`tok/s`).
    pub median_prefill_tps: f64,
    /// Peak effective DRAM bandwidth (`GB/s`).
    pub peak_bw_gbps: f64,
    /// Build + install duration in seconds.
    pub build_install_s: f64,
    /// Pure runtime-only duration in seconds.
    pub runtime_only_s: f64,
}

/// Compute aggregate execution success, answer accuracy, and determinism KPIs for filtered rows.
#[must_use]
pub fn compute_batch_overview(rows: &[RuntimeModelResult]) -> BatchOverviewKpi {
    let evaluated_cells = rows.len();
    let supported_cells = rows.iter().filter(|r| r.status.is_supported()).count();
    let refused_or_failed_cells = evaluated_cells.saturating_sub(supported_cells);
    let success_rate_pct = if evaluated_cells == 0 {
        0.0
    } else {
        #[allow(clippy::cast_precision_loss)]
        let pct = (supported_cells as f64 / evaluated_cells as f64) * 100.0;
        pct
    };

    let mut accs: Vec<f64> = rows
        .iter()
        .filter(|r| r.status.is_supported())
        .filter_map(|r| {
            r.verification
                .as_ref()
                .and_then(VerificationMetrics::answer_accuracy_pct)
        })
        .collect();
    let scored_cells = accs.len();
    let mean_accuracy_pct = mean_opt(&accs);
    let median_accuracy_pct = median_opt(&mut accs);

    let verified_cells = rows
        .iter()
        .filter(|r| r.status.is_supported() && r.verification.is_some())
        .count();
    let deterministic_cells = rows
        .iter()
        .filter(|r| {
            r.status.is_supported() && r.verification.as_ref().is_some_and(|v| v.deterministic)
        })
        .count();

    BatchOverviewKpi {
        evaluated_cells,
        supported_cells,
        refused_or_failed_cells,
        success_rate_pct,
        scored_cells,
        mean_accuracy_pct,
        median_accuracy_pct,
        deterministic_cells,
        verified_cells,
    }
}

/// Compute summary KPI cards for each selected runtime/profile.
#[must_use]
pub fn compute_runtime_kpis(report: &BatchReport, filter: &FilterState) -> Vec<RuntimeKpi> {
    filter
        .filter_runtimes(report)
        .into_iter()
        .map(|rt| build_runtime_kpi(rt, report))
        .collect()
}

fn build_runtime_kpi(rt: &RuntimeBuildRecord, report: &BatchReport) -> RuntimeKpi {
    let rows: Vec<&RuntimeModelResult> = report
        .results
        .iter()
        .filter(|r| r.runtime_id == rt.runtime_id && r.profile_id == rt.profile_id)
        .collect();
    let total_count = rows.len();
    let supported: Vec<&RuntimeModelResult> = rows
        .iter()
        .copied()
        .filter(|r| r.status.is_supported())
        .collect();
    let success_rate_pct = if total_count == 0 {
        0.0
    } else {
        #[allow(clippy::cast_precision_loss)]
        let pct = (supported.len() as f64 / total_count as f64) * 100.0;
        pct
    };

    let mut accs: Vec<f64> = supported
        .iter()
        .filter_map(|r| {
            r.verification
                .as_ref()
                .and_then(VerificationMetrics::answer_accuracy_pct)
        })
        .collect();
    let mean_accuracy_pct = mean_opt(&accs);
    let median_accuracy_pct = median_opt(&mut accs);
    let verified_count = supported
        .iter()
        .filter(|r| r.verification.is_some())
        .count();
    let deterministic_count = supported
        .iter()
        .filter(|r| r.verification.as_ref().is_some_and(|v| v.deterministic))
        .count();

    let mut decs: Vec<f64> = supported
        .iter()
        .filter_map(|r| r.stages.as_ref().map(|s| s.decode.decode_tok_per_s.mean))
        .filter(|v| *v > 0.0)
        .collect();
    let mut prefs: Vec<f64> = supported
        .iter()
        .filter_map(|r| r.stages.as_ref().map(|s| s.prefill.prefill_tok_per_s.mean))
        .filter(|v| *v > 0.0)
        .collect();
    let peak_bw = supported
        .iter()
        .filter_map(|r| r.stages.as_ref().map(|s| s.compute.effective_mem_bw_gbps))
        .fold(0.0_f64, f64::max);

    #[allow(clippy::cast_precision_loss)]
    let build_install_s = (rt.timing.build_and_install_ms() as f64) / 1000.0;
    #[allow(clippy::cast_precision_loss)]
    let runtime_only_s = (rt.timing.runtime_only_ms() as f64) / 1000.0;

    RuntimeKpi {
        runtime_id: rt.runtime_id.clone(),
        profile_id: rt.profile_id.clone(),
        display_name: rt.display_name.clone(),
        profile_name: rt.profile_display_name.clone(),
        short_sha: rt.provenance.short_sha.clone(),
        tree_url: rt.provenance.tree_url.clone(),
        supported_count: supported.len(),
        total_count,
        success_rate_pct,
        mean_accuracy_pct,
        median_accuracy_pct,
        deterministic_count,
        verified_count,
        median_decode_tps: median(&mut decs),
        median_prefill_tps: median(&mut prefs),
        peak_bw_gbps: peak_bw,
        build_install_s,
        runtime_only_s,
    }
}

/// Format compact 5-pillar summary (`R:.. M:.. C:.. I:.. T:..%`) and tooltip text.
#[must_use]
pub fn format_pillar_summary(v: &VerificationMetrics) -> Option<(String, String)> {
    let pillars = [
        ("R", "MMLU-Pro", v.mmlu_pro_pct),
        ("M", "GSM8K", v.gsm8k_pct),
        ("C", "HumanEval", v.humaneval_pct),
        ("I", "IFEval", v.ifeval_pct),
        ("T", "TruthfulQA", v.truthfulqa_pct),
    ];
    if pillars.iter().all(|(_, _, val)| val.is_none()) {
        return None;
    }
    let compact_parts: Vec<String> = pillars
        .iter()
        .map(|(k, _, val)| match val {
            Some(p) => format!("{k}:{p:.0}"),
            None => format!("{k}:—"),
        })
        .collect();
    let tip_parts: Vec<String> = pillars
        .iter()
        .map(|(_, full, val)| match val {
            Some(p) => format!("{full}: {p:.1}%"),
            None => format!("{full}: —"),
        })
        .collect();
    Some((
        format!("{}%", compact_parts.join(" ")),
        tip_parts.join(" · "),
    ))
}

fn mean_opt(vals: &[f64]) -> Option<f64> {
    if vals.is_empty() {
        None
    } else {
        #[allow(clippy::cast_precision_loss)]
        let denom = vals.len() as f64;
        Some(vals.iter().sum::<f64>() / denom)
    }
}

fn median_opt(vals: &mut [f64]) -> Option<f64> {
    if vals.is_empty() {
        None
    } else {
        Some(median(vals))
    }
}

fn median(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(f64::total_cmp);
    let mid = vals.len() / 2;
    if vals.len() % 2 == 0 {
        f64::midpoint(vals[mid - 1], vals[mid])
    } else {
        vals[mid]
    }
}

/// Format milliseconds into human-readable seconds or ms.
#[must_use]
pub fn format_duration_ms(ms: u64) -> String {
    if ms == 0 {
        return "—".to_string();
    }
    #[allow(clippy::cast_precision_loss)]
    let secs = (ms as f64) / 1000.0;
    if secs >= 60.0 {
        let mins = secs / 60.0;
        format!("{mins:.1}m ({secs:.1}s)")
    } else {
        format!("{secs:.2}s")
    }
}

/// Format status badge text and CSS class suffix.
#[must_use]
pub const fn status_badge(status: ResultStatus) -> (&'static str, &'static str) {
    match status {
        ResultStatus::Supported => ("SUPPORTED", "ok"),
        ResultStatus::UnsupportedArch => ("UNSUPPORTED ARCH", "warn"),
        ResultStatus::UnsupportedQuant => ("UNSUPPORTED QUANT", "warn"),
        ResultStatus::UnsupportedModality => ("UNSUPPORTED MODALITY", "warn"),
        ResultStatus::MemlockExceeded => ("MEMLOCK LIMIT", "err"),
        ResultStatus::BuildFailed => ("BUILD FAILED", "err"),
        ResultStatus::RuntimeError => ("RUNTIME ERROR", "err"),
        ResultStatus::Skipped => ("SKIPPED", "muted"),
    }
}

/// Summary cell in the `Modality x Runtime/Profile` capability matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct CapabilityMatrixCell {
    /// Runtime identifier.
    pub runtime_id: String,
    /// Hardware profile identifier.
    pub profile_id: String,
    /// Count of `Supported` evaluations for this modality and runtime/profile.
    pub supported_count: usize,
    /// Total evaluated results for this modality and runtime/profile.
    pub evaluated_count: usize,
    /// Mean quality/accuracy score percentage across scored supported cells.
    pub mean_quality_pct: Option<f64>,
    /// Median modality-normalized primary throughput.
    pub median_primary_throughput: Option<f64>,
    /// Short display label for the primary throughput unit.
    pub throughput_unit_label: &'static str,
}

/// Row representing one [`ModelModality`] across all selected runtime/profile columns.
#[derive(Debug, Clone, PartialEq)]
pub struct ModalityCapabilityRow {
    /// Target workload modality.
    pub modality: ModelModality,
    /// Number of catalog models tagged with this modality (matching wave/search filters).
    pub catalog_models: usize,
    /// Per-column coverage summaries aligned with [`CapabilityMatrixView::columns`].
    pub cells: Vec<CapabilityMatrixCell>,
}

/// Complete `Modality x Runtime/Profile` capability matrix view model.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CapabilityMatrixView {
    /// Column tuples: `(runtime_id, display_name, profile_id, profile_display_name)`.
    pub columns: Vec<(String, String, String, String)>,
    /// Modality rows present in the report or catalog.
    pub rows: Vec<ModalityCapabilityRow>,
}

fn result_matches_search(r: &RuntimeModelResult, q: &str) -> bool {
    q.is_empty()
        || r.model_id.to_ascii_lowercase().contains(q)
        || r.display_name.to_ascii_lowercase().contains(q)
        || r.architecture.to_ascii_lowercase().contains(q)
        || r.quantization.to_ascii_lowercase().contains(q)
        || r.family.to_ascii_lowercase().contains(q)
}

fn extract_primary_throughput_value(
    r: &RuntimeModelResult,
    modality: ModelModality,
) -> Option<f64> {
    let stages = r.stages.as_ref()?;
    if let Some(pipe) = stages.modality_pipeline.as_ref() {
        if pipe.primary_throughput.mean > 0.0 && pipe.primary_throughput.mean.is_finite() {
            return Some(pipe.primary_throughput.mean);
        }
    }
    match modality {
        ModelModality::CausalLm => {
            let v = stages.decode.decode_tok_per_s.mean;
            (v > 0.0 && v.is_finite()).then_some(v)
        }
        ModelModality::Encoder
        | ModelModality::TokenClassification
        | ModelModality::NumericalTensor => stages
            .compute
            .items_per_s
            .filter(|v| *v > 0.0 && v.is_finite()),
        _ => None,
    }
}

/// Compute a `Modality x Runtime/Profile` capability matrix summarizing coverage, quality, and
/// modality-normalized primary throughput.
#[must_use]
pub fn compute_capability_matrix(
    report: &BatchReport,
    filter: &FilterState,
) -> CapabilityMatrixView {
    let runtimes = filter.filter_runtimes(report);
    let columns: Vec<(String, String, String, String)> = runtimes
        .iter()
        .map(|rt| {
            (
                rt.runtime_id.clone(),
                rt.display_name.clone(),
                rt.profile_id.clone(),
                rt.profile_display_name.clone(),
            )
        })
        .collect();
    let q = filter.search_query.trim().to_ascii_lowercase();

    let mut rows = Vec::new();
    for modality in ModelModality::ALL {
        if let Some(fm) = filter.modality {
            if fm != modality {
                continue;
            }
        }
        let catalog_models = report
            .models
            .iter()
            .filter(|m| m.modality == modality)
            .filter(|m| filter.wave.is_none_or(|w| m.wave == w))
            .filter(|m| {
                q.is_empty()
                    || m.id.to_ascii_lowercase().contains(&q)
                    || m.display_name.to_ascii_lowercase().contains(&q)
                    || m.architecture.to_ascii_lowercase().contains(&q)
                    || m.quantization.to_ascii_lowercase().contains(&q)
                    || m.family.to_ascii_lowercase().contains(&q)
            })
            .count();
        let has_results = report
            .results
            .iter()
            .any(|r| r.resolved_modality(report) == modality);
        if catalog_models == 0 && !has_results {
            continue;
        }

        let unit_label = modality.primary_throughput_unit().label();
        let cells: Vec<CapabilityMatrixCell> = runtimes
            .iter()
            .map(|rt| {
                let matched: Vec<&RuntimeModelResult> = report
                    .results
                    .iter()
                    .filter(|r| r.runtime_id == rt.runtime_id && r.profile_id == rt.profile_id)
                    .filter(|r| r.resolved_modality(report) == modality)
                    .filter(|r| filter.wave.is_none_or(|w| r.wave == w))
                    .filter(|r| result_matches_search(r, &q))
                    .collect();
                let evaluated_count = matched.len();
                let supported: Vec<&RuntimeModelResult> = matched
                    .into_iter()
                    .filter(|r| r.status.is_supported())
                    .collect();
                let supported_count = supported.len();
                let qualities: Vec<f64> = supported
                    .iter()
                    .filter_map(|r| {
                        r.verification
                            .as_ref()
                            .and_then(VerificationMetrics::answer_accuracy_pct)
                    })
                    .collect();
                let mean_quality_pct = mean_opt(&qualities);
                let mut tps: Vec<f64> = supported
                    .iter()
                    .filter_map(|r| extract_primary_throughput_value(r, modality))
                    .collect();
                let median_primary_throughput = median_opt(&mut tps);

                CapabilityMatrixCell {
                    runtime_id: rt.runtime_id.clone(),
                    profile_id: rt.profile_id.clone(),
                    supported_count,
                    evaluated_count,
                    mean_quality_pct,
                    median_primary_throughput,
                    throughput_unit_label: unit_label,
                }
            })
            .collect();

        rows.push(ModalityCapabilityRow {
            modality,
            catalog_models,
            cells,
        });
    }

    CapabilityMatrixView { columns, rows }
}

/// Format modality-normalized primary throughput (`value ± std`, `unit`) for non-LLM rows or
/// rows carrying explicit [`ModalityPipelineMetrics`].
#[must_use]
pub fn format_primary_throughput(
    result: &RuntimeModelResult,
    modality: ModelModality,
) -> Option<(String, &'static str)> {
    let stages = result.stages.as_ref()?;
    if let Some(pipe) = stages.modality_pipeline.as_ref() {
        if pipe.primary_throughput.mean > 0.0 && pipe.primary_throughput.mean.is_finite() {
            return Some((
                format!(
                    "{:.2} ± {:.2}",
                    pipe.primary_throughput.mean, pipe.primary_throughput.stddev
                ),
                pipe.primary_unit.label(),
            ));
        }
    }
    if modality != ModelModality::CausalLm {
        if let Some(ips) = stages
            .compute
            .items_per_s
            .filter(|v| *v > 0.0 && v.is_finite())
        {
            return Some((format!("{ips:.2}"), ThroughputUnit::ItemsPerSec.label()));
        }
    }
    None
}

/// Format compact pipeline sub-stage timings (`Enc · Solve · Dec · Post · MTP`) for display.
#[must_use]
pub fn format_pipeline_sub_stages(pipeline: &ModalityPipelineMetrics) -> Option<String> {
    let mut parts = Vec::new();
    if let Some(v) = pipeline.conditioning_encode_ms.filter(|x| x.is_finite()) {
        parts.push(format!("Enc {v:.1}ms"));
    }
    if let Some(v) = pipeline.iterative_solve_ms.filter(|x| x.is_finite()) {
        parts.push(format!("Solve {v:.1}ms"));
    }
    if let Some(v) = pipeline.synthesis_decode_ms.filter(|x| x.is_finite()) {
        parts.push(format!("Dec {v:.1}ms"));
    }
    if let Some(v) = pipeline.postprocess_sanitize_ms.filter(|x| x.is_finite()) {
        parts.push(format!("Post {v:.1}ms"));
    }
    if let Some(v) = pipeline.speculative_accept_rate.filter(|x| x.is_finite()) {
        parts.push(format!("MTP {:.0}%", v * 100.0));
    }
    if let Some(v) = pipeline.speculative_speedup_x.filter(|x| x.is_finite()) {
        parts.push(format!("{v:.2}×"));
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(" · "))
    }
}

/// Validate a batch ID and artifact relative path, returning `/data/batches/<batch_id>/<rel_path>`.
#[must_use]
pub fn artifact_data_url(batch_id: &str, rel_path: &str) -> Option<String> {
    if batch_id.is_empty()
        || batch_id.contains('/')
        || batch_id.contains('\\')
        || batch_id.contains("..")
        || batch_id.bytes().any(|b| b < 0x20 || b == 0x7f)
    {
        return None;
    }
    if !validate_artifact_rel_path(rel_path) {
        return None;
    }
    Some(format!("/data/batches/{batch_id}/{rel_path}"))
}

/// Orthographically project bounded 3D preview vertices into SVG coordinates inside `[-88, 88]`.
#[must_use]
pub fn project_3d_points_svg(points: &[[f32; 3]], mode: &str) -> Vec<(f32, f32)> {
    let projected: Vec<(f32, f32)> = points
        .iter()
        .take(256)
        .filter(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
        .map(|&[x, y, z]| match mode {
            "front" => (x, -y),
            "top" => (x, z),
            "right" => (z, -y),
            _ => ((x - z) * 0.866_025_4, f32::midpoint(x, z) - y),
        })
        .collect();
    if projected.is_empty() {
        return Vec::new();
    }

    let (mut min_x, mut max_x) = (projected[0].0, projected[0].0);
    let (mut min_y, mut max_y) = (projected[0].1, projected[0].1);
    for &(px, py) in &projected {
        min_x = min_x.min(px);
        max_x = max_x.max(px);
        min_y = min_y.min(py);
        max_y = max_y.max(py);
    }
    let center_x = f32::midpoint(min_x, max_x);
    let center_y = f32::midpoint(min_y, max_y);
    let half_extent = ((max_x - min_x) * 0.5).max((max_y - min_y) * 0.5);
    if half_extent < 1e-6 {
        return projected.into_iter().map(|_| (0.0, 0.0)).collect();
    }
    let scale = 88.0 / half_extent;
    projected
        .into_iter()
        .map(|(px, py)| ((px - center_x) * scale, (py - center_y) * scale))
        .collect()
}

/// Format comparison transition badge text and CSS class suffix.
#[must_use]
pub const fn transition_badge(transition: ComparisonTransition) -> (&'static str, &'static str) {
    match transition {
        ComparisonTransition::Improved => ("IMPROVED", "ok"),
        ComparisonTransition::Regressed => ("REGRESSED", "err"),
        ComparisonTransition::NewlySupported => ("NEWLY SUPPORTED", "ok"),
        ComparisonTransition::NewlyBroken => ("NEWLY BROKEN", "err"),
        ComparisonTransition::Stable => ("STABLE", "muted"),
        ComparisonTransition::UnchangedUnsupported => ("UNSUPPORTED", "muted"),
    }
}

/// Filter a [`BatchComparison`] by active [`FilterState`], sorted by model name then runtime.
#[must_use]
pub fn filter_comparison<'a>(
    cmp: &'a BatchComparison,
    filter: &FilterState,
) -> Vec<&'a mu_bench_schema::ModelRegressionDelta> {
    let q = filter.search_query.trim().to_ascii_lowercase();
    let mut rows: Vec<&'a mu_bench_schema::ModelRegressionDelta> = cmp
        .deltas
        .iter()
        .filter(|d| filter.selected_runtimes.contains(&d.runtime_id))
        .filter(|d| {
            q.is_empty()
                || d.model_id.to_ascii_lowercase().contains(&q)
                || d.display_name.to_ascii_lowercase().contains(&q)
                || d.runtime_id.to_ascii_lowercase().contains(&q)
        })
        .collect();
    rows.sort_by(|a, b| {
        cmp_model_runtime_key(
            &a.display_name,
            &a.model_id,
            &a.runtime_id,
            &a.profile_id,
            &b.display_name,
            &b.model_id,
            &b.runtime_id,
            &b.profile_id,
        )
    });
    rows
}

/// Format live cell progress badge text (`pending` / `processing` / `finished`) and CSS suffix.
#[must_use]
pub const fn progress_badge(status: CellProgressStatus) -> (&'static str, &'static str) {
    match status {
        CellProgressStatus::Pending => ("pending", "pending"),
        CellProgressStatus::Processing => ("processing", "processing"),
        CellProgressStatus::Finished => ("finished", "finished"),
    }
}

/// Filter a [`BatchProgressReport`] matrix by active runtime chips, wave, search query, and row state.
#[must_use]
pub fn filter_progress_matrix<'a>(
    progress: &'a BatchProgressReport,
    filter: &FilterState,
    row_filter: ProgressRowFilter,
) -> FilteredProgressMatrix<'a> {
    let columns: Vec<(usize, &'a RuntimeColumnProgress)> = progress
        .columns
        .iter()
        .enumerate()
        .filter(|(_, col)| filter.selected_runtimes.contains(&col.runtime_id))
        .collect();

    let q = filter.search_query.trim().to_ascii_lowercase();
    let mut rows = Vec::new();
    for row in &progress.rows {
        if let Some(w) = filter.wave {
            if row.wave != w {
                continue;
            }
        }
        if !q.is_empty() {
            let hit = row.model_id.to_ascii_lowercase().contains(&q)
                || row.display_name.to_ascii_lowercase().contains(&q)
                || row.quantization.to_ascii_lowercase().contains(&q)
                || row.family.to_ascii_lowercase().contains(&q);
            if !hit {
                continue;
            }
        }

        let aligned_cells: Vec<Option<&'a ProgressCell>> = columns
            .iter()
            .map(|(col_idx, col)| {
                row.cells
                    .get(*col_idx)
                    .filter(|c| c.runtime_id == col.runtime_id && c.profile_id == col.profile_id)
                    .or_else(|| {
                        row.cells.iter().find(|c| {
                            c.runtime_id == col.runtime_id && c.profile_id == col.profile_id
                        })
                    })
            })
            .collect();

        let keep = match row_filter {
            ProgressRowFilter::All => true,
            ProgressRowFilter::PendingOnly => aligned_cells
                .iter()
                .flatten()
                .any(|c| c.status == CellProgressStatus::Pending),
            ProgressRowFilter::ProcessingOnly => aligned_cells
                .iter()
                .flatten()
                .any(|c| c.status == CellProgressStatus::Processing),
            ProgressRowFilter::FinishedOnly => {
                !aligned_cells.is_empty()
                    && aligned_cells
                        .iter()
                        .all(|c| c.is_some_and(|cell| cell.status == CellProgressStatus::Finished))
            }
            ProgressRowFilter::IncompleteOnly => aligned_cells
                .iter()
                .flatten()
                .any(|c| c.status != CellProgressStatus::Finished),
        };
        if keep {
            rows.push((row, aligned_cells));
        }
    }

    FilteredProgressMatrix { columns, rows }
}

/// Return `true` when the frontend should fetch `results.json` and `index.json` alongside `progress.json`.
#[must_use]
pub fn should_refresh_results(
    progress: &BatchProgressReport,
    prev_finished: usize,
    have_results: usize,
    have_runtimes: usize,
) -> bool {
    !progress.state.is_running()
        || progress.finished_cells != prev_finished
        || have_results < progress.finished_cells
        || (have_runtimes == 0 && !progress.columns.is_empty())
}

/// Summarize currently executing column(s) for display in the live campaign banner.
#[must_use]
pub fn summarize_active_execution(progress: &BatchProgressReport) -> Option<String> {
    let active: Vec<String> = progress
        .columns
        .iter()
        .filter(|c| c.status == CellProgressStatus::Processing)
        .map(|c| match (&c.active_phase, &c.active_model_id) {
            (Some(phase), Some(model_id)) => {
                format!(
                    "{phase} {model_id} · {} ({})",
                    c.runtime_display_name, c.profile_display_name
                )
            }
            (Some(phase), None) => {
                format!(
                    "{phase} · {} ({})",
                    c.runtime_display_name, c.profile_display_name
                )
            }
            _ => format!("{} ({})", c.runtime_display_name, c.profile_display_name),
        })
        .collect();
    if active.is_empty() {
        None
    } else {
        Some(active.join(" | "))
    }
}

/// Joined evaluation prompt, expected answer, captured output, and verdict for human review.
#[derive(Debug, Clone, PartialEq)]
pub struct EvalReviewRow {
    /// Evaluation item identifier.
    pub id: String,
    /// Canonical suite identifier (`mmlu_pro`, `gsm8k`, `humaneval`, `ifeval`, `truthfulqa`, or modality name).
    pub suite: String,
    /// Capability pillar category or modality label.
    pub category: String,
    /// Deterministic scoring rule or metric name.
    pub scoring_method: String,
    /// Prompt sent to the runtime.
    pub prompt: String,
    /// Expected answer or verifiable constraint specification.
    pub expected_answer: String,
    /// Sanitized raw output generated by the runtime.
    pub output: String,
    /// Whether deterministic scoring graded `output` as passing.
    pub passed: bool,
    /// Optional modality tag for multimodal evaluation items.
    pub modality: Option<ModelModality>,
    /// Optional formatted quantitative metric summary (`metric = value (cmp threshold)`).
    pub metric_summary: Option<String>,
    /// Optional bounded review sample artifacts stored under the batch directory / S3.
    pub artifacts: Vec<ReviewArtifactRef>,
}

/// Return `true` when `result` carries persisted per-item evaluation outputs for human review.
#[must_use]
pub fn has_eval_outputs(result: &RuntimeModelResult) -> bool {
    result
        .verification
        .as_ref()
        .is_some_and(|v| !v.items.is_empty())
}

/// Join a cell's persisted `verification.items` with the batch `eval_suite` and `modality_eval_suite`
/// (falling back to the embedded canonical suites for older or partial snapshots).
#[must_use]
pub fn resolve_eval_review_rows(
    report: &BatchReport,
    result: &RuntimeModelResult,
) -> Vec<EvalReviewRow> {
    let Some(verif) = result.verification.as_ref() else {
        return Vec::new();
    };
    if verif.items.is_empty() {
        return Vec::new();
    }

    let fallback_suite;
    let suite_slice: &[EvalDatasetItem] = if report.eval_suite.is_empty() {
        fallback_suite = default_eval_suite();
        &fallback_suite
    } else {
        &report.eval_suite
    };

    let by_id: BTreeMap<&str, &EvalDatasetItem> = suite_slice
        .iter()
        .map(|item| (item.id.as_str(), item))
        .collect();

    let mut combined_mod_suite: Vec<ModalityEvalItem> = if report.modality_eval_suite.is_empty() {
        default_modality_eval_suite()
    } else {
        report.modality_eval_suite.clone()
    };
    combined_mod_suite.extend(default_qoe_eval_suite());
    combined_mod_suite.extend(default_cad_dfm_eval_suite());
    combined_mod_suite.extend(default_specialized_eval_suite());

    let mut mod_by_id: BTreeMap<&str, &ModalityEvalItem> = BTreeMap::new();
    for item in &combined_mod_suite {
        mod_by_id.entry(item.id.as_str()).or_insert(item);
    }

    verif
        .items
        .iter()
        .map(|verdict| {
            let meta = by_id.get(verdict.id.as_str()).copied();
            let mod_meta = mod_by_id.get(verdict.id.as_str()).copied();

            let (suite, category, scoring_method, prompt, expected_answer) = if let Some(m) = meta {
                (
                    m.suite.clone(),
                    m.category.clone(),
                    m.scoring_method.clone(),
                    m.prompt.clone(),
                    m.expected_answer.clone(),
                )
            } else if let Some(mm) = mod_meta {
                let cmp = if mm.lower_is_better { "<=" } else { ">=" };
                (
                    mm.modality.as_str().to_string(),
                    mm.modality.short_label().to_string(),
                    mm.metric_name.clone(),
                    mm.prompt.clone(),
                    format!("{} {cmp} {:.4}", mm.metric_name, mm.pass_threshold),
                )
            } else {
                (
                    "unknown".to_string(),
                    "Evaluation".to_string(),
                    verdict
                        .metric_name
                        .clone()
                        .unwrap_or_else(|| "unknown".to_string()),
                    String::new(),
                    String::new(),
                )
            };

            let modality = verdict.modality.or_else(|| mod_meta.map(|mm| mm.modality));
            let metric_summary = match (verdict.metric_name.as_deref(), verdict.metric_value) {
                (Some(name), Some(val)) if val.is_finite() => {
                    let thr = verdict
                        .threshold
                        .or_else(|| mod_meta.map(|mm| mm.pass_threshold));
                    if let Some(t) = thr.filter(|x| x.is_finite()) {
                        let cmp = if mod_meta.is_some_and(|mm| mm.lower_is_better) {
                            "<="
                        } else {
                            ">="
                        };
                        Some(format!("{name} = {val:.4} ({cmp} {t:.4})"))
                    } else {
                        Some(format!("{name} = {val:.4}"))
                    }
                }
                _ => None,
            };

            EvalReviewRow {
                id: verdict.id.clone(),
                suite,
                category,
                scoring_method,
                prompt,
                expected_answer,
                output: verdict.output.clone(),
                passed: verdict.passed,
                modality,
                metric_summary,
                artifacts: verdict.artifacts.clone(),
            }
        })
        .collect()
}

/// Build a pre-filled GitHub issue URL allowing reviewers to challenge a verdict or expectation.
#[must_use]
pub fn build_challenge_issue_url(
    batch_id: &str,
    result: &RuntimeModelResult,
    row: &EvalReviewRow,
) -> String {
    use std::fmt::Write as _;

    let verdict_str = if row.passed { "PASS" } else { "FAIL" };
    let title = format!(
        "[Eval Challenge] {}: {} on {} ({}/{}) -> {}",
        row.id, result.model_id, result.runtime_id, result.profile_id, batch_id, verdict_str
    );
    let output_display = if row.output.trim().is_empty() {
        "(empty output)"
    } else {
        row.output.as_str()
    };
    let mut extra_meta = String::new();
    if let Some(modality) = row.modality {
        let _ = writeln!(extra_meta, "- **Modality**: `{}`", modality.as_str());
    }
    if let Some(metric) = row.metric_summary.as_deref() {
        let _ = writeln!(extra_meta, "- **Quantitative Metric**: `{metric}`");
    }
    if !row.artifacts.is_empty() {
        let _ = writeln!(extra_meta, "- **Sample Artifacts**:");
        for art in &row.artifacts {
            let _ = writeln!(
                extra_meta,
                "  - `{}` (`{}`, {} bytes, `sha256:{}`)",
                art.rel_path, art.mime_type, art.byte_len, art.sha256
            );
        }
    }
    let body = format!(
        "### Evaluation Verdict Challenge\n\n\
         - **Batch**: `{batch_id}`\n\
         - **Model**: `{}` (`{}`, `{}`)\n\
         - **Runtime / Profile**: `{}` / `{}`\n\
         - **Item ID**: `{}` (`{}` · `{}`)\n\
         - **Current Verdict**: `{verdict_str}`\n\
         {extra_meta}\n\
         **Prompt**:\n```\n{}\n```\n\n\
         **Expected Answer / Rule** (`{}`):\n```\n{}\n```\n\n\
         **Captured Output**:\n```\n{output_display}\n```\n\n\
         ### Proposed Expectation / Scoring Fix\n\
         Describe why the current verdict is invalid or partial and what updated `expected_answer` or scoring rule should apply for `mu-bench-runner rescore-batch --batch-id {batch_id}`:\n",
        result.model_id,
        result.display_name,
        result.quantization,
        result.runtime_id,
        result.profile_id,
        row.id,
        row.suite,
        row.scoring_method,
        row.prompt,
        row.scoring_method,
        row.expected_answer,
    );

    format!(
        "https://github.com/LMA1980/mu-bench/issues/new?labels={}&title={}&body={}",
        percent_encode_rfc3986("question,area:config"),
        percent_encode_rfc3986(&title),
        percent_encode_rfc3986(&body),
    )
}

fn percent_encode_rfc3986(input: &str) -> String {
    use std::fmt::Write as _;

    let mut out = String::with_capacity(input.len());
    for byte in input.as_bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(*byte));
        } else {
            let _ = write!(out, "%{byte:02X}");
        }
    }
    out
}

/// Compute normalized percentage bar width (`0..=100`) for stage visualization.
#[must_use]
pub fn bar_pct(value: f64, max_val: f64) -> f64 {
    if max_val <= 0.0 || value <= 0.0 {
        0.0
    } else {
        ((value / max_val) * 100.0).clamp(2.0, 100.0)
    }
}

/// Compact `QoE` / `DFM` / specialized metric badge rendered in scorecard columns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QoeScoreBadge {
    /// Short metric label (e.g. `lpips 0.12`).
    pub label: String,
    /// True when the evaluated gate passed.
    pub passed: bool,
}

/// Collect up to 4 compact `QoE` / `DFM` / specialized gate badges for a modality row across
/// the currently filtered results.
#[must_use]
pub fn collect_qoe_badges(
    report: &BatchReport,
    filter: &FilterState,
    modality: ModelModality,
) -> Vec<QoeScoreBadge> {
    let mut by_metric: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for res in &report.results {
        if !filter.selected_runtimes.contains(&res.runtime_id) {
            continue;
        }
        if filter.wave.is_some_and(|w| res.wave != w) {
            continue;
        }
        if res.resolved_modality(report) != modality {
            continue;
        }
        let Some(verif) = res.verification.as_ref() else {
            continue;
        };
        for item in &verif.items {
            let Some(name) = item.metric_name.as_deref() else {
                continue;
            };
            let entry = by_metric.entry(name.to_string()).or_insert((0, 0));
            if item.passed {
                entry.0 += 1;
            }
            entry.1 += 1;
        }
    }
    by_metric
        .into_iter()
        .take(4)
        .map(|(name, (passed, total))| QoeScoreBadge {
            label: format!("{name} {passed}/{total}"),
            passed: passed == total && total > 0,
        })
        .collect()
}

/// Clamp before/after split-slider percentage cleanly to `[0.0, 100.0]`.
#[must_use]
pub fn clamp_split_pct(raw: f64) -> f64 {
    if raw.is_finite() {
        raw.clamp(0.0, 100.0)
    } else {
        50.0
    }
}

/// Format CAD DFM pass/fail badge text, CSS class suffix, and warning summary.
#[must_use]
pub fn format_dfm_badge(art: &ReviewArtifactRef) -> Option<(&'static str, &'static str, String)> {
    let passed = art.dfm_passed?;
    let warnings = art.dfm_warnings.unwrap_or(0);
    if passed {
        Some(("DFM PASS", "ok", format!("{warnings} warnings")))
    } else {
        Some(("DFM FAIL", "err", format!("{warnings} warnings")))
    }
}

/// Format red (added) and blue (removed) volumetric STL revision diff percentages.
#[must_use]
pub fn format_stl_diff_summary(art: &ReviewArtifactRef) -> (String, String) {
    let added = art
        .stl_added_pct
        .filter(|v| v.is_finite())
        .map_or_else(|| "—".to_string(), |v| format!("+{v:.2}%"));
    let removed = art
        .stl_removed_pct
        .filter(|v| v.is_finite())
        .map_or_else(|| "—".to_string(), |v| format!("-{v:.2}%"));
    (added, removed)
}

/// Format a selectable Z-height cross-section slice label in millimeters.
#[must_use]
pub fn format_z_slice_label(height_mm: f32) -> String {
    if height_mm.is_finite() {
        format!("z={height_mm:.1}mm")
    } else {
        "z=—".to_string()
    }
}
