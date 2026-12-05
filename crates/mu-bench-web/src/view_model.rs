//! Pure view-model helpers, KPI aggregation, and formatting for `mu-bench-web`.

use mu_bench_schema::{
    BatchComparison, BatchReport, ComparisonTransition, FilterState, ResultStatus,
    RuntimeBuildRecord, RuntimeModelResult, cmp_model_runtime_key,
};

/// Active navigation tab in the benchmark portal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PortalTab {
    /// Stage-split (`Load · Prefill · Compute · Decode`) table & SVG charts.
    #[default]
    Stages,
    /// Monthly improvements vs. regressions across batches.
    History,
    /// Source provenance, technical configurations, and reproduction commands.
    Reproduce,
    /// Raw JSON/CSV downloads and lockfile inspector.
    RawData,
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
    let total_count = rows.len().max(report.models.len());
    let supported: Vec<&RuntimeModelResult> = rows
        .iter()
        .copied()
        .filter(|r| r.status.is_supported())
        .collect();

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
        median_decode_tps: median(&mut decs),
        median_prefill_tps: median(&mut prefs),
        peak_bw_gbps: peak_bw,
        build_install_s,
        runtime_only_s,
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
        ResultStatus::MemlockExceeded => ("MEMLOCK LIMIT", "err"),
        ResultStatus::BuildFailed => ("BUILD FAILED", "err"),
        ResultStatus::RuntimeError => ("RUNTIME ERROR", "err"),
        ResultStatus::Skipped => ("SKIPPED", "muted"),
    }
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

/// Compute normalized percentage bar width (`0..=100`) for stage visualization.
#[must_use]
pub fn bar_pct(value: f64, max_val: f64) -> f64 {
    if max_val <= 0.0 || value <= 0.0 {
        0.0
    } else {
        ((value / max_val) * 100.0).clamp(2.0, 100.0)
    }
}
