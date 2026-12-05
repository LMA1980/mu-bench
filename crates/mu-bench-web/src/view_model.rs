//! Pure view-model helpers, KPI aggregation, and formatting for `mu-bench-web`.

use mu_bench_schema::{
    BatchComparison, BatchProgressReport, BatchReport, CellProgressStatus, ComparisonTransition,
    FilterState, ProgressCell, ProgressModelRow, ResultStatus, RuntimeBuildRecord,
    RuntimeColumnProgress, RuntimeModelResult, cmp_model_runtime_key,
};

/// Active navigation tab in the benchmark portal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PortalTab {
    /// Stage-split (`Load · Prefill · Compute · Decode`) table & SVG charts.
    #[default]
    Stages,
    /// Live batch execution progress matrix (`models x runtime/profiles`).
    Progress,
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
            Self::Progress => "progress",
            Self::History => "history",
            Self::Reproduce => "reproduce",
            Self::RawData => "raw",
        }
    }

    /// Parse query-string tab selector (`?tab=...`), defaulting to [`PortalTab::Stages`].
    #[must_use]
    pub fn from_query_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "progress" => Self::Progress,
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

/// Compute normalized percentage bar width (`0..=100`) for stage visualization.
#[must_use]
pub fn bar_pct(value: f64, max_val: f64) -> f64 {
    if max_val <= 0.0 || value <= 0.0 {
        0.0
    } else {
        ((value / max_val) * 100.0).clamp(2.0, 100.0)
    }
}
