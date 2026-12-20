//! Dashboard filtering state defaulting to the latest batch and all runtimes selected.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::config::ModelModality;
use crate::history::BatchIndex;
use crate::provenance::{BatchReport, RuntimeBuildRecord, RuntimeModelResult};

/// Filter mode for benchmark execution status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatusFilter {
    /// Show all results (supported and refusals/errors).
    #[default]
    All,
    /// Show only supported benchmarked rows.
    SupportedOnly,
    /// Show only unsupported/refused/failed rows.
    FailuresOnly,
}

/// Interactive batch & runtime filter state used by the UI and CSV exporter.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct FilterState {
    /// Selected batch identifier (defaults to `BatchIndex::latest_batch_id`).
    pub batch_id: String,
    /// Optional baseline batch identifier for improvement vs. regression comparison.
    pub baseline_batch_id: Option<String>,
    /// Selected runtime IDs (by default, **all** runtimes in the batch are selected).
    pub selected_runtimes: BTreeSet<String>,
    /// Optional wave filter (`1..=8`).
    pub wave: Option<u8>,
    /// Optional modality filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modality: Option<ModelModality>,
    /// Execution status filter.
    pub status: StatusFilter,
    /// Case-insensitive model/arch/quant search query.
    pub search_query: String,
}

fn cmp_ascii_case_insensitive(lhs: &str, rhs: &str) -> std::cmp::Ordering {
    lhs.bytes()
        .map(|b| b.to_ascii_lowercase())
        .cmp(rhs.bytes().map(|b| b.to_ascii_lowercase()))
}

/// Compare two benchmark rows by model name (`display_name`, case-insensitive, then exact and
/// `model_id`), then by runtime (`runtime_id`, then `profile_id`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn cmp_model_runtime_key(
    display_a: &str,
    model_id_a: &str,
    runtime_a: &str,
    profile_a: &str,
    display_b: &str,
    model_id_b: &str,
    runtime_b: &str,
    profile_b: &str,
) -> std::cmp::Ordering {
    cmp_ascii_case_insensitive(display_a, display_b)
        .then_with(|| display_a.cmp(display_b))
        .then_with(|| model_id_a.cmp(model_id_b))
        .then_with(|| cmp_ascii_case_insensitive(runtime_a, runtime_b))
        .then_with(|| runtime_a.cmp(runtime_b))
        .then_with(|| cmp_ascii_case_insensitive(profile_a, profile_b))
        .then_with(|| profile_a.cmp(profile_b))
}

/// Compare two [`RuntimeModelResult`] rows by model name (`display_name`, then `model_id`),
/// then by runtime (`runtime_id`, then `profile_id`).
#[must_use]
pub fn cmp_model_then_runtime(
    a: &RuntimeModelResult,
    b: &RuntimeModelResult,
) -> std::cmp::Ordering {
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
}

/// Filter `(model, runtime, profile)` result rows according to current filter criteria,
/// sorted by model name then runtime and profile.
#[must_use]
pub fn filter_results_sorted<'a>(
    filter: &FilterState,
    report: &'a BatchReport,
) -> Vec<&'a RuntimeModelResult> {
    filter.filter_results(report)
}

impl FilterState {
    /// Construct initial state from a [`BatchIndex`] and loaded [`BatchReport`],
    /// defaulting to the latest batch and **all** runtimes selected.
    #[must_use]
    pub fn from_index_and_report(index: &BatchIndex, report: &BatchReport) -> Self {
        let selected_runtimes: BTreeSet<String> = report
            .runtimes
            .iter()
            .map(|r| r.runtime_id.clone())
            .collect();
        let baseline_batch_id = index
            .batches
            .iter()
            .find(|b| b.batch_id != report.batch_id)
            .map(|b| b.batch_id.clone());
        Self {
            batch_id: report.batch_id.clone(),
            baseline_batch_id,
            selected_runtimes,
            wave: None,
            modality: None,
            status: StatusFilter::All,
            search_query: String::new(),
        }
    }

    /// Select every runtime present in `report`.
    pub fn select_all_runtimes(&mut self, report: &BatchReport) {
        self.selected_runtimes = report
            .runtimes
            .iter()
            .map(|r| r.runtime_id.clone())
            .collect();
    }

    /// Toggle a single runtime ID in `selected_runtimes`.
    pub fn toggle_runtime(&mut self, runtime_id: &str) {
        if !self.selected_runtimes.remove(runtime_id) {
            self.selected_runtimes.insert(runtime_id.to_string());
        }
    }

    /// Isolate a single runtime ID (`Only` button behavior).
    pub fn select_only_runtime(&mut self, runtime_id: &str) {
        self.selected_runtimes.clear();
        self.selected_runtimes.insert(runtime_id.to_string());
    }

    /// Filter runtime build records matching `selected_runtimes`.
    #[must_use]
    pub fn filter_runtimes<'a>(&self, report: &'a BatchReport) -> Vec<&'a RuntimeBuildRecord> {
        report
            .runtimes
            .iter()
            .filter(|rt| self.selected_runtimes.contains(&rt.runtime_id))
            .collect()
    }

    /// Filter `(model, runtime, profile)` result rows according to current filter criteria,
    /// sorted by model name (`display_name`), then runtime (`runtime_id`), then profile.
    #[must_use]
    pub fn filter_results<'a>(&self, report: &'a BatchReport) -> Vec<&'a RuntimeModelResult> {
        let query = self.search_query.trim().to_ascii_lowercase();
        let mut rows: Vec<&'a RuntimeModelResult> = report
            .results
            .iter()
            .filter(|res| {
                if !self.selected_runtimes.contains(&res.runtime_id) {
                    return false;
                }
                if let Some(wave) = self.wave {
                    if res.wave != wave {
                        return false;
                    }
                }
                if let Some(modality) = self.modality {
                    if res.resolved_modality(report) != modality {
                        return false;
                    }
                }
                match self.status {
                    StatusFilter::All => {}
                    StatusFilter::SupportedOnly => {
                        if !res.status.is_supported() {
                            return false;
                        }
                    }
                    StatusFilter::FailuresOnly => {
                        if res.status.is_supported() {
                            return false;
                        }
                    }
                }
                if !query.is_empty() {
                    let hay = format!(
                        "{} {} {} {} {} {}",
                        res.model_id,
                        res.display_name,
                        res.family,
                        res.architecture,
                        res.quantization,
                        res.runtime_id
                    )
                    .to_ascii_lowercase();
                    if !hay.contains(&query) {
                        return false;
                    }
                }
                true
            })
            .collect();
        rows.sort_by(|a, b| cmp_model_then_runtime(a, b));
        rows
    }
}
