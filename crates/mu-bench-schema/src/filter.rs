//! Dashboard filtering state defaulting to the latest batch and all runtimes selected.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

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
    /// Execution status filter.
    pub status: StatusFilter,
    /// Case-insensitive model/arch/quant search query.
    pub search_query: String,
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

    /// Filter `(model, runtime, profile)` result rows according to current filter criteria.
    #[must_use]
    pub fn filter_results<'a>(&self, report: &'a BatchReport) -> Vec<&'a RuntimeModelResult> {
        let query = self.search_query.trim().to_ascii_lowercase();
        report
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
            .collect()
    }
}
