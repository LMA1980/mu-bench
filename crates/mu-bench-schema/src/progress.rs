//! Live and retrospective batch progress matrix schemas (`progress.json`).

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::config::{ModelCatalog, ModelEntry, RuntimeEntry, RuntimeRegistry};
use crate::filter::cmp_model_runtime_key;
use crate::metrics::ResultStatus;
use crate::provenance::BatchReport;

/// Execution status of a single `(model, runtime, profile)` cell or runtime column.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CellProgressStatus {
    /// Queued and waiting to execute.
    #[default]
    Pending,
    /// Currently fetching, building, configuring, or benchmarking.
    Processing,
    /// Completed (supported, failed, or structurally skipped).
    Finished,
}

impl CellProgressStatus {
    /// Stable lowercase label string for UI display and JSON badges.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Processing => "processing",
            Self::Finished => "finished",
        }
    }
}

/// Overall lifecycle state of a benchmark batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchLifecycleState {
    /// Campaign is actively executing on the target board.
    Running,
    /// Campaign finished and final artifacts were published.
    #[default]
    Finished,
}

impl BatchLifecycleState {
    /// Return `true` when the batch is currently executing.
    #[must_use]
    pub const fn is_running(self) -> bool {
        matches!(self, Self::Running)
    }

    /// Stable lowercase label string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Finished => "finished",
        }
    }
}

/// Inputs for initializing a [`BatchProgressReport`] from catalogs and prior results.
#[derive(Debug, Clone, Copy)]
pub struct ProgressInit<'a> {
    /// Batch identifier (`YYYY-MM`).
    pub batch_id: &'a str,
    /// Initial lifecycle state.
    pub state: BatchLifecycleState,
    /// RFC-3339 timestamp for `started_at_utc` and `updated_at_utc`.
    pub now_utc: &'a str,
    /// Runtimes targeted in this run.
    pub selected_runtimes: &'a [RuntimeEntry],
    /// Models targeted in this run.
    pub selected_models: &'a [ModelEntry],
    /// Optional prior results (`results.json` + `checkpoint.json`).
    pub prev_report: Option<&'a BatchReport>,
    /// Full model catalog for enriching metadata on historical entries.
    pub catalog: &'a ModelCatalog,
    /// Full runtime registry for enriching names on historical entries.
    pub registry: &'a RuntimeRegistry,
    /// When `true` (`--resume`), previously recorded targeted cells stay [`CellProgressStatus::Finished`].
    pub preserve_selected_existing: bool,
}

/// Column header and active lifecycle stage for a runtime/profile pair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeColumnProgress {
    /// Canonical runtime identifier.
    pub runtime_id: String,
    /// Human-readable runtime name.
    pub runtime_display_name: String,
    /// Profile identifier within the runtime.
    pub profile_id: String,
    /// Human-readable profile name.
    pub profile_display_name: String,
    /// Aggregate status for this column (`pending`, `processing`, `finished`).
    #[serde(default)]
    pub status: CellProgressStatus,
    /// Current workflow phase (`fetch`, `build`, `install`, `configure`, `execute`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_phase: Option<String>,
    /// Model currently executing under this runtime/profile, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_model_id: Option<String>,
}

/// Single `(model, runtime, profile)` matrix cell state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgressCell {
    /// Runtime identifier matching its column.
    pub runtime_id: String,
    /// Profile identifier matching its column.
    pub profile_id: String,
    /// Progress state (`pending`, `processing`, `finished`).
    #[serde(default)]
    pub status: CellProgressStatus,
    /// Terminal benchmark outcome once `status == CellProgressStatus::Finished`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_status: Option<ResultStatus>,
    /// Last RFC-3339 update timestamp for this cell.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at_utc: Option<String>,
}

/// One model row in the batch progress matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgressModelRow {
    /// Canonical model identifier.
    pub model_id: String,
    /// Human-readable model display name.
    pub display_name: String,
    /// Evaluation wave (`1..=8`).
    pub wave: u8,
    /// Model family description.
    #[serde(default)]
    pub family: String,
    /// Quantization format.
    pub quantization: String,
    /// Approximate size in GiB.
    pub size_gib: f64,
    /// Cells ordered canonically by `(runtime_id, profile_id)` matching `columns`.
    #[serde(default)]
    pub cells: Vec<ProgressCell>,
}

/// Live or completed batch execution progress matrix (`batches/<id>/progress.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchProgressReport {
    /// Schema version (`1.0.0`).
    pub schema_version: String,
    /// Batch identifier (`YYYY-MM`).
    pub batch_id: String,
    /// Lifecycle state (`running` or `finished`).
    #[serde(default)]
    pub state: BatchLifecycleState,
    /// Timestamp when batch tracking started.
    pub started_at_utc: String,
    /// Timestamp of most recent progress update.
    pub updated_at_utc: String,
    /// Total cells in the matrix (`rows.len() * columns.len()`).
    pub total_cells: usize,
    /// Number of `pending` cells.
    pub pending_cells: usize,
    /// Number of `processing` cells.
    pub processing_cells: usize,
    /// Number of `finished` cells.
    pub finished_cells: usize,
    /// Runtime/profile columns sorted by `(runtime_id, profile_id)`.
    #[serde(default)]
    pub columns: Vec<RuntimeColumnProgress>,
    /// Model rows sorted by model display name then model ID.
    #[serde(default)]
    pub rows: Vec<ProgressModelRow>,
}

impl BatchProgressReport {
    /// Recompute aggregate cell counts from `self.rows`.
    pub fn recompute_counts(&mut self) {
        let mut total = 0_usize;
        let mut pending = 0_usize;
        let mut processing = 0_usize;
        let mut finished = 0_usize;
        for row in &self.rows {
            for cell in &row.cells {
                total += 1;
                match cell.status {
                    CellProgressStatus::Pending => pending += 1,
                    CellProgressStatus::Processing => processing += 1,
                    CellProgressStatus::Finished => finished += 1,
                }
            }
        }
        self.total_cells = total;
        self.pending_cells = pending;
        self.processing_cells = processing;
        self.finished_cells = finished;
    }

    /// Construct a canonical matrix from selected runtimes/models plus any prior batch report.
    #[must_use]
    pub fn from_catalog_and_report(init: ProgressInit<'_>) -> Self {
        let mut col_map: BTreeMap<(String, String), (String, String)> = BTreeMap::new();
        let mut selected_col_keys: HashSet<(String, String)> = HashSet::new();
        for rt in init.selected_runtimes {
            for prof in &rt.profiles {
                let key = (rt.id.clone(), prof.id.clone());
                col_map.insert(
                    key.clone(),
                    (rt.display_name.clone(), prof.display_name.clone()),
                );
                selected_col_keys.insert(key);
            }
        }

        let mut model_map: BTreeMap<String, ProgressModelRow> = BTreeMap::new();
        let mut selected_model_ids: HashSet<String> = HashSet::new();
        for m in init.selected_models {
            selected_model_ids.insert(m.id.clone());
            model_map.insert(m.id.clone(), row_from_model_entry(m));
        }

        let mut prev_cells: BTreeMap<(String, String, String), (ResultStatus, Option<String>)> =
            BTreeMap::new();
        if let Some(prev) = init.prev_report {
            ingest_prior_report(
                prev,
                init.registry,
                init.catalog,
                &mut col_map,
                &mut model_map,
                &mut prev_cells,
            );
        }

        let mut columns = build_sorted_columns(col_map);
        let mut rows = build_sorted_rows(model_map);
        for row in &mut rows {
            let model_selected = selected_model_ids.contains(&row.model_id);
            row.cells = columns
                .iter()
                .map(|col| {
                    let col_selected = selected_col_keys
                        .contains(&(col.runtime_id.clone(), col.profile_id.clone()));
                    let targeted = model_selected && col_selected;
                    let prev_hit = prev_cells.get(&(
                        row.model_id.clone(),
                        col.runtime_id.clone(),
                        col.profile_id.clone(),
                    ));
                    build_cell_from_prior(
                        col,
                        prev_hit,
                        init.preserve_selected_existing || !targeted,
                        !col_selected,
                    )
                })
                .collect();
        }
        finalize_column_aggregate_statuses(&mut columns, &rows);
        assemble_progress_report(
            init.batch_id,
            init.state,
            init.now_utc,
            init.now_utc,
            columns,
            rows,
        )
    }

    /// Synthesize a [`BatchLifecycleState::Finished`] progress matrix from a published [`BatchReport`].
    #[must_use]
    pub fn from_batch_report(report: &BatchReport) -> Self {
        let mut col_map: BTreeMap<(String, String), (String, String)> = BTreeMap::new();
        for rt in &report.runtimes {
            col_map.insert(
                (rt.runtime_id.clone(), rt.profile_id.clone()),
                (rt.display_name.clone(), rt.profile_display_name.clone()),
            );
        }
        let mut model_map: BTreeMap<String, ProgressModelRow> = BTreeMap::new();
        for m in &report.models {
            model_map.insert(m.id.clone(), row_from_model_entry(m));
        }

        let mut result_map: BTreeMap<(String, String, String), (ResultStatus, Option<String>)> =
            BTreeMap::new();
        for r in &report.results {
            col_map
                .entry((r.runtime_id.clone(), r.profile_id.clone()))
                .or_insert_with(|| (r.runtime_id.clone(), r.profile_id.clone()));
            model_map
                .entry(r.model_id.clone())
                .or_insert_with(|| ProgressModelRow {
                    model_id: r.model_id.clone(),
                    display_name: r.display_name.clone(),
                    wave: r.wave,
                    family: r.family.clone(),
                    quantization: r.quantization.clone(),
                    size_gib: r.size_gib,
                    cells: Vec::new(),
                });
            result_map.insert(
                (
                    r.model_id.clone(),
                    r.runtime_id.clone(),
                    r.profile_id.clone(),
                ),
                (r.status, Some(report.generated_at_utc.clone())),
            );
        }

        let mut columns = build_sorted_columns(col_map);
        let mut rows = build_sorted_rows(model_map);
        for row in &mut rows {
            row.cells = columns
                .iter()
                .map(|col| {
                    let hit = result_map.get(&(
                        row.model_id.clone(),
                        col.runtime_id.clone(),
                        col.profile_id.clone(),
                    ));
                    build_cell_from_prior(col, hit, true, false)
                })
                .collect();
        }
        finalize_column_aggregate_statuses(&mut columns, &rows);
        assemble_progress_report(
            &report.batch_id,
            BatchLifecycleState::Finished,
            &report.generated_at_utc,
            &report.generated_at_utc,
            columns,
            rows,
        )
    }

    /// Update runtime/profile column phase metadata (`fetch`, `build`, `install`, `configure`, etc.).
    pub fn set_column_phase(
        &mut self,
        runtime_id: &str,
        profile_id: Option<&str>,
        phase: Option<&str>,
        status: CellProgressStatus,
        now_utc: &str,
    ) {
        for col in &mut self.columns {
            if col.runtime_id == runtime_id && profile_id.is_none_or(|pid| col.profile_id == pid) {
                col.status = status;
                col.active_phase = phase.map(str::to_string);
                if status != CellProgressStatus::Processing {
                    col.active_model_id = None;
                }
            }
        }
        self.updated_at_utc = now_utc.to_string();
    }

    /// Update a single matrix cell and synchronize column metadata + aggregate counts.
    pub fn set_cell_status(
        &mut self,
        model_id: &str,
        runtime_id: &str,
        profile_id: &str,
        status: CellProgressStatus,
        result_status: Option<ResultStatus>,
        now_utc: &str,
    ) {
        for row in &mut self.rows {
            if row.model_id == model_id {
                for cell in &mut row.cells {
                    if cell.runtime_id == runtime_id && cell.profile_id == profile_id {
                        cell.status = status;
                        cell.result_status = result_status;
                        cell.updated_at_utc = Some(now_utc.to_string());
                    }
                }
            }
        }
        if let Some(col_idx) = self
            .columns
            .iter()
            .position(|c| c.runtime_id == runtime_id && c.profile_id == profile_id)
        {
            match status {
                CellProgressStatus::Processing => {
                    self.columns[col_idx].status = CellProgressStatus::Processing;
                    self.columns[col_idx].active_phase = Some("execute".to_string());
                    self.columns[col_idx].active_model_id = Some(model_id.to_string());
                }
                CellProgressStatus::Finished => {
                    self.columns[col_idx].active_model_id = None;
                    let all_done = !self.rows.is_empty()
                        && self
                            .rows
                            .iter()
                            .all(|r| r.cells[col_idx].status == CellProgressStatus::Finished);
                    if all_done {
                        self.columns[col_idx].status = CellProgressStatus::Finished;
                        self.columns[col_idx].active_phase = None;
                    }
                }
                CellProgressStatus::Pending => {
                    self.columns[col_idx].active_model_id = None;
                }
            }
        }
        self.updated_at_utc = now_utc.to_string();
        self.recompute_counts();
    }
}

fn row_from_model_entry(m: &ModelEntry) -> ProgressModelRow {
    ProgressModelRow {
        model_id: m.id.clone(),
        display_name: m.display_name.clone(),
        wave: m.wave,
        family: m.family.clone(),
        quantization: m.quantization.clone(),
        size_gib: m.size_gib,
        cells: Vec::new(),
    }
}

fn ingest_prior_report(
    prev: &BatchReport,
    registry: &RuntimeRegistry,
    catalog: &ModelCatalog,
    col_map: &mut BTreeMap<(String, String), (String, String)>,
    model_map: &mut BTreeMap<String, ProgressModelRow>,
    prev_cells: &mut BTreeMap<(String, String, String), (ResultStatus, Option<String>)>,
) {
    let reg_lookup: BTreeMap<(&str, &str), (&str, &str)> = registry
        .runtimes
        .iter()
        .flat_map(|rt| {
            rt.profiles.iter().map(move |prof| {
                (
                    (rt.id.as_str(), prof.id.as_str()),
                    (rt.display_name.as_str(), prof.display_name.as_str()),
                )
            })
        })
        .collect();
    let cat_lookup: BTreeMap<&str, &ModelEntry> =
        catalog.models.iter().map(|m| (m.id.as_str(), m)).collect();

    for rt in &prev.runtimes {
        col_map
            .entry((rt.runtime_id.clone(), rt.profile_id.clone()))
            .or_insert_with(|| {
                reg_lookup
                    .get(&(rt.runtime_id.as_str(), rt.profile_id.as_str()))
                    .map_or_else(
                        || (rt.display_name.clone(), rt.profile_display_name.clone()),
                        |(r_d, p_d)| ((*r_d).to_string(), (*p_d).to_string()),
                    )
            });
    }
    for m in &prev.models {
        model_map
            .entry(m.id.clone())
            .or_insert_with(|| row_from_model_entry(m));
    }
    for r in &prev.results {
        col_map
            .entry((r.runtime_id.clone(), r.profile_id.clone()))
            .or_insert_with(|| {
                reg_lookup
                    .get(&(r.runtime_id.as_str(), r.profile_id.as_str()))
                    .map_or_else(
                        || (r.runtime_id.clone(), r.profile_id.clone()),
                        |(r_d, p_d)| ((*r_d).to_string(), (*p_d).to_string()),
                    )
            });
        model_map.entry(r.model_id.clone()).or_insert_with(|| {
            cat_lookup.get(r.model_id.as_str()).map_or_else(
                || ProgressModelRow {
                    model_id: r.model_id.clone(),
                    display_name: r.display_name.clone(),
                    wave: r.wave,
                    family: r.family.clone(),
                    quantization: r.quantization.clone(),
                    size_gib: r.size_gib,
                    cells: Vec::new(),
                },
                |cat_m| row_from_model_entry(cat_m),
            )
        });
        prev_cells.insert(
            (
                r.model_id.clone(),
                r.runtime_id.clone(),
                r.profile_id.clone(),
            ),
            (r.status, Some(prev.generated_at_utc.clone())),
        );
    }
}

fn build_sorted_columns(
    col_map: BTreeMap<(String, String), (String, String)>,
) -> Vec<RuntimeColumnProgress> {
    let mut columns: Vec<RuntimeColumnProgress> = col_map
        .into_iter()
        .map(
            |((runtime_id, profile_id), (runtime_display_name, profile_display_name))| {
                RuntimeColumnProgress {
                    runtime_id,
                    runtime_display_name,
                    profile_id,
                    profile_display_name,
                    status: CellProgressStatus::Pending,
                    active_phase: None,
                    active_model_id: None,
                }
            },
        )
        .collect();
    columns.sort_by(|a, b| {
        cmp_model_runtime_key(
            "",
            "",
            &a.runtime_id,
            &a.profile_id,
            "",
            "",
            &b.runtime_id,
            &b.profile_id,
        )
    });
    columns
}

fn build_sorted_rows(model_map: BTreeMap<String, ProgressModelRow>) -> Vec<ProgressModelRow> {
    let mut rows: Vec<ProgressModelRow> = model_map.into_values().collect();
    rows.sort_by(|a, b| {
        cmp_model_runtime_key(
            &a.display_name,
            &a.model_id,
            "",
            "",
            &b.display_name,
            &b.model_id,
            "",
            "",
        )
    });
    rows
}

fn build_cell_from_prior(
    col: &RuntimeColumnProgress,
    prev_hit: Option<&(ResultStatus, Option<String>)>,
    keep_finished: bool,
    skip_unrecorded: bool,
) -> ProgressCell {
    if let Some((res_status, ts)) = prev_hit {
        if keep_finished {
            return ProgressCell {
                runtime_id: col.runtime_id.clone(),
                profile_id: col.profile_id.clone(),
                status: CellProgressStatus::Finished,
                result_status: Some(*res_status),
                updated_at_utc: ts.clone(),
            };
        }
    }
    if skip_unrecorded {
        return ProgressCell {
            runtime_id: col.runtime_id.clone(),
            profile_id: col.profile_id.clone(),
            status: CellProgressStatus::Finished,
            result_status: Some(ResultStatus::Skipped),
            updated_at_utc: None,
        };
    }
    ProgressCell {
        runtime_id: col.runtime_id.clone(),
        profile_id: col.profile_id.clone(),
        status: CellProgressStatus::Pending,
        result_status: None,
        updated_at_utc: None,
    }
}

fn finalize_column_aggregate_statuses(
    columns: &mut [RuntimeColumnProgress],
    rows: &[ProgressModelRow],
) {
    for (col_idx, col) in columns.iter_mut().enumerate() {
        if !rows.is_empty()
            && rows
                .iter()
                .all(|r| r.cells[col_idx].status == CellProgressStatus::Finished)
        {
            col.status = CellProgressStatus::Finished;
        }
    }
}

fn assemble_progress_report(
    batch_id: &str,
    state: BatchLifecycleState,
    started_at_utc: &str,
    updated_at_utc: &str,
    columns: Vec<RuntimeColumnProgress>,
    rows: Vec<ProgressModelRow>,
) -> BatchProgressReport {
    let mut out = BatchProgressReport {
        schema_version: "1.0.0".to_string(),
        batch_id: batch_id.to_string(),
        state,
        started_at_utc: started_at_utc.to_string(),
        updated_at_utc: updated_at_utc.to_string(),
        total_cells: 0,
        pending_cells: 0,
        processing_cells: 0,
        finished_cells: 0,
        columns,
        rows,
    };
    out.recompute_counts();
    out
}
