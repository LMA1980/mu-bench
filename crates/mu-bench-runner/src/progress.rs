//! Live progress publisher (`progress.json`) and retrospective sync helper.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use chrono::{DateTime, Duration, Utc};
use mu_bench_schema::{
    BatchLifecycleState, BatchProgressReport, BatchReport, CellProgressStatus, ProgressInit,
    ResultStatus, SanitizerConfig, assert_zero_machine_leakage, sanitize_json_value,
};

use crate::orchestrator;
use crate::s3::{self, S3Config};

const RUNNING_FRESHNESS_MINUTES: i64 = 15;

/// Stateful atomic publisher for `batches/<batch_id>/progress.json`.
#[derive(Debug, Clone)]
pub struct ProgressPublisher {
    report: BatchProgressReport,
    batch_dir: PathBuf,
    sanitizer: SanitizerConfig,
    s3_cfg: Option<S3Config>,
}

impl ProgressPublisher {
    /// Borrow the current in-memory progress matrix.
    /// Construct a new progress publisher targeting `batch_dir/progress.json`.
    #[must_use]
    pub const fn new(
        report: BatchProgressReport,
        batch_dir: PathBuf,
        sanitizer: SanitizerConfig,
        s3_cfg: Option<S3Config>,
    ) -> Self {
        Self {
            report,
            batch_dir,
            sanitizer,
            s3_cfg,
        }
    }

    /// Persist sanitized `progress.json` atomically to disk and best-effort to S3.
    pub fn flush(&mut self) -> Result<()> {
        let json = self.write_local()?;
        if let Some(cfg) = &self.s3_cfg {
            let key = format!("batches/{}/progress.json", self.report.batch_id);
            if let Err(err) = s3::put_object(cfg, &key, "application/json", json.as_bytes()) {
                eprintln!("warning: mid-run progress upload to {key} failed: {err:#}");
            }
        }
        Ok(())
    }

    /// Persist sanitized `progress.json` atomically to disk and fail-closed on S3 error.
    pub fn flush_strict(&mut self) -> Result<()> {
        let json = self.write_local()?;
        if let Some(cfg) = &self.s3_cfg {
            let key = format!("batches/{}/progress.json", self.report.batch_id);
            s3::put_object(cfg, &key, "application/json", json.as_bytes())?;
        }
        Ok(())
    }

    /// Transition a runtime (or runtime/profile) column phase and flush.
    pub fn mark_column_phase(
        &mut self,
        runtime_id: &str,
        profile_id: Option<&str>,
        phase: Option<&str>,
        status: CellProgressStatus,
    ) {
        let now = Utc::now().to_rfc3339();
        self.report
            .set_column_phase(runtime_id, profile_id, phase, status, &now);
        let _ = self.flush();
    }

    /// Mark a specific `(model, runtime, profile)` cell as [`CellProgressStatus::Processing`] and flush.
    pub fn mark_cell_processing(&mut self, model_id: &str, runtime_id: &str, profile_id: &str) {
        let now = Utc::now().to_rfc3339();
        self.report.set_cell_status(
            model_id,
            runtime_id,
            profile_id,
            CellProgressStatus::Processing,
            None,
            &now,
        );
        let _ = self.flush();
    }

    /// Mark a specific `(model, runtime, profile)` cell as [`CellProgressStatus::Finished`].
    pub fn mark_cell_finished(
        &mut self,
        model_id: &str,
        runtime_id: &str,
        profile_id: &str,
        result_status: ResultStatus,
        flush_remote: bool,
    ) {
        let now = Utc::now().to_rfc3339();
        self.report.set_cell_status(
            model_id,
            runtime_id,
            profile_id,
            CellProgressStatus::Finished,
            Some(result_status),
            &now,
        );
        if flush_remote {
            let _ = self.flush();
        } else {
            let _ = self.write_local();
        }
    }

    /// Finalize the matrix with [`BatchLifecycleState::Finished`] and synchronize column headers.
    pub fn finish_batch(&mut self, final_report: &BatchReport) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        for res in &final_report.results {
            self.report.set_cell_status(
                &res.model_id,
                &res.runtime_id,
                &res.profile_id,
                CellProgressStatus::Finished,
                Some(res.status),
                &final_report.generated_at_utc,
            );
        }
        self.report.state = BatchLifecycleState::Finished;
        self.report.updated_at_utc = now;
        for col in &mut self.report.columns {
            col.active_phase = None;
            col.active_model_id = None;
            if col.status == CellProgressStatus::Processing {
                col.status = CellProgressStatus::Finished;
            }
        }
        self.report.recompute_counts();
        self.flush_strict()
    }

    fn write_local(&self) -> Result<String> {
        fs::create_dir_all(&self.batch_dir)?;
        let mut val = serde_json::to_value(&self.report)?;
        sanitize_json_value(&mut val, &self.sanitizer);
        let json = serde_json::to_string_pretty(&val)?;
        assert_zero_machine_leakage(&json, &self.sanitizer)
            .context("fail-closed machine leakage check aborted progress write")?;
        let tmp_path = self.batch_dir.join("progress.json.tmp");
        let dst_path = self.batch_dir.join("progress.json");
        fs::write(&tmp_path, &json)?;
        fs::rename(&tmp_path, &dst_path)?;
        Ok(json)
    }
}

/// Write a sanitized [`BatchProgressReport`] synthesized from a finalized [`BatchReport`].
///
/// # Errors
/// Returns an error if sanitization, disk write, or S3 upload fails.
pub fn write_finished_progress_from_report(
    report: &BatchReport,
    batch_dir: &Path,
    sanitizer: &SanitizerConfig,
    s3_cfg: Option<&S3Config>,
) -> Result<BatchProgressReport> {
    let progress = BatchProgressReport::from_batch_report(report);
    let mut publisher = ProgressPublisher::new(
        progress.clone(),
        batch_dir.to_path_buf(),
        sanitizer.clone(),
        s3_cfg.cloned(),
    );
    publisher.flush_strict()?;
    Ok(progress)
}

/// Reconcile or backfill `batches/<batch_id>/progress.json` from local files, S3, and configs.
///
/// If an existing `progress.json` is in [`BatchLifecycleState::Running`] and was updated within
/// the last 15 minutes (and `force_finished` is `false`), it is preserved verbatim rather than
/// clobbered by a retrospective pass.
///
/// # Errors
/// Returns an error if config validation, sanitization, or S3 upload fails.
pub fn sync_batch_progress(
    batch_id: &str,
    config_dir: &Path,
    work_dir: &Path,
    publish_s3: bool,
    force_finished: bool,
    include_full_catalog: bool,
) -> Result<BatchProgressReport> {
    let batch_dir = work_dir.join("batches").join(batch_id);
    if orchestrator::is_batch_frozen(&batch_dir) {
        eprintln!("Batch {batch_id} is frozen (.frozen present); skipping sync-progress.");
        return load_existing_progress(&batch_dir, batch_id, None)?.with_context(|| {
            format!("batch {batch_id} is frozen (.frozen present) and has no progress.json")
        });
    }

    let (registry, catalog) = orchestrator::validate_config(config_dir)?;
    let sanitizer = orchestrator::build_sanitizer_config(work_dir);
    let s3_cfg = if publish_s3 {
        Some(S3Config::from_env()?)
    } else {
        None
    };

    fs::create_dir_all(&batch_dir)?;

    let existing_progress = load_existing_progress(&batch_dir, batch_id, s3_cfg.as_ref())?;
    if !force_finished {
        if let Some(live) = existing_progress.as_ref() {
            if live.state == BatchLifecycleState::Running && is_recent_update(&live.updated_at_utc)
            {
                let mut publisher =
                    ProgressPublisher::new(live.clone(), batch_dir, sanitizer, s3_cfg);
                publisher.flush_strict()?;
                return Ok(live.clone());
            }
        }
    }

    let existing_report = load_report_local_or_s3(&batch_dir, batch_id, s3_cfg.as_ref())?;
    let now = Utc::now().to_rfc3339();
    let matrix = if include_full_catalog || existing_report.is_none() {
        let enabled_runtimes: Vec<_> = registry.enabled_runtimes().into_iter().cloned().collect();
        let started_at = existing_progress
            .as_ref()
            .map_or_else(|| now.clone(), |p| p.started_at_utc.clone());
        let mut mat = BatchProgressReport::from_catalog_and_report(ProgressInit {
            batch_id,
            state: BatchLifecycleState::Finished,
            now_utc: &now,
            selected_runtimes: &enabled_runtimes,
            selected_models: &catalog.models,
            prev_report: existing_report.as_ref(),
            catalog: &catalog,
            registry: &registry,
            preserve_selected_existing: true,
        });
        mat.started_at_utc = started_at;
        mat
    } else if let Some(report) = existing_report.as_ref() {
        BatchProgressReport::from_batch_report(report)
    } else {
        unreachable!("handled in previous branch")
    };

    let mut publisher = ProgressPublisher::new(matrix.clone(), batch_dir, sanitizer, s3_cfg);
    publisher.flush_strict()?;
    Ok(matrix)
}

fn load_existing_progress(
    batch_dir: &Path,
    batch_id: &str,
    s3_cfg: Option<&S3Config>,
) -> Result<Option<BatchProgressReport>> {
    let local_path = batch_dir.join("progress.json");
    if local_path.is_file() {
        if let Ok(raw) = fs::read_to_string(&local_path) {
            if let Ok(parsed) = serde_json::from_str::<BatchProgressReport>(&raw) {
                return Ok(Some(parsed));
            }
        }
    }
    if let Some(cfg) = s3_cfg {
        let key = format!("batches/{batch_id}/progress.json");
        if let Some(bytes) = s3::get_object_optional(cfg, &key)? {
            if let Ok(parsed) = serde_json::from_slice::<BatchProgressReport>(&bytes) {
                return Ok(Some(parsed));
            }
        }
    }
    Ok(None)
}

fn load_report_local_or_s3(
    batch_dir: &Path,
    batch_id: &str,
    s3_cfg: Option<&S3Config>,
) -> Result<Option<BatchReport>> {
    if let Some(local) = orchestrator::load_existing_batch_report(batch_dir) {
        return Ok(Some(local));
    }
    if let Some(cfg) = s3_cfg {
        let key = format!("batches/{batch_id}/results.json");
        if let Some(bytes) = s3::get_object_optional(cfg, &key)? {
            if let Ok(parsed) = serde_json::from_slice::<BatchReport>(&bytes) {
                return Ok(Some(parsed));
            }
        }
    }
    Ok(None)
}

fn is_recent_update(updated_at_utc: &str) -> bool {
    let Ok(parsed) = DateTime::parse_from_rfc3339(updated_at_utc) else {
        return false;
    };
    let elapsed = Utc::now().signed_duration_since(parsed.with_timezone(&Utc));
    elapsed >= Duration::zero() && elapsed < Duration::minutes(RUNNING_FRESHNESS_MINUTES)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use mu_bench_schema::{
        BatchLifecycleState, BatchReport, CellProgressStatus, HardwareTargetSummary, ResultStatus,
        RuntimeBuildRecord, RuntimeModelResult, SourceProvenance, TechnicalConfig, WorkflowTiming,
    };

    use super::sync_batch_progress;

    fn sample_runtime(runtime_id: &str, profile_id: &str) -> RuntimeBuildRecord {
        RuntimeBuildRecord {
            runtime_id: runtime_id.to_string(),
            display_name: runtime_id.to_string(),
            profile_id: profile_id.to_string(),
            profile_display_name: profile_id.to_string(),
            license: "MIT".to_string(),
            status: ResultStatus::Supported,
            provenance: SourceProvenance {
                short_sha: "deadbeef".to_string(),
                ..SourceProvenance::default()
            },
            technical_config: TechnicalConfig::default(),
            timing: WorkflowTiming::default(),
            build_log_excerpt: None,
        }
    }

    fn sample_result(model_id: &str, runtime_id: &str, profile_id: &str) -> RuntimeModelResult {
        RuntimeModelResult {
            model_id: model_id.to_string(),
            display_name: model_id.to_string(),
            wave: 1,
            modality: None,
            family: "Test".to_string(),
            architecture: "qwen2".to_string(),
            quantization: "Q4_K_M".to_string(),
            size_gib: 0.49,
            runtime_id: runtime_id.to_string(),
            profile_id: profile_id.to_string(),
            status: ResultStatus::Supported,
            diagnostic: None,
            stages: None,
            verification: None,
            run_timing: WorkflowTiming::default(),
        }
    }

    #[test]
    fn sync_batch_progress_preserves_fresh_running_matrix_and_backfills_completed() {
        let tmp = std::env::temp_dir().join(format!(
            "mu_bench_sync_progress_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let batch_dir = tmp.join("batches").join("2026-12");
        std::fs::create_dir_all(&batch_dir).unwrap();

        let config_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("config");

        let report = BatchReport {
            schema_version: "1.0.0".to_string(),
            batch_id: "2026-12".to_string(),
            generated_at_utc: "2026-12-05T00:00:00Z".to_string(),
            hardware_target: HardwareTargetSummary::default(),
            runtimes: vec![sample_runtime("llama-cpp-upstream", "x100-rvv")],
            models: Vec::new(),
            eval_suite: Vec::new(),
            modality_eval_suite: Vec::new(),
            results: vec![sample_result(
                "qwen2.5:0.5b",
                "llama-cpp-upstream",
                "x100-rvv",
            )],
        };
        std::fs::write(
            batch_dir.join("results.json"),
            serde_json::to_string_pretty(&report).unwrap(),
        )
        .unwrap();

        // First backfill synthesizes Finished from results.json + full catalog.
        let prog = sync_batch_progress("2026-12", &config_dir, &tmp, false, false, true).unwrap();
        assert_eq!(prog.state, BatchLifecycleState::Finished);
        assert!(prog.columns.len() >= 8);
        assert_eq!(prog.rows.len(), 112);
        assert_eq!(prog.finished_cells, 1);

        // Simulate active live campaign: Running + recent timestamp must be preserved.
        let mut live = prog;
        live.state = BatchLifecycleState::Running;
        live.updated_at_utc = chrono::Utc::now().to_rfc3339();
        live.set_cell_status(
            "qwen3:0.6b",
            "llama-cpp-upstream",
            "x100-rvv",
            CellProgressStatus::Processing,
            None,
            &chrono::Utc::now().to_rfc3339(),
        );
        std::fs::write(
            batch_dir.join("progress.json"),
            serde_json::to_string_pretty(&live).unwrap(),
        )
        .unwrap();

        let preserved =
            sync_batch_progress("2026-12", &config_dir, &tmp, false, false, true).unwrap();
        assert_eq!(preserved.state, BatchLifecycleState::Running);
        assert_eq!(preserved.processing_cells, 1);

        // force_finished overrides a stale/manual lock safely.
        let forced = sync_batch_progress("2026-12", &config_dir, &tmp, false, true, true).unwrap();
        assert_eq!(forced.state, BatchLifecycleState::Finished);
        assert_eq!(forced.processing_cells, 0);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
