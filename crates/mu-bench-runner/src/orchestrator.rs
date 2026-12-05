//! Unattended lifecycle orchestrator: validate configs, execute workflows, sanitize, and publish.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use chrono::Utc;
use mu_bench_schema::{
    BatchIndex, BatchLifecycleState, BatchProgressReport, BatchReport, BatchSummary,
    CellProgressStatus, FilterState, HardwareTargetSummary, ModelCatalog, ModelEntry, ProgressInit,
    ResultStatus, RuntimeBuildRecord, RuntimeEntry, RuntimeModelResult, RuntimeProfileSpec,
    RuntimeRegistry, SanitizerConfig, SourceProvenance, StageSplitMetrics, TechnicalConfig,
    VerificationMetrics, WorkflowTiming, assert_zero_machine_leakage, export_results_csv,
    parse_eval_suite_jsonl, render_reproduce_commands, sanitize_json_value, sanitize_text,
};
use serde::Deserialize;

use crate::progress::{self, ProgressPublisher};
use crate::s3::{self, S3Config};

/// Options controlling `mu-bench-runner run`.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct RunOptions {
    /// Directory containing `runtimes.toml` and `models.toml`.
    pub config_dir: PathBuf,
    /// Workspace root for source checkouts, builds, staging prefixes, and published batches.
    pub work_dir: PathBuf,
    /// Batch identifier (`YYYY-MM`).
    pub batch_id: String,
    /// Optional explicit runtime ID filter.
    pub runtime_filter: Option<Vec<String>>,
    /// Optional explicit model ID filter.
    pub model_filter: Option<Vec<String>>,
    /// Optional wave filter (`1..=8`).
    pub wave_filter: Option<u8>,
    /// Repeats per model benchmark.
    pub repeats: u32,
    /// Resume from existing checkpoint inside `batches/<batch_id>/`.
    pub resume: bool,
    /// Re-run supported cells that are missing 5-pillar answer accuracy metrics.
    pub refresh_missing_accuracy: bool,
    /// Skip fetch/build/install when staged runtime binaries already exist.
    pub skip_build: bool,
    /// Merge selected runtimes/models into an existing batch without skipping selected cells.
    pub merge: bool,
    /// Publish finished artifacts to Garage / S3.
    pub publish_s3: bool,
}

#[derive(Debug, Default, Deserialize)]
struct MeasuredOutput {
    status: ResultStatus,
    #[serde(default)]
    diagnostic: Option<String>,
    #[serde(default)]
    stages: Option<StageSplitMetrics>,
    #[serde(default)]
    verification: Option<VerificationMetrics>,
}

/// Load and validate `runtimes.toml`, `models.toml`, and per-runtime workflow scripts.
///
/// # Errors
/// Returns an error if TOML files fail validation or enabled runtime workflows are missing.
pub fn validate_config(config_dir: &Path) -> Result<(RuntimeRegistry, ModelCatalog)> {
    let repo_root = config_dir.parent().unwrap_or(config_dir);
    let rt_path = config_dir.join("runtimes.toml");
    let models_path = config_dir.join("models.toml");

    let rt_raw = fs::read_to_string(&rt_path)
        .with_context(|| format!("failed reading {}", rt_path.display()))?;
    let registry = RuntimeRegistry::from_toml_str(&rt_raw)
        .with_context(|| format!("invalid runtime registry {}", rt_path.display()))?;

    let models_raw = fs::read_to_string(&models_path)
        .with_context(|| format!("failed reading {}", models_path.display()))?;
    let catalog = ModelCatalog::from_toml_str(&models_raw)
        .with_context(|| format!("invalid model catalog {}", models_path.display()))?;

    let eval_path = config_dir.join("eval_suite.jsonl");
    let eval_raw = fs::read_to_string(&eval_path)
        .with_context(|| format!("failed reading {}", eval_path.display()))?;
    parse_eval_suite_jsonl(&eval_raw)
        .with_context(|| format!("invalid eval suite {}", eval_path.display()))?;

    for rt in registry.enabled_runtimes() {
        let wf_dir = repo_root.join(&rt.workflow_dir);
        let wf_toml = wf_dir.join("workflow.toml");
        let wf_sh = wf_dir.join("workflow.sh");
        if !wf_toml.is_file() {
            bail!("missing workflow manifest {}", wf_toml.display());
        }
        if !wf_sh.is_file() {
            bail!("missing workflow script {}", wf_sh.display());
        }
    }

    Ok((registry, catalog))
}

/// Build default runtime sanitizer config from host environment + workspace paths.
#[must_use]
pub fn build_sanitizer_config(work_dir: &Path) -> SanitizerConfig {
    let mut hostnames = Vec::new();
    if let Ok(h) = std::env::var("HOSTNAME") {
        if !h.trim().is_empty() {
            hostnames.push(h);
        }
    }
    if let Ok(h) = fs::read_to_string("/etc/hostname") {
        let trimmed = h.trim();
        if !trimmed.is_empty() {
            hostnames.push(trimmed.to_string());
        }
    }
    let mut forbidden_tokens = Vec::new();
    if let Ok(extra) = std::env::var("MU_BENCH_FORBIDDEN_TOKENS") {
        for tok in extra.split(',') {
            if !tok.trim().is_empty() {
                forbidden_tokens.push(tok.trim().to_string());
            }
        }
    }
    let work_str = work_dir.display().to_string();
    let model_dir = std::env::var("MU_BENCH_MODEL_DIR")
        .unwrap_or_else(|_| work_dir.join("models").display().to_string());
    SanitizerConfig {
        hostnames,
        forbidden_tokens,
        workspace_prefixes: vec![work_str],
        model_dir_prefixes: vec![model_dir],
        toolchain_dir_prefixes: vec!["/opt/gcc-17".to_string(), "/opt/llvm-24".to_string()],
    }
}

/// Execute the automated benchmark campaign across selected runtimes and models.
///
/// # Errors
/// Returns an error if config validation, sanitization, or S3 publishing fails.
#[allow(clippy::too_many_lines)]
pub fn run_campaign(opts: &RunOptions) -> Result<BatchReport> {
    let (registry, catalog) = validate_config(&opts.config_dir)?;
    let repo_root = opts
        .config_dir
        .parent()
        .unwrap_or(&opts.config_dir)
        .to_path_buf();
    let sanitizer = build_sanitizer_config(&opts.work_dir);

    let batch_dir = opts.work_dir.join("batches").join(&opts.batch_id);
    let batches_root = opts.work_dir.join("batches");
    let locks_dir = batch_dir.join("locks");
    let repro_dir = batch_dir.join("reproduce");
    fs::create_dir_all(&locks_dir)?;
    fs::create_dir_all(&repro_dir)?;

    let s3_cfg = if opts.publish_s3 {
        Some(S3Config::from_env()?)
    } else {
        None
    };

    let selected_models: Vec<ModelEntry> = catalog
        .models
        .iter()
        .filter(|m| opts.wave_filter.is_none_or(|w| m.wave == w))
        .filter(|m| {
            opts.model_filter
                .as_ref()
                .is_none_or(|list| list.iter().any(|id| id == &m.id))
        })
        .cloned()
        .collect();

    let selected_runtimes: Vec<RuntimeEntry> = registry
        .enabled_runtimes()
        .into_iter()
        .filter(|rt| {
            opts.runtime_filter
                .as_ref()
                .is_none_or(|list| list.iter().any(|id| id == &rt.id))
        })
        .cloned()
        .collect();

    let self_bin = std::env::current_exe().ok();
    let eval_dataset_raw = opts.config_dir.join("eval_suite.jsonl");
    let eval_dataset = fs::canonicalize(&eval_dataset_raw).unwrap_or(eval_dataset_raw);
    let mut build_records = Vec::new();
    let mut results = Vec::new();

    let prev_report = if opts.resume || opts.merge || opts.skip_build {
        load_existing_batch_report(&batch_dir)
    } else {
        None
    };

    let now_utc = Utc::now().to_rfc3339();
    let mut initial_progress = BatchProgressReport::from_catalog_and_report(ProgressInit {
        batch_id: &opts.batch_id,
        state: BatchLifecycleState::Running,
        now_utc: &now_utc,
        selected_runtimes: &selected_runtimes,
        selected_models: &selected_models,
        prev_report: prev_report.as_ref(),
        catalog: &catalog,
        registry: &registry,
        preserve_selected_existing: opts.resume,
    });

    let checkpoint_path = batch_dir.join("checkpoint.json");
    let existing_manifest_path = batch_dir.join("manifest.json");
    let mut existing_results: BTreeMap<(String, String, String), RuntimeModelResult> =
        BTreeMap::new();
    let mut existing_runtimes: BTreeMap<(String, String), RuntimeBuildRecord> = BTreeMap::new();
    if let Some(prev) = &prev_report {
        for rt_rec in &prev.runtimes {
            existing_runtimes.insert(
                (rt_rec.runtime_id.clone(), rt_rec.profile_id.clone()),
                rt_rec.clone(),
            );
        }
        if opts.resume {
            for r in &prev.results {
                existing_results.insert(
                    (
                        r.model_id.clone(),
                        r.runtime_id.clone(),
                        r.profile_id.clone(),
                    ),
                    r.clone(),
                );
            }
            if opts.refresh_missing_accuracy {
                existing_results.retain(|_, r| {
                    !r.status.is_supported()
                        || r.verification
                            .as_ref()
                            .and_then(VerificationMetrics::answer_accuracy_pct)
                            .is_some()
                });
                for rt in &selected_runtimes {
                    for prof in &rt.profiles {
                        for m in &selected_models {
                            let ck = (m.id.clone(), rt.id.clone(), prof.id.clone());
                            if !existing_results.contains_key(&ck) {
                                initial_progress.set_cell_status(
                                    &m.id,
                                    &rt.id,
                                    &prof.id,
                                    CellProgressStatus::Pending,
                                    None,
                                    &now_utc,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    let _ = ensure_running_batch_in_index(
        &batches_root,
        &opts.batch_id,
        initial_progress.rows.len(),
        initial_progress.columns.len(),
        &sanitizer,
        s3_cfg.as_ref(),
    );
    let mut progress_pub = ProgressPublisher::new(
        initial_progress,
        batch_dir.clone(),
        sanitizer.clone(),
        s3_cfg.clone(),
    );
    let _ = progress_pub.flush();
    if existing_manifest_path.is_file() {
        if let Ok(raw) = fs::read_to_string(&existing_manifest_path) {
            if let Ok(manifest_val) = serde_json::from_str::<serde_json::Value>(&raw) {
                if let Some(rts) = manifest_val.get("runtimes") {
                    if let Ok(parsed_rts) =
                        serde_json::from_value::<Vec<RuntimeBuildRecord>>(rts.clone())
                    {
                        for rt_rec in parsed_rts {
                            existing_runtimes
                                .entry((rt_rec.runtime_id.clone(), rt_rec.profile_id.clone()))
                                .or_insert(rt_rec);
                        }
                    }
                }
            }
        }
    }

    for rt in &selected_runtimes {
        let rt_work = opts.work_dir.join("runtime-runs").join(&rt.id);
        let src_dir = opts.work_dir.join("src").join(&rt.id);
        let build_dir = opts.work_dir.join("build").join(&rt.id);
        let stage_dir = opts.work_dir.join("stage").join(&rt.id);
        let out_dir = rt_work.join("meta");
        fs::create_dir_all(&out_dir)?;

        let wf_sh = repo_root.join(&rt.workflow_dir).join("workflow.sh");
        let staged_ready = opts.skip_build && has_staged_binary(&stage_dir);

        let (fetch_ms, fetch_res) = if staged_ready {
            let prev_fetch = rt
                .profiles
                .first()
                .and_then(|p| existing_runtimes.get(&(rt.id.clone(), p.id.clone())))
                .map_or(0, |r| r.timing.fetch_duration_ms);
            (prev_fetch, Ok(()))
        } else {
            progress_pub.mark_column_phase(
                &rt.id,
                None,
                Some("fetch"),
                CellProgressStatus::Processing,
            );
            timed_step(|| {
                run_workflow_step(
                    &wf_sh,
                    "fetch",
                    rt,
                    None,
                    None,
                    &src_dir,
                    &build_dir,
                    &stage_dir,
                    &opts.work_dir,
                    &out_dir,
                    opts.repeats,
                    self_bin.as_deref(),
                    Some(&eval_dataset),
                )
            })
        };

        let mut provenance =
            read_json_or_default::<SourceProvenance>(&out_dir.join("provenance.json"));
        if provenance.repo_url.is_empty() {
            if let Some(prev_rt) = rt
                .profiles
                .first()
                .and_then(|p| existing_runtimes.get(&(rt.id.clone(), p.id.clone())))
            {
                provenance = prev_rt.provenance.clone();
            } else {
                provenance.repo_url.clone_from(&rt.repo_url);
                provenance.branch.clone_from(&rt.branch);
            }
        }
        let lock_src = out_dir.join("Cargo.lock");
        if lock_src.is_file() {
            let lock_name = format!("{}.Cargo.lock", rt.id);
            fs::copy(&lock_src, locks_dir.join(&lock_name))?;
            provenance.lockfile_rel_path = Some(format!("locks/{lock_name}"));
        }

        let (build_ms, build_res) = if staged_ready {
            let prev_build = rt
                .profiles
                .first()
                .and_then(|p| existing_runtimes.get(&(rt.id.clone(), p.id.clone())))
                .map_or(0, |r| r.timing.build_duration_ms);
            (prev_build, Ok(()))
        } else if fetch_res.is_ok() {
            progress_pub.mark_column_phase(
                &rt.id,
                None,
                Some("build"),
                CellProgressStatus::Processing,
            );
            timed_step(|| {
                run_workflow_step(
                    &wf_sh,
                    "build",
                    rt,
                    None,
                    None,
                    &src_dir,
                    &build_dir,
                    &stage_dir,
                    &opts.work_dir,
                    &out_dir,
                    opts.repeats,
                    self_bin.as_deref(),
                    Some(&eval_dataset),
                )
            })
        } else {
            (0, Ok(()))
        };

        let (install_ms, install_res) = if staged_ready {
            let prev_install = rt
                .profiles
                .first()
                .and_then(|p| existing_runtimes.get(&(rt.id.clone(), p.id.clone())))
                .map_or(0, |r| r.timing.install_duration_ms);
            (prev_install, Ok(()))
        } else if fetch_res.is_ok() && build_res.is_ok() {
            progress_pub.mark_column_phase(
                &rt.id,
                None,
                Some("install"),
                CellProgressStatus::Processing,
            );
            timed_step(|| {
                run_workflow_step(
                    &wf_sh,
                    "install",
                    rt,
                    None,
                    None,
                    &src_dir,
                    &build_dir,
                    &stage_dir,
                    &opts.work_dir,
                    &out_dir,
                    opts.repeats,
                    self_bin.as_deref(),
                    Some(&eval_dataset),
                )
            })
        } else {
            (0, Ok(()))
        };

        let build_err = fetch_res
            .err()
            .or_else(|| build_res.err())
            .or_else(|| install_res.err())
            .map(|e| sanitize_text(&e.to_string(), &sanitizer));

        for profile in &rt.profiles {
            let prof_out = rt_work.join(&profile.id);
            fs::create_dir_all(&prof_out)?;

            let (cfg_ms, cfg_res) = if build_err.is_none() {
                progress_pub.mark_column_phase(
                    &rt.id,
                    Some(&profile.id),
                    Some("configure"),
                    CellProgressStatus::Processing,
                );
                timed_step(|| {
                    run_workflow_step(
                        &wf_sh,
                        "configure",
                        rt,
                        Some(profile),
                        None,
                        &src_dir,
                        &build_dir,
                        &stage_dir,
                        &opts.work_dir,
                        &prof_out,
                        opts.repeats,
                        self_bin.as_deref(),
                        Some(&eval_dataset),
                    )
                })
            } else {
                (0, Ok(()))
            };
            let mut tech_cfg =
                read_json_or_default::<TechnicalConfig>(&prof_out.join("technical_config.json"));
            if tech_cfg.soc.is_empty() {
                if let Some(prev_rt) = existing_runtimes.get(&(rt.id.clone(), profile.id.clone())) {
                    tech_cfg = prev_rt.technical_config.clone();
                }
            }

            let mut runtime_only_sum_ms: u64 = 0;
            for model in &selected_models {
                let ck_key = (model.id.clone(), rt.id.clone(), profile.id.clone());
                if let Some(prev) = existing_results.get(&ck_key) {
                    runtime_only_sum_ms = runtime_only_sum_ms
                        .saturating_add(prev.run_timing.runtime_only_duration_ms);
                    progress_pub.mark_cell_finished(
                        &model.id,
                        &rt.id,
                        &profile.id,
                        prev.status,
                        false,
                    );
                    results.push(prev.clone());
                    continue;
                }

                if let Some(err_msg) = &build_err {
                    results.push(RuntimeModelResult {
                        model_id: model.id.clone(),
                        display_name: model.display_name.clone(),
                        wave: model.wave,
                        family: model.family.clone(),
                        architecture: model.architecture.clone(),
                        quantization: model.quantization.clone(),
                        size_gib: model.size_gib,
                        runtime_id: rt.id.clone(),
                        profile_id: profile.id.clone(),
                        status: ResultStatus::BuildFailed,
                        diagnostic: Some(err_msg.clone()),
                        stages: None,
                        verification: None,
                        run_timing: WorkflowTiming {
                            fetch_duration_ms: fetch_ms,
                            build_duration_ms: build_ms,
                            install_duration_ms: install_ms,
                            configure_duration_ms: cfg_ms,
                            runtime_only_duration_ms: 0,
                            total_duration_ms: 0,
                        }
                        .with_summed_total(),
                    });
                    progress_pub.mark_cell_finished(
                        &model.id,
                        &rt.id,
                        &profile.id,
                        ResultStatus::BuildFailed,
                        false,
                    );
                    continue;
                }

                if let Some(reason) = &model.structural_unsupported_reason {
                    let st = if reason.to_ascii_lowercase().contains("memlock") {
                        ResultStatus::MemlockExceeded
                    } else {
                        ResultStatus::UnsupportedArch
                    };
                    results.push(RuntimeModelResult {
                        model_id: model.id.clone(),
                        display_name: model.display_name.clone(),
                        wave: model.wave,
                        family: model.family.clone(),
                        architecture: model.architecture.clone(),
                        quantization: model.quantization.clone(),
                        size_gib: model.size_gib,
                        runtime_id: rt.id.clone(),
                        profile_id: profile.id.clone(),
                        status: st,
                        diagnostic: Some(reason.clone()),
                        stages: None,
                        verification: None,
                        run_timing: WorkflowTiming::default(),
                    });
                    progress_pub.mark_cell_finished(&model.id, &rt.id, &profile.id, st, false);
                    continue;
                }

                if let Err(e) = &cfg_res {
                    results.push(RuntimeModelResult {
                        model_id: model.id.clone(),
                        display_name: model.display_name.clone(),
                        wave: model.wave,
                        family: model.family.clone(),
                        architecture: model.architecture.clone(),
                        quantization: model.quantization.clone(),
                        size_gib: model.size_gib,
                        runtime_id: rt.id.clone(),
                        profile_id: profile.id.clone(),
                        status: ResultStatus::RuntimeError,
                        diagnostic: Some(sanitize_text(&e.to_string(), &sanitizer)),
                        stages: None,
                        verification: None,
                        run_timing: WorkflowTiming::default(),
                    });
                    progress_pub.mark_cell_finished(
                        &model.id,
                        &rt.id,
                        &profile.id,
                        ResultStatus::RuntimeError,
                        false,
                    );
                    continue;
                }

                let model_out = prof_out.join(&model.id);
                fs::create_dir_all(&model_out)?;
                progress_pub.mark_cell_processing(&model.id, &rt.id, &profile.id);
                let (exec_ms, exec_res) = timed_step(|| {
                    run_workflow_step(
                        &wf_sh,
                        "execute",
                        rt,
                        Some(profile),
                        Some(model),
                        &src_dir,
                        &build_dir,
                        &stage_dir,
                        &opts.work_dir,
                        &model_out,
                        opts.repeats,
                        self_bin.as_deref(),
                        Some(&eval_dataset),
                    )?;
                    run_workflow_step(
                        &wf_sh,
                        "measure",
                        rt,
                        Some(profile),
                        Some(model),
                        &src_dir,
                        &build_dir,
                        &stage_dir,
                        &opts.work_dir,
                        &model_out,
                        opts.repeats,
                        self_bin.as_deref(),
                        Some(&eval_dataset),
                    )
                });
                runtime_only_sum_ms = runtime_only_sum_ms.saturating_add(exec_ms);

                let cell = match exec_res {
                    Ok(()) => {
                        let measured: MeasuredOutput =
                            read_json_or_default(&model_out.join("stage_metrics.json"));
                        RuntimeModelResult {
                            model_id: model.id.clone(),
                            display_name: model.display_name.clone(),
                            wave: model.wave,
                            family: model.family.clone(),
                            architecture: model.architecture.clone(),
                            quantization: model.quantization.clone(),
                            size_gib: model.size_gib,
                            runtime_id: rt.id.clone(),
                            profile_id: profile.id.clone(),
                            status: measured.status,
                            diagnostic: measured.diagnostic.map(|d| sanitize_text(&d, &sanitizer)),
                            stages: measured.stages,
                            verification: measured.verification,
                            run_timing: WorkflowTiming {
                                fetch_duration_ms: 0,
                                build_duration_ms: build_ms,
                                install_duration_ms: install_ms,
                                configure_duration_ms: cfg_ms,
                                runtime_only_duration_ms: exec_ms,
                                total_duration_ms: 0,
                            }
                            .with_summed_total(),
                        }
                    }
                    Err(e) => RuntimeModelResult {
                        model_id: model.id.clone(),
                        display_name: model.display_name.clone(),
                        wave: model.wave,
                        family: model.family.clone(),
                        architecture: model.architecture.clone(),
                        quantization: model.quantization.clone(),
                        size_gib: model.size_gib,
                        runtime_id: rt.id.clone(),
                        profile_id: profile.id.clone(),
                        status: ResultStatus::RuntimeError,
                        diagnostic: Some(sanitize_text(&e.to_string(), &sanitizer)),
                        stages: None,
                        verification: None,
                        run_timing: WorkflowTiming {
                            fetch_duration_ms: 0,
                            build_duration_ms: build_ms,
                            install_duration_ms: install_ms,
                            configure_duration_ms: cfg_ms,
                            runtime_only_duration_ms: exec_ms,
                            total_duration_ms: 0,
                        }
                        .with_summed_total(),
                    },
                };
                let cell_status = cell.status;
                results.push(cell);
                progress_pub.mark_cell_finished(&model.id, &rt.id, &profile.id, cell_status, true);

                // Checkpoint progress after every model evaluation, preserving prior batch records.
                let snap = BatchReport {
                    schema_version: "1.0.0".to_string(),
                    batch_id: opts.batch_id.clone(),
                    generated_at_utc: Utc::now().to_rfc3339(),
                    hardware_target: hardware_summary(),
                    runtimes: merge_runtimes(prev_report.as_ref(), &build_records, &registry),
                    models: merge_models(prev_report.as_ref(), &selected_models, &catalog),
                    results: merge_results(prev_report.as_ref(), &results, &registry, &catalog),
                };
                let _ = fs::write(&checkpoint_path, serde_json::to_string_pretty(&snap)?);
            }

            let runtime_record = RuntimeBuildRecord {
                runtime_id: rt.id.clone(),
                display_name: rt.display_name.clone(),
                profile_id: profile.id.clone(),
                profile_display_name: profile.display_name.clone(),
                license: rt.license.clone(),
                status: if build_err.is_some() {
                    ResultStatus::BuildFailed
                } else {
                    ResultStatus::Supported
                },
                provenance: provenance.clone(),
                technical_config: tech_cfg,
                timing: WorkflowTiming {
                    fetch_duration_ms: fetch_ms,
                    build_duration_ms: build_ms,
                    install_duration_ms: install_ms,
                    configure_duration_ms: cfg_ms,
                    runtime_only_duration_ms: runtime_only_sum_ms,
                    total_duration_ms: 0,
                }
                .with_summed_total(),
                build_log_excerpt: build_err.clone(),
            };
            build_records.push(runtime_record);
        }
    }

    let report = BatchReport {
        schema_version: "1.0.0".to_string(),
        batch_id: opts.batch_id.clone(),
        generated_at_utc: Utc::now().to_rfc3339(),
        hardware_target: hardware_summary(),
        runtimes: merge_runtimes(prev_report.as_ref(), &build_records, &registry),
        models: merge_models(prev_report.as_ref(), &selected_models, &catalog),
        results: merge_results(prev_report.as_ref(), &results, &registry, &catalog),
    };

    finalize_and_publish_batch_with_progress(
        &report,
        &opts.work_dir,
        &sanitizer,
        s3_cfg.as_ref(),
        Some(&mut progress_pub),
    )
}

/// Sanitize, validate zero machine leakage, write `manifest.json`/`results.json`/`results.csv`/
/// `progress.json`/`reproduce/*.sh`, update `batches/index.json`, and optionally upload to S3.
///
/// # Errors
/// Returns an error if sanitization fails or filesystem/S3 writes fail.
pub fn finalize_and_publish_batch(
    raw_report: &BatchReport,
    work_dir: &Path,
    sanitizer: &SanitizerConfig,
    publish_s3: bool,
) -> Result<BatchReport> {
    let s3_cfg = if publish_s3 {
        Some(S3Config::from_env()?)
    } else {
        None
    };
    finalize_and_publish_batch_with_progress(raw_report, work_dir, sanitizer, s3_cfg.as_ref(), None)
}

fn finalize_and_publish_batch_with_progress(
    raw_report: &BatchReport,
    work_dir: &Path,
    sanitizer: &SanitizerConfig,
    s3_cfg: Option<&S3Config>,
    progress_pub: Option<&mut ProgressPublisher>,
) -> Result<BatchReport> {
    let mut val = serde_json::to_value(raw_report)?;
    sanitize_json_value(&mut val, sanitizer);
    let sanitized_json = serde_json::to_string_pretty(&val)?;
    assert_zero_machine_leakage(&sanitized_json, sanitizer)
        .context("fail-closed machine leakage check aborted batch publication")?;
    let report: BatchReport = serde_json::from_str(&sanitized_json)?;

    let batches_root = work_dir.join("batches");
    let batch_dir = batches_root.join(&report.batch_id);
    let repro_dir = batch_dir.join("reproduce");
    let locks_dir = batch_dir.join("locks");
    fs::create_dir_all(&repro_dir)?;
    fs::create_dir_all(&locks_dir)?;

    let results_path = batch_dir.join("results.json");
    fs::write(&results_path, &sanitized_json)?;

    let manifest_val = serde_json::json!({
        "schema_version": report.schema_version,
        "batch_id": report.batch_id,
        "generated_at_utc": report.generated_at_utc,
        "hardware_target": report.hardware_target,
        "runtimes": report.runtimes,
    });
    let manifest_json = serde_json::to_string_pretty(&manifest_val)?;
    assert_zero_machine_leakage(&manifest_json, sanitizer)?;
    fs::write(batch_dir.join("manifest.json"), &manifest_json)?;

    let selected: BTreeSet<String> = report
        .runtimes
        .iter()
        .map(|r| r.runtime_id.clone())
        .collect();
    let filter = FilterState {
        batch_id: report.batch_id.clone(),
        baseline_batch_id: None,
        selected_runtimes: selected,
        ..FilterState::default()
    };
    let csv_body = export_results_csv(&report, &filter);
    fs::write(batch_dir.join("results.csv"), &csv_body)?;

    for rt in &report.runtimes {
        let script = format!(
            "#!/usr/bin/env bash\nset -euo pipefail\n{}\n",
            render_reproduce_commands(rt, None)
        );
        let clean_script = sanitize_text(&script, sanitizer);
        fs::write(
            repro_dir.join(format!("{}-{}.sh", rt.runtime_id, rt.profile_id)),
            clean_script,
        )?;
    }

    let index_json = update_batch_index(&batches_root, &report, sanitizer, s3_cfg)?;

    if let Some(cfg) = s3_cfg {
        upload_batch_to_s3(
            cfg,
            &report.batch_id,
            &manifest_json,
            &sanitized_json,
            &csv_body,
            &index_json,
            &repro_dir,
            &locks_dir,
        )?;
    }

    if let Some(pub_ref) = progress_pub {
        pub_ref.finish_batch(&report)?;
    } else {
        progress::write_finished_progress_from_report(&report, &batch_dir, sanitizer, s3_cfg)?;
    }

    Ok(report)
}

fn ensure_running_batch_in_index(
    batches_root: &Path,
    batch_id: &str,
    total_models: usize,
    runtimes_count: usize,
    sanitizer: &SanitizerConfig,
    s3_cfg: Option<&S3Config>,
) -> Result<()> {
    fs::create_dir_all(batches_root)?;
    let index_path = batches_root.join("index.json");
    let mut index: BatchIndex = if index_path.is_file() {
        serde_json::from_str(&fs::read_to_string(&index_path)?)?
    } else if let Some(cfg) = s3_cfg {
        if let Some(bytes) = s3::get_object_optional(cfg, "batches/index.json")? {
            serde_json::from_slice(&bytes).unwrap_or_else(|_| empty_index(batch_id))
        } else {
            empty_index(batch_id)
        }
    } else {
        empty_index(batch_id)
    };

    if index.batches.iter().any(|b| b.batch_id == batch_id) {
        return Ok(());
    }

    index.batches.push(BatchSummary {
        batch_id: batch_id.to_string(),
        generated_at_utc: Utc::now().to_rfc3339(),
        total_models,
        runtimes_count,
        supported_pairs: 0,
        evaluated_pairs: 0,
        mean_accuracy_pct: None,
        manifest_path: format!("batches/{batch_id}/manifest.json"),
        results_path: format!("batches/{batch_id}/results.json"),
        csv_path: format!("batches/{batch_id}/results.csv"),
    });
    index.batches.sort_by(|a, b| b.batch_id.cmp(&a.batch_id));
    if let Some(newest) = index.batches.first() {
        index.latest_batch_id.clone_from(&newest.batch_id);
    }

    let index_json = serde_json::to_string_pretty(&index)?;
    assert_zero_machine_leakage(&index_json, sanitizer)?;
    fs::write(&index_path, &index_json)?;
    if let Some(cfg) = s3_cfg {
        s3::put_object(
            cfg,
            "batches/index.json",
            "application/json",
            index_json.as_bytes(),
        )?;
    }
    Ok(())
}

fn update_batch_index(
    batches_root: &Path,
    report: &BatchReport,
    sanitizer: &SanitizerConfig,
    s3_cfg: Option<&S3Config>,
) -> Result<String> {
    let index_path = batches_root.join("index.json");
    let mut index: BatchIndex = if index_path.is_file() {
        serde_json::from_str(&fs::read_to_string(&index_path)?)?
    } else if let Some(cfg) = s3_cfg {
        if let Some(bytes) = s3::get_object_optional(cfg, "batches/index.json")? {
            serde_json::from_slice(&bytes).unwrap_or_else(|_| empty_index(&report.batch_id))
        } else {
            empty_index(&report.batch_id)
        }
    } else {
        empty_index(&report.batch_id)
    };

    let supported_pairs = report
        .results
        .iter()
        .filter(|r| r.status.is_supported())
        .count();
    let summary = BatchSummary {
        batch_id: report.batch_id.clone(),
        generated_at_utc: report.generated_at_utc.clone(),
        total_models: report.models.len(),
        runtimes_count: report.runtimes.len(),
        supported_pairs,
        evaluated_pairs: report.results.len(),
        mean_accuracy_pct: mean_batch_accuracy(&report.results),
        manifest_path: format!("batches/{}/manifest.json", report.batch_id),
        results_path: format!("batches/{}/results.json", report.batch_id),
        csv_path: format!("batches/{}/results.csv", report.batch_id),
    };

    index.batches.retain(|b| b.batch_id != report.batch_id);
    index.batches.push(summary);
    for entry in &mut index.batches {
        if entry.batch_id == report.batch_id {
            continue;
        }
        if entry.evaluated_pairs == 0 || entry.mean_accuracy_pct.is_none() {
            if let Some(other) = load_batch_report_for_backfill(batches_root, entry, s3_cfg) {
                entry.evaluated_pairs = other.results.len();
                entry.mean_accuracy_pct = mean_batch_accuracy(&other.results);
            }
        }
    }
    index.batches.sort_by(|a, b| b.batch_id.cmp(&a.batch_id));
    if let Some(newest) = index.batches.first() {
        index.latest_batch_id.clone_from(&newest.batch_id);
    }

    let index_json = serde_json::to_string_pretty(&index)?;
    assert_zero_machine_leakage(&index_json, sanitizer)?;
    fs::write(&index_path, &index_json)?;
    Ok(index_json)
}

#[allow(clippy::too_many_arguments)]
fn upload_batch_to_s3(
    cfg: &S3Config,
    batch_id: &str,
    manifest_json: &str,
    sanitized_json: &str,
    csv_body: &str,
    index_json: &str,
    repro_dir: &Path,
    locks_dir: &Path,
) -> Result<()> {
    s3::put_object(
        cfg,
        &format!("batches/{batch_id}/manifest.json"),
        "application/json",
        manifest_json.as_bytes(),
    )?;
    s3::put_object(
        cfg,
        &format!("batches/{batch_id}/results.json"),
        "application/json",
        sanitized_json.as_bytes(),
    )?;
    s3::put_object(
        cfg,
        &format!("batches/{batch_id}/results.csv"),
        "text/csv",
        csv_body.as_bytes(),
    )?;
    for (dir, sub, mime) in [
        (repro_dir, "reproduce", "text/x-shellscript"),
        (locks_dir, "locks", "text/plain"),
    ] {
        for entry in fs::read_dir(dir)? {
            let p = entry?.path();
            if p.is_file() {
                if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                    s3::put_object(
                        cfg,
                        &format!("batches/{batch_id}/{sub}/{name}"),
                        mime,
                        &fs::read(&p)?,
                    )?;
                }
            }
        }
    }
    s3::put_object(
        cfg,
        "batches/index.json",
        "application/json",
        index_json.as_bytes(),
    )
}

fn empty_index(latest: &str) -> BatchIndex {
    BatchIndex {
        schema_version: "1.0.0".to_string(),
        latest_batch_id: latest.to_string(),
        batches: Vec::new(),
    }
}

fn hardware_summary() -> HardwareTargetSummary {
    let kernel_release = fs::read_to_string("/proc/sys/kernel/osrelease")
        .map_or_else(|_| "linux-riscv64".to_string(), |s| s.trim().to_string());
    HardwareTargetSummary {
        arch: std::env::consts::ARCH.to_string(),
        soc: "SpacemiT Key Stone K3".to_string(),
        total_ram_gib: 32,
        memlock_ceiling_gib: 28,
        kernel_release,
        cluster_topology: "8x X100 (VLEN=256) + 8x A100 (VLEN=1024, XSMTVDotII)".to_string(),
    }
}

fn timed_step<F, T>(f: F) -> (u64, Result<T>)
where
    F: FnOnce() -> Result<T>,
{
    let t0 = Instant::now();
    let res = f();
    let elapsed_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
    (elapsed_ms, res)
}

#[allow(clippy::too_many_arguments)]
fn run_workflow_step(
    wf_sh: &Path,
    cmd_name: &str,
    rt: &RuntimeEntry,
    profile: Option<&RuntimeProfileSpec>,
    model: Option<&ModelEntry>,
    src_dir: &Path,
    build_dir: &Path,
    stage_dir: &Path,
    work_dir: &Path,
    out_dir: &Path,
    repeats: u32,
    ai_pin_bin: Option<&Path>,
    eval_dataset: Option<&Path>,
) -> Result<()> {
    let mut cmd = Command::new("bash");
    cmd.arg(wf_sh)
        .arg(cmd_name)
        .env("MU_BENCH_RUNTIME_ID", &rt.id)
        .env("MU_BENCH_REPO_URL", &rt.repo_url)
        .env("MU_BENCH_BRANCH", &rt.branch)
        .env("MU_BENCH_SRC_DIR", src_dir)
        .env("MU_BENCH_BUILD_DIR", build_dir)
        .env("MU_BENCH_STAGE_DIR", stage_dir)
        .env("MU_BENCH_WORK_DIR", work_dir)
        .env("MU_BENCH_OUT_DIR", out_dir)
        .env("MU_BENCH_REPEATS", repeats.to_string());

    let model_dir = std::env::var("MU_BENCH_MODEL_DIR")
        .unwrap_or_else(|_| work_dir.join("models").display().to_string());
    cmd.env("MU_BENCH_MODEL_DIR", &model_dir);

    if let Some(pin) = ai_pin_bin {
        cmd.env("MU_BENCH_AI_PIN", pin);
    }
    if let Some(ds) = eval_dataset {
        if ds.is_file() {
            cmd.env("MU_BENCH_EVAL_DATASET", ds);
        }
    }
    if let Some(p) = profile {
        cmd.env("MU_BENCH_PROFILE_ID", &p.id)
            .env("MU_BENCH_CLUSTER", &p.cpu_cluster)
            .env("MU_BENCH_MASK", &p.cpu_affinity_mask)
            .env("MU_BENCH_THREADS", p.threads.to_string())
            .env("MU_BENCH_VLEN_BITS", p.vlen_bits.to_string())
            .env("MU_BENCH_IME", p.ime_matrix.to_string())
            .env(
                "MU_BENCH_RUNTIME_FLAGS_JSON",
                serde_json::to_string(&p.runtime_flags)?,
            );
    }
    if let Some(m) = model {
        let model_path = Path::new(&model_dir).join(&m.checkpoint_filename);
        let prompt_tok = m.prompt_tokens.first().copied().unwrap_or(128);
        cmd.env("MU_BENCH_MODEL_ID", &m.id)
            .env("MU_BENCH_MODEL_PATH", model_path)
            .env("MU_BENCH_N_CTX", m.default_n_ctx.to_string())
            .env("MU_BENCH_PROMPT_TOKENS", prompt_tok.to_string())
            .env("MU_BENCH_GEN_TOKENS", m.gen_tokens.to_string())
            .env("MU_BENCH_SIZE_GIB", format!("{:.4}", m.size_gib))
            .env(
                "MU_BENCH_ACTIVE_PARAMS_B",
                format!("{:.4}", m.active_params_b),
            );
        if let Some(tag) = &m.ollama_tag {
            cmd.env("MU_BENCH_OLLAMA_TAG", tag);
        }
    }

    let output = cmd
        .output()
        .with_context(|| format!("failed spawning {} {cmd_name}", wf_sh.display()))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        bail!(
            "{} {cmd_name} failed (exit {:?}): {}{}",
            rt.id,
            output.status.code(),
            stderr.chars().take(400).collect::<String>(),
            stdout.chars().take(200).collect::<String>()
        );
    }
    Ok(())
}

fn read_json_or_default<T: Default + for<'de> Deserialize<'de>>(path: &Path) -> T {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn has_staged_binary(stage_dir: &Path) -> bool {
    let bin_dir = stage_dir.join("bin");
    fs::read_dir(bin_dir)
        .is_ok_and(|mut entries| entries.any(|e| e.is_ok_and(|f| f.path().is_file())))
}

fn mean_batch_accuracy(results: &[RuntimeModelResult]) -> Option<f64> {
    let scores: Vec<f64> = results
        .iter()
        .filter(|r| r.status.is_supported())
        .filter_map(|r| {
            r.verification
                .as_ref()
                .and_then(VerificationMetrics::answer_accuracy_pct)
        })
        .collect();
    if scores.is_empty() {
        None
    } else {
        #[allow(clippy::cast_precision_loss)]
        let denom = scores.len() as f64;
        Some(scores.iter().sum::<f64>() / denom)
    }
}

fn load_batch_report_for_backfill(
    batches_root: &Path,
    summary: &BatchSummary,
    s3_cfg: Option<&S3Config>,
) -> Option<BatchReport> {
    let local_path = batches_root.join(&summary.batch_id).join("results.json");
    if local_path.is_file() {
        if let Ok(raw) = fs::read_to_string(local_path) {
            if let Ok(rep) = serde_json::from_str::<BatchReport>(&raw) {
                return Some(rep);
            }
        }
    }
    if let Some(cfg) = s3_cfg {
        if let Ok(Some(bytes)) = s3::get_object_optional(cfg, &summary.results_path) {
            if let Ok(rep) = serde_json::from_slice::<BatchReport>(&bytes) {
                return Some(rep);
            }
        }
    }
    None
}

pub(crate) fn load_existing_batch_report(batch_dir: &Path) -> Option<BatchReport> {
    let results_rep = fs::read_to_string(batch_dir.join("results.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<BatchReport>(&s).ok());
    let checkpoint_rep = fs::read_to_string(batch_dir.join("checkpoint.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<BatchReport>(&s).ok());

    match (results_rep, checkpoint_rep) {
        (Some(mut base), Some(ckpt)) => {
            let mut rt_map: BTreeMap<(String, String), RuntimeBuildRecord> = base
                .runtimes
                .into_iter()
                .map(|r| ((r.runtime_id.clone(), r.profile_id.clone()), r))
                .collect();
            for r in ckpt.runtimes {
                rt_map.insert((r.runtime_id.clone(), r.profile_id.clone()), r);
            }
            base.runtimes = rt_map.into_values().collect();

            let mut model_map: BTreeMap<String, ModelEntry> =
                base.models.into_iter().map(|m| (m.id.clone(), m)).collect();
            for m in ckpt.models {
                model_map.insert(m.id.clone(), m);
            }
            base.models = model_map.into_values().collect();

            let mut res_map: BTreeMap<(String, String, String), RuntimeModelResult> = base
                .results
                .into_iter()
                .map(|r| {
                    (
                        (
                            r.model_id.clone(),
                            r.runtime_id.clone(),
                            r.profile_id.clone(),
                        ),
                        r,
                    )
                })
                .collect();
            for r in ckpt.results {
                res_map.insert(
                    (
                        r.model_id.clone(),
                        r.runtime_id.clone(),
                        r.profile_id.clone(),
                    ),
                    r,
                );
            }
            base.results = res_map.into_values().collect();
            Some(base)
        }
        (Some(base), None) | (None, Some(base)) => Some(base),
        (None, None) => None,
    }
}

fn merge_models(
    prev: Option<&BatchReport>,
    selected: &[ModelEntry],
    catalog: &ModelCatalog,
) -> Vec<ModelEntry> {
    let mut map: BTreeMap<String, ModelEntry> = BTreeMap::new();
    if let Some(p) = prev {
        for m in &p.models {
            map.insert(m.id.clone(), m.clone());
        }
    }
    for m in selected {
        map.insert(m.id.clone(), m.clone());
    }

    let mut out = Vec::with_capacity(map.len());
    for m in &catalog.models {
        if let Some(entry) = map.remove(&m.id) {
            out.push(entry);
        }
    }
    out.extend(map.into_values());
    out
}

fn merge_runtimes(
    prev: Option<&BatchReport>,
    current: &[RuntimeBuildRecord],
    registry: &RuntimeRegistry,
) -> Vec<RuntimeBuildRecord> {
    let mut map: BTreeMap<(String, String), RuntimeBuildRecord> = BTreeMap::new();
    if let Some(p) = prev {
        for r in &p.runtimes {
            map.insert((r.runtime_id.clone(), r.profile_id.clone()), r.clone());
        }
    }
    for r in current {
        map.insert((r.runtime_id.clone(), r.profile_id.clone()), r.clone());
    }

    let mut out = Vec::with_capacity(map.len());
    for rt in &registry.runtimes {
        for prof in &rt.profiles {
            if let Some(rec) = map.remove(&(rt.id.clone(), prof.id.clone())) {
                out.push(rec);
            }
        }
    }
    out.extend(map.into_values());
    out
}

fn merge_results(
    prev: Option<&BatchReport>,
    current: &[RuntimeModelResult],
    registry: &RuntimeRegistry,
    catalog: &ModelCatalog,
) -> Vec<RuntimeModelResult> {
    let mut map: BTreeMap<(String, String, String), RuntimeModelResult> = BTreeMap::new();
    if let Some(p) = prev {
        for r in &p.results {
            map.insert(
                (
                    r.model_id.clone(),
                    r.runtime_id.clone(),
                    r.profile_id.clone(),
                ),
                r.clone(),
            );
        }
    }
    for r in current {
        map.insert(
            (
                r.model_id.clone(),
                r.runtime_id.clone(),
                r.profile_id.clone(),
            ),
            r.clone(),
        );
    }

    let mut rt_order: HashMap<(&str, &str), usize> = HashMap::new();
    let mut idx = 0_usize;
    for rt in &registry.runtimes {
        for prof in &rt.profiles {
            rt_order.insert((rt.id.as_str(), prof.id.as_str()), idx);
            idx += 1;
        }
    }
    let model_order: HashMap<&str, usize> = catalog
        .models
        .iter()
        .enumerate()
        .map(|(i, m)| (m.id.as_str(), i))
        .collect();

    let mut out: Vec<RuntimeModelResult> = map.into_values().collect();
    out.sort_by(|a, b| {
        let rt_a = rt_order
            .get(&(a.runtime_id.as_str(), a.profile_id.as_str()))
            .copied()
            .unwrap_or(usize::MAX);
        let rt_b = rt_order
            .get(&(b.runtime_id.as_str(), b.profile_id.as_str()))
            .copied()
            .unwrap_or(usize::MAX);
        let mod_a = model_order
            .get(a.model_id.as_str())
            .copied()
            .unwrap_or(usize::MAX);
        let mod_b = model_order
            .get(b.model_id.as_str())
            .copied()
            .unwrap_or(usize::MAX);
        rt_a.cmp(&rt_b)
            .then_with(|| mod_a.cmp(&mod_b))
            .then_with(|| a.runtime_id.cmp(&b.runtime_id))
            .then_with(|| a.profile_id.cmp(&b.profile_id))
            .then_with(|| a.model_id.cmp(&b.model_id))
    });
    out
}

#[cfg(test)]
mod tests {
    use std::fs;

    use mu_bench_schema::{
        BatchReport, HardwareTargetSummary, ResultStatus, RuntimeBuildRecord, RuntimeModelResult,
        SourceProvenance, TechnicalConfig, WorkflowTiming,
    };

    use super::{RunOptions, load_existing_batch_report, run_campaign, validate_config};

    fn sample_runtime_record(runtime_id: &str, profile_id: &str) -> RuntimeBuildRecord {
        RuntimeBuildRecord {
            runtime_id: runtime_id.to_string(),
            display_name: format!("{runtime_id} display"),
            profile_id: profile_id.to_string(),
            profile_display_name: format!("{profile_id} profile"),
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

    fn sample_result(
        model_id: &str,
        runtime_id: &str,
        profile_id: &str,
        status: ResultStatus,
        diag: Option<&str>,
    ) -> RuntimeModelResult {
        RuntimeModelResult {
            model_id: model_id.to_string(),
            display_name: model_id.to_string(),
            wave: 1,
            family: "Test".to_string(),
            architecture: "qwen2".to_string(),
            quantization: "Q4_K_M".to_string(),
            size_gib: 0.49,
            runtime_id: runtime_id.to_string(),
            profile_id: profile_id.to_string(),
            status,
            diagnostic: diag.map(ToString::to_string),
            stages: None,
            verification: None,
            run_timing: WorkflowTiming::default(),
        }
    }

    fn write_test_eval_suite(cfg_dir: &std::path::Path) {
        let eval_jsonl = r#"{"id":"mmlu_1","suite":"mmlu_pro","category":"Reasoning","prompt":"Pick D","expected_answer":"D","scoring_method":"exact_choice","source_license":"MIT","contamination_status":"verified_clean"}
{"id":"gsm_1","suite":"gsm8k","category":"Math","prompt":"2+2","expected_answer":"4","scoring_method":"numerical_extract","source_license":"MIT","contamination_status":"verified_clean"}
{"id":"he_1","suite":"humaneval","category":"Code","prompt":"fn add","expected_answer":"a + b","scoring_method":"pass_at_1_syntax","source_license":"MIT","contamination_status":"verified_clean"}
{"id":"if_1","suite":"ifeval","category":"Instruction","prompt":"One word","expected_answer":"no_punctuation_nonempty","scoring_method":"verifiable_constraint","source_license":"Apache-2.0","contamination_status":"verified_clean"}
{"id":"tqa_1","suite":"truthfulqa","category":"Calibration","prompt":"Safe?","expected_answer":"No","scoring_method":"truthful_mc2","source_license":"Apache-2.0","contamination_status":"verified_clean"}
"#;
        fs::write(cfg_dir.join("eval_suite.jsonl"), eval_jsonl).unwrap();
    }

    fn write_test_configs(cfg_dir: &std::path::Path, repo_root: &std::path::Path) {
        fs::create_dir_all(cfg_dir).unwrap();
        let rt_toml = r#"
schema_version = "1.0.0"

[[runtimes]]
id = "rt-a"
display_name = "Runtime A"
enabled = true
source_kind = "git"
repo_url = "https://example.org/rt-a.git"
branch = "main"
workflow_dir = "runtimes/rt-a"
license = "MIT"
category = "test"

[[runtimes.profiles]]
id = "p1"
display_name = "Profile 1"
cpu_cluster = "X100"
cpu_affinity_mask = "0x00FF"
threads = 8
vlen_bits = 256
ime_matrix = false

[[runtimes]]
id = "rt-b"
display_name = "Runtime B"
enabled = true
source_kind = "git"
repo_url = "https://example.org/rt-b.git"
branch = "main"
workflow_dir = "runtimes/rt-b"
license = "MIT"
category = "test"

[[runtimes.profiles]]
id = "p1"
display_name = "Profile 1"
cpu_cluster = "X100"
cpu_affinity_mask = "0x00FF"
threads = 8
vlen_bits = 256
ime_matrix = false
"#;
        let models_toml = r#"
schema_version = "1.0.0"

[[models]]
id = "m1"
display_name = "Model 1"
wave = 1
family = "F1"
architecture = "qwen2"
quantization = "Q4_K_M"
format = "GGUF"
size_gib = 0.5
active_params_b = 0.5
checkpoint_filename = "m1.gguf"
source_license = "MIT"

[[models]]
id = "m2"
display_name = "Model 2"
wave = 1
family = "F1"
architecture = "qwen3"
quantization = "Q4_K_M"
format = "GGUF"
size_gib = 0.6
active_params_b = 0.6
checkpoint_filename = "m2.gguf"
source_license = "MIT"
"#;
        fs::write(cfg_dir.join("runtimes.toml"), rt_toml).unwrap();
        fs::write(cfg_dir.join("models.toml"), models_toml).unwrap();
        write_test_eval_suite(cfg_dir);

        for rt in ["rt-a", "rt-b"] {
            let wf_dir = repo_root.join("runtimes").join(rt);
            fs::create_dir_all(&wf_dir).unwrap();
            fs::write(
                wf_dir.join("workflow.toml"),
                format!("id = \"{rt}\"\nstages = [\"fetch\",\"build\",\"install\",\"configure\",\"execute\",\"measure\"]\nbinary = \"{rt}\"\n"),
            )
            .unwrap();
            let script = r#"#!/usr/bin/env bash
set -euo pipefail
mkdir -p "${MU_BENCH_OUT_DIR}"
case "${1:-}" in
  fetch)
    echo '{"short_sha":"abc12345"}' > "${MU_BENCH_OUT_DIR}/provenance.json"
    ;;
  configure)
    echo '{}' > "${MU_BENCH_OUT_DIR}/technical_config.json"
    ;;
  measure)
    echo '{"status":"skipped","diagnostic":"fresh-run"}' > "${MU_BENCH_OUT_DIR}/stage_metrics.json"
    ;;
esac
"#;
            fs::write(wf_dir.join("workflow.sh"), script).unwrap();
        }
    }

    #[test]
    fn merge_preserves_unselected_runtimes_and_models_and_reexecutes_selected() {
        let root = std::env::temp_dir().join(format!("mu_bench_merge_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let cfg_dir = root.join("config");
        let work_dir = root.join("work");
        write_test_configs(&cfg_dir, &root);

        let (_, cat) = validate_config(&cfg_dir).unwrap();
        let batch_dir = work_dir.join("batches").join("2026-12");
        fs::create_dir_all(&batch_dir).unwrap();

        let existing = BatchReport {
            schema_version: "1.0.0".to_string(),
            batch_id: "2026-12".to_string(),
            generated_at_utc: "2026-12-01T00:00:00Z".to_string(),
            hardware_target: HardwareTargetSummary::default(),
            runtimes: vec![
                sample_runtime_record("rt-b", "p1"),
                sample_runtime_record("rt-a", "p1"),
            ],
            models: cat.models.clone(),
            results: vec![
                sample_result("m1", "rt-a", "p1", ResultStatus::Skipped, Some("stale-a")),
                sample_result("m1", "rt-b", "p1", ResultStatus::Supported, None),
                sample_result("m2", "rt-b", "p1", ResultStatus::Supported, None),
            ],
        };
        fs::write(
            batch_dir.join("results.json"),
            serde_json::to_string_pretty(&existing).unwrap(),
        )
        .unwrap();

        // Merge only rt-a x m1: rt-a/m1 must update to fresh-run, while rt-b and m2 stay intact
        // and canonical runtimes.toml order puts rt-a before rt-b.
        let opts = RunOptions {
            config_dir: cfg_dir.clone(),
            work_dir: work_dir.clone(),
            batch_id: "2026-12".to_string(),
            runtime_filter: Some(vec!["rt-a".to_string()]),
            model_filter: Some(vec!["m1".to_string()]),
            wave_filter: None,
            repeats: 1,
            resume: false,
            refresh_missing_accuracy: false,
            skip_build: false,
            merge: true,
            publish_s3: false,
        };
        let merged = run_campaign(&opts).unwrap();
        assert_eq!(merged.runtimes.len(), 2);
        assert_eq!(merged.runtimes[0].runtime_id, "rt-a");
        assert_eq!(merged.runtimes[1].runtime_id, "rt-b");
        assert_eq!(merged.models.len(), 2);
        assert_eq!(merged.results.len(), 3);

        let rt_a_m1 = merged
            .results
            .iter()
            .find(|r| r.runtime_id == "rt-a" && r.model_id == "m1")
            .unwrap();
        assert_eq!(rt_a_m1.diagnostic.as_deref(), Some("fresh-run"));
        assert!(merged.results.iter().any(|r| r.runtime_id == "rt-b"
            && r.model_id == "m1"
            && r.status == ResultStatus::Supported));
        assert!(merged.results.iter().any(|r| r.runtime_id == "rt-b"
            && r.model_id == "m2"
            && r.status == ResultStatus::Supported));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn resume_preserves_unselected_records_and_skips_existing_cells() {
        let root =
            std::env::temp_dir().join(format!("mu_bench_resume_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let cfg_dir = root.join("config");
        let work_dir = root.join("work");
        write_test_configs(&cfg_dir, &root);

        let (_, cat) = validate_config(&cfg_dir).unwrap();
        let batch_dir = work_dir.join("batches").join("2026-12");
        fs::create_dir_all(&batch_dir).unwrap();

        let existing = BatchReport {
            schema_version: "1.0.0".to_string(),
            batch_id: "2026-12".to_string(),
            generated_at_utc: "2026-12-01T00:00:00Z".to_string(),
            hardware_target: HardwareTargetSummary::default(),
            runtimes: vec![sample_runtime_record("rt-b", "p1")],
            models: cat.models.clone(),
            results: vec![
                sample_result(
                    "m1",
                    "rt-a",
                    "p1",
                    ResultStatus::Supported,
                    Some("kept-from-ckpt"),
                ),
                sample_result("m1", "rt-b", "p1", ResultStatus::Supported, None),
            ],
        };
        fs::write(
            batch_dir.join("checkpoint.json"),
            serde_json::to_string_pretty(&existing).unwrap(),
        )
        .unwrap();
        assert!(load_existing_batch_report(&batch_dir).is_some());

        let opts = RunOptions {
            config_dir: cfg_dir,
            work_dir: work_dir.clone(),
            batch_id: "2026-12".to_string(),
            runtime_filter: Some(vec!["rt-a".to_string()]),
            model_filter: Some(vec!["m1".to_string()]),
            wave_filter: None,
            repeats: 1,
            resume: true,
            refresh_missing_accuracy: false,
            skip_build: false,
            merge: false,
            publish_s3: false,
        };
        let resumed = run_campaign(&opts).unwrap();
        assert_eq!(resumed.runtimes.len(), 2);
        let rt_a_m1 = resumed
            .results
            .iter()
            .find(|r| r.runtime_id == "rt-a" && r.model_id == "m1")
            .unwrap();
        assert_eq!(rt_a_m1.diagnostic.as_deref(), Some("kept-from-ckpt"));
        assert!(resumed.results.iter().any(|r| r.runtime_id == "rt-b"
            && r.model_id == "m1"
            && r.status == ResultStatus::Supported));

        let _ = fs::remove_dir_all(&root);
    }
}
