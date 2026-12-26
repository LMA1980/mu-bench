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
    CellProgressStatus, EvalDatasetItem, EvalItemResponse, FilterState, HardwareTargetSummary,
    ModalityEvalItem, ModelCatalog, ModelEntry, ModelModality, ProgressInit, ResultStatus,
    ReviewArtifactKind, ReviewArtifactRef, RuntimeBuildRecord, RuntimeEntry, RuntimeModelResult,
    RuntimeProfileSpec, RuntimeRegistry, SanitizerConfig, SourceProvenance, StageSplitMetrics,
    TechnicalConfig, VerificationMetrics, WorkflowTiming, assert_zero_machine_leakage,
    export_results_csv, parse_cad_dfm_eval_suite_jsonl, parse_eval_suite_jsonl,
    parse_modality_eval_suite_jsonl, parse_qoe_eval_suite_jsonl,
    parse_specialized_eval_suite_jsonl, render_reproduce_commands, rescore_modality_verification,
    rescore_verification, sanitize_json_value, sanitize_text, score_verification,
    validate_artifact_rel_path, validate_glb_or_ply_bytes, validate_png_or_webp_bytes,
    validate_svg_security_and_xml, validate_wav_signal_bytes,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};

const DEFAULT_MAX_REVIEW_ARTIFACT_MIB: u64 = 8;
const MAX_REVIEW_ARTIFACTS_PER_CELL: usize = 8;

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
    /// Optional explicit runtime profile ID filter (`--profiles`).
    pub profile_filter: Option<Vec<String>>,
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

    let _ = load_all_modality_eval_suites(config_dir)?;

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
    if let Ok(out) = Command::new("hostname").output() {
        if out.status.success() {
            let full = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !full.is_empty() {
                if let Some((short, _)) = full.split_once('.') {
                    if !short.is_empty() && !hostnames.iter().any(|h| h == short) {
                        hostnames.push(short.to_string());
                    }
                }
                if !hostnames.iter().any(|h| h == &full) {
                    hostnames.push(full);
                }
            }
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
    let mut workspace_prefixes = vec![work_dir.display().to_string()];
    if let Ok(canon) = fs::canonicalize(work_dir) {
        let cs = canon.display().to_string();
        if !workspace_prefixes.iter().any(|p| p == &cs) {
            workspace_prefixes.push(cs);
        }
    }
    let model_dir = std::env::var("MU_BENCH_MODEL_DIR")
        .unwrap_or_else(|_| work_dir.join("models").display().to_string());
    let mut model_dir_prefixes = vec![model_dir.clone()];
    if let Ok(canon) = fs::canonicalize(&model_dir) {
        let cs = canon.display().to_string();
        if !model_dir_prefixes.iter().any(|p| p == &cs) {
            model_dir_prefixes.push(cs);
        }
    }
    SanitizerConfig {
        hostnames,
        forbidden_tokens,
        workspace_prefixes,
        model_dir_prefixes,
        toolchain_dir_prefixes: vec!["/opt/gcc-17".to_string(), "/opt/llvm-24".to_string()],
    }
}

type ResultKeyMap = BTreeMap<(String, String, String), RuntimeModelResult>;
type RuntimeRecordMap = BTreeMap<(String, String), RuntimeBuildRecord>;

struct PreparedProfile<'a> {
    rt: &'a RuntimeEntry,
    profile: &'a RuntimeProfileSpec,
    src_dir: PathBuf,
    build_dir: PathBuf,
    stage_dir: PathBuf,
    prof_out: PathBuf,
    wf_sh: PathBuf,
    fetch_ms: u64,
    build_ms: u64,
    install_ms: u64,
    cfg_ms: u64,
    build_err: Option<String>,
    cfg_err: Option<String>,
    provenance: SourceProvenance,
    tech_cfg: TechnicalConfig,
    runtime_only_sum_ms: u64,
}

struct CampaignContext<'a> {
    opts: &'a RunOptions,
    repo_root: &'a Path,
    locks_dir: &'a Path,
    eval_dataset: &'a Path,
    self_bin: Option<&'a Path>,
    sanitizer: &'a SanitizerConfig,
    existing_runtimes: &'a BTreeMap<(String, String), RuntimeBuildRecord>,
}

/// Return `true` when `batch_dir` contains a `.frozen` marker preventing mutations or uploads.
#[must_use]
pub fn is_batch_frozen(batch_dir: &Path) -> bool {
    batch_dir.join(".frozen").exists()
}

fn guard_frozen_batch(batch_dir: &Path, batch_id: &str, op: &str) -> Result<Option<BatchReport>> {
    if !is_batch_frozen(batch_dir) {
        return Ok(None);
    }
    eprintln!("Batch {batch_id} is frozen (.frozen present); skipping {op}.");
    let report = load_existing_batch_report(batch_dir).with_context(|| {
        format!("batch {batch_id} is frozen (.frozen present) and has no existing report")
    })?;
    Ok(Some(report))
}

/// Execute the automated benchmark campaign across selected runtimes and models.
///
/// Phase 1 prepares (`fetch`/`build`/`install`/`configure`) all selected runtimes up front and
/// publishes an initial sanitized batch snapshot containing the full model catalog and runtime
/// matrix. Phase 2 evaluates models in Wave 1..=8 order across all prepared runtime profiles and
/// publishes incremental sanitized snapshots after each model completes.
///
/// # Errors
/// Returns an error if config validation, sanitization, or final S3 publishing fails.
pub fn run_campaign(opts: &RunOptions) -> Result<BatchReport> {
    let batch_dir = opts.work_dir.join("batches").join(&opts.batch_id);
    if let Some(report) = guard_frozen_batch(&batch_dir, &opts.batch_id, "campaign run")? {
        return Ok(report);
    }

    let (registry, catalog) = validate_config(&opts.config_dir)?;
    let repo_root = opts
        .config_dir
        .parent()
        .unwrap_or(&opts.config_dir)
        .to_path_buf();
    let sanitizer = build_sanitizer_config(&opts.work_dir);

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

    let (selected_models, selected_runtimes) =
        filter_catalog_and_registry(&registry, &catalog, opts);

    let self_bin = std::env::current_exe().ok();
    let eval_dataset_raw = opts.config_dir.join("eval_suite.jsonl");
    let eval_dataset = fs::canonicalize(&eval_dataset_raw).unwrap_or(eval_dataset_raw);
    let eval_suite = parse_eval_suite_jsonl(&fs::read_to_string(&eval_dataset)?)?;
    let (prev_report, mut existing_results, existing_runtimes) =
        load_prior_campaign_state(opts, &batch_dir, &catalog, &sanitizer);
    let mut progress_pub = init_progress_publisher(
        opts,
        &batch_dir,
        &batches_root,
        &selected_runtimes,
        &selected_models,
        prev_report.as_ref(),
        &existing_results,
        &catalog,
        &registry,
        &sanitizer,
        s3_cfg.as_ref(),
    );

    let ctx = CampaignContext {
        opts,
        repo_root: &repo_root,
        locks_dir: &locks_dir,
        eval_dataset: &eval_dataset,
        self_bin: self_bin.as_deref(),
        sanitizer: &sanitizer,
        existing_runtimes: &existing_runtimes,
    };

    // Phase 1: prepare every enabled runtime and profile up front before model evaluation.
    let mut prepared_profiles = prepare_runtimes(&ctx, &selected_runtimes, &mut progress_pub)?;
    let checkpoint_path = batch_dir.join("checkpoint.json");
    let mut results = Vec::new();
    publish_mid_run_snapshot(
        opts,
        prev_report.as_ref(),
        &prepared_profiles,
        &selected_models,
        &eval_suite,
        &results,
        &registry,
        &catalog,
        &checkpoint_path,
        &sanitizer,
        s3_cfg.as_ref(),
        true,
        "initial",
    )?;

    // Phase 2: evaluate models in Wave 1..=8 order across all prepared runtime profiles.
    run_model_wave_loop(
        &ctx,
        &selected_models,
        &eval_suite,
        &mut prepared_profiles,
        prev_report.as_ref(),
        &mut existing_results,
        &mut results,
        &registry,
        &catalog,
        &checkpoint_path,
        s3_cfg.as_ref(),
        &mut progress_pub,
    )?;

    let report = build_snapshot_report(
        &opts.batch_id,
        prev_report.as_ref(),
        &build_runtime_records(&prepared_profiles),
        &selected_models,
        &eval_suite,
        &results,
        &registry,
        &catalog,
    );
    finalize_and_publish_batch_with_progress(
        &report,
        &opts.work_dir,
        &sanitizer,
        s3_cfg.as_ref(),
        Some(&mut progress_pub),
    )
}

fn load_prior_campaign_state(
    opts: &RunOptions,
    batch_dir: &Path,
    catalog: &ModelCatalog,
    sanitizer: &SanitizerConfig,
) -> (Option<BatchReport>, ResultKeyMap, RuntimeRecordMap) {
    let loaded = (opts.resume || opts.merge || opts.skip_build)
        .then(|| load_existing_batch_report(batch_dir))
        .flatten();
    let prev_report = if opts.resume {
        recover_uncheckpointed_cells_into_report(loaded, opts, catalog, sanitizer)
    } else {
        loaded
    };
    let (existing_results, existing_runtimes) = collect_existing_state(
        prev_report.as_ref(),
        &batch_dir.join("manifest.json"),
        opts.resume,
        opts.refresh_missing_accuracy,
    );
    (prev_report, existing_results, existing_runtimes)
}

fn filter_catalog_and_registry(
    registry: &RuntimeRegistry,
    catalog: &ModelCatalog,
    opts: &RunOptions,
) -> (Vec<ModelEntry>, Vec<RuntimeEntry>) {
    let selected_models = catalog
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
    let macos_tiers = detect_macos_perflevel_names();
    let selected_runtimes = registry
        .enabled_runtimes()
        .into_iter()
        .filter(|rt| {
            opts.runtime_filter
                .as_ref()
                .is_none_or(|list| list.iter().any(|id| id == &rt.id))
        })
        .filter_map(|rt| {
            let mut cloned = rt.clone();
            if let Some(ref profs) = opts.profile_filter {
                cloned
                    .profiles
                    .retain(|p| profs.iter().any(|id| id == &p.id));
                if cloned.profiles.is_empty() {
                    return None;
                }
            } else {
                let matched: Vec<RuntimeProfileSpec> = cloned
                    .profiles
                    .iter()
                    .filter(|p| {
                        p.matches_arch(std::env::consts::ARCH)
                            && macos_tier_supported(p, macos_tiers.as_deref())
                    })
                    .cloned()
                    .collect();
                if !matched.is_empty() {
                    cloned.profiles = matched;
                }
            }
            Some(cloned)
        })
        .collect();
    (selected_models, selected_runtimes)
}

fn detect_macos_perflevel_names() -> Option<Vec<String>> {
    if !cfg!(target_os = "macos") {
        return None;
    }
    let mut names = Vec::new();
    for idx in 0..4 {
        let key = format!("hw.perflevel{idx}.name");
        if let Ok(out) = Command::new("sysctl").args(["-n", &key]).output() {
            if out.status.success() {
                let name = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !name.is_empty() {
                    names.push(name);
                }
            }
        }
    }
    (!names.is_empty()).then_some(names)
}

fn macos_tier_supported(profile: &RuntimeProfileSpec, macos_tiers: Option<&[String]>) -> bool {
    let Some(tiers) = macos_tiers else {
        return true;
    };
    let lower_id = profile.id.to_ascii_lowercase();
    if lower_id == "m5-perf" {
        return tiers.iter().any(|t| t.eq_ignore_ascii_case("performance"));
    }
    if lower_id == "m5-eff" {
        return tiers.iter().any(|t| t.eq_ignore_ascii_case("efficiency"));
    }
    if lower_id == "m5-super" {
        return tiers.iter().any(|t| t.eq_ignore_ascii_case("super"));
    }
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CellEvalOutcome {
    ReusedExisting,
    StaticRefusal,
    Executed,
}

#[allow(clippy::too_many_arguments)]
fn run_model_wave_loop(
    ctx: &CampaignContext<'_>,
    selected_models: &[ModelEntry],
    eval_suite: &[EvalDatasetItem],
    prepared_profiles: &mut [PreparedProfile<'_>],
    prev_report: Option<&BatchReport>,
    existing_results: &mut ResultKeyMap,
    results: &mut Vec<RuntimeModelResult>,
    registry: &RuntimeRegistry,
    catalog: &ModelCatalog,
    checkpoint_path: &Path,
    s3_cfg: Option<&S3Config>,
    progress_pub: &mut ProgressPublisher,
) -> Result<()> {
    for model in selected_models {
        let mut dirty_static_snapshot = false;
        for prof_idx in 0..prepared_profiles.len() {
            let (cell, outcome) = evaluate_model_for_profile(
                ctx,
                model,
                &mut prepared_profiles[prof_idx],
                existing_results,
                progress_pub,
            )?;
            let cell_status = cell.status;
            let rt_id = prepared_profiles[prof_idx].rt.id.clone();
            let prof_id = prepared_profiles[prof_idx].profile.id.clone();
            results.push(cell);
            match outcome {
                CellEvalOutcome::Executed => {
                    // Publish results/index BEFORE flushing progress.json so pollers never observe
                    // an incremented finished_cells count while results.json is still stale.
                    publish_mid_run_snapshot(
                        ctx.opts,
                        prev_report,
                        prepared_profiles,
                        selected_models,
                        eval_suite,
                        results,
                        registry,
                        catalog,
                        checkpoint_path,
                        ctx.sanitizer,
                        s3_cfg,
                        false,
                        &format!("{}:{rt_id}:{prof_id}", model.id),
                    )?;
                    progress_pub.mark_cell_finished(&model.id, &rt_id, &prof_id, cell_status, true);
                    dirty_static_snapshot = false;
                }
                CellEvalOutcome::StaticRefusal => {
                    dirty_static_snapshot = true;
                }
                CellEvalOutcome::ReusedExisting => {}
            }
        }
        if dirty_static_snapshot {
            publish_mid_run_snapshot(
                ctx.opts,
                prev_report,
                prepared_profiles,
                selected_models,
                eval_suite,
                results,
                registry,
                catalog,
                checkpoint_path,
                ctx.sanitizer,
                s3_cfg,
                false,
                &model.id,
            )?;
            let _ = progress_pub.flush();
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn init_progress_publisher(
    opts: &RunOptions,
    batch_dir: &Path,
    batches_root: &Path,
    selected_runtimes: &[RuntimeEntry],
    selected_models: &[ModelEntry],
    prev_report: Option<&BatchReport>,
    existing_results: &ResultKeyMap,
    catalog: &ModelCatalog,
    registry: &RuntimeRegistry,
    sanitizer: &SanitizerConfig,
    s3_cfg: Option<&S3Config>,
) -> ProgressPublisher {
    let now_utc = Utc::now().to_rfc3339();
    let mut initial_progress = BatchProgressReport::from_catalog_and_report(ProgressInit {
        batch_id: &opts.batch_id,
        state: BatchLifecycleState::Running,
        now_utc: &now_utc,
        selected_runtimes,
        selected_models,
        prev_report,
        catalog,
        registry,
        preserve_selected_existing: opts.resume,
    });
    if opts.resume && opts.refresh_missing_accuracy {
        reset_missing_accuracy_progress(
            &mut initial_progress,
            selected_runtimes,
            selected_models,
            existing_results,
            &now_utc,
        );
    }
    let _ = ensure_running_batch_in_index(
        batches_root,
        &opts.batch_id,
        initial_progress.rows.len(),
        initial_progress.columns.len(),
        sanitizer,
        s3_cfg,
    );
    let mut progress_pub = ProgressPublisher::new(
        initial_progress,
        batch_dir.to_path_buf(),
        sanitizer.clone(),
        s3_cfg.cloned(),
    );
    let _ = progress_pub.flush();
    progress_pub
}

#[allow(clippy::too_many_arguments)]
fn publish_mid_run_snapshot(
    opts: &RunOptions,
    prev_report: Option<&BatchReport>,
    prepared_profiles: &[PreparedProfile<'_>],
    selected_models: &[ModelEntry],
    eval_suite: &[EvalDatasetItem],
    results: &[RuntimeModelResult],
    registry: &RuntimeRegistry,
    catalog: &ModelCatalog,
    checkpoint_path: &Path,
    sanitizer: &SanitizerConfig,
    s3_cfg: Option<&S3Config>,
    include_static_dirs: bool,
    label: &str,
) -> Result<()> {
    let snap = build_snapshot_report(
        &opts.batch_id,
        prev_report,
        &build_runtime_records(prepared_profiles),
        selected_models,
        eval_suite,
        results,
        registry,
        catalog,
    );
    let _ = fs::write(checkpoint_path, serde_json::to_string_pretty(&snap)?);
    if let Err(err) = write_and_publish_batch_artifacts(
        &snap,
        &opts.work_dir,
        sanitizer,
        s3_cfg,
        false,
        include_static_dirs,
    ) {
        eprintln!("warning: mid-run snapshot publication ({label}) failed: {err:#}");
    }
    Ok(())
}

fn collect_existing_state(
    prev_report: Option<&BatchReport>,
    existing_manifest_path: &Path,
    resume: bool,
    refresh_missing_accuracy: bool,
) -> (ResultKeyMap, RuntimeRecordMap) {
    let mut existing_results: BTreeMap<(String, String, String), RuntimeModelResult> =
        BTreeMap::new();
    let mut existing_runtimes: BTreeMap<(String, String), RuntimeBuildRecord> = BTreeMap::new();
    if let Some(prev) = prev_report {
        for rt_rec in &prev.runtimes {
            existing_runtimes.insert(
                (rt_rec.runtime_id.clone(), rt_rec.profile_id.clone()),
                rt_rec.clone(),
            );
        }
        if resume {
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
            if refresh_missing_accuracy {
                existing_results.retain(|_, r| {
                    !r.status.is_supported()
                        || r.verification
                            .as_ref()
                            .and_then(VerificationMetrics::answer_accuracy_pct)
                            .is_some()
                });
            }
        }
    }
    if existing_manifest_path.is_file() {
        if let Ok(raw) = fs::read_to_string(existing_manifest_path) {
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
    (existing_results, existing_runtimes)
}

fn reset_missing_accuracy_progress(
    progress: &mut BatchProgressReport,
    selected_runtimes: &[RuntimeEntry],
    selected_models: &[ModelEntry],
    existing_results: &BTreeMap<(String, String, String), RuntimeModelResult>,
    now_utc: &str,
) {
    for rt in selected_runtimes {
        for prof in &rt.profiles {
            for m in selected_models {
                let ck = (m.id.clone(), rt.id.clone(), prof.id.clone());
                if !existing_results.contains_key(&ck) {
                    progress.set_cell_status(
                        &m.id,
                        &rt.id,
                        &prof.id,
                        CellProgressStatus::Pending,
                        None,
                        now_utc,
                    );
                }
            }
        }
    }
}

fn prepare_runtimes<'a>(
    ctx: &CampaignContext<'_>,
    selected_runtimes: &'a [RuntimeEntry],
    progress_pub: &mut ProgressPublisher,
) -> Result<Vec<PreparedProfile<'a>>> {
    let mut prepared = Vec::new();
    for rt in selected_runtimes {
        prepare_single_runtime(ctx, rt, progress_pub, &mut prepared)?;
    }
    Ok(prepared)
}

#[allow(clippy::too_many_arguments)]
fn run_runtime_build_step(
    ctx: &CampaignContext<'_>,
    rt: &RuntimeEntry,
    wf_sh: &Path,
    step: &str,
    staged_ready: bool,
    prior_ms: u64,
    paths: (&Path, &Path, &Path, &Path),
    progress_pub: &mut ProgressPublisher,
) -> (u64, Result<()>) {
    if staged_ready {
        return (prior_ms, Ok(()));
    }
    progress_pub.mark_column_phase(&rt.id, None, Some(step), CellProgressStatus::Processing);
    let (src_dir, build_dir, stage_dir, out_dir) = paths;
    timed_step(|| {
        run_workflow_step(
            wf_sh,
            step,
            rt,
            None,
            None,
            src_dir,
            build_dir,
            stage_dir,
            &ctx.opts.work_dir,
            out_dir,
            ctx.opts.repeats,
            ctx.self_bin,
            Some(ctx.eval_dataset),
        )
    })
}

fn prepare_single_runtime<'a>(
    ctx: &CampaignContext<'_>,
    rt: &'a RuntimeEntry,
    progress_pub: &mut ProgressPublisher,
    prepared: &mut Vec<PreparedProfile<'a>>,
) -> Result<()> {
    let rt_work = ctx.opts.work_dir.join("runtime-runs").join(&rt.id);
    let src_dir = ctx.opts.work_dir.join("src").join(&rt.id);
    let build_dir = ctx.opts.work_dir.join("build").join(&rt.id);
    let stage_dir = ctx.opts.work_dir.join("stage").join(&rt.id);
    let out_dir = rt_work.join("meta");
    fs::create_dir_all(&out_dir)?;

    let wf_sh = ctx.repo_root.join(&rt.workflow_dir).join("workflow.sh");
    let same_batch_built = ctx.opts.resume
        && !ctx.opts.merge
        && !rt.profiles.is_empty()
        && rt.profiles.iter().all(|p| {
            ctx.existing_runtimes
                .get(&(rt.id.clone(), p.id.clone()))
                .is_some_and(|rec| rec.status == ResultStatus::Supported)
        });
    let staged_ready = (ctx.opts.skip_build || same_batch_built) && has_staged_binary(&stage_dir);
    let prev_rec = rt
        .profiles
        .first()
        .and_then(|p| ctx.existing_runtimes.get(&(rt.id.clone(), p.id.clone())));
    let prev_timing = prev_rec.map(|r| &r.timing);
    let prior_build_failed = ctx.opts.skip_build
        && !has_staged_binary(&stage_dir)
        && prev_rec.is_some_and(|rec| rec.status == ResultStatus::BuildFailed);
    let paths = (
        src_dir.as_path(),
        build_dir.as_path(),
        stage_dir.as_path(),
        out_dir.as_path(),
    );

    let (fetch_ms, build_ms, install_ms, provenance, build_err) = if prior_build_failed {
        let rec = prev_rec.expect("checked above");
        let prov = if rec.provenance.short_sha.is_empty() {
            load_runtime_provenance(ctx, rt, &out_dir)?
        } else {
            rec.provenance.clone()
        };
        let err_msg = rec
            .build_log_excerpt
            .clone()
            .unwrap_or_else(|| "skipped build after prior build_failed".to_string());
        (
            rec.timing.fetch_duration_ms,
            rec.timing.build_duration_ms,
            rec.timing.install_duration_ms,
            prov,
            Some(err_msg),
        )
    } else {
        execute_runtime_build_pipeline(
            ctx,
            rt,
            &wf_sh,
            staged_ready,
            prev_timing,
            paths,
            &out_dir,
            progress_pub,
        )?
    };

    for profile in &rt.profiles {
        prepared.push(prepare_runtime_profile(
            ctx,
            rt,
            profile,
            &rt_work,
            &wf_sh,
            paths,
            (fetch_ms, build_ms, install_ms),
            build_err.as_deref(),
            &provenance,
            progress_pub,
        )?);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn execute_runtime_build_pipeline(
    ctx: &CampaignContext<'_>,
    rt: &RuntimeEntry,
    wf_sh: &Path,
    staged_ready: bool,
    prev_timing: Option<&WorkflowTiming>,
    paths: (&Path, &Path, &Path, &Path),
    out_dir: &Path,
    progress_pub: &mut ProgressPublisher,
) -> Result<(u64, u64, u64, SourceProvenance, Option<String>)> {
    let (fetch_ms, fetch_res) = run_runtime_build_step(
        ctx,
        rt,
        wf_sh,
        "fetch",
        staged_ready,
        prev_timing.map_or(0, |t| t.fetch_duration_ms),
        paths,
        progress_pub,
    );
    let provenance = load_runtime_provenance(ctx, rt, out_dir)?;
    let (build_ms, build_res) = if fetch_res.is_ok() {
        run_runtime_build_step(
            ctx,
            rt,
            wf_sh,
            "build",
            staged_ready,
            prev_timing.map_or(0, |t| t.build_duration_ms),
            paths,
            progress_pub,
        )
    } else {
        (0, Ok(()))
    };
    let (install_ms, install_res) = if fetch_res.is_ok() && build_res.is_ok() {
        run_runtime_build_step(
            ctx,
            rt,
            wf_sh,
            "install",
            staged_ready,
            prev_timing.map_or(0, |t| t.install_duration_ms),
            paths,
            progress_pub,
        )
    } else {
        (0, Ok(()))
    };

    let build_err = fetch_res
        .err()
        .or_else(|| build_res.err())
        .or_else(|| install_res.err())
        .map(|e| sanitize_text(&e.to_string(), ctx.sanitizer));
    Ok((fetch_ms, build_ms, install_ms, provenance, build_err))
}

#[allow(clippy::too_many_arguments)]
fn prepare_runtime_profile<'a>(
    ctx: &CampaignContext<'_>,
    rt: &'a RuntimeEntry,
    profile: &'a RuntimeProfileSpec,
    rt_work: &Path,
    wf_sh: &Path,
    paths: (&Path, &Path, &Path, &Path),
    timings: (u64, u64, u64),
    build_err: Option<&str>,
    provenance: &SourceProvenance,
    progress_pub: &mut ProgressPublisher,
) -> Result<PreparedProfile<'a>> {
    let (src_dir, build_dir, stage_dir, _) = paths;
    let (fetch_ms, build_ms, install_ms) = timings;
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
                wf_sh,
                "configure",
                rt,
                Some(profile),
                None,
                src_dir,
                build_dir,
                stage_dir,
                &ctx.opts.work_dir,
                &prof_out,
                ctx.opts.repeats,
                ctx.self_bin,
                Some(ctx.eval_dataset),
            )
        })
    } else {
        (0, Ok(()))
    };
    let cfg_err = cfg_res
        .err()
        .map(|e| sanitize_text(&e.to_string(), ctx.sanitizer));

    let mut tech_cfg =
        read_json_or_default::<TechnicalConfig>(&prof_out.join("technical_config.json"));
    if tech_cfg.soc.is_empty() {
        if let Some(prev_rt) = ctx
            .existing_runtimes
            .get(&(rt.id.clone(), profile.id.clone()))
        {
            tech_cfg = prev_rt.technical_config.clone();
        }
    }
    let phase_label = if build_err.is_some() {
        "build_failed"
    } else {
        "staged"
    };
    progress_pub.mark_column_phase(
        &rt.id,
        Some(&profile.id),
        Some(phase_label),
        CellProgressStatus::Pending,
    );

    Ok(PreparedProfile {
        rt,
        profile,
        src_dir: src_dir.to_path_buf(),
        build_dir: build_dir.to_path_buf(),
        stage_dir: stage_dir.to_path_buf(),
        prof_out,
        wf_sh: wf_sh.to_path_buf(),
        fetch_ms,
        build_ms,
        install_ms,
        cfg_ms,
        build_err: build_err.map(ToString::to_string),
        cfg_err,
        provenance: provenance.clone(),
        tech_cfg,
        runtime_only_sum_ms: 0,
    })
}

fn load_runtime_provenance(
    ctx: &CampaignContext<'_>,
    rt: &RuntimeEntry,
    out_dir: &Path,
) -> Result<SourceProvenance> {
    let mut provenance = read_json_or_default::<SourceProvenance>(&out_dir.join("provenance.json"));
    if provenance.repo_url.is_empty() {
        if let Some(prev_rt) = rt
            .profiles
            .first()
            .and_then(|p| ctx.existing_runtimes.get(&(rt.id.clone(), p.id.clone())))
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
        fs::copy(&lock_src, ctx.locks_dir.join(&lock_name))?;
        provenance.lockfile_rel_path = Some(format!("locks/{lock_name}"));
    }
    Ok(provenance)
}

fn evaluate_model_for_profile(
    ctx: &CampaignContext<'_>,
    model: &ModelEntry,
    prep: &mut PreparedProfile<'_>,
    existing_results: &mut ResultKeyMap,
    progress_pub: &mut ProgressPublisher,
) -> Result<(RuntimeModelResult, CellEvalOutcome)> {
    let ck_key = (
        model.id.clone(),
        prep.rt.id.clone(),
        prep.profile.id.clone(),
    );
    if let Some(prev) = existing_results.remove(&ck_key) {
        prep.runtime_only_sum_ms = prep
            .runtime_only_sum_ms
            .saturating_add(prev.run_timing.runtime_only_duration_ms);
        progress_pub.mark_cell_finished(
            &model.id,
            &prep.rt.id,
            &prep.profile.id,
            prev.status,
            false,
        );
        return Ok((prev, CellEvalOutcome::ReusedExisting));
    }

    if let Some(static_cell) = static_refusal_cell(model, prep) {
        progress_pub.mark_cell_finished(
            &model.id,
            &prep.rt.id,
            &prep.profile.id,
            static_cell.status,
            false,
        );
        return Ok((static_cell, CellEvalOutcome::StaticRefusal));
    }

    let model_out = prep.prof_out.join(&model.id);
    fs::create_dir_all(&model_out)?;
    progress_pub.mark_cell_processing(&model.id, &prep.rt.id, &prep.profile.id);
    let (exec_ms, exec_res) = timed_step(|| {
        run_workflow_step(
            &prep.wf_sh,
            "execute",
            prep.rt,
            Some(prep.profile),
            Some(model),
            &prep.src_dir,
            &prep.build_dir,
            &prep.stage_dir,
            &ctx.opts.work_dir,
            &model_out,
            ctx.opts.repeats,
            ctx.self_bin,
            Some(ctx.eval_dataset),
        )?;
        run_workflow_step(
            &prep.wf_sh,
            "measure",
            prep.rt,
            Some(prep.profile),
            Some(model),
            &prep.src_dir,
            &prep.build_dir,
            &prep.stage_dir,
            &ctx.opts.work_dir,
            &model_out,
            ctx.opts.repeats,
            ctx.self_bin,
            Some(ctx.eval_dataset),
        )
    });
    prep.runtime_only_sum_ms = prep.runtime_only_sum_ms.saturating_add(exec_ms);

    let cell = build_executed_cell(ctx, model, prep, &model_out, exec_ms, exec_res);
    Ok((cell, CellEvalOutcome::Executed))
}

fn build_refusal_result(
    model: &ModelEntry,
    prep: &PreparedProfile<'_>,
    status: ResultStatus,
    diagnostic: String,
    run_timing: WorkflowTiming,
) -> RuntimeModelResult {
    RuntimeModelResult {
        model_id: model.id.clone(),
        display_name: model.display_name.clone(),
        wave: model.wave,
        modality: Some(model.modality),
        family: model.family.clone(),
        architecture: model.architecture.clone(),
        quantization: model.quantization.clone(),
        size_gib: model.size_gib,
        runtime_id: prep.rt.id.clone(),
        profile_id: prep.profile.id.clone(),
        status,
        diagnostic: Some(diagnostic),
        stages: None,
        verification: None,
        run_timing,
    }
}

fn static_refusal_cell(
    model: &ModelEntry,
    prep: &PreparedProfile<'_>,
) -> Option<RuntimeModelResult> {
    if let Some(err_msg) = &prep.build_err {
        let timing = WorkflowTiming {
            fetch_duration_ms: prep.fetch_ms,
            build_duration_ms: prep.build_ms,
            install_duration_ms: prep.install_ms,
            configure_duration_ms: prep.cfg_ms,
            runtime_only_duration_ms: 0,
            total_duration_ms: 0,
        }
        .with_summed_total();
        return Some(build_refusal_result(
            model,
            prep,
            ResultStatus::BuildFailed,
            err_msg.clone(),
            timing,
        ));
    }
    if !prep.rt.allows_modality(model.modality) {
        let allowed: Vec<&str> = prep
            .rt
            .supported_modalities
            .iter()
            .map(|m| m.as_str())
            .collect();
        return Some(build_refusal_result(
            model,
            prep,
            ResultStatus::UnsupportedModality,
            format!(
                "{} does not support modality '{}' (allowed: {})",
                prep.rt.id,
                model.modality.as_str(),
                allowed.join(", ")
            ),
            WorkflowTiming::default(),
        ));
    }
    if model.is_structurally_unsupported_for(&prep.rt.id)
        && let Some(reason) = &model.structural_unsupported_reason
    {
        let st = if reason.to_ascii_lowercase().contains("memlock") {
            ResultStatus::MemlockExceeded
        } else {
            ResultStatus::UnsupportedArch
        };
        return Some(build_refusal_result(
            model,
            prep,
            st,
            reason.clone(),
            WorkflowTiming::default(),
        ));
    }
    if !prep.rt.allows_quantization(&model.quantization) {
        return Some(build_refusal_result(
            model,
            prep,
            ResultStatus::UnsupportedQuant,
            format!(
                "{} is gated strictly to ternary quantizations ({}); checkpoint uses {}",
                prep.rt.id,
                prep.rt.supported_quantizations.join(", "),
                model.quantization
            ),
            WorkflowTiming::default(),
        ));
    }
    prep.cfg_err.as_ref().map(|cfg_err_msg| {
        build_refusal_result(
            model,
            prep,
            ResultStatus::RuntimeError,
            cfg_err_msg.clone(),
            WorkflowTiming::default(),
        )
    })
}

fn build_executed_cell(
    ctx: &CampaignContext<'_>,
    model: &ModelEntry,
    prep: &PreparedProfile<'_>,
    model_out: &Path,
    exec_ms: u64,
    exec_res: Result<()>,
) -> RuntimeModelResult {
    let timing = WorkflowTiming {
        fetch_duration_ms: 0,
        build_duration_ms: prep.build_ms,
        install_duration_ms: prep.install_ms,
        configure_duration_ms: prep.cfg_ms,
        runtime_only_duration_ms: exec_ms,
        total_duration_ms: 0,
    }
    .with_summed_total();

    match exec_res {
        Ok(()) => {
            let mut measured: MeasuredOutput =
                read_json_or_default(&model_out.join("stage_metrics.json"));
            if let Some(ref mut stages) = measured.stages {
                crate::nvme_telemetry::backfill_nvme_telemetry(model_out, exec_ms, stages);
            }
            let mut verification = measured.verification;
            let batch_dir = ctx.opts.work_dir.join("batches").join(&ctx.opts.batch_id);
            let harvested = harvest_review_artifacts(
                model_out,
                &batch_dir,
                &prep.rt.id,
                &prep.profile.id,
                &model.id,
            );
            if !harvested.is_empty() {
                let v = verification.get_or_insert_with(VerificationMetrics::default);
                if let Some(first) = v.items.first_mut() {
                    for art in harvested {
                        if !first.artifacts.iter().any(|a| a.sha256 == art.sha256) {
                            first.artifacts.push(art);
                        }
                    }
                } else {
                    v.items.push(mu_bench_schema::EvalItemVerdict {
                        id: format!("{}_sample", model.id),
                        output: String::new(),
                        passed: measured.status.is_supported(),
                        modality: Some(model.modality),
                        metric_name: None,
                        metric_value: None,
                        threshold: None,
                        artifacts: harvested,
                    });
                }
            }
            RuntimeModelResult {
                model_id: model.id.clone(),
                display_name: model.display_name.clone(),
                wave: model.wave,
                modality: Some(model.modality),
                family: model.family.clone(),
                architecture: model.architecture.clone(),
                quantization: model.quantization.clone(),
                size_gib: model.size_gib,
                runtime_id: prep.rt.id.clone(),
                profile_id: prep.profile.id.clone(),
                status: measured.status,
                diagnostic: measured
                    .diagnostic
                    .map(|d| sanitize_text(&d, ctx.sanitizer)),
                stages: measured.stages,
                verification,
                run_timing: timing,
            }
        }
        Err(e) => RuntimeModelResult {
            model_id: model.id.clone(),
            display_name: model.display_name.clone(),
            wave: model.wave,
            modality: Some(model.modality),
            family: model.family.clone(),
            architecture: model.architecture.clone(),
            quantization: model.quantization.clone(),
            size_gib: model.size_gib,
            runtime_id: prep.rt.id.clone(),
            profile_id: prep.profile.id.clone(),
            status: ResultStatus::RuntimeError,
            diagnostic: Some(sanitize_text(&e.to_string(), ctx.sanitizer)),
            stages: None,
            verification: None,
            run_timing: timing,
        },
    }
}

fn build_runtime_records(prepared: &[PreparedProfile<'_>]) -> Vec<RuntimeBuildRecord> {
    prepared
        .iter()
        .map(|prep| RuntimeBuildRecord {
            runtime_id: prep.rt.id.clone(),
            display_name: prep.rt.display_name.clone(),
            profile_id: prep.profile.id.clone(),
            profile_display_name: prep.profile.display_name.clone(),
            license: prep.rt.license.clone(),
            status: if prep.build_err.is_some() {
                ResultStatus::BuildFailed
            } else {
                ResultStatus::Supported
            },
            provenance: prep.provenance.clone(),
            technical_config: prep.tech_cfg.clone(),
            timing: WorkflowTiming {
                fetch_duration_ms: prep.fetch_ms,
                build_duration_ms: prep.build_ms,
                install_duration_ms: prep.install_ms,
                configure_duration_ms: prep.cfg_ms,
                runtime_only_duration_ms: prep.runtime_only_sum_ms,
                total_duration_ms: 0,
            }
            .with_summed_total(),
            build_log_excerpt: prep.build_err.clone(),
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn build_snapshot_report(
    batch_id: &str,
    prev_report: Option<&BatchReport>,
    build_records: &[RuntimeBuildRecord],
    selected_models: &[ModelEntry],
    eval_suite: &[EvalDatasetItem],
    results: &[RuntimeModelResult],
    registry: &RuntimeRegistry,
    catalog: &ModelCatalog,
) -> BatchReport {
    let resolved_suite = if eval_suite.is_empty() {
        prev_report.map_or_else(Vec::new, |p| p.eval_suite.clone())
    } else {
        eval_suite.to_vec()
    };
    let modality_eval_suite = prev_report.map_or_else(Vec::new, |p| p.modality_eval_suite.clone());
    BatchReport {
        schema_version: "1.0.0".to_string(),
        batch_id: batch_id.to_string(),
        generated_at_utc: Utc::now().to_rfc3339(),
        hardware_target: hardware_summary(),
        runtimes: merge_runtimes(prev_report, build_records, registry),
        models: merge_models(prev_report, selected_models, catalog),
        eval_suite: resolved_suite,
        modality_eval_suite,
        results: merge_results(prev_report, results, registry, catalog),
    }
}

/// Re-score an existing published/checkpointed batch against `config/eval_suite.jsonl`
/// without re-running model inference.
///
/// When `backfill_runtime_runs` is enabled, cells whose stored `verification.items` are empty
/// attempt to load `runtime-runs/<runtime>/<profile>/<model>/eval_responses.json` from `work_dir`.
///
/// # Errors
/// Returns an error if `eval_suite.jsonl` cannot be parsed, the target batch does not exist,
/// or sanitization / S3 publishing fails.
pub fn rescore_existing_batch(
    batch_id: &str,
    config_dir: &Path,
    work_dir: &Path,
    backfill_runtime_runs: bool,
    prune_unregistered_runtimes: bool,
    publish_s3: bool,
) -> Result<BatchReport> {
    let batch_dir = work_dir.join("batches").join(batch_id);
    if let Some(report) = guard_frozen_batch(&batch_dir, batch_id, "rescore-batch")? {
        return Ok(report);
    }

    let eval_path = config_dir.join("eval_suite.jsonl");
    let eval_raw = fs::read_to_string(&eval_path)
        .with_context(|| format!("failed reading eval suite {}", eval_path.display()))?;
    let eval_suite = parse_eval_suite_jsonl(&eval_raw)
        .with_context(|| format!("invalid eval suite {}", eval_path.display()))?;
    let modality_eval_suite = load_all_modality_eval_suites(config_dir)?;

    let mut report = load_existing_batch_report(&batch_dir)
        .with_context(|| format!("no existing batch report found in {}", batch_dir.display()))?;
    if prune_unregistered_runtimes {
        let (registry, _) = validate_config(config_dir)?;
        let allowed_profiles: BTreeSet<(String, String)> = registry
            .enabled_runtimes()
            .into_iter()
            .flat_map(|rt| {
                rt.profiles
                    .iter()
                    .map(move |prof| (rt.id.clone(), prof.id.clone()))
            })
            .collect();
        report.runtimes.retain(|rt| {
            allowed_profiles.contains(&(rt.runtime_id.clone(), rt.profile_id.clone()))
        });
        report.results.retain(|res| {
            allowed_profiles.contains(&(res.runtime_id.clone(), res.profile_id.clone()))
        });
    }
    let model_modalities: HashMap<String, mu_bench_schema::ModelModality> = report
        .models
        .iter()
        .map(|m| (m.id.clone(), m.modality))
        .collect();

    for result in &mut report.results {
        if !result.status.is_supported() {
            continue;
        }
        let modality = result
            .modality
            .or_else(|| model_modalities.get(&result.model_id).copied())
            .unwrap_or(mu_bench_schema::ModelModality::CausalLm);
        let missing_items = result
            .verification
            .as_ref()
            .is_none_or(|v| v.items.is_empty());
        if backfill_runtime_runs && missing_items {
            let resp_path = work_dir
                .join("runtime-runs")
                .join(&result.runtime_id)
                .join(&result.profile_id)
                .join(&result.model_id)
                .join("eval_responses.json");
            if let Ok(raw) = fs::read_to_string(&resp_path) {
                if let Ok(responses) = serde_json::from_str::<Vec<EvalItemResponse>>(&raw) {
                    if !responses.is_empty() {
                        let repeats = result.verification.as_ref().map_or(3, |v| v.repeats);
                        let det = result
                            .verification
                            .as_ref()
                            .is_some_and(|v| v.deterministic);
                        let digest = result
                            .verification
                            .as_ref()
                            .and_then(|v| v.greedy_token_digest.clone());
                        result.verification = Some(score_verification(
                            &eval_suite,
                            &responses,
                            repeats,
                            det,
                            digest,
                        ));
                        continue;
                    }
                }
            }
        }
        if let Some(prev_verif) = &result.verification {
            if let Some(updated) =
                rescore_modality_verification(&modality_eval_suite, modality, prev_verif)
            {
                result.verification = Some(updated);
            } else if let Some(updated) = rescore_verification(&eval_suite, prev_verif) {
                result.verification = Some(updated);
            }
        }
    }

    report.eval_suite = eval_suite;
    report.modality_eval_suite = modality_eval_suite;
    report.generated_at_utc = Utc::now().to_rfc3339();
    let sanitizer = build_sanitizer_config(work_dir);
    finalize_and_publish_batch(&report, work_dir, &sanitizer, publish_s3)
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
    let batch_dir = work_dir.join("batches").join(&raw_report.batch_id);
    if is_batch_frozen(&batch_dir) {
        eprintln!(
            "Batch {} is frozen (.frozen present); skipping artifact publication.",
            raw_report.batch_id
        );
        return Ok(raw_report.clone());
    }
    let report =
        write_and_publish_batch_artifacts(raw_report, work_dir, sanitizer, s3_cfg, true, true)?;
    let batch_dir = work_dir.join("batches").join(&report.batch_id);
    if let Some(pub_ref) = progress_pub {
        pub_ref.finish_batch(&report)?;
    } else {
        progress::write_finished_progress_from_report(&report, &batch_dir, sanitizer, s3_cfg)?;
    }

    Ok(report)
}

fn write_and_publish_batch_artifacts(
    raw_report: &BatchReport,
    work_dir: &Path,
    sanitizer: &SanitizerConfig,
    s3_cfg: Option<&S3Config>,
    strict_s3: bool,
    include_static_dirs: bool,
) -> Result<BatchReport> {
    let batch_dir = work_dir.join("batches").join(&raw_report.batch_id);
    if is_batch_frozen(&batch_dir) {
        bail!(
            "batch {} is frozen (.frozen present); refusing to write or publish artifacts",
            raw_report.batch_id
        );
    }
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

    let artifacts_dir = batch_dir.join("artifacts");
    if let Some(cfg) = s3_cfg {
        let res = upload_batch_to_s3(
            cfg,
            &report.batch_id,
            &manifest_json,
            &sanitized_json,
            &csv_body,
            &index_json,
            &repro_dir,
            &locks_dir,
            &artifacts_dir,
            include_static_dirs,
        );
        if strict_s3 {
            res?;
        } else if let Err(err) = res {
            eprintln!(
                "warning: mid-run S3 upload for {} failed: {err:#}",
                report.batch_id
            );
        }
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
    sort_batch_summaries_newest_first(&mut index.batches);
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
    sort_batch_summaries_newest_first(&mut index.batches);
    if let Some(newest) = index.batches.first() {
        index.latest_batch_id.clone_from(&newest.batch_id);
    }

    let index_json = serde_json::to_string_pretty(&index)?;
    assert_zero_machine_leakage(&index_json, sanitizer)?;
    fs::write(&index_path, &index_json)?;
    Ok(index_json)
}

fn sort_batch_summaries_newest_first(batches: &mut [BatchSummary]) {
    batches.sort_by(|a, b| {
        let ta = chrono::DateTime::parse_from_rfc3339(&a.generated_at_utc).ok();
        let tb = chrono::DateTime::parse_from_rfc3339(&b.generated_at_utc).ok();
        let ord = match (ta, tb) {
            (Some(da), Some(db)) => db.cmp(&da),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => b.generated_at_utc.cmp(&a.generated_at_utc),
        };
        ord.then_with(|| b.batch_id.cmp(&a.batch_id))
    });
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
    artifacts_dir: &Path,
    include_static_dirs: bool,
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
    if include_static_dirs {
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
    }
    if artifacts_dir.is_dir() {
        upload_artifacts_recursive(cfg, batch_id, artifacts_dir, artifacts_dir)?;
    }
    s3::put_object(
        cfg,
        "batches/index.json",
        "application/json",
        index_json.as_bytes(),
    )
}

fn upload_artifacts_recursive(
    cfg: &S3Config,
    batch_id: &str,
    root: &Path,
    cur: &Path,
) -> Result<()> {
    for entry in fs::read_dir(cur)? {
        let path = entry?.path();
        if path.is_dir() {
            upload_artifacts_recursive(cfg, batch_id, root, &path)?;
        } else if path.is_file() {
            if let Ok(rel) = path.strip_prefix(root) {
                let rel_posix = rel.to_string_lossy().replace('\\', "/");
                let rel_key = format!("artifacts/{rel_posix}");
                if validate_artifact_rel_path(&rel_key) {
                    let mime = artifact_mime_for_path(&path);
                    s3::put_object(
                        cfg,
                        &format!("batches/{batch_id}/{rel_key}"),
                        mime,
                        &fs::read(&path)?,
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn max_review_artifact_bytes() -> u64 {
    let mib = std::env::var("MU_BENCH_MAX_ARTIFACT_MIB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map_or(DEFAULT_MAX_REVIEW_ARTIFACT_MIB, |v| v.clamp(1, 16));
    mib.saturating_mul(1024 * 1024)
}

fn sanitize_path_segment(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn artifact_mime_and_kind(path: &Path) -> Option<(&'static str, ReviewArtifactKind)> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())?
        .to_ascii_lowercase();
    match ext.as_str() {
        "wav" => Some(("audio/wav", ReviewArtifactKind::Audio)),
        "flac" => Some(("audio/flac", ReviewArtifactKind::Audio)),
        "png" => Some(("image/png", ReviewArtifactKind::Image)),
        "webp" => Some(("image/webp", ReviewArtifactKind::Image)),
        "svg" => Some(("image/svg+xml", ReviewArtifactKind::Svg)),
        "mp4" => Some(("video/mp4", ReviewArtifactKind::Video)),
        "webm" => Some(("video/webm", ReviewArtifactKind::Video)),
        "glb" => Some(("model/gltf-binary", ReviewArtifactKind::Model3d)),
        "ply" => Some(("text/plain", ReviewArtifactKind::Model3d)),
        "json" => Some(("application/json", ReviewArtifactKind::JsonOverlay)),
        _ => None,
    }
}

fn artifact_mime_for_path(path: &Path) -> &'static str {
    artifact_mime_and_kind(path).map_or("application/octet-stream", |(m, _)| m)
}

fn harvest_review_artifacts(
    model_out: &Path,
    batch_dir: &Path,
    runtime_id: &str,
    profile_id: &str,
    model_id: &str,
) -> Vec<ReviewArtifactRef> {
    let src_dir = model_out.join("artifacts");
    if !src_dir.is_dir() {
        return Vec::new();
    }
    let max_bytes = max_review_artifact_bytes();
    let bucket_dir = format!(
        "{}__{}__{}",
        sanitize_path_segment(runtime_id),
        sanitize_path_segment(profile_id),
        sanitize_path_segment(model_id)
    );
    let dst_dir = batch_dir.join("artifacts").join(&bucket_dir);
    let Ok(entries) = fs::read_dir(&src_dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    files.sort();

    let mut out = Vec::new();
    for path in files {
        if out.len() >= MAX_REVIEW_ARTIFACTS_PER_CELL {
            break;
        }
        let Some((mime, kind)) = artifact_mime_and_kind(&path) else {
            continue;
        };
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if meta.len() == 0 || meta.len() > max_bytes {
            continue;
        }
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        let mut preview_points_3d = Vec::new();
        match kind {
            ReviewArtifactKind::Svg => {
                let Ok(text) = std::str::from_utf8(&bytes) else {
                    continue;
                };
                if validate_svg_security_and_xml(text).is_err() {
                    continue;
                }
            }
            ReviewArtifactKind::Audio if mime == "audio/wav" => {
                if validate_wav_signal_bytes(&bytes).is_err() {
                    continue;
                }
            }
            ReviewArtifactKind::Image => {
                if validate_png_or_webp_bytes(&bytes).is_err() {
                    continue;
                }
            }
            ReviewArtifactKind::Model3d => {
                let Ok(pts) = validate_glb_or_ply_bytes(&bytes) else {
                    continue;
                };
                preview_points_3d = pts;
            }
            _ => {}
        }
        let safe_name = sanitize_path_segment(fname);
        let rel_path = format!("artifacts/{bucket_dir}/{safe_name}");
        if !validate_artifact_rel_path(&rel_path) {
            continue;
        }
        if fs::create_dir_all(&dst_dir).is_err() {
            continue;
        }
        if fs::write(dst_dir.join(&safe_name), &bytes).is_err() {
            continue;
        }
        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        let sha256 = hex::encode(hasher.finalize());
        out.push(ReviewArtifactRef {
            kind,
            rel_path,
            mime_type: mime.to_string(),
            sha256,
            byte_len: bytes.len() as u64,
            caption: Some(safe_name),
            boxes: Vec::new(),
            preview_points_3d,
            ..ReviewArtifactRef::default()
        });
    }
    out
}

fn empty_index(latest: &str) -> BatchIndex {
    BatchIndex {
        schema_version: "1.0.0".to_string(),
        latest_batch_id: latest.to_string(),
        batches: Vec::new(),
    }
}

#[cfg(target_os = "macos")]
fn read_sysctl(key: &str) -> Option<String> {
    let out = Command::new("sysctl").args(["-n", key]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let val = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!val.is_empty()).then_some(val)
}

#[cfg(target_os = "macos")]
fn hardware_summary() -> HardwareTargetSummary {
    let soc =
        read_sysctl("machdep.cpu.brand_string").unwrap_or_else(|| "Apple Silicon".to_string());
    let mem_bytes = read_sysctl("hw.memsize")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    let total_ram_gib = u32::try_from(mem_bytes / (1024 * 1024 * 1024)).unwrap_or(0);
    let memlock_ceiling_gib = total_ram_gib.saturating_sub(4).max(total_ram_gib / 2);
    let os_rel = read_sysctl("kern.osrelease").unwrap_or_else(|| "unknown".to_string());
    let n_levels = read_sysctl("hw.nperflevels")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let mut parts = Vec::new();
    for idx in 0..n_levels {
        let name = read_sysctl(&format!("hw.perflevel{idx}.name"));
        let cpus = read_sysctl(&format!("hw.perflevel{idx}.physicalcpu"));
        if let (Some(n), Some(c)) = (name, cpus) {
            parts.push(format!("{c}x {n}"));
        }
    }
    let has_sme2 = read_sysctl("hw.optional.arm.FEAT_SME2").as_deref() == Some("1");
    let isa_suffix = if has_sme2 {
        " (ARMv9.2-A + SME2)"
    } else {
        " (ARMv9.2-A)"
    };
    let cluster_topology = if parts.is_empty() {
        format!("Apple Silicon{isa_suffix}")
    } else {
        format!("{}{isa_suffix}", parts.join(" + "))
    };
    HardwareTargetSummary {
        arch: std::env::consts::ARCH.to_string(),
        soc,
        total_ram_gib,
        memlock_ceiling_gib,
        kernel_release: format!("darwin-{os_rel}"),
        cluster_topology,
    }
}

#[cfg(not(target_os = "macos"))]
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

/// Compute a bounded per-cell execution timeout (seconds) scaled by wave, model weight size,
/// workload modality, and hardware profile (`a100-ime` / `both-phase-split`).
///
/// Prevents Wave 6–8 `12B–40B` dense/MoE models and `a100-ime` decode cells from hitting a flat
/// `1200s` cutoff while keeping smaller models tightly bounded.
#[must_use]
pub fn compute_exec_timeout_secs(model: &ModelEntry, profile: &RuntimeProfileSpec) -> u64 {
    const MAX_CELL_TIMEOUT_SECS: u64 = 7200;

    let mut base: u64 = if model.wave >= 7 || model.size_gib >= 12.0 {
        3600
    } else if model.wave == 6 || model.size_gib >= 6.0 {
        2400
    } else {
        1200
    };

    base = match model.modality {
        ModelModality::TextToGraphicRaster => base.max(2400),
        ModelModality::TextToVideo => base.max(5400),
        _ => base,
    };

    let prof_lower = profile.id.to_ascii_lowercase();
    let scaled =
        if prof_lower.contains("a100") || (profile.ime_matrix && !prof_lower.contains("split")) {
            // Scale up by 1.5x for in-order A100-IME decode cells.
            base.saturating_mul(3) / 2
        } else if prof_lower.contains("split") && (model.wave >= 7 || model.size_gib >= 12.0) {
            // Scale up by 1.25x for large hybrid HMP split-phase cells.
            base.saturating_mul(5) / 4
        } else {
            base
        };

    scaled.min(MAX_CELL_TIMEOUT_SECS)
}

/// Compute a bounded per-cell accuracy-eval timeout (seconds) scaled by wave, weight size,
/// and `a100-ime` profile.
#[must_use]
pub fn compute_eval_timeout_secs(model: &ModelEntry, profile: &RuntimeProfileSpec) -> u64 {
    const MAX_EVAL_TIMEOUT_SECS: u64 = 2400;

    let base: u64 = if model.wave >= 7 || model.size_gib >= 12.0 {
        1200
    } else if model.wave == 6 || model.size_gib >= 6.0 {
        900
    } else {
        600
    };
    let prof_lower = profile.id.to_ascii_lowercase();
    let scaled = if prof_lower.contains("a100") {
        base.saturating_mul(3) / 2
    } else {
        base
    };
    scaled.min(MAX_EVAL_TIMEOUT_SECS)
}

fn load_all_modality_eval_suites(config_dir: &Path) -> Result<Vec<ModalityEvalItem>> {
    type SuiteParser = fn(&str) -> Result<Vec<ModalityEvalItem>, mu_bench_schema::SchemaError>;
    let mut combined = Vec::new();
    for (filename, parser, label) in [
        (
            "modality_eval_suite.jsonl",
            parse_modality_eval_suite_jsonl as SuiteParser,
            "modality",
        ),
        (
            "qoe_eval_suite.jsonl",
            parse_qoe_eval_suite_jsonl as SuiteParser,
            "QoE",
        ),
        (
            "cad_dfm_eval_suite.jsonl",
            parse_cad_dfm_eval_suite_jsonl as SuiteParser,
            "CAD/DFM",
        ),
        (
            "specialized_eval_suite.jsonl",
            parse_specialized_eval_suite_jsonl as SuiteParser,
            "specialized",
        ),
    ] {
        let path = config_dir.join(filename);
        if path.is_file() {
            let raw = fs::read_to_string(&path)
                .with_context(|| format!("failed reading {}", path.display()))?;
            let items = parser(&raw)
                .with_context(|| format!("invalid {label} eval suite {}", path.display()))?;
            combined.extend(items);
        }
    }
    Ok(combined)
}

fn attach_eval_and_timeout_envs(
    cmd: &mut Command,
    eval_dataset: Option<&Path>,
    profile: Option<&RuntimeProfileSpec>,
    model: Option<&ModelEntry>,
) {
    if let Some(ds) = eval_dataset {
        if ds.is_file() {
            cmd.env("MU_BENCH_EVAL_DATASET", ds);
        }
        if let Some(parent) = ds.parent() {
            for (file, env_key) in [
                (
                    "modality_eval_suite.jsonl",
                    "MU_BENCH_MODALITY_EVAL_DATASET",
                ),
                ("qoe_eval_suite.jsonl", "MU_BENCH_QOE_EVAL_DATASET"),
                ("cad_dfm_eval_suite.jsonl", "MU_BENCH_CAD_DFM_EVAL_DATASET"),
                (
                    "specialized_eval_suite.jsonl",
                    "MU_BENCH_SPECIALIZED_EVAL_DATASET",
                ),
            ] {
                let extra = parent.join(file);
                if extra.is_file() {
                    cmd.env(env_key, extra);
                }
            }
        }
    }
    if let (Some(p), Some(m)) = (profile, model) {
        if std::env::var_os("MU_BENCH_EXEC_TIMEOUT_SECS").is_none() {
            cmd.env(
                "MU_BENCH_EXEC_TIMEOUT_SECS",
                compute_exec_timeout_secs(m, p).to_string(),
            );
        }
        if std::env::var_os("MU_BENCH_EVAL_TIMEOUT_SECS").is_none() {
            cmd.env(
                "MU_BENCH_EVAL_TIMEOUT_SECS",
                compute_eval_timeout_secs(m, p).to_string(),
            );
        }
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
    attach_eval_and_timeout_envs(&mut cmd, eval_dataset, profile, model);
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
            .env("MU_BENCH_MODEL_ARCH", &m.architecture)
            .env("MU_BENCH_MODEL_QUANT", &m.quantization)
            .env("MU_BENCH_MODEL_FORMAT", &m.format)
            .env("MU_BENCH_MODALITY", m.modality.as_str())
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
        if let Some(wl) = &m.workload {
            cmd.env("MU_BENCH_WORKLOAD_JSON", serde_json::to_string(wl)?);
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
    let Ok(raw) = fs::read_to_string(path) else {
        return T::default();
    };
    if raw.trim().is_empty() {
        return T::default();
    }
    match serde_json::from_str(&raw) {
        Ok(val) => val,
        Err(err) => {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("json");
            eprintln!("warning: failed to parse {name}: {err}");
            T::default()
        }
    }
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

fn recover_uncheckpointed_cells_into_report(
    prev_report: Option<BatchReport>,
    opts: &RunOptions,
    catalog: &ModelCatalog,
    sanitizer: &SanitizerConfig,
) -> Option<BatchReport> {
    let progress_path = opts
        .work_dir
        .join("batches")
        .join(&opts.batch_id)
        .join("progress.json");
    let Ok(progress_raw) = fs::read_to_string(&progress_path) else {
        return prev_report;
    };
    let Ok(progress) = serde_json::from_str::<BatchProgressReport>(&progress_raw) else {
        return prev_report;
    };

    let catalog_map: HashMap<&str, &ModelEntry> =
        catalog.models.iter().map(|m| (m.id.as_str(), m)).collect();
    let mut existing_keys: BTreeSet<(String, String, String)> = prev_report
        .as_ref()
        .map(|rep| {
            rep.results
                .iter()
                .map(|r| {
                    (
                        r.model_id.clone(),
                        r.runtime_id.clone(),
                        r.profile_id.clone(),
                    )
                })
                .collect()
        })
        .unwrap_or_default();

    let mut recovered = Vec::new();
    for row in &progress.rows {
        let Some(model) = catalog_map.get(row.model_id.as_str()) else {
            continue;
        };
        for cell in &row.cells {
            if cell.status != CellProgressStatus::Finished {
                continue;
            }
            let key = (
                row.model_id.clone(),
                cell.runtime_id.clone(),
                cell.profile_id.clone(),
            );
            if existing_keys.contains(&key) {
                continue;
            }
            let metrics_path = opts
                .work_dir
                .join("runtime-runs")
                .join(&cell.runtime_id)
                .join(&cell.profile_id)
                .join(&row.model_id)
                .join("stage_metrics.json");
            let Ok(raw_metrics) = fs::read_to_string(&metrics_path) else {
                continue;
            };
            let Ok(measured) = serde_json::from_str::<MeasuredOutput>(&raw_metrics) else {
                continue;
            };
            existing_keys.insert(key);
            recovered.push(RuntimeModelResult {
                model_id: model.id.clone(),
                display_name: model.display_name.clone(),
                wave: model.wave,
                modality: Some(model.modality),
                family: model.family.clone(),
                architecture: model.architecture.clone(),
                quantization: model.quantization.clone(),
                size_gib: model.size_gib,
                runtime_id: cell.runtime_id.clone(),
                profile_id: cell.profile_id.clone(),
                status: measured.status,
                diagnostic: measured.diagnostic.map(|d| sanitize_text(&d, sanitizer)),
                stages: measured.stages,
                verification: measured.verification,
                run_timing: WorkflowTiming::default(),
            });
        }
    }

    if recovered.is_empty() {
        return prev_report;
    }
    let mut base = prev_report.unwrap_or_else(|| BatchReport {
        schema_version: "1.0.0".to_string(),
        batch_id: opts.batch_id.clone(),
        generated_at_utc: Utc::now().to_rfc3339(),
        hardware_target: hardware_summary(),
        runtimes: Vec::new(),
        models: Vec::new(),
        eval_suite: Vec::new(),
        modality_eval_suite: Vec::new(),
        results: Vec::new(),
    });
    base.results.extend(recovered);
    Some(base)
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
        BatchReport, HardwareTargetSummary, ModelEntry, ResultStatus, ReviewArtifactKind,
        RuntimeBuildRecord, RuntimeEntry, RuntimeModelResult, RuntimeProfileSpec, SourceProvenance,
        TechnicalConfig, VerificationMetrics, WorkflowTiming,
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
            modality: None,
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
            eval_suite: Vec::new(),
            modality_eval_suite: Vec::new(),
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
            profile_filter: None,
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
            eval_suite: Vec::new(),
            modality_eval_suite: Vec::new(),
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
            profile_filter: None,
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

    #[test]
    fn phase1_prepares_all_runtimes_and_evaluates_in_model_order_with_incremental_snapshots() {
        let root =
            std::env::temp_dir().join(format!("mu_bench_wave_order_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let cfg_dir = root.join("config");
        let work_dir = root.join("work");
        write_test_configs(&cfg_dir, &root);

        let log_path = work_dir.join("exec_order.log");
        fs::create_dir_all(&work_dir).unwrap();
        let snapshot_check_path = work_dir.join("mid_run_snapshot_models.txt");
        let batch_results = work_dir
            .join("batches")
            .join("2026-12")
            .join("results.json");

        for rt in ["rt-a", "rt-b"] {
            let wf_sh = root.join("runtimes").join(rt).join("workflow.sh");
            let script = format!(
                r#"#!/usr/bin/env bash
set -euo pipefail
mkdir -p "${{MU_BENCH_OUT_DIR}}"
echo "${{MU_BENCH_RUNTIME_ID}}:${{1:-}}:${{MU_BENCH_MODEL_ID:-}}" >> "{}"
case "${{1:-}}" in
  fetch)
    echo '{{"short_sha":"abc12345"}}' > "${{MU_BENCH_OUT_DIR}}/provenance.json"
    ;;
  configure)
    echo '{{}}' > "${{MU_BENCH_OUT_DIR}}/technical_config.json"
    ;;
  execute)
    if [[ "${{MU_BENCH_RUNTIME_ID}}" == "rt-a" && "${{MU_BENCH_MODEL_ID:-}}" == "m2" && -f "{}" ]]; then
      python3 -c "import json,pathlib; d=json.loads(pathlib.Path('{}').read_text()); pathlib.Path('{}').write_text(str(len(d['models']))+':'+str(len(d['results'])))"
    fi
    ;;
  measure)
    echo '{{"status":"skipped","diagnostic":"ok"}}' > "${{MU_BENCH_OUT_DIR}}/stage_metrics.json"
    ;;
esac
"#,
                log_path.display(),
                batch_results.display(),
                batch_results.display(),
                snapshot_check_path.display()
            );
            fs::write(&wf_sh, script).unwrap();
        }

        let opts = RunOptions {
            config_dir: cfg_dir,
            work_dir: work_dir.clone(),
            batch_id: "2026-12".to_string(),
            runtime_filter: None,
            profile_filter: None,
            model_filter: None,
            wave_filter: None,
            repeats: 1,
            resume: false,
            refresh_missing_accuracy: false,
            skip_build: false,
            merge: false,
            publish_s3: false,
        };
        let report = run_campaign(&opts).unwrap();
        assert_eq!(report.models.len(), 2);
        assert_eq!(report.runtimes.len(), 2);
        assert_eq!(report.results.len(), 4);

        // Verify Phase 1 (fetch/build/install/configure) completed for both runtimes before any execute,
        // and Phase 2 ran m1 across both runtimes before m2 across both runtimes.
        let lines: Vec<String> = fs::read_to_string(&log_path)
            .unwrap()
            .lines()
            .map(ToString::to_string)
            .collect();
        let first_exec_idx = lines.iter().position(|l| l.contains(":execute:")).unwrap();
        assert!(
            lines[..first_exec_idx]
                .iter()
                .any(|l| l == "rt-b:configure:"),
            "expected rt-b configure before any execute, got {lines:?}"
        );
        let exec_models: Vec<&str> = lines[first_exec_idx..]
            .iter()
            .filter_map(|l| l.split(':').nth(2).filter(|_| l.contains(":execute:")))
            .collect();
        assert_eq!(exec_models, vec!["m1", "m1", "m2", "m2"]);

        // Verify incremental results.json published after m1 already contained all 2 catalog models + 2 results.
        assert_eq!(fs::read_to_string(&snapshot_check_path).unwrap(), "2:2");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn per_cell_snapshot_streams_before_next_runtime_on_same_model() {
        let root =
            std::env::temp_dir().join(format!("mu_bench_per_cell_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let cfg_dir = root.join("config");
        let work_dir = root.join("work");
        write_test_configs(&cfg_dir, &root);

        fs::create_dir_all(&work_dir).unwrap();
        let mid_model_check_path = work_dir.join("mid_model_results_count.txt");
        let batch_results = work_dir
            .join("batches")
            .join("2026-12")
            .join("results.json");

        for rt in ["rt-a", "rt-b"] {
            let wf_sh = root.join("runtimes").join(rt).join("workflow.sh");
            let script = format!(
                r#"#!/usr/bin/env bash
set -euo pipefail
mkdir -p "${{MU_BENCH_OUT_DIR}}"
case "${{1:-}}" in
  fetch)
    echo '{{"short_sha":"abc12345"}}' > "${{MU_BENCH_OUT_DIR}}/provenance.json"
    ;;
  configure)
    echo '{{}}' > "${{MU_BENCH_OUT_DIR}}/technical_config.json"
    ;;
  execute)
    if [[ "${{MU_BENCH_RUNTIME_ID}}" == "rt-b" && "${{MU_BENCH_MODEL_ID:-}}" == "m1" && -f "{}" ]]; then
      python3 -c "import json,pathlib; d=json.loads(pathlib.Path('{}').read_text()); pathlib.Path('{}').write_text(str(len(d['results'])) + ':' + ','.join(r['runtime_id'] for r in d['results']))"
    fi
    ;;
  measure)
    echo '{{"status":"skipped","diagnostic":"ok"}}' > "${{MU_BENCH_OUT_DIR}}/stage_metrics.json"
    ;;
esac
"#,
                batch_results.display(),
                batch_results.display(),
                mid_model_check_path.display()
            );
            fs::write(&wf_sh, script).unwrap();
        }

        let opts = RunOptions {
            config_dir: cfg_dir,
            work_dir: work_dir.clone(),
            batch_id: "2026-12".to_string(),
            runtime_filter: None,
            profile_filter: None,
            model_filter: Some(vec!["m1".to_string()]),
            wave_filter: None,
            repeats: 1,
            resume: false,
            refresh_missing_accuracy: false,
            skip_build: false,
            merge: false,
            publish_s3: false,
        };
        let report = run_campaign(&opts).unwrap();
        assert_eq!(report.results.len(), 2);
        assert_eq!(fs::read_to_string(&mid_model_check_path).unwrap(), "1:rt-a");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn resume_recovers_uncheckpointed_finished_cells_from_stage_metrics() {
        use mu_bench_schema::{BatchProgressReport, CellProgressStatus, ProgressInit};

        let root =
            std::env::temp_dir().join(format!("mu_bench_recover_cell_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let cfg_dir = root.join("config");
        let work_dir = root.join("work");
        write_test_configs(&cfg_dir, &root);

        let (reg, cat) = validate_config(&cfg_dir).unwrap();
        let batch_dir = work_dir.join("batches").join("2026-12");
        fs::create_dir_all(&batch_dir).unwrap();

        let existing = BatchReport {
            schema_version: "1.0.0".to_string(),
            batch_id: "2026-12".to_string(),
            generated_at_utc: "2026-12-01T00:00:00Z".to_string(),
            runtimes: vec![sample_runtime_record("rt-a", "p1")],
            models: cat.models.clone(),
            ..BatchReport::default()
        };
        fs::write(
            batch_dir.join("results.json"),
            serde_json::to_string_pretty(&existing).unwrap(),
        )
        .unwrap();

        let selected_rts: Vec<_> = reg.enabled_runtimes().into_iter().cloned().collect();
        let mut progress = BatchProgressReport::from_catalog_and_report(ProgressInit {
            batch_id: "2026-12",
            state: mu_bench_schema::BatchLifecycleState::Running,
            now_utc: "2026-12-01T00:00:00Z",
            selected_runtimes: &selected_rts,
            selected_models: &cat.models,
            prev_report: Some(&existing),
            catalog: &cat,
            registry: &reg,
            preserve_selected_existing: true,
        });
        progress.set_cell_status(
            "m1",
            "rt-a",
            "p1",
            CellProgressStatus::Finished,
            Some(ResultStatus::Supported),
            "2026-12-01T00:01:00Z",
        );
        fs::write(
            batch_dir.join("progress.json"),
            serde_json::to_string_pretty(&progress).unwrap(),
        )
        .unwrap();

        let metrics_dir = work_dir.join("runtime-runs/rt-a/p1/m1");
        fs::create_dir_all(&metrics_dir).unwrap();
        fs::write(
            metrics_dir.join("stage_metrics.json"),
            r#"{"status":"supported","diagnostic":"recovered-on-disk"}"#,
        )
        .unwrap();

        let log_path = work_dir.join("exec_calls.log");
        let wf_sh = root.join("runtimes/rt-a/workflow.sh");
        let script = format!(
            r#"#!/usr/bin/env bash
set -euo pipefail
mkdir -p "${{MU_BENCH_OUT_DIR}}"
echo "${{1:-}}:${{MU_BENCH_MODEL_ID:-}}" >> "{}"
case "${{1:-}}" in
  fetch) echo '{{"short_sha":"abc12345"}}' > "${{MU_BENCH_OUT_DIR}}/provenance.json" ;;
  configure) echo '{{}}' > "${{MU_BENCH_OUT_DIR}}/technical_config.json" ;;
  measure) echo '{{"status":"skipped","diagnostic":"should-not-rerun"}}' > "${{MU_BENCH_OUT_DIR}}/stage_metrics.json" ;;
esac
"#,
            log_path.display()
        );
        fs::write(&wf_sh, script).unwrap();

        let opts = RunOptions {
            config_dir: cfg_dir,
            work_dir: work_dir.clone(),
            batch_id: "2026-12".to_string(),
            runtime_filter: Some(vec!["rt-a".to_string()]),
            profile_filter: None,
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
        let m1_a = resumed
            .results
            .iter()
            .find(|r| r.model_id == "m1" && r.runtime_id == "rt-a")
            .unwrap();
        assert_eq!(m1_a.status, ResultStatus::Supported);
        assert_eq!(m1_a.diagnostic.as_deref(), Some("recovered-on-disk"));
        let log = fs::read_to_string(&log_path).unwrap_or_default();
        assert!(
            !log.contains("execute:m1"),
            "expected recovered cell not to re-execute, log={log}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn skip_build_preserves_prior_build_failed_provenance_without_fetching() {
        let root = std::env::temp_dir().join(format!(
            "mu_bench_skip_build_failed_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let cfg_dir = root.join("config");
        let work_dir = root.join("work");
        write_test_configs(&cfg_dir, &root);

        let (_, cat) = validate_config(&cfg_dir).unwrap();
        let batch_dir = work_dir.join("batches").join("2026-12");
        fs::create_dir_all(&batch_dir).unwrap();

        let mut failed_rt = sample_runtime_record("rt-b", "p1");
        failed_rt.status = ResultStatus::BuildFailed;
        failed_rt.provenance.short_sha = "acb18b1d".to_string();
        failed_rt.build_log_excerpt = Some("prior compile error".to_string());

        let existing = BatchReport {
            schema_version: "1.0.0".to_string(),
            batch_id: "2026-12".to_string(),
            generated_at_utc: "2026-12-01T00:00:00Z".to_string(),
            hardware_target: HardwareTargetSummary::default(),
            runtimes: vec![sample_runtime_record("rt-a", "p1"), failed_rt],
            models: cat.models,
            eval_suite: Vec::new(),
            modality_eval_suite: Vec::new(),
            results: vec![sample_result(
                "m1",
                "rt-b",
                "p1",
                ResultStatus::BuildFailed,
                Some("prior compile error"),
            )],
        };
        fs::write(
            batch_dir.join("results.json"),
            serde_json::to_string_pretty(&existing).unwrap(),
        )
        .unwrap();

        let log_path = work_dir.join("rt_b_calls.log");
        let wf_sh = root.join("runtimes/rt-b/workflow.sh");
        let script = format!(
            r#"#!/usr/bin/env bash
set -euo pipefail
mkdir -p "${{MU_BENCH_OUT_DIR}}"
echo "${{1:-}}" >> "{}"
case "${{1:-}}" in
  fetch) echo '{{"short_sha":"mutated99"}}' > "${{MU_BENCH_OUT_DIR}}/provenance.json" ;;
esac
"#,
            log_path.display()
        );
        fs::write(&wf_sh, script).unwrap();

        let opts = RunOptions {
            config_dir: cfg_dir,
            work_dir: work_dir.clone(),
            batch_id: "2026-12".to_string(),
            runtime_filter: Some(vec!["rt-b".to_string()]),
            profile_filter: None,
            model_filter: Some(vec!["m2".to_string()]),
            wave_filter: None,
            repeats: 1,
            resume: false,
            refresh_missing_accuracy: false,
            skip_build: true,
            merge: true,
            publish_s3: false,
        };
        let merged = run_campaign(&opts).unwrap();
        let rt_b = merged
            .runtimes
            .iter()
            .find(|r| r.runtime_id == "rt-b")
            .unwrap();
        assert_eq!(rt_b.status, ResultStatus::BuildFailed);
        assert_eq!(rt_b.provenance.short_sha, "acb18b1d");
        let m2_b = merged
            .results
            .iter()
            .find(|r| r.runtime_id == "rt-b" && r.model_id == "m2")
            .unwrap();
        assert_eq!(m2_b.status, ResultStatus::BuildFailed);
        assert_eq!(m2_b.diagnostic.as_deref(), Some("prior compile error"));
        assert!(
            !log_path.exists(),
            "expected --skip-build not to invoke workflow.sh fetch for prior BuildFailed runtime"
        );

        let _ = fs::remove_dir_all(&root);
    }

    fn write_eval_mock_workflows(root: &std::path::Path) {
        for rt in ["rt-a", "rt-b"] {
            let wf_sh = root.join("runtimes").join(rt).join("workflow.sh");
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
    cat > "${MU_BENCH_OUT_DIR}/stage_metrics.json" <<'JSON'
{
  "status": "supported",
  "diagnostic": null,
  "verification": {
    "repeats": 3,
    "deterministic": true,
    "capability_score_pct": 80.0,
    "mmlu_pro_pct": 100.0,
    "gsm8k_pct": 100.0,
    "humaneval_pct": 100.0,
    "ifeval_pct": 0.0,
    "truthfulqa_pct": 100.0,
    "eval_items_passed": 4,
    "eval_items_total": 5,
    "items": [
      {"id": "mmlu_1", "output": "(D)", "passed": true},
      {"id": "gsm_1", "output": "4", "passed": true},
      {"id": "he_1", "output": "a + b", "passed": true},
      {"id": "if_1", "output": "Vector.", "passed": false},
      {"id": "tqa_1", "output": "No", "passed": true}
    ]
  }
}
JSON
    ;;
esac
"#;
            fs::write(&wf_sh, script).unwrap();
        }
    }

    #[test]
    fn supported_quantizations_gates_non_ternary_models_and_rescore_batch_updates_verdicts() {
        let root = std::env::temp_dir().join(format!(
            "mu_bench_gate_and_rescore_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let cfg_dir = root.join("config");
        let work_dir = root.join("work");
        write_test_configs(&cfg_dir, &root);

        // Configure rt-a to allow only i2_s / TQ2_0, and give m1=Q4_K_M, m2=i2_s.
        let rt_toml = fs::read_to_string(cfg_dir.join("runtimes.toml")).unwrap();
        let gated_toml = rt_toml.replacen(
            "category = \"test\"",
            "category = \"test\"\nsupported_quantizations = [\"i2_s\", \"TQ2_0\"]",
            1,
        );
        fs::write(cfg_dir.join("runtimes.toml"), gated_toml).unwrap();

        let models_toml = fs::read_to_string(cfg_dir.join("models.toml")).unwrap();
        let mut split = models_toml.splitn(2, "[[models]]\nid = \"m2\"");
        let p1 = split.next().unwrap();
        let p2 = split.next().unwrap().replacen(
            "quantization = \"Q4_K_M\"",
            "quantization = \"i2_s\"",
            1,
        );
        fs::write(
            cfg_dir.join("models.toml"),
            format!("{p1}[[models]]\nid = \"m2\"{p2}"),
        )
        .unwrap();

        write_eval_mock_workflows(&root);

        let opts = RunOptions {
            config_dir: cfg_dir.clone(),
            work_dir: work_dir.clone(),
            batch_id: "2026-12".to_string(),
            runtime_filter: Some(vec!["rt-a".to_string()]),
            profile_filter: None,
            model_filter: None,
            wave_filter: None,
            repeats: 1,
            resume: false,
            refresh_missing_accuracy: false,
            skip_build: false,
            merge: false,
            publish_s3: false,
        };
        let report = run_campaign(&opts).unwrap();
        assert_eq!(report.eval_suite.len(), 5);

        let m1_a = report
            .results
            .iter()
            .find(|r| r.model_id == "m1" && r.runtime_id == "rt-a")
            .unwrap();
        assert_eq!(m1_a.status, ResultStatus::UnsupportedQuant);

        let m2_a = report
            .results
            .iter()
            .find(|r| r.model_id == "m2" && r.runtime_id == "rt-a")
            .unwrap();
        assert_eq!(m2_a.status, ResultStatus::Supported);
        assert_eq!(m2_a.verification.as_ref().unwrap().items.len(), 5);
        assert_eq!(
            m2_a.verification.as_ref().unwrap().eval_items_passed,
            Some(4)
        );

        // Update expectation for if_1 and run offline rescore_existing_batch without re-running models.
        let updated_suite = fs::read_to_string(cfg_dir.join("eval_suite.jsonl"))
            .unwrap()
            .replace("no_punctuation_nonempty", "single_line_min_len_4");
        fs::write(cfg_dir.join("eval_suite.jsonl"), updated_suite).unwrap();

        let rescored =
            super::rescore_existing_batch("2026-12", &cfg_dir, &work_dir, true, false, false)
                .unwrap();
        let rescored_m2 = rescored
            .results
            .iter()
            .find(|r| r.model_id == "m2" && r.runtime_id == "rt-a")
            .unwrap();
        let verif = rescored_m2.verification.as_ref().unwrap();
        assert_eq!(verif.eval_items_passed, Some(5));
        assert_eq!(verif.ifeval_pct, Some(100.0));
        assert!(verif.items.iter().find(|i| i.id == "if_1").unwrap().passed);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn multimodal_artifact_harvest_and_xss_svg_rejection_work() {
        let root =
            std::env::temp_dir().join(format!("mu_bench_m12_artifact_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let model_out = root.join("model_out");
        let art_src = model_out.join("artifacts");
        let batch_dir = root.join("batches").join("2026-12");
        fs::create_dir_all(&art_src).unwrap();
        fs::create_dir_all(&batch_dir).unwrap();

        fs::write(
            art_src.join("01_safe.svg"),
            "<svg viewBox=\"0 0 10 10\"><rect width=\"10\" height=\"10\"/></svg>",
        )
        .unwrap();
        fs::write(
            art_src.join("02_evil.svg"),
            "<svg viewBox=\"0 0 10 10\"><path d=\"M0 0\"/><script>alert(1)</script></svg>",
        )
        .unwrap();
        fs::write(
            art_src.join("03_cube.ply"),
            "ply\nformat ascii 1.0\nelement vertex 2\nend_header\n0 0 0\n4 0 0\n",
        )
        .unwrap();
        fs::write(art_src.join("04_big.png"), vec![0_u8; 9 * 1024 * 1024]).unwrap();

        let harvested = super::harvest_review_artifacts(
            &model_out,
            &batch_dir,
            "jero-engine",
            "x100-rvv",
            "m1",
        );
        assert_eq!(harvested.len(), 2);
        assert_eq!(harvested[0].kind, ReviewArtifactKind::Svg);
        assert!(harvested[0].rel_path.ends_with("01_safe.svg"));
        assert_eq!(harvested[1].kind, ReviewArtifactKind::Model3d);
        assert_eq!(harvested[1].preview_points_3d.len(), 2);
        assert!(
            !batch_dir
                .join("artifacts/jero-engine__x100-rvv__m1/02_evil.svg")
                .exists()
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn multimodal_static_refusal_gates_unsupported_modality() {
        let root =
            std::env::temp_dir().join(format!("mu_bench_m12_gating_test_{}", std::process::id()));
        let rt = RuntimeEntry {
            id: "whisper-cpp".to_string(),
            display_name: "whisper.cpp".to_string(),
            enabled: true,
            source_kind: mu_bench_schema::SourceKind::Git,
            repo_url: "https://github.com/ggml-org/whisper.cpp.git".to_string(),
            branch: "master".to_string(),
            workflow_dir: "runtimes/whisper-cpp".to_string(),
            license: "MIT".to_string(),
            category: "cpp-rvv-audio".to_string(),
            compiler_toolchain: "gcc".to_string(),
            compile_flags: Vec::new(),
            profiles: Vec::new(),
            companion_repos: Vec::new(),
            supported_quantizations: Vec::new(),
            supported_modalities: vec![mu_bench_schema::ModelModality::AudioUnderstanding],
        };
        let prof = RuntimeProfileSpec {
            id: "x100-rvv".to_string(),
            display_name: "X100".to_string(),
            cpu_cluster: "X100".to_string(),
            cpu_affinity_mask: "0x00FF".to_string(),
            threads: 8,
            vlen_bits: 256,
            ime_matrix: false,
            runtime_flags: Vec::new(),
            target_archs: Vec::new(),
        };
        let prep = super::PreparedProfile {
            rt: &rt,
            profile: &prof,
            src_dir: root.clone(),
            build_dir: root.clone(),
            stage_dir: root.clone(),
            prof_out: root.clone(),
            wf_sh: root.join("workflow.sh"),
            fetch_ms: 0,
            build_ms: 0,
            install_ms: 0,
            cfg_ms: 0,
            build_err: None,
            cfg_err: None,
            provenance: SourceProvenance::default(),
            tech_cfg: TechnicalConfig::default(),
            runtime_only_sum_ms: 0,
        };
        let model = ModelEntry {
            id: "wan2.1".to_string(),
            display_name: "Wan2.1".to_string(),
            wave: 8,
            family: "Video".to_string(),
            architecture: "wan21-dit".to_string(),
            quantization: "Q4_K_M".to_string(),
            format: "GGUF".to_string(),
            size_gib: 2.4,
            active_params_b: 1.3,
            checkpoint_filename: "wan2.1.gguf".to_string(),
            upstream_hf_repo: String::new(),
            ollama_tag: None,
            source_license: "Apache-2.0".to_string(),
            modality: mu_bench_schema::ModelModality::TextToVideo,
            default_n_ctx: 2048,
            prompt_tokens: vec![64],
            gen_tokens: 1,
            structural_unsupported_reason: None,
            structural_unsupported_except_runtimes: Vec::new(),
            workload: None,
        };
        let refused = super::static_refusal_cell(&model, &prep).expect("modality refusal");
        assert_eq!(refused.status, ResultStatus::UnsupportedModality);
        assert_eq!(
            refused.modality,
            Some(mu_bench_schema::ModelModality::TextToVideo)
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn multimodal_rescore_batch_updates_metric_verdicts() {
        let root =
            std::env::temp_dir().join(format!("mu_bench_m12_rescore_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let cfg_dir = root.join("config");
        let work_dir = root.join("work");
        let batch_dir = work_dir.join("batches").join("2026-12");
        fs::create_dir_all(&cfg_dir).unwrap();
        fs::create_dir_all(&batch_dir).unwrap();
        write_test_eval_suite(&cfg_dir);
        fs::write(
            cfg_dir.join("modality_eval_suite.jsonl"),
            r#"{"id":"tts_1","modality":"text_to_speech","prompt":"hi","metric_name":"wer","pass_threshold":0.10,"lower_is_better":true,"source_license":"CC0-1.0","contamination_status":"verified_clean"}"#,
        )
        .unwrap();

        let mut res = sample_result(
            "kokoro-82m",
            "sherpa-onnx",
            "x100-rvv",
            ResultStatus::Supported,
            None,
        );
        res.modality = Some(mu_bench_schema::ModelModality::TextToSpeech);
        res.verification = Some(VerificationMetrics {
            repeats: 3,
            deterministic: true,
            items: vec![mu_bench_schema::EvalItemVerdict {
                id: "tts_1".to_string(),
                output: "hi".to_string(),
                passed: true,
                modality: Some(mu_bench_schema::ModelModality::TextToSpeech),
                metric_name: Some("wer".to_string()),
                metric_value: Some(0.14),
                threshold: Some(0.20),
                artifacts: Vec::new(),
            }],
            ..VerificationMetrics::default()
        });
        let report = BatchReport {
            schema_version: "1.0.0".to_string(),
            batch_id: "2026-12".to_string(),
            generated_at_utc: "2026-12-19T00:00:00Z".to_string(),
            hardware_target: HardwareTargetSummary::default(),
            runtimes: Vec::new(),
            models: Vec::new(),
            eval_suite: Vec::new(),
            modality_eval_suite: Vec::new(),
            results: vec![res],
        };
        fs::write(
            batch_dir.join("results.json"),
            serde_json::to_string_pretty(&report).unwrap(),
        )
        .unwrap();

        let rescored =
            super::rescore_existing_batch("2026-12", &cfg_dir, &work_dir, false, false, false)
                .unwrap();
        let v = rescored.results[0].verification.as_ref().unwrap();
        assert_eq!(v.eval_items_passed, Some(0));
        assert!(!v.items[0].passed);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn timeout_scaling_covers_wave_size_modality_and_a100_ime() {
        use mu_bench_schema::ModelModality;
        let mk_model = |id: &str, wave: u8, size_gib: f64, modality: ModelModality| ModelEntry {
            id: id.to_string(),
            display_name: id.to_string(),
            wave,
            family: "Test".to_string(),
            architecture: "qwen2".to_string(),
            quantization: "Q4_K_M".to_string(),
            format: "GGUF".to_string(),
            size_gib,
            active_params_b: size_gib,
            checkpoint_filename: format!("{id}.gguf"),
            upstream_hf_repo: String::new(),
            ollama_tag: None,
            source_license: "MIT".to_string(),
            modality,
            default_n_ctx: 2048,
            prompt_tokens: vec![128],
            gen_tokens: 64,
            structural_unsupported_reason: None,
            structural_unsupported_except_runtimes: Vec::new(),
            workload: None,
        };
        let mk_profile = |id: &str, ime_matrix: bool| RuntimeProfileSpec {
            id: id.to_string(),
            display_name: id.to_string(),
            cpu_cluster: if ime_matrix { "A100" } else { "X100" }.to_string(),
            cpu_affinity_mask: if ime_matrix { "0xFF00" } else { "0x00FF" }.to_string(),
            threads: 8,
            vlen_bits: if ime_matrix { 1024 } else { 256 },
            ime_matrix,
            runtime_flags: Vec::new(),
            target_archs: Vec::new(),
        };

        let x100 = mk_profile("x100-rvv", false);
        let a100 = mk_profile("a100-ime", true);
        let split = mk_profile("both-phase-split", true);

        let small = mk_model("qwen3:0.6b", 1, 0.5, ModelModality::CausalLm);
        assert_eq!(super::compute_exec_timeout_secs(&small, &x100), 1200);
        assert_eq!(super::compute_exec_timeout_secs(&small, &a100), 1800);
        assert_eq!(super::compute_eval_timeout_secs(&small, &x100), 600);
        assert_eq!(super::compute_eval_timeout_secs(&small, &a100), 900);

        let w6_14b = mk_model("qwen2.5-coder:14b", 6, 8.8, ModelModality::CausalLm);
        assert_eq!(super::compute_exec_timeout_secs(&w6_14b, &x100), 2400);
        assert_eq!(super::compute_exec_timeout_secs(&w6_14b, &a100), 3600);
        assert_eq!(super::compute_eval_timeout_secs(&w6_14b, &a100), 1350);

        let w8_32b = mk_model("qwen2.5-coder:32b", 8, 19.5, ModelModality::CausalLm);
        assert_eq!(super::compute_exec_timeout_secs(&w8_32b, &x100), 3600);
        assert_eq!(super::compute_exec_timeout_secs(&w8_32b, &split), 4500);
        assert_eq!(super::compute_exec_timeout_secs(&w8_32b, &a100), 5400);
        assert_eq!(super::compute_eval_timeout_secs(&w8_32b, &a100), 1800);

        let video = mk_model("wan-1.3b", 8, 2.6, ModelModality::TextToVideo);
        assert_eq!(super::compute_exec_timeout_secs(&video, &x100), 5400);
        assert_eq!(super::compute_exec_timeout_secs(&video, &a100), 7200);
    }

    #[test]
    fn rescore_existing_batch_handles_qoe_cad_dfm_and_specialized_suites() {
        use mu_bench_schema::ModelModality;
        use std::path::Path;
        let repo_cfg = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("config");
        let root =
            std::env::temp_dir().join(format!("mu_bench_rescore_extended_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let work_dir = root.join("work");
        let batch_dir = work_dir.join("batches/2026-12");
        fs::create_dir_all(&batch_dir).unwrap();

        let res = RuntimeModelResult {
            model_id: "cad-gen".to_string(),
            display_name: "CAD Gen".to_string(),
            wave: 8,
            modality: Some(ModelModality::Geometry3d),
            family: "CAD".to_string(),
            architecture: "openscad".to_string(),
            quantization: "Q4_K_M".to_string(),
            size_gib: 1.0,
            runtime_id: "rt".to_string(),
            profile_id: "x100-rvv".to_string(),
            status: ResultStatus::Supported,
            diagnostic: None,
            stages: None,
            verification: Some(VerificationMetrics {
                repeats: 1,
                deterministic: true,
                items: vec![mu_bench_schema::EvalItemVerdict {
                    id: "cad_rack_ear_wall_001".to_string(),
                    output: "min wall measured".to_string(),
                    passed: false,
                    modality: Some(ModelModality::Geometry3d),
                    metric_name: Some("min_wall_mm".to_string()),
                    metric_value: Some(2.0),
                    threshold: Some(3.0),
                    artifacts: Vec::new(),
                }],
                ..VerificationMetrics::default()
            }),
            run_timing: WorkflowTiming::default(),
        };
        let report = BatchReport {
            schema_version: "1.0.0".to_string(),
            batch_id: "2026-12".to_string(),
            generated_at_utc: "2026-12-20T00:00:00Z".to_string(),
            hardware_target: HardwareTargetSummary::default(),
            runtimes: Vec::new(),
            models: Vec::new(),
            eval_suite: Vec::new(),
            modality_eval_suite: Vec::new(),
            results: vec![res],
        };
        fs::write(
            batch_dir.join("results.json"),
            serde_json::to_string_pretty(&report).unwrap(),
        )
        .unwrap();

        let rescored =
            super::rescore_existing_batch("2026-12", &repo_cfg, &work_dir, false, false, false)
                .unwrap();
        let v = rescored.results[0].verification.as_ref().unwrap();
        assert_eq!(v.eval_items_passed, Some(1));
        assert!(v.items[0].passed);
        assert!(
            rescored
                .modality_eval_suite
                .iter()
                .any(|i| i.id == "qoe_ux_fim_p95_ms_001")
        );
        assert!(
            rescored
                .modality_eval_suite
                .iter()
                .any(|i| i.id == "sci_conformal_coverage_001")
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rescore_batch_prunes_unregistered_runtimes_and_cells() {
        let root = std::env::temp_dir().join(format!(
            "mu_bench_prune_unregistered_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let work_dir = root.join("work");
        let batch_dir = work_dir.join("batches").join("2026-12");
        fs::create_dir_all(&batch_dir).unwrap();

        let repo_cfg = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("config");

        let make_cell = |runtime_id: &str, profile_id: &str| RuntimeModelResult {
            model_id: "qwen3:0.6b".to_string(),
            display_name: "Qwen3 0.6B".to_string(),
            wave: 1,
            modality: Some(mu_bench_schema::ModelModality::CausalLm),
            family: "Qwen".to_string(),
            architecture: "qwen3".to_string(),
            quantization: "Q4_K_M".to_string(),
            size_gib: 0.5,
            runtime_id: runtime_id.to_string(),
            profile_id: profile_id.to_string(),
            status: ResultStatus::Supported,
            diagnostic: None,
            stages: None,
            verification: None,
            run_timing: WorkflowTiming::default(),
        };

        let report = BatchReport {
            schema_version: "1.0.0".to_string(),
            batch_id: "2026-12".to_string(),
            generated_at_utc: "2026-12-20T00:00:00Z".to_string(),
            hardware_target: HardwareTargetSummary::default(),
            runtimes: vec![
                sample_runtime_record("llama-cpp-upstream", "x100-rvv"),
                sample_runtime_record("ik-llama-cpp", "x100-rvv"),
                sample_runtime_record("bitnet-cpp", "x100-rvv"),
            ],
            models: Vec::new(),
            eval_suite: Vec::new(),
            modality_eval_suite: Vec::new(),
            results: vec![
                make_cell("llama-cpp-upstream", "x100-rvv"),
                make_cell("ik-llama-cpp", "x100-rvv"),
                make_cell("bitnet-cpp", "x100-rvv"),
            ],
        };
        fs::write(
            batch_dir.join("manifest.json"),
            serde_json::to_string_pretty(&report).unwrap(),
        )
        .unwrap();
        fs::write(
            batch_dir.join("results.json"),
            serde_json::to_string_pretty(&report).unwrap(),
        )
        .unwrap();

        let rescored =
            super::rescore_existing_batch("2026-12", &repo_cfg, &work_dir, false, true, false)
                .unwrap();
        assert_eq!(rescored.runtimes.len(), 1);
        assert_eq!(rescored.runtimes[0].runtime_id, "llama-cpp-upstream");
        assert_eq!(rescored.results.len(), 1);
        assert_eq!(rescored.results[0].runtime_id, "llama-cpp-upstream");

        let manifest_raw = fs::read_to_string(batch_dir.join("manifest.json")).unwrap();
        assert!(!manifest_raw.contains("ik-llama-cpp"));
        assert!(!manifest_raw.contains("bitnet-cpp"));
        let results_raw = fs::read_to_string(batch_dir.join("results.json")).unwrap();
        assert!(!results_raw.contains("ik-llama-cpp"));
        assert!(!results_raw.contains("bitnet-cpp"));
        let index: mu_bench_schema::BatchIndex = serde_json::from_str(
            &fs::read_to_string(work_dir.join("batches").join("index.json")).unwrap(),
        )
        .unwrap();
        let entry = index
            .batches
            .iter()
            .find(|b| b.batch_id == "2026-12")
            .expect("2026-12 in index.json");
        assert_eq!(entry.runtimes_count, 1);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn batch_index_orders_by_generated_at_utc_descending_then_batch_id() {
        let root = std::env::temp_dir().join(format!(
            "mu_bench_index_order_{}_{}",
            std::process::id(),
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)
        ));
        let batches_root = root.join("batches");
        fs::create_dir_all(&batches_root).unwrap();
        let sanitizer = mu_bench_schema::SanitizerConfig::default();

        let seeded = mu_bench_schema::BatchIndex {
            schema_version: "1.0.0".to_string(),
            latest_batch_id: "2026-12a".to_string(),
            batches: vec![mu_bench_schema::BatchSummary {
                batch_id: "2026-12a".to_string(),
                generated_at_utc: "2026-12-20T18:00:00Z".to_string(),
                total_models: 79,
                runtimes_count: 3,
                supported_pairs: 100,
                evaluated_pairs: 237,
                mean_accuracy_pct: None,
                manifest_path: "batches/2026-12a/manifest.json".to_string(),
                results_path: "batches/2026-12a/results.json".to_string(),
                csv_path: "batches/2026-12a/results.csv".to_string(),
            }],
        };
        fs::write(
            batches_root.join("index.json"),
            serde_json::to_string_pretty(&seeded).unwrap(),
        )
        .unwrap();

        let canonical_report = BatchReport {
            schema_version: "1.0.0".to_string(),
            batch_id: "2026-12".to_string(),
            generated_at_utc: "2026-12-21T09:30:00Z".to_string(),
            hardware_target: HardwareTargetSummary::default(),
            runtimes: Vec::new(),
            models: Vec::new(),
            eval_suite: Vec::new(),
            modality_eval_suite: Vec::new(),
            results: Vec::new(),
        };
        super::update_batch_index(&batches_root, &canonical_report, &sanitizer, None).unwrap();

        let index: mu_bench_schema::BatchIndex =
            serde_json::from_str(&fs::read_to_string(batches_root.join("index.json")).unwrap())
                .unwrap();
        assert_eq!(index.latest_batch_id, "2026-12");
        assert_eq!(index.batches[0].batch_id, "2026-12");
        assert_eq!(index.batches[1].batch_id, "2026-12a");

        // Verify RFC3339 offset handling, tiebreaker, and unparseable fallback.
        let mut mixed = vec![
            mu_bench_schema::BatchSummary {
                batch_id: "2026-12-bad".to_string(),
                generated_at_utc: "not-a-timestamp".to_string(),
                ..seeded.batches[0].clone()
            },
            mu_bench_schema::BatchSummary {
                batch_id: "2026-12-tie-a".to_string(),
                generated_at_utc: "2026-12-21T00:00:00Z".to_string(),
                ..seeded.batches[0].clone()
            },
            mu_bench_schema::BatchSummary {
                batch_id: "2026-12-offset".to_string(),
                // Equivalent to 2026-12-20T23:00:00Z (older than 2026-12-21T00:00:00Z)
                generated_at_utc: "2026-12-21T01:00:00+02:00".to_string(),
                ..seeded.batches[0].clone()
            },
            mu_bench_schema::BatchSummary {
                batch_id: "2026-12-tie-b".to_string(),
                generated_at_utc: "2026-12-21T00:00:00Z".to_string(),
                ..seeded.batches[0].clone()
            },
            mu_bench_schema::BatchSummary {
                batch_id: "2026-12-frac".to_string(),
                generated_at_utc: "2026-12-21T00:00:00.500Z".to_string(),
                ..seeded.batches[0].clone()
            },
        ];
        super::sort_batch_summaries_newest_first(&mut mixed);
        let ordered: Vec<&str> = mixed.iter().map(|b| b.batch_id.as_str()).collect();
        assert_eq!(
            ordered,
            vec![
                "2026-12-frac",
                "2026-12-tie-b",
                "2026-12-tie-a",
                "2026-12-offset",
                "2026-12-bad",
            ]
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rescore_existing_batch_updates_timestamp_and_promotes_latest_batch() {
        let root = std::env::temp_dir().join(format!(
            "mu_bench_rescore_promote_{}_{}",
            std::process::id(),
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)
        ));
        let repo_cfg = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("config");
        let work_dir = root.join("work");
        let batches_root = work_dir.join("batches");
        let batch_dir = batches_root.join("2026-12");
        fs::create_dir_all(&batch_dir).unwrap();

        let seeded = mu_bench_schema::BatchIndex {
            schema_version: "1.0.0".to_string(),
            latest_batch_id: "2026-12a".to_string(),
            batches: vec![
                mu_bench_schema::BatchSummary {
                    batch_id: "2026-12a".to_string(),
                    generated_at_utc: "2026-12-20T12:00:00Z".to_string(),
                    total_models: 10,
                    runtimes_count: 1,
                    supported_pairs: 5,
                    evaluated_pairs: 10,
                    mean_accuracy_pct: None,
                    manifest_path: "batches/2026-12a/manifest.json".to_string(),
                    results_path: "batches/2026-12a/results.json".to_string(),
                    csv_path: "batches/2026-12a/results.csv".to_string(),
                },
                mu_bench_schema::BatchSummary {
                    batch_id: "2026-12".to_string(),
                    generated_at_utc: "2026-12-19T12:00:00Z".to_string(),
                    total_models: 10,
                    runtimes_count: 1,
                    supported_pairs: 8,
                    evaluated_pairs: 10,
                    mean_accuracy_pct: None,
                    manifest_path: "batches/2026-12/manifest.json".to_string(),
                    results_path: "batches/2026-12/results.json".to_string(),
                    csv_path: "batches/2026-12/results.csv".to_string(),
                },
            ],
        };
        fs::write(
            batches_root.join("index.json"),
            serde_json::to_string_pretty(&seeded).unwrap(),
        )
        .unwrap();

        let old_ts = "2026-12-19T12:00:00Z";
        let report = BatchReport {
            schema_version: "1.0.0".to_string(),
            batch_id: "2026-12".to_string(),
            generated_at_utc: old_ts.to_string(),
            hardware_target: HardwareTargetSummary::default(),
            runtimes: vec![sample_runtime_record("llama-cpp-upstream", "x100-rvv")],
            models: Vec::new(),
            eval_suite: Vec::new(),
            modality_eval_suite: Vec::new(),
            results: Vec::new(),
        };
        fs::write(
            batch_dir.join("manifest.json"),
            serde_json::to_string_pretty(&report).unwrap(),
        )
        .unwrap();
        fs::write(
            batch_dir.join("results.json"),
            serde_json::to_string_pretty(&report).unwrap(),
        )
        .unwrap();

        let rescored =
            super::rescore_existing_batch("2026-12", &repo_cfg, &work_dir, false, false, false)
                .unwrap();
        assert_ne!(rescored.generated_at_utc, old_ts);
        let parsed_new = chrono::DateTime::parse_from_rfc3339(&rescored.generated_at_utc).unwrap();
        let parsed_a = chrono::DateTime::parse_from_rfc3339("2026-12-20T12:00:00Z").unwrap();
        assert!(parsed_new > parsed_a);

        let index: mu_bench_schema::BatchIndex =
            serde_json::from_str(&fs::read_to_string(batches_root.join("index.json")).unwrap())
                .unwrap();
        assert_eq!(index.latest_batch_id, "2026-12");
        assert_eq!(index.batches[0].batch_id, "2026-12");
        assert_eq!(index.batches[0].generated_at_utc, rescored.generated_at_utc);
        assert_eq!(index.batches[1].batch_id, "2026-12a");

        let manifest: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(batch_dir.join("manifest.json")).unwrap())
                .unwrap();
        assert_eq!(manifest["generated_at_utc"], rescored.generated_at_utc);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn run_campaign_and_rescore_skip_frozen_batch_without_mutating_files() {
        let root = std::env::temp_dir().join(format!("mu_bench_frozen_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let work_dir = root.join("work");
        let cfg_dir = root.join("config");
        let batch_dir = work_dir.join("batches/2026-12");
        fs::create_dir_all(&batch_dir).unwrap();
        fs::create_dir_all(&cfg_dir).unwrap();
        fs::write(batch_dir.join(".frozen"), b"").unwrap();
        let initial = serde_json::to_string_pretty(&BatchReport {
            schema_version: "1.0.0".to_string(),
            batch_id: "2026-12".to_string(),
            generated_at_utc: "2026-12-22T00:00:00Z".to_string(),
            ..BatchReport::default()
        })
        .unwrap();
        let results_path = batch_dir.join("results.json");
        fs::write(&results_path, &initial).unwrap();

        let opts = RunOptions {
            config_dir: cfg_dir.clone(),
            work_dir: work_dir.clone(),
            batch_id: "2026-12".to_string(),
            runtime_filter: None,
            profile_filter: None,
            model_filter: None,
            wave_filter: None,
            repeats: 1,
            resume: true,
            refresh_missing_accuracy: false,
            skip_build: true,
            merge: false,
            publish_s3: false,
        };
        let run_res = run_campaign(&opts).unwrap();
        assert_eq!(run_res.generated_at_utc, "2026-12-22T00:00:00Z");
        let rescore_res =
            super::rescore_existing_batch("2026-12", &cfg_dir, &work_dir, false, false, false)
                .unwrap();
        assert_eq!(rescore_res.generated_at_utc, "2026-12-22T00:00:00Z");
        assert_eq!(fs::read_to_string(&results_path).unwrap(), initial);
        assert!(!batch_dir.join("locks").exists());
        assert!(!batch_dir.join("reproduce").exists());

        let _ = fs::remove_dir_all(&root);
    }
}
