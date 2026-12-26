//! Automated unattended RVA23 / `SpacemiT` K3 benchmark orchestrator CLI.

mod import_md;
mod nvme_telemetry;
mod orchestrator;
mod pin;
mod progress;
mod s3;

use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result};
use chrono::Utc;
use clap::{ArgAction, Parser, Subcommand};
use mu_bench_schema::{EvalItemResponse, parse_eval_suite_jsonl, score_verification};

#[derive(Parser)]
#[command(
    name = "mu-bench-runner",
    version,
    about = "Automated SpacemiT K3 stage-split benchmark runner"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Validate runtimes.toml, models.toml, and per-runtime workflow scripts.
    ValidateConfig {
        #[arg(long, default_value = "config")]
        config_dir: PathBuf,
    },
    /// Execute fetch, build, install, configure, execute, and measure workflows.
    Run {
        #[arg(long, default_value = "config")]
        config_dir: PathBuf,
        #[arg(long, default_value = "/var/lib/mu-bench")]
        work_dir: PathBuf,
        #[arg(long)]
        batch_id: Option<String>,
        #[arg(long, value_delimiter = ',')]
        runtimes: Option<Vec<String>>,
        #[arg(long, value_delimiter = ',')]
        profiles: Option<Vec<String>>,
        #[arg(long, value_delimiter = ',')]
        models: Option<Vec<String>>,
        #[arg(long)]
        wave: Option<u8>,
        #[arg(long, default_value_t = 3)]
        repeats: u32,
        #[arg(long)]
        resume: bool,
        /// Re-run supported cells that are missing 5-pillar answer accuracy metrics.
        #[arg(long)]
        refresh_missing_accuracy: bool,
        /// Skip fetch/build/install when staged runtime binaries already exist.
        #[arg(long)]
        skip_build: bool,
        #[arg(long)]
        merge: bool,
        #[arg(long)]
        publish_s3: bool,
    },
    /// Score captured 5-pillar evaluation responses into `VerificationMetrics` JSON.
    ScoreEval {
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long)]
        responses: PathBuf,
        #[arg(long, default_value_t = 3)]
        repeats: u32,
        #[arg(long, default_value_t = false, action = ArgAction::Set)]
        deterministic: bool,
        #[arg(long)]
        digest: Option<String>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Pin thread affinity (with conditional `/proc/set_ai_thread`) and exec target command.
    AiPin {
        #[arg(long)]
        mask: String,
        #[arg(long)]
        ai_thread: bool,
        #[arg(last = true, required = true)]
        command: Vec<String>,
    },
    /// Import a historical 5-way markdown benchmark report into sanitized batch JSON/CSV.
    ImportMarkdown {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        batch_id: String,
        #[arg(long, default_value = "config")]
        config_dir: PathBuf,
        #[arg(long, default_value = "/var/lib/mu-bench")]
        work_dir: PathBuf,
        #[arg(long)]
        publish_s3: bool,
    },
    /// Backfill or reconcile `batches/<batch_id>/progress.json` from published/checkpoint state.
    SyncProgress {
        #[arg(long)]
        batch_id: String,
        #[arg(long, default_value = "config")]
        config_dir: PathBuf,
        #[arg(long, default_value = "/var/lib/mu-bench")]
        work_dir: PathBuf,
        #[arg(long)]
        publish_s3: bool,
        #[arg(long)]
        force_finished: bool,
        #[arg(long)]
        full_catalog: bool,
    },
    /// Re-score stored evaluation outputs in an existing batch against `config/eval_suite.jsonl`.
    RescoreBatch {
        #[arg(long)]
        batch_id: String,
        #[arg(long, default_value = "config")]
        config_dir: PathBuf,
        #[arg(long, default_value = "/var/lib/mu-bench")]
        work_dir: PathBuf,
        #[arg(long)]
        backfill_runtime_runs: bool,
        #[arg(long)]
        prune_unregistered_runtimes: bool,
        #[arg(long)]
        publish_s3: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::ValidateConfig { config_dir } => run_validate_config(&config_dir),
        Commands::Run {
            config_dir,
            work_dir,
            batch_id,
            runtimes,
            profiles,
            models,
            wave,
            repeats,
            resume,
            refresh_missing_accuracy,
            skip_build,
            merge,
            publish_s3,
        } => {
            let bid = batch_id.unwrap_or_else(|| Utc::now().format("%Y-%m").to_string());
            if orchestrator::is_batch_frozen(&work_dir.join("batches").join(&bid)) {
                println!("Batch {bid} is frozen (.frozen present); skipping campaign run.");
                return Ok(());
            }
            let opts = orchestrator::RunOptions {
                config_dir,
                work_dir,
                batch_id: bid,
                runtime_filter: runtimes,
                profile_filter: profiles,
                model_filter: models,
                wave_filter: wave,
                repeats,
                resume,
                refresh_missing_accuracy,
                skip_build,
                merge,
                publish_s3,
            };
            let report = orchestrator::run_campaign(&opts)?;
            println!(
                "Completed batch {}: {} runtime profiles, {} model cells.",
                report.batch_id,
                report.runtimes.len(),
                report.results.len()
            );
            Ok(())
        }
        Commands::ScoreEval {
            dataset,
            responses,
            repeats,
            deterministic,
            digest,
            out,
        } => run_score_eval(&dataset, &responses, repeats, deterministic, digest, &out),
        Commands::AiPin {
            mask,
            ai_thread,
            command,
        } => pin::exec_pinned(&mask, ai_thread, &command),
        Commands::ImportMarkdown {
            input,
            batch_id,
            config_dir,
            work_dir,
            publish_s3,
        } => run_import_markdown(&input, &batch_id, &config_dir, &work_dir, publish_s3),
        Commands::SyncProgress {
            batch_id,
            config_dir,
            work_dir,
            publish_s3,
            force_finished,
            full_catalog,
        } => run_sync_progress(
            &batch_id,
            &config_dir,
            &work_dir,
            publish_s3,
            force_finished,
            full_catalog,
        ),
        Commands::RescoreBatch {
            batch_id,
            config_dir,
            work_dir,
            backfill_runtime_runs,
            prune_unregistered_runtimes,
            publish_s3,
        } => run_rescore_batch(
            &batch_id,
            &config_dir,
            &work_dir,
            backfill_runtime_runs,
            prune_unregistered_runtimes,
            publish_s3,
        ),
    }
}

fn run_validate_config(config_dir: &std::path::Path) -> Result<()> {
    let (reg, cat) = orchestrator::validate_config(config_dir)?;
    println!(
        "Validated {} runtimes ({} enabled) and {} models.",
        reg.runtimes.len(),
        reg.enabled_runtimes().len(),
        cat.models.len()
    );
    Ok(())
}

fn run_rescore_batch(
    batch_id: &str,
    config_dir: &std::path::Path,
    work_dir: &std::path::Path,
    backfill_runtime_runs: bool,
    prune_unregistered_runtimes: bool,
    publish_s3: bool,
) -> Result<()> {
    if orchestrator::is_batch_frozen(&work_dir.join("batches").join(batch_id)) {
        println!("Batch {batch_id} is frozen (.frozen present); skipping rescore-batch.");
        return Ok(());
    }
    let report = orchestrator::rescore_existing_batch(
        batch_id,
        config_dir,
        work_dir,
        backfill_runtime_runs,
        prune_unregistered_runtimes,
        publish_s3,
    )?;
    println!(
        "Re-scored batch {}: {} cells ({} eval items).",
        report.batch_id,
        report.results.len(),
        report.eval_suite.len()
    );
    Ok(())
}

fn run_score_eval(
    dataset: &std::path::Path,
    responses: &std::path::Path,
    repeats: u32,
    deterministic: bool,
    digest: Option<String>,
    out: &std::path::Path,
) -> Result<()> {
    let ds_raw = fs::read_to_string(dataset)
        .with_context(|| format!("failed reading eval dataset {}", dataset.display()))?;
    let items = parse_eval_suite_jsonl(&ds_raw)?;
    let resp_raw = fs::read_to_string(responses)
        .with_context(|| format!("failed reading eval responses {}", responses.display()))?;
    let parsed_responses: Vec<EvalItemResponse> = serde_json::from_str(&resp_raw)
        .with_context(|| format!("invalid JSON in {}", responses.display()))?;
    let clean_digest = digest.and_then(|d| {
        let t = d.trim();
        if t.is_empty() {
            None
        } else {
            Some(t.to_string())
        }
    });
    let metrics = score_verification(
        &items,
        &parsed_responses,
        repeats,
        deterministic,
        clean_digest,
    );
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(out, serde_json::to_string_pretty(&metrics)?)?;
    Ok(())
}

fn run_import_markdown(
    input: &std::path::Path,
    batch_id: &str,
    config_dir: &std::path::Path,
    work_dir: &std::path::Path,
    publish_s3: bool,
) -> Result<()> {
    if orchestrator::is_batch_frozen(&work_dir.join("batches").join(batch_id)) {
        println!("Batch {batch_id} is frozen (.frozen present); skipping import-markdown.");
        return Ok(());
    }
    let (registry, catalog) = orchestrator::validate_config(config_dir)?;
    let sanitizer = orchestrator::build_sanitizer_config(work_dir);
    let raw = import_md::parse_benchmarks_markdown(input, batch_id, &registry, &catalog)?;
    let report = orchestrator::finalize_and_publish_batch(&raw, work_dir, &sanitizer, publish_s3)?;
    println!(
        "Imported batch {}: {} runtimes, {} cells ({} supported).",
        report.batch_id,
        report.runtimes.len(),
        report.results.len(),
        report
            .results
            .iter()
            .filter(|r| r.status.is_supported())
            .count()
    );
    Ok(())
}

fn run_sync_progress(
    batch_id: &str,
    config_dir: &std::path::Path,
    work_dir: &std::path::Path,
    publish_s3: bool,
    force_finished: bool,
    full_catalog: bool,
) -> Result<()> {
    if orchestrator::is_batch_frozen(&work_dir.join("batches").join(batch_id)) {
        println!("Batch {batch_id} is frozen (.frozen present); skipping sync-progress.");
        return Ok(());
    }
    let progress = progress::sync_batch_progress(
        batch_id,
        config_dir,
        work_dir,
        publish_s3,
        force_finished,
        full_catalog,
    )?;
    println!(
        "Synced progress for batch {} (state={}): {} models x {} columns ({} finished, {} processing, {} pending).",
        progress.batch_id,
        progress.state.as_str(),
        progress.rows.len(),
        progress.columns.len(),
        progress.finished_cells,
        progress.processing_cells,
        progress.pending_cells,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{import_md, orchestrator};

    #[test]
    fn repo_configs_validate_cleanly() {
        let config_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("config");
        let (reg, cat) = orchestrator::validate_config(&config_dir).expect("validate configs");
        assert_eq!(reg.runtimes.len(), 9);
        assert!(
            !reg.runtimes
                .iter()
                .any(|r| r.id == "ik-llama-cpp" || r.id == "bitnet-cpp")
        );
        assert_eq!(cat.models.len(), 112);
    }

    #[test]
    fn import_markdown_parses_sample_table_cleanly() {
        let config_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("config");
        let (reg, cat) = orchestrator::validate_config(&config_dir).expect("validate configs");
        let tmp = std::env::temp_dir().join("mu_bench_import_test");
        let _ = std::fs::create_dir_all(&tmp);
        let sample_md = tmp.join("sample.md");
        std::fs::write(
            &sample_md,
            "| **Qwen2.5-0.5B-Instruct** (`Q4_K_M`) | 3. `llama.cpp` (SpacemiT) | `0xFFFF` | `3.61s` | `471.1 ± 1.0` | `219.28 ± 0.54` | **`42.30 ± 0.01`** | `0.93 GiB` |\n",
        )
        .unwrap();
        let report =
            import_md::parse_benchmarks_markdown(&sample_md, "2026-11", &reg, &cat).unwrap();
        assert!(report.results.iter().any(|r| r.model_id == "qwen2.5:0.5b"
            && r.runtime_id == "llama-cpp-spacemit"
            && r.status.is_supported()));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn candle_workflow_enforces_bounded_timeout_and_emits_diagnostic() {
        use std::fs;
        use std::os::unix::fs::PermissionsExt;
        use std::process::Command;

        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let wf_path = repo_root.join("runtimes/candle/workflow.sh");
        let wf_src = fs::read_to_string(&wf_path).unwrap();
        assert!(wf_src.contains("mu_run_pinned_with_rss"));
        assert!(!wf_src.contains("mu_run_pinned \""));

        let tmp =
            std::env::temp_dir().join(format!("mu_bench_candle_timeout_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let stage_bin = tmp.join("stage/bin");
        let out_dir = tmp.join("out");
        let src_dir = tmp.join("src");
        let build_dir = tmp.join("build");
        fs::create_dir_all(&stage_bin).unwrap();
        fs::create_dir_all(&out_dir).unwrap();
        fs::create_dir_all(&src_dir).unwrap();
        fs::create_dir_all(&build_dir).unwrap();

        let model_path = tmp.join("dummy.gguf");
        fs::write(&model_path, b"GGUF").unwrap();

        let mock_bin = stage_bin.join("candle-k3-bench");
        fs::write(&mock_bin, "#!/usr/bin/env bash\nsleep 5\n").unwrap();
        let mut perms = fs::metadata(&mock_bin).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&mock_bin, perms).unwrap();

        for cmd in ["execute", "measure"] {
            let status = Command::new("bash")
                .arg(&wf_path)
                .arg(cmd)
                .env("MU_BENCH_SRC_DIR", &src_dir)
                .env("MU_BENCH_BUILD_DIR", &build_dir)
                .env("MU_BENCH_STAGE_DIR", tmp.join("stage"))
                .env("MU_BENCH_WORK_DIR", &tmp)
                .env("MU_BENCH_OUT_DIR", &out_dir)
                .env("MU_BENCH_MODEL_PATH", &model_path)
                .env("MU_BENCH_EXEC_TIMEOUT_SECS", "1")
                .env("MU_BENCH_CANDLE_WRAPPER", "bash")
                .env("MU_BENCH_AI_PIN", "")
                .status()
                .expect("run candle workflow.sh");
            assert!(status.success(), "candle workflow {cmd} failed: {status}");
        }

        let metrics_raw = fs::read_to_string(out_dir.join("stage_metrics.json")).unwrap();
        let metrics: serde_json::Value = serde_json::from_str(&metrics_raw).unwrap();
        assert_eq!(metrics["status"], "runtime_error");
        let diag = metrics["diagnostic"].as_str().unwrap_or("");
        assert!(
            diag.contains("timed out after 1s"),
            "unexpected diagnostic: {diag}"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn jero_engine_workflow_measure_causal_and_non_causal() {
        use std::fs;
        use std::process::Command;

        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let wf_path = repo_root.join("runtimes/jero-engine/workflow.sh");

        let tmp =
            std::env::temp_dir().join(format!("mu_bench_jero_measure_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let (stage_bin, out_dir) = (tmp.join("stage/bin"), tmp.join("out"));
        let (src_dir, build_dir) = (tmp.join("src"), tmp.join("build"));
        for d in [&stage_bin, &out_dir, &src_dir, &build_dir] {
            fs::create_dir_all(d).unwrap();
        }

        let run_measure = |payload: serde_json::Value| -> serde_json::Value {
            fs::write(out_dir.join("raw_exec.json"), payload.to_string()).unwrap();
            let status = Command::new("bash")
                .arg(&wf_path)
                .arg("measure")
                .env("MU_BENCH_SRC_DIR", &src_dir)
                .env("MU_BENCH_BUILD_DIR", &build_dir)
                .env("MU_BENCH_STAGE_DIR", tmp.join("stage"))
                .env("MU_BENCH_OUT_DIR", &out_dir)
                .env("MU_BENCH_SIZE_GIB", "0.5")
                .env("MU_BENCH_ACTIVE_PARAMS_B", "0.5")
                .status()
                .expect("run jero-engine measure");
            assert!(status.success(), "measure failed: {status}");
            serde_json::from_str(&fs::read_to_string(out_dir.join("stage_metrics.json")).unwrap())
                .unwrap()
        };

        let cm = run_measure(serde_json::json!({
            "exit_code": 0, "peak_rss_mib": 128.5, "stderr": "",
            "payload": {
                "load_ms": 42.0, "prompt_tokens": 64, "generated_tokens": 32,
                "repeat_count": 3, "determinism_verified": true, "token_digest": "abc123",
                "statistics": {
                    "ttft_ms": {"mean": 120.0, "stddev": 2.0, "min": 118.0, "max": 122.0, "median": 120.0},
                    "prefill_tokens_per_sec": {"mean": 50.0, "stddev": 1.0, "min": 49.0, "max": 51.0, "median": 50.0},
                    "decode_tokens_per_sec": {"mean": 10.0, "stddev": 0.5, "min": 9.5, "max": 10.5, "median": 10.0}
                }
            }
        }));
        assert_eq!(cm["status"], "supported");
        assert_eq!(cm["verification"]["deterministic"], true);
        assert_eq!(cm["stages"]["prefill"]["prefill_tok_per_s"]["mean"], 50.0);
        assert_eq!(cm["stages"]["decode"]["decode_tok_per_s"]["mean"], 10.0);
        assert!(cm["stages"]["compute"]["encode_latency_ms"].is_null());

        let ncm = run_measure(serde_json::json!({
            "exit_code": 0, "peak_rss_mib": 24.0, "stderr": "",
            "payload": {
                "non_causal": true, "load_ms": 5.0, "prompt_tokens": 512,
                "generated_tokens": 0, "prefill_latency_ms": 20.0, "repeat_count": 3,
                "determinism_verified": true,
                "statistics": {
                    "ttft_ms": {"mean": 20.0, "stddev": 0.5},
                    "prefill_tokens_per_sec": {"mean": 25600.0, "stddev": 100.0},
                    "decode_tokens_per_sec": {"mean": 0.0, "stddev": 0.0}
                }
            }
        }));
        assert_eq!(ncm["status"], "supported");
        assert_eq!(ncm["stages"]["compute"]["encode_latency_ms"]["mean"], 20.0);
        assert_eq!(ncm["stages"]["compute"]["encode_latency_ms"]["samples"], 3);
        assert_eq!(ncm["stages"]["compute"]["items_per_s"], 50.0);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn jero_engine_workflow_eval_guards() {
        use std::fs;
        use std::os::unix::fs::PermissionsExt;
        use std::process::Command;

        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let wf_path = repo_root.join("runtimes/jero-engine/workflow.sh");
        let tmp =
            std::env::temp_dir().join(format!("mu_bench_jero_eval_guard_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let (stage_bin, out_dir) = (tmp.join("stage/bin"), tmp.join("out"));
        let (src_dir, build_dir) = (tmp.join("src"), tmp.join("build"));
        for d in [&stage_bin, &out_dir, &src_dir, &build_dir] {
            fs::create_dir_all(d).unwrap();
        }
        let model_path = tmp.join("dummy.gguf");
        let ds_path = tmp.join("eval.jsonl");
        let args_log = tmp.join("diag_args.log");
        fs::write(&model_path, b"GGUF").unwrap();
        fs::write(
            &ds_path,
            "{\"id\":\"1\",\"prompt\":\"hi\",\"expected\":\"hi\"}\n",
        )
        .unwrap();
        let mock_bin = stage_bin.join("jero-diag");
        fs::write(
            &mock_bin,
            format!(
                "#!/usr/bin/env bash\necho \"$*\" >> \"{}\"\nprintf '{{\"load_ms\":1.0,\"determinism_verified\":true,\"statistics\":{{\"prefill_tokens_per_sec\":{{\"mean\":10.0}},\"decode_tokens_per_sec\":{{\"mean\":5.0}}}}}}\\n'\n",
                args_log.display()
            ),
        )
        .unwrap();
        let mut perms = fs::metadata(&mock_bin).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&mock_bin, perms).unwrap();

        let run_case = |extra: &[(&str, &str)]| -> Vec<String> {
            let _ = fs::remove_file(&args_log);
            let mut cmd = Command::new("bash");
            cmd.arg(&wf_path)
                .arg("execute")
                .env("MU_BENCH_SRC_DIR", &src_dir)
                .env("MU_BENCH_BUILD_DIR", &build_dir)
                .env("MU_BENCH_STAGE_DIR", tmp.join("stage"))
                .env("MU_BENCH_OUT_DIR", &out_dir)
                .env("MU_BENCH_MODEL_PATH", &model_path)
                .env("MU_BENCH_EVAL_DATASET", &ds_path)
                .env("MU_BENCH_MODALITY", "causal_lm")
                .env("MU_BENCH_JERO_WRAPPER", "bash")
                .env("MU_BENCH_AI_PIN", "");
            for (k, v) in extra {
                cmd.env(k, v);
            }
            assert!(cmd.status().expect("run execute").success());
            let diag_err =
                fs::read_to_string(out_dir.join("jero_diag_stderr.log")).unwrap_or_default();
            let raw_exec = fs::read_to_string(out_dir.join("raw_exec.json")).unwrap_or_default();
            fs::read_to_string(&args_log)
                .unwrap_or_else(|e| {
                    panic!("args_log missing ({e}); stderr={diag_err}; raw={raw_exec}")
                })
                .lines()
                .map(str::to_string)
                .collect()
        };

        let skipped = run_case(&[("MU_BENCH_SKIP_EVAL", "1")]);
        assert_eq!(skipped.len(), 1, "expected 1 call: {skipped:?}");
        assert!(!skipped[0].contains("--eval-suite"), "{skipped:?}");

        let def = run_case(&[("MU_BENCH_EVAL_TIMEOUT_SECS", "10")]);
        assert_eq!(def.len(), 2, "expected bench + bounded eval: {def:?}");
        assert!(!def[0].contains("--eval-suite"), "{def:?}");
        assert!(def[1].contains("--eval-suite all"), "{def:?}");

        let single = run_case(&[("MU_BENCH_SINGLE_LOAD_EVAL", "1")]);
        assert!(single[0].contains("--eval-suite all"), "{single:?}");

        let _ = fs::remove_dir_all(&tmp);
    }

    fn run_wf_cmd(
        wf: &Path,
        stage: &str,
        root: &Path,
        out: &Path,
        model: Option<&Path>,
        extra: &[(&str, &str)],
    ) {
        let mut cmd = std::process::Command::new("bash");
        cmd.arg(wf)
            .arg(stage)
            .env("MU_BENCH_SRC_DIR", root.join("src"))
            .env("MU_BENCH_BUILD_DIR", root.join("build"))
            .env("MU_BENCH_STAGE_DIR", root.join("stage"))
            .env("MU_BENCH_OUT_DIR", out)
            .env("MU_BENCH_AI_PIN", "");
        if let Some(m) = model {
            cmd.env("MU_BENCH_MODEL_PATH", m);
        }
        for (k, v) in extra {
            cmd.env(k, v);
        }
        assert!(cmd.status().expect("run workflow stage").success());
    }

    fn write_exec_script(path: &Path, body: &str) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::write(path, body).unwrap();
        let mut perms = std::fs::metadata(path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(path, perms).unwrap();
    }

    fn setup_mock_jero_media(tmp: &Path, args_log: &Path) {
        for d in ["stage/bin", "out", "src", "build"] {
            std::fs::create_dir_all(tmp.join(d)).unwrap();
        }
        write_exec_script(
            &tmp.join("stage/bin/jero-diag"),
            &format!(
                r##"#!/usr/bin/env bash
set -euo pipefail
echo "$*" >> "{}"
DUMP="" EXPORT="" KIND=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dump-media-parity) DUMP="$2"; shift 2 ;;
    --export-media-dir) EXPORT="$2"; shift 2 ;;
    --media-kind) KIND="$2"; shift 2 ;;
    *) shift ;;
  esac
done
mkdir -p "$EXPORT"
[[ "$KIND" == "svg" ]] && printf '<svg width="16" height="16"><rect width="8" height="8" fill="#000"/></svg>' > "$EXPORT/sample.svg"
printf '{{"media_kind":"%s","seed":42,"byte_len":64,"sha256":"deadbeef","element_count":16,"snr_db":120.0,"psnr_db":120.0,"all_finite":true}}\n' "$KIND" > "$DUMP"
cat "$DUMP"
"##,
                args_log.display()
            ),
        );
    }

    #[test]
    fn jero_engine_workflow_media_parity_dispatch_and_measure() {
        use std::fs;

        let wf =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runtimes/jero-engine/workflow.sh");
        let tmp =
            std::env::temp_dir().join(format!("mu_bench_jero_media_parity_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let (out_dir, args_log) = (tmp.join("out"), tmp.join("diag_args.log"));
        setup_mock_jero_media(&tmp, &args_log);

        let missing = tmp.join("missing.gguf");
        run_wf_cmd(
            &wf,
            "execute",
            &tmp,
            &out_dir,
            Some(&missing),
            &[
                ("MU_BENCH_MODALITY", "text_to_graphic_vector"),
                ("MU_BENCH_MODEL_ID", "omnivector-svg-1.5b"),
                ("MU_BENCH_JERO_WRAPPER", "bash"),
            ],
        );
        let skipped: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(out_dir.join("raw_exec.json")).unwrap())
                .unwrap();
        assert_eq!(skipped["status"], "skipped");

        run_wf_cmd(
            &wf,
            "execute",
            &tmp,
            &out_dir,
            Some(&missing),
            &[
                ("MU_BENCH_MODALITY", "text_to_graphic_vector"),
                ("MU_BENCH_MODEL_ID", "omnivector-svg-1.5b"),
                ("MU_BENCH_ALLOW_NATIVE_RECIPE_SYNTH", "1"),
                ("MU_BENCH_JERO_WRAPPER", "bash"),
            ],
        );
        let logged = fs::read_to_string(&args_log).unwrap();
        assert!(
            !logged.contains("--model ")
                && logged.contains("--dump-media-parity")
                && logged.contains("--media-kind svg")
                && logged.contains("--export-media-dir"),
            "{logged}"
        );
        let svg_text = fs::read_to_string(out_dir.join("artifacts/sample.svg")).unwrap();
        assert!(mu_bench_schema::validate_svg_security_and_xml(&svg_text).is_ok());

        run_wf_cmd(
            &wf,
            "measure",
            &tmp,
            &out_dir,
            None,
            &[("MU_BENCH_SIZE_GIB", "1.05")],
        );
        let sm: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(out_dir.join("stage_metrics.json")).unwrap())
                .unwrap();
        assert_eq!(sm["status"], "supported");
        assert_eq!(
            sm["stages"]["modality_pipeline"]["primary_unit"],
            "items_per_sec"
        );
        assert_eq!(sm["verification"]["greedy_token_digest"], "deadbeef");
        assert_eq!(
            sm["verification"]["items"][0]["modality"],
            "text_to_graphic_vector"
        );

        let staged = tmp.join("staged.safetensors");
        fs::write(&staged, b"ST").unwrap();
        let _ = fs::remove_file(&args_log);
        run_wf_cmd(
            &wf,
            "execute",
            &tmp,
            &out_dir,
            Some(&staged),
            &[
                ("MU_BENCH_MODALITY", "geometry_3d"),
                ("MU_BENCH_MODEL_ID", "triposr-base"),
                ("MU_BENCH_JERO_WRAPPER", "bash"),
            ],
        );
        let logged2 = fs::read_to_string(&args_log).unwrap();
        assert!(
            logged2.contains("--model ") && logged2.contains("--media-kind glb"),
            "{logged2}"
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn peer_multimodal_workflows_pass_required_cli_flags() {
        use std::fs;

        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let tmp =
            std::env::temp_dir().join(format!("mu_bench_peer_wf_flags_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        for d in ["stage/bin", "src", "build", "models/espeak-ng-data"] {
            fs::create_dir_all(tmp.join(d)).unwrap();
        }
        let (whisper_log, sd_log, sherpa_log) = (
            tmp.join("whisper.log"),
            tmp.join("sd.log"),
            tmp.join("sherpa.log"),
        );
        for (bin, log) in [
            ("whisper-cli", &whisper_log),
            ("sd", &sd_log),
            ("sherpa-onnx-offline-tts", &sherpa_log),
        ] {
            write_exec_script(
                &tmp.join("stage/bin").join(bin),
                &format!("#!/usr/bin/env bash\necho \"$*\" > \"{}\"\n", log.display()),
            );
        }
        let (whisper_model, sd_model, sherpa_model) = (
            tmp.join("models/whisper.bin"),
            tmp.join("models/sd.gguf"),
            tmp.join("models/vits.onnx"),
        );
        fs::write(&whisper_model, b"W").unwrap();
        fs::write(&sd_model, b"S").unwrap();
        fs::write(&sherpa_model, b"O").unwrap();
        fs::write(tmp.join("models/tokens.txt"), b"a 0\n").unwrap();

        let whisper_out = tmp.join("out_whisper");
        run_wf_cmd(
            &repo_root.join("runtimes/whisper-cpp/workflow.sh"),
            "execute",
            &tmp,
            &whisper_out,
            Some(&whisper_model),
            &[("MU_BENCH_WHISPER_WRAPPER", "bash")],
        );
        let wav_bytes = fs::read(whisper_out.join("input_16k.wav")).unwrap();
        assert!(mu_bench_schema::validate_wav_signal_bytes(&wav_bytes).is_ok());
        let whisper_args = fs::read_to_string(&whisper_log).unwrap();
        assert!(
            whisper_args.contains("-f ") && whisper_args.contains("input_16k.wav"),
            "{whisper_args}"
        );

        run_wf_cmd(
            &repo_root.join("runtimes/stable-diffusion-cpp/workflow.sh"),
            "execute",
            &tmp,
            &tmp.join("out_sd"),
            Some(&sd_model),
            &[("MU_BENCH_SD_WRAPPER", "bash")],
        );
        let sd_args = fs::read_to_string(&sd_log).unwrap();
        assert!(
            sd_args.contains("-p Orthographic technical diagram")
                && sd_args.contains("--steps 4 -W 256 -H 256 -s 42 -o "),
            "{sd_args}"
        );

        run_wf_cmd(
            &repo_root.join("runtimes/sherpa-onnx/workflow.sh"),
            "execute",
            &tmp,
            &tmp.join("out_sherpa"),
            Some(&sherpa_model),
            &[("MU_BENCH_SHERPA_WRAPPER", "bash")],
        );
        let sherpa_args = fs::read_to_string(&sherpa_log).unwrap();
        assert!(
            sherpa_args.contains("--vits-model=")
                && sherpa_args.contains("--vits-tokens=")
                && sherpa_args.contains("--vits-data-dir=")
                && sherpa_args.contains("sample.wav"),
            "{sherpa_args}"
        );
        let _ = fs::remove_dir_all(&tmp);
    }
}
