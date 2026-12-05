//! Automated unattended RVA23 / `SpacemiT` K3 benchmark orchestrator CLI.

mod import_md;
mod orchestrator;
mod pin;
mod progress;
mod s3;

use std::path::PathBuf;

use anyhow::Result;
use chrono::Utc;
use clap::{Parser, Subcommand};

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
        models: Option<Vec<String>>,
        #[arg(long)]
        wave: Option<u8>,
        #[arg(long, default_value_t = 3)]
        repeats: u32,
        #[arg(long)]
        resume: bool,
        #[arg(long)]
        merge: bool,
        #[arg(long)]
        publish_s3: bool,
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
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::ValidateConfig { config_dir } => {
            let (reg, cat) = orchestrator::validate_config(&config_dir)?;
            println!(
                "Validated {} runtimes ({} enabled) and {} models.",
                reg.runtimes.len(),
                reg.enabled_runtimes().len(),
                cat.models.len()
            );
            Ok(())
        }
        Commands::Run {
            config_dir,
            work_dir,
            batch_id,
            runtimes,
            models,
            wave,
            repeats,
            resume,
            merge,
            publish_s3,
        } => {
            let bid = batch_id.unwrap_or_else(|| Utc::now().format("%Y-%m").to_string());
            let opts = orchestrator::RunOptions {
                config_dir,
                work_dir,
                batch_id: bid,
                runtime_filter: runtimes,
                model_filter: models,
                wave_filter: wave,
                repeats,
                resume,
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
    }
}

fn run_import_markdown(
    input: &std::path::Path,
    batch_id: &str,
    config_dir: &std::path::Path,
    work_dir: &std::path::Path,
    publish_s3: bool,
) -> Result<()> {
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
        assert_eq!(reg.runtimes.len(), 8);
        assert_eq!(cat.models.len(), 57);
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
}
