//! Stage-split AI benchmark telemetry schemas, provenance lockfiles, and sanitizer.

#![forbid(unsafe_code)]

pub mod config;
pub mod error;
pub mod filter;
pub mod history;
pub mod metrics;
pub mod progress;
pub mod provenance;
pub mod sanitize;

pub use config::{
    CompanionRepoSpec, ModelCatalog, ModelEntry, ModelModality, RuntimeEntry, RuntimeProfileSpec,
    RuntimeRegistry, SourceKind,
};
pub use error::SchemaError;
pub use filter::{FilterState, StatusFilter, cmp_model_runtime_key, cmp_model_then_runtime};
pub use history::{
    BatchComparison, BatchIndex, BatchSummary, ComparisonTransition, ModelRegressionDelta,
    compute_regression_report, export_results_csv,
};
pub use metrics::{
    ComputeStageMetrics, DecodeStageMetrics, LoadStageMetrics, PrefillStageMetrics, ResultStatus,
    StageSplitMetrics, StatSummary, VerificationMetrics, WorkflowTiming,
};
pub use progress::{
    BatchLifecycleState, BatchProgressReport, CellProgressStatus, ProgressCell, ProgressInit,
    ProgressModelRow, RuntimeColumnProgress,
};
pub use provenance::{
    BatchReport, HardwareTargetSummary, RuntimeBuildRecord, RuntimeModelResult, SourceProvenance,
    TechnicalConfig, render_reproduce_commands,
};
pub use sanitize::{
    SanitizerConfig, assert_zero_machine_leakage, sanitize_json_value, sanitize_text,
};

/// Crate version string.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn synthetic_runtime(id: &str, commit: &str) -> RuntimeBuildRecord {
        RuntimeBuildRecord {
            runtime_id: id.to_string(),
            display_name: format!("Runtime {id}"),
            profile_id: "x100-rvv".to_string(),
            profile_display_name: "X100 RVV".to_string(),
            license: "MIT".to_string(),
            status: ResultStatus::Supported,
            provenance: SourceProvenance {
                repo_url: format!("https://github.com/example/{id}.git"),
                branch: "main".to_string(),
                commit_sha: commit.to_string(),
                short_sha: commit.chars().take(8).collect(),
                commit_timestamp_utc: "2026-12-01T00:00:00Z".to_string(),
                tree_url: format!("https://github.com/example/{id}/tree/{commit}"),
                archive_url: format!("https://github.com/example/{id}/archive/{commit}.tar.gz"),
                companion_commits: BTreeMap::new(),
                lockfile_rel_path: None,
                patches_applied: Vec::new(),
            },
            technical_config: TechnicalConfig {
                soc: "SpacemiT K3 (riscv64)".to_string(),
                isa_profile: "RVA23 + RVV 1.0".to_string(),
                kernel_release: "6.18.3-generic".to_string(),
                cpu_cluster: "X100".to_string(),
                cpu_affinity_mask: "0x00FF".to_string(),
                threads: 8,
                vlen_bits: 256,
                ime_matrix: false,
                compiler_toolchain: "gcc-17".to_string(),
                compile_flags: vec!["-O3".to_string(), "-march=rva23u64".to_string()],
                runtime_flags: vec!["-t".to_string(), "8".to_string()],
                n_ctx: 2048,
                temperature: 0.0,
                memlock_ceiling_mib: 28672,
            },
            timing: WorkflowTiming {
                fetch_duration_ms: 1_200,
                build_duration_ms: 45_000,
                install_duration_ms: 500,
                configure_duration_ms: 50,
                runtime_only_duration_ms: 12_000,
                total_duration_ms: 58_750,
            },
            build_log_excerpt: None,
        }
    }

    fn synthetic_result(
        model_id: &str,
        rt_id: &str,
        prefill_tps: f64,
        decode_tps: f64,
        status: ResultStatus,
    ) -> RuntimeModelResult {
        let stages = if status.is_supported() {
            Some(StageSplitMetrics {
                load: LoadStageMetrics {
                    load_ms: StatSummary::from_samples(&[2400.0]),
                    repack_ms: None,
                    weights_mib: 450.0,
                    peak_rss_mib: 720.0,
                },
                prefill: PrefillStageMetrics {
                    prompt_tokens: 128,
                    ttft_ms: StatSummary::from_samples(&[1000.0 * 128.0 / prefill_tps]),
                    prefill_ms: StatSummary::from_samples(&[1000.0 * 128.0 / prefill_tps]),
                    prefill_tok_per_s: StatSummary::from_samples(&[prefill_tps]),
                },
                compute: ComputeStageMetrics::derive(0.5, 0.5, prefill_tps, decode_tps),
                decode: DecodeStageMetrics {
                    generated_tokens: 64,
                    decode_ms: StatSummary::from_samples(&[1000.0 * 64.0 / decode_tps]),
                    tpot_ms: StatSummary::from_samples(&[1000.0 / decode_tps]),
                    decode_tok_per_s: StatSummary::from_samples(&[decode_tps]),
                },
            })
        } else {
            None
        };
        RuntimeModelResult {
            model_id: model_id.to_string(),
            display_name: format!("Model {model_id}"),
            wave: 1,
            family: "Test".to_string(),
            architecture: "qwen2".to_string(),
            quantization: "Q4_K_M".to_string(),
            size_gib: 0.5,
            runtime_id: rt_id.to_string(),
            profile_id: "x100-rvv".to_string(),
            status,
            diagnostic: None,
            stages,
            verification: None,
            run_timing: WorkflowTiming {
                fetch_duration_ms: 0,
                build_duration_ms: 45_000,
                install_duration_ms: 500,
                configure_duration_ms: 10,
                runtime_only_duration_ms: 4_000,
                total_duration_ms: 49_510,
            },
        }
    }

    #[test]
    fn stat_summary_and_workflow_timing_separation() {
        let stats = StatSummary::from_samples(&[10.0, 20.0, 30.0]);
        assert!((stats.mean - 20.0).abs() < 1e-6);
        assert!((stats.stddev - 10.0).abs() < 1e-6);
        assert!((stats.p50 - 20.0).abs() < 1e-6);

        let timing = WorkflowTiming {
            fetch_duration_ms: 100,
            build_duration_ms: 30_000,
            install_duration_ms: 2_000,
            configure_duration_ms: 50,
            runtime_only_duration_ms: 5_000,
            total_duration_ms: 0,
        }
        .with_summed_total();
        assert_eq!(timing.build_and_install_ms(), 32_000);
        assert_eq!(timing.runtime_only_ms(), 5_000);
        assert_eq!(timing.total_duration_ms, 37_150);
    }

    #[test]
    fn sanitizer_scrubs_and_asserts_zero_leakage() {
        let synthetic_host = format!("{}-{}", "edge", "node01");
        let synthetic_ip = format!("{}.{}.1.42", 192, 168);
        let synthetic_domain = format!("svc.{}{}", "example", ".internal");
        let synthetic_path = format!("{}/user/work/repo", "/home");

        let cfg = SanitizerConfig {
            hostnames: vec![synthetic_host.clone()],
            forbidden_tokens: Vec::new(),
            workspace_prefixes: vec![synthetic_path.clone()],
            model_dir_prefixes: Vec::new(),
            toolchain_dir_prefixes: Vec::new(),
        };

        let dirty = format!(
            "host={synthetic_host} ip={synthetic_ip} dns={synthetic_domain} path={synthetic_path}/bin"
        );
        let clean = sanitize_text(&dirty, &cfg);
        assert!(!clean.contains(&synthetic_host));
        assert!(!clean.contains(&synthetic_ip));
        assert!(!clean.contains(&synthetic_domain));
        assert!(!clean.contains(&synthetic_path));

        let ok_json = serde_json::json!({ "msg": clean }).to_string();
        assert!(assert_zero_machine_leakage(&ok_json, &cfg).is_ok());

        let leak_json = serde_json::json!({ "ip": synthetic_ip }).to_string();
        assert!(matches!(
            assert_zero_machine_leakage(&leak_json, &cfg),
            Err(SchemaError::MachineLeakage { .. })
        ));
    }

    #[test]
    fn filter_defaults_to_latest_and_all_runtimes_and_regression_classifies() {
        let current = BatchReport {
            schema_version: "1.0.0".to_string(),
            batch_id: "2026-12".to_string(),
            generated_at_utc: "2026-12-01T02:00:00Z".to_string(),
            hardware_target: HardwareTargetSummary::default(),
            runtimes: vec![
                synthetic_runtime("rt-a", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
                synthetic_runtime("rt-b", "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"),
            ],
            models: Vec::new(),
            results: vec![
                synthetic_result("m1", "rt-a", 120.0, 25.0, ResultStatus::Supported),
                synthetic_result("m1", "rt-b", 40.0, 10.0, ResultStatus::Supported),
            ],
        };
        let baseline = BatchReport {
            batch_id: "2026-11".to_string(),
            results: vec![
                synthetic_result("m1", "rt-a", 100.0, 20.0, ResultStatus::Supported),
                synthetic_result("m1", "rt-b", 40.0, 12.0, ResultStatus::Supported),
            ],
            ..current.clone()
        };
        let index = BatchIndex {
            schema_version: "1.0.0".to_string(),
            latest_batch_id: "2026-12".to_string(),
            batches: vec![
                BatchSummary {
                    batch_id: "2026-12".to_string(),
                    ..BatchSummary::default()
                },
                BatchSummary {
                    batch_id: "2026-11".to_string(),
                    ..BatchSummary::default()
                },
            ],
        };

        let mut filter = FilterState::from_index_and_report(&index, &current);
        assert_eq!(filter.batch_id, "2026-12");
        assert_eq!(filter.baseline_batch_id.as_deref(), Some("2026-11"));
        assert!(filter.selected_runtimes.contains("rt-a"));
        assert!(filter.selected_runtimes.contains("rt-b"));
        assert_eq!(filter.filter_results(&current).len(), 2);

        filter.toggle_runtime("rt-b");
        assert_eq!(filter.filter_results(&current).len(), 1);

        let cmp = compute_regression_report(&current, &baseline);
        assert_eq!(cmp.improved_count, 1);
        assert_eq!(cmp.regressed_count, 1);

        let csv = export_results_csv(&current, &filter);
        assert!(csv.contains("rt-a"));
        assert!(!csv.contains("rt-b"));

        let repro = render_reproduce_commands(&current.runtimes[0], Some(&current.results[0]));
        assert!(repro.contains("git checkout aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"));
    }

    #[test]
    fn filter_results_sorts_by_model_name_then_runtime_and_profile() {
        let mut r1 = synthetic_result("qwen3:0.6b", "rt-z", 80.0, 20.0, ResultStatus::Supported);
        r1.display_name = "Qwen3-0.6B".to_string();
        let mut r2 = synthetic_result("llama3.2:1b", "rt-z", 60.0, 12.0, ResultStatus::Supported);
        r2.display_name = "Llama-3.2-1B-Instruct".to_string();
        let mut r3 = synthetic_result("qwen3:0.6b", "rt-a", 18.0, 4.8, ResultStatus::Supported);
        r3.display_name = "Qwen3-0.6B".to_string();
        let mut r4 = r3.clone();
        r4.profile_id = "a100-ime".to_string();
        let mut r5 = synthetic_result("llama3.2:1b", "rt-a", 12.0, 7.0, ResultStatus::Supported);
        r5.display_name = "Llama-3.2-1B-Instruct".to_string();

        let report = BatchReport {
            schema_version: "1.0.0".to_string(),
            batch_id: "2026-12".to_string(),
            generated_at_utc: "2026-12-05T00:00:00Z".to_string(),
            hardware_target: HardwareTargetSummary::default(),
            runtimes: vec![
                synthetic_runtime("rt-z", "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"),
                synthetic_runtime("rt-a", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
            ],
            models: Vec::new(),
            results: vec![r1, r2, r3, r4, r5],
        };
        let index = BatchIndex {
            schema_version: "1.0.0".to_string(),
            latest_batch_id: "2026-12".to_string(),
            batches: vec![BatchSummary {
                batch_id: "2026-12".to_string(),
                ..BatchSummary::default()
            }],
        };

        let filter = FilterState::from_index_and_report(&index, &report);
        let sorted: Vec<(&str, &str, &str)> = filter
            .filter_results(&report)
            .into_iter()
            .map(|r| {
                (
                    r.display_name.as_str(),
                    r.runtime_id.as_str(),
                    r.profile_id.as_str(),
                )
            })
            .collect();

        assert_eq!(
            sorted,
            vec![
                ("Llama-3.2-1B-Instruct", "rt-a", "x100-rvv"),
                ("Llama-3.2-1B-Instruct", "rt-z", "x100-rvv"),
                ("Qwen3-0.6B", "rt-a", "a100-ime"),
                ("Qwen3-0.6B", "rt-a", "x100-rvv"),
                ("Qwen3-0.6B", "rt-z", "x100-rvv"),
            ]
        );
    }

    #[test]
    fn batch_progress_tracks_transitions_counts_and_canonical_order() {
        let mut r1 = synthetic_result("qwen3:0.6b", "rt-z", 80.0, 20.0, ResultStatus::Supported);
        r1.display_name = "Qwen3-0.6B".to_string();
        let mut r2 = synthetic_result("llama3.2:1b", "rt-a", 12.0, 7.0, ResultStatus::Supported);
        r2.display_name = "Llama-3.2-1B-Instruct".to_string();
        let report = BatchReport {
            schema_version: "1.0.0".to_string(),
            batch_id: "2026-12".to_string(),
            generated_at_utc: "2026-12-05T00:00:00Z".to_string(),
            hardware_target: HardwareTargetSummary::default(),
            runtimes: vec![
                synthetic_runtime("rt-z", "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"),
                synthetic_runtime("rt-a", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
            ],
            models: Vec::new(),
            results: vec![r1, r2],
        };

        let synth = BatchProgressReport::from_batch_report(&report);
        assert_eq!(synth.state, BatchLifecycleState::Finished);
        assert_eq!(synth.columns.len(), 2);
        assert_eq!(synth.columns[0].runtime_id, "rt-a");
        assert_eq!(synth.columns[1].runtime_id, "rt-z");
        assert_eq!(synth.rows.len(), 2);
        assert_eq!(synth.rows[0].model_id, "llama3.2:1b");
        assert_eq!(synth.rows[1].model_id, "qwen3:0.6b");
        assert_eq!(synth.total_cells, 4);
        assert_eq!(synth.finished_cells, 2);
        assert_eq!(synth.pending_cells, 2);
        assert_eq!(synth.processing_cells, 0);

        let mut live = synth.clone();
        live.state = BatchLifecycleState::Running;
        live.set_column_phase(
            "rt-z",
            Some("x100-rvv"),
            Some("execute"),
            CellProgressStatus::Processing,
            "2026-12-05T00:01:00Z",
        );
        live.set_cell_status(
            "llama3.2:1b",
            "rt-z",
            "x100-rvv",
            CellProgressStatus::Processing,
            None,
            "2026-12-05T00:01:01Z",
        );
        assert_eq!(live.processing_cells, 1);
        assert_eq!(live.pending_cells, 1);
        assert_eq!(live.finished_cells, 2);
        assert_eq!(
            live.columns[1].active_model_id.as_deref(),
            Some("llama3.2:1b")
        );

        live.set_cell_status(
            "llama3.2:1b",
            "rt-z",
            "x100-rvv",
            CellProgressStatus::Finished,
            Some(ResultStatus::Supported),
            "2026-12-05T00:02:00Z",
        );
        assert_eq!(live.processing_cells, 0);
        assert_eq!(live.finished_cells, 3);
        assert_eq!(live.pending_cells, 1);
        assert_eq!(live.columns[0].status, CellProgressStatus::Pending);
        assert_eq!(live.columns[1].status, CellProgressStatus::Finished);

        live.set_cell_status(
            "qwen3:0.6b",
            "rt-a",
            "x100-rvv",
            CellProgressStatus::Finished,
            Some(ResultStatus::RuntimeError),
            "2026-12-05T00:03:00Z",
        );
        assert_eq!(live.finished_cells, 4);
        assert_eq!(live.pending_cells, 0);
        assert_eq!(live.columns[0].status, CellProgressStatus::Finished);
        assert_eq!(live.columns[1].status, CellProgressStatus::Finished);
    }
}
