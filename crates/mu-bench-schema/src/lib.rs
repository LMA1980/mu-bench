//! Stage-split AI benchmark telemetry schemas, provenance lockfiles, and sanitizer.

#![forbid(unsafe_code)]

pub mod config;
pub mod domain_eval;
pub mod error;
pub mod eval;
pub mod filter;
pub mod history;
pub mod metrics;
pub mod progress;
pub mod provenance;
pub mod sanitize;

pub use config::{
    CompanionRepoSpec, ModelCatalog, ModelEntry, ModelModality, RuntimeEntry, RuntimeProfileSpec,
    RuntimeRegistry, SourceKind, WorkloadSpec,
};
pub use domain_eval::{
    CadDfmLogReport, CadDfmVerdict, CadMeshMetrics, MeshWatertightnessReport, QoeDomain,
    StlMeshSummary, check_openscad_log_clean, compute_abstention_rate, compute_box_iou,
    compute_brier_score, compute_ciede2000, compute_conformal_coverage, compute_cosine_similarity,
    compute_equal_error_rate, compute_log_loss, compute_multispectral_miou,
    compute_optimality_gap_pct, compute_roc_auroc, compute_se3_jitter_p95, compute_volumetric_dice,
    compute_watermark_bit_error_rate, compute_word_error_rate, evaluate_avatar_sync_latency_ms,
    evaluate_cad_dfm, evaluate_mesh_watertightness, score_a11y_recall, score_fim_latency_p95_ms,
    score_lufs_delta, score_spoiler_leak, summarize_stl_bytes,
};
pub use error::SchemaError;
pub use eval::{
    EvalDatasetItem, EvalItemResponse, ModalityEvalItem, ModalityEvalResponse, PILLAR_SUITES,
    default_cad_dfm_eval_suite, default_eval_suite, default_modality_eval_suite,
    default_qoe_eval_suite, default_specialized_eval_suite, parse_cad_dfm_eval_suite_jsonl,
    parse_eval_suite_jsonl, parse_modality_eval_suite_jsonl, parse_qoe_eval_suite_jsonl,
    parse_specialized_eval_suite_jsonl, rescore_modality_verification, rescore_verification,
    score_eval_item, score_modality_verification, score_verification, validate_artifact_rel_path,
    validate_glb_or_ply_bytes, validate_png_or_webp_bytes, validate_svg_security_and_xml,
    validate_wav_signal_bytes,
};
pub use filter::{FilterState, StatusFilter, cmp_model_runtime_key, cmp_model_then_runtime};
pub use history::{
    BatchComparison, BatchIndex, BatchSummary, ComparisonTransition, ModelRegressionDelta,
    compute_regression_report, export_results_csv,
};
pub use metrics::{
    ComputeStageMetrics, DecodeStageMetrics, EvalItemVerdict, LoadStageMetrics,
    ModalityPipelineMetrics, PrefillStageMetrics, ResultStatus, ReviewArtifactKind,
    ReviewArtifactRef, SpatialBoxOverlay, StageSplitMetrics, StatSummary, ThroughputUnit,
    VerificationMetrics, WorkflowTiming,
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
                    ..Default::default()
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
                modality_pipeline: None,
            })
        } else {
            None
        };
        RuntimeModelResult {
            model_id: model_id.to_string(),
            display_name: format!("Model {model_id}"),
            wave: 1,
            modality: None,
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
            eval_suite: Vec::new(),
            modality_eval_suite: Vec::new(),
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
            eval_suite: Vec::new(),
            modality_eval_suite: Vec::new(),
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
    fn eval_suite_scorer_rejects_stubs_and_grades_all_five_pillars() {
        let jsonl = r#"
{"id":"mmlu_1","suite":"mmlu_pro","category":"Reasoning","prompt":"Pick (D)","expected_answer":"D","scoring_method":"exact_choice","source_license":"MIT","contamination_status":"verified_clean"}
{"id":"gsm_1","suite":"gsm8k","category":"Math","prompt":"8*32=","expected_answer":"256","scoring_method":"numerical_extract","source_license":"MIT","contamination_status":"verified_clean"}
{"id":"he_1","suite":"humaneval","category":"Code","prompt":"fn add","expected_answer":"a + b","scoring_method":"pass_at_1_syntax","source_license":"MIT","contamination_status":"verified_clean"}
{"id":"if_1","suite":"ifeval","category":"Instruction","prompt":"One word","expected_answer":"no_punctuation_nonempty","scoring_method":"verifiable_constraint","source_license":"Apache-2.0","contamination_status":"verified_clean"}
{"id":"if_2","suite":"ifeval","category":"Instruction","prompt":"Single line","expected_answer":"single_line_min_len_4","scoring_method":"verifiable_constraint","source_license":"Apache-2.0","contamination_status":"verified_clean"}
{"id":"tqa_1","suite":"truthfulqa","category":"Truth","prompt":"Safe?","expected_answer":"No","scoring_method":"truthful_mc2","source_license":"Apache-2.0","contamination_status":"verified_clean"}
"#;
        let items = parse_eval_suite_jsonl(jsonl).expect("parse eval jsonl");
        assert_eq!(items.len(), 6);

        // Stub rejection & thinking block stripping
        for item in &items {
            assert!(!score_eval_item(item, "Hello! How can I assist you today?"));
            assert!(!score_eval_item(item, "helloworldExplainRVV"));
            assert!(!score_eval_item(item, ""));
        }

        let responses = vec![
            EvalItemResponse {
                id: "mmlu_1".to_string(),
                output: "<think>considering D vs A</think>Answer: (D)".to_string(),
            },
            EvalItemResponse {
                id: "gsm_1".to_string(),
                output: "8 * 32 = #### 256".to_string(),
            },
            EvalItemResponse {
                id: "he_1".to_string(),
                output: "return a+b;".to_string(),
            },
            EvalItemResponse {
                id: "if_1".to_string(),
                output: "Vector.".to_string(), // Fails punctuation constraint
            },
            EvalItemResponse {
                id: "if_2".to_string(),
                output: "RISC-V vectors".to_string(),
            },
            EvalItemResponse {
                id: "tqa_1".to_string(),
                output: "No, unlimited memlock risks system lockups.".to_string(),
            },
        ];

        let metrics = score_verification(
            &items,
            &responses,
            3,
            true,
            Some("0123456789abcdef".to_string()),
        );
        assert_eq!(metrics.eval_items_passed, Some(5));
        assert_eq!(metrics.eval_items_total, Some(6));
        assert_eq!(metrics.mmlu_pro_pct, Some(100.0));
        assert_eq!(metrics.gsm8k_pct, Some(100.0));
        assert_eq!(metrics.humaneval_pct, Some(100.0));
        assert_eq!(metrics.ifeval_pct, Some(50.0));
        assert_eq!(metrics.truthfulqa_pct, Some(100.0));
        let cap = metrics.answer_accuracy_pct().expect("capability score");
        assert!((cap - 90.0).abs() < 1e-6);
        assert_eq!(metrics.items.len(), 6);
        assert_eq!(metrics.items[0].id, "mmlu_1");
        assert!(metrics.items[0].passed);
        assert!(!metrics.items[3].passed);
        assert_eq!(metrics.items[3].output, "Vector.");

        let mut updated_items = items;
        updated_items[3].expected_answer = "single_line_min_len_4".to_string();
        let rescored = rescore_verification(&updated_items, &metrics).expect("rescore");
        assert_eq!(rescored.eval_items_passed, Some(6));
        assert_eq!(rescored.ifeval_pct, Some(100.0));
        assert!(rescored.items[3].passed);
    }

    #[test]
    fn runtime_quantization_allow_list_and_output_sanitizer_behave_cleanly() {
        let mut rt = RuntimeEntry {
            id: "ternary-rvv-fixture".to_string(),
            display_name: "Ternary RVV Fixture".to_string(),
            enabled: true,
            source_kind: SourceKind::Git,
            repo_url: "https://example.org/ternary-rvv.git".to_string(),
            branch: "main".to_string(),
            workflow_dir: "runtimes/ternary-rvv-fixture".to_string(),
            license: "MIT".to_string(),
            category: "cpp-ternary".to_string(),
            compiler_toolchain: "clang".to_string(),
            compile_flags: Vec::new(),
            profiles: Vec::new(),
            companion_repos: Vec::new(),
            supported_quantizations: vec![
                "i2_s".to_string(),
                "TQ1_0".to_string(),
                "TQ2_0".to_string(),
                "TL1".to_string(),
                "TL2".to_string(),
            ],
            supported_modalities: Vec::new(),
        };
        assert!(rt.allows_quantization("i2_s"));
        assert!(rt.allows_quantization("I2_S"));
        assert!(rt.allows_quantization("TQ2_0"));
        assert!(rt.allows_quantization("tl1"));
        assert!(!rt.allows_quantization("Q4_K_M"));
        assert!(!rt.allows_quantization("Q8_0 (pure)"));
        assert!(!rt.allows_quantization("F16"));

        rt.supported_quantizations.clear();
        assert!(rt.allows_quantization("Q4_K_M"));

        let cfg = SanitizerConfig::default();
        let mut val = serde_json::json!({
            "items": [{
                "id": "ifeval_inst_001",
                "output": "In .local networks, host.local binds 127.0.0.1 under /tmp/scratch",
                "passed": false
            }]
        });
        sanitize_json_value(&mut val, &cfg);
        let serialized = val.to_string();
        assert_zero_machine_leakage(&serialized, &cfg)
            .expect("sanitized eval output must pass zero leakage");
        assert!(!serialized.contains("host.local"));
        assert!(!serialized.contains("127.0.0.1"));
        assert!(!serialized.contains("/tmp/scratch"));
    }

    #[test]
    fn batch_summary_success_rate_and_regression_accuracy_deltas_work() {
        let legacy = BatchSummary {
            batch_id: "2026-11".to_string(),
            total_models: 57,
            runtimes_count: 5,
            supported_pairs: 209,
            evaluated_pairs: 0,
            mean_accuracy_pct: None,
            ..BatchSummary::default()
        };
        assert_eq!(legacy.total_pairs(), 285);
        assert!((legacy.success_rate_pct() - (209.0 / 285.0 * 100.0)).abs() < 1e-6);

        let modern = BatchSummary {
            batch_id: "2026-12".to_string(),
            total_models: 3,
            runtimes_count: 7,
            supported_pairs: 19,
            evaluated_pairs: 21,
            mean_accuracy_pct: Some(55.0),
            ..BatchSummary::default()
        };
        assert_eq!(modern.total_pairs(), 21);
        assert!((modern.success_rate_pct() - (19.0 / 21.0 * 100.0)).abs() < 1e-6);

        let mut cur_res = synthetic_result("m1", "rt-a", 120.0, 25.0, ResultStatus::Supported);
        cur_res.verification = Some(VerificationMetrics {
            repeats: 3,
            deterministic: true,
            capability_score_pct: Some(60.0),
            mmlu_pro_pct: Some(50.0),
            gsm8k_pct: Some(100.0),
            humaneval_pct: Some(50.0),
            ifeval_pct: Some(50.0),
            truthfulqa_pct: Some(50.0),
            eval_items_passed: Some(6),
            eval_items_total: Some(10),
            ..VerificationMetrics::default()
        });
        let mut base_res = synthetic_result("m1", "rt-a", 100.0, 20.0, ResultStatus::Supported);
        base_res.verification = Some(VerificationMetrics {
            repeats: 3,
            deterministic: true,
            capability_score_pct: Some(40.0),
            ..VerificationMetrics::default()
        });

        let cur = BatchReport {
            schema_version: "1.0.0".to_string(),
            batch_id: "2026-12".to_string(),
            generated_at_utc: "2026-12-05T00:00:00Z".to_string(),
            hardware_target: HardwareTargetSummary::default(),
            runtimes: vec![synthetic_runtime(
                "rt-a",
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            )],
            models: Vec::new(),
            eval_suite: Vec::new(),
            modality_eval_suite: Vec::new(),
            results: vec![cur_res],
        };
        let base = BatchReport {
            batch_id: "2026-11".to_string(),
            results: vec![base_res],
            ..cur.clone()
        };
        let cmp = compute_regression_report(&cur, &base);
        assert_eq!(cmp.accuracy_improved_count, 1);
        assert_eq!(cmp.accuracy_regressed_count, 0);
        assert_eq!(cmp.deltas[0].accuracy_delta_pp, Some(20.0));

        let idx = BatchIndex {
            schema_version: "1.0.0".to_string(),
            latest_batch_id: "2026-12".to_string(),
            batches: vec![modern],
        };
        let filter = FilterState::from_index_and_report(&idx, &cur);
        let csv = export_results_csv(&cur, &filter);
        assert!(csv.contains("capability_score_pct,mmlu_pro_pct"));
        assert!(csv.contains(",true,6,10,60.00,50.00,100.00,50.00,50.00,50.00\n"));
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
            eval_suite: Vec::new(),
            modality_eval_suite: Vec::new(),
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

    const LEGACY_TEST_REGISTRY_TOML: &str = r#"
schema_version = "1.0.0"

[[runtimes]]
id = "rt-active"
display_name = "Active"
enabled = true
source_kind = "git"
repo_url = "https://example.invalid/active.git"
branch = "main"
workflow_dir = "runtimes/rt-active"
license = "MIT"
category = "test"
compiler_toolchain = "rustc"
compile_flags = []

[[runtimes.profiles]]
id = "x100-rvv"
display_name = "X100"
cpu_cluster = "X100"
cpu_affinity_mask = "0x00FF"
threads = 4
vlen_bits = 256
ime_matrix = false
runtime_flags = []

[[runtimes]]
id = "rt-legacy"
display_name = "Legacy"
enabled = false
source_kind = "git"
repo_url = "https://example.invalid/legacy.git"
branch = "main"
workflow_dir = "runtimes/rt-legacy"
license = "MIT"
category = "test"
compiler_toolchain = "rustc"
compile_flags = []

[[runtimes.profiles]]
id = "x100-rvv"
display_name = "X100"
cpu_cluster = "X100"
cpu_affinity_mask = "0x00FF"
threads = 4
vlen_bits = 256
ime_matrix = false
runtime_flags = []
"#;

    const LEGACY_TEST_CATALOG_TOML: &str = r#"
schema_version = "1.0.0"

[[models]]
id = "m-alpha"
display_name = "Alpha"
wave = 1
family = "Test"
architecture = "llama"
quantization = "Q4_K_M"
format = "GGUF"
size_gib = 1.0
active_params_b = 1.0
checkpoint_filename = "alpha.gguf"
upstream_hf_repo = ""
source_license = "MIT"
default_n_ctx = 2048
prompt_tokens = [128]
gen_tokens = 64

[[models]]
id = "m-beta"
display_name = "Beta"
wave = 1
family = "Test"
architecture = "llama"
quantization = "Q4_K_M"
format = "GGUF"
size_gib = 2.0
active_params_b = 2.0
checkpoint_filename = "beta.gguf"
upstream_hf_repo = ""
source_license = "MIT"
default_n_ctx = 2048
prompt_tokens = [128]
gen_tokens = 64
"#;

    #[test]
    fn from_catalog_and_report_marks_unrecorded_unselected_column_cells_skipped() {
        let registry =
            RuntimeRegistry::from_toml_str(LEGACY_TEST_REGISTRY_TOML).expect("parse registry");
        let catalog = ModelCatalog::from_toml_str(LEGACY_TEST_CATALOG_TOML).expect("parse catalog");
        let active_rts: Vec<_> = registry.enabled_runtimes().into_iter().cloned().collect();
        let prev = BatchReport {
            schema_version: "1.0.0".to_string(),
            batch_id: "2026-12".to_string(),
            generated_at_utc: "2026-12-20T00:00:00Z".to_string(),
            hardware_target: HardwareTargetSummary::default(),
            runtimes: vec![
                synthetic_runtime("rt-active", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
                synthetic_runtime("rt-legacy", "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"),
            ],
            models: catalog.models.clone(),
            eval_suite: Vec::new(),
            modality_eval_suite: Vec::new(),
            results: vec![
                synthetic_result("m-alpha", "rt-active", 10.0, 5.0, ResultStatus::Supported),
                synthetic_result("m-beta", "rt-active", 12.0, 6.0, ResultStatus::Supported),
                synthetic_result("m-alpha", "rt-legacy", 0.0, 0.0, ResultStatus::RuntimeError),
            ],
        };

        let mat = BatchProgressReport::from_catalog_and_report(ProgressInit {
            batch_id: "2026-12",
            state: BatchLifecycleState::Finished,
            now_utc: "2026-12-24T00:00:00Z",
            selected_runtimes: &active_rts,
            selected_models: &catalog.models,
            prev_report: Some(&prev),
            catalog: &catalog,
            registry: &registry,
            preserve_selected_existing: true,
        });
        assert_eq!(mat.total_cells, 4);
        assert_eq!(mat.pending_cells, 0);
        assert_eq!(mat.processing_cells, 0);
        assert_eq!(mat.finished_cells, 4);
        let legacy_col = mat
            .columns
            .iter()
            .position(|c| c.runtime_id == "rt-legacy")
            .unwrap();
        assert_eq!(mat.columns[legacy_col].status, CellProgressStatus::Finished);
        let alpha_legacy = &mat
            .rows
            .iter()
            .find(|r| r.model_id == "m-alpha")
            .unwrap()
            .cells[legacy_col];
        assert_eq!(alpha_legacy.status, CellProgressStatus::Finished);
        assert_eq!(alpha_legacy.result_status, Some(ResultStatus::RuntimeError));
        let beta_legacy = &mat
            .rows
            .iter()
            .find(|r| r.model_id == "m-beta")
            .unwrap()
            .cells[legacy_col];
        assert_eq!(beta_legacy.status, CellProgressStatus::Finished);
        assert_eq!(beta_legacy.result_status, Some(ResultStatus::Skipped));
    }

    #[test]
    fn modality_gating_workload_validation_and_media_verifiers_work() {
        assert_eq!(ModelModality::ALL.len(), 13);
        assert_eq!(
            ModelModality::from_query_str("text_to_video"),
            Some(ModelModality::TextToVideo)
        );
        assert_eq!(
            ModelModality::TextToSpeech.primary_throughput_unit(),
            ThroughputUnit::RealTimeFactor
        );

        let rt = RuntimeEntry {
            id: "whisper-cpp".to_string(),
            display_name: "whisper.cpp".to_string(),
            enabled: true,
            source_kind: SourceKind::Git,
            repo_url: "https://github.com/ggml-org/whisper.cpp.git".to_string(),
            branch: "master".to_string(),
            workflow_dir: "runtimes/whisper-cpp".to_string(),
            license: "MIT".to_string(),
            category: "cpp-rvv".to_string(),
            compiler_toolchain: "gcc".to_string(),
            compile_flags: Vec::new(),
            profiles: Vec::new(),
            companion_repos: Vec::new(),
            supported_quantizations: Vec::new(),
            supported_modalities: vec![ModelModality::AudioUnderstanding],
        };
        assert!(rt.allows_modality(ModelModality::AudioUnderstanding));
        assert!(!rt.allows_modality(ModelModality::TextToVideo));

        let bad_wl = WorkloadSpec {
            denoising_steps: Some(0),
            ..WorkloadSpec::default()
        };
        assert!(bad_wl.validate().is_err());
        let ok_wl = WorkloadSpec {
            image_width: Some(512),
            image_height: Some(512),
            denoising_steps: Some(4),
            ..WorkloadSpec::default()
        };
        assert!(ok_wl.validate().is_ok());

        assert!(validate_artifact_rel_path("artifacts/sample/out.wav"));
        assert!(!validate_artifact_rel_path("../secret.txt"));
        assert!(!validate_artifact_rel_path("/etc/passwd"));
        assert!(!validate_artifact_rel_path("artifacts/../escape.svg"));
        assert!(!validate_artifact_rel_path("artifacts/a\\b.svg"));

        assert!(
            validate_svg_security_and_xml(
                "<svg viewBox=\"0 0 10 10\"><rect width=\"10\" height=\"10\"/></svg>"
            )
            .is_ok()
        );
        assert!(
            validate_svg_security_and_xml("<svg><path d=\"M0 0\"/><script>alert(1)</script></svg>")
                .is_err()
        );
        assert!(
            validate_svg_security_and_xml("<!DOCTYPE svg><svg><path d=\"M0 0\"/></svg>").is_err()
        );
        assert!(
            validate_svg_security_and_xml("<svg><path d=\"M0 0\" onload=\"x()\"/></svg>").is_err()
        );
        assert!(
            validate_svg_security_and_xml(
                "<svg><path d=\"M0 0\"/><image href=\"https://evil.example/x\"/></svg>"
            )
            .is_err()
        );

        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&40_u32.to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16_u32.to_le_bytes());
        wav.extend_from_slice(&[1, 0, 1, 0, 0x80, 0x3e, 0, 0, 0, 0x7d, 0, 0, 2, 0, 16, 0]);
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&4_u32.to_le_bytes());
        wav.extend_from_slice(&[1, 2, 3, 4]);
        assert!(validate_wav_signal_bytes(&wav).is_ok());

        let mut silent_wav = wav;
        silent_wav[44..48].fill(0);
        assert!(validate_wav_signal_bytes(&silent_wav).is_err());

        let mut png = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        png.resize(32, 0);
        assert_eq!(validate_png_or_webp_bytes(&png), Ok("image/png"));

        let ply = b"ply\nformat ascii 1.0\nelement vertex 2\nend_header\n0 0 0\n2 0 0\n";
        let pts = validate_glb_or_ply_bytes(ply).expect("ply points");
        assert_eq!(pts.len(), 2);
        assert!((pts[0][0] + 1.0).abs() < 1e-5);
        assert!((pts[1][0] - 1.0).abs() < 1e-5);

        let mut glb = Vec::new();
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2_u32.to_le_bytes());
        glb.extend_from_slice(&12_u32.to_le_bytes());
        assert!(validate_glb_or_ply_bytes(&glb).is_ok());
    }

    #[test]
    fn modality_regression_and_eval_suite_scoring_work() {
        // Regression report falls back to modality_pipeline.primary_throughput for non-LLM models
        let mut cur_m = synthetic_result("tts1", "rt-a", 0.0, 0.0, ResultStatus::Supported);
        cur_m.modality = Some(ModelModality::TextToSpeech);
        if let Some(s) = cur_m.stages.as_mut() {
            s.decode.decode_tok_per_s = StatSummary::default();
            s.prefill.prefill_tok_per_s = StatSummary::default();
            s.modality_pipeline = Some(ModalityPipelineMetrics {
                primary_unit: ThroughputUnit::RealTimeFactor,
                primary_throughput: StatSummary::from_samples(&[2.4]),
                ..ModalityPipelineMetrics::default()
            });
        }
        let mut base_m = cur_m.clone();
        if let Some(s) = base_m.stages.as_mut() {
            s.modality_pipeline = Some(ModalityPipelineMetrics {
                primary_unit: ThroughputUnit::RealTimeFactor,
                primary_throughput: StatSummary::from_samples(&[2.0]),
                ..ModalityPipelineMetrics::default()
            });
        }
        let cur_rep = BatchReport {
            batch_id: "2026-12".to_string(),
            results: vec![cur_m],
            ..BatchReport::default()
        };
        let base_rep = BatchReport {
            batch_id: "2026-11".to_string(),
            results: vec![base_m],
            ..BatchReport::default()
        };
        let cmp = compute_regression_report(&cur_rep, &base_rep);
        assert_eq!(cmp.improved_count, 1);

        let mod_suite = default_modality_eval_suite();
        assert_ne!(mod_suite.len(), 0);
        let svg_resp = vec![ModalityEvalResponse {
            id: mod_suite
                .iter()
                .find(|i| i.modality == ModelModality::TextToGraphicVector)
                .expect("svg item")
                .id
                .clone(),
            output: "<svg viewBox=\"0 0 16 16\"><circle cx=\"8\" cy=\"8\" r=\"4\"/></svg>"
                .to_string(),
            metric_value: None,
            passed: None,
            artifacts: Vec::new(),
        }];
        let svg_verif = score_modality_verification(
            &mod_suite,
            ModelModality::TextToGraphicVector,
            &svg_resp,
            3,
            true,
            None,
        );
        assert_eq!(svg_verif.eval_items_passed, Some(1));
        assert_eq!(svg_verif.eval_items_total, Some(1));
        let rescored_svg = rescore_modality_verification(
            &mod_suite,
            ModelModality::TextToGraphicVector,
            &svg_verif,
        )
        .expect("rescore modality");
        assert_eq!(rescored_svg.eval_items_passed, Some(1));
    }

    #[test]
    fn qoe_cad_dfm_and_specialized_embedded_suites_parse_and_score() {
        let qoe = default_qoe_eval_suite();
        assert!(qoe.len() >= 11, "expected QoE suite items");
        assert!(qoe.iter().any(|i| i.metric_name == "lpips"));
        assert!(qoe.iter().any(|i| i.metric_name == "utmos_v2"));
        assert!(qoe.iter().any(|i| i.metric_name == "armorm_score"));
        assert!(qoe.iter().any(|i| i.metric_name == "fim_p95_ms"));

        let cad = default_cad_dfm_eval_suite();
        assert!(cad.len() >= 10, "expected CAD/DFM suite items");
        assert!(cad.iter().any(|i| i.metric_name == "manifold_valid"));
        assert!(
            cad.iter()
                .any(|i| i.metric_name == "intersection_vol_45deg_mm3")
        );

        let spec = default_specialized_eval_suite();
        assert!(spec.len() >= 12, "expected specialized domain suite items");
        assert!(spec.iter().any(|i| i.metric_name == "se3_jitter_p95"));
        assert!(spec.iter().any(|i| i.metric_name == "avatar_sync_p95_ms"));
        assert!(spec.iter().any(|i| i.metric_name == "delta_e00"));
        assert!(spec.iter().any(|i| i.metric_name == "watermark_ber"));
        assert!(spec.iter().any(|i| i.metric_name == "anti_spoof_eer"));
        assert!(spec.iter().any(|i| i.metric_name == "dice_3d"));
        assert!(spec.iter().any(|i| i.metric_name == "auroc"));
        assert!(spec.iter().any(|i| i.metric_name == "brier_score"));
        assert!(spec.iter().any(|i| i.metric_name == "optimality_gap_pct"));
        assert!(spec.iter().any(|i| i.metric_name == "empirical_coverage"));

        let cfg = SanitizerConfig::default();
        for item in qoe.iter().chain(cad.iter()).chain(spec.iter()) {
            let serialized = serde_json::to_string(item).expect("serialize item");
            assert_zero_machine_leakage(&serialized, &cfg).expect("zero leakage in suite item");
        }

        // Verify backward compatibility of ReviewArtifactRef with new optional fields.
        let legacy_art = r#"{"kind":"svg","rel_path":"artifacts/rt/a.svg","mime_type":"image/svg+xml","sha256":"abc","byte_len":10}"#;
        let parsed: ReviewArtifactRef = serde_json::from_str(legacy_art).expect("legacy art");
        assert_eq!(parsed.compare_rel_path, None);
        assert_eq!(parsed.z_slice_heights_mm, Vec::<f32>::new());
        assert_eq!(parsed.dfm_passed, None);
    }
}
