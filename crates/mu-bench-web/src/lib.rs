//! Interactive Leptos CSR WebAssembly portal for `mu-bench`.

pub mod view_model;

#[cfg(target_arch = "wasm32")]
pub mod app;

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use mu_bench_schema::{
        BatchComparison, BatchIndex, BatchLifecycleState, BatchProgressReport, BatchReport,
        BatchSummary, CellProgressStatus, ComparisonTransition, ComputeStageMetrics,
        DecodeStageMetrics, EvalDatasetItem, EvalItemVerdict, FilterState, HardwareTargetSummary,
        LoadStageMetrics, ModelRegressionDelta, PrefillStageMetrics, ProgressCell,
        ProgressModelRow, ResultStatus, RuntimeBuildRecord, RuntimeColumnProgress,
        RuntimeModelResult, SourceProvenance, StageSplitMetrics, StatSummary, TechnicalConfig,
        VerificationMetrics, WorkflowTiming,
    };

    use crate::view_model::{
        PortalTab, ProgressRowFilter, bar_pct, build_challenge_issue_url, compute_batch_overview,
        compute_runtime_kpis, filter_comparison, filter_progress_matrix, format_duration_ms,
        format_pillar_summary, has_eval_outputs, progress_badge, resolve_eval_review_rows,
        should_refresh_results, status_badge, summarize_active_execution,
    };

    fn sample_runtime_and_result() -> (RuntimeBuildRecord, RuntimeModelResult) {
        let rt = RuntimeBuildRecord {
            runtime_id: "llama-cpp-spacemit".to_string(),
            display_name: "llama.cpp (SpacemiT)".to_string(),
            profile_id: "hmp-ime2".to_string(),
            profile_display_name: "HMP IME2".to_string(),
            license: "MIT".to_string(),
            status: ResultStatus::Supported,
            provenance: SourceProvenance {
                short_sha: "abc12345".to_string(),
                tree_url: "https://example.org/tree/abc12345".to_string(),
                ..SourceProvenance::default()
            },
            technical_config: TechnicalConfig::default(),
            timing: WorkflowTiming {
                fetch_duration_ms: 1000,
                build_duration_ms: 60_000,
                install_duration_ms: 500,
                configure_duration_ms: 100,
                runtime_only_duration_ms: 15_000,
                total_duration_ms: 76_600,
            },
            build_log_excerpt: None,
        };
        let res = RuntimeModelResult {
            model_id: "m1".to_string(),
            display_name: "Model 1".to_string(),
            wave: 1,
            family: "Test".to_string(),
            architecture: "qwen2".to_string(),
            quantization: "Q4_K_M".to_string(),
            size_gib: 0.5,
            runtime_id: "llama-cpp-spacemit".to_string(),
            profile_id: "hmp-ime2".to_string(),
            status: ResultStatus::Supported,
            diagnostic: None,
            stages: Some(StageSplitMetrics {
                load: LoadStageMetrics {
                    load_ms: StatSummary::from_samples(&[1200.0]),
                    repack_ms: None,
                    weights_mib: 512.0,
                    peak_rss_mib: 900.0,
                },
                prefill: PrefillStageMetrics {
                    prompt_tokens: 128,
                    ttft_ms: StatSummary::from_samples(&[500.0]),
                    prefill_ms: StatSummary::from_samples(&[500.0]),
                    prefill_tok_per_s: StatSummary::from_samples(&[200.0]),
                },
                compute: ComputeStageMetrics::derive(0.5, 0.5, 200.0, 40.0),
                decode: DecodeStageMetrics {
                    generated_tokens: 64,
                    decode_ms: StatSummary::from_samples(&[1600.0]),
                    tpot_ms: StatSummary::from_samples(&[25.0]),
                    decode_tok_per_s: StatSummary::from_samples(&[40.0]),
                },
            }),
            verification: Some(VerificationMetrics {
                repeats: 3,
                deterministic: true,
                greedy_token_digest: Some("0123456789abcdef".to_string()),
                capability_score_pct: Some(50.0),
                mmlu_pro_pct: Some(20.0),
                gsm8k_pct: Some(40.0),
                humaneval_pct: Some(60.0),
                ifeval_pct: Some(50.0),
                truthfulqa_pct: Some(80.0),
                eval_items_passed: Some(5),
                eval_items_total: Some(10),
                items: Vec::new(),
            }),
            run_timing: WorkflowTiming::default(),
        };
        (rt, res)
    }

    #[test]
    fn kpis_and_formatting_work_under_miri() {
        let (rt, res) = sample_runtime_and_result();
        let report = BatchReport {
            schema_version: "1.0.0".to_string(),
            batch_id: "2026-12".to_string(),
            generated_at_utc: "2026-12-01T01:00:00Z".to_string(),
            hardware_target: HardwareTargetSummary::default(),
            runtimes: vec![rt],
            models: Vec::new(),
            eval_suite: Vec::new(),
            results: vec![res.clone()],
        };
        let index = BatchIndex {
            schema_version: "1.0.0".to_string(),
            latest_batch_id: "2026-12".to_string(),
            batches: vec![BatchSummary {
                batch_id: "2026-12".to_string(),
                ..BatchSummary::default()
            }],
        };
        let _unused_map: BTreeMap<String, String> = BTreeMap::new();
        let filter = FilterState::from_index_and_report(&index, &report);
        let kpis = compute_runtime_kpis(&report, &filter);
        assert_eq!(kpis.len(), 1);
        assert!((kpis[0].median_decode_tps - 40.0).abs() < 1e-6);
        assert!((kpis[0].success_rate_pct - 100.0).abs() < 1e-6);
        assert_eq!(kpis[0].mean_accuracy_pct, Some(50.0));
        assert_eq!(kpis[0].median_accuracy_pct, Some(50.0));
        assert_eq!(kpis[0].deterministic_count, 1);
        assert_eq!(kpis[0].verified_count, 1);
        assert!((kpis[0].build_install_s - 60.5).abs() < 1e-6);
        assert!((kpis[0].runtime_only_s - 15.0).abs() < 1e-6);
        assert_eq!(format_duration_ms(65_000), "1.1m (65.0s)");
        assert_eq!(status_badge(ResultStatus::Supported), ("SUPPORTED", "ok"));
        assert!((bar_pct(50.0, 100.0) - 50.0).abs() < 1e-6);

        let overview = compute_batch_overview(std::slice::from_ref(&res));
        assert_eq!(overview.evaluated_cells, 1);
        assert_eq!(overview.supported_cells, 1);
        assert!((overview.success_rate_pct - 100.0).abs() < 1e-6);
        assert_eq!(overview.mean_accuracy_pct, Some(50.0));
        assert_eq!(overview.deterministic_cells, 1);
    }

    #[test]
    fn pillar_summary_formatting_works_under_miri() {
        let verif = VerificationMetrics {
            repeats: 3,
            deterministic: true,
            greedy_token_digest: Some("0123456789abcdef".to_string()),
            capability_score_pct: Some(50.0),
            mmlu_pro_pct: Some(20.0),
            gsm8k_pct: Some(40.0),
            humaneval_pct: Some(60.0),
            ifeval_pct: Some(50.0),
            truthfulqa_pct: Some(80.0),
            eval_items_passed: Some(5),
            eval_items_total: Some(10),
            items: Vec::new(),
        };
        let (compact, tip) = format_pillar_summary(&verif).unwrap();
        assert_eq!(compact, "R:20 M:40 C:60 I:50 T:80%");
        assert!(tip.contains("MMLU-Pro: 20.0%"));
    }

    #[test]
    fn filter_comparison_sorts_by_model_then_runtime_under_miri() {
        let cmp = BatchComparison {
            current_batch_id: "2026-12".to_string(),
            baseline_batch_id: "2026-11".to_string(),
            deltas: vec![
                ModelRegressionDelta {
                    model_id: "qwen3:0.6b".to_string(),
                    display_name: "Qwen3-0.6B".to_string(),
                    runtime_id: "rt-b".to_string(),
                    profile_id: "x100".to_string(),
                    current_status: ResultStatus::Supported,
                    baseline_status: ResultStatus::Supported,
                    current_decode_tps: Some(20.0),
                    baseline_decode_tps: Some(18.0),
                    decode_delta_pct: Some(11.1),
                    current_prefill_tps: Some(80.0),
                    baseline_prefill_tps: Some(75.0),
                    prefill_delta_pct: Some(6.7),
                    ttft_delta_pct: Some(-5.0),
                    rss_delta_pct: Some(0.0),
                    current_accuracy_pct: Some(50.0),
                    baseline_accuracy_pct: Some(40.0),
                    accuracy_delta_pp: Some(10.0),
                    transition: ComparisonTransition::Improved,
                },
                ModelRegressionDelta {
                    model_id: "llama3.2:1b".to_string(),
                    display_name: "Llama-3.2-1B".to_string(),
                    runtime_id: "rt-a".to_string(),
                    profile_id: "x100".to_string(),
                    current_status: ResultStatus::Supported,
                    baseline_status: ResultStatus::Supported,
                    current_decode_tps: Some(10.0),
                    baseline_decode_tps: Some(10.0),
                    decode_delta_pct: Some(0.0),
                    current_prefill_tps: Some(40.0),
                    baseline_prefill_tps: Some(40.0),
                    prefill_delta_pct: Some(0.0),
                    ttft_delta_pct: Some(0.0),
                    rss_delta_pct: Some(0.0),
                    current_accuracy_pct: Some(40.0),
                    baseline_accuracy_pct: Some(40.0),
                    accuracy_delta_pp: Some(0.0),
                    transition: ComparisonTransition::Stable,
                },
            ],
            ..BatchComparison::default()
        };
        let mut multi_filter = FilterState::default();
        multi_filter.selected_runtimes.insert("rt-a".to_string());
        multi_filter.selected_runtimes.insert("rt-b".to_string());
        let sorted_deltas = filter_comparison(&cmp, &multi_filter);
        assert_eq!(sorted_deltas.len(), 2);
        assert_eq!(sorted_deltas[0].model_id, "llama3.2:1b");
        assert_eq!(sorted_deltas[1].model_id, "qwen3:0.6b");
    }

    fn sample_progress_matrix() -> BatchProgressReport {
        BatchProgressReport {
            schema_version: "1.0.0".to_string(),
            batch_id: "2026-12".to_string(),
            state: BatchLifecycleState::Running,
            started_at_utc: "2026-12-05T00:00:00Z".to_string(),
            updated_at_utc: "2026-12-05T00:01:00Z".to_string(),
            total_cells: 4,
            pending_cells: 1,
            processing_cells: 1,
            finished_cells: 2,
            columns: vec![
                RuntimeColumnProgress {
                    runtime_id: "rt-a".to_string(),
                    runtime_display_name: "Runtime A".to_string(),
                    profile_id: "x100".to_string(),
                    profile_display_name: "X100".to_string(),
                    status: CellProgressStatus::Finished,
                    active_phase: None,
                    active_model_id: None,
                },
                RuntimeColumnProgress {
                    runtime_id: "rt-b".to_string(),
                    runtime_display_name: "Runtime B".to_string(),
                    profile_id: "a100".to_string(),
                    profile_display_name: "A100".to_string(),
                    status: CellProgressStatus::Processing,
                    active_phase: Some("execute".to_string()),
                    active_model_id: Some("qwen3:0.6b".to_string()),
                },
            ],
            rows: vec![
                ProgressModelRow {
                    model_id: "llama3.2:1b".to_string(),
                    display_name: "Llama-3.2-1B".to_string(),
                    wave: 1,
                    family: "Llama".to_string(),
                    quantization: "Q4_K_M".to_string(),
                    size_gib: 0.8,
                    cells: vec![
                        ProgressCell {
                            runtime_id: "rt-a".to_string(),
                            profile_id: "x100".to_string(),
                            status: CellProgressStatus::Finished,
                            result_status: Some(ResultStatus::Supported),
                            updated_at_utc: None,
                        },
                        ProgressCell {
                            runtime_id: "rt-b".to_string(),
                            profile_id: "a100".to_string(),
                            status: CellProgressStatus::Pending,
                            result_status: None,
                            updated_at_utc: None,
                        },
                    ],
                },
                ProgressModelRow {
                    model_id: "qwen3:0.6b".to_string(),
                    display_name: "Qwen3-0.6B".to_string(),
                    wave: 1,
                    family: "Qwen".to_string(),
                    quantization: "Q4_K_M".to_string(),
                    size_gib: 0.5,
                    cells: vec![
                        ProgressCell {
                            runtime_id: "rt-a".to_string(),
                            profile_id: "x100".to_string(),
                            status: CellProgressStatus::Finished,
                            result_status: Some(ResultStatus::Supported),
                            updated_at_utc: None,
                        },
                        ProgressCell {
                            runtime_id: "rt-b".to_string(),
                            profile_id: "a100".to_string(),
                            status: CellProgressStatus::Processing,
                            result_status: None,
                            updated_at_utc: None,
                        },
                    ],
                },
            ],
        }
    }

    #[test]
    fn progress_matrix_filtering_and_badges_work_under_miri() {
        assert_eq!(
            progress_badge(CellProgressStatus::Pending),
            ("pending", "pending")
        );
        assert_eq!(
            progress_badge(CellProgressStatus::Processing),
            ("processing", "processing")
        );
        assert_eq!(
            progress_badge(CellProgressStatus::Finished),
            ("finished", "finished")
        );
        assert_eq!(PortalTab::from_query_str("progress"), PortalTab::Progress);
        assert_eq!(PortalTab::Progress.as_query_str(), "progress");
        assert_eq!(PortalTab::from_query_str("accuracy"), PortalTab::Accuracy);
        assert_eq!(PortalTab::from_query_str("pillars"), PortalTab::Accuracy);
        assert_eq!(PortalTab::Accuracy.as_query_str(), "accuracy");

        let progress = sample_progress_matrix();
        let mut filter = FilterState::default();
        filter.selected_runtimes.insert("rt-a".to_string());
        filter.selected_runtimes.insert("rt-b".to_string());

        let proc_only =
            filter_progress_matrix(&progress, &filter, ProgressRowFilter::ProcessingOnly);
        assert_eq!(proc_only.columns.len(), 2);
        assert_eq!(proc_only.rows.len(), 1);
        assert_eq!(proc_only.rows[0].0.model_id, "qwen3:0.6b");

        let pend_only = filter_progress_matrix(&progress, &filter, ProgressRowFilter::PendingOnly);
        assert_eq!(pend_only.rows.len(), 1);
        assert_eq!(pend_only.rows[0].0.model_id, "llama3.2:1b");

        // When rt-b is unselected, both rows are finished across remaining column rt-a.
        filter.selected_runtimes.remove("rt-b");
        let fin_rt_a = filter_progress_matrix(&progress, &filter, ProgressRowFilter::FinishedOnly);
        assert_eq!(fin_rt_a.columns.len(), 1);
        assert_eq!(fin_rt_a.rows.len(), 2);
    }

    #[test]
    fn runtime_kpi_uses_evaluated_count_and_live_refresh_helpers_work_under_miri() {
        use mu_bench_schema::ModelEntry;

        let (rt, res_ok) = sample_runtime_and_result();
        let mut res_err = res_ok.clone();
        res_err.model_id = "m2".to_string();
        res_err.display_name = "Model 2".to_string();
        res_err.status = ResultStatus::UnsupportedArch;

        // Catalog lists 3 models, while only 2 have been evaluated so far.
        let models = ["m1", "m2", "m3"]
            .into_iter()
            .map(|id| ModelEntry {
                id: id.to_string(),
                display_name: id.to_string(),
                wave: 1,
                family: "Test".to_string(),
                architecture: "qwen2".to_string(),
                quantization: "Q4_K_M".to_string(),
                format: "GGUF".to_string(),
                size_gib: 0.5,
                active_params_b: 0.5,
                checkpoint_filename: format!("{id}.gguf"),
                upstream_hf_repo: String::new(),
                ollama_tag: None,
                source_license: "MIT".to_string(),
                modality: mu_bench_schema::ModelModality::CausalLm,
                default_n_ctx: 2048,
                prompt_tokens: vec![128],
                gen_tokens: 64,
                structural_unsupported_reason: None,
                structural_unsupported_except_runtimes: Vec::new(),
            })
            .collect();

        let report = BatchReport {
            schema_version: "1.0.0".to_string(),
            batch_id: "2026-12".to_string(),
            generated_at_utc: "2026-12-01T01:00:00Z".to_string(),
            hardware_target: HardwareTargetSummary::default(),
            runtimes: vec![rt],
            models,
            eval_suite: Vec::new(),
            results: vec![res_ok, res_err],
        };
        let mut filter = FilterState::default();
        filter
            .selected_runtimes
            .insert("llama-cpp-spacemit".to_string());
        let kpis = compute_runtime_kpis(&report, &filter);
        assert_eq!(kpis.len(), 1);
        assert_eq!(kpis[0].supported_count, 1);
        assert_eq!(kpis[0].total_count, 2);
        assert!((kpis[0].success_rate_pct - 50.0).abs() < 1e-6);

        let progress = sample_progress_matrix();
        // Same finished_cells as prev_finished, but results.json lags behind (1 < 2).
        assert!(should_refresh_results(&progress, 2, 1, 2));
        // Caught up (2 == 2) and still running -> no redundant results fetch.
        assert!(!should_refresh_results(&progress, 2, 2, 2));
        // Phase 1 initial runtime list arrived in progress.json while report.runtimes is still empty.
        assert!(should_refresh_results(&progress, 2, 2, 0));

        let active = summarize_active_execution(&progress).expect("active summary");
        assert!(active.contains("execute qwen3:0.6b"));
        assert!(active.contains("Runtime B (A100)"));
    }

    #[test]
    fn eval_review_rows_and_challenge_url_work_under_miri() {
        let (rt, mut res) = sample_runtime_and_result();
        assert!(!has_eval_outputs(&res));

        res.verification.as_mut().unwrap().items = vec![
            EvalItemVerdict {
                id: "mmlu_pro_stem_001".to_string(),
                output: "Option (D)".to_string(),
                passed: true,
            },
            EvalItemVerdict {
                id: "ifeval_inst_001".to_string(),
                output: "Vector.".to_string(),
                passed: false,
            },
        ];
        assert!(has_eval_outputs(&res));

        // 1) Fallback to embedded default_eval_suite when report.eval_suite is empty.
        let report_fallback = BatchReport {
            schema_version: "1.0.0".to_string(),
            batch_id: "2026-12".to_string(),
            generated_at_utc: "2026-12-09T00:00:00Z".to_string(),
            hardware_target: HardwareTargetSummary::default(),
            runtimes: vec![rt.clone()],
            models: Vec::new(),
            eval_suite: Vec::new(),
            results: vec![res.clone()],
        };
        let rows_fb = resolve_eval_review_rows(&report_fallback, &res);
        assert_eq!(rows_fb.len(), 2);
        assert_eq!(rows_fb[0].prompt, "RVV 8-reg group? (A)m1 (D)m8");
        assert!(rows_fb[0].passed);
        assert_eq!(rows_fb[1].expected_answer, "no_punctuation_nonempty");
        assert_eq!(rows_fb[1].output, "Vector.");
        assert!(!rows_fb[1].passed);

        // 2) Explicit batch eval_suite takes precedence over embedded defaults.
        let report_explicit = BatchReport {
            eval_suite: vec![EvalDatasetItem {
                id: "ifeval_inst_001".to_string(),
                suite: "ifeval".to_string(),
                category: "Instruction Following".to_string(),
                prompt: "Custom prompt?".to_string(),
                expected_answer: "custom_rule".to_string(),
                scoring_method: "verifiable_constraint".to_string(),
                source_license: "Apache-2.0".to_string(),
                contamination_status: "verified_clean".to_string(),
            }],
            ..report_fallback
        };
        let rows_exp = resolve_eval_review_rows(&report_explicit, &res);
        assert_eq!(rows_exp[1].prompt, "Custom prompt?");
        assert_eq!(rows_exp[1].expected_answer, "custom_rule");

        let url = build_challenge_issue_url("2026-12", &res, &rows_exp[1]);
        assert!(url.starts_with("https://github.com/LMA1980/mu-bench/issues/new?"));
        assert!(url.contains("ifeval_inst_001"));
        assert!(url.contains("rescore-batch"));
        assert!(url.contains("Vector."));
    }
}
