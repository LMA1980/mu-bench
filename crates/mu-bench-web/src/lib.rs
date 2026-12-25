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
        LoadStageMetrics, ModalityPipelineMetrics, ModelEntry, ModelModality, ModelRegressionDelta,
        PrefillStageMetrics, ProgressCell, ProgressModelRow, ResultStatus, ReviewArtifactKind,
        ReviewArtifactRef, RuntimeBuildRecord, RuntimeColumnProgress, RuntimeModelResult,
        SourceProvenance, StageSplitMetrics, StatSummary, TechnicalConfig, ThroughputUnit,
        VerificationMetrics, WorkflowTiming,
    };

    use crate::view_model::{
        PortalTab, ProgressRowFilter, artifact_data_url, bar_pct, build_challenge_issue_url,
        clamp_split_pct, collect_qoe_badges, compute_batch_overview, compute_capability_matrix,
        compute_runtime_kpis, filter_comparison, filter_progress_matrix, format_dfm_badge,
        format_duration_ms, format_pillar_summary, format_pipeline_sub_stages,
        format_primary_throughput, format_stl_diff_summary, format_z_slice_label, has_eval_outputs,
        progress_badge, project_3d_points_svg, resolve_eval_review_rows, should_refresh_results,
        status_badge, summarize_active_execution,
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
            modality: None,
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
                    ..Default::default()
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
                modality_pipeline: None,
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
            modality_eval_suite: Vec::new(),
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
                modality: ModelModality::CausalLm,
                default_n_ctx: 2048,
                prompt_tokens: vec![128],
                gen_tokens: 64,
                structural_unsupported_reason: None,
                structural_unsupported_except_runtimes: Vec::new(),
                workload: None,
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
            modality_eval_suite: Vec::new(),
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
                ..EvalItemVerdict::default()
            },
            EvalItemVerdict {
                id: "ifeval_inst_001".to_string(),
                output: "Vector.".to_string(),
                passed: false,
                ..EvalItemVerdict::default()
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
            modality_eval_suite: Vec::new(),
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

    fn sample_svg_batch_report() -> (BatchReport, RuntimeModelResult) {
        let (rt, mut res_svg) = sample_runtime_and_result();
        res_svg.model_id = "starvector-1b".to_string();
        res_svg.display_name = "StarVector-1B".to_string();
        res_svg.modality = Some(ModelModality::TextToGraphicVector);
        res_svg.stages.as_mut().unwrap().modality_pipeline = Some(ModalityPipelineMetrics {
            primary_unit: ThroughputUnit::StepsPerSec,
            primary_throughput: StatSummary::from_samples(&[2.5]),
            conditioning_encode_ms: Some(120.0),
            iterative_solve_ms: Some(800.0),
            synthesis_decode_ms: Some(45.0),
            postprocess_sanitize_ms: Some(3.0),
            speculative_accept_rate: Some(0.75),
            speculative_speedup_x: Some(1.6),
        });
        res_svg.verification.as_mut().unwrap().items = vec![EvalItemVerdict {
            id: "svg_icon_001".to_string(),
            output: "<svg><rect/></svg>".to_string(),
            passed: true,
            modality: Some(ModelModality::TextToGraphicVector),
            metric_name: Some("svg_safe".to_string()),
            metric_value: Some(1.0),
            threshold: Some(1.0),
            artifacts: vec![ReviewArtifactRef {
                kind: ReviewArtifactKind::Svg,
                rel_path: "artifacts/rt/svg_icon_001.svg".to_string(),
                mime_type: "image/svg+xml".to_string(),
                sha256: "deadbeef01234567".to_string(),
                byte_len: 128,
                caption: Some("Vector icon".to_string()),
                boxes: Vec::new(),
                preview_points_3d: Vec::new(),
                ..ReviewArtifactRef::default()
            }],
        }];
        let mut res_3d = res_svg.clone();
        res_3d.model_id = "triposr".to_string();
        res_3d.display_name = "TripoSR".to_string();
        res_3d.modality = Some(ModelModality::Geometry3d);
        res_3d.status = ResultStatus::UnsupportedModality;
        let report = BatchReport {
            schema_version: "1.0.0".to_string(),
            batch_id: "2026-12".to_string(),
            generated_at_utc: "2026-12-19T00:00:00Z".to_string(),
            hardware_target: HardwareTargetSummary::default(),
            runtimes: vec![rt],
            models: Vec::new(),
            eval_suite: Vec::new(),
            modality_eval_suite: Vec::new(),
            results: vec![res_svg.clone(), res_3d],
        };
        (report, res_svg)
    }

    #[test]
    fn multimodal_capability_matrix_and_pipeline_formatting_work_under_miri() {
        assert_eq!(
            PortalTab::from_query_str("capabilities"),
            PortalTab::Capabilities
        );
        assert_eq!(PortalTab::from_query_str("matrix"), PortalTab::Capabilities);
        assert_eq!(PortalTab::Capabilities.as_query_str(), "capabilities");
        assert_eq!(
            status_badge(ResultStatus::UnsupportedModality),
            ("UNSUPPORTED MODALITY", "warn")
        );

        let (report, res_svg) = sample_svg_batch_report();
        let mut filter = FilterState::default();
        filter
            .selected_runtimes
            .insert("llama-cpp-spacemit".to_string());

        let matrix = compute_capability_matrix(&report, &filter);
        assert_eq!(matrix.columns.len(), 1);
        assert_eq!(matrix.rows.len(), 2);
        let svg_row = matrix
            .rows
            .iter()
            .find(|r| r.modality == ModelModality::TextToGraphicVector)
            .expect("svg row");
        assert_eq!(svg_row.cells[0].supported_count, 1);
        assert_eq!(svg_row.cells[0].evaluated_count, 1);
        assert_eq!(svg_row.cells[0].median_primary_throughput, Some(2.5));

        let (tp_val, tp_unit) =
            format_primary_throughput(&res_svg, ModelModality::TextToGraphicVector)
                .expect("primary tp");
        assert!(tp_val.starts_with("2.50"));
        assert_eq!(tp_unit, "steps/s");

        let sub = format_pipeline_sub_stages(
            res_svg
                .stages
                .as_ref()
                .unwrap()
                .modality_pipeline
                .as_ref()
                .unwrap(),
        )
        .expect("sub stages");
        assert!(sub.contains("Enc 120.0ms"));
        assert!(sub.contains("MTP 75%"));

        let rows = resolve_eval_review_rows(&report, &res_svg);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].modality, Some(ModelModality::TextToGraphicVector));
        assert!(
            rows[0]
                .metric_summary
                .as_deref()
                .unwrap()
                .contains("svg_safe")
        );
        let challenge = build_challenge_issue_url("2026-12", &res_svg, &rows[0]);
        assert!(challenge.contains("deadbeef01234567"));
        assert!(challenge.contains("text_to_graphic_vector"));
    }

    #[test]
    fn artifact_urls_and_3d_projection_work_under_miri() {
        assert_eq!(
            artifact_data_url("2026-12", "artifacts/rt/sample.svg"),
            Some("/data/batches/2026-12/artifacts/rt/sample.svg".to_string())
        );
        assert_eq!(
            artifact_data_url("2026-12", "artifacts/../secret.svg"),
            None
        );
        assert_eq!(artifact_data_url("../evil", "artifacts/a.svg"), None);

        let pts = vec![[-1.0, -1.0, -1.0], [1.0, 2.0, 1.0], [0.0, 0.5, -0.5]];
        for mode in ["iso", "front", "top", "right"] {
            let proj = project_3d_points_svg(&pts, mode);
            assert_eq!(proj.len(), 3);
            for (u, v) in proj {
                assert!((-88.1..=88.1).contains(&u));
                assert!((-88.1..=88.1).contains(&v));
            }
        }
    }

    #[test]
    fn qoe_badges_and_cad_diff_view_helpers_work_under_miri() {
        let (report, res_svg) = sample_svg_batch_report();
        let mut filter = FilterState::default();
        filter
            .selected_runtimes
            .insert("llama-cpp-spacemit".to_string());
        let badges = collect_qoe_badges(&report, &filter, ModelModality::TextToGraphicVector);
        assert_eq!(badges.len(), 1);
        assert_eq!(badges[0].label, "svg_safe 1/1");
        assert!(badges[0].passed);

        assert!((clamp_split_pct(-10.0) - 0.0).abs() < 1e-9);
        assert!((clamp_split_pct(142.0) - 100.0).abs() < 1e-9);
        assert!((clamp_split_pct(f64::NAN) - 50.0).abs() < 1e-9);

        let cad_art = ReviewArtifactRef {
            kind: ReviewArtifactKind::CadStlDiff,
            rel_path: "artifacts/cad/rev_a.stl".to_string(),
            compare_rel_path: Some("artifacts/cad/rev_b.stl".to_string()),
            dfm_passed: Some(true),
            dfm_warnings: Some(0),
            stl_added_pct: Some(4.25),
            stl_removed_pct: Some(1.50),
            z_slice_heights_mm: vec![0.2, 2.0, 6.4],
            ..ReviewArtifactRef::default()
        };
        let (lbl, cls, warn) = format_dfm_badge(&cad_art).expect("dfm badge");
        assert_eq!((lbl, cls, warn.as_str()), ("DFM PASS", "ok", "0 warnings"));
        assert_eq!(
            format_stl_diff_summary(&cad_art),
            ("+4.25%".to_string(), "-1.50%".to_string())
        );
        assert_eq!(format_z_slice_label(6.4), "z=6.4mm");

        // Embedded QoE / CAD / specialized fallback metadata resolves cleanly.
        let mut cad_res = res_svg;
        cad_res.modality = Some(ModelModality::Geometry3d);
        cad_res.verification.as_mut().unwrap().items = vec![EvalItemVerdict {
            id: "cad_rack_ear_wall_001".to_string(),
            output: "wall ok".to_string(),
            passed: true,
            modality: Some(ModelModality::Geometry3d),
            metric_name: Some("min_wall_mm".to_string()),
            metric_value: Some(2.0),
            threshold: Some(1.6),
            artifacts: vec![cad_art],
        }];
        let mut rep2 = report;
        rep2.results = vec![cad_res.clone()];
        let rows = resolve_eval_review_rows(&rep2, &cad_res);
        assert_eq!(rows.len(), 1);
        assert!(rows[0].prompt.contains("1U rack-mount ear"));
        assert!(rows[0].expected_answer.contains("1.6000"));
    }
}
