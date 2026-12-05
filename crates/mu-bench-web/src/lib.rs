//! Interactive Leptos CSR WebAssembly portal for `mu-bench`.

pub mod view_model;

#[cfg(target_arch = "wasm32")]
pub mod app;

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use mu_bench_schema::{
        BatchIndex, BatchReport, BatchSummary, ComputeStageMetrics, DecodeStageMetrics,
        FilterState, HardwareTargetSummary, LoadStageMetrics, PrefillStageMetrics, ResultStatus,
        RuntimeBuildRecord, RuntimeModelResult, SourceProvenance, StageSplitMetrics, StatSummary,
        TechnicalConfig, WorkflowTiming,
    };

    use crate::view_model::{bar_pct, compute_runtime_kpis, format_duration_ms, status_badge};

    #[test]
    fn kpis_and_formatting_work_under_miri() {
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
            verification: None,
            run_timing: WorkflowTiming::default(),
        };
        let report = BatchReport {
            schema_version: "1.0.0".to_string(),
            batch_id: "2026-12".to_string(),
            generated_at_utc: "2026-12-01T01:00:00Z".to_string(),
            hardware_target: HardwareTargetSummary::default(),
            runtimes: vec![rt],
            models: Vec::new(),
            results: vec![res],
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
        assert!((kpis[0].build_install_s - 60.5).abs() < 1e-6);
        assert!((kpis[0].runtime_only_s - 15.0).abs() < 1e-6);
        assert_eq!(format_duration_ms(65_000), "1.1m (65.0s)");
        assert_eq!(status_badge(ResultStatus::Supported), ("SUPPORTED", "ok"));
        assert!((bar_pct(50.0, 100.0) - 50.0).abs() < 1e-6);
    }
}
