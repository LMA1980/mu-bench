//! Deterministic importer converting prior 5-way markdown reports into sanitized `BatchReport` JSON.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use mu_bench_schema::{
    BatchReport, ComputeStageMetrics, DecodeStageMetrics, HardwareTargetSummary, LoadStageMetrics,
    ModelCatalog, PrefillStageMetrics, ResultStatus, RuntimeBuildRecord, RuntimeModelResult,
    RuntimeRegistry, SourceProvenance, StageSplitMetrics, StatSummary, TechnicalConfig,
    VerificationMetrics, WorkflowTiming,
};

#[derive(Default)]
struct ParsedPerf {
    load_s: f64,
    ttft_mean: f64,
    ttft_std: f64,
    pref_mean: f64,
    pref_std: f64,
    dec_mean: f64,
    dec_std: f64,
    rss_gib: f64,
}

#[derive(Default)]
struct ParsedCap {
    composite: f64,
    mmlu: f64,
    gsm8k: f64,
    humaneval: f64,
    ifeval: f64,
    truthfulqa: f64,
}

/// Parse `benchmarks.md` (`lma1980.github.io/model-runner/benchmarks.md`) into a [`BatchReport`].
///
/// # Errors
/// Returns an error if the file cannot be read.
#[allow(clippy::too_many_lines)]
pub fn parse_benchmarks_markdown(
    md_path: &Path,
    batch_id: &str,
    registry: &RuntimeRegistry,
    catalog: &ModelCatalog,
) -> Result<BatchReport> {
    let text = fs::read_to_string(md_path)
        .with_context(|| format!("failed reading markdown file {}", md_path.display()))?;

    let mut perf_map: HashMap<(String, String), ParsedPerf> = HashMap::new();
    let mut cap_map: HashMap<(String, String), ParsedCap> = HashMap::new();
    let mut refusal_map: HashMap<(String, String), (ResultStatus, String)> = HashMap::new();

    for line in text.lines() {
        if !line.starts_with("| **") {
            continue;
        }
        let cols: Vec<&str> = line.split('|').map(str::trim).collect();
        if cols.len() < 6 {
            continue;
        }
        let model_raw = extract_bold_name(cols[1]);
        let rt_id = map_markdown_runtime(cols[2]);
        if model_raw.is_empty() || rt_id.is_empty() {
            continue;
        }

        // Section 3: 8-col telemetry table (cols[1..=8])
        if cols.len() >= 9 && clean_md(cols[4]).ends_with('s') && cols[8].contains("GiB") {
            let load_s = parse_num(cols[4]);
            let (ttft_m, ttft_s) = parse_mean_std(cols[5]);
            let (pref_m, pref_s) = parse_mean_std(cols[6]);
            let (dec_m, dec_s) = parse_mean_std(cols[7]);
            let rss_gib = parse_num(cols[8]);
            perf_map.insert(
                (model_raw, rt_id),
                ParsedPerf {
                    load_s,
                    ttft_mean: ttft_m,
                    ttft_std: ttft_s,
                    pref_mean: pref_m,
                    pref_std: pref_s,
                    dec_mean: dec_m,
                    dec_std: dec_s,
                    rss_gib,
                },
            );
            continue;
        }

        // Section 4: 8-col capability table (cols[3..=8] all end with %)
        if cols.len() >= 9 && cols[3].contains('%') && cols[8].contains('%') {
            cap_map.insert(
                (model_raw, rt_id),
                ParsedCap {
                    composite: parse_num(cols[3]),
                    mmlu: parse_num(cols[4]),
                    gsm8k: parse_num(cols[5]),
                    humaneval: parse_num(cols[6]),
                    ifeval: parse_num(cols[7]),
                    truthfulqa: parse_num(cols[8]),
                },
            );
            continue;
        }

        // Section 5: 5-col refusal table
        if cols.len() >= 6
            && (cols[3].contains("Unsupported")
                || cols[3].contains("Refused")
                || cols[3].contains("Memlock")
                || cols[3].contains("CapabilityMismatch")
                || cols[3].contains("Not Yet")
                || cols[3].contains("Runtime Error"))
        {
            let status = classify_refusal(cols[3]);
            let diag = clean_md(cols[5]);
            refusal_map.insert((model_raw, rt_id), (status, diag));
        }
    }

    let historical_runtimes = build_historical_runtimes(registry);
    let mut results = Vec::new();

    for model in &catalog.models {
        let lookup_name = clean_md(&model.display_name);
        for rt in &historical_runtimes {
            let key = (lookup_name.clone(), rt.runtime_id.clone());
            if let Some(perf) = perf_map.get(&key) {
                let cap = cap_map.get(&key);
                let load_ms = perf.load_s * 1000.0;
                let rss_mib = perf.rss_gib * 1024.0;
                let pref_ms = if perf.pref_mean > 0.0 {
                    1000.0 * 128.0 / perf.pref_mean
                } else {
                    perf.ttft_mean
                };
                let dec_ms = if perf.dec_mean > 0.0 {
                    1000.0 * 64.0 / perf.dec_mean
                } else {
                    0.0
                };
                let tpot = if perf.dec_mean > 0.0 {
                    1000.0 / perf.dec_mean
                } else {
                    0.0
                };
                let stages = StageSplitMetrics {
                    load: LoadStageMetrics {
                        load_ms: StatSummary::from_mean_std(load_ms, 0.0, 3),
                        repack_ms: None,
                        weights_mib: model.size_gib * 1024.0,
                        peak_rss_mib: rss_mib,
                        ..Default::default()
                    },
                    prefill: PrefillStageMetrics {
                        prompt_tokens: 128,
                        ttft_ms: StatSummary::from_mean_std(perf.ttft_mean, perf.ttft_std, 3),
                        prefill_ms: StatSummary::from_mean_std(pref_ms, 0.0, 3),
                        prefill_tok_per_s: StatSummary::from_mean_std(
                            perf.pref_mean,
                            perf.pref_std,
                            3,
                        ),
                    },
                    compute: ComputeStageMetrics::derive(
                        model.size_gib,
                        model.active_params_b,
                        perf.pref_mean,
                        perf.dec_mean,
                    ),
                    decode: DecodeStageMetrics {
                        generated_tokens: 64,
                        decode_ms: StatSummary::from_mean_std(dec_ms, 0.0, 3),
                        tpot_ms: StatSummary::from_mean_std(tpot, 0.0, 3),
                        decode_tok_per_s: StatSummary::from_mean_std(
                            perf.dec_mean,
                            perf.dec_std,
                            3,
                        ),
                    },
                    modality_pipeline: None,
                };
                let verification = cap.map(|c| {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let passed = ((c.composite / 100.0) * 25.0).round().clamp(0.0, 25.0) as u32;
                    VerificationMetrics {
                        repeats: 3,
                        deterministic: true,
                        greedy_token_digest: None,
                        capability_score_pct: Some(c.composite),
                        mmlu_pro_pct: Some(c.mmlu),
                        gsm8k_pct: Some(c.gsm8k),
                        humaneval_pct: Some(c.humaneval),
                        ifeval_pct: Some(c.ifeval),
                        truthfulqa_pct: Some(c.truthfulqa),
                        eval_items_passed: Some(passed),
                        eval_items_total: Some(25),
                        items: Vec::new(),
                    }
                });
                results.push(RuntimeModelResult {
                    model_id: model.id.clone(),
                    display_name: model.display_name.clone(),
                    wave: model.wave,
                    modality: Some(model.modality),
                    family: model.family.clone(),
                    architecture: model.architecture.clone(),
                    quantization: model.quantization.clone(),
                    size_gib: model.size_gib,
                    runtime_id: rt.runtime_id.clone(),
                    profile_id: rt.profile_id.clone(),
                    status: ResultStatus::Supported,
                    diagnostic: None,
                    stages: Some(stages),
                    verification,
                    run_timing: WorkflowTiming::default(),
                });
            } else if model.is_structurally_unsupported_for(&rt.runtime_id)
                && let Some(reason) = &model.structural_unsupported_reason
            {
                let status = if reason.contains("Memlock") || reason.contains("memlock") {
                    ResultStatus::MemlockExceeded
                } else {
                    ResultStatus::UnsupportedArch
                };
                results.push(RuntimeModelResult {
                    model_id: model.id.clone(),
                    display_name: model.display_name.clone(),
                    wave: model.wave,
                    modality: Some(model.modality),
                    family: model.family.clone(),
                    architecture: model.architecture.clone(),
                    quantization: model.quantization.clone(),
                    size_gib: model.size_gib,
                    runtime_id: rt.runtime_id.clone(),
                    profile_id: rt.profile_id.clone(),
                    status,
                    diagnostic: Some(reason.clone()),
                    stages: None,
                    verification: None,
                    run_timing: WorkflowTiming::default(),
                });
            } else if let Some((status, diag)) = refusal_map.get(&key) {
                results.push(RuntimeModelResult {
                    model_id: model.id.clone(),
                    display_name: model.display_name.clone(),
                    wave: model.wave,
                    modality: Some(model.modality),
                    family: model.family.clone(),
                    architecture: model.architecture.clone(),
                    quantization: model.quantization.clone(),
                    size_gib: model.size_gib,
                    runtime_id: rt.runtime_id.clone(),
                    profile_id: rt.profile_id.clone(),
                    status: *status,
                    diagnostic: Some(diag.clone()),
                    stages: None,
                    verification: None,
                    run_timing: WorkflowTiming::default(),
                });
            }
        }
    }

    Ok(BatchReport {
        schema_version: "1.0.0".to_string(),
        batch_id: batch_id.to_string(),
        generated_at_utc: "2026-11-14T10:48:00Z".to_string(),
        hardware_target: HardwareTargetSummary {
            arch: "riscv64".to_string(),
            soc: "SpacemiT Key Stone K3".to_string(),
            total_ram_gib: 32,
            memlock_ceiling_gib: 28,
            kernel_release: "6.18.3-generic".to_string(),
            cluster_topology: "8x X100 (VLEN=256) + 8x A100 (VLEN=1024, XSMTVDotII)".to_string(),
        },
        runtimes: historical_runtimes,
        models: catalog.models.clone(),
        modality_eval_suite: Vec::new(),
        eval_suite: Vec::new(),
        results,
    })
}

fn build_historical_runtimes(registry: &RuntimeRegistry) -> Vec<RuntimeBuildRecord> {
    let pins: BTreeMap<&str, (&str, &str, &str)> = BTreeMap::from([
        (
            "ollama-spacemit",
            ("0.0.13", "pkg-0.0.13", "2025-12-25T22:51:06Z"),
        ),
        (
            "ollama-upstream",
            ("8a89b76c", "8a89b76c", "2026-11-10T00:00:00Z"),
        ),
        (
            "llama-cpp-spacemit",
            ("23b0202a1", "23b0202a1", "2026-10-10T00:00:00Z"),
        ),
        (
            "llama-cpp-upstream",
            ("aa75ff323", "aa75ff323", "2026-11-10T00:00:00Z"),
        ),
        (
            "jero-engine",
            ("b6f8642", "b6f8642", "2026-11-14T00:00:00Z"),
        ),
    ]);

    let mut out = Vec::new();
    for rt in &registry.runtimes {
        let Some((sha, short_sha, ts)) = pins.get(rt.id.as_str()) else {
            continue;
        };
        let profile = &rt.profiles[0];
        let clean_repo = rt.repo_url.trim_end_matches(".git");
        let tree_url = if rt.repo_url.contains("github.com") {
            format!("{clean_repo}/tree/{sha}")
        } else {
            rt.repo_url.clone()
        };
        let archive_url = if rt.repo_url.contains("github.com") {
            format!("{clean_repo}/archive/{sha}.tar.gz")
        } else {
            format!("{clean_repo}spacemit-ollama-toolkit_0.0.13.tar.xz")
        };
        out.push(RuntimeBuildRecord {
            runtime_id: rt.id.clone(),
            display_name: rt.display_name.clone(),
            profile_id: profile.id.clone(),
            profile_display_name: profile.display_name.clone(),
            license: rt.license.clone(),
            status: ResultStatus::Supported,
            provenance: SourceProvenance {
                repo_url: rt.repo_url.clone(),
                branch: rt.branch.clone(),
                commit_sha: (*sha).to_string(),
                short_sha: (*short_sha).to_string(),
                commit_timestamp_utc: (*ts).to_string(),
                tree_url,
                archive_url,
                companion_commits: BTreeMap::new(),
                lockfile_rel_path: None,
                patches_applied: Vec::new(),
            },
            technical_config: TechnicalConfig {
                soc: "SpacemiT K3 (riscv64)".to_string(),
                isa_profile: "RVA23 + RVV 1.0".to_string(),
                kernel_release: "6.18.3-generic".to_string(),
                cpu_cluster: profile.cpu_cluster.clone(),
                cpu_affinity_mask: profile.cpu_affinity_mask.clone(),
                threads: profile.threads,
                vlen_bits: profile.vlen_bits,
                ime_matrix: profile.ime_matrix,
                compiler_toolchain: rt.compiler_toolchain.clone(),
                compile_flags: rt.compile_flags.clone(),
                runtime_flags: profile.runtime_flags.clone(),
                n_ctx: 2048,
                temperature: 0.0,
                memlock_ceiling_mib: 28672,
            },
            timing: WorkflowTiming::default(),
            build_log_excerpt: None,
        });
    }
    out
}

fn extract_bold_name(cell: &str) -> String {
    let mut s = cell.trim();
    if let Some(start) = s.find("**") {
        let rest = &s[start + 2..];
        if let Some(end) = rest.find("**") {
            s = &rest[..end];
        }
    }
    clean_md(s)
}

fn clean_md(raw: &str) -> String {
    raw.replace(['`', '*'], "").trim().to_string()
}

fn map_markdown_runtime(cell: &str) -> String {
    let lower = cell.to_ascii_lowercase();
    if lower.contains("ollama") && lower.contains("spacemit") {
        "ollama-spacemit".to_string()
    } else if lower.contains("ollama") && lower.contains("git") {
        "ollama-upstream".to_string()
    } else if lower.contains("llama.cpp") && lower.contains("spacemit") {
        "llama-cpp-spacemit".to_string()
    } else if lower.contains("llama.cpp") && lower.contains("git") {
        "llama-cpp-upstream".to_string()
    } else if lower.contains("jero-engine") {
        "jero-engine".to_string()
    } else {
        String::new()
    }
}

fn parse_num(raw: &str) -> f64 {
    let cleaned: String = raw
        .chars()
        .filter(|c| c.is_ascii_digit() || *c == '.' || *c == '-')
        .collect();
    cleaned.parse::<f64>().unwrap_or(0.0)
}

fn parse_mean_std(raw: &str) -> (f64, f64) {
    let cleaned = clean_md(raw);
    if let Some((a, b)) = cleaned.split_once('±') {
        (parse_num(a), parse_num(b))
    } else {
        (parse_num(&cleaned), 0.0)
    }
}

fn classify_refusal(status_col: &str) -> ResultStatus {
    let lower = status_col.to_ascii_lowercase();
    if lower.contains("memlock") {
        ResultStatus::MemlockExceeded
    } else if lower.contains("quant") {
        ResultStatus::UnsupportedQuant
    } else if lower.contains("architecture")
        || lower.contains("not yet")
        || lower.contains("capability")
    {
        ResultStatus::UnsupportedArch
    } else {
        ResultStatus::RuntimeError
    }
}
