//! Source provenance, technical configuration, batch reports, and reproduction command synthesis.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::config::{ModelEntry, ModelModality};
use crate::metrics::{ResultStatus, StageSplitMetrics, VerificationMetrics, WorkflowTiming};

/// Exact upstream source version metadata enabling one-click community reproduction.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SourceProvenance {
    /// Public upstream repository or source archive pool URL.
    pub repo_url: String,
    /// Tracked development branch or release channel.
    pub branch: String,
    /// Full 40-char Git commit SHA or verified archive SHA-256/version identifier.
    pub commit_sha: String,
    /// Short human-readable commit/version tag.
    pub short_sha: String,
    /// Author/committer UTC timestamp (`RFC 3339`).
    pub commit_timestamp_utc: String,
    /// Direct browsable tree/commit URL.
    pub tree_url: String,
    /// Direct downloadable source archive URL (`.tar.gz` or `.tar.xz`).
    pub archive_url: String,
    /// Optional companion crate/submodule pinned commit SHAs.
    #[serde(default)]
    pub companion_commits: BTreeMap<String, String>,
    /// Optional relative path within the batch directory to an exported lockfile (`Cargo.lock`).
    #[serde(default)]
    pub lockfile_rel_path: Option<String>,
    /// Optional list of patches applied on top of upstream source.
    #[serde(default)]
    pub patches_applied: Vec<String>,
}

/// Sanitized technical execution configuration (zero hostnames, IPs, or machine paths).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct TechnicalConfig {
    /// `SoC` architecture descriptor (e.g. `SpacemiT K3 (riscv64)`).
    pub soc: String,
    /// ISA profile (`RVA23 + RVV 1.0`).
    pub isa_profile: String,
    /// Sanitized kernel release (`6.18.3-generic`).
    pub kernel_release: String,
    /// Target CPU cluster (`X100`, `A100`, `X100+A100`).
    pub cpu_cluster: String,
    /// Hexadecimal CPU affinity mask (`0x00FF`, `0xFF00`, `0xFFFF`).
    pub cpu_affinity_mask: String,
    /// Active worker threads.
    pub threads: u32,
    /// Hardware vector length in bits.
    pub vlen_bits: u32,
    /// Whether matrix acceleration (`IME`/`IME2`) is enabled.
    pub ime_matrix: bool,
    /// Compiler/toolchain version banner.
    pub compiler_toolchain: String,
    /// Sanitized compile flags.
    #[serde(default)]
    pub compile_flags: Vec<String>,
    /// Sanitized runtime execution flags.
    #[serde(default)]
    pub runtime_flags: Vec<String>,
    /// Context length (`n_ctx`).
    pub n_ctx: u32,
    /// Sampling temperature (`0.0` greedy).
    pub temperature: f64,
    /// Bounded `RLIMIT_MEMLOCK` ceiling in MiB (`28672` for 28 GiB).
    pub memlock_ceiling_mib: u32,
}

/// Build and provenance record for one `(runtime_id, profile_id)` in a batch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuntimeBuildRecord {
    /// Runtime identifier.
    pub runtime_id: String,
    /// Display name.
    pub display_name: String,
    /// Profile identifier.
    pub profile_id: String,
    /// Profile display name.
    pub profile_display_name: String,
    /// License identifier.
    pub license: String,
    /// Build outcome (`Supported` when built & ready, `BuildFailed` on compile failure).
    pub status: ResultStatus,
    /// Exact source provenance.
    pub provenance: SourceProvenance,
    /// Sanitized technical config.
    pub technical_config: TechnicalConfig,
    /// Aggregated build + runtime workflow timing for this runtime/profile.
    pub timing: WorkflowTiming,
    /// Optional sanitized build diagnostic excerpt on failure.
    #[serde(default)]
    pub build_log_excerpt: Option<String>,
}

/// Individual `(model, runtime, profile)` benchmark measurement record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuntimeModelResult {
    /// Model ID from `config/models.toml`.
    pub model_id: String,
    /// Model display name.
    pub display_name: String,
    /// Wave (`1..=8`).
    pub wave: u8,
    /// Optional model workload modality (resolved via `models` catalog for legacy batches).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modality: Option<ModelModality>,
    /// Model family.
    pub family: String,
    /// Model architecture.
    pub architecture: String,
    /// Quantization format.
    pub quantization: String,
    /// Weight size in GiB.
    pub size_gib: f64,
    /// Runtime ID.
    pub runtime_id: String,
    /// Profile ID.
    pub profile_id: String,
    /// Execution status.
    pub status: ResultStatus,
    /// Optional sanitized refusal/error diagnostic.
    #[serde(default)]
    pub diagnostic: Option<String>,
    /// Stage-split metrics (`Some(...)` when `status == Supported`).
    #[serde(default)]
    pub stages: Option<StageSplitMetrics>,
    /// Verification metrics.
    #[serde(default)]
    pub verification: Option<VerificationMetrics>,
    /// Timing for this specific model run (separates build overhead from runtime-only duration).
    pub run_timing: WorkflowTiming,
}

impl RuntimeModelResult {
    /// Resolve this row's [`ModelModality`], falling back to the catalog snapshot in `report`.
    #[must_use]
    pub fn resolved_modality(&self, report: &BatchReport) -> ModelModality {
        self.modality.unwrap_or_else(|| {
            report
                .models
                .iter()
                .find(|m| m.id == self.model_id)
                .map_or(ModelModality::CausalLm, |m| m.modality)
        })
    }
}

/// Sanitized hardware platform summary (generic `SoC` description, zero hostname).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct HardwareTargetSummary {
    /// Target architecture (`riscv64`).
    pub arch: String,
    /// `SoC` name (`SpacemiT Key Stone K3`).
    pub soc: String,
    /// Total physical RAM in GiB (`32`).
    pub total_ram_gib: u32,
    /// Bounded memlock ceiling in GiB (`28`).
    pub memlock_ceiling_gib: u32,
    /// Kernel version string (`6.18.3-generic`).
    pub kernel_release: String,
    /// Generic cluster summary.
    pub cluster_topology: String,
}

/// Complete sanitized monthly batch report persisted as `results.json`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct BatchReport {
    /// Schema version string (`1.0.0`).
    pub schema_version: String,
    /// Batch identifier (`YYYY-MM` or `YYYY-MM-DD-...`).
    pub batch_id: String,
    /// UTC generation timestamp (`RFC 3339`).
    pub generated_at_utc: String,
    /// Sanitized hardware description.
    pub hardware_target: HardwareTargetSummary,
    /// Runtime build & provenance records.
    pub runtimes: Vec<RuntimeBuildRecord>,
    /// Evaluated model catalog snapshot.
    pub models: Vec<ModelEntry>,
    /// Canonical 5-pillar evaluation items (`prompt`, `expected_answer`, `scoring_method`) evaluated in this batch.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub eval_suite: Vec<crate::eval::EvalDatasetItem>,
    /// Canonical multimodal evaluation items evaluated in this batch.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modality_eval_suite: Vec<crate::eval::ModalityEvalItem>,
    /// Benchmark result matrix entries.
    pub results: Vec<RuntimeModelResult>,
}

/// Synthesize a machine-agnostic reproduction shell snippet for a runtime (and optional model).
#[must_use]
pub fn render_reproduce_commands(
    runtime: &RuntimeBuildRecord,
    model_result: Option<&RuntimeModelResult>,
) -> String {
    let mut lines = Vec::new();
    lines.push(format!(
        "# Reproduce {} ({}) @ {}",
        runtime.display_name, runtime.profile_display_name, runtime.provenance.short_sha
    ));
    if std::path::Path::new(&runtime.provenance.repo_url)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("git"))
        || runtime.provenance.repo_url.contains("github.com")
    {
        lines.push(format!(
            "git clone --branch {} {} src-{}",
            shell_quote(&runtime.provenance.branch),
            shell_quote(&runtime.provenance.repo_url),
            runtime.runtime_id
        ));
        lines.push(format!("cd src-{}", runtime.runtime_id));
        if !runtime.provenance.commit_sha.is_empty()
            && runtime.provenance.commit_sha != "unknown"
            && !runtime.provenance.commit_sha.starts_with("pkg-")
        {
            lines.push(format!(
                "git checkout {}",
                shell_quote(&runtime.provenance.commit_sha)
            ));
        }
    } else if !runtime.provenance.archive_url.is_empty() {
        lines.push(format!(
            "curl -fsSLO {}",
            shell_quote(&runtime.provenance.archive_url)
        ));
    }

    if let Some(lock_rel) = &runtime.provenance.lockfile_rel_path {
        lines.push(format!("# Pinned lockfile available in batch: {lock_rel}"));
    }

    if !runtime.technical_config.compile_flags.is_empty() {
        lines.push(format!(
            "# Build flags ({}): {}",
            runtime.technical_config.compiler_toolchain,
            runtime.technical_config.compile_flags.join(" ")
        ));
    }

    if let Some(res) = model_result {
        let flags = if runtime.technical_config.runtime_flags.is_empty() {
            String::new()
        } else {
            format!(" {}", runtime.technical_config.runtime_flags.join(" "))
        };
        lines.push(format!(
            "# Evaluate {} ({}) with threads={} mask={}{}",
            res.display_name,
            res.quantization,
            runtime.technical_config.threads,
            runtime.technical_config.cpu_affinity_mask,
            flags
        ));
    }

    lines.join("\n")
}

fn shell_quote(raw: &str) -> String {
    if raw
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'/' | b':' | b'@'))
    {
        raw.to_string()
    } else {
        format!("'{}'", raw.replace('\'', "'\\''"))
    }
}
