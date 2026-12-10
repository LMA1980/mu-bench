//! Editable runtime registry (`config/runtimes.toml`) and model catalog (`config/models.toml`) schemas.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::error::SchemaError;

/// Companion repository specification for multi-repo runtimes (e.g. kernel/arch crates).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompanionRepoSpec {
    /// Crate or submodule identifier.
    pub name: String,
    /// Public Git repository URL.
    pub repo_url: String,
    /// Tracked branch name.
    pub branch: String,
}

/// Technical execution profile for a runtime (e.g. `x100-rvv`, `a100-ime`, `both-phase-split`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeProfileSpec {
    /// Profile identifier unique within the runtime.
    pub id: String,
    /// Human-readable profile description.
    pub display_name: String,
    /// Target CPU cluster (`X100`, `A100`, `X100+A100`).
    pub cpu_cluster: String,
    /// Hexadecimal CPU affinity mask (`0x00FF`, `0xFF00`, `0xFFFF`).
    pub cpu_affinity_mask: String,
    /// Worker thread count.
    pub threads: u32,
    /// Vector length in bits (`256`, `1024`).
    pub vlen_bits: u32,
    /// Whether `SpacemiT` matrix acceleration (`IME`/`IME2`) is enabled.
    pub ime_matrix: bool,
    /// Extra technical runtime flags passed to the workflow `execute` phase.
    #[serde(default)]
    pub runtime_flags: Vec<String>,
}

/// Source provenance strategy for a runtime workflow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    /// Git repository tracked by branch head.
    #[default]
    Git,
    /// Versioned upstream Debian/source archive pool.
    SourceArchivePool,
}

/// Editable runtime definition in `config/runtimes.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeEntry {
    /// Canonical runtime identifier (e.g. `jero-engine`, `llama-cpp-upstream`).
    pub id: String,
    /// Human-readable display name.
    pub display_name: String,
    /// Whether this runtime participates in scheduled runs.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Source acquisition strategy (`git` or `source_archive_pool`).
    #[serde(default)]
    pub source_kind: SourceKind,
    /// Public upstream repository or source archive pool URL.
    pub repo_url: String,
    /// Development branch or release track to pull on each run.
    pub branch: String,
    /// Relative path to the runtime workflow directory (e.g. `runtimes/jero-engine`).
    pub workflow_dir: String,
    /// SPDX license identifier.
    pub license: String,
    /// Runtime family/category (`rust-rvv-ime`, `cpp-rvv`, `cpp-ime2`, `go-llama`, `rust-candle`).
    pub category: String,
    /// Optional compiler toolchain hint (`system`, `llvm-24`, `gcc-17`, `rust`).
    #[serde(default)]
    pub compiler_toolchain: String,
    /// Sanitized compile flags recorded in technical configuration.
    #[serde(default)]
    pub compile_flags: Vec<String>,
    /// Execution profiles supported by this runtime.
    pub profiles: Vec<RuntimeProfileSpec>,
    /// Optional companion repositories tracked alongside the primary repo.
    #[serde(default)]
    pub companion_repos: Vec<CompanionRepoSpec>,
    /// Optional allow-list of quantization identifiers supported by this runtime (case-insensitive).
    /// When empty, all model quantizations are attempted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub supported_quantizations: Vec<String>,
}

impl RuntimeEntry {
    /// Return `true` when `model_quant` is permitted by [`Self::supported_quantizations`].
    #[must_use]
    pub fn allows_quantization(&self, model_quant: &str) -> bool {
        if self.supported_quantizations.is_empty() {
            return true;
        }
        let norm_model = normalize_quant_token(model_quant);
        self.supported_quantizations
            .iter()
            .any(|allowed| normalize_quant_token(allowed) == norm_model)
    }
}

fn normalize_quant_token(raw: &str) -> String {
    let trimmed = raw.trim();
    let head = trimmed.split([' ', '(']).next().unwrap_or(trimmed).trim();
    head.to_ascii_lowercase()
}

/// Root configuration document loaded from `config/runtimes.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeRegistry {
    /// Schema version string.
    pub schema_version: String,
    /// Registered runtimes.
    pub runtimes: Vec<RuntimeEntry>,
}

impl RuntimeRegistry {
    /// Parse and validate a runtime registry from TOML text.
    ///
    /// # Errors
    /// Returns [`SchemaError`] if TOML parsing fails or invariants are violated.
    pub fn from_toml_str(toml_str: &str) -> Result<Self, SchemaError> {
        let parsed: Self = toml::from_str(toml_str)?;
        parsed.validate()?;
        Ok(parsed)
    }

    /// Validate uniqueness and required fields across all runtimes.
    ///
    /// # Errors
    /// Returns [`SchemaError`] on empty fields, duplicate runtime/profile IDs, or zero threads.
    pub fn validate(&self) -> Result<(), SchemaError> {
        if self.schema_version.trim().is_empty() {
            return Err(SchemaError::EmptyField {
                field: "schema_version",
            });
        }
        if self.runtimes.is_empty() {
            return Err(SchemaError::EmptyField { field: "runtimes" });
        }
        let mut seen = HashSet::with_capacity(self.runtimes.len());
        for rt in &self.runtimes {
            validate_runtime_entry(rt)?;
            if !seen.insert(rt.id.clone()) {
                return Err(SchemaError::DuplicateId {
                    kind: "runtime",
                    id: rt.id.clone(),
                });
            }
        }
        Ok(())
    }

    /// Return all enabled runtimes in configuration order.
    #[must_use]
    pub fn enabled_runtimes(&self) -> Vec<&RuntimeEntry> {
        self.runtimes.iter().filter(|r| r.enabled).collect()
    }
}

fn validate_runtime_entry(rt: &RuntimeEntry) -> Result<(), SchemaError> {
    for (field, val) in [
        ("runtimes[].id", rt.id.as_str()),
        ("runtimes[].display_name", rt.display_name.as_str()),
        ("runtimes[].repo_url", rt.repo_url.as_str()),
        ("runtimes[].branch", rt.branch.as_str()),
        ("runtimes[].workflow_dir", rt.workflow_dir.as_str()),
        ("runtimes[].license", rt.license.as_str()),
    ] {
        if val.trim().is_empty() {
            return Err(SchemaError::EmptyField { field });
        }
    }
    if rt.profiles.is_empty() {
        return Err(SchemaError::EmptyField {
            field: "runtimes[].profiles",
        });
    }
    let mut profile_ids = HashSet::with_capacity(rt.profiles.len());
    for profile in &rt.profiles {
        if profile.id.trim().is_empty() {
            return Err(SchemaError::EmptyField {
                field: "runtimes[].profiles[].id",
            });
        }
        if profile.threads == 0 {
            return Err(SchemaError::InvalidValue {
                field: "runtimes[].profiles[].threads",
                reason: "thread count must be > 0",
            });
        }
        if !profile_ids.insert(profile.id.clone()) {
            return Err(SchemaError::DuplicateId {
                kind: "runtime profile",
                id: format!("{}:{}", rt.id, profile.id),
            });
        }
    }
    Ok(())
}

/// Model workload modality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelModality {
    /// Causal autoregressive text generation.
    #[default]
    CausalLm,
    /// Bidirectional encoder / classifier / embedding.
    Encoder,
    /// Non-tokenized numerical tensor model.
    NumericalTensor,
}

/// Editable benchmark model entry in `config/models.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelEntry {
    /// Canonical model identifier.
    pub id: String,
    /// Human-readable display name.
    pub display_name: String,
    /// Evaluation wave (`1..=8`).
    pub wave: u8,
    /// Model family description.
    pub family: String,
    /// GGUF/checkpoint architecture key (e.g. `llama`, `qwen2`, `bitnet-b1.58`).
    pub architecture: String,
    /// Quantization format (e.g. `Q4_K_M`, `Q8_0`, `TQ2_0`).
    pub quantization: String,
    /// Checkpoint container format (`GGUF` or `SafeTensors`).
    #[serde(default = "default_gguf")]
    pub format: String,
    /// Approximate weight size in GiB (`0.0` if structural-unsupported or unknown).
    #[serde(default)]
    pub size_gib: f64,
    /// Active parameters per forward token in billions (used for bandwidth/GOPS estimates).
    #[serde(default)]
    pub active_params_b: f64,
    /// Expected GGUF checkpoint filename in `<MODEL_DIR>`.
    #[serde(default)]
    pub checkpoint_filename: String,
    /// Public `HuggingFace` repository or download source.
    #[serde(default)]
    pub upstream_hf_repo: String,
    /// Optional Ollama registry tag (e.g. `qwen2.5:0.5b`).
    #[serde(default)]
    pub ollama_tag: Option<String>,
    /// Upstream model license.
    #[serde(default)]
    pub source_license: String,
    /// Model modality.
    #[serde(default)]
    pub modality: ModelModality,
    /// Default context window size.
    #[serde(default = "default_n_ctx")]
    pub default_n_ctx: u32,
    /// Prompt token lengths evaluated during prefill.
    #[serde(default = "default_prompt_tokens")]
    pub prompt_tokens: Vec<u32>,
    /// Tokens generated during autoregressive decode.
    #[serde(default = "default_gen_tokens")]
    pub gen_tokens: u32,
    /// Optional structural refusal note (e.g. exceeds 28 GiB memlock ceiling).
    #[serde(default)]
    pub structural_unsupported_reason: Option<String>,
}

/// Root configuration document loaded from `config/models.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelCatalog {
    /// Schema version string.
    pub schema_version: String,
    /// Registered benchmark models.
    pub models: Vec<ModelEntry>,
}

impl ModelCatalog {
    /// Parse and validate a model catalog from TOML text.
    ///
    /// # Errors
    /// Returns [`SchemaError`] if TOML parsing fails or invariants are violated.
    pub fn from_toml_str(toml_str: &str) -> Result<Self, SchemaError> {
        let parsed: Self = toml::from_str(toml_str)?;
        parsed.validate()?;
        Ok(parsed)
    }

    /// Validate uniqueness and required fields across all models.
    ///
    /// # Errors
    /// Returns [`SchemaError`] on empty fields, duplicate model IDs, or zero token bounds.
    pub fn validate(&self) -> Result<(), SchemaError> {
        if self.schema_version.trim().is_empty() {
            return Err(SchemaError::EmptyField {
                field: "schema_version",
            });
        }
        if self.models.is_empty() {
            return Err(SchemaError::EmptyField { field: "models" });
        }
        let mut seen = HashSet::with_capacity(self.models.len());
        for model in &self.models {
            if model.id.trim().is_empty() {
                return Err(SchemaError::EmptyField {
                    field: "models[].id",
                });
            }
            if model.display_name.trim().is_empty() {
                return Err(SchemaError::EmptyField {
                    field: "models[].display_name",
                });
            }
            if model.default_n_ctx == 0 {
                return Err(SchemaError::InvalidValue {
                    field: "models[].default_n_ctx",
                    reason: "default_n_ctx must be > 0",
                });
            }
            if model.prompt_tokens.is_empty() || model.prompt_tokens.contains(&0) {
                return Err(SchemaError::InvalidValue {
                    field: "models[].prompt_tokens",
                    reason: "prompt_tokens must be non-empty positive integers",
                });
            }
            if model.gen_tokens == 0 {
                return Err(SchemaError::InvalidValue {
                    field: "models[].gen_tokens",
                    reason: "gen_tokens must be > 0",
                });
            }
            if !seen.insert(model.id.clone()) {
                return Err(SchemaError::DuplicateId {
                    kind: "model",
                    id: model.id.clone(),
                });
            }
        }
        Ok(())
    }
}

const fn default_true() -> bool {
    true
}

fn default_gguf() -> String {
    "GGUF".to_string()
}

const fn default_n_ctx() -> u32 {
    2048
}

fn default_prompt_tokens() -> Vec<u32> {
    vec![128]
}

const fn default_gen_tokens() -> u32 {
    64
}
