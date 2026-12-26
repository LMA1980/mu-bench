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
    /// Optional host CPU architecture allow-list (e.g. `["riscv64"]`, `["aarch64"]`).
    /// Empty means applicable on all host architectures.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub target_archs: Vec<String>,
}

impl RuntimeProfileSpec {
    /// Return `true` when `arch` is permitted by [`Self::target_archs`] (empty list matches all).
    #[must_use]
    pub fn matches_arch(&self, arch: &str) -> bool {
        self.target_archs.is_empty()
            || self
                .target_archs
                .iter()
                .any(|allowed| allowed.eq_ignore_ascii_case(arch))
    }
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
    /// Optional allow-list of [`ModelModality`] workloads supported by this runtime.
    /// When empty, all modalities are attempted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub supported_modalities: Vec<ModelModality>,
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

    /// Return `true` when `modality` is permitted by [`Self::supported_modalities`].
    #[must_use]
    pub fn allows_modality(&self, modality: ModelModality) -> bool {
        self.supported_modalities.is_empty() || self.supported_modalities.contains(&modality)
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
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ModelModality {
    /// Causal autoregressive text generation.
    #[default]
    CausalLm,
    /// Bidirectional encoder / classifier / embedding / reranker.
    Encoder,
    /// Per-token sequence labeling (NER / PII), extractive QA, and zero-shot NLI.
    TokenClassification,
    /// Non-tokenized numerical tensor model (tabular / time-series / RL).
    NumericalTensor,
    /// Sparse graph neural network, protein LM (ESM-2), or PDE neural operator (FNO).
    GraphScientific,
    /// Speech recognition, translation, VAD, diarization, stem separation, or audio embeddings.
    AudioUnderstanding,
    /// Text-to-speech and speech-to-speech synthesis.
    TextToSpeech,
    /// Text-to-audio sound effects and music synthesis.
    TextToAudio,
    /// Raster image generation, editing, inpainting, and super-resolution.
    TextToGraphicRaster,
    /// Vector graphic (SVG) synthesis.
    TextToGraphicVector,
    /// Spatiotemporal text-to-video / image-to-video synthesis.
    TextToVideo,
    /// Text/image-to-3D mesh (GLB) or Gaussian splat (PLY) synthesis.
    #[serde(rename = "geometry_3d")]
    Geometry3d,
    /// Dense spatial vision (detection, segmentation, depth, OCR).
    SpatialVision,
}

impl ModelModality {
    /// Canonical ordered list of all 13 supported modalities.
    pub const ALL: [Self; 13] = [
        Self::CausalLm,
        Self::Encoder,
        Self::TokenClassification,
        Self::NumericalTensor,
        Self::GraphScientific,
        Self::AudioUnderstanding,
        Self::TextToSpeech,
        Self::TextToAudio,
        Self::TextToGraphicRaster,
        Self::TextToGraphicVector,
        Self::TextToVideo,
        Self::Geometry3d,
        Self::SpatialVision,
    ];

    /// Return the canonical `snake_case` modality identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CausalLm => "causal_lm",
            Self::Encoder => "encoder",
            Self::TokenClassification => "token_classification",
            Self::NumericalTensor => "numerical_tensor",
            Self::GraphScientific => "graph_scientific",
            Self::AudioUnderstanding => "audio_understanding",
            Self::TextToSpeech => "text_to_speech",
            Self::TextToAudio => "text_to_audio",
            Self::TextToGraphicRaster => "text_to_graphic_raster",
            Self::TextToGraphicVector => "text_to_graphic_vector",
            Self::TextToVideo => "text_to_video",
            Self::Geometry3d => "geometry_3d",
            Self::SpatialVision => "spatial_vision",
        }
    }

    /// Concise human-readable label for UI pills and matrix headers.
    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::CausalLm => "LLM / Causal",
            Self::Encoder => "Encoder / Embed",
            Self::TokenClassification => "Token NLP",
            Self::NumericalTensor => "Tabular / TS",
            Self::GraphScientific => "Graph / Sci",
            Self::AudioUnderstanding => "Audio / ASR",
            Self::TextToSpeech => "TTS / S2S",
            Self::TextToAudio => "Text-to-Audio",
            Self::TextToGraphicRaster => "Image / DiT",
            Self::TextToGraphicVector => "Vector SVG",
            Self::TextToVideo => "Video",
            Self::Geometry3d => "3D GLB/PLY",
            Self::SpatialVision => "Spatial Vision",
        }
    }

    /// Primary throughput unit used to summarize this modality.
    #[must_use]
    pub const fn primary_throughput_unit(self) -> crate::metrics::ThroughputUnit {
        use crate::metrics::ThroughputUnit;
        match self {
            Self::CausalLm | Self::TextToGraphicVector => ThroughputUnit::TokPerSec,
            Self::Encoder | Self::TokenClassification | Self::NumericalTensor => {
                ThroughputUnit::ItemsPerSec
            }
            Self::GraphScientific => ThroughputUnit::NodesPerSec,
            Self::AudioUnderstanding | Self::TextToSpeech | Self::TextToAudio => {
                ThroughputUnit::RealTimeFactor
            }
            Self::TextToGraphicRaster => ThroughputUnit::StepsPerSec,
            Self::TextToVideo => ThroughputUnit::FramesPerSec,
            Self::Geometry3d => ThroughputUnit::MeshesPerSec,
            Self::SpatialVision => ThroughputUnit::MegapixelsPerSec,
        }
    }

    /// Parse a query-string or config modality identifier (`?modality=...`).
    #[must_use]
    pub fn from_query_str(raw: &str) -> Option<Self> {
        let norm = raw.trim().to_ascii_lowercase();
        Self::ALL.into_iter().find(|m| m.as_str() == norm)
    }
}

/// Optional modality-specific workload dimensions for reproducible benchmarking.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct WorkloadSpec {
    /// Target audio sample rate in Hz (e.g. `16000`, `24000`, `44100`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_rate_hz: Option<u32>,
    /// Target audio clip duration in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_duration_secs: Option<u32>,
    /// Denoising / rectified-flow solver step count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub denoising_steps: Option<u32>,
    /// Target raster width in pixels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_width: Option<u32>,
    /// Target raster height in pixels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_height: Option<u32>,
    /// Number of synthesized or segmented video frames.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_frames: Option<u32>,
    /// Triplane / marching-cubes voxel grid resolution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_grid_res: Option<u32>,
    /// Synthetic or reference sparse graph node count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_nodes: Option<u32>,
    /// Synthetic or reference sparse graph edge count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_edges: Option<u32>,
    /// Speculative / MTP draft lookahead token count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speculative_draft_k: Option<u32>,
}

impl WorkloadSpec {
    /// Validate that every specified domain dimension is strictly positive (`> 0`).
    ///
    /// # Errors
    /// Returns [`SchemaError::InvalidValue`] if any populated dimension equals `0`.
    pub fn validate(&self) -> Result<(), SchemaError> {
        for (field, val) in [
            ("models[].workload.sample_rate_hz", self.sample_rate_hz),
            (
                "models[].workload.audio_duration_secs",
                self.audio_duration_secs,
            ),
            ("models[].workload.denoising_steps", self.denoising_steps),
            ("models[].workload.image_width", self.image_width),
            ("models[].workload.image_height", self.image_height),
            ("models[].workload.video_frames", self.video_frames),
            ("models[].workload.mesh_grid_res", self.mesh_grid_res),
            ("models[].workload.graph_nodes", self.graph_nodes),
            ("models[].workload.graph_edges", self.graph_edges),
            (
                "models[].workload.speculative_draft_k",
                self.speculative_draft_k,
            ),
        ] {
            if val == Some(0) {
                return Err(SchemaError::InvalidValue {
                    field,
                    reason: "workload dimensions must be > 0 when specified",
                });
            }
        }
        Ok(())
    }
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
    /// Optional runtime IDs exempt from `structural_unsupported_reason`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub structural_unsupported_except_runtimes: Vec<String>,
    /// Optional modality-specific workload dimensions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workload: Option<WorkloadSpec>,
}

impl ModelEntry {
    /// Return `true` when `structural_unsupported_reason` applies to `runtime_id`.
    #[must_use]
    pub fn is_structurally_unsupported_for(&self, runtime_id: &str) -> bool {
        self.structural_unsupported_reason.is_some()
            && !self
                .structural_unsupported_except_runtimes
                .iter()
                .any(|exempt| exempt.eq_ignore_ascii_case(runtime_id))
    }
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
            if let Some(wl) = &model.workload {
                wl.validate()?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structural_unsupported_except_runtimes_backward_compat_and_matching() {
        let legacy_json = r#"{
            "id": "legacy-model",
            "display_name": "Legacy Model",
            "wave": 1,
            "family": "Test",
            "architecture": "llama4",
            "quantization": "Q4_K_M",
            "structural_unsupported_reason": "exceeds memlock"
        }"#;
        let entry: ModelEntry = serde_json::from_str(legacy_json).expect("legacy json parses");
        assert_eq!(
            entry.structural_unsupported_except_runtimes,
            Vec::<String>::new()
        );
        assert!(entry.is_structurally_unsupported_for("jero-engine"));
        assert!(entry.is_structurally_unsupported_for("llama-cpp-upstream"));

        let exempted_json = r#"{
            "id": "exempt-model",
            "display_name": "Exempt Model",
            "wave": 1,
            "family": "Test",
            "architecture": "qwen4exp",
            "quantization": "Q4_K_M",
            "structural_unsupported_reason": "exceeds memlock",
            "structural_unsupported_except_runtimes": ["jero-engine"]
        }"#;
        let ex: ModelEntry = serde_json::from_str(exempted_json).expect("exempt json parses");
        assert!(!ex.is_structurally_unsupported_for("jero-engine"));
        assert!(!ex.is_structurally_unsupported_for("JERO-ENGINE"));
        assert!(ex.is_structurally_unsupported_for("llama-cpp-upstream"));
        assert!(ex.is_structurally_unsupported_for("ollama-upstream"));
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn repo_configs_have_no_mlock_and_jero_engine_exemptions() {
        let rt_raw = include_str!("../../../config/runtimes.toml");
        let reg = RuntimeRegistry::from_toml_str(rt_raw).expect("valid runtimes.toml");
        let jero = reg
            .runtimes
            .iter()
            .find(|r| r.id == "jero-engine")
            .expect("jero-engine runtime");
        assert_eq!(jero.profiles.len(), 7);
        assert_eq!(
            jero.profiles
                .iter()
                .filter(|p| p.matches_arch("riscv64"))
                .count(),
            3
        );
        assert_eq!(
            jero.profiles
                .iter()
                .filter(|p| p.matches_arch("aarch64"))
                .count(),
            4
        );
        for prof in &jero.profiles {
            assert!(
                prof.runtime_flags.iter().any(|f| f == "--no-mlock"),
                "profile {} missing --no-mlock",
                prof.id
            );
        }

        let models_raw = include_str!("../../../config/models.toml");
        let cat = ModelCatalog::from_toml_str(models_raw).expect("valid models.toml");
        for id in [
            "qwen4:35b-a3b-q4_K_M",
            "llama4:scout-109b",
            "prompt-guard-86m",
            "ibm-granite-ttm-r2",
            "prior-labs-tabpfn-v2",
            "molmo3:8b-nvfp4",
        ] {
            let m = cat
                .models
                .iter()
                .find(|m| m.id == id)
                .unwrap_or_else(|| panic!("missing model {id}"));
            assert!(
                !m.is_structurally_unsupported_for("jero-engine"),
                "jero-engine should not be static-refused for {id}"
            );
            assert!(
                m.is_structurally_unsupported_for("llama-cpp-upstream"),
                "llama-cpp-upstream should remain static-refused for {id}"
            );
        }
    }

    #[test]
    fn profile_target_archs_filtering() {
        let all_arch = RuntimeProfileSpec {
            id: "any".to_string(),
            display_name: "Any".to_string(),
            cpu_cluster: "Any".to_string(),
            cpu_affinity_mask: "0x1".to_string(),
            threads: 1,
            vlen_bits: 128,
            ime_matrix: false,
            runtime_flags: Vec::new(),
            target_archs: Vec::new(),
        };
        assert!(all_arch.matches_arch("riscv64"));
        assert!(all_arch.matches_arch("aarch64"));

        let arm_only = RuntimeProfileSpec {
            target_archs: vec!["aarch64".to_string()],
            ..all_arch
        };
        assert!(arm_only.matches_arch("aarch64"));
        assert!(arm_only.matches_arch("AARCH64"));
        assert!(!arm_only.matches_arch("riscv64"));
    }
}
