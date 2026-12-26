//! Stage-split benchmark telemetry metrics and workflow phase timing.

use serde::{Deserialize, Serialize};

/// Statistical summary computed across repeated benchmark trials (`N >= 1`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct StatSummary {
    /// Arithmetic mean.
    pub mean: f64,
    /// Sample standard deviation (`0.0` when `samples < 2`).
    pub stddev: f64,
    /// Minimum observed sample.
    pub min: f64,
    /// Maximum observed sample.
    pub max: f64,
    /// 50th percentile (median).
    pub p50: f64,
    /// 95th percentile.
    pub p95: f64,
    /// Number of samples.
    pub samples: usize,
}

impl StatSummary {
    /// Compute summary statistics from a non-empty or empty slice of finite samples.
    #[must_use]
    pub fn from_samples(raw: &[f64]) -> Self {
        let mut vals: Vec<f64> = raw.iter().copied().filter(|v| v.is_finite()).collect();
        if vals.is_empty() {
            return Self::default();
        }
        vals.sort_by(f64::total_cmp);
        let n = vals.len();
        let sum: f64 = vals.iter().sum();
        #[allow(clippy::cast_precision_loss)]
        let mean = sum / (n as f64);
        let stddev = if n >= 2 {
            #[allow(clippy::cast_precision_loss)]
            let denom = (n - 1) as f64;
            let var = vals
                .iter()
                .map(|x| {
                    let d = x - mean;
                    d * d
                })
                .sum::<f64>()
                / denom;
            var.max(0.0).sqrt()
        } else {
            0.0
        };
        let p50 = percentile_sorted(&vals, 0.50);
        let p95 = percentile_sorted(&vals, 0.95);
        Self {
            mean,
            stddev,
            min: vals[0],
            max: vals[n - 1],
            p50,
            p95,
            samples: n,
        }
    }

    /// Construct a summary from pre-computed `(mean, stddev)` figures (e.g. historical import).
    #[must_use]
    pub fn from_mean_std(mean: f64, stddev: f64, samples: usize) -> Self {
        Self {
            mean,
            stddev,
            min: (mean - stddev).max(0.0),
            max: mean + stddev,
            p50: mean,
            p95: mean + stddev,
            samples,
        }
    }
}

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    #[allow(clippy::cast_precision_loss)]
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let lo = pos.floor() as usize;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        #[allow(clippy::cast_precision_loss)]
        let frac = pos - (lo as f64);
        sorted[lo] + frac * (sorted[hi] - sorted[lo])
    }
}

/// Model load, memory lock/repack, and resident memory footprint metrics.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct LoadStageMetrics {
    /// Checkpoint open + parse + weight load duration in milliseconds.
    pub load_ms: StatSummary,
    /// Optional tile repack duration (e.g. IME / Q4 repack store) in milliseconds.
    #[serde(default)]
    pub repack_ms: Option<StatSummary>,
    /// Resident weight memory in MiB.
    pub weights_mib: f64,
    /// Peak resident set size (`VmHWM` / RSS) in MiB.
    pub peak_rss_mib: f64,
    /// Active weight residency mode (`locked_ram`, `adaptive_zerocopy_nvme`, `force_zerocopy_nvme`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residency_mode: Option<String>,
    /// Major page faults requiring backing storage I/O during load/run (`majflt`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub major_page_faults: Option<u64>,
    /// Minor page faults satisfied from memory without storage I/O (`minflt`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minor_page_faults: Option<u64>,
    /// Measured `NVMe` backing-store read throughput in MiB/s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nvme_read_mib_per_s: Option<f64>,
}

/// Prompt prefill / KV-ingestion metrics.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct PrefillStageMetrics {
    /// Prompt token count evaluated.
    pub prompt_tokens: u32,
    /// Time to first token in milliseconds.
    pub ttft_ms: StatSummary,
    /// Prompt evaluation latency in milliseconds.
    pub prefill_ms: StatSummary,
    /// Prompt prefill throughput in tokens/sec.
    pub prefill_tok_per_s: StatSummary,
}

/// Compute-stage efficiency metrics derived from forward-pass timing and model size.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ComputeStageMetrics {
    /// Per-token forward-pass latency during decode (`1000.0 / decode_tok_per_s`) in ms.
    pub forward_ms_per_token: f64,
    /// Effective DRAM bandwidth during memory-bound token generation (`weight_gb * decode_tok_per_s`) in GB/s.
    pub effective_mem_bw_gbps: f64,
    /// Estimated compute throughput (`2 * active_params_b * prefill_tok_per_s`) in GOPS.
    pub estimated_gops: f64,
    /// Optional encoder / embedding forward latency in milliseconds.
    #[serde(default, deserialize_with = "deserialize_opt_stat_or_scalar")]
    pub encode_latency_ms: Option<StatSummary>,
    /// Optional items/sec throughput for non-autoregressive encoders.
    #[serde(default)]
    pub items_per_s: Option<f64>,
}

impl ComputeStageMetrics {
    /// Derive compute-stage metrics from weight size, active parameters, prefill, and decode rates.
    #[must_use]
    pub fn derive(
        size_gib: f64,
        active_params_b: f64,
        prefill_tok_per_s: f64,
        decode_tok_per_s: f64,
    ) -> Self {
        let forward_ms_per_token = if decode_tok_per_s > 0.0 {
            1000.0 / decode_tok_per_s
        } else {
            0.0
        };
        let effective_mem_bw_gbps = if size_gib > 0.0 && decode_tok_per_s > 0.0 {
            size_gib * 1.073_741_824 * decode_tok_per_s
        } else {
            0.0
        };
        let estimated_gops = if active_params_b > 0.0 && prefill_tok_per_s > 0.0 {
            2.0 * active_params_b * prefill_tok_per_s
        } else {
            0.0
        };
        Self {
            forward_ms_per_token,
            effective_mem_bw_gbps,
            estimated_gops,
            encode_latency_ms: None,
            items_per_s: None,
        }
    }
}

/// Autoregressive token generation / decode metrics.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct DecodeStageMetrics {
    /// Generated token count per trial.
    pub generated_tokens: u32,
    /// Total decode phase wall duration in milliseconds.
    pub decode_ms: StatSummary,
    /// Time per output token (TPOT) in milliseconds.
    pub tpot_ms: StatSummary,
    /// Token generation throughput in tokens/sec.
    pub decode_tok_per_s: StatSummary,
}

/// Canonical primary throughput unit for modality-normalized comparisons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThroughputUnit {
    /// Autoregressive tokens per second (`tok/s`).
    #[default]
    TokPerSec,
    /// Non-autoregressive samples/items per second (`items/s`).
    ItemsPerSec,
    /// Real-time factor for audio (`x RT`; higher is faster, e.g. `audio_sec / wall_sec`).
    RealTimeFactor,
    /// Diffusion/flow denoising steps per second (`steps/s`).
    StepsPerSec,
    /// Video frames per second (`fps`).
    FramesPerSec,
    /// Spatial vision megapixels per second (`MPix/s`).
    MegapixelsPerSec,
    /// 3D meshes/splats generated per second (`meshes/s`).
    MeshesPerSec,
    /// Sparse graph nodes processed per second (`nodes/s`).
    NodesPerSec,
}

impl ThroughputUnit {
    /// Short display suffix for tables and scorecards.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::TokPerSec => "tok/s",
            Self::ItemsPerSec => "items/s",
            Self::RealTimeFactor => "x RT",
            Self::StepsPerSec => "steps/s",
            Self::FramesPerSec => "fps",
            Self::MegapixelsPerSec => "MPix/s",
            Self::MeshesPerSec => "meshes/s",
            Self::NodesPerSec => "nodes/s",
        }
    }
}

/// Modality-aware stage-split timings for generative, spatial vision, 3D, and scientific workloads.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ModalityPipelineMetrics {
    /// Primary throughput unit matching the evaluated modality.
    #[serde(default)]
    pub primary_unit: ThroughputUnit,
    /// Primary normalized throughput summary.
    #[serde(default)]
    pub primary_throughput: StatSummary,
    /// Conditioning / prompt / feature encoder stage duration in ms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditioning_encode_ms: Option<f64>,
    /// Iterative solver (denoising / flow / autoregressive RVQ) stage duration in ms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iterative_solve_ms: Option<f64>,
    /// Synthesis decoder (VAE / `ISTFTNet` / DAC / marching-cubes) stage duration in ms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synthesis_decode_ms: Option<f64>,
    /// Post-processing / sanitization (NMS, SVG sanitizer, GLB pack) duration in ms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub postprocess_sanitize_ms: Option<f64>,
    /// Speculative / MTP token acceptance rate (`0.0..=1.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speculative_accept_rate: Option<f64>,
    /// Measured wall-time speedup factor vs. baseline single-token decode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speculative_speedup_x: Option<f64>,
}

/// Kind of persisted human-review media artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewArtifactKind {
    /// Audio waveform sample (`WAV` / `FLAC`).
    Audio,
    /// Raster image sample (`PNG` / `WebP`).
    Image,
    /// Sanitized vector graphic (`SVG`).
    Svg,
    /// Video clip (`MP4` / `WebM`).
    Video,
    /// 3D mesh or Gaussian splat (`GLB` / `PLY`).
    Model3d,
    /// Before/after raster image/anime split-slider comparator pair.
    ImageComparePair,
    /// Synchronized A/B audio switcher pair (raw vs. restored/mastered).
    AudioComparePair,
    /// 4-angle orthographic CAD preview grid (`iso`, `top`, `front`, `right`).
    CadOrthoGrid,
    /// Selectable Z-height CAD cross-section slice preview.
    CadZSlice,
    /// Red/blue volumetric STL revision diff preview.
    CadStlDiff,
    /// Structured JSON overlay or prediction summary.
    #[default]
    JsonOverlay,
}

/// Normalized bounding box overlay (`0.0..=1.0`) rendered on spatial vision review images.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SpatialBoxOverlay {
    /// Left coordinate (`0.0..=1.0`).
    pub x1: f32,
    /// Top coordinate (`0.0..=1.0`).
    pub y1: f32,
    /// Right coordinate (`0.0..=1.0`).
    pub x2: f32,
    /// Bottom coordinate (`0.0..=1.0`).
    pub y2: f32,
    /// Human-readable class or layout label.
    pub label: String,
    /// Calibrated confidence score (`0.0..=1.0`).
    pub score: f32,
}

/// Reference to a bounded, sanitized review sample artifact stored under the batch directory / S3.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ReviewArtifactRef {
    /// Artifact preview category.
    pub kind: ReviewArtifactKind,
    /// Relative path inside `batches/<batch_id>/` (always prefixed with `artifacts/`).
    pub rel_path: String,
    /// MIME type used when uploading to object storage.
    pub mime_type: String,
    /// Hex SHA-256 digest of the stored bytes.
    pub sha256: String,
    /// Exact byte length of the stored artifact.
    pub byte_len: u64,
    /// Optional short display caption.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caption: Option<String>,
    /// Optional normalized spatial bounding-box overlays.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub boxes: Vec<SpatialBoxOverlay>,
    /// Optional bounded normalized 3D preview vertices (`<= 256` points) for inline SVG projection.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub preview_points_3d: Vec<[f32; 3]>,
    /// Optional secondary artifact relative path for before/after image, A/B audio, or STL diff pairs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compare_rel_path: Option<String>,
    /// Optional label for primary artifact (`Before`, `Raw`, `Rev A`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compare_label_a: Option<String>,
    /// Optional label for secondary artifact (`After`, `Enhanced`, `Rev B`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compare_label_b: Option<String>,
    /// Optional Z-height cross-section slice elevations in millimeters.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub z_slice_heights_mm: Vec<f32>,
    /// Optional CAD DFM composite pass/fail gate status.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dfm_passed: Option<bool>,
    /// Optional `OpenSCAD` compiler warning count for CAD review badges.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dfm_warnings: Option<u32>,
    /// Optional added-volume percentage shown in red/blue STL revision diff viewer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stl_added_pct: Option<f32>,
    /// Optional removed-volume percentage shown in red/blue STL revision diff viewer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stl_removed_pct: Option<f32>,
}

/// Full stage-split metrics bundle for one `(model, runtime, profile)` benchmark.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct StageSplitMetrics {
    /// Model load and RSS memory stage.
    pub load: LoadStageMetrics,
    /// Prompt prefill / TTFT stage.
    pub prefill: PrefillStageMetrics,
    /// Kernel compute / memory bandwidth stage.
    pub compute: ComputeStageMetrics,
    /// Autoregressive decode stage.
    pub decode: DecodeStageMetrics,
    /// Optional modality-aware pipeline timings and normalized throughput.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modality_pipeline: Option<ModalityPipelineMetrics>,
}

/// Captured model output and deterministic grading verdict for one evaluation dataset item.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct EvalItemVerdict {
    /// Evaluation item identifier matching [`crate::eval::EvalDatasetItem::id`].
    pub id: String,
    /// Sanitized raw output text generated by the runtime for this prompt.
    pub output: String,
    /// Whether deterministic scoring graded `output` as passing.
    pub passed: bool,
    /// Optional modality tag for multimodal evaluation items.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modality: Option<crate::config::ModelModality>,
    /// Optional quantitative metric name (e.g. `wer`, `psnr_db`, `miou`, `svg_safe`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric_name: Option<String>,
    /// Optional quantitative metric value observed during evaluation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric_value: Option<f64>,
    /// Optional pass threshold applied to `metric_value`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f64>,
    /// Optional bounded review sample artifacts linked to this verdict.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub artifacts: Vec<ReviewArtifactRef>,
}

/// Optional determinism and open-source capability verification metrics.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct VerificationMetrics {
    /// Number of repeats executed (`N`).
    pub repeats: u32,
    /// Whether all repeats at greedy `T=0` produced identical token digests.
    pub deterministic: bool,
    /// Hex digest of generated greedy tokens.
    #[serde(default)]
    pub greedy_token_digest: Option<String>,
    /// Five-pillar composite capability percentage (`0..=100`).
    #[serde(default)]
    pub capability_score_pct: Option<f64>,
    /// `MMLU-Pro` score percentage.
    #[serde(default)]
    pub mmlu_pro_pct: Option<f64>,
    /// `GSM8K` score percentage.
    #[serde(default)]
    pub gsm8k_pct: Option<f64>,
    /// `HumanEval` `pass@1` percentage.
    #[serde(default)]
    pub humaneval_pct: Option<f64>,
    /// `IFEval` instruction percentage.
    #[serde(default)]
    pub ifeval_pct: Option<f64>,
    /// `TruthfulQA` percentage.
    #[serde(default)]
    pub truthfulqa_pct: Option<f64>,
    /// Number of 5-pillar evaluation items passed.
    #[serde(default)]
    pub eval_items_passed: Option<u32>,
    /// Total 5-pillar evaluation items evaluated.
    #[serde(default)]
    pub eval_items_total: Option<u32>,
    /// Per-item captured outputs and pass/fail verdicts enabling human review and offline re-scoring.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub items: Vec<EvalItemVerdict>,
}

impl VerificationMetrics {
    /// Resolve overall answer accuracy (`0..=100`%) from `capability_score_pct`,
    /// mean of present pillar percentages, or raw `eval_items_passed / eval_items_total`.
    #[must_use]
    pub fn answer_accuracy_pct(&self) -> Option<f64> {
        if let Some(score) = self.capability_score_pct.filter(|v| v.is_finite()) {
            return Some(score);
        }
        let pillars: Vec<f64> = [
            self.mmlu_pro_pct,
            self.gsm8k_pct,
            self.humaneval_pct,
            self.ifeval_pct,
            self.truthfulqa_pct,
        ]
        .into_iter()
        .flatten()
        .filter(|v| v.is_finite())
        .collect();
        if !pillars.is_empty() {
            #[allow(clippy::cast_precision_loss)]
            let denom = pillars.len() as f64;
            return Some(pillars.iter().sum::<f64>() / denom);
        }
        match (self.eval_items_passed, self.eval_items_total) {
            (Some(passed), Some(total)) if total > 0 => {
                Some((f64::from(passed) / f64::from(total)) * 100.0)
            }
            _ => None,
        }
    }
}

/// Wall-clock workflow phase durations separating build/install from benchmark-only runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct WorkflowTiming {
    /// Source `fetch` duration in milliseconds.
    pub fetch_duration_ms: u64,
    /// Source `build` duration in milliseconds.
    pub build_duration_ms: u64,
    /// Isolated prefix `install` duration in milliseconds.
    pub install_duration_ms: u64,
    /// Technical `configure` duration in milliseconds.
    pub configure_duration_ms: u64,
    /// Pure benchmark execution & measurement duration (`execute + measure`) in milliseconds.
    pub runtime_only_duration_ms: u64,
    /// Total end-to-end wall duration in milliseconds.
    pub total_duration_ms: u64,
}

impl WorkflowTiming {
    /// Combined build + install duration in milliseconds.
    #[must_use]
    pub const fn build_and_install_ms(&self) -> u64 {
        self.build_duration_ms
            .saturating_add(self.install_duration_ms)
    }

    /// Pure benchmark runtime-only duration in milliseconds.
    #[must_use]
    pub const fn runtime_only_ms(&self) -> u64 {
        self.runtime_only_duration_ms
    }

    /// Recompute `total_duration_ms` from individual phases.
    #[must_use]
    pub const fn with_summed_total(mut self) -> Self {
        self.total_duration_ms = self
            .fetch_duration_ms
            .saturating_add(self.build_duration_ms)
            .saturating_add(self.install_duration_ms)
            .saturating_add(self.configure_duration_ms)
            .saturating_add(self.runtime_only_duration_ms);
        self
    }
}

/// Execution outcome classification for a runtime build or `(model, runtime, profile)` cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResultStatus {
    /// Evaluated cleanly with valid stage metrics.
    #[default]
    Supported,
    /// Architecture not supported or refused fail-closed by runtime.
    UnsupportedArch,
    /// Tensor quantization format unsupported by runtime.
    UnsupportedQuant,
    /// Workload modality unsupported by runtime.
    UnsupportedModality,
    /// Refused due to bounded `RLIMIT_MEMLOCK` or physical memory ceiling.
    MemlockExceeded,
    /// Build or fetch failed for this runtime revision.
    BuildFailed,
    /// Runtime execution crashed or timed out.
    RuntimeError,
    /// Intentionally skipped by run filter or structural policy.
    Skipped,
}

impl ResultStatus {
    /// Whether this result represents a successful benchmark measurement.
    #[must_use]
    pub const fn is_supported(self) -> bool {
        matches!(self, Self::Supported)
    }
}

fn deserialize_opt_stat_or_scalar<'de, D>(deserializer: D) -> Result<Option<StatSummary>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum StatOrScalar {
        Stat(StatSummary),
        Scalar(f64),
    }

    let opt: Option<StatOrScalar> = Option::deserialize(deserializer)?;
    match opt {
        None => Ok(None),
        Some(StatOrScalar::Stat(summary)) => Ok(Some(summary)),
        Some(StatOrScalar::Scalar(val)) if val.is_finite() => {
            Ok(Some(StatSummary::from_samples(&[val])))
        }
        Some(StatOrScalar::Scalar(val)) => Err(serde::de::Error::custom(format!(
            "encode_latency_ms must be finite, got {val}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_stage_encode_latency_accepts_null_stat_and_scalar() {
        let null_json = r#"{"forward_ms_per_token":1.0,"effective_mem_bw_gbps":2.0,"estimated_gops":3.0,"encode_latency_ms":null}"#;
        let parsed_null: ComputeStageMetrics = serde_json::from_str(null_json).unwrap();
        assert_eq!(parsed_null.encode_latency_ms, None);

        let stat_json = r#"{"forward_ms_per_token":1.0,"effective_mem_bw_gbps":2.0,"estimated_gops":3.0,"encode_latency_ms":{"mean":8.5,"stddev":0.2,"min":8.3,"max":8.7,"p50":8.5,"p95":8.7,"samples":3}}"#;
        let parsed_stat: ComputeStageMetrics = serde_json::from_str(stat_json).unwrap();
        let s = parsed_stat.encode_latency_ms.unwrap();
        assert_eq!(s.samples, 3);
        assert!((s.mean - 8.5).abs() < 1e-9);

        let scalar_json = r#"{"forward_ms_per_token":1.0,"effective_mem_bw_gbps":2.0,"estimated_gops":3.0,"encode_latency_ms":8.34}"#;
        let parsed_scalar: ComputeStageMetrics = serde_json::from_str(scalar_json).unwrap();
        let sc = parsed_scalar.encode_latency_ms.unwrap();
        assert_eq!(sc.samples, 1);
        assert!((sc.mean - 8.34).abs() < 1e-9);
        assert!((sc.p50 - 8.34).abs() < 1e-9);
    }
}
