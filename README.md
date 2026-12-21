# mu-bench

Automated monthly stage-split AI inference runtime benchmark suite and public regression dashboard for RVA23 / SpacemiT K3 (`riscv64`) platforms.

## Overview

`mu-bench` evaluates multiple AI inference runtimes directly from their upstream development branches using repeatable per-runtime lifecycle workflows (`fetch`, `build`, `install`, `configure`, `execute`, `measure`), splitting execution metrics into discrete stages:

- **Load**: model checkpoint load time, weight memory footprint, and peak resident RSS
- **Prefill**: Time to First Token (TTFT) and prompt processing throughput (`tok/s`)
- **Compute**: per-token forward-pass latency, effective memory bandwidth (`GB/s`), and compute throughput (`GOPS`)
- **Decode**: autoregressive Time Per Output Token (TPOT) and generation throughput (`tok/s`)
- **Modality-Normalized Pipeline**: `ModalityPipelineMetrics` supporting all 13 `ModelModality` families (`causal_lm`, `encoder`, `token_classification`, `numerical_tensor`, `graph_scientific`, `audio_understanding`, `text_to_speech`, `text_to_audio`, `text_to_graphic_raster`, `text_to_graphic_vector`, `text_to_video`, `geometry_3d`, `spatial_vision`) with normalized throughput units (`tok/s`, `items/s`, `x RT`, `steps/s`, `fps`, `MPix/s`, `meshes/s`, `nodes/s`), sub-stage timings (`Enc`, `Solve`, `Dec`, `Post`), and speculative/MTP speedup metrics
- **Runtime Coverage & Peer Baselines**: 9 enabled upstream RISC-V-supported runtimes (`jero-engine`, `llama-cpp-upstream`, `llama-cpp-spacemit`, `ollama-upstream`, `ollama-spacemit`, `candle`, `whisper-cpp`, `stable-diffusion-cpp`, and `sherpa-onnx`) gated explicitly via `RuntimeEntry.supported_modalities` (`unsupported_modality` status when unsupported)
- **Answer Accuracy & Multimodal Fidelity**: 5-pillar open-source text accuracy (`config/eval_suite.jsonl`), quantitative multimodal evaluation (`config/modality_eval_suite.jsonl`), execution success rate (`supported / evaluated`), and greedy `T=0` determinism verification
- **Human Output Review & Bounded Artifacts**: Bounded review artifacts (`<= 8 MiB` per file, `<= 8` files per cell, fail-closed SVG XSS sanitizer) stored under `batches/<batch_id>/artifacts/` and previewed inline in the `Capability Matrix` and `Review Outputs` drawer (HTML5 `<audio>` / `<video>`, `<img>` with `SpatialBoxOverlay`, sandboxed `<iframe sandbox="">` SVG + XML inspector, 3-angle orthographic `<svg>` 3D point-cloud preview, and `rescore-batch` challenge links)
- **Workflow Timing**: wall-clock `build_duration_ms + install_duration_ms` tracked separately from `runtime_only_duration_ms`

Every published batch records full source provenance (repository URL, branch, commit SHA, companion lockfiles), sanitized technical configuration, and one-click reproduction scripts with zero machine-specific metadata.

## Workspace Crates & Two-Tier Licensing

- `crates/mu-bench-schema` — Stage-split metric schemas, provenance contracts, machine-metadata sanitizer, and batch comparison engine (`LGPL-3.0-only WITH LGPL-3.0-linking-exception`; see [LICENSE](crates/mu-bench-schema/LICENSE) and [COPYING](crates/mu-bench-schema/COPYING)).
- `crates/mu-bench-runner` — Automated unattended benchmark orchestrator, conditional HMP affinity helper, and S3 batch publisher (`AGPL-3.0-only`; see [LICENSE](LICENSE)).
- `crates/mu-bench-web` — Interactive Leptos CSR WebAssembly dashboard for batch selection, runtime filtering, stage comparison, regression tracking, and raw data downloads (`AGPL-3.0-only`; see [LICENSE](LICENSE)).
