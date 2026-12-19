#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../_common/lib.sh
source "${SCRIPT_DIR}/../_common/lib.sh"

CMD="${1:-}"
SRC_DIR="${MU_BENCH_SRC_DIR}"
BUILD_DIR="${MU_BENCH_BUILD_DIR}"
STAGE_DIR="${MU_BENCH_STAGE_DIR}"
OUT_DIR="${MU_BENCH_OUT_DIR}"
mkdir -p "${OUT_DIR}" "${STAGE_DIR}/bin"

case "${CMD}" in
  fetch)
    mu_git_fetch_branch "${MU_BENCH_REPO_URL}" "${MU_BENCH_BRANCH}" "${SRC_DIR}"
    mu_emit_git_provenance "${SRC_DIR}" "${MU_BENCH_REPO_URL}" "${MU_BENCH_BRANCH}" "${OUT_DIR}/provenance.json"
    ;;
  build)
    cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_SHARED_LIBS=OFF
    cmake --build "${BUILD_DIR}" --target sherpa-onnx-offline-tts -j "${MU_BENCH_THREADS:-8}"
    ;;
  install)
    install -m 755 "${BUILD_DIR}/bin/sherpa-onnx-offline-tts" "${STAGE_DIR}/bin/sherpa-onnx-offline-tts"
    ;;
  configure)
    CC_VER="$(${CC:-gcc} --version | head -n1)"
    mu_emit_technical_config "${OUT_DIR}/technical_config.json" "${CC_VER}" \
      '["-DCMAKE_BUILD_TYPE=Release","-DBUILD_SHARED_LIBS=OFF"]' \
      "${MU_BENCH_RUNTIME_FLAGS_JSON:-[]}"
    ;;
  execute)
    MODEL_FILE="$(mu_resolve_model_artifact "${MU_BENCH_MODEL_PATH:-}" "${MU_BENCH_OLLAMA_TAG:-}" || true)"
    if [[ -z "${MODEL_FILE}" ]]; then
      echo '{"status":"skipped","diagnostic":"checkpoint file not staged"}' > "${OUT_DIR}/raw_exec.json"
      exit 0
    fi
    BIN="${STAGE_DIR}/bin/sherpa-onnx-offline-tts"
    CMD_PREFIX=("${BIN}")
    if [[ -n "${MU_BENCH_SHERPA_WRAPPER:-}" ]]; then
      CMD_PREFIX=("${MU_BENCH_SHERPA_WRAPPER}" "${BIN}")
    fi
    mkdir -p "${OUT_DIR}/artifacts"
    set +e
    mu_run_pinned_with_rss "${OUT_DIR}/time_v.log" "${CMD_PREFIX[@]}" \
      --num-threads="${MU_BENCH_THREADS:-8}" \
      --output-filename="${OUT_DIR}/artifacts/speech.wav" > "${OUT_DIR}/sherpa_stdout.log" 2> "${OUT_DIR}/sherpa_stderr.log"
    RC=$?
    set -e
    python3 - "${RC}" "${OUT_DIR}" <<'PY'
import json, pathlib, re, sys
rc = int(sys.argv[1])
out_dir = pathlib.Path(sys.argv[2])
time_p = out_dir / "time_v.log"
err_p = out_dir / "sherpa_stderr.log"
rss_mib = 0.0
if time_p.is_file():
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", time_p.read_text(encoding="utf-8", errors="replace"))
    if m:
        rss_mib = int(m.group(1)) / 1024.0
err = err_p.read_text(encoding="utf-8", errors="replace").strip()[-320:] if err_p.is_file() else ""
out_doc = {"exit_code": rc, "peak_rss_mib": rss_mib, "stderr": err}
(out_dir / "raw_exec.json").write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
PY
    ;;
  measure)
    python3 - "${OUT_DIR}" <<'PY'
import json, os, pathlib, sys
out_dir = pathlib.Path(sys.argv[1])
raw_p = out_dir / "raw_exec.json"
raw = json.loads(raw_p.read_text(encoding="utf-8")) if raw_p.is_file() else {}
if raw.get("status") == "skipped":
    (out_dir / "stage_metrics.json").write_text(json.dumps({"status": "skipped", "diagnostic": raw.get("diagnostic")}), encoding="utf-8")
    sys.exit(0)
if raw.get("exit_code", 1) != 0:
    (out_dir / "stage_metrics.json").write_text(json.dumps({"status": "runtime_error", "diagnostic": raw.get("stderr") or "sherpa-onnx failed"}), encoding="utf-8")
    sys.exit(0)
def stat(v):
    return {"mean": float(v), "stddev": 0.0, "min": float(v), "max": float(v), "p50": float(v), "p95": float(v), "samples": 1}
modality = os.environ.get("MU_BENCH_MODALITY", "text_to_speech")
unit_map = {
    "text_to_speech": "real_time_factor",
    "audio_understanding": "real_time_factor",
    "spatial_vision": "megapixels_per_sec",
    "token_classification": "items_per_sec",
}
unit = unit_map.get(modality, "items_per_sec")
size_gib = float(os.environ.get("MU_BENCH_SIZE_GIB", "0") or 0)
tput = float(raw.get("primary_throughput", 0.0))
doc = {
    "status": "supported",
    "diagnostic": None,
    "stages": {
        "load": {"load_ms": stat(raw.get("load_ms", 0.0)), "repack_ms": None, "weights_mib": size_gib * 1024.0, "peak_rss_mib": float(raw.get("peak_rss_mib", 0.0))},
        "prefill": {"prompt_tokens": 0, "ttft_ms": stat(0.0), "prefill_ms": stat(0.0), "prefill_tok_per_s": stat(0.0)},
        "compute": {"forward_ms_per_token": 0.0, "effective_mem_bw_gbps": 0.0, "estimated_gops": 0.0, "encode_latency_ms": None, "items_per_s": None},
        "decode": {"generated_tokens": 0, "decode_ms": stat(0.0), "tpot_ms": stat(0.0), "decode_tok_per_s": stat(0.0)},
        "modality_pipeline": {
            "primary_unit": unit,
            "primary_throughput": stat(tput),
            "synthesis_decode_ms": raw.get("decode_ms"),
        },
    },
    "verification": None,
}
(out_dir / "stage_metrics.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
PY
    ;;
  *)
    echo "Unknown workflow command: ${CMD}" >&2
    exit 2
    ;;
esac
