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
    mu_detect_cc_cxx
    cmake -G Ninja -S "${SRC_DIR}" -B "${BUILD_DIR}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER="${CC}" \
      -DCMAKE_CXX_COMPILER="${CXX}" \
      -DBUILD_SHARED_LIBS=OFF \
      -DGGML_BACKEND_DL=OFF \
      -DGGML_RVV=ON \
      -DGGML_NATIVE=OFF \
      -DLLAMA_BUILD_UI=OFF \
      -DLLAMA_CURL=OFF \
      -DLLAMA_BUILD_TESTS=OFF \
      -DCMAKE_SYSTEM_IGNORE_PATH="/usr/local;/usr/local/lib;/usr/local/include"
    cmake --build "${BUILD_DIR}" --target llama-bench llama-cli -j "$(nproc)"
    cmake --build "${BUILD_DIR}" --target llama-completion -j "$(nproc)" || true
    cmake --build "${BUILD_DIR}" --target llama-server -j "$(nproc)" || true
    ;;
  install)
    install -m 755 "${BUILD_DIR}/bin/llama-bench" "${STAGE_DIR}/bin/llama-bench"
    install -m 755 "${BUILD_DIR}/bin/llama-cli" "${STAGE_DIR}/bin/llama-cli"
    if [[ -x "${BUILD_DIR}/bin/llama-completion" ]]; then
      install -m 755 "${BUILD_DIR}/bin/llama-completion" "${STAGE_DIR}/bin/llama-completion"
    fi
    if [[ -x "${BUILD_DIR}/bin/llama-server" ]]; then
      install -m 755 "${BUILD_DIR}/bin/llama-server" "${STAGE_DIR}/bin/llama-server"
    fi
    ;;
  configure)
    mu_detect_cc_cxx
    CC_VER="$("${CC}" --version | head -n1)"
    mu_emit_technical_config "${OUT_DIR}/technical_config.json" "${CC_VER}" \
      '["-DCMAKE_BUILD_TYPE=Release","-DBUILD_SHARED_LIBS=OFF","-DGGML_RVV=ON","-DGGML_NATIVE=OFF"]' \
      "${MU_BENCH_RUNTIME_FLAGS_JSON:-[]}"
    ;;
  execute)
    MODEL_FILE="$(mu_resolve_model_gguf "${MU_BENCH_MODEL_PATH:-}" "${MU_BENCH_OLLAMA_TAG:-}" || true)"
    if [[ -z "${MODEL_FILE}" ]]; then
      echo '{"status":"skipped","diagnostic":"checkpoint file not staged"}' > "${OUT_DIR}/raw_exec.json"
      exit 0
    fi
    set +e
    mu_run_pinned_with_rss "${OUT_DIR}/time_v.log" "${STAGE_DIR}/bin/llama-bench" \
      -m "${MODEL_FILE}" \
      -t "${MU_BENCH_THREADS:-8}" \
      -p "${MU_BENCH_PROMPT_TOKENS:-128}" \
      -n "${MU_BENCH_GEN_TOKENS:-64}" \
      -r "${MU_BENCH_REPEATS:-3}" \
      -o json > "${OUT_DIR}/llama_bench_stdout.json" 2> "${OUT_DIR}/llama_bench_stderr.log"
    RC=$?
    set -e
    python3 - "${RC}" "${OUT_DIR}/llama_bench_stdout.json" "${OUT_DIR}/llama_bench_stderr.log" "${OUT_DIR}/time_v.log" "${OUT_DIR}/raw_exec.json" <<'PY'
import json, pathlib, re, sys
rc = int(sys.argv[1])
stdout_p, stderr_p, time_p, out_p = [pathlib.Path(p) for p in sys.argv[2:6]]
err = stderr_p.read_text(encoding="utf-8", errors="replace").strip()[-500:] if stderr_p.is_file() else ""
rss_kb = 0
if time_p.is_file():
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", time_p.read_text(encoding="utf-8", errors="replace"))
    if m:
        rss_kb = int(m.group(1))
payload = None
if stdout_p.is_file() and stdout_p.read_text(encoding="utf-8", errors="replace").strip():
    try:
        payload = json.loads(stdout_p.read_text(encoding="utf-8"))
    except Exception:
        payload = None
out_p.write_text(json.dumps({"exit_code": rc, "peak_rss_mib": rss_kb / 1024.0, "payload": payload, "stderr": err}, indent=2), encoding="utf-8")
PY
    if [[ "${RC}" -eq 0 ]]; then
      mu_eval_llama_cpp "${MODEL_FILE}" "${STAGE_DIR}" "${OUT_DIR}" "${MU_BENCH_THREADS:-8}" "${MU_BENCH_REPEATS:-3}" || true
    fi
    ;;
  measure)
    python3 - "${OUT_DIR}/raw_exec.json" "${OUT_DIR}/stage_metrics.json" "${MU_BENCH_SIZE_GIB:-0}" "${MU_BENCH_ACTIVE_PARAMS_B:-0}" "${MU_BENCH_PROMPT_TOKENS:-128}" "${MU_BENCH_GEN_TOKENS:-64}" "${MU_BENCH_REPEATS:-3}" "${OUT_DIR}/verification.json" <<'PY'
import json, pathlib, sys
raw = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
out_p = pathlib.Path(sys.argv[2])
size_gib = float(sys.argv[3])
active_b = float(sys.argv[4])
p_tok = int(sys.argv[5])
g_tok = int(sys.argv[6])
repeats = int(sys.argv[7])
verif_p = pathlib.Path(sys.argv[8])

if raw.get("status") in ("skipped", "unsupported_quant", "unsupported_arch"):
    out_p.write_text(json.dumps({"status": raw.get("status"), "diagnostic": raw.get("diagnostic")}), encoding="utf-8")
    sys.exit(0)

rc = int(raw.get("exit_code", 1))
rows = raw.get("payload") or []
err = raw.get("stderr", "")
if rc != 0 or not isinstance(rows, list) or not rows:
    lower = err.lower()
    st = "unsupported_arch" if ("unknown" in lower or "error loading model" in lower or "unsupported" in lower) else "runtime_error"
    out_p.write_text(json.dumps({"status": st, "diagnostic": err[:320] or f"exit code {rc}"}), encoding="utf-8")
    sys.exit(0)

pp_row = next((r for r in rows if int(r.get("n_prompt", 0)) > 0 and int(r.get("n_gen", 0)) == 0), None)
tg_row = next((r for r in rows if int(r.get("n_gen", 0)) > 0), None)
if not pp_row or not tg_row:
    out_p.write_text(json.dumps({"status": "runtime_error", "diagnostic": "missing pp or tg row in llama-bench json"}), encoding="utf-8")
    sys.exit(0)

pref_mean = float(pp_row.get("avg_ts", 0.0))
pref_std = float(pp_row.get("stddev_ts", 0.0))
dec_mean = float(tg_row.get("avg_ts", 0.0))
dec_std = float(tg_row.get("stddev_ts", 0.0))
pref_ms = float(pp_row.get("avg_ns", 0.0)) / 1e6
pref_ms_std = float(pp_row.get("stddev_ns", 0.0)) / 1e6
dec_ms = float(tg_row.get("avg_ns", 0.0)) / 1e6
dec_ms_std = float(tg_row.get("stddev_ns", 0.0)) / 1e6
rss_mib = float(raw.get("peak_rss_mib", 0.0))
model_bytes = float(pp_row.get("model_size", 0.0))
weights_mib = model_bytes / (1024.0 * 1024.0) if model_bytes > 0 else size_gib * 1024.0
tpot = (1000.0 / dec_mean) if dec_mean > 0 else 0.0
bw = (weights_mib / 1024.0) * dec_mean if weights_mib > 0 and dec_mean > 0 else 0.0
gops = 2.0 * active_b * pref_mean if active_b > 0 and pref_mean > 0 else 0.0

def stat(m, s=0.0):
    return {"mean": m, "stddev": s, "min": max(0.0, m - s), "max": m + s, "p50": m, "p95": m + s, "samples": repeats}

verif = None
if verif_p.is_file():
    try:
        verif = json.loads(verif_p.read_text(encoding="utf-8"))
    except Exception:
        verif = None

doc = {
    "status": "supported",
    "diagnostic": None,
    "stages": {
        "load": {"load_ms": stat(0.0), "repack_ms": None, "weights_mib": weights_mib, "peak_rss_mib": rss_mib},
        "prefill": {"prompt_tokens": p_tok, "ttft_ms": stat(pref_ms, pref_ms_std), "prefill_ms": stat(pref_ms, pref_ms_std), "prefill_tok_per_s": stat(pref_mean, pref_std)},
        "compute": {"forward_ms_per_token": tpot, "effective_mem_bw_gbps": bw, "estimated_gops": gops, "encode_latency_ms": None, "items_per_s": None},
        "decode": {"generated_tokens": g_tok, "decode_ms": stat(dec_ms, dec_ms_std), "tpot_ms": stat(tpot), "decode_tok_per_s": stat(dec_mean, dec_std)},
    },
    "verification": verif,
}
out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
PY
    ;;
  *)
    echo "Unknown workflow command: ${CMD}" >&2
    exit 2
    ;;
esac
