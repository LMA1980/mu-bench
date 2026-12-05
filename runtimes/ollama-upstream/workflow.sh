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
mkdir -p "${OUT_DIR}" "${STAGE_DIR}/bin" "${STAGE_DIR}/lib"

case "${CMD}" in
  fetch)
    mu_git_fetch_branch "${MU_BENCH_REPO_URL}" "${MU_BENCH_BRANCH}" "${SRC_DIR}"
    mu_emit_git_provenance "${SRC_DIR}" "${MU_BENCH_REPO_URL}" "${MU_BENCH_BRANCH}" "${OUT_DIR}/provenance.json"
    ;;
  build)
    mu_detect_cc_cxx
    SHA_SHORT="$(git -C "${SRC_DIR}" rev-parse --short=8 HEAD)"
    cmake -G Ninja -S "${SRC_DIR}" -B "${BUILD_DIR}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER="${CC}" \
      -DCMAKE_CXX_COMPILER="${CXX}" \
      -DOLLAMA_VERSION="0.0.0-git-${SHA_SHORT}" \
      -DCMAKE_SYSTEM_IGNORE_PATH="/usr/local;/usr/local/lib;/usr/local/include"
    cmake --build "${BUILD_DIR}" --target ollama-local -j "$(nproc)" || \
      (cd "${SRC_DIR}" && go build -o "${BUILD_DIR}/ollama" .)
    ;;
  install)
    if [[ -x "${SRC_DIR}/ollama" ]]; then
      install -m 755 "${SRC_DIR}/ollama" "${STAGE_DIR}/bin/ollama"
    elif [[ -x "${BUILD_DIR}/ollama" ]]; then
      install -m 755 "${BUILD_DIR}/ollama" "${STAGE_DIR}/bin/ollama"
    fi
    if [[ -d "${BUILD_DIR}/lib/ollama" ]]; then
      rm -rf "${STAGE_DIR}/lib/ollama"
      cp -a "${BUILD_DIR}/lib/ollama" "${STAGE_DIR}/lib/ollama"
    fi
    ;;
  configure)
    GO_VER="$(go version 2>/dev/null || echo 'go')"
    mu_emit_technical_config "${OUT_DIR}/technical_config.json" "${GO_VER}" \
      '["-DCMAKE_BUILD_TYPE=Release","ollama-local"]' \
      "${MU_BENCH_RUNTIME_FLAGS_JSON:-[]}"
    ;;
  execute)
    TAG="${MU_BENCH_OLLAMA_TAG:-}"
    if [[ -z "${TAG}" ]]; then
      echo '{"status":"skipped","diagnostic":"no ollama_tag for model"}' > "${OUT_DIR}/raw_exec.json"
      exit 0
    fi
    OLLAMA_HOME="${MU_BENCH_MODEL_DIR:-${MU_BENCH_WORK_DIR}/models}"
    export OLLAMA_MODELS="${OLLAMA_HOME}/ollama"
    [[ -d "${OLLAMA_HOME}/blobs" ]] && export OLLAMA_MODELS="${OLLAMA_HOME}"
    PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
    export OLLAMA_HOST="127.0.0.1:${PORT}"
    export LD_LIBRARY_PATH="${STAGE_DIR}/lib:${STAGE_DIR}/lib/ollama:${LD_LIBRARY_PATH:-}"

    mu_run_pinned "${STAGE_DIR}/bin/ollama" serve > "${OUT_DIR}/ollama_serve.log" 2>&1 &
    SRV_PID=$!
    trap 'kill "${SRV_PID}" 2>/dev/null || true; wait "${SRV_PID}" 2>/dev/null || true' EXIT

    python3 - "${PORT}" "${TAG}" "${MU_BENCH_N_CTX:-2048}" "${MU_BENCH_THREADS:-8}" "${MU_BENCH_GEN_TOKENS:-64}" "${MU_BENCH_REPEATS:-3}" "${SRV_PID}" "${OUT_DIR}/raw_exec.json" <<'PY'
import json, pathlib, sys, time, urllib.error, urllib.request
port, tag, n_ctx, threads, gen_tok, repeats, srv_pid, out_p = (
    int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]),
    int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), pathlib.Path(sys.argv[8])
)
base = f"http://127.0.0.1:{port}"
ready = False
for _ in range(90):
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=2) as r:
            if r.status == 200:
                ready = True
                break
    except Exception:
        time.sleep(0.3)
if not ready:
    out_p.write_text(json.dumps({"exit_code": 1, "stderr": "ollama serve readiness timeout"}), encoding="utf-8")
    sys.exit(0)

trials = []
err = ""
for idx in range(repeats):
    req = urllib.request.Request(
        f"{base}/api/generate",
        data=json.dumps({
            "model": tag,
            "prompt": f"[Trial {idx}] Explain RISC-V vector length-agnostic execution on heterogeneous clusters.",
            "stream": False,
            "options": {"temperature": 0.0, "num_ctx": n_ctx, "num_predict": gen_tok, "num_thread": threads},
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            trials.append(json.loads(r.read().decode("utf-8")))
    except urllib.error.HTTPError as e:
        err = e.read().decode("utf-8", errors="replace")[:320]
        break
    except Exception as e:
        err = str(e)[:320]
        break

rss_mib = 0.0
try:
    status_txt = pathlib.Path(f"/proc/{srv_pid}/status").read_text(encoding="utf-8", errors="replace")
    for ln in status_txt.splitlines():
        if ln.startswith("VmHWM:"):
            rss_mib = int(ln.split()[1]) / 1024.0
except Exception:
    pass

out_p.write_text(json.dumps({"exit_code": 0 if len(trials) == repeats else 1, "trials": trials, "peak_rss_mib": rss_mib, "stderr": err}, indent=2), encoding="utf-8")
PY
    ;;
  measure)
    python3 - "${OUT_DIR}/raw_exec.json" "${OUT_DIR}/stage_metrics.json" "${MU_BENCH_SIZE_GIB:-0}" "${MU_BENCH_ACTIVE_PARAMS_B:-0}" "${MU_BENCH_PROMPT_TOKENS:-128}" "${MU_BENCH_GEN_TOKENS:-64}" <<'PY'
import json, math, pathlib, sys
raw = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
out_p = pathlib.Path(sys.argv[2])
size_gib = float(sys.argv[3])
active_b = float(sys.argv[4])
p_tok = int(sys.argv[5])
g_tok = int(sys.argv[6])

if raw.get("status") == "skipped":
    out_p.write_text(json.dumps({"status": "skipped", "diagnostic": raw.get("diagnostic")}), encoding="utf-8")
    sys.exit(0)

trials = raw.get("trials") or []
err = raw.get("stderr", "")
if raw.get("exit_code", 1) != 0 or not trials:
    lower = err.lower()
    st = "unsupported_arch" if ("unknown" in lower or "unsupported" in lower or "missing tensor" in lower) else "runtime_error"
    out_p.write_text(json.dumps({"status": st, "diagnostic": err[:320] or "ollama execution failed"}), encoding="utf-8")
    sys.exit(0)

def stats(vals):
    n = len(vals)
    m = sum(vals) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in vals) / (n - 1)) if n > 1 else 0.0
    s = sorted(vals)
    return {"mean": m, "stddev": sd, "min": s[0], "max": s[-1], "p50": s[n // 2], "p95": s[-1], "samples": n}

loads = [float(t.get("load_duration", 0)) / 1e6 for t in trials]
p_ms = [max(float(t.get("prompt_eval_duration", 1)), 1.0) / 1e6 for t in trials]
p_tps = [float(t.get("prompt_eval_count", 1)) / (max(float(t.get("prompt_eval_duration", 1)), 1.0) / 1e9) for t in trials]
d_ms = [max(float(t.get("eval_duration", 1)), 1.0) / 1e6 for t in trials]
d_tps = [float(t.get("eval_count", 1)) / (max(float(t.get("eval_duration", 1)), 1.0) / 1e9) for t in trials]
tpot = [1000.0 / x for x in d_tps if x > 0]
p_st = stats(p_tps)
d_st = stats(d_tps)
rss_mib = float(raw.get("peak_rss_mib", 0.0))
bw = size_gib * 1.073741824 * d_st["mean"] if size_gib > 0 and d_st["mean"] > 0 else 0.0
gops = 2.0 * active_b * p_st["mean"] if active_b > 0 and p_st["mean"] > 0 else 0.0

doc = {
    "status": "supported",
    "diagnostic": None,
    "stages": {
        "load": {"load_ms": stats(loads), "repack_ms": None, "weights_mib": size_gib * 1024.0, "peak_rss_mib": rss_mib},
        "prefill": {"prompt_tokens": p_tok, "ttft_ms": stats(p_ms), "prefill_ms": stats(p_ms), "prefill_tok_per_s": p_st},
        "compute": {"forward_ms_per_token": (1000.0 / d_st["mean"]) if d_st["mean"] > 0 else 0.0, "effective_mem_bw_gbps": bw, "estimated_gops": gops, "encode_latency_ms": None, "items_per_s": None},
        "decode": {"generated_tokens": g_tok, "decode_ms": stats(d_ms), "tpot_ms": stats(tpot or [0.0]), "decode_tok_per_s": d_st},
    },
    "verification": None,
}
out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
PY
    ;;
  *)
    echo "Unknown workflow command: ${CMD}" >&2
    exit 2
    ;;
esac
