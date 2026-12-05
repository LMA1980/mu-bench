#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../_common/lib.sh
source "${SCRIPT_DIR}/../_common/lib.sh"

CMD="${1:-}"
SRC_DIR="${MU_BENCH_SRC_DIR}"
STAGE_DIR="${MU_BENCH_STAGE_DIR}"
OUT_DIR="${MU_BENCH_OUT_DIR}"
mkdir -p "${OUT_DIR}" "${STAGE_DIR}/bin"

case "${CMD}" in
  fetch)
    mu_git_fetch_branch "${MU_BENCH_REPO_URL}" "${MU_BENCH_BRANCH}" "${SRC_DIR}"
    if [[ -f "${SRC_DIR}/Cargo.lock" ]]; then
      cp "${SRC_DIR}/Cargo.lock" "${OUT_DIR}/Cargo.lock"
      LOCK_REL="locks/jero-engine.Cargo.lock"
    else
      LOCK_REL=""
    fi
    COMPANIONS="$(python3 - "${SRC_DIR}/Cargo.lock" <<'PY'
import pathlib, re, json, sys
lock = pathlib.Path(sys.argv[1])
out = {}
if lock.is_file():
    text = lock.read_text(encoding="utf-8", errors="replace")
    for m in re.finditer(r'name = "(jero-[^"]+)"\nversion = "[^"]+"\nsource = "git\+https://github\.com/LMA1980/[^#]+#([0-9a-f]+)"', text):
        out[m.group(1)] = m.group(2)
print(json.dumps(out))
PY
)"
    mu_emit_git_provenance "${SRC_DIR}" "${MU_BENCH_REPO_URL}" "${MU_BENCH_BRANCH}" "${OUT_DIR}/provenance.json" "${LOCK_REL}" "${COMPANIONS}"
    ;;
  build)
    RUSTFLAGS="-C target-feature=+v" cargo build --release --manifest-path "${SRC_DIR}/Cargo.toml" --bin jero-diag
    ;;
  install)
    install -m 755 "${SRC_DIR}/target/release/jero-diag" "${STAGE_DIR}/bin/jero-diag"
    ;;
  configure)
    RUSTC_VER="$(rustc --version)"
    mu_emit_technical_config "${OUT_DIR}/technical_config.json" "${RUSTC_VER}" \
      '["RUSTFLAGS=-C target-feature=+v","cargo build --release --bin jero-diag"]' \
      "${MU_BENCH_RUNTIME_FLAGS_JSON:-[]}"
    ;;
  execute)
    MODEL_FILE="$(mu_resolve_model_gguf "${MU_BENCH_MODEL_PATH:-}" "${MU_BENCH_OLLAMA_TAG:-}" || true)"
    if [[ -z "${MODEL_FILE}" ]]; then
      echo '{"status":"skipped","diagnostic":"checkpoint file not staged"}' > "${OUT_DIR}/raw_exec.json"
      exit 0
    fi
    FLAGS=()
    while IFS= read -r item; do
      [[ -n "${item}" ]] && FLAGS+=("${item}")
    done < <(python3 -c 'import json,os; print("\n".join(json.loads(os.environ.get("MU_BENCH_RUNTIME_FLAGS_JSON","[]"))))')

    set +e
    "${STAGE_DIR}/bin/jero-diag" \
      --model "${MODEL_FILE}" \
      --n-ctx "${MU_BENCH_N_CTX:-2048}" \
      --max-tokens "${MU_BENCH_GEN_TOKENS:-64}" \
      --repeat "${MU_BENCH_REPEATS:-3}" \
      --raw-prompt --json \
      "${FLAGS[@]}" > "${OUT_DIR}/jero_diag_stdout.json" 2> "${OUT_DIR}/jero_diag_stderr.log"
    RC=$?
    set -e
    python3 - "${RC}" "${OUT_DIR}/jero_diag_stdout.json" "${OUT_DIR}/jero_diag_stderr.log" "${OUT_DIR}/raw_exec.json" <<'PY'
import json, pathlib, sys
rc = int(sys.argv[1])
stdout_p = pathlib.Path(sys.argv[2])
stderr_p = pathlib.Path(sys.argv[3])
out_p = pathlib.Path(sys.argv[4])
err = stderr_p.read_text(encoding="utf-8", errors="replace").strip()[-500:] if stderr_p.is_file() else ""
payload = None
if stdout_p.is_file() and stdout_p.read_text(encoding="utf-8", errors="replace").strip():
    try:
        payload = json.loads(stdout_p.read_text(encoding="utf-8"))
    except Exception:
        payload = None
out_p.write_text(json.dumps({"exit_code": rc, "payload": payload, "stderr": err}, indent=2), encoding="utf-8")
PY
    ;;
  measure)
    python3 - "${OUT_DIR}/raw_exec.json" "${OUT_DIR}/stage_metrics.json" "${MU_BENCH_SIZE_GIB:-0}" "${MU_BENCH_ACTIVE_PARAMS_B:-0}" "${MU_BENCH_PROMPT_TOKENS:-128}" "${MU_BENCH_GEN_TOKENS:-64}" "${MU_BENCH_REPEATS:-3}" <<'PY'
import json, pathlib, sys
raw = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
out_p = pathlib.Path(sys.argv[2])
size_gib = float(sys.argv[3])
active_b = float(sys.argv[4])
p_tok = int(sys.argv[5])
g_tok = int(sys.argv[6])
repeats = int(sys.argv[7])

if raw.get("status") == "skipped":
    out_p.write_text(json.dumps({"status": "skipped", "diagnostic": raw.get("diagnostic")}), encoding="utf-8")
    sys.exit(0)

rc = int(raw.get("exit_code", 1))
payload = raw.get("payload") or {}
err = raw.get("stderr", "")

if rc != 0 or not payload:
    lower = err.lower()
    if "memlock" in lower or "insufficientlockablememory" in lower or rc == 11:
        st = "memlock_exceeded"
    elif "quant" in lower or "ggml_type" in lower:
        st = "unsupported_quant"
    elif "unsupported architecture" in lower or "not compiled" in lower or rc == 10:
        st = "unsupported_arch"
    else:
        st = "runtime_error"
    out_p.write_text(json.dumps({"status": st, "diagnostic": err[:320] or f"exit code {rc}"}), encoding="utf-8")
    sys.exit(0)

ttft_mean = float(payload.get("ttft_ms_mean", payload.get("ttft_ms", 0.0)))
ttft_std = float(payload.get("ttft_ms_std", 0.0))
pref_mean = float(payload.get("prefill_tok_per_s_mean", payload.get("prefill_tps", 0.0)))
pref_std = float(payload.get("prefill_tok_per_s_std", 0.0))
dec_mean = float(payload.get("decode_tok_per_s_mean", payload.get("decode_tps", 0.0)))
dec_std = float(payload.get("decode_tok_per_s_std", 0.0))
load_ms = float(payload.get("load_ms_mean", payload.get("mlock_ms", 0.0)))
rss_mib = float(payload.get("peak_rss_mib", 0.0))
det = bool(payload.get("determinism_verified", False))
digest = payload.get("token_digest")

tpot = (1000.0 / dec_mean) if dec_mean > 0 else 0.0
pref_ms = (1000.0 * p_tok / pref_mean) if pref_mean > 0 else ttft_mean
dec_ms = (1000.0 * g_tok / dec_mean) if dec_mean > 0 else 0.0
bw = size_gib * 1.073741824 * dec_mean if size_gib > 0 and dec_mean > 0 else 0.0
gops = 2.0 * active_b * pref_mean if active_b > 0 and pref_mean > 0 else 0.0

def stat(m, s=0.0):
    return {"mean": m, "stddev": s, "min": max(0.0, m - s), "max": m + s, "p50": m, "p95": m + s, "samples": repeats}

doc = {
    "status": "supported",
    "diagnostic": None,
    "stages": {
        "load": {"load_ms": stat(load_ms), "repack_ms": None, "weights_mib": size_gib * 1024.0, "peak_rss_mib": rss_mib},
        "prefill": {"prompt_tokens": p_tok, "ttft_ms": stat(ttft_mean, ttft_std), "prefill_ms": stat(pref_ms), "prefill_tok_per_s": stat(pref_mean, pref_std)},
        "compute": {"forward_ms_per_token": tpot, "effective_mem_bw_gbps": bw, "estimated_gops": gops, "encode_latency_ms": None, "items_per_s": None},
        "decode": {"generated_tokens": g_tok, "decode_ms": stat(dec_ms), "tpot_ms": stat(tpot), "decode_tok_per_s": stat(dec_mean, dec_std)},
    },
    "verification": {
        "repeats": repeats,
        "deterministic": det,
        "greedy_token_digest": digest,
        "capability_score_pct": None,
    },
}
out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
PY
    ;;
  *)
    echo "Unknown workflow command: ${CMD}" >&2
    exit 2
    ;;
esac
