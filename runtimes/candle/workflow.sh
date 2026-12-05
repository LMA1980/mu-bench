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
HARNESS_BUILD="${BUILD_DIR}/harness"
mkdir -p "${OUT_DIR}" "${STAGE_DIR}/bin" "${HARNESS_BUILD}/src"

case "${CMD}" in
  fetch)
    mu_git_fetch_branch "${MU_BENCH_REPO_URL}" "${MU_BENCH_BRANCH}" "${SRC_DIR}"
    if [[ -f "${SRC_DIR}/Cargo.lock" ]]; then
      cp "${SRC_DIR}/Cargo.lock" "${OUT_DIR}/Cargo.lock"
      LOCK_REL="locks/candle.Cargo.lock"
    else
      LOCK_REL=""
    fi
    mu_emit_git_provenance "${SRC_DIR}" "${MU_BENCH_REPO_URL}" "${MU_BENCH_BRANCH}" "${OUT_DIR}/provenance.json" "${LOCK_REL}"
    ;;
  build)
    sed "s|__CANDLE_SRC__|${SRC_DIR}|g" "${SCRIPT_DIR}/harness/Cargo.toml.in" > "${HARNESS_BUILD}/Cargo.toml"
    cp "${SCRIPT_DIR}/harness/src/main.rs" "${HARNESS_BUILD}/src/main.rs"
    RUSTFLAGS="-C target-feature=+v" cargo build --release --manifest-path "${HARNESS_BUILD}/Cargo.toml"
    ;;
  install)
    install -m 755 "${HARNESS_BUILD}/target/release/candle-k3-bench" "${STAGE_DIR}/bin/candle-k3-bench"
    ;;
  configure)
    RUSTC_VER="$(rustc --version)"
    mu_emit_technical_config "${OUT_DIR}/technical_config.json" "${RUSTC_VER}" \
      '["RUSTFLAGS=-C target-feature=+v","cargo build --release --bin candle-k3-bench"]' \
      "${MU_BENCH_RUNTIME_FLAGS_JSON:-[]}"
    ;;
  execute)
    MODEL_FILE="$(mu_resolve_model_gguf "${MU_BENCH_MODEL_PATH:-}" "${MU_BENCH_OLLAMA_TAG:-}" || true)"
    if [[ -z "${MODEL_FILE}" ]]; then
      echo '{"status":"skipped","diagnostic":"checkpoint file not staged"}' > "${OUT_DIR}/raw_exec.json"
      exit 0
    fi
    rm -f "${OUT_DIR}/eval_responses.json" "${OUT_DIR}/verification.json"
    EVAL_ARGS=()
    if [[ -n "${MU_BENCH_EVAL_DATASET:-}" && -f "${MU_BENCH_EVAL_DATASET}" ]]; then
      EVAL_ARGS+=(--eval-dataset "${MU_BENCH_EVAL_DATASET}" --eval-out "${OUT_DIR}/eval_responses.json")
    fi
    set +e
    mu_run_pinned "${STAGE_DIR}/bin/candle-k3-bench" \
      --model "${MODEL_FILE}" \
      --prompt-tokens "${MU_BENCH_PROMPT_TOKENS:-128}" \
      --gen-tokens "${MU_BENCH_GEN_TOKENS:-64}" \
      --repeats "${MU_BENCH_REPEATS:-3}" \
      --threads "${MU_BENCH_THREADS:-8}" \
      "${EVAL_ARGS[@]}" > "${OUT_DIR}/raw_exec.json" 2> "${OUT_DIR}/candle_stderr.log"
    RC=$?
    set -e
    if [[ ! -s "${OUT_DIR}/raw_exec.json" ]]; then
      python3 - "${RC}" "${OUT_DIR}/candle_stderr.log" "${OUT_DIR}/raw_exec.json" <<'PY'
import json, pathlib, sys
rc = int(sys.argv[1])
err = pathlib.Path(sys.argv[2]).read_text(encoding="utf-8", errors="replace").strip()[-320:]
pathlib.Path(sys.argv[3]).write_text(json.dumps({"supported": False, "status": "runtime_error", "diagnostic": err or f"exit code {rc}"}), encoding="utf-8")
PY
    fi
    if [[ -s "${OUT_DIR}/eval_responses.json" && -n "${MU_BENCH_EVAL_DATASET:-}" && -f "${MU_BENCH_EVAL_DATASET}" && -n "${MU_BENCH_AI_PIN:-}" && -x "${MU_BENCH_AI_PIN}" ]]; then
      DET="$(python3 -c "import json; print('true' if json.load(open('${OUT_DIR}/raw_exec.json')).get('deterministic') else 'false')")"
      DIGEST="$(python3 -c "import json; print(json.load(open('${OUT_DIR}/raw_exec.json')).get('greedy_token_digest') or '')")"
      "${MU_BENCH_AI_PIN}" score-eval \
        --dataset "${MU_BENCH_EVAL_DATASET}" \
        --responses "${OUT_DIR}/eval_responses.json" \
        --repeats "${MU_BENCH_REPEATS:-3}" \
        --deterministic "${DET}" \
        --digest "${DIGEST}" \
        --out "${OUT_DIR}/verification.json" || true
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

if not raw.get("supported", False):
    out_p.write_text(json.dumps({"status": raw.get("status", "runtime_error"), "diagnostic": raw.get("diagnostic")}), encoding="utf-8")
    sys.exit(0)

ttft_m = float(raw.get("ttft_ms_mean", 0.0))
ttft_sd = float(raw.get("ttft_ms_std", 0.0))
pref_m = float(raw.get("prefill_tok_per_s_mean", 0.0))
pref_sd = float(raw.get("prefill_tok_per_s_std", 0.0))
dec_m = float(raw.get("decode_tok_per_s_mean", 0.0))
dec_sd = float(raw.get("decode_tok_per_s_std", 0.0))
load_ms = float(raw.get("load_ms", 0.0))
rss_mib = float(raw.get("peak_rss_mib", 0.0))
tpot = (1000.0 / dec_m) if dec_m > 0 else 0.0
pref_ms = (1000.0 * p_tok / pref_m) if pref_m > 0 else ttft_m
dec_ms = (1000.0 * g_tok / dec_m) if dec_m > 0 else 0.0
bw = size_gib * 1.073741824 * dec_m if size_gib > 0 and dec_m > 0 else 0.0
gops = 2.0 * active_b * pref_m if active_b > 0 and pref_m > 0 else 0.0

def stat(m, s=0.0):
    return {"mean": m, "stddev": s, "min": max(0.0, m - s), "max": m + s, "p50": m, "p95": m + s, "samples": repeats}

verif = None
if verif_p.is_file():
    try:
        verif = json.loads(verif_p.read_text(encoding="utf-8"))
    except Exception:
        verif = None
if verif is None and "deterministic" in raw:
    verif = {
        "repeats": repeats,
        "deterministic": bool(raw.get("deterministic", False)),
        "greedy_token_digest": raw.get("greedy_token_digest"),
        "capability_score_pct": None,
    }

doc = {
    "status": "supported",
    "diagnostic": None,
    "stages": {
        "load": {"load_ms": stat(load_ms), "repack_ms": None, "weights_mib": size_gib * 1024.0, "peak_rss_mib": rss_mib},
        "prefill": {"prompt_tokens": p_tok, "ttft_ms": stat(ttft_m, ttft_sd), "prefill_ms": stat(pref_ms), "prefill_tok_per_s": stat(pref_m, pref_sd)},
        "compute": {"forward_ms_per_token": tpot, "effective_mem_bw_gbps": bw, "estimated_gops": gops, "encode_latency_ms": None, "items_per_s": None},
        "decode": {"generated_tokens": g_tok, "decode_ms": stat(dec_ms), "tpot_ms": stat(tpot), "decode_tok_per_s": stat(dec_m, dec_sd)},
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
