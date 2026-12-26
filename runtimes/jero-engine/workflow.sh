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
    if [[ "$(uname -m)" == "riscv64" ]]; then
      RUSTFLAGS="-C target-feature=+v" cargo build --release --manifest-path "${SRC_DIR}/Cargo.toml" --bin jero-diag
    else
      cargo build --release --manifest-path "${SRC_DIR}/Cargo.toml" --bin jero-diag
    fi
    ;;
  install)
    install -m 755 "${SRC_DIR}/target/release/jero-diag" "${STAGE_DIR}/bin/jero-diag"
    ;;
  configure)
    RUSTC_VER="$(rustc --version)"
    if [[ "$(uname -m)" == "riscv64" ]]; then
      CFLAGS_JSON='["RUSTFLAGS=-C target-feature=+v","cargo build --release --bin jero-diag"]'
    else
      CFLAGS_JSON='["cargo build --release --bin jero-diag"]'
    fi
    mu_emit_technical_config "${OUT_DIR}/technical_config.json" "${RUSTC_VER}" \
      "${CFLAGS_JSON}" \
      "${MU_BENCH_RUNTIME_FLAGS_JSON:-[]}"
    ;;
  execute)
    MODALITY="${MU_BENCH_MODALITY:-causal_lm}"
    ALLOW_NATIVE_NORM="$(printf '%s' "${MU_BENCH_ALLOW_NATIVE_RECIPE_SYNTH:-0}" | tr '[:upper:]' '[:lower:]')"
    ALLOW_NATIVE_SYNTH="false"
    case "${ALLOW_NATIVE_NORM}" in
      1|true|yes) ALLOW_NATIVE_SYNTH="true" ;;
    esac

    MEDIA_KIND=""
    PRIMARY_UNIT=""
    case "${MODALITY}" in
      text_to_speech)
        MEDIA_KIND="audio"
        PRIMARY_UNIT="real_time_factor"
        ;;
      text_to_audio)
        MEDIA_KIND="music"
        PRIMARY_UNIT="real_time_factor"
        ;;
      text_to_graphic_raster)
        MEDIA_KIND="image"
        PRIMARY_UNIT="steps_per_sec"
        ;;
      text_to_graphic_vector|text_to_graphic_svg)
        MEDIA_KIND="svg"
        PRIMARY_UNIT="items_per_sec"
        ;;
      text_to_video)
        MEDIA_KIND="video"
        PRIMARY_UNIT="frames_per_sec"
        ;;
      geometry_3d|text_to_3d)
        MEDIA_KIND="glb"
        PRIMARY_UNIT="meshes_per_sec"
        ;;
    esac

    MODEL_FILE="$(mu_resolve_model_artifact "${MU_BENCH_MODEL_PATH:-}" "${MU_BENCH_OLLAMA_TAG:-}" || true)"
    if [[ -z "${MODEL_FILE}" && ( -z "${MEDIA_KIND}" || "${ALLOW_NATIVE_SYNTH}" != "true" ) ]]; then
      echo '{"status":"skipped","diagnostic":"checkpoint file not staged"}' > "${OUT_DIR}/raw_exec.json"
      exit 0
    fi
    FLAGS=()
    while IFS= read -r item; do
      [[ -n "${item}" ]] && FLAGS+=("${item}")
    done < <(python3 -c 'import json,os; print("\n".join(json.loads(os.environ.get("MU_BENCH_RUNTIME_FLAGS_JSON","[]"))))')

    JERO_CMD=("${STAGE_DIR}/bin/jero-diag")
    if [[ -n "${MU_BENCH_JERO_WRAPPER:-}" ]]; then
      JERO_CMD=("${MU_BENCH_JERO_WRAPPER}" "${STAGE_DIR}/bin/jero-diag")
    fi

    if [[ -n "${MEDIA_KIND}" ]]; then
      export MU_BENCH_EXEC_TIMEOUT_SECS="${MU_BENCH_EXEC_TIMEOUT_SECS:-3600}"
      mkdir -p "${OUT_DIR}/artifacts"
      rm -f "${OUT_DIR}/media_parity.json" "${OUT_DIR}/jero_diag_stdout.json" "${OUT_DIR}/jero_diag_stderr.log" \
        "${OUT_DIR}/artifacts/sample.wav" "${OUT_DIR}/artifacts/sample.png" "${OUT_DIR}/artifacts/sample.svg" \
        "${OUT_DIR}/artifacts/sample.glb" "${OUT_DIR}/artifacts/sample_frame0.png"
      MODEL_ARGS=()
      if [[ -n "${MODEL_FILE}" ]]; then
        MODEL_ARGS=(--model "${MODEL_FILE}")
      fi
      START_NS="$(python3 -c 'import time; print(time.monotonic_ns())')"
      set +e
      mu_run_with_rss "${OUT_DIR}/time_v.log" \
        "${JERO_CMD[@]}" \
        ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"} \
        --dump-media-parity "${OUT_DIR}/media_parity.json" \
        --media-kind "${MEDIA_KIND}" \
        --export-media-dir "${OUT_DIR}/artifacts" \
        --seed "${MU_BENCH_SEED:-42}" \
        --json \
        ${FLAGS[@]+"${FLAGS[@]}"} > "${OUT_DIR}/jero_diag_stdout.json" 2> "${OUT_DIR}/jero_diag_stderr.log"
      RC=$?
      set -e
      END_NS="$(python3 -c 'import time; print(time.monotonic_ns())')"
      python3 - "${RC}" "${OUT_DIR}" "${START_NS}" "${END_NS}" "${MODALITY}" "${MEDIA_KIND}" "${PRIMARY_UNIT}" "${MU_BENCH_MODEL_ID:-${MEDIA_KIND}}" <<'PY'
import json, pathlib, re, sys, wave

rc = int(sys.argv[1])
out_dir = pathlib.Path(sys.argv[2])
start_ns = int(sys.argv[3])
end_ns = int(sys.argv[4])
modality = sys.argv[5]
media_kind = sys.argv[6]
primary_unit = sys.argv[7]
model_id = sys.argv[8]

stderr_p = out_dir / "jero_diag_stderr.log"
time_p = out_dir / "time_v.log"
parity_p = out_dir / "media_parity.json"
stdout_p = out_dir / "jero_diag_stdout.json"

err = stderr_p.read_text(encoding="utf-8", errors="replace").strip()[-500:] if stderr_p.is_file() else ""
rss_kb = 0
if time_p.is_file():
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", time_p.read_text(encoding="utf-8", errors="replace"))
    if m:
        rss_kb = int(m.group(1))

payload = None
for cand in (parity_p, stdout_p):
    if cand.is_file():
        txt = cand.read_text(encoding="utf-8", errors="replace").strip()
        if txt:
            try:
                payload = json.loads(txt)
                break
            except Exception:
                payload = None

wall_ms = max(0.0, (end_ns - start_ns) / 1_000_000.0)
raw_synth_ms = float((payload or {}).get("synthesis_ms") or 0.0) if isinstance(payload, dict) else 0.0
synth_ms = raw_synth_ms if raw_synth_ms > 0.0 else wall_ms
synth_s = synth_ms / 1000.0
primary_tput = 0.0
artifacts_dir = out_dir / "artifacts"
if synth_s > 0.0 and rc == 0:
    if media_kind in ("audio", "music"):
        wav_p = artifacts_dir / "sample.wav"
        if wav_p.is_file():
            try:
                with wave.open(str(wav_p), "rb") as wf:
                    rate = wf.getframerate()
                    if rate > 0:
                        primary_tput = (wf.getnframes() / float(rate)) / synth_s
            except Exception:
                primary_tput = 0.0
    elif media_kind == "image":
        primary_tput = 2.0 / synth_s
    elif media_kind == "video":
        primary_tput = 2.0 / synth_s
    elif media_kind in ("svg", "glb"):
        primary_tput = 1.0 / synth_s

out_doc = {
    "mode": "media_parity",
    "exit_code": rc,
    "peak_rss_mib": rss_kb / 1024.0,
    "wall_ms": wall_ms,
    "synthesis_ms": synth_ms,
    "modality": modality,
    "media_kind": media_kind,
    "model_id": model_id,
    "primary_unit": primary_unit,
    "primary_throughput": primary_tput,
    "payload": payload,
    "stderr": err,
}
(out_dir / "raw_exec.json").write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
PY
      exit 0
    fi

    PROMPT_STR="$(python3 -c 'import os; n=max(16, int(os.environ.get("MU_BENCH_PROMPT_TOKENS","128")) // 2); print(" ".join(["RISC-V vector inference"] * max(4, n // 3)))')"
    REPEATS="$(( ${MU_BENCH_REPEATS:-3} < 3 ? 3 : ${MU_BENCH_REPEATS:-3} ))"
    export MU_BENCH_EXEC_TIMEOUT_SECS="${MU_BENCH_EXEC_TIMEOUT_SECS:-3600}"
    SKIP_EVAL_NORM="$(printf '%s' "${MU_BENCH_SKIP_EVAL:-0}" | tr '[:upper:]' '[:lower:]')"
    SINGLE_LOAD_NORM="$(printf '%s' "${MU_BENCH_SINGLE_LOAD_EVAL:-0}" | tr '[:upper:]' '[:lower:]')"

    EVAL_ENABLED="false"
    if [[ "${MODALITY}" == "causal_lm" && -n "${MU_BENCH_EVAL_DATASET:-}" && -f "${MU_BENCH_EVAL_DATASET}" ]]; then
      case "${SKIP_EVAL_NORM}" in
        1|true|yes) EVAL_ENABLED="false" ;;
        *) EVAL_ENABLED="true" ;;
      esac
    fi

    EXTRA_EVAL_ARGS=()
    SINGLE_LOAD_EVAL="false"
    if [[ "${EVAL_ENABLED}" == "true" ]]; then
      case "${SINGLE_LOAD_NORM}" in
        1|true|yes)
          EXTRA_EVAL_ARGS+=(--eval-suite all --eval-dataset "${MU_BENCH_EVAL_DATASET}" --export-eval "${OUT_DIR}/jero_eval.json")
          SINGLE_LOAD_EVAL="true"
          ;;
      esac
    fi

    set +e
    rm -f "${OUT_DIR}/jero_eval.json" "${OUT_DIR}/jero_eval_stderr.log" "${OUT_DIR}/eval_responses.json" "${OUT_DIR}/verification.json" "${OUT_DIR}/jero_serve_eval.log"
    mu_run_with_rss "${OUT_DIR}/time_v.log" \
      "${JERO_CMD[@]}" \
      --model "${MODEL_FILE}" \
      --prompt "${PROMPT_STR}" \
      --n-ctx "${MU_BENCH_N_CTX:-2048}" \
      --max-tokens "${MU_BENCH_GEN_TOKENS:-64}" \
      --repeat "${REPEATS}" \
      --raw-prompt --ignore-eos --json \
      ${EXTRA_EVAL_ARGS[@]+"${EXTRA_EVAL_ARGS[@]}"} \
      ${FLAGS[@]+"${FLAGS[@]}"} > "${OUT_DIR}/jero_diag_stdout.json" 2> "${OUT_DIR}/jero_diag_stderr.log"
    RC=$?
    python3 - "${RC}" "${OUT_DIR}/jero_diag_stdout.json" "${OUT_DIR}/jero_diag_stderr.log" "${OUT_DIR}/time_v.log" "${OUT_DIR}/raw_exec.json" <<'PY'
import json, pathlib, re, sys
rc = int(sys.argv[1])
stdout_p = pathlib.Path(sys.argv[2])
stderr_p = pathlib.Path(sys.argv[3])
time_p = pathlib.Path(sys.argv[4])
out_p = pathlib.Path(sys.argv[5])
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
    if [[ "${RC}" -eq 0 && "${EVAL_ENABLED}" == "true" && ! -s "${OUT_DIR}/jero_eval.json" ]]; then
      EVAL_TIMEOUT="${MU_BENCH_EVAL_TIMEOUT_SECS:-300}"
      if [[ "${SINGLE_LOAD_EVAL}" != "true" && -n "${MU_BENCH_AI_PIN:-}" && -x "${MU_BENCH_AI_PIN}" ]]; then
        python3 - "${MODEL_FILE}" "${STAGE_DIR}/bin/jero-diag" "${MU_BENCH_EVAL_DATASET}" "${OUT_DIR}" "${EVAL_TIMEOUT}" ${FLAGS[@]+"${FLAGS[@]}"} <<'PY' || true
import json, os, pathlib, signal, socket, subprocess, sys, time, urllib.request

model_file, diag_bin, ds_path, out_dir, eval_timeout = sys.argv[1:6]
extra_flags = sys.argv[6:]
deadline = time.monotonic() + max(1.0, float(eval_timeout))
out_p = pathlib.Path(out_dir)
items = [json.loads(ln) for ln in pathlib.Path(ds_path).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
if not items:
    sys.exit(0)

s = socket.socket()
s.bind(("127.0.0.1", 0))
port = s.getsockname()[1]
s.close()

cmd = [diag_bin, "--model", model_file, "--serve-openai", f"127.0.0.1:{port}", "--n-ctx", "512", "--max-tokens", "48"] + extra_flags
log_fh = (out_p / "jero_serve_eval.log").open("w", encoding="utf-8")
proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True)
base = f"http://127.0.0.1:{port}"
responses = []
try:
    ready = False
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            with urllib.request.urlopen(f"{base}/v1/health", timeout=min(2.0, remaining)) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(min(0.25, max(0.01, deadline - time.monotonic())))
    if ready:
        for it in items:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            req_timeout = max(1.0, min(180.0, remaining))
            out_txt = ""
            chat_payload = json.dumps({
                "model": "local",
                "messages": [{"role": "user", "content": it["prompt"]}],
                "temperature": 0.0,
                "max_tokens": 48,
            }).encode("utf-8")
            try:
                req = urllib.request.Request(f"{base}/v1/chat/completions", data=chat_payload, headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=req_timeout) as r:
                    body = json.loads(r.read().decode("utf-8"))
                out_txt = str(body["choices"][0]["message"].get("content") or "")
            except Exception:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    comp_payload = json.dumps({
                        "prompt": it["prompt"],
                        "temperature": 0.0,
                        "max_tokens": 48,
                    }).encode("utf-8")
                    req = urllib.request.Request(f"{base}/v1/completions", data=comp_payload, headers={"Content-Type": "application/json"}, method="POST")
                    with urllib.request.urlopen(req, timeout=max(1.0, min(180.0, remaining))) as r:
                        body = json.loads(r.read().decode("utf-8"))
                    out_txt = str(body["choices"][0].get("text") or "")
                except Exception:
                    out_txt = ""
            responses.append({"id": it["id"], "output": out_txt})
finally:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    log_fh.close()

if responses:
    (out_p / "eval_responses.json").write_text(json.dumps(responses, indent=2), encoding="utf-8")
PY
        if [[ -s "${OUT_DIR}/eval_responses.json" ]]; then
          DET="$(python3 -c "import json,pathlib; d=json.loads(pathlib.Path('${OUT_DIR}/jero_diag_stdout.json').read_text()); print('true' if d.get('determinism_verified') else 'false')" 2>/dev/null || echo 'false')"
          DIGEST="$(python3 -c "import json,pathlib; d=json.loads(pathlib.Path('${OUT_DIR}/jero_diag_stdout.json').read_text()); print(d.get('token_digest') or '')" 2>/dev/null || echo '')"
          "${MU_BENCH_AI_PIN}" score-eval \
            --dataset "${MU_BENCH_EVAL_DATASET}" \
            --responses "${OUT_DIR}/eval_responses.json" \
            --repeats "${REPEATS}" \
            --deterministic "${DET}" \
            --digest "${DIGEST}" \
            --out "${OUT_DIR}/verification.json" || true
        fi
      fi
      if [[ ! -s "${OUT_DIR}/verification.json" && ! -s "${OUT_DIR}/jero_eval.json" ]]; then
        if command -v timeout >/dev/null 2>&1; then
          timeout --signal=TERM --kill-after=15s "${EVAL_TIMEOUT}" \
            "${JERO_CMD[@]}" \
            --model "${MODEL_FILE}" \
            --eval-suite all \
            --eval-dataset "${MU_BENCH_EVAL_DATASET}" \
            --n-ctx 512 \
            --max-tokens 48 \
            --export-eval "${OUT_DIR}/jero_eval.json" \
            --json \
            ${FLAGS[@]+"${FLAGS[@]}"} > /dev/null 2> "${OUT_DIR}/jero_eval_stderr.log" || true
        else
          mu_run_with_rss "${OUT_DIR}/eval_time_v.log" \
            "${JERO_CMD[@]}" \
            --model "${MODEL_FILE}" \
            --eval-suite all \
            --eval-dataset "${MU_BENCH_EVAL_DATASET}" \
            --n-ctx 512 \
            --max-tokens 48 \
            --export-eval "${OUT_DIR}/jero_eval.json" \
            --json \
            ${FLAGS[@]+"${FLAGS[@]}"} > /dev/null 2> "${OUT_DIR}/jero_eval_stderr.log" || true
        fi
      fi
    fi
    set -e
    ;;
  measure)
    python3 - "${OUT_DIR}/raw_exec.json" "${OUT_DIR}/stage_metrics.json" "${MU_BENCH_SIZE_GIB:-0}" "${MU_BENCH_ACTIVE_PARAMS_B:-0}" "${MU_BENCH_PROMPT_TOKENS:-128}" "${MU_BENCH_GEN_TOKENS:-64}" "${MU_BENCH_REPEATS:-3}" "${OUT_DIR}/jero_eval.json" "${OUT_DIR}/verification.json" <<'PY'
import json, pathlib, sys
raw = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
out_p = pathlib.Path(sys.argv[2])
size_gib = float(sys.argv[3])
active_b = float(sys.argv[4])
p_tok = int(sys.argv[5])
g_tok = int(sys.argv[6])
repeats = int(sys.argv[7])
eval_p = pathlib.Path(sys.argv[8])
verif_p = pathlib.Path(sys.argv[9])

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

if raw.get("mode") == "media_parity":
    wall_ms = float(raw.get("wall_ms", 0.0))
    raw_synth_ms = float(payload.get("synthesis_ms") or raw.get("synthesis_ms") or 0.0)
    synth_ms = raw_synth_ms if raw_synth_ms > 0.0 else wall_ms
    rss_mib = float(raw.get("peak_rss_mib", 0.0))
    primary_unit = str(raw.get("primary_unit") or "items_per_sec")
    primary_tput = float(raw.get("primary_throughput", 0.0))
    media_kind = str(raw.get("media_kind") or payload.get("media_kind") or "media")
    modality = str(raw.get("modality") or "")
    model_id = str(raw.get("model_id") or media_kind)
    all_finite = bool(payload.get("all_finite", False))
    psnr_db = float(payload.get("psnr_db", 0.0))
    digest = payload.get("sha256")

    def mstat(v):
        v = float(v)
        return {"mean": v, "stddev": 0.0, "min": v, "max": v, "p50": v, "p95": v, "samples": 1}

    verif_item = {
        "id": f"{model_id}_{media_kind}",
        "output": json.dumps(payload, sort_keys=True),
        "passed": all_finite,
        "metric_name": "psnr_db",
        "metric_value": psnr_db,
        "threshold": 30.0,
        "artifacts": [],
    }
    if modality in (
        "text_to_speech",
        "text_to_audio",
        "text_to_graphic_raster",
        "text_to_graphic_vector",
        "text_to_video",
        "geometry_3d",
    ):
        verif_item["modality"] = modality
    doc = {
        "status": "supported",
        "diagnostic": None,
        "stages": {
            "load": {"load_ms": mstat(0.0), "repack_ms": None, "weights_mib": size_gib * 1024.0, "peak_rss_mib": rss_mib},
            "prefill": {"prompt_tokens": 0, "ttft_ms": mstat(0.0), "prefill_ms": mstat(0.0), "prefill_tok_per_s": mstat(0.0)},
            "compute": {"forward_ms_per_token": 0.0, "effective_mem_bw_gbps": 0.0, "estimated_gops": 0.0, "encode_latency_ms": None, "items_per_s": primary_tput if primary_unit == "items_per_sec" else None},
            "decode": {"generated_tokens": 0, "decode_ms": mstat(synth_ms), "tpot_ms": mstat(0.0), "decode_tok_per_s": mstat(0.0)},
            "modality_pipeline": {
                "primary_unit": primary_unit,
                "primary_throughput": mstat(primary_tput),
                "synthesis_decode_ms": synth_ms,
            },
        },
        "verification": {
            "repeats": 1,
            "deterministic": all_finite,
            "greedy_token_digest": digest,
            "items": [verif_item],
        },
    }
    out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    sys.exit(0)

stats = payload.get("statistics") or {}
ttft_s = stats.get("ttft_ms") or {}
pref_s = stats.get("prefill_tokens_per_sec") or {}
dec_s = stats.get("decode_tokens_per_sec") or {}

ttft_mean = float(ttft_s.get("mean", payload.get("ttft_ms_mean", payload.get("ttft_ms", 0.0))))
ttft_std = float(ttft_s.get("stddev", payload.get("ttft_ms_std", 0.0)))
pref_mean = float(pref_s.get("mean", payload.get("prefill_tok_per_s_mean", payload.get("prefill_tps", 0.0))))
pref_std = float(pref_s.get("stddev", payload.get("prefill_tok_per_s_std", 0.0)))
dec_mean = float(dec_s.get("mean", payload.get("decode_tok_per_s_mean", payload.get("decode_tps", 0.0))))
dec_std = float(dec_s.get("stddev", payload.get("decode_tok_per_s_std", 0.0)))
load_ms = float(payload.get("load_ms_mean", payload.get("load_ms", payload.get("mlock_ms", 0.0))))
rss_mib = float(raw.get("peak_rss_mib") or payload.get("peak_rss_mib", 0.0))
det = bool(payload.get("determinism_verified", False))
digest = payload.get("token_digest")
p_actual = int(payload.get("prompt_tokens") or p_tok)
g_actual = int(payload.get("generated_tokens") or g_tok)
n_samples = int(payload.get("repeat_count") or repeats)

tpot = (1000.0 / dec_mean) if dec_mean > 0 else 0.0
pref_ms = float(payload.get("prefill_latency_ms") or ((1000.0 * p_actual / pref_mean) if pref_mean > 0 else ttft_mean))
dec_ms = float(payload.get("decode_latency_ms") or ((1000.0 * g_actual / dec_mean) if dec_mean > 0 else 0.0))
bw = size_gib * 1.073741824 * dec_mean if size_gib > 0 and dec_mean > 0 else 0.0
gops = 2.0 * active_b * pref_mean if active_b > 0 and pref_mean > 0 else 0.0

encode_latency_ms = payload.get("encode_latency_ms")
if encode_latency_ms is None and isinstance(stats.get("encode_latency_ms"), dict):
    encode_latency_ms = stats["encode_latency_ms"].get("mean")
items_per_s = payload.get("items_per_s")
if items_per_s is None and isinstance(stats.get("items_per_s"), dict):
    items_per_s = stats["items_per_s"].get("mean")
if encode_latency_ms is None and pref_ms > 0 and payload.get("non_causal"):
    encode_latency_ms = pref_ms
if items_per_s is None and encode_latency_ms and float(encode_latency_ms) > 0:
    items_per_s = 1000.0 / float(encode_latency_ms)
encode_latency_ms = float(encode_latency_ms) if encode_latency_ms is not None else None
items_per_s = float(items_per_s) if items_per_s is not None else None

def stat(m, s=0.0, metric_obj=None):
    if isinstance(metric_obj, dict) and metric_obj:
        mn = float(metric_obj.get("min", max(0.0, m - s)))
        mx = float(metric_obj.get("max", m + s))
        med = float(metric_obj.get("median", m))
        return {"mean": m, "stddev": s, "min": mn, "max": mx, "p50": med, "p95": mx, "samples": n_samples}
    return {"mean": m, "stddev": s, "min": max(0.0, m - s), "max": m + s, "p50": m, "p95": m + s, "samples": n_samples}

verif = None
if verif_p.is_file():
    try:
        cand = json.loads(verif_p.read_text(encoding="utf-8"))
        if isinstance(cand, dict):
            cand["repeats"] = n_samples
            cand["deterministic"] = det
            if digest is not None:
                cand["greedy_token_digest"] = digest
            verif = cand
    except Exception:
        verif = None

if verif is None:
    pillar_pcts = {}
    eval_passed = None
    eval_total = None
    cap_score = None
    if eval_p.is_file():
        try:
            ev = json.loads(eval_p.read_text(encoding="utf-8"))
            cats = ev.get("categories") or []
            passed_sum = 0
            total_sum = 0
            for c in cats:
                suite = str(c.get("suite", "")).strip()
                tot = int(c.get("items_evaluated") or 0)
                pas = int(c.get("items_passed") or 0)
                if suite and tot > 0:
                    pillar_pcts[suite] = (pas / tot) * 100.0
                    passed_sum += pas
                    total_sum += tot
            if pillar_pcts:
                cap_score = sum(pillar_pcts.values()) / len(pillar_pcts)
                eval_passed = passed_sum
                eval_total = total_sum
        except Exception:
            pass
    verif = {
        "repeats": n_samples,
        "deterministic": det,
        "greedy_token_digest": digest,
        "capability_score_pct": cap_score,
        "mmlu_pro_pct": pillar_pcts.get("mmlu_pro"),
        "gsm8k_pct": pillar_pcts.get("gsm8k"),
        "humaneval_pct": pillar_pcts.get("humaneval"),
        "ifeval_pct": pillar_pcts.get("ifeval"),
        "truthfulqa_pct": pillar_pcts.get("truthfulqa"),
        "eval_items_passed": eval_passed,
        "eval_items_total": eval_total,
    }

doc = {
    "status": "supported",
    "diagnostic": None,
    "stages": {
        "load": {"load_ms": stat(load_ms), "repack_ms": None, "weights_mib": size_gib * 1024.0, "peak_rss_mib": rss_mib},
        "prefill": {"prompt_tokens": p_actual, "ttft_ms": stat(ttft_mean, ttft_std, ttft_s), "prefill_ms": stat(pref_ms), "prefill_tok_per_s": stat(pref_mean, pref_std, pref_s)},
        "compute": {"forward_ms_per_token": tpot, "effective_mem_bw_gbps": bw, "estimated_gops": gops, "encode_latency_ms": stat(encode_latency_ms) if encode_latency_ms is not None else None, "items_per_s": items_per_s},
        "decode": {"generated_tokens": g_actual, "decode_ms": stat(dec_ms), "tpot_ms": stat(tpot), "decode_tok_per_s": stat(dec_mean, dec_std, dec_s)},
    },
    "verification": verif,
}
if isinstance(payload.get("modality_pipeline"), dict):
    doc["stages"]["modality_pipeline"] = payload["modality_pipeline"]
out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
PY
    ;;
  *)
    echo "Unknown workflow command: ${CMD}" >&2
    exit 2
    ;;
esac
