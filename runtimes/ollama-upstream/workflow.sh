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
    if [[ -x "/usr/bin/gcc" && -x "/usr/bin/g++" ]]; then
      export CC="/usr/bin/gcc"
      export CXX="/usr/bin/g++"
    else
      mu_detect_cc_cxx
    fi
    if [[ -f "${BUILD_DIR}/CMakeCache.txt" ]] && ! grep -q "CMAKE_C_COMPILER:.*=${CC}$" "${BUILD_DIR}/CMakeCache.txt"; then
      rm -rf "${BUILD_DIR}"
    fi
    SHA_SHORT="$(git -C "${SRC_DIR}" rev-parse --short=8 HEAD)"
    cmake -G Ninja -S "${SRC_DIR}" -B "${BUILD_DIR}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER="${CC}" \
      -DCMAKE_CXX_COMPILER="${CXX}" \
      -DOLLAMA_VERSION="0.0.0-git-${SHA_SHORT}" \
      -DOLLAMA_GO_OUTPUT="${BUILD_DIR}/ollama" \
      -DCMAKE_SYSTEM_IGNORE_PATH="/usr/local;/usr/local/lib;/usr/local/include"
    cmake --build "${BUILD_DIR}" --target ollama-local -j "$(nproc)"
    ;;
  install)
    if [[ -x "${BUILD_DIR}/ollama" ]]; then
      install -m 755 "${BUILD_DIR}/ollama" "${STAGE_DIR}/bin/ollama"
    elif [[ -x "${SRC_DIR}/ollama" ]]; then
      install -m 755 "${SRC_DIR}/ollama" "${STAGE_DIR}/bin/ollama"
    else
      echo "ollama binary missing after build in ${BUILD_DIR} or ${SRC_DIR}" >&2
      exit 1
    fi
    if [[ ! -d "${BUILD_DIR}/lib/ollama" ]]; then
      echo "ollama native runner payload missing in ${BUILD_DIR}/lib/ollama" >&2
      exit 1
    fi
    rm -rf "${STAGE_DIR}/lib/ollama"
    cp -a "${BUILD_DIR}/lib/ollama" "${STAGE_DIR}/lib/ollama"
    if strings "${STAGE_DIR}/bin/ollama" "${STAGE_DIR}/lib/ollama/"*.so* 2>/dev/null | grep -q "CPU_RISCV64_SPACEMIT"; then
      echo "ERROR: CPU_RISCV64_SPACEMIT leaked into upstream ollama build!" >&2
      exit 1
    fi
    ;;
  configure)
    if [[ -x "/usr/bin/gcc" && -x "/usr/bin/g++" ]]; then
      export CC="/usr/bin/gcc"
      export CXX="/usr/bin/g++"
    else
      mu_detect_cc_cxx
    fi
    GO_VER="$(go version 2>/dev/null || echo 'go')"
    CC_VER="$("${CC}" --version 2>/dev/null | head -n1 || echo "${CC}")"
    mu_emit_technical_config "${OUT_DIR}/technical_config.json" "${GO_VER} + ${CC_VER}" \
      '["-DCMAKE_BUILD_TYPE=Release","ollama-local"]' \
      "${MU_BENCH_RUNTIME_FLAGS_JSON:-[]}"
    ;;
  execute)
    TAG="${MU_BENCH_OLLAMA_TAG:-}"
    MODEL_FILE=""
    if [[ -n "${TAG}" ]]; then
      mu_resolve_model_gguf "" "${TAG}" >/dev/null || true
    else
      MODEL_FILE="$(mu_resolve_model_gguf "${MU_BENCH_MODEL_PATH:-}" "" || true)"
      if [[ -z "${MODEL_FILE}" ]]; then
        echo '{"status":"skipped","diagnostic":"checkpoint file not staged and no ollama_tag"}' > "${OUT_DIR}/raw_exec.json"
        exit 0
      fi
    fi
    OLLAMA_HOME="${MU_BENCH_MODEL_DIR:-${MU_BENCH_WORK_DIR}/models}"
    export OLLAMA_MODELS="${OLLAMA_HOME}/ollama"
    [[ -d "${OLLAMA_HOME}/blobs" ]] && export OLLAMA_MODELS="${OLLAMA_HOME}"
    PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
    export OLLAMA_HOST="127.0.0.1:${PORT}"
    export OLLAMA_NUM_PARALLEL=1
    export OLLAMA_MAX_LOADED_MODELS=1
    export OLLAMA_KV_CACHE_TYPE=f16
    export OLLAMA_VULKAN=0
    export GGML_VULKAN=0
    export OLLAMA_KEEP_ALIVE=5m
    export LD_LIBRARY_PATH="${STAGE_DIR}/lib:${STAGE_DIR}/lib/ollama:${LD_LIBRARY_PATH:-}"

    rm -f "${OUT_DIR}/eval_responses.json" "${OUT_DIR}/verification.json" "${OUT_DIR}/eval_meta.json"
    mu_run_pinned "${STAGE_DIR}/bin/ollama" serve > "${OUT_DIR}/ollama_serve.log" 2>&1 &
    SRV_PID=$!
    trap 'mu_kill_process_tree "${SRV_PID}" 2>/dev/null || true; wait "${SRV_PID}" 2>/dev/null || true' EXIT

    python3 - "${PORT}" "${TAG}" "${MODEL_FILE}" "${STAGE_DIR}/bin/ollama" "${OUT_DIR}" "${MU_BENCH_N_CTX:-2048}" "${MU_BENCH_THREADS:-8}" "${MU_BENCH_GEN_TOKENS:-64}" "${MU_BENCH_REPEATS:-3}" "${SRV_PID}" "${OUT_DIR}/raw_exec.json" "${MU_BENCH_EVAL_DATASET:-}" "${OUT_DIR}/eval_responses.json" "${OUT_DIR}/eval_meta.json" <<'PY'
import hashlib, json, os, pathlib, re, subprocess, sys, time, urllib.error, urllib.request
port, tag, model_file, ollama_bin, out_dir, n_ctx, threads, gen_tok, repeats, srv_pid, out_p, ds_raw, eval_resp_raw, eval_meta_raw = (
    int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], pathlib.Path(sys.argv[5]),
    int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8]), int(sys.argv[9]), int(sys.argv[10]),
    pathlib.Path(sys.argv[11]), sys.argv[12], pathlib.Path(sys.argv[13]), pathlib.Path(sys.argv[14])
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

def strip_ansi(text):
    cleaned = re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]", "", text)
    cleaned = re.sub(r"[\r\x00-\x08\x0b\x0c\x0e-\x1f]", " ", cleaned)
    return " ".join(cleaned.split())

def sample_tree_rss_mib(root_pid):
    children = {}
    proc_stats = {}
    try:
        entries = list(pathlib.Path("/proc").iterdir())
    except Exception:
        return 0.0
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            txt = (entry / "status").read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        ppid = None
        hwm_kb = 0
        rss_kb = 0
        for ln in txt.splitlines():
            if ln.startswith("PPid:"):
                ppid = int(ln.split()[1])
            elif ln.startswith("VmHWM:"):
                hwm_kb = int(ln.split()[1])
            elif ln.startswith("VmRSS:"):
                rss_kb = int(ln.split()[1])
        if ppid is not None:
            children.setdefault(ppid, []).append(pid)
        proc_stats[pid] = max(hwm_kb, rss_kb)
    seen = set()
    stack = [root_pid]
    total_kb = 0
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        total_kb += proc_stats.get(cur, 0)
        stack.extend(children.get(cur, ()))
    return total_kb / 1024.0

temp_tag = None
modelfile_path = None
active_tag = tag
trials = []
err = ""
rss_mib = 0.0
det = False
digest = None

try:
    if not active_tag:
        stem = pathlib.Path(model_file).stem.lower()
        slug = re.sub(r"[^a-z0-9_.-]+", "-", stem).strip("-") or "local-gguf"
        temp_tag = f"bench-local:{slug}-{os.getpid()}"
        modelfile_path = out_dir / "bench.Modelfile"
        modelfile_path.write_text(f"FROM {model_file}\n", encoding="utf-8")
        res = subprocess.run(
            [ollama_bin, "create", temp_tag, "-f", str(modelfile_path)],
            capture_output=True,
            text=True,
            timeout=900,
        )
        if res.returncode != 0:
            err = strip_ansi((res.stderr or res.stdout or "").strip())[:320]
            temp_tag = None
        else:
            active_tag = temp_tag

    if active_tag and not err:
        for _ in range(repeats):
            req = urllib.request.Request(
                f"{base}/api/generate",
                data=json.dumps({
                    "model": active_tag,
                    "prompt": "Explain RISC-V vector length-agnostic execution on heterogeneous clusters.",
                    "stream": False,
                    "think": False,
                    "options": {"temperature": 0.0, "seed": 42, "num_ctx": n_ctx, "num_predict": gen_tok, "num_thread": threads},
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    trials.append(json.loads(r.read().decode("utf-8")))
            except urllib.error.HTTPError as e:
                err = strip_ansi(e.read().decode("utf-8", errors="replace"))[:320]
                break
            except Exception as e:
                err = strip_ansi(str(e))[:320]
                break

        trial_texts = [str(t.get("response") or "") for t in trials]
        det = len(trial_texts) >= 2 and all(x == trial_texts[0] for x in trial_texts) and bool(trial_texts[0])
        digest = hashlib.sha256(trial_texts[0].encode("utf-8")).hexdigest()[:16] if trial_texts and trial_texts[0] else None

        if len(trials) == repeats and ds_raw and pathlib.Path(ds_raw).is_file():
            items = [json.loads(ln) for ln in pathlib.Path(ds_raw).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
            responses = []
            for it in items:
                out_txt = ""
                try:
                    chat_req = urllib.request.Request(
                        f"{base}/api/chat",
                        data=json.dumps({
                            "model": active_tag,
                            "messages": [{"role": "user", "content": it["prompt"]}],
                            "stream": False,
                            "think": False,
                            "options": {"temperature": 0.0, "seed": 42, "num_ctx": 512, "num_predict": 48, "num_thread": threads},
                        }).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(chat_req, timeout=180) as r:
                        body = json.loads(r.read().decode("utf-8"))
                    out_txt = str((body.get("message") or {}).get("content") or "")
                except Exception:
                    try:
                        gen_req = urllib.request.Request(
                            f"{base}/api/generate",
                            data=json.dumps({
                                "model": active_tag,
                                "prompt": it["prompt"],
                                "stream": False,
                                "think": False,
                                "options": {"temperature": 0.0, "seed": 42, "num_ctx": 512, "num_predict": 48, "num_thread": threads},
                            }).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(gen_req, timeout=180) as r:
                            body = json.loads(r.read().decode("utf-8"))
                        out_txt = str(body.get("response") or "")
                    except Exception:
                        out_txt = ""
                responses.append({"id": it["id"], "output": out_txt})
            if responses:
                eval_resp_raw.write_text(json.dumps(responses, indent=2), encoding="utf-8")
                eval_meta_raw.write_text(json.dumps({"deterministic": det, "digest": digest or ""}), encoding="utf-8")

    rss_mib = sample_tree_rss_mib(srv_pid)
finally:
    if active_tag:
        try:
            unload_req = urllib.request.Request(
                f"{base}/api/generate",
                data=json.dumps({"model": active_tag, "prompt": "", "keep_alive": 0}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(unload_req, timeout=5).read()
        except Exception:
            pass
    if temp_tag:
        try:
            subprocess.run([ollama_bin, "rm", temp_tag], capture_output=True, timeout=120)
        except Exception:
            pass
    if modelfile_path and modelfile_path.exists():
        try:
            modelfile_path.unlink()
        except Exception:
            pass
    # Terminate all descendant runner/llama-server processes and the server root cleanly.
    try:
        import signal as _sig
        children_map = {}
        for entry in pathlib.Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            p = int(entry.name)
            try:
                txt = (entry / "status").read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            for ln in txt.splitlines():
                if ln.startswith("PPid:"):
                    children_map.setdefault(int(ln.split()[1]), []).append(p)
                    break
        kill_order = []
        seen_pids = set()
        def _dfs(cur):
            if cur in seen_pids:
                return
            seen_pids.add(cur)
            for ch in children_map.get(cur, ()):
                _dfs(ch)
            kill_order.append(cur)
        _dfs(srv_pid)
        for p in kill_order:
            try:
                os.kill(p, _sig.SIGKILL)
            except Exception:
                pass
    except Exception:
        pass

out_p.write_text(json.dumps({"exit_code": 0 if len(trials) == repeats else 1, "trials": trials, "peak_rss_mib": rss_mib, "deterministic": det, "greedy_token_digest": digest, "stderr": err}, indent=2), encoding="utf-8")
PY
    if [[ -s "${OUT_DIR}/eval_responses.json" && -n "${MU_BENCH_EVAL_DATASET:-}" && -f "${MU_BENCH_EVAL_DATASET}" && -n "${MU_BENCH_AI_PIN:-}" && -x "${MU_BENCH_AI_PIN}" ]]; then
      DET="$(python3 -c "import json; print('true' if json.load(open('${OUT_DIR}/eval_meta.json')).get('deterministic') else 'false')")"
      DIGEST="$(python3 -c "import json; print(json.load(open('${OUT_DIR}/eval_meta.json')).get('digest',''))")"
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
    python3 - "${OUT_DIR}/raw_exec.json" "${OUT_DIR}/stage_metrics.json" "${MU_BENCH_SIZE_GIB:-0}" "${MU_BENCH_ACTIVE_PARAMS_B:-0}" "${MU_BENCH_PROMPT_TOKENS:-128}" "${MU_BENCH_GEN_TOKENS:-64}" "${OUT_DIR}/verification.json" <<'PY'
import json, math, pathlib, sys
raw = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
out_p = pathlib.Path(sys.argv[2])
size_gib = float(sys.argv[3])
active_b = float(sys.argv[4])
p_tok = int(sys.argv[5])
g_tok = int(sys.argv[6])
verif_p = pathlib.Path(sys.argv[7])

if raw.get("status") == "skipped":
    out_p.write_text(json.dumps({"status": "skipped", "diagnostic": raw.get("diagnostic")}), encoding="utf-8")
    sys.exit(0)

trials = raw.get("trials") or []
err = raw.get("stderr", "")
if raw.get("exit_code", 1) != 0 or not trials:
    lower = err.lower()
    if "quant" in lower or "ggml_type" in lower:
        st = "unsupported_quant"
    elif "unknown" in lower or "unsupported" in lower or "missing tensor" in lower:
        st = "unsupported_arch"
    else:
        st = "runtime_error"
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

verif = None
if verif_p.is_file():
    try:
        verif = json.loads(verif_p.read_text(encoding="utf-8"))
    except Exception:
        verif = None
if verif is None and "deterministic" in raw:
    verif = {
        "repeats": len(trials),
        "deterministic": bool(raw.get("deterministic", False)),
        "greedy_token_digest": raw.get("greedy_token_digest"),
        "capability_score_pct": None,
    }

doc = {
    "status": "supported",
    "diagnostic": None,
    "stages": {
        "load": {"load_ms": stats(loads), "repack_ms": None, "weights_mib": size_gib * 1024.0, "peak_rss_mib": rss_mib},
        "prefill": {"prompt_tokens": p_tok, "ttft_ms": stats(p_ms), "prefill_ms": stats(p_ms), "prefill_tok_per_s": p_st},
        "compute": {"forward_ms_per_token": (1000.0 / d_st["mean"]) if d_st["mean"] > 0 else 0.0, "effective_mem_bw_gbps": bw, "estimated_gops": gops, "encode_latency_ms": None, "items_per_s": None},
        "decode": {"generated_tokens": g_tok, "decode_ms": stats(d_ms), "tpot_ms": stats(tpot or [0.0]), "decode_tok_per_s": d_st},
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
