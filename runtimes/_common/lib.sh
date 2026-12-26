#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Shared helper functions for mu-bench per-runtime lifecycle workflows.

set -euo pipefail

mu_git_fetch_branch() {
  local repo_url="$1"
  local branch="$2"
  local dest="$3"

  if [[ -d "${dest}/.git" ]]; then
    git -C "${dest}" remote set-url origin "${repo_url}"
    git -C "${dest}" fetch --depth 1 origin "${branch}"
    git -C "${dest}" checkout -f FETCH_HEAD
    git -C "${dest}" clean -fdx
  else
    rm -rf "${dest}"
    mkdir -p "$(dirname "${dest}")"
    git clone --depth 1 --branch "${branch}" "${repo_url}" "${dest}"
  fi
}

mu_emit_git_provenance() {
  local src_dir="$1"
  local repo_url="$2"
  local branch="$3"
  local out_json="$4"
  local lock_rel="${5:-}"
  local companions_json="${6:-}"
  if [[ -z "${companions_json}" ]]; then
    companions_json="{}"
  fi

  local sha short_sha ts clean_url tree_url archive_url
  sha="$(git -C "${src_dir}" rev-parse HEAD)"
  short_sha="$(git -C "${src_dir}" rev-parse --short=8 HEAD)"
  ts="$(git -C "${src_dir}" show -s --format=%cI HEAD)"
  clean_url="${repo_url%.git}"
  tree_url="${clean_url}/tree/${sha}"
  archive_url="${clean_url}/archive/${sha}.tar.gz"

  python3 - "$out_json" "$repo_url" "$branch" "$sha" "$short_sha" "$ts" "$tree_url" "$archive_url" "$lock_rel" "$companions_json" <<'PY'
import json, sys
(
    out_json, repo_url, branch, sha, short_sha, ts,
    tree_url, archive_url, lock_rel, companions_raw
) = sys.argv[1:11]
companions = json.loads(companions_raw) if companions_raw else {}
doc = {
    "repo_url": repo_url,
    "branch": branch,
    "commit_sha": sha,
    "short_sha": short_sha,
    "commit_timestamp_utc": ts,
    "tree_url": tree_url,
    "archive_url": archive_url,
    "companion_commits": companions,
    "lockfile_rel_path": lock_rel if lock_rel else None,
    "patches_applied": [],
}
with open(out_json, "w", encoding="utf-8") as fh:
    json.dump(doc, fh, indent=2)
PY
}

mu_resolve_model_gguf() {
  local model_path="${1:-}"
  local ollama_tag="${2:-}"
  local model_dir="${MU_BENCH_MODEL_DIR:-}"

  if [[ -n "${model_path}" && -f "${model_path}" ]]; then
    printf '%s\n' "${model_path}"
    return 0
  fi
  if [[ -n "${model_path}" && -f "${model_path%.gguf}_pure_q8_0.gguf" ]]; then
    printf '%s\n' "${model_path%.gguf}_pure_q8_0.gguf"
    return 0
  fi

  if [[ -n "${ollama_tag}" && -n "${model_dir}" ]]; then
    local blob
    blob="$(_mu_lookup_ollama_gguf_blob "${model_dir}" "${ollama_tag}" || true)"
    if [[ -n "${blob}" && -f "${blob}" ]]; then
      printf '%s\n' "${blob}"
      return 0
    fi
    if [[ "${MU_BENCH_AUTO_PULL:-1}" == "1" && -w "${model_dir}" ]]; then
      mu_pull_ollama_tag_if_missing "${model_dir}" "${ollama_tag}" || true
      blob="$(_mu_lookup_ollama_gguf_blob "${model_dir}" "${ollama_tag}" || true)"
      if [[ -n "${blob}" && -f "${blob}" ]]; then
        printf '%s\n' "${blob}"
        return 0
      fi
    fi
  fi

  return 1
}

mu_resolve_model_artifact() {
  local model_path="${1:-}"
  local ollama_tag="${2:-}"

  if [[ -n "${model_path}" ]]; then
    if [[ -f "${model_path}" ]]; then
      printf '%s\n' "${model_path}"
      return 0
    fi
    if [[ -d "${model_path}" ]]; then
      if [[ -f "${model_path}/model.safetensors.index.json" ]]; then
        printf '%s\n' "${model_path}/model.safetensors.index.json"
        return 0
      fi
      if [[ -f "${model_path}/pipeline_manifest.json" ]]; then
        printf '%s\n' "${model_path}/pipeline_manifest.json"
        return 0
      fi
      printf '%s\n' "${model_path}"
      return 0
    fi
    local stem="${model_path%.*}"
    for ext in safetensors onnx gguf; do
      if [[ -f "${stem}.${ext}" ]]; then
        printf '%s\n' "${stem}.${ext}"
        return 0
      fi
    done
  fi

  mu_resolve_model_gguf "${model_path}" "${ollama_tag}"
}

_mu_lookup_ollama_gguf_blob() {
  local model_dir="$1"
  local ollama_tag="$2"
  python3 - "$model_dir" "$ollama_tag" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
tag = sys.argv[2]
repo, _, variant = tag.partition(":")
variant = variant or "latest"
parts = repo.split("/")
if len(parts) == 1:
    rel_v1 = pathlib.Path("registry.ollama.ai") / "library" / parts[0] / variant
    rel_v2 = pathlib.Path("ollama.com") / "library" / parts[0] / variant
elif len(parts) == 2:
    rel_v1 = pathlib.Path("registry.ollama.ai") / parts[0] / parts[1] / variant
    rel_v2 = pathlib.Path("ollama.com") / parts[0] / parts[1] / variant
else:
    rel_v1 = pathlib.Path(*parts) / variant
    rel_v2 = pathlib.Path(*parts) / variant

candidates = [
    root / "manifests" / rel_v1,
    root / "ollama" / "manifests" / rel_v1,
    root / "manifests-v2" / rel_v2,
    root / "ollama" / "manifests-v2" / rel_v2,
]
for base in candidates:
    if base.is_file():
        data = json.loads(base.read_text(encoding="utf-8"))
        for layer in data.get("layers", []):
            if str(layer.get("mediaType", "")).startswith("application/vnd.ollama.image.model"):
                digest = layer["digest"].replace(":", "-")
                for blob_dir in [root / "blobs", root / "ollama" / "blobs"]:
                    cand = blob_dir / digest
                    if cand.is_file():
                        print(cand)
                        sys.exit(0)
PY
}

mu_kill_process_tree() {
  local root_pid="${1:-}"
  [[ -z "${root_pid}" ]] && return 0
  python3 - "${root_pid}" <<'PY'
import os, pathlib, signal, subprocess, sys, time

root_pid = int(sys.argv[1])

def collect_tree(pid):
    children = {}
    proc_dir = pathlib.Path("/proc")
    if proc_dir.is_dir():
        for entry in proc_dir.iterdir():
            if not entry.name.isdigit():
                continue
            p = int(entry.name)
            try:
                txt = (entry / "status").read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            for ln in txt.splitlines():
                if ln.startswith("PPid:"):
                    ppid = int(ln.split()[1])
                    children.setdefault(ppid, []).append(p)
                    break
        order = []
        seen = set()
        def dfs(cur):
            if cur in seen:
                return
            seen.add(cur)
            for ch in children.get(cur, ()):
                dfs(ch)
            order.append(cur)
        dfs(pid)
        return order

    order = []
    seen = set()
    def dfs_pgrep(cur):
        if cur in seen:
            return
        seen.add(cur)
        try:
            out = subprocess.check_output(["pgrep", "-P", str(cur)], text=True, stderr=subprocess.DEVNULL)
            for ln in out.splitlines():
                if ln.strip().isdigit():
                    dfs_pgrep(int(ln.strip()))
        except Exception:
            pass
        order.append(cur)
    dfs_pgrep(pid)
    return order

for sig, wait_s in ((signal.SIGTERM, 0.5), (signal.SIGKILL, 0.0)):
    pids = collect_tree(root_pid)
    alive = False
    for p in pids:
        try:
            os.kill(p, sig)
            alive = True
        except ProcessLookupError:
            pass
        except PermissionError:
            pass
    if wait_s > 0 and alive:
        time.sleep(wait_s)
PY
}

mu_pull_ollama_tag_if_missing() {
  local model_dir="$1"
  local ollama_tag="$2"
  local ollama_bin=""
  for cand in \
    "/usr/local/bin/ollama" \
    "${MU_BENCH_STAGE_DIR:-}/bin/ollama" \
    "$(command -v ollama 2>/dev/null || true)"; do
    if [[ -n "${cand}" && -x "${cand}" ]]; then
      ollama_bin="${cand}"
      break
    fi
  done
  [[ -z "${ollama_bin}" ]] && return 1

  local port
  port="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
  OLLAMA_MODELS="${model_dir}" \
  OLLAMA_HOST="127.0.0.1:${port}" \
  OLLAMA_VULKAN=0 \
  GGML_VULKAN=0 \
    "${ollama_bin}" serve >/dev/null 2>&1 &
  local pull_pid=$!
  python3 - "${port}" "${ollama_tag}" <<'PY' || { mu_kill_process_tree "${pull_pid}" || true; wait "${pull_pid}" 2>/dev/null || true; return 1; }
import json, sys, time, urllib.request
port, tag = int(sys.argv[1]), sys.argv[2]
base = f"http://127.0.0.1:{port}"
ready = False
for _ in range(60):
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=2) as r:
            if r.status == 200:
                ready = True
                break
    except Exception:
        time.sleep(0.3)
if not ready:
    sys.exit(1)
req = urllib.request.Request(
    f"{base}/api/pull",
    data=json.dumps({"name": tag, "stream": False}).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=1800) as r:
    body = json.loads(r.read().decode("utf-8", errors="replace"))
    if body.get("error"):
        sys.exit(1)
PY
  mu_kill_process_tree "${pull_pid}" || true
  wait "${pull_pid}" 2>/dev/null || true
}

mu_detect_cc_cxx() {
  if [[ -x "/opt/llvm-24/bin/clang" && -x "/opt/llvm-24/bin/clang++" ]]; then
    export CC="/opt/llvm-24/bin/clang"
    export CXX="/opt/llvm-24/bin/clang++"
  elif command -v gcc >/dev/null 2>&1 && command -v g++ >/dev/null 2>&1; then
    export CC="$(command -v gcc)"
    export CXX="$(command -v g++)"
  elif [[ -x "/opt/gcc-17/bin/gcc" && -x "/opt/gcc-17/bin/g++" ]]; then
    export CC="/opt/gcc-17/bin/gcc"
    export CXX="/opt/gcc-17/bin/g++"
  else
    export CC="${CC:-cc}"
    export CXX="${CXX:-c++}"
  fi
}

mu_emit_technical_config() {
  local out_json="$1"
  local compiler_banner="$2"
  local compile_flags_json="$3"
  local runtime_flags_json="$4"

  python3 - "$out_json" "$compiler_banner" "$compile_flags_json" "$runtime_flags_json" <<'PY'
import json, os, platform, subprocess, sys
out_json, cc_banner, cflags_raw, rflags_raw = sys.argv[1:5]
sys_name = platform.system()
mach = platform.machine().lower()
if sys_name == "Darwin" and mach in ("arm64", "aarch64"):
    def sysctl_val(k):
        try:
            return subprocess.check_output(["sysctl", "-n", k], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return ""
    brand = sysctl_val("machdep.cpu.brand_string") or "Apple Silicon"
    mem_b = int(sysctl_val("hw.memsize") or "0")
    total_mib = mem_b // (1024 * 1024) if mem_b > 0 else 24576
    has_sme2 = sysctl_val("hw.optional.arm.FEAT_SME2") == "1"
    soc = f"{brand} (aarch64)"
    isa_profile = "ARMv9.2-A + NEON/DotProd/I8MM + SME2" if has_sme2 else "ARMv9.2-A + NEON/DotProd/I8MM"
    default_cluster = "M5-All"
    default_mask = "0x7FFF"
    default_threads = str(os.cpu_count() or 10)
    default_vlen = "512" if has_sme2 else "128"
    memlock_mib = max(total_mib // 2, total_mib - 4096)
else:
    soc = "SpacemiT K3 (riscv64)"
    isa_profile = "RVA23 + RVV 1.0"
    default_cluster = "X100"
    default_mask = "0x00FF"
    default_threads = "8"
    default_vlen = "256"
    memlock_mib = 28672

doc = {
    "soc": soc,
    "isa_profile": isa_profile,
    "kernel_release": platform.release(),
    "cpu_cluster": os.environ.get("MU_BENCH_CLUSTER", default_cluster),
    "cpu_affinity_mask": os.environ.get("MU_BENCH_MASK", default_mask),
    "threads": int(os.environ.get("MU_BENCH_THREADS", default_threads)),
    "vlen_bits": int(os.environ.get("MU_BENCH_VLEN_BITS", default_vlen)),
    "ime_matrix": os.environ.get("MU_BENCH_IME", "false").lower() == "true",
    "compiler_toolchain": cc_banner,
    "compile_flags": json.loads(cflags_raw),
    "runtime_flags": json.loads(rflags_raw),
    "n_ctx": int(os.environ.get("MU_BENCH_N_CTX", "2048")),
    "temperature": 0.0,
    "memlock_ceiling_mib": memlock_mib,
}
with open(out_json, "w", encoding="utf-8") as fh:
    json.dump(doc, fh, indent=2)
PY
}

mu_run_pinned() {
  local mask="${MU_BENCH_MASK:-0x00FF}"
  local ime="${MU_BENCH_IME:-false}"
  local pin_bin="${MU_BENCH_AI_PIN:-}"
  if [[ -n "${pin_bin}" && -x "${pin_bin}" ]]; then
    local extra=()
    if [[ "${ime}" == "true" ]]; then
      extra+=(--ai-thread)
    fi
    exec "${pin_bin}" ai-pin --mask "${mask}" "${extra[@]}" -- "$@"
  else
    exec "$@"
  fi
}

mu_run_with_rss() {
  local rss_out="$1"
  shift
  python3 - "${rss_out}" "$@" <<'PY'
import os, pathlib, resource, signal, subprocess, sys
rss_out = pathlib.Path(sys.argv[1])
timeout_s = int(os.environ.get("MU_BENCH_EXEC_TIMEOUT_SECS", "1200"))
proc = subprocess.Popen(sys.argv[2:], start_new_session=True)
try:
    rc = proc.wait(timeout=timeout_s)
except subprocess.TimeoutExpired:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()
    sys.stderr.write(f"execution timed out after {timeout_s}s\n")
    rc = 124
ru = resource.getrusage(resource.RUSAGE_CHILDREN)
rss_kib = int(ru.ru_maxrss) // 1024 if sys.platform == "darwin" else int(ru.ru_maxrss)
rss_out.write_text(f"Maximum resident set size (kbytes): {rss_kib}\n", encoding="utf-8")
sys.exit(rc)
PY
}

mu_run_pinned_with_rss() {
  local rss_out="$1"
  shift
  local mask="${MU_BENCH_MASK:-0x00FF}"
  local ime="${MU_BENCH_IME:-false}"
  local pin_bin="${MU_BENCH_AI_PIN:-}"
  if [[ -n "${pin_bin}" && -x "${pin_bin}" ]]; then
    local extra=()
    if [[ "${ime}" == "true" ]]; then
      extra+=(--ai-thread)
    fi
    mu_run_with_rss "${rss_out}" "${pin_bin}" ai-pin --mask "${mask}" "${extra[@]}" -- "$@"
  else
    mu_run_with_rss "${rss_out}" "$@"
  fi
}

mu_eval_llama_cpp() {
  local model_file="$1"
  local stage_dir="$2"
  local out_dir="$3"
  local threads="${4:-8}"
  local repeats="${5:-3}"
  local dataset="${MU_BENCH_EVAL_DATASET:-}"
  local pin_bin="${MU_BENCH_AI_PIN:-}"

  rm -f "${out_dir}/eval_responses.json" "${out_dir}/verification.json" "${out_dir}/eval_meta.json"
  if [[ -z "${dataset}" || ! -f "${dataset}" || -z "${pin_bin}" || ! -x "${pin_bin}" ]]; then
    return 0
  fi

  local srv_bin="${stage_dir}/bin/llama-server"
  local cli_bin="${stage_dir}/bin/llama-completion"
  if [[ ! -x "${cli_bin}" ]]; then
    cli_bin="${stage_dir}/bin/llama-cli"
  fi
  local mask="${MU_BENCH_MASK:-0x00FF}"
  local ime="${MU_BENCH_IME:-false}"

  python3 - "${model_file}" "${srv_bin}" "${cli_bin}" "${dataset}" "${out_dir}" "${threads}" "${pin_bin}" "${mask}" "${ime}" <<'PY'
import hashlib, json, os, pathlib, signal, socket, subprocess, sys, time, urllib.error, urllib.request

model_file, srv_bin, cli_bin, dataset_p, out_dir, threads, pin_bin, mask, ime = sys.argv[1:10]
out_p = pathlib.Path(out_dir)
items = [json.loads(ln) for ln in pathlib.Path(dataset_p).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
if not items:
    sys.exit(0)

def pin_prefix():
    if pin_bin and os.path.isfile(pin_bin) and os.access(pin_bin, os.X_OK):
        cmd = [pin_bin, "ai-pin", "--mask", mask]
        if ime.lower() == "true":
            cmd.append("--ai-thread")
        cmd.append("--")
        return cmd
    return []

responses = []
det = False
digest = ""
child_env = {**os.environ, "LLAMA_ARG_REASONING": "off", "LLAMA_ARG_THINK_BUDGET": "0"}

if os.path.isfile(srv_bin) and os.access(srv_bin, os.X_OK):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    cmd = pin_prefix() + [srv_bin, "-m", model_file, "--host", "127.0.0.1", "--port", str(port), "-t", str(threads), "-c", "512"]
    log_fh = (out_p / "llama_server_eval.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=child_env, start_new_session=True)
    base = f"http://127.0.0.1:{port}"
    try:
        ready = False
        for _ in range(240):
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)
        if ready:
            def query_server(prompt_text):
                chat_payload = json.dumps({
                    "model": "local",
                    "messages": [{"role": "user", "content": prompt_text}],
                    "temperature": 0.0,
                    "seed": 42,
                    "max_tokens": 48,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "reasoning_budget": 0,
                }).encode("utf-8")
                try:
                    req = urllib.request.Request(f"{base}/v1/chat/completions", data=chat_payload, headers={"Content-Type": "application/json"}, method="POST")
                    with urllib.request.urlopen(req, timeout=180) as r:
                        body = json.loads(r.read().decode("utf-8"))
                    msg = body["choices"][0]["message"]
                    content = str(msg.get("content") or "").strip()
                    reasoning = str(msg.get("reasoning_content") or "").strip()
                    if content:
                        return content
                    if reasoning:
                        return f"<think>{reasoning}</think>"
                    return ""
                except Exception:
                    comp_payload = json.dumps({
                        "prompt": prompt_text,
                        "temperature": 0.0,
                        "seed": 42,
                        "n_predict": 48,
                    }).encode("utf-8")
                    req = urllib.request.Request(f"{base}/completion", data=comp_payload, headers={"Content-Type": "application/json"}, method="POST")
                    with urllib.request.urlopen(req, timeout=180) as r:
                        body = json.loads(r.read().decode("utf-8"))
                    return str(body.get("content") or "")

            for it in items:
                try:
                    out = query_server(it["prompt"])
                except Exception:
                    out = ""
                responses.append({"id": it["id"], "output": out})

            if responses:
                first_out = responses[0]["output"]
                try:
                    rep_out = query_server(items[0]["prompt"])
                except Exception:
                    rep_out = ""
                det = bool(first_out == rep_out and first_out != "")
                digest = hashlib.sha256(first_out.encode("utf-8")).hexdigest()[:16]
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

if not responses and os.path.isfile(cli_bin) and os.access(cli_bin, os.X_OK):
    eval_budget_s = int(os.environ.get("MU_BENCH_EVAL_TIMEOUT_SECS", "600"))
    deadline = time.monotonic() + eval_budget_s
    unsupported_no_cnv = False

    def run_cli(prompt_text):
        global unsupported_no_cnv
        remaining = deadline - time.monotonic()
        if remaining <= 0 or unsupported_no_cnv:
            return ""
        per_prompt_timeout = min(90, max(5, int(remaining)))
        cli_args = [
            cli_bin, "-m", model_file, "-t", str(threads), "-c", "512", "-n", "48",
            "--temp", "0", "--seed", "42", "-no-cnv", "--simple-io",
        ]
        if os.path.basename(cli_bin) == "llama-completion":
            cli_args.append("--no-display-prompt")
        cli_args.extend(["-p", prompt_text])
        cmd = pin_prefix() + cli_args
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=child_env,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=per_prompt_timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = proc.communicate()
            stdout = stdout or ""
            stderr = stderr or ""
        combined = f"{stdout}\n{stderr}"
        if "--no-conversation is not supported by llama-cli" in combined:
            unsupported_no_cnv = True
            return ""
        txt = stdout.strip()
        if txt.startswith(prompt_text):
            txt = txt[len(prompt_text):].strip()
        if txt.endswith("[end of text]"):
            txt = txt[:-len("[end of text]")].strip()
        return txt

    for it in items:
        if time.monotonic() >= deadline or unsupported_no_cnv:
            break
        try:
            out = run_cli(it["prompt"])
        except Exception:
            out = ""
        if unsupported_no_cnv:
            responses = []
            break
        responses.append({"id": it["id"], "output": out})
    if responses and time.monotonic() < deadline and not unsupported_no_cnv:
        first_out = responses[0]["output"]
        try:
            rep_out = run_cli(items[0]["prompt"])
        except Exception:
            rep_out = ""
        det = bool(first_out == rep_out and first_out != "")
        digest = hashlib.sha256(first_out.encode("utf-8")).hexdigest()[:16]

if responses:
    (out_p / "eval_responses.json").write_text(json.dumps(responses, indent=2), encoding="utf-8")
    (out_p / "eval_meta.json").write_text(json.dumps({"deterministic": det, "digest": digest}), encoding="utf-8")
PY

  if [[ -s "${out_dir}/eval_responses.json" && -s "${out_dir}/eval_meta.json" ]]; then
    local det digest
    det="$(python3 -c "import json; print('true' if json.load(open('${out_dir}/eval_meta.json')).get('deterministic') else 'false')")"
    digest="$(python3 -c "import json; print(json.load(open('${out_dir}/eval_meta.json')).get('digest',''))")"
    "${pin_bin}" score-eval \
      --dataset "${dataset}" \
      --responses "${out_dir}/eval_responses.json" \
      --repeats "${repeats}" \
      --deterministic "${det}" \
      --digest "${digest}" \
      --out "${out_dir}/verification.json" || true
  fi
}
