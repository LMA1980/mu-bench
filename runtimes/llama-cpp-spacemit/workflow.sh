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
SPERT_STAGE="${MU_BENCH_WORK_DIR}/deps/spine-runtime"
mkdir -p "${OUT_DIR}" "${STAGE_DIR}/bin" "${STAGE_DIR}/lib" "${SPERT_STAGE}"

case "${CMD}" in
  fetch)
    mu_git_fetch_branch "${MU_BENCH_REPO_URL}" "${MU_BENCH_BRANCH}" "${SRC_DIR}"
    SPERT_META="$(python3 - "${SPERT_STAGE}" <<'PY'
import json, pathlib, tarfile, urllib.request, sys
dest = pathlib.Path(sys.argv[1])
api = "https://api.github.com/repos/spacemit-com/spine-runtime/releases/latest"
req = urllib.request.Request(api, headers={"User-Agent": "mu-bench-runner"})
with urllib.request.urlopen(req, timeout=30) as r:
    rel = json.loads(r.read().decode("utf-8"))
tag = rel["tag_name"]
asset = next((a for a in rel["assets"] if "riscv64" in a["name"] and "ohos" not in a["name"] and a["name"].endswith(".tar.gz")), None)
if not asset:
    raise RuntimeError("No riscv64 spine-runtime tarball found")
tgz = dest / asset["name"]
if not tgz.is_file():
    urllib.request.urlretrieve(asset["browser_download_url"], tgz)
    with tarfile.open(tgz, "r:gz") as tf:
        tf.extractall(dest, filter="data")
print(json.dumps({"spine-runtime": tag}))
PY
)"
    mu_emit_git_provenance "${SRC_DIR}" "${MU_BENCH_REPO_URL}" "${MU_BENCH_BRANCH}" "${OUT_DIR}/provenance.json" "" "${SPERT_META}"
    ;;
  build)
    if [[ -x "/usr/bin/gcc" && -x "/usr/bin/g++" ]]; then
      export CC="/usr/bin/gcc"
      export CXX="/usr/bin/g++"
    else
      mu_detect_cc_cxx
    fi
    SPERT_DIR="$(find "${SPERT_STAGE}" -maxdepth 3 -type d -name include -exec dirname {} \; | head -n1)"
    if [[ -z "${SPERT_DIR}" ]]; then
      echo "Missing extracted spine-runtime SPERT_DIR under ${SPERT_STAGE}" >&2
      exit 1
    fi
    cmake -G Ninja -S "${SRC_DIR}" -B "${BUILD_DIR}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER="${CC}" \
      -DCMAKE_CXX_COMPILER="${CXX}" \
      -DBUILD_SHARED_LIBS=OFF \
      -DGGML_SPACEMIT=ON \
      -DGGML_RVV=ON \
      -DGGML_NATIVE=OFF \
      -DLLAMA_BUILD_UI=OFF \
      -DLLAMA_CURL=OFF \
      -DLLAMA_BUILD_TESTS=OFF \
      -DSPERT_DIR="${SPERT_DIR}"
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
    SPERT_LIB_DIR="$(find "${SPERT_STAGE}" -maxdepth 3 -type d -name lib | head -n1)"
    if [[ -n "${SPERT_LIB_DIR}" ]]; then
      cp -a "${SPERT_LIB_DIR}"/*.so* "${STAGE_DIR}/lib/" 2>/dev/null || true
    fi
    ;;
  configure)
    if [[ -x "/usr/bin/gcc" && -x "/usr/bin/g++" ]]; then
      export CC="/usr/bin/gcc"
      export CXX="/usr/bin/g++"
    else
      mu_detect_cc_cxx
    fi
    CC_VER="$("${CC}" --version | head -n1)"
    mu_emit_technical_config "${OUT_DIR}/technical_config.json" "${CC_VER}" \
      '["-DCMAKE_BUILD_TYPE=Release","-DGGML_SPACEMIT=ON","-DGGML_RVV=ON","-DBUILD_SHARED_LIBS=OFF"]' \
      "${MU_BENCH_RUNTIME_FLAGS_JSON:-[]}"
    ;;
  execute)
    MODEL_FILE="$(mu_resolve_model_gguf "${MU_BENCH_MODEL_PATH:-}" "${MU_BENCH_OLLAMA_TAG:-}" || true)"
    if [[ -z "${MODEL_FILE}" ]]; then
      echo '{"status":"skipped","diagnostic":"checkpoint file not staged"}' > "${OUT_DIR}/raw_exec.json"
      exit 0
    fi
    export LD_LIBRARY_PATH="${STAGE_DIR}/lib:${LD_LIBRARY_PATH:-}"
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
    exec "${SCRIPT_DIR}/../llama-cpp-upstream/workflow.sh" measure
    ;;
  *)
    echo "Unknown workflow command: ${CMD}" >&2
    exit 2
    ;;
esac
