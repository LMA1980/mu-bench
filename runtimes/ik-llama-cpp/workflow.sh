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
    python3 "${SCRIPT_DIR}/patch_riscv64.py" "${SRC_DIR}" "${OUT_DIR}/provenance.json"
    ;;
  build)
    mu_detect_cc_cxx
    ARCH="$(uname -m)"
    ARCH_CFLAGS=""
    if [[ "${ARCH}" == "riscv64" ]]; then
      ARCH_CFLAGS="-march=rva23u64"
    fi
    cmake -G Ninja -S "${SRC_DIR}" -B "${BUILD_DIR}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER="${CC}" \
      -DCMAKE_CXX_COMPILER="${CXX}" \
      -DCMAKE_C_FLAGS="${ARCH_CFLAGS}" \
      -DCMAKE_CXX_FLAGS="${ARCH_CFLAGS}" \
      -DBUILD_SHARED_LIBS=OFF \
      -DGGML_NATIVE=OFF \
      -DGGML_OPENMP=OFF \
      -DLLAMA_CURL=OFF \
      -DLLAMA_BUILD_TESTS=OFF \
      -DCMAKE_SYSTEM_IGNORE_PATH="/usr/local;/usr/local/lib;/usr/local/include"
    cmake --build "${BUILD_DIR}" --target llama-bench llama-cli -j "$(nproc)"
    cmake --build "${BUILD_DIR}" --target llama-server -j "$(nproc)" || true
    ;;
  install)
    install -m 755 "${BUILD_DIR}/bin/llama-bench" "${STAGE_DIR}/bin/llama-bench"
    install -m 755 "${BUILD_DIR}/bin/llama-cli" "${STAGE_DIR}/bin/llama-cli"
    if [[ -x "${BUILD_DIR}/bin/llama-server" ]]; then
      install -m 755 "${BUILD_DIR}/bin/llama-server" "${STAGE_DIR}/bin/llama-server"
    fi
    ;;
  configure)
    mu_detect_cc_cxx
    CC_VER="$("${CC}" --version | head -n1)"
    mu_emit_technical_config "${OUT_DIR}/technical_config.json" "${CC_VER}" \
      '["-DCMAKE_BUILD_TYPE=Release","-DCMAKE_C_FLAGS=-march=rva23u64","-DCMAKE_CXX_FLAGS=-march=rva23u64","-DBUILD_SHARED_LIBS=OFF","-DGGML_NATIVE=OFF","-DGGML_OPENMP=OFF"]' \
      "${MU_BENCH_RUNTIME_FLAGS_JSON:-[]}"
    ;;
  execute)
    exec "${SCRIPT_DIR}/../llama-cpp-upstream/workflow.sh" execute
    ;;
  measure)
    exec "${SCRIPT_DIR}/../llama-cpp-upstream/workflow.sh" measure
    ;;
  *)
    echo "Unknown workflow command: ${CMD}" >&2
    exit 2
    ;;
esac
