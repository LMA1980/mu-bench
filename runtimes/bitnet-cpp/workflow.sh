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
    git -C "${SRC_DIR}" submodule update --init --recursive --depth 1
    mu_emit_git_provenance "${SRC_DIR}" "${MU_BENCH_REPO_URL}" "${MU_BENCH_BRANCH}" "${OUT_DIR}/provenance.json"
    ;;
  build)
    mu_detect_cc_cxx
    cmake -G Ninja -S "${SRC_DIR}" -B "${BUILD_DIR}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER="${CC}" \
      -DCMAKE_CXX_COMPILER="${CXX}" \
      -DCMAKE_C_FLAGS="-DROW_BLOCK_SIZE=4 -DCOL_BLOCK_SIZE=128 -DPARALLEL_SIZE=4" \
      -DCMAKE_CXX_FLAGS="-DROW_BLOCK_SIZE=4 -DCOL_BLOCK_SIZE=128 -DPARALLEL_SIZE=4 -include fstream" \
      -DBUILD_SHARED_LIBS=OFF \
      -DBITNET_ARM_TL1=OFF \
      -DBITNET_X86_TL2=OFF \
      -DGGML_RVV=ON \
      -DGGML_NATIVE=OFF \
      -DLLAMA_BUILD_COMMON=ON \
      -DLLAMA_BUILD_TOOLS=ON \
      -DLLAMA_BUILD_EXAMPLES=ON \
      -DLLAMA_BUILD_SERVER=ON \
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
      '["-DCMAKE_BUILD_TYPE=Release","-DBITNET_ARM_TL1=OFF","-DBITNET_X86_TL2=OFF","-DGGML_RVV=ON","-DGGML_NATIVE=OFF","-DLLAMA_BUILD_COMMON=ON","-DLLAMA_BUILD_TOOLS=ON","-DLLAMA_BUILD_EXAMPLES=ON","-DLLAMA_BUILD_SERVER=ON","-DLLAMA_BUILD_UI=OFF","-DBUILD_SHARED_LIBS=OFF","-DROW_BLOCK_SIZE=4","-DCOL_BLOCK_SIZE=128","-DPARALLEL_SIZE=4"]' \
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
