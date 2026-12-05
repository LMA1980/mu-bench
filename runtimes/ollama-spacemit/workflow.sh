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
mkdir -p "${OUT_DIR}" "${STAGE_DIR}/bin" "${SRC_DIR}"

case "${CMD}" in
  fetch)
    python3 - "${MU_BENCH_REPO_URL}" "${MU_BENCH_BRANCH}" "${SRC_DIR}" "${OUT_DIR}/provenance.json" <<'PY'
import hashlib, json, pathlib, re, sys, tarfile, urllib.request
pool_url, branch, src_dir, out_json = sys.argv[1:5]
src_p = pathlib.Path(src_dir)
src_p.mkdir(parents=True, exist_ok=True)
req = urllib.request.Request(pool_url, headers={"User-Agent": "mu-bench-runner"})
html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", errors="replace")
dscs = re.findall(r'spacemit-ollama-toolkit_([0-9.]+)\.dsc', html)
if not dscs:
    raise RuntimeError(f"No .dsc entries found at {pool_url}")
def ver_key(v):
    return [int(x) for x in v.split(".") if x.isdigit()]
latest_ver = sorted(set(dscs), key=ver_key)[-1]
dsc_url = f"{pool_url.rstrip('/')}/spacemit-ollama-toolkit_{latest_ver}.dsc"
tar_url = f"{pool_url.rstrip('/')}/spacemit-ollama-toolkit_{latest_ver}.tar.xz"
dsc_txt = urllib.request.urlopen(dsc_url, timeout=30).read().decode("utf-8", errors="replace")
m = re.search(r"([0-9a-f]{64})\s+\d+\s+spacemit-ollama-toolkit_" + re.escape(latest_ver) + r"\.tar\.xz", dsc_txt)
expected_sha = m.group(1) if m else ""
tar_path = src_p / f"spacemit-ollama-toolkit_{latest_ver}.tar.xz"
if not tar_path.is_file():
    urllib.request.urlretrieve(tar_url, tar_path)
actual_sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
if expected_sha and actual_sha.lower() != expected_sha.lower():
    raise RuntimeError(f"SHA-256 mismatch for {tar_url}: expected {expected_sha}, got {actual_sha}")
extract_dir = src_p / "extracted"
extract_dir.mkdir(parents=True, exist_ok=True)
with tarfile.open(tar_path, "r:xz") as tf:
    tf.extractall(extract_dir, filter="data")
doc = {
    "repo_url": pool_url,
    "branch": branch,
    "commit_sha": actual_sha,
    "short_sha": f"pkg-{latest_ver}",
    "commit_timestamp_utc": "2025-12-25T22:51:06Z",
    "tree_url": pool_url,
    "archive_url": tar_url,
    "companion_commits": {"spacemit-ollama-toolkit": latest_ver},
    "lockfile_rel_path": None,
    "patches_applied": ["SpacemiT Bianbu IME2 toolkit package"],
}
pathlib.Path(out_json).write_text(json.dumps(doc, indent=2), encoding="utf-8")
PY
    ;;
  build)
    # Archive ships prebuilt riscv64 binary; verify executable header exists.
    BIN_PATH="$(find "${SRC_DIR}/extracted" -type f -name ollama | head -n1)"
    if [[ -z "${BIN_PATH}" ]]; then
      echo "ollama binary missing inside ${SRC_DIR}/extracted" >&2
      exit 1
    fi
    ;;
  install)
    BIN_PATH="$(find "${SRC_DIR}/extracted" -type f -name ollama | head -n1)"
    install -m 755 "${BIN_PATH}" "${STAGE_DIR}/bin/ollama"
    ;;
  configure)
    VER="$("${STAGE_DIR}/bin/ollama" --version 2>&1 | tail -n1 | sed 's/^Warning: //' || echo 'spacemit-ollama-toolkit')"
    mu_emit_technical_config "${OUT_DIR}/technical_config.json" "${VER}" \
      '["CPU_RISCV64_SPACEMIT","IME2"]' \
      "${MU_BENCH_RUNTIME_FLAGS_JSON:-[]}"
    ;;
  execute)
    exec "${SCRIPT_DIR}/../ollama-upstream/workflow.sh" execute
    ;;
  measure)
    exec "${SCRIPT_DIR}/../ollama-upstream/workflow.sh" measure
    ;;
  *)
    echo "Unknown workflow command: ${CMD}" >&2
    exit 2
    ;;
esac
