#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Verify that dist/ is complete, matches source timestamps, and has zero uncommitted drift.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "Verifying dist/ completeness..."
for f in dist/mu-bench-web_bg.wasm dist/mu-bench-web.js dist/style.css dist/index.html; do
  if [[ ! -s "$f" ]]; then
    echo "ERROR: Missing or empty dist artifact: $f" >&2
    exit 1
  fi
done

if command -v git >/dev/null 2>&1 && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  DIST_TS=$(git log -1 --format="%ct" -- dist/mu-bench-web_bg.wasm dist/mu-bench-web.js dist/style.css dist/index.html 2>/dev/null || echo 0)
  WEB_TS=$(git log -1 --format="%ct" -- crates/mu-bench-web crates/mu-bench-schema index.html style.css 2>/dev/null || echo 0)

  if [[ "$WEB_TS" -gt "$DIST_TS" ]]; then
    echo "ERROR: dist/ ($DIST_TS) is older than crates/mu-bench-web or crates/mu-bench-schema ($WEB_TS)" >&2
    exit 1
  fi

  if [[ -n "$(git status --porcelain dist/)" ]]; then
    echo "ERROR: dist/ has uncommitted modifications." >&2
    git status --porcelain dist/ >&2
    exit 1
  fi
fi

echo "dist/ freshness check passed."
