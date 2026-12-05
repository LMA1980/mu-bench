#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Build mu-bench-web WASM release bundle into dist/ with content-hash cache busting and path remapping.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "Building mu-bench-web release WASM binary..."
RUSTFLAGS="--remap-path-prefix=${HOME}=/build/home --remap-path-prefix=$(pwd)=/build/ws" \
  cargo build --target wasm32-unknown-unknown --release -p mu-bench-web

echo "Packaging mu-bench-web with wasm-bindgen..."
mkdir -p dist
wasm-bindgen --target web --out-dir dist --out-name mu-bench-web \
  target/wasm32-unknown-unknown/release/mu-bench-web.wasm

cp style.css dist/style.css

hash_file() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$@" | shasum -a 256 | cut -c1-10
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$@" | sha256sum | cut -c1-10
  else
    date +%s
  fi
}

WASM_HASH=$(hash_file dist/mu-bench-web_bg.wasm)
JS_HASH=$(hash_file dist/mu-bench-web.js)
CSS_HASH=$(hash_file dist/style.css)

echo "Injecting cache-busting versions (wasm=${WASM_HASH}, js=${JS_HASH}, css=${CSS_HASH}) into dist/index.html..."
sed -e "s|href=\"./style\.css\"|href=\"./style.css?v=${CSS_HASH}\"|g" \
    -e "s|from './mu-bench-web\.js'|from './mu-bench-web.js?v=${JS_HASH}'|g" \
    -e "s|module_or_path: './mu-bench-web_bg\.wasm'|module_or_path: './mu-bench-web_bg.wasm?v=${WASM_HASH}'|g" \
    index.html > dist/index.html

ls -lh dist/
