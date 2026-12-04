#!/usr/bin/env bash
# Build the Rust/PyO3 tree_host extension and place it at runtime/tree_host.so.
set -euo pipefail
cd "$(dirname "$0")"

PYO3_PYTHON="${PYO3_PYTHON:-$(command -v python3 || command -v python)}"
export PYO3_PYTHON

OFFLINE_FLAG=""
if [[ -d vendor ]]; then
  OFFLINE_FLAG="--offline"
fi

cargo build --release ${OFFLINE_FLAG}
cp target/release/libtree_host.so ../tree_host.so.new
mv ../tree_host.so.new ../tree_host.so
echo "[tree_host] Built runtime/tree_host.so using PYO3_PYTHON=${PYO3_PYTHON}"
