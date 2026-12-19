#!/usr/bin/env bash
set -euo pipefail

# Portable runner for stock `vllm serve` out-of-tree serving benchmarks.
# Usage:
#   DATA_DIR=/path/to/code_tasks bash run_gpu_serve_bench.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PY="${PYTHON_BIN:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"
SPANCAST_MODEL="${SPANCAST_MODEL:-Hoyant-Su/Spancast}"
TARGET_SMOLLM3="${TARGET_SMOLLM3:-HuggingFaceTB/SmolLM3-3B}"
TARGET_FALCON3="${TARGET_FALCON3:-tiiuae/Falcon3-7B-Instruct}"
DATA_DIR="${DATA_DIR:?Set DATA_DIR to the directory containing canitedit.parquet and humaneval.parquet}"
OUT_DIR="${OUT_DIR:-${PWD}/spancast_vllm_serve_out}"
mkdir -p "${OUT_DIR}"

export PYTHONUNBUFFERED=1

echo "=== Host & GPU ==="
hostname
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader

echo "=== Verify pip-installed vllm.general_plugins entry point ==="
"${PY}" -c '
import importlib.metadata as md
eps = [ep for ep in md.entry_points(group="vllm.general_plugins") if ep.name == "spancast"]
print("vllm.general_plugins:", eps)
assert len(eps) == 1
'

echo "=== Benchmark 1: SmolLM3-3B x CanItEdit (AR vs ngram vs spancast span/tree/auto) ==="
"${PY}" "${SCRIPT_DIR}/test_gpu_out_of_tree_serve.py" \
  --vllm-bin "${VLLM_BIN}" \
  --target-model "${TARGET_SMOLLM3}" \
  --spancast-hf-dir "${SPANCAST_MODEL}" \
  --parquet "${DATA_DIR}/canitedit.parquet" \
  --out-json "${OUT_DIR}/serve_SmolLM3-3B_canitedit.json" \
  --modes "ar,ngram,spancast_span,spancast_auto" \
  --concurrencies "1,4,8" \
  --num-prompts 8 \
  --max-tokens 256 \
  --base-port 18910

echo "=== Benchmark 2: Falcon3-7B-Instruct x HumanEval+ (Cross-Family Zero-Shot) ==="
"${PY}" "${SCRIPT_DIR}/test_gpu_out_of_tree_serve.py" \
  --vllm-bin "${VLLM_BIN}" \
  --target-model "${TARGET_FALCON3}" \
  --spancast-hf-dir "${SPANCAST_MODEL}" \
  --parquet "${DATA_DIR}/humaneval.parquet" \
  --out-json "${OUT_DIR}/serve_Falcon3-7B_humaneval.json" \
  --modes "ar,ngram,spancast_span,spancast_auto" \
  --concurrencies "1,4,8" \
  --num-prompts 8 \
  --max-tokens 256 \
  --base-port 18930

echo "=== ALL OUT-OF-TREE vllm serve BENCHMARKS COMPLETED ==="
