#!/usr/bin/env bash
set -euo pipefail

# Portable runner for Batched Multi-Slot Stage-0 Span CUDA Graph parity + v0.2 vllm serve benchmarks.
# Usage:
#   DATA_DIR=/path/to/code_tasks bash run_gpu_v02_batched_bench.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PY="${PYTHON_BIN:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"
SPANCAST_MODEL="${SPANCAST_MODEL:-Hoyant-Su/Spancast}"
TARGET_SMOLLM3="${TARGET_SMOLLM3:-HuggingFaceTB/SmolLM3-3B}"
TARGET_FALCON3="${TARGET_FALCON3:-tiiuae/Falcon3-7B-Instruct}"
DATA_DIR="${DATA_DIR:?Set DATA_DIR to the directory containing canitedit.parquet and humaneval.parquet}"
OUT_DIR="${OUT_DIR:-${PWD}/spancast_v02_out}"
mkdir -p "${OUT_DIR}"

export PYTHONUNBUFFERED=1

echo "=== Host & GPU ==="
hostname
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader

echo "=== Stage A: Batched Multi-Slot CUDA Graph Parity & Latency Microbenchmark ==="
"${PY}" "${SCRIPT_DIR}/test_gpu_batched_parity.py" \
  --spancast-hf-dir "${SPANCAST_MODEL}" \
  --target-model-dir "${TARGET_SMOLLM3}"

echo "=== Stage B: Batched + Roofline-Adaptive vllm serve: SmolLM3-3B x CanItEdit ==="
"${PY}" "${SCRIPT_DIR}/test_gpu_out_of_tree_serve.py" \
  --vllm-bin "${VLLM_BIN}" \
  --target-model "${TARGET_SMOLLM3}" \
  --spancast-hf-dir "${SPANCAST_MODEL}" \
  --parquet "${DATA_DIR}/canitedit.parquet" \
  --out-json "${OUT_DIR}/serve_v02_SmolLM3-3B_canitedit.json" \
  --modes "ar,ngram,spancast_span,spancast_auto" \
  --concurrencies "1,4,8" \
  --num-prompts 8 \
  --max-tokens 256 \
  --base-port 18950

echo "=== Stage C: Batched + Roofline-Adaptive vllm serve: Falcon3-7B-Instruct x HumanEval+ ==="
"${PY}" "${SCRIPT_DIR}/test_gpu_out_of_tree_serve.py" \
  --vllm-bin "${VLLM_BIN}" \
  --target-model "${TARGET_FALCON3}" \
  --spancast-hf-dir "${SPANCAST_MODEL}" \
  --parquet "${DATA_DIR}/humaneval.parquet" \
  --out-json "${OUT_DIR}/serve_v02_Falcon3-7B_humaneval.json" \
  --modes "ar,ngram,spancast_span,spancast_auto" \
  --concurrencies "1,4,8" \
  --num-prompts 8 \
  --max-tokens 256 \
  --base-port 18970

echo "=== ALL v0.2 BATCHED & ADAPTIVE BENCHMARKS COMPLETED ==="
