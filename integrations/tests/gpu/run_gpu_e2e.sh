#!/usr/bin/env bash
set -euo pipefail

# Portable runner for offline vLLM LLMEngine paper-parity benchmarks.
# Override any variable via environment, e.g.:
#   DATA_DIR=/path/to/code_tasks TARGET_SMOLLM3=HuggingFaceTB/SmolLM3-3B bash run_gpu_e2e.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPANCAST_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

PY="${PYTHON_BIN:-python3}"
SPANCAST_MODEL="${SPANCAST_MODEL:-Hoyant-Su/Spancast}"
TARGET_SMOLLM3="${TARGET_SMOLLM3:-HuggingFaceTB/SmolLM3-3B}"
TARGET_FALCON3="${TARGET_FALCON3:-tiiuae/Falcon3-7B-Instruct}"
DATA_DIR="${DATA_DIR:?Set DATA_DIR to the directory containing canitedit.parquet and humaneval.parquet}"
WORK_DIR="${WORK_DIR:-${PWD}/spancast_e2e_out}"
mkdir -p "${WORK_DIR}"

export PYTHONUNBUFFERED=1

echo "=== Host & GPU ==="
hostname
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "=== Benchmark 1: SmolLM3-3B on CanItEdit (AR vs Span vs Tree vs Paper-Orig) ==="
"${PY}" "${SCRIPT_DIR}/test_gpu_e2e_vllm.py" \
  --spancast-root "${SPANCAST_ROOT}" \
  --hf-spancast-dir "${SPANCAST_MODEL}" \
  --target-model-dir "${TARGET_SMOLLM3}" \
  --benchmark-parquet "${DATA_DIR}/canitedit.parquet" \
  --n-prompts 8 \
  --max-tokens 512 \
  --max-model-len 4096 \
  --gpu-mem-util 0.80 \
  --span-k 16 \
  --work-dir "${WORK_DIR}"

echo "=== Benchmark 2: Falcon3-7B-Instruct on HumanEval+ (AR vs Span vs Tree vs Paper-Orig) ==="
"${PY}" "${SCRIPT_DIR}/test_gpu_e2e_vllm.py" \
  --spancast-root "${SPANCAST_ROOT}" \
  --hf-spancast-dir "${SPANCAST_MODEL}" \
  --target-model-dir "${TARGET_FALCON3}" \
  --benchmark-parquet "${DATA_DIR}/humaneval.parquet" \
  --n-prompts 8 \
  --max-tokens 512 \
  --max-model-len 4096 \
  --gpu-mem-util 0.80 \
  --span-k 16 \
  --skip-stage1 \
  --work-dir "${WORK_DIR}"

echo "=== Benchmark 3: Strict Bit-Exact Lossless Audit (VLLM_BATCH_INVARIANT=1) ==="
"${PY}" "${SCRIPT_DIR}/test_gpu_e2e_vllm.py" \
  --spancast-root "${SPANCAST_ROOT}" \
  --hf-spancast-dir "${SPANCAST_MODEL}" \
  --target-model-dir "${TARGET_SMOLLM3}" \
  --benchmark-parquet "${DATA_DIR}/canitedit.parquet" \
  --n-prompts 4 \
  --max-tokens 128 \
  --max-model-len 4096 \
  --gpu-mem-util 0.80 \
  --span-k 16 \
  --skip-stage1 \
  --skip-original \
  --batch-invariant \
  --work-dir "${WORK_DIR}/strict_bi"

echo "ALL GPU PAPER-PARITY BENCHMARKS COMPLETED."
