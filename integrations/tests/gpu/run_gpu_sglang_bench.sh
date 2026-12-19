#!/usr/bin/env bash
set -euo pipefail

# Portable runner for stock `python -m sglang.launch_server` (SGLang 1.0+) benchmarks.
# Usage:
#   DATA_DIR=/path/to/code_tasks bash run_gpu_sglang_bench.sh
# Optional: SGLANG_BENCH_TARGET=smollm3|falcon3|all

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PY="${PYTHON_BIN:-python3}"
SPANCAST_MODEL="${SPANCAST_MODEL:-Hoyant-Su/Spancast}"
TARGET_SMOLLM3="${TARGET_SMOLLM3:-HuggingFaceTB/SmolLM3-3B}"
TARGET_FALCON3="${TARGET_FALCON3:-tiiuae/Falcon3-7B-Instruct}"
DATA_DIR="${DATA_DIR:?Set DATA_DIR to the directory containing canitedit.parquet and humaneval.parquet}"
OUT_DIR="${OUT_DIR:-${PWD}/spancast_sglang_out}"
mkdir -p "${OUT_DIR}"

export PYTHONUNBUFFERED=1

echo "=== Host & GPU ==="
hostname
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader

echo "=== Verify SGLang 1.0+ Auto-Discovery (ZERO manual import) ==="
"${PY}" -u -c '
import sglang
from sglang.srt.plugins import load_plugins
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
load_plugins()
algo = SpeculativeAlgorithm.from_string("SPANCAST")
print("SGLang version:", sglang.__version__)
print("Auto-discovered algo:", algo, "is_ngram:", algo.is_ngram(), "has_draft_kv:", algo.has_draft_kv(), "supports_overlap:", algo.supports_overlap)
'

TARGET="${SGLANG_BENCH_TARGET:-all}"

if [[ "${TARGET}" == "all" || "${TARGET}" == "smollm3" ]]; then
  echo "=== Benchmark 1: Stock sglang.launch_server — SmolLM3-3B x CanItEdit ==="
  "${PY}" -u "${SCRIPT_DIR}/test_gpu_sglang_serve.py" \
    --python-bin "${PY}" \
    --target-model "${TARGET_SMOLLM3}" \
    --spancast-hf-dir "${SPANCAST_MODEL}" \
    --parquet "${DATA_DIR}/canitedit.parquet" \
    --out-json "${OUT_DIR}/sglang_SmolLM3-3B_canitedit.json" \
    --modes "ar,ngram,spancast_span,spancast_tree" \
    --concurrencies "1,4,8" \
    --num-prompts 8 \
    --max-tokens 256 \
    --base-port 19110
fi

if [[ "${TARGET}" == "all" || "${TARGET}" == "falcon3" ]]; then
  echo "=== Benchmark 2: Stock sglang.launch_server — Falcon3-7B-Instruct x HumanEval+ ==="
  "${PY}" -u "${SCRIPT_DIR}/test_gpu_sglang_serve.py" \
    --python-bin "${PY}" \
    --target-model "${TARGET_FALCON3}" \
    --spancast-hf-dir "${SPANCAST_MODEL}" \
    --parquet "${DATA_DIR}/humaneval.parquet" \
    --out-json "${OUT_DIR}/sglang_Falcon3-7B_humaneval.json" \
    --modes "ar,ngram,spancast_span,spancast_tree" \
    --concurrencies "1,4,8" \
    --num-prompts 8 \
    --max-tokens 256 \
    --base-port 19130
fi

echo "=== ALL SGLANG BENCHMARKS COMPLETED ==="
