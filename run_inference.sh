#!/usr/bin/env bash
# ==============================================================================
# Spancast One-Click Inference & Benchmark Evaluation Script
# ==============================================================================
# Runs autoregressive baseline and Spancast speculative decoding
# across any of the 17 supported target LLM families and 18 evaluation suites.
#
# Examples:
#   # Single target model x single benchmark
#   bash run_inference.sh --model qwen3_8b --benchmark canitedit
#
#   # Single target model x all 18 benchmarks
#   bash run_inference.sh --model qwen3_8b --benchmark all
#
#   # All 17 target models x all 18 benchmarks
#   bash run_inference.sh --model all --benchmark all
#
#   # Custom local checkpoint, tokenizer, weight mirror, and benchmark directory
#   bash run_inference.sh \
#     --model qwen3_8b --benchmark canitedit \
#     --checkpoint /path/to/step_72000.pt \
#     --tokenizer /path/to/drafter_tokenizer.json \
#     --model-dir /path/to/hf_models \
#     --data-dir /path/to/benchmarks
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL="qwen3_8b"
BENCHMARK="canitedit"
RUN_NAME="spancast_eval"
METHOD="spancast"
GPU_ID="${CUDA_VISIBLE_DEVICES:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SKIP_GREEDY=0
ONLY_GREEDY=0
CHECKPOINT="${SPANCAST_CHECKPOINT:-}"
TOKENIZER="${SPANCAST_TOKENIZER:-}"
MODEL_DIR="${SPANCAST_MODEL_DIR:-}"
TARGET_MODEL="${SPANCAST_MODEL_PATH:-}"
DATA_DIR="${SPANCAST_DATA_DIR:-}"
OUT_DIR="${SPANCAST_OUT_DIR:-}"
MAX_PROMPTS="${SPANCAST_MAX_PROMPTS:-}"

ALL_MODELS=(
  qwen3_8b llama3_8b qwen3_14b qwen25_32b glm4_32b gemma3_27b muse_glimmer
  phi4_mini starcoder2_15b olmo2_7b granite3_3_8b falcon3_7b yi1_5_9b
  internlm3_8b exaone3_5_8b opencoder_8b smollm3_3b
)

ALL_BENCHMARKS=(
  id_edits_test id_synth_test id_agent_test id_qa_test
  canitedit classeval humaneval mbpp livecodebench
  multipl_cpp multipl_rust multipl_java multipl_go multipl_ts multipl_sh
  infibench stackeval mt_bench
)

usage() {
  sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'
  cat <<'EOF'

Options:
  --model <name|all>        Target model key (default: qwen3_8b). Use 'all' for all 17 families.
  --benchmark <name|all>    Benchmark suite (default: canitedit). Use 'all' for all 18 suites.
  --run <name>              Run directory name under results/decode/<source>/ (default: spancast_eval)
  --checkpoint <path>       Path to Spancast checkpoint (step_72000.pt)
  --tokenizer <path>        Path to Spancast draft tokenizer (drafter_tokenizer.json)
  --model-dir <dir[:dir2]>  Local directory (or colon-separated dirs) containing target HF model folders
  --target-model <path>     Explicit path or HF repo ID for the target model
  --data-dir <dir[:dir2]>   Directory (or colon-separated dirs) containing <benchmark>.parquet files
  --out-dir <dir>           Output root directory (default: results/decode)
  --max-prompts <N>         Evaluate only first N prompts per benchmark (default: all)
  --gpu <id>                CUDA_VISIBLE_DEVICES value (default: 0)
  --python <bin>            Python executable with vLLM + PyTorch + Triton (default: python3)
  --skip-greedy             Skip autoregressive greedy run (requires existing greedy.json)
  --only-greedy             Run only autoregressive greedy baseline
  -h, --help                Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)        MODEL="$2"; shift 2 ;;
    --benchmark)    BENCHMARK="$2"; shift 2 ;;
    --run)          RUN_NAME="$2"; shift 2 ;;
    --checkpoint)   CHECKPOINT="$2"; shift 2 ;;
    --tokenizer)    TOKENIZER="$2"; shift 2 ;;
    --model-dir)    MODEL_DIR="$2"; shift 2 ;;
    --target-model) TARGET_MODEL="$2"; shift 2 ;;
    --data-dir)     DATA_DIR="$2"; shift 2 ;;
    --out-dir)      OUT_DIR="$2"; shift 2 ;;
    --max-prompts)  MAX_PROMPTS="$2"; shift 2 ;;
    --gpu)          GPU_ID="$2"; shift 2 ;;
    --python)       PYTHON_BIN="$2"; shift 2 ;;
    --skip-greedy)  SKIP_GREEDY=1; shift ;;
    --only-greedy)  ONLY_GREEDY=1; shift ;;
    -h|--help)      usage; exit 0 ;;
    *)              echo "Unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

# Normalize common model config aliases to source prefixes
normalize_model() {
  case "$1" in
    llama3_1_8b)      echo "llama3_8b" ;;
    qwen2_5_32b)      echo "qwen25_32b" ;;
    muse_glimmer_30b) echo "muse_glimmer" ;;
    *)                echo "$1" ;;
  esac
}

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
[[ -n "$CHECKPOINT" ]]   && export SPANCAST_CHECKPOINT="$CHECKPOINT"
[[ -n "$TOKENIZER" ]]    && export SPANCAST_TOKENIZER="$TOKENIZER"
[[ -n "$MODEL_DIR" ]]    && export SPANCAST_MODEL_DIR="$MODEL_DIR"
[[ -n "$TARGET_MODEL" ]] && export SPANCAST_MODEL_PATH="$TARGET_MODEL"
[[ -n "$DATA_DIR" ]]     && export SPANCAST_DATA_DIR="$DATA_DIR"
[[ -n "$OUT_DIR" ]]      && export SPANCAST_OUT_DIR="$OUT_DIR"
[[ -n "$MAX_PROMPTS" ]]  && export SPANCAST_MAX_PROMPTS="$MAX_PROMPTS"

# Ensure Rust tree_host shared library is built
if [[ ! -f "$SCRIPT_DIR/runtime/tree_host.so" ]]; then
  echo "[Spancast] Building Rust runtime/tree_host extension..."
  (cd "$SCRIPT_DIR/runtime/tree_host" && PYTHON="$PYTHON_BIN" bash build.sh)
fi

if [[ "$MODEL" == "all" ]]; then
  MODELS=("${ALL_MODELS[@]}")
else
  MODELS=("$(normalize_model "$MODEL")")
fi

if [[ "$BENCHMARK" == "all" ]]; then
  BENCHMARKS=("${ALL_BENCHMARKS[@]}")
else
  BENCHMARKS=("$BENCHMARK")
fi

DECODE_ROOT="${OUT_DIR:-$SCRIPT_DIR/results/decode}"

for m in "${MODELS[@]}"; do
  for b in "${BENCHMARKS[@]}"; do
    SRC="${m}_${b}"
    OUT_SUB="$DECODE_ROOT/$SRC/$RUN_NAME"
    echo "========================================================================"
    echo "[Spancast] Source: $SRC | Run: $RUN_NAME | GPU: $GPU_ID"
    echo "========================================================================"
    if [[ "$SKIP_GREEDY" -eq 0 ]]; then
      if [[ -f "$OUT_SUB/greedy.json" ]]; then
        echo "[Spancast] Found existing $OUT_SUB/greedy.json — reusing AR baseline."
      else
        echo "[Spancast] Running Autoregressive (greedy) baseline..."
        "$PYTHON_BIN" "$SCRIPT_DIR/scripts/decode.py" "$SRC" "$RUN_NAME" greedy
      fi
    fi
    if [[ "$ONLY_GREEDY" -eq 0 ]]; then
      echo "[Spancast] Running Spancast..."
      "$PYTHON_BIN" "$SCRIPT_DIR/scripts/decode.py" "$SRC" "$RUN_NAME" "$METHOD"
    fi
  done
done

# Print compact summary table across completed runs
"$PYTHON_BIN" - "$DECODE_ROOT" "$RUN_NAME" "$METHOD" "${MODELS[*]}" "${BENCHMARKS[*]}" <<'PY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
run_name = sys.argv[2]
method = sys.argv[3]
models = sys.argv[4].split()
benches = sys.argv[5].split()

print("\n=== Spancast Evaluation Summary ===")
print(f"{'Model':<16} {'Benchmark':<15} {'AR ITL (ms)':>11} {'Spancast tau':>13} {'Spancast ITL':>13} {'Speedup':>9} {'Prompts':>8}")
print("-" * 92)
for m in models:
    for b in benches:
        sub = root / f"{m}_{b}" / run_name
        g_f = sub / "greedy.json"
        s_f = sub / f"{method}.json"
        ar_itl = json.loads(g_f.read_text())["itl ms per token"] if g_f.exists() else None
        if s_f.exists():
            sd = json.loads(s_f.read_text())
            tau = sd["mean tau"]
            s_itl = sd["itl ms per token"]
            n_p = sd["prompts"]
            spd = f"{ar_itl / s_itl:.2f}x" if (ar_itl and s_itl) else "--"
            ar_s = f"{ar_itl:.2f}" if ar_itl else "--"
            print(f"{m:<16} {b:<15} {ar_s:>11} {tau:>13.2f} {s_itl:>13.2f} {spd:>9} {n_p:>8}")
        elif ar_itl is not None:
            print(f"{m:<16} {b:<15} {ar_itl:>11.2f} {'--':>13} {'--':>13} {'--':>9} {'--':>8}")
PY
