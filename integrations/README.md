# `spancast-serving`: Out-of-Tree vLLM & SGLang Plugins for Spancast

Standalone, pip-installable serving package for **Spancast** ([arXiv:2612.05048](https://arxiv.org/abs/2612.05048), [Hoyant-Su/Spancast](https://huggingface.co/Hoyant-Su/Spancast)) with **zero modifications to upstream vLLM or SGLang** and **zero modifications to the original research codebase**.

Install once, then launch **stock `vllm serve`** or **stock `python -m sglang.launch_server`** directly — both frameworks auto-discover Spancast via standard Python entry points (`vllm.general_plugins` and `sglang.srt.plugins`).

---

## Key Capabilities (`v0.2.0`)

- **Target-Agnostic Single Checkpoint (`98.6M` params)**: One `Hoyant-Su/Spancast` checkpoint accelerates arbitrary target LLM families (`SmolLM3`, `Falcon3`, `Qwen3`, `Llama3`, `Gemma3`) with different vocabularies via an incremental byte-level `VocabBridge`.
- **Batched Multi-Slot Stage-0 Span CUDA Graphs (`B=1, 2, 4, 8`)**: Keeps up to 8 live request prefix states resident on GPU and drafts an entire concurrent batch in **one** CUDA graph replay (`0.692 ms` at `B=1` → `0.966 ms` total / `0.121 ms/req` at `B=8`, **`5.73×` faster than serial** with bit-exact `0.0` cross-slot isolation).
- **Roofline-Adaptive `mode="auto"` (vLLM)**: One server automatically uses 127-node Masked Parallel Tree Decoding at `c=1` (memory-bandwidth bound) and switches to Batched Multi-Slot Span + native single-pass causal FlashAttention at `c≥2` (compute bound), with startup kernel warmup and **zero mid-serving JIT stalls**.
- **Native Zero-Patch SGLang 1.0+ Integration**: Registers `SPANCAST` through SGLang's official `SpeculativeAlgorithm.register` + `NgramVerifyInput` pipeline with **zero target-attention monkey-patches**, supporting both Batched Span (`--speculative-num-draft-tokens 17`) and 127-node Tree (`--speculative-num-draft-tokens 128`).

---

## Installation

```bash
# Install from PyPI (recommended):
pip install spancast-serving

# Or install latest from GitHub:
pip install "git+https://github.com/Hoyant-Su/Spancast.git#subdirectory=integrations"

# Or editable install from a local checkout:
pip install -e Spancast/integrations
```

---

## Quick Start

### 1. Stock `vllm serve` (Auto-Discovered via `vllm.general_plugins`)

**Recommended — Roofline-Adaptive `mode="auto"`** (127-node tree at `c=1`, batched multi-slot span at `c≥2`):

```bash
vllm serve tiiuae/Falcon3-7B-Instruct \
  --dtype bfloat16 \
  --attention-backend FLASH_ATTN \
  --speculative-config '{
    "method": "spancast",
    "model": "Hoyant-Su/Spancast",
    "speculator_options": {"mode": "auto", "branches": 16, "max_sessions": 16}
  }'
```

**Zero-Monkey-Patch Batched Span (`mode="span"`)** — works across any attention backend without touching FlashAttention or `RejectionSampler`:

```bash
vllm serve tiiuae/Falcon3-7B-Instruct \
  --dtype bfloat16 \
  --speculative-config '{
    "method": "spancast",
    "model": "Hoyant-Su/Spancast",
    "num_speculative_tokens": 16,
    "speculator_options": {"mode": "span", "max_sessions": 16}
  }'
```

**Fixed 127-Node Tree (`mode="tree"`)** — matches paper single-stream tree decoding (`B=16`, `K=32`, `N_tree=127`).

### 2. Stock `sglang.launch_server` / `sglang serve` (Auto-Discovered via `sglang.srt.plugins`)

**High-Throughput Concurrent Serving (Batched Span, `N=17`, zero target-attention patches)**:

```bash
python -m sglang.launch_server \
  --model-path tiiuae/Falcon3-7B-Instruct \
  --dtype bfloat16 \
  --attention-backend flashinfer \
  --page-size 1 \
  --speculative-algorithm SPANCAST \
  --speculative-draft-model-path Hoyant-Su/Spancast \
  --speculative-num-draft-tokens 17
```

**Ultra-Low-Latency Single-Stream Tree (`N=128`, native SGLang tree verification, zero target-attention patches)**:

```bash
python -m sglang.launch_server \
  --model-path tiiuae/Falcon3-7B-Instruct \
  --dtype bfloat16 \
  --attention-backend flashinfer \
  --page-size 1 \
  --speculative-algorithm SPANCAST \
  --speculative-draft-model-path Hoyant-Su/Spancast \
  --speculative-num-draft-tokens 128
```

---

## Verified GPU Benchmarks (Single RTX 4090-48GB, BF16, `Hoyant-Su/Spancast`)

All numbers below are real end-to-end measurements using the exact same `98.6M` `Hoyant-Su/Spancast` checkpoint on **stock unmodified `vllm serve` (`v0.32.0`)** and **stock unmodified `python -m sglang.launch_server` (`v1.0.0`)** with zero wrapper scripts.

### 1. Batched Multi-Slot Stage-0 Span CUDA Graph Microbenchmark (`c=512, delta=6, K=16`)

| Batch Size | Total Draft Latency | Per-Request Latency | Speedup vs Serial | Cross-Slot Corruption (`max_abs_diff`) |
| :---: | :---: | :---: | :---: | :---: |
| `B=1` (Slot-0 CG) | `0.692 ms` | `0.692 ms/req` | `1.00×` | `0.0` (bit-exact) |
| `B=2` (Batched CG) | `0.804 ms` | `0.402 ms/req` | `1.72×` | `0.0` (bit-exact) |
| `B=4` (Batched CG) | `0.835 ms` | `0.209 ms/req` | `3.32×` | `0.0` (bit-exact) |
| **`B=8` (Batched CG)** | **`0.966 ms`** | **`0.121 ms/req`** | **`5.73×`** | **`0.0` (bit-exact)** |

### 2. Stock `vllm serve` — Multi-Concurrency Throughput & ITL (`8` prompts, `max_tokens=256`)

#### `SmolLM3-3B` × `CanItEdit`

| Mode | `c=1` tok/s (vs AR) | `c=1` ITL | `c=4` tok/s (vs AR) | `c=4` ITL | `c=8` tok/s (vs AR) | `c=8` ITL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ar` (baseline) | `131.4` (`1.00×`) | `7.50 ms` | `450.7` (`1.00×`) | `8.40 ms` | `635.0` (`1.00×`) | `8.49 ms` |
| `ngram` (vLLM built-in, `k=5`) | `327.3` (`2.49×`) | `2.96 ms` | `984.1` (`2.18×`) | `2.97 ms` | `1472.1` (`2.32×`) | `3.13 ms` |
| `spancast_span` (`mode="span"`, zero-patch) | `562.2` (`4.28×`) | `1.64 ms` | **`1581.1` (`3.51×`)** | `1.92 ms` | **`2101.1` (`3.31×`)** | `2.14 ms` |
| **`spancast_auto` (`mode="auto"`, 1 unified server)** | **`867.0` (`6.60×`)** | **`1.04 ms`** | **`1579.5` (`3.50×`)** | **`1.86 ms`** | **`2068.2` (`3.26×`)** | **`1.75 ms`** |

#### `Falcon3-7B-Instruct` × `HumanEval+` (Cross-Family Zero-Shot, Same `98.6M` Weights)

| Mode | `c=1` tok/s (vs AR) | `c=1` ITL | `c=4` tok/s (vs AR) | `c=4` ITL | `c=8` tok/s (vs AR) | `c=8` ITL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ar` (baseline) | `63.0` (`1.00×`) | `15.72 ms` | `192.7` (`1.00×`) | `15.93 ms` | `347.5` (`1.00×`) | `16.14 ms` |
| `ngram` (vLLM built-in, `k=5`) | `95.8` (`1.52×`) | `10.33 ms` | `275.2` (`1.43×`) | `11.13 ms` | `421.1` (`1.21×`) | `11.18 ms` |
| `spancast_span` (`mode="span"`, zero-patch) | `290.2` (`4.61×`) | `3.26 ms` | `870.0` (`4.51×`) | `3.59 ms` | `1506.7` (`4.34×`) | `3.95 ms` |
| **`spancast_auto` (`mode="auto"`, 1 unified server)** | **`477.8` (`7.58×`)** | **`1.91 ms`** | **`926.5` (`4.81×`)** | **`3.48 ms`** | **`1533.6` (`4.41×`)** | **`3.90 ms`** |

*(Offline `LLMEngine` parity vs original paper runtime at `max_new=512`: `SmolLM3-3B` `7.77×` decode / `7.19×` E2E, `8/8` bit-exact; `Falcon3-7B-Instruct` `6.78×` decode / `6.39×` E2E, `8/8` bit-exact vs both AR and paper original — **16/16 bit-exact**.)*

### 3. Stock `sglang.launch_server` (`v1.0.0`) — Zero Target-Attention Patches (`8` prompts, `max_tokens=256`, `/flush_cache` between sweeps)

#### `SmolLM3-3B` × `CanItEdit`

| Mode | `c=1` tok/s (vs AR) | `c=1` ITL | `c=4` tok/s (vs AR) | `c=4` ITL | `c=8` tok/s (vs AR) | `c=8` ITL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ar` (baseline) | `126.0` (`1.00×`) | `7.70 ms` | `397.2` (`1.00×`) | `9.52 ms` | `551.1` (`1.00×`) | `9.27 ms` |
| `ngram` (SGLang built-in, `N=16`) | `237.6` (`1.89×`) | `4.17 ms` | `482.1` (`1.21×`) | `8.49 ms` | `645.8` (`1.17×`) | `8.60 ms` |
| **`spancast_span` (`N=17`, Batched CG)** | **`461.8` (`3.67×`)** | `2.27 ms` | **`1061.4` (`2.67×`)** | **`2.63 ms`** | **`1519.7` (`2.76×`)** | **`3.12 ms`** |
| **`spancast_tree` (`N=128`, native tree)** | **`586.2` (`4.65×`)** | **`1.58 ms`** | `632.8` (`1.59×`) | `5.51 ms` | `726.9` (`1.32×`) | `8.83 ms` |

#### `Falcon3-7B-Instruct` × `HumanEval+` (Native SGLang `LlamaForCausalLM`, Cross-Family Zero-Shot)

| Mode | `c=1` tok/s (vs AR) | `c=1` ITL | `c=4` tok/s (vs AR) | `c=4` ITL | `c=8` tok/s (vs AR) | `c=8` ITL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ar` (baseline) | `63.5` (`1.00×`) | `15.56 ms` | `201.2` (`1.00×`) | `16.36 ms` | `357.3` (`1.00×`) | `16.30 ms` |
| `ngram` (SGLang built-in, `N=16`) | `92.3` (`1.45×`) | `9.67 ms` | `279.4` (`1.39×`) | `11.40 ms` | `439.3` (`1.23×`) | `13.29 ms` |
| **`spancast_span` (`N=17`, Batched CG)** | **`260.8` (`4.11×`)** | `2.90 ms` | **`746.8` (`3.71×`)** | **`3.47 ms`** | **`1167.2` (`3.27×`)** | **`4.15 ms`** |
| **`spancast_tree` (`N=128`, native tree)** | **`395.9` (`6.23×`)** | **`2.08 ms`** | `384.0` (`1.91×`) | `7.93 ms` | `405.3` (`1.13×`) | `14.33 ms` |

*Note on SGLang `spancast_tree` at `c≥4`: SGLang's `NgramVerifyInput` uses a fixed `draft_token_num` across batch sizes (unlike vLLM's dynamic `num_speculative_tokens_per_batch_size`), so `N=128` verifies `128 × bs` tokens at high concurrency. Use `--speculative-num-draft-tokens 17` for concurrent SGLang deployments (`2.76×–3.27×` vs AR, `2.35×–2.66×` vs `ngram` at `c=8`) and `--speculative-num-draft-tokens 128` for low-latency single-stream serving (`4.65×–6.23×` vs AR at `c=1`).*

---

## Package Layout

| Module | Role |
| :--- | :--- |
| `spancast_serving/config.py`, `modeling.py` | Standalone HF `SpancastConfig` & `SpancastModel.from_pretrained("Hoyant-Su/Spancast")` (`safetensors`, bitwise identical to `step_72000.pt`) |
| `spancast_serving/kernels/` | Self-contained Triton kernels (`triton_gsc`, `triton_phase_prep`, `triton_null_key_draft`, `triton_sparse_topk`, `tree_attention`) + auto-arch warp-resident CUDA GSC/QKV/Batched kernels (`sm_80`/`sm_89`/`sm_90+`) |
| `spancast_serving/fast_runner.py` | `FastSpancastRunner`: Slot-0 127-node Tree + Batched Multi-Slot Stage-0 Span CUDA Graphs (`B=1,2,4,8`) |
| `spancast_serving/engine.py` | `SpancastSessionPool`: 8-slot GPU-resident multi-session manager + bounded-VRAM LRU eviction |
| `spancast_serving/bridge.py` | Incremental byte-level cross-vocabulary `VocabBridge` (pure Python + optional `tree_host.so` acceleration) |
| `spancast_serving/vllm_plugin/` | Official `vllm.general_plugins` entry point (`SpancastSpeculator`, `tree_backend` with startup warmup & linear causal fast-path) |
| `spancast_serving/sglang_plugin/` | Official `sglang.srt.plugins` entry point (`SpancastSGLangWorker`, `SpancastCustomSpecAlgo`, zero target-attention patches) |
| `tests/unit/`, `tests/gpu/` | CPU unit tests and end-to-end GPU parity & serving benchmark suites |

---

## Citation

If you use `spancast-serving` or Spancast in your research or production serving, please cite:

```bibtex
@misc{su2026nativedraftarchitecturesspeculative,
      title={Native Draft Architectures for Speculative Decoding in the Coding Era},
      author={Haoyang Su and Weiran Huang},
      year={2026},
      eprint={2612.05048},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.05048},
}
```
