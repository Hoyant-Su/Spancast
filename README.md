# Spancast: Native Draft Architectures for Speculative Decoding in the Coding Era

<p align="center">
  <a href="https://arxiv.org/abs/2612.05048"><img src="https://img.shields.io/badge/Paper-arXiv%3A2612.05048-b31b1b?logo=arxiv&logoColor=white" alt="Paper"/></a>
  &nbsp;
  <a href="https://hoyant-su.github.io/Spancast/"><img src="https://img.shields.io/badge/Project%20Page-Spancast-2563eb?logo=githubpages&logoColor=white" alt="Project Page"/></a>
  &nbsp;
  <a href="https://github.com/Hoyant-Su/Spancast"><img src="https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white" alt="Code"/></a>
  &nbsp;
  <a href="https://huggingface.co/Hoyant-Su/Spancast"><img src="https://img.shields.io/badge/Model-Hugging%20Face-FFD21E?logo=huggingface&logoColor=000" alt="Model"/></a>
  &nbsp;
  <a href="https://pypi.org/project/spancast-serving/"><img src="https://img.shields.io/pypi/v/spancast-serving?label=PyPI&logo=pypi&logoColor=white" alt="PyPI"/></a>
</p>

<p align="center">
  <img src="assets/fig_overview.png" width="100%" alt="Spancast Zero-Shot Transfer Across 17 Target Models and 18 Benchmarks"/>
</p>

**Spancast** is a native non-Transformer draft architecture for speculative decoding. Operating over plain text with an independent draft vocabulary, it accelerates **17 target LLMs across 15 model families** (3B–32B) without target-specific fine-tuning.

- **Grouped State Channel (GSC)**: Decouples unit-RMS spherical recurrent state propagation from gated feature readouts for long-horizon syntactic continuity.
- **Null-Key Attention**: Augments prefix attention with a learned zero-value null key ($\varnothing$) and continuous-phase RoPE, allowing novel tokens to abstain from attending to the prefix while sharpening verbatim copying on repeated spans.
- **Masked Parallel Tree Decoding**: Drafts candidate spans in parallel and expands high-probability branches in constant parallel depth (~2.25 ms CUDA-Graph latency at $K=32$).

---

## What's New & Release Roadmap

- **Out-of-Tree `vLLM` & `SGLang` Serving Plugins (`v0.2.0`)**: Install [`spancast-serving`](integrations/README.md) (`pip install spancast-serving`) to run Spancast directly on **stock unmodified `vllm serve`** and **stock unmodified `sglang.launch_server` 1.0+** with Batched Multi-Slot CUDA Graphs (`B=1..8`) and roofline-adaptive `mode="auto"` (`4.4×–7.6×` on `Falcon3-7B-Instruct`, `3.3×–6.6×` on `SmolLM3-3B`).
- **Preprint & Weights Live**: Paper ([arXiv:2612.05048](https://arxiv.org/abs/2612.05048)) and pretrained weights ([Hoyant-Su/Spancast](https://huggingface.co/Hoyant-Su/Spancast)) are now available on Hugging Face alongside the standalone inference engine.

- [x] **Phase 1 — Inference & Evaluation Suite**: Standalone vLLM inference engine, fused Triton/CUDA kernels, Rust tree-verification host, 17 target model configs, 18 benchmark suites, and `run_inference.sh`.
- [x] **Phase 2 — Preprint, Weights & Serving Plugins**: [arXiv:2612.05048](https://arxiv.org/abs/2612.05048), standard Hugging Face `safetensors` weights ([Hoyant-Su/Spancast](https://huggingface.co/Hoyant-Su/Spancast)), and out-of-tree [`vLLM` / `SGLang` serving plugins](integrations/README.md).
- [ ] **Phase 3 — Training & Ablations**: Training pipeline, corpus preparation, and architectural/decoding ablation scripts.

---

## Architecture & Analysis

<p align="center">
  <img src="assets/fig_model_architecture.png" width="100%" alt="Spancast Architecture: Grouped State Channel, Null-Key Attention, and Masked Parallel Tree Decoding"/>
</p>

<details>
<summary><b>Mechanistic & System Analysis Figures</b></summary>
<br/>
<p align="center">
  <img src="assets/fig_arch_mechanisms.png" width="100%" alt="Spancast Architectural Mechanisms"/>
</p>
<p align="center">
  <img src="assets/fig_system_mechanisms.png" width="100%" alt="Context Reuse, Constant-Depth Scaling, and Cross-Scale Amortization"/>
</p>
</details>

---

## Zero-Shot Results

18-benchmark mean acceptance length ($\tau$), inter-token latency (ITL), and wall-clock speedup under greedy decoding (`bfloat16`, batch size 1, max length 8,192) on an NVIDIA H100 GPU:

| Target Model | Family | AR ITL (ms/tok) | Spancast Mean $\tau$ | Spancast ITL (ms/tok) | Wall-Clock Speedup |
|---|---|---:|---:|---:|---:|
| **SmolLM3-3B** | HuggingFace SmolLM | 3.36 | **8.17** | **1.08** | **3.11×** |
| **Phi-4-mini** | Microsoft Phi | 3.80 | **7.81** | **1.30** | **2.92×** |
| **Falcon3-7B** | TII Falcon | 5.79 | **8.30** | **1.50** | **3.86×** |
| **OLMo-2-7B** | AI2 OLMo | 6.03 | **6.79** | **1.80** | **3.35×** |
| **EXAONE-3.5-7.8B** | LG EXAONE | 6.26 | **6.59** | **1.79** | **3.50×** |
| **Qwen3-8B** | Alibaba Qwen3 | 6.61 | **6.98** | **1.90** | **3.48×** |
| **Llama-3.1-8B** | Meta Llama | 6.16 | **7.49** | **1.64** | **3.76×** |
| **OpenCoder-8B** | OpenCoder | 6.02 | **8.15** | **1.52** | **3.96×** |
| **Granite-3.3-8B** | IBM Granite | 6.94 | **8.12** | **1.88** | **3.69×** |
| **InternLM3-8B** | Shanghai AI Lab | 7.28 | **6.20** | **2.17** | **3.35×** |
| **Yi-1.5-9B** | 01.AI Yi | 7.62 | **9.17** | **1.75** | **4.35×** |
| **Qwen3-14B** | Alibaba Qwen3 | 11.03 | **7.17** | **2.93** | **3.76×** |
| **StarCoder2-15B** | BigCode StarCoder2 | 12.11 | **9.02** | **2.41** | **5.02×** |
| **Gemma-3-27B** | Google Gemma | 21.06 | **10.31** | **4.35** | **4.84×** |
| **Muse-Glimmer-30B** | Meta Muse | 21.16 | **7.61** | **5.80** | **3.65×** |
| **Qwen2.5-32B** | Alibaba Qwen2.5 | 24.26 | **6.88** | **5.68** | **4.27×** |
| **GLM-4-32B** | Zhipu GLM | 24.14 | **7.83** | **5.33** | **4.53×** |

---

## Serving with Stock `vLLM` & `SGLang` (Out-of-Tree Plugin)

For production or multi-concurrency serving without modifying vLLM or SGLang, install the standalone [`spancast-serving`](integrations/README.md) plugin (`integrations/`). Both frameworks auto-discover Spancast via standard Python entry points (`vllm.general_plugins` and `sglang.srt.plugins`):

```bash
pip install spancast-serving

# Stock vLLM (v0.32+ V2 runner) — Roofline-Adaptive mode="auto" (127-node tree at c=1, batched span at c>=2)
vllm serve tiiuae/Falcon3-7B-Instruct --dtype bfloat16 --attention-backend FLASH_ATTN \
  --speculative-config '{"method":"spancast","model":"Hoyant-Su/Spancast","speculator_options":{"mode":"auto","branches":16,"max_sessions":16}}'

# Stock SGLang (v1.0+) — Zero target-attention patches (N=17 batched span for concurrency, or N=128 native tree for c=1)
python -m sglang.launch_server --model-path tiiuae/Falcon3-7B-Instruct --dtype bfloat16 \
  --attention-backend flashinfer --page-size 1 \
  --speculative-algorithm SPANCAST --speculative-draft-model-path Hoyant-Su/Spancast \
  --speculative-num-draft-tokens 17
```

See [`integrations/README.md`](integrations/README.md) for full `c=1, 4, 8` RTX 4090 serving benchmarks across `vLLM` (`6.60×–7.58×` at `c=1`, `3.26×–4.41×` at `c=8`) and `SGLang` (`4.65×–6.23×` at `c=1`, `2.76×–3.27×` at `c=8`).

---

## Quickstart

### 1. Environment & Rust Extension Setup

```bash
pip install -r requirements.txt

# Build the Rust host-side tree builder (auto-built by run_inference.sh if omitted)
bash runtime/tree_host/build.sh
```

### 2. Download Checkpoint & Tokenizer

Download the Spancast checkpoint and draft BPE tokenizer from [Hugging Face](https://huggingface.co/Hoyant-Su/Spancast):
```bash
huggingface-cli download Hoyant-Su/Spancast \
  step_72000.pt drafter_tokenizer.json \
  --local-dir checkpoints/spancast_98m
```
```text
checkpoints/spancast_98m/
├── step_72000.pt              # Spancast drafter weights (bfloat16)
└── drafter_tokenizer.json     # Draft BPE tokenizer (32,768 vocab)
```
*(Or pass `--checkpoint` and `--tokenizer` directly to `run_inference.sh`.)*

### 3. Run Evaluation

```bash
# Single target model x single benchmark (runs AR greedy baseline + Spancast)
bash run_inference.sh \
  --model qwen3_8b \
  --benchmark canitedit \
  --checkpoint checkpoints/spancast_98m/step_72000.pt \
  --tokenizer checkpoints/spancast_98m/drafter_tokenizer.json

# Single target model x all 18 benchmarks
bash run_inference.sh --model qwen3_8b --benchmark all

# All 17 target models x all 18 benchmarks
bash run_inference.sh --model all --benchmark all
```

If target model weights or benchmark parquet files are stored locally, pass `--model-dir` and `--data-dir` (colon-separated search paths supported):

```bash
bash run_inference.sh \
  --model qwen3_8b \
  --benchmark humaneval \
  --checkpoint /path/to/step_72000.pt \
  --tokenizer /path/to/drafter_tokenizer.json \
  --model-dir /path/to/local_hf_models \
  --data-dir /path/to/benchmark_parquets \
  --gpu 0
```

---

## Supported Target Models & Benchmarks

- **17 Target Models** (`--model`, configured in `config/models/*.yaml`):
  `qwen3_8b`, `llama3_8b`, `qwen3_14b`, `qwen25_32b`, `glm4_32b`, `gemma3_27b`, `muse_glimmer`, `phi4_mini`, `starcoder2_15b`, `olmo2_7b`, `granite3_3_8b`, `falcon3_7b`, `yi1_5_9b`, `internlm3_8b`, `exaone3_5_8b`, `opencoder_8b`, `smollm3_3b`.
- **18 Evaluation Benchmarks** (`--benchmark`, configured in `config/experiment.yaml`):
  - **In-Domain (4)**: `id_edits_test`, `id_synth_test`, `id_agent_test`, `id_qa_test`
  - **Coding Core (5)**: `canitedit`, `classeval`, `humaneval`, `mbpp`, `livecodebench`
  - **MultiPL-E (6)**: `multipl_cpp`, `multipl_rust`, `multipl_java`, `multipl_go`, `multipl_ts`, `multipl_sh`
  - **General QA (3)**: `infibench`, `stackeval`, `mt_bench`

---

## Repository Structure

```text
Spancast/
├── run_inference.sh                     # Inference & evaluation entrypoint
├── scripts/decode.py                    # vLLM speculative decoding runner
├── algo/
│   ├── spancast/                        # Spancast model (GSC + Null-Key) & Triton/CUDA kernels
│   ├── shared_drafter/                  # Text-space cross-vocab engine & Masked Parallel Tree Decoding
│   └── tree_verification/proposer.py    # vLLM SpancastProposer integration
├── runtime/
│   ├── tree_verify_runner.py            # vLLM tree-verification attention & runner integration
│   └── tree_host/                       # Rust PyO3 extension for host-side tree assembly
├── infra/                               # Shared vLLM driver, chat templates, config & protocol
├── config/                              # Eval config, 17 model configs, 18 benchmark suites
├── integrations/                        # Out-of-tree vLLM & SGLang serving plugins (`spancast-serving`)
└── assets/                              # Overview, architecture, and analysis figures
```

---

## Citation

If you find Spancast useful in your research, please cite:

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
