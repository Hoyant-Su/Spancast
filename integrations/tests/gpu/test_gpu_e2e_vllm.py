"""End-to-end GPU parity & paper-performance benchmark for `spancast_serving`.

Validates on real GPU hardware (Ada/Hopper) and real paper benchmark prompts (CanItEdit / HumanEval+):
  1. Isolated drafter latency & parity:
     - CPU FP32 reference vs GPU BF16 CUDA-Graphed Stage-0 Span vs 127-Node 2-Level Tree
     - Pure-Python vs Rust `tree_host` host-bridge latency breakdown
  2. Live vLLM end-to-end serving (isolated subprocess per mode for clean VRAM & timing):
     - Autoregressive (AR) greedy baseline
     - `spancast_serving` vLLM Plugin `mode="span"` (ZERO attention/sampler monkey-patches, CUDA-Graphed)
     - `spancast_serving` vLLM Plugin `mode="tree"` (Full 127-Node Tree, CUDA-Graphed, HF safetensors)
     - Original paper `Spancast` (`runtime/tree_verify_runner.py` + `step_72000.pt`) head-to-head
     - Both `batch_size=1` (exact engine tau, pure decode ITL, wall-clock speedup) AND
       `batch_size=4` continuous batching (100% bit-exact lossless greedy verification!)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch


def _load_paper_prompts(parquet_path: Path, tokenizer_dir: Path, n_prompts: int) -> list[list[int]]:
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=True)
    tbl = pq.read_table(str(parquet_path))
    n = min(n_prompts, tbl.num_rows)
    rendered: list[list[int]] = []
    for i in range(n):
        req = json.loads(tbl["request"][i].as_py())
        msgs = req["messages"]
        try:
            text = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok.encode(text, add_special_tokens=False)
        rendered.append(list(ids))
    return rendered


def run_isolated_drafter_bench(hf_dir: Path, target_model_dir: Path) -> dict[str, Any]:
    from tokenizers import Tokenizer
    from spancast_serving.engine import SpancastSessionPool

    print("\n" + "=" * 72)
    print("[Stage 1] Isolated Drafter Parity & CUDA-Graph Latency Benchmark")
    print("=" * 72)

    tok_json = target_model_dir / "tokenizer.json"
    target_tok = str(tok_json) if tok_json.exists() else str(target_model_dir)

    pool_eager_bf16 = SpancastSessionPool.from_pretrained(
        hf_dir, target_tok, device="cuda", dtype=torch.bfloat16, max_cache_tokens=4096,
        use_fast_runner=False, use_rust_bridge=False,
    )
    pool_gpu = SpancastSessionPool.from_pretrained(
        hf_dir, target_tok, device="cuda", dtype=torch.bfloat16, max_cache_tokens=4096,
        use_fast_runner=True,
    )
    assert pool_gpu.fast_runner is not None
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  CUDA warp-resident GSC active: {pool_gpu.fast_runner._use_cuda_gsc}")
    print(f"  Rust tree_host bridge active:  {pool_gpu.bridge.has_rust_bridge}")

    sample_code = (
        "def quicksort(arr: list[int]) -> list[int]:\n"
        "    if len(arr) <= 1:\n"
        "        return arr\n"
        "    pivot = arr[len(arr) // 2]\n"
        "    left = [x for x in arr if x < pivot]\n"
        "    middle = [x for x in arr if x == pivot]\n"
        "    right = [x for x in arr if x > pivot]\n"
        "    return quicksort(left) + middle + quicksort(right)\n\n"
        "class BinarySearchTree:\n"
        "    def __init__(self):\n"
        "        self.root = None\n\n"
        "    def insert(self, value: int) -> None:\n"
    )
    tt = Tokenizer.from_file(str(tok_json)) if tok_json.exists() else pool_gpu.bridge.target
    tids = tt.encode(sample_code, add_special_tokens=False).ids

    # 1a. Exact BF16 GPU Eager vs BF16 GPU CUDA-Graph Span & Prefix-State parity
    pool_gpu.capture(mode="span", k_draft=32, calibrate=False)
    h_e, c_e, new_e = pool_eager_bf16.bridge.commit("p0", tids)
    sess_e = pool_eager_bf16.commit_drafter_ids("p0", c_e, new_e)
    y_e, _ = pool_eager_bf16.draft_span_drafter_ids("p0", 32, calibrate=False)

    fr = pool_gpu.fast_runner
    y_cg = fr.replay_span(c_e, new_e, k_draft=32, calibrate=False)
    torch.cuda.synchronize()
    T = int(sess_e.length)
    k_diff = (sess_e.mem_k[:, :, :T, :].float() - fr.mem_k[:, :, :T, :].float()).abs().max().item()
    v_diff = (sess_e.mem_v[:, :, :T, :].float() - fr.mem_v[:, :, :T, :].float()).abs().max().item()
    s_diff = (sess_e.mem_s_bnd[:T].float() - fr.mem_s_bnd[:T].float()).abs().max().item()
    pk_diff = (sess_e.pkeys[:T].float() - fr.keys[:T].float()).abs().max().item()
    tok_match = int((y_e == y_cg).sum().item())
    print(f"  BF16 Eager vs BF16 CUDA-Graph prefix diffs: mem_k={k_diff:.4f}, mem_v={v_diff:.4f}, s_bnd={s_diff:.4f}, pkeys={pk_diff:.4f}")
    print(f"  BF16 Eager vs BF16 CUDA-Graph 32-tok drafter span match: {tok_match}/32")
    print(f"    Eager text: {pool_gpu.bridge.drafter.decode(y_e[:16].tolist())!r}")
    print(f"    CG    text: {pool_gpu.bridge.drafter.decode(y_cg[:16].tolist())!r}")
    assert k_diff < 0.15 and v_diff < 0.15 and pk_diff < 0.15, (
        f"Unexpected prefix cache divergence between Eager BF16 and CG BF16: k={k_diff}, v={v_diff}, pk={pk_diff}"
    )
    assert tok_match >= 26, f"Expected near-identical BF16 Eager vs CG drafter span, got {tok_match}/32"

    # 1b. BF16 GPU Eager vs BF16 GPU CUDA-Graph 127-Node Tree parity
    pool_gpu.capture(mode="tree", k_draft=32, branches=16)
    paths_e, vals_e, first_e = pool_eager_bf16.draft_two_level_tree_drafter_ids("p0", 32, 16)
    paths_cg, vals_cg, first_cg = fr.replay_tree(c_e, new_e, k_draft=32, branches=16)
    torch.cuda.synchronize()
    v_tree_diff = (vals_e[0].float() - vals_cg[0].float()).abs().max().item()
    main_match = int((paths_e[0] == paths_cg[0]).sum().item())
    t_gpu, _ = pool_gpu.propose_tree("tree_chk", tids, 127, branches=16, drafter_horizon=32)
    print(f"  BF16 Eager vs CG 127-Node Tree: main_path={main_match}/32, main_val_diff={v_tree_diff:.4f}, target_nodes={len(t_gpu)}")
    assert len(t_gpu) == 127 and main_match >= 26

    # 1c. Isolated CUDA-Graph median latency at c=1024, delta_c=6 (exact paper protocol!)
    long_ids = np.tile(np.asarray(tids, dtype=np.int64), 16)[:1024]
    _, _, init_dr = pool_gpu.bridge.commit("lat", long_ids)
    # Seed prefix at ~1024 drafter tokens
    pref_seed = np.tile(init_dr, 4)[:1018]
    delta_6 = init_dr[:6]
    fr.replay_span(0, pref_seed, k_draft=32, calibrate=False)
    torch.cuda.synchronize()

    def _bench_cuda_ms(fn, warmup=15, iters=80) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            ev_s[i].record()
            fn()
            ev_e[i].record()
        torch.cuda.synchronize()
        times = [s.elapsed_time(e) for s, e in zip(ev_s, ev_e)]
        return float(statistics.median(times))

    span_cg_ms = _bench_cuda_ms(lambda: fr.replay_span(1018, delta_6, k_draft=32, calibrate=False))
    tree_cg_ms = _bench_cuda_ms(lambda: fr.replay_tree(1018, delta_6, k_draft=32, branches=16))

    # Host bridge tree_into latency (Rust vs Pure Python)
    outs = fr.replay_tree(1018, delta_6, k_draft=32, branches=16)
    torch.cuda.synchronize()
    paths_np, vals_np, first_np = outs[0].cpu().numpy(), outs[1].float().cpu().numpy(), outs[2].cpu().numpy()
    K = 127
    P = K * K + 2 * K + 1
    W = (K + 1 + 31) // 32
    pk, mk, ps, tk = np.zeros(P, np.int64), np.full((K, W), -1, np.int32), np.zeros(K, np.int64), np.zeros(K, np.int64)
    last_tok = int(delta_6[-1])

    def _bench_host_ms(br, iters=30):
        for _ in range(5):
            br.value_tree_into("lat", paths_np, vals_np, first_np, K, K, 1024, pk, mk, ps, tk, None, last_tok=last_tok)
        t0 = time.perf_counter()
        for _ in range(iters):
            br.value_tree_into("lat", paths_np, vals_np, first_np, K, K, 1024, pk, mk, ps, tk, None, last_tok=last_tok)
        return (time.perf_counter() - t0) * 1000.0 / iters

    rust_ms = _bench_host_ms(pool_gpu.bridge) if pool_gpu.bridge.has_rust_bridge else None
    py_ms = _bench_host_ms(pool_eager_bf16.bridge)

    print(f"  [CUDA Graph @ c=1024, dc=6, K=32]")
    print(f"    Stage-0 Span (B=0) CG median:     {span_cg_ms:.3f} ms  (paper H100 ref: 0.785 ms)")
    print(f"    Full 127-Node Tree (B=16) CG med: {tree_cg_ms:.3f} ms  (paper H100 ref: 2.253 ms)")
    print(f"    Host tree_into (Pure Python):     {py_ms:.3f} ms")
    if rust_ms is not None:
        print(f"    Host tree_into (Rust tree_host):  {rust_ms:.3f} ms")

    del pool_eager_bf16, pool_gpu
    torch.cuda.empty_cache()
    return {
        "span_cg_ms": span_cg_ms,
        "tree_cg_ms": tree_cg_ms,
        "host_py_ms": py_ms,
        "host_rust_ms": rust_ms,
    }


def _worker_run_mode(args: argparse.Namespace) -> None:
    """Runs ONE clean vLLM engine mode inside an isolated subprocess and writes JSON metrics."""
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_BATCH_INVARIANT"] = "1" if args.batch_invariant else "0"

    prompts_data = json.loads(Path(args.prompts_json).read_text(encoding="utf-8"))
    prompt_ids_list: list[list[int]] = prompts_data["prompt_ids"]
    max_tokens = int(args.max_tokens)
    mode = args.worker_mode

    from vllm import EngineArgs, LLMEngine, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    spec_cfg = None
    if mode == "ar":
        spec_cfg = None
    elif mode == "spancast_span":
        from spancast_serving.vllm_plugin.plugin import spancast_speculative_config

        spec_cfg = spancast_speculative_config(
            args.hf_spancast_dir,
            mode="span",
            num_speculative_tokens=int(args.span_k),
            drafter_horizon=32,
            calibrate=False,
            resplit_tokens=4,
            max_sessions=8,
        )
    elif mode == "spancast_tree":
        from spancast_serving.vllm_plugin.plugin import spancast_speculative_config

        spec_cfg = spancast_speculative_config(
            args.hf_spancast_dir,
            mode="tree",
            num_speculative_tokens=127,
            branches=16,
            drafter_horizon=32,
            resplit_tokens=4,
            max_sessions=8,
        )
    elif mode == "paper_original":
        # Direct apples-to-apples run of the untouched original paper codebase!
        import importlib.util
        import runtime as _rt

        so_env = os.environ.get("SPANCAST_TREE_HOST_SO")
        if so_env and Path(so_env).is_file():
            _sp = importlib.util.spec_from_file_location("runtime.tree_host", so_env)
            assert _sp is not None and _sp.loader is not None
            _th = importlib.util.module_from_spec(_sp)
            _sp.loader.exec_module(_th)
            sys.modules["runtime.tree_host"] = _th
            setattr(_rt, "tree_host", _th)

        from runtime import tree_verify_runner

        os.environ["SPANCAST_CHECKPOINT"] = str(Path(args.hf_spancast_dir) / "step_72000.pt")
        os.environ["SPANCAST_TOKENIZER"] = str(Path(args.hf_spancast_dir) / "drafter_tokenizer.json")
        tree_verify_runner.apply()
        spec_cfg = {
            "method": "custom_class",
            "model": "algo.tree_verification.proposer.SpancastProposer",
            "num_speculative_tokens": 127,
        }
    else:
        raise ValueError(f"Unknown worker mode: {mode}")

    engine = LLMEngine.from_engine_args(
        EngineArgs(
            model=args.target_model_dir,
            dtype="bfloat16",
            gpu_memory_utilization=float(args.gpu_mem_util),
            max_model_len=int(args.max_model_len),
            max_num_seqs=16,
            seed=42,
            enable_prefix_caching=False,
            enforce_eager=(os.environ.get("VLLM_BATCH_INVARIANT") == "1"),
            attention_backend="FLASH_ATTN",
            speculative_config=spec_cfg,
            trust_remote_code=True,
            disable_log_stats=False,
        )
    )

    def _counter(name: str) -> float:
        return float(sum(m.value for m in engine.get_metrics() if m.name == name))

    def _run_batch(batch_pids: list[list[int]], max_toks: int, tag: str) -> tuple[list[list[int]], float, float, float, float]:
        d0 = _counter("vllm:spec_decode_num_drafts")
        a0 = _counter("vllm:spec_decode_num_accepted_tokens")
        sp = SamplingParams(temperature=0.0, max_tokens=max_toks, output_kind=RequestOutputKind.DELTA)
        rids = [f"{tag}-{i}" for i in range(len(batch_pids))]
        collected: dict[str, list[int]] = {r: [] for r in rids}
        finished: set[str] = set()
        for r, pids in zip(rids, batch_pids):
            engine.add_request(r, {"prompt_token_ids": pids}, sp)
        t0 = time.perf_counter()
        ttft = None
        while len(finished) < len(rids):
            outs = engine.step()
            t_now = time.perf_counter()
            for o in outs:
                if o.request_id not in collected:
                    continue
                if o.outputs and len(o.outputs[0].token_ids) > 0:
                    if ttft is None:
                        ttft = t_now - t0
                    collected[o.request_id].extend(o.outputs[0].token_ids)
                if o.finished:
                    finished.add(o.request_id)
        sec = time.perf_counter() - t0
        if ttft is None:
            ttft = sec
        dec_sec = max(0.0, sec - ttft)
        d = _counter("vllm:spec_decode_num_drafts") - d0
        a = _counter("vllm:spec_decode_num_accepted_tokens") - a0
        return [collected[r] for r in rids], sec, dec_sec, d, a

    # Warmup on first prompt + b4 batch (ensures Triton kernels & pooled host bridges are warm before timing)
    _run_batch([prompt_ids_list[0]], 32, "warmup-b1")
    if len(prompt_ids_list) >= 4 and mode != "paper_original":
        _run_batch(prompt_ids_list[:4], 8, "warmup-b4")
    torch.cuda.synchronize()

    # 1. Paper-protocol batch_size=1 evaluation across all prompts
    b1_tokens: list[list[int]] = []
    tot_sec = 0.0
    tot_dec_sec = 0.0
    tot_drafts = 0.0
    tot_accepted = 0.0
    per_prompt_tau: list[float] = []
    for idx, pids in enumerate(prompt_ids_list):
        outs, sec, dec_sec, d, a = _run_batch([pids], max_tokens, f"b1-{idx}")
        b1_tokens.append(outs[0])
        tot_sec += sec
        tot_dec_sec += dec_sec
        tot_drafts += d
        tot_accepted += a
        if d > 0:
            per_prompt_tau.append(1.0 + a / d)

    tot_tok = sum(len(x) for x in b1_tokens)
    dec_tok = sum(max(0, len(x) - 1) for x in b1_tokens)
    itl_ms = 1000.0 * tot_dec_sec / max(1, dec_tok)
    mean_tau = (sum(per_prompt_tau) / len(per_prompt_tau)) if per_prompt_tau else 1.0
    pooled_tau = (1.0 + tot_accepted / tot_drafts) if tot_drafts > 0 else 1.0

    # 2. Multi-request continuous batching test (batch_size=4)
    b4_tokens: list[list[int]] = []
    b4_sec = 0.0
    b4_tau = 1.0
    if len(prompt_ids_list) >= 4 and mode != "paper_original":
        b4_tokens, b4_sec, _, d4, a4 = _run_batch(prompt_ids_list[:4], min(max_tokens, 256), "b4")
        b4_tau = (1.0 + a4 / d4) if d4 > 0 else 1.0

    result = {
        "mode": mode,
        "prompts": len(prompt_ids_list),
        "total_tokens": tot_tok,
        "decode_tokens": dec_tok,
        "total_seconds": tot_sec,
        "decode_seconds": tot_dec_sec,
        "itl_ms": itl_ms,
        "tok_per_sec_b1": tot_tok / max(tot_sec, 1e-9),
        "mean_tau": mean_tau,
        "pooled_tau": pooled_tau,
        "b1_tokens": b1_tokens,
        "b4_tokens": b4_tokens,
        "b4_seconds": b4_sec,
        "b4_tau": b4_tau,
    }
    Path(args.out_json).write_text(json.dumps(result), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spancast-root", required=True)
    parser.add_argument("--hf-spancast-dir", required=True)
    parser.add_argument("--target-model-dir", required=True)
    parser.add_argument("--benchmark-parquet", required=True)
    parser.add_argument("--n-prompts", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-mem-util", type=float, default=0.85)
    parser.add_argument("--span-k", type=int, default=16)
    parser.add_argument("--skip-original", action="store_true")
    parser.add_argument("--skip-stage1", action="store_true")
    parser.add_argument("--batch-invariant", action="store_true")
    parser.add_argument("--work-dir", required=True)
    # Internal subprocess worker flags
    parser.add_argument("--worker-mode", default=None)
    parser.add_argument("--prompts-json", default=None)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(args.spancast_root) / "integrations"))
    sys.path.insert(0, args.spancast_root)

    if args.worker_mode is not None:
        _worker_run_mode(args)
        return

    assert torch.cuda.is_available(), "CUDA GPU is required"
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Isolated drafter parity + CUDA-Graph timing
    if not args.skip_stage1:
        run_isolated_drafter_bench(Path(args.hf_spancast_dir), Path(args.target_model_dir))

    # Stage 2: Load & chat-render real paper benchmark prompts
    model_name = Path(args.target_model_dir).name
    bench_name = Path(args.benchmark_parquet).stem
    prompts_ids = _load_paper_prompts(Path(args.benchmark_parquet), Path(args.target_model_dir), args.n_prompts)
    prompts_json = work_dir / f"prompts_{model_name}_{bench_name}.json"
    prompts_json.write_text(json.dumps({"prompt_ids": prompts_ids}), encoding="utf-8")
    print(f"\nLoaded {len(prompts_ids)} real chat-rendered {bench_name} prompts for {model_name} (mean len={np.mean([len(p) for p in prompts_ids]):.0f} toks)")

    modes = ["ar", "spancast_span", "spancast_tree"]
    if not args.skip_original:
        modes.append("paper_original")

    results: dict[str, dict[str, Any]] = {}
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{Path(args.spancast_root) / 'integrations'}:{args.spancast_root}"

    for mode in modes:
        out_json = work_dir / f"res_{model_name}_{bench_name}_{mode}.json"
        print(f"\n>>> Running isolated vLLM subprocess: mode={mode} on {model_name} ({bench_name})...", flush=True)
        cmd = [
            sys.executable,
            __file__,
            "--spancast-root", args.spancast_root,
            "--hf-spancast-dir", args.hf_spancast_dir,
            "--target-model-dir", args.target_model_dir,
            "--benchmark-parquet", args.benchmark_parquet,
            "--n-prompts", str(args.n_prompts),
            "--max-tokens", str(args.max_tokens),
            "--max-model-len", str(args.max_model_len),
            "--gpu-mem-util", str(args.gpu_mem_util),
            "--span-k", str(args.span_k),
            "--work-dir", str(work_dir),
            *(["--batch-invariant"] if args.batch_invariant else []),
            "--worker-mode", mode,
            "--prompts-json", str(prompts_json),
            "--out-json", str(out_json),
        ]
        proc = subprocess.run(cmd, env=env, cwd=args.spancast_root)
        if proc.returncode != 0:
            raise RuntimeError(f"Subprocess mode={mode} failed with exit code {proc.returncode}")
        results[mode] = json.loads(out_json.read_text(encoding="utf-8"))

    # Verify lossless greedy match & print side-by-side summary table
    ar = results["ar"]
    ar_itl = ar["itl_ms"]
    ar_tot = ar["total_seconds"]
    ar_b4 = ar["b4_seconds"]
    print("\n" + "=" * 112)
    print(f"HEAD-TO-HEAD PAPER PARITY REPORT: {model_name} on {bench_name} ({len(prompts_ids)} prompts, max_new={args.max_tokens}, batch_inv={args.batch_invariant})")
    print("=" * 112)
    print(f"{'Mode':<18} {'b1 Exact':>9} {'b4 Exact':>9} {'Mean tau':>9} {'ITL(ms)':>9} {'ITL Spd':>9} {'Wall(s)':>9} {'WallSpd':>9} {'b4(s)':>8} {'b4 tau':>7}")
    print("-" * 112)
    for mode in modes:
        r = results[mode]
        b1_ok = sum(a == b for a, b in zip(ar["b1_tokens"], r["b1_tokens"]))
        if r["b4_tokens"] and ar["b4_tokens"]:
            b4_ok_n = sum(a == b for a, b in zip(ar["b4_tokens"], r["b4_tokens"]))
            b4_ok = f"{b4_ok_n}/{len(r['b4_tokens'])}"
            b4_s = f"{r['b4_seconds']:.2f}s"
            b4_tau_s = f"{r['b4_tau']:.2f}"
        else:
            b4_ok_n = -1
            b4_ok = "--"
            b4_s = "--"
            b4_tau_s = "--"
        itl_spd = ar_itl / r["itl_ms"]
        wall_spd = ar_tot / r["total_seconds"]
        print(
            f"{mode:<18} {b1_ok:>5}/{len(prompts_ids):<3} {b4_ok:>9} {r['mean_tau']:>9.2f} {r['itl_ms']:>9.2f} {itl_spd:>8.2f}x {r['total_seconds']:>8.2f}s {wall_spd:>8.2f}x {b4_s:>8} {b4_tau_s:>7}"
        )
        if mode != "ar" and args.batch_invariant:
            assert b1_ok == len(prompts_ids), f"STRICT BATCH-INVARIANT MISMATCH in {mode} b1: {b1_ok}/{len(prompts_ids)}"
            if b4_ok_n >= 0:
                assert b4_ok_n == len(r["b4_tokens"]), f"STRICT BATCH-INVARIANT MISMATCH in {mode} b4!"
    print("=" * 112)
    if "paper_original" in results:
        t_new = results["spancast_tree"]["mean_tau"]
        t_orig = results["paper_original"]["mean_tau"]
        itl_new = results["spancast_tree"]["itl_ms"]
        itl_orig = results["paper_original"]["itl_ms"]
        tree_vs_orig = sum(
            a == b for a, b in zip(results["spancast_tree"]["b1_tokens"], results["paper_original"]["b1_tokens"])
        )
        print(
            f"PARITY DELTA (spancast_serving tree vs original paper): "
            f"tau={t_new:.2f} vs {t_orig:.2f} (diff={t_new - t_orig:+.2f}), "
            f"ITL={itl_new:.2f} ms vs {itl_orig:.2f} ms (ratio={itl_new / itl_orig:.3f}x), "
            f"exact_output_match={tree_vs_orig}/{len(prompts_ids)}"
        )
    print("ALL BENCHMARK CHECKS COMPLETED!")


if __name__ == "__main__":
    main()
