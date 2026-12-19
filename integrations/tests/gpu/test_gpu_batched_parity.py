"""GPU parity and latency verification for Batched Multi-Slot Stage-0 Span CUDA Graphs.

Verifies:
  1. Auto-compiled batched warp-resident CUDA kernels (`gsc_batched_dg32`,
     `cuda_solver_qkv_prep_batched_d64`, `cuda_mem_kv_write_batched_d64`) + batched Triton
     kernels (`prefix_prep_write_batched`, `null_key_draft_batched_slots`, `sparse_mixed_top1_batched`).
  2. Drafter-vocabulary token parity between exact eager reference (`use_fast_runner=False`)
     and Batched Multi-Slot CUDA Graphs (`B=2, 4, 8`, including padded `B=5 -> bucket 8`)
     across 8 distinct code prefixes, plus bit-exact 0.0 non-corruption of untouched slots.
  3. Measured CUDA-Graph wall-clock latency for `B=1` (Slot-0) vs `B=2, 4, 8` (Batched CG).
"""
from __future__ import annotations

import argparse
import statistics
import time

import numpy as np
import torch

from spancast_serving.engine import SpancastSessionPool


PROMPTS = [
    "def quicksort(arr: list[int]) -> list[int]:\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    return ",
    "class LRUCache:\n    def __init__(self, capacity: int):\n        self.cap = capacity\n        self.data = {}\n    def get(self, key: int) -> int:\n        ",
    "import asyncio\nasync def fetch_all(urls: list[str]):\n    tasks = [",
    "def binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = ",
    "struct Vec3 { float x, y, z; };\nfloat dot(Vec3 a, Vec3 b) {\n    return ",
    "SELECT u.id, u.name, COUNT(o.id) AS total_orders\nFROM users u\nLEFT JOIN orders o ON ",
    "function debounce(fn, delay) {\n  let timer = null;\n  return function(...args) {\n    ",
    "def dijkstra(graph: dict[int, list[tuple[int, int]]], start: int) -> dict[int, int]:\n    import heapq\n    dist = {start: 0}\n    pq = [(0, start)]\n    ",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spancast-hf-dir", required=True)
    ap.add_argument("--target-model-dir", required=True)
    args = ap.parse_args()

    print("=" * 76)
    print("BATCHED MULTI-SLOT CUDA GRAPH PARITY & LATENCY VERIFICATION")
    print("=" * 76)
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Exact eager PyTorch reference (no CUDA graph compilation needed)
    pool_ref = SpancastSessionPool.from_pretrained(
        args.spancast_hf_dir,
        args.target_model_dir,
        device="cuda",
        dtype=torch.bfloat16,
        max_cache_tokens=2048,
        max_sessions=8,
        use_fast_runner=False,
    )
    pool_bat = SpancastSessionPool.from_pretrained(
        args.spancast_hf_dir,
        args.target_model_dir,
        device="cuda",
        dtype=torch.bfloat16,
        max_cache_tokens=2048,
        max_sessions=8,
        use_fast_runner=True,
    )
    fr = pool_bat.fast_runner
    assert fr is not None
    print(f"CUDA warp-resident GSC active: {fr._use_cuda_gsc}")
    print(f"Batched buckets: {fr.batched_buckets} (num_slots={fr.num_slots})")

    t_cap0 = time.perf_counter()
    pool_bat.capture(mode="span", k_draft=16)
    print(f"Capture time (B=1,2,4,8 span graphs): {time.perf_counter() - t_cap0:.1f}s")

    # Encode 8 real prompts into drafter vocab via bridge
    tids_list = [pool_ref.bridge.target.encode(p, add_special_tokens=False).ids for p in PROMPTS]
    dids_list: list[np.ndarray] = []
    for i, tids in enumerate(tids_list):
        _, c, new_ids = pool_ref.bridge.commit(f"r{i}", tids)
        dids_list.append(new_ids)
        pool_ref.commit_drafter_ids(f"r{i}", c, new_ids)

    # Step 0 (prefill B=8): compare drafter-vocab tokens against exact eager PyTorch
    y_bat0 = fr.replay_span_batched([(i, 0, dids_list[i]) for i in range(8)], k_draft=16)
    torch.cuda.synchronize()
    tok_match0 = 0
    for i in range(8):
        y_ref, _ = pool_ref.draft_span_drafter_ids(f"r{i}", 16, calibrate=False)
        tok_match0 += int((y_bat0[i] == y_ref).sum().item())
    print(f"[Step 0 prefill B=8] drafter_token_match={tok_match0}/128 ({100.0 * tok_match0 / 128:.1f}%)")
    assert tok_match0 >= 118, f"Prefill batched mismatch: {tok_match0}/128"

    # Snapshot untouched slots 5..7 BEFORE padded B=5 -> bucket 8 step
    snap = (
        fr.slot_pref_k[0][5:8].clone(),
        fr.slot_pref_s[-1][5:8].clone(),
        fr.slot_mem_k[5:8].clone(),
        fr.slot_mem_v[5:8].clone(),
        fr.slot_mem_s_bnd[5:8].clone(),
        fr.slot_keys[5:8].clone(),
        fr.slot_ids[5:8].clone(),
    )

    # Step 1 (incremental append of 5 drafter tokens, padded batch size 5 -> bucket 8!)
    deltas = [y_bat0[i, :5].cpu().numpy() for i in range(8)]
    for i in range(5):
        pool_ref.commit_drafter_ids(f"r{i}", len(dids_list[i]), deltas[i])
    y_bat1 = fr.replay_span_batched([(i, len(dids_list[i]), deltas[i]) for i in range(5)], k_draft=16)
    torch.cuda.synchronize()

    # Bit-exact verification that padded lanes in B=5->8 wrote ZERO bytes to untouched slots 5..7
    diffs = [
        (fr.slot_pref_k[0][5:8] - snap[0]).abs().max().item(),
        (fr.slot_pref_s[-1][5:8] - snap[1]).abs().max().item(),
        (fr.slot_mem_k[5:8] - snap[2]).abs().max().item(),
        (fr.slot_mem_v[5:8] - snap[3]).abs().max().item(),
        (fr.slot_mem_s_bnd[5:8] - snap[4]).abs().max().item(),
        (fr.slot_keys[5:8] - snap[5]).abs().max().item(),
        int((fr.slot_ids[5:8] != snap[6]).sum().item()),
    ]
    print(f"[Step 1 padded B=5->8] untouched slots 5..7 max_abs_diff={diffs}")
    assert all(d == 0 for d in diffs), f"Padded B=5->8 corrupted untouched slots: {diffs}"

    tok_match1 = 0
    for i in range(5):
        y_ref, _ = pool_ref.draft_span_drafter_ids(f"r{i}", 16, calibrate=False)
        tok_match1 += int((y_bat1[i] == y_ref).sum().item())
    print(f"[Step 1 padded B=5->8] drafter_token_match={tok_match1}/80 ({100.0 * tok_match1 / 80:.1f}%)")
    assert tok_match1 >= 72, f"Padded batched mismatch: {tok_match1}/80"

    # Step 1 tail (r5..r7, padded B=3 -> bucket 4!)
    for i in range(5, 8):
        pool_ref.commit_drafter_ids(f"r{i}", len(dids_list[i]), deltas[i])
    y_tail = fr.replay_span_batched([(i, len(dids_list[i]), deltas[i]) for i in range(5, 8)], k_draft=16)
    torch.cuda.synchronize()
    tok_mt = 0
    for j, i in enumerate(range(5, 8)):
        y_ref, _ = pool_ref.draft_span_drafter_ids(f"r{i}", 16, calibrate=False)
        tok_mt += int((y_tail[j] == y_ref).sum().item())
    print(f"[Step 1 tail B=3->4] drafter_token_match={tok_mt}/48 ({100.0 * tok_mt / 48:.1f}%)")
    assert tok_mt >= 44, f"Tail batched mismatch: {tok_mt}/48"

    # End-to-end pool.propose_span_batch smoke test (includes bridge + pinned D2H + encode_batch)
    spans_e2e = pool_bat.propose_span_batch([(f"e{i}", tids_list[i], False) for i in range(8)], 16, drafter_horizon=16)
    assert len(spans_e2e) == 8 and all(len(s) > 0 for s in spans_e2e)
    print(f"[E2E propose_span_batch B=8] lengths={[len(s) for s in spans_e2e]}")

    # Latency benchmark: GPU replay ms for B=1 (Slot 0) vs B=2, 4, 8 (Batched CUDA Graph) at c=512, delta=6
    dummy_pref = np.arange(100, 612, dtype=np.int64)
    dummy_delta = np.arange(700, 706, dtype=np.int64)
    for sl in range(8):
        fr.replay_extend_slot(sl, 0, dummy_pref)
    torch.cuda.synchronize()

    for _ in range(10):
        fr.replay_span(512, dummy_delta, k_draft=16)
    torch.cuda.synchronize()
    times_b1 = []
    for _ in range(50):
        t0 = time.perf_counter()
        fr.replay_span(512, dummy_delta, k_draft=16)
        torch.cuda.synchronize()
        times_b1.append((time.perf_counter() - t0) * 1000.0)
    b1_med = statistics.median(times_b1)
    print(f"  [Latency] B=1 (Slot-0 CG):   {b1_med:.3f} ms total ({b1_med:.3f} ms/req)")

    for B in (2, 4, 8):
        items = [(sl, 512, dummy_delta) for sl in range(B)]
        for _ in range(10):
            fr.replay_span_batched(items, k_draft=16)
        torch.cuda.synchronize()
        ts = []
        for _ in range(50):
            t0 = time.perf_counter()
            fr.replay_span_batched(items, k_draft=16)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(ts)
        print(f"  [Latency] B={B} (Batched CG): {med:.3f} ms total ({med / B:.3f} ms/req, {B * b1_med / med:.2f}x vs serial)")

    print("ALL BATCHED MULTI-SLOT CUDA GRAPH PARITY & LATENCY CHECKS PASSED.")


if __name__ == "__main__":
    main()
