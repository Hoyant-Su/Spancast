"""Unit and contract tests for the out-of-tree `spancast-serving` vLLM plugin.

Verifies:
  1. Zero-import `vllm.general_plugins` auto-discovery for `method="spancast"`
     (both `mode="span"` and `mode="tree"`), including pickle round-trip across
     multiprocess `EngineCore` boundaries.
  2. Vectorized pure-NumPy `pack_tree_verification_into` bit-exact parity and
     latency vs compiled Rust `tree_host.so`.
  3. Multi-slot Slot-0 swap/flush/load state machine in `SpancastSessionPool`
     under interleaved concurrent requests, resplit rewinds, and evictions.
"""
from __future__ import annotations

import argparse
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch


def test_zero_import_vllm_plugin_discovery(target_model_dir: str, spancast_hf_dir: str) -> None:
    """Spawn a clean subprocess that NEVER imports `spancast_serving` and verify vLLM auto-loads it."""
    code = f"""
import pickle, sys
assert "spancast_serving" not in sys.modules
from vllm import platforms
if platforms.current_platform.is_unspecified():
    from vllm.platforms.cpu import CpuPlatform
    platforms.current_platform = CpuPlatform()
from vllm.config import ModelConfig, ParallelConfig
from vllm.engine.arg_utils import EngineArgs

for mode, exp_k in [("span", 16), ("tree", 127), ("auto", 127)]:
    ea = EngineArgs(
        model={target_model_dir!r},
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=1024,
        speculative_config={{
            "method": "spancast",
            "model": {spancast_hf_dir!r},
            "speculator_options": {{"mode": mode, "branches": 16}},
        }},
    )
    assert "spancast_serving" in sys.modules, "vllm.general_plugins did not load spancast_serving!"
    mcfg = ModelConfig(model={target_model_dir!r}, dtype="bfloat16", max_model_len=1024)
    pcfg = ParallelConfig()
    scfg = ea.create_speculative_config(mcfg, pcfg)
    assert scfg is not None
    assert scfg.num_speculative_tokens == exp_k, f"Expected k={{exp_k}}, got {{scfg.num_speculative_tokens}}"
    if mode == "auto":
        assert scfg.num_speculative_tokens_per_batch_size is not None, "mode='auto' missing dynamic SD schedule!"
    # Verify multiprocess ZMQ/pickle round-trip preserves exact options!
    scfg_rt = pickle.loads(pickle.dumps(scfg))
    from spancast_serving.vllm_plugin.plugin import decode_legacy_model_spec
    opts = getattr(scfg_rt, "speculator_options", None) or decode_legacy_model_spec(scfg_rt.model)
    assert opts["mode"] == mode, f"Lost mode after pickle: {{opts}}"
    assert opts["branches"] == 16, f"Lost branches after pickle: {{opts}}"
    if "model" in opts:
        assert opts["model"] == {spancast_hf_dir!r}, f"Lost model path after pickle: {{opts}}"
    print(f"[PASS] zero-import vLLM plugin auto-discovery + pickle round-trip (mode={{mode}}, k={{exp_k}})")
"""
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    if res.returncode != 0:
        raise AssertionError(f"Zero-import plugin test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    for line in res.stdout.splitlines():
        if "[PASS]" in line:
            print(line)


def test_vectorized_tree_pack_parity(spancast_hf_dir: str, target_model_dir: str) -> None:
    """Verify vectorized pure-NumPy `pack_tree_verification_into` matches Rust `tree_host` bit-for-bit."""
    from spancast_serving.bridge import VocabBridge

    tok_json = Path(spancast_hf_dir) / "tokenizer.json"
    br_rust = VocabBridge(tok_json, target_model_dir, resplit_tokens=4, use_rust_bridge=True)
    br_py = VocabBridge(tok_json, target_model_dir, resplit_tokens=4, use_rust_bridge=False)

    # Seed identical prefix
    seed_ids = br_py.target.encode("def fib(n):\n    if n <= 1:\n        return n\n    return ", add_special_tokens=False).ids
    br_rust.commit("r0", seed_ids)
    br_py.commit("r0", seed_ids)

    rng = np.random.default_rng(42)
    R, L, size, sched_k, base_pos = 33, 32, 127, 127, 250
    words = (size + 1 + 31) // 32
    # Construct realistic multi-branch paths over common ASCII/code drafter IDs
    vocab_n = min(4000, br_py.drafter.get_vocab_size())
    paths = rng.integers(32, vocab_n, size=(R, L), dtype=np.int64)
    # Make rows share prefixes so prefix tree has real branching + multi-run ancestors
    for i in range(1, 17):
        at = int(rng.integers(0, 12))
        paths[i, :at] = paths[0, :at]
    for i in range(17, R):
        parent_row = int(rng.integers(1, 17))
        at = int(rng.integers(2, 16))
        paths[i, :at] = paths[parent_row, :at]
    values = np.cumprod(rng.uniform(0.75, 0.99, size=(R, L)).astype(np.float32), axis=1)
    first = np.array([0] + [int(rng.integers(0, 10)) for _ in range(R - 1)], dtype=np.int64)

    def _alloc():
        return (
            np.zeros(size * size + 2 * size + 1, dtype=np.int64),
            np.zeros((size, words), dtype=np.int32),
            np.zeros(size, dtype=np.int64),
            np.zeros(size, dtype=np.int64),
            np.zeros((size, 4), dtype=np.int32),
        )

    py_bufs = _alloc()
    k_py, md_py = br_py.value_tree_into("r0", paths, values, first, size, sched_k, base_pos, *py_bufs)

    # Benchmark pure-Python latency (20 iterations)
    t0 = time.perf_counter()
    for _ in range(20):
        br_py.value_tree_into("r0", paths, values, first, size, sched_k, base_pos, *py_bufs)
    py_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

    if br_rust.has_rust_bridge:
        ru_bufs = _alloc()
        k_ru, md_ru = br_rust.value_tree_into("r0", paths, values, first, size, sched_k, base_pos, *ru_bufs)
        t0 = time.perf_counter()
        for _ in range(20):
            br_rust.value_tree_into("r0", paths, values, first, size, sched_k, base_pos, *ru_bufs)
        ru_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

        assert (k_py, md_py) == (k_ru, md_ru), f"(k, md) mismatch: {(k_py, md_py)} vs {(k_ru, md_ru)}"
        names = ["packed", "masks", "pos", "tok", "aux"]
        for nm, a, b in zip(names, py_bufs, ru_bufs):
            if nm == "packed":
                assert np.array_equal(a, b), f"Mismatch in {nm}"
            else:
                assert np.array_equal(a[:k_py], b[:k_py]), f"Mismatch in {nm}[:{k_py}]"
        print(
            f"[PASS] vectorized pure-Python value_tree_into bit-exact vs Rust "
            f"(k={k_py}, max_depth={md_py}, py={py_ms:.2f} ms, rust={ru_ms:.2f} ms)"
        )
    else:
        assert k_py > 0 and md_py > 0
        print(f"[PASS] vectorized pure-Python value_tree_into (k={k_py}, max_depth={md_py}, py={py_ms:.2f} ms)")


def test_multislot_swap_state_machine(spancast_hf_dir: str) -> None:
    """Verify Slot-0 dirty-tail flush & full-prefix load across 4 concurrent requests + rewinds + eviction."""
    from dataclasses import replace
    from spancast_serving.config import SpancastConfig
    from spancast_serving.engine import SpancastSessionPool
    from spancast_serving.modeling import SpancastModel

    base_cfg = SpancastConfig.from_json(Path(spancast_hf_dir) / "config.json")
    cfg = replace(
        base_cfg,
        vocab_size=64,
        width=32,
        layers=2,
        heads=2,
        decoder_heads=2,
        head_dim=16,
        gsc_prefix_groups=2,
        gsc_decoder_groups=2,
        gsc_group_dim=16,
        draft_capacity=8,
    )
    model = SpancastModel(cfg)

    class _MockFastRunner:
        def __init__(self, m: SpancastModel, cap: int = 128):
            self.model = m
            self.cache_tokens = cap
            S_p = cfg.gsc_prefix_groups * cfg.gsc_group_dim
            S_s = cfg.gsc_decoder_groups * cfg.gsc_group_dim
            self.pref_k = [torch.zeros((1, cfg.heads, cap, cfg.head_dim)) for _ in range(cfg.layers)]
            self.pref_v = [torch.zeros((1, cfg.heads, cap, cfg.head_dim)) for _ in range(cfg.layers)]
            self.pref_s = [torch.zeros((cap + 1, S_p)) for _ in range(cfg.layers)]
            self.mem_k = torch.zeros((1, cfg.decoder_heads, cap, cfg.head_dim))
            self.mem_v = torch.zeros((1, cfg.decoder_heads, cap, cfg.head_dim))
            self.mem_s_bnd = torch.zeros((cap, S_s))
            self.keys = torch.zeros((cap, cfg.width))
            self.ids = torch.zeros((cap,), dtype=torch.long)
            self.active_req_id = None
            self.active_len = 0
            self.active_dirty_start = 0

        def write_step(self, start_pos: int, tokens: list[int]) -> None:
            # Verify previously committed prefix in Slot 0 matches expected monotonic pattern
            end_pos = start_pos + len(tokens)
            for idx, tok in enumerate(tokens):
                pos = start_pos + idx
                val = float(tok)
                for li in range(cfg.layers):
                    self.pref_k[li][:, :, pos, :].fill_(val + li)
                    self.pref_v[li][:, :, pos, :].fill_(val - li)
                    self.pref_s[li][pos, :].fill_(val * 2.0 + li)
                self.mem_k[:, :, pos, :].fill_(val + 10.0)
                self.mem_v[:, :, pos, :].fill_(val + 20.0)
                self.mem_s_bnd[pos, :].fill_(val + 30.0)
                self.keys[pos, :].fill_(val + 40.0)
                self.ids[pos] = tok
            self.active_dirty_start = min(self.active_dirty_start, start_pos)
            self.active_len = end_pos

        def save_slot_to_session(self, sess, start_pos: int, end_pos: int) -> None:
            if end_pos > start_pos:
                for li in range(cfg.layers):
                    sess.pref_k[li][:, :, start_pos:end_pos, :].copy_(self.pref_k[li][:, :, start_pos:end_pos, :])
                    sess.pref_v[li][:, :, start_pos:end_pos, :].copy_(self.pref_v[li][:, :, start_pos:end_pos, :])
                    sess.pref_s[li][start_pos:end_pos, :].copy_(self.pref_s[li][start_pos:end_pos, :])
                sess.mem_k[:, :, start_pos:end_pos, :].copy_(self.mem_k[:, :, start_pos:end_pos, :])
                sess.mem_v[:, :, start_pos:end_pos, :].copy_(self.mem_v[:, :, start_pos:end_pos, :])
                sess.mem_s_bnd[start_pos:end_pos, :].copy_(self.mem_s_bnd[start_pos:end_pos, :])
                sess.pkeys[start_pos:end_pos, :].copy_(self.keys[start_pos:end_pos, :])
                sess.ids[start_pos:end_pos].copy_(self.ids[start_pos:end_pos])
            sess.length = end_pos

        def load_session_to_slot(self, sess, length: int) -> None:
            if length <= 0:
                return
            for li in range(cfg.layers):
                self.pref_k[li][:, :, :length, :].copy_(sess.pref_k[li][:, :, :length, :])
                self.pref_v[li][:, :, :length, :].copy_(sess.pref_v[li][:, :, :length, :])
                self.pref_s[li][:length, :].copy_(sess.pref_s[li][:length, :])
            self.mem_k[:, :, :length, :].copy_(sess.mem_k[:, :, :length, :])
            self.mem_v[:, :, :length, :].copy_(sess.mem_v[:, :, :length, :])
            self.mem_s_bnd[:length, :].copy_(sess.mem_s_bnd[:length, :])
            self.keys[:length, :].copy_(sess.pkeys[:length, :])
            self.ids[:length].copy_(sess.ids[:length])

    pool = SpancastSessionPool(model, initial_capacity=32, max_cache_tokens=128, max_sessions=4, use_fast_runner=False)
    fr = _MockFastRunner(model, cap=128)
    pool.fast_runner = fr

    # Ground-truth token history per request across 4 interleaved requests
    truth: dict[str, list[int]] = {f"r{i}": [] for i in range(4)}

    # Step 0: prefill 4 requests with distinct token ranges
    for i, rid in enumerate(["r0", "r1", "r2", "r3"]):
        toks = [100 * (i + 1) + j for j in range(10 + i)]
        assert pool._prepare_cudagraph_slot(rid, 0, len(toks))
        fr.write_step(0, toks)
        truth[rid] = list(toks)

    # Steps 1..4: interleaved decode WITH resplit rewinds of 2 tokens!
    for step in range(1, 5):
        for i, rid in enumerate(["r0", "r1", "r2", "r3"]):
            assert pool.has_cached_session(rid)
            rewind = 2 if step % 2 == 0 else 0
            c = len(truth[rid]) - rewind
            new_toks = [1000 * step + 100 * (i + 1) + j for j in range(rewind + 4)]
            h = c + len(new_toks)
            assert pool._prepare_cudagraph_slot(rid, c, h)
            # Before writing new tokens, verify [0:c] in Slot 0 matches ground truth 100%!
            exp_prefix = torch.tensor(truth[rid][:c], dtype=torch.long)
            assert torch.equal(fr.ids[:c], exp_prefix), f"ids prefix mismatch for {rid} step {step}"
            for pos, tok in enumerate(truth[rid][:c]):
                assert float(fr.pref_s[1][pos, 0]) == float(tok) * 2.0 + 1.0
                assert float(fr.mem_s_bnd[pos, 0]) == float(tok) + 30.0
                assert float(fr.keys[pos, 0]) == float(tok) + 40.0
            fr.write_step(c, new_toks)
            truth[rid] = truth[rid][:c] + new_toks

    # Evict r1 and r3, keep r0 and r2, verify remaining sessions remain intact
    pool.evict_missing({"r0", "r2"})
    assert not pool.has_cached_session("r1")
    assert not pool.has_cached_session("r3")
    for rid in ["r0", "r2"]:
        assert pool.has_cached_session(rid)
        c = len(truth[rid])
        assert pool._prepare_cudagraph_slot(rid, c, c + 3)
        assert torch.equal(fr.ids[:c], torch.tensor(truth[rid], dtype=torch.long))

    print("[PASS] multi-slot CUDA-Graph Slot-0 swap/flush/load + resplit rewind + eviction")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spancast-hf-dir", required=True)
    ap.add_argument("--target-model-dir", required=True)
    args = ap.parse_args()

    test_multislot_swap_state_machine(args.spancast_hf_dir)
    test_vectorized_tree_pack_parity(args.spancast_hf_dir, args.target_model_dir)
    test_zero_import_vllm_plugin_discovery(args.target_model_dir, args.spancast_hf_dir)
    print("\nALL OUT-OF-TREE PLUGIN TESTS PASSED.")


if __name__ == "__main__":
    main()
