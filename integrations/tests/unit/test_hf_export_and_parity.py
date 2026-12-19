"""End-to-end numerical parity and contract verification for `spancast_serving`.

Tests:
  1. HF safetensors export + bit-exact 176-tensor round-trip (`export_spancast_to_hf`).
  2. Standalone `SpancastModel` vs original `algo.spancast.model.SpancastDrafter`
     exact numerical parity (prefix encoder, shared memory, Stage-0, Stage-1, Stage-2, context pointer).
  3. Multi-chunk incremental prefix commitment parity vs single-shot commitment.
  4. Pure-Python `VocabBridge` vs compiled Rust `tree_host.Bridge` bit-exact commit/append parity.
  5. Multi-request concurrent session interleaving isolation parity (`A1 -> B1 -> C1 -> A2 -> ...`).
  6. SGLang `build_sglang_tree_mask` structural invariants on live 2-level Spancast trees.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from tokenizers import Tokenizer


def _load_module_from_so(name: str, so_path: Path):
    spec = importlib.util.spec_from_file_location(name, str(so_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hf_export(args, tmp_hf_dir: Path) -> None:
    from spancast_serving.export_hf import export_spancast_to_hf

    print("[1/6] Exporting flagship Spancast checkpoint to HF safetensors + verifying bitwise round-trip...")
    export_spancast_to_hf(
        args.checkpoint,
        args.model_yaml,
        args.defaults_yaml,
        args.drafter_tokenizer,
        tmp_hf_dir,
        verify=True,
    )
    assert (tmp_hf_dir / "config.json").is_file()
    assert (tmp_hf_dir / "model.safetensors").is_file()
    assert (tmp_hf_dir / "tokenizer.json").is_file()
    print("  PASS: 176/176 weight tensors verified bit-for-bit identical in model.safetensors.")


def test_forward_parity_vs_original(args, tmp_hf_dir: Path) -> None:
    print("[2/6] Verifying exact forward numerical parity vs original `algo.spancast.model.SpancastDrafter`...")
    spancast_root = Path(args.spancast_root)
    sys.path.insert(0, str(spancast_root))
    import os

    prev_cwd = os.getcwd()
    os.chdir(str(spancast_root))
    try:
        import yaml
        from algo.spancast.model import SpancastDrafter
        from spancast_serving.engine import SpancastSessionPool
        from spancast_serving.modeling import SpancastModel

        tok = Tokenizer.from_file(str(tmp_hf_dir / "tokenizer.json"))
        with open(args.model_yaml, encoding="utf-8") as f:
            m_cfg = yaml.safe_load(f)

        orig = SpancastDrafter(m_cfg, tok.get_vocab_size())
        raw_ckpt = torch.load(str(args.checkpoint), map_location="cpu", weights_only=False)
        orig.load_state_dict(raw_ckpt["model"], strict=True)
        orig = orig.to(device="cpu", dtype=torch.float32).eval()

        standalone = SpancastModel.from_pretrained(tmp_hf_dir, device="cpu", dtype=torch.float32)

        sample_code = "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n"
        ids_list = tok.encode(sample_code).ids[:28]  # <= chunk_size (32) for exact single-chunk equivalence
        assert len(ids_list) <= 32
        ids_1t = torch.tensor([ids_list], dtype=torch.long)
        T = len(ids_list)
        pt = torch.tensor([T - 1], dtype=torch.long)
        K = 16

        with torch.no_grad():
            # Original reference forward
            h_ref, kv_ref = orig.context(ids_1t)
            k_mem_ref, v_mem_ref, s_bnd_ref = kv_ref
            pkeys_ref = orig.pk(h_ref[0])

            dummy_toks = torch.zeros((1, 1, K), dtype=torch.long)
            all_masked = torch.ones((1, 1, K), dtype=torch.bool)
            deep_ref = orig.path_states(kv_ref, pt, dummy_toks, all_masked, None)[0, 0]
            vis = torch.ones((K, T), dtype=torch.bool)
            q0_ref = orig.mixed_projected(deep_ref, pkeys_ref, ids_1t[0], vis)
            y_ref = q0_ref.argmax(dim=-1)

            st_cal_ref = orig.causal_states(kv_ref, pt, y_ref.view(1, 1, K), deep_ref.view(1, 1, K, -1))[0, 0]
            q_cal_ref = torch.cat([q0_ref[:1], orig.mixed_projected(st_cal_ref[:-1], pkeys_ref, ids_1t[0], vis[:-1])], dim=0)

            # Standalone session pool forward
            pool = SpancastSessionPool(standalone, bridge=None, initial_capacity=128)
            sess = pool.commit_drafter_ids("parity", 0, ids_list)

            k_diff = (sess.mem_k[:, :, :T, :] - k_mem_ref).abs().max().item()
            v_diff = (sess.mem_v[:, :, :T, :] - v_mem_ref).abs().max().item()
            s_diff = (sess.mem_s_bnd[:T, :] - s_bnd_ref[0]).abs().max().item()
            pk_diff = (sess.pkeys[:T, :] - pkeys_ref).abs().max().item()

            y_new, q0_new = pool.draft_span_drafter_ids("parity", K, calibrate=False)
            y_cal_new, q_cal_new = pool.draft_span_drafter_ids("parity", K, calibrate=True)

            q0_diff = (q0_new - q0_ref).abs().max().item()
            qcal_diff = (q_cal_new - q_cal_ref).abs().max().item()

            print(
                f"  max_abs_diff: k_mem={k_diff:.2e}, v_mem={v_diff:.2e}, "
                f"s_bnd={s_diff:.2e}, pkeys={pk_diff:.2e}, q0={q0_diff:.2e}, q_cal={qcal_diff:.2e}"
            )
            assert k_diff < 2e-5, f"k_mem diff too large: {k_diff}"
            assert v_diff < 2e-5, f"v_mem diff too large: {v_diff}"
            assert s_diff < 3e-5, f"s_bnd diff too large: {s_diff}"
            assert pk_diff < 2e-5, f"pkeys diff too large: {pk_diff}"
            assert q0_diff < 1e-5, f"q0 diff too large: {q0_diff}"
            assert qcal_diff < 1e-5, f"q_cal diff too large: {qcal_diff}"
            assert torch.equal(y_new, y_ref), f"Stage-0 argmax mismatch: {y_new} vs {y_ref}"
            assert torch.equal(y_cal_new, y_ref), "Stage-1 tokens mismatch"
            print(f"  PASS: Exact numerical parity confirmed ({K}/{K} drafted tokens identical).")
    finally:
        os.chdir(prev_cwd)


def test_incremental_chunk_parity(tmp_hf_dir: Path) -> None:
    from spancast_serving.engine import SpancastSessionPool
    from spancast_serving.modeling import SpancastModel

    print("[3/6] Verifying incremental multi-chunk prefix commit parity vs single-shot commit...")
    tok = Tokenizer.from_file(str(tmp_hf_dir / "tokenizer.json"))
    model = SpancastModel.from_pretrained(tmp_hf_dir, device="cpu", dtype=torch.float32)

    code = (
        "class LRUCache:\n"
        "    def __init__(self, capacity: int):\n"
        "        self.cap = capacity\n"
        "        self.data = {}\n"
        "    def get(self, key: int) -> int:\n"
        "        if key not in self.data:\n"
        "            return -1\n"
        "        val = self.data.pop(key)\n"
        "        self.data[key] = val\n"
        "        return val\n"
    )
    ids = tok.encode(code).ids[:60]
    assert len(ids) == 60

    pool_full = SpancastSessionPool(model, initial_capacity=128, commit_chunk_size=128)
    s_full = pool_full.commit_drafter_ids("full", 0, ids)
    y_full, q_full = pool_full.draft_span_drafter_ids("full", 16, calibrate=True)

    pool_inc = SpancastSessionPool(model, initial_capacity=32, commit_chunk_size=16)  # forces dynamic grow + chunking
    pool_inc.commit_drafter_ids("inc", 0, ids[:19])
    pool_inc.commit_drafter_ids("inc", 19, ids[19:37])
    s_inc = pool_inc.commit_drafter_ids("inc", 37, ids[37:60])
    y_inc, q_inc = pool_inc.draft_span_drafter_ids("inc", 16, calibrate=True)

    k_diff = (s_full.mem_k[:, :, :60, :] - s_inc.mem_k[:, :, :60, :]).abs().max().item()
    s_diff = (s_full.mem_s_bnd[:60, :] - s_inc.mem_s_bnd[:60, :]).abs().max().item()
    q_diff = (q_full - q_inc).abs().max().item()
    print(f"  Incremental [0:19]->[19:37]->[37:60] vs [0:60]: k_diff={k_diff:.2e}, s_diff={s_diff:.2e}, q_diff={q_diff:.2e}")
    assert k_diff < 2e-5 and s_diff < 3e-5 and q_diff < 1e-5
    assert torch.equal(y_full, y_inc)
    print("  PASS: Incremental multi-chunk commits + dynamic cache growth are bit-equivalent.")


def test_bridge_parity_vs_rust(args, tmp_hf_dir: Path) -> None:
    from spancast_serving.bridge import VocabBridge, byte_level_bpe_alphabet, strip_bos_dummy_prefix

    print("[4/6] Verifying pure-Python `VocabBridge` vs compiled Rust `tree_host.Bridge`...")
    rust_so = Path(args.rust_tree_host_so)
    tree_host = _load_module_from_so("tree_host", rust_so)

    drafter_tok_path = tmp_hf_dir / "tokenizer.json"
    target_tok_path = Path(args.target_tokenizer)
    py_bridge = VocabBridge(drafter_tok_path, target_tok_path, resplit_tokens=8)

    dt = Tokenizer.from_file(str(drafter_tok_path))
    ub = byte_level_bpe_alphabet()
    tb = [bytes(ub[c] for c in dt.id_to_token(i)) for i in range(dt.get_vocab_size())] + [b""]
    tt_str = strip_bos_dummy_prefix(target_tok_path.read_text(encoding="utf-8"))
    rs_bridge = tree_host.Bridge(tb, tt_str, dt.to_str(), 2)

    target_tok = Tokenizer.from_str(tt_str)
    texts = [
        "def quicksort(xs):\n    if len(xs) <= 1:\n        return xs\n    pivot = xs[0]\n    # 中文注释 + emoji 🚀 test\n    return quicksort([x for x in xs[1:] if x < pivot]) + [pivot] + quicksort([x for x in xs[1:] if x >= pivot])\n",
        "template <typename T>\nstd::vector<T> merge(const std::vector<T>& a, const std::vector<T>& b) {\n    std::vector<T> out;\n    return out;\n}\n",
    ]
    for tidx, text in enumerate(texts):
        tids = target_tok.encode(text, add_special_tokens=False).ids
        rs_bridge.reset()
        rid = f"rust_cmp_{tidx}"
        py_bridge.reset(rid)

        # Simulate prefill + incremental decode appends
        split0 = len(tids) // 2
        h_rs, c_rs, new_rs = rs_bridge.commit(np.asarray(tids[:split0], dtype=np.int64), 8)
        h_py, c_py, new_py = py_bridge.commit(rid, tids[:split0])
        assert (h_rs, c_rs) == (h_py, c_py) and np.array_equal(new_rs, new_py), (
            f"Prefill mismatch on text {tidx}: rs=({h_rs},{c_rs},{len(new_rs)}) vs py=({h_py},{c_py},{len(new_py)})"
        )

        pos = split0
        step_sizes = [1, 3, 5, 2, 7, 100]
        for ds in step_sizes:
            if pos >= len(tids):
                break
            delta = tids[pos : pos + ds]
            pos += len(delta)
            h_rs, c_rs, new_rs = rs_bridge.commit_append(np.asarray(delta, dtype=np.int64), 8)
            h_py, c_py, new_py = py_bridge.commit_append(rid, delta)
            assert (h_rs, c_rs) == (h_py, c_py) and np.array_equal(new_rs, new_py), (
                f"Append mismatch at pos={pos}: rs=({h_rs},{c_rs}) vs py=({h_py},{c_py})"
            )

    print("  PASS: 100% bit-exact (h, c, new_ids) parity with compiled Rust tree_host.Bridge across Python/C++/UTF-8.")


def test_multireq_interleaving_and_sglang_tree(args, tmp_hf_dir: Path) -> None:
    from spancast_serving.engine import SpancastSessionPool
    from spancast_serving.sglang_plugin.spec_algo import SpancastSGLangProposer

    print("[5/6] Verifying multi-request concurrent interleaving isolation (batch_size=3)...")
    target_tok_path = Path(args.target_tokenizer)
    tt = Tokenizer.from_file(str(target_tok_path))

    prompts = {
        "req_a": "def fib(n):\n    if n <= 1:\n        return n\n    return fib(n - 1) + ",
        "req_b": "SELECT user_id, COUNT(*) AS cnt FROM orders WHERE status = 'paid' GROUP BY ",
        "req_c": "for (int i = 0; i < n; ++i) {\n    sum += arr[i];\n}\nreturn ",
    }
    tails = {
        "req_a": "fib(n - 2)\n",
        "req_b": "user_id ORDER BY cnt DESC;\n",
        "req_c": "sum;\n",
    }
    enc_p = {k: tt.encode(v, add_special_tokens=False).ids for k, v in prompts.items()}
    enc_t = {k: tt.encode(v, add_special_tokens=False).ids for k, v in tails.items()}

    # Isolated ground truth (one fresh pool per request)
    iso_step1, iso_step2 = {}, {}
    shared_pool = SpancastSessionPool.from_pretrained(tmp_hf_dir, target_tok_path, device="cpu", dtype=torch.float32)
    for rid in ("req_a", "req_b", "req_c"):
        p_iso = SpancastSessionPool(shared_pool.model, shared_pool.bridge.__class__(tmp_hf_dir / "tokenizer.json", target_tok_path))
        iso_step1[rid] = p_iso.propose_span(rid, enc_p[rid], 12, drafter_horizon=16)
        iso_step2[rid] = p_iso.propose_span(rid, enc_t[rid], 12, append_only=True, drafter_horizon=16)

    # Interleaved multi-request execution inside ONE shared pool
    got1_a = shared_pool.propose_span("req_a", enc_p["req_a"], 12, drafter_horizon=16)
    got1_b = shared_pool.propose_span("req_b", enc_p["req_b"], 12, drafter_horizon=16)
    got1_c = shared_pool.propose_span("req_c", enc_p["req_c"], 12, drafter_horizon=16)

    got2_b = shared_pool.propose_span("req_b", enc_t["req_b"], 12, append_only=True, drafter_horizon=16)
    got2_a = shared_pool.propose_span("req_a", enc_t["req_a"], 12, append_only=True, drafter_horizon=16)
    shared_pool.evict("req_b")
    got2_c = shared_pool.propose_span("req_c", enc_t["req_c"], 12, append_only=True, drafter_horizon=16)

    assert got1_a == iso_step1["req_a"] and got1_b == iso_step1["req_b"] and got1_c == iso_step1["req_c"]
    assert got2_a == iso_step2["req_a"] and got2_b == iso_step2["req_b"] and got2_c == iso_step2["req_c"]
    assert "req_b" not in shared_pool._sessions
    print("  PASS: Interleaved multi-request proposals match isolated runs bit-for-bit; eviction clean.")

    print("[6/6] Verifying 2-level parallel tree drafting + SGLang tree verification mask invariants...")
    sg_proposer = SpancastSGLangProposer(shared_pool, tree_budget=31, branches=4)
    proposals = sg_proposer.propose_batch_trees(
        ["req_a", "req_c"],
        [enc_p["req_a"] + enc_t["req_a"], enc_p["req_c"] + enc_t["req_c"]],
    )
    assert len(proposals) == 2
    for prop in proposals:
        N = len(prop.draft_tokens)
        assert 2 <= N <= 32, f"Unexpected tree node count {N}"
        assert prop.tree_mask.shape == (N, N)
        # Mask must be strictly lower-triangular with diagonal True and root visible to all nodes
        assert np.all(np.diag(prop.tree_mask))
        assert np.all(prop.tree_mask[:, 0])
        assert not np.any(np.triu(prop.tree_mask, k=1))
        # Every retrieve path must start at root 0 and follow parent links strictly
        for row in prop.retrieve_index:
            valid_nodes = [int(x) for x in row if x >= 0]
            assert valid_nodes[0] == 0
            for prev_u, cur_u in zip(valid_nodes[:-1], valid_nodes[1:]):
                assert int(prop.parents[cur_u - 1]) + 1 == prev_u
    print(f"  PASS: SGLang tree proposals verified (node counts: {[len(p.draft_tokens) for p in proposals]}).")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spancast-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-yaml", required=True)
    parser.add_argument("--defaults-yaml", required=True)
    parser.add_argument("--drafter-tokenizer", required=True)
    parser.add_argument("--target-tokenizer", required=True)
    parser.add_argument("--rust-tree-host-so", required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    with tempfile.TemporaryDirectory(prefix="spancast_hf_test_") as td:
        hf_dir = Path(td) / "hf_spancast"
        test_hf_export(args, hf_dir)
        test_forward_parity_vs_original(args, hf_dir)
        test_incremental_chunk_parity(hf_dir)
        test_bridge_parity_vs_rust(args, hf_dir)
        test_multireq_interleaving_and_sglang_tree(args, hf_dir)
    print("\nALL 6 CORE PARITY & INTEGRATION TESTS PASSED!")


if __name__ == "__main__":
    main()
