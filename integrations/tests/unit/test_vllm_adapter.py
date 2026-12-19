"""Contract test for the zero-monkey-patch vLLM V1/V2 `SpancastSpeculator` plugin."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from tokenizers import Tokenizer


class _CpuGpuTensor:
    def __init__(self, t: torch.Tensor):
        self.gpu = t


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-yaml", required=True)
    parser.add_argument("--defaults-yaml", required=True)
    parser.add_argument("--drafter-tokenizer", required=True)
    parser.add_argument("--target-tokenizer", required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from spancast_serving.export_hf import export_spancast_to_hf
    from spancast_serving.vllm_plugin.config import SpancastSpeculatorConfig
    from spancast_serving.vllm_plugin.plugin import register
    from spancast_serving.vllm_plugin.speculator import SpancastSpeculator
    from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

    assert issubclass(SpancastSpeculator, BaseSpeculator), "SpancastSpeculator must subclass real vLLM BaseSpeculator"
    reg_ok = register()
    print(f"[1/4] vLLM BaseSpeculator inheritance verified (auto-register on installed vLLM: {reg_ok}).")

    with tempfile.TemporaryDirectory(prefix="spancast_vllm_test_") as td:
        hf_dir = Path(td) / "hf_spancast"
        export_spancast_to_hf(
            args.checkpoint,
            args.model_yaml,
            args.defaults_yaml,
            args.drafter_tokenizer,
            hf_dir,
            verify=False,
        )

        # Validate SpancastSpeculatorConfig.configure
        spec_cfg = SimpleNamespace(
            model=str(hf_dir),
            num_speculative_tokens=None,
            speculator_options={"drafter_horizon": 16, "calibrate": False, "resplit_tokens": 8},
        )
        SpancastSpeculatorConfig.configure(spec_cfg)
        assert spec_cfg.num_speculative_tokens == 16
        spec_cfg.num_speculative_tokens = 12

        vllm_cfg = SimpleNamespace(
            speculative_config=spec_cfg,
            scheduler_config=SimpleNamespace(max_num_seqs=8),
            model_config=SimpleNamespace(
                max_model_len=2048,
                dtype=torch.float32,
                tokenizer=args.target_tokenizer,
            ),
        )

        max_reqs = 8
        max_len = 256
        all_token_ids = torch.zeros((max_reqs, max_len), dtype=torch.int32)
        total_len = torch.zeros((max_reqs,), dtype=torch.int32)
        req_states = SimpleNamespace(
            all_token_ids=_CpuGpuTensor(all_token_ids),
            total_len=_CpuGpuTensor(total_len),
        )

        spec = SpancastSpeculator(vllm_cfg, torch.device("cpu"), req_states)
        spec.init_cudagraph_manager(None)
        spec.capture()
        print("[2/4] SpancastSpeculator instantiated cleanly from exported HF bundle (0 monkey-patches).")

        # Dummy run & profile run contract
        dummy_batch = SimpleNamespace(num_reqs=2, req_ids=["d0", "d1"], idx_mapping_np=np.array([0, 1]), idx_mapping=torch.tensor([0, 1]))
        z_t = torch.zeros((2,), dtype=torch.int32)
        d_out = spec.propose(dummy_batch, {}, {}, torch.empty(0), None, z_t, z_t, torch.zeros((max_reqs,), dtype=torch.int64), torch.empty(0), torch.zeros(max_reqs), torch.zeros(max_reqs), dummy_run=True)
        assert d_out.shape == (2, 12) and d_out.dtype == torch.int64
        p_out = spec.propose(dummy_batch, {}, {}, torch.empty(0), None, z_t, z_t, torch.zeros((max_reqs,), dtype=torch.int64), torch.empty(0), torch.zeros(max_reqs), torch.zeros(max_reqs), is_profile=True)
        assert p_out.shape == (2, 12)
        print("[3/4] dummy_run and is_profile contracts passed.")

        # Multi-request continuous batch test (prefill + incremental decode + mid-chunked-prefill + eviction)
        tt = Tokenizer.from_file(args.target_tokenizer)
        seq_a = tt.encode("def add(x, y):\n    return ", add_special_tokens=False).ids
        seq_b = tt.encode("for i in range(10):\n    print(", add_special_tokens=False).ids
        seq_c = tt.encode("import json\ndata = json.", add_special_tokens=False).ids

        # Step 1: batch of 3 requests (req_a & req_b sampled=1, req_c mid-chunked-prefill sampled=0)
        for slot, seq in ((0, seq_a), (3, seq_b), (5, seq_c)):
            all_token_ids[slot, : len(seq)] = torch.tensor(seq, dtype=torch.int32)
            total_len[slot] = len(seq)
        last_sampled = torch.zeros((max_reqs,), dtype=torch.int64)
        last_sampled[0] = seq_a[-1]
        last_sampled[3] = seq_b[-1]
        last_sampled[5] = seq_c[-1]

        batch1 = SimpleNamespace(
            num_reqs=3,
            req_ids=["req_a", "req_b", "req_c"],
            idx_mapping_np=np.array([0, 3, 5], dtype=np.int64),
            idx_mapping=torch.tensor([0, 3, 5], dtype=torch.long),
        )
        num_sampled1 = torch.tensor([1, 1, 0], dtype=torch.int32)
        out1 = spec.propose(batch1, {}, {}, torch.empty(0), None, num_sampled1, torch.zeros(3, dtype=torch.int32), last_sampled, torch.empty(0), torch.zeros(max_reqs), torch.zeros(max_reqs))
        assert out1.shape == (3, 12) and out1.dtype == torch.int64
        # req_c had num_sampled == 0 -> must emit safe fallback last_sampled[5]
        assert torch.all(out1[2] == seq_c[-1]), "Mid-chunked-prefill request must emit safe fallback tokens"
        decoded_a = tt.decode(out1[0].tolist(), skip_special_tokens=False)
        decoded_b = tt.decode(out1[1].tolist(), skip_special_tokens=False)
        print(f"  Step 1 drafted req_a: {decoded_a!r}")
        print(f"  Step 1 drafted req_b: {decoded_b!r}")
        assert len(decoded_a.strip()) > 0 and len(decoded_b.strip()) > 0

        # Step 2: req_a finishes (evicted!), req_b accepts 2 tokens, req_c finishes prefill (sampled=1)
        extra_b = tt.encode("i)\n", add_special_tokens=False).ids
        all_token_ids[3, len(seq_b) : len(seq_b) + len(extra_b)] = torch.tensor(extra_b, dtype=torch.int32)
        total_len[3] = len(seq_b) + len(extra_b)
        last_sampled[3] = extra_b[-1]

        batch2 = SimpleNamespace(
            num_reqs=2,
            req_ids=["req_b", "req_c"],
            idx_mapping_np=np.array([3, 5], dtype=np.int64),
            idx_mapping=torch.tensor([3, 5], dtype=torch.long),
        )
        out2 = spec.propose(batch2, {}, {}, torch.empty(0), None, torch.tensor([2, 1], dtype=torch.int32), torch.zeros(2, dtype=torch.int32), last_sampled, torch.empty(0), torch.zeros(max_reqs), torch.zeros(max_reqs))
        assert out2.shape == (2, 12)
        assert "req_a" not in spec.pool._sessions and "req_a" not in spec._committed_target_lens
        decoded_c = tt.decode(out2[1].tolist(), skip_special_tokens=False)
        print(f"  Step 2 drafted req_c: {decoded_c!r}")
        assert len(decoded_c.strip()) > 0
        print("[4/4] Multi-request continuous batching, append-only commit, chunked-prefill guard, and eviction PASSED!")

    print("\nALL vLLM ADAPTER CONTRACT TESTS PASSED!")


if __name__ == "__main__":
    main()
