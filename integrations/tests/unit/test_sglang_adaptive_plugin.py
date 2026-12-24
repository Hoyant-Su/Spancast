"""CPU unit & contract tests for SGLang adaptive plugin support (PR #59836 contract).

Verifies:
  1. Zero-import SGLang plugin discovery (`sglang.srt.plugins`) registers `SPANCAST` with
     `supports_adaptive() == True`.
  2. `handle_speculative_decoding` keeps `speculative_adaptive=True`, `topk=1`, startup width `17`,
     and reserves `max_speculative_num_draft_tokens == 128` for `{"1": [127], "2": [16]}`.
  3. `AdaptiveSpeculativeParams` routes `bs=1 -> N=128` and `bs>=2 -> N=17` and prunes
     `cuda_graph_bs_for_step(127) == [1]`, `cuda_graph_bs_for_step(16) == [2, 4, 8, 16]`.
  4. Reproduces the upstream stock `FutureMap` fixed-width shape mismatch on `17 -> 128` switch
     (gap in PR #59836 before PR #58998 lands) AND verifies `SpancastCustomSpecAlgo.create_future_map`
     handles `17 <-> 128` stash/resolve cleanly with exact token preservation and stride tracking.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch


def main() -> None:
    from sglang.srt.arg_groups.overrides import (
        max_speculative_num_draft_tokens,
        resolution_result,
    )
    from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
    from sglang.srt.managers.overlap_utils import FutureMap, RelayPayload
    from sglang.srt.plugins import load_plugins
    from sglang.srt.runtime_context import get_context
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative.adaptive_spec_params import AdaptiveSpeculativeParams
    from sglang.srt.speculative.ngram_info import NgramVerifyInput
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    load_plugins()
    algo = SpeculativeAlgorithm.from_string("SPANCAST")
    assert algo.is_ngram() is True
    assert algo.supports_adaptive() is True
    assert algo.has_draft_kv() is False
    print("[PASS] SGLang auto-discovery registers SPANCAST with supports_adaptive()=True")

    with tempfile.TemporaryDirectory() as td:
        cfg_path = Path(td) / "tiers.json"
        cfg_path.write_text(
            json.dumps({"1": {"candidate_steps": [127]}, "2": {"candidate_steps": [16]}})
        )

        # Case 1: explicit startup on narrow tier (steps=16, draft_tokens=17)
        args = ServerArgs(
            model_path="dummy",
            speculative_algorithm="SPANCAST",
            speculative_adaptive=True,
            speculative_adaptive_config=str(cfg_path),
            speculative_num_steps=16,
            speculative_num_draft_tokens=17,
        )
        handle_speculative_decoding(args)
        assert resolution_result(args, "speculative_adaptive") is True
        assert resolution_result(args, "speculative_eagle_topk") == 1
        assert resolution_result(args, "speculative_num_steps") == 16
        assert resolution_result(args, "speculative_num_draft_tokens") == 17
        assert max_speculative_num_draft_tokens(args) == 128
        print("[PASS] handle_speculative_decoding preserves adaptive=True, topk=1, startup=17, max_width=128")

        # Case 2: batch routing and CUDA-graph pruning
        policy = AdaptiveSpeculativeParams(initial_steps=16, cfg_path=str(cfg_path))
        policy.set_cuda_graph_bs([1, 2, 4, 8, 16])
        assert [policy.get_steps_for_batch(bs) + 1 for bs in (1, 2, 4, 8)] == [128, 17, 17, 17]
        assert policy.cuda_graph_bs_for_step(127) == [1]
        assert policy.cuda_graph_bs_for_step(16) == [2, 4, 8, 16]
        print("[PASS] AdaptiveSpeculativeParams routes bs=1->128, bs>=2->17 and prunes CUDA-graph BS")

        # Case 3: check stock FutureMap vs SpancastCustomSpecAlgo.create_future_map on 17 <-> 128 switch
        pool_stub = SimpleNamespace(size=16, req_to_token=torch.zeros((16, 32), dtype=torch.int32))
        get_context().set_server_args(args)

        # 3a. Verify whether stock upstream FutureMap fails on 17 -> 128 switch
        stock_fm = FutureMap(torch.device("cpu"), algo, pool_stub)
        p17 = RelayPayload.from_ngram(
            NgramVerifyInput(
                draft_token_num=17,
                new_seq_lens=torch.tensor([10], dtype=torch.int32),
                accept_tokens=torch.arange(17, dtype=torch.int32),
                accept_lens=torch.tensor([3], dtype=torch.int32),
            )
        )
        p128 = RelayPayload.from_ngram(
            NgramVerifyInput(
                draft_token_num=128,
                new_seq_lens=torch.tensor([13], dtype=torch.int32),
                accept_tokens=torch.arange(100, 228, dtype=torch.int32),
                accept_lens=torch.tensor([9], dtype=torch.int32),
            )
        )
        stock_fm._stash(torch.tensor([0]), p17)
        stock_failed = False
        try:
            stock_fm._stash(torch.tensor([0]), p128)
        except RuntimeError as exc:
            stock_failed = True
            print(f"[INFO] Stock FutureMap fails on 17->128 switch (upstream PR #59836 gap): {exc}")
        assert stock_failed or stock_fm.accept_tokens_buf.shape[1] == 128

        # 3b. Verify SpancastCustomSpecAlgo.create_future_map handles 17 -> 128 -> 17 seamlessly
        fm = algo.create_future_map(torch.device("cpu"), pool_stub)
        fm._stash(torch.tensor([0]), p17)
        assert fm.accept_tokens_buf.shape == (16, 128)
        fm._stash(torch.tensor([1]), p128)
        # Switch back down to 17 on slot 2
        p17_b = RelayPayload.from_ngram(
            NgramVerifyInput(
                draft_token_num=17,
                new_seq_lens=torch.tensor([22], dtype=torch.int32),
                accept_tokens=torch.arange(500, 517, dtype=torch.int32),
                accept_lens=torch.tensor([4], dtype=torch.int32),
            )
        )
        fm._stash(torch.tensor([2]), p17_b)

        # Resolve a mixed batch containing slots [0 (from N=17), 1 (from N=128), 2 (from N=17)]
        spec_in = NgramVerifyInput(
            draft_token_num=17,
            new_seq_lens=torch.tensor([10, 13, 22], dtype=torch.int32),
            future_indices=torch.tensor([0, 1, 2]),
        )
        batch_stub = SimpleNamespace(spec_info=spec_in)
        fm._resolve_spec_extras(batch_stub)
        assert spec_in.accept_tokens_stride == 128
        rows = spec_in.accept_tokens.view(3, 128)
        assert rows[0, :3].tolist() == [0, 1, 2]
        assert rows[1, :9].tolist() == list(range(100, 109))
        assert rows[2, :4].tolist() == [500, 501, 502, 503]
        assert spec_in.accept_lens.tolist() == [3, 9, 4]
        print("[PASS] _AdaptiveNgramFutureMap preserves exact tokens & stride across 17 <-> 128 switches")

    print("\nALL SGLANG ADAPTIVE PLUGIN UNIT TESTS PASSED.")


if __name__ == "__main__":
    main()
