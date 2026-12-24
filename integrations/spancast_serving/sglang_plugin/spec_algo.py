"""SGLang 1.0+ out-of-tree speculative decoding plugin for Spancast (ZERO target-attention patches).

Auto-discovered via `[project.entry-points."sglang.srt.plugins"]` (`pip install spancast-serving`),
enabling stock unmodified SGLang servers:

    python -m sglang.launch_server \
      --model-path <target-model> \
      --speculative-algorithm SPANCAST \
      --speculative-draft-model-path Hoyant-Su/Spancast \
      --speculative-num-draft-tokens 128

Integrates Spancast's CUDA-Graphed Masked Parallel Tree Decoding (127-node tree at `c=1`) and
Batched Multi-Slot Stage-0 Span CUDA Graphs (`B=2,4,8` at `c>=2` or linear budget `<=33`) directly
into upstream SGLang's official plugin registry (`SpeculativeAlgorithm.register` + `CustomSpecAlgo`)
and native tree-verification pipeline (`NgramVerifyInput`, `reconstruct_indices_from_tree_mask_func`,
`eagle_sample`, `move_accept_tokens_to_target_kvcache`).
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Sequence

import numpy as np
import torch

from spancast_serving.engine import SpancastSessionPool


@dataclass
class SpancastTreeProposal:
    """Tree verification inputs formatted for SGLang's native `verify_tree_greedy` pipeline."""

    draft_tokens: np.ndarray            # (N,) root token followed by M drafted tokens (padded to N)
    parents: np.ndarray                 # (M,) parent indices (-1 = root)
    depths: np.ndarray                  # (N,) depth from root (root = 0)
    tree_mask: np.ndarray               # (N, N) bool ancestor mask (lower-triangular)
    retrieve_index: np.ndarray          # (L, D) leaf-to-root path indices padded with -1
    retrieve_next_token: np.ndarray     # (N,) first child index or -1
    retrieve_next_sibling: np.ndarray   # (N,) next sibling index or -1


def build_sglang_tree_mask(
    root_token: int,
    drafts: np.ndarray,
    parents: np.ndarray,
    *,
    pad_to: int | None = None,
) -> SpancastTreeProposal:
    """Convert DFS `(drafts, parents)` from `SpancastSessionPool.propose_tree` into SGLang tree arrays.

    When `pad_to` is specified (e.g., `draft_token_num = 128` for `1 root + 127 drafts`),
    arrays are padded to exact shape `(pad_to,)` / `(pad_to, pad_to)` with unreachable dummy nodes
    that only attend to root and themselves.
    """
    M = int(len(drafts))
    N_live = 1 + M
    N = max(N_live, int(pad_to)) if pad_to is not None else N_live

    all_toks = np.full(N, int(root_token), dtype=np.int64)
    all_toks[0] = int(root_token)
    if M > 0:
        all_toks[1:N_live] = drafts

    depths = np.zeros(N, dtype=np.int64)
    mask = np.zeros((N, N), dtype=bool)
    mask[0, 0] = True

    children: list[list[int]] = [[] for _ in range(N)]
    for j in range(M):
        node = j + 1
        p_node = int(parents[j]) + 1  # -1 -> 0 (root)
        depths[node] = depths[p_node] + 1
        mask[node] = mask[p_node]
        mask[node, node] = True
        children[p_node].append(node)

    for pad_node in range(N_live, N):
        mask[pad_node, 0] = True
        mask[pad_node, pad_node] = True
        depths[pad_node] = 1

    next_token = np.full(N, -1, dtype=np.int64)
    next_sibling = np.full(N, -1, dtype=np.int64)
    for parent_node, ch in enumerate(children):
        if ch:
            next_token[parent_node] = ch[0]
            for k in range(len(ch) - 1):
                next_sibling[ch[k]] = ch[k + 1]

    leaves = [u for u in range(N_live) if not children[u]]
    max_depth = int(depths[:N_live].max()) + 1
    retrieve_index = np.full((len(leaves), max_depth), -1, dtype=np.int64)
    for li, leaf in enumerate(leaves):
        path = []
        cur = leaf
        while True:
            path.append(cur)
            if cur == 0:
                break
            cur = int(parents[cur - 1]) + 1
        path.reverse()
        retrieve_index[li, : len(path)] = path

    return SpancastTreeProposal(
        draft_tokens=all_toks,
        parents=np.asarray(parents, dtype=np.int64),
        depths=depths,
        tree_mask=mask,
        retrieve_index=retrieve_index,
        retrieve_next_token=next_token,
        retrieve_next_sibling=next_sibling,
    )


def _pack_linear_span_into(
    root_token: int,
    span: Sequence[int],
    draft_token_num: int,
    out_tokens: np.ndarray,
    out_mask: np.ndarray,
) -> None:
    """Fast O(K) linear-chain tree mask packing for batched multi-slot span mode."""
    N = int(draft_token_num)
    M = min(len(span), max(0, N - 1))
    N_live = 1 + M
    out_tokens.fill(int(root_token))
    if M > 0:
        out_tokens[1:N_live] = span[:M]
    out_mask.fill(False)
    # Linear causal chain for nodes [0..M]: node i attends to [0..i]
    tril_idx = np.tril_indices(N_live)
    out_mask[tril_idx] = True
    # Padded unreachable nodes attend only to root and self
    if N_live < N:
        pad_idx = np.arange(N_live, N)
        out_mask[pad_idx, 0] = True
        out_mask[pad_idx, pad_idx] = True


class SpancastSGLangProposer:
    """Adaptive CUDA-Graphed tree (`c=1`) + batched multi-slot span (`c>=2`) proposer for SGLang."""

    def __init__(
        self,
        pool: SpancastSessionPool,
        tree_budget: int = 127,
        branches: int = 16,
        drafter_horizon: int = 32,
        span_horizon: int = 16,
    ):
        self.pool = pool
        self.tree_budget = int(tree_budget)
        self.branches = int(branches)
        self.drafter_horizon = int(drafter_horizon)
        self.span_horizon = int(span_horizon)
        self._committed_lens: dict[Any, int] = {}

    def capture(self) -> None:
        if self.tree_budget > 32:
            self.pool.capture(mode="tree", k_draft=self.drafter_horizon, branches=self.branches)
            self.pool.capture(mode="span", k_draft=self.span_horizon)
        else:
            self.pool.capture(mode="span", k_draft=min(self.drafter_horizon, max(self.tree_budget, 16)))

    def reset(self) -> None:
        self.pool.evict_missing(set())
        self._committed_lens.clear()

    def erase_departed(self, live_req_ids: set[Any]) -> None:
        self.pool.evict_missing(live_req_ids)
        for dead in [rid for rid in list(self._committed_lens.keys()) if rid not in live_req_ids]:
            del self._committed_lens[dead]

    def propose_batch_trees(
        self,
        req_ids: Sequence[Any],
        target_id_seqs: Sequence[Sequence[int]],
        *,
        pad_to: int | None = None,
    ) -> list[SpancastTreeProposal]:
        live = set(req_ids)
        self.erase_departed(live)

        out: list[SpancastTreeProposal] = []
        for rid, seq in zip(req_ids, target_id_seqs):
            seq_len = len(seq)
            prev_len = self._committed_lens.get(rid, 0)
            if 0 < prev_len < seq_len and self.pool.has_cached_session(rid):
                drafts, parents = self.pool.propose_tree(
                    rid,
                    seq[prev_len:],
                    self.tree_budget,
                    branches=self.branches,
                    append_only=True,
                    drafter_horizon=self.drafter_horizon,
                )
            else:
                drafts, parents = self.pool.propose_tree(
                    rid,
                    seq,
                    self.tree_budget,
                    branches=self.branches,
                    append_only=False,
                    drafter_horizon=self.drafter_horizon,
                )
            self._committed_lens[rid] = seq_len
            root_tok = int(seq[-1]) if seq_len > 0 else 0
            out.append(build_sglang_tree_mask(root_tok, drafts, parents, pad_to=pad_to))
        return out

    def propose_batch_packed(
        self,
        req_ids: Sequence[Any],
        target_id_seqs: Sequence[Sequence[int]],
        draft_token_num: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return flat `(req_drafts, tree_mask)` matching SGLang `NGRAMWorker._prepare_draft_tokens`.

        Roofline-adaptive dispatch:
          - `bs == 1` and `draft_token_num > 33`: full 2-level CUDA-Graphed tree (`127` draft nodes).
          - `bs >= 2` or `draft_token_num <= 33`: ONE Batched Multi-Slot Stage-0 Span CUDA Graph.
        """
        bs = len(req_ids)
        N = int(draft_token_num)
        if bs == 1 and N > 33:
            proposals = self.propose_batch_trees(req_ids, target_id_seqs, pad_to=N)
            req_drafts = proposals[0].draft_tokens[:N].astype(np.int64, copy=False)
            tree_mask = proposals[0].tree_mask[:N, :N].astype(bool, copy=False)
            return req_drafts.reshape(-1), tree_mask.reshape(-1)

        # Batched Multi-Slot Stage-0 Span path
        live = set(req_ids)
        self.erase_departed(live)
        batch_inputs: list[tuple[Any, Sequence[int], bool]] = []
        roots: list[int] = []
        for rid, seq in zip(req_ids, target_id_seqs):
            seq_len = len(seq)
            prev_len = self._committed_lens.get(rid, 0)
            if 0 < prev_len < seq_len and self.pool.has_cached_session(rid):
                batch_inputs.append((rid, seq[prev_len:], True))
            else:
                batch_inputs.append((rid, seq, False))
            self._committed_lens[rid] = seq_len
            roots.append(int(seq[-1]) if seq_len > 0 else 0)

        max_span = min(max(1, N - 1), self.span_horizon if bs >= 2 else min(self.drafter_horizon, max(1, N - 1)))
        spans = self.pool.propose_span_batch(
            batch_inputs,
            max_span,
            drafter_horizon=max_span,
            calibrate=False,
        )
        req_drafts = np.empty((bs, N), dtype=np.int64)
        tree_mask = np.empty((bs, N, N), dtype=bool)
        for i in range(bs):
            _pack_linear_span_into(roots[i], spans[i], N, req_drafts[i], tree_mask[i])
        return req_drafts.reshape(-1), tree_mask.reshape(-1)

    def propose_batch_packed_incremental(
        self,
        items: Sequence[tuple[Any, Sequence[int], int, int]],
        draft_token_num: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fast incremental entry point taking `(req_id, delta_or_full_ids, total_len, root_tok)`."""
        bs = len(items)
        N = int(draft_token_num)
        live = {it[0] for it in items}
        self.erase_departed(live)

        if N <= 1:
            roots = np.array([it[3] for it in items], dtype=np.int64)
            masks = np.ones((bs, 1), dtype=bool)
            return roots.reshape(-1), masks.reshape(-1)

        if bs == 1 and N > 33:
            rid, toks, total_len, root_tok = items[0]
            prev_len = self._committed_lens.get(rid, 0)
            append_only = 0 < prev_len < total_len and self.pool.has_cached_session(rid)
            drafts, parents = self.pool.propose_tree(
                rid,
                toks,
                min(self.tree_budget, N - 1),
                branches=self.branches,
                append_only=append_only,
                drafter_horizon=self.drafter_horizon,
            )
            self._committed_lens[rid] = total_len
            prop = build_sglang_tree_mask(root_tok, drafts, parents, pad_to=N)
            return prop.draft_tokens[:N].astype(np.int64, copy=False).reshape(-1), prop.tree_mask[:N, :N].astype(bool, copy=False).reshape(-1)

        batch_inputs: list[tuple[Any, Sequence[int], bool]] = []
        roots: list[int] = []
        for rid, toks, total_len, root_tok in items:
            prev_len = self._committed_lens.get(rid, 0)
            append_only = 0 < prev_len < total_len and self.pool.has_cached_session(rid)
            batch_inputs.append((rid, toks, append_only))
            self._committed_lens[rid] = total_len
            roots.append(root_tok)

        max_span = min(max(1, N - 1), self.span_horizon if bs >= 2 else min(self.drafter_horizon, max(1, N - 1)))
        spans = self.pool.propose_span_batch(
            batch_inputs,
            max_span,
            drafter_horizon=max_span,
            calibrate=False,
        )
        req_drafts = np.empty((bs, N), dtype=np.int64)
        tree_mask = np.empty((bs, N, N), dtype=bool)
        for i in range(bs):
            _pack_linear_span_into(roots[i], spans[i], N, req_drafts[i], tree_mask[i])
        return req_drafts.reshape(-1), tree_mask.reshape(-1)


def _register_hf_spancast_config() -> None:
    """Register `model_type='spancast'` with HuggingFace `AutoConfig` so SGLang's
    `get_config(speculative_draft_model_path)` natively accepts `Hoyant-Su/Spancast`.
    """
    try:
        from transformers import AutoConfig, PretrainedConfig
    except ImportError:
        return

    class SpancastHFConfig(PretrainedConfig):
        model_type = "spancast"

        def __init__(self, **kwargs: Any):
            super().__init__(**kwargs)

    try:
        AutoConfig.register("spancast", SpancastHFConfig, exist_ok=True)
    except TypeError:
        try:
            AutoConfig.register("spancast", SpancastHFConfig)
        except ValueError:
            pass


def _create_sglang_worker_class():
    """Lazily construct `SpancastSGLangWorker(BaseSpecWorker)` for SGLang 1.0+."""
    import contextlib
    import logging
    import time

    from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
    from sglang.kernels.ops.speculative.reconstruct_tree import reconstruct_indices_from_tree_mask_func
    from sglang.srt.environ import envs
    from sglang.srt.layers.logprob_processor import compute_spec_logprobs
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.model_executor.cpu_graph_runner import CPUGraphRunner
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        Phase,
        check_cuda_graph_backend,
        with_phase,
    )
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.model_executor.runner import DecodeCudaGraphRunner
    from sglang.srt.observability.req_time_stats import set_time_batch
    from sglang.srt.platforms import current_platform
    from sglang.srt.runtime_context import (
        get_context,
        get_device,
        get_exec,
        get_schedule,
        get_spec,
        max_speculative_num_draft_tokens,
    )
    from sglang.srt.speculative.adaptive_runtime_state import (
        AdaptiveController,
        SpecRuntimeState,
    )
    from sglang.srt.speculative.adaptive_spec_params import AdaptiveSpeculativeParams
    from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
    from sglang.srt.speculative.eagle_utils import eagle_sample
    from sglang.srt.speculative.eagle_worker_common import (
        STOCK_SPECULATIVE_RUNTIME_HOOKS,
        bind_eagle_runtime_hooks,
        make_post_verify_io,
    )
    from sglang.srt.speculative.ngram_info import NgramVerifyInput
    from sglang.srt.speculative.ngram_worker import _derive_tree_links
    from sglang.srt.speculative.spec_utils import (
        GrammarTree,
        build_grammar_vocab_mask,
        commit_mamba_states_after_verify,
        move_accept_tokens_to_target_kvcache,
        prepare_mamba_track_for_verify,
        record_stream_for_v2_verify,
    )
    from sglang.srt.utils import get_available_gpu_memory, log_info_on_rank0
    from sglang.srt.utils.async_probe import maybe_detect_inf, maybe_detect_nan

    logger = logging.getLogger(__name__)

    class SpancastSGLangWorker(BaseSpecWorker):
        """Native SGLang 1.0+ speculative worker for Spancast (zero target-attention patches).

        Implements SGLang's `AdaptiveSpecWorker` protocol (`build_adaptive_runtime_state`,
        `apply_runtime_state`, `activate_step_by_batch`, `on_verify_complete_cpu`) so a single
        server automatically switches between the 128-token tree tier (`bs=1`) and the 17-token
        batched multi-slot span tier (`bs>=2`) under `--speculative-adaptive`.
        """

        _speculative_runtime_hooks = STOCK_SPECULATIVE_RUNTIME_HOOKS

        def __init__(self, server_args, gpu_id: int, nccl_port: int, target_worker):
            super().__init__()
            self.server_args = server_args
            self.gpu_id = gpu_id
            self._target_worker = target_worker
            self.model_runner = target_worker.model_runner
            self.page_size = get_schedule().page_size
            self.draft_token_num = int(get_spec().speculative_num_draft_tokens)
            self.max_draft_token_num = max(
                self.draft_token_num,
                int(max_speculative_num_draft_tokens() or self.draft_token_num),
            )
            self.speculative_num_draft_tokens = self.draft_token_num
            self.topk = get_spec().speculative_eagle_topk
            self.speculative_num_steps = get_spec().speculative_num_steps
            self.device = get_device().device
            self._has_target_decode_graph = False
            self._prev_decode_rids: set[Any] = set()
            self.grammar_tree_host: tuple[np.ndarray, np.ndarray] | None = None

            self.adaptive_controller: AdaptiveController | None = None
            if get_spec().speculative_adaptive:
                self.adaptive_controller = AdaptiveController(
                    self,
                    AdaptiveSpeculativeParams(
                        initial_steps=self.speculative_num_steps,
                        cfg_path=get_spec().speculative_adaptive_config,
                    ),
                )

            draft_path = getattr(server_args, "speculative_draft_model_path", None) or os.environ.get(
                "SPANCAST_MODEL", "Hoyant-Su/Spancast"
            )
            ctx_len = int(getattr(self.model_runner.model_config, "context_len", 8192))
            dtype = getattr(self.model_runner, "dtype", torch.bfloat16)
            branches = int(os.environ.get("SPANCAST_BRANCHES", "16"))
            horizon = int(os.environ.get("SPANCAST_HORIZON", "32"))
            span_horizon = int(os.environ.get("SPANCAST_SPAN_HORIZON", "16"))
            cache_cap = min(max(ctx_len + 256, 2048), int(os.environ.get("SPANCAST_MAX_CACHE", "4096")))

            self.pool = SpancastSessionPool.from_pretrained(
                draft_path,
                target_worker.tokenizer,
                device=self.device,
                dtype=dtype,
                resplit_tokens=4,
                initial_capacity=min(512, cache_cap),
                max_cache_tokens=cache_cap,
                max_sessions=8,
            )
            self.proposer = SpancastSGLangProposer(
                self.pool,
                tree_budget=max(1, self.max_draft_token_num - 1),
                branches=branches,
                drafter_horizon=horizon,
                span_horizon=span_horizon,
            )

        @property
        def draft_worker(self):
            return None

        def alloc_memory_pool(self, **kwargs):
            self.req_to_token_pool, self.token_to_kv_pool_allocator = self._target_worker.get_memory_pool()
            self.max_batch_size = self.model_runner.max_running_requests
            self._init_preallocated_tensors()
            self.proposer.capture()

        def clear_cache_pool(self):
            self.proposer.reset()
            self._prev_decode_rids = set()

        def init_attention_backends(self):
            super().init_attention_backends()
            self._speculative_runtime_hooks = bind_eagle_runtime_hooks(
                self.target_worker, supports_sharded_verify=False
            )

        def init_cuda_graphs(self):
            super().init_cuda_graphs()
            if self.adaptive_controller is not None:
                target_runner = self._target_worker.model_runner
                self._has_target_decode_graph = (
                    target_runner.decode_cuda_graph_runner is not None
                    and not isinstance(target_runner.decode_cuda_graph_runner, CPUGraphRunner)
                    and getattr(target_runner, "device", None) != "xpu"
                )
                self.adaptive_controller.register(
                    SpecRuntimeState(
                        speculative_num_steps=self.speculative_num_steps,
                        speculative_num_draft_tokens=self.speculative_num_draft_tokens,
                        draft_attn_backend=None,
                        cuda_graph_runner=None,
                        target_attn_backend=target_runner.attn_backend,
                        target_graph_runner=target_runner.decode_cuda_graph_runner,
                        draft_extend_attn_backend=None,
                        cuda_graph_runner_for_draft_extend=None,
                    )
                )
                cg_cfg = get_exec().graph.cuda_graph_config
                cuda_graph_bs = (
                    None
                    if not self._has_target_decode_graph
                    or check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED)
                    else (cg_cfg.decode.bs if cg_cfg is not None else None)
                    or get_exec().graph.cuda_graph_bs_decode
                )
                self.adaptive_controller.init_states(cuda_graph_bs=cuda_graph_bs)

        def on_verify_complete_cpu(self, num_correct_drafts_per_req: list[int], batch_size: int = 0) -> None:
            if self.adaptive_controller is not None:
                self.adaptive_controller.on_verify_complete(
                    num_correct_drafts_per_req, batch_size=batch_size
                )

        def activate_step_by_batch(self, batch_size: int) -> None:
            if self.adaptive_controller is not None:
                self.adaptive_controller.activate_step_by_batch(batch_size)

        def build_adaptive_runtime_state(
            self,
            speculative_num_steps: int,
            speculative_num_draft_tokens: int,
            cuda_graph_bs: list[int] | None = None,
        ) -> SpecRuntimeState:
            """Build a per-tier target attention backend and pruned CUDA-graph runner."""
            tic = time.perf_counter()
            before_mem = get_available_gpu_memory(self.device, self.gpu_id)
            target_model_runner = self._target_worker.model_runner

            with self._override_worker_state(
                speculative_num_steps,
                speculative_num_draft_tokens,
                cuda_graph_bs=cuda_graph_bs,
            ):
                backup_init = target_model_runner.init_new_workspace
                try:
                    target_attn_backend = target_model_runner._get_attention_backend(
                        init_new_workspace=True
                    )
                finally:
                    target_model_runner.init_new_workspace = backup_init

                runner_ids = getattr(target_model_runner, "runner_ids", None)
                if runner_ids is not None:
                    runner_ids.bind_and_verify_backends([target_attn_backend])

                target_graph_runner = None
                if (
                    self._has_target_decode_graph
                    and not get_exec().graph.disable_cuda_graph
                    and not check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED)
                ):
                    runner_cls = (
                        (
                            current_platform.get_graph_runner_cls()
                            if current_platform.capabilities.graph_capture
                            else None
                        )
                        if current_platform.is_out_of_tree()
                        else DecodeCudaGraphRunner
                    )
                    if runner_cls is not None:
                        target_graph_runner = runner_cls(
                            target_model_runner,
                            attn_backend=target_attn_backend,
                            speculative_num_steps=speculative_num_steps,
                            speculative_num_draft_tokens=speculative_num_draft_tokens,
                        )

                state = SpecRuntimeState(
                    speculative_num_steps=speculative_num_steps,
                    speculative_num_draft_tokens=speculative_num_draft_tokens,
                    draft_attn_backend=None,
                    cuda_graph_runner=None,
                    target_attn_backend=target_attn_backend,
                    target_graph_runner=target_graph_runner,
                    draft_extend_attn_backend=None,
                    cuda_graph_runner_for_draft_extend=None,
                )

            after_mem = get_available_gpu_memory(self.device, self.gpu_id)
            log_info_on_rank0(
                logger,
                f"Spancast built adaptive runtime state steps={speculative_num_steps} "
                f"(draft_tokens={speculative_num_draft_tokens}, bs={cuda_graph_bs}): "
                f"elapsed={time.perf_counter() - tic:.2f}s, mem={(before_mem - after_mem):.2f}GB",
            )
            return state

        def apply_runtime_state(self, state: SpecRuntimeState) -> None:
            """Atomically switch active verify width, target attention backend, and CUDA graphs."""
            if (
                self.speculative_num_steps == state.speculative_num_steps
                and self.draft_token_num == state.speculative_num_draft_tokens
            ):
                return

            log_info_on_rank0(
                logger,
                "Spancast switch adaptive runtime state: "
                f"steps {self.speculative_num_steps} -> {state.speculative_num_steps}, "
                f"draft_tokens {self.draft_token_num} -> {state.speculative_num_draft_tokens}",
            )

            self.speculative_num_steps = state.speculative_num_steps
            self.speculative_num_draft_tokens = state.speculative_num_draft_tokens
            self.draft_token_num = state.speculative_num_draft_tokens

            self._target_worker.model_runner.attn_backend = state.target_attn_backend
            self._target_worker.model_runner.decode_cuda_graph_runner = state.target_graph_runner

            get_context().override(
                "adaptive_spec.restore",
                speculative_num_steps=state.speculative_num_steps,
                speculative_num_draft_tokens=state.speculative_num_draft_tokens,
            )

        @contextlib.contextmanager
        def _override_worker_state(
            self,
            speculative_num_steps: int,
            speculative_num_draft_tokens: int,
            cuda_graph_bs: list[int] | None = None,
        ):
            exec_graph = get_exec().graph
            orig_cg_cfg = exec_graph.cuda_graph_config
            backup = (
                self.speculative_num_steps,
                self.speculative_num_draft_tokens,
                self.draft_token_num,
                get_spec().speculative_num_steps,
                get_spec().speculative_num_draft_tokens,
                orig_cg_cfg,
                exec_graph.cuda_graph_bs_decode,
                exec_graph.disable_cuda_graph,
            )

            self.speculative_num_steps = speculative_num_steps
            self.speculative_num_draft_tokens = speculative_num_draft_tokens
            self.draft_token_num = speculative_num_draft_tokens
            get_context().override(
                "adaptive_spec.capture_override",
                speculative_num_steps=speculative_num_steps,
                speculative_num_draft_tokens=speculative_num_draft_tokens,
            )
            if cuda_graph_bs is not None:
                cg_overrides: dict[str, Any] = {
                    "cuda_graph_bs_decode": cuda_graph_bs,
                    **({"disable_cuda_graph": True} if not cuda_graph_bs else {}),
                }
                if orig_cg_cfg is not None:
                    cg_overrides["cuda_graph_config"] = with_phase(
                        orig_cg_cfg,
                        Phase.DECODE,
                        bs=cuda_graph_bs,
                        **({"backend": Backend.DISABLED} if not cuda_graph_bs else {}),
                    )
                get_context().override("adaptive_spec.capture_override", **cg_overrides)

            try:
                yield
            finally:
                (
                    self.speculative_num_steps,
                    self.speculative_num_draft_tokens,
                    self.draft_token_num,
                ) = backup[:3]
                restore_fields: dict[str, Any] = {
                    "speculative_num_steps": backup[3],
                    "speculative_num_draft_tokens": backup[4],
                    "cuda_graph_bs_decode": backup[6],
                    "disable_cuda_graph": backup[7],
                }
                if orig_cg_cfg is not None:
                    restore_fields["cuda_graph_config"] = backup[5]
                get_context().override("adaptive_spec.capture_restore", **restore_fields)

        def _init_preallocated_tensors(self):
            max_total = self.max_batch_size * self.max_draft_token_num
            max_mask = max_total * self.max_draft_token_num
            self.draft_tokens = torch.empty((max_total,), dtype=torch.int64, device=self.device)
            self.retrieve_indexes = torch.empty((max_total,), dtype=torch.int64, device=self.device)
            self.retrieve_next_token = torch.empty((max_total,), dtype=torch.int64, device=self.device)
            self.retrieve_next_sibling = torch.empty((max_total,), dtype=torch.int64, device=self.device)
            self.positions = torch.empty((max_total,), dtype=torch.int64, device=self.device)
            self.tree_mask = torch.empty((max_mask,), dtype=torch.bool, device=self.device)

        def _prepare_draft_tokens(self, batch, draft_token_num: int) -> tuple[np.ndarray, np.ndarray]:
            bs = len(batch.reqs)
            pending = [req.inflight_steps > 1 for req in batch.reqs]

            prev_token_ids: list[int] = []
            prev_accept_lens = [0] * bs
            stride = draft_token_num
            if any(pending):
                pt_ids, pt_lens = batch.spec_info.accept_tokens, batch.spec_info.accept_lens
                if not pt_ids.is_cpu:
                    pt_ids = pt_ids.cpu()
                    pt_lens = pt_lens.cpu()
                prev_token_ids = pt_ids.tolist()
                prev_accept_lens = [n if p else 0 for n, p in zip(pt_lens.tolist(), pending)]
                spec_stride = getattr(batch.spec_info, "accept_tokens_stride", None)
                if spec_stride is not None:
                    stride = int(spec_stride)
                elif bs > 0 and len(prev_token_ids) % bs == 0 and len(prev_token_ids) > 0:
                    stride = len(prev_token_ids) // bs

            seqs: list[tuple[Any, Sequence[int], int, int]] = []
            for i, req in enumerate(batch.reqs):
                rid = req.rid
                in_ids = req.origin_input_ids_unpadded
                out_ids = req.output_ids
                prev_toks = (
                    prev_token_ids[i * stride : i * stride + prev_accept_lens[i]]
                    if prev_accept_lens[i] > 0
                    else []
                )
                n_in = len(in_ids)
                n_out = len(out_ids)
                n_prev = len(prev_toks)
                total_len = n_in + n_out + n_prev
                root_tok = (
                    int(prev_toks[-1])
                    if n_prev > 0
                    else (int(out_ids[-1]) if n_out > 0 else (int(in_ids[-1]) if n_in > 0 else 0))
                )
                prev_committed = self.proposer._committed_lens.get(rid, 0)
                if 0 < prev_committed < total_len and self.proposer.pool.has_cached_session(rid):
                    # O(accepted) delta extraction without copying full prompt history
                    delta: list[int] = []
                    if prev_committed < n_in:
                        delta.extend(in_ids[prev_committed:])
                        delta.extend(out_ids)
                        delta.extend(prev_toks)
                    elif prev_committed < n_in + n_out:
                        delta.extend(out_ids[prev_committed - n_in :])
                        delta.extend(prev_toks)
                    else:
                        delta.extend(prev_toks[prev_committed - n_in - n_out :])
                    seqs.append((rid, delta, total_len, root_tok))
                else:
                    full_seq = list(in_ids) + list(out_ids) + prev_toks
                    seqs.append((rid, full_seq, total_len, root_tok))
            return self.proposer.propose_batch_packed_incremental(seqs, draft_token_num)

        def _prepare_for_speculative_decoding(self, batch, draft_token_num: int):
            if not batch.forward_mode.is_decode():
                return
            bs = len(batch.reqs)
            d = draft_token_num
            n = bs * d
            retrieve_index = self.retrieve_indexes[:n].view(bs, d)
            retrieve_next_token = self.retrieve_next_token[:n].view(bs, d)
            retrieve_next_sibling = self.retrieve_next_sibling[:n].view(bs, d)
            positions = self.positions[:n]
            tree_mask = self.tree_mask[: n * d]
            draft_tokens = self.draft_tokens[:n]

            ones_masks = [
                torch.ones((d, int(batch.seq_lens_cpu[i])), dtype=torch.bool, device=self.device)
                for i in range(bs)
            ]

            req_drafts, mask_np = self._prepare_draft_tokens(batch, d)
            tree_mask.copy_(torch.from_numpy(mask_np), non_blocking=True)
            draft_tokens.copy_(torch.from_numpy(req_drafts), non_blocking=True)
            self.grammar_tree_host = (mask_np, req_drafts) if batch.has_grammar else None

            reconstruct_indices_from_tree_mask_func(
                tree_mask,
                batch.seq_lens,
                positions,
                retrieve_index,
                retrieve_next_token,
                retrieve_next_sibling,
                bs,
                d,
            )

            mask_3d = mask_np.reshape(bs, d, d)
            full_masks = []
            for i in range(bs):
                req_mask = torch.cat(
                    (
                        ones_masks[i],
                        torch.from_numpy(mask_3d[i]).to(device=self.device, non_blocking=True),
                    ),
                    dim=1,
                )
                full_masks.append(req_mask.flatten())
            custom_mask = torch.cat(full_masks, dim=0)

            batch.forward_mode = ForwardMode.TARGET_VERIFY
            batch.input_ids = draft_tokens
            batch.out_cache_loc = assign_extend_cache_locs_func(
                req_pool_indices=batch.req_pool_indices,
                req_to_token=batch.req_to_token_pool.req_to_token,
                start_offset=batch.seq_lens,
                end_offset=batch.seq_lens + d,
                batch_size=bs,
                draft_token_num=d,
                device=self.device,
            )
            prepare_mamba_track_for_verify(batch)
            batch.spec_info = NgramVerifyInput(
                draft_token=draft_tokens,
                custom_mask=custom_mask,
                positions=positions,
                retrieve_index=retrieve_index,
                retrieve_next_token=retrieve_next_token,
                retrieve_next_sibling=retrieve_next_sibling,
                draft_token_num=d,
            )

        def forward_batch_generation(self, batch, on_publish=None, pp_proxy_tensors=None, **kwargs):
            fwd_stream = torch.get_device_module(self.device).current_stream()
            record_stream_for_v2_verify(batch, None, fwd_stream)
            bs = len(batch.reqs)

            if batch.forward_mode.is_decode() and bs > 0:
                self.activate_step_by_batch(bs)
            draft_token_num = self.draft_token_num

            set_time_batch(batch.reqs, "set_spec_draft_start_time", trace_only=True)
            self._prepare_for_speculative_decoding(batch, draft_token_num)
            set_time_batch(batch.reqs, "set_spec_draft_end_time", trace_only=True)

            accept_lens = torch.ones(bs, dtype=torch.int32, device=self.device)
            if batch.forward_mode.is_target_verify():
                batch_result = self.target_worker.forward_batch_generation(
                    batch, pp_proxy_tensors=pp_proxy_tensors, is_verify=True
                )
                logits_output = batch_result.logits_output
                can_run_cuda_graph = batch_result.can_run_cuda_graph
                verify_input = batch.spec_info

                grammar_mask = None
                if batch.has_grammar and self.grammar_tree_host is not None:
                    mask_np, req_drafts = self.grammar_tree_host
                    next_tok_cpu, next_sib_cpu = _derive_tree_links(mask_np, bs, draft_token_num)
                    grammar_mask = build_grammar_vocab_mask(
                        reqs=batch.reqs,
                        tree=GrammarTree.from_host(
                            next_tok_cpu,
                            next_sib_cpu,
                            torch.from_numpy(req_drafts).to(torch.int64).view(bs, -1),
                        ),
                        sampling_info=batch.sampling_info,
                        device=verify_input.retrieve_next_token.device,
                        barrier=None,
                    )

                maybe_detect_nan(logits_output.next_token_logits, "verify: target model logits")
                maybe_detect_inf(logits_output.next_token_logits, "verify: target model logits")

                if envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get():
                    post_verify_output = self._speculative_runtime_hooks.post_verify(
                        make_post_verify_io(
                            verify_input=verify_input,
                            sampling_info=batch.sampling_info,
                            sequence_lengths=batch.seq_lens,
                            request_pool_indices=batch.req_pool_indices,
                            device=batch.device,
                            logits_output=logits_output,
                            grammar_mask=grammar_mask,
                            watermark=self.model_runner.watermark_state,
                            watermark_full_mask=True,
                            return_logprob=batch.return_logprob,
                            is_idle=batch.forward_mode.is_idle(),
                        )
                    )
                    predict = post_verify_output.token_ids
                    accept_lens = post_verify_output.accepted_lengths
                    accept_index = post_verify_output.accepted_indices
                else:
                    predict, accept_lens, accept_index = eagle_sample(
                        verify_input,
                        batch,
                        logits_output,
                        grammar_mask,
                        watermark_state=self.model_runner.watermark_state,
                    )

                new_seq_lens = batch.seq_lens + accept_lens
                commit_mamba_states_after_verify(
                    self.target_worker, batch, accept_lens, accept_index, draft_token_num
                )
                accept_tokens = predict[accept_index]
                if (
                    self.model_runner.watermark_state is not None
                    and batch.sampling_info.has_watermark_candidates
                ):
                    self.model_runner.watermark_state.append_speculative(
                        batch.req_pool_indices, accept_tokens, accept_lens
                    )
                accept_tokens = accept_tokens.flatten()
                next_token_ids = accept_tokens

                if draft_token_num > 1:
                    move_accept_tokens_to_target_kvcache(
                        batch, accept_index, accept_lens - 1, self.token_to_kv_pool_allocator
                    )
                if batch.return_logprob:
                    compute_spec_logprobs(batch, logits_output, predict, accept_index=accept_index)

                if on_publish is not None:
                    on_publish(new_seq_lens)

                cur_rids = {req.rid for req in batch.reqs}
                if self._prev_decode_rids - cur_rids:
                    self.proposer.erase_departed(cur_rids)
                self._prev_decode_rids = cur_rids
                batch.forward_mode = ForwardMode.DECODE
            else:
                batch_result = self.target_worker.forward_batch_generation(
                    batch, pp_proxy_tensors=pp_proxy_tensors
                )
                logits_output = batch_result.logits_output
                predict = batch_result.next_token_ids
                can_run_cuda_graph = batch_result.can_run_cuda_graph
                new_seq_lens = batch.seq_lens.clone()
                accept_tokens = torch.zeros((bs, draft_token_num), dtype=torch.int32, device=self.device)
                accept_tokens[:, 0] = predict
                accept_tokens = accept_tokens.flatten()
                next_token_ids = predict
                if on_publish is not None:
                    on_publish(new_seq_lens)

            next_draft_input = NgramVerifyInput(
                draft_token_num=draft_token_num,
                new_seq_lens=new_seq_lens,
                accept_tokens=accept_tokens,
                accept_lens=accept_lens,
            )
            return GenerationBatchResult(
                logits_output=logits_output,
                next_token_ids=next_token_ids,
                can_run_cuda_graph=can_run_cuda_graph,
                accept_lens=accept_lens,
                new_seq_lens=new_seq_lens,
                next_draft_input=next_draft_input,
                speculative_num_draft_tokens=draft_token_num,
            )

    return SpancastSGLangWorker


_SGLANG_REGISTERED = False


def register_sglang_spancast(worker_factory: Any = None, name: str = "SPANCAST") -> bool:
    """Register Spancast with upstream SGLang's `SpeculativeAlgorithm.register` API.

    Invoked automatically by SGLang 1.0+ via the `sglang.srt.plugins` entry-point group.
    """
    global _SGLANG_REGISTERED
    _register_hf_spancast_config()
    try:
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang.srt.speculative.spec_registry import CustomSpecAlgo
    except ImportError:
        return False

    if _SGLANG_REGISTERED and worker_factory is None and name == "SPANCAST":
        return True

    class SpancastCustomSpecAlgo(CustomSpecAlgo):
        def is_ngram(self) -> bool:
            # Uses SGLang's native token-tree verify path (`NgramVerifyInput`), zero target patches
            return True

        def supports_adaptive(self) -> bool:
            # Worker implements SGLang's AdaptiveSpecWorker protocol for per-BS tree/span switching
            return True

        def has_draft_kv(self) -> bool:
            # Spancast is target-agnostic and maintains its own compact multi-slot cache
            return False

        def carries_draft_hidden_states(self) -> bool:
            return False

        def need_topk(self) -> bool:
            return False

        def get_platform_worker_cls(self) -> Any:
            return None

        def create_future_map(
            self,
            device: torch.device,
            req_to_token_pool: Any,
            needs_cpu_seq_lens: bool = True,
            needs_confidence_relay: bool = False,
        ) -> Any:
            from sglang.srt.managers.overlap_utils import FutureMap
            from sglang.srt.runtime_context import max_speculative_num_draft_tokens

            class _AdaptiveNgramFutureMap(FutureMap):
                """Variable-width ngram FutureMap supporting adaptive tier switches."""

                def _maybe_init_ngram_bufs(self, payload: Any) -> None:
                    if self.accept_tokens_buf is not None:
                        return
                    buf_width = max(
                        int(payload.accept_tokens.shape[1]),
                        int(max_speculative_num_draft_tokens() or 0),
                    )
                    self.accept_tokens_buf = torch.zeros(
                        (self.req_pool_size, buf_width),
                        dtype=payload.accept_tokens.dtype,
                        device=self.device,
                    )
                    self.accept_lens_buf = torch.zeros(
                        (self.req_pool_size,),
                        dtype=payload.accept_lens.dtype,
                        device=self.device,
                    )

                def _resolve_spec_extras(self, batch: Any) -> None:
                    if self.spec_algo.is_ngram():
                        draft_input = batch.spec_info
                        if draft_input is None or draft_input.future_indices is None:
                            return
                        indices = draft_input.future_indices
                        if indices.shape[0] == 0:
                            return
                        gathered = self.accept_tokens_buf[indices]
                        draft_input.accept_tokens = gathered.flatten()
                        draft_input.accept_tokens_stride = int(gathered.shape[1])
                        draft_input.accept_lens = self.accept_lens_buf[indices]
                        return
                    super()._resolve_spec_extras(batch)

                def _stash(self, future_indices: torch.Tensor, payload: Any) -> None:
                    if future_indices.shape[0] == 0:
                        return
                    if self.spec_algo.is_ngram():
                        self._maybe_init_ngram_bufs(payload)
                        width = int(payload.accept_tokens.shape[1])
                        self.accept_tokens_buf[future_indices, :width] = payload.accept_tokens
                        self.accept_lens_buf[future_indices] = payload.accept_lens
                        return
                    super()._stash(future_indices, payload)

            return _AdaptiveNgramFutureMap(
                device,
                self,
                req_to_token_pool,
                needs_cpu_seq_lens,
                needs_confidence_relay,
            )

        def handle_server_args(self, server_args: Any) -> None:
            is_adaptive = bool(getattr(server_args, "speculative_adaptive", False))
            num_draft = getattr(server_args, "speculative_num_draft_tokens", None)
            if num_draft is None:
                num_draft = 128
                server_args.speculative_num_draft_tokens = num_draft
            if getattr(server_args, "max_running_requests", None) is None:
                server_args.max_running_requests = (
                    48 if is_adaptive else (16 if int(num_draft) > 33 else 48)
                )
            server_args.enable_mixed_chunk = False
            if is_adaptive:
                # Preserve topk=1 and tier widths initialized by _init_adaptive_speculative_params
                if getattr(server_args, "speculative_eagle_topk", None) is None:
                    server_args.speculative_eagle_topk = 1
                if getattr(server_args, "speculative_num_steps", None) is None:
                    server_args.speculative_num_steps = max(1, int(num_draft) - 1)
            else:
                topk = min(16, int(num_draft))
                server_args.speculative_eagle_topk = topk
                if getattr(server_args, "speculative_num_steps", None) is None:
                    server_args.speculative_num_steps = max(1, int(num_draft) // max(1, topk))

    factory = worker_factory or (lambda _server_args: _create_sglang_worker_class())
    try:
        SpeculativeAlgorithm.register(name, supports_overlap=True, spec_class=SpancastCustomSpecAlgo)(factory)
    except ValueError:
        # Already registered in this process
        pass
    if worker_factory is None and name == "SPANCAST":
        _SGLANG_REGISTERED = True
    return True
