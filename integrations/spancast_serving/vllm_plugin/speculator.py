"""vLLM V2 `BaseSpeculator` implementation for Spancast.

Supports two explicit modes configured via `speculator_options`:
  - `mode="span"` (default): Zero monkey-patches on vLLM attention/sampler; runs
    CUDA-Graphed constant-depth Parallel Span drafting (~0.78 ms on H100) across
    any target LLM family, attention backend, and continuous batch size (`b >= 1`).
  - `mode="tree"`: Activates standalone two-part tree verification (`tree_backend.py`)
    and runs CUDA-Graphed 127-node Masked Parallel Tree Decoding (~2.25 ms on H100),
    reproducing the paper's full acceptance length and wall-clock speedup.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from spancast_serving.engine import SpancastSessionPool

try:
    from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator as _VllmBaseSpeculator
except ImportError:
    class _VllmBaseSpeculator:  # type: ignore[no-redef]
        num_query_per_req: int = 1
        supports_mm_inputs: bool = False
        draft_logits: Any = None


if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.dp_utils import DPSyncState
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.states import RequestState


def _resolve_model_dir(model_ref: str) -> Path:
    from spancast_serving.modeling import resolve_pretrained_dir

    return resolve_pretrained_dir(model_ref)


class SpancastSpeculator(_VllmBaseSpeculator):
    """Target-agnostic Spancast speculator for vLLM V1/V2 ModelRunner."""

    num_query_per_req: int = 1
    supports_mm_inputs: bool = False
    draft_logits = None

    def __init__(
        self,
        vllm_config: "VllmConfig",
        device: torch.device,
        req_states: "RequestState",
    ):
        spec = vllm_config.speculative_config
        if spec is None:
            raise ValueError("vllm_config.speculative_config must be set for SpancastSpeculator")

        self.vllm_config = vllm_config
        self.device = torch.device(device)
        self.req_states = req_states
        self.speculative_config = spec

        self.num_speculative_steps = int(spec.num_speculative_tokens)
        self.max_num_reqs = int(vllm_config.scheduler_config.max_num_seqs)
        self.max_model_len = int(vllm_config.model_config.max_model_len)

        opts: dict[str, Any] = dict(getattr(spec, "speculator_options", None) or {})
        if not opts and getattr(spec, "method", None) == "custom_class":
            from spancast_serving.vllm_plugin.plugin import decode_legacy_model_spec

            opts = decode_legacy_model_spec(getattr(spec, "model", None))
        self.mode = str(opts.get("mode", "span")).lower()
        if self.mode not in ("span", "tree", "auto"):
            raise ValueError(f"Unsupported Spancast mode {self.mode!r}; expected 'span', 'tree', or 'auto'")
        self.tree_mode = self.mode in ("tree", "auto")
        self.branches = int(opts.get("branches", 16))
        default_horizon = 32 if self.tree_mode else max(self.num_speculative_steps, 16)
        self.drafter_horizon = int(opts.get("drafter_horizon", default_horizon))
        self.calibrate = bool(opts.get("calibrate", False))
        resplit_tokens = int(opts.get("resplit_tokens", 4))
        max_sessions = int(opts.get("max_sessions", min(max(self.max_num_reqs, 1), 16)))
        use_fast_runner = opts.get("use_fast_runner", None)
        use_rust_bridge = bool(opts.get("use_rust_bridge", True))

        model_ref = str(opts.get("model", spec.model))
        model_dir = _resolve_model_dir(model_ref)
        dtype = getattr(vllm_config.model_config, "dtype", torch.bfloat16)
        if not isinstance(dtype, torch.dtype):
            dtype = torch.bfloat16

        cache_tokens = max(self.max_model_len + 256, 2048)
        target_tok = vllm_config.model_config.tokenizer
        self.pool = SpancastSessionPool.from_pretrained(
            model_dir,
            target_tok,
            device=self.device,
            dtype=dtype,
            resplit_tokens=resplit_tokens,
            initial_capacity=min(512, cache_tokens),
            max_cache_tokens=cache_tokens,
            max_sessions=max_sessions,
            use_fast_runner=use_fast_runner,
            use_rust_bridge=use_rust_bridge,
        )

        # Output buffer matching NgramGPUSpeculator contract: (max_num_reqs, K) int64 on device
        self.drafts = torch.zeros(
            (self.max_num_reqs, self.num_speculative_steps),
            dtype=torch.int64,
            device=self.device,
        )
        self._committed_target_lens: dict[Any, int] = {}

        if self.tree_mode:
            from vllm.v1.attention.backends.registry import AttentionBackendEnum
            from spancast_serving.vllm_plugin import tree_backend

            if vllm_config.attention_config.backend != AttentionBackendEnum.FLASH_ATTN:
                raise NotImplementedError(
                    f"Spancast mode='tree' requires FLASH_ATTN backend, got {vllm_config.attention_config.backend}"
                )
            tree_backend.enable_vllm_tree_verification()
            tree_backend.reset_state(self, runner=tree_backend.find_calling_runner())

    def init_cudagraph_manager(self, cudagraph_mode: "CUDAGraphMode") -> None:
        del cudagraph_mode

    def capture(self) -> None:
        """Pre-capture Spancast CUDA graphs during vLLM's model capture stage."""
        self.pool.capture(
            mode=self.mode,
            k_draft=self.drafter_horizon,
            calibrate=self.calibrate,
            branches=self.branches,
        )
        if self.tree_mode:
            from spancast_serving.vllm_plugin import tree_backend

            tree_backend.warmup_tree_kernels(self)

    def _evict_finished(self, live_ids: set[Any]) -> None:
        self.pool.evict_missing(live_ids)
        for dead in [rid for rid in list(self._committed_target_lens.keys()) if rid not in live_ids]:
            del self._committed_target_lens[dead]
        if self.tree_mode:
            from spancast_serving.vllm_plugin import tree_backend

            for dead in [rid for rid in list(tree_backend.ACCEPTED.keys()) if rid not in live_ids]:
                tree_backend.ACCEPTED.pop(dead, None)
            for dead in [rid for rid in list(tree_backend.TREES.keys()) if rid not in live_ids]:
                tree_backend.TREES.pop(dead, None)

    @torch.inference_mode()
    def _propose_tree(
        self,
        input_batch: "InputBatch",
        num_reqs: int,
        k_steps: int,
    ) -> torch.Tensor:
        from spancast_serving.vllm_plugin import tree_backend

        req_ids = list(input_batch.req_ids[:num_reqs])
        self._evict_finished(set(req_ids))
        idx_map_np = np.asarray(input_batch.idx_mapping_np[:num_reqs], dtype=np.int64)
        idx_t = input_batch.idx_mapping[:num_reqs]
        all_toks_gpu = self.req_states.all_token_ids.gpu

        need_sync = [
            i
            for i in range(num_reqs)
            if req_ids[i] not in self._committed_target_lens
            or req_ids[i] not in tree_backend.ACCEPTED
            or not self.pool.has_cached_session(req_ids[i])
        ]
        totals = (
            self.req_states.total_len.gpu[idx_t].detach().cpu().numpy()
            if need_sync
            else None
        )
        # Single batched D2H copy when any request needs token history (eliminates per-req GPU syncs)
        toks_cpu = None
        if need_sync and totals is not None:
            max_t = int(totals[need_sync].max())
            if max_t > 0:
                toks_cpu = all_toks_gpu[idx_t, :max_t].detach().cpu().numpy()

        # Roofline-adaptive path: when dynamic SD or mode="auto" schedules <= 32 tokens (c >= 2),
        # execute ONE Batched Stage-0 Span CUDA Graph for all requests instead of serial 127-node trees!
        if k_steps <= 32 and num_reqs >= 2:
            batch_reqs: list[tuple[Any, np.ndarray, bool]] = []
            for i in range(num_reqs):
                rid = req_ids[i]
                acc = tree_backend.ACCEPTED.pop(rid, None)
                prev_len = self._committed_target_lens.get(rid, 0)
                if prev_len > 0 and acc is not None and self.pool.has_cached_session(rid):
                    slot, ev, out_np, num_np = acc
                    ev.synchronize()
                    m = int(num_np[slot])
                    delta = out_np[slot, :m]
                    batch_reqs.append((rid, delta, True))
                    self._committed_target_lens[rid] = prev_len + m
                else:
                    t = int(totals[i]) if totals is not None else 0
                    if t <= 0 or toks_cpu is None:
                        continue
                    if 0 < prev_len < t and self.pool.has_cached_session(rid):
                        batch_reqs.append((rid, toks_cpu[i, prev_len:t].astype(np.int64, copy=False), True))
                    else:
                        batch_reqs.append((rid, toks_cpu[i, :t].astype(np.int64, copy=False), False))
                    self._committed_target_lens[rid] = t
            if batch_reqs:
                horizon = min(self.drafter_horizon, 32 if k_steps > 16 else 16)
                for rid, pinned, ev_out, last in self.pool.propose_span_batch_as_tree_staged(
                    batch_reqs, drafter_horizon=horizon
                ):
                    tree_backend.PENDING[rid] = (pinned, ev_out, last, True)
            self.drafts[:num_reqs, :k_steps].zero_()
            return self.drafts[:num_reqs]

        for i in range(num_reqs):
            rid = req_ids[i]
            acc = tree_backend.ACCEPTED.pop(rid, None)
            prev_len = self._committed_target_lens.get(rid, 0)
            if prev_len > 0 and acc is not None and self.pool.has_cached_session(rid):
                slot, ev, out_np, num_np = acc
                ev.synchronize()
                m = int(num_np[slot])
                delta = out_np[slot, :m]
                pinned, ev_out, last = self.pool.propose_tree_staged(
                    rid,
                    delta,
                    branches=self.branches,
                    append_only=True,
                    drafter_horizon=self.drafter_horizon,
                    slot=i,
                )
                self._committed_target_lens[rid] = prev_len + m
            else:
                t = int(totals[i]) if totals is not None else 0
                if t <= 0 or toks_cpu is None:
                    continue
                if 0 < prev_len < t and self.pool.has_cached_session(rid):
                    delta = toks_cpu[i, prev_len:t].astype(np.int64, copy=False)
                    pinned, ev_out, last = self.pool.propose_tree_staged(
                        rid,
                        delta,
                        branches=self.branches,
                        append_only=True,
                        drafter_horizon=self.drafter_horizon,
                        slot=i,
                    )
                else:
                    full_seq = toks_cpu[i, :t].astype(np.int64, copy=False)
                    pinned, ev_out, last = self.pool.propose_tree_staged(
                        rid,
                        full_seq,
                        branches=self.branches,
                        append_only=False,
                        drafter_horizon=self.drafter_horizon,
                        slot=i,
                    )
                self._committed_target_lens[rid] = t
            tree_backend.PENDING[rid] = (pinned, ev_out, last, False)

        self.drafts[:num_reqs, :k_steps].zero_()
        return self.drafts[:num_reqs]

    @torch.inference_mode()
    def propose(
        self,
        input_batch: "InputBatch",
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: "DPSyncState | None" = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        del attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states
        del num_rejected, next_prefill_tokens, temperature, seeds, dp_sync_state
        del skip_attn_for_dummy_run, mm_inputs

        num_reqs = int(input_batch.num_reqs)
        k_steps = int(num_speculative_tokens or self.num_speculative_steps)
        if dummy_run or is_profile or num_reqs == 0:
            if num_reqs > 0:
                self.drafts[:num_reqs].zero_()
            return self.drafts[:num_reqs]

        if self.tree_mode:
            return self._propose_tree(input_batch, num_reqs, k_steps)

        req_ids = list(input_batch.req_ids[:num_reqs])
        self._evict_finished(set(req_ids))

        idx_t = input_batch.idx_mapping[:num_reqs]
        total_lens = self.req_states.total_len.gpu[idx_t].detach().cpu().numpy()
        sampled_counts = num_sampled[:num_reqs].detach().cpu().numpy()
        last_toks = last_sampled.view(-1)[idx_t].detach().cpu().numpy()
        all_toks_gpu = self.req_states.all_token_ids.gpu

        host_drafts = np.empty((num_reqs, k_steps), dtype=np.int64)
        active_indices: list[int] = []
        max_seq = 0
        for b in range(num_reqs):
            seq_len = int(total_lens[b])
            if int(sampled_counts[b]) <= 0 or seq_len <= 0:
                host_drafts[b, :] = int(last_toks[b])
            else:
                active_indices.append(b)
                if seq_len > max_seq:
                    max_seq = seq_len

        if active_indices:
            # ONE batched D2H transfer for all active requests (replaces B separate syncs)
            toks_cpu = all_toks_gpu[idx_t, :max_seq].detach().cpu().numpy()
            batch_reqs: list[tuple[Any, np.ndarray, bool]] = []
            for b in active_indices:
                rid = req_ids[b]
                seq_len = int(total_lens[b])
                prev_len = self._committed_target_lens.get(rid, 0)
                if 0 < prev_len < seq_len and self.pool.has_cached_session(rid):
                    batch_reqs.append((rid, toks_cpu[b, prev_len:seq_len].astype(np.int64, copy=False), True))
                else:
                    batch_reqs.append((rid, toks_cpu[b, :seq_len].astype(np.int64, copy=False), False))
                self._committed_target_lens[rid] = seq_len

            drafted_batch = self.pool.propose_span_batch(
                batch_reqs,
                k_steps,
                drafter_horizon=self.drafter_horizon,
                calibrate=self.calibrate,
            )
            for b, drafted in zip(active_indices, drafted_batch):
                m = min(len(drafted), k_steps)
                if m > 0:
                    host_drafts[b, :m] = drafted[:m]
                if m < k_steps:
                    host_drafts[b, m:] = int(last_toks[b])

        self.drafts[:num_reqs, :k_steps].copy_(
            torch.from_numpy(host_drafts), non_blocking=(self.device.type == "cuda")
        )
        return self.drafts[:num_reqs]
