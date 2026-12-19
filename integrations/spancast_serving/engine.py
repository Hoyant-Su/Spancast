"""Multi-request stateful Spancast drafting engine (`SpancastSessionPool`).

Combines:
1. CUDA-Graph-captured single-stream fast slot (`FastSpancastRunner`) matching paper
   latencies (~0.78 ms parallel span, ~2.25 ms 127-node 2-level tree on H100).
2. Bounded-VRAM LRU multi-request session pool using pre-folded fused Triton/CUDA
   kernels for concurrent continuous batching (`batch_size > 1`), preventing unbounded
   GPU allocations during serving warmup (e.g., vLLM's `warmup_kernels`).
3. Exact PyTorch FP32/CPU reference fallback for cross-device parity verification.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from spancast_serving.bridge import VocabBridge
from spancast_serving.config import SpancastConfig
from spancast_serving.modeling import SpancastModel, resolve_pretrained_dir


@dataclass
class PrefixSession:
    """Per-request incremental prefix encoder + shared memory cache."""

    pref_k: list[torch.Tensor]     # L x (1, H, cap, dk)
    pref_v: list[torch.Tensor]     # L x (1, H, cap, dk)
    pref_s: list[torch.Tensor]     # L x (cap, S_pref)
    mem_k: torch.Tensor            # (1, H_m, cap, d_m)
    mem_v: torch.Tensor            # (1, H_m, cap, d_m)
    mem_s_bnd: torch.Tensor        # (cap, S_solv)
    pkeys: torch.Tensor            # (cap, W)
    ids: torch.Tensor              # (cap,) int64
    length: int = 0
    capacity: int = 0


class SpancastSessionPool:
    """Multi-request Spancast drafting engine supporting Parallel Span and 2-Level Tree modes."""

    def __init__(
        self,
        model: SpancastModel,
        bridge: VocabBridge | None = None,
        *,
        initial_capacity: int = 1024,
        max_cache_tokens: int = 8192,
        commit_chunk_size: int = 64,
        max_sessions: int = 16,
        use_fast_runner: bool | None = None,
        chunk_tokens: Sequence[int] = (16, 256),
        pointer_spans: Sequence[int] | None = None,
    ):
        self.model = model
        self.cfg = model.config
        self.bridge = bridge
        self.device = model.emb.weight.device
        self.dtype = model.emb.weight.dtype
        self.initial_capacity = int(min(initial_capacity, max_cache_tokens))
        self.max_cache_tokens = int(max_cache_tokens)
        self.commit_chunk_size = int(commit_chunk_size)
        self.max_sessions = max(1, int(max_sessions))
        self._sessions: OrderedDict[Any, PrefixSession] = OrderedDict()
        self._slot_of: OrderedDict[Any, int] = OrderedDict()
        self._slot_len: dict[int, int] = {}
        self._free_slots: list[int] = []

        if use_fast_runner is None:
            use_fast_runner = self.device.type == "cuda" and self.dtype == torch.bfloat16
        self.fast_runner = None
        if use_fast_runner and self.device.type == "cuda":
            from spancast_serving.fast_runner import FastSpancastRunner

            num_slots = min(max(self.max_sessions, 1), 8)
            self.fast_runner = FastSpancastRunner(
                model,
                cache_tokens=self.max_cache_tokens,
                chunk_tokens=chunk_tokens,
                pointer_spans=pointer_spans,
                num_slots=num_slots,
            )
            # Stack order ensures slot 0 is popped first for b=1 single-stream zero-copy fast path
            self._free_slots = list(range(num_slots - 1, -1, -1))

    @classmethod
    def from_pretrained(
        cls,
        hf_model_dir: str | Path,
        target_tokenizer: Any,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        resplit_tokens: int = 4,
        initial_capacity: int = 1024,
        max_cache_tokens: int = 8192,
        max_sessions: int = 16,
        use_fast_runner: bool | None = None,
        use_rust_bridge: bool = True,
        chunk_tokens: Sequence[int] = (16, 256),
        pointer_spans: Sequence[int] | None = None,
    ) -> "SpancastSessionPool":
        p = resolve_pretrained_dir(hf_model_dir)
        model = SpancastModel.from_pretrained(p, device=device, dtype=dtype)
        tok_path = p / "tokenizer.json"
        if not tok_path.exists():
            tok_path = p / "drafter_tokenizer.json"
        if not tok_path.exists():
            raise FileNotFoundError(f"Neither tokenizer.json nor drafter_tokenizer.json found in {p}")
        bridge = VocabBridge(
            tok_path,
            target_tokenizer,
            resplit_tokens=resplit_tokens,
            use_rust_bridge=use_rust_bridge,
        )
        return cls(
            model,
            bridge,
            initial_capacity=initial_capacity,
            max_cache_tokens=max_cache_tokens,
            max_sessions=max_sessions,
            use_fast_runner=use_fast_runner,
            chunk_tokens=chunk_tokens,
            pointer_spans=pointer_spans,
        )

    def capture(self, *, mode: str = "span", k_draft: int = 32, calibrate: bool = False, branches: int = 16) -> None:
        """Pre-capture CUDA graphs during engine initialization."""
        if self.fast_runner is None:
            return
        if mode == "auto":
            self.fast_runner.capture_tree(k_draft=k_draft, branches=branches)
            if self.fast_runner.batched_buckets:
                self.fast_runner.capture_batched_span(k_draft=16)
        elif mode == "tree":
            self.fast_runner.capture_tree(k_draft=k_draft, branches=branches)
            if self.fast_runner.batched_buckets:
                self.fast_runner.capture_batched_span(k_draft=16)
        else:
            self.fast_runner.capture_span(k_draft=k_draft, calibrate=calibrate)
            if not calibrate and self.fast_runner.batched_buckets:
                self.fast_runner.capture_batched_span(k_draft=k_draft)

    def _alloc_session(self, capacity: int) -> PrefixSession:
        c = self.cfg
        dev, dt = self.device, self.dtype
        S_pref = c.gsc_prefix_groups * c.gsc_group_dim
        S_solv = c.gsc_decoder_groups * c.gsc_group_dim
        return PrefixSession(
            pref_k=[torch.zeros((1, c.heads, capacity, c.head_dim), device=dev, dtype=dt) for _ in range(c.layers)],
            pref_v=[torch.zeros((1, c.heads, capacity, c.head_dim), device=dev, dtype=dt) for _ in range(c.layers)],
            pref_s=[torch.zeros((capacity, S_pref), device=dev, dtype=dt) for _ in range(c.layers)],
            mem_k=torch.zeros((1, c.decoder_heads, capacity, c.head_dim), device=dev, dtype=dt),
            mem_v=torch.zeros((1, c.decoder_heads, capacity, c.head_dim), device=dev, dtype=dt),
            mem_s_bnd=torch.zeros((capacity, S_solv), device=dev, dtype=dt),
            pkeys=torch.zeros((capacity, c.width), device=dev, dtype=dt),
            ids=torch.zeros((capacity,), device=dev, dtype=torch.long),
            length=0,
            capacity=capacity,
        )

    def _ensure_capacity(self, sess: PrefixSession, needed: int) -> None:
        if needed <= sess.capacity:
            return
        if needed > self.max_cache_tokens:
            raise ValueError(f"Sequence length {needed} exceeds max_cache_tokens={self.max_cache_tokens}")
        new_cap = min(self.max_cache_tokens, max(needed, sess.capacity * 2))
        old_len = sess.length
        fresh = self._alloc_session(new_cap)
        if old_len > 0:
            for li in range(self.cfg.layers):
                fresh.pref_k[li][:, :, :old_len, :].copy_(sess.pref_k[li][:, :, :old_len, :])
                fresh.pref_v[li][:, :, :old_len, :].copy_(sess.pref_v[li][:, :, :old_len, :])
                fresh.pref_s[li][:old_len, :].copy_(sess.pref_s[li][:old_len, :])
            fresh.mem_k[:, :, :old_len, :].copy_(sess.mem_k[:, :, :old_len, :])
            fresh.mem_v[:, :, :old_len, :].copy_(sess.mem_v[:, :, :old_len, :])
            fresh.mem_s_bnd[:old_len, :].copy_(sess.mem_s_bnd[:old_len, :])
            fresh.pkeys[:old_len, :].copy_(sess.pkeys[:old_len, :])
            fresh.ids[:old_len].copy_(sess.ids[:old_len])
        sess.pref_k = fresh.pref_k
        sess.pref_v = fresh.pref_v
        sess.pref_s = fresh.pref_s
        sess.mem_k = fresh.mem_k
        sess.mem_v = fresh.mem_v
        sess.mem_s_bnd = fresh.mem_s_bnd
        sess.pkeys = fresh.pkeys
        sess.ids = fresh.ids
        sess.capacity = new_cap

    def get_session(self, req_id: Any) -> PrefixSession:
        sess = self._sessions.get(req_id)
        if sess is not None:
            self._sessions.move_to_end(req_id)
            return sess
        if len(self._sessions) >= self.max_sessions:
            # Reuse oldest LRU session buffers in-place (strictly bounded GPU memory!)
            old_rid, recycled = self._sessions.popitem(last=False)
            if self.bridge is not None:
                self.bridge.reset(old_rid)
            recycled.length = 0
            self._sessions[req_id] = recycled
            return recycled
        sess = self._alloc_session(self.initial_capacity)
        self._sessions[req_id] = sess
        return sess

    def has_cached_session(self, req_id: Any) -> bool:
        if req_id in self._slot_of and self._slot_len.get(self._slot_of[req_id], 0) > 0:
            return True
        if self.fast_runner is not None and self.fast_runner.active_req_id == req_id and self.fast_runner.active_len > 0:
            return True
        sess = self._sessions.get(req_id)
        return sess is not None and sess.length > 0

    def _release_resident_slot(self, req_id: Any) -> None:
        s = self._slot_of.pop(req_id, None)
        if s is not None:
            self._slot_len.pop(s, None)
            if s not in self._free_slots:
                if s == 0:
                    self._free_slots.append(0)
                else:
                    self._free_slots.insert(0, s)
            if s == 0 and self.fast_runner is not None and self.fast_runner.active_req_id == req_id:
                self.fast_runner.active_req_id = None
                self.fast_runner.active_len = 0
                self.fast_runner.active_dirty_start = 0

    def evict(self, req_id: Any) -> None:
        self._release_resident_slot(req_id)
        self._sessions.pop(req_id, None)
        if self.fast_runner is not None and self.fast_runner.active_req_id == req_id:
            self.fast_runner.active_req_id = None
            self.fast_runner.active_len = 0
            self.fast_runner.active_dirty_start = 0
        if self.bridge is not None:
            self.bridge.evict(req_id)

    def evict_missing(self, live_req_ids: set[Any]) -> None:
        for dead in [rid for rid in list(self._slot_of.keys()) if rid not in live_req_ids]:
            self._release_resident_slot(dead)
            if self.bridge is not None:
                self.bridge.evict(dead)
        for dead in [rid for rid in list(self._sessions.keys()) if rid not in live_req_ids]:
            self._sessions.pop(dead, None)
            if self.bridge is not None:
                self.bridge.evict(dead)
        if self.fast_runner is not None and self.fast_runner.active_req_id is not None:
            if self.fast_runner.active_req_id not in live_req_ids:
                dead = self.fast_runner.active_req_id
                self.fast_runner.active_req_id = None
                self.fast_runner.active_len = 0
                self.fast_runner.active_dirty_start = 0
                if self.bridge is not None:
                    self.bridge.evict(dead)

    def _assign_resident_slot(self, req_id: Any, start_pos: int, pinned_rids: set[Any]) -> int:
        """Assign or reuse a resident GPU slot `0..num_slots-1` for `req_id` (zero D2D copy on hit)."""
        fr = self.fast_runner
        assert fr is not None
        s = self._slot_of.get(req_id)
        if s is not None:
            self._slot_of.move_to_end(req_id)
            if start_pos == 0:
                self._slot_len[s] = 0
                if s == 0:
                    fr.active_len = 0
                    fr.active_dirty_start = 0
            return s

        # Need a resident slot: prefer free slot (0 first), else spill oldest non-pinned slot to overflow LRU.
        if self._free_slots:
            s = self._free_slots.pop()
        else:
            victim_rid = next((r for r in self._slot_of.keys() if r not in pinned_rids), None)
            if victim_rid is None:
                raise RuntimeError("No evictable resident slot available; chunk size exceeded num_slots")
            s = self._slot_of.pop(victim_rid)
            v_len = self._slot_len.pop(s, 0)
            if v_len > 0:
                sess_v = self.get_session(victim_rid)
                self._ensure_capacity(sess_v, v_len)
                fr.save_resident_slot_to_session(s, sess_v, 0, v_len)
            if s == 0 and fr.active_req_id == victim_rid:
                fr.active_req_id = None
                fr.active_len = 0
                fr.active_dirty_start = 0

        if start_pos > 0:
            sess_in = self._sessions.get(req_id)
            if sess_in is None or sess_in.length < start_pos:
                raise RuntimeError(f"Missing cached session for req {req_id!r} at start_pos={start_pos}")
            self._sessions.move_to_end(req_id)
            fr.load_session_to_resident_slot(s, sess_in, start_pos)
        elif req_id in self._sessions:
            self._sessions[req_id].length = 0

        self._slot_of[req_id] = s
        self._slot_len[s] = start_pos
        if s == 0:
            fr.active_req_id = req_id
            fr.active_len = start_pos
            fr.active_dirty_start = start_pos
        return s

    def _flush_active_slot(self) -> None:
        fr = self.fast_runner
        if fr is None or fr.active_req_id is None or fr.active_len <= 0:
            return
        old_id = fr.active_req_id
        sess_old = self.get_session(old_id)
        self._ensure_capacity(sess_old, fr.active_len)
        d0 = 0 if sess_old.length == 0 else min(fr.active_dirty_start, sess_old.length, fr.active_len)
        fr.save_slot_to_session(sess_old, d0, fr.active_len)
        fr.active_dirty_start = fr.active_len

    def _prepare_cudagraph_slot(self, req_id: Any, start_pos: int, total_end: int) -> bool:
        """Ensure `req_id`'s prefix `[0:start_pos]` is resident in CUDA-Graph slot 0.

        - Single-request (`b=1`): zero-copy fast path (identical to dedicated slot 0).
        - Multi-request (`b>1`): promotes from resident multi-slot pool or overflow session
          into slot 0 while preserving all other active resident slots.
        """
        fr = self.fast_runner
        if fr is None or total_end > fr.cache_tokens:
            if fr is not None and fr.active_req_id == req_id and fr.active_len > 0:
                self._flush_active_slot()
            return False

        # Resident multi-slot fast path (when FastSpancastRunner owns num_slots > 1)
        if getattr(fr, "num_slots", 1) > 1 and (self._slot_of or self._free_slots):
            cur_s = self._slot_of.get(req_id)
            if cur_s == 0:
                self._slot_of.move_to_end(req_id)
                if start_pos == 0:
                    self._slot_len[0] = 0
                    fr.active_len = 0
                    fr.active_dirty_start = 0
                fr.active_req_id = req_id
                return start_pos <= self._slot_len.get(0, 0)

            # Evict/relocate whoever currently owns slot 0 (if any)
            owner0 = next((r for r, sl in self._slot_of.items() if sl == 0), None)
            if owner0 is not None and owner0 != req_id:
                len0 = self._slot_len.get(0, 0)
                if self._free_slots:
                    dst = self._free_slots.pop()
                    if len0 > 0:
                        fr.copy_resident_slot(0, dst, len0)
                    self._slot_of[owner0] = dst
                    self._slot_len[dst] = len0
                else:
                    self._slot_of.pop(owner0)
                    self._slot_len.pop(0, None)
                    if len0 > 0:
                        sess_o = self.get_session(owner0)
                        self._ensure_capacity(sess_o, len0)
                        fr.save_resident_slot_to_session(0, sess_o, 0, len0)
                self._slot_len.pop(0, None)
            else:
                if 0 in self._free_slots:
                    self._free_slots.remove(0)

            # Move `req_id` into slot 0
            if cur_s is not None:
                if start_pos > 0:
                    fr.copy_resident_slot(cur_s, 0, start_pos)
                self._slot_len.pop(cur_s, None)
                if cur_s not in self._free_slots:
                    self._free_slots.insert(0, cur_s)
                self._slot_of[req_id] = 0
                self._slot_of.move_to_end(req_id)
            else:
                if start_pos > 0:
                    sess_in = self._sessions.get(req_id)
                    if sess_in is None or sess_in.length < start_pos:
                        self._free_slots.append(0)
                        return False
                    self._sessions.move_to_end(req_id)
                    fr.load_session_to_resident_slot(0, sess_in, start_pos)
                self._slot_of[req_id] = 0
                self._slot_of.move_to_end(req_id)

            self._slot_len[0] = start_pos
            fr.active_req_id = req_id
            fr.active_len = start_pos
            fr.active_dirty_start = start_pos
            return True

        if fr.active_req_id == req_id:
            if start_pos == 0:
                fr.active_len = 0
                fr.active_dirty_start = 0
                if req_id in self._sessions:
                    self._sessions[req_id].length = 0
                return True
            if start_pos <= fr.active_len:
                return True
            return False

        # Single-slot fallback (e.g. num_slots == 1 or mock runner)
        sess_in: PrefixSession | None = None
        if start_pos > 0:
            sess_in = self._sessions.get(req_id)
            if sess_in is None or sess_in.length < start_pos:
                return False
            self._sessions.move_to_end(req_id)
        elif req_id in self._sessions:
            self._sessions[req_id].length = 0
            self._sessions.move_to_end(req_id)

        if fr.active_req_id is not None and fr.active_len > 0 and (sess_in is None or self.max_sessions >= 2):
            self._flush_active_slot()

        if start_pos > 0 and sess_in is not None:
            fr.load_session_to_slot(sess_in, start_pos)

        fr.active_req_id = req_id
        fr.active_len = start_pos
        fr.active_dirty_start = start_pos
        return True

    @torch.inference_mode()
    def commit_drafter_ids(self, req_id: Any, start_pos: int, new_ids: Sequence[int] | np.ndarray | torch.Tensor) -> PrefixSession:
        """Incrementally commit `new_ids` starting at position `start_pos` for `req_id`."""
        sess = self.get_session(req_id)
        if isinstance(new_ids, torch.Tensor):
            ids_t = new_ids.to(device=self.device, dtype=torch.long).reshape(-1)
        else:
            ids_t = torch.as_tensor(np.asarray(new_ids, dtype=np.int64), device=self.device, dtype=torch.long).reshape(-1)

        total_new = int(ids_t.numel())
        if total_new == 0:
            sess.length = start_pos
            return sess

        end_pos = start_pos + total_new
        self._ensure_capacity(sess, end_pos)

        if self.fast_runner is not None:
            self.fast_runner.commit_session_fast(sess, start_pos, ids_t, chunk_size=self.commit_chunk_size)
            return sess

        m = self.model
        step_e = self.commit_chunk_size
        for off in range(0, total_new, step_e):
            chunk_ids = ids_t[off : off + step_e]
            E = int(chunk_ids.numel())
            n = start_pos + off

            x = m.emb(chunk_ids).unsqueeze(0)  # (1, E, W)
            all_hs: list[torch.Tensor] = []
            s_last: torch.Tensor | None = None
            for li, blk in enumerate(m.blocks):
                if n > 0:
                    s0 = sess.pref_s[li][n - 1].view(1, m.G_p, m.dg)
                else:
                    s0 = torch.zeros((1, m.G_p, m.dg), device=self.device, dtype=self.dtype)
                x, s_seq = blk.forward_incremental(x, s0, sess.pref_k[li], sess.pref_v[li], n)
                sess.pref_s[li][n : n + E].copy_(s_seq[0])
                all_hs.append(x)
                if li == m.n_layers - 1:
                    s_last = s_seq

            hs_e = m.norm(x[0])  # (E, W)
            k_mem, v_mem, s_bnd = m.mem_compiler.compile_chunk(all_hs, s_last, n)
            sess.mem_k[:, :, n : n + E, :].copy_(k_mem)
            sess.mem_v[:, :, n : n + E, :].copy_(v_mem)
            sess.mem_s_bnd[n : n + E, :].copy_(s_bnd[0])
            sess.pkeys[n : n + E, :].copy_(m.pk(hs_e))
            sess.ids[n : n + E].copy_(chunk_ids)

        sess.length = end_pos
        return sess

    @torch.inference_mode()
    def _run_solver(
        self,
        sess: PrefixSession,
        cur: torch.Tensor,
        n_waves: int,
        *,
        is_pass0: bool,
        e_obs: torch.Tensor | None = None,
        masked: torch.Tensor | None = None,
    ) -> torch.Tensor:
        m = self.model
        _, P, _, _ = cur.shape
        T = sess.length
        pt = T - 1
        k_mem = sess.mem_k[:, :, :T, :]
        v_mem = sess.mem_v[:, :, :T, :]
        anchor_pos = torch.full((P,), pt, device=self.device, dtype=torch.long)
        s0_bnd = m.normalize_boundary_state(sess.mem_s_bnd[pt], P)
        obs_mask = None if (is_pass0 or masked is None) else (~masked)

        h = cur
        for r in range(n_waves):
            h = m.cell(r).forward_wave(
                h,
                e_obs,
                masked,
                s0_bnd,
                k_mem,
                v_mem,
                m.mem_compiler,
                obs_mask,
                anchor_pos,
                wave_idx=r,
                is_pass0=is_pass0,
            )
        return m.norm(h) if is_pass0 else m.head_norm(h)

    @torch.inference_mode()
    def draft_span_drafter_ids(
        self,
        req_id: Any,
        k_draft: int,
        *,
        calibrate: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Draft a parallel K-token span in Spancast's own vocabulary from the committed session."""
        sess = self._sessions[req_id]
        if sess.length <= 0:
            raise ValueError(f"Session {req_id!r} has empty committed prefix")
        if self.fast_runner is not None:
            y = self.fast_runner.draft_span_session_fast(sess, k_draft, calibrate=calibrate)
            return y, None

        m = self.model
        K = min(int(k_draft), self.cfg.draft_capacity)
        T = sess.length

        dummy_toks = torch.zeros((1, 1, K), device=self.device, dtype=torch.long)
        all_masked = torch.ones((1, 1, K), device=self.device, dtype=torch.bool)
        cur0 = m.slot_inputs(dummy_toks, all_masked)
        deep = self._run_solver(sess, cur0, m.r_p0, is_pass0=True)[0, 0]
        q0 = m.mixed_distribution(deep, sess.pkeys[:T], sess.ids[:T])
        y = q0.argmax(dim=-1)

        if not calibrate:
            return y, q0

        y_11k = y.view(1, 1, K)
        msk_cal = torch.zeros_like(y_11k, dtype=torch.bool)
        x_cal, e_cal = m.row_inputs(y_11k, msk_cal, deep.view(1, 1, K, -1))
        st_cal = self._run_solver(sess, x_cal, m.r_cal, is_pass0=False, e_obs=e_cal, masked=msk_cal)[0, 0]
        q_cal = torch.cat([q0[:1], m.mixed_distribution(st_cal[:-1], sess.pkeys[:T], sess.ids[:T])], dim=0)
        return y, q_cal

    @torch.inference_mode()
    def draft_two_level_tree_drafter_ids(
        self,
        req_id: Any,
        k_draft: int,
        branches: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full Stage 0 + Stage 1 + Stage 2 Masked Parallel Tree Decoding in drafter vocabulary."""
        sess = self._sessions[req_id]
        if self.fast_runner is not None:
            return self.fast_runner.draft_tree_session_fast(sess, k_draft, branches)

        m = self.model
        K = min(int(k_draft), self.cfg.draft_capacity)
        B = int(branches)
        T = sess.length
        ar = torch.arange(K, device=self.device)

        dummy_toks = torch.zeros((1, 1, K), device=self.device, dtype=torch.long)
        all_masked = torch.ones((1, 1, K), device=self.device, dtype=torch.bool)
        cur0 = m.slot_inputs(dummy_toks, all_masked)
        deep = self._run_solver(sess, cur0, m.r_p0, is_pass0=True)[0, 0]
        q0 = m.mixed_distribution(deep, sess.pkeys[:T], sess.ids[:T])
        y = q0.argmax(dim=-1)

        y_11k = y.view(1, 1, K)
        msk_cal = torch.zeros_like(y_11k, dtype=torch.bool)
        x_cal, e_cal = m.row_inputs(y_11k, msk_cal, deep.view(1, 1, K, -1))
        st_cal = self._run_solver(sess, x_cal, m.r_cal, is_pass0=False, e_obs=e_cal, masked=msk_cal)[0, 0]
        q = torch.cat([q0[:1], m.mixed_distribution(st_cal[:-1], sess.pkeys[:T], sess.ids[:T])], dim=0)
        v = q.gather(1, y[:, None])[:, 0].cumprod(0)[None]

        def alt(d: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
            return torch.where(torch.arange(d.shape[-1], device=d.device) == p[..., None], 0.0, d).to(torch.bfloat16)

        def eval_rows(rows: torch.Tensor, later: torch.Tensor) -> torch.Tensor:
            x_br, e_br = m.row_inputs(rows.unsqueeze(0), later.unsqueeze(0), deep.view(1, 1, K, -1))
            return self._run_solver(sess, x_br, m.r_r1, is_pass0=False, e_obs=e_br, masked=later.unsqueeze(0))[0]

        before1 = torch.cat([torch.ones_like(v[:, :1]), v[:, :-1]], dim=1)
        slot1 = (before1 * alt(q[None], y[None]).amax(-1).float()).flatten().topk(B).indices
        top1 = alt(q[slot1], y[slot1]).topk(B, dim=-1)
        v_cand1 = (before1.flatten()[slot1][:, None] * top1.values.float()).flatten()
        pick1 = v_cand1.topk(B).indices
        at1 = slot1[pick1 // B] % K
        rows1 = y[None].expand(B, -1).clone()
        rows1.scatter_(1, at1[:, None], top1.indices.flatten()[pick1][:, None])
        later1 = ar[None] > at1[:, None]
        st1_flat = eval_rows(rows1, later1).flatten(0, 1)
        qf1_flat = m.mixed_distribution(st1_flat, sess.pkeys[:T], sess.ids[:T])
        top2_1 = qf1_flat.topk(2, dim=-1)
        p1 = top2_1.values[:, 0].view(B, K)
        i1 = top2_1.indices[:, 0].view(B, K)
        p2 = top2_1.values[:, 1].view(B, K)
        r1 = torch.where(later1, i1, rows1)
        of1 = torch.where(later1, p1, torch.ones_like(p1))
        v1 = torch.where(ar[None] < at1[:, None], v.expand(B, -1), v_cand1[pick1][:, None] * of1.cumprod(1))

        before2 = torch.cat([torch.ones_like(v1[:, :1]), v1[:, :-1]], dim=1) * later1
        slot2 = (before2 * p2.to(torch.bfloat16).float()).flatten().topk(B).indices
        q_slot2 = qf1_flat[slot2]
        top2 = alt(q_slot2, r1.flatten()[slot2]).topk(B, dim=-1)
        v_cand2 = (before2.flatten()[slot2][:, None] * top2.values.float()).flatten()
        pick2 = v_cand2.topk(B).indices
        r_idx2 = slot2[pick2 // B] // K
        at2 = slot2[pick2 // B] % K
        rows2 = r1[r_idx2].clone()
        rows2.scatter_(1, at2[:, None], top2.indices.flatten()[pick2][:, None])
        later2 = ar[None] > at2[:, None]
        st2_flat = eval_rows(rows2, later2).flatten(0, 1)
        qf2_flat = m.mixed_distribution(st2_flat, sess.pkeys[:T], sess.ids[:T])
        p2_1, i2_1 = qf2_flat.max(dim=-1)
        p2_1, i2_1 = p2_1.view(B, K), i2_1.view(B, K)
        r2 = torch.where(later2, i2_1, rows2)
        of2 = torch.where(later2, p2_1, torch.ones_like(p2_1))
        v2 = torch.where(ar[None] < at2[:, None], v1[r_idx2], v_cand2[pick2][:, None] * of2.cumprod(1))

        z = torch.zeros(1, device=self.device, dtype=torch.long)
        return torch.cat([y[None], r1, r2]), torch.cat([v, v1, v2]), torch.cat([z, at1, at2])

    @torch.inference_mode()
    def propose_span(
        self,
        req_id: Any,
        target_ids: Sequence[int] | np.ndarray,
        num_speculative_tokens: int,
        *,
        append_only: bool = False,
        drafter_horizon: int | None = None,
        calibrate: bool = False,
    ) -> list[int]:
        """Commit target tokens and return up to `num_speculative_tokens` drafted target token IDs."""
        if self.bridge is None:
            raise RuntimeError("VocabBridge is required for target-vocabulary proposals")
        if append_only:
            h, c, new_ids = self.bridge.commit_append(req_id, target_ids)
        else:
            h, c, new_ids = self.bridge.commit(req_id, target_ids)
        k_draft = min(self.cfg.draft_capacity, drafter_horizon or max(num_speculative_tokens, 16))
        if len(new_ids) > 0 and self._prepare_cudagraph_slot(req_id, c, h):
            y = self.fast_runner.replay_span(c, new_ids, k_draft=k_draft, calibrate=calibrate)
            if 0 in self._slot_len or req_id in self._slot_of:
                self._slot_len[0] = h
            return self.bridge.decode_drafter_span_to_target(req_id, y.tolist(), num_speculative_tokens)
        if self.fast_runner is not None and self.fast_runner.active_req_id == req_id:
            self._flush_active_slot()
        self.commit_drafter_ids(req_id, c, new_ids)
        y, _ = self.draft_span_drafter_ids(req_id, k_draft, calibrate=calibrate)
        return self.bridge.decode_drafter_span_to_target(req_id, y.tolist(), num_speculative_tokens)

    @torch.inference_mode()
    def propose_span_batch(
        self,
        reqs: Sequence[tuple[Any, Sequence[int] | np.ndarray, bool]],  # (req_id, target_ids, append_only)
        num_speculative_tokens: int,
        *,
        drafter_horizon: int | None = None,
        calibrate: bool = False,
    ) -> list[list[int]]:
        """Batch-commit and draft parallel spans with 1 Batched CUDA Graph + 1 sync + 1 Rust encode_batch."""
        if self.bridge is None:
            raise RuntimeError("VocabBridge is required for target-vocabulary proposals")
        n_reqs = len(reqs)
        if n_reqs == 0:
            return []
        if n_reqs == 1:
            rid, tids, app = reqs[0]
            return [
                self.propose_span(
                    rid,
                    tids,
                    num_speculative_tokens,
                    append_only=app,
                    drafter_horizon=drafter_horizon,
                    calibrate=calibrate,
                )
            ]

        k_draft = min(self.cfg.draft_capacity, drafter_horizon or max(num_speculative_tokens, 16))
        fr = self.fast_runner
        commits: list[tuple[Any, int, int, np.ndarray]] = []
        for rid, tids, app in reqs:
            h, c, new_ids = self.bridge.commit_append(rid, tids) if app else self.bridge.commit(rid, tids)
            commits.append((rid, h, c, new_ids))

        can_batched = (
            fr is not None
            and not calibrate
            and bool(getattr(fr, "batched_buckets", ()))
            and all(h <= fr.cache_tokens and len(new_ids) > 0 for _, h, _, new_ids in commits)
        )
        if not can_batched:
            out_fb: list[list[int]] = []
            for rid, h, c, new_ids in commits:
                if len(new_ids) > 0 and self._prepare_cudagraph_slot(rid, c, h):
                    y = fr.replay_span(c, new_ids, k_draft=k_draft, calibrate=calibrate)
                    self._slot_len[0] = h
                else:
                    if fr is not None and fr.active_req_id == rid:
                        self._flush_active_slot()
                    self.commit_drafter_ids(rid, c, new_ids)
                    y, _ = self.draft_span_drafter_ids(rid, k_draft, calibrate=calibrate)
                out_fb.append(self.bridge.decode_drafter_span_to_target(rid, y.tolist(), num_speculative_tokens))
            return out_fb

        max_b = max(fr.batched_buckets)
        staged_chunks: list[tuple[list[Any], torch.Tensor]] = []
        last_ev: torch.cuda.Event | None = None
        for ch_idx, off in enumerate(range(0, n_reqs, max_b)):
            chunk = commits[off : off + max_b]
            pinned_rids = {rid for rid, _, _, _ in chunk}
            gpu_items: list[tuple[int, int, np.ndarray]] = []
            chunk_rids: list[Any] = []
            for rid, h, c, new_ids in chunk:
                slot = self._assign_resident_slot(rid, c, pinned_rids)
                gpu_items.append((slot, c, new_ids))
                chunk_rids.append(rid)
            y_batch = fr.replay_span_batched(gpu_items, k_draft=k_draft)
            for (slot, c, _), (rid, h, _, _) in zip(gpu_items, chunk):
                self._slot_len[slot] = h
                if slot == 0:
                    fr.active_req_id = rid
                    fr.active_len = h
                    fr.active_dirty_start = min(fr.active_dirty_start, c)
            pinned, ev = fr.staged(y_batch, slot=100 + ch_idx)
            staged_chunks.append((chunk_rids, pinned[0]))
            last_ev = ev

        if last_ev is not None:
            last_ev.synchronize()

        all_rids: list[Any] = []
        all_rows: list[list[int]] = []
        for chunk_rids, host_y in staged_chunks:
            arr = host_y.numpy()
            for i, rid in enumerate(chunk_rids):
                all_rids.append(rid)
                all_rows.append(arr[i].tolist())
        return self.bridge.decode_drafter_spans_batch_to_target(all_rids, all_rows, num_speculative_tokens)

    @torch.inference_mode()
    def propose_span_batch_as_tree_staged(
        self,
        reqs: Sequence[tuple[Any, Sequence[int] | np.ndarray, bool]],  # (req_id, target_ids, append_only)
        *,
        drafter_horizon: int = 16,
    ) -> list[tuple[Any, list[torch.Tensor], torch.cuda.Event | None, int]]:
        """Run Batched Stage-0 Span CUDA Graph and package per-request 1-path tree staging tuples."""
        if self.bridge is None:
            raise RuntimeError("VocabBridge is required for target-vocabulary proposals")
        fr = self.fast_runner
        k_draft = min(self.cfg.draft_capacity, int(drafter_horizon))
        commits: list[tuple[Any, int, int, np.ndarray, int]] = []
        for rid, tids, app in reqs:
            h, c, new_ids = self.bridge.commit_append(rid, tids) if app else self.bridge.commit(rid, tids)
            commits.append((rid, h, c, new_ids, self.bridge.last_drafter_token(rid)))

        ones_1k = torch.ones((1, k_draft), dtype=torch.float32)
        zero_1 = torch.zeros((1,), dtype=torch.long)

        if (
            fr is not None
            and len(commits) >= 2
            and bool(getattr(fr, "batched_buckets", ()))
            and all(h <= fr.cache_tokens and len(new_ids) > 0 for _, h, _, new_ids, _ in commits)
        ):
            max_b = max(fr.batched_buckets)
            results: list[tuple[Any, list[torch.Tensor], torch.cuda.Event | None, int]] = []
            for ch_idx, off in enumerate(range(0, len(commits), max_b)):
                chunk = commits[off : off + max_b]
                pinned_rids = {rid for rid, _, _, _, _ in chunk}
                gpu_items: list[tuple[int, int, np.ndarray]] = []
                for rid, h, c, new_ids, _ in chunk:
                    slot = self._assign_resident_slot(rid, c, pinned_rids)
                    gpu_items.append((slot, c, new_ids))
                y_batch = fr.replay_span_batched(gpu_items, k_draft=k_draft)
                for (slot, c, _), (rid, h, _, _, _) in zip(gpu_items, chunk):
                    self._slot_len[slot] = h
                    if slot == 0:
                        fr.active_req_id = rid
                        fr.active_len = h
                        fr.active_dirty_start = min(fr.active_dirty_start, c)
                pinned, ev = fr.staged(y_batch, slot=200 + ch_idx)
                host_y = pinned[0]
                for i, (rid, _, _, _, last_tok) in enumerate(chunk):
                    results.append((rid, [host_y[i : i + 1], ones_1k, zero_1], ev, last_tok))
            return results

        # Single-request or fallback path
        out: list[tuple[Any, list[torch.Tensor], torch.cuda.Event | None, int]] = []
        for idx, (rid, h, c, new_ids, last_tok) in enumerate(commits):
            if fr is not None and len(new_ids) > 0 and self._prepare_cudagraph_slot(rid, c, h):
                y = fr.replay_span(c, new_ids, k_draft=k_draft, calibrate=False)
                self._slot_len[0] = h
                pinned, ev = fr.staged(y.unsqueeze(0), slot=200 + idx)
                out.append((rid, [pinned[0], ones_1k, zero_1], ev, last_tok))
            else:
                if fr is not None and fr.active_req_id == rid:
                    self._flush_active_slot()
                self.commit_drafter_ids(rid, c, new_ids)
                y, _ = self.draft_span_drafter_ids(rid, k_draft, calibrate=False)
                out.append((rid, [y.unsqueeze(0).cpu(), ones_1k, zero_1], None, last_tok))
        return out

    @torch.inference_mode()
    def propose_tree_staged(
        self,
        req_id: Any,
        target_ids: Sequence[int] | np.ndarray,
        branches: int = 16,
        *,
        append_only: bool = False,
        drafter_horizon: int | None = None,
        slot: int = 0,
    ) -> tuple[list[torch.Tensor], torch.cuda.Event | None, int]:
        """Commit target tokens and launch 2-level tree drafting into pinned host buffers (async on CUDA)."""
        if self.bridge is None:
            raise RuntimeError("VocabBridge is required for target-vocabulary tree proposals")
        if append_only:
            h, c, new_ids = self.bridge.commit_append(req_id, target_ids)
        else:
            h, c, new_ids = self.bridge.commit(req_id, target_ids)
        k_draft = min(self.cfg.draft_capacity, drafter_horizon or self.cfg.draft_capacity)
        last = self.bridge.last_drafter_token(req_id)
        if len(new_ids) > 0 and self._prepare_cudagraph_slot(req_id, c, h):
            outs = self.fast_runner.replay_tree(c, new_ids, k_draft=k_draft, branches=branches)
            if 0 in self._slot_len or req_id in self._slot_of:
                self._slot_len[0] = h
            pinned, ev = self.fast_runner.staged(outs, slot=slot)
            return pinned, ev, last
        if self.fast_runner is not None and self.fast_runner.active_req_id == req_id:
            self._flush_active_slot()
        self.commit_drafter_ids(req_id, c, new_ids)
        outs = self.draft_two_level_tree_drafter_ids(req_id, k_draft, branches)
        if self.fast_runner is not None:
            pinned, ev = self.fast_runner.staged(outs, slot=slot)
            return pinned, ev, last
        return [o.cpu() for o in outs], None, last

    @torch.inference_mode()
    def propose_tree(
        self,
        req_id: Any,
        target_ids: Sequence[int] | np.ndarray,
        tree_budget: int,
        branches: int = 16,
        *,
        append_only: bool = False,
        drafter_horizon: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Commit target tokens and return a DFS prefix tree `(drafts, parents)` in target vocabulary."""
        if self.bridge is None:
            raise RuntimeError("VocabBridge is required for target-vocabulary tree proposals")
        pinned, ev, _ = self.propose_tree_staged(
            req_id,
            target_ids,
            branches=branches,
            append_only=append_only,
            drafter_horizon=drafter_horizon,
            slot=0,
        )
        if ev is not None:
            ev.synchronize()
        return self.bridge.build_target_tree(
            req_id,
            pinned[0].numpy(),
            pinned[1].float().numpy(),
            pinned[2].numpy(),
            tree_budget,
        )
