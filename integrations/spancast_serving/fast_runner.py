"""CUDA-Graph-capturable, fused-Triton/CUDA fast inference runner for Spancast.

Operates directly on a standard Hugging Face `SpancastModel` (zero `infra/` dependency):
- Pre-folds RMSNorm weights into linear projections and wave scales once at init.
- Executes fused Triton kernels (`triton_gsc`, `triton_phase_prep`, `triton_null_key_draft`,
  `triton_sparse_topk`) and auto-compiled per-arch CUDA warp-resident kernels (`sm_80+`).
- Captures `torch.compile(fullgraph=True, dynamic=False)` + `torch.cuda.CUDAGraph` graphs
  across `(chunk_size, pointer_span)` buckets for both:
    * `replay_span`: constant-depth Stage-0 (or Stage-1) parallel span drafting (~0.78 ms H100)
    * `replay_tree`: full Stage-0 + Stage-1 + Stage-2 2-level tree drafting (~2.25 ms H100)
- Also provides pre-folded fused-kernel execution over external `PrefixSession` buffers
  for multi-request (`batch_size > 1`) continuous batching.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from spancast_serving.kernels.cuda_gsc_ops import (
    cuda_mem_kv_write_batched_d64,
    cuda_mem_kv_write_d64,
    cuda_solver_qkv_prep_batched_d64,
    cuda_solver_qkv_prep_d64,
    gsc_cuda_batched_prefix_write,
    gsc_cuda_batched_solver,
    gsc_cuda_prefix_write,
    gsc_cuda_solver,
    has_cuda_gsc_dg32,
)
from spancast_serving.kernels.triton_gsc import (
    fused_cross_mix_infer,
    gsc_draft_fused_infer,
    gsc_vec1d_batched_infer,
    gsc_vec1d_infer,
)
from spancast_serving.kernels.triton_null_key_draft import (
    null_key_draft_batched_slots,
    null_key_draft_with_obs,
)
from spancast_serving.kernels.triton_phase_prep import (
    spancast_prefix_prep_write,
    spancast_prefix_prep_write_batched,
    spancast_solver_qkv_prep,
    spancast_solver_qkv_prep_batched,
)
from spancast_serving.kernels.triton_sparse_topk import (
    row_top1,
    row_top2,
    sparse_mixed_top1,
    sparse_mixed_top1_batched,
    sparse_mixed_top2,
)
from spancast_serving.modeling import SpancastModel


@torch.library.custom_op("spancast_serving::null_key_draft_obs_pkhd", mutates_args=())
def _null_key_draft_obs_pkhd_op(
    q_d: torch.Tensor,
    k_d: torch.Tensor,
    v_d: torch.Tensor,
    k_p: torch.Tensor,
    v_p: torch.Tensor,
    tau: torch.Tensor,
    points: torch.Tensor,
    gamma: torch.Tensor,
    obs_mask: torch.Tensor,
    has_obs: bool,
) -> torch.Tensor:
    return null_key_draft_with_obs(
        q_d,
        k_d,
        v_d,
        k_p,
        v_p,
        tau,
        points,
        gamma,
        obs_mask=obs_mask if has_obs else None,
        out_pkhd=True,
    )


@_null_key_draft_obs_pkhd_op.register_fake
def _(q_d, k_d, v_d, k_p, v_p, tau, points, gamma, obs_mask, has_obs: bool):
    B, P, H, K_len, DK = q_d.shape
    return q_d.new_empty((B, P, K_len, H * DK))


@torch.library.custom_op("spancast_serving::gsc_draft_infer", mutates_args=())
def _gsc_draft_infer_op(
    eb: torch.Tensor,
    s_fake: torch.Tensor,
    pts_fake: torch.Tensor,
    m12: torch.Tensor,
    ma: torch.Tensor,
    ms: torch.Tensor,
    beta: torch.Tensor,
    g_dim: int,
    dg: int,
    eps: float,
) -> torch.Tensor:
    return gsc_draft_fused_infer(
        eb, s_fake, pts_fake, m12, ma, ms, beta, g_dim, dg, eps=eps, dual_readout=False
    )


@_gsc_draft_infer_op.register_fake
def _(eb, s_fake, pts_fake, m12, ma, ms, beta, g_dim: int, dg: int, eps: float):
    B, P, K_len, _ = eb.shape
    return eb.new_empty(B, P, K_len, g_dim * dg)


def _pad_cross_mix_params(
    c_mix: torch.Tensor | None,
    alpha_mix: torch.Tensor | None,
    G: int,
    dg: int,
    dtype: torch.dtype,
):
    if c_mix is None:
        return None, None
    g_pad = 32 if G <= 32 else (64 if G <= 64 else 128)
    c_pad = torch.zeros((g_pad, g_pad), device=c_mix.device, dtype=dtype)
    c_pad[:G, :G].copy_(c_mix.to(dtype))
    a_pad = torch.zeros((g_pad, dg), device=alpha_mix.device, dtype=dtype)
    a_pad[:G].copy_(alpha_mix.to(dtype))
    return c_pad.contiguous(), a_pad.contiguous()


def _rms_unit(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), None, eps)


def _fold_norm(lin_w: torch.Tensor, norm_w: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return (lin_w.float() * norm_w.float()[None, :]).to(dtype).contiguous()


def default_pointer_spans(cache_tokens: int) -> tuple[int, ...]:
    base = [s for s in (1024, 4096, 8192, 16384) if int(s * 1.25) < cache_tokens]
    base.append(int(cache_tokens))
    return tuple(base)


class FastSpancastRunner:
    """High-performance fused-Triton + CUDA-Graph Spancast runner backed by HF `SpancastModel`."""

    def __init__(
        self,
        model: SpancastModel,
        *,
        cache_tokens: int = 8192,
        chunk_tokens: Sequence[int] = (16, 256),
        pointer_spans: Sequence[int] | None = None,
        use_cuda_gsc: bool | None = None,
        num_slots: int = 8,
    ):
        self.model = model
        self.cfg = model.config
        self.device = model.emb.weight.device
        self.dtype = model.emb.weight.dtype
        self.cache_tokens = int(cache_tokens)
        self.num_slots = max(1, int(num_slots))
        self.batched_buckets = tuple(b for b in (2, 4, 8) if b <= self.num_slots)
        self.chunk_tokens = tuple(sorted({int(e) for e in chunk_tokens}))
        if pointer_spans is None:
            self.pointer_spans = default_pointer_spans(self.cache_tokens)
        else:
            spans = sorted({min(int(s), self.cache_tokens) for s in pointer_spans if int(s) > 0})
            if not spans or spans[-1] < self.cache_tokens:
                spans.append(self.cache_tokens)
            self.pointer_spans = tuple(spans)
        self.span = self.pointer_spans[0]

        dev = self.device
        dt = self.dtype
        if use_cuda_gsc is None:
            self._use_cuda_gsc = (
                dt == torch.bfloat16
                and dev.type == "cuda"
                and torch.cuda.get_device_capability(dev)[0] >= 8
                and has_cuda_gsc_dg32(dev)
            )
        else:
            self._use_cuda_gsc = bool(use_cuda_gsc and dt == torch.bfloat16 and dev.type == "cuda" and has_cuda_gsc_dg32(dev))

        # Resident multi-slot workspace buffers (allocated upfront before vLLM KV profiling).
        # Slot 0 views (`self.pref_k`, `self.mem_k`, ...) share zero-copy storage with slot 0
        # so single-request (`B=1`) CUDA Graphs retain identical pointers, strides, and latency.
        mc = model.mem_compiler
        ns = self.num_slots
        ct = self.cache_tokens
        self.slot_pref_k = [
            torch.zeros((ns, self.cfg.heads, ct, self.cfg.head_dim), device=dev, dtype=dt)
            for _ in range(model.n_layers)
        ]
        self.slot_pref_v = [
            torch.zeros((ns, self.cfg.heads, ct, self.cfg.head_dim), device=dev, dtype=dt)
            for _ in range(model.n_layers)
        ]
        self.slot_pref_s = [
            torch.zeros((ns, ct + 1, blk.chan.S), device=dev, dtype=dt)
            for blk in model.blocks
        ]
        self.slot_mem_k = torch.zeros((ns, mc.H_m, ct, mc.d_m), device=dev, dtype=dt)
        self.slot_mem_v = torch.zeros((ns, mc.H_m, ct, mc.d_m), device=dev, dtype=dt)
        self.slot_mem_s_bnd_flat = torch.zeros((ns * ct + 1, mc.S_solv), device=dev, dtype=dt)
        self.slot_keys_flat = torch.zeros((ns * ct + 1, self.cfg.width), device=dev, dtype=dt)
        self.slot_ids_flat = torch.zeros((ns * ct + 1,), device=dev, dtype=torch.long)

        self.slot_mem_s_bnd = self.slot_mem_s_bnd_flat[: ns * ct].view(ns, ct, mc.S_solv)
        self.slot_keys = self.slot_keys_flat[: ns * ct].view(ns, ct, self.cfg.width)
        self.slot_ids = self.slot_ids_flat[: ns * ct].view(ns, ct)
        self._sink_idx = torch.tensor(ns * ct, device=dev, dtype=torch.long)

        # Zero-copy views for Slot 0 single-stream graphs
        self.pref_k = [t[0:1] for t in self.slot_pref_k]
        self.pref_v = [t[0:1] for t in self.slot_pref_v]
        self.pref_s = [t[0] for t in self.slot_pref_s]
        self.mem_k = self.slot_mem_k[0:1]
        self.mem_v = self.slot_mem_v[0:1]
        self.mem_s_bnd = self.slot_mem_s_bnd[0]
        self.keys = self.slot_keys[0]
        self.ids = self.slot_ids[0]

        # Pre-fold weights once
        self._phase_scale = float(model.blocks[0].phase_scale)
        self._pref_qkv_pt_w: list[torch.Tensor] = []
        self._pref_attn: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._pref_chan: list[tuple[Any, ...]] = []
        for blk in model.blocks:
            ch = blk.chan
            self._pref_qkv_pt_w.append(_fold_norm(blk.w_qkv_pt.weight, blk.w_n2, dt))
            self._pref_attn.append(
                (
                    blk.log_freq.float().clamp(blk.log_freq_min, blk.log_freq_max).exp().contiguous(),
                    blk.log_gamma.float().clamp(blk.log_gamma_min, blk.log_gamma_max).exp().contiguous(),
                    blk.tau_bias.to(dt).contiguous(),
                    blk.w_o.weight.to(dt).contiguous(),
                )
            )
            c_pad, a_pad = _pad_cross_mix_params(ch.c_mix, ch.alpha_mix, ch.G, ch.dg, dt)
            self._pref_chan.append(
                (
                    _fold_norm(ch.w_eb.weight, ch.w_n, dt),
                    ch.m1.transpose(-1, -2).to(dt).contiguous(),
                    ch.m2.transpose(-1, -2).to(dt).contiguous(),
                    ch.ma.transpose(-1, -2).to(dt).contiguous(),
                    ch.ms.transpose(-1, -2).to(dt).contiguous(),
                    ch.beta.to(dt).contiguous(),
                    ch.c_mix.to(dt).contiguous() if ch.c_mix is not None else None,
                    ch.alpha_mix.to(dt).contiguous() if ch.alpha_mix is not None else None,
                    c_pad,
                    a_pad,
                    ch.w_out.weight.to(dt).contiguous(),
                )
            )

        self._mem_obs_w = _fold_norm(mc.obs_to_kvp.weight, mc.w_nobs, dt)
        self._mem_lex_w = _fold_norm(mc.lex_to_kvp.weight, mc.w_nlex, dt)
        self._mem_ctx_w = _fold_norm(mc.ctx_to_kvp.weight, mc.w_nctx, dt)
        self._mem_lex_ctx_w = torch.cat([self._mem_lex_w, self._mem_ctx_w], dim=1).contiguous()
        self._mem_bnd_w = _fold_norm(mc.bnd_to_solv.weight, mc.w_nbnd, dt)
        self._mem_freq = mc.log_freq.float().clamp(mc.log_freq_min, mc.log_freq_max).exp().contiguous()
        self._mem_knorm = mc.k_norm_w.to(dt).unsqueeze(-2).contiguous()
        self._mem_knorm_flat = mc.k_norm_w.to(dt).contiguous()
        self._mem_wl = F.softmax(mc.mix_lex.float(), dim=0).to(dt).contiguous()
        self._mem_wc = F.softmax(mc.mix_ctx.float(), dim=0).to(dt).contiguous()

        self._head_in_w = _fold_norm(model.head_in[1].weight, model.head_in[0].weight, dt)
        self._df_gate_s_w = _fold_norm(model.deep_fusion.gate_s.weight, model.deep_fusion.norm_s.weight, dt)
        self._pq_gate_w = torch.cat([model.pq.weight, model.gate.weight], dim=0).to(dt).contiguous()

        all_solvers = [model.solver] + (list(model.extra_solvers) if model.extra_solvers is not None else [])
        self._sol_chan: list[tuple[Any, ...]] = []
        self._sol_qpt_w: list[torch.Tensor] = []
        self._sol_qpt_obs_w: list[torch.Tensor] = []
        self._sol_gammas: list[torch.Tensor] = []
        self._sol_taus: list[torch.Tensor] = []
        self._sol_wave_emb: list[torch.Tensor] = []
        self._sol_wo_wave_t: list[list[torch.Tensor]] = []
        for sol in all_solvers:
            ch = sol.chan
            m12 = torch.stack([ch.m1, ch.m2], dim=-1).reshape(ch.G, ch.dg, 2 * ch.dg).to(dt).contiguous()
            m1t = ch.m1.transpose(-1, -2).to(dt).contiguous()
            m2t = ch.m2.transpose(-1, -2).to(dt).contiguous()
            mat = ch.ma.transpose(-1, -2).to(dt).contiguous()
            mst = ch.ms.transpose(-1, -2).to(dt).contiguous()
            eb_w_f = _fold_norm(ch.w_eb.weight, ch.w_n, dt)
            w_obs_w = ch.w_obs_in.weight.to(dt).contiguous()
            obs_pad = F.pad(w_obs_w, (0, 0, 0, ch.G)).contiguous()
            eb_obs_cat_w = torch.cat([eb_w_f, obs_pad], dim=1).contiguous()
            c_pad, a_pad = _pad_cross_mix_params(ch.c_mix, ch.alpha_mix, ch.G, ch.dg, dt)
            wout_rt = [
                (ch.w_out.weight.float() * sol.wave_scale_c[r].float()[:, None]).to(dt).contiguous()
                for r in range(sol.wave_scale_c.shape[0])
            ]
            self._sol_chan.append(
                (
                    eb_w_f,
                    eb_obs_cat_w,
                    w_obs_w,
                    obs_pad,
                    m12,
                    ch.ma.to(dt).contiguous(),
                    ch.ms.to(dt).contiguous(),
                    m1t,
                    m2t,
                    mat,
                    mst,
                    ch.beta.to(dt).contiguous(),
                    ch.c_mix.to(dt).contiguous() if ch.c_mix is not None else None,
                    ch.alpha_mix.to(dt).contiguous() if ch.alpha_mix is not None else None,
                    c_pad,
                    a_pad,
                    wout_rt,
                )
            )
            qpt_w = _fold_norm(sol.w_q_pt.weight, sol.w_n2, dt)
            self._sol_qpt_w.append(qpt_w)
            self._sol_qpt_obs_w.append(torch.cat([qpt_w, self._mem_obs_w], dim=0).contiguous())
            self._sol_gammas.append(sol.log_gamma.float().clamp(sol.log_gamma_min, sol.log_gamma_max).exp().contiguous())
            self._sol_taus.append(sol.tau_bias.to(dt).contiguous())
            self._sol_wave_emb.append(sol.wave_emb.to(dt).contiguous())
            self._sol_wo_wave_t.append(
                [
                    (sol.w_o.weight.float() * sol.wave_scale_m[r].float()[:, None]).to(dt).contiguous()
                    for r in range(sol.wave_scale_m.shape[0])
                ]
            )

        # Static scalar/index helpers
        self._max_e = max(self.chunk_tokens)
        self._ar_max = torch.arange(max(512, self._max_e + 4, model.horizon_emb.shape[0] + 4), device=dev, dtype=torch.long)
        self._zero_s_idx = torch.tensor([self.cache_tokens], device=dev, dtype=torch.long)
        self._zeros_pts = torch.zeros((64,), device=dev, dtype=torch.long)
        self._dummy_eb_obs = torch.empty((1,), device=dev, dtype=dt)
        self._dummy_obs_u8 = torch.ones((1, 1, 1), device=dev, dtype=torch.uint8)
        self._ones_obs_u8_64 = torch.ones((1, 1, 64), device=dev, dtype=torch.uint8)
        self._ones_obs_u8_batched = torch.ones((max(self.num_slots, 8), 1, 64), device=dev, dtype=torch.uint8)

        # Async host-to-device ring buffer for Slot-0 CUDA Graph inputs
        self._dev_args = torch.zeros(self._max_e + 2, dtype=torch.long, device=dev)
        self._host_ring = torch.zeros((32, self._max_e + 2), dtype=torch.long, pin_memory=(dev.type == "cuda"))
        self._host_ring_np = self._host_ring.numpy()
        self._ring_i = 0
        self._n_arg = self._dev_args[0]
        self._m_arg = self._dev_args[1]
        self._ids_bufs = {e: self._dev_args[2 : 2 + e] for e in self.chunk_tokens}

        # Async host-to-device ring buffer for Batched Multi-Slot CUDA Graph inputs
        self._b_max = max(self.batched_buckets) if self.batched_buckets else 1
        self._b_e = min(self.chunk_tokens)  # decode chunk size (16)
        b_span_len = self._b_max * (3 + self._b_e)
        b_ext_len = 3 + self._max_e
        self._b_dev_buf = torch.zeros(max(b_span_len, b_ext_len), dtype=torch.long, device=dev)
        self._b_host_ring = torch.zeros((32, max(b_span_len, b_ext_len)), dtype=torch.long, pin_memory=(dev.type == "cuda"))
        self._b_host_ring_np = self._b_host_ring.numpy()
        self._b_ring_i = 0

        # Captured graphs & pinned D2H staging buffers
        self._pool: Any = None
        self._graphs: dict[tuple[Any, ...], tuple[torch.cuda.CUDAGraph, Any]] = {}
        self._compiled_fns: dict[tuple[Any, ...], Any] = {}
        self._pinned: dict[tuple[Any, ...], list[torch.Tensor]] = {}
        self._staged_ev: dict[tuple[Any, ...], torch.cuda.Event] = {}
        self.active_req_id: Any = None
        self.active_len: int = 0
        self.active_dirty_start: int = 0

    def _rot_apply(
        self, x_bhkd: torch.Tensor, pos_f: torch.Tensor, phi_bhk: torch.Tensor, freq_hd2: torch.Tensor
    ) -> torch.Tensor:
        eff = pos_f + self._phase_scale * torch.tanh(phi_bhk.float())
        ang = eff.unsqueeze(-1) * freq_hd2
        c = torch.cos(ang).to(x_bhkd.dtype)
        s = torch.sin(ang).to(x_bhkd.dtype)
        x0, x1 = x_bhkd[..., 0::2], x_bhkd[..., 1::2]
        return torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1).flatten(-2).contiguous()

    def _apply_cross_mix(
        self,
        z_flat: torch.Tensor,
        c_mix: torch.Tensor | None,
        alpha_mix: torch.Tensor | None,
        c_pad: torch.Tensor | None,
        a_pad: torch.Tensor | None,
        G: int,
        dg: int,
        eps: float,
    ) -> torch.Tensor:
        if c_mix is None:
            return z_flat
        if c_pad is not None and dg in (32, 64) and G <= 128 and z_flat.is_cuda and z_flat.dtype == torch.bfloat16:
            orig_shape = z_flat.shape
            out = fused_cross_mix_infer(z_flat.reshape(-1, G * dg), c_pad, a_pad, G, dg, eps)
            return out.view(orig_shape)
        z = z_flat.view(*z_flat.shape[:-1], G, dg)
        zp = torch.einsum("...gd,hg->...hd", z, c_mix)
        prod = z * zp
        inv = torch.rsqrt(prod.float().pow(2).mean(dim=-1, keepdim=True) + eps).to(prod.dtype)
        return (z + (prod * inv) * alpha_mix).reshape(*z_flat.shape)

    def _dist_from_bufs(
        self, h: torch.Tensor, upto: torch.Tensor, keys: torch.Tensor, ids: torch.Tensor, span: int
    ) -> torch.Tensor:
        W = h.shape[-1]
        pq_g = F.linear(h, self._pq_gate_w)
        pq_h, g_raw = pq_g[:, :W], pq_g[:, W:]
        s = (pq_h @ keys[:span].T).float() * (W**-0.5)
        vis = torch.arange(span, device=h.device) < upto
        any_vis = vis.any()
        g = torch.where(any_vis, torch.sigmoid(g_raw.float()), 0.0)
        p_ptr = torch.where(vis[None], s, -1e30).softmax(dim=-1) * g
        p_voc = self.model.readout(h).float().softmax(dim=-1) * (1.0 - g)
        return p_voc.scatter_add_(1, ids[:span][None].expand(h.shape[0], -1), p_ptr)

    def _prepare_sparse_ctx(self, upto: torch.Tensor, ids: torch.Tensor, span: int):
        ids_s = ids[:span]
        vis = torch.arange(span, device=ids_s.device) < upto
        sentinel = self.model.emb.weight.shape[0]
        ids_masked = torch.where(vis, ids_s, sentinel)
        ids_sorted, order = torch.sort(ids_masked)
        is_vis_sorted = ids_sorted < sentinel
        is_new = torch.cat([is_vis_sorted[:1], is_vis_sorted[1:] & (ids_sorted[1:] != ids_sorted[:-1])])
        u_count = is_new.sum(dtype=torch.int32)
        seg = (is_new.cumsum(0) - 1).clamp(min=0)
        seg_safe = torch.where(is_vis_sorted, seg, span)
        uniq_ids = torch.zeros(span + 1, dtype=torch.int64, device=ids_s.device)
        uniq_ids.scatter_(0, seg_safe, ids_sorted)
        uniq_ids = uniq_ids[:span]
        inv_seg = torch.zeros(span, dtype=torch.int64, device=ids_s.device)
        inv_seg.scatter_(0, order, seg)
        return vis, inv_seg, uniq_ids, u_count

    def _dist_sparse_topk(
        self,
        h: torch.Tensor,
        ctx: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        keys: torch.Tensor,
        span: int,
        *,
        top2: bool,
        active: torch.Tensor | None = None,
    ):
        vis, inv_seg, uniq_ids, u_count = ctx
        Q, W = h.shape
        logits = self.model.readout(h)
        pq_g = F.linear(h, self._pq_gate_w)
        pq_h, g_raw = pq_g[:, :W], pq_g[:, W:]
        s = (pq_h @ keys[:span].T) * (W**-0.5)
        any_vis = vis.any()
        g = torch.where(any_vis, torch.sigmoid(g_raw.float()), 0.0)
        p = torch.where(vis[None], s.float(), -1e30).softmax(dim=-1) * g
        p_uniq = torch.zeros((Q, span), device=h.device, dtype=torch.float32)
        p_uniq.scatter_add_(1, inv_seg[None].expand(Q, -1), p)
        if top2:
            return sparse_mixed_top2(logits, p_uniq, uniq_ids, g.squeeze(-1), u_count, active)
        return sparse_mixed_top1(logits, p_uniq, uniq_ids, g.squeeze(-1), u_count, active)

    def _commit_prefix_chunk_on(
        self,
        n: torch.Tensor,
        ids: torch.Tensor,
        m: torch.Tensor | None,
        pref_k: list[torch.Tensor],
        pref_v: list[torch.Tensor],
        pref_s: list[torch.Tensor],
        mem_k: torch.Tensor,
        mem_v: torch.Tensor,
        mem_s_bnd: torch.Tensor,
        keys_buf: torch.Tensor,
        ids_buf: torch.Tensor,
        cache_cap: int,
        span: int,
        zero_s_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w = self.model
        E = ids.shape[0]
        pos_e = n + self._ar_max[:E]
        pos_cl = pos_e.clamp(0, cache_cap - 1)
        span_t = min(int(span), cache_cap)
        n_m1_i32 = (n - 1).to(torch.int32).view(1)
        use_m = m is not None
        m_dev = m.view(1) if use_m else (zero_s_idx if zero_s_idx is not None else self._zero_s_idx)

        x = w.emb(ids)
        all_hs: list[torch.Tensor] = []
        s_last: torch.Tensor | None = None
        n_layers = len(w.blocks)
        for li, blk in enumerate(w.blocks):
            ch = blk.chan
            x_n = _rms_unit(x, ch.eps)
            if zero_s_idx is not None:
                prev_idx = (n - 1).clamp(min=0, max=cache_cap - 1).view(1)
                s0_idx = torch.where(n > 0, prev_idx, zero_s_idx)
                s0 = pref_s[li].index_select(0, s0_idx)
            else:
                if int(n.item()) > 0:
                    s0 = pref_s[li][int(n.item()) - 1 : int(n.item())]
                else:
                    s0 = torch.zeros((1, ch.S), device=self.device, dtype=self.dtype)

            eb_w, m1t, m2t, mat, mst, beta, c_mix, alpha_mix, c_pad, a_pad, wout_t = self._pref_chan[li]
            eb = F.linear(x_n, eb_w)
            is_last = li == n_layers - 1
            if self._use_cuda_gsc and ch.dg == 32:
                z_out, s_cur = gsc_cuda_prefix_write(
                    eb, s0, m1t, m2t, mat, mst, beta, pref_s[li], pos_cl, m_dev, ch.G, is_last, use_m, ch.eps
                )
            else:
                z_out, s_cur = gsc_vec1d_infer(eb, s0, m1t, m2t, mat, mst, beta, ch.G, ch.dg, True, ch.eps)
                pref_s[li].index_copy_(0, pos_cl, s_cur)
            z_m = self._apply_cross_mix(z_out, c_mix, alpha_mix, c_pad, a_pad, ch.G, ch.dg, ch.eps)
            u = x + F.linear(z_m, wout_t)
            if is_last:
                s_last = s_cur

            freq, gamma, tau_b, wo_t = self._pref_attn[li]
            u_n = _rms_unit(u, blk.eps)
            proj = F.linear(u_n, self._pref_qkv_pt_w[li])
            q_rot, k_rot, v, tau = spancast_prefix_prep_write(
                proj,
                blk.q_norm_w,
                blk.k_norm_w,
                freq,
                tau_b,
                pos_e,
                pos_cl,
                pref_k[li],
                pref_v[li],
                self._phase_scale,
                blk.eps,
                blk.H,
                blk.dk,
            )
            kc_view = pref_k[li][:, :, :span_t, :]
            vc_view = pref_v[li][:, :, :span_t, :]
            if E <= 64:
                o_flat = _null_key_draft_obs_pkhd_op(
                    q_rot.unsqueeze(1),
                    k_rot.unsqueeze(1),
                    v.unsqueeze(1),
                    kc_view,
                    vc_view,
                    tau.unsqueeze(1),
                    n_m1_i32,
                    gamma,
                    self._ones_obs_u8_64[:, :, :E],
                    True,
                ).view(E, blk.W)
            else:
                outs = []
                for s_off in range(0, E, 64):
                    e_off = min(s_off + 64, E)
                    ln = e_off - s_off
                    outs.append(
                        _null_key_draft_obs_pkhd_op(
                            q_rot[:, :, s_off:e_off, :].unsqueeze(1),
                            k_rot[:, :, s_off:e_off, :].unsqueeze(1),
                            v[:, :, s_off:e_off, :].unsqueeze(1),
                            kc_view,
                            vc_view,
                            tau[:, :, s_off:e_off].unsqueeze(1),
                            (n + s_off - 1).to(torch.int32).view(1),
                            gamma,
                            self._ones_obs_u8_64[:, :, :ln],
                            True,
                        ).view(ln, blk.W)
                    )
                o_flat = torch.cat(outs, dim=0)
            x = u + F.linear(o_flat, wo_t)
            all_hs.append(x)

        hs_e = w.norm(x)
        mc = w.mem_compiler
        h_a = self._mem_wl[0] * all_hs[0]
        h_b = self._mem_wc[0] * all_hs[0]
        for li in range(1, len(all_hs)):
            h_a = h_a + self._mem_wl[li] * all_hs[li]
            h_b = h_b + self._mem_wc[li] * all_hs[li]
        raw = F.linear(torch.cat([_rms_unit(h_a, mc.eps), _rms_unit(h_b, mc.eps)], dim=-1), self._mem_lex_ctx_w)
        if self._use_cuda_gsc and mc.d_m == 64:
            cuda_mem_kv_write_d64(
                raw,
                self._mem_knorm_flat,
                self._mem_freq,
                pos_e,
                pos_cl,
                m_dev,
                mem_k,
                mem_v,
                mc.H_m,
                self._phase_scale,
                mc.eps,
                use_m,
            )
        else:
            k_raw, v_raw, phi = raw.split([mc.D_m, mc.D_m, mc.H_m], dim=-1)
            km = k_raw.view(1, E, mc.H_m, mc.d_m).transpose(1, 2)
            vm = v_raw.view(1, E, mc.H_m, mc.d_m).transpose(1, 2).contiguous()
            inv_k = torch.rsqrt(km.float().pow(2).mean(dim=-1, keepdim=True) + mc.eps).to(km.dtype)
            km = km * inv_k * self._mem_knorm
            km_rot = self._rot_apply(
                km, pos_e.float()[None, None, :], phi.transpose(0, 1).unsqueeze(0), self._mem_freq[None, :, None, :]
            )
            mem_k.index_copy_(2, pos_cl, km_rot)
            mem_v.index_copy_(2, pos_cl, vm)

        s_bnd = F.linear(_rms_unit(s_last, mc.eps), self._mem_bnd_w)
        mem_s_bnd.index_copy_(0, pos_cl, s_bnd)
        ids_buf.index_copy_(0, pos_cl, ids)
        keys_buf.index_copy_(0, pos_cl, w.pk(hs_e).to(keys_buf.dtype))
        return hs_e

    def _run_solver_on(
        self,
        cur: torch.Tensor,
        pt: torch.Tensor,
        n_waves: int,
        is_pass0: bool,
        mem_k: torch.Tensor,
        mem_v: torch.Tensor,
        mem_s_bnd: torch.Tensor,
        span_t: int,
        *,
        e_obs: torch.Tensor | None = None,
        masked: torch.Tensor | None = None,
        all_obs: bool = False,
    ) -> torch.Tensor:
        w = self.model
        _, P, K_len, _ = cur.shape
        k_mem = mem_k[:, :, :span_t, :]
        v_mem = mem_v[:, :, :span_t, :]
        points = pt.to(torch.int32).view(1)

        s_raw = mem_s_bnd.index_select(0, pt.view(1)).view(1, w.G_s, w.dg)
        s0_1 = F.rms_norm(s_raw.float(), (w.dg,), None, w.norm_eps).view(1, w.G_s * w.dg).to(self.dtype)

        obs_u8 = (
            self._ones_obs_u8_64[:, :, :K_len]
            if all_obs
            else ((~masked).to(torch.uint8).contiguous() if (not is_pass0 and masked is not None) else None)
        )
        cur_pk = cur[0]
        e_obs_pk = e_obs[0] if e_obs is not None else None

        for r in range(n_waves):
            c_idx = r % w.n_cells
            sol = w.cell(r)
            ch = sol.chan
            gamma = self._sol_gammas[c_idx]
            tau_b = self._sol_taus[c_idx]

            h_n = _rms_unit(cur_pk + self._sol_wave_emb[c_idx][r], ch.eps)
            (
                eb_w,
                eb_obs_cat_w,
                _,
                _,
                m12,
                ma,
                ms,
                m1t,
                m2t,
                mat,
                mst,
                beta,
                c_mix,
                alpha_mix,
                c_pad,
                a_pad,
                wout_rt,
            ) = self._sol_chan[c_idx]
            if e_obs_pk is not None:
                eb = F.linear(torch.cat([h_n, e_obs_pk], dim=-1), eb_obs_cat_w)
            else:
                eb = F.linear(h_n, eb_w)

            if self._use_cuda_gsc and ch.dg == 32:
                z_out = gsc_cuda_solver(eb, self._dummy_eb_obs, False, s0_1, m1t, m2t, mat, mst, beta, ch.G, ch.eps)
            else:
                if P == 1:
                    z_out, _ = gsc_vec1d_infer(eb[0], s0_1, m1t, m2t, mat, mst, beta, ch.G, ch.dg, False, ch.eps)
                    z_out = z_out.unsqueeze(0)
                elif ch.dg == 32:
                    z_out = gsc_vec1d_batched_infer(eb, s0_1, m1t, m2t, mat, mst, beta, ch.G, ch.dg, ch.eps)
                else:
                    z_out = _gsc_draft_infer_op(
                        eb.unsqueeze(0).contiguous(),
                        s0_1.view(1, 1, ch.S).contiguous(),
                        self._zeros_pts[:P],
                        m12,
                        ma,
                        ms,
                        beta,
                        ch.G,
                        ch.dg,
                        ch.eps,
                    )[0]
            z_m = self._apply_cross_mix(z_out, c_mix, alpha_mix, c_pad, a_pad, ch.G, ch.dg, ch.eps)
            u_mid = cur_pk + F.linear(z_m, wout_rt[r])

            u_unit = _rms_unit(u_mid, sol.eps).unsqueeze(0)
            fused_obs = (not is_pass0) and (obs_u8 is not None)
            if fused_obs:
                qpt_obs = F.linear(u_unit, self._sol_qpt_obs_w[c_idx])
                if self._use_cuda_gsc and sol.d_m == 64:
                    q_rot, k_slot, v_slot, tau = cuda_solver_qkv_prep_d64(
                        qpt_obs,
                        sol.q_norm_w,
                        self._mem_knorm_flat,
                        self._mem_freq,
                        tau_b,
                        pt,
                        self._phase_scale,
                        sol.eps,
                        sol.H_m,
                        True,
                    )
                else:
                    q_rot, k_slot, v_slot, tau = spancast_solver_qkv_prep(
                        qpt_obs,
                        sol.q_norm_w,
                        w.mem_compiler.k_norm_w,
                        self._mem_freq,
                        tau_b,
                        pt,
                        self._phase_scale,
                        sol.eps,
                        sol.H_m,
                        sol.d_m,
                        True,
                    )
                o_flat = _null_key_draft_obs_pkhd_op(
                    q_rot, k_slot, v_slot, k_mem, v_mem, tau, points, gamma, obs_u8, True
                )[0]
            else:
                qpt = F.linear(u_unit, self._sol_qpt_w[c_idx])
                if self._use_cuda_gsc and sol.d_m == 64:
                    q_rot, _, _, tau = cuda_solver_qkv_prep_d64(
                        qpt,
                        sol.q_norm_w,
                        self._mem_knorm_flat,
                        self._mem_freq,
                        tau_b,
                        pt,
                        self._phase_scale,
                        sol.eps,
                        sol.H_m,
                        False,
                    )
                else:
                    q_rot, _, _, tau = spancast_solver_qkv_prep(
                        qpt,
                        sol.q_norm_w,
                        w.mem_compiler.k_norm_w,
                        self._mem_freq,
                        tau_b,
                        pt,
                        self._phase_scale,
                        sol.eps,
                        sol.H_m,
                        sol.d_m,
                        False,
                    )
                o_flat = _null_key_draft_obs_pkhd_op(
                    q_rot, q_rot, q_rot, k_mem, v_mem, tau, points, gamma, self._dummy_obs_u8, False
                )[0]

            cur_pk = u_mid + F.linear(o_flat, self._sol_wo_wave_t[c_idx][r])

        cur_out = cur_pk.unsqueeze(0)
        return w.norm(cur_out) if is_pass0 else w.head_norm(cur_out)

    # ------------------------------------------------------------------
    # Graph-capturable slot-0 step functions
    # ------------------------------------------------------------------

    def _step_extend(self, n: torch.Tensor, ids: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        hs_e = self._commit_prefix_chunk_on(
            n,
            ids,
            m,
            self.pref_k,
            self.pref_v,
            self.pref_s,
            self.mem_k,
            self.mem_v,
            self.mem_s_bnd,
            self.keys,
            self.ids,
            self.cache_tokens,
            self.span,
            zero_s_idx=self._zero_s_idx,
        )
        return hs_e[:1, :1]

    def _step_span(self, n: torch.Tensor, ids: torch.Tensor, m: torch.Tensor, K: int, calibrate: bool) -> torch.Tensor:
        w = self.model
        c = n + m
        pt = (c - 1).clamp(min=0, max=self.cache_tokens - 1)
        span_t = min(int(self.span), self.cache_tokens)

        self._commit_prefix_chunk_on(
            n,
            ids,
            m,
            self.pref_k,
            self.pref_v,
            self.pref_s,
            self.mem_k,
            self.mem_v,
            self.mem_s_bnd,
            self.keys,
            self.ids,
            self.cache_tokens,
            span_t,
            zero_s_idx=self._zero_s_idx,
        )

        dt = self.dtype
        m_vec = w.mask.to(dt) + w.horizon_emb[:K].to(dt)
        cur0 = F.linear(_rms_unit(m_vec.view(1, 1, K, -1), w.norm_eps), self._head_in_w)
        deep = self._run_solver_on(
            cur0, pt, w.r_p0, True, self.mem_k, self.mem_v, self.mem_s_bnd, span_t
        )[0, 0]

        sctx = self._prepare_sparse_ctx(c, self.ids, span_t)
        _, y0 = self._dist_sparse_topk(deep, sctx, self.keys, span_t, top2=False)
        if not calibrate:
            return y0

        deep_11 = deep.view(1, 1, K, -1)
        df = w.deep_fusion
        dp_deep = df.deep_proj(deep_11)
        gd_deep = df.gate_d(df.norm_d(deep_11))
        y_1k = y0.view(1, 1, K)
        msk_cal = torch.zeros_like(y_1k, dtype=torch.bool)
        e_cal = w.emb(y_1k)
        si = F.linear(_rms_unit(e_cal, w.norm_eps), self._head_in_w)
        g = torch.sigmoid(F.linear(_rms_unit(si, w.norm_eps), self._df_gate_s_w) + gd_deep)
        x_cal = si + g * dp_deep
        st_cal = self._run_solver_on(
            x_cal, pt, w.r_cal, False, self.mem_k, self.mem_v, self.mem_s_bnd, span_t, e_obs=e_cal, masked=msk_cal, all_obs=True
        )[0, 0]
        _, y_tail = self._dist_sparse_topk(st_cal[:-1], sctx, self.keys, span_t, top2=False)
        return torch.cat([y0[:1], y_tail], dim=0)

    def _two_levels_on(
        self,
        c: torch.Tensor,
        y: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        B: int,
        states_fn,
        keys: torch.Tensor,
        ids: torch.Tensor,
        span_t: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        K = y.shape[0]
        ar = torch.arange(K, device=y.device)
        z = torch.zeros(1, dtype=torch.long, device=y.device)
        alt = lambda d, p: torch.where(torch.arange(d.shape[-1], device=d.device) == p[..., None], 0.0, d).to(torch.bfloat16)
        sctx = self._prepare_sparse_ctx(c, ids, span_t)

        # Level 1
        before1 = torch.cat([torch.ones_like(v[:, :1]), v[:, :-1]], 1)
        slot1 = (before1 * alt(q[None], y[None]).amax(-1).float()).flatten().topk(B).indices
        top1 = alt(q[slot1], y[slot1]).topk(B, -1)
        v_cand1 = (before1.flatten()[slot1][:, None] * top1.values.float()).flatten()
        pick1 = v_cand1.topk(B).indices
        at1 = slot1[pick1 // B] % K
        rows1 = y[None].expand(B, -1).clone()
        rows1.scatter_(1, at1[:, None], top1.indices.flatten()[pick1][:, None])
        later1 = ar[None] > at1[:, None]
        st1_flat = states_fn(rows1, later1).flatten(0, 1)
        p1_f, i1_f, p2_f = self._dist_sparse_topk(st1_flat, sctx, keys, span_t, top2=True, active=later1.flatten())
        p1, i1, p2 = p1_f.view(B, K), i1_f.view(B, K), p2_f.view(B, K)
        r1 = torch.where(later1, i1, rows1)
        of1 = torch.where(later1, p1, torch.ones_like(p1))
        v1 = torch.where(ar[None] < at1[:, None], v.expand(B, -1), v_cand1[pick1][:, None] * of1.cumprod(1))

        # Level 2
        before2 = torch.cat([torch.ones_like(v1[:, :1]), v1[:, :-1]], 1) * later1
        slot2 = (before2 * p2.to(torch.bfloat16).float()).flatten().topk(B).indices
        q_slot2 = self._dist_from_bufs(st1_flat[slot2], c, keys, ids, span_t)
        top2 = alt(q_slot2, r1.flatten()[slot2]).topk(B, -1)
        v_cand2 = (before2.flatten()[slot2][:, None] * top2.values.float()).flatten()
        pick2 = v_cand2.topk(B).indices
        r_idx2 = slot2[pick2 // B] // K
        at2 = slot2[pick2 // B] % K
        rows2 = r1[r_idx2].clone()
        rows2.scatter_(1, at2[:, None], top2.indices.flatten()[pick2][:, None])
        later2 = ar[None] > at2[:, None]
        st2_flat = states_fn(rows2, later2).flatten(0, 1)
        p2_1f, i2_1f = self._dist_sparse_topk(st2_flat, sctx, keys, span_t, top2=False, active=later2.flatten())
        p2_1, i2_1 = p2_1f.view(B, K), i2_1f.view(B, K)
        r2 = torch.where(later2, i2_1, rows2)
        of2 = torch.where(later2, p2_1, torch.ones_like(p2_1))
        v2 = torch.where(ar[None] < at2[:, None], v1[r_idx2], v_cand2[pick2][:, None] * of2.cumprod(1))
        return torch.cat([y[None], r1, r2]), torch.cat([v, v1, v2]), torch.cat([z, at1, at2])

    def _step_tree(self, n: torch.Tensor, ids: torch.Tensor, m: torch.Tensor, K: int, B: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w = self.model
        c = n + m
        pt = (c - 1).clamp(min=0, max=self.cache_tokens - 1)
        span_t = min(int(self.span), self.cache_tokens)

        self._commit_prefix_chunk_on(
            n,
            ids,
            m,
            self.pref_k,
            self.pref_v,
            self.pref_s,
            self.mem_k,
            self.mem_v,
            self.mem_s_bnd,
            self.keys,
            self.ids,
            self.cache_tokens,
            span_t,
            zero_s_idx=self._zero_s_idx,
        )

        dt = self.dtype
        m_vec = w.mask.to(dt) + w.horizon_emb[:K].to(dt)
        cur0 = F.linear(_rms_unit(m_vec.view(1, 1, K, -1), w.norm_eps), self._head_in_w)
        deep = self._run_solver_on(
            cur0, pt, w.r_p0, True, self.mem_k, self.mem_v, self.mem_s_bnd, span_t
        )[0, 0]

        q0 = self._dist_from_bufs(deep, c, self.keys, self.ids, span_t)
        y = q0.argmax(-1)

        deep_11 = deep.view(1, 1, K, -1)
        df = w.deep_fusion
        dp_deep = df.deep_proj(deep_11)
        gd_deep = df.gate_d(df.norm_d(deep_11))

        def _fuse_rows(toks: torch.Tensor, masked: torch.Tensor):
            e_t = w.emb(toks)
            si = F.linear(_rms_unit(torch.where(masked[..., None], m_vec, e_t), w.norm_eps), self._head_in_w)
            g = torch.sigmoid(F.linear(_rms_unit(si, w.norm_eps), self._df_gate_s_w) + gd_deep)
            return si + g * dp_deep, e_t

        y_1k = y.view(1, 1, K)
        msk_cal = torch.zeros_like(y_1k, dtype=torch.bool)
        x_cal, e_cal = _fuse_rows(y_1k, msk_cal)
        st_cal = self._run_solver_on(
            x_cal, pt, w.r_cal, False, self.mem_k, self.mem_v, self.mem_s_bnd, span_t, e_obs=e_cal, masked=msk_cal, all_obs=True
        )[0, 0]
        q = torch.cat([q0[:1], self._dist_from_bufs(st_cal[:-1], c, self.keys, self.ids, span_t)])

        def states(rows: torch.Tensor, later: torch.Tensor) -> torch.Tensor:
            rows_3 = rows.unsqueeze(0)
            later_3 = later.unsqueeze(0)
            x_br, e_tok = _fuse_rows(rows_3, later_3)
            e_br = torch.where(later_3[..., None], torch.zeros_like(e_tok), e_tok)
            return self._run_solver_on(
                x_br, pt, w.r_r1, False, self.mem_k, self.mem_v, self.mem_s_bnd, span_t, e_obs=e_br, masked=later_3
            )[0]

        v = q.gather(1, y[:, None])[:, 0].cumprod(0)[None]
        return self._two_levels_on(c, y, v, q, B, states, self.keys, self.ids, span_t)

    # ------------------------------------------------------------------
    # CUDA Graph Capture & Replay
    # ------------------------------------------------------------------

    def _ensure_extend_graphs(self) -> None:
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        if ("extend", self.chunk_tokens[0]) in self._graphs:
            return
        torch._dynamo.config.cache_size_limit = max(
            int(torch._dynamo.config.cache_size_limit),
            (len(self.chunk_tokens) + 4) * len(self.pointer_spans) * 4,
        )
        ext = self._compiled_fns.get(("extend",))
        if ext is None:
            ext = torch.compile(self._step_extend, fullgraph=True, dynamic=False)
            self._compiled_fns[("extend",)] = ext
        self._n_arg.fill_(0)
        self._m_arg.fill_(1)
        self.span = self.cache_tokens
        for e in self.chunk_tokens:
            if ("extend", e) in self._graphs:
                continue
            for _ in range(3):
                ext(self._n_arg, self._ids_bufs[e], self._m_arg)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._pool):
                out = ext(self._n_arg, self._ids_bufs[e], self._m_arg)
            self._graphs[("extend", e)] = (g, out)

    @torch.inference_mode()
    def capture_span(self, k_draft: int = 32, calibrate: bool = False) -> None:
        K = min(int(k_draft), self.cfg.draft_capacity)
        cal = bool(calibrate)
        e_dec = self._b_e
        if ("span", K, cal, e_dec, self.pointer_spans[0]) in self._graphs:
            return
        self._ensure_extend_graphs()
        fn_key = ("span", K, cal)
        fn = self._compiled_fns.get(fn_key)
        if fn is None:
            fn = torch.compile(
                lambda n, ids, m: self._step_span(n, ids, m, K, cal),
                fullgraph=True,
                dynamic=False,
            )
            self._compiled_fns[fn_key] = fn
        self._n_arg.fill_(0)
        self._m_arg.fill_(1)
        for sp in self.pointer_spans:
            self.span = sp
            if ("span", K, cal, e_dec, sp) in self._graphs:
                continue
            for _ in range(3):
                fn(self._n_arg, self._ids_bufs[e_dec], self._m_arg)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._pool):
                out = fn(self._n_arg, self._ids_bufs[e_dec], self._m_arg)
            self._graphs[("span", K, cal, e_dec, sp)] = (g, out)

    @torch.inference_mode()
    def capture_tree(self, k_draft: int = 32, branches: int = 16) -> None:
        K = min(int(k_draft), self.cfg.draft_capacity)
        B = int(branches)
        e_dec = self._b_e
        if ("tree", K, B, e_dec, self.pointer_spans[0]) in self._graphs:
            return
        self._ensure_extend_graphs()
        fn_key = ("tree", K, B)
        fn = self._compiled_fns.get(fn_key)
        if fn is None:
            fn = torch.compile(
                lambda n, ids, m: self._step_tree(n, ids, m, K, B),
                fullgraph=True,
                dynamic=False,
            )
            self._compiled_fns[fn_key] = fn
        self._n_arg.fill_(0)
        self._m_arg.fill_(1)
        for sp in self.pointer_spans:
            self.span = sp
            if ("tree", K, B, e_dec, sp) in self._graphs:
                continue
            for _ in range(3):
                fn(self._n_arg, self._ids_bufs[e_dec], self._m_arg)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._pool):
                out = fn(self._n_arg, self._ids_bufs[e_dec], self._m_arg)
            self._graphs[("tree", K, B, e_dec, sp)] = (g, out)

    def _span_for(self, n: int) -> int:
        for sp in self.pointer_spans:
            if sp >= n:
                return sp
        raise ValueError(f"Sequence length {n} exceeds FastSpancastRunner cache_tokens={self.cache_tokens}")

    def _stage_args(self, n_val: int, tok_slice: np.ndarray) -> None:
        k = int(len(tok_slice))
        r = self._ring_i & 31
        self._ring_i += 1
        h_np = self._host_ring_np[r]
        h_np[0] = n_val
        h_np[1] = k
        h_np[2 : 2 + k] = tok_slice
        self._dev_args[: 2 + k].copy_(self._host_ring[r, : 2 + k], non_blocking=True)

    def _commit_prefix_chunks_graphed(self, c: int, new_np: np.ndarray) -> tuple[int, np.ndarray]:
        """Commit leading chunks via captured extend graphs; return `(last_start, tail)` with `len(tail) <= self._b_e`."""
        total = int(len(new_np))
        if total == 0:
            raise ValueError("Cannot replay step with empty new_ids")
        e_dec = self._b_e
        if total <= e_dec:
            return c, new_np
        lead_len = total - e_dec
        E = self._max_e
        for off in range(0, lead_len, E):
            chunk = new_np[off : min(off + E, lead_len)]
            e = next(ch for ch in self.chunk_tokens if len(chunk) <= ch)
            self._stage_args(c + off, chunk)
            g, _ = self._graphs[("extend", e)]
            g.replay()
        return c + lead_len, new_np[lead_len:]

    @torch.inference_mode()
    def replay_span(
        self,
        start_pos: int,
        new_ids: np.ndarray,
        *,
        k_draft: int = 32,
        calibrate: bool = False,
    ) -> torch.Tensor:
        """Commit `new_ids` at `start_pos` and draft a K-token span via captured CUDA Graphs."""
        K = min(int(k_draft), self.cfg.draft_capacity)
        cal = bool(calibrate)
        self.capture_span(K, cal)
        arr = np.asarray(new_ids, dtype=np.int64).reshape(-1)
        h = start_pos + int(len(arr))
        last, tail = self._commit_prefix_chunks_graphed(start_pos, arr)
        self._stage_args(last, tail)
        g, out = self._graphs[("span", K, cal, self._b_e, self._span_for(h))]
        g.replay()
        self.active_dirty_start = min(self.active_dirty_start, start_pos)
        self.active_len = h
        return out

    @torch.inference_mode()
    def replay_tree(
        self,
        start_pos: int,
        new_ids: np.ndarray,
        *,
        k_draft: int = 32,
        branches: int = 16,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Commit `new_ids` at `start_pos` and draft a 2-level parallel tree via captured CUDA Graphs."""
        K = min(int(k_draft), self.cfg.draft_capacity)
        B = int(branches)
        self.capture_tree(K, B)
        arr = np.asarray(new_ids, dtype=np.int64).reshape(-1)
        h = start_pos + int(len(arr))
        last, tail = self._commit_prefix_chunks_graphed(start_pos, arr)
        self._stage_args(last, tail)
        g, outs = self._graphs[("tree", K, B, self._b_e, self._span_for(h))]
        g.replay()
        self.active_dirty_start = min(self.active_dirty_start, start_pos)
        self.active_len = h
        return outs

    @torch.inference_mode()
    def save_slot_to_session(self, sess: Any, start_pos: int, end_pos: int) -> None:
        """Async D2D copy of dirty slice `[start_pos:end_pos]` from CUDA-Graph slot 0 into `sess`."""
        if end_pos > start_pos:
            for li in range(self.model.n_layers):
                sess.pref_k[li][:, :, start_pos:end_pos, :].copy_(self.pref_k[li][:, :, start_pos:end_pos, :])
                sess.pref_v[li][:, :, start_pos:end_pos, :].copy_(self.pref_v[li][:, :, start_pos:end_pos, :])
                sess.pref_s[li][start_pos:end_pos, :].copy_(self.pref_s[li][start_pos:end_pos, :])
            sess.mem_k[:, :, start_pos:end_pos, :].copy_(self.mem_k[:, :, start_pos:end_pos, :])
            sess.mem_v[:, :, start_pos:end_pos, :].copy_(self.mem_v[:, :, start_pos:end_pos, :])
            sess.mem_s_bnd[start_pos:end_pos, :].copy_(self.mem_s_bnd[start_pos:end_pos, :])
            sess.pkeys[start_pos:end_pos, :].copy_(self.keys[start_pos:end_pos, :])
            sess.ids[start_pos:end_pos].copy_(self.ids[start_pos:end_pos])
        sess.length = end_pos

    @torch.inference_mode()
    def load_session_to_slot(self, sess: Any, length: int) -> None:
        """Async D2D copy of prefix `[0:length]` from `sess` into CUDA-Graph slot 0."""
        if length <= 0:
            return
        for li in range(self.model.n_layers):
            self.pref_k[li][:, :, :length, :].copy_(sess.pref_k[li][:, :, :length, :])
            self.pref_v[li][:, :, :length, :].copy_(sess.pref_v[li][:, :, :length, :])
            self.pref_s[li][:length, :].copy_(sess.pref_s[li][:length, :])
        self.mem_k[:, :, :length, :].copy_(sess.mem_k[:, :, :length, :])
        self.mem_v[:, :, :length, :].copy_(sess.mem_v[:, :, :length, :])
        self.mem_s_bnd[:length, :].copy_(sess.mem_s_bnd[:length, :])
        self.keys[:length, :].copy_(sess.pkeys[:length, :])
        self.ids[:length].copy_(sess.ids[:length])

    @torch.inference_mode()
    def save_resident_slot_to_session(self, slot: int, sess: Any, start_pos: int, end_pos: int) -> None:
        """Async D2D copy of `[start_pos:end_pos]` from resident slot `slot` into `sess`."""
        if end_pos > start_pos:
            for li in range(self.model.n_layers):
                sess.pref_k[li][0, :, start_pos:end_pos, :].copy_(self.slot_pref_k[li][slot, :, start_pos:end_pos, :])
                sess.pref_v[li][0, :, start_pos:end_pos, :].copy_(self.slot_pref_v[li][slot, :, start_pos:end_pos, :])
                sess.pref_s[li][start_pos:end_pos, :].copy_(self.slot_pref_s[li][slot, start_pos:end_pos, :])
            sess.mem_k[0, :, start_pos:end_pos, :].copy_(self.slot_mem_k[slot, :, start_pos:end_pos, :])
            sess.mem_v[0, :, start_pos:end_pos, :].copy_(self.slot_mem_v[slot, :, start_pos:end_pos, :])
            sess.mem_s_bnd[start_pos:end_pos, :].copy_(self.slot_mem_s_bnd[slot, start_pos:end_pos, :])
            sess.pkeys[start_pos:end_pos, :].copy_(self.slot_keys[slot, start_pos:end_pos, :])
            sess.ids[start_pos:end_pos].copy_(self.slot_ids[slot, start_pos:end_pos])
        sess.length = end_pos

    @torch.inference_mode()
    def load_session_to_resident_slot(self, slot: int, sess: Any, length: int) -> None:
        """Async D2D copy of `[0:length]` from `sess` into resident slot `slot`."""
        if length <= 0:
            return
        for li in range(self.model.n_layers):
            self.slot_pref_k[li][slot, :, :length, :].copy_(sess.pref_k[li][0, :, :length, :])
            self.slot_pref_v[li][slot, :, :length, :].copy_(sess.pref_v[li][0, :, :length, :])
            self.slot_pref_s[li][slot, :length, :].copy_(sess.pref_s[li][:length, :])
        self.slot_mem_k[slot, :, :length, :].copy_(sess.mem_k[0, :, :length, :])
        self.slot_mem_v[slot, :, :length, :].copy_(sess.mem_v[0, :, :length, :])
        self.slot_mem_s_bnd[slot, :length, :].copy_(sess.mem_s_bnd[:length, :])
        self.slot_keys[slot, :length, :].copy_(sess.pkeys[:length, :])
        self.slot_ids[slot, :length].copy_(sess.ids[:length])

    @torch.inference_mode()
    def copy_resident_slot(self, src_slot: int, dst_slot: int, length: int) -> None:
        """Async D2D copy of `[0:length]` between two resident slots."""
        if src_slot == dst_slot or length <= 0:
            return
        for li in range(self.model.n_layers):
            self.slot_pref_k[li][dst_slot, :, :length, :].copy_(self.slot_pref_k[li][src_slot, :, :length, :])
            self.slot_pref_v[li][dst_slot, :, :length, :].copy_(self.slot_pref_v[li][src_slot, :, :length, :])
            self.slot_pref_s[li][dst_slot, :length, :].copy_(self.slot_pref_s[li][src_slot, :length, :])
        self.slot_mem_k[dst_slot, :, :length, :].copy_(self.slot_mem_k[src_slot, :, :length, :])
        self.slot_mem_v[dst_slot, :, :length, :].copy_(self.slot_mem_v[src_slot, :, :length, :])
        self.slot_mem_s_bnd[dst_slot, :length, :].copy_(self.slot_mem_s_bnd[src_slot, :length, :])
        self.slot_keys[dst_slot, :length, :].copy_(self.slot_keys[src_slot, :length, :])
        self.slot_ids[dst_slot, :length].copy_(self.slot_ids[src_slot, :length])

    # ------------------------------------------------------------------
    # Batched Multi-Slot CUDA Graphs (B concurrent requests in 1 replay)
    # ------------------------------------------------------------------

    def _commit_prefix_chunk_batched(
        self,
        slot_ids: torch.Tensor,  # (B,) int64
        n_b: torch.Tensor,       # (B,) int64
        m_b: torch.Tensor,       # (B,) int64
        ids_be: torch.Tensor,    # (B, E) int64
    ) -> torch.Tensor:
        w = self.model
        B, E = ids_be.shape
        ct = self.cache_tokens
        ar_e = self._ar_max[:E]
        pos_e = n_b[:, None] + ar_e[None, :]
        pos_cl = pos_e.clamp(0, ct - 1)
        valid_be = ar_e[None, :] < m_b[:, None]
        n_m1_i32 = (n_b - 1).to(torch.int32)

        x = w.emb(ids_be)  # (B, E, W)
        all_hs: list[torch.Tensor] = []
        s_last: torch.Tensor | None = None
        n_layers = len(w.blocks)
        for li, blk in enumerate(w.blocks):
            ch = blk.chan
            x_n = _rms_unit(x, ch.eps)
            s0_pos = torch.where(n_b > 0, (n_b - 1).clamp(0, ct - 1), ct)
            s0_idx = slot_ids * (ct + 1) + s0_pos
            s0 = self.slot_pref_s[li].view(-1, ch.S).index_select(0, s0_idx)  # (B, S)

            eb_w, m1t, m2t, mat, mst, beta, c_mix, alpha_mix, c_pad, a_pad, wout_t = self._pref_chan[li]
            eb = F.linear(x_n, eb_w)  # (B, E, S + G)
            is_last = li == n_layers - 1
            if self._use_cuda_gsc and ch.dg == 32:
                z_out, s_cur = gsc_cuda_batched_prefix_write(
                    eb, s0, m1t, m2t, mat, mst, beta,
                    self.slot_pref_s[li], slot_ids, pos_cl, m_b, ch.G, is_last, ch.eps,
                )
            else:
                z_list = []
                s_list = []
                for bi in range(B):
                    zb, sb = gsc_vec1d_infer(eb[bi], s0[bi : bi + 1], m1t, m2t, mat, mst, beta, ch.G, ch.dg, True, ch.eps)
                    z_list.append(zb)
                    s_list.append(sb)
                z_out = torch.stack(z_list, dim=0)
                s_cur = torch.stack(s_list, dim=0)
                safe_s_idx = torch.where(valid_be, slot_ids[:, None] * (ct + 1) + pos_cl, ct).reshape(-1)
                self.slot_pref_s[li].view(-1, ch.S).index_copy_(0, safe_s_idx, s_cur.reshape(-1, ch.S))
            z_m = self._apply_cross_mix(z_out, c_mix, alpha_mix, c_pad, a_pad, ch.G, ch.dg, ch.eps)
            u = x + F.linear(z_m, wout_t)
            if is_last:
                s_last = s_cur

            freq, gamma, tau_b, wo_t = self._pref_attn[li]
            proj = F.linear(_rms_unit(u, blk.eps), self._pref_qkv_pt_w[li])
            q_rot, k_rot, v, tau = spancast_prefix_prep_write_batched(
                proj,
                blk.q_norm_w,
                blk.k_norm_w,
                freq,
                tau_b,
                pos_e,
                pos_cl,
                m_b,
                slot_ids,
                self.slot_pref_k[li],
                self.slot_pref_v[li],
                self._phase_scale,
                blk.eps,
                blk.H,
                blk.dk,
            )
            if E <= 64:
                o_flat = null_key_draft_batched_slots(
                    q_rot, k_rot, v, self.slot_pref_k[li], self.slot_pref_v[li],
                    tau, n_m1_i32, slot_ids, gamma, self._ones_obs_u8_batched[:B, :, :E], True,
                )
            else:
                outs = []
                for s_off in range(0, E, 64):
                    e_off = min(s_off + 64, E)
                    ln = e_off - s_off
                    outs.append(
                        null_key_draft_batched_slots(
                            q_rot[:, :, :, s_off:e_off, :],
                            k_rot[:, :, :, s_off:e_off, :],
                            v[:, :, :, s_off:e_off, :],
                            self.slot_pref_k[li],
                            self.slot_pref_v[li],
                            tau[:, :, :, s_off:e_off],
                            (n_b + s_off - 1).to(torch.int32),
                            slot_ids,
                            gamma,
                            self._ones_obs_u8_batched[:B, :, :ln],
                            True,
                        )
                    )
                o_flat = torch.cat(outs, dim=1)
            x = u + F.linear(o_flat, wo_t)
            all_hs.append(x)

        hs_e = w.norm(x)
        mc = w.mem_compiler
        h_a = self._mem_wl[0] * all_hs[0]
        h_b = self._mem_wc[0] * all_hs[0]
        for li in range(1, len(all_hs)):
            h_a = h_a + self._mem_wl[li] * all_hs[li]
            h_b = h_b + self._mem_wc[li] * all_hs[li]
        raw = F.linear(torch.cat([_rms_unit(h_a, mc.eps), _rms_unit(h_b, mc.eps)], dim=-1), self._mem_lex_ctx_w)
        if self._use_cuda_gsc and mc.d_m == 64:
            cuda_mem_kv_write_batched_d64(
                raw, self._mem_knorm_flat, self._mem_freq, pos_e, pos_cl, m_b, slot_ids,
                self.slot_mem_k, self.slot_mem_v, mc.H_m, self._phase_scale, mc.eps,
            )
        else:
            k_raw, v_raw, phi = raw.split([mc.D_m, mc.D_m, mc.H_m], dim=-1)
            km = k_raw.view(B, E, mc.H_m, mc.d_m).transpose(1, 2)
            vm = v_raw.view(B, E, mc.H_m, mc.d_m).transpose(1, 2).contiguous()
            inv_k = torch.rsqrt(km.float().pow(2).mean(dim=-1, keepdim=True) + mc.eps).to(km.dtype)
            km = km * inv_k * self._mem_knorm
            km_rot = self._rot_apply(km, pos_e.float()[:, None, :], phi.transpose(1, 2), self._mem_freq[None, :, None, :])
            for bi in range(B):
                sl = slot_ids[bi]
                for ei in range(E):
                    pass
            # Vectorized masked scatter via flattened (S_MAX, H_m, ct, d_m)
            # Only used on non-CUDA-GSC fallback
            v_mask = valid_be[:, None, :, None]
            cur_k = self.slot_mem_k.index_select(0, slot_ids)
            cur_v = self.slot_mem_v.index_select(0, slot_ids)
            idx_4 = pos_cl[:, None, :, None].expand(B, mc.H_m, E, mc.d_m)
            old_k = cur_k.gather(2, idx_4)
            old_v = cur_v.gather(2, idx_4)
            cur_k.scatter_(2, idx_4, torch.where(v_mask, km_rot, old_k))
            cur_v.scatter_(2, idx_4, torch.where(v_mask, vm, old_v))
            self.slot_mem_k.index_copy_(0, slot_ids, cur_k)
            self.slot_mem_v.index_copy_(0, slot_ids, cur_v)

        s_bnd = F.linear(_rms_unit(s_last, mc.eps), self._mem_bnd_w)
        pk_out = w.pk(hs_e).to(self.slot_keys_flat.dtype)
        safe_flat = torch.where(valid_be, slot_ids[:, None] * ct + pos_cl, self._sink_idx).reshape(-1)
        self.slot_mem_s_bnd_flat.index_copy_(0, safe_flat, s_bnd.reshape(-1, mc.S_solv))
        self.slot_keys_flat.index_copy_(0, safe_flat, pk_out.reshape(-1, w.config.width))
        self.slot_ids_flat.index_copy_(0, safe_flat, ids_be.reshape(-1))
        return hs_e

    def _step_extend_batched(
        self, slot_ids: torch.Tensor, n_b: torch.Tensor, m_b: torch.Tensor, ids_be: torch.Tensor
    ) -> torch.Tensor:
        hs_e = self._commit_prefix_chunk_batched(slot_ids, n_b, m_b, ids_be)
        return hs_e[:1, :1, :1]

    def _step_span_batched(
        self,
        slot_ids: torch.Tensor,  # (B,) int64
        n_b: torch.Tensor,       # (B,) int64
        m_b: torch.Tensor,       # (B,) int64
        ids_be: torch.Tensor,    # (B, E) int64
        K: int,
    ) -> torch.Tensor:
        w = self.model
        B = slot_ids.shape[0]
        ct = self.cache_tokens
        span_t = min(int(self.span), ct)
        c_b = n_b + m_b
        pt_b = (c_b - 1).clamp(0, ct - 1)
        pt_i32 = pt_b.to(torch.int32)

        self._commit_prefix_chunk_batched(slot_ids, n_b, m_b, ids_be)

        dt = self.dtype
        m_vec = w.mask.to(dt) + w.horizon_emb[:K].to(dt)
        cur_bk = F.linear(_rms_unit(m_vec.view(1, K, -1), w.norm_eps), self._head_in_w).expand(B, K, -1).contiguous()

        s_bnd_idx = slot_ids * ct + pt_b
        s_raw = self.slot_mem_s_bnd_flat.index_select(0, s_bnd_idx).view(B, w.G_s, w.dg)
        s0_b = F.rms_norm(s_raw.float(), (w.dg,), None, w.norm_eps).view(B, w.G_s * w.dg).to(dt)

        for r in range(w.r_p0):
            c_idx = r % w.n_cells
            sol = w.cell(r)
            ch = sol.chan
            gamma = self._sol_gammas[c_idx]
            tau_b = self._sol_taus[c_idx]
            (
                eb_w, _, _, _, _, _, _, m1t, m2t, mat, mst, beta,
                c_mix, alpha_mix, c_pad, a_pad, wout_rt,
            ) = self._sol_chan[c_idx]

            h_n = _rms_unit(cur_bk + self._sol_wave_emb[c_idx][r], ch.eps)
            eb = F.linear(h_n, eb_w)
            if self._use_cuda_gsc and ch.dg == 32:
                z_out = gsc_cuda_batched_solver(eb, s0_b, m1t, m2t, mat, mst, beta, ch.G, ch.eps)
            else:
                z_out = torch.stack(
                    [gsc_vec1d_infer(eb[bi], s0_b[bi : bi + 1], m1t, m2t, mat, mst, beta, ch.G, ch.dg, False, ch.eps)[0] for bi in range(B)],
                    dim=0,
                )
            z_m = self._apply_cross_mix(z_out, c_mix, alpha_mix, c_pad, a_pad, ch.G, ch.dg, ch.eps)
            u_mid = cur_bk + F.linear(z_m, wout_rt[r])

            qpt = F.linear(_rms_unit(u_mid, sol.eps), self._sol_qpt_w[c_idx])
            if self._use_cuda_gsc and sol.d_m == 64:
                q_rot, tau = cuda_solver_qkv_prep_batched_d64(
                    qpt, sol.q_norm_w, self._mem_freq, tau_b, pt_b, self._phase_scale, sol.eps, sol.H_m
                )
            else:
                q_rot, tau = spancast_solver_qkv_prep_batched(
                    qpt, sol.q_norm_w, self._mem_freq, tau_b, pt_b, self._phase_scale, sol.eps, sol.H_m, sol.d_m
                )
            o_flat = null_key_draft_batched_slots(
                q_rot, q_rot, q_rot, self.slot_mem_k, self.slot_mem_v,
                tau, pt_i32, slot_ids, gamma, self._dummy_obs_u8, False,
            )
            cur_bk = u_mid + F.linear(o_flat, self._sol_wo_wave_t[c_idx][r])

        deep = w.norm(cur_bk)  # (B, K, W)

        # Batched exact sparse-pointer mixed top-1 across all B * K rows
        ids_bs = self.slot_ids.index_select(0, slot_ids)[:, :span_t]
        keys_bs = self.slot_keys.index_select(0, slot_ids)[:, :span_t, :]
        vis = torch.arange(span_t, device=deep.device)[None, :] < c_b[:, None]
        sentinel = w.emb.weight.shape[0]
        ids_masked = torch.where(vis, ids_bs, sentinel)
        ids_sorted, order = torch.sort(ids_masked, dim=1)
        is_vis_sorted = ids_sorted < sentinel
        is_new = torch.cat(
            [is_vis_sorted[:, :1], is_vis_sorted[:, 1:] & (ids_sorted[:, 1:] != ids_sorted[:, :-1])], dim=1
        )
        u_count = is_new.sum(dim=1, dtype=torch.int32)
        seg = (is_new.cumsum(dim=1) - 1).clamp(min=0)
        seg_safe = torch.where(is_vis_sorted, seg, span_t)
        uniq_ids = torch.zeros((B, span_t + 1), dtype=torch.int64, device=deep.device)
        uniq_ids.scatter_(1, seg_safe, ids_sorted)
        uniq_ids = uniq_ids[:, :span_t].contiguous()
        inv_seg = torch.zeros((B, span_t), dtype=torch.int64, device=deep.device)
        inv_seg.scatter_(1, order, seg)

        W = deep.shape[-1]
        logits = w.readout(deep.reshape(B * K, W))
        pq_g = F.linear(deep, self._pq_gate_w)
        pq_h, g_raw = pq_g[:, :, :W], pq_g[:, :, W:]
        s = torch.bmm(pq_h, keys_bs.transpose(1, 2)) * (W**-0.5)
        any_vis = vis.any(dim=1, keepdim=True).unsqueeze(-1)
        g = torch.where(any_vis, torch.sigmoid(g_raw.float()), 0.0)
        p = torch.where(vis[:, None, :], s.float(), -1e30).softmax(dim=-1) * g
        p_uniq = torch.zeros((B, K, span_t), device=deep.device, dtype=torch.float32)
        p_uniq.scatter_add_(2, inv_seg[:, None, :].expand(B, K, span_t), p)
        _, y0_flat = sparse_mixed_top1_batched(
            logits, p_uniq.reshape(B * K, span_t), uniq_ids, g.reshape(B * K), u_count, K
        )
        return y0_flat.view(B, K)

    def _b_views(self, B: int, E: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self._b_dev_buf[:B],
            self._b_dev_buf[B : 2 * B],
            self._b_dev_buf[2 * B : 3 * B],
            self._b_dev_buf[3 * B : 3 * B + B * E].view(B, E),
        )

    def _stage_batched_args(
        self,
        B: int,
        E: int,
        slots: Sequence[int],
        n_vals: Sequence[int],
        m_vals: Sequence[int],
        ids_slices: Sequence[np.ndarray],
    ) -> None:
        r = self._b_ring_i & 31
        self._b_ring_i += 1
        h_np = self._b_host_ring_np[r]
        nb = len(slots)
        h_np[:B] = 0
        h_np[B : 2 * B] = 0
        h_np[2 * B : 3 * B] = 0
        for i in range(nb):
            h_np[i] = int(slots[i])
            h_np[B + i] = int(n_vals[i])
            mv = int(m_vals[i])
            h_np[2 * B + i] = mv
            if mv > 0:
                base = 3 * B + i * E
                h_np[base : base + mv] = ids_slices[i][:mv]
        tot = 3 * B + B * E
        self._b_dev_buf[:tot].copy_(self._b_host_ring[r, :tot], non_blocking=True)

    @torch.inference_mode()
    def capture_batched_span(
        self,
        k_draft: int = 16,
        batch_buckets: Sequence[int] | None = None,
    ) -> None:
        """Capture resident multi-slot extend graphs and Batched Stage-0 Span CUDA Graphs."""
        buckets = tuple(b for b in (batch_buckets or self.batched_buckets) if b <= self.num_slots)
        if not buckets:
            return
        K = min(int(k_draft), self.cfg.draft_capacity)
        E_dec = self._b_e
        if all(("b_span", b, K, E_dec, self.pointer_spans[-1]) in self._graphs for b in buckets) and (
            ("b_extend", 1, self._max_e) in self._graphs
        ):
            return
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        torch._dynamo.config.cache_size_limit = max(
            int(torch._dynamo.config.cache_size_limit),
            (len(self.chunk_tokens) + len(buckets) + 8) * len(self.pointer_spans) * 4,
        )

        # 1. Single-slot arbitrary-slot extend graphs for prefilling slots 0..num_slots-1 directly
        #    (span-independent: _commit_prefix_chunk_batched uses full slot_pref_k stride)
        ext_fn = self._compiled_fns.get(("b_extend",))
        if ext_fn is None:
            ext_fn = torch.compile(self._step_extend_batched, fullgraph=True, dynamic=False)
            self._compiled_fns[("b_extend",)] = ext_fn
        for e in self.chunk_tokens:
            key = ("b_extend", 1, e)
            if key in self._graphs:
                continue
            sv, nv, mv, iv = self._b_views(1, e)
            sv.fill_(0)
            nv.fill_(0)
            mv.fill_(1)
            iv.fill_(0)
            for _ in range(3):
                ext_fn(sv, nv, mv, iv)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._pool):
                out = ext_fn(sv, nv, mv, iv)
            self._graphs[key] = (g, out)

        # 2. Batched Stage-0 Span graphs for B in buckets (E = E_dec = 16)
        fn_key = ("b_span", K)
        fn = self._compiled_fns.get(fn_key)
        if fn is None:
            fn = torch.compile(
                lambda sl, nb, mb, idb: self._step_span_batched(sl, nb, mb, idb, K),
                fullgraph=True,
                dynamic=False,
            )
            self._compiled_fns[fn_key] = fn
        for b in buckets:
            sv, nv, mv, iv = self._b_views(b, E_dec)
            for i in range(b):
                sv[i] = i % self.num_slots
            nv.fill_(0)
            mv.fill_(1)
            iv.fill_(0)
            for sp in self.pointer_spans:
                self.span = sp
                key = ("b_span", b, K, E_dec, sp)
                if key in self._graphs:
                    continue
                for _ in range(3):
                    fn(sv, nv, mv, iv)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self._pool):
                    out = fn(sv, nv, mv, iv)
                self._graphs[key] = (g, out)

    @torch.inference_mode()
    def replay_extend_slot(self, slot: int, start_pos: int, new_ids: np.ndarray) -> None:
        """Commit arbitrary-length prefix chunk into resident slot `slot` via CUDA Graph."""
        arr = np.asarray(new_ids, dtype=np.int64).reshape(-1)
        if len(arr) == 0:
            return
        self.capture_batched_span(k_draft=self.cfg.draft_capacity if not self.batched_buckets else 16)
        E = self._max_e
        c = int(start_pos)
        h = c + len(arr)
        for o in range(c, h, E):
            chunk = arr[o - c : min(o - c + E, len(arr))]
            e = next(ch for ch in self.chunk_tokens if len(chunk) <= ch)
            self._stage_batched_args(1, e, [slot], [o], [len(chunk)], [chunk])
            g, _ = self._graphs[("b_extend", 1, e)]
            g.replay()

    @torch.inference_mode()
    def replay_span_batched(
        self,
        items: Sequence[tuple[int, int, np.ndarray]],  # list of (slot, start_pos, new_ids)
        *,
        k_draft: int = 16,
    ) -> torch.Tensor:
        """Commit & draft Stage-0 spans for multiple resident slots in ONE Batched CUDA Graph."""
        K = min(int(k_draft), self.cfg.draft_capacity)
        self.capture_batched_span(k_draft=K)
        E_dec = self._b_e
        nb = len(items)
        B = next(b for b in self.batched_buckets if b >= nb)

        slots: list[int] = []
        n_vals: list[int] = []
        m_vals: list[int] = []
        tails: list[np.ndarray] = []
        max_end = 1
        for slot, c, raw_ids in items:
            arr = np.asarray(raw_ids, dtype=np.int64).reshape(-1)
            if len(arr) > E_dec:
                # Commit leading chunks into this resident slot; keep final <= E_dec tokens for fused step
                n_lead = len(arr) - E_dec
                self.replay_extend_slot(slot, c, arr[:n_lead])
                c = c + n_lead
                arr = arr[n_lead:]
            slots.append(int(slot))
            n_vals.append(int(c))
            m_vals.append(int(len(arr)))
            tails.append(arr)
            end = int(c) + int(len(arr))
            if end > max_end:
                max_end = end

        self._stage_batched_args(B, E_dec, slots, n_vals, m_vals, tails)
        g, out = self._graphs[("b_span", B, K, E_dec, self._span_for(max_end))]
        g.replay()
        return out[:nb]

    def staged(self, outs: tuple[torch.Tensor, ...] | torch.Tensor, slot: int = 0) -> tuple[list[torch.Tensor], torch.cuda.Event]:
        """Issue non-blocking D2H copies into persistent pinned buffers and record a CUDA event."""
        seq = outs if isinstance(outs, (tuple, list)) else (outs,)
        key = (int(slot), tuple((tuple(o.shape), o.dtype) for o in seq))
        if key not in self._pinned:
            self._pinned[key] = [torch.empty(o.shape, dtype=o.dtype, pin_memory=True) for o in seq]
            self._staged_ev[key] = torch.cuda.Event()
        for hb, o in zip(self._pinned[key], seq):
            hb.copy_(o, non_blocking=True)
        ev = self._staged_ev[key]
        ev.record()
        return self._pinned[key], ev

    # ------------------------------------------------------------------
    # Multi-session pre-folded fused-kernel path (batch_size > 1)
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def commit_session_fast(self, sess: Any, start_pos: int, ids_t: torch.Tensor, chunk_size: int = 64) -> None:
        total_new = int(ids_t.numel())
        if total_new == 0:
            sess.length = start_pos
            return
        for off in range(0, total_new, chunk_size):
            chunk = ids_t[off : off + chunk_size]
            n_val = start_pos + off
            n_t = torch.tensor(n_val, device=self.device, dtype=torch.long)
            span_t = min(sess.capacity, max(n_val + int(chunk.numel()), 256))
            self._commit_prefix_chunk_on(
                n_t,
                chunk,
                None,
                sess.pref_k,
                sess.pref_v,
                sess.pref_s,
                sess.mem_k,
                sess.mem_v,
                sess.mem_s_bnd,
                sess.pkeys,
                sess.ids,
                sess.capacity,
                span_t,
                zero_s_idx=None,
            )
        sess.length = start_pos + total_new

    @torch.inference_mode()
    def draft_span_session_fast(self, sess: Any, k_draft: int, *, calibrate: bool = False) -> torch.Tensor:
        w = self.model
        K = min(int(k_draft), self.cfg.draft_capacity)
        T = int(sess.length)
        span_t = min(sess.capacity, max(T, 256))
        c_t = torch.tensor(T, device=self.device, dtype=torch.long)
        pt = torch.tensor(T - 1, device=self.device, dtype=torch.long)

        dt = self.dtype
        m_vec = w.mask.to(dt) + w.horizon_emb[:K].to(dt)
        cur0 = F.linear(_rms_unit(m_vec.view(1, 1, K, -1), w.norm_eps), self._head_in_w)
        deep = self._run_solver_on(
            cur0, pt, w.r_p0, True, sess.mem_k, sess.mem_v, sess.mem_s_bnd, span_t
        )[0, 0]
        sctx = self._prepare_sparse_ctx(c_t, sess.ids, span_t)
        _, y0 = self._dist_sparse_topk(deep, sctx, sess.pkeys, span_t, top2=False)
        if not calibrate:
            return y0

        deep_11 = deep.view(1, 1, K, -1)
        df = w.deep_fusion
        dp_deep = df.deep_proj(deep_11)
        gd_deep = df.gate_d(df.norm_d(deep_11))
        y_1k = y0.view(1, 1, K)
        msk_cal = torch.zeros_like(y_1k, dtype=torch.bool)
        e_cal = w.emb(y_1k)
        si = F.linear(_rms_unit(e_cal, w.norm_eps), self._head_in_w)
        g = torch.sigmoid(F.linear(_rms_unit(si, w.norm_eps), self._df_gate_s_w) + gd_deep)
        x_cal = si + g * dp_deep
        st_cal = self._run_solver_on(
            x_cal, pt, w.r_cal, False, sess.mem_k, sess.mem_v, sess.mem_s_bnd, span_t, e_obs=e_cal, masked=msk_cal, all_obs=True
        )[0, 0]
        _, y_tail = self._dist_sparse_topk(st_cal[:-1], sctx, sess.pkeys, span_t, top2=False)
        return torch.cat([y0[:1], y_tail], dim=0)

    @torch.inference_mode()
    def draft_tree_session_fast(
        self, sess: Any, k_draft: int, branches: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w = self.model
        K = min(int(k_draft), self.cfg.draft_capacity)
        B = int(branches)
        T = int(sess.length)
        span_t = min(sess.capacity, max(T, 256))
        c_t = torch.tensor(T, device=self.device, dtype=torch.long)
        pt = torch.tensor(T - 1, device=self.device, dtype=torch.long)

        dt = self.dtype
        m_vec = w.mask.to(dt) + w.horizon_emb[:K].to(dt)
        cur0 = F.linear(_rms_unit(m_vec.view(1, 1, K, -1), w.norm_eps), self._head_in_w)
        deep = self._run_solver_on(
            cur0, pt, w.r_p0, True, sess.mem_k, sess.mem_v, sess.mem_s_bnd, span_t
        )[0, 0]
        q0 = self._dist_from_bufs(deep, c_t, sess.pkeys, sess.ids, span_t)
        y = q0.argmax(-1)

        deep_11 = deep.view(1, 1, K, -1)
        df = w.deep_fusion
        dp_deep = df.deep_proj(deep_11)
        gd_deep = df.gate_d(df.norm_d(deep_11))

        def _fuse_rows(toks: torch.Tensor, masked: torch.Tensor):
            e_t = w.emb(toks)
            si = F.linear(_rms_unit(torch.where(masked[..., None], m_vec, e_t), w.norm_eps), self._head_in_w)
            g = torch.sigmoid(F.linear(_rms_unit(si, w.norm_eps), self._df_gate_s_w) + gd_deep)
            return si + g * dp_deep, e_t

        y_1k = y.view(1, 1, K)
        msk_cal = torch.zeros_like(y_1k, dtype=torch.bool)
        x_cal, e_cal = _fuse_rows(y_1k, msk_cal)
        st_cal = self._run_solver_on(
            x_cal, pt, w.r_cal, False, sess.mem_k, sess.mem_v, sess.mem_s_bnd, span_t, e_obs=e_cal, masked=msk_cal, all_obs=True
        )[0, 0]
        q = torch.cat([q0[:1], self._dist_from_bufs(st_cal[:-1], c_t, sess.pkeys, sess.ids, span_t)])

        def states(rows: torch.Tensor, later: torch.Tensor) -> torch.Tensor:
            rows_3 = rows.unsqueeze(0)
            later_3 = later.unsqueeze(0)
            x_br, e_tok = _fuse_rows(rows_3, later_3)
            e_br = torch.where(later_3[..., None], torch.zeros_like(e_tok), e_tok)
            return self._run_solver_on(
                x_br, pt, w.r_r1, False, sess.mem_k, sess.mem_v, sess.mem_s_bnd, span_t, e_obs=e_br, masked=later_3
            )[0]

        v = q.gather(1, y[:, None])[:, 0].cumprod(0)[None]
        return self._two_levels_on(c_t, y, v, q, B, states, sess.pkeys, sess.ids, span_t)
