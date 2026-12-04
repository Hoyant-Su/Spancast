# Decoding steps of the drafter (model/drafter/drafter.py at fixed shapes, so that each compiles once and
# replays as a CUDA graph for any context length. One paged key-value cache per trunk block. `extend` writes the trunk's
# keys and values of `E` positions after the n committed ones (the first m valid) and returns the trunk's next token after
# the last valid one. `chain` drafts after the committed position n - 1: the trunk's token g0 at n, then head steps, each
# one position q = n, n + 1, ...: head block i writes its keys and values at q of trunk block first + i's cache and attends
# causally to it (trunk keys at positions < n, the head's own at n ... q); positions >= n of those caches hold only drafts
# and are written again by the next extend. Attention is flash attention over the paged cache with the used length as a
# tensor (causal, aligned to the last key). `passes` gives the same chain by parallel passes of the head over all K
# positions at once (each position fed the previous pass's token before it): after r passes the first r + 1 tokens equal
# the chain's, and every position whose inputs no longer change keeps the chain's token (Jacobi iteration of the head).
# `block_passes` drafts the block drafter's block after n by passes over masked slots (attention to the whole block).
from functools import partial
import torch
from algo.one_run_tree.objective import anchored_layout
from vllm.vllm_flash_attn import flash_attn_varlen_func
from vllm.v1.attention.backends.fa_utils import get_flash_attn_version
from algo.shared_drafter.kernels import (
    rope_write, rope_write_v, rope_write_rows, rope_write_rows_v, rows_self_merge, rows_hollowed_merge,
    rope_write_gqa_v, rope_write_rows_gqa_v, rows_self_merge_gqa, rotate_rows_q,
    unrotate_rope, cat_unrotate_commit, row_top1, row_top2, sparse_mixed_top1, sparse_mixed_top2,
)
from algo.shared_drafter.beam_rows import leaf_paths
from model.drafter.drafter import rotary


def _unrotate_out(out: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, vmode: int) -> torch.Tensor:
    if vmode == 0:
        return out
    if vmode == 1:
        o0, o1 = out[..., 0::2].float(), out[..., 1::2].float()
        cf, sf = cos[:, None, :].float(), sin[:, None, :].float()
        return torch.stack([o0 * cf + o1 * sf, -o0 * sf + o1 * cf], -1).flatten(-2).to(out.dtype)
    d2 = out.shape[-1] // 2; d4 = out.shape[-1] // 4
    o0, o1 = out[..., d2::2].float(), out[..., d2 + 1::2].float()
    cf, sf = cos[:, None, d4:].float(), sin[:, None, d4:].float()
    rot = torch.stack([o0 * cf + o1 * sf, -o0 * sf + o1 * cf], -1).flatten(-2).to(out.dtype)
    return torch.cat([out[..., :d2], rot], -1)


@torch.library.custom_op('drafter::attend_rope', mutates_args=('kc', 'vc'))
def attend_rope(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, slots: torch.Tensor, used: torch.Tensor,
                cu: torch.Tensor, table: torch.Tensor, scale: float, fa: int, causal: bool, vrope: int = 0) -> torch.Tensor:
    q = rope_write_v(qkv, cos, sin, slots, kc, vc, vrope) if vrope > 0 else rope_write(qkv, cos, sin, slots, kc, vc)
    o = flash_attn_varlen_func(q, kc, vc, max_seqlen_q=q.shape[0], cu_seqlens_q=cu, max_seqlen_k=kc.shape[0] * kc.shape[1], seqused_k=used,
                               softmax_scale=scale, causal=causal, block_table=table, fa_version=fa)
    return unrotate_rope(o, cos, sin, vrope) if vrope > 0 else o


@attend_rope.register_fake
def _(qkv, cos, sin, kc, vc, slots, used, cu, table, scale, fa, causal, vrope=0):
    return qkv.new_empty(qkv.shape[0], qkv.shape[2], qkv.shape[3])


@torch.library.custom_op('drafter::attend_commit', mutates_args=('kc', 'vc'))
def attend_commit(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, slots: torch.Tensor, m: torch.Tensor, E: int,
                  used: torch.Tensor, cu: torch.Tensor, cs: torch.Tensor, table: torch.Tensor, scale: float, fa: int, vrope: int = 0) -> torch.Tensor:
    q = rope_write_rows_v(qkv, cos, sin, slots, kc, vc, m, E, vrope) if vrope > 0 else rope_write_rows(qkv, cos, sin, slots, kc, vc, m, E)
    oc = flash_attn_varlen_func(q[:E], kc, vc, max_seqlen_q=E, cu_seqlens_q=cu, max_seqlen_k=kc.shape[0] * kc.shape[1], seqused_k=used[:1], softmax_scale=scale, causal=True, block_table=table, fa_version=fa)
    os_ = flash_attn_varlen_func(q[E:], kc, vc, max_seqlen_q=q.shape[0] - E, cu_seqlens_q=cs, max_seqlen_k=kc.shape[0] * kc.shape[1], seqused_k=used[1:], softmax_scale=scale, causal=False, block_table=table, fa_version=fa)
    return cat_unrotate_commit(oc, os_, cos, sin, vrope)


@attend_commit.register_fake
def _(qkv, cos, sin, kc, vc, slots, m, E, used, cu, cs, table, scale, fa, vrope=0):
    return qkv.new_empty(qkv.shape[0], qkv.shape[2], qkv.shape[3])


@torch.library.custom_op('drafter::attend_cache', mutates_args=())
def attend_cache(q: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, used: torch.Tensor, cu: torch.Tensor, table: torch.Tensor, scale: float,
                 fa: int) -> tuple[torch.Tensor, torch.Tensor]:
 # q (positions, heads, width) attends to all of the first `used` keys of the paged cache (read only); returns the
 # output and the log-sum-exp of the scores (heads, positions)
    o, lse = flash_attn_varlen_func(q, kc, vc, max_seqlen_q=q.shape[0], cu_seqlens_q=cu, max_seqlen_k=kc.shape[0] * kc.shape[1], seqused_k=used,
                                    softmax_scale=scale, causal=False, block_table=table, fa_version=fa, return_softmax_lse=True)
    return o, lse


@attend_cache.register_fake
def _(q, kc, vc, used, cu, table, scale, fa):
    return torch.empty_like(q), q.new_empty(q.shape[1], q.shape[0], dtype=torch.float32)


@torch.library.custom_op('drafter::attend_rows_fused', mutates_args=())
def attend_rows_fused(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, seen: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor,
                      used: torch.Tensor, cu: torch.Tensor, table: torch.Tensor, scale: float, fa: int, vrope: int = 0, c_rows: int = 0) -> torch.Tensor:
    B, K, _, H, D = qkv.shape
    qr = rotate_rows_q(qkv, cos, sin, H, D)
    o1, l1 = flash_attn_varlen_func(qr, kc, vc, max_seqlen_q=B * K, cu_seqlens_q=cu, max_seqlen_k=kc.shape[0] * kc.shape[1],
                                    seqused_k=used, softmax_scale=scale, causal=False, block_table=table, fa_version=fa, return_softmax_lse=True)
    return rows_self_merge(qkv, cos, sin, o1, l1, seen, scale, vrope=vrope, c_rows=c_rows)


@attend_rows_fused.register_fake
def _(qkv, cos, sin, seen, kc, vc, used, cu, table, scale, fa, vrope=0, c_rows=0):
    return qkv.new_empty(qkv.shape[0], qkv.shape[1], qkv.shape[3] * qkv.shape[4])


@torch.library.custom_op('drafter::attend_rows_hollowed', mutates_args=())
def attend_rows_hollowed(qkv: torch.Tensor, lkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, masked: torch.Tensor,
                         kc: torch.Tensor, vc: torch.Tensor, used: torch.Tensor, cu: torch.Tensor, table: torch.Tensor,
                         scale: float, fa: int, vrope: int = 0, c_rows: int = 0) -> torch.Tensor:
    B, K, _, H, D = qkv.shape
    qr = rotate_rows_q(qkv, cos, sin, H, D)
    o1, l1 = flash_attn_varlen_func(qr, kc, vc, max_seqlen_q=B * K, cu_seqlens_q=cu, max_seqlen_k=kc.shape[0] * kc.shape[1],
                                    seqused_k=used, softmax_scale=scale, causal=False, block_table=table, fa_version=fa, return_softmax_lse=True)
    return rows_hollowed_merge(qkv, lkv, cos, sin, o1, l1, masked, scale, vrope=vrope, c_rows=c_rows)


@attend_rows_hollowed.register_fake
def _(qkv, lkv, cos, sin, masked, kc, vc, used, cu, table, scale, fa, vrope=0, c_rows=0):
    return qkv.new_empty(qkv.shape[0], qkv.shape[1], qkv.shape[3] * qkv.shape[4])


@torch.library.custom_op('drafter::attend_rows_strict_hollowed', mutates_args=())
def attend_rows_strict_hollowed(qkv: torch.Tensor, lkv: torch.Tensor, lprior: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                                masked: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, used: torch.Tensor, cu: torch.Tensor,
                                table: torch.Tensor, scale: float, fa: int, vrope: int = 0, c_rows: int = 0) -> torch.Tensor:
    B, K, _, H, D = qkv.shape
    qr = rotate_rows_q(qkv, cos, sin, H, D)
    o1, l1 = flash_attn_varlen_func(qr, kc, vc, max_seqlen_q=B * K, cu_seqlens_q=cu, max_seqlen_k=kc.shape[0] * kc.shape[1],
                                    seqused_k=used, softmax_scale=scale, causal=False, block_table=table, fa_version=fa, return_softmax_lse=True)
    return rows_hollowed_merge(qkv, lkv, cos, sin, o1, l1, masked, scale, vrope=vrope, c_rows=c_rows, lprior=lprior, strict_hollow=1)


@attend_rows_strict_hollowed.register_fake
def _(qkv, lkv, lprior, cos, sin, masked, kc, vc, used, cu, table, scale, fa, vrope=0, c_rows=0):
    return qkv.new_empty(qkv.shape[0], qkv.shape[1], qkv.shape[3] * qkv.shape[4])


@torch.library.custom_op('drafter::attend_rope_gqa', mutates_args=('kc', 'vc'))
def attend_rope_gqa(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, slots: torch.Tensor, used: torch.Tensor,
                    cu: torch.Tensor, table: torch.Tensor, scale: float, fa: int, causal: bool, hq: int, hkv: int, vrope: int = 0) -> torch.Tensor:
    q = rope_write_gqa_v(qkv, cos, sin, slots, kc, vc, hq, hkv, vrope)
    return flash_attn_varlen_func(q, kc, vc, max_seqlen_q=q.shape[0], cu_seqlens_q=cu, max_seqlen_k=kc.shape[0] * kc.shape[1], seqused_k=used,
                                  softmax_scale=scale, causal=causal, block_table=table, fa_version=fa)


@attend_rope_gqa.register_fake
def _(qkv, cos, sin, kc, vc, slots, used, cu, table, scale, fa, causal, hq, hkv, vrope=0):
    return qkv.new_empty(qkv.shape[0], hq, kc.shape[-1])


@torch.library.custom_op('drafter::attend_commit_gqa', mutates_args=('kc', 'vc'))
def attend_commit_gqa(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, slots: torch.Tensor, m: torch.Tensor, E: int,
                      used: torch.Tensor, cu: torch.Tensor, cs: torch.Tensor, table: torch.Tensor, scale: float, fa: int, hq: int, hkv: int, vrope: int = 0) -> torch.Tensor:
    q = rope_write_rows_gqa_v(qkv, cos, sin, slots, kc, vc, m, E, hq, hkv, vrope)
    oc = flash_attn_varlen_func(q[:E], kc, vc, max_seqlen_q=E, cu_seqlens_q=cu, max_seqlen_k=kc.shape[0] * kc.shape[1], seqused_k=used[:1], softmax_scale=scale, causal=True, block_table=table, fa_version=fa)
    os_ = flash_attn_varlen_func(q[E:], kc, vc, max_seqlen_q=q.shape[0] - E, cu_seqlens_q=cs, max_seqlen_k=kc.shape[0] * kc.shape[1], seqused_k=used[1:], softmax_scale=scale, causal=False, block_table=table, fa_version=fa)
    return torch.cat([oc, os_])


@attend_commit_gqa.register_fake
def _(qkv, cos, sin, kc, vc, slots, m, E, used, cu, cs, table, scale, fa, hq, hkv, vrope=0):
    return qkv.new_empty(qkv.shape[0], hq, kc.shape[-1])


@torch.library.custom_op('drafter::attend_rows_fused_gqa', mutates_args=())
def attend_rows_fused_gqa(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, seen: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor,
                          used: torch.Tensor, cu: torch.Tensor, table: torch.Tensor, scale: float, fa: int, hq: int, hkv: int, hd: int, vrope: int = 0, c_rows: int = 0) -> torch.Tensor:
    B, K, _ = qkv.shape
    q = qkv[:, :, :hq * hd].view(B, K, hq, hd)
    q0, q1 = q[..., 0::2].float(), q[..., 1::2].float()
    cf, sf = cos[None, :, None, :].float(), sin[None, :, None, :].float()
    qr = torch.stack([q0 * cf - q1 * sf, q0 * sf + q1 * cf], -1).flatten(-2).to(qkv.dtype).reshape(B * K, hq, hd)
    o1, l1 = flash_attn_varlen_func(qr, kc, vc, max_seqlen_q=B * K, cu_seqlens_q=cu, max_seqlen_k=kc.shape[0] * kc.shape[1],
                                    seqused_k=used, softmax_scale=scale, causal=False, block_table=table, fa_version=fa, return_softmax_lse=True)
    return rows_self_merge_gqa(qkv, cos, sin, o1, l1, seen, scale, hq, hkv, hd, vrope=vrope, c_rows=c_rows)


@attend_rows_fused_gqa.register_fake
def _(qkv, cos, sin, seen, kc, vc, used, cu, table, scale, fa, hq, hkv, hd, vrope=0, c_rows=0):
    return qkv.new_empty(qkv.shape[0], qkv.shape[1], hq * hd)


class Steps(torch.nn.Module):
    def __init__(self, w, cache_tokens, block_tokens, dtype):
        super().__init__(); M = w.M; self.w = w; h = M['heads']; kvh = M['kv_heads'] if 'kv_heads' in M else h; d = M['width'] // h; dev = w.emb.weight.device
        self.hq, self.hkv, self.hd = h, kvh, d
        self.k = torch.zeros(M['layers'], -(-cache_tokens // block_tokens), block_tokens, kvh, d, dtype=dtype, device=dev); self.v = torch.zeros_like(self.k)
 # the committed tokens and the trunk's final states at their positions: what the context pointer of a context
 # drafter (ContextDrafter) points into
        self.ids = torch.zeros(cache_tokens, dtype=torch.long, device=dev); self.keys = torch.zeros(cache_tokens, M['width'], dtype=dtype, device=dev)
        if getattr(w, 'has_island_pointer', False):
            self.isl_keys = torch.zeros(cache_tokens, w.isl_heads * w.ptr_dim, dtype=dtype, device=dev)
        self.span = cache_tokens   # the committed positions the pointer reads (a captured step is fixed to one span >= the committed count)
        self.d0 = torch.zeros(w.emb.weight.shape[0], device=dev)   # the trunk's next-token distribution after the last extend
        self.table = torch.arange(self.k.shape[1], dtype=torch.int32, device=dev)[None]; self.fa = get_flash_attn_version(head_size=d); self.scale = d ** -0.5
        self._pq_gate_w = torch.cat([w.pq.weight, w.gate.weight], dim=0).to(dtype).contiguous() if (w.context_pointer and not getattr(w, 'use_mh_ptr', False) and not getattr(w, 'has_island_pointer', False) and not getattr(w, 'has_displaced_pointer', False)) else None

    def block(self, blk, x, i, pos, used, causal=True):
 # one block over positions pos (x: (1, E, width)) with the cache of trunk block i (rope_attend)
        return self.w.block_step(blk, i, x, self.rope_attend(pos, used, causal))

    def _vmode(self):
        return int(getattr(self.w, 'vrope_mode', int(getattr(self.w, 'value_rope', False))))

    def rope_attend(self, pos, used, causal):
        E = pos.shape[0]; cu = torch.stack([torch.zeros_like(used), used.new_full((), E)]); c, s = self.rotation(pos); vr = self._vmode()
        if self.hq != self.hkv:
            return lambda j, qkv: _unrotate_out(attend_rope_gqa(qkv[0], c, s, self.k[j], self.v[j], pos, used.view(1), cu, self.table, self.scale, self.fa, causal, self.hq, self.hkv, vr), c, s, vr).view(1, E, -1)
        return lambda j, qkv: attend_rope(qkv[0].view(E, 3, self.w.M['heads'], -1), c, s, self.k[j], self.v[j], pos, used.view(1), cu, self.table, self.scale, self.fa, causal, vr).view(1, E, -1)

    def rotation(self, pos):
 # cos and sin (positions, head width / 2) of the rotary rotation at pos in the cache's dtype (model/drafter rotary)
        d = self.k.shape[-1]; a = pos.to(torch.float32)[:, None] * self.w.M['rope_base'] ** (-torch.arange(0, d, 2, device=pos.device, dtype=torch.float32) / d)
        return a.cos().to(self.k.dtype), a.sin().to(self.k.dtype)

    def dist(self, h, upto):
 # next-token distributions (Q, vocab) of predicting states h (Q, width): the vocabulary readout, or for a context
 # drafter the mixture with its pointer into the committed positions < upto (self.keys holds pre-projected pk(hs))
        if not self.w.context_pointer: return self.w.readout(h).float().softmax(-1)
        return self.w.mixed_projected(h, self.keys[:self.span], self.ids[:self.span], (torch.arange(self.span, device=h.device) < upto)[None].expand(h.shape[0], -1))

    def slot_dist(self, h, upto, K, anchor_mask=None, anc_tokens=None, anc_conf=None):
        if not self.w.context_pointer: return self.w.readout(h).float().softmax(-1)
        vis = (torch.arange(self.span, device=h.device) < upto)[None].expand(h.shape[0], -1)
        if getattr(self.w, 'has_island_pointer', False):
            lags = self.w.slot_lags(K, h.device, None)
            isl_info = (K, anchor_mask, anc_tokens, anc_conf) if (anchor_mask is not None and anc_tokens is not None and anc_conf is not None) else None
            return self.w.mixed_projected(h, self.keys[:self.span], self.ids[:self.span], vis, lags=lags, pkeys_isl=self.isl_keys[:self.span], isl_info=isl_info, upto=upto)
        if getattr(self.w, 'has_displaced_pointer', False):
            lags = self.w.slot_lags(K, h.device, anchor_mask)
            return self.w.mixed_projected(h, self.keys[:self.span], self.ids[:self.span], vis, lags=lags, upto=upto)
        return self.w.mixed_projected(h, self.keys[:self.span], self.ids[:self.span], vis)

    def slot_dist_max(self, h_b, upto, K, anchor_mask=None, anc_tokens=None, anc_conf=None, chunk_b=4):
        B = h_b.shape[0]
        if not self.w.context_pointer:
            return self.w.readout(h_b).float().softmax(-1).max(-1)
        vis = (torch.arange(self.span, device=h_b.device) < upto)[None].expand(K, -1)
        if getattr(self.w, 'has_island_pointer', False):
            lags = self.w.slot_lags(K, h_b.device, None)
            isl_info = (K, anchor_mask, anc_tokens, anc_conf) if (anchor_mask is not None and anc_tokens is not None and anc_conf is not None) else None
            return self.w.mixed_projected_max(h_b, self.keys[:self.span], self.ids[:self.span], vis, lags=lags, pkeys_isl_b=self.isl_keys[:self.span], isl_info=isl_info, chunk_b=chunk_b, upto=upto)
        if getattr(self.w, 'has_displaced_pointer', False):
            lags = self.w.slot_lags(K, h_b.device, anchor_mask)
            return self.w.mixed_projected_max(h_b, self.keys[:self.span][None].expand(B, -1, -1), self.ids[:self.span][None].expand(B, -1), vis, lags=lags, chunk_b=chunk_b, upto=upto)
        return self.slot_dist(h_b.flatten(0, 1), upto, K).view(B, K, -1).max(-1)

    def causal_next_dist(self, h, upto):
        if not self.w.context_pointer: return self.w.readout(h).float().softmax(-1)
        vis = (torch.arange(self.span, device=h.device) < upto)[None].expand(h.shape[0], -1)
        if getattr(self.w, 'has_displaced_pointer', False):
            lags = self.w.causal_next_lags(h.shape[0], h.device)
            return self.w.mixed_projected(h, self.keys[:self.span], self.ids[:self.span], vis, lags=lags, upto=upto)
        return self.w.mixed_projected(h, self.keys[:self.span], self.ids[:self.span], vis)

    def extend(self, n, ids, m):
 # ids: (E,) tokens at n ... n + E - 1, the first m valid; returns the trunk's two most probable tokens at n + m
        w = self.w; E = ids.shape[0]; pos = n + torch.arange(E, device=ids.device); used = (n + E).to(torch.int32); x = w.emb(ids)[None]
        hs = w.norm(w.run_stack(w.blocks, 0, x, self.rope_attend(pos, used, True))[0]); self.ids.index_copy_(0, pos, ids)
        pk_hs = w.pk(hs) if w.context_pointer else hs
        self.keys.index_copy_(0, pos, pk_hs.to(self.keys.dtype))
        if getattr(w, 'has_island_pointer', False):
            self.isl_keys.index_copy_(0, pos, w.pk_isl(hs).to(self.isl_keys.dtype))
        self.d0.copy_(self.dist(hs.index_select(0, (m - 1).view(1)), n + m)[0]); return self.d0.topk(2).indices   # d0: the trunk's distribution there

    COMMITTING = ('infill_fused_tree', 'infill_fused_two_sided_tree', 'path_rows_tree', 'deep_rows_tree', 'two_sided_rows_tree', 'deep_two_sided_tree', 'deep_causal_tree', 'causal_two_sided_tree', 'speculative_infill_tree', 'hollowed_infill_tree', 'calibrated_jacobi_infill_tree', 'coupled_infill_tree', 'interval_infill_tree', 'horizon_infill_tree', 'fast_horizon_infill_tree', 'frontier_horizon_tree', 'fast_frontier_horizon_tree', 'displaced_onesided_tree', 'island_infill_tree', 'fast_island_infill_tree', 'lagged_causal_tree', 'head_beam_tree', 'path_tree', 'rewrite_levels_tree', 'lattice_tree', 'row_lattice_tree')   # steps whose own trunk pass writes the committed tokens (arguments n, ids, m, guess, P, B)

 # forms whose drafter commits the window after the step that drafts from it (Steps.commit_trunk, beside the verification)
    LAGGED = ('lagged_causal_tree',)

 # forms whose drafts are one chain (no branches): the only ones a target with linear-attention layers can verify, as their
 # state follows one sequence of tokens
    CHAINS = ('path_tree',)

    def commit_then(self, step, n, ids, m, guess, P, B):
 # the committed tokens ids (E,) at n ... (the first m valid) and the step Steps.<step> in one captured graph: a step
 # of COMMITTING takes them into its own trunk pass, any other runs after extend from the trunk's token there
        if step in self.COMMITTING: return getattr(self, step)(n, ids, m, guess, P, B)
        return getattr(self, step)(n + m, self.extend(n, ids, m)[:1], guess, P, B)

    def commit_block(self, n, ids, m, K):
 # for a drafter whose block path passes through the trunk's own blocks (path_stack: the trunk blocks from block 0): the
 # committed tokens ids (E,) at n ... (the first m valid) and K masked slots at n + m ... in one pass of all blocks.
        w = self.w; hs = self.block_pass(n, ids, m, w.slot_inputs(torch.zeros(1, K, dtype=torch.long, device=ids.device), torch.ones(1, K, dtype=torch.bool, device=ids.device))[0], w.path_stack())
        pos = n + torch.arange(ids.shape[0], device=ids.device); E = ids.shape[0]; c = n + m
        self.ids.index_copy_(0, pos, ids)
        pk_hs = w.pk(hs[:E]) if w.context_pointer else hs[:E]
        self.keys.index_copy_(0, pos, pk_hs.to(self.keys.dtype))
        if getattr(w, 'has_island_pointer', False):
            self.isl_keys.index_copy_(0, pos, w.pk_isl(hs[:E]).to(self.isl_keys.dtype))
        return hs[E:], self.dist(hs[E:], c)

    def block_pass(self, n, ids, m, xs, stack):
        w = self.w; blocks, norm, b0 = stack; E = ids.shape[0]; K = xs.shape[0]; dev = ids.device; c = n + m
        pos = torch.cat([n + torch.arange(E, device=dev), c + torch.arange(K, device=dev)]); cos, sin = self.rotation(pos); vr = self._vmode()
        used = torch.stack([n + E, c + K]).to(torch.int32); cu = torch.arange(2, dtype=torch.int32, device=dev) * E; cs = torch.arange(2, dtype=torch.int32, device=dev) * K
        def attend(j, qkv):
            if self.hq != self.hkv:
                raw = attend_commit_gqa(qkv[0], cos, sin, self.k[j], self.v[j], pos, m, E, used, cu, cs, self.table, self.scale, self.fa, self.hq, self.hkv, vr)
                return _unrotate_out(raw, cos, sin, vr).view(1, E + K, -1)
            return attend_commit(qkv[0].view(E + K, 3, w.M['heads'], -1), cos, sin, self.k[j], self.v[j], pos, m, E, used, cu, cs, self.table, self.scale, self.fa, vr).view(1, E + K, -1)
        return norm(w.run_stack(blocks, b0, torch.cat([w.emb(ids), xs])[None], attend)[0])

    def chain(self, n, g0, K):
 # the drafter's greedy chain of K tokens after the committed position n - 1, starting with the trunk's token g0 (1,)
        w = self.w; blocks, norm, b0 = w.slot_stack(); out = [g0]
        for j in range(K - 1):
            q = (n + j).view(1); used = (n + j + 1).to(torch.int32); x = w.head_in(w.emb(out[-1]))[None]
            for i, blk in enumerate(blocks): x = self.block(blk, x, b0 + i, q, used)
            out.append(w.readout(norm(x[0])).argmax(-1))
        return torch.cat(out)

    def passes(self, n, g0, guess, P):
 # guess: (K - 1,) tokens for positions n + 1 ...; P parallel passes; returns the K tokens after the last pass, and
 # for the positions after the first, the head's second token and its probability of the first (from the last pass)
        w = self.w; blocks, norm, b0 = w.slot_stack(); K = guess.shape[0] + 1; q = n + torch.arange(K, device=g0.device); used = (n + K).to(torch.int32); y = guess
        for r in range(P):
            x = w.head_in(w.emb(torch.cat([g0, y])))[None]
            for i, blk in enumerate(blocks): x = self.block(blk, x, b0 + i, q, used)
            lp = self.dist(norm(x[0, :-1]), n); top = lp.topk(2, -1); y = top.indices[:, 0]
        return torch.cat([g0, y]), top.indices[:, 1], top.values[:, 0]

    def block_passes(self, n, g0, guess, P):
 # the block drafter (BlockDrafter): the trunk's token g0 at n, then the slots n + 1 ... n + K - 1 (K - 1 = the
 # length of guess, which this drafter does not read) masked and fixed by P passes, the most confident unknown slots
 # first; every slot attends to the trunk's keys before n and to the whole block. Returns the K tokens, and for the
 # positions after the first the head's second token and its probability of the first (as `passes`), and the pass
 # that fixed each slot (the first -1)
        w = self.w; blocks, norm, b0 = w.slot_stack(); K = guess.shape[0] + 1; dev = g0.device; q = n + torch.arange(K, device=dev); used = (n + K).to(torch.int32)
        y = torch.cat([g0, torch.zeros_like(guess)]); masked = torch.ones(K, dtype=torch.bool, device=dev); masked[0] = False
        first = torch.zeros(K - 1, device=dev); second = torch.zeros(K - 1, dtype=torch.long, device=dev); order = torch.full((K,), -1, dtype=torch.long, device=dev)
        for t in range(P):
            x = w.head_in(torch.where(masked[:, None], w.mask.to(w.emb.weight.dtype), w.emb(y)))[None]
            for i, blk in enumerate(blocks): x = self.block(blk, x, b0 + i, q, used, causal=False)
            top = self.dist(norm(x[0]), n).topk(2, -1); k = -(-(K - 1) * (t + 1) // P) - -(-(K - 1) * t // P)
            fix = torch.zeros_like(masked).scatter_(0, top.values[:, 0].masked_fill(~masked, -1.0).topk(k).indices, True) & masked
            y = torch.where(fix, top.indices[:, 0], y); first = torch.where(fix[1:], top.values[1:, 0], first); second = torch.where(fix[1:], top.indices[1:, 1], second); masked = masked & ~fix; order = torch.where(fix, t, order)
        return y, second, first, order

    def block_rows(self, n, rows, masked):
 # the block head over B blocks at once (rows, masked: (B, K)) after the committed position n - 1 (head_rows of the
 # rows' slot inputs, every slot of a row seeing every other). Returns the slot states (B, K, width)
        return self.head_rows(n, self.w.slot_inputs(rows, masked), torch.ones(rows.shape[1], rows.shape[1], dtype=torch.bool, device=rows.device))

    def head_rows(self, n, x, seen):
 # the head over B rows of slot inputs x (B, K, width) after the committed position n - 1, each slot of a row
 # attending to the trunk's keys before n and to the slots of its row that seen (K, K) allows it (all of them, or
 # those at or before it: the head's causal mode); the cache is only read. The two parts are exact pieces of one
 # softmax: flash attention of all B * K slots over the n cached keys (with its log-sum-exp) and the row's own keys,
 # merged by their log-sum-exps. Returns the slot states (B, K, width)
        return self.head_rows_at(n, x, n + torch.arange(x.shape[1], device=x.device), seen)

    def head_rows_at(self, n, x, pos, seen):
 # head_rows with every slot's position given: pos (K,) or (B, K)
        blocks, norm, b0 = self.w.slot_stack(); return norm(self.rows_blocks(n, x, pos, seen, blocks, b0))

    def rows_blocks(self, n, x, pos, seen, blocks, b0):
        B, K = x.shape[:2]; dev = x.device; used = n.to(torch.int32).view(1); vr = self._vmode()
        cu = torch.arange(2, dtype=torch.int32, device=dev) * (B * K)
        if pos.ndim == 1:
            cos, sin = self.rotation(pos); H = self.w.M['heads']
            if self.hq != self.hkv:
                return self.w.run_stack(blocks, b0, x, lambda j, qkv: attend_rows_fused_gqa(qkv, cos, sin, seen, self.k[j], self.v[j], used, cu, self.table, self.scale, self.fa, self.hq, self.hkv, self.hd, vr))
            return self.w.run_stack(blocks, b0, x, lambda j, qkv: attend_rows_fused(qkv.view(B, K, 3, H, -1), cos, sin, seen, self.k[j], self.v[j], used, cu, self.table, self.scale, self.fa, vr))

        def attend(j, qkv):
            q, k, v = qkv.view(B, K, 3, self.w.M['heads'], -1).permute(2, 0, 3, 1, 4); q, k = rotary(q, pos, self.w.M['rope_base']), rotary(k, pos, self.w.M['rope_base']); h, d = q.shape[1], q.shape[3]
            o1, l1 = attend_cache(q.permute(0, 2, 1, 3).reshape(B * K, h, d).contiguous(), self.k[j], self.v[j], used, cu, self.table, self.scale, self.fa)
            o1 = o1.view(B, K, h, d).transpose(1, 2).float(); l1 = l1.view(h, B, K).transpose(0, 1)
            s2 = ((q @ k.transpose(-1, -2)).float() * self.scale).masked_fill(~seen, -float('inf')); l2 = s2.logsumexp(-1); o2 = s2.softmax(-1) @ v.float()
            m = torch.maximum(l1, l2); a1 = (l1 - m).exp(); a2 = (l2 - m).exp()
            return ((o1 * a1[..., None] + o2 * a2[..., None]) / (a1 + a2)[..., None]).to(q.dtype).transpose(1, 2).reshape(B, K, -1)
        return self.w.run_stack(blocks, b0, x, attend, pos)

    def block_tree(self, n, g0, guess, P, B):
 # the block of block_passes and one level of B branch rows from it (branch_level under
 # every slot's left-only distribution (the first slot's the trunk's, kept by extend). Returns the paths (1 + B, K),
 # every slot's reach probability (1 + B, K) and each path's first own slot (1 + B,)
        y, q, _ = self.left_only(n, g0, guess, P); K = y.shape[0]; z = torch.zeros(1, dtype=torch.long, device=y.device)
        v = q.gather(1, y[:, None])[:, 0].cumprod(0)[None]; r1, v1, _, a1 = self.branch_level(n, y[None], v, q[None], torch.ones_like(v, dtype=torch.bool), B, partial(self.block_rows, n))
        return torch.cat([y[None], r1]), torch.cat([v, v1]), torch.cat([z, a1])

    def fork_rows(self, n, g0, guess, P, B):
 # fork-conditioned span filling. B = (rows, fork slots U, candidates C). One run of the block (the
 # trunk's token g0 at n, every later slot masked) gives every slot's distribution (the first slot's the trunk's);
 # the U slots of highest probability of being the first wrong one (the drafter's fork_scores) are the forks, each with its C most probable tokens; the `rows` assignments of candidates to the
 # forks of highest joint probability each make a row with the forks (and g0 where slot 0 is no fork) given and every
 # other slot masked, filled by one more run given them on both sides. Returns the rows (rows, K), every slot's reach
 # probability, and each row's first own slot (its longest common prefix with an earlier row)
        R, U, Cn = B; w = self.w; blocks, norm, b0 = w.slot_stack(); K = guess.shape[0] + 1; dev = g0.device; ar = torch.arange(K, device=dev)
        pos = n + ar; used = (n + K).to(torch.int32); masked = ar > 0; y = torch.cat([g0, torch.zeros_like(guess)]); x = w.slot_inputs(y[None], masked[None])
        for i, blk in enumerate(blocks): x = self.block(blk, x, b0 + i, pos, used, causal=False)
        hs = norm(x[0]); q = torch.cat([self.d0[None], self.dist(hs[1:], n)]); top = q.topk(Cn, -1)
        f = w.fork_scores(hs, top.values[:, 0]).topk(U).indices.sort().values
        grid = torch.stack(torch.meshgrid(*[torch.arange(Cn, device=dev)] * U, indexing='ij'), -1).view(-1, U)
        a = grid[top.values[f].log()[torch.arange(U, device=dev)[None], grid].sum(-1).topk(R).indices]
        rows = y[None].repeat(R, 1); rows[:, f] = top.indices[f][torch.arange(U, device=dev)[None], a]
        given = torch.zeros(R, K, dtype=torch.bool, device=dev); given[:, f] = True; given[:, 0] = True
        qf = self.dist(self.block_rows(n, rows, ~given).flatten(0, 1), n).view(R, K, -1); fill = torch.where(given, rows, qf.argmax(-1))
        pv = torch.where(given, q.gather(1, fill.T).T, qf.gather(2, fill[..., None])[..., 0])
        lcp = (fill[:, None, :] == fill[None, :, :]).long().cumprod(-1).sum(-1); earlier = torch.arange(R, device=dev)[None, :] < torch.arange(R, device=dev)[:, None]
        return fill, pv.cumprod(1), torch.where(earlier, lcp, torch.zeros_like(lcp)).max(-1).values.clamp(max=K - 1)

    def infill_rows(self, n, g0, guess, P, B):
 # Speculative Infilling with the Infilling Drafter: the block's run through the trunk as in fork_rows
 # gives every slot's distribution and deep state; the forks and the rows of candidate assignments as in fork_rows;
 # every row is filled by the drafter's infilling blocks from the deep states and the row's given tokens (no second
 # run of the trunk, no context cache). Returns the rows, every slot's reach probability and each row's first own slot
        R, U, Cn = B; w = self.w; blocks, norm, b0 = w.slot_stack(); K = guess.shape[0] + 1; dev = g0.device; ar = torch.arange(K, device=dev)
        pos = n + ar; used = (n + K).to(torch.int32); masked = ar > 0; y = torch.cat([g0, torch.zeros_like(guess)]); x = w.slot_inputs(y[None], masked[None])
        for i, blk in enumerate(blocks): x = self.block(blk, x, b0 + i, pos, used, causal=False)
        hs = norm(x[0]); q = torch.cat([self.d0[None], self.dist(hs[1:], n)]); top = q.topk(Cn, -1)
        f = w.fork_scores(hs, top.values[:, 0]).topk(U).indices.sort().values
        grid = torch.stack(torch.meshgrid(*[torch.arange(Cn, device=dev)] * U, indexing='ij'), -1).view(-1, U)
        a = grid[top.values[f].log()[torch.arange(U, device=dev)[None], grid].sum(-1).topk(R).indices]
        rows = y[None].repeat(R, 1); rows[:, f] = top.indices[f][torch.arange(U, device=dev)[None], a]
        given = torch.zeros(R, K, dtype=torch.bool, device=dev); given[:, f] = True; given[:, 0] = True
        qf = self.dist(w.infill_states(hs[None].expand(R, -1, -1), rows, given).flatten(0, 1), n).view(R, K, -1); fill = torch.where(given, rows, qf.argmax(-1))
        pv = torch.where(given, q.gather(1, fill.T).T, qf.gather(2, fill[..., None])[..., 0])
        lcp = (fill[:, None, :] == fill[None, :, :]).long().cumprod(-1).sum(-1); earlier = torch.arange(R, device=dev)[None, :] < torch.arange(R, device=dev)[:, None]
        return fill, pv.cumprod(1), torch.where(earlier, lcp, torch.zeros_like(lcp)).max(-1).values.clamp(max=K - 1)

    def infill_path(self, n, g0, guess):
 # the Infilling Drafter's block from one trunk run after the committed tokens (the trunk's token g0 at n, every later
 # slot masked): its tokens and the slots' final states, normed as in training
        w = self.w; blocks, norm, b0 = w.path_stack(); K = guess.shape[0] + 1; ar = torch.arange(K, device=g0.device)
        pos = n + ar; used = (n + K).to(torch.int32); y = torch.cat([g0, torch.zeros_like(guess)]); x = w.slot_inputs(y[None], (ar > 0)[None])
        for i, blk in enumerate(blocks): x = self.block(blk, x, b0 + i, pos, used, causal=False)
        deep = norm(x[0]); return torch.cat([g0, self.dist(deep[1:], n).argmax(-1)]), deep

    def infilled(self, deep):
 # the fill of rows by the infilling blocks from the block's deep states (K, width): states(rows, masked) (B, K, width)
        return lambda rows, masked: self.w.infill_states(deep[None].expand(rows.shape[0], -1, -1), rows, ~masked)

    def infill_tree(self, n, g0, guess, P, B):
 # Speculative Infilling: the block from one trunk run (infill_path); the
 # block-local infilling blocks give every slot's left-only distribution (the first slot's the trunk's), under which
 # the path's reach probabilities and the rows are taken, and fill the rows, in two levels exactly as the head's tree
        y, deep = self.infill_path(n, g0, guess); states = self.infilled(deep); q = self.left_dists(n, y, states, self.d0)
        return self.two_levels(n, y, q.gather(1, y[:, None])[:, 0].cumprod(0)[None], q, B, states)

    def infill_two_sided_tree(self, n, g0, guess, P, B):
 # infill_tree whose level 2 rows are given both candidates and filled on both sides (two_sided_levels
        y, deep = self.infill_path(n, g0, guess); states = self.infilled(deep)
        return self.two_sided_levels(n, y, self.left_dists(n, y, states, self.d0), B, states)

    def infill_fused_tree(self, n, ids, m, guess, P, B):
 # Speculative Infilling with the commit and the drafting in one trunk pass: the committed tokens'
 # last chunk and every slot of the block, all masked, through the trunk at once (commit_block); the slots'
 # distributions give the path, the infilling blocks on their deep states give every later slot's left-only
 # distribution (the first slot's is its own), under which the reach probabilities and the rows are taken, and fill
 # the rows, in two levels exactly as the head's tree
        deep, q = self.commit_block(n, ids, m, guess.shape[0] + 1); y = q.argmax(-1); c = n + m; states = self.infilled(deep); q = self.left_dists(c, y, states, q[0])
        return self.two_levels(c, y, q.gather(1, y[:, None])[:, 0].cumprod(0)[None], q, B, states)

    def infill_fused_two_sided_tree(self, n, ids, m, guess, P, B):
 # infill_fused_tree whose level 2 rows are given both candidates and filled on both sides (two_sided_levels)
        deep, q = self.commit_block(n, ids, m, guess.shape[0] + 1); y = q.argmax(-1); c = n + m; states = self.infilled(deep)
        return self.two_sided_levels(c, y, self.left_dists(c, y, states, q[0]), B, states)

    def marginal_tree(self, n, g0, guess, P, B):
 # the block of one run (the trunk's token g0 at n, every later slot masked) and one level of B branch rows chosen
 # under the run's own slot distributions (the first slot's the trunk's, kept by extend): two runs a step, no
 # left-only pass. Returns the paths (1 + B, K), every slot's reach probability and each path's
 # first own slot
        w = self.w; blocks, norm, b0 = w.slot_stack(); K = guess.shape[0] + 1; dev = g0.device; pos = n + torch.arange(K, device=dev); used = (n + K).to(torch.int32)
        masked = torch.arange(K, device=dev) > 0; y = torch.cat([g0, torch.zeros_like(guess)]); x = w.slot_inputs(y[None], masked[None])
        for i, blk in enumerate(blocks): x = self.block(blk, x, b0 + i, pos, used, causal=False)
        q = torch.cat([self.d0[None], self.dist(norm(x[0, 1:]), n)]); y = torch.where(masked, q.argmax(-1), y); z = torch.zeros(1, dtype=torch.long, device=dev)
        v = q.gather(1, y[:, None])[:, 0].cumprod(0)[None]; r1, v1, _, a1 = self.branch_level(n, y[None], v, q[None], torch.ones_like(v, dtype=torch.bool), B, partial(self.block_rows, n))
        return torch.cat([y[None], r1]), torch.cat([v, v1]), torch.cat([z, a1])

    def branch_tree(self, n, g0, guess, P, B):
 # block_tree with a second level of B branch rows from the rows of the first. Two levels: a path of
 # level 2 leaves a first child twice, the most runtime/tree_verify.py's mask holds. Returns the paths (1 + 2 B, K),
 # every slot's reach probability and each path's first own slot
        y, q, _ = self.left_only(n, g0, guess, P)
        return self.two_levels(n, y, q.gather(1, y[:, None])[:, 0].cumprod(0)[None], q, B, partial(self.block_rows, n))

    def _prepare_sparse_ctx(self, upto):
 # Pre-sort visible context token IDs once per step (shared across Level-1 & Level-2): maps duplicate token IDs to
 # contiguous segments so sparse pointer scatter_add_ runs on (Q, span) (~2 MB L2) instead of (Q, 32768) (~69 MB HBM).
        ids_s = self.ids[:self.span]
        vis = torch.arange(self.span, device=ids_s.device) < upto
        sentinel = self.w.emb.weight.shape[0]
        ids_masked = torch.where(vis, ids_s, sentinel)
        ids_sorted, order = torch.sort(ids_masked)
        is_vis_sorted = ids_sorted < sentinel
        is_new = torch.cat([is_vis_sorted[:1], is_vis_sorted[1:] & (ids_sorted[1:] != ids_sorted[:-1])])
        u_count = is_new.sum(dtype=torch.int32)
        seg = (is_new.cumsum(0) - 1).clamp(min=0)
        seg_safe = torch.where(is_vis_sorted, seg, self.span)
        uniq_ids = torch.zeros(self.span + 1, dtype=torch.int64, device=ids_s.device)
        uniq_ids.scatter_(0, seg_safe, ids_sorted)
        uniq_ids = uniq_ids[:self.span]
        inv_seg = torch.zeros(self.span, dtype=torch.int64, device=ids_s.device)
        inv_seg.scatter_(0, order, seg)
        return vis, inv_seg, uniq_ids, u_count

    def _dist_sparse_topk(self, h, ctx, top2: bool, active=None):
        vis, inv_seg, uniq_ids, u_count = ctx
        Q, W = h.shape
        logits = self.w.readout(h)
        pq_g = torch.nn.functional.linear(h, self._pq_gate_w)
        pq_h, g_raw = pq_g[:, :W], pq_g[:, W:]
        s = (pq_h @ self.keys[:self.span].T) * (W ** -0.5)
        any_vis = vis.any()
        g = torch.where(any_vis, torch.sigmoid(g_raw.float()), 0.0)
        p = torch.where(vis[None], s.float(), -1e30).softmax(-1) * g
        p_uniq = torch.zeros((Q, self.span), device=h.device, dtype=torch.float32)
        p_uniq.scatter_add_(1, inv_seg[None].expand(Q, -1), p)
        if top2:
            return sparse_mixed_top2(logits, p_uniq, uniq_ids, g.squeeze(-1), u_count, active)
        return sparse_mixed_top1(logits, p_uniq, uniq_ids, g.squeeze(-1), u_count, active)

    def two_levels(self, n, y, v, q, B, states):
 # Exact two-level branch tree using universal sparse-pointer mixed readout (shared fairly by Official TF & native
 # drafters): eliminates both 69 MB FP32 softmax+scatter_add_ allocations in HBM (100% mathematically bit-exact!).
        K = y.shape[0]; ar = torch.arange(K, device=y.device); z = torch.zeros(1, dtype=torch.long, device=y.device)
        alt = lambda d, p: torch.where(torch.arange(d.shape[-1], device=d.device) == p[..., None], 0.0, d).to(torch.bfloat16)
        use_sparse = (self._pq_gate_w is not None)
        sctx = self._prepare_sparse_ctx(n) if use_sparse else None

 # Level 1: from main path (1, K) -> B branch rows r1
        before1 = torch.cat([torch.ones_like(v[:, :1]), v[:, :-1]], 1)
        slot1 = (before1 * alt(q[None], y[None]).amax(-1).float()).flatten().topk(B).indices
        top1 = alt(q[slot1], y[slot1]).topk(B, -1)
        v_cand1 = (before1.flatten()[slot1][:, None] * top1.values.float()).flatten()
        pick1 = v_cand1.topk(B).indices
        at1 = slot1[pick1 // B] % K
        rows1 = y[None].expand(B, -1).clone()
        rows1.scatter_(1, at1[:, None], top1.indices.flatten()[pick1][:, None])
        later1 = ar[None] > at1[:, None]
        st1_flat = states(rows1, later1).flatten(0, 1)
        if use_sparse:
            p1_f, i1_f, p2_f = self._dist_sparse_topk(st1_flat, sctx, top2=True, active=later1.flatten())
        else:
            qf1_flat = self.dist(st1_flat, n)
            p1_f, i1_f, p2_f = row_top2(qf1_flat)
        p1, i1, p2 = p1_f.view(B, K), i1_f.view(B, K), p2_f.view(B, K)
        r1 = torch.where(later1, i1, rows1)
        of1 = torch.where(later1, p1, torch.ones_like(p1))
        v1 = torch.where(ar[None] < at1[:, None], v.expand(B, -1), v_cand1[pick1][:, None] * of1.cumprod(1))

 # Level 2: O(1) p2 selects top-B slots; readout ONLY those B=16 rows for top-B alternatives!
        before2 = torch.cat([torch.ones_like(v1[:, :1]), v1[:, :-1]], 1) * later1
        slot2 = (before2 * p2.to(torch.bfloat16).float()).flatten().topk(B).indices
        q_slot2 = self.dist(st1_flat[slot2], n) if use_sparse else qf1_flat[slot2]
        top2 = alt(q_slot2, r1.flatten()[slot2]).topk(B, -1)
        v_cand2 = (before2.flatten()[slot2][:, None] * top2.values.float()).flatten()
        pick2 = v_cand2.topk(B).indices
        r_idx2 = slot2[pick2 // B] // K
        at2 = slot2[pick2 // B] % K
        rows2 = r1[r_idx2].clone()
        rows2.scatter_(1, at2[:, None], top2.indices.flatten()[pick2][:, None])
        later2 = ar[None] > at2[:, None]
        st2_flat = states(rows2, later2).flatten(0, 1)
        if use_sparse:
            p2_1f, i2_1f = self._dist_sparse_topk(st2_flat, sctx, top2=False, active=later2.flatten())
        else:
            p2_1f, i2_1f = row_top1(self.dist(st2_flat, n))
        p2_1, i2_1 = p2_1f.view(B, K), i2_1f.view(B, K)
        r2 = torch.where(later2, i2_1, rows2)
        of2 = torch.where(later2, p2_1, torch.ones_like(p2_1))
        v2 = torch.where(ar[None] < at2[:, None], v1[r_idx2], v_cand2[pick2][:, None] * of2.cumprod(1))
        return torch.cat([y[None], r1, r2]), torch.cat([v, v1, v2]), torch.cat([z, at1, at2])

    def branch_level(self, n, paths, vals, dists, open_, B, states):
 # one level of B branch rows from the paths (R, K): vals (R, K) every slot's reach probability (the drafter's own
 # probability that the path is right up to and with the slot), dists (R, K, vocab) the slots' distributions, open_
 # (R, K) the slots a branch may leave at. The rows are the B (path, slot, token other than the path's) of highest
 # probability of reaching the slot right times the token's probability, each holding its path before the slot and
 # the token there, the later slots filled from states(rows, later) (B, K, width). Returns the rows (B, K), their
 # slots' reach probabilities (B, K), their fills' distributions (B, K, vocab) and their branch slots (B,)
 # The B best candidates lie in the B slots whose best candidate ranks highest (each of those slots holds one at least
 # that high, so a candidate below all of them is not among the B best): their tokens are ranked in those slots only
 #
        R, K = paths.shape; ar = torch.arange(K, device=paths.device); before = torch.cat([torch.ones_like(vals[:, :1]), vals[:, :-1]], 1) * open_
        alt = lambda d, p: torch.where(torch.arange(d.shape[-1], device=d.device) == p[..., None], 0.0, d).to(torch.bfloat16)   # a slot's distribution without its path token, ranked in bfloat16 (§821.96)
        slot = (before * alt(dists, paths).amax(-1).float()).flatten().topk(B).indices
        top = alt(dists.flatten(0, 1)[slot], paths.flatten()[slot]).topk(B, -1); v = (before.flatten()[slot][:, None] * top.values.float()).flatten(); pick = v.topk(B).indices
        r = slot[pick // B] // K; at = slot[pick // B] % K; rows = paths[r].clone(); rows.scatter_(1, at[:, None], top.indices.flatten()[pick][:, None]); later = ar[None] > at[:, None]
        qf = self.dist(states(rows, later).flatten(0, 1), n).view(B, K, -1); fill = torch.where(later, qf.argmax(-1), rows)
        of = torch.where(later, qf.gather(2, fill[..., None])[..., 0], torch.ones_like(later, dtype=qf.dtype))
        return fill, torch.where(ar[None] < at[:, None], vals[r], v[pick][:, None] * of.cumprod(1)), qf, at

    def path_rows_tree(self, n, ids, m, guess, P, B):
 # the block's path from one trunk run that also writes the committed tokens' last chunk (commit_block) and two levels
 # of rows from the head reading the context cache (block_rows): the path's reach probabilities and the rows under
 # the head's left-only distributions (the first slot's is the path run's own), exactly as the head's tree (review
 # §821.110). Returns the paths (1 + 2 B, K), every slot's reach probability and each path's first own slot
        _, q = self.commit_block(n, ids, m, guess.shape[0] + 1); y = q.argmax(-1); c = n + m; states = partial(self.block_rows, c); q = self.left_dists(c, y, states, q[0])
        return self.two_levels(c, y, q.gather(1, y[:, None])[:, 0].cumprod(0)[None], q, B, states)

    def deep_rows_tree(self, n, ids, m, guess, P, B):
 # path_rows_tree whose head starts every row slot from the path run's final state of that slot (DeepRowsDrafter
 # row_inputs. Returns the paths (1 + 2 B, K), every slot's reach probability and each path's first
 # own slot
        w = self.w; deep, q = self.commit_block(n, ids, m, guess.shape[0] + 1); y = q.argmax(-1); c = n + m
        everyone = torch.ones(y.shape[0], y.shape[0], dtype=torch.bool, device=y.device)
        states = lambda rows, later: self.head_rows(c, w.row_inputs(rows, later, deep[None].expand(rows.shape[0], -1, -1)), everyone); q = self.left_dists(c, y, states, q[0])
        return self.two_levels(c, y, q.gather(1, y[:, None])[:, 0].cumprod(0)[None], q, B, states)

    def two_sided_rows_tree(self, n, ids, m, guess, P, B):
 # Speculative Infilling on the path-and-rows drafter: the path from one trunk run that also commits,
 # every slot's left-only distribution from the head (the first slot's the path run's), level 1 as the head's tree
 # (rows given their path through their candidate), level 2 rows given both candidates: the parent's path through
 # its candidate and the new candidate, the span between them filled again on both sides and the slots after the new
 # candidate after it (infill_level). Returns the paths (1 + 2 B, K), every slot's reach probability and each path's
 # first own slot
        _, q = self.commit_block(n, ids, m, guess.shape[0] + 1); y = q.argmax(-1); c = n + m; states = partial(self.block_rows, c)
        return self.two_sided_levels(c, y, self.left_dists(c, y, states, q[0]), B, states)

    def two_sided_levels(self, n, y, q, B, states):
 # the path y (K,) with every slot's left-only distribution q (K, vocab): its reach probabilities under q, level 1
 # rows given their path through their candidate (branch_level), level 2 rows given both candidates and filled on
 # both sides (infill_level). Returns the paths (1 + 2 B, K), every slot's reach probability and each path's first
 # own slot
        z = torch.zeros(1, dtype=torch.long, device=y.device); v = q.gather(1, y[:, None])[:, 0].cumprod(0)[None]
        r1, v1, q1, a1 = self.branch_level(n, y[None], v, q[None], torch.ones_like(v, dtype=torch.bool), B, states)
        r2, v2, a2 = self.infill_level(n, r1, v1, q1, a1, B, states)
        return torch.cat([y[None], r1, r2]), torch.cat([v, v1, v2]), torch.cat([z, a1, a2])

    def infill_level(self, n, paths, vals, dists, at0, B, states):
        R, K = paths.shape; ar = torch.arange(K, device=paths.device); tiny = torch.finfo(torch.float32).tiny
        before = torch.cat([torch.ones_like(vals[:, :1]), vals[:, :-1]], 1) * (ar[None] > at0[:, None])
        alt = torch.where(torch.arange(dists.shape[-1], device=paths.device) == paths[..., None], 0.0, dists).to(torch.bfloat16)
        slot = (before * alt.amax(-1).float()).flatten().topk(B).indices
        top = alt.flatten(0, 1)[slot].topk(B, -1); v = (before.flatten()[slot][:, None] * top.values.float()).flatten()
        pv, pick = torch.where(v > 0, v, -1.0).topk(B); cell = slot[pick // B]; r = cell // K; at = cell % K; tok = top.indices.flatten()[pick]
        rows = paths[r].clone(); rows.scatter_(1, at[:, None], tok[:, None])
        masked = (ar[None] > at0[r][:, None]) & (ar[None] != at[:, None])
        fp, ft = self.dist(states(rows, masked).flatten(0, 1), n).max(-1)
        fp, ft = fp.view(B, K), ft.view(B, K)
        fill = torch.where(masked, ft, rows)
        first = (((fill != paths[r]) & (ar[None] > at0[r][:, None])) | (ar[None] == at[:, None])).to(torch.int8).argmax(-1).clamp(min=1)
        own = torch.where(masked, fp, torch.where(ar[None] == at[:, None], dists[r, at, tok][:, None], torch.ones_like(fp))).clamp(min=tiny)
        inter_or_at = (ar[None] >= first[:, None]) & (ar[None] <= at[:, None])
        lp_bridge = torch.where(inter_or_at, own.log(), torch.zeros_like(own)).sum(1)
        lp_after = torch.where(ar[None] > at[:, None], own.log(), torch.zeros_like(own)).cumsum(1)
        base = vals[r].gather(1, (first - 1)[:, None])[:, 0]
        v_bridge = base * lp_bridge.exp() * (pv > 0)
        v_raw = torch.where(ar[None] < first[:, None], vals[r], torch.where(ar[None] <= at[:, None], v_bridge[:, None], v_bridge[:, None] * lp_after.exp())) * (pv > 0)[:, None]
        return fill, torch.cummin(v_raw, dim=1).values, first

    def deep_two_sided_tree(self, n, ids, m, guess, P, B):
 # Speculative Infilling on the deep-rows drafter: the path from one trunk run that also commits, the
 # head starting every row slot from the path run's final state and reading the cache; every later slot's left-only
 # distribution from it, level 1 rows given their path through their candidate, level 2 rows given both candidates
 # and filled on both sides (two_sided_levels)
        w = self.w; deep, q = self.commit_block(n, ids, m, guess.shape[0] + 1); y = q.argmax(-1); c = n + m
        everyone = torch.ones(y.shape[0], y.shape[0], dtype=torch.bool, device=y.device)
        states = lambda rows, masked: self.head_rows(c, w.row_inputs(rows, masked, deep[None].expand(rows.shape[0], -1, -1)), everyone)
        return self.two_sided_levels(c, y, self.left_dists(c, y, states, q[0]), B, states)

    def deep_causal_tree(self, n, ids, m, guess, P, B):
 # the deep-rows tree with every later slot's left-only distribution from one causal pass of the head over the path
 # (DeepCausalRowsDrafter: the state at a slot, seeing the context and the path up to it, gives the
 # next slot's distribution, one row of K slots where the rows' form needs a row a slot; the rows as deep_rows_tree
        w = self.w; deep, q = self.commit_block(n, ids, m, guess.shape[0] + 1); y = q.argmax(-1); c = n + m; K = y.shape[0]; ar = torch.arange(K, device=y.device)
        everyone = torch.ones(K, K, dtype=torch.bool, device=y.device); states = lambda rows, later: self.head_rows(c, w.row_inputs(rows, later, deep[None].expand(rows.shape[0], -1, -1)), everyone)
        st = self.head_rows(c, w.row_inputs(y[None], torch.zeros_like(y[None], dtype=torch.bool), deep[None]), ar[None, :] <= ar[:, None])[0]
        q = torch.cat([q[:1], self.dist(st[:-1], c)])
        return self.two_levels(c, y, q.gather(1, y[:, None])[:, 0].cumprod(0)[None], q, B, states)

    def causal_two_sided_tree(self, n, ids, m, guess, P, B):
        w = self.w; deep, q = self.commit_block(n, ids, m, guess.shape[0] + 1); y = q.argmax(-1); c = n + m; K = y.shape[0]; ar = torch.arange(K, device=y.device)
        everyone = torch.ones(K, K, dtype=torch.bool, device=y.device); states = lambda rows, masked: self.head_rows(c, w.row_inputs(rows, masked, deep[None].expand(rows.shape[0], -1, -1)), everyone)
        st = self.head_rows(c, w.row_inputs(y[None], torch.zeros_like(y[None], dtype=torch.bool), deep[None]), ar[None, :] <= ar[:, None])[0]
        q = torch.cat([q[:1], self.dist(st[:-1], c)])
        return self.two_sided_levels(c, y, q, B, states)

    def infill_branch_level(self, n, paths, vals, dists, open_, draft_toks, draft_confs, deep, B):
        R, K = paths.shape; ar = torch.arange(K, device=paths.device)
        before = torch.cat([torch.ones_like(vals[:, :1]), vals[:, :-1]], 1) * open_
        alt = lambda d, p: torch.where(torch.arange(d.shape[-1], device=d.device) == p[..., None], 0.0, d).to(torch.bfloat16)
        slot = (before * alt(dists, paths).amax(-1).float()).flatten().topk(B).indices
        top = alt(dists.flatten(0, 1)[slot], paths.flatten()[slot]).topk(B, -1); v = (before.flatten()[slot][:, None] * top.values.float()).flatten(); pick = v.topk(B).indices
        r = slot[pick // B] // K; at = slot[pick // B] % K; rows = paths[r].clone(); rows.scatter_(1, at[:, None], top.indices.flatten()[pick][:, None])
        later = ar[None] > at[:, None]
        x_in = self.w.infill_row_inputs(rows, later, deep[None].expand(B, -1, -1), draft_toks[r], draft_confs[r])
        everyone = torch.ones(K, K, dtype=torch.bool, device=paths.device)
        qf = self.dist(self.head_rows(n, x_in, everyone).flatten(0, 1), n).view(B, K, -1)
        cf, tf = qf.max(-1)
        fill = torch.where(later, tf, rows)
        conf_out = torch.where(later, cf, torch.ones_like(cf))
        return fill, torch.where(ar[None] < at[:, None], vals[r], v[pick][:, None] * conf_out.cumprod(1)), qf, at, conf_out

    def speculative_infill_tree(self, n, ids, m, guess, P, B):
 # Train-inference consistent two-level Speculative Infilling (SpeculativeInfillLoss): 3 head passes (33 paths),
 # infilling slots > g from the verified left prefix and the parent draft's tentative right lookahead (y0/conf0, then r1/conf1).
        w = self.w; deep, q0 = self.commit_block(n, ids, m, guess.shape[0] + 1); conf0, y0 = q0.max(-1); c = n + m; K = y0.shape[0]; ar = torch.arange(K, device=y0.device)
        st = self.head_rows(c, w.row_inputs(y0[None], torch.zeros_like(y0[None], dtype=torch.bool), deep[None]), ar[None, :] <= ar[:, None])[0]
        q = torch.cat([q0[:1], self.dist(st[:-1], c)]); z = torch.zeros(1, dtype=torch.long, device=y0.device); v = q.gather(1, y0[:, None])[:, 0].cumprod(0)[None]
        r1, v1, q1, a1, conf1 = self.infill_branch_level(c, y0[None], v, q[None], torch.ones_like(v, dtype=torch.bool), y0[None], conf0[None], deep, B)
        r2, v2, _, a2, _ = self.infill_branch_level(c, r1, v1, q1, ar[None] > a1[:, None], r1, conf1, deep, B)
        return torch.cat([y0[None], r1, r2]), torch.cat([v, v1, v2]), torch.cat([z, a1, a2])

    def hollowed_head_rows(self, n, x, masked, draft_toks, draft_confs, parent_states, c_rows=0):
        w = self.w; blocks, norm, b0 = w.slot_stack()
        B, K = x.shape[:2]; dev = x.device; pos = n + torch.arange(K, device=dev)
        cos, sin = self.rotation(pos); used = n.to(torch.int32).view(1)
        cu = torch.arange(2, dtype=torch.int32, device=dev) * (B * K)
        H = w.M['heads']; vr = self._vmode()
        everyone = torch.ones(K, K, dtype=torch.bool, device=dev)
        if len(blocks) > 1:
            x = w.run_stack(blocks[:-1], b0, x, lambda j, qkv: attend_rows_fused(qkv.view(B, K, 3, H, -1), cos, sin, everyone, self.k[j], self.v[j], used, cu, self.table, self.scale, self.fa, vr, c_rows))
        lkv = w.lookahead_inputs(masked, draft_toks, draft_confs, parent_states).view(B, K, 2, H, -1)
        j_last = b0 + len(blocks) - 1
        x = w.block_step(blocks[-1], j_last, x, lambda j, qkv: attend_rows_hollowed(qkv.view(B, K, 3, H, -1), lkv, cos, sin, masked, self.k[j], self.v[j], used, cu, self.table, self.scale, self.fa, vr, c_rows))
        return norm(x)

    def hollowed_branch_level(self, n, paths, vals, dists, open_, draft_toks, draft_confs, parent_states, deep, B):
        R, K = paths.shape; ar = torch.arange(K, device=paths.device)
        before = torch.cat([torch.ones_like(vals[:, :1]), vals[:, :-1]], 1) * open_
        alt = lambda d, p: torch.where(torch.arange(d.shape[-1], device=d.device) == p[..., None], 0.0, d).to(torch.bfloat16)
        slot = (before * alt(dists, paths).amax(-1).float()).flatten().topk(B).indices
        top = alt(dists.flatten(0, 1)[slot], paths.flatten()[slot]).topk(B, -1); v = (before.flatten()[slot][:, None] * top.values.float()).flatten(); pick = v.topk(B).indices
        r = slot[pick // B] // K; at = slot[pick // B] % K; rows = paths[r].clone(); rows.scatter_(1, at[:, None], top.indices.flatten()[pick][:, None])
        later = ar[None] > at[:, None]
        x_in = self.w.row_inputs(rows, later, deep[None].expand(B, -1, -1))
        st = self.hollowed_head_rows(n, x_in, later, draft_toks[r], draft_confs[r], parent_states[r])
        qf = self.dist(st.flatten(0, 1), n).view(B, K, -1)
        cf, tf = qf.max(-1)
        fill = torch.where(later, tf, rows)
        conf_out = torch.where(later, cf, torch.ones_like(cf))
        return fill, torch.where(ar[None] < at[:, None], vals[r], v[pick][:, None] * conf_out.cumprod(1)), qf, at, conf_out, st

    def hollowed_infill_tree(self, n, ids, m, guess, P, B):
        w = self.w; deep, q0 = self.commit_block(n, ids, m, guess.shape[0] + 1); conf0, y0 = q0.max(-1); c = n + m; K = y0.shape[0]; ar = torch.arange(K, device=y0.device)
        st = self.head_rows(c, w.row_inputs(y0[None], torch.zeros_like(y0[None], dtype=torch.bool), deep[None]), ar[None, :] <= ar[:, None])[0]
        q = torch.cat([q0[:1], self.dist(st[:-1], c)]); z = torch.zeros(1, dtype=torch.long, device=y0.device); v = q.gather(1, y0[:, None])[:, 0].cumprod(0)[None]
        r1, v1, q1, a1, conf1, st1 = self.hollowed_branch_level(c, y0[None], v, q[None], torch.ones_like(v, dtype=torch.bool), y0[None], conf0[None], deep[None], deep, B)
        r2, v2, _, a2, _, _ = self.hollowed_branch_level(c, r1, v1, q1, ar[None] > a1[:, None], r1, conf1, st1, deep, B)
        return torch.cat([y0[None], r1, r2]), torch.cat([v, v1, v2]), torch.cat([z, a1, a2])

    def refine_main_path(self, c, y0, conf0, deep):
        w = self.w; K = y0.shape[0]; ar = torch.arange(K, device=y0.device); m0 = (ar > 0)[None]
        st0_h = self.hollowed_head_rows(c, w.row_inputs(y0[None], m0, deep[None]), m0, y0[None], conf0[None], deep[None])[0]
        qh0 = self.dist(st0_h, c); ch0, yh0 = qh0.max(-1)
        y0_ref = torch.where(m0[0], yh0, y0)
        conf0_ref = torch.where(m0[0], ch0, conf0)
        st0_ref = torch.where(m0[0, :, None], st0_h, deep)
        return y0_ref, conf0_ref, st0_ref

    def calibrated_jacobi_infill_tree(self, n, ids, m, guess, P, B):
        w = self.w; deep, q0 = self.commit_block(n, ids, m, guess.shape[0] + 1); conf0, y0 = q0.max(-1); c = n + m; K = y0.shape[0]; ar = torch.arange(K, device=y0.device)
        y0, conf0, st0_parent = self.refine_main_path(c, y0, conf0, deep)
        causal = ar[None, :] <= ar[:, None]; no_mask = torch.zeros_like(y0[None], dtype=torch.bool)
        st0 = self.head_rows(c, w.row_inputs(y0[None], no_mask, deep[None]), causal)[0]
        q = torch.cat([q0[:1], self.dist(st0[:-1], c)]); z = torch.zeros(1, dtype=torch.long, device=y0.device); v = q.gather(1, y0[:, None])[:, 0].cumprod(0)[None]
        r1_0, v1_0, _, a1, _, _ = self.hollowed_branch_level(c, y0[None], v, q[None], torch.ones_like(v, dtype=torch.bool), y0[None], conf0[None], st0_parent[None], deep, B)
        st1_c = self.head_rows(c, w.row_inputs(r1_0, torch.zeros_like(r1_0, dtype=torch.bool), deep[None].expand(B, -1, -1)), causal)
        qc1 = self.dist(st1_c[:, :-1].flatten(0, 1), c).view(B, K - 1, -1)
        cc1, tc1 = qc1.max(-1)
        upd1 = ar[None, 1:] > a1[:, None]
        r1 = torch.cat([r1_0[:, :1], torch.where(upd1, tc1, r1_0[:, 1:])], 1)
        p_r1_0 = qc1.gather(2, r1_0[:, 1:, None])[..., 0]
        v_at1 = v1_0.gather(1, a1[:, None])
        p1_0_full = torch.cat([torch.ones_like(p_r1_0[:, :1]), torch.where(upd1, p_r1_0, torch.ones_like(p_r1_0))], 1)
        v1_for_l2 = torch.where(ar[None] <= a1[:, None], v1_0, v_at1 * p1_0_full.cumprod(1))
        q1_for_l2 = torch.cat([qc1[:, :1], qc1], 1)
        p1_ref_full = torch.cat([torch.ones_like(cc1[:, :1]), torch.where(upd1, cc1, torch.ones_like(cc1))], 1)
        v1 = torch.where(ar[None] <= a1[:, None], v1_0, v_at1 * p1_ref_full.cumprod(1))
        conf1 = torch.cat([torch.ones_like(cc1[:, :1]), torch.where(upd1, cc1, torch.ones_like(cc1))], 1)
        st1_parent = torch.cat([deep[:1][None].expand(B, 1, -1), st1_c[:, :-1]], 1)
        r2, v2, _, a2, _, _ = self.hollowed_branch_level(c, r1_0, v1_for_l2, q1_for_l2, ar[None] > a1[:, None], r1, conf1, st1_parent, deep, B)
        return torch.cat([y0[None], r1, r2]), torch.cat([v, v1, v2]), torch.cat([z, a1, a2])

    def coupled_infill_tree(self, n, ids, m, guess, P, B):
 # Strictly 3-head-pass Asynchronous-Calibration Speculative Infilling (same 3 passes as deep_causal_tree!):
 # Pass 1 (1 + B rows fused): Row 0 causally calibrates y0 while Rows 1..B infill primary branches from q0 with hollowed lookahead;
 # Pass 2 (B causal rows): simultaneously Jacobi-refines Level-1 branches r1 AND computes exact causal reach/conditionals qc1;
 # Pass 3 (B hollowed rows): pools uncovered causal forks of y0 + calibrated secondary forks of r1_0 and infills with two-sided lookahead.
        w = self.w; deep, q0 = self.commit_block(n, ids, m, guess.shape[0] + 1); conf0, y0 = q0.max(-1); c = n + m; K = y0.shape[0]; ar = torch.arange(K, device=y0.device)
        v0_est = conf0.cumprod(0); before0 = torch.cat([torch.ones_like(v0_est[:1]), v0_est[:-1]], 0)
        alt_q0 = torch.where(torch.arange(q0.shape[-1], device=y0.device) == y0[:, None], 0.0, q0).to(torch.bfloat16)
        slot1 = (before0 * alt_q0.amax(-1).float()).topk(B).indices
        top1 = alt_q0[slot1].topk(B, -1); pick1 = (before0[slot1][:, None] * top1.values.float()).flatten().topk(B).indices
        at1 = slot1[pick1 // B]; tok1 = top1.indices.flatten()[pick1]
        rows1 = y0[None].expand(B, -1).clone(); rows1.scatter_(1, at1[:, None], tok1[:, None])
        later1 = ar[None] > at1[:, None]

        tok_p1 = torch.cat([y0[None], rows1], 0)
        msk_p1 = torch.cat([torch.zeros_like(y0[None], dtype=torch.bool), later1], 0)
        x_p1 = w.row_inputs(tok_p1, msk_p1, deep[None].expand(1 + B, -1, -1))
        st_p1 = self.hollowed_head_rows(c, x_p1, msk_p1, y0[None].expand(1 + B, -1), conf0[None].expand(1 + B, -1), deep[None].expand(1 + B, -1, -1), c_rows=1)
        q_p1 = self.dist(st_p1.flatten(0, 1), c).view(1 + B, K, -1)

        q0_cal = torch.cat([q0[:1], q_p1[0, :-1]], 0)
        v0 = q0_cal.gather(1, y0[:, None])[:, 0].cumprod(0)[None]
        before0_cal = torch.cat([torch.ones_like(v0[:, :1]), v0[:, :-1]], 1)[0]
        v_branch1 = before0_cal[at1] * q0_cal[at1, tok1]
        r1_0 = torch.where(later1, q_p1[1:].argmax(-1), rows1)

        causal = ar[None, :] <= ar[:, None]
        st1_c = self.head_rows(c, w.row_inputs(r1_0, torch.zeros_like(r1_0, dtype=torch.bool), deep[None].expand(B, -1, -1)), causal)
        qc1 = self.dist(st1_c[:, :-1].flatten(0, 1), c).view(B, K - 1, -1)
        cc1, tc1 = qc1.max(-1); upd1 = ar[None, 1:] > at1[:, None]
        r1 = torch.cat([r1_0[:, :1], torch.where(upd1, tc1, r1_0[:, 1:])], 1)
        p1_ref = torch.cat([torch.ones_like(cc1[:, :1]), torch.where(upd1, cc1, torch.ones_like(cc1))], 1)
        v0_exp = v0.expand(B, -1)
        v1 = torch.where(ar[None] < at1[:, None], v0_exp, v_branch1[:, None] * p1_ref.cumprod(1))

        p_r1_0 = qc1.gather(2, r1_0[:, 1:, None])[..., 0]
        p1_0_full = torch.cat([torch.ones_like(p_r1_0[:, :1]), torch.where(upd1, p_r1_0, torch.ones_like(p_r1_0))], 1)
        v1_for_l2 = torch.where(ar[None] < at1[:, None], v0_exp, v_branch1[:, None] * p1_0_full.cumprod(1))
        q1_for_l2 = torch.cat([qc1[:, :1], qc1], 1)
        st1_parent = torch.cat([deep[:1][None].expand(B, 1, -1), st1_c[:, :-1]], 1)

        q0_rem = q0_cal.clone(); q0_rem[at1, tok1] = 0.0
        pool_paths = torch.cat([y0[None], r1_0], 0)
        pool_vals = torch.cat([v0, v1_for_l2], 0)
        pool_dists = torch.cat([q0_rem[None], q1_for_l2], 0)
        pool_open = torch.cat([torch.ones_like(v0, dtype=torch.bool), later1], 0)
        pool_dtok = torch.cat([y0[None], r1], 0)
        pool_dconf = torch.cat([conf0[None], p1_ref], 0)
        pool_pstate = torch.cat([deep[None], st1_parent], 0)
        r2, v2, _, a2, _, _ = self.hollowed_branch_level(c, pool_paths, pool_vals, pool_dists, pool_open, pool_dtok, pool_dconf, pool_pstate, deep, B)
        z = torch.zeros(1, dtype=torch.long, device=y0.device)
        return torch.cat([y0[None], r1, r2]), torch.cat([v0, v1, v2]), torch.cat([z, at1, a2])

    def interval_infill_tree(self, n, ids, m, guess, P, B):
 # Speculative Infilling with two-sided decision span conditioning and diversity-capped candidate selection:
 # Pass 1 (1 row): causal left-only calibration over main path y0 -> calibrated reach v0 and distributions ql;
 # Pass 2 (B rows): per-slot-capped primary decisions (at1, tok1) filled bidirectionally -> r1, qf1;
 # Pass 3 (B rows): unified two-sided decision span infilling on (at1, at2) across r1 + uncovered primary decisions
 # on y0, with exact joint prefix reach P(y_<=at1) * P(tok2 | y_<=at1) * prod_{j<=s} P(y_j | y_<=at1, tok2).
        w = self.w; C1 = w.M['max_alt_per_slot']; C2 = w.M['max_alt_per_slot_l2']
        deep, q0 = self.commit_block(n, ids, m, guess.shape[0] + 1); y0 = q0.argmax(-1); c = n + m; K = y0.shape[0]; dev = y0.device
        ar = torch.arange(K, device=dev); V = q0.shape[-1]
        everyone = torch.ones(K, K, dtype=torch.bool, device=dev)
        states = lambda rows, msk: self.head_rows(c, w.row_inputs(rows, msk, deep[None].expand(rows.shape[0], -1, -1)), everyone)

        st0 = self.head_rows(c, w.row_inputs(y0[None], torch.zeros_like(y0[None], dtype=torch.bool), deep[None]), ar[None, :] <= ar[:, None])[0]
        ql = torch.cat([q0[:1], self.dist(st0[:-1], c)], 0)
        v0 = ql.gather(1, y0[:, None])[:, 0].cumprod(0)
        before0 = torch.cat([torch.ones_like(v0[:1]), v0[:-1]], 0)

        alt1 = torch.where(torch.arange(V, device=dev) == y0[:, None], 0.0, ql).to(torch.bfloat16)
        k1 = min(C1, B)
        top1 = alt1.topk(k1, -1)
        cand1 = (before0[:, None] * top1.values.float()).flatten()
        v_b1, pick1 = cand1.topk(B)
        at1 = pick1 // k1; tok1 = top1.indices.flatten()[pick1]
        rows1 = y0[None].expand(B, -1).clone(); rows1.scatter_(1, at1[:, None], tok1[:, None])
        later1 = ar[None] > at1[:, None]
        qf1 = self.dist(states(rows1, later1).flatten(0, 1), c).view(B, K, V)
        cf1, tf1 = qf1.max(-1)
        r1 = torch.where(later1, tf1, rows1)
        p1 = torch.where(later1, cf1, torch.ones_like(cf1))
        v1 = torch.where(ar[None] < at1[:, None], v0[None].expand(B, -1), v_b1[:, None] * p1.cumprod(1))

        ql_rem = ql.clone(); ql_rem[at1, tok1] = 0.0
        pool_paths = torch.cat([y0[None], r1], 0)
        pool_vals = torch.cat([v0[None], v1], 0)
        pool_dists = torch.cat([ql_rem[None], qf1], 0)
        pool_open = torch.cat([torch.ones(1, K, dtype=torch.bool, device=dev), later1], 0)
        before2 = torch.cat([torch.ones_like(pool_vals[:, :1]), pool_vals[:, :-1]], 1) * pool_open
        alt2 = torch.where(torch.arange(V, device=dev) == pool_paths[..., None], 0.0, pool_dists).to(torch.bfloat16)
        k2 = min(C2, B)
        slot2 = (before2 * alt2.amax(-1).float()).flatten().topk(B).indices
        top2 = alt2.flatten(0, 1)[slot2].topk(k2, -1)
        cand2 = (before2.flatten()[slot2][:, None] * top2.values.float()).flatten()
        pv2, pick2 = torch.where(cand2 > 0, cand2, -1.0).topk(B)
        cell2 = slot2[pick2 // k2]; r2_idx = cell2 // K; at2 = cell2 % K; tok2 = top2.indices.flatten()[pick2]
        rows2 = pool_paths[r2_idx].clone(); rows2.scatter_(1, at2[:, None], tok2[:, None])

        at1_pad = torch.cat([at1.new_zeros(1), at1], 0)
        is_p0 = (r2_idx == 0)
        left_dec = torch.where(is_p0, at2, at1_pad[r2_idx])
        masked2 = (ar[None] > left_dec[:, None]) & (ar[None] != at2[:, None])
        fp2, ft2 = self.dist(states(rows2, masked2).flatten(0, 1), c).view(B, K, V).max(-1)
        fill2 = torch.where(masked2, ft2, rows2)

        first2 = (((fill2 != pool_paths[r2_idx]) & (ar[None] > left_dec[:, None])) | (ar[None] == at2[:, None])).to(torch.int8).argmax(-1)
        base_end = torch.where(is_p0, at2 - 1, left_dec)
        base_reach = torch.where(base_end >= 0, pool_vals[r2_idx].gather(1, base_end.clamp(min=0)[:, None])[:, 0], 1.0)
        p_alt2 = pool_dists.flatten(0, 1)[cell2].gather(1, tok2[:, None])[:, 0]
        own_fp2 = torch.where(masked2, fp2, torch.ones_like(fp2))
        cum_fp2 = torch.where(ar[None] > base_end[:, None], own_fp2, torch.ones_like(own_fp2)).cumprod(1)
        v2_post = base_reach[:, None] * p_alt2[:, None] * cum_fp2
        valid2 = (pv2 > 0)[:, None]
        v2_raw = torch.where(ar[None] < first2[:, None], pool_vals[r2_idx], v2_post) * valid2
        v2 = torch.cummin(v2_raw, dim=1).values
        z = torch.zeros(1, dtype=torch.long, device=dev)
        return torch.cat([y0[None], r1, fill2], 0), torch.cat([v0[None], v1, v2], 0), torch.cat([z, at1, first2], 0)

    def strict_hollowed_head_rows(self, n, x, masked, draft_toks, draft_confs, parent_states, c_rows=0):
        w = self.w; blocks, norm, b0 = w.slot_stack()
        B, K = x.shape[:2]; dev = x.device; pos = n + torch.arange(K, device=dev)
        cos, sin = self.rotation(pos); used = n.to(torch.int32).view(1)
        cu = torch.arange(2, dtype=torch.int32, device=dev) * (B * K)
        H = w.M['heads']; vr = self._vmode()
        lkv = w.lookahead_inputs(draft_toks, parent_states).view(B, K, 2, H, -1)
        lprior = w.lookahead_log_prior(draft_confs)
        return norm(w.run_stack(
            blocks, b0, x,
            lambda j, qkv: attend_rows_strict_hollowed(
                qkv.view(B, K, 3, H, -1), lkv, lprior, cos, sin, masked,
                self.k[j], self.v[j], used, cu, self.table, self.scale, self.fa, vr, c_rows,
            ),
        ))

    def _horizon_fork_levels(self, c, deep, y0, conf0, st0_parent, ql, B, rows_fn):
        w = self.w; C1 = w.M['max_alt_per_slot']; C2 = w.M['max_alt_per_slot_l2']
        K, V = ql.shape; dev = y0.device; ar = torch.arange(K, device=dev)
        v0 = ql.gather(1, y0[:, None])[:, 0].cumprod(0)[None]
        before0 = torch.cat([torch.ones_like(v0[:, :1]), v0[:, :-1]], 1)[0]

        alt1 = torch.where(torch.arange(V, device=dev) == y0[:, None], 0.0, ql).to(torch.bfloat16)
        k1 = min(C1, B)
        top1 = alt1.topk(k1, -1)
        v_b1, pick1 = (before0[:, None] * top1.values.float()).flatten().topk(B)
        at1 = pick1 // k1; tok1 = top1.indices.flatten()[pick1]
        rows1 = y0[None].expand(B, -1).clone(); rows1.scatter_(1, at1[:, None], tok1[:, None])
        later1 = ar[None] > at1[:, None]
        st1 = rows_fn(rows1, later1, y0[None].expand(B, -1), conf0[None].expand(B, -1), st0_parent[None].expand(B, -1, -1))
        qf1 = self.dist(st1.flatten(0, 1), c).view(B, K, V)
        cf1, tf1 = qf1.max(-1)
        r1 = torch.where(later1, tf1, rows1)
        conf1 = torch.where(later1, cf1, torch.ones_like(cf1))
        st1_parent = torch.where(later1[..., None], st1, st0_parent[None])
        v1 = torch.where(ar[None] < at1[:, None], v0.expand(B, -1), v_b1[:, None] * conf1.cumprod(1))

        ql_rem = ql.clone(); ql_rem[at1, tok1] = 0.0
        pool_paths = torch.cat([y0[None], r1], 0)
        pool_vals = torch.cat([v0, v1], 0)
        pool_dists = torch.cat([ql_rem[None], qf1], 0)
        pool_open = torch.cat([torch.ones_like(v0, dtype=torch.bool), later1], 0)
        pool_dtok = torch.cat([y0[None], r1], 0)
        pool_dconf = torch.cat([conf0[None], conf1], 0)
        pool_pstate = torch.cat([st0_parent[None], st1_parent], 0)

        before2 = torch.cat([torch.ones_like(pool_vals[:, :1]), pool_vals[:, :-1]], 1) * pool_open
        alt2 = torch.where(torch.arange(V, device=dev) == pool_paths[..., None], 0.0, pool_dists).to(torch.bfloat16)
        k2 = min(C2, B)
        slot2 = (before2 * alt2.amax(-1).float()).flatten().topk(B).indices
        top2 = alt2.flatten(0, 1)[slot2].topk(k2, -1)
        cand2 = (before2.flatten()[slot2][:, None] * top2.values.float()).flatten()
        pv2, pick2 = torch.where(cand2 > 0, cand2, -1.0).topk(B)
        cell2 = slot2[pick2 // k2]; r2_idx = cell2 // K; at2 = cell2 % K; tok2 = top2.indices.flatten()[pick2]
        rows2 = pool_paths[r2_idx].clone(); rows2.scatter_(1, at2[:, None], tok2[:, None])
        later2 = ar[None] > at2[:, None]
        st2 = rows_fn(rows2, later2, pool_dtok[r2_idx], pool_dconf[r2_idx], pool_pstate[r2_idx])
        cf2, tf2 = self.dist(st2.flatten(0, 1), c).view(B, K, V).max(-1)
        r2 = torch.where(later2, tf2, rows2)
        p2_ref = torch.where(later2, cf2, torch.ones_like(cf2))
        v2_raw = torch.where(ar[None] < at2[:, None], pool_vals[r2_idx], pv2.clamp(min=0.0)[:, None] * p2_ref.cumprod(1)) * (pv2 > 0)[:, None]

        all_rows = torch.cat([y0[None], r1, r2], 0)
        all_vals = torch.cummin(torch.cat([v0, v1, v2_raw], 0), dim=1).values
        R_tot = all_rows.shape[0]
        same = (all_rows[:, None] == all_rows[None]).int().cumprod(-1).sum(-1)
        earlier = torch.arange(R_tot, device=dev)[None] < torch.arange(R_tot, device=dev)[:, None]
        own = torch.where(earlier, same, 0).amax(1)
        all_vals = torch.where((own == K)[:, None], 0.0, all_vals)
        return all_rows, all_vals, own.clamp(max=K - 1)

    def horizon_infill_tree(self, n, ids, m, guess, P, B):
 # Prefix-consistent 4-pass Horizon Speculative Infilling (1 + 1 + B + B = 34 rows):
        w = self.w; deep, q0 = self.commit_block(n, ids, m, guess.shape[0] + 1)
        conf0_raw, y0_raw = q0.max(-1); c = n + m; K = y0_raw.shape[0]; dev = y0_raw.device
        ar = torch.arange(K, device=dev); m0 = torch.ones((1, K), dtype=torch.bool, device=dev)
        st0_h = self.strict_hollowed_head_rows(
            c, w.row_inputs(torch.zeros_like(y0_raw)[None], m0, deep[None]),
            m0, y0_raw[None], conf0_raw[None], deep[None], c_rows=0,
        )[0]
        q0_h = self.dist(st0_h, c)
        conf0, y0 = q0_h.max(-1)
        st0_cal = self.head_rows(c, w.row_inputs(y0[None], torch.zeros_like(y0[None], dtype=torch.bool), deep[None]), ar[None, :] <= ar[:, None])[0]
        ql = torch.cat([q0_h[:1], self.dist(st0_cal[:-1], c)], 0)
        deep_b = deep[None].expand(B, -1, -1)
        return self._horizon_fork_levels(
            c, deep, y0, conf0, st0_h, ql, B,
            lambda r, lat, dt, dc, ps: self.strict_hollowed_head_rows(c, w.row_inputs(r, lat, deep_b), lat, dt, dc, ps, c_rows=0),
        )

    def fast_horizon_infill_tree(self, n, ids, m, guess, P, B):
 # Fused 3-pass Horizon Speculative Infilling (12 + 2 + 2 + 2 = 18 KV-cache FlashAttention sweeps,
 # matching deep_causal_tree's pass budget by fusing causal calibration and all-slot belief propagation via c_rows=1).
        w = self.w; deep, q0 = self.commit_block(n, ids, m, guess.shape[0] + 1)
        conf0_raw, y0_raw = q0.max(-1); c = n + m; K = y0_raw.shape[0]
        tok_p1 = torch.stack([y0_raw, torch.zeros_like(y0_raw)], 0)
        m_p1 = torch.stack([torch.zeros_like(y0_raw, dtype=torch.bool), torch.ones_like(y0_raw, dtype=torch.bool)], 0)
        deep_2 = deep[None].expand(2, -1, -1)
        st_p1 = self.strict_hollowed_head_rows(
            c, w.row_inputs(tok_p1, m_p1, deep_2),
            m_p1, y0_raw[None].expand(2, -1), conf0_raw[None].expand(2, -1), deep_2, c_rows=1,
        )
        st0_cal, st0_h = st_p1[0], st_p1[1]
        q_both = self.dist(torch.cat([st0_h, st0_cal[:-1]], 0), c)
        q0_h, q_cal_raw = q_both[:K], q_both[K:]
        conf0, y0 = q0_h.max(-1)
        agree_prefix = (y0[:-1] == y0_raw[:-1]).int().cumprod(0).bool()
        ql = torch.cat([q0_h[:1], torch.where(agree_prefix[:, None], q_cal_raw, q0_h[1:])], 0)
        deep_b = deep[None].expand(B, -1, -1)
        return self._horizon_fork_levels(
            c, deep, y0, conf0, st0_h, ql, B,
            lambda r, lat, dt, dc, ps: self.strict_hollowed_head_rows(c, w.row_inputs(r, lat, deep_b), lat, dt, dc, ps, c_rows=0),
        )

    def commit_frontier_block(self, n, ids, m, K):
        w = self.w; dev = ids.device; E = ids.shape[0]; c = n + m
        idx_m = (m - 1).clamp(min=0).view(1)
        from_ids = ids.index_select(0, idx_m)
        from_cache = self.ids.index_select(0, (c - 1).clamp(min=0).view(1))
        x_front = torch.where(m > 0, from_ids, from_cache)
        xs = w.frontier_slot_inputs(
            torch.zeros(1, 1, K, dtype=torch.long, device=dev),
            torch.ones(1, 1, K, dtype=torch.bool, device=dev),
            x_front[:, None],
        )[0, 0]
        hs = self.block_pass(n, ids, m, xs, w.path_stack())
        pos = n + torch.arange(E, device=dev)
        self.ids.index_copy_(0, pos, ids)
        pk_hs = w.pk(hs[:E]) if w.context_pointer else hs[:E]
        self.keys.index_copy_(0, pos, pk_hs.to(self.keys.dtype))
        h_front = hs.index_select(0, idx_m)
        deep = w.couple_frontier(hs[E:][None, None], h_front[:, None])[0, 0]
        return deep, self.dist(deep, c)

    def frontier_hollowed_rows(self, n, x, masked, deep, draft_toks, draft_confs, parent_states, c_rows=0):
        w = self.w; blocks, _, b0 = w.slot_stack()
        B, K = x.shape[:2]; dev = x.device; pos = n + torch.arange(K, device=dev)
        cos, sin = self.rotation(pos); used = n.to(torch.int32).view(1)
        cu = torch.arange(2, dtype=torch.int32, device=dev) * (B * K)
        H = w.M['heads']; vr = self._vmode()
        lkv = w.lookahead_inputs(draft_toks, parent_states).view(B, K, 2, H, -1)
        lprior = w.lookahead_log_prior(draft_confs)
        head_raw = w.run_stack(
            blocks, b0, x,
            lambda j, qkv: attend_rows_strict_hollowed(
                qkv.view(B, K, 3, H, -1), lkv, lprior, cos, sin, masked,
                self.k[j], self.v[j], used, cu, self.table, self.scale, self.fa, vr, c_rows,
            ),
        )
        return w.fuse_posterior(deep, head_raw, masked)

    def frontier_horizon_tree(self, n, ids, m, guess, P, B):
        w = self.w; deep, q0 = self.commit_frontier_block(n, ids, m, guess.shape[0] + 1)
        conf0_raw, y0_raw = q0.max(-1); c = n + m; K = y0_raw.shape[0]; dev = y0_raw.device
        ar = torch.arange(K, device=dev); m0 = torch.ones((1, K), dtype=torch.bool, device=dev)
        st0_h = self.frontier_hollowed_rows(
            c, w.row_inputs(torch.zeros_like(y0_raw)[None], m0, deep[None]),
            m0, deep[None], y0_raw[None], conf0_raw[None], deep[None], c_rows=0,
        )[0]
        q0_h = self.dist(st0_h, c)
        conf0, y0 = q0_h.max(-1)
        st0_cal = self.head_rows(c, w.row_inputs(y0[None], torch.zeros_like(y0[None], dtype=torch.bool), deep[None]), ar[None, :] <= ar[:, None])[0]
        ql = torch.cat([q0_h[:1], self.dist(st0_cal[:-1], c)], 0)
        deep_b = deep[None].expand(B, -1, -1)
        return self._horizon_fork_levels(
            c, deep, y0, conf0, st0_h, ql, B,
            lambda r, lat, dt, dc, ps: self.frontier_hollowed_rows(c, w.row_inputs(r, lat, deep_b), lat, deep_b, dt, dc, ps, c_rows=0),
        )

    def fast_frontier_horizon_tree(self, n, ids, m, guess, P, B):
 # Fused 3-pass Frontier-Coupled Horizon Speculative Infilling (18 KV-cache FlashAttention sweeps).
        w = self.w; deep, q0 = self.commit_frontier_block(n, ids, m, guess.shape[0] + 1)
        conf0_raw, y0_raw = q0.max(-1); c = n + m; K = y0_raw.shape[0]
        tok_p1 = torch.stack([y0_raw, torch.zeros_like(y0_raw)], 0)
        m_p1 = torch.stack([torch.zeros_like(y0_raw, dtype=torch.bool), torch.ones_like(y0_raw, dtype=torch.bool)], 0)
        deep_2 = deep[None].expand(2, -1, -1)
        st_p1 = self.frontier_hollowed_rows(
            c, w.row_inputs(tok_p1, m_p1, deep_2),
            m_p1, deep_2, y0_raw[None].expand(2, -1), conf0_raw[None].expand(2, -1), deep_2, c_rows=1,
        )
        st0_cal, st0_h = st_p1[0], st_p1[1]
        q_both = self.dist(torch.cat([st0_h, st0_cal[:-1]], 0), c)
        q0_h, q_cal_raw = q_both[:K], q_both[K:]
        conf0, y0 = q0_h.max(-1)
        agree_prefix = (y0[:-1] == y0_raw[:-1]).int().cumprod(0).bool()
        ql = torch.cat([q0_h[:1], torch.where(agree_prefix[:, None], q_cal_raw, q0_h[1:])], 0)
        deep_b = deep[None].expand(B, -1, -1)
        return self._horizon_fork_levels(
            c, deep, y0, conf0, st0_h, ql, B,
            lambda r, lat, dt, dc, ps: self.frontier_hollowed_rows(c, w.row_inputs(r, lat, deep_b), lat, deep_b, dt, dc, ps, c_rows=0),
        )

    def commit_displaced_block(self, n, ids, m, K):
        w = self.w; dev = ids.device; E = ids.shape[0]; c = n + m
        xs = w.slot_inputs(torch.zeros(1, K, dtype=torch.long, device=dev), torch.ones(1, K, dtype=torch.bool, device=dev))[0]
        hs = self.block_pass(n, ids, m, xs, w.path_stack())
        pos = n + torch.arange(E, device=dev)
        self.ids.index_copy_(0, pos, ids)
        pk_hs = w.pk(hs[:E]) if w.context_pointer else hs[:E]
        self.keys.index_copy_(0, pos, pk_hs.to(self.keys.dtype))
        if getattr(w, 'has_island_pointer', False):
            self.isl_keys.index_copy_(0, pos, w.pk_isl(hs[:E]).to(self.isl_keys.dtype))
        return hs[E:], self.slot_dist(hs[E:], c, K, None)

    def displaced_branch_level(self, n, paths, vals, dists, open_, B, states, return_dist=True):
        R, K = paths.shape; ar = torch.arange(K, device=paths.device); before = torch.cat([torch.ones_like(vals[:, :1]), vals[:, :-1]], 1) * open_
        alt = lambda d, p: torch.where(torch.arange(d.shape[-1], device=d.device) == p[..., None], 0.0, d).to(torch.bfloat16)
        slot = (before * alt(dists, paths).amax(-1).float()).flatten().topk(B).indices
        top = alt(dists.flatten(0, 1)[slot], paths.flatten()[slot]).topk(B, -1); v = (before.flatten()[slot][:, None] * top.values.float()).flatten(); pick = v.topk(B).indices
        r = slot[pick // B] // K; at = slot[pick // B] % K; rows = paths[r].clone(); rows.scatter_(1, at[:, None], top.indices.flatten()[pick][:, None]); later = ar[None] > at[:, None]
        qf = self.slot_dist(states(rows, later).flatten(0, 1), n, K, ~later).view(B, K, -1)
        cf, tf = qf.max(-1)
        fill = torch.where(later, tf, rows)
        of = torch.where(later, cf, torch.ones_like(cf))
        return fill, torch.where(ar[None] < at[:, None], vals[r], v[pick][:, None] * of.cumprod(1)), (qf if return_dist else None), at

    def displaced_onesided_tree(self, n, ids, m, guess, P, B):
        w = self.w; K = guess.shape[0] + 1; deep, q = self.commit_displaced_block(n, ids, m, K); y = q.argmax(-1); c = n + m; ar = torch.arange(K, device=y.device)
        everyone = torch.ones(K, K, dtype=torch.bool, device=y.device)
        states = lambda rows, later: self.head_rows(c, w.row_inputs(rows, later, deep[None].expand(rows.shape[0], -1, -1)), everyone)
        st = self.head_rows(c, w.row_inputs(y[None], torch.zeros_like(y[None], dtype=torch.bool), deep[None]), ar[None, :] <= ar[:, None])[0]
        ql = torch.cat([q[:1], self.causal_next_dist(st[:-1], c)], 0)
        v = ql.gather(1, y[:, None])[:, 0].cumprod(0)[None]; z = torch.zeros(1, dtype=torch.long, device=y.device)
        r1, v1, q1, a1 = self.displaced_branch_level(c, y[None], v, ql[None], torch.ones_like(v, dtype=torch.bool), B, states, return_dist=True)
        r2, v2, _, a2 = self.displaced_branch_level(c, r1, v1, q1, ar[None] > a1[:, None], B, states, return_dist=False)
        return torch.cat([y[None], r1, r2]), torch.cat([v, v1, v2]), torch.cat([z, a1, a2])

    def island_hollowed_rows(self, n, x, masked, deep, draft_toks, draft_confs, parent_states, c_rows=0):
        w = self.w; blocks, _, b0 = w.slot_stack()
        B, K = x.shape[:2]; B_d = draft_toks.shape[0]; dev = x.device; pos = n + torch.arange(K, device=dev)
        cos, sin = self.rotation(pos); used = n.to(torch.int32).view(1)
        cu = torch.arange(2, dtype=torch.int32, device=dev) * (B * K)
        H = w.M['heads']; vr = self._vmode()
        lprior = w.lookahead_log_prior(draft_confs).expand(B, -1)
        lkvs = [w.layer_lookahead_kv(i, draft_toks, parent_states).view(B_d, K, 2, H, -1).expand(B, -1, -1, -1, -1) for i in range(len(blocks))]
        head_raw = w.run_stack(
            blocks, b0, x,
            lambda j, qkv: attend_rows_strict_hollowed(
                qkv.view(B, K, 3, H, -1), lkvs[j - b0], lprior, cos, sin, masked,
                self.k[j], self.v[j], used, cu, self.table, self.scale, self.fa, vr, c_rows,
            ),
        )
        return w.fuse_island_posterior(deep, head_raw, masked)

    def _island_fork_levels(self, c, deep, y0, conf0, st0_parent, ql, B):
        w = self.w; C1 = w.M['max_alt_per_slot']; C2 = w.M['max_alt_per_slot_l2']
        K, V = ql.shape; dev = y0.device; ar = torch.arange(K, device=dev)
        deep_b = deep[None].expand(B, -1, -1)
        v0 = ql.gather(1, y0[:, None])[:, 0].cumprod(0)[None]
        before0 = torch.cat([torch.ones_like(v0[:, :1]), v0[:, :-1]], 1)[0]

        alt1 = torch.where(torch.arange(V, device=dev) == y0[:, None], 0.0, ql).to(torch.bfloat16)
        k1 = min(C1, B)
        top1 = alt1.topk(k1, -1)
        v_b1, pick1 = (before0[:, None] * top1.values.float()).flatten().topk(B)
        at1 = pick1 // k1; tok1 = top1.indices.flatten()[pick1]
        rows1 = y0[None].expand(B, -1).clone(); rows1.scatter_(1, at1[:, None], tok1[:, None])
        later1 = ar[None] > at1[:, None]
        st1 = self.island_hollowed_rows(
            c, w.row_inputs(rows1, later1, deep_b), later1, deep_b,
            y0[None], conf0[None], st0_parent[None], c_rows=0,
        )
        anc1 = (~later1) | (later1 & w.island_mask(conf0)[None])
        atok1 = torch.where(later1, y0[None].expand(B, -1), rows1)
        aconf1 = torch.where(later1, conf0[None].expand(B, -1), torch.ones_like(conf0)[None].expand(B, -1))
        qf1 = self.slot_dist(st1.flatten(0, 1), c, K, anc1, atok1, aconf1).view(B, K, V)
        cf1, tf1 = qf1.max(-1)
        r1 = torch.where(later1, tf1, rows1)
        conf1 = torch.where(later1, cf1, torch.ones_like(cf1))
        st1_parent = torch.where(later1[..., None], st1, st0_parent[None])
        v1 = torch.where(ar[None] < at1[:, None], v0.expand(B, -1), v_b1[:, None] * conf1.cumprod(1))

 # Level 2: Two-sided decision-span island infilling on (left_dec, at2) + uncovered primary forks
        ql_rem = ql.clone(); ql_rem[at1, tok1] = 0.0
        pool_paths = torch.cat([y0[None], r1], 0)
        pool_vals = torch.cat([v0, v1], 0)
        pool_dists = torch.cat([ql_rem[None], qf1], 0)
        pool_open = torch.cat([torch.ones_like(v0, dtype=torch.bool), later1], 0)
        pool_dtok = torch.cat([y0[None], r1], 0)
        pool_dconf = torch.cat([conf0[None], conf1], 0)
        pool_pstate = torch.cat([st0_parent[None], st1_parent], 0)

        before2 = torch.cat([torch.ones_like(pool_vals[:, :1]), pool_vals[:, :-1]], 1) * pool_open
        alt2 = torch.where(torch.arange(V, device=dev) == pool_paths[..., None], 0.0, pool_dists).to(torch.bfloat16)
        k2 = min(C2, B)
        slot2 = (before2 * alt2.amax(-1).float()).flatten().topk(B).indices
        top2 = alt2.flatten(0, 1)[slot2].topk(k2, -1)
        cand2 = (before2.flatten()[slot2][:, None] * top2.values.float()).flatten()
        pv2, pick2 = torch.where(cand2 > 0, cand2, -1.0).topk(B)
        cell2 = slot2[pick2 // k2]; r2_idx = cell2 // K; at2 = cell2 % K; tok2 = top2.indices.flatten()[pick2]
        rows2 = pool_paths[r2_idx].clone(); rows2.scatter_(1, at2[:, None], tok2[:, None])

        at1_pad = torch.cat([at1.new_zeros(1), at1], 0)
        is_p0 = (r2_idx == 0)
        left_dec = torch.where(is_p0, at2, at1_pad[r2_idx])
        masked2 = (ar[None] > left_dec[:, None]) & (ar[None] != at2[:, None])
        dtok2, dconf2, pstate2 = pool_dtok[r2_idx], pool_dconf[r2_idx], pool_pstate[r2_idx]
        st2 = self.island_hollowed_rows(
            c, w.row_inputs(rows2, masked2, deep_b), masked2, deep_b,
            dtok2, dconf2, pstate2, c_rows=0,
        )
        anc2 = (~masked2) | (masked2 & w.island_mask(dconf2))
        atok2 = torch.where(masked2, dtok2, rows2)
        aconf2 = torch.where(masked2, dconf2, torch.ones_like(dconf2))
        cf2, tf2 = self.slot_dist(st2.flatten(0, 1), c, K, anc2, atok2, aconf2).view(B, K, V).max(-1)
        fill2 = torch.where(masked2, tf2, rows2)

        first2 = (((fill2 != pool_paths[r2_idx]) & (ar[None] > left_dec[:, None])) | (ar[None] == at2[:, None])).to(torch.int8).argmax(-1)
        base_end = torch.where(is_p0, at2 - 1, left_dec)
        base_reach = torch.where(base_end >= 0, pool_vals[r2_idx].gather(1, base_end.clamp(min=0)[:, None])[:, 0], 1.0)
        p_alt2 = pool_dists.flatten(0, 1)[cell2].gather(1, tok2[:, None])[:, 0]
        own_fp2 = torch.where(masked2, cf2, torch.ones_like(cf2))
        cum_fp2 = torch.where(ar[None] > base_end[:, None], own_fp2, torch.ones_like(own_fp2)).cumprod(1)
        v2_post = base_reach[:, None] * p_alt2[:, None] * cum_fp2
        v2_raw = torch.where(ar[None] < first2[:, None], pool_vals[r2_idx], v2_post) * (pv2 > 0)[:, None]

        all_rows = torch.cat([y0[None], r1, fill2], 0)
        all_vals = torch.cummin(torch.cat([v0, v1, v2_raw], 0), dim=1).values
        R_tot = all_rows.shape[0]
        same = (all_rows[:, None] == all_rows[None]).int().cumprod(-1).sum(-1)
        earlier = torch.arange(R_tot, device=dev)[None] < torch.arange(R_tot, device=dev)[:, None]
        own = torch.where(earlier, same, 0).amax(1)
        all_vals = torch.where((own == K)[:, None], 0.0, all_vals)
        return all_rows, all_vals, own.clamp(max=K - 1)

    def island_infill_tree(self, n, ids, m, guess, P, B):
        w = self.w; K = guess.shape[0] + 1; deep, q0 = self.commit_displaced_block(n, ids, m, K)
        conf0_raw, y0_raw = q0.max(-1); c = n + m; dev = y0_raw.device
        ar = torch.arange(K, device=dev); m0 = torch.ones((1, K), dtype=torch.bool, device=dev)
        st0_h = self.island_hollowed_rows(
            c, w.row_inputs(torch.zeros_like(y0_raw)[None], m0, deep[None]),
            m0, deep[None], y0_raw[None], conf0_raw[None], deep[None], c_rows=0,
        )[0]
        isl0 = w.island_mask(conf0_raw)
        q0_h = self.slot_dist(st0_h, c, K, isl0, y0_raw, conf0_raw)
        conf0, y0 = q0_h.max(-1)
        st0_cal = self.head_rows(c, w.row_inputs(y0[None], torch.zeros_like(y0[None], dtype=torch.bool), deep[None]), ar[None, :] <= ar[:, None])[0]
        ql = torch.cat([q0_h[:1], self.causal_next_dist(st0_cal[:-1], c)], 0)
        return self._island_fork_levels(c, deep, y0, conf0, st0_h, ql, B)

    def fast_island_infill_tree(self, n, ids, m, guess, P, B):
 # Fused 3-pass Island Speculative Infilling (18 KV-cache FlashAttention sweeps, matching deep_causal_tree).
        w = self.w; K = guess.shape[0] + 1; deep, q0 = self.commit_displaced_block(n, ids, m, K)
        conf0_raw, y0_raw = q0.max(-1); c = n + m
        tok_p1 = torch.stack([y0_raw, torch.zeros_like(y0_raw)], 0)
        m_p1 = torch.stack([torch.zeros_like(y0_raw, dtype=torch.bool), torch.ones_like(y0_raw, dtype=torch.bool)], 0)
        deep_2 = deep[None].expand(2, -1, -1)
        st_p1 = self.island_hollowed_rows(
            c, w.row_inputs(tok_p1, m_p1, deep_2),
            m_p1, deep_2, y0_raw[None], conf0_raw[None], deep[None], c_rows=1,
        )
        st0_cal, st0_h = st_p1[0], st_p1[1]
        isl0 = w.island_mask(conf0_raw)
        if getattr(w, 'has_island_pointer', False):
            lags_both = torch.cat([w.slot_lags(K, st0_h.device, None).reshape(K, -1), w.causal_next_lags(K - 1, st0_h.device).reshape(K - 1, -1)], 0)
            vis = (torch.arange(self.span, device=st0_h.device) < c)[None].expand(2 * K - 1, -1)
            q_both = w.mixed_projected(
                torch.cat([st0_h, st0_cal[:-1]], 0), self.keys[:self.span], self.ids[:self.span], vis,
                lags=lags_both, pkeys_isl=self.isl_keys[:self.span], isl_info=(K, isl0, y0_raw, conf0_raw), upto=c,
            )
            q0_h, q_cal_raw = q_both[:K], q_both[K:]
        elif getattr(w, 'has_displaced_pointer', False):
            lags_both = torch.cat([w.slot_lags(K, st0_h.device, isl0).reshape(K, -1), w.causal_next_lags(K - 1, st0_h.device).reshape(K - 1, -1)], 0)
            vis = (torch.arange(self.span, device=st0_h.device) < c)[None].expand(2 * K - 1, -1)
            q_both = w.mixed_projected(torch.cat([st0_h, st0_cal[:-1]], 0), self.keys[:self.span], self.ids[:self.span], vis, lags=lags_both, upto=c)
            q0_h, q_cal_raw = q_both[:K], q_both[K:]
        else:
            q_both = self.dist(torch.cat([st0_h, st0_cal[:-1]], 0), c)
            q0_h, q_cal_raw = q_both[:K], q_both[K:]
        conf0, y0 = q0_h.max(-1)
        agree_prefix = (y0[:-1] == y0_raw[:-1]).int().cumprod(0).bool()
        ql = torch.cat([q0_h[:1], torch.where(agree_prefix[:, None], q_cal_raw, q0_h[1:])], 0)
        return self._island_fork_levels(c, deep, y0, conf0, st0_h, ql, B)

    def lagged_causal_tree(self, n, ids, m, guess, P, B):
 # LaggedTrunkDrafter: the trunk's cache holds the text before n (its frontier; the trunk commits a
 # verification's tokens after the step that drafts from them, commit_trunk, beside the next verification); the window
 # ids (E,) at n ... (the first m valid) and the K masked slots pass the head once (block_pass under the drafter's
 # path stack, the head: the window's keys and values written to the cache rows the head reads), then the tree of
 # deep_causal_tree from the head reading the cache up to n + m and the context pointer the positions before n
        w = self.w; K = guess.shape[0] + 1; hs = self.block_pass(n, ids, m, self.path_slots(K, n, m), w.path_stack()); deep = hs[ids.shape[0]:]; q = self.dist(deep, n); y = q.argmax(-1); c = n + m; ar = torch.arange(K, device=y.device)
        everyone = torch.ones(K, K, dtype=torch.bool, device=y.device); states = lambda rows, later: self.head_rows(c, w.row_inputs(rows, later, deep[None].expand(rows.shape[0], -1, -1)), everyone)
        st = self.head_rows(c, w.row_inputs(y[None], torch.zeros_like(y[None], dtype=torch.bool), deep[None]), ar[None, :] <= ar[:, None])[0]
        q = torch.cat([q[:1], self.dist(st[:-1], n)])
        return self.two_levels(n, y, q.gather(1, y[:, None])[:, 0].cumprod(0)[None], q, B, states)

    def path_slots(self, K, n, m):
 # the inputs of a lagged step's K path slots (after the window of m tokens at n): masked slots
        return self.w.slot_inputs(torch.zeros(1, K, dtype=torch.long, device=m.device), torch.ones(1, K, dtype=torch.bool, device=m.device))[0]

    def commit_trunk(self, n, ids, m):
 # LaggedTrunkDrafter: the trunk commits the window ids (E,) at n ... (the first m valid) after the step that drafted
 # from it (extend: every trunk block's cache rows and the context pointer's keys there)
        return self.extend(n, ids, m)

    def path_tree(self, n, ids, m, guess, P, B):
 # the block's path alone, a chain (B unused): the path run that also commits, every slot's left-only distribution
 # from one causal pass of the head over the path (as deep_causal_tree), the path with its reach probabilities; a
 # target whose layers keep a recurrent state verifies a chain exactly, a tree's siblings would enter each other's
 # state
        w = self.w; deep, q = self.commit_block(n, ids, m, guess.shape[0] + 1); y = q.argmax(-1); c = n + m; K = y.shape[0]; ar = torch.arange(K, device=y.device)
        st = self.head_rows(c, w.row_inputs(y[None], torch.zeros_like(y[None], dtype=torch.bool), deep[None]), ar[None, :] <= ar[:, None])[0]
        ql = torch.cat([q[:1], self.dist(st[:-1], c)]); return y[None], ql.gather(1, y[:, None])[:, 0].cumprod(0)[None], torch.zeros(1, dtype=torch.long, device=y.device)

    def head_beam_tree(self, n, ids, m, guess, P, B):
 # the exact level search under the causal head (DeepCausalRowsDrafter: the path run that also
 # commits gives every slot's deep state and the first slot's distribution, whose B most probable tokens are level 0;
 # at every later level the B kept prefixes' last tokens pass the head's blocks once, each reading the trunk's cached
 # context and its own prefix's earlier slots (their keys and values follow the kept prefixes' parents), and of their
 # M['search_extensions'] most probable next tokens each the B most probable prefixes are kept. The tree as rows of
 # its leaves (leaf_paths), of which the value tree keeps the most probable nodes
        w = self.w; blocks, norm, b0 = w.slot_stack(); deep, q = self.commit_block(n, ids, m, guess.shape[0] + 1); c = n + m; K, W = deep.shape; dev = ids.device
        ext = w.M['search_extensions']; used = c.to(torch.int32).view(1); cu = torch.arange(2, dtype=torch.int32, device=dev) * B; no = torch.zeros(B, 1, dtype=torch.bool, device=dev)
        top = q[0].log().topk(B); tok, logv, par = top.indices, top.values, None; toks, pars, vals = [tok], [], [logv]; ks, vs = [None] * len(blocks), [None] * len(blocks)
        for t in range(1, K):
            x = w.row_inputs(tok[:, None], no, deep[t - 1].expand(B, 1, W)); pos = (c + t - 1).view(1)
            for i, blk in enumerate(blocks):
                qq, k, v = blk.attend(x, pos)                                                                      # (B, heads, 1, head width)
                ks[i], vs[i] = (k, v) if t == 1 else (torch.cat([ks[i].index_select(0, par), k], 2), torch.cat([vs[i].index_select(0, par), v], 2))
                o1, l1 = attend_cache(qq[:, :, 0].contiguous(), self.k[b0 + i], self.v[b0 + i], used, cu, self.table, self.scale, self.fa)
                s2 = (qq @ ks[i].transpose(-1, -2)).float() * self.scale; l2 = s2.logsumexp(-1)[..., 0]; o2 = (s2.softmax(-1) @ vs[i].float())[:, :, 0]
                l1 = l1.T; mx = torch.maximum(l1, l2); a1 = (l1 - mx).exp(); a2 = (l2 - mx).exp()
                x = blk.out(x, ((o1.float() * a1[..., None] + o2 * a2[..., None]) / (a1 + a2)[..., None]).to(qq.dtype)[:, :, None])
            cand = self.dist(norm(x[:, 0]), c).log().topk(ext, -1); best = (logv[:, None] + cand.values).flatten().topk(B)
            par = best.indices // ext; tok = cand.indices.flatten()[best.indices]; logv = best.values; toks.append(tok); pars.append(par); vals.append(logv)
        return leaf_paths(torch.stack(toks), torch.stack(pars), torch.stack(vals))

    def rewrite(self, c, hyp, d, deep, ql, L):
 # rows hyp (R, S) with decisions at d (R, D) given and the path before the first decision given, the spans after the
 # first decision rewritten from both sides, each with the rest of the block as its room, every slot a token or empty,
 # in rows of L slots in one run of the head (anchored_layout); every row compacted (empty slots dropped, the rest padded with
 # the empty token, the vocabulary size). Returns the compacted tokens (R, L), each kept slot's probability (the
 # filled tokens' under the head, the given tokens' under the left-only distributions ql of the block slot they stand
 # for), the head's distributions (R, L, vocab), whether every layout slot holds a token and its compacted index (R, L)
        R, D = d.shape; dev = hyp.device; tok, span, _, src = anchored_layout(hyp[None], d[None], L, True); tok, span, src = tok[0], span[0], src[0]
        rs = self.head_rows(c, self.w.row_inputs(tok[None], span[None], deep[src][None])[0], torch.ones(L, L, dtype=torch.bool, device=dev))
        qd = self.dist(rs.flatten(0, 1), c).view(R, L, -1); fp, ft = qd.max(-1); full = ~span | (self.w.blank(rs).squeeze(-1) <= 0); V = qd.shape[2]
        tk = torch.where(span, ft, tok); pr = torch.where(span, fp, ql[src, tok]); order = torch.sort((~full).to(torch.int8), dim=1, stable=True).indices; kept = full.gather(1, order)
        return torch.where(kept, tk.gather(1, order), V), torch.where(kept, pr.gather(1, order), 0.0), qd, full, full.long().cumsum(1) - 1

    def rewrite_levels_tree(self, n, ids, m, guess, P, B):
 # Speculative Infilling with the rewrite at two levels (AnchoredRowsDrafter with the prefix given:
 # the block's path from one trunk run that also commits and every slot's left-only distribution from one causal pass
 # of the head (deep_causal_tree). Level 1: the B candidates (slot, token other than the path's) of highest reach
 # probability times the token's left-only probability (ranked in the B slots whose best candidate ranks highest, as
 # branch_level); each a row with the path given before its slot and the text after it rewritten (rewrite). Level 2:
 # the B (level-1 row, slot after its candidate, token other than the row's) of highest reach probability along the
 # row times the token's probability under the row's rewrite; each a row with the level-1 row's text before its
 # candidate given, both candidates given and the text between and after them rewritten from both sides. Returns
 # the paths (1 + 2 B, L), every slot's reach probability (running products) and each path's first own slot (the
 # first that differs from its parent: the path for level 1, its level-1 row for level 2)
        w = self.w; deep, q = self.commit_block(n, ids, m, guess.shape[0] + 1); y = q.argmax(-1); c = n + m; K = y.shape[0]; dev = y.device; ar = torch.arange(K, device=dev); V = q.shape[1]
        st = self.head_rows(c, w.row_inputs(y[None], torch.zeros_like(y[None], dtype=torch.bool), deep[None]), ar[None, :] <= ar[:, None])[0]
        ql = torch.cat([q[:1], self.dist(st[:-1], c)]); v = ql.gather(1, y[:, None])[:, 0].cumprod(0); before = torch.cat([torch.ones_like(v[:1]), v[:-1]]); L = 2 * K   # rows of one and of two decisions
        alt = torch.where(torch.arange(V, device=dev) == y[:, None], 0.0, ql).to(torch.bfloat16)   # ranked in bfloat16 (§821.96)
        slot = (before * alt.amax(-1).float()).topk(B).indices; top = alt[slot].topk(B, -1); pick = (before[slot][:, None] * top.values.float()).flatten().topk(B).indices
        a1 = slot[pick // B]; h1 = y[None].repeat(B, 1).scatter(1, a1[:, None], top.indices.flatten()[pick][:, None])
        t1, p1, q1, held, ix = self.rewrite(c, h1, a1[:, None], deep, ql, K); v1 = p1.cumprod(1); t1, v1 = torch.cat([t1, torch.full_like(t1, V)], 1), torch.cat([v1, torch.zeros_like(v1)], 1)
 # level 2: in every level-1 row's layout, the slots after its candidate that hold a token, their alternatives ranked by
 # the row's reach before them times their probability
        f1 = torch.cat([torch.ones_like(v1[:, :1]), v1[:, :-1]], 1).gather(1, ix.clamp(min=0)); lay = (torch.arange(K, device=dev)[None] > a1[:, None]) & held & (ix < K)   # a token after the candidate, within the block's slots
        own = torch.where(torch.arange(V, device=dev) == q1.argmax(-1, keepdim=True), 0.0, q1).to(torch.bfloat16)
        sc = (f1 * own.amax(-1).float() * lay).flatten(); cell = sc.topk(B).indices; top2 = own.flatten(0, 1)[cell].topk(B, -1)
        pv2 = ((f1 * lay).flatten()[cell][:, None] * top2.values.float()).flatten(); pick2 = pv2.topk(B).indices; r2 = cell[pick2 // B] // K; l2 = cell[pick2 // B] % K
 # a row of fewer candidates than B leaves picks of value zero: they get the slot after a first decision moved to
 # fit the block (a well-formed row) and reach probability zero, so no node budget keeps them
        ok = pv2[pick2] > 0; e1 = a1[r2].clamp(max=K - 2); d2 = torch.where(ok, ix[r2, l2], e1 + 1).clamp(max=K - 1); d2 = torch.maximum(d2, e1 + 1)
        h2 = t1[r2, :K].scatter(1, d2[:, None], top2.indices.flatten()[pick2][:, None]).clamp(max=V - 1)
        t2, p2, _, _, _ = self.rewrite(c, h2, torch.stack([e1, d2], 1), deep, ql, L); v2 = p2.cumprod(1) * ok[:, None]
        pt = torch.cat([y, torch.full((L - K,), V, device=dev)]); pv = torch.cat([v, torch.zeros(L - K, device=dev)])
        f2 = (t2 != t1[r2]).int().argmax(1); return torch.cat([pt[None], t1, t2]), torch.cat([pv[None], v1, v2]), torch.cat([torch.zeros(1, dtype=torch.long, device=dev), (t1 != pt[None]).int().argmax(1), f2])

    def lattice_tree(self, n, ids, m, guess, P, B):
 # Speculative Infilling over a lattice of spans (AnchoredRowsDrafter trained by SpanLatticeLoss, review
 # §821.134-§821.136): the block's path from one trunk run that also commits and every slot's left-only distribution
 # from one causal pass of the head (deep_causal_tree); the decisions, the M['decisions'] slots where the path most
 # probably makes its first error, at each its M['candidates'] most probable tokens. Spans: from the committed text's
 # last token to every candidate of the first decision, from every candidate of a decision to every candidate of the
 # next, from every candidate of the last to an open end; each its two ends given and M['span_tokens'] slots between
 # them, each a token or empty, at the positions from its left end on; all spans in one run of the head. A hypothesis
 # (one candidate a decision) is its spans and decisions in order; its log value the sum of its candidates' left-only
 # and its spans' own; the B best are compacted into rows (empty slots dropped, the rest padded with the empty token,
 # the vocabulary size), after the path. Returns the paths (1 + B, L), every slot's reach probability (running
 # products) and each path's first own slot (after its longest common prefix with an earlier path)
        w = self.w; deep, q = self.commit_block(n, ids, m, guess.shape[0] + 1); y = q.argmax(-1); c = n + m; K = y.shape[0]; dev = y.device; ar = torch.arange(K, device=dev); V = q.shape[1]
        st = self.head_rows(c, w.row_inputs(y[None], torch.zeros_like(y[None], dtype=torch.bool), deep[None]), ar[None, :] <= ar[:, None])[0]
        ql = torch.cat([q[:1], self.dist(st[:-1], c)]); py = ql.gather(1, y[:, None])[:, 0]; tiny = torch.finfo(torch.float32).tiny; D, C, k = w.M['decisions'], w.M['span_tokens'], w.M['candidates']
        lp = py.clamp(min=tiny).log(); lb = torch.cat([torch.zeros_like(lp[:1]), lp.cumsum(0)[:-1]]); d = (lb + (1 - py).clamp(min=tiny).log()).topk(D).indices.sort().values
        cp, ct = ql.index_select(0, d).topk(k, -1)
 # instances: k first spans (the committed token, a candidate of decision 0), then (decision i, candidate a, candidate b of decision i + 1 or an open end)
        last = self.ids.index_select(0, (c - 1).view(1)).expand(k); ii = torch.arange(D, device=dev).repeat_interleave(k * k); aa = torch.arange(k, device=dev).repeat_interleave(k).repeat(D); bb = torch.arange(k, device=dev).repeat(k * D)
        nd = torch.cat([d[1:], torch.full_like(d[:1], K)]); sa = torch.arange(C + 2, device=dev)
        rpos = torch.cat([d[:1].expand(k), nd[ii]]); ln = torch.cat([d[:1].expand(k), nd[ii] - d[ii] - 1]); I = rpos.shape[0]; first = (torch.arange(I, device=dev) < k)[:, None]
        ltok = torch.cat([last, ct[ii, aa]]); rtok = torch.cat([ct[0], torch.cat([ct[1:], ct[:1]])[ii, bb]]); right = (rpos < K) & (ln <= C)   # the last decision's right token: a masked open end
        tok = torch.where(sa == 0, ltok[:, None], rtok[:, None]); masked = ((sa >= 1) & (sa <= C))[None] | ((sa == C + 1)[None] & ~right[:, None])
 # the block slot of every instance slot: a first span's slot j stands for block slot j - 1, its committed token for the
 # zero state after the block's (K); a later span's from its left decision on
        blk = torch.where(first, torch.clamp(sa - 1, min=0)[None], torch.cat([torch.zeros_like(d[:1]).expand(k), d[ii]])[:, None] + sa).clamp(max=K - 1)
        blk = torch.where(first & (sa == 0)[None], K, torch.where((sa == C + 1)[None], torch.where(right, rpos, K - 1)[:, None], blk)); dz = torch.cat([deep, torch.zeros_like(deep[:1])])
        pos = torch.cat([(c - 1).view(1).expand(k), c + d[ii]])[:, None] + sa
        rs = self.head_rows_at(c, w.row_inputs(tok[None], masked[None], dz[blk][None])[0], pos, torch.ones(C + 2, C + 2, dtype=torch.bool, device=dev))[:, 1:C + 1]
        fp, ft = self.dist(rs.flatten(0, 1), c).view(I, C, V).max(-1); bl = torch.sigmoid(w.blank(rs).squeeze(-1).float()); full = bl < 0.5
        pr = torch.where(full, (1 - bl) * fp, bl); slp = pr.clamp(min=tiny).log().sum(1); s0 = slp[:k]; sx = slp[k:].view(D, k, k)   # every span's log probability
        S = s0.view([k] + [1] * (D - 1))
        for i in range(D):
            sh = [1] * D; sh[i] = k; S = S + cp[i].clamp(min=tiny).log().view(sh)
            if i < D - 1: sh2 = [1] * D; sh2[i] = k; sh2[i + 1] = k; S = S + sx[i].view(sh2)
            else: S = S + sx[i, :, 0].view(sh)
        top = S.flatten().topk(B).indices; idx = torch.stack([(top // k ** (D - 1 - i)) % k for i in range(D)], 1)   # (B, D) the candidate of every decision
        ins = k + torch.arange(D, device=dev)[None] * k * k + idx * k + torch.cat([idx[:, 1:], torch.zeros_like(idx[:, :1])], 1)
        dd = torch.arange(D, device=dev)[None]
        rt = torch.cat([ft[idx[:, 0]], torch.cat([ct[dd, idx][..., None], ft[ins]], -1).flatten(1)], 1); rk = torch.cat([full[idx[:, 0]], torch.cat([torch.ones_like(idx[..., None], dtype=torch.bool), full[ins]], -1).flatten(1)], 1)
        rp = torch.cat([pr[idx[:, 0]], torch.cat([cp[dd, idx][..., None], pr[ins]], -1).flatten(1)], 1); L = rt.shape[1]
        order = torch.sort((~rk).to(torch.int8), dim=1, stable=True).indices; kept = rk.gather(1, order)
        tk = torch.where(kept, rt.gather(1, order), V); val = torch.where(kept, rp.gather(1, order), 0.0).cumprod(1)
        pt = torch.cat([y, torch.full((L - K,), V, device=dev)]); pv = torch.cat([py.cumprod(0), torch.zeros(L - K, device=dev)]); rows = torch.cat([pt[None], tk])
 # a row's own slots start after its longest common prefix with any earlier row (the path first, then the rows by
 # value, so slots shared by several rows count once in the node budget; a row equal to an earlier one has no own slot
 # and no value
        same = (rows[:, None] == rows[None]).int().cumprod(-1).sum(-1); earlier = torch.arange(B + 1, device=dev)[None] < torch.arange(B + 1, device=dev)[:, None]
        own = torch.where(earlier, same, 0).amax(1)
        return rows, torch.where((own == L)[:, None], 0.0, torch.cat([pv[None], val])), own.clamp(max=L - 1)

    def row_lattice_tree(self, n, ids, m, guess, P, B):
 # Speculative Infilling over decisions with spans read from rows: the path and every slot's left-only
 # distribution as deep_causal_tree; the M['decisions'] slots where the path most probably first errs, at each its
 # M['candidates'] most probable tokens; for every decision and candidate one row (the path before the decision given,
 # the candidate, every later slot masked), all in one run of the head. A hypothesis is one candidate a decision: the
 # path before the first decision, then at every decision its candidate and its row's fill up to the next decision;
 # its log value the sum of its candidates' left-only and its spans' fill log probabilities (separable over the
 # decisions). The B best after the path, their reach probabilities and first own slots (after the longest common
 # prefix with an earlier row; a row equal to an earlier one has no value)
        w = self.w; deep, q = self.commit_block(n, ids, m, guess.shape[0] + 1); y = q.argmax(-1); c = n + m; K = y.shape[0]; dev = y.device; ar = torch.arange(K, device=dev)
        st = self.head_rows(c, w.row_inputs(y[None], torch.zeros_like(y[None], dtype=torch.bool), deep[None]), ar[None, :] <= ar[:, None])[0]
        ql = torch.cat([q[:1], self.dist(st[:-1], c)]); py = ql.gather(1, y[:, None])[:, 0]; tiny = torch.finfo(torch.float32).tiny; D, k = w.M['decisions'], w.M['candidates']
        lp = py.clamp(min=tiny).log(); lb = torch.cat([torch.zeros_like(lp[:1]), lp.cumsum(0)[:-1]]); d = (lb + (1 - py).clamp(min=tiny).log()).topk(D).indices.sort().values
        cp, ct = ql.index_select(0, d).topk(k, -1); dr = d.repeat_interleave(k)                                                  # (D, k); every row's decision
        rows = y[None].expand(D * k, -1).scatter(1, dr[:, None], ct.reshape(-1, 1)); later = ar[None] > dr[:, None]
        rs = self.head_rows(c, w.row_inputs(rows, later, deep[None].expand(D * k, -1, -1)), torch.ones(K, K, dtype=torch.bool, device=dev))
        fp, ft = self.dist(rs.flatten(0, 1), c).view(D * k, K, -1).max(-1)                                                       # (D k, K) every row's fill
        seg = (ar[None] >= d[:, None]).sum(0) - 1                                                                                 # (K,) the decision a slot follows (-1 before the first)
        inspan = (seg[None] == torch.arange(D, device=dev)[:, None]) & (ar[None] > d[:, None])                                     # (D, K)
        sv = (fp.clamp(min=tiny).log().view(D, k, K) * inspan[:, None]).sum(-1) + cp.clamp(min=tiny).log()                      # (D, k) a choice's log value
        S = sv[0].view([k] + [1] * (D - 1))
        for i in range(1, D): sh = [1] * D; sh[i] = k; S = S + sv[i].view(sh)
        top = S.flatten().topk(B).indices; h = torch.stack([(top // k ** (D - 1 - i)) % k for i in range(D)], 1)                 # (B, D) every hypothesis's candidates
        sg = seg.clamp(min=0)[None].expand(B, -1); hc = h.gather(1, sg); r = sg * k + hc                                         # (B, K) the row a slot reads
        isd = (ar[None] == d[sg]) & (seg[None] >= 0); tok = torch.where(seg[None] < 0, y[None], torch.where(isd, ct[sg, hc], ft[r, ar[None].expand(B, -1)]))
        pr = torch.where(seg[None] < 0, py[None], torch.where(isd, cp[sg, hc], fp[r, ar[None].expand(B, -1)]))
        out = torch.cat([y[None], tok]); val = torch.cat([py.cumprod(0)[None], pr.cumprod(1)])
        same = (out[:, None] == out[None]).int().cumprod(-1).sum(-1); earlier = torch.arange(B + 1, device=dev)[None] < torch.arange(B + 1, device=dev)[:, None]
        own = torch.where(earlier, same, 0).amax(1)
        return out, torch.where((own == K)[:, None], 0.0, val), own.clamp(max=K - 1)

    def left_dists(self, n, y, states, first):
 # every slot's left-only distribution under the block y (K, vocab) from states(rows, later), the first slot's given
 # (first: the trunk's after the committed tokens, or the first slot's own in a run with every slot masked)
        K = y.shape[0]; ar = torch.arange(K, device=y.device)
        st = states(y[None].expand(K - 1, K), ar[None] > ar[:K - 1, None])   # row r: slots r + 1 ... masked
        return torch.cat([first[None], self.dist(st[ar[:K - 1], ar[:K - 1] + 1], n)])

    def left_only(self, n, g0, guess, P):
 # the block of block_passes, every slot's left-only distribution (the slot and every later slot masked; the first
 # slot's the trunk's, kept by extend) (K, vocab), and the pass that fixed each slot
        y, _, _, order = self.block_passes(n, g0, guess, P)
        return y, self.left_dists(n, y, partial(self.block_rows, n), self.d0), order

