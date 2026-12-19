# The target's attention in a step that verifies trees, in two exact parts: every scheduled token sees the
# whole context before its request's new tokens, so that part is one dense flash attention over the paged cache with no
# mask (seqused_k = the context length, with its log-sum-exp); the new tokens' own keys (at most 1 + K of them) are read by
# one Triton kernel that applies the tree mask (every token's ancestors among its request's new tokens as bits, 32 a word,
# written by runtime/tree_verify_runner.py: any tree and merges its result with the context part by their
# log-sum-exps. A program holds one kv head and a block of BQ tokens
# of one request (their GQ query heads each), so every key of the request is read once a block and the scores are one
# matrix product. FlashAttention 4 with a mask_mod evaluates the mask on every key of the context (0.85 ms a forward at 127
# drafts against 0.47 for DFlash's causal 17 tokens, §821.119).
import torch
import triton
import triton.language as tl


@triton.jit
def _tree_part(q, kv, bt, masks, cu, start, o1, lse1, out, scale, bt_stride, kv_b, kv_h, kv_n, q_t, q_h, o_t, o_h, lse_h,
               GQ: tl.constexpr, GS: tl.constexpr, NS: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr, NB: tl.constexpr, NW: tl.constexpr):
    r = tl.program_id(0); gs = tl.program_id(1); g = gs // NS; sub = gs % NS; b = tl.program_id(2)
    c0 = tl.load(cu + r); n = tl.load(cu + r + 1) - c0; s0 = tl.load(start + r)
    R: tl.constexpr = BQ * GS; row = tl.arange(0, R); i = b * BQ + row // GS; jh = sub * GS + (row % GS); h = g * GQ + jh; live = (i < n) & (jh < GQ); t = c0 + i; qa = s0 + i
    d = tl.arange(0, D); qt = tl.load(q + t[:, None] * q_t + h[:, None] * q_h + d[None, :], mask=live[:, None], other=0.0)
    m = tl.full((R,), -1e30, tl.float32); l = tl.zeros((R,), tl.float32); acc = tl.zeros((R, D), tl.float32)
    for k0 in range(0, NB, BK):
        j = k0 + tl.arange(0, BK); p = s0 + j; ok = j < n
        off = tl.load(bt + r * bt_stride + p // BS, mask=ok, other=0).to(tl.int64) * kv_b + g * kv_h + (p % BS) * kv_n
        kt = tl.load(kv + off[:, None] + d[None, :], mask=ok[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt)) * scale
        wd = tl.load(masks + t * NW + k0 // BK, mask=live, other=0)
        vis = ok[None, :] & (p[None, :] <= qa[:, None]) & (((wd[:, None] >> (j % BK)[None, :]) & 1) != 0)
        sc = tl.where(vis, sc, -float('inf')); mn = tl.maximum(m, tl.max(sc, 1)); a = tl.exp(m - mn); w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(kv + off[:, None] + D + d[None, :], mask=ok[:, None], other=0.0)
        acc = acc * a[:, None] + tl.dot(w.to(vt.dtype), vt); l = l * a + tl.sum(w, 1); m = mn
    l1 = tl.load(lse1 + h * lse_h + t, mask=live, other=0.0); x1 = tl.load(o1 + t[:, None] * o_t + h[:, None] * o_h + d[None, :], mask=live[:, None], other=0.0).to(tl.float32)
    l2 = m + tl.log(tl.where(live, l, 1.0)); mx = tl.maximum(l1, l2); a1 = tl.exp(l1 - mx); a2 = tl.exp(l2 - mx)
    res = (x1 * a1[:, None] + acc / tl.where(live, l, 1.0)[:, None] * a2[:, None]) / (a1 + a2)[:, None]
    tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d[None, :], res.to(out.dtype.element_ty), mask=live[:, None])


BQ, BK = 16, 32   # the kernel's tile: 16 tokens a program, at most 4 query heads per CTA to prevent register spills, 32 keys a chunk


def tree_part(q, kv_cache, block_table, masks, cu, start, o1, lse1, out, scale, most):
    T, H, D = q.shape; NBk, KVH, BS, D2 = kv_cache.shape; NB = -(-most // BK) * BK; assert o1.stride() == out.stride(), 'o1 and out must share their layout'
    assert masks.shape[1] * BK >= NB, 'a mask word for every key chunk'
    GQ = H // KVH; GS = min(triton.next_power_of_2(GQ), 4); NS = -(-GQ // GS)
    _tree_part[(cu.shape[0] - 1, KVH * NS, -(-most // BQ))](q, kv_cache, block_table, masks, cu, start, o1, lse1, out, scale, block_table.stride(0), kv_cache.stride(0), kv_cache.stride(1),
                                                             kv_cache.stride(2), q.stride(0), q.stride(1), out.stride(0), out.stride(1), lse1.stride(0), GQ, GS, NS, D, BS, BQ, BK, NB, masks.shape[1])
    return out


@triton.jit
def _tree_window(q, kv, bt, masks, cu, start, out, scale, window, bt_stride, kv_b, kv_h, kv_n, q_t, q_h, o_t, o_h,
                 GQ: tl.constexpr, GS: tl.constexpr, NS: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr, NB: tl.constexpr, NW: tl.constexpr):
    r = tl.program_id(0); gs = tl.program_id(1); g = gs // NS; sub = gs % NS; b = tl.program_id(2)
    c0 = tl.load(cu + r); n = tl.load(cu + r + 1) - c0; s0 = tl.load(start + r)
    R: tl.constexpr = BQ * GS; row = tl.arange(0, R); i = b * BQ + row // GS; jh = sub * GS + (row % GS); h = g * GQ + jh; live = (i < n) & (jh < GQ); t = c0 + i; qa = s0 + i
    d = tl.arange(0, D); qt = tl.load(q + t[:, None] * q_t + h[:, None] * q_h + d[None, :], mask=live[:, None], other=0.0)
    bits = tl.zeros((R,), tl.int32)
    for w in tl.static_range(NW):
        wd = tl.load(masks + t * NW + w, mask=live, other=0)
        for k in tl.static_range(32): bits += ((wd >> k) & 1) * ((w * 32 + k) <= i)
    lb = tl.maximum(s0 + bits - window, 0); lo = tl.min(tl.where(live, lb, s0)) // BK * BK
    m = tl.full((R,), -1e30, tl.float32); l = tl.zeros((R,), tl.float32); acc = tl.zeros((R, D), tl.float32)
    for k0 in range(lo, s0, BK):
        p = k0 + tl.arange(0, BK); ok = p < s0
        off = tl.load(bt + r * bt_stride + p // BS, mask=ok, other=0).to(tl.int64) * kv_b + g * kv_h + (p % BS) * kv_n
        kt = tl.load(kv + off[:, None] + d[None, :], mask=ok[:, None], other=0.0); sc = tl.dot(qt, tl.trans(kt)) * scale
        vis = ok[None, :] & (p[None, :] >= lb[:, None]) & live[:, None]
        sc = tl.where(vis, sc, -float('inf')); mn = tl.maximum(m, tl.max(sc, 1)); a = tl.exp(m - mn); wgt = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(kv + off[:, None] + D + d[None, :], mask=ok[:, None], other=0.0)
        acc = acc * a[:, None] + tl.dot(wgt.to(vt.dtype), vt); l = l * a + tl.sum(wgt, 1); m = mn
    for k0 in range(0, NB, BK):
        j = k0 + tl.arange(0, BK); p = s0 + j; ok = j < n
        off = tl.load(bt + r * bt_stride + p // BS, mask=ok, other=0).to(tl.int64) * kv_b + g * kv_h + (p % BS) * kv_n
        kt = tl.load(kv + off[:, None] + d[None, :], mask=ok[:, None], other=0.0); sc = tl.dot(qt, tl.trans(kt)) * scale
        wd = tl.load(masks + t * NW + k0 // BK, mask=live, other=0)
        vis = ok[None, :] & (p[None, :] <= qa[:, None]) & (((wd[:, None] >> (j % BK)[None, :]) & 1) != 0)
        sc = tl.where(vis, sc, -float('inf')); mn = tl.maximum(m, tl.max(sc, 1)); a = tl.exp(m - mn); wgt = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(kv + off[:, None] + D + d[None, :], mask=ok[:, None], other=0.0)
        acc = acc * a[:, None] + tl.dot(wgt.to(vt.dtype), vt); l = l * a + tl.sum(wgt, 1); m = mn
    res = acc / tl.where(live, l, 1.0)[:, None]
    tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d[None, :], res.to(out.dtype.element_ty), mask=live[:, None])


def tree_window(q, kv_cache, block_table, masks, cu, start, out, scale, most, window):
    T, H, D = q.shape; NBk, KVH, BS, D2 = kv_cache.shape; NB = -(-most // BK) * BK
    assert masks.shape[1] * BK >= NB, 'a mask word for every key chunk'
    GQ = H // KVH; GS = min(triton.next_power_of_2(GQ), 4); NS = -(-GQ // GS)
    _tree_window[(cu.shape[0] - 1, KVH * NS, -(-most // BQ))](q, kv_cache, block_table, masks, cu, start, out, scale, window, block_table.stride(0), kv_cache.stride(0), kv_cache.stride(1),
                                                               kv_cache.stride(2), q.stride(0), q.stride(1), out.stride(0), out.stride(1), GQ, GS, NS, D, BS, BQ, BK, NB, masks.shape[1])
    return out
