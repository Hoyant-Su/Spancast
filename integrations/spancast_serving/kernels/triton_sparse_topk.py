"""Fused Triton top-k and exact sparse-pointer mixed readout kernels for Spancast."""
import torch
import triton
import triton.language as tl


@triton.jit
def _row_top1_kernel(X_ptr, V_out_ptr, I_out_ptr, V_DIM, BLOCK_V: tl.constexpr):
    row = tl.program_id(0)
    base = row * V_DIM
    m1 = -1.0
    i1 = 0
    for off in range(0, V_DIM, BLOCK_V):
        cols = off + tl.arange(0, BLOCK_V)
        v = tl.load(X_ptr + base + cols, mask=cols < V_DIM, other=-1.0).to(tl.float32)
        tm1 = tl.max(v, axis=0)
        ti1 = tl.argmax(v, axis=0)
        better = tm1 > m1
        m1 = tl.where(better, tm1, m1)
        i1 = tl.where(better, off + ti1, i1)
    tl.store(V_out_ptr + row, m1)
    tl.store(I_out_ptr + row, i1.to(tl.int64))


@triton.jit
def _row_top2_kernel(X_ptr, V1_ptr, I1_ptr, V2_ptr, V_DIM, BLOCK_V: tl.constexpr):
    row = tl.program_id(0)
    base = row * V_DIM
    m1 = -1.0
    i1 = 0
    m2 = -1.0
    offs_b = tl.arange(0, BLOCK_V)
    for off in range(0, V_DIM, BLOCK_V):
        cols = off + offs_b
        v = tl.load(X_ptr + base + cols, mask=cols < V_DIM, other=-1.0).to(tl.float32)
        tm1 = tl.max(v, axis=0)
        ti1 = tl.argmax(v, axis=0)
        v_alt = tl.where(offs_b == ti1, -1.0, v)
        tm2 = tl.max(v_alt, axis=0)
        better = tm1 > m1
        m2 = tl.where(better, tl.maximum(m1, tm2), tl.maximum(m2, tm1))
        m1 = tl.where(better, tm1, m1)
        i1 = tl.where(better, off + ti1, i1)
    tl.store(V1_ptr + row, m1)
    tl.store(I1_ptr + row, i1.to(tl.int64))
    tl.store(V2_ptr + row, m2)


@torch.library.custom_op('spancast_serving::row_top1', mutates_args=())
def row_top1(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    xc = x.contiguous()
    Q, V = xc.shape
    v1 = torch.empty((Q,), device=xc.device, dtype=torch.float32)
    i1 = torch.empty((Q,), device=xc.device, dtype=torch.int64)
    _row_top1_kernel[(Q,)](xc, v1, i1, V, BLOCK_V=2048, num_warps=8)
    return v1, i1


@row_top1.register_fake
def _(x):
    return x.new_empty(x.shape[0], dtype=torch.float32), x.new_empty(x.shape[0], dtype=torch.int64)


@torch.library.custom_op('spancast_serving::row_top2', mutates_args=())
def row_top2(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xc = x.contiguous()
    Q, V = xc.shape
    v1 = torch.empty((Q,), device=xc.device, dtype=torch.float32)
    i1 = torch.empty((Q,), device=xc.device, dtype=torch.int64)
    v2 = torch.empty((Q,), device=xc.device, dtype=torch.float32)
    _row_top2_kernel[(Q,)](xc, v1, i1, v2, V, BLOCK_V=2048, num_warps=8)
    return v1, i1, v2


@row_top2.register_fake
def _(x):
    return (
        x.new_empty(x.shape[0], dtype=torch.float32),
        x.new_empty(x.shape[0], dtype=torch.int64),
        x.new_empty(x.shape[0], dtype=torch.float32),
    )


@triton.jit
def _sparse_mixed_topk_kernel(
    LOGITS_ptr, P_UNIQ_ptr, UNIQ_IDS_ptr, G_ptr, ACTIVE_ptr,
    V1_ptr, I1_ptr, V2_ptr,
    V_DIM, SPAN_DIM, U_COUNT_ptr,
    COMPUTE_TOP2: tl.constexpr,
    HAS_ACTIVE: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_S: tl.constexpr,
    K_PER_BATCH: tl.constexpr = 0,
):
 # Universal exact sparse-pointer mixed readout (shared by Official TF & native drafters):
 # Theorem: since p_ptr(v) == 0 for v not in S = {ids[:upto]}, exact global top-1 / top-2 of
 # P(v) = (1 - g) * softmax(z)_v + p_ptr(v) is GUARANTEED to lie in {v1_voc, v2_voc} U S!
 # Eliminates materializing (Q, V) FP32 softmax + (Q, V) scatter_add_ + (Q, V) top1/top2 scans!
    row = tl.program_id(0)
    if HAS_ACTIVE:
        if tl.load(ACTIVE_ptr + row) == 0:
            tl.store(V1_ptr + row, 0.0)
            tl.store(I1_ptr + row, tl.cast(0, tl.int64))
            if COMPUTE_TOP2:
                tl.store(V2_ptr + row, 0.0)
            return
    base_l = row * V_DIM
    g_val = tl.load(G_ptr + row).to(tl.float32)
    one_mg = 1.0 - g_val
    LOG2E: tl.constexpr = 1.4426950408889634

 # Pass 1: single read of BF16 logits (V_DIM) -> online LSE (EX2) + lazy-argmax vocab top-2
    m_max = -1.0e30
    sum_e = 0.0
    z1 = -1.0e30
    v1 = 0
    z2 = -1.0e30
    v2 = 0
    offs_b = tl.arange(0, BLOCK_V)
    for off in range(0, V_DIM, BLOCK_V):
        cols = off + offs_b
        mask = cols < V_DIM
        z = tl.load(LOGITS_ptr + base_l + cols, mask=mask, other=-1.0e30).to(tl.float32)
        tm1 = tl.max(z, axis=0)
        new_m = tl.maximum(m_max, tm1)
        sum_e = sum_e * tl.exp2((m_max - new_m) * LOG2E) + tl.sum(tl.where(mask, tl.exp2((z - new_m) * LOG2E), 0.0), axis=0)
        m_max = new_m

        if COMPUTE_TOP2:
            if tm1 > z2:
                ti1 = tl.argmax(z, axis=0)
                if tm1 > z1:
                    z_alt = tl.where(offs_b == ti1, -1.0e30, z)
                    tm2 = tl.max(z_alt, axis=0)
                    if z1 >= tm2:
                        z2 = z1
                        v2 = v1
                    else:
                        z2 = tm2
                        v2 = off + tl.argmax(z_alt, axis=0)
                    z1 = tm1
                    v1 = off + ti1
                else:
                    z2 = tm1
                    v2 = off + ti1
        else:
            if tm1 > z1:
                z1 = tm1
                v1 = off + tl.argmax(z, axis=0)

    lse = m_max + tl.log(sum_e)

 # Pass 2: vectorized scan over unique pointer tokens S (only <= span tokens, 32x smaller than V!)
    b_idx = (row // K_PER_BATCH) if K_PER_BATCH > 0 else 0
    u_cnt = tl.load(U_COUNT_ptr + b_idx)
    uid_base = b_idx * SPAN_DIM
    base_p = row * SPAN_DIM
    p1_best = -1.0
    i1_best = 0
    p2_best = -1.0
    seen_v1 = 0
    seen_v2 = 0
    offs_s = tl.arange(0, BLOCK_S)
    for soff in range(0, SPAN_DIM, BLOCK_S):
        scols = soff + offs_s
        smask = (scols < SPAN_DIM) & (scols < u_cnt)
        uid = tl.load(UNIQ_IDS_ptr + uid_base + scols, mask=smask, other=0).to(tl.int32)
        p_ptr = tl.load(P_UNIQ_ptr + base_p + scols, mask=smask, other=0.0).to(tl.float32)
        z_u = tl.load(LOGITS_ptr + base_l + uid, mask=smask, other=-1.0e30).to(tl.float32)
        prob_u = tl.where(smask, p_ptr + one_mg * tl.exp2((z_u - lse) * LOG2E), -1.0)

        seen_v1 += tl.sum((smask & (uid == v1)).to(tl.int32), axis=0)
        if COMPUTE_TOP2:
            seen_v2 += tl.sum((smask & (uid == v2)).to(tl.int32), axis=0)

        pm1 = tl.max(prob_u, axis=0)
        if pm1 > p2_best:
            pi1_loc = tl.argmax(prob_u, axis=0)
            pi1_id = tl.sum(tl.where(offs_s == pi1_loc, uid, 0), axis=0)
            if COMPUTE_TOP2:
                prob_alt = tl.where(offs_s == pi1_loc, -1.0, prob_u)
                pm2 = tl.max(prob_alt, axis=0)
                better = (pm1 > p1_best) | ((pm1 == p1_best) & (pi1_id < i1_best))
                p2_best = tl.where(better, tl.maximum(p1_best, pm2), tl.maximum(p2_best, pm1))
                p1_best = tl.where(better, pm1, p1_best)
                i1_best = tl.where(better, pi1_id, i1_best)
            else:
                better = (pm1 > p1_best) | ((pm1 == p1_best) & (pi1_id < i1_best))
                p1_best = tl.where(better, pm1, p1_best)
                i1_best = tl.where(better, pi1_id, i1_best)

 # Merge v1 (if not in S) and v2 (if COMPUTE_TOP2 and not in S)
    pv1 = one_mg * tl.exp2((z1 - lse) * LOG2E)
    if seen_v1 == 0:
        b1 = (pv1 > p1_best) | ((pv1 == p1_best) & (v1 < i1_best))
        if COMPUTE_TOP2:
            p2_best = tl.where(b1, p1_best, tl.maximum(p2_best, pv1))
        p1_best = tl.where(b1, pv1, p1_best)
        i1_best = tl.where(b1, v1, i1_best)

    if COMPUTE_TOP2:
        pv2 = one_mg * tl.exp2((z2 - lse) * LOG2E)
        if seen_v2 == 0:
            b2 = (pv2 > p1_best) | ((pv2 == p1_best) & (v2 < i1_best))
            p2_best = tl.where(b2, p1_best, tl.maximum(p2_best, pv2))
            p1_best = tl.where(b2, pv2, p1_best)
            i1_best = tl.where(b2, v2, i1_best)

    tl.store(V1_ptr + row, p1_best)
    tl.store(I1_ptr + row, i1_best.to(tl.int64))
    if COMPUTE_TOP2:
        tl.store(V2_ptr + row, p2_best)


@torch.library.custom_op('spancast_serving::sparse_mixed_top1', mutates_args=())
def sparse_mixed_top1(
    logits: torch.Tensor, p_uniq: torch.Tensor, uniq_ids: torch.Tensor, g: torch.Tensor, u_count: torch.Tensor,
    active: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    lc = logits.contiguous()
    pc = p_uniq.contiguous()
    uc = uniq_ids.contiguous()
    gc = g.contiguous()
    has_act = active is not None
    ac = active.contiguous() if has_act else gc
    Q, V = lc.shape
    S = pc.shape[1]
    v1 = torch.empty((Q,), device=lc.device, dtype=torch.float32)
    i1 = torch.empty((Q,), device=lc.device, dtype=torch.int64)
    block_s = 256 if S <= 256 else (512 if S <= 512 else 1024)
    _sparse_mixed_topk_kernel[(Q,)](
        lc, pc, uc, gc, ac, v1, i1, v1, V, S, u_count,
        COMPUTE_TOP2=False, HAS_ACTIVE=has_act, BLOCK_V=2048, BLOCK_S=block_s, num_warps=4,
    )
    return v1, i1


@sparse_mixed_top1.register_fake
def _(logits, p_uniq, uniq_ids, g, u_count, active=None):
    return logits.new_empty(logits.shape[0], dtype=torch.float32), logits.new_empty(logits.shape[0], dtype=torch.int64)


@torch.library.custom_op('spancast_serving::sparse_mixed_top2', mutates_args=())
def sparse_mixed_top2(
    logits: torch.Tensor, p_uniq: torch.Tensor, uniq_ids: torch.Tensor, g: torch.Tensor, u_count: torch.Tensor,
    active: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lc = logits.contiguous()
    pc = p_uniq.contiguous()
    uc = uniq_ids.contiguous()
    gc = g.contiguous()
    has_act = active is not None
    ac = active.contiguous() if has_act else gc
    Q, V = lc.shape
    S = pc.shape[1]
    v1 = torch.empty((Q,), device=lc.device, dtype=torch.float32)
    i1 = torch.empty((Q,), device=lc.device, dtype=torch.int64)
    v2 = torch.empty((Q,), device=lc.device, dtype=torch.float32)
    block_s = 256 if S <= 256 else (512 if S <= 512 else 1024)
    _sparse_mixed_topk_kernel[(Q,)](
        lc, pc, uc, gc, ac, v1, i1, v2, V, S, u_count,
        COMPUTE_TOP2=True, HAS_ACTIVE=has_act, BLOCK_V=2048, BLOCK_S=block_s, num_warps=4,
    )
    return v1, i1, v2


@sparse_mixed_top2.register_fake
def _(logits, p_uniq, uniq_ids, g, u_count, active=None):
    return (
        logits.new_empty(logits.shape[0], dtype=torch.float32),
        logits.new_empty(logits.shape[0], dtype=torch.int64),
        logits.new_empty(logits.shape[0], dtype=torch.float32),
    )


@torch.library.custom_op('spancast_serving::sparse_mixed_top1_batched', mutates_args=())
def sparse_mixed_top1_batched(
    logits: torch.Tensor,
    p_uniq: torch.Tensor,
    uniq_ids: torch.Tensor,
    g: torch.Tensor,
    u_count: torch.Tensor,
    k_per_batch: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    lc = logits.contiguous()
    pc = p_uniq.contiguous()
    uc = uniq_ids.contiguous()
    gc = g.contiguous()
    ucc = u_count.contiguous()
    Q, V = lc.shape
    S = pc.shape[1]
    v1 = torch.empty((Q,), device=lc.device, dtype=torch.float32)
    i1 = torch.empty((Q,), device=lc.device, dtype=torch.int64)
    block_s = 256 if S <= 256 else (512 if S <= 512 else 1024)
    _sparse_mixed_topk_kernel[(Q,)](
        lc, pc, uc, gc, gc, v1, i1, v1, V, S, ucc,
        COMPUTE_TOP2=False, HAS_ACTIVE=False, BLOCK_V=2048, BLOCK_S=block_s,
        K_PER_BATCH=int(k_per_batch), num_warps=4,
    )
    return v1, i1


@sparse_mixed_top1_batched.register_fake
def _(logits, p_uniq, uniq_ids, g, u_count, k_per_batch):
    return logits.new_empty(logits.shape[0], dtype=torch.float32), logits.new_empty(logits.shape[0], dtype=torch.int64)
