"""Fused Triton kernels for Null-Key Attention (prefix and draft).

Augments causal prefix and draft attention with a learned zero-value null key,
eliminating attention-sink mass on novel tokens while preserving sharp verbatim
retrieval on repeated spans.
"""
import math
import torch
import triton
import triton.language as tl

# 1. Null-Key Attention (Causal Prefix)
#    w_ij = exp(gamma * <q_hat_i, k_hat_j>/sqrt(dk) - tau_i) / (1 + sum_{m<=i} exp(...))
# ==============================================================================

@triton.jit
def _null_key_pref_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, TAU_ptr, GAMMA_ptr, OUT_ptr, LSE_ptr,
    T, H,
    inv_sqrt_dk: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    h_idx = pid_bh % H

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_dk = tl.arange(0, DK)
    mask_m = offs_m < T
    bh_td = pid_bh * T * DK
    bh_t = pid_bh * T

    q = tl.load(Q_ptr + bh_td + offs_m[:, None] * DK + offs_dk[None, :], mask=mask_m[:, None], other=0.0)
    tau = tl.load(TAU_ptr + bh_t + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    gamma = tl.load(GAMMA_ptr + h_idx).to(tl.float32) * inv_sqrt_dk

    # Unit null-key initialization: s_null = 0.0 -> exp(0.0) = 1.0
    m_i = tl.zeros([BM], dtype=tl.float32)
    l_i = tl.full([BM], 1.0, dtype=tl.float32)
    acc = tl.zeros([BM, DK], dtype=tl.float32)

    end_n = tl.minimum((pid_m + 1) * BM, T)
    for start_n in range(0, end_n, BN):
        offs_n = start_n + tl.arange(0, BN)
        mask_n = offs_n < T
        k = tl.load(K_ptr + bh_td + offs_n[:, None] * DK + offs_dk[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(V_ptr + bh_td + offs_n[:, None] * DK + offs_dk[None, :], mask=mask_n[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k)).to(tl.float32)
        valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
        s = tl.where(valid, gamma * qk - tau[:, None], -1.0e9)

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        sc = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(s - m_new[:, None]), 0.0)

        l_i = l_i * sc + tl.sum(p, axis=1)
        acc = acc * sc[:, None] + tl.dot(p.to(v.dtype), v).to(tl.float32)
        m_i = m_new

    out = acc / l_i[:, None]
    lse = m_i + tl.log(l_i)
    tl.store(OUT_ptr + bh_td + offs_m[:, None] * DK + offs_dk[None, :], out.to(OUT_ptr.dtype.element_ty), mask=mask_m[:, None])
    tl.store(LSE_ptr + bh_t + offs_m, lse, mask=mask_m)


@triton.jit
def _null_key_pref_bwd_dq_kernel(
    Q_ptr, K_ptr, V_ptr, TAU_ptr, GAMMA_ptr, OUT_ptr, DOUT_ptr, LSE_ptr,
    DQ_ptr, DTAU_ptr, DGAMMA_ptr,
    T, H,
    inv_sqrt_dk: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    h_idx = pid_bh % H

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_dk = tl.arange(0, DK)
    mask_m = offs_m < T
    bh_td = pid_bh * T * DK
    bh_t = pid_bh * T

    q = tl.load(Q_ptr + bh_td + offs_m[:, None] * DK + offs_dk[None, :], mask=mask_m[:, None], other=0.0)
    tau = tl.load(TAU_ptr + bh_t + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    out = tl.load(OUT_ptr + bh_td + offs_m[:, None] * DK + offs_dk[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
    dout_f = tl.load(DOUT_ptr + bh_td + offs_m[:, None] * DK + offs_dk[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
    dout = dout_f.to(q.dtype)
    lse = tl.load(LSE_ptr + bh_t + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    gamma = tl.load(GAMMA_ptr + h_idx).to(tl.float32) * inv_sqrt_dk

    D_i = tl.sum(dout_f * out, axis=1)
    dq = tl.zeros([BM, DK], dtype=tl.float32)
    dtau = tl.zeros([BM], dtype=tl.float32)
    dg_acc = 0.0

    end_n = tl.minimum((pid_m + 1) * BM, T)
    for start_n in range(0, end_n, BN):
        offs_n = start_n + tl.arange(0, BN)
        mask_n = offs_n < T
        k = tl.load(K_ptr + bh_td + offs_n[:, None] * DK + offs_dk[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(V_ptr + bh_td + offs_n[:, None] * DK + offs_dk[None, :], mask=mask_n[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k)).to(tl.float32)
        valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
        s = gamma * qk - tau[:, None]
        w = tl.where(valid, tl.exp(s - lse[:, None]), 0.0)

        dv_dot = tl.dot(dout, tl.trans(v)).to(tl.float32)
        ds = w * (dv_dot - D_i[:, None])

        dq += gamma * tl.dot(ds.to(k.dtype), k).to(tl.float32)
        dtau -= tl.sum(ds, axis=1)
        dg_acc += tl.sum(ds * qk) * inv_sqrt_dk

    tl.store(DQ_ptr + bh_td + offs_m[:, None] * DK + offs_dk[None, :], dq.to(DQ_ptr.dtype.element_ty), mask=mask_m[:, None])
    tl.store(DTAU_ptr + bh_t + offs_m, dtau.to(DTAU_ptr.dtype.element_ty), mask=mask_m)
    tl.atomic_add(DGAMMA_ptr + h_idx, dg_acc)


@triton.jit
def _null_key_pref_bwd_dkv_kernel(
    Q_ptr, K_ptr, V_ptr, TAU_ptr, GAMMA_ptr, OUT_ptr, DOUT_ptr, LSE_ptr,
    DK_ptr, DV_ptr,
    T, H,
    inv_sqrt_dk: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    h_idx = pid_bh % H

    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_dk = tl.arange(0, DK)
    mask_n = offs_n < T
    bh_td = pid_bh * T * DK
    bh_t = pid_bh * T

    k = tl.load(K_ptr + bh_td + offs_n[:, None] * DK + offs_dk[None, :], mask=mask_n[:, None], other=0.0)
    v = tl.load(V_ptr + bh_td + offs_n[:, None] * DK + offs_dk[None, :], mask=mask_n[:, None], other=0.0)
    gamma = tl.load(GAMMA_ptr + h_idx).to(tl.float32) * inv_sqrt_dk

    dk = tl.zeros([BN, DK], dtype=tl.float32)
    dv = tl.zeros([BN, DK], dtype=tl.float32)

    start_m0 = (pid_n * BN // BM) * BM
    for start_m in range(start_m0, T, BM):
        offs_m = start_m + tl.arange(0, BM)
        mask_m = offs_m < T
        q = tl.load(Q_ptr + bh_td + offs_m[:, None] * DK + offs_dk[None, :], mask=mask_m[:, None], other=0.0)
        tau = tl.load(TAU_ptr + bh_t + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        out = tl.load(OUT_ptr + bh_td + offs_m[:, None] * DK + offs_dk[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
        dout_f = tl.load(DOUT_ptr + bh_td + offs_m[:, None] * DK + offs_dk[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
        dout = dout_f.to(q.dtype)
        lse = tl.load(LSE_ptr + bh_t + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        D_i = tl.sum(dout_f * out, axis=1)

        qk = tl.dot(q, tl.trans(k)).to(tl.float32)
        valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
        s = gamma * qk - tau[:, None]
        w = tl.where(valid, tl.exp(s - lse[:, None]), 0.0)

        dv_dot = tl.dot(dout, tl.trans(v)).to(tl.float32)
        ds = w * (dv_dot - D_i[:, None])

        dv += tl.dot(tl.trans(w.to(dout.dtype)), dout).to(tl.float32)
        dk += gamma * tl.dot(tl.trans(ds.to(q.dtype)), q).to(tl.float32)

    tl.store(DK_ptr + bh_td + offs_n[:, None] * DK + offs_dk[None, :], dk.to(DK_ptr.dtype.element_ty), mask=mask_n[:, None])
    tl.store(DV_ptr + bh_td + offs_n[:, None] * DK + offs_dk[None, :], dv.to(DV_ptr.dtype.element_ty), mask=mask_n[:, None])


def _null_key_prefix_ref(q, k, v, tau, gamma):
    B, H, T, DK = q.shape
    inv_s = 1.0 / math.sqrt(float(DK))
    dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    q32, k32, v32 = q.to(dt), k.to(dt), v.to(dt)
    qk = torch.matmul(q32, k32.transpose(-2, -1)) * inv_s
    pos = torch.arange(T, device=q.device)
    valid = pos[None, :] <= pos[:, None]
    s = gamma.to(dt)[None, :, None, None] * qk - tau.to(dt)[..., None]
    s_mask = torch.where(valid[None, None], s, torch.full_like(s, -1.0e9))
    m_max = torch.clamp_min(s_mask.max(dim=-1).values, 0.0)
    exp_s = torch.where(valid[None, None], torch.exp(s_mask - m_max[..., None]), torch.zeros_like(s_mask))
    denom = torch.exp(-m_max) + exp_s.sum(dim=-1)
    out = torch.matmul(exp_s, v32) / denom[..., None]
    lse = m_max + torch.log(denom)
    return out.to(v.dtype), lse


@torch.library.custom_op("spancast_serving::null_key_prefix_fwd", mutates_args=())
def _null_key_prefix_fwd_op(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, tau: torch.Tensor, gamma: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = v.dtype
    q_c, k_c, v_c = q.to(dt).contiguous(), k.to(dt).contiguous(), v.contiguous()
    tau_c = tau.contiguous()
    g_c = gamma.contiguous().float()
    B, H, T, DK = q_c.shape
    out = torch.empty_like(v_c)
    lse = torch.empty((B, H, T), device=q_c.device, dtype=torch.float32)
    BM, BN = 64, 64
    _null_key_pref_fwd_kernel[(triton.cdiv(T, BM), B * H)](
        q_c, k_c, v_c, tau_c, g_c, out, lse,
        T, H, inv_sqrt_dk=1.0 / math.sqrt(float(DK)), BM=BM, BN=BN, DK=DK, num_warps=4,
    )
    return out, lse


@_null_key_prefix_fwd_op.register_fake
def _(q, k, v, tau, gamma):
    return v.new_empty(v.shape), q.new_empty((q.shape[0], q.shape[1], q.shape[2]), dtype=torch.float32)


@torch.library.custom_op("spancast_serving::null_key_prefix_bwd", mutates_args=())
def _null_key_prefix_bwd_op(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, tau: torch.Tensor, gamma: torch.Tensor,
    out: torch.Tensor, lse: torch.Tensor, dout: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = v.dtype
    q_c, k_c, v_c = q.to(dt).contiguous(), k.to(dt).contiguous(), v.contiguous()
    tau_c = tau.contiguous()
    g_c = gamma.contiguous().float()
    dout_c = dout.contiguous()
    B, H, T, DK = q_c.shape
    dq, dk, dv = torch.empty_like(q_c), torch.empty_like(k_c), torch.empty_like(v_c)
    dtau = torch.empty_like(tau_c)
    dg = torch.zeros_like(g_c)
    BM, BN = 64, 64
    _null_key_pref_bwd_dq_kernel[(triton.cdiv(T, BM), B * H)](
        q_c, k_c, v_c, tau_c, g_c, out, dout_c, lse,
        dq, dtau, dg,
        T, H, inv_sqrt_dk=1.0 / math.sqrt(float(DK)), BM=BM, BN=BN, DK=DK, num_warps=4,
    )
    _null_key_pref_bwd_dkv_kernel[(triton.cdiv(T, BN), B * H)](
        q_c, k_c, v_c, tau_c, g_c, out, dout_c, lse,
        dk, dv,
        T, H, inv_sqrt_dk=1.0 / math.sqrt(float(DK)), BM=BM, BN=BN, DK=DK, num_warps=4,
    )
    return dq.to(q.dtype), dk.to(k.dtype), dv, dtau, dg.to(gamma.dtype)


@_null_key_prefix_bwd_op.register_fake
def _(q, k, v, tau, gamma, out, lse, dout):
    return q.new_empty(q.shape), k.new_empty(k.shape), v.new_empty(v.shape), tau.new_empty(tau.shape), gamma.new_empty(gamma.shape)


def _null_key_prefix_setup_context(ctx, inputs, output):
    q, k, v, tau, gamma = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, tau, gamma, out, lse)


def _null_key_prefix_backward(ctx, dout, dlse):
    q, k, v, tau, gamma, out, lse = ctx.saved_tensors
    return _null_key_prefix_bwd_op(q, k, v, tau, gamma, out, lse, dout)


_null_key_prefix_fwd_op.register_autograd(_null_key_prefix_backward, setup_context=_null_key_prefix_setup_context)


def null_key_prefix_attn(q, k, v, tau, gamma):
    if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16, torch.float32) and q.shape[-1] == 64:
        dt = v.dtype
        return _null_key_prefix_fwd_op(q.to(dt).contiguous(), k.to(dt).contiguous(), v.contiguous(), tau.contiguous(), gamma.contiguous())
    return _null_key_prefix_ref(q, k, v, tau, gamma)


# ==============================================================================
# 3. Null-Key Attention (Draft -> Prefix, returns (out_pref, lse_pref))
#    Exact backward handles BOTH dout_pref AND dlse_pref (for seamless Row-1/Cal LSE merge!)
# ==============================================================================

@triton.jit
def _null_key_draft_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, TAU_ptr, PTS_ptr, GAMMA_ptr, OUT_ptr, LSE_ptr,
    B, P, H, K_len, T,
    inv_sqrt_dk: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    DK: tl.constexpr,
):
    pid_bp = tl.program_id(0)
    h_idx = tl.program_id(1)
    b_idx = pid_bp // P
    p_idx = pid_bp % P

    anchor = tl.load(PTS_ptr + p_idx)
    offs_k = tl.arange(0, BK)
    offs_dk = tl.arange(0, DK)
    mask_k = offs_k < K_len

    q_base = (pid_bp * H + h_idx) * (K_len * DK)
    t_base = (pid_bp * H + h_idx) * K_len
    kv_base = (b_idx * H + h_idx) * (T * DK)

    q = tl.load(Q_ptr + q_base + offs_k[:, None] * DK + offs_dk[None, :], mask=mask_k[:, None], other=0.0)
    tau = tl.load(TAU_ptr + t_base + offs_k, mask=mask_k, other=0.0).to(tl.float32)
    gamma = tl.load(GAMMA_ptr + h_idx).to(tl.float32) * inv_sqrt_dk

    m_i = tl.zeros([BK], dtype=tl.float32)
    l_i = tl.full([BK], 1.0, dtype=tl.float32)
    acc = tl.zeros([BK, DK], dtype=tl.float32)

    for start_n in range(0, anchor + 1, BN):
        offs_n = start_n + tl.arange(0, BN)
        mask_n = offs_n <= anchor
        k = tl.load(K_ptr + kv_base + offs_n[:, None] * DK + offs_dk[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(V_ptr + kv_base + offs_n[:, None] * DK + offs_dk[None, :], mask=mask_n[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k)).to(tl.float32)
        valid = mask_k[:, None] & mask_n[None, :]
        s = tl.where(valid, gamma * qk - tau[:, None], -1.0e9)

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        sc = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(s - m_new[:, None]), 0.0)

        l_i = l_i * sc + tl.sum(p, axis=1)
        acc = acc * sc[:, None] + tl.dot(p.to(v.dtype), v).to(tl.float32)
        m_i = m_new

    out = acc / l_i[:, None]
    lse = m_i + tl.log(l_i)
    tl.store(OUT_ptr + q_base + offs_k[:, None] * DK + offs_dk[None, :], out.to(OUT_ptr.dtype.element_ty), mask=mask_k[:, None])
    tl.store(LSE_ptr + t_base + offs_k, lse, mask=mask_k)


@triton.jit
def _null_key_draft_splitk_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, TAU_ptr, PTS_ptr, GAMMA_ptr, PO_ptr, PM_ptr, PL_ptr,
    B, P, H, K_len, T,
    inv_sqrt_dk: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    DK: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    pid_bp = tl.program_id(0)
    h_idx = tl.program_id(1)
    s_idx = tl.program_id(2)
    b_idx = pid_bp // P
    p_idx = pid_bp % P

    anchor = tl.load(PTS_ptr + p_idx)
    total_blocks = (anchor + BN) // BN
    blocks_per_split = (total_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    b_start = s_idx * blocks_per_split
    b_end = tl.minimum(b_start + blocks_per_split, total_blocks)

    offs_k = tl.arange(0, BK)
    offs_dk = tl.arange(0, DK)
    mask_k = offs_k < K_len

    po_base = ((pid_bp * H + h_idx) * NUM_SPLITS + s_idx) * (K_len * DK)
    pm_base = ((pid_bp * H + h_idx) * NUM_SPLITS + s_idx) * K_len

    if b_start >= b_end:
        tl.store(PO_ptr + po_base + offs_k[:, None] * DK + offs_dk[None, :], tl.zeros([BK, DK], dtype=tl.float32), mask=mask_k[:, None])
        tl.store(PM_ptr + pm_base + offs_k, tl.full([BK], -1.0e9, dtype=tl.float32), mask=mask_k)
        tl.store(PL_ptr + pm_base + offs_k, tl.zeros([BK], dtype=tl.float32), mask=mask_k)
        return

    q_base = (pid_bp * H + h_idx) * (K_len * DK)
    t_base = (pid_bp * H + h_idx) * K_len
    kv_base = (b_idx * H + h_idx) * (T * DK)

    q = tl.load(Q_ptr + q_base + offs_k[:, None] * DK + offs_dk[None, :], mask=mask_k[:, None], other=0.0)
    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453
    tau_l2 = tl.load(TAU_ptr + t_base + offs_k, mask=mask_k, other=0.0).to(tl.float32) * LOG2E
    gamma_l2 = tl.load(GAMMA_ptr + h_idx).to(tl.float32) * (inv_sqrt_dk * LOG2E)

    m_i = tl.full([BK], -1.0e9, dtype=tl.float32)
    l_i = tl.zeros([BK], dtype=tl.float32)
    acc = tl.zeros([BK, DK], dtype=tl.float32)

    for blk in range(b_start, b_end):
        start_n = blk * BN
        offs_n = start_n + tl.arange(0, BN)
        mask_n = offs_n <= anchor
        k = tl.load(K_ptr + kv_base + offs_n[:, None] * DK + offs_dk[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(V_ptr + kv_base + offs_n[:, None] * DK + offs_dk[None, :], mask=mask_n[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k)).to(tl.float32)
        valid = mask_k[:, None] & mask_n[None, :]
        s = tl.where(valid, gamma_l2 * qk - tau_l2[:, None], -1.0e9)

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        sc = tl.exp2(m_i - m_new)
        p = tl.where(valid, tl.exp2(s - m_new[:, None]), 0.0)

        l_i = l_i * sc + tl.sum(p, axis=1)
        acc = acc * sc[:, None] + tl.dot(p.to(v.dtype), v).to(tl.float32)
        m_i = m_new

    tl.store(PO_ptr + po_base + offs_k[:, None] * DK + offs_dk[None, :], acc, mask=mask_k[:, None])
    tl.store(PM_ptr + pm_base + offs_k, m_i * LN2, mask=mask_k)
    tl.store(PL_ptr + pm_base + offs_k, l_i, mask=mask_k)


@triton.jit
def _null_key_draft_bwd_dq_kernel(
    Q_ptr, K_ptr, V_ptr, TAU_ptr, PTS_ptr, GAMMA_ptr, OUT_ptr, DOUT_ptr, LSE_ptr, DLSE_ptr,
    DQ_ptr, DTAU_ptr, DGAMMA_ptr,
    B, P, H, K_len, T,
    inv_sqrt_dk: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    DK: tl.constexpr,
):
    pid_bp = tl.program_id(0)
    h_idx = tl.program_id(1)
    b_idx = pid_bp // P
    p_idx = pid_bp % P

    anchor = tl.load(PTS_ptr + p_idx)
    offs_k = tl.arange(0, BK)
    offs_dk = tl.arange(0, DK)
    mask_k = offs_k < K_len

    q_base = (pid_bp * H + h_idx) * (K_len * DK)
    t_base = (pid_bp * H + h_idx) * K_len
    kv_base = (b_idx * H + h_idx) * (T * DK)

    q = tl.load(Q_ptr + q_base + offs_k[:, None] * DK + offs_dk[None, :], mask=mask_k[:, None], other=0.0)
    tau = tl.load(TAU_ptr + t_base + offs_k, mask=mask_k, other=0.0).to(tl.float32)
    out = tl.load(OUT_ptr + q_base + offs_k[:, None] * DK + offs_dk[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
    dout_f = tl.load(DOUT_ptr + q_base + offs_k[:, None] * DK + offs_dk[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
    dout = dout_f.to(q.dtype)
    lse = tl.load(LSE_ptr + t_base + offs_k, mask=mask_k, other=0.0).to(tl.float32)
    dlse = tl.load(DLSE_ptr + t_base + offs_k, mask=mask_k, other=0.0).to(tl.float32)
    gamma = tl.load(GAMMA_ptr + h_idx).to(tl.float32) * inv_sqrt_dk

    # dL/ds_ij = w_ij * (<dout_i, v_j> - <dout_i, out_i> + dlse_i)
    D_adj = tl.sum(dout_f * out, axis=1) - dlse
    dq = tl.zeros([BK, DK], dtype=tl.float32)
    dtau = tl.zeros([BK], dtype=tl.float32)
    dg_acc = 0.0

    for start_n in range(0, anchor + 1, BN):
        offs_n = start_n + tl.arange(0, BN)
        mask_n = offs_n <= anchor
        k = tl.load(K_ptr + kv_base + offs_n[:, None] * DK + offs_dk[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(V_ptr + kv_base + offs_n[:, None] * DK + offs_dk[None, :], mask=mask_n[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k)).to(tl.float32)
        valid = mask_k[:, None] & mask_n[None, :]
        s = gamma * qk - tau[:, None]
        w = tl.where(valid, tl.exp(s - lse[:, None]), 0.0)

        dv_dot = tl.dot(dout, tl.trans(v)).to(tl.float32)
        ds = w * (dv_dot - D_adj[:, None])

        dq += gamma * tl.dot(ds.to(k.dtype), k).to(tl.float32)
        dtau -= tl.sum(ds, axis=1)
        dg_acc += tl.sum(ds * qk) * inv_sqrt_dk

    tl.store(DQ_ptr + q_base + offs_k[:, None] * DK + offs_dk[None, :], dq.to(DQ_ptr.dtype.element_ty), mask=mask_k[:, None])
    tl.store(DTAU_ptr + t_base + offs_k, dtau.to(DTAU_ptr.dtype.element_ty), mask=mask_k)
    tl.atomic_add(DGAMMA_ptr + h_idx, dg_acc)


@triton.jit
def _null_key_draft_bwd_dkv_kernel(
    Q_ptr, K_ptr, V_ptr, TAU_ptr, PTS_ptr, GAMMA_ptr, OUT_ptr, DOUT_ptr, LSE_ptr, DLSE_ptr,
    DK_ptr, DV_ptr,
    B, P, H, K_len, T,
    inv_sqrt_dk: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    DK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b_idx = pid_bh // H
    h_idx = pid_bh % H

    start_n = pid_n * BN
    offs_n = start_n + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    offs_dk = tl.arange(0, DK)
    mask_n_t = offs_n < T
    mask_k = offs_k < K_len

    kv_base = pid_bh * (T * DK)
    k = tl.load(K_ptr + kv_base + offs_n[:, None] * DK + offs_dk[None, :], mask=mask_n_t[:, None], other=0.0)
    v = tl.load(V_ptr + kv_base + offs_n[:, None] * DK + offs_dk[None, :], mask=mask_n_t[:, None], other=0.0)
    gamma = tl.load(GAMMA_ptr + h_idx).to(tl.float32) * inv_sqrt_dk

    dk = tl.zeros([BN, DK], dtype=tl.float32)
    dv = tl.zeros([BN, DK], dtype=tl.float32)

    for p_idx in range(P):
        anchor = tl.load(PTS_ptr + p_idx)
        if anchor >= start_n:
            mask_n = offs_n <= anchor
            pid_bp = b_idx * P + p_idx
            q_base = (pid_bp * H + h_idx) * (K_len * DK)
            t_base = (pid_bp * H + h_idx) * K_len

            q = tl.load(Q_ptr + q_base + offs_k[:, None] * DK + offs_dk[None, :], mask=mask_k[:, None], other=0.0)
            tau = tl.load(TAU_ptr + t_base + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            out = tl.load(OUT_ptr + q_base + offs_k[:, None] * DK + offs_dk[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
            dout_f = tl.load(DOUT_ptr + q_base + offs_k[:, None] * DK + offs_dk[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
            dout = dout_f.to(q.dtype)
            lse = tl.load(LSE_ptr + t_base + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            dlse = tl.load(DLSE_ptr + t_base + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            D_adj = tl.sum(dout_f * out, axis=1) - dlse

            qk = tl.dot(q, tl.trans(k)).to(tl.float32)
            valid = mask_k[:, None] & mask_n[None, :]
            s = gamma * qk - tau[:, None]
            w = tl.where(valid, tl.exp(s - lse[:, None]), 0.0)

            dv_dot = tl.dot(dout, tl.trans(v)).to(tl.float32)
            ds = w * (dv_dot - D_adj[:, None])

            dv += tl.dot(tl.trans(w.to(dout.dtype)), dout).to(tl.float32)
            dk += gamma * tl.dot(tl.trans(ds.to(q.dtype)), q).to(tl.float32)

    tl.store(DK_ptr + kv_base + offs_n[:, None] * DK + offs_dk[None, :], dk.to(DK_ptr.dtype.element_ty), mask=mask_n_t[:, None])
    tl.store(DV_ptr + kv_base + offs_n[:, None] * DK + offs_dk[None, :], dv.to(DV_ptr.dtype.element_ty), mask=mask_n_t[:, None])


def _null_key_draft_ref(q, k, v, tau, points, gamma):
    B, P, H, K_len, DK = q.shape
    T = k.shape[2]
    inv_s = 1.0 / math.sqrt(float(DK))
    dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    q32, k32, v32 = q.to(dt), k.to(dt), v.to(dt)
    qk = torch.einsum("bphkd,bhtd->bphkt", q32, k32) * inv_s
    t_idx = torch.arange(T, device=q.device)
    valid = t_idx[None, None, :] <= points[:, None, None]
    s = gamma.to(dt)[None, None, :, None, None] * qk - tau.to(dt)[..., None]
    s_mask = torch.where(valid[None, :, None], s, torch.full_like(s, -1.0e9))
    m_max = torch.clamp_min(s_mask.max(dim=-1).values, 0.0)
    exp_s = torch.where(valid[None, :, None], torch.exp(s_mask - m_max[..., None]), torch.zeros_like(s_mask))
    denom = torch.exp(-m_max) + exp_s.sum(dim=-1)
    out = torch.einsum("bphkt,bhtd->bphkd", exp_s, v32) / denom[..., None]
    lse = m_max + torch.log(denom)
    return out.to(v.dtype), lse


@torch.library.custom_op("spancast_serving::null_key_draft_fwd", mutates_args=())
def _null_key_draft_fwd_op(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, tau: torch.Tensor, points: torch.Tensor, gamma: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = v.dtype
    q_c, k_c, v_c = q.to(dt).contiguous(), k.to(dt).contiguous(), v.contiguous()
    tau_c = tau.contiguous()
    pts_c = points.contiguous().to(torch.int32)
    g_c = gamma.contiguous().float()
    B, P, H, K_len, DK = q_c.shape
    T = k_c.shape[2]
    BK = 64 if K_len > 32 else (32 if K_len > 16 else 16)
    out = torch.empty((B, P, H, K_len, DK), device=q_c.device, dtype=dt)
    lse = torch.empty((B, P, H, K_len), device=q_c.device, dtype=torch.float32)
    _null_key_draft_fwd_kernel[(B * P, H)](
        q_c, k_c, v_c, tau_c, pts_c, g_c, out, lse,
        B, P, H, K_len, T, inv_sqrt_dk=1.0 / math.sqrt(float(DK)), BK=BK, BN=64, DK=DK, num_warps=4,
    )
    return out, lse


@_null_key_draft_fwd_op.register_fake
def _(q, k, v, tau, points, gamma):
    B, P, H, K_len, DK = q.shape
    return q.new_empty((B, P, H, K_len, DK), dtype=v.dtype), q.new_empty((B, P, H, K_len), dtype=torch.float32)


@torch.library.custom_op("spancast_serving::null_key_draft_bwd", mutates_args=())
def _null_key_draft_bwd_op(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, tau: torch.Tensor, points: torch.Tensor, gamma: torch.Tensor,
    out: torch.Tensor, lse: torch.Tensor, dout: torch.Tensor, dlse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = v.dtype
    q_c, k_c, v_c = q.to(dt).contiguous(), k.to(dt).contiguous(), v.contiguous()
    tau_c = tau.contiguous()
    pts_c = points.contiguous().to(torch.int32)
    g_c = gamma.contiguous().float()
    dout_c = dout.contiguous()
    dlse_c = dlse.contiguous().float()
    B, P, H, K_len, DK = q_c.shape
    T = k_c.shape[2]
    BK = 64 if K_len > 32 else (32 if K_len > 16 else 16)
    BN = 64
    dq, dk, dv = torch.empty_like(q_c), torch.empty_like(k_c), torch.empty_like(v_c)
    dtau = torch.empty_like(tau_c)
    dg = torch.zeros_like(g_c)
    _null_key_draft_bwd_dq_kernel[(B * P, H)](
        q_c, k_c, v_c, tau_c, pts_c, g_c, out, dout_c, lse, dlse_c,
        dq, dtau, dg,
        B, P, H, K_len, T, inv_sqrt_dk=1.0 / math.sqrt(float(DK)), BK=BK, BN=BN, DK=DK, num_warps=4,
    )
    _null_key_draft_bwd_dkv_kernel[(triton.cdiv(T, BN), B * H)](
        q_c, k_c, v_c, tau_c, pts_c, g_c, out, dout_c, lse, dlse_c,
        dk, dv,
        B, P, H, K_len, T, inv_sqrt_dk=1.0 / math.sqrt(float(DK)), BK=BK, BN=BN, DK=DK, num_warps=4,
    )
    return dq.to(q.dtype), dk.to(k.dtype), dv, dtau, dg.to(gamma.dtype)


@_null_key_draft_bwd_op.register_fake
def _(q, k, v, tau, points, gamma, out, lse, dout, dlse):
    return q.new_empty(q.shape), k.new_empty(k.shape), v.new_empty(v.shape), tau.new_empty(tau.shape), gamma.new_empty(gamma.shape)


def _null_key_draft_setup_context(ctx, inputs, output):
    q, k, v, tau, points, gamma = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, tau, points, gamma, out, lse)


def _null_key_draft_backward(ctx, dout, dlse):
    q, k, v, tau, points, gamma, out, lse = ctx.saved_tensors
    dlse_in = dlse if dlse is not None else torch.zeros_like(lse)
    dq, dk, dv, dtau, dg = _null_key_draft_bwd_op(q, k, v, tau, points, gamma, out, lse, dout, dlse_in)
    return dq, dk, dv, dtau, None, dg


_null_key_draft_fwd_op.register_autograd(_null_key_draft_backward, setup_context=_null_key_draft_setup_context)


def null_key_draft_attn(q, k, v, tau, points, gamma):
    if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16, torch.float32) and q.shape[-1] == 64 and q.shape[-2] <= 64:
        if (not torch.is_grad_enabled()) and (q.shape[0] * q.shape[1] <= 16) and (k.shape[2] >= 256):
            dt = v.dtype
            q_c, k_c, v_c = q.to(dt).contiguous(), k.to(dt).contiguous(), v.contiguous()
            tau_c = tau.contiguous()
            pts_c = points.contiguous().to(torch.int32)
            g_c = gamma.contiguous().float()
            B, P, H, K_len, DK = q_c.shape
            T = k_c.shape[2]
            BK = 64 if K_len > 32 else (32 if K_len > 16 else 16)
            S = 8
            po = torch.empty((B, P, H, S, K_len, DK), device=q_c.device, dtype=torch.float32)
            pm = torch.empty((B, P, H, S, K_len), device=q_c.device, dtype=torch.float32)
            pl = torch.empty((B, P, H, S, K_len), device=q_c.device, dtype=torch.float32)
            _null_key_draft_splitk_fwd_kernel[(B * P, H, S)](
                q_c, k_c, v_c, tau_c, pts_c, g_c, po, pm, pl,
                B, P, H, K_len, T, inv_sqrt_dk=1.0 / math.sqrt(float(DK)), BK=BK, BN=64, DK=DK, NUM_SPLITS=S, num_warps=4,
            )
            m_max = torch.clamp_min(pm.max(dim=3).values, 0.0)  # (B, P, H, K)
            sc = torch.exp(pm - m_max.unsqueeze(3))  # (B, P, H, S, K)
            denom = torch.exp(-m_max) + (pl * sc).sum(dim=3)
            out = (po * sc.unsqueeze(-1)).sum(dim=3) / denom.unsqueeze(-1)
            lse = m_max + torch.log(denom)
            return out.to(dt), lse
        dt = v.dtype
        return _null_key_draft_fwd_op(q.to(dt).contiguous(), k.to(dt).contiguous(), v.contiguous(), tau.contiguous(), points.contiguous(), gamma.contiguous())
    return _null_key_draft_ref(q, k, v, tau, points, gamma)
