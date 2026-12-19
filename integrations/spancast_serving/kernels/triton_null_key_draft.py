"""Fused Triton kernels for Null-Key Draft Attention with observed-slot write-back."""
import math
import torch
import triton
import triton.language as tl

from spancast_serving.kernels.triton_null_key_attn import (
    null_key_draft_attn,
    _null_key_draft_splitk_fwd_kernel,
)


@triton.jit
def _null_key_splitk_reduce_obs_infer_kernel(
    PO_ptr, PM_ptr, PL_ptr,
    QD_ptr, KD_ptr, VD_ptr, TAU_ptr, GAMMA_ptr, OBS_ptr, OUT_ptr,
    H, K_LEN,
    N_SPLITS: tl.constexpr,
    HAS_OBS: tl.constexpr,
    inv_sqrt_dk: tl.constexpr,
    BM: tl.constexpr,
    DK: tl.constexpr,
    K_PAD: tl.constexpr,
    OUT_PKHD: tl.constexpr = False,
):
    pid_m = tl.program_id(0)
    pid_bph = tl.program_id(1)
    h_idx = pid_bph % H
    bp = pid_bph // H

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_dk = tl.arange(0, DK)
    mask_m = offs_m < K_LEN
    q_base = pid_bph * K_LEN * DK
    t_base = pid_bph * K_LEN

    m_max = tl.zeros([BM], dtype=tl.float32)
    for sp in range(0, N_SPLITS):
        slot_k = (pid_bph * N_SPLITS + sp) * K_LEN + offs_m
        pm_s = tl.load(PM_ptr + slot_k, mask=mask_m, other=-1e9)
        m_max = tl.maximum(m_max, pm_s)

    num = tl.zeros([BM, DK], dtype=tl.float32)
    den = tl.exp(-m_max)
    for sp in range(0, N_SPLITS):
        slot_k = (pid_bph * N_SPLITS + sp) * K_LEN + offs_m
        slot_o = (pid_bph * N_SPLITS + sp) * K_LEN * DK + offs_m[:, None] * DK + offs_dk[None, :]
        pm_s = tl.load(PM_ptr + slot_k, mask=mask_m, other=-1e9)
        pl_s = tl.load(PL_ptr + slot_k, mask=mask_m, other=0.0)
        po_s = tl.load(PO_ptr + slot_o, mask=mask_m[:, None], other=0.0)
        sc = tl.exp(pm_s - m_max)
        num += po_s * sc[:, None]
        den += pl_s * sc

    if HAS_OBS:
        offs_k = tl.arange(0, K_PAD)
        mask_k = offs_k < K_LEN
        obs = tl.load(OBS_ptr + bp * K_LEN + offs_k, mask=mask_k, other=0) != 0
        q = tl.load(QD_ptr + q_base + offs_m[:, None] * DK + offs_dk[None, :], mask=mask_m[:, None], other=0.0)
        kd = tl.load(KD_ptr + q_base + offs_k[:, None] * DK + offs_dk[None, :], mask=mask_k[:, None], other=0.0)
        vd = tl.load(VD_ptr + q_base + offs_k[:, None] * DK + offs_dk[None, :], mask=mask_k[:, None], other=0.0)
        tau = tl.load(TAU_ptr + t_base + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        gamma = tl.load(GAMMA_ptr + h_idx).to(tl.float32) * inv_sqrt_dk

        sd = tl.dot(q, tl.trans(kd)).to(tl.float32) * gamma - tau[:, None]
        valid_d = mask_m[:, None] & mask_k[None, :] & (offs_k[None, :] <= offs_m[:, None]) & obs[None, :]
        sd_m = tl.where(valid_d, sd, -1e9)
        m_d = tl.max(sd_m, axis=1)
        m_new = tl.maximum(m_max, m_d)
        sc_prev = tl.exp(m_max - m_new)
        w_d = tl.where(valid_d, tl.exp(sd_m - m_new[:, None]), 0.0)
        num = num * sc_prev[:, None] + tl.dot(w_d.to(vd.dtype), vd).to(tl.float32)
        den = den * sc_prev + tl.sum(w_d, axis=1)

    out = num / den[:, None]
    if OUT_PKHD:
        out_off = (bp * K_LEN + offs_m[:, None]) * (H * DK) + h_idx * DK + offs_dk[None, :]
    else:
        out_off = q_base + offs_m[:, None] * DK + offs_dk[None, :]
    tl.store(OUT_ptr + out_off, out.to(OUT_ptr.dtype.element_ty), mask=mask_m[:, None])


@triton.jit
def _null_key_draft_singlepass_obs_kernel(
    QD_ptr, KD_ptr, VD_ptr, KP_ptr, VP_ptr, TAU_ptr, PTS_ptr, GAMMA_ptr, OBS_ptr, OUT_ptr,
    P, H, K_LEN, T,
    HAS_OBS: tl.constexpr,
    inv_sqrt_dk: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DK: tl.constexpr,
    K_PAD: tl.constexpr,
    OUT_PKHD: tl.constexpr = False,
):
    pid_m = tl.program_id(0)
    pid_bph = tl.program_id(1)
    h_idx = pid_bph % H
    bp = pid_bph // H
    b_idx = bp // P
    p_idx = bp % P

    anchor = tl.load(PTS_ptr + p_idx)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_dk = tl.arange(0, DK)
    mask_m = offs_m < K_LEN

    q_base = pid_bph * K_LEN * DK
    t_base = pid_bph * K_LEN
    kv_base = (b_idx * H + h_idx) * T * DK

    q = tl.load(QD_ptr + q_base + offs_m[:, None] * DK + offs_dk[None, :], mask=mask_m[:, None], other=0.0)
    tau = tl.load(TAU_ptr + t_base + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    gamma = tl.load(GAMMA_ptr + h_idx).to(tl.float32) * inv_sqrt_dk

    m_i = tl.zeros([BM], dtype=tl.float32)
    l_i = tl.full([BM], 1.0, dtype=tl.float32)
    acc = tl.zeros([BM, DK], dtype=tl.float32)

    for start_n in range(0, anchor + 1, BN):
        offs_n = start_n + tl.arange(0, BN)
        mask_n = offs_n <= anchor
        k = tl.load(KP_ptr + kv_base + offs_n[:, None] * DK + offs_dk[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(VP_ptr + kv_base + offs_n[:, None] * DK + offs_dk[None, :], mask=mask_n[:, None], other=0.0)

        s = tl.dot(q, tl.trans(k)).to(tl.float32) * gamma - tau[:, None]
        valid = mask_m[:, None] & mask_n[None, :]
        s_m = tl.where(valid, s, -1e9)
        m_blk = tl.max(s_m, axis=1)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(s_m - m_new[:, None]), 0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v).to(tl.float32)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

    if HAS_OBS:
        offs_k = tl.arange(0, K_PAD)
        mask_k = offs_k < K_LEN
        obs = tl.load(OBS_ptr + bp * K_LEN + offs_k, mask=mask_k, other=0) != 0
        kd = tl.load(KD_ptr + q_base + offs_k[:, None] * DK + offs_dk[None, :], mask=mask_k[:, None], other=0.0)
        vd = tl.load(VD_ptr + q_base + offs_k[:, None] * DK + offs_dk[None, :], mask=mask_k[:, None], other=0.0)
        sd = tl.dot(q, tl.trans(kd)).to(tl.float32) * gamma - tau[:, None]
        valid_d = mask_m[:, None] & mask_k[None, :] & (offs_k[None, :] <= offs_m[:, None]) & obs[None, :]
        sd_m = tl.where(valid_d, sd, -1e9)
        m_d = tl.max(sd_m, axis=1)
        m_new = tl.maximum(m_i, m_d)
        sc_prev = tl.exp(m_i - m_new)
        w_d = tl.where(valid_d, tl.exp(sd_m - m_new[:, None]), 0.0)
        acc = acc * sc_prev[:, None] + tl.dot(w_d.to(vd.dtype), vd).to(tl.float32)
        l_i = l_i * sc_prev + tl.sum(w_d, axis=1)

    out = acc / l_i[:, None]
    if OUT_PKHD:
        out_off = (bp * K_LEN + offs_m[:, None]) * (H * DK) + h_idx * DK + offs_dk[None, :]
    else:
        out_off = q_base + offs_m[:, None] * DK + offs_dk[None, :]
    tl.store(OUT_ptr + out_off, out.to(OUT_ptr.dtype.element_ty), mask=mask_m[:, None])


@triton.jit
def _null_key_draft_grouped_splitk_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, TAU_ptr, PTS_ptr, GAMMA_ptr, PO_ptr, PM_ptr, PL_ptr,
    P, H, K_len, T,
    inv_sqrt_dk: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DK: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    h_idx = tl.program_id(1)
    s_idx = tl.program_id(2)

    anchor = tl.load(PTS_ptr)
    total_blocks = (anchor + BN) // BN
    blocks_per_split = (total_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    b_start = s_idx * blocks_per_split
    b_end = tl.minimum(b_start + blocks_per_split, total_blocks)

    Q_tot = P * K_len
    offs_q = pid_m * BM + tl.arange(0, BM)
    mask_q = offs_q < Q_tot
    p_q = offs_q // K_len
    k_q = offs_q % K_len
    offs_dk = tl.arange(0, DK)

    po_row = ((p_q * H + h_idx) * NUM_SPLITS + s_idx) * K_len + k_q
    if b_start >= b_end:
        tl.store(PO_ptr + po_row[:, None] * DK + offs_dk[None, :], tl.zeros([BM, DK], dtype=tl.float32), mask=mask_q[:, None])
        tl.store(PM_ptr + po_row, tl.full([BM], -1.0e9, dtype=tl.float32), mask=mask_q)
        tl.store(PL_ptr + po_row, tl.zeros([BM], dtype=tl.float32), mask=mask_q)
        return

    q_row = (p_q * H + h_idx) * K_len + k_q
    kv_base = h_idx * (T * DK)

    q = tl.load(Q_ptr + q_row[:, None] * DK + offs_dk[None, :], mask=mask_q[:, None], other=0.0)
    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453
    tau_l2 = tl.load(TAU_ptr + q_row, mask=mask_q, other=0.0).to(tl.float32) * LOG2E
    gamma_l2 = tl.load(GAMMA_ptr + h_idx).to(tl.float32) * (inv_sqrt_dk * LOG2E)

    m_i = tl.full([BM], -1.0e9, dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, DK], dtype=tl.float32)

    for blk in range(b_start, b_end):
        start_n = blk * BN
        offs_n = start_n + tl.arange(0, BN)
        mask_n = offs_n <= anchor
        k = tl.load(K_ptr + kv_base + offs_n[:, None] * DK + offs_dk[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(V_ptr + kv_base + offs_n[:, None] * DK + offs_dk[None, :], mask=mask_n[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k)).to(tl.float32)
        valid = mask_q[:, None] & mask_n[None, :]
        s = tl.where(valid, gamma_l2 * qk - tau_l2[:, None], -1.0e9)

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        sc = tl.exp2(m_i - m_new)
        p = tl.where(valid, tl.exp2(s - m_new[:, None]), 0.0)

        l_i = l_i * sc + tl.sum(p, axis=1)
        acc = acc * sc[:, None] + tl.dot(p.to(v.dtype), v).to(tl.float32)
        m_i = m_new

    tl.store(PO_ptr + po_row[:, None] * DK + offs_dk[None, :], acc, mask=mask_q[:, None])
    tl.store(PM_ptr + po_row, m_i * LN2, mask=mask_q)
    tl.store(PL_ptr + po_row, l_i, mask=mask_q)


def null_key_draft_with_obs(q_d, k_d, v_d, k_p, v_p, tau, points, gamma, obs_mask=None, out_pkhd: bool = False):
    B, P, H, K_len, DK = q_d.shape
    T = k_p.shape[2]
    inv_sqrt = 1.0 / math.sqrt(float(DK))

    if (not torch.is_grad_enabled()) and q_d.is_cuda and q_d.dtype in (torch.bfloat16, torch.float16, torch.float32) and DK == 64 and K_len <= 64 and (B * P <= 16) and (T >= 256):
        dt = v_p.dtype
        q_c = q_d if (q_d.dtype == dt and q_d.is_contiguous()) else q_d.to(dt).contiguous()
        if (
            k_p.dtype == dt and v_p.dtype == dt
            and k_p.stride(2) == DK and k_p.stride(3) == 1
            and v_p.stride(2) == DK and v_p.stride(3) == 1
            and k_p.stride(1) == v_p.stride(1) and (k_p.stride(1) % DK == 0)
            and (B == 1 or (k_p.stride(0) == H * k_p.stride(1) and v_p.stride(0) == H * v_p.stride(1)))
        ):
            k_c, v_c = k_p, v_p
            T_stride = k_p.stride(1) // DK
        else:
            k_c, v_c = k_p.to(dt).contiguous(), v_p.contiguous()
            T_stride = T
        tau_c = tau if tau.is_contiguous() else tau.contiguous()
        shared_pt = (B == 1) and (P >= 8) and (points.numel() == 1 or (points.ndim == 1 and points.stride(0) == 0))
        pts_c = points if (points.dtype == torch.int32 and points.is_contiguous()) else points.contiguous().to(torch.int32)
        if (not shared_pt) and pts_c.numel() == 1 and P > 1:
            pts_c = pts_c.expand(P).contiguous()
        g_c = gamma if (gamma.dtype == torch.float32 and gamma.is_contiguous()) else gamma.contiguous().float()
        has_obs = obs_mask is not None
        kd_c = (k_d if (k_d.dtype == dt and k_d.is_contiguous()) else k_d.to(dt).contiguous()) if has_obs else q_c
        vd_c = (v_d if (v_d.dtype == dt and v_d.is_contiguous()) else v_d.to(dt).contiguous()) if has_obs else q_c
        obs_u8 = (obs_mask if (obs_mask.dtype == torch.uint8 and obs_mask.is_contiguous()) else obs_mask.to(torch.uint8).contiguous()) if has_obs else pts_c
        out = torch.empty((B, P, K_len, H * DK), device=q_c.device, dtype=q_c.dtype) if out_pkhd else torch.empty_like(q_c)
        k_pad = 64 if K_len > 32 else 32
        BM_red = 16 if K_len <= 16 else (32 if K_len <= 32 else 64)

        if shared_pt:
            S = 2 if T <= 1024 else 4
            po = torch.empty((1, P, H, S, K_len, DK), device=q_c.device, dtype=torch.float32)
            pm = torch.empty((1, P, H, S, K_len), device=q_c.device, dtype=torch.float32)
            pl = torch.empty((1, P, H, S, K_len), device=q_c.device, dtype=torch.float32)
            _null_key_draft_grouped_splitk_fwd_kernel[(triton.cdiv(P * K_len, 64), H, S)](
                q_c, k_c, v_c, tau_c, pts_c, g_c, po, pm, pl,
                P, H, K_len, T_stride, inv_sqrt_dk=inv_sqrt, BM=64, BN=128, DK=DK, NUM_SPLITS=S, num_warps=4, num_stages=3,
            )
            _null_key_splitk_reduce_obs_infer_kernel[(triton.cdiv(K_len, BM_red), P * H)](
                po, pm, pl, q_c, kd_c, vd_c, tau_c, g_c, obs_u8, out,
                H, K_len, N_SPLITS=S, HAS_OBS=has_obs, inv_sqrt_dk=inv_sqrt,
                BM=BM_red, DK=DK, K_PAD=k_pad, OUT_PKHD=out_pkhd, num_warps=4,
            )
            return out

        if B * P * H >= 96:
            _null_key_draft_singlepass_obs_kernel[(triton.cdiv(K_len, BM_red), B * P * H)](
                q_c, kd_c, vd_c, k_c, v_c, tau_c, pts_c, g_c, obs_u8, out,
                P, H, K_len, T_stride, HAS_OBS=has_obs, inv_sqrt_dk=inv_sqrt,
                BM=BM_red, BN=64, DK=DK, K_PAD=k_pad, OUT_PKHD=out_pkhd, num_warps=4, num_stages=2,
            )
            return out

        BK = 64 if K_len > 32 else (32 if K_len > 16 else 16)
        S = 16 if (B * P * H <= 16 and T >= 2048) else (4 if (B * P * H <= 16 and T >= 1024) else (8 if (B * P * H <= 16 and T >= 256) else 4))
        BN_p1 = 128 if T >= 1024 else 64
        po = torch.empty((B, P, H, S, K_len, DK), device=q_c.device, dtype=torch.float32)
        pm = torch.empty((B, P, H, S, K_len), device=q_c.device, dtype=torch.float32)
        pl = torch.empty((B, P, H, S, K_len), device=q_c.device, dtype=torch.float32)
        _null_key_draft_splitk_fwd_kernel[(B * P, H, S)](
            q_c, k_c, v_c, tau_c, pts_c, g_c, po, pm, pl,
            B, P, H, K_len, T_stride, inv_sqrt_dk=inv_sqrt, BK=BK, BN=BN_p1, DK=DK, NUM_SPLITS=S, num_warps=4, num_stages=3,
        )
        _null_key_splitk_reduce_obs_infer_kernel[(triton.cdiv(K_len, BM_red), B * P * H)](
            po, pm, pl, q_c, kd_c, vd_c, tau_c, g_c, obs_u8, out,
            H, K_len, N_SPLITS=S, HAS_OBS=has_obs, inv_sqrt_dk=inv_sqrt,
            BM=BM_red, DK=DK, K_PAD=k_pad, OUT_PKHD=out_pkhd, num_warps=4,
        )
        return out

    o_p, lse_p = null_key_draft_attn(q_d, k_p, v_p, tau, points, gamma)
    if obs_mask is None:
        return o_p.transpose(2, 3).contiguous().view(B, P, K_len, H * DK) if out_pkhd else o_p
    dt = torch.float64 if q_d.dtype == torch.float64 else torch.float32
    s_d = torch.matmul(q_d.to(dt), k_d.to(dt).transpose(-2, -1)) * (gamma.to(dt)[None, None, :, None, None] * inv_sqrt) - tau.to(dt).unsqueeze(-1)
    k_idx = torch.arange(K_len, device=q_d.device)
    valid_d = (k_idx[None, :] <= k_idx[:, None])[None, None, None, :, :] & (obs_mask[:, :, None, None, :] != 0)
    s_dm = s_d.masked_fill(~valid_d, -1.0e9)
    lse_pf = lse_p.to(dt)
    m_tot = torch.maximum(lse_pf, s_dm.max(dim=-1).values)
    w_p = torch.exp(lse_pf - m_tot)
    w_d = torch.where(valid_d, torch.exp(s_dm - m_tot.unsqueeze(-1)), torch.zeros_like(s_dm))
    num = w_p.unsqueeze(-1) * o_p.to(dt) + torch.matmul(w_d, v_d.to(dt))
    den = w_p + w_d.sum(dim=-1)
    res = (num / den.unsqueeze(-1)).to(q_d.dtype)
    return res.transpose(2, 3).contiguous().view(B, P, K_len, H * DK) if out_pkhd else res


@triton.jit
def _null_key_draft_batched_slots_splitk_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, TAU_ptr, PTS_ptr, SLOT_ptr, GAMMA_ptr, PO_ptr, PM_ptr, PL_ptr,
    H, K_len, T_stride,
    inv_sqrt_dk: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    DK: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    b_idx = tl.program_id(0)
    h_idx = tl.program_id(1)
    s_idx = tl.program_id(2)

    anchor = tl.load(PTS_ptr + b_idx)
    total_blocks = (anchor + BN) // BN
    blocks_per_split = (total_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    b_start = s_idx * blocks_per_split
    b_end = tl.minimum(b_start + blocks_per_split, total_blocks)

    offs_k = tl.arange(0, BK)
    offs_dk = tl.arange(0, DK)
    mask_k = offs_k < K_len

    po_base = ((b_idx * H + h_idx) * NUM_SPLITS + s_idx) * (K_len * DK)
    pm_base = ((b_idx * H + h_idx) * NUM_SPLITS + s_idx) * K_len

    if anchor < 0 or b_start >= b_end:
        tl.store(PO_ptr + po_base + offs_k[:, None] * DK + offs_dk[None, :], tl.zeros([BK, DK], dtype=tl.float32), mask=mask_k[:, None])
        tl.store(PM_ptr + pm_base + offs_k, tl.full([BK], -1.0e9, dtype=tl.float32), mask=mask_k)
        tl.store(PL_ptr + pm_base + offs_k, tl.zeros([BK], dtype=tl.float32), mask=mask_k)
        return

    slot = tl.load(SLOT_ptr + b_idx)
    q_base = (b_idx * H + h_idx) * (K_len * DK)
    t_base = (b_idx * H + h_idx) * K_len
    kv_base = (slot * H + h_idx) * (T_stride * DK)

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


@torch.library.custom_op("spancast_serving::null_key_draft_batched_slots", mutates_args=())
def null_key_draft_batched_slots(
    q_d: torch.Tensor,
    k_d: torch.Tensor,
    v_d: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    tau: torch.Tensor,
    points_b: torch.Tensor,
    slot_ids: torch.Tensor,
    gamma: torch.Tensor,
    obs_mask: torch.Tensor,
    has_obs: bool,
) -> torch.Tensor:
    B, P, H, K_len, DK = q_d.shape
    assert P == 1
    dt = v_pool.dtype
    q_c = q_d if (q_d.dtype == dt and q_d.is_contiguous()) else q_d.to(dt).contiguous()
    tau_c = tau if tau.is_contiguous() else tau.contiguous()
    pts_c = points_b if (points_b.dtype == torch.int32 and points_b.is_contiguous()) else points_b.to(torch.int32).contiguous()
    sl_c = slot_ids if (slot_ids.dtype == torch.int64 and slot_ids.is_contiguous()) else slot_ids.to(torch.int64).contiguous()
    g_c = gamma if (gamma.dtype == torch.float32 and gamma.is_contiguous()) else gamma.float().contiguous()
    kd_c = (k_d if (k_d.dtype == dt and k_d.is_contiguous()) else k_d.to(dt).contiguous()) if has_obs else q_c
    vd_c = (v_d if (v_d.dtype == dt and v_d.is_contiguous()) else v_d.to(dt).contiguous()) if has_obs else q_c
    obs_u8 = (obs_mask if (obs_mask.dtype == torch.uint8 and obs_mask.is_contiguous()) else obs_mask.to(torch.uint8).contiguous()) if has_obs else pts_c
    T_stride = k_pool.stride(1) // DK
    inv_sqrt = 1.0 / math.sqrt(float(DK))

    BK = 64 if K_len > 32 else (32 if K_len > 16 else 16)
    k_pad = 64 if K_len > 32 else 32
    BM_red = 16 if K_len <= 16 else (32 if K_len <= 32 else 64)
    S = 4 if B * H <= 32 else 2
    BN = 128

    po = torch.empty((B, 1, H, S, K_len, DK), device=q_c.device, dtype=torch.float32)
    pm = torch.empty((B, 1, H, S, K_len), device=q_c.device, dtype=torch.float32)
    pl = torch.empty((B, 1, H, S, K_len), device=q_c.device, dtype=torch.float32)
    out = torch.empty((B, K_len, H * DK), device=q_c.device, dtype=q_c.dtype)

    _null_key_draft_batched_slots_splitk_fwd_kernel[(B, H, S)](
        q_c, k_pool, v_pool, tau_c, pts_c, sl_c, g_c, po, pm, pl,
        H, K_len, T_stride, inv_sqrt_dk=inv_sqrt, BK=BK, BN=BN, DK=DK, NUM_SPLITS=S,
        num_warps=4, num_stages=3,
    )
    _null_key_splitk_reduce_obs_infer_kernel[(triton.cdiv(K_len, BM_red), B * H)](
        po, pm, pl, q_c, kd_c, vd_c, tau_c, g_c, obs_u8, out,
        H, K_len, N_SPLITS=S, HAS_OBS=has_obs, inv_sqrt_dk=inv_sqrt,
        BM=BM_red, DK=DK, K_PAD=k_pad, OUT_PKHD=True, num_warps=4,
    )
    return out


@null_key_draft_batched_slots.register_fake
def _(q_d, k_d, v_d, k_pool, v_pool, tau, points_b, slot_ids, gamma, obs_mask, has_obs: bool):
    B, _, H, K_len, DK = q_d.shape
    return q_d.new_empty((B, K_len, H * DK))
