"""Fused Triton kernels for Grouped State Channel (GSC) and orthogonal cross-group mixing.

Implements unit-RMS spherical recurrent state propagation decoupled from unconstrained
gated feature readouts across training (chunked autograd) and inference (single-warp
and batched CUDA-Graph-capturable kernels).
"""
import torch
import triton
import triton.language as tl


# ==============================================================================
# 1. Exact PyTorch Reference (FP64-safe for Finite-Difference Audit)
# ==============================================================================

def grouped_state_channel_ref(
    e: torch.Tensor,       # (N, L, G, DG)
    b_g: torch.Tensor,     # (N, L, G)
    M1: torch.Tensor,      # (G, DG, DG)
    M2: torch.Tensor,      # (G, DG, DG)
    Ma: torch.Tensor,      # (G, DG, DG)
    Ms: torch.Tensor,      # (G, DG, DG)
    beta: torch.Tensor,    # (G, DG)
    s_init: torch.Tensor,  # (N, G, DG)
    eps: float = 1e-6,
):
    dt = torch.float64 if e.dtype == torch.float64 else torch.float32
    N, L, G, DG = e.shape
    ef, bgf = e.to(dt), b_g.to(dt)
    M1f, M2f, Maf, Msf = M1.to(dt), M2.to(dt), Ma.to(dt), Ms.to(dt)
    betaf = beta.to(dt)[:, None, :]
    s_g = s_init.to(dt).transpose(0, 1).contiguous()  # (G, N, DG)

    z_outs, s_outs = [], []
    for t in range(L):
        et = ef[:, t].transpose(0, 1)
        bt = bgf[:, t].transpose(0, 1).unsqueeze(-1)
        a_s = torch.bmm(s_g, Maf)
        alpha = torch.sigmoid(a_s + bt + betaf)
        v_raw = alpha * s_g + (1.0 - alpha) * et
        v_g = v_raw * torch.rsqrt(v_raw.pow(2).mean(dim=-1, keepdim=True) + eps)
        u1 = torch.bmm(v_g, M1f)
        u2 = torch.bmm(v_g, M2f)
        v_rot = torch.bmm(v_g, Msf)
        z_g = (u1 * torch.sigmoid(u1)) * u2
        raw = v_rot + 0.5 * torch.tanh(u1) * u2
        s_g = raw * torch.rsqrt(raw.pow(2).mean(dim=-1, keepdim=True) + eps)
        z_outs.append(z_g.transpose(0, 1))
        s_outs.append(s_g.transpose(0, 1))
    return torch.stack(z_outs, dim=1).to(e.dtype), torch.stack(s_outs, dim=1).to(e.dtype)


# ==============================================================================
# 2. Fast cuBLAS-BMM + Fused-Triton-Pointwise Autograd Path (DG=128 / 256: 49M / 215M)
# ==============================================================================

@triton.jit
def _gsc_mix_fwd_pw_kernel(
    AS_ptr, S_prev_ptr, E_ptr, BG_ptr, BETA_ptr, V_out_ptr, IV_ptr,
    G_DIM, N_DIM, DG: tl.constexpr, eps: tl.constexpr,
):
    pid = tl.program_id(0)
    n_idx = pid % N_DIM
    g_idx = pid // N_DIM
    offs_d = tl.arange(0, DG)
    gn_base = (g_idx * N_DIM + n_idx) * DG + offs_d

    a_s = tl.load(AS_ptr + gn_base).to(tl.float32)
    s_p = tl.load(S_prev_ptr + gn_base).to(tl.float32)
    et = tl.load(E_ptr + gn_base).to(tl.float32)
    bg = tl.load(BG_ptr + g_idx * N_DIM + n_idx).to(tl.float32)
    beta = tl.load(BETA_ptr + g_idx * DG + offs_d).to(tl.float32)

    alpha = tl.sigmoid(a_s + bg + beta)
    v_raw = alpha * s_p + (1.0 - alpha) * et
    inv_v = tl.rsqrt(tl.sum(v_raw * v_raw, axis=0) * (1.0 / DG) + eps)
    v = v_raw * inv_v

    tl.store(V_out_ptr + gn_base, v.to(V_out_ptr.dtype.element_ty))
    tl.store(IV_ptr + g_idx * N_DIM + n_idx, inv_v)


@triton.jit
def _gsc_trans_fwd_pw_kernel(
    Y3_ptr, Z_out_ptr, S_out_ptr, IR_ptr,
    G_DIM, N_DIM, DG: tl.constexpr, eps: tl.constexpr,
):
    pid = tl.program_id(0)
    n_idx = pid % N_DIM
    g_idx = pid // N_DIM
    offs_d = tl.arange(0, DG)
    gn_base = (g_idx * N_DIM + n_idx) * DG + offs_d
    y_base = (g_idx * N_DIM + n_idx) * (3 * DG) + offs_d

    u1 = tl.load(Y3_ptr + y_base).to(tl.float32)
    u2 = tl.load(Y3_ptr + y_base + DG).to(tl.float32)
    v_rot = tl.load(Y3_ptr + y_base + 2 * DG).to(tl.float32)

    zt = (u1 * tl.sigmoid(u1)) * u2
    th1 = 2.0 * tl.sigmoid(2.0 * u1) - 1.0
    raw = v_rot + 0.5 * th1 * u2
    inv_r = tl.rsqrt(tl.sum(raw * raw, axis=0) * (1.0 / DG) + eps)
    s_new = raw * inv_r

    tl.store(Z_out_ptr + gn_base, zt.to(Z_out_ptr.dtype.element_ty))
    tl.store(S_out_ptr + gn_base, s_new.to(S_out_ptr.dtype.element_ty))
    tl.store(IR_ptr + g_idx * N_DIM + n_idx, inv_r)


@triton.jit
def _gsc_trans_bwd_pw_kernel(
    Y3_ptr, S_out_ptr, IR_ptr, DZ_ptr, DS_ptr, DY3_ptr,
    G_DIM, N_DIM, DG: tl.constexpr,
):
    pid = tl.program_id(0)
    n_idx = pid % N_DIM
    g_idx = pid // N_DIM
    offs_d = tl.arange(0, DG)
    gn_base = (g_idx * N_DIM + n_idx) * DG + offs_d
    y_base = (g_idx * N_DIM + n_idx) * (3 * DG) + offs_d

    u1 = tl.load(Y3_ptr + y_base).to(tl.float32)
    u2 = tl.load(Y3_ptr + y_base + DG).to(tl.float32)
    st = tl.load(S_out_ptr + gn_base).to(tl.float32)
    inv_r = tl.load(IR_ptr + g_idx * N_DIM + n_idx).to(tl.float32)
    dz = tl.load(DZ_ptr + gn_base).to(tl.float32)
    ds = tl.load(DS_ptr + gn_base).to(tl.float32)

    c_rn = tl.sum(ds * st, axis=0) * (1.0 / DG)
    d_raw = inv_r * (ds - st * c_rn)

    sig1 = tl.sigmoid(u1)
    silu1 = u1 * sig1
    dsilu1 = sig1 * (1.0 + u1 * (1.0 - sig1))
    th1 = 2.0 * tl.sigmoid(2.0 * u1) - 1.0

    du1 = dz * u2 * dsilu1 + d_raw * (0.5 * u2 * (1.0 - th1 * th1))
    du2 = dz * silu1 + d_raw * (0.5 * th1)

    tl.store(DY3_ptr + y_base, du1.to(DY3_ptr.dtype.element_ty))
    tl.store(DY3_ptr + y_base + DG, du2.to(DY3_ptr.dtype.element_ty))
    tl.store(DY3_ptr + y_base + 2 * DG, d_raw.to(DY3_ptr.dtype.element_ty))


@triton.jit
def _gsc_mix_bwd_pw_kernel(
    AS_ptr, S_prev_ptr, E_ptr, BG_ptr, BETA_ptr, V_ptr, IV_ptr, DV_ptr,
    DAS_ptr, DS_direct_ptr, DE_ptr, DBG_ptr, DBETA_ptr,
    G_DIM, N_DIM, DG: tl.constexpr,
):
    pid = tl.program_id(0)
    n_idx = pid % N_DIM
    g_idx = pid // N_DIM
    offs_d = tl.arange(0, DG)
    gn_base = (g_idx * N_DIM + n_idx) * DG + offs_d

    a_s = tl.load(AS_ptr + gn_base).to(tl.float32)
    s_p = tl.load(S_prev_ptr + gn_base).to(tl.float32)
    et = tl.load(E_ptr + gn_base).to(tl.float32)
    bg = tl.load(BG_ptr + g_idx * N_DIM + n_idx).to(tl.float32)
    beta = tl.load(BETA_ptr + g_idx * DG + offs_d).to(tl.float32)
    vt = tl.load(V_ptr + gn_base).to(tl.float32)
    inv_v = tl.load(IV_ptr + g_idx * N_DIM + n_idx).to(tl.float32)
    dv = tl.load(DV_ptr + gn_base).to(tl.float32)

    alpha = tl.sigmoid(a_s + bg + beta)
    c_v = tl.sum(dv * vt, axis=0) * (1.0 / DG)
    d_vraw = inv_v * (dv - vt * c_v)

    d_sp = d_vraw * alpha
    d_et = d_vraw * (1.0 - alpha)
    d_logit = d_vraw * (s_p - et) * alpha * (1.0 - alpha)

    tl.store(DAS_ptr + gn_base, d_logit.to(DAS_ptr.dtype.element_ty))
    tl.store(DS_direct_ptr + gn_base, d_sp.to(DS_direct_ptr.dtype.element_ty))
    tl.store(DE_ptr + gn_base, d_et.to(DE_ptr.dtype.element_ty))
    tl.store(DBG_ptr + g_idx * N_DIM + n_idx, tl.sum(d_logit, axis=0).to(DBG_ptr.dtype.element_ty))
    tl.atomic_add(DBETA_ptr + g_idx * DG + offs_d, d_logit)


class _GroupedStateChannelBmmFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, e, b_g, M1, M2, Ma, Ms, beta, s_init, eps: float):
        N, L, G, DG = e.shape
        dt = e.dtype
        e_l = e.permute(1, 2, 0, 3).contiguous()
        bg_l = b_g.permute(1, 2, 0).contiguous()
        M3 = torch.cat([M1, M2, Ms], dim=-1).to(dt).contiguous()
        Ma_c = Ma.to(dt).contiguous()
        beta_c = beta.contiguous()

        v_all = torch.empty((L, G, N, DG), device=e.device, dtype=dt)
        iv_all = torch.empty((L, G, N), device=e.device, dtype=torch.float32)
        z_all = torch.empty((L, G, N, DG), device=e.device, dtype=dt)
        s_all = torch.empty((L, G, N, DG), device=e.device, dtype=dt)
        ir_all = torch.empty((L, G, N), device=e.device, dtype=torch.float32)
        as_buf = torch.empty((G, N, DG), device=e.device, dtype=dt)
        y3_buf = torch.empty((G, N, 3 * DG), device=e.device, dtype=dt)
        s0_g = s_init.transpose(0, 1).to(dt).contiguous()
        s_cur = s0_g
        grid = (G * N,)
        nw = 2 if DG <= 128 else 4

        for t in range(L):
            torch.bmm(s_cur, Ma_c, out=as_buf)
            _gsc_mix_fwd_pw_kernel[grid](as_buf, s_cur, e_l[t], bg_l[t], beta_c, v_all[t], iv_all[t], G, N, DG=DG, eps=eps, num_warps=nw)
            torch.bmm(v_all[t], M3, out=y3_buf)
            _gsc_trans_fwd_pw_kernel[grid](y3_buf, z_all[t], s_all[t], ir_all[t], G, N, DG=DG, eps=eps, num_warps=nw)
            s_cur = s_all[t]

        ctx.save_for_backward(e_l, bg_l, M3, Ma_c, beta_c, s0_g, v_all, iv_all, s_all, ir_all)
        ctx.nw = nw
        return z_all.permute(2, 0, 1, 3).contiguous(), s_all.permute(2, 0, 1, 3).contiguous()

    @staticmethod
    def backward(ctx, dz_out, ds_out):
        e_l, bg_l, M3, Ma_c, beta_c, s0_g, v_all, iv_all, s_all, ir_all = ctx.saved_tensors
        L, G, N, DG = e_l.shape
        dt = e_l.dtype
        dz_l = torch.zeros_like(e_l) if dz_out is None else dz_out.permute(1, 2, 0, 3).contiguous()
        ds_l = torch.zeros_like(e_l) if ds_out is None else ds_out.permute(1, 2, 0, 3).contiguous()

        de_l = torch.empty_like(e_l)
        dbg_l = torch.empty_like(bg_l)
        dy3_all = torch.empty((L, G, N, 3 * DG), device=e_l.device, dtype=dt)
        das_all = torch.empty((L, G, N, DG), device=e_l.device, dtype=dt)
        y3_buf = torch.empty((G, N, 3 * DG), device=e_l.device, dtype=dt)
        as_buf = torch.empty((G, N, DG), device=e_l.device, dtype=dt)
        ds_dir = torch.empty((G, N, DG), device=e_l.device, dtype=dt)
        dbeta = torch.zeros((G, DG), device=e_l.device, dtype=torch.float32)
        ds_next = torch.zeros((G, N, DG), device=e_l.device, dtype=torch.float32)
        M3_T = M3.transpose(1, 2).contiguous()
        Ma_T = Ma_c.transpose(1, 2).contiguous()
        grid = (G * N,)

        for t in range(L - 1, -1, -1):
            s_prev = s0_g if t == 0 else s_all[t - 1]
            torch.bmm(v_all[t], M3, out=y3_buf)
            ds_tot = (ds_l[t].float() + ds_next).to(dt)
            _gsc_trans_bwd_pw_kernel[grid](y3_buf, s_all[t], ir_all[t], dz_l[t], ds_tot, dy3_all[t], G, N, DG=DG, num_warps=ctx.nw)
            dv = torch.bmm(dy3_all[t], M3_T)
            torch.bmm(s_prev, Ma_c, out=as_buf)
            _gsc_mix_bwd_pw_kernel[grid](
                as_buf, s_prev, e_l[t], bg_l[t], beta_c, v_all[t], iv_all[t], dv,
                das_all[t], ds_dir, de_l[t], dbg_l[t], dbeta,
                G, N, DG=DG, num_warps=ctx.nw,
            )
            ds_next = ds_dir.float() + torch.bmm(das_all[t], Ma_T).float()

        v_g = v_all.permute(1, 0, 2, 3).contiguous().view(G, L * N, DG)
        dy3_g = dy3_all.permute(1, 0, 2, 3).contiguous().view(G, L * N, 3 * DG)
        dM3 = torch.bmm(v_g.transpose(1, 2), dy3_g)
        dM1, dM2, dMs = dM3.chunk(3, dim=-1)

        sp_g = torch.cat([s0_g.unsqueeze(0), s_all[:-1]], dim=0).permute(1, 0, 2, 3).contiguous().view(G, L * N, DG)
        das_g = das_all.permute(1, 0, 2, 3).contiguous().view(G, L * N, DG)
        dMa = torch.bmm(sp_g.transpose(1, 2), das_g)
        return (
            de_l.permute(2, 0, 1, 3).contiguous(),
            dbg_l.permute(2, 0, 1).contiguous(),
            dM1.to(dt), dM2.to(dt), dMa.to(dt), dMs.to(dt),
            dbeta.to(beta_c.dtype),
            ds_next.transpose(0, 1).to(dt).contiguous(),
            None,
        )


# ==============================================================================
# 3. Register-Pinned H100 Tensor-Core Triton Kernels (DG in {32, 64}: 1M / 15M)
# ==============================================================================

@triton.jit
def _gsc_fwd_kernel(
    E_ptr, BG_ptr, M1_ptr, M2_ptr, MA_ptr, MS_ptr, BETA_ptr, S0_ptr,
    V_ptr, IV_ptr, Z_ptr, S_ptr, IR_ptr,
    N, L, G_DIM,
    eps: tl.constexpr,
    DG: tl.constexpr,
    BM: tl.constexpr,
):
    pid_n = tl.program_id(0)
    g_idx = tl.program_id(1)

    offs_n = pid_n * BM + tl.arange(0, BM)
    mask_n = offs_n < N
    offs_d = tl.arange(0, DG)

    m_off = g_idx * DG * DG + offs_d[:, None] * DG + offs_d[None, :]
    m1 = tl.load(M1_ptr + m_off)
    m2 = tl.load(M2_ptr + m_off)
    ma = tl.load(MA_ptr + m_off)
    ms = tl.load(MS_ptr + m_off)
    beta = tl.load(BETA_ptr + g_idx * DG + offs_d).to(tl.float32)

    s0_off = (offs_n[:, None] * G_DIM + g_idx) * DG + offs_d[None, :]
    s = tl.load(S0_ptr + s0_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
    inv_d = 1.0 / DG
    stride_l = G_DIM * DG

    for t in range(L):
        tok_off = (offs_n[:, None] * L + t) * stride_l + g_idx * DG + offs_d[None, :]
        et = tl.load(E_ptr + tok_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
        bg = tl.load(BG_ptr + (offs_n * L + t) * G_DIM + g_idx, mask=mask_n, other=0.0).to(tl.float32)[:, None]

        a_s = tl.dot(s.to(tl.bfloat16), ma).to(tl.float32)
        alpha = tl.sigmoid(a_s + bg + beta[None, :])
        v_raw = alpha * s + (1.0 - alpha) * et
        inv_v = tl.rsqrt(tl.sum(v_raw * v_raw, axis=1, keep_dims=True) * inv_d + eps)
        v = v_raw * inv_v

        v_bf = v.to(tl.bfloat16)
        u1 = tl.dot(v_bf, m1).to(tl.float32)
        u2 = tl.dot(v_bf, m2).to(tl.float32)
        v_rot = tl.dot(v_bf, ms).to(tl.float32)

        zt = (u1 * tl.sigmoid(u1)) * u2
        th1 = 2.0 * tl.sigmoid(2.0 * u1) - 1.0
        raw = v_rot + 0.5 * th1 * u2
        inv_r = tl.rsqrt(tl.sum(raw * raw, axis=1, keep_dims=True) * inv_d + eps)
        s = raw * inv_r

        tl.store(V_ptr + tok_off, v.to(V_ptr.dtype.element_ty), mask=mask_n[:, None])
        tl.store(IV_ptr + (offs_n * L + t) * G_DIM + g_idx, tl.reshape(inv_v, [BM]), mask=mask_n)
        tl.store(Z_ptr + tok_off, zt.to(Z_ptr.dtype.element_ty), mask=mask_n[:, None])
        tl.store(S_ptr + tok_off, s.to(S_ptr.dtype.element_ty), mask=mask_n[:, None])
        tl.store(IR_ptr + (offs_n * L + t) * G_DIM + g_idx, tl.reshape(inv_r, [BM]), mask=mask_n)


@triton.jit
def _gsc_bwd_kernel(
    E_ptr, BG_ptr, M1_ptr, M2_ptr, MA_ptr, MS_ptr, BETA_ptr, S0_ptr, V_ptr, IV_ptr, S_ptr, IR_ptr, DZ_ptr, DS_ptr,
    DE_ptr, DBG_ptr, DU1_ptr, DU2_ptr, DAS_ptr, DVS_ptr, DBETA_ptr, DS0_ptr,
    N, L, G_DIM,
    eps: tl.constexpr,
    DG: tl.constexpr,
    BM: tl.constexpr,
):
    pid_n = tl.program_id(0)
    g_idx = tl.program_id(1)

    offs_n = pid_n * BM + tl.arange(0, BM)
    mask_n = offs_n < N
    offs_d = tl.arange(0, DG)

    m_off = g_idx * DG * DG + offs_d[:, None] * DG + offs_d[None, :]
    m1 = tl.load(M1_ptr + m_off)
    m2 = tl.load(M2_ptr + m_off)
    ma = tl.load(MA_ptr + m_off)
    ms = tl.load(MS_ptr + m_off)
    beta = tl.load(BETA_ptr + g_idx * DG + offs_d).to(tl.float32)

    s0_off = (offs_n[:, None] * G_DIM + g_idx) * DG + offs_d[None, :]
    inv_d = 1.0 / DG
    stride_l = G_DIM * DG

    ds_next = tl.zeros([BM, DG], dtype=tl.float32)
    dbeta_acc = tl.zeros([DG], dtype=tl.float32)

    for rev in range(L):
        t = L - 1 - rev
        tok_off = (offs_n[:, None] * L + t) * stride_l + g_idx * DG + offs_d[None, :]
        if t == 0:
            s_prev = tl.load(S0_ptr + s0_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
        else:
            prev_off = (offs_n[:, None] * L + (t - 1)) * stride_l + g_idx * DG + offs_d[None, :]
            s_prev = tl.load(S_ptr + prev_off, mask=mask_n[:, None], other=0.0).to(tl.float32)

        et = tl.load(E_ptr + tok_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
        bg = tl.load(BG_ptr + (offs_n * L + t) * G_DIM + g_idx, mask=mask_n, other=0.0).to(tl.float32)[:, None]
        vt = tl.load(V_ptr + tok_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
        inv_v = tl.load(IV_ptr + (offs_n * L + t) * G_DIM + g_idx, mask=mask_n, other=0.0)[:, None]
        st = tl.load(S_ptr + tok_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
        inv_r = tl.load(IR_ptr + (offs_n * L + t) * G_DIM + g_idx, mask=mask_n, other=0.0)[:, None]
        dz_ext = tl.load(DZ_ptr + tok_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
        ds_ext = tl.load(DS_ptr + tok_off, mask=mask_n[:, None], other=0.0).to(tl.float32)

        v_bf = vt.to(tl.bfloat16)
        u1 = tl.dot(v_bf, m1).to(tl.float32)
        u2 = tl.dot(v_bf, m2).to(tl.float32)

        ds = tl.where(mask_n[:, None], ds_ext + ds_next, 0.0)
        c_rn = tl.sum(ds * st, axis=1, keep_dims=True) * inv_d
        d_raw = inv_r * (ds - st * c_rn)
        dz_m = tl.where(mask_n[:, None], dz_ext, 0.0)

        sig1 = tl.sigmoid(u1)
        silu1 = u1 * sig1
        dsilu1 = sig1 * (1.0 + u1 * (1.0 - sig1))
        th1 = 2.0 * tl.sigmoid(2.0 * u1) - 1.0

        d_u1 = (dz_m * u2 * dsilu1 + d_raw * (0.5 * u2 * (1.0 - th1 * th1))).to(tl.bfloat16)
        d_u2 = (dz_m * silu1 + d_raw * (0.5 * th1)).to(tl.bfloat16)
        d_vs = d_raw.to(tl.bfloat16)

        tl.store(DU1_ptr + tok_off, d_u1, mask=mask_n[:, None])
        tl.store(DU2_ptr + tok_off, d_u2, mask=mask_n[:, None])
        tl.store(DVS_ptr + tok_off, d_vs, mask=mask_n[:, None])

        dv = (
            tl.dot(d_u1, tl.trans(m1)).to(tl.float32)
            + tl.dot(d_u2, tl.trans(m2)).to(tl.float32)
            + tl.dot(d_vs, tl.trans(ms)).to(tl.float32)
        )

        sp_bf = s_prev.to(tl.bfloat16)
        a_s = tl.dot(sp_bf, ma).to(tl.float32)
        alpha = tl.sigmoid(a_s + bg + beta[None, :])

        c_v = tl.sum(dv * vt, axis=1, keep_dims=True) * inv_d
        d_vraw = inv_v * (dv - vt * c_v)

        d_et = d_vraw * (1.0 - alpha)
        d_logit = d_vraw * (s_prev - et) * alpha * (1.0 - alpha)
        d_as = d_logit.to(tl.bfloat16)

        dbeta_acc += tl.sum(d_logit, axis=0)
        tl.store(DE_ptr + tok_off, d_et.to(DE_ptr.dtype.element_ty), mask=mask_n[:, None])
        tl.store(DBG_ptr + (offs_n * L + t) * G_DIM + g_idx, tl.sum(d_logit, axis=1).to(DBG_ptr.dtype.element_ty), mask=mask_n)
        tl.store(DAS_ptr + tok_off, d_as, mask=mask_n[:, None])

        ds_next = d_vraw * alpha + tl.dot(d_as, tl.trans(ma)).to(tl.float32)

    tl.store(DS0_ptr + s0_off, ds_next.to(DS0_ptr.dtype.element_ty), mask=mask_n[:, None])
    tl.atomic_add(DBETA_ptr + g_idx * DG + offs_d, dbeta_acc)


@triton.jit
def _gsc_draft_fused_infer_kernel(
    EB_ptr, SPREF_ptr, PTS_ptr, M12_ptr, MA_ptr, MS_ptr, BETA_ptr, Z_OUT_ptr,
    BP_TOTAL, P, K_LEN, T_PREF, G_DIM,
    eps: tl.constexpr,
    DG: tl.constexpr,
    BM: tl.constexpr,
    DUAL_READOUT: tl.constexpr = False,
):
    pid_n = tl.program_id(0)
    g_idx = tl.program_id(1)

    offs_n = pid_n * BM + tl.arange(0, BM)
    mask_n = offs_n < BP_TOTAL
    offs_d = tl.arange(0, DG)
    offs_2d = tl.arange(0, 2 * DG)

    p_idx = offs_n % P
    b_idx = offs_n // P
    pt = tl.load(PTS_ptr + p_idx, mask=mask_n, other=0)

    m12 = tl.load(M12_ptr + g_idx * DG * (2 * DG) + offs_d[:, None] * (2 * DG) + offs_2d[None, :])
    m_off = g_idx * DG * DG + offs_d[:, None] * DG + offs_d[None, :]
    ma = tl.load(MA_ptr + m_off)
    ms = tl.load(MS_ptr + m_off)
    beta = tl.load(BETA_ptr + g_idx * DG + offs_d).to(tl.float32)

    S_DIM = G_DIM * DG
    eb_stride = S_DIM + G_DIM
    s_off = (b_idx[:, None] * T_PREF + pt[:, None]) * S_DIM + g_idx * DG + offs_d[None, :]
    s = tl.load(SPREF_ptr + s_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
    inv_d = 1.0 / DG

    for k in range(K_LEN):
        eb_row = (offs_n * K_LEN + k) * eb_stride
        et = tl.load(EB_ptr + eb_row[:, None] + g_idx * DG + offs_d[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        bg = tl.load(EB_ptr + eb_row + S_DIM + g_idx, mask=mask_n, other=0.0).to(tl.float32)[:, None]

        a_s = tl.dot(s.to(tl.bfloat16), ma).to(tl.float32)
        alpha = tl.sigmoid(a_s + bg + beta[None, :])
        v_raw = alpha * s + (1.0 - alpha) * et
        v = v_raw * tl.rsqrt(tl.sum(v_raw * v_raw, axis=1, keep_dims=True) * inv_d + eps)

        v_bf = v.to(tl.bfloat16)
        u12 = tl.dot(v_bf, m12).to(tl.float32)
        u1, u2 = tl.split(tl.reshape(u12, [BM, DG, 2]))
        v_rot = tl.dot(v_bf, ms).to(tl.float32)

        zt = (u1 * tl.sigmoid(u1)) * u2
        th1 = 2.0 * tl.sigmoid(2.0 * u1) - 1.0
        raw = v_rot + 0.5 * th1 * u2
        s = raw * tl.rsqrt(tl.sum(raw * raw, axis=1, keep_dims=True) * inv_d + eps)

        out_val = (zt + s) if DUAL_READOUT else zt
        out_off = (offs_n[:, None] * K_LEN + k) * S_DIM + g_idx * DG + offs_d[None, :]
        tl.store(Z_OUT_ptr + out_off, out_val.to(Z_OUT_ptr.dtype.element_ty), mask=mask_n[:, None])


@triton.jit
def _gsc_prefix_overlap_infer_kernel(
    EB_ptr, M12_ptr, MA_ptr, MS_ptr, BETA_ptr, Z_OUT_ptr, S_OUT_ptr,
    B_DIM, T_LEN, N_CH, G_DIM,
    CHUNK: tl.constexpr,
    OVERLAP: tl.constexpr,
    eps: tl.constexpr,
    DG: tl.constexpr,
    BM: tl.constexpr,
    DUAL_READOUT: tl.constexpr = False,
):
    pid_m = tl.program_id(0)
    g_idx = tl.program_id(1)

    total_ch = B_DIM * N_CH
    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < total_ch
    ch_idx = offs_m % N_CH
    b_idx = offs_m // N_CH
    t_start = ch_idx * CHUNK - OVERLAP

    offs_d = tl.arange(0, DG)
    offs_2d = tl.arange(0, 2 * DG)
    m12 = tl.load(M12_ptr + g_idx * DG * (2 * DG) + offs_d[:, None] * (2 * DG) + offs_2d[None, :])
    m_off = g_idx * DG * DG + offs_d[:, None] * DG + offs_d[None, :]
    ma = tl.load(MA_ptr + m_off)
    ms = tl.load(MS_ptr + m_off)
    beta = tl.load(BETA_ptr + g_idx * DG + offs_d).to(tl.float32)

    S_DIM = G_DIM * DG
    eb_stride = S_DIM + G_DIM
    s = tl.zeros([BM, DG], dtype=tl.float32)
    inv_d = 1.0 / DG

    for step in range(CHUNK + OVERLAP):
        t = t_start + step
        valid_t = mask_m & (t >= 0) & (t < T_LEN)
        t_safe = tl.maximum(tl.minimum(t, T_LEN - 1), 0)
        eb_row = (b_idx * T_LEN + t_safe) * eb_stride
        et = tl.load(EB_ptr + eb_row[:, None] + g_idx * DG + offs_d[None, :], mask=valid_t[:, None], other=0.0).to(tl.float32)
        bg = tl.load(EB_ptr + eb_row + S_DIM + g_idx, mask=valid_t, other=0.0).to(tl.float32)[:, None]

        a_s = tl.dot(s.to(tl.bfloat16), ma).to(tl.float32)
        alpha = tl.sigmoid(a_s + bg + beta[None, :])
        v_raw = alpha * s + (1.0 - alpha) * et
        v = v_raw * tl.rsqrt(tl.sum(v_raw * v_raw, axis=1, keep_dims=True) * inv_d + eps)

        v_bf = v.to(tl.bfloat16)
        u12 = tl.dot(v_bf, m12).to(tl.float32)
        u1, u2 = tl.split(tl.reshape(u12, [BM, DG, 2]))
        v_rot = tl.dot(v_bf, ms).to(tl.float32)

        zt = (u1 * tl.sigmoid(u1)) * u2
        th1 = 2.0 * tl.sigmoid(2.0 * u1) - 1.0
        raw = v_rot + 0.5 * th1 * u2
        s_new = raw * tl.rsqrt(tl.sum(raw * raw, axis=1, keep_dims=True) * inv_d + eps)
        s = tl.where(valid_t[:, None], s_new, s)

        if step >= OVERLAP:
            out_off = (b_idx[:, None] * T_LEN + t_safe[:, None]) * S_DIM + g_idx * DG + offs_d[None, :]
            out_z = (zt + s) if DUAL_READOUT else zt
            tl.store(Z_OUT_ptr + out_off, out_z.to(Z_OUT_ptr.dtype.element_ty), mask=valid_t[:, None])
            tl.store(S_OUT_ptr + out_off, s.to(S_OUT_ptr.dtype.element_ty), mask=valid_t[:, None])


class _GroupedStateChannelFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, e, b_g, M1, M2, Ma, Ms, beta, s_init, eps: float):
        e_c, bg_c = e.contiguous(), b_g.contiguous()
        m1_c = M1.to(torch.bfloat16).contiguous()
        m2_c = M2.to(torch.bfloat16).contiguous()
        ma_c = Ma.to(torch.bfloat16).contiguous()
        ms_c = Ms.to(torch.bfloat16).contiguous()
        beta_c, s0_c = beta.contiguous(), s_init.to(e_c.dtype).contiguous()
        N, L, G_dim, DG = e_c.shape
        BM = 32 if N >= 32 else 16
        nw = 2 if DG == 32 else 4

        v_out = torch.empty_like(e_c)
        iv_out = torch.empty((N, L, G_dim), device=e_c.device, dtype=torch.float32)
        z_out = torch.empty_like(e_c)
        s_out = torch.empty_like(e_c)
        ir_out = torch.empty((N, L, G_dim), device=e_c.device, dtype=torch.float32)
        _gsc_fwd_kernel[(triton.cdiv(N, BM), G_dim)](
            e_c, bg_c, m1_c, m2_c, ma_c, ms_c, beta_c, s0_c, v_out, iv_out, z_out, s_out, ir_out,
            N, L, G_dim, eps=eps, DG=DG, BM=BM, num_warps=nw,
        )
        ctx.save_for_backward(e_c, bg_c, m1_c, m2_c, ma_c, ms_c, beta_c, s0_c, v_out, iv_out, s_out, ir_out)
        ctx.eps = eps
        ctx.BM = BM
        ctx.nw = nw
        return z_out, s_out

    @staticmethod
    def backward(ctx, dz, ds):
        e_c, bg_c, m1_c, m2_c, ma_c, ms_c, beta_c, s0_c, v_out, iv_out, s_out, ir_out = ctx.saved_tensors
        dz_c = torch.zeros_like(e_c) if dz is None else dz.contiguous()
        ds_c = torch.zeros_like(e_c) if ds is None else ds.contiguous()
        N, L, G_dim, DG = e_c.shape
        de = torch.empty_like(e_c)
        dbg = torch.empty_like(bg_c)
        du1 = torch.empty_like(e_c)
        du2 = torch.empty_like(e_c)
        das = torch.empty_like(e_c)
        dvs = torch.empty_like(e_c)
        dbeta = torch.zeros((G_dim, DG), device=e_c.device, dtype=torch.float32)
        ds0 = torch.empty_like(s0_c)

        _gsc_bwd_kernel[(triton.cdiv(N, ctx.BM), G_dim)](
            e_c, bg_c, m1_c, m2_c, ma_c, ms_c, beta_c, s0_c, v_out, iv_out, s_out, ir_out, dz_c, ds_c,
            de, dbg, du1, du2, das, dvs, dbeta, ds0,
            N, L, G_dim, eps=ctx.eps, DG=DG, BM=ctx.BM, num_warps=ctx.nw,
        )
        v_g = v_out.permute(2, 0, 1, 3).contiguous().view(G_dim, N * L, DG)
        du1_g = du1.permute(2, 0, 1, 3).contiguous().view(G_dim, N * L, DG)
        du2_g = du2.permute(2, 0, 1, 3).contiguous().view(G_dim, N * L, DG)
        dvs_g = dvs.permute(2, 0, 1, 3).contiguous().view(G_dim, N * L, DG)
        dm1 = torch.bmm(v_g.transpose(1, 2), du1_g)
        dm2 = torch.bmm(v_g.transpose(1, 2), du2_g)
        dms = torch.bmm(v_g.transpose(1, 2), dvs_g)

        sp_all = torch.cat([s0_c.to(s_out.dtype).unsqueeze(1), s_out[:, :-1]], dim=1)
        sp_g = sp_all.permute(2, 0, 1, 3).contiguous().view(G_dim, N * L, DG)
        das_g = das.permute(2, 0, 1, 3).contiguous().view(G_dim, N * L, DG)
        dma = torch.bmm(sp_g.transpose(1, 2), das_g)
        return de, dbg, dm1.to(m1_c.dtype), dm2.to(m2_c.dtype), dma.to(ma_c.dtype), dms.to(ms_c.dtype), dbeta.to(beta_c.dtype), ds0, None


def grouped_state_channel(e, b_g, M1, M2, Ma, Ms, beta, s_init, eps: float = 1e-6):
    DG = e.shape[-1]
    if e.dtype == torch.float64 or not e.is_cuda:
        return grouped_state_channel_ref(e, b_g, M1, M2, Ma, Ms, beta, s_init, eps)
    if DG in (32, 64) and e.dtype == torch.bfloat16:
        return _GroupedStateChannelFn.apply(e, b_g, M1, M2, Ma, Ms, beta, s_init, eps)
    return _GroupedStateChannelBmmFn.apply(e, b_g, M1, M2, Ma, Ms, beta, s_init, eps)


def gsc_prefix_overlap_infer(eb, M12, Ma, Ms, beta, G_dim: int, DG: int, chunk: int = 32, overlap: int = 16, eps: float = 1e-6, dual_readout: bool = False):
    B, T, _ = eb.shape
    n_ch = (T + chunk - 1) // chunk
    BM = 16
    nw = 2 if DG == 32 else 4
    z_out = torch.empty((B, T, G_dim * DG), device=eb.device, dtype=eb.dtype)
    s_out = torch.empty((B, T, G_dim * DG), device=eb.device, dtype=eb.dtype)
    _gsc_prefix_overlap_infer_kernel[(triton.cdiv(B * n_ch, BM), G_dim)](
        eb.contiguous(), M12, Ma, Ms, beta.contiguous(), z_out, s_out, B, T, n_ch, G_dim,
        CHUNK=chunk, OVERLAP=overlap, eps=eps, DG=DG, BM=BM, DUAL_READOUT=dual_readout, num_warps=nw,
    )
    return z_out, s_out


def gsc_draft_fused_infer(eb, s_pref, points, M12, Ma, Ms, beta, G_dim: int, DG: int, eps: float = 1e-6, dual_readout: bool = False):
    B, P, K_len, _ = eb.shape
    T_pref = s_pref.shape[1]
    z_out = torch.empty((B, P, K_len, G_dim * DG), device=eb.device, dtype=eb.dtype)
    pts_i32 = points if (points.dtype == torch.int32 and points.is_contiguous()) else points.contiguous().to(torch.int32)
    BM = 16
    nw = 2 if DG == 32 else 8
    _gsc_draft_fused_infer_kernel[(triton.cdiv(B * P, BM), G_dim)](
        eb.contiguous(), s_pref.contiguous(), pts_i32, M12, Ma, Ms, beta.contiguous(), z_out,
        B * P, P, K_len, T_pref, G_dim, eps=eps, DG=DG, BM=BM, DUAL_READOUT=dual_readout, num_warps=nw,
    )
    return z_out


@triton.jit
def _gsc_chunk_fused_infer_kernel(
    EB_ptr, S0_ptr, M12_ptr, MA_ptr, MS_ptr, BETA_ptr, Z_OUT_ptr, S_OUT_ptr,
    L_LEN, G_DIM,
    eps: tl.constexpr,
    DG: tl.constexpr,
    BM: tl.constexpr,
):
    # Incremental prefix chunk inference kernel (B=1, pre-cached M12/Ma/Ms).
    g_idx = tl.program_id(0)
    offs_n = tl.arange(0, BM)
    mask_n = offs_n < 1
    offs_d = tl.arange(0, DG)
    offs_2d = tl.arange(0, 2 * DG)

    m12 = tl.load(M12_ptr + g_idx * DG * (2 * DG) + offs_d[:, None] * (2 * DG) + offs_2d[None, :])
    m_off = g_idx * DG * DG + offs_d[:, None] * DG + offs_d[None, :]
    ma = tl.load(MA_ptr + m_off)
    ms = tl.load(MS_ptr + m_off)
    beta = tl.load(BETA_ptr + g_idx * DG + offs_d).to(tl.float32)

    S_DIM = G_DIM * DG
    eb_stride = S_DIM + G_DIM
    s = tl.load(S0_ptr + offs_n[:, None] * S_DIM + g_idx * DG + offs_d[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
    inv_d = 1.0 / DG

    for t in range(L_LEN):
        eb_row = t * eb_stride
        et = tl.load(EB_ptr + eb_row + offs_n[:, None] * 0 + g_idx * DG + offs_d[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        bg = tl.load(EB_ptr + eb_row + S_DIM + g_idx).to(tl.float32)

        a_s = tl.dot(s.to(tl.bfloat16), ma).to(tl.float32)
        alpha = tl.sigmoid(a_s + bg + beta[None, :])
        v_raw = alpha * s + (1.0 - alpha) * et
        v = v_raw * tl.rsqrt(tl.sum(v_raw * v_raw, axis=1, keep_dims=True) * inv_d + eps)

        v_bf = v.to(tl.bfloat16)
        u12 = tl.dot(v_bf, m12).to(tl.float32)
        u1, u2 = tl.split(tl.reshape(u12, [BM, DG, 2]))
        v_rot = tl.dot(v_bf, ms).to(tl.float32)

        zt = (u1 * tl.sigmoid(u1)) * u2
        th1 = 2.0 * tl.sigmoid(2.0 * u1) - 1.0
        raw = v_rot + 0.5 * th1 * u2
        s = raw * tl.rsqrt(tl.sum(raw * raw, axis=1, keep_dims=True) * inv_d + eps)

        out_off = t * S_DIM + offs_n[:, None] * 0 + g_idx * DG + offs_d[None, :]
        tl.store(Z_OUT_ptr + out_off, zt.to(Z_OUT_ptr.dtype.element_ty), mask=mask_n[:, None])
        tl.store(S_OUT_ptr + out_off, s.to(S_OUT_ptr.dtype.element_ty), mask=mask_n[:, None])


def gsc_chunk_fused_infer(eb, s0, M12, Ma, Ms, beta, G_dim: int, DG: int, eps: float = 1e-6):
    # eb: (L, S + G), s0: (1, S) -> returns z_out: (L, S), s_out: (L, S)
    L_len = eb.shape[0]
    S_dim = G_dim * DG
    z_out = torch.empty((L_len, S_dim), device=eb.device, dtype=eb.dtype)
    s_out = torch.empty((L_len, S_dim), device=eb.device, dtype=eb.dtype)
    nw = 2 if DG == 32 else 4
    _gsc_chunk_fused_infer_kernel[(G_dim,)](
        eb.contiguous(), s0.contiguous(), M12, Ma, Ms, beta.contiguous(), z_out, s_out,
        L_len, G_dim, eps=eps, DG=DG, BM=16, num_warps=nw,
    )
    return z_out, s_out


@triton.jit
def _gsc_vec1d_infer_kernel(
    EB_ptr, S0_ptr, M1T_ptr, M2T_ptr, MAT_ptr, MST_ptr, BETA_ptr, Z_OUT_ptr, S_OUT_ptr,
    L_LEN, G_DIM,
    WRITE_S: tl.constexpr,
    eps: tl.constexpr,
    DG: tl.constexpr,
):
    """Single-warp 1D vector GSC kernel with BF16-resident transition matrices."""
    g_idx = tl.program_id(0)
    offs_d = tl.arange(0, DG)
    m_off = g_idx * DG * DG + offs_d[:, None] * DG + offs_d[None, :]
    m1t = tl.load(M1T_ptr + m_off)
    m2t = tl.load(M2T_ptr + m_off)
    mat = tl.load(MAT_ptr + m_off)
    mst = tl.load(MST_ptr + m_off)
    beta = tl.load(BETA_ptr + g_idx * DG + offs_d).to(tl.float32)

    S_DIM = G_DIM * DG
    eb_stride = S_DIM + G_DIM
    s = tl.load(S0_ptr + g_idx * DG + offs_d).to(tl.float32)
    inv_d = 1.0 / DG

    for t in range(L_LEN):
        eb_row = t * eb_stride
        et = tl.load(EB_ptr + eb_row + g_idx * DG + offs_d).to(tl.float32)
        bg = tl.load(EB_ptr + eb_row + S_DIM + g_idx).to(tl.float32)

        a_s = tl.sum(mat.to(tl.float32) * s[None, :], axis=1)
        alpha = tl.sigmoid(a_s + bg + beta)
        v_raw = alpha * s + (1.0 - alpha) * et
        v = v_raw * tl.rsqrt(tl.sum(v_raw * v_raw, axis=0) * inv_d + eps)

        u1 = tl.sum(m1t.to(tl.float32) * v[None, :], axis=1)
        u2 = tl.sum(m2t.to(tl.float32) * v[None, :], axis=1)
        v_rot = tl.sum(mst.to(tl.float32) * v[None, :], axis=1)

        zt = (u1 * tl.sigmoid(u1)) * u2
        th1 = 2.0 * tl.sigmoid(2.0 * u1) - 1.0
        raw = v_rot + 0.5 * th1 * u2
        s = raw * tl.rsqrt(tl.sum(raw * raw, axis=0) * inv_d + eps)

        out_off = t * S_DIM + g_idx * DG + offs_d
        tl.store(Z_OUT_ptr + out_off, zt.to(Z_OUT_ptr.dtype.element_ty))
        if WRITE_S:
            tl.store(S_OUT_ptr + out_off, s.to(S_OUT_ptr.dtype.element_ty))


@torch.library.custom_op("spancast_serving::gsc_vec1d_infer", mutates_args=())
def gsc_vec1d_infer(
    eb: torch.Tensor, s0: torch.Tensor, M1T: torch.Tensor, M2T: torch.Tensor,
    MAT: torch.Tensor, MST: torch.Tensor, beta: torch.Tensor,
    G_dim: int, DG: int, write_s: bool = True, eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    L_len = eb.shape[0]
    S_dim = G_dim * DG
    z_out = torch.empty((L_len, S_dim), device=eb.device, dtype=eb.dtype)
    s_out = torch.empty((L_len if write_s else 1, S_dim), device=eb.device, dtype=eb.dtype)
    nw = 1 if DG == 32 else 4
    _gsc_vec1d_infer_kernel[(G_dim,)](
        eb.contiguous(), s0.contiguous(), M1T, M2T,
        MAT, MST, beta, z_out, s_out,
        L_len, G_dim, WRITE_S=write_s, eps=eps, DG=DG, num_warps=nw,
    )
    return z_out, s_out


@gsc_vec1d_infer.register_fake
def _(eb, s0, M1T, M2T, MAT, MST, beta, G_dim: int, DG: int, write_s: bool = True, eps: float = 1e-6):
    L_len = eb.shape[0]
    S_dim = G_dim * DG
    return eb.new_empty((L_len, S_dim)), eb.new_empty((L_len if write_s else 1, S_dim))


@triton.jit
def _gsc_tc16_batched_infer_kernel(
    EB_ptr, S0_ptr, M12_ptr, MA_ptr, MS_ptr, BETA_ptr, Z_OUT_ptr,
    K_LEN, G_DIM,
    eps: tl.constexpr,
    DG: tl.constexpr,
):
    """Batched BF16 Tensor-Core GSC scan for P=16 draft branches."""
    g_idx = tl.program_id(0)
    offs_p = tl.arange(0, 16)
    offs_d = tl.arange(0, DG)
    offs_2d = tl.arange(0, 2 * DG)

    m12 = tl.load(M12_ptr + g_idx * DG * (2 * DG) + offs_d[:, None] * (2 * DG) + offs_2d[None, :])
    m_off = g_idx * DG * DG + offs_d[:, None] * DG + offs_d[None, :]
    ma = tl.load(MA_ptr + m_off)
    ms = tl.load(MS_ptr + m_off)
    beta = tl.load(BETA_ptr + g_idx * DG + offs_d).to(tl.float32)

    S_DIM = G_DIM * DG
    eb_stride = S_DIM + G_DIM
    s_init = tl.load(S0_ptr + g_idx * DG + offs_d).to(tl.float32)
    s = tl.broadcast_to(s_init[None, :], [16, DG])
    inv_d = 1.0 / DG

    p_eb_base = offs_p * (K_LEN * eb_stride)
    p_z_base = offs_p * (K_LEN * S_DIM) + g_idx * DG

    for k in range(K_LEN):
        eb_row = p_eb_base + k * eb_stride
        et = tl.load(EB_ptr + eb_row[:, None] + g_idx * DG + offs_d[None, :]).to(tl.float32)
        bg = tl.load(EB_ptr + eb_row + S_DIM + g_idx).to(tl.float32)

        a_s = tl.dot(s.to(tl.bfloat16), ma).to(tl.float32)
        alpha = tl.sigmoid(a_s + bg[:, None] + beta[None, :])
        v_raw = alpha * s + (1.0 - alpha) * et
        v = v_raw * tl.rsqrt(tl.sum(v_raw * v_raw, axis=1, keep_dims=True) * inv_d + eps)

        v_bf = v.to(tl.bfloat16)
        u12 = tl.dot(v_bf, m12).to(tl.float32)
        u1, u2 = tl.split(tl.reshape(u12, [16, DG, 2]))
        v_rot = tl.dot(v_bf, ms).to(tl.float32)

        zt = (u1 * tl.sigmoid(u1)) * u2
        th1 = 2.0 * tl.sigmoid(2.0 * u1) - 1.0
        raw = v_rot + 0.5 * th1 * u2
        s = raw * tl.rsqrt(tl.sum(raw * raw, axis=1, keep_dims=True) * inv_d + eps)

        tl.store(Z_OUT_ptr + p_z_base[:, None] + k * S_DIM + offs_d[None, :], zt.to(Z_OUT_ptr.dtype.element_ty))


@torch.library.custom_op("spancast_serving::gsc_tc16_batched_infer", mutates_args=())
def gsc_tc16_batched_infer(
    eb: torch.Tensor, s0: torch.Tensor, M12: torch.Tensor, MA: torch.Tensor,
    MS: torch.Tensor, beta: torch.Tensor, G_dim: int, DG: int, eps: float = 1e-6,
) -> torch.Tensor:
    P_dim, K_len, _ = eb.shape
    assert P_dim == 16
    S_dim = G_dim * DG
    z_out = torch.empty((P_dim, K_len, S_dim), device=eb.device, dtype=eb.dtype)
    _gsc_tc16_batched_infer_kernel[(G_dim,)](
        eb.contiguous(), s0.contiguous(), M12, MA, MS, beta, z_out,
        K_len, G_dim, eps=eps, DG=DG, num_warps=4,
    )
    return z_out


@gsc_tc16_batched_infer.register_fake
def _(eb, s0, M12, MA, MS, beta, G_dim: int, DG: int, eps: float = 1e-6):
    P_dim, K_len, _ = eb.shape
    return eb.new_empty((P_dim, K_len, G_dim * DG))


@triton.jit
def _fused_cross_mix_infer_kernel(
    Z_ptr, C_ptr, A_ptr, OUT_ptr,
    G_DIM,
    G_PAD: tl.constexpr,
    DG: tl.constexpr,
    eps: tl.constexpr,
):
    """Single-pass SRAM Tensor-Core Cross-Group Mix kernel: z + RMSNorm(z * (C_mix @ z)) * alpha_mix."""
    n_idx = tl.program_id(0)
    offs_g = tl.arange(0, G_PAD)
    offs_d = tl.arange(0, DG)
    mask_g = offs_g < G_DIM

    c_mat = tl.load(C_ptr + offs_g[:, None] * G_PAD + offs_g[None, :])
    z_off = n_idx * (G_DIM * DG) + offs_g[:, None] * DG + offs_d[None, :]
    z_bf = tl.load(Z_ptr + z_off, mask=mask_g[:, None], other=0.0)
    a_mat = tl.load(A_ptr + offs_g[:, None] * DG + offs_d[None, :]).to(tl.float32)

    zp = tl.dot(c_mat, z_bf).to(tl.float32)
    zf = z_bf.to(tl.float32)
    prod = zf * zp
    inv = tl.rsqrt(tl.sum(prod * prod, axis=1, keep_dims=True) * (1.0 / DG) + eps)
    out = zf + (prod * inv) * a_mat
    tl.store(OUT_ptr + z_off, out.to(OUT_ptr.dtype.element_ty), mask=mask_g[:, None])


@torch.library.custom_op("spancast_serving::fused_cross_mix_infer", mutates_args=())
def fused_cross_mix_infer(
    z_flat: torch.Tensor, c_pad: torch.Tensor, a_pad: torch.Tensor, G_dim: int, DG: int, eps: float = 1e-6,
) -> torch.Tensor:
    N = z_flat.shape[0]
    G_PAD = c_pad.shape[0]
    out = torch.empty_like(z_flat)
    _fused_cross_mix_infer_kernel[(N,)](
        z_flat.contiguous(), c_pad, a_pad, out, G_dim, G_PAD=G_PAD, DG=DG, eps=eps, num_warps=2,
    )
    return out


@fused_cross_mix_infer.register_fake
def _(z_flat, c_pad, a_pad, G_dim: int, DG: int, eps: float = 1e-6):
    return torch.empty_like(z_flat)


@triton.jit
def _gsc_vec1d_batched_infer_kernel(
    EB_ptr, S0_ptr, M1T_ptr, M2T_ptr, MAT_ptr, MST_ptr, BETA_ptr, Z_OUT_ptr,
    N_DIM, K_LEN, G_DIM,
    eps: tl.constexpr,
    DG: tl.constexpr,
):
    """Single-warp (nw=1) batched 1D scan across (P, G) with BF16-resident matrices (zero FP32 reg spill)."""
    n_idx = tl.program_id(0)
    g_idx = tl.program_id(1)
    offs_d = tl.arange(0, DG)
    m_off = g_idx * DG * DG + offs_d[:, None] * DG + offs_d[None, :]
    m1t = tl.load(M1T_ptr + m_off)
    m2t = tl.load(M2T_ptr + m_off)
    mat = tl.load(MAT_ptr + m_off)
    mst = tl.load(MST_ptr + m_off)
    beta = tl.load(BETA_ptr + g_idx * DG + offs_d).to(tl.float32)

    S_DIM = G_DIM * DG
    eb_stride = S_DIM + G_DIM
    s = tl.load(S0_ptr + g_idx * DG + offs_d).to(tl.float32)
    inv_d = 1.0 / DG

    for k in range(K_LEN):
        eb_row = (n_idx * K_LEN + k) * eb_stride
        et = tl.load(EB_ptr + eb_row + g_idx * DG + offs_d).to(tl.float32)
        bg = tl.load(EB_ptr + eb_row + S_DIM + g_idx).to(tl.float32)

        a_s = tl.sum(mat.to(tl.float32) * s[None, :], axis=1)
        alpha = tl.sigmoid(a_s + bg + beta)
        v_raw = alpha * s + (1.0 - alpha) * et
        v = v_raw * tl.rsqrt(tl.sum(v_raw * v_raw, axis=0) * inv_d + eps)

        u1 = tl.sum(m1t.to(tl.float32) * v[None, :], axis=1)
        u2 = tl.sum(m2t.to(tl.float32) * v[None, :], axis=1)
        v_rot = tl.sum(mst.to(tl.float32) * v[None, :], axis=1)

        zt = (u1 * tl.sigmoid(u1)) * u2
        th1 = 2.0 * tl.sigmoid(2.0 * u1) - 1.0
        raw = v_rot + 0.5 * th1 * u2
        s = raw * tl.rsqrt(tl.sum(raw * raw, axis=0) * inv_d + eps)

        tl.store(Z_OUT_ptr + (n_idx * K_LEN + k) * S_DIM + g_idx * DG + offs_d, zt.to(Z_OUT_ptr.dtype.element_ty))


@torch.library.custom_op("spancast_serving::gsc_vec1d_batched_infer", mutates_args=())
def gsc_vec1d_batched_infer(
    eb: torch.Tensor, s0: torch.Tensor, M1T: torch.Tensor, M2T: torch.Tensor,
    MAT: torch.Tensor, MST: torch.Tensor, beta: torch.Tensor,
    G_dim: int, DG: int, eps: float = 1e-6,
) -> torch.Tensor:
    P_dim, K_len, _ = eb.shape
    S_dim = G_dim * DG
    z_out = torch.empty((P_dim, K_len, S_dim), device=eb.device, dtype=eb.dtype)
    _gsc_vec1d_batched_infer_kernel[(P_dim, G_dim)](
        eb.contiguous(), s0.contiguous(), M1T, M2T,
        MAT, MST, beta, z_out,
        P_dim, K_len, G_dim, eps=eps, DG=DG, num_warps=1,
    )
    return z_out


@gsc_vec1d_batched_infer.register_fake
def _(eb, s0, M1T, M2T, MAT, MST, beta, G_dim: int, DG: int, eps: float = 1e-6):
    P_dim, K_len, _ = eb.shape
    return eb.new_empty((P_dim, K_len, G_dim * DG))
