"""Fused continuous-phase rotary, head-RMSNorm, and KV-cache write Triton kernels for Spancast."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _spancast_prefix_prep_write_kernel(
    PROJ_ptr, QNW_ptr, KNW_ptr, FREQ_ptr, TAUB_ptr, POSE_ptr, POSCL_ptr,
    QROT_ptr, KROT_ptr, VOUT_ptr, TAU_ptr, PREFK_ptr, PREFV_ptr,
    E_LEN, T_CACHE, phase_scale, eps,
    H: tl.constexpr, D: tl.constexpr, D_HALF: tl.constexpr,
):
    e = tl.program_id(0)
    h = tl.program_id(1)
    i = tl.arange(0, D_HALF)
    W = H * D
    proj_stride = 3 * W + 2 * H
    base_p = e * proj_stride

    q_off = base_p + h * D
    k_off = base_p + W + h * D
    v_off = base_p + 2 * W + h * D

    q0 = tl.load(PROJ_ptr + q_off + 2 * i).to(tl.float32)
    q1 = tl.load(PROJ_ptr + q_off + 2 * i + 1).to(tl.float32)
    k0 = tl.load(PROJ_ptr + k_off + 2 * i).to(tl.float32)
    k1 = tl.load(PROJ_ptr + k_off + 2 * i + 1).to(tl.float32)
    v0 = tl.load(PROJ_ptr + v_off + 2 * i)
    v1 = tl.load(PROJ_ptr + v_off + 2 * i + 1)

    inv_d = 1.0 / D
    inv_q = tl.rsqrt((tl.sum(q0 * q0, axis=0) + tl.sum(q1 * q1, axis=0)) * inv_d + eps)
    inv_k = tl.rsqrt((tl.sum(k0 * k0, axis=0) + tl.sum(k1 * k1, axis=0)) * inv_d + eps)

    qw0 = tl.load(QNW_ptr + h * D + 2 * i).to(tl.float32)
    qw1 = tl.load(QNW_ptr + h * D + 2 * i + 1).to(tl.float32)
    kw0 = tl.load(KNW_ptr + h * D + 2 * i).to(tl.float32)
    kw1 = tl.load(KNW_ptr + h * D + 2 * i + 1).to(tl.float32)

    dt = QROT_ptr.dtype.element_ty
    qn0 = (q0 * inv_q * qw0).to(dt).to(tl.float32)
    qn1 = (q1 * inv_q * qw1).to(dt).to(tl.float32)
    kn0 = (k0 * inv_k * kw0).to(dt).to(tl.float32)
    kn1 = (k1 * inv_k * kw1).to(dt).to(tl.float32)

    phi = tl.load(PROJ_ptr + base_p + 3 * W + h).to(tl.float32)
    tau_r = tl.load(PROJ_ptr + base_p + 3 * W + H + h).to(tl.float32)
    tau_b = tl.load(TAUB_ptr + h).to(tl.float32)
    pos_f = tl.load(POSE_ptr + e).to(tl.float32)
    th_phi = libdevice.tanh(phi)
    eff = pos_f + phase_scale * th_phi
    freq = tl.load(FREQ_ptr + h * D_HALF + i).to(tl.float32)
    ang = eff * freq
    c = libdevice.cos(ang).to(dt).to(tl.float32)
    s = libdevice.sin(ang).to(dt).to(tl.float32)

    qr0 = (qn0 * c - qn1 * s).to(dt)
    qr1 = (qn0 * s + qn1 * c).to(dt)
    kr0 = (kn0 * c - kn1 * s).to(dt)
    kr1 = (kn0 * s + kn1 * c).to(dt)

    out_off = (h * E_LEN + e) * D
    tl.store(QROT_ptr + out_off + 2 * i, qr0)
    tl.store(QROT_ptr + out_off + 2 * i + 1, qr1)
    tl.store(KROT_ptr + out_off + 2 * i, kr0)
    tl.store(KROT_ptr + out_off + 2 * i + 1, kr1)
    tl.store(VOUT_ptr + out_off + 2 * i, v0)
    tl.store(VOUT_ptr + out_off + 2 * i + 1, v1)
    tl.store(TAU_ptr + h * E_LEN + e, (tau_r + tau_b).to(TAU_ptr.dtype.element_ty))

    dst_pos = tl.load(POSCL_ptr + e)
    cache_off = (h * T_CACHE + dst_pos) * D
    tl.store(PREFK_ptr + cache_off + 2 * i, kr0)
    tl.store(PREFK_ptr + cache_off + 2 * i + 1, kr1)
    tl.store(PREFV_ptr + cache_off + 2 * i, v0)
    tl.store(PREFV_ptr + cache_off + 2 * i + 1, v1)


@triton.jit
def _spancast_solver_qkv_prep_kernel(
    INP_ptr, QNW_ptr, KNW_ptr, FREQ_ptr, TAUB_ptr, PT_ptr,
    QROT_ptr, KROT_ptr, VOUT_ptr, TAU_ptr,
    K_LEN, phase_scale, eps,
    H: tl.constexpr, D: tl.constexpr, D_HALF: tl.constexpr,
    HAS_OBS: tl.constexpr,
):
    pk = tl.program_id(0)
    h = tl.program_id(1)
    p = pk // K_LEN
    k = pk % K_LEN
    i = tl.arange(0, D_HALF)
    W = H * D
    inp_stride = (3 * W + 3 * H) if HAS_OBS else (W + 2 * H)
    base_in = pk * inp_stride
    inv_d = 1.0 / D
    dt = QROT_ptr.dtype.element_ty

    q0 = tl.load(INP_ptr + base_in + h * D + 2 * i).to(tl.float32)
    q1 = tl.load(INP_ptr + base_in + h * D + 2 * i + 1).to(tl.float32)
    inv_q = tl.rsqrt((tl.sum(q0 * q0, axis=0) + tl.sum(q1 * q1, axis=0)) * inv_d + eps)
    qw0 = tl.load(QNW_ptr + h * D + 2 * i).to(tl.float32)
    qw1 = tl.load(QNW_ptr + h * D + 2 * i + 1).to(tl.float32)
    qn0 = (q0 * inv_q * qw0).to(dt).to(tl.float32)
    qn1 = (q1 * inv_q * qw1).to(dt).to(tl.float32)

    phi_q = tl.load(INP_ptr + base_in + W + h).to(tl.float32)
    tau_r = tl.load(INP_ptr + base_in + W + H + h).to(tl.float32)
    tau_b = tl.load(TAUB_ptr + h).to(tl.float32)
    pos_f = tl.load(PT_ptr).to(tl.float32) + 1.0 + k.to(tl.float32)
    freq = tl.load(FREQ_ptr + h * D_HALF + i).to(tl.float32)

    eff_q = pos_f + phase_scale * libdevice.tanh(phi_q)
    ang_q = eff_q * freq
    cq = libdevice.cos(ang_q).to(dt).to(tl.float32)
    sq = libdevice.sin(ang_q).to(dt).to(tl.float32)

    out_off = ((p * H + h) * K_LEN + k) * D
    tl.store(QROT_ptr + out_off + 2 * i, (qn0 * cq - qn1 * sq).to(dt))
    tl.store(QROT_ptr + out_off + 2 * i + 1, (qn0 * sq + qn1 * cq).to(dt))
    tl.store(TAU_ptr + (p * H + h) * K_LEN + k, (tau_r + tau_b).to(TAU_ptr.dtype.element_ty))

    if HAS_OBS:
        obs_base = base_in + W + 2 * H
        ko0 = tl.load(INP_ptr + obs_base + h * D + 2 * i).to(tl.float32)
        ko1 = tl.load(INP_ptr + obs_base + h * D + 2 * i + 1).to(tl.float32)
        vo0 = tl.load(INP_ptr + obs_base + W + h * D + 2 * i)
        vo1 = tl.load(INP_ptr + obs_base + W + h * D + 2 * i + 1)
        phi_o = tl.load(INP_ptr + obs_base + 2 * W + h).to(tl.float32)

        inv_k = tl.rsqrt((tl.sum(ko0 * ko0, axis=0) + tl.sum(ko1 * ko1, axis=0)) * inv_d + eps)
        kw0 = tl.load(KNW_ptr + h * D + 2 * i).to(tl.float32)
        kw1 = tl.load(KNW_ptr + h * D + 2 * i + 1).to(tl.float32)
        kn0 = (ko0 * inv_k * kw0).to(dt).to(tl.float32)
        kn1 = (ko1 * inv_k * kw1).to(dt).to(tl.float32)

        eff_o = pos_f + phase_scale * libdevice.tanh(phi_o)
        ang_o = eff_o * freq
        co = libdevice.cos(ang_o).to(dt).to(tl.float32)
        so = libdevice.sin(ang_o).to(dt).to(tl.float32)

        tl.store(KROT_ptr + out_off + 2 * i, (kn0 * co - kn1 * so).to(dt))
        tl.store(KROT_ptr + out_off + 2 * i + 1, (kn0 * so + kn1 * co).to(dt))
        tl.store(VOUT_ptr + out_off + 2 * i, vo0)
        tl.store(VOUT_ptr + out_off + 2 * i + 1, vo1)


@triton.jit
def _fused_qkv_phase_kernel(
    PROJ_ptr, QNW_ptr, KNW_ptr, LF_ptr, TB_ptr, PTS_ptr,
    QR_ptr, KR_ptr, V_ptr, TAU_ptr,
    P, L, H,
    IS_DRAFT: tl.constexpr,
    W: tl.constexpr,
    DK: tl.constexpr,
    HALF_DK: tl.constexpr,
    EPS: tl.constexpr,
):
    pid = tl.program_id(0)
    h_idx = pid % H
    pl = pid // H
    l_idx = pl % L
    bp = pl // L

    proj_stride = 3 * W + 2 * H
    row_base = pl * proj_stride
    offs_d = tl.arange(0, DK)
    offs_h = tl.arange(0, HALF_DK)

    q_raw = tl.load(PROJ_ptr + row_base + h_idx * DK + offs_d).to(tl.float32)
    k_raw = tl.load(PROJ_ptr + row_base + W + h_idx * DK + offs_d).to(tl.float32)
    v_raw = tl.load(PROJ_ptr + row_base + 2 * W + h_idx * DK + offs_d)
    phi_off = tl.load(PROJ_ptr + row_base + 3 * W + h_idx).to(tl.float32)
    tau_raw = tl.load(PROJ_ptr + row_base + 3 * W + H + h_idx).to(tl.float32)
    tau_b = tl.load(TB_ptr + h_idx).to(tl.float32)

    q_inv = tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) / DK + EPS)
    k_inv = tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) / DK + EPS)

    if IS_DRAFT:
        p_idx = bp % P
        pos = tl.load(PTS_ptr + p_idx).to(tl.float32) + 1.0 + l_idx.to(tl.float32)
    else:
        pos = l_idx.to(tl.float32)
    x2 = tl.minimum(tl.maximum(2.0 * phi_off, -20.0), 20.0)
    e2 = tl.exp(x2)
    th = (e2 - 1.0) / (e2 + 1.0)
    eff_pos = pos + 0.5 * th

    lf = tl.load(LF_ptr + h_idx * HALF_DK + offs_h).to(tl.float32)
    lf = tl.minimum(tl.maximum(lf, -12.0), 2.0)
    ang = eff_pos * tl.exp(lf)
    c = tl.cos(ang)
    s = tl.sin(ang)

    q_ev = tl.load(PROJ_ptr + row_base + h_idx * DK + 2 * offs_h).to(tl.float32) * q_inv * tl.load(QNW_ptr + h_idx * DK + 2 * offs_h).to(tl.float32)
    q_od = tl.load(PROJ_ptr + row_base + h_idx * DK + 2 * offs_h + 1).to(tl.float32) * q_inv * tl.load(QNW_ptr + h_idx * DK + 2 * offs_h + 1).to(tl.float32)
    k_ev = tl.load(PROJ_ptr + row_base + W + h_idx * DK + 2 * offs_h).to(tl.float32) * k_inv * tl.load(KNW_ptr + h_idx * DK + 2 * offs_h).to(tl.float32)
    k_od = tl.load(PROJ_ptr + row_base + W + h_idx * DK + 2 * offs_h + 1).to(tl.float32) * k_inv * tl.load(KNW_ptr + h_idx * DK + 2 * offs_h + 1).to(tl.float32)

    out_base = (bp * H + h_idx) * L * DK + l_idx * DK
    tl.store(QR_ptr + out_base + 2 * offs_h, (q_ev * c - q_od * s).to(QR_ptr.dtype.element_ty))
    tl.store(QR_ptr + out_base + 2 * offs_h + 1, (q_ev * s + q_od * c).to(QR_ptr.dtype.element_ty))
    tl.store(KR_ptr + out_base + 2 * offs_h, (k_ev * c - k_od * s).to(KR_ptr.dtype.element_ty))
    tl.store(KR_ptr + out_base + 2 * offs_h + 1, (k_ev * s + k_od * c).to(KR_ptr.dtype.element_ty))
    tl.store(V_ptr + out_base + offs_d, v_raw)
    tl.store(TAU_ptr + (bp * H + h_idx) * L + l_idx, (tau_raw + tau_b).to(TAU_ptr.dtype.element_ty))


def fused_qkv_phase_infer(proj, q_norm_w, k_norm_w, log_freq, tau_bias, points, H: int, dk: int, eps: float):
    is_draft = points is not None
    if is_draft:
        B, P, L, _ = proj.shape
        BP = B * P
        out_shape = (B, P, H, L, dk)
        tau_shape = (B, P, H, L)
        pts_arg = points.contiguous()
    else:
        B, L, _ = proj.shape
        P = 1
        BP = B
        out_shape = (B, H, L, dk)
        tau_shape = (B, H, L)
        pts_arg = tau_bias
    W = H * dk
    qr = torch.empty(out_shape, device=proj.device, dtype=proj.dtype)
    kr = torch.empty(out_shape, device=proj.device, dtype=proj.dtype)
    v = torch.empty(out_shape, device=proj.device, dtype=proj.dtype)
    tau = torch.empty(tau_shape, device=proj.device, dtype=proj.dtype)
    _fused_qkv_phase_kernel[(BP * L * H,)](
        proj.contiguous(), q_norm_w.contiguous(), k_norm_w.contiguous(),
        log_freq.contiguous(), tau_bias.contiguous(), pts_arg,
        qr, kr, v, tau,
        P, L, H,
        IS_DRAFT=is_draft, W=W, DK=dk, HALF_DK=dk // 2, EPS=eps,
        num_warps=2,
    )
    return qr, kr, v, tau


@torch.library.custom_op("spancast_serving::prefix_prep_write", mutates_args=("pref_k", "pref_v"))
def spancast_prefix_prep_write(
    proj: torch.Tensor, q_norm_w: torch.Tensor, k_norm_w: torch.Tensor,
    freq: torch.Tensor, tau_b: torch.Tensor, pos_e: torch.Tensor, pos_cl: torch.Tensor,
    pref_k: torch.Tensor, pref_v: torch.Tensor,
    phase_scale: float, eps: float, h: int, d: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pc = proj.contiguous()
    E = pc.shape[0]
    T_cache = pref_k.shape[2]
    q_rot = torch.empty((1, h, E, d), device=pc.device, dtype=pc.dtype)
    k_rot = torch.empty((1, h, E, d), device=pc.device, dtype=pc.dtype)
    v_out = torch.empty((1, h, E, d), device=pc.device, dtype=pc.dtype)
    tau = torch.empty((1, h, E), device=pc.device, dtype=pc.dtype)
    nw = 1 if d <= 64 else 2
    _spancast_prefix_prep_write_kernel[(E, h)](
        pc, q_norm_w.contiguous(), k_norm_w.contiguous(), freq.contiguous(), tau_b.contiguous(),
        pos_e.contiguous(), pos_cl.contiguous(),
        q_rot, k_rot, v_out, tau, pref_k, pref_v,
        E, T_cache, float(phase_scale), float(eps),
        H=int(h), D=int(d), D_HALF=int(d // 2), num_warps=nw,
    )
    return q_rot, k_rot, v_out, tau


@spancast_prefix_prep_write.register_fake
def _(proj, q_norm_w, k_norm_w, freq, tau_b, pos_e, pos_cl, pref_k, pref_v, phase_scale, eps, h, d):
    E = proj.shape[0]
    return (
        proj.new_empty((1, h, E, d)),
        proj.new_empty((1, h, E, d)),
        proj.new_empty((1, h, E, d)),
        proj.new_empty((1, h, E)),
    )


@torch.library.custom_op("spancast_serving::solver_qkv_prep", mutates_args=())
def spancast_solver_qkv_prep(
    inp: torch.Tensor, q_norm_w: torch.Tensor, k_norm_w: torch.Tensor,
    freq: torch.Tensor, tau_b: torch.Tensor, pt: torch.Tensor,
    phase_scale: float, eps: float, h: int, d: int, has_obs: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ic = inp.contiguous()
    _, P, K_len, _ = ic.shape
    q_rot = torch.empty((1, P, h, K_len, d), device=ic.device, dtype=ic.dtype)
    tau = torch.empty((1, P, h, K_len), device=ic.device, dtype=ic.dtype)
    if has_obs:
        k_rot = torch.empty((1, P, h, K_len, d), device=ic.device, dtype=ic.dtype)
        v_out = torch.empty((1, P, h, K_len, d), device=ic.device, dtype=ic.dtype)
    else:
        k_rot = torch.empty((1, 1, 1, 1, 1), device=ic.device, dtype=ic.dtype)
        v_out = torch.empty((1, 1, 1, 1, 1), device=ic.device, dtype=ic.dtype)
    nw = 1 if d <= 64 else 2
    _spancast_solver_qkv_prep_kernel[(P * K_len, h)](
        ic, q_norm_w.contiguous(), k_norm_w.contiguous(), freq.contiguous(), tau_b.contiguous(), pt,
        q_rot, k_rot, v_out, tau,
        K_len, float(phase_scale), float(eps),
        H=int(h), D=int(d), D_HALF=int(d // 2), HAS_OBS=bool(has_obs), num_warps=nw,
    )
    return q_rot, k_rot, v_out, tau


@triton.jit
def _spancast_prefix_prep_write_batched_kernel(
    PROJ_ptr, QNW_ptr, KNW_ptr, FREQ_ptr, TAUB_ptr, POSE_ptr, POSCL_ptr, MVALID_ptr, SLOTS_ptr,
    QROT_ptr, KROT_ptr, VOUT_ptr, TAU_ptr, PREFK_ptr, PREFV_ptr,
    B_DIM, E_LEN, T_CACHE, phase_scale, eps,
    H: tl.constexpr, D: tl.constexpr, D_HALF: tl.constexpr,
):
    be = tl.program_id(0)
    h = tl.program_id(1)
    b = be // E_LEN
    e = be % E_LEN
    i = tl.arange(0, D_HALF)
    W = H * D
    proj_stride = 3 * W + 2 * H
    base_p = be * proj_stride

    q_off = base_p + h * D
    k_off = base_p + W + h * D
    v_off = base_p + 2 * W + h * D

    q0 = tl.load(PROJ_ptr + q_off + 2 * i).to(tl.float32)
    q1 = tl.load(PROJ_ptr + q_off + 2 * i + 1).to(tl.float32)
    k0 = tl.load(PROJ_ptr + k_off + 2 * i).to(tl.float32)
    k1 = tl.load(PROJ_ptr + k_off + 2 * i + 1).to(tl.float32)
    v0 = tl.load(PROJ_ptr + v_off + 2 * i)
    v1 = tl.load(PROJ_ptr + v_off + 2 * i + 1)

    inv_d = 1.0 / D
    inv_q = tl.rsqrt((tl.sum(q0 * q0, axis=0) + tl.sum(q1 * q1, axis=0)) * inv_d + eps)
    inv_k = tl.rsqrt((tl.sum(k0 * k0, axis=0) + tl.sum(k1 * k1, axis=0)) * inv_d + eps)

    qw0 = tl.load(QNW_ptr + h * D + 2 * i).to(tl.float32)
    qw1 = tl.load(QNW_ptr + h * D + 2 * i + 1).to(tl.float32)
    kw0 = tl.load(KNW_ptr + h * D + 2 * i).to(tl.float32)
    kw1 = tl.load(KNW_ptr + h * D + 2 * i + 1).to(tl.float32)

    dt = QROT_ptr.dtype.element_ty
    qn0 = (q0 * inv_q * qw0).to(dt).to(tl.float32)
    qn1 = (q1 * inv_q * qw1).to(dt).to(tl.float32)
    kn0 = (k0 * inv_k * kw0).to(dt).to(tl.float32)
    kn1 = (k1 * inv_k * kw1).to(dt).to(tl.float32)

    phi = tl.load(PROJ_ptr + base_p + 3 * W + h).to(tl.float32)
    tau_r = tl.load(PROJ_ptr + base_p + 3 * W + H + h).to(tl.float32)
    tau_b = tl.load(TAUB_ptr + h).to(tl.float32)
    pos_f = tl.load(POSE_ptr + be).to(tl.float32)
    th_phi = libdevice.tanh(phi)
    eff = pos_f + phase_scale * th_phi
    freq = tl.load(FREQ_ptr + h * D_HALF + i).to(tl.float32)
    ang = eff * freq
    c = libdevice.cos(ang).to(dt).to(tl.float32)
    s = libdevice.sin(ang).to(dt).to(tl.float32)

    qr0 = (qn0 * c - qn1 * s).to(dt)
    qr1 = (qn0 * s + qn1 * c).to(dt)
    kr0 = (kn0 * c - kn1 * s).to(dt)
    kr1 = (kn0 * s + kn1 * c).to(dt)

    out_off = ((b * H + h) * E_LEN + e) * D
    tl.store(QROT_ptr + out_off + 2 * i, qr0)
    tl.store(QROT_ptr + out_off + 2 * i + 1, qr1)
    tl.store(KROT_ptr + out_off + 2 * i, kr0)
    tl.store(KROT_ptr + out_off + 2 * i + 1, kr1)
    tl.store(VOUT_ptr + out_off + 2 * i, v0)
    tl.store(VOUT_ptr + out_off + 2 * i + 1, v1)
    tl.store(TAU_ptr + (b * H + h) * E_LEN + e, (tau_r + tau_b).to(TAU_ptr.dtype.element_ty))

    mv = tl.load(MVALID_ptr + b)
    if e < mv:
        slot = tl.load(SLOTS_ptr + b)
        dst_pos = tl.load(POSCL_ptr + be)
        cache_off = ((slot * H + h) * T_CACHE + dst_pos) * D
        tl.store(PREFK_ptr + cache_off + 2 * i, kr0)
        tl.store(PREFK_ptr + cache_off + 2 * i + 1, kr1)
        tl.store(PREFV_ptr + cache_off + 2 * i, v0)
        tl.store(PREFV_ptr + cache_off + 2 * i + 1, v1)


@triton.jit
def _spancast_solver_qkv_prep_batched_kernel(
    INP_ptr, QNW_ptr, FREQ_ptr, TAUB_ptr, PT_ptr,
    QROT_ptr, TAU_ptr,
    K_LEN, phase_scale, eps,
    H: tl.constexpr, D: tl.constexpr, D_HALF: tl.constexpr,
):
    bk = tl.program_id(0)
    h = tl.program_id(1)
    b = bk // K_LEN
    k = bk % K_LEN
    i = tl.arange(0, D_HALF)
    W = H * D
    inp_stride = W + 2 * H
    base_in = bk * inp_stride
    inv_d = 1.0 / D
    dt = QROT_ptr.dtype.element_ty

    q0 = tl.load(INP_ptr + base_in + h * D + 2 * i).to(tl.float32)
    q1 = tl.load(INP_ptr + base_in + h * D + 2 * i + 1).to(tl.float32)
    inv_q = tl.rsqrt((tl.sum(q0 * q0, axis=0) + tl.sum(q1 * q1, axis=0)) * inv_d + eps)
    qw0 = tl.load(QNW_ptr + h * D + 2 * i).to(tl.float32)
    qw1 = tl.load(QNW_ptr + h * D + 2 * i + 1).to(tl.float32)
    qn0 = (q0 * inv_q * qw0).to(dt).to(tl.float32)
    qn1 = (q1 * inv_q * qw1).to(dt).to(tl.float32)

    phi_q = tl.load(INP_ptr + base_in + W + h).to(tl.float32)
    tau_r = tl.load(INP_ptr + base_in + W + H + h).to(tl.float32)
    tau_b = tl.load(TAUB_ptr + h).to(tl.float32)
    pos_f = tl.load(PT_ptr + b).to(tl.float32) + 1.0 + k.to(tl.float32)
    freq = tl.load(FREQ_ptr + h * D_HALF + i).to(tl.float32)

    eff_q = pos_f + phase_scale * libdevice.tanh(phi_q)
    ang_q = eff_q * freq
    cq = libdevice.cos(ang_q).to(dt).to(tl.float32)
    sq = libdevice.sin(ang_q).to(dt).to(tl.float32)

    out_off = ((b * H + h) * K_LEN + k) * D
    tl.store(QROT_ptr + out_off + 2 * i, (qn0 * cq - qn1 * sq).to(dt))
    tl.store(QROT_ptr + out_off + 2 * i + 1, (qn0 * sq + qn1 * cq).to(dt))
    tl.store(TAU_ptr + (b * H + h) * K_LEN + k, (tau_r + tau_b).to(TAU_ptr.dtype.element_ty))


@torch.library.custom_op("spancast_serving::prefix_prep_write_batched", mutates_args=("pref_k", "pref_v"))
def spancast_prefix_prep_write_batched(
    proj: torch.Tensor, q_norm_w: torch.Tensor, k_norm_w: torch.Tensor,
    freq: torch.Tensor, tau_b: torch.Tensor,
    pos_e: torch.Tensor, pos_cl: torch.Tensor, m_valid: torch.Tensor, slot_ids: torch.Tensor,
    pref_k: torch.Tensor, pref_v: torch.Tensor,
    phase_scale: float, eps: float, h: int, d: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pc = proj.contiguous()
    B, E = pc.shape[0], pc.shape[1]
    T_cache = pref_k.shape[2]
    q_rot = torch.empty((B, 1, h, E, d), device=pc.device, dtype=pc.dtype)
    k_rot = torch.empty((B, 1, h, E, d), device=pc.device, dtype=pc.dtype)
    v_out = torch.empty((B, 1, h, E, d), device=pc.device, dtype=pc.dtype)
    tau = torch.empty((B, 1, h, E), device=pc.device, dtype=pc.dtype)
    nw = 1 if d <= 64 else 2
    _spancast_prefix_prep_write_batched_kernel[(B * E, h)](
        pc, q_norm_w.contiguous(), k_norm_w.contiguous(), freq.contiguous(), tau_b.contiguous(),
        pos_e.contiguous(), pos_cl.contiguous(), m_valid.contiguous(), slot_ids.contiguous(),
        q_rot, k_rot, v_out, tau, pref_k, pref_v,
        B, E, T_cache, float(phase_scale), float(eps),
        H=int(h), D=int(d), D_HALF=int(d // 2), num_warps=nw,
    )
    return q_rot, k_rot, v_out, tau


@spancast_prefix_prep_write_batched.register_fake
def _(proj, q_norm_w, k_norm_w, freq, tau_b, pos_e, pos_cl, m_valid, slot_ids, pref_k, pref_v, phase_scale, eps, h, d):
    B, E = proj.shape[0], proj.shape[1]
    return (
        proj.new_empty((B, 1, h, E, d)),
        proj.new_empty((B, 1, h, E, d)),
        proj.new_empty((B, 1, h, E, d)),
        proj.new_empty((B, 1, h, E)),
    )


@torch.library.custom_op("spancast_serving::solver_qkv_prep_batched", mutates_args=())
def spancast_solver_qkv_prep_batched(
    inp: torch.Tensor, q_norm_w: torch.Tensor,
    freq: torch.Tensor, tau_b: torch.Tensor, pt: torch.Tensor,
    phase_scale: float, eps: float, h: int, d: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    ic = inp.contiguous()
    B, K_len, _ = ic.shape
    q_rot = torch.empty((B, 1, h, K_len, d), device=ic.device, dtype=ic.dtype)
    tau = torch.empty((B, 1, h, K_len), device=ic.device, dtype=ic.dtype)
    nw = 1 if d <= 64 else 2
    _spancast_solver_qkv_prep_batched_kernel[(B * K_len, h)](
        ic, q_norm_w.contiguous(), freq.contiguous(), tau_b.contiguous(), pt.contiguous(),
        q_rot, tau,
        K_len, float(phase_scale), float(eps),
        H=int(h), D=int(d), D_HALF=int(d // 2), num_warps=nw,
    )
    return q_rot, tau


@spancast_solver_qkv_prep_batched.register_fake
def _(inp, q_norm_w, freq, tau_b, pt, phase_scale, eps, h, d):
    B, K_len, _ = inp.shape
    return inp.new_empty((B, 1, h, K_len, d)), inp.new_empty((B, 1, h, K_len))


@spancast_solver_qkv_prep.register_fake
def _(inp, q_norm_w, k_norm_w, freq, tau_b, pt, phase_scale, eps, h, d, has_obs):
    _, P, K_len, _ = inp.shape
    q = inp.new_empty((1, P, h, K_len, d))
    t = inp.new_empty((1, P, h, K_len))
    if has_obs:
        return q, inp.new_empty((1, P, h, K_len, d)), inp.new_empty((1, P, h, K_len, d)), t
    return q, inp.new_empty((1, 1, 1, 1, 1)), inp.new_empty((1, 1, 1, 1, 1)), t
