"""Exact numerical primitives for Spancast (GSC, continuous-phase RoPE, Null-Key Attention).

Provides exact PyTorch reference operators (CPU/CUDA/BF16/FP32/FP64) and automatically
dispatches to Triton kernels on CUDA BF16 when available without requiring any nvcc build.
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

try:
    from spancast_serving.kernels.triton_gsc import (
        fused_cross_mix_infer as _triton_cross_mix,
        gsc_draft_fused_infer as _triton_gsc_draft,
        gsc_vec1d_batched_infer as _triton_gsc_vec1d_batched,
        gsc_vec1d_infer as _triton_gsc_vec1d,
    )
    from spancast_serving.kernels.triton_null_key_draft import (
        null_key_draft_with_obs as _triton_null_key_draft_obs,
    )

    _HAS_SPANCAST_TRITON = True
except Exception:
    _HAS_SPANCAST_TRITON = False


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    if x.dtype != torch.float64 and hasattr(F, "rms_norm"):
        w = None if weight is None else weight.to(x.dtype)
        return F.rms_norm(x, (x.shape[-1],), w, eps)
    dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    inv = torch.rsqrt(x.to(dt).pow(2).mean(dim=-1, keepdim=True) + eps).to(x.dtype)
    out = x * inv
    return out if weight is None else out * weight.to(x.dtype)


def head_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    inv = torch.rsqrt(x.to(dt).pow(2).mean(dim=-1, keepdim=True) + eps).to(x.dtype)
    return x * inv * weight.to(x.dtype).unsqueeze(-2)


def apply_rotary_phase(
    x: torch.Tensor,
    pos: torch.Tensor,
    phi_off: torch.Tensor,
    freq: torch.Tensor,
    phase_scale: float,
) -> torch.Tensor:
    """Apply continuous-phase interleaved rotary embedding to (..., H, T, D)."""
    dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    eff_pos = pos.to(dt) + phase_scale * torch.tanh(phi_off.to(dt))
    ang = eff_pos.unsqueeze(-1) * freq.to(dt)
    c = torch.cos(ang).to(x.dtype)
    s = torch.sin(ang).to(x.dtype)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1).flatten(-2).contiguous()


def gsc_recurrence(
    e_s: torch.Tensor,      # (N, L, G, DG)
    b_g: torch.Tensor,      # (N, L, G)
    m1: torch.Tensor,       # (G, DG, DG)
    m2: torch.Tensor,       # (G, DG, DG)
    ma: torch.Tensor,       # (G, DG, DG)
    ms: torch.Tensor,       # (G, DG, DG)
    beta: torch.Tensor,     # (G, DG)
    s_init: torch.Tensor,   # (N, G, DG)
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Grouped State Channel recurrence: unit-RMS spherical carry + unconstrained gated readout."""
    N, L, G, DG = e_s.shape
    if (
        _HAS_SPANCAST_TRITON
        and e_s.is_cuda
        and e_s.dtype == torch.bfloat16
        and not torch.is_grad_enabled()
        and DG == 32
        and N == 1
    ):
        eb = torch.cat([e_s.reshape(L, G * DG), b_g.reshape(L, G)], dim=-1).contiguous()
        z_out, s_out = _triton_gsc_vec1d(
            eb,
            s_init.reshape(1, G * DG).contiguous(),
            m1.transpose(-1, -2).to(e_s.dtype).contiguous(),
            m2.transpose(-1, -2).to(e_s.dtype).contiguous(),
            ma.transpose(-1, -2).to(e_s.dtype).contiguous(),
            ms.transpose(-1, -2).to(e_s.dtype).contiguous(),
            beta.to(e_s.dtype).contiguous(),
            G,
            DG,
            True,
            eps,
        )
        return z_out.view(1, L, G, DG), s_out.view(1, L, G, DG)

    dt = torch.float64 if e_s.dtype == torch.float64 else torch.float32
    ef, bgf = e_s.to(dt), b_g.to(dt)
    m1f, m2f, maf, msf = m1.to(dt), m2.to(dt), ma.to(dt), ms.to(dt)
    betaf = beta.to(dt)[:, None, :]
    s_g = s_init.to(dt).transpose(0, 1).contiguous()  # (G, N, DG)

    z_outs: list[torch.Tensor] = []
    s_outs: list[torch.Tensor] = []
    for t in range(L):
        et = ef[:, t].transpose(0, 1)
        bt = bgf[:, t].transpose(0, 1).unsqueeze(-1)
        alpha = torch.sigmoid(torch.bmm(s_g, maf) + bt + betaf)
        v_raw = alpha * s_g + (1.0 - alpha) * et
        v_g = v_raw * torch.rsqrt(v_raw.pow(2).mean(dim=-1, keepdim=True) + eps)
        u1 = torch.bmm(v_g, m1f)
        u2 = torch.bmm(v_g, m2f)
        v_rot = torch.bmm(v_g, msf)
        z_g = (u1 * torch.sigmoid(u1)) * u2
        raw = v_rot + 0.5 * torch.tanh(u1) * u2
        s_g = raw * torch.rsqrt(raw.pow(2).mean(dim=-1, keepdim=True) + eps)
        z_outs.append(z_g.transpose(0, 1))
        s_outs.append(s_g.transpose(0, 1))
    return torch.stack(z_outs, dim=1).to(e_s.dtype), torch.stack(s_outs, dim=1).to(e_s.dtype)


def cross_group_mix(
    z_flat: torch.Tensor,
    c_mix: torch.Tensor | None,
    alpha_mix: torch.Tensor | None,
    G: int,
    dg: int,
    eps: float,
) -> torch.Tensor:
    if c_mix is None or alpha_mix is None:
        return z_flat
    z = z_flat.view(*z_flat.shape[:-1], G, dg)
    zp = torch.einsum("...gd,hg->...hd", z, c_mix.to(z.dtype))
    prod = z * zp
    dt = torch.float64 if prod.dtype == torch.float64 else torch.float32
    inv = torch.rsqrt(prod.to(dt).pow(2).mean(dim=-1, keepdim=True) + eps).to(prod.dtype)
    out = z + (prod * inv) * alpha_mix.to(z.dtype).view(*([1] * (z.ndim - 2)), G, dg)
    return out.reshape(*z_flat.shape)


def null_key_causal_prefix_attn(
    q: torch.Tensor,       # (B, H, E, DK)
    k_all: torch.Tensor,   # (B, H, T_total, DK)  keys for positions 0 .. n + E - 1
    v_all: torch.Tensor,   # (B, H, T_total, DK)
    tau: torch.Tensor,     # (B, H, E)
    gamma: torch.Tensor,   # (H,)
    start_pos: int,        # starting position n of the E new query tokens
) -> torch.Tensor:
    """Exact causal Null-Key Attention for an incremental prefix chunk at positions [start_pos, start_pos + E).

    Score for query i (at pos start_pos + i) attending to key j <= start_pos + i:
        s_{ij} = (gamma_h / sqrt(DK)) * <q_i, k_j> - tau_i
    with learned zero-value null key at logit 0 (exp(0) = 1 in denominator, zero value contribution).
    """
    B, H, E, DK = q.shape
    T_total = start_pos + E
    k_view = k_all[:, :, :T_total, :]
    v_view = v_all[:, :, :T_total, :]

    dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    scale = (gamma.to(dt) * (1.0 / math.sqrt(float(DK))))[None, :, None, None]
    scores = torch.matmul(q.to(dt), k_view.to(dt).transpose(-1, -2)) * scale - tau.to(dt).unsqueeze(-1)

    q_pos = torch.arange(start_pos, start_pos + E, device=q.device)[:, None]
    k_pos = torch.arange(T_total, device=q.device)[None, :]
    valid = k_pos <= q_pos
    scores = scores.masked_fill(~valid[None, None, :, :], float("-inf"))

    # Append zero-logit null key column, compute stable softmax, drop null key column (zero value)
    null_col = torch.zeros((B, H, E, 1), device=q.device, dtype=dt)
    logits = torch.cat([scores, null_col], dim=-1)
    weights = torch.softmax(logits, dim=-1)[..., :-1]
    out = torch.matmul(weights, v_view.to(dt))
    return out.to(q.dtype)


def null_key_draft_attn(
    q_d: torch.Tensor,                  # (B, P, H, K, DK)
    k_d: torch.Tensor | None,           # (B, P, H, K, DK) or None
    v_d: torch.Tensor | None,           # (B, P, H, K, DK) or None
    k_p: torch.Tensor,                  # (B, H, T_p, DK)
    v_p: torch.Tensor,                  # (B, H, T_p, DK)
    tau: torch.Tensor,                  # (B, P, H, K)
    anchor_pos: torch.Tensor,           # (P,) int64/int32 anchor positions (keys <= anchor_pos visible)
    gamma: torch.Tensor,                # (H,)
    obs_mask: torch.Tensor | None = None,  # (B, P, K) bool/uint8
) -> torch.Tensor:
    """Exact Null-Key Draft Attention over shared prefix memory + optional causal observed draft slots."""
    B, P, H, K, DK = q_d.shape
    if (
        _HAS_SPANCAST_TRITON
        and q_d.is_cuda
        and q_d.dtype == torch.bfloat16
        and not torch.is_grad_enabled()
        and k_p.shape[2] > 0
    ):
        kd_arg = q_d if k_d is None else k_d
        vd_arg = q_d if v_d is None else v_d
        om_arg = None if obs_mask is None else obs_mask.to(torch.bool).contiguous()
        return _triton_null_key_draft_obs(
            q_d.contiguous(),
            kd_arg.contiguous(),
            vd_arg.contiguous(),
            k_p.contiguous(),
            v_p.contiguous(),
            tau.contiguous(),
            anchor_pos.to(torch.int32).contiguous(),
            gamma.to(q_d.dtype).contiguous(),
            obs_mask=om_arg,
            out_pkhd=False,
        )

    dt = torch.float64 if q_d.dtype == torch.float64 else torch.float32
    T_p = k_p.shape[2]
    scale = (gamma.to(dt) * (1.0 / math.sqrt(float(DK))))[None, None, :, None, None]

    # Prefix scores: (B, P, H, K, T_p)
    kp_exp = k_p.to(dt).unsqueeze(1)  # (B, 1, H, T_p, DK)
    vp_exp = v_p.to(dt).unsqueeze(1)
    s_pref = torch.matmul(q_d.to(dt), kp_exp.transpose(-1, -2)) * scale - tau.to(dt).unsqueeze(-1)
    k_idx = torch.arange(T_p, device=q_d.device)[None, :]
    vis_p = k_idx <= anchor_pos.to(torch.long)[:, None]  # (P, T_p)
    s_pref = s_pref.masked_fill(~vis_p[None, :, None, None, :], float("-inf"))

    null_col = torch.zeros((B, P, H, K, 1), device=q_d.device, dtype=dt)

    if obs_mask is not None and k_d is not None and v_d is not None:
        s_obs = torch.matmul(q_d.to(dt), k_d.to(dt).transpose(-1, -2)) * scale - tau.to(dt).unsqueeze(-1)
        ar = torch.arange(K, device=q_d.device)
        causal_k = ar[None, :] <= ar[:, None]  # (K, K)
        om_bool = obs_mask.to(torch.bool)  # (B, P, K)
        vis_obs = causal_k[None, None, None, :, :] & om_bool[:, :, None, None, :]
        s_obs = s_obs.masked_fill(~vis_obs, float("-inf"))
        logits = torch.cat([s_pref, s_obs, null_col], dim=-1)
        probs = torch.softmax(logits, dim=-1)
        w_pref = probs[..., :T_p]
        w_obs = probs[..., T_p : T_p + K]
        out = torch.matmul(w_pref, vp_exp) + torch.matmul(w_obs, v_d.to(dt))
    else:
        logits = torch.cat([s_pref, null_col], dim=-1)
        w_pref = torch.softmax(logits, dim=-1)[..., :-1]
        out = torch.matmul(w_pref, vp_exp)

    return out.to(q_d.dtype)
