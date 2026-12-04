"""Spancast Native Non-Transformer Draft Architecture (`algo/spancast/model.py`).

Implements the three core components of Spancast:
  1. Grouped State Channel (GSC): decouples unit-RMS spherical recurrent state carry
     from unconstrained gated feature readout with orthogonal cross-group mixing.
  2. Null-Key Attention: augments prefix attention with a learned zero-value null key
     and continuous-phase rotary embeddings.
  3. Shared Prefix Memory & Looped Draft Decoder: compiles multi-layer prefix states
     into a single shared KV bank and runs constant-depth parallel tree decoding stages.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from infra import config as _infra_cfg
from algo.spancast.common import SpancastDrafterBase, apply_continuous_phase_rope, rms_norm
from algo.spancast.triton_phase_prep import fused_qkv_phase_infer
from algo.spancast.triton_null_key_attn import null_key_prefix_attn
from algo.spancast.triton_null_key_draft import null_key_draft_with_obs
from algo.spancast.triton_gsc import grouped_state_channel, gsc_prefix_overlap_infer, gsc_draft_fused_infer


class SwiGLUChannel(nn.Module):
    """Parameter-matched pointwise SwiGLU channel for controlled architecture ablations."""

    def __init__(self, W: int, D_ff: int, has_obs_in: bool, eps: float):
        super().__init__()
        self.W = W
        self.D_ff = D_ff
        self.eps = eps
        self.w_n = nn.Parameter(torch.ones(W))
        self.w_obs_in = nn.Linear(W, W, bias=False) if has_obs_in else None
        self.w_gate_up = nn.Linear(W, 2 * D_ff, bias=False)
        self.w_down = nn.Linear(D_ff, W, bias=False)

    def reset_op_init(self, n_ref: int):
        with torch.no_grad():
            self.w_n.fill_(1.0)
            nn.init.normal_(self.w_down.weight, std=1.0 / math.sqrt(float(self.D_ff * max(2, 2 * n_ref))))

    def forward_prefix(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        g, v = self.w_gate_up(rms_norm(x, self.w_n, self.eps)).chunk(2, dim=-1)
        return self.w_down(F.silu(g) * v), None

    def forward_draft(
        self, h: torch.Tensor, s0_bnd: torch.Tensor | None, e_obs: torch.Tensor | None = None,
        obs_proj: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h_n = rms_norm(h, self.w_n, self.eps)
        if obs_proj is not None:
            h_n = h_n + obs_proj
        elif e_obs is not None and self.w_obs_in is not None:
            h_n = h_n + self.w_obs_in(e_obs)
        g, v = self.w_gate_up(h_n).chunk(2, dim=-1)
        return self.w_down(F.silu(g) * v), s0_bnd


class GroupedStateChannel(nn.Module):
    """Grouped State Channel (GSC) with orthogonal cross-group mixing."""

    def __init__(self, W: int, G: int, dg: int, has_obs_in: bool, eps: float, cfg: dict):
        super().__init__()
        self.W = W
        self.G = G
        self.dg = dg
        self.S = G * dg
        self.chunk = int(cfg["chunk_size"])
        self.overlap = int(cfg["chunk_overlap"])
        self.eps = eps
        self.alpha_zero = bool(cfg.get("alpha_zero", False))
        self.m1_init_scale = float(cfg["m1_init_scale"])
        self.m2_init_scale = float(cfg["m2_init_scale"])
        self.ma_init_scale = float(cfg["ma_init_scale"])
        self.beta_init_min = float(cfg["beta_init_min"])
        self.beta_init_max = float(cfg["beta_init_max"])

        self.w_n = nn.Parameter(torch.ones(W))
        self.w_eb = nn.Linear(W, self.S + G, bias=False)
        self.w_obs_in = nn.Linear(W, self.S, bias=False) if has_obs_in else None

        self.m1 = nn.Parameter(torch.empty(G, dg, dg))
        self.m2 = nn.Parameter(torch.empty(G, dg, dg))
        self.ma = nn.Parameter(torch.empty(G, dg, dg))
        self.ms = nn.Parameter(torch.empty(G, dg, dg))
        self.ms._no_weight_decay = True
        self.beta = nn.Parameter(torch.empty(G, dg))
        self.beta._no_weight_decay = True

        self.use_cross_mix = bool(cfg.get("use_cross_mix", True))
        self.c_mix = nn.Parameter(torch.empty(G, G)) if self.use_cross_mix else None
        if self.c_mix is not None:
            self.c_mix._no_weight_decay = True
        self.alpha_mix = nn.Parameter(torch.zeros(G, dg)) if self.use_cross_mix else None
        if self.alpha_mix is not None:
            self.alpha_mix._no_weight_decay = True
        self.w_out = nn.Linear(self.S, W, bias=False)
        self._infer_cache = None

    def _forward_alpha_zero(self, e_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Stateless ablation (alpha = 0): identical parameters with zero temporal recurrence."""
        e_g = e_s.view(*e_s.shape[:-1], self.G, self.dg)
        dt = torch.float64 if e_g.dtype == torch.float64 else torch.float32
        inv = torch.rsqrt(e_g.to(dt).pow(2).mean(dim=-1, keepdim=True) + self.eps).to(e_g.dtype)
        v = e_g * inv
        u1 = torch.einsum("...gd,gde->...ge", v, self.m1.to(v.dtype))
        u2 = torch.einsum("...gd,gde->...ge", v, self.m2.to(v.dtype))
        z = (F.silu(u1) * u2).reshape(*e_s.shape)
        return self.w_out(self._apply_cross_mix(z)), torch.zeros_like(e_s)

    def reset_op_init(self, n_ref: int):
        with torch.no_grad():
            self.w_n.fill_(1.0)
            for g in range(self.G):
                q, _ = torch.linalg.qr(torch.randn(self.dg, self.dg))
                self.ms[g].copy_(q)
            inv_sd = 1.0 / math.sqrt(float(self.dg))
            nn.init.normal_(self.m1, std=self.m1_init_scale * inv_sd)
            nn.init.normal_(self.m2, std=self.m2_init_scale * inv_sd)
            nn.init.normal_(self.ma, std=self.ma_init_scale * inv_sd)
            self.beta.copy_(torch.linspace(self.beta_init_min, self.beta_init_max, self.dg).unsqueeze(0).expand(self.G, -1))
            if self.use_cross_mix:
                qm, _ = torch.linalg.qr(torch.randn(self.G, self.G))
                self.c_mix.copy_(qm)
                self.alpha_mix.zero_()
            nn.init.normal_(self.w_out.weight, std=1.0 / math.sqrt(float(self.S * max(2, 2 * n_ref))))

    def _apply_cross_mix(self, z_flat: torch.Tensor) -> torch.Tensor:
        if not self.use_cross_mix:
            return z_flat
        z = z_flat.view(*z_flat.shape[:-1], self.G, self.dg)
        zp = torch.einsum("...gd,hg->...hd", z, self.c_mix.to(z.dtype))
        prod = z * zp
        dt = torch.float64 if prod.dtype == torch.float64 else torch.float32
        inv = torch.rsqrt(prod.to(dt).pow(2).mean(dim=-1, keepdim=True) + self.eps).to(prod.dtype)
        out = z + (prod * inv) * self.alpha_mix.to(z.dtype).view(*([1] * (z.ndim - 2)), self.G, self.dg)
        return out.reshape(*z_flat.shape)

    def _get_fused_mats_infer(self):
        if self._infer_cache is None or self._infer_cache[0].device != self.m1.device:
            with torch.no_grad():
                m12 = torch.stack([self.m1, self.m2], dim=-1).reshape(self.G, self.dg, 2 * self.dg).to(torch.bfloat16).contiguous()
                self._infer_cache = (m12, self.ma.to(torch.bfloat16).contiguous(), self.ms.to(torch.bfloat16).contiguous())
        return self._infer_cache

    def forward_prefix(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        x_n = rms_norm(x, self.w_n, self.eps)
        eb = self.w_eb(x_n)
        if self.alpha_zero:
            return self._forward_alpha_zero(eb[..., : self.S])

        if (not torch.is_grad_enabled()) and (not self.training) and x.is_cuda and x.dtype == torch.bfloat16 and self.dg in (32, 64):
            m12, ma, ms = self._get_fused_mats_infer()
            z_pref, s_pref = gsc_prefix_overlap_infer(
                eb, m12, ma, ms, self.beta.to(x.dtype),
                self.G, self.dg, chunk=self.chunk, overlap=self.overlap, eps=self.eps, dual_readout=False,
            )
            return self.w_out(self._apply_cross_mix(z_pref)), s_pref

        self._infer_cache = None
        ch, ov = self.chunk, self.overlap
        n_ch = (T + ch - 1) // ch
        pad_r = n_ch * ch - T
        eb_r = torch.cat([eb, eb[:, -1:].expand(-1, pad_r, -1)], dim=1) if pad_r > 0 else eb

        e0 = eb_r[:, :ch, : self.S].contiguous().view(B, ch, self.G, self.dg)
        bg0 = eb_r[:, :ch, self.S :].contiguous()
        s0_0 = torch.zeros((B, self.G, self.dg), device=x.device, dtype=x.dtype)
        z_first, s_first = grouped_state_channel(
            e0, bg0, self.m1.to(x.dtype), self.m2.to(x.dtype), self.ma.to(x.dtype), self.ms.to(x.dtype),
            self.beta.to(x.dtype), s0_0, eps=self.eps,
        )
        z_first = z_first.view(B, ch, self.S)
        s_first = s_first.view(B, ch, self.S)
        if n_ch == 1:
            return self.w_out(self._apply_cross_mix(z_first[:, :T].contiguous())), s_first[:, :T].contiguous()

        eb_tail = eb_r[:, ch - ov :, :]
        win = eb_tail.unfold(1, ov + ch, ch).permute(0, 1, 3, 2).contiguous().view(B * (n_ch - 1), ov + ch, self.S + self.G)
        e_g = win[..., : self.S].view(B * (n_ch - 1), ov + ch, self.G, self.dg)
        bg = win[..., self.S :]
        s0_t = torch.zeros((B * (n_ch - 1), self.G, self.dg), device=x.device, dtype=x.dtype)
        z_w, s_w = grouped_state_channel(
            e_g, bg, self.m1.to(x.dtype), self.m2.to(x.dtype), self.ma.to(x.dtype), self.ms.to(x.dtype),
            self.beta.to(x.dtype), s0_t, eps=self.eps,
        )
        z_rest = z_w[:, ov:, :, :].contiguous().view(B, (n_ch - 1) * ch, self.S)
        s_rest = s_w[:, ov:, :, :].contiguous().view(B, (n_ch - 1) * ch, self.S)
        z_pref = torch.cat([z_first, z_rest], dim=1)[:, :T].contiguous()
        s_pref = torch.cat([s_first, s_rest], dim=1)[:, :T].contiguous()
        return self.w_out(self._apply_cross_mix(z_pref)), s_pref

    def forward_draft(
        self, h: torch.Tensor, s0_bnd: torch.Tensor, e_obs: torch.Tensor | None = None,
        obs_proj: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, P, K_len, W = h.shape
        h_n = rms_norm(h, self.w_n, self.eps)
        eb = self.w_eb(h_n)
        e_s = eb[..., : self.S]
        bg = eb[..., self.S :]
        if obs_proj is not None:
            e_s = e_s + obs_proj
        elif e_obs is not None and self.w_obs_in is not None:
            e_s = e_s + self.w_obs_in(e_obs)
        if self.alpha_zero:
            return self._forward_alpha_zero(e_s)

        if (not torch.is_grad_enabled()) and (not self.training) and h.is_cuda and h.dtype == torch.bfloat16 and self.dg in (32, 64):
            m12, ma, ms = self._get_fused_mats_infer()
            eb_full = torch.cat([e_s, bg], dim=-1).contiguous()
            s_fake = s0_bnd.view(B, P, self.S)
            pts_fake = torch.arange(P, device=h.device, dtype=torch.long)
            z_out = gsc_draft_fused_infer(
                eb_full, s_fake, pts_fake, m12, ma, ms, self.beta.to(h.dtype),
                self.G, self.dg, eps=self.eps, dual_readout=False,
            )
            return self.w_out(self._apply_cross_mix(z_out)), s_fake

        self._infer_cache = None
        z_out, s_out = grouped_state_channel(
            e_s.contiguous().view(B * P, K_len, self.G, self.dg),
            bg.contiguous().view(B * P, K_len, self.G),
            self.m1.to(h.dtype), self.m2.to(h.dtype), self.ma.to(h.dtype), self.ms.to(h.dtype),
            self.beta.to(h.dtype), s0_bnd, eps=self.eps,
        )
        return self.w_out(self._apply_cross_mix(z_out.view(B, P, K_len, self.S))), s_out.view(B, P, K_len, self.S)


class SpancastPrefixBlock(nn.Module):
    """Spancast Prefix Encoder Block: Grouped State Channel + Null-Key Attention."""

    def __init__(
        self, W: int, H: int, dk: int, G_p: int, dg: int,
        eps: float, freq_base: float, cfg: dict,
    ):
        super().__init__()
        assert H * dk == W
        self.W = W
        self.H = H
        self.dk = dk
        self.eps = eps
        self.freq_base = float(freq_base)
        self.std_attn = bool(cfg.get("std_attn", False))
        self.phase_scale = float(cfg["phase_scale"])
        self.log_freq_min = float(cfg["log_freq_min"])
        self.log_freq_max = float(cfg["log_freq_max"])
        self.log_gamma_min = float(cfg["log_gamma_min"])
        self.log_gamma_max = float(cfg["log_gamma_max"])
        self.gamma_init = float(cfg["gamma_init"])
        self.tau_bias_init = float(cfg["null_bias_init"])

        if str(cfg.get("channel_op", "grouped_state_channel")) == "swiglu":
            self.chan = SwiGLUChannel(W, int(cfg["swiglu_prefix_dim"]), has_obs_in=False, eps=eps)
        else:
            self.chan = GroupedStateChannel(W, G_p, dg, has_obs_in=False, eps=eps, cfg=cfg)

        self.w_n2 = nn.Parameter(torch.ones(W))
        self.w_o = nn.Linear(W, W, bias=False)
        inv_freq = 1.0 / (self.freq_base ** (torch.arange(0, dk, 2, dtype=torch.float32) / float(dk)))
        if self.std_attn:
            self.w_qkv_pt = nn.Linear(W, 3 * W, bias=False)
            self.register_buffer("fixed_inv_freq", inv_freq, persistent=False)
        else:
            self.w_qkv_pt = nn.Linear(W, 3 * W + 2 * H, bias=False)
            self.q_norm_w = nn.Parameter(torch.ones(H, dk))
            self.q_norm_w._no_weight_decay = True
            self.k_norm_w = nn.Parameter(torch.ones(H, dk))
            self.k_norm_w._no_weight_decay = True
            self.log_gamma = nn.Parameter(torch.full((H,), math.log(self.gamma_init)))
            self.tau_bias = nn.Parameter(torch.full((H,), self.tau_bias_init))
            self.log_freq = nn.Parameter(inv_freq.log().unsqueeze(0).repeat(H, 1))
            self.log_freq._no_weight_decay = True

    def reset_stage_init(self, n_layers: int):
        inv_freq = 1.0 / (self.freq_base ** (torch.arange(0, self.dk, 2, dtype=torch.float32) / float(self.dk)))
        self.chan.reset_op_init(n_layers)
        with torch.no_grad():
            self.w_n2.fill_(1.0)
            if not self.std_attn:
                self.q_norm_w.fill_(1.0)
                self.k_norm_w.fill_(1.0)
                self.log_gamma.fill_(math.log(self.gamma_init))
                self.tau_bias.fill_(self.tau_bias_init)
                self.log_freq.copy_(inv_freq.log().unsqueeze(0).repeat(self.H, 1))
            nn.init.normal_(self.w_o.weight, std=1.0 / math.sqrt(float(self.W * max(2, 2 * n_layers))))

    def _head_rms(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        inv = torch.rsqrt(x.to(dt).pow(2).mean(dim=-1, keepdim=True) + self.eps).to(x.dtype)
        return x * inv * w.to(x.dtype).unsqueeze(-2)

    def forward_prefix(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, W = x.shape
        H, dk = self.H, self.dk
        dt = torch.float64 if x.dtype == torch.float64 else torch.float32

        dh, s_pref = self.chan.forward_prefix(x)
        u = x + dh
        u_n = rms_norm(u, self.w_n2, self.eps)
        proj = self.w_qkv_pt(u_n)
        if self.std_attn:
            q, k, v = proj.view(B, T, 3, H, dk).unbind(dim=2)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2).contiguous()
            pos = torch.arange(T, device=u.device, dtype=dt)
            ang = pos[:, None] * self.fixed_inv_freq.to(dt)[None, :]
            c, s = torch.cos(ang).to(u.dtype)[None, None], torch.sin(ang).to(u.dtype)[None, None]
            q_rot = torch.stack([q[..., 0::2] * c - q[..., 1::2] * s, q[..., 0::2] * s + q[..., 1::2] * c], dim=-1).flatten(-2)
            k_rot = torch.stack([k[..., 0::2] * c - k[..., 1::2] * s, k[..., 0::2] * s + k[..., 1::2] * c], dim=-1).flatten(-2)
            o_att = F.scaled_dot_product_attention(q_rot, k_rot, v, is_causal=True)
            o_att = o_att.transpose(1, 2).contiguous().view(B, T, W)
            return u + self.w_o(o_att), s_pref

        if (not torch.is_grad_enabled()) and u.is_cuda and u.dtype != torch.float64 and self.phase_scale == 0.5 and self.log_freq_min == -12.0 and self.log_freq_max == 2.0:
            q_rot, k_rot, v, tau = fused_qkv_phase_infer(
                proj, self.q_norm_w, self.k_norm_w, self.log_freq, self.tau_bias, None, H, dk, self.eps
            )
        else:
            qkv, pt_raw = proj[..., : 3 * W], proj[..., 3 * W :]
            q, k, v = qkv.view(B, T, 3, H, dk).unbind(dim=2)
            q = self._head_rms(q.transpose(1, 2), self.q_norm_w)
            k = self._head_rms(k.transpose(1, 2), self.k_norm_w)
            v = v.transpose(1, 2).contiguous()
            phi_off = pt_raw[..., :H].transpose(1, 2)
            tau = pt_raw[..., H:].transpose(1, 2) + self.tau_bias.to(u.dtype)[None, :, None]
            pos = torch.arange(T, device=u.device, dtype=dt)[None, None, :]
            freq = self.log_freq.to(dt).clamp(self.log_freq_min, self.log_freq_max).exp()[None, :, None, :]
            q_rot, k_rot = apply_continuous_phase_rope(q, k, pos, phi_off, freq, self.phase_scale)

        gamma = self.log_gamma.to(dt).clamp(self.log_gamma_min, self.log_gamma_max).exp().to(u.dtype)
        o_att = null_key_prefix_attn(q_rot, k_rot, v, tau, gamma)
        if isinstance(o_att, tuple):
            o_att = o_att[0]
        o_att = o_att.transpose(1, 2).contiguous().view(B, T, W)
        return u + self.w_o(o_att), s_pref


class SharedPrefixMemory(nn.Module):
    """Multi-layer Shared Prefix KV Memory Compiler and Observed Draft-State Projector."""

    def __init__(self, W: int, H_m: int, d_m: int, S_pref: int, S_solv: int, n_layers: int, eps: float, freq_base: float, cfg: dict):
        super().__init__()
        self.W = W
        self.H_m = H_m
        self.d_m = d_m
        self.D_m = H_m * d_m
        self.S_pref = S_pref
        self.S_solv = S_solv
        self.n_layers = n_layers
        self.eps = eps
        self.freq_base = float(freq_base)
        self.std_attn = bool(cfg.get("std_attn", False))
        self.use_all_layers = bool(cfg.get("use_all_layers", True))
        self.has_bnd = (S_pref > 0 and S_solv > 0)
        self.phase_scale = float(cfg["phase_scale"])
        self.log_freq_min = float(cfg["log_freq_min"])
        self.log_freq_max = float(cfg["log_freq_max"])
        self.all_layers_init_logit = float(cfg["all_layers_init_logit"])

        self.mix_lex = nn.Parameter(torch.zeros(n_layers), requires_grad=self.use_all_layers)
        self.mix_ctx = nn.Parameter(torch.zeros(n_layers), requires_grad=self.use_all_layers)
        self.mix_lex._no_weight_decay = True
        self.mix_ctx._no_weight_decay = True

        kv_out = 2 * self.D_m if self.std_attn else (2 * self.D_m + H_m)
        self.w_nlex = nn.Parameter(torch.ones(W))
        self.w_nctx = nn.Parameter(torch.ones(W))
        self.lex_to_kvp = nn.Linear(W, kv_out, bias=False)
        self.ctx_to_kvp = nn.Linear(W, kv_out, bias=False)
        inv_freq = 1.0 / (self.freq_base ** (torch.arange(0, d_m, 2, dtype=torch.float32) / float(d_m)))
        if self.std_attn:
            self.register_buffer("fixed_inv_freq", inv_freq, persistent=False)
        else:
            self.k_norm_w = nn.Parameter(torch.ones(H_m, d_m))
            self.k_norm_w._no_weight_decay = True
            self.log_freq = nn.Parameter(inv_freq.log().unsqueeze(0).repeat(H_m, 1))
            self.log_freq._no_weight_decay = True

        self.w_nobs = nn.Parameter(torch.ones(W))
        self.obs_to_kvp = nn.Linear(W, kv_out, bias=False)

        if self.has_bnd:
            self.w_nbnd = nn.Parameter(torch.ones(S_pref))
            self.bnd_to_solv = nn.Linear(S_pref, S_solv, bias=False)
        else:
            self.w_nbnd = None
            self.bnd_to_solv = None

    def reset_mem_init(self):
        inv_freq = 1.0 / (self.freq_base ** (torch.arange(0, self.d_m, 2, dtype=torch.float32) / float(self.d_m)))
        with torch.no_grad():
            self.w_nlex.fill_(1.0)
            self.w_nctx.fill_(1.0)
            self.w_nobs.fill_(1.0)
            if self.has_bnd:
                self.w_nbnd.fill_(1.0)
            if not self.std_attn:
                self.k_norm_w.fill_(1.0)
                self.log_freq.copy_(inv_freq.log().unsqueeze(0).repeat(self.H_m, 1))
            self.mix_lex.zero_()
            self.mix_lex[0] = self.all_layers_init_logit
            self.mix_ctx.zero_()
            self.mix_ctx[-1] = self.all_layers_init_logit

    def _rot_k(self, k: torch.Tensor, pos: torch.Tensor, phi_off: torch.Tensor | None) -> torch.Tensor:
        dt = torch.float64 if k.dtype == torch.float64 else torch.float32
        if self.std_attn:
            freq = self.fixed_inv_freq.to(dt)
            ang = pos.to(dt).unsqueeze(-1) * (freq[None, None, None, :] if k.ndim == 4 else freq[None, None, None, None, :])
            c, s = torch.cos(ang).to(k.dtype), torch.sin(ang).to(k.dtype)
            k0, k1 = k[..., 0::2], k[..., 1::2]
            return torch.stack([k0 * c - k1 * s, k0 * s + k1 * c], dim=-1).flatten(-2).contiguous()
        inv = torch.rsqrt(k.to(dt).pow(2).mean(dim=-1, keepdim=True) + self.eps).to(k.dtype)
        kn = k * inv * self.k_norm_w.to(k.dtype).unsqueeze(-2)
        eff_pos = pos.to(dt) + self.phase_scale * torch.tanh(phi_off.to(dt))
        freq = self.log_freq.to(dt).clamp(self.log_freq_min, self.log_freq_max).exp()
        ang = eff_pos.unsqueeze(-1) * (freq[None, :, None, :] if k.ndim == 4 else freq[None, None, :, None, :])
        c, s = torch.cos(ang).to(k.dtype), torch.sin(ang).to(k.dtype)
        k0, k1 = kn[..., 0::2], kn[..., 1::2]
        return torch.stack([k0 * c - k1 * s, k0 * s + k1 * c], dim=-1).flatten(-2).contiguous()

    def compile_prefix(self, all_hs: list[torch.Tensor], s_last: torch.Tensor | None):
        B, T, _ = all_hs[-1].shape
        dt = torch.float64 if all_hs[-1].dtype == torch.float64 else torch.float32
        if self.use_all_layers:
            w_l = F.softmax(self.mix_lex.to(dt), dim=0).to(all_hs[-1].dtype)
            w_c = F.softmax(self.mix_ctx.to(dt), dim=0).to(all_hs[-1].dtype)
            h_lex = sum(w_l[i] * all_hs[i] for i in range(len(all_hs)))
            h_ctx = sum(w_c[i] * all_hs[i] for i in range(len(all_hs)))
        else:
            h_lex = all_hs[-1]
            h_ctx = all_hs[-1]
        raw = self.lex_to_kvp(rms_norm(h_lex, self.w_nlex, self.eps)) + self.ctx_to_kvp(rms_norm(h_ctx, self.w_nctx, self.eps))
        if self.std_attn:
            k_raw, v_raw = raw.split([self.D_m, self.D_m], dim=-1)
            phi = None
        else:
            k_raw, v_raw, phi = raw.split([self.D_m, self.D_m, self.H_m], dim=-1)
            phi = phi.transpose(1, 2)
        k = k_raw.view(B, T, self.H_m, self.d_m).transpose(1, 2)
        v = v_raw.view(B, T, self.H_m, self.d_m).transpose(1, 2).contiguous()
        pos = torch.arange(T, device=h_ctx.device, dtype=dt)[None, None, :]
        k_rot = self._rot_k(k, pos, phi)
        s_bnd = self.bnd_to_solv(rms_norm(s_last, self.w_nbnd, self.eps)) if (self.has_bnd and s_last is not None) else None
        return k_rot, v, s_bnd

    def project_observed(self, u_obs: torch.Tensor, points: torch.Tensor):
        B, P, K_len, _ = u_obs.shape
        dt = torch.float64 if u_obs.dtype == torch.float64 else torch.float32
        raw = self.obs_to_kvp(rms_norm(u_obs, self.w_nobs, self.eps))
        if self.std_attn:
            k_raw, v_raw = raw.split([self.D_m, self.D_m], dim=-1)
            phi = None
        else:
            k_raw, v_raw, phi = raw.split([self.D_m, self.D_m, self.H_m], dim=-1)
            phi = phi.transpose(2, 3)
        k = k_raw.view(B, P, K_len, self.H_m, self.d_m).transpose(2, 3)
        v = v_raw.view(B, P, K_len, self.H_m, self.d_m).transpose(2, 3).contiguous()
        ar = torch.arange(K_len, device=u_obs.device, dtype=dt)
        pos = (points.to(dt)[:, None] + 1.0 + ar[None, :])[None, :, None, :]
        k_rot = self._rot_k(k, pos, phi)
        return k_rot, v


class SpancastDecoderCell(nn.Module):
    """Iterative Draft Decoder Cell: Grouped State Channel + Observed Write-Back + Null-Key Attention."""

    def __init__(
        self, W: int, H_m: int, d_m: int, G_s: int, dg: int,
        max_waves: int, eps: float, cfg: dict,
    ):
        super().__init__()
        self.W = W
        self.H_m = H_m
        self.d_m = d_m
        self.D_m = H_m * d_m
        self.eps = eps
        self.std_attn = bool(cfg.get("std_attn", False))
        self.use_dyn_obs = bool(cfg.get("use_dyn_obs", True))
        self.phase_scale = float(cfg["phase_scale"])
        self.log_freq_min = float(cfg["log_freq_min"])
        self.log_freq_max = float(cfg["log_freq_max"])
        self.log_gamma_min = float(cfg["log_gamma_min"])
        self.log_gamma_max = float(cfg["log_gamma_max"])
        self.gamma_init = float(cfg["gamma_init"])
        self.tau_bias_init = float(cfg["null_bias_init"])

        self.wave_emb = nn.Parameter(torch.zeros(max_waves, W))
        if str(cfg.get("channel_op", "grouped_state_channel")) == "swiglu":
            self.chan = SwiGLUChannel(W, int(cfg["swiglu_decoder_dim"]), has_obs_in=True, eps=eps)
        else:
            self.chan = GroupedStateChannel(W, G_s, dg, has_obs_in=True, eps=eps, cfg=cfg)

        self.wave_scale_c = nn.Parameter(torch.ones(max_waves, W))
        self.wave_scale_c._no_weight_decay = True
        self.wave_scale_m = nn.Parameter(torch.ones(max_waves, W))
        self.wave_scale_m._no_weight_decay = True

        self.w_n2 = nn.Parameter(torch.ones(W))
        self.w_o = nn.Linear(self.D_m, W, bias=False)
        if self.std_attn:
            self.w_q_pt = nn.Linear(W, self.D_m, bias=False)
        else:
            self.w_q_pt = nn.Linear(W, self.D_m + 2 * H_m, bias=False)
            self.q_norm_w = nn.Parameter(torch.ones(H_m, d_m))
            self.q_norm_w._no_weight_decay = True
            self.log_gamma = nn.Parameter(torch.full((H_m,), math.log(self.gamma_init)))
            self.tau_bias = nn.Parameter(torch.full((H_m,), self.tau_bias_init))

    def reset_solver_init(self, std: float, n_waves_ref: int):
        self.chan.reset_op_init(n_waves_ref)
        with torch.no_grad():
            nn.init.normal_(self.wave_emb, std=std)
            self.w_n2.fill_(1.0)
            if not self.std_attn:
                self.q_norm_w.fill_(1.0)
                self.log_gamma.fill_(math.log(self.gamma_init))
                self.tau_bias.fill_(self.tau_bias_init)
            self.wave_scale_c.fill_(1.0)
            self.wave_scale_m.fill_(1.0)
            nn.init.normal_(self.w_o.weight, std=1.0 / math.sqrt(float(self.D_m * max(2, 2 * n_waves_ref))))

    def forward_wave(
        self,
        h: torch.Tensor,
        e_obs: torch.Tensor | None,
        masked: torch.Tensor | None,
        s0_bnd: torch.Tensor | None,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        mem_compiler: SharedPrefixMemory,
        obs_mask: torch.Tensor | None,
        points: torch.Tensor,
        wave_idx: int,
        is_pass0: bool,
        obs_proj: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, P, K_len, W = h.shape
        dt = torch.float64 if h.dtype == torch.float64 else torch.float32

        dh, _ = self.chan.forward_draft(h + self.wave_emb[wave_idx].to(h.dtype), s0_bnd, e_obs=e_obs, obs_proj=obs_proj)
        u_mid = h + dh * self.wave_scale_c[wave_idx].to(h.dtype)

        if (not is_pass0) and (obs_mask is not None):
            if self.use_dyn_obs:
                u_obs = torch.where(masked[..., None], torch.zeros_like(u_mid), u_mid)
            else:
                u_obs = e_obs
            k_slot, v_slot = mem_compiler.project_observed(u_obs, points)
            om = obs_mask
        else:
            k_slot = torch.empty((B, P, self.H_m, K_len, self.d_m), device=h.device, dtype=h.dtype)
            v_slot = k_slot
            om = None

        u_n2 = rms_norm(u_mid, self.w_n2, self.eps)
        qpt = self.w_q_pt(u_n2)
        ar = torch.arange(K_len, device=h.device, dtype=dt)
        pos = (points.to(dt)[:, None] + 1.0 + ar[None, :])[None, :, None, :]
        if self.std_attn:
            q = qpt.view(B, P, K_len, self.H_m, self.d_m).transpose(2, 3)
            freq = mem_compiler.fixed_inv_freq.to(dt)[None, None, None, None, :]
            ang = pos.unsqueeze(-1) * freq
            cq, sq = torch.cos(ang).to(q.dtype), torch.sin(ang).to(q.dtype)
            q_rot = torch.stack([q[..., 0::2] * cq - q[..., 1::2] * sq, q[..., 0::2] * sq + q[..., 1::2] * cq], dim=-1).flatten(-2).contiguous()
            tau = torch.full((B, P, self.H_m, K_len), -24.0, device=h.device, dtype=h.dtype)
            gamma = torch.ones((self.H_m,), device=h.device, dtype=h.dtype)
        else:
            q_raw, phi_q, tau_raw = qpt.split([self.D_m, self.H_m, self.H_m], dim=-1)
            q = q_raw.view(B, P, K_len, self.H_m, self.d_m).transpose(2, 3)
            inv_q = torch.rsqrt(q.to(dt).pow(2).mean(dim=-1, keepdim=True) + self.eps).to(q.dtype)
            q = q * inv_q * self.q_norm_w.to(q.dtype).unsqueeze(-2)
            eff_pos = pos + self.phase_scale * torch.tanh(phi_q.transpose(2, 3).to(dt))
            freq = mem_compiler.log_freq.to(dt).clamp(self.log_freq_min, self.log_freq_max).exp()[None, None, :, None, :]
            ang = eff_pos.unsqueeze(-1) * freq
            cq, sq = torch.cos(ang).to(q.dtype), torch.sin(ang).to(q.dtype)
            q0, q1 = q[..., 0::2], q[..., 1::2]
            q_rot = torch.stack([q0 * cq - q1 * sq, q0 * sq + q1 * cq], dim=-1).flatten(-2).contiguous()
            tau = tau_raw.transpose(2, 3) + self.tau_bias.to(h.dtype)[None, None, :, None]
            gamma = self.log_gamma.to(dt).clamp(self.log_gamma_min, self.log_gamma_max).exp().to(h.dtype)

        o_att = null_key_draft_with_obs(q_rot, k_slot, v_slot, k_mem, v_mem, tau, points, gamma, obs_mask=om)
        o_att = o_att.transpose(2, 3).contiguous().view(B, P, K_len, self.D_m)
        return u_mid + self.w_o(o_att) * self.wave_scale_m[wave_idx].to(h.dtype)


class SpancastDrafter(SpancastDrafterBase):
    """Spancast native non-Transformer draft model (GSC + Null-Key Attention + Shared Prefix Memory)."""

    def __init__(self, M: dict, vocab: int):
        cfg = _infra_cfg.read("config/drafter/spancast_defaults.yaml")
        cfg.update(M)
        self._init_common_interface(cfg, vocab, use_gated_fusion=True)
        W = self.W
        H_p = int(cfg["heads"])
        dk = int(cfg["head_dim"])
        L_pref = int(cfg["layers"])
        self.channel_op = str(cfg.get("channel_op", "grouped_state_channel"))
        assert self.channel_op in ("grouped_state_channel", "swiglu"), f"Unsupported channel_op={self.channel_op}"
        dg = int(cfg["gsc_group_dim"])
        G_p = int(cfg.get("gsc_prefix_groups", 0))
        G_s = int(cfg.get("gsc_decoder_groups", 0))
        S_pref = 0 if self.channel_op == "swiglu" else G_p * dg
        S_solv = 0 if self.channel_op == "swiglu" else G_s * dg
        H_m = int(cfg.get("decoder_heads", H_p))
        self.r_p0 = int(cfg.get("stage0_depth", 4))
        self.r_cal = int(cfg.get("stage1_depth", 2))
        self.r_r1 = int(cfg.get("stage2_depth", 2))
        self.n_cells = int(cfg.get("decoder_cells", 2))
        self.mid_wave = int(cfg.get("mid_wave", -1))

        eps = self.norm_eps
        std = float(cfg["init_std"])
        freq_base = float(cfg["rope_base"])

        self.H = H_p
        self.d_k = dk
        self.n_layers = L_pref
        self.layers = L_pref
        self.head_layers = self.n_cells
        self.first = 0
        self.G_p = G_p
        self.G_s = G_s
        self.dg = dg

        self.blocks = nn.ModuleList([
            SpancastPrefixBlock(W, H_p, dk, G_p, dg, eps=eps, freq_base=freq_base, cfg=cfg)
            for _ in range(L_pref)
        ])
        self.mem_compiler = SharedPrefixMemory(
            W, H_m, dk, S_pref=S_pref, S_solv=S_solv, n_layers=L_pref, eps=eps, freq_base=freq_base, cfg=cfg,
        )
        max_w = max(self.r_p0, self.r_cal, self.r_r1) + 1
        self.solver = SpancastDecoderCell(W, H_m, dk, G_s, dg, max_waves=max_w, eps=eps, cfg=cfg)
        self.extra_solvers = (
            nn.ModuleList([
                SpancastDecoderCell(W, H_m, dk, G_s, dg, max_waves=max_w, eps=eps, cfg=cfg)
                for _ in range(self.n_cells - 1)
            ])
            if self.n_cells > 1 else None
        )

        self._last_row_obs = None
        self._last_row_masked = None

        self._finalize_init(std, float(cfg["deep_skip_init"]))
        for blk in self.blocks:
            blk.reset_stage_init(L_pref)
        self.mem_compiler.reset_mem_init()
        self.solver.reset_solver_init(std, n_waves_ref=self.r_p0)
        if self.extra_solvers is not None:
            for s in self.extra_solvers:
                s.reset_solver_init(std, n_waves_ref=self.r_p0)

    def param_breakdown(self) -> dict[str, int]:
        """Compute-graph parameter breakdown across GSC, Null-Key Attention, and interface."""
        chan_p = sum(p.numel() for b in self.blocks for p in b.chan.parameters())
        solvers = [self.solver] + (list(self.extra_solvers) if self.extra_solvers is not None else [])
        chan_p += sum(p.numel() for s in solvers for p in s.chan.parameters())
        attn_p = sum(p.numel() for b in self.blocks for n, p in b.named_parameters() if not n.startswith("chan."))
        attn_p += sum(p.numel() for p in self.mem_compiler.parameters())
        attn_p += sum(p.numel() for s in solvers for n, p in s.named_parameters() if not n.startswith("chan."))
        tot_bb = sum(p.numel() for p in self.parameters()) - self.emb.weight.numel()
        iface_p = tot_bb - chan_p - attn_p
        return {
            "backbone_total": tot_bb,
            "grouped_state_channel": 0 if self.channel_op == "swiglu" else chan_p,
            "null_key_attn_and_memory": attn_p,
            "shared_drafter_interface": iface_p,
            "swiglu_params": chan_p if self.channel_op == "swiglu" else 0,
        }

    def _cell(self, r: int) -> SpancastDecoderCell:
        idx = r % self.n_cells
        return self.solver if idx == 0 else self.extra_solvers[idx - 1]

    def path_stack(self):
        return self.blocks, self.norm, 0

    def slot_stack(self):
        return self.blocks, self.head_norm, 0

    def context(self, ids: torch.Tensor):
        x = self.emb(ids)
        all_hs = []
        s_last = None
        for blk in self.blocks:
            x, s_last = blk.forward_prefix(x)
            all_hs.append(x)
        h_out = self.norm(x)
        k_mem, v_mem, s_bnd = self.mem_compiler.compile_prefix(all_hs, s_last)
        return h_out, (k_mem, v_mem, s_bnd)

    def _gather_s0(self, s_bnd: torch.Tensor | None, points: torch.Tensor, B: int, P: int) -> torch.Tensor | None:
        if s_bnd is None:
            return None
        s0 = s_bnd[:, points, :].view(B * P, self.G_s, self.dg)
        dt = torch.float64 if s0.dtype == torch.float64 else torch.float32
        inv = torch.rsqrt(s0.to(dt).pow(2).mean(dim=-1, keepdim=True) + self.norm_eps).to(s0.dtype)
        return s0 * inv

    def path_states_with_mid(self, kv, points: torch.Tensor, tokens: torch.Tensor, every: torch.Tensor, sp: torch.Tensor):
        k_mem, v_mem, s_bnd = kv
        cur = self.slot_inputs(tokens, every)
        B, P, _, _ = cur.shape
        s0 = self._gather_s0(s_bnd, points, B, P)
        h_mid = None
        for r in range(self.r_p0):
            cur = self._cell(r).forward_wave(
                cur, None, None, s0, k_mem, v_mem, self.mem_compiler, None,
                points, wave_idx=r, is_pass0=True,
            )
            if r == self.mid_wave:
                h_mid = self.norm(cur)
        return self.norm(cur), h_mid

    def path_states(self, kv, points: torch.Tensor, tokens: torch.Tensor, every: torch.Tensor, sp: torch.Tensor):
        return self.path_states_with_mid(kv, points, tokens, every, sp)[0]

    def row_inputs(self, tokens: torch.Tensor, masked: torch.Tensor, deep: torch.Tensor) -> torch.Tensor:
        e_obs = torch.where(masked[..., None], torch.zeros_like(deep), self.emb(tokens))
        self._last_row_obs = e_obs
        self._last_row_masked = masked
        return super().row_inputs(tokens, masked, deep)

    def _run_solver_cond(self, kv, points: torch.Tensor, x: torch.Tensor, e_obs: torch.Tensor, masked: torch.Tensor, n_waves: int):
        k_mem, v_mem, s_bnd = kv
        B, P, _, _ = x.shape
        s0 = self._gather_s0(s_bnd, points, B, P)
        obs_mask = ~masked
        obs_proj = self.solver.chan.w_obs_in(e_obs) if (self.n_cells == 1 and e_obs is not None) else None
        cur = x
        for r in range(n_waves):
            cur = self._cell(r).forward_wave(
                cur, e_obs, masked, s0, k_mem, v_mem, self.mem_compiler, obs_mask,
                points, wave_idx=r, is_pass0=False, obs_proj=obs_proj,
            )
        return self.head_norm(cur)

    def slot_states(self, blocks, norm, first: int, kv, points: torch.Tensor, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        assert self._last_row_obs is not None and self._last_row_masked is not None
        return self._run_solver_cond(kv, points, x, self._last_row_obs, self._last_row_masked, self.r_r1)

    def causal_states(self, kv, points: torch.Tensor, tokens: torch.Tensor, deep: torch.Tensor) -> torch.Tensor:
        masked = torch.zeros_like(tokens, dtype=torch.bool)
        x = self.row_inputs(tokens, masked, deep)
        return self._run_solver_cond(kv, points, x, self._last_row_obs, masked, self.r_cal)
