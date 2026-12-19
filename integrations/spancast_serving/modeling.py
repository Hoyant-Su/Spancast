"""Standalone Hugging Face compatible Spancast model (`SpancastModel`).

Zero dependency on `infra/config.py` or legacy trainer bases. Exact state_dict
compatibility with both released `step_72000.pt` and HF `model.safetensors`.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from spancast_serving.config import SpancastConfig
from spancast_serving.ops import (
    apply_rotary_phase,
    cross_group_mix,
    gsc_recurrence,
    head_rms_norm,
    null_key_causal_prefix_attn,
    null_key_draft_attn,
    rms_norm,
)


class GatedDeepFusion(nn.Module):
    def __init__(self, width: int, norm_eps: float):
        super().__init__()
        self.deep_proj = nn.Linear(width, width, bias=False)
        self.norm_s = nn.RMSNorm(width, eps=norm_eps)
        self.norm_d = nn.RMSNorm(width, eps=norm_eps)
        self.gate_s = nn.Linear(width, width, bias=False)
        self.gate_d = nn.Linear(width, width, bias=True)

    def forward(self, slot_in: torch.Tensor, deep: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gate_s(self.norm_s(slot_in)) + self.gate_d(self.norm_d(deep)))
        return slot_in + g * self.deep_proj(deep)


class GroupedStateChannel(nn.Module):
    def __init__(self, width: int, G: int, dg: int, has_obs_in: bool, eps: float, use_cross_mix: bool = True):
        super().__init__()
        self.W = width
        self.G = G
        self.dg = dg
        self.S = G * dg
        self.eps = eps
        self.use_cross_mix = use_cross_mix

        self.w_n = nn.Parameter(torch.ones(width))
        self.w_eb = nn.Linear(width, self.S + G, bias=False)
        self.w_obs_in = nn.Linear(width, self.S, bias=False) if has_obs_in else None

        self.m1 = nn.Parameter(torch.empty(G, dg, dg))
        self.m2 = nn.Parameter(torch.empty(G, dg, dg))
        self.ma = nn.Parameter(torch.empty(G, dg, dg))
        self.ms = nn.Parameter(torch.empty(G, dg, dg))
        self.beta = nn.Parameter(torch.empty(G, dg))

        self.c_mix = nn.Parameter(torch.empty(G, G)) if use_cross_mix else None
        self.alpha_mix = nn.Parameter(torch.zeros(G, dg)) if use_cross_mix else None
        self.w_out = nn.Linear(self.S, width, bias=False)

    def forward_step(
        self,
        x: torch.Tensor,            # (N, L, W)
        s_init: torch.Tensor,       # (N, G, dg)
        e_obs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N, L, _ = x.shape
        eb = self.w_eb(rms_norm(x, self.w_n, self.eps))
        e_s = eb[..., : self.S]
        b_g = eb[..., self.S :]
        if e_obs is not None and self.w_obs_in is not None:
            e_s = e_s + self.w_obs_in(e_obs)
        z_g, s_g = gsc_recurrence(
            e_s.view(N, L, self.G, self.dg),
            b_g.view(N, L, self.G),
            self.m1,
            self.m2,
            self.ma,
            self.ms,
            self.beta,
            s_init,
            self.eps,
        )
        z_flat = cross_group_mix(z_g.reshape(N, L, self.S), self.c_mix, self.alpha_mix, self.G, self.dg, self.eps)
        return self.w_out(z_flat), s_g.reshape(N, L, self.S)


class SpancastPrefixBlock(nn.Module):
    def __init__(self, cfg: SpancastConfig):
        super().__init__()
        W, H, dk = cfg.width, cfg.heads, cfg.head_dim
        self.W = W
        self.H = H
        self.dk = dk
        self.eps = cfg.norm_eps
        self.phase_scale = cfg.phase_scale
        self.log_freq_min = cfg.log_freq_min
        self.log_freq_max = cfg.log_freq_max
        self.log_gamma_min = cfg.log_gamma_min
        self.log_gamma_max = cfg.log_gamma_max

        self.chan = GroupedStateChannel(W, cfg.gsc_prefix_groups, cfg.gsc_group_dim, False, cfg.norm_eps, cfg.use_cross_mix)
        self.w_n2 = nn.Parameter(torch.ones(W))
        self.w_o = nn.Linear(W, W, bias=False)
        self.w_qkv_pt = nn.Linear(W, 3 * W + 2 * H, bias=False)
        self.q_norm_w = nn.Parameter(torch.ones(H, dk))
        self.k_norm_w = nn.Parameter(torch.ones(H, dk))
        self.log_gamma = nn.Parameter(torch.full((H,), math.log(cfg.gamma_init)))
        self.tau_bias = nn.Parameter(torch.full((H,), cfg.null_bias_init))
        inv_freq = 1.0 / (cfg.rope_base ** (torch.arange(0, dk, 2, dtype=torch.float32) / float(dk)))
        self.log_freq = nn.Parameter(inv_freq.log().unsqueeze(0).repeat(H, 1))

    def forward_incremental(
        self,
        x: torch.Tensor,            # (1, E, W)
        s_init: torch.Tensor,       # (1, G, dg)
        k_cache: torch.Tensor,      # (1, H, max_len, dk)
        v_cache: torch.Tensor,      # (1, H, max_len, dk)
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, E, W = x.shape
        dh, s_seq = self.chan.forward_step(x, s_init)
        u = x + dh

        proj = self.w_qkv_pt(rms_norm(u, self.w_n2, self.eps))
        qkv, pt_raw = proj[..., : 3 * W], proj[..., 3 * W :]
        q, k, v = qkv.view(B, E, 3, self.H, self.dk).unbind(dim=2)
        q = head_rms_norm(q.transpose(1, 2), self.q_norm_w, self.eps)
        k = head_rms_norm(k.transpose(1, 2), self.k_norm_w, self.eps)
        v = v.transpose(1, 2).contiguous()

        phi_off = pt_raw[..., : self.H].transpose(1, 2)
        tau = pt_raw[..., self.H :].transpose(1, 2) + self.tau_bias.to(u.dtype)[None, :, None]
        dt = torch.float64 if u.dtype == torch.float64 else torch.float32
        pos = torch.arange(start_pos, start_pos + E, device=u.device, dtype=dt)[None, None, :]
        freq = self.log_freq.to(dt).clamp(self.log_freq_min, self.log_freq_max).exp()[None, :, None, :]
        q_rot = apply_rotary_phase(q, pos, phi_off, freq, self.phase_scale)
        k_rot = apply_rotary_phase(k, pos, phi_off, freq, self.phase_scale)

        k_cache[:, :, start_pos : start_pos + E, :].copy_(k_rot)
        v_cache[:, :, start_pos : start_pos + E, :].copy_(v)

        gamma = self.log_gamma.to(dt).clamp(self.log_gamma_min, self.log_gamma_max).exp().to(u.dtype)
        o_att = null_key_causal_prefix_attn(q_rot, k_cache, v_cache, tau, gamma, start_pos)
        o_att = o_att.transpose(1, 2).contiguous().view(B, E, W)
        return u + self.w_o(o_att), s_seq


class SharedPrefixMemory(nn.Module):
    def __init__(self, cfg: SpancastConfig):
        super().__init__()
        W = cfg.width
        H_m = cfg.decoder_heads
        d_m = cfg.head_dim
        self.W = W
        self.H_m = H_m
        self.d_m = d_m
        self.D_m = H_m * d_m
        self.S_pref = cfg.gsc_prefix_groups * cfg.gsc_group_dim
        self.S_solv = cfg.gsc_decoder_groups * cfg.gsc_group_dim
        self.n_layers = cfg.layers
        self.eps = cfg.norm_eps
        self.use_all_layers = cfg.use_all_layers
        self.phase_scale = cfg.phase_scale
        self.log_freq_min = cfg.log_freq_min
        self.log_freq_max = cfg.log_freq_max

        self.mix_lex = nn.Parameter(torch.zeros(cfg.layers))
        self.mix_ctx = nn.Parameter(torch.zeros(cfg.layers))
        kv_out = 2 * self.D_m + H_m
        self.w_nlex = nn.Parameter(torch.ones(W))
        self.w_nctx = nn.Parameter(torch.ones(W))
        self.lex_to_kvp = nn.Linear(W, kv_out, bias=False)
        self.ctx_to_kvp = nn.Linear(W, kv_out, bias=False)
        self.k_norm_w = nn.Parameter(torch.ones(H_m, d_m))
        inv_freq = 1.0 / (cfg.rope_base ** (torch.arange(0, d_m, 2, dtype=torch.float32) / float(d_m)))
        self.log_freq = nn.Parameter(inv_freq.log().unsqueeze(0).repeat(H_m, 1))

        self.w_nobs = nn.Parameter(torch.ones(W))
        self.obs_to_kvp = nn.Linear(W, kv_out, bias=False)
        self.w_nbnd = nn.Parameter(torch.ones(self.S_pref))
        self.bnd_to_solv = nn.Linear(self.S_pref, self.S_solv, bias=False)

    def _rot_k(self, k: torch.Tensor, pos: torch.Tensor, phi_off: torch.Tensor) -> torch.Tensor:
        dt = torch.float64 if k.dtype == torch.float64 else torch.float32
        kn = head_rms_norm(k, self.k_norm_w, self.eps)
        freq_base = self.log_freq.to(dt).clamp(self.log_freq_min, self.log_freq_max).exp()
        freq = freq_base[None, :, None, :] if k.ndim == 4 else freq_base[None, None, :, None, :]
        return apply_rotary_phase(kn, pos, phi_off, freq, self.phase_scale)

    def compile_chunk(
        self,
        all_hs: list[torch.Tensor],
        s_last: torch.Tensor,
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, E, _ = all_hs[-1].shape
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
        k_raw, v_raw, phi = raw.split([self.D_m, self.D_m, self.H_m], dim=-1)
        k = k_raw.view(B, E, self.H_m, self.d_m).transpose(1, 2)
        v = v_raw.view(B, E, self.H_m, self.d_m).transpose(1, 2).contiguous()
        pos = torch.arange(start_pos, start_pos + E, device=h_ctx.device, dtype=dt)[None, None, :]
        k_rot = self._rot_k(k, pos, phi.transpose(1, 2))
        s_bnd = self.bnd_to_solv(rms_norm(s_last, self.w_nbnd, self.eps))
        return k_rot, v, s_bnd

    def project_observed(self, u_obs: torch.Tensor, anchor_pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, P, K_len, _ = u_obs.shape
        dt = torch.float64 if u_obs.dtype == torch.float64 else torch.float32
        raw = self.obs_to_kvp(rms_norm(u_obs, self.w_nobs, self.eps))
        k_raw, v_raw, phi = raw.split([self.D_m, self.D_m, self.H_m], dim=-1)
        k = k_raw.view(B, P, K_len, self.H_m, self.d_m).transpose(2, 3)
        v = v_raw.view(B, P, K_len, self.H_m, self.d_m).transpose(2, 3).contiguous()
        ar = torch.arange(K_len, device=u_obs.device, dtype=dt)
        pos = (anchor_pos.to(dt)[:, None] + 1.0 + ar[None, :])[None, :, None, :]
        k_rot = self._rot_k(k, pos, phi.transpose(2, 3))
        return k_rot, v


class SpancastDecoderCell(nn.Module):
    def __init__(self, cfg: SpancastConfig, max_waves: int):
        super().__init__()
        W = cfg.width
        H_m = cfg.decoder_heads
        d_m = cfg.head_dim
        self.W = W
        self.H_m = H_m
        self.d_m = d_m
        self.D_m = H_m * d_m
        self.eps = cfg.norm_eps
        self.use_dyn_obs = cfg.use_dyn_obs
        self.phase_scale = cfg.phase_scale
        self.log_freq_min = cfg.log_freq_min
        self.log_freq_max = cfg.log_freq_max
        self.log_gamma_min = cfg.log_gamma_min
        self.log_gamma_max = cfg.log_gamma_max

        self.wave_emb = nn.Parameter(torch.zeros(max_waves, W))
        self.chan = GroupedStateChannel(W, cfg.gsc_decoder_groups, cfg.gsc_group_dim, True, cfg.norm_eps, cfg.use_cross_mix)
        self.wave_scale_c = nn.Parameter(torch.ones(max_waves, W))
        self.wave_scale_m = nn.Parameter(torch.ones(max_waves, W))
        self.w_n2 = nn.Parameter(torch.ones(W))
        self.w_o = nn.Linear(self.D_m, W, bias=False)
        self.w_q_pt = nn.Linear(W, self.D_m + 2 * H_m, bias=False)
        self.q_norm_w = nn.Parameter(torch.ones(H_m, d_m))
        self.log_gamma = nn.Parameter(torch.full((H_m,), math.log(cfg.gamma_init)))
        self.tau_bias = nn.Parameter(torch.full((H_m,), cfg.null_bias_init))

    def forward_wave(
        self,
        h: torch.Tensor,                    # (B, P, K, W)
        e_obs: torch.Tensor | None,         # (B, P, K, W) or None
        masked: torch.Tensor | None,        # (B, P, K) bool or None
        s0_bnd: torch.Tensor,               # (B*P, G_s, dg)
        k_mem: torch.Tensor,                # (B, H_m, T_p, d_m)
        v_mem: torch.Tensor,                # (B, H_m, T_p, d_m)
        mem_compiler: SharedPrefixMemory,
        obs_mask: torch.Tensor | None,      # (B, P, K) bool or None
        anchor_pos: torch.Tensor,           # (P,)
        wave_idx: int,
        is_pass0: bool,
    ) -> torch.Tensor:
        B, P, K_len, W = h.shape
        dt = torch.float64 if h.dtype == torch.float64 else torch.float32

        x_in = (h + self.wave_emb[wave_idx].to(h.dtype)).reshape(B * P, K_len, W)
        e_obs_flat = None if e_obs is None else e_obs.reshape(B * P, K_len, W)
        dh, _ = self.chan.forward_step(x_in, s0_bnd, e_obs=e_obs_flat)
        u_mid = h + dh.view(B, P, K_len, W) * self.wave_scale_c[wave_idx].to(h.dtype)

        if (not is_pass0) and (obs_mask is not None):
            u_obs = torch.where(masked[..., None], torch.zeros_like(u_mid), u_mid) if self.use_dyn_obs else e_obs
            k_slot, v_slot = mem_compiler.project_observed(u_obs, anchor_pos)
            om = obs_mask
        else:
            k_slot = None
            v_slot = None
            om = None

        qpt = self.w_q_pt(rms_norm(u_mid, self.w_n2, self.eps))
        q_raw, phi_q, tau_raw = qpt.split([self.D_m, self.H_m, self.H_m], dim=-1)
        q = head_rms_norm(q_raw.view(B, P, K_len, self.H_m, self.d_m).transpose(2, 3), self.q_norm_w, self.eps)
        ar = torch.arange(K_len, device=h.device, dtype=dt)
        pos = (anchor_pos.to(dt)[:, None] + 1.0 + ar[None, :])[None, :, None, :]
        freq = mem_compiler.log_freq.to(dt).clamp(self.log_freq_min, self.log_freq_max).exp()[None, None, :, None, :]
        q_rot = apply_rotary_phase(q, pos, phi_q.transpose(2, 3), freq, self.phase_scale)
        tau = tau_raw.transpose(2, 3) + self.tau_bias.to(h.dtype)[None, None, :, None]
        gamma = self.log_gamma.to(dt).clamp(self.log_gamma_min, self.log_gamma_max).exp().to(h.dtype)

        o_att = null_key_draft_attn(q_rot, k_slot, v_slot, k_mem, v_mem, tau, anchor_pos, gamma, obs_mask=om)
        o_att = o_att.transpose(2, 3).contiguous().view(B, P, K_len, self.D_m)
        return u_mid + self.w_o(o_att) * self.wave_scale_m[wave_idx].to(h.dtype)


def resolve_pretrained_dir(path_or_repo: str | Path) -> Path:
    """Resolve a local path or download a Hugging Face Hub repo id (e.g. `'Hoyant-Su/Spancast'`)."""
    p = Path(path_or_repo)
    if p.exists():
        return p
    ref = str(path_or_repo)
    if "/" in ref and not ref.startswith(("/", ".", "~")):
        from huggingface_hub import snapshot_download

        return Path(
            snapshot_download(
                repo_id=ref,
                allow_patterns=[
                    "config.json",
                    "model.safetensors",
                    "tokenizer.json",
                    "drafter_tokenizer.json",
                    "step_72000.pt",
                ],
            )
        )
    raise FileNotFoundError(f"Checkpoint path does not exist: {p}")


class SpancastModel(nn.Module):
    """Standalone Spancast drafter model with exact checkpoint parity to `algo.spancast.SpancastDrafter`."""

    def __init__(self, config: SpancastConfig):
        super().__init__()
        self.config = config
        W = config.width
        eps = config.norm_eps
        k_max = config.draft_capacity + 1

        self.W = W
        self.norm_eps = eps
        self.G_p = config.gsc_prefix_groups
        self.G_s = config.gsc_decoder_groups
        self.dg = config.gsc_group_dim
        self.n_layers = config.layers
        self.n_cells = config.decoder_cells
        self.r_p0 = config.stage0_depth
        self.r_cal = config.stage1_depth
        self.r_r1 = config.stage2_depth

        self.emb = nn.Embedding(config.vocab_size, W)
        self.norm = nn.RMSNorm(W, eps=eps)
        self.head_in = nn.Sequential(nn.RMSNorm(W, eps=eps), nn.Linear(W, W, bias=False))
        self.head_norm = nn.RMSNorm(W, eps=eps)
        self.pq = nn.Linear(W, W, bias=False)
        self.pk = nn.Linear(W, W, bias=False)
        self.gate = nn.Linear(W, 1, bias=False)
        self.mask = nn.Parameter(torch.zeros(W))
        self.horizon_emb = nn.Parameter(torch.zeros(k_max, W))
        self.deep_fusion = GatedDeepFusion(W, eps)

        self.blocks = nn.ModuleList([SpancastPrefixBlock(config) for _ in range(config.layers)])
        self.mem_compiler = SharedPrefixMemory(config)
        max_w = max(self.r_p0, self.r_cal, self.r_r1) + 1
        self.solver = SpancastDecoderCell(config, max_waves=max_w)
        self.extra_solvers = (
            nn.ModuleList([SpancastDecoderCell(config, max_waves=max_w) for _ in range(self.n_cells - 1)])
            if self.n_cells > 1
            else None
        )

    def cell(self, r: int) -> SpancastDecoderCell:
        idx = r % self.n_cells
        return self.solver if idx == 0 else self.extra_solvers[idx - 1]

    def readout(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.emb.weight.T

    def mixed_distribution(
        self,
        h: torch.Tensor,        # (Q, W)
        pkeys: torch.Tensor,    # (T_ctx, W)
        ctx_ids: torch.Tensor,  # (T_ctx,) int64
    ) -> torch.Tensor:
        """Exact vocabulary + context-pointer mixture distribution (Q, vocab_size)."""
        s = (self.pq(h) @ pkeys.T).float() * (h.shape[-1] ** -0.5)
        g = torch.sigmoid(self.gate(h).float())
        p_ptr = s.softmax(dim=-1) * g
        p_voc = self.readout(h).float().softmax(dim=-1) * (1.0 - g)
        return p_voc.scatter_add_(1, ctx_ids[None, :].expand(h.shape[0], -1), p_ptr)

    def slot_inputs(self, tokens: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
        dt = self.emb.weight.dtype
        K = tokens.shape[-1]
        m_vec = self.mask.to(dt) + self.horizon_emb[:K].to(dt)
        return self.head_in(torch.where(masked[..., None], m_vec, self.emb(tokens)))

    def row_inputs(self, tokens: torch.Tensor, masked: torch.Tensor, deep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e_tok = self.emb(tokens)
        e_obs = torch.where(masked[..., None], torch.zeros_like(deep), e_tok)
        si = self.slot_inputs(tokens, masked)
        return self.deep_fusion(si, deep), e_obs

    def normalize_boundary_state(self, s_bnd_1: torch.Tensor, P: int) -> torch.Tensor:
        s0 = s_bnd_1.view(1, self.G_s, self.dg)
        dt = torch.float64 if s0.dtype == torch.float64 else torch.float32
        s0 = (s0 * torch.rsqrt(s0.to(dt).pow(2).mean(dim=-1, keepdim=True) + self.norm_eps)).to(s_bnd_1.dtype)
        return s0.expand(P, -1, -1).contiguous()

    @classmethod
    def from_pretrained(
        cls,
        path_or_dir: str | Path,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        config: SpancastConfig | None = None,
    ) -> "SpancastModel":
        """Load SpancastModel from a HF repo id, local HF directory, or legacy `.pt` file."""
        p = resolve_pretrained_dir(path_or_dir)
        if p.is_dir():
            cfg = config or SpancastConfig.from_json(p / "config.json")
            model = cls(cfg)
            st_path = p / "model.safetensors"
            pt_path = p / "step_72000.pt"
            if st_path.exists():
                from safetensors.torch import load_file

                state = load_file(str(st_path), device="cpu")
            elif pt_path.exists():
                raw = torch.load(str(pt_path), map_location="cpu", weights_only=False)
                state = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
            else:
                raise FileNotFoundError(f"No model.safetensors or step_72000.pt found in {p}")
        elif p.is_file():
            if config is None:
                raise ValueError("SpancastConfig must be provided when loading a bare .pt file")
            cfg = config
            model = cls(cfg)
            if p.suffix == ".safetensors":
                from safetensors.torch import load_file

                state = load_file(str(p), device="cpu")
            else:
                raw = torch.load(str(p), map_location="cpu", weights_only=False)
                state = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        else:
            raise FileNotFoundError(f"Checkpoint path does not exist: {p}")

        model.load_state_dict(state, strict=True)
        target_dtype = dtype or getattr(torch, cfg.torch_dtype)
        return model.to(device=device, dtype=target_dtype).eval()
