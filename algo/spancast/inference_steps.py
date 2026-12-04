"""CUDA-Graph-capturable inference steps for Spancast (`SpancastDrafter`).

Implements incremental prefix commitment, shared prefix KV compilation, and
constant-depth Masked Parallel Tree Decoding (`spancast_parallel_tree`).
"""
import torch
import torch.nn.functional as F

from algo.shared_drafter.step import Steps
from algo.spancast.triton_phase_prep import spancast_prefix_prep_write, spancast_solver_qkv_prep
from algo.spancast.triton_null_key_draft import null_key_draft_with_obs
from algo.spancast.triton_gsc import (
    gsc_draft_fused_infer, gsc_vec1d_infer, gsc_vec1d_batched_infer, fused_cross_mix_infer,
)
from algo.spancast.cuda_gsc_ops import (
    has_cuda_gsc_dg32, gsc_cuda_prefix_write, gsc_cuda_solver,
    cuda_solver_qkv_prep_d64, cuda_mem_kv_write_d64,
)


@torch.library.custom_op("spancast::null_key_draft_obs_pkhd", mutates_args=())
def _null_key_draft_obs_pkhd_op(
    q_d: torch.Tensor, k_d: torch.Tensor, v_d: torch.Tensor,
    k_p: torch.Tensor, v_p: torch.Tensor, tau: torch.Tensor,
    points: torch.Tensor, gamma: torch.Tensor, obs_mask: torch.Tensor, has_obs: bool,
) -> torch.Tensor:
    return null_key_draft_with_obs(
        q_d, k_d, v_d, k_p, v_p, tau, points, gamma,
        obs_mask=obs_mask if has_obs else None, out_pkhd=True,
    )


@_null_key_draft_obs_pkhd_op.register_fake
def _(q_d, k_d, v_d, k_p, v_p, tau, points, gamma, obs_mask, has_obs: bool):
    B, P, H, K_len, DK = q_d.shape
    return q_d.new_empty((B, P, K_len, H * DK))


@torch.library.custom_op("spancast::gsc_draft_infer", mutates_args=())
def _gsc_draft_infer_op(
    eb: torch.Tensor,
    s_fake: torch.Tensor,
    pts_fake: torch.Tensor,
    m12: torch.Tensor,
    ma: torch.Tensor,
    ms: torch.Tensor,
    beta: torch.Tensor,
    g_dim: int,
    dg: int,
    eps: float,
) -> torch.Tensor:
    return gsc_draft_fused_infer(eb, s_fake, pts_fake, m12, ma, ms, beta, g_dim, dg, eps=eps, dual_readout=False)


@_gsc_draft_infer_op.register_fake
def _(eb, s_fake, pts_fake, m12, ma, ms, beta, g_dim: int, dg: int, eps: float):
    B, P, K_len, _ = eb.shape
    return eb.new_empty(B, P, K_len, g_dim * dg)


def _pad_cross_mix_params(c_mix: torch.Tensor | None, alpha_mix: torch.Tensor | None, G: int, dg: int, dtype: torch.dtype):
    if c_mix is None:
        return None, None
    g_pad = 32 if G <= 32 else (64 if G <= 64 else 128)
    c_pad = torch.zeros((g_pad, g_pad), device=c_mix.device, dtype=dtype)
    c_pad[:G, :G].copy_(c_mix.to(dtype))
    a_pad = torch.zeros((g_pad, dg), device=alpha_mix.device, dtype=dtype)
    a_pad[:G].copy_(alpha_mix.to(dtype))
    return c_pad.contiguous(), a_pad.contiguous()


def _rms_unit(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), None, eps)


def _fold_norm(lin_w: torch.Tensor, norm_w: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return (lin_w.float() * norm_w.float()[None, :]).to(dtype).contiguous()


class SpancastInferenceSteps(Steps):
    """CUDA-Graph-capturable inference steps for `SpancastDrafter`."""

    COMMITTING = Steps.COMMITTING + ("spancast_parallel_tree",)

    def __init__(self, w, cache_tokens: int, block_tokens: int, dtype: torch.dtype):
        M = dict(w.M)
        if "rope_base" not in M:
            M["rope_base"] = 65536.0
        w.M = M
        super().__init__(w, cache_tokens, block_tokens, dtype)
        dev = w.emb.weight.device
        self.cache_tokens = int(cache_tokens)
        self.dtype = dtype
        self._use_cuda_gsc = (
            dtype == torch.bfloat16
            and dev.type == "cuda"
            and torch.cuda.get_device_capability(dev)[0] >= 9
            and has_cuda_gsc_dg32()
        )
        self._dummy_eb_obs = torch.empty((1,), device=dev, dtype=dtype)

        self.k = torch.empty(0, device=dev, dtype=dtype)
        self.v = torch.empty(0, device=dev, dtype=dtype)

        self.pref_k = [torch.zeros((1, w.H, self.cache_tokens, w.d_k), device=dev, dtype=dtype) for _ in range(w.n_layers)]
        self.pref_v = [torch.zeros((1, w.H, self.cache_tokens, w.d_k), device=dev, dtype=dtype) for _ in range(w.n_layers)]
        self.pref_s = [torch.zeros((self.cache_tokens + 1, blk.chan.S), device=dev, dtype=dtype) for blk in w.blocks]
        self._zero_s_idx = torch.tensor([self.cache_tokens], device=dev, dtype=torch.long)

        mc = w.mem_compiler
        self.mem_k = torch.zeros((1, mc.H_m, self.cache_tokens, mc.d_m), device=dev, dtype=dtype)
        self.mem_v = torch.zeros((1, mc.H_m, self.cache_tokens, mc.d_m), device=dev, dtype=dtype)
        self.mem_s_bnd = torch.zeros((self.cache_tokens, mc.S_solv), device=dev, dtype=dtype)

        self._phase_scale = float(w.blocks[0].phase_scale)
        self._pref_qkv_pt_w = []
        self._pref_attn = []
        self._pref_chan = []
        for blk in w.blocks:
            ch = blk.chan
            self._pref_qkv_pt_w.append(_fold_norm(blk.w_qkv_pt.weight, blk.w_n2, dtype))
            self._pref_attn.append((
                blk.log_freq.float().clamp(blk.log_freq_min, blk.log_freq_max).exp().contiguous(),
                blk.log_gamma.float().clamp(blk.log_gamma_min, blk.log_gamma_max).exp().contiguous(),
                blk.tau_bias.to(dtype).contiguous(),
                blk.w_o.weight.to(dtype).contiguous(),
            ))
            c_pad, a_pad = _pad_cross_mix_params(ch.c_mix, ch.alpha_mix, ch.G, ch.dg, dtype)
            self._pref_chan.append((
                _fold_norm(ch.w_eb.weight, ch.w_n, dtype),
                ch.m1.transpose(-1, -2).to(dtype).contiguous(),
                ch.m2.transpose(-1, -2).to(dtype).contiguous(),
                ch.ma.transpose(-1, -2).to(dtype).contiguous(),
                ch.ms.transpose(-1, -2).to(dtype).contiguous(),
                ch.beta.to(dtype).contiguous(),
                ch.c_mix.to(dtype).contiguous() if ch.c_mix is not None else None,
                ch.alpha_mix.to(dtype).contiguous() if ch.alpha_mix is not None else None,
                c_pad, a_pad,
                ch.w_out.weight.to(dtype).contiguous(),
            ))

        self._mem_obs_w = _fold_norm(mc.obs_to_kvp.weight, mc.w_nobs, dtype)
        self._mem_lex_w = _fold_norm(mc.lex_to_kvp.weight, mc.w_nlex, dtype)
        self._mem_ctx_w = _fold_norm(mc.ctx_to_kvp.weight, mc.w_nctx, dtype)
        self._mem_lex_ctx_w = torch.cat([self._mem_lex_w, self._mem_ctx_w], dim=1).contiguous()
        self._mem_bnd_w = _fold_norm(mc.bnd_to_solv.weight, mc.w_nbnd, dtype)
        self._mem_freq = mc.log_freq.float().clamp(mc.log_freq_min, mc.log_freq_max).exp().contiguous()
        self._mem_knorm = mc.k_norm_w.to(dtype).unsqueeze(-2).contiguous()
        self._mem_knorm_flat = mc.k_norm_w.to(dtype).contiguous()
        self._mem_wl = F.softmax(mc.mix_lex.float(), dim=0).to(dtype).contiguous()
        self._mem_wc = F.softmax(mc.mix_ctx.float(), dim=0).to(dtype).contiguous()

        self._head_in_w = _fold_norm(w.head_in[1].weight, w.head_in[0].weight, dtype)
        self._df_gate_s_w = _fold_norm(w.deep_fusion.gate_s.weight, w.deep_fusion.norm_s.weight, dtype) if w.deep_fusion is not None else None
        self._df_deep_gd_w = (
            torch.cat([w.deep_fusion.deep_proj.weight.to(dtype), _fold_norm(w.deep_fusion.gate_d.weight, w.deep_fusion.norm_d.weight, dtype)], dim=0).contiguous()
            if w.deep_fusion is not None else None
        )

        all_solvers = [w.solver] + (list(w.extra_solvers) if w.extra_solvers is not None else [])
        self._sol_chan = []
        self._sol_qpt_w = []
        self._sol_qpt_obs_w = []
        self._sol_gammas = []
        self._sol_taus = []
        self._sol_wave_emb = []
        self._sol_wave_sc = []
        self._sol_wave_sm = []
        self._sol_wo_wave_t = []
        for sol in all_solvers:
            ch = sol.chan
            m12 = torch.stack([ch.m1, ch.m2], dim=-1).reshape(ch.G, ch.dg, 2 * ch.dg).to(dtype).contiguous()
            m1t = ch.m1.transpose(-1, -2).to(dtype).contiguous()
            m2t = ch.m2.transpose(-1, -2).to(dtype).contiguous()
            mat = ch.ma.transpose(-1, -2).to(dtype).contiguous()
            mst = ch.ms.transpose(-1, -2).to(dtype).contiguous()
            eb_w_f = _fold_norm(ch.w_eb.weight, ch.w_n, dtype)
            w_obs_w = ch.w_obs_in.weight.to(dtype).contiguous()
            obs_pad = F.pad(w_obs_w, (0, 0, 0, ch.G)).contiguous()
            eb_obs_cat_w = torch.cat([eb_w_f, obs_pad], dim=1).contiguous()
            c_pad, a_pad = _pad_cross_mix_params(ch.c_mix, ch.alpha_mix, ch.G, ch.dg, dtype)
            wout_rt = [(ch.w_out.weight.float() * sol.wave_scale_c[r].float()[:, None]).to(dtype).contiguous() for r in range(sol.wave_scale_c.shape[0])]
            self._sol_chan.append((
                eb_w_f, eb_obs_cat_w, w_obs_w, obs_pad,
                m12, ch.ma.to(dtype).contiguous(), ch.ms.to(dtype).contiguous(),
                m1t, m2t, mat, mst, ch.beta.to(dtype).contiguous(),
                ch.c_mix.to(dtype).contiguous() if ch.c_mix is not None else None,
                ch.alpha_mix.to(dtype).contiguous() if ch.alpha_mix is not None else None,
                c_pad, a_pad, wout_rt,
            ))
            qpt_w = _fold_norm(sol.w_q_pt.weight, sol.w_n2, dtype)
            self._sol_qpt_w.append(qpt_w)
            self._sol_qpt_obs_w.append(torch.cat([qpt_w, self._mem_obs_w], dim=0).contiguous())
            self._sol_gammas.append(sol.log_gamma.float().clamp(sol.log_gamma_min, sol.log_gamma_max).exp().contiguous())
            self._sol_taus.append(sol.tau_bias.to(dtype).contiguous())
            self._sol_wave_emb.append(sol.wave_emb.to(dtype).contiguous())
            self._sol_wave_sc.append(sol.wave_scale_c.to(dtype).contiguous())
            self._sol_wave_sm.append(sol.wave_scale_m.to(dtype).contiguous())
            self._sol_wo_wave_t.append([
                (sol.w_o.weight.float() * sol.wave_scale_m[r].float()[:, None]).to(dtype).contiguous()
                for r in range(sol.wave_scale_m.shape[0])
            ])

        self._ar_max = torch.arange(max(256, w.horizon_emb.shape[0] + 4), device=dev, dtype=torch.long)
        self._zeros_pts = torch.zeros((64,), device=dev, dtype=torch.long)
        self._dummy_obs_u8 = torch.ones((1, 1, 1), device=dev, dtype=torch.uint8)
        self._ones_obs_u8_64 = torch.ones((1, 1, 64), device=dev, dtype=torch.uint8)

    def _rot_apply(self, x_bhkd: torch.Tensor, pos_f: torch.Tensor, phi_bhk: torch.Tensor, freq_hd2: torch.Tensor) -> torch.Tensor:
        eff = pos_f + self._phase_scale * torch.tanh(phi_bhk.float())
        ang = eff.unsqueeze(-1) * freq_hd2
        c = torch.cos(ang).to(x_bhkd.dtype)
        s = torch.sin(ang).to(x_bhkd.dtype)
        x0, x1 = x_bhkd[..., 0::2], x_bhkd[..., 1::2]
        return torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1).flatten(-2).contiguous()

    def _apply_cross_mix(
        self, z_flat: torch.Tensor, c_mix: torch.Tensor | None, alpha_mix: torch.Tensor | None,
        c_pad: torch.Tensor | None, a_pad: torch.Tensor | None, G: int, dg: int, eps: float,
    ) -> torch.Tensor:
        if c_mix is None:
            return z_flat
        if c_pad is not None and dg in (32, 64) and G <= 128 and z_flat.is_cuda and z_flat.dtype == torch.bfloat16:
            orig_shape = z_flat.shape
            out = fused_cross_mix_infer(z_flat.reshape(-1, G * dg), c_pad, a_pad, G, dg, eps)
            return out.view(orig_shape)
        z = z_flat.view(*z_flat.shape[:-1], G, dg)
        zp = torch.einsum("...gd,hg->...hd", z, c_mix)
        prod = z * zp
        inv = torch.rsqrt(prod.float().pow(2).mean(dim=-1, keepdim=True) + eps).to(prod.dtype)
        return (z + (prod * inv) * alpha_mix).reshape(*z_flat.shape)

    def _commit_prefix_chunk(self, n: torch.Tensor, ids: torch.Tensor, m: torch.Tensor | None = None):
        w = self.w
        E = ids.shape[0]
        pos_e = n + self._ar_max[:E]
        pos_cl = pos_e.clamp(0, self.cache_tokens - 1)
        span_t = min(int(self.span), self.cache_tokens)
        prev_idx = (n - 1).clamp(min=0, max=self.cache_tokens - 1).view(1)
        s0_idx = torch.where(n > 0, prev_idx, self._zero_s_idx)
        n_m1_i32 = (n - 1).to(torch.int32).view(1)
        use_m = m is not None
        m_dev = m.view(1) if use_m else self._zero_s_idx

        x = w.emb(ids)
        all_hs = []
        s_last = None
        n_layers = len(w.blocks)
        for li, blk in enumerate(w.blocks):
            ch = blk.chan
            x_n = _rms_unit(x, ch.eps)
            s0 = self.pref_s[li].index_select(0, s0_idx)
            eb_w, m1t, m2t, mat, mst, beta, c_mix, alpha_mix, c_pad, a_pad, wout_t = self._pref_chan[li]
            eb = F.linear(x_n, eb_w)
            is_last = (li == n_layers - 1)
            if self._use_cuda_gsc and ch.dg == 32:
                z_out, s_cur = gsc_cuda_prefix_write(
                    eb, s0, m1t, m2t, mat, mst, beta, self.pref_s[li], pos_cl, m_dev, ch.G, is_last, use_m, ch.eps,
                )
            else:
                z_out, s_cur = gsc_vec1d_infer(eb, s0, m1t, m2t, mat, mst, beta, ch.G, ch.dg, True, ch.eps)
                self.pref_s[li].index_copy_(0, pos_cl, s_cur)
            z_m = self._apply_cross_mix(z_out, c_mix, alpha_mix, c_pad, a_pad, ch.G, ch.dg, ch.eps)
            u = x + F.linear(z_m, wout_t)
            if is_last:
                s_last = s_cur

            freq, gamma, tau_b, wo_t = self._pref_attn[li]
            u_n = _rms_unit(u, blk.eps)
            proj = F.linear(u_n, self._pref_qkv_pt_w[li])
            q_rot, k_rot, v, tau = spancast_prefix_prep_write(
                proj, blk.q_norm_w, blk.k_norm_w, freq, tau_b, pos_e, pos_cl,
                self.pref_k[li], self.pref_v[li], self._phase_scale, blk.eps, blk.H, blk.dk,
            )
            kc_view = self.pref_k[li][:, :, :span_t, :]
            vc_view = self.pref_v[li][:, :, :span_t, :]
            if E <= 64:
                o_flat = _null_key_draft_obs_pkhd_op(
                    q_rot.unsqueeze(1), k_rot.unsqueeze(1), v.unsqueeze(1),
                    kc_view, vc_view, tau.unsqueeze(1), n_m1_i32, gamma,
                    self._ones_obs_u8_64[:, :, :E], True,
                ).view(E, blk.W)
            else:
                outs = []
                for s_off in range(0, E, 64):
                    e_off = min(s_off + 64, E)
                    ln = e_off - s_off
                    outs.append(_null_key_draft_obs_pkhd_op(
                        q_rot[:, :, s_off:e_off, :].unsqueeze(1),
                        k_rot[:, :, s_off:e_off, :].unsqueeze(1),
                        v[:, :, s_off:e_off, :].unsqueeze(1),
                        kc_view, vc_view, tau[:, :, s_off:e_off].unsqueeze(1),
                        (n + s_off - 1).to(torch.int32).view(1), gamma, self._ones_obs_u8_64[:, :, :ln], True,
                    ).view(ln, blk.W))
                o_flat = torch.cat(outs, dim=0)
            x = u + F.linear(o_flat, wo_t)
            all_hs.append(x)

        hs_e = w.norm(x)
        mc = w.mem_compiler
        h_a = self._mem_wl[0] * all_hs[0]
        h_b = self._mem_wc[0] * all_hs[0]
        for li in range(1, len(all_hs)):
            h_a = h_a + self._mem_wl[li] * all_hs[li]
            h_b = h_b + self._mem_wc[li] * all_hs[li]
        raw = F.linear(torch.cat([_rms_unit(h_a, mc.eps), _rms_unit(h_b, mc.eps)], dim=-1), self._mem_lex_ctx_w)
        if self._use_cuda_gsc and mc.d_m == 64:
            cuda_mem_kv_write_d64(
                raw, self._mem_knorm_flat, self._mem_freq, pos_e, pos_cl, m_dev,
                self.mem_k, self.mem_v, mc.H_m, self._phase_scale, mc.eps, use_m,
            )
        else:
            k_raw, v_raw, phi = raw.split([mc.D_m, mc.D_m, mc.H_m], dim=-1)
            km = k_raw.view(1, E, mc.H_m, mc.d_m).transpose(1, 2)
            vm = v_raw.view(1, E, mc.H_m, mc.d_m).transpose(1, 2).contiguous()
            inv_k = torch.rsqrt(km.float().pow(2).mean(dim=-1, keepdim=True) + mc.eps).to(km.dtype)
            km = km * inv_k * self._mem_knorm
            km_rot = self._rot_apply(km, pos_e.float()[None, None, :], phi.transpose(0, 1).unsqueeze(0), self._mem_freq[None, :, None, :])
            self.mem_k.index_copy_(2, pos_cl, km_rot)
            self.mem_v.index_copy_(2, pos_cl, vm)
        s_bnd = F.linear(_rms_unit(s_last, mc.eps), self._mem_bnd_w)
        self.mem_s_bnd.index_copy_(0, pos_cl, s_bnd)
        self.ids.index_copy_(0, pos_cl, ids)
        pk_hs = w.pk(hs_e) if w.context_pointer else hs_e
        self.keys.index_copy_(0, pos_cl, pk_hs.to(self.keys.dtype))
        return hs_e

    def extend(self, n: torch.Tensor, ids: torch.Tensor, m: torch.Tensor):
        hs_e = self._commit_prefix_chunk(n, ids, m)
        self.d0.copy_(self.dist(hs_e.index_select(0, (m - 1).clamp(min=0).view(1)), n + m)[0])
        return self.d0.topk(2).indices

    def _run_solver(
        self, cur: torch.Tensor, pt: torch.Tensor, n_waves: int, is_pass0: bool,
        e_obs: torch.Tensor | None = None, masked: torch.Tensor | None = None, all_obs: bool = False,
    ) -> torch.Tensor:
        w = self.w
        B, P, K_len, W = cur.shape
        assert B == 1
        span_t = min(int(self.span), self.cache_tokens)
        k_mem = self.mem_k[:, :, :span_t, :]
        v_mem = self.mem_v[:, :, :span_t, :]
        points = pt.to(torch.int32).view(1)

        s_raw = self.mem_s_bnd.index_select(0, pt.view(1)).view(1, w.G_s, w.dg)
        s0_1 = F.rms_norm(s_raw.float(), (w.dg,), None, w.norm_eps).view(1, w.G_s * w.dg).to(self.dtype)

        obs_u8 = self._ones_obs_u8_64[:, :, :K_len] if all_obs else ((~masked).to(torch.uint8).contiguous() if (not is_pass0 and masked is not None) else None)
        cur_pk = cur[0]
        e_obs_pk = e_obs[0] if e_obs is not None else None

        for r in range(n_waves):
            c_idx = r % w.n_cells
            sol = w._cell(r)
            ch = sol.chan
            gamma = self._sol_gammas[c_idx]
            tau_b = self._sol_taus[c_idx]

            h_n = _rms_unit(cur_pk + self._sol_wave_emb[c_idx][r], ch.eps)
            eb_w, eb_obs_cat_w, w_obs_w, obs_pad, m12, ma, ms, m1t, m2t, mat, mst, beta, c_mix, alpha_mix, c_pad, a_pad, wout_rt = self._sol_chan[c_idx]
            if e_obs_pk is not None:
                eb = F.linear(torch.cat([h_n, e_obs_pk], dim=-1), eb_obs_cat_w)
            else:
                eb = F.linear(h_n, eb_w)
            if self._use_cuda_gsc and ch.dg == 32:
                z_out = gsc_cuda_solver(eb, self._dummy_eb_obs, False, s0_1, m1t, m2t, mat, mst, beta, ch.G, ch.eps)
            else:
                if P == 1:
                    z_out, _ = gsc_vec1d_infer(eb[0], s0_1, m1t, m2t, mat, mst, beta, ch.G, ch.dg, False, ch.eps)
                    z_out = z_out.unsqueeze(0)
                elif ch.dg == 32:
                    z_out = gsc_vec1d_batched_infer(eb, s0_1, m1t, m2t, mat, mst, beta, ch.G, ch.dg, ch.eps)
                else:
                    z_out = _gsc_draft_infer_op(
                        eb.unsqueeze(0).contiguous(), s0_1.view(1, 1, ch.S).contiguous(), self._zeros_pts[:P],
                        m12, ma, ms, beta, ch.G, ch.dg, ch.eps,
                    )[0]
            z_m = self._apply_cross_mix(z_out, c_mix, alpha_mix, c_pad, a_pad, ch.G, ch.dg, ch.eps)
            u_mid = cur_pk + F.linear(z_m, wout_rt[r])

            u_unit = _rms_unit(u_mid, sol.eps).unsqueeze(0)
            fused_obs = (not is_pass0) and (obs_u8 is not None)
            if fused_obs:
                qpt_obs = F.linear(u_unit, self._sol_qpt_obs_w[c_idx])
                if self._use_cuda_gsc and sol.d_m == 64:
                    q_rot, k_slot, v_slot, tau = cuda_solver_qkv_prep_d64(
                        qpt_obs, sol.q_norm_w, self._mem_knorm_flat, self._mem_freq, tau_b, pt,
                        self._phase_scale, sol.eps, sol.H_m, True,
                    )
                else:
                    q_rot, k_slot, v_slot, tau = spancast_solver_qkv_prep(
                        qpt_obs, sol.q_norm_w, w.mem_compiler.k_norm_w, self._mem_freq, tau_b, pt,
                        self._phase_scale, sol.eps, sol.H_m, sol.d_m, True,
                    )
                o_flat = _null_key_draft_obs_pkhd_op(q_rot, k_slot, v_slot, k_mem, v_mem, tau, points, gamma, obs_u8, True)[0]
            else:
                qpt = F.linear(u_unit, self._sol_qpt_w[c_idx])
                if self._use_cuda_gsc and sol.d_m == 64:
                    q_rot, _, _, tau = cuda_solver_qkv_prep_d64(
                        qpt, sol.q_norm_w, self._mem_knorm_flat, self._mem_freq, tau_b, pt,
                        self._phase_scale, sol.eps, sol.H_m, False,
                    )
                else:
                    q_rot, _, _, tau = spancast_solver_qkv_prep(
                        qpt, sol.q_norm_w, w.mem_compiler.k_norm_w, self._mem_freq, tau_b, pt,
                        self._phase_scale, sol.eps, sol.H_m, sol.d_m, False,
                    )
                o_flat = _null_key_draft_obs_pkhd_op(q_rot, q_rot, q_rot, k_mem, v_mem, tau, points, gamma, self._dummy_obs_u8, False)[0]

            cur_pk = u_mid + F.linear(o_flat, self._sol_wo_wave_t[c_idx][r])

        cur_out = cur_pk.unsqueeze(0)
        return w.norm(cur_out) if is_pass0 else w.head_norm(cur_out)

    def spancast_parallel_tree(self, n: torch.Tensor, ids: torch.Tensor, m: torch.Tensor, guess: torch.Tensor, P, B: int):
        w = self.w
        K = guess.shape[0] + 1
        c = n + m
        pt = (c - 1).clamp(min=0, max=self.cache_tokens - 1)

        self._commit_prefix_chunk(n, ids, m)

        dt = self.dtype
        m_vec = w.mask.to(dt) + w.horizon_emb[:K].to(dt)
        cur0 = F.linear(_rms_unit(m_vec.view(1, 1, K, -1), w.norm_eps), self._head_in_w)
        deep = self._run_solver(cur0, pt, w.r_p0, is_pass0=True)[0, 0]

        q0 = self.dist(deep, c)
        y = q0.argmax(-1)

        deep_11 = deep.view(1, 1, K, -1)
        if w.deep_fusion is not None:
            df = w.deep_fusion
            dp_deep = df.deep_proj(deep_11)
            gd_deep = df.gate_d(df.norm_d(deep_11))
            def _fuse_rows(toks, masked):
                e_t = w.emb(toks)
                si = F.linear(_rms_unit(torch.where(masked[..., None], m_vec, e_t), w.norm_eps), self._head_in_w)
                g = torch.sigmoid(F.linear(_rms_unit(si, w.norm_eps), self._df_gate_s_w) + gd_deep)
                return si + g * dp_deep, e_t
        else:
            dp_deep = w.deep_in(deep_11)
            def _fuse_rows(toks, masked):
                e_t = w.emb(toks)
                si = F.linear(_rms_unit(torch.where(masked[..., None], m_vec, e_t), w.norm_eps), self._head_in_w)
                return si + dp_deep, e_t

        y_1k = y.view(1, 1, K)
        msk_cal = torch.zeros_like(y_1k, dtype=torch.bool)
        x_cal, e_cal = _fuse_rows(y_1k, msk_cal)
        st_cal = self._run_solver(x_cal, pt, w.r_cal, is_pass0=False, e_obs=e_cal, masked=msk_cal, all_obs=True)[0, 0]
        q = torch.cat([q0[:1], self.dist(st_cal[:-1], c)])

        def states(rows: torch.Tensor, later: torch.Tensor) -> torch.Tensor:
            rows_3 = rows.unsqueeze(0)
            later_3 = later.unsqueeze(0)
            x_br, e_tok = _fuse_rows(rows_3, later_3)
            e_br = torch.where(later_3[..., None], torch.zeros_like(e_tok), e_tok)
            return self._run_solver(x_br, pt, w.r_r1, is_pass0=False, e_obs=e_br, masked=later_3)[0]

        return self.two_levels(c, y, q.gather(1, y[:, None])[:, 0].cumprod(0)[None], q, B, states)
