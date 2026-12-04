"""Shared building blocks for the Spancast native draft architecture."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from algo.one_run_tree.model import DeepCausalRowsDrafter


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if x.dtype != torch.float64 and hasattr(F, "rms_norm"):
        return F.rms_norm(x, (x.shape[-1],), w.to(x.dtype), eps)
    dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    inv = torch.rsqrt(x.to(dt).pow(2).mean(dim=-1, keepdim=True) + eps).to(x.dtype)
    return x * inv * w.to(x.dtype)


def rotary_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Interleaved rotary position encoding."""
    c = cos.to(x.dtype)
    s = sin.to(x.dtype)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


def apply_continuous_phase_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    pos: torch.Tensor,
    phi_off: torch.Tensor,
    freq: torch.Tensor,
    phase_scale: float,
):
    """Apply continuous-phase rotary embeddings with bounded phase shift."""
    dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    eff_pos = pos.to(dt) + phase_scale * torch.tanh(phi_off.to(dt))
    ang = eff_pos.unsqueeze(-1) * freq.to(dt)
    c = torch.cos(ang).to(q.dtype)
    s = torch.sin(ang).to(q.dtype)
    q0, q1 = q[..., 0::2], q[..., 1::2]
    k0, k1 = k[..., 0::2], k[..., 1::2]
    qr = torch.stack([q0 * c - q1 * s, q0 * s + q1 * c], dim=-1).flatten(-2)
    kr = torch.stack([k0 * c - k1 * s, k0 * s + k1 * c], dim=-1).flatten(-2)
    return qr, kr


class GatedDeepFusion(nn.Module):
    """Input-conditioned gate fusing slot inputs and Stage-0 draft states."""

    def __init__(self, W: int, norm_eps: float, init_gate: float = 0.75):
        super().__init__()
        self.deep_proj = nn.Linear(W, W, bias=False)
        self.norm_s = nn.RMSNorm(W, eps=norm_eps)
        self.norm_d = nn.RMSNorm(W, eps=norm_eps)
        self.gate_s = nn.Linear(W, W, bias=False)
        self.gate_d = nn.Linear(W, W, bias=True)
        self._init_gate = float(init_gate)

    def reset_gate_init(self):
        with torch.no_grad():
            self.deep_proj.weight.zero_()
            self.deep_proj.weight.diagonal().fill_(1.0)
            self.gate_s.weight.zero_()
            self.gate_d.weight.zero_()
            self.gate_d.bias.fill_(torch.logit(torch.tensor(self._init_gate)).item())

    def forward(self, slot_in: torch.Tensor, deep: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gate_s(self.norm_s(slot_in)) + self.gate_d(self.norm_d(deep)))
        return slot_in + g * self.deep_proj(deep)


class SpancastDrafterBase(DeepCausalRowsDrafter):
    """Shared embedding, context pointer, and slot-fusion base for Spancast drafters."""

    has_cascade_bridge = False

    def _init_common_interface(self, M: dict, vocab: int, use_gated_fusion: bool = True):
        nn.Module.__init__(self)
        W = int(M["width"])
        eps = float(M["norm_eps"])
        std = float(M["init_std"])
        k_max = int(M.get("draft_capacity", 32)) + 1

        self.M = dict(M)
        self.W = W
        self.width = W
        self.norm_eps = eps
        self.rope_base = float(M.get("rope_base", 65536.0))
        self.cap = k_max
        self.emb_dim = 0
        self.context_pointer = True
        self.block_head = True
        self.use_gated_fusion = bool(use_gated_fusion)

        self.emb = nn.Embedding(vocab, W)
        self.norm = nn.RMSNorm(W, eps=eps)
        self.head_in = nn.Sequential(nn.RMSNorm(W, eps=eps), nn.Linear(W, W, bias=False))
        self.head_norm = nn.RMSNorm(W, eps=eps)
        self.pq = nn.Linear(W, W, bias=False)
        self.pk = nn.Linear(W, W, bias=False)
        self.gate = nn.Linear(W, 1, bias=False)
        self.mask = nn.Parameter(torch.randn(W) * std)
        self.horizon_emb = nn.Parameter(torch.randn(k_max, W) * std)
        if self.use_gated_fusion:
            self.deep_fusion = GatedDeepFusion(W, eps, init_gate=float(M.get("deep_skip_init", 0.75)))
            self.deep_in = None
        else:
            self.deep_fusion = None
            self.deep_in = nn.Linear(W, W, bias=False)

        self._rope_cache = {}

    def _finalize_init(self, std: float, deep_skip_init: float = 0.75):
        for mod in self.modules():
            if isinstance(mod, (nn.Linear, nn.Embedding)):
                nn.init.normal_(mod.weight, std=std)
                if isinstance(mod, nn.Linear) and mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        if self.deep_fusion is not None:
            self.deep_fusion.reset_gate_init()
        elif self.deep_in is not None:
            with torch.no_grad():
                self.deep_in.weight.zero_()
                self.deep_in.weight.diagonal().fill_(deep_skip_init)

    def _get_rope(self, dim: int, max_len: int, device: torch.device):
        key = (dim, device, max_len)
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached
        inv_f = self.rope_base ** (-torch.arange(0, dim, 2, device=device, dtype=torch.float32) / float(dim))
        pos = torch.arange(max_len, device=device, dtype=torch.float32)
        ang = pos[:, None] * inv_f[None, :]
        out = (ang.cos().contiguous(), ang.sin().contiguous())
        self._rope_cache[key] = out
        return out

    def readout(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.emb.weight.T

    def slot_inputs(self, tokens: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
        dt = self.emb.weight.dtype
        K = tokens.shape[-1]
        m_vec = self.mask.to(dt) + self.horizon_emb[:K].to(dt)
        return self.head_in(torch.where(masked[..., None], m_vec, self.emb(tokens)))

    def row_inputs(self, tokens: torch.Tensor, masked: torch.Tensor, deep: torch.Tensor) -> torch.Tensor:
        si = self.slot_inputs(tokens, masked)
        if self.deep_fusion is not None:
            return self.deep_fusion(si, deep)
        return si + self.deep_in(deep)
