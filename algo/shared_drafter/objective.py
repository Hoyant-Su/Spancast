# Training objectives of the chain drafters (model/drafter/drafter.py Drafter, ContextDrafter: the
# likelihood of the drafter's chain after a committed position, which is what verification accepts. Output projection and
# cross-entropy fused in chunks; agreeing counts the leading right positions of a draft.
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

try:
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    _LIGER_FLCE = LigerFusedLinearCrossEntropyLoss()
    _LIGER_FLCE_EACH = LigerFusedLinearCrossEntropyLoss(reduction='none')
    HAS_LIGER = True
except ImportError:
    _LIGER_FLCE = None
    _LIGER_FLCE_EACH = None
    HAS_LIGER = False


def _ce_chunk(w: torch.Tensor, x_c: torch.Tensor, y_c: torch.Tensor, reduction: str) -> torch.Tensor:
    logits = F.linear(x_c.float(), w.float())
    return F.cross_entropy(logits, y_c, reduction=reduction)


def _chunked_linear_ce(weight: torch.Tensor, x: torch.Tensor, target: torch.Tensor, reduction: str, chunk_size: int = 4096) -> torch.Tensor:
    N = x.shape[0]
    use_ckpt = torch.is_grad_enabled()
    if reduction == 'mean':
        acc = torch.zeros((), device=x.device, dtype=torch.float32)
        for i in range(0, N, chunk_size):
            xc, yc = x[i:i + chunk_size], target[i:i + chunk_size]
            c = checkpoint(_ce_chunk, weight, xc, yc, 'sum', use_reentrant=False) if use_ckpt else _ce_chunk(weight, xc, yc, 'sum')
            acc = acc + c
        return acc / float(N)
    parts = []
    for i in range(0, N, chunk_size):
        xc, yc = x[i:i + chunk_size], target[i:i + chunk_size]
        c = checkpoint(_ce_chunk, weight, xc, yc, 'none', use_reentrant=False) if use_ckpt else _ce_chunk(weight, xc, yc, 'none')
        parts.append(c)
    return torch.cat(parts, dim=0)


def FLCE(weight: torch.Tensor, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if x.device.type == 'npu':
        return _chunked_linear_ce(weight, x, target, 'mean')
    if not HAS_LIGER:
        raise ImportError("liger_kernel is required for CUDA FLCE execution")
    return _LIGER_FLCE(weight, x, target)


def FLCE_EACH(weight: torch.Tensor, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if x.device.type == 'npu':
        return _chunked_linear_ce(weight, x, target, 'none')
    if not HAS_LIGER:
        raise ImportError("liger_kernel is required for CUDA FLCE_EACH execution")
    return _LIGER_FLCE_EACH(weight, x, target)


def agreeing(hit):
 # (..., S): the number of leading positions that are right
    return hit.long().cumprod(-1).sum(-1).float()


class ChainLoss(torch.nn.Module):
    validation_names = ('validation loss', 'accepted per chain')   # the two (sum, count) pairs of evaluate
 # one module, so that the compiled trunk and the head see one forward
    streams = ('',)   # the arrays of a training window it reads (packed)
    def __init__(self, w):
        super().__init__(); self.w = w; self.logged = {}; self.S = w.M['draft_capacity']

    def parts(self, x, points):
        h, kv = self.w.context(x[:, :-1]); ar = torch.arange(self.S, device=x.device)
        tokens = x[:, points[:, None] + 1 + ar]; target = x[:, points[:, None] + 2 + ar]
        return h, self.w.drafts(kv, points, tokens), target

    def forward(self, x, points, gen):
 # gen: the step's generator (the chain objective draws nothing beyond its points)
        h, d, target = self.parts(x, points)
        return FLCE(self.w.emb.weight, h.flatten(0, 1), x[:, 1:].flatten()) + FLCE(self.w.emb.weight, d.flatten(0, 2), target.flatten())

    @torch.no_grad()
    def evaluate(self, x, points):
 # trunk next-token loss (sum, count) and the accepted length of the greedy chain of 1 + draft_capacity tokens at
 # every point (sum, count)
        h, d, target = self.parts(x, points); lg = self.w.readout(h).float(); y = x[:, 1:]
        first = lg[:, points].argmax(-1) == x[:, points + 1]; rest = self.w.readout(d).argmax(-1) == target
        run = agreeing(torch.cat([first[..., None], rest], -1))
        return torch.stack([torch.nn.functional.cross_entropy(lg.flatten(0, 1), y.flatten(), reduction='sum'), torch.tensor(float(y.numel()), device=x.device), run.sum(), torch.tensor(float(run.numel()), device=x.device)])


class ContextLoss(torch.nn.Module):
    validation_names = ('validation loss', 'accepted per chain')   # the two (sum, count) pairs of evaluate
 # the context drafter (model/drafter/drafter.py ContextDrafter): the likelihood of every true next token under the
 # mixture of the context pointer and the vocabulary readout, at every trunk position (pointing into positions <= t) and
 # at the head's positions after every point p (pointing into positions <= p), the head fed the true tokens like the
 # chain objective
    streams = ('',)   # the arrays of a training window it reads (packed)
    def __init__(self, w):
        super().__init__(); self.w = w; self.logged = {}; self.S = w.M['draft_capacity']

    def mixture_nll(self, q, keys, ids, visible, y):
 # q: (b, Q, width) predicting states, keys (b, n, width), ids (b, n) the tokens pointed at, visible (Q, n), y (b, Q)
 # the true next tokens: mean negative log-likelihood under the mixture
        return self.mixture_nll_each(q, keys, ids, visible, y).mean()

    def mixture_logp(self, q, keys, ids, visible):
 # as mixture_nll_each, the log-probability of every vocabulary token (b, Q, vocab): the pointer's weights summed per
 # token, mixed with the readout's distribution
        lp, (lg, l1) = self.w.pointer(q, keys, visible); emb = self.w.emb.weight
        pm = torch.zeros(*q.shape[:2], emb.shape[0], device=q.device).scatter_add_(2, ids[:, None, :].expand(-1, q.shape[1], -1), lp.exp())
        return torch.logaddexp(lg[..., None] + pm.clamp(min=torch.finfo(torch.float32).tiny).log(), l1[..., None] + torch.log_softmax((q @ emb.T).float(), -1))

    def mixture_nll_each(self, q, keys, ids, visible, y):
 # as mixture_nll, (b, Q) per prediction
 # the pointer's probability of the true token (0 where the context does not hold it; the log is taken only where it
 # is positive, so that no gradient passes through log 0)
        lp, (lg, l1) = self.w.pointer(q, keys, visible); pm = (lp.exp() * (ids[:, None, :] == y[:, :, None])).sum(-1); has = pm > 0
        ctx = torch.where(has, lg + torch.log(torch.where(has, pm, torch.ones_like(pm))), torch.full_like(pm, float('-inf')))
        qs, lw = self.w.vocab_queries(q); voc = torch.logsumexp(lw + torch.stack([-FLCE_EACH(self.w.emb.weight, x.flatten(0, 1), y.flatten()).view(y.shape).float() for x in qs]), 0)   # the readout's modes mixed
        return -torch.logaddexp(ctx, l1 + voc)

    def forward(self, x, points, gen):
        h, kv = self.w.context(x[:, :-1]); T = h.shape[1]; ids = x[:, :-1]; ar = torch.arange(self.S, device=x.device); pos = torch.arange(T, device=x.device)
        d = self.w.drafts(kv, points, x[:, points[:, None] + 1 + ar]); b, P, S, wd = d.shape
        head_vis = pos[None] <= points.repeat_interleave(S)[:, None]
        return self.mixture_nll(h, h, ids, pos[None] <= pos[:, None], x[:, 1:]) + self.mixture_nll(d.flatten(1, 2), h, ids, head_vis, x[:, points[:, None] + 2 + ar].flatten(1))

    @torch.no_grad()
    def evaluate(self, x, points):
 # trunk next-token loss under the mixture (sum, count) and, at every point of every window, the accepted length of
 # the mixture's greedy chain of 1 + draft_capacity tokens (the head fed the true tokens: exact for a chain)
        h, kv = self.w.context(x[:, :-1]); T = h.shape[1]; ids = x[:, :-1]; ar = torch.arange(self.S, device=x.device); pos = torch.arange(T, device=x.device)
        nll = self.mixture_nll(h, h, ids, pos[None] <= pos[:, None], x[:, 1:]) * x[:, 1:].numel()
        d = self.w.drafts(kv, points, x[:, points[:, None] + 1 + ar]); S = d.shape[2]; hv = pos[None] <= points.repeat_interleave(S)[:, None]; runs = []
        for b in range(x.shape[0]):
            first = self.w.mixed(h[b, points], h[b], ids[b], pos[None] <= points[:, None]).argmax(-1) == x[b, points + 1]
            rest = self.w.mixed(d[b].flatten(0, 1), h[b], ids[b], hv).argmax(-1).view(-1, S) == x[b, points[:, None] + 2 + ar]
            runs.append(agreeing(torch.cat([first[:, None], rest], 1)))
        run = torch.stack(runs)
        return torch.stack([nll, torch.tensor(float(x[:, 1:].numel()), device=x.device), run.sum(), torch.tensor(float(run.numel()), device=x.device)])
