# Training objectives of the block drafters (model/drafter/drafter.py BlockDrafter, BlockContextDrafter:
# masked prediction of the block after a committed position, and under one run of the head with the slots weighted by
# the accepted length they control (unit_weights).
import torch
from algo.shared_drafter.objective import FLCE, FLCE_EACH, agreeing, ContextLoss


def unit_weights(pr, ln):
 # pr (..., U): the probability that each unit is right, ln (..., U) its length in tokens. The expected accepted length is
 # E = sum_j ln_j prod_(i <= j) pr_i; unit k's weight is dE / d pr_k = reach_k tail_k, the probability that every unit
 # before it is right times the length expected from it on when it is (tail_k = ln_k + pr_(k+1) tail_(k+1)): how much
 # accepted length its being right controls, without its own probability (which would let a wrong unit lose its weight)
    reach = torch.cat([torch.ones_like(pr[..., :1]), pr[..., :-1].cumprod(-1)], -1); tail = [ln[..., -1]]
    for k in range(pr.shape[-1] - 2, -1, -1): tail.append(ln[..., k] + pr[..., k + 1] * tail[-1])
    return reach * torch.stack(tail[::-1], -1)


class BlockLoss(torch.nn.Module):
    validation_names = ('validation loss', 'accepted per chain')   # the two (sum, count) pairs of evaluate
 # the block drafter (model/drafter/drafter.py BlockDrafter): the trunk's next token at every position, plus at every
 # point p the block of the true tokens at p + 1 ... p + 1 + draft_capacity, the first given (as the chain head is given
 # it) and the others masked at a rate drawn uniformly per block (at least one masked), the masked slots predicted from
 # the trunk's context and the block's known slots on both sides (masked prediction, the training form of drafting in
 # any order)
    streams = ('',)   # the arrays of a training window it reads (packed)
    def __init__(self, w):
        super().__init__(); self.w = w; self.logged = {}; self.S = w.M['draft_capacity']

    def forward(self, x, points, gen):
        h, kv = self.w.context(x[:, :-1]); y = x[:, points[:, None] + 1 + torch.arange(self.S + 1, device=x.device)]
        u = torch.rand(y.shape, generator=gen, device=x.device); u[..., 0] = 2.0; rate = torch.rand(y.shape[:2] + (1,), generator=gen, device=x.device)
        masked = (u < rate) | (u == u.min(-1, keepdim=True).values); st = self.w.block_states(kv, points, y, masked)
        return FLCE(self.w.emb.weight, h.flatten(0, 1), x[:, 1:].flatten()) + FLCE(self.w.emb.weight, st[masked], y[masked])

    @torch.no_grad()
    def evaluate(self, x, points):
 # trunk next-token loss (sum, count) and, at every point of every window, the accepted length of the trunk's token
 # followed by the block drafted in draft_capacity - 1 passes, at most draft_capacity + 1 tokens like the chain
 # objective's (sum, count)
        h, kv = self.w.context(x[:, :-1]); lg = self.w.readout(h).float(); t = x[:, 1:]; ar = torch.arange(self.S + 1, device=x.device)
        d = torch.stack([self.w.drafted(x[b, :-1], h[b:b + 1], [(k[b:b + 1], v[b:b + 1]) for k, v in kv], points, self.S - 1, full=True) for b in range(x.shape[0])])
        run = agreeing(d == x[:, points[:, None] + 1 + ar])
        return torch.stack([torch.nn.functional.cross_entropy(lg.flatten(0, 1), t.flatten(), reduction='sum'), torch.tensor(float(t.numel()), device=x.device), run.sum(), torch.tensor(float(run.numel()), device=x.device)])


class BlockContextLoss(ContextLoss):
 # the block drafter with the context pointer (model/drafter/drafter.py BlockContextDrafter), trained under the condition
 # it drafts under: at every point p the block of p + 1 ... p + 1 + draft_capacity with the first slot given (the
 # trunk's token) and every other slot masked, all slots predicted in one run of the head. The objective is the
 # expected accepted length of the block, E = sum_j prod_{i <= j} p_i (p_i the probability of slot i's true token, p_0
 # the trunk's at p): every slot's loss weighted by unit_weights (not differentiated, normalised per batch), plus the
 # trunk's next-token loss under the mixture
    def forward(self, x, points, gen):
        return self.parts(x, points, gen)[0]

    def parts(self, x, points, gen):
 # the loss and the trunk states it was computed from
        h, kv = self.w.context(x[:, :-1]); trunk, nll, p0 = self.terms(x, h, kv, points)
        pr = torch.cat([p0[..., None], -nll[..., 1:]], -1).detach().exp(); w = unit_weights(pr, torch.ones_like(pr))
        return trunk + (w[..., 1:] * nll[..., 1:]).sum() / w[..., 1:].sum(), h

    def terms(self, x, h, kv, points):
 # the trunk's mean loss, every block slot's loss (batch, P, S + 1) in one run with the slots after the first masked,
 # and the trunk's log-probability of the first slot (batch, P)
        T = h.shape[1]; ids = x[:, :-1]; pos = torch.arange(T, device=x.device); pv = pos[None] <= points[:, None]
        y = x[:, points[:, None] + 1 + torch.arange(self.S + 1, device=x.device)]; slot_vis = pos[None] <= points.repeat_interleave(self.S + 1)[:, None]
        masked = torch.ones_like(y, dtype=torch.bool); masked[..., 0] = False
        st = self.w.block_states(kv, points, y, masked)
        nll = self.mixture_nll_each(st.flatten(1, 2), h, ids, slot_vis, y.flatten(1)).view(y.shape)
        return self.mixture_nll(h, h, ids, pos[None] <= pos[:, None], x[:, 1:]), nll, -self.mixture_nll_each(h[:, points], h, ids, pv, y[..., 0])

    @torch.no_grad()
    def evaluate(self, x, points):
 # trunk next-token loss under the mixture (sum, count) and, at every point of every window, the accepted length of
 # the block drafted in one run, at most draft_capacity + 1 tokens (sum, count)
        h, kv = self.w.context(x[:, :-1]); T = h.shape[1]; ids = x[:, :-1]; pos = torch.arange(T, device=x.device); ar = torch.arange(self.S + 1, device=x.device)
        nll = self.mixture_nll(h, h, ids, pos[None] <= pos[:, None], x[:, 1:]) * x[:, 1:].numel()
        d = torch.stack([self.w.drafted(ids[b], h[b:b + 1], [(k[b:b + 1], v[b:b + 1]) for k, v in kv], points, 1, full=True) for b in range(x.shape[0])])
        run = agreeing(d == x[:, points[:, None] + 1 + ar])
        return torch.stack([nll, torch.tensor(float(x[:, 1:].numel()), device=x.device), run.sum(), torch.tensor(float(run.numel()), device=x.device)])


class BlockRowsLoss(BlockContextLoss):
 # the block drafter with the context pointer trained under the condition of a branch row: at every point
 # p the block of p + 1 ... p + 1 + draft_capacity with its first g + 1 slots given (g uniform in 0 ... draft_capacity - 1:
 # a drafted path up to a decision and the candidate there) and the later slots masked, all predicted in one run of the
 # head (the cache before p + 1 only read). The masked slots' losses weighted by unit_weights with the given slots counted
 # as right, plus the trunk's next-token loss under the mixture
    def parts(self, x, points, gen):
        h, kv = self.w.context(x[:, :-1]); T = h.shape[1]; ids = x[:, :-1]; pos = torch.arange(T, device=x.device); ar = torch.arange(self.S + 1, device=x.device)
        y = x[:, points[:, None] + 1 + ar]; masked = ar > torch.randint(0, self.S, (x.shape[0], len(points), 1), device=x.device, generator=gen)
        st = self.w.block_states(kv, points, y, masked); slot_vis = pos[None] <= points.repeat_interleave(self.S + 1)[:, None]
        nll = self.mixture_nll_each(st.flatten(1, 2), h, ids, slot_vis, y.flatten(1)).view(y.shape)
        w = unit_weights(torch.where(masked, (-nll).detach().exp(), torch.ones_like(nll)), torch.ones_like(nll)) * masked
        return self.mixture_nll(h, h, ids, pos[None] <= pos[:, None], x[:, 1:]) + (w * nll).sum() / w.sum(), h
