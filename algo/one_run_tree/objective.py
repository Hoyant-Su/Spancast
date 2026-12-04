# Training objective of the one-run tree. The tree one run outputs holds the true continuation up to
# position j when the path is right before j and, at j, either the path's token or the alternative row's candidate is the
# true token, with the alternative row's continuation right after it. The expected accepted length of the true path is
# then sum_j prod_{i<=j} r_i; each slot's loss is weighted by how much accepted length its being right controls
# (unit_weights), under the condition it is used in: the path from one run with only the first slot given; the alternative
# row at a position g + 1 drawn uniformly, with the true tokens before it given, trained only where the path's token there
# is wrong (the row is the tree's only way past g + 1 then): its alternative slot on the true token, its later slots on the
# true continuation. The trunk's next-token loss under the mixture as in the block objective.
import torch
from algo.shared_drafter.objective import agreeing
from algo.block_context_drafter.objective import BlockContextLoss, unit_weights


class OneRunTreeLoss(BlockContextLoss):
    def main_masked(self, ar):
 # the path's run: the first slot given (the trunk's token after the committed position), the rest masked
        return ar > 0

    def alternative_masked(self, ar, g):
 # the alternative row: the true tokens before g given, g and later masked
        return ar >= g

    first_alternative = 1   # the first slot an alternative row can sit at

    def parts(self, x, points, gen):
        w = self.w; h, kv = w.context(x[:, :-1]); T = h.shape[1]; ids = x[:, :-1]; pos = torch.arange(T, device=x.device); ar = torch.arange(self.S + 1, device=x.device)
        y = x[:, points[:, None] + 1 + ar]; vis = pos[None] <= points.repeat_interleave(self.S + 1)[:, None]; trunk = self.mixture_nll(h, h, ids, pos[None] <= pos[:, None], x[:, 1:])
        main = self.main_masked(ar).expand(y.shape); st = w.block_states(kv, points, y, main); nm = self.mixture_nll_each(st.flatten(1, 2), h, ids, vis, y.flatten(1)).view(y.shape)
        g = torch.randint(self.first_alternative, self.S + 1, (x.shape[0], len(points), 1), device=x.device, generator=gen)   # the alternative slot
        with torch.no_grad():   # the path's token at g: the main run's most probable token there
            sg = st.gather(2, g[..., None].expand(-1, -1, -1, st.shape[-1])).flatten(1, 2)
            pg = torch.stack([w.mixed(sg[b], h[b], ids[b], pos[None] <= points[:, None]).argmax(-1) for b in range(x.shape[0])]).view(g.shape)
        wrong = (pg != y.gather(2, g)).to(nm.dtype)   # (b, P, 1): the path is wrong at g, the row is used
        sa = w.alternative_states(kv, points, y, self.alternative_masked(ar, g), ar == g); na = self.mixture_nll_each(sa.flatten(1, 2), h, ids, vis, y.flatten(1)).view(y.shape)
        pr_m = torch.where(main, (-nm).detach().exp(), torch.ones_like(nm)); wm = unit_weights(pr_m, torch.ones_like(pr_m)) * main[0, 0]
        pr_a = torch.where(ar >= g, (-na).detach().exp(), torch.ones_like(na)); wa = unit_weights(pr_a, torch.ones_like(pr_a)) * (ar >= g) * wrong
        return trunk + (wm * nm).sum() / wm.sum() + (wa * na).sum() / wa.sum().clamp(min=1e-6), h


class PathRowsLoss(BlockContextLoss):
    def row_inputs(self, y, masked, path):
 # the head's inputs of the training rows (the path run's states are not read)
        return self.w.slot_inputs(y, masked)

    def row_masks(self, ar, shape, gen):
 # the masked slots of the training rows: the row condition (the first g + 1 slots given, g uniform)
        return [ar > torch.randint(0, self.S, shape, device=ar.device, generator=gen)]

 # PathRowsDrafter: the trunk's next-token loss; the block's path from one run through every trunk block
 # with every slot masked (the run also commits the new tokens, so no slot can be given the trunk's token); the head's
 # rows under the row condition of BlockRowsLoss (the first g + 1 slots given, g uniform, the later slots masked); the
 # masked slots' losses weighted by unit_weights with the given slots counted as right
    def parts(self, x, points, gen):
        w = self.w; h, kv = w.context(x[:, :-1]); T = h.shape[1]; ids = x[:, :-1]; pos = torch.arange(T, device=x.device); ar = torch.arange(self.S + 1, device=x.device)
        y = x[:, points[:, None] + 1 + ar]; vis = pos[None] <= points.repeat_interleave(self.S + 1)[:, None]; trunk = self.mixture_nll(h, h, ids, pos[None] <= pos[:, None], x[:, 1:])
        every = torch.ones_like(y, dtype=torch.bool); sp = points.repeat_interleave(self.S + 1) + 1 + ar.repeat(len(points))
        path = w.slot_states(*w.path_stack(), kv, points, w.slot_inputs(y, every), sp); npth = self.mixture_nll_each(path.flatten(1, 2), h, ids, vis, y.flatten(1)).view(y.shape)
        wp = unit_weights((-npth).detach().exp(), torch.ones_like(npth)); loss = trunk + (wp * npth).sum() / wp.sum(); self.logged = {'block loss (marginals)': npth.mean().detach()}; self.per_slot = {'marginals': npth.detach()}
        for masked in self.row_masks(ar, (x.shape[0], len(points), 1), gen):
            nrow = self.mixture_nll_each(w.slot_states(*w.slot_stack(), kv, points, self.row_inputs(y, masked, path), sp).flatten(1, 2), h, ids, vis, y.flatten(1)).view(y.shape)
            wr = unit_weights(torch.where(masked, (-nrow).detach().exp(), torch.ones_like(nrow)), torch.ones_like(nrow)) * masked
            loss = loss + (wr * nrow).sum() / wr.sum()
        return loss + self.further(kv, points, y, path, h, ids, vis, gen), h

    def further(self, kv, points, y, path, h, ids, vis, gen):
 # terms of a subclass beyond the trunk, the path run and the rows (gen: the step's generator of draws)
        return 0.0

    @torch.no_grad()
    def evaluate(self, x, points):
        w = self.w; h, kv = w.context(x[:, :-1]); T = h.shape[1]; ids = x[:, :-1]; pos = torch.arange(T, device=x.device); ar = torch.arange(self.S + 1, device=x.device)
        nll = self.mixture_nll(h, h, ids, pos[None] <= pos[:, None], x[:, 1:]) * x[:, 1:].numel()
        y = x[:, points[:, None] + 1 + ar]; every = torch.ones_like(y, dtype=torch.bool); sp = points.repeat_interleave(self.S + 1) + 1 + ar.repeat(len(points))
        path = w.slot_states(*w.path_stack(), kv, points, w.slot_inputs(y, every), sp)
        vis = pos[None] <= points[:, None]; sv = vis.repeat_interleave(self.S + 1, 0)
        d = torch.stack([w.mixed(path[b].flatten(0, 1), h[b], ids[b], sv).argmax(-1).view(len(points), self.S + 1) for b in range(x.shape[0])])
        run = agreeing(d == y)
        return torch.stack([nll, torch.tensor(float(x[:, 1:].numel()), device=x.device), run.sum(), torch.tensor(float(run.numel()), device=x.device)])


class DeepRowsLoss(PathRowsLoss):
 # DeepRowsDrafter: PathRowsLoss with the rows started from the path run's final states (detached: the
 # path run is trained by its own loss only)
    def row_inputs(self, y, masked, path):
        return self.w.row_inputs(y, masked, path.detach())


class TwoSidedRowsLoss(PathRowsLoss):
 # PathRowsDrafter trained for Speculative Infilling's level 2: the rows of PathRowsLoss and, on every
 # block, rows given a prefix and one later slot (the first g + 1 slots, g uniform in 0 ... S - 2, and a slot j uniform in
 # g + 2 ... S), every other slot masked and filled on both sides
    def row_masks(self, ar, shape, gen):
        g = torch.randint(0, self.S - 1, shape, device=ar.device, generator=gen); j = g + 2 + (torch.rand(shape, device=ar.device, generator=gen) * (self.S - 1 - g)).long()
        return super().row_masks(ar, shape, gen) + [(ar > g) & (ar != j)]


class DeepTwoSidedRowsLoss(DeepRowsLoss, TwoSidedRowsLoss):
 # DeepRowsDrafter trained for Speculative Infilling's level 2: the rows started from the path run's final
 # states (DeepRowsLoss) under both row conditions (TwoSidedRowsLoss: a given prefix, and a given prefix and one later slot)
    pass


class DeepCausalRowsLoss(DeepRowsLoss):
 # DeepCausalRowsDrafter: DeepRowsLoss and the head's causal mode, the state at every slot of the true
 # block (given, causal within it, started from the path run's detached states) predicting the next slot's token
    def further(self, kv, points, y, path, h, ids, vis, gen):
        st = self.w.causal_states(kv, points, y, path.detach())[:, :, :-1]; S = st.shape[2]
        nll = self.mixture_nll_each(st.flatten(1, 2), h, ids, vis.view(len(points), -1, vis.shape[-1])[:, :S].flatten(0, 1), y[:, :, 1:].flatten(1)).view(y[:, :, 1:].shape)
        self.logged['block loss (causal)'] = nll.mean().detach(); self.per_slot['causal'] = nll.detach(); return nll.mean()


class DeepCausalTwoSidedLoss(DeepCausalRowsLoss, TwoSidedRowsLoss):
 # Speculative Infilling with causal left-only calibration and two-sided span conditioning between decision anchors
    pass


class SpeculativeInfillLoss(DeepCausalRowsLoss):
 # Divergence-matched two-level Speculative Infilling: Pass 0 drafts (y0, conf0) on masked slots; Level 1 branches at
 # Pass 0's first divergence g1 (y0[g1] != y[g1]) and infills slots > g1 from the left prefix y[:g1+1] and Pass 0's
 # tentative right lookahead (y0, conf0); Level 2 branches at a divergence g2 > g1 of Level 1's refilled draft y1 and
 # infills slots > g2 from y[:g2+1] and (y1, conf1).
    def parts(self, x, points, gen):
        w = self.w; h, kv = w.context(x[:, :-1]); T = h.shape[1]; ids = x[:, :-1]; pos = torch.arange(T, device=x.device); ar = torch.arange(self.S + 1, device=x.device)
        y = x[:, points[:, None] + 1 + ar]; vis = pos[None] <= points.repeat_interleave(self.S + 1)[:, None]; trunk = self.mixture_nll(h, h, ids, pos[None] <= pos[:, None], x[:, 1:])
        every = torch.ones_like(y, dtype=torch.bool); sp = points.repeat_interleave(self.S + 1) + 1 + ar.repeat(len(points))
        path = w.slot_states(*w.path_stack(), kv, points, w.slot_inputs(y, every), sp); npth = self.mixture_nll_each(path.flatten(1, 2), h, ids, vis, y.flatten(1)).view(y.shape)
        wp = unit_weights((-npth).detach().exp(), torch.ones_like(npth)); loss = trunk + (wp * npth).sum() / wp.sum()
        self.logged = {'block loss (marginals)': npth.mean().detach()}; self.per_slot = {'marginals': npth.detach()}
        pd_det = path.detach()
        with torch.no_grad():
            pkeys = w.pk(h.detach()); sv = (pos[None] <= points[:, None]).repeat_interleave(self.S + 1, 0)
            conf0, y0 = zip(*(w.mixed_projected(pd_det[b].flatten(0, 1), pkeys[b], ids[b], sv).max(-1) for b in range(x.shape[0])))
            conf0, y0 = torch.stack(conf0).view(y.shape), torch.stack(y0).view(y.shape)
            miss0 = (y0 != y) & (ar < self.S)
            has_m0 = miss0.any(-1, keepdim=True)
            first_m0 = miss0.to(torch.int8).argmax(-1, keepdim=True)
            rand_g1 = torch.randint(0, self.S, first_m0.shape, device=x.device, generator=gen)
            g1 = torch.where(has_m0, first_m0, rand_g1)
            m1 = ar > g1
        st1 = w.slot_states(*w.slot_stack(), kv, points, w.infill_row_inputs(y, m1, pd_det, y0, conf0), sp)
        nrow1 = self.mixture_nll_each(st1.flatten(1, 2), h, ids, vis, y.flatten(1)).view(y.shape)
        wr1 = unit_weights(torch.where(m1, (-nrow1).detach().exp(), torch.ones_like(nrow1)), torch.ones_like(nrow1)) * m1
        with torch.no_grad():
            st1_det = st1.detach()
            c1_raw, y1_raw = zip(*(w.mixed_projected(st1_det[b].flatten(0, 1), pkeys[b], ids[b], sv).max(-1) for b in range(x.shape[0])))
            c1_raw, y1_raw = torch.stack(c1_raw).view(y.shape), torch.stack(y1_raw).view(y.shape)
            y1 = torch.where(m1, y1_raw, y)
            conf1 = torch.where(m1, c1_raw, torch.ones_like(c1_raw))
            miss1 = (y1 != y) & m1 & (ar < self.S)
            has_m1 = miss1.any(-1, keepdim=True)
            u_noise = torch.rand(y.shape, device=x.device, generator=gen)
            div_g2 = torch.where(miss1, u_noise, -1.0).argmax(-1, keepdim=True)
            rand_g2 = torch.randint(0, self.S, div_g2.shape, device=x.device, generator=gen)
            g2 = torch.where(has_m1, div_g2, rand_g2)
            d2_tok = torch.where(has_m1, y1, y0)
            d2_conf = torch.where(has_m1, conf1, conf0)
            m2 = ar > g2
        st2 = w.slot_states(*w.slot_stack(), kv, points, w.infill_row_inputs(y, m2, pd_det, d2_tok, d2_conf), sp)
        nrow2 = self.mixture_nll_each(st2.flatten(1, 2), h, ids, vis, y.flatten(1)).view(y.shape)
        wr2 = unit_weights(torch.where(m2, (-nrow2).detach().exp(), torch.ones_like(nrow2)), torch.ones_like(nrow2)) * m2
        self.logged['block loss (infill l1)'] = (nrow1 * m1).sum().detach() / m1.sum()
        self.logged['block loss (infill l2)'] = (nrow2 * m2).sum().detach() / m2.sum()
        infill_loss = (wr1 * nrow1).sum() / wr1.sum() + (wr2 * nrow2).sum() / wr2.sum()
        return loss + infill_loss + self.further(kv, points, y, path, h, ids, vis, gen), h


class HollowedSpeculativeInfillLoss(DeepCausalRowsLoss):
 # Hollowed-diagonal two-level Speculative Infilling with zero self-copy path, exact first-divergence matching at both
 # Level 1 (first_m0) and Level 2 (first_m1), Level-1 state propagation to Level 2, and unit-sum level weights.
    def parts(self, x, points, gen):
        w = self.w; w1, w2 = w.M['infill_level_weights']
        per_row = w.M['per_row_normalize']
        h, kv = w.context(x[:, :-1]); T = h.shape[1]; ids = x[:, :-1]; pos = torch.arange(T, device=x.device); ar = torch.arange(self.S + 1, device=x.device)
        y = x[:, points[:, None] + 1 + ar]; vis = pos[None] <= points.repeat_interleave(self.S + 1)[:, None]; trunk = self.mixture_nll(h, h, ids, pos[None] <= pos[:, None], x[:, 1:])
        every = torch.ones_like(y, dtype=torch.bool); sp = points.repeat_interleave(self.S + 1) + 1 + ar.repeat(len(points))
        path = w.slot_states(*w.path_stack(), kv, points, w.slot_inputs(y, every), sp); npth = self.mixture_nll_each(path.flatten(1, 2), h, ids, vis, y.flatten(1)).view(y.shape)
        wp = unit_weights((-npth).detach().exp(), torch.ones_like(npth)); loss = trunk + (wp * npth).sum() / wp.sum()
        self.logged = {'block loss (marginals)': npth.mean().detach()}; self.per_slot = {'marginals': npth.detach()}
        pd_det = path.detach()
        with torch.no_grad():
            pkeys = w.pk(h.detach()); sv = (pos[None] <= points[:, None]).repeat_interleave(self.S + 1, 0)
            conf0, y0 = zip(*(w.mixed_projected(pd_det[b].flatten(0, 1), pkeys[b], ids[b], sv).max(-1) for b in range(x.shape[0])))
            conf0, y0 = torch.stack(conf0).view(y.shape), torch.stack(y0).view(y.shape)
            miss0 = (y0 != y) & (ar < self.S)
            has_m0 = miss0.any(-1, keepdim=True)
            first_m0 = miss0.to(torch.int8).argmax(-1, keepdim=True)
            rand_g1 = torch.randint(0, self.S, first_m0.shape, device=x.device, generator=gen)
            g1 = torch.where(has_m0, first_m0, rand_g1)
            m1 = ar > g1
        st1 = w.hollowed_states(kv, points, y, m1, pd_det, y0, conf0, pd_det)
        nrow1 = self.mixture_nll_each(st1.flatten(1, 2), h, ids, vis, y.flatten(1)).view(y.shape)
        wr1 = unit_weights(torch.where(m1, (-nrow1).detach().exp(), torch.ones_like(nrow1)), torch.ones_like(nrow1)) * m1
        with torch.no_grad():
            st1_det = st1.detach()
            c1_raw, y1_raw = zip(*(w.mixed_projected(st1_det[b].flatten(0, 1), pkeys[b], ids[b], sv).max(-1) for b in range(x.shape[0])))
            c1_raw, y1_raw = torch.stack(c1_raw).view(y.shape), torch.stack(y1_raw).view(y.shape)
            y1 = torch.where(m1, y1_raw, y)
            conf1 = torch.where(m1, c1_raw, torch.ones_like(c1_raw))
            miss1 = (y1 != y) & m1 & (ar < self.S)
            has_m1 = miss1.any(-1, keepdim=True)
            first_m1 = miss1.to(torch.int8).argmax(-1, keepdim=True)
            rand_g2 = torch.randint(0, self.S, first_m1.shape, device=x.device, generator=gen)
            g2 = torch.where(has_m1, first_m1, rand_g2)
            d2_tok = torch.where(has_m1, y1, y0)
            d2_conf = torch.where(has_m1, conf1, conf0)
            d2_state = torch.where(has_m1[..., None], st1_det, pd_det)
            m2 = ar > g2
        st2 = w.hollowed_states(kv, points, y, m2, pd_det, d2_tok, d2_conf, d2_state)
        nrow2 = self.mixture_nll_each(st2.flatten(1, 2), h, ids, vis, y.flatten(1)).view(y.shape)
        wr2 = unit_weights(torch.where(m2, (-nrow2).detach().exp(), torch.ones_like(nrow2)), torch.ones_like(nrow2)) * m2
        if per_row:
            tiny = torch.finfo(torch.float32).tiny
            wr1_n = (wr1 / wr1.sum(-1, keepdim=True).clamp(min=tiny)) * has_m0.to(wr1.dtype)
            wr2_n = (wr2 / wr2.sum(-1, keepdim=True).clamp(min=tiny)) * has_m1.to(wr2.dtype)
            l1_term = (wr1_n * nrow1).sum() / has_m0.to(wr1.dtype).sum().clamp(min=1.0)
            l2_term = (wr2_n * nrow2).sum() / has_m1.to(wr2.dtype).sum().clamp(min=1.0)
        else:
            l1_term = (wr1 * nrow1).sum() / wr1.sum()
            l2_term = (wr2 * nrow2).sum() / wr2.sum()
        self.logged['block loss (infill l1)'] = l1_term.detach()
        self.logged['block loss (infill l2)'] = l2_term.detach()
        return loss + w1 * l1_term + w2 * l2_term + self.further(kv, points, y, path, h, ids, vis, gen), h


class CalibratedJacobiInfillLoss(DeepCausalRowsLoss):
 # Strictly train-inference isomorphic objective for Steps.calibrated_jacobi_infill_tree:
 # 0. Main-Path Hollowed Refinement: given exact greedy anchor y0[0] and hollowed lookahead (y0_raw, conf0_raw, pd_det),
 # jointly refines main path y0 on slots > 0 (evaluated identically in evaluate!);
 # 1. Level-1 Hollowed Infill fills y1_0 at slots > g1 given (y[:g1+1], y0, conf0, st0_parent);
 # 2. Causal Jacobi sweep runs causally over the imperfect draft y1_0 (eliminating exposure bias on drafted rows),
 # producing refined y1_jac, calibrated conf1_jac, and causal states st1_parent;
 # 3. Level-2 Hollowed Infill branches at g2 (first error of y1_0 after g1) and infills slots > g2 given (y1_jac, conf1_jac, st1_parent).
    def parts(self, x, points, gen):
        w = self.w; w_p0, w_l1, w_jac, w_l2 = w.M['jacobi_infill_weights']
        h, kv = w.context(x[:, :-1]); T = h.shape[1]; ids = x[:, :-1]; pos = torch.arange(T, device=x.device); ar = torch.arange(self.S + 1, device=x.device)
        y = x[:, points[:, None] + 1 + ar]; vis = pos[None] <= points.repeat_interleave(self.S + 1)[:, None]; trunk = self.mixture_nll(h, h, ids, pos[None] <= pos[:, None], x[:, 1:])
        every = torch.ones_like(y, dtype=torch.bool); sp = points.repeat_interleave(self.S + 1) + 1 + ar.repeat(len(points))
        path = w.slot_states(*w.path_stack(), kv, points, w.slot_inputs(y, every), sp); npth = self.mixture_nll_each(path.flatten(1, 2), h, ids, vis, y.flatten(1)).view(y.shape)
        wp = unit_weights((-npth).detach().exp(), torch.ones_like(npth)); loss = trunk + (wp * npth).sum() / wp.sum()
        self.logged = {'block loss (marginals)': npth.mean().detach()}; self.per_slot = {'marginals': npth.detach()}
        pd_det = path.detach()
        with torch.no_grad():
            pkeys = w.pk(h.detach()); sv = (pos[None] <= points[:, None]).repeat_interleave(self.S + 1, 0)
            conf0_raw, y0_raw = zip(*(w.mixed_projected(pd_det[b].flatten(0, 1), pkeys[b], ids[b], sv).max(-1) for b in range(x.shape[0])))
            conf0_raw, y0_raw = torch.stack(conf0_raw).view(y.shape), torch.stack(y0_raw).view(y.shape)
            m0 = (ar > 0).expand_as(y)
        st0_h = w.hollowed_states(kv, points, y0_raw, m0, pd_det, y0_raw, conf0_raw, pd_det)
        np0 = self.mixture_nll_each(st0_h.flatten(1, 2), h, ids, vis, y.flatten(1)).view(y.shape)
        wp0 = unit_weights(torch.where(m0, (-np0).detach().exp(), torch.ones_like(np0)), torch.ones_like(np0)) * m0
        p0_term = (wp0 * np0).sum() / wp0.sum()

        with torch.no_grad():
            st0_h_det = st0_h.detach()
            c0_h, y0_h = zip(*(w.mixed_projected(st0_h_det[b].flatten(0, 1), pkeys[b], ids[b], sv).max(-1) for b in range(x.shape[0])))
            c0_h, y0_h = torch.stack(c0_h).view(y.shape), torch.stack(y0_h).view(y.shape)
            y0 = torch.where(m0, y0_h, y0_raw)
            conf0 = torch.where(m0, c0_h, conf0_raw)
            st0_parent = torch.where(m0[..., None], st0_h_det, pd_det)
            miss0 = (y0 != y) & (ar < self.S)
            has_m0 = miss0.any(-1, keepdim=True)
            first_m0 = miss0.to(torch.int8).argmax(-1, keepdim=True)
            rand_g1 = torch.randint(0, self.S, first_m0.shape, device=x.device, generator=gen)
            g1 = torch.where(has_m0, first_m0, rand_g1)
            m1 = ar > g1
        st1 = w.hollowed_states(kv, points, y, m1, pd_det, y0, conf0, st0_parent)
        nrow1 = self.mixture_nll_each(st1.flatten(1, 2), h, ids, vis, y.flatten(1)).view(y.shape)
        wr1 = unit_weights(torch.where(m1, (-nrow1).detach().exp(), torch.ones_like(nrow1)), torch.ones_like(nrow1)) * m1
        l1_term = (wr1 * nrow1).sum() / wr1.sum()

        with torch.no_grad():
            st1_det = st1.detach()
            _, y1_raw = zip(*(w.mixed_projected(st1_det[b].flatten(0, 1), pkeys[b], ids[b], sv).max(-1) for b in range(x.shape[0])))
            y1_raw = torch.stack(y1_raw).view(y.shape)
            y1_0 = torch.where(m1, y1_raw, y)

        st1_c = w.causal_states(kv, points, y1_0, pd_det)[:, :, :-1]; S = st1_c.shape[2]
        vis_s = vis.view(len(points), -1, vis.shape[-1])[:, :S].flatten(0, 1)
        njac_s = self.mixture_nll_each(st1_c.flatten(1, 2), h, ids, vis_s, y[:, :, 1:].flatten(1)).view(y[:, :, 1:].shape)
        njac_full = torch.cat([torch.zeros_like(njac_s[:, :, :1]), njac_s], -1)
        wjac = unit_weights(torch.where(m1, (-njac_full).detach().exp(), torch.ones_like(njac_full)), torch.ones_like(njac_full)) * m1
        jac_term = (wjac * njac_full).sum() / wjac.sum()

        with torch.no_grad():
            st1_c_det = st1_c.detach()
            sv_s = (pos[None] <= points[:, None]).repeat_interleave(S, 0)
            cc1, tc1 = zip(*(w.mixed_projected(st1_c_det[b].flatten(0, 1), pkeys[b], ids[b], sv_s).max(-1) for b in range(x.shape[0])))
            cc1, tc1 = torch.stack(cc1).view(y[:, :, 1:].shape), torch.stack(tc1).view(y[:, :, 1:].shape)
            y1_jac = torch.cat([y1_0[:, :, :1], torch.where(m1[:, :, 1:], tc1, y1_0[:, :, 1:])], -1)
            conf1_jac = torch.cat([torch.ones_like(cc1[:, :, :1]), torch.where(m1[:, :, 1:], cc1, torch.ones_like(cc1))], -1)
            st1_parent = torch.cat([pd_det[:, :, :1], st1_c_det], 2)
            miss1 = (y1_0 != y) & m1 & (ar < self.S)
            has_m1 = miss1.any(-1, keepdim=True)
            first_m1 = miss1.to(torch.int8).argmax(-1, keepdim=True)
            rand_g2 = torch.randint(0, self.S, first_m1.shape, device=x.device, generator=gen)
            g2 = torch.where(has_m1, first_m1, rand_g2)
            d2_tok = torch.where(has_m1, y1_jac, y0)
            d2_conf = torch.where(has_m1, conf1_jac, conf0)
            d2_state = torch.where(has_m1[..., None], st1_parent, st0_parent)
            m2 = ar > g2
        st2 = w.hollowed_states(kv, points, y, m2, pd_det, d2_tok, d2_conf, d2_state)
        nrow2 = self.mixture_nll_each(st2.flatten(1, 2), h, ids, vis, y.flatten(1)).view(y.shape)
        wr2 = unit_weights(torch.where(m2, (-nrow2).detach().exp(), torch.ones_like(nrow2)), torch.ones_like(nrow2)) * m2
        l2_term = (wr2 * nrow2).sum() / wr2.sum()

        self.logged['block loss (main infill)'] = p0_term.detach()
        self.logged['block loss (infill l1)'] = l1_term.detach()
        self.logged['block loss (jacobi l1)'] = jac_term.detach()
        self.logged['block loss (infill l2)'] = l2_term.detach()
        return loss + w_p0 * p0_term + w_l1 * l1_term + w_jac * jac_term + w_l2 * l2_term + self.further(kv, points, y, path, h, ids, vis, gen), h

    @torch.no_grad()
    def evaluate(self, x, points):
 # Evaluates the exact deployed main path of Steps.calibrated_jacobi_infill_tree (refine_main_path on y0_raw)!
        w = self.w; h, kv = w.context(x[:, :-1]); T = h.shape[1]; ids = x[:, :-1]; pos = torch.arange(T, device=x.device); ar = torch.arange(self.S + 1, device=x.device)
        nll = self.mixture_nll(h, h, ids, pos[None] <= pos[:, None], x[:, 1:]) * x[:, 1:].numel()
        y = x[:, points[:, None] + 1 + ar]; every = torch.ones_like(y, dtype=torch.bool); sp = points.repeat_interleave(self.S + 1) + 1 + ar.repeat(len(points))
        path = w.slot_states(*w.path_stack(), kv, points, w.slot_inputs(y, every), sp)
        pkeys = w.pk(h); vis = pos[None] <= points[:, None]; sv = vis.repeat_interleave(self.S + 1, 0)
        conf0_raw, y0_raw = zip(*(w.mixed_projected(path[b].flatten(0, 1), pkeys[b], ids[b], sv).max(-1) for b in range(x.shape[0])))
        conf0_raw, y0_raw = torch.stack(conf0_raw).view(y.shape), torch.stack(y0_raw).view(y.shape)
        m0 = (ar > 0).expand_as(y)
        st0_h = w.hollowed_states(kv, points, y0_raw, m0, path, y0_raw, conf0_raw, path)
        y0_h = torch.stack([w.mixed_projected(st0_h[b].flatten(0, 1), pkeys[b], ids[b], sv).argmax(-1).view(len(points), self.S + 1) for b in range(x.shape[0])])
        d = torch.where(m0, y0_h, y0_raw)
        run = agreeing(d == y)
        return torch.stack([nll, torch.tensor(float(x[:, 1:].numel()), device=x.device), run.sum(), torch.tensor(float(run.numel()), device=x.device)])


class CoupledSpeculativeInfillLoss(DeepCausalRowsLoss):
 # Strictly train-inference isomorphic objective for Steps.coupled_infill_tree (3 head passes, zero extra pass,
 # and inherits PathRowsLoss.evaluate unchanged so all validation curves share the exact same 0-head-pass yardstick):
 # Pass 1: Row 0 causally calibrates y0 (`further`), Rows 1..B infill slots > g1 with hollowed lookahead (y0, conf0, pd_det);
 # Pass 2: Causal-Jacobi sweep over imperfect Level-1 draft y1_0 -> refined y1_jac, calibrated conf1_jac, st1_parent;
 # Pass 3: Secondary hollowed infilling at slots > g2 given (y1_jac, conf1_jac, st1_parent).
    def parts(self, x, points, gen):
        w = self.w; w_l1, w_jac, w_l2 = w.M['coupled_infill_weights']
        h, kv = w.context(x[:, :-1]); T = h.shape[1]; ids = x[:, :-1]; pos = torch.arange(T, device=x.device); ar = torch.arange(self.S + 1, device=x.device)
        y = x[:, points[:, None] + 1 + ar]; vis = pos[None] <= points.repeat_interleave(self.S + 1)[:, None]; trunk = self.mixture_nll(h, h, ids, pos[None] <= pos[:, None], x[:, 1:])
        every = torch.ones_like(y, dtype=torch.bool); sp = points.repeat_interleave(self.S + 1) + 1 + ar.repeat(len(points))
        path = w.slot_states(*w.path_stack(), kv, points, w.slot_inputs(y, every), sp); npth = self.mixture_nll_each(path.flatten(1, 2), h, ids, vis, y.flatten(1)).view(y.shape)
        wp = unit_weights((-npth).detach().exp(), torch.ones_like(npth)); loss = trunk + (wp * npth).sum() / wp.sum()
        self.logged = {'block loss (marginals)': npth.mean().detach()}; self.per_slot = {'marginals': npth.detach()}
        pd_det = path.detach()
        with torch.no_grad():
            pkeys = w.pk(h.detach()); sv = (pos[None] <= points[:, None]).repeat_interleave(self.S + 1, 0)
            conf0, y0 = zip(*(w.mixed_projected(pd_det[b].flatten(0, 1), pkeys[b], ids[b], sv).max(-1) for b in range(x.shape[0])))
            conf0, y0 = torch.stack(conf0).view(y.shape), torch.stack(y0).view(y.shape)
            miss0 = (y0 != y) & (ar < self.S)
            has_m0 = miss0.any(-1, keepdim=True)
            first_m0 = miss0.to(torch.int8).argmax(-1, keepdim=True)
            rand_g1 = torch.randint(0, self.S, first_m0.shape, device=x.device, generator=gen)
            g1 = torch.where(has_m0, first_m0, rand_g1)
            m1 = ar > g1
        st1 = w.hollowed_states(kv, points, y, m1, pd_det, y0, conf0, pd_det)
        nrow1 = self.mixture_nll_each(st1.flatten(1, 2), h, ids, vis, y.flatten(1)).view(y.shape)
        wr1 = unit_weights(torch.where(m1, (-nrow1).detach().exp(), torch.ones_like(nrow1)), torch.ones_like(nrow1)) * m1
        l1_term = (wr1 * nrow1).sum() / wr1.sum()

        with torch.no_grad():
            st1_det = st1.detach()
            _, y1_raw = zip(*(w.mixed_projected(st1_det[b].flatten(0, 1), pkeys[b], ids[b], sv).max(-1) for b in range(x.shape[0])))
            y1_raw = torch.stack(y1_raw).view(y.shape)
            y1_0 = torch.where(m1, y1_raw, y)

        st1_c = w.causal_states(kv, points, y1_0, pd_det)[:, :, :-1]; S = st1_c.shape[2]
        vis_s = vis.view(len(points), -1, vis.shape[-1])[:, :S].flatten(0, 1)
        njac_s = self.mixture_nll_each(st1_c.flatten(1, 2), h, ids, vis_s, y[:, :, 1:].flatten(1)).view(y[:, :, 1:].shape)
        njac_full = torch.cat([torch.zeros_like(njac_s[:, :, :1]), njac_s], -1)
        wjac = unit_weights(torch.where(m1, (-njac_full).detach().exp(), torch.ones_like(njac_full)), torch.ones_like(njac_full)) * m1
        jac_term = (wjac * njac_full).sum() / wjac.sum()

        with torch.no_grad():
            st1_c_det = st1_c.detach()
            sv_s = (pos[None] <= points[:, None]).repeat_interleave(S, 0)
            cc1, tc1 = zip(*(w.mixed_projected(st1_c_det[b].flatten(0, 1), pkeys[b], ids[b], sv_s).max(-1) for b in range(x.shape[0])))
            cc1, tc1 = torch.stack(cc1).view(y[:, :, 1:].shape), torch.stack(tc1).view(y[:, :, 1:].shape)
            y1_jac = torch.cat([y1_0[:, :, :1], torch.where(m1[:, :, 1:], tc1, y1_0[:, :, 1:])], -1)
            conf1_jac = torch.cat([torch.ones_like(cc1[:, :, :1]), torch.where(m1[:, :, 1:], cc1, torch.ones_like(cc1))], -1)
            st1_parent = torch.cat([pd_det[:, :, :1], st1_c_det], 2)
            miss1 = (y1_0 != y) & m1 & (ar < self.S)
            has_m1 = miss1.any(-1, keepdim=True)
            first_m1 = miss1.to(torch.int8).argmax(-1, keepdim=True)
            rand_g2 = torch.randint(0, self.S, first_m1.shape, device=x.device, generator=gen)
            g2 = torch.where(has_m1, first_m1, rand_g2)
            d2_tok = torch.where(has_m1, y1_jac, y0)
            d2_conf = torch.where(has_m1, conf1_jac, conf0)
            d2_state = torch.where(has_m1[..., None], st1_parent, pd_det)
            m2 = ar > g2
        st2 = w.hollowed_states(kv, points, y, m2, pd_det, d2_tok, d2_conf, d2_state)
        nrow2 = self.mixture_nll_each(st2.flatten(1, 2), h, ids, vis, y.flatten(1)).view(y.shape)
        wr2 = unit_weights(torch.where(m2, (-nrow2).detach().exp(), torch.ones_like(nrow2)), torch.ones_like(nrow2)) * m2
        l2_term = (wr2 * nrow2).sum() / wr2.sum()

        self.logged['block loss (infill l1)'] = l1_term.detach()
        self.logged['block loss (jacobi l1)'] = jac_term.detach()
        self.logged['block loss (infill l2)'] = l2_term.detach()
        return loss + w_l1 * l1_term + w_jac * jac_term + w_l2 * l2_term + self.further(kv, points, y, path, h, ids, vis, gen), h


class EndToEndCausalRowsLoss(DeepCausalRowsLoss):
    def row_inputs(self, y, masked, path):
        return self.w.row_inputs(y, masked, path)

    def further(self, kv, points, y, path, h, ids, vis, gen):
        st = self.w.causal_states(kv, points, y, path)[:, :, :-1]; S = st.shape[2]
        nll = self.mixture_nll_each(st.flatten(1, 2), h, ids, vis.view(len(points), -1, vis.shape[-1])[:, :S].flatten(0, 1), y[:, :, 1:].flatten(1)).view(y[:, :, 1:].shape)
        self.logged['block loss (causal)'] = nll.mean().detach(); self.per_slot['causal'] = nll.detach(); return nll.mean()


class EndToEndCausalTwoSidedLoss(EndToEndCausalRowsLoss, TwoSidedRowsLoss):
    pass


class ReachCoupledCausalTwoSidedLoss(DeepCausalTwoSidedLoss):
    def parts(self, x, points, gen):
        w = self.w; h, kv = w.context(x[:, :-1]); T = h.shape[1]; ids = x[:, :-1]; pos = torch.arange(T, device=x.device); ar = torch.arange(self.S + 1, device=x.device)
        y = x[:, points[:, None] + 1 + ar]; vis = pos[None] <= points.repeat_interleave(self.S + 1)[:, None]; trunk = self.mixture_nll(h, h, ids, pos[None] <= pos[:, None], x[:, 1:])
        every = torch.ones_like(y, dtype=torch.bool); sp = points.repeat_interleave(self.S + 1) + 1 + ar.repeat(len(points))
        path = w.slot_states(*w.path_stack(), kv, points, w.slot_inputs(y, every), sp); npth = self.mixture_nll_each(path.flatten(1, 2), h, ids, vis, y.flatten(1)).view(y.shape)
        pr = (-npth).detach().exp(); wp = unit_weights(pr, torch.ones_like(npth)); loss = trunk + (wp * npth).sum() / wp.sum()
        self.logged = {'block loss (marginals)': npth.mean().detach()}; self.per_slot = {'marginals': npth.detach()}
        reach = torch.cat([torch.ones_like(pr[..., :1]), pr[..., :-1].cumprod(-1)], -1)[..., None].to(path.dtype)
        coupled = reach * path + (1.0 - reach) * path.detach()
        for masked in self.row_masks(ar, (x.shape[0], len(points), 1), gen):
            nrow = self.mixture_nll_each(w.slot_states(*w.slot_stack(), kv, points, w.row_inputs(y, masked, coupled), sp).flatten(1, 2), h, ids, vis, y.flatten(1)).view(y.shape)
            wr = unit_weights(torch.where(masked, (-nrow).detach().exp(), torch.ones_like(nrow)), torch.ones_like(nrow)) * masked
            loss = loss + (wr * nrow).sum() / wr.sum()
        st = w.causal_states(kv, points, y, coupled)[:, :, :-1]; S = st.shape[2]
        nll = self.mixture_nll_each(st.flatten(1, 2), h, ids, vis.view(len(points), -1, vis.shape[-1])[:, :S].flatten(0, 1), y[:, :, 1:].flatten(1)).view(y[:, :, 1:].shape)
        self.logged['block loss (causal)'] = nll.mean().detach(); self.per_slot['causal'] = nll.detach()
        return loss + nll.mean(), h


def anchored_layout(y, d, L, given):
 # rows laid out around their decisions: y (b, P, S + 1) the true blocks, d (b, P, D) the decision slots (increasing),
 # L the row length, given whether the span before the first decision is given (then exactly its length) rather than
 # rewritten. Spans and decisions alternate, span k holding the block slots t_k ... (its true length l_k = d_k - t_k,
 # the last up to the block's end); every rewritten span may hold up to the rest of the block (S + 1 - t_k slots, the
 # last span the rest of the row), so a decision keeps its slot whatever the spans' lengths and only the block bounds
 # them. Per row slot (b, P, L): the token (the decision's at a decision slot, the true token of a span slot within its
 # span's length), whether it is a rewritten span slot, whether it is empty (a rewritten span slot after its span's
 # tokens) and the block slot it stands for (whose path state starts it)
    b, P, S1 = y.shape; D = d.shape[-1]; dev = y.device
    t = torch.cat([torch.zeros_like(d[..., :1]), d + 1], -1); ln = torch.cat([d, torch.full_like(d[..., :1], S1)], -1) - t
    cap = S1 - t; cap[..., 0] = ln[..., 0] if given else S1; cap[..., -1] = L - cap[..., :-1].sum(-1) - D
    ends = torch.stack([cap, torch.ones_like(cap)], -1).flatten(-2)[..., :-1].cumsum(-1); l = torch.arange(L, device=dev)
    g = (ends[..., None, :] <= l[:, None]).sum(-1); o = l - torch.cat([torch.zeros_like(ends[..., :1]), ends[..., :-1]], -1).gather(-1, g)
    k = g // 2; span = (g % 2 == 0) & ~(given & (k == 0)); src = torch.where(g % 2 == 0, (t.gather(-1, k) + o).clamp(max=S1 - 1), d.gather(-1, k.clamp(max=D - 1)))
    return y.gather(-1, src), span, span & (o >= ln.gather(-1, k)), src


class AnchoredRowsLoss(DeepCausalRowsLoss):
 # AnchoredRowsDrafter: DeepCausalRowsLoss and the rewrite rows. At every point, for every
 # number of decisions D in 1 ... M['decisions']: D block slots drawn without replacement with probability proportional
 # to the path run's probability of missing them (1 - its probability of the true token), their true tokens given; the
 # spans around them laid out with the rest of the block as each one's room, the span before the first decision given
 # with its true tokens when M['prefix'] is 'given' (anchored_layout: rows of D (S + 1) slots, or D + 1 times when the
 # prefix is rewritten), every rewritten span slot masked and started from the path state of the block slot it stands
 # for. Loss of
 # every span slot: the blank gate's likelihood of its being empty or not, and for a slot holding a token, the token's
 # likelihood under the mixture
    def further(self, kv, points, y, path, h, ids, vis, gen):
        w = self.w; M = w.M; b, P, S1 = y.shape; dev = y.device; T = h.shape[1]; loss = super().further(kv, points, y, path, h, ids, vis, gen); path = path.detach()
        miss = (1 - (-self.mixture_nll_each(path.flatten(1, 2), h, ids, vis, y.flatten(1))).exp()).view(b, P, S1).float().clamp(min=torch.finfo(torch.float32).tiny)
        for D in range(1, M['decisions'] + 1):
            u = torch.rand(miss.shape, device=dev, generator=gen).clamp(min=torch.finfo(torch.float32).tiny); d = (miss.log() - (-u.log()).log()).topk(D, -1).indices.sort(-1).values   # Gumbel top-D
            given = M['prefix'] == 'given'; L = (D + (not given)) * S1; tok, span, empty, src = anchored_layout(y, d, L, given)
            sp = points.repeat_interleave(L) + 1 + torch.arange(L, device=dev).repeat(P)
            st = w.slot_states(*w.slot_stack(), kv, points, w.row_inputs(tok, span, path.gather(2, src[..., None].expand(-1, -1, -1, path.shape[-1]))), sp)
            loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(w.blank(st).squeeze(-1).float()[span], empty[span].float())
            nll = self.mixture_nll_each(st.flatten(1, 2), h, ids, torch.arange(T, device=dev)[None] <= points.repeat_interleave(L)[:, None], tok.flatten(1)).view(b, P, L)
            loss = loss + nll[span & ~empty].mean()
        return loss


class SpanLatticeLoss(DeepCausalRowsLoss):
 # The span unit of Speculative Infilling: DeepCausalRowsLoss and, at every point,
 # M['decisions'] decisions drawn without replacement with probability proportional to the path run's probability of
 # missing them; the block splits into spans at them: from the committed text's last token to the first decision,
 # between adjacent decisions, and from the last to the block's end. A span is an instance of its left end's true token
 # (the committed token for the first), M['span_tokens'] masked slots (the bound of a span's length) and its right
 # decision's true token where it fits (else an open end, masked), at the positions from its left end on, every slot
 # started from the path state of the block slot it stands for (the committed token from none) and reading the context;
 # targets the span's true tokens, then empty. Loss of every span slot as AnchoredRowsLoss: the blank gate's likelihood
 # of its being empty or not, a token's likelihood under the mixture
    def further(self, kv, points, y, path, h, ids, vis, gen):
        w = self.w; M = w.M; b, P, S1 = y.shape; dev = y.device; T = h.shape[1]; D = M['decisions']; C = M['span_tokens']; tiny = torch.finfo(torch.float32).tiny
        loss = super().further(kv, points, y, path, h, ids, vis, gen); path = path.detach()
        miss = (1 - (-self.mixture_nll_each(path.flatten(1, 2), h, ids, vis, y.flatten(1))).exp()).view(b, P, S1).float().clamp(min=tiny)
        u = torch.rand(miss.shape, device=dev, generator=gen).clamp(min=tiny); d = (miss.log() - (-u.log()).log()).topk(D, -1).indices.sort(-1).values   # Gumbel top-D
        lft = torch.cat([torch.full_like(d[..., :1], -1), d], -1); rgt = torch.cat([d, torch.full_like(d[..., :1], S1)], -1)   # (b, P, D + 1): every span's ends (-1: the committed token)
        ln = rgt - lft - 1; ar = torch.arange(C + 2, device=dev); right = (rgt < S1) & (ln <= C); N = D + 1
        blk = torch.where(ar == C + 1, torch.where(right, rgt, S1 - 1)[..., None], (lft[..., None] + ar).clamp(max=S1 - 1))   # block slot of every instance slot (-1: the committed token)
        yc = torch.cat([ids[:, points][..., None], y], -1)                                    # (b, P, 1 + S1): the committed token, then the block
        tok = yc.gather(2, (blk + 1).flatten(2)).view(b, P, N, C + 2); span = (ar >= 1) & (ar <= C); masked = span | ((ar == C + 1) & ~right[..., None]); empty = span & (ar - 1 >= ln[..., None])
        pz = torch.cat([torch.zeros_like(path[:, :, :1]), path], 2)                            # a zero state for the committed token
        I = P * N; pos = (points[None, :, None, None] + 1 + lft[..., None] + ar).view(b, I * (C + 2))
        x = w.row_inputs(tok.view(b, I, C + 2), masked.view(b, I, C + 2), pz.gather(2, (blk + 1).view(b, P, -1, 1).expand(-1, -1, -1, path.shape[-1])).view(b, I, C + 2, -1))
        st = w.slot_states(*w.slot_stack(), kv, points.repeat_interleave(N), x, pos); sp = span.expand(b, P, N, C + 2).reshape(b, I, C + 2); em = empty.reshape(b, I, C + 2)
        loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(w.blank(st).squeeze(-1).float()[sp], em[sp].float())
        nll = self.mixture_nll_each(st.flatten(1, 2), h, ids, torch.arange(T, device=dev)[None] <= points.repeat_interleave(N * (C + 2))[:, None], tok.view(b, -1)).view(b, I, C + 2)
        return loss + nll[sp & ~em].mean()



class SpanInfillLoss(DeepCausalRowsLoss):
    def span_streams(self, st, j, l, path, yc, pts, h, ids):
 # the factorized form's distributions at every span slot t = 1 ... C (b, Q n C, vocab): the forward stream's (slot t
 # after the left end), the backward stream's (the slot l + 1 - t before the right end) and the path's (block slot
 # j + t), the true tokens (b, Q n C, 1) and the slots inside the span (b, Q n C)
        b, Q, n, F, L, W = st.shape; C = L - 1; S1 = path.shape[2]; T = h.shape[1]; dev = st.device; t = torch.arange(1, C + 1, device=dev); jj, ll = j[..., 0], l[..., 0]
        bi = (C - ll - 1 + t).clamp(0, C); pk = (jj + t).clamp(0, S1 - 1)
        fs = st[:, :, :, 0, 1:]; gs = st[:, :, :, 1].gather(3, bi[..., None].expand(-1, -1, -1, -1, W)); ms = path.gather(2, pk.view(b, Q, -1, 1).expand(-1, -1, -1, W)).view(b, Q, n, C, W)
        vq = torch.arange(T, device=dev)[None] <= pts.repeat_interleave(n * C)[:, None]; lf, lg, lm = (self.mixture_logp(z.reshape(b, -1, W), h, ids, vq) for z in (fs, gs, ms))
        return lf, lg, lm, yc.gather(2, (pk + 1).view(b, Q, -1)).view(b, -1, 1), (t <= ll).reshape(b, -1)

 # Two-sided infilling of a span between two given tokens, the task on which the drafter's forms are compared (review
 # §821.140): DeepCausalRowsLoss and, at the first M['span_points'] points, M['spans'] spans each, a left end j uniform in
 # -1 ... S - 1 (-1: the committed token) and a length l uniform in 0 ... M['span_tokens'] - 1 (the right end j + l + 1
 # inside the block; the draws depend on the step only, so every form sees the same spans). M['span_form'] joint: one
 # instance, the left end, l masked slots, the right end at its position and masked padding to M['span_tokens'] + 2 slots;
 # the span loss the likelihood of its tokens. factorized: two instances, the forward stream (the left end and the
 # M['span_tokens'] slots after it masked) and the backward stream (the M['span_tokens'] slots before the right end masked,
 # the right end), each trained on its masked slots inside the block; the span loss the likelihood of its tokens under the
 # product of the two streams divided by the path's distribution, normalised over the vocabulary (the span's distribution
 # given both ends when they are independent given the span). Every slot starts from the path state of the block slot it
 # stands for (none outside the block) and reads the context; `logged` holds the span loss (and, factorized, the forward
 # stream's alone and the streams' own loss). rows: the earlier drafter's form (the block up to the left end given, the rest
 # masked, no right end), its span loss the likelihood of the span's tokens
    def further(self, kv, points, y, path, h, ids, vis, gen):
        w = self.w; M = w.M; b, P, S1 = y.shape; dev = y.device; T = h.shape[1]; C, n, Q = M['span_tokens'], M['spans'], M['span_points']; W = path.shape[-1]
        loss = super().further(kv, points, y, path, h, ids, vis, gen); path = path.detach(); qi = torch.arange(Q, device=dev) * (P // Q); pts = points[qi]   # points spread over the window
        j = torch.randint(-1, S1 - 1, (b, Q, n, 1, 1), device=dev, generator=gen); l = torch.minimum(torch.randint(0, C, (b, Q, n, 1, 1), device=dev, generator=gen), S1 - 2 - j)
        yc = torch.cat([ids[:, pts][..., None], y[:, qi]], -1); pz = torch.cat([torch.zeros_like(path[:, qi, :1]), path[:, qi]], 2)   # block index k at k + 1 (-1: the committed token, its state zero)
        def joint():
            s = torch.arange(C + 2, device=dev); k = j + s; return k, (s == 0) | (s == l + 1), (s >= 1) & (s <= l)
        def factorized():
            s = torch.arange(C + 1, device=dev); k = torch.cat([j + s, j + l + 1 - C + s], 3)                 # (b, Q, n, 2, C + 1): forward, backward
            given = torch.cat([(s == 0).expand_as(j + s), (s == C).expand_as(j + s)], 3); return k, given, ~given & (k >= 0) & (k < S1)
        def rows():
 # the earlier drafter's own form: a row of the block with every slot up to the left end given (true tokens) and every
 # later slot masked (no right end)
            s = torch.arange(S1, device=dev); k = (s + 0 * j).expand(-1, -1, -1, -1, S1); return k, s <= j, (s > j) & (s <= j + l)
        k, given, target = {'joint': joint, 'factorized': factorized, 'rows': rows}[M['span_form']]()
        F, L = k.shape[3], k.shape[4]; I = Q * n * F; given, target = given.expand_as(k), target.expand_as(k)
        tok = yc.gather(2, (k + 1).clamp(0, S1).view(b, Q, -1)).view(k.shape)
        st0 = pz.gather(2, torch.where((k >= 0) & (k < S1), k + 1, 0).view(b, Q, -1, 1).expand(-1, -1, -1, W)).view(b, I, L, W)
        pos = (pts[None, :, None, None, None] + 1 + k).clamp(min=0).view(b, I * L)
        st = w.slot_states(*w.slot_stack(), kv, pts.repeat_interleave(n * F), w.row_inputs(tok.view(b, I, L), ~given.reshape(b, I, L), st0), pos)
        nll = self.mixture_nll_each(st.flatten(1, 2), h, ids, torch.arange(T, device=dev)[None] <= pts.repeat_interleave(n * F * L)[:, None], tok.view(b, -1)).view(k.shape)
        if M['span_form'] != 'factorized':
            span = nll[target].mean(); self.logged = {'span loss': span.detach()}; return loss + span
        self.streams = self.span_streams(st.view(b, Q, n, F, L, W), j, l, path[:, qi], yc, pts, h, ids); lf, lg, lm, tgt, valid = self.streams
        r = lf + lg - lm; span = (r.logsumexp(-1) - r.gather(-1, tgt)[..., 0])[valid].mean(); one = -lf.gather(-1, tgt)[..., 0][valid].mean()
        stream = nll[target].mean(); self.logged = {'span loss': span.detach(), 'one-sided span loss': one.detach(), 'stream loss': stream.detach()}
        return loss + stream + span


class BranchStateLoss(DeepCausalRowsLoss):
 # BranchStateDrafter: DeepCausalRowsLoss and the block's negative log-likelihood under the hidden
 # Markov model (forward algorithm in log space over the S + 1 slots), at M['state_points'] points spread over the window;
 # `logged` holds, per token at those points, the model's block loss, the product of the path's distributions (the block
 # prediction of the earlier drafter) and the head's causal loss (every earlier slot of the true block given)
    def further(self, kv, points, y, path, h, ids, vis, gen):
        w = self.w; b, P, S1 = y.shape; Z, Q = w.M['states'], w.M['state_points']; T = h.shape[1]; dev = y.device; W = path.shape[-1]
        causal = super().further(kv, points, y, path, h, ids, vis, gen); qi = torch.arange(Q, device=dev) * (P // Q); pq, yq = path[:, qi], y[:, qi]
        vz = torch.arange(T, device=dev)[None] <= points[qi].repeat_interleave(Z * S1)[:, None]
        lq = -self.mixture_nll_each((pq[:, :, None] + w.states[:, None]).reshape(b, -1, W), h, ids, vz, yq[:, :, None].expand(-1, -1, Z, -1).reshape(b, -1)).view(b, Q, Z, S1)
        lA = w.transitions(pq); a = lA[:, :, 0, 0] + lq[..., 0]
        for t in range(1, S1): a = (a[..., :, None] + lA[:, :, t, 1:]).logsumexp(-2) + lq[..., t]
        block = -a.logsumexp(-1).mean() / S1
        with torch.no_grad(): marg = self.mixture_nll_each(pq.reshape(b, -1, W), h, ids, vz.view(Q, Z, S1, T)[:, 0].reshape(-1, T), yq.reshape(b, -1)).mean()
        self.logged = {'block loss (states)': block.detach(), 'block loss (marginals)': marg, 'block loss (causal)': causal.detach()}
        return causal + block
