# The drafter whose one run outputs the whole draft tree: the block drafter with the context pointer
# (model/drafter/drafter.py BlockContextDrafter) and an alternative slot. A row of the head holds the drafted path before a
# position given, at that position the alternative slot (the mask vector plus the learned alternative vector: "the token
# here is not the path's"), the later slots masked; one run of the head over every such row gives, at every position of
# the path, the best candidate other than the path's token and the continuation after it, so the tree's every fork and
# the spans after its candidates come from one run instead of one run per level.
import torch
from torch.utils.checkpoint import checkpoint
from torch.nn.attention.flex_attention import create_block_mask
from model.drafter.drafter import BlockContextDrafter, Block, rotary, rotary_grade1, FLEX


class AlternativeDrafter(BlockContextDrafter):
    def __init__(self, M, vocab):
        super().__init__(M, vocab); self.alternative = torch.nn.Parameter(torch.randn(M['width']) * M['init_std'])

    def alternative_inputs(self, tokens, masked, alt):
 # the head's inputs of block slots: the token's embedding, the mask vector while unknown, plus the alternative
 # vector at alternative slots (alt, bool like masked)
        return self.slot_inputs(tokens, masked) + alt[..., None].to(self.emb.weight.dtype) * self.alternative.to(self.emb.weight.dtype)

    def alternative_states(self, kv, points, tokens, masked, alt):
 # block_states with alternative slots: points (P,); tokens, masked, alt (batch, P, S + 1)
        S = tokens.shape[2]; pos = points.repeat_interleave(S) + 1 + torch.arange(S, device=points.device).repeat(len(points))
        return self.slot_states(*self.slot_stack(), kv, points, self.alternative_inputs(tokens, masked, alt), pos)


class FullDepthDrafter(AlternativeDrafter):
 # the alternative drafter whose slots pass through every block of the drafter: slot rows read, at every
 # block i, the context's keys and values of block i and every slot of their row, both sides, with the trunk's own
 # weights, so a span filled after given tokens gets the whole depth the trunk gives a token it predicts after the true
 # prefix (the two-block head fills determined positions right 0.92-0.94 against the trunk's 0.96, §821.63)
    def path_stack(self):
 # the blocks the block's path run passes through: every trunk block (from block 0)
        return self.blocks, self.norm, 0

    def slot_stack(self):
        return self.path_stack()

    def fork_scores(self, states, conf):
 # (..., K) the probability that each slot of a run is its first wrong one, from the run's own top probabilities conf
        return (1 - conf) * torch.cat([torch.ones_like(conf[..., :1]), conf[..., :-1].cumprod(-1)], -1)


class PathRowsDrafter(FullDepthDrafter):
 # the block's path from one run through every trunk block (the run that also writes the newly committed tokens, so the
 # commit costs no pass of its own) and the tree's rows from the two head blocks, which read the trunk's context cache
 # while filling a row after its given prefix: rows filled without the context lose to rows that read
 # it, §821.105)
    def slot_stack(self):
        return self.head, self.head_norm, self.first


class DeepRowsDrafter(PathRowsDrafter):
 # PathRowsDrafter whose head starts every row slot from the path run's final state of that slot (a linear map of it, zero
 # when training starts, added to the slot's input): a row refines the representation the trunk's whole depth gave the
 # slot, given the row's tokens, and still reads the trunk's context cache: rows filled from the deep
 # states without the context, and rows reading the context from embeddings alone, are the two parents)
    def __init__(self, M, vocab):
        super().__init__(M, vocab); self.deep_in = torch.nn.Linear(M['width'], M['width'], bias=False); torch.nn.init.zeros_(self.deep_in.weight)

    def row_inputs(self, tokens, masked, deep):
 # the head's inputs of row slots: slot_inputs plus the mapped final state of the slot in the path run (deep, normed)
        return self.slot_inputs(tokens, masked) + self.deep_in(deep)


class DeepCausalRowsDrafter(DeepRowsDrafter):
 # DeepRowsDrafter whose head also runs causally within the block: over the path given, the state at a
 # slot sees the context and the slots up to it and predicts the next slot's token, so every slot's left-only
 # distribution comes from one row instead of one row a slot
    def causal_states(self, kv, points, tokens, deep):
 # the head over the blocks' tokens (batch, P, S + 1), every slot given, causally within its block; deep the path
 # run's states (batch, P, S + 1, width). Returns the slot states (batch, P, S + 1, width)
        b, P, S = tokens.shape; n = kv[self.first][0].shape[2]; dev = points.device; pos = points.repeat_interleave(S) + 1 + torch.arange(S, device=dev).repeat(P)
        seg = torch.arange(P, device=dev).repeat_interleave(S); j = torch.arange(S, device=dev).repeat(P)
        if dev.type == 'npu':
            qi = torch.arange(P * S, device=dev)[:, None]
            ki = torch.arange(n + P * S, device=dev)[None, :]
            ks = (ki - n).clamp(min=0)
            bm = torch.where(ki < n, ki <= points[seg[qi]], (seg[ks] == seg[qi]) & (j[ks] <= j[qi]))
        else:
            def visible(bb, h, qi, ki):
                ks = (ki - n).clamp(min=0)
                return torch.where(ki < n, ki <= points[seg[qi]], (seg[ks] == seg[qi]) & (j[ks] <= j[qi]))
            bm = create_block_mask(visible, None, None, P * S, n + P * S, device=dev)
        x = self.row_inputs(tokens, torch.zeros_like(tokens, dtype=torch.bool), deep).flatten(1, 2)
        return self.head_norm(self.run_stack(self.head, self.first, x, self.dense_attend(kv, pos, bm), pos)).view(b, P, S, -1)


class HollowedSpeculativeInfillDrafter(DeepCausalRowsDrafter):
    def __init__(self, M, vocab):
        super().__init__(M, vocab)
        w = M['width']
        self.look_norm = torch.nn.RMSNorm(w, eps=M['norm_eps'])
        self.look_kv = torch.nn.Linear(w, 2 * w, bias=False)
        torch.nn.init.normal_(self.look_kv.weight[:w], std=M['init_std'])
        torch.nn.init.zeros_(self.look_kv.weight[w:])

    def lookahead_inputs(self, masked, draft_tokens, draft_conf, parent_states):
        base = self.look_norm(self.emb(draft_tokens).detach() + parent_states.detach())
        gate = (masked.to(base.dtype) * draft_conf.to(base.dtype))[..., None]
        return self.look_kv(gate * base)

    def hollowed_states(self, kv, points, tokens, masked, deep, draft_tokens, draft_conf, parent_states):
        b, P, S = tokens.shape; PS = P * S; dev = points.device
        blocks, norm, first = self.slot_stack(); n = kv[first][0].shape[2]
        pos = points.repeat_interleave(S) + 1 + torch.arange(S, device=dev).repeat(P)
        x = self.row_inputs(tokens, masked, deep).flatten(1, 2)
        if len(blocks) > 1:
            bm0 = self.slot_mask(n, points, P, S)
            x = self.run_stack(blocks[:-1], first, x, self.dense_attend(kv, pos, bm0), pos)
        j = first + len(blocks) - 1
        seg = torch.arange(P, device=dev).repeat_interleave(S)
        mf = masked.flatten(1)

        def visible(bb, h, qi, ki):
            ks1 = (ki - n).clamp(min=0, max=PS - 1)
            ks2 = (ki - n - PS).clamp(min=0, max=PS - 1)
            in_ctx = (ki < n) & (ki <= points[seg[qi]])
            in_pri = (ki >= n) & (ki < n + PS) & (seg[ks1] == seg[qi])
            in_look = (ki >= n + PS) & (seg[ks2] == seg[qi]) & (ks2 != qi) & mf[bb, qi] & mf[bb, ks2]
            return in_ctx | in_pri | in_look

        bm_last = create_block_mask(visible, b, None, PS, n + 2 * PS, device=dev)
        lkv = self.lookahead_inputs(masked, draft_tokens, draft_conf, parent_states).view(b, PS, 2, self.M['heads'], -1).permute(2, 0, 3, 1, 4)
        kl, vl = rotary(lkv[0], pos, self.M['rope_base']), lkv[1]
        vmode = int(getattr(self, 'vrope_mode', int(getattr(self, 'value_rope', False))))
        if vmode == 1:
            vl = rotary(vl, pos, self.M['rope_base'])
        elif vmode == 2:
            vl = rotary_grade1(vl, pos, self.M['rope_base'])

        def attend_last(jj, qkv):
            q, k, v = qkv.view(b, PS, 3, self.M['heads'], -1).permute(2, 0, 3, 1, 4)
            q, k = rotary(q, pos, self.M['rope_base']), rotary(k, pos, self.M['rope_base'])
            kc = torch.cat([kv[jj][0], k, kl], 2)
            vc = torch.cat([kv[jj][1], v, vl], 2)
            return FLEX(q, kc, vc, block_mask=bm_last).transpose(1, 2).reshape(b, PS, -1)

        return norm(self.block_step(blocks[-1], j, x, attend_last, pos)).view(b, P, S, -1)


class SpeculativeInfillDrafter(DeepCausalRowsDrafter):
    def __init__(self, M, vocab):
        super().__init__(M, vocab)
        self.draft_norm = torch.nn.RMSNorm(M['width'], eps=M['norm_eps'])
        self.draft_in = torch.nn.Linear(M['width'], M['width'], bias=False)
        torch.nn.init.zeros_(self.draft_in.weight)

    def infill_row_inputs(self, tokens, masked, deep, draft_tokens, draft_conf):
        base = self.row_inputs(tokens, masked, deep)
        lookahead = self.draft_in(self.draft_norm(self.emb(draft_tokens).detach()))
        gate = (masked.to(base.dtype) * draft_conf.to(base.dtype))[..., None]
        return base + gate * lookahead


    @torch.no_grad()
    def level_search(self, kv, h, x, p, L, R, ext):
 # the exact level search under the causal head in the training form over the first L levels of the
 # block after the committed tokens x[:p + 1], h the trunk's final states: level 0 from the path run's first slot,
 # then every kept prefix run through the head and extended by its ext most probable next tokens, the R most probable
 # kept; per level the kept prefixes' last tokens (L, R), their parents (L - 1, R) and log-probabilities (L, R)
        S1 = self.M['draft_capacity'] + 1; n = p + 1; dev = x.device; vis = torch.ones(1, n, dtype=torch.bool, device=dev); keys, ids = h[:n], x[:n]; ar = torch.arange(S1, device=dev); pt = torch.tensor([p], device=dev)
        deep = self.slot_states(*self.path_stack(), kv, pt, self.slot_inputs(torch.zeros(1, 1, S1, dtype=torch.long, device=dev), torch.ones(1, 1, S1, dtype=torch.bool, device=dev)), p + 1 + ar)   # (1, 1, S1, width) the path run
        lp = self.mixed(deep[0, 0, :1], keys, ids, vis).log()[0]; top = lp.topk(R); rows = top.indices[:, None]; logv = top.values; toks, pars, vals = [rows[:, 0]], [], [top.values]
        for t in range(1, L):
            tokens = torch.cat([rows, rows.new_zeros(R, S1 - t)], 1)[None]                                    # the slots after t do not reach slot t - 1 (causal)
            st = self.causal_states(kv, pt.repeat(R), tokens, deep.expand(1, R, -1, -1))[0, :, t - 1]
            cand = self.mixed(st, keys, ids, vis.expand(R, -1)).log().topk(ext, -1); best = (logv[:, None] + cand.values).flatten().topk(R); q = best.indices // ext
            tok = cand.indices.flatten()[best.indices]; rows = torch.cat([rows[q], tok[:, None]], 1); logv = best.values; toks.append(tok); pars.append(q); vals.append(logv)
        return torch.stack(toks), torch.stack(pars), torch.stack(vals)




class Recomputed:
 # a drafter whose trunk blocks and stacks of blocks reading the trunk's caches recompute their activations in the backward
 # pass (the same computation, less memory)
    def context(self, ids):
        x = self.emb(ids); pos = torch.arange(ids.shape[1], device=ids.device); kv = []
        for blk in self.blocks: x, k, v = checkpoint(blk, x, pos, use_reentrant=False); kv.append((k, v))
        return self.norm(x), kv

    def block_step(self, blk, j, x, attend, pos=None):
        return checkpoint(super().block_step, blk, j, x, attend, pos, use_reentrant=False)


class RecomputedDeepCausalRowsDrafter(Recomputed, DeepCausalRowsDrafter):
 # DeepCausalRowsDrafter recomputed: for the capacity ablations whose activations do not fit at the shared batch
    pass


class AttentionBlock(Block):
 # a block without its feed-forward half: x + o(attention)
    def __init__(self, M):
        torch.nn.Module.__init__(self); w = M['width']; self.M = M; self.n1 = torch.nn.RMSNorm(w, eps=M['norm_eps'])
        self.qkv, self.o = torch.nn.Linear(w, 3 * w, bias=False), torch.nn.Linear(w, w, bias=False)
        for m in (self.qkv, self.o): torch.nn.init.normal_(m.weight, std=M['init_std'])

    def ffn(self, x):
        return x


class AttentionOnlyHeadDrafter(DeepCausalRowsDrafter):
 # DeepCausalRowsDrafter whose head blocks are attention only (no feed-forward half): the per-level capacity ablation
 # of(whether a level needs more than reads of the context and the drafted tokens)
    def __init__(self, M, vocab):
        super().__init__(M, vocab); self.head = torch.nn.ModuleList(AttentionBlock(M) for _ in range(M['head_layers']))

class AnchoredRowsDrafter(DeepCausalRowsDrafter):
 # Speculative Infilling's rewrite: a row holds the block's decisions given and the spans before,
 # between and after them masked, every span with more slots than its estimated length; a slot is either a token or
 # empty (the blank gate), so one run of the head rewrites every span from the decisions on both sides with as many
 # tokens as they call for, while every decision keeps its slot whatever the lengths of the spans before it
    def __init__(self, M, vocab):
        super().__init__(M, vocab); self.blank = torch.nn.Linear(M['width'], 1); torch.nn.init.zeros_(self.blank.weight); torch.nn.init.zeros_(self.blank.bias)


class AnchoredFullDepthDrafter(AnchoredRowsDrafter):
 # AnchoredRowsDrafter whose rewrite rows pass through every trunk block instead of the two head blocks (review
 # §821.133): the base candidate asking whether the rewrite is held back by the head's depth (each block reads the
 # context keys and values of the same trunk block)
    def slot_stack(self):
        return self.path_stack()


class ForkDetectDrafter(FullDepthDrafter):
 # the full-depth drafter with a fork detector: one linear readout of a slot's state, the logit of the probability that
 # the trunk given the true prefix is wrong at the slot's position (algo/fork_conditioning ForkDetectLoss
    def __init__(self, M, vocab):
        super().__init__(M, vocab); self.fork_head = torch.nn.Linear(M['width'], 1)

    def fork_scores(self, states, conf):
 # the same from the detector's probabilities of a fork at each slot (states (..., K, width))
        p = torch.sigmoid(self.fork_head(states).squeeze(-1).float())
        return p * torch.cat([torch.ones_like(p[..., :1]), (1 - p[..., :-1]).cumprod(-1)], -1)


class InfillDrafter(FullDepthDrafter):
 # the native base of Speculative Infilling: the trunk reads the context and drafts the block once a step
 # (its run through every block gives each slot's deep state); a shallow stack of infilling blocks carries the candidates
 # chosen at the uncertain positions into the rest of the block: a row's input is the block's deep states plus the
 # embeddings of its given tokens, and the infilling blocks attend only within the row (both sides), never to the context
 # cache, which the deep states already hold. A row costs the infilling blocks instead of the whole trunk.
    def __init__(self, M, vocab):
        super().__init__(M, vocab); self.infill = torch.nn.ModuleList([Block(M) for _ in range(M['infill_layers'])]); self.infill_norm = torch.nn.RMSNorm(M['width'], eps=M['norm_eps'])

    def infill_states(self, deep, tokens, given):
 # deep (..., K, width) the block's deep states, tokens and given (..., K): the rows' states after the infilling blocks
        sh = tokens.shape; K = sh[-1]; x = (deep + self.emb(tokens) * given[..., None].to(deep.dtype)).reshape(-1, K, deep.shape[-1]); pos = torch.arange(K, device=x.device)
        for b in self.infill:
            q, k, v = b.attend(x, pos); x = b.out(x, torch.nn.functional.scaled_dot_product_attention(q, k, v))
        return self.infill_norm(x).view(*sh, -1)


class BranchStateDrafter(DeepCausalRowsDrafter):
 # DeepCausalRowsDrafter whose block distribution is a hidden Markov model over the block's slots: the
 # hidden state is the branch the text follows since its last decision. M['states'] state embeddings, each added to a
 # slot's path state, give the slot's distribution in that state (the readout of the trunk); the transition into a slot
 # comes from the slot's path state and the two states' embeddings (into the first slot from a start embedding). The
 # transitions start uniform; the states start apart (M['state_init_std']: from a symmetric start the states stay equal and the
 # model stays the product of the path's distributions
    def __init__(self, M, vocab):
        super().__init__(M, vocab); W = M['width']
        self.states = torch.nn.Parameter(torch.randn(M['states'], W) * M['state_init_std']); self.start = torch.nn.Parameter(torch.randn(W) * M['init_std'])
        self.trans_from = torch.nn.Linear(W, W, bias=False); self.trans_to = torch.nn.Linear(W, W, bias=False); torch.nn.init.zeros_(self.trans_from.weight)

    def transitions(self, h):
 # h (..., S, width) the slots' path states: log transition probabilities (..., S, 1 + states, states), row 0 from the
 # start (used at the first slot), row 1 + z from state z
        src = self.trans_from(torch.cat([self.start[None], self.states])); to = self.trans_to(h)[..., None, :] + self.states
        return (torch.einsum('aw,...szw->...saz', src, to) * h.shape[-1] ** -0.5).float().log_softmax(-1)
