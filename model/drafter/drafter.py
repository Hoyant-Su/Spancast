# The drafter: a decoder of our own over its own vocabulary, trained once on public text that no model
# generated, shared by every target model, which it meets only through text. Two parts:
# trunk: pre-norm blocks of causal self-attention (rotary positions) and gated feed-forward layers over the committed text;
# it runs once per verification over the newly committed tokens and its last state gives the next token;
# head: head_layers blocks that continue the text after the committed position p token by token: draft position q > p
# takes the embedding of its token through its own input map, attends to the keys and values of trunk block
# layers - head_layers + i (head block i) at positions <= p and to the head's own keys and values at draft positions
# <= q, and its state gives the token at q + 1.
# Batch-one latency is set by depth, so the knowledge sits in the trunk (run once per verification) and each drafted token
# costs only the head's depth. Readouts are tied to the embedding.
import math
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention, create_block_mask

FLEX = torch.compile(flex_attention, dynamic=False) if torch.cuda.is_available() else None
torch._dynamo.config.cache_size_limit = 64


def rotary(x, pos, base):
 # x: (batch, heads, length, head dim), pos: (length,) or (batch, length); rotation of feature pairs by position
    d = x.shape[-1]; f = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    a = (pos.to(torch.float32)[..., None] * f).unsqueeze(-3); c, s = a.cos().to(x.dtype), a.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


def rotary_grade1(x, pos, base):
 # Spin(2,0) adjoint grade-selective transport: even subalgebra [0: d//2] stays translation-invariant while odd
 # grade-1 vector subspace [d//2: d] rotates at the long-horizon frequencies [d//4: d//2]
    d = x.shape[-1]; d2 = d // 2
    f = base ** (-torch.arange(d2, d, 2, device=x.device, dtype=torch.float32) / d)
    a = (pos.to(torch.float32)[..., None] * f).unsqueeze(-3); c, s = a.cos().to(x.dtype), a.sin().to(x.dtype)
    x1, x2 = x[..., d2::2], x[..., d2 + 1::2]
    return torch.cat([x[..., :d2], torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)], -1)


class Block(torch.nn.Module):
    def __init__(self, M):
        super().__init__(); w = M['width']; self.M = M
        self.n1, self.n2 = torch.nn.RMSNorm(w, eps=M['norm_eps']), torch.nn.RMSNorm(w, eps=M['norm_eps'])
        self.qkv, self.o = torch.nn.Linear(w, 3 * w, bias=False), torch.nn.Linear(w, w, bias=False)
        self.gate, self.up, self.down = torch.nn.Linear(w, M['ffn'], bias=False), torch.nn.Linear(w, M['ffn'], bias=False), torch.nn.Linear(M['ffn'], w, bias=False)

    def attend(self, x, pos):
        b, n, w = x.shape; h = self.M['heads']
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, h, w // h).permute(2, 0, 3, 1, 4)
        return rotary(q, pos, self.M['rope_base']), rotary(k, pos, self.M['rope_base']), v

    def out(self, x, a):
        b, n, w = x.shape; return self.ffn(x + self.o(a.transpose(1, 2).reshape(b, n, w)))

    def ffn(self, x):
 # the feed-forward half after the attention's residual
        y = self.n2(x); return x + self.down(F.silu(self.gate(y)) * self.up(y))

    def forward(self, x, pos):
 # causal pass; its keys and values are returned for the positions that read them
        q, k, v = self.attend(x, pos)
        return self.out(x, F.scaled_dot_product_attention(q, k, v, is_causal=True)), k, v

    def query_blocks(self, x, pos, kc, vc, block_mask):
 # positions x reading the keys and values kc, vc and their own, under a block-sparse mask (flex attention)
        q, k, v = self.attend(x, pos)
        return self.out(x, FLEX(q, torch.cat([kc, k], 2), torch.cat([vc, v], 2), block_mask=block_mask))


class Drafter(torch.nn.Module):
    def __init__(self, M, vocab):
        super().__init__(); w = M['width']; self.M = M; self.emb = torch.nn.Embedding(vocab, w)
        self.blocks = torch.nn.ModuleList(Block(M) for _ in range(M['layers'])); self.norm = torch.nn.RMSNorm(w, eps=M['norm_eps'])
        self.head_in = torch.nn.Sequential(torch.nn.RMSNorm(w, eps=M['norm_eps']), torch.nn.Linear(w, w, bias=False))
        self.head = torch.nn.ModuleList(Block(M) for _ in range(M['head_layers'])); self.head_norm = torch.nn.RMSNorm(w, eps=M['norm_eps'])
        self.first = M['layers'] - M['head_layers']   # trunk block read by head block 0
        for m in self.modules():
            if isinstance(m, (torch.nn.Linear, torch.nn.Embedding)): torch.nn.init.normal_(m.weight, std=M['init_std'])

    context_pointer = False   # whether next tokens mix in the pointer into the committed context (ContextDrafter)
    block_head = False   # whether the head drafts a block in any order (BlockDrafter) rather than a chain

    def context(self, ids):
 # trunk states of the text (final norm applied) and the keys and values of every trunk block
        x = self.emb(ids); pos = torch.arange(ids.shape[1], device=ids.device); kv = []
        for blk in self.blocks: x, k, v = blk(x, pos); kv.append((k, v))
        return self.norm(x), kv

    def drafts(self, kv, points, tokens):
 # training form of the head. points: (P,) sorted committed positions p; tokens: (batch, P, S) the tokens at
 # p + 1 ... p + S. Returns (batch, P, S, width): the head state at p + 1 + j, which predicts the token at p + 2 + j.
        b, P, S = tokens.shape; n = kv[self.first][0].shape[2]; dev = points.device
        j = torch.arange(S, device=dev).repeat(P); seg = torch.arange(P, device=dev).repeat_interleave(S); pos = points[seg] + 1 + j

        def visible(bb, h, qi, ki):
            ks = (ki - n).clamp(min=0)
            return torch.where(ki < n, ki <= points[seg[qi]], (seg[ks] == seg[qi]) & (j[ks] <= j[qi]))
        bm = create_block_mask(visible, None, None, P * S, n + P * S, device=dev)
        x = self.head_in(self.emb(tokens.flatten(1)))
        for i, blk in enumerate(self.head): k, v = kv[self.first + i]; x = blk.query_blocks(x, pos, k, v, bm)
        return self.head_norm(x).view(b, P, S, -1)

    def slot_stack(self):
 # the blocks drafted positions pass through, their final norm and the trunk block their block 0 reads: the head
        return self.head, self.head_norm, self.first

    def vocab_queries(self, q):
 # the queries of the vocabulary readout and their log weights (modes, ...): one mode, weight 1
        return q[None], q.new_zeros(1, *q.shape[:-1], dtype=torch.float32)

    def readout(self, x):
        return x @ self.emb.weight.T

    def dist(self, q, h, ids, visible):
 # next-token distributions (Q, vocab) of predicting states q (Q, width) of one sequence (h its trunk states, ids its
 # tokens, visible (Q, n) the positions each may point to): the vocabulary readout (ContextDrafter: the mixture)
        return self.readout(q).float().softmax(-1)

    @torch.no_grad()
    def drafted(self, ids, h, kv, points, passes):
 # inference form (ids: (n,) the context's tokens, h and kv its trunk states of one sequence): the drafts of
 # draft_capacity tokens at p + 1 ... after every point p (P,): the trunk's token at
 # p + 1, then `passes` parallel passes of the head over all positions, each fed the previous pass's tokens (after
 # draft_capacity - 1 passes the head's greedy chain)
        S = self.M['draft_capacity']; y0 = self.readout(h[0, points]).argmax(-1); y = torch.zeros(len(points), S, dtype=torch.long, device=points.device); y[:, 0] = y0
        for _ in range(passes): y = torch.cat([y0[:, None], self.readout(self.drafts(kv, points, y[None])[0]).argmax(-1)[:, :-1]], 1)
        return y


class ContextDrafter(Drafter):
 # The drafter whose next-token distribution mixes two sources: the readout over its vocabulary, and a
 # distribution over the tokens of the committed text (positions j <= p of the context, the token x_j taken as the next
 # token with the weight of a single-head attention from the predicting state to the trunk's final states at j). A gate
 # read from the predicting state mixes them: P(v) = g P_context(v) + (1 - g) P_vocabulary(v). Trunk positions and head
 # positions use the same pointer and gate; the head points into the committed context only.
    context_pointer = True

    def __init__(self, M, vocab):
        super().__init__(M, vocab); w = M['width']
        self.pq, self.pk = torch.nn.Linear(w, w, bias=False), torch.nn.Linear(w, w, bias=False); self.gate = torch.nn.Linear(w, 1, bias=False)
        for m in (self.pq, self.pk, self.gate): torch.nn.init.normal_(m.weight, std=M['init_std'])

    def pointer(self, q, keys, visible):
 # q: (b, Q, width) predicting states; keys: (b, n, width) trunk final states; visible: (Q, n) bool. Returns the
 # pointer's log-weights over the n positions (b, Q, n) and the log-gate pair (log g, log (1 - g)), each (b, Q)
        s = (self.pq(q) @ self.pk(keys).transpose(1, 2)).float() * q.shape[-1] ** -0.5
        g = self.gate(q).squeeze(-1).float()
        return s.masked_fill(~visible, float('-inf')).log_softmax(-1), (F.logsigmoid(g), F.logsigmoid(-g))

    def dist(self, q, h, ids, visible):
        return self.mixed(q, h, ids, visible)

    @torch.no_grad()
    def mixed(self, h, keys, ids, visible):
 # the mixture's distribution (Q, vocab) for predicting states h (Q, width) of one sequence: ids (n,) the context's
 # tokens, keys (n, width) its trunk final states
        return self.mixed_projected(h, self.pk(keys), ids, visible)

    @torch.no_grad()
    def mixed_projected(self, h, pkeys, ids, visible):
        s = (self.pq(h) @ pkeys.T).float() * h.shape[-1] ** -0.5
        g = torch.sigmoid(self.gate(h).float())
        p = s.masked_fill(~visible, float('-inf')).softmax(-1) * g
        out = self.readout(h).float().softmax(-1) * (1.0 - g)
        return out.scatter_add_(1, ids[None].expand(h.shape[0], -1), p)

    @torch.no_grad()
    def drafted(self, ids, h, kv, points, passes):
 # as the chain head's drafting, every token taken from the mixture: the first from the trunk's state at p, the head's
 # from its states, both pointing into positions <= p
        S = self.M['draft_capacity']; n = ids.shape[0]; dev = points.device; P = len(points)
        vis = torch.arange(n, device=dev)[None] <= points[:, None]
        y0 = self.mixed(h[0, points], h[0], ids, vis).argmax(-1); y = torch.zeros(P, S, dtype=torch.long, device=dev); y[:, 0] = y0
        for _ in range(passes):
            d = self.drafts(kv, points, y[None])[0]
            nxt = self.mixed(d.flatten(0, 1), h[0], ids, vis.repeat_interleave(S, 0)).argmax(-1).view(P, S)
            y = torch.cat([y0[:, None], nxt[:, :-1]], 1)
        return y


class BlockDrafter(Drafter):
 # The drafter whose head drafts the block after a committed position p as a whole, in any order. Like the chain head,
 # it is given the token at p + 1 (in drafting the trunk's token) and drafts the draft_capacity tokens after it: block slot
 # j = 0 ... draft_capacity holds the token at p + 1 + j, its input is that token's embedding or, while the token is
 # unknown, a learned mask vector; every slot attends to the trunk's keys and values at positions <= p (head block i reads
 # trunk block first + i) and to every slot of its block, both sides, and its state gives the token of its own position.
 # Drafting starts with every slot after the first masked and each pass fixes the most confident unknown slots, so tokens
 # determined by what follows them are fixed before the uncertain ones and the uncertain ones are chosen with both sides
 # known.
    block_head = True

    def __init__(self, M, vocab):
        super().__init__(M, vocab); self.mask = torch.nn.Parameter(torch.randn(M['width']) * M['init_std'])

    def slot_inputs(self, tokens, masked):
 # the head's inputs of block slots (rows first): the token's embedding, or the mask vector while it is unknown
        return self.head_in(torch.where(masked[..., None], self.mask.to(self.emb.weight.dtype), self.emb(tokens)))

    def block_states(self, kv, points, tokens, masked):
 # points: (P,); tokens, masked: (batch, P, S + 1). Returns the slot states (batch, P, S + 1, width)
        S = tokens.shape[2]; pos = points.repeat_interleave(S) + 1 + torch.arange(S, device=points.device).repeat(len(points))
        return self.slot_states(*self.slot_stack(), kv, points, self.slot_inputs(tokens, masked), pos)

    def slot_mask(self, n, points, P, S):
 # the block-sparse mask of P blocks of S slots after the n cached positions: a slot sees positions <= its point and
 # every slot of its own block, both sides
        seg = torch.arange(P, device=points.device).repeat_interleave(S)
        if points.device.type == 'npu':
            qi = torch.arange(P * S, device=points.device)[:, None]
            ki = torch.arange(n + P * S, device=points.device)[None, :]
            ks = (ki - n).clamp(min=0)
            return torch.where(ki < n, ki <= points[seg[qi]], seg[ks] == seg[qi])

        def visible(bb, h, qi, ki):
            ks = (ki - n).clamp(min=0)
            return torch.where(ki < n, ki <= points[seg[qi]], seg[ks] == seg[qi])
        return create_block_mask(visible, None, None, P * S, n + P * S, device=points.device)

    def slot_states(self, blocks, norm, first, kv, points, x, pos):
 # the slot states of a stack of blocks whose block i reads trunk block first + i at positions <= p and every slot of
 # its own block, both sides; x (b, P, S, width) the slot inputs, pos (P S) or (b, P S) their positions
        b, P, S = x.shape[:3]; bm = self.slot_mask(kv[first][0].shape[2], points, P, S)
        return norm(self.run_stack(blocks, first, x.flatten(1, 2), self.dense_attend(kv, pos, bm), pos)).view(b, P, S, -1)

    def run_stack(self, blocks, first, x, attend, pos=None):
 # the composition of a stack of blocks, shared by training and the engine: x (..., width) through the blocks in
 # sequence, block i reading trunk block first + i through attend(first + i, qkv) (qkv: the block's projection of its
 # normed input, (..., 3 width); returns the attention output (..., width)): training attends to the trunk's dense
 # keys under a block mask (dense_attend), the engine to its paged cache (algo/shared_drafter/step.py)
        for i, blk in enumerate(blocks): x = self.block_step(blk, first + i, x, attend, pos)
        return x

    def block_step(self, blk, j, x, attend, pos=None):
 # one block: attention through attend (reading trunk block j), then the feed-forward half
        return blk.ffn(x + blk.o(attend(j, blk.qkv(blk.n1(x)))))

    def dense_attend(self, kv, pos, bm):
 # training's attention of rows (b, n, 3 width) to trunk block j's keys and values kv[j] and their own, under the
 # block mask bm (flex attention on CUDA; exact bool-mask SDPA on Ascend NPU), rotated at positions pos
        def attend(j, qkv):
            b, n, w3 = qkv.shape; q, k, v = qkv.view(b, n, 3, self.M['heads'], -1).permute(2, 0, 3, 1, 4); q, k = rotary(q, pos, self.M['rope_base']), rotary(k, pos, self.M['rope_base'])
            k_all, v_all = torch.cat([kv[j][0], k], 2), torch.cat([kv[j][1], v], 2)
            if q.device.type == 'npu':
                o = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=bm)
            else:
                o = FLEX(q, k_all, v_all, block_mask=bm)
            return o.transpose(1, 2).reshape(b, n, w3 // 3)
        return attend

    @torch.no_grad()
    def block_draft(self, ids, h, kv, points, passes):
 # for b sequences (ids (b, n), h (b, n, width), kv of b): the trunk's token at p + 1, then `passes` passes over the
 # masked slots after it; after pass t, ceil(S (t + 1) / passes) of the S = draft_capacity slots are fixed, each
 # pass fixing the unknown slots of highest probability. Returns the blocks (b, P, S + 1) and the pass that fixed
 # each slot (b, P, S + 1; the first slot -1)
        S = self.M['draft_capacity']; P = len(points); dev = points.device; B, n = ids.shape; vis = torch.arange(n, device=dev)[None] <= points[:, None]; sv = vis.repeat_interleave(S + 1, 0)
        y = torch.zeros(B, P, S + 1, dtype=torch.long, device=dev); y[..., 0] = torch.stack([self.dist(h[i, points], h[i], ids[i], vis).argmax(-1) for i in range(B)])
        masked = torch.ones(B, P, S + 1, dtype=torch.bool, device=dev); masked[..., 0] = False; order = torch.full((B, P, S + 1), -1, dtype=torch.long, device=dev)
        for t in range(passes):
            st = self.block_states(kv, points, y, masked); pr = [self.dist(st[i].flatten(0, 1), h[i], ids[i], sv).max(-1) for i in range(B)]
            pv, pi = torch.stack([r.values for r in pr]).view(B, P, S + 1), torch.stack([r.indices for r in pr]).view(B, P, S + 1); k = -(-S * (t + 1) // passes) - (S - int(masked[0, 0].sum()))
            fix = torch.zeros_like(masked).scatter_(2, pv.masked_fill(~masked, -1.0).topk(k, -1).indices, True) & masked
            y = torch.where(fix, pi, y); masked = masked & ~fix; order = torch.where(fix, t, order)
        return y, order

    @torch.no_grad()
    def drafted(self, ids, h, kv, points, passes, full=False):
 # the block of block_draft: its first S tokens (as the chain head's drafts), or all S + 1 (full)
        y = self.block_draft(ids[None], h, kv, points, passes)[0][0]
        return y if full else y[:, :self.M['draft_capacity']]

    @torch.no_grad()
    def drafted_tree(self, ids, h, kv, points, passes, branches):
 # the block of block_draft and `branches` branches from it, chosen by expected accepted length:
 # verification accepts a node only if every token before it on its path is right, so a node's worth is its path
 # probability. Every slot's left-only distribution (the slot and every later slot masked: the slot sees only the
 # text before it; the first slot's is the trunk's) gives each block token's left-to-right
 # probability and each slot's prefix probability (the product over the slots before it); the branches are the
 # (slot, token other than the block's own) pairs of highest prefix probability times the token's probability,
 # several at one slot when it pays, and one more pass with the later slots masked fills each branch again.
 # Returns the paths (P, 1 + branches, S + 1): the block itself first, then each branch (equal to the block before its slot)
        S = self.M['draft_capacity']; P = len(points); dev = points.device; n = ids.shape[0]; ar = torch.arange(S + 1, device=dev)
        y = self.block_draft(ids[None], h, kv, points, passes)[0][0]; vis = torch.arange(n, device=dev)[None] <= points[:, None]
        kvl = [(k.expand(S, -1, -1, -1), v.expand(S, -1, -1, -1)) for k, v in kv]; lm = ar[None] > ar[:S, None]   # row r: slots r + 1 ... masked
        st = self.block_states(kvl, points, y[None].expand(S, P, S + 1), lm[:, None].expand(S, P, S + 1)).transpose(0, 1)   # (P, S, S + 1, width)
        q = self.dist(st[:, ar[:S], ar[:S] + 1].flatten(0, 1), h[0], ids, vis.repeat_interleave(S, 0)).view(P, S, -1)
        q = torch.cat([self.dist(h[0, points], h[0], ids, vis)[:, None], q], 1)   # (P, S + 1, vocab): every slot's left-only distribution (the first slot's the trunk's)
        own = q.gather(2, y[..., None])[..., 0]; pre = torch.cat([torch.ones_like(own[:, :1]), own.cumprod(1)[:, :-1]], 1)
        top = q.scatter(2, y[..., None], 0.0).topk(branches, -1); pick = (pre[..., None] * top.values).flatten(1).topk(branches, -1).indices
        at = pick // branches; alt = top.indices.flatten(1).gather(1, pick)
        kvb = [(k.expand(branches, -1, -1, -1), v.expand(branches, -1, -1, -1)) for k, v in kv]
        rows = y[:, None].expand(P, branches, S + 1).clone(); rows.scatter_(2, at[..., None], alt[..., None]); masked = ar[None, None] > at[..., None]
        st = self.block_states(kvb, points, rows.transpose(0, 1), masked.transpose(0, 1)).transpose(0, 1)
        fill = self.dist(st.flatten(0, 2), h[0], ids, vis.repeat_interleave(branches * (S + 1), 0)).argmax(-1).view(P, branches, S + 1)
        return torch.cat([y[:, None], torch.where(masked, fill, rows)], 1)


class BlockContextDrafter(ContextDrafter, BlockDrafter):
 # Drafting in any order with both next-token sources: the block head of BlockDrafter, every slot's
 # distribution (and the trunk's first token) the mixture of ContextDrafter, the vocabulary readout and the pointer into
 # the committed context at positions <= p (BlockDrafter's drafting, its distributions ContextDrafter.dist).
    drafted = BlockDrafter.drafted
