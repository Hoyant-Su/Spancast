# Verification of a tree of drafts in one target forward inside the shared engine (vLLM 0.32, dense targets; review
# §819.13, §819.21). A request's drafts are a tree flattened in an order where every node follows its parent: TREES maps the
# engine request id to the parent of every draft (-1: the root, which is the request's last committed token). Changes to
# the engine, applied once by apply():
#   slots stay in draft order (the engine's slot mapping is computed first); afterwards the drafts' positions become the
#   root's position plus their depth (rotary positions of the tree);
#   attention: FlashAttention version 4's mask_mod, fed through the engine's prefix-range channel in every forward (a
#   persistent buffer, so the engine's captured full graphs of verification batches apply it as well): a draft sees the
#   context, the main chain up to its branch point and its own branch up to itself (two runs of slots; the drafts are laid
#   out as a main chain followed by branches, each contiguous); rows of other tokens stay causal;
#   acceptance: the target's argmax at every scheduled position; from the root, the child whose token equals its parent's
#   argmax is accepted, until none does; the last argmax is the bonus token;
#   the accepted drafts' keys and values are copied, in every layer, to the slots that follow the root in order, so the
#   engine's count of computed tokens stays valid.
# Every request with drafts is verified by this path (a chain is the tree whose parents are the drafts before them).
import sys
import numpy as np
import torch
import triton
import triton.language as tl
from vllm.v1.worker import gpu_model_runner as gmr
from vllm.v1.sample import rejection_sampler as rs
from vllm.v1.attention.backends import flash_attn as fa
from vllm.v1.outputs import SamplerOutput
from runtime import tree_host

TREES = {}       # engine request id -> its drafts' tree (tree()): parents, depths, ancestor matrix, attention bounds
SIZE = []        # the size trees are padded to (apply())


RUNS = ('low', 'high', 'mid0', 'mid1')   # every draft's ancestors as runs of slots, the columns tree_mask_mod reads: a prefix of the main chain, its own branch, and one middle run per pair
SWITCHES = 1 + (len(RUNS) - 2) // 2      # how often a path may leave a first child: one switch per run after the main chain's


def tree(parents, K):
    # a tree of drafts laid out in depth-first order (every node after its parent, a branch's own chain before the branches
    # that leave it), padded to K drafts (padding: no parent, depth 0, its own ancestor only): every draft's depth, its
    # ancestors-or-self as at most three runs of slots relative to the root's slot: a prefix of the main chain (up to `low`,
    # the root alone when 0), the part of the branch it leaves (`mid0` ... `mid1`, empty when it leaves the main chain), its
    # own branch up to itself (from `high`); and the acceptance's inputs in one array (`packed`: ancestors (K * K), depths,
    # parents, the number of drafts). Computed by runtime/tree_host (Rust)
    return tree_host.verification(list(parents), K)


def _accept(anc, dep, par, tok, top, k):
    # one request's tree acceptance at fixed shapes (K drafts, drafts beyond k given token -1, never accepted): a draft is
    # accepted when it and all its ancestors equal the target's argmax at their parents; the deepest accepted draft (the
    # first of equal depth) ends the path, its argmax is the bonus token. Returns the sampled tokens (K + 1, -1 after the
    # bonus) and, for the slots after the root at depths 1 ... K, the slot (relative to the root's) whose keys and values
    # go there: the path's draft, the slot itself after the path, the root's own slot beyond the request's k drafts
    K = tok.shape[0]; ar = torch.arange(K + 1, device=tok.device); d = ar[1:]
    ok = ~(anc & ~(tok == top[1 + par])[None]).any(1); score = torch.where(ok, dep, 0); c = score.argmax().view(1); L = score.gather(0, c)
    on = anc.index_select(0, c)[0] & ok.gather(0, c)
    bydep = torch.full((K + 1,), -1, dtype=torch.long, device=tok.device).scatter(0, torch.where(on, dep - 1, K), torch.arange(K, device=tok.device))[:K]
    path = torch.where(bydep >= 0, tok.gather(0, bydep.clamp(min=0)), -1); bonus = top.gather(0, torch.where(L > 0, c + 1, 0))
    out = torch.where(ar < L, torch.cat([path, path[-1:]]), torch.where(ar == L, bonus, -1)).to(torch.int32)
    src = torch.where(d > k, 0, torch.where(bydep >= 0, bydep + 1, d)); dst = torch.where(d > k, 0, d)
    return out, src, dst


_ACCEPT = torch.compile(_accept, fullgraph=True, dynamic=False)


@triton.jit
def _rows(ptrs, slots, buf, n, st0, st2, R: tl.constexpr, P2: tl.constexpr, BS: tl.constexpr, DT: tl.constexpr, OUT: tl.constexpr):
    # program (layer, move): the row cache[block, :, slot] of slot slots[move] in that layer's cache (dimension 0 the block,
    # 2 the slot within it, the rest one contiguous run of R values) read into buf (OUT false) or written from it (OUT true)
    l = tl.program_id(0); i = tl.program_id(1); base = tl.load(ptrs + l).to(tl.pointer_type(DT)); s = tl.load(slots + i)
    r = tl.arange(0, P2); ok = r < R; c = base + (s // BS) * st0 + (s % BS) * st2 + r; b = buf + (l * n + i) * R + r
    if OUT: tl.store(c, tl.load(b, mask=ok), mask=ok)
    else: tl.store(b, tl.load(c, mask=ok), mask=ok)


_DT = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16}


_PTRS = {}   # the device table of every cache list's layer pointers, by the list (a persistent list of one cache layout)
_BUFS = {}   # persistent staging buffer per cache group


def _move(caches, src, dst):
    # every layer's cache[block, :, slot] rows at slots src copied to slots dst, all read before any is written (a source
    # may be a later destination): two launches for all layers of the list (one cache layout, as the layers of one cache group)
    m = len(src)
    if m == 0: return
    c = caches[0]; cid = id(caches)
    if cid not in _PTRS:
        if any(x.shape != c.shape or x.stride() != c.stride() or x.dtype != c.dtype for x in caches): raise ValueError(f'layer caches of different shapes, strides or dtypes: {sorted({(tuple(x.shape), x.stride(), str(x.dtype)) for x in caches})}')
        if not c[0, :, 0].is_contiguous(): raise ValueError(f'cache rows not contiguous: {tuple(c.shape)} {c.stride()}')
        _PTRS[cid] = torch.tensor([x.data_ptr() for x in caches], dtype=torch.int64, device=src.device)
    R = c[0, :, 0].numel(); need = len(caches) * m * R
    if cid not in _BUFS or _BUFS[cid].numel() < need: _BUFS[cid] = torch.empty(need, dtype=c.dtype, device=src.device)
    buf = _BUFS[cid]
    k = dict(R=R, P2=triton.next_power_of_2(R), BS=c.shape[2], DT=_DT[c.dtype])
    for idx, out in ((src, False), (dst, True)): _rows[(len(caches), m)](_PTRS[cid], idx, buf, m, c.stride(0), c.stride(2), OUT=out, **k)


def _runner(depth=2):
    f = sys._getframe(depth)
    while not isinstance(f.f_locals.get('self'), gmr.GPUModelRunner): f = f.f_back
    return f.f_locals['self']


def _tree_rows(runner, spec, aux):
    # every scheduled token of a tree draft: its bounds (aux, absolute slots) and its position (root's plus depth);
    # spec: the scheduler's drafts of every request that has drafts scheduled (each one's tree is in TREES)
    ids = runner.input_batch.req_ids; qs = runner.query_start_loc.np; idx, pos = [], []
    for i, r in enumerate(ids):
        if r not in spec: continue   # no drafts scheduled (a prefill): no tree rows
        base = int(runner.input_batch.num_computed_tokens_cpu[i]); k = len(spec[r]); T = TREES[r]; t = int(qs[i]) + 1
        for c, f in enumerate(RUNS): aux[t:t + k, c] = np.clip(base + T[f][:k], -1, np.iinfo(np.int32).max)
        idx.append(np.arange(t, t + k)); pos.append(base + T['depth'][:k])
    return (np.concatenate(idx), np.concatenate(pos)) if idx else None


_prepare = gmr.GPUModelRunner._prepare_inputs


def _aux(runner):
    # the persistent bounds of every scheduled token (rows of other tokens: every earlier key visible, causal only), passed
    # to every forward, captured graphs included, so that a replayed full graph applies the tree mask too
    if not hasattr(runner, '_tree_aux'): runner._tree_aux = torch.full((runner.max_num_tokens, 4), np.iinfo(np.int32).max, dtype=torch.int32, device=runner.device); runner._tree_aux[:, 3] = -1
    return runner._tree_aux


def _prepare_inputs(self, scheduler_output, *a, **k):
    out = _prepare(self, scheduler_output, *a, **k); n = int(self.query_start_loc.np[self.input_batch.num_reqs])
    aux = np.full((n, 4), np.iinfo(np.int32).max, dtype=np.int32); aux[:, 3] = -1; rows = _tree_rows(self, scheduler_output.scheduled_spec_decode_tokens, aux)
    _aux(self)[:n].copy_(torch.from_numpy(aux), non_blocking=True)
    if rows is not None: self.positions[torch.from_numpy(rows[0]).to(self.device)] = torch.from_numpy(rows[1]).to(self.device, self.positions.dtype)
    return out


def _make_tree_mask_mod():
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32
    from vllm.vllm_flash_attn.cute.utils import scalar_to_ssa, ssa_to_scalar

    @cute.jit
    def tree_mask_mod(batch_idx: cute.TensorSSA, head_idx: cute.TensorSSA, q_idx: cute.TensorSSA, kv_idx: cute.TensorSSA, seqlen_info, aux_tensors):
        # per query row: keys at or below `low_end`, within `mid_start` ... `mid_end`, or at or above `high_start` (and causal)
        # are visible
        rows, cu = aux_tensors[0], aux_tensors[1]; b = batch_idx[0]
        q_local = cutlass.min(ssa_to_scalar(q_idx), seqlen_info.seqlen_q - Int32(1)); t = cutlass.max(cu[b] + q_local, Int32(0))
        low_end = scalar_to_ssa(rows[t, 0], Int32); high_start = scalar_to_ssa(rows[t, 1], Int32); mid_start = scalar_to_ssa(rows[t, 2], Int32); mid_end = scalar_to_ssa(rows[t, 3], Int32)
        q_abs = q_idx + scalar_to_ssa(seqlen_info.seqlen_k - seqlen_info.seqlen_q, Int32)
        return (kv_idx <= q_abs) & ((kv_idx <= low_end) | (kv_idx >= high_start) | ((kv_idx >= mid_start) & (kv_idx <= mid_end)))
    return tree_mask_mod


_TREE_MASK = []


def _mask_factory(*a, **k):
    if not _TREE_MASK: _TREE_MASK.append(_make_tree_mask_mod())
    return _TREE_MASK[0]


_build = fa.FlashAttentionMetadataBuilder.build


def _build_meta(self, *a, **k):
    m = _build(self, *a, **k); m.mm_prefix_query_range_tensor = _aux(_runner()); return m


def _reject(self, metadata, draft_probs, logits, sampling_metadata):
    # tree acceptance on the device (_accept, compiled at fixed shapes), then the accepted path's keys and values copied in
    # every layer to the slots after the root
    runner = _runner(); ids = runner.input_batch.req_ids; dev = logits.device; K = metadata.max_spec_len
    Kp = SIZE[0]   # the trees' padded size (the method's draft bound): one compiled shape
    top = torch.cat([logits.argmax(-1), torch.full((Kp + 1,), -1, dtype=torch.long, device=dev)])   # padded for the last request's fixed slice
    out = torch.full((len(metadata.num_draft_tokens), K + 1), -1, dtype=torch.int32, device=dev)   # -1: the engine's padding of sampled tokens
    qs = runner.query_start_loc.np; slots = runner.input_batch.block_table[0].slot_mapping.gpu; src, dst = [], []
    s = d0 = 0
    for i, (r, k) in enumerate(zip(ids, metadata.num_draft_tokens)):   # the engine's warm-up batches have no requests
        if not k: out[i, 0] = top[s]; s += 1; continue
        T = TREES[r]; tok = torch.cat([metadata.draft_token_ids[d0:d0 + k].long(), torch.full((Kp - k,), -1, dtype=torch.long, device=dev)])
        g = torch.from_numpy(T['packed']).to(dev); anc, dep, par, kk = g[:Kp * Kp].view(Kp, Kp).bool(), g[Kp * Kp:Kp * Kp + Kp], g[Kp * Kp + Kp:Kp * Kp + 2 * Kp], g[-1]
        o, a, b = _ACCEPT(anc, dep, par, tok, top[s:s + Kp + 1], kk)
        out[i] = o[:K + 1]; src.append(int(qs[i]) + a); dst.append(int(qs[i]) + b); s += k + 1; d0 += k
    if src:
        # every layer's cache: dim 0 the block, dim 1 keys or values, dim 2 the slot within it, one block size: slot s is
        # block s // block slots, offset s % block slots, the same indices in every layer
        _move(runner.kv_caches, slots[torch.cat(src)], slots[torch.cat(dst)])
    return SamplerOutput(sampled_token_ids=out, logprobs_tensors=None)


def apply(K):
    # K: the method's bound of drafts per verification, the padded size of every tree
    SIZE.append(K)
    gmr.GPUModelRunner._prepare_inputs = _prepare_inputs
    fa._make_mm_prefix_mask_mod = _mask_factory
    fa.FlashAttentionMetadataBuilder.build = _build_meta
    rs.RejectionSampler.forward = _reject
