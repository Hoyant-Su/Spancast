import os
# Text-space cross-vocabulary drafter wrapper: maintains the drafter's prefix KV/state cache in its own
# vocabulary, re-encodes only the trailing resplit_tokens boundary on commit via the Rust host bridge
# (runtime/tree_host Bridge.commit), replays captured CUDA graphs for prefix commitment and parallel
# tree drafting, and maps candidate paths into the target model's vocabulary.
# drafter tokens is drafted in one captured graph (one host read per draft); the chain's text after the sequence's text is
# encoded in the target's vocabulary. Each draft's passes start from the previous draft's tokens shifted to the new position.
# draft_tokens and head_passes are given per target model (the draft length worth drafting follows the target's
# verification cost). Settings: the `method` section of an algorithm config (model, save, steps (the class of the
# captured steps, module.Class), device, dtype, draft_tokens, head_passes, cache_tokens, block_tokens, chunk_tokens,
# resplit_tokens, pointer_spans). Every captured step exists
# once per pointer span (the committed positions the context pointer reads); a step runs with the least span holding the
# committed text.
import importlib
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoTokenizer
from infra import config
from algo.registry import ARCHITECTURES
from runtime import tree_host, tree_verify


def byte_alphabet():
    # the alphabet of byte-level BPE (the printable characters standing for the 256 bytes): character -> byte
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


torch.set_float32_matmul_precision('high')
VALUE_FORMS = ('spancast_parallel_tree',)   # Steps whose outputs are paths, reach probabilities and first own slots


def _strip_bos_dummy_prefix(tok_json: str) -> str:
    """Disable BOS-only Metaspace dummy-prefix insertion/stripping for mid-sequence bridge encoding/decoding."""
    import json
    j = json.loads(tok_json)
    changed = False
    pt = j.get('pre_tokenizer')
    pts = pt.get('pretokenizers', []) if isinstance(pt, dict) and pt.get('type') == 'Sequence' else ([pt] if isinstance(pt, dict) else [])
    for sub in pts:
        if isinstance(sub, dict) and sub.get('type') == 'Metaspace' and sub.get('prepend_scheme', 'always') != 'never':
            sub['prepend_scheme'] = 'never'
            changed = True
    if changed:
        dec = j.get('decoder')
        if isinstance(dec, dict) and dec.get('type') == 'Sequence':
            dec['decoders'] = [d for d in dec.get('decoders', []) if not (isinstance(d, dict) and d.get('type') == 'Strip' and d.get('content') == ' ' and d.get('start') == 1 and d.get('stop') == 0)]
        elif isinstance(dec, dict) and dec.get('type') == 'Metaspace' and dec.get('prepend_scheme', 'always') != 'never':
            dec['prepend_scheme'] = 'never'
        return json.dumps(j)
    return tok_json


def _target_tokenizer_json(tt) -> str:
    if hasattr(tt, 'backend_tokenizer'):
        return _strip_bos_dummy_prefix(tt.backend_tokenizer.to_str())
    from collections import Counter
    from tokenizers import AddedToken, Regex, decoders, normalizers, pre_tokenizers
    from tokenizers.models import BPE
    from transformers.convert_slow_tokenizer import import_protobuf
    pb2 = import_protobuf()
    proto = pb2.ModelProto()
    with open(tt.vocab_file, 'rb') as f:
        proto.ParseFromString(f.read())
    vocab = {p.piece: i for i, p in enumerate(proto.pieces)}
    types = Counter(p.type for p in proto.pieces)
    merge_types = {1} if types.get(1, 0) > 100 else {1, 4}
    raw_merges = [
        (p.score, (p.piece[:i], p.piece[i:]))
        for p in proto.pieces if p.type in merge_types and len(p.piece) >= 2
        for i in range(1, len(p.piece)) if p.piece[:i] in vocab and p.piece[i:] in vocab
    ]
    raw_merges.sort(key=lambda x: (-x[0], vocab[x[1][0]], vocab[x[1][1]]))
    seen, merges = set(), []
    for _, pair in raw_merges:
        if pair not in seen:
            seen.add(pair)
            merges.append(pair)
    tok = Tokenizer(BPE(
        vocab, merges, unk_token=proto.trainer_spec.unk_piece, fuse_unk=True,
        byte_fallback=proto.trainer_spec.byte_fallback, dropout=None,
    ))
    added = {i: AddedToken(p.piece, normalized=False, special=(p.type == 3))
             for i, p in enumerate(proto.pieces) if p.type == 3 or (p.type == 4 and 4 not in merge_types)}
    for piece, idx in tt.added_tokens_encoder.items():
        if idx not in added:
            added[idx] = AddedToken(piece, normalized=False, special=(piece in tt.all_special_tokens))
    base_n = len(proto.pieces)
    tok.add_tokens([added[i] for i in sorted(added) if i < base_n])
    for i in range(base_n, max(added) + 1 if added else base_n):
        if i in added:
            tok.add_tokens([added[i]])
    norms = []
    if proto.normalizer_spec.precompiled_charsmap:
        norms.append(normalizers.Precompiled(proto.normalizer_spec.precompiled_charsmap))
    if proto.normalizer_spec.remove_extra_whitespaces:
        norms.append(normalizers.Replace(Regex(' {2,}'), ' '))
    if norms:
        tok.normalizer = normalizers.Sequence(norms)
    pts = ([tt.pre_tokenizer] if getattr(tt, 'pre_tokenizer', None) is not None else []) + [
        pre_tokenizers.Metaspace(replacement='▁', prepend_scheme='never', split=False)
    ]
    tok.pre_tokenizer = pre_tokenizers.Sequence(pts) if len(pts) > 1 else pts[0]
    decs = [decoders.Replace('▁', ' ')]
    if proto.trainer_spec.byte_fallback:
        decs.append(decoders.ByteFallback())
    decs.append(decoders.Fuse())
    tok.decoder = decoders.Sequence(decs)
    return tok.to_str()


class TextChain:
    def __init__(self, P, target_tokenizer, target='default'):
        resolve_val = lambda v: v[target] if isinstance(v, dict) and target in v else (v['default'] if isinstance(v, dict) and 'default' in v else (next(iter(v.values())) if isinstance(v, dict) else v))
        self.P = P | {k: resolve_val(P[k]) for k in ('draft_tokens', 'head_passes')}; M = config.read(f"config/drafter/{P['model']}.yaml"); dt = getattr(torch, P['dtype']); dev = P['device']; self.dt = Tokenizer.from_file(os.environ.get('SPANCAST_TOKENIZER') or M['tokenizer'])
        ub = byte_alphabet(); self.tb = [bytes(ub[c] for c in self.dt.id_to_token(i)) for i in range(self.dt.get_vocab_size())] + [b'']   # every drafter token's bytes (a path's text is their concatenation), then the empty token's (the vocabulary size) none
        self.w = ARCHITECTURES[M['architecture']](M, self.dt.get_vocab_size())
        self.w.load_state_dict(torch.load(config.resolve_drafter_save(P['save']), map_location='cpu', weights_only=False)['model'])
        self.w = self.w.to(dev, dt).eval(); mod, cls = P['steps'].rsplit('.', 1); self.s = getattr(importlib.import_module(mod), cls)(self.w, P['cache_tokens'], P['block_tokens'], dt); self.tt = AutoTokenizer.from_pretrained(target_tokenizer, trust_remote_code=True)
        self._tt_str, self._dt_str = _target_tokenizer_json(self.tt), self.dt.to_str()
        self.bridge = tree_host.Bridge(self.tb, self._tt_str, self._dt_str, config.experiment()['host_bridge']['threads'])   # the drafter's bytes, both tokenizers and the committed state, on the host side in Rust
        torch._dynamo.config.cache_size_limit = (len(P['chunk_tokens']) + 2) * len(P['pointer_spans'])
        self.graphs = {}; self.last = 0; self.pinned = {}; self._staged_ev = {}
        self._max_e = max(P['chunk_tokens'])
        self._dev_args = torch.zeros(self._max_e + 2, dtype=torch.long, device=dev)
        self._host_ring = torch.zeros((32, self._max_e + 2), dtype=torch.long, pin_memory=True)
        self._host_ring_np = self._host_ring.numpy()
        self._ring_i = 0
        self.n = self._dev_args[0]; self.m = self._dev_args[1]
        self.buf = {e: self._dev_args[2:2 + e] for e in P['chunk_tokens']}; self.g0 = torch.zeros(1, dtype=torch.long, device=dev)
        self._sorted_buf = sorted(self.buf)
        self.guess = torch.zeros(self.P['draft_tokens'] - 1, dtype=torch.long, device=dev); self.prev = (0, np.zeros(self.P['draft_tokens'], dtype=np.int64))
        D = self.s.block_passes if self.w.block_head else self.s.passes   # the head's drafting step (block or chain head)
        self.ext = torch.compile(self.s.extend, fullgraph=True); self.ch = torch.compile(lambda n, g, y: D(n, g, y, self.P['head_passes']), fullgraph=True)

    @torch.no_grad()
    def capture(self):
        side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream()); pool = torch.cuda.graph_pool_handle(); self.pool = pool; self.graphs = {}; self.m.fill_(1)
        for sp in self.P['pointer_spans']:
            self.s.span = sp
            with torch.cuda.stream(side):
                for e in self.buf:
                    for _ in range(3): self.ext(self.n, self.buf[e], self.m)
                for _ in range(3): self.ch(self.n, self.g0, self.guess)
            torch.cuda.current_stream().wait_stream(side)
            for e in self.buf:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool): out = self.ext(self.n, self.buf[e], self.m)
                self.graphs[e, sp] = (g, out)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool): out = self.ch(self.n, self.g0, self.guess)
            self.graphs['chain', sp] = (g, out)

    def reset(self):
        self.bridge.reset()
        self.last = 0
        self.prev = (0, np.zeros(self.P['draft_tokens'], dtype=np.int64))

    def span(self, n):
        # the least pointer span holding n committed positions
        return next(sp for sp in self.P['pointer_spans'] if sp >= n)

    def _stage_args(self, n_val: int, tok_slice):
        k = len(tok_slice)
        r = self._ring_i & 31
        self._ring_i += 1
        h_np = self._host_ring_np[r]
        h_np[0] = n_val
        h_np[1] = k
        h_np[2:2 + k] = tok_slice
        self._dev_args[:2 + k].copy_(self._host_ring[r, :2 + k], non_blocking=True)

    def step(self, n, tokens):
        # known tokens after n cached ones; the trunk's next token stays on the device (g0)
        e = next(e for e in self._sorted_buf if len(tokens) <= e)
        if (e, self.P['pointer_spans'][0]) not in self.graphs: self.capture()
        self._stage_args(n, tokens)
        g, out = self.graphs[e, self.span(n + len(tokens))]; g.replay(); self.g0.copy_(out[:1])

    @torch.no_grad()
    def commit(self, target_ids):
        # the drafter's cache brought to the committed text of target_ids (runtime/tree_host Bridge.commit); returns the
        # number of the drafter's committed tokens
        h, c, new = self.bridge.commit(np.asarray(target_ids, dtype=np.int64), self.P['resplit_tokens']); E = max(self.buf)
        for o in range(c, h, E): self.step(o, new[o - c:o - c + E])
        self.last = int(new[-1]); return h

    @torch.no_grad()
    def draft(self, target_ids, K):
        # at most K target tokens after the target sequence target_ids
        if ('chain', self.P['pointer_spans'][0]) not in self.graphs: self.capture()
        h = self.commit(target_ids)
        pn, pv = self.prev; sh = h - pn; y = np.zeros(len(pv) - 1, dtype=np.int64); r = pv[sh + 1:] if 0 <= sh < len(pv) - 1 else pv[:0]; y[:len(r)] = r
        self.guess.copy_(torch.from_numpy(y)); self.n.fill_(h); g, outs = self.graphs['chain', self.span(h)]; out, alt, conf = outs[:3]; g.replay(); chain = out.cpu().numpy(); self.prev = (h, chain)
        self.alt, self.conf = alt.cpu().numpy(), conf.cpu().numpy()   # per drafter position after the first
        return self.target(chain.tolist())[:K]

    def target(self, chain):
        # the target's tokens of the text a drafter chain adds after the committed text
        full = self.dt.decode([self.last, *chain]); head = self.dt.decode([self.last])
        return self.tt(full[len(head):], add_special_tokens=False)['input_ids']

    @torch.no_grad()
    def captured(self, step, branches):
        # the last chunk of committed tokens and the step Steps.<step> after them in one graph (Steps.commit_then: arguments n,
        # ids, m, guess, head passes, branches), captured once for every chunk size and span before the step's first use
        if (step, max(self.buf), self.P['pointer_spans'][0]) in self.graphs: return
        if not hasattr(self, 'pool'): self.pool = torch.cuda.graph_pool_handle()
        self.m.fill_(1)
        if step not in self.s.COMMITTING and ('chain', self.P['pointer_spans'][0]) not in self.graphs: self.capture()
        f = torch.compile(lambda n, ids, m, y: self.s.commit_then(step, n, ids, m, y, self.P['head_passes'], branches), fullgraph=True, dynamic=False)   # one static graph a chunk size
        ext = torch.compile(self.s.extend, fullgraph=True, dynamic=False)
        if step in self.s.LAGGED: self.commit_trunk = torch.compile(self.s.commit_trunk, fullgraph=True, dynamic=False); self.side = torch.cuda.Stream(); self.side_pool = torch.cuda.graph_pool_handle()
        for sp in self.P['pointer_spans']:
            self.s.span = sp
            for e in self.buf:
                if (e, sp) not in self.graphs:
                    for _ in range(3): ext(self.n, self.buf[e], self.m)
                    ge = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(ge, pool=self.pool): out_e = ext(self.n, self.buf[e], self.m)
                    self.graphs[e, sp] = (ge, out_e)
                for _ in range(3): f(self.n, self.buf[e], self.m, self.guess)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self.pool): out = f(self.n, self.buf[e], self.m, self.guess)
                self.graphs[step, e, sp] = (g, out)
                if step in self.s.LAGGED:
                    # the trunk's commit of the window, replayed on the side stream beside the step's verification: a pool of
                    # its own, as it runs alongside graphs of the step's pool
                    for _ in range(3): self.commit_trunk(self.n, self.buf[e], self.m)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=self.side_pool): self.commit_trunk(self.n, self.buf[e], self.m)
                    self.graphs['commit', e, sp] = g

    def _replay_committed(self, h: int, c: int, new, step: str, total_len: int):
        E = self._max_e
        last = max(c, h - self.w.M['window']) if step in self.s.LAGGED else c + (h - 1 - c) // E * E
        for o in range(c, last, E): self.step(o, new[o - c:min(o - c + E, last - c)])
        e = next(e for e in self._sorted_buf if h - last <= e)
        self._stage_args(last, new[last - c:])
        g, out = self.graphs[step, e, self.span(h)]; g.replay(); self.last = int(new[-1]); self.committed = total_len
        if step in self.s.LAGGED:
            self.side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.side): self.graphs['commit', e, self.span(h)].replay()
        return (out if isinstance(out, (tuple, list)) else (out,)), self.last

    def replay(self, target_ids, step):
        # commits target_ids (runtime/tree_host Bridge.commit), every chunk but the last on its own and the last with the
        # captured step after it in one replay; returns the step's outputs on the device and the committed text's last
        # drafter token
        if step in self.s.LAGGED: torch.cuda.current_stream().wait_stream(self.side)
        h, c, new = self.bridge.commit(np.asarray(target_ids, dtype=np.int64), self.P['resplit_tokens'])
        return self._replay_committed(h, c, new, step, len(target_ids))

    def replay_append(self, delta_ids, step, total_len: int):
        # O(delta) append-only replay: skips O(T) prefix scan and Python np.concatenate on decode steps
        if step in self.s.LAGGED: torch.cuda.current_stream().wait_stream(self.side)
        h, c, new = self.bridge.commit_append(np.asarray(delta_ids, dtype=np.int64), self.P['resplit_tokens'])
        return self._replay_committed(h, c, new, step, total_len)

    def staged(self, outs, slot):
        # a step's outputs copied to pinned host buffers of batch slot `slot`, issued on the step's stream right after it (the
        # next replay, of any slot, comes later in that stream, so the device outputs need no copy of their own); returns
        # the buffers and an event recorded after the copies (wait on it, then read the buffers)
        key = (slot, tuple((tuple(o.shape), o.dtype) for o in outs))
        if key not in self.pinned:
            self.pinned[key] = [torch.empty(o.shape, dtype=o.dtype, pin_memory=True) for o in outs]
            self._staged_ev[key] = torch.cuda.Event()
        for h, o in zip(self.pinned[key], outs): h.copy_(o, non_blocking=True)
        ev = self._staged_ev[key]; ev.record(); return self.pinned[key], ev

    def run(self, target_ids, step):
        # the replay's outputs as host copies
        return [o.cpu().numpy() for o in self.replay(target_ids, step)[0]]

    def tree(self, paths, K):
        # drafter paths (token lists after the committed text) as one tree of at most K target tokens: the paths' texts in
        # the target's vocabulary added to a prefix tree in their order (the first path first), then laid out depth first
        # with every node's first child first (the layout of runtime/tree_verify.py; runtime/tree_host). Returns the drafts
        # and every draft's parent (-1: root)
        lb = self.tb[self.last]; ls = len(lb.decode('utf-8', 'replace')); texts = [(lb + b''.join([self.tb[t] for t in r])).decode('utf-8', 'replace')[ls:] for r in paths]
        return self.layout(texts, K)

    def layout(self, texts, K):
        # texts after the committed text, in the target's vocabulary, as one tree of at most K target tokens (runtime/tree_host)
        return tree_host.layout([e.ids for e in self.tt.backend_tokenizer.encode_batch(texts, add_special_tokens=False)], K, tree_verify.SWITCHES)

    def value_tree(self, paths, values, first, K, last):
        # drafter paths (R, K'), every slot's reach probability (R, K') and each path's first own slot (R,; the slots before
        # it are its parent's) after the committed text's last drafter token `last`: the K nodes of highest reach
        # probability kept (values fall along a path, so each path keeps a prefix), the paths in order of the value of their
        # first own node, as one tree in the target's tokens; returns the drafts and the tree's verification arrays with the
        # parents (runtime/tree_host Bridge.tree, one call)
        return self.bridge.tree(paths, values, first, K, last, tree_verify.SWITCHES, K)

    def value_tree_into(self, paths, values, first, K, last, sched_k, base_pos, out_packed, out_masks, out_pos, out_tok, out_aux=None):
        return self.bridge.tree_into(paths, values, first, K, last, tree_verify.SWITCHES, K, sched_k, base_pos, out_packed, out_masks, out_pos, out_tok, out_aux)

    @torch.no_grad()
    def value_form(self, target_ids, K, form, branches):
        # the tree of a captured step whose outputs make a tree on the host (Steps.<form>, one of VALUE_FORMS: value_tree)
        self.captured(form, branches); out, last = self.replay(target_ids, form)
        return self.value_tree(*[o.cpu().numpy() for o in out], K, last)

    def structure_tree(self, target_ids, K, branches):
        # the structure drafter's tree (algo/structure_drafting/step.py structure_draft): the main path (the run after the
        # committed text, then each decision and the run after it) and every branch: a decision's alternative with the run
        # after it, or a run's alternative with the decision after it (the last run has none)
        self.captured('structure_draft', branches); I = self.w.item_table
        y, it, br = (o.tolist() for o in self.run(target_ids, 'structure_draft'))
        pieces = [list(I[it[k // 2]]) if k % 2 == 0 else [y[k // 2]] for k in range(2 * len(y) + 1)]
        branch = lambda k, a, f: sum(pieces[:k], []) + ([a] + list(I[f]) if k % 2 else list(I[a]) + sum(pieces[k + 1:k + 2], []))
        return self.tree([sum(pieces, [])] + [branch(*b) for b in br], K)

    @torch.no_grad()
    def structure_chain(self, target_ids, K, branches):
        # the structure drafter's main path alone (the run after the committed text, then each decision and the run after
        # it), in the target's tokens: a chain for targets whose verification takes chains only
        self.captured('structure_draft', branches); I = self.w.item_table
        y, it, br = (o.tolist() for o in self.run(target_ids, 'structure_draft'))
        return self.target([t for k in range(2 * len(y) + 1) for t in (I[it[k // 2]] if k % 2 == 0 else [y[k // 2]])])[:K]

    @torch.no_grad()
    def structure_rounds_tree(self, target_ids, K, branches):
        # the tree of two drafting rounds (algo/structure_drafting/step.py structure_rounds): the main path, and every row of
        # round 2: the main path's pieces before the branch slot, then the row's decisions from the branch slot on, each with
        # the run after it
        self.captured('structure_rounds', branches); I = self.w.item_table
        y, it, js, ry, rit = (o.tolist() for o in self.run(target_ids, 'structure_rounds'))
        pieces = [list(I[it[k // 2]]) if k % 2 == 0 else [y[k // 2]] for k in range(2 * len(y) + 1)]; j = js[0]; prefix = sum(pieces[:2 * j + 1], [])
        rows = [prefix + [t for d, r in zip(ry[b][j:], rit[b][j:]) for t in [d] + list(I[r])] for b in range(len(ry))]
        return self.tree([sum(pieces, [])] + rows, K)

