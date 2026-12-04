# Verification of a tree of drafts in one target forward on vLLM's Model Runner V2: the same tree, mask and
# acceptance as runtime/tree_verify.py (V1), hooked into V2, which DFlash runs on and which vLLM does not admit custom
# proposers to. Changes, applied once by apply:
# the runner is admitted for method 'custom_class' and builds Speculator, which commits every request's tokens (read to
# the host) to the method's drafter and launches its captured step (TextChain.replay of a VALUE_FORMS step), its outputs
# copied to pinned host buffers on the same stream (PENDING); the model inputs of the next forward (after vLLM's attention
# metadata lay them out as the request's tree (TREES), so the engine's host work between the two
# (outputs, scheduling, inputs, attention metadata) runs while the drafter computes; slots are computed from the chain
# positions in prepare_attn, so every draft keeps its own slot; then the drafts' tokens are written to the input ids,
# their positions become the root's position plus their depth and every scheduled token's mask bounds are written to a
# persistent buffer that FlashAttention version 4's mask_mod reads (runtime/tree_verify.py tree_mask_mod, captured graphs
# included);
# acceptance replaces the rejection sampler: the target's argmax at every scheduled position, the tree's deepest path
# whose every draft equals its parent's argmax, the bonus token after it; the accepted drafts' keys and values are
# copied to the slots that follow the root, so the request's computed count stays valid.
import importlib
import numpy as np
import torch
import vllm.config.vllm as vc
import vllm.v1.worker.gpu.model_runner as mr
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator
from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rsv2
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.attention.backends import flash_attn as fa
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import AttentionSpec, SlidingWindowSpec
from infra import config
from algo.shared_drafter.text_chain import TextChain
from algo.shared_drafter.step import Steps
from runtime import tree_verify as tv
from runtime.tree_attention import tree_part, tree_window
from vllm.vllm_flash_attn import flash_attn_varlen_func

TREES = {}     # engine request id -> (the tree's arrays of tree_verify.tree, its number of drafts, its packed acceptance inputs on the device, max depth)
PENDING = {}   # engine request id -> (the drafter step's outputs in pinned host buffers, the event after their copies, the committed text's last drafter token)
ACCEPTED = {}  # engine request id -> (slot index in pinned accept buffer, event)
STATE = {}     # persistent mask/accept buffers, last batch's slot mapping, speculator, and batch queued for tree layout


class Speculator(BaseSpeculator):
    supports_mm_inputs = False
    draft_logits = None

    def __init__(self, vllm_config, device, req_states):
 # the tree's attention is taken over in FlashAttention's forward only (_forward); any other backend would verify the
 # drafts with its own causal attention, so it is refused (Gemma-3 under TRITON_ATTN gave wrong tokens
        if vllm_config.attention_config.backend != AttentionBackendEnum.FLASH_ATTN: raise NotImplementedError(f'tree verification needs the FLASH_ATTN backend, not {vllm_config.attention_config.backend}')
        S = vllm_config.speculative_config; mod, cls_name = S.model.rsplit('.', 1); cls = getattr(importlib.import_module(mod), cls_name)
        A = cls.ACTIVE_METHOD if hasattr(cls, 'ACTIVE_METHOD') and cls.ACTIVE_METHOD is not None else config.method(cls.METHOD)['method']
        self.form, self.B, self.K = A['form'], A['branches'], S.num_speculative_tokens; self.req_states = req_states
        if vllm_config.model_config.is_hybrid and self.form not in Steps.CHAINS:
            if 'hybrid_form' in A:
                self.form, self.B = A['hybrid_form'], 0
            else:
                raise NotImplementedError(f'a target with linear-attention layers verifies one chain of drafts (forms {Steps.CHAINS}), not {self.form}: its layers\' state follows one sequence')
        P_drafter = A['drafter'] if isinstance(A['drafter'], dict) else config.method(A['drafter'])['method']
        self.c = TextChain(P_drafter, vllm_config.model_config.tokenizer, config.model_named(vllm_config.model_config.model))
        self.drafts = torch.zeros((vllm_config.scheduler_config.max_num_seqs, self.K), dtype=torch.int64, device=device)
        self.host_toks = {}
        self._bridge_rid = None
        STATE['spec'] = self; STATE['rows'] = (None, [])

    def init_cudagraph_manager(self, cudagraph_mode): pass

    def capture(self):
        self.c.captured(self.form, self.B)

    def _append_host(self, rid, delta):
        entry = self.host_toks[rid]
        buf, length = entry
        m = len(delta)
        if m == 0:
            return buf[:length]
        need = length + m
        if need > len(buf):
            nb = np.empty(max(need, len(buf) * 2), dtype=np.int64)
            nb[:length] = buf[:length]
            buf = nb
        buf[length:need] = delta
        entry[0] = buf; entry[1] = need
        return buf[:need]

    @torch.inference_mode()
    def propose(self, input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states, num_sampled, num_rejected, last_sampled, next_prefill_tokens, temperature, seeds, dp_sync_state=None, dummy_run=False, skip_attn_for_dummy_run=False, mm_inputs=None, is_profile=False, num_speculative_tokens=None):
        n = input_batch.num_reqs
        if dummy_run: return self.drafts[:n]
        idx = input_batch.idx_mapping_np[:n]; toks = self.req_states.all_token_ids.gpu; self.c.captured(self.form, self.B)
        live_ids = set(input_batch.req_ids[:n])
        for dead in [k for k in self.host_toks if k not in live_ids]:
            del self.host_toks[dead]; ACCEPTED.pop(dead, None)
            if self._bridge_rid == dead:
                self._bridge_rid = None
        need_sync = [i for i in range(n) if input_batch.req_ids[i] not in self.host_toks or input_batch.req_ids[i] not in ACCEPTED]
        totals = self.req_states.total_len.gpu[input_batch.idx_mapping[:n]].cpu().numpy() if need_sync else None
        for i, r in enumerate(idx):
            rid = input_batch.req_ids[i]; entry = self.host_toks.get(rid); acc = ACCEPTED.pop(rid, None)
            if entry is not None and acc is not None:
                slot, ev, out_np, num_np = acc; ev.synchronize(); m = int(num_np[slot])
                delta = out_np[slot, :m]
                seq = self._append_host(rid, delta)
                if n == 1 and self._bridge_rid == rid and hasattr(self.c.bridge, 'commit_append'):
                    out, last = self.c.replay_append(delta, self.form, len(seq))
                else:
                    out, last = self.c.replay(seq, self.form)
                    self._bridge_rid = rid if n == 1 else None
            else:
                if entry is None:
                    self.c.reset()
                    t = int(totals[i])
                    arr = toks[int(r), :t].cpu().numpy().astype(np.int64, copy=False)
                    buf = np.empty(max(t * 2, 1024), dtype=np.int64)
                    buf[:t] = arr
                    self.host_toks[rid] = [buf, t]
                    seq = buf[:t]
                else:
                    t = int(totals[i]); cur_len = entry[1]
                    if cur_len > t:
                        arr = toks[int(r), :t].cpu().numpy().astype(np.int64, copy=False)
                        entry[0][:t] = arr; entry[1] = t
                        seq = entry[0][:t]
                    elif cur_len < t:
                        delta = toks[int(r), cur_len:t].cpu().numpy()
                        seq = self._append_host(rid, delta)
                    else:
                        seq = entry[0][:cur_len]
                out, last = self.c.replay(seq, self.form)
                self._bridge_rid = rid if n == 1 else None
            PENDING[rid] = (*self.c.staged(out, i), last)
        return self.drafts[:n]


_prepare_attn = mr.GPUModelRunner.prepare_attn


def _aux(runner):
 # the persistent bounds of every scheduled token (rows of other tokens: every earlier key visible, causal only)
    if 'aux' not in STATE:
        STATE['aux'] = torch.full((runner.input_buffers.positions.shape[0], len(tv.RUNS)), np.iinfo(np.int32).max, dtype=torch.int32, device=runner.device); STATE['aux'][:, 3] = -1
    return STATE['aux']


def _masks(runner):
 # the persistent tree masks of every scheduled token (runtime/tree_attention.py: its ancestors among its request's new
 # tokens as bits, 32 a word; rows of other tokens all bits set, the causal bound alone)
    if 'masks' not in STATE: STATE['masks'] = torch.full((runner.input_buffers.positions.shape[0], -(-(STATE['spec'].K + 1) // 32)), -1, dtype=torch.int32, device=runner.device)
    return STATE['masks']


def _host(runner):
 # pinned host buffers of the per-step tree inputs (mask bounds, the drafts' positions and tokens in the engine's dtypes,
 # every request's packed acceptance inputs), so that their uploads do not wait for the device
    if 'host' not in STATE:
        N = runner.input_buffers.positions.shape[0]; S = STATE['spec']; P = S.K * S.K + 2 * S.K + 1; W = -(-(S.K + 1) // 32)
        t = {'aux_t': torch.empty((N, len(tv.RUNS)), dtype=torch.int32).pin_memory(), 'masks_t': torch.empty((N, W), dtype=torch.int32).pin_memory(), 'packed_t': torch.empty((S.drafts.shape[0], P), dtype=torch.int64).pin_memory(),
             'pos_t': torch.empty(N, dtype=runner.input_buffers.positions.dtype).pin_memory(), 'tok_t': torch.empty(N, dtype=runner.input_buffers.input_ids.dtype).pin_memory()}
        STATE['host'] = t | {k: t[k + '_t'].numpy() for k in ('aux', 'masks', 'pos', 'tok', 'packed')}
        STATE['dev'] = {'packed': torch.empty((S.drafts.shape[0], P), dtype=torch.int64, device=runner.device)}
    return STATE['host']


def _prepare_attn_tree(self, input_batch):
    out = _prepare_attn(self, input_batch); STATE['slots'] = out[1]; STATE['batch'] = input_batch; STATE['rows'] = (input_batch, [])   # slot mappings of every cache group
    return out


def _lay_out(runner, input_batch):
 # every request's drafter outputs (waited for: the one wait for the drafter) laid out as its tree; the drafts' tokens,
 # positions and every scheduled token's mask bounds written in place
    n = input_batch.num_tokens_after_padding; qs = input_batch.query_start_loc_np; base = input_batch.num_computed_tokens_np
    S = STATE['spec']; nr = len(input_batch.req_ids); uniform_tree = (n == nr * (S.K + 1))
    host = _host(runner); masks = host['masks'][:n]; masks[:] = -1
    if not uniform_tree:
        aux = host['aux'][:n]; aux[:] = np.iinfo(np.int32).max; aux[:, 3] = -1
    for i, r in enumerate(input_batch.req_ids):
        if r not in PENDING: continue
        item = PENDING.pop(r)
        if input_batch.num_draft_tokens_per_req is None or not input_batch.num_draft_tokens_per_req[i]: continue
        sched_k = int(input_batch.num_draft_tokens_per_req[i])
        t = int(qs[i]) + 1; b = int(base[i])
        if len(item) == 2:
            d, T = item
            k = min(len(d), sched_k)
            d = d[:k]
            md = int(T['depth'][:k].max()) if k else 0
            host['packed'][i] = T['packed']; host['packed'][i, -1] = k; STATE['dev']['packed'][i].copy_(host['packed_t'][i], non_blocking=True); TREES[r] = (T, k, STATE['dev']['packed'][i], md)
            STATE['rows'][1].append((t, k))
            if not uniform_tree:
                for c, f in enumerate(tv.RUNS): aux[t:t + k, c] = np.clip(b + T[f][:k], -1, np.iinfo(np.int32).max)
            masks[t:t + k] = T['masks'][:k]
            host['pos'][t:t + k] = b + T['depth'][:k]; host['tok'][t:t + k] = d
        else:
            outs, ev, last = item
            ev.synchronize()
            k, md = S.c.value_tree_into(
                *[o.numpy() for o in outs], S.K, last, sched_k, b,
                host['packed'][i], masks[t:t + sched_k], host['pos'][t:t + sched_k], host['tok'][t:t + sched_k],
                None if uniform_tree else aux[t:t + sched_k],
            )
            STATE['dev']['packed'][i].copy_(host['packed_t'][i], non_blocking=True); TREES[r] = (None, k, STATE['dev']['packed'][i], md)
            STATE['rows'][1].append((t, k))
        input_batch.positions[t:t + k].copy_(host['pos_t'][t:t + k], non_blocking=True); input_batch.input_ids[t:t + k].copy_(host['tok_t'][t:t + k], non_blocking=True)
    if not uniform_tree: _aux(runner)[:n].copy_(host['aux_t'][:n], non_blocking=True)
    _masks(runner)[:n].copy_(host['masks_t'][:n], non_blocking=True)


_model_inputs = DefaultModelState.prepare_inputs


_embeds = DefaultModelState.prepare_inputs_embeds


def _prepare_inputs_embeds_tree(self, scheduled_encoder_inputs, input_batch, req_states):
 # a target with multimodal inputs embeds the input ids before prepare_inputs: the trees are laid out before that
    if STATE.pop('batch', None) is input_batch: _lay_out(STATE['runner'], input_batch)
    return _embeds(self, scheduled_encoder_inputs, input_batch, req_states)


def _prepare_inputs_tree(self, input_batch, req_states):
 # the trees of the batch prepare_attn saw laid out as late as possible before its forward (after vLLM's attention
 # metadata; before the embedding for a multimodal target); dummy batches have none. Under M-RoPE (the model state's
 # positions, one row a section) every draft's positions are its root's plus its depth in every section
    if STATE.pop('batch', None) is input_batch: _lay_out(STATE['runner'], input_batch)
    out = _model_inputs(self, input_batch, req_states)
    if self.rope_state is not None and STATE['rows'][0] is input_batch:
        p = out['positions']
        for t, k in STATE['rows'][1]: p[:, t:t + k] = p[:, t - 1:t] + (input_batch.positions[t:t + k] - input_batch.positions[t - 1])
    return out


_build = fa.FlashAttentionMetadataBuilder.build


def _build_meta(self, *a, **k):
 # the tree mask_mod (runs of ancestors, runtime/tree_verify.py) for batches the tree kernels do not take; never on a
 # sliding-window layer's metadata, as the mask_mod takes the place of the window (Gemma-3's prefill of a prompt beyond its
 # window gave a wrong first token
    m = _build(self, *a, **k)
    if 'aux' in STATE and not isinstance(self.kv_cache_spec, SlidingWindowSpec): m.mm_prefix_query_range_tensor = STATE['aux']
    return m


def _request(raw, g, top):
 # one request's acceptance at fixed shapes in one compiled function: raw (K,) the batch's input ids after its root (those
 # beyond its drafts given -1 by the draft count in g), the tree acceptance of runtime/tree_verify.py; returns the sampled
 # tokens (K + 1,), their count and the key-value source and destination slots relative to the root
    K = raw.shape[0]; kk = g[-1]; tok = torch.where(torch.arange(K, device=raw.device) < kk, raw.long(), -1)
    o, a, b = tv._accept(g[:K * K].view(K, K).bool(), g[K * K:K * K + K], g[K * K + K:K * K + 2 * K], tok, top, kk)
    return o.long(), (o >= 0).sum().to(torch.int32), a, b


def _request_single(ids, g, logits):
    K = logits.shape[0] - 1; kk = g[-1]
    raw = ids[1:1 + K]
    tok = torch.where(torch.arange(K, device=ids.device) < kk, raw.long(), -1)
    top = logits.argmax(-1)
    o, a, b = tv._accept(g[:K * K].view(K, K).bool(), g[K * K:K * K + K], g[K * K + K:K * K + 2 * K], tok, top, kk)
    return o.long()[None], (o >= 0).sum().to(torch.int32)[None], a, b


_REQUEST = torch.compile(_request, fullgraph=True, dynamic=False)
_REQUEST_SINGLE = torch.compile(_request_single, fullgraph=True, dynamic=False)


def _attention_caches(runner):
 # every attention cache group's index and its layers' caches, whose rows are per token and move with the accepted path
 # under that group's slot mapping (a sliding-window group and a full-attention group have block tables of their own); a
 # linear-attention layer's state is per request (the engine keeps one a drafted position and takes the accepted one)
    if 'caches' not in STATE:
        G = runner.kv_cache_config.kv_cache_groups; ctx = runner.compilation_config.static_forward_context
        STATE['caches'] = [(i, [ctx[n].kv_cache for n in g.layer_names]) for i, g in enumerate(G) if isinstance(g.kv_cache_spec, AttentionSpec)]
    return STATE['caches']


def _acc_host(K, max_reqs):
    if 'acc' not in STATE or STATE['acc'][0].shape != (max_reqs, K + 1):
        ot = torch.empty((max_reqs, K + 1), dtype=torch.int64).pin_memory()
        nt = torch.empty(max_reqs, dtype=torch.int32).pin_memory()
        STATE['acc'] = (ot, nt, ot.numpy(), nt.numpy(), torch.cuda.Event())
    return STATE['acc']


def _accept(self, logits, input_batch, draft_logits=None, invalid_drafts=None):
 # tree acceptance on the device (runtime/tree_verify.py _ACCEPT at fixed shapes), then the accepted path's keys and values
 # copied in every layer to the slots after the root
    dev = logits.device; K = self.num_speculative_steps; nr = input_batch.num_reqs; cu = input_batch.cu_num_logits_np; qs = input_batch.query_start_loc_np
    if nr == 1 and int(cu[0]) == 0 and int(cu[1]) == K + 1 and int(qs[0]) == 0 and input_batch.req_ids[0] in TREES:
        r0 = input_batch.req_ids[0]; g = TREES[r0][2]; md = TREES[r0][3]
        out, num, a, b = _REQUEST_SINGLE(input_batch.input_ids, g, logits[:K + 1])
        if hasattr(STATE['spec'], 'on_accept'): STATE['spec'].on_accept(input_batch, logits, out, num, a, True)
        if md > 0:
            a1, b1 = a[:md], b[:md]
            for i, cs in _attention_caches(STATE['runner']): tv._move(cs, STATE['slots'][i][a1], STATE['slots'][i][b1])
    else:
        top = torch.cat([logits.argmax(-1), torch.full((K + 1,), -1, dtype=torch.long, device=dev)])
        out = torch.full((nr, K + 1), -1, dtype=torch.int64, device=dev); num = torch.ones(nr, dtype=torch.int32, device=dev); src, dst = [], []
        for i, r in enumerate(input_batch.req_ids[:nr]):
            s, e = int(cu[i]), int(cu[i + 1])
            if e - s == 1 or r not in TREES: out[i, 0] = top[e - 1]; continue
            g = TREES[r][2]; md = TREES[r][3]; ids = input_batch.input_ids; raw = ids.index_select(0, (int(qs[i]) + 1 + torch.arange(K, device=dev)).clamp(max=ids.shape[0] - 1))
            out[i], num[i], a, b = _REQUEST(raw, g, top[s:s + K + 1])
            if md > 0: src.append(int(qs[i]) + a[:md]); dst.append(int(qs[i]) + b[:md])
        if hasattr(STATE['spec'], 'on_accept'): STATE['spec'].on_accept(input_batch, logits, out, num, None, False)
        if src:
            a, b = torch.cat(src), torch.cat(dst)
            for i, cs in _attention_caches(STATE['runner']): tv._move(cs, STATE['slots'][i][a], STATE['slots'][i][b])
    num, rej = get_num_sampled_and_rejected(num, input_batch.seq_lens, input_batch.cu_num_logits, input_batch.idx_mapping, self.sampler.req_states.prefill_len.gpu)
    ot, nt, onp, nnp, ev = _acc_host(K, STATE['spec'].drafts.shape[0])
    ot[:nr].copy_(out, non_blocking=True); nt[:nr].copy_(num, non_blocking=True); ev.record()
    for i, r in enumerate(input_batch.req_ids[:nr]): ACCEPTED[r] = (i, ev, onp, nnp)
    return SamplerOutput(sampled_token_ids=out, logprobs_tensors=None, num_nans=None, num_sampled=num, num_rejected=rej)


_fa_forward = fa.FlashAttentionImpl.forward


def _forward(self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale=None, output_block_scale=None):
 # a batch that verifies trees (every request schedules its root and K drafts: the engine's uniform verification batch,
 # captured as such) takes the target's attention in two exact parts (runtime/tree_attention.py: the
 # context before each request's new tokens by dense flash attention with its log-sum-exp, the new tokens' keys under the
 # tree bounds by the tiled kernel, merged; any other batch (prefill) the engine's own path with the mask_mod
    if attn_metadata is None or attn_metadata.max_query_len > STATE['spec'].K + 1 or (attn_metadata.max_query_len != STATE['spec'].K + 1 and not STATE['rows'][1]):
        if self.sliding_window != (-1, -1) and STATE['rows'][1]: raise NotImplementedError('trees in a batch other than the uniform verification batch on a sliding-window layer: the window is applied only by tree_window')
        return _fa_forward(self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale)
    n = attn_metadata.num_actual_tokens; key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
    cu = attn_metadata.query_start_loc; start = attn_metadata.seq_lens - (cu[1:] - cu[:-1])
 # a sliding-window layer ((window - 1, 0)): every draft sees the committed keys within the window of its own position (the
 # root's plus its depth), so its whole attention is one kernel with a bound a token
    if self.sliding_window != (-1, -1):
        tree_window(query[:n], kv_cache, attn_metadata.block_table, _masks(STATE['runner']), cu, start, output[:n].view(n, self.num_heads, self.head_size), self.scale, STATE['spec'].K + 1, self.sliding_window[0] + 1)
        return output
    o1, lse1 = flash_attn_varlen_func(query[:n], key_cache, value_cache, max_seqlen_q=attn_metadata.max_query_len, cu_seqlens_q=cu, max_seqlen_k=attn_metadata.max_seq_len, seqused_k=start,
                                      softmax_scale=self.scale, causal=False, block_table=attn_metadata.block_table, fa_version=self.vllm_flash_attn_version, return_softmax_lse=True)
    tree_part(query[:n], kv_cache, attn_metadata.block_table, _masks(STATE['runner']), cu, start, o1, lse1, output[:n].view(n, self.num_heads, self.head_size), self.scale, STATE['spec'].K + 1)
    return output


_init = mr.GPUModelRunner.__init__


def _init_runner(self, *a, **k):
    _init(self, *a, **k); STATE['runner'] = self


def _build_speculator(vllm_config, device, req_states):
    mod, cls_name = vllm_config.speculative_config.model.rsplit('.', 1)
    cls = getattr(importlib.import_module(mod), cls_name)
    if isinstance(cls, type) and issubclass(cls, BaseSpeculator):
        return cls(vllm_config, device, req_states)
    return Speculator(vllm_config, device, req_states)


def apply():
    unsupported = vc.VllmConfig._get_v2_model_runner_unsupported_features
    vc.VllmConfig._get_v2_model_runner_unsupported_features = lambda self: [u for u in unsupported(self) if 'custom_class' not in u]
    mr.init_speculator = _build_speculator
    mr.GPUModelRunner.__init__ = _init_runner
    mr.GPUModelRunner.prepare_attn = _prepare_attn_tree
    fa._make_mm_prefix_mask_mod = tv._mask_factory
    fa.FlashAttentionMetadataBuilder.build = _build_meta
    fa.FlashAttentionImpl.forward = _forward; DefaultModelState.prepare_inputs = _prepare_inputs_tree; DefaultModelState.prepare_inputs_embeds = _prepare_inputs_embeds_tree
    rsv2.RejectionSampler.__call__ = _accept
 # the tree masks hold any set of ancestors (_masks), so a path may leave first children any number of times: the
 # layout's bound of runtime/tree_verify.py (its mask's runs) is lifted to one no tree of the engine's drafts reaches
    tv.SWITCHES = config.experiment()['host_bridge']['max_switches']
