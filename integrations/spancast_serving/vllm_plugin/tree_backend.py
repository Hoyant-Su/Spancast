"""Standalone vLLM V2 two-part tree-verification backend for Spancast (zero `infra/` dependency).

Only activated when `SpancastSpeculator` is configured with `mode="tree"` (default `mode="span"`
leaves stock vLLM 100% untouched). Enables full 127-node Masked Parallel Tree Decoding
(paper headline performance: ~2.25 ms CUDA-Graph draft, tau ~ 7.80, 3-5x speedup)
across FA2 (Ampere/Ada), FA3, and FA4 (Hopper) FlashAttention backends.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import triton
import triton.language as tl

from spancast_serving.kernels.tree_attention import tree_part, tree_window

TREES: dict[Any, tuple[Any, int, torch.Tensor, int]] = {}
PENDING: dict[Any, tuple[list[torch.Tensor], torch.cuda.Event | None, int]] = {}
ACCEPTED: dict[Any, tuple[int, torch.cuda.Event, np.ndarray, np.ndarray]] = {}
STATE: dict[str, Any] = {}

_APPLIED = False
_PTRS: dict[int, torch.Tensor] = {}
_BUFS: dict[int, torch.Tensor] = {}
_DT = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16}
_TREE_MASK_MOD: list[Any] = []


def _accept_core(
    anc: torch.Tensor,
    dep: torch.Tensor,
    par: torch.Tensor,
    tok: torch.Tensor,
    top: torch.Tensor,
    k: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    K = tok.shape[0]
    ar = torch.arange(K + 1, device=tok.device)
    d = ar[1:]
    ok = ~(anc & ~(tok == top[1 + par])[None]).any(1)
    score = torch.where(ok, dep, 0)
    c = score.argmax().view(1)
    L = score.gather(0, c)
    on = anc.index_select(0, c)[0] & ok.gather(0, c)
    bydep = torch.full((K + 1,), -1, dtype=torch.long, device=tok.device).scatter(
        0, torch.where(on, dep - 1, K), torch.arange(K, device=tok.device)
    )[:K]
    path = torch.where(bydep >= 0, tok.gather(0, bydep.clamp(min=0)), -1)
    bonus = top.gather(0, torch.where(L > 0, c + 1, 0))
    out = torch.where(ar < L, torch.cat([path, path[-1:]]), torch.where(ar == L, bonus, -1)).to(torch.int32)
    src = torch.where(d > k, 0, torch.where(bydep >= 0, bydep + 1, d))
    dst = torch.where(d > k, 0, d)
    return out, src, dst


def _request(raw: torch.Tensor, g: torch.Tensor, top: torch.Tensor):
    K = raw.shape[0]
    kk = g[-1]
    tok = torch.where(torch.arange(K, device=raw.device) < kk, raw.long(), -1)
    o, a, b = _accept_core(
        g[: K * K].view(K, K).bool(),
        g[K * K : K * K + K],
        g[K * K + K : K * K + 2 * K],
        tok,
        top,
        kk,
    )
    return o.long(), (o >= 0).sum().to(torch.int32), a, b


def _request_single(ids: torch.Tensor, g: torch.Tensor, logits: torch.Tensor):
    K = logits.shape[0] - 1
    kk = g[-1]
    raw = ids[1 : 1 + K]
    tok = torch.where(torch.arange(K, device=ids.device) < kk, raw.long(), -1)
    top = logits.argmax(-1)
    o, a, b = _accept_core(
        g[: K * K].view(K, K).bool(),
        g[K * K : K * K + K],
        g[K * K + K : K * K + 2 * K],
        tok,
        top,
        kk,
    )
    return o.long()[None], (o >= 0).sum().to(torch.int32)[None], a, b


_REQUEST = torch.compile(_request, fullgraph=True, dynamic=False)
_REQUEST_SINGLE = torch.compile(_request_single, fullgraph=True, dynamic=False)


@triton.jit(do_not_specialize=["n", "st0", "st2"])
def _move_rows_kernel(
    ptrs,
    slots,
    buf,
    n,
    st0,
    st2,
    R: tl.constexpr,
    P2: tl.constexpr,
    BS: tl.constexpr,
    DT: tl.constexpr,
    OUT: tl.constexpr,
):
    l = tl.program_id(0)
    i = tl.program_id(1)
    base = tl.load(ptrs + l).to(tl.pointer_type(DT))
    s = tl.load(slots + i)
    r = tl.arange(0, P2)
    ok = r < R
    c = base + (s // BS) * st0 + (s % BS) * st2 + r
    b = buf + (l * n + i) * R + r
    if OUT:
        tl.store(c, tl.load(b, mask=ok), mask=ok)
    else:
        tl.store(b, tl.load(c, mask=ok), mask=ok)


def _move_kv_rows(caches: list[torch.Tensor], src: torch.Tensor, dst: torch.Tensor) -> None:
    m = len(src)
    if m == 0:
        return
    c = caches[0]
    cid = id(caches)
    if cid not in _PTRS:
        if any(x.shape != c.shape or x.stride() != c.stride() or x.dtype != c.dtype for x in caches):
            raise ValueError("Layer KV caches have mismatched shapes, strides, or dtypes")
        if not c[0, :, 0].is_contiguous():
            raise ValueError(f"KV cache rows are not contiguous: shape={tuple(c.shape)}, stride={c.stride()}")
        _PTRS[cid] = torch.tensor([x.data_ptr() for x in caches], dtype=torch.int64, device=src.device)
    R = c[0, :, 0].numel()
    need = len(caches) * m * R
    if cid not in _BUFS or _BUFS[cid].numel() < need:
        _BUFS[cid] = torch.empty(need, dtype=c.dtype, device=src.device)
    buf = _BUFS[cid]
    kw = dict(R=R, P2=triton.next_power_of_2(R), BS=c.shape[2], DT=_DT[c.dtype])
    for idx, out_flag in ((src, False), (dst, True)):
        _move_rows_kernel[(len(caches), m)](
            _PTRS[cid], idx, buf, m, c.stride(0), c.stride(2), OUT=out_flag, **kw
        )


def _make_tree_mask_mod():
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32
    from vllm.vllm_flash_attn.cute.utils import scalar_to_ssa, ssa_to_scalar

    @cute.jit
    def tree_mask_mod(
        batch_idx: cute.TensorSSA,
        head_idx: cute.TensorSSA,
        q_idx: cute.TensorSSA,
        kv_idx: cute.TensorSSA,
        seqlen_info,
        aux_tensors,
    ):
        rows, cu = aux_tensors[0], aux_tensors[1]
        b = batch_idx[0]
        q_local = cutlass.min(ssa_to_scalar(q_idx), seqlen_info.seqlen_q - Int32(1))
        t = cutlass.max(cu[b] + q_local, Int32(0))
        low_end = scalar_to_ssa(rows[t, 0], Int32)
        high_start = scalar_to_ssa(rows[t, 1], Int32)
        mid_start = scalar_to_ssa(rows[t, 2], Int32)
        mid_end = scalar_to_ssa(rows[t, 3], Int32)
        q_abs = q_idx + scalar_to_ssa(seqlen_info.seqlen_k - seqlen_info.seqlen_q, Int32)
        return (kv_idx <= q_abs) & (
            (kv_idx <= low_end)
            | (kv_idx >= high_start)
            | ((kv_idx >= mid_start) & (kv_idx <= mid_end))
        )

    return tree_mask_mod


def _mask_factory(*a, **k):
    if not _TREE_MASK_MOD:
        _TREE_MASK_MOD.append(_make_tree_mask_mod())
    return _TREE_MASK_MOD[0]


def reset_state(speculator: Any | None = None, runner: Any | None = None) -> None:
    TREES.clear()
    PENDING.clear()
    ACCEPTED.clear()
    STATE.clear()
    _PTRS.clear()
    _BUFS.clear()
    if speculator is not None:
        STATE["spec"] = speculator
        STATE["rows"] = (None, [])
    if runner is not None:
        STATE["runner"] = runner


def find_calling_runner() -> Any | None:
    """Locate the enclosing `GPUModelRunner` instance from the active call stack."""
    import sys
    import vllm.v1.worker.gpu.model_runner as mr

    f = sys._getframe(1)
    while f is not None:
        self_obj = f.f_locals.get("self")
        if isinstance(self_obj, mr.GPUModelRunner):
            return self_obj
        f = f.f_back
    return None


def _is_active() -> bool:
    spec = STATE.get("spec")
    return spec is not None and bool(getattr(spec, "tree_mode", False))


def enable_vllm_tree_verification() -> None:
    """Install idempotent vLLM V2 two-part tree verification hooks (only active when `mode='tree'`)."""
    global _APPLIED
    if _APPLIED:
        return

    import vllm.v1.worker.gpu.model_runner as mr
    from vllm.v1.attention.backends import flash_attn as fa
    from vllm.v1.kv_cache_interface import AttentionSpec, SlidingWindowSpec
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rsv2
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    orig_init_runner = mr.GPUModelRunner.__init__
    orig_prepare_attn = mr.GPUModelRunner.prepare_attn
    orig_prepare_inputs = DefaultModelState.prepare_inputs
    orig_prepare_inputs_embeds = DefaultModelState.prepare_inputs_embeds
    orig_build_meta = fa.FlashAttentionMetadataBuilder.build
    orig_fa_forward = fa.FlashAttentionImpl.forward
    orig_accept = rsv2.RejectionSampler.__call__
    orig_mask_factory = getattr(fa, "_make_mm_prefix_mask_mod", None)

    def _aux(runner):
        if "aux" not in STATE:
            STATE["aux"] = torch.full(
                (runner.input_buffers.positions.shape[0], 4),
                np.iinfo(np.int32).max,
                dtype=torch.int32,
                device=runner.device,
            )
            STATE["aux"][:, 3] = -1
        return STATE["aux"]

    def _masks(runner):
        if "masks" not in STATE:
            K = STATE["spec"].num_speculative_steps
            STATE["masks"] = torch.full(
                (runner.input_buffers.positions.shape[0], -(-(K + 1) // 32)),
                -1,
                dtype=torch.int32,
                device=runner.device,
            )
        return STATE["masks"]

    def _host(runner):
        if "host" not in STATE:
            N = runner.input_buffers.positions.shape[0]
            S = STATE["spec"]
            K = S.num_speculative_steps
            P = K * K + 2 * K + 1
            W = -(-(K + 1) // 32)
            t = {
                "aux_t": torch.empty((N, 4), dtype=torch.int32).pin_memory(),
                "masks_t": torch.empty((N, W), dtype=torch.int32).pin_memory(),
                "packed_t": torch.empty((S.drafts.shape[0], P), dtype=torch.int64).pin_memory(),
                "pos_t": torch.empty(N, dtype=runner.input_buffers.positions.dtype).pin_memory(),
                "tok_t": torch.empty(N, dtype=runner.input_buffers.input_ids.dtype).pin_memory(),
            }
            STATE["host"] = t | {k: t[k + "_t"].numpy() for k in ("aux", "masks", "pos", "tok", "packed")}
            STATE["dev"] = {"packed": torch.empty((S.drafts.shape[0], P), dtype=torch.int64, device=runner.device)}
        return STATE["host"]

    def _attention_caches(runner):
        if "caches" not in STATE:
            G = runner.kv_cache_config.kv_cache_groups
            ctx = runner.compilation_config.static_forward_context
            STATE["caches"] = [
                (i, [ctx[n].kv_cache for n in g.layer_names])
                for i, g in enumerate(G)
                if isinstance(g.kv_cache_spec, AttentionSpec)
            ]
        return STATE["caches"]

    def _acc_host(K: int, max_reqs: int):
        if "acc" not in STATE or STATE["acc"][0].shape != (max_reqs, K + 1):
            ot = torch.empty((max_reqs, K + 1), dtype=torch.int64).pin_memory()
            nt = torch.empty(max_reqs, dtype=torch.int32).pin_memory()
            STATE["acc"] = (ot, nt, ot.numpy(), nt.numpy(), torch.cuda.Event())
        return STATE["acc"]

    def _lay_out(runner, input_batch):
        n = input_batch.num_tokens_after_padding
        qs = input_batch.query_start_loc_np
        base = input_batch.num_computed_tokens_np
        S = STATE["spec"]
        K = S.num_speculative_steps
        nr = len(input_batch.req_ids)
        uniform_tree = n == nr * (K + 1)
        host = _host(runner)
        masks = host["masks"][:n]
        masks[:] = -1
        if not uniform_tree:
            aux = host["aux"][:n]
            aux[:] = np.iinfo(np.int32).max
            aux[:, 3] = -1
        all_linear = True
        for i, r in enumerate(input_batch.req_ids):
            if r not in PENDING:
                continue
            pend = PENDING.pop(r)
            if len(pend) == 4:
                outs, ev, last, is_linear = pend
            else:
                outs, ev, last = pend
                is_linear = False
            if input_batch.num_draft_tokens_per_req is None or not input_batch.num_draft_tokens_per_req[i]:
                continue
            sched_k = int(input_batch.num_draft_tokens_per_req[i])
            t = int(qs[i]) + 1
            b = int(base[i])
            if ev is not None:
                ev.synchronize()
            k, md = S.pool.bridge.value_tree_into(
                r,
                outs[0].numpy(),
                outs[1].float().numpy(),
                outs[2].numpy(),
                K,
                sched_k,
                b,
                host["packed"][i],
                masks[t : t + sched_k],
                host["pos"][t : t + sched_k],
                host["tok"][t : t + sched_k],
                None if uniform_tree else aux[t : t + sched_k],
                last_tok=last,
            )
            STATE["dev"]["packed"][i].copy_(host["packed_t"][i], non_blocking=True)
            TREES[r] = (None, k, STATE["dev"]["packed"][i], md, bool(is_linear))
            if not is_linear:
                all_linear = False
            STATE["rows"][1].append((t, k))
            if k < sched_k:
                host["pos"][t + k : t + sched_k] = b
                host["tok"][t + k : t + sched_k] = 0
            if sched_k > 0:
                input_batch.positions[t : t + sched_k].copy_(host["pos_t"][t : t + sched_k], non_blocking=True)
                input_batch.input_ids[t : t + sched_k].copy_(host["tok_t"][t : t + sched_k], non_blocking=True)
        STATE["all_linear"] = all_linear and bool(STATE["rows"][1])
        if not uniform_tree:
            _aux(runner)[:n].copy_(host["aux_t"][:n], non_blocking=True)
        if not STATE["all_linear"]:
            _masks(runner)[:n].copy_(host["masks_t"][:n], non_blocking=True)

    def _init_runner_tree(self, *a, **k):
        orig_init_runner(self, *a, **k)
        STATE["runner"] = self

    def _prepare_attn_tree(self, input_batch):
        out = orig_prepare_attn(self, input_batch)
        if _is_active():
            STATE["runner"] = self
            STATE["slots"] = out[1]
            STATE["batch"] = input_batch
            STATE["rows"] = (input_batch, [])
            STATE["all_linear"] = False
        return out

    def _prepare_inputs_embeds_tree(self, scheduled_encoder_inputs, input_batch, req_states):
        if _is_active() and STATE.pop("batch", None) is input_batch:
            _lay_out(STATE["runner"], input_batch)
        return orig_prepare_inputs_embeds(self, scheduled_encoder_inputs, input_batch, req_states)

    def _prepare_inputs_tree(self, input_batch, req_states):
        if _is_active() and STATE.pop("batch", None) is input_batch:
            _lay_out(STATE["runner"], input_batch)
        out = orig_prepare_inputs(self, input_batch, req_states)
        if _is_active() and self.rope_state is not None and STATE["rows"][0] is input_batch:
            p = out["positions"]
            for t, k in STATE["rows"][1]:
                p[:, t : t + k] = p[:, t - 1 : t] + (input_batch.positions[t : t + k] - input_batch.positions[t - 1])
        return out

    def _build_meta_tree(self, *a, **k):
        m = orig_build_meta(self, *a, **k)
        if _is_active() and "aux" in STATE and not isinstance(self.kv_cache_spec, SlidingWindowSpec):
            m.mm_prefix_query_range_tensor = STATE["aux"]
        return m

    def _mask_dispatch(*a, **k):
        if _is_active():
            return _mask_factory(*a, **k)
        if orig_mask_factory is not None:
            return orig_mask_factory(*a, **k)
        return _mask_factory(*a, **k)

    def _fa_forward_tree(
        self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale=None, output_block_scale=None
    ):
        if not _is_active():
            return orig_fa_forward(
                self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale
            )
        # 1-path linear spans (roofline-adaptive c>=2) are strictly causal: run native single-pass FA
        if STATE.get("all_linear", False):
            return orig_fa_forward(
                self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale
            )
        K = STATE["spec"].num_speculative_steps
        if (
            attn_metadata is None
            or attn_metadata.max_query_len > K + 1
            or (attn_metadata.max_query_len != K + 1 and not STATE["rows"][1])
        ):
            if self.sliding_window != (-1, -1) and STATE["rows"][1]:
                raise NotImplementedError("Sliding-window tree verification requires uniform tree verification batch")
            return orig_fa_forward(
                self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale
            )
        n = attn_metadata.num_actual_tokens
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        cu = attn_metadata.query_start_loc
        start = attn_metadata.seq_lens - (cu[1:] - cu[:-1])
        raw_most = min(K + 1, int(attn_metadata.max_query_len))
        most = 17 if raw_most <= 17 else (33 if raw_most <= 33 else K + 1)
        if self.sliding_window != (-1, -1):
            tree_window(
                query[:n],
                kv_cache,
                attn_metadata.block_table,
                _masks(STATE["runner"]),
                cu,
                start,
                output[:n].view(n, self.num_heads, self.head_size),
                self.scale,
                most,
                self.sliding_window[0] + 1,
            )
            return output
        o1, lse1 = flash_attn_varlen_func(
            query[:n],
            key_cache,
            value_cache,
            max_seqlen_q=attn_metadata.max_query_len,
            cu_seqlens_q=cu,
            max_seqlen_k=attn_metadata.max_seq_len,
            seqused_k=start,
            softmax_scale=self.scale,
            causal=False,
            block_table=attn_metadata.block_table,
            fa_version=self.vllm_flash_attn_version,
            return_softmax_lse=True,
        )
        tree_part(
            query[:n],
            kv_cache,
            attn_metadata.block_table,
            _masks(STATE["runner"]),
            cu,
            start,
            o1,
            lse1,
            output[:n].view(n, self.num_heads, self.head_size),
            self.scale,
            most,
        )
        return output

    def _accept_tree(self, logits, input_batch, draft_logits=None, invalid_drafts=None):
        if not _is_active():
            return orig_accept(self, logits, input_batch, draft_logits, invalid_drafts)
        dev = logits.device
        K = self.num_speculative_steps
        nr = input_batch.num_reqs
        cu = input_batch.cu_num_logits_np
        qs = input_batch.query_start_loc_np
        if nr == 1 and int(cu[0]) == 0 and int(cu[1]) == K + 1 and int(qs[0]) == 0 and input_batch.req_ids[0] in TREES:
            r0 = input_batch.req_ids[0]
            ent = TREES[r0]
            g, md, is_lin = ent[2], ent[3], (ent[4] if len(ent) > 4 else False)
            out, num, a, b = _REQUEST_SINGLE(input_batch.input_ids, g, logits[: K + 1])
            if md > 0 and not is_lin:
                a1, b1 = a[:md], b[:md]
                for i, cs in _attention_caches(STATE["runner"]):
                    _move_kv_rows(cs, STATE["slots"][i][a1], STATE["slots"][i][b1])
        else:
            top = torch.cat([logits.argmax(-1), torch.full((K + 1,), -1, dtype=torch.long, device=dev)])
            out = torch.full((nr, K + 1), -1, dtype=torch.int64, device=dev)
            num = torch.ones(nr, dtype=torch.int32, device=dev)
            src, dst = [], []
            for i, r in enumerate(input_batch.req_ids[:nr]):
                s, e = int(cu[i]), int(cu[i + 1])
                if e - s == 1 or r not in TREES:
                    out[i, 0] = top[e - 1]
                    continue
                ent = TREES[r]
                g, md, is_lin = ent[2], ent[3], (ent[4] if len(ent) > 4 else False)
                ids = input_batch.input_ids
                raw = ids.index_select(
                    0, (int(qs[i]) + 1 + torch.arange(K, device=dev)).clamp(max=ids.shape[0] - 1)
                )
                out[i], num[i], a, b = _REQUEST(raw, g, top[s : s + K + 1])
                if md > 0 and not is_lin:
                    src.append(int(qs[i]) + a[:md])
                    dst.append(int(qs[i]) + b[:md])
            if src:
                a_cat, b_cat = torch.cat(src), torch.cat(dst)
                for i, cs in _attention_caches(STATE["runner"]):
                    _move_kv_rows(cs, STATE["slots"][i][a_cat], STATE["slots"][i][b_cat])

        num, rej = get_num_sampled_and_rejected(
            num,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu,
        )
        ot, nt, onp, nnp, ev = _acc_host(K, STATE["spec"].drafts.shape[0])
        ot[:nr].copy_(out, non_blocking=True)
        nt[:nr].copy_(num, non_blocking=True)
        ev.record()
        for i, r in enumerate(input_batch.req_ids[:nr]):
            ACCEPTED[r] = (i, ev, onp, nnp)
        return SamplerOutput(
            sampled_token_ids=out,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num,
            num_rejected=rej,
        )

    mr.GPUModelRunner.__init__ = _init_runner_tree
    mr.GPUModelRunner.prepare_attn = _prepare_attn_tree
    DefaultModelState.prepare_inputs = _prepare_inputs_tree
    DefaultModelState.prepare_inputs_embeds = _prepare_inputs_embeds_tree
    fa._make_mm_prefix_mask_mod = _mask_dispatch
    fa.FlashAttentionMetadataBuilder.build = _build_meta_tree
    fa.FlashAttentionImpl.forward = _fa_forward_tree
    rsv2.RejectionSampler.__call__ = _accept_tree
    _APPLIED = True


@torch.inference_mode()
def warmup_tree_kernels(speculator: Any) -> None:
    """Pre-compile `_REQUEST`, `_REQUEST_SINGLE`, `_tree_part`, and `_move_rows_kernel` at startup.

    Eliminates first-request mid-serving Triton/Inductor JIT spikes when switching between
    `c=1` (`nr=1`, `most=128`) and `c>=2` (`nr>1`, `most=17`). Uses tiny scratch tensors
    matching live KV-cache strides/dtypes so real KV caches are never mutated.
    """
    runner = STATE.get("runner")
    if runner is None:
        return
    dev = speculator.device
    if dev.type != "cuda":
        return
    K = int(speculator.num_speculative_steps)
    P = K * K + 2 * K + 1
    W = -(-(K + 1) // 32)
    ids_dtype = getattr(getattr(runner, "input_buffers", None), "input_ids", None)
    id_dt = ids_dtype.dtype if ids_dtype is not None else torch.int32
    vocab = int(runner.vllm_config.model_config.get_vocab_size())
    model_dt = getattr(runner.vllm_config.model_config, "dtype", torch.bfloat16)
    if not isinstance(model_dt, torch.dtype):
        model_dt = torch.bfloat16

    # 1. Warm up torch.compile acceptance graphs (_REQUEST_SINGLE and _REQUEST)
    g_dummy = torch.zeros(P, dtype=torch.int64, device=dev)
    ids_dummy = torch.zeros(K + 1, dtype=id_dt, device=dev)
    logits_dummy = torch.zeros((K + 1, vocab), dtype=model_dt, device=dev)
    _REQUEST_SINGLE(ids_dummy, g_dummy, logits_dummy)
    top_dummy = torch.zeros(K + 1, dtype=torch.int64, device=dev)
    _REQUEST(ids_dummy[:K], g_dummy, top_dummy)

    # 2. Warm up Triton _tree_part (all NB buckets) and _move_rows_kernel (OUT=False/True)
    kv_cfg = getattr(runner, "kv_cache_config", None)
    ctx = getattr(getattr(runner, "compilation_config", None), "static_forward_context", None)
    if kv_cfg is None or not ctx:
        return
    from vllm.v1.kv_cache_interface import AttentionSpec

    H = int(runner.vllm_config.model_config.get_num_attention_heads(runner.vllm_config.parallel_config))
    seen_shapes: set[tuple[int, int, int, torch.dtype]] = set()
    for g in kv_cfg.kv_cache_groups:
        if not isinstance(g.kv_cache_spec, AttentionSpec) or not g.layer_names:
            continue
        c = ctx[g.layer_names[0]].kv_cache
        if c is None or c.ndim != 4 or c.shape[0] == 0:
            continue
        _, KVH, BS, D2 = c.shape
        D = D2 // 2
        sig = (KVH, BS, D2, c.dtype)
        if sig in seen_shapes:
            continue
        seen_shapes.add(sig)

        # Tiny 1-block scratch cache preserving exact LBNHC strides (c[0, :, 0] contiguous)
        dummy_c = torch.zeros((1, BS, KVH, D2), dtype=c.dtype, device=dev).transpose(1, 2)
        if dummy_c.stride()[1:] != c.stride()[1:]:
            dummy_c = c[:1].clone()

        T = K + 1
        q = torch.zeros((T, H, D), dtype=c.dtype, device=dev)
        o1 = torch.zeros((T, H, D), dtype=c.dtype, device=dev)
        out = torch.zeros((T, H, D), dtype=c.dtype, device=dev)
        lse1 = torch.zeros((H, T), dtype=torch.float32, device=dev)
        masks = torch.full((T, W), -1, dtype=torch.int32, device=dev)
        bt = torch.zeros((1, 1), dtype=torch.int32, device=dev)
        cu = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        start = torch.tensor([0], dtype=torch.int32, device=dev)
        scale = float(D ** -0.5)
        for most in sorted({min(17, T), min(33, T), T}):
            tree_part(q, dummy_c, bt, masks, cu, start, o1, lse1, out, scale, most)

        if dummy_c[0, :, 0].is_contiguous() and c.dtype in _DT:
            R = dummy_c[0, :, 0].numel()
            ptrs = torch.tensor([dummy_c.data_ptr()], dtype=torch.int64, device=dev)
            slots = torch.zeros(2, dtype=torch.int64, device=dev)
            buf = torch.empty(2 * R, dtype=c.dtype, device=dev)
            kw = dict(R=R, P2=triton.next_power_of_2(R), BS=BS, DT=_DT[c.dtype])
            for out_flag in (False, True):
                _move_rows_kernel[(1, 2)](
                    ptrs, slots, buf, 2, dummy_c.stride(0), dummy_c.stride(2), OUT=out_flag, **kw
                )
    torch.cuda.synchronize(dev)
