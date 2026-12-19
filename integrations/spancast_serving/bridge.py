"""Multi-request pure-Python cross-vocabulary bridge backed by HF Rust `tokenizers`.

Eliminates any requirement for a custom `cargo build` PyO3 extension while preserving
exact incremental tail re-tokenization (`resplit_tokens`) and prefix-tree layout parity
with `runtime/tree_host/src/lib.rs`.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
import importlib.util
import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from tokenizers import Tokenizer


_TREE_HOST_MOD: Any = False  # False = unchecked, None = unavailable


def _try_load_tree_host() -> Any:
    """Optionally load compiled Rust `tree_host` extension if present (zero hard dependency)."""
    global _TREE_HOST_MOD
    if _TREE_HOST_MOD is not False:
        return _TREE_HOST_MOD
    if os.environ.get("SPANCAST_DISABLE_RUST_BRIDGE", "0") == "1":
        _TREE_HOST_MOD = None
        return None
    try:
        import tree_host as mod  # type: ignore[import-not-found]

        if hasattr(mod, "Bridge") and hasattr(mod.Bridge, "tree_into"):
            _TREE_HOST_MOD = mod
            return mod
    except ImportError:
        pass
    candidates: list[Path] = []
    env_so = os.environ.get("SPANCAST_TREE_HOST_SO")
    if env_so:
        candidates.append(Path(env_so))
    here = Path(__file__).resolve()
    # Check sibling Spancast/runtime/tree_host.so when running from repo checkout
    for parent in here.parents:
        cand = parent / "runtime" / "tree_host.so"
        if cand.is_file():
            candidates.append(cand)
            break
    for so in candidates:
        if not so.is_file():
            continue
        try:
            spec = importlib.util.spec_from_file_location("tree_host", str(so))
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                if hasattr(mod, "Bridge") and hasattr(mod.Bridge, "tree_into"):
                    _TREE_HOST_MOD = mod
                    return mod
        except Exception:
            continue
    _TREE_HOST_MOD = None
    return None


def byte_level_bpe_alphabet() -> dict[str, int]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def strip_bos_dummy_prefix(tok_json: str) -> str:
    """Disable BOS-only Metaspace dummy-prefix insertion/stripping for mid-sequence bridge calls."""
    j = json.loads(tok_json)
    changed = False
    pt = j.get("pre_tokenizer")
    pts = (
        pt.get("pretokenizers", [])
        if isinstance(pt, dict) and pt.get("type") == "Sequence"
        else ([pt] if isinstance(pt, dict) else [])
    )
    for sub in pts:
        if isinstance(sub, dict) and sub.get("type") == "Metaspace" and sub.get("prepend_scheme", "always") != "never":
            sub["prepend_scheme"] = "never"
            changed = True
    if changed:
        dec = j.get("decoder")
        if isinstance(dec, dict) and dec.get("type") == "Sequence":
            dec["decoders"] = [
                d
                for d in dec.get("decoders", [])
                if not (
                    isinstance(d, dict)
                    and d.get("type") == "Strip"
                    and d.get("content") == " "
                    and d.get("start") == 1
                    and d.get("stop") == 0
                )
            ]
        elif isinstance(dec, dict) and dec.get("type") == "Metaspace" and dec.get("prepend_scheme", "always") != "never":
            dec["prepend_scheme"] = "never"
        return json.dumps(j)
    return tok_json


def load_target_tokenizer_for_bridge(target_tokenizer: Any) -> Tokenizer:
    """Extract an isolated Rust-backed `tokenizers.Tokenizer` with mid-sequence Metaspace fixed."""
    if isinstance(target_tokenizer, Tokenizer):
        return Tokenizer.from_str(strip_bos_dummy_prefix(target_tokenizer.to_str()))
    if isinstance(target_tokenizer, (str, Path)):
        p = Path(target_tokenizer)
        if p.is_file():
            return Tokenizer.from_str(strip_bos_dummy_prefix(p.read_text(encoding="utf-8")))
        from transformers import AutoTokenizer

        target_tokenizer = AutoTokenizer.from_pretrained(str(target_tokenizer), trust_remote_code=True)
    if hasattr(target_tokenizer, "backend_tokenizer"):
        return Tokenizer.from_str(strip_bos_dummy_prefix(target_tokenizer.backend_tokenizer.to_str()))
    raise TypeError(
        f"Target tokenizer {type(target_tokenizer).__name__} does not expose a fast `backend_tokenizer`."
    )


def _utf8_char_boundary(s: str, byte_idx: int) -> int:
    """Return the character index corresponding to the largest UTF-8 boundary <= byte_idx."""
    raw = s.encode("utf-8")
    b = min(byte_idx, len(raw))
    while b > 0 and (raw[b] & 0xC0) == 0x80:
        b -= 1
    return len(raw[:b].decode("utf-8"))


def _common_prefix_char_len(a: str, b: str) -> int:
    lim = min(len(a), len(b))
    i = 0
    while i < lim and a[i] == b[i]:
        i += 1
    return i


@dataclass
class _ReqBridgeState:
    tids: list[int] = field(default_factory=list)
    text: str = ""
    ids: list[int] = field(default_factory=list)
    # Character offsets into `text` (Python slices strings by char index, matching HF tokenizers offsets)
    starts: list[int] = field(default_factory=list)


class VocabBridge:
    """Per-request incremental cross-vocabulary bridge between any target LLM and Spancast.

    Uses pure-Python + HF Rust `tokenizers` by default, and automatically accelerates
    per-request commits and 127-node tree packing with the optional compiled `tree_host`
    extension when available.
    """

    def __init__(
        self,
        drafter_tokenizer_path: str | Path,
        target_tokenizer: Any,
        resplit_tokens: int = 8,
        *,
        use_rust_bridge: bool = True,
        rust_threads: int = 8,
    ):
        self.drafter = Tokenizer.from_file(str(drafter_tokenizer_path))
        self.target = load_target_tokenizer_for_bridge(target_tokenizer)
        self.resplit_tokens = int(resplit_tokens)
        self._drafter_json = self.drafter.to_str()
        self._target_json = self.target.to_str()
        self._rust_threads = int(rust_threads)

        ub = byte_level_bpe_alphabet()
        vocab_size = self.drafter.get_vocab_size()
        self.token_bytes: list[bytes] = [
            bytes(ub[c] for c in self.drafter.id_to_token(i)) for i in range(vocab_size)
        ] + [b""]
        self._states: dict[Any, _ReqBridgeState] = {}

        self._tree_host = _try_load_tree_host() if use_rust_bridge else None
        self._rust_bridges: dict[Any, Any] = {}
        self._free_rust_bridges: list[Any] = []
        self._last_tok: dict[Any, int] = {}
        if self._tree_host is not None:
            # Pre-construct one reusable Rust Bridge upfront (avoids ~0.9s tokenizer JSON parse on first request)
            self._free_rust_bridges.append(
                self._tree_host.Bridge(
                    self.token_bytes, self._target_json, self._drafter_json, self._rust_threads
                )
            )

    @property
    def has_rust_bridge(self) -> bool:
        return self._tree_host is not None

    def _get_rust_bridge(self, req_id: Any) -> Any:
        br = self._rust_bridges.get(req_id)
        if br is None:
            if self._free_rust_bridges:
                br = self._free_rust_bridges.pop()
                br.reset()
            else:
                br = self._tree_host.Bridge(
                    self.token_bytes, self._target_json, self._drafter_json, self._rust_threads
                )
            self._rust_bridges[req_id] = br
        return br

    def reset(self, req_id: Any) -> None:
        self._states.pop(req_id, None)
        br = self._rust_bridges.get(req_id)
        if br is not None:
            br.reset()
        self._last_tok.pop(req_id, None)

    def evict(self, req_id: Any) -> None:
        self._states.pop(req_id, None)
        br = self._rust_bridges.pop(req_id, None)
        if br is not None:
            br.reset()
            if len(self._free_rust_bridges) < 16:
                self._free_rust_bridges.append(br)
        self._last_tok.pop(req_id, None)

    def active_requests(self) -> set[Any]:
        if self._tree_host is not None:
            return set(self._rust_bridges.keys()) | set(self._states.keys())
        return set(self._states.keys())

    def last_drafter_token(self, req_id: Any) -> int:
        if req_id in self._last_tok:
            return self._last_tok[req_id]
        st = self._states.get(req_id)
        if st is None or not st.ids:
            return 0
        return st.ids[-1]

    def _commit_tail(self, st: _ReqBridgeState, q_start: int, tail_ids: list[int]) -> tuple[int, int, np.ndarray]:
        q = q_start
        keep_char: int | None = None
        while q > 0:
            q -= 1
            tail_str = self.target.decode(st.tids[q:], skip_special_tokens=False)
            if st.text.endswith(tail_str):
                keep_char = len(st.text) - len(tail_str)
                break

        if keep_char is not None:
            x_tail = st.tids[q:q_start] + tail_ids
            new_tail = self.target.decode(x_tail, skip_special_tokens=False)
            rel = _common_prefix_char_len(st.text[keep_char:], new_tail)
            st.text = st.text[:keep_char] + new_tail
            st.tids = st.tids[:q] + x_tail
            unchanged_char = keep_char + rel
        else:
            st.tids = st.tids[:q_start] + tail_ids
            full = self.target.decode(st.tids, skip_special_tokens=False)
            unchanged_char = _common_prefix_char_len(st.text, full)
            st.text = full

        # Equivalent of Rust `self.starts.partition_point(|&s| s <= l).saturating_sub(resplit)`
        k = max(0, bisect_right(st.starts, unchanged_char) - self.resplit_tokens)
        if k < len(st.starts):
            target_off = st.starts[k]
            while k > 0 and st.starts[k - 1] == target_off:
                k -= 1
            at = target_off
        else:
            while k > 0 and st.starts[k - 1] == unchanged_char:
                k -= 1
            at = unchanged_char

        enc = self.drafter.encode(st.text[at:], add_special_tokens=True)
        new_tail_ids = enc.ids
        h = k + len(new_tail_ids)
        c0 = min(max(0, h - 1), len(st.ids))
        if c0 <= k:
            c = c0
        else:
            lim = c0 - k
            diff = lim
            for j in range(lim):
                if new_tail_ids[j] != st.ids[k + j]:
                    diff = j
                    break
            c = k + diff

        if c < k:
            out_new = st.ids[c:k] + new_tail_ids
        else:
            out_new = new_tail_ids[c - k :]

        st.ids = st.ids[:k] + new_tail_ids
        st.starts = st.starts[:k] + [at + o[0] for o in enc.offsets]
        return h, c, np.asarray(out_new, dtype=np.int64)

    def commit(self, req_id: Any, target_ids: Sequence[int] | np.ndarray) -> tuple[int, int, np.ndarray]:
        """Incrementally commit full `target_ids` for `req_id`. Returns (total_drafter_len, commit_start, new_drafter_ids)."""
        if self._tree_host is not None:
            br = self._get_rust_bridge(req_id)
            h, c, new_arr = br.commit(np.asarray(target_ids, dtype=np.int64), self.resplit_tokens)
            if len(new_arr) > 0:
                self._last_tok[req_id] = int(new_arr[-1])
            return int(h), int(c), new_arr
        st = self._states.setdefault(req_id, _ReqBridgeState())
        tlist = target_ids.tolist() if isinstance(target_ids, np.ndarray) else [int(x) for x in target_ids]
        c_in = min(len(tlist), len(st.tids))
        q_start = c_in
        for i in range(c_in):
            if tlist[i] != st.tids[i]:
                q_start = i
                break
        h, c, out = self._commit_tail(st, q_start, tlist[q_start:])
        if len(out) > 0:
            self._last_tok[req_id] = int(out[-1])
        return h, c, out

    def commit_append(self, req_id: Any, delta_ids: Sequence[int] | np.ndarray) -> tuple[int, int, np.ndarray]:
        """O(delta) append-only commit of newly accepted target tokens for `req_id`."""
        if self._tree_host is not None:
            br = self._get_rust_bridge(req_id)
            h, c, new_arr = br.commit_append(np.asarray(delta_ids, dtype=np.int64), self.resplit_tokens)
            if len(new_arr) > 0:
                self._last_tok[req_id] = int(new_arr[-1])
            return int(h), int(c), new_arr
        st = self._states.setdefault(req_id, _ReqBridgeState())
        dlist = delta_ids.tolist() if isinstance(delta_ids, np.ndarray) else [int(x) for x in delta_ids]
        h, c, out = self._commit_tail(st, len(st.tids), dlist)
        if len(out) > 0:
            self._last_tok[req_id] = int(out[-1])
        return h, c, out

    def decode_drafter_span_to_target(self, req_id: Any, drafter_tokens: Sequence[int], max_target_tokens: int) -> list[int]:
        """Map a single drafted span in Spancast's vocabulary into target LLM token IDs."""
        last = self.last_drafter_token(req_id)
        head_b = self.token_bytes[last]
        body_b = b"".join(self.token_bytes[int(t)] for t in drafter_tokens)
        try:
            head_s = head_b.decode("utf-8")
            full_s = (head_b + body_b).decode("utf-8", errors="replace")
            suffix = full_s[len(head_s) :]
        except UnicodeDecodeError:
            skip = len(head_b.decode("utf-8", errors="replace"))
            full_s = (head_b + body_b).decode("utf-8", errors="replace")
            suffix = full_s[skip:]
        if not suffix:
            return []
        return list(self.target.encode(suffix, add_special_tokens=False).ids[:max_target_tokens])

    def decode_drafter_spans_batch_to_target(
        self,
        req_ids: Sequence[Any],
        drafter_tokens_batch: Sequence[Sequence[int]],
        max_target_tokens: int,
    ) -> list[list[int]]:
        """Batch-map drafted spans for multiple requests via one Rust-parallel `encode_batch` call."""
        suffixes: list[str] = []
        non_empty_idx: list[int] = []
        out: list[list[int]] = [[] for _ in range(len(req_ids))]
        for i, (rid, toks) in enumerate(zip(req_ids, drafter_tokens_batch)):
            last = self.last_drafter_token(rid)
            head_b = self.token_bytes[last]
            body_b = b"".join(self.token_bytes[int(t)] for t in toks)
            try:
                head_len = len(head_b.decode("utf-8"))
            except UnicodeDecodeError:
                head_len = len(head_b.decode("utf-8", errors="replace"))
            suffix = (head_b + body_b).decode("utf-8", errors="replace")[head_len:]
            if suffix:
                suffixes.append(suffix)
                non_empty_idx.append(i)
        if suffixes:
            encs = self.target.encode_batch(suffixes, add_special_tokens=False)
            for idx, enc in zip(non_empty_idx, encs):
                out[idx] = list(enc.ids[:max_target_tokens])
        return out

    def select_texts(
        self,
        req_id: Any,
        paths: np.ndarray,   # (R, L) int64
        values: np.ndarray,  # (R, L) float32
        first: np.ndarray,   # (R,) int64
        budget: int,
        last_tok: int | None = None,
    ) -> list[str]:
        """Select top-budget candidate paths by reach probability and decode their suffixes."""
        R, L = paths.shape
        own = np.concatenate([values[i, int(first[i]) :] for i in range(R)])
        if own.size == 0:
            return []
        k_idx = min(budget, own.size) - 1
        # Descending nth element matching Rust `select_nth_unstable_by(|a,b| b.total_cmp(a))`
        sorted_own = np.sort(own)[::-1]
        thresh = float(sorted_own[k_idx])

        keep = [(float(values[i, int(first[i])]), i) for i in range(R) if float(values[i, int(first[i])]) >= thresh]
        keep.sort(key=lambda x: (-x[0], x[1]))

        head_id = self.last_drafter_token(req_id) if last_tok is None else int(last_tok)
        head_b = self.token_bytes[head_id]
        try:
            head_len = len(head_b.decode("utf-8"))
        except UnicodeDecodeError:
            head_len = len(head_b.decode("utf-8", errors="replace"))

        texts: list[str] = []
        for _, i in keep:
            chunks = [head_b]
            for j in range(L):
                if float(values[i, j]) >= thresh:
                    chunks.append(self.token_bytes[int(paths[i, j])])
            full_s = b"".join(chunks).decode("utf-8", errors="replace")
            texts.append(full_s[head_len:])
        return texts

    def build_target_tree(
        self,
        req_id: Any,
        paths: np.ndarray,
        values: np.ndarray,
        first: np.ndarray,
        budget: int,
        last_tok: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map drafted paths into a depth-first prefix tree `(draft_tokens, parent_indices)` in target vocab."""
        head_id = self.last_drafter_token(req_id) if last_tok is None else int(last_tok)
        if self._tree_host is not None:
            br = self._get_rust_bridge(req_id)
            drafts, info = br.tree(
                np.ascontiguousarray(paths, dtype=np.int64),
                np.ascontiguousarray(values, dtype=np.float32),
                np.ascontiguousarray(first, dtype=np.int64),
                int(budget),
                head_id,
                1 << 30,
                int(budget),
            )
            return np.asarray(drafts, dtype=np.int64), np.asarray(info["parents"], dtype=np.int64)
        texts = self.select_texts(req_id, paths, values, first, budget, last_tok=head_id)
        if not texts:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        encs = self.target.encode_batch(texts, add_special_tokens=False)
        token_seqs = [e.ids for e in encs if e.ids]
        return layout_prefix_tree(token_seqs, budget)

    def value_tree_into(
        self,
        req_id: Any,
        paths: np.ndarray,
        values: np.ndarray,
        first: np.ndarray,
        budget: int,
        sched_k: int,
        base_pos: int,
        out_packed: np.ndarray,
        out_masks: np.ndarray,
        out_pos: np.ndarray,
        out_tok: np.ndarray,
        out_aux: np.ndarray | None = None,
        *,
        last_tok: int | None = None,
    ) -> tuple[int, int]:
        """Zero-copy pack of drafted paths into vLLM tree-verification pinned host buffers.

        Returns `(k, max_depth)` matching `tree_host.Bridge.tree_into` bit-for-bit.
        """
        head_id = self.last_drafter_token(req_id) if last_tok is None else int(last_tok)
        if self._tree_host is not None:
            br = self._get_rust_bridge(req_id)
            k, md = br.tree_into(
                np.ascontiguousarray(paths, dtype=np.int64),
                np.ascontiguousarray(values, dtype=np.float32),
                np.ascontiguousarray(first, dtype=np.int64),
                int(budget),
                head_id,
                1 << 30,
                int(budget),
                int(sched_k),
                int(base_pos),
                out_packed,
                out_masks,
                out_pos,
                out_tok,
                out_aux,
            )
            return int(k), int(md)
        drafts, parents = self.build_target_tree(req_id, paths, values, first, budget, last_tok=head_id)
        return pack_tree_verification_into(
            drafts, parents, int(budget), int(sched_k), int(base_pos),
            out_packed, out_masks, out_pos, out_tok, out_aux,
        )


def pack_tree_verification_into(
    drafts: np.ndarray,
    parents: np.ndarray,
    size: int,
    sched_k: int,
    base_pos: int,
    out_packed: np.ndarray,
    out_masks: np.ndarray,
    out_pos: np.ndarray,
    out_tok: np.ndarray,
    out_aux: np.ndarray | None = None,
) -> tuple[int, int]:
    """Vectorized pure-NumPy exact equivalent of `tree_host.Bridge.tree_into`."""
    k_full = int(len(parents))
    k = min(k_full, int(sched_k))
    words = (size + 1 + 31) // 32

    anc = np.zeros((size, size), dtype=np.uint8)
    dep = np.zeros((size,), dtype=np.int64)
    par = np.full((size,), -1, dtype=np.int64)
    if k_full > 0:
        par[:k_full] = parents
        par_list = parents.tolist()
        for j, p in enumerate(par_list):
            if p >= 0:
                anc[j] = anc[p]
                dep[j] = dep[p] + 1
            else:
                dep[j] = 1
            anc[j, j] = 1
    if k_full < size:
        idx = np.arange(k_full, size)
        anc[idx, idx] = 1

    out_packed[: size * size] = anc.reshape(-1)
    out_packed[size * size : size * size + size] = dep
    out_packed[size * size + size : size * size + 2 * size] = par
    out_packed[size * size + 2 * size] = k

    if k > 0:
        # Pack ancestor bitmask: bit 0 = 1 (root), bit (c + 1) = anc[i, c]
        bit_cols = words * 32
        bits = np.zeros((k, bit_cols), dtype=np.uint8)
        bits[:, 0] = 1
        if k_full > 0:
            bits[:, 1 : 1 + k_full] = anc[:k, :k_full]
        packed_u32 = np.packbits(bits, axis=1, bitorder="little").view(np.uint32)
        out_masks[:k, :words] = packed_u32.view(np.int32)
        out_pos[:k] = base_pos + dep[:k]
        out_tok[:k] = drafts[:k]
        max_depth = int(dep[:k].max())
    else:
        max_depth = 0

    if out_aux is not None and k > 0:
        imax = np.iinfo(np.int32).max
        if k_full > 0:
            a = anc[:k, :k_full]
            padded = np.zeros((k, k_full + 2), dtype=np.int8)
            padded[:, 1 : k_full + 1] = a
            diff = np.diff(padded, axis=1)
            for j in range(k):
                starts = np.flatnonzero(diff[j] == 1)
                ends = np.flatnonzero(diff[j] == -1) - 1
                n_runs = int(starts.size)
                a0 = bool(a[j, 0])
                pre = a0 and n_runs > 1
                middle = min(max(0, n_runs - 1 - int(pre)), 1)
                low = 1 + int(ends[0]) if pre else 0
                high = 1 + int(starts[-1]) if n_runs > 0 else 0
                if middle == 1:
                    r_mid = int(pre)
                    mid0, mid1 = 1 + int(starts[r_mid]), 1 + int(ends[r_mid])
                else:
                    mid0, mid1 = imax, -1
                out_aux[j, 0] = min(max(base_pos + low, -1), imax)
                out_aux[j, 1] = min(max(base_pos + high, -1), imax)
                out_aux[j, 2] = min(max(base_pos + mid0, -1), imax)
                out_aux[j, 3] = min(max(base_pos + mid1, -1), imax)
        else:
            out_aux[:k, 0] = min(max(base_pos, -1), imax)
            out_aux[:k, 1] = min(max(base_pos, -1), imax)
            out_aux[:k, 2] = imax
            out_aux[:k, 3] = min(max(base_pos - 1, -1), imax)

    return k, max_depth


def layout_prefix_tree(token_seqs: list[list[int]], budget: int) -> tuple[np.ndarray, np.ndarray]:
    """Pack candidate target-token paths into a DFS prefix tree capped at `budget` nodes.

    Returns:
      drafts:  (M,) int64 target token IDs (M <= budget)
      parents: (M,) int64 parent indices (-1 for direct children of root)
    """
    # Trie node: (token_id, ordered children dict token_id -> node_idx)
    tokens: list[int] = [-1]  # index 0 is virtual root
    children: list[dict[int, int]] = [{}]
    count = 0

    for seq in token_seqs:
        cur = 0
        for tok in seq:
            nxt = children[cur].get(tok)
            if nxt is None:
                if count >= budget:
                    break
                nxt = len(tokens)
                tokens.append(int(tok))
                children.append({})
                children[cur][int(tok)] = nxt
                count += 1
            cur = nxt
        if count >= budget:
            break

    drafts: list[int] = []
    parents: list[int] = []

    def dfs(node_idx: int, parent_out_idx: int) -> None:
        for child_idx in children[node_idx].values():
            my_out = len(drafts)
            drafts.append(tokens[child_idx])
            parents.append(parent_out_idx)
            dfs(child_idx, my_out)

    dfs(0, -1)
    return np.asarray(drafts, dtype=np.int64), np.asarray(parents, dtype=np.int64)
