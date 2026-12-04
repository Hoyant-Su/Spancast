// The host side of the drafter's tree and of its verification, the per-step work between the drafter's
// captured step and the target's forward: which drafted paths a tree keeps and their texts (algo/shared_drafter/text_chain.py
// value_tree), their encoding by the target's tokenizer, the prefix tree of their target tokens laid out depth first, and
// the arrays of the tree's verification (runtime/tree_verify.py tree); one call per step (Bridge.tree.
// And the work between the target's acceptance and the drafter's step: the committed target tokens as text and that text
// in the drafter's vocabulary, both kept from step to step and redone only near their end (Bridge.commit.
use numpy::array::PyArrayMethods;
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray1, PyReadwriteArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::collections::HashMap;
use std::str::FromStr;
use tokenizers::Tokenizer;

mod retrieval;
use retrieval::{tree_from_paths, RestStore, SamStore};

/// The drafter's vocabulary as bytes (byte-level BPE: a path's text is the concatenation of its tokens' bytes), the
/// target's and the drafter's tokenizers (the serialised tokenizers the Python side uses, so both encode alike) and one
/// sequence's committed state: its target ids, their text, the text's drafter ids and their start offsets (characters);
/// and a pool of `threads` threads of its own for the target's encoding of a tree's texts (the tokenizers library's
/// parallelism switched on within this module only: the engine's process may have it switched off by its environment).
#[pyclass]
struct Bridge {
    pool: rayon::ThreadPool,
    bytes: Vec<Vec<u8>>,
    target: Tokenizer,
    drafter: Tokenizer,
    tids: Vec<u32>,
    text: String,
    ids: Vec<i64>,
    starts: Vec<usize>,
}

fn tokenizer(json: &str, name: &str) -> PyResult<Tokenizer> {
    Tokenizer::from_str(json).map_err(|e| PyValueError::new_err(format!("{} tokenizer: {}", name, e)))
}

fn decoded(t: &Tokenizer, ids: &[u32]) -> PyResult<String> {
    t.decode(ids, false).map_err(|e| PyValueError::new_err(format!("target decoding: {}", e)))
}

impl Bridge {
    fn commit_tail<'py>(&mut self, py: Python<'py>, q_start: usize, tail_ids: &[u32], resplit: usize) -> PyResult<(usize, usize, Bound<'py, numpy::PyArray1<i64>>)> {
        let mut q = q_start;
        let mut keep = None;
        while q > 0 {
            q -= 1;
            let tail = decoded(&self.target, &self.tids[q..])?;
            if self.text.ends_with(&tail) {
                keep = Some(self.text.len() - tail.len());
                break;
            }
        }
        let l = match keep {
            Some(kb) => {
                let mut x_tail: Vec<u32> = Vec::with_capacity((q_start - q) + tail_ids.len());
                x_tail.extend_from_slice(&self.tids[q..q_start]);
                x_tail.extend_from_slice(tail_ids);
                let new_tail = decoded(&self.target, &x_tail)?;
                let old_b = self.text.as_bytes()[kb..].iter();
                let new_b = new_tail.as_bytes().iter();
                let mut rel = old_b.zip(new_b).take_while(|(a, b)| a == b).count();
                while rel > 0 && !new_tail.is_char_boundary(rel) {
                    rel -= 1;
                }
                self.text.truncate(kb);
                self.text.push_str(&new_tail);
                self.tids.truncate(q);
                self.tids.extend_from_slice(&x_tail);
                kb + rel
            }
            None => {
                self.tids.truncate(q_start);
                self.tids.extend_from_slice(tail_ids);
                let full = decoded(&self.target, &self.tids)?;
                let mut lb = self.text.as_bytes().iter().zip(full.as_bytes().iter()).take_while(|(a, b)| a == b).count();
                while lb > 0 && !full.is_char_boundary(lb) {
                    lb -= 1;
                }
                self.text = full;
                lb
            }
        };
        let mut k = self.starts.partition_point(|&s| s <= l).saturating_sub(resplit);
        let at = if k < self.starts.len() {
            let target_off = self.starts[k];
            while k > 0 && self.starts[k - 1] == target_off {
                k -= 1;
            }
            target_off
        } else {
            while k > 0 && self.starts[k - 1] == l {
                k -= 1;
            }
            l
        };
        let e = self.drafter.encode(&self.text[at..], true).map_err(|e| PyValueError::new_err(format!("drafter encoding: {}", e)))?;
        let new_tail_ids = e.get_ids();
        let h = k + new_tail_ids.len();
        let c0 = h.saturating_sub(1).min(self.ids.len());
        let c = if c0 <= k {
            c0
        } else {
            let lim = c0 - k;
            let diff = (0..lim).find(|&j| new_tail_ids[j] as i64 != self.ids[k + j]).unwrap_or(lim);
            k + diff
        };
        let mut out_new = Vec::with_capacity(h - c);
        if c < k {
            out_new.extend_from_slice(&self.ids[c..k]);
            out_new.extend(new_tail_ids.iter().map(|&i| i as i64));
        } else {
            out_new.extend(new_tail_ids[(c - k)..].iter().map(|&i| i as i64));
        }
        self.ids.truncate(k);
        self.ids.extend(new_tail_ids.iter().map(|&i| i as i64));
        self.starts.truncate(k);
        self.starts.extend(e.get_offsets().iter().map(|o| at + o.0));
        Ok((h, c, out_new.into_pyarray(py)))
    }
}

#[pymethods]
impl Bridge {
    #[new]
    fn new(bytes: Vec<Vec<u8>>, target: &str, drafter: &str, threads: usize) -> PyResult<Self> {
        tokenizers::utils::parallelism::set_parallelism(true);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| PyValueError::new_err(format!("thread pool: {}", e)))?;
        Ok(Bridge { pool, bytes, target: tokenizer(target, "target")?, drafter: tokenizer(drafter, "drafter")?, tids: Vec::new(), text: String::new(), ids: Vec::new(), starts: Vec::new() })
    }

    fn reset(&mut self) {
        self.tids.clear();
        self.text.clear();
        self.ids.clear();
        self.starts.clear();
    }

    /// O(delta) incremental commit from full target_ids array.
    fn commit<'py>(&mut self, py: Python<'py>, target_ids: PyReadonlyArray1<i64>, resplit: usize) -> PyResult<(usize, usize, Bound<'py, numpy::PyArray1<i64>>)> {
        let arr = target_ids.as_array();
        let x_len = arr.len();
        let c_in = x_len.min(self.tids.len());
        let q_start = (0..c_in).find(|&i| arr[i] as u32 != self.tids[i]).unwrap_or(c_in);
        let tail_ids: Vec<u32> = (q_start..x_len).map(|i| arr[i] as u32).collect();
        self.commit_tail(py, q_start, &tail_ids, resplit)
    }

    /// Pure O(delta) append-only commit: accepts ONLY the newly accepted target tokens (1..33 ints),
    /// eliminating O(T) Python np.concatenate and O(T) prefix scan on every decode step.
    fn commit_append<'py>(&mut self, py: Python<'py>, delta_ids: PyReadonlyArray1<i64>, resplit: usize) -> PyResult<(usize, usize, Bound<'py, numpy::PyArray1<i64>>)> {
        let arr = delta_ids.as_array();
        let q_start = self.tids.len();
        let tail_ids: Vec<u32> = arr.iter().map(|&t| t as u32).collect();
        self.commit_tail(py, q_start, &tail_ids, resplit)
    }

    /// One step's tree in the target's tokens: the texts select_texts keeps, encoded by the target's tokenizer (no special
    /// tokens), laid out as a prefix tree of at most `budget` nodes (layout) with its verification arrays padded to `size`
    /// (verification). Returns the drafts and the arrays (with the parents).
    fn tree<'py>(&self, py: Python<'py>, paths: PyReadonlyArray2<i64>, values: PyReadonlyArray2<f32>, first: PyReadonlyArray1<i64>, budget: usize, last: i64, switches: usize, size: usize) -> PyResult<(Bound<'py, numpy::PyArray1<i64>>, Bound<'py, PyDict>)> {
        let texts = self.select_texts(paths, values, first, budget, last);
        let enc = py.allow_threads(|| self.pool.install(|| self.target.encode_batch_fast(texts, false))).map_err(|e| PyValueError::new_err(format!("target encoding: {}", e)))?;
        let ids: Vec<Vec<i64>> = enc.iter().map(|e| e.get_ids().iter().map(|&i| i as i64).collect()).collect();
        let (drafts, parents) = layout(ids, budget, switches);
        let d = verification(py, parents.clone(), size)?;
        d.set_item("parents", parents.into_pyarray(py))?;
        Ok((drafts.into_pyarray(py), d))
    }

    /// Zero-copy in-place tree layout directly into pre-allocated pinned host buffers for runtime/tree_verify_runner.py:
    /// eliminates PyDict allocation, 8 heap NumPy arrays, and Python/NumPy buffer copies per verification step.
    /// Returns (k, max_depth).
    #[pyo3(signature = (paths, values, first, budget, last, switches, size, sched_k, base_pos, out_packed, out_masks, out_pos, out_tok, out_aux=None))]
    fn tree_into<'py>(
        &self,
        py: Python<'py>,
        paths: PyReadonlyArray2<i64>,
        values: PyReadonlyArray2<f32>,
        first: PyReadonlyArray1<i64>,
        budget: usize,
        last: i64,
        switches: usize,
        size: usize,
        sched_k: usize,
        base_pos: i64,
        mut out_packed: PyReadwriteArray1<i64>,
        mut out_masks: PyReadwriteArray2<i32>,
        out_pos: Bound<'py, PyAny>,
        out_tok: Bound<'py, PyAny>,
        mut out_aux: Option<PyReadwriteArray2<i32>>,
    ) -> PyResult<(usize, i64)> {
        let texts = self.select_texts(paths, values, first, budget, last);
        let (drafts, parents) = py.allow_threads(|| -> Result<(Vec<i64>, Vec<i64>), String> {
            let enc = self.pool.install(|| self.target.encode_batch_fast(texts, false)).map_err(|e| format!("target encoding: {}", e))?;
            let ids: Vec<Vec<i64>> = enc.iter().map(|e| e.get_ids().iter().map(|&i| i as i64).collect()).collect();
            Ok(layout(ids, budget, switches))
        }).map_err(PyValueError::new_err)?;

        let k_full = parents.len();
        let k = k_full.min(sched_k);
        let words = (size + 1 + 31) / 32;

 // Bitmask ancestor representation (1 bit per node in 0..k_full) — 64x smaller than Vec<Vec<bool>>
        let anc_words = (k_full + 63) / 64;
        let mut anc = vec![0u64; k_full * anc_words];
        let mut dep = vec![1i64; k_full];
        for j in 0..k_full {
            if parents[j] >= 0 {
                let p = parents[j] as usize;
                dep[j] = dep[p] + 1;
                for w in 0..anc_words {
                    anc[j * anc_words + w] = anc[p * anc_words + w];
                }
            }
            anc[j * anc_words + (j >> 6)] |= 1u64 << (j & 63);
        }

 // Write out_packed (size * size + 2 * size + 1)
        {
            let p_slice = out_packed.as_slice_mut().map_err(|_| PyValueError::new_err("out_packed must be contiguous"))?;
            for i in 0..size {
                let row = i * size;
                if i < k_full {
                    let arow = &anc[i * anc_words..(i + 1) * anc_words];
                    for c in 0..k_full {
                        p_slice[row + c] = ((arow[c >> 6] >> (c & 63)) & 1) as i64;
                    }
                    for c in k_full..size {
                        p_slice[row + c] = 0;
                    }
                    p_slice[size * size + i] = dep[i];
                    p_slice[size * size + size + i] = parents[i];
                } else {
                    for c in 0..size {
                        p_slice[row + c] = (i == c) as i64;
                    }
                    p_slice[size * size + i] = 0;
                    p_slice[size * size + size + i] = -1;
                }
            }
            p_slice[size * size + 2 * size] = k as i64;
        }

 // Write out_masks (k, words)
        {
            let mut m_arr = out_masks.as_array_mut();
            for i in 0..k {
                for w in 0..words {
                    m_arr[[i, w]] = 0;
                }
                m_arr[[i, 0]] = 1;
                let arow = &anc[i * anc_words..(i + 1) * anc_words];
                for c in 0..k_full {
                    if ((arow[c >> 6] >> (c & 63)) & 1) != 0 {
                        let bit = c + 1;
                        m_arr[[i, bit >> 5]] |= 1i32 << (bit & 31);
                    }
                }
            }
        }

 // Write out_pos (base_pos + depth[:k]) and out_tok (drafts[:k]) supporting both int32 and int64 engine buffers
        if let Ok(mut pos64) = out_pos.extract::<PyReadwriteArray1<i64>>() {
            let mut pa = pos64.as_array_mut();
            for i in 0..k { pa[i] = base_pos + dep[i]; }
        } else if let Ok(mut pos32) = out_pos.extract::<PyReadwriteArray1<i32>>() {
            let mut pa = pos32.as_array_mut();
            for i in 0..k { pa[i] = (base_pos + dep[i]) as i32; }
        } else {
            return Err(PyValueError::new_err("out_pos must be int32 or int64 1D array"));
        }

        if let Ok(mut tok64) = out_tok.extract::<PyReadwriteArray1<i64>>() {
            let mut ta = tok64.as_array_mut();
            for i in 0..k { ta[i] = drafts[i]; }
        } else if let Ok(mut tok32) = out_tok.extract::<PyReadwriteArray1<i32>>() {
            let mut ta = tok32.as_array_mut();
            for i in 0..k { ta[i] = drafts[i] as i32; }
        } else {
            return Err(PyValueError::new_err("out_tok must be int32 or int64 1D array"));
        }

 // Optional non-uniform aux runs (low, high, mid0, mid1) clipped to [-1, i32::MAX]
        if let Some(ref mut aux_rw) = out_aux {
            let mut aux_a = aux_rw.as_array_mut();
            let imax = i32::MAX as i64;
            for j in 0..k {
                let arow = &anc[j * anc_words..(j + 1) * anc_words];
                let mut runs: [(usize, usize); 8] = [(0, 0); 8];
                let mut n_runs = 0usize;
                let mut in_run = false;
                let mut cur_s = 0usize;
                for c in 0..k_full {
                    let bit = ((arow[c >> 6] >> (c & 63)) & 1) != 0;
                    if bit && !in_run {
                        cur_s = c;
                        in_run = true;
                    } else if !bit && in_run {
                        if n_runs < 8 { runs[n_runs] = (cur_s, c - 1); n_runs += 1; }
                        in_run = false;
                    }
                }
                if in_run && n_runs < 8 {
                    runs[n_runs] = (cur_s, k_full - 1);
                    n_runs += 1;
                }
                let a0 = (arow[0] & 1) != 0;
                let pre = a0 && n_runs > 1;
                let middle = (n_runs.saturating_sub(1 + pre as usize)).min(1);
                let low = if pre { 1 + runs[0].1 as i64 } else { 0 };
                let high = 1 + runs[n_runs - 1].0 as i64;
                let (mid0, mid1) = if middle == 1 {
                    let (s, e) = runs[pre as usize];
                    (1 + s as i64, 1 + e as i64)
                } else {
                    (imax, -1i64)
                };
                aux_a[[j, 0]] = (base_pos + low).clamp(-1, imax) as i32;
                aux_a[[j, 1]] = (base_pos + high).clamp(-1, imax) as i32;
                aux_a[[j, 2]] = (base_pos + mid0).clamp(-1, imax) as i32;
                aux_a[[j, 3]] = (base_pos + mid1).clamp(-1, imax) as i32;
            }
        }

        let md = if k > 0 { dep[..k].iter().copied().max().unwrap_or(0) } else { 0 };
        Ok((k, md))
    }

    /// The texts of the paths a tree of `budget` nodes keeps: paths (R, L) of drafter tokens, values (R, L) every slot's
    /// reach probability, first (R,) each path's first own slot (the slots before it are its parent's). The `budget` own
    /// nodes of highest reach probability are kept (values fall along a path, so each path keeps a prefix); the paths in
    /// order of the value of their first own node (ties by index); each text after the committed text's last token `last`.
    fn select_texts(&self, paths: PyReadonlyArray2<i64>, values: PyReadonlyArray2<f32>, first: PyReadonlyArray1<i64>, budget: usize, last: i64) -> Vec<String> {
        let (p, v, f) = (paths.as_array(), values.as_array(), first.as_array());
        let (r, l) = p.dim();
        let mut own: Vec<f32> = Vec::with_capacity(r * l);
        for i in 0..r {
            for j in f[i] as usize..l {
                own.push(v[[i, j]]);
            }
        }
        let k_idx = budget.min(own.len()) - 1;
        own.select_nth_unstable_by(k_idx, |a, b| b.total_cmp(a));
        let t = own[k_idx];
        let mut keep: Vec<(f32, usize)> = (0..r).filter(|&i| v[[i, f[i] as usize]] >= t).map(|i| (v[[i, f[i] as usize]], i)).collect();
        keep.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let head = &self.bytes[last as usize];
        let head_utf8 = std::str::from_utf8(head).ok();
        let skip = if head_utf8.is_some() { 0 } else { String::from_utf8_lossy(head).chars().count() };
        let mut buf: Vec<u8> = Vec::with_capacity(head.len() + l * 8);
        keep.iter()
            .map(|&(_, i)| {
                buf.clear();
                buf.extend_from_slice(head);
                for j in 0..l {
                    if v[[i, j]] >= t {
                        buf.extend_from_slice(&self.bytes[p[[i, j]] as usize]);
                    }
                }
                if let (Some(_), Ok(s)) = (head_utf8, std::str::from_utf8(&buf)) {
                    s[head.len()..].to_owned()
                } else {
                    let sk = if let Some(hs) = head_utf8 { hs.chars().count() } else { skip };
                    String::from_utf8_lossy(&buf).chars().skip(sk).collect()
                }
            })
            .collect()
    }
}


/// The prefix tree of target-token paths added in their order (at most `budget` nodes), laid out depth first with every
/// node's first child first, a path leaving a first child at most `switches` times (the runs of slots the verification
/// mask holds): the drafts and every draft's parent (-1: the root).
#[pyfunction]
pub(crate) fn layout(paths: Vec<Vec<i64>>, budget: usize, switches: usize) -> (Vec<i64>, Vec<i64>) {
    let mut node: HashMap<(usize, i64), usize> = HashMap::new();
    let mut tok: Vec<i64> = Vec::new();
    let mut kids: Vec<Vec<usize>> = vec![Vec::new()];
    'paths: for r in &paths {
        let mut at = 0usize;
        for &t in r {
            at = match node.get(&(at, t)) {
                Some(&n) => n,
                None => {
                    if tok.len() == budget {
                        continue 'paths;
                    }
                    tok.push(t);
                    kids.push(Vec::new());
                    let n = tok.len();
                    kids[at].push(n);
                    node.insert((at, t), n);
                    n
                }
            };
        }
    }
    let (mut drafts, mut parents) = (Vec::with_capacity(tok.len()), Vec::with_capacity(tok.len()));
    let mut stack: Vec<(usize, i64, usize)> = kids[0].iter().enumerate().rev().map(|(j, &c)| (c, -1, (j > 0) as usize)).collect();
    while let Some((v, par, sw)) = stack.pop() {
        let i = drafts.len() as i64;
        drafts.push(tok[v - 1]);
        parents.push(par);
        for (j, &c) in kids[v].iter().enumerate().rev() {
            let s = sw + (j > 0) as usize;
            if s <= switches {
                stack.push((c, i, s));
            }
        }
    }
    (drafts, parents)
}

/// The arrays of a tree's verification (runtime/tree_verify.py): parents of the drafts laid out depth first (every node
/// after its parent), padded to `size`. Every draft's depth; its ancestors-or-self as at most three runs of slots relative
/// to the root's slot: a prefix of the main chain (up to `low`, the root alone when 0), the part of the branch it leaves
/// (`mid0` ... `mid1`, empty when it leaves the main chain), its own branch from `high`; and the acceptance's inputs in one
/// array: ancestors (size * size), depths, parents, the number of drafts.
#[pyfunction]
pub(crate) fn verification<'py>(py: Python<'py>, parents: Vec<i64>, size: usize) -> PyResult<Bound<'py, PyDict>> {
    let k = parents.len();
    let mut anc = vec![vec![false; k]; k];
    let mut dep = vec![1i64; k];
    for j in 0..k {
        if parents[j] >= 0 {
            let p = parents[j] as usize;
            dep[j] = dep[p] + 1;
            let row = anc[p].clone();
            anc[j] = row;
        }
        anc[j][j] = true;
    }
    let (mut low, mut high, mut mid0, mut mid1) = (vec![0i64; k], vec![0i64; k], vec![i32::MAX as i64; k], vec![-1i64; k]);
    for j in 0..k {
        let a = &anc[j];
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for c in 0..k {
            if a[c] && (c == 0 || !a[c - 1]) {
                runs.push((c, c));
            }
            if a[c] && (c + 1 == k || !a[c + 1]) {
                runs.last_mut().unwrap().1 = c;
            }
        }
 // the runs describe a draft's ancestors only in trees of at most two levels of branches (the masks of
 // runtime/tree_verify.py, whose layout keeps to them); deeper trees are verified by the ancestor matrix (packed)
 // under the bit masks of runtime/tree_verify_runner.py, and their runs here keep the prefix, the first middle run and
 // the own branch
        let n = runs.len();
        let pre = a[0] && n > 1;
        let middle = (n - 1 - pre as usize).min(1);
        if pre {
            low[j] = 1 + runs[0].1 as i64;
        }
        high[j] = 1 + runs[n - 1].0 as i64;
        if middle == 1 {
            let (s, e) = runs[pre as usize];
            mid0[j] = 1 + s as i64;
            mid1[j] = 1 + e as i64;
        }
    }
        let mut packed = vec![0i64; size * size + 2 * size + 1];
        for i in 0..size {
            for c in 0..size {
                packed[i * size + c] = if i < k && c < k { anc[i][c] as i64 } else { (i == c) as i64 };
            }
            packed[size * size + i] = if i < k { dep[i] } else { 0 };
            packed[size * size + size + i] = if i < k { parents[i] } else { -1 };
        }
        packed[size * size + 2 * size] = k as i64;
        let words = (size + 1 + 31) / 32;
        let mut masks = vec![0i32; k * words];
        for i in 0..k {
            masks[i * words] = 1;
            for c in 0..k {
                if anc[i][c] {
                    let bit = c + 1;
                    masks[i * words + bit / 32] |= 1i32 << (bit % 32);
                }
            }
        }
        let mut depth = dep.clone();
        depth.resize(size, 0);
        let d = PyDict::new(py);
        d.set_item("depth", depth.into_pyarray(py))?;
        d.set_item("low", low.into_pyarray(py))?;
        d.set_item("high", high.into_pyarray(py))?;
        d.set_item("mid0", mid0.into_pyarray(py))?;
        d.set_item("mid1", mid1.into_pyarray(py))?;
        d.set_item("packed", packed.into_pyarray(py))?;
        d.set_item("masks", masks.into_pyarray(py).reshape([k, words])?)?;
        Ok(d)
}

/// Zero-GIL parallel batch window gather for packed training streams (uint16 / int32 / int64 -> contiguous int64 (B, L)).
#[pyfunction]
fn gather_windows_i64<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    offsets: Vec<usize>,
    length: usize,
    mut out: PyReadwriteArray2<i64>,
) -> PyResult<()> {
    let b = arrays.len();
    if offsets.len() != b {
        return Err(PyValueError::new_err("arrays and offsets length mismatch"));
    }
    enum SliceRef {
        U16(*const u16, usize),
        I32(*const i32, usize),
        U32(*const u32, usize),
        I64(*const i64, usize),
    }
    unsafe impl Send for SliceRef {}
    unsafe impl Sync for SliceRef {}

    let mut refs: Vec<SliceRef> = Vec::with_capacity(b);
    for (arr_any, &off) in arrays.iter().zip(offsets.iter()) {
        if let Ok(a) = arr_any.extract::<PyReadonlyArray1<u16>>() {
            let s = a.as_slice().map_err(|_| PyValueError::new_err("non-contiguous u16 stream"))?;
            if off + length > s.len() { return Err(PyValueError::new_err("window out of bounds")); }
            refs.push(SliceRef::U16(unsafe { s.as_ptr().add(off) }, length));
        } else if let Ok(a) = arr_any.extract::<PyReadonlyArray1<i32>>() {
            let s = a.as_slice().map_err(|_| PyValueError::new_err("non-contiguous i32 stream"))?;
            if off + length > s.len() { return Err(PyValueError::new_err("window out of bounds")); }
            refs.push(SliceRef::I32(unsafe { s.as_ptr().add(off) }, length));
        } else if let Ok(a) = arr_any.extract::<PyReadonlyArray1<u32>>() {
            let s = a.as_slice().map_err(|_| PyValueError::new_err("non-contiguous u32 stream"))?;
            if off + length > s.len() { return Err(PyValueError::new_err("window out of bounds")); }
            refs.push(SliceRef::U32(unsafe { s.as_ptr().add(off) }, length));
        } else if let Ok(a) = arr_any.extract::<PyReadonlyArray1<i64>>() {
            let s = a.as_slice().map_err(|_| PyValueError::new_err("non-contiguous i64 stream"))?;
            if off + length > s.len() { return Err(PyValueError::new_err("window out of bounds")); }
            refs.push(SliceRef::I64(unsafe { s.as_ptr().add(off) }, length));
        } else {
            return Err(PyValueError::new_err("unsupported stream dtype for gather_windows_i64"));
        }
    }

    let out_slice = out.as_slice_mut().map_err(|_| PyValueError::new_err("out must be contiguous"))?;
    if out_slice.len() != b * length {
        return Err(PyValueError::new_err("out shape mismatch"));
    }
    py.allow_threads(|| {
        out_slice.par_chunks_mut(length).enumerate().for_each(|(i, dst)| {
            match refs[i] {
                SliceRef::U16(ptr, len) => {
                    let src = unsafe { std::slice::from_raw_parts(ptr, len) };
                    for j in 0..len { dst[j] = src[j] as i64; }
                }
                SliceRef::I32(ptr, len) => {
                    let src = unsafe { std::slice::from_raw_parts(ptr, len) };
                    for j in 0..len { dst[j] = src[j] as i64; }
                }
                SliceRef::U32(ptr, len) => {
                    let src = unsafe { std::slice::from_raw_parts(ptr, len) };
                    for j in 0..len { dst[j] = src[j] as i64; }
                }
                SliceRef::I64(ptr, len) => {
                    let src = unsafe { std::slice::from_raw_parts(ptr, len) };
                    dst.copy_from_slice(src);
                }
            }
        });
    });
    Ok(())
}

#[pymodule]
fn tree_host(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Bridge>()?;
    m.add_class::<RestStore>()?;
    m.add_class::<SamStore>()?;
    m.add_function(wrap_pyfunction!(layout, m)?)?;
    m.add_function(wrap_pyfunction!(verification, m)?)?;
    m.add_function(wrap_pyfunction!(tree_from_paths, m)?)?;
    m.add_function(wrap_pyfunction!(gather_windows_i64, m)?)?;
    Ok(())
}
