use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};

use crate::{layout, verification};

pub fn pack_tree<'py>(
    py: Python<'py>,
    mut paths: Vec<Vec<i64>>,
    fallback_tok: i64,
    budget: usize,
    switches: usize,
    size: usize,
) -> PyResult<(Bound<'py, numpy::PyArray1<i64>>, Bound<'py, PyDict>)> {
    if paths.is_empty() || paths.iter().all(|p| p.is_empty()) {
        paths = vec![vec![fallback_tok]];
    }
    let (mut drafts, mut parents) = layout(paths, budget, switches);
    if drafts.is_empty() {
        drafts.push(fallback_tok);
        parents.push(-1);
    }
    let d = verification(py, parents.clone(), size)?;
    d.set_item("parents", parents.into_pyarray(py))?;
    Ok((drafts.into_pyarray(py), d))
}

#[pyfunction]
pub fn tree_from_paths<'py>(
    py: Python<'py>,
    paths: Vec<Vec<i64>>,
    fallback_tok: i64,
    budget: usize,
    switches: usize,
    size: usize,
) -> PyResult<(Bound<'py, numpy::PyArray1<i64>>, Bound<'py, PyDict>)> {
    pack_tree(py, paths, fallback_tok, budget, switches, size)
}

#[pyclass]
pub struct RestStore {
    data: Vec<i32>,
    sa: Vec<u32>,
}

#[pymethods]
impl RestStore {
    #[staticmethod]
    fn build(tokens: PyReadonlyArray1<i32>, path: &str, threads: usize) -> PyResult<()> {
        let data: Vec<i32> = tokens.as_slice()?.to_vec();
        let n = data.len();
        let mut sa: Vec<u32> = (0..n as u32).filter(|&i| data[i as usize] >= 0).collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| PyValueError::new_err(format!("thread pool: {}", e)))?;
        let cmp_depth = 64usize;
        pool.install(|| {
            sa.par_sort_unstable_by(|&a, &b| {
                let (ia, ib) = (a as usize, b as usize);
                let sa_slice = &data[ia..(ia + cmp_depth).min(n)];
                let sb_slice = &data[ib..(ib + cmp_depth).min(n)];
                sa_slice.cmp(sb_slice).then_with(|| ia.cmp(&ib))
            });
        });
        let mut out = BufWriter::new(
            File::create(path).map_err(|e| PyValueError::new_err(format!("create {}: {}", path, e)))?,
        );
        out.write_all(&(n as u64).to_le_bytes()).map_err(|e| PyValueError::new_err(e.to_string()))?;
        out.write_all(&(sa.len() as u64).to_le_bytes()).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let data_bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, n * 4) };
        let sa_bytes = unsafe { std::slice::from_raw_parts(sa.as_ptr() as *const u8, sa.len() * 4) };
        out.write_all(data_bytes).map_err(|e| PyValueError::new_err(e.to_string()))?;
        out.write_all(sa_bytes).map_err(|e| PyValueError::new_err(e.to_string()))?;
        out.flush().map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    #[new]
    fn new(path: &str) -> PyResult<Self> {
        let mut rdr = BufReader::new(
            File::open(path).map_err(|e| PyValueError::new_err(format!("open {}: {}", path, e)))?,
        );
        let mut hdr = [0u8; 16];
        rdr.read_exact(&mut hdr).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let n = u64::from_le_bytes(hdr[0..8].try_into().unwrap()) as usize;
        let m = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
        let mut data = vec![0i32; n];
        let mut sa = vec![0u32; m];
        unsafe {
            let db = std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut u8, n * 4);
            let sb = std::slice::from_raw_parts_mut(sa.as_mut_ptr() as *mut u8, m * 4);
            rdr.read_exact(db).map_err(|e| PyValueError::new_err(e.to_string()))?;
            rdr.read_exact(sb).map_err(|e| PyValueError::new_err(e.to_string()))?;
        }
        Ok(RestStore { data, sa })
    }

    #[allow(clippy::too_many_arguments)]
    fn query<'py>(
        &self,
        py: Python<'py>,
        context: PyReadonlyArray1<i64>,
        max_span: usize,
        min_span: usize,
        max_matches: usize,
        cont_len: usize,
        budget: usize,
        switches: usize,
        size: usize,
    ) -> PyResult<(Bound<'py, numpy::PyArray1<i64>>, Bound<'py, PyDict>)> {
        let ctx_arr = context.as_array();
        let clen = ctx_arr.len();
        let fallback = if clen > 0 { ctx_arr[clen - 1] } else { 0 };
        let tail_len = max_span.min(clen);
        let tail: Vec<i32> = (clen - tail_len..clen).map(|i| ctx_arr[i] as i32).collect();
        let n = self.data.len();
        let mut paths: Vec<Vec<i64>> = Vec::new();

        for span in (min_span..=tail.len()).rev() {
            let q = &tail[tail.len() - span..];
            let lo = self.sa.partition_point(|&idx| {
                let s = idx as usize;
                &self.data[s..(s + span).min(n)] < q
            });
            let hi = lo
                + self.sa[lo..].partition_point(|&idx| {
                    let s = idx as usize;
                    s + span <= n && &self.data[s..s + span] == q
                });
            if hi > lo {
                let total = hi - lo;
                let take = total.min(max_matches);
                let stride = (total / take).max(1);
                let mut counts: HashMap<&[i32], u32> = HashMap::new();
                for m in 0..take {
                    let start = self.sa[lo + m * stride] as usize + span;
                    let max_end = (start + cont_len).min(n);
                    let mut end = start;
                    while end < max_end && self.data[end] >= 0 {
                        end += 1;
                        *counts.entry(&self.data[start..end]).or_insert(0) += 1;
                    }
                }
                if !counts.is_empty() {
                    let mut ranked: Vec<(&[i32], u32)> = counts.into_iter().collect();
                    ranked.sort_unstable_by(|a, b| {
                        b.1.cmp(&a.1)
                            .then_with(|| a.0.len().cmp(&b.0.len()))
                            .then_with(|| a.0.cmp(b.0))
                    });
                    ranked.truncate(budget);
                    paths = ranked
                        .into_iter()
                        .map(|(sl, _)| sl.iter().map(|&t| t as i64).collect())
                        .collect();
                    break;
                }
            }
        }
        pack_tree(py, paths, fallback, budget, switches, size)
    }
}

struct DynSam {
    len: Vec<u32>,
    link: Vec<i32>,
    trans: Vec<HashMap<i32, u32>>,
    occ: Vec<u32>,
    last: u32,
    synced: Vec<i32>,
    cur_stat: u32,
    len_stat: u32,
}

impl DynSam {
    fn new() -> Self {
        DynSam {
            len: vec![0],
            link: vec![-1],
            trans: vec![HashMap::new()],
            occ: vec![0],
            last: 0,
            synced: Vec::new(),
            cur_stat: 0,
            len_stat: 0,
        }
    }

    fn extend(&mut self, tok: i32) {
        let mut p = self.last as i32;
        if let Some(&q) = self.trans[p as usize].get(&tok) {
            if self.len[p as usize] + 1 == self.len[q as usize] {
                self.last = q;
                self.occ[q as usize] += 1;
                return;
            }
            let clone = self.len.len() as u32;
            self.len.push(self.len[p as usize] + 1);
            let q_trans = self.trans[q as usize].clone();
            self.trans.push(q_trans);
            let q_link = self.link[q as usize];
            self.link.push(q_link);
            self.occ.push(self.occ[q as usize] + 1);
            while p >= 0 && self.trans[p as usize].get(&tok) == Some(&q) {
                self.trans[p as usize].insert(tok, clone);
                p = self.link[p as usize];
            }
            self.link[q as usize] = clone as i32;
            self.last = clone;
            return;
        }
        let cur = self.len.len() as u32;
        self.len.push(self.len[self.last as usize] + 1);
        self.trans.push(HashMap::new());
        self.link.push(0);
        self.occ.push(1);
        while p >= 0 && !self.trans[p as usize].contains_key(&tok) {
            self.trans[p as usize].insert(tok, cur);
            p = self.link[p as usize];
        }
        if p == -1 {
            self.link[cur as usize] = 0;
        } else {
            let q = self.trans[p as usize][&tok];
            if self.len[p as usize] + 1 == self.len[q as usize] {
                self.link[cur as usize] = q as i32;
            } else {
                let clone = self.len.len() as u32;
                self.len.push(self.len[p as usize] + 1);
                let q_trans = self.trans[q as usize].clone();
                self.trans.push(q_trans);
                let q_link = self.link[q as usize];
                self.link.push(q_link);
                self.occ.push(self.occ[q as usize] + 1);
                while p >= 0 && self.trans[p as usize].get(&tok) == Some(&q) {
                    self.trans[p as usize].insert(tok, clone);
                    p = self.link[p as usize];
                }
                self.link[q as usize] = clone as i32;
                self.link[cur as usize] = clone as i32;
            }
        }
        self.last = cur;
    }

    fn expand_beam(&self, start: u32, cont_len: usize, beam_width: usize) -> Vec<Vec<i64>> {
        if start == 0 && self.len.len() <= 1 {
            return Vec::new();
        }
        let mut beam: Vec<(u32, u64, Vec<i64>)> = vec![(start, u64::MAX, Vec::new())];
        let mut completed: Vec<(u64, Vec<i64>)> = Vec::new();
        for _ in 0..cont_len {
            let mut next_beam: Vec<(u32, u64, Vec<i64>)> = Vec::new();
            for &(st, score, ref pref) in &beam {
                let edges = &self.trans[st as usize];
                if edges.is_empty() {
                    if !pref.is_empty() {
                        completed.push((score, pref.clone()));
                    }
                    continue;
                }
                let mut sorted_edges: Vec<(i32, u32, u32)> = edges
                    .iter()
                    .map(|(&tok, &to)| (tok, to, self.occ[to as usize]))
                    .collect();
                sorted_edges.sort_unstable_by(|a, b| b.2.cmp(&a.2).then_with(|| b.1.cmp(&a.1)));
                for (rank, (tok, to, occ)) in sorted_edges.into_iter().take(beam_width).enumerate() {
                    let mut p = pref.clone();
                    p.push(tok as i64);
                    let next_score = if score == u64::MAX {
                        ((occ as u64) << 32) | ((beam_width - rank) as u64)
                    } else {
                        score.min(((occ as u64) << 32) | ((beam_width - rank) as u64))
                    };
                    next_beam.push((to, next_score, p));
                }
            }
            if next_beam.is_empty() {
                break;
            }
            next_beam.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));
            next_beam.truncate(beam_width);
            beam = next_beam;
        }
        for (_, sc, p) in beam {
            if !p.is_empty() {
                completed.push((sc, p));
            }
        }
        completed.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.len().cmp(&a.1.len())));
        completed.into_iter().map(|(_, p)| p).collect()
    }
}

#[pyclass]
pub struct SamStore {
    len: Vec<u32>,
    link: Vec<i32>,
    head: Vec<u32>,
    edge_tok: Vec<i32>,
    edge_to: Vec<u32>,
    edge_occ: Vec<u32>,
    sessions: HashMap<String, DynSam>,
}

impl SamStore {
    fn step_static(&self, mut st: u32, mut l: u32, tok: i32) -> (u32, u32) {
        loop {
            if let Some(to) = self.find_edge(st, tok) {
                return (to, l + 1);
            }
            let lk = self.link[st as usize];
            if lk < 0 {
                return (0, 0);
            }
            st = lk as u32;
            l = self.len[st as usize];
        }
    }

    fn find_edge(&self, st: u32, tok: i32) -> Option<u32> {
        let s = self.head[st as usize] as usize;
        let e = self.head[st as usize + 1] as usize;
        for i in s..e {
            if self.edge_tok[i] == tok {
                return Some(self.edge_to[i]);
            }
        }
        None
    }

    fn expand_static(&self, start: u32, cont_len: usize, beam_width: usize) -> Vec<Vec<i64>> {
        if start == 0 {
            return Vec::new();
        }
        let mut beam: Vec<(u32, u64, Vec<i64>)> = vec![(start, u64::MAX, Vec::new())];
        let mut completed: Vec<(u64, Vec<i64>)> = Vec::new();
        for _ in 0..cont_len {
            let mut next_beam: Vec<(u32, u64, Vec<i64>)> = Vec::new();
            for &(st, score, ref pref) in &beam {
                let s = self.head[st as usize] as usize;
                let e = self.head[st as usize + 1] as usize;
                if s == e {
                    if !pref.is_empty() {
                        completed.push((score, pref.clone()));
                    }
                    continue;
                }
                let take = (e - s).min(beam_width);
                for i in s..s + take {
                    let mut p = pref.clone();
                    p.push(self.edge_tok[i] as i64);
                    let occ = self.edge_occ[i] as u64;
                    let rank_bonus = (take - (i - s)) as u64;
                    let sc = (occ << 16) | rank_bonus;
                    let next_score = if score == u64::MAX { sc } else { score.min(sc) };
                    next_beam.push((self.edge_to[i], next_score, p));
                }
            }
            if next_beam.is_empty() {
                break;
            }
            next_beam.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));
            next_beam.truncate(beam_width);
            beam = next_beam;
        }
        for (_, sc, p) in beam {
            if !p.is_empty() {
                completed.push((sc, p));
            }
        }
        completed.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.len().cmp(&a.1.len())));
        completed.into_iter().map(|(_, p)| p).collect()
    }
}

#[pymethods]
impl SamStore {
    #[staticmethod]
    fn build(tokens: PyReadonlyArray1<i32>, path: &str) -> PyResult<()> {
        let data = tokens.as_slice()?;
        let mut sam = DynSam::new();
        sam.occ[0] = 0;
        let mut base_occ: Vec<u32> = vec![0];
        for &tok in data {
            if tok < 0 {
                sam.last = 0;
                continue;
            }
            let prev_states = sam.len.len();
            sam.extend(tok);
            if sam.len.len() > prev_states {
                base_occ.resize(sam.len.len(), 0);
            }
            base_occ[sam.last as usize] += 1;
        }
        let num_states = sam.len.len();
        let max_len = *sam.len.iter().max().unwrap_or(&0) as usize;
        let mut cnt = vec![0usize; max_len + 1];
        for &l in &sam.len {
            cnt[l as usize] += 1;
        }
        for i in 1..=max_len {
            cnt[i] += cnt[i - 1];
        }
        let mut order = vec![0u32; num_states];
        for u in (0..num_states).rev() {
            let l = sam.len[u] as usize;
            cnt[l] -= 1;
            order[cnt[l]] = u as u32;
        }
        for &u in order.iter().rev() {
            let lk = sam.link[u as usize];
            if lk >= 0 {
                base_occ[lk as usize] = base_occ[lk as usize].saturating_add(base_occ[u as usize]);
            }
        }
        let mut head = Vec::with_capacity(num_states + 1);
        let mut edge_tok = Vec::new();
        let mut edge_to = Vec::new();
        let mut edge_occ = Vec::new();
        head.push(0u32);
        for u in 0..num_states {
            let mut edges: Vec<(i32, u32, u32)> = sam.trans[u]
                .iter()
                .map(|(&tk, &to)| (tk, to, base_occ[to as usize]))
                .collect();
            edges.sort_unstable_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
            for (tk, to, oc) in edges {
                edge_tok.push(tk);
                edge_to.push(to);
                edge_occ.push(oc);
            }
            head.push(edge_tok.len() as u32);
        }
        let num_edges = edge_tok.len();
        let mut out = BufWriter::new(
            File::create(path).map_err(|e| PyValueError::new_err(format!("create {}: {}", path, e)))?,
        );
        out.write_all(&(num_states as u64).to_le_bytes()).map_err(|e| PyValueError::new_err(e.to_string()))?;
        out.write_all(&(num_edges as u64).to_le_bytes()).map_err(|e| PyValueError::new_err(e.to_string()))?;
        unsafe {
            out.write_all(std::slice::from_raw_parts(sam.len.as_ptr() as *const u8, num_states * 4))
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            out.write_all(std::slice::from_raw_parts(sam.link.as_ptr() as *const u8, num_states * 4))
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            out.write_all(std::slice::from_raw_parts(head.as_ptr() as *const u8, (num_states + 1) * 4))
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            out.write_all(std::slice::from_raw_parts(edge_tok.as_ptr() as *const u8, num_edges * 4))
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            out.write_all(std::slice::from_raw_parts(edge_to.as_ptr() as *const u8, num_edges * 4))
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            out.write_all(std::slice::from_raw_parts(edge_occ.as_ptr() as *const u8, num_edges * 4))
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        }
        out.flush().map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    #[new]
    fn new(path: &str) -> PyResult<Self> {
        let mut rdr = BufReader::new(
            File::open(path).map_err(|e| PyValueError::new_err(format!("open {}: {}", path, e)))?,
        );
        let mut hdr = [0u8; 16];
        rdr.read_exact(&mut hdr).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let ns = u64::from_le_bytes(hdr[0..8].try_into().unwrap()) as usize;
        let ne = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
        let mut len = vec![0u32; ns];
        let mut link = vec![0i32; ns];
        let mut head = vec![0u32; ns + 1];
        let mut edge_tok = vec![0i32; ne];
        let mut edge_to = vec![0u32; ne];
        let mut edge_occ = vec![0u32; ne];
        unsafe {
            rdr.read_exact(std::slice::from_raw_parts_mut(len.as_mut_ptr() as *mut u8, ns * 4))
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            rdr.read_exact(std::slice::from_raw_parts_mut(link.as_mut_ptr() as *mut u8, ns * 4))
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            rdr.read_exact(std::slice::from_raw_parts_mut(head.as_mut_ptr() as *mut u8, (ns + 1) * 4))
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            rdr.read_exact(std::slice::from_raw_parts_mut(edge_tok.as_mut_ptr() as *mut u8, ne * 4))
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            rdr.read_exact(std::slice::from_raw_parts_mut(edge_to.as_mut_ptr() as *mut u8, ne * 4))
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            rdr.read_exact(std::slice::from_raw_parts_mut(edge_occ.as_mut_ptr() as *mut u8, ne * 4))
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        }
        Ok(SamStore { len, link, head, edge_tok, edge_to, edge_occ, sessions: HashMap::new() })
    }

    fn reset(&mut self, req_id: &str) {
        self.sessions.remove(req_id);
    }

    #[allow(clippy::too_many_arguments)]
    fn query<'py>(
        &mut self,
        py: Python<'py>,
        req_id: &str,
        context: PyReadonlyArray1<i64>,
        dyn_threshold: usize,
        cont_len: usize,
        beam_width: usize,
        budget: usize,
        switches: usize,
        size: usize,
    ) -> PyResult<(Bound<'py, numpy::PyArray1<i64>>, Bound<'py, PyDict>)> {
        let ctx_arr = context.as_array();
        let clen = ctx_arr.len();
        let fallback = if clen > 0 { ctx_arr[clen - 1] } else { 0 };
        let need_reset = match self.sessions.get(req_id) {
            Some(s) => clen < s.synced.len() || (s.synced.len() > 0 && ctx_arr[s.synced.len() - 1] as i32 != s.synced[s.synced.len() - 1]),
            None => true,
        };
        if need_reset {
            self.sessions.insert(req_id.to_string(), DynSam::new());
        }
        let mut st_stat = self.sessions[req_id].cur_stat;
        let mut l_stat = self.sessions[req_id].len_stat;
        let start_idx = self.sessions[req_id].synced.len();
        let new_toks: Vec<i32> = (start_idx..clen).map(|i| ctx_arr[i] as i32).collect();
        for &tk in &new_toks {
            let (ns, nl) = self.step_static(st_stat, l_stat, tk);
            st_stat = ns;
            l_stat = nl;
        }

        let dyn_sam = self.sessions.get_mut(req_id).unwrap();
        let mut l_dyn = 0u32;
        let mut dyn_paths = Vec::new();
        if !new_toks.is_empty() {
            for &tk in &new_toks[..new_toks.len() - 1] {
                dyn_sam.extend(tk);
                dyn_sam.synced.push(tk);
            }
            let last_tk = *new_toks.last().unwrap();
            let mut p = dyn_sam.last as i32;
            while p >= 0 && !dyn_sam.trans[p as usize].contains_key(&last_tk) {
                p = dyn_sam.link[p as usize];
            }
            if p >= 0 {
                let mut s_dyn = dyn_sam.trans[p as usize][&last_tk];
                l_dyn = dyn_sam.len[p as usize] + 1;
                while s_dyn > 0 && dyn_sam.trans[s_dyn as usize].is_empty() {
                    let lk = dyn_sam.link[s_dyn as usize];
                    if lk <= 0 {
                        s_dyn = 0;
                        l_dyn = 0;
                        break;
                    }
                    s_dyn = lk as u32;
                    l_dyn = dyn_sam.len[s_dyn as usize];
                }
                if l_dyn > 0 {
                    dyn_paths = dyn_sam.expand_beam(s_dyn, cont_len, beam_width);
                }
            }
            dyn_sam.extend(last_tk);
            dyn_sam.synced.push(last_tk);
        }
        dyn_sam.cur_stat = st_stat;
        dyn_sam.len_stat = l_stat;

        let mut q_stat = st_stat;
        let mut ql_stat = l_stat;
        while q_stat > 0 && self.head[q_stat as usize] == self.head[q_stat as usize + 1] {
            let lk = self.link[q_stat as usize];
            if lk <= 0 {
                q_stat = 0;
                ql_stat = 0;
                break;
            }
            q_stat = lk as u32;
            ql_stat = self.len[q_stat as usize];
        }
        let stat_paths = if ql_stat > 0 { self.expand_static(q_stat, cont_len, beam_width) } else { Vec::new() };

        let mut paths = Vec::new();
        if (l_dyn as usize) >= dyn_threshold || l_dyn > ql_stat {
            paths.extend(dyn_paths);
            paths.extend(stat_paths);
        } else {
            paths.extend(stat_paths);
            paths.extend(dyn_paths);
        }
        pack_tree(py, paths, fallback, budget, switches, size)
    }
}
