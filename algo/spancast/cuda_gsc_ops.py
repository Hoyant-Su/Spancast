"""CUDA-Graph-capturable custom-op wrappers for optional compiled CUDA GSC kernels."""
import ctypes
import hashlib
import os
import shutil
import subprocess
from pathlib import Path
import torch

_LIB = None
_FN = None
_FN_QKV = None
_FN_MEMKV = None
_DIR = Path(__file__).resolve().parent
_CU_PATH = _DIR / "cuda_gsc_commit.cu"


def _find_nvcc() -> str | None:
    for cand in [shutil.which("nvcc"), "/usr/local/cuda-12.4/bin/nvcc", "/usr/local/cuda/bin/nvcc"]:
        if cand and os.path.isfile(cand):
            return cand
    return None


def _get_fn():
    global _LIB, _FN, _FN_QKV, _FN_MEMKV
    if _FN is None:
        if not _CU_PATH.exists():
            return None
        digest = hashlib.sha256(_CU_PATH.read_bytes()).hexdigest()[:12]
        cache_dir = _DIR / "__cuda_cache__"
        so_path = cache_dir / f"libcuda_gsc_commit_{digest}.so"
        if not so_path.exists():
            nvcc = _find_nvcc()
            if nvcc is None:
                return None
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_so = cache_dir / f".tmp_{digest}_{os.getpid()}.so"
            res = subprocess.run(
                [nvcc, "-O3", "-arch=sm_90", "--use_fast_math", "-shared", "-Xcompiler", "-fPIC", str(_CU_PATH), "-o", str(tmp_so)],
                capture_output=True, text=True,
            )
            if res.returncode != 0:
                tmp_so.unlink(missing_ok=True)
                return None
            os.replace(tmp_so, so_path)
        _LIB = ctypes.CDLL(str(so_path))
        fn = _LIB.launch_gsc_fast_bf16
        fn.argtypes = (
            [ctypes.c_void_p] * 13
            + [ctypes.c_int] * 3
            + [ctypes.c_float]
            + [ctypes.c_int] * 4
            + [ctypes.c_void_p]
        )
        fn.restype = None
        _FN = fn
        fn_qkv = _LIB.launch_solver_qkv_prep_d64
        fn_qkv.argtypes = (
            [ctypes.c_void_p] * 10
            + [ctypes.c_int] * 3
            + [ctypes.c_float] * 2
            + [ctypes.c_int]
            + [ctypes.c_void_p]
        )
        fn_qkv.restype = None
        _FN_QKV = fn_qkv
        fn_mk = _LIB.launch_mem_kv_write_d64
        fn_mk.argtypes = (
            [ctypes.c_void_p] * 8
            + [ctypes.c_int] * 3
            + [ctypes.c_float] * 2
            + [ctypes.c_void_p]
        )
        fn_mk.restype = None
        _FN_MEMKV = fn_mk
    return _FN


def has_cuda_gsc_dg32() -> bool:
    return _get_fn() is not None


@torch.library.custom_op("spancast::gsc_cuda_prefix_write", mutates_args=("pref_s",))
def gsc_cuda_prefix_write(
    eb: torch.Tensor, s0: torch.Tensor, m1t: torch.Tensor, m2t: torch.Tensor,
    mat: torch.Tensor, mst: torch.Tensor, beta: torch.Tensor,
    pref_s: torch.Tensor, pos_cl: torch.Tensor, m_valid: torch.Tensor,
    G_dim: int, write_s_out: bool = False, use_m_valid: bool = False, eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    L_len = eb.shape[0]
    S_dim = G_dim * 32
    z_out = torch.empty((L_len, S_dim), device=eb.device, dtype=eb.dtype)
    s_out = torch.empty((L_len if write_s_out else 1, S_dim), device=eb.device, dtype=eb.dtype)
    fn = _get_fn()
    eb_c = eb if eb.is_contiguous() else eb.contiguous()
    s0_c = s0 if s0.is_contiguous() else s0.contiguous()
    pc_c = pos_cl if (pos_cl.dtype == torch.int64 and pos_cl.is_contiguous()) else pos_cl.to(torch.int64).contiguous()
    mv_ptr = (m_valid if (m_valid.dtype == torch.int64 and m_valid.is_contiguous()) else m_valid.to(torch.int64).contiguous()).data_ptr() if use_m_valid else 0
    fn(
        eb_c.data_ptr(), 0, s0_c.data_ptr(),
        m1t.data_ptr(), m2t.data_ptr(), mat.data_ptr(), mst.data_ptr(), beta.data_ptr(),
        z_out.data_ptr(), s_out.data_ptr() if write_s_out else 0,
        pref_s.data_ptr(), pc_c.data_ptr(), mv_ptr,
        1, L_len, G_dim, float(eps),
        0, 1, 1 if write_s_out else 0, 1 if use_m_valid else 0,
        torch.cuda.current_stream().cuda_stream,
    )
    return z_out, s_out


@gsc_cuda_prefix_write.register_fake
def _(eb, s0, m1t, m2t, mat, mst, beta, pref_s, pos_cl, m_valid, G_dim: int, write_s_out: bool = False, use_m_valid: bool = False, eps: float = 1e-6):
    L_len = eb.shape[0]
    S_dim = G_dim * 32
    return eb.new_empty((L_len, S_dim)), eb.new_empty((L_len if write_s_out else 1, S_dim))


@torch.library.custom_op("spancast::gsc_cuda_solver", mutates_args=())
def gsc_cuda_solver(
    eb: torch.Tensor, eb_obs: torch.Tensor, has_obs: bool,
    s0: torch.Tensor, m1t: torch.Tensor, m2t: torch.Tensor,
    mat: torch.Tensor, mst: torch.Tensor, beta: torch.Tensor,
    G_dim: int, eps: float = 1e-6,
) -> torch.Tensor:
    P_dim, K_len, _ = eb.shape
    S_dim = G_dim * 32
    z_out = torch.empty((P_dim, K_len, S_dim), device=eb.device, dtype=eb.dtype)
    fn = _get_fn()
    eb_c = eb if eb.is_contiguous() else eb.contiguous()
    ebo_ptr = (eb_obs if eb_obs.is_contiguous() else eb_obs.contiguous()).data_ptr() if has_obs else 0
    s0_c = s0 if s0.is_contiguous() else s0.contiguous()
    fn(
        eb_c.data_ptr(), ebo_ptr, s0_c.data_ptr(),
        m1t.data_ptr(), m2t.data_ptr(), mat.data_ptr(), mst.data_ptr(), beta.data_ptr(),
        z_out.data_ptr(), 0, 0, 0, 0,
        P_dim, K_len, G_dim, float(eps),
        1 if has_obs else 0, 0, 0, 0,
        torch.cuda.current_stream().cuda_stream,
    )
    return z_out


@gsc_cuda_solver.register_fake
def _(eb, eb_obs, has_obs: bool, s0, m1t, m2t, mat, mst, beta, G_dim: int, eps: float = 1e-6):
    P_dim, K_len, _ = eb.shape
    return eb.new_empty((P_dim, K_len, G_dim * 32))


@torch.library.custom_op("spancast::cuda_solver_qkv_prep_d64", mutates_args=())
def cuda_solver_qkv_prep_d64(
    inp: torch.Tensor, q_norm_w: torch.Tensor, k_norm_w: torch.Tensor,
    freq: torch.Tensor, tau_b: torch.Tensor, pt: torch.Tensor,
    phase_scale: float, eps: float, h: int, has_obs: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _get_fn()
    ic = inp if inp.is_contiguous() else inp.contiguous()
    _, P, K_len, _ = ic.shape
    q_rot = torch.empty((1, P, h, K_len, 64), device=ic.device, dtype=ic.dtype)
    tau = torch.empty((1, P, h, K_len), device=ic.device, dtype=ic.dtype)
    if has_obs:
        k_rot = torch.empty((1, P, h, K_len, 64), device=ic.device, dtype=ic.dtype)
        v_out = torch.empty((1, P, h, K_len, 64), device=ic.device, dtype=ic.dtype)
    else:
        k_rot = torch.empty((1, 1, 1, 1, 1), device=ic.device, dtype=ic.dtype)
        v_out = torch.empty((1, 1, 1, 1, 1), device=ic.device, dtype=ic.dtype)
    _FN_QKV(
        ic.data_ptr(), q_norm_w.data_ptr(), k_norm_w.data_ptr(),
        freq.data_ptr(), tau_b.data_ptr(), pt.data_ptr(),
        q_rot.data_ptr(), k_rot.data_ptr(), v_out.data_ptr(), tau.data_ptr(),
        P, K_len, int(h), float(phase_scale), float(eps), 1 if has_obs else 0,
        torch.cuda.current_stream().cuda_stream,
    )
    return q_rot, k_rot, v_out, tau


@cuda_solver_qkv_prep_d64.register_fake
def _(inp, q_norm_w, k_norm_w, freq, tau_b, pt, phase_scale: float, eps: float, h: int, has_obs: bool):
    _, P, K_len, _ = inp.shape
    q = inp.new_empty((1, P, h, K_len, 64))
    t = inp.new_empty((1, P, h, K_len))
    if has_obs:
        return q, inp.new_empty((1, P, h, K_len, 64)), inp.new_empty((1, P, h, K_len, 64)), t
    return q, inp.new_empty((1, 1, 1, 1, 1)), inp.new_empty((1, 1, 1, 1, 1)), t


@torch.library.custom_op("spancast::cuda_mem_kv_write_d64", mutates_args=("mem_k", "mem_v"))
def cuda_mem_kv_write_d64(
    raw: torch.Tensor, k_norm_w: torch.Tensor, freq: torch.Tensor,
    pos_e: torch.Tensor, pos_cl: torch.Tensor, m_valid: torch.Tensor,
    mem_k: torch.Tensor, mem_v: torch.Tensor,
    h: int, phase_scale: float, eps: float, use_m_valid: bool = False,
) -> None:
    _get_fn()
    rc = raw if raw.is_contiguous() else raw.contiguous()
    E = rc.shape[0]
    T_cache = mem_k.shape[2]
    mv_ptr = (m_valid if (m_valid.dtype == torch.int64 and m_valid.is_contiguous()) else m_valid.to(torch.int64).contiguous()).data_ptr() if use_m_valid else 0
    _FN_MEMKV(
        rc.data_ptr(), k_norm_w.data_ptr(), freq.data_ptr(),
        pos_e.data_ptr(), pos_cl.data_ptr(), mv_ptr,
        mem_k.data_ptr(), mem_v.data_ptr(),
        E, T_cache, int(h), float(phase_scale), float(eps),
        torch.cuda.current_stream().cuda_stream,
    )


@cuda_mem_kv_write_d64.register_fake
def _(raw, k_norm_w, freq, pos_e, pos_cl, m_valid, mem_k, mem_v, h: int, phase_scale: float, eps: float, use_m_valid: bool = False):
    return None
