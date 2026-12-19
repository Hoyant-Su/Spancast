"""Self-contained fused Triton and optional CUDA kernels for `spancast_serving`."""
from spancast_serving.kernels.cuda_gsc_ops import (
    cuda_mem_kv_write_d64,
    cuda_solver_qkv_prep_d64,
    gsc_cuda_prefix_write,
    gsc_cuda_solver,
    has_cuda_gsc_dg32,
)
from spancast_serving.kernels.triton_gsc import (
    fused_cross_mix_infer,
    gsc_draft_fused_infer,
    gsc_vec1d_batched_infer,
    gsc_vec1d_infer,
)
from spancast_serving.kernels.triton_null_key_draft import null_key_draft_with_obs
from spancast_serving.kernels.triton_phase_prep import (
    spancast_prefix_prep_write,
    spancast_solver_qkv_prep,
)
from spancast_serving.kernels.triton_sparse_topk import (
    row_top1,
    row_top2,
    sparse_mixed_top1,
    sparse_mixed_top2,
)

__all__ = [
    "cuda_mem_kv_write_d64",
    "cuda_solver_qkv_prep_d64",
    "fused_cross_mix_infer",
    "gsc_cuda_prefix_write",
    "gsc_cuda_solver",
    "gsc_draft_fused_infer",
    "gsc_vec1d_batched_infer",
    "gsc_vec1d_infer",
    "has_cuda_gsc_dg32",
    "null_key_draft_with_obs",
    "row_top1",
    "row_top2",
    "spancast_prefix_prep_write",
    "spancast_solver_qkv_prep",
    "sparse_mixed_top1",
    "sparse_mixed_top2",
]
