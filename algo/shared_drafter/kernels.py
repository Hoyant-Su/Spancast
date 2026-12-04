# Kernels of the drafter's captured steps: the step's cost at one request is set by its number of kernels
# (about 1.2 us of gap each inside a CUDA graph beside their own time), so a block's attention inputs are written in one
# kernel: the rotation of q and k (model/drafter/drafter.py rotary), q laid out for flash attention and k, v written to the
# paged cache, where the eager code took the rotations, three layout copies and two cache writes.
import torch
import triton
import triton.language as tl


@triton.jit
def _rope_write(qkv, cos, sin, slots, kc, vc, q, H: tl.constexpr, D: tl.constexpr):
 # one program per (position e, head h): feature pairs (2 i, 2 i + 1) of the head's q and k rotated by the position's
 # cos and sin (computed in float32 from the bfloat16 cos and sin, rounded once), q stored at (e, h), k and v stored at
 # the cache row of the position's slot
    e = tl.program_id(0); h = tl.program_id(1); i = tl.arange(0, D // 2)
    c = tl.load(cos + e * (D // 2) + i).to(tl.float32); s = tl.load(sin + e * (D // 2) + i).to(tl.float32)
    src = qkv + e * 3 * H * D + h * D; row = tl.load(slots + e) * H * D + h * D
    a = tl.load(src + 2 * i).to(tl.float32); b = tl.load(src + 2 * i + 1).to(tl.float32)
    tl.store(q + (e * H + h) * D + 2 * i, (a * c - b * s).to(q.dtype.element_ty)); tl.store(q + (e * H + h) * D + 2 * i + 1, (a * s + b * c).to(q.dtype.element_ty))
    a = tl.load(src + H * D + 2 * i).to(tl.float32); b = tl.load(src + H * D + 2 * i + 1).to(tl.float32)
    tl.store(kc + row + 2 * i, (a * c - b * s).to(kc.dtype.element_ty)); tl.store(kc + row + 2 * i + 1, (a * s + b * c).to(kc.dtype.element_ty))
    j = tl.arange(0, D); tl.store(vc + row + j, tl.load(src + 2 * H * D + j))


def rope_write(qkv, cos, sin, slots, kc, vc):
 # qkv (E, 3, H, D) of a block's positions, cos and sin (E, D / 2) of their rotations, slots (E,) their cache rows in kc,
 # vc (blocks, block tokens, H, D): returns q rotated (E, H, D); k rotated and v written to the cache in place
    qkv = qkv.contiguous()
    E, _, H, D = qkv.shape; q = torch.empty((E, H, D), dtype=qkv.dtype, device=qkv.device)
    _rope_write[(E, H)](qkv, cos, sin, slots, kc, vc, q, H, D)
    return q


@triton.jit
def _rope_write_rows(qkv, cos, sin, slots, kc, vc, q, m, E, H: tl.constexpr, D: tl.constexpr):
 # _rope_write over rows of which the first E are committed positions with only the first m (a device scalar) valid:
 # the invalid ones are rotated but write no key or value (their cache rows belong to the rows after them)
    e = tl.program_id(0); h = tl.program_id(1); i = tl.arange(0, D // 2); keep = (e >= E) | (e < tl.load(m))
    c = tl.load(cos + e * (D // 2) + i).to(tl.float32); s = tl.load(sin + e * (D // 2) + i).to(tl.float32)
    src = qkv + e * 3 * H * D + h * D; row = tl.load(slots + e) * H * D + h * D
    a = tl.load(src + 2 * i).to(tl.float32); b = tl.load(src + 2 * i + 1).to(tl.float32)
    tl.store(q + (e * H + h) * D + 2 * i, (a * c - b * s).to(q.dtype.element_ty)); tl.store(q + (e * H + h) * D + 2 * i + 1, (a * s + b * c).to(q.dtype.element_ty))
    a = tl.load(src + H * D + 2 * i).to(tl.float32); b = tl.load(src + H * D + 2 * i + 1).to(tl.float32)
    tl.store(kc + row + 2 * i, (a * c - b * s).to(kc.dtype.element_ty), mask=keep); tl.store(kc + row + 2 * i + 1, (a * s + b * c).to(kc.dtype.element_ty), mask=keep)
    j = tl.arange(0, D); tl.store(vc + row + j, tl.load(src + 2 * H * D + j), mask=keep)


def rope_write_rows(qkv, cos, sin, slots, kc, vc, m, E):
 # rope_write for E committed rows (the first m valid, m a device scalar) followed by block slots: q rotated for every
 # row; k rotated and v written at `slots` for the valid committed rows and every slot
    qkv = qkv.contiguous()
    R, _, H, D = qkv.shape; q = torch.empty((R, H, D), dtype=qkv.dtype, device=qkv.device)
    _rope_write_rows[(R, H)](qkv, cos, sin, slots, kc, vc, q, m, E, H, D)
    return q


@triton.jit
def _rope_write_v(qkv, cos, sin, slots, kc, vc, q, H: tl.constexpr, D: tl.constexpr, VMODE: tl.constexpr):
    e = tl.program_id(0); h = tl.program_id(1); i = tl.arange(0, D // 2)
    c = tl.load(cos + e * (D // 2) + i).to(tl.float32); s = tl.load(sin + e * (D // 2) + i).to(tl.float32)
    src = qkv + e * 3 * H * D + h * D; row = tl.load(slots + e) * H * D + h * D
    a = tl.load(src + 2 * i).to(tl.float32); b = tl.load(src + 2 * i + 1).to(tl.float32)
    tl.store(q + (e * H + h) * D + 2 * i, (a * c - b * s).to(q.dtype.element_ty)); tl.store(q + (e * H + h) * D + 2 * i + 1, (a * s + b * c).to(q.dtype.element_ty))
    a = tl.load(src + H * D + 2 * i).to(tl.float32); b = tl.load(src + H * D + 2 * i + 1).to(tl.float32)
    tl.store(kc + row + 2 * i, (a * c - b * s).to(kc.dtype.element_ty)); tl.store(kc + row + 2 * i + 1, (a * s + b * c).to(kc.dtype.element_ty))
    rot_v = (VMODE == 1) | ((VMODE == 2) & (i >= D // 4))
    cv = tl.where(rot_v, c, 1.0); sv = tl.where(rot_v, s, 0.0)
    a = tl.load(src + 2 * H * D + 2 * i).to(tl.float32); b = tl.load(src + 2 * H * D + 2 * i + 1).to(tl.float32)
    tl.store(vc + row + 2 * i, (a * cv - b * sv).to(vc.dtype.element_ty)); tl.store(vc + row + 2 * i + 1, (a * sv + b * cv).to(vc.dtype.element_ty))


def rope_write_v(qkv, cos, sin, slots, kc, vc, vmode=1):
    qkv = qkv.contiguous()
    E, _, H, D = qkv.shape; q = torch.empty((E, H, D), dtype=qkv.dtype, device=qkv.device)
    _rope_write_v[(E, H)](qkv, cos, sin, slots, kc, vc, q, H, D, VMODE=int(vmode))
    return q


@triton.jit
def _rope_write_rows_v(qkv, cos, sin, slots, kc, vc, q, m, E, H: tl.constexpr, D: tl.constexpr, VMODE: tl.constexpr):
    e = tl.program_id(0); h = tl.program_id(1); i = tl.arange(0, D // 2); keep = (e >= E) | (e < tl.load(m))
    c = tl.load(cos + e * (D // 2) + i).to(tl.float32); s = tl.load(sin + e * (D // 2) + i).to(tl.float32)
    src = qkv + e * 3 * H * D + h * D; row = tl.load(slots + e) * H * D + h * D
    a = tl.load(src + 2 * i).to(tl.float32); b = tl.load(src + 2 * i + 1).to(tl.float32)
    tl.store(q + (e * H + h) * D + 2 * i, (a * c - b * s).to(q.dtype.element_ty)); tl.store(q + (e * H + h) * D + 2 * i + 1, (a * s + b * c).to(q.dtype.element_ty))
    a = tl.load(src + H * D + 2 * i).to(tl.float32); b = tl.load(src + H * D + 2 * i + 1).to(tl.float32)
    tl.store(kc + row + 2 * i, (a * c - b * s).to(kc.dtype.element_ty), mask=keep); tl.store(kc + row + 2 * i + 1, (a * s + b * c).to(kc.dtype.element_ty), mask=keep)
    rot_v = (VMODE == 1) | ((VMODE == 2) & (i >= D // 4))
    cv = tl.where(rot_v, c, 1.0); sv = tl.where(rot_v, s, 0.0)
    a = tl.load(src + 2 * H * D + 2 * i).to(tl.float32); b = tl.load(src + 2 * H * D + 2 * i + 1).to(tl.float32)
    tl.store(vc + row + 2 * i, (a * cv - b * sv).to(vc.dtype.element_ty), mask=keep); tl.store(vc + row + 2 * i + 1, (a * sv + b * cv).to(vc.dtype.element_ty), mask=keep)


def rope_write_rows_v(qkv, cos, sin, slots, kc, vc, m, E, vmode=1):
    qkv = qkv.contiguous()
    R, _, H, D = qkv.shape; q = torch.empty((R, H, D), dtype=qkv.dtype, device=qkv.device)
    _rope_write_rows_v[(R, H)](qkv, cos, sin, slots, kc, vc, q, m, E, H, D, VMODE=int(vmode))
    return q


@triton.jit
def _unrotate_rope_fwd(inp, cos, sin, out, H: tl.constexpr, D: tl.constexpr, VMODE: tl.constexpr):
    e = tl.program_id(0); h = tl.program_id(1); i = tl.arange(0, D // 2)
    c = tl.load(cos + e * (D // 2) + i).to(tl.float32); s = tl.load(sin + e * (D // 2) + i).to(tl.float32)
    rot_v = (VMODE == 1) | ((VMODE == 2) & (i >= D // 4))
    cv = tl.where(rot_v, c, 1.0); sv = tl.where(rot_v, s, 0.0)
    off = (e * H + h) * D
    o0 = tl.load(inp + off + 2 * i).to(tl.float32); o1 = tl.load(inp + off + 2 * i + 1).to(tl.float32)
    tl.store(out + off + 2 * i, (o0 * cv + o1 * sv).to(out.dtype.element_ty))
    tl.store(out + off + 2 * i + 1, (-o0 * sv + o1 * cv).to(out.dtype.element_ty))


def unrotate_rope(inp: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, vmode: int) -> torch.Tensor:
    if vmode == 0:
        return inp
    inp_c = inp.contiguous()
    E, H, D = inp_c.shape
    out = torch.empty_like(inp_c)
    _unrotate_rope_fwd[(E, H)](inp_c, cos.contiguous(), sin.contiguous(), out, H=H, D=D, VMODE=int(vmode), num_warps=1)
    return out


@triton.jit
def _cat_unrotate_commit_fwd(oc, os_, cos, sin, out, E: tl.constexpr, H: tl.constexpr, D: tl.constexpr, VMODE: tl.constexpr):
    e = tl.program_id(0); h = tl.program_id(1)
    src = tl.where(e < E, oc + (e * H + h) * D, os_ + ((e - E) * H + h) * D)
    dst = out + (e * H + h) * D
    if VMODE == 0:
        j = tl.arange(0, D)
        tl.store(dst + j, tl.load(src + j))
    else:
        i = tl.arange(0, D // 2)
        c = tl.load(cos + e * (D // 2) + i).to(tl.float32); s = tl.load(sin + e * (D // 2) + i).to(tl.float32)
        rot_v = (VMODE == 1) | ((VMODE == 2) & (i >= D // 4))
        cv = tl.where(rot_v, c, 1.0); sv = tl.where(rot_v, s, 0.0)
        o0 = tl.load(src + 2 * i).to(tl.float32); o1 = tl.load(src + 2 * i + 1).to(tl.float32)
        tl.store(dst + 2 * i, (o0 * cv + o1 * sv).to(out.dtype.element_ty))
        tl.store(dst + 2 * i + 1, (-o0 * sv + o1 * cv).to(out.dtype.element_ty))


def cat_unrotate_commit(oc: torch.Tensor, os_: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, vmode: int) -> torch.Tensor:
    oc_c = oc.contiguous(); os_c = os_.contiguous()
    E, H, D = oc_c.shape
    R = E + os_c.shape[0]
    out = torch.empty((R, H, D), dtype=oc_c.dtype, device=oc_c.device)
    _cat_unrotate_commit_fwd[(R, H)](oc_c, os_c, cos.contiguous(), sin.contiguous(), out, E=E, H=H, D=D, VMODE=int(vmode), num_warps=1)
    return out


@triton.jit
def _rows_self_merge_fwd(qkv, cos, sin, o1, l1, seen, out, scale,
                         B: tl.constexpr, K: tl.constexpr, H: tl.constexpr, D: tl.constexpr, KP: tl.constexpr, VROPE: tl.constexpr, C_ROWS: tl.constexpr):
    b = tl.program_id(0); h = tl.program_id(1)
    ik = tl.arange(0, KP); hd = tl.arange(0, D // 2); d = tl.arange(0, D)
    mask_k = ik < K
    c = tl.load(cos + ik[:, None] * (D // 2) + hd[None, :], mask=mask_k[:, None], other=1.0).to(tl.float32)
    s = tl.load(sin + ik[:, None] * (D // 2) + hd[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
    base_qkv = qkv + (b * K * 3 * H + h) * D; stride_slot = 3 * H * D
    q0 = tl.load(base_qkv + ik[:, None] * stride_slot + 2 * hd[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
    q1 = tl.load(base_qkv + ik[:, None] * stride_slot + 2 * hd[None, :] + 1, mask=mask_k[:, None], other=0.0).to(tl.float32)
    qr0 = (q0 * c - q1 * s).to(qkv.dtype.element_ty).to(tl.float32)
    qr1 = (q0 * s + q1 * c).to(qkv.dtype.element_ty).to(tl.float32)
    k0 = tl.load(base_qkv + ik[:, None] * stride_slot + H * D + 2 * hd[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
    k1 = tl.load(base_qkv + ik[:, None] * stride_slot + H * D + 2 * hd[None, :] + 1, mask=mask_k[:, None], other=0.0).to(tl.float32)
    kr0 = (k0 * c - k1 * s).to(qkv.dtype.element_ty).to(tl.float32)
    kr1 = (k0 * s + k1 * c).to(qkv.dtype.element_ty).to(tl.float32)
    scores = (tl.dot(qr0, tl.trans(kr0)) + tl.dot(qr1, tl.trans(kr1))) * scale
    vis_base = tl.load(seen + ik[:, None] * K + ik[None, :], mask=mask_k[:, None] & mask_k[None, :], other=False)
    vis = tl.where(b < C_ROWS, ik[:, None] >= ik[None, :], vis_base)
    scores = tl.where(vis & mask_k[:, None] & mask_k[None, :], scores, -float('inf'))
    m2 = tl.max(scores, axis=1)
    e2 = tl.where(vis & mask_k[:, None] & mask_k[None, :], tl.exp(scores - m2[:, None]), 0.0)
    sum_e2 = tl.sum(e2, axis=1)
    l2 = m2 + tl.log(tl.where(mask_k, sum_e2, 1.0))
    l1_val = tl.load(l1 + h * (B * K) + b * K + ik, mask=mask_k, other=0.0).to(tl.float32)
    mx = tl.maximum(l1_val, l2)
    a1 = tl.exp(l1_val - mx); a2 = tl.exp(l2 - mx)
    denom = a1 + a2
    if VROPE > 0:
        rot_v = (VROPE == 1) | ((VROPE == 2) & (hd[None, :] >= D // 4))
        cv = tl.where(rot_v, c, 1.0); sv = tl.where(rot_v, s, 0.0)
        v0 = tl.load(base_qkv + ik[:, None] * stride_slot + 2 * H * D + 2 * hd[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
        v1 = tl.load(base_qkv + ik[:, None] * stride_slot + 2 * H * D + 2 * hd[None, :] + 1, mask=mask_k[:, None], other=0.0).to(tl.float32)
        vr0 = (v0 * cv - v1 * sv).to(qkv.dtype.element_ty).to(tl.float32)
        vr1 = (v0 * sv + v1 * cv).to(qkv.dtype.element_ty).to(tl.float32)
        o2_0 = tl.dot(e2, vr0) / tl.where(mask_k, sum_e2, 1.0)[:, None]
        o2_1 = tl.dot(e2, vr1) / tl.where(mask_k, sum_e2, 1.0)[:, None]
        o1_0 = tl.load(o1 + ((b * K + ik[:, None]) * H + h) * D + 2 * hd[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
        o1_1 = tl.load(o1 + ((b * K + ik[:, None]) * H + h) * D + 2 * hd[None, :] + 1, mask=mask_k[:, None], other=0.0).to(tl.float32)
        m0 = ((o1_0 * a1[:, None] + o2_0 * a2[:, None]) / denom[:, None]).to(qkv.dtype.element_ty).to(tl.float32)
        m1 = ((o1_1 * a1[:, None] + o2_1 * a2[:, None]) / denom[:, None]).to(qkv.dtype.element_ty).to(tl.float32)
        u0 = m0 * cv + m1 * sv
        u1 = -m0 * sv + m1 * cv
        tl.store(out + ((b * K + ik[:, None]) * H + h) * D + 2 * hd[None, :], u0.to(out.dtype.element_ty), mask=mask_k[:, None])
        tl.store(out + ((b * K + ik[:, None]) * H + h) * D + 2 * hd[None, :] + 1, u1.to(out.dtype.element_ty), mask=mask_k[:, None])
    else:
        v = tl.load(base_qkv + ik[:, None] * stride_slot + 2 * H * D + d[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
        o2 = tl.dot(e2, v) / tl.where(mask_k, sum_e2, 1.0)[:, None]
        o1_val = tl.load(o1 + ((b * K + ik[:, None]) * H + h) * D + d[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
        merged = (o1_val * a1[:, None] + o2 * a2[:, None]) / denom[:, None]
        tl.store(out + ((b * K + ik[:, None]) * H + h) * D + d[None, :], merged.to(out.dtype.element_ty), mask=mask_k[:, None])


def rows_self_merge(qkv, cos, sin, o1, l1, seen, scale, vrope=0, c_rows=0):
    B, K, _, H, D = qkv.shape
    out = torch.empty((B, K, H * D), dtype=qkv.dtype, device=qkv.device)
    KP = max(16, triton.next_power_of_2(K))
    _rows_self_merge_fwd[(B, H)](qkv.contiguous(), cos.contiguous(), sin.contiguous(), o1.contiguous(), l1.contiguous(), seen.contiguous(), out, scale, B=B, K=K, H=H, D=D, KP=KP, VROPE=int(vrope), C_ROWS=int(c_rows))
    return out


@triton.jit
def _rows_hollowed_merge_fwd(qkv, lkv, lprior, cos, sin, o1, l1, masked, out, scale,
                             B: tl.constexpr, K: tl.constexpr, H: tl.constexpr, D: tl.constexpr, KP: tl.constexpr,
                             VROPE: tl.constexpr, C_ROWS: tl.constexpr, HAS_PRIOR: tl.constexpr, STRICT_HOLLOW: tl.constexpr):
    b = tl.program_id(0); h = tl.program_id(1)
    ik = tl.arange(0, KP); hd = tl.arange(0, D // 2); d = tl.arange(0, D)
    mask_k = ik < K
    c = tl.load(cos + ik[:, None] * (D // 2) + hd[None, :], mask=mask_k[:, None], other=1.0).to(tl.float32)
    s = tl.load(sin + ik[:, None] * (D // 2) + hd[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
    base_qkv = qkv + (b * K * 3 * H + h) * D; stride_slot = 3 * H * D
    base_lkv = lkv + (b * K * 2 * H + h) * D; stride_lkv = 2 * H * D
    q0 = tl.load(base_qkv + ik[:, None] * stride_slot + 2 * hd[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
    q1 = tl.load(base_qkv + ik[:, None] * stride_slot + 2 * hd[None, :] + 1, mask=mask_k[:, None], other=0.0).to(tl.float32)
    qr0 = (q0 * c - q1 * s).to(qkv.dtype.element_ty).to(tl.float32)
    qr1 = (q0 * s + q1 * c).to(qkv.dtype.element_ty).to(tl.float32)
    k0 = tl.load(base_qkv + ik[:, None] * stride_slot + H * D + 2 * hd[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
    k1 = tl.load(base_qkv + ik[:, None] * stride_slot + H * D + 2 * hd[None, :] + 1, mask=mask_k[:, None], other=0.0).to(tl.float32)
    kr0 = (k0 * c - k1 * s).to(qkv.dtype.element_ty).to(tl.float32)
    kr1 = (k0 * s + k1 * c).to(qkv.dtype.element_ty).to(tl.float32)
    lk0 = tl.load(base_lkv + ik[:, None] * stride_lkv + 2 * hd[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
    lk1 = tl.load(base_lkv + ik[:, None] * stride_lkv + 2 * hd[None, :] + 1, mask=mask_k[:, None], other=0.0).to(tl.float32)
    lkr0 = (lk0 * c - lk1 * s).to(qkv.dtype.element_ty).to(tl.float32)
    lkr1 = (lk0 * s + lk1 * c).to(qkv.dtype.element_ty).to(tl.float32)
    valid_pair = mask_k[:, None] & mask_k[None, :]
    mr = tl.load(masked + b * K + ik, mask=mask_k, other=False)
    if STRICT_HOLLOW == 1:
        vis_pri = valid_pair & tl.where(b < C_ROWS, ik[:, None] >= ik[None, :], (~mr[None, :]) | (ik[:, None] == ik[None, :]))
    else:
        vis_pri = valid_pair & ((b >= C_ROWS) | (ik[:, None] >= ik[None, :]))
    s_pri = tl.where(vis_pri, (tl.dot(qr0, tl.trans(kr0)) + tl.dot(qr1, tl.trans(kr1))) * scale, -float('inf'))
    vis_look = valid_pair & (b >= C_ROWS) & mr[:, None] & mr[None, :] & (ik[:, None] != ik[None, :])
    raw_look = (tl.dot(qr0, tl.trans(lkr0)) + tl.dot(qr1, tl.trans(lkr1))) * scale
    if HAS_PRIOR == 1:
        lp = tl.load(lprior + b * K + ik, mask=mask_k, other=-1e30).to(tl.float32)
        raw_look = raw_look + lp[None, :]
    s_look = tl.where(vis_look, raw_look, -float('inf'))
    m2 = tl.maximum(tl.max(s_pri, axis=1), tl.max(s_look, axis=1))
    ep = tl.where(vis_pri, tl.exp(s_pri - m2[:, None]), 0.0)
    el = tl.where(vis_look, tl.exp(s_look - m2[:, None]), 0.0)
    sum_e2 = tl.sum(ep, axis=1) + tl.sum(el, axis=1)
    l2 = m2 + tl.log(tl.where(mask_k, sum_e2, 1.0))
    l1_val = tl.load(l1 + h * (B * K) + b * K + ik, mask=mask_k, other=0.0).to(tl.float32)
    mx = tl.maximum(l1_val, l2)
    a1 = tl.exp(l1_val - mx); a2 = tl.exp(l2 - mx)
    denom = a1 + a2
    if VROPE > 0:
        rot_v = (VROPE == 1) | ((VROPE == 2) & (hd[None, :] >= D // 4))
        cv = tl.where(rot_v, c, 1.0); sv = tl.where(rot_v, s, 0.0)
        v0 = tl.load(base_qkv + ik[:, None] * stride_slot + 2 * H * D + 2 * hd[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
        v1 = tl.load(base_qkv + ik[:, None] * stride_slot + 2 * H * D + 2 * hd[None, :] + 1, mask=mask_k[:, None], other=0.0).to(tl.float32)
        vr0 = (v0 * cv - v1 * sv).to(qkv.dtype.element_ty).to(tl.float32)
        vr1 = (v0 * sv + v1 * cv).to(qkv.dtype.element_ty).to(tl.float32)
        lv0 = tl.load(base_lkv + ik[:, None] * stride_lkv + H * D + 2 * hd[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
        lv1 = tl.load(base_lkv + ik[:, None] * stride_lkv + H * D + 2 * hd[None, :] + 1, mask=mask_k[:, None], other=0.0).to(tl.float32)
        lvr0 = (lv0 * cv - lv1 * sv).to(qkv.dtype.element_ty).to(tl.float32)
        lvr1 = (lv0 * sv + lv1 * cv).to(qkv.dtype.element_ty).to(tl.float32)
        o2_0 = (tl.dot(ep, vr0) + tl.dot(el, lvr0)) / tl.where(mask_k, sum_e2, 1.0)[:, None]
        o2_1 = (tl.dot(ep, vr1) + tl.dot(el, lvr1)) / tl.where(mask_k, sum_e2, 1.0)[:, None]
        o1_0 = tl.load(o1 + ((b * K + ik[:, None]) * H + h) * D + 2 * hd[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
        o1_1 = tl.load(o1 + ((b * K + ik[:, None]) * H + h) * D + 2 * hd[None, :] + 1, mask=mask_k[:, None], other=0.0).to(tl.float32)
        m0 = ((o1_0 * a1[:, None] + o2_0 * a2[:, None]) / denom[:, None]).to(qkv.dtype.element_ty).to(tl.float32)
        m1 = ((o1_1 * a1[:, None] + o2_1 * a2[:, None]) / denom[:, None]).to(qkv.dtype.element_ty).to(tl.float32)
        u0 = m0 * cv + m1 * sv
        u1 = -m0 * sv + m1 * cv
        tl.store(out + ((b * K + ik[:, None]) * H + h) * D + 2 * hd[None, :], u0.to(out.dtype.element_ty), mask=mask_k[:, None])
        tl.store(out + ((b * K + ik[:, None]) * H + h) * D + 2 * hd[None, :] + 1, u1.to(out.dtype.element_ty), mask=mask_k[:, None])
    else:
        v = tl.load(base_qkv + ik[:, None] * stride_slot + 2 * H * D + d[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
        lv = tl.load(base_lkv + ik[:, None] * stride_lkv + H * D + d[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
        o2 = (tl.dot(ep, v) + tl.dot(el, lv)) / tl.where(mask_k, sum_e2, 1.0)[:, None]
        o1_val = tl.load(o1 + ((b * K + ik[:, None]) * H + h) * D + d[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
        merged = (o1_val * a1[:, None] + o2 * a2[:, None]) / denom[:, None]
        tl.store(out + ((b * K + ik[:, None]) * H + h) * D + d[None, :], merged.to(out.dtype.element_ty), mask=mask_k[:, None])


def rows_hollowed_merge(qkv, lkv, cos, sin, o1, l1, masked, scale, vrope=0, c_rows=0, lprior=None, strict_hollow=0):
    B, K, _, H, D = qkv.shape
    out = torch.empty((B, K, H * D), dtype=qkv.dtype, device=qkv.device)
    KP = max(16, triton.next_power_of_2(K))
    has_prior = int(lprior is not None)
    lp_buf = lprior.contiguous() if has_prior else masked.contiguous()
    _rows_hollowed_merge_fwd[(B, H)](
        qkv.contiguous(), lkv.contiguous(), lp_buf, cos.contiguous(), sin.contiguous(),
        o1.contiguous(), l1.contiguous(), masked.contiguous(), out, scale,
        B=B, K=K, H=H, D=D, KP=KP, VROPE=int(vrope), C_ROWS=int(c_rows),
        HAS_PRIOR=has_prior, STRICT_HOLLOW=int(strict_hollow),
    )
    return out


@triton.jit
def _rope_write_gqa_v(qkv, cos, sin, slots, kc, vc, q, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, VMODE: tl.constexpr):
    e = tl.program_id(0); h = tl.program_id(1); i = tl.arange(0, D // 2)
    c = tl.load(cos + e * (D // 2) + i).to(tl.float32); s = tl.load(sin + e * (D // 2) + i).to(tl.float32)
    stride_e = (HQ + 2 * HKV) * D
    aq = tl.load(qkv + e * stride_e + h * D + 2 * i).to(tl.float32)
    bq = tl.load(qkv + e * stride_e + h * D + 2 * i + 1).to(tl.float32)
    tl.store(q + (e * HQ + h) * D + 2 * i, (aq * c - bq * s).to(q.dtype.element_ty))
    tl.store(q + (e * HQ + h) * D + 2 * i + 1, (aq * s + bq * c).to(q.dtype.element_ty))
    if h < HKV:
        row = tl.load(slots + e) * HKV * D + h * D
        ak = tl.load(qkv + e * stride_e + (HQ + h) * D + 2 * i).to(tl.float32)
        bk = tl.load(qkv + e * stride_e + (HQ + h) * D + 2 * i + 1).to(tl.float32)
        tl.store(kc + row + 2 * i, (ak * c - bk * s).to(kc.dtype.element_ty))
        tl.store(kc + row + 2 * i + 1, (ak * s + bk * c).to(kc.dtype.element_ty))
        rot_v = (VMODE == 1) | ((VMODE == 2) & (i >= D // 4))
        cv = tl.where(rot_v, c, 1.0); sv = tl.where(rot_v, s, 0.0)
        av = tl.load(qkv + e * stride_e + (HQ + HKV + h) * D + 2 * i).to(tl.float32)
        bv = tl.load(qkv + e * stride_e + (HQ + HKV + h) * D + 2 * i + 1).to(tl.float32)
        tl.store(vc + row + 2 * i, (av * cv - bv * sv).to(vc.dtype.element_ty))
        tl.store(vc + row + 2 * i + 1, (av * sv + bv * cv).to(vc.dtype.element_ty))


def rope_write_gqa_v(qkv, cos, sin, slots, kc, vc, hq, hkv, vmode=0):
    qkv = qkv.contiguous()
    E = qkv.shape[0]; D = kc.shape[-1]
    q = torch.empty((E, hq, D), dtype=qkv.dtype, device=qkv.device)
    _rope_write_gqa_v[(E, hq)](qkv, cos, sin, slots, kc, vc, q, HQ=int(hq), HKV=int(hkv), D=int(D), VMODE=int(vmode))
    return q


@triton.jit
def _rope_write_rows_gqa_v(qkv, cos, sin, slots, kc, vc, q, m, E, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, VMODE: tl.constexpr):
    e = tl.program_id(0); h = tl.program_id(1); i = tl.arange(0, D // 2); keep = (e >= E) | (e < tl.load(m))
    c = tl.load(cos + e * (D // 2) + i).to(tl.float32); s = tl.load(sin + e * (D // 2) + i).to(tl.float32)
    stride_e = (HQ + 2 * HKV) * D
    aq = tl.load(qkv + e * stride_e + h * D + 2 * i).to(tl.float32)
    bq = tl.load(qkv + e * stride_e + h * D + 2 * i + 1).to(tl.float32)
    tl.store(q + (e * HQ + h) * D + 2 * i, (aq * c - bq * s).to(q.dtype.element_ty))
    tl.store(q + (e * HQ + h) * D + 2 * i + 1, (aq * s + bq * c).to(q.dtype.element_ty))
    if h < HKV:
        row = tl.load(slots + e) * HKV * D + h * D
        ak = tl.load(qkv + e * stride_e + (HQ + h) * D + 2 * i).to(tl.float32)
        bk = tl.load(qkv + e * stride_e + (HQ + h) * D + 2 * i + 1).to(tl.float32)
        tl.store(kc + row + 2 * i, (ak * c - bk * s).to(kc.dtype.element_ty), mask=keep)
        tl.store(kc + row + 2 * i + 1, (ak * s + bk * c).to(kc.dtype.element_ty), mask=keep)
        rot_v = (VMODE == 1) | ((VMODE == 2) & (i >= D // 4))
        cv = tl.where(rot_v, c, 1.0); sv = tl.where(rot_v, s, 0.0)
        av = tl.load(qkv + e * stride_e + (HQ + HKV + h) * D + 2 * i).to(tl.float32)
        bv = tl.load(qkv + e * stride_e + (HQ + HKV + h) * D + 2 * i + 1).to(tl.float32)
        tl.store(vc + row + 2 * i, (av * cv - bv * sv).to(vc.dtype.element_ty), mask=keep)
        tl.store(vc + row + 2 * i + 1, (av * sv + bv * cv).to(vc.dtype.element_ty), mask=keep)


def rope_write_rows_gqa_v(qkv, cos, sin, slots, kc, vc, m, E, hq, hkv, vmode=0):
    qkv = qkv.contiguous()
    R = qkv.shape[0]; D = kc.shape[-1]
    q = torch.empty((R, hq, D), dtype=qkv.dtype, device=qkv.device)
    _rope_write_rows_gqa_v[(R, hq)](qkv, cos, sin, slots, kc, vc, q, m, E, HQ=int(hq), HKV=int(hkv), D=int(D), VMODE=int(vmode))
    return q


@triton.jit
def _rows_self_merge_gqa_fwd(qkv, cos, sin, o1, l1, seen, out, scale,
                             B: tl.constexpr, K: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, KP: tl.constexpr, VROPE: tl.constexpr, C_ROWS: tl.constexpr):
    b = tl.program_id(0); h = tl.program_id(1); hk = h // (HQ // HKV)
    ik = tl.arange(0, KP); hd = tl.arange(0, D // 2); d = tl.arange(0, D)
    mask_k = ik < K
    c = tl.load(cos + ik[:, None] * (D // 2) + hd[None, :], mask=mask_k[:, None], other=1.0).to(tl.float32)
    s = tl.load(sin + ik[:, None] * (D // 2) + hd[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
    stride_slot = (HQ + 2 * HKV) * D
    base_b = qkv + b * K * stride_slot
    q0 = tl.load(base_b + ik[:, None] * stride_slot + h * D + 2 * hd[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
    q1 = tl.load(base_b + ik[:, None] * stride_slot + h * D + 2 * hd[None, :] + 1, mask=mask_k[:, None], other=0.0).to(tl.float32)
    qr0 = (q0 * c - q1 * s).to(qkv.dtype.element_ty).to(tl.float32)
    qr1 = (q0 * s + q1 * c).to(qkv.dtype.element_ty).to(tl.float32)
    k0 = tl.load(base_b + ik[:, None] * stride_slot + (HQ + hk) * D + 2 * hd[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
    k1 = tl.load(base_b + ik[:, None] * stride_slot + (HQ + hk) * D + 2 * hd[None, :] + 1, mask=mask_k[:, None], other=0.0).to(tl.float32)
    kr0 = (k0 * c - k1 * s).to(qkv.dtype.element_ty).to(tl.float32)
    kr1 = (k0 * s + k1 * c).to(qkv.dtype.element_ty).to(tl.float32)
    scores = (tl.dot(qr0, tl.trans(kr0)) + tl.dot(qr1, tl.trans(kr1))) * scale
    vis_base = tl.load(seen + ik[:, None] * K + ik[None, :], mask=mask_k[:, None] & mask_k[None, :], other=False)
    vis = tl.where(b < C_ROWS, ik[:, None] >= ik[None, :], vis_base)
    scores = tl.where(vis & mask_k[:, None] & mask_k[None, :], scores, -float('inf'))
    m2 = tl.max(scores, axis=1)
    e2 = tl.where(vis & mask_k[:, None] & mask_k[None, :], tl.exp(scores - m2[:, None]), 0.0)
    sum_e2 = tl.sum(e2, axis=1)
    l2 = m2 + tl.log(tl.where(mask_k, sum_e2, 1.0))
    l1_val = tl.load(l1 + h * (B * K) + b * K + ik, mask=mask_k, other=0.0).to(tl.float32)
    mx = tl.maximum(l1_val, l2)
    a1 = tl.exp(l1_val - mx); a2 = tl.exp(l2 - mx)
    denom = a1 + a2
    if VROPE > 0:
        rot_v = (VROPE == 1) | ((VROPE == 2) & (hd[None, :] >= D // 4))
        cv = tl.where(rot_v, c, 1.0); sv = tl.where(rot_v, s, 0.0)
        v0 = tl.load(base_b + ik[:, None] * stride_slot + (HQ + HKV + hk) * D + 2 * hd[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
        v1 = tl.load(base_b + ik[:, None] * stride_slot + (HQ + HKV + hk) * D + 2 * hd[None, :] + 1, mask=mask_k[:, None], other=0.0).to(tl.float32)
        vr0 = (v0 * cv - v1 * sv).to(qkv.dtype.element_ty).to(tl.float32)
        vr1 = (v0 * sv + v1 * cv).to(qkv.dtype.element_ty).to(tl.float32)
        o2_0 = tl.dot(e2, vr0) / tl.where(mask_k, sum_e2, 1.0)[:, None]
        o2_1 = tl.dot(e2, vr1) / tl.where(mask_k, sum_e2, 1.0)[:, None]
        o1_0 = tl.load(o1 + ((b * K + ik[:, None]) * HQ + h) * D + 2 * hd[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
        o1_1 = tl.load(o1 + ((b * K + ik[:, None]) * HQ + h) * D + 2 * hd[None, :] + 1, mask=mask_k[:, None], other=0.0).to(tl.float32)
        m0 = ((o1_0 * a1[:, None] + o2_0 * a2[:, None]) / denom[:, None]).to(qkv.dtype.element_ty).to(tl.float32)
        m1 = ((o1_1 * a1[:, None] + o2_1 * a2[:, None]) / denom[:, None]).to(qkv.dtype.element_ty).to(tl.float32)
        u0 = m0 * cv + m1 * sv
        u1 = -m0 * sv + m1 * cv
        tl.store(out + ((b * K + ik[:, None]) * HQ + h) * D + 2 * hd[None, :], u0.to(out.dtype.element_ty), mask=mask_k[:, None])
        tl.store(out + ((b * K + ik[:, None]) * HQ + h) * D + 2 * hd[None, :] + 1, u1.to(out.dtype.element_ty), mask=mask_k[:, None])
    else:
        v = tl.load(base_b + ik[:, None] * stride_slot + (HQ + HKV + hk) * D + d[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
        o2 = tl.dot(e2, v) / tl.where(mask_k, sum_e2, 1.0)[:, None]
        o1_val = tl.load(o1 + ((b * K + ik[:, None]) * HQ + h) * D + d[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
        merged = (o1_val * a1[:, None] + o2 * a2[:, None]) / denom[:, None]
        tl.store(out + ((b * K + ik[:, None]) * HQ + h) * D + d[None, :], merged.to(out.dtype.element_ty), mask=mask_k[:, None])


def rows_self_merge_gqa(qkv, cos, sin, o1, l1, seen, scale, hq, hkv, d, vrope=0, c_rows=0):
    B, K = qkv.shape[:2]
    out = torch.empty((B, K, hq * d), dtype=qkv.dtype, device=qkv.device)
    KP = max(16, triton.next_power_of_2(K))
    _rows_self_merge_gqa_fwd[(B, hq)](qkv.contiguous(), cos.contiguous(), sin.contiguous(), o1.contiguous(), l1.contiguous(), seen.contiguous(), out, scale, B=B, K=K, HQ=int(hq), HKV=int(hkv), D=int(d), KP=KP, VROPE=int(vrope), C_ROWS=int(c_rows))
    return out


@triton.jit
def _rotate_rows_q_fwd(qkv, cos, sin, qr, K, H: tl.constexpr, D: tl.constexpr, STRIDE_SLOT: tl.constexpr):
    bk = tl.program_id(0); h = tl.program_id(1)
    k = bk % K
    i = tl.arange(0, D // 2)
    c = tl.load(cos + k * (D // 2) + i).to(tl.float32)
    s = tl.load(sin + k * (D // 2) + i).to(tl.float32)
    src = qkv + bk * STRIDE_SLOT + h * D
    a = tl.load(src + 2 * i).to(tl.float32)
    b = tl.load(src + 2 * i + 1).to(tl.float32)
    dst = qr + (bk * H + h) * D
    tl.store(dst + 2 * i, (a * c - b * s).to(qr.dtype.element_ty))
    tl.store(dst + 2 * i + 1, (a * s + b * c).to(qr.dtype.element_ty))


def rotate_rows_q(qkv, cos, sin, hq, hd):
    B, K = qkv.shape[:2]
    qkv_c = qkv.contiguous()
    stride_slot = qkv_c.view(B * K, -1).shape[1]
    qr = torch.empty((B * K, hq, hd), dtype=qkv.dtype, device=qkv.device)
    _rotate_rows_q_fwd[(B * K, hq)](qkv_c, cos.contiguous(), sin.contiguous(), qr, K, H=int(hq), D=int(hd), STRIDE_SLOT=int(stride_slot))
    return qr


@triton.jit
def _ptr8_lse_fwd(raw, lg, upto, lse_out, Q, N, scale, HP: tl.constexpr, BLOCK_N: tl.constexpr):
    q = tl.program_id(0)
    h = tl.program_id(1)
    u = tl.minimum(tl.maximum(tl.load(upto), 0), N)
    lag = tl.load(lg + q * HP + h)
    a_lo = tl.maximum(0, -lag)
    a_hi = tl.minimum(u, u - lag)
    if a_lo >= a_hi:
        tl.store(lse_out + q * HP + h, 0.0)
        return
    base = raw + (h * Q + q) * N
    m_cur = -float('inf')
    d_cur = 0.0
    found = 0
    a0 = (a_lo // BLOCK_N) * BLOCK_N
    while a0 < a_hi:
        cols = a0 + tl.arange(0, BLOCK_N)
        mask = (cols >= a_lo) & (cols < a_hi)
        x = tl.load(base + cols, mask=mask, other=-float('inf')).to(tl.float32) * scale
        m_blk = tl.max(x, axis=0)
        m_new = tl.maximum(m_cur, m_blk)
        alpha = tl.where(found > 0, tl.exp(m_cur - m_new), 0.0)
        d_cur = d_cur * alpha + tl.sum(tl.where(mask, tl.exp(x - m_new), 0.0), axis=0)
        m_cur = m_new
        found = 1
        a0 += BLOCK_N
    tl.store(lse_out + q * HP + h, m_cur + tl.log(d_cur))


@triton.jit
def _ptri_lse_fwd(raw_i, has_2, lag_2, tok_2, ids, upto, has_ji_out, lsei_out, Qi, N, scale, HI: tl.constexpr, BLOCK_N: tl.constexpr):
    q = tl.program_id(0)
    m = tl.program_id(1)
    has_anc = tl.load(has_2 + q * HI + m)
    if not has_anc:
        tl.store(has_ji_out + m * Qi + q, False)
        tl.store(lsei_out + q * HI + m, 0.0)
        return
    u = tl.minimum(tl.maximum(tl.load(upto), 0), N)
    lag = tl.load(lag_2 + q * HI + m)
    a_lo = tl.maximum(0, -lag)
    a_hi = tl.minimum(u, u - lag)
    if a_lo >= a_hi:
        tl.store(has_ji_out + m * Qi + q, False)
        tl.store(lsei_out + q * HI + m, 0.0)
        return
    tok = tl.load(tok_2 + q * HI + m)
    base = raw_i + (m * Qi + q) * N
    m_cur = -float('inf')
    d_cur = 0.0
    found = 0
    a0 = (a_lo // BLOCK_N) * BLOCK_N
    while a0 < a_hi:
        cols = a0 + tl.arange(0, BLOCK_N)
        in_rng = (cols >= a_lo) & (cols < a_hi)
        id_c = tl.load(ids + cols, mask=in_rng, other=-1)
        valid = in_rng & (id_c == tok)
        if tl.sum(valid.to(tl.int32), axis=0) > 0:
            x = tl.load(base + cols, mask=valid, other=-float('inf')).to(tl.float32) * scale
            m_blk = tl.max(x, axis=0)
            m_new = tl.maximum(m_cur, m_blk)
            alpha = tl.where(found > 0, tl.exp(m_cur - m_new), 0.0)
            d_cur = d_cur * alpha + tl.sum(tl.where(valid, tl.exp(x - m_new), 0.0), axis=0)
            m_cur = m_new
            found = 1
        a0 += BLOCK_N
    tl.store(has_ji_out + m * Qi + q, found > 0)
    tl.store(lsei_out + q * HI + m, tl.where(found > 0, m_cur + tl.log(d_cur), 0.0))


@triton.jit
def _ptr_mix_pos_fwd(
    raw, lg, lse8, pi, has_j8,
    raw_i, has_ji, lag_2, tok_2, lsei, ids,
    upto, p_pos, Q, Qi, N, scale,
    HP: tl.constexpr, HI: tl.constexpr, P_STRIDE: tl.constexpr,
    HAS_ISL: tl.constexpr, BLOCK_N: tl.constexpr,
):
    q = tl.program_id(0)
    bn = tl.program_id(1)
    j0 = bn * BLOCK_N
    j = j0 + tl.arange(0, BLOCK_N)
    in_n = j < N
    u = tl.minimum(tl.maximum(tl.load(upto), 0), N)
    if j0 >= u:
        tl.store(p_pos + q * N + j, 0.0, mask=in_n)
        return
    j_ok = j < u
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for h in tl.static_range(0, HP):
        hj = tl.load(has_j8 + h * Q + q)
        if hj:
            w_h = tl.load(pi + q * P_STRIDE + h).to(tl.float32)
            lag = tl.load(lg + q * HP + h)
            lse_h = tl.load(lse8 + q * HP + h)
            a = j - lag
            v = j_ok & (a >= 0) & (a < u)
            r = tl.load(raw + (h * Q + q) * N + a, mask=v, other=-float('inf')).to(tl.float32) * scale
            acc += tl.where(v, w_h * tl.exp(r - lse_h), 0.0)
    if HAS_ISL == 1:
        if q < Qi:
            for m in tl.static_range(0, HI):
                hm = tl.load(has_ji + m * Qi + q)
                if hm:
                    w_m = tl.load(pi + q * P_STRIDE + HP + m).to(tl.float32)
                    lag_m = tl.load(lag_2 + q * HI + m)
                    tok_m = tl.load(tok_2 + q * HI + m)
                    lse_m = tl.load(lsei + q * HI + m)
                    ai = j - lag_m
                    vi_rng = j_ok & (ai >= 0) & (ai < u)
                    id_a = tl.load(ids + ai, mask=vi_rng, other=-1)
                    vi = vi_rng & (id_a == tok_m)
                    ri = tl.load(raw_i + (m * Qi + q) * N + ai, mask=vi, other=-float('inf')).to(tl.float32) * scale
                    acc += tl.where(vi, w_m * tl.exp(ri - lse_m), 0.0)
    tl.store(p_pos + q * N + j, acc, mask=in_n)


@torch.library.custom_op('drafter::displaced_ptr_pos_prob', mutates_args=())
def displaced_ptr_pos_prob(raw: torch.Tensor, lg: torch.Tensor, g_raw: torch.Tensor, upto: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    HP, Q, N = raw.shape
    M_modes = g_raw.shape[1]
    raw_c = raw.contiguous()
    lg_c = lg.contiguous()
    u_cl = upto.clamp(0, N)
    a_lo = (-lg_c).clamp(min=0)
    a_hi = torch.minimum(u_cl, u_cl - lg_c)
    has_stack8 = a_lo < a_hi
    has_j8 = has_stack8.transpose(0, 1).contiguous()
    lse8 = torch.empty((Q, HP), dtype=torch.float32, device=raw.device)
    block_n = 512
    _ptr8_lse_fwd[(Q, HP)](raw_c, lg_c, upto, lse8, Q, N, scale, HP=int(HP), BLOCK_N=block_n)
    if M_modes == HP + 1:
        mode_valid = torch.cat([has_stack8, torch.ones((Q, 1), dtype=torch.bool, device=raw.device)], dim=-1)
    else:
        pad_false = torch.zeros((Q, M_modes - HP - 1), dtype=torch.bool, device=raw.device)
        mode_valid = torch.cat([has_stack8, pad_false, torch.ones((Q, 1), dtype=torch.bool, device=raw.device)], dim=-1)
    pi = g_raw.masked_fill(~mode_valid, float('-inf')).softmax(dim=-1).contiguous()
    p_pos = torch.empty((Q, N), dtype=torch.float32, device=raw.device)
    _ptr_mix_pos_fwd[(Q, triton.cdiv(N, block_n))](
        raw_c, lg_c, lse8, pi, has_j8,
        raw_c, has_j8, lg_c, lg_c, lse8, lg_c,
        upto, p_pos, Q, 0, N, scale,
        HP=int(HP), HI=1, P_STRIDE=int(M_modes), HAS_ISL=0, BLOCK_N=block_n,
    )
    return p_pos, pi[:, M_modes - 1:M_modes].contiguous()


@displaced_ptr_pos_prob.register_fake
def _(raw, lg, g_raw, upto, scale):
    Q, N = raw.shape[1], raw.shape[2]
    return raw.new_empty((Q, N), dtype=torch.float32), raw.new_empty((Q, 1), dtype=torch.float32)


@torch.library.custom_op('drafter::anchored_ptr_pos_prob', mutates_args=())
def anchored_ptr_pos_prob(
    raw: torch.Tensor, lg: torch.Tensor, raw_i: torch.Tensor,
    has_2: torch.Tensor, lag_2: torch.Tensor, tok_2: torch.Tensor, isl_bonus_q: torch.Tensor,
    ids: torch.Tensor, g_raw: torch.Tensor, upto: torch.Tensor, scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    HP, Q, N = raw.shape
    HI, Qi, _ = raw_i.shape
    M_modes = g_raw.shape[1]
    raw_c = raw.contiguous()
    lg_c = lg.contiguous()
    raw_ic = raw_i.contiguous()
    has_2c = has_2.contiguous()
    lag_2c = lag_2.contiguous()
    tok_2c = tok_2.contiguous()
    ids_c = ids.contiguous()
    u_cl = upto.clamp(0, N)
    a_lo = (-lg_c).clamp(min=0)
    a_hi = torch.minimum(u_cl, u_cl - lg_c)
    has_stack8 = a_lo < a_hi
    has_j8 = has_stack8.transpose(0, 1).contiguous()
    block_n = 512
    lse8 = torch.empty((Q, HP), dtype=torch.float32, device=raw.device)
    _ptr8_lse_fwd[(Q, HP)](raw_c, lg_c, upto, lse8, Q, N, scale, HP=int(HP), BLOCK_N=block_n)
    has_ji_q = torch.empty((HI, Qi), dtype=torch.bool, device=raw.device)
    lsei = torch.empty((Qi, HI), dtype=torch.float32, device=raw.device)
    _ptri_lse_fwd[(Qi, HI)](raw_ic, has_2c, lag_2c, tok_2c, ids_c, upto, has_ji_q, lsei, Qi, N, scale, HI=int(HI), BLOCK_N=block_n)
    if Qi < Q:
        has_stacki = torch.cat([has_ji_q.transpose(0, 1), torch.zeros((Q - Qi, HI), dtype=torch.bool, device=raw.device)], dim=0)
        isl_bonus = torch.cat([isl_bonus_q, torch.zeros((Q - Qi, HI), dtype=torch.float32, device=raw.device)], dim=0)
    else:
        has_stacki = has_ji_q.transpose(0, 1)
        isl_bonus = isl_bonus_q
    g_adj = torch.cat([g_raw[:, :HP], g_raw[:, HP:HP + HI] + isl_bonus, g_raw[:, HP + HI:]], dim=-1)
    mode_valid = torch.cat([has_stack8, has_stacki, torch.ones((Q, 1), dtype=torch.bool, device=raw.device)], dim=-1)
    pi = g_adj.masked_fill(~mode_valid, float('-inf')).softmax(dim=-1).contiguous()
    p_pos = torch.empty((Q, N), dtype=torch.float32, device=raw.device)
    _ptr_mix_pos_fwd[(Q, triton.cdiv(N, block_n))](
        raw_c, lg_c, lse8, pi, has_j8,
        raw_ic, has_ji_q, lag_2c, tok_2c, lsei, ids_c,
        upto, p_pos, Q, Qi, N, scale,
        HP=int(HP), HI=int(HI), P_STRIDE=int(M_modes), HAS_ISL=1, BLOCK_N=block_n,
    )
    return p_pos, pi[:, M_modes - 1:M_modes].contiguous()


@anchored_ptr_pos_prob.register_fake
def _(raw, lg, raw_i, has_2, lag_2, tok_2, isl_bonus_q, ids, g_raw, upto, scale):
    Q, N = raw.shape[1], raw.shape[2]
    return raw.new_empty((Q, N), dtype=torch.float32), raw.new_empty((Q, 1), dtype=torch.float32)


@triton.jit
def _adaptive_span_qkv_prep_fwd(
    raw, qkv, p_act, max_sharp, inv_ln2,
    H: tl.constexpr, D: tl.constexpr, RP: tl.constexpr, RP_PAD: tl.constexpr,
):
    m = tl.program_id(0)
    hid = tl.program_id(1)
    W: tl.constexpr = H * D
    STRIDE_IN: tl.constexpr = 3 * W + RP + H
    base_in = raw + m * STRIDE_IN
    if hid < H:
        qs = tl.load(base_in + 3 * W + RP + hid).to(tl.float32)
        sp = tl.where(qs > 20.0, qs, tl.log(1.0 + tl.exp(qs)))
        s = (tl.minimum(sp, max_sharp) * inv_ln2).to(raw.dtype.element_ty).to(tl.float32)
        di = tl.arange(0, D)
        base_out = qkv + m * (3 * W)
        qv = tl.load(base_in + hid * D + di).to(tl.float32)
        tl.store(base_out + hid * D + di, (qv * s).to(qkv.dtype.element_ty))
        tl.store(base_out + W + hid * D + di, tl.load(base_in + W + hid * D + di))
        tl.store(base_out + 2 * W + hid * D + di, tl.load(base_in + 2 * W + hid * D + di))
    else:
        ri = tl.arange(0, RP_PAD)
        rm = ri < RP
        pl = tl.load(base_in + 3 * W + ri, mask=rm, other=0.0).to(tl.float32)
        pa = pl / (1.0 + tl.exp(-pl))
        tl.store(p_act + m * RP + ri, pa.to(p_act.dtype.element_ty), mask=rm)


@torch.library.custom_op('drafter::adaptive_span_qkv_prep', mutates_args=())
def adaptive_span_qkv_prep(
    raw: torch.Tensor, max_sharp: float, inv_ln2: float, h: int, d: int, r_p: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    raw_c = raw.contiguous()
    m_rows = raw_c.shape[0]
    w = h * d
    qkv = torch.empty((m_rows, 3 * w), dtype=raw_c.dtype, device=raw_c.device)
    p_act = torch.empty((m_rows, r_p), dtype=raw_c.dtype, device=raw_c.device)
    rp_pad = max(16, triton.next_power_of_2(r_p))
    _adaptive_span_qkv_prep_fwd[(m_rows, h + 1)](
        raw_c, qkv, p_act, float(max_sharp), float(inv_ln2),
        H=int(h), D=int(d), RP=int(r_p), RP_PAD=int(rp_pad), num_warps=1,
    )
    return qkv, p_act


@adaptive_span_qkv_prep.register_fake
def _(raw, max_sharp, inv_ln2, h, d, r_p):
    m_rows = raw.shape[0]
    return raw.new_empty((m_rows, 3 * h * d)), raw.new_empty((m_rows, r_p))


@triton.jit
def _adaptive_span_post_attn_fwd(
    u_ptr, p_ptr, scale_ptr, z_ptr, norm_eps,
    H: tl.constexpr, D: tl.constexpr,
):
    m = tl.program_id(0)
    g = tl.program_id(1)
    he = 2 * g
    ho = 2 * g + 1
    D2: tl.constexpr = D // 2
    qi = tl.arange(0, D // 4)
    c_re = 2 * qi
    c_im = 2 * qi + 1
    o_re = D2 + 2 * qi
    o_im = D2 + 2 * qi + 1

    ue_base = u_ptr + (m * H + he) * D
    uo_base = u_ptr + (m * H + ho) * D
    pe_base = p_ptr + (m * H + he) * D
    po_base = p_ptr + (m * H + ho) * D

    ue_c0 = tl.load(ue_base + c_re).to(tl.float32)
    ue_c1 = tl.load(ue_base + c_im).to(tl.float32)
    ue_o0 = tl.load(ue_base + o_re).to(tl.float32)
    ue_o1 = tl.load(ue_base + o_im).to(tl.float32)

    uo_c0 = tl.load(uo_base + c_re).to(tl.float32)
    uo_c1 = tl.load(uo_base + c_im).to(tl.float32)
    uo_o0 = tl.load(uo_base + o_re).to(tl.float32)
    uo_o1 = tl.load(uo_base + o_im).to(tl.float32)

    pe_c0 = tl.load(pe_base + c_re).to(tl.float32)
    pe_c1 = tl.load(pe_base + c_im).to(tl.float32)
    pe_o0 = tl.load(pe_base + o_re).to(tl.float32)
    pe_o1 = tl.load(pe_base + o_im).to(tl.float32)

    po_c0 = tl.load(po_base + c_re).to(tl.float32)
    po_c1 = tl.load(po_base + c_im).to(tl.float32)
    po_o0 = tl.load(po_base + o_re).to(tl.float32)
    po_o1 = tl.load(po_base + o_im).to(tl.float32)

    le_c0 = ue_c0 + (pe_c0 * ue_c0 - pe_c1 * ue_c1) + (pe_o0 * ue_o0 + pe_o1 * ue_o1)
    le_c1 = ue_c1 + (pe_c0 * ue_c1 + pe_c1 * ue_c0) + (pe_o0 * ue_o1 - pe_o1 * ue_o0)
    le_o0 = ue_o0 + (pe_o0 * ue_c0 - pe_o1 * ue_c1) + (pe_c0 * ue_o0 + pe_c1 * ue_o1)
    le_o1 = ue_o1 + (pe_o0 * ue_c1 + pe_o1 * ue_c0) + (pe_c0 * ue_o1 - pe_c1 * ue_o0)

    lo_c0 = uo_c0 + (po_c0 * uo_c0 - po_c1 * uo_c1) + (po_o0 * uo_o0 + po_o1 * uo_o1)
    lo_c1 = uo_c1 + (po_c0 * uo_c1 + po_c1 * uo_c0) + (po_o0 * uo_o1 - po_o1 * uo_o0)
    lo_o0 = uo_o0 + (po_o0 * uo_c0 - po_o1 * uo_c1) + (po_c0 * uo_o0 + po_c1 * uo_o1)
    lo_o1 = uo_o1 + (po_o0 * uo_c1 + po_o1 * uo_c0) + (po_c0 * uo_o1 - po_c1 * uo_o0)

    sq_e = tl.sum(ue_c0 * ue_c0 + ue_c1 * ue_c1 + ue_o0 * ue_o0 + ue_o1 * ue_o1, axis=0)
    rstd_e = tl.rsqrt(sq_e / D + norm_eps)
    uhe_c0 = (ue_c0 * rstd_e).to(u_ptr.dtype.element_ty).to(tl.float32)
    uhe_c1 = (ue_c1 * rstd_e).to(u_ptr.dtype.element_ty).to(tl.float32)
    uhe_o0 = (ue_o0 * rstd_e).to(u_ptr.dtype.element_ty).to(tl.float32)
    uhe_o1 = (ue_o1 * rstd_e).to(u_ptr.dtype.element_ty).to(tl.float32)

    sq_o = tl.sum(uo_c0 * uo_c0 + uo_c1 * uo_c1 + uo_o0 * uo_o0 + uo_o1 * uo_o1, axis=0)
    rstd_o = tl.rsqrt(sq_o / D + norm_eps)
    uho_c0 = (uo_c0 * rstd_o).to(u_ptr.dtype.element_ty).to(tl.float32)
    uho_c1 = (uo_c1 * rstd_o).to(u_ptr.dtype.element_ty).to(tl.float32)
    uho_o0 = (uo_o0 * rstd_o).to(u_ptr.dtype.element_ty).to(tl.float32)
    uho_o1 = (uo_o1 * rstd_o).to(u_ptr.dtype.element_ty).to(tl.float32)

    prc0 = uhe_c0 * uho_c0 + uhe_c1 * uho_c1
    prc1 = uhe_c0 * uho_c1 - uhe_c1 * uho_c0
    pro0 = uhe_o0 * uho_o0 + uhe_o1 * uho_o1
    pro1 = uhe_o0 * uho_o1 - uhe_o1 * uho_o0

    se = tl.load(scale_ptr + he).to(u_ptr.dtype.element_ty).to(tl.float32)
    so = tl.load(scale_ptr + ho).to(u_ptr.dtype.element_ty).to(tl.float32)

    ze_base = z_ptr + (m * H + he) * D
    zo_base = z_ptr + (m * H + ho) * D
    tl.store(ze_base + c_re, (le_c0 + se * prc0).to(z_ptr.dtype.element_ty))
    tl.store(ze_base + c_im, (le_c1 + se * prc1).to(z_ptr.dtype.element_ty))
    tl.store(ze_base + o_re, (le_o0 + se * pro0).to(z_ptr.dtype.element_ty))
    tl.store(ze_base + o_im, (le_o1 + se * pro1).to(z_ptr.dtype.element_ty))

    tl.store(zo_base + c_re, (lo_c0 + so * prc0).to(z_ptr.dtype.element_ty))
    tl.store(zo_base + c_im, (lo_c1 - so * prc1).to(z_ptr.dtype.element_ty))
    tl.store(zo_base + o_re, (lo_o0 + so * pro0).to(z_ptr.dtype.element_ty))
    tl.store(zo_base + o_im, (lo_o1 - so * pro1).to(z_ptr.dtype.element_ty))


@torch.library.custom_op('drafter::adaptive_span_post_attn', mutates_args=())
def adaptive_span_post_attn(
    u_flat: torch.Tensor, p_flat: torch.Tensor, span_scale: torch.Tensor, norm_eps: float, h: int, d: int,
) -> torch.Tensor:
    u_c = u_flat.contiguous()
    p_c = p_flat.contiguous()
    sc_c = span_scale.contiguous()
    m_rows = u_c.shape[0]
    z_out = torch.empty_like(u_c)
    _adaptive_span_post_attn_fwd[(m_rows, h // 2)](
        u_c, p_c, sc_c, z_out, float(norm_eps), H=int(h), D=int(d), num_warps=1,
    )
    return z_out


@adaptive_span_post_attn.register_fake
def _(u_flat, p_flat, span_scale, norm_eps, h, d):
    return torch.empty_like(u_flat)


@triton.jit
def _row_top1_kernel(X_ptr, V_out_ptr, I_out_ptr, V_DIM, BLOCK_V: tl.constexpr):
    row = tl.program_id(0)
    base = row * V_DIM
    m1 = -1.0
    i1 = 0
    for off in range(0, V_DIM, BLOCK_V):
        cols = off + tl.arange(0, BLOCK_V)
        v = tl.load(X_ptr + base + cols, mask=cols < V_DIM, other=-1.0).to(tl.float32)
        tm1 = tl.max(v, axis=0)
        ti1 = tl.argmax(v, axis=0)
        better = tm1 > m1
        m1 = tl.where(better, tm1, m1)
        i1 = tl.where(better, off + ti1, i1)
    tl.store(V_out_ptr + row, m1)
    tl.store(I_out_ptr + row, i1.to(tl.int64))


@triton.jit
def _row_top2_kernel(X_ptr, V1_ptr, I1_ptr, V2_ptr, V_DIM, BLOCK_V: tl.constexpr):
    row = tl.program_id(0)
    base = row * V_DIM
    m1 = -1.0
    i1 = 0
    m2 = -1.0
    offs_b = tl.arange(0, BLOCK_V)
    for off in range(0, V_DIM, BLOCK_V):
        cols = off + offs_b
        v = tl.load(X_ptr + base + cols, mask=cols < V_DIM, other=-1.0).to(tl.float32)
        tm1 = tl.max(v, axis=0)
        ti1 = tl.argmax(v, axis=0)
        v_alt = tl.where(offs_b == ti1, -1.0, v)
        tm2 = tl.max(v_alt, axis=0)
        better = tm1 > m1
        m2 = tl.where(better, tl.maximum(m1, tm2), tl.maximum(m2, tm1))
        m1 = tl.where(better, tm1, m1)
        i1 = tl.where(better, off + ti1, i1)
    tl.store(V1_ptr + row, m1)
    tl.store(I1_ptr + row, i1.to(tl.int64))
    tl.store(V2_ptr + row, m2)


@torch.library.custom_op('drafter::row_top1', mutates_args=())
def row_top1(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    xc = x.contiguous()
    Q, V = xc.shape
    v1 = torch.empty((Q,), device=xc.device, dtype=torch.float32)
    i1 = torch.empty((Q,), device=xc.device, dtype=torch.int64)
    _row_top1_kernel[(Q,)](xc, v1, i1, V, BLOCK_V=2048, num_warps=8)
    return v1, i1


@row_top1.register_fake
def _(x):
    return x.new_empty(x.shape[0], dtype=torch.float32), x.new_empty(x.shape[0], dtype=torch.int64)


@torch.library.custom_op('drafter::row_top2', mutates_args=())
def row_top2(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xc = x.contiguous()
    Q, V = xc.shape
    v1 = torch.empty((Q,), device=xc.device, dtype=torch.float32)
    i1 = torch.empty((Q,), device=xc.device, dtype=torch.int64)
    v2 = torch.empty((Q,), device=xc.device, dtype=torch.float32)
    _row_top2_kernel[(Q,)](xc, v1, i1, v2, V, BLOCK_V=2048, num_warps=8)
    return v1, i1, v2


@row_top2.register_fake
def _(x):
    return (
        x.new_empty(x.shape[0], dtype=torch.float32),
        x.new_empty(x.shape[0], dtype=torch.int64),
        x.new_empty(x.shape[0], dtype=torch.float32),
    )


@triton.jit
def _sparse_mixed_topk_kernel(
    LOGITS_ptr, P_UNIQ_ptr, UNIQ_IDS_ptr, G_ptr, ACTIVE_ptr,
    V1_ptr, I1_ptr, V2_ptr,
    V_DIM, SPAN_DIM, U_COUNT_ptr,
    COMPUTE_TOP2: tl.constexpr,
    HAS_ACTIVE: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
 # Universal exact sparse-pointer mixed readout (shared by Official TF & native drafters):
 # Theorem: since p_ptr(v) == 0 for v not in S = {ids[:upto]}, exact global top-1 / top-2 of
 # P(v) = (1 - g) * softmax(z)_v + p_ptr(v) is GUARANTEED to lie in {v1_voc, v2_voc} U S!
 # Eliminates materializing (Q, V) FP32 softmax + (Q, V) scatter_add_ + (Q, V) top1/top2 scans!
    row = tl.program_id(0)
    if HAS_ACTIVE:
        if tl.load(ACTIVE_ptr + row) == 0:
            tl.store(V1_ptr + row, 0.0)
            tl.store(I1_ptr + row, tl.cast(0, tl.int64))
            if COMPUTE_TOP2:
                tl.store(V2_ptr + row, 0.0)
            return
    base_l = row * V_DIM
    g_val = tl.load(G_ptr + row).to(tl.float32)
    one_mg = 1.0 - g_val
    LOG2E: tl.constexpr = 1.4426950408889634

 # Pass 1: single read of BF16 logits (V_DIM) -> online LSE (EX2) + lazy-argmax vocab top-2
    m_max = -1.0e30
    sum_e = 0.0
    z1 = -1.0e30
    v1 = 0
    z2 = -1.0e30
    v2 = 0
    offs_b = tl.arange(0, BLOCK_V)
    for off in range(0, V_DIM, BLOCK_V):
        cols = off + offs_b
        mask = cols < V_DIM
        z = tl.load(LOGITS_ptr + base_l + cols, mask=mask, other=-1.0e30).to(tl.float32)
        tm1 = tl.max(z, axis=0)
        new_m = tl.maximum(m_max, tm1)
        sum_e = sum_e * tl.exp2((m_max - new_m) * LOG2E) + tl.sum(tl.where(mask, tl.exp2((z - new_m) * LOG2E), 0.0), axis=0)
        m_max = new_m

        if COMPUTE_TOP2:
            if tm1 > z2:
                ti1 = tl.argmax(z, axis=0)
                if tm1 > z1:
                    z_alt = tl.where(offs_b == ti1, -1.0e30, z)
                    tm2 = tl.max(z_alt, axis=0)
                    if z1 >= tm2:
                        z2 = z1
                        v2 = v1
                    else:
                        z2 = tm2
                        v2 = off + tl.argmax(z_alt, axis=0)
                    z1 = tm1
                    v1 = off + ti1
                else:
                    z2 = tm1
                    v2 = off + ti1
        else:
            if tm1 > z1:
                z1 = tm1
                v1 = off + tl.argmax(z, axis=0)

    lse = m_max + tl.log(sum_e)

 # Pass 2: vectorized scan over unique pointer tokens S (only <= span tokens, 32x smaller than V!)
    u_cnt = tl.load(U_COUNT_ptr)
    base_p = row * SPAN_DIM
    p1_best = -1.0
    i1_best = 0
    p2_best = -1.0
    seen_v1 = 0
    seen_v2 = 0
    offs_s = tl.arange(0, BLOCK_S)
    for soff in range(0, SPAN_DIM, BLOCK_S):
        scols = soff + offs_s
        smask = (scols < SPAN_DIM) & (scols < u_cnt)
        uid = tl.load(UNIQ_IDS_ptr + scols, mask=smask, other=0).to(tl.int32)
        p_ptr = tl.load(P_UNIQ_ptr + base_p + scols, mask=smask, other=0.0).to(tl.float32)
        z_u = tl.load(LOGITS_ptr + base_l + uid, mask=smask, other=-1.0e30).to(tl.float32)
        prob_u = tl.where(smask, p_ptr + one_mg * tl.exp2((z_u - lse) * LOG2E), -1.0)

        seen_v1 += tl.sum((smask & (uid == v1)).to(tl.int32), axis=0)
        if COMPUTE_TOP2:
            seen_v2 += tl.sum((smask & (uid == v2)).to(tl.int32), axis=0)

        pm1 = tl.max(prob_u, axis=0)
        if pm1 > p2_best:
            pi1_loc = tl.argmax(prob_u, axis=0)
            pi1_id = tl.sum(tl.where(offs_s == pi1_loc, uid, 0), axis=0)
            if COMPUTE_TOP2:
                prob_alt = tl.where(offs_s == pi1_loc, -1.0, prob_u)
                pm2 = tl.max(prob_alt, axis=0)
                better = (pm1 > p1_best) | ((pm1 == p1_best) & (pi1_id < i1_best))
                p2_best = tl.where(better, tl.maximum(p1_best, pm2), tl.maximum(p2_best, pm1))
                p1_best = tl.where(better, pm1, p1_best)
                i1_best = tl.where(better, pi1_id, i1_best)
            else:
                better = (pm1 > p1_best) | ((pm1 == p1_best) & (pi1_id < i1_best))
                p1_best = tl.where(better, pm1, p1_best)
                i1_best = tl.where(better, pi1_id, i1_best)

 # Merge v1 (if not in S) and v2 (if COMPUTE_TOP2 and not in S)
    pv1 = one_mg * tl.exp2((z1 - lse) * LOG2E)
    if seen_v1 == 0:
        b1 = (pv1 > p1_best) | ((pv1 == p1_best) & (v1 < i1_best))
        if COMPUTE_TOP2:
            p2_best = tl.where(b1, p1_best, tl.maximum(p2_best, pv1))
        p1_best = tl.where(b1, pv1, p1_best)
        i1_best = tl.where(b1, v1, i1_best)

    if COMPUTE_TOP2:
        pv2 = one_mg * tl.exp2((z2 - lse) * LOG2E)
        if seen_v2 == 0:
            b2 = (pv2 > p1_best) | ((pv2 == p1_best) & (v2 < i1_best))
            p2_best = tl.where(b2, p1_best, tl.maximum(p2_best, pv2))
            p1_best = tl.where(b2, pv2, p1_best)
            i1_best = tl.where(b2, v2, i1_best)

    tl.store(V1_ptr + row, p1_best)
    tl.store(I1_ptr + row, i1_best.to(tl.int64))
    if COMPUTE_TOP2:
        tl.store(V2_ptr + row, p2_best)


@torch.library.custom_op('drafter::sparse_mixed_top1', mutates_args=())
def sparse_mixed_top1(
    logits: torch.Tensor, p_uniq: torch.Tensor, uniq_ids: torch.Tensor, g: torch.Tensor, u_count: torch.Tensor,
    active: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    lc = logits.contiguous()
    pc = p_uniq.contiguous()
    uc = uniq_ids.contiguous()
    gc = g.contiguous()
    has_act = active is not None
    ac = active.contiguous() if has_act else gc
    Q, V = lc.shape
    S = pc.shape[1]
    v1 = torch.empty((Q,), device=lc.device, dtype=torch.float32)
    i1 = torch.empty((Q,), device=lc.device, dtype=torch.int64)
    block_s = 256 if S <= 256 else (512 if S <= 512 else 1024)
    _sparse_mixed_topk_kernel[(Q,)](
        lc, pc, uc, gc, ac, v1, i1, v1, V, S, u_count,
        COMPUTE_TOP2=False, HAS_ACTIVE=has_act, BLOCK_V=2048, BLOCK_S=block_s, num_warps=4,
    )
    return v1, i1


@sparse_mixed_top1.register_fake
def _(logits, p_uniq, uniq_ids, g, u_count, active=None):
    return logits.new_empty(logits.shape[0], dtype=torch.float32), logits.new_empty(logits.shape[0], dtype=torch.int64)


@torch.library.custom_op('drafter::sparse_mixed_top2', mutates_args=())
def sparse_mixed_top2(
    logits: torch.Tensor, p_uniq: torch.Tensor, uniq_ids: torch.Tensor, g: torch.Tensor, u_count: torch.Tensor,
    active: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lc = logits.contiguous()
    pc = p_uniq.contiguous()
    uc = uniq_ids.contiguous()
    gc = g.contiguous()
    has_act = active is not None
    ac = active.contiguous() if has_act else gc
    Q, V = lc.shape
    S = pc.shape[1]
    v1 = torch.empty((Q,), device=lc.device, dtype=torch.float32)
    i1 = torch.empty((Q,), device=lc.device, dtype=torch.int64)
    v2 = torch.empty((Q,), device=lc.device, dtype=torch.float32)
    block_s = 256 if S <= 256 else (512 if S <= 512 else 1024)
    _sparse_mixed_topk_kernel[(Q,)](
        lc, pc, uc, gc, ac, v1, i1, v2, V, S, u_count,
        COMPUTE_TOP2=True, HAS_ACTIVE=has_act, BLOCK_V=2048, BLOCK_S=block_s, num_warps=4,
    )
    return v1, i1, v2


@sparse_mixed_top2.register_fake
def _(logits, p_uniq, uniq_ids, g, u_count, active=None):
    return (
        logits.new_empty(logits.shape[0], dtype=torch.float32),
        logits.new_empty(logits.shape[0], dtype=torch.int64),
        logits.new_empty(logits.shape[0], dtype=torch.float32),
    )
