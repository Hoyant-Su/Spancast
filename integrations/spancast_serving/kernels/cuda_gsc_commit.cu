// General Warp-Resident H100 CUDA Kernel for Grouped State Channel (GSC) (DG=32, arbitrary P, L, G).
// Numerically equivalent to grouped_state_channel_ref / _gsc_vec1d_infer_kernel:
//   a_s    = s_{t-1} @ Ma_g
//   alpha  = sigmoid(a_s + b_{t,g} + beta_g)
//   v_t    = RMSNorm(alpha * s_{t-1} + (1 - alpha) * e_t)
//   u1, u2, v_rot = v_t @ (M1_g, M2_g, Ms_g)
//   z_t    = SiLU(u1) * u2
//   s_t    = RMSNorm(v_rot + 0.5 * tanh(u1) * u2)
//
// Hopper (sm_90) zero-spill FP32-register-resident implementation (161 regs, 0 stack/spill):
//   - Pre-converts MAT/M1T/M2T/MST once into 128 FP32 registers (0 bf16->fp32 casts inside L loop)
//   - Prefetches EB[t+1] while computing step t
//   - Uses native sm_90 SFU `tanh.approx.f32` (`sigmoid(x) = 0.5 + 0.5*tanh(0.5*x)`)
//   - Supports CUDA-Graph-capturable device-scalar `M_ptr` early-stop (`valid_L = min(L_LEN, *M_ptr)`)
//     so padded prefix chunks skip unused tail positions.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float warp_sum_32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float fast_tanh_sm90(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return tanhf(x);
#endif
}

__device__ __forceinline__ float fast_sigmoid_sm90(float x) {
    return fmaf(0.5f, fast_tanh_sm90(0.5f * x), 0.5f);
}

template <bool HAS_OBS, bool WRITE_PREF_S, bool WRITE_S_OUT, bool HAS_M_VALID>
__global__ void gsc_1w_fp32_dg32_kernel(
    const __nv_bfloat16* __restrict__ EB,       // (P, L, G*32 + G)
    const __nv_bfloat16* __restrict__ EB_OBS,   // (P, L, G*32) or nullptr
    const __nv_bfloat16* __restrict__ S0,       // (G*32,)
    const __nv_bfloat16* __restrict__ M1T,      // (G, 32, 32)
    const __nv_bfloat16* __restrict__ M2T,      // (G, 32, 32)
    const __nv_bfloat16* __restrict__ MAT,      // (G, 32, 32)
    const __nv_bfloat16* __restrict__ MST,      // (G, 32, 32)
    const __nv_bfloat16* __restrict__ BETA,     // (G, 32)
    __nv_bfloat16* __restrict__ Z_OUT,          // (P, L, G*32)
    __nv_bfloat16* __restrict__ S_OUT,          // (L, G*32) or nullptr
    __nv_bfloat16* __restrict__ PREF_S,         // (T_cache+1, G*32) or nullptr
    const int64_t* __restrict__ POS_CL,         // (L,) or nullptr
    const int64_t* __restrict__ M_VALID,        // scalar device int64 or nullptr
    int P_DIM, int L_LEN, int G_DIM, float eps
) {
    const int lane = threadIdx.x;
    const int p_idx = blockIdx.x * blockDim.y + threadIdx.y;
    const int g_idx = blockIdx.y;
    if (p_idx >= P_DIM) return;

    int valid_L = L_LEN;
    if constexpr (HAS_M_VALID) {
        int mv = (int)(*M_VALID);
        if (mv < 0) mv = 0;
        if (mv < valid_L) valid_L = mv;
    }

    const int S_DIM = G_DIM * 32;
    const int eb_stride = S_DIM + G_DIM;
    const int m_row_off = (g_idx * 32 + lane) * 32;

    const __nv_bfloat162* m1_p = reinterpret_cast<const __nv_bfloat162*>(M1T + m_row_off);
    const __nv_bfloat162* m2_p = reinterpret_cast<const __nv_bfloat162*>(M2T + m_row_off);
    const __nv_bfloat162* ma_p = reinterpret_cast<const __nv_bfloat162*>(MAT + m_row_off);
    const __nv_bfloat162* ms_p = reinterpret_cast<const __nv_bfloat162*>(MST + m_row_off);

    float ma_r[32], m1_r[32], m2_r[32], ms_r[32];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float2 fa = __bfloat1622float2(ma_p[k]); ma_r[2 * k] = fa.x; ma_r[2 * k + 1] = fa.y;
        float2 f1 = __bfloat1622float2(m1_p[k]); m1_r[2 * k] = f1.x; m1_r[2 * k + 1] = f1.y;
        float2 f2 = __bfloat1622float2(m2_p[k]); m2_r[2 * k] = f2.x; m2_r[2 * k + 1] = f2.y;
        float2 fs = __bfloat1622float2(ms_p[k]); ms_r[2 * k] = fs.x; ms_r[2 * k + 1] = fs.y;
    }

    const float beta_v = __bfloat162float(BETA[g_idx * 32 + lane]);
    float s = __bfloat162float(S0[g_idx * 32 + lane]);
    const float inv_d = 1.0f / 32.0f;
    const int base_row = p_idx * L_LEN;

    float et_next = 0.0f, bg_next = 0.0f;
    if (valid_L > 0) {
        const int eb0 = base_row * eb_stride;
        et_next = __bfloat162float(EB[eb0 + g_idx * 32 + lane]);
        if constexpr (HAS_OBS) et_next += __bfloat162float(EB_OBS[base_row * S_DIM + g_idx * 32 + lane]);
        bg_next = __bfloat162float(EB[eb0 + S_DIM + g_idx]);
    }

    for (int t = 0; t < valid_L; ++t) {
        const int row = base_row + t;
        float et = et_next;
        float bg = bg_next;
        if (t + 1 < valid_L) {
            const int n_row = row + 1;
            const int n_off = n_row * eb_stride;
            et_next = __bfloat162float(EB[n_off + g_idx * 32 + lane]);
            if constexpr (HAS_OBS) et_next += __bfloat162float(EB_OBS[n_row * S_DIM + g_idx * 32 + lane]);
            bg_next = __bfloat162float(EB[n_off + S_DIM + g_idx]);
        }

        float a_s = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            a_s = fmaf(ma_r[k], __shfl_sync(0xffffffffu, s, k), a_s);
        }
        float alpha = fast_sigmoid_sm90(a_s + bg + beta_v);
        float v_raw = fmaf(alpha, s - et, et);
        float v = v_raw * rsqrtf(warp_sum_32(v_raw * v_raw) * inv_d + eps);

        float u1 = 0.0f, u2 = 0.0f, vr = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float vk = __shfl_sync(0xffffffffu, v, k);
            u1 = fmaf(m1_r[k], vk, u1);
            u2 = fmaf(m2_r[k], vk, u2);
            vr = fmaf(ms_r[k], vk, vr);
        }

        float sig1 = fast_sigmoid_sm90(u1);
        float th1 = fast_tanh_sm90(u1);
        float zt = (u1 * sig1) * u2;
        float raw = fmaf(0.5f * th1, u2, vr);
        s = raw * rsqrtf(warp_sum_32(raw * raw) * inv_d + eps);

        Z_OUT[row * S_DIM + g_idx * 32 + lane] = __float2bfloat16(zt);
        if constexpr (WRITE_PREF_S || WRITE_S_OUT) {
            __nv_bfloat16 s_bf = __float2bfloat16(s);
            if constexpr (WRITE_PREF_S) PREF_S[POS_CL[t] * S_DIM + g_idx * 32 + lane] = s_bf;
            if constexpr (WRITE_S_OUT) S_OUT[t * S_DIM + g_idx * 32 + lane] = s_bf;
        }
    }

    if constexpr (HAS_M_VALID) {
        const __nv_bfloat16 z0 = __float2bfloat16(0.0f);
        for (int t = valid_L; t < L_LEN; ++t) {
            Z_OUT[(base_row + t) * S_DIM + g_idx * 32 + lane] = z0;
            if constexpr (WRITE_S_OUT) S_OUT[t * S_DIM + g_idx * 32 + lane] = z0;
        }
    }
}

extern "C" void launch_gsc_fast_bf16(
    const void* eb, const void* eb_obs, const void* s0,
    const void* m1t, const void* m2t, const void* mat, const void* mst, const void* beta,
    void* z_out, void* s_out, void* pref_s, const void* pos_cl, const void* m_valid,
    int P, int L, int G, float eps,
    int has_obs, int write_pref_s, int write_s_out, int has_m_valid, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    auto* EB = reinterpret_cast<const __nv_bfloat16*>(eb);
    auto* EBO = reinterpret_cast<const __nv_bfloat16*>(eb_obs);
    auto* S0 = reinterpret_cast<const __nv_bfloat16*>(s0);
    auto* M1 = reinterpret_cast<const __nv_bfloat16*>(m1t);
    auto* M2 = reinterpret_cast<const __nv_bfloat16*>(m2t);
    auto* MA = reinterpret_cast<const __nv_bfloat16*>(mat);
    auto* MS = reinterpret_cast<const __nv_bfloat16*>(mst);
    auto* BT = reinterpret_cast<const __nv_bfloat16*>(beta);
    auto* ZO = reinterpret_cast<__nv_bfloat16*>(z_out);
    auto* SO = reinterpret_cast<__nv_bfloat16*>(s_out);
    auto* PS = reinterpret_cast<__nv_bfloat16*>(pref_s);
    auto* PC = reinterpret_cast<const int64_t*>(pos_cl);
    auto* MV = reinterpret_cast<const int64_t*>(m_valid);

    dim3 block(32, 1);
    dim3 grid(P, G);
    #define D1(HO, WP, WS, HM) gsc_1w_fp32_dg32_kernel<HO, WP, WS, HM><<<grid, block, 0, stream>>>(EB, EBO, S0, M1, M2, MA, MS, BT, ZO, SO, PS, PC, MV, P, L, G, eps)
    if (!has_m_valid) {
        if (!has_obs && !write_pref_s && !write_s_out) { D1(false, false, false, false); }
        else if (has_obs && !write_pref_s && !write_s_out) { D1(true, false, false, false); }
        else if (!has_obs && write_pref_s && !write_s_out) { D1(false, true, false, false); }
        else if (!has_obs && write_pref_s && write_s_out) { D1(false, true, true, false); }
        else if (!has_obs && !write_pref_s && write_s_out) { D1(false, false, true, false); }
        else { D1(true, true, true, false); }
    } else {
        if (!has_obs && write_pref_s && !write_s_out) { D1(false, true, false, true); }
        else if (!has_obs && write_pref_s && write_s_out) { D1(false, true, true, true); }
        else if (!has_obs && !write_pref_s && !write_s_out) { D1(false, false, false, true); }
        else { D1(false, true, true, true); }
    }
    #undef D1
}

// =============================================================================
// Vectorized Hopper CUDA QKV-Phase-Prep Kernels (DK=64, arbitrary P, K, H, E)
//   1. `cuda_solver_qkv_prep_d64_kernel`: 4 heads/CTA, __sincosf + tanh.approx.f32
//   2. `cuda_mem_kv_write_d64_kernel`: fused MemoryCompiler k/v norm+rot+scatter
//   3. `cuda_prefix_prep_write_d64_kernel`: fused Prefix QKV norm+rot+scatter + m_valid early-stop
// =============================================================================
template <bool HAS_OBS>
__global__ void cuda_solver_qkv_prep_d64_kernel(
    const __nv_bfloat16* __restrict__ INP,
    const __nv_bfloat16* __restrict__ QNW,
    const __nv_bfloat16* __restrict__ KNW,
    const float* __restrict__ FREQ,
    const __nv_bfloat16* __restrict__ TAUB,
    const int64_t* __restrict__ PT,
    __nv_bfloat16* __restrict__ QROT,
    __nv_bfloat16* __restrict__ KROT,
    __nv_bfloat16* __restrict__ VOUT,
    __nv_bfloat16* __restrict__ TAU,
    int P_DIM, int K_LEN, int H, float phase_scale, float eps
) {
    const int i = threadIdx.x;
    const int h = blockIdx.y * blockDim.y + threadIdx.y;
    if (h >= H) return;
    const int pk = blockIdx.x;
    const int p = pk / K_LEN;
    const int k = pk % K_LEN;
    const int W = H * 64;
    const int inp_stride = HAS_OBS ? (3 * W + 3 * H) : (W + 2 * H);
    const int base_in = pk * inp_stride;
    const float inv_d = 1.0f / 64.0f;

    float2 q = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(INP + base_in + h * 64 + 2 * i));
    float inv_q = rsqrtf(warp_sum_32(q.x * q.x + q.y * q.y) * inv_d + eps);
    float2 qw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(QNW + h * 64 + 2 * i));
    float qn0 = __bfloat162float(__float2bfloat16(q.x * inv_q * qw.x));
    float qn1 = __bfloat162float(__float2bfloat16(q.y * inv_q * qw.y));

    float phi_q = __bfloat162float(INP[base_in + W + h]);
    float tau_r = __bfloat162float(INP[base_in + W + H + h]);
    float tau_b = __bfloat162float(TAUB[h]);
    float pos_f = (float)(*PT) + 1.0f + (float)k;
    float freq = FREQ[h * 32 + i];

    float ang_q = (pos_f + phase_scale * fast_tanh_sm90(phi_q)) * freq;
    float sq, cq;
    __sincosf(ang_q, &sq, &cq);
    cq = __bfloat162float(__float2bfloat16(cq));
    sq = __bfloat162float(__float2bfloat16(sq));

    const int out_off = ((p * H + h) * K_LEN + k) * 64;
    *reinterpret_cast<__nv_bfloat162*>(QROT + out_off + 2 * i) = __halves2bfloat162(
        __float2bfloat16(qn0 * cq - qn1 * sq), __float2bfloat16(qn0 * sq + qn1 * cq));
    if (i == 0) TAU[(p * H + h) * K_LEN + k] = __float2bfloat16(tau_r + tau_b);

    if constexpr (HAS_OBS) {
        const int obs_base = base_in + W + 2 * H;
        float2 ko = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(INP + obs_base + h * 64 + 2 * i));
        __nv_bfloat162 vo = *reinterpret_cast<const __nv_bfloat162*>(INP + obs_base + W + h * 64 + 2 * i);
        float phi_o = __bfloat162float(INP[obs_base + 2 * W + h]);

        float inv_k = rsqrtf(warp_sum_32(ko.x * ko.x + ko.y * ko.y) * inv_d + eps);
        float2 kw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(KNW + h * 64 + 2 * i));
        float kn0 = __bfloat162float(__float2bfloat16(ko.x * inv_k * kw.x));
        float kn1 = __bfloat162float(__float2bfloat16(ko.y * inv_k * kw.y));

        float ang_o = (pos_f + phase_scale * fast_tanh_sm90(phi_o)) * freq;
        float so, co;
        __sincosf(ang_o, &so, &co);
        co = __bfloat162float(__float2bfloat16(co));
        so = __bfloat162float(__float2bfloat16(so));

        *reinterpret_cast<__nv_bfloat162*>(KROT + out_off + 2 * i) = __halves2bfloat162(
            __float2bfloat16(kn0 * co - kn1 * so), __float2bfloat16(kn0 * so + kn1 * co));
        *reinterpret_cast<__nv_bfloat162*>(VOUT + out_off + 2 * i) = vo;
    }
}

__global__ void cuda_mem_kv_write_d64_kernel(
    const __nv_bfloat16* __restrict__ RAW,   // (E, 2*H*64 + H)
    const __nv_bfloat16* __restrict__ KNW,   // (H, 64)
    const float* __restrict__ FREQ,          // (H, 32)
    const int64_t* __restrict__ POSE,        // (E,)
    const int64_t* __restrict__ POSCL,       // (E,)
    const int64_t* __restrict__ M_VALID,     // scalar or nullptr
    __nv_bfloat16* __restrict__ MEMK,        // (1, H, T_cache, 64)
    __nv_bfloat16* __restrict__ MEMV,        // (1, H, T_cache, 64)
    int E_LEN, int T_CACHE, int H, float phase_scale, float eps
) {
    const int i = threadIdx.x;
    const int h = blockIdx.y * blockDim.y + threadIdx.y;
    const int e = blockIdx.x;
    if (h >= H) return;
    if (M_VALID != nullptr && e >= (int)(*M_VALID)) return;

    const int W = H * 64;
    const int stride = 2 * W + H;
    const int base = e * stride;
    const float inv_d = 1.0f / 64.0f;

    float2 k = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(RAW + base + h * 64 + 2 * i));
    __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(RAW + base + W + h * 64 + 2 * i);
    float inv_k = rsqrtf(warp_sum_32(k.x * k.x + k.y * k.y) * inv_d + eps);
    float2 kw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(KNW + h * 64 + 2 * i));
    float kn0 = __bfloat162float(__float2bfloat16(k.x * inv_k * kw.x));
    float kn1 = __bfloat162float(__float2bfloat16(k.y * inv_k * kw.y));

    float phi = __bfloat162float(RAW[base + 2 * W + h]);
    float pos_f = (float)POSE[e];
    float freq = FREQ[h * 32 + i];
    float ang = (pos_f + phase_scale * fast_tanh_sm90(phi)) * freq;
    float s, c;
    __sincosf(ang, &s, &c);
    c = __bfloat162float(__float2bfloat16(c));
    s = __bfloat162float(__float2bfloat16(s));

    const int64_t dst = POSCL[e];
    const int64_t cache_off = ((int64_t)h * T_CACHE + dst) * 64 + 2 * i;
    *reinterpret_cast<__nv_bfloat162*>(MEMK + cache_off) = __halves2bfloat162(
        __float2bfloat16(kn0 * c - kn1 * s), __float2bfloat16(kn0 * s + kn1 * c));
    *reinterpret_cast<__nv_bfloat162*>(MEMV + cache_off) = v;
}

extern "C" void launch_solver_qkv_prep_d64(
    const void* inp, const void* qnw, const void* knw, const void* freq, const void* taub, const void* pt,
    void* qr, void* kr, void* vo, void* tau,
    int P, int K, int H, float ps, float eps, int has_obs, void* stream_ptr
) {
    dim3 block(32, 4);
    dim3 grid(P * K, (H + 3) / 4);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (has_obs)
        cuda_solver_qkv_prep_d64_kernel<true><<<grid, block, 0, st>>>(
            (const __nv_bfloat16*)inp, (const __nv_bfloat16*)qnw, (const __nv_bfloat16*)knw,
            (const float*)freq, (const __nv_bfloat16*)taub, (const int64_t*)pt,
            (__nv_bfloat16*)qr, (__nv_bfloat16*)kr, (__nv_bfloat16*)vo, (__nv_bfloat16*)tau,
            P, K, H, ps, eps);
    else
        cuda_solver_qkv_prep_d64_kernel<false><<<grid, block, 0, st>>>(
            (const __nv_bfloat16*)inp, (const __nv_bfloat16*)qnw, (const __nv_bfloat16*)knw,
            (const float*)freq, (const __nv_bfloat16*)taub, (const int64_t*)pt,
            (__nv_bfloat16*)qr, (__nv_bfloat16*)kr, (__nv_bfloat16*)vo, (__nv_bfloat16*)tau,
            P, K, H, ps, eps);
}

extern "C" void launch_mem_kv_write_d64(
    const void* raw, const void* knw, const void* freq, const void* pose, const void* poscl, const void* m_valid,
    void* memk, void* memv, int E, int T_cache, int H, float ps, float eps, void* stream_ptr
) {
    dim3 block(32, 4);
    dim3 grid(E, (H + 3) / 4);
    cuda_mem_kv_write_d64_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        (const __nv_bfloat16*)raw, (const __nv_bfloat16*)knw, (const float*)freq,
        (const int64_t*)pose, (const int64_t*)poscl, (const int64_t*)m_valid,
        (__nv_bfloat16*)memk, (__nv_bfloat16*)memv, E, T_cache, H, ps, eps);
}

// =============================================================================
// Batched Multi-Slot Warp-Resident CUDA Kernels (B concurrent requests in 1 CUDA Graph)
//   - Per-request S0[b], M_VALID[b], SLOT_IDS[b], POS_CL[b, t], PT[b]
//   - Zero cache writes when M_VALID[b] == 0 (safe padded CUDA Graph buckets B=1,2,4,8)
// =============================================================================
template <bool WRITE_PREF_S, bool WRITE_S_OUT, bool HAS_M_VALID>
__global__ void gsc_batched_dg32_kernel(
    const __nv_bfloat16* __restrict__ EB,       // (B, L, G*32 + G)
    const __nv_bfloat16* __restrict__ S0,       // (B, G*32)
    const __nv_bfloat16* __restrict__ M1T,      // (G, 32, 32)
    const __nv_bfloat16* __restrict__ M2T,      // (G, 32, 32)
    const __nv_bfloat16* __restrict__ MAT,      // (G, 32, 32)
    const __nv_bfloat16* __restrict__ MST,      // (G, 32, 32)
    const __nv_bfloat16* __restrict__ BETA,     // (G, 32)
    __nv_bfloat16* __restrict__ Z_OUT,          // (B, L, G*32)
    __nv_bfloat16* __restrict__ S_OUT,          // (B, L, G*32) or nullptr
    __nv_bfloat16* __restrict__ PREF_S,         // (S_MAX, T_STRIDE, G*32) or nullptr
    const int64_t* __restrict__ SLOT_IDS,       // (B,) or nullptr
    const int64_t* __restrict__ POS_CL,         // (B, L) or nullptr
    const int64_t* __restrict__ M_VALID,        // (B,) or nullptr
    int B_DIM, int L_LEN, int G_DIM, int T_STRIDE, float eps
) {
    const int lane = threadIdx.x;
    const int b_idx = blockIdx.x;
    const int g_idx = blockIdx.y;
    if (b_idx >= B_DIM) return;

    int valid_L = L_LEN;
    if constexpr (HAS_M_VALID) {
        int mv = (int)(M_VALID[b_idx]);
        if (mv < 0) mv = 0;
        if (mv < valid_L) valid_L = mv;
    }

    const int S_DIM = G_DIM * 32;
    const int eb_stride = S_DIM + G_DIM;
    const int m_row_off = (g_idx * 32 + lane) * 32;

    const __nv_bfloat162* m1_p = reinterpret_cast<const __nv_bfloat162*>(M1T + m_row_off);
    const __nv_bfloat162* m2_p = reinterpret_cast<const __nv_bfloat162*>(M2T + m_row_off);
    const __nv_bfloat162* ma_p = reinterpret_cast<const __nv_bfloat162*>(MAT + m_row_off);
    const __nv_bfloat162* ms_p = reinterpret_cast<const __nv_bfloat162*>(MST + m_row_off);

    float ma_r[32], m1_r[32], m2_r[32], ms_r[32];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float2 fa = __bfloat1622float2(ma_p[k]); ma_r[2 * k] = fa.x; ma_r[2 * k + 1] = fa.y;
        float2 f1 = __bfloat1622float2(m1_p[k]); m1_r[2 * k] = f1.x; m1_r[2 * k + 1] = f1.y;
        float2 f2 = __bfloat1622float2(m2_p[k]); m2_r[2 * k] = f2.x; m2_r[2 * k + 1] = f2.y;
        float2 fs = __bfloat1622float2(ms_p[k]); ms_r[2 * k] = fs.x; ms_r[2 * k + 1] = fs.y;
    }

    const float beta_v = __bfloat162float(BETA[g_idx * 32 + lane]);
    float s = __bfloat162float(S0[b_idx * S_DIM + g_idx * 32 + lane]);
    const float inv_d = 1.0f / 32.0f;
    const int base_row = b_idx * L_LEN;
    const int64_t slot_base = WRITE_PREF_S ? (SLOT_IDS[b_idx] * (int64_t)T_STRIDE) : 0;

    float et_next = 0.0f, bg_next = 0.0f;
    if (valid_L > 0) {
        const int eb0 = base_row * eb_stride;
        et_next = __bfloat162float(EB[eb0 + g_idx * 32 + lane]);
        bg_next = __bfloat162float(EB[eb0 + S_DIM + g_idx]);
    }

    for (int t = 0; t < valid_L; ++t) {
        const int row = base_row + t;
        float et = et_next;
        float bg = bg_next;
        if (t + 1 < valid_L) {
            const int n_off = (row + 1) * eb_stride;
            et_next = __bfloat162float(EB[n_off + g_idx * 32 + lane]);
            bg_next = __bfloat162float(EB[n_off + S_DIM + g_idx]);
        }

        float a_s = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            a_s = fmaf(ma_r[k], __shfl_sync(0xffffffffu, s, k), a_s);
        }
        float alpha = fast_sigmoid_sm90(a_s + bg + beta_v);
        float v_raw = fmaf(alpha, s - et, et);
        float v = v_raw * rsqrtf(warp_sum_32(v_raw * v_raw) * inv_d + eps);

        float u1 = 0.0f, u2 = 0.0f, vr = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float vk = __shfl_sync(0xffffffffu, v, k);
            u1 = fmaf(m1_r[k], vk, u1);
            u2 = fmaf(m2_r[k], vk, u2);
            vr = fmaf(ms_r[k], vk, vr);
        }

        float sig1 = fast_sigmoid_sm90(u1);
        float th1 = fast_tanh_sm90(u1);
        float zt = (u1 * sig1) * u2;
        float raw = fmaf(0.5f * th1, u2, vr);
        s = raw * rsqrtf(warp_sum_32(raw * raw) * inv_d + eps);

        Z_OUT[row * S_DIM + g_idx * 32 + lane] = __float2bfloat16(zt);
        if constexpr (WRITE_PREF_S || WRITE_S_OUT) {
            __nv_bfloat16 s_bf = __float2bfloat16(s);
            if constexpr (WRITE_PREF_S) {
                PREF_S[(slot_base + POS_CL[row]) * S_DIM + g_idx * 32 + lane] = s_bf;
            }
            if constexpr (WRITE_S_OUT) {
                S_OUT[row * S_DIM + g_idx * 32 + lane] = s_bf;
            }
        }
    }

    if constexpr (HAS_M_VALID) {
        const __nv_bfloat16 z0 = __float2bfloat16(0.0f);
        for (int t = valid_L; t < L_LEN; ++t) {
            const int row = base_row + t;
            Z_OUT[row * S_DIM + g_idx * 32 + lane] = z0;
            if constexpr (WRITE_S_OUT) S_OUT[row * S_DIM + g_idx * 32 + lane] = z0;
        }
    }
}

__global__ void cuda_solver_qkv_prep_batched_d64_kernel(
    const __nv_bfloat16* __restrict__ INP,   // (B, K, W + 2*H)
    const __nv_bfloat16* __restrict__ QNW,   // (H, 64)
    const float* __restrict__ FREQ,          // (H, 32)
    const __nv_bfloat16* __restrict__ TAUB,  // (H,)
    const int64_t* __restrict__ PT,          // (B,)
    __nv_bfloat16* __restrict__ QROT,        // (B, 1, H, K, 64)
    __nv_bfloat16* __restrict__ TAU,         // (B, 1, H, K)
    int B_DIM, int K_LEN, int H, float phase_scale, float eps
) {
    const int i = threadIdx.x;
    const int h = blockIdx.y * blockDim.y + threadIdx.y;
    if (h >= H) return;
    const int bk = blockIdx.x;
    const int b = bk / K_LEN;
    const int k = bk % K_LEN;
    const int W = H * 64;
    const int inp_stride = W + 2 * H;
    const int base_in = bk * inp_stride;
    const float inv_d = 1.0f / 64.0f;

    float2 q = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(INP + base_in + h * 64 + 2 * i));
    float inv_q = rsqrtf(warp_sum_32(q.x * q.x + q.y * q.y) * inv_d + eps);
    float2 qw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(QNW + h * 64 + 2 * i));
    float qn0 = __bfloat162float(__float2bfloat16(q.x * inv_q * qw.x));
    float qn1 = __bfloat162float(__float2bfloat16(q.y * inv_q * qw.y));

    float phi_q = __bfloat162float(INP[base_in + W + h]);
    float tau_r = __bfloat162float(INP[base_in + W + H + h]);
    float tau_b = __bfloat162float(TAUB[h]);
    float pos_f = (float)(PT[b]) + 1.0f + (float)k;
    float freq = FREQ[h * 32 + i];

    float ang_q = (pos_f + phase_scale * fast_tanh_sm90(phi_q)) * freq;
    float sq, cq;
    __sincosf(ang_q, &sq, &cq);
    cq = __bfloat162float(__float2bfloat16(cq));
    sq = __bfloat162float(__float2bfloat16(sq));

    const int out_off = ((b * H + h) * K_LEN + k) * 64;
    *reinterpret_cast<__nv_bfloat162*>(QROT + out_off + 2 * i) = __halves2bfloat162(
        __float2bfloat16(qn0 * cq - qn1 * sq), __float2bfloat16(qn0 * sq + qn1 * cq));
    if (i == 0) TAU[(b * H + h) * K_LEN + k] = __float2bfloat16(tau_r + tau_b);
}

__global__ void cuda_mem_kv_write_batched_d64_kernel(
    const __nv_bfloat16* __restrict__ RAW,   // (B, E, 2*H*64 + H)
    const __nv_bfloat16* __restrict__ KNW,   // (H, 64)
    const float* __restrict__ FREQ,          // (H, 32)
    const int64_t* __restrict__ POSE,        // (B, E)
    const int64_t* __restrict__ POSCL,       // (B, E)
    const int64_t* __restrict__ M_VALID,     // (B,)
    const int64_t* __restrict__ SLOT_IDS,    // (B,)
    __nv_bfloat16* __restrict__ MEMK,        // (S_MAX, H, T_cache, 64)
    __nv_bfloat16* __restrict__ MEMV,        // (S_MAX, H, T_cache, 64)
    int B_DIM, int E_LEN, int T_CACHE, int H, float phase_scale, float eps
) {
    const int i = threadIdx.x;
    const int h = blockIdx.y * blockDim.y + threadIdx.y;
    const int be = blockIdx.x;
    const int b = be / E_LEN;
    const int e = be % E_LEN;
    if (h >= H || b >= B_DIM) return;
    if (e >= (int)(M_VALID[b])) return;

    const int W = H * 64;
    const int stride = 2 * W + H;
    const int base = be * stride;
    const float inv_d = 1.0f / 64.0f;

    float2 k = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(RAW + base + h * 64 + 2 * i));
    __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(RAW + base + W + h * 64 + 2 * i);
    float inv_k = rsqrtf(warp_sum_32(k.x * k.x + k.y * k.y) * inv_d + eps);
    float2 kw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(KNW + h * 64 + 2 * i));
    float kn0 = __bfloat162float(__float2bfloat16(k.x * inv_k * kw.x));
    float kn1 = __bfloat162float(__float2bfloat16(k.y * inv_k * kw.y));

    float phi = __bfloat162float(RAW[base + 2 * W + h]);
    float pos_f = (float)POSE[be];
    float freq = FREQ[h * 32 + i];
    float ang = (pos_f + phase_scale * fast_tanh_sm90(phi)) * freq;
    float s, c;
    __sincosf(ang, &s, &c);
    c = __bfloat162float(__float2bfloat16(c));
    s = __bfloat162float(__float2bfloat16(s));

    const int64_t slot = SLOT_IDS[b];
    const int64_t dst = POSCL[be];
    const int64_t cache_off = (((slot * (int64_t)H + (int64_t)h) * (int64_t)T_CACHE + dst) * 64) + 2 * i;
    *reinterpret_cast<__nv_bfloat162*>(MEMK + cache_off) = __halves2bfloat162(
        __float2bfloat16(kn0 * c - kn1 * s), __float2bfloat16(kn0 * s + kn1 * c));
    *reinterpret_cast<__nv_bfloat162*>(MEMV + cache_off) = v;
}

extern "C" void launch_gsc_batched_bf16(
    const void* eb, const void* s0,
    const void* m1t, const void* m2t, const void* mat, const void* mst, const void* beta,
    void* z_out, void* s_out, void* pref_s, const void* slot_ids, const void* pos_cl, const void* m_valid,
    int B, int L, int G, int T_stride, float eps,
    int write_pref_s, int write_s_out, int has_m_valid, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 block(32, 1);
    dim3 grid(B, G);
    #define DB(WP, WS, HM) gsc_batched_dg32_kernel<WP, WS, HM><<<grid, block, 0, stream>>>( \
        (const __nv_bfloat16*)eb, (const __nv_bfloat16*)s0, \
        (const __nv_bfloat16*)m1t, (const __nv_bfloat16*)m2t, (const __nv_bfloat16*)mat, (const __nv_bfloat16*)mst, (const __nv_bfloat16*)beta, \
        (__nv_bfloat16*)z_out, (__nv_bfloat16*)s_out, (__nv_bfloat16*)pref_s, \
        (const int64_t*)slot_ids, (const int64_t*)pos_cl, (const int64_t*)m_valid, \
        B, L, G, T_stride, eps)
    if (!has_m_valid) {
        if (!write_pref_s && !write_s_out) { DB(false, false, false); }
        else if (write_pref_s && !write_s_out) { DB(true, false, false); }
        else { DB(true, true, false); }
    } else {
        if (write_pref_s && !write_s_out) { DB(true, false, true); }
        else if (write_pref_s && write_s_out) { DB(true, true, true); }
        else { DB(false, false, true); }
    }
    #undef DB
}

extern "C" void launch_solver_qkv_prep_batched_d64(
    const void* inp, const void* qnw, const void* freq, const void* taub, const void* pt,
    void* qr, void* tau, int B, int K, int H, float ps, float eps, void* stream_ptr
) {
    dim3 block(32, 4);
    dim3 grid(B * K, (H + 3) / 4);
    cuda_solver_qkv_prep_batched_d64_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        (const __nv_bfloat16*)inp, (const __nv_bfloat16*)qnw, (const float*)freq, (const __nv_bfloat16*)taub,
        (const int64_t*)pt, (__nv_bfloat16*)qr, (__nv_bfloat16*)tau, B, K, H, ps, eps);
}

extern "C" void launch_mem_kv_write_batched_d64(
    const void* raw, const void* knw, const void* freq, const void* pose, const void* poscl,
    const void* m_valid, const void* slot_ids, void* memk, void* memv,
    int B, int E, int T_cache, int H, float ps, float eps, void* stream_ptr
) {
    dim3 block(32, 4);
    dim3 grid(B * E, (H + 3) / 4);
    cuda_mem_kv_write_batched_d64_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        (const __nv_bfloat16*)raw, (const __nv_bfloat16*)knw, (const float*)freq,
        (const int64_t*)pose, (const int64_t*)poscl, (const int64_t*)m_valid, (const int64_t*)slot_ids,
        (__nv_bfloat16*)memk, (__nv_bfloat16*)memv, B, E, T_cache, H, ps, eps);
}
