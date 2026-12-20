// engine/src/inkling2/cuda/ink_normq8.cuh - ink/normq8 (lever NORMQ8, class A; unit gaps, GAPS.md rank 1). ASD-STE100.
// Fuses InkQ8_1_G64 quantization (cuda/ink_moe_cuda.cuh:1167 k_ink_quant_q8_1) into the three decode/verify RMSNorm kernels:
//   - k_ink_normq8_attn_res_mix (parent: cuda/ink_kernels.cuh:113 k_ink_attn_res_mix)
//   - k_ink_normq8_rms_norm     (parent: cuda/ink_kernels.cuh:966 k_ink_rms_norm)
//   - k_ink_normq8_rms_norm_3x  (parent: cuda/ink_kernels.cuh:505 k_ink_rms_norm_3x)
// Bit-exact (class A): Pass 1 uses the exact float4 stride-256 sum-of-squares, block_sum, and rsqrtf(ss / D + kInkRmsEps).
// Pass 2 assigns 1 warp per 64-element group (g = warp; g < D / 64; g += 8, lane 0..31 handles 2*lane and 2*lane+1), writes the
// exact F32 values (v * inv * w), and executes the exact k_ink_quant_q8_1 warp reduction and InkQ8_1_G64 stores.
// Zero __device__ globals (no SASS symbol address shift). Switch INK_NORMQ8=1.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

#include "../ink_trace.h"
#include "ink_kernels.cuh"
#include "ink_moe_cuda.cuh"

namespace strata::ink {
namespace ink_normq8 {

// Exact k_ink_quant_q8_1 warp body (cuda/ink_moe_cuda.cuh:1180-1194) for 64 values (v0, v1 per lane) -> out_q8[group_idx].
__device__ __forceinline__ void emit_q8_group(float v0, float v1, int lane, InkQ8_1_G64& dst) {
    float am = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
    const float d = am * (1.0f / 127.0f);
    const float qinv = d > 0.0f ? (127.0f / am) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v0 * qinv)));
    const int q1 = max(-127, min(127, __float2int_rn(v1 * qinv)));
    int s = q0 + q1;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    dst.qs[2 * lane]     = (int8_t)q0;
    dst.qs[2 * lane + 1] = (int8_t)q1;
    if (lane == 0) {
        dst.d = d;
        dst.s = d * (float)s;
    }
}

// Fused k_ink_attn_res_mix + InkQ8_1_G64 emission. Grid: M, Block: 256. Requires (D % 64) == 0.
__global__ void __launch_bounds__(256) k_ink_normq8_attn_res_mix(
    DepthStatePtrs states,
    const float* __restrict__ queries,
    float* __restrict__ out,
    int n_q,
    int M,
    int D,
    const float* __restrict__ nw0,
    const float* __restrict__ nw1,
    const float* __restrict__ nw2,
    InkQ8_1_G64* __restrict__ q8_0,
    InkQ8_1_G64* __restrict__ q8_1,
    InkQ8_1_G64* __restrict__ q8_2) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int S = states.count;
    const int D4 = D >> 2;
    const int ng = D >> 6;
    __shared__ float sh[32];
    __shared__ float s_wred[8][5][8];
    __shared__ float s_prob[4][8];
    __shared__ float s_sc_local[4][8];
    __shared__ float s_inv_buf[8];

    // Exact parent Pass 1+2 (cuda/ink_kernels.cuh:137-193)
    const float inv_sqrt_d = rsqrtf((float)D);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s >= S) break;
        const float4* sp4 = reinterpret_cast<const float4*>(states.p[s] + (size_t)m * D);
        float ss = 0.0f;
        float dots[4] = {};
        for (int i = tid; i < D4; i += 256) {
            const float4 sv = sp4[i];
            ss += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (q < n_q) {
                    const float4 qv = reinterpret_cast<const float4*>(queries + (size_t)q * D)[i];
                    dots[q] = fmaf(sv.x, qv.x, dots[q]); dots[q] = fmaf(sv.y, qv.y, dots[q]);
                    dots[q] = fmaf(sv.z, qv.z, dots[q]); dots[q] = fmaf(sv.w, qv.w, dots[q]);
                }
            }
        }
        ss = warp_sum(ss);
        if (lane == 0) s_wred[s][0][warp] = ss;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (q < n_q) {
                float dq = warp_sum(dots[q]);
                if (lane == 0) s_wred[s][1 + q][warp] = dq;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        for (int s = 0; s < S; ++s) {
            float ss = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) ss += s_wred[s][0][w];
            const float inv = rsqrtf(ss / (float)D + kInkRmsEps);
            s_inv_buf[s] = inv;
            for (int q = 0; q < n_q; ++q) {
                float dsum = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) dsum += s_wred[s][1 + q][w];
                s_sc_local[q][s] = dsum * inv * inv_sqrt_d;
            }
        }
        for (int q = 0; q < n_q; ++q) {
            float mx = -1e30f;
            for (int s = 0; s < S; ++s) mx = fmaxf(mx, s_sc_local[q][s]);
            float sum = 0.0f;
            for (int s = 0; s < S; ++s) {
                s_sc_local[q][s] = expf(s_sc_local[q][s] - mx);
                sum += s_sc_local[q][s];
            }
            const float inv_s = 1.0f / sum;
            for (int s = 0; s < S; ++s) s_prob[q][s] = s_sc_local[q][s] * inv_s * s_inv_buf[s];
        }
    }
    __syncthreads();

    // Pass 3: exact parent weighted sum + ss, then fused RMSNorm F32 store + InkQ8_1_G64 warp emission
    for (int q = 0; q < n_q; ++q) {
        const float* nw = (q == 0) ? nw0 : (q == 1 ? nw1 : nw2);
        InkQ8_1_G64* oq = (q == 0) ? q8_0 : (q == 1 ? q8_1 : q8_2);
        float* dst_f = out + ((size_t)q * M + m) * D;
        float4* dst4 = reinterpret_cast<float4*>(dst_f);
        float ss = 0.0f;
        for (int i = tid; i < D4; i += 256) {
            float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                if (s < S) {
                    const float w = s_prob[q][s];
                    const float4 sv = reinterpret_cast<const float4*>(states.p[s] + (size_t)m * D)[i];
                    ax = fmaf(w, sv.x, ax); ay = fmaf(w, sv.y, ay);
                    az = fmaf(w, sv.z, az); aw = fmaf(w, sv.w, aw);
                }
            }
            dst4[i] = make_float4(ax, ay, az, aw);
            if (nw) ss += ax * ax + ay * ay + az * az + aw * aw;
        }
        if (nw) {
            ss = block_sum(ss, sh);
            __syncthreads();   // ensure all dst4 writes from tid layout are visible to warp-per-group layout
            const float inv = rsqrtf(ss / (float)D + kInkRmsEps);
            if (oq != nullptr) {
                for (int g = warp; g < ng; g += 8) {
                    const int idx0 = g * 64 + 2 * lane;
                    const int idx1 = idx0 + 1;
                    const float r0 = dst_f[idx0] * inv * nw[idx0];
                    const float r1 = dst_f[idx1] * inv * nw[idx1];
                    dst_f[idx0] = r0;
                    dst_f[idx1] = r1;
                    emit_q8_group(r0, r1, lane, oq[(size_t)m * ng + g]);
                }
            } else {
                const float4* nw4 = reinterpret_cast<const float4*>(nw);
                for (int i = tid; i < D4; i += 256) {
                    const float4 v = dst4[i], wv = nw4[i];
                    dst4[i] = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
                }
            }
            __syncthreads();   // sh reused on next q
        }
    }
}

// Fused k_ink_rms_norm + InkQ8_1_G64 emission (x may alias out_f32). Grid: M, Block: 256. Requires (D % 64) == 0.
__global__ void __launch_bounds__(256) k_ink_normq8_rms_norm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    InkQ8_1_G64* __restrict__ out_q8,
    int M,
    int D) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D4 = D >> 2;
    const int ng = D >> 6;
    __shared__ float sh[32];
    const float* xp = x + (size_t)m * D;
    const float4* xp4 = reinterpret_cast<const float4*>(xp);
    float ss = 0.0f;
    for (int i = tid; i < D4; i += 256) {
        const float4 v = xp4[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = block_sum(ss, sh);
    __syncthreads();   // safe when x aliases out_f32
    const float inv = rsqrtf(ss / (float)D + kInkRmsEps);
    float* df = out_f32 ? (out_f32 + (size_t)m * D) : nullptr;
    for (int g = warp; g < ng; g += 8) {
        const int idx0 = g * 64 + 2 * lane;
        const int idx1 = idx0 + 1;
        const float w0 = w ? w[idx0] : 1.0f;
        const float w1 = w ? w[idx1] : 1.0f;
        const float r0 = xp[idx0] * inv * w0;
        const float r1 = xp[idx1] * inv * w1;
        if (df) { df[idx0] = r0; df[idx1] = r1; }
        emit_q8_group(r0, r1, lane, out_q8[(size_t)m * ng + g]);
    }
}

// Fused k_ink_rms_norm_3x + InkQ8_1_G64 emission. Grid: dim3(M, 3), Block: 256. Requires (D % 64) == 0.
__global__ void __launch_bounds__(256) k_ink_normq8_rms_norm_3x(
    float* __restrict__ x0, float* __restrict__ x1, float* __restrict__ x2,
    const float* __restrict__ w0, const float* __restrict__ w1, const float* __restrict__ w2,
    InkQ8_1_G64* __restrict__ q8_0, InkQ8_1_G64* __restrict__ q8_1, InkQ8_1_G64* __restrict__ q8_2,
    int M, int D) {
    const int m = blockIdx.x;
    const int c = blockIdx.y;
    if (m >= M || c >= 3) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D4 = D >> 2;
    const int ng = D >> 6;
    __shared__ float sh[32];
    float* xp = ((c == 0) ? x0 : (c == 1 ? x1 : x2)) + (size_t)m * D;
    const float* wp = (c == 0) ? w0 : (c == 1 ? w1 : w2);
    InkQ8_1_G64* oq = (c == 0) ? q8_0 : (c == 1 ? q8_1 : q8_2);
    const float4* x4 = reinterpret_cast<const float4*>(xp);
    float ss = 0.0f;
    for (int i = tid; i < D4; i += 256) {
        const float4 v = x4[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = block_sum(ss, sh);
    __syncthreads();
    const float inv = rsqrtf(ss / (float)D + kInkRmsEps);
    for (int g = warp; g < ng; g += 8) {
        const int idx0 = g * 64 + 2 * lane;
        const int idx1 = idx0 + 1;
        const float r0 = xp[idx0] * inv * wp[idx0];
        const float r1 = xp[idx1] * inv * wp[idx1];
        xp[idx0] = r0;
        xp[idx1] = r1;
        emit_q8_group(r0, r1, lane, oq[(size_t)m * ng + g]);
    }
}

inline void log_once(int M) {
    static std::atomic<bool> logged{false};
    if (logged.exchange(true)) return;
    cudaFuncAttributes a{};
    const bool ok = cudaFuncGetAttributes(&a, (const void*)k_ink_normq8_attn_res_mix) == cudaSuccess;
    if (!ok) (void)cudaGetLastError();
    ink_trace::normq8_ran(M, ok ? a.numRegs : -1, ok ? (int)a.localSizeBytes : -1);
}

inline void attn_res_mix(
    DepthStatePtrs stp, const float* queries, float* out, int n_q, int M, int D,
    const float* nw0, const float* nw1, const float* nw2,
    InkQ8_1_G64* q8_0, InkQ8_1_G64* q8_1, InkQ8_1_G64* q8_2, cudaStream_t st) {
    log_once(M);
    k_ink_normq8_attn_res_mix<<<M, 256, 0, st>>>(stp, queries, out, n_q, M, D, nw0, nw1, nw2, q8_0, q8_1, q8_2);
}

inline void rms_norm(
    const float* x, const float* w, float* out_f32, InkQ8_1_G64* out_q8, int M, int D, cudaStream_t st) {
    log_once(M);
    k_ink_normq8_rms_norm<<<M, 256, 0, st>>>(x, w, out_f32, out_q8, M, D);
}

inline void rms_norm_3x(
    float* x0, float* x1, float* x2,
    const float* w0, const float* w1, const float* w2,
    InkQ8_1_G64* q8_0, InkQ8_1_G64* q8_1, InkQ8_1_G64* q8_2, int M, int D, cudaStream_t st) {
    log_once(M);
    k_ink_normq8_rms_norm_3x<<<dim3(M, 3), 256, 0, st>>>(x0, x1, x2, w0, w1, w2, q8_0, q8_1, q8_2, M, D);
}

}  // namespace ink_normq8
}  // namespace strata::ink
