// engine/src/inkling2/cuda/ink_df2bftc.cuh - ink/df2bftc (lever DF2BFTC, class B; DRAFTS5K.md rank 2). ASD-STE100.
// Tensor Core (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, sm_80+) multi-projection BF16 GEMV for all 22 DFlash2
// BF16 calls/step (w_fc, k+v draft/ingest, akp, mkp, w_hsel; M = 1..16, K % 32 == 0). Switch INK_DF2BFTC=1 (needs INK_DF2=1).
//
// Design:
//   - 8 warps (256 threads) per CTA, 8 output rows per CTA (grid = (cumN + 7) / 8):
//       * 2x higher warp occupancy than 4-warp k_ink_dntc_bf16 on the 11 small-N calls (10x akp/mkp at N=576 -> 72 CTAs = 576 warps;
//         1x w_hsel at N=256 -> 32 CTAs = 256 warps);
//       * 8 warps stride across 32-element K blocks (kb = warp, warp + 8, ...): 512 B (4 exact cache lines) coalesced per row;
//         K = 2304 (nkb = 72 = 9*8) and K = 9216 (nkb = 288 = 36*8) divide evenly by 8 -> 100% lane/warp utilization;
//       * 2-stage weight prefetch (wv_next) hides DRAM latency on small-N grids;
//       * 0 B SMEM X staging (reads F32 X via __ldg through L1; only 3,584 B SMEM for fixed-order 8-warp reduction, 1 barrier total);
//       * F32 activations X split x = x_hi + x_lo in BF16 (~16-bit mantissa precision, full FP32 exponent range); compile-time 0u
//         for rows g+8 when NT == 1 (M <= 8) avoids dead conversions; handles M = 1..16 (including M = 1 commit ingest).
//   - Physical K bijection within each 32-element block (same as k_ink_dntc_bf16, ink_kernels.cuh:2390):
//       s = 0: MMA k {2c, 2c+1, 2c+8, 2c+9} <-> phys k kb*32 + 8c + {0, 1, 2, 3} (B regs wv.x, wv.y);
//       s = 1: MMA k {2c, 2c+1, 2c+8, 2c+9} <-> phys k kb*32 + 8c + {4, 5, 6, 7} (B regs wv.z, wv.w).
//   - Class B: MMA contraction order and BF16 hi+lo X split differ by < 5e-5 relative from scalar FP32 fmaf (drafts not bit-identical;
//     target greedy verification keeps final outputs 100% lossless). Fixed reduction order -> deterministic across runs.
//   - Distinct k_df2* kernel name for clean CUPTI drafter attribution. Zero __device__ globals (no SASS symbol shift).
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../ink_trace.h"
#include "ink_cuda.cuh"
#include "ink_kernels.cuh"

namespace ink_df2bftc {

constexpr int NW   = 8;    // warps per CTA (256 threads)
constexpr int RB   = 8;    // output rows per CTA (matches n8 of m16n8k16)
constexpr int MAXM = 16;   // max tokens (kDf2CtxRows = 16; draft M = 8/7; commit M = 1..8)

__device__ __forceinline__ uint32_t pk_bf16x2(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float bf16_lo(float a) {
    return a - __bfloat162float(__float2bfloat16_rn(a));
}

// NT = 1: 1 <= M <= 8 (token rows g); NT = 2: 9 <= M <= 16 (token rows g and g + 8).
// Multi-projection Y_i [M][N_i] = X [M][K] x W_i^T (BF16 W_i, F32 X, F32 Y_i). Grid: (cumN + 7) / 8, Block: 256 (8 warps).
template <int NT>
__global__ void __launch_bounds__(256) k_df2bftc_bf16(
    strata::ink::InkMultiProj mp,
    const float* __restrict__ X,
    int M, int K) {
    __shared__ float red[NW - 1][32][4];   // 3,584 B
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, c = lane & 3;
    const uint8_t* Wp = nullptr;
    float* Yp = nullptr;
    int Np = 0, lrow = 0;
    const bool valid = strata::ink::ink_resolve_multi_proj(mp, blockIdx.x * RB + g, Wp, Yp, Np, lrow);
    const uint4* wr = valid ? reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(Wp) + (size_t)lrow * (size_t)K) : nullptr;
    const bool t0 = g < M;
    const bool t1 = (NT == 2) && (g + 8 < M);
    const float* x0p = t0 ? (X + (size_t)g * (size_t)K) : nullptr;
    const float* x1p = t1 ? (X + (size_t)(g + 8) * (size_t)K) : nullptr;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int nkb = K >> 5;   // K / 32
    uint4 wv = (valid && warp < nkb) ? __ldg(wr + (((size_t)warp * 32 + (size_t)c * 8) >> 3)) : make_uint4(0u, 0u, 0u, 0u);
    for (int kb = warp; kb < nkb; kb += NW) {
        const int kb_next = kb + NW;
        const uint4 wv_next = (valid && kb_next < nkb) ? __ldg(wr + (((size_t)kb_next * 32 + (size_t)c * 8) >> 3))
                                                       : make_uint4(0u, 0u, 0u, 0u);
        const size_t kk = (size_t)kb * 32 + (size_t)c * 8;
        float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), a1 = a0;
        if (t0) {
            a0 = __ldg(reinterpret_cast<const float4*>(x0p + kk));
            a1 = __ldg(reinterpret_cast<const float4*>(x0p + kk + 4));
        }
        if constexpr (NT == 1) {
            strata::ink::mma_m16n8k16_bf16(acc, pk_bf16x2(a0.x, a0.y), 0u, pk_bf16x2(a0.z, a0.w), 0u, wv.x, wv.y);
            strata::ink::mma_m16n8k16_bf16(acc, pk_bf16x2(bf16_lo(a0.x), bf16_lo(a0.y)), 0u,
                                           pk_bf16x2(bf16_lo(a0.z), bf16_lo(a0.w)), 0u, wv.x, wv.y);
            strata::ink::mma_m16n8k16_bf16(acc, pk_bf16x2(a1.x, a1.y), 0u, pk_bf16x2(a1.z, a1.w), 0u, wv.z, wv.w);
            strata::ink::mma_m16n8k16_bf16(acc, pk_bf16x2(bf16_lo(a1.x), bf16_lo(a1.y)), 0u,
                                           pk_bf16x2(bf16_lo(a1.z), bf16_lo(a1.w)), 0u, wv.z, wv.w);
        } else {
            float4 b0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), b1 = b0;
            if (t1) {
                b0 = __ldg(reinterpret_cast<const float4*>(x1p + kk));
                b1 = __ldg(reinterpret_cast<const float4*>(x1p + kk + 4));
            }
            strata::ink::mma_m16n8k16_bf16(acc, pk_bf16x2(a0.x, a0.y), pk_bf16x2(b0.x, b0.y),
                                           pk_bf16x2(a0.z, a0.w), pk_bf16x2(b0.z, b0.w), wv.x, wv.y);
            strata::ink::mma_m16n8k16_bf16(acc, pk_bf16x2(bf16_lo(a0.x), bf16_lo(a0.y)),
                                           pk_bf16x2(bf16_lo(b0.x), bf16_lo(b0.y)),
                                           pk_bf16x2(bf16_lo(a0.z), bf16_lo(a0.w)),
                                           pk_bf16x2(bf16_lo(b0.z), bf16_lo(b0.w)), wv.x, wv.y);
            strata::ink::mma_m16n8k16_bf16(acc, pk_bf16x2(a1.x, a1.y), pk_bf16x2(b1.x, b1.y),
                                           pk_bf16x2(a1.z, a1.w), pk_bf16x2(b1.z, b1.w), wv.z, wv.w);
            strata::ink::mma_m16n8k16_bf16(acc, pk_bf16x2(bf16_lo(a1.x), bf16_lo(a1.y)),
                                           pk_bf16x2(bf16_lo(b1.x), bf16_lo(b1.y)),
                                           pk_bf16x2(bf16_lo(a1.z), bf16_lo(a1.w)),
                                           pk_bf16x2(bf16_lo(b1.z), bf16_lo(b1.w)), wv.z, wv.w);
        }
        wv = wv_next;
    }
    if (warp > 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) red[warp - 1][lane][i] = acc[i];
    }
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int w = 0; w < NW - 1; ++w) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] += red[w][lane][i];
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint8_t* Wo = nullptr;
        float* Yo = nullptr;
        int No = 0, lo = 0;
        if (!strata::ink::ink_resolve_multi_proj(mp, blockIdx.x * RB + 2 * c + j, Wo, Yo, No, lo)) continue;
        if (t0) Yo[(size_t)g * No + lo] = acc[j];
        if (NT == 2 && t1) Yo[(size_t)(g + 8) * No + lo] = acc[2 + j];
    }
}

// Host dispatcher. Returns false (caller runs v13 k_ink_gemv_multi_bf16) for sm_cc < 80, M outside 1..16, K % 32 != 0, or unaligned ptrs.
inline bool gemv(const strata::ink::InkMultiProj& mp, const float* X, int M, int K, int sm_cc, cudaStream_t st) {
    if (sm_cc < 80 || X == nullptr || M < 1 || M > MAXM || K < 32 || (K & 31) != 0 || mp.count < 1 || mp.count > 5) return false;
    const int cum = mp.cumN[mp.count];
    if (cum < 1 || (reinterpret_cast<std::uintptr_t>(X) & 15u) != 0u) return false;
    for (int i = 0; i < mp.count; ++i) {
        if (mp.W[i] == nullptr || mp.Y[i] == nullptr || mp.N[i] < 1) return false;
        if ((reinterpret_cast<std::uintptr_t>(mp.W[i]) & 15u) != 0u) return false;
    }
    const unsigned grid = (unsigned)((cum + RB - 1) / RB);
    const int nt = (M <= 8) ? 1 : 2;
    const void* fn = nullptr;
    if (nt == 1) {
        k_df2bftc_bf16<1><<<grid, 256, 0, st>>>(mp, X, M, K);
        fn = (const void*)k_df2bftc_bf16<1>;
    } else {
        k_df2bftc_bf16<2><<<grid, 256, 0, st>>>(mp, X, M, K);
        fn = (const void*)k_df2bftc_bf16<2>;
    }
    static std::atomic<int> seen{0};
    const int bit = (nt == 1) ? 1 : 2;
    if ((seen.fetch_or(bit) & bit) == 0) {
        cudaFuncAttributes a{};
        const bool ok = cudaFuncGetAttributes(&a, fn) == cudaSuccess;
        if (!ok) (void)cudaGetLastError();
        ink_trace::df2bftc_ran(nt, M, cum, K, ok ? a.numRegs : -1, ok ? (int)a.localSizeBytes : -1);
    }
    return true;
}

}  // namespace ink_df2bftc
