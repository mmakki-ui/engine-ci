// engine/src/inkling2/cuda/ink_df2tc.cuh - ink/df2tc (lever DF2TC, class B; DRAFTS5K.md rank 1). ASD-STE100.
// Tensor Core (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, sm_80+) GEMVs for DFlash2 SF4 (gate/up/down, 15 calls/step)
// and Q8_ROW (q/o, 10 calls/step) at M <= 8, K % 16 == 0. Switch INK_DF2TC=1 (requires INK_DF2=1).
//
// Design:
//   - A (16 x 16) = 16 output weight rows x 16 K elements (= 1 exact SF4 block!); B^T (8 x 16) = up to 8 token rows x 16 K.
//   - 8 warps (256 threads) per CTA stride across 16-element blocks (blk = warp, warp + 8, ...):
//       * 100% lane utilization on K = 2304 (144 = 18*8), 4096 (256 = 32*8), 6912 (432 = 54*8) -- eliminates the 43.75% tail waste of KT = 576;
//       * 64 B coalesced SF4 code loads (8 warps x 8 B/row) and 128 B coalesced Q8_ROW loads (8 warps x 16 B/row);
//       * 0 B SMEM X staging (reads F32 X via __ldg through L1; only 3,584 B SMEM for fixed-order 8-warp final reduction, 1 barrier total);
//       * All 16 E2M1 codes (+-0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6) and all 256 int8 codes (-128..+127) are 100% exact in BF16;
//       * F32 activations X are split x = x_hi + x_lo in BF16 (2 MMAs/block -> ~16-bit mantissa precision, full FP32 exponent range);
//       * SF4 block scale bs = w_outer * e4m3_bits(s[blk]) is applied ONCE per block via 4 fmaf (zero shuffles: lane (g, c) owns rows r0+g and r0+g+8).
//   - Physical K bijection within each 16-element block (scale-invariant within a block):
//       MMA k {2c, 2c+1, 2c+8, 2c+9} <-> physical block elements {4c, 4c+1, 4c+2, 4c+3} for c = lane & 3.
//   - Class B: MMA contraction order and BF16 hi+lo X split differ by < 5e-5 relative from scalar FP32 fmaf (drafts not bit-identical;
//     target greedy verification keeps final outputs 100% lossless). Fixed reduction order -> deterministic across runs.
//   - Zero __device__ globals (no SASS symbol shift).
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../ink_trace.h"
#include "ink_cuda.cuh"
#include "ink_df2_st.h"

namespace ink_df2tc {

constexpr int NW   = 8;     // warps per CTA (256 threads)
constexpr int RB   = 16;    // output rows per CTA (matches m16 of m16n8k16)
constexpr int MAXM = 8;     // max tokens (matches n8 of m16n8k16; DFlash2 draft M = kBlock = 8)

// Exact E4M3 scale byte decode (unsigned, bias 7, 3 mantissa bits, subnormals m * 2^-9; bit-identical to ink_df2::q_e4m3).
__device__ __forceinline__ float e4m3_bits(uint32_t c) {
    const uint32_t e = (c >> 3) & 15u, m = c & 7u;
    return (e == 0u) ? (float)m * (1.0f / 512.0f) : __uint_as_float(((e + 120u) << 23) | (m << 20));
}

// Exact E2M1 4-bit code -> BF16 uint16_t bits (all 16 codes exact: +-0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6).
__device__ __forceinline__ uint16_t e2m1_bf16(uint32_t c) {
    const uint32_t m = c & 7u;
    const uint32_t mag = (m >= 2u) ? ((m + 252u) << 6) : ((m == 1u) ? 0x3F00u : 0u);
    return (uint16_t)(mag | ((c & 8u) << 12));
}

// Pack one SF4 byte (low nibble = even element, high nibble = odd element) into one bf16x2 uint32_t.
__device__ __forceinline__ uint32_t pack_e2m1_byte(uint32_t cb) {
    return (uint32_t)e2m1_bf16(cb & 15u) | ((uint32_t)e2m1_bf16((cb >> 4) & 15u) << 16);
}

// Pack two F32 values into one bf16x2 uint32_t (lo16 = a, hi16 = b) and compute BF16 residual (same idiom as ink_dntc_pk/lo).
__device__ __forceinline__ uint32_t pk_bf16x2(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float bf16_lo(float a) {
    return a - __bfloat162float(__float2bfloat16_rn(a));
}

// Load 2 SF4 code bytes (elements 4c..4c+3 of block blk) into (a_lo, a_hi) = two bf16x2 words.
template <bool VEC>
__device__ __forceinline__ void load_sf4_4(const uint8_t* __restrict__ q, int blk, int c, uint32_t& out0, uint32_t& out2) {
    const uint8_t* p = q + (size_t)blk * 8 + (size_t)(2 * c);
    uint32_t b0, b1;
    if constexpr (VEC) {
        const uint32_t u = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p));
        b0 = u & 0xFFu;
        b1 = (u >> 8) & 0xFFu;
    } else {
        b0 = (uint32_t)__ldg(p);
        b1 = (uint32_t)__ldg(p + 1);
    }
    out0 = pack_e2m1_byte(b0);
    out2 = pack_e2m1_byte(b1);
}

// Load 4 int8 weights (elements 4c..4c+3 of chunk blk) into (a_lo, a_hi) = two exact bf16x2 words.
template <bool VEC>
__device__ __forceinline__ void load_q8_4(const int8_t* __restrict__ w, int blk, int c, uint32_t& out0, uint32_t& out2) {
    const int8_t* p = w + (size_t)blk * 16 + (size_t)(4 * c);
    int8_t v0, v1, v2, v3;
    if constexpr (VEC) {
        const uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(p));
        v0 = (int8_t)(u & 0xFFu);
        v1 = (int8_t)((u >> 8) & 0xFFu);
        v2 = (int8_t)((u >> 16) & 0xFFu);
        v3 = (int8_t)((u >> 24) & 0xFFu);
    } else {
        v0 = __ldg(p);
        v1 = __ldg(p + 1);
        v2 = __ldg(p + 2);
        v3 = __ldg(p + 3);
    }
    out0 = pk_bf16x2((float)v0, (float)v1);
    out2 = pk_bf16x2((float)v2, (float)v3);
}

// SF4 card form: [16 B: F32 w_outer][N * K / 16 E4M3 scale bytes][N * K / 2 E2M1 code bytes].
// Y [M][N] = X [M][K] x W^T, M <= 8, K % 16 == 0, X 16 B aligned. Grid: (N + 15) / 16, Block: 256 (8 warps).
template <bool VEC>
__global__ void __launch_bounds__(256) k_df2tc_sf4(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
    __shared__ float red[NW - 1][32][4];   // 3,584 B
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, c = lane & 3;
    const int r0 = blockIdx.x * RB;
    const int ra = r0 + g, rb = r0 + g + 8;
    const bool va = ra < N, vb = rb < N;
    const bool tm = g < M;
    const float wo = *reinterpret_cast<const float*>(W);
    const int nblk = K >> 4;
    const uint8_t* s_base = W + 16;
    const uint8_t* q_base = W + 16 + (size_t)N * (size_t)nblk;
    const uint8_t* s0 = va ? (s_base + (size_t)ra * (size_t)nblk) : nullptr;
    const uint8_t* s1 = vb ? (s_base + (size_t)rb * (size_t)nblk) : nullptr;
    const uint8_t* q0 = va ? (q_base + (size_t)ra * (size_t)(K >> 1)) : nullptr;
    const uint8_t* q1 = vb ? (q_base + (size_t)rb * (size_t)(K >> 1)) : nullptr;
    const float* xp = tm ? (X + (size_t)g * (size_t)K) : nullptr;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 2
    for (int blk = warp; blk < nblk; blk += NW) {
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if (va) load_sf4_4<VEC>(q0, blk, c, a0, a2);
        if (vb) load_sf4_4<VEC>(q1, blk, c, a1, a3);
        const float bs0 = va ? (wo * e4m3_bits((uint32_t)__ldg(s0 + blk))) : 0.0f;
        const float bs1 = vb ? (wo * e4m3_bits((uint32_t)__ldg(s1 + blk))) : 0.0f;
        const float4 xv = tm ? __ldg(reinterpret_cast<const float4*>(xp + (size_t)blk * 16 + 4 * c))
                             : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const uint32_t b0_hi = pk_bf16x2(xv.x, xv.y);
        const uint32_t b1_hi = pk_bf16x2(xv.z, xv.w);
        const uint32_t b0_lo = pk_bf16x2(bf16_lo(xv.x), bf16_lo(xv.y));
        const uint32_t b1_lo = pk_bf16x2(bf16_lo(xv.z), bf16_lo(xv.w));
        float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        strata::ink::mma_m16n8k16_bf16(tmp, a0, a1, a2, a3, b0_hi, b1_hi);
        strata::ink::mma_m16n8k16_bf16(tmp, a0, a1, a2, a3, b0_lo, b1_lo);
        acc[0] = fmaf(tmp[0], bs0, acc[0]);
        acc[1] = fmaf(tmp[1], bs0, acc[1]);
        acc[2] = fmaf(tmp[2], bs1, acc[2]);
        acc[3] = fmaf(tmp[3], bs1, acc[3]);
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
    const int m0 = 2 * c, m1 = 2 * c + 1;
    if (va) {
        if (m0 < M) Y[(size_t)m0 * N + ra] = acc[0];
        if (m1 < M) Y[(size_t)m1 * N + ra] = acc[1];
    }
    if (vb) {
        if (m0 < M) Y[(size_t)m0 * N + rb] = acc[2];
        if (m1 < M) Y[(size_t)m1 * N + rb] = acc[3];
    }
}

// Q8_ROW card form: [N] F32 row scales, then [N][K] int8 weights.
// Y [M][N] = X [M][K] x W^T, M <= 8, K % 16 == 0, X 16 B aligned. Grid: (N + 15) / 16, Block: 256 (8 warps).
template <bool VEC>
__global__ void __launch_bounds__(256) k_df2tc_q8row(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
    __shared__ float red[NW - 1][32][4];   // 3,584 B
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, c = lane & 3;
    const int r0 = blockIdx.x * RB;
    const int ra = r0 + g, rb = r0 + g + 8;
    const bool va = ra < N, vb = rb < N;
    const bool tm = g < M;
    const int nblk = K >> 4;
    const float sc0 = va ? __ldg(reinterpret_cast<const float*>(W) + ra) : 0.0f;
    const float sc1 = vb ? __ldg(reinterpret_cast<const float*>(W) + rb) : 0.0f;
    const int8_t* wq = reinterpret_cast<const int8_t*>(W + (size_t)N * 4);
    const int8_t* w0 = va ? (wq + (size_t)ra * (size_t)K) : nullptr;
    const int8_t* w1 = vb ? (wq + (size_t)rb * (size_t)K) : nullptr;
    const float* xp = tm ? (X + (size_t)g * (size_t)K) : nullptr;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 2
    for (int blk = warp; blk < nblk; blk += NW) {
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if (va) load_q8_4<VEC>(w0, blk, c, a0, a2);
        if (vb) load_q8_4<VEC>(w1, blk, c, a1, a3);
        const float4 xv = tm ? __ldg(reinterpret_cast<const float4*>(xp + (size_t)blk * 16 + 4 * c))
                             : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const uint32_t b0_hi = pk_bf16x2(xv.x, xv.y);
        const uint32_t b1_hi = pk_bf16x2(xv.z, xv.w);
        const uint32_t b0_lo = pk_bf16x2(bf16_lo(xv.x), bf16_lo(xv.y));
        const uint32_t b1_lo = pk_bf16x2(bf16_lo(xv.z), bf16_lo(xv.w));
        strata::ink::mma_m16n8k16_bf16(acc, a0, a1, a2, a3, b0_hi, b1_hi);
        strata::ink::mma_m16n8k16_bf16(acc, a0, a1, a2, a3, b0_lo, b1_lo);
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
    const int m0 = 2 * c, m1 = 2 * c + 1;
    if (va) {
        if (m0 < M) Y[(size_t)m0 * N + ra] = acc[0] * sc0;
        if (m1 < M) Y[(size_t)m1 * N + ra] = acc[1] * sc0;
    }
    if (vb) {
        if (m0 < M) Y[(size_t)m0 * N + rb] = acc[2] * sc1;
        if (m1 < M) Y[(size_t)m1 * N + rb] = acc[3] * sc1;
    }
}

// Host dispatcher. Returns false (caller runs v13 DF2GV -> parent) for sm_cc < 80, M > 8, K % 16 != 0, unaligned X, or other fmt.
inline bool lin(const uint8_t* W, int fmt, float* Y, int N, const float* X, int M, int K, int sm_cc, cudaStream_t st) {
    if (sm_cc < 80 || W == nullptr || X == nullptr || Y == nullptr || M < 1 || M > MAXM || N < 1 || K < 16 || (K % 16) != 0) return false;
    if ((reinterpret_cast<std::uintptr_t>(X) & 15u) != 0u) return false;
    const bool q8 = fmt == ink_df2::kFmtQ8Row, sf4 = fmt == ink_df2::kFmtSF4;
    if (!q8 && !sf4) return false;
    const unsigned grid = (unsigned)((N + RB - 1) / RB);
    bool vec = false;
    const void* fn = nullptr;
    if (q8) {
        vec = ((reinterpret_cast<std::uintptr_t>(W + (size_t)N * 4) & 3u) == 0u);
        if (vec) { k_df2tc_q8row<true><<<grid, 256, 0, st>>>(W, X, Y, M, N, K); fn = (const void*)k_df2tc_q8row<true>; }
        else     { k_df2tc_q8row<false><<<grid, 256, 0, st>>>(W, X, Y, M, N, K); fn = (const void*)k_df2tc_q8row<false>; }
    } else {
        vec = ((reinterpret_cast<std::uintptr_t>(W + 16 + (size_t)N * (size_t)(K / 16)) & 1u) == 0u);
        if (vec) { k_df2tc_sf4<true><<<grid, 256, 0, st>>>(W, X, Y, M, N, K); fn = (const void*)k_df2tc_sf4<true>; }
        else     { k_df2tc_sf4<false><<<grid, 256, 0, st>>>(W, X, Y, M, N, K); fn = (const void*)k_df2tc_sf4<false>; }
    }
    static std::atomic<int> seen{0};
    const int bit = q8 ? 1 : 2;
    if ((seen.fetch_or(bit) & bit) == 0) {
        cudaFuncAttributes a{};
        const bool ok = cudaFuncGetAttributes(&a, fn) == cudaSuccess;
        if (!ok) (void)cudaGetLastError();
        ink_trace::df2tc_ran(q8 ? "q8row" : "sf4", vec ? 1 : 0, M, N, K, ok ? a.numRegs : -1, ok ? (int)a.localSizeBytes : -1);
    }
    return true;
}

}  // namespace ink_df2tc
