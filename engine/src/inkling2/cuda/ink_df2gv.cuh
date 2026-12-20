// engine/src/inkling2/cuda/ink_df2gv.cuh - ink/df2gv (lever DF2GV, class A; unit dense, desk/inkling2/wf28b/dense/DESIGN.md). ASD-STE100.
// The Q8_ROW and SF4 GEMVs of the DFlash2 drafter (q / o and gate / up / down of the 5 layers, M = 8 rows a draft) without the
// shared-memory bank conflicts of the parent kernels k_df2_gemv_q8row / k_df2_gemv_sf4 (cuda/ink_df2.cuh). Switch INK_DF2GV=1.
// THE SAME FLOAT32 OPERATIONS IN THE SAME ORDER for each output value as the parent:
//   the 576-column tiles in order; in a tile, lane `lane` of the warp of a row takes the 16-value chunks c = lane, lane + 32
//   (c * 16 < kl); a = fmaf(w[j], x[j], a) for j = 0..15 from a = 0; acc[m] += a; then v += shfl_xor(v, o) for o = 16, 8, 4, 2, 1;
//   Q8_ROW: w = (float)int8 and Y = v * row scale; SF4: bs = w_outer * e4m3(scale byte), w = e2m1(code) * bs, Y = v.
// The changes are not arithmetic:
//   (1) the x tile in shared memory has 20 floats a 16-value chunk (4 pad floats): the float4 reads of the 8 lanes of a quarter
//       warp go to 8 different 4-bank groups (the parent stride of 16 floats puts 4 lanes on one group: a 4-way conflict);
//   (2) one warp does 2 rows: one x read from shared memory serves both rows;
//   (3) the accumulators and the weights have compile-time indices (MAXM 8): registers, no local memory;
//   (4) VEC: the codes of a chunk come in one 16-byte (Q8_ROW) or 8-byte (SF4) load when the host check finds the alignment;
//   (5) the E4M3 scale and the E2M1 value are made from their bits: the same float32 value as ink_df2::q_e4m3 / q_e2m1
//       (selftest_df2gv.py checks all 256 and all 16 codes, -0.0 included).
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

#include "../ink_trace.h"   // ink/df2gv: the INK_DF2GV switch and its RUN record (header only, pragma once)
#include "ink_df2_st.h"     // ink_df2::kFmtQ8Row, ink_df2::kFmtSF4 (the same include text as cuda/ink_df2.cuh:23)

namespace ink_df2gv {

constexpr int KT   = 576;        // the parent tile (k_df2_gemv_q8row / k_df2_gemv_sf4: constexpr int KT = 576)
constexpr int NC   = KT / 16;    // 16-value chunks a tile (36)
constexpr int CS   = 20;         // floats a chunk in the shared x tile (16 values + 4 pad)
constexpr int MAXM = 8;          // the parent s_x[8][KT]: M <= 8
constexpr int RWW  = 2;          // rows a warp
constexpr int RB   = 8 * RWW;    // rows a block (8 warps)

// E4M3 without the sign bit (the parent ignores bit 7): e = 0: m x 2^-9; else (8 + m) x 2^(e - 10) = (1 + m / 8) x 2^(e - 7).
__device__ __forceinline__ float e4m3_bits(uint32_t c) {
    const uint32_t e = (c >> 3) & 15u, m = c & 7u;
    return (e == 0u) ? (float)m * (1.0f / 512.0f) : __uint_as_float(((e + 120u) << 23) | (m << 20));
}
// E2M1: bit 3 = the sign; magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 (code 8 = -0.0, as the parent "(c & 8u) ? -v : v").
__device__ __forceinline__ float e2m1_bits(uint32_t c) {
    const uint32_t m = c & 7u;
    const uint32_t mag = (m >= 2u) ? ((((m >> 1) + 126u) << 23) | ((m & 1u) << 22)) : ((m == 1u) ? 0x3F000000u : 0u);
    return __uint_as_float(mag | ((c & 8u) << 28));
}

// The x tile: s_x[m][(i >> 4) * CS + (i & 15)] = X[m][k0 + i] for i < kl (the values of the parent s_x[m][i]).
__device__ __forceinline__ void stage_x(float (*s_x)[NC * CS], const float* __restrict__ X, int M, int K, int k0, int kl, int tid) {
    for (int m = 0; m < M; ++m)
        for (int i = tid; i < kl; i += 256) s_x[m][(i >> 4) * CS + (i & 15)] = X[(size_t)m * K + k0 + i];
}

// 16 int8 weights of a chunk as floats ((float)w[j], the parent text "w16[j] = (float)w[k0 + c * 16 + j]").
template <bool VEC>
__device__ __forceinline__ void q8_chunk(const int8_t* __restrict__ p, float (&w)[16]) {
    if constexpr (VEC) {
        const int4 v = *reinterpret_cast<const int4*>(p);
        const int32_t q[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int b = 0; b < 4; ++b) w[4 * i + b] = (float)(int8_t)((uint32_t)q[i] >> (8 * b));
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) w[j] = (float)p[j];
    }
}

// 16 SF4 weights of a chunk (the parent text: w16[2j] = q_e2m1(cb & 15) * bs, w16[2j + 1] = q_e2m1(cb >> 4) * bs, cb = q[blk * 8 + j]).
template <bool VEC>
__device__ __forceinline__ void sf4_chunk(const uint8_t* __restrict__ p, float bs, float (&w)[16]) {
    uint32_t lo = 0u, hi = 0u;
    if constexpr (VEC) {
        const uint2 v = *reinterpret_cast<const uint2*>(p);
        lo = v.x; hi = v.y;
    } else {
        lo = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
        hi = (uint32_t)p[4] | ((uint32_t)p[5] << 8) | ((uint32_t)p[6] << 16) | ((uint32_t)p[7] << 24);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t cb = ((j < 4 ? lo : hi) >> (8 * (j & 3))) & 0xFFu;
        w[2 * j]     = e2m1_bits(cb & 15u) * bs;
        w[2 * j + 1] = e2m1_bits(cb >> 4) * bs;
    }
}

// a = fmaf chain j = 0..15 from 0 for both rows against one x chunk (4 float4 reads, one at a time); acc[m] += a (the parent order).
__device__ __forceinline__ void chunk_dot(const float* __restrict__ xc, const float (&wa)[16], const float (&wb)[16], float& acca, float& accb) {
    const float4* xp = reinterpret_cast<const float4*>(xc);
    float a = 0.0f, b = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float4 xv = xp[g];
        a = fmaf(wa[4 * g + 0], xv.x, a); b = fmaf(wb[4 * g + 0], xv.x, b);
        a = fmaf(wa[4 * g + 1], xv.y, a); b = fmaf(wb[4 * g + 1], xv.y, b);
        a = fmaf(wa[4 * g + 2], xv.z, a); b = fmaf(wb[4 * g + 2], xv.z, b);
        a = fmaf(wa[4 * g + 3], xv.w, a); b = fmaf(wb[4 * g + 3], xv.w, b);
    }
    acca += a;
    accb += b;
}

// The warp sum of the parent (o = 16 .. 1) and the store of row `row` (scale: Q8_ROW row scale; SF4: no scale).
template <bool SCALE>
__device__ __forceinline__ void row_out(const float (&acc)[MAXM], int M, int lane, float sc, float* __restrict__ Y, int N, int row) {
#pragma unroll
    for (int m = 0; m < MAXM; ++m) {
        if (m < M) {
            float v = acc[m];
            for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
            if (lane == 0) Y[(size_t)m * N + row] = SCALE ? v * sc : v;
        }
    }
}

// Y [M][N] = X [M][K] x W^T, W = [N] F32 scales then [N][K] int8 (the parent form). M <= 8, K % 16 == 0. Grid (N + RB - 1) / RB.
template <bool VEC>
__global__ void __launch_bounds__(256, 2) k_df2gv_q8row(const uint8_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    __shared__ alignas(16) float s_x[MAXM][NC * CS];   // 23,040 B
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r0 = (blockIdx.x * 8 + warp) * RWW;
    const bool v0 = r0 < N, v1 = r0 + 1 < N;            // warp-uniform
    const float sc0 = v0 ? reinterpret_cast<const float*>(W)[r0] : 0.0f;
    const float sc1 = v1 ? reinterpret_cast<const float*>(W)[r0 + 1] : 0.0f;
    const int8_t* wq = reinterpret_cast<const int8_t*>(W + (size_t)N * 4);
    const int8_t* w0 = wq + (size_t)(v0 ? r0 : 0) * K;
    const int8_t* w1 = wq + (size_t)(v1 ? r0 + 1 : (v0 ? r0 : 0)) * K;   // no second row: row r0 again, not stored
    float acc0[MAXM], acc1[MAXM];
#pragma unroll
    for (int m = 0; m < MAXM; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
    for (int k0 = 0; k0 < K; k0 += KT) {
        const int kl = min(KT, K - k0);
        stage_x(s_x, X, M, K, k0, kl, tid);
        __syncthreads();
        if (v0) {
            for (int c = lane; c * 16 < kl; c += 32) {
                float wa[16], wb[16];
                q8_chunk<VEC>(w0 + k0 + c * 16, wa);
                q8_chunk<VEC>(w1 + k0 + c * 16, wb);
#pragma unroll
                for (int m = 0; m < MAXM; ++m)
                    if (m < M) chunk_dot(&s_x[m][c * CS], wa, wb, acc0[m], acc1[m]);
            }
        }
        __syncthreads();
    }
    if (!v0) return;
    row_out<true>(acc0, M, lane, sc0, Y, N, r0);
    if (v1) row_out<true>(acc1, M, lane, sc1, Y, N, r0 + 1);
}

// SF4 card form (the parent): [16 bytes: F32 w_outer][N * K / 16 scale bytes (E4M3)][N * K / 2 code bytes (E2M1, low nibble first)].
template <bool VEC>
__global__ void __launch_bounds__(256, 2) k_df2gv_sf4(const uint8_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    __shared__ alignas(16) float s_x[MAXM][NC * CS];   // 23,040 B
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r0 = (blockIdx.x * 8 + warp) * RWW;
    const bool v0 = r0 < N, v1 = r0 + 1 < N;            // warp-uniform
    const int ra = v0 ? r0 : 0, rb = v1 ? r0 + 1 : ra;   // no second row: row r0 again, not stored
    const float wo = *reinterpret_cast<const float*>(W);
    const uint8_t* s0 = W + 16 + (size_t)ra * (size_t)(K / 16);
    const uint8_t* s1 = W + 16 + (size_t)rb * (size_t)(K / 16);
    const uint8_t* q0 = W + 16 + (size_t)N * (size_t)(K / 16) + (size_t)ra * (size_t)(K / 2);
    const uint8_t* q1 = W + 16 + (size_t)N * (size_t)(K / 16) + (size_t)rb * (size_t)(K / 2);
    float acc0[MAXM], acc1[MAXM];
#pragma unroll
    for (int m = 0; m < MAXM; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
    for (int k0 = 0; k0 < K; k0 += KT) {
        const int kl = min(KT, K - k0);
        stage_x(s_x, X, M, K, k0, kl, tid);
        __syncthreads();
        if (v0) {
            for (int b = lane; b * 16 < kl; b += 32) {
                const int blk = (k0 >> 4) + b;
                const float bs0 = wo * e4m3_bits(s0[blk]);
                const float bs1 = wo * e4m3_bits(s1[blk]);
                float wa[16], wb[16];
                sf4_chunk<VEC>(q0 + (size_t)blk * 8, bs0, wa);
                sf4_chunk<VEC>(q1 + (size_t)blk * 8, bs1, wb);
#pragma unroll
                for (int m = 0; m < MAXM; ++m)
                    if (m < M) chunk_dot(&s_x[m][b * CS], wa, wb, acc0[m], acc1[m]);
            }
        }
        __syncthreads();
    }
    if (!v0) return;
    row_out<false>(acc0, M, lane, 0.0f, Y, N, r0);
    if (v1) row_out<false>(acc1, M, lane, 0.0f, Y, N, r0 + 1);
}

// The host side. false = nothing launched: the caller runs the parent kernel (M > 8, M < 1, K % 16 != 0, another format).
// VEC: the code rows start on 16 B (Q8_ROW) or 8 B (SF4) boundaries (the base pointer and the row stride); else the byte loads.
// RUN: one record a format a process, with the compiled registers and local bytes of the kernel that runs.
// The kernel address form (const void*)k<...> is the form of the tree (cuda/ink_moe_fp4_sm120.cu:936).
inline bool lin(const uint8_t* W, int fmt, float* Y, int N, const float* X, int M, int K, cudaStream_t st) {
    if (W == nullptr || X == nullptr || Y == nullptr || M < 1 || M > MAXM || N < 1 || K < 16 || (K % 16) != 0) return false;
    const bool q8 = fmt == ink_df2::kFmtQ8Row, sf4 = fmt == ink_df2::kFmtSF4;
    if (!q8 && !sf4) return false;
    const unsigned grid = (unsigned)((N + RB - 1) / RB);
    bool vec = false;
    const void* fn = nullptr;
    if (q8) {
        vec = ((reinterpret_cast<std::uintptr_t>(W + (size_t)N * 4) & 15u) == 0u);   // K % 16 == 0: each row and each chunk then too
        if (vec) { k_df2gv_q8row<true><<<grid, 256, 0, st>>>(W, X, Y, M, N, K); fn = (const void*)k_df2gv_q8row<true>; }
        else     { k_df2gv_q8row<false><<<grid, 256, 0, st>>>(W, X, Y, M, N, K); fn = (const void*)k_df2gv_q8row<false>; }
    } else {
        vec = ((reinterpret_cast<std::uintptr_t>(W + 16 + (size_t)N * (size_t)(K / 16)) & 7u) == 0u);   // K / 2 % 8 == 0 for K % 16 == 0
        if (vec) { k_df2gv_sf4<true><<<grid, 256, 0, st>>>(W, X, Y, M, N, K); fn = (const void*)k_df2gv_sf4<true>; }
        else     { k_df2gv_sf4<false><<<grid, 256, 0, st>>>(W, X, Y, M, N, K); fn = (const void*)k_df2gv_sf4<false>; }
    }
    static std::atomic<int> seen{0};
    const int bit = q8 ? 1 : 2;
    if ((seen.fetch_or(bit) & bit) == 0) {
        cudaFuncAttributes a{};
        const bool ok = cudaFuncGetAttributes(&a, fn) == cudaSuccess;
        if (!ok) (void)cudaGetLastError();
        ink_trace::df2gv_ran(q8 ? "q8row" : "sf4", vec ? 1 : 0, M, N, K, ok ? a.numRegs : -1, ok ? (int)a.localSizeBytes : -1);
    }
    return true;
}

}  // namespace ink_df2gv
