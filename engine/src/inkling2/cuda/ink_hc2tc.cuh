// engine/src/inkling2/cuda/ink_hc2tc.cuh - ink/hc2tc (lever HC2TC, class B; LEVERS-BASE-29NOV.md rank 1). ASD-STE100.
// Tensor Core (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, sm_80+) S6_K unembed head GEMV for both verify head
// (ink_runner.cuh head_logits_from) and DFlash2 draft head (ink_df2.cuh head_rows). Switch INK_HC2TC=1 (both), 2 (verify), 3 (draft).
//
// Design:
//   - 128 threads (4 warps) per CTA, 16 output rows per CTA (grid = (V + 15) / 16):
//       * Warps w = 0..3 map 1:1 to the 4 64-element groups inside each 198 B S6_K superblock (s = 0..nsb-1):
//         for K = 2304 (nsb = 9), every warp runs 9 exact iterations (0% warp imbalance) and all 4 warps read each
//         198 B superblock contiguously.
//       * S6_K centered weight (q - 31.5, q in 0..63) has <= 6 mantissa bits -> 100% bit-exact in BF16 (low 16 bits of FP32
//         are always 0x0000). Decoded with zero I2F via __uint_as_float(0x4A800000u | (q << 1)) - 4194335.5f + __byte_perm(..., 0x7632u).
//       * Input x (d_x_bf16) is already BF16 -> zero hi+lo activation split, zero X conversion, 0 B SMEM X staging
//         (only 1,536 B SMEM for NT=1 or 3,072 B for NT=2 final 4-warp reduction, 1 barrier total vs 36,864 B in hc2p).
//       * Scale-invariant 64-element permutation per group: lane (g, c) owns physical elements 16*c + {0..15} of group w,
//         reading 2 contiguous 2B-aligned hc2_ld32_u low-nibble words (8 B) + 1 hc2_ld32_u high-bit word (4 B) per row and
//         2 aligned uint4 __ldg loads (16 BF16 values) from x. In chunk k = 0..3, MMA k {2c, 2c+1, 2c+8, 2c+9} maps identically
//         in A and B to physical elements 16*c + 4*k + {0, 1, 2, 3}.
//       * 4 MMAs compute 16 rows x 8 tokens x 64 K = 8,192 MACs per group; FP32 group scale eff = D * (s_g / 255.0f) is applied
//         ONCE per group via 4 fmaf (zero shuffles: lane (g, c) owns rows ra = r0 + g and rb = r0 + g + 8).
//   - Class B: exact same BF16 inputs and FP32 group scales as hc2p_sk_gemv_kernel; only MMA 16-element FP32 contraction order
//     differs (< 1e-6 relative error). Fixed reduction order (warps 0, 1, 2, 3) -> deterministic across runs.
//   - Zero __device__ globals (no SASS symbol shift); 0 MiB new device memory; CUDA 13.2 clean.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "../ink_trace.h"
#include "ink_cuda.cuh"
#include "ink_hc2_gemv.cuh"

namespace ink_hc2tc {

constexpr int NW = 4;    // warps per CTA (128 threads = 4 groups of a 256-value S6_K superblock)
constexpr int RB = 16;   // output rows per CTA (matches m16 of m16n8k16)

// Exact S6_K centered pair (q0 - 31.5, q1 - 31.5) -> bf16x2 uint32_t (lo16 = q0 - 31.5, hi16 = q1 - 31.5).
// For all q in 0..63: 2^22 = 4194304.0f (ULP = 0.5f), so (0x4A800000 | (q << 1)) - 4194335.5f is 100% bit-exact FP32 with low 16 bits == 0.
__device__ __forceinline__ uint32_t s6q2_bf16x2(uint32_t q0, uint32_t q1) {
    const uint32_t f0 = __float_as_uint(__uint_as_float(0x4A800000u | (q0 << 1)) - 4194335.5f);
    const uint32_t f1 = __float_as_uint(__uint_as_float(0x4A800000u | (q1 << 1)) - 4194335.5f);
    return __byte_perm(f0, f1, 0x7632u);
}

// Decode 4 consecutive S6_K weights (chunk k = 0..3 inside the lane's 16-element slice) into 2 bf16x2 words (out0 = {0,1}, out2 = {2,3}).
__device__ __forceinline__ void decode_s6_chunk4(uint32_t lo16, uint32_t hi8, uint32_t& out0, uint32_t& out2) {
    const uint32_t q0 = (lo16 & 0xFu) | ((hi8 & 0x3u) << 4);
    const uint32_t q1 = ((lo16 >> 4) & 0xFu) | (((hi8 >> 2) & 0x3u) << 4);
    const uint32_t q2 = ((lo16 >> 8) & 0xFu) | (((hi8 >> 4) & 0x3u) << 4);
    const uint32_t q3 = ((lo16 >> 12) & 0xFu) | (((hi8 >> 6) & 0x3u) << 4);
    out0 = s6q2_bf16x2(q0, q1);
    out2 = s6q2_bf16x2(q2, q3);
}

// NT = 1: 1 <= nr <= 8 tokens in 1 pass; NT = 2: 9 <= nr <= 16 tokens in 1 pass.
// W: S6_K [V, K] (row stride (K/256)*198 B, 2-byte aligned); x: BF16 [nr, ldx] (16 B aligned, ldx % 8 == 0); y: F32 [nr, ldy].
template <int NT>
__global__ void __launch_bounds__(128) k_ink_hc2tc_s6k(
    const uint8_t* __restrict__ W,
    const __nv_bfloat16* __restrict__ x,
    int ldx, int nr,
    float* __restrict__ y,
    int ldy, int V, int K) {
    __shared__ float red[NW - 1][32][4 * NT];   // 1,536 B (NT=1) or 3,072 B (NT=2)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..3 = group index inside each 256-value S6_K superblock
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7
    const int c = lane & 3;      // 0..3

    const int r0 = blockIdx.x * RB;
    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const bool va = ra < V;
    const bool vb = rb < V;

    const int nsb = K >> 8;
    const size_t row_b = hc2::hc2_sk_row_bytes(K);
    const uint8_t* wra = va ? (W + (size_t)ra * row_b) : nullptr;
    const uint8_t* wrb = vb ? (W + (size_t)rb * row_b) : nullptr;

    const bool t0 = g < nr;
    const bool t1 = (NT == 2) && (g + 8 < nr);
    const uint16_t* xb = reinterpret_cast<const uint16_t*>(x);
    const uint16_t* x0p = t0 ? (xb + (size_t)g * (size_t)ldx) : nullptr;
    const uint16_t* x1p = t1 ? (xb + (size_t)(g + 8) * (size_t)ldx) : nullptr;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int lo_off = 6 + warp * 32 + c * 8;
    const int hi_off = 6 + 128 + warp * 16 + c * 4;
    const int x_base = warp * 64 + c * 16;

#pragma unroll 2
    for (int s = 0; s < nsb; ++s) {
        const size_t sb_off = (size_t)s * (size_t)hc2::HC2_SB;
        float eff0 = 0.0f, eff1 = 0.0f;
        uint32_t loa0 = 0u, loa1 = 0u, hia = 0u;
        uint32_t lob0 = 0u, lob1 = 0u, hib = 0u;

        if (va) {
            const uint8_t* blka = wra + sb_off;
            const float Da = hc2::hc2_f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(blka)));
            eff0 = Da * ((float)__ldg(blka + 2 + warp) * (1.0f / 255.0f));
            loa0 = hc2::hc2_ld32_u(blka + lo_off);
            loa1 = hc2::hc2_ld32_u(blka + lo_off + 4);
            hia  = hc2::hc2_ld32_u(blka + hi_off);
        }
        if (vb) {
            const uint8_t* blkb = wrb + sb_off;
            const float Db = hc2::hc2_f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(blkb)));
            eff1 = Db * ((float)__ldg(blkb + 2 + warp) * (1.0f / 255.0f));
            lob0 = hc2::hc2_ld32_u(blkb + lo_off);
            lob1 = hc2::hc2_ld32_u(blkb + lo_off + 4);
            hib  = hc2::hc2_ld32_u(blkb + hi_off);
        }

        const size_t xoff = (size_t)s * 256 + (size_t)x_base;
        uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = xv0;
        if (t0) {
            xv0 = __ldg(reinterpret_cast<const uint4*>(x0p + xoff));
            xv1 = __ldg(reinterpret_cast<const uint4*>(x0p + xoff + 8));
        }
        uint4 yv0 = make_uint4(0u, 0u, 0u, 0u), yv1 = yv0;
        if constexpr (NT == 2) {
            if (t1) {
                yv0 = __ldg(reinterpret_cast<const uint4*>(x1p + xoff));
                yv1 = __ldg(reinterpret_cast<const uint4*>(x1p + xoff + 8));
            }
        }

        float tmp0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float tmp1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        const uint32_t xb0[4] = {xv0.x, xv0.z, xv1.x, xv1.z};
        const uint32_t xb1[4] = {xv0.y, xv0.w, xv1.y, xv1.w};
        const uint32_t yb0[4] = {yv0.x, yv0.z, yv1.x, yv1.z};
        const uint32_t yb1[4] = {yv0.y, yv0.w, yv1.y, yv1.w};

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t lo_a = (k == 0) ? (loa0 & 0xFFFFu) : (k == 1) ? (loa0 >> 16) : (k == 2) ? (loa1 & 0xFFFFu) : (loa1 >> 16);
            const uint32_t lo_b = (k == 0) ? (lob0 & 0xFFFFu) : (k == 1) ? (lob0 >> 16) : (k == 2) ? (lob1 & 0xFFFFu) : (lob1 >> 16);
            const uint32_t hi_a = (hia >> (k * 8)) & 0xFFu;
            const uint32_t hi_b = (hib >> (k * 8)) & 0xFFu;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (va) decode_s6_chunk4(lo_a, hi_a, a0, a2);
            if (vb) decode_s6_chunk4(lo_b, hi_b, a1, a3);
            strata::ink::mma_m16n8k16_bf16(tmp0, a0, a1, a2, a3, xb0[k], xb1[k]);
            if constexpr (NT == 2) {
                strata::ink::mma_m16n8k16_bf16(tmp1, a0, a1, a2, a3, yb0[k], yb1[k]);
            }
        }

        acc0[0] = fmaf(tmp0[0], eff0, acc0[0]);
        acc0[1] = fmaf(tmp0[1], eff0, acc0[1]);
        acc0[2] = fmaf(tmp0[2], eff1, acc0[2]);
        acc0[3] = fmaf(tmp0[3], eff1, acc0[3]);
        if constexpr (NT == 2) {
            acc1[0] = fmaf(tmp1[0], eff0, acc1[0]);
            acc1[1] = fmaf(tmp1[1], eff0, acc1[1]);
            acc1[2] = fmaf(tmp1[2], eff1, acc1[2]);
            acc1[3] = fmaf(tmp1[3], eff1, acc1[3]);
        }
    }

    if (warp > 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) red[warp - 1][lane][i] = acc0[i];
        if constexpr (NT == 2) {
#pragma unroll
            for (int i = 0; i < 4; ++i) red[warp - 1][lane][4 + i] = acc1[i];
        }
    }
    __syncthreads();
    if (warp != 0) return;

#pragma unroll
    for (int w = 0; w < NW - 1; ++w) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc0[i] += red[w][lane][i];
        if constexpr (NT == 2) {
#pragma unroll
            for (int i = 0; i < 4; ++i) acc1[i] += red[w][lane][4 + i];
        }
    }

    const int m0 = 2 * c;
    const int m1 = 2 * c + 1;
    if (va) {
        if (m0 < nr) y[(size_t)m0 * ldy + ra] = acc0[0];
        if (m1 < nr) y[(size_t)m1 * ldy + ra] = acc0[1];
        if constexpr (NT == 2) {
            if (8 + m0 < nr) y[(size_t)(8 + m0) * ldy + ra] = acc1[0];
            if (8 + m1 < nr) y[(size_t)(8 + m1) * ldy + ra] = acc1[1];
        }
    }
    if (vb) {
        if (m0 < nr) y[(size_t)m0 * ldy + rb] = acc0[2];
        if (m1 < nr) y[(size_t)m1 * ldy + rb] = acc0[3];
        if constexpr (NT == 2) {
            if (8 + m0 < nr) y[(size_t)(8 + m0) * ldy + rb] = acc1[2];
            if (8 + m1 < nr) y[(size_t)(8 + m1) * ldy + rb] = acc1[3];
        }
    }
}

// Host dispatcher. Returns false (caller runs v14 hc2p path) if sm_cc < 80, invalid dims, or x unaligned.
inline bool rows(
    const char* site,
    const uint8_t* W,
    const __nv_bfloat16* x,
    int n,
    float* y,
    int ldy,
    int V,
    int K,
    int sm_cc,
    cudaStream_t st) {
    if (sm_cc < 80 || W == nullptr || x == nullptr || y == nullptr) return false;
    if (K <= 0 || (K % hc2::HC2_EL) != 0 || n <= 0 || V <= 0) return false;
    if ((reinterpret_cast<std::uintptr_t>(x) & 15u) != 0u || (K & 7) != 0) return false;

    const unsigned grid = (unsigned)((V + RB - 1) / RB);
    int last_nt = 1;
    const void* last_fn = nullptr;
    for (int r0 = 0; r0 < n; r0 += 16) {
        const int nr = (n - r0 < 16) ? (n - r0) : 16;
        const __nv_bfloat16* xr = x + (size_t)r0 * (size_t)K;
        float* yr = y + (size_t)r0 * (size_t)ldy;
        if (nr <= 8) {
            k_ink_hc2tc_s6k<1><<<grid, 128, 0, st>>>(W, xr, K, nr, yr, ldy, V, K);
            last_nt = 1;
            last_fn = (const void*)k_ink_hc2tc_s6k<1>;
        } else {
            k_ink_hc2tc_s6k<2><<<grid, 128, 0, st>>>(W, xr, K, nr, yr, ldy, V, K);
            last_nt = 2;
            last_fn = (const void*)k_ink_hc2tc_s6k<2>;
        }
    }
    static std::atomic<int> seen{0};
    const int sbit = (site != nullptr && site[0] == 'd') ? 2 : 0;
    const int bit = 1 << (sbit + (last_nt - 1));
    if ((seen.fetch_or(bit) & bit) == 0) {
        cudaFuncAttributes a{};
        const bool ok = cudaFuncGetAttributes(&a, last_fn) == cudaSuccess;
        if (!ok) (void)cudaGetLastError();
        ink_trace::hc2tc_ran(site ? site : "unknown", last_nt, n, V, K, ok ? a.numRegs : -1, ok ? (int)a.localSizeBytes : -1);
    }
    return true;
}

}  // namespace ink_hc2tc
