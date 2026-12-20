// engine/src/inkling2/cuda/ink_hc2_gemv.cuh - ink/hc2-v3 (lever HC2, class B; lane S8-K, S8K-REVIEW.md).
// The head mat-vec straight on the stored S6_K blocks, for 1..8 rows in one pass over the weight.
// S6_K superblock (198 B = 256 values): [0..1] FP16 D, [2+g] u8 group scale (g = idx >> 6), [6+i] low nibbles of values 2i and
// 2i+1, [134+i] the 2 high bits of values 4i..4i+3; w = ((lo | hi << 4) - 31.5) * D * (s_g / 255) (ink_kernels.cuh S6_K decode).
// x is BF16 (k_ink_f32_to_bf16, the x stage of gemm_bf16_compat), so the only numeric change against the shipped route is the
// sum order and the missing BF16 rounding of each weight. The dot of a row has one order for every row count: the s loop,
// then the j loop, one FP32 fmaf chain, then the warp sum (the order of the v2 kernel of ink-gate-hc2-4).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace hc2 {

constexpr int   HC2_SB   = 198;    // bytes of one S6_K superblock
constexpr int   HC2_EL   = 256;    // values of one S6_K superblock
constexpr int   HC2_KMAX = 2304;   // the shared x stage size (a launcher refuses a larger K: the shipped route runs)
constexpr int   HC2_MR   = 8;      // rows of one pass
constexpr float HC2_HALF = 31.5f;  // ink_sk_half(FMT_S6_K)

__device__ __forceinline__ float hc2_f16_to_f32(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ uint32_t hc2_ld32_u(const uint8_t* p) {   // the blocks are 2-byte aligned only (198 B)
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)p16[0] | ((uint32_t)p16[1] << 16);
}
__device__ __forceinline__ float hc2_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}
__host__ __device__ inline size_t hc2_sk_row_bytes(int K) { return (size_t)(K / HC2_EL) * HC2_SB; }

// One warp = one output row, 8 rows a block. MR = the compiled row count of the pass, nr <= MR the real rows.
// y[r * ldy + row] = sum_k dequant(W[row, k]) * x[r * ldx + k], raw dots (the caller applies the shipped softcap).
template <int MR>
__global__ void __launch_bounds__(256) hc2_sk_gemv_kernel(
    const uint8_t* __restrict__ W, const __nv_bfloat16* __restrict__ x, int ldx, int nr,
    float* __restrict__ y, int ldy, int V, int K) {
    __shared__ alignas(16) uint16_t s_x[MR][HC2_KMAX];   // BF16 bits of the rows (MR 8: 36,864 B)
    const uint16_t* xb = reinterpret_cast<const uint16_t*>(x);
#pragma unroll
    for (int r = 0; r < MR; ++r) {
        for (int i = threadIdx.x * 8; i < K; i += 256 * 8) {   // K % 256 == 0, so K % 8 == 0: whole uint4 only
            const uint4 v = (r < nr) ? *reinterpret_cast<const uint4*>(xb + (size_t)r * ldx + i) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_x[r][i]) = v;
        }
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= V) return;
    const int nsb = K >> 8;
    const uint8_t* wr = W + (size_t)row * hc2_sk_row_bytes(K);
    float acc[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) acc[r] = 0.0f;
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* blk = wr + (size_t)s * HC2_SB;
        const uint8_t* pl  = blk + 6;
        const float D   = hc2_f16_to_f32(reinterpret_cast<const uint16_t*>(blk)[0]);
        const float sg  = (float)blk[2 + (lane >> 3)] * (1.0f / 255.0f);
        const float eff = D * sg;
        const uint32_t lo4 = hc2_ld32_u(pl + (lane << 2));
        const uint16_t hi2 = *reinterpret_cast<const uint16_t*>(pl + 128 + (lane << 1));
        float w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t lo = (lo4 >> ((j >> 1) * 8 + (j & 1) * 4)) & 0xFu;
            const uint32_t hi = (hi2 >> ((j >> 2) * 8 + (j & 3) * 2)) & 0x3u;
            w[j] = ((float)(lo | (hi << 4)) - HC2_HALF) * eff;
        }
#pragma unroll
        for (int r = 0; r < MR; ++r) {
            const uint4 xv = *reinterpret_cast<const uint4*>(&s_x[r][s * 256 + lane * 8]);
            const uint16_t* h = reinterpret_cast<const uint16_t*>(&xv);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[r] = fmaf(w[j], __uint_as_float((uint32_t)h[j] << 16), acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < MR; ++r) acc[r] = hc2_warp_sum(acc[r]);
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < MR; ++r) if (r < nr) y[(size_t)r * ldy + row] = acc[r];
    }
}

// R-DYN: the most passes that still read fewer bytes than the shipped tile route of the same call. The shipped route reads the
// S6_K head, writes it as BF16 tiles and reads the tiles again (4 V K bytes); one HC2 pass reads the S6_K head one time. From the
// head shape only (no PC constant): 6 for V = 200058, K = 2304.
inline int hc2_pass_cap(int V, int K) {
    const double sk = (double)V * (double)hc2_sk_row_bytes(K);
    if (sk <= 0.0) return 0;
    const double shipped = sk + 4.0 * (double)V * (double)K;
    return (int)(shipped / sk);
}
inline int hc2_row_cap(int V, int K) { return hc2_pass_cap(V, K) * HC2_MR; }

// n rows of x (BF16, row stride K) -> y (row stride ldy). false = nothing launched (the caller takes the shipped route).
inline bool hc2_sk_gemv_rows(const uint8_t* W, const __nv_bfloat16* x, int n, float* y, int ldy, int V, int K, cudaStream_t st) {
    if (K <= 0 || (K % HC2_EL) != 0 || K > HC2_KMAX || n <= 0 || V <= 0) return false;
    const int blocks = (V + 7) / 8;
    for (int r0 = 0; r0 < n; r0 += HC2_MR) {
        const int nr = (n - r0 < HC2_MR) ? (n - r0) : HC2_MR;
        const __nv_bfloat16* xr = x + (size_t)r0 * K;
        float* yr = y + (size_t)r0 * ldy;
        if (nr == 1)      hc2_sk_gemv_kernel<1><<<blocks, 256, 0, st>>>(W, xr, K, nr, yr, ldy, V, K);
        else if (nr == 2) hc2_sk_gemv_kernel<2><<<blocks, 256, 0, st>>>(W, xr, K, nr, yr, ldy, V, K);
        else if (nr <= 4) hc2_sk_gemv_kernel<4><<<blocks, 256, 0, st>>>(W, xr, K, nr, yr, ldy, V, K);
        else              hc2_sk_gemv_kernel<8><<<blocks, 256, 0, st>>>(W, xr, K, nr, yr, ldy, V, K);
    }
    return true;
}


// ==== ink/hc2p (lever HC2P, BT-NOTES R2; lane S8-K): 1..16 rows in one pass, 4 rows a warp at the same time, 64 rows a block =========
// Row r0 + q of warp group (g, w): the same decode and the same fmaf order as hc2_sk_gemv_kernel, so each row is bit-identical to v3.
constexpr int HC2P_RW = 4;    // rows a warp at the same time (one shared x load serves 4 rows)
constexpr int HC2P_GW = 2;    // row groups a warp
constexpr int HC2P_RB = 8 * HC2P_RW * HC2P_GW;   // rows a block (64)

template <int MR>
__global__ void __launch_bounds__(256) hc2p_sk_gemv_kernel(
    const uint8_t* __restrict__ W, const __nv_bfloat16* __restrict__ x, int ldx, int nr,
    float* __restrict__ y, int ldy, int V, int K) {
    extern __shared__ __align__(16) uint16_t hc2p_sx[];   // [MR][K] BF16 bits, staged one time a block
    const uint16_t* xb = reinterpret_cast<const uint16_t*>(x);
#pragma unroll
    for (int r = 0; r < MR; ++r) {
        for (int i = threadIdx.x * 8; i < K; i += 256 * 8) {
            const uint4 v = (r < nr) ? *reinterpret_cast<const uint4*>(xb + (size_t)r * ldx + i) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(hc2p_sx + (size_t)r * K + i) = v;
        }
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nsb = K >> 8;
    const size_t row_b = hc2_sk_row_bytes(K);
#pragma unroll 1
    for (int gq = 0; gq < HC2P_GW; ++gq) {
        const int r0 = blockIdx.x * HC2P_RB + (gq * 8 + warp) * HC2P_RW;
        if (r0 >= V) break;   // warp-uniform
        float acc[HC2P_RW][MR];
#pragma unroll
        for (int q = 0; q < HC2P_RW; ++q)
#pragma unroll
            for (int r = 0; r < MR; ++r) acc[q][r] = 0.0f;
        for (int s = 0; s < nsb; ++s) {
            float w[HC2P_RW][8];
#pragma unroll
            for (int q = 0; q < HC2P_RW; ++q) {
                if (r0 + q < V) {   // warp-uniform
                    const uint8_t* blk = W + (size_t)(r0 + q) * row_b + (size_t)s * HC2_SB;
                    const uint8_t* pl  = blk + 6;
                    const float D   = hc2_f16_to_f32(reinterpret_cast<const uint16_t*>(blk)[0]);
                    const float sg  = (float)blk[2 + (lane >> 3)] * (1.0f / 255.0f);
                    const float eff = D * sg;
                    const uint32_t lo4 = hc2_ld32_u(pl + (lane << 2));
                    const uint16_t hi2 = *reinterpret_cast<const uint16_t*>(pl + 128 + (lane << 1));
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t lo = (lo4 >> ((j >> 1) * 8 + (j & 1) * 4)) & 0xFu;
                        const uint32_t hi = (hi2 >> ((j >> 2) * 8 + (j & 3) * 2)) & 0x3u;
                        w[q][j] = ((float)(lo | (hi << 4)) - HC2_HALF) * eff;
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) w[q][j] = 0.0f;
                }
            }
#pragma unroll
            for (int r = 0; r < MR; ++r) {
                const uint4 xv = *reinterpret_cast<const uint4*>(hc2p_sx + (size_t)r * K + s * 256 + lane * 8);
                const uint16_t* h = reinterpret_cast<const uint16_t*>(&xv);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float xj = __uint_as_float((uint32_t)h[j] << 16);
#pragma unroll
                    for (int q = 0; q < HC2P_RW; ++q) acc[q][r] = fmaf(w[q][j], xj, acc[q][r]);
                }
            }
        }
#pragma unroll
        for (int q = 0; q < HC2P_RW; ++q)
#pragma unroll
            for (int r = 0; r < MR; ++r) acc[q][r] = hc2_warp_sum(acc[q][r]);
        if (lane == 0) {
#pragma unroll
            for (int q = 0; q < HC2P_RW; ++q) {
                if (r0 + q >= V) continue;
#pragma unroll
                for (int r = 0; r < MR; ++r) if (r < nr) y[(size_t)r * ldy + r0 + q] = acc[q][r];
            }
        }
    }
}

// The device limit of dynamic shared memory a block (opt-in), read one time from the device (R-DYN: no PC constant).
inline int hc2p_optin_bytes() {
    static int v = -1;
    if (v < 0) {
        int dev = 0, b = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&b, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) b = 48 * 1024;
        v = b;
    }
    return v;
}

// n rows -> y in passes of up to mr_cap rows (16 or 8). mr_cap 8 makes no device query and no attribute call (safe in a graph capture).
inline bool hc2_v4_rows(const uint8_t* W, const __nv_bfloat16* x, int n, float* y, int ldy, int V, int K, int mr_cap, cudaStream_t st,
                        int* mr_used = nullptr) {
    if (K <= 0 || (K % HC2_EL) != 0 || K > HC2_KMAX || n <= 0 || V <= 0) return false;
    int step = 8;
    if (mr_cap >= 16) {
        const size_t b16 = (size_t)16 * K * 2;
        static int set16 = 0;   // 0 not tried, 1 ready, 2 refused
        if (set16 == 0) {
            if (b16 <= 48 * 1024) set16 = 1;
            else if ((size_t)hc2p_optin_bytes() >= b16 &&
                     cudaFuncSetAttribute(hc2p_sk_gemv_kernel<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)b16) == cudaSuccess) set16 = 1;
            else set16 = 2;
        }
        if (set16 == 1) step = 16;
    }
    if (mr_used) *mr_used = step;
    const int blocks = (V + HC2P_RB - 1) / HC2P_RB;
    for (int r0 = 0; r0 < n; r0 += step) {
        const int nr = (n - r0 < step) ? (n - r0) : step;
        const __nv_bfloat16* xr = x + (size_t)r0 * K;
        float* yr = y + (size_t)r0 * ldy;
        if (nr == 1)      hc2p_sk_gemv_kernel<1><<<blocks, 256, (size_t)1 * K * 2, st>>>(W, xr, K, nr, yr, ldy, V, K);
        else if (nr == 2) hc2p_sk_gemv_kernel<2><<<blocks, 256, (size_t)2 * K * 2, st>>>(W, xr, K, nr, yr, ldy, V, K);
        else if (nr <= 4) hc2p_sk_gemv_kernel<4><<<blocks, 256, (size_t)4 * K * 2, st>>>(W, xr, K, nr, yr, ldy, V, K);
        else if (nr <= 8) hc2p_sk_gemv_kernel<8><<<blocks, 256, (size_t)8 * K * 2, st>>>(W, xr, K, nr, yr, ldy, V, K);
        else              hc2p_sk_gemv_kernel<16><<<blocks, 256, (size_t)16 * K * 2, st>>>(W, xr, K, nr, yr, ldy, V, K);
    }
    return true;
}

// ==== ink/df2sl (INK_DF2_SL=n; class B): S6_K head GEMV over a shortlist sl_ids[0..V_sl-1] -> compact y[r, idx] ===========
// Exact same per-row S6_K decode and fmaf order as hc2p_sk_gemv_kernel; gathers contiguous 1,782 B rows by sl_ids[r0 + q].
template <int MR>
__global__ void __launch_bounds__(256) hc2p_sk_shortlist_kernel(
    const uint8_t* __restrict__ W, const int32_t* __restrict__ sl_ids, int V_sl,
    const __nv_bfloat16* __restrict__ x, int ldx, int nr, float* __restrict__ y, int ldy, int K) {
    extern __shared__ __align__(16) uint16_t hc2p_sx[];
    const uint16_t* xb = reinterpret_cast<const uint16_t*>(x);
#pragma unroll
    for (int r = 0; r < MR; ++r) {
        for (int i = threadIdx.x * 8; i < K; i += 256 * 8) {
            const uint4 v = (r < nr) ? *reinterpret_cast<const uint4*>(xb + (size_t)r * ldx + i) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(hc2p_sx + (size_t)r * K + i) = v;
        }
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nsb = K >> 8;
    const size_t row_b = hc2_sk_row_bytes(K);
#pragma unroll 1
    for (int gq = 0; gq < HC2P_GW; ++gq) {
        const int r0 = blockIdx.x * HC2P_RB + (gq * 8 + warp) * HC2P_RW;
        if (r0 >= V_sl) break;
        int32_t vids[HC2P_RW];
#pragma unroll
        for (int q = 0; q < HC2P_RW; ++q) vids[q] = (r0 + q < V_sl) ? __ldg(sl_ids + r0 + q) : -1;
        float acc[HC2P_RW][MR];
#pragma unroll
        for (int q = 0; q < HC2P_RW; ++q)
#pragma unroll
            for (int r = 0; r < MR; ++r) acc[q][r] = 0.0f;
        for (int s = 0; s < nsb; ++s) {
            float w[HC2P_RW][8];
#pragma unroll
            for (int q = 0; q < HC2P_RW; ++q) {
                if (vids[q] >= 0) {
                    const uint8_t* blk = W + (size_t)vids[q] * row_b + (size_t)s * HC2_SB;
                    const uint8_t* pl  = blk + 6;
                    const float D   = hc2_f16_to_f32(reinterpret_cast<const uint16_t*>(blk)[0]);
                    const float sg  = (float)blk[2 + (lane >> 3)] * (1.0f / 255.0f);
                    const float eff = D * sg;
                    const uint32_t lo4 = hc2_ld32_u(pl + (lane << 2));
                    const uint16_t hi2 = *reinterpret_cast<const uint16_t*>(pl + 128 + (lane << 1));
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t lo = (lo4 >> ((j >> 1) * 8 + (j & 1) * 4)) & 0xFu;
                        const uint32_t hi = (hi2 >> ((j >> 2) * 8 + (j & 3) * 2)) & 0x3u;
                        w[q][j] = ((float)(lo | (hi << 4)) - HC2_HALF) * eff;
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) w[q][j] = 0.0f;
                }
            }
#pragma unroll
            for (int r = 0; r < MR; ++r) {
                const uint4 xv = *reinterpret_cast<const uint4*>(hc2p_sx + (size_t)r * K + s * 256 + lane * 8);
                const uint16_t* h = reinterpret_cast<const uint16_t*>(&xv);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float xj = __uint_as_float((uint32_t)h[j] << 16);
#pragma unroll
                    for (int q = 0; q < HC2P_RW; ++q) acc[q][r] = fmaf(w[q][j], xj, acc[q][r]);
                }
            }
        }
#pragma unroll
        for (int q = 0; q < HC2P_RW; ++q)
#pragma unroll
            for (int r = 0; r < MR; ++r) acc[q][r] = hc2_warp_sum(acc[q][r]);
        if (lane == 0) {
#pragma unroll
            for (int q = 0; q < HC2P_RW; ++q) {
                if (r0 + q >= V_sl) continue;
#pragma unroll
                for (int r = 0; r < MR; ++r) if (r < nr) y[(size_t)r * ldy + r0 + q] = acc[q][r];
            }
        }
    }
}

inline bool hc2_v4_shortlist_rows(const uint8_t* W, const int32_t* sl_ids, int V_sl, const __nv_bfloat16* x, int n,
                                  float* y, int ldy, int K, cudaStream_t st) {
    if (K <= 0 || (K % HC2_EL) != 0 || K > HC2_KMAX || n <= 0 || n > 8 || V_sl <= 0 || sl_ids == nullptr) return false;
    const int blocks = (V_sl + HC2P_RB - 1) / HC2P_RB;
    if (n == 1)      hc2p_sk_shortlist_kernel<1><<<blocks, 256, (size_t)1 * K * 2, st>>>(W, sl_ids, V_sl, x, K, n, y, ldy, K);
    else if (n == 2) hc2p_sk_shortlist_kernel<2><<<blocks, 256, (size_t)2 * K * 2, st>>>(W, sl_ids, V_sl, x, K, n, y, ldy, K);
    else if (n <= 4) hc2p_sk_shortlist_kernel<4><<<blocks, 256, (size_t)4 * K * 2, st>>>(W, sl_ids, V_sl, x, K, n, y, ldy, K);
    else             hc2p_sk_shortlist_kernel<8><<<blocks, 256, (size_t)8 * K * 2, st>>>(W, sl_ids, V_sl, x, K, n, y, ldy, K);
    return true;
}

// ==== ink/hc2dl (lever B8-3 HC2-DL, class B; lane B8): S5_K or S6_K rows straight on the blocks, any K % 256 == 0 ==============
// The decode of a value is the one of k_ink_sk_to_bf16 (S5_K: 4 low bits at [6 + idx/2], 1 high bit at [134 + idx/8];
// S6_K: 2 high bits at [134 + idx/4]); w = ((lo | hi << 4) - half) * D * (s_g / 255) in FP32 (no BF16 rounding of w).
// x is BF16 [n, ldx]; it is read through L1 (no shared stage), so K has no limit here. 4 rows a warp, 64 rows a block.
constexpr int HC2DL_S5 = 5;   // = FMT_S5_K of ink_cuda.cuh (checked at the call site)
constexpr int HC2DL_S6 = 6;   // = FMT_S6_K
template <int MR, int FMT>
__global__ void __launch_bounds__(256) hc2dl_sk_gemv_kernel(
    const uint8_t* __restrict__ W, const __nv_bfloat16* __restrict__ x, int ldx, int nr,
    float* __restrict__ y, int ldy, int V, int K) {
    constexpr int SB = (FMT == HC2DL_S5) ? 166 : 198;
    constexpr float HALF = (FMT == HC2DL_S5) ? 15.5f : 31.5f;
    const uint16_t* xb = reinterpret_cast<const uint16_t*>(x);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nsb = K >> 8;
    const size_t row_b = (size_t)nsb * SB;
#pragma unroll 1
    for (int gq = 0; gq < HC2P_GW; ++gq) {
        const int r0 = blockIdx.x * HC2P_RB + (gq * 8 + warp) * HC2P_RW;
        if (r0 >= V) break;   // warp-uniform
        float acc[HC2P_RW][MR];
#pragma unroll
        for (int q = 0; q < HC2P_RW; ++q)
#pragma unroll
            for (int r = 0; r < MR; ++r) acc[q][r] = 0.0f;
        for (int s = 0; s < nsb; ++s) {
            float w[HC2P_RW][8];
#pragma unroll
            for (int q = 0; q < HC2P_RW; ++q) {
                if (r0 + q < V) {   // warp-uniform
                    const uint8_t* blk = W + (size_t)(r0 + q) * row_b + (size_t)s * SB;
                    const uint8_t* pl  = blk + 6;
                    const float D   = hc2_f16_to_f32(reinterpret_cast<const uint16_t*>(blk)[0]);
                    const float sg  = (float)blk[2 + (lane >> 3)] * (1.0f / 255.0f);
                    const float eff = D * sg;
                    const uint32_t lo4 = hc2_ld32_u(pl + (lane << 2));
                    if constexpr (FMT == HC2DL_S5) {
                        const uint32_t hi1 = pl[128 + lane];
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const uint32_t lo = (lo4 >> ((j >> 1) * 8 + (j & 1) * 4)) & 0xFu;
                            const uint32_t hi = (hi1 >> j) & 0x1u;
                            w[q][j] = ((float)(lo | (hi << 4)) - HALF) * eff;
                        }
                    } else {
                        const uint16_t hi2 = *reinterpret_cast<const uint16_t*>(pl + 128 + (lane << 1));
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const uint32_t lo = (lo4 >> ((j >> 1) * 8 + (j & 1) * 4)) & 0xFu;
                            const uint32_t hi = (hi2 >> ((j >> 2) * 8 + (j & 3) * 2)) & 0x3u;
                            w[q][j] = ((float)(lo | (hi << 4)) - HALF) * eff;
                        }
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) w[q][j] = 0.0f;
                }
            }
#pragma unroll
            for (int r = 0; r < MR; ++r) {
                if (r < nr) {   // uniform
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xb + (size_t)r * ldx + s * 256 + lane * 8));
                    const uint16_t* h = reinterpret_cast<const uint16_t*>(&xv);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float xj = __uint_as_float((uint32_t)h[j] << 16);
#pragma unroll
                        for (int q = 0; q < HC2P_RW; ++q) acc[q][r] = fmaf(w[q][j], xj, acc[q][r]);
                    }
                }
            }
        }
#pragma unroll
        for (int q = 0; q < HC2P_RW; ++q)
#pragma unroll
            for (int r = 0; r < MR; ++r) acc[q][r] = hc2_warp_sum(acc[q][r]);
        if (lane == 0) {
#pragma unroll
            for (int q = 0; q < HC2P_RW; ++q) {
                if (r0 + q >= V) continue;
#pragma unroll
                for (int r = 0; r < MR; ++r) if (r < nr) y[(size_t)r * ldy + r0 + q] = acc[q][r];
            }
        }
    }
}

// ==== ink/hc2dl2: copy of hc2dl_sk_gemv_kernel (this tree's text); only HC2P_RW -> RW, HC2P_GW -> GW, HC2P_RB -> 8 RW GW
template <int MR, int FMT, int RW, int GW>
__global__ void __launch_bounds__(256) hc2dl_sk_gemv_kernel_o(
    const uint8_t* __restrict__ W, const __nv_bfloat16* __restrict__ x, int ldx, int nr,
    float* __restrict__ y, int ldy, int V, int K) {
    constexpr int SB = (FMT == HC2DL_S5) ? 166 : 198;
    constexpr float HALF = (FMT == HC2DL_S5) ? 15.5f : 31.5f;
    const uint16_t* xb = reinterpret_cast<const uint16_t*>(x);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nsb = K >> 8;
    const size_t row_b = (size_t)nsb * SB;
#pragma unroll 1
    for (int gq = 0; gq < GW; ++gq) {
        const int r0 = blockIdx.x * (8 * RW * GW) + (gq * 8 + warp) * RW;
        if (r0 >= V) break;   // warp-uniform
        float acc[RW][MR];
#pragma unroll
        for (int q = 0; q < RW; ++q)
#pragma unroll
            for (int r = 0; r < MR; ++r) acc[q][r] = 0.0f;
        for (int s = 0; s < nsb; ++s) {
            float w[RW][8];
#pragma unroll
            for (int q = 0; q < RW; ++q) {
                if (r0 + q < V) {   // warp-uniform
                    const uint8_t* blk = W + (size_t)(r0 + q) * row_b + (size_t)s * SB;
                    const uint8_t* pl  = blk + 6;
                    const float D   = hc2_f16_to_f32(reinterpret_cast<const uint16_t*>(blk)[0]);
                    const float sg  = (float)blk[2 + (lane >> 3)] * (1.0f / 255.0f);
                    const float eff = D * sg;
                    const uint32_t lo4 = hc2_ld32_u(pl + (lane << 2));
                    if constexpr (FMT == HC2DL_S5) {
                        const uint32_t hi1 = pl[128 + lane];
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const uint32_t lo = (lo4 >> ((j >> 1) * 8 + (j & 1) * 4)) & 0xFu;
                            const uint32_t hi = (hi1 >> j) & 0x1u;
                            w[q][j] = ((float)(lo | (hi << 4)) - HALF) * eff;
                        }
                    } else {
                        const uint16_t hi2 = *reinterpret_cast<const uint16_t*>(pl + 128 + (lane << 1));
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const uint32_t lo = (lo4 >> ((j >> 1) * 8 + (j & 1) * 4)) & 0xFu;
                            const uint32_t hi = (hi2 >> ((j >> 2) * 8 + (j & 3) * 2)) & 0x3u;
                            w[q][j] = ((float)(lo | (hi << 4)) - HALF) * eff;
                        }
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) w[q][j] = 0.0f;
                }
            }
#pragma unroll
            for (int r = 0; r < MR; ++r) {
                if (r < nr) {   // uniform
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xb + (size_t)r * ldx + s * 256 + lane * 8));
                    const uint16_t* h = reinterpret_cast<const uint16_t*>(&xv);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float xj = __uint_as_float((uint32_t)h[j] << 16);
#pragma unroll
                        for (int q = 0; q < RW; ++q) acc[q][r] = fmaf(w[q][j], xj, acc[q][r]);
                    }
                }
            }
        }
#pragma unroll
        for (int q = 0; q < RW; ++q)
#pragma unroll
            for (int r = 0; r < MR; ++r) acc[q][r] = hc2_warp_sum(acc[q][r]);
        if (lane == 0) {
#pragma unroll
            for (int q = 0; q < RW; ++q) {
                if (r0 + q >= V) continue;
#pragma unroll
                for (int r = 0; r < MR; ++r) if (r < nr) y[(size_t)r * ldy + r0 + q] = acc[q][r];
            }
        }
    }
}

// n rows of x (BF16, row stride K) -> y [n, ldy], in passes of 8 rows. false = nothing launched (the caller takes the shipped route).
// No device query and no attribute call (safe in a graph capture).
inline bool hc2dl_rows(const uint8_t* W, int fmt, const __nv_bfloat16* x, int n, float* y, int ldy, int V, int K, cudaStream_t st) {
    if (K <= 0 || (K % HC2_EL) != 0 || n <= 0 || V <= 0 || (fmt != HC2DL_S5 && fmt != HC2DL_S6)) return false;
    const int blocks = (V + HC2P_RB - 1) / HC2P_RB;
    for (int r0 = 0; r0 < n; r0 += 8) {
        const int nr = (n - r0 < 8) ? (n - r0) : 8;
        const __nv_bfloat16* xr = x + (size_t)r0 * K;
        float* yr = y + (size_t)r0 * ldy;
        if (fmt == HC2DL_S5) {
            if (nr == 1)      hc2dl_sk_gemv_kernel<1, HC2DL_S5><<<blocks, 256, 0, st>>>(W, xr, K, nr, yr, ldy, V, K);
            else if (nr == 2) hc2dl_sk_gemv_kernel<2, HC2DL_S5><<<blocks, 256, 0, st>>>(W, xr, K, nr, yr, ldy, V, K);
            else if (nr <= 4) hc2dl_sk_gemv_kernel<4, HC2DL_S5><<<blocks, 256, 0, st>>>(W, xr, K, nr, yr, ldy, V, K);
            else              hc2dl_sk_gemv_kernel<8, HC2DL_S5><<<blocks, 256, 0, st>>>(W, xr, K, nr, yr, ldy, V, K);
        } else {
            if (nr == 1)      hc2dl_sk_gemv_kernel<1, HC2DL_S6><<<blocks, 256, 0, st>>>(W, xr, K, nr, yr, ldy, V, K);
            else if (nr == 2) hc2dl_sk_gemv_kernel<2, HC2DL_S6><<<blocks, 256, 0, st>>>(W, xr, K, nr, yr, ldy, V, K);
            else if (nr <= 4) hc2dl_sk_gemv_kernel<4, HC2DL_S6><<<blocks, 256, 0, st>>>(W, xr, K, nr, yr, ldy, V, K);
            else              hc2dl_sk_gemv_kernel<8, HC2DL_S6><<<blocks, 256, 0, st>>>(W, xr, K, nr, yr, ldy, V, K);
        }
    }
    return true;
}

// ==== ink/hc2dl2 (INK_HC2DL2=1; class A): hc2dl_rows with fewer rows a CTA; no device query here (the caller gives the SM count)
// rows a CTA = the largest of 64, 32, 16, 8 with ceil(V / rows) >= sms; 8 if none. 64 = the parent kernel (RW 4, GW 2).
inline int hc2dl2_rb(int V, int sms) {
    for (int rb = 64; rb > 8; rb >>= 1) if ((V + rb - 1) / rb >= sms) return rb;
    return 8;
}
template <int RW, int GW>
inline void hc2dl2_launch(const uint8_t* W, int fmt, const __nv_bfloat16* xr, int nr, float* yr, int ldy, int V, int K, cudaStream_t st) {
    const int blocks = (V + 8 * RW * GW - 1) / (8 * RW * GW);
    if (fmt == HC2DL_S5) {
        if (nr == 1)      hc2dl_sk_gemv_kernel_o<1, HC2DL_S5, RW, GW><<<blocks, 256, 0, st>>>(W, xr, K, nr, yr, ldy, V, K);
        else if (nr == 2) hc2dl_sk_gemv_kernel_o<2, HC2DL_S5, RW, GW><<<blocks, 256, 0, st>>>(W, xr, K, nr, yr, ldy, V, K);
        else if (nr <= 4) hc2dl_sk_gemv_kernel_o<4, HC2DL_S5, RW, GW><<<blocks, 256, 0, st>>>(W, xr, K, nr, yr, ldy, V, K);
        else              hc2dl_sk_gemv_kernel_o<8, HC2DL_S5, RW, GW><<<blocks, 256, 0, st>>>(W, xr, K, nr, yr, ldy, V, K);
    } else {
        if (nr == 1)      hc2dl_sk_gemv_kernel_o<1, HC2DL_S6, RW, GW><<<blocks, 256, 0, st>>>(W, xr, K, nr, yr, ldy, V, K);
        else if (nr == 2) hc2dl_sk_gemv_kernel_o<2, HC2DL_S6, RW, GW><<<blocks, 256, 0, st>>>(W, xr, K, nr, yr, ldy, V, K);
        else if (nr <= 4) hc2dl_sk_gemv_kernel_o<4, HC2DL_S6, RW, GW><<<blocks, 256, 0, st>>>(W, xr, K, nr, yr, ldy, V, K);
        else              hc2dl_sk_gemv_kernel_o<8, HC2DL_S6, RW, GW><<<blocks, 256, 0, st>>>(W, xr, K, nr, yr, ldy, V, K);
    }
}
// false = nothing launched (the same conditions as hc2dl_rows, and sms > 0). rb_used: the rows a CTA.
inline bool hc2dl2_rows(const uint8_t* W, int fmt, const __nv_bfloat16* x, int n, float* y, int ldy, int V, int K, int sms,
                        cudaStream_t st, int* rb_used) {
    if (sms <= 0 || K <= 0 || (K % HC2_EL) != 0 || n <= 0 || V <= 0 || (fmt != HC2DL_S5 && fmt != HC2DL_S6)) return false;
    const int rb = hc2dl2_rb(V, sms);
    if (rb == 64) return false;   // the parent grid already fills the card: the parent path (hc2dl_rows) runs
    for (int r0 = 0; r0 < n; r0 += 8) {
        const int nr = (n - r0 < 8) ? (n - r0) : 8;
        const __nv_bfloat16* xr = x + (size_t)r0 * K;
        float* yr = y + (size_t)r0 * ldy;
        if (rb == 32)      hc2dl2_launch<4, 1>(W, fmt, xr, nr, yr, ldy, V, K, st);
        else if (rb == 16) hc2dl2_launch<2, 1>(W, fmt, xr, nr, yr, ldy, V, K, st);
        else               hc2dl2_launch<1, 1>(W, fmt, xr, nr, yr, ldy, V, K, st);
    }
    if (rb_used) *rb_used = rb;
    return true;
}

// ==== ink/m12 (INK_M12=1; class A): 9..16 head rows in ONE pass of hc2dl_sk_gemv_kernel<16, HC2DL_S6> (no shared x stage) ==========
// false = nothing launched (the caller keeps the parent path). x is BF16 [n, K] (ldx = K). No device query (safe in a graph capture).
inline bool hc2_m12_rows(const uint8_t* W, const __nv_bfloat16* x, int n, float* y, int ldy, int V, int K, cudaStream_t st) {
    if (n <= 8 || n > 16 || K <= 0 || (K % HC2_EL) != 0 || V <= 0) return false;
    hc2dl_sk_gemv_kernel<16, HC2DL_S6><<<(V + HC2P_RB - 1) / HC2P_RB, 256, 0, st>>>(W, x, K, n, y, ldy, V, K);
    return true;
}

// ==== ink/hc2pocc (INK_HC2POCC=1; class A): n <= 8 rows on hc2dl_sk_gemv_kernel<MR, HC2DL_S6> (bit-identical to hc2p) ========
// occ false: hc2_v4_rows(), the parent. No device query on the hc2dl path (safe in a graph capture).
inline bool hc2_occ_rows(bool occ, const uint8_t* W, const __nv_bfloat16* x, int n, float* y, int ldy, int V, int K, int mr_cap,
                         cudaStream_t st, int* mr_used = nullptr) {
    if (occ && n > 0 && n <= 8 && hc2dl_rows(W, HC2DL_S6, x, n, y, ldy, V, K, st)) { if (mr_used) *mr_used = 8; return true; }
    return hc2_v4_rows(W, x, n, y, ldy, V, K, mr_cap, st, mr_used);
}

}  // namespace hc2
