// engine/src/inkling2/cuda/ink_tcattn.cuh - tensor-core split-K decode/verify attention for the 8 global visits (lever TCATTN, class B; sm_80+)
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Ported from upstream Strata 0.1.71 commit 8db8753d5585 (engine/src/inkling2/cuda/ink_attn_tc.cuh:1-648).
// CLASS B: rounds Q to FP16, computes QK^T and PV via mma.m16n8k16.f32.f16.f16.f32, rounds probabilities * 2^15 to FP16.
// Zero __device__ globals (no SASS symbol shift).
#pragma once

#include "ink_attn.cuh"
#include "../ink_trace.h"
#include "../ink_tcattn_rule.h"   // one/b8 UB-T8: the host rule (selector value 2 = K8V8 / K8V4; fact pair.tcattn_min_ctx); unset = the parent
#include "../../one/opt/one_tcms_idx.hpp"   // one/gap-tcms: the row chunk of a forest (STRATA_ONE_TCMS=1; unset = no effect)
#include <atomic>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace strata::ink {
namespace ink_tcattn {

constexpr int kTile = 32;              // keys per tile
constexpr int kLd = 136;               // padded FP16 row stride (272 B): ldmatrix rows land on distinct banks
constexpr float kPScale = 32768.0f;    // 2^15, probabilities x kPScale go into the FP16 PV operand
constexpr int kMinSlice = 128;         // smallest key slice of a block (keys)
constexpr int kFlagNoBias = 1, kFlagNoSink = 2, kFlagBlockTail = 4;
constexpr int kFlagForest = 8;         // one/gap-tcms: rows of N sessions; slots[], q_pos[] - tree_dep[] per row; the chunk comes from slots[]
constexpr int kMaxSplits = 96;         // most slices of committed keys per KV head
constexpr int kSlots = kMaxSplits + 1; // + verify tail
#define INK_TC_NEGINF __int_as_float(0xff800000)

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
#define INK_TCATTN_NO_MMA 1
#endif

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
#ifdef INK_TCATTN_NO_MMA
    r[0] = r[1] = r[2] = r[3] = 0u; (void)p; __trap();
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
#endif
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
#ifdef INK_TCATTN_NO_MMA
    r[0] = r[1] = r[2] = r[3] = 0u; (void)p; __trap();
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
#endif
}

__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#ifdef INK_TCATTN_NO_MMA
    (void)c; (void)a; (void)b0; (void)b1; __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t pack_h2_sat(float lo, float hi) {
    return pack_h2(fminf(lo, 65504.0f), fminf(hi, 65504.0f));
}

__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t two) {
    const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(two & 0xFFFFu), __NV_E4M3);
    return (uint32_t)r.x | ((uint32_t)r.y << 16);
}

// UB-T8 (upstream 2ea6cff44, ink_attn_tc.cuh:87-110): INT8 and packed INT4 cells become exact integers in FP16. The V cells are pre-scaled
// (K8V8 by 4, K8V4 by 64) and the V scale is divided by the same factor, so p * v_sc * 2^15 stays under 65504 (a K8V4 scale amax / 7 would pass it at amax > 14).
__device__ __forceinline__ uint32_t s8x2_to_h2(uint32_t two) {
    return pack_h2((float)(int8_t)(two & 0xFFu), (float)(int8_t)((two >> 8) & 0xFFu));
}
__device__ __forceinline__ uint32_t s8x2_v4x_to_h2(uint32_t two) {
    return pack_h2((float)((int)(int8_t)(two & 0xFFu) * 4), (float)((int)(int8_t)((two >> 8) & 0xFFu) * 4));
}
__device__ __forceinline__ uint32_t u4x2_v64x_to_h2(uint32_t byte_val) {   // 2 biased nibbles [1..15] -> [-7..+7] x 64
    return pack_h2((float)(((int)(byte_val & 0xFu) - 8) * 64), (float)(((int)((byte_val >> 4) & 0xFu) - 8) * 64));
}

struct CellPtr {
    const uint8_t* k;
    const uint8_t* v;
    const float* ks;
    const float* vs;
};

__device__ __forceinline__ CellPtr cell_of(const InkKvVisitDesc& kv, int sl, int key, int kh) {
    const bool use_host = (kv.host_cap > 0 && key >= kv.dev_cap);
    const int stride = use_host ? kv.host_cap : (kv.host_cap > 0 ? kv.dev_cap : kv.cap_pos);
    const int pos_l = use_host ? (key - kv.dev_cap) : key;
    const size_t hbase = ((size_t)sl * stride + pos_l) * kInkKVHeads + kh;
    CellPtr c;
    if (kv.kv_fmt == 0) {
        c.k = reinterpret_cast<const uint8_t*>(use_host ? kv.h_k_f16 : kv.k_f16) + hbase * 256;
        c.v = reinterpret_cast<const uint8_t*>(use_host ? kv.h_v_f16 : kv.v_f16) + hbase * 256;
        c.ks = nullptr; c.vs = nullptr;
    } else if (kv.kv_fmt == 3) {   // K8V4: the V row of a head is 64 bytes (ink_kv_load4 in ink_attn.cuh)
        c.k = (use_host ? kv.h_k_f8 : kv.k_f8) + hbase * 128;
        c.v = (use_host ? kv.h_v_f8 : kv.v_f8) + hbase * 64;
        c.ks = (use_host ? kv.h_k_sc : kv.k_sc) + hbase;
        c.vs = (use_host ? kv.h_v_sc : kv.v_sc) + hbase;
    } else {
        c.k = (use_host ? kv.h_k_f8 : kv.k_f8) + hbase * 128;
        c.v = (use_host ? kv.h_v_f8 : kv.v_f8) + hbase * 128;
        c.ks = (use_host ? kv.h_k_sc : kv.k_sc) + hbase;
        c.vs = (use_host ? kv.h_v_sc : kv.v_sc) + hbase;
    }
    return c;
}

__host__ __device__ __forceinline__ int slice_len(int nc, int nsp) {
    int per = (nc + nsp - 1) / nsp;
    per = (per + kTile - 1) / kTile * kTile;
    return per < kMinSlice ? kMinSlice : per;
}

template <int FMT>
struct Fmt {
    static constexpr int kPieces = (FMT == 0) ? 16 : 8;
    static constexpr int kKeysPerPass = 128 / kPieces;
    static constexpr int kPasses = kTile / kKeysPerPass;
};

template <int FMT>
struct RawTile {
    uint4 k[Fmt<FMT>::kPasses];
    uint4 v[Fmt<FMT>::kPasses];
    float ks[Fmt<FMT>::kPasses];
    float vs[Fmt<FMT>::kPasses];
};

template <int FMT>
__device__ __forceinline__ void load_tile(RawTile<FMT>& t, const InkKvVisitDesc& kv, int sl, int kh, int tile_lo, int hi, int tid) {
    constexpr int P = Fmt<FMT>::kPieces, KPP = Fmt<FMT>::kKeysPerPass, NP = Fmt<FMT>::kPasses;
    const int piece = tid % P;
#pragma unroll
    for (int i = 0; i < NP; ++i) {
        const int j = tid / P + KPP * i;
        const int key = tile_lo + j;
        t.k[i] = make_uint4(0, 0, 0, 0);
        t.v[i] = make_uint4(0, 0, 0, 0);
        t.ks[i] = 0.0f;
        t.vs[i] = 0.0f;
        if (key < hi) {
            const CellPtr c = cell_of(kv, sl, key, kh);
            t.k[i] = __ldcs(reinterpret_cast<const uint4*>(c.k) + piece);
            if constexpr (FMT == 3) {   // 8 pieces of 8 V bytes
                const uint2 vp = __ldcs(reinterpret_cast<const uint2*>(c.v) + piece);
                t.v[i] = make_uint4(vp.x, vp.y, 0u, 0u);
            } else {
                t.v[i] = __ldcs(reinterpret_cast<const uint4*>(c.v) + piece);
            }
            if constexpr (FMT >= 1) {
                t.ks[i] = __ldg(c.ks);
                t.vs[i] = __ldg(c.vs);
            }
        }
    }
}

template <int FMT>
__device__ __forceinline__ void store_tile(const RawTile<FMT>& t, __half (*sk)[kLd], __half (*sv)[kLd], float* sks, float* svs, int tid) {
    constexpr int P = Fmt<FMT>::kPieces, KPP = Fmt<FMT>::kKeysPerPass, NP = Fmt<FMT>::kPasses;
    const int piece = tid % P;
#pragma unroll
    for (int i = 0; i < NP; ++i) {
        const int j = tid / P + KPP * i;
        if constexpr (FMT == 0) {
            *reinterpret_cast<uint4*>(&sk[j][piece * 8]) = t.k[i];
            *reinterpret_cast<uint4*>(&sv[j][piece * 8]) = t.v[i];
        } else if constexpr (FMT == 2 || FMT == 3) {   // UB-T8: INT8 K; V = INT8 x 4 (K8V8) or INT4 x 64 (K8V4)
            const uint32_t kw[4] = {t.k[i].x, t.k[i].y, t.k[i].z, t.k[i].w};
            uint32_t ko[8], vo[8];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                ko[2 * w] = s8x2_to_h2(kw[w]);
                ko[2 * w + 1] = s8x2_to_h2(kw[w] >> 16);
            }
            if constexpr (FMT == 2) {
                const uint32_t vw[4] = {t.v[i].x, t.v[i].y, t.v[i].z, t.v[i].w};   // SW2 (B8 minor 1): only the K8V8 branch reads it
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    vo[2 * w] = s8x2_v4x_to_h2(vw[w]);
                    vo[2 * w + 1] = s8x2_v4x_to_h2(vw[w] >> 16);
                }
            } else {
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    vo[b] = u4x2_v64x_to_h2((t.v[i].x >> (8 * b)) & 0xFFu);
                    vo[4 + b] = u4x2_v64x_to_h2((t.v[i].y >> (8 * b)) & 0xFFu);
                }
            }
            *reinterpret_cast<uint4*>(&sk[j][piece * 16]) = make_uint4(ko[0], ko[1], ko[2], ko[3]);
            *reinterpret_cast<uint4*>(&sk[j][piece * 16 + 8]) = make_uint4(ko[4], ko[5], ko[6], ko[7]);
            *reinterpret_cast<uint4*>(&sv[j][piece * 16]) = make_uint4(vo[0], vo[1], vo[2], vo[3]);
            *reinterpret_cast<uint4*>(&sv[j][piece * 16 + 8]) = make_uint4(vo[4], vo[5], vo[6], vo[7]);
            if (piece == 0) {
                sks[j] = t.ks[i];
                svs[j] = t.vs[i] * (FMT == 2 ? 0.25f : 0.015625f);
            }
        } else {
            const uint32_t kw[4] = {t.k[i].x, t.k[i].y, t.k[i].z, t.k[i].w};
            const uint32_t vw[4] = {t.v[i].x, t.v[i].y, t.v[i].z, t.v[i].w};
            uint32_t ko[8], vo[8];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                ko[2 * w] = e4m3x2_to_h2(kw[w]);
                ko[2 * w + 1] = e4m3x2_to_h2(kw[w] >> 16);
                vo[2 * w] = e4m3x2_to_h2(vw[w]);
                vo[2 * w + 1] = e4m3x2_to_h2(vw[w] >> 16);
            }
            *reinterpret_cast<uint4*>(&sk[j][piece * 16]) = make_uint4(ko[0], ko[1], ko[2], ko[3]);
            *reinterpret_cast<uint4*>(&sk[j][piece * 16 + 8]) = make_uint4(ko[4], ko[5], ko[6], ko[7]);
            *reinterpret_cast<uint4*>(&sv[j][piece * 16]) = make_uint4(vo[0], vo[1], vo[2], vo[3]);
            *reinterpret_cast<uint4*>(&sv[j][piece * 16 + 8]) = make_uint4(vo[4], vo[5], vo[6], vo[7]);
            if (piece == 0) {
                sks[j] = t.ks[i];
                svs[j] = t.vs[i];
            }
        }
    }
}

template <int NBUF>
struct alignas(16) TcSmem {
    __half k[NBUF][kTile][kLd];
    __half v[NBUF][kTile][kLd];
    float ks[NBUF][kTile];
    float vs[NBUF][kTile];
};

__device__ __forceinline__ void tail_rows(const float* q, const float* rel_table, const float* sinks, const int32_t* q_pos, const float* tree_k, const float* tree_v,
                                          const uint8_t* tree_anc, const uint8_t* tree_dep, int anc_stride, int chain_k, int flags, int kh, int r0, int nrows, float* part_m, float* part_l,
                                          float* part_o, int slots_per_head, int tail_slot) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp >= 3) return;
    const int tp0_c = chain_k > 0 ? q_pos[r0] : q_pos[0];
    const float scale = 0.08838834764831845f;
    for (int rr = 0; rr < nrows; ++rr) {
        const int m = r0 + rr;
        const int h = 3 * kh + warp;
        const int qp = (flags & kFlagNoBias) ? 0 : q_pos[m];
        const int dep = (flags & kFlagBlockTail) ? (nrows - 1) : (chain_k > 0 ? rr : (int)tree_dep[m]);
        const int tp0 = (flags & kFlagForest) ? ::strata::one::one_tcms_root(q_pos, tree_dep, m) : tp0_c;   // one/gap-tcms: each row has its own root
        const float* qh = q + ((size_t)m * kInkHeads + h) * kInkHeadDim;
        const float* rt = rel_table + ((size_t)m * kInkHeads + h) * (kInkRelExtent + 1);
        int node = 0;
        float s = INK_TC_NEGINF;
        const bool valid = lane <= dep;
        if (valid) {
            node = chain_k > 0 ? (r0 + lane) : (int)tree_anc[(size_t)m * anc_stride + lane];
            const float4* kp = reinterpret_cast<const float4*>(tree_k + ((size_t)node * kInkKVHeads + kh) * kInkHeadDim);
            const float4* q4 = reinterpret_cast<const float4*>(qh);
            float acc = 0.0f;
#pragma unroll 8
            for (int d4 = 0; d4 < kInkHeadDim / 4; ++d4) {
                const float4 a = __ldg(q4 + d4), b = kp[d4];
                acc = fmaf(a.x, b.x, acc); acc = fmaf(a.y, b.y, acc); acc = fmaf(a.z, b.z, acc); acc = fmaf(a.w, b.w, acc);
            }
            const int dist = min(max(qp - (tp0 + lane), 0), kInkRelExtent);
            s = acc * scale + ((flags & kFlagNoBias) ? 0.0f : rt[dist]);
        }
        const float sink = (flags & kFlagNoSink) ? INK_TC_NEGINF : sinks[(size_t)m * kInkHeads + h];
        float mx = fmaxf(s, sink);
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float p = valid ? __expf(s - mx) : 0.0f;
        float l = p;
#pragma unroll
        for (int o = 16; o; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
        if (!(flags & kFlagNoSink)) l += __expf(sink - mx);
        float4 acc4 = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int k = 0; k <= dep; ++k) {
            const float pk = __shfl_sync(0xffffffffu, p, k);
            const int nk = __shfl_sync(0xffffffffu, node, k);
            const float4 v4 = *reinterpret_cast<const float4*>(tree_v + ((size_t)nk * kInkKVHeads + kh) * kInkHeadDim + lane * 4);
            acc4.x = fmaf(pk, v4.x, acc4.x); acc4.y = fmaf(pk, v4.y, acc4.y); acc4.z = fmaf(pk, v4.z, acc4.z); acc4.w = fmaf(pk, v4.w, acc4.w);
        }
        const size_t idx = ((size_t)m * kInkHeads + h) * slots_per_head + tail_slot;
        if (lane == 0) { part_m[idx] = mx; part_l[idx] = l; }
        *reinterpret_cast<float4*>(part_o + idx * kInkHeadDim + lane * 4) = acc4;
    }
}

template <int FMT, int NBUF, int D>
__global__ void __launch_bounds__(128, 2) k_ink_attn_tc(
    const float* __restrict__ q,
    const float* __restrict__ rel_table,
    const float* __restrict__ sinks,
    InkKvVisitDesc kv,
    const int32_t* __restrict__ slots,
    int slot0,
    const int32_t* __restrict__ q_pos,
    const float* __restrict__ tree_k,
    const float* __restrict__ tree_v,
    const uint8_t* __restrict__ tree_anc,
    const uint8_t* __restrict__ tree_dep,
    int anc_stride,
    int chain_k,
    int flags,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int M, int rows_per_cta, int nslab, int nsp) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm = *reinterpret_cast<TcSmem<NBUF>*>(smem_raw);
    const bool tree = (tree_k != nullptr);
    const int kh = blockIdx.x, sp = blockIdx.y, grp = blockIdx.z;
    const bool forest = (flags & kFlagForest) != 0;   // one/gap-tcms
    int r0 = grp * rows_per_cta;
    int nrows = min(rows_per_cta, M - r0);
    if (forest) {   // one/gap-tcms: grid z = M; grp is a candidate first row. A CTA that starts no chunk leaves before any barrier.
        r0 = grp; nrows = 0;
        int n = 0;
        if (::strata::one::one_tcms_chunk(slots, grp, M, rows_per_cta, &n)) nrows = n;
    }
    if (nrows <= 0) return;
    const int slots_per_head = nsp + 1;
    if (sp == nsp) {
        if (tree) tail_rows(q, rel_table, sinks, q_pos, tree_k, tree_v, tree_anc, tree_dep, anc_stride, chain_k, flags, kh, r0, nrows, part_m, part_l, part_o, slots_per_head, nsp);
        return;
    }
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int sl = ((!tree || chain_k > 0 || forest) && slots) ? slots[r0] : slot0;   // one/gap-tcms: forest = the slot of the chunk
    int nc = forest ? ::strata::one::one_tcms_root(q_pos, tree_dep, r0)
                    : (((flags & kFlagBlockTail) || chain_k <= 0) ? (tree ? q_pos[0] : (q_pos[r0] + 1)) : q_pos[r0]);
    nc = min(nc, kv.cap_pos);
    const int per = slice_len(nc, nsp);
    const int lo = sp * per;
    const int hi = min(nc, lo + per);

    const int qrA = 16 * warp + (lane >> 2), qrB = qrA + 8;
    const bool compute = warp < nslab;
    const bool vA = compute && qrA < 3 * nrows, vB = compute && qrB < 3 * nrows;
    const int mA = r0 + qrA / 3, hA = 3 * kh + qrA % 3;
    const int mB = r0 + qrB / 3, hB = 3 * kh + qrB % 3;
    const size_t idxA = ((size_t)mA * kInkHeads + hA) * slots_per_head + sp;
    const size_t idxB = ((size_t)mB * kInkHeads + hB) * slots_per_head + sp;

    if (lo >= hi) {
        if (compute && (lane & 3) == 0) {
            if (vA) { part_m[idxA] = -1e30f; part_l[idxA] = 0.0f; }
            if (vB) { part_m[idxB] = -1e30f; part_l[idxB] = 0.0f; }
        }
        return;
    }

    const float scale = 0.08838834764831845f;
    const int c = lane & 3;
    uint32_t qf[8][4] = {};
    int qpA = 0, qpB = 0;
    const float *rtA = nullptr, *rtB = nullptr;
    float mrA = INK_TC_NEGINF, mrB = INK_TC_NEGINF, lrA = 0.0f, lrB = 0.0f;
    if (compute) {
        if (vA) {
            const float* qa = q + ((size_t)mA * kInkHeads + hA) * kInkHeadDim;
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const float2 f0 = *reinterpret_cast<const float2*>(qa + d * 16 + 2 * c);
                const float2 f1 = *reinterpret_cast<const float2*>(qa + d * 16 + 8 + 2 * c);
                qf[d][0] = pack_h2(f0.x, f0.y);
                qf[d][2] = pack_h2(f1.x, f1.y);
            }
            qpA = (flags & kFlagNoBias) ? 0 : q_pos[mA];
            rtA = rel_table ? rel_table + ((size_t)mA * kInkHeads + hA) * (kInkRelExtent + 1) : nullptr;
            if (!tree && sp == 0 && !(flags & kFlagNoSink)) { mrA = sinks[(size_t)mA * kInkHeads + hA]; lrA = (c == 0) ? 1.0f : 0.0f; }
        }
        if (vB) {
            const float* qb = q + ((size_t)mB * kInkHeads + hB) * kInkHeadDim;
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const float2 f0 = *reinterpret_cast<const float2*>(qb + d * 16 + 2 * c);
                const float2 f1 = *reinterpret_cast<const float2*>(qb + d * 16 + 8 + 2 * c);
                qf[d][1] = pack_h2(f0.x, f0.y);
                qf[d][3] = pack_h2(f1.x, f1.y);
            }
            qpB = (flags & kFlagNoBias) ? 0 : q_pos[mB];
            rtB = rel_table ? rel_table + ((size_t)mB * kInkHeads + hB) * (kInkRelExtent + 1) : nullptr;
            if (!tree && sp == 0 && !(flags & kFlagNoSink)) { mrB = sinks[(size_t)mB * kInkHeads + hB]; lrB = (c == 0) ? 1.0f : 0.0f; }
        }
    }
    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f; }

    int buf = 0;
    auto step = [&](RawTile<FMT>& raw, const int tile) {
        store_tile<FMT>(raw, sm.k[buf], sm.v[buf], sm.ks[buf], sm.vs[buf], tid);
        load_tile<FMT>(raw, kv, sl, kh, tile + D * kTile, hi, tid);
        __syncthreads();
        if (compute) {
            float sc[4][4];
#pragma unroll
            for (int n = 0; n < 4; ++n) { sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f; }
#pragma unroll
            for (int d = 0; d < 8; ++d) {
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b[4];
                    ldsm_x4(b, &sm.k[buf][8 * (2 * np + (lane >> 4)) + (lane & 7)][d * 16 + ((lane >> 3) & 1) * 8]);
                    mma16816(sc[2 * np], qf[d], b[0], b[1]);
                    mma16816(sc[2 * np + 1], qf[d], b[2], b[3]);
                }
            }
            float sA[4][2], sB[4][2];
            const bool no_bias = (flags & kFlagNoBias) != 0;
            const bool near_rows = !no_bias && ((vA && qpA - tile < kInkRelExtent + kTile) || (vB && qpB - tile < kInkRelExtent + kTile));
            const float tailA = (vA && !near_rows && !no_bias) ? rtA[kInkRelExtent] : 0.0f;
            const float tailB = (vB && !near_rows && !no_bias) ? rtB[kInkRelExtent] : 0.0f;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int j = 8 * n + 2 * c + e;
                    const int key = tile + j;
                    float ksc = 1.0f;
                    if constexpr (FMT >= 1) ksc = sm.ks[buf][j];
                    float a = sc[n][e] * (ksc * scale), b = sc[n][2 + e] * (ksc * scale);
                    if (key < hi) {
                        if (near_rows) {
                            if (vA) a += rtA[min(max(qpA - key, 0), kInkRelExtent)];
                            if (vB) b += rtB[min(max(qpB - key, 0), kInkRelExtent)];
                        } else { a += tailA; b += tailB; }
                    } else { a = INK_TC_NEGINF; b = INK_TC_NEGINF; }
                    sA[n][e] = vA ? a : INK_TC_NEGINF;
                    sB[n][e] = vB ? b : INK_TC_NEGINF;
                }
            }
            float mxA = INK_TC_NEGINF, mxB = INK_TC_NEGINF;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                mxA = fmaxf(mxA, fmaxf(sA[n][0], sA[n][1]));
                mxB = fmaxf(mxB, fmaxf(sB[n][0], sB[n][1]));
            }
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1)); mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1)); mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
            const float mnA = fmaxf(mrA, mxA), mnB = fmaxf(mrB, mxB);
            const float corA = (mnA == INK_TC_NEGINF) ? 1.0f : __expf(mrA - mnA);
            const float corB = (mnB == INK_TC_NEGINF) ? 1.0f : __expf(mrB - mnB);
            mrA = mnA; mrB = mnB;
            float pA[4][2], pB[4][2], suA = 0.0f, suB = 0.0f;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    pA[n][e] = (sA[n][e] == INK_TC_NEGINF) ? 0.0f : __expf(sA[n][e] - mnA);
                    pB[n][e] = (sB[n][e] == INK_TC_NEGINF) ? 0.0f : __expf(sB[n][e] - mnB);
                    suA += pA[n][e]; suB += pB[n][e];
                }
            }
            lrA = lrA * corA + suA;
            lrB = lrB * corB + suB;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= corA; acc[n][1] *= corA;
                acc[n][2] *= corB; acc[n][3] *= corB;
            }
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                float v0 = kPScale, v1 = kPScale, v2 = kPScale, v3 = kPScale;
                if constexpr (FMT >= 1) {
                    const float* svs = sm.vs[buf];
                    v0 = svs[16 * kk + 2 * c] * kPScale;     v1 = svs[16 * kk + 2 * c + 1] * kPScale;
                    v2 = svs[16 * kk + 8 + 2 * c] * kPScale; v3 = svs[16 * kk + 8 + 2 * c + 1] * kPScale;
                }
                uint32_t a[4];
                a[0] = pack_h2_sat(pA[2 * kk][0] * v0, pA[2 * kk][1] * v1);
                a[1] = pack_h2_sat(pB[2 * kk][0] * v0, pB[2 * kk][1] * v1);
                a[2] = pack_h2_sat(pA[2 * kk + 1][0] * v2, pA[2 * kk + 1][1] * v3);
                a[3] = pack_h2_sat(pB[2 * kk + 1][0] * v2, pB[2 * kk + 1][1] * v3);
#pragma unroll
                for (int np = 0; np < 8; ++np) {
                    uint32_t b[4];
                    ldsm_x4_t(b, &sm.v[buf][16 * kk + (lane & 15)][np * 16 + (lane >> 4) * 8]);
                    mma16816(acc[2 * np], a, b[0], b[1]);
                    mma16816(acc[2 * np + 1], a, b[2], b[3]);
                }
            }
        }
        if constexpr (NBUF == 1) __syncthreads();
        if constexpr (NBUF == 2) buf ^= 1;
    };

    RawTile<FMT> r0t, r1t, r2t;
    load_tile<FMT>(r0t, kv, sl, kh, lo, hi, tid);
    if constexpr (D >= 2) load_tile<FMT>(r1t, kv, sl, kh, lo + kTile, hi, tid);
    if constexpr (D >= 3) load_tile<FMT>(r2t, kv, sl, kh, lo + 2 * kTile, hi, tid);
    for (int tile = lo; tile < hi; tile += D * kTile) {
        step(r0t, tile);
        if constexpr (D >= 2) { if (tile + kTile < hi) step(r1t, tile + kTile); }
        if constexpr (D >= 3) { if (tile + 2 * kTile < hi) step(r2t, tile + 2 * kTile); }
    }

    if (compute) {
        lrA += __shfl_xor_sync(0xffffffffu, lrA, 1); lrA += __shfl_xor_sync(0xffffffffu, lrA, 2);
        lrB += __shfl_xor_sync(0xffffffffu, lrB, 1); lrB += __shfl_xor_sync(0xffffffffu, lrB, 2);
        const float inv_ps = 1.0f / kPScale;
        if (vA) {
            if (c == 0) { part_m[idxA] = mrA; part_l[idxA] = lrA; }
            float* o = part_o + idxA * kInkHeadDim;
#pragma unroll
            for (int n = 0; n < 16; ++n) *reinterpret_cast<float2*>(o + 8 * n + 2 * c) = make_float2(acc[n][0] * inv_ps, acc[n][1] * inv_ps);
        }
        if (vB) {
            if (c == 0) { part_m[idxB] = mrB; part_l[idxB] = lrB; }
            float* o = part_o + idxB * kInkHeadDim;
#pragma unroll
            for (int n = 0; n < 16; ++n) *reinterpret_cast<float2*>(o + 8 * n + 2 * c) = make_float2(acc[n][2] * inv_ps, acc[n][3] * inv_ps);
        }
    }
}

template <bool H2>
__global__ void __launch_bounds__(128) k_ink_tc_merge(
    const float* __restrict__ part_m, const float* __restrict__ part_l, const float* __restrict__ part_o, const float* __restrict__ gate_attn,
    float* __restrict__ out, __half2* __restrict__ out_h2, const int32_t* __restrict__ q_pos, bool tree, int chain_k, int flags, int cap_pos, int M, int nsp,
    const uint8_t* __restrict__ tree_dep) {   // one/gap-tcms: tree_dep is used with kFlagForest only
    const int h = blockIdx.x, m = blockIdx.y, d = threadIdx.x;
    if (h >= kInkHeads || m >= M) return;
    int nc = (flags & kFlagForest) ? ::strata::one::one_tcms_root(q_pos, tree_dep, m)   // one/gap-tcms
                                   : (((flags & kFlagBlockTail) || chain_k <= 0) ? (tree ? q_pos[0] : (q_pos[m] + 1)) : q_pos[m - m % chain_k]);
    nc = min(nc, cap_pos);
    const int per = slice_len(nc, nsp);
    const int n_act = (nc + per - 1) / per;
    const int count = n_act + (tree ? 1 : 0);
    const int slots = nsp + 1;
    const size_t base = ((size_t)m * kInkHeads + h) * slots;
    __shared__ float s_w[kMaxSplits + 1], s_l[kMaxSplits + 1];
    __shared__ int s_slot[kMaxSplits + 1];
    if (d < count) {
        const int slot = (d < n_act) ? d : nsp;
        s_slot[d] = slot;
        s_w[d] = part_m[base + slot];
        s_l[d] = part_l[base + slot];
    }
    __syncthreads();
    float mg = -1e30f;
    for (int t = 0; t < count; ++t) mg = fmaxf(mg, s_l[t] > 0.0f ? s_w[t] : -1e30f);
    float ls = 0.0f, acc = 0.0f;
    int t = 0;
    for (; t + 4 <= count; t += 4) {
        float w[4], o[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            w[u] = s_l[t + u] > 0.0f ? __expf(s_w[t + u] - mg) : 0.0f;
            o[u] = part_o[(base + s_slot[t + u]) * kInkHeadDim + d];
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) { ls += s_l[t + u] * w[u]; acc = fmaf(o[u], w[u], acc); }
    }
    for (; t < count; ++t) {
        const float w = s_l[t] > 0.0f ? __expf(s_w[t] - mg) : 0.0f;
        ls += s_l[t] * w;
        acc = fmaf(part_o[(base + s_slot[t]) * kInkHeadDim + d], w, acc);
    }
    float res = (ls > 0.0f) ? (acc / ls) : 0.0f;
    const size_t ob = ((size_t)m * kInkHeads + h) * kInkHeadDim + d;
    if (gate_attn) res *= 1.0f / (1.0f + __expf(-gate_attn[ob]));
    out[ob] = res;
    if constexpr (H2) {
        const float odd = __shfl_xor_sync(0xFFFFFFFFu, res, 1);
        if ((d & 1) == 0) out_h2[ob >> 1] = __floats2half2_rn(fminf(fmaxf(res, -65504.0f), 65504.0f), fminf(fmaxf(odd, -65504.0f), 65504.0f));
    }
}

inline bool dev_ok() {
    static int ok[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return false;
    if (ok[dev] == 0) {
        int major = 0;
        ok[dev] = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8) ? 1 : 2;
    }
    return ok[dev] == 1;
}

inline int splits_dev(int dev) {
    static int per_dev[16] = {};
    if (dev < 0 || dev >= 16) dev = 0;
    if (per_dev[dev] == 0) {
        int sms = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        int n = (sms * 2 * 2) / kInkKVHeads;
        const int ov = ink_trace::tcattn_splits();
        if (ov > 0) n = ov;
        per_dev[dev] = n < 16 ? 16 : (n > kMaxSplits ? kMaxSplits : n);
    }
    return per_dev[dev];
}

inline int splits_cur() {
    int dev = 0;
    cudaGetDevice(&dev);
    return splits_dev(dev);
}

template <int FMT, int NBUF, int D>
inline void launch_one(cudaStream_t st, const float* q, const float* rel, const float* sinks, const InkKvVisitDesc& kv, const int32_t* slots, int slot0, const int32_t* q_pos,
                       const float* tk, const float* tv, const uint8_t* anc, const uint8_t* dep, int anc_stride, float* pm, float* pl, float* po, int M,
                       int rows_per_cta, int nslab, int mode, int flags) {   // one/gap-tcms: flags
    constexpr size_t kSmem = sizeof(TcSmem<NBUF>);
    static std::atomic<bool> attr{false};
    const int nsp = splits_cur();
    if (!attr.exchange(true)) {
        cudaFuncSetAttribute(k_ink_attn_tc<FMT, NBUF, D>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem);
        cudaFuncAttributes a{};
        int regs = -1, loc = -1;
        if (cudaFuncGetAttributes(&a, k_ink_attn_tc<FMT, NBUF, D>) == cudaSuccess) {
            regs = a.numRegs; loc = (int)a.localSizeBytes;
        } else {
            (void)cudaGetLastError();
        }
        ink_trace::tcattn_rec(FMT, nsp, NBUF, D, M, mode, regs, loc, (int)kSmem);
    }
    const dim3 grid(kInkKVHeads, nsp + 1, (flags & kFlagForest) ? M : (M + rows_per_cta - 1) / rows_per_cta);   // one/gap-tcms: forest z = M candidate first rows
    k_ink_attn_tc<FMT, NBUF, D><<<grid, 128, kSmem, st>>>(q, rel, sinks, kv, slots, slot0, q_pos, tk, tv, anc, dep, anc_stride, 0, flags, pm, pl, po, M, rows_per_cta, nslab, nsp);
}

inline bool launch(cudaStream_t st, const float* q, const float* rel, const float* sinks, const InkKvVisitDesc& kv, const int32_t* slots, int slot0, const int32_t* q_pos,
                   const float* tk, const float* tv, const uint8_t* anc, const uint8_t* dep, int anc_stride, float* pm, float* pl, float* po, int M, int mode, bool forest = false) {   // one/gap-tcms: forest
    if (kv.is_swa || M < 1) return false;
    if (!dev_ok()) return false;
    // UB-T8: format 2 and 3 need INK_TCATTN=2; below pair.tcattn_min_ctx the old kernel keeps the global visits (default 0 = no gate).
    if (!tcattn_rule::allowed(ink_trace::tcattn_mode(), kv.kv_fmt, kv.cap_pos)) return false;
    const bool tree = (tk != nullptr);
    int nslab = 1, rows = 1;
    if (tree) {
        if (M <= 5) { nslab = 1; rows = 5; }
        else if (M <= 10) { nslab = 2; rows = 10; }
        else { nslab = 3; rows = 16; }
    }
    int flags = 0;
    if (forest) {   // one/gap-tcms: tree rows of N sessions. slots and dep are needed; the chunk is at most one_tcms_rows().
        if (!tree || slots == nullptr || dep == nullptr || M > 64) return false;
        nslab = 3; rows = ::strata::one::one_tcms_rows(); flags = kFlagForest;
        if (rows < 1) return false;
    }
    const int nbuf = ink_trace::tcattn_nbuf();
    const int depth = ink_trace::tcattn_depth();
#define INK_TCATTN_CASE(F, NB, DD)                                                                                                      \
    if (kv.kv_fmt == F && nbuf == NB && depth == DD) {                                                                                  \
        launch_one<F, NB, DD>(st, q, rel, sinks, kv, slots, slot0, q_pos, tk, tv, anc, dep, anc_stride, pm, pl, po, M, rows, nslab, mode, flags); \
        return true;                                                                                                                    \
    }
    INK_TCATTN_CASE(0, 2, 2) INK_TCATTN_CASE(0, 2, 1) INK_TCATTN_CASE(0, 2, 3) INK_TCATTN_CASE(0, 1, 2) INK_TCATTN_CASE(0, 1, 1) INK_TCATTN_CASE(0, 1, 3)
    INK_TCATTN_CASE(2, 2, 2) INK_TCATTN_CASE(2, 2, 1) INK_TCATTN_CASE(2, 2, 3) INK_TCATTN_CASE(2, 1, 2) INK_TCATTN_CASE(2, 1, 1) INK_TCATTN_CASE(2, 1, 3)
    INK_TCATTN_CASE(3, 2, 2) INK_TCATTN_CASE(3, 2, 1) INK_TCATTN_CASE(3, 2, 3) INK_TCATTN_CASE(3, 1, 2) INK_TCATTN_CASE(3, 1, 1) INK_TCATTN_CASE(3, 1, 3)
    INK_TCATTN_CASE(1, 2, 2) INK_TCATTN_CASE(1, 2, 1) INK_TCATTN_CASE(1, 2, 3) INK_TCATTN_CASE(1, 1, 2) INK_TCATTN_CASE(1, 1, 1) INK_TCATTN_CASE(1, 1, 3)
#undef INK_TCATTN_CASE
    return false;
}

inline void merge(cudaStream_t st, const float* pm, const float* pl, const float* po, const float* gate, float* out, const int32_t* q_pos, bool tree, int cap_pos, int M,
                  const uint8_t* forest_dep = nullptr) {   // one/gap-tcms: forest_dep != nullptr = the merge of a forest launch
    const dim3 grid(kInkHeads, M);
    k_ink_tc_merge<false><<<grid, 128, 0, st>>>(pm, pl, po, gate, out, nullptr, q_pos, tree, 0, forest_dep ? kFlagForest : 0, cap_pos, M, splits_cur(), forest_dep);
}

#undef INK_TC_NEGINF
}  // namespace ink_tcattn
}  // namespace strata::ink
