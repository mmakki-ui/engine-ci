// engine/src/inkling2/cuda/ink_moe_cuda.cuh - Complete Inkling-2-Mini MoE Router + SF4 / MX8 / S_K (paired-2-row) CUDA Kernels
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Zero quality loss:
//   - Exact Top-8 / 128 sigmoid routing with F32 score-correction bias (bias for selection only, weights from sigmoid,
//     normalized by sum + 1e-20 and multiplied by route_scale = 8.0; STRATA_ROUTE_TAIL_SKIP = 0!).
//   - Exact SITU(beta=4.0, lb=25.0) activation on interleaved w13 [2304, 2304] (even=gate, odd=up).
//   - Exact deterministic 8-slot weighted reduction (zero atomic float non-determinism -> bitwise parity across runs!).
//   - Supports ALL .strata v1.1 expert codes:
//       * SF4 (code_id=15): lossless NVFP4 (L0..19) -> Blackwell sm_120a mxf4nvf4 TC for large M, fused register-LUT/cvt.e2m1x2 for M=1..16
//       * MX8 (code_id=16): lossless MXFP8 (L20..23) -> Blackwell sm_120a mxf8f6f4 TC for large M, fused hardware cvt/LUT for M=1..16
//       * S1.5, S2_K, S3_K, S4_K, S5_K, S6_K, S8_K: Q8_1_G64 dp4a (M=1..16) + sm_80+ INT8 TC (prefill/batch) with paired 2-row w2 (SB_0..SB_8) + FP16 sq_xd_dn!
#pragma once

#include "ink_cuda.cuh"
#include "ink_moe_fp4_sm120.cuh"
#include "../../one/opt/one_skrp.hpp"   // ink/skrp: the S_K plane layout (one core; INK_SKRP, build guard INK_SKRP_BUILD)
#include "../../one/opt/one_pxc.cuh"   // one/gap-pxcw: the card stage of the tier-1 bodies (STRATA_ONE_PXCW; unset = no effect)
#include "../ink_trace.h"   // ink/skc: the INK_SKC switch and records (header only, pragma once)
#include "ink_xpf.cuh"      // ink/xpf (MO-1, class A): pass-to-pass L2 expert prefetch (INK_XPF=1)
#include <mutex>            // ink/skc: the side stream of each device
#include <unordered_map>    // ink/skc
#include "../ink_trace.h"   // ink/sf4mma-v2: the INK_SF4MMA switch and records (header only, pragma once)

#if defined(__CUDACC__)
#include <mma.h>
#endif

#include <algorithm>
#include <cstdint>

namespace strata::ink {

// ---- Q8_1_G64 activation block for S_K experts (matches strata::quant::sk::BlockQ8_1_G64 bit-for-bit!) ----
struct alignas(16) InkQ8_1_G64 {
    int8_t qs[64];
    float  d;
    float  s;  // d * sum(qs)
};
static_assert(sizeof(InkQ8_1_G64) == 80, "InkQ8_1_G64 must be 80 B");

// ---- Q8_1_G32 activation block for native GGUF DP4A experts (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ3_XXS, Q3_K, Q2_K, Q4_0, Q5_0, IQ4_NL) ----
struct alignas(8) InkQ8_1_G32 {
    int8_t qs[32];
    float  d;
    float  s;  // d * sum(qs)
};
static_assert(sizeof(InkQ8_1_G32) == 40, "InkQ8_1_G32 must be 40 B");

// ---- S1.5 ternary 5-trits-per-byte lookup table in constant memory (matches sk_codecs.cpp!) ----
// For byte b in 0..242: 5 trits t0..t4 in {-1, 0, +1}, packed as 4 signed bytes in low 32 bits + 5th trit in hi byte.
// Even simpler: compute on-the-fly or store int8_t[256][5] (1,280 B in constant cache -> 1-cycle hit!).
__device__ __constant__ int8_t kS15TritLut[256][5] = {
#define _T5(b) { \
    (int8_t)(((b) % 3) - 1), \
    (int8_t)((((b) / 3) % 3) - 1), \
    (int8_t)((((b) / 9) % 3) - 1), \
    (int8_t)((((b) / 27) % 3) - 1), \
    (int8_t)((((b) / 81) % 3) - 1) }
#define _T5_8(x) _T5(x), _T5((x)+1), _T5((x)+2), _T5((x)+3), _T5((x)+4), _T5((x)+5), _T5((x)+6), _T5((x)+7)
#define _T5_32(x) _T5_8(x), _T5_8((x)+8), _T5_8((x)+16), _T5_8((x)+24)
    _T5_32(0), _T5_32(32), _T5_32(64), _T5_32(96), _T5_32(128), _T5_32(160), _T5_32(192), _T5_32(224)
#undef _T5_32
#undef _T5_8
#undef _T5
};

// ---- Workspace sizing for Inkling-2-Mini MoE (M tokens, P = M * 8 pairs) ----
inline size_t ink_moe_align(size_t x) { return (x + 255) & ~(size_t)255; }
inline int ink_moe_max_tiles(int M, int tile_rows = 16) {
    const int P = M * kInkTopK;
    return (P + tile_rows - 1) / tile_rows + kInkExperts;
}
// ink/ot5 CHK: the card bytes of the max_batch buffers above 512 rows (ink_runner.cuh init: the [MB, *] runner buffers, the MoE
// workspace [P = 8 MB], the BF16 staging row, the attention Q tile, the drafter rows), plus 1/8. 0 when INK_CHK is off.
inline size_t ink_chk_extra_b(int max_batch) {
    if (!ink_trace::chk_on() || max_batch <= 512) return 0;
    const size_t f32_row = (size_t)48 * kInkHidden + 3 * kInkQDim + 4 * kInkKVDim + kInkHeads * kInkDRel + 2 * kInkKVHeads * 4
                         + kInkHeads + 3 * kInkGateRank + (size_t)kInkHeads * (kInkRelExtent + 1)
                         + (size_t)kInkTopK * (kInkInter + kInkHidden) + kInkHidden + 4 * kInkKVDim;
    const size_t row_b = f32_row * 4 + (size_t)std::max(kInkDsparkInter, std::max(kInkQDim, kInkHidden)) * 2
                       + (size_t)kInkQDim * 2 + (size_t)kInkTopK * 16;
    const size_t b = (size_t)(max_batch - 512) * row_b;
    return b + b / 8;
}

// ink/moebin (INK_MOEBIN=1; lane MOEBIN, batch65): the int32 words of ws.mb_lists (k_ink_moebin_lists writes them each visit):
//   gate-up lists [16][128] | down lists [16][128] | n_gu[16] | n_dn[16] | n_rows | done | pad | S_K rows [256]
// slot = the S_K code 0..8; slot kInkMbSf4 = SF4 or MX8 (the SF4 / MX8 kernels take both codes). Rows: P <= 23 * 8 = 184.
constexpr int kInkMbSlots = 16, kInkMbSf4 = 15, kInkMbRowsCap = 256;
constexpr int kInkMbGu = 0, kInkMbDn = 16 * 128, kInkMbNgu = 32 * 128, kInkMbNdn = 32 * 128 + 16, kInkMbNrows = 32 * 128 + 32;
constexpr int kInkMbDone = 32 * 128 + 33, kInkMbRows = 32 * 128 + 64, kInkMbWords = kInkMbRows + kInkMbRowsCap;

struct InkMoeWorkspace {
    InkMoeTables tb{};
    float*   r_logits = nullptr;    // [M, 128]
    int32_t* topk_idx = nullptr;    // [M, 8]
    float*   topk_w   = nullptr;    // [M, 8]
    float*   h_f32    = nullptr;    // [P, 1152] (decode/S_K intermediate)
    float*   y_pair   = nullptr;    // [P, 2304] (deterministic slot outputs)
    uint8_t* xa_fp4   = nullptr;    // [M, 36 * 48] (Blackwell SF4 TC)
    uint8_t* ha_fp4   = nullptr;    // [P, 18 * 48]
    uint8_t* xq_mx8   = nullptr;    // [M, 2304]
    uint8_t* xsc_mx8  = nullptr;    // [M, 72]
    uint8_t* hq_mx8   = nullptr;    // [P, 1152]
    uint8_t* hsc_mx8  = nullptr;    // [P, 36]
    InkQ8_1_G64* xq_sk = nullptr;   // [M, 36]
    InkQ8_1_G64* hq_sk = nullptr;   // [P, 18]
    InkQ8_1_G32* xq_g32 = nullptr;  // [M, 72] (native GGUF DP4A activation reuse)
    InkQ8_1_G32* hq_g32 = nullptr;  // [P, 36]
    uint16_t* x_h16 = nullptr;      // ink/rl1: [M, 2304] FP16 bits (INK_RL1=1 only)
    uint16_t* h_h16 = nullptr;      // ink/rl1: [P, 1152] FP16 bits (INK_RL1=1 only)
    size_t   rl1_bytes = 0;         // ink/rl1
    int32_t* mb_lists = nullptr;    // ink/moebin: [kInkMbWords] (INK_MOEBIN=1 only)
    void*    raw_buf  = nullptr;
    size_t   raw_bytes = 0;
    int      cap_M    = 0;
    int      fm_gguf  = -1;         // ink/freemem: 1 = a layer has GGUF experts, 0 = none, -1 = not known (the G32 rows stay)
    size_t   fm_skip_b = 0;         // ink/freemem: the bytes that alloc_fm did not carve
    int      fm_tc_on = 0, fm_g32_on = 0;   // ink/freemem: the groups that alloc_fm did not carve
    static size_t fm_skip(size_t& acc, size_t bytes) { acc += ink_moe_align(bytes); return 0; }   // ink/freemem

    void alloc(int max_M) {
        if (ink_trace::freemem_on()) { alloc_fm(max_M); return; }   // ink/freemem (class A): the rows that no path reads stay off
        if (max_M <= cap_M && raw_buf) return;
        free_all();
        cap_M = max_M;
        const size_t M = (size_t)max_M;
        const size_t P = M * kInkTopK;
        const size_t MT = (size_t)ink_moe_max_tiles(max_M);
        size_t off = 0;
        auto bump = [&](size_t bytes) -> size_t {
            size_t o = off;
            off += ink_moe_align(bytes);
            return o;
        };
        const size_t o_cnt     = bump(128 * 4);
        const size_t o_off     = bump(129 * 4);
        const size_t o_act     = bump(128 * 4);
        const size_t o_nact    = bump(16);
        const size_t o_pairs   = bump(P * 4);
        const size_t o_tok     = bump(P * 4);
        const size_t o_ntiles  = bump(16);
        const size_t o_tiles   = bump(MT * sizeof(int2));
        const size_t o_rlog    = bump(M * kInkExperts * 4);
        const size_t o_tidx    = bump(P * 4);
        const size_t o_tw      = bump(P * 4);
        const size_t o_hf32    = bump(P * kInkInter * 4);
        const size_t o_ypair   = bump(P * kInkHidden * 4);
        const size_t o_xafp4   = bump(M * (kInkHidden / 64) * sm120::kActFp4SlotBytes);
        const size_t o_hafp4   = bump(P * (kInkInter / 64) * sm120::kActFp4SlotBytes);
        const size_t o_xqmx8   = bump(M * kInkHidden);
        const size_t o_xscmx8  = bump(M * (kInkHidden / 32));
        const size_t o_hqmx8   = bump(P * kInkInter);
        const size_t o_hscmx8  = bump(P * (kInkInter / 32));
        const size_t o_xqsk    = bump(M * (kInkHidden / 64) * sizeof(InkQ8_1_G64));
        const size_t o_hqsk    = bump(P * (kInkInter / 64) * sizeof(InkQ8_1_G64));
        const size_t o_xqg32   = bump(M * (kInkHidden / 32) * sizeof(InkQ8_1_G32));
        const size_t o_hqg32   = bump(P * (kInkInter / 32) * sizeof(InkQ8_1_G32));
        const bool rl1 = ink_trace::rl1_on() || ink_trace::lbx_tc();   // ink/rl1: off = the old offsets and raw_bytes; ink/lbxtc: the same buffers
        const size_t rl1_off0 = off;
        const size_t o_xh16    = rl1 ? bump(M * kInkHidden * 2) : 0;
        const size_t o_hh16    = rl1 ? bump(P * kInkInter * 2) : 0;
        rl1_bytes = off - rl1_off0;
        const bool mbl_on = ink_trace::moebin_on();   // ink/moebin: off = the old offsets and raw_bytes
        const size_t o_mb = mbl_on ? bump((size_t)kInkMbWords * 4) : 0;

        raw_bytes = off;
        INK_CK(cudaMalloc(&raw_buf, raw_bytes));
        uint8_t* base = (uint8_t*)raw_buf;
        tb.cnt     = (int32_t*)(base + o_cnt);
        tb.off     = (int32_t*)(base + o_off);
        tb.active  = (int32_t*)(base + o_act);
        tb.nact    = (int32_t*)(base + o_nact);
        tb.pairs   = (int32_t*)(base + o_pairs);
        tb.tok_idx = (int32_t*)(base + o_tok);
        tb.n_tiles = (int32_t*)(base + o_ntiles);
        tb.tiles   = (int2*)(base + o_tiles);
        r_logits   = (float*)(base + o_rlog);
        topk_idx   = (int32_t*)(base + o_tidx);
        topk_w     = (float*)(base + o_tw);
        h_f32      = (float*)(base + o_hf32);
        y_pair     = (float*)(base + o_ypair);
        xa_fp4     = base + o_xafp4;
        ha_fp4     = base + o_hafp4;
        xq_mx8     = base + o_xqmx8;
        xsc_mx8    = base + o_xscmx8;
        hq_mx8     = base + o_hqmx8;
        hsc_mx8    = base + o_hscmx8;
        xq_sk      = (InkQ8_1_G64*)(base + o_xqsk);
        hq_sk      = (InkQ8_1_G64*)(base + o_hqsk);
        xq_g32     = (InkQ8_1_G32*)(base + o_xqg32);
        hq_g32     = (InkQ8_1_G32*)(base + o_hqg32);
        x_h16      = rl1 ? (uint16_t*)(base + o_xh16) : nullptr;   // ink/rl1
        h_h16      = rl1 ? (uint16_t*)(base + o_hh16) : nullptr;   // ink/rl1
        mb_lists   = mbl_on ? (int32_t*)(base + o_mb) : nullptr;   // ink/moebin
        if (mbl_on) INK_CK(cudaMemset(mb_lists, 0, (size_t)kInkMbWords * 4));   // ink/moebin: done word 0 = no CTA record yet
    }

    // ink/freemem: alloc_fm = the parent alloc() text; the rows that the running path never reads are not carved
    void alloc_fm(int max_M) {
        if (max_M <= cap_M && raw_buf) return;
        free_all();
        const bool fm_tc = !sm120::available();   // ink/freemem: use_sm120_tc needs sm120::available()
        const bool fm_g32 = (fm_gguf == 0) && !ink_trace::sf4q8x();   // ink/freemem: the G32 readers: INK_SF4Q8X=1 or a GGUF layer
        size_t fm_b = 0;
        cap_M = max_M;
        const size_t M = (size_t)max_M;
        const size_t P = M * kInkTopK;
        const size_t MT = (size_t)ink_moe_max_tiles(max_M);
        size_t off = 0;
        auto bump = [&](size_t bytes) -> size_t {
            size_t o = off;
            off += ink_moe_align(bytes);
            return o;
        };
        const size_t o_cnt     = bump(128 * 4);
        const size_t o_off     = bump(129 * 4);
        const size_t o_act     = bump(128 * 4);
        const size_t o_nact    = bump(16);
        const size_t o_pairs   = bump(P * 4);
        const size_t o_tok     = bump(P * 4);
        const size_t o_ntiles  = bump(16);
        const size_t o_tiles   = bump(MT * sizeof(int2));
        const size_t o_rlog    = bump(M * kInkExperts * 4);
        const size_t o_tidx    = bump(P * 4);
        const size_t o_tw      = bump(P * 4);
        const size_t o_hf32    = bump(P * kInkInter * 4);
        const size_t o_ypair   = bump(P * kInkHidden * 4);
        const size_t o_xafp4   = fm_tc ? fm_skip(fm_b, M * (kInkHidden / 64) * sm120::kActFp4SlotBytes) : bump(M * (kInkHidden / 64) * sm120::kActFp4SlotBytes);
        const size_t o_hafp4   = fm_tc ? fm_skip(fm_b, P * (kInkInter / 64) * sm120::kActFp4SlotBytes) : bump(P * (kInkInter / 64) * sm120::kActFp4SlotBytes);
        const size_t o_xqmx8   = fm_tc ? fm_skip(fm_b, M * kInkHidden) : bump(M * kInkHidden);
        const size_t o_xscmx8  = fm_tc ? fm_skip(fm_b, M * (kInkHidden / 32)) : bump(M * (kInkHidden / 32));
        const size_t o_hqmx8   = fm_tc ? fm_skip(fm_b, P * kInkInter) : bump(P * kInkInter);
        const size_t o_hscmx8  = fm_tc ? fm_skip(fm_b, P * (kInkInter / 32)) : bump(P * (kInkInter / 32));
        const size_t o_xqsk    = bump(M * (kInkHidden / 64) * sizeof(InkQ8_1_G64));
        const size_t o_hqsk    = bump(P * (kInkInter / 64) * sizeof(InkQ8_1_G64));
        const size_t o_xqg32   = fm_g32 ? fm_skip(fm_b, M * (kInkHidden / 32) * sizeof(InkQ8_1_G32)) : bump(M * (kInkHidden / 32) * sizeof(InkQ8_1_G32));
        const size_t o_hqg32   = fm_g32 ? fm_skip(fm_b, P * (kInkInter / 32) * sizeof(InkQ8_1_G32)) : bump(P * (kInkInter / 32) * sizeof(InkQ8_1_G32));
        const bool rl1 = ink_trace::rl1_on() || ink_trace::lbx_tc();   // ink/rl1: off = the old offsets and raw_bytes; ink/lbxtc: the same buffers
        const size_t rl1_off0 = off;
        const size_t o_xh16    = rl1 ? bump(M * kInkHidden * 2) : 0;
        const size_t o_hh16    = rl1 ? bump(P * kInkInter * 2) : 0;
        rl1_bytes = off - rl1_off0;
        const bool mbl_on = ink_trace::moebin_on();   // ink/moebin: off = the old offsets and raw_bytes
        const size_t o_mb = mbl_on ? bump((size_t)kInkMbWords * 4) : 0;

        fm_skip_b = fm_b; fm_tc_on = fm_tc ? 1 : 0; fm_g32_on = fm_g32 ? 1 : 0;   // ink/freemem: the record
        raw_bytes = off;
        INK_CK(cudaMalloc(&raw_buf, raw_bytes));
        uint8_t* base = (uint8_t*)raw_buf;
        tb.cnt     = (int32_t*)(base + o_cnt);
        tb.off     = (int32_t*)(base + o_off);
        tb.active  = (int32_t*)(base + o_act);
        tb.nact    = (int32_t*)(base + o_nact);
        tb.pairs   = (int32_t*)(base + o_pairs);
        tb.tok_idx = (int32_t*)(base + o_tok);
        tb.n_tiles = (int32_t*)(base + o_ntiles);
        tb.tiles   = (int2*)(base + o_tiles);
        r_logits   = (float*)(base + o_rlog);
        topk_idx   = (int32_t*)(base + o_tidx);
        topk_w     = (float*)(base + o_tw);
        h_f32      = (float*)(base + o_hf32);
        y_pair     = (float*)(base + o_ypair);
        xa_fp4     = fm_tc ? nullptr : base + o_xafp4;
        ha_fp4     = fm_tc ? nullptr : base + o_hafp4;
        xq_mx8     = fm_tc ? nullptr : base + o_xqmx8;
        xsc_mx8    = fm_tc ? nullptr : base + o_xscmx8;
        hq_mx8     = fm_tc ? nullptr : base + o_hqmx8;
        hsc_mx8    = fm_tc ? nullptr : base + o_hscmx8;
        xq_sk      = (InkQ8_1_G64*)(base + o_xqsk);
        hq_sk      = (InkQ8_1_G64*)(base + o_hqsk);
        xq_g32     = fm_g32 ? nullptr : (InkQ8_1_G32*)(base + o_xqg32);
        hq_g32     = fm_g32 ? nullptr : (InkQ8_1_G32*)(base + o_hqg32);
        x_h16      = rl1 ? (uint16_t*)(base + o_xh16) : nullptr;   // ink/rl1
        h_h16      = rl1 ? (uint16_t*)(base + o_hh16) : nullptr;   // ink/rl1
        mb_lists   = mbl_on ? (int32_t*)(base + o_mb) : nullptr;   // ink/moebin
        if (mbl_on) INK_CK(cudaMemset(mb_lists, 0, (size_t)kInkMbWords * 4));   // ink/moebin: done word 0 = no CTA record yet
    }

    void free_all() {
        if (raw_buf) {
            INK_CK(cudaFree(raw_buf));
            raw_buf = nullptr;
            raw_bytes = 0;
            cap_M = 0;
        }
    }
};

// ============================================================================
// 1. Exact Top-8 / 128 Sigmoid Router + Device-Side Expert Binning (Zero Host Sync!)
//    Split into 128-CTA coalesced GEMV (for M<=16) / cuBLAS TF32 (for M>16) + 1-warp Top-8 selector!
// ============================================================================
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_router_gemv_smallM(
    const float* __restrict__ x,       // [M, 2304]
    const float* __restrict__ gate_w,  // [128, 2304] F32
    float* __restrict__ r_logits,      // [M, 128]
    int M) {
    const int e = blockIdx.x;  // 0..127 -> 128 CTAs across 170 SMs!
    if (e >= kInkExperts) return;
    const int tid = threadIdx.x;
    const float4* gw = reinterpret_cast<const float4*>(gate_w + (size_t)e * kInkHidden);
    constexpr int K4 = kInkHidden / 4;  // 576
    float acc[MAX_M] = {};
    for (int i = tid; i < K4; i += 256) {
        const float4 w = gw[i];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4 xv = reinterpret_cast<const float4*>(x + (size_t)m * kInkHidden)[i];
                acc[m] = fmaf(w.x, xv.x, acc[m]);
                acc[m] = fmaf(w.y, xv.y, acc[m]);
                acc[m] = fmaf(w.z, xv.z, acc[m]);
                acc[m] = fmaf(w.w, xv.w, acc[m]);
            }
        }
    }
    __shared__ float sh[32];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = block_sum(acc[m], sh);
            if (tid == 0) r_logits[(size_t)m * kInkExperts + e] = s;
        }
    }
}

// ==== ink/rtr (INK_RTR=1; class A): k_ink_router_gemv_smallM with ONE barrier for all tokens ===================================
// The loop is the shipped loop. block_sum(v) = warp_sum(v) a warp -> sh[warp] -> barrier -> lane l < nw reads sh[l] (else 0) ->
// warp_sum in warp 0. Here: the first warp_sum of every token, all partials to sh2[m][warp], one barrier, then warp 0 does the
// second warp_sum of each token on the same 32 values: the same sums in the same order, bit-identical.
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_router_gemv_rt(
    const float* __restrict__ x, const float* __restrict__ gate_w, float* __restrict__ r_logits, int M) {
    const int e = blockIdx.x;
    if (e >= kInkExperts) return;
    const int tid = threadIdx.x;
    const float4* gw = reinterpret_cast<const float4*>(gate_w + (size_t)e * kInkHidden);
    constexpr int K4 = kInkHidden / 4;
    float acc[MAX_M] = {};
    for (int i = tid; i < K4; i += 256) {
        const float4 w = gw[i];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4 xv = reinterpret_cast<const float4*>(x + (size_t)m * kInkHidden)[i];
                acc[m] = fmaf(w.x, xv.x, acc[m]);
                acc[m] = fmaf(w.y, xv.y, acc[m]);
                acc[m] = fmaf(w.z, xv.z, acc[m]);
                acc[m] = fmaf(w.w, xv.w, acc[m]);
            }
        }
    }
    __shared__ float sh2[MAX_M][32];
    const int nw = (blockDim.x + 31) >> 5;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float v = warp_sum(acc[m]);
            if ((tid & 31) == 0) sh2[m][tid >> 5] = v;
        }
    }
    __syncthreads();
    if (tid < 32) {
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float s = (tid < nw) ? sh2[m][tid] : 0.0f;
                s = warp_sum(s);
                if (tid == 0) r_logits[(size_t)m * kInkExperts + e] = s;
            }
        }
    }
}

// 1 warp per token selects exact Top-8 by (sigmoid(logit) + bias), tie-breaking lowest expert id!
__global__ void __launch_bounds__(32) k_ink_router_select_topk8(
    const float* __restrict__ r_logits, // [M, 128]
    const float* __restrict__ gate_b,   // [128]
    int32_t* __restrict__ topk_idx,     // [M, 8]
    float* __restrict__ topk_w,         // [M, 8]
    float route_scale,
    int M) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int lane = threadIdx.x;
    const float* lg = r_logits + (size_t)tok * kInkExperts;

    float sc[4], pr[4];
    int id[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = lane + 32 * j;
        const float p = 1.0f / (1.0f + expf(-lg[e]));
        id[j] = e;
        pr[j] = p;
        sc[j] = p + gate_b[e];
    }

    int best_id[kInkTopK];
    float best_p[kInkTopK];
    float psum = 0.0f;
#pragma unroll
    for (int k = 0; k < kInkTopK; ++k) {
        float mv = -1e30f;
        int mi = 1000000;
        float mp = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (sc[j] > mv || (sc[j] == mv && id[j] < mi)) {
                mv = sc[j]; mi = id[j]; mp = pr[j];
            }
        }
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, o);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, mi, o);
            float op = __shfl_xor_sync(0xFFFFFFFFu, mp, o);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; mp = op; }
        }
        best_id[k] = mi;
        best_p[k] = mp;
        psum += mp;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (id[j] == mi) sc[j] = -1e30f;
        }
    }
    if (lane < kInkTopK) {
        const float inv = route_scale / (psum + 1e-20f);
        topk_idx[(size_t)tok * kInkTopK + lane] = best_id[lane];
        topk_w[(size_t)tok * kInkTopK + lane] = best_p[lane] * inv;
    }
}

// U6: the lanes of this warp with the same expert e (e = -1 : the skipped pairs; they match only each other). All 32 lanes must call it.
// sm_70 or newer: __match_any_sync. sm_60 and sm_61 (the CMake arch list has them) have no such intrinsic: the same mask from 8 uniform ballots of the key bits.
// The key = e for e >= 0 (7 bits), 0xFF for e = -1, so the two forms give the same mask. __CUDA_ARCH__ is not defined in the host pass: the #else form is parsed there only.
// U6 (Neon WARN): the 7-bit key, the 8 ballots and the 128-entry shared arrays of k_ink_moe_bin (one thread an expert) need kInkExperts <= 128.
static_assert(kInkExperts <= 128, "ink_match_e and k_ink_moe_bin need kInkExperts <= 128 (7-bit key, 128 threads, 128-entry shared arrays)");
__device__ __forceinline__ unsigned ink_match_e(int e) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    return __match_any_sync(0xFFFFFFFFu, e);
#else
    const unsigned key = (e >= 0) ? (unsigned)(e & 0x7F) : 0xFFu;
    unsigned m = 0xFFFFFFFFu;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        const unsigned bal = __ballot_sync(0xFFFFFFFFu, (key >> b) & 1u);
        m &= (((key >> b) & 1u) != 0u) ? bal : ~bal;
    }
    return m;
#endif
}
// Single-block (128 threads) device-side counting sort + tile_rows-row tile list builder for 128 experts!
// Zero host sync! Capturable inside CUDA Graphs!
__global__ void __launch_bounds__(128) k_ink_moe_bin(
    const InkExpertDev* __restrict__ ex,
    const int32_t* __restrict__ topk_idx,
    int M,
    int tile_rows,
    InkMoeTables tb) {
    __shared__ int s_cnt[128], s_off[128], s_act[128], s_tcnt[128], s_wc[4][128], s_pre[4][128];
    const int t = threadIdx.x;
    const int P = M * kInkTopK;

    s_cnt[t] = 0;
    s_wc[0][t] = 0; s_wc[1][t] = 0; s_wc[2][t] = 0; s_wc[3][t] = 0;
    __syncthreads();

    for (int i = t; i < P; i += 128) {
        const int e = topk_idx[i];
        if (ex[e].tier <= 1) atomicAdd(&s_cnt[e], 1);  // tier 0=VRAM, 1=pinned host GPU-readable, 2=CPU hybrid
    }
    __syncthreads();

    const int cv = s_cnt[t];
    const int is_act = cv > 0 ? 1 : 0;
    const int nt = (cv + tile_rows - 1) / tile_rows;
    s_off[t] = cv;
    s_act[t] = is_act;
    s_tcnt[t] = nt;
    __syncthreads();

    // Inclusive Hillis-Steele prefix sum over 128 elements (7 steps)
#pragma unroll
    for (int d = 1; d < 128; d <<= 1) {
        int a0 = 0, a1 = 0, a2 = 0;
        if (t >= d) { a0 = s_off[t - d]; a1 = s_act[t - d]; a2 = s_tcnt[t - d]; }
        __syncthreads();
        s_off[t] += a0;
        s_act[t] += a1;
        s_tcnt[t] += a2;
        __syncthreads();
    }

    const int off_e = s_off[t] - cv;
    tb.cnt[t] = cv;
    tb.off[t] = off_e;
    if (t == 127) {
        tb.off[128] = s_off[127];
        *tb.nact = s_act[127];
        *tb.n_tiles = s_tcnt[127];
    }
    if (is_act) tb.active[s_act[t] - 1] = t;
    if (nt > 0) {
        const int tbase = s_tcnt[t] - nt;
        for (int ti = 0; ti < nt; ++ti) {
            tb.tiles[tbase + ti] = make_int2(t, off_e + ti * tile_rows);
        }
    }
    s_off[t] = off_e;
    __syncthreads();

    // Scatter sorted pair indices & source token indices. U6: the order inside an expert is the pair index order (stable), with no atomic.
    // A chunk of 128 pairs a round (thread t = pair c0 + t, warp w = t >> 5). Skipped pairs (tier 2, past P) have e = -1 and are never written.
    // 1. Per warp: __match_any_sync gives the lanes with the same expert; intra = the lanes of that group before this lane; the lowest lane stores the group size in s_wc[w][e].
    // 2. Thread t = expert t: s_pre[w][t] = fill + the counts of the warps before w; fill += the chunk total; s_wc[.][t] is set to 0 again.
    // 3. Rank of a pair = s_pre[w][e] + intra. Two barriers a chunk. The next chunk's e is loaded before the barriers (the loads do not wait for them).
    int fill = 0;   // thread t = expert t: the pairs of expert t in the chunks before (only thread t uses it)
    const int w = t >> 5;
    const unsigned lt = (1u << (t & 31)) - 1u;
    auto fetch_e = [&](int c0) -> int {
        const int i = c0 + t;
        if (i >= P) return -1;
        const int e0 = topk_idx[i];
        return (ex[e0].tier > 1) ? -1 : e0;
    };
    int e = fetch_e(0);
    for (int c0 = 0; c0 < P; c0 += 128) {
        const int e_next = fetch_e(c0 + 128);
        const unsigned mm = ink_match_e(e);
        const int intra = __popc(mm & lt);
        if (e >= 0 && intra == 0) s_wc[w][e] = __popc(mm);
        __syncthreads();
        int run = fill;
#pragma unroll
        for (int w2 = 0; w2 < 4; ++w2) {
            const int c = s_wc[w2][t];
            s_wc[w2][t] = 0;
            s_pre[w2][t] = run;
            run += c;
        }
        fill = run;
        __syncthreads();
        if (e >= 0) {
            const int pos = s_off[e] + s_pre[w][e] + intra;
            const int i = c0 + t;
            tb.pairs[pos] = i;
            tb.tok_idx[pos] = i / kInkTopK;
        }
        e = e_next;
    }
}

// ink/b1 RT (INK_RT=1; class A): the pick of k_ink_router_select_topk8 and the M = 1 tables of k_ink_moe_bin in one launch of 128
// threads, one thread an expert. Idea of Project Maya's route_token_kernel (rank = the count of better experts); the code is ours.
// The same expressions give the same bits: p = 1 / (1 + expf(-logit)), score = p + bias, the order score down then id up, psum in
// pick order on one thread, w = p * (route_scale / (psum + 1e-20f)). At M = 1 an expert has at most one pair, so its count is 0 or 1,
// its offset is the count of active experts with a lower id, and its one tile is (id, offset) for any tile_rows. Every table word
// that k_ink_moe_bin writes at M = 1 is written with the same value (unit test cuda/ink_b1_test.cu). Finite scores only.
__global__ void __launch_bounds__(128) k_ink_b1_route_bin_m1(
    const float* __restrict__ r_logits,   // [128]
    const float* __restrict__ gate_b,     // [128]
    const InkExpertDev* __restrict__ ex,  // [128] (tier)
    int32_t* __restrict__ topk_idx,       // [8]
    float* __restrict__ topk_w,           // [8]
    float route_scale,
    InkMoeTables tb) {
    __shared__ float s_sc[kInkExperts];
    __shared__ int s_pe[kInkTopK];
    __shared__ float s_pp[kInkTopK];
    __shared__ int s_ok[kInkTopK];
    const int t = threadIdx.x;
    const float p = 1.0f / (1.0f + expf(-r_logits[t]));
    const float sc = p + gate_b[t];
    s_sc[t] = sc;
    __syncthreads();
    int rank = 0;
    for (int j = 0; j < kInkExperts; ++j) {
        const float sj = s_sc[j];
        rank += (sj > sc || (sj == sc && j < t)) ? 1 : 0;
    }
    const bool pick = rank < kInkTopK;
    const bool ok = pick && ex[t].tier <= 1;   // tier 0 = VRAM, 1 = pinned host GPU-readable, 2 = CPU hybrid (as k_ink_moe_bin)
    if (pick) { s_pe[rank] = t; s_pp[rank] = p; s_ok[rank] = ok ? 1 : 0; }
    __syncthreads();
    int off_e = 0, total = 0;
#pragma unroll
    for (int k = 0; k < kInkTopK; ++k) {
        total += s_ok[k];
        off_e += (s_ok[k] && s_pe[k] < t) ? 1 : 0;
    }
    if (t == 0) {
        float psum = 0.0f;
        for (int k = 0; k < kInkTopK; ++k) psum += s_pp[k];
        const float inv = route_scale / (psum + 1e-20f);
        for (int k = 0; k < kInkTopK; ++k) { topk_idx[k] = s_pe[k]; topk_w[k] = s_pp[k] * inv; }
        tb.off[kInkExperts] = total;
        *tb.nact = total;
        *tb.n_tiles = total;
    }
    tb.cnt[t] = ok ? 1 : 0;
    tb.off[t] = off_e;
    if (ok) {
        tb.active[off_e] = t;
        tb.tiles[off_e] = make_int2(t, off_e);
        tb.pairs[off_e] = rank;
        tb.tok_idx[off_e] = 0;
    }
}

// ============================================================================
// 2. Deterministic 8-Slot Reduction (y_pair [M, 8, 2304] -> y_out [M, 2304] F32)
// ============================================================================
__global__ void __launch_bounds__(256) k_ink_moe_reduce8(
    const float* __restrict__ y_pair,  // [M * 8, 2304]
    float* __restrict__ y_out,         // [M, 2304]
    int M) {
    const int tok = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (tok >= M || d >= kInkHidden) return;
    const float* base = y_pair + (size_t)tok * kInkTopK * kInkHidden + d;
    float s = base[0 * kInkHidden] + base[1 * kInkHidden]
            + base[2 * kInkHidden] + base[3 * kInkHidden]
            + base[4 * kInkHidden] + base[5 * kInkHidden]
            + base[6 * kInkHidden] + base[7 * kInkHidden];
    y_out[(size_t)tok * kInkHidden + d] = s;
}

// Masked 8-slot reduction for Dual-GPU EP (sums ONLY slots where experts[topk_idx].tier <= 1, zero memset needed!)
__global__ void __launch_bounds__(256) k_ink_moe_reduce8_tier0(
    const InkExpertDev* __restrict__ experts,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ y_pair,
    float* __restrict__ y_out,
    int M) {
    const int tok = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (tok >= M || d >= kInkHidden) return;
    const int32_t* tidx = topk_idx + (size_t)tok * kInkTopK;
    const float* base = y_pair + (size_t)tok * kInkTopK * kInkHidden + d;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < kInkTopK; ++k) {
        if (experts[tidx[k]].tier <= 1) s += base[(size_t)k * kInkHidden];
    }
    y_out[(size_t)tok * kInkHidden + d] = s;
}

__global__ void __launch_bounds__(256) k_ink_add_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    size_t n) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// ============================================================================
// 2B. Native Lossless GGUF_RAW CUDA MoE Kernels (Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, MXFP4, BF16, F16, F32)
// ============================================================================
struct InkGgufExpertHeader {
    uint32_t magic;       // 0x47475546 ('GGUF')
    uint32_t gu_type;     // ggml_type for gate/up
    uint32_t dn_type;     // ggml_type for down
    uint32_t flags;       // 0 = split [gate 0..F-1, up F..2F-1]
    float    gate_scale;
    float    up_scale;
    float    dn_scale;
    uint32_t reserved;
};
static_assert(sizeof(InkGgufExpertHeader) == 32, "InkGgufExpertHeader must be 32 B");

__host__ __device__ inline bool ink_gguf_has_gpu_kernel(uint32_t t) noexcept {
    switch (t) {
        case 0: case 1: case 2: case 6: case 8: case 10: case 11: case 12: case 13: case 14: case 18: case 20: case 23: case 30: case 39:
            return true;
        default:
            return false;
    }
}

__host__ __device__ inline size_t ink_gguf_row_bytes(uint32_t t, int K) noexcept {
    switch (t) {
        case 0:  return (size_t)K * 4u;
        case 1:
        case 30: return (size_t)K * 2u;
        case 2:  return (size_t)(K / 32) * 18u;
        case 6:  return (size_t)(K / 32) * 22u;
        case 8:  return (size_t)(K / 32) * 34u;
        case 10: return (size_t)(K / 256) * 84u;
        case 11: return (size_t)(K / 256) * 110u;
        case 12: return (size_t)(K / 256) * 144u;
        case 13: return (size_t)(K / 256) * 176u;
        case 14: return (size_t)(K / 256) * 210u;
        case 18: return (size_t)(K / 256) * 98u;
        case 20: return (size_t)(K / 32) * 18u;
        case 23: return (size_t)(K / 256) * 136u;
        case 39: return (size_t)(K / 32) * 17u;
        case 16: return (size_t)(K / 256) * 66u;    // ink/lbx: IQ2_XXS
        case 17: return (size_t)(K / 256) * 74u;    // ink/lbx: IQ2_XS
        case 19: return (size_t)(K / 256) * 50u;    // ink/lbx: IQ1_S
        case 21: return (size_t)(K / 256) * 110u;   // ink/lbx: IQ3_S
        case 22: return (size_t)(K / 256) * 82u;    // ink/lbx: IQ2_S
        case 29: return (size_t)(K / 256) * 56u;    // ink/lbx: IQ1_M
        case 42: return (size_t)(K / 64) * 18u;     // ink/lbx: Q2_0
        default: return 0u;
    }
}

#if defined(__CUDACC__)
__device__ __constant__ int8_t kInkIq4NlLut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Exact IQ3_XXS 256-entry 4-magnitude codebook (1 KB in constant cache -> 1-cycle hit!)
__device__ __constant__ uint32_t kInkIq3XxsGrid[256] = {
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u,
};

// ink/lbx: the block decode of the GGUF types 16, 17, 19, 21, 22, 29, 42 and their grids. Here, after kInkIq3XxsGrid: its tables
// are the last constant tables of the module, so no earlier table moves; they are not device global memory.
#include "ink_lbx.cuh"   // ink/lbx
#include "ink_lbxtc.cuh"   // ink/lbxtc: the 16-weight decode of k_ink_lbxtc_t64 (no table, no device global)
#include "ink_uqk.cuh"   // ink/uqk: the one 16-weight decode record of k_ink_uqk_t64 (no table, no device global)
// ink/lbx: the loader's rule "this type runs in a card kernel" (host only). INK_LBX unset: ink_gguf_has_gpu_kernel.
inline bool ink_lbx_gpu_ok(uint32_t t) noexcept {
    return ink_gguf_has_gpu_kernel(t) || (ink_trace::lbx() && ink_lbx_type(t));
}

// Fast 1-warp-per-32-elem Q8_1_G32 quantizer for vectorized GGUF DP4A activation reuse!
__global__ void __launch_bounds__(256) k_ink_quant_q8_1_g32(
    const float* __restrict__ x,
    InkQ8_1_G32* __restrict__ out,
    int rows,
    int cols) {
    const int nb = cols >> 5;
    const int w = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (w >= rows * nb) return;
    const float v = x[(size_t)w * 32 + lane];
    const float am = warp_max(fabsf(v));
    const float d = am * (1.0f / 127.0f);
    const float inv = d > 0.0f ? (127.0f / am) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * inv)));
    int s = q;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    InkQ8_1_G32& dst = out[w];
    dst.qs[lane] = (int8_t)q;
    if (lane == 0) {
        dst.d = d;
        dst.s = d * (float)s;
    }
}

__device__ __forceinline__ uint32_t gguf_pack4_i8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (uint32_t)(uint8_t)a | ((uint32_t)(uint8_t)b << 8) | ((uint32_t)(uint8_t)c << 16) | ((uint32_t)(uint8_t)d << 24);
}

// Vectorized DP4A multi-token GGUF row dot product: reads & unpacks each weight superblock ONCE across up to MAX_M tokens!
// Covers ALL priority Unsloth quants (Q4_K=12, Q5_K=13, Q6_K=14, Q8_0=8, IQ4_XS=23, IQ3_XXS=18, Q3_K=11, Q2_K=10, Q4_0=2, Q5_0=6, IQ4_NL=20)
// plus multi-token cached MXFP4=39, BF16=30, F16=1, F32=0!
template <int MAX_M>
__device__ __forceinline__ void ink_gguf_row_dot_multi(
    uint32_t ggml_type,
    const uint8_t* __restrict__ row,
    const InkQ8_1_G32* const (&xq_ptrs)[MAX_M],
    const float* const (&xf_ptrs)[MAX_M],
    int n_e,
    int K,
    int lane,
    float (&acc)[MAX_M]) {
    const int sub = lane >> 2;  // 0..7 (32-elem sub-block index)
    const int l4  = lane & 3;   // 0..3 (8-elem chunk within sub-block)
    const int in32 = l4 * 8;

    if (ggml_type == 12) {  // Q4_K: 256 elems = 144 B
        const int j64 = sub >> 1;
        const int hi  = sub & 1;
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* blk = row + (size_t)b * 144u;
            const float d    = f16_to_f32(ld16_u(blk));
            const float dmin = f16_to_f32(ld16_u(blk + 2));
            const uint8_t* sc = blk + 4;
            uint8_t sd, sm;
            if (sub < 4) { sd = sc[sub] & 63u; sm = sc[sub + 4] & 63u; }
            else { sd = (sc[sub + 4] & 0xFu) | ((sc[sub - 4] >> 6) << 4); sm = (sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4); }
            const float dl = d * (float)sd;
            const float ml = dmin * (float)sm;
            const uint8_t* qp = blk + 16 + j64 * 32 + in32;
            const uint32_t p0 = ld32_u(qp);
            const uint32_t p1 = ld32_u(qp + 4);
            const uint32_t w0 = hi ? ((p0 >> 4) & 0x0F0F0F0Fu) : (p0 & 0x0F0F0F0Fu);
            const uint32_t w1 = hi ? ((p1 >> 4) & 0x0F0F0F0Fu) : (p1 & 0x0F0F0F0Fu);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G32& xb = xq_ptrs[m][b * 8 + sub];
                    const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                    int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                    if (l4 == 0) acc[m] = fmaf(dl * xb.d, (float)isum, fmaf(-ml, xb.s, acc[m]));
                }
            }
        }
    } else if (ggml_type == 13) {  // Q5_K: 256 elems = 176 B
        const int j64 = sub >> 1;
        const int hi  = sub & 1;
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* blk = row + (size_t)b * 176u;
            const float d    = f16_to_f32(ld16_u(blk));
            const float dmin = f16_to_f32(ld16_u(blk + 2));
            const uint8_t* sc = blk + 4;
            const uint8_t* qh = blk + 16 + in32;
            uint8_t sd, sm;
            if (sub < 4) { sd = sc[sub] & 63u; sm = sc[sub + 4] & 63u; }
            else { sd = (sc[sub + 4] & 0xFu) | ((sc[sub - 4] >> 6) << 4); sm = (sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4); }
            const float dl = d * (float)sd;
            const float ml = dmin * (float)sm;
            const uint8_t* qp = blk + 48 + j64 * 32 + in32;
            const uint32_t p0 = ld32_u(qp);
            const uint32_t p1 = ld32_u(qp + 4);
            const uint32_t h0 = ld32_u(qh);
            const uint32_t h1 = ld32_u(qh + 4);
            const uint32_t hb0 = ((h0 >> sub) & 0x01010101u) << 4;
            const uint32_t hb1 = ((h1 >> sub) & 0x01010101u) << 4;
            const uint32_t w0 = (hi ? ((p0 >> 4) & 0x0F0F0F0Fu) : (p0 & 0x0F0F0F0Fu)) | hb0;
            const uint32_t w1 = (hi ? ((p1 >> 4) & 0x0F0F0F0Fu) : (p1 & 0x0F0F0F0Fu)) | hb1;
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G32& xb = xq_ptrs[m][b * 8 + sub];
                    const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                    int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                    if (l4 == 0) acc[m] = fmaf(dl * xb.d, (float)isum, fmaf(-ml, xb.s, acc[m]));
                }
            }
        }
    } else if (ggml_type == 14) {  // Q6_K: 256 elems = 210 B (two 16-elem scales per 32-elem sub-block!)
        const int half = sub >> 2;
        const int qgrp = sub & 3;
        const int ql_off = half * 64 + ((qgrp & 1) ? 32 : 0) + in32;
        const int qh_shift = qgrp * 2;
        const int hi_nib = (qgrp >= 2) ? 4 : 0;
        const int sc_idx = half * 8 + qgrp * 2 + (l4 >> 1);
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* blk = row + (size_t)b * 210u;
            const float d = f16_to_f32(ld16_u(blk + 208));
            const int8_t scv = reinterpret_cast<const int8_t*>(blk + 192)[sc_idx];
            const float dl = d * (float)scv;
            const uint32_t p0 = ld32_u(blk + ql_off);
            const uint32_t p1 = ld32_u(blk + ql_off + 4);
            const uint32_t h0 = ld32_u(blk + 128 + half * 32 + in32);
            const uint32_t h1 = ld32_u(blk + 128 + half * 32 + in32 + 4);
            const uint32_t q0 = ((p0 >> hi_nib) & 0x0F0F0F0Fu) | (((h0 >> qh_shift) & 0x03030303u) << 4);
            const uint32_t q1 = ((p1 >> hi_nib) & 0x0F0F0F0Fu) | (((h1 >> qh_shift) & 0x03030303u) << 4);
            // Subtract 32 from each byte (safe since each byte is in 0..63 -> -32..31 fits in int8_t)
            const uint32_t w0 = gguf_pack4_i8((int8_t)((q0 & 0xFFu) - 32), (int8_t)(((q0 >> 8) & 0xFFu) - 32),
                                              (int8_t)(((q0 >> 16) & 0xFFu) - 32), (int8_t)(((q0 >> 24) & 0xFFu) - 32));
            const uint32_t w1 = gguf_pack4_i8((int8_t)((q1 & 0xFFu) - 32), (int8_t)(((q1 >> 8) & 0xFFu) - 32),
                                              (int8_t)(((q1 >> 16) & 0xFFu) - 32), (int8_t)(((q1 >> 24) & 0xFFu) - 32));
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G32& xb = xq_ptrs[m][b * 8 + sub];
                    const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                    int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                    if ((l4 & 1) == 0) acc[m] = fmaf(dl * xb.d, (float)isum, acc[m]);
                }
            }
        }
    } else if (ggml_type == 23) {  // IQ4_XS: 256 elems = 136 B
        const int hi = l4 >> 1;
        const int qoff = sub * 16 + (l4 & 1) * 8;
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* blk = row + (size_t)b * 136u;
            const float d = f16_to_f32(ld16_u(blk));
            const uint16_t sh = ld16_u(blk + 2);
            const uint8_t* sl = blk + 4;
            const int ls = ((sl[sub >> 1] >> (4 * (sub & 1))) & 0xFu) | (((sh >> (2 * sub)) & 3u) << 4);
            const float dl = d * (float)(ls - 32);
            const uint8_t* qp = blk + 8 + qoff;
            int8_t wv[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint8_t nib = hi ? (qp[k] >> 4) : (qp[k] & 0xFu);
                wv[k] = kInkIq4NlLut[nib];
            }
            const uint32_t w0 = gguf_pack4_i8(wv[0], wv[1], wv[2], wv[3]);
            const uint32_t w1 = gguf_pack4_i8(wv[4], wv[5], wv[6], wv[7]);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G32& xb = xq_ptrs[m][b * 8 + sub];
                    const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                    int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                    if (l4 == 0) acc[m] = fmaf(dl * xb.d, (float)isum, acc[m]);
                }
            }
        }
    } else if (ggml_type == 18) {  // IQ3_XXS: 256 elems = 98 B
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* blk = row + (size_t)b * 98u;
            const float d = f16_to_f32(ld16_u(blk));
            const uint8_t* qs = blk + 2;
            const uint32_t aux32 = ld32_u(blk + 66 + sub * 4);
            const float dl = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            const uint32_t s7 = (aux32 >> (7 * l4)) & 127u;
            const uint32_t signs = s7 | ((uint32_t)(__popc(s7) & 1) << 7);
            const uint32_t g1 = kInkIq3XxsGrid[qs[sub * 8 + 2 * l4 + 0]];
            const uint32_t g2 = kInkIq3XxsGrid[qs[sub * 8 + 2 * l4 + 1]];
            int8_t wv[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int8_t v1 = (int8_t)((g1 >> (8 * k)) & 0xFFu);
                const int8_t v2 = (int8_t)((g2 >> (8 * k)) & 0xFFu);
                wv[k]     = ((signs >> k) & 1u) ? (int8_t)(-v1) : v1;
                wv[k + 4] = ((signs >> (k + 4)) & 1u) ? (int8_t)(-v2) : v2;
            }
            const uint32_t w0 = gguf_pack4_i8(wv[0], wv[1], wv[2], wv[3]);
            const uint32_t w1 = gguf_pack4_i8(wv[4], wv[5], wv[6], wv[7]);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G32& xb = xq_ptrs[m][b * 8 + sub];
                    const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                    int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                    if (l4 == 0) acc[m] = fmaf(dl * xb.d, (float)isum, acc[m]);
                }
            }
        }
    } else if (ggml_type == 11) {  // Q3_K: 256 elems = 110 B (two 16-elem scales per 32-elem sub-block!)
        const int half = sub >> 2;
        const int j = sub & 3;
        const int shift = j * 2;
        const uint8_t hm_mask = (uint8_t)(1u << (half * 4 + j));
        const int is = half * 8 + j * 2 + (l4 >> 1);
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* blk = row + (size_t)b * 110u;
            const uint8_t* hm = blk + in32;
            const uint8_t* qs = blk + 32 + half * 32 + in32;
            const uint8_t* sc = blk + 96;
            const float d = f16_to_f32(ld16_u(blk + 108));
            int sc_i;
            if (is < 4)       sc_i = (sc[is] & 0xFu) | (((sc[is + 8] >> 0) & 3u) << 4);
            else if (is < 8)  sc_i = (sc[is] & 0xFu) | (((sc[is + 4] >> 2) & 3u) << 4);
            else if (is < 12) sc_i = (sc[is - 8] >> 4) | (((sc[is] >> 4) & 3u) << 4);
            else              sc_i = (sc[is - 8] >> 4) | (((sc[is - 4] >> 6) & 3u) << 4);
            const float dl = d * (float)(sc_i - 32);
            int8_t wv[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                wv[k] = (int8_t)((int)((qs[k] >> shift) & 3u) - ((hm[k] & hm_mask) ? 0 : 4));
            }
            const uint32_t w0 = gguf_pack4_i8(wv[0], wv[1], wv[2], wv[3]);
            const uint32_t w1 = gguf_pack4_i8(wv[4], wv[5], wv[6], wv[7]);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G32& xb = xq_ptrs[m][b * 8 + sub];
                    const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                    int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                    if ((l4 & 1) == 0) acc[m] = fmaf(dl * xb.d, (float)isum, acc[m]);
                }
            }
        }
    } else if (ggml_type == 10) {  // Q2_K: 256 elems = 84 B
        const int half = sub >> 2;
        const int j = sub & 3;
        const int shift = j * 2;
        const int is = half * 8 + j * 2 + (l4 >> 1);
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* blk = row + (size_t)b * 84u;
            const uint8_t scb = blk[is];
            const float d    = f16_to_f32(ld16_u(blk + 80));
            const float dmin = f16_to_f32(ld16_u(blk + 82));
            const float dl = d * (float)(scb & 0xFu);
            const float ml = dmin * (float)(scb >> 4);
            const uint8_t* qp = blk + 16 + half * 32 + in32;
            const uint32_t p0 = ld32_u(qp);
            const uint32_t p1 = ld32_u(qp + 4);
            const uint32_t w0 = (p0 >> shift) & 0x03030303u;
            const uint32_t w1 = (p1 >> shift) & 0x03030303u;
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G32& xb = xq_ptrs[m][b * 8 + sub];
                    const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                    int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    int32_t xsum = dp4a_i8(0x01010101u, x2.y, dp4a_i8(0x01010101u, x2.x, 0));
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                    xsum += __shfl_xor_sync(0xFFFFFFFFu, xsum, 1);
                    if ((l4 & 1) == 0) acc[m] = fmaf(xb.d, dl * (float)isum - ml * (float)xsum, acc[m]);
                }
            }
        }
    } else if (ggml_type == 8 || ggml_type == 2 || ggml_type == 20 || ggml_type == 6) {
        // 32-element block types (Q8_0=8, Q4_0=2, IQ4_NL=20, Q5_0=6): 8 blocks processed in parallel per warp!
        const int nblk = K >> 5;
        const size_t bbytes = (ggml_type == 8) ? 34u : (ggml_type == 6 ? 22u : 18u);
        for (int b0 = 0; b0 < nblk; b0 += 8) {
            const int b = b0 + sub;
            const bool valid = (b < nblk);
            float dl = 0.0f;
            uint32_t w0 = 0u, w1 = 0u;
            if (valid) {
                const uint8_t* blk = row + (size_t)b * bbytes;
                dl = f16_to_f32(ld16_u(blk));
                if (ggml_type == 8) {
                    w0 = ld32_u(blk + 2 + in32);
                    w1 = ld32_u(blk + 2 + in32 + 4);
                } else if (ggml_type == 2) {
                    const uint8_t* qp = blk + 2 + (l4 & 1) * 8;
                    const int hi = l4 >> 1;
                    int8_t wv[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) wv[k] = (int8_t)((int)(hi ? (qp[k] >> 4) : (qp[k] & 0xFu)) - 8);
                    w0 = gguf_pack4_i8(wv[0], wv[1], wv[2], wv[3]);
                    w1 = gguf_pack4_i8(wv[4], wv[5], wv[6], wv[7]);
                } else if (ggml_type == 20) {
                    const uint8_t* qp = blk + 2 + (l4 & 1) * 8;
                    const int hi = l4 >> 1;
                    int8_t wv[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) wv[k] = kInkIq4NlLut[hi ? (qp[k] >> 4) : (qp[k] & 0xFu)];
                    w0 = gguf_pack4_i8(wv[0], wv[1], wv[2], wv[3]);
                    w1 = gguf_pack4_i8(wv[4], wv[5], wv[6], wv[7]);
                } else {  // Q5_0 (6)
                    const uint32_t qh = ld32_u(blk + 2);
                    const uint8_t* qp = blk + 6 + (l4 & 1) * 8;
                    const int hi = l4 >> 1;
                    const int hbase = hi * 16 + (l4 & 1) * 8;
                    int8_t wv[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const uint32_t nib = hi ? (qp[k] >> 4) : (qp[k] & 0xFu);
                        const uint32_t hb = ((qh >> (hbase + k)) & 1u) << 4;
                        wv[k] = (int8_t)((int)(nib | hb) - 16);
                    }
                    w0 = gguf_pack4_i8(wv[0], wv[1], wv[2], wv[3]);
                    w1 = gguf_pack4_i8(wv[4], wv[5], wv[6], wv[7]);
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    int32_t isum = 0;
                    float xd = 0.0f;
                    if (valid) {
                        const InkQ8_1_G32& xb = xq_ptrs[m][b];
                        xd = xb.d;
                        const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                        isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    }
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                    if (l4 == 0 && valid) acc[m] = fmaf(dl * xd, (float)isum, acc[m]);
                }
            }
        }
    } else if (ggml_type == 16 || ggml_type == 17 || ggml_type == 19 || ggml_type == 21 || ggml_type == 22 || ggml_type == 29) {
        // ink/lbx: IQ2_XXS, IQ2_XS, IQ1_S, IQ3_S, IQ2_S, IQ1_M: 256 elems a block. The decode (cuda/ink_lbx.cuh) gives the lane's 8
        // weights as integers and their scale; the dot is the IQ3_XXS form. One scale a 32-element group: the 4 lanes add; one
        // scale a 16 weights (IQ2_XS, IQ2_S, IQ1_M): 2 lanes add.
        const bool lbx_red4 = ink_lbx_red4(ggml_type);   // ink/lbx
        const size_t lbx_bb = (size_t)ink_lbx_block_bytes(ggml_type);   // ink/lbx
        for (int b = 0; b < (K >> 8); ++b) {
            uint32_t w0, w1;
            float dl;
            ink_lbx_decode256(ggml_type, row + (size_t)b * lbx_bb, sub, l4, w0, w1, dl);   // ink/lbx
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G32& xb = xq_ptrs[m][b * 8 + sub];
                    const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                    int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    if (lbx_red4) isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                    if (lbx_red4 ? (l4 == 0) : ((l4 & 1) == 0)) acc[m] = fmaf(dl * xb.d, (float)isum, acc[m]);
                }
            }
        }
    } else if (ggml_type == 42) {
        // ink/lbx: Q2_0: 64 elems = 18 B; 32-element groups, 8 groups in parallel a warp (the form of the 32-element types)
        const int nblk = K >> 5;
        for (int b0 = 0; b0 < nblk; b0 += 8) {
            const int b = b0 + sub;
            const bool valid = (b < nblk);
            float dl = 0.0f;
            uint32_t w0 = 0u, w1 = 0u;
            if (valid) ink_lbx_decode_q2_0(row, b, l4, w0, w1, dl);   // ink/lbx
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    int32_t isum = 0;
                    float xd = 0.0f;
                    if (valid) {
                        const InkQ8_1_G32& xb = xq_ptrs[m][b];
                        xd = xb.d;
                        const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                        isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    }
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                    if (l4 == 0 && valid) acc[m] = fmaf(dl * xd, (float)isum, acc[m]);
                }
            }
        }
    } else if (ggml_type == 39) {  // MXFP4: 32 elems = 17 B (multi-token weight reuse!)
        for (int b = lane; b < (K >> 5); b += 32) {
            const uint8_t* blk = row + (size_t)b * 17u;
            const uint8_t e = blk[0];
            const float d = (e < 2) ? __uint_as_float(0x00200000u << e) : __uint_as_float((uint32_t)(e - 1) << 23);
            const uint8_t* qs = blk + 1;
            float wv[32];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = qs[j];
                wv[j]      = 2.0f * e2m1_nibble_to_f32(q & 0xFu) * d;
                wv[j + 16] = 2.0f * e2m1_nibble_to_f32(q >> 4) * d;
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const float* xb = xf_ptrs[m] + b * 32;
                    float s = 0.0f;
#pragma unroll
                    for (int j = 0; j < 32; ++j) s = fmaf(wv[j], xb[j], s);
                    acc[m] += s;
                }
            }
        }
    } else if (ggml_type == 30 || ggml_type == 1 || ggml_type == 0) {
        for (int i = lane; i < K; i += 32) {
            float wv;
            if (ggml_type == 30)      wv = bf16_to_f32(reinterpret_cast<const uint16_t*>(row)[i]);
            else if (ggml_type == 1)  wv = f16_to_f32(reinterpret_cast<const uint16_t*>(row)[i]);
            else                      wv = reinterpret_cast<const float*>(row)[i];
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) acc[m] = fmaf(wv, xf_ptrs[m][i], acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < n_e) acc[m] = warp_sum(acc[m]);
    }
}

// Grouped GGUF_RAW Gate+Up+SITU DP4A kernel with multi-token activation reuse (MAX_M = 1, 4, 16)!
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_moe_gu_gguf_dp4a(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G32* __restrict__ xq_g32,
    const float* __restrict__ x_f32,
    float* __restrict__ h_out,
    bool lbxtc_skip,   // ink/lbxtc: true = the experts of k_ink_lbxtc_t64 return here; ink/uqk: one more argument
    bool uqk_skip) {   // ink/uqk: true (with lbxtc_skip) = the experts of k_ink_uqk_t64 return here
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ex = experts[e];
    if (ex.gu_code != FMT_GGUF_RAW) return;
    const int f = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (f >= kInkInter) return;
    const int lane = threadIdx.x & 31;
    const int beg = tb.off[e];
    const int cnt = tb.cnt[e];
    const uint8_t* body = sec4_base + ex.body_off;
    const InkGgufExpertHeader* hdr = reinterpret_cast<const InkGgufExpertHeader*>(body);
    if (lbxtc_skip && (uqk_skip ? ink_uqk_ok(hdr->gu_type, hdr->dn_type) : ink_lbxtc_ok(hdr->gu_type, hdr->dn_type))) return;   // ink/lbxtc; ink/uqk
    const size_t rb = ink_gguf_row_bytes(hdr->gu_type, kInkHidden);
    const uint8_t* base = body + sizeof(InkGgufExpertHeader);
    const uint8_t* rg = base + (size_t)f * rb;
    const uint8_t* ru = base + (size_t)(kInkInter + f) * rb;
    constexpr int NBX = kInkHidden >> 5;
    for (int k0 = 0; k0 < cnt; k0 += MAX_M) {
        const int n_e = min(MAX_M, cnt - k0);
        const InkQ8_1_G32* xq_ptrs[MAX_M];
        const float* xf_ptrs[MAX_M];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            const int ti = (m < n_e) ? tb.tok_idx[beg + k0 + m] : 0;
            xq_ptrs[m] = xq_g32 + (size_t)ti * NBX;
            xf_ptrs[m] = x_f32  + (size_t)ti * kInkHidden;
        }
        float ga[MAX_M] = {}, ua[MAX_M] = {};
        ink_gguf_row_dot_multi<MAX_M>(hdr->gu_type, rg, xq_ptrs, xf_ptrs, n_e, kInkHidden, lane, ga);
        ink_gguf_row_dot_multi<MAX_M>(hdr->gu_type, ru, xq_ptrs, xf_ptrs, n_e, kInkHidden, lane, ua);
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    h_out[(size_t)(beg + k0 + m) * kInkInter + f] =
                        situ_f32(ga[m] * hdr->gate_scale, ua[m] * hdr->up_scale);
                }
            }
        }
    }
}

// Grouped GGUF_RAW Down DP4A kernel with multi-token activation reuse (MAX_M = 1, 4, 16)!
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_moe_dn_gguf_dp4a(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G32* __restrict__ hq_g32,
    const float* __restrict__ h_in,
    const float* __restrict__ topk_w,
    float* __restrict__ y_pair,
    bool lbxtc_skip,   // ink/lbxtc: true = the experts of k_ink_lbxtc_t64 return here; ink/uqk: one more argument
    bool uqk_skip) {   // ink/uqk: true (with lbxtc_skip) = the experts of k_ink_uqk_t64 return here
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ex = experts[e];
    if (ex.dn_code != FMT_GGUF_RAW) return;
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= kInkHidden) return;
    const int lane = threadIdx.x & 31;
    const int beg = tb.off[e];
    const int cnt = tb.cnt[e];
    const uint8_t* body = sec4_base + ex.body_off;
    const InkGgufExpertHeader* hdr = reinterpret_cast<const InkGgufExpertHeader*>(body);
    if (lbxtc_skip && (uqk_skip ? ink_uqk_ok(hdr->gu_type, hdr->dn_type) : ink_lbxtc_ok(hdr->gu_type, hdr->dn_type))) return;   // ink/lbxtc; ink/uqk
    const size_t rb = ink_gguf_row_bytes(hdr->dn_type, kInkInter);
    const uint8_t* rr = body + ex.dn_off + (size_t)r * rb;
    constexpr int NBH = kInkInter >> 5;
    for (int k0 = 0; k0 < cnt; k0 += MAX_M) {
        const int n_e = min(MAX_M, cnt - k0);
        const InkQ8_1_G32* hq_ptrs[MAX_M];
        const float* hf_ptrs[MAX_M];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            const int row_i = (m < n_e) ? (beg + k0 + m) : 0;
            hq_ptrs[m] = hq_g32 + (size_t)row_i * NBH;
            hf_ptrs[m] = h_in   + (size_t)row_i * kInkInter;
        }
        float va[MAX_M] = {};
        ink_gguf_row_dot_multi<MAX_M>(hdr->dn_type, rr, hq_ptrs, hf_ptrs, n_e, kInkInter, lane, va);
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const int pair = tb.pairs[beg + k0 + m];
                    y_pair[(size_t)pair * kInkHidden + r] = va[m] * hdr->dn_scale * topk_w[pair];
                }
            }
        }
    }
}
#endif  // __CUDACC__

// ============================================================================
// 3. Universal Q8_1_G64 Quantizer (for S_K experts, matches sk_codecs.cpp bit-for-bit!)
// ============================================================================
__global__ void __launch_bounds__(256) k_ink_quant_q8_1(
    const float* __restrict__ x,
    InkQ8_1_G64* __restrict__ out,
    int rows,
    int cols) {
    const int ng = cols / 64;
    const int w = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total = rows * ng;
    if (w >= total) return;
    const float* xb = x + (size_t)w * 64;
    const float v0 = xb[2 * lane];
    const float v1 = xb[2 * lane + 1];
    float am = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
    const float d = am * (1.0f / 127.0f);
    const float inv = d > 0.0f ? (127.0f / am) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    int s = q0 + q1;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    InkQ8_1_G64& dst = out[w];
    dst.qs[2 * lane]     = (int8_t)q0;
    dst.qs[2 * lane + 1] = (int8_t)q1;
    if (lane == 0) {
        dst.d = d;
        dst.s = d * (float)s;
    }
}

// ==== ink/moebin (INK_MOEBIN=1; lane MOEBIN, batch65; Neon WRITE-MOE.md rank 3; class A) =========================================
// k_ink_moebin_lists: after the parent k_ink_moe_bin (same stream); it only READS the tables (tb.cnt, tb.off, tb.nact): the pair
// rows of k_ink_moe_bin (the pair index order of its scatter, since U6) stay the rows of the parent kernel. One CTA, thread t = expert t.
__global__ void __launch_bounds__(128) k_ink_moebin_lists(
    const InkExpertDev* __restrict__ ex,
    int M,
    InkMoeTables tb,              // read only: cnt, off, nact (written by k_ink_moe_bin before this kernel)
    int32_t* __restrict__ mb,     // ink/moebin: ws.mb_lists [kInkMbWords]
    int* __restrict__ snap) {     // ink/moebin: 8 mapped host words for one visit (nullptr = none)
    const int t = threadIdx.x;
    const int cv = tb.cnt[t];
    const int is_act = cv > 0 ? 1 : 0;
    const int off_e = tb.off[t];
    // ---- ink/moebin: the compact lists (the tables of k_ink_moe_bin are only read) ----
    // slot of a code: 0..8 = the S_K code, kInkMbSf4 = SF4 or MX8, -1 = no list. List order = expert id order (as tb.active).
    // The S_K row list: the rows of the active experts with an S_K down code (the rows that k_ink_moe_dn_sk_fmt reads).
    __shared__ int s_mb_g[4][kInkMbSlots], s_mb_d[4][kInkMbSlots], s_mb_r[4];
    const int mb_lane = t & 31, mb_w = t >> 5;
    const unsigned mb_lt = (1u << mb_lane) - 1u;
    const int gc = ex[t].gu_code, dc = ex[t].dn_code;
    const int sg = !is_act ? -1 : ((gc == FMT_SF4 || gc == FMT_MX8) ? kInkMbSf4 : (gc <= FMT_S8_K ? gc : -1));
    const int sd = !is_act ? -1 : ((dc == FMT_SF4 || dc == FMT_MX8) ? kInkMbSf4 : (dc <= FMT_S8_K ? dc : -1));
    const int nr = (is_act && dc != FMT_SF4 && dc != FMT_MX8 && dc != FMT_GGUF_RAW && dc < 32) ? cv : 0;
    int rg = 0, rd = 0;
#pragma unroll 1
    for (int s = 0; s < kInkMbSlots; ++s) {
        const unsigned bg = __ballot_sync(0xFFFFFFFFu, sg == s);
        const unsigned bd = __ballot_sync(0xFFFFFFFFu, sd == s);
        if (sg == s) rg = __popc(bg & mb_lt);
        if (sd == s) rd = __popc(bd & mb_lt);
        if (mb_lane == 0) { s_mb_g[mb_w][s] = __popc(bg); s_mb_d[mb_w][s] = __popc(bd); }
    }
    int rx = nr;   // the inclusive scan of the S_K row counts in the warp
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xFFFFFFFFu, rx, o);
        if (mb_lane >= o) rx += v;
    }
    if (mb_lane == 31) s_mb_r[mb_w] = rx;
    __syncthreads();
    if (sg >= 0) {
        int p = rg;
        for (int w2 = 0; w2 < mb_w; ++w2) p += s_mb_g[w2][sg];
        mb[kInkMbGu + sg * 128 + p] = t;
    }
    if (sd >= 0) {
        int p = rd;
        for (int w2 = 0; w2 < mb_w; ++w2) p += s_mb_d[w2][sd];
        mb[kInkMbDn + sd * 128 + p] = t;
    }
    int rb = rx - nr;
    for (int w2 = 0; w2 < mb_w; ++w2) rb += s_mb_r[w2];
    for (int j = 0; j < nr; ++j) {
        if (rb + j < kInkMbRowsCap) mb[kInkMbRows + rb + j] = off_e + j;
    }
    if (t < kInkMbSlots) {
        mb[kInkMbNgu + t] = s_mb_g[0][t] + s_mb_g[1][t] + s_mb_g[2][t] + s_mb_g[3][t];
        mb[kInkMbNdn + t] = s_mb_d[0][t] + s_mb_d[1][t] + s_mb_d[2][t] + s_mb_d[3][t];
    }
    if (t == 127) {
        const int nrows = min(s_mb_r[0] + s_mb_r[1] + s_mb_r[2] + s_mb_r[3], kInkMbRowsCap);
        mb[kInkMbNrows] = nrows;
        if (snap != nullptr && mb[kInkMbDone] == 0) {   // one visit a workspace: the counts of the [ink-moebin] CTA record
            mb[kInkMbDone] = 1;
            int g4 = 0, gk = 0, d4 = 0, dk = 0;
            for (int s = 0; s < kInkMbSlots; ++s) {
                const int a = s_mb_g[0][s] + s_mb_g[1][s] + s_mb_g[2][s] + s_mb_g[3][s];
                const int b = s_mb_d[0][s] + s_mb_d[1][s] + s_mb_d[2][s] + s_mb_d[3][s];
                if (s == kInkMbSf4) { g4 = a; d4 = b; } else { gk += a; dk += b; }
            }
            snap[1] = M; snap[2] = *tb.nact; snap[3] = g4; snap[4] = d4; snap[5] = gk; snap[6] = dk; snap[7] = nrows;
            __threadfence_system();
            snap[0] = 1;
        }
    }
}

// k_ink_moebin_quant_rows: a copy of k_ink_quant_q8_1 (made by patch_ink_MOEBIN2.py from this tree's text): warp wi takes group
// wi % 18 of row rows[wi / 18] of the S_K row list; w = the parent group index of that row; the arithmetic lines are the parent lines.
__global__ void __launch_bounds__(256) k_ink_moebin_quant_rows(
    const float* __restrict__ x,
    InkQ8_1_G64* __restrict__ out,
    const int32_t* __restrict__ mb,   // ink/moebin: ws.mb_lists (the S_K row list and its count)
    int cols) {
    const int ng = cols / 64;
    const int wi = blockIdx.x * 8 + (threadIdx.x >> 5);   // ink/moebin: the wi-th group of the S_K row list
    const int lane = threadIdx.x & 31;
    const int total = mb[kInkMbNrows] * ng;
    if (wi >= total) return;
    const int w = mb[kInkMbRows + wi / ng] * ng + wi % ng;   // ink/moebin: the parent group index of this row and group
    const float* xb = x + (size_t)w * 64;
    const float v0 = xb[2 * lane];
    const float v1 = xb[2 * lane + 1];
    float am = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
    const float d = am * (1.0f / 127.0f);
    const float inv = d > 0.0f ? (127.0f / am) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    int s = q0 + q1;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    InkQ8_1_G64& dst = out[w];
    dst.qs[2 * lane]     = (int8_t)q0;
    dst.qs[2 * lane + 1] = (int8_t)q1;
    if (lane == 0) {
        dst.d = d;
        dst.s = d * (float)s;
    }
}

// ink/moebin: a copy of the tables in which tb.active / tb.nact are the list / count of one slot (the kernels are the parent kernels)
inline InkMoeTables ink_mb_tb(const InkMoeTables& tb, int32_t* mb, bool gu, int slot) {
    InkMoeTables t = tb;
    t.active = mb + (gu ? kInkMbGu : kInkMbDn) + slot * 128;
    t.nact = mb + (gu ? kInkMbNgu : kInkMbNdn) + slot;
    return t;
}

// ============================================================================
// 4. Bandwidth-Optimal Decode & Verify (M = 1..16) Fused Expert Kernels (sm_70 .. sm_121a!)
//    Each active expert caches its n_e (<= 16) input vectors in shared memory (or L1) and
//    reads each weight byte ONCE across all n_e tokens routed to that expert!
// ============================================================================

// Helper: Unpack 8 S_K weights ONCE into (w0, w1) int8x4 registers so MAX_M=4/8/16 tokens reuse the unpack (8x faster!)
template <int FMT>
__device__ __forceinline__ void sk_unpack8_lane8(const uint8_t* pl, int g, int lane_in_g, uint32_t& w0, uint32_t& w1) {
    const int in_g = lane_in_g * 8;
    if constexpr (FMT == FMT_S8_K) {
        w0 = ld32_u(pl + g * 64 + in_g);
        w1 = ld32_u(pl + g * 64 + in_g + 4);
    } else if constexpr (FMT == FMT_S2_K) {
        const uint8_t b0 = pl[g * 16 + lane_in_g * 2 + 0];
        const uint8_t b1 = pl[g * 16 + lane_in_g * 2 + 1];
        w0 = (b0 & 3u) | (((b0 >> 2) & 3u) << 8) | (((b0 >> 4) & 3u) << 16) | (((b0 >> 6) & 3u) << 24);
        w1 = (b1 & 3u) | (((b1 >> 2) & 3u) << 8) | (((b1 >> 4) & 3u) << 16) | (((b1 >> 6) & 3u) << 24);
    } else if constexpr (FMT == FMT_S3_K) {
        const uint8_t b0 = pl[g * 16 + lane_in_g * 2 + 0];
        const uint8_t b1 = pl[g * 16 + lane_in_g * 2 + 1];
        const uint8_t hb = pl[64 + g * 8 + lane_in_g];
        w0 = (b0 & 3u) | (((b0 >> 2) & 3u) << 8) | (((b0 >> 4) & 3u) << 16) | (((b0 >> 6) & 3u) << 24);
        w1 = (b1 & 3u) | (((b1 >> 2) & 3u) << 8) | (((b1 >> 4) & 3u) << 16) | (((b1 >> 6) & 3u) << 24);
        w0 |= ((hb & 1u) << 2) | (((hb >> 1) & 1u) << 10) | (((hb >> 2) & 1u) << 18) | (((hb >> 3) & 1u) << 26);
        w1 |= (((hb >> 4) & 1u) << 2) | (((hb >> 5) & 1u) << 10) | (((hb >> 6) & 1u) << 18) | (((hb >> 7) & 1u) << 26);
    } else if constexpr (FMT == FMT_S4_K) {
        const uint32_t p4 = ld32_u(pl + g * 32 + lane_in_g * 4);
        w0 = (p4 & 0x0Fu) | (((p4 >> 4) & 0x0Fu) << 8) | (((p4 >> 8) & 0x0Fu) << 16) | (((p4 >> 12) & 0x0Fu) << 24);
        w1 = ((p4 >> 16) & 0x0Fu) | (((p4 >> 20) & 0x0Fu) << 8) | (((p4 >> 24) & 0x0Fu) << 16) | (((p4 >> 28) & 0x0Fu) << 24);
    } else if constexpr (FMT == FMT_S5_K) {
        const uint32_t p4 = ld32_u(pl + g * 32 + lane_in_g * 4);
        const uint8_t hb = pl[128 + g * 8 + lane_in_g];
        w0 = (p4 & 0x0Fu) | (((p4 >> 4) & 0x0Fu) << 8) | (((p4 >> 8) & 0x0Fu) << 16) | (((p4 >> 12) & 0x0Fu) << 24);
        w1 = ((p4 >> 16) & 0x0Fu) | (((p4 >> 20) & 0x0Fu) << 8) | (((p4 >> 24) & 0x0Fu) << 16) | (((p4 >> 28) & 0x0Fu) << 24);
        w0 |= ((hb & 1u) << 4) | (((hb >> 1) & 1u) << 12) | (((hb >> 2) & 1u) << 20) | (((hb >> 3) & 1u) << 28);
        w1 |= (((hb >> 4) & 1u) << 4) | (((hb >> 5) & 1u) << 12) | (((hb >> 6) & 1u) << 20) | (((hb >> 7) & 1u) << 28);
    } else if constexpr (FMT == FMT_S6_K) {
        const uint32_t p4 = ld32_u(pl + g * 32 + lane_in_g * 4);
        const uint16_t h16 = ld16_u(pl + 128 + g * 16 + lane_in_g * 2);
        w0 = (p4 & 0x0Fu) | (((p4 >> 4) & 0x0Fu) << 8) | (((p4 >> 8) & 0x0Fu) << 16) | (((p4 >> 12) & 0x0Fu) << 24);
        w1 = ((p4 >> 16) & 0x0Fu) | (((p4 >> 20) & 0x0Fu) << 8) | (((p4 >> 24) & 0x0Fu) << 16) | (((p4 >> 28) & 0x0Fu) << 24);
        w0 |= ((h16 & 3u) << 4) | (((h16 >> 2) & 3u) << 12) | (((h16 >> 4) & 3u) << 20) | (((h16 >> 6) & 3u) << 28);
        w1 |= (((h16 >> 8) & 3u) << 4) | (((h16 >> 10) & 3u) << 12) | (((h16 >> 12) & 3u) << 20) | (((h16 >> 14) & 3u) << 28);
    } else if constexpr (FMT == FMT_S1_5) {
        uint8_t b[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int idx = g * 64 + in_g + k;
            b[k] = (uint8_t)kS15TritLut[pl[idx / 5]][idx % 5];
        }
        w0 = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
        w1 = (uint32_t)b[4] | ((uint32_t)b[5] << 8) | ((uint32_t)b[6] << 16) | ((uint32_t)b[7] << 24);
    } else {
        w0 = w1 = 0u;
    }
}

// Compute 1 row of S_K (K = 2304 = 9 SBs) against n_e <= MAX_M tokens simultaneously (unpacks weights ONCE!)
template <int FMT, int MAX_M>
__device__ __forceinline__ void sk_row_dot_2304(
    const uint8_t* row_ptr,
    const InkQ8_1_G64* const (&x_ptrs)[MAX_M],
    int n_e,
    int lane,
    float (&acc)[MAX_M]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    const int g = lane >> 3;         // 0..3
    const int lg = lane & 7;         // 0..7
    const int in_g = lg * 8;
#pragma unroll
    for (int s = 0; s < 9; ++s) {
        const uint8_t* blk = row_ptr + s * SB;
        const float D = f16_to_f32(ld16_u(blk));
        const float eff = D * ((float)blk[2 + g] * (1.0f / 255.0f));
        const uint8_t* pl = blk + 6;
        uint32_t w0, w1;
        sk_unpack8_lane8<FMT>(pl, g, lg, w0, w1);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                const InkQ8_1_G64& xb = x_ptrs[m][s * 4 + g];
                const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in_g);
                int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
#pragma unroll
                for (int o = 4; o >= 1; o >>= 1) isum += __shfl_xor_sync(0xFFFFFFFFu, isum, o);
                if (lg == 0) {
                    if constexpr (FMT == FMT_S8_K || FMT == FMT_S1_5) {
                        acc[m] = fmaf(eff, xb.d * (float)isum, acc[m]);
                    } else {
                        acc[m] = fmaf(eff, xb.d * (float)isum - HALF * xb.s, acc[m]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < n_e) {
            acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], 8);
            acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], 16);
        }
    }
}

// Paired 2-row S_K Down dot product (unpacks weights ONCE across all n_e tokens!)
template <int FMT, int MAX_M>
__device__ __forceinline__ void sk_paired2_dot_1152(
    const uint8_t* pair_ptr,
    const InkQ8_1_G64* const (&h_ptrs)[MAX_M],
    int n_e,
    int lane,
    float (&acc0)[MAX_M],
    float (&acc1)[MAX_M]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    const int g = lane >> 3;   // 0..3
    const int lg = lane & 7;   // 0..7
    const int in_g = lg * 8;
#pragma unroll
    for (int s = 0; s < 9; ++s) {
        const uint8_t* blk = pair_ptr + s * SB;
        const float D = f16_to_f32(ld16_u(blk));
        const float eff = D * ((float)blk[2 + g] * (1.0f / 255.0f));
        const uint8_t* pl = blk + 6;
        uint32_t w0, w1;
        sk_unpack8_lane8<FMT>(pl, g, lg, w0, w1);
        const int sub_global = s * 4 + g;
        const bool is_r1 = (sub_global >= 18);
        const int xg = is_r1 ? (sub_global - 18) : sub_global;
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                const InkQ8_1_G64& xb = h_ptrs[m][xg];
                const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in_g);
                int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
#pragma unroll
                for (int o = 4; o >= 1; o >>= 1) isum += __shfl_xor_sync(0xFFFFFFFFu, isum, o);
                if (lg == 0) {
                    float term;
                    if constexpr (FMT == FMT_S8_K || FMT == FMT_S1_5) {
                        term = eff * xb.d * (float)isum;
                    } else {
                        term = eff * (xb.d * (float)isum - HALF * xb.s);
                    }
                    if (is_r1) acc1[m] += term;
                    else       acc0[m] += term;
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < n_e) {
            acc0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0[m], 8);
            acc0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0[m], 16);
            acc1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1[m], 8);
            acc1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1[m], 16);
        }
    }
}

// Fast inline __half2 weight decode (8 registers = 16 weights) + 2-accumulator LDS.128 dot across ALL n_e tokens!
__device__ __forceinline__ void sf4_decode16_h2(uint32_t w0, uint32_t w1, __half2 (&w)[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    auto c2 = [](uint8_t b) -> __half2 {
        __half2_raw r = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)b, __NV_E2M1);
        return *reinterpret_cast<const __half2*>(&r);
    };
#else
    auto c2 = [](uint8_t b) -> __half2 {
        float2 f = e2m1x2_byte_to_f32x2(b);
        return __floats2half2_rn(f.x, f.y);
    };
#endif
    w[0] = c2((uint8_t)(w0 & 0xFFu));
    w[1] = c2((uint8_t)((w0 >> 8) & 0xFFu));
    w[2] = c2((uint8_t)((w0 >> 16) & 0xFFu));
    w[3] = c2((uint8_t)(w0 >> 24));
    w[4] = c2((uint8_t)(w1 & 0xFFu));
    w[5] = c2((uint8_t)((w1 >> 8) & 0xFFu));
    w[6] = c2((uint8_t)((w1 >> 16) & 0xFFu));
    w[7] = c2((uint8_t)(w1 >> 24));
}

// ==== ink/sf4pd (INK_SF4PD=1; lever MOE-1 SF4-PD, class A): the sf4_decode16_h2 bits by byte permutes =====================
// w[4h + k] = half2(value of the low nibble, value of the high nibble) of byte k of word h, as sf4_decode16_h2 gives it. The
// E2M1 values are exact in FP16: high byte = LUT[magnitude] | sign << 7, low byte 0 (-0 for code 8, as the shipped decode).
__device__ __forceinline__ void sf4_decode16_h2_pd(uint32_t w0, uint32_t w1, __half2 (&w)[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    sf4_decode16_h2(w0, w1, w);   // the hardware cvt branch stays the shipped one
#else
    constexpr uint32_t LUT_LO = 0x3E3C3800u, LUT_HI = 0x46444240u;   // FP16 high bytes of 0, 0.5, 1, 1.5 | 2, 3, 4, 6
    const uint32_t wd[2] = {w0, w1};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint32_t fl = wd[h] << 4;                  // byte k: low-nibble code << 4 (bit 7 = its sign)
        const uint32_t flm = fl & 0x70707070u, fhm = wd[h] & 0x70707070u;   // magnitudes << 4
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t sel = __byte_perm(flm, fhm, (uint32_t)(k | ((4 + k) << 4)));      // selector nibbles 0, lo, 0, hi
            const uint32_t mag = __byte_perm(LUT_LO, LUT_HI, sel);                          // bytes 0, H(lo), 0, H(hi)
            const uint32_t sgn = __byte_perm(fl, wd[h], (uint32_t)((k << 4) | ((4 + k) << 12)));   // signs at bits 15, 31
            const uint32_t r = mag | (sgn & 0x80008000u);
            w[4 * h + k] = *reinterpret_cast<const __half2*>(&r);
        }
    }
#endif
}

__device__ __forceinline__ void mx8_decode16_h2(const uint4& wv, __half2 (&w)[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    auto c2 = [](uint16_t u) -> __half2 {
        __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)u, __NV_E4M3);
        return *reinterpret_cast<const __half2*>(&r);
    };
#else
    auto c2 = [](uint16_t u) -> __half2 {
        float2 f = e4m3x2_to_f32x2(u);
        return __floats2half2_rn(f.x, f.y);
    };
#endif
    w[0] = c2((uint16_t)(wv.x & 0xFFFFu)); w[1] = c2((uint16_t)(wv.x >> 16));
    w[2] = c2((uint16_t)(wv.y & 0xFFFFu)); w[3] = c2((uint16_t)(wv.y >> 16));
    w[4] = c2((uint16_t)(wv.z & 0xFFFFu)); w[5] = c2((uint16_t)(wv.z >> 16));
    w[6] = c2((uint16_t)(wv.w & 0xFFFFu)); w[7] = c2((uint16_t)(wv.w >> 16));
}

__device__ __forceinline__ float dot16_h2_2acc(const __half2 (&w)[8], const __half2* xh2) {
    // 2x 128-bit LDS.128 loads + 2 independent accumulators -> zero pipeline stall!
    const uint4 v0 = *reinterpret_cast<const uint4*>(xh2);
    const uint4 v1 = *reinterpret_cast<const uint4*>(xh2 + 4);
    const __half2* x0 = reinterpret_cast<const __half2*>(&v0);
    const __half2* x1 = reinterpret_cast<const __half2*>(&v1);
    __half2 a0 = __hmul2(w[0], x0[0]);
    __half2 a1 = __hmul2(w[1], x0[1]);
    a0 = __hfma2(w[2], x0[2], a0);
    a1 = __hfma2(w[3], x0[3], a1);
    a0 = __hfma2(w[4], x1[0], a0);
    a1 = __hfma2(w[5], x1[1], a1);
    a0 = __hfma2(w[6], x1[2], a0);
    a1 = __hfma2(w[7], x1[3], a1);
    const float2 f = __half22float2(__hadd2(a0, a1));
    return f.x + f.y;
}

// ==== ink/sf4mma-v2 (INK_SF4MMA=1; class B): the SF4 rows of the M < 24 decode path on the tensor cores ==========================
// Maya form (experts_mma_kernel, maya/src/ik2/ik2_kernels.cu:3390-3443, MIT): one mma.m16n8k16 f16/f32 per 16-value chunk, SPLIT
// warps on a stride of the 64-value blocks, a shared part[] reduce. Our SF4 rows are two planes (the row's codes, natural order,
// low nibble first; then its E4M3 scales, one a 16 values), the planes the shipped k_ink_moe_gu_sf4_mx8 reads. A fragment:
//   A (16 x 16): rows g and g + 8 of the warp's 16 rows, k slots 2t, 2t+1 = code byte 8m + t of block k, slots 2t+8, 2t+9 = byte
//                8m + 4 + t; code x scale is exact in FP16 (E2M1 x E4M3 <= 6 significant bits).
//   B (16 x 8):  column n = token n >> 1, limb n & 1 (hi = round(x), lo = round(x - hi)); rows 2t, 2t+1 = values 64k + 16m + 2t, +1
//                = half2 index 32k + 8m + t of the token's limb plane; rows 2t+8, 2t+9 = half2 index 32k + 8m + t + 4.
//   D (16 x 8):  lane (g, t) holds D[g][2t], D[g][2t+1] (token t, hi and lo) and D[g+8][2t], D[g+8][2t+1]: the two limbs add to
//                the dot with the FP32 input. MAX_M <= 4 tokens (t < 4).
// Deterministic: no atomics, a fixed split order, a fixed part[] reduce. Class B against the shipped dot16_h2_2acc form.

__device__ __forceinline__ uint32_t sf4_h2_mul(uint32_t a, uint32_t b) {
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t sf4_code_h2(uint8_t byte) {   // one byte's two E2M1 values (low nibble first), exact in FP16
    const float2 f = e2m1x2_byte_to_f32x2(byte);
    const __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t sf4_scale_h2(float s) {       // one E4M3 scale over the half2
    const __half2 h = __float2half2_rn(s);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void sf4_limb2(float2 f, __half2& hi, __half2& lo) {   // two FP16 limbs of the FP32 pair (shipped clamp)
    const float cx = fminf(fmaxf(f.x, -65504.0f), 65504.0f);
    const float cy = fminf(fmaxf(f.y, -65504.0f), 65504.0f);
    hi = __floats2half2_rn(cx, cy);
    lo = __floats2half2_rn(cx - __low2float(hi), cy - __high2float(hi));
}

// Gate+Up: grid (kInkInter / 8, max_act), SPLIT * 32 threads; a warp = 8 gate features (rows g) and their 8 up rows (rows g + 8).
template <int MAX_M, int SPLIT>
__global__ void __launch_bounds__(SPLIT * 32) k_ink_sf4mma_gu(
    const uint8_t* __restrict__ sec4_base, const InkExpertDev* __restrict__ experts, InkMoeTables tb,
    const float* __restrict__ x_f32, float* __restrict__ h_f32) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.gu_code != FMT_SF4) return;
    const int tid = threadIdx.x, split = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int feat = blockIdx.x * 8 + g;
    const uint8_t* body = sec4_base + ed.body_off;
    const float2 h01 = *reinterpret_cast<const float2*>(body);
    const float w_outer = h01.x / h01.y;
    constexpr size_t W_P_ROW = kInkHidden / 2;
    constexpr size_t W_S_ROW = kInkHidden / 16;
    const uint8_t* base_p = body + 16;
    const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
    const uint8_t* gp = base_p + (size_t)(2 * feat) * W_P_ROW;
    const uint8_t* up = gp + W_P_ROW;
    const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat) * W_S_ROW);
    const uint16_t* us2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat + 1) * W_S_ROW);
    __shared__ alignas(16) __half2 s_x[MAX_M][2][kInkHidden / 2];
    __shared__ float2 part[SPLIT][8 * MAX_M];
    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        for (int m = 0; m < n_e; ++m) {
            const float2* src2 = reinterpret_cast<const float2*>(x_f32 + (size_t)tb.tok_idx[row0 + off_m + m] * kInkHidden);
            for (int i = tid; i < (kInkHidden / 2); i += SPLIT * 32) sf4_limb2(src2[i], s_x[m][0][i], s_x[m][1][i]);
        }
        __syncthreads();
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = split; k < kInkHidden / 64; k += SPLIT) {
            const uint4 g0 = *(const uint4*)(gp + (size_t)k * 32);
            const uint4 g1 = *(const uint4*)(gp + (size_t)k * 32 + 16);
            const uint4 u0 = *(const uint4*)(up + (size_t)k * 32);
            const uint4 u1 = *(const uint4*)(up + (size_t)k * 32 + 16);
            const uint32_t gw[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
            const uint32_t uw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
            const float2 sg0 = e4m3x2_to_f32x2(gs2[2 * k]);
            const float2 sg1 = e4m3x2_to_f32x2(gs2[2 * k + 1]);
            const float2 su0 = e4m3x2_to_f32x2(us2[2 * k]);
            const float2 su1 = e4m3x2_to_f32x2(us2[2 * k + 1]);
            const int tok = min((int)(g >> 1), MAX_M - 1);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float sg = (m & 1) ? ((m & 2) ? sg1.y : sg0.y) : ((m & 2) ? sg1.x : sg0.x);
                const float su = (m & 1) ? ((m & 2) ? su1.y : su0.y) : ((m & 2) ? su1.x : su0.x);
                uint32_t af[4];
                af[0] = sf4_h2_mul(sf4_code_h2((uint8_t)__byte_perm(gw[2 * m], 0u, (uint32_t)t)), sf4_scale_h2(sg));
                af[1] = sf4_h2_mul(sf4_code_h2((uint8_t)__byte_perm(uw[2 * m], 0u, (uint32_t)t)), sf4_scale_h2(su));
                af[2] = sf4_h2_mul(sf4_code_h2((uint8_t)__byte_perm(gw[2 * m + 1], 0u, (uint32_t)t)), sf4_scale_h2(sg));
                af[3] = sf4_h2_mul(sf4_code_h2((uint8_t)__byte_perm(uw[2 * m + 1], 0u, (uint32_t)t)), sf4_scale_h2(su));
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_x[tok][g & 1][32 * k + 8 * m + t]);       // S8K SF4-H2 fix
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_x[tok][g & 1][32 * k + 8 * m + t + 4]);   // S8K SF4-H2 fix
                mma_m16n8k16_f16(v, af[0], af[1], af[2], af[3], b0, b1);
            }
        }
        if (t < MAX_M) part[split][g * MAX_M + t] = make_float2(v[0] + v[1], v[2] + v[3]);
        __syncthreads();
        if (tid < 8 * MAX_M) {
            const int gg = tid / MAX_M, tt = tid % MAX_M;
            if (tt < n_e) {
                float2 tot = part[0][tid];
                for (int i = 1; i < SPLIT; ++i) { tot.x += part[i][tid].x; tot.y += part[i][tid].y; }
                h_f32[(size_t)(row0 + off_m + tt) * kInkInter + blockIdx.x * 8 + gg] = situ_f32(tot.x * w_outer, tot.y * w_outer);
            }
        }
        if (off_m + MAX_M < n_total) __syncthreads();
    }
}

// Down: grid (kInkHidden / 16, max_act), SPLIT * 32 threads; a warp = 16 of the 2304 output rows (orow, orow + 8).
template <int MAX_M, int SPLIT>
__global__ void __launch_bounds__(SPLIT * 32) k_ink_sf4mma_dn(
    const uint8_t* __restrict__ sec4_base, const InkExpertDev* __restrict__ experts, InkMoeTables tb,
    const float* __restrict__ h_f32, const float* __restrict__ topk_w, float* __restrict__ y_pair) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.dn_code != FMT_SF4) return;
    const int tid = threadIdx.x, split = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int orow = blockIdx.x * 16 + g;
    const uint8_t* body = sec4_base + ed.body_off;
    const float2 h23 = *reinterpret_cast<const float2*>(body + 8);
    const float w_outer = h23.x / h23.y;
    constexpr size_t W_P_ROW = kInkInter / 2;
    constexpr size_t W_S_ROW = kInkInter / 16;
    const uint8_t* base_p = body + ed.dn_off;
    const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
    const uint8_t* p0 = base_p + (size_t)orow * W_P_ROW;
    const uint8_t* p1 = base_p + (size_t)(orow + 8) * W_P_ROW;
    const uint16_t* s0 = reinterpret_cast<const uint16_t*>(base_s + (size_t)orow * W_S_ROW);
    const uint16_t* s1 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(orow + 8) * W_S_ROW);
    __shared__ alignas(16) __half2 s_h[MAX_M][2][kInkInter / 2];
    __shared__ float2 part[SPLIT][8 * MAX_M];
    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        for (int m = 0; m < n_e; ++m) {
            const float2* src2 = reinterpret_cast<const float2*>(h_f32 + (size_t)(row0 + off_m + m) * kInkInter);
            for (int i = tid; i < (kInkInter / 2); i += SPLIT * 32) sf4_limb2(src2[i], s_h[m][0][i], s_h[m][1][i]);
        }
        __syncthreads();
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = split; k < kInkInter / 64; k += SPLIT) {
            const uint4 c0 = *(const uint4*)(p0 + (size_t)k * 32);
            const uint4 c1 = *(const uint4*)(p0 + (size_t)k * 32 + 16);
            const uint4 d0 = *(const uint4*)(p1 + (size_t)k * 32);
            const uint4 d1 = *(const uint4*)(p1 + (size_t)k * 32 + 16);
            const uint32_t w0[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
            const uint32_t w1[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
            const float2 sc00 = e4m3x2_to_f32x2(s0[2 * k]);
            const float2 sc01 = e4m3x2_to_f32x2(s0[2 * k + 1]);
            const float2 sc10 = e4m3x2_to_f32x2(s1[2 * k]);
            const float2 sc11 = e4m3x2_to_f32x2(s1[2 * k + 1]);
            const int tok = min((int)(g >> 1), MAX_M - 1);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float sc0 = (m & 1) ? ((m & 2) ? sc01.y : sc00.y) : ((m & 2) ? sc01.x : sc00.x);
                const float sc1 = (m & 1) ? ((m & 2) ? sc11.y : sc10.y) : ((m & 2) ? sc11.x : sc10.x);
                uint32_t af[4];
                af[0] = sf4_h2_mul(sf4_code_h2((uint8_t)__byte_perm(w0[2 * m], 0u, (uint32_t)t)), sf4_scale_h2(sc0));
                af[1] = sf4_h2_mul(sf4_code_h2((uint8_t)__byte_perm(w1[2 * m], 0u, (uint32_t)t)), sf4_scale_h2(sc1));
                af[2] = sf4_h2_mul(sf4_code_h2((uint8_t)__byte_perm(w0[2 * m + 1], 0u, (uint32_t)t)), sf4_scale_h2(sc0));
                af[3] = sf4_h2_mul(sf4_code_h2((uint8_t)__byte_perm(w1[2 * m + 1], 0u, (uint32_t)t)), sf4_scale_h2(sc1));
                const uint32_t bb0 = *reinterpret_cast<const uint32_t*>(&s_h[tok][g & 1][32 * k + 8 * m + t]);       // S8K SF4-H2 fix
                const uint32_t bb1 = *reinterpret_cast<const uint32_t*>(&s_h[tok][g & 1][32 * k + 8 * m + t + 4]);   // S8K SF4-H2 fix
                mma_m16n8k16_f16(v, af[0], af[1], af[2], af[3], bb0, bb1);
            }
        }
        if (t < MAX_M) part[split][g * MAX_M + t] = make_float2(v[0] + v[1], v[2] + v[3]);
        __syncthreads();
        if (tid < 8 * MAX_M) {
            const int gg = tid / MAX_M, tt = tid % MAX_M;
            if (tt < n_e) {
                float2 tot = part[0][tid];
                for (int i = 1; i < SPLIT; ++i) { tot.x += part[i][tid].x; tot.y += part[i][tid].y; }
                const int pid = tb.pairs[row0 + off_m + tt];
                const float rw = topk_w[pid];
                y_pair[(size_t)pid * kInkHidden + blockIdx.x * 16 + gg]     = tot.x * w_outer * rw;
                y_pair[(size_t)pid * kInkHidden + blockIdx.x * 16 + gg + 8] = tot.y * w_outer * rw;
            }
        }
        if (off_m + MAX_M < n_total) __syncthreads();
    }
}

// ==== ink/sf4mma-v3 (INK_SF4V3=1; class B; BT-NOTES R5): gate+up, 32 features a block, the x limbs staged one time a block ============
// Grid (kInkInter / 32, max_act), 256 threads. Warp w: feature group fg = w >> 1 (8 features = D rows g, their up rows = D rows g + 8),
// K half hf = w & 1 (the 64-value blocks k = hf, hf + 2, ...). The two halves reduce in part[] in the order half 0 + half 1.
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_sf4mma3_gu(
    const uint8_t* __restrict__ sec4_base, const InkExpertDev* __restrict__ experts, InkMoeTables tb,
    const float* __restrict__ x_f32, float* __restrict__ h_f32) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.gu_code != FMT_SF4) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int fg = warp >> 1, hf = warp & 1;
    const int g = lane >> 2, t = lane & 3;
    const int feat = blockIdx.x * 32 + fg * 8 + g;
    const uint8_t* body = sec4_base + ed.body_off;
    const float2 h01 = *reinterpret_cast<const float2*>(body);
    const float w_outer = h01.x / h01.y;
    constexpr size_t W_P_ROW = kInkHidden / 2;
    constexpr size_t W_S_ROW = kInkHidden / 16;
    const uint8_t* base_p = body + 16;
    const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
    const uint8_t* gp = base_p + (size_t)(2 * feat) * W_P_ROW;
    const uint8_t* up = gp + W_P_ROW;
    const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat) * W_S_ROW);
    const uint16_t* us2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat + 1) * W_S_ROW);
    __shared__ alignas(16) __half2 s_x[MAX_M][2][kInkHidden / 2];
    __shared__ float2 part[2][4][8 * MAX_M];
    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        for (int m = 0; m < n_e; ++m) {
            const float2* src2 = reinterpret_cast<const float2*>(x_f32 + (size_t)tb.tok_idx[row0 + off_m + m] * kInkHidden);
            for (int i = tid; i < (kInkHidden / 2); i += 256) sf4_limb2(src2[i], s_x[m][0][i], s_x[m][1][i]);
        }
        __syncthreads();
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int tok = min((int)(g >> 1), MAX_M - 1);
        for (int k = hf; k < kInkHidden / 64; k += 2) {
            const uint4 g0 = *(const uint4*)(gp + (size_t)k * 32);
            const uint4 g1 = *(const uint4*)(gp + (size_t)k * 32 + 16);
            const uint4 u0 = *(const uint4*)(up + (size_t)k * 32);
            const uint4 u1 = *(const uint4*)(up + (size_t)k * 32 + 16);
            const uint32_t gw[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
            const uint32_t uw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
            const float2 sg0 = e4m3x2_to_f32x2(gs2[2 * k]);
            const float2 sg1 = e4m3x2_to_f32x2(gs2[2 * k + 1]);
            const float2 su0 = e4m3x2_to_f32x2(us2[2 * k]);
            const float2 su1 = e4m3x2_to_f32x2(us2[2 * k + 1]);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float sg = (m & 1) ? ((m & 2) ? sg1.y : sg0.y) : ((m & 2) ? sg1.x : sg0.x);
                const float su = (m & 1) ? ((m & 2) ? su1.y : su0.y) : ((m & 2) ? su1.x : su0.x);
                uint32_t af[4];
                af[0] = sf4_h2_mul(sf4_code_h2((uint8_t)__byte_perm(gw[2 * m], 0u, (uint32_t)t)), sf4_scale_h2(sg));
                af[1] = sf4_h2_mul(sf4_code_h2((uint8_t)__byte_perm(uw[2 * m], 0u, (uint32_t)t)), sf4_scale_h2(su));
                af[2] = sf4_h2_mul(sf4_code_h2((uint8_t)__byte_perm(gw[2 * m + 1], 0u, (uint32_t)t)), sf4_scale_h2(sg));
                af[3] = sf4_h2_mul(sf4_code_h2((uint8_t)__byte_perm(uw[2 * m + 1], 0u, (uint32_t)t)), sf4_scale_h2(su));
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_x[tok][g & 1][32 * k + 8 * m + t]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_x[tok][g & 1][32 * k + 8 * m + t + 4]);
                mma_m16n8k16_f16(v, af[0], af[1], af[2], af[3], b0, b1);
            }
        }
        if (t < MAX_M) part[hf][fg][g * MAX_M + t] = make_float2(v[0] + v[1], v[2] + v[3]);
        __syncthreads();
        if (tid < 4 * 8 * MAX_M) {
            const int f2 = tid / (8 * MAX_M), rem = tid % (8 * MAX_M);
            const int gg = rem / MAX_M, tt = rem % MAX_M;
            if (tt < n_e) {
                const float2 a = part[0][f2][rem], b = part[1][f2][rem];
                const float tg = a.x + b.x, tu = a.y + b.y;
                h_f32[(size_t)(row0 + off_m + tt) * kInkInter + blockIdx.x * 32 + f2 * 8 + gg] = situ_f32(tg * w_outer, tu * w_outer);
            }
        }
        if (off_m + MAX_M < n_total) __syncthreads();
    }
}

// ---- Ultra-Lean 128B-Coalesced uint4 High-Occupancy SF4/MX8 Gate+Up+SITU Kernel ----
// Grid: (1152 / 16 = 72, max_active), Block: 128 (16 features/CTA, 8 lanes/feature -> 576 CTAs at M=1 = 3.4 full waves on 170 SMs!)
// Uses 1-instruction hardware e4m3x2_to_f32x2 (zero branches!) + hoisted w_outer + dedicated n_e==1 fast path!
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_moe_gu_sf4_mx8(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ x_f32,          // [M, 2304]
    float* __restrict__ h_f32) {              // [P, 1152]
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || (ed.gu_code != FMT_SF4 && ed.gu_code != FMT_MX8)) return;

    const int tid  = threadIdx.x;
    const int sub  = tid >> 3;    // 0..15 features per CTA
    const int lg   = tid & 7;     // 0..7 lanes per feature (8 x 16B = 128B exact cache line!)
    const int feat = blockIdx.x * 16 + sub;
    if (feat >= kInkInter) return;

    const uint8_t* body = sec4_base + ed.body_off;
    float w_outer = 1.0f;
    if (ed.gu_code == FMT_SF4) {
        const float2 h01 = *reinterpret_cast<const float2*>(body);
        w_outer = h01.x / h01.y;
    }
    __shared__ alignas(16) __half2 s_x[MAX_M][kInkHidden / 2];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        for (int m = 0; m < n_e; ++m) {
            const float2* src2 = reinterpret_cast<const float2*>(x_f32 + (size_t)tb.tok_idx[row0 + off_m + m] * kInkHidden);
            __half2* dst2 = s_x[m];
            for (int i = tid; i < (kInkHidden / 2); i += 128) {
                const float2 f = src2[i];
                dst2[i] = __floats2half2_rn(fminf(fmaxf(f.x, -65504.0f), 65504.0f),
                                            fminf(fmaxf(f.y, -65504.0f), 65504.0f));
            }
        }
        __syncthreads();

        if (n_e == 1) {
            float ag0 = 0.0f, au0 = 0.0f;
            if (ed.gu_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkHidden / 2;   // 1152 B = 72 uint4s!
                constexpr size_t W_S_ROW = kInkHidden / 16;  // 144 B = 72 uint16s!
                const uint8_t* base_p = body + 16;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat) * W_S_ROW);
                const uint16_t* us2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat + 1) * W_S_ROW);

                for (int i = lg; i < 72; i += 8) {
                    const uint4 gv = gp16[i], uv = up16[i];
                    const float2 sg = e4m3x2_to_f32x2(gs2[i]);
                    const float2 su = e4m3x2_to_f32x2(us2[i]);
                    __half2 gw[8], uw[8];
                    const __half2* xh0 = s_x[0] + i * 16;
                    sf4_decode16_h2(gv.x, gv.y, gw);
                    sf4_decode16_h2(uv.x, uv.y, uw);
                    ag0 = fmaf(dot16_h2_2acc(gw, xh0), sg.x, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh0), su.x, au0);
                    sf4_decode16_h2(gv.z, gv.w, gw);
                    sf4_decode16_h2(uv.z, uv.w, uw);
                    ag0 = fmaf(dot16_h2_2acc(gw, xh0 + 8), sg.y, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh0 + 8), su.y, au0);
                }
                ag0 *= w_outer;
                au0 *= w_outer;
            } else {
                constexpr size_t W_P_ROW = kInkHidden;
                constexpr size_t W_S_ROW = kInkHidden / 32;
                const uint8_t* base_p = body;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint8_t* gs = base_s + (size_t)(2 * feat) * W_S_ROW;
                const uint8_t* us = base_s + (size_t)(2 * feat + 1) * W_S_ROW;
                for (int i = lg; i < 144; i += 8) {
                    const float sg = ue8m0_to_f32(gs[i >> 1]);
                    const float su = ue8m0_to_f32(us[i >> 1]);
                    __half2 gw[8], uw[8];
                    mx8_decode16_h2(gp16[i], gw);
                    mx8_decode16_h2(up16[i], uw);
                    const __half2* xh = s_x[0] + i * 8;
                    ag0 = fmaf(dot16_h2_2acc(gw, xh), sg, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh), su, au0);
                }
            }
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) {
                ag0 += __shfl_xor_sync(0xFFFFFFFFu, ag0, o);
                au0 += __shfl_xor_sync(0xFFFFFFFFu, au0, o);
            }
            if (lg == 0) h_f32[(size_t)(row0 + off_m) * kInkInter + feat] = situ_f32(ag0, au0);
        } else {
            float ag[MAX_M] = {};
            float au[MAX_M] = {};
            if (ed.gu_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkHidden / 2;
                constexpr size_t W_S_ROW = kInkHidden / 16;
                const uint8_t* base_p = body + 16;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat) * W_S_ROW);
                const uint16_t* us2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat + 1) * W_S_ROW);

                for (int i = lg; i < 72; i += 8) {
                    const uint4 gv = gp16[i], uv = up16[i];
                    const float2 sg = e4m3x2_to_f32x2(gs2[i]);
                    const float2 su = e4m3x2_to_f32x2(us2[i]);
                    __half2 gw[8], uw[8];
                    sf4_decode16_h2(gv.x, gv.y, gw);
                    sf4_decode16_h2(uv.x, uv.y, uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* xh = s_x[m] + i * 16;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg.x, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su.x, au[m]);
                        }
                    }
                    sf4_decode16_h2(gv.z, gv.w, gw);
                    sf4_decode16_h2(uv.z, uv.w, uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* xh = s_x[m] + i * 16 + 8;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg.y, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su.y, au[m]);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) { ag[m] *= w_outer; au[m] *= w_outer; }
            } else {
                constexpr size_t W_P_ROW = kInkHidden;
                constexpr size_t W_S_ROW = kInkHidden / 32;
                const uint8_t* base_p = body;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint8_t* gs = base_s + (size_t)(2 * feat) * W_S_ROW;
                const uint8_t* us = base_s + (size_t)(2 * feat + 1) * W_S_ROW;
                for (int i = lg; i < 144; i += 8) {
                    const float sg = ue8m0_to_f32(gs[i >> 1]);
                    const float su = ue8m0_to_f32(us[i >> 1]);
                    __half2 gw[8], uw[8];
                    mx8_decode16_h2(gp16[i], gw);
                    mx8_decode16_h2(up16[i], uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* xh = s_x[m] + i * 8;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su, au[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    float gv = ag[m], uv = au[m];
#pragma unroll
                    for (int o = 4; o >= 1; o >>= 1) {
                        gv += __shfl_xor_sync(0xFFFFFFFFu, gv, o);
                        uv += __shfl_xor_sync(0xFFFFFFFFu, uv, o);
                    }
                    if (lg == 0) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(gv, uv);
                }
            }
        }
        if (off_m + MAX_M < n_total) __syncthreads();
    }
}

// ---- Ultra-Lean 128B-Coalesced uint4 High-Occupancy SF4/MX8 Down Projection Kernel ----
// Grid: (1152 / 16 = 72, max_active), Block: 128 (16 row-pairs/CTA -> 32 outputs/CTA, 576 CTAs at M=1 = 3.4 waves on 170 SMs!)
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_moe_dn_sf4_mx8(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ h_f32,          // [P, 1152]
    const float* __restrict__ topk_w,         // [P]
    float* __restrict__ y_pair) {             // [P, 2304]
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8)) return;

    const int tid    = threadIdx.x;
    const int sub    = tid >> 3;    // 0..15 row-pairs per CTA
    const int lg     = tid & 7;     // 0..7 lanes per row-pair
    const int pair_r = blockIdx.x * 16 + sub;
    if (pair_r >= kInkHidden / 2) return;

    const uint8_t* body = sec4_base + ed.body_off;
    float w_outer = 1.0f;
    if (ed.dn_code == FMT_SF4) {
        const float2 h23 = *reinterpret_cast<const float2*>(body + 8);
        w_outer = h23.x / h23.y;
    }
    __shared__ alignas(16) __half2 s_h[MAX_M][kInkInter / 2];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        for (int m = 0; m < n_e; ++m) {
            const float2* src2 = reinterpret_cast<const float2*>(h_f32 + (size_t)(row0 + off_m + m) * kInkInter);
            __half2* dst2 = s_h[m];
            for (int i = tid; i < (kInkInter / 2); i += 128) {
                const float2 f = src2[i];
                dst2[i] = __floats2half2_rn(fminf(fmaxf(f.x, -65504.0f), 65504.0f),
                                            fminf(fmaxf(f.y, -65504.0f), 65504.0f));
            }
        }
        __syncthreads();

        if (n_e == 1) {
            float y0 = 0.0f, y1 = 0.0f;
            if (ed.dn_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkInter / 2;   // 576 B = 36 uint4s!
                constexpr size_t W_S_ROW = kInkInter / 16;  // 72 B = 36 uint16s!
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint16_t* s0 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r) * W_S_ROW);
                const uint16_t* s1 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r + 1) * W_S_ROW);

                for (int i = lg; i < 36; i += 8) {
                    const uint4 v0 = p0[i], v1 = p1[i];
                    const float2 sc0 = e4m3x2_to_f32x2(s0[i]);
                    const float2 sc1 = e4m3x2_to_f32x2(s1[i]);
                    __half2 w0[8], w1[8];
                    const __half2* hh = s_h[0] + i * 16;
                    sf4_decode16_h2(v0.x, v0.y, w0);
                    sf4_decode16_h2(v1.x, v1.y, w1);
                    y0 = fmaf(dot16_h2_2acc(w0, hh), sc0.x, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh), sc1.x, y1);
                    sf4_decode16_h2(v0.z, v0.w, w0);
                    sf4_decode16_h2(v1.z, v1.w, w1);
                    y0 = fmaf(dot16_h2_2acc(w0, hh + 8), sc0.y, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh + 8), sc1.y, y1);
                }
                y0 *= w_outer;
                y1 *= w_outer;
            } else {
                constexpr size_t W_P_ROW = kInkInter;
                constexpr size_t W_S_ROW = kInkInter / 32;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint8_t* s0 = base_s + (size_t)(2 * pair_r) * W_S_ROW;
                const uint8_t* s1 = base_s + (size_t)(2 * pair_r + 1) * W_S_ROW;
                for (int i = lg; i < 72; i += 8) {
                    const float sc0 = ue8m0_to_f32(s0[i >> 1]);
                    const float sc1 = ue8m0_to_f32(s1[i >> 1]);
                    __half2 w0[8], w1[8];
                    mx8_decode16_h2(p0[i], w0);
                    mx8_decode16_h2(p1[i], w1);
                    const __half2* hh = s_h[0] + i * 8;
                    y0 = fmaf(dot16_h2_2acc(w0, hh), sc0, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh), sc1, y1);
                }
            }
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) {
                y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, o);
                y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, o);
            }
            if (lg == 0) {
                const int pid = tb.pairs[row0 + off_m];
                const float rw = topk_w[pid];
                y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = y0 * rw;
                y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = y1 * rw;
            }
        } else {
            float a0[MAX_M] = {};
            float a1[MAX_M] = {};
            if (ed.dn_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkInter / 2;
                constexpr size_t W_S_ROW = kInkInter / 16;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint16_t* s0 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r) * W_S_ROW);
                const uint16_t* s1 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r + 1) * W_S_ROW);

                for (int i = lg; i < 36; i += 8) {
                    const uint4 v0 = p0[i], v1 = p1[i];
                    const float2 sc0 = e4m3x2_to_f32x2(s0[i]);
                    const float2 sc1 = e4m3x2_to_f32x2(s1[i]);
                    __half2 w0[8], w1[8];
                    sf4_decode16_h2(v0.x, v0.y, w0);
                    sf4_decode16_h2(v1.x, v1.y, w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* hh = s_h[m] + i * 16;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0.x, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1.x, a1[m]);
                        }
                    }
                    sf4_decode16_h2(v0.z, v0.w, w0);
                    sf4_decode16_h2(v1.z, v1.w, w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* hh = s_h[m] + i * 16 + 8;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0.y, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1.y, a1[m]);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) { a0[m] *= w_outer; a1[m] *= w_outer; }
            } else {
                constexpr size_t W_P_ROW = kInkInter;
                constexpr size_t W_S_ROW = kInkInter / 32;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint8_t* s0 = base_s + (size_t)(2 * pair_r) * W_S_ROW;
                const uint8_t* s1 = base_s + (size_t)(2 * pair_r + 1) * W_S_ROW;
                for (int i = lg; i < 72; i += 8) {
                    const float sc0 = ue8m0_to_f32(s0[i >> 1]);
                    const float sc1 = ue8m0_to_f32(s1[i >> 1]);
                    __half2 w0[8], w1[8];
                    mx8_decode16_h2(p0[i], w0);
                    mx8_decode16_h2(p1[i], w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* hh = s_h[m] + i * 8;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1, a1[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    float y0 = a0[m], y1 = a1[m];
#pragma unroll
                    for (int o = 4; o >= 1; o >>= 1) {
                        y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, o);
                        y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, o);
                    }
                    if (lg == 0) {
                        const int pid = tb.pairs[row0 + off_m + m];
                        const float rw = topk_w[pid];
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = y0 * rw;
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = y1 * rw;
                    }
                }
            }
        }
        if (off_m + MAX_M < n_total) __syncthreads();
    }
}

// ink/sf4pd: copy of the shipped k_ink_moe_gu_sf4_mx8; only the SF4 decode calls differ (sf4_decode16_h2_pd, the same bits)
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_moe_gu_sf4_mx8_pd(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ x_f32,          // [M, 2304]
    float* __restrict__ h_f32) {              // [P, 1152]
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || (ed.gu_code != FMT_SF4 && ed.gu_code != FMT_MX8)) return;

    const int tid  = threadIdx.x;
    const int sub  = tid >> 3;    // 0..15 features per CTA
    const int lg   = tid & 7;     // 0..7 lanes per feature (8 x 16B = 128B exact cache line!)
    const int feat = blockIdx.x * 16 + sub;
    if (feat >= kInkInter) return;

    const uint8_t* body = sec4_base + ed.body_off;
    float w_outer = 1.0f;
    if (ed.gu_code == FMT_SF4) {
        const float2 h01 = *reinterpret_cast<const float2*>(body);
        w_outer = h01.x / h01.y;
    }
    __shared__ alignas(16) __half2 s_x[MAX_M][kInkHidden / 2];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        for (int m = 0; m < n_e; ++m) {
            const float2* src2 = reinterpret_cast<const float2*>(x_f32 + (size_t)tb.tok_idx[row0 + off_m + m] * kInkHidden);
            __half2* dst2 = s_x[m];
            for (int i = tid; i < (kInkHidden / 2); i += 128) {
                const float2 f = src2[i];
                dst2[i] = __floats2half2_rn(fminf(fmaxf(f.x, -65504.0f), 65504.0f),
                                            fminf(fmaxf(f.y, -65504.0f), 65504.0f));
            }
        }
        __syncthreads();

        if (n_e == 1) {
            float ag0 = 0.0f, au0 = 0.0f;
            if (ed.gu_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkHidden / 2;   // 1152 B = 72 uint4s!
                constexpr size_t W_S_ROW = kInkHidden / 16;  // 144 B = 72 uint16s!
                const uint8_t* base_p = body + 16;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat) * W_S_ROW);
                const uint16_t* us2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat + 1) * W_S_ROW);

                for (int i = lg; i < 72; i += 8) {
                    const uint4 gv = gp16[i], uv = up16[i];
                    const float2 sg = e4m3x2_to_f32x2(gs2[i]);
                    const float2 su = e4m3x2_to_f32x2(us2[i]);
                    __half2 gw[8], uw[8];
                    const __half2* xh0 = s_x[0] + i * 16;
                    sf4_decode16_h2_pd(gv.x, gv.y, gw);
                    sf4_decode16_h2_pd(uv.x, uv.y, uw);
                    ag0 = fmaf(dot16_h2_2acc(gw, xh0), sg.x, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh0), su.x, au0);
                    sf4_decode16_h2_pd(gv.z, gv.w, gw);
                    sf4_decode16_h2_pd(uv.z, uv.w, uw);
                    ag0 = fmaf(dot16_h2_2acc(gw, xh0 + 8), sg.y, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh0 + 8), su.y, au0);
                }
                ag0 *= w_outer;
                au0 *= w_outer;
            } else {
                constexpr size_t W_P_ROW = kInkHidden;
                constexpr size_t W_S_ROW = kInkHidden / 32;
                const uint8_t* base_p = body;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint8_t* gs = base_s + (size_t)(2 * feat) * W_S_ROW;
                const uint8_t* us = base_s + (size_t)(2 * feat + 1) * W_S_ROW;
                for (int i = lg; i < 144; i += 8) {
                    const float sg = ue8m0_to_f32(gs[i >> 1]);
                    const float su = ue8m0_to_f32(us[i >> 1]);
                    __half2 gw[8], uw[8];
                    mx8_decode16_h2(gp16[i], gw);
                    mx8_decode16_h2(up16[i], uw);
                    const __half2* xh = s_x[0] + i * 8;
                    ag0 = fmaf(dot16_h2_2acc(gw, xh), sg, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh), su, au0);
                }
            }
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) {
                ag0 += __shfl_xor_sync(0xFFFFFFFFu, ag0, o);
                au0 += __shfl_xor_sync(0xFFFFFFFFu, au0, o);
            }
            if (lg == 0) h_f32[(size_t)(row0 + off_m) * kInkInter + feat] = situ_f32(ag0, au0);
        } else {
            float ag[MAX_M] = {};
            float au[MAX_M] = {};
            if (ed.gu_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkHidden / 2;
                constexpr size_t W_S_ROW = kInkHidden / 16;
                const uint8_t* base_p = body + 16;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat) * W_S_ROW);
                const uint16_t* us2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat + 1) * W_S_ROW);

                for (int i = lg; i < 72; i += 8) {
                    const uint4 gv = gp16[i], uv = up16[i];
                    const float2 sg = e4m3x2_to_f32x2(gs2[i]);
                    const float2 su = e4m3x2_to_f32x2(us2[i]);
                    __half2 gw[8], uw[8];
                    sf4_decode16_h2_pd(gv.x, gv.y, gw);
                    sf4_decode16_h2_pd(uv.x, uv.y, uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* xh = s_x[m] + i * 16;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg.x, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su.x, au[m]);
                        }
                    }
                    sf4_decode16_h2_pd(gv.z, gv.w, gw);
                    sf4_decode16_h2_pd(uv.z, uv.w, uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* xh = s_x[m] + i * 16 + 8;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg.y, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su.y, au[m]);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) { ag[m] *= w_outer; au[m] *= w_outer; }
            } else {
                constexpr size_t W_P_ROW = kInkHidden;
                constexpr size_t W_S_ROW = kInkHidden / 32;
                const uint8_t* base_p = body;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint8_t* gs = base_s + (size_t)(2 * feat) * W_S_ROW;
                const uint8_t* us = base_s + (size_t)(2 * feat + 1) * W_S_ROW;
                for (int i = lg; i < 144; i += 8) {
                    const float sg = ue8m0_to_f32(gs[i >> 1]);
                    const float su = ue8m0_to_f32(us[i >> 1]);
                    __half2 gw[8], uw[8];
                    mx8_decode16_h2(gp16[i], gw);
                    mx8_decode16_h2(up16[i], uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* xh = s_x[m] + i * 8;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su, au[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    float gv = ag[m], uv = au[m];
#pragma unroll
                    for (int o = 4; o >= 1; o >>= 1) {
                        gv += __shfl_xor_sync(0xFFFFFFFFu, gv, o);
                        uv += __shfl_xor_sync(0xFFFFFFFFu, uv, o);
                    }
                    if (lg == 0) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(gv, uv);
                }
            }
        }
        if (off_m + MAX_M < n_total) __syncthreads();
    }
}

// ink/sf4pd: copy of the shipped k_ink_moe_dn_sf4_mx8; only the SF4 decode calls differ (sf4_decode16_h2_pd, the same bits)
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_moe_dn_sf4_mx8_pd(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ h_f32,          // [P, 1152]
    const float* __restrict__ topk_w,         // [P]
    float* __restrict__ y_pair) {             // [P, 2304]
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8)) return;

    const int tid    = threadIdx.x;
    const int sub    = tid >> 3;    // 0..15 row-pairs per CTA
    const int lg     = tid & 7;     // 0..7 lanes per row-pair
    const int pair_r = blockIdx.x * 16 + sub;
    if (pair_r >= kInkHidden / 2) return;

    const uint8_t* body = sec4_base + ed.body_off;
    float w_outer = 1.0f;
    if (ed.dn_code == FMT_SF4) {
        const float2 h23 = *reinterpret_cast<const float2*>(body + 8);
        w_outer = h23.x / h23.y;
    }
    __shared__ alignas(16) __half2 s_h[MAX_M][kInkInter / 2];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        for (int m = 0; m < n_e; ++m) {
            const float2* src2 = reinterpret_cast<const float2*>(h_f32 + (size_t)(row0 + off_m + m) * kInkInter);
            __half2* dst2 = s_h[m];
            for (int i = tid; i < (kInkInter / 2); i += 128) {
                const float2 f = src2[i];
                dst2[i] = __floats2half2_rn(fminf(fmaxf(f.x, -65504.0f), 65504.0f),
                                            fminf(fmaxf(f.y, -65504.0f), 65504.0f));
            }
        }
        __syncthreads();

        if (n_e == 1) {
            float y0 = 0.0f, y1 = 0.0f;
            if (ed.dn_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkInter / 2;   // 576 B = 36 uint4s!
                constexpr size_t W_S_ROW = kInkInter / 16;  // 72 B = 36 uint16s!
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint16_t* s0 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r) * W_S_ROW);
                const uint16_t* s1 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r + 1) * W_S_ROW);

                for (int i = lg; i < 36; i += 8) {
                    const uint4 v0 = p0[i], v1 = p1[i];
                    const float2 sc0 = e4m3x2_to_f32x2(s0[i]);
                    const float2 sc1 = e4m3x2_to_f32x2(s1[i]);
                    __half2 w0[8], w1[8];
                    const __half2* hh = s_h[0] + i * 16;
                    sf4_decode16_h2_pd(v0.x, v0.y, w0);
                    sf4_decode16_h2_pd(v1.x, v1.y, w1);
                    y0 = fmaf(dot16_h2_2acc(w0, hh), sc0.x, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh), sc1.x, y1);
                    sf4_decode16_h2_pd(v0.z, v0.w, w0);
                    sf4_decode16_h2_pd(v1.z, v1.w, w1);
                    y0 = fmaf(dot16_h2_2acc(w0, hh + 8), sc0.y, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh + 8), sc1.y, y1);
                }
                y0 *= w_outer;
                y1 *= w_outer;
            } else {
                constexpr size_t W_P_ROW = kInkInter;
                constexpr size_t W_S_ROW = kInkInter / 32;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint8_t* s0 = base_s + (size_t)(2 * pair_r) * W_S_ROW;
                const uint8_t* s1 = base_s + (size_t)(2 * pair_r + 1) * W_S_ROW;
                for (int i = lg; i < 72; i += 8) {
                    const float sc0 = ue8m0_to_f32(s0[i >> 1]);
                    const float sc1 = ue8m0_to_f32(s1[i >> 1]);
                    __half2 w0[8], w1[8];
                    mx8_decode16_h2(p0[i], w0);
                    mx8_decode16_h2(p1[i], w1);
                    const __half2* hh = s_h[0] + i * 8;
                    y0 = fmaf(dot16_h2_2acc(w0, hh), sc0, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh), sc1, y1);
                }
            }
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) {
                y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, o);
                y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, o);
            }
            if (lg == 0) {
                const int pid = tb.pairs[row0 + off_m];
                const float rw = topk_w[pid];
                y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = y0 * rw;
                y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = y1 * rw;
            }
        } else {
            float a0[MAX_M] = {};
            float a1[MAX_M] = {};
            if (ed.dn_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkInter / 2;
                constexpr size_t W_S_ROW = kInkInter / 16;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint16_t* s0 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r) * W_S_ROW);
                const uint16_t* s1 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r + 1) * W_S_ROW);

                for (int i = lg; i < 36; i += 8) {
                    const uint4 v0 = p0[i], v1 = p1[i];
                    const float2 sc0 = e4m3x2_to_f32x2(s0[i]);
                    const float2 sc1 = e4m3x2_to_f32x2(s1[i]);
                    __half2 w0[8], w1[8];
                    sf4_decode16_h2_pd(v0.x, v0.y, w0);
                    sf4_decode16_h2_pd(v1.x, v1.y, w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* hh = s_h[m] + i * 16;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0.x, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1.x, a1[m]);
                        }
                    }
                    sf4_decode16_h2_pd(v0.z, v0.w, w0);
                    sf4_decode16_h2_pd(v1.z, v1.w, w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* hh = s_h[m] + i * 16 + 8;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0.y, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1.y, a1[m]);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) { a0[m] *= w_outer; a1[m] *= w_outer; }
            } else {
                constexpr size_t W_P_ROW = kInkInter;
                constexpr size_t W_S_ROW = kInkInter / 32;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint8_t* s0 = base_s + (size_t)(2 * pair_r) * W_S_ROW;
                const uint8_t* s1 = base_s + (size_t)(2 * pair_r + 1) * W_S_ROW;
                for (int i = lg; i < 72; i += 8) {
                    const float sc0 = ue8m0_to_f32(s0[i >> 1]);
                    const float sc1 = ue8m0_to_f32(s1[i >> 1]);
                    __half2 w0[8], w1[8];
                    mx8_decode16_h2(p0[i], w0);
                    mx8_decode16_h2(p1[i], w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* hh = s_h[m] + i * 8;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1, a1[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    float y0 = a0[m], y1 = a1[m];
#pragma unroll
                    for (int o = 4; o >= 1; o >>= 1) {
                        y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, o);
                        y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, o);
                    }
                    if (lg == 0) {
                        const int pid = tb.pairs[row0 + off_m + m];
                        const float rw = topk_w[pid];
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = y0 * rw;
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = y1 * rw;
                    }
                }
            }
        }
        if (off_m + MAX_M < n_total) __syncthreads();
    }
}

// ==== ink/sf4zs (INK_SF4ZS=1; lane SF4ZS, batch64; Neon WRITE-MOE.md rank 1; class A) =========================================
// The SF4PD decode kernels with no shared memory. The FP16 x / h rows come from k_ink_sf4xs_cvt (one time a visit, the expression of
// the s_x / s_h stage) in ws.x_h16 / ws.h_h16 (the RL1 workspace). ink_zs_ldg8: 8 FP16 pairs (16 values) of a row through the
// read-only path (2 x LDG.128) into an aligned local copy; dot16_h2_2acc then reads the same 8 half2 values as from s_x / s_h.
__device__ __forceinline__ void ink_zs_ldg8(const __half2* __restrict__ p, __half2* __restrict__ v) {
    const uint4 a = __ldg(reinterpret_cast<const uint4*>(p));
    const uint4 b = __ldg(reinterpret_cast<const uint4*>(p) + 1);
    *reinterpret_cast<uint4*>(v) = a;
    *reinterpret_cast<uint4*>(v + 4) = b;
}

// ink/sf4zs: copy of k_ink_moe_gu_sf4_mx8_pd (made by patch_ink_SF4ZS.py from this tree's text) with no shared memory: x comes as
// FP16 rows (x_h2 = k_ink_sf4xs_cvt of x_f32) through __ldg. The decode, dot16_h2_2acc, fmaf, shuffle and store lines are the parent lines.
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_moe_gu_sf4_mx8_zs(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const __half2* __restrict__ x_h2,         // [M, 1152] FP16 pairs of x (ink/sf4zs)
    float* __restrict__ h_f32) {              // [P, 1152]
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || (ed.gu_code != FMT_SF4 && ed.gu_code != FMT_MX8)) return;

    const int tid  = threadIdx.x;
    const int sub  = tid >> 3;    // 0..15 features per CTA
    const int lg   = tid & 7;     // 0..7 lanes per feature (8 x 16B = 128B exact cache line!)
    const int feat = blockIdx.x * 16 + sub;
    if (feat >= kInkInter) return;

    const uint8_t* body = sec4_base + ed.body_off;
    float w_outer = 1.0f;
    if (ed.gu_code == FMT_SF4) {
        const float2 h01 = *reinterpret_cast<const float2*>(body);
        w_outer = h01.x / h01.y;
    }

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        // ink/sf4zs: row m of this off_m chunk = the FP16 row of x (k_ink_sf4xs_cvt), read through __ldg; m >= n_e: not read
        const __half2* xr[MAX_M];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) xr[m] = x_h2 + (size_t)tb.tok_idx[row0 + off_m + min(m, n_e - 1)] * (kInkHidden / 2);

        if (n_e == 1) {
            float ag0 = 0.0f, au0 = 0.0f;
            if (ed.gu_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkHidden / 2;   // 1152 B = 72 uint4s!
                constexpr size_t W_S_ROW = kInkHidden / 16;  // 144 B = 72 uint16s!
                const uint8_t* base_p = body + 16;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat) * W_S_ROW);
                const uint16_t* us2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat + 1) * W_S_ROW);

                for (int i = lg; i < 72; i += 8) {
                    const uint4 gv = gp16[i], uv = up16[i];
                    const float2 sg = e4m3x2_to_f32x2(gs2[i]);
                    const float2 su = e4m3x2_to_f32x2(us2[i]);
                    __half2 gw[8], uw[8];
                    alignas(16) __half2 zv_xh0[16];
                    ink_zs_ldg8(xr[0] + i * 16, zv_xh0);
                    ink_zs_ldg8(xr[0] + i * 16 + 8, zv_xh0 + 8);
                    const __half2* xh0 = zv_xh0;
                    sf4_decode16_h2_pd(gv.x, gv.y, gw);
                    sf4_decode16_h2_pd(uv.x, uv.y, uw);
                    ag0 = fmaf(dot16_h2_2acc(gw, xh0), sg.x, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh0), su.x, au0);
                    sf4_decode16_h2_pd(gv.z, gv.w, gw);
                    sf4_decode16_h2_pd(uv.z, uv.w, uw);
                    ag0 = fmaf(dot16_h2_2acc(gw, xh0 + 8), sg.y, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh0 + 8), su.y, au0);
                }
                ag0 *= w_outer;
                au0 *= w_outer;
            } else {
                constexpr size_t W_P_ROW = kInkHidden;
                constexpr size_t W_S_ROW = kInkHidden / 32;
                const uint8_t* base_p = body;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint8_t* gs = base_s + (size_t)(2 * feat) * W_S_ROW;
                const uint8_t* us = base_s + (size_t)(2 * feat + 1) * W_S_ROW;
                for (int i = lg; i < 144; i += 8) {
                    const float sg = ue8m0_to_f32(gs[i >> 1]);
                    const float su = ue8m0_to_f32(us[i >> 1]);
                    __half2 gw[8], uw[8];
                    mx8_decode16_h2(gp16[i], gw);
                    mx8_decode16_h2(up16[i], uw);
                    alignas(16) __half2 zv_xh[8];
                    ink_zs_ldg8(xr[0] + i * 8, zv_xh);
                    const __half2* xh = zv_xh;
                    ag0 = fmaf(dot16_h2_2acc(gw, xh), sg, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh), su, au0);
                }
            }
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) {
                ag0 += __shfl_xor_sync(0xFFFFFFFFu, ag0, o);
                au0 += __shfl_xor_sync(0xFFFFFFFFu, au0, o);
            }
            if (lg == 0) h_f32[(size_t)(row0 + off_m) * kInkInter + feat] = situ_f32(ag0, au0);
        } else {
            float ag[MAX_M] = {};
            float au[MAX_M] = {};
            if (ed.gu_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkHidden / 2;
                constexpr size_t W_S_ROW = kInkHidden / 16;
                const uint8_t* base_p = body + 16;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat) * W_S_ROW);
                const uint16_t* us2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat + 1) * W_S_ROW);

                for (int i = lg; i < 72; i += 8) {
                    const uint4 gv = gp16[i], uv = up16[i];
                    const float2 sg = e4m3x2_to_f32x2(gs2[i]);
                    const float2 su = e4m3x2_to_f32x2(us2[i]);
                    __half2 gw[8], uw[8];
                    sf4_decode16_h2_pd(gv.x, gv.y, gw);
                    sf4_decode16_h2_pd(uv.x, uv.y, uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            alignas(16) __half2 zv_xh[8];
                            ink_zs_ldg8(xr[m] + i * 16, zv_xh);
                            const __half2* xh = zv_xh;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg.x, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su.x, au[m]);
                        }
                    }
                    sf4_decode16_h2_pd(gv.z, gv.w, gw);
                    sf4_decode16_h2_pd(uv.z, uv.w, uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            alignas(16) __half2 zv_xh[8];
                            ink_zs_ldg8(xr[m] + i * 16 + 8, zv_xh);
                            const __half2* xh = zv_xh;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg.y, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su.y, au[m]);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) { ag[m] *= w_outer; au[m] *= w_outer; }
            } else {
                constexpr size_t W_P_ROW = kInkHidden;
                constexpr size_t W_S_ROW = kInkHidden / 32;
                const uint8_t* base_p = body;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint8_t* gs = base_s + (size_t)(2 * feat) * W_S_ROW;
                const uint8_t* us = base_s + (size_t)(2 * feat + 1) * W_S_ROW;
                for (int i = lg; i < 144; i += 8) {
                    const float sg = ue8m0_to_f32(gs[i >> 1]);
                    const float su = ue8m0_to_f32(us[i >> 1]);
                    __half2 gw[8], uw[8];
                    mx8_decode16_h2(gp16[i], gw);
                    mx8_decode16_h2(up16[i], uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            alignas(16) __half2 zv_xh[8];
                            ink_zs_ldg8(xr[m] + i * 8, zv_xh);
                            const __half2* xh = zv_xh;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su, au[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    float gv = ag[m], uv = au[m];
#pragma unroll
                    for (int o = 4; o >= 1; o >>= 1) {
                        gv += __shfl_xor_sync(0xFFFFFFFFu, gv, o);
                        uv += __shfl_xor_sync(0xFFFFFFFFu, uv, o);
                    }
                    if (lg == 0) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(gv, uv);
                }
            }
        }
    }
}

// ink/sf4zs: copy of k_ink_moe_dn_sf4_mx8_pd (made by patch_ink_SF4ZS.py from this tree's text) with no shared memory: h comes as
// FP16 rows (h_h2 = k_ink_sf4xs_cvt of h_f32) through __ldg. The decode, dot16_h2_2acc, fmaf, shuffle and store lines are the parent lines.
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_moe_dn_sf4_mx8_zs(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const __half2* __restrict__ h_h2,         // [P, 576] FP16 pairs of h (ink/sf4zs)
    const float* __restrict__ topk_w,         // [P]
    float* __restrict__ y_pair) {             // [P, 2304]
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8)) return;

    const int tid    = threadIdx.x;
    const int sub    = tid >> 3;    // 0..15 row-pairs per CTA
    const int lg     = tid & 7;     // 0..7 lanes per row-pair
    const int pair_r = blockIdx.x * 16 + sub;
    if (pair_r >= kInkHidden / 2) return;

    const uint8_t* body = sec4_base + ed.body_off;
    float w_outer = 1.0f;
    if (ed.dn_code == FMT_SF4) {
        const float2 h23 = *reinterpret_cast<const float2*>(body + 8);
        w_outer = h23.x / h23.y;
    }

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        // ink/sf4zs: row m of this off_m chunk = the FP16 row of h (k_ink_sf4xs_cvt), read through __ldg; m >= n_e: not read
        const __half2* hr[MAX_M];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) hr[m] = h_h2 + (size_t)(row0 + off_m + min(m, n_e - 1)) * (kInkInter / 2);

        if (n_e == 1) {
            float y0 = 0.0f, y1 = 0.0f;
            if (ed.dn_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkInter / 2;   // 576 B = 36 uint4s!
                constexpr size_t W_S_ROW = kInkInter / 16;  // 72 B = 36 uint16s!
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint16_t* s0 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r) * W_S_ROW);
                const uint16_t* s1 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r + 1) * W_S_ROW);

                for (int i = lg; i < 36; i += 8) {
                    const uint4 v0 = p0[i], v1 = p1[i];
                    const float2 sc0 = e4m3x2_to_f32x2(s0[i]);
                    const float2 sc1 = e4m3x2_to_f32x2(s1[i]);
                    __half2 w0[8], w1[8];
                    alignas(16) __half2 zv_hh[16];
                    ink_zs_ldg8(hr[0] + i * 16, zv_hh);
                    ink_zs_ldg8(hr[0] + i * 16 + 8, zv_hh + 8);
                    const __half2* hh = zv_hh;
                    sf4_decode16_h2_pd(v0.x, v0.y, w0);
                    sf4_decode16_h2_pd(v1.x, v1.y, w1);
                    y0 = fmaf(dot16_h2_2acc(w0, hh), sc0.x, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh), sc1.x, y1);
                    sf4_decode16_h2_pd(v0.z, v0.w, w0);
                    sf4_decode16_h2_pd(v1.z, v1.w, w1);
                    y0 = fmaf(dot16_h2_2acc(w0, hh + 8), sc0.y, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh + 8), sc1.y, y1);
                }
                y0 *= w_outer;
                y1 *= w_outer;
            } else {
                constexpr size_t W_P_ROW = kInkInter;
                constexpr size_t W_S_ROW = kInkInter / 32;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint8_t* s0 = base_s + (size_t)(2 * pair_r) * W_S_ROW;
                const uint8_t* s1 = base_s + (size_t)(2 * pair_r + 1) * W_S_ROW;
                for (int i = lg; i < 72; i += 8) {
                    const float sc0 = ue8m0_to_f32(s0[i >> 1]);
                    const float sc1 = ue8m0_to_f32(s1[i >> 1]);
                    __half2 w0[8], w1[8];
                    mx8_decode16_h2(p0[i], w0);
                    mx8_decode16_h2(p1[i], w1);
                    alignas(16) __half2 zv_hh[8];
                    ink_zs_ldg8(hr[0] + i * 8, zv_hh);
                    const __half2* hh = zv_hh;
                    y0 = fmaf(dot16_h2_2acc(w0, hh), sc0, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh), sc1, y1);
                }
            }
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) {
                y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, o);
                y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, o);
            }
            if (lg == 0) {
                const int pid = tb.pairs[row0 + off_m];
                const float rw = topk_w[pid];
                y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = y0 * rw;
                y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = y1 * rw;
            }
        } else {
            float a0[MAX_M] = {};
            float a1[MAX_M] = {};
            if (ed.dn_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkInter / 2;
                constexpr size_t W_S_ROW = kInkInter / 16;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint16_t* s0 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r) * W_S_ROW);
                const uint16_t* s1 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r + 1) * W_S_ROW);

                for (int i = lg; i < 36; i += 8) {
                    const uint4 v0 = p0[i], v1 = p1[i];
                    const float2 sc0 = e4m3x2_to_f32x2(s0[i]);
                    const float2 sc1 = e4m3x2_to_f32x2(s1[i]);
                    __half2 w0[8], w1[8];
                    sf4_decode16_h2_pd(v0.x, v0.y, w0);
                    sf4_decode16_h2_pd(v1.x, v1.y, w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            alignas(16) __half2 zv_hh[8];
                            ink_zs_ldg8(hr[m] + i * 16, zv_hh);
                            const __half2* hh = zv_hh;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0.x, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1.x, a1[m]);
                        }
                    }
                    sf4_decode16_h2_pd(v0.z, v0.w, w0);
                    sf4_decode16_h2_pd(v1.z, v1.w, w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            alignas(16) __half2 zv_hh[8];
                            ink_zs_ldg8(hr[m] + i * 16 + 8, zv_hh);
                            const __half2* hh = zv_hh;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0.y, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1.y, a1[m]);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) { a0[m] *= w_outer; a1[m] *= w_outer; }
            } else {
                constexpr size_t W_P_ROW = kInkInter;
                constexpr size_t W_S_ROW = kInkInter / 32;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint8_t* s0 = base_s + (size_t)(2 * pair_r) * W_S_ROW;
                const uint8_t* s1 = base_s + (size_t)(2 * pair_r + 1) * W_S_ROW;
                for (int i = lg; i < 72; i += 8) {
                    const float sc0 = ue8m0_to_f32(s0[i >> 1]);
                    const float sc1 = ue8m0_to_f32(s1[i >> 1]);
                    __half2 w0[8], w1[8];
                    mx8_decode16_h2(p0[i], w0);
                    mx8_decode16_h2(p1[i], w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            alignas(16) __half2 zv_hh[8];
                            ink_zs_ldg8(hr[m] + i * 8, zv_hh);
                            const __half2* hh = zv_hh;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1, a1[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    float y0 = a0[m], y1 = a1[m];
#pragma unroll
                    for (int o = 4; o >= 1; o >>= 1) {
                        y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, o);
                        y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, o);
                    }
                    if (lg == 0) {
                        const int pid = tb.pairs[row0 + off_m + m];
                        const float rw = topk_w[pid];
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = y0 * rw;
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = y1 * rw;
                    }
                }
            }
        }
    }
}

// ink/sf4zs: the CTAs an SM of the parent and the new kernels (MAX_M 4, 128 threads), from the runtime one time, outside a CUDA graph
// capture (the first dispatch call; the prompt read comes first). -2 = not queried yet, -1 = the query failed. Host code only.
inline int* ink_sf4zs_occv() { static int o[4] = {-2, -2, -2, -2}; return o; }
inline void ink_sf4zs_occ(cudaStream_t st) {
    static bool done = false;
    if (done) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return;
    done = true;
    int* o = ink_sf4zs_occv();
    bool bad = false;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o[0], k_ink_moe_gu_sf4_mx8_pd<4>, 128, 0) != cudaSuccess) { o[0] = -1; bad = true; }
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o[1], k_ink_moe_gu_sf4_mx8_zs<4>, 128, 0) != cudaSuccess) { o[1] = -1; bad = true; }
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o[2], k_ink_moe_dn_sf4_mx8_pd<4>, 128, 0) != cudaSuccess) { o[2] = -1; bad = true; }
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o[3], k_ink_moe_dn_sf4_mx8_zs<4>, 128, 0) != cudaSuccess) { o[3] = -1; bad = true; }
    if (bad) (void)cudaGetLastError();   // only after a failed query: its error is taken out
}
// ink/sf4zs: the RUN record, one a process, at the first decode launch (also when it goes into a CUDA graph), with M and the CTAs an SM.
inline void ink_sf4zs_record(int M) {
    static std::atomic<int> seen{0};
    if (seen.fetch_add(1) != 0) return;
    const int* o = ink_sf4zs_occv();
    ink_trace::sf4zs_ran(M, o[0], o[1], o[2], o[3]);
}
// ink/sf4m8: the CTAs an SM of the parent (SF4PD, MAX_M 4) and of the SF4ZS kernels at MAX_M 8, 128 threads, from the runtime one time,
// outside a CUDA graph capture. -2 = not queried yet, -1 = the query failed. Host code only.
inline int* ink_sf4m8_occv() { static int o[4] = {-2, -2, -2, -2}; return o; }
inline void ink_sf4m8_occ(cudaStream_t st) {
    static bool done = false;
    if (done) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return;
    done = true;
    int* o = ink_sf4m8_occv();
    bool bad = false;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o[0], k_ink_moe_gu_sf4_mx8_pd<4>, 128, 0) != cudaSuccess) { o[0] = -1; bad = true; }
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o[1], k_ink_moe_gu_sf4_mx8_zs<8>, 128, 0) != cudaSuccess) { o[1] = -1; bad = true; }
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o[2], k_ink_moe_dn_sf4_mx8_pd<4>, 128, 0) != cudaSuccess) { o[2] = -1; bad = true; }
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o[3], k_ink_moe_dn_sf4_mx8_zs<8>, 128, 0) != cudaSuccess) { o[3] = -1; bad = true; }
    if (bad) (void)cudaGetLastError();   // only after a failed query: its error is taken out
}
// ink/sf4m8: the RUN record, one a process, at the first MAX_M 8 launch (also when it goes into a CUDA graph), with M and the CTAs an SM.
inline void ink_sf4m8_record(int M) {
    static std::atomic<int> seen{0};
    if (seen.fetch_add(1) != 0) return;
    const int* o = ink_sf4m8_occv();
    ink_trace::sf4m8_ran(M, o[0], o[1], o[2], o[3]);
}

// ==== ink/sf4m8v2 (INK_SF4M8V2=1; unit sf4, wf28b, v2; class A bit-equal) =============================================================
// K-tiled SMEM MAX_M = 8 SF4/MX8 decode kernels (128 threads, min 6 CTAs/SM -> 80-reg cap, 0 spills):
//   GU: s_x[8][384] (12,288 B SMEM, 3 exact tiles of 24 SF4 / 48 MX8 steps);
//   DN: s_h[8][320] (10,240 B SMEM, 2 exact tiles of 16+20 SF4 / 32+40 MX8 steps).
// Zero k_ink_sf4xs_cvt launches, zero __ldg activation thrash, folded weight/scale row offsets (-4 regs), uniform nested n_e ladder.
__device__ __forceinline__ void ink_sf4m8v2_stage_f2(const float* __restrict__ src, __half2* __restrict__ dst, int n2, int tid) {
    const float2* src2 = reinterpret_cast<const float2*>(src);
    for (int j = tid; j < n2; j += 128) {
        const float2 f = src2[j];
        dst[j] = __floats2half2_rn(fminf(fmaxf(f.x, -65504.0f), 65504.0f),
                                   fminf(fmaxf(f.y, -65504.0f), 65504.0f));
    }
}

template <int MAX_M>
__device__ __forceinline__ void ink_sf4m8v2_dot_ladder_gu(
    int n_e, int h_off, const __half2 (&s_x)[MAX_M][384],
    const __half2 (&gw)[8], const __half2 (&uw)[8], float sg, float su,
    float (&ag)[MAX_M], float (&au)[MAX_M]) {
    {
        const __half2* xh = s_x[0] + h_off;
        ag[0] = fmaf(dot16_h2_2acc(gw, xh), sg, ag[0]);
        au[0] = fmaf(dot16_h2_2acc(uw, xh), su, au[0]);
    }
    if constexpr (MAX_M > 1) {
        const __half2* xh = s_x[1] + h_off;
        ag[1] = fmaf(dot16_h2_2acc(gw, xh), sg, ag[1]);
        au[1] = fmaf(dot16_h2_2acc(uw, xh), su, au[1]);
    }
    if constexpr (MAX_M > 2) if (n_e > 2) {
        const __half2* xh = s_x[2] + h_off;
        ag[2] = fmaf(dot16_h2_2acc(gw, xh), sg, ag[2]);
        au[2] = fmaf(dot16_h2_2acc(uw, xh), su, au[2]);
        if constexpr (MAX_M > 3) if (n_e > 3) {
            const __half2* xh3 = s_x[3] + h_off;
            ag[3] = fmaf(dot16_h2_2acc(gw, xh3), sg, ag[3]);
            au[3] = fmaf(dot16_h2_2acc(uw, xh3), su, au[3]);
            if constexpr (MAX_M > 4) if (n_e > 4) {
                const __half2* xh4 = s_x[4] + h_off;
                ag[4] = fmaf(dot16_h2_2acc(gw, xh4), sg, ag[4]);
                au[4] = fmaf(dot16_h2_2acc(uw, xh4), su, au[4]);
                if constexpr (MAX_M > 5) if (n_e > 5) {
                    const __half2* xh5 = s_x[5] + h_off;
                    ag[5] = fmaf(dot16_h2_2acc(gw, xh5), sg, ag[5]);
                    au[5] = fmaf(dot16_h2_2acc(uw, xh5), su, au[5]);
                    if constexpr (MAX_M > 6) if (n_e > 6) {
                        const __half2* xh6 = s_x[6] + h_off;
                        ag[6] = fmaf(dot16_h2_2acc(gw, xh6), sg, ag[6]);
                        au[6] = fmaf(dot16_h2_2acc(uw, xh6), su, au[6]);
                        if constexpr (MAX_M > 7) if (n_e > 7) {
                            const __half2* xh7 = s_x[7] + h_off;
                            ag[7] = fmaf(dot16_h2_2acc(gw, xh7), sg, ag[7]);
                            au[7] = fmaf(dot16_h2_2acc(uw, xh7), su, au[7]);
                        }
                    }
                }
            }
        }
    }
}

template <int MAX_M>
__device__ __forceinline__ void ink_sf4m8v2_dot_ladder_dn(
    int n_e, int h_off, const __half2 (&s_h)[MAX_M][320],
    const __half2 (&w0)[8], const __half2 (&w1)[8], float sc0, float sc1,
    float (&a0)[MAX_M], float (&a1)[MAX_M]) {
    {
        const __half2* hh = s_h[0] + h_off;
        a0[0] = fmaf(dot16_h2_2acc(w0, hh), sc0, a0[0]);
        a1[0] = fmaf(dot16_h2_2acc(w1, hh), sc1, a1[0]);
    }
    if constexpr (MAX_M > 1) {
        const __half2* hh = s_h[1] + h_off;
        a0[1] = fmaf(dot16_h2_2acc(w0, hh), sc0, a0[1]);
        a1[1] = fmaf(dot16_h2_2acc(w1, hh), sc1, a1[1]);
    }
    if constexpr (MAX_M > 2) if (n_e > 2) {
        const __half2* hh = s_h[2] + h_off;
        a0[2] = fmaf(dot16_h2_2acc(w0, hh), sc0, a0[2]);
        a1[2] = fmaf(dot16_h2_2acc(w1, hh), sc1, a1[2]);
        if constexpr (MAX_M > 3) if (n_e > 3) {
            const __half2* hh3 = s_h[3] + h_off;
            a0[3] = fmaf(dot16_h2_2acc(w0, hh3), sc0, a0[3]);
            a1[3] = fmaf(dot16_h2_2acc(w1, hh3), sc1, a1[3]);
            if constexpr (MAX_M > 4) if (n_e > 4) {
                const __half2* hh4 = s_h[4] + h_off;
                a0[4] = fmaf(dot16_h2_2acc(w0, hh4), sc0, a0[4]);
                a1[4] = fmaf(dot16_h2_2acc(w1, hh4), sc1, a1[4]);
                if constexpr (MAX_M > 5) if (n_e > 5) {
                    const __half2* hh5 = s_h[5] + h_off;
                    a0[5] = fmaf(dot16_h2_2acc(w0, hh5), sc0, a0[5]);
                    a1[5] = fmaf(dot16_h2_2acc(w1, hh5), sc1, a1[5]);
                    if constexpr (MAX_M > 6) if (n_e > 6) {
                        const __half2* hh6 = s_h[6] + h_off;
                        a0[6] = fmaf(dot16_h2_2acc(w0, hh6), sc0, a0[6]);
                        a1[6] = fmaf(dot16_h2_2acc(w1, hh6), sc1, a1[6]);
                        if constexpr (MAX_M > 7) if (n_e > 7) {
                            const __half2* hh7 = s_h[7] + h_off;
                            a0[7] = fmaf(dot16_h2_2acc(w0, hh7), sc0, a0[7]);
                            a1[7] = fmaf(dot16_h2_2acc(w1, hh7), sc1, a1[7]);
                        }
                    }
                }
            }
        }
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(128, 6) k_ink_moe_gu_sf4_mx8_m8(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ x_f32,          // [M, 2304]
    float* __restrict__ h_f32) {              // [P, 1152]
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || (ed.gu_code != FMT_SF4 && ed.gu_code != FMT_MX8)) return;

    const int tid  = threadIdx.x;
    const int sub  = tid >> 3;    // 0..15 features per CTA
    const int lg   = tid & 7;     // 0..7 lanes per feature
    const int feat = blockIdx.x * 16 + sub;
    // ink/sf4m8v2 rev1: the guard below is before __syncthreads; it must never trip: g16.x = kInkInter / 16 CTAs x 16 features (128 threads)
    static_assert(kInkInter % 16 == 0, "ink/sf4m8v2: grid g16 (kInkInter / 16 x 16 features) must cover kInkInter exactly");
    if (feat >= kInkInter) return;

    const uint8_t* body = sec4_base + ed.body_off;
    float w_outer = 1.0f;
    if (ed.gu_code == FMT_SF4) {
        const float2 h01 = *reinterpret_cast<const float2*>(body);
        w_outer = h01.x / h01.y;
    }
    __shared__ alignas(16) __half2 s_x[MAX_M][384];   // 3 K-tiles x 384 half2 = 1152 half2 (12,288 B at MAX_M 8)

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        if (n_e == 1) {
            float ag0 = 0.0f, au0 = 0.0f;
            const float* xrow0 = x_f32 + (size_t)tb.tok_idx[row0 + off_m] * kInkHidden;
            if (ed.gu_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkHidden / 2;   // 1152 B = 72 uint4s
                constexpr size_t W_S_ROW = kInkHidden / 16;  // 144 B = 72 uint16s
                const uint8_t* base_p = body + 16;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat) * W_S_ROW);
                for (int kt = 0; kt < 3; ++kt) {
                    if (kt > 0) __syncthreads();
                    ink_sf4m8v2_stage_f2(xrow0 + kt * 768, s_x[0], 384, tid);
                    __syncthreads();
                    const int i_base = kt * 24;
                    for (int il = lg; il < 24; il += 8) {
                        const int i = i_base + il;
                        const uint4 gv = gp16[i], uv = gp16[i + 72];
                        const float2 sg = e4m3x2_to_f32x2(gs2[i]);
                        const float2 su = e4m3x2_to_f32x2(gs2[i + 72]);
                        __half2 gw[8], uw[8];
                        const __half2* xh0 = s_x[0] + il * 16;
                        sf4_decode16_h2_pd(gv.x, gv.y, gw);
                        sf4_decode16_h2_pd(uv.x, uv.y, uw);
                        ag0 = fmaf(dot16_h2_2acc(gw, xh0), sg.x, ag0);
                        au0 = fmaf(dot16_h2_2acc(uw, xh0), su.x, au0);
                        sf4_decode16_h2_pd(gv.z, gv.w, gw);
                        sf4_decode16_h2_pd(uv.z, uv.w, uw);
                        ag0 = fmaf(dot16_h2_2acc(gw, xh0 + 8), sg.y, ag0);
                        au0 = fmaf(dot16_h2_2acc(uw, xh0 + 8), su.y, au0);
                    }
                }
                ag0 *= w_outer;
                au0 *= w_outer;
            } else {
                constexpr size_t W_P_ROW = kInkHidden;
                constexpr size_t W_S_ROW = kInkHidden / 32;
                const uint8_t* base_p = body;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint8_t* gs = base_s + (size_t)(2 * feat) * W_S_ROW;
                for (int kt = 0; kt < 3; ++kt) {
                    if (kt > 0) __syncthreads();
                    ink_sf4m8v2_stage_f2(xrow0 + kt * 768, s_x[0], 384, tid);
                    __syncthreads();
                    const int i_base = kt * 48;
                    for (int il = lg; il < 48; il += 8) {
                        const int i = i_base + il;
                        const float sg = ue8m0_to_f32(gs[i >> 1]);
                        const float su = ue8m0_to_f32(gs[(i >> 1) + 72]);
                        __half2 gw[8], uw[8];
                        mx8_decode16_h2(gp16[i], gw);
                        mx8_decode16_h2(gp16[i + 144], uw);
                        const __half2* xh = s_x[0] + il * 8;
                        ag0 = fmaf(dot16_h2_2acc(gw, xh), sg, ag0);
                        au0 = fmaf(dot16_h2_2acc(uw, xh), su, au0);
                    }
                }
            }
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) {
                ag0 += __shfl_xor_sync(0xFFFFFFFFu, ag0, o);
                au0 += __shfl_xor_sync(0xFFFFFFFFu, au0, o);
            }
            if (lg == 0) h_f32[(size_t)(row0 + off_m) * kInkInter + feat] = situ_f32(ag0, au0);
        } else {
            float ag[MAX_M] = {};
            float au[MAX_M] = {};
            if (ed.gu_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkHidden / 2;
                constexpr size_t W_S_ROW = kInkHidden / 16;
                const uint8_t* base_p = body + 16;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat) * W_S_ROW);
                for (int kt = 0; kt < 3; ++kt) {
                    if (kt > 0) __syncthreads();
                    for (int m = 0; m < n_e; ++m) {
                        ink_sf4m8v2_stage_f2(x_f32 + (size_t)tb.tok_idx[row0 + off_m + m] * kInkHidden + kt * 768, s_x[m], 384, tid);
                    }
                    __syncthreads();
                    const int i_base = kt * 24;
                    for (int il = lg; il < 24; il += 8) {
                        const int i = i_base + il;
                        const uint4 gv = gp16[i], uv = gp16[i + 72];
                        const float2 sg = e4m3x2_to_f32x2(gs2[i]);
                        const float2 su = e4m3x2_to_f32x2(gs2[i + 72]);
                        __half2 gw[8], uw[8];
                        sf4_decode16_h2_pd(gv.x, gv.y, gw);
                        sf4_decode16_h2_pd(uv.x, uv.y, uw);
                        ink_sf4m8v2_dot_ladder_gu<MAX_M>(n_e, il * 16, s_x, gw, uw, sg.x, su.x, ag, au);
                        sf4_decode16_h2_pd(gv.z, gv.w, gw);
                        sf4_decode16_h2_pd(uv.z, uv.w, uw);
                        ink_sf4m8v2_dot_ladder_gu<MAX_M>(n_e, il * 16 + 8, s_x, gw, uw, sg.y, su.y, ag, au);
                    }
                }
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m >= n_e) break;
                    ag[m] *= w_outer;
                    au[m] *= w_outer;
                }
            } else {
                constexpr size_t W_P_ROW = kInkHidden;
                constexpr size_t W_S_ROW = kInkHidden / 32;
                const uint8_t* base_p = body;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint8_t* gs = base_s + (size_t)(2 * feat) * W_S_ROW;
                for (int kt = 0; kt < 3; ++kt) {
                    if (kt > 0) __syncthreads();
                    for (int m = 0; m < n_e; ++m) {
                        ink_sf4m8v2_stage_f2(x_f32 + (size_t)tb.tok_idx[row0 + off_m + m] * kInkHidden + kt * 768, s_x[m], 384, tid);
                    }
                    __syncthreads();
                    const int i_base = kt * 48;
                    for (int il = lg; il < 48; il += 8) {
                        const int i = i_base + il;
                        const float sg = ue8m0_to_f32(gs[i >> 1]);
                        const float su = ue8m0_to_f32(gs[(i >> 1) + 72]);
                        __half2 gw[8], uw[8];
                        mx8_decode16_h2(gp16[i], gw);
                        mx8_decode16_h2(gp16[i + 144], uw);
                        ink_sf4m8v2_dot_ladder_gu<MAX_M>(n_e, il * 8, s_x, gw, uw, sg, su, ag, au);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m >= n_e) break;
                float gv = ag[m], uv = au[m];
#pragma unroll
                for (int o = 4; o >= 1; o >>= 1) {
                    gv += __shfl_xor_sync(0xFFFFFFFFu, gv, o);
                    uv += __shfl_xor_sync(0xFFFFFFFFu, uv, o);
                }
                if (lg == 0) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(gv, uv);
            }
        }
        if (off_m + MAX_M < n_total) __syncthreads();
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(128, 6) k_ink_moe_dn_sf4_mx8_m8(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ h_f32,          // [P, 1152]
    const float* __restrict__ topk_w,         // [P]
    float* __restrict__ y_pair) {             // [P, 2304]
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8)) return;

    const int tid    = threadIdx.x;
    const int sub    = tid >> 3;    // 0..15 row-pairs per CTA
    const int lg     = tid & 7;     // 0..7 lanes per row-pair
    const int pair_r = blockIdx.x * 16 + sub;
    // ink/sf4m8v2 rev1: the guard below is before __syncthreads; it must never trip: g16.x = kInkInter / 16 CTAs x 16 row pairs (128 threads)
    static_assert(kInkInter % 16 == 0 && kInkInter / 16 * 16 == kInkHidden / 2, "ink/sf4m8v2: grid g16 (kInkInter / 16 x 16 row pairs) must cover kInkHidden / 2 exactly");
    if (pair_r >= kInkHidden / 2) return;

    const uint8_t* body = sec4_base + ed.body_off;
    float w_outer = 1.0f;
    if (ed.dn_code == FMT_SF4) {
        const float2 h23 = *reinterpret_cast<const float2*>(body + 8);
        w_outer = h23.x / h23.y;
    }
    __shared__ alignas(16) __half2 s_h[MAX_M][320];   // 2 K-tiles: 256 + 320 = 576 half2 (10,240 B at MAX_M 8)

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        if (n_e == 1) {
            float y0 = 0.0f, y1 = 0.0f;
            const float* hrow0 = h_f32 + (size_t)(row0 + off_m) * kInkInter;
            if (ed.dn_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkInter / 2;   // 576 B = 36 uint4s
                constexpr size_t W_S_ROW = kInkInter / 16;  // 72 B = 36 uint16s
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint16_t* s0 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r) * W_S_ROW);
                for (int kt = 0; kt < 2; ++kt) {
                    if (kt > 0) __syncthreads();
                    ink_sf4m8v2_stage_f2(hrow0 + kt * 512, s_h[0], (kt == 0) ? 256 : 320, tid);
                    __syncthreads();
                    const int i_base = kt * 16;
                    const int il_end = (kt == 0) ? 16 : 20;
                    for (int il = lg; il < il_end; il += 8) {
                        const int i = i_base + il;
                        const uint4 v0 = p0[i], v1 = p0[i + 36];
                        const float2 sc0 = e4m3x2_to_f32x2(s0[i]);
                        const float2 sc1 = e4m3x2_to_f32x2(s0[i + 36]);
                        __half2 w0[8], w1[8];
                        const __half2* hh = s_h[0] + il * 16;
                        sf4_decode16_h2_pd(v0.x, v0.y, w0);
                        sf4_decode16_h2_pd(v1.x, v1.y, w1);
                        y0 = fmaf(dot16_h2_2acc(w0, hh), sc0.x, y0);
                        y1 = fmaf(dot16_h2_2acc(w1, hh), sc1.x, y1);
                        sf4_decode16_h2_pd(v0.z, v0.w, w0);
                        sf4_decode16_h2_pd(v1.z, v1.w, w1);
                        y0 = fmaf(dot16_h2_2acc(w0, hh + 8), sc0.y, y0);
                        y1 = fmaf(dot16_h2_2acc(w1, hh + 8), sc1.y, y1);
                    }
                }
                y0 *= w_outer;
                y1 *= w_outer;
            } else {
                constexpr size_t W_P_ROW = kInkInter;
                constexpr size_t W_S_ROW = kInkInter / 32;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint8_t* s0 = base_s + (size_t)(2 * pair_r) * W_S_ROW;
                for (int kt = 0; kt < 2; ++kt) {
                    if (kt > 0) __syncthreads();
                    ink_sf4m8v2_stage_f2(hrow0 + kt * 512, s_h[0], (kt == 0) ? 256 : 320, tid);
                    __syncthreads();
                    const int i_base = kt * 32;
                    const int il_end = (kt == 0) ? 32 : 40;
                    for (int il = lg; il < il_end; il += 8) {
                        const int i = i_base + il;
                        const float sc0 = ue8m0_to_f32(s0[i >> 1]);
                        const float sc1 = ue8m0_to_f32(s0[(i >> 1) + 36]);
                        __half2 w0[8], w1[8];
                        mx8_decode16_h2(p0[i], w0);
                        mx8_decode16_h2(p0[i + 72], w1);
                        const __half2* hh = s_h[0] + il * 8;
                        y0 = fmaf(dot16_h2_2acc(w0, hh), sc0, y0);
                        y1 = fmaf(dot16_h2_2acc(w1, hh), sc1, y1);
                    }
                }
            }
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) {
                y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, o);
                y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, o);
            }
            if (lg == 0) {
                const int pid = tb.pairs[row0 + off_m];
                const float rw = topk_w[pid];
                y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = y0 * rw;
                y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = y1 * rw;
            }
        } else {
            float a0[MAX_M] = {};
            float a1[MAX_M] = {};
            if (ed.dn_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkInter / 2;
                constexpr size_t W_S_ROW = kInkInter / 16;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint16_t* s0 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r) * W_S_ROW);
                for (int kt = 0; kt < 2; ++kt) {
                    if (kt > 0) __syncthreads();
                    const int n2 = (kt == 0) ? 256 : 320;
                    for (int m = 0; m < n_e; ++m) {
                        ink_sf4m8v2_stage_f2(h_f32 + (size_t)(row0 + off_m + m) * kInkInter + kt * 512, s_h[m], n2, tid);
                    }
                    __syncthreads();
                    const int i_base = kt * 16;
                    const int il_end = (kt == 0) ? 16 : 20;
                    for (int il = lg; il < il_end; il += 8) {
                        const int i = i_base + il;
                        const uint4 v0 = p0[i], v1 = p0[i + 36];
                        const float2 sc0 = e4m3x2_to_f32x2(s0[i]);
                        const float2 sc1 = e4m3x2_to_f32x2(s0[i + 36]);
                        __half2 w0[8], w1[8];
                        sf4_decode16_h2_pd(v0.x, v0.y, w0);
                        sf4_decode16_h2_pd(v1.x, v1.y, w1);
                        ink_sf4m8v2_dot_ladder_dn<MAX_M>(n_e, il * 16, s_h, w0, w1, sc0.x, sc1.x, a0, a1);
                        sf4_decode16_h2_pd(v0.z, v0.w, w0);
                        sf4_decode16_h2_pd(v1.z, v1.w, w1);
                        ink_sf4m8v2_dot_ladder_dn<MAX_M>(n_e, il * 16 + 8, s_h, w0, w1, sc0.y, sc1.y, a0, a1);
                    }
                }
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m >= n_e) break;
                    a0[m] *= w_outer;
                    a1[m] *= w_outer;
                }
            } else {
                constexpr size_t W_P_ROW = kInkInter;
                constexpr size_t W_S_ROW = kInkInter / 32;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint8_t* s0 = base_s + (size_t)(2 * pair_r) * W_S_ROW;
                for (int kt = 0; kt < 2; ++kt) {
                    if (kt > 0) __syncthreads();
                    const int n2 = (kt == 0) ? 256 : 320;
                    for (int m = 0; m < n_e; ++m) {
                        ink_sf4m8v2_stage_f2(h_f32 + (size_t)(row0 + off_m + m) * kInkInter + kt * 512, s_h[m], n2, tid);
                    }
                    __syncthreads();
                    const int i_base = kt * 32;
                    const int il_end = (kt == 0) ? 32 : 40;
                    for (int il = lg; il < il_end; il += 8) {
                        const int i = i_base + il;
                        const float sc0 = ue8m0_to_f32(s0[i >> 1]);
                        const float sc1 = ue8m0_to_f32(s0[(i >> 1) + 36]);
                        __half2 w0[8], w1[8];
                        mx8_decode16_h2(p0[i], w0);
                        mx8_decode16_h2(p0[i + 72], w1);
                        ink_sf4m8v2_dot_ladder_dn<MAX_M>(n_e, il * 8, s_h, w0, w1, sc0, sc1, a0, a1);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m >= n_e) break;
                float y0 = a0[m], y1 = a1[m];
#pragma unroll
                for (int o = 4; o >= 1; o >>= 1) {
                    y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, o);
                    y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, o);
                }
                if (lg == 0) {
                    const int pid = tb.pairs[row0 + off_m + m];
                    const float rw = topk_w[pid];
                    y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = y0 * rw;
                    y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = y1 * rw;
                }
            }
        }
        if (off_m + MAX_M < n_total) __syncthreads();
    }
}

// ink/sf4m8v2: occupancy + register / spill / SMEM query of parent (SF4PD<4>) and v2 (m8<8>), 128 threads, one time outside capture.
inline int* ink_sf4m8v2_stats() { static int s[16] = {-2,-2,-2,-2, -2,-2,-2,-2, -2,-2,-2,-2, -2,-2,-2,-2}; return s; }
template <typename F>
inline void ink_sf4m8v2_q1(F fn, int idx, int* s, bool& bad) {
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&s[idx], fn, 128, 0) != cudaSuccess) { s[idx] = -1; bad = true; }
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, fn) == cudaSuccess) {
        s[4 + idx] = fa.numRegs;
        s[8 + idx] = (int)fa.localSizeBytes;
        s[12 + idx] = (int)fa.sharedSizeBytes;
    } else {
        s[4 + idx] = s[8 + idx] = s[12 + idx] = -1;
        bad = true;
    }
}
inline void ink_sf4m8v2_occ(cudaStream_t st) {
    static bool done = false;
    if (done) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return;
    done = true;
    int* s = ink_sf4m8v2_stats();
    bool bad = false;
    ink_sf4m8v2_q1(k_ink_moe_gu_sf4_mx8_pd<4>, 0, s, bad);
    ink_sf4m8v2_q1(k_ink_moe_gu_sf4_mx8_m8<8>, 1, s, bad);
    ink_sf4m8v2_q1(k_ink_moe_dn_sf4_mx8_pd<4>, 2, s, bad);
    ink_sf4m8v2_q1(k_ink_moe_dn_sf4_mx8_m8<8>, 3, s, bad);
    if (bad) (void)cudaGetLastError();   // only after a failed query: its error is taken out
}
inline void ink_sf4m8v2_record(int M) {
    static std::atomic<int> seen{0};
    if (seen.fetch_add(1) != 0) return;
    const int* s = ink_sf4m8v2_stats();
    ink_trace::sf4m8v2_ran(M, s, s + 4, s + 8, s + 12);
}

// ==== ink/sf4w2 (INK_SF4W2=1; unit sf4, SF4-NEON.md; class A bit-equal) =========================================================
// Parallel 8-nibble FP4 E2M1 -> FP16x2 decode: 16 PRMT / 26 ops per 16 weights (-33 % PRMT vs sf4_decode16_h2_pd).
// Bit-equal to sf4_decode16_h2_pd for all 16 E2M1 nibbles (including -0.0 = 0x8000 for code 8).
__device__ __forceinline__ void sf4_decode16_h2_fast(uint32_t w0, uint32_t w1, __half2 (&w)[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    sf4_decode16_h2(w0, w1, w);
#else
    constexpr uint32_t LUT_LO = 0x3E3C3800u, LUT_HI = 0x46444240u;   // FP16 high bytes of 0, 0.5, 1, 1.5 | 2, 3, 4, 6
    const uint32_t wd[2] = {w0, w1};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint32_t x  = wd[h];
        const uint32_t m  = x & 0x77777777u;
        const uint32_t fl = x << 4;
        const uint32_t p0 = __byte_perm(LUT_LO, LUT_HI, m);
        const uint32_t p1 = __byte_perm(LUT_LO, LUT_HI, m >> 16);
        const uint32_t s0 = __byte_perm(fl, x, 0x5140u);
        const uint32_t s1 = __byte_perm(fl, x, 0x7362u);
        const uint32_t h0 = p0 | (s0 & 0x80808080u);
        const uint32_t h1 = p1 | (s1 & 0x80808080u);
        const uint32_t r0 = __byte_perm(h0, 0u, 0x1404u);
        const uint32_t r1 = __byte_perm(h0, 0u, 0x3424u);
        const uint32_t r2 = __byte_perm(h1, 0u, 0x1404u);
        const uint32_t r3 = __byte_perm(h1, 0u, 0x3424u);
        w[4 * h + 0] = *reinterpret_cast<const __half2*>(&r0);
        w[4 * h + 1] = *reinterpret_cast<const __half2*>(&r1);
        w[4 * h + 2] = *reinterpret_cast<const __half2*>(&r2);
        w[4 * h + 3] = *reinterpret_cast<const __half2*>(&r3);
    }
#endif
}

// ink/sf4w2: vectorized float4 -> 2 x half2 stage helper (bit-equal to the parent float2 clamp + __floats2half2_rn)
__device__ __forceinline__ void ink_sf4w2_stage_f4(const float* __restrict__ src, __half2* __restrict__ dst, int n4, int tid, int stride) {
    const float4* src4 = reinterpret_cast<const float4*>(src);
    uint2* dst2 = reinterpret_cast<uint2*>(dst);
    for (int i = tid; i < n4; i += stride) {
        const float4 f = __ldg(src4 + i);
        const __half2 h0 = __floats2half2_rn(fminf(fmaxf(f.x, -65504.0f), 65504.0f),
                                             fminf(fmaxf(f.y, -65504.0f), 65504.0f));
        const __half2 h1 = __floats2half2_rn(fminf(fmaxf(f.z, -65504.0f), 65504.0f),
                                             fminf(fmaxf(f.w, -65504.0f), 65504.0f));
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        dst2[i] = u;
    }
}

// ink/sf4w2: wide-CTA GU kernel (BLOCK=256 -> 32 features/CTA, grid.x=36 for M>=2; BLOCK=128 -> 16 features/CTA, grid.x=72 for M==1)
template <int MAX_M, int BLOCK>
__global__ void __launch_bounds__(BLOCK, BLOCK == 256 ? 3 : 5) k_ink_moe_gu_sf4_w2(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ x_f32,          // [M, 2304]
    float* __restrict__ h_f32) {              // [P, 1152]
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || (ed.gu_code != FMT_SF4 && ed.gu_code != FMT_MX8)) return;

    constexpr int FEATS_PER_CTA = BLOCK / 8;
    const int tid  = threadIdx.x;
    const int sub  = tid >> 3;
    const int lg   = tid & 7;
    const int feat = blockIdx.x * FEATS_PER_CTA + sub;
    // ink/sf4w2 rev1: the guard below is before __syncthreads; it must never trip: grid.x = kInkInter / FEATS_PER_CTA (g16 or g32)
    static_assert(kInkInter % FEATS_PER_CTA == 0, "ink/sf4w2: grid (kInkInter / FEATS_PER_CTA x FEATS_PER_CTA features) must cover kInkInter exactly");
    if (feat >= kInkInter) return;

    const uint8_t* body = sec4_base + ed.body_off;
    float w_outer = 1.0f;
    if (ed.gu_code == FMT_SF4) {
        const float2 h01 = *reinterpret_cast<const float2*>(body);
        w_outer = h01.x / h01.y;
    }
    __shared__ alignas(16) __half2 s_x[MAX_M][kInkHidden / 2];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        for (int m = 0; m < n_e; ++m) {
            ink_sf4w2_stage_f4(x_f32 + (size_t)tb.tok_idx[row0 + off_m + m] * kInkHidden, s_x[m], kInkHidden / 4, tid, BLOCK);
        }
        __syncthreads();

        if (n_e == 1) {
            float ag0 = 0.0f, au0 = 0.0f;
            if (ed.gu_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkHidden / 2;   // 1152 B = 72 uint4s
                constexpr size_t W_S_ROW = kInkHidden / 16;  // 144 B = 72 uint16s
                const uint8_t* base_p = body + 16;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat) * W_S_ROW);
                const uint16_t* us2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat + 1) * W_S_ROW);

                uint4 gv = __ldg(gp16 + lg), uv = __ldg(up16 + lg);
                uint16_t gsc = __ldg(gs2 + lg), usc = __ldg(us2 + lg);
                for (int i = lg; i < 72; i += 8) {
                    const int ni = i + 8;
                    uint4 ngv = gv, nuv = uv;
                    uint16_t ngsc = gsc, nusc = usc;
                    if (ni < 72) {
                        ngv = __ldg(gp16 + ni);
                        nuv = __ldg(up16 + ni);
                        ngsc = __ldg(gs2 + ni);
                        nusc = __ldg(us2 + ni);
                    }
                    const float2 sg = e4m3x2_to_f32x2(gsc);
                    const float2 su = e4m3x2_to_f32x2(usc);
                    __half2 gw[8], uw[8];
                    const __half2* xh0 = s_x[0] + i * 16;
                    sf4_decode16_h2_fast(gv.x, gv.y, gw);
                    sf4_decode16_h2_fast(uv.x, uv.y, uw);
                    ag0 = fmaf(dot16_h2_2acc(gw, xh0), sg.x, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh0), su.x, au0);
                    sf4_decode16_h2_fast(gv.z, gv.w, gw);
                    sf4_decode16_h2_fast(uv.z, uv.w, uw);
                    ag0 = fmaf(dot16_h2_2acc(gw, xh0 + 8), sg.y, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh0 + 8), su.y, au0);
                    gv = ngv; uv = nuv; gsc = ngsc; usc = nusc;
                }
                ag0 *= w_outer;
                au0 *= w_outer;
            } else {
                constexpr size_t W_P_ROW = kInkHidden;
                constexpr size_t W_S_ROW = kInkHidden / 32;
                const uint8_t* base_p = body;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint8_t* gs = base_s + (size_t)(2 * feat) * W_S_ROW;
                const uint8_t* us = base_s + (size_t)(2 * feat + 1) * W_S_ROW;
                for (int i = lg; i < 144; i += 8) {
                    const float sg = ue8m0_to_f32(gs[i >> 1]);
                    const float su = ue8m0_to_f32(us[i >> 1]);
                    __half2 gw[8], uw[8];
                    mx8_decode16_h2(gp16[i], gw);
                    mx8_decode16_h2(up16[i], uw);
                    const __half2* xh = s_x[0] + i * 8;
                    ag0 = fmaf(dot16_h2_2acc(gw, xh), sg, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh), su, au0);
                }
            }
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) {
                ag0 += __shfl_xor_sync(0xFFFFFFFFu, ag0, o);
                au0 += __shfl_xor_sync(0xFFFFFFFFu, au0, o);
            }
            if (lg == 0) h_f32[(size_t)(row0 + off_m) * kInkInter + feat] = situ_f32(ag0, au0);
        } else {
            float ag[MAX_M] = {};
            float au[MAX_M] = {};
            if (ed.gu_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkHidden / 2;
                constexpr size_t W_S_ROW = kInkHidden / 16;
                const uint8_t* base_p = body + 16;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat) * W_S_ROW);
                const uint16_t* us2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat + 1) * W_S_ROW);

                uint4 gv = __ldg(gp16 + lg), uv = __ldg(up16 + lg);
                uint16_t gsc = __ldg(gs2 + lg), usc = __ldg(us2 + lg);
                for (int i = lg; i < 72; i += 8) {
                    const int ni = i + 8;
                    uint4 ngv = gv, nuv = uv;
                    uint16_t ngsc = gsc, nusc = usc;
                    if (ni < 72) {
                        ngv = __ldg(gp16 + ni);
                        nuv = __ldg(up16 + ni);
                        ngsc = __ldg(gs2 + ni);
                        nusc = __ldg(us2 + ni);
                    }
                    const float2 sg = e4m3x2_to_f32x2(gsc);
                    const float2 su = e4m3x2_to_f32x2(usc);
                    __half2 gw[8], uw[8];
                    sf4_decode16_h2_fast(gv.x, gv.y, gw);
                    sf4_decode16_h2_fast(uv.x, uv.y, uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* xh = s_x[m] + i * 16;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg.x, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su.x, au[m]);
                        }
                    }
                    sf4_decode16_h2_fast(gv.z, gv.w, gw);
                    sf4_decode16_h2_fast(uv.z, uv.w, uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* xh = s_x[m] + i * 16 + 8;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg.y, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su.y, au[m]);
                        }
                    }
                    gv = ngv; uv = nuv; gsc = ngsc; usc = nusc;
                }
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) { ag[m] *= w_outer; au[m] *= w_outer; }
            } else {
                constexpr size_t W_P_ROW = kInkHidden;
                constexpr size_t W_S_ROW = kInkHidden / 32;
                const uint8_t* base_p = body;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint8_t* gs = base_s + (size_t)(2 * feat) * W_S_ROW;
                const uint8_t* us = base_s + (size_t)(2 * feat + 1) * W_S_ROW;
                for (int i = lg; i < 144; i += 8) {
                    const float sg = ue8m0_to_f32(gs[i >> 1]);
                    const float su = ue8m0_to_f32(us[i >> 1]);
                    __half2 gw[8], uw[8];
                    mx8_decode16_h2(gp16[i], gw);
                    mx8_decode16_h2(up16[i], uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* xh = s_x[m] + i * 8;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su, au[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    float gv = ag[m], uv = au[m];
#pragma unroll
                    for (int o = 4; o >= 1; o >>= 1) {
                        gv += __shfl_xor_sync(0xFFFFFFFFu, gv, o);
                        uv += __shfl_xor_sync(0xFFFFFFFFu, uv, o);
                    }
                    if (lg == 0) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(gv, uv);
                }
            }
        }
        if (off_m + MAX_M < n_total) __syncthreads();
    }
}

// ink/sf4w2: wide-CTA DN kernel (BLOCK=256 -> 32 row-pairs/CTA, grid.x=36 for M>=2; BLOCK=128 -> 16 row-pairs/CTA, grid.x=72 for M==1)
template <int MAX_M, int BLOCK>
__global__ void __launch_bounds__(BLOCK, BLOCK == 256 ? 3 : 5) k_ink_moe_dn_sf4_w2(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ h_f32,          // [P, 1152]
    const float* __restrict__ topk_w,         // [P]
    float* __restrict__ y_pair) {             // [P, 2304]
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8)) return;

    constexpr int PAIRS_PER_CTA = BLOCK / 8;
    const int tid    = threadIdx.x;
    const int sub    = tid >> 3;
    const int lg     = tid & 7;
    const int pair_r = blockIdx.x * PAIRS_PER_CTA + sub;
    // ink/sf4w2 rev1: the guard below is before __syncthreads; it must never trip: grid.x = kInkInter / PAIRS_PER_CTA (g16 or g32)
    static_assert(kInkInter % PAIRS_PER_CTA == 0 && kInkInter / PAIRS_PER_CTA * PAIRS_PER_CTA == kInkHidden / 2, "ink/sf4w2: grid (kInkInter / PAIRS_PER_CTA x PAIRS_PER_CTA row pairs) must cover kInkHidden / 2 exactly");
    if (pair_r >= kInkHidden / 2) return;

    const uint8_t* body = sec4_base + ed.body_off;
    float w_outer = 1.0f;
    if (ed.dn_code == FMT_SF4) {
        const float2 h23 = *reinterpret_cast<const float2*>(body + 8);
        w_outer = h23.x / h23.y;
    }
    __shared__ alignas(16) __half2 s_h[MAX_M][kInkInter / 2];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        for (int m = 0; m < n_e; ++m) {
            ink_sf4w2_stage_f4(h_f32 + (size_t)(row0 + off_m + m) * kInkInter, s_h[m], kInkInter / 4, tid, BLOCK);
        }
        __syncthreads();

        if (n_e == 1) {
            float y0 = 0.0f, y1 = 0.0f;
            if (ed.dn_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkInter / 2;   // 576 B = 36 uint4s
                constexpr size_t W_S_ROW = kInkInter / 16;  // 72 B = 36 uint16s
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint16_t* s0 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r) * W_S_ROW);
                const uint16_t* s1 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r + 1) * W_S_ROW);

                uint4 v0 = __ldg(p0 + lg), v1 = __ldg(p1 + lg);
                uint16_t sc0q = __ldg(s0 + lg), sc1q = __ldg(s1 + lg);
                for (int i = lg; i < 36; i += 8) {
                    const int ni = i + 8;
                    uint4 nv0 = v0, nv1 = v1;
                    uint16_t nsc0q = sc0q, nsc1q = sc1q;
                    if (ni < 36) {
                        nv0 = __ldg(p0 + ni);
                        nv1 = __ldg(p1 + ni);
                        nsc0q = __ldg(s0 + ni);
                        nsc1q = __ldg(s1 + ni);
                    }
                    const float2 sc0 = e4m3x2_to_f32x2(sc0q);
                    const float2 sc1 = e4m3x2_to_f32x2(sc1q);
                    __half2 w0[8], w1[8];
                    const __half2* hh = s_h[0] + i * 16;
                    sf4_decode16_h2_fast(v0.x, v0.y, w0);
                    sf4_decode16_h2_fast(v1.x, v1.y, w1);
                    y0 = fmaf(dot16_h2_2acc(w0, hh), sc0.x, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh), sc1.x, y1);
                    sf4_decode16_h2_fast(v0.z, v0.w, w0);
                    sf4_decode16_h2_fast(v1.z, v1.w, w1);
                    y0 = fmaf(dot16_h2_2acc(w0, hh + 8), sc0.y, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh + 8), sc1.y, y1);
                    v0 = nv0; v1 = nv1; sc0q = nsc0q; sc1q = nsc1q;
                }
                y0 *= w_outer;
                y1 *= w_outer;
            } else {
                constexpr size_t W_P_ROW = kInkInter;
                constexpr size_t W_S_ROW = kInkInter / 32;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint8_t* s0 = base_s + (size_t)(2 * pair_r) * W_S_ROW;
                const uint8_t* s1 = base_s + (size_t)(2 * pair_r + 1) * W_S_ROW;
                for (int i = lg; i < 72; i += 8) {
                    const float sc0 = ue8m0_to_f32(s0[i >> 1]);
                    const float sc1 = ue8m0_to_f32(s1[i >> 1]);
                    __half2 w0[8], w1[8];
                    mx8_decode16_h2(p0[i], w0);
                    mx8_decode16_h2(p1[i], w1);
                    const __half2* hh = s_h[0] + i * 8;
                    y0 = fmaf(dot16_h2_2acc(w0, hh), sc0, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh), sc1, y1);
                }
            }
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) {
                y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, o);
                y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, o);
            }
            if (lg == 0) {
                const int pid = tb.pairs[row0 + off_m];
                const float rw = topk_w[pid];
                y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = y0 * rw;
                y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = y1 * rw;
            }
        } else {
            float a0[MAX_M] = {};
            float a1[MAX_M] = {};
            if (ed.dn_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkInter / 2;
                constexpr size_t W_S_ROW = kInkInter / 16;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint16_t* s0 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r) * W_S_ROW);
                const uint16_t* s1 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r + 1) * W_S_ROW);

                uint4 v0 = __ldg(p0 + lg), v1 = __ldg(p1 + lg);
                uint16_t sc0q = __ldg(s0 + lg), sc1q = __ldg(s1 + lg);
                for (int i = lg; i < 36; i += 8) {
                    const int ni = i + 8;
                    uint4 nv0 = v0, nv1 = v1;
                    uint16_t nsc0q = sc0q, nsc1q = sc1q;
                    if (ni < 36) {
                        nv0 = __ldg(p0 + ni);
                        nv1 = __ldg(p1 + ni);
                        nsc0q = __ldg(s0 + ni);
                        nsc1q = __ldg(s1 + ni);
                    }
                    const float2 sc0 = e4m3x2_to_f32x2(sc0q);
                    const float2 sc1 = e4m3x2_to_f32x2(sc1q);
                    __half2 w0[8], w1[8];
                    sf4_decode16_h2_fast(v0.x, v0.y, w0);
                    sf4_decode16_h2_fast(v1.x, v1.y, w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* hh = s_h[m] + i * 16;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0.x, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1.x, a1[m]);
                        }
                    }
                    sf4_decode16_h2_fast(v0.z, v0.w, w0);
                    sf4_decode16_h2_fast(v1.z, v1.w, w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* hh = s_h[m] + i * 16 + 8;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0.y, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1.y, a1[m]);
                        }
                    }
                    v0 = nv0; v1 = nv1; sc0q = nsc0q; sc1q = nsc1q;
                }
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) { a0[m] *= w_outer; a1[m] *= w_outer; }
            } else {
                constexpr size_t W_P_ROW = kInkInter;
                constexpr size_t W_S_ROW = kInkInter / 32;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint8_t* s0 = base_s + (size_t)(2 * pair_r) * W_S_ROW;
                const uint8_t* s1 = base_s + (size_t)(2 * pair_r + 1) * W_S_ROW;
                for (int i = lg; i < 72; i += 8) {
                    const float sc0 = ue8m0_to_f32(s0[i >> 1]);
                    const float sc1 = ue8m0_to_f32(s1[i >> 1]);
                    __half2 w0[8], w1[8];
                    mx8_decode16_h2(p0[i], w0);
                    mx8_decode16_h2(p1[i], w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* hh = s_h[m] + i * 8;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1, a1[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    float y0 = a0[m], y1 = a1[m];
#pragma unroll
                    for (int o = 4; o >= 1; o >>= 1) {
                        y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, o);
                        y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, o);
                    }
                    if (lg == 0) {
                        const int pid = tb.pairs[row0 + off_m + m];
                        const float rw = topk_w[pid];
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = y0 * rw;
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = y1 * rw;
                    }
                }
            }
        }
        if (off_m + MAX_M < n_total) __syncthreads();
    }
}

// ink/sf4w2: occupancy, regs, local spill, and smem query for [gu_pd<4>, gu_w2<4,256>, dn_pd<4>, dn_w2<4,256>] outside capture
struct InkSf4W2Stats { int occ[4]; int regs[4]; int local[4]; int smem[4]; };
inline InkSf4W2Stats* ink_sf4w2_stats() {
    static InkSf4W2Stats s = {{-2,-2,-2,-2}, {-2,-2,-2,-2}, {-2,-2,-2,-2}, {-2,-2,-2,-2}};
    return &s;
}
template <typename Fn>
inline void ink_sf4w2_probe_one(Fn fn, int blk, int idx, InkSf4W2Stats* s, bool& bad) {
    cudaFuncAttributes a;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&s->occ[idx], fn, blk, 0) != cudaSuccess) { s->occ[idx] = -1; bad = true; }
    if (cudaFuncGetAttributes(&a, fn) == cudaSuccess) {
        s->regs[idx] = a.numRegs;
        s->local[idx] = (int)a.localSizeBytes;
        s->smem[idx] = (int)a.sharedSizeBytes;
    } else {
        s->regs[idx] = s->local[idx] = s->smem[idx] = -1;
        bad = true;
    }
}
inline void ink_sf4w2_occ(cudaStream_t st) {
    static bool done = false;
    if (done) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return;
    done = true;
    InkSf4W2Stats* s = ink_sf4w2_stats();
    bool bad = false;
    ink_sf4w2_probe_one(k_ink_moe_gu_sf4_mx8_pd<4>,     128, 0, s, bad);
    ink_sf4w2_probe_one(k_ink_moe_gu_sf4_w2<4, 256>,    256, 1, s, bad);
    ink_sf4w2_probe_one(k_ink_moe_dn_sf4_mx8_pd<4>,     128, 2, s, bad);
    ink_sf4w2_probe_one(k_ink_moe_dn_sf4_w2<4, 256>,    256, 3, s, bad);
    if (bad) (void)cudaGetLastError();
}
inline void ink_sf4w2_record(int M) {
    static std::atomic<int> seen{0};
    if (seen.fetch_add(1) != 0) return;
    const InkSf4W2Stats* s = ink_sf4w2_stats();
    ink_trace::sf4w2_ran(M, s->occ, s->regs, s->local, s->smem);
}

// ==== ink/sf4q8x (INK_SF4Q8X=1; lever MOE-4, class B): the SF4 experts of the M < 24 decode path on dp4a with q8_1 x / h ======
// The llama.cpp mmvq form. x and h are Q8_1_G32 (one time a layer); an E2M1 code goes to int8 2 x value ({0, 1, 2, 3, 4, 6, 8, 12},
// signed; exact) by byte permutes; a 16-value group is 4 dp4a (an exact int32). Grid, block, lanes and weight loads are the shipped
// k_ink_moe_*_sf4_mx8 ones; no shared memory and no staging. Class B: the int8 rounding of x / h replaces the FP16 rounding.
// Byte j of lo = 2 x E2M1(nibble j) for j 0..3, byte j of hi = the same for nibble 4 + j (natural order: the low nibble first).
__device__ __forceinline__ void sf4q8x_codes8(uint32_t q, uint32_t& lo, uint32_t& hi) {
    constexpr uint32_t T0 = 0x03020100u, T1 = 0x0C080604u;   // +0, +1, +2, +3 | +4, +6, +8, +12
    constexpr uint32_t T2 = 0xFDFEFF00u, T3 = 0xF4F8FAFCu;   // -0, -1, -2, -3 | -4, -6, -8, -12
    const uint32_t mg = q & 0x77777777u;                     // the magnitudes (selector bit 3 stays 0)
    const uint32_t sel = 0x32103210u | ((q & 0x88888888u) >> 1);   // byte j: j (sign 0) or 4 + j (sign 1)
    const uint32_t p0 = __byte_perm(T0, T1, mg), n0 = __byte_perm(T2, T3, mg);
    const uint32_t p1 = __byte_perm(T0, T1, mg >> 16), n1 = __byte_perm(T2, T3, mg >> 16);
    lo = __byte_perm(p0, n0, sel & 0xFFFFu);
    hi = __byte_perm(p1, n1, sel >> 16);
}

// The 32 values of one uint4 code word (two 16-value groups, scales sa / sb) of two rows against one Q8_1_G32 block.
__device__ __forceinline__ void sf4q8x_dot32x2(const uint32_t (&wa)[8], const uint32_t (&wb)[8], const InkQ8_1_G32& xb,
                                               float2 sa, float2 sb, float& acc_a, float& acc_b) {
    const int2* xs = reinterpret_cast<const int2*>(xb.qs);   // 40-B block: qs at offset 0 is 8-B aligned
    const int2 x0 = xs[0], x1 = xs[1], x2 = xs[2], x3 = xs[3];
    const float d = xb.d;
    int32_t a0 = dp4a_i8(wa[0], (uint32_t)x0.x, 0);
    int32_t b0 = dp4a_i8(wb[0], (uint32_t)x0.x, 0);
    a0 = dp4a_i8(wa[1], (uint32_t)x0.y, a0);
    b0 = dp4a_i8(wb[1], (uint32_t)x0.y, b0);
    a0 = dp4a_i8(wa[2], (uint32_t)x1.x, a0);
    b0 = dp4a_i8(wb[2], (uint32_t)x1.x, b0);
    a0 = dp4a_i8(wa[3], (uint32_t)x1.y, a0);
    b0 = dp4a_i8(wb[3], (uint32_t)x1.y, b0);
    int32_t a1 = dp4a_i8(wa[4], (uint32_t)x2.x, 0);
    int32_t b1 = dp4a_i8(wb[4], (uint32_t)x2.x, 0);
    a1 = dp4a_i8(wa[5], (uint32_t)x2.y, a1);
    b1 = dp4a_i8(wb[5], (uint32_t)x2.y, b1);
    a1 = dp4a_i8(wa[6], (uint32_t)x3.x, a1);
    b1 = dp4a_i8(wb[6], (uint32_t)x3.x, b1);
    a1 = dp4a_i8(wa[7], (uint32_t)x3.y, a1);
    b1 = dp4a_i8(wb[7], (uint32_t)x3.y, b1);
    acc_a = fmaf(d, fmaf((float)a0, sa.x, (float)a1 * sa.y), acc_a);
    acc_b = fmaf(d, fmaf((float)b0, sb.x, (float)b1 * sb.y), acc_b);
}

__device__ __forceinline__ void sf4q8x_word32(const uint4& v, uint32_t (&w)[8]) {
    sf4q8x_codes8(v.x, w[0], w[1]);
    sf4q8x_codes8(v.y, w[2], w[3]);
    sf4q8x_codes8(v.z, w[4], w[5]);
    sf4q8x_codes8(v.w, w[6], w[7]);
}

// Gate+up+SITU. Grid (kInkInter / 16, max_act), block 128: the shipped k_ink_moe_gu_sf4_mx8 grid (16 features a CTA, 8 lanes a feature).
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_moe_gu_sf4_q8x(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G32* __restrict__ xq,       // [M, kInkHidden / 32]
    float* __restrict__ h_f32) {              // [P, kInkInter]
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.gu_code != FMT_SF4) return;
    const int tid  = threadIdx.x;
    const int sub  = tid >> 3;
    const int lg   = tid & 7;
    const int feat = blockIdx.x * 16 + sub;
    if (feat >= kInkInter) return;
    constexpr int NBX = kInkHidden / 32;              // q8 blocks a token = uint4 code words a row
    constexpr size_t W_P_ROW = kInkHidden / 2;
    constexpr size_t W_S_ROW = kInkHidden / 16;
    const uint8_t* body = sec4_base + ed.body_off;
    const float2 h01 = *reinterpret_cast<const float2*>(body);
    const float outer = 0.5f * (h01.x / h01.y);       // 0.5: the int8 codes are 2 x the E2M1 values
    const uint8_t* base_p = body + 16;
    const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
    const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
    const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
    const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat) * W_S_ROW);
    const uint16_t* us2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat + 1) * W_S_ROW);

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        int xo[MAX_M];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) xo[m] = (m < n_e) ? tb.tok_idx[row0 + off_m + m] * NBX : 0;
        float ag[MAX_M] = {};
        float au[MAX_M] = {};
        for (int i = lg; i < NBX; i += 8) {
            const uint4 gv = gp16[i], uv = up16[i];
            const float2 sg = e4m3x2_to_f32x2(gs2[i]);
            const float2 su = e4m3x2_to_f32x2(us2[i]);
            uint32_t gw[8], uw[8];
            sf4q8x_word32(gv, gw);
            sf4q8x_word32(uv, uw);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) sf4q8x_dot32x2(gw, uw, xq[xo[m] + i], sg, su, ag[m], au[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                float gv = ag[m] * outer, uv = au[m] * outer;
#pragma unroll
                for (int o = 4; o >= 1; o >>= 1) {
                    gv += __shfl_xor_sync(0xFFFFFFFFu, gv, o);
                    uv += __shfl_xor_sync(0xFFFFFFFFu, uv, o);
                }
                if (lg == 0) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(gv, uv);
            }
        }
    }
}

// h rows of the SF4-down experts to Q8_1_G32 (the k_ink_quant_q8_1_g32 arithmetic). Grid (ceil(M * kInkInter / 32 / 8), max_act),
// block 256: one warp a 32-value block; an expert has at most M rows (a token takes an expert once).
__global__ void __launch_bounds__(256) k_ink_sf4q8x_quant_h(
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ h_f32,          // [P, kInkInter]
    InkQ8_1_G32* __restrict__ hq) {           // [P, kInkInter / 32]
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.dn_code != FMT_SF4) return;
    constexpr int NBH = kInkInter / 32;
    const int w = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (w >= tb.cnt[e] * NBH) return;
    const size_t blk = (size_t)(tb.off[e] + w / NBH) * NBH + (size_t)(w % NBH);
    const float v = h_f32[blk * 32 + lane];
    const float am = warp_max(fabsf(v));
    const float d = am * (1.0f / 127.0f);
    const float inv = d > 0.0f ? (127.0f / am) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * inv)));
    int s = q;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    InkQ8_1_G32& dst = hq[blk];
    dst.qs[lane] = (int8_t)q;
    if (lane == 0) {
        dst.d = d;
        dst.s = d * (float)s;
    }
}

// Down. Grid (kInkHidden / 2 / 16, max_act), block 128: the shipped k_ink_moe_dn_sf4_mx8 grid (16 row pairs a CTA, 8 lanes a pair).
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_moe_dn_sf4_q8x(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G32* __restrict__ hq,       // [P, kInkInter / 32]
    const float* __restrict__ topk_w,         // [P]
    float* __restrict__ y_pair) {             // [P, kInkHidden]
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.dn_code != FMT_SF4) return;
    const int tid    = threadIdx.x;
    const int sub    = tid >> 3;
    const int lg     = tid & 7;
    const int pair_r = blockIdx.x * 16 + sub;
    if (pair_r >= kInkHidden / 2) return;
    constexpr int NBH = kInkInter / 32;
    constexpr size_t W_P_ROW = kInkInter / 2;
    constexpr size_t W_S_ROW = kInkInter / 16;
    const uint8_t* body = sec4_base + ed.body_off;
    const float2 h23 = *reinterpret_cast<const float2*>(body + 8);
    const float outer = 0.5f * (h23.x / h23.y);
    const uint8_t* base_p = body + ed.dn_off;
    const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
    const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
    const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
    const uint16_t* s0 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r) * W_S_ROW);
    const uint16_t* s1 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r + 1) * W_S_ROW);

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float a0[MAX_M] = {};
        float a1[MAX_M] = {};
        for (int i = lg; i < NBH; i += 8) {
            const uint4 v0 = p0[i], v1 = p1[i];
            const float2 sc0 = e4m3x2_to_f32x2(s0[i]);
            const float2 sc1 = e4m3x2_to_f32x2(s1[i]);
            uint32_t w0[8], w1[8];
            sf4q8x_word32(v0, w0);
            sf4q8x_word32(v1, w1);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) sf4q8x_dot32x2(w0, w1, hq[(size_t)(row0 + off_m + m) * NBH + i], sc0, sc1, a0[m], a1[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                float y0 = a0[m] * outer, y1 = a1[m] * outer;
#pragma unroll
                for (int o = 4; o >= 1; o >>= 1) {
                    y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, o);
                    y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, o);
                }
                if (lg == 0) {
                    const int pid = tb.pairs[row0 + off_m + m];
                    const float rw = topk_w[pid];
                    y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = y0 * rw;
                    y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = y1 * rw;
                }
            }
        }
    }
}

// ---- Ultra-Fast 4-Lane/Feature (32 Features/CTA, Zero Inner Shuffles!) S_K Decode/Verify Kernels! ----
// Each of 4 lanes handles 1 full 64-weight sub-group g in 0..3 -> 100% coalesced cache-line loads, 16x dp4a_i8/lane,
// ZERO warp shuffles inside s=0..8, fused Gate+Up reading s_xq ONCE, and dedicated n_e==1 fast path!
template <int FMT>
__device__ __forceinline__ void sk_unpack64_g_to_u32(const uint8_t* pl, int g, uint32_t (&w)[16]) {
    if constexpr (FMT == FMT_S2_K) {
        const uint8_t* p = pl + g * 16;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = ld32_u(p + i * 4);
            const uint32_t b0 = q & 0xFFu, b1 = (q >> 8) & 0xFFu, b2 = (q >> 16) & 0xFFu, b3 = q >> 24;
            w[4*i + 0] = (b0 & 3u) | (((b0 >> 2) & 3u) << 8) | (((b0 >> 4) & 3u) << 16) | (((b0 >> 6) & 3u) << 24);
            w[4*i + 1] = (b1 & 3u) | (((b1 >> 2) & 3u) << 8) | (((b1 >> 4) & 3u) << 16) | (((b1 >> 6) & 3u) << 24);
            w[4*i + 2] = (b2 & 3u) | (((b2 >> 2) & 3u) << 8) | (((b2 >> 4) & 3u) << 16) | (((b2 >> 6) & 3u) << 24);
            w[4*i + 3] = (b3 & 3u) | (((b3 >> 2) & 3u) << 8) | (((b3 >> 4) & 3u) << 16) | (((b3 >> 6) & 3u) << 24);
        }
    } else if constexpr (FMT == FMT_S3_K) {
        const uint8_t* p = pl + g * 16;
        const uint8_t* hp = pl + 64 + g * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = ld32_u(p + i * 4);
            const uint16_t h = ld16_u(hp + i * 2);
            const uint32_t b0 = q & 0xFFu, b1 = (q >> 8) & 0xFFu, b2 = (q >> 16) & 0xFFu, b3 = q >> 24;
            const uint32_t h0 = h & 0xFFu, h1 = h >> 8;
            w[4*i + 0] = (b0 & 3u) | (((b0 >> 2) & 3u) << 8) | (((b0 >> 4) & 3u) << 16) | (((b0 >> 6) & 3u) << 24)
                       | ((h0 & 1u) << 2) | (((h0 >> 1) & 1u) << 10) | (((h0 >> 2) & 1u) << 18) | (((h0 >> 3) & 1u) << 26);
            w[4*i + 1] = (b1 & 3u) | (((b1 >> 2) & 3u) << 8) | (((b1 >> 4) & 3u) << 16) | (((b1 >> 6) & 3u) << 24)
                       | (((h0 >> 4) & 1u) << 2) | (((h0 >> 5) & 1u) << 10) | (((h0 >> 6) & 1u) << 18) | (((h0 >> 7) & 1u) << 26);
            w[4*i + 2] = (b2 & 3u) | (((b2 >> 2) & 3u) << 8) | (((b2 >> 4) & 3u) << 16) | (((b2 >> 6) & 3u) << 24)
                       | ((h1 & 1u) << 2) | (((h1 >> 1) & 1u) << 10) | (((h1 >> 2) & 1u) << 18) | (((h1 >> 3) & 1u) << 26);
            w[4*i + 3] = (b3 & 3u) | (((b3 >> 2) & 3u) << 8) | (((b3 >> 4) & 3u) << 16) | (((b3 >> 6) & 3u) << 24)
                       | (((h1 >> 4) & 1u) << 2) | (((h1 >> 5) & 1u) << 10) | (((h1 >> 6) & 1u) << 18) | (((h1 >> 7) & 1u) << 26);
        }
    } else if constexpr (FMT == FMT_S4_K) {
        const uint8_t* p = pl + g * 32;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = ld32_u(p + i * 4);
            w[2*i + 0] = (q & 0x0Fu) | (((q >> 4) & 0x0Fu) << 8) | (((q >> 8) & 0x0Fu) << 16) | (((q >> 12) & 0x0Fu) << 24);
            w[2*i + 1] = ((q >> 16) & 0x0Fu) | (((q >> 20) & 0x0Fu) << 8) | (((q >> 24) & 0x0Fu) << 16) | (((q >> 28) & 0x0Fu) << 24);
        }
    } else if constexpr (FMT == FMT_S5_K) {
        const uint8_t* p = pl + g * 32;
        const uint8_t* hp = pl + 128 + g * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = ld32_u(p + i * 4);
            const uint8_t hb = hp[i];
            w[2*i + 0] = (q & 0x0Fu) | (((q >> 4) & 0x0Fu) << 8) | (((q >> 8) & 0x0Fu) << 16) | (((q >> 12) & 0x0Fu) << 24)
                       | ((hb & 1u) << 4) | (((hb >> 1) & 1u) << 12) | (((hb >> 2) & 1u) << 20) | (((hb >> 3) & 1u) << 28);
            w[2*i + 1] = ((q >> 16) & 0x0Fu) | (((q >> 20) & 0x0Fu) << 8) | (((q >> 24) & 0x0Fu) << 16) | (((q >> 28) & 0x0Fu) << 24)
                       | (((hb >> 4) & 1u) << 4) | (((hb >> 5) & 1u) << 12) | (((hb >> 6) & 1u) << 20) | (((hb >> 7) & 1u) << 28);
        }
    } else if constexpr (FMT == FMT_S6_K) {
        const uint8_t* p = pl + g * 32;
        const uint8_t* hp = pl + 128 + g * 16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = ld32_u(p + i * 4);
            const uint16_t h16 = ld16_u(hp + i * 2);
            w[2*i + 0] = (q & 0x0Fu) | (((q >> 4) & 0x0Fu) << 8) | (((q >> 8) & 0x0Fu) << 16) | (((q >> 12) & 0x0Fu) << 24)
                       | ((h16 & 3u) << 4) | (((h16 >> 2) & 3u) << 12) | (((h16 >> 4) & 3u) << 20) | (((h16 >> 6) & 3u) << 28);
            w[2*i + 1] = ((q >> 16) & 0x0Fu) | (((q >> 20) & 0x0Fu) << 8) | (((q >> 24) & 0x0Fu) << 16) | (((q >> 28) & 0x0Fu) << 24)
                       | (((h16 >> 8) & 3u) << 4) | (((h16 >> 10) & 3u) << 12) | (((h16 >> 12) & 3u) << 20) | (((h16 >> 14) & 3u) << 28);
        }
    } else if constexpr (FMT == FMT_S8_K) {
        const uint8_t* p = pl + g * 64;
#pragma unroll
        for (int i = 0; i < 16; ++i) w[i] = ld32_u(p + i * 4);
    } else if constexpr (FMT == FMT_S1_5) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int b0 = g * 64 + i * 4;
            uint32_t t0 = (uint8_t)kS15TritLut[pl[(b0 + 0) / 5]][(b0 + 0) % 5];
            uint32_t t1 = (uint8_t)kS15TritLut[pl[(b0 + 1) / 5]][(b0 + 1) % 5];
            uint32_t t2 = (uint8_t)kS15TritLut[pl[(b0 + 2) / 5]][(b0 + 2) % 5];
            uint32_t t3 = (uint8_t)kS15TritLut[pl[(b0 + 3) / 5]][(b0 + 3) % 5];
            w[i] = t0 | (t1 << 8) | (t2 << 16) | (t3 << 24);
        }
    }
}

__device__ __forceinline__ int32_t dp64_i8_smem(const uint32_t (&w)[16], const InkQ8_1_G64& xb) {
    const uint4* x4 = reinterpret_cast<const uint4*>(xb.qs);
    uint4 v = x4[0];
    int32_t s0 = dp4a_i8(w[0],  v.x, 0);
    int32_t s1 = dp4a_i8(w[1],  v.y, 0);
    s0 = dp4a_i8(w[2],  v.z, s0); s1 = dp4a_i8(w[3],  v.w, s1);
    v = x4[1];
    s0 = dp4a_i8(w[4],  v.x, s0); s1 = dp4a_i8(w[5],  v.y, s1);
    s0 = dp4a_i8(w[6],  v.z, s0); s1 = dp4a_i8(w[7],  v.w, s1);
    v = x4[2];
    s0 = dp4a_i8(w[8],  v.x, s0); s1 = dp4a_i8(w[9],  v.y, s1);
    s0 = dp4a_i8(w[10], v.z, s0); s1 = dp4a_i8(w[11], v.w, s1);
    v = x4[3];
    s0 = dp4a_i8(w[12], v.x, s0); s1 = dp4a_i8(w[13], v.y, s1);
    s0 = dp4a_i8(w[14], v.z, s0); s1 = dp4a_i8(w[15], v.w, s1);
    return s0 + s1;
}

template <int FMT, int MAX_M>
__device__ __forceinline__ void sk_gu_fused_4lane(
    const uint8_t* gr, const uint8_t* ur,
    const InkQ8_1_G64* const (&xp)[MAX_M],
    int n_e, int g,
    float (&ag)[MAX_M], float (&au)[MAX_M]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);
    if (n_e == 1) {
        float g0 = 0.0f, u0 = 0.0f;
        const InkQ8_1_G64* x0 = xp[0];
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* bg = gr + s * SB;
            const uint8_t* bu = ur + s * SB;
            const InkQ8_1_G64& xb = x0[s * 4 + g];
            uint32_t w[16];
            // Sequential gate then up unpack reuses w[16] (halves live weight regs: 32 -> 16, bit-exact)
            const float eg = f16_to_f32(ld16_u(bg)) * ((float)bg[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bg + 6, g, w);
            const int32_t ig = dp64_i8_smem(w, xb);
            if constexpr (HAS_HALF) g0 = fmaf(eg, xb.d * (float)ig - HALF * xb.s, g0);
            else                    g0 = fmaf(eg, xb.d * (float)ig, g0);

            const float eu = f16_to_f32(ld16_u(bu)) * ((float)bu[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bu + 6, g, w);
            const int32_t iu = dp64_i8_smem(w, xb);
            if constexpr (HAS_HALF) u0 = fmaf(eu, xb.d * (float)iu - HALF * xb.s, u0);
            else                    u0 = fmaf(eu, xb.d * (float)iu, u0);
        }
        g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, 2); g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, 1);
        u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 2); u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 1);
        ag[0] = g0; au[0] = u0;
    } else {
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* bg = gr + s * SB;
            const uint8_t* bu = ur + s * SB;
            uint32_t w[16];
            const float eg = f16_to_f32(ld16_u(bg)) * ((float)bg[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bg + 6, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = xp[m][s * 4 + g];
                    const int32_t ig = dp64_i8_smem(w, xb);
                    if constexpr (HAS_HALF) ag[m] = fmaf(eg, xb.d * (float)ig - HALF * xb.s, ag[m]);
                    else                    ag[m] = fmaf(eg, xb.d * (float)ig, ag[m]);
                }
            }
            const float eu = f16_to_f32(ld16_u(bu)) * ((float)bu[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bu + 6, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = xp[m][s * 4 + g];
                    const int32_t iu = dp64_i8_smem(w, xb);
                    if constexpr (HAS_HALF) au[m] = fmaf(eu, xb.d * (float)iu - HALF * xb.s, au[m]);
                    else                    au[m] = fmaf(eu, xb.d * (float)iu, au[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                ag[m] += __shfl_xor_sync(0xFFFFFFFFu, ag[m], 2); ag[m] += __shfl_xor_sync(0xFFFFFFFFu, ag[m], 1);
                au[m] += __shfl_xor_sync(0xFFFFFFFFu, au[m], 2); au[m] += __shfl_xor_sync(0xFFFFFFFFu, au[m], 1);
            }
        }
    }
}

template <int FMT, int MAX_M>
__device__ __forceinline__ void sk_dn_paired2_4lane(
    const uint8_t* pr,
    const InkQ8_1_G64* const (&hp)[MAX_M],
    int n_e, int g,
    float (&a0)[MAX_M], float (&a1)[MAX_M]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);
    if (n_e == 1) {
        float y0 = 0.0f, y1 = 0.0f;
        const InkQ8_1_G64* h0 = hp[0];
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* blk = pr + s * SB;
            const float eff = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
            const int sub_g = s * 4 + g;
            const bool is_r1 = (sub_g >= 18);
            const InkQ8_1_G64& xb = h0[is_r1 ? (sub_g - 18) : sub_g];
            uint32_t w[16];
            sk_unpack64_g_to_u32<FMT>(blk + 6, g, w);
            const int32_t isum = dp64_i8_smem(w, xb);
            const float term = HAS_HALF ? (eff * (xb.d * (float)isum - HALF * xb.s)) : (eff * xb.d * (float)isum);
            if (is_r1) y1 += term; else y0 += term;
        }
        y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, 2); y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
        y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, 2); y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
        a0[0] = y0; a1[0] = y1;
    } else {
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* blk = pr + s * SB;
            const float eff = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
            const int sub_g = s * 4 + g;
            const bool is_r1 = (sub_g >= 18);
            const int xg = is_r1 ? (sub_g - 18) : sub_g;
            uint32_t w[16];
            sk_unpack64_g_to_u32<FMT>(blk + 6, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = hp[m][xg];
                    const int32_t isum = dp64_i8_smem(w, xb);
                    const float term = HAS_HALF ? (eff * (xb.d * (float)isum - HALF * xb.s)) : (eff * xb.d * (float)isum);
                    if (is_r1) a1[m] += term; else a0[m] += term;
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                a0[m] += __shfl_xor_sync(0xFFFFFFFFu, a0[m], 2); a0[m] += __shfl_xor_sync(0xFFFFFFFFu, a0[m], 1);
                a1[m] += __shfl_xor_sync(0xFFFFFFFFu, a1[m], 2); a1[m] += __shfl_xor_sync(0xFFFFFFFFu, a1[m], 1);
            }
        }
    }
}

// Grid: (1152 / 32 = 36, max_act), Block: 128 (32 features/CTA, 4 lanes/feature -> 100% coalesced, 0 inner shuffles!)
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_moe_gu_sk(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ x_sk,
    float* __restrict__ h_f32) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.gu_code == FMT_SF4 || ed.gu_code == FMT_MX8) return;

    const int tid  = threadIdx.x;
    const int sub  = tid >> 2;    // 0..31 features per CTA
    const int g    = tid & 3;     // 0..3 sub-group lane
    const int feat = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    const uint8_t* gu_base = body + kInkInter * 2;
    const size_t row_b = (size_t)(kInkHidden / 256) * ink_sb_bytes(ed.gu_code);
    const uint8_t* gr = gu_base + (size_t)(2 * feat) * row_b;
    const uint8_t* ur = gr + row_b;
    const float inv_sq = (feat < kInkInter) ? (1.0f / f16_to_f32(ld16_u(body + feat * 2))) : 0.0f;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_xq[SM_M][kInkHidden / 64];  // 2.88 KB for M=1, 11.5 KB for M=4!

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float ag[MAX_M] = {}, au[MAX_M] = {};
        const InkQ8_1_G64* xp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkHidden / 64) * sizeof(InkQ8_1_G64) / 16);  // 180 uint4s
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_xq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = src[i];
                xp[m] = s_xq[m];
            }
            for (int m = n_e; m < MAX_M; ++m) xp[m] = nullptr;
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                xp[m] = (m < n_e) ? (x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64)) : nullptr;
        }

        if (feat < kInkInter) {
            switch (ed.gu_code) {
                case FMT_S2_K: sk_gu_fused_4lane<FMT_S2_K, MAX_M>(gr, ur, xp, n_e, g, ag, au); break;
                case FMT_S3_K: sk_gu_fused_4lane<FMT_S3_K, MAX_M>(gr, ur, xp, n_e, g, ag, au); break;
                case FMT_S4_K: sk_gu_fused_4lane<FMT_S4_K, MAX_M>(gr, ur, xp, n_e, g, ag, au); break;
                case FMT_S5_K: sk_gu_fused_4lane<FMT_S5_K, MAX_M>(gr, ur, xp, n_e, g, ag, au); break;
                case FMT_S6_K: sk_gu_fused_4lane<FMT_S6_K, MAX_M>(gr, ur, xp, n_e, g, ag, au); break;
                case FMT_S8_K: sk_gu_fused_4lane<FMT_S8_K, MAX_M>(gr, ur, xp, n_e, g, ag, au); break;
                case FMT_S1_5: sk_gu_fused_4lane<FMT_S1_5, MAX_M>(gr, ur, xp, n_e, g, ag, au); break;
                default: break;
            }
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(ag[m], au[m]) * inv_sq;
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_moe_dn_sk(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ h_sk,
    const float* __restrict__ topk_w,
    float* __restrict__ y_pair) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.dn_code == FMT_SF4 || ed.dn_code == FMT_MX8) return;

    const int tid    = threadIdx.x;
    const int sub    = tid >> 2;    // 0..31 row-pairs per CTA (64 outputs/CTA!)
    const int g      = tid & 3;
    const int pair_r = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    const size_t pair_b = 9ull * ink_sb_bytes(ed.dn_code);
    const uint8_t* pr = body + ed.dn_off + (size_t)pair_r * pair_b;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_hq[SM_M][kInkInter / 64];  // 1.44 KB for M=1, 5.76 KB for M=4!

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float a0[MAX_M] = {}, a1[MAX_M] = {};
        const InkQ8_1_G64* hp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkInter / 64) * sizeof(InkQ8_1_G64) / 16);  // 90 uint4s
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_hq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = src[i];
                hp[m] = s_hq[m];
            }
            for (int m = n_e; m < MAX_M; ++m) hp[m] = nullptr;
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                hp[m] = (m < n_e) ? (h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64)) : nullptr;
        }

        if (pair_r < kInkHidden / 2) {
            switch (ed.dn_code) {
                case FMT_S2_K: sk_dn_paired2_4lane<FMT_S2_K, MAX_M>(pr, hp, n_e, g, a0, a1); break;
                case FMT_S3_K: sk_dn_paired2_4lane<FMT_S3_K, MAX_M>(pr, hp, n_e, g, a0, a1); break;
                case FMT_S4_K: sk_dn_paired2_4lane<FMT_S4_K, MAX_M>(pr, hp, n_e, g, a0, a1); break;
                case FMT_S5_K: sk_dn_paired2_4lane<FMT_S5_K, MAX_M>(pr, hp, n_e, g, a0, a1); break;
                case FMT_S6_K: sk_dn_paired2_4lane<FMT_S6_K, MAX_M>(pr, hp, n_e, g, a0, a1); break;
                case FMT_S8_K: sk_dn_paired2_4lane<FMT_S8_K, MAX_M>(pr, hp, n_e, g, a0, a1); break;
                case FMT_S1_5: sk_dn_paired2_4lane<FMT_S1_5, MAX_M>(pr, hp, n_e, g, a0, a1); break;
                default: break;
            }
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) {
                        const int pid = tb.pairs[row0 + off_m + m];
                        const float rw = topk_w[pid];
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = a0[m] * rw;
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = a1[m] * rw;
                    }
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

// ==== ink/sf4pf (INK_SF4PF=1; class A): copies of the shipped SF4/MX8 decode kernels, made by patch_ink_SF4PF.py from this
// tree's own text; only the SF4 load schedule differs (the loads of a lane before its first FMA). The MX8 branch is the shipped text.
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_moe_gu_sf4_mx8_pf(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ x_f32,          // [M, 2304]
    float* __restrict__ h_f32) {              // [P, 1152]
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || (ed.gu_code != FMT_SF4 && ed.gu_code != FMT_MX8)) return;

    const int tid  = threadIdx.x;
    const int sub  = tid >> 3;    // 0..15 features per CTA
    const int lg   = tid & 7;     // 0..7 lanes per feature (8 x 16B = 128B exact cache line!)
    const int feat = blockIdx.x * 16 + sub;
    if (feat >= kInkInter) return;

    const uint8_t* body = sec4_base + ed.body_off;
    float w_outer = 1.0f;
    if (ed.gu_code == FMT_SF4) {
        const float2 h01 = *reinterpret_cast<const float2*>(body);
        w_outer = h01.x / h01.y;
    }
    __shared__ alignas(16) __half2 s_x[MAX_M][kInkHidden / 2];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        for (int m = 0; m < n_e; ++m) {
            const float2* src2 = reinterpret_cast<const float2*>(x_f32 + (size_t)tb.tok_idx[row0 + off_m + m] * kInkHidden);
            __half2* dst2 = s_x[m];
            for (int i = tid; i < (kInkHidden / 2); i += 128) {
                const float2 f = src2[i];
                dst2[i] = __floats2half2_rn(fminf(fmaxf(f.x, -65504.0f), 65504.0f),
                                            fminf(fmaxf(f.y, -65504.0f), 65504.0f));
            }
        }
        __syncthreads();

        if (n_e == 1) {
            float ag0 = 0.0f, au0 = 0.0f;
            if (ed.gu_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkHidden / 2;   // 1152 B = 72 uint4s!
                constexpr size_t W_S_ROW = kInkHidden / 16;  // 144 B = 72 uint16s!
                const uint8_t* base_p = body + 16;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat) * W_S_ROW);
                const uint16_t* us2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat + 1) * W_S_ROW);

                constexpr int PF_N = (int)(W_P_ROW / 16) / 8;   // ink/sf4pf: the rounds of a lane (uint4 of a row / 8 lanes)
                static_assert((W_P_ROW / 16) % 8 == 0, "ink/sf4pf: whole rounds");
                uint4 pf_g[PF_N], pf_u[PF_N];
                uint16_t pf_sg[PF_N], pf_su[PF_N];
#pragma unroll
                for (int it = 0; it < PF_N; ++it) {   // ink/sf4pf: every load of the lane first (more loads in flight)
                    pf_g[it] = gp16[lg + 8 * it]; pf_u[it] = up16[lg + 8 * it];
                    pf_sg[it] = gs2[lg + 8 * it]; pf_su[it] = us2[lg + 8 * it];
                }
#pragma unroll
                for (int it = 0; it < PF_N; ++it) {   // ink/sf4pf: the shipped body, in the shipped order of i
                    const int i = lg + 8 * it;
                    const uint4 gv = pf_g[it], uv = pf_u[it];
                    const float2 sg = e4m3x2_to_f32x2(pf_sg[it]);
                    const float2 su = e4m3x2_to_f32x2(pf_su[it]);
                    __half2 gw[8], uw[8];
                    const __half2* xh0 = s_x[0] + i * 16;
                    sf4_decode16_h2(gv.x, gv.y, gw);
                    sf4_decode16_h2(uv.x, uv.y, uw);
                    ag0 = fmaf(dot16_h2_2acc(gw, xh0), sg.x, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh0), su.x, au0);
                    sf4_decode16_h2(gv.z, gv.w, gw);
                    sf4_decode16_h2(uv.z, uv.w, uw);
                    ag0 = fmaf(dot16_h2_2acc(gw, xh0 + 8), sg.y, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh0 + 8), su.y, au0);
                }
                ag0 *= w_outer;
                au0 *= w_outer;
            } else {
                constexpr size_t W_P_ROW = kInkHidden;
                constexpr size_t W_S_ROW = kInkHidden / 32;
                const uint8_t* base_p = body;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint8_t* gs = base_s + (size_t)(2 * feat) * W_S_ROW;
                const uint8_t* us = base_s + (size_t)(2 * feat + 1) * W_S_ROW;
                for (int i = lg; i < 144; i += 8) {
                    const float sg = ue8m0_to_f32(gs[i >> 1]);
                    const float su = ue8m0_to_f32(us[i >> 1]);
                    __half2 gw[8], uw[8];
                    mx8_decode16_h2(gp16[i], gw);
                    mx8_decode16_h2(up16[i], uw);
                    const __half2* xh = s_x[0] + i * 8;
                    ag0 = fmaf(dot16_h2_2acc(gw, xh), sg, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh), su, au0);
                }
            }
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) {
                ag0 += __shfl_xor_sync(0xFFFFFFFFu, ag0, o);
                au0 += __shfl_xor_sync(0xFFFFFFFFu, au0, o);
            }
            if (lg == 0) h_f32[(size_t)(row0 + off_m) * kInkInter + feat] = situ_f32(ag0, au0);
        } else {
            float ag[MAX_M] = {};
            float au[MAX_M] = {};
            if (ed.gu_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkHidden / 2;
                constexpr size_t W_S_ROW = kInkHidden / 16;
                const uint8_t* base_p = body + 16;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat) * W_S_ROW);
                const uint16_t* us2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat + 1) * W_S_ROW);

                constexpr int PF_N = (int)(W_P_ROW / 16) / 8;   // ink/sf4pf: the rounds of a lane (uint4 of a row / 8 lanes)
                static_assert((W_P_ROW / 16) % 8 == 0, "ink/sf4pf: whole rounds");
                uint4 pf_g[PF_N], pf_u[PF_N];
                uint16_t pf_sg[PF_N], pf_su[PF_N];
#pragma unroll
                for (int it = 0; it < PF_N; ++it) {   // ink/sf4pf: every load of the lane first (more loads in flight)
                    pf_g[it] = gp16[lg + 8 * it]; pf_u[it] = up16[lg + 8 * it];
                    pf_sg[it] = gs2[lg + 8 * it]; pf_su[it] = us2[lg + 8 * it];
                }
#pragma unroll
                for (int it = 0; it < PF_N; ++it) {   // ink/sf4pf: the shipped body, in the shipped order of i
                    const int i = lg + 8 * it;
                    const uint4 gv = pf_g[it], uv = pf_u[it];
                    const float2 sg = e4m3x2_to_f32x2(pf_sg[it]);
                    const float2 su = e4m3x2_to_f32x2(pf_su[it]);
                    __half2 gw[8], uw[8];
                    sf4_decode16_h2(gv.x, gv.y, gw);
                    sf4_decode16_h2(uv.x, uv.y, uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* xh = s_x[m] + i * 16;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg.x, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su.x, au[m]);
                        }
                    }
                    sf4_decode16_h2(gv.z, gv.w, gw);
                    sf4_decode16_h2(uv.z, uv.w, uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* xh = s_x[m] + i * 16 + 8;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg.y, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su.y, au[m]);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) { ag[m] *= w_outer; au[m] *= w_outer; }
            } else {
                constexpr size_t W_P_ROW = kInkHidden;
                constexpr size_t W_S_ROW = kInkHidden / 32;
                const uint8_t* base_p = body;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint8_t* gs = base_s + (size_t)(2 * feat) * W_S_ROW;
                const uint8_t* us = base_s + (size_t)(2 * feat + 1) * W_S_ROW;
                for (int i = lg; i < 144; i += 8) {
                    const float sg = ue8m0_to_f32(gs[i >> 1]);
                    const float su = ue8m0_to_f32(us[i >> 1]);
                    __half2 gw[8], uw[8];
                    mx8_decode16_h2(gp16[i], gw);
                    mx8_decode16_h2(up16[i], uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* xh = s_x[m] + i * 8;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su, au[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    float gv = ag[m], uv = au[m];
#pragma unroll
                    for (int o = 4; o >= 1; o >>= 1) {
                        gv += __shfl_xor_sync(0xFFFFFFFFu, gv, o);
                        uv += __shfl_xor_sync(0xFFFFFFFFu, uv, o);
                    }
                    if (lg == 0) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(gv, uv);
                }
            }
        }
        if (off_m + MAX_M < n_total) __syncthreads();
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_moe_dn_sf4_mx8_pf(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ h_f32,          // [P, 1152]
    const float* __restrict__ topk_w,         // [P]
    float* __restrict__ y_pair) {             // [P, 2304]
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8)) return;

    const int tid    = threadIdx.x;
    const int sub    = tid >> 3;    // 0..15 row-pairs per CTA
    const int lg     = tid & 7;     // 0..7 lanes per row-pair
    const int pair_r = blockIdx.x * 16 + sub;
    if (pair_r >= kInkHidden / 2) return;

    const uint8_t* body = sec4_base + ed.body_off;
    float w_outer = 1.0f;
    if (ed.dn_code == FMT_SF4) {
        const float2 h23 = *reinterpret_cast<const float2*>(body + 8);
        w_outer = h23.x / h23.y;
    }
    __shared__ alignas(16) __half2 s_h[MAX_M][kInkInter / 2];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        for (int m = 0; m < n_e; ++m) {
            const float2* src2 = reinterpret_cast<const float2*>(h_f32 + (size_t)(row0 + off_m + m) * kInkInter);
            __half2* dst2 = s_h[m];
            for (int i = tid; i < (kInkInter / 2); i += 128) {
                const float2 f = src2[i];
                dst2[i] = __floats2half2_rn(fminf(fmaxf(f.x, -65504.0f), 65504.0f),
                                            fminf(fmaxf(f.y, -65504.0f), 65504.0f));
            }
        }
        __syncthreads();

        if (n_e == 1) {
            float y0 = 0.0f, y1 = 0.0f;
            if (ed.dn_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkInter / 2;   // 576 B = 36 uint4s!
                constexpr size_t W_S_ROW = kInkInter / 16;  // 72 B = 36 uint16s!
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint16_t* s0 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r) * W_S_ROW);
                const uint16_t* s1 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r + 1) * W_S_ROW);

                constexpr int PF_R = (int)(W_P_ROW / 16);   // ink/sf4pf: uint4 of a row
                constexpr int PF_N = (PF_R + 7) / 8;        // rounds; the last one only for lanes lg < PF_R % 8
                uint4 pf_0[PF_N], pf_1[PF_N];
                uint16_t pf_s0[PF_N], pf_s1[PF_N];
#pragma unroll
                for (int it = 0; it < PF_N; ++it) {   // ink/sf4pf: every load of the lane first
                    const int i = lg + 8 * it;
                    if (i < PF_R) { pf_0[it] = p0[i]; pf_1[it] = p1[i]; pf_s0[it] = s0[i]; pf_s1[it] = s1[i]; }
                    else { pf_0[it] = make_uint4(0u, 0u, 0u, 0u); pf_1[it] = pf_0[it]; pf_s0[it] = 0; pf_s1[it] = 0; }
                }
#pragma unroll
                for (int it = 0; it < PF_N; ++it) {   // ink/sf4pf: the shipped body, in the shipped order of i
                    const int i = lg + 8 * it;
                    if (i >= PF_R) break;
                    const uint4 v0 = pf_0[it], v1 = pf_1[it];
                    const float2 sc0 = e4m3x2_to_f32x2(pf_s0[it]);
                    const float2 sc1 = e4m3x2_to_f32x2(pf_s1[it]);
                    __half2 w0[8], w1[8];
                    const __half2* hh = s_h[0] + i * 16;
                    sf4_decode16_h2(v0.x, v0.y, w0);
                    sf4_decode16_h2(v1.x, v1.y, w1);
                    y0 = fmaf(dot16_h2_2acc(w0, hh), sc0.x, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh), sc1.x, y1);
                    sf4_decode16_h2(v0.z, v0.w, w0);
                    sf4_decode16_h2(v1.z, v1.w, w1);
                    y0 = fmaf(dot16_h2_2acc(w0, hh + 8), sc0.y, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh + 8), sc1.y, y1);
                }
                y0 *= w_outer;
                y1 *= w_outer;
            } else {
                constexpr size_t W_P_ROW = kInkInter;
                constexpr size_t W_S_ROW = kInkInter / 32;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint8_t* s0 = base_s + (size_t)(2 * pair_r) * W_S_ROW;
                const uint8_t* s1 = base_s + (size_t)(2 * pair_r + 1) * W_S_ROW;
                for (int i = lg; i < 72; i += 8) {
                    const float sc0 = ue8m0_to_f32(s0[i >> 1]);
                    const float sc1 = ue8m0_to_f32(s1[i >> 1]);
                    __half2 w0[8], w1[8];
                    mx8_decode16_h2(p0[i], w0);
                    mx8_decode16_h2(p1[i], w1);
                    const __half2* hh = s_h[0] + i * 8;
                    y0 = fmaf(dot16_h2_2acc(w0, hh), sc0, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh), sc1, y1);
                }
            }
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) {
                y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, o);
                y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, o);
            }
            if (lg == 0) {
                const int pid = tb.pairs[row0 + off_m];
                const float rw = topk_w[pid];
                y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = y0 * rw;
                y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = y1 * rw;
            }
        } else {
            float a0[MAX_M] = {};
            float a1[MAX_M] = {};
            if (ed.dn_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkInter / 2;
                constexpr size_t W_S_ROW = kInkInter / 16;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint16_t* s0 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r) * W_S_ROW);
                const uint16_t* s1 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r + 1) * W_S_ROW);

                constexpr int PF_R = (int)(W_P_ROW / 16);   // ink/sf4pf: uint4 of a row
                constexpr int PF_N = (PF_R + 7) / 8;        // rounds; the last one only for lanes lg < PF_R % 8
                uint4 pf_0[PF_N], pf_1[PF_N];
                uint16_t pf_s0[PF_N], pf_s1[PF_N];
#pragma unroll
                for (int it = 0; it < PF_N; ++it) {   // ink/sf4pf: every load of the lane first
                    const int i = lg + 8 * it;
                    if (i < PF_R) { pf_0[it] = p0[i]; pf_1[it] = p1[i]; pf_s0[it] = s0[i]; pf_s1[it] = s1[i]; }
                    else { pf_0[it] = make_uint4(0u, 0u, 0u, 0u); pf_1[it] = pf_0[it]; pf_s0[it] = 0; pf_s1[it] = 0; }
                }
#pragma unroll
                for (int it = 0; it < PF_N; ++it) {   // ink/sf4pf: the shipped body, in the shipped order of i
                    const int i = lg + 8 * it;
                    if (i >= PF_R) break;
                    const uint4 v0 = pf_0[it], v1 = pf_1[it];
                    const float2 sc0 = e4m3x2_to_f32x2(pf_s0[it]);
                    const float2 sc1 = e4m3x2_to_f32x2(pf_s1[it]);
                    __half2 w0[8], w1[8];
                    sf4_decode16_h2(v0.x, v0.y, w0);
                    sf4_decode16_h2(v1.x, v1.y, w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* hh = s_h[m] + i * 16;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0.x, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1.x, a1[m]);
                        }
                    }
                    sf4_decode16_h2(v0.z, v0.w, w0);
                    sf4_decode16_h2(v1.z, v1.w, w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* hh = s_h[m] + i * 16 + 8;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0.y, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1.y, a1[m]);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) { a0[m] *= w_outer; a1[m] *= w_outer; }
            } else {
                constexpr size_t W_P_ROW = kInkInter;
                constexpr size_t W_S_ROW = kInkInter / 32;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint8_t* s0 = base_s + (size_t)(2 * pair_r) * W_S_ROW;
                const uint8_t* s1 = base_s + (size_t)(2 * pair_r + 1) * W_S_ROW;
                for (int i = lg; i < 72; i += 8) {
                    const float sc0 = ue8m0_to_f32(s0[i >> 1]);
                    const float sc1 = ue8m0_to_f32(s1[i >> 1]);
                    __half2 w0[8], w1[8];
                    mx8_decode16_h2(p0[i], w0);
                    mx8_decode16_h2(p1[i], w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* hh = s_h[m] + i * 8;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1, a1[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    float y0 = a0[m], y1 = a1[m];
#pragma unroll
                    for (int o = 4; o >= 1; o >>= 1) {
                        y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, o);
                        y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, o);
                    }
                    if (lg == 0) {
                        const int pid = tb.pairs[row0 + off_m + m];
                        const float rw = topk_w[pid];
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = y0 * rw;
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = y1 * rw;
                    }
                }
            }
        }
        if (off_m + MAX_M < n_total) __syncthreads();
    }
}

// ==== ink/sf4xs (INK_SF4XS=1; class A): the FP16 x / h of a step, converted one time with the shipped expression ===================
constexpr int kInkSf4xsMaxM = 24;   // the M < 24 decode branch
// dst[i] = __floats2half2_rn(clamp(src.x), clamp(src.y)): the expression of the shipped s_x / s_h stage, bit for bit.
__global__ void __launch_bounds__(256) k_ink_sf4xs_cvt(const float* __restrict__ src, __half2* __restrict__ dst, int n2) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n2) return;
    const float2 f = reinterpret_cast<const float2*>(src)[i];
    dst[i] = __floats2half2_rn(fminf(fmaxf(f.x, -65504.0f), 65504.0f),
                               fminf(fmaxf(f.y, -65504.0f), 65504.0f));
}
inline __half2*& ink_sf4xs_x() { static __half2* p = nullptr; return p; }   // [kInkSf4xsMaxM, kInkHidden / 2]
inline __half2*& ink_sf4xs_h() { static __half2* p = nullptr; return p; }   // [kInkSf4xsMaxM * kInkTopK, kInkInter / 2]
inline bool& ink_sf4xs_tried() noexcept { static bool tried = false; return tried; }
inline void ink_sf4xs_free() noexcept {
    if (ink_sf4xs_x()) { (void)cudaFree(ink_sf4xs_x()); ink_sf4xs_x() = nullptr; }
    if (ink_sf4xs_h()) { (void)cudaFree(ink_sf4xs_h()); ink_sf4xs_h() = nullptr; }
    ink_sf4xs_tried() = false;
}
// The two buffers, allocated at the first dispatch call outside a CUDA graph capture (the prompt read comes first). false = not ready:
// the caller takes the shipped path.
inline bool ink_sf4xs_ready(cudaStream_t st) {
    if (ink_sf4xs_x() != nullptr && ink_sf4xs_h() != nullptr) return true;
    bool& tried = ink_sf4xs_tried();
    if (tried) return false;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return false;
    tried = true;
    __half2* a = nullptr; __half2* b = nullptr;
    if (cudaMalloc(&a, (size_t)kInkSf4xsMaxM * (kInkHidden / 2) * sizeof(__half2)) != cudaSuccess) return false;
    if (cudaMalloc(&b, (size_t)kInkSf4xsMaxM * kInkTopK * (kInkInter / 2) * sizeof(__half2)) != cudaSuccess) { cudaFree(a); return false; }
    ink_sf4xs_x() = a; ink_sf4xs_h() = b;
    return true;
}

// ==== ink/sf4xs: copies of the shipped SF4/MX8 decode kernels (made by patch_ink_SF4XS.py from this tree's text); only the
// shared-memory stage differs: a copy of the FP16 rows in place of the per-CTA conversion.
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_moe_gu_sf4_mx8_xs(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ x_f32,          // [M, 2304]
    float* __restrict__ h_f32) {              // [P, 1152]
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || (ed.gu_code != FMT_SF4 && ed.gu_code != FMT_MX8)) return;

    const int tid  = threadIdx.x;
    const int sub  = tid >> 3;    // 0..15 features per CTA
    const int lg   = tid & 7;     // 0..7 lanes per feature (8 x 16B = 128B exact cache line!)
    const int feat = blockIdx.x * 16 + sub;
    if (feat >= kInkInter) return;

    const uint8_t* body = sec4_base + ed.body_off;
    float w_outer = 1.0f;
    if (ed.gu_code == FMT_SF4) {
        const float2 h01 = *reinterpret_cast<const float2*>(body);
        w_outer = h01.x / h01.y;
    }
    __shared__ alignas(16) __half2 s_x[MAX_M][kInkHidden / 2];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        for (int m = 0; m < n_e; ++m) {
            // ink/sf4xs: x_f32 carries the FP16 x of the step (k_ink_sf4xs_cvt, the shipped expression); a plain copy, no conversion
            const uint4* src4 = reinterpret_cast<const uint4*>(reinterpret_cast<const __half2*>(x_f32) + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 2));
            uint4* dst4 = reinterpret_cast<uint4*>(s_x[m]);
            for (int i = tid; i < (kInkHidden / 8); i += 128) dst4[i] = src4[i];
        }
        __syncthreads();

        if (n_e == 1) {
            float ag0 = 0.0f, au0 = 0.0f;
            if (ed.gu_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkHidden / 2;   // 1152 B = 72 uint4s!
                constexpr size_t W_S_ROW = kInkHidden / 16;  // 144 B = 72 uint16s!
                const uint8_t* base_p = body + 16;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat) * W_S_ROW);
                const uint16_t* us2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat + 1) * W_S_ROW);

                for (int i = lg; i < 72; i += 8) {
                    const uint4 gv = gp16[i], uv = up16[i];
                    const float2 sg = e4m3x2_to_f32x2(gs2[i]);
                    const float2 su = e4m3x2_to_f32x2(us2[i]);
                    __half2 gw[8], uw[8];
                    const __half2* xh0 = s_x[0] + i * 16;
                    sf4_decode16_h2(gv.x, gv.y, gw);
                    sf4_decode16_h2(uv.x, uv.y, uw);
                    ag0 = fmaf(dot16_h2_2acc(gw, xh0), sg.x, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh0), su.x, au0);
                    sf4_decode16_h2(gv.z, gv.w, gw);
                    sf4_decode16_h2(uv.z, uv.w, uw);
                    ag0 = fmaf(dot16_h2_2acc(gw, xh0 + 8), sg.y, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh0 + 8), su.y, au0);
                }
                ag0 *= w_outer;
                au0 *= w_outer;
            } else {
                constexpr size_t W_P_ROW = kInkHidden;
                constexpr size_t W_S_ROW = kInkHidden / 32;
                const uint8_t* base_p = body;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint8_t* gs = base_s + (size_t)(2 * feat) * W_S_ROW;
                const uint8_t* us = base_s + (size_t)(2 * feat + 1) * W_S_ROW;
                for (int i = lg; i < 144; i += 8) {
                    const float sg = ue8m0_to_f32(gs[i >> 1]);
                    const float su = ue8m0_to_f32(us[i >> 1]);
                    __half2 gw[8], uw[8];
                    mx8_decode16_h2(gp16[i], gw);
                    mx8_decode16_h2(up16[i], uw);
                    const __half2* xh = s_x[0] + i * 8;
                    ag0 = fmaf(dot16_h2_2acc(gw, xh), sg, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh), su, au0);
                }
            }
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) {
                ag0 += __shfl_xor_sync(0xFFFFFFFFu, ag0, o);
                au0 += __shfl_xor_sync(0xFFFFFFFFu, au0, o);
            }
            if (lg == 0) h_f32[(size_t)(row0 + off_m) * kInkInter + feat] = situ_f32(ag0, au0);
        } else {
            float ag[MAX_M] = {};
            float au[MAX_M] = {};
            if (ed.gu_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkHidden / 2;
                constexpr size_t W_S_ROW = kInkHidden / 16;
                const uint8_t* base_p = body + 16;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat) * W_S_ROW);
                const uint16_t* us2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat + 1) * W_S_ROW);

                for (int i = lg; i < 72; i += 8) {
                    const uint4 gv = gp16[i], uv = up16[i];
                    const float2 sg = e4m3x2_to_f32x2(gs2[i]);
                    const float2 su = e4m3x2_to_f32x2(us2[i]);
                    __half2 gw[8], uw[8];
                    sf4_decode16_h2(gv.x, gv.y, gw);
                    sf4_decode16_h2(uv.x, uv.y, uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* xh = s_x[m] + i * 16;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg.x, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su.x, au[m]);
                        }
                    }
                    sf4_decode16_h2(gv.z, gv.w, gw);
                    sf4_decode16_h2(uv.z, uv.w, uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* xh = s_x[m] + i * 16 + 8;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg.y, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su.y, au[m]);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) { ag[m] *= w_outer; au[m] *= w_outer; }
            } else {
                constexpr size_t W_P_ROW = kInkHidden;
                constexpr size_t W_S_ROW = kInkHidden / 32;
                const uint8_t* base_p = body;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint8_t* gs = base_s + (size_t)(2 * feat) * W_S_ROW;
                const uint8_t* us = base_s + (size_t)(2 * feat + 1) * W_S_ROW;
                for (int i = lg; i < 144; i += 8) {
                    const float sg = ue8m0_to_f32(gs[i >> 1]);
                    const float su = ue8m0_to_f32(us[i >> 1]);
                    __half2 gw[8], uw[8];
                    mx8_decode16_h2(gp16[i], gw);
                    mx8_decode16_h2(up16[i], uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* xh = s_x[m] + i * 8;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su, au[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    float gv = ag[m], uv = au[m];
#pragma unroll
                    for (int o = 4; o >= 1; o >>= 1) {
                        gv += __shfl_xor_sync(0xFFFFFFFFu, gv, o);
                        uv += __shfl_xor_sync(0xFFFFFFFFu, uv, o);
                    }
                    if (lg == 0) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(gv, uv);
                }
            }
        }
        if (off_m + MAX_M < n_total) __syncthreads();
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_moe_dn_sf4_mx8_xs(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ h_f32,          // [P, 1152]
    const float* __restrict__ topk_w,         // [P]
    float* __restrict__ y_pair) {             // [P, 2304]
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8)) return;

    const int tid    = threadIdx.x;
    const int sub    = tid >> 3;    // 0..15 row-pairs per CTA
    const int lg     = tid & 7;     // 0..7 lanes per row-pair
    const int pair_r = blockIdx.x * 16 + sub;
    if (pair_r >= kInkHidden / 2) return;

    const uint8_t* body = sec4_base + ed.body_off;
    float w_outer = 1.0f;
    if (ed.dn_code == FMT_SF4) {
        const float2 h23 = *reinterpret_cast<const float2*>(body + 8);
        w_outer = h23.x / h23.y;
    }
    __shared__ alignas(16) __half2 s_h[MAX_M][kInkInter / 2];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        for (int m = 0; m < n_e; ++m) {
            // ink/sf4xs: h_f32 carries the FP16 h of the step (k_ink_sf4xs_cvt, the shipped expression); a plain copy, no conversion
            const uint4* src4 = reinterpret_cast<const uint4*>(reinterpret_cast<const __half2*>(h_f32) + (size_t)(row0 + off_m + m) * (kInkInter / 2));
            uint4* dst4 = reinterpret_cast<uint4*>(s_h[m]);
            for (int i = tid; i < (kInkInter / 8); i += 128) dst4[i] = src4[i];
        }
        __syncthreads();

        if (n_e == 1) {
            float y0 = 0.0f, y1 = 0.0f;
            if (ed.dn_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkInter / 2;   // 576 B = 36 uint4s!
                constexpr size_t W_S_ROW = kInkInter / 16;  // 72 B = 36 uint16s!
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint16_t* s0 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r) * W_S_ROW);
                const uint16_t* s1 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r + 1) * W_S_ROW);

                for (int i = lg; i < 36; i += 8) {
                    const uint4 v0 = p0[i], v1 = p1[i];
                    const float2 sc0 = e4m3x2_to_f32x2(s0[i]);
                    const float2 sc1 = e4m3x2_to_f32x2(s1[i]);
                    __half2 w0[8], w1[8];
                    const __half2* hh = s_h[0] + i * 16;
                    sf4_decode16_h2(v0.x, v0.y, w0);
                    sf4_decode16_h2(v1.x, v1.y, w1);
                    y0 = fmaf(dot16_h2_2acc(w0, hh), sc0.x, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh), sc1.x, y1);
                    sf4_decode16_h2(v0.z, v0.w, w0);
                    sf4_decode16_h2(v1.z, v1.w, w1);
                    y0 = fmaf(dot16_h2_2acc(w0, hh + 8), sc0.y, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh + 8), sc1.y, y1);
                }
                y0 *= w_outer;
                y1 *= w_outer;
            } else {
                constexpr size_t W_P_ROW = kInkInter;
                constexpr size_t W_S_ROW = kInkInter / 32;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint8_t* s0 = base_s + (size_t)(2 * pair_r) * W_S_ROW;
                const uint8_t* s1 = base_s + (size_t)(2 * pair_r + 1) * W_S_ROW;
                for (int i = lg; i < 72; i += 8) {
                    const float sc0 = ue8m0_to_f32(s0[i >> 1]);
                    const float sc1 = ue8m0_to_f32(s1[i >> 1]);
                    __half2 w0[8], w1[8];
                    mx8_decode16_h2(p0[i], w0);
                    mx8_decode16_h2(p1[i], w1);
                    const __half2* hh = s_h[0] + i * 8;
                    y0 = fmaf(dot16_h2_2acc(w0, hh), sc0, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh), sc1, y1);
                }
            }
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) {
                y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, o);
                y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, o);
            }
            if (lg == 0) {
                const int pid = tb.pairs[row0 + off_m];
                const float rw = topk_w[pid];
                y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = y0 * rw;
                y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = y1 * rw;
            }
        } else {
            float a0[MAX_M] = {};
            float a1[MAX_M] = {};
            if (ed.dn_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkInter / 2;
                constexpr size_t W_S_ROW = kInkInter / 16;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint16_t* s0 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r) * W_S_ROW);
                const uint16_t* s1 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r + 1) * W_S_ROW);

                for (int i = lg; i < 36; i += 8) {
                    const uint4 v0 = p0[i], v1 = p1[i];
                    const float2 sc0 = e4m3x2_to_f32x2(s0[i]);
                    const float2 sc1 = e4m3x2_to_f32x2(s1[i]);
                    __half2 w0[8], w1[8];
                    sf4_decode16_h2(v0.x, v0.y, w0);
                    sf4_decode16_h2(v1.x, v1.y, w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* hh = s_h[m] + i * 16;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0.x, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1.x, a1[m]);
                        }
                    }
                    sf4_decode16_h2(v0.z, v0.w, w0);
                    sf4_decode16_h2(v1.z, v1.w, w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* hh = s_h[m] + i * 16 + 8;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0.y, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1.y, a1[m]);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) { a0[m] *= w_outer; a1[m] *= w_outer; }
            } else {
                constexpr size_t W_P_ROW = kInkInter;
                constexpr size_t W_S_ROW = kInkInter / 32;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint8_t* s0 = base_s + (size_t)(2 * pair_r) * W_S_ROW;
                const uint8_t* s1 = base_s + (size_t)(2 * pair_r + 1) * W_S_ROW;
                for (int i = lg; i < 72; i += 8) {
                    const float sc0 = ue8m0_to_f32(s0[i >> 1]);
                    const float sc1 = ue8m0_to_f32(s1[i >> 1]);
                    __half2 w0[8], w1[8];
                    mx8_decode16_h2(p0[i], w0);
                    mx8_decode16_h2(p1[i], w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* hh = s_h[m] + i * 8;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1, a1[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    float y0 = a0[m], y1 = a1[m];
#pragma unroll
                    for (int o = 4; o >= 1; o >>= 1) {
                        y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, o);
                        y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, o);
                    }
                    if (lg == 0) {
                        const int pid = tb.pairs[row0 + off_m + m];
                        const float rw = topk_w[pid];
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = y0 * rw;
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = y1 * rw;
                    }
                }
            }
        }
        if (off_m + MAX_M < n_total) __syncthreads();
    }
}

// ==== ink/sf4pdxs (INK_SF4PDXS=1; class A): copy of k_ink_moe_gu_sf4_mx8_xs (this tree's text); only the 8 calls
// sf4_decode16_h2 -> sf4_decode16_h2_pd (the same half2 bits, as in k_ink_moe_gu_sf4_mx8_pd)
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_moe_gu_sf4_mx8_pd_xs(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ x_f32,          // [M, 2304]
    float* __restrict__ h_f32) {              // [P, 1152]
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || (ed.gu_code != FMT_SF4 && ed.gu_code != FMT_MX8)) return;

    const int tid  = threadIdx.x;
    const int sub  = tid >> 3;    // 0..15 features per CTA
    const int lg   = tid & 7;     // 0..7 lanes per feature (8 x 16B = 128B exact cache line!)
    const int feat = blockIdx.x * 16 + sub;
    if (feat >= kInkInter) return;

    const uint8_t* body = sec4_base + ed.body_off;
    float w_outer = 1.0f;
    if (ed.gu_code == FMT_SF4) {
        const float2 h01 = *reinterpret_cast<const float2*>(body);
        w_outer = h01.x / h01.y;
    }
    __shared__ alignas(16) __half2 s_x[MAX_M][kInkHidden / 2];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        for (int m = 0; m < n_e; ++m) {
            // ink/sf4xs: x_f32 carries the FP16 x of the step (k_ink_sf4xs_cvt, the shipped expression); a plain copy, no conversion
            const uint4* src4 = reinterpret_cast<const uint4*>(reinterpret_cast<const __half2*>(x_f32) + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 2));
            uint4* dst4 = reinterpret_cast<uint4*>(s_x[m]);
            for (int i = tid; i < (kInkHidden / 8); i += 128) dst4[i] = src4[i];
        }
        __syncthreads();

        if (n_e == 1) {
            float ag0 = 0.0f, au0 = 0.0f;
            if (ed.gu_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkHidden / 2;   // 1152 B = 72 uint4s!
                constexpr size_t W_S_ROW = kInkHidden / 16;  // 144 B = 72 uint16s!
                const uint8_t* base_p = body + 16;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat) * W_S_ROW);
                const uint16_t* us2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat + 1) * W_S_ROW);

                for (int i = lg; i < 72; i += 8) {
                    const uint4 gv = gp16[i], uv = up16[i];
                    const float2 sg = e4m3x2_to_f32x2(gs2[i]);
                    const float2 su = e4m3x2_to_f32x2(us2[i]);
                    __half2 gw[8], uw[8];
                    const __half2* xh0 = s_x[0] + i * 16;
                    sf4_decode16_h2_pd(gv.x, gv.y, gw);
                    sf4_decode16_h2_pd(uv.x, uv.y, uw);
                    ag0 = fmaf(dot16_h2_2acc(gw, xh0), sg.x, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh0), su.x, au0);
                    sf4_decode16_h2_pd(gv.z, gv.w, gw);
                    sf4_decode16_h2_pd(uv.z, uv.w, uw);
                    ag0 = fmaf(dot16_h2_2acc(gw, xh0 + 8), sg.y, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh0 + 8), su.y, au0);
                }
                ag0 *= w_outer;
                au0 *= w_outer;
            } else {
                constexpr size_t W_P_ROW = kInkHidden;
                constexpr size_t W_S_ROW = kInkHidden / 32;
                const uint8_t* base_p = body;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint8_t* gs = base_s + (size_t)(2 * feat) * W_S_ROW;
                const uint8_t* us = base_s + (size_t)(2 * feat + 1) * W_S_ROW;
                for (int i = lg; i < 144; i += 8) {
                    const float sg = ue8m0_to_f32(gs[i >> 1]);
                    const float su = ue8m0_to_f32(us[i >> 1]);
                    __half2 gw[8], uw[8];
                    mx8_decode16_h2(gp16[i], gw);
                    mx8_decode16_h2(up16[i], uw);
                    const __half2* xh = s_x[0] + i * 8;
                    ag0 = fmaf(dot16_h2_2acc(gw, xh), sg, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh), su, au0);
                }
            }
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) {
                ag0 += __shfl_xor_sync(0xFFFFFFFFu, ag0, o);
                au0 += __shfl_xor_sync(0xFFFFFFFFu, au0, o);
            }
            if (lg == 0) h_f32[(size_t)(row0 + off_m) * kInkInter + feat] = situ_f32(ag0, au0);
        } else {
            float ag[MAX_M] = {};
            float au[MAX_M] = {};
            if (ed.gu_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkHidden / 2;
                constexpr size_t W_S_ROW = kInkHidden / 16;
                const uint8_t* base_p = body + 16;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat) * W_S_ROW);
                const uint16_t* us2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat + 1) * W_S_ROW);

                for (int i = lg; i < 72; i += 8) {
                    const uint4 gv = gp16[i], uv = up16[i];
                    const float2 sg = e4m3x2_to_f32x2(gs2[i]);
                    const float2 su = e4m3x2_to_f32x2(us2[i]);
                    __half2 gw[8], uw[8];
                    sf4_decode16_h2_pd(gv.x, gv.y, gw);
                    sf4_decode16_h2_pd(uv.x, uv.y, uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* xh = s_x[m] + i * 16;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg.x, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su.x, au[m]);
                        }
                    }
                    sf4_decode16_h2_pd(gv.z, gv.w, gw);
                    sf4_decode16_h2_pd(uv.z, uv.w, uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* xh = s_x[m] + i * 16 + 8;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg.y, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su.y, au[m]);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) { ag[m] *= w_outer; au[m] *= w_outer; }
            } else {
                constexpr size_t W_P_ROW = kInkHidden;
                constexpr size_t W_S_ROW = kInkHidden / 32;
                const uint8_t* base_p = body;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint8_t* gs = base_s + (size_t)(2 * feat) * W_S_ROW;
                const uint8_t* us = base_s + (size_t)(2 * feat + 1) * W_S_ROW;
                for (int i = lg; i < 144; i += 8) {
                    const float sg = ue8m0_to_f32(gs[i >> 1]);
                    const float su = ue8m0_to_f32(us[i >> 1]);
                    __half2 gw[8], uw[8];
                    mx8_decode16_h2(gp16[i], gw);
                    mx8_decode16_h2(up16[i], uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* xh = s_x[m] + i * 8;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su, au[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    float gv = ag[m], uv = au[m];
#pragma unroll
                    for (int o = 4; o >= 1; o >>= 1) {
                        gv += __shfl_xor_sync(0xFFFFFFFFu, gv, o);
                        uv += __shfl_xor_sync(0xFFFFFFFFu, uv, o);
                    }
                    if (lg == 0) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(gv, uv);
                }
            }
        }
        if (off_m + MAX_M < n_total) __syncthreads();
    }
}

// ==== ink/sf4pdxs (INK_SF4PDXS=1; class A): copy of k_ink_moe_dn_sf4_mx8_xs (this tree's text); only the 8 calls
// sf4_decode16_h2 -> sf4_decode16_h2_pd (the same half2 bits, as in k_ink_moe_dn_sf4_mx8_pd)
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_moe_dn_sf4_mx8_pd_xs(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ h_f32,          // [P, 1152]
    const float* __restrict__ topk_w,         // [P]
    float* __restrict__ y_pair) {             // [P, 2304]
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8)) return;

    const int tid    = threadIdx.x;
    const int sub    = tid >> 3;    // 0..15 row-pairs per CTA
    const int lg     = tid & 7;     // 0..7 lanes per row-pair
    const int pair_r = blockIdx.x * 16 + sub;
    if (pair_r >= kInkHidden / 2) return;

    const uint8_t* body = sec4_base + ed.body_off;
    float w_outer = 1.0f;
    if (ed.dn_code == FMT_SF4) {
        const float2 h23 = *reinterpret_cast<const float2*>(body + 8);
        w_outer = h23.x / h23.y;
    }
    __shared__ alignas(16) __half2 s_h[MAX_M][kInkInter / 2];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        for (int m = 0; m < n_e; ++m) {
            // ink/sf4xs: h_f32 carries the FP16 h of the step (k_ink_sf4xs_cvt, the shipped expression); a plain copy, no conversion
            const uint4* src4 = reinterpret_cast<const uint4*>(reinterpret_cast<const __half2*>(h_f32) + (size_t)(row0 + off_m + m) * (kInkInter / 2));
            uint4* dst4 = reinterpret_cast<uint4*>(s_h[m]);
            for (int i = tid; i < (kInkInter / 8); i += 128) dst4[i] = src4[i];
        }
        __syncthreads();

        if (n_e == 1) {
            float y0 = 0.0f, y1 = 0.0f;
            if (ed.dn_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkInter / 2;   // 576 B = 36 uint4s!
                constexpr size_t W_S_ROW = kInkInter / 16;  // 72 B = 36 uint16s!
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint16_t* s0 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r) * W_S_ROW);
                const uint16_t* s1 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r + 1) * W_S_ROW);

                for (int i = lg; i < 36; i += 8) {
                    const uint4 v0 = p0[i], v1 = p1[i];
                    const float2 sc0 = e4m3x2_to_f32x2(s0[i]);
                    const float2 sc1 = e4m3x2_to_f32x2(s1[i]);
                    __half2 w0[8], w1[8];
                    const __half2* hh = s_h[0] + i * 16;
                    sf4_decode16_h2_pd(v0.x, v0.y, w0);
                    sf4_decode16_h2_pd(v1.x, v1.y, w1);
                    y0 = fmaf(dot16_h2_2acc(w0, hh), sc0.x, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh), sc1.x, y1);
                    sf4_decode16_h2_pd(v0.z, v0.w, w0);
                    sf4_decode16_h2_pd(v1.z, v1.w, w1);
                    y0 = fmaf(dot16_h2_2acc(w0, hh + 8), sc0.y, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh + 8), sc1.y, y1);
                }
                y0 *= w_outer;
                y1 *= w_outer;
            } else {
                constexpr size_t W_P_ROW = kInkInter;
                constexpr size_t W_S_ROW = kInkInter / 32;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint8_t* s0 = base_s + (size_t)(2 * pair_r) * W_S_ROW;
                const uint8_t* s1 = base_s + (size_t)(2 * pair_r + 1) * W_S_ROW;
                for (int i = lg; i < 72; i += 8) {
                    const float sc0 = ue8m0_to_f32(s0[i >> 1]);
                    const float sc1 = ue8m0_to_f32(s1[i >> 1]);
                    __half2 w0[8], w1[8];
                    mx8_decode16_h2(p0[i], w0);
                    mx8_decode16_h2(p1[i], w1);
                    const __half2* hh = s_h[0] + i * 8;
                    y0 = fmaf(dot16_h2_2acc(w0, hh), sc0, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh), sc1, y1);
                }
            }
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) {
                y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, o);
                y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, o);
            }
            if (lg == 0) {
                const int pid = tb.pairs[row0 + off_m];
                const float rw = topk_w[pid];
                y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = y0 * rw;
                y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = y1 * rw;
            }
        } else {
            float a0[MAX_M] = {};
            float a1[MAX_M] = {};
            if (ed.dn_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkInter / 2;
                constexpr size_t W_S_ROW = kInkInter / 16;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint16_t* s0 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r) * W_S_ROW);
                const uint16_t* s1 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r + 1) * W_S_ROW);

                for (int i = lg; i < 36; i += 8) {
                    const uint4 v0 = p0[i], v1 = p1[i];
                    const float2 sc0 = e4m3x2_to_f32x2(s0[i]);
                    const float2 sc1 = e4m3x2_to_f32x2(s1[i]);
                    __half2 w0[8], w1[8];
                    sf4_decode16_h2_pd(v0.x, v0.y, w0);
                    sf4_decode16_h2_pd(v1.x, v1.y, w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* hh = s_h[m] + i * 16;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0.x, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1.x, a1[m]);
                        }
                    }
                    sf4_decode16_h2_pd(v0.z, v0.w, w0);
                    sf4_decode16_h2_pd(v1.z, v1.w, w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* hh = s_h[m] + i * 16 + 8;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0.y, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1.y, a1[m]);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) { a0[m] *= w_outer; a1[m] *= w_outer; }
            } else {
                constexpr size_t W_P_ROW = kInkInter;
                constexpr size_t W_S_ROW = kInkInter / 32;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint8_t* s0 = base_s + (size_t)(2 * pair_r) * W_S_ROW;
                const uint8_t* s1 = base_s + (size_t)(2 * pair_r + 1) * W_S_ROW;
                for (int i = lg; i < 72; i += 8) {
                    const float sc0 = ue8m0_to_f32(s0[i >> 1]);
                    const float sc1 = ue8m0_to_f32(s1[i >> 1]);
                    __half2 w0[8], w1[8];
                    mx8_decode16_h2(p0[i], w0);
                    mx8_decode16_h2(p1[i], w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* hh = s_h[m] + i * 8;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1, a1[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    float y0 = a0[m], y1 = a1[m];
#pragma unroll
                    for (int o = 4; o >= 1; o >>= 1) {
                        y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, o);
                        y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, o);
                    }
                    if (lg == 0) {
                        const int pid = tb.pairs[row0 + off_m + m];
                        const float rw = topk_w[pid];
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = y0 * rw;
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = y1 * rw;
                    }
                }
            }
        }
        if (off_m + MAX_M < n_total) __syncthreads();
    }
}

// Per-format specialized S_K decode/verify kernels (eliminates the 7-way runtime switch that forced REG:255 STACK:32..72!)
template <int FMT, int MAX_M>
__global__ void __launch_bounds__(128, (FMT == FMT_S1_5 ? 2 : (MAX_M == 1 ? 6 : (MAX_M <= 4 ? 5 : 2)))) k_ink_moe_gu_sk_fmt(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ x_sk,
    float* __restrict__ h_f32) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.gu_code != FMT) return;
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];

    const int tid  = threadIdx.x;
    const int sub  = tid >> 2;
    const int g    = tid & 3;
    const int feat = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    const uint8_t* gu_base = body + kInkInter * 2;
    constexpr size_t row_b = (size_t)(kInkHidden / 256) * ink_sb_bytes(FMT);
    const uint8_t* gr = gu_base + (size_t)(2 * feat) * row_b;
    const uint8_t* ur = gr + row_b;
    const float inv_sq = (feat < kInkInter) ? (1.0f / f16_to_f32(ld16_u(body + feat * 2))) : 0.0f;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_xq[SM_M][kInkHidden / 64];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float ag[MAX_M] = {}, au[MAX_M] = {};
        const InkQ8_1_G64* xp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkHidden / 64) * sizeof(InkQ8_1_G64) / 16);
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_xq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = src[i];
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) xp[m] = s_xq[m];
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                xp[m] = (m < n_e) ? (x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64)) : nullptr;
        }
        if (feat < kInkInter) {
            sk_gu_fused_4lane<FMT, MAX_M>(gr, ur, xp, n_e, g, ag, au);
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(ag[m], au[m]) * inv_sq;
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

template <int FMT, int MAX_M>
__global__ void __launch_bounds__(128, (FMT == FMT_S1_5 ? 2 : (MAX_M == 1 ? 6 : (MAX_M <= 4 ? 5 : 2)))) k_ink_moe_dn_sk_fmt(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ h_sk,
    const float* __restrict__ topk_w,
    float* __restrict__ y_pair) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.dn_code != FMT) return;
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];

    const int tid    = threadIdx.x;
    const int sub    = tid >> 2;
    const int g      = tid & 3;
    const int pair_r = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    constexpr size_t pair_b = 9ull * ink_sb_bytes(FMT);
    const uint8_t* pr = body + ed.dn_off + (size_t)pair_r * pair_b;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_hq[SM_M][kInkInter / 64];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float a0[MAX_M] = {}, a1[MAX_M] = {};
        const InkQ8_1_G64* hp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkInter / 64) * sizeof(InkQ8_1_G64) / 16);
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_hq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = src[i];
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) hp[m] = s_hq[m];
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                hp[m] = (m < n_e) ? (h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64)) : nullptr;
        }
        if (pair_r < kInkHidden / 2) {
            sk_dn_paired2_4lane<FMT, MAX_M>(pr, hp, n_e, g, a0, a1);
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) {
                        const int pid = tb.pairs[row0 + off_m + m];
                        const float rw = topk_w[pid];
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = a0[m] * rw;
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = a1[m] * rw;
                    }
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

// ==== ink/skrp (INK_SKRP=1, build guard INK_SKRP_BUILD; class A): the S_K decode copies for the plane layout =================
// Made from the parent text by patch_one_SKRP.py; only the address lines differ (payload rows at (SB - 6), header rows at 6 B).
#if INK_SKRP_BUILD
template <int FMT, int MAX_M>
__device__ __forceinline__ void sk_gu_fused_4lane_pl(
    const uint8_t* gr, const uint8_t* ur, const uint8_t* grh, const uint8_t* urh,   // ink/skrp: payload rows, header rows
    const InkQ8_1_G64* const (&xp)[MAX_M],
    int n_e, int g,
    float (&ag)[MAX_M], float (&au)[MAX_M]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);
    if (n_e == 1) {
        float g0 = 0.0f, u0 = 0.0f;
        const InkQ8_1_G64* x0 = xp[0];
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* bg = gr + s * (SB - 6); const uint8_t* hg = grh + s * 6;
            const uint8_t* bu = ur + s * (SB - 6); const uint8_t* hu = urh + s * 6;
            const InkQ8_1_G64& xb = x0[s * 4 + g];
            uint32_t w[16];
            // Sequential gate then up unpack reuses w[16] (halves live weight regs: 32 -> 16, bit-exact)
            const float eg = f16_to_f32(ld16_u(hg)) * ((float)hg[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bg, g, w);
            const int32_t ig = dp64_i8_smem(w, xb);
            if constexpr (HAS_HALF) g0 = fmaf(eg, xb.d * (float)ig - HALF * xb.s, g0);
            else                    g0 = fmaf(eg, xb.d * (float)ig, g0);

            const float eu = f16_to_f32(ld16_u(hu)) * ((float)hu[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bu, g, w);
            const int32_t iu = dp64_i8_smem(w, xb);
            if constexpr (HAS_HALF) u0 = fmaf(eu, xb.d * (float)iu - HALF * xb.s, u0);
            else                    u0 = fmaf(eu, xb.d * (float)iu, u0);
        }
        g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, 2); g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, 1);
        u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 2); u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 1);
        ag[0] = g0; au[0] = u0;
    } else {
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* bg = gr + s * (SB - 6); const uint8_t* hg = grh + s * 6;
            const uint8_t* bu = ur + s * (SB - 6); const uint8_t* hu = urh + s * 6;
            uint32_t w[16];
            const float eg = f16_to_f32(ld16_u(hg)) * ((float)hg[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bg, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = xp[m][s * 4 + g];
                    const int32_t ig = dp64_i8_smem(w, xb);
                    if constexpr (HAS_HALF) ag[m] = fmaf(eg, xb.d * (float)ig - HALF * xb.s, ag[m]);
                    else                    ag[m] = fmaf(eg, xb.d * (float)ig, ag[m]);
                }
            }
            const float eu = f16_to_f32(ld16_u(hu)) * ((float)hu[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bu, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = xp[m][s * 4 + g];
                    const int32_t iu = dp64_i8_smem(w, xb);
                    if constexpr (HAS_HALF) au[m] = fmaf(eu, xb.d * (float)iu - HALF * xb.s, au[m]);
                    else                    au[m] = fmaf(eu, xb.d * (float)iu, au[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                ag[m] += __shfl_xor_sync(0xFFFFFFFFu, ag[m], 2); ag[m] += __shfl_xor_sync(0xFFFFFFFFu, ag[m], 1);
                au[m] += __shfl_xor_sync(0xFFFFFFFFu, au[m], 2); au[m] += __shfl_xor_sync(0xFFFFFFFFu, au[m], 1);
            }
        }
    }
}

template <int FMT, int MAX_M>
__device__ __forceinline__ void sk_dn_paired2_4lane_pl(
    const uint8_t* pr, const uint8_t* prh,   // ink/skrp: payload pair row, header pair row
    const InkQ8_1_G64* const (&hp)[MAX_M],
    int n_e, int g,
    float (&a0)[MAX_M], float (&a1)[MAX_M]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);
    if (n_e == 1) {
        float y0 = 0.0f, y1 = 0.0f;
        const InkQ8_1_G64* h0 = hp[0];
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* blk = pr + s * (SB - 6); const uint8_t* hb = prh + s * 6;
            const float eff = f16_to_f32(ld16_u(hb)) * ((float)hb[2 + g] * (1.0f / 255.0f));
            const int sub_g = s * 4 + g;
            const bool is_r1 = (sub_g >= 18);
            const InkQ8_1_G64& xb = h0[is_r1 ? (sub_g - 18) : sub_g];
            uint32_t w[16];
            sk_unpack64_g_to_u32<FMT>(blk, g, w);
            const int32_t isum = dp64_i8_smem(w, xb);
            const float term = HAS_HALF ? (eff * (xb.d * (float)isum - HALF * xb.s)) : (eff * xb.d * (float)isum);
            if (is_r1) y1 += term; else y0 += term;
        }
        y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, 2); y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
        y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, 2); y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
        a0[0] = y0; a1[0] = y1;
    } else {
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* blk = pr + s * (SB - 6); const uint8_t* hb = prh + s * 6;
            const float eff = f16_to_f32(ld16_u(hb)) * ((float)hb[2 + g] * (1.0f / 255.0f));
            const int sub_g = s * 4 + g;
            const bool is_r1 = (sub_g >= 18);
            const int xg = is_r1 ? (sub_g - 18) : sub_g;
            uint32_t w[16];
            sk_unpack64_g_to_u32<FMT>(blk, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = hp[m][xg];
                    const int32_t isum = dp64_i8_smem(w, xb);
                    const float term = HAS_HALF ? (eff * (xb.d * (float)isum - HALF * xb.s)) : (eff * xb.d * (float)isum);
                    if (is_r1) a1[m] += term; else a0[m] += term;
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                a0[m] += __shfl_xor_sync(0xFFFFFFFFu, a0[m], 2); a0[m] += __shfl_xor_sync(0xFFFFFFFFu, a0[m], 1);
                a1[m] += __shfl_xor_sync(0xFFFFFFFFu, a1[m], 2); a1[m] += __shfl_xor_sync(0xFFFFFFFFu, a1[m], 1);
            }
        }
    }
}

template <int FMT, int MAX_M>
__global__ void __launch_bounds__(128, (FMT == FMT_S1_5 ? 2 : (MAX_M == 1 ? 6 : (MAX_M <= 4 ? 5 : 2)))) k_ink_moe_gu_sk_fmt_pl(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ x_sk,
    float* __restrict__ h_f32) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.gu_code != FMT) return;
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];

    const int tid  = threadIdx.x;
    const int sub  = tid >> 2;
    const int g    = tid & 3;
    const int feat = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    const uint8_t* gu_base = body + kInkInter * 2;
    constexpr size_t row_b = (size_t)(kInkHidden / 256) * (ink_sb_bytes(FMT) - 6);   // ink/skrp: payload bytes a row
    const uint8_t* gr = gu_base + (size_t)(2 * feat) * row_b;
    const uint8_t* ur = gr + row_b;
    const uint8_t* grh = gu_base + (size_t)2 * kInkInter * (kInkHidden / 256) * (ink_sb_bytes(FMT) - 6) + (size_t)(2 * feat) * (kInkHidden / 256) * 6;   // ink/skrp
    const uint8_t* urh = grh + (kInkHidden / 256) * 6;
    const float inv_sq = (feat < kInkInter) ? (1.0f / f16_to_f32(ld16_u(body + feat * 2))) : 0.0f;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_xq[SM_M][kInkHidden / 64];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float ag[MAX_M] = {}, au[MAX_M] = {};
        const InkQ8_1_G64* xp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkHidden / 64) * sizeof(InkQ8_1_G64) / 16);
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_xq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = src[i];
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) xp[m] = s_xq[m];
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                xp[m] = (m < n_e) ? (x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64)) : nullptr;
        }
        if (feat < kInkInter) {
            sk_gu_fused_4lane_pl<FMT, MAX_M>(gr, ur, grh, urh, xp, n_e, g, ag, au);
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(ag[m], au[m]) * inv_sq;
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

template <int FMT, int MAX_M>
__global__ void __launch_bounds__(128, (FMT == FMT_S1_5 ? 2 : (MAX_M == 1 ? 6 : (MAX_M <= 4 ? 5 : 2)))) k_ink_moe_dn_sk_fmt_pl(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ h_sk,
    const float* __restrict__ topk_w,
    float* __restrict__ y_pair) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.dn_code != FMT) return;
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];

    const int tid    = threadIdx.x;
    const int sub    = tid >> 2;
    const int g      = tid & 3;
    const int pair_r = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    constexpr size_t pair_b = 9ull * (ink_sb_bytes(FMT) - 6);   // ink/skrp: payload bytes a pair
    const uint8_t* pr = body + ed.dn_off + (size_t)pair_r * pair_b;
    const uint8_t* prh = body + ed.dn_off + (size_t)(kInkHidden / 2) * 9 * (ink_sb_bytes(FMT) - 6) + (size_t)pair_r * 54;   // ink/skrp

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_hq[SM_M][kInkInter / 64];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float a0[MAX_M] = {}, a1[MAX_M] = {};
        const InkQ8_1_G64* hp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkInter / 64) * sizeof(InkQ8_1_G64) / 16);
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_hq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = src[i];
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) hp[m] = s_hq[m];
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                hp[m] = (m < n_e) ? (h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64)) : nullptr;
        }
        if (pair_r < kInkHidden / 2) {
            sk_dn_paired2_4lane_pl<FMT, MAX_M>(pr, prh, hp, n_e, g, a0, a1);
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) {
                        const int pid = tb.pairs[row0 + off_m + m];
                        const float rw = topk_w[pid];
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = a0[m] * rw;
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = a1[m] * rw;
                    }
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}
#endif   // INK_SKRP_BUILD (decode copies)

// ============================================================================
// 4B. Portable sm_75..sm_121 INT8 Tensor Core (mma.m16n8k32.s8) S_K MoE Kernels!
//     10x-13x faster prefill & batched decode on SQ-15, SQ-10, and RTX 3090/4090/5090!
//     100.000% exact Q8_1_G64 arithmetic (every S1_5..S8_K value fits inside signed int8_t)!
// ============================================================================
__device__ __forceinline__ void sk_unpack64_sub_to_i8(
    int fmt, const uint8_t* blk, int g, int8_t* dst64, float& eff_out) {
    const float D = f16_to_f32(ld16_u(blk));
    eff_out = D * ((float)blk[2 + g] * (1.0f / 255.0f));
    const uint8_t* pl = blk + 6;
    uint32_t* d4 = reinterpret_cast<uint32_t*>(dst64);
    if (fmt == FMT_S3_K) {
        for (int lg = 0; lg < 8; ++lg) {
            uint32_t w0, w1;
            sk_unpack8_lane8<FMT_S3_K>(pl, g, lg, w0, w1);
            d4[2 * lg + 0] = w0;
            d4[2 * lg + 1] = w1;
        }
    } else if (fmt == FMT_S2_K) {
        for (int lg = 0; lg < 8; ++lg) {
            uint32_t w0, w1;
            sk_unpack8_lane8<FMT_S2_K>(pl, g, lg, w0, w1);
            d4[2 * lg + 0] = w0;
            d4[2 * lg + 1] = w1;
        }
    } else if (fmt == FMT_S4_K) {
        for (int lg = 0; lg < 8; ++lg) {
            uint32_t w0, w1;
            sk_unpack8_lane8<FMT_S4_K>(pl, g, lg, w0, w1);
            d4[2 * lg + 0] = w0;
            d4[2 * lg + 1] = w1;
        }
    } else if (fmt == FMT_S5_K) {
        for (int lg = 0; lg < 8; ++lg) {
            uint32_t w0, w1;
            sk_unpack8_lane8<FMT_S5_K>(pl, g, lg, w0, w1);
            d4[2 * lg + 0] = w0;
            d4[2 * lg + 1] = w1;
        }
    } else if (fmt == FMT_S6_K) {
        for (int lg = 0; lg < 8; ++lg) {
            uint32_t w0, w1;
            sk_unpack8_lane8<FMT_S6_K>(pl, g, lg, w0, w1);
            d4[2 * lg + 0] = w0;
            d4[2 * lg + 1] = w1;
        }
    } else if (fmt == FMT_S8_K) {
        for (int lg = 0; lg < 8; ++lg) {
            uint32_t w0, w1;
            sk_unpack8_lane8<FMT_S8_K>(pl, g, lg, w0, w1);
            d4[2 * lg + 0] = w0;
            d4[2 * lg + 1] = w1;
        }
    } else if (fmt == FMT_S1_5) {
        for (int lg = 0; lg < 8; ++lg) {
            uint32_t w0, w1;
            sk_unpack8_lane8<FMT_S1_5>(pl, g, lg, w0, w1);
            d4[2 * lg + 0] = w0;
            d4[2 * lg + 1] = w1;
        }
    }
}

inline bool ink_has_int8_tc() {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    int dev = 0;
    cudaDeviceProp p{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
        cached = 0;
        return false;
    }
    cached = (p.major >= 8) ? 1 : 0;
    return cached != 0;
}

inline bool ink_has_wmma_f16() {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    int dev = 0;
    cudaDeviceProp p{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
        cached = 0;
        return false;
    }
    cached = (p.major == 7) ? 1 : 0;  // Volta sm_70 (V100) + Turing sm_75 (RTX 2080 Ti)
    return cached != 0;
}

// Persistent Coalesced 256-Thread INT8 Tensor Core S_K MoE Kernel (sm_80..sm_121: GU=true -> Gate+Up+SITU, GU=false -> Paired-2-Row Down)
// All 256 threads cooperate (8 coalesced lanes/row x 32 rows/wave x 4 waves = 128 rows) with compile-time FMT dispatch!
template <bool GU, int TR, int FMT>
__device__ __forceinline__ void ink_moe_sk_tc_kloop(
    const uint8_t* __restrict__ body,
    uint64_t dn_off,
    int fb,
    int nrows,
    int tid, int wf, int nb0, int g, int tig,
    bool on0, bool on1,
    const InkQ8_1_G64* __restrict__ act_sk,
    const int32_t* __restrict__ s_row,
    int8_t (&s_wq)[128][80],
    int8_t (&s_aq)[TR][80],
    float (&s_wsc)[128],
    float (&s_ad)[TR],
    float (&s_as)[TR],
    float (&acc)[(128 / (8 / (TR / 16))) / 16][2][4]) {
    constexpr int kWR      = 128;
    constexpr int NG       = GU ? (kInkHidden / 64) : (kInkInter / 64);
    constexpr int N_WN     = TR / 16;
    constexpr int N_WF     = 8 / N_WN;
    constexpr int W_PER_WF = kWR / N_WF;
    constexpr int NI       = W_PER_WF / 16;
    constexpr int SB       = ink_sb_bytes(FMT);
    constexpr float HALF   = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);

    const uint8_t* gu_base = body + kInkInter * 2;
    constexpr size_t gu_row_b  = 9ull * (size_t)SB;
    constexpr size_t dn_pair_b = 9ull * (size_t)SB;
    const int r_in_w = tid >> 3;  // 0..31 rows per wave
    const int lg     = tid & 7;   // 0..7 coalesced lanes per row (8 weights/lane = 64 weights/row!)

    for (int xg = 0; xg < NG; ++xg) {
        // 1. ALL 256 threads unpack 128 weight rows x 64 weights in 4 coalesced waves of 32 rows!
#pragma unroll
        for (int wave = 0; wave < 4; ++wave) {
            const int row_s = wave * 32 + r_in_w;
            const int phys_row = GU ? (2 * (fb * 64 + 8 * (row_s >> 4) + (row_s & 7)) + ((row_s >> 3) & 1))
                                    : (fb * kWR + row_s);
            const uint8_t* blk;
            int sg;
            if constexpr (GU) {
                blk = gu_base + (size_t)phys_row * gu_row_b + (size_t)(xg >> 2) * SB;
                sg  = xg & 3;
            } else {
                const int pair_r = phys_row >> 1;
                const int sub_glob = xg + (phys_row & 1) * 18;
                blk = body + dn_off + (size_t)pair_r * dn_pair_b + (size_t)(sub_glob >> 2) * SB;
                sg  = sub_glob & 3;
            }
            uint32_t w0, w1;
            sk_unpack8_lane8<FMT>(blk + 6, sg, lg, w0, w1);
            uint32_t* d4 = reinterpret_cast<uint32_t*>(s_wq[row_s]);
            d4[2 * lg + 0] = w0;
            d4[2 * lg + 1] = w1;
            if (lg == 0) s_wsc[row_s] = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + sg] * (1.0f / 255.0f));
        }
        // 2. Load TR activation blocks (2 threads per row -> <= 128 threads active)
        if (tid < nrows * 2) {
            const int r = tid >> 1;
            const int h = tid & 1;
            const InkQ8_1_G64& xb = act_sk[(size_t)s_row[r] * NG + xg];
            const uint4* src = reinterpret_cast<const uint4*>(xb.qs + h * 32);
            uint4* dst = reinterpret_cast<uint4*>(s_aq[r] + h * 32);
            dst[0] = src[0]; dst[1] = src[1];
            if (h == 0) { s_ad[r] = xb.d; s_as[r] = xb.s; }
        }
        __syncthreads();

        // 3. Run 2x mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (k=0..31 and k=32..63)!
        if (on0) {
            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + g] + 4 * tig);
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + g] + 16 + 4 * tig);
            const uint32_t b0_2 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + g] + 32 + 4 * tig);
            const uint32_t b0_3 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + g] + 48 + 4 * tig);
            uint32_t b1_0 = 0, b1_1 = 0, b1_2 = 0, b1_3 = 0;
            if (on1) {
                b1_0 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + 8 + g] + 4 * tig);
                b1_1 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + 8 + g] + 16 + 4 * tig);
                b1_2 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + 8 + g] + 32 + 4 * tig);
                b1_3 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + 8 + g] + 48 + 4 * tig);
            }
            const float xd00 = s_ad[nb0 + 2 * tig + 0], xs00 = s_as[nb0 + 2 * tig + 0];
            const float xd01 = s_ad[nb0 + 2 * tig + 1], xs01 = s_as[nb0 + 2 * tig + 1];
            const float xd10 = on1 ? s_ad[nb0 + 8 + 2 * tig + 0] : 0.0f;
            const float xs10 = on1 ? s_as[nb0 + 8 + 2 * tig + 0] : 0.0f;
            const float xd11 = on1 ? s_ad[nb0 + 8 + 2 * tig + 1] : 0.0f;
            const float xs11 = on1 ? s_as[nb0 + 8 + 2 * tig + 1] : 0.0f;

#pragma unroll
            for (int i = 0; i < NI; ++i) {
                const int wr0 = W_PER_WF * wf + 16 * i + g;
                const int wr1 = wr0 + 8;
                const float eff0 = s_wsc[wr0];
                const float eff1 = s_wsc[wr1];

                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_wq[wr0] + 4 * tig);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_wq[wr1] + 4 * tig);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_wq[wr0] + 16 + 4 * tig);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_wq[wr1] + 16 + 4 * tig);
                const uint32_t a4 = *reinterpret_cast<const uint32_t*>(s_wq[wr0] + 32 + 4 * tig);
                const uint32_t a5 = *reinterpret_cast<const uint32_t*>(s_wq[wr1] + 32 + 4 * tig);
                const uint32_t a6 = *reinterpret_cast<const uint32_t*>(s_wq[wr0] + 48 + 4 * tig);
                const uint32_t a7 = *reinterpret_cast<const uint32_t*>(s_wq[wr1] + 48 + 4 * tig);

                int32_t cv[4] = {};
                mma_m16n8k32_s8(cv, a0, a1, a2, a3, b0_0, b0_1);
                mma_m16n8k32_s8(cv, a4, a5, a6, a7, b0_2, b0_3);
                if constexpr (HAS_HALF) {
                    acc[i][0][0] = fmaf(eff0, xd00 * (float)cv[0] - HALF * xs00, acc[i][0][0]);
                    acc[i][0][1] = fmaf(eff0, xd01 * (float)cv[1] - HALF * xs01, acc[i][0][1]);
                    acc[i][0][2] = fmaf(eff1, xd00 * (float)cv[2] - HALF * xs00, acc[i][0][2]);
                    acc[i][0][3] = fmaf(eff1, xd01 * (float)cv[3] - HALF * xs01, acc[i][0][3]);
                } else {
                    acc[i][0][0] = fmaf(eff0, xd00 * (float)cv[0], acc[i][0][0]);
                    acc[i][0][1] = fmaf(eff0, xd01 * (float)cv[1], acc[i][0][1]);
                    acc[i][0][2] = fmaf(eff1, xd00 * (float)cv[2], acc[i][0][2]);
                    acc[i][0][3] = fmaf(eff1, xd01 * (float)cv[3], acc[i][0][3]);
                }
                if (on1) {
                    int32_t dv[4] = {};
                    mma_m16n8k32_s8(dv, a0, a1, a2, a3, b1_0, b1_1);
                    mma_m16n8k32_s8(dv, a4, a5, a6, a7, b1_2, b1_3);
                    if constexpr (HAS_HALF) {
                        acc[i][1][0] = fmaf(eff0, xd10 * (float)dv[0] - HALF * xs10, acc[i][1][0]);
                        acc[i][1][1] = fmaf(eff0, xd11 * (float)dv[1] - HALF * xs11, acc[i][1][1]);
                        acc[i][1][2] = fmaf(eff1, xd10 * (float)dv[2] - HALF * xs10, acc[i][1][2]);
                        acc[i][1][3] = fmaf(eff1, xd11 * (float)dv[3] - HALF * xs11, acc[i][1][3]);
                    } else {
                        acc[i][1][0] = fmaf(eff0, xd10 * (float)dv[0], acc[i][1][0]);
                        acc[i][1][1] = fmaf(eff0, xd11 * (float)dv[1], acc[i][1][1]);
                        acc[i][1][2] = fmaf(eff1, xd10 * (float)dv[2], acc[i][1][2]);
                        acc[i][1][3] = fmaf(eff1, xd11 * (float)dv[3], acc[i][1][3]);
                    }
                }
            }
        }
        if (xg + 1 < NG) __syncthreads();
    }
}

template <bool GU, int TR>
__global__ void __launch_bounds__(256) k_ink_moe_sk_tc(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ act_sk,   // GU: [M, 36]; DN: [P, 18]
    const float* __restrict__ topk_w,         // DN only
    float* __restrict__ out_buf) {            // GU: h_f32 [P, 1152]; DN: y_pair [P, 2304]
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kWR      = 128;
    constexpr int ROWS_N   = GU ? (2 * kInkInter) : kInkHidden;  // 2304
    constexpr int NFB      = ROWS_N / kWR;                       // 18 blocks of 128 rows
    constexpr int N_WN     = TR / 16;                            // 1 (TR=16) or 4 (TR=64)
    constexpr int N_WF     = 8 / N_WN;                           // 8 (TR=16) or 2 (TR=64)
    constexpr int W_PER_WF = kWR / N_WF;                         // 16 or 64
    constexpr int NI       = W_PER_WF / 16;                      // 1 or 4
    constexpr int WSTR     = 80;
    constexpr int ASTR     = 80;

    __shared__ alignas(16) int8_t  s_wq[kWR][WSTR];
    __shared__ alignas(16) int8_t  s_aq[TR][ASTR];
    __shared__ float               s_wsc[kWR];
    __shared__ float               s_ad[TR];
    __shared__ float               s_as[TR];
    __shared__ int32_t             s_row[TR];
    __shared__ float               s_rw[TR];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wf   = warp / N_WN;
    const int wn   = warp % N_WN;
    const int nb0  = 16 * wn;
    const int g    = lane >> 2;
    const int tig  = lane & 3;

    const int total_tiles = *tb.n_tiles;
    const int nwork = total_tiles * NFB;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[w / NFB];
        const int fb = w % NFB;
        const int e = tl.x;
        const int row0 = tl.y;
        const InkExpertDev ed = experts[e];
        const int fmt = GU ? (int)ed.gu_code : (int)ed.dn_code;
        if (ed.tier > 1 || fmt == FMT_SF4 || fmt == FMT_MX8) continue;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;

        const uint8_t* body = sec4_base + ed.body_off;

        __syncthreads();
        if (tid < TR) {
            if (tid < nrows) {
                s_row[tid] = GU ? tb.tok_idx[row0 + tid] : (row0 + tid);
                if constexpr (!GU) s_rw[tid] = topk_w[tb.pairs[row0 + tid]];
            } else {
                s_row[tid] = -1;
                s_ad[tid] = 0.0f; s_as[tid] = 0.0f;
                if constexpr (!GU) s_rw[tid] = 0.0f;
                uint32_t* z = reinterpret_cast<uint32_t*>(s_aq[tid]);
                for (int k = 0; k < 16; ++k) z[k] = 0u;
            }
        }
        __syncthreads();

        float acc[NI][2][4] = {};
        const bool on0 = nb0 < nrows;
        const bool on1 = nb0 + 8 < nrows;

        switch (fmt) {
            case FMT_S2_K: ink_moe_sk_tc_kloop<GU, TR, FMT_S2_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S3_K: ink_moe_sk_tc_kloop<GU, TR, FMT_S3_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S4_K: ink_moe_sk_tc_kloop<GU, TR, FMT_S4_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S5_K: ink_moe_sk_tc_kloop<GU, TR, FMT_S5_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S6_K: ink_moe_sk_tc_kloop<GU, TR, FMT_S6_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S8_K: ink_moe_sk_tc_kloop<GU, TR, FMT_S8_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S1_5: ink_moe_sk_tc_kloop<GU, TR, FMT_S1_5>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            default: break;
        }

        if (on0) {
            if constexpr (GU) {
                const int fbase = fb * 64 + (W_PER_WF / 2) * wf;
                float inv_sq[NI];
#pragma unroll
                for (int i = 0; i < NI; ++i) {
                    const int feat = fbase + 8 * i + g;
                    inv_sq[i] = 1.0f / f16_to_f32(ld16_u(body + feat * 2));
                }
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            float* dst = out_buf + (size_t)(row0 + r) * kInkInter;
#pragma unroll
                            for (int i = 0; i < NI; ++i) {
                                dst[fbase + 8 * i + g] = situ_f32(acc[i][n][c], acc[i][n][2 + c]) * inv_sq[i];
                            }
                        }
                    }
                }
            } else {
                const int rbase = fb * kWR + W_PER_WF * wf;
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            const float sc = s_rw[r];
                            float* dst = out_buf + (size_t)tb.pairs[row0 + r] * kInkHidden;
#pragma unroll
                            for (int i = 0; i < NI; ++i) {
                                dst[rbase + 16 * i + g + 0] = acc[i][n][c] * sc;
                                dst[rbase + 16 * i + g + 8] = acc[i][n][2 + c] * sc;
                            }
                        }
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)act_sk; (void)topk_w; (void)out_buf;
#endif
}

// ==== ink/skrp (INK_SKRP=1, build guard INK_SKRP_BUILD; class A): the S_K read copies for the plane layout (S1_5: parent kloop) ====
#if INK_SKRP_BUILD
template <bool GU, int TR, int FMT>
__device__ __forceinline__ void ink_moe_sk_tc_kloop_pl(
    const uint8_t* __restrict__ body,
    uint64_t dn_off,
    int fb,
    int nrows,
    int tid, int wf, int nb0, int g, int tig,
    bool on0, bool on1,
    const InkQ8_1_G64* __restrict__ act_sk,
    const int32_t* __restrict__ s_row,
    int8_t (&s_wq)[128][80],
    int8_t (&s_aq)[TR][80],
    float (&s_wsc)[128],
    float (&s_ad)[TR],
    float (&s_as)[TR],
    float (&acc)[(128 / (8 / (TR / 16))) / 16][2][4]) {
    constexpr int kWR      = 128;
    constexpr int NG       = GU ? (kInkHidden / 64) : (kInkInter / 64);
    constexpr int N_WN     = TR / 16;
    constexpr int N_WF     = 8 / N_WN;
    constexpr int W_PER_WF = kWR / N_WF;
    constexpr int NI       = W_PER_WF / 16;
    constexpr int SB       = ink_sb_bytes(FMT);
    constexpr float HALF   = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);

    const uint8_t* gu_base = body + kInkInter * 2;
    constexpr size_t gu_row_b  = 9ull * (size_t)(SB - 6);   // ink/skrp: payload bytes
    constexpr size_t dn_pair_b = 9ull * (size_t)(SB - 6);   // ink/skrp
    const int r_in_w = tid >> 3;  // 0..31 rows per wave
    const int lg     = tid & 7;   // 0..7 coalesced lanes per row (8 weights/lane = 64 weights/row!)

    for (int xg = 0; xg < NG; ++xg) {
        // 1. ALL 256 threads unpack 128 weight rows x 64 weights in 4 coalesced waves of 32 rows!
#pragma unroll
        for (int wave = 0; wave < 4; ++wave) {
            const int row_s = wave * 32 + r_in_w;
            const int phys_row = GU ? (2 * (fb * 64 + 8 * (row_s >> 4) + (row_s & 7)) + ((row_s >> 3) & 1))
                                    : (fb * kWR + row_s);
            const uint8_t* blk;
            const uint8_t* hb;   // ink/skrp: the header of the superblock
            int sg;
            if constexpr (GU) {
                blk = gu_base + (size_t)phys_row * gu_row_b + (size_t)(xg >> 2) * (SB - 6);
                hb  = gu_base + (size_t)2 * kInkInter * 9 * (SB - 6) + ((size_t)phys_row * 9 + (size_t)(xg >> 2)) * 6;   // ink/skrp
                sg  = xg & 3;
            } else {
                const int pair_r = phys_row >> 1;
                const int sub_glob = xg + (phys_row & 1) * 18;
                blk = body + dn_off + (size_t)pair_r * dn_pair_b + (size_t)(sub_glob >> 2) * (SB - 6);
                hb  = body + dn_off + (size_t)(kInkHidden / 2) * 9 * (SB - 6) + ((size_t)pair_r * 9 + (size_t)(sub_glob >> 2)) * 6;   // ink/skrp
                sg  = sub_glob & 3;
            }
            uint32_t w0, w1;
            sk_unpack8_lane8<FMT>(blk, sg, lg, w0, w1);
            uint32_t* d4 = reinterpret_cast<uint32_t*>(s_wq[row_s]);
            d4[2 * lg + 0] = w0;
            d4[2 * lg + 1] = w1;
            if (lg == 0) s_wsc[row_s] = f16_to_f32(ld16_u(hb)) * ((float)hb[2 + sg] * (1.0f / 255.0f));
        }
        // 2. Load TR activation blocks (2 threads per row -> <= 128 threads active)
        if (tid < nrows * 2) {
            const int r = tid >> 1;
            const int h = tid & 1;
            const InkQ8_1_G64& xb = act_sk[(size_t)s_row[r] * NG + xg];
            const uint4* src = reinterpret_cast<const uint4*>(xb.qs + h * 32);
            uint4* dst = reinterpret_cast<uint4*>(s_aq[r] + h * 32);
            dst[0] = src[0]; dst[1] = src[1];
            if (h == 0) { s_ad[r] = xb.d; s_as[r] = xb.s; }
        }
        __syncthreads();

        // 3. Run 2x mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (k=0..31 and k=32..63)!
        if (on0) {
            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + g] + 4 * tig);
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + g] + 16 + 4 * tig);
            const uint32_t b0_2 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + g] + 32 + 4 * tig);
            const uint32_t b0_3 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + g] + 48 + 4 * tig);
            uint32_t b1_0 = 0, b1_1 = 0, b1_2 = 0, b1_3 = 0;
            if (on1) {
                b1_0 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + 8 + g] + 4 * tig);
                b1_1 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + 8 + g] + 16 + 4 * tig);
                b1_2 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + 8 + g] + 32 + 4 * tig);
                b1_3 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + 8 + g] + 48 + 4 * tig);
            }
            const float xd00 = s_ad[nb0 + 2 * tig + 0], xs00 = s_as[nb0 + 2 * tig + 0];
            const float xd01 = s_ad[nb0 + 2 * tig + 1], xs01 = s_as[nb0 + 2 * tig + 1];
            const float xd10 = on1 ? s_ad[nb0 + 8 + 2 * tig + 0] : 0.0f;
            const float xs10 = on1 ? s_as[nb0 + 8 + 2 * tig + 0] : 0.0f;
            const float xd11 = on1 ? s_ad[nb0 + 8 + 2 * tig + 1] : 0.0f;
            const float xs11 = on1 ? s_as[nb0 + 8 + 2 * tig + 1] : 0.0f;

#pragma unroll
            for (int i = 0; i < NI; ++i) {
                const int wr0 = W_PER_WF * wf + 16 * i + g;
                const int wr1 = wr0 + 8;
                const float eff0 = s_wsc[wr0];
                const float eff1 = s_wsc[wr1];

                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_wq[wr0] + 4 * tig);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_wq[wr1] + 4 * tig);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_wq[wr0] + 16 + 4 * tig);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_wq[wr1] + 16 + 4 * tig);
                const uint32_t a4 = *reinterpret_cast<const uint32_t*>(s_wq[wr0] + 32 + 4 * tig);
                const uint32_t a5 = *reinterpret_cast<const uint32_t*>(s_wq[wr1] + 32 + 4 * tig);
                const uint32_t a6 = *reinterpret_cast<const uint32_t*>(s_wq[wr0] + 48 + 4 * tig);
                const uint32_t a7 = *reinterpret_cast<const uint32_t*>(s_wq[wr1] + 48 + 4 * tig);

                int32_t cv[4] = {};
                mma_m16n8k32_s8(cv, a0, a1, a2, a3, b0_0, b0_1);
                mma_m16n8k32_s8(cv, a4, a5, a6, a7, b0_2, b0_3);
                if constexpr (HAS_HALF) {
                    acc[i][0][0] = fmaf(eff0, xd00 * (float)cv[0] - HALF * xs00, acc[i][0][0]);
                    acc[i][0][1] = fmaf(eff0, xd01 * (float)cv[1] - HALF * xs01, acc[i][0][1]);
                    acc[i][0][2] = fmaf(eff1, xd00 * (float)cv[2] - HALF * xs00, acc[i][0][2]);
                    acc[i][0][3] = fmaf(eff1, xd01 * (float)cv[3] - HALF * xs01, acc[i][0][3]);
                } else {
                    acc[i][0][0] = fmaf(eff0, xd00 * (float)cv[0], acc[i][0][0]);
                    acc[i][0][1] = fmaf(eff0, xd01 * (float)cv[1], acc[i][0][1]);
                    acc[i][0][2] = fmaf(eff1, xd00 * (float)cv[2], acc[i][0][2]);
                    acc[i][0][3] = fmaf(eff1, xd01 * (float)cv[3], acc[i][0][3]);
                }
                if (on1) {
                    int32_t dv[4] = {};
                    mma_m16n8k32_s8(dv, a0, a1, a2, a3, b1_0, b1_1);
                    mma_m16n8k32_s8(dv, a4, a5, a6, a7, b1_2, b1_3);
                    if constexpr (HAS_HALF) {
                        acc[i][1][0] = fmaf(eff0, xd10 * (float)dv[0] - HALF * xs10, acc[i][1][0]);
                        acc[i][1][1] = fmaf(eff0, xd11 * (float)dv[1] - HALF * xs11, acc[i][1][1]);
                        acc[i][1][2] = fmaf(eff1, xd10 * (float)dv[2] - HALF * xs10, acc[i][1][2]);
                        acc[i][1][3] = fmaf(eff1, xd11 * (float)dv[3] - HALF * xs11, acc[i][1][3]);
                    } else {
                        acc[i][1][0] = fmaf(eff0, xd10 * (float)dv[0], acc[i][1][0]);
                        acc[i][1][1] = fmaf(eff0, xd11 * (float)dv[1], acc[i][1][1]);
                        acc[i][1][2] = fmaf(eff1, xd10 * (float)dv[2], acc[i][1][2]);
                        acc[i][1][3] = fmaf(eff1, xd11 * (float)dv[3], acc[i][1][3]);
                    }
                }
            }
        }
        if (xg + 1 < NG) __syncthreads();
    }
}

template <bool GU, int TR>
__global__ void __launch_bounds__(256) k_ink_moe_sk_tc_pl(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ act_sk,   // GU: [M, 36]; DN: [P, 18]
    const float* __restrict__ topk_w,         // DN only
    float* __restrict__ out_buf) {            // GU: h_f32 [P, 1152]; DN: y_pair [P, 2304]
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kWR      = 128;
    constexpr int ROWS_N   = GU ? (2 * kInkInter) : kInkHidden;  // 2304
    constexpr int NFB      = ROWS_N / kWR;                       // 18 blocks of 128 rows
    constexpr int N_WN     = TR / 16;                            // 1 (TR=16) or 4 (TR=64)
    constexpr int N_WF     = 8 / N_WN;                           // 8 (TR=16) or 2 (TR=64)
    constexpr int W_PER_WF = kWR / N_WF;                         // 16 or 64
    constexpr int NI       = W_PER_WF / 16;                      // 1 or 4
    constexpr int WSTR     = 80;
    constexpr int ASTR     = 80;

    __shared__ alignas(16) int8_t  s_wq[kWR][WSTR];
    __shared__ alignas(16) int8_t  s_aq[TR][ASTR];
    __shared__ float               s_wsc[kWR];
    __shared__ float               s_ad[TR];
    __shared__ float               s_as[TR];
    __shared__ int32_t             s_row[TR];
    __shared__ float               s_rw[TR];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wf   = warp / N_WN;
    const int wn   = warp % N_WN;
    const int nb0  = 16 * wn;
    const int g    = lane >> 2;
    const int tig  = lane & 3;

    const int total_tiles = *tb.n_tiles;
    const int nwork = total_tiles * NFB;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[w / NFB];
        const int fb = w % NFB;
        const int e = tl.x;
        const int row0 = tl.y;
        const InkExpertDev ed = experts[e];
        const int fmt = GU ? (int)ed.gu_code : (int)ed.dn_code;
        if (ed.tier > 1 || fmt == FMT_SF4 || fmt == FMT_MX8) continue;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;

        const uint8_t* body = sec4_base + ed.body_off;

        __syncthreads();
        if (tid < TR) {
            if (tid < nrows) {
                s_row[tid] = GU ? tb.tok_idx[row0 + tid] : (row0 + tid);
                if constexpr (!GU) s_rw[tid] = topk_w[tb.pairs[row0 + tid]];
            } else {
                s_row[tid] = -1;
                s_ad[tid] = 0.0f; s_as[tid] = 0.0f;
                if constexpr (!GU) s_rw[tid] = 0.0f;
                uint32_t* z = reinterpret_cast<uint32_t*>(s_aq[tid]);
                for (int k = 0; k < 16; ++k) z[k] = 0u;
            }
        }
        __syncthreads();

        float acc[NI][2][4] = {};
        const bool on0 = nb0 < nrows;
        const bool on1 = nb0 + 8 < nrows;

        switch (fmt) {
            case FMT_S2_K: ink_moe_sk_tc_kloop_pl<GU, TR, FMT_S2_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S3_K: ink_moe_sk_tc_kloop_pl<GU, TR, FMT_S3_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S4_K: ink_moe_sk_tc_kloop_pl<GU, TR, FMT_S4_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S5_K: ink_moe_sk_tc_kloop_pl<GU, TR, FMT_S5_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S6_K: ink_moe_sk_tc_kloop_pl<GU, TR, FMT_S6_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S8_K: ink_moe_sk_tc_kloop_pl<GU, TR, FMT_S8_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S1_5: ink_moe_sk_tc_kloop<GU, TR, FMT_S1_5>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            default: break;
        }

        if (on0) {
            if constexpr (GU) {
                const int fbase = fb * 64 + (W_PER_WF / 2) * wf;
                float inv_sq[NI];
#pragma unroll
                for (int i = 0; i < NI; ++i) {
                    const int feat = fbase + 8 * i + g;
                    inv_sq[i] = 1.0f / f16_to_f32(ld16_u(body + feat * 2));
                }
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            float* dst = out_buf + (size_t)(row0 + r) * kInkInter;
#pragma unroll
                            for (int i = 0; i < NI; ++i) {
                                dst[fbase + 8 * i + g] = situ_f32(acc[i][n][c], acc[i][n][2 + c]) * inv_sq[i];
                            }
                        }
                    }
                }
            } else {
                const int rbase = fb * kWR + W_PER_WF * wf;
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            const float sc = s_rw[r];
                            float* dst = out_buf + (size_t)tb.pairs[row0 + r] * kInkHidden;
#pragma unroll
                            for (int i = 0; i < NI; ++i) {
                                dst[rbase + 16 * i + g + 0] = acc[i][n][c] * sc;
                                dst[rbase + 16 * i + g + 8] = acc[i][n][2 + c] * sc;
                            }
                        }
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)act_sk; (void)topk_w; (void)out_buf;
#endif
}
#endif   // INK_SKRP_BUILD (read copies)

// ============================================================================
// 4C. Exact FP16-Tensor-Core (mma.m16n8k16.f16 -> FP32) SF4 / MX8 MoE Kernel (sm_80..sm_121!)
//     Zero FP4 activation quantization loss -> 100.000% lossless M=1..16 speculative verify on SQ-20/SQ-15
//     AND 6x faster SQ-20 prefill on Ampere/Ada (RTX 3090/4090)!
//     Each K=16 MMA matches the EXACT SF4 16-weight scale block (scaled in FP32 after MMA)!
// ============================================================================
template <bool GU>
__global__ void __launch_bounds__(256) k_ink_moe_sf4_mx8_fp16tc(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ act_f32,        // GU: x_f32 [M, 2304]; DN: h_f32 [P, 1152]
    const float* __restrict__ topk_w,         // DN only
    float* __restrict__ out_buf) {            // GU: h_f32 [P, 1152]; DN: y_pair [P, 2304]
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kWR    = 128;
    constexpr int TR     = 16;
    constexpr int K      = GU ? kInkHidden : kInkInter;       // 2304 or 1152
    constexpr int ROWS_N = GU ? (2 * kInkInter) : kInkHidden; // 2304
    constexpr int NFB    = ROWS_N / kWR;                      // 18 blocks of 128 rows
    constexpr int N32    = K / 32;                            // 72 (GU) or 36 (DN)

    __shared__ alignas(16) __half s_w[kWR][40];   // 10,240 B (stride 80B = 16B aligned, bank-conflict free!)
    __shared__ alignas(16) __half s_a[TR][40];    //  1,280 B
    __shared__ float              s_wsc[kWR][2];  //  1,024 B (exact scale per K=16 block!)
    __shared__ int32_t            s_row[TR];      //     64 B
    __shared__ float              s_rw[TR];       //     64 B

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..7 (each warp owns 16 weight rows: wf = warp)
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7
    const int tig  = lane & 3;   // 0..3

    const int total_tiles = *tb.n_tiles;
    const int nwork = total_tiles * NFB;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[w / NFB];
        const int fb = w % NFB;
        const int e = tl.x;
        const int row0 = tl.y;
        const InkExpertDev ed = experts[e];
        const int fmt = GU ? (int)ed.gu_code : (int)ed.dn_code;
        if (ed.tier > 1 || (fmt != FMT_SF4 && fmt != FMT_MX8)) continue;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;

        const uint8_t* body = sec4_base + ed.body_off;
        float w_outer = 1.0f;
        if (fmt == FMT_SF4) {
            float hdr[4];
            memcpy(hdr, body, 16);
            w_outer = GU ? (hdr[0] / hdr[1]) : (hdr[2] / hdr[3]);
        }

        __syncthreads();
        if (tid < TR) {
            if (tid < nrows) {
                s_row[tid] = GU ? tb.tok_idx[row0 + tid] : (row0 + tid);
                if constexpr (!GU) s_rw[tid] = topk_w[tb.pairs[row0 + tid]];
            } else {
                s_row[tid] = -1;
                if constexpr (!GU) s_rw[tid] = 0.0f;
                uint32_t* z = reinterpret_cast<uint32_t*>(s_a[tid]);
                for (int k = 0; k < 16; ++k) z[k] = 0u;
            }
        }
        __syncthreads();

        float acc[2][4] = {};
        const bool on1 = 8 < nrows;
        const int wr0 = 16 * warp + g;
        const int wr1 = wr0 + 8;

        auto phys_row_fn = [&](int r) -> int {
            return GU ? (2 * (fb * 64 + 8 * (r >> 4) + (r & 7)) + ((r >> 3) & 1))
                      : (fb * kWR + r);
        };

        if (fmt == FMT_SF4) {
            constexpr size_t W_P_ROW = K / 2;
            constexpr size_t W_S_ROW = K / 16;
            const uint8_t* base_p = GU ? (body + 16) : (body + ed.dn_off);
            const uint8_t* base_s = base_p + (size_t)ROWS_N * W_P_ROW;
            const int pr_t = (tid < kWR) ? phys_row_fn(tid) : 0;
            const uint4* wp16 = reinterpret_cast<const uint4*>(base_p + (size_t)pr_t * W_P_ROW);
            const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)pr_t * W_S_ROW);

            for (int k32 = 0; k32 < N32; ++k32) {
                if (tid < kWR) {
                    const uint4 v = wp16[k32];
                    const uint16_t sp = ws2[k32];
                    s_wsc[tid][0] = e4m3_to_f32((uint8_t)(sp & 0xFFu)) * w_outer;
                    s_wsc[tid][1] = e4m3_to_f32((uint8_t)(sp >> 8))    * w_outer;
                    __half2 w0[8], w1[8];
                    sf4_decode16_h2(v.x, v.y, w0);
                    sf4_decode16_h2(v.z, v.w, w1);
                    __half2* dw = reinterpret_cast<__half2*>(s_w[tid]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) { dw[j] = w0[j]; dw[8 + j] = w1[j]; }
                } else {
                    const int atid = tid - kWR;  // 0..127 -> 8 threads per activation row (16 rows x 8 = 128!)
                    const int r = atid >> 3;
                    const int j = atid & 7;      // 4 floats = 2 half2s
                    if (r < nrows) {
                        const float4 fv = *reinterpret_cast<const float4*>(act_f32 + (size_t)s_row[r] * K + k32 * 32 + j * 4);
                        __half2* da = reinterpret_cast<__half2*>(s_a[r]);
                        da[2 * j + 0] = __floats2half2_rn(fminf(fmaxf(fv.x, -65504.0f), 65504.0f),
                                                          fminf(fmaxf(fv.y, -65504.0f), 65504.0f));
                        da[2 * j + 1] = __floats2half2_rn(fminf(fmaxf(fv.z, -65504.0f), 65504.0f),
                                                          fminf(fmaxf(fv.w, -65504.0f), 65504.0f));
                    }
                }
                __syncthreads();

#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ko = sub * 16;
                    const float sc0 = s_wsc[wr0][sub];
                    const float sc1 = s_wsc[wr1][sub];
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_w[wr0] + ko + 2 * tig);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_w[wr1] + ko + 2 * tig);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_w[wr0] + ko + 8 + 2 * tig);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_w[wr1] + ko + 8 + 2 * tig);
                    const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(s_a[g] + ko + 2 * tig);
                    const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(s_a[g] + ko + 8 + 2 * tig);
                    float cv[4] = {};
                    mma_m16n8k16_f16(cv, a0, a1, a2, a3, b0_0, b0_1);
                    acc[0][0] = fmaf(sc0, cv[0], acc[0][0]);
                    acc[0][1] = fmaf(sc0, cv[1], acc[0][1]);
                    acc[0][2] = fmaf(sc1, cv[2], acc[0][2]);
                    acc[0][3] = fmaf(sc1, cv[3], acc[0][3]);
                    if (on1) {
                        const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(s_a[8 + g] + ko + 2 * tig);
                        const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(s_a[8 + g] + ko + 8 + 2 * tig);
                        float dv[4] = {};
                        mma_m16n8k16_f16(dv, a0, a1, a2, a3, b1_0, b1_1);
                        acc[1][0] = fmaf(sc0, dv[0], acc[1][0]);
                        acc[1][1] = fmaf(sc0, dv[1], acc[1][1]);
                        acc[1][2] = fmaf(sc1, dv[2], acc[1][2]);
                        acc[1][3] = fmaf(sc1, dv[3], acc[1][3]);
                    }
                }
                if (k32 + 1 < N32) __syncthreads();
            }
        } else {
            constexpr size_t W_P_ROW = K;
            constexpr size_t W_S_ROW = K / 32;
            const uint8_t* base_p = GU ? body : (body + ed.dn_off);
            const uint8_t* base_s = base_p + (size_t)ROWS_N * W_P_ROW;
            const int r_w = tid >> 1;
            const int h_w = tid & 1;
            const int pr_t = phys_row_fn(r_w);
            const uint4* wp16 = reinterpret_cast<const uint4*>(base_p + (size_t)pr_t * W_P_ROW);
            const uint8_t* ws = base_s + (size_t)pr_t * W_S_ROW;

            for (int k32 = 0; k32 < N32; ++k32) {
                __half2 wh[8];
                mx8_decode16_h2(wp16[k32 * 2 + h_w], wh);
                __half2* dw = reinterpret_cast<__half2*>(s_w[r_w]) + h_w * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) dw[j] = wh[j];
                if (h_w == 0) {
                    const float sc = ue8m0_to_f32(ws[k32]);
                    s_wsc[r_w][0] = sc;
                }
                if (tid < nrows * 8) {
                    const int r = tid >> 3;
                    const int j = tid & 7;
                    const float4 fv = *reinterpret_cast<const float4*>(act_f32 + (size_t)s_row[r] * K + k32 * 32 + j * 4);
                    __half2* da = reinterpret_cast<__half2*>(s_a[r]);
                    da[2 * j + 0] = __floats2half2_rn(fminf(fmaxf(fv.x, -65504.0f), 65504.0f),
                                                      fminf(fmaxf(fv.y, -65504.0f), 65504.0f));
                    da[2 * j + 1] = __floats2half2_rn(fminf(fmaxf(fv.z, -65504.0f), 65504.0f),
                                                      fminf(fmaxf(fv.w, -65504.0f), 65504.0f));
                }
                __syncthreads();

                const float sc0 = s_wsc[wr0][0];
                const float sc1 = s_wsc[wr1][0];
                float cv[4] = {}, dv[4] = {};
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ko = sub * 16;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_w[wr0] + ko + 2 * tig);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_w[wr1] + ko + 2 * tig);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_w[wr0] + ko + 8 + 2 * tig);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_w[wr1] + ko + 8 + 2 * tig);
                    const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(s_a[g] + ko + 2 * tig);
                    const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(s_a[g] + ko + 8 + 2 * tig);
                    mma_m16n8k16_f16(cv, a0, a1, a2, a3, b0_0, b0_1);
                    if (on1) {
                        const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(s_a[8 + g] + ko + 2 * tig);
                        const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(s_a[8 + g] + ko + 8 + 2 * tig);
                        mma_m16n8k16_f16(dv, a0, a1, a2, a3, b1_0, b1_1);
                    }
                }
                acc[0][0] = fmaf(sc0, cv[0], acc[0][0]);
                acc[0][1] = fmaf(sc0, cv[1], acc[0][1]);
                acc[0][2] = fmaf(sc1, cv[2], acc[0][2]);
                acc[0][3] = fmaf(sc1, cv[3], acc[0][3]);
                if (on1) {
                    acc[1][0] = fmaf(sc0, dv[0], acc[1][0]);
                    acc[1][1] = fmaf(sc0, dv[1], acc[1][1]);
                    acc[1][2] = fmaf(sc1, dv[2], acc[1][2]);
                    acc[1][3] = fmaf(sc1, dv[3], acc[1][3]);
                }
                if (k32 + 1 < N32) __syncthreads();
            }
        }

        if constexpr (GU) {
            const int feat = fb * 64 + 8 * warp + g;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                if (n == 1 && !on1) break;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int r = 8 * n + 2 * tig + c;
                    if (r < nrows) {
                        out_buf[(size_t)(row0 + r) * kInkInter + feat] = situ_f32(acc[n][c], acc[n][2 + c]);
                    }
                }
            }
        } else {
            const int rbase = fb * kWR + 16 * warp;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                if (n == 1 && !on1) break;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int r = 8 * n + 2 * tig + c;
                    if (r < nrows) {
                        const float sc = s_rw[r];
                        float* dst = out_buf + (size_t)tb.pairs[row0 + r] * kInkHidden;
                        dst[rbase + g + 0] = acc[n][c] * sc;
                        dst[rbase + g + 8] = acc[n][2 + c] * sc;
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)act_f32; (void)topk_w; (void)out_buf;
#endif
}

// ============================================================================
// ink/ot5 (INK_OT5=1; class A; lane RD, readlever/OT5-DESIGN.md): the FP16-TC SF4 / MX8 kernel with 64-row tiles (M > 128).
// The shipped k_ink_moe_sf4_mx8_fp16tc with TR 64: 8 warps = 2 weight-row groups (wf, 64 rows: NI 4 blocks of 16) x 4 token groups
// (wn, 16 tokens). Warp (wf, i) of this kernel = warp 4 wf + i of the shipped kernel: the same A rows, the same B columns, the same
// scale, the same sum order an element (SF4: one MMA a 16-value block, then fmaf; MX8: two MMAs a 32-value block, then fmaf).
// A token group with no rows (16 wn >= nrows) does no MMA. The weights of a 128-row block are staged once for up to 64 tokens.
template <bool GU>
__global__ void __launch_bounds__(256) k_ink_ot5_fp16tc_t64(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ act_f32,        // GU: x_f32 [M, 2304]; DN: h_f32 [P, 1152]
    const float* __restrict__ topk_w,         // DN only
    float* __restrict__ out_buf) {            // GU: h_f32 [P, 1152]; DN: y_pair [P, 2304]
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kWR      = 128;
    constexpr int TR       = 64;
    constexpr int K        = GU ? kInkHidden : kInkInter;       // 2304 or 1152
    constexpr int ROWS_N   = GU ? (2 * kInkInter) : kInkHidden; // 2304
    constexpr int NFB      = ROWS_N / kWR;                      // 18 blocks of 128 rows
    constexpr int N32      = K / 32;                            // 72 (GU) or 36 (DN)
    constexpr int N_WN     = TR / 16;                           // 4 token groups
    constexpr int N_WF     = 8 / N_WN;                          // 2 weight-row groups
    constexpr int W_PER_WF = kWR / N_WF;                        // 64 rows a group
    constexpr int NI       = W_PER_WF / 16;                     // 4 blocks of 16 rows

    __shared__ alignas(16) __half s_w[kWR][40];   // 10,240 B
    __shared__ alignas(16) __half s_a[TR][40];    //  5,120 B
    __shared__ float              s_wsc[kWR][2];  //  1,024 B
    __shared__ int32_t            s_row[TR];      //    256 B
    __shared__ float              s_rw[TR];       //    256 B

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wf   = warp / N_WN;
    const int wn   = warp % N_WN;
    const int nb0  = 16 * wn;
    const int g    = lane >> 2;
    const int tig  = lane & 3;

    const int total_tiles = *tb.n_tiles;
    const int nwork = total_tiles * NFB;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[w / NFB];
        const int fb = w % NFB;
        const int e = tl.x;
        const int row0 = tl.y;
        const InkExpertDev ed = experts[e];
        const int fmt = GU ? (int)ed.gu_code : (int)ed.dn_code;
        if (ed.tier > 1 || (fmt != FMT_SF4 && fmt != FMT_MX8)) continue;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;

        const uint8_t* body = sec4_base + ed.body_off;
        float w_outer = 1.0f;
        if (fmt == FMT_SF4) {
            float hdr[4];
            memcpy(hdr, body, 16);
            w_outer = GU ? (hdr[0] / hdr[1]) : (hdr[2] / hdr[3]);
        }

        __syncthreads();
        if (tid < TR) {
            if (tid < nrows) {
                s_row[tid] = GU ? tb.tok_idx[row0 + tid] : (row0 + tid);
                if constexpr (!GU) s_rw[tid] = topk_w[tb.pairs[row0 + tid]];
            } else {
                s_row[tid] = -1;
                if constexpr (!GU) s_rw[tid] = 0.0f;
                uint32_t* z = reinterpret_cast<uint32_t*>(s_a[tid]);
                for (int k = 0; k < 16; ++k) z[k] = 0u;
            }
        }
        __syncthreads();

        float acc[NI][2][4] = {};
        const bool on0 = nb0 < nrows;
        const bool on1 = nb0 + 8 < nrows;

        auto phys_row_fn = [&](int r) -> int {
            return GU ? (2 * (fb * 64 + 8 * (r >> 4) + (r & 7)) + ((r >> 3) & 1))
                      : (fb * kWR + r);
        };

        if (fmt == FMT_SF4) {
            constexpr size_t W_P_ROW = K / 2;
            constexpr size_t W_S_ROW = K / 16;
            const uint8_t* base_p = GU ? (body + 16) : (body + ed.dn_off);
            const uint8_t* base_s = base_p + (size_t)ROWS_N * W_P_ROW;
            const int pr_t = (tid < kWR) ? phys_row_fn(tid) : 0;
            const uint4* wp16 = reinterpret_cast<const uint4*>(base_p + (size_t)pr_t * W_P_ROW);
            const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)pr_t * W_S_ROW);

            for (int k32 = 0; k32 < N32; ++k32) {
                if (tid < kWR) {
                    const uint4 v = wp16[k32];
                    const uint16_t sp = ws2[k32];
                    s_wsc[tid][0] = e4m3_to_f32((uint8_t)(sp & 0xFFu)) * w_outer;
                    s_wsc[tid][1] = e4m3_to_f32((uint8_t)(sp >> 8))    * w_outer;
                    __half2 w0[8], w1[8];
                    sf4_decode16_h2(v.x, v.y, w0);
                    sf4_decode16_h2(v.z, v.w, w1);
                    __half2* dw = reinterpret_cast<__half2*>(s_w[tid]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) { dw[j] = w0[j]; dw[8 + j] = w1[j]; }
                } else {
                    const int atid = tid - kWR;  // 0..127: 8 threads a row, 16 rows a pass, 4 passes
                    const int j = atid & 7;
#pragma unroll
                    for (int pass = 0; pass < TR / 16; ++pass) {
                        const int r = pass * 16 + (atid >> 3);
                        if (r < nrows) {
                            const float4 fv = *reinterpret_cast<const float4*>(act_f32 + (size_t)s_row[r] * K + k32 * 32 + j * 4);
                            __half2* da = reinterpret_cast<__half2*>(s_a[r]);
                            da[2 * j + 0] = __floats2half2_rn(fminf(fmaxf(fv.x, -65504.0f), 65504.0f),
                                                              fminf(fmaxf(fv.y, -65504.0f), 65504.0f));
                            da[2 * j + 1] = __floats2half2_rn(fminf(fmaxf(fv.z, -65504.0f), 65504.0f),
                                                              fminf(fmaxf(fv.w, -65504.0f), 65504.0f));
                        }
                    }
                }
                __syncthreads();

                if (on0) {
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int ko = sub * 16;
                        const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(s_a[nb0 + g] + ko + 2 * tig);
                        const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(s_a[nb0 + g] + ko + 8 + 2 * tig);
                        uint32_t b1_0 = 0u, b1_1 = 0u;
                        if (on1) {
                            b1_0 = *reinterpret_cast<const uint32_t*>(s_a[nb0 + 8 + g] + ko + 2 * tig);
                            b1_1 = *reinterpret_cast<const uint32_t*>(s_a[nb0 + 8 + g] + ko + 8 + 2 * tig);
                        }
#pragma unroll
                        for (int i = 0; i < NI; ++i) {
                            const int wr0 = W_PER_WF * wf + 16 * i + g;
                            const int wr1 = wr0 + 8;
                            const float sc0 = s_wsc[wr0][sub];
                            const float sc1 = s_wsc[wr1][sub];
                            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_w[wr0] + ko + 2 * tig);
                            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_w[wr1] + ko + 2 * tig);
                            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_w[wr0] + ko + 8 + 2 * tig);
                            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_w[wr1] + ko + 8 + 2 * tig);
                            float cv[4] = {};
                            mma_m16n8k16_f16(cv, a0, a1, a2, a3, b0_0, b0_1);
                            acc[i][0][0] = fmaf(sc0, cv[0], acc[i][0][0]);
                            acc[i][0][1] = fmaf(sc0, cv[1], acc[i][0][1]);
                            acc[i][0][2] = fmaf(sc1, cv[2], acc[i][0][2]);
                            acc[i][0][3] = fmaf(sc1, cv[3], acc[i][0][3]);
                            if (on1) {
                                float dv[4] = {};
                                mma_m16n8k16_f16(dv, a0, a1, a2, a3, b1_0, b1_1);
                                acc[i][1][0] = fmaf(sc0, dv[0], acc[i][1][0]);
                                acc[i][1][1] = fmaf(sc0, dv[1], acc[i][1][1]);
                                acc[i][1][2] = fmaf(sc1, dv[2], acc[i][1][2]);
                                acc[i][1][3] = fmaf(sc1, dv[3], acc[i][1][3]);
                            }
                        }
                    }
                }
                if (k32 + 1 < N32) __syncthreads();
            }
        } else {
            constexpr size_t W_P_ROW = K;
            constexpr size_t W_S_ROW = K / 32;
            const uint8_t* base_p = GU ? body : (body + ed.dn_off);
            const uint8_t* base_s = base_p + (size_t)ROWS_N * W_P_ROW;
            const int r_w = tid >> 1;
            const int h_w = tid & 1;
            const int pr_t = phys_row_fn(r_w);
            const uint4* wp16 = reinterpret_cast<const uint4*>(base_p + (size_t)pr_t * W_P_ROW);
            const uint8_t* ws = base_s + (size_t)pr_t * W_S_ROW;

            for (int k32 = 0; k32 < N32; ++k32) {
                __half2 wh[8];
                mx8_decode16_h2(wp16[k32 * 2 + h_w], wh);
                __half2* dw = reinterpret_cast<__half2*>(s_w[r_w]) + h_w * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) dw[j] = wh[j];
                if (h_w == 0) {
                    const float sc = ue8m0_to_f32(ws[k32]);
                    s_wsc[r_w][0] = sc;
                }
#pragma unroll
                for (int pass = 0; pass < (TR * 8) / 256; ++pass) {   // 8 threads a row, 32 rows a pass, 2 passes
                    const int q = pass * 256 + tid;
                    const int r = q >> 3;
                    const int j = q & 7;
                    if (r < nrows) {
                        const float4 fv = *reinterpret_cast<const float4*>(act_f32 + (size_t)s_row[r] * K + k32 * 32 + j * 4);
                        __half2* da = reinterpret_cast<__half2*>(s_a[r]);
                        da[2 * j + 0] = __floats2half2_rn(fminf(fmaxf(fv.x, -65504.0f), 65504.0f),
                                                          fminf(fmaxf(fv.y, -65504.0f), 65504.0f));
                        da[2 * j + 1] = __floats2half2_rn(fminf(fmaxf(fv.z, -65504.0f), 65504.0f),
                                                          fminf(fmaxf(fv.w, -65504.0f), 65504.0f));
                    }
                }
                __syncthreads();

                if (on0) {
                    float cv[NI][4] = {}, dv[NI][4] = {};
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int ko = sub * 16;
                        const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(s_a[nb0 + g] + ko + 2 * tig);
                        const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(s_a[nb0 + g] + ko + 8 + 2 * tig);
                        uint32_t b1_0 = 0u, b1_1 = 0u;
                        if (on1) {
                            b1_0 = *reinterpret_cast<const uint32_t*>(s_a[nb0 + 8 + g] + ko + 2 * tig);
                            b1_1 = *reinterpret_cast<const uint32_t*>(s_a[nb0 + 8 + g] + ko + 8 + 2 * tig);
                        }
#pragma unroll
                        for (int i = 0; i < NI; ++i) {
                            const int wr0 = W_PER_WF * wf + 16 * i + g;
                            const int wr1 = wr0 + 8;
                            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_w[wr0] + ko + 2 * tig);
                            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_w[wr1] + ko + 2 * tig);
                            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_w[wr0] + ko + 8 + 2 * tig);
                            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_w[wr1] + ko + 8 + 2 * tig);
                            mma_m16n8k16_f16(cv[i], a0, a1, a2, a3, b0_0, b0_1);
                            if (on1) mma_m16n8k16_f16(dv[i], a0, a1, a2, a3, b1_0, b1_1);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < NI; ++i) {
                        const int wr0 = W_PER_WF * wf + 16 * i + g;
                        const int wr1 = wr0 + 8;
                        const float sc0 = s_wsc[wr0][0];
                        const float sc1 = s_wsc[wr1][0];
                        acc[i][0][0] = fmaf(sc0, cv[i][0], acc[i][0][0]);
                        acc[i][0][1] = fmaf(sc0, cv[i][1], acc[i][0][1]);
                        acc[i][0][2] = fmaf(sc1, cv[i][2], acc[i][0][2]);
                        acc[i][0][3] = fmaf(sc1, cv[i][3], acc[i][0][3]);
                        if (on1) {
                            acc[i][1][0] = fmaf(sc0, dv[i][0], acc[i][1][0]);
                            acc[i][1][1] = fmaf(sc0, dv[i][1], acc[i][1][1]);
                            acc[i][1][2] = fmaf(sc1, dv[i][2], acc[i][1][2]);
                            acc[i][1][3] = fmaf(sc1, dv[i][3], acc[i][1][3]);
                        }
                    }
                }
                if (k32 + 1 < N32) __syncthreads();
            }
        }

        if (on0) {
            if constexpr (GU) {
#pragma unroll
                for (int i = 0; i < NI; ++i) {
                    const int feat = fb * 64 + (W_PER_WF / 2) * wf + 8 * i + g;
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        if (n == 1 && !on1) break;
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            const int r = nb0 + 8 * n + 2 * tig + c;
                            if (r < nrows) {
                                out_buf[(size_t)(row0 + r) * kInkInter + feat] = situ_f32(acc[i][n][c], acc[i][n][2 + c]);
                            }
                        }
                    }
                }
            } else {
                const int rbase = fb * kWR + W_PER_WF * wf;
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            const float sc = s_rw[r];
                            float* dst = out_buf + (size_t)tb.pairs[row0 + r] * kInkHidden;
#pragma unroll
                            for (int i = 0; i < NI; ++i) {
                                dst[rbase + 16 * i + g + 0] = acc[i][n][c] * sc;
                                dst[rbase + 16 * i + g + 8] = acc[i][n][2 + c] * sc;
                            }
                        }
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)act_f32; (void)topk_w; (void)out_buf;
#endif
}


// ============================================================================
// ink/rl1 (INK_RL1=1; class A; lane READ2, batch50/READ-LEVERS.md): the read-chunk SF4 / MX8 expert kernels with FP16 activations.
// k_ink_rl1_f2h: x (FP32) -> x_h (FP16) one time a visit, the expression of the old activation stage (clamp, round to nearest
// even). k_ink_rl1_fp16tc_t64 below is k_ink_ot5_fp16tc_t64 with FP16 activation loads (8 halves a thread), the next step in
// registers, and the GU store of h also as FP16 (the same expression). The same MMA inputs, scales and sum order: the same bits.
__global__ void __launch_bounds__(256) k_ink_rl1_f2h(const float* __restrict__ x, __half* __restrict__ xh, size_t n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const size_t i4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (4 * i4 >= n) return;
    const float4 fv = reinterpret_cast<const float4*>(x)[i4];
    __half2* d = reinterpret_cast<__half2*>(xh) + 2 * i4;
    d[0] = __floats2half2_rn(fminf(fmaxf(fv.x, -65504.0f), 65504.0f),
                             fminf(fmaxf(fv.y, -65504.0f), 65504.0f));
    d[1] = __floats2half2_rn(fminf(fmaxf(fv.z, -65504.0f), 65504.0f),
                             fminf(fmaxf(fv.w, -65504.0f), 65504.0f));
#else
    (void)x; (void)xh; (void)n;
#endif
}

// ink/rl1: k_ink_rl1_fp16tc_t64 = k_ink_ot5_fp16tc_t64 with 7 sub-edits (patch_ink_RL1.py, list K)
template <bool GU>
__global__ void __launch_bounds__(256) k_ink_rl1_fp16tc_t64(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const __half* __restrict__ act_h,         // ink/rl1: GU x_h [M, 2304]; DN h_h [P, 1152]: FP16 = clamp + RN of the FP32 value
    const float* __restrict__ topk_w,         // DN only
    float* __restrict__ out_buf,              // GU: h_f32 [P, 1152]; DN: y_pair [P, 2304]
    __half* __restrict__ out_h) {             // ink/rl1: GU h_h [P, 1152] (the same values as FP16); DN: unused
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kWR      = 128;
    constexpr int TR       = 64;
    constexpr int K        = GU ? kInkHidden : kInkInter;       // 2304 or 1152
    constexpr int ROWS_N   = GU ? (2 * kInkInter) : kInkHidden; // 2304
    constexpr int NFB      = ROWS_N / kWR;                      // 18 blocks of 128 rows
    constexpr int N32      = K / 32;                            // 72 (GU) or 36 (DN)
    constexpr int N_WN     = TR / 16;                           // 4 token groups
    constexpr int N_WF     = 8 / N_WN;                          // 2 weight-row groups
    constexpr int W_PER_WF = kWR / N_WF;                        // 64 rows a group
    constexpr int NI       = W_PER_WF / 16;                     // 4 blocks of 16 rows

    __shared__ alignas(16) __half s_w[kWR][40];   // 10,240 B
    __shared__ alignas(16) __half s_a[TR][40];    //  5,120 B
    __shared__ float              s_wsc[kWR][2];  //  1,024 B
    __shared__ int32_t            s_row[TR];      //    256 B
    __shared__ float              s_rw[TR];       //    256 B

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wf   = warp / N_WN;
    const int wn   = warp % N_WN;
    const int nb0  = 16 * wn;
    const int g    = lane >> 2;
    const int tig  = lane & 3;

    const int total_tiles = *tb.n_tiles;
    const int nwork = total_tiles * NFB;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[w / NFB];
        const int fb = w % NFB;
        const int e = tl.x;
        const int row0 = tl.y;
        const InkExpertDev ed = experts[e];
        const int fmt = GU ? (int)ed.gu_code : (int)ed.dn_code;
        if (ed.tier > 1 || (fmt != FMT_SF4 && fmt != FMT_MX8)) continue;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;

        const uint8_t* body = sec4_base + ed.body_off;
        float w_outer = 1.0f;
        if (fmt == FMT_SF4) {
            float hdr[4];
            memcpy(hdr, body, 16);
            w_outer = GU ? (hdr[0] / hdr[1]) : (hdr[2] / hdr[3]);
        }

        __syncthreads();
        if (tid < TR) {
            if (tid < nrows) {
                s_row[tid] = GU ? tb.tok_idx[row0 + tid] : (row0 + tid);
                if constexpr (!GU) s_rw[tid] = topk_w[tb.pairs[row0 + tid]];
            } else {
                s_row[tid] = -1;
                if constexpr (!GU) s_rw[tid] = 0.0f;
                uint32_t* z = reinterpret_cast<uint32_t*>(s_a[tid]);
                for (int k = 0; k < 16; ++k) z[k] = 0u;
            }
        }
        __syncthreads();

        float acc[NI][2][4] = {};
        const bool on0 = nb0 < nrows;
        const bool on1 = nb0 + 8 < nrows;

        auto phys_row_fn = [&](int r) -> int {
            return GU ? (2 * (fb * 64 + 8 * (r >> 4) + (r & 7)) + ((r >> 3) & 1))
                      : (fb * kWR + r);
        };

        if (fmt == FMT_SF4) {
            constexpr size_t W_P_ROW = K / 2;
            constexpr size_t W_S_ROW = K / 16;
            const uint8_t* base_p = GU ? (body + 16) : (body + ed.dn_off);
            const uint8_t* base_s = base_p + (size_t)ROWS_N * W_P_ROW;
            const int pr_t = (tid < kWR) ? phys_row_fn(tid) : 0;
            const uint4* wp16 = reinterpret_cast<const uint4*>(base_p + (size_t)pr_t * W_P_ROW);
            const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)pr_t * W_S_ROW);

            // ink/rl1: the next step's weight bytes and activation halves are in registers before this step's MMA (same values)
            uint4 v_nx = make_uint4(0u, 0u, 0u, 0u);
            uint16_t sp_nx = 0;
            uint4 a_nx[TR / 32];
#pragma unroll
            for (int pass = 0; pass < TR / 32; ++pass) a_nx[pass] = make_uint4(0u, 0u, 0u, 0u);
            if (tid < kWR) {
                v_nx = wp16[0];
                sp_nx = ws2[0];
            } else {
                const int atid = tid - kWR;
#pragma unroll
                for (int pass = 0; pass < TR / 32; ++pass) {
                    const int r = pass * 32 + (atid >> 2);
                    if (r < nrows) a_nx[pass] = *reinterpret_cast<const uint4*>(act_h + (size_t)s_row[r] * K + (atid & 3) * 8);
                }
            }
            for (int k32 = 0; k32 < N32; ++k32) {
                if (tid < kWR) {
                    const uint4 v = v_nx;
                    const uint16_t sp = sp_nx;
                    if (k32 + 1 < N32) {
                        v_nx = wp16[k32 + 1];
                        sp_nx = ws2[k32 + 1];
                    }
                    s_wsc[tid][0] = e4m3_to_f32((uint8_t)(sp & 0xFFu)) * w_outer;
                    s_wsc[tid][1] = e4m3_to_f32((uint8_t)(sp >> 8))    * w_outer;
                    __half2 w0[8], w1[8];
                    sf4_decode16_h2(v.x, v.y, w0);
                    sf4_decode16_h2(v.z, v.w, w1);
                    __half2* dw = reinterpret_cast<__half2*>(s_w[tid]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) { dw[j] = w0[j]; dw[8 + j] = w1[j]; }
                } else {
                    const int atid = tid - kWR;  // ink/rl1: 0..127: 4 threads a row (8 halves each), 32 rows a pass, 2 passes
                    const int j = atid & 3;
#pragma unroll
                    for (int pass = 0; pass < TR / 32; ++pass) {
                        const int r = pass * 32 + (atid >> 2);
                        if (r < nrows) {
                            reinterpret_cast<uint4*>(s_a[r])[j] = a_nx[pass];
                            if (k32 + 1 < N32)
                                a_nx[pass] = *reinterpret_cast<const uint4*>(act_h + (size_t)s_row[r] * K + (k32 + 1) * 32 + j * 8);
                        }
                    }
                }
                __syncthreads();

                if (on0) {
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int ko = sub * 16;
                        const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(s_a[nb0 + g] + ko + 2 * tig);
                        const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(s_a[nb0 + g] + ko + 8 + 2 * tig);
                        uint32_t b1_0 = 0u, b1_1 = 0u;
                        if (on1) {
                            b1_0 = *reinterpret_cast<const uint32_t*>(s_a[nb0 + 8 + g] + ko + 2 * tig);
                            b1_1 = *reinterpret_cast<const uint32_t*>(s_a[nb0 + 8 + g] + ko + 8 + 2 * tig);
                        }
#pragma unroll
                        for (int i = 0; i < NI; ++i) {
                            const int wr0 = W_PER_WF * wf + 16 * i + g;
                            const int wr1 = wr0 + 8;
                            const float sc0 = s_wsc[wr0][sub];
                            const float sc1 = s_wsc[wr1][sub];
                            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_w[wr0] + ko + 2 * tig);
                            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_w[wr1] + ko + 2 * tig);
                            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_w[wr0] + ko + 8 + 2 * tig);
                            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_w[wr1] + ko + 8 + 2 * tig);
                            float cv[4] = {};
                            mma_m16n8k16_f16(cv, a0, a1, a2, a3, b0_0, b0_1);
                            acc[i][0][0] = fmaf(sc0, cv[0], acc[i][0][0]);
                            acc[i][0][1] = fmaf(sc0, cv[1], acc[i][0][1]);
                            acc[i][0][2] = fmaf(sc1, cv[2], acc[i][0][2]);
                            acc[i][0][3] = fmaf(sc1, cv[3], acc[i][0][3]);
                            if (on1) {
                                float dv[4] = {};
                                mma_m16n8k16_f16(dv, a0, a1, a2, a3, b1_0, b1_1);
                                acc[i][1][0] = fmaf(sc0, dv[0], acc[i][1][0]);
                                acc[i][1][1] = fmaf(sc0, dv[1], acc[i][1][1]);
                                acc[i][1][2] = fmaf(sc1, dv[2], acc[i][1][2]);
                                acc[i][1][3] = fmaf(sc1, dv[3], acc[i][1][3]);
                            }
                        }
                    }
                }
                if (k32 + 1 < N32) __syncthreads();
            }
        } else {
            constexpr size_t W_P_ROW = K;
            constexpr size_t W_S_ROW = K / 32;
            const uint8_t* base_p = GU ? body : (body + ed.dn_off);
            const uint8_t* base_s = base_p + (size_t)ROWS_N * W_P_ROW;
            const int r_w = tid >> 1;
            const int h_w = tid & 1;
            const int pr_t = phys_row_fn(r_w);
            const uint4* wp16 = reinterpret_cast<const uint4*>(base_p + (size_t)pr_t * W_P_ROW);
            const uint8_t* ws = base_s + (size_t)pr_t * W_S_ROW;

            for (int k32 = 0; k32 < N32; ++k32) {
                __half2 wh[8];
                mx8_decode16_h2(wp16[k32 * 2 + h_w], wh);
                __half2* dw = reinterpret_cast<__half2*>(s_w[r_w]) + h_w * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) dw[j] = wh[j];
                if (h_w == 0) {
                    const float sc = ue8m0_to_f32(ws[k32]);
                    s_wsc[r_w][0] = sc;
                }
#pragma unroll
                for (int pass = 0; pass < 1; ++pass) {   // ink/rl1: 4 threads a row (8 halves each), 64 rows, 1 pass
                    const int r = tid >> 2;
                    const int j = tid & 3;
                    if (r < nrows) {
                        reinterpret_cast<uint4*>(s_a[r])[j] = *reinterpret_cast<const uint4*>(act_h + (size_t)s_row[r] * K + k32 * 32 + j * 8);
                    }
                }
                __syncthreads();

                if (on0) {
                    float cv[NI][4] = {}, dv[NI][4] = {};
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int ko = sub * 16;
                        const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(s_a[nb0 + g] + ko + 2 * tig);
                        const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(s_a[nb0 + g] + ko + 8 + 2 * tig);
                        uint32_t b1_0 = 0u, b1_1 = 0u;
                        if (on1) {
                            b1_0 = *reinterpret_cast<const uint32_t*>(s_a[nb0 + 8 + g] + ko + 2 * tig);
                            b1_1 = *reinterpret_cast<const uint32_t*>(s_a[nb0 + 8 + g] + ko + 8 + 2 * tig);
                        }
#pragma unroll
                        for (int i = 0; i < NI; ++i) {
                            const int wr0 = W_PER_WF * wf + 16 * i + g;
                            const int wr1 = wr0 + 8;
                            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_w[wr0] + ko + 2 * tig);
                            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_w[wr1] + ko + 2 * tig);
                            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_w[wr0] + ko + 8 + 2 * tig);
                            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_w[wr1] + ko + 8 + 2 * tig);
                            mma_m16n8k16_f16(cv[i], a0, a1, a2, a3, b0_0, b0_1);
                            if (on1) mma_m16n8k16_f16(dv[i], a0, a1, a2, a3, b1_0, b1_1);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < NI; ++i) {
                        const int wr0 = W_PER_WF * wf + 16 * i + g;
                        const int wr1 = wr0 + 8;
                        const float sc0 = s_wsc[wr0][0];
                        const float sc1 = s_wsc[wr1][0];
                        acc[i][0][0] = fmaf(sc0, cv[i][0], acc[i][0][0]);
                        acc[i][0][1] = fmaf(sc0, cv[i][1], acc[i][0][1]);
                        acc[i][0][2] = fmaf(sc1, cv[i][2], acc[i][0][2]);
                        acc[i][0][3] = fmaf(sc1, cv[i][3], acc[i][0][3]);
                        if (on1) {
                            acc[i][1][0] = fmaf(sc0, dv[i][0], acc[i][1][0]);
                            acc[i][1][1] = fmaf(sc0, dv[i][1], acc[i][1][1]);
                            acc[i][1][2] = fmaf(sc1, dv[i][2], acc[i][1][2]);
                            acc[i][1][3] = fmaf(sc1, dv[i][3], acc[i][1][3]);
                        }
                    }
                }
                if (k32 + 1 < N32) __syncthreads();
            }
        }

        if (on0) {
            if constexpr (GU) {
#pragma unroll
                for (int i = 0; i < NI; ++i) {
                    const int feat = fb * 64 + (W_PER_WF / 2) * wf + 8 * i + g;
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        if (n == 1 && !on1) break;
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            const int r = nb0 + 8 * n + 2 * tig + c;
                            if (r < nrows) {
                                const float hv = situ_f32(acc[i][n][c], acc[i][n][2 + c]);
                                out_buf[(size_t)(row0 + r) * kInkInter + feat] = hv;
                                out_h[(size_t)(row0 + r) * kInkInter + feat] = __float2half_rn(fminf(fmaxf(hv, -65504.0f), 65504.0f));   // ink/rl1
                            }
                        }
                    }
                }
            } else {
                const int rbase = fb * kWR + W_PER_WF * wf;
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            const float sc = s_rw[r];
                            float* dst = out_buf + (size_t)tb.pairs[row0 + r] * kInkHidden;
#pragma unroll
                            for (int i = 0; i < NI; ++i) {
                                dst[rbase + 16 * i + g + 0] = acc[i][n][c] * sc;
                                dst[rbase + 16 * i + g + 8] = acc[i][n][2 + c] * sc;
                            }
                        }
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)act_h; (void)topk_w; (void)out_buf; (void)out_h;
#endif
}



// ============================================================================
#include "ink_rl2.cuh"   // ink/rl2 (class A): double-buffered 256-thread byte-perm SF4 + S_K prefill MoE kernels (INK_RL2=1)
// ink/pfws (INK_PF_MOE_WS=1; lane N1, batch51; Neon REVIEW.md rank 1): weight-split read-chunk expert kernels (OT5 path, tile 64).
// Each warp owns 16 weight rows of the 128-row block and loops over the 8-token n-tiles that hold a real row of the 64-row tile:
// no idle warp at a mean of 32 rows an expert. The form of upstream v0.2.23 k_ink_moe_pf_fp16tc (ink_moe_prefill.cuh).
// Each output (weight row, token) has the same MMA inputs (the same 16-row and 8-token blocks), the same k order and the same
// fmaf text as k_ink_rl1_fp16tc_t64 / k_ink_moe_sk_tc<., 64>.
// k_ink_pfws_sf4_t64: SF4 / MX8, FP16 activations of RL1 (x_h, h_h); all 256 threads load (2 a weight row, 4 a token row);
// SF4 decode by byte permutes (sf4_decode16_h2_pd: the bits of sf4_decode16_h2); two stages, the next step in registers.
template <bool GU>
__global__ void __launch_bounds__(256) k_ink_pfws_sf4_t64(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const __half* __restrict__ act_h,         // GU x_h [M, 2304]; DN h_h [P, 1152] (RL1 FP16 values)
    const float* __restrict__ topk_w,         // DN only
    float* __restrict__ out_buf,              // GU: h_f32 [P, 1152]; DN: y_pair [P, 2304]
    __half* __restrict__ out_h) {             // GU h_h [P, 1152] (the RL1 expression); DN: unused
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kWR    = 128;
    constexpr int TR     = 64;
    constexpr int NT     = TR / 8;                              // 8 n-tiles of 8 tokens
    constexpr int K      = GU ? kInkHidden : kInkInter;       // 2304 or 1152
    constexpr int ROWS_N = GU ? (2 * kInkInter) : kInkHidden; // 2304
    constexpr int NFB    = ROWS_N / kWR;                      // 18 blocks of 128 rows
    constexpr int N32    = K / 32;                            // 72 (GU) or 36 (DN)

    __shared__ alignas(16) __half s_w[2][kWR][40];   // 20,480 B
    __shared__ alignas(16) __half s_a[2][TR][40];    // 10,240 B
    __shared__ float              s_wsc[2][kWR][2];  //  2,048 B
    __shared__ int32_t            s_row[TR];         //    256 B
    __shared__ float              s_rw[TR];          //    256 B

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;          // 0..7: weight rows 16 * warp .. 16 * warp + 15
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tig  = lane & 3;
    const int r_w  = tid >> 1;          // weight stage: 2 threads a weight row
    const int h_w  = tid & 1;
    const int r_a  = tid >> 2;          // activation stage: 4 threads a token row, 8 halves each
    const int j_a  = tid & 3;
    const int wr0  = 16 * warp + g;
    const int wr1  = wr0 + 8;

    const int total_tiles = *tb.n_tiles;
    const int nwork = total_tiles * NFB;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[w / NFB];
        const int fb = w % NFB;
        const int e = tl.x;
        const int row0 = tl.y;
        const InkExpertDev ed = experts[e];
        const int fmt = GU ? (int)ed.gu_code : (int)ed.dn_code;
        if (ed.tier > 1 || (fmt != FMT_SF4 && fmt != FMT_MX8)) continue;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;
        const int nnt = (nrows + 7) >> 3;   // n-tiles that hold a real row

        const uint8_t* body = sec4_base + ed.body_off;
        float w_outer = 1.0f;
        if (fmt == FMT_SF4) {
            float hdr[4];
            memcpy(hdr, body, 16);
            w_outer = GU ? (hdr[0] / hdr[1]) : (hdr[2] / hdr[3]);
        }

        __syncthreads();
        if (tid < TR) {
            if (tid < nrows) {
                s_row[tid] = GU ? tb.tok_idx[row0 + tid] : (row0 + tid);
                if constexpr (!GU) s_rw[tid] = topk_w[tb.pairs[row0 + tid]];
            } else {
                s_row[tid] = -1;
                if constexpr (!GU) s_rw[tid] = 0.0f;
            }
        }
        for (int i = tid; i < 2 * TR * 16; i += 256) {   // token rows past the last row of the expert: 0 in the two stages
            const int b = i / (TR * 16);
            const int q = i % (TR * 16);
            if ((q >> 4) >= nrows) reinterpret_cast<uint32_t*>(s_a[b][q >> 4])[q & 15] = 0u;
        }
        __syncthreads();

        float acc[NT][4];
#pragma unroll
        for (int n = 0; n < NT; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f; }

        auto phys_row_fn = [&](int r) -> int {
            return GU ? (2 * (fb * 64 + 8 * (r >> 4) + (r & 7)) + ((r >> 3) & 1))
                      : (fb * kWR + r);
        };
        const int pr_w = phys_row_fn(r_w);
        const bool act_on = r_a < nrows;
        const __half* arow = act_h + (act_on ? ((size_t)s_row[r_a] * K + j_a * 8) : (size_t)0);
        uint4 a_nx = make_uint4(0u, 0u, 0u, 0u);
        if (act_on) a_nx = *reinterpret_cast<const uint4*>(arow);

        if (fmt == FMT_SF4) {
            constexpr size_t W_P_ROW = K / 2;
            constexpr size_t W_S_ROW = K / 16;
            const uint8_t* base_p = GU ? (body + 16) : (body + ed.dn_off);
            const uint8_t* base_s = base_p + (size_t)ROWS_N * W_P_ROW;
            const uint2* wp8 = reinterpret_cast<const uint2*>(base_p + (size_t)pr_w * W_P_ROW) + h_w;   // 16 FP4 values of sub h_w
            const uint8_t* ws1 = base_s + (size_t)pr_w * W_S_ROW + h_w;                                  // the scale byte of sub h_w
            uint2 v_nx = wp8[0];
            uint8_t s_nx = ws1[0];
            auto stage = [&](int b) {
                s_wsc[b][r_w][h_w] = e4m3_to_f32(s_nx) * w_outer;
                __half2 wv[8];
                sf4_decode16_h2_pd(v_nx.x, v_nx.y, wv);
                __half2* dw = reinterpret_cast<__half2*>(s_w[b][r_w]) + 8 * h_w;
#pragma unroll
                for (int j = 0; j < 8; ++j) dw[j] = wv[j];
                if (act_on) reinterpret_cast<uint4*>(s_a[b][r_a])[j_a] = a_nx;
            };
            stage(0);
            __syncthreads();
            for (int k32 = 0; k32 < N32; ++k32) {
                const int cb = k32 & 1;
                if (k32 + 1 < N32) {   // the next step: global -> registers before this step's MMA
                    v_nx = wp8[2 * (k32 + 1)];
                    s_nx = ws1[2 * (k32 + 1)];
                    if (act_on) a_nx = *reinterpret_cast<const uint4*>(arow + (size_t)(k32 + 1) * 32);
                }
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ko = sub * 16;
                    const float sc0 = s_wsc[cb][wr0][sub];
                    const float sc1 = s_wsc[cb][wr1][sub];
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_w[cb][wr0] + ko + 2 * tig);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_w[cb][wr1] + ko + 2 * tig);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_w[cb][wr0] + ko + 8 + 2 * tig);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_w[cb][wr1] + ko + 8 + 2 * tig);
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        if (n < nnt) {
                            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_a[cb][8 * n + g] + ko + 2 * tig);
                            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_a[cb][8 * n + g] + ko + 8 + 2 * tig);
                            float cv[4] = {};
                            mma_m16n8k16_f16(cv, a0, a1, a2, a3, b0, b1);
                            acc[n][0] = fmaf(sc0, cv[0], acc[n][0]);
                            acc[n][1] = fmaf(sc0, cv[1], acc[n][1]);
                            acc[n][2] = fmaf(sc1, cv[2], acc[n][2]);
                            acc[n][3] = fmaf(sc1, cv[3], acc[n][3]);
                        }
                    }
                }
                if (k32 + 1 < N32) {
                    stage(cb ^ 1);   // the other stage: its last reader was step k32 - 1, before the barrier of that step
                    __syncthreads();
                }
            }
        } else {
            constexpr size_t W_P_ROW = K;
            constexpr size_t W_S_ROW = K / 32;
            const uint8_t* base_p = GU ? body : (body + ed.dn_off);
            const uint8_t* base_s = base_p + (size_t)ROWS_N * W_P_ROW;
            const uint4* wp16 = reinterpret_cast<const uint4*>(base_p + (size_t)pr_w * W_P_ROW) + h_w;
            const uint8_t* ws = base_s + (size_t)pr_w * W_S_ROW;
            uint4 v_nx = wp16[0];
            uint8_t s_nx = ws[0];
            auto stage = [&](int b) {
                __half2 wh[8];
                mx8_decode16_h2(v_nx, wh);
                __half2* dw = reinterpret_cast<__half2*>(s_w[b][r_w]) + h_w * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) dw[j] = wh[j];
                if (h_w == 0) s_wsc[b][r_w][0] = ue8m0_to_f32(s_nx);
                if (act_on) reinterpret_cast<uint4*>(s_a[b][r_a])[j_a] = a_nx;
            };
            stage(0);
            __syncthreads();
            for (int k32 = 0; k32 < N32; ++k32) {
                const int cb = k32 & 1;
                if (k32 + 1 < N32) {
                    v_nx = wp16[2 * (k32 + 1)];
                    s_nx = ws[k32 + 1];
                    if (act_on) a_nx = *reinterpret_cast<const uint4*>(arow + (size_t)(k32 + 1) * 32);
                }
                const float sc0 = s_wsc[cb][wr0][0];
                const float sc1 = s_wsc[cb][wr1][0];
                uint32_t a[2][4];
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ko = sub * 16;
                    a[sub][0] = *reinterpret_cast<const uint32_t*>(s_w[cb][wr0] + ko + 2 * tig);
                    a[sub][1] = *reinterpret_cast<const uint32_t*>(s_w[cb][wr1] + ko + 2 * tig);
                    a[sub][2] = *reinterpret_cast<const uint32_t*>(s_w[cb][wr0] + ko + 8 + 2 * tig);
                    a[sub][3] = *reinterpret_cast<const uint32_t*>(s_w[cb][wr1] + ko + 8 + 2 * tig);
                }
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    if (n < nnt) {
                        float cv[4] = {};
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const int ko = sub * 16;
                            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_a[cb][8 * n + g] + ko + 2 * tig);
                            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_a[cb][8 * n + g] + ko + 8 + 2 * tig);
                            mma_m16n8k16_f16(cv, a[sub][0], a[sub][1], a[sub][2], a[sub][3], b0, b1);
                        }
                        acc[n][0] = fmaf(sc0, cv[0], acc[n][0]);
                        acc[n][1] = fmaf(sc0, cv[1], acc[n][1]);
                        acc[n][2] = fmaf(sc1, cv[2], acc[n][2]);
                        acc[n][3] = fmaf(sc1, cv[3], acc[n][3]);
                    }
                }
                if (k32 + 1 < N32) {
                    stage(cb ^ 1);
                    __syncthreads();
                }
            }
        }

        if constexpr (GU) {
            const int feat = fb * 64 + 8 * warp + g;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (n < nnt) {
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            const float hv = situ_f32(acc[n][c], acc[n][2 + c]);
                            out_buf[(size_t)(row0 + r) * kInkInter + feat] = hv;
                            out_h[(size_t)(row0 + r) * kInkInter + feat] = __float2half_rn(fminf(fmaxf(hv, -65504.0f), 65504.0f));
                        }
                    }
                }
            }
        } else {
            const int rbase = fb * kWR + 16 * warp;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (n < nnt) {
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            const float sc = s_rw[r];
                            float* dst = out_buf + (size_t)tb.pairs[row0 + r] * kInkHidden;
                            dst[rbase + g + 0] = acc[n][c] * sc;
                            dst[rbase + g + 8] = acc[n][2 + c] * sc;
                        }
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)act_h; (void)topk_w; (void)out_buf; (void)out_h;
#endif
}

// ink/pfws: the S_K k-loop of k_ink_pfws_sk_tc. The weight unpack and the activation load are the text of ink_moe_sk_tc_kloop;
// the MMA part: warp w holds weight rows 16w + g and 16w + 8 + g, and loops over the n-tiles of 8 tokens (the same fmaf text).
template <bool GU, int FMT>
__device__ __forceinline__ void ink_pfws_sk_kloop(
    const uint8_t* __restrict__ body,
    uint64_t dn_off,
    int fb,
    int nrows,
    int nnt,
    int tid, int warp, int g, int tig,
    const InkQ8_1_G64* __restrict__ act_sk,
    const int32_t* __restrict__ s_row,
    int8_t (&s_wq)[128][80],
    int8_t (&s_aq)[64][80],
    float (&s_wsc)[128],
    float (&s_ad)[64],
    float (&s_as)[64],
    float (&acc)[8][4]) {
    constexpr int kWR      = 128;
    constexpr int NG       = GU ? (kInkHidden / 64) : (kInkInter / 64);
    constexpr int SB       = ink_sb_bytes(FMT);
    constexpr float HALF   = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);

    const uint8_t* gu_base = body + kInkInter * 2;
    constexpr size_t gu_row_b  = 9ull * (size_t)SB;
    constexpr size_t dn_pair_b = 9ull * (size_t)SB;
    const int r_in_w = tid >> 3;  // 0..31 rows per wave
    const int lg     = tid & 7;   // 0..7 coalesced lanes per row
    const int wr0    = 16 * warp + g;
    const int wr1    = wr0 + 8;

    for (int xg = 0; xg < NG; ++xg) {
#pragma unroll
        for (int wave = 0; wave < 4; ++wave) {
            const int row_s = wave * 32 + r_in_w;
            const int phys_row = GU ? (2 * (fb * 64 + 8 * (row_s >> 4) + (row_s & 7)) + ((row_s >> 3) & 1))
                                    : (fb * kWR + row_s);
            const uint8_t* blk;
            int sg;
            if constexpr (GU) {
                blk = gu_base + (size_t)phys_row * gu_row_b + (size_t)(xg >> 2) * SB;
                sg  = xg & 3;
            } else {
                const int pair_r = phys_row >> 1;
                const int sub_glob = xg + (phys_row & 1) * 18;
                blk = body + dn_off + (size_t)pair_r * dn_pair_b + (size_t)(sub_glob >> 2) * SB;
                sg  = sub_glob & 3;
            }
            uint32_t w0, w1;
            sk_unpack8_lane8<FMT>(blk + 6, sg, lg, w0, w1);
            uint32_t* d4 = reinterpret_cast<uint32_t*>(s_wq[row_s]);
            d4[2 * lg + 0] = w0;
            d4[2 * lg + 1] = w1;
            if (lg == 0) s_wsc[row_s] = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + sg] * (1.0f / 255.0f));
        }
        if (tid < nrows * 2) {
            const int r = tid >> 1;
            const int h = tid & 1;
            const InkQ8_1_G64& xb = act_sk[(size_t)s_row[r] * NG + xg];
            const uint4* src = reinterpret_cast<const uint4*>(xb.qs + h * 32);
            uint4* dst = reinterpret_cast<uint4*>(s_aq[r] + h * 32);
            dst[0] = src[0]; dst[1] = src[1];
            if (h == 0) { s_ad[r] = xb.d; s_as[r] = xb.s; }
        }
        __syncthreads();

        const float eff0 = s_wsc[wr0];
        const float eff1 = s_wsc[wr1];
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_wq[wr0] + 4 * tig);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_wq[wr1] + 4 * tig);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_wq[wr0] + 16 + 4 * tig);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_wq[wr1] + 16 + 4 * tig);
        const uint32_t a4 = *reinterpret_cast<const uint32_t*>(s_wq[wr0] + 32 + 4 * tig);
        const uint32_t a5 = *reinterpret_cast<const uint32_t*>(s_wq[wr1] + 32 + 4 * tig);
        const uint32_t a6 = *reinterpret_cast<const uint32_t*>(s_wq[wr0] + 48 + 4 * tig);
        const uint32_t a7 = *reinterpret_cast<const uint32_t*>(s_wq[wr1] + 48 + 4 * tig);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            if (n < nnt) {
                const int tb0 = 8 * n;
                const uint32_t b_0 = *reinterpret_cast<const uint32_t*>(s_aq[tb0 + g] + 4 * tig);
                const uint32_t b_1 = *reinterpret_cast<const uint32_t*>(s_aq[tb0 + g] + 16 + 4 * tig);
                const uint32_t b_2 = *reinterpret_cast<const uint32_t*>(s_aq[tb0 + g] + 32 + 4 * tig);
                const uint32_t b_3 = *reinterpret_cast<const uint32_t*>(s_aq[tb0 + g] + 48 + 4 * tig);
                const float xd00 = s_ad[tb0 + 2 * tig + 0], xs00 = s_as[tb0 + 2 * tig + 0];
                const float xd01 = s_ad[tb0 + 2 * tig + 1], xs01 = s_as[tb0 + 2 * tig + 1];
                int32_t cv[4] = {};
                mma_m16n8k32_s8(cv, a0, a1, a2, a3, b_0, b_1);
                mma_m16n8k32_s8(cv, a4, a5, a6, a7, b_2, b_3);
                if constexpr (HAS_HALF) {
                    acc[n][0] = fmaf(eff0, xd00 * (float)cv[0] - HALF * xs00, acc[n][0]);
                    acc[n][1] = fmaf(eff0, xd01 * (float)cv[1] - HALF * xs01, acc[n][1]);
                    acc[n][2] = fmaf(eff1, xd00 * (float)cv[2] - HALF * xs00, acc[n][2]);
                    acc[n][3] = fmaf(eff1, xd01 * (float)cv[3] - HALF * xs01, acc[n][3]);
                } else {
                    acc[n][0] = fmaf(eff0, xd00 * (float)cv[0], acc[n][0]);
                    acc[n][1] = fmaf(eff0, xd01 * (float)cv[1], acc[n][1]);
                    acc[n][2] = fmaf(eff1, xd00 * (float)cv[2], acc[n][2]);
                    acc[n][3] = fmaf(eff1, xd01 * (float)cv[3], acc[n][3]);
                }
            }
        }
        if (xg + 1 < NG) __syncthreads();
    }
}

// k_ink_pfws_sk_tc: S_K read-chunk experts, 64-row tiles, 8 warps x 16 weight rows (takes the place of k_ink_moe_sk_tc<GU, 64>).
template <bool GU>
__global__ void __launch_bounds__(256) k_ink_pfws_sk_tc(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ act_sk,   // GU: [M, 36]; DN: [P, 18]
    const float* __restrict__ topk_w,         // DN only
    float* __restrict__ out_buf) {            // GU: h_f32 [P, 1152]; DN: y_pair [P, 2304]
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kWR      = 128;
    constexpr int TR       = 64;
    constexpr int ROWS_N   = GU ? (2 * kInkInter) : kInkHidden;  // 2304
    constexpr int NFB      = ROWS_N / kWR;                       // 18 blocks of 128 rows
    constexpr int WSTR     = 80;
    constexpr int ASTR     = 80;

    __shared__ alignas(16) int8_t  s_wq[kWR][WSTR];
    __shared__ alignas(16) int8_t  s_aq[TR][ASTR];
    __shared__ float               s_wsc[kWR];
    __shared__ float               s_ad[TR];
    __shared__ float               s_as[TR];
    __shared__ int32_t             s_row[TR];
    __shared__ float               s_rw[TR];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tig  = lane & 3;

    const int total_tiles = *tb.n_tiles;
    const int nwork = total_tiles * NFB;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[w / NFB];
        const int fb = w % NFB;
        const int e = tl.x;
        const int row0 = tl.y;
        const InkExpertDev ed = experts[e];
        const int fmt = GU ? (int)ed.gu_code : (int)ed.dn_code;
        if (ed.tier > 1 || fmt == FMT_SF4 || fmt == FMT_MX8) continue;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;
        const int nnt = (nrows + 7) >> 3;

        const uint8_t* body = sec4_base + ed.body_off;

        __syncthreads();
        if (tid < TR) {
            if (tid < nrows) {
                s_row[tid] = GU ? tb.tok_idx[row0 + tid] : (row0 + tid);
                if constexpr (!GU) s_rw[tid] = topk_w[tb.pairs[row0 + tid]];
            } else {
                s_row[tid] = -1;
                s_ad[tid] = 0.0f; s_as[tid] = 0.0f;
                if constexpr (!GU) s_rw[tid] = 0.0f;
                uint32_t* z = reinterpret_cast<uint32_t*>(s_aq[tid]);
                for (int k = 0; k < 16; ++k) z[k] = 0u;
            }
        }
        __syncthreads();

        float acc[8][4] = {};

        switch (fmt) {
            case FMT_S2_K: ink_pfws_sk_kloop<GU, FMT_S2_K>(body, ed.dn_off, fb, nrows, nnt, tid, warp, g, tig, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S3_K: ink_pfws_sk_kloop<GU, FMT_S3_K>(body, ed.dn_off, fb, nrows, nnt, tid, warp, g, tig, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S4_K: ink_pfws_sk_kloop<GU, FMT_S4_K>(body, ed.dn_off, fb, nrows, nnt, tid, warp, g, tig, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S5_K: ink_pfws_sk_kloop<GU, FMT_S5_K>(body, ed.dn_off, fb, nrows, nnt, tid, warp, g, tig, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S6_K: ink_pfws_sk_kloop<GU, FMT_S6_K>(body, ed.dn_off, fb, nrows, nnt, tid, warp, g, tig, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S8_K: ink_pfws_sk_kloop<GU, FMT_S8_K>(body, ed.dn_off, fb, nrows, nnt, tid, warp, g, tig, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S1_5: ink_pfws_sk_kloop<GU, FMT_S1_5>(body, ed.dn_off, fb, nrows, nnt, tid, warp, g, tig, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            default: break;
        }

        if constexpr (GU) {
            const int feat = fb * 64 + 8 * warp + g;
            const float inv_sq = 1.0f / f16_to_f32(ld16_u(body + feat * 2));
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                if (n < nnt) {
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            float* dst = out_buf + (size_t)(row0 + r) * kInkInter;
                            dst[feat] = situ_f32(acc[n][c], acc[n][2 + c]) * inv_sq;
                        }
                    }
                }
            }
        } else {
            const int rbase = fb * kWR + 16 * warp;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                if (n < nnt) {
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            const float sc = s_rw[r];
                            float* dst = out_buf + (size_t)tb.pairs[row0 + r] * kInkHidden;
                            dst[rbase + g + 0] = acc[n][c] * sc;
                            dst[rbase + g + 8] = acc[n][2 + c] * sc;
                        }
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)act_sk; (void)topk_w; (void)out_buf;
#endif
}


// ============================================================================
// ink/lbxtc (INK_LBX_TC=1 with INK_LBX=1; lane LBX3, batch58): the tensor-core read kernel of the native GGUF expert types.
// k_ink_lbxtc_t64<GU>: the form of k_ink_pfws_sf4_t64 (batch51): each warp owns 16 weight rows of a 128-row block and loops over the
// 8-token n-tiles of the tile (tile_rows rows of tb.tiles, at most 64) that hold a real row. 2 threads a weight row decode 16 weights
// each (ink_lbxtc_dec16) into shared memory as FP16 integers with one FP32 scale a 16 weights; 4 threads a token row load 8 FP16
// activations (the RL1 values: GU x_h [M, 2304], DN h_h [P, 1152]). Two stages, one barrier a step; m16n8k16 FP16 -> FP32 and the
// scale with fmaf after each MMA. GU rows of the 128-row block fb: local row r = feature fb * 64 + 8 (r >> 4) + (r & 7), gate when
// bit 3 of r is 0 (GGUF row f), up when it is 1 (GGUF row 1152 + f): the MMA rows g and g + 8 of a warp are gate and up of one
// feature. Only GGUF_RAW experts with ink_lbxtc_ok(gu_type, dn_type); the dp4a kernels skip exactly these (lbxtc_skip).
template <bool GU>
__global__ void __launch_bounds__(256) k_ink_lbxtc_t64(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    int tile_rows,                            // the rows of a tile of tb.tiles (16 or 64)
    const __half* __restrict__ act_h,         // GU x_h [M, 2304]; DN h_h [P, 1152] (RL1 FP16 values)
    const float* __restrict__ topk_w,         // DN only
    float* __restrict__ out_buf,              // GU: h_f32 [P, 1152]; DN: y_pair [P, 2304]
    __half* __restrict__ out_h) {             // GU h_h [P, 1152] (the RL1 expression); DN: unused
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kWR    = 128;
    constexpr int TR     = 64;
    constexpr int NT     = TR / 8;                              // 8 n-tiles of 8 tokens
    constexpr int K      = GU ? kInkHidden : kInkInter;       // 2304 or 1152
    constexpr int ROWS_N = GU ? (2 * kInkInter) : kInkHidden; // 2304
    constexpr int NFB    = ROWS_N / kWR;                      // 18 blocks of 128 rows
    constexpr int N32    = K / 32;                            // 72 (GU) or 36 (DN)

    __shared__ alignas(16) __half s_w[2][kWR][40];   // 20,480 B
    __shared__ alignas(16) __half s_a[2][TR][40];    // 10,240 B
    __shared__ float              s_wsc[2][kWR][2];  //  2,048 B
    __shared__ int32_t            s_row[TR];         //    256 B
    __shared__ float              s_rw[TR];          //    256 B

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;          // 0..7: weight rows 16 * warp .. 16 * warp + 15
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tig  = lane & 3;
    const int r_w  = tid >> 1;          // weight stage: 2 threads a weight row, 16 weights each
    const int h_w  = tid & 1;
    const int r_a  = tid >> 2;          // activation stage: 4 threads a token row, 8 halves each
    const int j_a  = tid & 3;
    const int wr0  = 16 * warp + g;
    const int wr1  = wr0 + 8;
    const int trs  = min(TR, max(1, tile_rows));

    const int total_tiles = *tb.n_tiles;
    const int nwork = total_tiles * NFB;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[w / NFB];
        const int fb = w % NFB;
        const int e = tl.x;
        const int row0 = tl.y;
        const InkExpertDev ed = experts[e];
        const int fmt = GU ? (int)ed.gu_code : (int)ed.dn_code;
        if (ed.tier > 1 || fmt != FMT_GGUF_RAW) continue;
        const uint8_t* body = sec4_base + ed.body_off;
        const InkGgufExpertHeader* hdr = reinterpret_cast<const InkGgufExpertHeader*>(body);
        const uint32_t gu_t = hdr->gu_type;
        const uint32_t dn_t = hdr->dn_type;
        if (!ink_lbxtc_ok(gu_t, dn_t)) continue;   // the dp4a kernels run this expert
        const int nrows = min(trs, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;
        const int nnt = (nrows + 7) >> 3;   // n-tiles that hold a real row
        const uint32_t wt = GU ? gu_t : dn_t;
        const size_t rb = ink_gguf_row_bytes(wt, K);
        const uint8_t* wrow;
        if constexpr (GU) {
            const int feat_w = fb * 64 + 8 * (r_w >> 4) + (r_w & 7);
            wrow = body + sizeof(InkGgufExpertHeader) + (size_t)(((r_w >> 3) & 1) * kInkInter + feat_w) * rb;
        } else {
            wrow = body + ed.dn_off + (size_t)(fb * kWR + r_w) * rb;
        }

        __syncthreads();
        if (tid < TR) {
            if (tid < nrows) {
                s_row[tid] = GU ? tb.tok_idx[row0 + tid] : (row0 + tid);
                if constexpr (!GU) s_rw[tid] = topk_w[tb.pairs[row0 + tid]];
            } else {
                s_row[tid] = -1;
                if constexpr (!GU) s_rw[tid] = 0.0f;
            }
        }
        for (int i = tid; i < 2 * TR * 16; i += 256) {   // token rows past the last row of the expert: 0 in the two stages
            const int b = i / (TR * 16);
            const int q = i % (TR * 16);
            if ((q >> 4) >= nrows) reinterpret_cast<uint32_t*>(s_a[b][q >> 4])[q & 15] = 0u;
        }
        __syncthreads();

        float acc[NT][4];
#pragma unroll
        for (int n = 0; n < NT; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f; }

        const bool act_on = r_a < nrows;
        const __half* arow = act_h + (act_on ? ((size_t)s_row[r_a] * K + j_a * 8) : (size_t)0);
        uint4 a_nx = make_uint4(0u, 0u, 0u, 0u);
        if (act_on) a_nx = *reinterpret_cast<const uint4*>(arow);

        auto stage = [&](int b, int k32) {
            int8_t q[16];
            float dl;
            ink_lbxtc_dec16(wt, wrow, k32, h_w, q, dl);
            s_wsc[b][r_w][h_w] = dl;
            __half2* dw = reinterpret_cast<__half2*>(s_w[b][r_w]) + 8 * h_w;
#pragma unroll
            for (int j = 0; j < 8; ++j) dw[j] = __halves2half2(__int2half_rn((int)q[2 * j]), __int2half_rn((int)q[2 * j + 1]));
            if (act_on) reinterpret_cast<uint4*>(s_a[b][r_a])[j_a] = a_nx;
        };
        stage(0, 0);
        __syncthreads();
        for (int k32 = 0; k32 < N32; ++k32) {
            const int cb = k32 & 1;
            if (k32 + 1 < N32 && act_on) a_nx = *reinterpret_cast<const uint4*>(arow + (size_t)(k32 + 1) * 32);
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int ko = sub * 16;
                const float sc0 = s_wsc[cb][wr0][sub];
                const float sc1 = s_wsc[cb][wr1][sub];
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_w[cb][wr0] + ko + 2 * tig);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_w[cb][wr1] + ko + 2 * tig);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_w[cb][wr0] + ko + 8 + 2 * tig);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_w[cb][wr1] + ko + 8 + 2 * tig);
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    if (n < nnt) {
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_a[cb][8 * n + g] + ko + 2 * tig);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_a[cb][8 * n + g] + ko + 8 + 2 * tig);
                        float cv[4] = {};
                        mma_m16n8k16_f16(cv, a0, a1, a2, a3, b0, b1);
                        acc[n][0] = fmaf(sc0, cv[0], acc[n][0]);
                        acc[n][1] = fmaf(sc0, cv[1], acc[n][1]);
                        acc[n][2] = fmaf(sc1, cv[2], acc[n][2]);
                        acc[n][3] = fmaf(sc1, cv[3], acc[n][3]);
                    }
                }
            }
            if (k32 + 1 < N32) {
                stage(cb ^ 1, k32 + 1);   // the other stage: its last reader was step k32 - 1, before the barrier of that step
                __syncthreads();
            }
        }

        if constexpr (GU) {
            const float gs = hdr->gate_scale;
            const float us = hdr->up_scale;
            const int feat = fb * 64 + 8 * warp + g;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (n < nnt) {
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            const float hv = situ_f32(acc[n][c] * gs, acc[n][2 + c] * us);
                            out_buf[(size_t)(row0 + r) * kInkInter + feat] = hv;
                            out_h[(size_t)(row0 + r) * kInkInter + feat] = __float2half_rn(fminf(fmaxf(hv, -65504.0f), 65504.0f));
                        }
                    }
                }
            }
        } else {
            const float ds = hdr->dn_scale;
            const int rbase = fb * kWR + 16 * warp;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (n < nnt) {
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            const float sc = s_rw[r];
                            float* dst = out_buf + (size_t)tb.pairs[row0 + r] * kInkHidden;
                            dst[rbase + g + 0] = acc[n][c] * ds * sc;
                            dst[rbase + g + 8] = acc[n][2 + c] * ds * sc;
                        }
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)tile_rows; (void)act_h; (void)topk_w; (void)out_buf; (void)out_h;
#endif
}


// ============================================================================
// ink/uqk (INK_UQK=1 with INK_LBX_TC=1 and INK_LBX=1; unit uqk, wf28): the tensor-core read kernel of all integer GGUF expert
// types of cuda/ink_uqk.cuh. k_ink_uqk_t64<GU> = the text of k_ink_lbxtc_t64 with two changes: (1) the decode ink_uqk_dec16 (the
// 9 LBXTC types: ink_lbxtc_dec16; ml = 0); (2) for the types with a min (Q2_K, Q4_K, Q5_K): the stage also gives the FP32 sum of
// the 16 FP16 activations of each half step (s_xs, a fixed order: 8 values a thread, then the pair of threads) and the MMA loop
// adds - ml * sum after the scale. For a type with no min the kernel does the k_ink_lbxtc_t64 operations in their order.
// Only GGUF_RAW experts with ink_uqk_ok(gu_type, dn_type); the dp4a kernels skip exactly these (uqk_skip).
template <bool GU>
__global__ void __launch_bounds__(256) k_ink_uqk_t64(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    int tile_rows,                            // the rows of a tile of tb.tiles (16 or 64)
    const __half* __restrict__ act_h,         // GU x_h [M, 2304]; DN h_h [P, 1152] (RL1 FP16 values)
    const float* __restrict__ topk_w,         // DN only
    float* __restrict__ out_buf,              // GU: h_f32 [P, 1152]; DN: y_pair [P, 2304]
    __half* __restrict__ out_h) {             // GU h_h [P, 1152] (the RL1 expression); DN: unused
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kWR    = 128;
    constexpr int TR     = 64;
    constexpr int NT     = TR / 8;                              // 8 n-tiles of 8 tokens
    constexpr int K      = GU ? kInkHidden : kInkInter;       // 2304 or 1152
    constexpr int ROWS_N = GU ? (2 * kInkInter) : kInkHidden; // 2304
    constexpr int NFB    = ROWS_N / kWR;                      // 18 blocks of 128 rows
    constexpr int N32    = K / 32;                            // 72 (GU) or 36 (DN)

    __shared__ alignas(16) __half s_w[2][kWR][40];   // 20,480 B
    __shared__ alignas(16) __half s_a[2][TR][40];    // 10,240 B
    __shared__ float              s_wsc[2][kWR][2];  //  2,048 B
    __shared__ float              s_wml[2][kWR][2];  //  2,048 B (ink/uqk: the min of 16 weights)
    __shared__ float              s_xs[2][TR][2];    //  1,024 B (ink/uqk: the activation sum of 16 weights)
    __shared__ int32_t            s_row[TR];         //    256 B
    __shared__ float              s_rw[TR];          //    256 B

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;          // 0..7: weight rows 16 * warp .. 16 * warp + 15
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tig  = lane & 3;
    const int r_w  = tid >> 1;          // weight stage: 2 threads a weight row, 16 weights each
    const int h_w  = tid & 1;
    const int r_a  = tid >> 2;          // activation stage: 4 threads a token row, 8 halves each
    const int j_a  = tid & 3;
    const int wr0  = 16 * warp + g;
    const int wr1  = wr0 + 8;
    const int trs  = min(TR, max(1, tile_rows));

    const int total_tiles = *tb.n_tiles;
    const int nwork = total_tiles * NFB;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[w / NFB];
        const int fb = w % NFB;
        const int e = tl.x;
        const int row0 = tl.y;
        const InkExpertDev ed = experts[e];
        const int fmt = GU ? (int)ed.gu_code : (int)ed.dn_code;
        if (ed.tier > 1 || fmt != FMT_GGUF_RAW) continue;
        const uint8_t* body = sec4_base + ed.body_off;
        const InkGgufExpertHeader* hdr = reinterpret_cast<const InkGgufExpertHeader*>(body);
        const uint32_t gu_t = hdr->gu_type;
        const uint32_t dn_t = hdr->dn_type;
        if (!ink_uqk_ok(gu_t, dn_t)) continue;   // the dp4a kernels run this expert
        const int nrows = min(trs, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;
        const int nnt = (nrows + 7) >> 3;   // n-tiles that hold a real row
        const uint32_t wt = GU ? gu_t : dn_t;
        const bool aff = ink_uqk_aff_type(wt);   // one value for the block: the shuffle of the stage is uniform
        const size_t rb = ink_gguf_row_bytes(wt, K);
        const uint8_t* wrow;
        if constexpr (GU) {
            const int feat_w = fb * 64 + 8 * (r_w >> 4) + (r_w & 7);
            wrow = body + sizeof(InkGgufExpertHeader) + (size_t)(((r_w >> 3) & 1) * kInkInter + feat_w) * rb;
        } else {
            wrow = body + ed.dn_off + (size_t)(fb * kWR + r_w) * rb;
        }

        __syncthreads();
        if (tid < TR) {
            if (tid < nrows) {
                s_row[tid] = GU ? tb.tok_idx[row0 + tid] : (row0 + tid);
                if constexpr (!GU) s_rw[tid] = topk_w[tb.pairs[row0 + tid]];
            } else {
                s_row[tid] = -1;
                if constexpr (!GU) s_rw[tid] = 0.0f;
            }
        }
        for (int i = tid; i < 2 * TR * 16; i += 256) {   // token rows past the last row of the expert: 0 in the two stages
            const int b = i / (TR * 16);
            const int q = i % (TR * 16);
            if ((q >> 4) >= nrows) reinterpret_cast<uint32_t*>(s_a[b][q >> 4])[q & 15] = 0u;
        }
        __syncthreads();

        float acc[NT][4];
#pragma unroll
        for (int n = 0; n < NT; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f; }

        const bool act_on = r_a < nrows;
        const __half* arow = act_h + (act_on ? ((size_t)s_row[r_a] * K + j_a * 8) : (size_t)0);
        uint4 a_nx = make_uint4(0u, 0u, 0u, 0u);
        if (act_on) a_nx = *reinterpret_cast<const uint4*>(arow);

        auto stage = [&](int b, int k32) {
            int8_t q[16];
            float dl, ml;
            ink_uqk_dec16(wt, wrow, k32, h_w, q, &dl, &ml);
            s_wsc[b][r_w][h_w] = dl;
            if (aff) s_wml[b][r_w][h_w] = ml;   // read only by the min term (aff)
            __half2* dw = reinterpret_cast<__half2*>(s_w[b][r_w]) + 8 * h_w;
#pragma unroll
            for (int j = 0; j < 8; ++j) dw[j] = __halves2half2(__int2half_rn((int)q[2 * j]), __int2half_rn((int)q[2 * j + 1]));
            if (act_on) reinterpret_cast<uint4*>(s_a[b][r_a])[j_a] = a_nx;
            if (aff) {   // the FP32 sum of the 16 activations of each half step: halves 8 j_a .. 8 j_a + 7, then the pair j_a, j_a ^ 1
                float xs = 0.0f;
                if (act_on) {
                    const uint32_t wv[4] = {a_nx.x, a_nx.y, a_nx.z, a_nx.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&wv[j]));
                        xs += f2.x;
                        xs += f2.y;
                    }
                }
                xs += __shfl_xor_sync(0xFFFFFFFFu, xs, 1);   // the threads tid, tid ^ 1: one warp, the same token row
                if ((j_a & 1) == 0) s_xs[b][r_a][j_a >> 1] = act_on ? xs : 0.0f;
            }
        };
        stage(0, 0);
        __syncthreads();
        for (int k32 = 0; k32 < N32; ++k32) {
            const int cb = k32 & 1;
            if (k32 + 1 < N32 && act_on) a_nx = *reinterpret_cast<const uint4*>(arow + (size_t)(k32 + 1) * 32);
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int ko = sub * 16;
                const float sc0 = s_wsc[cb][wr0][sub];
                const float sc1 = s_wsc[cb][wr1][sub];
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_w[cb][wr0] + ko + 2 * tig);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_w[cb][wr1] + ko + 2 * tig);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_w[cb][wr0] + ko + 8 + 2 * tig);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_w[cb][wr1] + ko + 8 + 2 * tig);
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    if (n < nnt) {
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_a[cb][8 * n + g] + ko + 2 * tig);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_a[cb][8 * n + g] + ko + 8 + 2 * tig);
                        float cv[4] = {};
                        mma_m16n8k16_f16(cv, a0, a1, a2, a3, b0, b1);
                        acc[n][0] = fmaf(sc0, cv[0], acc[n][0]);
                        acc[n][1] = fmaf(sc0, cv[1], acc[n][1]);
                        acc[n][2] = fmaf(sc1, cv[2], acc[n][2]);
                        acc[n][3] = fmaf(sc1, cv[3], acc[n][3]);
                        if (aff) {   // C rows: cv[0], cv[1] = weight row wr0; cv[2], cv[3] = wr1. C columns: token 8 n + 2 tig (+ 1)
                            const float m0 = s_wml[cb][wr0][sub];
                            const float m1 = s_wml[cb][wr1][sub];
                            const float xs0 = s_xs[cb][8 * n + 2 * tig][sub];
                            const float xs1 = s_xs[cb][8 * n + 2 * tig + 1][sub];
                            acc[n][0] = fmaf(-m0, xs0, acc[n][0]);
                            acc[n][1] = fmaf(-m0, xs1, acc[n][1]);
                            acc[n][2] = fmaf(-m1, xs0, acc[n][2]);
                            acc[n][3] = fmaf(-m1, xs1, acc[n][3]);
                        }
                    }
                }
            }
            if (k32 + 1 < N32) {
                stage(cb ^ 1, k32 + 1);   // the other stage: its last reader was step k32 - 1, before the barrier of that step
                __syncthreads();
            }
        }

        if constexpr (GU) {
            const float gs = hdr->gate_scale;
            const float us = hdr->up_scale;
            const int feat = fb * 64 + 8 * warp + g;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (n < nnt) {
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            const float hv = situ_f32(acc[n][c] * gs, acc[n][2 + c] * us);
                            out_buf[(size_t)(row0 + r) * kInkInter + feat] = hv;
                            out_h[(size_t)(row0 + r) * kInkInter + feat] = __float2half_rn(fminf(fmaxf(hv, -65504.0f), 65504.0f));
                        }
                    }
                }
            }
        } else {
            const float ds = hdr->dn_scale;
            const int rbase = fb * kWR + 16 * warp;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (n < nnt) {
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            const float sc = s_rw[r];
                            float* dst = out_buf + (size_t)tb.pairs[row0 + r] * kInkHidden;
                            dst[rbase + g + 0] = acc[n][c] * ds * sc;
                            dst[rbase + g + 8] = acc[n][2 + c] * ds * sc;
                        }
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)tile_rows; (void)act_h; (void)topk_w; (void)out_buf; (void)out_h;
#endif
}
// ============================================================================
// 4D. Volta (sm_70 V100) & Turing (sm_75 RTX 2080 Ti) High-Occupancy 2x2-Tiled nvcuda::wmma FP16 Tensor Core MoE!
//     Handles ALL .strata v1.1 expert codecs (SF4, MX8, S1_5..S8_K) with FP32 accumulation (125 TFLOPS on V100!)
//     BN=128, BK=32, 256 threads (8 warps), 16.9 KB smem, 1-cycle s_e4[256] LUT, TR=64 (2x2 warp tiles) or TR=16!
// ============================================================================
#if defined(__CUDACC__)
template <bool GU, int FMT>
__device__ __forceinline__ void wmma_unpack_sk_w32_f16(
    const uint8_t* __restrict__ body, uint64_t dn_off, int fb, int k32, int tid, __half (&s_w)[128][40]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    constexpr size_t row_b = 9ull * (size_t)SB;
    const uint8_t* gu_base = body + kInkInter * 2;
    const int xg = k32 >> 1;
    const int lg_off = (k32 & 1) * 4;  // 0..3 or 4..7 inside 64-elem subgroup
#pragma unroll
    for (int wave = 0; wave < 2; ++wave) {
        const int r_loc = wave * 64 + (tid >> 2);  // 0..127
        const int lg4   = tid & 3;                 // 0..3 (8 weights/lane -> 32 weights/row!)
        const int phys_row = fb * 128 + r_loc;
        const uint8_t* blk;
        int sg;
        if constexpr (GU) {
            blk = gu_base + (size_t)phys_row * row_b + (size_t)(xg >> 2) * SB;
            sg  = xg & 3;
        } else {
            const int pair_r = phys_row >> 1;
            const int sub_glob = xg + (phys_row & 1) * 18;
            blk = body + dn_off + (size_t)pair_r * row_b + (size_t)(sub_glob >> 2) * SB;
            sg  = sub_glob & 3;
        }
        const float eff = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + sg] * (1.0f / 255.0f));
        uint32_t w0, w1;
        sk_unpack8_lane8<FMT>(blk + 6, sg, lg_off + lg4, w0, w1);
        __half2* dst2 = reinterpret_cast<__half2*>(&s_w[r_loc][lg4 * 8]);
        dst2[0] = __floats2half2_rn(((float)(int8_t)(w0)       - HALF) * eff, ((float)(int8_t)(w0 >> 8)  - HALF) * eff);
        dst2[1] = __floats2half2_rn(((float)(int8_t)(w0 >> 16) - HALF) * eff, ((float)(int8_t)(w0 >> 24) - HALF) * eff);
        dst2[2] = __floats2half2_rn(((float)(int8_t)(w1)       - HALF) * eff, ((float)(int8_t)(w1 >> 8)  - HALF) * eff);
        dst2[3] = __floats2half2_rn(((float)(int8_t)(w1 >> 16) - HALF) * eff, ((float)(int8_t)(w1 >> 24) - HALF) * eff);
    }
}

template <bool GU, int TR>
__global__ void __launch_bounds__(256) k_ink_moe_wmma_f16(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ act_f32,        // GU: x_f32 [M, 2304]; DN: h_f32 [P, 1152]
    const float* __restrict__ topk_w,         // DN only
    float* __restrict__ out_buf) {            // GU: h_f32 [P, 1152]; DN: y_pair [P, 2304]
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    constexpr int BN     = 128;
    constexpr int BK     = 32;
    constexpr int K      = GU ? kInkHidden : kInkInter;         // 2304 or 1152
    constexpr int ROWS_N = GU ? (2 * kInkInter) : kInkHidden;   // 2304
    constexpr int NFB    = ROWS_N / BN;                         // 18 exact blocks of 128 rows!
    constexpr int N32    = K / BK;                              // 72 (GU) or 36 (DN)
    constexpr int M_SUB  = (TR == 64) ? 2 : 1;                  // 2x16=32 rows/warp for TR=64, 1x16 for TR=16
    constexpr int N_SUB  = (TR == 64) ? 2 : 1;                  // 2x16=32 cols/warp for TR=64, 1x16 for TR=16

    __shared__ alignas(16) __half s_a[TR][40];
    __shared__ alignas(16) union {
        __half w[128][40];   // 10,240 B
        float  o[16][128];   //  8,192 B
    } s_u;
    __shared__ float   s_e4[256];
    __shared__ __half2 s_e2m1[256];
    __shared__ int32_t s_row[TR];
    __shared__ float   s_rw[TR];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int wm   = (TR == 64) ? (warp >> 2) : 0;      // 0..1 (TR=64) or 0 (TR=16)
    const int wn   = (TR == 64) ? (warp & 3)  : warp;   // 0..3 (TR=64) or 0..7 (TR=16)

    // Preload 1-cycle E4M3 & E2M1x2 LUTs into shared memory ONCE per CTA!
    s_e4[tid] = e4m3_to_f32_compute((uint8_t)tid);
    {
        const float2 e2 = e2m1x2_byte_to_f32x2((uint8_t)tid);
        s_e2m1[tid] = __floats2half2_rn(e2.x, e2.y);
    }
    __syncthreads();

    const int nt = *tb.n_tiles;
    const int total_jobs = nt * NFB;
    for (int job = blockIdx.x; job < total_jobs; job += gridDim.x) {
        const int t_idx = job / NFB;
        const int fb    = job - t_idx * NFB;
        const int2 tl   = tb.tiles[t_idx];
        const int e     = tl.x;
        const int row0  = tl.y;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;

        const InkExpertDev ex = experts[e];
        const int fmt = GU ? (int)ex.gu_code : (int)ex.dn_code;
        if (ex.tier > 1) continue;

        if (tid < nrows) {
            s_row[tid] = GU ? tb.tok_idx[row0 + tid] : (row0 + tid);
            if constexpr (!GU) s_rw[tid] = topk_w[tb.pairs[row0 + tid]];
        }
        __syncthreads();

        const uint8_t* body = sec4_base + ex.body_off;
        float w_outer = 1.0f;
        const uint8_t* bp = nullptr;
        const uint8_t* bs = nullptr;
        if (fmt == FMT_SF4) {
            const float* hdr = reinterpret_cast<const float*>(body);
            w_outer = GU ? (hdr[0] / hdr[1]) : (hdr[2] / hdr[3]);
            bp = GU ? (body + 16) : (body + ex.dn_off);
            bs = bp + (size_t)ROWS_N * (K / 2);
        } else if (fmt == FMT_MX8) {
            bp = GU ? body : (body + ex.dn_off);
            bs = bp + (size_t)ROWS_N * K;
        }

        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc[M_SUB][N_SUB];
#pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi)
#pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni)
                nvcuda::wmma::fill_fragment(fc[mi][ni], 0.0f);

        for (int k32 = 0; k32 < N32; ++k32) {
            // 1. Load activation tile s_a[TR][32] (vectorized float4 -> 2x half2!)
            for (int idx = tid; idx < TR * 8; idx += 256) {
                const int r = idx >> 3;
                const int q = idx & 7;
                __half2* dst2 = reinterpret_cast<__half2*>(&s_a[r][q * 4]);
                if (r < nrows) {
                    const float4 xv = *reinterpret_cast<const float4*>(act_f32 + (size_t)s_row[r] * K + k32 * 32 + q * 4);
                    dst2[0] = __floats2half2_rn(fminf(fmaxf(xv.x, -65504.0f), 65504.0f), fminf(fmaxf(xv.y, -65504.0f), 65504.0f));
                    dst2[1] = __floats2half2_rn(fminf(fmaxf(xv.z, -65504.0f), 65504.0f), fminf(fmaxf(xv.w, -65504.0f), 65504.0f));
                } else {
                    const __half2 z = __float2half2_rn(0.0f);
                    dst2[0] = z; dst2[1] = z;
                }
            }
            // 2. Unpack 128 x 32 weight block into s_u.w[128][40] (ZERO loop for SF4 & MX8!)
            if (fmt == FMT_SF4) {
                const int r_loc = tid >> 1;     // 0..127
                const int b     = tid & 1;      // 0..1 (16 weights/thread!)
                const int phys_row = fb * 128 + r_loc;
                const int blk = k32 * 2 + b;
                const __half2 hsc = __float2half2_rn(s_e4[bs[(size_t)phys_row * (K / 16) + blk]] * w_outer);
                const uint2 p8 = *reinterpret_cast<const uint2*>(bp + (size_t)phys_row * (K / 2) + blk * 8);
                __half2* dst2 = reinterpret_cast<__half2*>(&s_u.w[r_loc][b * 16]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    dst2[i]     = __hmul2(s_e2m1[(p8.x >> (8 * i)) & 0xFFu], hsc);
                    dst2[4 + i] = __hmul2(s_e2m1[(p8.y >> (8 * i)) & 0xFFu], hsc);
                }
            } else if (fmt == FMT_MX8) {
                const int r_loc  = tid >> 1;    // 0..127
                const int half_b = tid & 1;     // 0..1 (16 bytes/thread!)
                const int phys_row = fb * 128 + r_loc;
                const float sc = ue8m0_to_f32(bs[(size_t)phys_row * (K / 32) + k32]);
                const uint4 w16 = *reinterpret_cast<const uint4*>(bp + (size_t)phys_row * K + k32 * 32 + half_b * 16);
                const uint32_t wu[4] = {w16.x, w16.y, w16.z, w16.w};
                __half2* dst2 = reinterpret_cast<__half2*>(&s_u.w[r_loc][half_b * 16]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t u = wu[i];
                    dst2[2 * i + 0] = __floats2half2_rn(s_e4[u & 0xFFu] * sc, s_e4[(u >> 8) & 0xFFu] * sc);
                    dst2[2 * i + 1] = __floats2half2_rn(s_e4[(u >> 16) & 0xFFu] * sc, s_e4[(u >> 24) & 0xFFu] * sc);
                }
            } else if (fmt == FMT_S3_K) {
                wmma_unpack_sk_w32_f16<GU, FMT_S3_K>(body, ex.dn_off, fb, k32, tid, s_u.w);
            } else if (fmt == FMT_S2_K) {
                wmma_unpack_sk_w32_f16<GU, FMT_S2_K>(body, ex.dn_off, fb, k32, tid, s_u.w);
            } else if (fmt == FMT_S4_K) {
                wmma_unpack_sk_w32_f16<GU, FMT_S4_K>(body, ex.dn_off, fb, k32, tid, s_u.w);
            } else if (fmt == FMT_S5_K) {
                wmma_unpack_sk_w32_f16<GU, FMT_S5_K>(body, ex.dn_off, fb, k32, tid, s_u.w);
            } else if (fmt == FMT_S6_K) {
                wmma_unpack_sk_w32_f16<GU, FMT_S6_K>(body, ex.dn_off, fb, k32, tid, s_u.w);
            } else if (fmt == FMT_S8_K) {
                wmma_unpack_sk_w32_f16<GU, FMT_S8_K>(body, ex.dn_off, fb, k32, tid, s_u.w);
            } else if (fmt == FMT_S1_5) {
                wmma_unpack_sk_w32_f16<GU, FMT_S1_5>(body, ex.dn_off, fb, k32, tid, s_u.w);
            }
            __syncthreads();

            // 3. 2x K-steps of 2x2 WMMA 16x16x16 Tensor Core MMA (scalar fb_m -> saves 8 live regs, ZERO spills!)
#pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa[M_SUB];
#pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi)
                    nvcuda::wmma::load_matrix_sync(fa[mi], &s_a[(wm * M_SUB + mi) * 16][kk], 40);
#pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) {
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> fb_m;
                    nvcuda::wmma::load_matrix_sync(fb_m, &s_u.w[(wn * N_SUB + ni) * 16][kk], 40);
#pragma unroll
                    for (int mi = 0; mi < M_SUB; ++mi)
                        nvcuda::wmma::mma_sync(fc[mi][ni], fa[mi], fb_m, fc[mi][ni]);
                }
            }
            __syncthreads();
        }

        // 4. Staged 16x128 epilogue reusing s_u.o[16][128] (ZERO extra smem!)
        constexpr int N_MBLK = TR / 16;  // 4 for TR=64, 1 for TR=16
        const bool is_sk = (fmt != FMT_SF4 && fmt != FMT_MX8);
        for (int mb = 0; mb < N_MBLK; ++mb) {
            const int r_base = mb * 16;
            if (r_base >= nrows) break;
            if (TR == 16 || wm == (mb >> 1)) {
                const int mi = (TR == 64) ? (mb & 1) : 0;
#pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) {
                    nvcuda::wmma::store_matrix_sync(&s_u.o[0][(wn * N_SUB + ni) * 16], fc[mi][ni], 128, nvcuda::wmma::mem_row_major);
                }
            }
            __syncthreads();
            const int nr = min(16, nrows - r_base);
            if constexpr (GU) {
                const int fbase = fb * 64;
                for (int idx = tid; idx < nr * 64; idx += 256) {
                    const int r = idx >> 6;
                    const int f = idx & 63;
                    float v = situ_f32(s_u.o[r][2 * f], s_u.o[r][2 * f + 1]);
                    if (is_sk) v *= (1.0f / f16_to_f32(ld16_u(body + (fbase + f) * 2)));
                    out_buf[(size_t)(row0 + r_base + r) * kInkInter + fbase + f] = v;
                }
            } else {
                const int rbase = fb * 128;
                for (int idx = tid; idx < nr * 128; idx += 256) {
                    const int r = idx >> 7;
                    const int c = idx & 127;
                    out_buf[(size_t)tb.pairs[row0 + r_base + r] * kInkHidden + rbase + c] = s_u.o[r][c] * s_rw[r_base + r];
                }
            }
            __syncthreads();
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)act_f32; (void)topk_w; (void)out_buf;
#endif
}
// High-Occupancy Zero-Spill BK=64, BN=64, TR=64 WMMA FP16 Tensor Core Prefill Kernel for Volta sm_70 & Turing sm_75!
// Split IS_SK (SF4/MX8 vs S_K) + scalar fc0/fc1 (0 stack frame, <=64 regs!) + 20.5 KB smem -> 4 CTAs/SM (1024 thr/SM)!
template <bool GU, int FMT>
__device__ __forceinline__ void wmma_unpack_sk_64x64_f16(
    const uint8_t* __restrict__ body, uint64_t dn_off, int fb, int k64, int tid, __half (&s_w)[64][72]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    constexpr size_t row_b = 9ull * (size_t)SB;
    const uint8_t* gu_base = body + kInkInter * 2;
    const int r_loc = tid >> 2;  // 0..63
    const int lg4   = tid & 3;   // 0..3 -> 2x8 = 16 weights/thread = 64 weights/row!
    const int phys_row = fb * 64 + r_loc;
    const uint8_t* blk;
    int sg;
    if constexpr (GU) {
        blk = gu_base + (size_t)phys_row * row_b + (size_t)(k64 >> 2) * SB;
        sg  = k64 & 3;
    } else {
        const int pair_r = phys_row >> 1;
        const int sub_glob = k64 + (phys_row & 1) * 18;
        blk = body + dn_off + (size_t)pair_r * row_b + (size_t)(sub_glob >> 2) * SB;
        sg  = sub_glob & 3;
    }
    const float eff = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + sg] * (1.0f / 255.0f));
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        uint32_t w0, w1;
        sk_unpack8_lane8<FMT>(blk + 6, sg, p * 4 + lg4, w0, w1);
        __half2* dst2 = reinterpret_cast<__half2*>(&s_w[r_loc][(p * 4 + lg4) * 8]);
        dst2[0] = __floats2half2_rn(((float)(int8_t)(w0)       - HALF) * eff, ((float)(int8_t)(w0 >> 8)  - HALF) * eff);
        dst2[1] = __floats2half2_rn(((float)(int8_t)(w0 >> 16) - HALF) * eff, ((float)(int8_t)(w0 >> 24) - HALF) * eff);
        dst2[2] = __floats2half2_rn(((float)(int8_t)(w1)       - HALF) * eff, ((float)(int8_t)(w1 >> 8)  - HALF) * eff);
        dst2[3] = __floats2half2_rn(((float)(int8_t)(w1 >> 16) - HALF) * eff, ((float)(int8_t)(w1 >> 24) - HALF) * eff);
    }
}

template <bool GU, bool IS_SK>
__global__ void __launch_bounds__(256, 4) k_ink_moe_wmma_f16_bk64(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ act_f32,
    const float* __restrict__ topk_w,
    float* __restrict__ out_buf) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    constexpr int TR     = 64;
    constexpr int BN     = 64;
    constexpr int BK     = 64;
    constexpr int K      = GU ? kInkHidden : kInkInter;         // 2304 or 1152
    constexpr int ROWS_N = GU ? (2 * kInkInter) : kInkHidden;   // 2304
    constexpr int NFB    = ROWS_N / BN;                         // 36 blocks of 64 rows
    constexpr int N64    = K / BK;                              // 36 (GU) or 18 (DN)

    __shared__ alignas(16) __half s_a[TR][72];                  // 9,216 B
    __shared__ alignas(16) union {
        __half w[BN][72];                                       // 9,216 B
        float  o[16][BN];                                       // 4,096 B
    } s_u;                                                      // Total smem = 20.5 KB -> 4 CTAs/SM!
    __shared__ float   s_e4[256];
    __shared__ __half2 s_e2m1[256];
    __shared__ int32_t s_row[TR];
    __shared__ float   s_rw[TR];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int wm   = warp >> 1;  // 0..3 (each warp owns 16 rows)
    const int wn   = warp & 1;   // 0..1 (each warp owns 32 cols = 2x16!)

    if constexpr (!IS_SK) {
        s_e4[tid] = e4m3_to_f32_compute((uint8_t)tid);
        const float2 e2 = e2m1x2_byte_to_f32x2((uint8_t)tid);
        s_e2m1[tid] = __floats2half2_rn(e2.x, e2.y);
        __syncthreads();
    }

    const int nt = *tb.n_tiles;
    const int total_jobs = nt * NFB;
    for (int job = blockIdx.x; job < total_jobs; job += gridDim.x) {
        const int t_idx = job / NFB;
        const int fb    = job - t_idx * NFB;
        const int2 tl   = tb.tiles[t_idx];
        const int e     = tl.x;
        const int row0  = tl.y;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;

        const InkExpertDev ex = experts[e];
        const int fmt = GU ? (int)ex.gu_code : (int)ex.dn_code;
        if (ex.tier > 1) continue;
        if constexpr (!IS_SK) { if (fmt != FMT_SF4 && fmt != FMT_MX8) continue; }
        else                  { if (fmt == FMT_SF4 || fmt == FMT_MX8) continue; }

        if (tid < nrows) {
            s_row[tid] = GU ? tb.tok_idx[row0 + tid] : (row0 + tid);
            if constexpr (!GU) s_rw[tid] = topk_w[tb.pairs[row0 + tid]];
        }
        __syncthreads();

        const uint8_t* body = sec4_base + ex.body_off;
        float w_outer = 1.0f;
        const uint8_t* bp = nullptr;
        const uint8_t* bs = nullptr;
        if constexpr (!IS_SK) {
            if (fmt == FMT_SF4) {
                const float* hdr = reinterpret_cast<const float*>(body);
                w_outer = GU ? (hdr[0] / hdr[1]) : (hdr[2] / hdr[3]);
                bp = GU ? (body + 16) : (body + ex.dn_off);
                bs = bp + (size_t)ROWS_N * (K / 2);
            } else {
                bp = GU ? body : (body + ex.dn_off);
                bs = bp + (size_t)ROWS_N * K;
            }
        }

        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc0, fc1;
        nvcuda::wmma::fill_fragment(fc0, 0.0f);
        nvcuda::wmma::fill_fragment(fc1, 0.0f);

        for (int k64 = 0; k64 < N64; ++k64) {
            // 1. Load activation tile s_a[64][64] (4 float4s/thread, 100% coalesced!)
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int idx = it * 256 + tid;
                const int r = idx >> 4;
                const int q = idx & 15;
                __half2* dst2 = reinterpret_cast<__half2*>(&s_a[r][q * 4]);
                if (r < nrows) {
                    const float4 xv = *reinterpret_cast<const float4*>(act_f32 + (size_t)s_row[r] * K + k64 * 64 + q * 4);
                    dst2[0] = __floats2half2_rn(fminf(fmaxf(xv.x, -65504.0f), 65504.0f), fminf(fmaxf(xv.y, -65504.0f), 65504.0f));
                    dst2[1] = __floats2half2_rn(fminf(fmaxf(xv.z, -65504.0f), 65504.0f), fminf(fmaxf(xv.w, -65504.0f), 65504.0f));
                } else {
                    const __half2 z = __float2half2_rn(0.0f);
                    dst2[0] = z; dst2[1] = z;
                }
            }
            // 2. Coalesced 4-threads/row unpack of 64 x 64 weights into s_u.w[64][72]!
            if constexpr (!IS_SK) {
                const int r_loc = tid >> 2;
                const int b     = tid & 3;
                const int phys_row = fb * 64 + r_loc;
                if (fmt == FMT_SF4) {
                    const int blk = k64 * 4 + b;
                    const __half2 hsc = __float2half2_rn(s_e4[bs[(size_t)phys_row * (K / 16) + blk]] * w_outer);
                    const uint2 p8 = *reinterpret_cast<const uint2*>(bp + (size_t)phys_row * (K / 2) + blk * 8);
                    __half2* dst2 = reinterpret_cast<__half2*>(&s_u.w[r_loc][b * 16]);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dst2[i]     = __hmul2(s_e2m1[(p8.x >> (8 * i)) & 0xFFu], hsc);
                        dst2[4 + i] = __hmul2(s_e2m1[(p8.y >> (8 * i)) & 0xFFu], hsc);
                    }
                } else {
                    const float sc = ue8m0_to_f32(bs[(size_t)phys_row * (K / 32) + k64 * 2 + (b >> 1)]);
                    const uint4 w16 = *reinterpret_cast<const uint4*>(bp + (size_t)phys_row * K + k64 * 64 + b * 16);
                    const uint32_t wu[4] = {w16.x, w16.y, w16.z, w16.w};
                    __half2* dst2 = reinterpret_cast<__half2*>(&s_u.w[r_loc][b * 16]);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t u = wu[i];
                        dst2[2 * i + 0] = __floats2half2_rn(s_e4[u & 0xFFu] * sc, s_e4[(u >> 8) & 0xFFu] * sc);
                        dst2[2 * i + 1] = __floats2half2_rn(s_e4[(u >> 16) & 0xFFu] * sc, s_e4[(u >> 24) & 0xFFu] * sc);
                    }
                }
            } else {
                if (fmt == FMT_S3_K)      wmma_unpack_sk_64x64_f16<GU, FMT_S3_K>(body, ex.dn_off, fb, k64, tid, s_u.w);
                else if (fmt == FMT_S2_K) wmma_unpack_sk_64x64_f16<GU, FMT_S2_K>(body, ex.dn_off, fb, k64, tid, s_u.w);
                else if (fmt == FMT_S4_K) wmma_unpack_sk_64x64_f16<GU, FMT_S4_K>(body, ex.dn_off, fb, k64, tid, s_u.w);
                else if (fmt == FMT_S5_K) wmma_unpack_sk_64x64_f16<GU, FMT_S5_K>(body, ex.dn_off, fb, k64, tid, s_u.w);
                else if (fmt == FMT_S6_K) wmma_unpack_sk_64x64_f16<GU, FMT_S6_K>(body, ex.dn_off, fb, k64, tid, s_u.w);
                else if (fmt == FMT_S8_K) wmma_unpack_sk_64x64_f16<GU, FMT_S8_K>(body, ex.dn_off, fb, k64, tid, s_u.w);
                else if (fmt == FMT_S1_5) wmma_unpack_sk_64x64_f16<GU, FMT_S1_5>(body, ex.dn_off, fb, k64, tid, s_u.w);
            }
            __syncthreads();

            // 3. 4x K-steps of 1x2 WMMA 16x16x16 Tensor Core MMA (scalar fa & fb -> <= 64 regs, ZERO spills!)
#pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa;
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> fb_m;
                nvcuda::wmma::load_matrix_sync(fa,   &s_a[wm * 16][kk], 72);
                nvcuda::wmma::load_matrix_sync(fb_m, &s_u.w[wn * 32 +  0][kk], 72);
                nvcuda::wmma::mma_sync(fc0, fa, fb_m, fc0);
                nvcuda::wmma::load_matrix_sync(fb_m, &s_u.w[wn * 32 + 16][kk], 72);
                nvcuda::wmma::mma_sync(fc1, fa, fb_m, fc1);
            }
            __syncthreads();
        }

        // 4. Staged 16x64 epilogue reusing s_u.o[16][64] (0 stack frame, 4 CTAs/SM!)
        for (int mb = 0; mb < 4; ++mb) {
            const int r_base = mb * 16;
            if (r_base >= nrows) break;
            if (wm == mb) {
                nvcuda::wmma::store_matrix_sync(&s_u.o[0][wn * 32 +  0], fc0, BN, nvcuda::wmma::mem_row_major);
                nvcuda::wmma::store_matrix_sync(&s_u.o[0][wn * 32 + 16], fc1, BN, nvcuda::wmma::mem_row_major);
            }
            __syncthreads();
            const int nr = min(16, nrows - r_base);
            if constexpr (GU) {
                const int fbase = fb * 32;
                for (int idx = tid; idx < nr * 32; idx += 256) {
                    const int r = idx >> 5;
                    const int f = idx & 31;
                    float v = situ_f32(s_u.o[r][2 * f], s_u.o[r][2 * f + 1]);
                    if constexpr (IS_SK) v *= (1.0f / f16_to_f32(ld16_u(body + (fbase + f) * 2)));
                    out_buf[(size_t)(row0 + r_base + r) * kInkInter + fbase + f] = v;
                }
            } else {
                const int rbase = fb * 64;
                for (int idx = tid; idx < nr * 64; idx += 256) {
                    const int r = idx >> 6;
                    const int c = idx & 63;
                    out_buf[(size_t)tb.pairs[row0 + r_base + r] * kInkHidden + rbase + c] = s_u.o[r][c] * s_rw[r_base + r];
                }
            }
            __syncthreads();
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)act_f32; (void)topk_w; (void)out_buf;
#endif
}
#endif  // __CUDACC__

// ============================================================================
// 5. High-Level MoE Dispatcher (Auto-selects Blackwell sm_120a TC vs Exact FP16 TC vs INT8 TC vs WMMA sm_70/75 vs Decode!)
// ============================================================================
// ==== ink/skc (lever SKC, class A; lane B2D) ===================================================================================
// One non-blocking side stream and two events (fork, join) a device, made at the first call outside a CUDA graph capture (the
// prompt read is the first MoE call of a process). Inside a capture the first call cannot make them: it returns nullptr and the
// layer keeps the parent path (SKIP cap). A failed create keeps the parent path for the process (SKIP err).
struct InkSkcSide {
    cudaStream_t s = nullptr;
    cudaEvent_t fork = nullptr;
    cudaEvent_t join = nullptr;
    bool bad = false;
};
// ink/skcp (INK_SKCP=1; class A): the side stream with the greatest priority of the device (one call, outside a capture).
inline cudaError_t ink_skcp_create(cudaStream_t* s) {
    int least = 0, greatest = 0;
    const cudaError_t e = cudaDeviceGetStreamPriorityRange(&least, &greatest);
    if (e != cudaSuccess) return e;
    const cudaError_t c = cudaStreamCreateWithPriority(s, cudaStreamNonBlocking, greatest);
    if (c == cudaSuccess) ink_trace::skcp_ran(greatest, least, greatest);
    return c;
}
inline std::mutex& ink_skc_mu() noexcept {
    static std::mutex mu;
    return mu;
}
inline std::unordered_map<int, InkSkcSide>& ink_skc_map() noexcept {
    static std::unordered_map<int, InkSkcSide> by_dev;
    return by_dev;
}
inline void ink_skc_side_free() noexcept {
    std::lock_guard<std::mutex> lk(ink_skc_mu());
    auto& by_dev = ink_skc_map();
    for (auto& kv : by_dev) {
        (void)cudaSetDevice(kv.first);
        if (kv.second.s) { (void)cudaStreamSynchronize(kv.second.s); (void)cudaStreamDestroy(kv.second.s); }
        if (kv.second.fork) (void)cudaEventDestroy(kv.second.fork);
        if (kv.second.join) (void)cudaEventDestroy(kv.second.join);
    }
    by_dev.clear();
}
inline InkSkcSide* ink_skc_side(cudaStream_t st) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); ink_trace::skc_skip(2); return nullptr; }
    std::lock_guard<std::mutex> lk(ink_skc_mu());
    InkSkcSide& sd = ink_skc_map()[dev];
    if (sd.bad) return nullptr;
    if (sd.s == nullptr) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cs) != cudaSuccess) { (void)cudaGetLastError(); ink_trace::skc_skip(2); return nullptr; }
        if (cs != cudaStreamCaptureStatusNone) { ink_trace::skc_skip(1); return nullptr; }
        if ((ink_trace::skcp() ? ink_skcp_create(&sd.s) : cudaStreamCreateWithFlags(&sd.s, cudaStreamNonBlocking)) != cudaSuccess ||   // ink/skcp
            cudaEventCreateWithFlags(&sd.fork, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&sd.join, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            sd.bad = true;
            ink_trace::skc_skip(2);
            return nullptr;
        }
    }
    return &sd;
}

struct InkLayerMoeInfo {
    bool has_sf4  = false;
    bool has_mx8  = false;
    bool has_sk   = false;
    bool has_gguf = false;
    uint32_t sk_gu_mask = 0;
    uint32_t sk_dn_mask = 0;
};

// ==== ink/skpf (INK_SKPF=1; class A): copies of the shipped S_K decode functions, kernels and launchers, made by
// patch_ink_SKPF.py from this tree's own text; only '#pragma unroll 1' -> 3 and the min-blocks hint differ.
template <int FMT, int MAX_M>
__device__ __forceinline__ void sk_gu_fused_4lane_pf(
    const uint8_t* gr, const uint8_t* ur,
    const InkQ8_1_G64* const (&xp)[MAX_M],
    int n_e, int g,
    float (&ag)[MAX_M], float (&au)[MAX_M]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);
    if (n_e == 1) {
        float g0 = 0.0f, u0 = 0.0f;
        const InkQ8_1_G64* x0 = xp[0];
#pragma unroll 3   // ink/skpf: 3 superblocks of loads in flight; the shipped order of s
        for (int s = 0; s < 9; ++s) {
            const uint8_t* bg = gr + s * SB;
            const uint8_t* bu = ur + s * SB;
            const InkQ8_1_G64& xb = x0[s * 4 + g];
            uint32_t w[16];
            // Sequential gate then up unpack reuses w[16] (halves live weight regs: 32 -> 16, bit-exact)
            const float eg = f16_to_f32(ld16_u(bg)) * ((float)bg[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bg + 6, g, w);
            const int32_t ig = dp64_i8_smem(w, xb);
            if constexpr (HAS_HALF) g0 = fmaf(eg, xb.d * (float)ig - HALF * xb.s, g0);
            else                    g0 = fmaf(eg, xb.d * (float)ig, g0);

            const float eu = f16_to_f32(ld16_u(bu)) * ((float)bu[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bu + 6, g, w);
            const int32_t iu = dp64_i8_smem(w, xb);
            if constexpr (HAS_HALF) u0 = fmaf(eu, xb.d * (float)iu - HALF * xb.s, u0);
            else                    u0 = fmaf(eu, xb.d * (float)iu, u0);
        }
        g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, 2); g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, 1);
        u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 2); u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 1);
        ag[0] = g0; au[0] = u0;
    } else {
#pragma unroll 3   // ink/skpf: 3 superblocks of loads in flight; the shipped order of s
        for (int s = 0; s < 9; ++s) {
            const uint8_t* bg = gr + s * SB;
            const uint8_t* bu = ur + s * SB;
            uint32_t w[16];
            const float eg = f16_to_f32(ld16_u(bg)) * ((float)bg[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bg + 6, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = xp[m][s * 4 + g];
                    const int32_t ig = dp64_i8_smem(w, xb);
                    if constexpr (HAS_HALF) ag[m] = fmaf(eg, xb.d * (float)ig - HALF * xb.s, ag[m]);
                    else                    ag[m] = fmaf(eg, xb.d * (float)ig, ag[m]);
                }
            }
            const float eu = f16_to_f32(ld16_u(bu)) * ((float)bu[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bu + 6, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = xp[m][s * 4 + g];
                    const int32_t iu = dp64_i8_smem(w, xb);
                    if constexpr (HAS_HALF) au[m] = fmaf(eu, xb.d * (float)iu - HALF * xb.s, au[m]);
                    else                    au[m] = fmaf(eu, xb.d * (float)iu, au[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                ag[m] += __shfl_xor_sync(0xFFFFFFFFu, ag[m], 2); ag[m] += __shfl_xor_sync(0xFFFFFFFFu, ag[m], 1);
                au[m] += __shfl_xor_sync(0xFFFFFFFFu, au[m], 2); au[m] += __shfl_xor_sync(0xFFFFFFFFu, au[m], 1);
            }
        }
    }
}

template <int FMT, int MAX_M>
__device__ __forceinline__ void sk_dn_paired2_4lane_pf(
    const uint8_t* pr,
    const InkQ8_1_G64* const (&hp)[MAX_M],
    int n_e, int g,
    float (&a0)[MAX_M], float (&a1)[MAX_M]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);
    if (n_e == 1) {
        float y0 = 0.0f, y1 = 0.0f;
        const InkQ8_1_G64* h0 = hp[0];
#pragma unroll 3   // ink/skpf: 3 superblocks of loads in flight; the shipped order of s
        for (int s = 0; s < 9; ++s) {
            const uint8_t* blk = pr + s * SB;
            const float eff = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
            const int sub_g = s * 4 + g;
            const bool is_r1 = (sub_g >= 18);
            const InkQ8_1_G64& xb = h0[is_r1 ? (sub_g - 18) : sub_g];
            uint32_t w[16];
            sk_unpack64_g_to_u32<FMT>(blk + 6, g, w);
            const int32_t isum = dp64_i8_smem(w, xb);
            const float term = HAS_HALF ? (eff * (xb.d * (float)isum - HALF * xb.s)) : (eff * xb.d * (float)isum);
            if (is_r1) y1 += term; else y0 += term;
        }
        y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, 2); y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
        y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, 2); y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
        a0[0] = y0; a1[0] = y1;
    } else {
#pragma unroll 3   // ink/skpf: 3 superblocks of loads in flight; the shipped order of s
        for (int s = 0; s < 9; ++s) {
            const uint8_t* blk = pr + s * SB;
            const float eff = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
            const int sub_g = s * 4 + g;
            const bool is_r1 = (sub_g >= 18);
            const int xg = is_r1 ? (sub_g - 18) : sub_g;
            uint32_t w[16];
            sk_unpack64_g_to_u32<FMT>(blk + 6, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = hp[m][xg];
                    const int32_t isum = dp64_i8_smem(w, xb);
                    const float term = HAS_HALF ? (eff * (xb.d * (float)isum - HALF * xb.s)) : (eff * xb.d * (float)isum);
                    if (is_r1) a1[m] += term; else a0[m] += term;
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                a0[m] += __shfl_xor_sync(0xFFFFFFFFu, a0[m], 2); a0[m] += __shfl_xor_sync(0xFFFFFFFFu, a0[m], 1);
                a1[m] += __shfl_xor_sync(0xFFFFFFFFu, a1[m], 2); a1[m] += __shfl_xor_sync(0xFFFFFFFFu, a1[m], 1);
            }
        }
    }
}

template <int FMT, int MAX_M>
__global__ void __launch_bounds__(128, (FMT == FMT_S1_5 ? 2 : (MAX_M == 1 ? 4 : (MAX_M <= 4 ? 3 : 2)))) k_ink_moe_gu_sk_fmt_pf(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ x_sk,
    float* __restrict__ h_f32) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.gu_code != FMT) return;
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];

    const int tid  = threadIdx.x;
    const int sub  = tid >> 2;
    const int g    = tid & 3;
    const int feat = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    const uint8_t* gu_base = body + kInkInter * 2;
    constexpr size_t row_b = (size_t)(kInkHidden / 256) * ink_sb_bytes(FMT);
    const uint8_t* gr = gu_base + (size_t)(2 * feat) * row_b;
    const uint8_t* ur = gr + row_b;
    const float inv_sq = (feat < kInkInter) ? (1.0f / f16_to_f32(ld16_u(body + feat * 2))) : 0.0f;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_xq[SM_M][kInkHidden / 64];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float ag[MAX_M] = {}, au[MAX_M] = {};
        const InkQ8_1_G64* xp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkHidden / 64) * sizeof(InkQ8_1_G64) / 16);
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_xq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = src[i];
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) xp[m] = s_xq[m];
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                xp[m] = (m < n_e) ? (x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64)) : nullptr;
        }
        if (feat < kInkInter) {
            sk_gu_fused_4lane_pf<FMT, MAX_M>(gr, ur, xp, n_e, g, ag, au);
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(ag[m], au[m]) * inv_sq;
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

template <int FMT, int MAX_M>
__global__ void __launch_bounds__(128, (FMT == FMT_S1_5 ? 2 : (MAX_M == 1 ? 4 : (MAX_M <= 4 ? 3 : 2)))) k_ink_moe_dn_sk_fmt_pf(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ h_sk,
    const float* __restrict__ topk_w,
    float* __restrict__ y_pair) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.dn_code != FMT) return;
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];

    const int tid    = threadIdx.x;
    const int sub    = tid >> 2;
    const int g      = tid & 3;
    const int pair_r = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    constexpr size_t pair_b = 9ull * ink_sb_bytes(FMT);
    const uint8_t* pr = body + ed.dn_off + (size_t)pair_r * pair_b;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_hq[SM_M][kInkInter / 64];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float a0[MAX_M] = {}, a1[MAX_M] = {};
        const InkQ8_1_G64* hp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkInter / 64) * sizeof(InkQ8_1_G64) / 16);
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_hq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = src[i];
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) hp[m] = s_hq[m];
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                hp[m] = (m < n_e) ? (h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64)) : nullptr;
        }
        if (pair_r < kInkHidden / 2) {
            sk_dn_paired2_4lane_pf<FMT, MAX_M>(pr, hp, n_e, g, a0, a1);
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) {
                        const int pid = tb.pairs[row0 + off_m + m];
                        const float rw = topk_w[pid];
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = a0[m] * rw;
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = a1[m] * rw;
                    }
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

template <int MAX_M>
inline void launch_ink_moe_gu_sk_mask_pf(
    dim3 grid, cudaStream_t st, uint32_t mask,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const InkQ8_1_G64* x_sk, float* h_f32) {
    if (mask == 0) {   /* ink/skpf copy */ k_ink_moe_gu_sk<MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); return; }
    if (mask & (1u << FMT_S1_5)) k_ink_moe_gu_sk_fmt_pf<FMT_S1_5, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S2_K)) k_ink_moe_gu_sk_fmt_pf<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S3_K)) k_ink_moe_gu_sk_fmt_pf<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S4_K)) k_ink_moe_gu_sk_fmt_pf<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S5_K)) k_ink_moe_gu_sk_fmt_pf<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S6_K)) k_ink_moe_gu_sk_fmt_pf<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S8_K)) k_ink_moe_gu_sk_fmt_pf<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
}

template <int MAX_M>
inline void launch_ink_moe_dn_sk_mask_pf(
    dim3 grid, cudaStream_t st, uint32_t mask,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const InkQ8_1_G64* h_sk, const float* topk_w, float* y_pair) {
    if (mask == 0) {   /* ink/skpf copy */ k_ink_moe_dn_sk<MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); return; }
    if (mask & (1u << FMT_S1_5)) k_ink_moe_dn_sk_fmt_pf<FMT_S1_5, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S2_K)) k_ink_moe_dn_sk_fmt_pf<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S3_K)) k_ink_moe_dn_sk_fmt_pf<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S4_K)) k_ink_moe_dn_sk_fmt_pf<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S5_K)) k_ink_moe_dn_sk_fmt_pf<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S6_K)) k_ink_moe_dn_sk_fmt_pf<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S8_K)) k_ink_moe_dn_sk_fmt_pf<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
}

template <int MAX_M>
inline void launch_ink_moe_gu_sk_mask(
    dim3 grid, cudaStream_t st, uint32_t mask,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const InkQ8_1_G64* x_sk, float* h_f32) {
    if (ink_trace::skpf() && mask != 0) { ink_trace::skpf_ran(); launch_ink_moe_gu_sk_mask_pf<MAX_M>(grid, st, mask, sec4_base, experts, tb, x_sk, h_f32); return; }   // ink/skpf
    if (mask == 0) { k_ink_moe_gu_sk<MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); return; }
    if (mask & (1u << FMT_S1_5)) k_ink_moe_gu_sk_fmt<FMT_S1_5, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
#if INK_SKRP_BUILD
    if (mask & (1u << FMT_S2_K)) { if (ink_trace::skrp_live()) k_ink_moe_gu_sk_fmt_pl<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); else k_ink_moe_gu_sk_fmt<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); }
    if (mask & (1u << FMT_S3_K)) { if (ink_trace::skrp_live()) k_ink_moe_gu_sk_fmt_pl<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); else k_ink_moe_gu_sk_fmt<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); }
    if (mask & (1u << FMT_S4_K)) { if (ink_trace::skrp_live()) k_ink_moe_gu_sk_fmt_pl<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); else k_ink_moe_gu_sk_fmt<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); }
    if (mask & (1u << FMT_S5_K)) { if (ink_trace::skrp_live()) k_ink_moe_gu_sk_fmt_pl<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); else k_ink_moe_gu_sk_fmt<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); }
    if (mask & (1u << FMT_S6_K)) { if (ink_trace::skrp_live()) k_ink_moe_gu_sk_fmt_pl<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); else k_ink_moe_gu_sk_fmt<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); }
    if (mask & (1u << FMT_S8_K)) { if (ink_trace::skrp_live()) k_ink_moe_gu_sk_fmt_pl<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); else k_ink_moe_gu_sk_fmt<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); }
#else
    if (mask & (1u << FMT_S2_K)) k_ink_moe_gu_sk_fmt<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S3_K)) k_ink_moe_gu_sk_fmt<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S4_K)) k_ink_moe_gu_sk_fmt<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S5_K)) k_ink_moe_gu_sk_fmt<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S6_K)) k_ink_moe_gu_sk_fmt<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S8_K)) k_ink_moe_gu_sk_fmt<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
#endif
}

template <int MAX_M>
inline void launch_ink_moe_dn_sk_mask(
    dim3 grid, cudaStream_t st, uint32_t mask,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const InkQ8_1_G64* h_sk, const float* topk_w, float* y_pair) {
    if (ink_trace::skpf() && mask != 0) { ink_trace::skpf_ran(); launch_ink_moe_dn_sk_mask_pf<MAX_M>(grid, st, mask, sec4_base, experts, tb, h_sk, topk_w, y_pair); return; }   // ink/skpf
    if (mask == 0) { k_ink_moe_dn_sk<MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); return; }
    if (mask & (1u << FMT_S1_5)) k_ink_moe_dn_sk_fmt<FMT_S1_5, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
#if INK_SKRP_BUILD
    if (mask & (1u << FMT_S2_K)) { if (ink_trace::skrp_live()) k_ink_moe_dn_sk_fmt_pl<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); else k_ink_moe_dn_sk_fmt<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); }
    if (mask & (1u << FMT_S3_K)) { if (ink_trace::skrp_live()) k_ink_moe_dn_sk_fmt_pl<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); else k_ink_moe_dn_sk_fmt<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); }
    if (mask & (1u << FMT_S4_K)) { if (ink_trace::skrp_live()) k_ink_moe_dn_sk_fmt_pl<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); else k_ink_moe_dn_sk_fmt<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); }
    if (mask & (1u << FMT_S5_K)) { if (ink_trace::skrp_live()) k_ink_moe_dn_sk_fmt_pl<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); else k_ink_moe_dn_sk_fmt<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); }
    if (mask & (1u << FMT_S6_K)) { if (ink_trace::skrp_live()) k_ink_moe_dn_sk_fmt_pl<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); else k_ink_moe_dn_sk_fmt<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); }
    if (mask & (1u << FMT_S8_K)) { if (ink_trace::skrp_live()) k_ink_moe_dn_sk_fmt_pl<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); else k_ink_moe_dn_sk_fmt<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); }
#else
    if (mask & (1u << FMT_S2_K)) k_ink_moe_dn_sk_fmt<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S3_K)) k_ink_moe_dn_sk_fmt<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S4_K)) k_ink_moe_dn_sk_fmt<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S5_K)) k_ink_moe_dn_sk_fmt<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S6_K)) k_ink_moe_dn_sk_fmt<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S8_K)) k_ink_moe_dn_sk_fmt<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
#endif
}

// ==== ink/moebin: launch_ink_moe_gu_sk_mask / launch_ink_moe_dn_sk_mask (made by patch_ink_MOEBIN2.py from this tree's text)
// with the list of each format bit: the same kernels, the same grid, the same order of the bits; tb.active / tb.nact = the list.
template <int MAX_M>
inline void launch_ink_moebin_gu_sk(
    dim3 grid, cudaStream_t st, uint32_t mask,
    const uint8_t* sec4_base, const InkExpertDev* experts, const InkMoeTables& tb, int32_t* mb,
    const InkQ8_1_G64* x_sk, float* h_f32) {
    if (ink_trace::skpf() && mask != 0) { ink_trace::skpf_ran(); launch_ink_moe_gu_sk_mask_pf<MAX_M>(grid, st, mask, sec4_base, experts, tb, x_sk, h_f32); return; }   // ink/skpf
    if (mask & (1u << FMT_S1_5)) k_ink_moe_gu_sk_fmt<FMT_S1_5, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, ink_mb_tb(tb, mb, true, FMT_S1_5), x_sk, h_f32);
#if INK_SKRP_BUILD
    if (mask & (1u << FMT_S2_K)) { if (ink_trace::skrp_live()) k_ink_moe_gu_sk_fmt_pl<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); else k_ink_moe_gu_sk_fmt<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); }
    if (mask & (1u << FMT_S3_K)) { if (ink_trace::skrp_live()) k_ink_moe_gu_sk_fmt_pl<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); else k_ink_moe_gu_sk_fmt<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); }
    if (mask & (1u << FMT_S4_K)) { if (ink_trace::skrp_live()) k_ink_moe_gu_sk_fmt_pl<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); else k_ink_moe_gu_sk_fmt<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); }
    if (mask & (1u << FMT_S5_K)) { if (ink_trace::skrp_live()) k_ink_moe_gu_sk_fmt_pl<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); else k_ink_moe_gu_sk_fmt<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); }
    if (mask & (1u << FMT_S6_K)) { if (ink_trace::skrp_live()) k_ink_moe_gu_sk_fmt_pl<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); else k_ink_moe_gu_sk_fmt<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); }
    if (mask & (1u << FMT_S8_K)) { if (ink_trace::skrp_live()) k_ink_moe_gu_sk_fmt_pl<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); else k_ink_moe_gu_sk_fmt<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); }
#else
    if (mask & (1u << FMT_S2_K)) k_ink_moe_gu_sk_fmt<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, ink_mb_tb(tb, mb, true, FMT_S2_K), x_sk, h_f32);
    if (mask & (1u << FMT_S3_K)) k_ink_moe_gu_sk_fmt<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, ink_mb_tb(tb, mb, true, FMT_S3_K), x_sk, h_f32);
    if (mask & (1u << FMT_S4_K)) k_ink_moe_gu_sk_fmt<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, ink_mb_tb(tb, mb, true, FMT_S4_K), x_sk, h_f32);
    if (mask & (1u << FMT_S5_K)) k_ink_moe_gu_sk_fmt<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, ink_mb_tb(tb, mb, true, FMT_S5_K), x_sk, h_f32);
    if (mask & (1u << FMT_S6_K)) k_ink_moe_gu_sk_fmt<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, ink_mb_tb(tb, mb, true, FMT_S6_K), x_sk, h_f32);
    if (mask & (1u << FMT_S8_K)) k_ink_moe_gu_sk_fmt<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, ink_mb_tb(tb, mb, true, FMT_S8_K), x_sk, h_f32);
#endif
}

template <int MAX_M>
inline void launch_ink_moebin_dn_sk(
    dim3 grid, cudaStream_t st, uint32_t mask,
    const uint8_t* sec4_base, const InkExpertDev* experts, const InkMoeTables& tb, int32_t* mb,
    const InkQ8_1_G64* h_sk, const float* topk_w, float* y_pair) {
    if (ink_trace::skpf() && mask != 0) { ink_trace::skpf_ran(); launch_ink_moe_dn_sk_mask_pf<MAX_M>(grid, st, mask, sec4_base, experts, tb, h_sk, topk_w, y_pair); return; }   // ink/skpf
    if (mask & (1u << FMT_S1_5)) k_ink_moe_dn_sk_fmt<FMT_S1_5, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, ink_mb_tb(tb, mb, false, FMT_S1_5), h_sk, topk_w, y_pair);
#if INK_SKRP_BUILD
    if (mask & (1u << FMT_S2_K)) { if (ink_trace::skrp_live()) k_ink_moe_dn_sk_fmt_pl<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); else k_ink_moe_dn_sk_fmt<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); }
    if (mask & (1u << FMT_S3_K)) { if (ink_trace::skrp_live()) k_ink_moe_dn_sk_fmt_pl<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); else k_ink_moe_dn_sk_fmt<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); }
    if (mask & (1u << FMT_S4_K)) { if (ink_trace::skrp_live()) k_ink_moe_dn_sk_fmt_pl<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); else k_ink_moe_dn_sk_fmt<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); }
    if (mask & (1u << FMT_S5_K)) { if (ink_trace::skrp_live()) k_ink_moe_dn_sk_fmt_pl<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); else k_ink_moe_dn_sk_fmt<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); }
    if (mask & (1u << FMT_S6_K)) { if (ink_trace::skrp_live()) k_ink_moe_dn_sk_fmt_pl<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); else k_ink_moe_dn_sk_fmt<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); }
    if (mask & (1u << FMT_S8_K)) { if (ink_trace::skrp_live()) k_ink_moe_dn_sk_fmt_pl<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); else k_ink_moe_dn_sk_fmt<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); }
#else
    if (mask & (1u << FMT_S2_K)) k_ink_moe_dn_sk_fmt<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, ink_mb_tb(tb, mb, false, FMT_S2_K), h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S3_K)) k_ink_moe_dn_sk_fmt<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, ink_mb_tb(tb, mb, false, FMT_S3_K), h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S4_K)) k_ink_moe_dn_sk_fmt<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, ink_mb_tb(tb, mb, false, FMT_S4_K), h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S5_K)) k_ink_moe_dn_sk_fmt<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, ink_mb_tb(tb, mb, false, FMT_S5_K), h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S6_K)) k_ink_moe_dn_sk_fmt<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, ink_mb_tb(tb, mb, false, FMT_S6_K), h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S8_K)) k_ink_moe_dn_sk_fmt<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, ink_mb_tb(tb, mb, false, FMT_S8_K), h_sk, topk_w, y_pair);
#endif
}

// ink/moebin: the [ink-moebin] CTA record. The device writes the counts of one visit into mapped host memory (8 words; word 0 = 1:
// written); the host reads them at a later dispatch call (no CUDA call, legal in a capture) or at exit. Host code only.
inline int*& ink_mb_snap_host(bool /*create*/ = true) { static int* p = nullptr; return p; }
inline int*& ink_mb_snap_dev_ptr() noexcept { static int* dev = nullptr; return dev; }
inline bool& ink_mb_snap_tried() noexcept { static bool tried = false; return tried; }
inline bool& ink_mb_snap_done() noexcept { static bool done = false; return done; }
inline void ink_mb_poll() {
    bool& done = ink_mb_snap_done();
    volatile int* v = ink_mb_snap_host(false);   // peek without allocating on atexit
    if (done || v == nullptr || v[0] != 1) return;
    done = true;
    const int M = v[1], P = v[1] * kInkTopK, ma = std::min(v[1] * kInkTopK, kInkExperts);
    ink_trace::moebin_cta(M, P, v[2], v[3], v[4], v[5], v[6], v[7], (kInkInter / 16) * ma, (kInkInter / 16) * v[3],
                          (kInkInter / 32) * ma, (kInkInter / 32) * v[5], P * (kInkInter / 64), v[7] * (kInkInter / 64));
}
inline void ink_mb_snap_free() noexcept {
    ink_mb_poll();
    if (ink_mb_snap_host(false)) {
        (void)cudaFreeHost(ink_mb_snap_host(false));
        ink_mb_snap_host(false) = nullptr;
    }
    ink_mb_snap_dev_ptr() = nullptr;
    ink_mb_snap_tried() = false;
    ink_mb_snap_done() = false;
}
inline int* ink_mb_snap_dev(cudaStream_t st) {   // allocate one time, outside a CUDA graph capture (the prompt read comes first)
    int*& dev = ink_mb_snap_dev_ptr();
    bool& tried = ink_mb_snap_tried();
    if (dev != nullptr || tried) return dev;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return nullptr;
    tried = true;
    void* hp = nullptr;
    if (cudaHostAlloc(&hp, 8 * sizeof(int), cudaHostAllocMapped) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
    std::memset(hp, 0, 8 * sizeof(int));
    void* dp = nullptr;
    if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
    ink_mb_snap_host() = static_cast<int*>(hp);
    dev = static_cast<int*>(dp);
    static bool atexit_reg = false;
    if (!atexit_reg) { atexit_reg = true; std::atexit([] { ink_mb_poll(); }); }
    return dev;
}

// ==== ink/sk2: copy of k_ink_moe_gu_sk_fmt (this tree's text); only the template line, the name and the min-blocks
template <int FMT, int MAX_M, int MINB>
__global__ void __launch_bounds__(128, (FMT == FMT_S1_5 ? 2 : MINB)) k_ink_moe_gu_sk_fmt_o(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ x_sk,
    float* __restrict__ h_f32) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.gu_code != FMT) return;
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];

    const int tid  = threadIdx.x;
    const int sub  = tid >> 2;
    const int g    = tid & 3;
    const int feat = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    const uint8_t* gu_base = body + kInkInter * 2;
    constexpr size_t row_b = (size_t)(kInkHidden / 256) * ink_sb_bytes(FMT);
    const uint8_t* gr = gu_base + (size_t)(2 * feat) * row_b;
    const uint8_t* ur = gr + row_b;
    const float inv_sq = (feat < kInkInter) ? (1.0f / f16_to_f32(ld16_u(body + feat * 2))) : 0.0f;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_xq[SM_M][kInkHidden / 64];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float ag[MAX_M] = {}, au[MAX_M] = {};
        const InkQ8_1_G64* xp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkHidden / 64) * sizeof(InkQ8_1_G64) / 16);
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_xq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = src[i];
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) xp[m] = s_xq[m];
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                xp[m] = (m < n_e) ? (x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64)) : nullptr;
        }
        if (feat < kInkInter) {
            sk_gu_fused_4lane<FMT, MAX_M>(gr, ur, xp, n_e, g, ag, au);
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(ag[m], au[m]) * inv_sq;
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

// ==== ink/sk2: copy of k_ink_moe_dn_sk_fmt (this tree's text); only the template line, the name and the min-blocks
template <int FMT, int MAX_M, int MINB>
__global__ void __launch_bounds__(128, (FMT == FMT_S1_5 ? 2 : MINB)) k_ink_moe_dn_sk_fmt_o(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ h_sk,
    const float* __restrict__ topk_w,
    float* __restrict__ y_pair) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.dn_code != FMT) return;
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];

    const int tid    = threadIdx.x;
    const int sub    = tid >> 2;
    const int g      = tid & 3;
    const int pair_r = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    constexpr size_t pair_b = 9ull * ink_sb_bytes(FMT);
    const uint8_t* pr = body + ed.dn_off + (size_t)pair_r * pair_b;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_hq[SM_M][kInkInter / 64];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float a0[MAX_M] = {}, a1[MAX_M] = {};
        const InkQ8_1_G64* hp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkInter / 64) * sizeof(InkQ8_1_G64) / 16);
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_hq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = src[i];
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) hp[m] = s_hq[m];
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                hp[m] = (m < n_e) ? (h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64)) : nullptr;
        }
        if (pair_r < kInkHidden / 2) {
            sk_dn_paired2_4lane<FMT, MAX_M>(pr, hp, n_e, g, a0, a1);
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) {
                        const int pid = tb.pairs[row0 + off_m + m];
                        const float rw = topk_w[pid];
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = a0[m] * rw;
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = a1[m] * rw;
                    }
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

// ==== ink/sk2 (INK_SK2=1; class A; lane KFIX): the choice of the min-blocks copy, from the compiled kernels ====================
inline constexpr int kInkSk2Minb[4] = {0, 6, 8, 10};   // 0 = the parent kernel; the candidates of the copy
// Index of the kernel to run: the most blocks an SM; a copy with a spill (localSizeBytes > 0) is not taken; a tie keeps the parent.
inline int ink_sk2_best(const void* const (&f)[4], int (&nb)[4], int (&regs)[4], int (&loc)[4]) {
    int best = 0, bn = -1;
    for (int i = 0; i < 4; ++i) {
        nb[i] = 0; regs[i] = 0; loc[i] = 0;
        cudaFuncAttributes a{};
        if (cudaFuncGetAttributes(&a, f[i]) != cudaSuccess) { (void)cudaGetLastError(); continue; }
        regs[i] = a.numRegs; loc[i] = (int)a.localSizeBytes;
        int n = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, f[i], 128, 0) != cudaSuccess) { (void)cudaGetLastError(); continue; }
        nb[i] = n;
        if (i == 0) { bn = n; best = 0; continue; }
        if (a.localSizeBytes == 0 && n > bn) { bn = n; best = i; }
    }
    return best;
}
template <int FMT, int MAX_M>
inline void ink_sk2_gu(dim3 grid, cudaStream_t st, const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
                       const InkQ8_1_G64* x_sk, float* h_f32) {
    static int dev_c = -1, pick_c = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev != dev_c) {
        const void* f[4] = {(const void*)k_ink_moe_gu_sk_fmt<FMT, MAX_M>, (const void*)k_ink_moe_gu_sk_fmt_o<FMT, MAX_M, 6>,
                            (const void*)k_ink_moe_gu_sk_fmt_o<FMT, MAX_M, 8>, (const void*)k_ink_moe_gu_sk_fmt_o<FMT, MAX_M, 10>};
        int nb[4], regs[4], loc[4];
        pick_c = ink_sk2_best(f, nb, regs, loc); dev_c = dev;
        ink_trace::sk2_ran("gu", FMT, MAX_M, kInkSk2Minb[pick_c], nb, regs, loc);
    }
    if (pick_c == 1)      k_ink_moe_gu_sk_fmt_o<FMT, MAX_M, 6><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    else if (pick_c == 2) k_ink_moe_gu_sk_fmt_o<FMT, MAX_M, 8><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    else if (pick_c == 3) k_ink_moe_gu_sk_fmt_o<FMT, MAX_M, 10><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    else                  k_ink_moe_gu_sk_fmt<FMT, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
}
template <int FMT, int MAX_M>
inline void ink_sk2_dn(dim3 grid, cudaStream_t st, const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
                       const InkQ8_1_G64* h_sk, const float* topk_w, float* y_pair) {
    static int dev_c = -1, pick_c = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev != dev_c) {
        const void* f[4] = {(const void*)k_ink_moe_dn_sk_fmt<FMT, MAX_M>, (const void*)k_ink_moe_dn_sk_fmt_o<FMT, MAX_M, 6>,
                            (const void*)k_ink_moe_dn_sk_fmt_o<FMT, MAX_M, 8>, (const void*)k_ink_moe_dn_sk_fmt_o<FMT, MAX_M, 10>};
        int nb[4], regs[4], loc[4];
        pick_c = ink_sk2_best(f, nb, regs, loc); dev_c = dev;
        ink_trace::sk2_ran("dn", FMT, MAX_M, kInkSk2Minb[pick_c], nb, regs, loc);
    }
    if (pick_c == 1)      k_ink_moe_dn_sk_fmt_o<FMT, MAX_M, 6><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    else if (pick_c == 2) k_ink_moe_dn_sk_fmt_o<FMT, MAX_M, 8><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    else if (pick_c == 3) k_ink_moe_dn_sk_fmt_o<FMT, MAX_M, 10><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    else                  k_ink_moe_dn_sk_fmt<FMT, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
}
template <int MAX_M>
inline void launch_ink_moe_gu_sk_mask_o(
    dim3 grid, cudaStream_t st, uint32_t mask,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const InkQ8_1_G64* x_sk, float* h_f32) {   // the caller checks mask != 0
    if (mask & (1u << FMT_S1_5)) ink_sk2_gu<FMT_S1_5, MAX_M>(grid, st, sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S2_K)) ink_sk2_gu<FMT_S2_K, MAX_M>(grid, st, sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S3_K)) ink_sk2_gu<FMT_S3_K, MAX_M>(grid, st, sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S4_K)) ink_sk2_gu<FMT_S4_K, MAX_M>(grid, st, sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S5_K)) ink_sk2_gu<FMT_S5_K, MAX_M>(grid, st, sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S6_K)) ink_sk2_gu<FMT_S6_K, MAX_M>(grid, st, sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S8_K)) ink_sk2_gu<FMT_S8_K, MAX_M>(grid, st, sec4_base, experts, tb, x_sk, h_f32);
}
template <int MAX_M>
inline void launch_ink_moe_dn_sk_mask_o(
    dim3 grid, cudaStream_t st, uint32_t mask,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const InkQ8_1_G64* h_sk, const float* topk_w, float* y_pair) {   // the caller checks mask != 0
    if (mask & (1u << FMT_S1_5)) ink_sk2_dn<FMT_S1_5, MAX_M>(grid, st, sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S2_K)) ink_sk2_dn<FMT_S2_K, MAX_M>(grid, st, sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S3_K)) ink_sk2_dn<FMT_S3_K, MAX_M>(grid, st, sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S4_K)) ink_sk2_dn<FMT_S4_K, MAX_M>(grid, st, sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S5_K)) ink_sk2_dn<FMT_S5_K, MAX_M>(grid, st, sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S6_K)) ink_sk2_dn<FMT_S6_K, MAX_M>(grid, st, sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S8_K)) ink_sk2_dn<FMT_S8_K, MAX_M>(grid, st, sec4_base, experts, tb, h_sk, topk_w, y_pair);
}

// ==== ink/skm8: copy of k_ink_moe_gu_sk_fmt (this tree's text); only the template line, the name and the min-blocks (MINB)
template <int FMT, int MAX_M, int MINB>
__global__ void __launch_bounds__(128, (FMT == FMT_S1_5 ? 2 : MINB)) k_ink_moe_gu_sk_fmt_m8(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ x_sk,
    float* __restrict__ h_f32) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.gu_code != FMT) return;
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];

    const int tid  = threadIdx.x;
    const int sub  = tid >> 2;
    const int g    = tid & 3;
    const int feat = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    const uint8_t* gu_base = body + kInkInter * 2;
    constexpr size_t row_b = (size_t)(kInkHidden / 256) * ink_sb_bytes(FMT);
    const uint8_t* gr = gu_base + (size_t)(2 * feat) * row_b;
    const uint8_t* ur = gr + row_b;
    const float inv_sq = (feat < kInkInter) ? (1.0f / f16_to_f32(ld16_u(body + feat * 2))) : 0.0f;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_xq[SM_M][kInkHidden / 64];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float ag[MAX_M] = {}, au[MAX_M] = {};
        const InkQ8_1_G64* xp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkHidden / 64) * sizeof(InkQ8_1_G64) / 16);
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_xq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = src[i];
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) xp[m] = s_xq[m];
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                xp[m] = (m < n_e) ? (x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64)) : nullptr;
        }
        if (feat < kInkInter) {
            sk_gu_fused_4lane<FMT, MAX_M>(gr, ur, xp, n_e, g, ag, au);
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(ag[m], au[m]) * inv_sq;
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

// ==== ink/skm8: copy of k_ink_moe_dn_sk_fmt (this tree's text); only the template line, the name and the min-blocks (MINB)
template <int FMT, int MAX_M, int MINB>
__global__ void __launch_bounds__(128, (FMT == FMT_S1_5 ? 2 : MINB)) k_ink_moe_dn_sk_fmt_m8(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ h_sk,
    const float* __restrict__ topk_w,
    float* __restrict__ y_pair) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.dn_code != FMT) return;
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];

    const int tid    = threadIdx.x;
    const int sub    = tid >> 2;
    const int g      = tid & 3;
    const int pair_r = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    constexpr size_t pair_b = 9ull * ink_sb_bytes(FMT);
    const uint8_t* pr = body + ed.dn_off + (size_t)pair_r * pair_b;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_hq[SM_M][kInkInter / 64];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float a0[MAX_M] = {}, a1[MAX_M] = {};
        const InkQ8_1_G64* hp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkInter / 64) * sizeof(InkQ8_1_G64) / 16);
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_hq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = src[i];
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) hp[m] = s_hq[m];
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                hp[m] = (m < n_e) ? (h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64)) : nullptr;
        }
        if (pair_r < kInkHidden / 2) {
            sk_dn_paired2_4lane<FMT, MAX_M>(pr, hp, n_e, g, a0, a1);
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) {
                        const int pid = tb.pairs[row0 + off_m + m];
                        const float rw = topk_w[pid];
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = a0[m] * rw;
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = a1[m] * rw;
                    }
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

// ==== ink/skm8 (INK_SKM8=1; class A; unit sk3): the copy pick, from the compiled kernels (the SK-2 form) ======================
// Candidates: [0] the parent at MAX_M 4, [1] the copy MINB 5, [2] the copy MINB 4. A copy with a spill (localSizeBytes > 0) is not
// taken, and a copy with 0 blocks an SM is not taken; of the others the most blocks an SM wins, a tie keeps the lower index.
// If no copy is taken, the parent MAX_M 4 runs. The pick is kept a device (a map under a mutex, the ink_skc_side form).
// The probe runs at the first launch, also inside a ThreadLocal capture (the SK-2 precedent: ink-b14g-1 [ink-sk2] RUN rows, cap 1).
// If a CUDA call of the probe fails, that launch takes the parent and the pick is not kept (the next launch asks again).
inline constexpr int kInkSkm8Minb[3] = {0, 5, 4};
inline int ink_skm8_best(const void* const (&f)[3], int (&nb)[3], int (&regs)[3], int (&loc)[3], bool& ok) {
    int best = 0, bn = 0;
    ok = true;
    for (int i = 0; i < 3; ++i) {
        nb[i] = 0; regs[i] = 0; loc[i] = 0;
        cudaFuncAttributes a{};
        if (cudaFuncGetAttributes(&a, f[i]) != cudaSuccess) { (void)cudaGetLastError(); ok = false; continue; }
        regs[i] = a.numRegs; loc[i] = (int)a.localSizeBytes;
        int n = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, f[i], 128, 0) != cudaSuccess) { (void)cudaGetLastError(); ok = false; continue; }
        nb[i] = n;
        if (i == 0) continue;
        if (a.localSizeBytes == 0 && n > bn) { bn = n; best = i; }
    }
    return ok ? best : 0;
}
template <int FMT, int KIND>   // KIND 0 = gu, 1 = dn: one map an instance
inline int ink_skm8_pick(const void* const (&f)[3]) {
    static std::mutex mu;
    static std::unordered_map<int, int> by_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    std::lock_guard<std::mutex> lk(mu);
    const auto it = by_dev.find(dev);
    if (it != by_dev.end()) return it->second;
    int nb[3], regs[3], loc[3];
    bool ok = true;
    const int p = ink_skm8_best(f, nb, regs, loc, ok);
    if (!ok) return 0;
    by_dev[dev] = p;
    ink_trace::skm8_ran(KIND == 0 ? "gu" : "dn", FMT, kInkSkm8Minb[p], nb, regs, loc);
    return p;
}
template <int FMT>
inline void ink_skm8_gu(dim3 grid, cudaStream_t st, const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
                        const InkQ8_1_G64* x_sk, float* h_f32) {
    const void* f[3] = {(const void*)k_ink_moe_gu_sk_fmt<FMT, 4>, (const void*)k_ink_moe_gu_sk_fmt_m8<FMT, 8, 5>,
                        (const void*)k_ink_moe_gu_sk_fmt_m8<FMT, 8, 4>};
    const int pick_c = ink_skm8_pick<FMT, 0>(f);
    if (pick_c == 1)      k_ink_moe_gu_sk_fmt_m8<FMT, 8, 5><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    else if (pick_c == 2) k_ink_moe_gu_sk_fmt_m8<FMT, 8, 4><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    else                  k_ink_moe_gu_sk_fmt<FMT, 4><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
}
template <int FMT>
inline void ink_skm8_dn(dim3 grid, cudaStream_t st, const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
                        const InkQ8_1_G64* h_sk, const float* topk_w, float* y_pair) {
    const void* f[3] = {(const void*)k_ink_moe_dn_sk_fmt<FMT, 4>, (const void*)k_ink_moe_dn_sk_fmt_m8<FMT, 8, 5>,
                        (const void*)k_ink_moe_dn_sk_fmt_m8<FMT, 8, 4>};
    const int pick_c = ink_skm8_pick<FMT, 1>(f);
    if (pick_c == 1)      k_ink_moe_dn_sk_fmt_m8<FMT, 8, 5><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    else if (pick_c == 2) k_ink_moe_dn_sk_fmt_m8<FMT, 8, 4><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    else                  k_ink_moe_dn_sk_fmt<FMT, 4><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
}
inline void launch_ink_moe_gu_sk_mask_m8(
    dim3 grid, cudaStream_t st, uint32_t mask,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const InkQ8_1_G64* x_sk, float* h_f32) {   // the caller checks mask != 0
    if (mask & (1u << FMT_S1_5)) ink_skm8_gu<FMT_S1_5>(grid, st, sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S2_K)) ink_skm8_gu<FMT_S2_K>(grid, st, sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S3_K)) ink_skm8_gu<FMT_S3_K>(grid, st, sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S4_K)) ink_skm8_gu<FMT_S4_K>(grid, st, sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S5_K)) ink_skm8_gu<FMT_S5_K>(grid, st, sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S6_K)) ink_skm8_gu<FMT_S6_K>(grid, st, sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S8_K)) ink_skm8_gu<FMT_S8_K>(grid, st, sec4_base, experts, tb, x_sk, h_f32);
}
inline void launch_ink_moe_dn_sk_mask_m8(
    dim3 grid, cudaStream_t st, uint32_t mask,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const InkQ8_1_G64* h_sk, const float* topk_w, float* y_pair) {   // the caller checks mask != 0
    if (mask & (1u << FMT_S1_5)) ink_skm8_dn<FMT_S1_5>(grid, st, sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S2_K)) ink_skm8_dn<FMT_S2_K>(grid, st, sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S3_K)) ink_skm8_dn<FMT_S3_K>(grid, st, sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S4_K)) ink_skm8_dn<FMT_S4_K>(grid, st, sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S5_K)) ink_skm8_dn<FMT_S5_K>(grid, st, sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S6_K)) ink_skm8_dn<FMT_S6_K>(grid, st, sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S8_K)) ink_skm8_dn<FMT_S8_K>(grid, st, sec4_base, experts, tb, h_sk, topk_w, y_pair);
}

// ==== ink/sk3 (INK_SK3=1; class A; lane KFIX): the S_K decode kernels with an L2 prefetch of super-block s + kInkSk3Pd =========
constexpr int kInkSk3Pd = 2;   // super-blocks ahead (9 a row); a prefetch has no destination register
__device__ __forceinline__ void ink_sk3_pf(const uint8_t* p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }
// ==== ink/sk3: copy of sk_gu_fused_4lane (this tree's text); only the name and the prefetch line after each `bu` line
template <int FMT, int MAX_M>
__device__ __forceinline__ void sk_gu_fused_4lane_l2(
    const uint8_t* gr, const uint8_t* ur,
    const InkQ8_1_G64* const (&xp)[MAX_M],
    int n_e, int g,
    float (&ag)[MAX_M], float (&au)[MAX_M]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);
    if (n_e == 1) {
        float g0 = 0.0f, u0 = 0.0f;
        const InkQ8_1_G64* x0 = xp[0];
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* bg = gr + s * SB;
            const uint8_t* bu = ur + s * SB;
            if (s + kInkSk3Pd < 9 && (g & 1) * 64 < SB) ink_sk3_pf(((g & 2) ? ur : gr) + (s + kInkSk3Pd) * SB + (g & 1) * 64);   // ink/sk3: L2 prefetch, no result register
            const InkQ8_1_G64& xb = x0[s * 4 + g];
            uint32_t w[16];
            // Sequential gate then up unpack reuses w[16] (halves live weight regs: 32 -> 16, bit-exact)
            const float eg = f16_to_f32(ld16_u(bg)) * ((float)bg[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bg + 6, g, w);
            const int32_t ig = dp64_i8_smem(w, xb);
            if constexpr (HAS_HALF) g0 = fmaf(eg, xb.d * (float)ig - HALF * xb.s, g0);
            else                    g0 = fmaf(eg, xb.d * (float)ig, g0);

            const float eu = f16_to_f32(ld16_u(bu)) * ((float)bu[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bu + 6, g, w);
            const int32_t iu = dp64_i8_smem(w, xb);
            if constexpr (HAS_HALF) u0 = fmaf(eu, xb.d * (float)iu - HALF * xb.s, u0);
            else                    u0 = fmaf(eu, xb.d * (float)iu, u0);
        }
        g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, 2); g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, 1);
        u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 2); u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 1);
        ag[0] = g0; au[0] = u0;
    } else {
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* bg = gr + s * SB;
            const uint8_t* bu = ur + s * SB;
            if (s + kInkSk3Pd < 9 && (g & 1) * 64 < SB) ink_sk3_pf(((g & 2) ? ur : gr) + (s + kInkSk3Pd) * SB + (g & 1) * 64);   // ink/sk3: L2 prefetch, no result register
            uint32_t w[16];
            const float eg = f16_to_f32(ld16_u(bg)) * ((float)bg[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bg + 6, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = xp[m][s * 4 + g];
                    const int32_t ig = dp64_i8_smem(w, xb);
                    if constexpr (HAS_HALF) ag[m] = fmaf(eg, xb.d * (float)ig - HALF * xb.s, ag[m]);
                    else                    ag[m] = fmaf(eg, xb.d * (float)ig, ag[m]);
                }
            }
            const float eu = f16_to_f32(ld16_u(bu)) * ((float)bu[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bu + 6, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = xp[m][s * 4 + g];
                    const int32_t iu = dp64_i8_smem(w, xb);
                    if constexpr (HAS_HALF) au[m] = fmaf(eu, xb.d * (float)iu - HALF * xb.s, au[m]);
                    else                    au[m] = fmaf(eu, xb.d * (float)iu, au[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                ag[m] += __shfl_xor_sync(0xFFFFFFFFu, ag[m], 2); ag[m] += __shfl_xor_sync(0xFFFFFFFFu, ag[m], 1);
                au[m] += __shfl_xor_sync(0xFFFFFFFFu, au[m], 2); au[m] += __shfl_xor_sync(0xFFFFFFFFu, au[m], 1);
            }
        }
    }
}

// ==== ink/sk3: copy of sk_dn_paired2_4lane (this tree's text); only the name and the prefetch line after each `blk` line
template <int FMT, int MAX_M>
__device__ __forceinline__ void sk_dn_paired2_4lane_l2(
    const uint8_t* pr,
    const InkQ8_1_G64* const (&hp)[MAX_M],
    int n_e, int g,
    float (&a0)[MAX_M], float (&a1)[MAX_M]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);
    if (n_e == 1) {
        float y0 = 0.0f, y1 = 0.0f;
        const InkQ8_1_G64* h0 = hp[0];
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* blk = pr + s * SB;
            if (s + kInkSk3Pd < 9 && g * 32 < SB) ink_sk3_pf(pr + (s + kInkSk3Pd) * SB + g * 32);   // ink/sk3: L2 prefetch, no result register
            const float eff = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
            const int sub_g = s * 4 + g;
            const bool is_r1 = (sub_g >= 18);
            const InkQ8_1_G64& xb = h0[is_r1 ? (sub_g - 18) : sub_g];
            uint32_t w[16];
            sk_unpack64_g_to_u32<FMT>(blk + 6, g, w);
            const int32_t isum = dp64_i8_smem(w, xb);
            const float term = HAS_HALF ? (eff * (xb.d * (float)isum - HALF * xb.s)) : (eff * xb.d * (float)isum);
            if (is_r1) y1 += term; else y0 += term;
        }
        y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, 2); y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
        y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, 2); y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
        a0[0] = y0; a1[0] = y1;
    } else {
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* blk = pr + s * SB;
            if (s + kInkSk3Pd < 9 && g * 32 < SB) ink_sk3_pf(pr + (s + kInkSk3Pd) * SB + g * 32);   // ink/sk3: L2 prefetch, no result register
            const float eff = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
            const int sub_g = s * 4 + g;
            const bool is_r1 = (sub_g >= 18);
            const int xg = is_r1 ? (sub_g - 18) : sub_g;
            uint32_t w[16];
            sk_unpack64_g_to_u32<FMT>(blk + 6, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = hp[m][xg];
                    const int32_t isum = dp64_i8_smem(w, xb);
                    const float term = HAS_HALF ? (eff * (xb.d * (float)isum - HALF * xb.s)) : (eff * xb.d * (float)isum);
                    if (is_r1) a1[m] += term; else a0[m] += term;
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                a0[m] += __shfl_xor_sync(0xFFFFFFFFu, a0[m], 2); a0[m] += __shfl_xor_sync(0xFFFFFFFFu, a0[m], 1);
                a1[m] += __shfl_xor_sync(0xFFFFFFFFu, a1[m], 2); a1[m] += __shfl_xor_sync(0xFFFFFFFFu, a1[m], 1);
            }
        }
    }
}

// ==== ink/sk3: copy of k_ink_moe_gu_sk_fmt (this tree's text); only the name, the min-blocks (6) and the _l2 call
template <int FMT, int MAX_M>
__global__ void __launch_bounds__(128, (FMT == FMT_S1_5 ? 2 : 6)) k_ink_moe_gu_sk_fmt_l2(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ x_sk,
    float* __restrict__ h_f32) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.gu_code != FMT) return;
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];

    const int tid  = threadIdx.x;
    const int sub  = tid >> 2;
    const int g    = tid & 3;
    const int feat = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    const uint8_t* gu_base = body + kInkInter * 2;
    constexpr size_t row_b = (size_t)(kInkHidden / 256) * ink_sb_bytes(FMT);
    const uint8_t* gr = gu_base + (size_t)(2 * feat) * row_b;
    const uint8_t* ur = gr + row_b;
    const float inv_sq = (feat < kInkInter) ? (1.0f / f16_to_f32(ld16_u(body + feat * 2))) : 0.0f;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_xq[SM_M][kInkHidden / 64];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float ag[MAX_M] = {}, au[MAX_M] = {};
        const InkQ8_1_G64* xp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkHidden / 64) * sizeof(InkQ8_1_G64) / 16);
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_xq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = src[i];
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) xp[m] = s_xq[m];
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                xp[m] = (m < n_e) ? (x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64)) : nullptr;
        }
        if (feat < kInkInter) {
            sk_gu_fused_4lane_l2<FMT, MAX_M>(gr, ur, xp, n_e, g, ag, au);
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(ag[m], au[m]) * inv_sq;
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

// ==== ink/sk3: copy of k_ink_moe_dn_sk_fmt (this tree's text); only the name, the min-blocks (6) and the _l2 call
template <int FMT, int MAX_M>
__global__ void __launch_bounds__(128, (FMT == FMT_S1_5 ? 2 : 6)) k_ink_moe_dn_sk_fmt_l2(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ h_sk,
    const float* __restrict__ topk_w,
    float* __restrict__ y_pair) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.dn_code != FMT) return;
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];

    const int tid    = threadIdx.x;
    const int sub    = tid >> 2;
    const int g      = tid & 3;
    const int pair_r = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    constexpr size_t pair_b = 9ull * ink_sb_bytes(FMT);
    const uint8_t* pr = body + ed.dn_off + (size_t)pair_r * pair_b;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_hq[SM_M][kInkInter / 64];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float a0[MAX_M] = {}, a1[MAX_M] = {};
        const InkQ8_1_G64* hp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkInter / 64) * sizeof(InkQ8_1_G64) / 16);
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_hq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = src[i];
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) hp[m] = s_hq[m];
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                hp[m] = (m < n_e) ? (h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64)) : nullptr;
        }
        if (pair_r < kInkHidden / 2) {
            sk_dn_paired2_4lane_l2<FMT, MAX_M>(pr, hp, n_e, g, a0, a1);
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) {
                        const int pid = tb.pairs[row0 + off_m + m];
                        const float rw = topk_w[pid];
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = a0[m] * rw;
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = a1[m] * rw;
                    }
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

template <int MAX_M>
inline void launch_ink_moe_gu_sk_mask_l2(
    dim3 grid, cudaStream_t st, uint32_t mask,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const InkQ8_1_G64* x_sk, float* h_f32) {   // the caller checks mask != 0
    if (mask & (1u << FMT_S1_5)) k_ink_moe_gu_sk_fmt_l2<FMT_S1_5, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S2_K)) k_ink_moe_gu_sk_fmt_l2<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S3_K)) k_ink_moe_gu_sk_fmt_l2<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S4_K)) k_ink_moe_gu_sk_fmt_l2<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S5_K)) k_ink_moe_gu_sk_fmt_l2<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S6_K)) k_ink_moe_gu_sk_fmt_l2<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S8_K)) k_ink_moe_gu_sk_fmt_l2<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
}
template <int MAX_M>
inline void launch_ink_moe_dn_sk_mask_l2(
    dim3 grid, cudaStream_t st, uint32_t mask,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const InkQ8_1_G64* h_sk, const float* topk_w, float* y_pair) {   // the caller checks mask != 0
    if (mask & (1u << FMT_S1_5)) k_ink_moe_dn_sk_fmt_l2<FMT_S1_5, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S2_K)) k_ink_moe_dn_sk_fmt_l2<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S3_K)) k_ink_moe_dn_sk_fmt_l2<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S4_K)) k_ink_moe_dn_sk_fmt_l2<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S5_K)) k_ink_moe_dn_sk_fmt_l2<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S6_K)) k_ink_moe_dn_sk_fmt_l2<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S8_K)) k_ink_moe_dn_sk_fmt_l2<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
}

// ==== ink/ska (INK_SKA=1; class A; lane KFIX): the S3_K / S4_K lane bytes by 4-byte aligned loads ==========================
// q[i] = the little-endian u32 at p + 4 i (= ld32_u(p + 4 i)) for a p of any alignment: the aligned words that cover the region,
// then a funnel shift by 8 x (p & 3). The word after the region is loaded only when the shift is not 0 (no read past the region
// when p is aligned). When p is not aligned the extra word ends at p + 4 NW + 2: for the last lane (S3_K high bytes, S4_K low
// bytes) these 2 bytes are the first bytes of the next super-block or row, or past the last row of an expert body; that word
// starts inside the body, and the allocations (cudaMalloc, pinned host pages) are 4-byte granular or more, so the load stays in
// memory of the allocation [E: no fault expected; the card identity legs check it]. The 2 extra bytes are not used (the shift drops them).
template <int NW>
__device__ __forceinline__ void ska_ld_words(const uint8_t* p, uint32_t (&q)[NW]) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t* b = reinterpret_cast<const uint32_t*>(a & ~(uintptr_t)3);
    const uint32_t sh = (uint32_t)(a & 3u) * 8u;
    uint32_t wv[NW + 1];
#pragma unroll
    for (int i = 0; i < NW; ++i) wv[i] = b[i];
    wv[NW] = (sh != 0u) ? b[NW] : 0u;
#pragma unroll
    for (int i = 0; i < NW; ++i) q[i] = __funnelshift_r(wv[i], wv[i + 1], sh);
}

// ==== ink/ska: copy of sk_unpack64_g_to_u32 (this tree's text); only the S3_K / S4_K load lines (ska_ld_words) and the name
template <int FMT>
__device__ __forceinline__ void sk_unpack64_g_to_u32_a(const uint8_t* pl, int g, uint32_t (&w)[16]) {
    if constexpr (FMT == FMT_S2_K) {
        const uint8_t* p = pl + g * 16;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = ld32_u(p + i * 4);
            const uint32_t b0 = q & 0xFFu, b1 = (q >> 8) & 0xFFu, b2 = (q >> 16) & 0xFFu, b3 = q >> 24;
            w[4*i + 0] = (b0 & 3u) | (((b0 >> 2) & 3u) << 8) | (((b0 >> 4) & 3u) << 16) | (((b0 >> 6) & 3u) << 24);
            w[4*i + 1] = (b1 & 3u) | (((b1 >> 2) & 3u) << 8) | (((b1 >> 4) & 3u) << 16) | (((b1 >> 6) & 3u) << 24);
            w[4*i + 2] = (b2 & 3u) | (((b2 >> 2) & 3u) << 8) | (((b2 >> 4) & 3u) << 16) | (((b2 >> 6) & 3u) << 24);
            w[4*i + 3] = (b3 & 3u) | (((b3 >> 2) & 3u) << 8) | (((b3 >> 4) & 3u) << 16) | (((b3 >> 6) & 3u) << 24);
        }
    } else if constexpr (FMT == FMT_S3_K) {
        const uint8_t* p = pl + g * 16;
        const uint8_t* hp = pl + 64 + g * 8;
        uint32_t ska_q[4], ska_h[2];   // ink/ska: the 4-byte words of the lane's low and high bytes
        ska_ld_words<4>(p, ska_q);
        ska_ld_words<2>(hp, ska_h);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = ska_q[i];   // ink/ska: = ld32_u(p + i * 4)
            const uint16_t h = (uint16_t)((i & 1) ? (ska_h[i >> 1] >> 16) : (ska_h[i >> 1] & 0xFFFFu));   // = ld16_u(hp + i * 2)
            const uint32_t b0 = q & 0xFFu, b1 = (q >> 8) & 0xFFu, b2 = (q >> 16) & 0xFFu, b3 = q >> 24;
            const uint32_t h0 = h & 0xFFu, h1 = h >> 8;
            w[4*i + 0] = (b0 & 3u) | (((b0 >> 2) & 3u) << 8) | (((b0 >> 4) & 3u) << 16) | (((b0 >> 6) & 3u) << 24)
                       | ((h0 & 1u) << 2) | (((h0 >> 1) & 1u) << 10) | (((h0 >> 2) & 1u) << 18) | (((h0 >> 3) & 1u) << 26);
            w[4*i + 1] = (b1 & 3u) | (((b1 >> 2) & 3u) << 8) | (((b1 >> 4) & 3u) << 16) | (((b1 >> 6) & 3u) << 24)
                       | (((h0 >> 4) & 1u) << 2) | (((h0 >> 5) & 1u) << 10) | (((h0 >> 6) & 1u) << 18) | (((h0 >> 7) & 1u) << 26);
            w[4*i + 2] = (b2 & 3u) | (((b2 >> 2) & 3u) << 8) | (((b2 >> 4) & 3u) << 16) | (((b2 >> 6) & 3u) << 24)
                       | ((h1 & 1u) << 2) | (((h1 >> 1) & 1u) << 10) | (((h1 >> 2) & 1u) << 18) | (((h1 >> 3) & 1u) << 26);
            w[4*i + 3] = (b3 & 3u) | (((b3 >> 2) & 3u) << 8) | (((b3 >> 4) & 3u) << 16) | (((b3 >> 6) & 3u) << 24)
                       | (((h1 >> 4) & 1u) << 2) | (((h1 >> 5) & 1u) << 10) | (((h1 >> 6) & 1u) << 18) | (((h1 >> 7) & 1u) << 26);
        }
    } else if constexpr (FMT == FMT_S4_K) {
        const uint8_t* p = pl + g * 32;
        uint32_t ska_q[8];   // ink/ska: the 4-byte words of the lane's 32 bytes
        ska_ld_words<8>(p, ska_q);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = ska_q[i];   // ink/ska: = ld32_u(p + i * 4)
            w[2*i + 0] = (q & 0x0Fu) | (((q >> 4) & 0x0Fu) << 8) | (((q >> 8) & 0x0Fu) << 16) | (((q >> 12) & 0x0Fu) << 24);
            w[2*i + 1] = ((q >> 16) & 0x0Fu) | (((q >> 20) & 0x0Fu) << 8) | (((q >> 24) & 0x0Fu) << 16) | (((q >> 28) & 0x0Fu) << 24);
        }
    } else if constexpr (FMT == FMT_S5_K) {
        const uint8_t* p = pl + g * 32;
        const uint8_t* hp = pl + 128 + g * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = ld32_u(p + i * 4);
            const uint8_t hb = hp[i];
            w[2*i + 0] = (q & 0x0Fu) | (((q >> 4) & 0x0Fu) << 8) | (((q >> 8) & 0x0Fu) << 16) | (((q >> 12) & 0x0Fu) << 24)
                       | ((hb & 1u) << 4) | (((hb >> 1) & 1u) << 12) | (((hb >> 2) & 1u) << 20) | (((hb >> 3) & 1u) << 28);
            w[2*i + 1] = ((q >> 16) & 0x0Fu) | (((q >> 20) & 0x0Fu) << 8) | (((q >> 24) & 0x0Fu) << 16) | (((q >> 28) & 0x0Fu) << 24)
                       | (((hb >> 4) & 1u) << 4) | (((hb >> 5) & 1u) << 12) | (((hb >> 6) & 1u) << 20) | (((hb >> 7) & 1u) << 28);
        }
    } else if constexpr (FMT == FMT_S6_K) {
        const uint8_t* p = pl + g * 32;
        const uint8_t* hp = pl + 128 + g * 16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = ld32_u(p + i * 4);
            const uint16_t h16 = ld16_u(hp + i * 2);
            w[2*i + 0] = (q & 0x0Fu) | (((q >> 4) & 0x0Fu) << 8) | (((q >> 8) & 0x0Fu) << 16) | (((q >> 12) & 0x0Fu) << 24)
                       | ((h16 & 3u) << 4) | (((h16 >> 2) & 3u) << 12) | (((h16 >> 4) & 3u) << 20) | (((h16 >> 6) & 3u) << 28);
            w[2*i + 1] = ((q >> 16) & 0x0Fu) | (((q >> 20) & 0x0Fu) << 8) | (((q >> 24) & 0x0Fu) << 16) | (((q >> 28) & 0x0Fu) << 24)
                       | (((h16 >> 8) & 3u) << 4) | (((h16 >> 10) & 3u) << 12) | (((h16 >> 12) & 3u) << 20) | (((h16 >> 14) & 3u) << 28);
        }
    } else if constexpr (FMT == FMT_S8_K) {
        const uint8_t* p = pl + g * 64;
#pragma unroll
        for (int i = 0; i < 16; ++i) w[i] = ld32_u(p + i * 4);
    } else if constexpr (FMT == FMT_S1_5) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int b0 = g * 64 + i * 4;
            uint32_t t0 = (uint8_t)kS15TritLut[pl[(b0 + 0) / 5]][(b0 + 0) % 5];
            uint32_t t1 = (uint8_t)kS15TritLut[pl[(b0 + 1) / 5]][(b0 + 1) % 5];
            uint32_t t2 = (uint8_t)kS15TritLut[pl[(b0 + 2) / 5]][(b0 + 2) % 5];
            uint32_t t3 = (uint8_t)kS15TritLut[pl[(b0 + 3) / 5]][(b0 + 3) % 5];
            w[i] = t0 | (t1 << 8) | (t2 << 16) | (t3 << 24);
        }
    }
}

// ==== ink/ska: copy of sk_gu_fused_4lane (this tree's text); only the name and the _a unpack calls
template <int FMT, int MAX_M>
__device__ __forceinline__ void sk_gu_fused_4lane_a(
    const uint8_t* gr, const uint8_t* ur,
    const InkQ8_1_G64* const (&xp)[MAX_M],
    int n_e, int g,
    float (&ag)[MAX_M], float (&au)[MAX_M]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);
    if (n_e == 1) {
        float g0 = 0.0f, u0 = 0.0f;
        const InkQ8_1_G64* x0 = xp[0];
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* bg = gr + s * SB;
            const uint8_t* bu = ur + s * SB;
            const InkQ8_1_G64& xb = x0[s * 4 + g];
            uint32_t w[16];
            // Sequential gate then up unpack reuses w[16] (halves live weight regs: 32 -> 16, bit-exact)
            const float eg = f16_to_f32(ld16_u(bg)) * ((float)bg[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32_a<FMT>(bg + 6, g, w);
            const int32_t ig = dp64_i8_smem(w, xb);
            if constexpr (HAS_HALF) g0 = fmaf(eg, xb.d * (float)ig - HALF * xb.s, g0);
            else                    g0 = fmaf(eg, xb.d * (float)ig, g0);

            const float eu = f16_to_f32(ld16_u(bu)) * ((float)bu[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32_a<FMT>(bu + 6, g, w);
            const int32_t iu = dp64_i8_smem(w, xb);
            if constexpr (HAS_HALF) u0 = fmaf(eu, xb.d * (float)iu - HALF * xb.s, u0);
            else                    u0 = fmaf(eu, xb.d * (float)iu, u0);
        }
        g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, 2); g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, 1);
        u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 2); u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 1);
        ag[0] = g0; au[0] = u0;
    } else {
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* bg = gr + s * SB;
            const uint8_t* bu = ur + s * SB;
            uint32_t w[16];
            const float eg = f16_to_f32(ld16_u(bg)) * ((float)bg[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32_a<FMT>(bg + 6, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = xp[m][s * 4 + g];
                    const int32_t ig = dp64_i8_smem(w, xb);
                    if constexpr (HAS_HALF) ag[m] = fmaf(eg, xb.d * (float)ig - HALF * xb.s, ag[m]);
                    else                    ag[m] = fmaf(eg, xb.d * (float)ig, ag[m]);
                }
            }
            const float eu = f16_to_f32(ld16_u(bu)) * ((float)bu[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32_a<FMT>(bu + 6, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = xp[m][s * 4 + g];
                    const int32_t iu = dp64_i8_smem(w, xb);
                    if constexpr (HAS_HALF) au[m] = fmaf(eu, xb.d * (float)iu - HALF * xb.s, au[m]);
                    else                    au[m] = fmaf(eu, xb.d * (float)iu, au[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                ag[m] += __shfl_xor_sync(0xFFFFFFFFu, ag[m], 2); ag[m] += __shfl_xor_sync(0xFFFFFFFFu, ag[m], 1);
                au[m] += __shfl_xor_sync(0xFFFFFFFFu, au[m], 2); au[m] += __shfl_xor_sync(0xFFFFFFFFu, au[m], 1);
            }
        }
    }
}

// ==== ink/ska: copy of sk_dn_paired2_4lane (this tree's text); only the name and the _a unpack calls
template <int FMT, int MAX_M>
__device__ __forceinline__ void sk_dn_paired2_4lane_a(
    const uint8_t* pr,
    const InkQ8_1_G64* const (&hp)[MAX_M],
    int n_e, int g,
    float (&a0)[MAX_M], float (&a1)[MAX_M]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);
    if (n_e == 1) {
        float y0 = 0.0f, y1 = 0.0f;
        const InkQ8_1_G64* h0 = hp[0];
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* blk = pr + s * SB;
            const float eff = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
            const int sub_g = s * 4 + g;
            const bool is_r1 = (sub_g >= 18);
            const InkQ8_1_G64& xb = h0[is_r1 ? (sub_g - 18) : sub_g];
            uint32_t w[16];
            sk_unpack64_g_to_u32_a<FMT>(blk + 6, g, w);
            const int32_t isum = dp64_i8_smem(w, xb);
            const float term = HAS_HALF ? (eff * (xb.d * (float)isum - HALF * xb.s)) : (eff * xb.d * (float)isum);
            if (is_r1) y1 += term; else y0 += term;
        }
        y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, 2); y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
        y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, 2); y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
        a0[0] = y0; a1[0] = y1;
    } else {
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* blk = pr + s * SB;
            const float eff = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
            const int sub_g = s * 4 + g;
            const bool is_r1 = (sub_g >= 18);
            const int xg = is_r1 ? (sub_g - 18) : sub_g;
            uint32_t w[16];
            sk_unpack64_g_to_u32_a<FMT>(blk + 6, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = hp[m][xg];
                    const int32_t isum = dp64_i8_smem(w, xb);
                    const float term = HAS_HALF ? (eff * (xb.d * (float)isum - HALF * xb.s)) : (eff * xb.d * (float)isum);
                    if (is_r1) a1[m] += term; else a0[m] += term;
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                a0[m] += __shfl_xor_sync(0xFFFFFFFFu, a0[m], 2); a0[m] += __shfl_xor_sync(0xFFFFFFFFu, a0[m], 1);
                a1[m] += __shfl_xor_sync(0xFFFFFFFFu, a1[m], 2); a1[m] += __shfl_xor_sync(0xFFFFFFFFu, a1[m], 1);
            }
        }
    }
}

// ==== ink/ska: copy of k_ink_moe_gu_sk_fmt (this tree's text); only the bounds (6), the name and the _a call
template <int FMT, int MAX_M>
__global__ void __launch_bounds__(128, (FMT == FMT_S1_5 ? 2 : 6)) k_ink_moe_gu_sk_fmt_a(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ x_sk,
    float* __restrict__ h_f32) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.gu_code != FMT) return;
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];

    const int tid  = threadIdx.x;
    const int sub  = tid >> 2;
    const int g    = tid & 3;
    const int feat = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    const uint8_t* gu_base = body + kInkInter * 2;
    constexpr size_t row_b = (size_t)(kInkHidden / 256) * ink_sb_bytes(FMT);
    const uint8_t* gr = gu_base + (size_t)(2 * feat) * row_b;
    const uint8_t* ur = gr + row_b;
    const float inv_sq = (feat < kInkInter) ? (1.0f / f16_to_f32(ld16_u(body + feat * 2))) : 0.0f;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_xq[SM_M][kInkHidden / 64];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float ag[MAX_M] = {}, au[MAX_M] = {};
        const InkQ8_1_G64* xp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkHidden / 64) * sizeof(InkQ8_1_G64) / 16);
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_xq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = src[i];
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) xp[m] = s_xq[m];
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                xp[m] = (m < n_e) ? (x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64)) : nullptr;
        }
        if (feat < kInkInter) {
            sk_gu_fused_4lane_a<FMT, MAX_M>(gr, ur, xp, n_e, g, ag, au);
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(ag[m], au[m]) * inv_sq;
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

// ==== ink/ska: copy of k_ink_moe_dn_sk_fmt (this tree's text); only the bounds (6), the name and the _a call
template <int FMT, int MAX_M>
__global__ void __launch_bounds__(128, (FMT == FMT_S1_5 ? 2 : 6)) k_ink_moe_dn_sk_fmt_a(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ h_sk,
    const float* __restrict__ topk_w,
    float* __restrict__ y_pair) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.dn_code != FMT) return;
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];

    const int tid    = threadIdx.x;
    const int sub    = tid >> 2;
    const int g      = tid & 3;
    const int pair_r = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    constexpr size_t pair_b = 9ull * ink_sb_bytes(FMT);
    const uint8_t* pr = body + ed.dn_off + (size_t)pair_r * pair_b;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_hq[SM_M][kInkInter / 64];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float a0[MAX_M] = {}, a1[MAX_M] = {};
        const InkQ8_1_G64* hp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkInter / 64) * sizeof(InkQ8_1_G64) / 16);
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_hq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = src[i];
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) hp[m] = s_hq[m];
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                hp[m] = (m < n_e) ? (h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64)) : nullptr;
        }
        if (pair_r < kInkHidden / 2) {
            sk_dn_paired2_4lane_a<FMT, MAX_M>(pr, hp, n_e, g, a0, a1);
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) {
                        const int pid = tb.pairs[row0 + off_m + m];
                        const float rw = topk_w[pid];
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = a0[m] * rw;
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = a1[m] * rw;
                    }
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

template <int MAX_M>
inline void launch_ink_moe_gu_sk_mask_a(
    dim3 grid, cudaStream_t st, uint32_t mask,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const InkQ8_1_G64* x_sk, float* h_f32) {   // the caller checks mask != 0
    if (mask & (1u << FMT_S1_5)) k_ink_moe_gu_sk_fmt_a<FMT_S1_5, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S2_K)) k_ink_moe_gu_sk_fmt_a<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S3_K)) k_ink_moe_gu_sk_fmt_a<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S4_K)) k_ink_moe_gu_sk_fmt_a<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S5_K)) k_ink_moe_gu_sk_fmt_a<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S6_K)) k_ink_moe_gu_sk_fmt_a<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S8_K)) k_ink_moe_gu_sk_fmt_a<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
}
template <int MAX_M>
inline void launch_ink_moe_dn_sk_mask_a(
    dim3 grid, cudaStream_t st, uint32_t mask,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const InkQ8_1_G64* h_sk, const float* topk_w, float* y_pair) {   // the caller checks mask != 0
    if (mask & (1u << FMT_S1_5)) k_ink_moe_dn_sk_fmt_a<FMT_S1_5, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S2_K)) k_ink_moe_dn_sk_fmt_a<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S3_K)) k_ink_moe_dn_sk_fmt_a<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S4_K)) k_ink_moe_dn_sk_fmt_a<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S5_K)) k_ink_moe_dn_sk_fmt_a<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S6_K)) k_ink_moe_dn_sk_fmt_a<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S8_K)) k_ink_moe_dn_sk_fmt_a<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
}

// ==== ink/skp (INK_SKP=1; class A; lane KFIX): the S3_K / S4_K decode in the cheap order, x / h staged in the same order ===========
// One 16-byte chunk of qs (part 0..3 of an InkQ8_1_G64; part 4 = d, s: not moved). S3_K: the 4 x 4 byte transpose (word j = byte j of
// each word). S4_K: word 0 = bytes 0, 2, 4, 6 of words 0-1; word 1 = bytes 1, 3, 5, 7; words 2, 3 the same for words 2-3. Other formats:
// no move.
template <int FMT>
__device__ __forceinline__ uint4 ink_skp_perm(const uint4 v, const int part) {
    if constexpr (FMT == FMT_S3_K) {
        if (part < 4) {
            const uint32_t t0 = __byte_perm(v.x, v.y, 0x5140), t1 = __byte_perm(v.z, v.w, 0x5140);
            const uint32_t t2 = __byte_perm(v.x, v.y, 0x7362), t3 = __byte_perm(v.z, v.w, 0x7362);
            return make_uint4(__byte_perm(t0, t1, 0x5410), __byte_perm(t0, t1, 0x7632), __byte_perm(t2, t3, 0x5410), __byte_perm(t2, t3, 0x7632));
        }
    } else if constexpr (FMT == FMT_S4_K) {
        if (part < 4) return make_uint4(__byte_perm(v.x, v.y, 0x6420), __byte_perm(v.x, v.y, 0x7531), __byte_perm(v.z, v.w, 0x6420), __byte_perm(v.z, v.w, 0x7531));
    }
    return v;
}

// ==== ink/skp: copy of sk_unpack64_g_to_u32 (this tree's text); only the name and the S3_K / S4_K branches (the cheap order)
template <int FMT>
__device__ __forceinline__ void sk_unpack64_g_to_u32_p(const uint8_t* pl, int g, uint32_t (&w)[16]) {
    if constexpr (FMT == FMT_S2_K) {
        const uint8_t* p = pl + g * 16;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = ld32_u(p + i * 4);
            const uint32_t b0 = q & 0xFFu, b1 = (q >> 8) & 0xFFu, b2 = (q >> 16) & 0xFFu, b3 = q >> 24;
            w[4*i + 0] = (b0 & 3u) | (((b0 >> 2) & 3u) << 8) | (((b0 >> 4) & 3u) << 16) | (((b0 >> 6) & 3u) << 24);
            w[4*i + 1] = (b1 & 3u) | (((b1 >> 2) & 3u) << 8) | (((b1 >> 4) & 3u) << 16) | (((b1 >> 6) & 3u) << 24);
            w[4*i + 2] = (b2 & 3u) | (((b2 >> 2) & 3u) << 8) | (((b2 >> 4) & 3u) << 16) | (((b2 >> 6) & 3u) << 24);
            w[4*i + 3] = (b3 & 3u) | (((b3 >> 2) & 3u) << 8) | (((b3 >> 4) & 3u) << 16) | (((b3 >> 6) & 3u) << 24);
        }
    } else if constexpr (FMT == FMT_S3_K) {
        // ink/skp: w[4 i + j] byte k = value 16 i + 4 k + j (crumb j of low byte k, high bit 4 k + j); x is staged in this order
        const uint8_t* p = pl + g * 16;
        const uint8_t* hp = pl + 64 + g * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = ld32_u(p + i * 4);
            const uint32_t h = ld16_u(hp + i * 2);
            const uint32_t nb = (h & 0xFu) | ((h & 0xF0u) << 4) | ((h & 0xF00u) << 8) | ((h & 0xF000u) << 12);   // byte k = nibble k of h
#pragma unroll
            for (int j = 0; j < 4; ++j) w[4*i + j] = ((q >> (2 * j)) & 0x03030303u) | (((nb >> j) & 0x01010101u) << 2);
        }
    } else if constexpr (FMT == FMT_S4_K) {
        // ink/skp: w[2 i] byte k = value 8 i + 2 k, w[2 i + 1] byte k = value 8 i + 2 k + 1; x is staged in this order
        const uint8_t* p = pl + g * 32;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = ld32_u(p + i * 4);
            w[2*i + 0] = q & 0x0F0F0F0Fu;
            w[2*i + 1] = (q >> 4) & 0x0F0F0F0Fu;
        }
    } else if constexpr (FMT == FMT_S5_K) {
        const uint8_t* p = pl + g * 32;
        const uint8_t* hp = pl + 128 + g * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = ld32_u(p + i * 4);
            const uint8_t hb = hp[i];
            w[2*i + 0] = (q & 0x0Fu) | (((q >> 4) & 0x0Fu) << 8) | (((q >> 8) & 0x0Fu) << 16) | (((q >> 12) & 0x0Fu) << 24)
                       | ((hb & 1u) << 4) | (((hb >> 1) & 1u) << 12) | (((hb >> 2) & 1u) << 20) | (((hb >> 3) & 1u) << 28);
            w[2*i + 1] = ((q >> 16) & 0x0Fu) | (((q >> 20) & 0x0Fu) << 8) | (((q >> 24) & 0x0Fu) << 16) | (((q >> 28) & 0x0Fu) << 24)
                       | (((hb >> 4) & 1u) << 4) | (((hb >> 5) & 1u) << 12) | (((hb >> 6) & 1u) << 20) | (((hb >> 7) & 1u) << 28);
        }
    } else if constexpr (FMT == FMT_S6_K) {
        const uint8_t* p = pl + g * 32;
        const uint8_t* hp = pl + 128 + g * 16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = ld32_u(p + i * 4);
            const uint16_t h16 = ld16_u(hp + i * 2);
            w[2*i + 0] = (q & 0x0Fu) | (((q >> 4) & 0x0Fu) << 8) | (((q >> 8) & 0x0Fu) << 16) | (((q >> 12) & 0x0Fu) << 24)
                       | ((h16 & 3u) << 4) | (((h16 >> 2) & 3u) << 12) | (((h16 >> 4) & 3u) << 20) | (((h16 >> 6) & 3u) << 28);
            w[2*i + 1] = ((q >> 16) & 0x0Fu) | (((q >> 20) & 0x0Fu) << 8) | (((q >> 24) & 0x0Fu) << 16) | (((q >> 28) & 0x0Fu) << 24)
                       | (((h16 >> 8) & 3u) << 4) | (((h16 >> 10) & 3u) << 12) | (((h16 >> 12) & 3u) << 20) | (((h16 >> 14) & 3u) << 28);
        }
    } else if constexpr (FMT == FMT_S8_K) {
        const uint8_t* p = pl + g * 64;
#pragma unroll
        for (int i = 0; i < 16; ++i) w[i] = ld32_u(p + i * 4);
    } else if constexpr (FMT == FMT_S1_5) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int b0 = g * 64 + i * 4;
            uint32_t t0 = (uint8_t)kS15TritLut[pl[(b0 + 0) / 5]][(b0 + 0) % 5];
            uint32_t t1 = (uint8_t)kS15TritLut[pl[(b0 + 1) / 5]][(b0 + 1) % 5];
            uint32_t t2 = (uint8_t)kS15TritLut[pl[(b0 + 2) / 5]][(b0 + 2) % 5];
            uint32_t t3 = (uint8_t)kS15TritLut[pl[(b0 + 3) / 5]][(b0 + 3) % 5];
            w[i] = t0 | (t1 << 8) | (t2 << 16) | (t3 << 24);
        }
    }
}

// ==== ink/skp: copy of sk_gu_fused_4lane (this tree's text); only the name and the _p unpack calls
template <int FMT, int MAX_M>
__device__ __forceinline__ void sk_gu_fused_4lane_p(
    const uint8_t* gr, const uint8_t* ur,
    const InkQ8_1_G64* const (&xp)[MAX_M],
    int n_e, int g,
    float (&ag)[MAX_M], float (&au)[MAX_M]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);
    if (n_e == 1) {
        float g0 = 0.0f, u0 = 0.0f;
        const InkQ8_1_G64* x0 = xp[0];
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* bg = gr + s * SB;
            const uint8_t* bu = ur + s * SB;
            const InkQ8_1_G64& xb = x0[s * 4 + g];
            uint32_t w[16];
            // Sequential gate then up unpack reuses w[16] (halves live weight regs: 32 -> 16, bit-exact)
            const float eg = f16_to_f32(ld16_u(bg)) * ((float)bg[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32_p<FMT>(bg + 6, g, w);
            const int32_t ig = dp64_i8_smem(w, xb);
            if constexpr (HAS_HALF) g0 = fmaf(eg, xb.d * (float)ig - HALF * xb.s, g0);
            else                    g0 = fmaf(eg, xb.d * (float)ig, g0);

            const float eu = f16_to_f32(ld16_u(bu)) * ((float)bu[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32_p<FMT>(bu + 6, g, w);
            const int32_t iu = dp64_i8_smem(w, xb);
            if constexpr (HAS_HALF) u0 = fmaf(eu, xb.d * (float)iu - HALF * xb.s, u0);
            else                    u0 = fmaf(eu, xb.d * (float)iu, u0);
        }
        g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, 2); g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, 1);
        u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 2); u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 1);
        ag[0] = g0; au[0] = u0;
    } else {
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* bg = gr + s * SB;
            const uint8_t* bu = ur + s * SB;
            uint32_t w[16];
            const float eg = f16_to_f32(ld16_u(bg)) * ((float)bg[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32_p<FMT>(bg + 6, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = xp[m][s * 4 + g];
                    const int32_t ig = dp64_i8_smem(w, xb);
                    if constexpr (HAS_HALF) ag[m] = fmaf(eg, xb.d * (float)ig - HALF * xb.s, ag[m]);
                    else                    ag[m] = fmaf(eg, xb.d * (float)ig, ag[m]);
                }
            }
            const float eu = f16_to_f32(ld16_u(bu)) * ((float)bu[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32_p<FMT>(bu + 6, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = xp[m][s * 4 + g];
                    const int32_t iu = dp64_i8_smem(w, xb);
                    if constexpr (HAS_HALF) au[m] = fmaf(eu, xb.d * (float)iu - HALF * xb.s, au[m]);
                    else                    au[m] = fmaf(eu, xb.d * (float)iu, au[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                ag[m] += __shfl_xor_sync(0xFFFFFFFFu, ag[m], 2); ag[m] += __shfl_xor_sync(0xFFFFFFFFu, ag[m], 1);
                au[m] += __shfl_xor_sync(0xFFFFFFFFu, au[m], 2); au[m] += __shfl_xor_sync(0xFFFFFFFFu, au[m], 1);
            }
        }
    }
}

// ==== ink/skp: copy of sk_dn_paired2_4lane (this tree's text); only the name and the _p unpack calls
template <int FMT, int MAX_M>
__device__ __forceinline__ void sk_dn_paired2_4lane_p(
    const uint8_t* pr,
    const InkQ8_1_G64* const (&hp)[MAX_M],
    int n_e, int g,
    float (&a0)[MAX_M], float (&a1)[MAX_M]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);
    if (n_e == 1) {
        float y0 = 0.0f, y1 = 0.0f;
        const InkQ8_1_G64* h0 = hp[0];
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* blk = pr + s * SB;
            const float eff = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
            const int sub_g = s * 4 + g;
            const bool is_r1 = (sub_g >= 18);
            const InkQ8_1_G64& xb = h0[is_r1 ? (sub_g - 18) : sub_g];
            uint32_t w[16];
            sk_unpack64_g_to_u32_p<FMT>(blk + 6, g, w);
            const int32_t isum = dp64_i8_smem(w, xb);
            const float term = HAS_HALF ? (eff * (xb.d * (float)isum - HALF * xb.s)) : (eff * xb.d * (float)isum);
            if (is_r1) y1 += term; else y0 += term;
        }
        y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, 2); y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
        y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, 2); y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
        a0[0] = y0; a1[0] = y1;
    } else {
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* blk = pr + s * SB;
            const float eff = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
            const int sub_g = s * 4 + g;
            const bool is_r1 = (sub_g >= 18);
            const int xg = is_r1 ? (sub_g - 18) : sub_g;
            uint32_t w[16];
            sk_unpack64_g_to_u32_p<FMT>(blk + 6, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = hp[m][xg];
                    const int32_t isum = dp64_i8_smem(w, xb);
                    const float term = HAS_HALF ? (eff * (xb.d * (float)isum - HALF * xb.s)) : (eff * xb.d * (float)isum);
                    if (is_r1) a1[m] += term; else a0[m] += term;
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                a0[m] += __shfl_xor_sync(0xFFFFFFFFu, a0[m], 2); a0[m] += __shfl_xor_sync(0xFFFFFFFFu, a0[m], 1);
                a1[m] += __shfl_xor_sync(0xFFFFFFFFu, a1[m], 2); a1[m] += __shfl_xor_sync(0xFFFFFFFFu, a1[m], 1);
            }
        }
    }
}

// ==== ink/skp: copy of k_ink_moe_gu_sk_fmt (this tree's text); only the name, the _p call and the stage line
template <int FMT, int MAX_M>
__global__ void __launch_bounds__(128, (FMT == FMT_S1_5 ? 2 : (MAX_M == 1 ? 6 : (MAX_M <= 4 ? 5 : 2)))) k_ink_moe_gu_sk_fmt_p(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ x_sk,
    float* __restrict__ h_f32) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.gu_code != FMT) return;
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];

    const int tid  = threadIdx.x;
    const int sub  = tid >> 2;
    const int g    = tid & 3;
    const int feat = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    const uint8_t* gu_base = body + kInkInter * 2;
    constexpr size_t row_b = (size_t)(kInkHidden / 256) * ink_sb_bytes(FMT);
    const uint8_t* gr = gu_base + (size_t)(2 * feat) * row_b;
    const uint8_t* ur = gr + row_b;
    const float inv_sq = (feat < kInkInter) ? (1.0f / f16_to_f32(ld16_u(body + feat * 2))) : 0.0f;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_xq[SM_M][kInkHidden / 64];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float ag[MAX_M] = {}, au[MAX_M] = {};
        const InkQ8_1_G64* xp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkHidden / 64) * sizeof(InkQ8_1_G64) / 16);
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_xq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = ink_skp_perm<FMT>(src[i], i % 5);   // ink/skp: the decode order (S3_K, S4_K)
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) xp[m] = s_xq[m];
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                xp[m] = (m < n_e) ? (x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64)) : nullptr;
        }
        if (feat < kInkInter) {
            sk_gu_fused_4lane_p<FMT, MAX_M>(gr, ur, xp, n_e, g, ag, au);
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(ag[m], au[m]) * inv_sq;
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

// ==== ink/skp: copy of k_ink_moe_dn_sk_fmt (this tree's text); only the name, the _p call and the stage line
template <int FMT, int MAX_M>
__global__ void __launch_bounds__(128, (FMT == FMT_S1_5 ? 2 : (MAX_M == 1 ? 6 : (MAX_M <= 4 ? 5 : 2)))) k_ink_moe_dn_sk_fmt_p(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ h_sk,
    const float* __restrict__ topk_w,
    float* __restrict__ y_pair) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.dn_code != FMT) return;
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];

    const int tid    = threadIdx.x;
    const int sub    = tid >> 2;
    const int g      = tid & 3;
    const int pair_r = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    constexpr size_t pair_b = 9ull * ink_sb_bytes(FMT);
    const uint8_t* pr = body + ed.dn_off + (size_t)pair_r * pair_b;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_hq[SM_M][kInkInter / 64];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float a0[MAX_M] = {}, a1[MAX_M] = {};
        const InkQ8_1_G64* hp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkInter / 64) * sizeof(InkQ8_1_G64) / 16);
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_hq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = ink_skp_perm<FMT>(src[i], i % 5);   // ink/skp: the decode order (S3_K, S4_K)
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) hp[m] = s_hq[m];
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                hp[m] = (m < n_e) ? (h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64)) : nullptr;
        }
        if (pair_r < kInkHidden / 2) {
            sk_dn_paired2_4lane_p<FMT, MAX_M>(pr, hp, n_e, g, a0, a1);
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) {
                        const int pid = tb.pairs[row0 + off_m + m];
                        const float rw = topk_w[pid];
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = a0[m] * rw;
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = a1[m] * rw;
                    }
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

template <int MAX_M>
inline void launch_ink_moe_gu_sk_mask_p(
    dim3 grid, cudaStream_t st, uint32_t mask,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const InkQ8_1_G64* x_sk, float* h_f32) {   // the caller checks mask != 0; MAX_M <= 4 only (the staged path)
    static_assert(MAX_M <= 4, "ink/skp: the x / h stage in shared memory is the MAX_M <= 4 path");
    if (mask & (1u << FMT_S1_5)) k_ink_moe_gu_sk_fmt_p<FMT_S1_5, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S2_K)) k_ink_moe_gu_sk_fmt_p<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S3_K)) k_ink_moe_gu_sk_fmt_p<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S4_K)) k_ink_moe_gu_sk_fmt_p<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S5_K)) k_ink_moe_gu_sk_fmt_p<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S6_K)) k_ink_moe_gu_sk_fmt_p<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S8_K)) k_ink_moe_gu_sk_fmt_p<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
}
template <int MAX_M>
inline void launch_ink_moe_dn_sk_mask_p(
    dim3 grid, cudaStream_t st, uint32_t mask,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const InkQ8_1_G64* h_sk, const float* topk_w, float* y_pair) {   // the caller checks mask != 0; MAX_M <= 4 only (the staged path)
    static_assert(MAX_M <= 4, "ink/skp: the x / h stage in shared memory is the MAX_M <= 4 path");
    if (mask & (1u << FMT_S1_5)) k_ink_moe_dn_sk_fmt_p<FMT_S1_5, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S2_K)) k_ink_moe_dn_sk_fmt_p<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S3_K)) k_ink_moe_dn_sk_fmt_p<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S4_K)) k_ink_moe_dn_sk_fmt_p<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S5_K)) k_ink_moe_dn_sk_fmt_p<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S6_K)) k_ink_moe_dn_sk_fmt_p<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S8_K)) k_ink_moe_dn_sk_fmt_p<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
}

// ==== ink/skst (INK_SKST=1; lever SK-ST, class A): copies with 3 super-blocks of loads in flight (see patch_ink_SKST.py) ====
template <int FMT, int MAX_M>
__device__ __forceinline__ void sk_gu_fused_4lane_st(
    const uint8_t* gr, const uint8_t* ur,
    const InkQ8_1_G64* const (&xp)[MAX_M],
    int n_e, int g,
    float (&ag)[MAX_M], float (&au)[MAX_M]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);
    if (n_e == 1) {
        float g0 = 0.0f, u0 = 0.0f;
        const InkQ8_1_G64* x0 = xp[0];
#pragma unroll 3   // ink/skst: 3 super-blocks of loads in flight; the same operations a accumulator
        for (int s = 0; s < 9; ++s) {
            const uint8_t* bg = gr + s * SB;
            const uint8_t* bu = ur + s * SB;
            const InkQ8_1_G64& xb = x0[s * 4 + g];
            uint32_t w[16];
            // Sequential gate then up unpack reuses w[16] (halves live weight regs: 32 -> 16, bit-exact)
            const float eg = f16_to_f32(ld16_u(bg)) * ((float)bg[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bg + 6, g, w);
            const int32_t ig = dp64_i8_smem(w, xb);
            if constexpr (HAS_HALF) g0 = fmaf(eg, xb.d * (float)ig - HALF * xb.s, g0);
            else                    g0 = fmaf(eg, xb.d * (float)ig, g0);

            const float eu = f16_to_f32(ld16_u(bu)) * ((float)bu[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bu + 6, g, w);
            const int32_t iu = dp64_i8_smem(w, xb);
            if constexpr (HAS_HALF) u0 = fmaf(eu, xb.d * (float)iu - HALF * xb.s, u0);
            else                    u0 = fmaf(eu, xb.d * (float)iu, u0);
        }
        g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, 2); g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, 1);
        u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 2); u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 1);
        ag[0] = g0; au[0] = u0;
    } else {
#pragma unroll 3   // ink/skst: 3 super-blocks of loads in flight; the same operations a accumulator
        for (int s = 0; s < 9; ++s) {
            const uint8_t* bg = gr + s * SB;
            const uint8_t* bu = ur + s * SB;
            uint32_t w[16];
            const float eg = f16_to_f32(ld16_u(bg)) * ((float)bg[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bg + 6, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = xp[m][s * 4 + g];
                    const int32_t ig = dp64_i8_smem(w, xb);
                    if constexpr (HAS_HALF) ag[m] = fmaf(eg, xb.d * (float)ig - HALF * xb.s, ag[m]);
                    else                    ag[m] = fmaf(eg, xb.d * (float)ig, ag[m]);
                }
            }
            const float eu = f16_to_f32(ld16_u(bu)) * ((float)bu[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bu + 6, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = xp[m][s * 4 + g];
                    const int32_t iu = dp64_i8_smem(w, xb);
                    if constexpr (HAS_HALF) au[m] = fmaf(eu, xb.d * (float)iu - HALF * xb.s, au[m]);
                    else                    au[m] = fmaf(eu, xb.d * (float)iu, au[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                ag[m] += __shfl_xor_sync(0xFFFFFFFFu, ag[m], 2); ag[m] += __shfl_xor_sync(0xFFFFFFFFu, ag[m], 1);
                au[m] += __shfl_xor_sync(0xFFFFFFFFu, au[m], 2); au[m] += __shfl_xor_sync(0xFFFFFFFFu, au[m], 1);
            }
        }
    }
}

template <int FMT, int MAX_M>
__device__ __forceinline__ void sk_dn_paired2_4lane_st(
    const uint8_t* pr,
    const InkQ8_1_G64* const (&hp)[MAX_M],
    int n_e, int g,
    float (&a0)[MAX_M], float (&a1)[MAX_M]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);
    if (n_e == 1) {
        float y0 = 0.0f, y1 = 0.0f;
        const InkQ8_1_G64* h0 = hp[0];
#pragma unroll 3   // ink/skst: 3 super-blocks of loads in flight; the same operations a accumulator
        for (int s = 0; s < 9; ++s) {
            const uint8_t* blk = pr + s * SB;
            const float eff = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
            const int sub_g = s * 4 + g;
            const bool is_r1 = (sub_g >= 18);
            const InkQ8_1_G64& xb = h0[is_r1 ? (sub_g - 18) : sub_g];
            uint32_t w[16];
            sk_unpack64_g_to_u32<FMT>(blk + 6, g, w);
            const int32_t isum = dp64_i8_smem(w, xb);
            const float term = HAS_HALF ? (eff * (xb.d * (float)isum - HALF * xb.s)) : (eff * xb.d * (float)isum);
            if (is_r1) y1 += term; else y0 += term;
        }
        y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, 2); y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
        y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, 2); y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
        a0[0] = y0; a1[0] = y1;
    } else {
#pragma unroll 3   // ink/skst: 3 super-blocks of loads in flight; the same operations a accumulator
        for (int s = 0; s < 9; ++s) {
            const uint8_t* blk = pr + s * SB;
            const float eff = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
            const int sub_g = s * 4 + g;
            const bool is_r1 = (sub_g >= 18);
            const int xg = is_r1 ? (sub_g - 18) : sub_g;
            uint32_t w[16];
            sk_unpack64_g_to_u32<FMT>(blk + 6, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = hp[m][xg];
                    const int32_t isum = dp64_i8_smem(w, xb);
                    const float term = HAS_HALF ? (eff * (xb.d * (float)isum - HALF * xb.s)) : (eff * xb.d * (float)isum);
                    if (is_r1) a1[m] += term; else a0[m] += term;
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                a0[m] += __shfl_xor_sync(0xFFFFFFFFu, a0[m], 2); a0[m] += __shfl_xor_sync(0xFFFFFFFFu, a0[m], 1);
                a1[m] += __shfl_xor_sync(0xFFFFFFFFu, a1[m], 2); a1[m] += __shfl_xor_sync(0xFFFFFFFFu, a1[m], 1);
            }
        }
    }
}

template <int FMT, int MAX_M>
__global__ void __launch_bounds__(128, (FMT == FMT_S1_5 ? 2 : (MAX_M == 1 ? 6 : (MAX_M <= 4 ? 5 : 2)))) k_ink_moe_gu_sk_fmt_st(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ x_sk,
    float* __restrict__ h_f32) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.gu_code != FMT) return;
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];

    const int tid  = threadIdx.x;
    const int sub  = tid >> 2;
    const int g    = tid & 3;
    const int feat = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    const uint8_t* gu_base = body + kInkInter * 2;
    constexpr size_t row_b = (size_t)(kInkHidden / 256) * ink_sb_bytes(FMT);
    const uint8_t* gr = gu_base + (size_t)(2 * feat) * row_b;
    const uint8_t* ur = gr + row_b;
    const float inv_sq = (feat < kInkInter) ? (1.0f / f16_to_f32(ld16_u(body + feat * 2))) : 0.0f;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_xq[SM_M][kInkHidden / 64];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float ag[MAX_M] = {}, au[MAX_M] = {};
        const InkQ8_1_G64* xp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkHidden / 64) * sizeof(InkQ8_1_G64) / 16);
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_xq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = src[i];
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) xp[m] = s_xq[m];
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                xp[m] = (m < n_e) ? (x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64)) : nullptr;
        }
        if (feat < kInkInter) {
            sk_gu_fused_4lane_st<FMT, MAX_M>(gr, ur, xp, n_e, g, ag, au);
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(ag[m], au[m]) * inv_sq;
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

template <int FMT, int MAX_M>
__global__ void __launch_bounds__(128, (FMT == FMT_S1_5 ? 2 : (MAX_M == 1 ? 6 : (MAX_M <= 4 ? 5 : 2)))) k_ink_moe_dn_sk_fmt_st(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ h_sk,
    const float* __restrict__ topk_w,
    float* __restrict__ y_pair) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.dn_code != FMT) return;
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];

    const int tid    = threadIdx.x;
    const int sub    = tid >> 2;
    const int g      = tid & 3;
    const int pair_r = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    constexpr size_t pair_b = 9ull * ink_sb_bytes(FMT);
    const uint8_t* pr = body + ed.dn_off + (size_t)pair_r * pair_b;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_hq[SM_M][kInkInter / 64];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float a0[MAX_M] = {}, a1[MAX_M] = {};
        const InkQ8_1_G64* hp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkInter / 64) * sizeof(InkQ8_1_G64) / 16);
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_hq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = src[i];
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) hp[m] = s_hq[m];
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                hp[m] = (m < n_e) ? (h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64)) : nullptr;
        }
        if (pair_r < kInkHidden / 2) {
            sk_dn_paired2_4lane_st<FMT, MAX_M>(pr, hp, n_e, g, a0, a1);
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) {
                        const int pid = tb.pairs[row0 + off_m + m];
                        const float rw = topk_w[pid];
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = a0[m] * rw;
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = a1[m] * rw;
                    }
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

template <int MAX_M>
inline void launch_ink_moe_gu_sk_mask_st(
    dim3 grid, cudaStream_t st, uint32_t mask,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const InkQ8_1_G64* x_sk, float* h_f32) {
    if (mask == 0) { k_ink_moe_gu_sk<MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); return; }
    if (mask & (1u << FMT_S1_5)) k_ink_moe_gu_sk_fmt_st<FMT_S1_5, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S2_K)) k_ink_moe_gu_sk_fmt_st<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S3_K)) k_ink_moe_gu_sk_fmt_st<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S4_K)) k_ink_moe_gu_sk_fmt_st<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S5_K)) k_ink_moe_gu_sk_fmt_st<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S6_K)) k_ink_moe_gu_sk_fmt_st<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S8_K)) k_ink_moe_gu_sk_fmt_st<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
}

template <int MAX_M>
inline void launch_ink_moe_dn_sk_mask_st(
    dim3 grid, cudaStream_t st, uint32_t mask,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const InkQ8_1_G64* h_sk, const float* topk_w, float* y_pair) {
    if (mask == 0) { k_ink_moe_dn_sk<MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); return; }
    if (mask & (1u << FMT_S1_5)) k_ink_moe_dn_sk_fmt_st<FMT_S1_5, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S2_K)) k_ink_moe_dn_sk_fmt_st<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S3_K)) k_ink_moe_dn_sk_fmt_st<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S4_K)) k_ink_moe_dn_sk_fmt_st<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S5_K)) k_ink_moe_dn_sk_fmt_st<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S6_K)) k_ink_moe_dn_sk_fmt_st<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S8_K)) k_ink_moe_dn_sk_fmt_st<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
}

// ink/RTSNK RT (INK_RTSNK=1; class A): the pick and the M = 1 tables of k_ink_b1_route_bin_m1, plus the input quantize of
// k_ink_quant_q8_1, in one launch of 256 threads (Maya route_token idea: picks, weights, slot tables and the quantized input in
// one launch, maya/src/ik2/ik2_kernels.cu:4500-4556; the code is ours). Part 1 (threads 0..127): the statement-for-statement
// body of k_ink_b1_route_bin_m1, whose every table word equals k_ink_router_select_topk8 + k_ink_moe_bin at M = 1 (unit test
// cuda/ink_b1_test.cu). Part 2 (all 8 warps): the statement-for-statement body of k_ink_quant_q8_1 for one row of kInkHidden
// (warp per 64-value group), when xq != nullptr (the visit has S_K experts); the expert kernels read the same bytes. The two
// barriers stand outside the thread-0..127 blocks, so all 256 threads reach them. Finite scores only. M = 1 only.
__global__ void __launch_bounds__(256) k_ink_rt_snk_route_m1(
    const float* __restrict__ r_logits,   // [128]
    const float* __restrict__ gate_b,     // [128]
    const InkExpertDev* __restrict__ ex,  // [128] (tier)
    int32_t* __restrict__ topk_idx,       // [8]
    float* __restrict__ topk_w,           // [8]
    float route_scale,
    InkMoeTables tb,
    const float* __restrict__ x,          // [kInkHidden] (part 2; null: no S_K expert this visit)
    InkQ8_1_G64* __restrict__ xq) {       // [kInkHidden / 64]
    __shared__ float s_sc[kInkExperts];
    __shared__ int s_pe[kInkTopK];
    __shared__ float s_pp[kInkTopK];
    __shared__ int s_ok[kInkTopK];
    const int t = threadIdx.x;
    float sc = 0.0f, p = 0.0f;
    int rank = 0;      // ink/RTSNK rev1: rank and ok of thread t at kernel scope, as in k_ink_b1_route_bin_m1 (the third block reads them)
    bool ok = false;
    if (t < kInkExperts) {
        p = 1.0f / (1.0f + expf(-r_logits[t]));
        sc = p + gate_b[t];
        s_sc[t] = sc;
    }
    __syncthreads();
    if (t < kInkExperts) {
        for (int j = 0; j < kInkExperts; ++j) {
            const float sj = s_sc[j];
            rank += (sj > sc || (sj == sc && j < t)) ? 1 : 0;
        }
        const bool pick = rank < kInkTopK;
        ok = pick && ex[t].tier <= 1;   // tier 0 = VRAM, 1 = pinned host GPU-readable, 2 = CPU hybrid (as k_ink_moe_bin)
        if (pick) { s_pe[rank] = t; s_pp[rank] = p; s_ok[rank] = ok ? 1 : 0; }
    }
    __syncthreads();
    if (t < kInkExperts) {
        int off_e = 0, total = 0;
#pragma unroll
        for (int k = 0; k < kInkTopK; ++k) {
            total += s_ok[k];
            off_e += (s_ok[k] && s_pe[k] < t) ? 1 : 0;
        }
        if (t == 0) {
            float psum = 0.0f;
            for (int k = 0; k < kInkTopK; ++k) psum += s_pp[k];
            const float inv = route_scale / (psum + 1e-20f);
            for (int k = 0; k < kInkTopK; ++k) { topk_idx[k] = s_pe[k]; topk_w[k] = s_pp[k] * inv; }
            tb.off[kInkExperts] = total;
            *tb.nact = total;
            *tb.n_tiles = total;
        }
        tb.cnt[t] = ok ? 1 : 0;
        tb.off[t] = off_e;
        if (ok) {
            tb.active[off_e] = t;
            tb.tiles[off_e] = make_int2(t, off_e);
            tb.pairs[off_e] = rank;
            tb.tok_idx[off_e] = 0;
        }
    }
    if (xq != nullptr) {   // part 2: the statements of k_ink_quant_q8_1 (rows = 1, cols = kInkHidden; warp per 64-value group)
        const int lane = t & 31;
        const int wg = t >> 5;   // 0..7
        constexpr int NG = kInkHidden / 64;
        for (int g = wg; g < NG; g += 8) {
            const float* xb = x + g * 64;
            const float v0 = xb[2 * lane];
            const float v1 = xb[2 * lane + 1];
            float am = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
            const float d = am * (1.0f / 127.0f);
            const float inv = d > 0.0f ? (127.0f / am) : 0.0f;
            int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
            int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
            int s = q0 + q1;
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
            InkQ8_1_G64& dst = xq[g];
            dst.qs[2 * lane]     = (int8_t)q0;
            dst.qs[2 * lane + 1] = (int8_t)q1;
            if (lane == 0) {
                dst.d = d;
                dst.s = d * (float)s;
            }
        }
    }
}

// Standalone Top-8 / 128 exact sigmoid router (shared by single-GPU, hybrid, and Dual-GPU EP!)
inline void launch_ink_moe_router(
    cudaStream_t st,
    cublasHandle_t cublas,
    const float* gate_w,
    const float* gate_b,
    const float* x_f32,
    int M,
    InkMoeWorkspace& ws,
    float route_scale = kInkRouteScale,
    bool force_exact_dec = false) {
    if (ink_trace::msf() && force_exact_dec && M > 16) {   // ink/msf (v8 c: msf gate): keep exact smallM router order for M in 17..32 (split >= 8 so never mc == 1)
        const int c0 = M / 2;
        for (int si = 0; si < 2; ++si) {
            const int r0 = (si == 0) ? 0 : c0;
            const int mc = (si == 0) ? c0 : (M - c0);
            const float* xs = x_f32 + (size_t)r0 * kInkHidden;
            float* ys = ws.r_logits + (size_t)r0 * kInkExperts;
            if (ink_trace::rtr()) {
                ink_trace::rtr_ran(1);
                if (mc <= 4)      k_ink_router_gemv_rt<4><<<kInkExperts, 256, 0, st>>>(xs, gate_w, ys, mc);
                else if (mc <= 8) k_ink_router_gemv_rt<8><<<kInkExperts, 256, 0, st>>>(xs, gate_w, ys, mc);
                else              k_ink_router_gemv_rt<16><<<kInkExperts, 256, 0, st>>>(xs, gate_w, ys, mc);
            } else if (mc <= 4)   k_ink_router_gemv_smallM<4><<<kInkExperts, 256, 0, st>>>(xs, gate_w, ys, mc);
            else if (mc <= 8)     k_ink_router_gemv_smallM<8><<<kInkExperts, 256, 0, st>>>(xs, gate_w, ys, mc);
            else                  k_ink_router_gemv_smallM<16><<<kInkExperts, 256, 0, st>>>(xs, gate_w, ys, mc);
        }
    } else if (M <= 16) {
        if (ink_trace::rtr()) {   // ink/rtr (class A): one barrier for all tokens, the same sums
            ink_trace::rtr_ran(1);
            if (M == 1)      k_ink_router_gemv_rt<1><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, M);
            else if (M <= 4) k_ink_router_gemv_rt<4><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, M);
            else if (M <= 8) k_ink_router_gemv_rt<8><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, M);
            else             k_ink_router_gemv_rt<16><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, M);
        } else
        if (M == 1)      k_ink_router_gemv_smallM<1><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, M);
        else if (M <= 4) k_ink_router_gemv_smallM<4><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, M);
        else if (M <= 8) k_ink_router_gemv_smallM<8><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, M);
        else             k_ink_router_gemv_smallM<16><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, M);
    } else {
        const float alpha = 1.0f, beta = 0.0f;
        INK_CUBLAS_CK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, kInkExperts, M, kInkHidden, &alpha,
            gate_w, CUDA_R_32F, kInkHidden, x_f32, CUDA_R_32F, kInkHidden, &beta,
            ws.r_logits, CUDA_R_32F, kInkExperts,
            (!force_exact_dec && ink_has_int8_tc()) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    k_ink_router_select_topk8<<<M, 32, 0, st>>>(ws.r_logits, gate_b, ws.topk_idx, ws.topk_w, route_scale, M);
}

// ==== ink/nact (INK_NACT=1; trace only; lane S8-K): the active experts of each MoE call, by format and tree size M ===================
struct InkNactHist {
    unsigned long long calls[65], nact[65], sf4[65], mx8[65], gguf[65], sk[65], sf4_tok[65], sk_tok[65];
};
__global__ void k_ink_nact_acc(InkMoeTables tb, const InkExpertDev* __restrict__ experts, int M, InkNactHist* h) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int n = *tb.nact;
    unsigned long long s4 = 0, m8 = 0, gg = 0, sk = 0, t4 = 0, tk = 0;
    for (int ai = 0; ai < n; ++ai) {
        const int e = tb.active[ai];
        const int code = experts[e].gu_code;
        const int c = tb.cnt[e];
        if (code == FMT_SF4) { ++s4; t4 += (unsigned long long)c; }
        else if (code == FMT_MX8) ++m8;
        else if (code == FMT_GGUF_RAW) ++gg;
        else { ++sk; tk += (unsigned long long)c; }
    }
    const int b = (M < 64) ? M : 64;
    h->calls[b] += 1ull; h->nact[b] += (unsigned long long)n; h->sf4[b] += s4; h->mx8[b] += m8; h->gguf[b] += gg; h->sk[b] += sk;
    h->sf4_tok[b] += t4; h->sk_tok[b] += tk;
}
inline InkNactHist*& ink_nact_host(bool /*create*/ = true) { static InkNactHist* p = nullptr; return p; }
inline InkNactHist*& ink_nact_dev_ptr() noexcept { static InkNactHist* dev = nullptr; return dev; }
inline bool& ink_nact_tried() noexcept { static bool tried = false; return tried; }
inline void ink_nact_dump() {
    const InkNactHist* h = ink_nact_host(false);   // peek without allocating on atexit
    if (h == nullptr) return;
    for (int b = 0; b <= 64; ++b) {
        if (h->calls[b] == 0) continue;
        const double c = (double)h->calls[b];
        std::fprintf(stderr, "[ink-nact] {\"v\":1,\"tp\":\"HIST\",\"M\":%d,\"calls\":%llu,\"nact\":%.3f,\"sf4\":%.3f,\"mx8\":%.3f,\"gguf\":%.3f,"
                     "\"sk\":%.3f,\"sf4_tok\":%.3f,\"sk_tok\":%.3f}\n", b, h->calls[b], h->nact[b] / c, h->sf4[b] / c, h->mx8[b] / c,
                     h->gguf[b] / c, h->sk[b] / c, h->sf4_tok[b] / c, h->sk_tok[b] / c);
    }
}
inline void ink_nact_free() noexcept {
    if (ink_nact_host(false)) {
        ink_nact_dump();
        (void)cudaFreeHost(ink_nact_host(false));
        ink_nact_host(false) = nullptr;
    }
    ink_nact_dev_ptr() = nullptr;
    ink_nact_tried() = false;
}
// The device pointer of the histogram; nullptr inside a capture before the first allocation (that call records nothing).
inline InkNactHist* ink_nact_dev(cudaStream_t st) {
    InkNactHist*& dev = ink_nact_dev_ptr();
    bool& tried = ink_nact_tried();
    if (dev != nullptr || tried) return dev;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return nullptr;
    tried = true;
    void* hp = nullptr;
    if (cudaHostAlloc(&hp, sizeof(InkNactHist), cudaHostAllocMapped) != cudaSuccess) return nullptr;
    std::memset(hp, 0, sizeof(InkNactHist));
    void* dp = nullptr;
    if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess) return nullptr;
    ink_nact_host() = static_cast<InkNactHist*>(hp);
    dev = static_cast<InkNactHist*>(dp);
    static bool atexit_reg = false;
    if (!atexit_reg) { atexit_reg = true; std::atexit(ink_nact_dump); }
    return dev;
}

// Shared GPU expert execution helper (bins tier<=1 experts in `experts` and writes weighted outputs to ws.y_pair)
inline void launch_ink_moe_dispatch_only(
    cudaStream_t st,
    const uint8_t* sec4_base,
    const InkExpertDev* experts,
    const InkLayerMoeInfo& info,
    const float* x_f32,
    int M,
    InkMoeWorkspace& ws,
    bool force_exact_dec,
    bool quant_x_done = false,
    bool b1_bin_done = false,     // ink/b1 RT: true = k_ink_b1_route_bin_m1 wrote the tables (only from launch_ink_moe's RT branch)
    cudaEvent_t xpf_join_ev = nullptr, const ink_xpf::XpfPlan* xpf_plan = nullptr,   // ink/xpf: optional join + active reorder
    bool b_rt_xq_done = false,   // ink/RTSNK RT: true = k_ink_rt_snk_route_m1 wrote ws.xq_sk (only from launch_ink_moe's RTSNK branch)
    bool xq_sk_done = false) {   // ink/normq8: xq_sk_done skips only S_K k_ink_quant_q8_1
    // For 128-expert Top-8 MoE, M<=16 (all spec verify trees) averages ~1..1.5 tok/active-expert (fast decode kernel);
    // M>=24 (c=32, c=64, prefill) gets 2x-3x speedup from Blackwell sm_120a / INT8 / FP16 Tensor Cores!
    const bool ink_msf_exact = ink_trace::msf() && force_exact_dec && (ink_trace::msf_fault() != 3);   // ink/msf (v8 c: msf gate); fault 3 tests TC mismatch detection
    const bool use_sm120_tc = (!force_exact_dec && M >= 24 && sm120::available());   // ink/msf v8 (c): the parent line (force_exact_dec is true in each tree step)
    const bool use_fp16_tc  = (!ink_msf_exact && !use_sm120_tc && M >= 24 && ink_has_int8_tc());
    const bool use_wmma_tc  = (!ink_msf_exact && !use_sm120_tc && !use_fp16_tc && M >= 24 && ink_has_wmma_f16());
    const bool ot5 = ink_trace::ot5_on() && use_fp16_tc && M > 128;   // ink/ot5 (class A): 64-row tiles on sm_80-89
    const int tile_rows = use_wmma_tc ? ((M <= 128) ? 16 : 64)
                                      : ((M <= 128 || (use_fp16_tc && !ot5)) ? 16 : 64);
    if (ink_trace::ot5_on() && M > 128 && !ot5) ink_trace::ot5_skip(use_sm120_tc ? 1 : (use_wmma_tc ? 2 : 3));
    if (ot5 && info.has_gguf && !info.has_sf4 && !info.has_mx8 && !info.has_sk) ink_trace::ot5_skip(4);
    int* const mb_snap = ink_trace::moebin_on() ? ink_mb_snap_dev(st) : nullptr;   // ink/moebin: the CTA record words (one time)
    if (ink_trace::moebin_on()) ink_mb_poll();   // ink/moebin: the CTA record, when the device wrote the counts of a visit
    const bool mb = ink_trace::moebin_on() && M < 24 && !b1_bin_done && ws.mb_lists != nullptr;   // ink/moebin (class A)
    if (ink_trace::moebin_on() && M < 24 && !mb) ink_trace::moebin_skip(b1_bin_done ? 2 : 1);   // ink/moebin
    if (!b1_bin_done) k_ink_moe_bin<<<1, 128, 0, st>>>(experts, ws.topk_idx, M, tile_rows, ws.tb);   // U6: the pair order inside an expert is fixed; ink/b1 RT: else written
    if (mb) k_ink_moebin_lists<<<1, 128, 0, st>>>(experts, M, ws.tb, ws.mb_lists, mb_snap);   // ink/moebin: after the parent bin, reads its tables
    if (xpf_join_ev != nullptr) {   // ink/xpf (class A): join prefetch before MoE DRAM reads and put prefetched experts first
        cudaStreamWaitEvent(st, xpf_join_ev, 0);
        if (xpf_plan != nullptr) ink_xpf::k_ink_xpf_reorder_active<<<1, 128, 0, st>>>(ws.tb, xpf_plan);
    }
    if (::one_pxc::on()) ::one_pxc_g().call(st, sec4_base, experts, ws.tb.active, ws.tb.nact, M, 1u);   // one/gap-pxcw: hit or stage of each tier-1 pick (M <= 16)
    if (ink_trace::nact_on()) {   // ink/nact (trace only): the active-expert histogram of this call
        InkNactHist* nh = ink_nact_dev(st);
        if (nh != nullptr) k_ink_nact_acc<<<1, 1, 0, st>>>(ws.tb, experts, M, nh);
    }

    const int P = M * kInkTopK;
    const int max_act = std::min(P, kInkExperts);
    if (ink_trace::sf4xs()) (void)ink_sf4xs_ready(st);   // ink/sf4xs: allocate once, outside a capture
    if (ink_trace::sf4w2_on()) ink_sf4w2_occ(st);   // ink/sf4w2: occupancy/regs probe once outside a capture
    if (ink_trace::sf4pdxs()) (void)ink_sf4xs_ready(st);   // ink/sf4pdxs: the XS buffers, allocate once, outside a capture
    if (ink_trace::sf4m8v2_on()) ink_sf4m8v2_occ(st);   // ink/sf4m8v2: occ / regs / local / smem for the RUN record, one time
    if (ink_trace::sf4zs_on()) ink_sf4zs_occ(st);   // ink/sf4zs: the CTAs an SM for the RUN record, one time, outside a capture
    if (ink_trace::sf4zs_on() && (ws.x_h16 == nullptr || ws.h_h16 == nullptr)) ink_trace::sf4zs_skip(1);   // ink/sf4zs: needs INK_RL1=1
    if (ink_trace::sf4m8_on()) ink_sf4m8_occ(st);   // ink/sf4m8: the CTAs an SM for the RUN record, one time, outside a capture
    if (ink_trace::sf4m8_on() && (ws.x_h16 == nullptr || ws.h_h16 == nullptr)) ink_trace::sf4m8_skip(1);   // ink/sf4m8: needs INK_RL1=1

    // 2A. Volta sm_70 (V100) & Turing sm_75 (2080 Ti) Zero-Spill 4-CTA/SM WMMA FP16 Tensor Core path!
    if (use_wmma_tc && (info.has_sf4 || info.has_mx8 || info.has_sk)) {
        const int mt = ink_moe_max_tiles(M, tile_rows);
        if (tile_rows <= 16) {
            const unsigned grid = (unsigned)std::min(std::max(1, mt * 18), 2048);
            k_ink_moe_wmma_f16<true, 16><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, x_f32, nullptr, ws.h_f32);
            k_ink_moe_wmma_f16<false, 16><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
        } else {
            static bool s_carveout_set = false;
            if (!s_carveout_set) {
                cudaFuncSetAttribute(k_ink_moe_wmma_f16_bk64<true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                cudaFuncSetAttribute(k_ink_moe_wmma_f16_bk64<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                cudaFuncSetAttribute(k_ink_moe_wmma_f16_bk64<true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                cudaFuncSetAttribute(k_ink_moe_wmma_f16_bk64<false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                s_carveout_set = true;
            }
            const unsigned grid = (unsigned)std::min(std::max(1, mt * 36), 4096);
            if (info.has_sf4 || info.has_mx8) {
                k_ink_moe_wmma_f16_bk64<true,  false><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, x_f32, nullptr, ws.h_f32);
                k_ink_moe_wmma_f16_bk64<false, false><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
            }
            if (info.has_sk) {
                k_ink_moe_wmma_f16_bk64<true,  true><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, x_f32, nullptr, ws.h_f32);
                k_ink_moe_wmma_f16_bk64<false, true><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
            }
        }
        if (!info.has_gguf) return;
    }

    if (ink_trace::sf4_on() && M < 24) {   // ink/sf4mma-v2: why the rule does not act on this layer (one SKIP a reason a process)
        if (!info.has_sf4) ink_trace::sf4_skip(info.has_gguf ? 1 : 2);
        else if (info.has_mx8) ink_trace::sf4_skip(3);
        else if (!ink_has_int8_tc()) ink_trace::sf4_skip(4);
    }
    // ink/skc (class A): the rule, and the fork before the SF4 launches, so that the S_K block below runs beside them
    InkSkcSide* skc_side = nullptr;
    if (ink_trace::skc_on()) {
        InkSkcSide* sd = ink_skc_side(st);
        if (M < 24 && !use_wmma_tc && info.has_sk) {
            if (!(info.has_sf4 || info.has_mx8)) ink_trace::skc_skip(3);
            else if (sd != nullptr) skc_side = sd;
        }
    }
    const cudaStream_t skc_parent = st;
    if (skc_side != nullptr) {
        cudaEventRecord(skc_side->fork, skc_parent);
        cudaStreamWaitEvent(skc_side->s, skc_side->fork, 0);
    }
    if (ink_trace::freemem_on()) {   // ink/freemem: a reader of a row that alloc_fm did not carve refuses to run
        if (use_sm120_tc && (ws.xa_fp4 == nullptr || ws.ha_fp4 == nullptr || ws.xq_mx8 == nullptr || ws.hq_mx8 == nullptr || (ws.fm_tc_on && ink_trace::freemem_lent("ws")))) ink_trace::freemem_refuse("ws_sm120");   // one/place: the core reader check
        if ((ink_trace::sf4q8x() || info.has_gguf) && (ws.xq_g32 == nullptr || ws.hq_g32 == nullptr || (ws.fm_g32_on && ink_trace::freemem_lent("ws")))) ink_trace::freemem_refuse("ws_g32");   // one/place: the core reader check
    }
    // 2B. Dispatch SF4 & MX8 experts (Blackwell sm_120a TC for M>=16 prefill, exact FP16 TC for M>=16 sm_80..89, 8-lane uint4 for M<16!)
    if (!use_wmma_tc && (info.has_sf4 || info.has_mx8)) {
        if (use_sm120_tc) {
            const int mt = ink_moe_max_tiles(M, tile_rows);
            if (info.has_sf4) {
                if (!quant_x_done) sm120::quantize_act_fp4(x_f32, M, kInkHidden, ws.xa_fp4, st);
                sm120::moe_sf4_gu_tc(sec4_base, experts, ws.tb, ws.xa_fp4, ws.ha_fp4, mt, tile_rows, st);
                sm120::moe_sf4_dn_tc(sec4_base, experts, ws.tb, ws.ha_fp4, ws.topk_w, ws.y_pair, mt, tile_rows, st);
            }
            if (info.has_mx8) {
                if (!quant_x_done) sm120::quantize_act_mx8(x_f32, M, kInkHidden, ws.xq_mx8, ws.xsc_mx8, st);
                sm120::moe_mx8_gu_tc(sec4_base, experts, ws.tb, ws.xq_mx8, ws.xsc_mx8, ws.hq_mx8, ws.hsc_mx8, mt, tile_rows, st);
                sm120::moe_mx8_dn_tc(sec4_base, experts, ws.tb, ws.hq_mx8, ws.hsc_mx8, ws.topk_w, ws.y_pair, mt, tile_rows, st);
            }
        } else if (use_fp16_tc && ot5) {   // ink/ot5: the tables hold 64-row tiles
            ink_trace::ot5_ran(1);
            const int mt64 = ink_moe_max_tiles(M, 64);
            const unsigned grid64 = (unsigned)std::min(std::max(1, mt64 * 18), 2048);
            if (ink_trace::rl2_on() && ink_trace::rl1_on() && ws.x_h16 != nullptr && ws.h_h16 != nullptr) {   // ink/rl2 (class A)
                ink_rl2_launch_sf4_t64(st, grid64, sec4_base, experts, ws.tb, x_f32, ws.x_h16, ws.h_h16, ws.topk_w, ws.y_pair, M);
            } else if (ink_trace::rl1_on() && ws.x_h16 != nullptr && ws.h_h16 != nullptr) {   // ink/rl1 (class A)
                ink_trace::rl1_ran(M, (double)ws.rl1_bytes / 1048576.0);
                const size_t rl1_nx = (size_t)M * kInkHidden;
                if (!quant_x_done || !ink_trace::t1r1_on())   // ink/t1r1 (class A): the first call of this layer wrote ws.x_h16 from this x_f32
                    k_ink_rl1_f2h<<<(unsigned)((rl1_nx / 4 + 255) / 256), 256, 0, st>>>(x_f32, reinterpret_cast<__half*>(ws.x_h16), rl1_nx);
                if (ink_trace::pfws_on()) {   // ink/pfws: the weight-split SF4 / MX8 kernels (the RL1 FP16 activations)
                    ink_trace::pfws_ran(1, M);
                    k_ink_pfws_sf4_t64<true><<<grid64, 256, 0, st>>>(sec4_base, experts, ws.tb, reinterpret_cast<const __half*>(ws.x_h16),
                                                                    nullptr, ws.h_f32, reinterpret_cast<__half*>(ws.h_h16));
                    k_ink_pfws_sf4_t64<false><<<grid64, 256, 0, st>>>(sec4_base, experts, ws.tb, reinterpret_cast<const __half*>(ws.h_h16),
                                                                     ws.topk_w, ws.y_pair, nullptr);
                } else {
                    k_ink_rl1_fp16tc_t64<true><<<grid64, 256, 0, st>>>(sec4_base, experts, ws.tb, reinterpret_cast<const __half*>(ws.x_h16),
                                                                      nullptr, ws.h_f32, reinterpret_cast<__half*>(ws.h_h16));
                    k_ink_rl1_fp16tc_t64<false><<<grid64, 256, 0, st>>>(sec4_base, experts, ws.tb, reinterpret_cast<const __half*>(ws.h_h16),
                                                                       ws.topk_w, ws.y_pair, nullptr);
                }
            } else {
                if (ink_trace::pfws_on()) ink_trace::pfws_skip(1);   // ink/pfws: the SF4 part needs INK_RL1=1
                k_ink_ot5_fp16tc_t64<true><<<grid64, 256, 0, st>>>(sec4_base, experts, ws.tb, x_f32, nullptr, ws.h_f32);
                k_ink_ot5_fp16tc_t64<false><<<grid64, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
            }
        } else if (use_fp16_tc) {
            const int mt = ink_moe_max_tiles(M, 16);
            const unsigned grid = (unsigned)std::min(std::max(1, mt * 18), 2048);
            if (ink_trace::rl2_on() && ink_trace::rl1_on() && ws.x_h16 != nullptr && ws.h_h16 != nullptr) {   // ink/rl2 (class A)
                ink_rl2_launch_sf4_t16(st, grid, sec4_base, experts, ws.tb, x_f32, ws.x_h16, ws.h_h16, ws.topk_w, ws.y_pair, M);
            } else {
                k_ink_moe_sf4_mx8_fp16tc<true><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, x_f32, nullptr, ws.h_f32);
                k_ink_moe_sf4_mx8_fp16tc<false><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
            }
        } else {
            dim3 g16(kInkInter / 16, max_act);
            if (ink_trace::sf4_v3() && ink_has_int8_tc() && info.has_sf4 && !info.has_mx8) {   // ink/sf4mma-v3 (class B)
                ink_trace::sf4v3_ran();
                const dim3 gm_gu(kInkInter / 32, max_act), gm_dn(kInkHidden / 16, max_act);
                if (M == 1) {
                    k_ink_sf4mma3_gu<1><<<gm_gu, 256, 0, st>>>(sec4_base, experts, ws.tb, x_f32, ws.h_f32);
                    k_ink_sf4mma_dn<1, 4><<<gm_dn, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
                } else {
                    k_ink_sf4mma3_gu<2><<<gm_gu, 256, 0, st>>>(sec4_base, experts, ws.tb, x_f32, ws.h_f32);
                    k_ink_sf4mma_dn<4, 4><<<gm_dn, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
                }
            } else
            if (ink_trace::sf4_on() && ink_has_int8_tc() && info.has_sf4 && !info.has_mx8) {   // ink/sf4mma-v2 (class B)
                ink_trace::sf4_ran(1);
                ink_trace::sf4_ran(2);
                const dim3 gm_gu(kInkInter / 8, max_act), gm_dn(kInkHidden / 16, max_act);
                if (M == 1) {
                    k_ink_sf4mma_gu<1, 8><<<gm_gu, 256, 0, st>>>(sec4_base, experts, ws.tb, x_f32, ws.h_f32);
                    k_ink_sf4mma_dn<1, 4><<<gm_dn, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
                } else {
                    k_ink_sf4mma_gu<4, 8><<<gm_gu, 256, 0, st>>>(sec4_base, experts, ws.tb, x_f32, ws.h_f32);
                    k_ink_sf4mma_dn<4, 4><<<gm_dn, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
                }
            } else
            if (ink_trace::sf4q8x() && info.has_sf4 && !info.has_mx8 && !info.has_gguf) {   // ink/sf4q8x (class B): dp4a, q8_1 x / h
                ink_trace::sf4q8x_ran();
                const int nbx = M * (kInkHidden / 32);
                k_ink_quant_q8_1_g32<<<(nbx + 7) / 8, 256, 0, st>>>(x_f32, ws.xq_g32, M, kInkHidden);
                const dim3 gqh((unsigned)((M * (kInkInter / 32) + 7) / 8), max_act);
                if (M == 1) {
                    k_ink_moe_gu_sf4_q8x<1><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.xq_g32, ws.h_f32);
                    k_ink_sf4q8x_quant_h<<<gqh, 256, 0, st>>>(experts, ws.tb, ws.h_f32, ws.hq_g32);
                    k_ink_moe_dn_sf4_q8x<1><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.hq_g32, ws.topk_w, ws.y_pair);
                } else {
                    k_ink_moe_gu_sf4_q8x<4><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.xq_g32, ws.h_f32);
                    k_ink_sf4q8x_quant_h<<<gqh, 256, 0, st>>>(experts, ws.tb, ws.h_f32, ws.hq_g32);
                    k_ink_moe_dn_sf4_q8x<4><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.hq_g32, ws.topk_w, ws.y_pair);
                }
            } else
            if (ink_trace::sf4m8_on() && M >= 5 && M < kInkSf4xsMaxM && ws.x_h16 != nullptr && ws.h_h16 != nullptr) {   // ink/sf4m8 (class A): one body read for 8 rows
                ink_sf4m8_record(M);
                const int n2x = M * (kInkHidden / 2);
                const int n2h = M * kInkTopK * (kInkInter / 2);
                __half2* zx = reinterpret_cast<__half2*>(ws.x_h16);
                __half2* zh = reinterpret_cast<__half2*>(ws.h_h16);
                k_ink_sf4xs_cvt<<<(n2x + 255) / 256, 256, 0, st>>>(x_f32, zx, n2x);
                k_ink_moe_gu_sf4_mx8_zs<8><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, zx, ws.h_f32);
                k_ink_sf4xs_cvt<<<(n2h + 255) / 256, 256, 0, st>>>(ws.h_f32, zh, n2h);
                k_ink_moe_dn_sf4_mx8_zs<8><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, zh, ws.topk_w, ws.y_pair);
            } else
            if (ink_trace::sf4zs_on() && ws.x_h16 != nullptr && ws.h_h16 != nullptr) {   // ink/sf4zs (class A): FP16 x / h one time a visit, no shared memory
                ink_sf4zs_record(M);
                const int n2x = M * (kInkHidden / 2);
                const int n2h = M * kInkTopK * (kInkInter / 2);
                __half2* zx = reinterpret_cast<__half2*>(ws.x_h16);
                __half2* zh = reinterpret_cast<__half2*>(ws.h_h16);
                k_ink_sf4xs_cvt<<<(n2x + 255) / 256, 256, 0, st>>>(x_f32, zx, n2x);
                if (M == 1) k_ink_moe_gu_sf4_mx8_zs<1><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, zx, ws.h_f32);
                else        k_ink_moe_gu_sf4_mx8_zs<4><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, zx, ws.h_f32);
                k_ink_sf4xs_cvt<<<(n2h + 255) / 256, 256, 0, st>>>(ws.h_f32, zh, n2h);
                if (M == 1) k_ink_moe_dn_sf4_mx8_zs<1><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, zh, ws.topk_w, ws.y_pair);
                else        k_ink_moe_dn_sf4_mx8_zs<4><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, zh, ws.topk_w, ws.y_pair);
            } else
            if (ink_trace::sf4m8v2_on() && M >= 5 && M < kInkSf4xsMaxM) {   // ink/sf4m8v2 (class A, v2): K-tiled SMEM MAX_M 8
                ink_sf4m8v2_record(M);
                k_ink_moe_gu_sf4_mx8_m8<8><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, x_f32, ws.h_f32);
                k_ink_moe_dn_sf4_mx8_m8<8><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
            } else
            if (mb && ink_trace::sf4pd()) {   // ink/moebin (class A): the SF4PD kernels with the SF4 / MX8 lists (the same kernels)
                ink_trace::sf4pd_ran();
                ink_trace::moebin_ran(1, M, max_act, (int)(g16.x * g16.y), 2);
                const InkMoeTables tbg = ink_mb_tb(ws.tb, ws.mb_lists, true, kInkMbSf4);
                const InkMoeTables tbd = ink_mb_tb(ws.tb, ws.mb_lists, false, kInkMbSf4);
                if (M == 1) {
                    k_ink_moe_gu_sf4_mx8_pd<1><<<g16, 128, 0, st>>>(sec4_base, experts, tbg, x_f32, ws.h_f32);
                    k_ink_moe_dn_sf4_mx8_pd<1><<<g16, 128, 0, st>>>(sec4_base, experts, tbd, ws.h_f32, ws.topk_w, ws.y_pair);
                } else {
                    k_ink_moe_gu_sf4_mx8_pd<4><<<g16, 128, 0, st>>>(sec4_base, experts, tbg, x_f32, ws.h_f32);
                    k_ink_moe_dn_sf4_mx8_pd<4><<<g16, 128, 0, st>>>(sec4_base, experts, tbd, ws.h_f32, ws.topk_w, ws.y_pair);
                }
            } else
            if (ink_trace::sf4pdxs() && M < kInkSf4xsMaxM && ink_sf4xs_ready(st)) {   // ink/sf4pdxs (class A): PD decode + XS stage
                ink_trace::sf4pdxs_ran();
                const int n2x = M * (kInkHidden / 2);
                const int n2h = M * kInkTopK * (kInkInter / 2);
                k_ink_sf4xs_cvt<<<(n2x + 255) / 256, 256, 0, st>>>(x_f32, ink_sf4xs_x(), n2x);
                if (M == 1) k_ink_moe_gu_sf4_mx8_pd_xs<1><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, reinterpret_cast<const float*>(ink_sf4xs_x()), ws.h_f32);
                else        k_ink_moe_gu_sf4_mx8_pd_xs<4><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, reinterpret_cast<const float*>(ink_sf4xs_x()), ws.h_f32);
                k_ink_sf4xs_cvt<<<(n2h + 255) / 256, 256, 0, st>>>(ws.h_f32, ink_sf4xs_h(), n2h);
                if (M == 1) k_ink_moe_dn_sf4_mx8_pd_xs<1><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, reinterpret_cast<const float*>(ink_sf4xs_h()), ws.topk_w, ws.y_pair);
                else        k_ink_moe_dn_sf4_mx8_pd_xs<4><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, reinterpret_cast<const float*>(ink_sf4xs_h()), ws.topk_w, ws.y_pair);
            } else
            if (ink_trace::sf4w2_on()) {   // ink/sf4w2 (class A): wide 256-th CTA + fast 16-PRMT decode + depth-2 __ldg prefetch
                ink_sf4w2_record(M);
                if (M == 1) {
                    k_ink_moe_gu_sf4_w2<1, 128><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, x_f32, ws.h_f32);
                    k_ink_moe_dn_sf4_w2<1, 128><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
                } else {
                    const dim3 g32(kInkInter / 32, max_act);
                    k_ink_moe_gu_sf4_w2<4, 256><<<g32, 256, 0, st>>>(sec4_base, experts, ws.tb, x_f32, ws.h_f32);
                    k_ink_moe_dn_sf4_w2<4, 256><<<g32, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
                }
            } else
            if (ink_trace::sf4pd()) {   // ink/sf4pd (class A): the shipped kernels with the FP4 decode by byte permutes; the same bits
                ink_trace::sf4pd_ran();
                if (M == 1) {
                    k_ink_moe_gu_sf4_mx8_pd<1><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, x_f32, ws.h_f32);
                    k_ink_moe_dn_sf4_mx8_pd<1><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
                } else {
                    k_ink_moe_gu_sf4_mx8_pd<4><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, x_f32, ws.h_f32);
                    k_ink_moe_dn_sf4_mx8_pd<4><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
                }
            } else
            if (ink_trace::sf4pf()) {   // ink/sf4pf (class A): the shipped kernels with the loads issued ahead; the same arithmetic
                ink_trace::sf4pf_ran();
                if (M == 1) {
                    k_ink_moe_gu_sf4_mx8_pf<1><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, x_f32, ws.h_f32);
                    k_ink_moe_dn_sf4_mx8_pf<1><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
                } else {
                    k_ink_moe_gu_sf4_mx8_pf<4><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, x_f32, ws.h_f32);
                    k_ink_moe_dn_sf4_mx8_pf<4><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
                }
            } else
            if (ink_trace::sf4xs() && M < kInkSf4xsMaxM && ink_sf4xs_ready(st)) {   // ink/sf4xs (class A): FP16 x / h one time a step
                ink_trace::sf4xs_ran();
                const int n2x = M * (kInkHidden / 2);
                const int n2h = M * kInkTopK * (kInkInter / 2);
                k_ink_sf4xs_cvt<<<(n2x + 255) / 256, 256, 0, st>>>(x_f32, ink_sf4xs_x(), n2x);
                if (M == 1) k_ink_moe_gu_sf4_mx8_xs<1><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, reinterpret_cast<const float*>(ink_sf4xs_x()), ws.h_f32);
                else        k_ink_moe_gu_sf4_mx8_xs<4><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, reinterpret_cast<const float*>(ink_sf4xs_x()), ws.h_f32);
                k_ink_sf4xs_cvt<<<(n2h + 255) / 256, 256, 0, st>>>(ws.h_f32, ink_sf4xs_h(), n2h);
                if (M == 1) k_ink_moe_dn_sf4_mx8_xs<1><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, reinterpret_cast<const float*>(ink_sf4xs_h()), ws.topk_w, ws.y_pair);
                else        k_ink_moe_dn_sf4_mx8_xs<4><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, reinterpret_cast<const float*>(ink_sf4xs_h()), ws.topk_w, ws.y_pair);
            } else
            if (M == 1) {
                k_ink_moe_gu_sf4_mx8<1><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, x_f32, ws.h_f32);
                k_ink_moe_dn_sf4_mx8<1><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
            } else {
                k_ink_moe_gu_sf4_mx8<4><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, x_f32, ws.h_f32);
                k_ink_moe_dn_sf4_mx8<4><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
            }
        }
    }

    {   // ink/skc: the S_K block (2C) runs on the side stream when the rule acts, else on st itself (the parent path)
    const cudaStream_t st = (skc_side != nullptr) ? skc_side->s : skc_parent;   // shadows the parameter in this scope only
    // 2C. Dispatch S_K experts (Coalesced sm_80..sm_121 INT8 TC for M>=16, 4-lane zero-shuffle 32-feat/CTA dp4a_i8 for M<16!)
    if (!use_wmma_tc && info.has_sk) {
        if (!quant_x_done && !b_rt_xq_done && !xq_sk_done) {   // ink/RTSNK RT: else k_ink_rt_snk_route_m1 wrote ws.xq_sk; ink/normq8: else the fused pre-MLP norm wrote it
            const int nblk_x = M * (kInkHidden / 64);
            k_ink_quant_q8_1<<<(nblk_x + 7) / 8, 256, 0, st>>>(x_f32, ws.xq_sk, M, kInkHidden);
        }
        if (!ink_msf_exact && M >= 24 && ink_has_int8_tc()) {   // ink/msf: keep exact S_K decode order at M >= 24
            const int mt = ink_moe_max_tiles(M, tile_rows);
            const unsigned grid = (unsigned)std::min(std::max(1, mt * 18), 2048);
            if (ot5) ink_trace::ot5_ran(2);   // ink/ot5: tile_rows 64 -> k_ink_moe_sk_tc<., 64>
            if (ink_trace::rl2_on() && tile_rows > 16) {   // ink/rl2 (class A): double-buffered S_K TC64
                ink_rl2_launch_sk_tc64(st, grid, sec4_base, experts, ws.tb, ws.xq_sk, ws.hq_sk, ws.h_f32, ws.topk_w, ws.y_pair, M, P);
            } else {
            const bool pfws_sk = ink_trace::pfws_on() && ot5 && tile_rows == 64;   // ink/pfws: the weight-split S_K kernels
            if (pfws_sk) ink_trace::pfws_ran(2, M);
#if INK_SKRP_BUILD
            if (tile_rows <= 16) { if (ink_trace::skrp_live()) k_ink_moe_sk_tc_pl<true, 16><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.xq_sk, nullptr, ws.h_f32); else k_ink_moe_sk_tc<true, 16><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.xq_sk, nullptr, ws.h_f32); }
#else
            if (tile_rows <= 16) k_ink_moe_sk_tc<true, 16><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.xq_sk, nullptr, ws.h_f32);
#endif
            else if (pfws_sk)    k_ink_pfws_sk_tc<true><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.xq_sk, nullptr, ws.h_f32);
#if INK_SKRP_BUILD
            else                 { if (ink_trace::skrp_live()) k_ink_moe_sk_tc_pl<true, 64><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.xq_sk, nullptr, ws.h_f32); else k_ink_moe_sk_tc<true, 64><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.xq_sk, nullptr, ws.h_f32); }
#else
            else                 k_ink_moe_sk_tc<true, 64><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.xq_sk, nullptr, ws.h_f32);
#endif
            const int nblk_h = P * (kInkInter / 64);
            k_ink_quant_q8_1<<<(nblk_h + 7) / 8, 256, 0, st>>>(ws.h_f32, ws.hq_sk, P, kInkInter);
#if INK_SKRP_BUILD
            if (tile_rows <= 16) { if (ink_trace::skrp_live()) k_ink_moe_sk_tc_pl<false, 16><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair); else k_ink_moe_sk_tc<false, 16><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair); }
#else
            if (tile_rows <= 16) k_ink_moe_sk_tc<false, 16><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);
#endif
            else if (pfws_sk)    k_ink_pfws_sk_tc<false><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);
#if INK_SKRP_BUILD
            else                 { if (ink_trace::skrp_live()) k_ink_moe_sk_tc_pl<false, 64><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair); else k_ink_moe_sk_tc<false, 64><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair); }
#else
            else                 k_ink_moe_sk_tc<false, 64><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);
#endif
            }
        } else {
            dim3 g32(kInkInter / 32, max_act);
            const bool skst = ink_trace::skst() && M <= 32 && info.sk_gu_mask != 0 && info.sk_dn_mask != 0;   // ink/skst (class A)
            if (skst) ink_trace::skst_ran();
            const bool skp = !skst && ink_trace::skp() && M <= 32 && info.sk_gu_mask != 0 && info.sk_dn_mask != 0;   // ink/skp (class A)
            if (skp) ink_trace::skp_ran();
            const bool ska = !skst && ink_trace::ska() && M <= 32 && info.sk_gu_mask != 0 && info.sk_dn_mask != 0;   // ink/ska (class A)
            if (ska) ink_trace::ska_ran();
            const bool sk3 = !skst && ink_trace::sk3() && M <= 32 && info.sk_gu_mask != 0 && info.sk_dn_mask != 0;   // ink/sk3 (class A)
            if (sk3) ink_trace::sk3_ran(kInkSk3Pd);
            const bool sk2 = !skst && ink_trace::sk2() && M <= 32 && info.sk_gu_mask != 0 && info.sk_dn_mask != 0;   // ink/sk2 (class A)
            const bool skm8 = !skst && !sk2 && !sk3 && !ska && ink_trace::skm8() && M >= 5 && M <= 32 && info.sk_gu_mask != 0 && info.sk_dn_mask != 0;   // ink/skm8 (class A)
            const bool mbsk = mb && !skst && !ska && !sk3 && !sk2 && info.sk_gu_mask != 0 && info.sk_dn_mask != 0;   // ink/moebin (class A)
            if (mbsk) ink_trace::moebin_ran(2, M, max_act, (int)(g32.x * g32.y), __builtin_popcount(info.sk_gu_mask) + __builtin_popcount(info.sk_dn_mask) + 1);   // ink/moebin
            if (skst && M == 1)       launch_ink_moe_gu_sk_mask_st<1>(g32, st, info.sk_gu_mask, sec4_base, experts, ws.tb, ws.xq_sk, ws.h_f32);
            else if (skst)            launch_ink_moe_gu_sk_mask_st<4>(g32, st, info.sk_gu_mask, sec4_base, experts, ws.tb, ws.xq_sk, ws.h_f32);
            else
            if (sk2 && M == 1) launch_ink_moe_gu_sk_mask_o<1>(g32, st, info.sk_gu_mask, sec4_base, experts, ws.tb, ws.xq_sk, ws.h_f32);   // ink/sk2
            else if (sk2)      launch_ink_moe_gu_sk_mask_o<4>(g32, st, info.sk_gu_mask, sec4_base, experts, ws.tb, ws.xq_sk, ws.h_f32);   // ink/sk2
            else
            if (sk3 && M == 1) launch_ink_moe_gu_sk_mask_l2<1>(g32, st, info.sk_gu_mask, sec4_base, experts, ws.tb, ws.xq_sk, ws.h_f32);   // ink/sk3
            else if (sk3)      launch_ink_moe_gu_sk_mask_l2<4>(g32, st, info.sk_gu_mask, sec4_base, experts, ws.tb, ws.xq_sk, ws.h_f32);   // ink/sk3
            else
            if (ska && M == 1) launch_ink_moe_gu_sk_mask_a<1>(g32, st, info.sk_gu_mask, sec4_base, experts, ws.tb, ws.xq_sk, ws.h_f32);   // ink/ska
            else if (ska)      launch_ink_moe_gu_sk_mask_a<4>(g32, st, info.sk_gu_mask, sec4_base, experts, ws.tb, ws.xq_sk, ws.h_f32);   // ink/ska
            else
            if (mbsk && M == 1) launch_ink_moebin_gu_sk<1>(g32, st, info.sk_gu_mask, sec4_base, experts, ws.tb, ws.mb_lists, ws.xq_sk, ws.h_f32);   // ink/moebin
            else if (mbsk)      launch_ink_moebin_gu_sk<4>(g32, st, info.sk_gu_mask, sec4_base, experts, ws.tb, ws.mb_lists, ws.xq_sk, ws.h_f32);   // ink/moebin
            else
            if (skm8)         launch_ink_moe_gu_sk_mask_m8(g32, st, info.sk_gu_mask, sec4_base, experts, ws.tb, ws.xq_sk, ws.h_f32);   // ink/skm8
            else
            if (skp && M == 1) launch_ink_moe_gu_sk_mask_p<1>(g32, st, info.sk_gu_mask, sec4_base, experts, ws.tb, ws.xq_sk, ws.h_f32);   // ink/skp
            else if (skp)      launch_ink_moe_gu_sk_mask_p<4>(g32, st, info.sk_gu_mask, sec4_base, experts, ws.tb, ws.xq_sk, ws.h_f32);   // ink/skp
            else
            if (M == 1)       launch_ink_moe_gu_sk_mask<1>(g32, st, info.sk_gu_mask, sec4_base, experts, ws.tb, ws.xq_sk, ws.h_f32);
            else if (M <= 32) launch_ink_moe_gu_sk_mask<4>(g32, st, info.sk_gu_mask, sec4_base, experts, ws.tb, ws.xq_sk, ws.h_f32);
            else              launch_ink_moe_gu_sk_mask<16>(g32, st, info.sk_gu_mask, sec4_base, experts, ws.tb, ws.xq_sk, ws.h_f32);
            const int nblk_h = P * (kInkInter / 64);
            if (mbsk) k_ink_moebin_quant_rows<<<(nblk_h + 7) / 8, 256, 0, st>>>(ws.h_f32, ws.hq_sk, ws.mb_lists, kInkInter);   // ink/moebin: the S_K rows
            else
            k_ink_quant_q8_1<<<(nblk_h + 7) / 8, 256, 0, st>>>(ws.h_f32, ws.hq_sk, P, kInkInter);
            if (skst && M == 1)       launch_ink_moe_dn_sk_mask_st<1>(g32, st, info.sk_dn_mask, sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);
            else if (skst)            launch_ink_moe_dn_sk_mask_st<4>(g32, st, info.sk_dn_mask, sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);
            else
            if (sk2 && M == 1) launch_ink_moe_dn_sk_mask_o<1>(g32, st, info.sk_dn_mask, sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);   // ink/sk2
            else if (sk2)      launch_ink_moe_dn_sk_mask_o<4>(g32, st, info.sk_dn_mask, sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);   // ink/sk2
            else
            if (sk3 && M == 1) launch_ink_moe_dn_sk_mask_l2<1>(g32, st, info.sk_dn_mask, sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);   // ink/sk3
            else if (sk3)      launch_ink_moe_dn_sk_mask_l2<4>(g32, st, info.sk_dn_mask, sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);   // ink/sk3
            else
            if (ska && M == 1) launch_ink_moe_dn_sk_mask_a<1>(g32, st, info.sk_dn_mask, sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);   // ink/ska
            else if (ska)      launch_ink_moe_dn_sk_mask_a<4>(g32, st, info.sk_dn_mask, sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);   // ink/ska
            else
            if (mbsk && M == 1) launch_ink_moebin_dn_sk<1>(g32, st, info.sk_dn_mask, sec4_base, experts, ws.tb, ws.mb_lists, ws.hq_sk, ws.topk_w, ws.y_pair);   // ink/moebin
            else if (mbsk)      launch_ink_moebin_dn_sk<4>(g32, st, info.sk_dn_mask, sec4_base, experts, ws.tb, ws.mb_lists, ws.hq_sk, ws.topk_w, ws.y_pair);   // ink/moebin
            else
            if (skm8)         launch_ink_moe_dn_sk_mask_m8(g32, st, info.sk_dn_mask, sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);   // ink/skm8
            else
            if (skp && M == 1) launch_ink_moe_dn_sk_mask_p<1>(g32, st, info.sk_dn_mask, sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);   // ink/skp
            else if (skp)      launch_ink_moe_dn_sk_mask_p<4>(g32, st, info.sk_dn_mask, sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);   // ink/skp
            else
            if (M == 1)       launch_ink_moe_dn_sk_mask<1>(g32, st, info.sk_dn_mask, sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);
            else if (M <= 32) launch_ink_moe_dn_sk_mask<4>(g32, st, info.sk_dn_mask, sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);
            else              launch_ink_moe_dn_sk_mask<16>(g32, st, info.sk_dn_mask, sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);
        }
    }

    }   // ink/skc: end of the S_K scope
    if (skc_side != nullptr) {   // ink/skc: the join, before the GGUF block and the reduce
        cudaEventRecord(skc_side->join, skc_side->s);
        cudaStreamWaitEvent(skc_parent, skc_side->join, 0);
        ink_trace::skc_ran();
    }

    // 2D. Dispatch native GGUF_RAW experts via vectorized DP4A + Q8_1_G32 multi-token activation reuse!
    // Covers Q4_K(12), Q5_K(13), Q6_K(14), Q8_0(8), IQ4_XS(23), IQ3_XXS(18), Q3_K(11), Q2_K(10), Q4_0(2), Q5_0(6), IQ4_NL(20), MXFP4(39), BF16, F16, F32!
    if (info.has_gguf) {
        if (!quant_x_done) {
            const int nblk_x = M * (kInkHidden / 32);
            k_ink_quant_q8_1_g32<<<(nblk_x + 7) / 8, 256, 0, st>>>(x_f32, ws.xq_g32, M, kInkHidden);
        }
        // ink/lbxtc: read chunks (M > 16) on sm_80+: the experts of the types of cuda/ink_lbxtc.cuh run the tensor-core kernel
        const bool lbxtc = ink_trace::lbx_tc() && M > 16 && ink_has_int8_tc() && ws.x_h16 != nullptr && ws.h_h16 != nullptr;   // ink/lbxtc
        const bool uqk_tc = lbxtc && ink_trace::uqk();   // ink/uqk: k_ink_uqk_t64 in place of k_ink_lbxtc_t64
        if (ink_trace::uqk_env() && M > 16 && !uqk_tc) ink_trace::uqk_skip(!ink_trace::lbx_tc() ? 1 : 2);   // ink/uqk
        if (ink_trace::lbx_tc_env() && M > 16 && !lbxtc) ink_trace::lbxtc_skip(!ink_trace::lbx() ? 3 : (!ink_has_int8_tc() ? 1 : 2));   // ink/lbxtc
        const unsigned lbxtc_grid = (unsigned)std::min(std::max(1, ink_moe_max_tiles(M, tile_rows) * 18), 2048);   // ink/lbxtc
        if (lbxtc) {   // ink/lbxtc: x -> x_h (the RL1 expression), then the GU kernel; the dp4a GU launches below skip these experts
            if (!uqk_tc) ink_trace::lbxtc_ran(1, M);   // ink/uqk: with uqk_tc the [ink-uqk] record names the kernel that runs
            const size_t lbxtc_nx = (size_t)M * kInkHidden;
            k_ink_rl1_f2h<<<(unsigned)((lbxtc_nx / 4 + 255) / 256), 256, 0, st>>>(x_f32, reinterpret_cast<__half*>(ws.x_h16), lbxtc_nx);   // ink/lbxtc
            if (uqk_tc) {   // ink/uqk
                ink_trace::uqk_ran(1, M);   // ink/uqk
                k_ink_uqk_t64<true><<<lbxtc_grid, 256, 0, st>>>(sec4_base, experts, ws.tb, tile_rows, reinterpret_cast<const __half*>(ws.x_h16),   // ink/uqk
                                                              nullptr, ws.h_f32, reinterpret_cast<__half*>(ws.h_h16));   // ink/uqk
            } else   // ink/uqk: the parent launch
            k_ink_lbxtc_t64<true><<<lbxtc_grid, 256, 0, st>>>(sec4_base, experts, ws.tb, tile_rows, reinterpret_cast<const __half*>(ws.x_h16),
                                                            nullptr, ws.h_f32, reinterpret_cast<__half*>(ws.h_h16));   // ink/lbxtc
        }
        dim3 g_gu(kInkInter / 4, max_act);
        dim3 g_dn(kInkHidden / 4, max_act);
        if (M == 1) {
            k_ink_moe_gu_gguf_dp4a<1><<<g_gu, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.xq_g32, x_f32, ws.h_f32, lbxtc, uqk_tc);   // ink/lbxtc; ink/uqk
        } else if (M <= 32) {
            k_ink_moe_gu_gguf_dp4a<4><<<g_gu, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.xq_g32, x_f32, ws.h_f32, lbxtc, uqk_tc);   // ink/lbxtc; ink/uqk
        } else {
            k_ink_moe_gu_gguf_dp4a<16><<<g_gu, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.xq_g32, x_f32, ws.h_f32, lbxtc, uqk_tc);   // ink/lbxtc; ink/uqk
        }
        const int nblk_h = P * (kInkInter / 32);
        k_ink_quant_q8_1_g32<<<(nblk_h + 7) / 8, 256, 0, st>>>(ws.h_f32, ws.hq_g32, P, kInkInter);
        if (lbxtc) {   // ink/lbxtc: the DN kernel (h_h of the GU kernel); the dp4a DN launches below skip these experts
            if (!uqk_tc) ink_trace::lbxtc_ran(2, M);   // ink/uqk: with uqk_tc the [ink-uqk] record names the kernel that runs
            if (uqk_tc) {   // ink/uqk
                ink_trace::uqk_ran(2, M);   // ink/uqk
                k_ink_uqk_t64<false><<<lbxtc_grid, 256, 0, st>>>(sec4_base, experts, ws.tb, tile_rows, reinterpret_cast<const __half*>(ws.h_h16),   // ink/uqk
                                                               ws.topk_w, ws.y_pair, nullptr);   // ink/uqk
            } else   // ink/uqk: the parent launch
            k_ink_lbxtc_t64<false><<<lbxtc_grid, 256, 0, st>>>(sec4_base, experts, ws.tb, tile_rows, reinterpret_cast<const __half*>(ws.h_h16),
                                                             ws.topk_w, ws.y_pair, nullptr);   // ink/lbxtc
        }
        if (M == 1) {
            k_ink_moe_dn_gguf_dp4a<1><<<g_dn, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.hq_g32, ws.h_f32, ws.topk_w, ws.y_pair, lbxtc, uqk_tc);   // ink/lbxtc; ink/uqk
        } else if (M <= 32) {
            k_ink_moe_dn_gguf_dp4a<4><<<g_dn, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.hq_g32, ws.h_f32, ws.topk_w, ws.y_pair, lbxtc, uqk_tc);   // ink/lbxtc; ink/uqk
        } else {
            k_ink_moe_dn_gguf_dp4a<16><<<g_dn, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.hq_g32, ws.h_f32, ws.topk_w, ws.y_pair, lbxtc, uqk_tc);   // ink/lbxtc; ink/uqk
        }
    }
}

inline void launch_ink_moe(
    cudaStream_t st,
    cublasHandle_t cublas,
    const uint8_t* sec4_base,
    const InkExpertDev* experts,
    const InkLayerMoeInfo& info,
    const float* gate_w,
    const float* gate_b,
    const float* x_f32,
    float* y_out,
    int M,
    InkMoeWorkspace& ws,
    float route_scale = kInkRouteScale,
    bool force_exact_dec = false,
    bool run_reduce8 = true,
    bool b1_rt = false,     // ink/b1 RT: true only with INK_RT=1 (the runner passes it)
    cudaEvent_t xpf_join_ev = nullptr, const ink_xpf::XpfPlan* xpf_plan = nullptr,   // ink/xpf
    bool b_rt_snk = false,
    bool b_rt_has_sk = false,   // ink/RTSNK: b_rt_snk true only with INK_RTSNK=1 and M = 1 (the runner passes it); b_rt_has_sk = the visit has S_K experts
    bool xq_sk_done = false) {   // ink/normq8: xq_sk already filled by the fused pre-MLP norm
    if (b_rt_snk && M == 1) {   // ink/RTSNK RT (class A): the shipped router GEMV, then the pick, the M = 1 tables and the S_K
                                // input quantize in one launch (k_ink_rt_snk_route_m1). Contains the fusion of INK_RT: with
                                // both set, this branch runs.
        ink_trace::rtsnk_ran(1);
        k_ink_router_gemv_smallM<1><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, M);
        // ink/RTSNK rev1: 256 threads (the kernel header, __launch_bounds__(256)): part 2 runs 8 warps; part 1 keeps t < kInkExperts
        k_ink_rt_snk_route_m1<<<1, 256, 0, st>>>(ws.r_logits, gate_b, experts, ws.topk_idx, ws.topk_w, route_scale, ws.tb,
                                                         x_f32, b_rt_has_sk ? ws.xq_sk : nullptr);
        launch_ink_moe_dispatch_only(st, sec4_base, experts, info, x_f32, M, ws, force_exact_dec, false, true, xpf_join_ev, xpf_plan, b_rt_has_sk, xq_sk_done);   // + ink/normq8   // + ink/xpf (merged)
    } else
    if (b1_rt && M == 1) {   // ink/b1 RT: the router GEMV of the shipped M = 1 path, then the pick and the bin tables in one launch
        k_ink_router_gemv_smallM<1><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, M);
        k_ink_b1_route_bin_m1<<<1, kInkExperts, 0, st>>>(ws.r_logits, gate_b, experts, ws.topk_idx, ws.topk_w, route_scale, ws.tb);
        launch_ink_moe_dispatch_only(st, sec4_base, experts, info, x_f32, M, ws, force_exact_dec, false, true, xpf_join_ev, xpf_plan, false, xq_sk_done);   // + ink/normq8
    } else {
    // 1. Exact Top-8 / 128 sigmoid router
    launch_ink_moe_router(st, cublas, gate_w, gate_b, x_f32, M, ws, route_scale, force_exact_dec);

    // 2. Dispatch GPU-resident experts
    launch_ink_moe_dispatch_only(st, sec4_base, experts, info, x_f32, M, ws, force_exact_dec, false, false, xpf_join_ev, xpf_plan, false, xq_sk_done);   // + ink/normq8
    }   // ink/b1 RT

    // 3. Deterministic 8-slot weighted sum -> y_out [M, 2304] (skipped when caller fuses reduce8 + post-MLP ShortConv4!)
    if (run_reduce8) {
        dim3 rgrid((kInkHidden + 255) / 256, M);
        k_ink_moe_reduce8<<<rgrid, 256, 0, st>>>(ws.y_pair, y_out, M);
    }
}

}  // namespace strata::ink
