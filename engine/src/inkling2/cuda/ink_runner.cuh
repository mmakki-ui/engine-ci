// engine/src/inkling2/cuda/ink_runner.cuh - Complete 48-Visit Inkling-2-Mini CUDA Runner (B=1..64, Tree-16, Full CUDA Graph, sm_70..sm_121a)
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#pragma once

#include "ink_attn.cuh"
#include "ink_skva.cuh"   // ink/skva (class A): bit-identical shared-KV split-K verify attention (INK_SKVA=1|2)
#include "ink_fg_pf8.cuh"   // ink/fgpf8 (UB-T6): INK_PF_FLASH_GQA=4
#include "ink_pfattn.cuh"   // ink/pfattn (class B): GQA-native L2-resident prefill attention (INK_PFATTN=1)
#include "ink_atpf.cuh"   // ink/atpf: split-K attention with the next key's loads in flight (lever ATPF, class A)
#include "ink_relf.cuh"   // ink/relf (AT-1, class A): fused shared-memory rel bias in split-K attention (INK_RELF=1)
#include "ink_tcattn.cuh"   // ink/tcattn (class B): tensor-core split-K global decode/verify attention (INK_TCATTN=1)
#include "ink_cuda.cuh"
#include "ink_attilp3.cuh"   // ink/attilp3 (AT-2, class A): interleaved warp_sum, hoisted rt, 1-barrier merge (INK_ATTILP3=1)
#include "ink_hc2_gemv.cuh"   // ink/hc2-v3: the direct S6_K head GEMV (lever HC2, class B)
#include "ink_hc2tc.cuh"   // ink/hc2tc (class B): Tensor Core m16n8k16 BF16 S6_K head GEMV (INK_HC2TC=1..3)
#include "ink_hybrid.cuh"
#include "ink_kernels.cuh"
#include "ink_manifest.hpp"
#include "ink_moe_cuda.cuh"
#include "ink_normq8.cuh"   // ink/normq8 (class A): fused RMSNorm + Q8_1_G64 emission (INK_NORMQ8=1)

#include "strata/artifact/strata_reader.hpp"
#include "../ink_trace.h"   // ink/trace fork: INK_TRACE records, INK_LOOPS
#include "../../one/core/one_sched.hpp"   // one/para-o9: the wavefront rows of the S1 table (STRATA_ONE_SCHED=wavefront; else no effect)
#include "../ink_df2g.h"   // ink/df2g: the DFlash2 drafter on a GGUF target with no DSpark tensors
#include "../../one/opt/one_flat_verify.hpp"   // one/para-flatv: R1V2 tree verify (STRATA_ONE_FLATV; unset = no effect)
#include "../../one/core/one_store_cap.hpp"   // one/foldrest-E3: the RAM tier cap of the core store (STRATA_ONE_STORE; unset = the parent cap)
#include "../../one/core/one_graph_cache.hpp"   // unit GRAPH: the CUDA graph cache of the one engine (the base class of InkCudaRunner)
#include "../ink_one_rows.hpp"
#include "../../one/core/one_family.hpp"   // one/core: strata_fam_expert_row for Wrap::experts()
#include "../ink_expert_fam.h"           // ink2::ExpertPortBind shared expert-port trampoline helper
#include "../../one/trace/one_trace_mark.hpp"   // ink/trace T2: the word marker of the ONE trace (trace_mark_launch; INK_TRACE only)
#include "../../one/core/one_vmm_pool.hpp"   // one/b1b (UB-T1): the elastic expert pool of the core (B1a); STRATA_ONE_PLACE_POOL=elastic, unset = no effect
#include "../../one/core/one_mover.hpp"      // INK-MOVER-CORE gap 3: single core Mover over elastic_sec4 VmmPool
#include "../ink_pool_adapter.hpp"           // one/b1b (UB-T1): the Inkling2 side of that pool (host-only)
#include "../../one/core/one_place.hpp"
#include "../core/expert_store.hpp"   // ink/one-es1: the expert store (E2 reads bodies through it, any format)
#include "../core/family_loop.hpp"    // ink/one-es1: the loop family's E2 fit rule
#include "../core/format_registry.hpp"   // ink/one-fr1: the format ids and the format rule of each lever
#include "../core/placement.hpp"   // ink/one-es3: the tiered start of E2 (design 3(d))
#include "ink_dq8.cuh"       // ink/dq8: the load-time BF16 -> Q8_ROW rule (lever DQ8, class B)
#include "ink_ctrl16.cuh"    // ink/ctrl16 (class B): load-time FP32 -> FP16 controller weights in place (INK_CTRL16=1)
#include "ink_d2pf.cuh"      // ink/d2pf v2 (class A): D2 card prefetch of tier-1 experts (INK_D2PF=1)

#include <algorithm>
#include <array>
#include <functional>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace strata::ink {

// ink/b1 T9: the pick count of one visit (cuda/ink_trace_mark.cu, the fork's own module): cnt[e] += 1 for each of the M x 8 picks.
void ink_b1_route_count_launch(cudaStream_t st, const int32_t* topk_idx, int M, uint32_t* cnt);
// ink/kvsim (INK_KVSIM=1, a probe; cuda/ink_trace_mark.cu): the ids that a token picks in common at two passes of a core layer.
void ink_kvsim_pick_launch(cudaStream_t st, const int32_t* topk_idx, int M, int pass, int mb, int32_t* prev, uint32_t* cnt);

// ---- Tree-32 Speculative Verification Descriptor (M <= 32 nodes rooted at anchor 0, topological order parent[i] < i) ----
struct InkTreeSpec {
    int M = 0;
    int32_t tok[kInkMaxTree] = {};
    int8_t  parent[kInkMaxTree] = {};
    uint8_t depth[kInkMaxTree] = {};
    uint8_t anc[kInkMaxTree][kInkMaxTreeDepth] = {};
    int8_t  sconv_lag[kInkMaxTree * 3] = {};  // for each node m: lag-1, lag-2, lag-3 indices (>=0 node, -1/-2/-3 history[2/1/0])

    void build() {
        for (int i = 0; i < M; ++i) {
            int cur = i;
            for (int d = (int)depth[i]; d >= 0; --d) {
                anc[i][d] = (uint8_t)cur;
                cur = (cur > 0) ? (int)parent[cur] : -1;
            }
            // ShortConv 3 lags: t-1, t-2, t-3
            int p = (i > 0) ? (int)parent[i] : -1;
            for (int l = 0; l < 3; ++l) {
                if (p >= 0) {
                    sconv_lag[i * 3 + l] = (int8_t)p;
                    p = (p > 0) ? (int)parent[p] : -1;
                } else {
                    // Remaining lags come from committed history: first miss = -1 (hist[2]), next = -2 (hist[1]), next = -3 (hist[0])
                    int miss = l - (int)depth[i];  // 0 -> -1, 1 -> -2, 2 -> -3
                    sconv_lag[i * 3 + l] = (int8_t)(-(miss + 1));
                }
            }
        }
    }
};

// (Exact 2-stage screened argmax kernels live in ink_kernels.cuh)

// ============================================================================
// Host GGUF_RAW -> canonical SF4 (E2M1 + E4M3 block-16) converter
// Used for exotic 1-2 bit GGUF quants (IQ1_S, IQ2_XXS, IQ3_XXS, Q2_0, etc.) or host-spilled GGUF experts!
// ============================================================================
inline uint8_t host_f32_to_e4m3_pos(float v) noexcept {
    if (v <= 0.0f) return 0u;
    if (v >= 448.0f) return 0x7Eu;
    // Exact round-to-nearest positive FP8 E4M3 (exp bias=7, 3 mantissa bits, subnormals exp=0 -> m * 2^-9)
    if (v < (1.0f / 64.0f)) {
        int m = (int)std::lround(v * 512.0f);
        if (m < 0) m = 0;
        if (m > 7) m = 7;
        return (uint8_t)m;
    }
    int exp = 0;
    float frac = std::frexp(v, &exp);  // v = frac * 2^exp, frac in [0.5, 1.0)
    int e_unb = exp - 1;               // v = (frac * 2) * 2^e_unb, mant in [1.0, 2.0)
    int e_bits = e_unb + 7;
    if (e_bits <= 0) {
        int m = (int)std::lround(v * 512.0f);
        return (uint8_t)std::max(0, std::min(7, m));
    }
    int m = (int)std::lround((frac * 2.0f - 1.0f) * 8.0f);
    if (m >= 8) { m = 0; ++e_bits; }
    if (e_bits >= 15) return (e_bits == 15 && m <= 6) ? (uint8_t)((15 << 3) | m) : 0x7Eu;
    return (uint8_t)((e_bits << 3) | (m & 7));
}

inline float host_e4m3_pos_to_f32(uint8_t b) noexcept {
    b &= 0x7Fu;
    int e = (b >> 3) & 0xF;
    int m = b & 7;
    if (e == 0) return (float)m * (1.0f / 512.0f);
    return std::ldexp(1.0f + (float)m * 0.125f, e - 7);
}

inline uint8_t host_f32_to_e2m1_nib(float v) noexcept {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = std::fabs(v);
    // Midpoints between {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}: 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
    uint8_t mag = 0u;
    if      (a < 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a < 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a < 2.50f) mag = 4u;
    else if (a < 3.50f) mag = 5u;
    else if (a < 5.00f) mag = 6u;
    else                mag = 7u;
    return (uint8_t)(sign | mag);
}

inline void host_quant_row_sf4(const float* row, int K, float outer_scale, uint8_t* dst_p, uint8_t* dst_s) noexcept {
    const float inv_outer = (outer_scale > 0.0f) ? (1.0f / outer_scale) : 0.0f;
    const int nblk = K / 16;
    for (int b = 0; b < nblk; ++b) {
        const float* x = row + b * 16;
        float am = 0.0f;
        for (int i = 0; i < 16; ++i) am = std::max(am, std::fabs(x[i]));
        uint8_t sb = host_f32_to_e4m3_pos((am / 6.0f) * inv_outer);
        dst_s[b] = sb;
        const float sc = host_e4m3_pos_to_f32(sb) * outer_scale;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        uint8_t* p = dst_p + b * 8;
        for (int i = 0; i < 8; ++i) {
            uint8_t lo = host_f32_to_e2m1_nib(x[2 * i + 0] * inv);
            uint8_t hi = host_f32_to_e2m1_nib(x[2 * i + 1] * inv);
            p[i] = (uint8_t)((lo & 0xFu) | ((hi & 0xFu) << 4));
        }
    }
}

template <typename DequantFn, typename RowBytesFn>
inline bool repack_gguf_raw_body_to_sf4(
    const uint8_t* raw_body, uint32_t raw_dn_off,
    int D, int F,
    DequantFn&& dequant_row, RowBytesFn&& row_bytes,
    std::vector<uint8_t>& out_sf4, uint32_t& out_dn_off, std::string& err) {
    InkGgufExpertHeader hdr{};
    std::memcpy(&hdr, raw_body, sizeof(hdr));
    const size_t rb_gu = row_bytes(hdr.gu_type, D);
    const size_t rb_dn = row_bytes(hdr.dn_type, F);
    if (rb_gu == 0 || rb_dn == 0) {
        err = "SF4 repack: unsupported GGUF quant type (" + std::to_string(hdr.gu_type) + "/" + std::to_string(hdr.dn_type) + ")";
        return false;
    }

    // Dequant gate [F, D], up [F, D], down [D, F] once into FP32
    std::vector<float> g_buf((size_t)F * D), u_buf((size_t)F * D), d_buf((size_t)D * F);
    const uint8_t* gu_src = raw_body + sizeof(hdr);
    const uint8_t* dn_src = raw_body + raw_dn_off;
    float max_gu = 0.0f, max_dn = 0.0f;
    for (int f = 0; f < F; ++f) {
        float* gr = g_buf.data() + (size_t)f * D;
        float* ur = u_buf.data() + (size_t)f * D;
        if (!dequant_row(hdr.gu_type, gu_src + (size_t)f * rb_gu, gr, D) ||
            !dequant_row(hdr.gu_type, gu_src + (size_t)(F + f) * rb_gu, ur, D)) {
            err = "SF4 repack: gate/up dequant failed";
            return false;
        }
        for (int c = 0; c < D; ++c) {
            gr[c] *= hdr.gate_scale;
            ur[c] *= hdr.up_scale;
            max_gu = std::max(max_gu, std::max(std::fabs(gr[c]), std::fabs(ur[c])));
        }
    }
    for (int r = 0; r < D; ++r) {
        float* dr = d_buf.data() + (size_t)r * F;
        if (!dequant_row(hdr.dn_type, dn_src + (size_t)r * rb_dn, dr, F)) {
            err = "SF4 repack: down dequant failed";
            return false;
        }
        for (int c = 0; c < F; ++c) {
            dr[c] *= hdr.dn_scale;
            max_dn = std::max(max_dn, std::fabs(dr[c]));
        }
    }

    const float outer_gu = std::max(max_gu / (6.0f * 240.0f), 1e-6f);
    const float outer_dn = std::max(max_dn / (6.0f * 240.0f), 1e-6f);
    const size_t w13_p_bytes = (size_t)(2 * F) * (D / 2);
    const size_t w13_s_bytes = (size_t)(2 * F) * (D / 16);
    const size_t w2_p_bytes  = (size_t)D * (F / 2);
    const size_t w2_s_bytes  = (size_t)D * (F / 16);
    out_dn_off = (uint32_t)(16u + w13_p_bytes + w13_s_bytes);
    out_sf4.assign(out_dn_off + w2_p_bytes + w2_s_bytes, 0);

    float sf4_hdr[4] = {outer_gu, 1.0f, outer_dn, 1.0f};
    std::memcpy(out_sf4.data(), sf4_hdr, 16);
    uint8_t* w13_p = out_sf4.data() + 16;
    uint8_t* w13_s = w13_p + w13_p_bytes;
    for (int f = 0; f < F; ++f) {
        host_quant_row_sf4(g_buf.data() + (size_t)f * D, D, outer_gu,
                           w13_p + (size_t)(2 * f + 0) * (D / 2), w13_s + (size_t)(2 * f + 0) * (D / 16));
        host_quant_row_sf4(u_buf.data() + (size_t)f * D, D, outer_gu,
                           w13_p + (size_t)(2 * f + 1) * (D / 2), w13_s + (size_t)(2 * f + 1) * (D / 16));
    }
    uint8_t* w2_p = out_sf4.data() + out_dn_off;
    uint8_t* w2_s = w2_p + w2_p_bytes;
    for (int r = 0; r < D; ++r) {
        host_quant_row_sf4(d_buf.data() + (size_t)r * F, F, outer_dn,
                           w2_p + (size_t)r * (F / 2), w2_s + (size_t)r * (F / 16));
    }
    return true;
}

// E2 cold experts use unified core VmmPool chunks (no per-slab cudaMalloc/cudaFree).

// ============================================================================
// InkCudaModel: GPU-resident .strata v1.1 / .gguf / HF Trunk + Experts (Single-GPU & Dual-GPU EP!)
// ============================================================================
struct InkCudaModel {
    InkManifest man;
    strata::artifact::StrataFileReader rd;
    std::string path;
    int primary_gpu = 0;
    int peer_gpu = -1;
    bool ep2_active = false;
    bool ep2_p2p = false;
    float ep_split = 0.5f;
    // Multi-GPU Pipeline Layer-Split (--layer-split auto | K1,K2,...) across 2..4 GPUs (0 duplicated KV/experts!)
    static constexpr int kMaxStages = 4;
    bool ls_active = false;
    int  n_stages = 1;
    int  stage_gpu[kMaxStages] = {0, -1, -1, -1};
    int  stage_cc[kMaxStages]  = {};
    int  stage_l0[kMaxStages]  = {0, 24, 24, 24};
    int  stage_l1[kMaxStages]  = {24, 24, 24, 24};
    int  layer_owner[24]       = {};
    bool stage_p2p[kMaxStages][kMaxStages] = {};
    bool stage_trunk_attn_fp16[kMaxStages] = {};
    uint8_t* stage_d_trunk[kMaxStages] = {};
    uint8_t* stage_d_sec4[kMaxStages]  = {};
    size_t   stage_sec4_bytes[kMaxStages] = {};
    size_t   stage_n_experts[kMaxStages]  = {};
    std::unordered_map<std::string, size_t> stage_trunk_off[kMaxStages];
    int sm_cc = 0;  // major * 10 + minor (e.g. 60, 61, 70, 75, 86, 89, 120, 121)
    bool trunk_attn_fp16 = false;  // true on sm_70/75: .attn.* BF16 weights converted in-place to FP16 at load!

    uint8_t* d_trunk = nullptr;
    bool ctrl_fp16 = false;   // ink/ctrl16 (class B): true when controller weights in d_trunk are in-place IEEE FP16
    ink_ctrl16::Ctrl16Result ctrl16_res{};   // ink/ctrl16: load conversion stats for RUN log
    uint8_t* d_sec4  = nullptr;
    uint8_t* d_sec4_peer = nullptr;
    uint8_t* h_sec4_pinned = nullptr;  // optional pinned overflow for 8/12/16 GB GPUs
    size_t trunk_bytes = 0, sec4_bytes = 0, sec4_peer_bytes = 0;
    size_t n_vram_experts = 0, n_peer_experts = 0, n_host_experts = 0;

    // Preprocessed per-layer F32 buffers (tiny: < 40 MB total)
    float* d_msg_queries[12] = {};      // [4, 2304] F32 for physical layers 6..17
    float* d_sconv_k[24] = {};          // [1024, 4] F32 (lag 3..0)
    float* d_sconv_v[24] = {};          // [1024, 4] F32 (lag 3..0)
    float* d_sconv_attn[24] = {};       // [2304, 4] F32
    float* d_sconv_mlp[24] = {};        // [2304, 4] F32

    // Per-physical-layer expert directory on GPU 0 + optional GPU 1 (Dual-GPU EP) + Hybrid Engine
    InkExpertDev* d_experts[24] = {};
    InkExpertDev* d_experts_peer[24] = {};
    InkLayerMoeInfo moe_info[24]{};
    InkLayerMoeInfo moe_info_peer[24]{};
    std::vector<uint8_t> layer_has_host;
    std::vector<uint8_t> layer_has_peer;
    InkHybridEngine hybrid;
    // ---- one/b1b elastic pool adapter, state (UB-T1; the pool is core: one_vmm_pool.hpp). Empty unless STRATA_ONE_PLACE_POOL=elastic took the load branch. ----
    using PoolT = strata::one::VmmPool;     // the one place that names the core types (B1a); a rename in the core changes these two lines only
    using PoolSlotT = strata::one::PoolSlot;
    PoolT elastic_sec4;                             // d_sec4 in virtual memory; its base never moves, so every captured graph stays valid
    std::vector<InkExpertDev> h_exp_shadow;         // the host copy of d_experts[] (a leaving or returning expert rewrites its layer's table)
    std::vector<InkHostExpertMeta> elastic_src;     // per key: layout facts of the expert; its host copy is made when it leaves the card
    size_t elastic_max_body = 0;
    int elastic_cpu_threads = 0;
    bool elastic_armed = false;
    uint64_t elastic_arena_plan = 0;                // bytes of the host copy to reserve at the first eviction (the runner sets it from max_ctx)
    strata::ink::poolad::ArenaBook elastic_book;    // per key: its slot in the host arena; a slot stays with its key
    uint64_t elastic_evicted_total = 0;             // experts that left the card, over the session (for the log)
    uint8_t* d_elastic_reserve = nullptr;           // what arming needs on the card, set aside at load and handed back at the first eviction
    int pool_slots = 1;                             // the slots of the run (the backend sets it before the load): the pool is for one slot (core row one_pool_slots_ok)
    int elastic_exact_pref = 0;                     // one/b1e: the lane switch STRATA_INK_EXACT (0 unset, 1 exact, 2 CPU), read when the pool is built (a bad value exits 2 there)

    // Exact 2-stage unembed screening index (for BF16 unembed in SQ-20)
    UnembedScreenIndex unembed_screen;

    // ink/e2 fork: tier-1 experts (the GPU reads them from pinned host memory; MAYA-PORT-PLAN.md 4.4): not host experts, no hybrid layer
    size_t n_t1_experts = 0;
    int t1_by_layer[24] = {};
    // ink/e2 fork: the E2 layout (hot block = d_sec4, the offset base; slabs; the host arena in hybrid). Off unless e2_want.
    bool e2_want = false;               // the backend sets it before the load: INK_E2=1, one GPU, one slot, --kv-offload auto
    bool ds_cut_want = false;           // ink/df2r4: the backend sets it before the load (INK_DF2_NO_DSPARK=1, one slot, one GPU)
    bool ds_cut = false;                // ink/df2r4: the dspark.* tensors are not on the card
    size_t ds_cut_bytes = 0;            // ink/df2r4
    bool e2_loaded = false;             // the experts are in the E2 layout
    bool e2_tier1 = false;              // the arena is pinned and device-mapped: demoted experts are tier 1
    bool pxc_standby_tried = false;     // FIX-09: one attempt to allocate one_pxc_g() when standby h_sec4_pinned RAM experts exist
    int e2_cpu_threads = 0;             // the load's cpu_threads, for the CPU pool at the first tier-2 demotion
    size_t e2_max_exp = 0;              // the largest expert body (the stage buffer size)
    std::string e2_why;                 // why E2 is off for this run
    std::string e2_order_src;           // where the cold order came from
    std::vector<int> e2_order;          // the cold order (keys), coldest first
    std::vector<unsigned long long> e2_picks;   // one/inv-cache: the picks of the pick profile (key order; empty: no profile)
    int e2_host_n = 0;                  // the host set: the first e2_host_n keys of the order
    int e2_arena_ctx = 0;               // ink/e2arena2: --max-context of the run (0 = unknown: no shrink, only 4 KB pins)
    int e2_arena_slots = 1;             // ink/e2arena2: max_slots of the run
    size_t e2_arena_pos_b = 0;          // ink/e2arena2: KV bytes a visit a position of the run
    size_t e2_overhead_b = 0;           // VRAM the E2 layout took above the shipped section-4 block (cudaMemGetInfo at load)
    std::vector<InkExpertDev> e2_hexp;  // the host copy of every layer's descriptor table [n_phys * n_experts]
    ink_core::ExpertStore* e2_store = nullptr;   // ink/one-es1: where E2 reads the expert bodies (bound before e2_arena_alloc)
    ink_core::StrataReaderStore e2_strata_store; // ink/one-es1: the strata pack's store (load())
    std::vector<strata_fam_expert_row> e2_expert_rows;   // INK-MOVER-CORE: hot-first / cold-tail pack rows for core Mover
    std::vector<strata_fam_expert_row> elastic_fam_rows; // INK-MOVER-CORE: elastic pool pack rows for core Mover
    size_t e2_hot_chunks = 0;                            // pinned 2 MiB VMM prefix chunks holding hot experts
    bool e2_core_pool = false;                           // true when core one_main owns VmmPool (skip backend init_vmm)
    std::vector<uint8_t> e2_hot_host_bodies;             // hot expert staging for core one_main::first_fill h2d_reload
    int e2_tier_of(int key) const { return (key >= 0 && (size_t)key < hybrid.e2_tier.size()) ? (int)hybrid.e2_tier[(size_t)key] : 0; }

    // Review rank 17 item 1: with the core pool (e2_core_pool) the pool lives in one_main, not in elastic_sec4. E2 reads the totals from the load (e2_core_total_chunks, e2_core_gran)
    // and the live mapped count from the stat hook of the core pool (core_stat_cb, set with the pool hooks). No hook yet = the whole pool counts as mapped (nothing off the card).
    int64_t (*core_stat_cb)(void* ctx, int what) = nullptr;   // what 0 = total chunks, 1 = mapped chunks, 2 = chunk bytes
    void* core_stat_ctx = nullptr;
    int64_t e2_core_total_chunks = 0;                          // the chunks of the core pool range (set at the E2 load when e2_core_pool)
    uint64_t e2_core_gran = 0;
    bool e2_pool_on() const noexcept { return e2_core_pool ? e2_core_total_chunks > 0 : elastic_sec4.active(); }
    int64_t e2_pool_total_chunks() const noexcept { return e2_core_pool ? e2_core_total_chunks : elastic_sec4.total_chunks(); }
    int64_t e2_pool_mapped_chunks() const noexcept {
        if (!e2_core_pool) return elastic_sec4.mapped_chunks();
        if (core_stat_cb != nullptr) return core_stat_cb(core_stat_ctx, 1);
        return e2_core_total_chunks;
    }
    int64_t e2_cold_chunks() const noexcept {
        if (!e2_pool_on() || (size_t)e2_pool_total_chunks() <= e2_hot_chunks) return 0;
        return e2_pool_total_chunks() - static_cast<int64_t>(e2_hot_chunks);
    }
    int64_t e2_off_card_chunks() const noexcept {
        if (!e2_pool_on()) return 0;
        return std::max<int64_t>(0, e2_pool_total_chunks() - e2_pool_mapped_chunks());
    }
    int64_t e2_res_chunks() const noexcept {
        if (!e2_pool_on()) return 0;
        return std::max<int64_t>(0, e2_pool_mapped_chunks() - static_cast<int64_t>(e2_hot_chunks));
    }
    uint64_t e2_chunk_bytes() const noexcept { return e2_core_pool ? e2_core_gran : elastic_sec4.granularity(); }
    // FIX-INK-POOL17 item 1: the totals of the family (the load) and of the core pool (the stat hook: what 0 = total chunks, what 2 = chunk bytes) must be the same. false = a fault (why says both).
    bool e2_core_totals_match(int64_t (*stat)(void*, int), void* ctx, std::string* why) const {
        if (!e2_core_pool || stat == nullptr) return true;
        const int64_t tot = stat(ctx, 0);
        const int64_t gr = stat(ctx, 2);
        if (tot == e2_core_total_chunks && gr == static_cast<int64_t>(e2_core_gran)) return true;
        if (why != nullptr) {
            *why = "the family has " + std::to_string((long long)e2_core_total_chunks) + " chunks of " + std::to_string((unsigned long long)e2_core_gran) + " bytes, the core pool has " +
                   std::to_string((long long)tot) + " chunks of " + std::to_string((long long)gr) + " bytes";
        }
        return false;
    }
    // Review rank 17 item 2: after the first fill the hot expert bodies (about 5.59 GiB of host RAM) are not read again. Readers of host_meta.body: e2_h2d_reload_key and t_h2d (a reload of a key),
    // the route lists of ink_hybrid.cuh and ink_hybrid_gh.cuh and the prefetch of ink_d2pf.cuh (all of them only for a key of tier 1 or 2 = off the card; a hot key is tier 0).
    // The hot prefix is never demoted: e2_res_chunks counts the mapped chunks above e2_hot_chunks, and the pool unmaps from the top. So the staging is free when the whole hot prefix is mapped.
    // FIX-INK-POOL17 item 2 (Fable ruling INKRESTORE section 3): the hot prefix is NOT safe by itself. The core pool unmaps from the top down to ITS floor (the row pair.pool.min_mib), not to the hot prefix.
    // So the staging is freed only when the floor of the pool, in chunks, is at or above the hot chunks (what 3 of the stat hook): then the hot chunks stay mapped for ever. With the present row
    // (1536 MiB, a hot prefix of about 5.59 GiB) this is false: the staging stays. No row changes here; a floor row that lets the staging go is a lever value (verdict: Inkling2 context legs to 400K).
    // Returns the bytes freed (0 = kept: no core pool, no staging, the floor is below the hot chunks, or a hot chunk is not mapped).
    // FIX-INK-POOL17 round 4 (review minor, item 1): the core pool total is the end of the last body, with no pad (one_main.cpp: max of body_off + body_bytes). The family must give the same
    // total: the 4 KiB pad of the last body (al) can cross a chunk edge and then a correct start would stop with the fault "pool totals".
    template <class Slot>
    static uint64_t e2_core_total_bytes(const std::vector<Slot>& slots) {
        uint64_t t = 0;
        for (const auto& s : slots) t = std::max<uint64_t>(t, (uint64_t)s.body_off + (uint64_t)s.body_bytes);
        return t;
    }
    // FIX-INK-POOL17 round 4 (review minor): the reason that the staging stays, from the real state (the state line at the start gives it).
    const char* e2_staging_kept_why() const {
        if (!e2_core_pool) return "the family runs a standalone pool, not the core pool";
        if (e2_hot_host_bodies.empty()) return "there is no hot staging";
        if (core_stat_cb == nullptr) return "the core pool gave no stat hook";
        if (core_stat_cb(core_stat_ctx, 3) < static_cast<int64_t>(e2_hot_chunks)) return "the floor is below the hot prefix, a hot key can leave the card, so its host body stays";
        return "a hot chunk is not mapped";
    }
    size_t e2_free_hot_staging() {
        if (!e2_core_pool || e2_hot_host_bodies.empty() || core_stat_cb == nullptr) return 0;
        if (core_stat_cb(core_stat_ctx, 3) < static_cast<int64_t>(e2_hot_chunks)) return 0;
        if (core_stat_cb(core_stat_ctx, 1) < static_cast<int64_t>(e2_hot_chunks)) return 0;
        const uint8_t* lo = e2_hot_host_bodies.data();
        const uint8_t* hi = lo + e2_hot_host_bodies.size();
        for (auto& hm : hybrid.host_meta)
            if (hm.body != nullptr && hm.body >= lo && hm.body < hi) hm.body = nullptr;
        const size_t freed = e2_hot_host_bodies.capacity();
        e2_hot_host_bodies.clear();
        e2_hot_host_bodies.shrink_to_fit();
        return freed;
    }

    uint8_t* e2_dev_ptr(int /*key*/, uint64_t off) const {
        return d_sec4 ? (d_sec4 + off) : nullptr;
    }

    bool e2_h2d_reload_key(int key, uint64_t off, uint32_t bytes, cudaStream_t st, uint8_t* dst_override = nullptr) const {
        if (key < 0 || (size_t)key >= hybrid.host_meta.size()) return false;
        const InkHostExpertMeta& hm = hybrid.host_meta[(size_t)key];
        uint8_t* dst = dst_override ? dst_override : (d_sec4 ? d_sec4 + off : nullptr);
        if (hm.body == nullptr || dst == nullptr || bytes != hm.body_bytes) return false;
        return cudaMemcpyAsync(dst, hm.body, bytes, cudaMemcpyHostToDevice, st) == cudaSuccess;
    }

    void e2_publish_keys(int evict_tier, int max_ctx,
                         const int* ev, int nev,
                         const int* mk, const uint64_t* mo, int nm,
                         const std::function<bool(int)>& on_layer_pxc,
                         const std::function<void()>& on_clear_graphs) {
        const int NE = man.c.n_experts;
        const int n_layers = man.c.n_phys;
        std::vector<uint8_t> dirty((size_t)std::max(1, n_layers), 0);
        const bool t1_was0 = (n_t1_experts == 0);
        int was_moved_tier = 0;

        if (nev > 0 && (evict_tier == 2 || (evict_tier == 1 && ink_one_rows::b1_on())) && !hybrid.active) {
            hybrid.start_workers(e2_cpu_threads);
        }

        for (int i = 0; i < nev; ++i) {
            const int k = ev[i];
            if (k < 0 || (size_t)k >= e2_hexp.size()) continue;
            InkExpertDev& d = e2_hexp[(size_t)k];
            const size_t ho = (size_t)hybrid.orig_host_off[(size_t)k];
            if (evict_tier == 1) {
                d.tier = 1;
                d.body_off = (uint64_t)((intptr_t)(hybrid.e2_arena_dev + ho) - (intptr_t)d_sec4);
                hybrid.e2_tier[(size_t)k] = 1;
                ++t1_by_layer[k / NE];
                ++n_t1_experts;
            } else {
                d.tier = 2;
                d.body_off = ho;
                hybrid.e2_tier[(size_t)k] = 2;
                layer_has_host[(size_t)(k / NE)] = true;
                ++n_host_experts;
            }
            if (n_vram_experts > 0) --n_vram_experts;
            dirty[(size_t)(k / NE)] = 1;
        }

        for (int i = 0; i < nm; ++i) {
            const int k = mk[i];
            if (k < 0 || (size_t)k >= e2_hexp.size()) continue;
            const int prev = e2_tier_of(k);
            if (was_moved_tier == 0 && prev > 0) was_moved_tier = prev;
            InkExpertDev& d = e2_hexp[(size_t)k];
            d.tier = 0;
            d.body_off = mo[i];
            if (prev == 1) {
                --t1_by_layer[k / NE];
                if (n_t1_experts > 0) --n_t1_experts;
            } else if (prev == 2) {
                if (n_host_experts > 0) --n_host_experts;
            }
            hybrid.e2_tier[(size_t)k] = 0;
            ++n_vram_experts;
            dirty[(size_t)(k / NE)] = 1;
        }

        bool need_clear = false;
        for (int il = 0; il < n_layers; ++il) {
            if (!dirty[(size_t)il]) continue;
            if (nm > 0) {
                bool any = false;
                for (int e = 0; e < NE; ++e) any = any || (hybrid.e2_tier[(size_t)(il * NE + e)] == 2);
                layer_has_host[(size_t)il] = any;
            }
            INK_CK(cudaMemcpy(d_experts[il], e2_hexp.data() + (size_t)il * (size_t)NE,
                              (size_t)NE * sizeof(InkExpertDev), cudaMemcpyHostToDevice));
            if (on_layer_pxc && on_layer_pxc(il)) need_clear = true;
        }

        hybrid.b1_plan_event(max_ctx, e2_picks);
        if (nev > 0) {
            if (evict_tier == 1 && t1_was0 && ink_trace::d2pf_on() && !ink_trace::on()) need_clear = true;
            if (evict_tier == 2) need_clear = true;
        }
        if (nm > 0) {
            if (was_moved_tier == 1 && n_t1_experts == 0 && ink_trace::d2pf_on() && !ink_trace::on()) need_clear = true;
            if (ink_trace::t1stage() > 0 && was_moved_tier == 1 && n_t1_experts == 0) hybrid.t1s_free();
            if (was_moved_tier == 2) {
                if (n_host_experts == 0 && !(ink_one_rows::b1_on() && n_t1_experts > 0)) hybrid.e2_stop_pool();
                need_clear = true;
            }
        }
        if (need_clear && on_clear_graphs) on_clear_graphs();
    }

    struct E2MoverBind {
        InkCudaModel* m = nullptr;
        int evict_tier = 1;
        int max_ctx = 0;
        cudaStream_t st = nullptr;
        std::function<void()> sync_fn;
        std::function<bool(int)> pxc_fn;
        std::function<void()> clear_graphs_fn;
        ink2::InkBackend::ExpertPort ep{};
        strata_family fam{};

        static ink2::InkBackend::ExpertPort* exp_port(strata_family* f) {
            return &static_cast<E2MoverBind*>(f->self)->ep;
        }
        void bind_into(strata::one::mover::Mover& mv) {
            ep.rows = m->e2_expert_rows.empty() ? nullptr : m->e2_expert_rows.data();
            ep.n_rows = static_cast<int>(m->e2_expert_rows.size());
            ep.sync = [this]() { if (sync_fn) sync_fn(); };
            ep.d2d_swap = nullptr;
            ep.h2d_reload = [this](int key, uint64_t off, uint32_t bytes) -> bool {
                return m->e2_h2d_reload_key(key, off, bytes, st);
            };
            ep.publish = [this](const int* ev, int nev, const int* mk, const uint64_t* mo, int nm) {
                m->e2_publish_keys(evict_tier, max_ctx, ev, nev, mk, mo, nm, pxc_fn, clear_graphs_fn);
            };
            ep.restore_publish = [this](const int* k, const uint64_t* o, int n) {
                m->e2_publish_keys(evict_tier, max_ctx, nullptr, 0, k, o, n, pxc_fn, clear_graphs_fn);
            };
            ep.set_base = nullptr;
            fam = strata_family{};
            fam.self = this;
            fam.experts = &ink2::ExpertPortBind<&E2MoverBind::exp_port, false>::table;
            char why[64] = "";
            (void)mv.bind(&fam, why, sizeof(why));
        }
    };

    const uint8_t* trunk_ptr(const std::string& name) const {
        return d_trunk + man.get(name).off;
    }
    const uint8_t* trunk_ptr_stage(int s, const std::string& name) const {
        if (!ls_active || s <= 0) return d_trunk + man.get(name).off;
        auto it = stage_trunk_off[s].find(name);
        if (it != stage_trunk_off[s].end()) return stage_d_trunk[s] + it->second;
        return d_trunk + man.get(name).off;
    }
    const uint8_t* sec4_stage(int s) const {
        return (ls_active && s > 0) ? stage_d_sec4[s] : d_sec4;
    }
    const TensorInfo& tinfo(const std::string& name) const {
        return man.get(name);
    }

    static size_t wddm_safety_floor(size_t vtot) noexcept {
#ifdef _WIN32
        return ink_one_rows::wddm_safety_floor_bytes(vtot, true);
#else
        return ink_one_rows::wddm_safety_floor_bytes(vtot, false);
#endif
    }

    static size_t safe_host_ram_cap(double ram_experts_gb, bool ssd_experts) noexcept {
        if (ssd_experts || ram_experts_gb == 0.0) return 0u;
        if (ram_experts_gb > 0.0) return static_cast<size_t>(ram_experts_gb * 1073741824.0);
        const uint64_t avail = ink_ram_available_bytes();
        if (avail == 0) return static_cast<size_t>(-1);
        const uint64_t os_res = ink_one_rows::host_os_reserve_bytes(avail);
        return (avail > os_res) ? static_cast<size_t>(avail - os_res) : 0u;
    }

    bool load(const std::string& strata_path, int gpu_id, bool build_screen, std::string& err,
              size_t extra_reserve_bytes = 0, double vram_experts_gb = -1.0,
              double ram_experts_gb = -1.0, bool ssd_experts = false, int cpu_threads = 0) {
        path = strata_path;
        primary_gpu = gpu_id;
        INK_CK(cudaSetDevice(primary_gpu));
        {
            cudaDeviceProp prop{};
            INK_CK(cudaGetDeviceProperties(&prop, primary_gpu));
            sm_cc = prop.major * 10 + prop.minor;
        }
        if (!rd.open(strata_path, err)) return false;
        parse_ink_manifest(rd.manifest_json(), man, true);

        const auto& hdr = rd.header();
        trunk_bytes = (size_t)hdr.sections[1].byte_length;
        sec4_bytes  = (size_t)hdr.sections[4].byte_length;
        if (ds_cut_want) {   // ink/df2r4b: the df2r4 trunk cut in the single-GPU .strata path (load_from_model_file returns through load())
            unsigned long long ink_r4_lo = ~0ull, ink_r4_hi = 0, ink_r4_th = 0;
            for (const auto& kv : man.dspark) {
                ink_r4_lo = std::min<unsigned long long>(ink_r4_lo, (unsigned long long)kv.second.off);
                ink_r4_hi = std::max<unsigned long long>(ink_r4_hi, (unsigned long long)(kv.second.off + kv.second.bytes));
            }
            for (const auto& kv : man.trunk) ink_r4_th = std::max<unsigned long long>(ink_r4_th, (unsigned long long)(kv.second.off + kv.second.bytes));
            const char* ink_r4_why = "";
            const unsigned long long ink_r4_cut = ink_trace::df2r4_cut(!man.dspark.empty(), ink_r4_lo, ink_r4_hi, ink_r4_th, (unsigned long long)trunk_bytes, &ink_r4_why);
            ink_trace::df2r4_nods(ink_r4_cut, (unsigned long long)trunk_bytes, ink_r4_lo, ink_r4_hi, ink_r4_th, ink_r4_why);
            if (ink_r4_cut > 0) { trunk_bytes -= (size_t)ink_r4_cut; ds_cut = true; ds_cut_bytes = (size_t)ink_r4_cut; }
        }
        if (e2_want) {   // ink/e2: the order and the host arena now, before the trunk read fills the page cache
            e2_strata_store.bind(&rd);   // ink/one-es1: E2 reads the strata pack through the expert store
            e2_store = &e2_strata_store;
            e2_arena_alloc();
        }

        double t0 = now_s();
        // 1. Load Section 1 (Contiguous GPU Trunk + DSpark) in one DMA transfer
        INK_CK(cudaMalloc(&d_trunk, trunk_bytes));
        {
            const size_t CH = 64ull << 20;
            uint8_t* hbuf = halloc_pinned<uint8_t>(std::min(CH, trunk_bytes));
            size_t done = 0;
            while (done < trunk_bytes) {
                size_t want = std::min(CH, trunk_bytes - done);
                if (!rd.read_at(hdr.sections[1].file_offset + done, hbuf, want, err)) {
                    cudaFreeHost(hbuf);
                    return false;
                }
                INK_CK(cudaMemcpy(d_trunk + done, hbuf, want, cudaMemcpyHostToDevice));
                done += want;
            }
            INK_CK(cudaFreeHost(hbuf));
        }
        double t_trunk = now_s() - t0;

        // 1B. On Volta sm_70 (V100) & Turing sm_75 (2080 Ti), convert .attn.* BF16 weights IN-PLACE to IEEE FP16 once!
        //     Eliminates 336+ per-visit conversion launches & unlocks 125 TFLOPS direct FP16 Tensor Core GEMMs!
        trunk_attn_fp16 = (sm_cc >= 70 && sm_cc < 80);
        if (trunk_attn_fp16) {
            for (const auto& kv : man.trunk) {
                if (kv.second.fmt == FMT_BF16 && kv.first.find(".attn.") != std::string::npos) {
                    const size_t nw = (size_t)kv.second.rows() * kv.second.cols();
                    __nv_bfloat16* ptr = reinterpret_cast<__nv_bfloat16*>(d_trunk + kv.second.off);
                    k_ink_bf16_to_fp16<<<(nw + 255) / 256, 256>>>(ptr, reinterpret_cast<__half*>(ptr), nw);
                }
            }
            INK_CK(cudaDeviceSynchronize());
        }

        if (ink_trace::dq8()) {   // ink/dq8 (class B): the dense BF16 matrices of the layers as Q8_ROW rows, in place
            const auto dq = ink_dq8::convert_trunk(d_trunk, man.trunk, sm_cc, trunk_attn_fp16, ls_active, (int)FMT_BF16, (int)FMT_Q8ROW,
                                                   kInkQDim, (size_t)kInkDsparkInter * kInkHidden, ink_trace::dq8_mode());
            ink_trace::dq8_done(dq.n, dq.bf16_mb, dq.q8_mb, dq.skipped, dq.why, ink_trace::dq8_mode(), dq.kept_kind);
        }
        if (ink_trace::ctrl16()) {   // ink/ctrl16 (class B): controller weights F32 -> FP16 in place, 0 extra persistent VRAM
            ctrl16_res = ink_ctrl16::convert_trunk(d_trunk, man.trunk, ls_active, (int)FMT_F32);
            ctrl_fp16 = (ctrl16_res.ok && ctrl16_res.n > 0);
        }
        // 2. Check free VRAM -> load Section 4 experts (100% VRAM when fits, else 3x loop-weighted vram_load_order!)
        size_t vfree = 0, vtot = 0;
        INK_CK(ink_cuda_mem_info(&vfree, &vtot));
        const auto& dir = rd.expert_directory();
        const int n_total = (int)dir.size();  // 24 * 128 = 3072
        std::vector<InkExpertDev> h_exp(n_total);
        for (int il = 0; il < man.c.n_phys; ++il) {
            moe_info[il] = {};
            for (int r = 0; r < man.c.n_experts; ++r) {
                const auto& e = dir[(size_t)il * man.c.n_experts + r];
                InkExpertDev dev{};
                dev.body_off = e.body_offset;
                dev.dn_off   = e.dn_offset;
                dev.gu_code  = e.gu_code_id;
                dev.dn_code  = e.dn_code_id;
                dev.tier     = 0;
                h_exp[(size_t)il * man.c.n_experts + e.expert_id] = dev;
                if (e.gu_code_id == FMT_SF4) moe_info[il].has_sf4 = true;
                else if (e.gu_code_id == FMT_MX8) moe_info[il].has_mx8 = true;
                else {
                    moe_info[il].has_sk = true;
                    if (e.gu_code_id < 32) moe_info[il].sk_gu_mask |= (1u << e.gu_code_id);
                }
                if (e.dn_code_id != FMT_SF4 && e.dn_code_id != FMT_MX8 && e.dn_code_id < 32) {
                    moe_info[il].has_sk = true;
                    moe_info[il].sk_dn_mask |= (1u << e.dn_code_id);
                }
            }
        }

        double t1 = now_s();
        // Guaranteed headroom BEFORE sizing VRAM experts: KV init + O(1) prefill ws (144 MiB) + DSpark + runner ws + OS/WDDM floor!
        const size_t wddm_floor = wddm_safety_floor(vtot);
        const size_t base_reserve = static_cast<size_t>(one_reserve_or_snap(static_cast<double>(ink_one_rows::load_base_reserve_bytes(vtot, wddm_floor))));
        const size_t reserve = std::max(base_reserve, extra_reserve_bytes + wddm_floor);
        const size_t user_vram_cap = (vram_experts_gb >= 0.0)
            ? static_cast<size_t>(vram_experts_gb * 1073741824.0)
            : static_cast<size_t>(-1);
        layer_has_host.assign(static_cast<size_t>(man.c.n_phys), 0);
        layer_has_peer.assign(static_cast<size_t>(man.c.n_phys), 0);
        // ink/e2: the E2 layout replaces the all-card load only (the shipped condition below); else the arena goes and E2 is off
        if (hybrid.e2_arena && !(!ssd_experts && vfree > sec4_bytes + reserve && sec4_bytes <= user_vram_cap))
            e2_release("the experts do not all fit the card at load (the shipped tiered load runs)");
        if (hybrid.e2_arena) {
            if (!e2_load_layout(h_exp, cpu_threads, err)) return false;
        } else if (!ssd_experts && vfree > sec4_bytes + reserve && sec4_bytes <= user_vram_cap) {
            // 100% VRAM resident! Single sequential streaming DMA!
            // one/b1b (UB_T1): STRATA_ONE_PLACE_POOL=elastic packs the experts into the pool of the core; rc 0 = the parent load below, bit for bit
            const int pool_rc = elastic_try_load(rd, dir, hdr.sections[4].file_offset, h_exp, cpu_threads, err);
            if (pool_rc < 0) return false;
            if (pool_rc == 0) {
            INK_CK(cudaMalloc(&d_sec4, sec4_bytes));
            const size_t CH = 64ull << 20;
            uint8_t* hbuf = halloc_pinned<uint8_t>(std::min(CH, sec4_bytes));
            size_t done = 0;
            while (done < sec4_bytes) {
                size_t want = std::min(CH, sec4_bytes - done);
                if (!rd.read_at(hdr.sections[4].file_offset + done, hbuf, want, err)) {
                    cudaFreeHost(hbuf);
                    return false;
                }
                INK_CK(cudaMemcpy(d_sec4 + done, hbuf, want, cudaMemcpyHostToDevice));
                done += want;
            }
            INK_CK(cudaFreeHost(hbuf));
            }   // pool_rc == 0
            n_vram_experts = n_total;
            n_host_experts = 0;
        } else {
            // 3x Loop-Weighted Tiered Residency + Strata Predictive CPU/RAM Hybrid Engine (Doorbell + Ping-Pong DMA) + Auto-SSD!
            const auto& vorder = rd.vram_load_order();
            std::vector<uint16_t> order;
            if ((int)vorder.size() == n_total) {
                order = vorder;
            } else {
                // Guarantee 3x looped core layers (core_start..core_end-1) are ALWAYS prioritized before 1x prelude/coda!
                order.reserve(n_total);
                for (int il = man.c.core_start; il < man.c.core_end; ++il)
                    for (int r = 0; r < man.c.n_experts; ++r) order.push_back((uint16_t)(il * man.c.n_experts + r));
                for (int il = 0; il < man.c.core_start; ++il)
                    for (int r = 0; r < man.c.n_experts; ++r) order.push_back((uint16_t)(il * man.c.n_experts + r));
                for (int il = man.c.core_end; il < man.c.n_phys; ++il)
                    for (int r = 0; r < man.c.n_experts; ++r) order.push_back((uint16_t)(il * man.c.n_experts + r));
            }
            // Reserve full headroom (runner + KV init + O(1) prefill + DSpark + WDDM floor + 2x pf_stage)!
            size_t max_body_all = 0;
            for (const auto& e : dir) max_body_all = std::max<size_t>(max_body_all, e.body_bytes);
            const size_t pf_bytes = 2 * one_stage::pf_slot_bytes(max_body_all, InkHybridEngine::pf_policy());
            const size_t hyb_post_res = std::max(reserve, static_cast<size_t>(one_reserve_or_snap(static_cast<double>(ink_one_rows::hyb_post_reserve_bytes(reserve, wddm_floor)))));
            const size_t hyb_reserve = hyb_post_res + pf_bytes + ink_one_rows::mib_bytes("pair.reserve.hyb_slack_mib");
            size_t vram_budget = (vfree > hyb_reserve) ? (vfree - hyb_reserve) : 0;
            if (user_vram_cap < vram_budget) vram_budget = user_vram_cap;
            const size_t ram_cap = strata::one::one_store_ram_cap(safe_host_ram_cap(ram_experts_gb, ssd_experts), ssd_experts || ram_experts_gb == 0.0,
                                                                  ink_ram_available_bytes() == 0 ? -1.0 : (double) ink_ram_available_bytes() / 1073741824.0);   // one/foldrest-E3
            size_t vram_used = 0, host_used = 0, max_exp_bytes = 0, n_ssd_experts = 0;
            std::vector<uint8_t> in_vram(n_total, 0);
            std::vector<uint8_t> in_ram(n_total, 0);
            const bool force_ssd_only = ssd_experts || (ram_experts_gb == 0.0);
            for (uint16_t di : order) {
                const auto& e = dir[di];
                max_exp_bytes = std::max<size_t>(max_exp_bytes, e.body_bytes);
                const size_t al = (size_t)((e.body_bytes + 63ull) & ~63ull);
                if (vram_used + e.body_bytes <= vram_budget) {
                    in_vram[di] = 1;
                    vram_used += e.body_bytes;
                    ++n_vram_experts;
                } else if (!force_ssd_only && host_used + al <= ram_cap) {
                    in_ram[di] = 1;
                    host_used += al;
                    ++n_host_experts;
                } else {
                    ++n_ssd_experts;
                    ++n_host_experts;
                }
            }
            // #6617: Allocate ping-pong prefill staging buffers BEFORE d_sec4 and the pinned host arena so
            // pinned-RAM VRAM page tables can never starve pf_buf to 0 MB and silently skip host experts!
            const bool e2_ht = ink_trace::host_tier() && n_ssd_experts == 0;   // ink/e2 (HT): the pool only if they stay tier 2 (below)
            if (n_host_experts > 0 && !e2_ht) {
                hybrid.start_workers(cpu_threads);
                if (!hybrid.pf_open(max_exp_bytes)) {
                    err = "not enough free VRAM for the 2x prefill staging buffers required by host experts; close other GPU apps or use a smaller pack";
                    return false;
                }
            }
            INK_CK(cudaMalloc(&d_sec4, std::max<size_t>(256, vram_used)));
            uint8_t* h_arena_base = nullptr;
            if (n_host_experts > 0) {
                if (host_used > 0) {
                    h_arena_base = hybrid.alloc_host_arena(host_used);
                    if (!h_arena_base) { err = "cannot allocate host expert arena"; return false; }
                }
                hybrid.host_meta.assign((size_t)man.c.n_phys * man.c.n_experts, {});
                hybrid.orig_host_off.assign((size_t)man.c.n_phys * man.c.n_experts, 0);
            }
            // ink/e2 (HT, MAYA-PORT-PLAN.md 4.4): INK_HOST_TIER=1 puts the RAM experts in tier 1 (the GPU kernels read the pinned body over
            // PCIe: the same bytes and kernels, so the same answers) when the arena is pinned and device-mapped; else one line, tier 2
            uint8_t* e2_t1_base = nullptr;
            if (e2_ht && h_arena_base) {
                void* dp = nullptr;
                if (hybrid.sec4_is_pinned && cudaHostGetDevicePointer(&dp, h_arena_base, 0) == cudaSuccess) e2_t1_base = static_cast<uint8_t*>(dp);
                else (void)cudaGetLastError();
            }
            if (e2_ht && !e2_t1_base && n_host_experts > 0) {
                std::fprintf(stderr, "[ink-e2] INK_HOST_TIER=1: the host arena is not pinned and device-mapped; the RAM experts stay tier 2\n");
                hybrid.start_workers(cpu_threads);
                if (!hybrid.pf_open(max_exp_bytes)) {
                    err = "not enough free VRAM for the 2x prefill staging buffers required by host experts; close other GPU apps or use a smaller pack";
                    return false;
                }
            }
            if (n_ssd_experts > 0) {
                hybrid.ssd_only = true;
                std::vector<ink2::InkColdExpertDesc> cdescs((size_t)man.c.n_phys * man.c.n_experts);
                for (int di = 0; di < n_total; ++di) {
                    const auto& e = dir[di];
                    const int il = di / man.c.n_experts;
                    const int key = il * man.c.n_experts + e.expert_id;
                    cdescs[key].file_off   = hdr.sections[4].file_offset + e.body_offset;
                    cdescs[key].body_bytes = e.body_bytes;
                    cdescs[key].dn_off     = e.dn_offset;
                    cdescs[key].gu_code    = e.gu_code_id;
                    cdescs[key].dn_code    = e.dn_code_id;
                }
                // Bounded 1 GiB (or user ram_cap up to 2 GiB) page-locked DMA bounce/prefetch ring (0 OS swap)!
                const size_t ring_bytes = (ram_experts_gb > 0.0)
                    ? std::min<size_t>(2ull << 30, std::max<size_t>(256ull << 20, ram_cap))
                    : (512ull << 20);
                hybrid.cold_store = std::make_unique<ink2::InkColdStore>();
                auto pin_alloc = [](size_t b) -> uint8_t* {
                    uint8_t* p = nullptr;
                    if (cudaHostAlloc(&p, b, cudaHostAllocDefault) == cudaSuccess) return p;
                    return nullptr;
                };
                auto pin_free = [](uint8_t* p) { if (p) cudaFreeHost(p); };
                // U10b2 (STRATA_ONE_STORE > 0): the core store owns the ring memory (one_store.hpp) and the backend only registers it with the
                // driver: host register / unregister, the DeepSeek form (Cfg::dma_pin / dma_unpin, ds4_model.cu lane-v39a). pin_alloc / pin_free
                // are then not called. Switch unset: the parent body, with pin_alloc / pin_free (cudaHostAlloc), as before.
                // The expert layout: a key is layer * n_experts + expert, so the directory index of a key is the key (-1: no expert there).
                std::vector<int> cold_dir_index((size_t)man.c.n_phys * man.c.n_experts, -1);
                for (size_t k = 0; k < cdescs.size(); ++k) if (cdescs[k].body_bytes > 0) cold_dir_index[k] = (int)k;
                // (cudaSetDevice first, as the DeepSeek form does: the unregister can run on another thread than open())
                const int cold_gpu = primary_gpu;
                auto cold_dma_pin = [cold_gpu](void* host, size_t bytes) -> bool {
                    (void)cudaSetDevice(cold_gpu);
                    if (cudaHostRegister(host, bytes, cudaHostRegisterPortable) == cudaSuccess) return true;
                    (void)cudaGetLastError();
                    return false;
                };
                auto cold_dma_unpin = [cold_gpu](void* host) { (void)cudaSetDevice(cold_gpu); (void)cudaHostUnregister(host); };
                if (!hybrid.cold_store->open(strata_path, std::move(cdescs), max_exp_bytes, ring_bytes, 4, err, pin_alloc, pin_free,
                                             &cold_dir_index, (int)man.c.n_experts, cold_dma_pin, cold_dma_unpin)) {
                    return false;
                }
                INK_CK(cudaHostAlloc(&hybrid.h_copyback_buf, (max_exp_bytes + 255ull) & ~255ull, cudaHostAllocDefault));
                hybrid.h_copyback_bytes = (max_exp_bytes + 255ull) & ~255ull;
                std::fprintf(stderr, "[inkling-cuda] GPU+SSD streaming active: %zu VRAM (%.2f GiB), %zu RAM, %zu SSD-only "
                                     "(%d-slot pinned DMA ring = %.0f MiB, direct=%d)\n",
                             n_vram_experts, (double)vram_used / 1073741824.0,
                             n_host_experts - n_ssd_experts, n_ssd_experts,
                             hybrid.cold_store->num_slots(), (double)hybrid.cold_store->pool_bytes() / 1048576.0,
                             (int)hybrid.cold_store->is_direct());
                if (hybrid.cold_store->via_one_store())   // U10b2: one line; the STATE record has store via=one (InkOneStore::open)
                    std::fprintf(stderr, "[inkling-cuda] cold store: via=one (one_store.hpp, STRATA_ONE_STORE; the core store owns the ring, %d of %d slots registered for DMA; one wait for the whole body)\n",
                                 hybrid.cold_store->dma_slots(), hybrid.cold_store->num_slots());
            }

            size_t v_cur = 0, h_cur = 0;
            std::vector<uint8_t> tmp_body;
            for (int di = 0; di < n_total; ++di) {
                const auto& e = dir[di];
                const int il = di / man.c.n_experts;
                const int key = il * man.c.n_experts + e.expert_id;
                auto& dev = h_exp[key];
                if (in_vram[di]) {
                    tmp_body.resize(e.body_bytes);
                    if (!rd.read_at(hdr.sections[4].file_offset + e.body_offset, tmp_body.data(), e.body_bytes, err)) return false;
                    INK_CK(cudaMemcpy(d_sec4 + v_cur, tmp_body.data(), e.body_bytes, cudaMemcpyHostToDevice));
                    dev.body_off = v_cur;
                    dev.tier = 0;
                    v_cur += e.body_bytes;
                } else if (in_ram[di]) {
                    tmp_body.resize(e.body_bytes);
                    if (!rd.read_at(hdr.sections[4].file_offset + e.body_offset, tmp_body.data(), e.body_bytes, err)) return false;
                    uint8_t* hdst = h_arena_base + h_cur;
                    std::memcpy(hdst, tmp_body.data(), e.body_bytes);
                    hybrid.host_meta[key].body       = hdst;
                    hybrid.host_meta[key].body_bytes = e.body_bytes;
                    hybrid.host_meta[key].dn_off     = e.dn_offset;
                    hybrid.host_meta[key].gu_code    = e.gu_code_id;
                    hybrid.host_meta[key].dn_code    = e.dn_code_id;
                    hybrid.host_meta[key].cold_ssd   = false;
                    hybrid.orig_host_off[key]        = h_cur;
                    dev.body_off = h_cur;
                    dev.tier = 2;  // CPU Doorbell (M=1) + Ping-Pong DMA Streaming (M>=2)!
                    layer_has_host[il] = true;
                    if (e2_t1_base) {   // ink/e2 (HT): tier 1; not a host expert; the layer stays on the plain MoE path
                        dev.body_off = (uint64_t)((intptr_t)(e2_t1_base + h_cur) - (intptr_t)d_sec4);
                        dev.tier = 1;
                        layer_has_host[il] = false;
                        --n_host_experts;
                        ++n_t1_experts;
                        ++t1_by_layer[il];
                    }
                    h_cur += (size_t)((e.body_bytes + 63ull) & ~63ull);
                } else {
                    // Cold SSD expert: ZERO host RAM allocated at startup! Streamed via pinned InkColdStore DMA ring!
                    hybrid.host_meta[key].body       = nullptr;
                    hybrid.host_meta[key].body_bytes = e.body_bytes;
                    hybrid.host_meta[key].dn_off     = e.dn_offset;
                    hybrid.host_meta[key].gu_code    = e.gu_code_id;
                    hybrid.host_meta[key].dn_code    = e.dn_code_id;
                    hybrid.host_meta[key].cold_ssd   = true;
                    hybrid.orig_host_off[key]        = 0;
                    dev.body_off = 0;
                    dev.tier = 2;
                    layer_has_host[il] = true;
                }
            }
            if (n_host_experts == 0 && n_t1_experts > 0 && ink_one_rows::b1_on()) hybrid.start_workers(cpu_threads);   // one/ink7b1: the HT load keeps tier-1 experts; the rule needs the CPU pool
            if (n_host_experts > 0) {
                hybrid.start_workers(cpu_threads);
                size_t vf_now = 0, vt_now = 0;
                INK_CK(ink_cuda_mem_info(&vf_now, &vt_now));
                const size_t avail = (vf_now > hyb_post_res) ? (vf_now - hyb_post_res) : 0;
                hybrid.alloc_staging(max_exp_bytes, avail);
                if (hybrid.cold_store) {
                    std::vector<int> idle_keys;
                    for (uint16_t di : order) {
                        if (!in_vram[di] && !in_ram[di]) {
                            const int il = di / man.c.n_experts;
                            idle_keys.push_back(il * man.c.n_experts + dir[di].expert_id);
                        }
                    }
                    hybrid.cold_store->start_idle_preloader(std::move(idle_keys), 500);
                }
            }
        }
        double t_exp = now_s() - t1;

        if (elastic_sec4.active() && !e2_loaded) elastic_after_load(h_exp);   // one/b1b (UB_T1): the shadow table and the arming reserve (no effect with the pool off or E2 VMM)
        for (int il = 0; il < man.c.n_phys; ++il) {
            d_experts[il] = dalloc<InkExpertDev>(man.c.n_experts);
            INK_CK(cudaMemcpy(d_experts[il], h_exp.data() + (size_t)il * man.c.n_experts,
                              (size_t)man.c.n_experts * sizeof(InkExpertDev), cudaMemcpyHostToDevice));
        }
        pxc_arm_standby();   // E8-WIN Fix 2 at load: the stage takes its VRAM before the screen, the KV and the room checks (the first forward is too late: NOROOM, no host jobs)

        // 3. Preprocess msg_queries[6..17] and static_sconv[0..23] into exact contiguous F32 GPU arrays
        {
            const auto& ti_q  = man.get("model.llm.middle_cycle_cross_pass_queries");
            const auto& ti_kv = man.get("model.llm.middle_cycle_cross_pass_kv_queries");
            std::vector<float> h_q(24 * kInkHidden), h_kv(24 * kInkHidden);
            INK_CK(cudaMemcpy(h_q.data(), d_trunk + ti_q.off, h_q.size() * 4, cudaMemcpyDeviceToHost));
            INK_CK(cudaMemcpy(h_kv.data(), d_trunk + ti_kv.off, h_kv.size() * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < 12; ++i) {
                std::vector<float> mq(4 * kInkHidden);
                std::memcpy(mq.data() + 0 * kInkHidden, h_q.data()  + (2 * i)     * kInkHidden, kInkHidden * 4);
                std::memcpy(mq.data() + 1 * kInkHidden, h_kv.data() + (2 * i)     * kInkHidden, kInkHidden * 4);
                std::memcpy(mq.data() + 2 * kInkHidden, h_kv.data() + (2 * i + 1) * kInkHidden, kInkHidden * 4);
                std::memcpy(mq.data() + 3 * kInkHidden, h_q.data()  + (2 * i + 1) * kInkHidden, kInkHidden * 4);
                d_msg_queries[i] = dalloc<float>(4 * kInkHidden);
                INK_CK(cudaMemcpy(d_msg_queries[i], mq.data(), mq.size() * 4, cudaMemcpyHostToDevice));
            }
        }
        for (int il = 0; il < man.c.n_phys; ++il) {
            const std::string p = "model.llm.layers." + std::to_string(il);
            d_sconv_attn[il] = (float*)(d_trunk + man.get(p + ".attn_sconv.weight").off);
            d_sconv_mlp[il]  = (float*)(d_trunk + man.get(p + ".mlp_sconv.weight").off);
            if (man.c.is_swa[il]) {
                d_sconv_k[il] = (float*)(d_trunk + man.get(p + ".attn.k_sconv.weight").off);
                d_sconv_v[il] = (float*)(d_trunk + man.get(p + ".attn.v_sconv.weight").off);
            } else {
                // Global static_w is [4, 1024] with lag 0 first -> flip(0).T -> [1024, 4] with lag 3..0!
                auto flip_t = [&](const std::string& tname) -> float* {
                    std::vector<float> src(4 * kInkKVDim), dst(kInkKVDim * 4);
                    INK_CK(cudaMemcpy(src.data(), d_trunk + man.get(tname).off, src.size() * 4, cudaMemcpyDeviceToHost));
                    for (int c = 0; c < kInkKVDim; ++c) {
                        for (int l = 0; l < 4; ++l) dst[c * 4 + l] = src[(3 - l) * kInkKVDim + c];
                    }
                    float* dptr = dalloc<float>(dst.size());
                    INK_CK(cudaMemcpy(dptr, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice));
                    return dptr;
                };
                d_sconv_k[il] = flip_t(p + ".attn.k_sconv.static_w");
                d_sconv_v[il] = flip_t(p + ".attn.v_sconv.static_w");
            }
        }

        // 4. Build exact 2-stage Cauchy-Schwarz screening index for BF16 or S6_K unembed (SQ-20, SQ-15, SQ-10)!
        const auto& ui = man.get("model.llm.unembed.weight");
        if (build_screen && (ui.fmt == FMT_BF16 || ui.fmt == FMT_S6_K)) {
            INK_CK(ink_cuda_mem_info(&vfree, &vtot));
            if (ink_trace::pfdet()
                    ? (ink_trace::pfdet_screen_env() == 1 || (ink_trace::pfdet_screen_env() == 2 && vfree > (2048ull << 20) + ds_cut_bytes))
                    : (vfree > (2048ull << 20) + ds_cut_bytes)) {   // ink/pfdet: static screen choice (default 0=off matching 16 GB box)
                unembed_screen.V = man.c.vocab_unpadded;
                unembed_screen.q8  = dalloc<int8_t>((size_t)unembed_screen.V * kInkHidden);
                unembed_screen.sc  = dalloc<float>(unembed_screen.V);
                unembed_screen.eps = dalloc<float>(unembed_screen.V);
                if (ui.fmt == FMT_BF16) {
                    k_ink_build_unembed_screen_bf16<<<(unembed_screen.V + 7) / 8, 256>>>(
                        reinterpret_cast<const uint16_t*>(d_trunk + ui.off),
                        unembed_screen.q8, unembed_screen.sc, unembed_screen.eps, unembed_screen.V);
                } else {
                    k_ink_build_unembed_screen_s6k<<<(unembed_screen.V + 7) / 8, 256>>>(
                        d_trunk + ui.off,
                        unembed_screen.q8, unembed_screen.sc, unembed_screen.eps, unembed_screen.V);
                }
                INK_CK(cudaDeviceSynchronize());
                unembed_screen.ready = true;
            }
        }

        std::fprintf(stderr, "[InkCUDA] Loaded %s (%s): trunk=%.2f GB (%.2fs), experts=%zu VRAM / %zu host (%.2fs, hyb=%d, promo=%d, pf_buf=%.0fMB), sm120_tc=%d, screen=%d\n",
                     strata_path.c_str(), man.build.c_str(), (double)trunk_bytes / 1e9, t_trunk,
                     n_vram_experts, n_host_experts, t_exp, (int)hybrid.active, hybrid.n_promo_slots,
                     (double)hybrid.pf_stage_bytes / (1024.0 * 1024.0), (int)sm120::available(), (int)unembed_screen.ready);
        return true;
    }

    // ---- ink/one-fr1 (ONE ENGINE gap 2, design 3(b)): the formats of this model and the levers that can act on them. One
    // [ink-fmt] line when a lever of the registry is on; else nothing (identity off). No compute path reads it.
    void one_fr1_census(const char* src) {
        ink_core::LeverOn on;
        on.ot5 = ink_trace::ot5_on(); on.skc = ink_trace::skc_on(); on.sf4pd = ink_trace::sf4pd(); on.q8l = ink_trace::q8l_on();
        on.denset = ink_trace::denset(); on.denset_bf16 = ink_trace::denset_bf16(); on.mxg = ink_trace::mxg();
        on.hc2 = ink_trace::hc2(); on.hc2p = ink_trace::hc2p(); on.hc2d = ink_trace::hc2d(); on.hc2dl = ink_trace::hc2dl();
        on.f32t = ink_trace::f32t();
        if (!on.any()) return;
        ink_core::FmtCensus c;
        c.source = src ? src : "?";
        c.layers = man.c.n_phys;
        const int n_info = (int)(sizeof(moe_info) / sizeof(moe_info[0]));
        for (int il = 0; il < man.c.n_phys && il < n_info; ++il)
            c.add_layer(moe_info[il].has_sf4, moe_info[il].has_mx8, moe_info[il].has_sk, moe_info[il].has_gguf);
        for (const auto& kv : man.trunk) c.add_trunk((int)kv.second.fmt, kv.second.rows(), kv.second.cols());
        for (const auto& kv : man.dspark) c.add_drafter((int)kv.second.fmt, kv.second.rows(), kv.second.cols());
        const auto hu = man.trunk.find("model.llm.unembed.weight");
        c.head_fmt = (hu != man.trunk.end()) ? (int)hu->second.fmt : -1;
        const std::string line = ink_core::fmt_census_line(c, on);
        std::fwrite(line.data(), 1, line.size(), stderr);
    }

    // ---- ink/e2 fork: the load side of E2 (called only when e2_want)
    void e2_release(const std::string& why) {
        hybrid.e2_free_arena();
        e2_want = false;
        e2_why = why;
        e2_order.clear();
        e2_host_n = 0;
        std::fprintf(stderr, "[ink-e2] E2 off for this run: %s\n", why.c_str());
    }
    // key -> directory index (the directory is by layer; within a layer the expert id is the key's low part). Not const: the
    // reader's accessors are called as load() calls them (strata_reader.hpp is not on the desk).
    bool e2_key_di(std::vector<int>& key_di) {
        const auto& dir = e2_store->dir();   // ink/one-es1
        const int NE = man.c.n_experts, n_total = (int)dir.size();
        key_di.assign((size_t)n_total, -1);
        for (int di = 0; di < n_total; ++di) {
            const int key = (di / NE) * NE + (int)dir[(size_t)di].expert_id;
            if (key < 0 || key >= n_total || key_di[(size_t)key] >= 0) return false;
            key_di[(size_t)key] = di;
        }
        return true;
    }
    // The cold order (interface input 1) and the host arena for its host set (64-byte steps). Pageable unless INK_E2_PIN=1.
    void e2_arena_alloc() {
        const auto& dir = e2_store->dir();   // ink/one-es1
        const int NE = man.c.n_experts;
        const int n_total = (int)dir.size();
        const one_plan::Layout L{man.c.n_phys, man.c.core_start, man.c.core_end, NE};
        std::vector<int> key_di;
        const ink_core::LoopShape shape{man.c.n_phys, man.c.core_start, man.c.core_end, NE};   // ink/one-es1: the family rule
        if (!one_plan::layout_ok(L) || !ink_core::loop_e2_fits(shape, n_total, kInkPhysLayers, kInkExperts) || !e2_key_di(key_di)) {
            e2_release("the manifest's loop structure or the expert directory does not fit the E2 layout");
            return;
        }
        std::vector<int64_t> bytes((size_t)n_total);
        for (int k = 0; k < n_total; ++k) bytes[(size_t)k] = (int64_t)dir[(size_t)key_di[(size_t)k]].body_bytes;
        e2_order.clear();
        if (const char* pf = ink_one_rows::profile_path()) {
            std::vector<unsigned long long> picks;
            std::string why;
            if (ink_one_rows::load_profile(pf, man.c.n_phys, NE, picks, why)) {
                e2_order = one_plan::cold_order(picks, bytes, L);
                e2_picks = picks;   // one/inv-cache: the heat of a slab (STRATA_ONE_PLACE_CACHE=heat)
                e2_order_src = std::string("pick profile ") + pf;
            } else {
                std::fprintf(stderr, "[ink-e2] the pick profile %s: %s; the slab order is used\n", pf, why.c_str());
            }
        }
        if (e2_order.empty()) {
            const auto& vorder = e2_store->load_order();   // ink/one-es1
            const bool by_pack = ((int)vorder.size() == n_total);
            std::vector<int> rank((size_t)n_total);
            for (int k = 0; k < n_total; ++k) rank[(size_t)k] = k % NE;
            if (by_pack) {
                for (int p = 0; p < n_total; ++p) {
                    const int di = (int)vorder[(size_t)p];
                    if (di >= 0 && di < n_total) rank[(size_t)((di / NE) * NE + (int)dir[(size_t)di].expert_id)] = p;
                }
            }
            e2_order = one_plan::fallback_order(L, rank);
            e2_order_src = by_pack ? "slab order, halves by the pack load order" : "slab order, halves by expert id";
        }
        e2_host_n = std::min(one_plan::host_max(L), (int)e2_order.size());
        size_t ab = 0;
        for (int i = 0; i < e2_host_n; ++i) ab += (size_t)((bytes[(size_t)e2_order[(size_t)i]] + 63) & ~(int64_t)63);
        const bool pin = ink_trace::pin_wanted();
        auto adm = one_plan::arena_admit(pin, (int64_t)ab, (int64_t)ink_ram_available_bytes(), ink_trace::pin_ledger(),   // one/porte2-e2d: not const
                                                  ink_trace::arena_cap_bytes());
        if (!adm.ok && ink_one_rows::min_frac() > 0) {   // one/porte2-e2d (STRATA_ONE_PLACE_MIN_FRAC): the cold prefix that fits, if it holds MIN_FRAC % of the need
            const int64_t fit = one_plan::arena_fit(pin, (int64_t)ink_ram_available_bytes(), ink_trace::pin_ledger(), ink_trace::arena_cap_bytes());
            int n2 = 0;
            size_t ab2 = 0;
            while (n2 < e2_host_n) {
                const size_t b = (size_t)((bytes[(size_t)e2_order[(size_t)n2]] + 63) & ~(int64_t)63);
                if ((int64_t)(ab2 + b) > fit) break;
                ab2 += b;
                ++n2;
            }
            const bool keep = n2 > 0 && one_plan::min_frac_ok((int64_t)ab2, (int64_t)ab, ink_one_rows::min_frac());
            std::fprintf(stderr, "[one-place] STATE e2d{need_b=%zu,fit_b=%lld,host_b=%zu,host_n=%d,of=%d,min_frac=%d,why=%s,keep=%d}\n", ab,
                         (long long)fit, ab2, n2, e2_host_n, ink_one_rows::min_frac(), one_plan::why_text(adm.why), keep ? 1 : 0);
            if (keep) {
                e2_host_n = n2;
                ab = ab2;
                adm = one_plan::arena_admit(pin, (int64_t)ab, (int64_t)ink_ram_available_bytes(), ink_trace::pin_ledger(), ink_trace::arena_cap_bytes());
            } else {
                std::fprintf(stderr, "[one-place] *** E2 OFF FOR THIS RUN: the host arena fits %zu of %zu bytes, below MIN_FRAC %d %% ***\n", ab2, ab,
                             ink_one_rows::min_frac());
            }
        }
        if (!adm.ok) {
            ink_one_huge::strict_exit(pin, "the host arena passes the pinned cap or the free RAM");   // one/wp4: strict = STATE record + exit 2
            e2_release(std::string(pin ? "INK_E2_PIN=1: " : "") + "the host arena of " + std::to_string(ab) + " bytes: " +
                       one_plan::why_text(adm.why));
            return;
        }
        std::string why;
        // ---- ink/e2arena2: the first try is the parent's full arena (the same host set, the same slabs)
        const bool e2a_on = ink_trace::arena_on() && pin;
        const int e2a_full_n = e2_host_n;
        hybrid.e2_pin4k_ok = e2a_on && ink_trace::short_mode() == 2;
        hybrid.e2_collapse_ok = e2a_on && ink_trace::short_mode() >= 1;
        bool e2a_ok = hybrid.e2_alloc_arena(ab, pin, why);
        const size_t e2a_need1 = hybrid.e2_huge_need, e2a_got1 = hybrid.e2_huge_got, e2a_col1 = hybrid.e2_huge_collapsed;
        const int e2a_crc = hybrid.e2_collapse_rc;
        const bool e2a_short1 = hybrid.e2_short;   // the first (full) try met a 2 MB shortage
        size_t e2a_need2 = 0, e2a_got2 = 0;
        const char* e2a_mode = !e2a_ok ? "standby" : (hybrid.e2_arena_mixed() ? "pin4k" : (e2a_col1 > 0 ? "collapse" : "full"));
        if (!e2a_ok && e2a_on && hybrid.e2_short && ink_trace::short_mode() == 1) {
            // a real shortage: the context-sized host set (the cold prefix of the same order) in 2 MB pages, else with 4 KB pins
            int pick_n = e2a_full_n;
            if (e2_arena_ctx > 0 && e2_arena_pos_b > 0) {
                int n_glob = 0;
                for (int il = 0; il < man.c.n_phys; ++il) {
                    if (il < (int)man.c.is_swa.size() && man.c.is_swa[(size_t)il] == 0) {
                        n_glob += (il >= man.c.core_start && il < man.c.core_end) ? man.c.num_passes : 1;
                    }
                }
                const size_t kv_full_b = static_cast<size_t>(std::max(1, n_glob)) * static_cast<size_t>(std::max(1, e2_arena_slots)) *
                                         static_cast<size_t>(e2_arena_ctx) * e2_arena_pos_b;
                const size_t peak_1v_b = static_cast<size_t>(std::max(1, e2_arena_slots)) * static_cast<size_t>(e2_arena_ctx) * e2_arena_pos_b;
                const size_t target_b = std::max<size_t>(1024ull << 20, kv_full_b + (1024ull << 20) + peak_1v_b);
                const int min_n = std::min(e2a_full_n, ink_one_rows::e2_slab_max());
                size_t acc_b = 0;
                pick_n = 0;
                while (pick_n < e2a_full_n && (pick_n < min_n || acc_b < target_b)) {
                    acc_b += (size_t)((bytes[(size_t)e2_order[(size_t)pick_n]] + 63) & ~(int64_t)63);
                    ++pick_n;
                }
            }
            e2_host_n = pick_n;
            ab = 0;
            for (int i = 0; i < e2_host_n; ++i) ab += (size_t)((bytes[(size_t)e2_order[(size_t)i]] + 63) & ~(int64_t)63);
            hybrid.e2_pin4k_ok = true;
            hybrid.e2_collapse_ok = false;
            std::string why2;
            e2a_ok = hybrid.e2_alloc_arena(ab, pin, why2);
            e2a_need2 = hybrid.e2_huge_need;
            e2a_got2 = hybrid.e2_huge_got;
            if (e2a_ok) e2a_mode = hybrid.e2_arena_mixed() ? (pick_n < e2a_full_n ? "shrink+pin4k" : "pin4k") : "shrink";
            else why += "; ink/e2arena2 retry: " + why2;
        }
        hybrid.e2_pin4k_ok = false;
        hybrid.e2_collapse_ok = false;
        hybrid.e2_arena_short = e2a_short1;   // ink/e2arena2 STABLE API: one store a load
        if (ink_trace::arena_on()) {
            ink_trace::e2arena_run(e2a_mode, e2_arena_ctx, e2_arena_slots, e2a_ok ? e2_host_n : 0, e2a_full_n, e2a_need1, e2a_got1, e2a_col1,
                                e2a_crc, e2a_need2, e2a_got2, e2a_ok ? hybrid.e2_arena_kind : 0, ink_trace::thp_cap());
        }
        if (!e2a_ok) { ink_one_huge::strict_exit(pin, why.c_str()); e2_release(why); return; }   // one/wp4: strict = STATE record + exit 2 (one/porte2-arena: kept)
        std::fprintf(stderr, "[ink-e2] host arena %.2f GB for %d experts (%s), %s%s\n", (double)hybrid.e2_arena_bytes / 1e9, e2_host_n,
                     e2_order_src.c_str(), hybrid.e2_arena_kind >= 2 ? "pinned in 2 MB pages, device-mapped: tier 1 " : "pageable: tier 2",
                     hybrid.e2_arena_kind == 2 ? "(hugetlbfs)" : (hybrid.e2_arena_kind == 3 ? "(transparent huge pages)" :
                     (hybrid.e2_arena_mixed() ? "(mixed 2 MB + 4 KB pinned pages, ink/e2arena2)" : "")));
    }
    // The E2 layout (E2-DESIGN.md 2.2 with the unit of MAYA-PORT-PLAN.md 3.1): the experts outside the host set in one block (d_sec4,
    // the offset base), the host set in slabs of kSlabExperts in order, each host-set body also in the arena; all tier 0; the CPU
    // pool and the stage buffers wait for the first tier-2 demotion (tier 1 needs neither).
    bool e2_load_layout(std::vector<InkExpertDev>& h_exp, int cpu_threads, std::string& err,
                        size_t card_budget = static_cast<size_t>(-1)) {   // ink/one-es3: a budget = the tiered start
        const auto& dir = e2_store->dir();   // ink/one-es1: no file format below this line
        const int NE = man.c.n_experts;
        const int n_total = (int)dir.size();
        auto al = [](size_t b) { return (b + (size_t)one_plan::kBodyAlign - 1) & ~((size_t)one_plan::kBodyAlign - 1); };
        std::vector<int> key_di;
        if (!e2_key_di(key_di)) { err = "ink/e2: the expert directory has a bad or repeated expert id"; return false; }
        std::vector<uint8_t> in_host((size_t)n_total, 0);
        for (int i = 0; i < e2_host_n; ++i) in_host[(size_t)e2_order[(size_t)i]] = 1;
        if (!strata::core::vmm_available()) {
            e2_release("virtual memory is unavailable (the shipped tiered load runs)");
            return true;
        }
        const uint64_t gran = strata::core::vmm_granularity();
        if (gran == 0) {
            e2_release("virtual memory granularity is zero (the shipped tiered load runs)");
            return true;
        }
        // InkE2 VMM layout: pinned hot prefix [0..core_b_al), then host-set experts hottest-to-coldest [core_b_al..total_b) so tail eviction frees 2 MiB chunks coldest-first.
        size_t e2_vf0 = 0, e2_vf1 = 0, e2_vt = 0;
        (void)ink_cuda_mem_info(&e2_vf0, &e2_vt);
        size_t core_b = 0;
        std::vector<strata::one::PoolSlot> pack_slots;
        pack_slots.reserve((size_t)n_total);
        std::vector<uint16_t> pack_key_order;
        pack_key_order.reserve((size_t)n_total);
        for (int k = 0; k < n_total; ++k) {
            if (in_host[(size_t)k]) continue;
            const auto& e = dir[(size_t)key_di[(size_t)k]];
            strata::one::PoolSlot ps;
            ps.key = k;
            ps.body_off = (uint64_t)core_b;
            ps.body_bytes = e.body_bytes;
            ps.gu_code = e.gu_code_id;
            ps.dn_code = e.dn_code_id;
            pack_slots.push_back(ps);
            pack_key_order.push_back((uint16_t)k);
            core_b += al((size_t)e.body_bytes);
        }
        const size_t core_b_al = ((std::max<size_t>(256, core_b) + (size_t)gran - 1) / (size_t)gran) * (size_t)gran;
        size_t pack_cur = core_b_al;
        for (int i = e2_host_n - 1; i >= 0; --i) {
            const int k = e2_order[(size_t)i];
            const auto& e = dir[(size_t)key_di[(size_t)k]];
            strata::one::PoolSlot ps;
            ps.key = k;
            ps.body_off = (uint64_t)pack_cur;
            ps.body_bytes = e.body_bytes;
            ps.gu_code = e.gu_code_id;
            ps.dn_code = e.dn_code_id;
            pack_slots.push_back(ps);
            pack_key_order.push_back((uint16_t)k);
            pack_cur += al((size_t)e.body_bytes);
        }
        // round 4: with the core pool the total is what the core computes (the end of the last body, no pad); else the padded value as before
        const uint64_t total_b = e2_core_pool ? std::max<uint64_t>(256, e2_core_total_bytes(pack_slots)) : std::max<uint64_t>((uint64_t)core_b_al, (uint64_t)pack_cur);
        const int64_t total_chunks = (int64_t)((total_b + gran - 1) / gran);
        e2_hot_chunks = std::min<size_t>(core_b_al / (size_t)gran, (size_t)total_chunks);
        e2_core_total_chunks = e2_core_pool ? total_chunks : 0;   // review rank 17 item 1: E2 reads the core pool range from here (the pool lives in one_main)
        e2_core_gran = e2_core_pool ? (uint64_t)gran : 0;
        int e2_k_off = 0;   // ink/one-es3: leading tail chunks that start unmapped (tier 1)
        if (card_budget != static_cast<size_t>(-1)) {
            const int64_t n_cold = std::max<int64_t>(0, total_chunks - (int64_t)e2_hot_chunks);
            std::vector<int64_t> sb((size_t)n_cold, (int64_t)gran);
            e2_k_off = ink_core::tiered_start_slabs(sb, (int64_t)core_b_al, (int64_t)std::min<size_t>(card_budget, (size_t)INT64_MAX));
            if (e2_k_off < 0) {
                e2_release("the tiered start: the hot block alone does not fit the card budget (the shipped tiered load runs)");
                return true;
            }
        }
        const int64_t init_chunks = std::max<int64_t>((int64_t)e2_hot_chunks, total_chunks - (int64_t)e2_k_off);
        const uint64_t init_vram_b = (uint64_t)init_chunks * gran;
        if (!e2_core_pool) {
            elastic_sec4.heat().init(strata::ink::poolad::heat_layout(man.c.n_phys, NE, man.c.core_start, man.c.core_end, man.c.num_passes, man.c.top_k),
                                     pack_key_order);
            strata::one::PoolConfig pcfg;
            pcfg.min_keep_bytes = (uint64_t)core_b_al;
            if (!elastic_sec4.init_vmm(total_b, init_vram_b, pack_slots, pcfg)) {
                elastic_sec4.release();
                e2_hot_chunks = 0;
                e2_release("virtual memory reservation failed for the expert pool (the shipped tiered load runs)");
                return true;
            }
            d_sec4 = elastic_sec4.base();
        } else {
            d_sec4 = nullptr;
            // Review rank 17 item 4: the heat order does not reach the core pool. The standalone pool gets pack_key_order in heat().init; the core pool starts every key at heat 0.5 (core/one_mover.hpp init_pool).
            std::fprintf(stderr, "[ink-e2] heat order: not applied in the core pool (the pack order %s is the slot order; core init_pool starts every key at the same heat)\n", e2_order_src.c_str());
        }
        // the arena: the host copy of each host-set expert (a demotion needs no DtoH copy, E2-DESIGN.md 2.7)
        hybrid.host_meta.assign((size_t)n_total, {});
        hybrid.orig_host_off.assign((size_t)n_total, 0);
        hybrid.e2_tier.assign((size_t)n_total, 0);
        size_t h_cur = 0;
        e2_max_exp = 0;
        for (int k = 0; k < n_total; ++k) e2_max_exp = std::max<size_t>(e2_max_exp, (size_t)dir[(size_t)key_di[(size_t)k]].body_bytes);
        for (int i = 0; i < e2_host_n; ++i) {
            const int k = e2_order[(size_t)i];
            const auto& e = dir[(size_t)key_di[(size_t)k]];
            if (h_cur + (size_t)e.body_bytes > hybrid.e2_arena_bytes) { err = "ink/e2: the host arena is too small"; return false; }
            uint8_t* hdst = hybrid.e2_arena + h_cur;
            if (!e2_store->read_body(key_di[(size_t)k], e, hdst, err)) return false;   // ink/one-es1
            auto& hm = hybrid.host_meta[(size_t)k];
            hm.body = hdst;
            hm.body_bytes = (uint32_t)e.body_bytes;
            hm.dn_off = e.dn_offset;
            hm.gu_code = e.gu_code_id;
            hm.dn_code = e.dn_code_id;
            hm.cold_ssd = false;
            hybrid.orig_host_off[(size_t)k] = h_cur;
            h_cur += (size_t)((e.body_bytes + 63ull) & ~63ull);
        }
        std::vector<uint8_t> tmp;
#if INK_SKRP_BUILD
        const bool skrp_ex = ink_trace::ska() || ink_trace::sk2() || ink_trace::sk3() || ink_trace::skst() || ink_trace::pfws_on();
        const bool skrp_go = ink_trace::skrp_on() && e2_host_n == 0 && !skrp_ex;   // ink/skrp: the gate (NOTES-SKRP.md 5)
        if (ink_trace::skrp_on() && !skrp_go) ink_trace::skrp_skip(e2_host_n != 0 ? 2 : 3);
        std::vector<uint8_t> skrp_tmp;
        int skrp_nb = 0, skrp_nr = 0;
#else
        if (ink_trace::skrp_on()) ink_trace::skrp_skip(1);   // ink/skrp: a build without -DINK_SKRP_BUILD=1
#endif
        e2_expert_rows.clear();
        if (e2_core_pool) {
            e2_expert_rows.reserve(pack_slots.size());
            e2_hot_host_bodies.resize(std::max<size_t>(1, core_b));
            for (const auto& s : pack_slots) {
                const int k = s.key;
                e2_expert_rows.push_back(strata_fam_expert_row{
                    k, s.body_off, s.body_bytes, (int)s.gu_code, (int)s.dn_code});
                if (!in_host[(size_t)k]) {
                    const auto& e = dir[(size_t)key_di[(size_t)k]];
                    uint8_t* hdst = e2_hot_host_bodies.data() + s.body_off;
                    if (!e2_store->read_body(key_di[(size_t)k], e, hdst, err)) return false;
#if INK_SKRP_BUILD
                    if (skrp_go) {
                        const int nr = one_skrp::repack_body(hdst, (int)e.gu_code_id, (int)e.dn_code_id, (uint64_t)e.dn_offset, kInkInter, kInkHidden, skrp_tmp);
                        skrp_nr += nr; skrp_nb += (nr > 0);
                    }
#endif
                    auto& hm = hybrid.host_meta[(size_t)k];
                    hm.body = hdst;
                    hm.body_bytes = (uint32_t)e.body_bytes;
                    hm.dn_off = e.dn_offset;
                    hm.gu_code = e.gu_code_id;
                    hm.dn_code = e.dn_code_id;
                }
                h_exp[(size_t)k].body_off = s.body_off;
                h_exp[(size_t)k].tier = 0;
            }
            n_vram_experts = static_cast<size_t>(n_total);
        } else {
        e2_expert_rows.reserve(elastic_sec4.slots().size());
        for (const auto& s : elastic_sec4.slots()) {
            const int k = s.key;
            e2_expert_rows.push_back(strata_fam_expert_row{
                k, s.body_off, s.body_bytes, (int)s.gu_code, (int)s.dn_code});
            if (!s.resident) {   // ink/one-es3: unmapped tail starts in tier 1 (pinned mapped arena)
                const size_t ho = (size_t)hybrid.orig_host_off[(size_t)k];
                h_exp[(size_t)k].tier = 1;
                h_exp[(size_t)k].body_off = (uint64_t)((intptr_t)(hybrid.e2_arena_dev + ho) - (intptr_t)d_sec4);
                hybrid.e2_tier[(size_t)k] = 1;
                ++t1_by_layer[k / NE];
                ++n_t1_experts;
                continue;
            }
            if (in_host[(size_t)k]) {
                INK_CK(cudaMemcpy(d_sec4 + s.body_off, hybrid.host_meta[(size_t)k].body,
                                  hybrid.host_meta[(size_t)k].body_bytes, cudaMemcpyHostToDevice));
            } else {
                const auto& e = dir[(size_t)key_di[(size_t)k]];
                tmp.resize((size_t)e.body_bytes);
                if (!e2_store->read_body(key_di[(size_t)k], e, tmp.data(), err)) return false;   // ink/one-es1
#if INK_SKRP_BUILD
                if (skrp_go) {
                    const int nr = one_skrp::repack_body(tmp.data(), (int)e.gu_code_id, (int)e.dn_code_id, (uint64_t)e.dn_offset, kInkInter, kInkHidden, skrp_tmp);
                    skrp_nr += nr; skrp_nb += (nr > 0);
                }
#endif
                INK_CK(cudaMemcpy(d_sec4 + s.body_off, tmp.data(), (size_t)e.body_bytes, cudaMemcpyHostToDevice));
            }
            h_exp[(size_t)k].body_off = s.body_off;
            h_exp[(size_t)k].tier = 0;
        }
        n_vram_experts = elastic_sec4.resident_count();
        }
#if INK_SKRP_BUILD
        if (skrp_go) { ink_trace::skrp_live_flag().store(1); ink_trace::skrp_ran(skrp_nb, skrp_nr); }
#endif
        (void)ink_cuda_mem_info(&e2_vf1, &e2_vt);
        {
            const size_t ship_b = (sec4_bytes + (size_t)gran - 1) / (size_t)gran * (size_t)gran;
            e2_overhead_b = (e2_vf0 > e2_vf1 && e2_vf0 - e2_vf1 > ship_b) ? (e2_vf0 - e2_vf1 - ship_b) : 0;
        }
        n_host_experts = 0;
        e2_cpu_threads = cpu_threads;
        e2_tier1 = (hybrid.e2_arena_dev != nullptr);
        e2_hexp = h_exp;
        e2_loaded = true;
        std::fprintf(stderr, "[ink-e2] E2 VMM layout: hot %.2f GiB (%zu chunks), cold tail %lld chunks (%d experts, %s), arena %.2f GB; tier %d; "
                             "%.1f MiB above the shipped block\n",
                     (double)core_b_al / 1073741824.0, e2_hot_chunks, (long long)e2_cold_chunks(), e2_host_n, e2_order_src.c_str(),
                     (double)h_cur / 1e9, e2_tier1 ? 1 : 2, (double)e2_overhead_b / 1048576.0);
        if (e2_k_off > 0) {
            std::fprintf(stderr, "[ink-e2] tiered start: %d of %lld tail chunks (%zu experts, %.2f GiB) off the card from the load, tier 1; "
                                 "card budget %.2f GiB\n", e2_k_off, (long long)e2_cold_chunks(), n_t1_experts,
                         (double)((uint64_t)e2_k_off * gran) / 1073741824.0, (double)card_budget / 1073741824.0);
        }
        return true;
    }

    // Hardware P2P roundtrip + latency probe between g0 and g1.
    // On PCIe root-complex systems without NVLink/PCIe-switch, cudaDeviceCanAccessPeer can report true
    // while peer DMA stalls for tens of milliseconds; benchmark P2P vs portable pinned-host bounce and
    // auto-select whichever is genuinely faster (honoring STRATA_CUDA_PEER_PINNED=1 / STRATA_CUDA_PEER_P2P=1).
    static bool probe_p2p(int g0, int g1) {
        if (const char* env = std::getenv("STRATA_CUDA_PEER_PINNED"); env && std::atoi(env) != 0) return false;
        const bool force_p2p = []() {
            const char* env = std::getenv("STRATA_CUDA_PEER_P2P");
            return env && std::atoi(env) != 0;
        }();
        int can01 = 0, can10 = 0;
        if (cudaDeviceCanAccessPeer(&can01, g0, g1) != cudaSuccess ||
            cudaDeviceCanAccessPeer(&can10, g1, g0) != cudaSuccess || !can01 || !can10) {
            return false;
        }
        cudaSetDevice(g0);
        cudaError_t e0 = cudaDeviceEnablePeerAccess(g1, 0);
        if (e0 != cudaSuccess && e0 != cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); return false; }
        cudaSetDevice(g1);
        cudaError_t e1 = cudaDeviceEnablePeerAccess(g0, 0);
        if (e1 != cudaSuccess && e1 != cudaErrorPeerAccessAlreadyEnabled) {
            cudaSetDevice(g0); cudaDeviceDisablePeerAccess(g1); cudaGetLastError();
            return false;
        }
        cudaGetLastError();

        // 9,216-byte (1x kInkHidden float) roundtrip verification + latency comparison
        constexpr size_t kN = kInkHidden;
        constexpr size_t kB = kN * sizeof(float);
        std::vector<uint32_t> h_tx(kN), h_rx01(kN, 0), h_rx10(kN, 0);
        for (size_t i = 0; i < kN; ++i) h_tx[i] = (uint32_t)(0x12345678u ^ (i * 2654435761u));
        uint32_t *d0 = nullptr, *d1 = nullptr, *hp = nullptr;
        cudaStream_t s0 = nullptr, s1 = nullptr;
        cudaSetDevice(g0);
        cudaMalloc(&d0, kB);
        cudaHostAlloc(&hp, kB, cudaHostAllocPortable);
        cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking);
        cudaMemcpy(d0, h_tx.data(), kB, cudaMemcpyHostToDevice);
        cudaSetDevice(g1);
        cudaMalloc(&d1, kB);
        cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);
        cudaMemset(d1, 0, kB);

        bool ok = (cudaMemcpyPeer(d1, g1, d0, g0, kB) == cudaSuccess) &&
                  (cudaMemcpy(h_rx01.data(), d1, kB, cudaMemcpyDeviceToHost) == cudaSuccess);
        cudaSetDevice(g0);
        ok = ok && (cudaMemcpyPeer(d0, g0, d1, g1, kB) == cudaSuccess) &&
             (cudaMemcpy(h_rx10.data(), d0, kB, cudaMemcpyDeviceToHost) == cudaSuccess);
        ok = ok && (std::memcmp(h_tx.data(), h_rx01.data(), kB) == 0) &&
             (std::memcmp(h_tx.data(), h_rx10.data(), kB) == 0);

        double t_p2p_us = 1e9, t_pin_us = 1e9;
        if (ok && !force_p2p) {
            // Warmup + up to 8 timed roundtrips via P2P (early-exit if a single roundtrip stalls > 5 ms!)
            cudaSetDevice(g1);
            const double tw0 = now_s();
            cudaMemcpyPeerAsync(d1, g1, d0, g0, kB, s1);
            cudaMemcpyPeerAsync(d0, g0, d1, g1, kB, s1);
            cudaStreamSynchronize(s1);
            const double t_warm_us = (now_s() - tw0) * 1e6;
            if (t_warm_us > 5000.0) {
                t_p2p_us = t_warm_us;
            } else {
                const double tp0 = now_s();
                for (int it = 0; it < 8; ++it) {
                    cudaMemcpyPeerAsync(d1, g1, d0, g0, kB, s1);
                    cudaMemcpyPeerAsync(d0, g0, d1, g1, kB, s1);
                    cudaStreamSynchronize(s1);
                }
                t_p2p_us = (now_s() - tp0) * 1e6 / 8.0;
            }

            // Warmup + 8 timed roundtrips via portable pinned-host bounce
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            cudaSetDevice(g0); cudaEventCreateWithFlags(&ev0, cudaEventDisableTiming);
            cudaSetDevice(g1); cudaEventCreateWithFlags(&ev1, cudaEventDisableTiming);
            auto do_pin = [&]() {
                cudaSetDevice(g0);
                cudaMemcpyAsync(hp, d0, kB, cudaMemcpyDeviceToHost, s0);
                cudaEventRecord(ev0, s0);
                cudaSetDevice(g1);
                cudaStreamWaitEvent(s1, ev0, 0);
                cudaMemcpyAsync(d1, hp, kB, cudaMemcpyHostToDevice, s1);
                cudaMemcpyAsync(hp, d1, kB, cudaMemcpyDeviceToHost, s1);
                cudaEventRecord(ev1, s1);
                cudaSetDevice(g0);
                cudaStreamWaitEvent(s0, ev1, 0);
                cudaMemcpyAsync(d0, hp, kB, cudaMemcpyHostToDevice, s0);
                cudaStreamSynchronize(s0);
            };
            do_pin();
            const double th0 = now_s();
            for (int it = 0; it < 8; ++it) do_pin();
            t_pin_us = (now_s() - th0) * 1e6 / 8.0;
            cudaSetDevice(g0); cudaEventDestroy(ev0);
            cudaSetDevice(g1); cudaEventDestroy(ev1);
        }

        cudaSetDevice(g0); cudaStreamDestroy(s0); cudaFree(d0); cudaFreeHost(hp);
        cudaSetDevice(g1); cudaStreamDestroy(s1); cudaFree(d1);
        cudaSetDevice(g0);
        const bool use_p2p = ok && (force_p2p || (t_p2p_us < t_pin_us * 0.90 && t_p2p_us < 500.0));
        if (!use_p2p) {
            cudaSetDevice(g0); cudaDeviceDisablePeerAccess(g1); cudaGetLastError();
            cudaSetDevice(g1); cudaDeviceDisablePeerAccess(g0); cudaGetLastError();
            cudaSetDevice(g0);
        }
        if (ok && !force_p2p) {
            std::fprintf(stderr, "[InkCUDA] EP2 GPU%d<->GPU%d transport: %s (p2p=%.1f us vs pinned=%.1f us)\n",
                         g0, g1, use_p2p ? "direct-p2p" : "pinned-host", t_p2p_us, t_pin_us);
        }
        return use_p2p;
    }

    // Unified fast GPU loader for .strata v1.1, .gguf (Unsloth + ggml-org), HF safetensors,
    // Dual-GPU EP (`cuda-ep2`), AND Multi-GPU Pipeline Layer-Split (`cuda-ls`, 2..4 GPUs)!
    template <typename ModelFileT, typename DequantFn, typename RowBytesFn>
    bool load_from_model_file(
        const ModelFileT& mf,
        int gpu0,
        int gpu1,
        float ep_split_in,
        bool build_screen,
        std::string& err,
        size_t extra_reserve_bytes,
        DequantFn&& dequant_row,
        RowBytesFn&& row_bytes,
        double vram_experts_gb = -1.0,
        double ram_experts_gb = -1.0,
        bool ssd_experts = false,
        const std::vector<int>& all_gpus = {},
        const std::string& layer_split_spec = "",
        int cpu_threads = 0) {
        elastic_check_switch();   // one/b1b (UB-T1): a bad pool switch value exits 2 on every load path (no effect when the switches are unset)
        // Fast zero-overhead path for single-GPU .strata v1.1!
        const bool is_strata_fmt = (mf.m.format.rfind("strata", 0) == 0);
        const bool single_gpu_req = (gpu1 < 0) && (all_gpus.size() <= 1) && layer_split_spec.empty();
        if (is_strata_fmt && single_gpu_req) {
            return load(mf.path, gpu0, build_screen, err, extra_reserve_bytes, vram_experts_gb, ram_experts_gb, ssd_experts, cpu_threads);
        }

        // Collect deduplicated active GPU list (1..kMaxStages)
        std::vector<int> gpus;
        if (!all_gpus.empty()) {
            for (int g : all_gpus) {
                if (g >= 0 && std::find(gpus.begin(), gpus.end(), g) == gpus.end() && (int)gpus.size() < kMaxStages) {
                    gpus.push_back(g);
                }
            }
        }
        if (gpus.empty()) {
            gpus.push_back(gpu0);
            if (gpu1 >= 0 && gpu1 != gpu0) gpus.push_back(gpu1);
        }

        path = mf.path;
        primary_gpu = gpus[0];
        peer_gpu = (gpus.size() == 2) ? gpus[1] : -1;
        ep2_active = false;
        ep2_p2p = false;
        ls_active = false;
        n_stages = 1;
        stage_gpu[0] = primary_gpu;
        for (int il = 0; il < 24; ++il) layer_owner[il] = 0;
        ep_split = std::max(0.1f, std::min(0.9f, ep_split_in));

        std::vector<int> gpu_cc(gpus.size(), 0);
        std::vector<size_t> gpu_vf(gpus.size(), 0), gpu_vt(gpus.size(), 0);
        for (size_t gi = 0; gi < gpus.size(); ++gi) {
            INK_CK(cudaSetDevice(gpus[gi]));
            cudaDeviceProp prop{};
            INK_CK(cudaGetDeviceProperties(&prop, gpus[gi]));
            gpu_cc[gi] = prop.major * 10 + prop.minor;
            INK_CK(ink_cuda_mem_info(&gpu_vf[gi], &gpu_vt[gi], gpus[gi]));
        }
        INK_CK(cudaSetDevice(primary_gpu));
        sm_cc = gpu_cc[0];
        stage_cc[0] = sm_cc;
        stage_trunk_attn_fp16[0] = (sm_cc >= 70 && sm_cc < 80);

        // Choose Multi-GPU mode: Pipeline Layer-Split (`cuda-ls`) vs Dual-GPU EP (`cuda-ep2`)!
        // Auto-select Layer-Split on: explicit --layer-split, 3-4 GPUs, mixed arch, unequal VRAM (>15%),
        // Windows WDDM (avoids 48x/tok cross-GPU EP sync stalls & #6592), or non-P2P Linux rigs (Report C 2x 3090 EPYC!).
        if (gpus.size() >= 2) {
            const bool force_ep2 = (layer_split_spec == "off" || layer_split_spec == "none" || layer_split_spec == "ep2");
            bool mixed_cc = false;
            size_t min_vt = gpu_vt[0], max_vt = gpu_vt[0];
            for (size_t gi = 1; gi < gpus.size(); ++gi) {
                if (gpu_cc[gi] != gpu_cc[0]) mixed_cc = true;
                min_vt = std::min(min_vt, gpu_vt[gi]);
                max_vt = std::max(max_vt, gpu_vt[gi]);
            }
            const bool unequal_vram = (min_vt > 0) && ((double)max_vt > (double)min_vt * 1.15);
#ifdef _WIN32
            const bool prefer_ls_os = true;
#else
            const bool prefer_ls_os = false;
#endif
            const bool explicit_ls = !layer_split_spec.empty() && !force_ep2;
            bool p2p01 = false;
            if (!force_ep2 && (explicit_ls || gpus.size() > 2 || mixed_cc || unequal_vram || prefer_ls_os)) {
                ls_active = true;
            } else if (gpus.size() == 2) {
                p2p01 = probe_p2p(gpus[0], gpus[1]);
                INK_CK(cudaSetDevice(primary_gpu));
                if (!force_ep2 && !p2p01) {
                    ls_active = true;
                    std::fprintf(stderr, "[InkCUDA] Multi-GPU non-P2P detected: auto-selecting Pipeline Layer-Split (--layer-split auto, 6 handoffs/tok vs 48x EP sync)\n");
                } else {
                    ep2_active = true;
                    ep2_p2p = p2p01;
                    peer_gpu = gpus[1];
                }
            } else {
                ls_active = true;
            }
        }
        if (ls_active) {
            n_stages = (int)gpus.size();
            for (int s = 0; s < n_stages; ++s) {
                stage_gpu[s] = gpus[s];
                stage_cc[s] = gpu_cc[s];
                stage_trunk_attn_fp16[s] = (stage_cc[s] >= 70 && stage_cc[s] < 80);
                for (int t = 0; t < n_stages; ++t) stage_p2p[s][t] = (s == t);
            }
            for (int a = 0; a < n_stages; ++a) {
                for (int b = a + 1; b < n_stages; ++b) {
                    const bool ok = probe_p2p(stage_gpu[a], stage_gpu[b]);
                    stage_p2p[a][b] = ok;
                    stage_p2p[b][a] = ok;
                }
            }
            INK_CK(cudaSetDevice(primary_gpu));
        }

        // 1. Populate InkManifest directly from unified InkModelFile
        man = InkManifest{};
        man.build = mf.m.build;
        man.c.n_phys         = mf.m.c.n_phys;
        man.c.n_visits       = mf.m.c.n_visits;
        man.c.hidden         = mf.m.c.hidden;
        man.c.inter          = mf.m.c.inter;
        man.c.vocab_padded   = mf.m.c.vocab_padded;
        man.c.vocab_unpadded = mf.m.c.vocab_unpadded;
        man.c.n_head         = mf.m.c.n_head;
        man.c.n_kv           = mf.m.c.n_kv;
        man.c.head_dim       = mf.m.c.head_dim;
        man.c.d_rel          = mf.m.c.d_rel;
        man.c.rel_extent     = mf.m.c.rel_extent;
        man.c.swa_win        = mf.m.c.swa_win;
        man.c.block_size     = mf.m.c.block_size;
        man.c.n_experts      = mf.m.c.n_experts;
        man.c.top_k          = mf.m.c.top_k;
        man.c.core_start     = mf.m.c.core_start;
        man.c.core_end       = mf.m.c.core_end;
        man.c.num_passes     = mf.m.c.num_passes;
        man.c.gate_rank      = mf.m.c.gate_rank;
        man.c.eos_id         = mf.m.c.eos_token_id;
        man.c.rms_eps        = mf.m.c.rms_eps;
        man.c.qk_clip        = mf.m.c.qk_l2_clip;
        man.c.rel_clip       = mf.m.c.rel_l2_clip;
        man.c.log_alpha      = mf.m.c.log_scale_alpha;
        man.c.log_floor      = mf.m.c.log_scale_floor;
        man.c.route_scale    = mf.m.c.route_scale;
        man.c.situ_beta      = mf.m.c.situ_beta;
        man.c.situ_lb        = mf.m.c.situ_lb;
        man.c.logit_softcap  = mf.m.c.logit_softcap;
        man.c.is_swa.assign(mf.m.c.is_swa.begin(), mf.m.c.is_swa.end());
        man.has_dspark       = mf.m.dspark.present;
        man.c.dspark_taps.assign(mf.m.dspark.target_visits.begin(), mf.m.dspark.target_visits.end());   // ink/taps
        for (const auto& kv : mf.m.trunk) {
            TensorInfo ti;
            ti.name = kv.second.name;
            ti.fmt = kv.second.fmt;
            ti.shape = kv.second.shape;
            ti.off = kv.second.off;
            ti.bytes = kv.second.bytes;
            man.trunk[kv.first] = std::move(ti);
        }
        for (const auto& kv : mf.m.dspark_tensors) {
            TensorInfo ti;
            ti.name = kv.second.name;
            ti.fmt = kv.second.fmt;
            ti.shape = kv.second.shape;
            ti.off = kv.second.off;
            ti.bytes = kv.second.bytes;
            man.dspark[kv.first] = std::move(ti);
        }

        // ink/one-es2 (ONE ENGINE gap 1): E2 on a GGUF or safetensors file, read through the expert store (any format). One GPU
        // only (the backend's e2_want rule); the order and the host arena now, before the trunk read (as load() does).
        ink_core::ModelFileStore<ModelFileT> e2_mf_store;
        ink_core::RepackedStore e2_rp_store;   // ink/one-rps: the store of a file whose experts are repacked to SF4 at load
        if (e2_want && ink_core::e2_gguf_on()) {   // INK_E2_GGUF=1 (the lever switch); unset: the parent path (no E2 here)
            if (ls_active || ep2_active) {
                e2_release("E2 needs one GPU (this load is multi-GPU)");
            } else {
                e2_mf_store.bind(&mf);
                e2_store = &e2_mf_store;
                {   // ink/one-rps: the repack set now (the rule of step 3 below: the GGUF header of a layer's first entry), so that
                    // the cold order, the arena and the slabs take the SF4 sizes; then E2 reads the repacked bodies from memory
                    const auto& e2_fdir = mf.expert_directory();   // ink/one-rps
                    const int e2_nt = (int)e2_fdir.size(), e2_ne = std::max(1, (int)man.c.n_experts);   // ink/one-rps
                    const int e2_D = man.c.hidden, e2_F = man.c.inter;   // ink/one-rps
                    const size_t e2_sf4_dn = 16u + (size_t)(2 * e2_F) * (e2_D / 2) + (size_t)(2 * e2_F) * (e2_D / 16);   // ink/one-rps
                    const size_t e2_sf4_body = e2_sf4_dn + (size_t)e2_D * (e2_F / 2) + (size_t)e2_D * (e2_F / 16);   // ink/one-rps
                    std::vector<uint8_t> e2_need((size_t)e2_nt, 0), e2_hdr;   // ink/one-rps
                    bool e2_any = false;   // ink/one-rps
                    for (int di = 0; di < e2_nt; di += e2_ne) {   // ink/one-rps
                        if (e2_fdir[(size_t)di].gu_code_id != FMT_GGUF_RAW) continue;   // ink/one-rps
                        if (!mf.read_expert_body((size_t)di, e2_hdr, err)) return false;   // ink/one-rps
                        InkGgufExpertHeader e2_gh{};   // ink/one-rps
                        if (e2_hdr.size() < sizeof(e2_gh)) { err = "ink/one-rps: a GGUF expert body is shorter than its header"; return false; }
                        std::memcpy(&e2_gh, e2_hdr.data(), sizeof(e2_gh));   // ink/one-rps
                        if (ink_lbx_gpu_ok(e2_gh.gu_type) && ink_lbx_gpu_ok(e2_gh.dn_type)) continue;   // ink/one-rps; ink/lbx (off: ink_gguf_has_gpu_kernel)
                        for (int ee = 0; ee < e2_ne && (di + ee) < e2_nt; ++ee) e2_need[(size_t)(di + ee)] = 1;   // ink/one-rps
                        e2_any = true;   // ink/one-rps
                    }
                    if (e2_any) {   // ink/one-rps
                        e2_rp_store.bind(&e2_mf_store, e2_need, e2_sf4_body, e2_sf4_dn, (uint8_t)FMT_SF4);   // ink/one-rps
                        e2_store = &e2_rp_store;   // ink/one-rps
                    }
                }
                e2_arena_alloc();
            }
        }
        // 2. Read Section 1 trunk + DSpark & upload to GPU 0
        double t0 = now_s();
        std::vector<uint8_t> sec1;
        if (!mf.read_section1(sec1, err)) return false;
        trunk_bytes = sec1.size();
        if (ds_cut_want) {   // ink/df2r4 (INK_DF2_NO_DSPARK=1): the dspark.* tensors (the tail of section 1) do not go on the card
            unsigned long long ink_r4_lo = ~0ull, ink_r4_hi = 0, ink_r4_th = 0;
            for (const auto& kv : man.dspark) {
                ink_r4_lo = std::min<unsigned long long>(ink_r4_lo, (unsigned long long)kv.second.off);
                ink_r4_hi = std::max<unsigned long long>(ink_r4_hi, (unsigned long long)(kv.second.off + kv.second.bytes));
            }
            for (const auto& kv : man.trunk) ink_r4_th = std::max<unsigned long long>(ink_r4_th, (unsigned long long)(kv.second.off + kv.second.bytes));
            const char* ink_r4_why = "";
            const unsigned long long ink_r4_cut = ink_trace::df2r4_cut(!man.dspark.empty(), ink_r4_lo, ink_r4_hi, ink_r4_th, (unsigned long long)trunk_bytes, &ink_r4_why);
            ink_trace::df2r4_nods(ink_r4_cut, (unsigned long long)trunk_bytes, ink_r4_lo, ink_r4_hi, ink_r4_th, ink_r4_why);
            if (ink_r4_cut > 0) { trunk_bytes -= (size_t)ink_r4_cut; ds_cut = true; ds_cut_bytes = (size_t)ink_r4_cut; }
        }
        INK_CK(cudaMalloc(&d_trunk, std::max<size_t>(256, trunk_bytes)));
        if (trunk_bytes > 0) INK_CK(cudaMemcpy(d_trunk, sec1.data(), trunk_bytes, cudaMemcpyHostToDevice));
        double t_trunk = now_s() - t0;

        trunk_attn_fp16 = stage_trunk_attn_fp16[0];
        if (trunk_attn_fp16) {
            for (const auto& kv : man.trunk) {
                if (kv.second.fmt == FMT_BF16 && kv.first.find(".attn.") != std::string::npos) {
                    const size_t nw = (size_t)kv.second.rows() * kv.second.cols();
                    __nv_bfloat16* ptr = reinterpret_cast<__nv_bfloat16*>(d_trunk + kv.second.off);
                    k_ink_bf16_to_fp16<<<(nw + 255) / 256, 256>>>(ptr, reinterpret_cast<__half*>(ptr), nw);
                }
            }
            INK_CK(cudaDeviceSynchronize());
        }

        if (ink_trace::dq8()) {   // ink/dq8 (class B): the dense BF16 matrices of the layers as Q8_ROW rows, in place
            const auto dq = ink_dq8::convert_trunk(d_trunk, man.trunk, sm_cc, trunk_attn_fp16, ls_active, (int)FMT_BF16, (int)FMT_Q8ROW,
                                                   kInkQDim, (size_t)kInkDsparkInter * kInkHidden, ink_trace::dq8_mode());
            ink_trace::dq8_done(dq.n, dq.bf16_mb, dq.q8_mb, dq.skipped, dq.why, ink_trace::dq8_mode(), dq.kept_kind);
        }
        if (ink_trace::ctrl16()) {   // ink/ctrl16 (class B): controller weights F32 -> FP16 in place, 0 extra persistent VRAM
            ctrl16_res = ink_ctrl16::convert_trunk(d_trunk, man.trunk, ls_active, (int)FMT_F32);
            ctrl_fp16 = (ctrl16_res.ok && ctrl16_res.n > 0);
        }
        // 3. Prepare all 3072 experts (native SF4/MX8/S_K/GGUF_RAW, auto-repacking exotic GGUF quants -> SF4 in parallel!)
        double t1 = now_s();
        const auto& dir = mf.expert_directory();
        const int n_total = (int)dir.size();
        const int D = man.c.hidden, F = man.c.inter;
        const size_t sf4_dn_off_const = 16u + (size_t)(2 * F) * (D / 2) + (size_t)(2 * F) * (D / 16);
        const size_t sf4_body_const   = sf4_dn_off_const + (size_t)D * (F / 2) + (size_t)D * (F / 16);

        // Estimate expert bytes & check which GGUF_RAW experts need SF4 repack (exotic 1-2 bit quants)
        std::vector<uint8_t> need_sf4_repack(n_total, 0);
        std::vector<size_t> eff_bytes(n_total, 0);
        for (int di = 0; di < n_total; ++di) {
            const auto& e = dir[di];
            if (e.gu_code_id == FMT_GGUF_RAW) {
                std::vector<uint8_t> tmp;
                if (di % man.c.n_experts == 0) {
                    if (!mf.read_expert_body(di, tmp, err)) return false;
                    InkGgufExpertHeader gh{};
                    std::memcpy(&gh, tmp.data(), sizeof(gh));
                    const bool gpu_ok = ink_lbx_gpu_ok(gh.gu_type) && ink_lbx_gpu_ok(gh.dn_type);   // ink/lbx (off: ink_gguf_has_gpu_kernel)
                    if (gpu_ok && ink_trace::lbx()) ink_trace::lbx_layer(gh.gu_type, gh.dn_type);   // ink/lbx: for the RUN records
                    for (int ee = 0; ee < man.c.n_experts && (di + ee) < n_total; ++ee) {
                        need_sf4_repack[di + ee] = gpu_ok ? 0 : 1;
                    }
                }
            }
            eff_bytes[di] = need_sf4_repack[di] ? sf4_body_const : (size_t)e.body_bytes;
        }
        if (ink_trace::lbx()) {   // ink/lbx: one RUN record a new type that stays native, and the count of repacked layers
            int lbx_rep = 0;
            const int lbx_ne = std::max(1, (int)man.c.n_experts);
            for (int di = 0; di < n_total; di += lbx_ne) lbx_rep += need_sf4_repack[di] ? 1 : 0;
            ink_trace::lbx_run(n_total / lbx_ne, lbx_rep);
        }

        if (hybrid.e2_arena && std::find(need_sf4_repack.begin(), need_sf4_repack.end(), (uint8_t)1) != need_sf4_repack.end() &&
            !(e2_store == &e2_rp_store && e2_rp_store.same_need(need_sf4_repack)))   // ink/one-es2; ink/one-rps: the repacked store answers them
            e2_release("experts of a quant with no card kernel are repacked to SF4 at load (the E2 layout reads the file bodies)");
        // If Layer-Split is active, partition 24 physical layers across stages & upload compact per-stage trunks!
        if (ls_active) {
            std::vector<size_t> layer_exp_b(man.c.n_phys, 0);
            for (int il = 0; il < man.c.n_phys; ++il) {
                for (int r = 0; r < man.c.n_experts; ++r) layer_exp_b[il] += eff_bytes[(size_t)il * man.c.n_experts + r];
            }
            // Refresh free VRAM on GPU0 after trunk upload
            INK_CK(ink_cuda_mem_info(&gpu_vf[0], &gpu_vt[0], stage_gpu[0]));

            std::vector<int> counts;
            if (!layer_split_spec.empty() && layer_split_spec != "auto") {
                size_t ppos = 0;
                while (ppos < layer_split_spec.size()) {
                    size_t comma = layer_split_spec.find(',', ppos);
                    std::string tok = (comma == std::string::npos) ? layer_split_spec.substr(ppos) : layer_split_spec.substr(ppos, comma - ppos);
                    int v = std::atoi(tok.c_str());
                    if (v > 0) counts.push_back(v);
                    if (comma == std::string::npos) break;
                    ppos = comma + 1;
                }
            }
            if ((int)counts.size() == n_stages) {
                int sum = 0;
                for (int v : counts) sum += v;
                if (sum != man.c.n_phys) {
                    // Scale proportionally to n_phys
                    int acc = 0;
                    for (int s = 0; s < n_stages - 1; ++s) {
                        counts[s] = std::max(1, (int)std::lround((double)counts[s] * man.c.n_phys / std::max(1, sum)));
                        acc += counts[s];
                    }
                    counts[n_stages - 1] = std::max(1, man.c.n_phys - acc);
                }
            } else {
                // Automatic VRAM-weighted partition (ensuring peer stages s > 0 fit 100% in VRAM!)
                counts.assign(n_stages, 0);
                std::vector<double> usable(n_stages, 0.0);
                double tot_u = 0.0;
                for (int s = 0; s < n_stages; ++s) {
                    const size_t wf = wddm_safety_floor(gpu_vt[s]);
                    const size_t stage_oh = wf + ((s == 0) ? std::max(extra_reserve_bytes, ink_one_rows::mib_bytes("pair.reserve.ls_stage0_mib")) : ink_one_rows::mib_bytes("pair.reserve.ls_peer_stage_mib"));
                    usable[s] = (gpu_vf[s] > stage_oh) ? (double)(gpu_vf[s] - stage_oh) : 0.0;
                    tot_u += usable[s];
                }
                if (tot_u <= 1.0) {
                    const int base = man.c.n_phys / n_stages;
                    for (int s = 0; s < n_stages; ++s) counts[s] = base;
                    counts[0] += man.c.n_phys - base * n_stages;
                } else {
                    int rem = man.c.n_phys;
                    for (int s = n_stages - 1; s >= 1; --s) {
                        int want = std::max(1, (int)std::lround((double)man.c.n_phys * (usable[s] / tot_u)));
                        want = std::min(want, rem - s);
                        // Clamp stage s > 0 to layers that fit 100% in stage_gpu[s] VRAM (leaving stage 0 to handle any hybrid overflow!)
                        size_t acc_b = 0;
                        int fit = 0;
                        const size_t max_b = (size_t)usable[s];
                        const size_t pad_b = ink_one_rows::mib_bytes("pair.reserve.ls_layer_pad_mib");
                        for (int k = 0; k < want; ++k) {
                            const int il = rem - 1 - k;
                            if (acc_b + layer_exp_b[il] + pad_b <= max_b) {
                                acc_b += layer_exp_b[il] + pad_b;
                                ++fit;
                            } else break;
                        }
                        counts[s] = fit;
                        rem -= fit;
                    }
                    counts[0] = rem;
                }
            }
            // Drop any empty peer stages if a secondary GPU had zero usable VRAM
            std::vector<int> active_stages;
            std::vector<int> active_counts;
            for (int s = 0; s < n_stages; ++s) {
                if (s == 0 || counts[s] > 0) {
                    active_stages.push_back(stage_gpu[s]);
                    active_counts.push_back(counts[s]);
                }
            }
            if (active_stages.size() < 2) {
                ls_active = false;
                n_stages = 1;
                for (int il = 0; il < 24; ++il) layer_owner[il] = 0;
            } else {
                n_stages = (int)active_stages.size();
                int cur_l = 0;
                for (int s = 0; s < n_stages; ++s) {
                    stage_gpu[s] = active_stages[s];
                    cudaDeviceProp sp{};
                    INK_CK(cudaGetDeviceProperties(&sp, stage_gpu[s]));
                    stage_cc[s] = sp.major * 10 + sp.minor;
                    stage_trunk_attn_fp16[s] = (stage_cc[s] >= 70 && stage_cc[s] < 80);
                    stage_l0[s] = cur_l;
                    stage_l1[s] = cur_l + active_counts[s];
                    for (int il = stage_l0[s]; il < stage_l1[s]; ++il) layer_owner[il] = s;
                    cur_l = stage_l1[s];
                }
                // Pack ONLY stage-owned trunk tensors onto each peer GPU s > 0 (saves ~1.5-2 GiB per peer GPU!)
                for (int s = 1; s < n_stages; ++s) {
                    stage_trunk_off[s].clear();
                    std::vector<std::pair<std::string, TensorInfo>> owned;
                    size_t pack_bytes = 0;
                    for (const auto& kv : man.trunk) {
                        const std::string& nm = kv.first;
                        bool own = false;
                        for (int il = stage_l0[s]; il < stage_l1[s]; ++il) {
                            const std::string lp = "model.llm.layers." + std::to_string(il) + ".";
                            if (nm.rfind(lp, 0) == 0 ||
                                nm == ("model.llm.attn_res.mlp_queries." + std::to_string(il)) ||
                                (il > 0 && nm == ("model.llm.attn_res.attn_queries." + std::to_string(il - 1)))) {
                                own = true;
                                break;
                            }
                        }
                        if (own) {
                            pack_bytes = (pack_bytes + 255ull) & ~255ull;
                            stage_trunk_off[s][nm] = pack_bytes;
                            owned.push_back({nm, kv.second});
                            pack_bytes += kv.second.bytes;
                        }
                    }
                    std::vector<uint8_t> hpack(std::max<size_t>(256, pack_bytes), 0);
                    for (const auto& item : owned) {
                        const size_t dst_o = stage_trunk_off[s][item.first];
                        if (item.second.off + item.second.bytes <= sec1.size()) {
                            std::memcpy(hpack.data() + dst_o, sec1.data() + item.second.off, item.second.bytes);
                        }
                    }
                    INK_CK(cudaSetDevice(stage_gpu[s]));
                    INK_CK(cudaMalloc(&stage_d_trunk[s], hpack.size()));
                    INK_CK(cudaMemcpy(stage_d_trunk[s], hpack.data(), hpack.size(), cudaMemcpyHostToDevice));
                    if (stage_trunk_attn_fp16[s]) {
                        for (const auto& item : owned) {
                            if (item.second.fmt == FMT_BF16 && item.first.find(".attn.") != std::string::npos) {
                                const size_t nw = (size_t)item.second.rows() * item.second.cols();
                                __nv_bfloat16* ptr = reinterpret_cast<__nv_bfloat16*>(stage_d_trunk[s] + stage_trunk_off[s][item.first]);
                                k_ink_bf16_to_fp16<<<(nw + 255) / 256, 256>>>(ptr, reinterpret_cast<__half*>(ptr), nw);
                            }
                        }
                        INK_CK(cudaDeviceSynchronize());
                    }
                }
                INK_CK(cudaSetDevice(primary_gpu));
            }
        }
        sec1.clear();
        sec1.shrink_to_fit();

        // Determine per-expert target tier: 0=stage/GPU0 VRAM, 1=GPU1 (ep2), 2=Host RAM hybrid, 3=SSD-only (.strata)
        size_t vf0 = 0, vt0 = 0, vf1 = 0, vt1 = 0;
        INK_CK(ink_cuda_mem_info(&vf0, &vt0, primary_gpu));
        const size_t wddm_floor0 = wddm_safety_floor(vt0);
        const size_t base_res0 = static_cast<size_t>(one_reserve_or_snap(static_cast<double>(ink_one_rows::load_base_reserve_bytes(vt0, wddm_floor0))));
        const size_t res0 = std::max(base_res0, extra_reserve_bytes + wddm_floor0);
        const size_t bud0 = (vf0 > res0) ? (vf0 - res0) : 0;
        size_t bud1 = 0;
        if (ep2_active) {
            INK_CK(cudaSetDevice(peer_gpu));
            INK_CK(ink_cuda_mem_info(&vf1, &vt1, peer_gpu));
            const size_t res1 = std::max(ink_one_rows::mib_bytes("pair.reserve.ep2_peer_mib"), wddm_safety_floor(vt1));
            bud1 = (vf1 > res1) ? (vf1 - res1) : 0;
            INK_CK(cudaSetDevice(primary_gpu));
        }

        // Build 3x loop-weighted load order
        const auto& vorder = mf.vram_load_order;
        std::vector<uint16_t> order;
        if ((int)vorder.size() == n_total) {
            order = vorder;
        } else {
            order.reserve(n_total);
            for (int il = man.c.core_start; il < man.c.core_end; ++il)
                for (int r = 0; r < man.c.n_experts; ++r) order.push_back((uint16_t)(il * man.c.n_experts + r));
            for (int il = 0; il < man.c.core_start; ++il)
                for (int r = 0; r < man.c.n_experts; ++r) order.push_back((uint16_t)(il * man.c.n_experts + r));
            for (int il = man.c.core_end; il < man.c.n_phys; ++il)
                for (int r = 0; r < man.c.n_experts; ++r) order.push_back((uint16_t)(il * man.c.n_experts + r));
        }

        float eff_split = ep_split;
        if (ep2_active && std::fabs(ep_split_in - 0.5f) < 1e-3f && vf1 > vf0 + (512ull << 20)) {
            const double ratio = (double)vf1 / std::max(1.0, (double)vf0 + (double)vf1);
            eff_split = (float)std::max(0.50, std::min(0.625, ratio));
        }
        std::vector<uint8_t> target_tier(n_total, 2);
        size_t u0 = 0, u1 = 0, uh = 0, max_exp_b = 0;
        size_t stage_u[kMaxStages] = {};
        size_t stage_bud[kMaxStages] = {};
        const size_t user_vram_cap = (vram_experts_gb >= 0.0)
            ? static_cast<size_t>(vram_experts_gb * 1073741824.0)
            : static_cast<size_t>(-1);
        size_t max_body_all = 0;
        for (int di = 0; di < n_total; ++di) max_body_all = std::max<size_t>(max_body_all, eff_bytes[di]);
        const size_t pf_bytes = 2 * one_stage::pf_slot_bytes(max_body_all, InkHybridEngine::pf_policy());
        const size_t hyb_post_res = std::max(res0, static_cast<size_t>(one_reserve_or_snap(static_cast<double>(ink_one_rows::mib_bytes("pair.reserve.ep2_hyb_post_mib")))));
        const size_t hyb_slack = ink_one_rows::mib_bytes("pair.reserve.hyb_slack_mib");
        const size_t hyb_bud0 = (vf0 > hyb_post_res + pf_bytes + hyb_slack) ? (vf0 - hyb_post_res - pf_bytes - hyb_slack) : 0;

        n_vram_experts = 0; n_peer_experts = 0; n_host_experts = 0;
        for (int s = 0; s < kMaxStages; ++s) { stage_sec4_bytes[s] = 0; stage_n_experts[s] = 0; }

        if (ls_active) {
            for (int s = 0; s < n_stages; ++s) {
                size_t sf = 0, st = 0;
                INK_CK(ink_cuda_mem_info(&sf, &st, stage_gpu[s]));
                const size_t sres = (s == 0) ? res0 : std::max<size_t>(ink_one_rows::mib_bytes("pair.reserve.ls_peer_floor_mib"), wddm_safety_floor(st) + ink_one_rows::mib_bytes("pair.reserve.ls_peer_extra_mib"));
                stage_bud[s] = (sf > sres) ? (sf - sres) : 0;
                if (user_vram_cap < stage_bud[s]) stage_bud[s] = user_vram_cap;
            }
            for (uint16_t di : order) {
                const int il = (int)di / man.c.n_experts;
                const int s = layer_owner[il];
                const size_t eb = eff_bytes[di];
                if (stage_u[s] + eb <= stage_bud[s]) {
                    target_tier[di] = 0;
                    stage_u[s] += eb;
                    stage_n_experts[s]++;
                    if (s == 0) ++n_vram_experts; else ++n_peer_experts;
                } else {
                    // Preserve lossless native FMT_GGUF_RAW blocks in host RAM (zero SF4 quality loss & zero repack startup delay!)
                    const size_t hb = (eff_bytes[di] + 63ull) & ~63ull;
                    target_tier[di] = 2; uh += hb; ++n_host_experts;
                    max_exp_b = std::max(max_exp_b, eff_bytes[di]);
                }
            }
            u0 = stage_u[0];
        } else {
            const int n_peer_per_layer = ep2_active ? std::max(1, std::min(man.c.n_experts - 1, (int)std::lround(man.c.n_experts * eff_split))) : 0;
            auto want_peer = [&](int exp_id) -> bool {
                if (!ep2_active) return false;
                if (n_peer_per_layer == man.c.n_experts / 2) return (exp_id & 1) == 1;
                return ((exp_id * n_peer_per_layer) % man.c.n_experts) < n_peer_per_layer;
            };
            size_t need0_ideal = 0, need1_ideal = 0;
            for (int di = 0; di < n_total; ++di) {
                if (want_peer(dir[di].expert_id)) need1_ideal += eff_bytes[di];
                else                              need0_ideal += eff_bytes[di];
            }
            const bool all_fit_gpu = !ssd_experts && (need0_ideal <= std::min(bud0, user_vram_cap) && need1_ideal <= std::min(bud1, user_vram_cap));
            const size_t cap0 = std::min(all_fit_gpu ? bud0 : hyb_bud0, user_vram_cap);
            if (user_vram_cap < bud1) bud1 = user_vram_cap;

            for (uint16_t di : order) {
                const size_t eb = eff_bytes[di];
                const bool pref_p = want_peer(dir[di].expert_id);
                if (pref_p && u1 + eb <= bud1) {
                    target_tier[di] = 1; u1 += eb; ++n_peer_experts;
                } else if (!pref_p && u0 + eb <= cap0) {
                    target_tier[di] = 0; u0 += eb; ++n_vram_experts;
                } else if (ep2_active && u1 + eb <= bud1) {
                    target_tier[di] = 1; u1 += eb; ++n_peer_experts;
                } else if (u0 + eb <= cap0) {
                    target_tier[di] = 0; u0 += eb; ++n_vram_experts;
                } else {
                    // Preserve lossless native FMT_GGUF_RAW blocks in host RAM (evaluated via strata::quant SIMD & GPU DP4A staging!)
                    const size_t hb = (eff_bytes[di] + 63ull) & ~63ull;
                    target_tier[di] = 2; uh += hb; ++n_host_experts;
                    max_exp_b = std::max(max_exp_b, eff_bytes[di]);
                }
            }
            if (ep2_active && n_host_experts > 0) {
                const int E = man.c.n_experts;
                for (int il = 0; il < man.c.n_phys; ++il) {
                    bool has1 = false, has2 = false;
                    for (int r = 0; r < E; ++r) {
                        const uint8_t t = target_tier[il * E + r];
                        if (t == 1) has1 = true;
                        else if (t == 2) has2 = true;
                    }
                    if (has1 && has2) {
                        for (int r = 0; r < E; ++r) {
                            const int di = il * E + r;
                            if (target_tier[di] == 1) {
                                u1 -= eff_bytes[di]; --n_peer_experts;
                                const size_t hb = (eff_bytes[di] + 63ull) & ~63ull;
                                target_tier[di] = 2; uh += hb; ++n_host_experts;
                                max_exp_b = std::max(max_exp_b, eff_bytes[di]);
                            }
                        }
                    }
                }
            }
        }

        // ---- ink/one-es2: the E2 layout replaces the all-card load only (the rule of load()); else the arena goes and E2 is off
        std::vector<InkExpertDev> h_exp0(n_total), h_exp1(n_total);   // ink/one-es2: moved up from the shipped load (one line)
        // ink/one-es3: the tiered start (INK_E2_TIERED=1): experts beyond the card start off it as tier 1 (a pinned, mapped arena)
        const bool e2_tiered = hybrid.e2_arena && n_host_experts > 0 && hybrid.e2_arena_dev != nullptr && ink_core::e2_tiered_on();
        if (hybrid.e2_arena && !((n_host_experts == 0 || e2_tiered) && n_peer_experts == 0 && !ls_active && !ep2_active && !ssd_experts))
            e2_release("the experts do not all fit the card at load (the shipped tiered load runs)");
        if (hybrid.e2_arena) {
            auto e2_mark = [](InkLayerMoeInfo& mi, uint8_t gu_code, uint8_t dn_code) {   // = the shipped mark_info (below)
                if (gu_code == FMT_SF4)           mi.has_sf4  = true;
                else if (gu_code == FMT_MX8)      mi.has_mx8  = true;
                else if (gu_code == FMT_GGUF_RAW) mi.has_gguf = true;
                else {
                    mi.has_sk = true;
                    if (gu_code < 32) mi.sk_gu_mask |= (1u << gu_code);
                }
                if (dn_code != FMT_SF4 && dn_code != FMT_MX8 && dn_code != FMT_GGUF_RAW && dn_code < 32) {
                    mi.has_sk = true;
                    mi.sk_dn_mask |= (1u << dn_code);
                }
            };
            INK_CK(cudaSetDevice(primary_gpu));
            layer_has_host.assign(static_cast<size_t>(man.c.n_phys), 0);
            layer_has_peer.assign(static_cast<size_t>(man.c.n_phys), 0);
            for (int il = 0; il < 24; ++il) {
                moe_info[il] = {}; moe_info_peer[il] = {};
            }
            const auto& e2_dir = e2_store->dir();   // ink/one-rps: = dir with no repack; the SF4 entry of a repacked expert
            for (int di = 0; di < n_total; ++di) {   // the shipped per-layer descriptor of an expert with no repack
                const auto& e = e2_dir[di];   // ink/one-rps
                const int il = di / man.c.n_experts;
                const int key = il * man.c.n_experts + e.expert_id;
                InkExpertDev d0{}, d1{};
                d0.dn_off = d1.dn_off = e.dn_offset;
                d0.gu_code = d1.gu_code = e.gu_code_id;
                d0.dn_code = d1.dn_code = e.dn_code_id;
                d0.tier = 0; d1.tier = 3;
                h_exp0[key] = d0;
                h_exp1[key] = d1;
                e2_mark(moe_info[il], e.gu_code_id, e.dn_code_id);
            }
            sec4_bytes = u0;   // the shipped one block: E2's VRAM measure is against it (e2_overhead_b)
            if (e2_store == &e2_rp_store) {   // ink/one-rps: the shipped repack function and thread rule; the layout reads from memory
                const double e2_rp_t0 = now_s();   // ink/one-rps
                const unsigned e2_rp_thr = std::max(1u, std::min<unsigned>(16u, std::thread::hardware_concurrency()));   // ink/one-rps
                if (!e2_rp_store.prepare(man.c.n_experts, e2_rp_thr,
                        [&](const uint8_t* raw, const ink_core::ExpertEntry& fe, std::vector<uint8_t>& out, uint32_t& out_dn, std::string& lerr) {
                            return repack_gguf_raw_body_to_sf4(raw, fe.dn_offset, D, F, dequant_row, row_bytes, out, out_dn, lerr);   // ink/one-rps
                        }, err)) return false;   // ink/one-rps
                std::fprintf(stderr, "[ink-e2] repacked store: %d experts repacked to SF4 in memory (%.2f GiB, %.2f s); the E2 layout reads them\n",
                             e2_rp_store.n_repacked(), (double)e2_rp_store.bytes_in_memory() / 1073741824.0, now_s() - e2_rp_t0);   // ink/one-rps
            }
            if (!e2_load_layout(h_exp0, cpu_threads, err, e2_tiered ? std::min(bud0, user_vram_cap) : static_cast<size_t>(-1))) return false;
            if (e2_loaded) {   // ink/one-es3: a tiered start with no fit released E2 (the shipped tiered load runs)
            stage_d_sec4[0] = d_sec4;
            stage_sec4_bytes[0] = sec4_bytes;
            std::fprintf(stderr, "[ink-e2] E2 on %s experts (the expert store)\n", e2_store ? e2_store->format_name() : "?");
            }
        }
        e2_rp_store.release();   // ink/one-rps: the bodies are on the card and in the arena now (or the shipped load reads the file)
        e2_store = nullptr;   // the store is local to this load
        if (!e2_loaded) {   // ink/one-es2: the shipped tiered load (text unchanged below, but the moved h_exp0 line)
        // #6617: Allocate ping-pong prefill staging buffers BEFORE d_sec4 and host pinned arena!
        INK_CK(cudaSetDevice(primary_gpu));
        if (n_host_experts > 0) {
            hybrid.start_workers(cpu_threads);
            if (!hybrid.pf_open(max_exp_b)) {
                err = "not enough free VRAM for the 2x prefill staging buffers required by host experts; close other GPU apps or use a smaller quant";
                return false;
            }
        }
        sec4_bytes = u0;
        INK_CK(cudaMalloc(&d_sec4, std::max<size_t>(256, sec4_bytes)));
        stage_d_sec4[0] = d_sec4;
        stage_sec4_bytes[0] = sec4_bytes;
        if (ls_active) {
            for (int s = 1; s < n_stages; ++s) {
                INK_CK(cudaSetDevice(stage_gpu[s]));
                stage_sec4_bytes[s] = stage_u[s];
                INK_CK(cudaMalloc(&stage_d_sec4[s], std::max<size_t>(256, stage_sec4_bytes[s])));
            }
            INK_CK(cudaSetDevice(primary_gpu));
        } else if (ep2_active && u1 > 0) {
            INK_CK(cudaSetDevice(peer_gpu));
            sec4_peer_bytes = u1;
            INK_CK(cudaMalloc(&d_sec4_peer, std::max<size_t>(256, sec4_peer_bytes)));
            INK_CK(cudaSetDevice(primary_gpu));
        }
        uint8_t* h_arena_base = nullptr;
        if (uh > 0) {
            const size_t ram_cap = strata::one::one_store_ram_cap(safe_host_ram_cap(ram_experts_gb, ssd_experts), ssd_experts || ram_experts_gb == 0.0,
                                                                  ink_ram_available_bytes() == 0 ? -1.0 : (double) ink_ram_available_bytes() / 1073741824.0);   // one/foldrest-E3
            if (ram_cap < uh && !is_strata_fmt) {
                std::fprintf(stderr, "[InkCUDA] Note: GGUF/HF host spill %.2f GiB exceeds soft RAM cap %.2f GiB (allocating pageable host arena)\n",
                             (double)uh / 1073741824.0, (double)ram_cap / 1073741824.0);
            }
            h_arena_base = hybrid.alloc_host_arena(uh);
            if (!h_arena_base) { err = "cannot allocate host expert arena"; return false; }
            hybrid.host_meta.assign((size_t)man.c.n_phys * man.c.n_experts, {});
            hybrid.orig_host_off.assign((size_t)man.c.n_phys * man.c.n_experts, 0);
        }

        // Precompute exact destination offsets so we can upload/repack in parallel chunks!
        std::vector<size_t> dst_off(n_total, 0);
        {
            size_t c0 = 0, c1 = 0, ch = 0;
            size_t cs[kMaxStages] = {};
            for (int di = 0; di < n_total; ++di) {
                if (ls_active && target_tier[di] == 0) {
                    const int s = layer_owner[di / man.c.n_experts];
                    dst_off[di] = cs[s];
                    cs[s] += eff_bytes[di];
                } else if (target_tier[di] == 0) { dst_off[di] = c0; c0 += eff_bytes[di]; }
                else if (target_tier[di] == 1)   { dst_off[di] = c1; c1 += eff_bytes[di]; }
                else                             { dst_off[di] = ch; ch += (eff_bytes[di] + 63ull) & ~63ull; }
            }
        }

        layer_has_host.assign(static_cast<size_t>(man.c.n_phys), 0);
        layer_has_peer.assign(static_cast<size_t>(man.c.n_phys), 0);
        for (int il = 0; il < 24; ++il) {
            moe_info[il] = {}; moe_info_peer[il] = {};
        }

        // Process layer-by-layer: sequential file read, then multi-threaded CPU repack for any exotic GGUF->SF4 experts!
        for (int il = 0; il < man.c.n_phys; ++il) {
            const int E = man.c.n_experts;
            std::vector<std::vector<uint8_t>> layer_bodies(E);
            std::vector<uint32_t> layer_dn_off(E, 0);
            std::vector<uint8_t> layer_gu_code(E, 0), layer_dn_code(E, 0);
            bool any_repack = false;
            for (int r = 0; r < E; ++r) {
                const int di = il * E + r;
                if (need_sf4_repack[di]) any_repack = true;
            }
            if (any_repack) {
                std::vector<std::vector<uint8_t>> raw_bodies(E);
                for (int r = 0; r < E; ++r) {
                    const int di = il * E + r;
                    if (!mf.read_expert_body(di, raw_bodies[r], err)) return false;
                }
                std::atomic<int> next_r{0};
                std::atomic<bool> par_ok{true};
                std::mutex err_mu;
                std::string par_err;
                const unsigned n_thr = std::max(1u, std::min<unsigned>(16u, std::thread::hardware_concurrency()));
                std::vector<std::thread> workers;
                workers.reserve(n_thr);
                for (unsigned t = 0; t < n_thr; ++t) {
                    workers.emplace_back([&]() {
                        while (true) {
                            const int r = next_r.fetch_add(1);
                            if (r >= E || !par_ok.load(std::memory_order_relaxed)) break;
                            const int di = il * E + r;
                            const auto& e = dir[di];
                            if (need_sf4_repack[di]) {
                                uint32_t new_dn = 0;
                                std::string lerr;
                                if (!repack_gguf_raw_body_to_sf4(raw_bodies[r].data(), e.dn_offset, D, F, dequant_row, row_bytes, layer_bodies[r], new_dn, lerr)) {
                                    std::lock_guard<std::mutex> lk(err_mu);
                                    par_ok.store(false);
                                    if (par_err.empty()) par_err = lerr;
                                    break;
                                }
                                raw_bodies[r].clear();
                                raw_bodies[r].shrink_to_fit();
                                layer_dn_off[r] = new_dn;
                                layer_gu_code[r] = FMT_SF4;
                                layer_dn_code[r] = FMT_SF4;
                            } else {
                                layer_bodies[r] = std::move(raw_bodies[r]);
                                layer_dn_off[r] = e.dn_offset;
                                layer_gu_code[r] = e.gu_code_id;
                                layer_dn_code[r] = e.dn_code_id;
                            }
                        }
                    });
                }
                for (auto& w : workers) w.join();
                if (!par_ok.load()) { err = par_err; return false; }
            } else {
                for (int r = 0; r < E; ++r) {
                    const int di = il * E + r;
                    const auto& e = dir[di];
                    if (!mf.read_expert_body(di, layer_bodies[r], err)) return false;
                    layer_dn_off[r] = e.dn_offset;
                    layer_gu_code[r] = e.gu_code_id;
                    layer_dn_code[r] = e.dn_code_id;
                }
            }

            // Upload layer's experts to owning GPU stage / EP2 / Host hybrid (updating PR#6593 sk_gu_mask / sk_dn_mask!)
            auto mark_info = [](InkLayerMoeInfo& mi, uint8_t gu_code, uint8_t dn_code) {
                if (gu_code == FMT_SF4)           mi.has_sf4  = true;
                else if (gu_code == FMT_MX8)      mi.has_mx8  = true;
                else if (gu_code == FMT_GGUF_RAW) mi.has_gguf = true;
                else {
                    mi.has_sk = true;
                    if (gu_code < 32) mi.sk_gu_mask |= (1u << gu_code);
                }
                if (dn_code != FMT_SF4 && dn_code != FMT_MX8 && dn_code != FMT_GGUF_RAW && dn_code < 32) {
                    mi.has_sk = true;
                    mi.sk_dn_mask |= (1u << dn_code);
                }
            };
            const int own_s = ls_active ? layer_owner[il] : 0;
            const int own_gpu = ls_active ? stage_gpu[own_s] : primary_gpu;
            uint8_t* own_sec4 = ls_active ? stage_d_sec4[own_s] : d_sec4;
            for (int r = 0; r < E; ++r) {
                const int di = il * E + r;
                const auto& e = dir[di];
                const int key = il * E + e.expert_id;
                const auto& body = layer_bodies[r];
                InkExpertDev d0{}, d1{};
                d0.dn_off = d1.dn_off = layer_dn_off[r];
                d0.gu_code = d1.gu_code = layer_gu_code[r];
                d0.dn_code = d1.dn_code = layer_dn_code[r];
                if (target_tier[di] == 0) {
                    INK_CK(cudaSetDevice(own_gpu));
                    INK_CK(cudaMemcpy(own_sec4 + dst_off[di], body.data(), body.size(), cudaMemcpyHostToDevice));
                    d0.body_off = dst_off[di]; d0.tier = 0;
                    d1.body_off = 0;           d1.tier = 3;
                    mark_info(moe_info[il], layer_gu_code[r], layer_dn_code[r]);
                } else if (target_tier[di] == 1) {
                    INK_CK(cudaSetDevice(peer_gpu));
                    INK_CK(cudaMemcpy(d_sec4_peer + dst_off[di], body.data(), body.size(), cudaMemcpyHostToDevice));
                    d0.body_off = 0;           d0.tier = 3;
                    d1.body_off = dst_off[di]; d1.tier = 0;
                    layer_has_peer[il] = true;
                    mark_info(moe_info_peer[il], layer_gu_code[r], layer_dn_code[r]);
                } else {
                    uint8_t* hdst = h_arena_base + dst_off[di];
                    std::memcpy(hdst, body.data(), body.size());
                    hybrid.host_meta[key].body       = hdst;
                    hybrid.host_meta[key].body_bytes = (uint32_t)body.size();
                    hybrid.host_meta[key].dn_off     = layer_dn_off[r];
                    hybrid.host_meta[key].gu_code    = layer_gu_code[r];
                    hybrid.host_meta[key].dn_code    = layer_dn_code[r];
                    hybrid.orig_host_off[key]        = dst_off[di];
                    d0.body_off = dst_off[di]; d0.tier = 2;
                    d1.body_off = 0;           d1.tier = 3;
                    layer_has_host[il] = true;
                    mark_info(moe_info[il], layer_gu_code[r], layer_dn_code[r]);
                }
                h_exp0[key] = d0;
                h_exp1[key] = d1;
            }
        }
        }   // ink/one-es2: end of the shipped tiered load
        INK_CK(cudaSetDevice(primary_gpu));
        if (n_host_experts > 0) {
            hybrid.start_workers(cpu_threads);
            size_t vf_now = 0, vt_now = 0;
            INK_CK(ink_cuda_mem_info(&vf_now, &vt_now, primary_gpu));
            const size_t avail = (vf_now > hyb_post_res) ? (vf_now - hyb_post_res) : 0;
            hybrid.alloc_staging(max_exp_b, avail);
        }
        double t_exp = now_s() - t1;

        for (int il = 0; il < man.c.n_phys; ++il) {
            const int own_gpu = ls_active ? stage_gpu[layer_owner[il]] : primary_gpu;
            INK_CK(cudaSetDevice(own_gpu));
            d_experts[il] = dalloc<InkExpertDev>(man.c.n_experts);
            INK_CK(cudaMemcpy(d_experts[il], h_exp0.data() + (size_t)il * man.c.n_experts,
                              (size_t)man.c.n_experts * sizeof(InkExpertDev), cudaMemcpyHostToDevice));
            if (ep2_active) {
                INK_CK(cudaSetDevice(peer_gpu));
                d_experts_peer[il] = dalloc<InkExpertDev>(man.c.n_experts);
                INK_CK(cudaMemcpy(d_experts_peer[il], h_exp1.data() + (size_t)il * man.c.n_experts,
                                  (size_t)man.c.n_experts * sizeof(InkExpertDev), cudaMemcpyHostToDevice));
            }
        }
        pxc_arm_standby();   // E8-WIN Fix 2 at load (no effect with the layer split or the peer card: the function returns first)
        INK_CK(cudaSetDevice(primary_gpu));

        // 4. Preprocess msg_queries[6..17] and static_sconv[0..23] (placed on each layer's owning stage GPU!)
        {
            const auto& ti_q  = man.get("model.llm.middle_cycle_cross_pass_queries");
            const auto& ti_kv = man.get("model.llm.middle_cycle_cross_pass_kv_queries");
            std::vector<float> h_q(24 * kInkHidden), h_kv(24 * kInkHidden);
            INK_CK(cudaMemcpy(h_q.data(), d_trunk + ti_q.off, h_q.size() * 4, cudaMemcpyDeviceToHost));
            INK_CK(cudaMemcpy(h_kv.data(), d_trunk + ti_kv.off, h_kv.size() * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < 12; ++i) {
                std::vector<float> mq(4 * kInkHidden);
                std::memcpy(mq.data() + 0 * kInkHidden, h_q.data()  + (2 * i)     * kInkHidden, kInkHidden * 4);
                std::memcpy(mq.data() + 1 * kInkHidden, h_kv.data() + (2 * i)     * kInkHidden, kInkHidden * 4);
                std::memcpy(mq.data() + 2 * kInkHidden, h_kv.data() + (2 * i + 1) * kInkHidden, kInkHidden * 4);
                std::memcpy(mq.data() + 3 * kInkHidden, h_q.data()  + (2 * i + 1) * kInkHidden, kInkHidden * 4);
                const int il = man.c.core_start + i;
                const int own_gpu = ls_active ? stage_gpu[layer_owner[il]] : primary_gpu;
                INK_CK(cudaSetDevice(own_gpu));
                d_msg_queries[i] = dalloc<float>(4 * kInkHidden);
                INK_CK(cudaMemcpy(d_msg_queries[i], mq.data(), mq.size() * 4, cudaMemcpyHostToDevice));
            }
            INK_CK(cudaSetDevice(primary_gpu));
        }
        for (int il = 0; il < man.c.n_phys; ++il) {
            const std::string p = "model.llm.layers." + std::to_string(il);
            const int own_s = ls_active ? layer_owner[il] : 0;
            const int own_gpu = ls_active ? stage_gpu[own_s] : primary_gpu;
            d_sconv_attn[il] = (float*)trunk_ptr_stage(own_s, p + ".attn_sconv.weight");
            d_sconv_mlp[il]  = (float*)trunk_ptr_stage(own_s, p + ".mlp_sconv.weight");
            if (man.c.is_swa[il]) {
                d_sconv_k[il] = (float*)trunk_ptr_stage(own_s, p + ".attn.k_sconv.weight");
                d_sconv_v[il] = (float*)trunk_ptr_stage(own_s, p + ".attn.v_sconv.weight");
            } else {
                auto flip_t = [&](const std::string& tname) -> float* {
                    std::vector<float> src(4 * kInkKVDim), dst(kInkKVDim * 4);
                    INK_CK(cudaSetDevice(primary_gpu));
                    INK_CK(cudaMemcpy(src.data(), d_trunk + man.get(tname).off, src.size() * 4, cudaMemcpyDeviceToHost));
                    for (int c = 0; c < kInkKVDim; ++c)
                        for (int l = 0; l < 4; ++l) dst[c * 4 + l] = src[(3 - l) * kInkKVDim + c];
                    INK_CK(cudaSetDevice(own_gpu));
                    float* dptr = dalloc<float>(dst.size());
                    INK_CK(cudaMemcpy(dptr, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice));
                    return dptr;
                };
                d_sconv_k[il] = flip_t(p + ".attn.k_sconv.static_w");
                d_sconv_v[il] = flip_t(p + ".attn.v_sconv.static_w");
            }
        }
        INK_CK(cudaSetDevice(primary_gpu));

        // 5. Optional unembed screening index
        const auto& ui = man.get("model.llm.unembed.weight");
        if (build_screen && (ui.fmt == FMT_BF16 || ui.fmt == FMT_S6_K)) {
            INK_CK(ink_cuda_mem_info(&vf0, &vt0, primary_gpu));
            if (vf0 > (2048ull << 20) + ds_cut_bytes) {   // ink/df2r4d: the test of the uncut trunk
                unembed_screen.V = man.c.vocab_unpadded;
                unembed_screen.q8  = dalloc<int8_t>((size_t)unembed_screen.V * kInkHidden);
                unembed_screen.sc  = dalloc<float>(unembed_screen.V);
                unembed_screen.eps = dalloc<float>(unembed_screen.V);
                if (ui.fmt == FMT_BF16) {
                    k_ink_build_unembed_screen_bf16<<<(unembed_screen.V + 7) / 8, 256>>>(
                        reinterpret_cast<const uint16_t*>(d_trunk + ui.off),
                        unembed_screen.q8, unembed_screen.sc, unembed_screen.eps, unembed_screen.V);
                } else {
                    k_ink_build_unembed_screen_s6k<<<(unembed_screen.V + 7) / 8, 256>>>(
                        d_trunk + ui.off,
                        unembed_screen.q8, unembed_screen.sc, unembed_screen.eps, unembed_screen.V);
                }
                INK_CK(cudaDeviceSynchronize());
                unembed_screen.ready = true;
            }
        }

        if (ls_active) {
            std::fprintf(stderr, "[InkCUDA] Loaded %s (%s, fmt=%s) [cuda-ls %d stages]: trunk=%.2f GB (%.2fs), experts=%zu+%zu GPU / %zu host (%.2fs, hyb=%d):",
                         path.c_str(), man.build.c_str(), mf.m.format.c_str(), n_stages, (double)trunk_bytes / 1e9, t_trunk,
                         n_vram_experts, n_peer_experts, n_host_experts, t_exp, (int)hybrid.active);
            for (int s = 0; s < n_stages; ++s) {
                std::fprintf(stderr, " GPU%d(L%d..%d,%zuexp)", stage_gpu[s], stage_l0[s], stage_l1[s] - 1, stage_n_experts[s]);
            }
            std::fprintf(stderr, "\n");
        } else {
            std::fprintf(stderr, "[InkCUDA] Loaded %s (%s, fmt=%s): trunk=%.2f GB (%.2fs), experts=%zu GPU%d + %zu GPU%d / %zu host (%.2fs, ep2=%d, p2p=%d, hyb=%d), sm120_tc=%d\n",
                         path.c_str(), man.build.c_str(), mf.m.format.c_str(), (double)trunk_bytes / 1e9, t_trunk,
                         n_vram_experts, primary_gpu, n_peer_experts, peer_gpu, n_host_experts, t_exp,
                         (int)ep2_active, (int)ep2_p2p, (int)hybrid.active, (int)sm120::available());
        }
        return true;
    }

    // ==== one/b1b: elastic pool adapter (UB-T1; FABLE-PLAN-2040 19.12 B1b). Region start. The pool body is core (one_vmm_pool.hpp); the model data and the
    // bookkeeping of reclaim and regrow are in ink_pool_adapter.hpp (host code, tested with the real core pool). This region holds the CUDA calls only.
    // Port of upstream 52954a6a0 (ink_runner.cuh load branch, elastic_arm, reclaim_experts_for_kv, regrow_experts_from_donated).
    // one/b1e: the K/V side (InkCudaRunner: kv_vmm_*, elastic_make_room, kv_vmm_trim_and_regrow_experts, the planner branch; d5026839f + 52954a6a0) is the caller of
    // reclaim_experts_for_kv and regrow_experts_from_donated; the exact lane (7d1ae1e5d, 52954a6a0) is in ink_hybrid.cuh (set_lane, exact_prepare_elastic). ----
    // The fault check of the switches. Every load path calls it at its start: a bad value exits 2 also when the pool is not built.
    void elastic_check_switch() { strata::ink::poolad::check_switch(); }
    // rc 1: the pool holds the experts (d_sec4 = its base). rc 0: the pool is off or cannot start (the parent load runs). rc -1: a read failed (err).
    template <class Rd, class Dir>
    int elastic_try_load(Rd& rd, const Dir& dir, uint64_t sec4_file_off, std::vector<InkExpertDev>& h_exp, int cpu_threads, std::string& err) {
        namespace pa = strata::ink::poolad;
        std::string why;
        uint64_t min_keep = 0;
        const int mode = pa::start_lazy(pool_slots, [] { return strata::core::vmm_available(); }, &min_keep);   // core rows: unset = parent, bad value = exit 2; no driver query when unset (SW2)
        if (mode == ONE_POOL_NO_SLOTS) {
            std::fprintf(stderr, "[one-place] STRATA_ONE_PLACE_POOL=elastic: the pool is for one slot (%d slots); the parent load runs\n", pool_slots);
            return 0;
        }
        if (mode == ONE_POOL_NO_VMM) {
            std::fprintf(stderr, "[one-place] STRATA_ONE_PLACE_POOL=elastic: the card has no virtual memory; the parent load runs\n");
            return 0;
        }
        if (mode != ONE_POOL_ELASTIC) return 0;
        elastic_exact_pref = pa::exact_lane_pref();   // one/b1e: a bad STRATA_INK_EXACT exits 2 here, with the pool on
        (void)pa::exact_graph_allowed();              // one/b1e: a bad STRATA_ONE_PLACE_EXACT_GRAPH / STRATA_INK_EXACT_GRAPH exits 2 here too
        const int NE = man.c.n_experts;
        const int n_total = (int)dir.size();
        std::vector<uint16_t> order;
        const auto& vorder = rd.vram_load_order();
        if ((int)vorder.size() == n_total) order = vorder;
        else order = pa::default_order(man.c.n_phys, NE, man.c.core_start, man.c.core_end);
        pa::Pack<PoolSlotT> pack;
        if (!pa::build_pack<PoolSlotT>(order, dir, NE, &pack, &why)) { err = "one/b1b: " + why; return -1; }
        elastic_sec4.heat().init(pa::heat_layout(man.c.n_phys, NE, man.c.core_start, man.c.core_end, man.c.num_passes, man.c.top_k), pack.key_order);
        strata::one::PoolConfig pcfg;
        pcfg.min_keep_bytes = min_keep;
        if (!elastic_sec4.init_vmm(pack.total_bytes, pack.total_bytes, pack.slots, pcfg)) {
            elastic_sec4.release();
            std::fprintf(stderr, "[one-place] STRATA_ONE_PLACE_POOL=elastic: the pool did not start; the parent load runs\n");
            return 0;
        }
        d_sec4 = elastic_sec4.base();
        sec4_bytes = (size_t)pack.total_bytes;
        elastic_src.assign((size_t)n_total, {});
        elastic_max_body = 0;
        for (int di = 0; di < n_total; ++di) {
            const auto& e = dir[(size_t)di];
            const int key = (di / NE) * NE + (int)e.expert_id;
            elastic_src[(size_t)key].body_bytes = e.body_bytes;   // the layout facts only: the host copy is made when the expert leaves the card
            elastic_src[(size_t)key].dn_off     = e.dn_offset;
            elastic_src[(size_t)key].gu_code    = e.gu_code_id;
            elastic_src[(size_t)key].dn_code    = e.dn_code_id;
            elastic_max_body = std::max<size_t>(elastic_max_body, e.body_bytes);
        }
        elastic_cpu_threads = cpu_threads;
        uint8_t* h_one = halloc_pinned<uint8_t>(elastic_max_body);
        const auto& placed = elastic_sec4.slots();   // placed[i] is the expert of directory entry order[i]
        for (size_t i = 0; i < placed.size(); ++i) {
            const auto& s  = placed[i];
            const auto& de = dir[order[i]];
            if (!rd.read_at(sec4_file_off + de.body_offset, h_one, s.body_bytes, err)) { cudaFreeHost(h_one); elastic_sec4.release(); d_sec4 = nullptr; return -1; }   // SW2 (B1b minor 3): the pool goes with the failed load
            INK_CK(cudaMemcpy(d_sec4 + s.body_off, h_one, s.body_bytes, cudaMemcpyHostToDevice));
            h_exp[(size_t)s.key].body_off = s.body_off;
            h_exp[(size_t)s.key].tier     = pa::kTierCard;
        }
        INK_CK(cudaFreeHost(h_one));
        std::fprintf(stderr, "[one-place] elastic expert pool: %zu experts packed in %.2f GiB of virtual memory (chunk %llu MiB, floor %llu MiB)\n",
                     placed.size(), (double)pack.total_bytes / 1073741824.0, (unsigned long long)(elastic_sec4.granularity() >> 20),
                     (unsigned long long)(min_keep >> 20));
        return 1;
    }
    // Called once h_exp is complete, before d_experts[] is made: keep the shadow, and set aside what arming needs (a failed reserve only means arming may fail later).
    void elastic_after_load(const std::vector<InkExpertDev>& h_exp) {
        h_exp_shadow = h_exp;
        elastic_fam_rows.clear();
        elastic_fam_rows.reserve(elastic_sec4.slots().size());
        for (const auto& s : elastic_sec4.slots()) {
            elastic_fam_rows.push_back(strata_fam_expert_row{
                s.key, s.body_off, s.body_bytes, (int)s.gu_code, (int)s.dn_code});
        }
        const size_t rb = strata::ink::poolad::arm_vram_bytes(elastic_max_body, one_stage::pf_slot_bytes(elastic_max_body, InkHybridEngine::pf_policy()), elastic_exact_pref == 2 ? 0u : (size_t)kInkTopK);   // one/b1e: + the exact lane's staging slots
        if (rb > 0 && cudaMalloc(&d_elastic_reserve, rb) != cudaSuccess) { (void)cudaGetLastError(); d_elastic_reserve = nullptr; }
    }
    // The first expert is about to leave the card: start the hybrid engine (CPU pool, doorbell, prefill staging) and reserve the host copy. CPU lane only.
    bool elastic_arm() {
        if (elastic_armed) return true;
        if (!elastic_sec4.active() || elastic_max_body == 0) return false;
        cudaSetDevice(primary_gpu);
        cudaDeviceSynchronize();
        if (d_elastic_reserve) { cudaFree(d_elastic_reserve); d_elastic_reserve = nullptr; }
        const size_t n_total = (size_t)man.c.n_phys * man.c.n_experts;
        hybrid.host_meta.assign(n_total, {});
        hybrid.orig_host_off.assign(n_total, 0);
        hybrid.start_workers(elastic_cpu_threads);
        if (!hybrid.pf_open(elastic_max_body)) {
            std::fprintf(stderr, "[one-place] pool: cannot allocate the prefill staging buffers: no expert leaves the card\n");
            return false;
        }
        const uint64_t arena_bytes = std::max<uint64_t>(elastic_arena_plan, (uint64_t)elastic_max_body * 64ull);
        uint8_t* arena = hybrid.alloc_host_arena((size_t)arena_bytes);
        if (!arena) {
            std::fprintf(stderr, "[one-place] pool: cannot allocate the host copy (%.2f GiB): no expert leaves the card\n", (double)arena_bytes / 1073741824.0);
            return false;
        }
        elastic_book.reset(n_total);
        hybrid.alloc_staging(elastic_max_body, 0);   // the pinned bounce pair when the arena is pageable (no VRAM is requested with 0 available)
        // one/b1e: the lane (7d1ae1e5d, 52954a6a0). Exact (the card copies a cold expert in and computes it with its own kernels: the same bits wherever the expert lives)
        // whenever the host copy is pinned; STRATA_INK_EXACT=0 forces the CPU lane; a pageable copy keeps the CPU lane (the copy lane would sync on every visit).
        const bool exact = strata::ink::poolad::exact_lane_wanted(elastic_exact_pref, hybrid.sec4_is_pinned);
        bool graph = false;
        if (exact) {
            hybrid.set_lane(true);
            graph = hybrid.exact_prepare_elastic(elastic_max_body, n_total, strata::ink::poolad::exact_graph_allowed(), d_experts, d_sec4);   // U6: the core exact stage gets the layer tables and the card base; STRATA_ONE_PLACE_EXACT_GRAPH=0 (old STRATA_INK_EXACT_GRAPH=0): eager A/B
        }
        elastic_armed = true;
        std::fprintf(stderr, "[one-place] pool armed: host copy %.2f GiB (%s); cold experts: %s\n",
                     (double)arena_bytes / 1073741824.0, hybrid.sec4_is_pinned ? "pinned" : "pageable",
                     exact ? (graph ? "copied into the card and computed by its kernels (exact), staged inside the CUDA graph" : "copied into the card and computed by its kernels (exact), eager (no staging inside the graph)")
                           : (elastic_exact_pref == 2 ? "on the CPU lane (STRATA_INK_EXACT=0)" : "on the CPU lane (the host copy is not pinned)"));
        return true;
    }
    struct ElasticPortCtx {
        InkCudaModel* m = nullptr;
        cudaStream_t sync_st = nullptr;
        strata_family fam{};
        static ElasticPortCtx* P(strata_family* f) { return static_cast<ElasticPortCtx*>(f->self); }
        static void t_sync(strata_family* f) {
            auto* p = P(f);
            cudaSetDevice(p->m->primary_gpu);
            cudaDeviceSynchronize();
        }
        static int t_d2d(strata_family* f, uint64_t off_a, uint64_t off_b, uint32_t bytes) {
            auto* p = P(f);
            if (!p->m->hybrid.d_pf_stage[0] || p->m->hybrid.pf_stage_bytes < bytes) return 0;
            uint8_t* scratch = p->m->hybrid.d_pf_stage[0];
            cudaMemcpyAsync(scratch, p->m->d_sec4 + off_a, bytes, cudaMemcpyDeviceToDevice, p->sync_st);
            cudaMemcpyAsync(p->m->d_sec4 + off_a, p->m->d_sec4 + off_b, bytes, cudaMemcpyDeviceToDevice, p->sync_st);
            cudaMemcpyAsync(p->m->d_sec4 + off_b, scratch, bytes, cudaMemcpyDeviceToDevice, p->sync_st);
            return 1;
        }
        static int t_h2d(strata_family* f, int key, uint64_t dst_off, uint32_t bytes) {
            auto* p = P(f);
            if ((size_t)key >= p->m->hybrid.host_meta.size() || !p->m->hybrid.host_meta[(size_t)key].body) return 0;
            return cudaMemcpyAsync(p->m->d_sec4 + dst_off, p->m->hybrid.host_meta[(size_t)key].body,
                                   bytes, cudaMemcpyHostToDevice, p->sync_st) == cudaSuccess ? 1 : 0;
        }
        static void t_pub(strata_family* f, const int* ev, int nev, const int* mk, const uint64_t* mo, int nm) {
            auto* p = P(f);
            InkCudaModel* m = p->m;
            const int E = m->man.c.n_experts;
            strata::ink::poolad::Dirty dirty;
            std::vector<std::pair<int, uint64_t>> moved;
            moved.reserve((size_t)std::max(0, nm));
            for (int i = 0; i < nm; ++i) moved.emplace_back(mk[i], mo[i]);
            strata::ink::poolad::apply_moved(m->h_exp_shadow, moved, E, &dirty);
            uint8_t* arena = m->hybrid.sec4_is_pinned ? m->hybrid.h_sec4_pinned : m->hybrid.h_sec4_pageable;
            for (int i = 0; i < nev; ++i) {
                const int key = ev[i];
                const auto& src = m->elastic_src[(size_t)key];
                const int64_t off = m->elastic_book.slot_of(key, src.body_bytes);
                if (off < 0) {
                    char why[96]; std::snprintf(why, sizeof why, "expert key %d is outside the host book", key);
                    ::one_pool_die("STRATA_ONE_PLACE_POOL", why);
                }
                cudaMemcpyAsync(arena + off, m->d_sec4 + m->h_exp_shadow[(size_t)key].body_off,
                                src.body_bytes, cudaMemcpyDeviceToHost, p->sync_st);
                auto& hm = m->hybrid.host_meta[(size_t)key];
                hm.body = arena + off; hm.body_bytes = src.body_bytes; hm.dn_off = src.dn_off; hm.gu_code = src.gu_code; hm.dn_code = src.dn_code; hm.cold_ssd = false;
                m->hybrid.orig_host_off[(size_t)key] = (uint64_t)off;
                m->hybrid.exact_set_key_bytes(key, src.body_bytes);
                m->layer_has_host[key / E] = true;
                if (m->n_vram_experts > 0) --m->n_vram_experts;
                ++m->n_host_experts;
                ++m->elastic_evicted_total;
                strata::ink::poolad::apply_evicted(m->h_exp_shadow, key, (uint64_t)off, E, &dirty);
            }
            for (size_t il = 0; il < dirty.layer.size(); ++il) {
                if (dirty.layer[il] && m->d_experts[il])
                    cudaMemcpyAsync(m->d_experts[il], m->h_exp_shadow.data() + il * (size_t)E,
                                    (size_t)E * sizeof(InkExpertDev), cudaMemcpyHostToDevice, p->sync_st);
            }
            cudaStreamSynchronize(p->sync_st);
            m->hybrid.exact_flush_key_bytes(p->sync_st);
        }
        static void t_rpub(strata_family* f, const int* k, const uint64_t* o, int n) {
            auto* p = P(f);
            InkCudaModel* m = p->m;
            const int E = m->man.c.n_experts;
            strata::ink::poolad::Dirty dirty;
            std::vector<std::pair<int, uint64_t>> restored;
            restored.reserve((size_t)std::max(0, n));
            for (int i = 0; i < n; ++i) restored.emplace_back(k[i], o[i]);
            strata::ink::poolad::apply_restored(m->h_exp_shadow, restored, E, &dirty);
            for (const auto& r : restored) {
                m->hybrid.host_meta[(size_t)r.first].body = nullptr;
                ++m->n_vram_experts;
                if (m->n_host_experts > 0) --m->n_host_experts;
            }
            for (size_t il = 0; il < dirty.layer.size(); ++il) {
                if (!dirty.layer[il]) continue;
                m->layer_has_host[il] = strata::ink::poolad::layer_has_host(m->h_exp_shadow, static_cast<int>(il), E);
                if (m->d_experts[il])
                    cudaMemcpyAsync(m->d_experts[il], m->h_exp_shadow.data() + il * (size_t)E,
                                    (size_t)E * sizeof(InkExpertDev), cudaMemcpyHostToDevice, p->sync_st);
            }
            cudaStreamSynchronize(p->sync_st);
        }
        static const strata_fam_expert_row* t_exp(strata_family* f, int* n, strata_fam_expert_copy* c) {
            auto* p = P(f);
            if (p->m->elastic_fam_rows.empty()) { if (n) *n = 0; return nullptr; }
            if (c) {
                c->sync = &t_sync;
                c->d2d_swap = &t_d2d;
                c->h2d_reload = &t_h2d;
                c->publish = &t_pub;
                c->restore_publish = &t_rpub;
            }
            if (n) *n = static_cast<int>(p->m->elastic_fam_rows.size());
            return p->m->elastic_fam_rows.data();
        }
        void bind(strata::one::mover::Mover& mv) {
            fam = strata_family{};
            fam.self = this;
            fam.experts = &t_exp;
            char why[64] = "";
            (void)mv.bind(&fam, why, sizeof(why));
        }
    };
    // A caller needs `want_chunks` more chunks than the card has free: take them from the coldest tail of d_sec4 via core Mover.
    int64_t reclaim_experts_for_kv(int64_t want_chunks, cudaStream_t sync_st) {
        namespace pa = strata::ink::poolad;
        if (!elastic_sec4.active() || want_chunks <= 0 || h_exp_shadow.empty()) return 0;
        if (!elastic_armed) {
            const bool had_reserve = d_elastic_reserve != nullptr;
            size_t vf = 0, vt = 0;
            const bool have_mem = !had_reserve && ink_cuda_mem_info(&vf, &vt, primary_gpu) == cudaSuccess;
            if (!elastic_arm()) return 0;
            want_chunks += pa::arm_loss_extra_chunks(had_reserve, have_mem, elastic_max_body, one_stage::pf_slot_bytes(elastic_max_body, InkHybridEngine::pf_policy()),
                                                     elastic_exact_pref == 2 ? 0u : (size_t)kInkTopK, (uint64_t)vf, elastic_sec4.granularity());
        }
        const int64_t take = std::min<int64_t>(want_chunks, pa::arena_chunks_free((uint64_t)hybrid.h_sec4_bytes, elastic_book.used,
                                                                                 (uint64_t)elastic_max_body, elastic_sec4.granularity()));
        if (take <= 0) return 0;
        ElasticPortCtx ctx{this, sync_st, {}};
        strata::one::mover::Mover mv;
        ctx.bind(mv);
        return strata::one::mover::reclaim_n(elastic_sec4, mv, take, /*release_to_os=*/false);
    }
    // Chunks the caller gave back (a context that ended): returned to the pool through core Mover.
    int64_t regrow_experts_from_donated(cudaStream_t sync_st) {
        if (!elastic_sec4.active() || !elastic_armed || h_exp_shadow.empty() || elastic_sec4.donated_chunk_count() == 0) return 0;
        ElasticPortCtx ctx{this, sync_st, {}};
        strata::one::mover::Mover mv;
        ctx.bind(mv);
        return strata::one::mover::return_to_pool(elastic_sec4, mv, static_cast<int64_t>(elastic_sec4.donated_chunk_count()), /*allow_os_alloc=*/false);
    }
    void elastic_release_all() {   // free_all: the pool owns d_sec4 while it is active
        if (d_elastic_reserve) { cudaFree(d_elastic_reserve); d_elastic_reserve = nullptr; }
        if (elastic_sec4.active()) { elastic_sec4.release(); d_sec4 = nullptr; }
        h_exp_shadow.clear();
        elastic_fam_rows.clear();
        elastic_src.clear();
        elastic_book.reset(0);
        elastic_armed = false;
    }
    // ==== one/b1b: elastic pool adapter. Region end. ====

    void free_all() {
        if (ep2_active && peer_gpu >= 0) {
            cudaSetDevice(peer_gpu);
            for (int il = 0; il < 24; ++il) {
                if (d_experts_peer[il]) { cudaFree(d_experts_peer[il]); d_experts_peer[il] = nullptr; }
            }
            if (d_sec4_peer) { cudaFree(d_sec4_peer); d_sec4_peer = nullptr; }
            cudaSetDevice(primary_gpu);
        }
        ep2_active = false; ep2_p2p = false; peer_gpu = -1;
        n_peer_experts = 0; sec4_peer_bytes = 0;
        hybrid.free_all();
        unembed_screen.free_all();
        for (int i = 0; i < 12; ++i) {
            if (d_msg_queries[i]) {
                const int il = man.c.core_start + i;
                const int dev = (ls_active && il >= 0 && il < 24) ? stage_gpu[layer_owner[il]] : primary_gpu;
                cudaSetDevice(dev);
                cudaFree(d_msg_queries[i]);
                d_msg_queries[i] = nullptr;
            }
        }
        for (int il = 0; il < 24; ++il) {
            const int dev = ls_active ? stage_gpu[layer_owner[il]] : primary_gpu;
            cudaSetDevice(dev);
            if (d_experts[il]) { cudaFree(d_experts[il]); d_experts[il] = nullptr; }
            if (!man.c.is_swa.empty() && !man.c.is_swa[il]) {
                if (d_sconv_k[il]) { cudaFree(d_sconv_k[il]); d_sconv_k[il] = nullptr; }
                if (d_sconv_v[il]) { cudaFree(d_sconv_v[il]); d_sconv_v[il] = nullptr; }
            }
        }
        if (ls_active) {
            for (int s = 1; s < n_stages; ++s) {
                cudaSetDevice(stage_gpu[s]);
                if (stage_d_sec4[s])  { cudaFree(stage_d_sec4[s]); stage_d_sec4[s] = nullptr; }
                if (stage_d_trunk[s]) { cudaFree(stage_d_trunk[s]); stage_d_trunk[s] = nullptr; }
                stage_trunk_off[s].clear();
            }
        }
        cudaSetDevice(primary_gpu);
        stage_d_sec4[0] = nullptr;
        ls_active = false; n_stages = 1;
        e2_expert_rows.clear();
        e2_hot_host_bodies.clear();
        e2_hot_host_bodies.shrink_to_fit();
        e2_hot_chunks = 0;
        e2_core_total_chunks = 0;
        e2_core_gran = 0;
        core_stat_cb = nullptr;
        core_stat_ctx = nullptr;
        e2_hexp.clear();
        e2_loaded = false;
        elastic_release_all();   // one/b1b (UB_T1): the pool frees its chunks and clears d_sec4 (no effect with the pool off)
        if (d_sec4 && !e2_core_pool) { cudaFree(d_sec4); }
        d_sec4 = nullptr;
        e2_core_pool = false;
        if (h_sec4_pinned) { cudaFreeHost(h_sec4_pinned); h_sec4_pinned = nullptr; }
        if (d_trunk) { cudaFree(d_trunk); d_trunk = nullptr; }
        // ink/swapmod: close reader and reset manifest/counters so reloading another quant starts clean
        rd.close();
        man = InkManifest{};
        path.clear();
        trunk_bytes = 0; sec4_bytes = 0;
        n_vram_experts = 0; n_host_experts = 0; n_t1_experts = 0;
        std::fill(layer_has_host.begin(), layer_has_host.end(), 0);
        std::fill(layer_has_peer.begin(), layer_has_peer.end(), 0);
        for (int il = 0; il < 24; ++il) {
            d_sconv_k[il] = nullptr; d_sconv_v[il] = nullptr;
            d_sconv_attn[il] = nullptr; d_sconv_mlp[il] = nullptr;
            moe_info[il] = {}; moe_info_peer[il] = {};
            t1_by_layer[il] = 0;
        }
        ctrl_fp16 = false; ctrl16_res = {};
        ds_cut = false; ds_cut_bytes = 0; ds_cut_want = false;
        e2_want = false; e2_tier1 = false; pxc_standby_tried = false; e2_host_n = 0; e2_max_exp = 0; e2_overhead_b = 0;
        e2_why.clear(); e2_order_src.clear(); e2_order.clear();
        e2_store = nullptr;
    }
    // FIX-09 (E8-WIN Fix 2): allocate one_pxc_g() when h_sec4_pinned RAM experts exist in standby (!e2_loaded),
    // outside CUDA graph capture, so host jobs handle RAM experts while cold_ssd experts stay on chunks.
    void pxc_arm_standby() {
        if (pxc_standby_tried) return;
        pxc_standby_tried = true;
        if (!::one_pxc::on() || ::one_pxc_g().ready) return;
        if (e2_loaded || ls_active || ep2_active || n_host_experts == 0) return;
        if (!hybrid.sec4_is_pinned || hybrid.h_sec4_pinned == nullptr) return;
        const size_t n = static_cast<size_t>(man.c.n_phys) * static_cast<size_t>(man.c.n_experts);
        if (hybrid.host_meta.size() < n || man.c.n_phys < 1 || man.c.n_experts < 1) return;
        bool any_ram = false;
        size_t max_exp = 0;
        std::vector<uint32_t> body_b(n, 0u);
        for (size_t k = 0; k < n; ++k) {
            const auto& hm = hybrid.host_meta[k];
            body_b[k] = hm.body_bytes;
            max_exp = std::max(max_exp, static_cast<size_t>(hm.body_bytes));
            if (hm.body != nullptr && hm.body_bytes != 0 && !hm.cold_ssd) any_ram = true;
        }
        if (!any_ram || max_exp == 0) return;
        (void)::one_pxc_g().alloc(d_experts, man.c.n_phys, man.c.n_experts, d_sec4, body_b.data(), max_exp, ink_one_rows::floor_bytes());
    }
};

// ink/taps (S8-D v5): the tap buffers of one call, by value. kInkMaxTaps is the size of the kernel argument (a build limit, not
// a model value); a list with more entries degrades to n_taps = 0 with the reason tap_limit.
constexpr int kInkMaxTaps = 8;
struct InkTapPtrs {
    const float* p[kInkMaxTaps];
    int n;
};

// ============================================================================
// InkCudaRunner: Full 48-Visit Forward, Continuous Batching (B=1..64), Tree-16, CUDA Graphs!
// ============================================================================
struct InkCudaRunner : ::one_graph_cache::Cache<::one_graph_cache::CudaApi> {
    InkCudaModel& m;
    cudaStream_t st = nullptr;
    cublasHandle_t cublas = nullptr;

    int max_slots = 1;
    int max_ctx = 4096;
    int kv_alloc_ctx = 0;         // Elastic global KV current allocated capacity (dev_ctx + host_ctx <= max_ctx!)
    // one/b1e (UB-T1; d5026839f, 52954a6a0): with the elastic pool and ONE slot on ONE card every global visit's K/V buffers are address ranges for the whole max_ctx
    // (CUDA virtual memory, strata/core/vmm.hpp) and physical memory is mapped as the context grows. The pointers never move, so no copy and no old + new peak, and
    // the chunks the card does not have free come from the coldest experts of the pool (reclaim_experts_for_kv). Off (the parent allocation) when the pool is off.
    int kv_req_ctx = 0;           // the context that was asked for (the start-up plan may lower max_ctx): the ranges span this many positions
    bool kv_vmm = false;
    struct KvVmmBuf { strata::core::VmmRange r; size_t bpp = 0; };
    KvVmmBuf kv_vmm_buf[kInkVisits][4];   // per visit: K, V, K scales, V scales (FP16: only K and V)
    int kv_dev_ctx = 0;           // Global KV positions resident in VRAM
    int kv_host_ctx = 0;          // Global KV positions offloaded to mapped pinned host RAM
    int kv_offload_mode = 0;      // 0 = auto, 1 = on (100% host global KV), -1 = off (VRAM-only)
    int max_batch = 512;
    int swa_ring = 1024 + 512;
    int tree_cap = 16;
    int max_passes_override = 0;  // 0 = full 3 passes (48 visits); 1 or 2 = early-pass exit probe!
    InkKvDtype kv_dtype = InkKvDtype::FP16;

    // KV Cache (48 visits: 40 SWA in VRAM, 8 Global split across VRAM + zero-copy mapped pinned host RAM!)
    InkKvVisitDesc kv_desc[kInkVisits]{};
    void* host_kv_raw_k[kInkVisits]   = {};
    void* host_kv_raw_v[kInkVisits]   = {};
    void* host_kv_raw_ksc[kInkVisits] = {};
    void* host_kv_raw_vsc[kInkVisits] = {};
    // ShortConv state pool: [48 visits] x 4 states (k [1024], v [1024], attn [2304], mlp [2304]) -> 1 contiguous buffer!
    // Layout: visit -> [max_slots, 3, 6656] F32 (or 256 MB for 64 slots)
    float* d_sconv_pool[kInkVisits] = {};

    // Activation workspaces
    float *d_cur = nullptr, *d_res = nullptr, *d_prelude = nullptr;
    float *d_blocks[8] = {};          // attention-residual block bank (max 6 needed)
    float *d_prelude_blocks[2] = {};  // saved prelude block snapshots
    float *d_bank[4] = {};            // saved previous-pass core blocks
    float *d_bank_out = nullptr;
    float *d_mixed = nullptr;         // [4, max_batch, 2304]
    float *d_msgs = nullptr;          // [4, max_batch, 2304]
    float *d_inp0 = nullptr, *d_inp1 = nullptr, *d_inp2 = nullptr;
    float *d_q = nullptr, *d_k_raw = nullptr, *d_v_raw = nullptr, *d_k = nullptr, *d_v = nullptr, *d_r = nullptr;
    float *d_k_dyn = nullptr, *d_v_dyn = nullptr;
    float *d_sinks = nullptr, *d_gate_attn = nullptr, *d_rel_table = nullptr;
    float *d_attn_out = nullptr, *d_wo_raw = nullptr, *d_wo_conv = nullptr;
    float *d_moe_in = nullptr, *d_moe_raw = nullptr, *d_moe_conv = nullptr;
    float *d_h_norm = nullptr;        // [max_batch, 2304] final output_norm hidden
    InkQ8_1_G64* d_normq8_q[3] = {};   // ink/normq8: [3][16 * (2304/64)] Q8_1 pre-attn slots (allocated only when INK_NORMQ8=1)
    float *d_taps[kInkMaxTaps] = {};           // ink/taps: [max_batch, hidden] for slots 0..n_taps-1 (slot order of tap_visits)
    float *d_taps_compact[kInkMaxTaps] = {};   // ink/taps: [tree_cap, hidden], the accepted-path taps for DSpark
    int n_taps = 0;                            // ink/taps: 0 = no tap buffer, the drafter is off by rule (tap_off)
    std::vector<int> tap_visits;               // ink/taps: the resolved list at the manifest pass count
    std::vector<std::vector<int>> tap_eff;     // ink/taps: [n_eff 1..num_passes][slot] -> the visit that feeds the slot
    std::string tap_src = "none", tap_off;     // ink/taps: manifest | env | none; the degrade reason (empty = taps on)
    float *d_ctrl_cat = nullptr, *d_ctrl_gate = nullptr, *d_ctrl_gain = nullptr, *d_ctrl_forget = nullptr;
    float *d_attn_pm = nullptr, *d_attn_pl = nullptr, *d_attn_po = nullptr;  // Split-K FlashDecoding buffers
    static constexpr int kInkPfKvTile = 2048;  // Fixed O(1)-VRAM KV tile (~114 MiB forever, fixes #6609 & #6605!)
    __half2* d_fg_rel_T = nullptr;    // ink/fg: INK_PF_FLASH_GQA=2 or 4: rel_proj_T [24 layers, 1024, 8] half2 (0.75 MiB)
    bool fg_rel_T_ok[24] = {};        // ink/fg: rel_proj_T of the layer is made
    __nv_bfloat16 *d_pf_q = nullptr, *d_pf_k = nullptr, *d_pf_v = nullptr, *d_pf_p = nullptr;  // TC prefill attention
    float *d_pf_s = nullptr, *d_pf_o = nullptr, *d_pf_ot = nullptr, *d_pf_m = nullptr, *d_pf_l = nullptr;
    int pf_kv_cap = 0;
    float *d_pk1_o = nullptr, *d_pk1_m = nullptr, *d_pk1_l = nullptr;   // ink/pk1: online-softmax state of Q sub-chunks j > 0
    int pk1_sets = 0;
    bool pk1_failed = false;
    int pfdet_path = 0;            // ink/pfdet: 0=off(parent), 1=tc(fixed), 2=gqa3(fixed)
    bool pfdet_failed = false;     // ink/pfdet: soft init failure flag (checked by InkCudaBackend::init)
    std::string pfdet_err;         // ink/pfdet: clean startup error text
    void* d_pfdet_fill = nullptr;  // ink/pfdet: optional test VRAM filler (INK_PFDET_FILL_MIB / INK_PFDET_TARGET_FREE_MIB)
    float *d_stage_k = nullptr, *d_stage_v = nullptr, *d_stage_sconv = nullptr;  // Tree-16 verify staging
    InkKvVisitDesc* d_kv_desc_arr = nullptr;
    float** d_sconv_pool_arr = nullptr;
    int32_t* d_acc_path = nullptr;
    __nv_bfloat16 *d_x_bf16 = nullptr;
    __nv_bfloat16 *d_w_scratch = nullptr;  // [max_N, max_K] BF16 scratch for Q8_ROW / S_K cuBLAS prefill

    // Logits & screened argmax buffers
    float   *d_logits = nullptr;      // [logits_cap, 200058] (allocated lazily if full logits needed)
    int      logits_cap = 0;
    float   *d_dot_hat = nullptr;     // [16, 200058] for screened argmax
    float   *d_h_norm2 = nullptr;     // [16]
    int     *d_max_lb = nullptr;      // [16]
    int32_t *d_cand_ids = nullptr;    // [16, 4096]
    int32_t *d_cand_cnt = nullptr;    // [16]
    int32_t *d_argmax = nullptr;      // [64]

    // Step metadata in device memory (CUDA-Graph capturable!) + 64-slot pinned host ring (zero async H2D overwrite!)
    int32_t *d_tok_ids = nullptr;     // [max_batch]
    int32_t *d_slots = nullptr;       // [max_batch]
    int32_t *d_pos = nullptr;         // [max_batch]
    uint8_t *d_is_img = nullptr;      // [max_batch] optional vision mask
    float   *d_img_emb = nullptr;     // [max_batch, 2304] optional vision embeddings
    bool     has_img_step = false;
    int8_t  *d_sconv_lag = nullptr;   // [16 * 3]
    uint8_t *d_tree_anc = nullptr;    // [16 * 16]
    uint8_t *d_tree_dep = nullptr;    // [16]
    int32_t *h_meta_pin = nullptr;    // 64-slot ring buffer
    size_t   meta_ring_stride = 0;
    size_t   meta_ring_idx = 0;

    InkMoeWorkspace moe_ws;
    InkMoeWorkspace* cur_moe_ws = &moe_ws;
    InkD2Pf d2pf;   // ink/d2pf v2 (class A): D2 card prefetch of tier-1 experts (active only with INK_D2PF=1)
    void d2pf_wait_ready() {   // every forward that reads m.d_experts waits for the D2 copies and rows of the last write step
        if (ink_trace::d2pf_on()) d2pf.wait_ready(st);
    }
    void d2pf_before_seq(int M) {   // a read chunk (M > 16) may use the T1STAGE buffers: D2 gives its slots there back first
        if (!ink_trace::d2pf_on()) return;
        if (M > 16) d2pf.bind_borrow(nullptr, m.d_experts, m.e2_hexp);   // the loan of the T1STAGE buffers goes back
        d2pf.wait_ready(st);
    }
    void d2pf_flush(bool release_pool) {
        if (ink_trace::d2pf_on()) d2pf.flush(m.d_experts, m.e2_hexp, m.man.c.n_phys, m.man.c.n_experts, release_pool);
    }
    size_t d2pf_slack_bytes() const {   // fix 1: InkE2::make_in counts these bytes as free
        return ink_trace::d2pf_on() ? d2pf.slack_bytes() : 0;
    }
    bool d2pf_count_visit(int v) {   // the 1x visits (prelude and coda): the only layers with tier-1 experts
        const int il = ink_visit_phys(v);
        return il < m.man.c.core_start || il >= m.man.c.core_end;
    }
    void d2pf_after_step(const int32_t* tok, int n_tok, int p0) {
        if (!ink_trace::d2pf_on() || m.ls_active || m.ep2_active || !m.e2_tier1 || m.n_t1_experts == 0 || m.hybrid.active) return;
        if (d_b1_rc == nullptr || ink_h1_rc_pin == nullptr || ink_h1_rc_bad) return;
        d2pf.after_step(st, m.d_sec4, m.d_experts, m.e2_hexp, m.hybrid, m.man.c.n_phys, m.man.c.n_experts,
                        m.man.c.core_start, m.man.c.core_end, m.e2_max_exp, m.n_t1_experts, ink_h1_rc_pin, ink_h1_rc_n(),
                        kInkVisits, kInkExperts, [this](int v) { return ink_visit_phys(v); }, tok, n_tok, p0);
    }
    ink_xpf::InkXpfState xpf;   // ink/xpf (MO-1, class A): side-stream L2 prefetch state (allocated only when INK_XPF=1)
    size_t fm_scr_b = 0, fm_img_b = 0;   // ink/freemem: the bytes that init did not keep (screen rows, image rows)

    // Multi-GPU Pipeline Layer-Split (`cuda-ls`) per-stage execution context (stages[0] mirrors primary pointers!)
    struct StageExec {
        cudaStream_t st = nullptr;
        cublasHandle_t cublas = nullptr;
        cudaEvent_t ev_done = nullptr;
        float *d_cur = nullptr, *d_res = nullptr, *d_bank_out = nullptr;
        float *d_blocks[8] = {};
        float *d_bank[4] = {};
        float *d_mixed = nullptr, *d_msgs = nullptr, *d_inp0 = nullptr, *d_inp1 = nullptr, *d_inp2 = nullptr;
        float *d_q = nullptr, *d_k_raw = nullptr, *d_v_raw = nullptr, *d_k = nullptr, *d_v = nullptr, *d_r = nullptr;
        float *d_k_dyn = nullptr, *d_v_dyn = nullptr;
        float *d_sinks = nullptr, *d_gate_attn = nullptr, *d_rel_table = nullptr;
        float *d_attn_out = nullptr, *d_wo_raw = nullptr, *d_wo_conv = nullptr;
        float *d_moe_in = nullptr, *d_moe_raw = nullptr, *d_moe_conv = nullptr;
        float *d_ctrl_cat = nullptr, *d_ctrl_gate = nullptr, *d_ctrl_gain = nullptr, *d_ctrl_forget = nullptr;
        float *d_attn_pm = nullptr, *d_attn_pl = nullptr, *d_attn_po = nullptr;
        __nv_bfloat16 *d_pf_q = nullptr, *d_pf_k = nullptr, *d_pf_v = nullptr, *d_pf_p = nullptr;
        float *d_pf_s = nullptr, *d_pf_o = nullptr, *d_pf_ot = nullptr, *d_pf_m = nullptr, *d_pf_l = nullptr;
        int pf_kv_cap = 0;
        __nv_bfloat16 *d_x_bf16 = nullptr, *d_w_scratch = nullptr;
        int32_t *d_slots = nullptr, *d_pos = nullptr;
        InkMoeWorkspace ws;
    };
    StageExec ls_stages[InkCudaModel::kMaxStages]{};
    int cur_stage = 0;
    float* h_ls_bounce = nullptr;
    int32_t* h_ls_meta_bounce = nullptr;

    // Dual-GPU Expert Parallelism (cuda-ep2) peer workspace & async sync (dynamically sized to max_batch -> zero B=64 cap!)
    cudaStream_t peer_st = nullptr;
    cudaEvent_t ev_moe_ready = nullptr, ev_peer_done = nullptr;
    InkMoeWorkspace peer_ws;
    float *d_peer_x = nullptr, *d_peer_y = nullptr, *d_peer_y_rx = nullptr;
    float *h_ep_x = nullptr, *h_ep_w = nullptr, *h_ep_y = nullptr;
    int32_t *h_ep_idx = nullptr;

    bool forest_mode = false;   // ink/msf: true during forward_forest_verify (mode == 2 with per-row d_slots)

    // The CUDA graph cache (GraphKey, GraphEntry, graph_cache, graph_failed, drop_all_graphs, prune_graphs_above) is the base class: one/core/one_graph_cache.hpp.
    bool use_cuda_graph = true;

    // Optional per-stage profiler (active only when prof_enabled=true and graph disabled)
    // ink/trace T4: prof_ms by visit class (0 local without message, 1 local with message, 2 global; run_visit sets prof_cls).
    // Stage 6 is the MoE reduce and ShortConv (the base added it to stage 2). Stage 7 (head) is outside the visits.
    bool prof_enabled = false;
    int prof_cls = 0;
    double prof_ms[3][8] = {};  // [class][0=res/ctrl/norm, 1=dense_qkv, 2=sconv_clip_kv, 3=attn, 4=dense_wo, 5=moe, 6=moe_sconv, 7=unembed]
    cudaEvent_t ev_p0 = nullptr, ev_p1 = nullptr;
    void prof_mark_start() { if (prof_enabled) INK_CK(cudaEventRecord(ev_p0, st)); }
    void prof_mark_end(int idx) {
        if (!prof_enabled) return;
        INK_CK(cudaEventRecord(ev_p1, st));
        INK_CK(cudaEventSynchronize(ev_p1));
        float ms = 0.0f;
        INK_CK(cudaEventElapsedTime(&ms, ev_p0, ev_p1));
        prof_ms[prof_cls][idx] += ms;
    }
    void prof_reset() { for (auto& row : prof_ms) for (double& x : row) x = 0.0; }
    double prof_col(int idx) const { return prof_ms[0][idx] + prof_ms[1][idx] + prof_ms[2][idx]; }
    void prof_print(const char* tag, int iters) const {
        double tot = 0; for (int i = 0; i < 8; ++i) tot += prof_col(i);
        std::printf("[PROF %s / %d iters] total=%.2f ms/step | res_ctrl=%.2f dense_qkv=%.2f sconv_kv=%.2f attn=%.2f dense_wo=%.2f moe=%.2f unembed=%.2f\n",
                    tag, iters, tot / iters,
                    prof_col(0) / iters, prof_col(1) / iters, (prof_col(2) + prof_col(6)) / iters, prof_col(3) / iters,
                    prof_col(4) / iters, prof_col(5) / iters, prof_col(7) / iters);
    }

    // ink/trace T8: events recorded inside each 48-visit body (graph event nodes when captured), read after the caller's own sync.
    // Tags: S body start, P pass start (arg = pass), C coda start, E body end, G / g global visit start / end (arg = visit). The tag
    // list depends only on the pass count, so the list of the last body built also describes every graph replay.
    // T2: ink_mk counts marker launches since the last T3 / T6 record (captures count once, graph replays do not).
    static constexpr int kInkT8Max = 40;
    cudaEvent_t ink_t8_ev[kInkT8Max] = {};
    char ink_t8_tag[kInkT8Max] = {};
    int ink_t8_arg[kInkT8Max] = {};
    int ink_t8_n = 0;
    bool ink_t8_bad = false;
    int ink_mk = 0;
    // ink/b1 T9 (INK_TRACE): pick counts [plane][visit][expert] on the card, made at init with INK_TRACE, else nullptr. Planes: 0 decode
    // rows (mode 0 with M = 1, mode 1), 1 verify rows (mode 2), 2 read rows (mode 0 with M > 1). The launch is inside the graphs.
    static constexpr int kInkB1RcPlanes = 3;
    uint32_t* d_b1_rc = nullptr;
    // ---- ink/kvsim (INK_KVSIM=1 with INK_TRACE=1, a probe): nullptr = off, nothing below runs
    int32_t* d_kvsim_prev = nullptr;    // ink/kvsim: [12 core layers][3 passes][kvsim_mb][8] expert ids
    uint32_t* d_kvsim_cnt = nullptr;    // ink/kvsim: [12 core layers][3 pairs][2] = (ids in common, tokens)
    int kvsim_mb = 0;                   // ink/kvsim: max_batch at the allocation
    void ink_kvsim_pick(int visit, int M) {   // ink/kvsim: inside the graph, after the T9 count of the visit
        const int cl = kInkCoreEnd - kInkCoreStart;
        if (d_kvsim_prev == nullptr || d_kvsim_cnt == nullptr || m.ls_active) return;
        if (visit < kInkCoreStart || visit >= kInkCoreStart + kInkCorePasses * cl) return;
        const int li = ink_visit_phys(visit) - kInkCoreStart;
        ink_kvsim_pick_launch(st, cur_moe_ws->topk_idx, M, ink_visit_pass(visit), kvsim_mb,
                              d_kvsim_prev + (size_t)li * 3 * kvsim_mb * 8, d_kvsim_cnt + (size_t)li * 6);
    }
    static float ink_kvsim_h2f(uint16_t h) {   // ink/kvsim: IEEE half -> float on the host
        const uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31u, f = h & 1023u;
        uint32_t u;
        if (e == 0) {
            if (f == 0) u = s;
            else { int sh = 0; uint32_t ff = f; while ((ff & 1024u) == 0) { ff <<= 1; ++sh; } u = s | ((uint32_t)(113 - sh) << 23) | ((ff & 1023u) << 13); }
        } else if (e == 31) u = s | 0x7f800000u | (f << 13);
        else u = s | ((e + 112u) << 23) | (f << 13);
        float out;
        std::memcpy(&out, &u, 4);
        return out;
    }
    // ink/kvsim: rows of 128 values; a = the earlier pass. out = n, cos mean, cos min, rel mean, rel max (rel = |a - b| / |a|).
    static void ink_kvsim_stat(const uint16_t* a, const uint16_t* b, size_t rows, double out[5]) {
        double n = 0.0, cs = 0.0, cmin = 2.0, rs = 0.0, rmax = 0.0;
        for (size_t r = 0; r < rows; ++r) {
            double aa = 0.0, bb = 0.0, ab = 0.0, dd = 0.0;
            for (int i = 0; i < kInkHeadDim; ++i) {
                const double x = (double)ink_kvsim_h2f(a[r * kInkHeadDim + i]), y = (double)ink_kvsim_h2f(b[r * kInkHeadDim + i]);
                aa += x * x; bb += y * y; ab += x * y; dd += (x - y) * (x - y);
            }
            if (!(aa > 0.0) || !(bb > 0.0)) continue;   // a row that no step wrote (or a NaN row)
            const double c = ab / std::sqrt(aa * bb), e = std::sqrt(dd / aa);
            n += 1.0; cs += c; rs += e;
            if (c < cmin) cmin = c;
            if (e > rmax) rmax = e;
        }
        out[0] = n; out[1] = (n > 0.0) ? cs / n : 0.0; out[2] = (n > 0.0) ? cmin : 0.0; out[3] = (n > 0.0) ? rs / n : 0.0; out[4] = rmax;
    }
    void ink_kvsim_report(bool final_rec) {   // ink/kvsim: at a request end and at the run end (the backend's T9 flush)
        if (d_kvsim_prev == nullptr || d_kvsim_cnt == nullptr || m.ls_active) return;
        const int cl = kInkCoreEnd - kInkCoreStart;
        std::vector<uint32_t> cnt((size_t)cl * 6, 0u);
        if (cudaStreamSynchronize(st) != cudaSuccess ||
            cudaMemcpy(cnt.data(), d_kvsim_cnt, cnt.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        static const int pa[3] = {0, 1, 0}, pb[3] = {1, 2, 2};   // the pairs 0-1, 1-2, 0-2
        for (int li = 0; li < cl; ++li) {
            const int v0 = kInkCoreStart + li;
            const InkKvVisitDesc& d0 = kv_desc[v0];
            const int n_pos = std::min(ink_trace::kvsim_n(), d0.dev_cap);
            bool have = (d0.kv_fmt == 0 && n_pos > 0);
            for (int p = 0; p < kInkCorePasses && have; ++p) {
                const InkKvVisitDesc& d = kv_desc[v0 + p * cl];
                have = (d.kv_fmt == 0 && d.k_f16 != nullptr && d.v_f16 != nullptr && d.dev_cap >= n_pos && d.is_swa == d0.is_swa);
            }
            const size_t el = (size_t)(have ? n_pos : 0) * kInkKVDim;
            std::vector<uint16_t> hk[3], hv[3];
            for (int p = 0; p < kInkCorePasses && have; ++p) {   // slot 0, the card part: positions (ring places) 0 .. n_pos - 1
                const InkKvVisitDesc& d = kv_desc[v0 + p * cl];
                hk[p].resize(el); hv[p].resize(el);
                if (cudaMemcpy(hk[p].data(), d.k_f16, el * 2, cudaMemcpyDeviceToHost) != cudaSuccess ||
                    cudaMemcpy(hv[p].data(), d.v_f16, el * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    (void)cudaGetLastError();
                    have = false;
                }
            }
            std::string s;
            ink_trace::b1_cat(s, "\"final\":%d,\"layer\":%d,\"swa\":%d,\"kv_fmt\":%d,\"dev_cap\":%d,\"pos\":%d,\"have\":%d,\"passes\":%d",
                              final_rec ? 1 : 0, kInkCoreStart + li, d0.is_swa ? 1 : 0, (int)d0.kv_fmt, d0.dev_cap, have ? n_pos : 0, have ? 1 : 0,
                              ink_passes());
            for (int t = 0; t < 2; ++t) {
                s += (t == 0) ? ",\"k\":[" : ",\"v\":[";
                for (int q = 0; q < 3; ++q) {
                    double o[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
                    if (have) ink_kvsim_stat((t == 0 ? hk[pa[q]] : hv[pa[q]]).data(), (t == 0 ? hk[pb[q]] : hv[pb[q]]).data(), (size_t)n_pos * kInkKVHeads, o);
                    ink_trace::b1_cat(s, "%s[%.0f,%.6f,%.6f,%.6f,%.6f]", q ? "," : "", o[0], o[1], o[2], o[3], o[4]);
                }
                s += "]";
            }
            s += ",\"picks\":[";   // for the pairs 0-1, 1-2, 0-2: [ids in common, tokens]; 8 ids a token
            for (int q = 0; q < 3; ++q)
                ink_trace::b1_cat(s, "%s[%u,%u]", q ? "," : "", (unsigned)cnt[(size_t)li * 6 + q * 2], (unsigned)cnt[(size_t)li * 6 + q * 2 + 1]);
            s += "]";
            ink_trace::b1_rec("KVSIM", s);
        }
    }
    void ink_b1_rc_count(int visit, int M, int mode) {
        if (d_b1_rc == nullptr || m.ls_active) return;
        const int plane = (mode == 2) ? 1 : ((mode == 0 && M > 1) ? 2 : 0);
        ink_b1_route_count_launch(st, cur_moe_ws->topk_idx, M,
                                  d_b1_rc + ((size_t)plane * kInkVisits + (size_t)visit) * kInkExperts);
    }
    // ---- ink/taps (S8-D v5; C1-X9 Rules 1-5 and the loop rule): the visit that feeds a tap at n_eff core passes
    int ink_tap_visit_at(int v, int n_eff) const {
        const int cs = m.man.c.core_start, cl = m.man.c.core_end - m.man.c.core_start;
        const int coda0 = cs + m.man.c.num_passes * cl;
        if (cl <= 0 || v < cs || v >= coda0) return v;   // prelude, coda, final norm: no move
        const int p = (v - cs) / cl, j = (v - cs) % cl;
        return (p < n_eff) ? v : cs + (n_eff - 1) * cl + j;   // the same physical layer in the last pass that runs
    }
    bool ink_taps_resolve() {
        n_taps = 0; tap_visits.clear(); tap_eff.clear(); tap_src = "none"; tap_off.clear();
        const int nv = m.man.c.n_visits;
        std::vector<int> lst;
        const std::string& ev = ink_trace::tap_visits_env();
        if (!ev.empty()) {
            tap_src = "env";
            size_t i = 0;
            while (i <= ev.size()) {
                size_t j = ev.find(',', i);
                if (j == std::string::npos) j = ev.size();
                const std::string tok = ev.substr(i, j - i);
                char* end = nullptr;
                const long x = std::strtol(tok.c_str(), &end, 10);
                if (tok.empty() || end == tok.c_str() || *end != '\0') { tap_off = "tap_invalid"; break; }
                lst.push_back((int)x);
                i = j + 1;
            }
        } else {
            lst = m.man.c.dspark_taps;
            if (!lst.empty()) tap_src = "manifest";
        }
        if (tap_off.empty() && !m.man.has_dspark) tap_off = "no_drafter";
        if (tap_off.empty() && lst.empty()) tap_off = "no_taps";
        for (size_t a = 0; tap_off.empty() && a < lst.size(); ++a) {
            if (lst[a] < 0 || lst[a] > nv) tap_off = "tap_invalid";
            for (size_t b = 0; b < a; ++b) if (lst[b] == lst[a]) tap_off = "tap_invalid";
        }
        if (tap_off.empty() && (int)lst.size() > kInkMaxTaps) tap_off = "tap_limit";
        if (tap_off.empty()) {
            const TensorInfo* fw = m.man.find("dspark.fuse_weight");
            if (!fw && ink_df2g::on() && m.man.dspark.empty()) ink_df2g::taps_mark((int)lst.size(), tap_src);   // ink/df2g: DFlash2 fc reads the taps
            else if (!fw) tap_off = "no_fuse_weight";   // ink/df2g: + else
            else if (fw->cols() != (int64_t)lst.size()) tap_off = "tap_count_mismatch";
        }
        if (!tap_off.empty()) return false;
        tap_visits = lst;
        n_taps = (int)lst.size();
        tap_eff.assign((size_t)m.man.c.num_passes + 1, std::vector<int>((size_t)n_taps, -1));
        for (int ne = 1; ne <= m.man.c.num_passes; ++ne)
            for (int s = 0; s < n_taps; ++s) tap_eff[ne][s] = ink_tap_visit_at(tap_visits[s], ne);
        return true;
    }
    InkTapPtrs ink_tap_ptrs(bool compact) const {
        InkTapPtrs t{};
        t.n = n_taps;
        for (int s = 0; s < n_taps; ++s) t.p[s] = compact ? d_taps_compact[s] : d_taps[s];
        return t;
    }
    std::string ink_taps_text() const {   // the [ink-taps] record body
        std::string s = "src=" + tap_src + " n_taps=" + std::to_string(n_taps) + " list=";
        for (int i = 0; i < n_taps; ++i) s += (i ? "," : "") + std::to_string(tap_visits[i]);
        for (int ne = 1; n_taps > 0 && ne <= m.man.c.num_passes; ++ne) {
            s += " L" + std::to_string(ne) + "=";
            for (int i = 0; i < n_taps; ++i) s += (i ? "," : "") + std::to_string(tap_eff[ne][i]);
        }
        if (!tap_off.empty()) s += " off=" + tap_off;
        return s;
    }
    int ink_passes() const {
        return (max_passes_override > 0 && max_passes_override < m.man.c.num_passes) ? max_passes_override : m.man.c.num_passes;
    }
    int ink_n_glob() const { int n = 0; for (const auto& d : kv_desc) n += d.is_swa ? 0 : 1; return n; }
    void ink_t8_mark(char tag, int arg) {
        if (!ink_trace::on() || m.ls_active || ink_t8_bad || ink_t8_n >= kInkT8Max || ink_t8_ev[ink_t8_n] == nullptr) return;
        if (cudaEventRecordWithFlags(ink_t8_ev[ink_t8_n], st, cudaEventRecordExternal) != cudaSuccess) {
            (void)cudaGetLastError();
            ink_t8_bad = true;   // T8 then reports bad = 1 and -1 for what it could not time
            return;
        }
        ink_t8_tag[ink_t8_n] = tag;
        ink_t8_arg[ink_t8_n] = arg;
        ++ink_t8_n;
    }
    // ---- ink/h1 (PLAN-STEPS S2t, trace H1; H1-NOTES.md): T10 with the C1-X13 groups
    // The engine's expert tier codes (InkExpertDev.tier; ink_moe_cuda.cuh: tier 0 card, 1 read by the card from host memory, 2 CPU).
    static constexpr int kInkH1TierGpuHost = 1, kInkH1TierHost = 2;
    // The MoE visits and the hybrid MoE visits of the last body built. Like the T8 tag list, they depend only on the pass count and
    // the placement, so the last body built also describes every graph replay.
    int ink_h1_vis = 0, ink_h1_hvis = 0;
    // The pinned host copy of the b1 pick counts d_b1_rc, filled by a copy at the end of each body on the step's stream (inside the
    // graph); the step's own sync completes it. ink_h1_rc_prev: the counts at the last T10, so a record holds the picks of its step.
    uint32_t* ink_h1_rc_pin = nullptr;
    std::vector<uint32_t> ink_h1_rc_prev;
    // one/gap-pxcw: T-14, the repeat rate of the tier-1 picks (STRATA_ONE_T14=1; INK_TRACE only; unset = no state and no line)
    std::vector<uint32_t> ink_t14_seen;   // the step number of the last pick of each key (0 = never)
    uint32_t ink_t14_step = 0;
    long long ink_t14_u = 0, ink_t14_r1 = 0, ink_t14_r4 = 0, ink_t14_r16 = 0;
    static bool ink_t14_on() { static const bool v = [] { const char* e = strata_one_env("STRATA_ONE_T14"); return e != nullptr && e[0] == '1' && e[1] == 0; }(); return v; }
    void ink_t14_note(size_t i) {   // key i (the index of the b1 count): picked in this step, tier 1
        if (!ink_t14_on()) return;
        if (ink_t14_seen.size() != ink_h1_rc_n()) ink_t14_seen.assign(ink_h1_rc_n(), 0u);
        const uint32_t cur = ink_t14_step + 1u, ls = ink_t14_seen[i];
        ++ink_t14_u;
        if (ls != 0u) { const uint32_t age = cur - ls; if (age == 1u) ++ink_t14_r1; if (age <= 4u) ++ink_t14_r4; if (age <= 16u) ++ink_t14_r16; }
        ink_t14_seen[i] = cur;
    }
    void ink_t14_flush(int M, int p0) {   // after the loop of one T10 point: one line, the step counts on
        if (!ink_t14_on()) return;
        ++ink_t14_step;
        std::fprintf(stderr, "[ink-t14] {\"tp\":\"T14\",\"step\":%u,\"M\":%d,\"p0\":%d,\"t1_uniq\":%lld,\"rep1\":%lld,\"rep4\":%lld,\"rep16\":%lld}\n",
                     (unsigned)ink_t14_step, M, p0, ink_t14_u, ink_t14_r1, ink_t14_r4, ink_t14_r16);
        ink_t14_u = ink_t14_r1 = ink_t14_r4 = ink_t14_r16 = 0;
    }
    bool ink_h1_rc_bad = false;
    size_t ink_h1_rc_n() const { return (size_t)kInkB1RcPlanes * kInkVisits * kInkExperts; }
    bool ink_h1_off() const { return m.n_host_experts > 0 || m.n_peer_experts > 0 || !m.hybrid.e2_tier.empty(); }
    void ink_h1_rc_copy() {   // INK_TRACE only (the call site is guarded); a failed copy leaves rc = 0, never exits
        if ((!ink_trace::on() && !(ink_trace::d2pf_on() && m.n_t1_experts > 0)) || d_b1_rc == nullptr || ink_h1_rc_pin == nullptr ||
            ink_h1_rc_bad) return;   // ink/h2 + ink/d2pf v2: D2 needs the counts only while a tier-1 expert exists
        if (cudaMemcpyAsync(ink_h1_rc_pin, d_b1_rc, ink_h1_rc_n() * sizeof(uint32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            (void)cudaGetLastError();
            ink_h1_rc_bad = true;
        }
    }
    int ink_h1_tier(int key) const {   // the tier of an expert now, by the rule of the hybrid paths (is_off_gpu in ink_hybrid.cuh)
        const auto& h = m.hybrid;
        int t = 0;
        if (!h.e2_tier.empty()) t = (key >= 0 && (size_t)key < h.e2_tier.size()) ? (int)h.e2_tier[(size_t)key] : 0;
        else if (key >= 0 && (size_t)key < h.host_meta.size() && (h.host_meta[(size_t)key].body != nullptr || h.host_meta[(size_t)key].cold_ssd))
            t = kInkH1TierHost;
        if (t == kInkH1TierHost && !h.key_to_slot.empty() && h.key_to_slot[(size_t)key] >= 0) t = 0;   // in the VRAM promotion ring
        return t;
    }
    void ink_h1_emit(const char* src, int M, int mode, int p0) {   // after the step's own sync (T3 / tree T6), INK_TRACE only
        if (!ink_trace::on() || !ink_h1_off()) return;
        using A = ink_trace::H1Acc;
        auto& h = m.hybrid;
        auto& a = h.h1;
        ink_trace::T10H1 x{};
        x.src = src; x.M = M; x.mode = mode; x.p0 = p0;
        x.top_k = kInkTopK; x.n_vis = ink_h1_vis; x.hyb_vis = ink_h1_hvis;
        x.t0 = x.t1 = x.t2 = -1;
        if (ink_h1_rc_pin != nullptr && !ink_h1_rc_bad && d_b1_rc != nullptr) {
            const size_t n = ink_h1_rc_n();
            if (ink_h1_rc_prev.size() != n) ink_h1_rc_prev.assign(n, 0u);
            x.t0 = x.t1 = x.t2 = 0;
            for (size_t i = 0; i < n; ++i) {
                const uint32_t d = ink_h1_rc_pin[i] - ink_h1_rc_prev[i];
                if (d == 0u) continue;
                ink_h1_rc_prev[i] = ink_h1_rc_pin[i];
                const int v = (int)((i / kInkExperts) % kInkVisits), e = (int)(i % kInkExperts);
                const int t = ink_h1_tier(ink_visit_phys(v) * kInkExperts + e);
                (t == kInkH1TierHost ? x.t2 : (t == kInkH1TierGpuHost ? x.t1 : x.t0)) += (long long)d;
                if (t == kInkH1TierGpuHost) ink_t14_note(i);   // one/gap-pxcw
                if (t == kInkH1TierGpuHost) {   // one/wp10e: tier-1 picks x body bytes = what the card kernels read over the link
                    const size_t kk = (size_t)(ink_visit_phys(v) * kInkExperts + e);
                    x.t1_b += (long long)d * (long long)(kk < h.host_meta.size() ? h.host_meta[kk].body_bytes : 0u);
                    x.link_on = 1;
                }
            }
            x.rc = 1;
            ink_t14_flush(M, p0);   // one/gap-pxcw
        }
        const long long unm = A::take(a.t2_unmeasured);
        x.t2_host = A::take(a.t2); x.t2_uniq = A::take(a.t2_uniq); x.t2_stream = A::take(a.stream_n);
        if (unm > 0) { x.t2_host = -1; x.t2_uniq = -1; }
        long long c1 = 0, c2 = 0;
        const int n_keys = h.n_layers * h.n_experts;
        for (int k = 0; k < n_keys; ++k) {
            const int t = ink_h1_tier(k);
            c1 += (t == kInkH1TierGpuHost) ? 1 : 0;
            c2 += (t == kInkH1TierHost) ? 1 : 0;
        }
        int used = 0;
        for (int o : h.promo_owner) used += (o >= 0) ? 1 : 0;
        x.exp_card = (long long)n_keys - c1 - c2; x.exp_peer = (long long)m.n_peer_experts; x.exp_host_t1 = c1; x.exp_host_t2 = c2;
        strata_one_route_host((long long)(c1 + c2));   // one/wp10e: the host-tier expert count of the STATE group route (E4); INK_TRACE only (ink_h1_emit)
        x.exp_host = (long long)m.n_host_experts; x.promo_slots = h.n_promo_slots; x.promo_used = used;
        x.checks = A::take(a.checks); x.want = A::take(a.want); x.promote = A::take(a.promote); x.demote = A::take(a.demote);
        x.ms_move = A::ms_of(A::take(a.move_ns));
        x.stream_b = A::take(a.stream_b); x.promo_b = A::take(a.promo_b); x.ctl_b = A::take(a.ctl_b); x.act_b = A::take(a.act_b);
        x.copyback_b = A::take(a.copyback_b); x.cpu_body_b = A::take(a.cpu_body_b);
        x.rings = A::take(a.rings); x.groups = A::take(a.groups);
        x.ms_cpu = A::ms_of(A::take(a.cpu_ns)); x.ms_cpu_max = A::ms_of(A::take(a.cpu_ns_max));
        x.ms_link = A::ms_of(A::take(a.link_wait_ns));   // one/wp10e: the host wait for copies over the link in the step
        ink_trace::t10h1(x);
    }
    // ---- ink/t13 (lane T S1T-G30): the rows of one MoE row tile for M > 1 = the MAX_M of k_ink_moe_gu/dn_sf4_mx8<4> and
    // k_ink_moe_gu/dn_sk_fmt<F, 4> (ink_moe_cuda.cuh:3316-3317, 3187-3193): each tile reads the expert body again.
    static constexpr uint32_t kInkT13TileRows = 4u;
    // ---- ink/h2 (PLAN-STEPS S2t, trace H2; engine-patches/h2/NOTES.md): T12 and the graph capture counters (INK_TRACE only)
    // The union: the b1 count kernel adds 1 to d_b1_rc[plane][visit][expert] for each pick inside the body; the pinned copy at the body
    // end (ink_h1_rc_copy) is complete after the step's own sync. The count difference from the last T3 / T6 point is the picks of
    // this step; an expert with a difference above 0 is in the union of its visit. ink_h2_prev follows every T3 / T6 point, written
    // or not. ink_h1_rc_prev (trace H1) follows each step while no expert is off the card, so the first T10 after a demote holds the
    // picks of its own step only.
    std::vector<uint32_t> ink_h2_prev;
    std::vector<long long> ink_h2_body_b;   // the body bytes of each expert key, from the pack's expert directory; empty = unknown
    std::vector<int> ink_h2_fmt;            // the gate/up format code of each expert key (gu_code_id), from the same directory
    static constexpr int kInkH2FmtMax = 4;   // T12: the format codes split in one record (a T12 text size, not a model value)
    bool ink_h2_body_made = false;
    int ink_h2_cap_n = 0;
    double ink_h2_cap_ms = 0.0, ink_h2_h2d_ms = 0.0;
    void ink_h2_cap_add(double t0_ms) { ++ink_h2_cap_n; ink_h2_cap_ms += ink_trace::now_ms() - t0_ms; }   // after cudaGraphInstantiate
    void ink_h2_h2d_add(double t0_ms) { ink_h2_h2d_ms += ink_trace::now_ms() - t0_ms; }   // after the token-id copy call
    void ink_h2_cap_take(int& n, double& ms, double& h2d) {
        n = ink_h2_cap_n; ms = ink_h2_cap_ms; h2d = ink_h2_h2d_ms;
        ink_h2_cap_n = 0; ink_h2_cap_ms = 0.0; ink_h2_h2d_ms = 0.0;
    }
    void ink_h2_body_make() {
        ink_h2_body_made = true;
        const int NE = m.man.c.n_experts, n_keys = m.man.c.n_phys * NE;
        const auto& dir = m.rd.expert_directory();
        if (NE != kInkExperts || n_keys <= 0 || dir.size() != (size_t)n_keys) return;   // another loader or layout: bytes -1
        ink_h2_body_b.assign((size_t)n_keys, -1);
        ink_h2_fmt.assign((size_t)n_keys, -1);
        for (size_t i = 0; i < dir.size(); ++i) {
            const int key = (int)(i / (size_t)NE) * NE + (int)dir[i].expert_id;
            if (key >= 0 && key < n_keys) { ink_h2_body_b[(size_t)key] = (long long)dir[i].body_bytes; ink_h2_fmt[(size_t)key] = (int)dir[i].gu_code_id; }
        }
        for (long long b : ink_h2_body_b) if (b < 0) { ink_h2_body_b.clear(); ink_h2_fmt.clear(); return; }
    }
    // ink_h2_emit: after the T10 point of a T3 / tree T6, INK_TRACE only; write = false keeps the counts current and writes nothing
    void ink_h2_emit(const char* src, int M, int mode, int p0, long long seq, int rows, const int32_t* slot_ids, const int32_t* pos, int cap, double ms_cap, double h2d, bool write) {
        if (!ink_trace::on()) return;
        const size_t n = ink_h1_rc_n();
        const bool have = ink_h1_rc_pin != nullptr && !ink_h1_rc_bad && d_b1_rc != nullptr;
        if (have && !ink_h1_off()) ink_h1_rc_prev.assign(ink_h1_rc_pin, ink_h1_rc_pin + n);   // trace H1 wrote no T10 in this step
        if (!write || !ink_trace::emits(12)) {
            if (have) ink_h2_prev.assign(ink_h1_rc_pin, ink_h1_rc_pin + n);
            return;
        }
        ink_trace::T12 x{};
        x.src = src; x.M = M; x.mode = mode; x.p0 = p0; x.step_seq = seq; x.rows = rows; x.top_k = kInkTopK; x.n_vis = ink_h1_vis;
        x.kv_dev = kv_dev_ctx; x.kv_host = kv_host_ctx; x.cap = cap; x.ms_cap = ms_cap; x.ms_h2d = h2d;
        char sp[512];
        size_t spn = 0;
        sp[0] = '\0';
        for (int i = 0; i < rows && slot_ids != nullptr && pos != nullptr; ++i) {
            char one[48];
            const int w = std::snprintf(one, sizeof one, "%s[%d,%d]", i ? "," : "", (int)slot_ids[i], (int)pos[i]);
            if (w <= 0 || spn + (size_t)w >= sizeof sp) break;
            std::memcpy(sp + spn, one, (size_t)w + 1);
            spn += (size_t)w;
            ++x.slot_pos_n;
        }
        x.slot_pos = sp;
        int un[kInkVisits] = {}, uc[kInkVisits] = {}, u1[kInkVisits] = {}, u2[kInkVisits] = {};
        char bn[256], bc[256], b1[256], b2[256], bf[64], bp[1536];
        int ut[kInkVisits] = {};   // ink/t13: the row tiles of each visit (INK_TRACE_TILES only)
        long long tb = 0;
        char bt[640], btl[256], bt1[256];   // ink/t13b: + the one-row chunks of each visit
        int u1c[kInkVisits] = {};
        bt[0] = btl[0] = '\0';
        bn[0] = bc[0] = b1[0] = b2[0] = bf[0] = bp[0] = '\0';
        int fc[kInkH2FmtMax] = {}, nf = 0;
        static int pf[kInkVisits][kInkH2FmtMax];   // the picks of each visit by format (one record at a time: the main thread)
        for (auto& row : pf) for (int& c : row) c = 0;
        if (have) {
            if (ink_h2_prev.size() != n) ink_h2_prev.assign(n, 0u);
            if (!ink_h2_body_made) ink_h2_body_make();
            const bool sized = !ink_h2_body_b.empty();
            const int nv = std::max(0, std::min(ink_h1_vis, kInkVisits));
            long long pp[kInkB1RcPlanes] = {};
            x.rc = 1; x.picks = 0;
            x.ub = x.ub_t1 = x.ub_t2 = sized ? 0 : -1;
            for (int v = 0; v < kInkVisits; ++v) {
                const int key0 = ink_visit_phys(v) * kInkExperts;
                for (int e = 0; e < kInkExperts; ++e) {
                    uint32_t d = 0u;
                    for (int p = 0; p < kInkB1RcPlanes; ++p) {
                        const size_t i = ((size_t)p * kInkVisits + (size_t)v) * kInkExperts + (size_t)e;
                        const uint32_t dp = ink_h1_rc_pin[i] - ink_h2_prev[i];
                        ink_h2_prev[i] = ink_h1_rc_pin[i];
                        pp[p] += (long long)dp;
                        d += dp;
                    }
                    if (d == 0u) continue;
                    x.picks += (long long)d;
                    if (v >= nv) { ++x.vis_out; continue; }
                    const int key = key0 + e;
                    const int t = ink_h1_tier(key);
                    const long long bb = sized ? ink_h2_body_b[(size_t)key] : 0;
                    if (sized) {
                        int j = 0;
                        while (j < nf && fc[j] != ink_h2_fmt[(size_t)key]) ++j;
                        if (j == nf && nf < kInkH2FmtMax) fc[nf++] = ink_h2_fmt[(size_t)key];
                        if (j < nf) pf[v][j] += (int)d; else x.fmt_cut = 1;
                    }
                    ++un[v];
                    if (ink_trace::tiles_on()) {   // ink/t13: ceil(d / tile rows) tiles; each reads the body bytes bb
                        const int tl = static_cast<int>((d + kInkT13TileRows - 1u) / kInkT13TileRows);
                        ut[v] += tl;
                        u1c[v] += (d % kInkT13TileRows == 1u) ? 1 : 0;   // ink/t13b: the last chunk has one row (n_e == 1 path)
                        tb += sized ? static_cast<long long>(tl) * bb : 0;
                    }
                    if (t == kInkH1TierHost) { ++u2[v]; x.ub_t2 += sized ? bb : 0; }
                    else if (t == kInkH1TierGpuHost) { ++u1[v]; x.ub_t1 += sized ? bb : 0; }
                    else { ++uc[v]; x.ub += sized ? bb : 0; }
                }
            }
            static_assert(kInkB1RcPlanes == 3, "T12 picks_plane has the 3 b1 planes");
            x.picks_p0 = pp[0];
            x.picks_p1 = pp[1];
            x.picks_p2 = pp[2];
            x.u_n = ink_trace::ints_csv(bn, sizeof bn, un, nv);
            x.u_card = ink_trace::ints_csv(bc, sizeof bc, uc, nv);
            x.u_t1 = ink_trace::ints_csv(b1, sizeof b1, u1, nv);
            x.u_t2 = ink_trace::ints_csv(b2, sizeof b2, u2, nv);
            x.fmt = ink_trace::ints_csv(bf, sizeof bf, fc, nf);
            size_t pn = 0;
            for (int v = 0; v < nv && sized; ++v) {   // picks_fmt: one list a visit, "[a,b],[c,d]"
                char one[96], li[80];
                const int w = std::snprintf(one, sizeof one, "%s[%s]", v ? "," : "", ink_trace::ints_csv(li, sizeof li, pf[v], nf));
                if (w <= 0 || pn + (size_t)w >= sizeof bp) { bp[0] = '\0'; x.fmt_cut = 1; break; }
                std::memcpy(bp + pn, one, (size_t)w + 1);
                pn += (size_t)w;
            }
            x.picks_fmt = bp;
            if (ink_trace::tiles_on()) {   // ink/t13
                const int w = std::snprintf(bt, sizeof bt, ",\"exp_tiles\":[%s],\"exp_tile1\":[%s],\"exp_tile_b\":%lld",
                                            ink_trace::ints_csv(btl, sizeof btl, ut, nv), ink_trace::ints_csv(bt1, sizeof bt1, u1c, nv),
                                            sized ? tb : -1LL);
                if (w > 0 && static_cast<size_t>(w) < sizeof bt) x.tail = bt;
            }
        }
        ink_trace::t12(x);
    }
    void ink_h2_emit_tree(const char* src, const InkTreeSpec& tr, int p0, long long seq) {   // after the tree T6, INK_TRACE only
        if (!ink_trace::on()) return;
        int32_t sl[kInkMaxTree] = {}, ps[kInkMaxTree] = {};
        const int rows = std::max(0, std::min(tr.M, kInkMaxTree));
        for (int i = 0; i < rows; ++i) ps[i] = p0 + (int)tr.depth[i];   // slot 0: forward_tree_verify(tr, p0, 0, ...)
        int cap = 0;
        double ms_cap = 0.0, h2d = 0.0;
        ink_h2_cap_take(cap, ms_cap, h2d);
        ink_h2_emit(src, tr.M, 2, p0, seq, rows, sl, ps, cap, ms_cap, h2d, true);
    }
    void ink_t8_emit(const char* src, int M, int mode, int p0) {
        if (!ink_trace::on() || m.ls_active || ink_t8_n < 2) return;
        auto el = [&](int a, int b) -> double {
            if (a < 0 || b < 0) return -1.0;
            float ms = -1.0f;
            if (cudaEventElapsedTime(&ms, ink_t8_ev[a], ink_t8_ev[b]) != cudaSuccess) { (void)cudaGetLastError(); return -1.0; }
            return (double)ms;
        };
        ink_trace::T8 x{};
        x.src = src; x.M = M; x.mode = mode; x.p0 = p0; x.L = ink_passes();
        x.kv_dev = kv_dev_ctx; x.kv_host = kv_host_ctx; x.n_glob = ink_n_glob(); x.bad = ink_t8_bad ? 1 : 0;
        x.kvpos_b = (long long)kv_bytes_per_visit_pos(kv_dtype);
        int iS = -1, iC = -1, iE = -1, nP = 0;
        int iP[8] = {};
        for (int i = 0; i < ink_t8_n; ++i) {
            const char t = ink_t8_tag[i];
            if (t == 'S') iS = i;
            else if (t == 'P') { if (nP < 8) iP[nP++] = i; }
            else if (t == 'C') iC = i;
            else if (t == 'E') iE = i;
            else if (t == 'G' && x.n_g < 16) {
                int j = i + 1;
                while (j < ink_t8_n && !(ink_t8_tag[j] == 'g' && ink_t8_arg[j] == ink_t8_arg[i])) ++j;
                x.g_visit[x.n_g] = ink_t8_arg[i];
                x.g_ms[x.n_g] = (j < ink_t8_n) ? el(i, j) : -1.0;
                ++x.n_g;
            }
        }
        x.ms_body = el(iS, iE);
        x.ms_pre = el(iS, nP > 0 ? iP[0] : iC);
        for (int k = 0; k < nP; ++k) x.ms_pass[x.n_pass++] = el(iP[k], (k + 1 < nP) ? iP[k + 1] : iC);
        x.ms_coda = el(iC, iE);
        ink_trace::t8(x);
    }

    static size_t kv_bytes_per_visit_pos(InkKvDtype dt) noexcept {
        if (dt == InkKvDtype::FP16) return (size_t)kInkKVDim * 4u;
        if (dt == InkKvDtype::K8V4) return (size_t)kInkKVDim + ((size_t)kInkKVDim / 2u) + (size_t)(2 * kInkKVHeads * 4);
        return (size_t)kInkKVDim * 2u + (size_t)(2 * kInkKVHeads * 4);  // FP8 or K8V8
    }
    // ink/kvc1 v2: target format for a visit once real context >= INK_KVC1_MIN_CTX (uses manifest loop shape, SR 7).
    // Never called at init(): init() always keeps all visits FP16 so 8K under --max-context 32768 stays 100% FP16.
    InkKvDtype kvc1_target_dtype(int v) const noexcept {
        if (kv_dtype != InkKvDtype::FP16) return kv_dtype;
        const int mode = ink_trace::kvc1();
        if (mode <= 0) return kv_dtype;
        const int ip = ink_visit_phys(v);
        if (ip < 0 || ip >= (int)m.man.c.is_swa.size() || m.man.c.is_swa[ip] != 0) return kv_dtype;
        const bool in_core = (ip >= m.man.c.core_start && ip < m.man.c.core_end);
        if (mode == 1) return in_core ? InkKvDtype::K8V8 : InkKvDtype::FP16;
        if (mode == 2) return InkKvDtype::K8V8;
        if (mode == 3) return in_core ? InkKvDtype::K8V4 : InkKvDtype::FP16;
        return kv_dtype;
    }

    InkCudaRunner(InkCudaModel& model) : m(model) {}

    void bind_stage(int s) {
        if (!m.ls_active || s == cur_stage) return;
        ls_stages[cur_stage].d_pf_q = d_pf_q; ls_stages[cur_stage].d_pf_k = d_pf_k;
        ls_stages[cur_stage].d_pf_v = d_pf_v; ls_stages[cur_stage].d_pf_p = d_pf_p;
        ls_stages[cur_stage].d_pf_s = d_pf_s; ls_stages[cur_stage].d_pf_o = d_pf_o;
        ls_stages[cur_stage].d_pf_ot = d_pf_ot; ls_stages[cur_stage].d_pf_m = d_pf_m;
        ls_stages[cur_stage].d_pf_l = d_pf_l; ls_stages[cur_stage].pf_kv_cap = pf_kv_cap;
        cur_stage = s;
        INK_CK(cudaSetDevice(m.stage_gpu[s]));
        StageExec& se = ls_stages[s];
        st = se.st; cublas = se.cublas;
        d_cur = se.d_cur; d_res = se.d_res; d_bank_out = se.d_bank_out;
        for (int i = 0; i < 8; ++i) d_blocks[i] = se.d_blocks[i];
        for (int i = 0; i < 4; ++i) d_bank[i] = se.d_bank[i];
        d_mixed = se.d_mixed; d_msgs = se.d_msgs; d_inp0 = se.d_inp0; d_inp1 = se.d_inp1; d_inp2 = se.d_inp2;
        d_q = se.d_q; d_k_raw = se.d_k_raw; d_v_raw = se.d_v_raw; d_k = se.d_k; d_v = se.d_v; d_r = se.d_r;
        d_k_dyn = se.d_k_dyn; d_v_dyn = se.d_v_dyn;
        d_sinks = se.d_sinks; d_gate_attn = se.d_gate_attn; d_rel_table = se.d_rel_table;
        d_attn_out = se.d_attn_out; d_wo_raw = se.d_wo_raw; d_wo_conv = se.d_wo_conv;
        d_moe_in = se.d_moe_in; d_moe_raw = se.d_moe_raw; d_moe_conv = se.d_moe_conv;
        d_ctrl_cat = se.d_ctrl_cat; d_ctrl_gate = se.d_ctrl_gate; d_ctrl_gain = se.d_ctrl_gain; d_ctrl_forget = se.d_ctrl_forget;
        d_attn_pm = se.d_attn_pm; d_attn_pl = se.d_attn_pl; d_attn_po = se.d_attn_po;
        d_pf_q = se.d_pf_q; d_pf_k = se.d_pf_k; d_pf_v = se.d_pf_v; d_pf_p = se.d_pf_p;
        d_pf_s = se.d_pf_s; d_pf_o = se.d_pf_o; d_pf_ot = se.d_pf_ot; d_pf_m = se.d_pf_m; d_pf_l = se.d_pf_l;
        pf_kv_cap = se.pf_kv_cap;
        d_x_bf16 = se.d_x_bf16; d_w_scratch = se.d_w_scratch;
        d_slots = se.d_slots; d_pos = se.d_pos;
        cur_moe_ws = (s == 0) ? &moe_ws : &se.ws;
    }

    void copy_between_stages(int from_s, int to_s, const void* src, void* dst, size_t bytes) {
        if (from_s == to_s || bytes == 0) return;
        const int g_from = m.stage_gpu[from_s];
        const int g_to   = m.stage_gpu[to_s];
        if (m.stage_p2p[from_s][to_s]) {
            INK_CK(cudaMemcpyPeerAsync(dst, g_to, src, g_from, bytes, ls_stages[to_s].st));
        } else {
            INK_CK(cudaSetDevice(g_from));
            INK_CK(cudaMemcpyAsync(h_ls_bounce, src, bytes, cudaMemcpyDeviceToHost, ls_stages[from_s].st));
            INK_CK(cudaEventRecord(ls_stages[from_s].ev_done, ls_stages[from_s].st));
            INK_CK(cudaSetDevice(g_to));
            INK_CK(cudaStreamWaitEvent(ls_stages[to_s].st, ls_stages[from_s].ev_done, 0));
            INK_CK(cudaMemcpyAsync(dst, h_ls_bounce, bytes, cudaMemcpyHostToDevice, ls_stages[to_s].st));
            INK_CK(cudaEventRecord(ls_stages[to_s].ev_done, ls_stages[to_s].st));
            INK_CK(cudaSetDevice(g_from));
            INK_CK(cudaStreamWaitEvent(ls_stages[from_s].st, ls_stages[to_s].ev_done, 0));
            INK_CK(cudaSetDevice(g_to));
        }
    }

    void switch_stage_handoff(int to_s, int M, int mode, int n_blocks, const float* (&block_ptrs)[8],
                              DepthStatePtrs* bank_stp, int n_bank) {
        if (!m.ls_active || to_s == cur_stage) return;
        const int from_s = cur_stage;
        const size_t hbytes = (size_t)M * kInkHidden * sizeof(float);
        StageExec& sf = ls_stages[from_s];
        StageExec& st_to = ls_stages[to_s];
        if (m.stage_p2p[from_s][to_s]) {
            INK_CK(cudaSetDevice(m.stage_gpu[from_s]));
            INK_CK(cudaEventRecord(sf.ev_done, sf.st));
            INK_CK(cudaSetDevice(m.stage_gpu[to_s]));
            INK_CK(cudaStreamWaitEvent(st_to.st, sf.ev_done, 0));
        }
        copy_between_stages(from_s, to_s, sf.d_cur, st_to.d_cur, hbytes);
        for (int b = 0; b < n_blocks; ++b) {
            copy_between_stages(from_s, to_s, sf.d_blocks[b], st_to.d_blocks[b], hbytes);
            block_ptrs[b] = st_to.d_blocks[b];
        }
        if (bank_stp && bank_stp->count > 0) {
            for (int b = 0; b < n_bank; ++b) {
                copy_between_stages(from_s, to_s, sf.d_bank[b], st_to.d_bank[b], hbytes);
                bank_stp->p[b] = st_to.d_bank[b];
            }
            copy_between_stages(from_s, to_s, sf.d_bank_out, st_to.d_bank_out, hbytes);
            bank_stp->p[n_bank] = st_to.d_bank_out;
        }
        copy_between_stages(from_s, to_s, sf.d_pos, st_to.d_pos, (size_t)M * sizeof(int32_t));
        if (mode == 1) {
            copy_between_stages(from_s, to_s, sf.d_slots, st_to.d_slots, (size_t)M * sizeof(int32_t));
        }
        bind_stage(to_s);
    }

    template <typename T>
    static bool alloc_mapped_host(size_t count, void*& raw_out, T*& dev_out) noexcept {
        raw_out = nullptr;
        dev_out = nullptr;
        if (count == 0) return true;
        const size_t bytes = count * sizeof(T);
        if (cudaHostAlloc(&raw_out, bytes, cudaHostAllocMapped) != cudaSuccess) {
            cudaGetLastError();
            raw_out = nullptr;
            return false;
        }
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, raw_out, 0) != cudaSuccess) {
            cudaGetLastError();
            cudaFreeHost(raw_out);
            raw_out = nullptr;
            return false;
        }
        dev_out = reinterpret_cast<T*>(dp);
        return true;
    }

    void free_host_kv_visit(int v) noexcept {
        if (host_kv_raw_k[v])   { cudaFreeHost(host_kv_raw_k[v]);   host_kv_raw_k[v] = nullptr; }
        if (host_kv_raw_v[v])   { cudaFreeHost(host_kv_raw_v[v]);   host_kv_raw_v[v] = nullptr; }
        if (host_kv_raw_ksc[v]) { cudaFreeHost(host_kv_raw_ksc[v]); host_kv_raw_ksc[v] = nullptr; }
        if (host_kv_raw_vsc[v]) { cudaFreeHost(host_kv_raw_vsc[v]); host_kv_raw_vsc[v] = nullptr; }
        kv_desc[v].h_k_f16 = nullptr; kv_desc[v].h_v_f16 = nullptr;
        kv_desc[v].h_k_f8  = nullptr; kv_desc[v].h_v_f8  = nullptr;
        kv_desc[v].h_k_sc  = nullptr; kv_desc[v].h_v_sc  = nullptr;
        kv_desc[v].host_cap = 0;
    }

    void init(int slots, int ctx, int chunk, InkKvDtype kvd = InkKvDtype::FP16, int kv_offload = 0) {
        (void)one_graph_host::mode();   // one/a3 (AOT2): a bad STRATA_ONE_GRAPH_HOST value exits 2 here, at the start, not at the first host visit
        max_slots = std::max(1, slots);
        max_ctx = std::max(64, ctx);
        kv_req_ctx = max_ctx;
        kv_offload_mode = kv_offload;
        max_batch = one_sched_wave_rows(std::max(chunk, std::max(16, max_slots)), chunk, max_slots, one_sched_wave_ref());   // one/para-o9: on = chunk + slots rows; off = the parent
        swa_ring = (max_slots >= 16) ? (kInkSwaWin + 32) : (kInkSwaWin + std::max(max_batch, 64));
        kv_dtype = kvd;
        cur_stage = 0;
        cur_moe_ws = &moe_ws;

        INK_CK(cudaSetDevice(m.primary_gpu));
        INK_CK(cudaStreamCreate(&st));
        INK_CK(cudaEventCreate(&ev_p0));
        INK_CK(cudaEventCreate(&ev_p1));
        if (ink_trace::on()) {   // ink/trace T8: timed events (no cudaEventDisableTiming); a failed create leaves T8 short, never exits
            for (auto& e : ink_t8_ev) if (cudaEventCreate(&e) != cudaSuccess) { (void)cudaGetLastError(); e = nullptr; }
        }
        size_t ink_d2pf_vf0 = 0, ink_d2pf_vt0 = 0;   // ink/d2pf v2 (F13): the free-memory drop of the count buffer (RUN rc_b)
        const bool ink_d2pf_mem = ink_trace::d2pf_on() && !ink_trace::on() && !m.ls_active;
        bool ink_d2pf_have0 = false;
        if (ink_d2pf_mem) {
            ink_d2pf_have0 = cudaMemGetInfo(&ink_d2pf_vf0, &ink_d2pf_vt0) == cudaSuccess;
            if (!ink_d2pf_have0) (void)cudaGetLastError();
        }
        if ((ink_trace::on() || ink_trace::d2pf_on()) && !m.ls_active) {   // ink/b1 T9 + ink/d2pf: the pick counts (graph-safe)
            const size_t rc_b = (size_t)kInkB1RcPlanes * kInkVisits * kInkExperts * sizeof(uint32_t);
            if (cudaMalloc(&d_b1_rc, rc_b) != cudaSuccess || cudaMemset(d_b1_rc, 0, rc_b) != cudaSuccess) {
                (void)cudaGetLastError();
                if (d_b1_rc) cudaFree(d_b1_rc);
                d_b1_rc = nullptr;
            }
        }
        if (ink_trace::d2pf_on() && ink_trace::on()) d2pf.rc_drop_b = 0;   // F13: with the trace on, the trace path owns the buffer
        if (ink_d2pf_have0) {
            size_t ink_d2pf_vf1 = 0, ink_d2pf_vt1 = 0;
            if (cudaMemGetInfo(&ink_d2pf_vf1, &ink_d2pf_vt1) == cudaSuccess)
                d2pf.rc_drop_b = static_cast<long long>(ink_d2pf_vf0) - static_cast<long long>(ink_d2pf_vf1);
            else (void)cudaGetLastError();
        }
        if (ink_trace::on() && ink_trace::kvsim() && !m.ls_active && d_kvsim_prev == nullptr) {   // ink/kvsim (a failed alloc leaves the probe off)
            const size_t kvsim_cl = (size_t)(kInkCoreEnd - kInkCoreStart);   // ink/kvsim
            const size_t kvsim_pb = kvsim_cl * 3 * (size_t)std::max(1024, max_batch) * 8 * sizeof(int32_t), kvsim_cb = kvsim_cl * 6 * sizeof(uint32_t);   // ink/kvsim
            kvsim_mb = std::max(1024, max_batch);   // ink/kvsim: a later max_batch change keeps M <= kvsim_mb (else the launch returns)
            if (cudaMalloc(&d_kvsim_prev, kvsim_pb) != cudaSuccess || cudaMalloc(&d_kvsim_cnt, kvsim_cb) != cudaSuccess ||
                cudaMemset(d_kvsim_prev, 0xff, kvsim_pb) != cudaSuccess || cudaMemset(d_kvsim_cnt, 0, kvsim_cb) != cudaSuccess) {   // ink/kvsim
                (void)cudaGetLastError();
                if (d_kvsim_prev) cudaFree(d_kvsim_prev);
                if (d_kvsim_cnt) cudaFree(d_kvsim_cnt);
                d_kvsim_prev = nullptr; d_kvsim_cnt = nullptr;   // ink/kvsim
            }
        }
        if ((ink_trace::on() || ink_trace::d2pf_on()) && d_b1_rc != nullptr) {   // ink/h1 + ink/d2pf: the pinned copy of the counts
            if (cudaHostAlloc((void**)&ink_h1_rc_pin, ink_h1_rc_n() * sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess) {
                (void)cudaGetLastError();
                ink_h1_rc_pin = nullptr;
            }
        }
        INK_CUBLAS_CK(cublasCreate(&cublas));
        INK_CUBLAS_CK(cublasSetStream(cublas, st));
        INK_CUBLAS_CK(cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH));
        if (ink_trace::xpf_on() && !m.ls_active) xpf.init(m.primary_gpu);   // ink/xpf: outside any CUDA Graph capture

        // Warmup lazy CUDA modules + cuBLAS/cuBLASLt (GemmEx & StridedBatchedEx) BEFORE Auto Host KV Offload reads free VRAM,
        // so boot and post-reset reload measure identical free VRAM and keep reserve/KV sizing stable.
        {
            cudaFuncAttributes fa{};
            (void)cudaFuncGetAttributes(&fa, k_ink_rms_norm);
            (void)cudaFuncGetAttributes(&fa, k_ink_sconv4_seq);
            (void)cudaFuncGetAttributes(&fa, k_ink_ctrl_blend_norm);
            (void)cudaFuncGetAttributes(&fa, k_ink_moe_reduce8_sconv_m1);
            (void)cudaFuncGetAttributes(&fa, k_ink_softcap);
            (void)cudaFuncGetAttributes(&fa, k_ink_argmax_rows);
            (void)cudaFuncGetAttributes(&fa, k_ink_nact_acc);
            (void)cudaFuncGetAttributes(&fa, k_ink_moe_gu_sf4_mx8<1>);
            (void)cudaFuncGetAttributes(&fa, k_ink_moe_dn_sf4_mx8<1>);
            float* d_wu = nullptr;
            if (cudaMalloc(&d_wu, 262144) == cudaSuccess && d_wu != nullptr) {
                (void)cudaMemsetAsync(d_wu, 0, 262144, st);
                const float a = 1.0f, b = 0.0f;
                const int32_t ai = 1, bi = 0;
                if (m.sm_cc >= 80) {
                    (void)cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 64, &a,
                                       d_wu, CUDA_R_16BF, 64, d_wu, CUDA_R_16BF, 64, &b,
                                       d_wu + 16384, CUDA_R_32F, 64, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    (void)cublasGemmStridedBatchedEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 64, &a,
                                                     d_wu, CUDA_R_16BF, 64, 1024,
                                                     d_wu + 4096, CUDA_R_16BF, 64, 1024, &b,
                                                     d_wu + 16384, CUDA_R_32F, 16, 256, 2,
                                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                } else if (m.sm_cc >= 70) {
                    (void)cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 64, &a,
                                       d_wu, CUDA_R_16F, 64, d_wu, CUDA_R_16F, 64, &b,
                                       d_wu + 16384, CUDA_R_32F, 64, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    (void)cublasGemmStridedBatchedEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 64, &a,
                                                     d_wu, CUDA_R_16F, 64, 1024,
                                                     d_wu + 4096, CUDA_R_16F, 64, 1024, &b,
                                                     d_wu + 16384, CUDA_R_32F, 16, 256, 2,
                                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                }
                (void)cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 64, &a,
                                   d_wu, CUDA_R_32F, 64, d_wu, CUDA_R_32F, 64, &b,
                                   d_wu + 16384, CUDA_R_32F, 64,
                                   m.sm_cc >= 80 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
                                   CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                (void)cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 64, &ai,
                                   d_wu, CUDA_R_8I, 64, d_wu + 4096, CUDA_R_8I, 64, &bi,
                                   d_wu + 16384, CUDA_R_32I, 64,
                                   CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                (void)cudaStreamSynchronize(st);
                (void)cudaFree(d_wu);
            }
        }

        // Auto-fit max_ctx & split Global KV across VRAM + zero-copy mapped pinned host RAM (--kv-offload auto|on|off)!
        {
            size_t vfree = 0, vtot = 0;
            INK_CK(ink_cuda_mem_info(&vfree, &vtot, m.primary_gpu));
            if (ink_trace::pfdet()) {   // ink/pfdet: static tree_cap / max_batch from config (never clamp on vfree)
                tree_cap = (max_slots <= 4) ? kInkMaxTree : 16;
                max_batch = std::max(max_batch, tree_cap);
                if (max_batch > 512 && !ink_trace::chk_on()) {
                    max_batch = 512;
                    swa_ring = (max_slots >= 16) ? (kInkSwaWin + 32) : (kInkSwaWin + max_batch);
                }
            } else {
            tree_cap = (max_slots <= 4 && vfree > (700ull << 20)) ? kInkMaxTree : 16;
            max_batch = std::max(max_batch, tree_cap);
            if (vfree < (2200ull << 20) && max_batch > 512 && !ink_trace::chk_on()) {   // ink/ot5 CHK
                max_batch = 512;
                swa_ring = (max_slots >= 16) ? (kInkSwaWin + 32) : (kInkSwaWin + max_batch);
            }
            if (vfree < (1200ull << 20) && max_batch > 256) {
                max_batch = 256;
                swa_ring = (max_slots >= 16) ? (kInkSwaWin + 32) : (kInkSwaWin + max_batch);
            }
            }
            one_sched_run_chunk_ref() = chunk; one_sched_run_rows_ref() = max_batch;   // one/para-o9: the run chunk and rows for the serve loop (read only with the row on)
            if (ink_trace::chk_on()) ink_trace::ot5_chk(max_batch, (int)(ink_chk_extra_b(max_batch) >> 20));   // ink/ot5 CHK
            const size_t per_visit_pos = kv_bytes_per_visit_pos(kv_dtype);
            int n_swa_g0 = 0, n_glob_g0 = 0;
            for (int v = 0; v < kInkVisits; ++v) {
                const int ip = ink_visit_phys(v);
                if (!m.ls_active || m.layer_owner[ip] == 0) {
                    if (m.man.c.is_swa[ip]) ++n_swa_g0; else ++n_glob_g0;
                }
            }
            const size_t swa_kv_bytes = (size_t)n_swa_g0 * max_slots * swa_ring * per_visit_pos;
            const size_t sconv_bytes  = (size_t)(n_swa_g0 + n_glob_g0) * max_slots * 3 * kInkSconvCh * 4;
            const size_t wddm_fl = InkCudaModel::wddm_safety_floor(vtot);
            const size_t ws_reserve = ink_one_rows::ws_pad_bytes(max_slots, static_cast<uint64_t>(vtot))
                                    + (m.man.has_dspark ? ink_one_rows::mib_bytes("pair.reserve.kv_dspark_mib") : 0ull)
                                    + ((max_slots > 1 && kv_dtype == InkKvDtype::FP8 && ink_trace::msf2_e2zero()) ? ink_one_rows::mib_bytes("pair.reserve.kv_msf2_e2zero_mib") : 0ull)   // ink/msf2-e2zero: keep card_part ~13312 (>12882) without eating SWA savings
                                    + (wddm_fl / 2) + ink_chk_extra_b(max_batch);   // ink/ot5 CHK (0 when off)
            const size_t avail_glob = (vfree > swa_kv_bytes + sconv_bytes + ws_reserve)
                ? (vfree - swa_kv_bytes - sconv_bytes - ws_reserve) : 0u;
            const size_t per_pos_glob = (size_t)std::max(1, n_glob_g0) * max_slots * per_visit_pos
                                      + (m.man.has_dspark ? (size_t)4096u : 0u);
            const int vram_fit_ctx = (n_glob_g0 > 0)
                ? (int)std::min<size_t>((size_t)max_ctx, (avail_glob / std::max<size_t>(1, per_pos_glob)) & ~(size_t)63)
                : max_ctx;

            // Check mapped host RAM budget for Host KV Offloading (8 global visits total!)
            const uint64_t host_avail = ink_ram_available_bytes();
            const uint64_t host_os_res = ink_one_rows::host_os_reserve_bytes(host_avail);
            const size_t per_pos_all_glob = (size_t)8 * max_slots * per_visit_pos;
            const int host_fit_ctx = (host_avail > host_os_res)
                ? (int)std::min<size_t>((size_t)max_ctx, ((size_t)(host_avail - host_os_res) / std::max<size_t>(1, per_pos_all_glob)) & ~(size_t)63)
                : max_ctx;

            if (kv_offload_mode == 1 && host_fit_ctx >= 256) {
                if (host_fit_ctx < max_ctx) max_ctx = std::max(256, host_fit_ctx);
                kv_dev_ctx = 0;
                kv_host_ctx = max_ctx;
                kv_alloc_ctx = max_ctx;
                std::fprintf(stderr, "[InkCUDA] Host KV Offload ON (kv_fmt=%d): 8 global visits = 0 VRAM + %d mapped host tokens (%.1f MiB host RAM)\n",
                             (int)kv_dtype, kv_host_ctx, (double)((size_t)kv_host_ctx * per_pos_all_glob) / (1024.0 * 1024.0));
            } else if (vram_fit_ctx >= max_ctx) {
                kv_dev_ctx = std::max(256, std::min(max_ctx, (max_slots == 1) ? 8192 : 4096));
                kv_host_ctx = 0;
                kv_alloc_ctx = kv_dev_ctx;
            } else if (strata::ink::poolad::kv_planner_branch(kv_gate(),
                                                              strata_kv_pool_fits(avail_glob, STRATA_KV_POOL_FLOOR_DFLT, m.elastic_sec4.reclaimable_bytes(), per_pos_glob, max_ctx) != 0)) {
                // one/b1e (52954a6a0 planner branch): the whole global K/V stays on the card (kv_host_ctx = 0). It starts small and grows through its own virtual memory;
                // what the card does not have free by then comes from the coldest tail of d_sec4 (reclaim_experts_for_kv), never from mapped host RAM.
                kv_dev_ctx = std::max(256, std::min(max_ctx, 8192));
                kv_host_ctx = 0;
                kv_alloc_ctx = kv_dev_ctx;
                const unsigned long long room = strata_kv_pool_free_room(avail_glob, STRATA_KV_POOL_FLOOR_DFLT);
                const unsigned long long full = (unsigned long long)max_ctx * per_pos_glob;
                const unsigned long long need_evict = full > room ? full - room : 0ull;
                m.elastic_arena_plan = std::min<uint64_t>(m.elastic_sec4.reclaimable_bytes(), (uint64_t)need_evict + need_evict / 8 + (96ull << 20));
                std::fprintf(stderr, "[InkCUDA] Elastic expert pool (kv_fmt=%d): K/V starts at %d tokens on the card and grows to %d with no host K/V; at most %.2f GiB of the coldest experts leave the card for it (%.2f GiB may)\n",
                             (int)kv_dtype, kv_dev_ctx, max_ctx, (double)need_evict / 1073741824.0, (double)m.elastic_sec4.reclaimable_bytes() / 1073741824.0);
            } else if (kv_offload_mode == 0 && host_fit_ctx >= 256) {
                int dev_part = (vram_fit_ctx >= 1024) ? ((vram_fit_ctx * 3 / 4) & ~255) : 0;
                int host_part = std::min(max_ctx - dev_part, host_fit_ctx);
                if (dev_part + host_part < max_ctx) {
                    max_ctx = std::max(256, dev_part + host_part);
                    host_part = std::max(0, max_ctx - dev_part);
                }
                kv_dev_ctx = dev_part;
                kv_host_ctx = host_part;
                kv_alloc_ctx = kv_dev_ctx + kv_host_ctx;
                std::fprintf(stderr, "[InkCUDA] Auto Host KV Offload (kv_fmt=%d, %.2f GiB free VRAM): global KV = %d VRAM + %d mapped host tokens (%.1f MiB host RAM, max_ctx=%d)\n",
                             (int)kv_dtype, (double)vfree / (1024.0 * 1024.0 * 1024.0),
                             kv_dev_ctx, kv_host_ctx,
                             (double)((size_t)kv_host_ctx * per_pos_all_glob) / (1024.0 * 1024.0), max_ctx);
            } else {
                const int clamped = std::max(256, vram_fit_ctx);
                if (clamped < max_ctx) {
                    std::fprintf(stderr, "[InkCUDA] Auto-sizing max_ctx %d -> %d for parallel=%d (%.2f GiB free VRAM)\n",
                                 max_ctx, clamped, max_slots, (double)vfree / (1024.0 * 1024.0 * 1024.0));
                    max_ctx = clamped;
                }
                kv_dev_ctx = std::max(256, std::min(max_ctx, (max_slots == 1) ? 8192 : 4096));
                kv_host_ctx = 0;
                kv_alloc_ctx = kv_dev_ctx;
            }
        }

        // one/b1e: the K/V in virtual memory only with the elastic pool (STRATA_ONE_PLACE_POOL=elastic); the pool off = the parent allocation, unchanged.
        kv_vmm = strata::ink::poolad::kv_vmm_wanted(kv_gate(), kv_host_ctx, kv_dev_ctx, max_ctx);
        // Allocate KV caches & ShortConv state pools on each visit's owning GPU (+ mapped pinned host tail for global visits)!
        for (int v = 0; v < kInkVisits; ++v) {
            const int ip = ink_visit_phys(v);
            const int dev = m.ls_active ? m.stage_gpu[m.layer_owner[ip]] : m.primary_gpu;
            INK_CK(cudaSetDevice(dev));
            const bool swa = m.man.c.is_swa[ip] != 0;
            const int dcap = swa ? swa_ring : kv_dev_ctx;
            const int hcap = swa ? 0 : kv_host_ctx;
            kv_desc[v] = {};
            kv_desc[v].cap_pos  = dcap + hcap;
            kv_desc[v].dev_cap  = dcap;
            kv_desc[v].host_cap = hcap;
            kv_desc[v].is_swa   = swa;
            kv_desc[v].kv_fmt   = (uint8_t)kv_dtype;
            if (dcap > 0) {
                const size_t elems = (size_t)max_slots * dcap * kInkKVHeads * kInkHeadDim;
                if (kv_vmm && !swa) {
                    bool ok_vm = true;
                    for (int b = 0; b < kv_vmm_nbuf() && ok_vm; ++b) {
                        kv_vmm_buf[v][b].bpp = kv_vmm_bpp(b);
                        ok_vm = kv_vmm_buf[v][b].r.reserve((uint64_t)std::max(max_ctx, kv_req_ctx) * kv_vmm_buf[v][b].bpp);
                    }
                    ok_vm = ok_vm && kv_vmm_map(v, dcap);
                    if (!ok_vm) {
                        std::fprintf(stderr, "strata-inkling: the global K/V of visit %d could not be mapped in virtual memory (%d positions)\n", v, dcap);
                        INK_CK(cudaErrorMemoryAllocation);
                    }
                    if (kv_dtype == InkKvDtype::FP16) {
                        kv_desc[v].k_f16 = reinterpret_cast<__half*>(kv_vmm_buf[v][0].r.base());
                        kv_desc[v].v_f16 = reinterpret_cast<__half*>(kv_vmm_buf[v][1].r.base());
                    } else {
                        kv_desc[v].k_f8 = kv_vmm_buf[v][0].r.base();
                        kv_desc[v].v_f8 = kv_vmm_buf[v][1].r.base();
                        kv_desc[v].k_sc = reinterpret_cast<float*>(kv_vmm_buf[v][2].r.base());
                        kv_desc[v].v_sc = reinterpret_cast<float*>(kv_vmm_buf[v][3].r.base());
                    }
                } else if (kv_dtype == InkKvDtype::FP16) {
                    kv_desc[v].k_f16 = dalloc<__half>(elems);
                    kv_desc[v].v_f16 = dalloc<__half>(elems);
                } else {
                    kv_desc[v].k_f8 = dalloc<uint8_t>(elems);
                    kv_desc[v].v_f8 = dalloc<uint8_t>((kv_dtype == InkKvDtype::K8V4) ? (elems / 2u) : elems);
                    kv_desc[v].k_sc = dalloc<float>((size_t)max_slots * dcap * kInkKVHeads);
                    kv_desc[v].v_sc = dalloc<float>((size_t)max_slots * dcap * kInkKVHeads);
                }
            }
            if (hcap > 0) {
                const size_t helems = (size_t)max_slots * hcap * kInkKVHeads * kInkHeadDim;
                bool hok = true;
                if (kv_dtype == InkKvDtype::FP16) {
                    hok = alloc_mapped_host<__half>(helems, host_kv_raw_k[v], kv_desc[v].h_k_f16)
                       && alloc_mapped_host<__half>(helems, host_kv_raw_v[v], kv_desc[v].h_v_f16);
                } else {
                    const size_t v_b = (kv_dtype == InkKvDtype::K8V4) ? (helems / 2u) : helems;
                    const size_t sc_n = (size_t)max_slots * hcap * kInkKVHeads;
                    hok = alloc_mapped_host<uint8_t>(helems, host_kv_raw_k[v], kv_desc[v].h_k_f8)
                       && alloc_mapped_host<uint8_t>(v_b, host_kv_raw_v[v], kv_desc[v].h_v_f8)
                       && alloc_mapped_host<float>(sc_n, host_kv_raw_ksc[v], kv_desc[v].h_k_sc)
                       && alloc_mapped_host<float>(sc_n, host_kv_raw_vsc[v], kv_desc[v].h_v_sc);
                }
                if (!hok) {
                    free_host_kv_visit(v);
                    kv_desc[v].cap_pos = dcap;
                    kv_host_ctx = 0;
                    kv_alloc_ctx = dcap;
                    max_ctx = std::max(256, dcap);
                    std::fprintf(stderr, "[InkCUDA] Warning: mapped host KV alloc failed at visit %d; falling back to dev_cap=%d\n", v, dcap);
                }
            }
            d_sconv_pool[v] = dalloc<float>((size_t)max_slots * 3 * kInkSconvCh);
            INK_CK(cudaMemset(d_sconv_pool[v], 0, (size_t)max_slots * 3 * kInkSconvCh * sizeof(float)));
        }
        INK_CK(cudaSetDevice(m.primary_gpu));

        ink_taps_resolve();   // ink/taps: n_taps before the tap buffers
        const size_t MB = (size_t)max_batch;
        d_cur       = dalloc<float>(MB * kInkHidden);
        d_res       = dalloc<float>(MB * kInkHidden);
        d_prelude   = dalloc<float>(MB * kInkHidden);
        d_bank_out  = dalloc<float>(MB * kInkHidden);
        for (int i = 0; i < 8; ++i) d_blocks[i] = dalloc<float>(MB * kInkHidden);
        for (int i = 0; i < 2; ++i) d_prelude_blocks[i] = dalloc<float>(MB * kInkHidden);
        for (int i = 0; i < 4; ++i) d_bank[i] = dalloc<float>(MB * kInkHidden);
        d_mixed     = dalloc<float>(4 * MB * kInkHidden);
        d_msgs      = dalloc<float>(4 * MB * kInkHidden);
        d_inp0      = dalloc<float>(MB * kInkHidden);
        d_inp1      = dalloc<float>(MB * kInkHidden);
        d_inp2      = dalloc<float>(MB * kInkHidden);
        d_q         = dalloc<float>(MB * kInkQDim);
        d_k_raw     = dalloc<float>(MB * kInkKVDim);
        d_v_raw     = dalloc<float>(MB * kInkKVDim);
        d_k         = dalloc<float>(MB * kInkKVDim);
        d_v         = dalloc<float>(MB * kInkKVDim);
        d_r         = dalloc<float>(MB * kInkHeads * kInkDRel);
        d_k_dyn     = dalloc<float>(MB * kInkKVHeads * 4);
        d_v_dyn     = dalloc<float>(MB * kInkKVHeads * 4);
        d_sinks     = dalloc<float>(MB * kInkHeads);
        d_gate_attn = dalloc<float>(MB * kInkQDim);
        d_rel_table = dalloc<float>(MB * kInkHeads * (kInkRelExtent + 1));
        d_attn_out  = dalloc<float>(MB * kInkQDim);
        d_wo_raw    = dalloc<float>(MB * kInkHidden);
        d_wo_conv   = dalloc<float>(MB * kInkHidden);
        d_moe_in    = dalloc<float>(MB * kInkHidden);
        if (ink_trace::normq8() && !m.ls_active) {   // ink/normq8: 3 x 16 x 36 x 72 B = 124 KB total
            for (int qi = 0; qi < 3; ++qi) d_normq8_q[qi] = dalloc<InkQ8_1_G64>(16ull * (kInkHidden / 64));
        }
        d_moe_raw   = dalloc<float>(MB * kInkHidden);
        d_moe_conv  = dalloc<float>(MB * kInkHidden);
        d_h_norm    = dalloc<float>(MB * kInkHidden);
        for (int i = 0; i < n_taps; ++i) {   // ink/taps
            d_taps[i]         = dalloc<float>(MB * kInkHidden);
            d_taps_compact[i] = dalloc<float>((size_t)tree_cap * kInkHidden);
        }
        d_ctrl_cat    = dalloc<float>(3ull * MB * 2 * kInkHidden);
        d_ctrl_gate   = dalloc<float>(3ull * MB * kInkGateRank);
        d_ctrl_gain   = dalloc<float>(MB * kInkHidden);
        d_ctrl_forget = dalloc<float>(MB * kInkHidden);
        size_t sp_cap = std::max<size_t>((size_t)kInkAttnMaxSplits,
                                         (size_t)tree_cap * ((ink_trace::b1_vsplit() || strata_fv_on()) ? kInkAttnMaxSplits : kInkAttnSplits));   // ink/b1 VSPLIT; one/para-flatv: on = room for 32 splits a row
        if (ink_trace::tcattn()) {   // ink/tcattn (class B): size partials for nsp + 1 slots per row
            const size_t tc_slots = (size_t)ink_tcattn::splits_dev(m.primary_gpu) + 1u;
            sp_cap = std::max<size_t>(sp_cap, (size_t)tree_cap * tc_slots);
        }
        d_attn_pm     = dalloc<float>(sp_cap * kInkHeads);
        d_attn_pl     = dalloc<float>(sp_cap * kInkHeads);
        d_attn_po     = dalloc<float>(sp_cap * kInkHeads * kInkHeadDim);
        d_stage_k     = dalloc<float>((size_t)kInkVisits * tree_cap * kInkKVDim);
        d_stage_v     = dalloc<float>((size_t)kInkVisits * tree_cap * kInkKVDim);
        d_stage_sconv = dalloc<float>((size_t)kInkVisits * tree_cap * kInkSconvCh);
        d_kv_desc_arr = dalloc<InkKvVisitDesc>(kInkVisits);
        INK_CK(cudaMemcpy(d_kv_desc_arr, kv_desc, sizeof(kv_desc), cudaMemcpyHostToDevice));
        d_sconv_pool_arr = dalloc<float*>(kInkVisits);
        INK_CK(cudaMemcpy(d_sconv_pool_arr, d_sconv_pool, sizeof(d_sconv_pool), cudaMemcpyHostToDevice));
        d_acc_path    = dalloc<int32_t>(kInkMaxTree);

        d_x_bf16    = dalloc<__nv_bfloat16>(MB * std::max(kInkDsparkInter, std::max(kInkQDim, kInkHidden)));
        d_w_scratch = dalloc<__nv_bfloat16>((size_t)kInkDsparkInter * kInkHidden);

        d_dot_hat   = dalloc<float>(8ull * kInkVocabUnpad);
        d_h_norm2   = dalloc<float>(8);
        d_max_lb    = dalloc<int>(8);
        d_cand_ids  = dalloc<int32_t>(8ull * 4096);
        d_cand_cnt  = dalloc<int32_t>(8);
        d_argmax    = dalloc<int32_t>(std::max(64, max_batch));
        if (ink_trace::freemem_on() && !m.unembed_screen.ready) {   // ink/freemem: no screen at load = no reader (head_argmax_exact)
            INK_CK(cudaFree(d_dot_hat)); d_dot_hat = nullptr;
            INK_CK(cudaFree(d_cand_ids)); d_cand_ids = nullptr;
            fm_scr_b = 8ull * kInkVocabUnpad * sizeof(float) + 8ull * 4096 * sizeof(int32_t);
            ink_trace::freemem_grant("scr", fm_scr_b);   // one/place: the core ledger
        }

        d_tok_ids   = dalloc<int32_t>(MB);
        d_slots     = dalloc<int32_t>(MB);
        d_pos       = dalloc<int32_t>(MB);
        d_is_img    = dalloc<uint8_t>(MB);
        d_img_emb   = dalloc<float>(MB * kInkHidden);
        if (ink_trace::freemem_on()) {   // ink/freemem: the image rows come at the first image step (ink_cuda_backend.cu, LAZY)
            INK_CK(cudaFree(d_img_emb)); d_img_emb = nullptr;
            fm_img_b = MB * kInkHidden * sizeof(float);
            ink_trace::freemem_grant("img_emb", fm_img_b);   // one/place: the core ledger
        }
        d_sconv_lag = dalloc<int8_t>(kInkMaxTree * 3);
        d_tree_anc  = dalloc<uint8_t>(kInkMaxTree * kInkMaxTreeDepth);
        d_tree_dep  = dalloc<uint8_t>(kInkMaxTree);
        meta_ring_stride = std::max<size_t>(MB * 3 + 256, 512);
        meta_ring_idx = 0;
        h_meta_pin  = halloc_pinned<int32_t>(64ull * meta_ring_stride);

        if (ink_trace::freemem_on()) {   // ink/freemem: the G32 rows stay when a layer (card or peer) has GGUF experts
            int g = 0;
            for (int il = 0; il < 24; ++il) g |= (m.moe_info[il].has_gguf || m.moe_info_peer[il].has_gguf) ? 1 : 0;
            moe_ws.fm_gguf = g;
        }
        moe_ws.alloc(max_batch);
        if (ink_trace::freemem_on()) {   // ink/freemem: one RUN record a process, the MiB that init did not keep
            ink_trace::freemem_grant("ws", moe_ws.fm_skip_b);   // one/place: the core ledger (the MoE rows that alloc_fm did not carve)
            char fb[320];
            std::snprintf(fb, sizeof(fb), "\"ws_mib\":%.3f,\"ws_sm120\":%d,\"ws_g32\":%d,\"gguf\":%d,\"scr_mib\":%.3f,\"img_mib\":%.3f,\"total_mib\":%.3f,\"max_batch\":%d",
                          (double)moe_ws.fm_skip_b / 1048576.0, moe_ws.fm_tc_on, moe_ws.fm_g32_on, moe_ws.fm_gguf,
                          (double)fm_scr_b / 1048576.0, (double)fm_img_b / 1048576.0,
                          (double)(moe_ws.fm_skip_b + fm_scr_b + fm_img_b) / 1048576.0, max_batch);
            ink_trace::freemem_rec("RUN", fb);
        }
        // ink/fg: with INK_PF_FLASH_GQA=1|2|4 (sm_80+, one card) the read chunks do not use d_pf_* (105.05 MiB at M 512): no alloc here
        const bool fg_init = (ink_trace::fg_mode() > 0 && m.sm_cc >= 80 && !m.ls_active);
        if (fg_init && (ink_trace::fg_mode() == 2 || ink_trace::fg_mode() == 4)) d_fg_rel_T = dalloc<__half2>((size_t)24 * kInkRelExtent * 8u);   // ink/fg mode 2 and 4
        // ==== ink/pfdet: optional test VRAM filler (default 0 = no-op) before the pf_attn init check ===========================
        double pfdet_fill_mib_used = 0.0;   // ink/pfdet
        if (ink_trace::pfdet_fill_mib() > 0 || ink_trace::pfdet_target_free_mib() > 0) {   // ink/pfdet
            size_t vf0 = 0, vt0 = 0;
            INK_CK(ink_cuda_mem_info(&vf0, &vt0, m.primary_gpu));
            size_t fb = (size_t)ink_trace::pfdet_fill_mib() << 20;
            const size_t tgt_b = (size_t)ink_trace::pfdet_target_free_mib() << 20;
            if (tgt_b > 0 && vf0 > tgt_b) fb = vf0 - tgt_b;
            if (fb > 0) {
                if (cudaMalloc(&d_pfdet_fill, fb) == cudaSuccess) {
                    pfdet_fill_mib_used = (double)fb / 1048576.0;
                } else {
                    (void)cudaGetLastError();
                    d_pfdet_fill = nullptr;
                }
            }
            size_t vf1 = 0, vt1 = 0;
            (void)ink_cuda_mem_info(&vf1, &vt1, m.primary_gpu);
            char fbuf[256];
            std::snprintf(fbuf, sizeof(fbuf), "\"fill_mib\":%.2f,\"vf_before_mib\":%.2f,\"vf_after_mib\":%.2f,\"target_free_mib\":%d",
                          pfdet_fill_mib_used, (double)vf0 / 1048576.0, (double)vf1 / 1048576.0, ink_trace::pfdet_target_free_mib());
            ink_trace::pfdet_rec("FILL", fbuf);
        }
        if (ink_trace::pfdet()) {   // ink/pfdet (class A): choose the prefill attention path from static config ONLY, never vf
            const int cfg = ink_trace::pfdet_path_env();
            const bool tc_ok = (m.sm_cc >= 70 || m.sm_cc == 60);
            const bool msf2_gqa3 = ink_trace::msf2_pf_gqa3();   // ink/msf2 opt-in: gqa3 on the parent path too
            const bool want_tc = msf2_gqa3 ? false : ((cfg == 1) ? tc_ok : ((cfg == 2) ? false : (tc_ok && max_batch >= 128)));
            pfdet_path = want_tc ? 1 : 2;
            size_t vf_diag = 0, vt_diag = 0;
            (void)ink_cuda_mem_info(&vf_diag, &vt_diag, m.primary_gpu);   // telemetry only; never read for the path choice
            double need_mib = 0.0;
            if (pfdet_path == 1) need_mib = alloc_pf_attn_det(m.primary_gpu, d_pf_q, d_pf_k, d_pf_v, d_pf_p, d_pf_s, d_pf_o, d_pf_ot, d_pf_m, d_pf_l, pf_kv_cap);
            if (pfdet_failed) return;   // soft startup refusal: InkCudaBackend::init() cleans up and returns false
            char pbuf[448];
            std::snprintf(pbuf, sizeof(pbuf),
                          "\"path\":\"%s\",\"cfg_path\":%d,\"msf2_gqa3\":%d,\"sm_cc\":%d,\"max_batch\":%d,\"tree_cap\":%d,\"max_slots\":%d,"
                          "\"screen\":%d,\"kv_dev\":%d,\"kv_host\":%d,\"pf_kv_cap\":%d,\"need_mib\":%.2f,\"vf_init_mib\":%.2f,\"fill_mib\":%.2f",
                          pfdet_path == 1 ? "tc" : "gqa3", cfg, msf2_gqa3 ? 1 : 0, m.sm_cc, max_batch, tree_cap, max_slots,
                          m.unembed_screen.ready ? 1 : 0, kv_dev_ctx, kv_host_ctx, pf_kv_cap, need_mib,
                          (double)vf_diag / 1048576.0, pfdet_fill_mib_used);
            ink_trace::pfdet_rec("RUN", pbuf);
        } else   // ink/pfdet: off = the parent path below, byte for byte
        // Pre-allocate O(1)-VRAM Tensor Core prefill attention workspace (~114 MiB fixed forever!)
        if (m.sm_cc >= 60 && max_slots <= 4 && max_batch >= 128 && !fg_init) {   // ink/fg: !fg_init (true when the switch is off)
            size_t vf = 0, vt = 0;
            INK_CK(ink_cuda_mem_info(&vf, &vt, m.primary_gpu));
            if (!ink_trace::msf2_pf_gqa3() && vf > (320ull << 20)) ensure_pf_attn(kInkPfKvTile);   // ink/msf2: skip 105.05 MiB d_pf_* alloc when INK_MSF2_PF_GQA3=1
        }

        if (ink_trace::skva_mode() > 0) ink_skva::init_check();   // ink/skva: run self-check outside CUDA graph capture; after the prefill block, so the else of ink/pfdet keeps its binding
        if (m.ls_active) {
            use_cuda_graph = false;
            StageExec& s0 = ls_stages[0];
            s0.st = st; s0.cublas = cublas;
            INK_CK(cudaEventCreateWithFlags(&s0.ev_done, cudaEventDisableTiming));
            s0.d_cur = d_cur; s0.d_res = d_res; s0.d_bank_out = d_bank_out;
            for (int i = 0; i < 8; ++i) s0.d_blocks[i] = d_blocks[i];
            for (int i = 0; i < 4; ++i) s0.d_bank[i] = d_bank[i];
            s0.d_mixed = d_mixed; s0.d_msgs = d_msgs; s0.d_inp0 = d_inp0; s0.d_inp1 = d_inp1; s0.d_inp2 = d_inp2;
            s0.d_q = d_q; s0.d_k_raw = d_k_raw; s0.d_v_raw = d_v_raw; s0.d_k = d_k; s0.d_v = d_v; s0.d_r = d_r;
            s0.d_k_dyn = d_k_dyn; s0.d_v_dyn = d_v_dyn;
            s0.d_sinks = d_sinks; s0.d_gate_attn = d_gate_attn; s0.d_rel_table = d_rel_table;
            s0.d_attn_out = d_attn_out; s0.d_wo_raw = d_wo_raw; s0.d_wo_conv = d_wo_conv;
            s0.d_moe_in = d_moe_in; s0.d_moe_raw = d_moe_raw; s0.d_moe_conv = d_moe_conv;
            s0.d_ctrl_cat = d_ctrl_cat; s0.d_ctrl_gate = d_ctrl_gate; s0.d_ctrl_gain = d_ctrl_gain; s0.d_ctrl_forget = d_ctrl_forget;
            s0.d_attn_pm = d_attn_pm; s0.d_attn_pl = d_attn_pl; s0.d_attn_po = d_attn_po;
            s0.d_pf_q = d_pf_q; s0.d_pf_k = d_pf_k; s0.d_pf_v = d_pf_v; s0.d_pf_p = d_pf_p;
            s0.d_pf_s = d_pf_s; s0.d_pf_o = d_pf_o; s0.d_pf_ot = d_pf_ot; s0.d_pf_m = d_pf_m; s0.d_pf_l = d_pf_l;
            s0.pf_kv_cap = pf_kv_cap;
            s0.d_x_bf16 = d_x_bf16; s0.d_w_scratch = d_w_scratch;
            s0.d_slots = d_slots; s0.d_pos = d_pos;

            INK_CK(cudaHostAlloc(&h_ls_bounce, MB * kInkHidden * sizeof(float), cudaHostAllocPortable));
            INK_CK(cudaHostAlloc(&h_ls_meta_bounce, MB * sizeof(int32_t), cudaHostAllocPortable));

            for (int s = 1; s < m.n_stages; ++s) {
                INK_CK(cudaSetDevice(m.stage_gpu[s]));
                StageExec& se = ls_stages[s];
                INK_CK(cudaStreamCreate(&se.st));
                INK_CK(cudaEventCreateWithFlags(&se.ev_done, cudaEventDisableTiming));
                INK_CUBLAS_CK(cublasCreate(&se.cublas));
                INK_CUBLAS_CK(cublasSetStream(se.cublas, se.st));
                INK_CUBLAS_CK(cublasSetMathMode(se.cublas, CUBLAS_DEFAULT_MATH));
                se.d_cur = dalloc<float>(MB * kInkHidden);
                se.d_res = dalloc<float>(MB * kInkHidden);
                se.d_bank_out = dalloc<float>(MB * kInkHidden);
                for (int i = 0; i < 8; ++i) se.d_blocks[i] = dalloc<float>(MB * kInkHidden);
                for (int i = 0; i < 4; ++i) se.d_bank[i] = dalloc<float>(MB * kInkHidden);
                se.d_mixed = dalloc<float>(4 * MB * kInkHidden);
                se.d_msgs  = dalloc<float>(4 * MB * kInkHidden);
                se.d_inp0  = dalloc<float>(MB * kInkHidden);
                se.d_inp1  = dalloc<float>(MB * kInkHidden);
                se.d_inp2  = dalloc<float>(MB * kInkHidden);
                se.d_q     = dalloc<float>(MB * kInkQDim);
                se.d_k_raw = dalloc<float>(MB * kInkKVDim);
                se.d_v_raw = dalloc<float>(MB * kInkKVDim);
                se.d_k     = dalloc<float>(MB * kInkKVDim);
                se.d_v     = dalloc<float>(MB * kInkKVDim);
                se.d_r     = dalloc<float>(MB * kInkHeads * kInkDRel);
                se.d_k_dyn = dalloc<float>(MB * kInkKVHeads * 4);
                se.d_v_dyn = dalloc<float>(MB * kInkKVHeads * 4);
                se.d_sinks = dalloc<float>(MB * kInkHeads);
                se.d_gate_attn = dalloc<float>(MB * kInkQDim);
                se.d_rel_table = dalloc<float>(MB * kInkHeads * (kInkRelExtent + 1));
                se.d_attn_out  = dalloc<float>(MB * kInkQDim);
                se.d_wo_raw    = dalloc<float>(MB * kInkHidden);
                se.d_wo_conv   = dalloc<float>(MB * kInkHidden);
                se.d_moe_in    = dalloc<float>(MB * kInkHidden);
                se.d_moe_raw   = dalloc<float>(MB * kInkHidden);
                se.d_moe_conv  = dalloc<float>(MB * kInkHidden);
                se.d_ctrl_cat  = dalloc<float>(3ull * MB * 2 * kInkHidden);
                se.d_ctrl_gate = dalloc<float>(3ull * MB * kInkGateRank);
                se.d_ctrl_gain = dalloc<float>(MB * kInkHidden);
                se.d_ctrl_forget = dalloc<float>(MB * kInkHidden);
                se.d_attn_pm   = dalloc<float>(sp_cap * kInkHeads);
                se.d_attn_pl   = dalloc<float>(sp_cap * kInkHeads);
                se.d_attn_po   = dalloc<float>(sp_cap * kInkHeads * kInkHeadDim);
                se.d_x_bf16    = dalloc<__nv_bfloat16>(MB * std::max(kInkDsparkInter, std::max(kInkQDim, kInkHidden)));
                se.d_w_scratch = dalloc<__nv_bfloat16>((size_t)kInkDsparkInter * kInkHidden);
                se.d_slots     = dalloc<int32_t>(MB);
                se.d_pos       = dalloc<int32_t>(MB);
                se.ws.alloc(max_batch);
                if (ink_trace::pfdet() && pfdet_path == 1) {   // ink/pfdet: deterministic TC scratch on a secondary LS stage
                    (void)alloc_pf_attn_det(m.stage_gpu[s], se.d_pf_q, se.d_pf_k, se.d_pf_v, se.d_pf_p, se.d_pf_s, se.d_pf_o, se.d_pf_ot, se.d_pf_m, se.d_pf_l, se.pf_kv_cap);
                    if (pfdet_failed) { INK_CK(cudaSetDevice(m.primary_gpu)); return; }
                }
            }
            INK_CK(cudaSetDevice(m.primary_gpu));
        } else if (m.ep2_active && m.peer_gpu >= 0) {
            use_cuda_graph = false;
            INK_CK(cudaSetDevice(m.primary_gpu));
            INK_CK(cudaEventCreateWithFlags(&ev_moe_ready, cudaEventDisableTiming));
            d_peer_y_rx = dalloc<float>(MB * kInkHidden);
            INK_CK(cudaSetDevice(m.peer_gpu));
            INK_CK(cudaStreamCreateWithFlags(&peer_st, cudaStreamNonBlocking));
            INK_CK(cudaEventCreateWithFlags(&ev_peer_done, cudaEventDisableTiming));
            peer_ws.alloc(max_batch);
            d_peer_x = dalloc<float>(MB * kInkHidden);
            d_peer_y = dalloc<float>(MB * kInkHidden);
            INK_CK(cudaSetDevice(m.primary_gpu));
            if (!m.ep2_p2p) {
                INK_CK(cudaHostAlloc(&h_ep_x,   MB * kInkHidden * sizeof(float),   cudaHostAllocPortable));
                INK_CK(cudaHostAlloc(&h_ep_idx, MB * kInkTopK   * sizeof(int32_t), cudaHostAllocPortable));
                INK_CK(cudaHostAlloc(&h_ep_w,   MB * kInkTopK   * sizeof(float),   cudaHostAllocPortable));
                INK_CK(cudaHostAlloc(&h_ep_y,   MB * kInkHidden * sizeof(float),   cudaHostAllocPortable));
            }
        }
    }

    // one/b1e: the global K/V that VRAM cannot grow any further goes to mapped pinned host RAM. This is the block that ensure_global_kv_cap held inline,
    // moved into a function (as d5026839f kv_spill_tail) so the K/V in virtual memory can use it too. true: it did.
    bool kv_spill_tail(int new_cap, int old_cap, double ink_t5_t0, int ink_t5_graphs) {
                    if (kv_offload_mode >= 0 && kv_host_ctx == 0) {
                        const int hcap = new_cap - kv_dev_ctx;
                        if (hcap > 0) {
                            if (m.ls_active) {
                                for (int ss = 0; ss < m.n_stages; ++ss) {
                                    cudaSetDevice(m.stage_gpu[ss]);
                                    cudaStreamSynchronize(ls_stages[ss].st);
                                }
                            } else {
                                cudaSetDevice(m.primary_gpu);
                                cudaStreamSynchronize(st);
                            }
                            bool all_ok = true;
                            for (int v = 0; v < kInkVisits && all_ok; ++v) {
                                if (kv_desc[v].is_swa) continue;
                                const int ip = ink_visit_phys(v);
                                const int dev = m.ls_active ? m.stage_gpu[m.layer_owner[ip]] : m.primary_gpu;
                                cudaSetDevice(dev);
                                const InkKvDtype vdt = static_cast<InkKvDtype>(kv_desc[v].kv_fmt);   // ink/kvc1 v2
                                const size_t helems = (size_t)max_slots * hcap * kInkKVHeads * kInkHeadDim;
                                if (vdt == InkKvDtype::FP16) {
                                    all_ok = alloc_mapped_host<__half>(helems, host_kv_raw_k[v], kv_desc[v].h_k_f16)
                                          && alloc_mapped_host<__half>(helems, host_kv_raw_v[v], kv_desc[v].h_v_f16);
                                } else {
                                    const size_t v_b = (vdt == InkKvDtype::K8V4) ? (helems / 2u) : helems;
                                    const size_t sc_n = (size_t)max_slots * hcap * kInkKVHeads;
                                    all_ok = alloc_mapped_host<uint8_t>(helems, host_kv_raw_k[v], kv_desc[v].h_k_f8)
                                          && alloc_mapped_host<uint8_t>(v_b, host_kv_raw_v[v], kv_desc[v].h_v_f8)
                                          && alloc_mapped_host<float>(sc_n, host_kv_raw_ksc[v], kv_desc[v].h_k_sc)
                                          && alloc_mapped_host<float>(sc_n, host_kv_raw_vsc[v], kv_desc[v].h_v_sc);
                                }
                            }
                            cudaSetDevice(m.primary_gpu);
                            if (all_ok) {
                                for (int v = 0; v < kInkVisits; ++v) {
                                    if (kv_desc[v].is_swa) continue;
                                    kv_desc[v].dev_cap  = kv_dev_ctx;
                                    kv_desc[v].host_cap = hcap;
                                    kv_desc[v].cap_pos  = kv_dev_ctx + hcap;
                                }
                                INK_CK(cudaMemcpy(d_kv_desc_arr, kv_desc, sizeof(kv_desc), cudaMemcpyHostToDevice));
                                for (auto& e : graph_cache) if (e.exec) cudaGraphExecDestroy(e.exec);
                                graph_cache.clear();
                                kv_host_ctx = hcap;
                                kv_alloc_ctx = kv_dev_ctx + hcap;
                                std::fprintf(stderr, "[InkCUDA] Elastic global KV spilled to mapped host RAM: %d VRAM + %d host = %d tokens\n",
                                             kv_dev_ctx, kv_host_ctx, kv_alloc_ctx);
                                if (ink_trace::on()) ink_trace::t5("spill", -1, old_cap, kv_alloc_ctx, kv_dev_ctx, kv_host_ctx,
                                                                   ink_trace::now_ms() - ink_t5_t0, 0, ink_t5_graphs);
                                return true;
                            }
                            for (int v = 0; v < kInkVisits; ++v) if (!kv_desc[v].is_swa) free_host_kv_visit(v);
                        }
                    }
        return false;
    }

    // ==== one/b1e: the global K/V in virtual memory and the room the pool gives it (UB-T1; port of d5026839f + 52954a6a0). Region start. ====
    // The rules are core (one/core/one_kv.hpp: strata_kv_pool_*) and adapter data/flows (ink_pool_adapter.hpp: kv_nbuf, kv_bpp, kv_vmm_*). This region holds the CUDA calls.
    strata::ink::poolad::KvGate kv_gate() {   // the gates of the K/V in virtual memory (rules: ink_pool_adapter.hpp, host-tested)
        strata::ink::poolad::KvGate g;
        g.pool_active = m.elastic_sec4.active();
        g.slots = max_slots;
        g.ls_active = m.ls_active;
        g.ep2_active = m.ep2_active;
        g.kv_offload_mode = kv_offload_mode;
        g.n_host_experts = (int)m.n_host_experts;
        g.e2_want = m.e2_want;
        g.kvc1 = ink_trace::kvc1();
        g.kvoc = ink_trace::kvoc();
        if (g.pool_active) { INK_CK(cudaSetDevice(m.primary_gpu)); g.vmm_ok = strata::core::vmm_available(); }   // the parent run (pool off) asks the driver nothing
        return g;
    }
    int kv_vmm_nbuf() const { return strata::ink::poolad::kv_nbuf((int)kv_dtype); }
    size_t kv_vmm_bpp(int b) const { return (size_t)strata::ink::poolad::kv_bpp((int)kv_dtype, b, kInkKVHeads, kInkHeadDim); }
    // physical memory for positions [0, upto_pos) of every buffer of visit v (whole chunks of the driver's granularity). The chunks the K/V gave back
    // (the donor list of the pool) are taken first. false: the card has no more.
    bool kv_vmm_map(int v, int upto_pos) {
        const uint64_t g = strata::core::vmm_granularity();
        if (g == 0) return false;
        for (int b = 0; b < kv_vmm_nbuf(); ++b) {
            const int64_t nch = strata::ink::poolad::kv_vmm_chunks_for(upto_pos, kv_vmm_buf[v][b].bpp, g);
            if (!kv_vmm_buf[v][b].r.map_range(0, nch, [this] { return m.elastic_sec4.take_donated_chunk(); })) return false;
        }
        return true;
    }
    bool kv_vmm_map_all(int upto_pos) {
        cudaSetDevice(m.primary_gpu);
        for (int v = 0; v < kInkVisits; ++v) {
            if (kv_desc[v].is_swa) continue;
            if (!kv_vmm_map(v, upto_pos)) return false;
        }
        return true;
    }
    void kv_vmm_publish(int cap) {   // the new capacity into the descriptors the kernels read; the pointers did not move
        for (int v = 0; v < kInkVisits; ++v) {
            if (kv_desc[v].is_swa) continue;
            kv_desc[v].cap_pos = cap;
            kv_desc[v].dev_cap = cap;
        }
        cudaSetDevice(m.primary_gpu);
        INK_CK(cudaMemcpy(d_kv_desc_arr, kv_desc, sizeof(kv_desc), cudaMemcpyHostToDevice));
        drop_all_graphs();
        kv_dev_ctx = cap;
        kv_alloc_ctx = cap;
    }
    // chunks the global K/V still has to map to hold `pos` positions
    int64_t kv_vmm_missing_chunks(int pos) const {
        const uint64_t g = strata::core::vmm_granularity();
        int64_t missing = 0;
        if (g == 0) return 0;
        for (int v = 0; v < kInkVisits; ++v) {
            if (kv_desc[v].is_swa) continue;
            for (int b = 0; b < kv_vmm_nbuf(); ++b) {
                const int64_t want_c = strata::ink::poolad::kv_vmm_chunks_for(pos, kv_vmm_buf[v][b].bpp, g);
                const int64_t cur_c = kv_vmm_buf[v][b].r.mapped_count();
                if (want_c > cur_c) missing += want_c - cur_c;
            }
        }
        return missing;
    }
    // Room for `pos` positions: the chunks the K/V gave back and what the card has free above the floor first, then the coldest experts. false: not enough.
    bool elastic_make_room(int pos) {
        namespace pa = strata::ink::poolad;
        const uint64_t g = strata::core::vmm_granularity();
        size_t vf = 0, vt = 0;
        const bool have_mem = m.elastic_sec4.active() && ink_cuda_mem_info(&vf, &vt, m.primary_gpu) == cudaSuccess;
        return pa::kv_make_room(m.elastic_sec4.active(), g, have_mem, (uint64_t)vf, (int64_t)m.elastic_sec4.donated_chunk_count(), pos,
            [this](int p) { return kv_vmm_missing_chunks(p); },
            [&](int64_t need) -> int64_t {
                const int64_t got = m.reclaim_experts_for_kv(need, st);
                if (got > 0) {
                    drop_all_graphs();   // the table of experts and which layers have cold ones changed: the graphs are captured again
                    strata_kv_pool_note((long long)got, (long long)m.n_vram_experts, (long long)m.n_host_experts);
                    std::fprintf(stderr, "[one-place] %lld chunks (%.1f MiB) of the coldest experts went to the K/V: %zu of %d experts stay on the card, %zu on the host\n",
                                 (long long)got, (double)(got * (int64_t)g) / 1048576.0, m.n_vram_experts, m.man.c.n_phys * m.man.c.n_experts, m.n_host_experts);
                }
                return got;
            });
    }
    // growth without a copy: map more physical memory behind the same addresses (the rule: ink_pool_adapter.hpp kv_grow, host-tested). When even the request
    // itself does not fit the tail goes to host RAM (kv_spill_tail; t0 and graphs only feed its T5 trace line).
    bool kv_vmm_grow(int old_cap, int new_cap, int needed_pos, double t5_t0, int t5_graphs) {
        int target = new_cap;
        const bool ok = strata::ink::poolad::kv_grow(old_cap, new_cap, needed_pos, max_ctx,
            [this](int p) { return elastic_make_room(p); },
            [this](int p) { return kv_vmm_map_all(p); },
            [this](int c) { kv_vmm_publish(c); },
            [&]() { return kv_spill_tail(new_cap, old_cap, t5_t0, t5_graphs); }, &target);
        if (ok && kv_vmm && kv_host_ctx == 0)
            std::fprintf(stderr, "[InkCUDA] Elastic global KV grown (virtual memory, no copy): %d -> %d tokens (max_ctx=%d)\n", old_cap, target, max_ctx);
        return ok;
    }
    // A conversation ended (the slot is reset) and experts are off the card: the K/V goes back to its start size and the chunks it frees take the experts back.
    void kv_vmm_trim_and_regrow_experts(int keep_pos = 8192) {
        if (!kv_vmm || max_slots != 1 || kv_host_ctx > 0 || !m.elastic_sec4.active() || !m.elastic_armed || m.n_host_experts == 0) return;
        const int target = strata::ink::poolad::kv_vmm_trim_target(kv_dev_ctx, keep_pos);
        if (target >= kv_dev_ctx) return;
        const uint64_t g = strata::core::vmm_granularity();
        if (g == 0) return;
        cudaSetDevice(m.primary_gpu);
        cudaDeviceSynchronize();
        const int64_t returned = strata::ink::poolad::kv_trim_unmap(target, g, kInkVisits, kv_vmm_nbuf(),
            [this](int v, int b) -> KvVmmBuf* { return kv_desc[v].is_swa ? nullptr : &kv_vmm_buf[v][b]; },
            [this](strata::core::VmmChunk h) { m.elastic_sec4.donate_chunk(h); });
        kv_vmm_publish(target);
        if (returned > 0) {
            const int64_t regrown = m.regrow_experts_from_donated(st);
            drop_all_graphs();
            strata_kv_pool_note(0, (long long)m.n_vram_experts, (long long)m.n_host_experts);
            std::fprintf(stderr, "[one-place] context ended: K/V back to %d tokens, %lld chunks went back to the experts (%zu on the card, %zu on the host)\n",
                         target, (long long)regrown, m.n_vram_experts, m.n_host_experts);
        }
    }
    // STRATA_ONE_KV_PREALLOC=1 (old STRATA_INK_KV_PREALLOC=1; d5026839f + 52954a6a0): map the whole max_ctx at start-up; false: it does not fit.
    bool kv_prealloc_all() {
        const int old_cap = kv_alloc_ctx;
        bool did_map = false;
        const bool ok = strata::ink::poolad::kv_prealloc(kv_vmm, old_cap, max_ctx,
            [this](int p) { return elastic_make_room(p); },
            [this](int p) { return kv_vmm_map_all(p); },
            [this](int c) { kv_vmm_publish(c); }, &did_map);
        if (ok && did_map)
            std::fprintf(stderr, "[InkCUDA] kv-prealloc: global K/V mapped for the whole context: %d -> %d tokens\n", old_cap, max_ctx);
        return ok;
    }
    // ==== one/b1e: region end. ====

    // Elastic Global KV Cache Growth: starts compact (4K..8K) and grows in 8K-token chunks up to max_ctx!
    // Returns false cleanly if VRAM is exhausted (NEVER aborts with exit(3)!).
    bool ensure_global_kv_cap(int needed_pos) {
        if (needed_pos <= kv_alloc_ctx) return true;
        if (needed_pos > max_ctx) return false;
        const int old_cap = kv_alloc_ctx;
        const double ink_t5_t0 = ink_trace::on() ? ink_trace::now_ms() : 0.0;   // ink/trace T5
        const int ink_t5_graphs = (int)graph_cache.size();
        int new_cap = std::min(max_ctx, std::max(needed_pos, ((old_cap + 8191) / 8192 + 1) * 8192));
        new_cap = std::min(max_ctx, ((new_cap + 63) & ~63));
        if (kv_vmm) return kv_host_ctx == 0 ? kv_vmm_grow(old_cap, new_cap, needed_pos, ink_t5_t0, ink_t5_graphs) : false;   // one/b1e: a spilled K/V (host tail) never grows again

        size_t per_pos_all_g = 0;   // ink/kvc1 v3: live per-visit global KV bytes/pos sum (for T5 grow accounting)
        for (int v = 0; v < kInkVisits; ++v) {
            if (!kv_desc[v].is_swa) per_pos_all_g += kv_bytes_per_visit_pos(static_cast<InkKvDtype>(kv_desc[v].kv_fmt));
        }
        for (int s = 0; s < (m.ls_active ? m.n_stages : 1); ++s) {
            int n_glob_s = 0;
            size_t stage_pos_b = 0;   // ink/kvc1 v3: live per-visit kv_fmt byte sum
            for (int v = 0; v < kInkVisits; ++v) {
                const int ip = ink_visit_phys(v);
                if (!m.man.c.is_swa[ip] && (!m.ls_active || m.layer_owner[ip] == s)) {
                    ++n_glob_s;
                    stage_pos_b += kv_bytes_per_visit_pos(static_cast<InkKvDtype>(kv_desc[v].kv_fmt));
                }
            }
            if (n_glob_s == 0) continue;
            size_t vf = 0, vt = 0;
            const int dev = m.ls_active ? m.stage_gpu[s] : m.primary_gpu;
            if (ink_cuda_mem_info(&vf, &vt, dev) != cudaSuccess) return false;
            const size_t floor_b = 256ull << 20;
            const size_t need_b = (size_t)max_slots * new_cap * stage_pos_b;
            if (vf <= floor_b + need_b) {
                const int tight_cap = std::min(max_ctx, ((needed_pos + 255) & ~255));
                const size_t tight_b = (size_t)max_slots * tight_cap * stage_pos_b;
                if (vf <= floor_b + tight_b) {
                    // VRAM cannot grow global KV further: seamlessly spill tail [kv_dev_ctx..new_cap-1] into mapped pinned host RAM (kv_spill_tail)!
                    if (kv_spill_tail(new_cap, old_cap, ink_t5_t0, ink_t5_graphs)) return true;
                    return false;
                }
                new_cap = std::min(new_cap, tight_cap);
            }
        }

        if (m.ls_active) {
            for (int s = 0; s < m.n_stages; ++s) {
                cudaSetDevice(m.stage_gpu[s]);
                cudaStreamSynchronize(ls_stages[s].st);
            }
        } else {
            cudaSetDevice(m.primary_gpu);
            cudaStreamSynchronize(st);
        }

        for (int v = 0; v < kInkVisits; ++v) {
            if (kv_desc[v].is_swa) continue;
            const int ip = ink_visit_phys(v);
            const int s  = m.ls_active ? m.layer_owner[ip] : 0;
            const int dev = m.ls_active ? m.stage_gpu[s] : m.primary_gpu;
            cudaStream_t vst = m.ls_active ? ls_stages[s].st : st;
            cudaSetDevice(dev);

            const size_t old_slot_el = (size_t)old_cap * kInkKVHeads * kInkHeadDim;
            const size_t new_slot_el = (size_t)new_cap * kInkKVHeads * kInkHeadDim;
            const size_t new_tot_el  = (size_t)max_slots * new_slot_el;

            const InkKvDtype vdt = static_cast<InkKvDtype>(kv_desc[v].kv_fmt);   // ink/kvc1 v2: live per-visit format
            if (vdt == InkKvDtype::FP16) {
                __half *nk = nullptr, *nv = nullptr;
                if (cudaMalloc(&nk, new_tot_el * sizeof(__half)) != cudaSuccess ||
                    cudaMalloc(&nv, new_tot_el * sizeof(__half)) != cudaSuccess) {
                    if (nk) cudaFree(nk);
                    if (nv) cudaFree(nv);
                    cudaGetLastError();
                    cudaSetDevice(m.primary_gpu);
                    return false;
                }
                for (int sl = 0; sl < max_slots; ++sl) {
                    cudaMemcpyAsync(nk + (size_t)sl * new_slot_el, kv_desc[v].k_f16 + (size_t)sl * old_slot_el,
                                    old_slot_el * sizeof(__half), cudaMemcpyDeviceToDevice, vst);
                    cudaMemcpyAsync(nv + (size_t)sl * new_slot_el, kv_desc[v].v_f16 + (size_t)sl * old_slot_el,
                                    old_slot_el * sizeof(__half), cudaMemcpyDeviceToDevice, vst);
                }
                cudaStreamSynchronize(vst);
                cudaFree(kv_desc[v].k_f16);
                cudaFree(kv_desc[v].v_f16);
                kv_desc[v].k_f16 = nk;
                kv_desc[v].v_f16 = nv;
            } else {
                const bool v4 = (vdt == InkKvDtype::K8V4);
                const size_t old_v_b = v4 ? (old_slot_el / 2u) : old_slot_el;
                const size_t new_v_b = v4 ? (new_slot_el / 2u) : new_slot_el;
                const size_t old_sc  = (size_t)old_cap * kInkKVHeads;
                const size_t new_sc  = (size_t)new_cap * kInkKVHeads;
                uint8_t *nk = nullptr, *nv = nullptr;
                float *nks = nullptr, *nvs = nullptr;
                if (cudaMalloc(&nk, new_tot_el) != cudaSuccess ||
                    cudaMalloc(&nv, (size_t)max_slots * new_v_b) != cudaSuccess ||
                    cudaMalloc(&nks, (size_t)max_slots * new_sc * sizeof(float)) != cudaSuccess ||
                    cudaMalloc(&nvs, (size_t)max_slots * new_sc * sizeof(float)) != cudaSuccess) {
                    if (nk) cudaFree(nk); if (nv) cudaFree(nv);
                    if (nks) cudaFree(nks); if (nvs) cudaFree(nvs);
                    cudaGetLastError();
                    cudaSetDevice(m.primary_gpu);
                    return false;
                }
                for (int sl = 0; sl < max_slots; ++sl) {
                    cudaMemcpyAsync(nk + (size_t)sl * new_slot_el, kv_desc[v].k_f8 + (size_t)sl * old_slot_el,
                                    old_slot_el, cudaMemcpyDeviceToDevice, vst);
                    cudaMemcpyAsync(nv + (size_t)sl * new_v_b, kv_desc[v].v_f8 + (size_t)sl * old_v_b,
                                    old_v_b, cudaMemcpyDeviceToDevice, vst);
                    cudaMemcpyAsync(nks + (size_t)sl * new_sc, kv_desc[v].k_sc + (size_t)sl * old_sc,
                                    old_sc * sizeof(float), cudaMemcpyDeviceToDevice, vst);
                    cudaMemcpyAsync(nvs + (size_t)sl * new_sc, kv_desc[v].v_sc + (size_t)sl * old_sc,
                                    old_sc * sizeof(float), cudaMemcpyDeviceToDevice, vst);
                }
                cudaStreamSynchronize(vst);
                cudaFree(kv_desc[v].k_f8); cudaFree(kv_desc[v].v_f8);
                cudaFree(kv_desc[v].k_sc); cudaFree(kv_desc[v].v_sc);
                kv_desc[v].k_f8 = nk; kv_desc[v].v_f8 = nv;
                kv_desc[v].k_sc = nks; kv_desc[v].v_sc = nvs;
            }
            kv_desc[v].cap_pos = new_cap;
            kv_desc[v].dev_cap = new_cap;
        }
        cudaSetDevice(m.primary_gpu);
        INK_CK(cudaMemcpy(d_kv_desc_arr, kv_desc, sizeof(kv_desc), cudaMemcpyHostToDevice));
        for (auto& e : graph_cache) if (e.exec) cudaGraphExecDestroy(e.exec);
        graph_cache.clear();
        kv_dev_ctx = new_cap;
        kv_alloc_ctx = new_cap;
        std::fprintf(stderr, "[InkCUDA] Elastic global KV grown: %d -> %d tokens (max_ctx=%d)\n", old_cap, new_cap, max_ctx);
        if (ink_trace::on()) ink_trace::t5("grow", -1, old_cap, new_cap, kv_dev_ctx, kv_host_ctx, ink_trace::now_ms() - ink_t5_t0,
                                           (long long)max_slots * old_cap * (long long)per_pos_all_g, ink_t5_graphs);   // ink/kvc1 v3
        return true;
    }

    void reset_slot(int slot) {
        if (slot == 0 && max_slots == 1 && kv_vmm && m.elastic_sec4.active() && kv_dev_ctx > 8192) kv_vmm_trim_and_regrow_experts(8192);   // one/b1e: the K/V goes back, the experts return
        constexpr int c_off[4] = {0, kInkKVDim, 2 * kInkKVDim, 2 * kInkKVDim + kInkHidden};
        constexpr int c_len[4] = {kInkKVDim, kInkKVDim, kInkHidden, kInkHidden};
        for (int v = 0; v < kInkVisits; ++v) {
            const int ip = ink_visit_phys(v);
            const int s = m.ls_active ? m.layer_owner[ip] : 0;
            if (m.ls_active) cudaSetDevice(m.stage_gpu[s]);
            cudaStream_t vst = m.ls_active ? ls_stages[s].st : st;
            for (int st_i = 0; st_i < 4; ++st_i) {
                float* p = d_sconv_pool[v] + (size_t)c_off[st_i] * 3 * max_slots + (size_t)slot * 3 * c_len[st_i];
                INK_CK(cudaMemsetAsync(p, 0, (size_t)3 * c_len[st_i] * sizeof(float), vst));
            }
        }
        if (m.ls_active) cudaSetDevice(m.stage_gpu[cur_stage]);
    }

    void ensure_logits(int M) {
        if (M <= logits_cap) return;
        INK_CK(cudaStreamSynchronize(st));
        if (d_logits) INK_CK(cudaFree(d_logits));
        logits_cap = M;
        d_logits = dalloc<float>((size_t)logits_cap * m.man.c.vocab_unpadded);
    }

    // ---- High-Speed Rank-64 Loop Controller + RMSNorm Dispatcher (100x faster than single-CTA!) ----
    void run_loop_control_norm(
        const float* cur, const float* msg,
        const float* w_down, const float* w_gain, const float* w_forget,
        const float* norm_w, float* out, int M,
        bool cat_ready = false, bool exact_fp32 = false,
        InkQ8_1_G64* out_q8 = nullptr) {   // ink/normq8: optional fused Q8_1_G64 output beside F32
        constexpr int D = kInkHidden;
        constexpr int D2 = 2 * D;
        if (ink_trace::msf() && exact_fp32 && M > 16) {   // ink/msf (v8 c: msf gate): slice M in 17..32 into two exact <=16 halves (never mc == 1)
            const int c0 = M / 2;
            run_loop_control_norm(cur, msg, w_down, w_gain, w_forget, norm_w, out, c0, false, true, out_q8);
            run_loop_control_norm(cur + (size_t)c0 * D, msg + (size_t)c0 * D, w_down, w_gain, w_forget, norm_w, out + (size_t)c0 * D, M - c0, false, true,
                                  out_q8 ? (out_q8 + (size_t)c0 * (D / 64)) : nullptr);
            return;
        }
        if (!cat_ready) k_ink_ctrl_cat_rms<<<M, 256, 0, st>>>(cur, msg, d_ctrl_cat, M, D);
        if (M <= 16) {
            if (ink_trace::ctrlf_on()) ink_trace::ctrlf_ran(2, M);   // ink/ctrlf
            if (!m.ctrl_fp16 && ink_trace::rm_ctl()) {   // ink/rm (class A): the gate, the blend and the norm of this row in one launch
                ink_trace::rm_ran(1);
                k_ink_rm_ctrl_smallM<<<M, 256, 0, st>>>(d_ctrl_cat, w_down, w_gain, w_forget, cur, msg, norm_w, out, M, D);
                return;
            }
            if (m.ctrl_fp16) {   // ink/ctrl16 (class B): FP16 controller weights, 2x less DRAM
                ink_ctrl16::down_apply_smallM(
                    d_ctrl_cat, cur, msg,
                    reinterpret_cast<const __half*>(w_down), reinterpret_cast<const __half*>(w_gain), reinterpret_cast<const __half*>(w_forget),
                    d_ctrl_gate, out, M, D, D2, m.ctrl16_res, st);
            } else if (M == 1) {
                if (ink_trace::ctrlf_on()) k_ink_ctrl_down_sb<1><<<kInkGateRank, 256, 0, st>>>(d_ctrl_cat, w_down, d_ctrl_gate, M, D2); else   // ink/ctrlf
                k_ink_ctrl_down_smallM<1><<<kInkGateRank, 256, 0, st>>>(d_ctrl_cat, w_down, d_ctrl_gate, M, D2);
                k_ink_ctrl_apply_smallM<1><<<D / 16, 256, 0, st>>>(cur, msg, d_ctrl_gate, w_gain, w_forget, out, M, D);
            } else if (M <= 4) {
                if (ink_trace::ctrlf_on()) k_ink_ctrl_down_sb<4><<<kInkGateRank, 256, 0, st>>>(d_ctrl_cat, w_down, d_ctrl_gate, M, D2); else   // ink/ctrlf
                k_ink_ctrl_down_smallM<4><<<kInkGateRank, 256, 0, st>>>(d_ctrl_cat, w_down, d_ctrl_gate, M, D2);
                k_ink_ctrl_apply_smallM<4><<<D / 16, 256, 0, st>>>(cur, msg, d_ctrl_gate, w_gain, w_forget, out, M, D);
            } else if (M <= 8) {
                if (ink_trace::ctrlf_on()) k_ink_ctrl_down_sb<8><<<kInkGateRank, 256, 0, st>>>(d_ctrl_cat, w_down, d_ctrl_gate, M, D2); else   // ink/ctrlf
                k_ink_ctrl_down_smallM<8><<<kInkGateRank, 256, 0, st>>>(d_ctrl_cat, w_down, d_ctrl_gate, M, D2);
                k_ink_ctrl_apply_smallM<8><<<D / 16, 256, 0, st>>>(cur, msg, d_ctrl_gate, w_gain, w_forget, out, M, D);
            } else {
                if (ink_trace::ctrlf_on()) k_ink_ctrl_down_sb<16><<<kInkGateRank, 256, 0, st>>>(d_ctrl_cat, w_down, d_ctrl_gate, M, D2); else   // ink/ctrlf
                k_ink_ctrl_down_smallM<16><<<kInkGateRank, 256, 0, st>>>(d_ctrl_cat, w_down, d_ctrl_gate, M, D2);
                k_ink_ctrl_apply_smallM<16><<<D / 16, 256, 0, st>>>(cur, msg, d_ctrl_gate, w_gain, w_forget, out, M, D);
            }
            if (norm_w) {
                if (out_q8 != nullptr) ink_normq8::rms_norm(out, norm_w, out, out_q8, M, D, st);   // ink/normq8 (class A)
                else k_ink_rms_norm<<<M, 256, 0, st>>>(out, norm_w, out, nullptr, M, D);
            }
        } else {
            const float alpha = 1.0f, beta = 0.0f;
            if (m.ctrl_fp16) {   // ink/ctrl16 (class B): weights are already FP16 in d_trunk -> direct cuBLAS CUDA_R_16F
                __half* x_h = reinterpret_cast<__half*>(d_x_bf16);
                const size_t nx_d = (size_t)M * D2;
                k_ink_f32_to_fp16<<<(nx_d + 255) / 256, 256, 0, st>>>(d_ctrl_cat, x_h, nx_d);
                INK_CUBLAS_CK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N, kInkGateRank, M, D2, &alpha,
                    reinterpret_cast<const __half*>(w_down), CUDA_R_16F, D2, x_h, CUDA_R_16F, D2, &beta,
                    d_ctrl_gate, CUDA_R_32F, kInkGateRank, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                const size_t nx_g = (size_t)M * kInkGateRank;
                k_ink_f32_to_fp16<<<(nx_g + 255) / 256, 256, 0, st>>>(d_ctrl_gate, x_h, nx_g);
                INK_CUBLAS_CK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N, D, M, kInkGateRank, &alpha,
                    reinterpret_cast<const __half*>(w_gain), CUDA_R_16F, kInkGateRank, x_h, CUDA_R_16F, kInkGateRank, &beta,
                    d_ctrl_gain, CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                INK_CUBLAS_CK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N, D, M, kInkGateRank, &alpha,
                    reinterpret_cast<const __half*>(w_forget), CUDA_R_16F, kInkGateRank, x_h, CUDA_R_16F, kInkGateRank, &beta,
                    d_ctrl_forget, CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            } else if (!exact_fp32 && m.sm_cc >= 70 && m.sm_cc < 80) {
                // Volta sm_70 (V100) / Turing sm_75 (2080 Ti): 125 TFLOPS FP16 TC for loop controller GEMMs (4x faster than FP32!)
                __half* x_h = reinterpret_cast<__half*>(d_x_bf16);
                __half* w_h = reinterpret_cast<__half*>(d_w_scratch);
                const size_t nx_d = (size_t)M * D2;
                const size_t nw_d = (size_t)kInkGateRank * D2;
                k_ink_f32_to_fp16<<<(nx_d + 255) / 256, 256, 0, st>>>(d_ctrl_cat, x_h, nx_d);
                k_ink_f32_to_fp16<<<(nw_d + 255) / 256, 256, 0, st>>>(w_down, w_h, nw_d);
                INK_CUBLAS_CK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N, kInkGateRank, M, D2, &alpha,
                    w_h, CUDA_R_16F, D2, x_h, CUDA_R_16F, D2, &beta,
                    d_ctrl_gate, CUDA_R_32F, kInkGateRank, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                const size_t nx_g = (size_t)M * kInkGateRank;
                const size_t nw_g = (size_t)D * kInkGateRank;
                k_ink_f32_to_fp16<<<(nx_g + 255) / 256, 256, 0, st>>>(d_ctrl_gate, x_h, nx_g);
                k_ink_f32_to_fp16<<<(nw_g + 255) / 256, 256, 0, st>>>(w_gain, w_h, nw_g);
                INK_CUBLAS_CK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N, D, M, kInkGateRank, &alpha,
                    w_h, CUDA_R_16F, kInkGateRank, x_h, CUDA_R_16F, kInkGateRank, &beta,
                    d_ctrl_gain, CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                k_ink_f32_to_fp16<<<(nw_g + 255) / 256, 256, 0, st>>>(w_forget, w_h, nw_g);
                INK_CUBLAS_CK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N, D, M, kInkGateRank, &alpha,
                    w_h, CUDA_R_16F, kInkGateRank, x_h, CUDA_R_16F, kInkGateRank, &beta,
                    d_ctrl_forget, CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            } else {
                const cublasComputeType_t ctype = (!exact_fp32 && m.sm_cc >= 80) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
                INK_CUBLAS_CK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N, kInkGateRank, M, D2, &alpha,
                    w_down, CUDA_R_32F, D2, d_ctrl_cat, CUDA_R_32F, D2, &beta,
                    d_ctrl_gate, CUDA_R_32F, kInkGateRank, ctype, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                INK_CUBLAS_CK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N, D, M, kInkGateRank, &alpha,
                    w_gain, CUDA_R_32F, kInkGateRank, d_ctrl_gate, CUDA_R_32F, kInkGateRank, &beta,
                    d_ctrl_gain, CUDA_R_32F, D, ctype, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                INK_CUBLAS_CK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N, D, M, kInkGateRank, &alpha,
                    w_forget, CUDA_R_32F, kInkGateRank, d_ctrl_gate, CUDA_R_32F, kInkGateRank, &beta,
                    d_ctrl_forget, CUDA_R_32F, D, ctype, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
            k_ink_ctrl_blend_norm<<<M, 256, 0, st>>>(cur, msg, d_ctrl_gain, d_ctrl_forget, norm_w, out, M, D);
        }
    }

    // ---- Cross-Architecture cuBLAS GEMM for BF16 weights: sm_80+ native BF16 TC, sm_70/75 FP16 TC, sm_60/61 FP32 ----
    // When w_is_scratch==true, caller placed BF16 weights at d_w_scratch (or at d_w_scratch + 2*(cap/3) when sm_cc < 70).
    void gemm_bf16_compat(const __nv_bfloat16* W_bf16, const float* X, float* Y, int M, int N, int K,
                          int ldY, bool reuse_x, bool w_is_scratch) {
        const float alpha = 1.0f, beta = 0.0f;
        const int cur_cc = m.ls_active ? m.stage_cc[cur_stage] : m.sm_cc;
        if (cur_cc >= 80) {
            if (!reuse_x) {
                const size_t nx = (size_t)M * K;
                k_ink_f32_to_bf16<<<((nx + 3) / 4 + 255) / 256, 256, 0, st>>>(X, d_x_bf16, nx);
            }
            INK_CUBLAS_CK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                N, M, K, &alpha,
                W_bf16, CUDA_R_16BF, K,
                d_x_bf16, CUDA_R_16BF, K,
                &beta, Y, CUDA_R_32F, ldY,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else if (cur_cc >= 70) {
            __half* x_fp16 = reinterpret_cast<__half*>(d_x_bf16);
            if (!reuse_x) {
                const size_t nx = (size_t)M * K;
                k_ink_f32_to_fp16<<<(nx + 255) / 256, 256, 0, st>>>(X, x_fp16, nx);
            }
            const size_t cap = (size_t)kInkDsparkInter * kInkHidden;
            if (w_is_scratch) {
                const size_t nw = (size_t)N * K;
                __half* w_fp16 = reinterpret_cast<__half*>(d_w_scratch);
                k_ink_bf16_to_fp16<<<(nw + 255) / 256, 256, 0, st>>>(W_bf16, w_fp16, nw);
                cublasStatus_t st_fp16 = cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    N, M, K, &alpha,
                    w_fp16, CUDA_R_16F, K,
                    x_fp16, CUDA_R_16F, K,
                    &beta, Y, CUDA_R_32F, ldY,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st_fp16 != CUBLAS_STATUS_SUCCESS) {
                    INK_CUBLAS_CK(cublasGemmEx(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        N, M, K, &alpha,
                        w_fp16, CUDA_R_16F, K,
                        x_fp16, CUDA_R_16F, K,
                        &beta, Y, CUDA_R_32F, ldY,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                }
            } else {
                const int tile_n = std::min(N, (int)(cap / (size_t)K));
                __half* w_fp16 = reinterpret_cast<__half*>(d_w_scratch);
                for (int n0 = 0; n0 < N; n0 += tile_n) {
                    const int nt = std::min(tile_n, N - n0);
                    const size_t nw = (size_t)nt * K;
                    k_ink_bf16_to_fp16<<<(nw + 255) / 256, 256, 0, st>>>(W_bf16 + (size_t)n0 * K, w_fp16, nw);
                    INK_CUBLAS_CK(cublasGemmEx(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        nt, M, K, &alpha,
                        w_fp16, CUDA_R_16F, K,
                        x_fp16, CUDA_R_16F, K,
                        &beta, Y + n0, CUDA_R_32F, ldY,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                }
            }
        } else {
            const size_t cap = (size_t)kInkDsparkInter * kInkHidden;
            const size_t max_elems = cap / 3;
            float* w_f32 = reinterpret_cast<float*>(d_w_scratch);
            if (w_is_scratch) {
                const size_t nw = (size_t)N * K;
                k_ink_bf16_to_f32<<<(nw + 255) / 256, 256, 0, st>>>(W_bf16, w_f32, nw);
                INK_CUBLAS_CK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    N, M, K, &alpha,
                    w_f32, CUDA_R_32F, K,
                    X, CUDA_R_32F, K,
                    &beta, Y, CUDA_R_32F, ldY,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            } else {
                const int tile_n = std::min(N, (int)(max_elems / (size_t)K));
                for (int n0 = 0; n0 < N; n0 += tile_n) {
                    const int nt = std::min(tile_n, N - n0);
                    const size_t nw = (size_t)nt * K;
                    k_ink_bf16_to_f32<<<(nw + 255) / 256, 256, 0, st>>>(W_bf16 + (size_t)n0 * K, w_f32, nw);
                    INK_CUBLAS_CK(cublasGemmEx(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        nt, M, K, &alpha,
                        w_f32, CUDA_R_32F, K,
                        X, CUDA_R_32F, K,
                        &beta, Y + n0, CUDA_R_32F, ldY,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                }
            }
        }
    }

    // ---- Dense linear projection helper: Y[M, N] = X[M, K] @ W[N, K]^T ----
    void linear_multi(const std::string* names, float* const* Ys, int count, const float* X, int M, bool exact_fp32_x = false, const InkQ8_1_G64* preq_x = nullptr) {   // ink/normq8
        if (count <= 0) return;
        if (ink_trace::msf() && exact_fp32_x && M > 16) {   // ink/msf (v8 c: msf gate): preserve exact <=16 GEMV bits for M in 17..32 (split >= 8)
            const int K0 = (int)m.tinfo(names[0]).cols();
            const int c0 = M / 2;
            float* ys1[5] = {};
            for (int i = 0; i < count; ++i) ys1[i] = Ys[i] + (size_t)c0 * (size_t)m.tinfo(names[i]).rows();
            linear_multi(names, Ys, count, X, c0, true);
            linear_multi(names, ys1, count, X + (size_t)c0 * K0, M - c0, true);
            return;
        }
        const auto& ti0 = m.tinfo(names[0]);
        const int K = (int)ti0.cols();
        const int cur_cc = m.ls_active ? m.stage_cc[cur_stage] : m.sm_cc;
        const bool cur_attn_fp16 = m.ls_active ? m.stage_trunk_attn_fp16[cur_stage] : m.trunk_attn_fp16;
        const bool is_fp16 = cur_attn_fp16 && (names[0].find(".attn.") != std::string::npos);
        const int bf16_gemv_max = is_fp16 ? 3 : ((exact_fp32_x || cur_cc < 80) ? 16 : 7);
        bool can_fuse = (count <= 5) && ((ti0.fmt == FMT_BF16 && M <= bf16_gemv_max) || (ti0.fmt == FMT_Q8ROW && M <= 16));
        InkMultiProj mp{};
        mp.count = count;
        mp.cumN[0] = 0;
        for (int i = 0; i < count; ++i) {
            const auto& ti = m.tinfo(names[i]);
            if (ti.fmt != ti0.fmt || (int)ti.cols() != K) { can_fuse = false; break; }
            if (cur_attn_fp16 && ((names[i].find(".attn.") != std::string::npos) != is_fp16)) { can_fuse = false; break; }
            mp.W[i] = m.trunk_ptr_stage(cur_stage, names[i]);
            mp.Y[i] = Ys[i];
            mp.N[i] = (int)ti.rows();
            mp.cumN[i + 1] = mp.cumN[i] + mp.N[i];
        }
        if (ink_trace::dntc() && count <= 5 && ti0.fmt == FMT_BF16 && !cur_attn_fp16 && (!exact_fp32_x || ink_trace::dntc_verify()) && cur_cc >= 80   // ink/dntc (class B; dntc2 verify: C)
            && mp.cumN[count] > 0 && ink_dntc_bf16(mp, X, M, K, st)) {   // cumN[count] > 0: the loop met no format or K change
            ink_trace::dntc_ran(1, M, (mp.cumN[count] + 7) / 8);
            return;
        }
        if (can_fuse) {
            const int grid = (mp.cumN[count] + 7) / 8;
            if (ink_trace::hdq() && ink_hdq_multi(st, mp, X, M, K, ti0.fmt == FMT_BF16, is_fp16,
                                                  (cur_cc == 61 || cur_cc >= 75))) {   // ink/hdq (class A)
                return;
            }
            if (ti0.fmt == FMT_BF16) {
                if (is_fp16) {
                    if (M == 1)      k_ink_gemv_multi_bf16<1, true><<<grid, 128, 0, st>>>(mp, X, M, K);
                    else             k_ink_gemv_multi_bf16<4, true><<<grid, 128, 0, st>>>(mp, X, M, K);
                } else {
                    if (M == 1)      k_ink_gemv_multi_bf16<1, false><<<grid, 128, 0, st>>>(mp, X, M, K);
                    else if (ink_trace::q8l_on()) {   // ink/q8l (class A): the same sums, the x through L1, no shared stage
                        ink_trace::q8l_ran(2);
                        if ((ink_trace::denset_bf16() || (ink_trace::dt3b() && ink_dt3b_fills(mp))) && ink_dt_bf16(mp, X, M, K, st)) {   // ink/dt3b (class A)
                            if (ink_trace::denset_bf16()) ink_trace::denset_ran(2);   // ink/dense-t2 (class A)
                            else ink_trace::dt3b_ran(ink_dt3b_grid(mp), ink_dt3b_sms());
                        }
                        else
                        if (ink_trace::mcliff() && ink_mcliff_bf16(mp, X, M, K, st)) ink_trace::mcliff_ran(M, grid);   // ink/mcliff (class A)
                        else
                        if (M <= 4)      k_ink_q8l_bf16<4><<<grid, 128, 0, st>>>(mp, X, M, K);
                        else if (M <= 8) k_ink_q8l_bf16<8><<<grid, 128, 0, st>>>(mp, X, M, K);
                        else             k_ink_q8l_bf16<16><<<grid, 128, 0, st>>>(mp, X, M, K);
                    }
                    else if (M <= 4) k_ink_gemv_multi_bf16<4, false><<<grid, 128, 0, st>>>(mp, X, M, K);
                    else if (M <= 8) k_ink_gemv_multi_bf16<8, false><<<grid, 128, 0, st>>>(mp, X, M, K);
                    else             k_ink_gemv_multi_bf16<16, false><<<grid, 128, 0, st>>>(mp, X, M, K);
                }
            } else if ((K % 64) == 0 && K <= kInkQDim && (cur_cc == 61 || cur_cc >= 75)) {
                if (M == 1) {
                    k_ink_gemv_multi_q8row_m1<<<grid, 128, 0, st>>>(mp, X, K);
                } else {
                    const int nblk = M * (K / 64);
                    const bool use_preq = (preq_x != nullptr && K == kInkHidden);   // ink/normq8 (class A)
                    const InkQ8_1_G64* xq_use = use_preq ? preq_x : cur_moe_ws->xq_sk;
                    if (!use_preq) k_ink_quant_q8_1<<<(nblk + 7) / 8, 256, 0, st>>>(X, cur_moe_ws->xq_sk, M, K);
                    if (ink_trace::q8l_on()) {   // ink/q8l (class A): the same sums, the x through L1, 4 weight loads in flight a lane
                        ink_trace::q8l_ran(1);
                        if (ink_trace::q8dn() && cur_cc >= 80 && ink_q8dn_q8row(mp, xq_use, M, K, st)) ink_trace::q8dn_ran(M, (mp.cumN[mp.count] + 7) / 8);   // ink/q8dn (class C)
                        else
                        if (ink_trace::q8tc() && cur_cc >= 80 && ink_q8tc_q8row(mp, xq_use, M, K, st)) ink_trace::q8tc_ran(M, (mp.cumN[mp.count] + 15) / 16);   // ink/q8tc (class A)
                        else
                        if (ink_trace::q8occ() && ink_q8occ_q8row(mp, xq_use, M, K, st)) ink_trace::q8occ_ran(M, K, mp.cumN[mp.count], (mp.cumN[mp.count] + 15) / 16);   // ink/q8occ (class A)
                        else
                        if (ink_trace::denset() && ink_dt_q8row(mp, xq_use, M, K, st)) ink_trace::denset_ran(1);   // ink/dense-t (class A)
                        else if (M <= 4) k_ink_q8l_q8row<4><<<grid, 128, 0, st>>>(mp, xq_use, M, K);
                        else if (M <= 8) k_ink_q8l_q8row<8><<<grid, 128, 0, st>>>(mp, xq_use, M, K);
                        else             k_ink_q8l_q8row<16><<<grid, 128, 0, st>>>(mp, xq_use, M, K);
                    } else {
                        if (M <= 4)      k_ink_gemv_multi_q8row_preq<4><<<grid, 128, 0, st>>>(mp, xq_use, M, K);
                        else if (M <= 8) k_ink_gemv_multi_q8row_preq<8><<<grid, 128, 0, st>>>(mp, xq_use, M, K);
                        else             k_ink_gemv_multi_q8row_preq<16><<<grid, 128, 0, st>>>(mp, xq_use, M, K);
                    }
                }
            } else {
                const int g4 = (mp.cumN[count] + 3) / 4;
                if (M == 1)      k_ink_gemv_multi_q8row<1><<<g4, 128, 0, st>>>(mp, X, M, K);
                else if (M <= 4) k_ink_gemv_multi_q8row<4><<<g4, 128, 0, st>>>(mp, X, M, K);
                else if (M <= 8) k_ink_gemv_multi_q8row<8><<<g4, 128, 0, st>>>(mp, X, M, K);
                else             k_ink_gemv_multi_q8row<16><<<g4, 128, 0, st>>>(mp, X, M, K);
            }
            return;
        }
        if (ink_trace::mxg() && ink_mxg_split(names, Ys, count, X, M, exact_fp32_x, preq_x)) return;   // ink/mxg; ink/normq8
        for (int i = 0; i < count; ++i) linear(names[i], X, Ys[i], M, 0, i > 0 && !ink_trace::dq8(), exact_fp32_x, preq_x);   // ink/dq8; ink/normq8
    }

    // ---- ink/mxg (lever B8-1 MXG, class A): a group of BF16 and Q8_ROW matrices with one x -> one linear_multi() a format.
    // true = done; false = nothing launched (the parent loop runs). It splits only where linear() of one matrix takes the kernel
    // family that the fused sub-group takes: the BF16 GEMV form (M <= its limit, not the FP16 attention form) and the
    // pre-quantized Q8_ROW form (the K, cc and xq_sk capacity rule of linear()).
    bool ink_mxg_split(const std::string* names, float* const* Ys, int count, const float* X, int M, bool exact_fp32_x, const InkQ8_1_G64* preq_x = nullptr) {   // ink/normq8
        if (count < 2 || count > 5 || M < 2 || M > 16 || ink_trace::dq8()) return false;
        const int cur_cc = m.ls_active ? m.stage_cc[cur_stage] : m.sm_cc;
        const bool cur_attn_fp16 = m.ls_active ? m.stage_trunk_attn_fp16[cur_stage] : m.trunk_attn_fp16;
        const int K = (int)m.tinfo(names[0]).cols();
        std::string nb[5], nq[5];
        float* yb[5] = {};
        float* yq[5] = {};
        int cb = 0, cq = 0;
        for (int i = 0; i < count; ++i) {
            const auto& ti = m.tinfo(names[i]);
            if ((int)ti.cols() != K) return false;
            if (cur_attn_fp16 && names[i].find(".attn.") != std::string::npos) return false;   // the FP16 form: not split
            if (ti.fmt == FMT_BF16) { nb[cb] = names[i]; yb[cb++] = Ys[i]; }
            else if (ti.fmt == FMT_Q8ROW) { nq[cq] = names[i]; yq[cq++] = Ys[i]; }
            else return false;
        }
        if (cb == 0 || cq == 0) return false;   // one format: the parent rule
        const int bf16_gemv_max = (exact_fp32_x || cur_cc < 80) ? 16 : 7;   // the limit of linear() (not the FP16 form)
        if (M > bf16_gemv_max) return false;
        if (!((K % 64) == 0 && K <= kInkQDim && (cur_cc == 61 || cur_cc >= 75))) return false;
        if ((size_t)M * (size_t)(K / 64) > (size_t)cur_moe_ws->cap_M * (kInkHidden / 64)) return false;   // linear(): the xq_sk rule
        linear_multi(nq, yq, cq, X, M, exact_fp32_x, preq_x);   // ink/normq8: reuse pre-quantized Q8_1 when present
        linear_multi(nb, yb, cb, X, M, exact_fp32_x);   // one BF16 launch
        ink_trace::mxg_ran(cq, cb);
        return true;
    }

    void linear(const std::string& tname, const float* X, float* Y, int M, int N_override = 0, bool reuse_x_bf16 = false, bool exact_fp32_x = false, const InkQ8_1_G64* preq_x = nullptr) {   // ink/normq8
        const auto& ti = m.tinfo(tname);
        const int N = N_override > 0 ? N_override : (int)ti.rows();
        const int K = (int)ti.cols();
        if (ink_trace::msf() && exact_fp32_x && M > 16 && N_override == 0) {   // ink/msf (v8 c: msf gate): preserve exact <=16 GEMV bits for M in 17..32 (split >= 8)
            const int c0 = M / 2;
            linear(tname, X, Y, c0, 0, false, true);
            linear(tname, X + (size_t)c0 * K, Y + (size_t)c0 * N, M - c0, 0, false, true);
            return;
        }
        const uint8_t* W = m.trunk_ptr_stage(cur_stage, tname);
        const int cur_cc = m.ls_active ? m.stage_cc[cur_stage] : m.sm_cc;
        const bool cur_attn_fp16 = m.ls_active ? m.stage_trunk_attn_fp16[cur_stage] : m.trunk_attn_fp16;

        if (ti.fmt == FMT_BF16) {
            const bool is_fp16 = cur_attn_fp16 && (tname.find(".attn.") != std::string::npos);
            const int bf16_gemv_max = is_fp16 ? 3 : ((exact_fp32_x || cur_cc < 80) ? 16 : 7);
            if (ink_trace::dntc() && !cur_attn_fp16 && (!exact_fp32_x || ink_trace::dntc_verify()) && cur_cc >= 80 && M >= 2 && M <= 16 && (K & 31) == 0) {   // ink/dntc (class B)
                InkMultiProj mpt{};
                mpt.W[0] = W; mpt.Y[0] = Y; mpt.N[0] = N; mpt.cumN[0] = 0; mpt.cumN[1] = N; mpt.count = 1;
                if (M > bf16_gemv_max && !reuse_x_bf16) {   // the parent x stage of gemm_bf16_compat: a later reuse_x call reads it
                    const size_t nx = (size_t)M * K;
                    k_ink_f32_to_bf16<<<((nx + 3) / 4 + 255) / 256, 256, 0, st>>>(X, d_x_bf16, nx);
                }
                if (ink_dntc_bf16(mpt, X, M, K, st)) { ink_trace::dntc_ran(0, M, (N + 7) / 8); return; }
            }
            if (M <= bf16_gemv_max) {
                InkMultiProj mp{};
                mp.W[0] = W; mp.Y[0] = Y; mp.N[0] = N; mp.cumN[0] = 0; mp.cumN[1] = N; mp.count = 1;
                if (ink_trace::hdq()) { ink_hdq_multi(st, mp, X, M, K, true, is_fp16, false); return; }   // ink/hdq (class A)
                const int grid = (N + 7) / 8;
                if (is_fp16) {
                    if (M == 1)      k_ink_gemv_multi_bf16<1, true><<<grid, 128, 0, st>>>(mp, X, M, K);
                    else             k_ink_gemv_multi_bf16<4, true><<<grid, 128, 0, st>>>(mp, X, M, K);
                } else {
                    if (M == 1)      k_ink_gemv_multi_bf16<1, false><<<grid, 128, 0, st>>>(mp, X, M, K);
                    else if (ink_trace::q8l_on()) {   // ink/q8l (class A): the same sums, the x through L1, no shared stage
                        ink_trace::q8l_ran(2);
                        if ((ink_trace::denset_bf16() || (ink_trace::dt3b() && ink_dt3b_fills(mp))) && ink_dt_bf16(mp, X, M, K, st)) {   // ink/dt3b (class A)
                            if (ink_trace::denset_bf16()) ink_trace::denset_ran(2);   // ink/dense-t2 (class A)
                            else ink_trace::dt3b_ran(ink_dt3b_grid(mp), ink_dt3b_sms());
                        }
                        else
                        if (ink_trace::mcliff() && ink_mcliff_bf16(mp, X, M, K, st)) ink_trace::mcliff_ran(M, grid);   // ink/mcliff (class A)
                        else
                        if (M <= 4)      k_ink_q8l_bf16<4><<<grid, 128, 0, st>>>(mp, X, M, K);
                        else if (M <= 8) k_ink_q8l_bf16<8><<<grid, 128, 0, st>>>(mp, X, M, K);
                        else             k_ink_q8l_bf16<16><<<grid, 128, 0, st>>>(mp, X, M, K);
                    }
                    else if (M <= 4) k_ink_gemv_multi_bf16<4, false><<<grid, 128, 0, st>>>(mp, X, M, K);
                    else if (M <= 8) k_ink_gemv_multi_bf16<8, false><<<grid, 128, 0, st>>>(mp, X, M, K);
                    else             k_ink_gemv_multi_bf16<16, false><<<grid, 128, 0, st>>>(mp, X, M, K);
                }
            } else if (is_fp16) {
                __half* x_fp16 = reinterpret_cast<__half*>(d_x_bf16);
                if (!reuse_x_bf16) {
                    const size_t nx = (size_t)M * K;
                    k_ink_f32_to_fp16<<<(nx + 255) / 256, 256, 0, st>>>(X, x_fp16, nx);
                }
                const float alpha = 1.0f, beta = 0.0f;
                INK_CUBLAS_CK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    N, M, K, &alpha,
                    W, CUDA_R_16F, K,
                    x_fp16, CUDA_R_16F, K,
                    &beta, Y, CUDA_R_32F, N,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            } else {
                gemm_bf16_compat(reinterpret_cast<const __nv_bfloat16*>(W), X, Y, M, N, K, N, reuse_x_bf16, false);
            }
        } else if (ti.fmt == FMT_F32) {
            if (M <= 16) {
                const int grid = (N + 7) / 8;
                int f32s_wpb = 0, f32s_grid = 0;
                if (ink_trace::f32split() && ink_f32split((const float*)W, X, Y, M, N, K, st, f32s_wpb, f32s_grid)) {   // ink/f32split (class A)
                    ink_trace::f32split_ran(M, f32s_wpb, f32s_grid);
                } else
                if (ink_trace::f32t() && M >= 2) {   // ink/f32t (class A): one warp a (row, token) pair, the same chain a pair
                    ink_trace::f32t_ran();
                    k_ink_gemv_f32_t<<<(N * M + 7) / 8, 256, 0, st>>>((const float*)W, X, Y, M, N, K);
                } else
                if (ink_trace::rtr()) {   // ink/rtr (class A): 3 rounds of loads in flight, the same sums
                    ink_trace::rtr_ran(2);
                    if (M == 1)      k_ink_gemv_f32_rt<1><<<grid, 256, 0, st>>>((const float*)W, X, Y, M, N, K);
                    else if (M <= 4) k_ink_gemv_f32_rt<4><<<grid, 256, 0, st>>>((const float*)W, X, Y, M, N, K);
                    else if (M <= 8) k_ink_gemv_f32_rt<8><<<grid, 256, 0, st>>>((const float*)W, X, Y, M, N, K);
                    else             k_ink_gemv_f32_rt<16><<<grid, 256, 0, st>>>((const float*)W, X, Y, M, N, K);
                } else
                if (M == 1)      k_ink_gemv_f32<1><<<grid, 256, 0, st>>>((const float*)W, X, Y, M, N, K);
                else if (M <= 4) k_ink_gemv_f32<4><<<grid, 256, 0, st>>>((const float*)W, X, Y, M, N, K);
                else if (M <= 8) k_ink_gemv_f32<8><<<grid, 256, 0, st>>>((const float*)W, X, Y, M, N, K);
                else             k_ink_gemv_f32<16><<<grid, 256, 0, st>>>((const float*)W, X, Y, M, N, K);
            } else {
                const float alpha = 1.0f, beta = 0.0f;
                INK_CUBLAS_CK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                    W, CUDA_R_32F, K, X, CUDA_R_32F, K, &beta, Y, CUDA_R_32F, N,
                    cur_cc >= 80 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        } else if (ti.fmt == FMT_Q8ROW) {
            if (M > 16 && cur_cc == 61 && (K % 4 == 0) && (N % 4 == 0) && N_override == 0) {
                int8_t* x_i8 = reinterpret_cast<int8_t*>(d_x_bf16);
                float*  x_sc = d_ctrl_gain;
                if (!reuse_x_bf16) {
                    k_ink_quant_x_row_i8<<<M, 256, 0, st>>>(X, x_i8, x_sc, M, K);
                }
                const float*  w_sc = reinterpret_cast<const float*>(W);
                const int8_t* w_i8 = reinterpret_cast<const int8_t*>(W + (size_t)ti.rows() * 4);
                const int32_t alpha_i = 1, beta_i = 0;
                INK_CUBLAS_CK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    N, M, K, &alpha_i,
                    w_i8, CUDA_R_8I, K,
                    x_i8, CUDA_R_8I, K,
                    &beta_i, Y, CUDA_R_32I, N,
                    CUBLAS_COMPUTE_32I,
                    (cur_cc >= 75) ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT));
                const size_t tot = (size_t)M * N;
                k_ink_i32_to_f32_scale<<<(tot + 255) / 256, 256, 0, st>>>(
                    reinterpret_cast<int32_t*>(Y), Y, w_sc, x_sc, M, N);
                return;
            }
            const size_t cap = (size_t)kInkDsparkInter * kInkHidden;
            const size_t max_tile = (cur_cc < 70) ? (cap / 3) : cap;
            if (M <= 16 || (size_t)N * K > max_tile) {
                InkMultiProj mp{};
                mp.W[0] = W; mp.Y[0] = Y; mp.N[0] = N; mp.cumN[0] = 0; mp.cumN[1] = N; mp.count = 1;
                if ((K % 64) == 0 && K <= kInkQDim && M <= 16 && (cur_cc == 61 || cur_cc >= 75)) {
                    const int grid = (N + 7) / 8;
                    if (M == 1) {
                        if (ink_trace::hdq()) { ink_hdq_multi(st, mp, X, 1, K, false, false, true); return; }   // ink/hdq (class A)
                        k_ink_gemv_multi_q8row_m1<<<grid, 128, 0, st>>>(mp, X, K);
                        return;
                    }
                    const int nblk = M * (K / 64);
                    const bool use_preq = (preq_x != nullptr && K == kInkHidden);   // ink/normq8 (class A)
                    if (use_preq || (size_t)nblk <= (size_t)cur_moe_ws->cap_M * (kInkHidden / 64)) {
                        const InkQ8_1_G64* xq_use = use_preq ? preq_x : cur_moe_ws->xq_sk;
                        if (!use_preq) k_ink_quant_q8_1<<<(nblk + 7) / 8, 256, 0, st>>>(X, cur_moe_ws->xq_sk, M, K);
                        if (ink_trace::q8l_on()) {   // ink/q8l (class A): the same sums, the x through L1, 4 weight loads in flight a lane
                            ink_trace::q8l_ran(1);
                            if (ink_trace::q8dn() && cur_cc >= 80 && ink_q8dn_q8row(mp, xq_use, M, K, st)) ink_trace::q8dn_ran(M, (mp.cumN[mp.count] + 7) / 8);   // ink/q8dn (class C)
                            else
                            if (ink_trace::q8tc() && cur_cc >= 80 && ink_q8tc_q8row(mp, xq_use, M, K, st)) ink_trace::q8tc_ran(M, (mp.cumN[mp.count] + 15) / 16);   // ink/q8tc (class A)
                            else
                            if (ink_trace::q8occ() && ink_q8occ_q8row(mp, xq_use, M, K, st)) ink_trace::q8occ_ran(M, K, mp.cumN[mp.count], (mp.cumN[mp.count] + 15) / 16);   // ink/q8occ (class A)
                            else
                            if (ink_trace::denset() && ink_dt_q8row(mp, xq_use, M, K, st)) ink_trace::denset_ran(1);   // ink/dense-t (class A)
                            else if (M <= 4) k_ink_q8l_q8row<4><<<grid, 128, 0, st>>>(mp, xq_use, M, K);
                            else if (M <= 8) k_ink_q8l_q8row<8><<<grid, 128, 0, st>>>(mp, xq_use, M, K);
                            else             k_ink_q8l_q8row<16><<<grid, 128, 0, st>>>(mp, xq_use, M, K);
                        } else {
                            if (M <= 4)      k_ink_gemv_multi_q8row_preq<4><<<grid, 128, 0, st>>>(mp, xq_use, M, K);
                            else if (M <= 8) k_ink_gemv_multi_q8row_preq<8><<<grid, 128, 0, st>>>(mp, xq_use, M, K);
                            else             k_ink_gemv_multi_q8row_preq<16><<<grid, 128, 0, st>>>(mp, xq_use, M, K);
                        }
                        return;
                    }
                }
                const int grid = (N + 3) / 4;
                if (M == 1)      k_ink_gemv_multi_q8row<1><<<grid, 128, 0, st>>>(mp, X, M, K);
                else if (M <= 4) k_ink_gemv_multi_q8row<4><<<grid, 128, 0, st>>>(mp, X, M, K);
                else if (M <= 8) k_ink_gemv_multi_q8row<8><<<grid, 128, 0, st>>>(mp, X, M, K);
                else             k_ink_gemv_multi_q8row<16><<<grid, 128, 0, st>>>(mp, X, M, K);
            } else {
                __nv_bfloat16* w_dst = (cur_cc < 70) ? (d_w_scratch + 2 * (cap / 3)) : d_w_scratch;
                dim3 dg((K + 255) / 256, N);
                k_ink_q8row_to_bf16<<<dg, 256, 0, st>>>(W, w_dst, N, K);
                gemm_bf16_compat(w_dst, X, Y, M, N, K, N, reuse_x_bf16, true);
            }
        } else {
            const size_t cap = (size_t)kInkDsparkInter * kInkHidden;
            const size_t max_tile = (cur_cc < 70) ? (cap / 3) : cap;
            const int tile_n = std::min(N, (int)(max_tile / (size_t)K));
            const size_t row_b = (size_t)(K / 256) * ink_sb_bytes(ti.fmt);
            __nv_bfloat16* w_dst = (cur_cc < 70) ? (d_w_scratch + 2 * (cap / 3)) : d_w_scratch;
            for (int n0 = 0; n0 < N; n0 += tile_n) {
                const int nt = std::min(tile_n, N - n0);
                dim3 dg((K + 255) / 256, nt);
                const uint8_t* Wsub = W + (size_t)n0 * row_b;
                if (ti.fmt == FMT_S5_K)      k_ink_sk_to_bf16<FMT_S5_K><<<dg, 256, 0, st>>>(Wsub, w_dst, nt, K);
                else if (ti.fmt == FMT_S6_K) k_ink_sk_to_bf16<FMT_S6_K><<<dg, 256, 0, st>>>(Wsub, w_dst, nt, K);
                else                         k_ink_sk_to_bf16<FMT_S8_K><<<dg, 256, 0, st>>>(Wsub, w_dst, nt, K);
                gemm_bf16_compat(w_dst, X, Y + n0, M, nt, K, N, n0 > 0, true);
            }
        }
    }

    // ---- ink/b1 LM (INK_LM=1 or 2), M = 1 only: the stage-1 projections of a visit (q, r, gate, sink, k, v; on a global layer also
    // the dynamic K/V tap rows) in one launch (class A: each row is the row of k_ink_gemv_multi_q8row_m1, which the shipped path runs
    // for a Q8_ROW matrix at M = 1). v2: each matrix that is Q8_ROW with K = 2304 and N % 8 == 0 joins the launch; each other main
    // matrix gets its shipped call here, one by one (at M = 1 a row of the shipped grouped launch is the row of the single launch).
    // dyn = true when both dynamic tap matrices joined; else the run_visit code makes them as shipped. false = no matrix joined.
    // LM=2: each distinct input quantized one time (rows 0-2 of the MoE workspace's xq_sk; the MoE of the visit writes it again).
    bool ink_b1_proj_m1(const std::string& p, bool is_swa, const float* in_q, const float* in_k, const float* in_v, bool& dyn) {
        dyn = false;
        const int cur_cc = m.ls_active ? m.stage_cc[cur_stage] : m.sm_cc;
        const int lm = ink_trace::b1_lm();
        if (!(cur_cc == 61 || cur_cc >= 75) || (lm == 2 && cur_moe_ws->cap_M < 3)) return false;
        static const char* const kName[8] = {".attn.wq_du.weight", ".attn.wr_du.weight", ".attn.gate_attn.weight", ".attn.attn_sink_proj.weight",
                                             ".attn.wk_dv.weight", ".attn.wv_dv.weight", ".attn.k_sconv.weight_proj", ".attn.v_sconv.weight_proj"};
        const float* xs[8] = {in_q, in_q, in_q, in_q, in_k, in_v, in_k, in_v};
        float* ys[8] = {d_q, d_r, d_gate_attn, d_sinks, d_k_raw, d_v_raw, d_k_dyn, d_v_dyn};
        const int nj = is_swa ? 6 : 8;
        bool joined[8] = {};
        InkB1MultiProjX mp{};
        for (int j = 0; j < nj; ++j) {
            const std::string n = p + kName[j];
            const auto* ti = m.man.find(n);
            if (ti == nullptr || ti->fmt != FMT_Q8ROW || ti->cols() != kInkHidden || (ti->rows() % 8) != 0) continue;
            mp.W[mp.count] = m.trunk_ptr_stage(cur_stage, n);
            mp.X[mp.count] = xs[j];
            mp.Y[mp.count] = ys[j];
            mp.N[mp.count] = (int)ti->rows();
            mp.cumN[mp.count + 1] = mp.cumN[mp.count] + mp.N[mp.count];
            ++mp.count;
            joined[j] = true;
        }
        if (mp.count == 0) return false;
        const int grid = mp.cumN[mp.count] / 8;
        if (lm == 2) {
            InkB1QuantX3 qx{};
            auto slot = [&](const float* X) -> int {
                for (int i = 0; i < qx.n; ++i) if (qx.X[i] == X) return i;
                qx.X[qx.n] = X;
                return qx.n++;
            };
            for (int i = 0; i < mp.count; ++i) mp.Xq[i] = cur_moe_ws->xq_sk + (size_t)slot(mp.X[i]) * (kInkHidden / 64);
            k_ink_b1_quant_x3<<<(qx.n * (kInkHidden / 64) + 7) / 8, 256, 0, st>>>(qx, cur_moe_ws->xq_sk, kInkHidden);
            k_ink_b1_gemv_q8row_m1xq<<<grid, 128, 0, st>>>(mp, kInkHidden);
        } else {
            k_ink_b1_gemv_q8row_m1x<<<grid, 128, 0, st>>>(mp, kInkHidden);
        }
        for (int j = 0; j < 6; ++j) if (!joined[j]) linear(p + kName[j], xs[j], ys[j], 1);   // the shipped call of a main matrix
        dyn = !is_swa && joined[6] && joined[7];
        return true;
    }
    // ---- ink/b1 LM check (INK_LM=1 or 2): at init, outside any graph. For each physical layer and two input forms (one input for
    // q, k and v, as a visit without messages; three inputs, as a visit with messages), the shipped stage-1 calls of run_visit and
    // then the LM path on the same inputs (a fixed pattern in d_inp0..2; the LM outputs set to 0xFF first). Every output row is
    // compared bit for bit. Returns the body of the LMC record. The buffers are scratch at init.
    std::string ink_b1_lm_selfcheck() {
        static const char* const kName[8] = {".attn.wq_du.weight", ".attn.wr_du.weight", ".attn.gate_attn.weight", ".attn.attn_sink_proj.weight",
                                             ".attn.wk_dv.weight", ".attn.wv_dv.weight", ".attn.k_sconv.weight_proj", ".attn.v_sconv.weight_proj"};
        const size_t H = (size_t)kInkHidden;
        std::vector<float> hx(3 * H);
        uint32_t s = 12345u;
        for (auto& v : hx) { s = s * 1664525u + 1013904223u; v = ((float)(s >> 8) / 16777216.0f - 0.5f) * 4.0f; }
        INK_CK(cudaMemcpy(d_inp0, hx.data(), H * 4, cudaMemcpyHostToDevice));
        INK_CK(cudaMemcpy(d_inp1, hx.data() + H, H * 4, cudaMemcpyHostToDevice));
        INK_CK(cudaMemcpy(d_inp2, hx.data() + 2 * H, H * 4, cudaMemcpyHostToDevice));
        float* ys[8] = {d_q, d_r, d_gate_attn, d_sinks, d_k_raw, d_v_raw, d_k_dyn, d_v_dyn};
        int lm_layers = 0, compared = 0, equal_all = 1, nbad = 0;
        long long rows = 0;
        std::string bad;
        for (int ip = 0; ip < m.man.c.n_phys; ++ip) {
            const std::string p = "model.llm.layers." + std::to_string(ip);
            const bool is_swa = m.man.c.is_swa[ip] != 0;
            const int nj = is_swa ? 6 : 8;
            int N[8] = {};
            for (int j = 0; j < nj; ++j) { const auto* ti = m.man.find(p + kName[j]); N[j] = ti ? (int)ti->rows() : 0; }
            bool layer_lm = false;
            for (int form = 0; form < 2; ++form) {
                const float* X0 = d_inp0;
                const float* X1 = form ? d_inp1 : d_inp0;
                const float* X2 = form ? d_inp2 : d_inp0;
                if (form == 0) {   // the shipped calls of run_visit at M = 1 (share_qkv)
                    const std::string n5[5] = {p + kName[0], p + kName[1], p + kName[2], p + kName[4], p + kName[5]};
                    float* y5[5] = {ys[0], ys[1], ys[2], ys[4], ys[5]};
                    linear_multi(n5, y5, 5, X0, 1, false);
                    linear(p + kName[3], X0, ys[3], 1, 0, false, false);
                } else {           // the shipped calls of run_visit at M = 1 with messages
                    const std::string n3[3] = {p + kName[0], p + kName[1], p + kName[2]};
                    float* y3[3] = {ys[0], ys[1], ys[2]};
                    linear_multi(n3, y3, 3, X0, 1, false);
                    linear(p + kName[3], X0, ys[3], 1, 0, false, false);
                    linear(p + kName[4], X1, ys[4], 1, 0, false, false);
                    linear(p + kName[5], X2, ys[5], 1, 0, false, false);
                }
                if (!is_swa) { linear(p + kName[6], X1, ys[6], 1); linear(p + kName[7], X2, ys[7], 1); }
                INK_CK(cudaStreamSynchronize(st));
                std::vector<std::vector<uint32_t>> ref(8), got(8);
                for (int j = 0; j < nj; ++j) {
                    ref[j].resize((size_t)N[j]);
                    if (N[j] > 0) INK_CK(cudaMemcpy(ref[j].data(), ys[j], (size_t)N[j] * 4, cudaMemcpyDeviceToHost));
                    if (N[j] > 0) INK_CK(cudaMemset(ys[j], 0xFF, (size_t)N[j] * 4));
                }
                bool dyn = false;
                const bool ok = ink_b1_proj_m1(p, is_swa, X0, X1, X2, dyn);
                if (!ok) { INK_CK(cudaStreamSynchronize(st)); continue; }
                layer_lm = true;
                if (!is_swa && !dyn) { linear(p + kName[6], X1, ys[6], 1); linear(p + kName[7], X2, ys[7], 1); }
                INK_CK(cudaStreamSynchronize(st));
                ++compared;
                for (int j = 0; j < nj; ++j) {
                    got[j].resize((size_t)N[j]);
                    if (N[j] > 0) INK_CK(cudaMemcpy(got[j].data(), ys[j], (size_t)N[j] * 4, cudaMemcpyDeviceToHost));
                    rows += N[j];
                    for (int r = 0; r < N[j]; ++r) {
                        if (ref[j][(size_t)r] == got[j][(size_t)r]) continue;
                        equal_all = 0;
                        if (nbad < 8) {
                            char b[64];
                            std::snprintf(b, sizeof b, "%s[%d,%d,%d,%d]", nbad ? "," : "", ip, form, j, r);
                            bad += b;
                        }
                        ++nbad;
                        break;
                    }
                }
            }
            lm_layers += layer_lm ? 1 : 0;
        }
        char head[192];
        std::snprintf(head, sizeof head, "\"layers\":%d,\"lm_layers\":%d,\"forms\":2,\"compared\":%d,\"rows\":%lld,\"equal\":%d,\"nbad\":%d,\"bad\":[",
                      m.man.c.n_phys, lm_layers, compared, rows, equal_all, nbad);
        return std::string(head) + bad + "]";
    }

    // Strictly O(1)-VRAM prefill attention scratch (fixed KV_TILE = 2048 -> ~114 MiB forever, fixes #6609 & #6605!).
    // Non-fatal: returns false if VRAM is tight so caller seamlessly falls back to zero-VRAM k_ink_flash_gqa_gqa3!
    // ink/pfdet: deterministic TC scratch allocation at init (NO vf > 320 / < need + 192 MiB heuristic; soft OOM). The sizes are
    // the sizes of ensure_pf_attn() below (the same 9 buffers).
    double alloc_pf_attn_det(int dev, __nv_bfloat16*& pq, __nv_bfloat16*& pk, __nv_bfloat16*& pv, __nv_bfloat16*& pp,
                             float*& ps, float*& po, float*& pot, float*& pm, float*& pl, int& pcap) {
        constexpr int Q_CH = 256;
        const size_t q_b  = (size_t)kInkHeads * max_batch * kInkHeadDim * sizeof(__nv_bfloat16);
        const size_t kv_b = (size_t)kInkHeads * kInkPfKvTile * kInkHeadDim * sizeof(__nv_bfloat16);
        const size_t s_b  = (size_t)kInkHeads * Q_CH * kInkPfKvTile * sizeof(float);
        const size_t p_b  = (size_t)kInkHeads * Q_CH * kInkPfKvTile * sizeof(__nv_bfloat16);
        const size_t o_b  = (size_t)kInkHeads * Q_CH * kInkHeadDim * sizeof(float);
        const size_t ml_b = (size_t)kInkHeads * Q_CH * sizeof(float);
        const size_t need = q_b + 2 * kv_b + s_b + p_b + 2 * o_b + 2 * ml_b;
        if (pq && pcap >= kInkPfKvTile) return (double)need / 1048576.0;
        auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fr(pq); fr(pk); fr(pv); fr(pp); fr(ps); fr(po); fr(pot); fr(pm); fr(pl);
        pcap = 0;
        if (cudaMalloc(&pq, q_b) != cudaSuccess ||
            cudaMalloc(&pk, kv_b) != cudaSuccess ||
            cudaMalloc(&pv, kv_b) != cudaSuccess ||
            cudaMalloc(&ps, s_b) != cudaSuccess ||
            cudaMalloc(&pp, p_b) != cudaSuccess ||
            cudaMalloc(&po, o_b) != cudaSuccess ||
            cudaMalloc(&pot, o_b) != cudaSuccess ||
            cudaMalloc(&pm, ml_b) != cudaSuccess ||
            cudaMalloc(&pl, ml_b) != cudaSuccess) {
            (void)cudaGetLastError();
            fr(pq); fr(pk); fr(pv); fr(pp); fr(ps); fr(po); fr(pot); fr(pm); fr(pl);
            size_t vf = 0, vt = 0;
            (void)ink_cuda_mem_info(&vf, &vt, dev);
            char obuf[256];
            std::snprintf(obuf, sizeof(obuf), "\"dev\":%d,\"need_mib\":%.2f,\"vf_mib\":%.2f,\"why\":\"INK_PFDET=1 refuses silent fallback from tc to gqa3\"",
                          dev, (double)need / 1048576.0, (double)vf / 1048576.0);
            ink_trace::pfdet_rec("OOM", obuf);
            pfdet_failed = true;
            pfdet_err = "INK_PFDET=1: cudaMalloc failed for TC prefill workspace (refuses silent fallback to gqa3; set INK_PFDET_PATH=2 for explicit gqa3)";
            return 0.0;
        }
        pcap = kInkPfKvTile;
        return (double)need / 1048576.0;
    }
    // ---- ink/pk1 (lever PK1, class A): the long-path tile loop with t outer and the Q sub-chunk j inner. true = done; false =
    // nothing launched (the parent loop runs). The calls of sub-chunk j are the parent calls of q0 = j * Q_CH, in the parent order.
    bool ink_pk1_long(int visit, int slot0, int M, int p0_val, bool is_swa, int k_start, bool use_fp16_pf, cudaDataType_t pf_dt,
                      cublasGemmAlgo_t pf_algo, float sc_qk, float* d_alpha_tmp, int Q_CH) {
        const int nq = (M + Q_CH - 1) / Q_CH;
        if (nq < 2 || m.ls_active || pk1_failed) return false;
        if (pk1_sets < nq - 1) {
            const int need = (max_batch + Q_CH - 1) / Q_CH - 1;
            const size_t o_b = (size_t)need * kInkHeads * Q_CH * kInkHeadDim * sizeof(float), ml_b = (size_t)need * kInkHeads * Q_CH * sizeof(float);
            INK_CK(cudaStreamSynchronize(st));
            if (d_pk1_o) cudaFree(d_pk1_o); if (d_pk1_m) cudaFree(d_pk1_m); if (d_pk1_l) cudaFree(d_pk1_l);   // Neon MINOR 3: free a smaller earlier set before the new one
            d_pk1_o = d_pk1_m = d_pk1_l = nullptr; pk1_sets = 0;
            if (cudaMalloc(&d_pk1_o, o_b) != cudaSuccess || cudaMalloc(&d_pk1_m, ml_b) != cudaSuccess || cudaMalloc(&d_pk1_l, ml_b) != cudaSuccess) {
                cudaGetLastError();
                if (d_pk1_o) cudaFree(d_pk1_o); if (d_pk1_m) cudaFree(d_pk1_m); if (d_pk1_l) cudaFree(d_pk1_l);
                d_pk1_o = d_pk1_m = d_pk1_l = nullptr; pk1_failed = true;
                std::string s; ink_trace::b1_cat(s, "\"why\":\"vram\",\"bytes\":%zu", o_b + 2 * ml_b); ink_trace::pk1_rec("SKIP", s);
                return false;
            }
            pk1_sets = need;
            std::string s; ink_trace::b1_cat(s, "\"sets\":%d,\"bytes\":%zu", need, o_b + 2 * ml_b); ink_trace::pk1_rec("ALLOC", s);
        }
        const float one = 1.0f, zero = 0.0f;
        auto st_m = [&](int j) { return j == 0 ? d_pf_m : d_pk1_m + (size_t)(j - 1) * kInkHeads * Q_CH; };
        auto st_l = [&](int j) { return j == 0 ? d_pf_l : d_pk1_l + (size_t)(j - 1) * kInkHeads * Q_CH; };
        auto st_o = [&](int j) { return j == 0 ? d_pf_o : d_pk1_o + (size_t)(j - 1) * kInkHeads * Q_CH * kInkHeadDim; };
        for (int j = 0; j < nq; ++j) {
            const int q0 = j * Q_CH, C = std::min(Q_CH, M - q0);
            k_ink_pf_online_init<<<dim3(kInkHeads, C), 128, 0, st>>>(d_sinks, st_m(j), st_l(j), st_o(j), q0, C);
        }
        int pk_kt = -1, pk_K = -1, n_pack = 0, n_shared = 0;
        for (int t = 0; ; ++t) {
            bool any = false;
            for (int j = 0; j < nq; ++j) {
                const int q0 = j * Q_CH, C = std::min(Q_CH, M - q0);
                const int k_sub_beg = is_swa ? std::max(k_start, p0_val + q0 - kInkSwaWin + 1) : k_start;
                const int k_sub_end = p0_val + q0 + C;
                const int kt = k_sub_beg + t * kInkPfKvTile;
                if (kt >= k_sub_end) continue;
                any = true;
                const int K_t = std::min(kInkPfKvTile, k_sub_end - kt);
                const bool is_last = (kt + K_t >= k_sub_end);
                if (kt != pk_kt || K_t != pk_K) {   // the buffer holds another tile: pack (the parent call)
                    if (use_fp16_pf) k_ink_pf_pack_kv<true><<<dim3(kInkKVHeads, K_t), 128, 0, st>>>(kv_desc[visit], slot0, kt, K_t, d_pf_k, d_pf_v);
                    else             k_ink_pf_pack_kv<false><<<dim3(kInkKVHeads, K_t), 128, 0, st>>>(kv_desc[visit], slot0, kt, K_t, d_pf_k, d_pf_v);
                    pk_kt = kt; pk_K = K_t; ++n_pack;
                } else {
                    ++n_shared;
                }
                INK_CUBLAS_CK(cublasGemmStridedBatchedEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    K_t, C, kInkHeadDim, &sc_qk,
                    d_pf_k, pf_dt, kInkHeadDim, (long long)K_t * kInkHeadDim,
                    d_pf_q + (size_t)q0 * kInkHeadDim, pf_dt, kInkHeadDim, (long long)M * kInkHeadDim,
                    &zero, d_pf_s, CUDA_R_32F, K_t, (long long)C * K_t,
                    kInkHeads, CUBLAS_COMPUTE_32F, pf_algo));
                if (use_fp16_pf) {
                    k_ink_pf_softmax_tile_online<true><<<dim3(C, kInkHeads), 256, 0, st>>>(
                        d_pf_s, d_rel_table, d_pf_p, st_m(j), st_l(j), d_alpha_tmp, q0, C, kt, K_t, p0_val, is_swa);
                } else {
                    k_ink_pf_softmax_tile_online<false><<<dim3(C, kInkHeads), 256, 0, st>>>(
                        d_pf_s, d_rel_table, d_pf_p, st_m(j), st_l(j), d_alpha_tmp, q0, C, kt, K_t, p0_val, is_swa);
                }
                INK_CUBLAS_CK(cublasGemmStridedBatchedEx(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    kInkHeadDim, C, K_t, &one,
                    d_pf_v, pf_dt, kInkHeadDim, (long long)K_t * kInkHeadDim,
                    d_pf_p, pf_dt, K_t, (long long)C * K_t,
                    &zero, d_pf_ot, CUDA_R_32F, kInkHeadDim, (long long)C * kInkHeadDim,
                    kInkHeads, CUBLAS_COMPUTE_32F, pf_algo));
                k_ink_pf_accum_tile<<<dim3(kInkHeads, C), 128, 0, st>>>(
                    d_pf_ot, d_alpha_tmp, st_l(j), st_o(j), d_gate_attn, d_attn_out, q0, C, is_last);
            }
            if (!any) break;
        }
        std::string s; ink_trace::b1_cat(s, "\"M\":%d,\"p0\":%d,\"packs\":%d,\"shared\":%d", M, p0_val, n_pack, n_shared);
        ink_trace::pk1_rec("RUN", s);
        return true;
    }

    bool ensure_pf_attn(int /*K_len*/) {
        constexpr int Q_CH = 256;
        if (d_pf_q && pf_kv_cap >= kInkPfKvTile) return true;
        INK_CK(cudaStreamSynchronize(st));
        auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fr(d_pf_q); fr(d_pf_k); fr(d_pf_v); fr(d_pf_p);
        fr(d_pf_s); fr(d_pf_o); fr(d_pf_ot); fr(d_pf_m); fr(d_pf_l);
        pf_kv_cap = 0;
        const bool pfa    = ink_trace::pfattn();   // ink/pfattn (class B): 8-head KV + Q_CH=128 (-50.45 MiB at max_batch=512)
        const int q_ch    = pfa ? kInkPfAttnQCh : Q_CH;
        const int kv_h    = pfa ? kInkKVHeads : kInkHeads;
        const int o_rows  = pfa ? max_batch : Q_CH;
        const size_t q_b  = (size_t)kInkHeads * max_batch * kInkHeadDim * sizeof(__nv_bfloat16);
        const size_t kv_b = (size_t)kv_h * kInkPfKvTile * kInkHeadDim * sizeof(__nv_bfloat16);
        const size_t s_b  = (size_t)kInkHeads * q_ch * kInkPfKvTile * sizeof(float);
        const size_t p_b  = (size_t)kInkHeads * q_ch * kInkPfKvTile * sizeof(__nv_bfloat16);
        const size_t o_b  = (size_t)kInkHeads * o_rows * kInkHeadDim * sizeof(float);
        const size_t ot_b = (size_t)kInkHeads * q_ch * kInkHeadDim * sizeof(float);
        const size_t ml_b = (size_t)kInkHeads * o_rows * sizeof(float);
        const size_t need = q_b + 2 * kv_b + s_b + p_b + o_b + ot_b + 2 * ml_b;
        size_t vf = 0, vt = 0;
        const int dev = m.ls_active ? m.stage_gpu[cur_stage] : m.primary_gpu;
        if (ink_cuda_mem_info(&vf, &vt, dev) != cudaSuccess || vf < need + (192ull << 20)) return false;
        if (cudaMalloc(&d_pf_q, q_b) != cudaSuccess ||
            cudaMalloc(&d_pf_k, kv_b) != cudaSuccess ||
            cudaMalloc(&d_pf_v, kv_b) != cudaSuccess ||
            cudaMalloc(&d_pf_s, s_b) != cudaSuccess ||
            cudaMalloc(&d_pf_p, p_b) != cudaSuccess ||
            cudaMalloc(&d_pf_o, o_b) != cudaSuccess ||
            cudaMalloc(&d_pf_ot, ot_b) != cudaSuccess ||
            cudaMalloc(&d_pf_m, ml_b) != cudaSuccess ||
            cudaMalloc(&d_pf_l, ml_b) != cudaSuccess) {
            cudaGetLastError();
            fr(d_pf_q); fr(d_pf_k); fr(d_pf_v); fr(d_pf_p);
            fr(d_pf_s); fr(d_pf_o); fr(d_pf_ot); fr(d_pf_m); fr(d_pf_l);
            return false;
        }
        pf_kv_cap = kInkPfKvTile;
        return true;
    }

    // ---- Execute 1 virtual visit (visit in 0..47, phys layer ip in 0..23) ----
    // mode: 0 = single-slot sequential (prefill or M=1 decode), 1 = batched multi-slot (B=1..64, 1 tok/slot), 2 = Tree-32 verify
    void run_visit(int visit, int ip, const DepthStatePtrs* bank_stp, int M, int mode, int slot0, int p0_val,
                   int& n_blocks, const float* (&block_ptrs)[8]) {
        const std::string p = "model.llm.layers." + std::to_string(ip);
        const bool is_swa = m.man.c.is_swa[ip] != 0;
        const bool has_msg = (bank_stp != nullptr);
        prof_cls = is_swa ? (has_msg ? 1 : 0) : 2;   // ink/trace T4: this visit's class for its stage marks
        if (ink_trace::t1r1_on() && ink_trace::t1stage() > 0 && mode == 0 && M > 16 && M >= ink_trace::t1r1_minm() &&
            M * kInkTopK <= InkHybridEngine::kT1sMaxPairs && cur_stage == 0 && !m.ep2_active &&
            !(m.layer_has_host[ip] && m.hybrid.active) && m.t1_by_layer[ip] > 0 && !m.e2_hexp.empty() &&
            m.hybrid.t1s_get(m.e2_max_exp, static_cast<long long>(m.n_t1_experts))) {   // ink/t1r1 (class A): the T1STAGE branch conditions (4480-4481)
            m.hybrid.t1r1_prefetch(ip, m.e2_hexp.data() + static_cast<size_t>(ip) * static_cast<size_t>(m.man.c.n_experts));
        }
        if (ink_trace::on()) ++ink_h1_vis;            // ink/h1: each visit runs one MoE (one of three paths below)
        if (!is_swa) ink_t8_mark('G', visit);         // ink/trace T8: a global visit starts
        const bool exact_x = (mode == 2);
        const size_t n_hid = (size_t)M * kInkHidden;

        // 1. Attention-Residual Depth Mix (+ Fused Looped Pre-Attn Msg + CatRMS -> eliminates 48+72 launches!)
        prof_mark_start();
        const float* nw_q = (const float*)m.trunk_ptr_stage(cur_stage, is_swa ? (p + ".attn_norm.weight") : (p + ".q_input_norm.weight"));
        const float* nw_k = (const float*)m.trunk_ptr_stage(cur_stage, is_swa ? (p + ".attn_norm.weight") : (p + ".k_input_norm.weight"));
        const float* nw_v = (const float*)m.trunk_ptr_stage(cur_stage, is_swa ? (p + ".attn_norm.weight") : (p + ".v_input_norm.weight"));

        const float* in_q = d_inp0;
        const float* in_k = d_inp0;
        const float* in_v = d_inp0;
        const bool normq8_act = ink_trace::normq8() && !m.ls_active && M >= 2 && M <= 16 && d_normq8_q[0] != nullptr;   // ink/normq8
        const InkQ8_1_G64 *preq_q = nullptr, *preq_k = nullptr, *preq_v = nullptr;
        if (ip > 0) {
            DepthStatePtrs stp{};
            for (int b = 0; b < n_blocks; ++b) stp.p[b] = block_ptrs[b];
            stp.p[n_blocks] = d_cur;
            stp.count = n_blocks + 1;
            const float* q_res = (const float*)m.trunk_ptr_stage(cur_stage, "model.llm.attn_res.attn_queries." + std::to_string(ip - 1));
            const int nq = is_swa ? 1 : 3;
            if (!has_msg) {
                if (normq8_act) {   // ink/normq8 (class A): fuse pre-attn Q8_1_G64 emission into attn_res_mix
                    ink_normq8::attn_res_mix(stp, q_res, d_mixed, nq, M, kInkHidden,
                                             nw_q, is_swa ? nullptr : nw_k, is_swa ? nullptr : nw_v,
                                             d_normq8_q[0], is_swa ? nullptr : d_normq8_q[1], is_swa ? nullptr : d_normq8_q[2], st);
                    preq_q = d_normq8_q[0];
                    preq_k = is_swa ? d_normq8_q[0] : d_normq8_q[1];
                    preq_v = is_swa ? d_normq8_q[0] : d_normq8_q[2];
                } else {
                    k_ink_attn_res_mix<<<M, 256, 0, st>>>(stp, q_res, d_mixed, nq, M, kInkHidden, nw_q, is_swa ? nullptr : nw_k, is_swa ? nullptr : nw_v);
                }
                in_q = d_mixed;
                in_k = is_swa ? d_mixed : (d_mixed + 1 * n_hid);
                in_v = is_swa ? d_mixed : (d_mixed + 2 * n_hid);
            } else {
                k_ink_attn_res_3x_cat_rms<<<dim3(M, 4), 256, 0, st>>>(
                    stp, q_res, is_swa, *bank_stp, m.d_msg_queries[ip - m.man.c.core_start],
                    d_mixed, d_msgs, (M <= 16) ? d_ctrl_cat : nullptr, M, kInkHidden);
                const float* src0 = d_mixed;
                const float* src1 = d_mixed + 1 * n_hid;
                const float* src2 = d_mixed + 2 * n_hid;
                const float* wd0 = (const float*)m.trunk_ptr_stage(cur_stage, p + ".controllers.attn.down_weight");
                const float* wg0 = (const float*)m.trunk_ptr_stage(cur_stage, p + ".controllers.attn.gain_weight");
                const float* wf0 = (const float*)m.trunk_ptr_stage(cur_stage, p + ".controllers.attn.forget_weight");
                const float* wd1 = (const float*)m.trunk_ptr_stage(cur_stage, p + ".controllers.k.down_weight");
                const float* wg1 = (const float*)m.trunk_ptr_stage(cur_stage, p + ".controllers.k.gain_weight");
                const float* wf1 = (const float*)m.trunk_ptr_stage(cur_stage, p + ".controllers.k.forget_weight");
                const float* wd2 = (const float*)m.trunk_ptr_stage(cur_stage, p + ".controllers.v.down_weight");
                const float* wg2 = (const float*)m.trunk_ptr_stage(cur_stage, p + ".controllers.v.gain_weight");
                const float* wf2 = (const float*)m.trunk_ptr_stage(cur_stage, p + ".controllers.v.forget_weight");
                if (M <= 16) {
                    constexpr int D = kInkHidden, D2 = 2 * kInkHidden;
                    const bool rmf = !m.ctrl_fp16 && ink_trace::rmf();   // ink/rmf (class A); ink/ctrl16 uses separate rms_norm_3x
                    if (rmf) ink_trace::rmf_ran();
                    if (ink_trace::ctrlf_on()) ink_trace::ctrlf_ran(1, M);   // ink/ctrlf
                    if (!m.ctrl_fp16 && ink_trace::rm_ctl()) {   // ink/rm (class A): the 3 chains of the visit (gate, blend, norm) in one launch
                        ink_trace::rm_ran(2);
                        k_ink_rm_ctrl_3x_smallM<<<dim3(M, 3), 256, 0, st>>>(
                            d_ctrl_cat, wd0, wd1, wd2, wg0, wg1, wg2, wf0, wf1, wf2, src0, src1, src2, d_msgs,
                            d_inp0, d_inp1, d_inp2, nw_q, nw_k, nw_v, M, D);
                    } else
                    if (m.ctrl_fp16) {   // ink/ctrl16 (class B): FP16 3x controller weights, 2x less DRAM
                        ink_ctrl16::down_apply_3x_smallM(
                            d_ctrl_cat, src0, src1, src2, d_msgs,
                            reinterpret_cast<const __half*>(wd0), reinterpret_cast<const __half*>(wd1), reinterpret_cast<const __half*>(wd2),
                            reinterpret_cast<const __half*>(wg0), reinterpret_cast<const __half*>(wg1), reinterpret_cast<const __half*>(wg2),
                            reinterpret_cast<const __half*>(wf0), reinterpret_cast<const __half*>(wf1), reinterpret_cast<const __half*>(wf2),
                            d_ctrl_gate, d_inp0, d_inp1, d_inp2, M, D, D2, m.ctrl16_res, st);
                    } else if (M == 1) {
                        if (ink_trace::ctrlf_on()) k_ink_ctrl_3x_down_sb<1><<<dim3(kInkGateRank, 3), 256, 0, st>>>(d_ctrl_cat, wd0, wd1, wd2, d_ctrl_gate, M, D2); else   // ink/ctrlf
                        k_ink_ctrl_3x_down_smallM<1><<<dim3(kInkGateRank, 3), 256, 0, st>>>(d_ctrl_cat, wd0, wd1, wd2, d_ctrl_gate, M, D2);
                        if (rmf) k_ink_ctrl_3x_apply_rms_smallM<1><<<dim3(D / 16, 3), 256, 0, st>>>(src0, src1, src2, d_msgs, d_ctrl_gate, wg0, wg1, wg2, wf0, wf1, wf2, d_inp0, d_inp1, d_inp2, nw_q, nw_k, nw_v, M, D);
                        else     k_ink_ctrl_3x_apply_smallM<1><<<dim3(D / 16, 3), 256, 0, st>>>(src0, src1, src2, d_msgs, d_ctrl_gate, wg0, wg1, wg2, wf0, wf1, wf2, d_inp0, d_inp1, d_inp2, M, D);
                    } else if (M <= 4) {
                        if (ink_trace::ctrlf_on()) k_ink_ctrl_3x_down_sb<4><<<dim3(kInkGateRank, 3), 256, 0, st>>>(d_ctrl_cat, wd0, wd1, wd2, d_ctrl_gate, M, D2); else   // ink/ctrlf
                        k_ink_ctrl_3x_down_smallM<4><<<dim3(kInkGateRank, 3), 256, 0, st>>>(d_ctrl_cat, wd0, wd1, wd2, d_ctrl_gate, M, D2);
                        if (rmf) k_ink_ctrl_3x_apply_rms_smallM<4><<<dim3(D / 16, 3), 256, 0, st>>>(src0, src1, src2, d_msgs, d_ctrl_gate, wg0, wg1, wg2, wf0, wf1, wf2, d_inp0, d_inp1, d_inp2, nw_q, nw_k, nw_v, M, D);
                        else     k_ink_ctrl_3x_apply_smallM<4><<<dim3(D / 16, 3), 256, 0, st>>>(src0, src1, src2, d_msgs, d_ctrl_gate, wg0, wg1, wg2, wf0, wf1, wf2, d_inp0, d_inp1, d_inp2, M, D);
                    } else if (M <= 8) {
                        if (ink_trace::ctrlf_on()) k_ink_ctrl_3x_down_sb<8><<<dim3(kInkGateRank, 3), 256, 0, st>>>(d_ctrl_cat, wd0, wd1, wd2, d_ctrl_gate, M, D2); else   // ink/ctrlf
                        k_ink_ctrl_3x_down_smallM<8><<<dim3(kInkGateRank, 3), 256, 0, st>>>(d_ctrl_cat, wd0, wd1, wd2, d_ctrl_gate, M, D2);
                        if (rmf) k_ink_ctrl_3x_apply_rms_smallM<8><<<dim3(D / 16, 3), 256, 0, st>>>(src0, src1, src2, d_msgs, d_ctrl_gate, wg0, wg1, wg2, wf0, wf1, wf2, d_inp0, d_inp1, d_inp2, nw_q, nw_k, nw_v, M, D);
                        else     k_ink_ctrl_3x_apply_smallM<8><<<dim3(D / 16, 3), 256, 0, st>>>(src0, src1, src2, d_msgs, d_ctrl_gate, wg0, wg1, wg2, wf0, wf1, wf2, d_inp0, d_inp1, d_inp2, M, D);
                    } else {
                        if (ink_trace::ctrlf_on()) k_ink_ctrl_3x_down_sb<16><<<dim3(kInkGateRank, 3), 256, 0, st>>>(d_ctrl_cat, wd0, wd1, wd2, d_ctrl_gate, M, D2); else   // ink/ctrlf
                        k_ink_ctrl_3x_down_smallM<16><<<dim3(kInkGateRank, 3), 256, 0, st>>>(d_ctrl_cat, wd0, wd1, wd2, d_ctrl_gate, M, D2);
                        if (rmf) k_ink_ctrl_3x_apply_rms_smallM<16><<<dim3(D / 16, 3), 256, 0, st>>>(src0, src1, src2, d_msgs, d_ctrl_gate, wg0, wg1, wg2, wf0, wf1, wf2, d_inp0, d_inp1, d_inp2, nw_q, nw_k, nw_v, M, D);
                        else     k_ink_ctrl_3x_apply_smallM<16><<<dim3(D / 16, 3), 256, 0, st>>>(src0, src1, src2, d_msgs, d_ctrl_gate, wg0, wg1, wg2, wf0, wf1, wf2, d_inp0, d_inp1, d_inp2, M, D);
                    }
                    if (!(!m.ctrl_fp16 && ink_trace::rm_ctl()))   // ink/rm: the fused launch did the three norms
                    if (!rmf) {
                        if (normq8_act) {   // ink/normq8 (class A): fuse 3-stream Q8_1_G64 emission into rms_norm_3x
                            ink_normq8::rms_norm_3x(d_inp0, d_inp1, d_inp2, nw_q, nw_k, nw_v, d_normq8_q[0], d_normq8_q[1], d_normq8_q[2], M, D, st);
                            preq_q = d_normq8_q[0]; preq_k = d_normq8_q[1]; preq_v = d_normq8_q[2];
                        } else {
                            k_ink_rms_norm_3x<<<dim3(M, 3), 256, 0, st>>>(d_inp0, d_inp1, d_inp2, nw_q, nw_k, nw_v, M, D);   // ink/rmf: else done by the apply
                        }
                    }
                } else {
                    run_loop_control_norm(src0, d_msgs + 0 * n_hid, wd0, wg0, wf0, nw_q, d_inp0, M, false, exact_x);
                    run_loop_control_norm(src1, d_msgs + 1 * n_hid, wd1, wg1, wf1, nw_k, d_inp1, M, false, exact_x);
                    run_loop_control_norm(src2, d_msgs + 2 * n_hid, wd2, wg2, wf2, nw_v, d_inp2, M, false, exact_x);
                }
                in_q = d_inp0; in_k = d_inp1; in_v = d_inp2;
            }
        } else {
            if (normq8_act) {   // ink/normq8 (class A): fuse ip==0 pre-attn Q8_1_G64 emission
                ink_normq8::rms_norm(d_cur, nw_q, d_inp0, d_normq8_q[0], M, kInkHidden, st);
                preq_q = preq_k = preq_v = d_normq8_q[0];
            } else {
                k_ink_rms_norm<<<M, 256, 0, st>>>(d_cur, nw_q, d_inp0, nullptr, M, kInkHidden);
            }
            in_q = in_k = in_v = d_inp0;
        }

        // 3. Fused Q, K, V, R, Gate_Attn, Sinks projections (1 launch on SWA-no-msg at M<=16 -> 1,500+ GB/s!)
        prof_mark_end(0); prof_mark_start();
        const bool share_qkv = (in_q == in_k && in_q == in_v);
        bool ink_b1_dyn = false;   // ink/b1 LM: the dynamic K/V tap rows were made by the LM launch
        const bool ink_b1_lm = (M == 1) && ink_trace::b1_lm() > 0 && ink_b1_proj_m1(p, is_swa, in_q, in_k, in_v, ink_b1_dyn);        // ink/RTSNK SNK (class A): the visit's small F32 GEMVs (the attention sinks; on a global layer the two dynamic K/V tap
        // rows) in one launch (k_ink_snk_f32_m1, at the tap-projection point below). The pack must store them F32 with
        // K = kInkHidden, else the visit keeps the shipped calls. M = 1 only.
        const auto* rt_snk_ti = m.man.find(p + ".attn.attn_sink_proj.weight");
        const bool rt_snk = (M == 1) && ink_trace::rt_snk() && rt_snk_ti != nullptr && rt_snk_ti->fmt == FMT_F32
                            && (int)rt_snk_ti->cols() == kInkHidden;

        if (ink_b1_lm) {
            // ink/b1 LM: q, r, gate, sink, k and v were made by the one launch of ink_b1_proj_m1
        } else if ((M <= 16 || (exact_x && ink_trace::msf())) && share_qkv) {   // ink/msf (v8 c: msf gate): exact GEMV order for M in 17..32
            const std::string names[5] = {
                p + ".attn.wq_du.weight", p + ".attn.wr_du.weight", p + ".attn.gate_attn.weight",
                p + ".attn.wk_dv.weight", p + ".attn.wv_dv.weight"
            };
            float* ys[5] = { d_q, d_r, d_gate_attn, d_k_raw, d_v_raw };
            linear_multi(names, ys, 5, in_q, M, exact_x, preq_q);
            if (!rt_snk)   // ink/RTSNK SNK: the fused launch below writes the sinks
                linear(p + ".attn.attn_sink_proj.weight", in_q, d_sinks, M, 0, false, exact_x, preq_q);
        } else if (M <= 16 || (exact_x && ink_trace::msf())) {   // ink/msf (v8 c)
            const std::string names[3] = {
                p + ".attn.wq_du.weight", p + ".attn.wr_du.weight", p + ".attn.gate_attn.weight"
            };
            float* ys[3] = { d_q, d_r, d_gate_attn };
            linear_multi(names, ys, 3, in_q, M, exact_x, preq_q);
            if (!rt_snk)   // ink/RTSNK SNK: the fused launch below writes the sinks
                linear(p + ".attn.attn_sink_proj.weight", in_q, d_sinks, M, 0, false, exact_x, preq_q);
            linear(p + ".attn.wk_dv.weight", in_k, d_k_raw, M, 0, false, exact_x, preq_k);
            linear(p + ".attn.wv_dv.weight", in_v, d_v_raw, M, 0, false, exact_x, preq_v);
        } else {
            linear(p + ".attn.wq_du.weight", in_q, d_q, M, 0, false);
            linear(p + ".attn.wr_du.weight", in_q, d_r, M, 0, true);
            linear(p + ".attn.gate_attn.weight", in_q, d_gate_attn, M, 0, true);
            linear(p + ".attn.attn_sink_proj.weight", in_q, d_sinks, M, 0, false);
            linear(p + ".attn.wk_dv.weight", in_k, d_k_raw, M, 0, share_qkv);
            linear(p + ".attn.wv_dv.weight", in_v, d_v_raw, M, 0, share_qkv);
        }

        // 4. Dynamic K/V ShortConv tap projections on global layers
        float* k_dyn_ptr = nullptr;
        float* v_dyn_ptr = nullptr;
        if (rt_snk) {   // ink/RTSNK SNK (class A): the sinks and, on a global layer, the two dynamic K/V tap rows in one launch.
                        // The sinks are read by the attention of this visit below; the write moved here from stage 1, so a
                        // kernel between stage 1 and here must not read d_sinks.
            ink_trace::rtsnk_ran(2);
            InkRtSnkF32 sp{};
            sp.s[0].W = (const float*)m.trunk_ptr_stage(cur_stage, p + ".attn.attn_sink_proj.weight");
            sp.s[0].X = in_q;
            sp.s[0].Y = d_sinks;
            sp.s[0].N = (int)rt_snk_ti->rows();
            sp.count = 1;
            if (!is_swa) {
                const auto* tk = m.man.find(p + ".attn.k_sconv.weight_proj");
                const auto* tv = m.man.find(p + ".attn.v_sconv.weight_proj");
                if (!ink_b1_dyn && tk && tv && tk->fmt == FMT_F32 && tv->fmt == FMT_F32
                    && (int)tk->cols() == kInkHidden && (int)tv->cols() == kInkHidden) {   // ink/b1 LM: else the LM launch made them
                    sp.s[1].W = (const float*)m.trunk_ptr_stage(cur_stage, p + ".attn.k_sconv.weight_proj");
                    sp.s[1].X = in_k;
                    sp.s[1].Y = d_k_dyn;
                    sp.s[1].N = (int)tk->rows();
                    sp.s[2].W = (const float*)m.trunk_ptr_stage(cur_stage, p + ".attn.v_sconv.weight_proj");
                    sp.s[2].X = in_v;
                    sp.s[2].Y = d_v_dyn;
                    sp.s[2].N = (int)tv->rows();
                    sp.count = 3;
                } else if (!ink_b1_dyn) {   // the shipped tap calls (the tensors are not F32 with K = kInkHidden)
                    linear(p + ".attn.k_sconv.weight_proj", in_k, d_k_dyn, M);
                    linear(p + ".attn.v_sconv.weight_proj", in_v, d_v_dyn, M);
                }
                k_dyn_ptr = d_k_dyn;
                v_dyn_ptr = d_v_dyn;
            }
            sp.cumN[0] = 0;
            for (int q = 0; q < sp.count; ++q) sp.cumN[q + 1] = sp.cumN[q] + sp.s[q].N;
            k_ink_snk_f32_m1<<<(sp.cumN[sp.count] + 7) / 8, 256, 0, st>>>(sp, kInkHidden);
        } else
        if (!is_swa) {
            if (!ink_b1_dyn) {   // ink/b1 LM: else the LM launch made them
                linear(p + ".attn.k_sconv.weight_proj", in_k, d_k_dyn, M, 0, false, exact_x && ink_trace::msf());   // ink/msf (v8 c: msf gate)
                linear(p + ".attn.v_sconv.weight_proj", in_v, d_v_dyn, M, 0, false, exact_x && ink_trace::msf());
            }
            k_dyn_ptr = d_k_dyn;
            v_dyn_ptr = d_v_dyn;
        }
        prof_mark_end(1); prof_mark_start();
        auto run_sconv_uniform = [&](const float* src, const float* sw, const float* dyn, float* dst, int C, int ch_off, int nh, bool add_to_out = false) {
            float* hbase = d_sconv_pool[visit] + (size_t)ch_off * 3 * max_slots;
            if (mode == 0) {
                float* hslot = hbase + (size_t)slot0 * 3 * C;
                if (M > 16) {
                    dim3 g((C + 255) / 256, (M + 15) / 16);
                    k_ink_sconv4_seq_par<<<g, 256, 0, st>>>(src, sw, dyn, hslot, dst, M, C, nh, add_to_out);
                    k_ink_sconv4_save_hist<<<(C + 255) / 256, 256, 0, st>>>(src, hslot, M, C);
                } else {
                    k_ink_sconv4_seq<<<(C + 255) / 256, 256, 0, st>>>(src, sw, dyn, hslot, dst, M, C, nh, true, add_to_out);
                }
            } else if (mode == 1) {
                dim3 g((C + 255) / 256, M);
                k_ink_sconv4_batched<<<g, 256, 0, st>>>(src, sw, dyn, hbase, d_slots, dst, M, C, nh, add_to_out);
            } else {
                dim3 g((C + 255) / 256, M);
                const bool msf_sl = forest_mode && (ink_trace::msf_fault() != 1);   // ink/msf
                k_ink_sconv4_tree<<<g, 256, 0, st>>>(
                    src, sw, dyn, msf_sl ? hbase : (hbase + (size_t)slot0 * 3 * C), d_sconv_lag, dst,
                    d_stage_sconv + (size_t)visit * tree_cap * kInkSconvCh, ch_off, M, C, nh, add_to_out,
                    msf_sl ? d_slots : nullptr);
            }
        };

        // 5-6. FUSED Post-QKV (K/V ShortConv4 + Q/K/V/R Clip + V RMSNorm + Global Tau + KV Write/Stage) in 1 launch for decode/batched/tree!
        const auto& ti_qc = m.tinfo(p + ".attn.q_l2_clip.scale");
        const auto& ti_rc = m.tinfo(p + ".attn.rel_l2_clip.scale");
        const float* p_qc = (const float*)m.trunk_ptr_stage(cur_stage, p + ".attn.q_l2_clip.scale");
        const float* p_rc = (const float*)m.trunk_ptr_stage(cur_stage, p + ".attn.rel_l2_clip.scale");
        const int qc_elems = (int)(ti_qc.bytes / 4);
        const int rc_elems = (int)(ti_rc.bytes / 4);
        if ((mode == 0 && M == 1) || mode == 1 || mode == 2) {
            float* hk_pool = d_sconv_pool[visit];
            float* hv_pool = d_sconv_pool[visit] + (size_t)kInkKVDim * 3 * max_slots;
            k_ink_post_qkv_fused<<<dim3(64, M), 128, 0, st>>>(
                d_q, p_qc, qc_elems,
                d_k_raw, d_v_raw, m.d_sconv_k[ip], m.d_sconv_v[ip],
                k_dyn_ptr, v_dyn_ptr, hk_pool, hv_pool,
                d_k, d_v, d_r, p_rc, rc_elems,
                (mode == 1 || (mode == 2 && forest_mode && ink_trace::msf_fault() != 1)) ? d_slots : nullptr, slot0, d_pos,   // ink/msf
                (mode == 2) ? d_sconv_lag : nullptr,
                (mode == 2) ? (d_stage_k + (size_t)visit * tree_cap * kInkKVDim) : nullptr,
                (mode == 2) ? (d_stage_v + (size_t)visit * tree_cap * kInkKVDim) : nullptr,
                (mode == 2) ? (d_stage_sconv + (size_t)visit * tree_cap * kInkSconvCh) : nullptr,
                kv_desc[visit], !is_swa, mode, M);
        } else {
            run_sconv_uniform(d_k_raw, m.d_sconv_k[ip], k_dyn_ptr, d_k, kInkKVDim, 0, kInkKVHeads);
            run_sconv_uniform(d_v_raw, m.d_sconv_v[ip], v_dyn_ptr, d_v, kInkKVDim, kInkKVDim, kInkKVHeads);
            k_ink_qkvr_clip_tau<<<dim3(64, M), 128, 0, st>>>(
                d_q, p_qc, qc_elems,
                d_k, d_v, d_r, p_rc, rc_elems,
                d_pos, !is_swa, M);
            k_ink_kv_write<<<dim3(kInkKVHeads, M), 128, 0, st>>>(d_k, d_v, nullptr, slot0, d_pos, kv_desc[visit], M);
        }

        // ink/xpf (MO-1, class A): pass-to-pass L2 prefetch on core passes 2..n_passes during DRAM-idle attention/norm/route
        const int xpf_core_len = m.man.c.core_end - m.man.c.core_start;
        const int xpf_coda_v0  = m.man.c.core_start + m.man.c.num_passes * xpf_core_len;
        const bool xpf_in_core = (xpf_core_len > 0 && xpf_core_len <= ink_xpf::kMaxCoreLayers &&
                                  visit >= m.man.c.core_start && visit < xpf_coda_v0 &&
                                  ip >= m.man.c.core_start && ip < m.man.c.core_end);
        const int xpf_pass = xpf_in_core ? ((visit - m.man.c.core_start) / xpf_core_len) : -1;
        const int xpf_slot = xpf_in_core ? (ip - m.man.c.core_start) : -1;
        const bool xpf_ok  = ink_trace::xpf_on() && xpf.ready && xpf_in_core && !m.ls_active && !m.ep2_active &&
                             !m.layer_has_host[ip] && !m.hybrid.b1_layer(ip, M) && cur_stage == 0 && M <= 16 &&   // one/ink7b1
                             (mode == 2 || (mode == 0 && M == 1) || (mode == 1 && M <= 16)) &&
                             m.d_sec4 != nullptr && m.d_experts[ip] != nullptr;
        bool xpf_armed = false;
        if (xpf_ok && xpf_pass > 0 && (is_swa || xpf.glob_mode == 2)) {
            xpf.fork_prefetch(st, m.sec4_stage(cur_stage), m.d_experts[ip], xpf_slot);
            xpf_armed = true;
        }
        // 7. RelPos Table + Fused Sink Flash-GQA (Adaptive Split-K 16/32 for M==1 (#6591), O(1)-VRAM KV-Tiled TC for prefill M>=128 (#6609/#6605)!)
        prof_mark_end(2); prof_mark_start();
        {
            const int cur_cc = m.ls_active ? m.stage_cc[cur_stage] : m.sm_cc;
            dim3 gr(kInkHeads, M);
            bool relf_done = false;   // ink/relf
            if (ink_trace::relf() && (M <= 16 || mode == 2) && !(mode == 2 && M >= 2 && ink_trace::r1v())) {   // ink/relf
                const int n_sp = (M == 1 || (mode == 2 && ink_trace::b1_vsplit())) ? (is_swa ? 16 : kInkAttnMaxSplits) : kInkAttnSplits;   // ink/relf
                const dim3 gsp(kInkKVHeads, n_sp, M);   // ink/relf
                const int32_t* attn_slots = (mode == 1 || (mode == 2 && forest_mode && ink_trace::msf_fault() != 1)) ? d_slots : nullptr;   // ink/relf
                const uint8_t* attn_dep = (mode == 2 && !(forest_mode && ink_trace::msf_fault() == 2)) ? d_tree_dep : nullptr;   // ink/relf
                const float* relf_proj = (const float*)m.trunk_ptr_stage(cur_stage, p + ".attn.rel_logits_proj.proj");   // ink/relf
                relf_done = ink_relf_launch(gsp, st, d_q, d_r, relf_proj, d_sinks, kv_desc[visit], attn_slots, slot0, d_pos,   // ink/relf
                    (mode == 2) ? d_k : nullptr, (mode == 2) ? d_v : nullptr, (mode == 2) ? d_tree_anc : nullptr, attn_dep,   // ink/relf
                    p0_val, d_attn_pm, d_attn_pl, d_attn_po, M, n_sp);   // ink/relf
                if (relf_done) k_ink_flash_gqa_merge<<<gr, 128, 0, st>>>(d_attn_pm, d_attn_pl, d_attn_po, d_gate_attn, d_attn_out, M, n_sp);   // ink/relf
            }   // ink/relf
            if (!relf_done) {   // ink/relf
            // ink/fg (INK_PF_FLASH_GQA=1|2|4): a read chunk runs the fused kernel; a global visit that reads host KV rows keeps the parent path
            const int fg_md = ink_trace::fg_mode();
            const bool fg_host = (!is_swa && kv_desc[visit].host_cap > 0 && (p0_val + M - 1) >= kv_desc[visit].dev_cap);
            const bool fg_use = (fg_md > 0 && mode == 0 && M >= 128 && cur_cc >= 80 && !m.ls_active && !fg_host && ip < 24 &&
                                 ((fg_md != 2 && fg_md != 4) || d_fg_rel_T != nullptr));   // ink/fg3: modes 1 and 3 need no d_fg_rel_T
            if (fg_md > 0 && mode == 0 && M >= 128 && fg_host) ink_trace::fg_fb(M, p0_val, kv_desc[visit].dev_cap);
            if (!(fg_use && (fg_md == 2 || fg_md == 4))) {   // ink/fg mode 2 and 4: the kernel makes the bias from rel_proj_T (no k_ink_rel_table)
            if (M >= 2 && M <= 16 && ink_trace::attsh()) {   // ink/attsh (class A): shared rel_proj across M nodes
                k_ink_rel_table_sh<<<dim3(kInkHeads, 4), 256, 0, st>>>(d_r, (const float*)m.trunk_ptr_stage(cur_stage, p + ".attn.rel_logits_proj.proj"), d_rel_table, M);
            } else {
                k_ink_rel_table<<<gr, 256, 0, st>>>(d_r, (const float*)m.trunk_ptr_stage(cur_stage, p + ".attn.rel_logits_proj.proj"), d_rel_table, M);
            }
            }
            if (M <= 16 || mode == 2) {
                const int n_sp = strata_fv_nsp((M == 1 || (mode == 2 && ink_trace::b1_vsplit())) ? (is_swa ? 16 : kInkAttnMaxSplits)
                                                                                   : kInkAttnSplits, mode == 2 ? M : 0, kInkAttnMaxSplits);   // ink/b1 VSPLIT; one/para-flatv: off = the parent count
                dim3 gsp(kInkKVHeads, n_sp, M);
                const bool use_attsh = (mode == 2 && !forest_mode && M >= 2 && M <= 16 && ink_trace::attsh());   // ink/attsh (exact-reordered); inv-rec: not in a forest (sh8 has no slots / dep)
                const int attsh_cap = (int)std::max<size_t>((size_t)kInkAttnMaxSplits,
                    (size_t)tree_cap * (ink_trace::b1_vsplit() ? kInkAttnMaxSplits : kInkAttnSplits));   // ink/attsh: <= sp_cap of d_attn_pm/pl/po
                const int n_sp_sh = use_attsh ? std::max(1, std::min(is_swa ? 16 : kInkAttnMaxSplits, attsh_cap / M)) : n_sp;   // ink/attsh: M x n_sp <= sp_cap
                const int32_t* attn_slots = (mode == 1 || (mode == 2 && forest_mode && ink_trace::msf_fault() != 1)) ? d_slots : nullptr;   // ink/msf
                const uint8_t* attn_dep = (mode == 2 && !(forest_mode && ink_trace::msf_fault() == 2)) ? d_tree_dep : nullptr;   // ink/msf: fault 2 forces scalar tp0
                bool tc_done = false;
                const bool tcms_fo = (mode == 2 && forest_mode && attn_slots != nullptr && attn_dep != nullptr && ink_trace::tcms() && ink_trace::msf_fault() == 0);   // one/gap-tcms: STRATA_ONE_TCMS=1; unset = false = the parent
                if (!is_swa && ink_trace::tcattn() && ((mode == 2 && (attn_slots == nullptr || tcms_fo) && M <= tree_cap) || (mode == 0 && M <= 16) || (mode == 1 && M <= tree_cap))) {   // ink/tcattn (class B)
                    tc_done = ink_tcattn::launch(st, d_q, d_rel_table, d_sinks, kv_desc[visit], (mode == 1 || tcms_fo) ? attn_slots : nullptr, slot0, d_pos,
                                                 (mode == 2) ? d_k : nullptr, (mode == 2) ? d_v : nullptr,
                                                 (mode == 2) ? d_tree_anc : nullptr, (mode == 2) ? attn_dep : nullptr,
                                                 (int)kInkMaxTreeDepth, d_attn_pm, d_attn_pl, d_attn_po, M, mode, tcms_fo);   // one/gap-tcms
                }
                if (tc_done) {
                    ink_tcattn::merge(st, d_attn_pm, d_attn_pl, d_attn_po, d_gate_attn, d_attn_out, d_pos, mode == 2, kv_desc[visit].cap_pos, M, tcms_fo ? attn_dep : nullptr);   // one/gap-tcms
                } else {
                if (use_attsh) {   // ink/attsh: 8-warp cooperative KV stage, 0 MiB extra VRAM
                    ink_trace::attsh_ran(M, n_sp_sh, is_swa ? 1 : 0, attsh_cap);
                    k_ink_flash_gqa_splitk_sh8<<<dim3(kInkKVHeads, n_sp_sh, (M + 7) / 8), 256, 0, st>>>(
                        d_q, d_rel_table, d_sinks,
                        kv_desc[visit], slot0, d_pos,
                        d_k, d_v, d_tree_anc,
                        p0_val, d_attn_pm, d_attn_pl, d_attn_po, M, n_sp_sh);
                } else
                if (ink_trace::skva_mode() > 0 && mode == 2 && !is_swa && M >= 2 && attn_slots == nullptr &&   // ink/skva (class A)
                    ink_skva::launch(st, d_q, d_rel_table, d_sinks, kv_desc[visit], slot0, d_pos, d_k, d_v, d_tree_anc,
                                     d_attn_pm, d_attn_pl, d_attn_po, M, n_sp)) {
                } else
                if (mode == 2 && M >= 2 && (ink_trace::r1v() || strata_fv_on())) {   // ink/r1v (class A): 4 tree nodes a block, the parent order; one/para-flatv: R1V2 (class B)
                    ink_trace::r1v_ran(M, n_sp);
                    k_ink_flash_gqa_splitk_g4<<<dim3(kInkKVHeads, n_sp, (M + 3) / 4), 128, 0, st>>>(
                        d_q, d_rel_table, d_sinks,
                        kv_desc[visit], attn_slots, slot0, d_pos,
                        d_k, d_v, d_tree_anc, attn_dep,
                        p0_val, d_attn_pm, d_attn_pl, d_attn_po, M, n_sp);
                } else
                if (ink_trace::atpf() && ink_atpf_launch(gsp, st, d_q, d_rel_table, d_sinks, kv_desc[visit], attn_slots, slot0, d_pos,   // ink/atpf
                        (mode == 2) ? d_k : nullptr, (mode == 2) ? d_v : nullptr, (mode == 2) ? d_tree_anc : nullptr, attn_dep,   // ink/atpf
                        p0_val, d_attn_pm, d_attn_pl, d_attn_po, M, n_sp)) {   // ink/atpf: the copy ran (class A); else the parent below
                } else   // ink/atpf
                if (ink_trace::attmma() && kv_desc[visit].kv_fmt == (uint8_t)InkKvDtype::FP16 && mode != 2) {   // ink/ATTMMA (class B)
                    ink_trace::attmma_ran((int)kv_desc[visit].kv_fmt, M, n_sp);
                    k_ink_attmma_splitk<<<gsp, 128, 0, st>>>(
                        d_q, d_rel_table, d_sinks,
                        kv_desc[visit], (mode == 1) ? d_slots : nullptr, slot0, d_pos,
                        d_attn_pm, d_attn_pl, d_attn_po, M, n_sp);
                } else
                if (ink_trace::attilp3() && ink_attilp3_launch(gsp, st, d_q, d_rel_table, d_sinks, kv_desc[visit], attn_slots, slot0, d_pos,   // ink/attilp3
                        (mode == 2) ? d_k : nullptr, (mode == 2) ? d_v : nullptr, (mode == 2) ? d_tree_anc : nullptr, attn_dep,   // ink/attilp3
                        p0_val, d_attn_pm, d_attn_pl, d_attn_po, M, n_sp)) {   // ink/attilp3: the copy ran (class A); else the parent below
                } else   // ink/attilp3
                k_ink_flash_gqa_splitk<<<gsp, 128, 0, st>>>(
                    d_q, d_rel_table, d_sinks,
                    kv_desc[visit], attn_slots, slot0, d_pos,
                    (mode == 2) ? d_k : nullptr, (mode == 2) ? d_v : nullptr,
                    (mode == 2) ? d_tree_anc : nullptr, attn_dep,
                    p0_val, d_attn_pm, d_attn_pl, d_attn_po, M, n_sp);
                k_ink_flash_gqa_merge<<<gr, 128, 0, st>>>(d_attn_pm, d_attn_pl, d_attn_po, d_gate_attn, d_attn_out, M, use_attsh ? n_sp_sh : n_sp);   // ink/attsh
                }
            } else if (fg_use) {   // ink/fg: upstream v0.2.23 fused read-chunk attention (k_ink_flash_pf_mma / k_flash_gqa_pf_fp16acc)
                ink_trace::fg_ran(fg_md, M, p0_val, d_pf_q != nullptr ? 1 : 0);
                if (fg_md == 2 || fg_md == 4) {
                    if (!fg_rel_T_ok[ip]) {
                        inkfg::k_ink_fg_rel_T<<<(kInkRelExtent + 255) / 256, 256, 0, st>>>(
                            (const float*)m.trunk_ptr_stage(cur_stage, p + ".attn.rel_logits_proj.proj"), d_fg_rel_T + (size_t)ip * kInkRelExtent * 8u);
                        fg_rel_T_ok[ip] = true;
                    }
                    if (fg_md == 4) {   // ink/fgpf8 (UB-T6): the FP8 prefetch form; SWA tile 32, global tile 64
                        if (is_swa) inkfg::k_ink_fg_pf_pf8<32><<<dim3(kInkHeads, (M + 63) / 64), 128, 0, st>>>(
                            d_q, d_r, d_fg_rel_T + (size_t)ip * kInkRelExtent * 8u, d_sinks, d_gate_attn, kv_desc[visit], slot0, p0_val, M, d_attn_out);
                        else inkfg::k_ink_fg_pf_pf8<64><<<dim3(kInkHeads, (M + 63) / 64), 128, 0, st>>>(
                            d_q, d_r, d_fg_rel_T + (size_t)ip * kInkRelExtent * 8u, d_sinks, d_gate_attn, kv_desc[visit], slot0, p0_val, M, d_attn_out);
                    } else
                    inkfg::k_ink_fg_pf_fp16acc<64><<<dim3(kInkHeads, (M + 63) / 64), 128, 0, st>>>(
                        d_q, d_r, d_fg_rel_T + (size_t)ip * kInkRelExtent * 8u, d_sinks, d_gate_attn, kv_desc[visit], slot0, p0_val, M, d_attn_out);
                } else if (fg_md == 3) {   // ink/fg3: the BF16 form (the rounding and the softmax order of the parent branch below)
                    inkfg::k_ink_fg_pf_bf16<<<dim3((M + 63) / 64, kInkHeads), 128, 0, st>>>(
                        d_q, kv_desc[visit], d_rel_table, d_sinks, d_gate_attn, slot0, p0_val, M, is_swa, kInkPfKvTile, d_attn_out);
                } else {
                    inkfg::k_ink_fg_pf_mma<<<dim3((M + 63) / 64, kInkHeads), 128, 0, st>>>(
                        d_q, kv_desc[visit], d_rel_table, d_sinks, d_gate_attn, slot0, p0_val, M, is_swa, d_attn_out);
                }
            } else if (ink_trace::pfattn() && mode == 0 && M >= 32 && (cur_cc >= 70 || cur_cc == 60) && !ink_trace::msf2_pf_gqa3() && ensure_pf_attn(kInkPfKvTile)) {   // ink/pfattn (class B)
                ink_pfattn_launch(st, cublas, cur_cc, is_swa, slot0, p0_val, M, max_batch, kInkPfKvTile,
                                  kv_desc[visit], d_q, d_rel_table, d_sinks, d_gate_attn, d_attn_out,
                                  d_pf_q, d_pf_k, d_pf_v, d_pf_s, d_pf_p, d_pf_o, d_pf_ot, d_pf_m, d_pf_l, d_ctrl_gain);
            } else if (ink_trace::pfdet() ? (pfdet_path == 1 && mode == 0 && M >= 128 && (cur_cc >= 70 || cur_cc == 60)) : (mode == 0 && M >= 128 && (cur_cc >= 70 || cur_cc == 60) && !ink_trace::msf2_pf_gqa3() && ensure_pf_attn(kInkPfKvTile))) {   // ink/pfdet: the init path (no vf at the call) + ink/msf2: opt-in FP32 gqa3 prefill when INK_MSF2_PF_GQA3=1 (default 0 = BF16 TC matching n1/m-n2)
                // O(1)-VRAM KV-Tiled Online-Softmax Tensor Core Prefill Attention (fixed <= ~114 MiB even at 256K+ ctx!)
                const bool use_fp16_pf = (cur_cc < 80);
                const cudaDataType_t pf_dt = use_fp16_pf ? CUDA_R_16F : CUDA_R_16BF;
                const cublasGemmAlgo_t pf_algo = (cur_cc >= 70) ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
                const int k_start = is_swa ? std::max(0, p0_val - kInkSwaWin + 1) : 0;
                const int K_len = (p0_val + M) - k_start;
                if (use_fp16_pf) k_ink_pf_pack_q<true><<<dim3(kInkHeads, M), 128, 0, st>>>(d_q, d_pf_q, M);
                else             k_ink_pf_pack_q<false><<<dim3(kInkHeads, M), 128, 0, st>>>(d_q, d_pf_q, M);

                constexpr int Q_CH = 256;
                const float sc_qk = 0.08838834764831845f;
                const float one = 1.0f, zero = 0.0f;

                if (K_len <= kInkPfKvTile) {
                    if (use_fp16_pf) k_ink_pf_pack_kv<true><<<dim3(kInkKVHeads, K_len), 128, 0, st>>>(kv_desc[visit], slot0, k_start, K_len, d_pf_k, d_pf_v);
                    else             k_ink_pf_pack_kv<false><<<dim3(kInkKVHeads, K_len), 128, 0, st>>>(kv_desc[visit], slot0, k_start, K_len, d_pf_k, d_pf_v);
                    for (int q0 = 0; q0 < M; q0 += Q_CH) {
                        const int C = std::min(Q_CH, M - q0);
                        const int k_sub_beg = is_swa ? std::max(k_start, p0_val + q0 - kInkSwaWin + 1) : k_start;
                        const int k_sub_end = p0_val + q0 + C;
                        const int k_off = k_sub_beg - k_start;
                        const int K_sub = std::max(1, k_sub_end - k_sub_beg);
                        INK_CUBLAS_CK(cublasGemmStridedBatchedEx(
                            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            K_sub, C, kInkHeadDim, &sc_qk,
                            d_pf_k + (size_t)k_off * kInkHeadDim, pf_dt, kInkHeadDim, (long long)K_len * kInkHeadDim,
                            d_pf_q + (size_t)q0 * kInkHeadDim, pf_dt, kInkHeadDim, (long long)M * kInkHeadDim,
                            &zero, d_pf_s, CUDA_R_32F, K_sub, (long long)C * K_sub,
                            kInkHeads, CUBLAS_COMPUTE_32F, pf_algo));
                        if (use_fp16_pf) {
                            k_ink_pf_softmax_rel_sink<true><<<dim3(C, kInkHeads), 256, 0, st>>>(
                                d_pf_s, d_rel_table, d_sinks, d_pf_p, q0, C, k_sub_beg, K_sub, p0_val, is_swa);
                        } else {
                            k_ink_pf_softmax_rel_sink<false><<<dim3(C, kInkHeads), 256, 0, st>>>(
                                d_pf_s, d_rel_table, d_sinks, d_pf_p, q0, C, k_sub_beg, K_sub, p0_val, is_swa);
                        }
                        INK_CUBLAS_CK(cublasGemmStridedBatchedEx(
                            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            kInkHeadDim, C, K_sub, &one,
                            d_pf_v + (size_t)k_off * kInkHeadDim, pf_dt, kInkHeadDim, (long long)K_len * kInkHeadDim,
                            d_pf_p, pf_dt, K_sub, (long long)C * K_sub,
                            &zero, d_pf_o, CUDA_R_32F, kInkHeadDim, (long long)C * kInkHeadDim,
                            kInkHeads, CUBLAS_COMPUTE_32F, pf_algo));
                        k_ink_pf_unpack_o_gate<<<dim3(kInkHeads, C), 128, 0, st>>>(d_pf_o, d_gate_attn, d_attn_out, q0, C);
                    }
                } else {
                    // Long-context KV-Tiled Online-Softmax TC Attention (K_len > 2048 -> O(1) 114 MiB VRAM forever!)
                    float* d_alpha_tmp = d_ctrl_gain;  // [max_batch * 2304] >> 24 * 256 floats!
                    if (!(ink_trace::pk1() && ink_pk1_long(visit, slot0, M, p0_val, is_swa, k_start, use_fp16_pf, pf_dt, pf_algo, sc_qk, d_alpha_tmp, Q_CH)))   // ink/pk1
                    for (int q0 = 0; q0 < M; q0 += Q_CH) {
                        const int C = std::min(Q_CH, M - q0);
                        const int k_sub_beg = is_swa ? std::max(k_start, p0_val + q0 - kInkSwaWin + 1) : k_start;
                        const int k_sub_end = p0_val + q0 + C;
                        k_ink_pf_online_init<<<dim3(kInkHeads, C), 128, 0, st>>>(d_sinks, d_pf_m, d_pf_l, d_pf_o, q0, C);
                        for (int kt = k_sub_beg; kt < k_sub_end; kt += kInkPfKvTile) {
                            const int K_t = std::min(kInkPfKvTile, k_sub_end - kt);
                            const bool is_last = (kt + K_t >= k_sub_end);
                            if (use_fp16_pf) k_ink_pf_pack_kv<true><<<dim3(kInkKVHeads, K_t), 128, 0, st>>>(kv_desc[visit], slot0, kt, K_t, d_pf_k, d_pf_v);
                            else             k_ink_pf_pack_kv<false><<<dim3(kInkKVHeads, K_t), 128, 0, st>>>(kv_desc[visit], slot0, kt, K_t, d_pf_k, d_pf_v);
                            INK_CUBLAS_CK(cublasGemmStridedBatchedEx(
                                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                K_t, C, kInkHeadDim, &sc_qk,
                                d_pf_k, pf_dt, kInkHeadDim, (long long)K_t * kInkHeadDim,
                                d_pf_q + (size_t)q0 * kInkHeadDim, pf_dt, kInkHeadDim, (long long)M * kInkHeadDim,
                                &zero, d_pf_s, CUDA_R_32F, K_t, (long long)C * K_t,
                                kInkHeads, CUBLAS_COMPUTE_32F, pf_algo));
                            if (use_fp16_pf) {
                                k_ink_pf_softmax_tile_online<true><<<dim3(C, kInkHeads), 256, 0, st>>>(
                                    d_pf_s, d_rel_table, d_pf_p, d_pf_m, d_pf_l, d_alpha_tmp, q0, C, kt, K_t, p0_val, is_swa);
                            } else {
                                k_ink_pf_softmax_tile_online<false><<<dim3(C, kInkHeads), 256, 0, st>>>(
                                    d_pf_s, d_rel_table, d_pf_p, d_pf_m, d_pf_l, d_alpha_tmp, q0, C, kt, K_t, p0_val, is_swa);
                            }
                            INK_CUBLAS_CK(cublasGemmStridedBatchedEx(
                                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                kInkHeadDim, C, K_t, &one,
                                d_pf_v, pf_dt, kInkHeadDim, (long long)K_t * kInkHeadDim,
                                d_pf_p, pf_dt, K_t, (long long)C * K_t,
                                &zero, d_pf_ot, CUDA_R_32F, kInkHeadDim, (long long)C * kInkHeadDim,
                                kInkHeads, CUBLAS_COMPUTE_32F, pf_algo));
                            k_ink_pf_accum_tile<<<dim3(kInkHeads, C), 128, 0, st>>>(
                                d_pf_ot, d_alpha_tmp, d_pf_l, d_pf_o, d_gate_attn, d_attn_out, q0, C, is_last);
                        }
                    }
                }
            } else {
                dim3 g3(kInkKVHeads, M);
                k_ink_flash_gqa_gqa3<<<g3, 128, 0, st>>>(
                    d_q, d_rel_table, d_sinks, d_gate_attn,
                    kv_desc[visit], (mode == 1) ? d_slots : nullptr, slot0, d_pos,
                    d_attn_out, M);
            }
            }   // ink/relf
        }
        if (!xpf_armed && xpf_ok && xpf_pass > 0 && !is_swa && xpf.glob_mode == 1) {   // ink/xpf: post-attn global fork protects 32 MiB KV in L2
            xpf.fork_prefetch(st, m.sec4_stage(cur_stage), m.d_experts[ip], xpf_slot);
            xpf_armed = true;
        }
        prof_mark_end(3); prof_mark_start();

        // 8. Output projection wo + FUSED post-attn ShortConv + residual add / block boundary!
        linear(p + ".attn.wo_ud.weight", d_attn_out, d_wo_raw, M, 0, false, (mode == 2));
        prof_mark_end(4); prof_mark_start();
        if (ip % m.man.c.block_size == 0) {
            INK_CK(cudaMemcpyAsync(d_blocks[n_blocks], d_cur, n_hid * 4, cudaMemcpyDeviceToDevice, st));
            block_ptrs[n_blocks] = d_blocks[n_blocks];
            ++n_blocks;
            run_sconv_uniform(d_wo_raw, m.d_sconv_attn[ip], nullptr, d_cur, kInkHidden, 2 * kInkKVDim, 0, false);
        } else {
            run_sconv_uniform(d_wo_raw, m.d_sconv_attn[ip], nullptr, d_cur, kInkHidden, 2 * kInkKVDim, 0, true);
        }

        // 9. MoE Sublayer: Fused Pre-MLP Mix+CatRMS -> SITU MoE -> Fused Reduce8 + Post-MLP ShortConv4 + Add!
        const float* mlp_nw = (const float*)m.trunk_ptr_stage(cur_stage, p + ".mlp_norm.weight");
        const bool moe_xq_sk_fuse = normq8_act && m.moe_info[ip].has_sk && !(m.ep2_active && m.layer_has_peer[ip]) &&
                                    !(m.layer_has_host[ip] && m.hybrid.active && cur_stage == 0) && !(cur_stage == 0 && m.hybrid.b1_layer(ip, M)) && cur_moe_ws->xq_sk != nullptr;   // one/ink7b1
        {
            DepthStatePtrs stp{};
            for (int b = 0; b < n_blocks; ++b) stp.p[b] = block_ptrs[b];
            stp.p[n_blocks] = d_cur;
            stp.count = n_blocks + 1;
            const float* q_mlp = (const float*)m.trunk_ptr_stage(cur_stage, "model.llm.attn_res.mlp_queries." + std::to_string(ip));
            if (has_msg) {
                k_ink_mlp_res_cat_rms<<<M, 256, 0, st>>>(stp, q_mlp, d_msgs + 3 * n_hid, d_moe_in, d_ctrl_cat, M, kInkHidden);
                run_loop_control_norm(
                    d_moe_in, d_msgs + 3 * n_hid,
                    (const float*)m.trunk_ptr_stage(cur_stage, p + ".controllers.mlp.down_weight"),
                    (const float*)m.trunk_ptr_stage(cur_stage, p + ".controllers.mlp.gain_weight"),
                    (const float*)m.trunk_ptr_stage(cur_stage, p + ".controllers.mlp.forget_weight"),
                    mlp_nw, d_moe_in, M, /*cat_ready=*/true, exact_x,
                    moe_xq_sk_fuse ? cur_moe_ws->xq_sk : nullptr);
            } else if (moe_xq_sk_fuse) {   // ink/normq8 (class A): fuse pre-MLP Q8_1_G64 emission directly into cur_moe_ws->xq_sk
                ink_normq8::attn_res_mix(stp, q_mlp, d_moe_in, 1, M, kInkHidden, mlp_nw, nullptr, nullptr, cur_moe_ws->xq_sk, nullptr, nullptr, st);
            } else {
                k_ink_attn_res_mix<<<M, 256, 0, st>>>(stp, q_mlp, d_moe_in, 1, M, kInkHidden, mlp_nw);
            }
        }
        prof_mark_end(0); prof_mark_start();

        if (m.ep2_active && m.layer_has_peer[ip]) {
            launch_ink_moe_router(
                st, cublas,
                (const float*)m.trunk_ptr_stage(cur_stage, p + ".mlp.gate.weight"),
                (const float*)m.trunk_ptr_stage(cur_stage, p + ".mlp.gate.bias"),
                d_moe_in, M, *cur_moe_ws, m.man.c.route_scale, (mode == 2));
            const size_t x_bytes   = (size_t)M * kInkHidden * sizeof(float);
            const size_t idx_bytes = (size_t)M * kInkTopK * sizeof(int32_t);
            const size_t w_bytes   = (size_t)M * kInkTopK * sizeof(float);
            if (m.ep2_p2p) {
                INK_CK(cudaEventRecord(ev_moe_ready, st));
                INK_CK(cudaSetDevice(m.peer_gpu));
                INK_CK(cudaStreamWaitEvent(peer_st, ev_moe_ready, 0));
                INK_CK(cudaMemcpyPeerAsync(d_peer_x, m.peer_gpu, d_moe_in, m.primary_gpu, x_bytes, peer_st));
                INK_CK(cudaMemcpyPeerAsync(peer_ws.topk_idx, m.peer_gpu, moe_ws.topk_idx, m.primary_gpu, idx_bytes, peer_st));
                INK_CK(cudaMemcpyPeerAsync(peer_ws.topk_w, m.peer_gpu, moe_ws.topk_w, m.primary_gpu, w_bytes, peer_st));
                launch_ink_moe_dispatch_only(peer_st, m.d_sec4_peer, m.d_experts_peer[ip], m.moe_info_peer[ip],
                                             d_peer_x, M, peer_ws, (mode == 2), false);
                k_ink_moe_reduce8_tier0<<<dim3((kInkHidden + 255) / 256, M), 256, 0, peer_st>>>(
                    m.d_experts_peer[ip], peer_ws.topk_idx, peer_ws.y_pair, d_peer_y, M);
                INK_CK(cudaMemcpyPeerAsync(d_peer_y_rx, m.primary_gpu, d_peer_y, m.peer_gpu, x_bytes, peer_st));
                INK_CK(cudaEventRecord(ev_peer_done, peer_st));
                INK_CK(cudaSetDevice(m.primary_gpu));
            } else {
                INK_CK(cudaMemcpyAsync(h_ep_x, d_moe_in, x_bytes, cudaMemcpyDeviceToHost, st));
                INK_CK(cudaMemcpyAsync(h_ep_idx, moe_ws.topk_idx, idx_bytes, cudaMemcpyDeviceToHost, st));
                INK_CK(cudaMemcpyAsync(h_ep_w, moe_ws.topk_w, w_bytes, cudaMemcpyDeviceToHost, st));
                INK_CK(cudaEventRecord(ev_moe_ready, st));
                INK_CK(cudaSetDevice(m.peer_gpu));
                INK_CK(cudaStreamWaitEvent(peer_st, ev_moe_ready, 0));
                INK_CK(cudaMemcpyAsync(d_peer_x, h_ep_x, x_bytes, cudaMemcpyHostToDevice, peer_st));
                INK_CK(cudaMemcpyAsync(peer_ws.topk_idx, h_ep_idx, idx_bytes, cudaMemcpyHostToDevice, peer_st));
                INK_CK(cudaMemcpyAsync(peer_ws.topk_w, h_ep_w, w_bytes, cudaMemcpyHostToDevice, peer_st));
                launch_ink_moe_dispatch_only(peer_st, m.d_sec4_peer, m.d_experts_peer[ip], m.moe_info_peer[ip],
                                             d_peer_x, M, peer_ws, (mode == 2), false);
                k_ink_moe_reduce8_tier0<<<dim3((kInkHidden + 255) / 256, M), 256, 0, peer_st>>>(
                    m.d_experts_peer[ip], peer_ws.topk_idx, peer_ws.y_pair, d_peer_y, M);
                INK_CK(cudaMemcpyAsync(h_ep_y, d_peer_y, x_bytes, cudaMemcpyDeviceToHost, peer_st));
                INK_CK(cudaEventRecord(ev_peer_done, peer_st));
                INK_CK(cudaSetDevice(m.primary_gpu));
            }
            launch_ink_moe_dispatch_only(st, m.d_sec4, m.d_experts[ip], m.moe_info[ip],
                                         d_moe_in, M, moe_ws, (mode == 2), false);
            k_ink_moe_reduce8_tier0<<<dim3((kInkHidden + 255) / 256, M), 256, 0, st>>>(
                m.d_experts[ip], moe_ws.topk_idx, moe_ws.y_pair, d_moe_raw, M);
            INK_CK(cudaStreamWaitEvent(st, ev_peer_done, 0));
            if (!m.ep2_p2p) {
                INK_CK(cudaMemcpyAsync(d_peer_y_rx, h_ep_y, x_bytes, cudaMemcpyHostToDevice, st));
            }
            const size_t n_add = (size_t)M * kInkHidden;
            k_ink_add_f32<<<(n_add + 255) / 256, 256, 0, st>>>(d_moe_raw, d_peer_y_rx, n_add);
            prof_mark_end(5); prof_mark_start();
            run_sconv_uniform(d_moe_raw, m.d_sconv_mlp[ip], nullptr, d_cur, kInkHidden, 2 * kInkKVDim + kInkHidden, 0, true);
        } else if ((m.layer_has_host[ip] && m.hybrid.active && cur_stage == 0) || (cur_stage == 0 && m.hybrid.b1_layer(ip, M))) {   // one/ink7b1: a layer with tier-1 experts takes the hybrid visit when level 1 says so
            if (ink_trace::on()) ++ink_h1_hvis;   // ink/h1: a visit on the hybrid path
            launch_ink_moe_hybrid(
                st, cublas, m.d_sec4, m.d_experts[ip], m.moe_info[ip], ip, m.hybrid,
                (const float*)m.trunk_ptr_stage(cur_stage, p + ".mlp.gate.weight"),
                (const float*)m.trunk_ptr_stage(cur_stage, p + ".mlp.gate.bias"),
                d_moe_in, d_moe_raw, M, *cur_moe_ws, m.man.c.route_scale, (mode == 2));
            prof_mark_end(5); prof_mark_start();
            run_sconv_uniform(d_moe_raw, m.d_sconv_mlp[ip], nullptr, d_cur, kInkHidden, 2 * kInkKVDim + kInkHidden, 0, true);
        } else if (ink_pfm_stop && ink_trace::pf_macro_v2()) {   // ink/pfm2 (INK_PF_MACRO=2): placed BEFORE ink_trace::t1stage() so T1STAGE never double-runs MoE
            launch_ink_moe_router(
                st, cublas,
                (const float*)m.trunk_ptr_stage(cur_stage, p + ".mlp.gate.weight"),
                (const float*)m.trunk_ptr_stage(cur_stage, p + ".mlp.gate.bias"),
                d_moe_in, M, *cur_moe_ws, m.man.c.route_scale, (mode == 2));
            if (ink_trace::on()) ink_b1_rc_count(visit, M, mode);   // ink/b1 T9: the picks of this chunk
            prof_mark_end(5);
            return;
        } else if (ink_trace::t1stage() > 0 && mode == 0 && M > 16 && cur_stage == 0 && m.t1_by_layer[ip] > 0 &&
                   !m.e2_hexp.empty() && m.hybrid.t1s_get(m.e2_max_exp, static_cast<long long>(m.n_t1_experts))) {   // ink/t1stage (class A): a read chunk of a layer with tier-1 experts
            launch_ink_moe_t1stage(
                st, cublas, m.d_sec4, m.d_experts[ip], m.e2_hexp.data() + static_cast<size_t>(ip) * static_cast<size_t>(m.man.c.n_experts),
                m.moe_info[ip], ip, m.hybrid,
                (const float*)m.trunk_ptr_stage(cur_stage, p + ".mlp.gate.weight"),
                (const float*)m.trunk_ptr_stage(cur_stage, p + ".mlp.gate.bias"),
                d_moe_in, d_moe_raw, M, *cur_moe_ws, m.man.c.route_scale, (mode == 2));
            prof_mark_end(5); prof_mark_start();
            run_sconv_uniform(d_moe_raw, m.d_sconv_mlp[ip], nullptr, d_cur, kInkHidden, 2 * kInkKVDim + kInkHidden, 0, true);   // ink/t1stage: the plain path's call for mode 0, M > 1
        } else {
            if (ink_pfm_stop) {   // ink/pfm (INK_PF_MACRO=1): the macro read takes the router here; forward_seq_pfm runs the expert sweep
                launch_ink_moe_router(
                    st, cublas,
                    (const float*)m.trunk_ptr_stage(cur_stage, p + ".mlp.gate.weight"),
                    (const float*)m.trunk_ptr_stage(cur_stage, p + ".mlp.gate.bias"),
                    d_moe_in, M, *cur_moe_ws, m.man.c.route_scale, (mode == 2));
                if (ink_trace::on()) ink_b1_rc_count(visit, M, mode);   // ink/b1 T9: the picks of this chunk
                prof_mark_end(5);
                return;
            }
            const bool fuse_moe_sconv = ((mode == 0 && M == 1) || mode == 1 || mode == 2);
            launch_ink_moe(
                st, cublas, m.sec4_stage(cur_stage), m.d_experts[ip], m.moe_info[ip],
                (const float*)m.trunk_ptr_stage(cur_stage, p + ".mlp.gate.weight"),
                (const float*)m.trunk_ptr_stage(cur_stage, p + ".mlp.gate.bias"),
                d_moe_in, d_moe_raw, M, *cur_moe_ws, m.man.c.route_scale, (mode == 2), !fuse_moe_sconv,
                ink_trace::b1_rt() && M == 1,
                xpf_armed ? xpf.ev_join : nullptr, xpf_armed ? xpf.d_plan : nullptr,   // ink/b1 RT + ink/xpf
                ink_trace::rt_snk() && M == 1, m.moe_info[ip].has_sk, moe_xq_sk_fuse);   // ink/RTSNK RT: the route branch, b_rt_has_sk = the S_K x quant; ink/normq8
            if (xpf_ok && (xpf_pass + 1 < ink_passes())) xpf.save_counts(st, cur_moe_ws->tb.cnt, xpf_slot);   // ink/xpf: save pass picks for next pass
            prof_mark_end(5); prof_mark_start();
            if (fuse_moe_sconv) {
                constexpr int mlp_ch_off = 2 * kInkKVDim + kInkHidden;
                float* hbase = d_sconv_pool[visit] + (size_t)mlp_ch_off * 3 * max_slots;
                if (mode == 0 && M == 1) {
                    k_ink_moe_reduce8_sconv_m1<<<(kInkHidden + 255) / 256, 256, 0, st>>>(
                        cur_moe_ws->y_pair, m.d_sconv_mlp[ip], hbase + (size_t)slot0 * 3 * kInkHidden, d_cur);
                } else if (mode == 1) {
                    k_ink_moe_reduce8_sconv_batched<<<dim3((kInkHidden + 255) / 256, M), 256, 0, st>>>(
                        cur_moe_ws->y_pair, m.d_sconv_mlp[ip], hbase, d_slots, d_cur, M);
                } else {
                    const bool msf_sl = forest_mode && (ink_trace::msf_fault() != 1);   // ink/msf
                    k_ink_moe_reduce8_sconv_tree<<<(kInkHidden + 127) / 128, 128, 0, st>>>(
                        cur_moe_ws->y_pair, m.d_sconv_mlp[ip], msf_sl ? hbase : (hbase + (size_t)slot0 * 3 * kInkHidden),
                        d_sconv_lag, d_stage_sconv + (size_t)visit * tree_cap * kInkSconvCh,
                        mlp_ch_off, d_cur, M, msf_sl ? d_slots : nullptr);
                }
            } else {
                run_sconv_uniform(d_moe_raw, m.d_sconv_mlp[ip], nullptr, d_cur, kInkHidden, 2 * kInkKVDim + kInkHidden, 0, true);
            }
        }
        if (ink_trace::on() || (ink_trace::d2pf_on() && m.n_t1_experts > 0 && d2pf_count_visit(visit)))
            ink_b1_rc_count(visit, M, mode);   // ink/b1 T9 + ink/d2pf v2 (inside the graph; 1x visits while tier 1 exists)
        if (d_kvsim_prev != nullptr) ink_kvsim_pick(visit, M);   // ink/kvsim: the ids in common between the passes (it reads topk_idx)
        prof_mark_end(6);   // ink/trace T4: the MoE reduce and ShortConv get stage 6 (the base added them to stage 2)
        if (!is_swa) ink_t8_mark('g', visit);   // ink/trace T8: the global visit ends
    }

    // ---- Full 48-Visit Body (Capturable inside a SINGLE CUDA Graph on single GPU, or Pipeline Layer-Split on 2..4 GPUs!) ----
    void emit_48_visits(int M, int mode, int slot0, int tree_p0, bool want_taps) {
        if (m.ls_active && cur_stage != 0) bind_stage(0);
        if (ink_trace::emits(2)) { strata::one::trace_mark_launch(st, M, mode, ink_passes()); ++ink_mk; }   // ink/trace T2: the word marker
        ink_t8_n = 0;
        ink_t8_bad = false;
        if (ink_trace::on()) { ink_h1_vis = 0; ink_h1_hvis = 0; }   // ink/h1: the visit counts of this body
        ink_t8_mark('S', 0);   // ink/trace T8: the body starts
        const size_t n_hid = (size_t)M * kInkHidden;
        const auto& ei = m.tinfo("model.llm.embed.weight");
        k_ink_embed_norm<<<M, 256, 0, st>>>(
            m.d_trunk + ei.off, ei.fmt,
            (const float*)m.trunk_ptr("model.llm.embed_norm.weight"),
            d_tok_ids, has_img_step ? d_is_img : nullptr, has_img_step ? d_img_emb : nullptr, d_cur, M, kInkHidden);

        const float* block_ptrs[8] = {};
        int n_blocks = 0;
        int visit = 0;

        const int ink_tap_ne = ink_passes();   // ink/taps: the pass count of this body (graphs are keyed by it)
        auto maybe_tap = [&](int v, const float* src) {
            if (!want_taps || n_taps == 0) return;
            for (int s = 0; s < n_taps; ++s) {
                if (tap_eff[ink_tap_ne][s] != v) continue;
                float* dst_tap = d_taps[s];
                if (m.ls_active && cur_stage != 0) {
                    copy_between_stages(cur_stage, 0, src, dst_tap, n_hid * 4);
                    INK_CK(cudaSetDevice(m.stage_gpu[cur_stage]));
                } else {
                    INK_CK(cudaMemcpyAsync(dst_tap, src, n_hid * 4, cudaMemcpyDeviceToDevice, st));
                }
            }
        };

        // 1. Prelude: physical layers 0..5 (visits 0..5)
        for (int ip = 0; ip < m.man.c.core_start; ++ip) {
            if (m.ls_active && m.layer_owner[ip] != cur_stage) {
                switch_stage_handoff(m.layer_owner[ip], M, mode, n_blocks, block_ptrs, nullptr, 0);
            }
            maybe_tap(visit, d_cur);
            run_visit(visit, ip, nullptr, M, mode, slot0, tree_p0, n_blocks, block_ptrs);
            ++visit;
        }

        // Save prelude state & prelude_blocks on Stage 0
        if (m.ls_active && cur_stage != 0) {
            switch_stage_handoff(0, M, mode, n_blocks, block_ptrs, nullptr, 0);
        }
        INK_CK(cudaMemcpyAsync(d_prelude, d_cur, n_hid * 4, cudaMemcpyDeviceToDevice, st));
        const int n_pre_blk = n_blocks;
        for (int b = 0; b < n_pre_blk; ++b) {
            INK_CK(cudaMemcpyAsync(d_prelude_blocks[b], block_ptrs[b], n_hid * 4, cudaMemcpyDeviceToDevice, st));
        }

        // 2. Looped Core: physical layers 6..17 x 3 passes (visits 6..41)
        const int n_passes = (max_passes_override > 0 && max_passes_override < m.man.c.num_passes)
                                 ? max_passes_override
                                 : m.man.c.num_passes;
        int n_bank = 0;
        for (int pass = 0; pass < n_passes; ++pass) {
            ink_t8_mark('P', pass);   // ink/trace T8: a core pass starts (its state copies included)
            if (pass > 0) {
                if (m.ls_active && cur_stage != 0) {
                    switch_stage_handoff(0, M, mode, n_blocks, block_ptrs, nullptr, 0);
                }
                n_bank = n_blocks - (n_pre_blk + 1);
                for (int b = 0; b < n_bank; ++b) {
                    INK_CK(cudaMemcpyAsync(d_bank[b], block_ptrs[n_pre_blk + 1 + b], n_hid * 4, cudaMemcpyDeviceToDevice, st));
                }
                INK_CK(cudaMemcpyAsync(d_bank_out, d_cur, n_hid * 4, cudaMemcpyDeviceToDevice, st));
                INK_CK(cudaMemcpyAsync(d_cur, d_prelude, n_hid * 4, cudaMemcpyDeviceToDevice, st));
                n_blocks = n_pre_blk;
                for (int b = 0; b < n_pre_blk; ++b) {
                    INK_CK(cudaMemcpyAsync(d_blocks[b], d_prelude_blocks[b], n_hid * 4, cudaMemcpyDeviceToDevice, st));
                    block_ptrs[b] = d_blocks[b];
                }
            }
            DepthStatePtrs bst{};
            if (pass > 0) {
                for (int b = 0; b < n_bank; ++b) bst.p[b] = d_bank[b];
                bst.p[n_bank] = d_bank_out;
                bst.count = n_bank + 1;
            }
            for (int ip = m.man.c.core_start; ip < m.man.c.core_end; ++ip) {
                if (m.ls_active && m.layer_owner[ip] != cur_stage) {
                    switch_stage_handoff(m.layer_owner[ip], M, mode, n_blocks, block_ptrs, (pass > 0) ? &bst : nullptr, n_bank);
                }
                maybe_tap(visit, d_cur);
                run_visit(visit, ip, (pass > 0) ? &bst : nullptr, M, mode, slot0, tree_p0, n_blocks, block_ptrs);
                ++visit;
            }
        }

        // 3. Coda: physical layers 18..23 (visits 42..47)
        visit = m.man.c.core_start + m.man.c.num_passes * (m.man.c.core_end - m.man.c.core_start);   // ink/taps: was 42
        ink_t8_mark('C', 0);   // ink/trace T8: the coda starts
        for (int ip = m.man.c.core_end; ip < m.man.c.n_phys; ++ip) {
            if (m.ls_active && m.layer_owner[ip] != cur_stage) {
                switch_stage_handoff(m.layer_owner[ip], M, mode, n_blocks, block_ptrs, nullptr, 0);
            }
            maybe_tap(visit, d_cur);
            run_visit(visit, ip, nullptr, M, mode, slot0, tree_p0, n_blocks, block_ptrs);
            ++visit;
        }

        // Return to Stage 0 for Output Depth Mix + Output RMSNorm -> d_h_norm (and tap 48!)
        if (m.ls_active && cur_stage != 0) {
            switch_stage_handoff(0, M, mode, n_blocks, block_ptrs, nullptr, 0);
        }
        {
            DepthStatePtrs stp{};
            for (int b = 0; b < n_blocks; ++b) stp.p[b] = block_ptrs[b];
            stp.p[n_blocks] = d_cur;
            stp.count = n_blocks + 1;
            k_ink_attn_res_mix<<<M, 256, 0, st>>>(stp, (const float*)m.trunk_ptr("model.llm.attn_res.output_query"), d_moe_in, 1, M, kInkHidden);
            k_ink_rms_norm<<<M, 256, 0, st>>>(d_moe_in, (const float*)m.trunk_ptr("model.llm.norm.weight"), d_h_norm, nullptr, M, kInkHidden);
            if (want_taps)   // ink/taps: the slot (or slots) whose entry is n_visits
                for (int s = 0; s < n_taps; ++s)
                    if (tap_eff[ink_tap_ne][s] == m.man.c.n_visits)
                        INK_CK(cudaMemcpyAsync(d_taps[s], d_h_norm, n_hid * 4, cudaMemcpyDeviceToDevice, st));
        }
        ink_t8_mark('E', 0);   // ink/trace T8: the body ends
        if (ink_trace::on() || (ink_trace::d2pf_on() && m.n_t1_experts > 0))
            ink_h1_rc_copy();   // ink/h1 + ink/d2pf v2: the b1 pick counts to the host (completed by the step's own sync)
    }

    // ==== ink/pfm (INK_PF_MACRO=1; batch144 on v16 + e2arena2; E7 rank 1): the visit-major read ================================
    // The form of upstream v0.2.23 forward_seq_allvram_macro (ink_runner.cuh:5877-6159) with FP32 states and parent kernels:
    // a window of micro chunks (max_batch rows, each > 128 rows for OT5 tile-64 kernels) runs attention + router per chunk,
    // ONE expert sweep over the window rows, then reduce8 + ShortConv per chunk. Class A by design.
    // Memory: one device block a window, freed before per-chunk work; chunk 0 of each state is the parent buffer.
    bool ink_pfm_stop = false;      // run_visit returns after the router (true only inside forward_seq_pfm)
    float* pfm_host = nullptr;      // pinned host rows: taps [n_taps][w][2304], norm [w][2304], meta [2][w] (kept)
    int pfm_host_w = 0;
    static constexpr size_t kPfmGuard = 64ull << 20;
    struct PfmShape { int b_pre = 0, b_core = 0, b_coda = 0, n_bank = 0, n_blk = 0, n_arr = 0; };
    PfmShape pfm_shape() const {   // the block states of the 48-visit body (the parent emit_48_visits rule ip % block_size == 0)
        PfmShape s;
        const int bs = m.man.c.block_size;
        if (bs <= 0) return s;
        for (int ip = 0; ip < m.man.c.core_start; ++ip) if (ip % bs == 0) ++s.b_pre;
        for (int ip = m.man.c.core_start; ip < m.man.c.core_end; ++ip) if (ip % bs == 0) ++s.b_core;
        for (int ip = m.man.c.core_end; ip < m.man.c.n_phys; ++ip) if (ip % bs == 0) ++s.b_coda;
        s.n_bank = std::max(0, s.b_core - 1);
        s.n_blk = s.b_pre + s.b_core + s.b_coda;
        s.n_arr = 3 + s.b_pre + s.b_core + s.n_bank + std::max(0, s.b_coda - s.n_bank);   // cur, prelude, bank_out, blocks, bank
        return s;
    }
    bool pfm_shape_ok(const PfmShape& s) const { return s.b_core >= 1 && s.n_blk <= 8 && s.n_bank <= 4 && s.n_arr <= 16; }
    bool pfm_gate() const {   // the path whose kernels the sweep reuses: OT5 + RL1 on sm_80-89, no GGUF, no hybrid CPU layer
        if (!ink_trace::pf_macro() || m.ls_active || m.ep2_active || cur_stage != 0 || has_img_step) return false;
        if (!ink_trace::ot5_on() || !ink_trace::rl1_on() || !ink_has_int8_tc() || sm120::available()) return false;
        if (moe_ws.x_h16 == nullptr || moe_ws.h_h16 == nullptr || cur_moe_ws != &moe_ws || max_batch < 256) return false;
        for (int ip = 0; ip < m.man.c.n_phys; ++ip) {
            if (m.moe_info[ip].has_gguf) return false;
            if (m.layer_has_host[ip] && m.hybrid.active) return false;
        }
        return true;
    }
    size_t pfm_layout(int n, size_t (&o)[20]) const {   // the device block of a window of n rows (offsets o, total bytes)
        const int MB = max_batch;
        const int nch = (n + MB - 1) / MB;
        const size_t P = (size_t)n * kInkTopK, D = kInkHidden, I = kInkInter;
        const size_t MT = (size_t)ink_moe_max_tiles(n);
        size_t off = 0;
        int k = 0;
        auto bump = [&](size_t b) { o[k++] = off; off += ink_moe_align(b); };
        bump((size_t)pfm_shape().n_arr * (size_t)(nch - 1) * MB * D * 4);   // 0: the state rows above chunk 0
        bump((size_t)n * D * 4);                                    // 1: moe_in [n, 2304] FP32
        bump((size_t)n * 4);                                        // 2: token ids
        bump((size_t)n * 4);                                        // 3: positions
        bump(128 * 4); bump(129 * 4); bump(128 * 4); bump(16);       // 4-7: cnt, off, active, nact
        bump(P * 4); bump(P * 4); bump(16); bump(MT * sizeof(int2));  // 8-11: pairs, tok_idx, n_tiles, tiles
        bump(P * 4); bump(P * 4);                                   // 12-13: topk_idx, topk_w
        bump(P * I * 4);                                            // 14: h_f32
        bump(P * D * 4);                                            // 15: y_pair
        bump((size_t)n * D * 2);                                    // 16: x_h16
        bump(P * I * 2);                                            // 17: h_h16
        bump((size_t)n * (D / 64) * sizeof(InkQ8_1_G64));           // 18: xq_sk
        bump(P * (I / 64) * sizeof(InkQ8_1_G64));                   // 19: hq_sk
        return off;
    }
    int pfm_plan(int rem) {   // the rows of the next window (0: the parent chunk)
        if (!ink_trace::pf_macro()) return 0;
        if (!pfm_gate()) { ink_trace::pfm_skip(1); return 0; }
        if (!pfm_shape_ok(pfm_shape())) { ink_trace::pfm_skip(2); return 0; }
        const int MB = max_batch;
        const int wcap = std::max(MB, (ink_trace::pf_macro_w() / MB) * MB);
        int n = std::min(rem, wcap);
        if (n < rem) {
            n = (n / MB) * MB;                       // more rows follow: full micro chunks only
        } else {
            const int r = n % MB;
            if (r > 0 && r <= 128) n -= r;           // a last part of 1..128 rows runs the parent chunk (other kernels)
        }
        if (n <= MB) return 0;
        size_t vf = 0, vt = 0;
        if (ink_cuda_mem_info(&vf, &vt, m.primary_gpu) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
        size_t o[20];
        while (n > MB && pfm_layout(n, o) + kPfmGuard > vf) n = ((n - 1) / MB) * MB;
        if (n <= MB) { ink_trace::pfm_skip(3); return 0; }
        return n;
    }
    template <typename Fn>
    bool forward_seq_pfm(const int32_t* tok_ids, int p0, int n, int slot0, bool want_taps, Fn&& post) {
        constexpr int D = kInkHidden;
        const int MB = max_batch;
        if (n <= MB || !pfm_gate()) return false;
        const PfmShape sh = pfm_shape();
        if (!pfm_shape_ok(sh)) { ink_trace::pfm_skip(2); return false; }
        if (!ensure_pf_attn(kInkPfKvTile)) { ink_trace::pfm_skip(4); return false; }
        const double t0 = ink_trace::now_ms();
        const int nch = (n + MB - 1) / MB;
        const int wcap = std::max(MB, (ink_trace::pf_macro_w() / MB) * MB);
        if (pfm_host == nullptr || pfm_host_w < n) {
            if (pfm_host != nullptr) { INK_CK(cudaStreamSynchronize(st)); cudaFreeHost(pfm_host); pfm_host = nullptr; pfm_host_w = 0; }
            const int hw = std::max(n, wcap);
            const size_t hb = ((size_t)(n_taps + 1) * hw * D + 2 * (size_t)hw) * sizeof(float);
            if (cudaHostAlloc((void**)&pfm_host, hb, cudaHostAllocDefault) != cudaSuccess) {
                (void)cudaGetLastError();
                pfm_host = nullptr;
                ink_trace::pfm_skip(5);
                return false;
            }
            pfm_host_w = hw;
        }
        float* const h_norm = pfm_host + (size_t)n_taps * pfm_host_w * D;
        int32_t* const h_meta = reinterpret_cast<int32_t*>(h_norm + (size_t)pfm_host_w * D);
        size_t o[20];
        const size_t need = pfm_layout(n, o);
        size_t vf = 0, vt = 0;
        if (ink_cuda_mem_info(&vf, &vt, m.primary_gpu) != cudaSuccess) { (void)cudaGetLastError(); vf = 0; }
        uint8_t* dev = nullptr;
        if (cudaMalloc((void**)&dev, need) != cudaSuccess) { (void)cudaGetLastError(); ink_trace::pfm_skip(6); return false; }

        // the state arrays: chunk 0 = the parent [max_batch, 2304] buffer, chunks 1.. = rows in the block
        float* const s_cur = d_cur;
        float* const s_moe_in = d_moe_in;
        int32_t* const s_pos = d_pos;
        float* s_blk[8];
        for (int b = 0; b < 8; ++b) s_blk[b] = d_blocks[b];
        float* a0[16] = {};
        float* ax[16] = {};
        float* const ext = reinterpret_cast<float*>(dev + o[0]);
        const size_t ext_rows = (size_t)(nch - 1) * MB;
        int na = 0;
        auto add_arr = [&](float* b0) -> int { a0[na] = b0; ax[na] = ext + (size_t)na * ext_rows * D; return na++; };
        const int A_CUR = add_arr(d_cur);
        const int A_PRE = add_arr(d_prelude);
        const int A_BOUT = add_arr(d_bank_out);
        int A_BLK[8] = {}, A_BANK[4] = {};
        for (int b = 0; b < sh.b_pre + sh.b_core; ++b) A_BLK[b] = add_arr(d_blocks[b]);
        for (int b = 0; b < sh.n_bank; ++b) A_BANK[b] = add_arr(d_bank[b]);
        for (int c = 0; c < sh.b_coda; ++c) {   // a coda block takes a bank array (the coda reads no bank), else its own array
            const int b = sh.b_pre + sh.b_core + c;
            A_BLK[b] = (c < sh.n_bank) ? A_BANK[c] : add_arr(d_blocks[b]);
        }
        auto sl = [&](int a, int j) -> float* { return (j == 0) ? a0[a] : (ax[a] + (size_t)(j - 1) * MB * D); };

        // the lean expert workspace of the window (only the fields of the OT5 / RL1 / S_K path; raw_buf stays nullptr)
        InkMoeWorkspace w;
        float* const moe_in = reinterpret_cast<float*>(dev + o[1]);
        int32_t* const tok_w = reinterpret_cast<int32_t*>(dev + o[2]);
        int32_t* const pos_w = reinterpret_cast<int32_t*>(dev + o[3]);
        w.tb.cnt = reinterpret_cast<int32_t*>(dev + o[4]);
        w.tb.off = reinterpret_cast<int32_t*>(dev + o[5]);
        w.tb.active = reinterpret_cast<int32_t*>(dev + o[6]);
        w.tb.nact = reinterpret_cast<int32_t*>(dev + o[7]);
        w.tb.pairs = reinterpret_cast<int32_t*>(dev + o[8]);
        w.tb.tok_idx = reinterpret_cast<int32_t*>(dev + o[9]);
        w.tb.n_tiles = reinterpret_cast<int32_t*>(dev + o[10]);
        w.tb.tiles = reinterpret_cast<int2*>(dev + o[11]);
        w.topk_idx = reinterpret_cast<int32_t*>(dev + o[12]);
        w.topk_w = reinterpret_cast<float*>(dev + o[13]);
        w.h_f32 = reinterpret_cast<float*>(dev + o[14]);
        w.y_pair = reinterpret_cast<float*>(dev + o[15]);
        w.x_h16 = reinterpret_cast<uint16_t*>(dev + o[16]);
        w.h_h16 = reinterpret_cast<uint16_t*>(dev + o[17]);
        w.xq_sk = reinterpret_cast<InkQ8_1_G64*>(dev + o[18]);
        w.hq_sk = reinterpret_cast<InkQ8_1_G64*>(dev + o[19]);
        w.rl1_bytes = (size_t)n * D * 2 + (size_t)n * kInkTopK * kInkInter * 2;
        w.cap_M = n;

        std::memcpy(h_meta, tok_ids, (size_t)n * 4);
        for (int i = 0; i < n; ++i) h_meta[pfm_host_w + i] = p0 + i;
        INK_CK(cudaMemcpyAsync(tok_w, h_meta, (size_t)n * 4, cudaMemcpyHostToDevice, st));
        INK_CK(cudaMemcpyAsync(pos_w, h_meta + pfm_host_w, (size_t)n * 4, cudaMemcpyHostToDevice, st));
        if (ink_trace::on()) { ink_h1_vis = 0; ink_h1_hvis = 0; }
        ink_t8_n = 0;
        ink_t8_bad = true;   // T8 does not time a macro read (the next 48-visit body clears it)
        const int ne = ink_passes();
        auto mc_of = [&](int j) -> int { return std::min(MB, n - j * MB); };
        auto bind = [&](int j) {
            d_cur = sl(A_CUR, j);
            for (int b = 0; b < sh.n_blk; ++b) d_blocks[b] = sl(A_BLK[b], j);
            d_moe_in = moe_in + (size_t)j * MB * D;
            d_pos = pos_w + (size_t)j * MB;
        };
        auto unbind = [&]() {
            d_cur = s_cur;
            for (int b = 0; b < 8; ++b) d_blocks[b] = s_blk[b];
            d_moe_in = s_moe_in;
            d_pos = s_pos;
        };
        const auto& ei = m.tinfo("model.llm.embed.weight");
        for (int j = 0; j < nch; ++j)
            k_ink_embed_norm<<<mc_of(j), 256, 0, st>>>(
                m.d_trunk + ei.off, ei.fmt, (const float*)m.trunk_ptr("model.llm.embed_norm.weight"),
                tok_w + (size_t)j * MB, nullptr, nullptr, sl(A_CUR, j), mc_of(j), kInkHidden);
        auto tap_out = [&](int v, int j) {   // the parent maybe_tap(v, d_cur) of chunk j, into the pinned host rows
            if (!want_taps || n_taps == 0) return;
            for (int s = 0; s < n_taps; ++s) {
                if (tap_eff[ne][s] != v) continue;
                INK_CK(cudaMemcpyAsync(pfm_host + ((size_t)s * pfm_host_w + (size_t)j * MB) * D, sl(A_CUR, j),
                                       (size_t)mc_of(j) * D * 4, cudaMemcpyDeviceToHost, st));
            }
        };
        int n_blocks = 0, n_bank = 0, n_vis = 0;
        auto visit_all = [&](int visit, int ip, bool msg) {
            int nb_after = n_blocks;
            for (int j = 0; j < nch; ++j) {   // A. the attention side and the router of each chunk (the parent kernels at the chunk M)
                const int off = j * MB, mc = mc_of(j);
                tap_out(visit, j);
                bind(j);
                const float* bp[8] = {};
                for (int b = 0; b < n_blocks; ++b) bp[b] = d_blocks[b];
                DepthStatePtrs bst{};
                if (msg) {
                    for (int b = 0; b < n_bank; ++b) bst.p[b] = sl(A_BANK[b], j);
                    bst.p[n_bank] = sl(A_BOUT, j);
                    bst.count = n_bank + 1;
                }
                int nb = n_blocks;
                ink_pfm_stop = true;
                run_visit(visit, ip, msg ? &bst : nullptr, mc, 0, slot0, p0 + off, nb, bp);
                ink_pfm_stop = false;
                nb_after = nb;
                INK_CK(cudaMemcpyAsync(w.topk_idx + (size_t)off * kInkTopK, cur_moe_ws->topk_idx, (size_t)mc * kInkTopK * 4,
                                       cudaMemcpyDeviceToDevice, st));
                INK_CK(cudaMemcpyAsync(w.topk_w + (size_t)off * kInkTopK, cur_moe_ws->topk_w, (size_t)mc * kInkTopK * 4,
                                       cudaMemcpyDeviceToDevice, st));
            }
            n_blocks = nb_after;
            unbind();
            prof_mark_start();   // B. ONE expert sweep over the n rows: the parent dispatch (the OT5 path, M = n > 128)
            launch_ink_moe_dispatch_only(st, m.sec4_stage(cur_stage), m.d_experts[ip], m.moe_info[ip], moe_in, n, w, false, false);
            prof_mark_end(5);
            prof_mark_start();   // C. the reduce8 and the post-MoE ShortConv of each chunk (the parent mode-0 path, chunk order)
            constexpr int mlp_ch_off = 2 * kInkKVDim + kInkHidden;
            float* hslot = d_sconv_pool[visit] + (size_t)mlp_ch_off * 3 * max_slots + (size_t)slot0 * 3 * kInkHidden;
            for (int j = 0; j < nch; ++j) {
                const int off = j * MB, mc = mc_of(j);
                dim3 rgrid((kInkHidden + 255) / 256, mc);
                k_ink_moe_reduce8<<<rgrid, 256, 0, st>>>(w.y_pair + (size_t)off * kInkTopK * kInkHidden, d_moe_raw, mc);
                if (mc > 16) {
                    dim3 g((kInkHidden + 255) / 256, (mc + 15) / 16);
                    k_ink_sconv4_seq_par<<<g, 256, 0, st>>>(d_moe_raw, m.d_sconv_mlp[ip], nullptr, hslot, sl(A_CUR, j), mc, kInkHidden, 0, true);
                    k_ink_sconv4_save_hist<<<(kInkHidden + 255) / 256, 256, 0, st>>>(d_moe_raw, hslot, mc, kInkHidden);
                } else {
                    k_ink_sconv4_seq<<<(kInkHidden + 255) / 256, 256, 0, st>>>(d_moe_raw, m.d_sconv_mlp[ip], nullptr, hslot, sl(A_CUR, j), mc, kInkHidden, 0, true, true);
                }
            }
            prof_mark_end(6);
            ++n_vis;
        };

        int visit = 0;   // 1. prelude (the parent emit_48_visits order)
        for (int ip = 0; ip < m.man.c.core_start; ++ip) { visit_all(visit, ip, false); ++visit; }
        for (int j = 0; j < nch; ++j)   // the parent d_prelude <- d_cur; the prelude blocks stay in their arrays (no pass writes them)
            INK_CK(cudaMemcpyAsync(sl(A_PRE, j), sl(A_CUR, j), (size_t)mc_of(j) * D * 4, cudaMemcpyDeviceToDevice, st));
        const int n_pre_blk = n_blocks;
        const int n_passes = ink_passes();
        for (int pass = 0; pass < n_passes; ++pass) {   // 2. the looped core
            if (pass > 0) {
                n_bank = n_blocks - (n_pre_blk + 1);
                for (int j = 0; j < nch; ++j) {
                    const size_t nb_b = (size_t)mc_of(j) * D * 4;
                    for (int b = 0; b < n_bank; ++b)
                        INK_CK(cudaMemcpyAsync(sl(A_BANK[b], j), sl(A_BLK[n_pre_blk + 1 + b], j), nb_b, cudaMemcpyDeviceToDevice, st));
                    INK_CK(cudaMemcpyAsync(sl(A_BOUT, j), sl(A_CUR, j), nb_b, cudaMemcpyDeviceToDevice, st));
                    INK_CK(cudaMemcpyAsync(sl(A_CUR, j), sl(A_PRE, j), nb_b, cudaMemcpyDeviceToDevice, st));
                }
                n_blocks = n_pre_blk;
            }
            for (int ip = m.man.c.core_start; ip < m.man.c.core_end; ++ip) { visit_all(visit, ip, pass > 0); ++visit; }
        }
        visit = m.man.c.core_start + m.man.c.num_passes * (m.man.c.core_end - m.man.c.core_start);   // 3. coda
        for (int ip = m.man.c.core_end; ip < m.man.c.n_phys; ++ip) { visit_all(visit, ip, false); ++visit; }
        for (int j = 0; j < nch; ++j) {   // 4. the output depth mix and norm of each chunk (the parent text); the rows to the host
            const int mc = mc_of(j);
            DepthStatePtrs stp{};
            for (int b = 0; b < n_blocks; ++b) stp.p[b] = sl(A_BLK[b], j);
            stp.p[n_blocks] = sl(A_CUR, j);
            stp.count = n_blocks + 1;
            k_ink_attn_res_mix<<<mc, 256, 0, st>>>(stp, (const float*)m.trunk_ptr("model.llm.attn_res.output_query"), d_moe_in, 1, mc, kInkHidden);
            k_ink_rms_norm<<<mc, 256, 0, st>>>(d_moe_in, (const float*)m.trunk_ptr("model.llm.norm.weight"), d_h_norm, nullptr, mc, kInkHidden);
            INK_CK(cudaMemcpyAsync(h_norm + (size_t)j * MB * D, d_h_norm, (size_t)mc * D * 4, cudaMemcpyDeviceToHost, st));
        }
        if (ink_trace::on()) { ink_h1_vis = n_vis; ink_h1_hvis = 0; ink_h1_rc_copy(); }
        INK_CK(cudaStreamSynchronize(st));
        INK_CK(cudaFree(dev));
        if (ink_trace::pf_macro_v2())   // ink/pfm2: the v2 RUN record (arena fields); value 1: the v1 record
            ink_trace::pfm_run(n, nch, p0, (double)need / 1048576.0, (double)vf / 1048576.0, ink_trace::now_ms() - t0,
                               m.hybrid.e2_arena_kind, m.hybrid.e2_arena_short ? 1 : 0);
        else
            ink_trace::pfm_run(n, nch, p0, (double)need / 1048576.0, (double)vf / 1048576.0, ink_trace::now_ms() - t0);
        for (int j = 0; j < nch; ++j) {   // 5. each chunk in order: the parent buffers get its rows, then the per-chunk work of the caller
            const int mc = mc_of(j);
            const size_t nb_b = (size_t)mc * D * 4;
            INK_CK(cudaMemcpyAsync(d_h_norm, h_norm + (size_t)j * MB * D, nb_b, cudaMemcpyHostToDevice, st));
            if (want_taps) {
                for (int s = 0; s < n_taps; ++s) {
                    const float* src = (tap_eff[ne][s] == m.man.c.n_visits) ? (h_norm + (size_t)j * MB * D)
                                                                            : (pfm_host + ((size_t)s * pfm_host_w + (size_t)j * MB) * D);
                    INK_CK(cudaMemcpyAsync(d_taps[s], src, nb_b, cudaMemcpyHostToDevice, st));
                }
            }
            post(j * MB, mc);
        }
        return true;
    }

    // ---- Launch Full 48-Visit Forward (with Safe CUDA Graph Capture -> Eager Fallback, NEVER exit(3)!) ----
    // one/a3 (AOT2, STRATA_ONE_GRAPH_HOST=1): arm the host node visits for a step of M rows. Called in the graph gate only, so a step that takes
    // the graph arms; every forward_* clears the flag first (the eager parent text runs when it is false). The resources are made here, before the capture.
    // M = 1: the ink/cpuk lane (the parent eager rule) with no SSD tier (the node must not touch the cold store). M = 2..16: the static route table only
    // (b1_route), no tier-2 expert (n_host_experts == 0): the other route values and the tier-2 chunk loop stay eager.
    int ghk() const { return m.hybrid.gh.armed ? 1 + static_cast<int>(m.hybrid.gh.epoch & 0x3fffffffu) : 0; }   // the GraphKey part of an armed step (call after the gate)
    bool gh_arm(int M) {
        m.hybrid.gh.armed = false;
        if (!one_graph_host::on() || !m.hybrid.active || m.hybrid.exact_mode || M < 1 || M > 16 || ink_rep::on() || ink_rep::on2()) return false;   // one/b1e: the exact lane is not a host-node visit
        if (M == 1) { if (!ink_trace::cpuk() || m.hybrid.cold_store) return false; }
        else if (m.n_host_experts != 0 || !ink_one_rows::route_table() || !m.hybrid.b1_host_path(M)) return false;
        if (!ink_gh::prepare(m.hybrid)) return false;
        m.hybrid.gh.armed = true;
        m.hybrid.gh.armed_m = M;
        return true;
    }
    void forward_seq(const int32_t* tok_ids, int p0, int M, int slot0, bool want_taps) {
        m.pxc_arm_standby();
        m.hybrid.gh.armed = false;   // one/a3 (AOT2): the host node visits are armed in the graph gate only (gh_arm)
        d2pf_before_seq(M);   // ink/d2pf v2: a read chunk gets the T1STAGE buffers back; then wait for the D2 copies
        if (m.ls_active && cur_stage != 0) bind_stage(0);
        int32_t* slot_buf = h_meta_pin + (meta_ring_idx++ & 63ull) * meta_ring_stride;
        std::memcpy(slot_buf, tok_ids, (size_t)M * 4);
        int32_t* h_pos = slot_buf + M;
        for (int i = 0; i < M; ++i) h_pos[i] = p0 + i;
        const double ink_h2_u0 = ink_trace::on() ? ink_trace::now_ms() : 0.0;   // ink/h2: the token-id copy call (T3 ms_h2d_wait)
        INK_CK(cudaMemcpyAsync(d_tok_ids, slot_buf, (size_t)M * 4, cudaMemcpyHostToDevice, st));
        if (ink_trace::on()) ink_h2_h2d_add(ink_h2_u0);   // ink/h2
        INK_CK(cudaMemcpyAsync(d_pos, h_pos, (size_t)M * 4, cudaMemcpyHostToDevice, st));

        if (use_cuda_graph && !m.ls_active && !has_img_step && M == 1 && (slot0 == 0 || ink_trace::dpsser()) && (!ink_trace::cpuk() || m.n_host_experts == 0 || gh_arm(M)) && !m.hybrid.needs_eager()) {   // ink/trace: also with INK_LOOPS (L in the key); ink/dpsser: any slot   // WP6d: ink/cpuk v3 fix 3a (eager M=1 when host experts exist) only with the lane switch
            GraphKey key{M, ink_trace::dpsser() ? 16 * slot0 : 0, want_taps ? 1 : 0, (int)kv_dtype, max_passes_override, ghk()};   // ink/dpsser: the slot in the key
            cudaGraphExec_t exec = nullptr;
            for (const auto& e : graph_cache) if (e.key == key) { exec = e.exec; break; }
            if (!exec) {
                cudaGraph_t gr = nullptr;
                const double ink_h2_c0 = ink_trace::on() ? ink_trace::now_ms() : 0.0;   // ink/h2: the capture starts (T3 ms_cap)
                cudaError_t ge = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
                if (ge == cudaSuccess) {
                    emit_48_visits(M, 0, slot0, p0, want_taps);
                    ge = cudaStreamEndCapture(st, &gr);
                    if (ge == cudaSuccess && gr) {
                        ge = cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0);
                        cudaGraphDestroy(gr);
                        gr = nullptr;   // one/ink6fix: the failure branch below destroys gr again when the instantiate fails (err 2): a double destroy corrupts the host heap
                    }
                }
                if (ge != cudaSuccess || !exec) {
                    cudaGetLastError();
                    if (gr) cudaGraphDestroy(gr);
                    use_cuda_graph = false;
                    std::fprintf(stderr, "[InkCUDA] CUDA Graph capture unavailable (err=%d): falling back to eager mode\n", (int)ge);
                    m.hybrid.gh.armed = false; emit_48_visits(M, 0, slot0, p0, want_taps);
                    if (m.hybrid.active && m.n_host_experts > 0) m.hybrid.step_promote(m.d_sec4, m.d_experts, st);
                    return;
                }
                graph_cache.push_back({key, exec});
                if (ink_trace::on()) ink_h2_cap_add(ink_h2_c0);   // ink/h2: captured and instantiated (T3 cap, ms_cap)
            }
            if (::one_pxc::on()) ::one_pxc_g().pre<InkExpertDev>(st);   // one/pxcw-e2ppre: form e2p-pre only (a return in every other form)
            INK_CK(cudaGraphLaunch(exec, st));
            if (m.hybrid.active && m.n_host_experts > 0) m.hybrid.step_promote(m.d_sec4, m.d_experts, st);
            return;
        }
        emit_48_visits(M, 0, slot0, p0, want_taps);
        if (M == 1 && m.hybrid.active && m.n_host_experts > 0) m.hybrid.step_promote(m.d_sec4, m.d_experts, st);
    }

    // Speculative Tree-32 / Block-8 verify (100% CUDA-Graph capturable with safe eager fallback!)
    void forward_tree_verify(const InkTreeSpec& tree, int p0, int slot0, bool want_taps) {
        m.pxc_arm_standby();
        m.hybrid.gh.armed = false;   // one/a3 (AOT2): the host node visits are armed in the graph gate only (gh_arm)
        d2pf_wait_ready();   // ink/d2pf: wait for the D2 copies and rows before the tree verify
        if (m.ls_active && cur_stage != 0) bind_stage(0);
        const int M = tree.M;
        int32_t* slot_buf = h_meta_pin + (meta_ring_idx++ & 63ull) * meta_ring_stride;
        int32_t* h_tok = slot_buf;
        int32_t* h_pos = slot_buf + kInkMaxTree;
        uint8_t* h_bytes = reinterpret_cast<uint8_t*>(slot_buf + 2 * kInkMaxTree);
        for (int i = 0; i < M; ++i) {
            h_tok[i] = tree.tok[i];
            h_pos[i] = p0 + (int)tree.depth[i];
        }
        std::memcpy(h_bytes,       tree.sconv_lag, kInkMaxTree * 3);
        std::memcpy(h_bytes + 128, tree.anc,       kInkMaxTree * kInkMaxTreeDepth);
        std::memcpy(h_bytes + 384, tree.depth,     kInkMaxTree);

        const double ink_h2_u0 = ink_trace::on() ? ink_trace::now_ms() : 0.0;   // ink/h2: the token-id copy call (T3 ms_h2d_wait)
        INK_CK(cudaMemcpyAsync(d_tok_ids,   h_tok,         (size_t)M * 4, cudaMemcpyHostToDevice, st));
        if (ink_trace::on()) ink_h2_h2d_add(ink_h2_u0);   // ink/h2
        INK_CK(cudaMemcpyAsync(d_pos,       h_pos,         (size_t)M * 4, cudaMemcpyHostToDevice, st));
        INK_CK(cudaMemcpyAsync(d_sconv_lag, h_bytes,       kInkMaxTree * 3, cudaMemcpyHostToDevice, st));
        INK_CK(cudaMemcpyAsync(d_tree_anc,  h_bytes + 128, kInkMaxTree * kInkMaxTreeDepth, cudaMemcpyHostToDevice, st));
        INK_CK(cudaMemcpyAsync(d_tree_dep,  h_bytes + 384, kInkMaxTree, cudaMemcpyHostToDevice, st));

        if (use_cuda_graph && !m.ls_active && (slot0 == 0 || ink_trace::dpsser() || ink_trace::msf()) && M <= tree_cap && ((m.n_host_experts == 0 && !m.hybrid.b1_host_path(M)) || gh_arm(M))) {   // one/ink7b1: a step with a host visit is not a graph. ink/trace: L in the key; ink/dpsser+ink/msf: any slot
            GraphKey key{M, (ink_trace::dpsser() || ink_trace::msf()) ? 2 + 16 * slot0 : 2, want_taps ? 1 : 0, (int)kv_dtype, max_passes_override, ghk()};   // ink/dpsser+ink/msf: slot in key
            if (graph_cache.empty()) graph_failed.clear();   // ink/msf2: reset failed list after E2 clear_graphs()
            cudaGraphExec_t exec = nullptr;
            for (const auto& e : graph_cache) if (e.key == key) { exec = e.exec; break; }
            bool key_skip = false;
            if (!exec && ink_trace::msf2()) { for (const auto& fk : graph_failed) if (fk == key) { key_skip = true; break; } }
            if (key_skip) { m.hybrid.gh.armed = false; emit_48_visits(M, 2, slot0, p0, want_taps); return; }
            if (!exec) {
                cudaGraph_t gr = nullptr;
                const double ink_h2_c0 = ink_trace::on() ? ink_trace::now_ms() : 0.0;   // ink/h2: the capture starts (T3 ms_cap)
                cudaError_t ge = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
                if (ge == cudaSuccess) {
                    emit_48_visits(M, 2, slot0, 0, want_taps);
                    ge = cudaStreamEndCapture(st, &gr);
                    if (ge == cudaSuccess && gr) {
                        ge = cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0);
                        cudaGraphDestroy(gr);
                        gr = nullptr;   // one/ink6fix: the failure branch below destroys gr again when the instantiate fails (err 2): a double destroy corrupts the host heap
                    }
                }
                if (ge != cudaSuccess || !exec) {
                    cudaGetLastError();
                    if (gr) cudaGraphDestroy(gr);
                    if (ink_trace::msf2()) {   // ink/msf2: eager only for this M, keep cached graphs active
                        graph_failed.push_back(key);
                        std::fprintf(stderr, "[ink-msf2] Tree CUDA Graph skip M=%d (err=%d): keeping %zu cached graphs\n", M, (int)ge, graph_cache.size());
                    } else {
                        use_cuda_graph = false;
                        std::fprintf(stderr, "[InkCUDA] Tree CUDA Graph capture unavailable (err=%d): falling back to eager mode\n", (int)ge);
                    }
                    m.hybrid.gh.armed = false; emit_48_visits(M, 2, slot0, p0, want_taps);
                    return;
                }
                graph_cache.push_back({key, exec});
                if (ink_trace::on()) ink_h2_cap_add(ink_h2_c0);   // ink/h2: captured and instantiated (T3 cap, ms_cap)
            }
            if (::one_pxc::on()) ::one_pxc_g().pre<InkExpertDev>(st);   // one/pxcw-e2ppre: form e2p-pre only (a return in every other form)
            INK_CK(cudaGraphLaunch(exec, st));
            return;
        }
        emit_48_visits(M, 2, slot0, p0, want_taps);
    }

    // ink/msf: Multi-session Forest Tree-32 verify (K = 2..4 trees packed into one 48-visit step, CUDA-Graph capturable)
    void forward_forest_verify(const InkTreeSpec& tree, const int32_t* row_pos, const int32_t* row_slots, bool want_taps) {
        m.pxc_arm_standby();
        m.hybrid.gh.armed = false;   // one/a3 (AOT2): the host node visits are armed in the graph gate only (gh_arm)
        d2pf_wait_ready();   // ink/d2pf: wait for the D2 copies and rows before the forest verify
        if (m.ls_active && cur_stage != 0) bind_stage(0);
        const int M = tree.M;
        int32_t* slot_buf = h_meta_pin + (meta_ring_idx++ & 63ull) * meta_ring_stride;
        int32_t* h_tok = slot_buf;
        int32_t* h_pos = slot_buf + kInkMaxTree;
        int32_t* h_sl  = slot_buf + 2 * kInkMaxTree;
        uint8_t* h_bytes = reinterpret_cast<uint8_t*>(slot_buf + 3 * kInkMaxTree);
        for (int i = 0; i < M; ++i) {
            h_tok[i] = tree.tok[i];
            h_pos[i] = row_pos[i];
            h_sl[i]  = row_slots[i];
        }
        std::memcpy(h_bytes,       tree.sconv_lag, kInkMaxTree * 3);
        std::memcpy(h_bytes + 128, tree.anc,       kInkMaxTree * kInkMaxTreeDepth);
        std::memcpy(h_bytes + 384, tree.depth,     kInkMaxTree);

        const double ink_h2_u0 = ink_trace::on() ? ink_trace::now_ms() : 0.0;
        INK_CK(cudaMemcpyAsync(d_tok_ids,   h_tok,         (size_t)M * 4, cudaMemcpyHostToDevice, st));
        if (ink_trace::on()) ink_h2_h2d_add(ink_h2_u0);
        INK_CK(cudaMemcpyAsync(d_pos,       h_pos,         (size_t)M * 4, cudaMemcpyHostToDevice, st));
        INK_CK(cudaMemcpyAsync(d_slots,     h_sl,          (size_t)M * 4, cudaMemcpyHostToDevice, st));
        INK_CK(cudaMemcpyAsync(d_sconv_lag, h_bytes,       kInkMaxTree * 3, cudaMemcpyHostToDevice, st));
        INK_CK(cudaMemcpyAsync(d_tree_anc,  h_bytes + 128, kInkMaxTree * kInkMaxTreeDepth, cudaMemcpyHostToDevice, st));
        INK_CK(cudaMemcpyAsync(d_tree_dep,  h_bytes + 384, kInkMaxTree, cudaMemcpyHostToDevice, st));

        forest_mode = true;
        if (use_cuda_graph && !m.ls_active && M <= tree_cap && ((m.n_host_experts == 0 && !m.hybrid.b1_host_path(M)) || gh_arm(M))) {   // one/ink7b1
            GraphKey key{M, 3, want_taps ? 1 : 0, (int)kv_dtype, max_passes_override, ghk()};   // is_tree = 3: forest verify
            if (graph_cache.empty()) graph_failed.clear();   // ink/msf2
            cudaGraphExec_t exec = nullptr;
            for (const auto& e : graph_cache) if (e.key == key) { exec = e.exec; break; }
            bool key_skip = false;
            if (!exec && ink_trace::msf2()) { for (const auto& fk : graph_failed) if (fk == key) { key_skip = true; break; } }
            if (key_skip) { m.hybrid.gh.armed = false; emit_48_visits(M, 2, 0, row_pos[0], want_taps); forest_mode = false; return; }
            if (!exec) {
                cudaGraph_t gr = nullptr;
                const double ink_h2_c0 = ink_trace::on() ? ink_trace::now_ms() : 0.0;
                cudaError_t ge = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
                if (ge == cudaSuccess) {
                    emit_48_visits(M, 2, 0, 0, want_taps);
                    ge = cudaStreamEndCapture(st, &gr);
                    if (ge == cudaSuccess && gr) {
                        ge = cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0);
                        cudaGraphDestroy(gr);
                        gr = nullptr;   // one/ink6fix: the failure branch below destroys gr again when the instantiate fails (err 2): a double destroy corrupts the host heap
                    }
                }
                if (ge != cudaSuccess || !exec) {
                    cudaGetLastError();
                    if (gr) cudaGraphDestroy(gr);
                    if (ink_trace::msf2()) {   // ink/msf2: eager only for this M, keep cached graphs active
                        graph_failed.push_back(key);
                        std::fprintf(stderr, "[ink-msf2] Forest CUDA Graph skip M=%d (err=%d): keeping %zu cached graphs\n", M, (int)ge, graph_cache.size());
                    } else {
                        use_cuda_graph = false;
                    }
                    m.hybrid.gh.armed = false; emit_48_visits(M, 2, 0, row_pos[0], want_taps);
                    forest_mode = false;
                    return;
                }
                graph_cache.push_back({key, exec});
                if (ink_trace::on()) ink_h2_cap_add(ink_h2_c0);
            }
            if (::one_pxc::on()) ::one_pxc_g().pre<InkExpertDev>(st);   // one/pxcw-e2ppre: form e2p-pre only (a return in every other form)
            INK_CK(cudaGraphLaunch(exec, st));
            forest_mode = false;
            return;
        }
        emit_48_visits(M, 2, 0, row_pos[0], want_taps);
        forest_mode = false;
    }

    // Batched multi-slot 1-token-per-slot step (B = 1..64 concurrent requests, with safe eager fallback!)
    void forward_batched(const int32_t* tok_ids, const int32_t* slot_ids, const int32_t* pos_arr, int B, bool want_taps = false) {
        m.pxc_arm_standby();
        m.hybrid.gh.armed = false;   // one/a3 (AOT2): the host node visits are armed in the graph gate only (gh_arm)
        d2pf_wait_ready();   // ink/d2pf v2 (fix 9): the batched decode reads m.d_experts too
        if (m.ls_active && cur_stage != 0) bind_stage(0);
        int32_t* slot_buf = h_meta_pin + (meta_ring_idx++ & 63ull) * meta_ring_stride;
        std::memcpy(slot_buf, tok_ids, (size_t)B * 4);
        std::memcpy(slot_buf + B, slot_ids, (size_t)B * 4);
        std::memcpy(slot_buf + 2 * B, pos_arr, (size_t)B * 4);
        const double ink_h2_u0 = ink_trace::on() ? ink_trace::now_ms() : 0.0;   // ink/h2: the token-id copy call (T3 ms_h2d_wait)
        INK_CK(cudaMemcpyAsync(d_tok_ids, slot_buf, (size_t)B * 4, cudaMemcpyHostToDevice, st));
        if (ink_trace::on()) ink_h2_h2d_add(ink_h2_u0);   // ink/h2
        INK_CK(cudaMemcpyAsync(d_slots, slot_buf + B, (size_t)B * 4, cudaMemcpyHostToDevice, st));
        INK_CK(cudaMemcpyAsync(d_pos, slot_buf + 2 * B, (size_t)B * 4, cudaMemcpyHostToDevice, st));

        if (use_cuda_graph && !m.ls_active && B <= 64 && ((m.n_host_experts == 0 && !m.hybrid.b1_host_path(B)) || (B == 1 && !ink_trace::cpuk() && !m.hybrid.needs_eager()) || gh_arm(B))) {   // one/ink7b1:   // WP6d: ink/cpuk v3 fix 3a (eager B=1 when host experts exist) only with the lane switch
            GraphKey key{B, 10, want_taps ? 1 : 0, (int)kv_dtype, max_passes_override, ghk()};   // ink/trace: L in the key
            cudaGraphExec_t exec = nullptr;
            for (const auto& e : graph_cache) if (e.key == key) { exec = e.exec; break; }
            if (!exec) {
                cudaGraph_t gr = nullptr;
                const double ink_h2_c0 = ink_trace::on() ? ink_trace::now_ms() : 0.0;   // ink/h2: the capture starts (T3 ms_cap)
                cudaError_t ge = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
                if (ge == cudaSuccess) {
                    emit_48_visits(B, 1, 0, 0, want_taps);
                    ge = cudaStreamEndCapture(st, &gr);
                    if (ge == cudaSuccess && gr) {
                        ge = cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0);
                        cudaGraphDestroy(gr);
                        gr = nullptr;   // one/ink6fix: the failure branch below destroys gr again when the instantiate fails (err 2): a double destroy corrupts the host heap
                    }
                }
                if (ge != cudaSuccess || !exec) {
                    cudaGetLastError();
                    if (gr) cudaGraphDestroy(gr);
                    use_cuda_graph = false;
                    std::fprintf(stderr, "[InkCUDA] Batched CUDA Graph capture unavailable (err=%d): falling back to eager mode\n", (int)ge);
                    m.hybrid.gh.armed = false; emit_48_visits(B, 1, 0, 0, want_taps);
                    return;
                }
                graph_cache.push_back({key, exec});
                if (ink_trace::on()) ink_h2_cap_add(ink_h2_c0);   // ink/h2: captured and instantiated (T3 cap, ms_cap)
            }
            if (::one_pxc::on()) ::one_pxc_g().pre<InkExpertDev>(st);   // one/pxcw-e2ppre: form e2p-pre only (a return in every other form)
            INK_CK(cudaGraphLaunch(exec, st));
            return;
        }
        emit_48_visits(B, 1, 0, 0, want_taps);
    }

    // ---- Unembed + Softcap(30.0) + Argmax ----
    // Fast exact 2-stage screened argmax (0.14 ms on RTX 5090, 100.000% mathematically bit-exact up to M <= 32!)
    void head_argmax_exact(int M, int32_t* h_out_ids) {
        prof_mark_start();
        const auto& ui = m.tinfo("model.llm.unembed.weight");
        if (m.unembed_screen.ready && (ui.fmt == FMT_BF16 || ui.fmt == FMT_S6_K) && M <= kInkMaxTree) {
            if (ink_trace::freemem_on() && (d_dot_hat == nullptr || d_cand_ids == nullptr)) ink_trace::freemem_refuse("screen");   // ink/freemem
            const int V = m.man.c.vocab_unpadded;
            const int g1 = (V + 7) / 8;
            for (int m0 = 0; m0 < M; m0 += 8) {
                const int mc = std::min(8, M - m0);
                const float* hm = d_h_norm + (size_t)m0 * kInkHidden;
                k_ink_row_l2norm<<<mc, 256, 0, st>>>(hm, d_h_norm2, d_max_lb, d_cand_cnt, mc);
                if (mc == 1) {
                    k_ink_screen_pass1_multiM<1><<<g1, 256, 0, st>>>(
                        m.unembed_screen.q8, m.unembed_screen.sc, m.unembed_screen.eps,
                        hm, d_h_norm2, d_dot_hat, d_max_lb, mc, V);
                } else if (mc <= 4) {
                    k_ink_screen_pass1_multiM<4><<<g1, 256, 0, st>>>(
                        m.unembed_screen.q8, m.unembed_screen.sc, m.unembed_screen.eps,
                        hm, d_h_norm2, d_dot_hat, d_max_lb, mc, V);
                } else {
                    k_ink_screen_pass1_multiM<8><<<g1, 256, 0, st>>>(
                        m.unembed_screen.q8, m.unembed_screen.sc, m.unembed_screen.eps,
                        hm, d_h_norm2, d_dot_hat, d_max_lb, mc, V);
                }
                dim3 g2((V + 255) / 256, mc);
                k_ink_screen_pass2_bf16<<<g2, 256, 0, st>>>(
                    nullptr, m.unembed_screen.eps,
                    hm, d_h_norm2, d_dot_hat, d_max_lb, d_cand_ids, d_cand_cnt, 4096, mc, V);
                if (ui.fmt == FMT_BF16) {
                    k_ink_screen_eval_bf16<<<mc, 256, 0, st>>>(
                        (const uint16_t*)(m.d_trunk + ui.off), hm, d_cand_ids, d_cand_cnt, 4096, d_argmax + m0, mc);
                } else {
                    k_ink_screen_eval_s6k<<<mc, 256, 0, st>>>(
                        m.d_trunk + ui.off, hm, d_cand_ids, d_cand_cnt, 4096, d_argmax + m0, mc);
                }
            }
            prof_mark_end(7);
            INK_CK(cudaMemcpyAsync(h_out_ids, d_argmax, (size_t)M * 4, cudaMemcpyDeviceToHost, st));
            INK_CK(cudaStreamSynchronize(st));
            return;
        }
        head_logits_full(M);
        k_ink_argmax_rows<<<M, 1024, 0, st>>>(d_logits, m.man.c.vocab_unpadded, d_argmax);
        prof_mark_end(7);
        INK_CK(cudaMemcpyAsync(h_out_ids, d_argmax, (size_t)M * 4, cudaMemcpyDeviceToHost, st));
        INK_CK(cudaStreamSynchronize(st));
    }

    // ink/msf: Exact argmax for a contiguous tree slice [row_off, row_off + M) so each tree hits its exact N=1 head kernel.
    void head_argmax_exact_slice(int row_off, int M, int32_t* h_out_ids) {
        prof_mark_start();
        const float* h_base = d_h_norm + (size_t)row_off * kInkHidden;
        const auto& ui = m.tinfo("model.llm.unembed.weight");
        if (m.unembed_screen.ready && (ui.fmt == FMT_BF16 || ui.fmt == FMT_S6_K) && M <= kInkMaxTree) {
            const int V = m.man.c.vocab_unpadded;
            const int g1 = (V + 7) / 8;
            for (int m0 = 0; m0 < M; m0 += 8) {
                const int mc = std::min(8, M - m0);
                const float* hm = h_base + (size_t)m0 * kInkHidden;
                k_ink_row_l2norm<<<mc, 256, 0, st>>>(hm, d_h_norm2, d_max_lb, d_cand_cnt, mc);
                if (mc == 1)      k_ink_screen_pass1_multiM<1><<<g1, 256, 0, st>>>(m.unembed_screen.q8, m.unembed_screen.sc, m.unembed_screen.eps, hm, d_h_norm2, d_dot_hat, d_max_lb, mc, V);
                else if (mc <= 4) k_ink_screen_pass1_multiM<4><<<g1, 256, 0, st>>>(m.unembed_screen.q8, m.unembed_screen.sc, m.unembed_screen.eps, hm, d_h_norm2, d_dot_hat, d_max_lb, mc, V);
                else              k_ink_screen_pass1_multiM<8><<<g1, 256, 0, st>>>(m.unembed_screen.q8, m.unembed_screen.sc, m.unembed_screen.eps, hm, d_h_norm2, d_dot_hat, d_max_lb, mc, V);
                dim3 g2((V + 255) / 256, mc);
                k_ink_screen_pass2_bf16<<<g2, 256, 0, st>>>(nullptr, m.unembed_screen.eps, hm, d_h_norm2, d_dot_hat, d_max_lb, d_cand_ids, d_cand_cnt, 4096, mc, V);
                if (ui.fmt == FMT_BF16) k_ink_screen_eval_bf16<<<mc, 256, 0, st>>>((const uint16_t*)(m.d_trunk + ui.off), hm, d_cand_ids, d_cand_cnt, 4096, d_argmax + m0, mc);
                else                    k_ink_screen_eval_s6k<<<mc, 256, 0, st>>>(m.d_trunk + ui.off, hm, d_cand_ids, d_cand_cnt, 4096, d_argmax + m0, mc);
            }
            prof_mark_end(7);
            INK_CK(cudaMemcpyAsync(h_out_ids, d_argmax, (size_t)M * 4, cudaMemcpyDeviceToHost, st));
            INK_CK(cudaStreamSynchronize(st));
            return;
        }
        head_logits_from(h_base, M);
        k_ink_argmax_rows<<<M, 1024, 0, st>>>(d_logits, m.man.c.vocab_unpadded, d_argmax);
        prof_mark_end(7);
        INK_CK(cudaMemcpyAsync(h_out_ids, d_argmax, (size_t)M * 4, cudaMemcpyDeviceToHost, st));
        INK_CK(cudaStreamSynchronize(st));
    }

    // Full exact softcapped logits [n_want, 200058] for selected hidden rows in d_h_src -> d_logits
    void head_logits_from(const float* d_h_src, int n_want) {
        ensure_logits(n_want);
        const int V = m.man.c.vocab_unpadded;
        if (ink_trace::hc2()) {   // ink/hc2-v3 (class B): the head GEMV on the stored S6_K blocks; else the shipped route below
            const auto& ui = m.tinfo("model.llm.unembed.weight");
            const int K = (int)ui.cols();
            int why = 0;
            if (m.ls_active) why = 1;
            else if (ui.fmt != FMT_S6_K) why = 2;
            else if (K <= 0 || (K % hc2::HC2_EL) != 0 || K > hc2::HC2_KMAX) why = 3;
            else if (n_want > hc2::hc2_row_cap(V, K)) why = 4;
            if (why == 0) {
                const size_t nx = (size_t)n_want * K;
                k_ink_f32_to_bf16<<<((nx + 3) / 4 + 255) / 256, 256, 0, st>>>(d_h_src, d_x_bf16, nx);   // the x stage of gemm_bf16_compat
                int ink_hc2p_mr = 0;   // ink/hc2p: one pass for 1..16 rows when INK_HC2P=1
                if (ink_trace::m12() && ink_trace::hc2p() && hc2::hc2_m12_rows(m.d_trunk + ui.off, d_x_bf16, n_want, d_logits, V, V, K, st)) {   // ink/m12 (class A)
                    ink_trace::m12_ran(n_want);
                    ink_trace::hc2_ran(n_want, (int)ui.fmt, V, hc2::hc2_row_cap(V, K));
                    const size_t n = (size_t)n_want * V;
                    k_ink_softcap<<<(n + 255) / 256, 256, 0, st>>>(d_logits, n, m.man.c.logit_softcap);   // the shipped softcap
                    return;
                }
                if (ink_trace::hc2tc_verify() && ink_hc2tc::rows("verify", m.d_trunk + ui.off, d_x_bf16, n_want, d_logits, V, V, K, m.sm_cc, st)) {   // ink/hc2tc (class B)
                    ink_trace::hc2_ran(n_want, (int)ui.fmt, V, hc2::hc2_row_cap(V, K));
                    const size_t n = (size_t)n_want * V;
                    k_ink_softcap<<<(n + 255) / 256, 256, 0, st>>>(d_logits, n, m.man.c.logit_softcap);
                    return;
                }
                if (ink_trace::hc2p() && ink_trace::hc2pocc() && n_want <= 8) ink_trace::hc2pocc_ran(n_want);   // ink/hc2pocc
                if (ink_trace::hc2p() ? (hc2::hc2_occ_rows(ink_trace::hc2pocc(), m.d_trunk + ui.off, d_x_bf16, n_want, d_logits, V, V, K, 16, st, &ink_hc2p_mr)
                                         && (ink_trace::hc2p_ran(n_want, ink_hc2p_mr, hc2::hc2p_optin_bytes() / 1024), true))
                                      : hc2::hc2_sk_gemv_rows(m.d_trunk + ui.off, d_x_bf16, n_want, d_logits, V, V, K, st)) {
                    ink_trace::hc2_ran(n_want, (int)ui.fmt, V, hc2::hc2_row_cap(V, K));
                    const size_t n = (size_t)n_want * V;
                    k_ink_softcap<<<(n + 255) / 256, 256, 0, st>>>(d_logits, n, m.man.c.logit_softcap);   // the shipped softcap
                    return;
                }
                why = 3;
            }
            ink_trace::hc2_skip(why, (int)ui.fmt, n_want);
        }
        linear("model.llm.unembed.weight", d_h_src, d_logits, n_want, V);
        const size_t n = (size_t)n_want * V;
        k_ink_softcap<<<(n + 255) / 256, 256, 0, st>>>(d_logits, n, m.man.c.logit_softcap);
    }

    // Full exact softcapped logits [M, 200058] into d_logits
    void head_logits_full(int M) {
        head_logits_from(d_h_norm, M);
    }

    void free_all() {
        if (m.ls_active && cur_stage != 0) bind_stage(0);
        drop_all_graphs();
        graph_failed.clear();   // ink/msf2
        if (m.ls_active) {
            auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
            if (ls_stages[0].ev_done) { cudaEventDestroy(ls_stages[0].ev_done); ls_stages[0].ev_done = nullptr; }
            for (int s = 1; s < m.n_stages; ++s) {
                cudaSetDevice(m.stage_gpu[s]);
                StageExec& se = ls_stages[s];
                se.ws.free_all();
                fr(se.d_cur); fr(se.d_res); fr(se.d_bank_out);
                for (int i = 0; i < 8; ++i) fr(se.d_blocks[i]);
                for (int i = 0; i < 4; ++i) fr(se.d_bank[i]);
                fr(se.d_mixed); fr(se.d_msgs); fr(se.d_inp0); fr(se.d_inp1); fr(se.d_inp2);
                fr(se.d_q); fr(se.d_k_raw); fr(se.d_v_raw); fr(se.d_k); fr(se.d_v); fr(se.d_r);
                fr(se.d_k_dyn); fr(se.d_v_dyn); fr(se.d_sinks); fr(se.d_gate_attn); fr(se.d_rel_table);
                fr(se.d_attn_out); fr(se.d_wo_raw); fr(se.d_wo_conv); fr(se.d_moe_in); fr(se.d_moe_raw); fr(se.d_moe_conv);
                fr(se.d_ctrl_cat); fr(se.d_ctrl_gate); fr(se.d_ctrl_gain); fr(se.d_ctrl_forget);
                fr(se.d_attn_pm); fr(se.d_attn_pl); fr(se.d_attn_po);
                fr(se.d_pf_q); fr(se.d_pf_k); fr(se.d_pf_v); fr(se.d_pf_p);
                fr(se.d_pf_s); fr(se.d_pf_o); fr(se.d_pf_ot); fr(se.d_pf_m); fr(se.d_pf_l);
                fr(se.d_x_bf16); fr(se.d_w_scratch); fr(se.d_slots); fr(se.d_pos);
                if (se.ev_done) { cudaEventDestroy(se.ev_done); se.ev_done = nullptr; }
                if (se.cublas) { cublasDestroy(se.cublas); se.cublas = nullptr; }
                if (se.st) { cudaStreamDestroy(se.st); se.st = nullptr; }
            }
            cudaSetDevice(m.primary_gpu);
            if (h_ls_bounce) { cudaFreeHost(h_ls_bounce); h_ls_bounce = nullptr; }
            if (h_ls_meta_bounce) { cudaFreeHost(h_ls_meta_bounce); h_ls_meta_bounce = nullptr; }
        }
        if (m.ep2_active && m.peer_gpu >= 0) {
            cudaSetDevice(m.peer_gpu);
            peer_ws.free_all();
            if (d_peer_x) { cudaFree(d_peer_x); d_peer_x = nullptr; }
            if (d_peer_y) { cudaFree(d_peer_y); d_peer_y = nullptr; }
            if (ev_peer_done) { cudaEventDestroy(ev_peer_done); ev_peer_done = nullptr; }
            if (peer_st) { cudaStreamDestroy(peer_st); peer_st = nullptr; }
            cudaSetDevice(m.primary_gpu);
        }
        if (d_peer_y_rx) { cudaFree(d_peer_y_rx); d_peer_y_rx = nullptr; }
        if (ev_moe_ready) { cudaEventDestroy(ev_moe_ready); ev_moe_ready = nullptr; }
        if (h_ep_x)   { cudaFreeHost(h_ep_x); h_ep_x = nullptr; }
        if (h_ep_idx) { cudaFreeHost(h_ep_idx); h_ep_idx = nullptr; }
        if (h_ep_w)   { cudaFreeHost(h_ep_w); h_ep_w = nullptr; }
        if (h_ep_y)   { cudaFreeHost(h_ep_y); h_ep_y = nullptr; }
        xpf.free_all();   // ink/xpf
        if (ink_trace::pf_macro_v2() && pfm_host) { cudaFreeHost(pfm_host); pfm_host = nullptr; pfm_host_w = 0; }   // ink/pfm: the pinned window rows (review 018 N2)
        moe_ws.free_all();
        for (int v = 0; v < kInkVisits; ++v) {
            const int ip = ink_visit_phys(v);
            const int dev = m.ls_active ? m.stage_gpu[m.layer_owner[ip]] : m.primary_gpu;
            cudaSetDevice(dev);
            if (kv_vmm && !kv_desc[v].is_swa) {   // one/b1e: the K/V of this visit is a virtual range: the range frees its chunks, the pointers are not cudaFree arguments
                kv_desc[v].k_f16 = nullptr; kv_desc[v].v_f16 = nullptr;
                kv_desc[v].k_f8 = nullptr; kv_desc[v].v_f8 = nullptr;
                kv_desc[v].k_sc = nullptr; kv_desc[v].v_sc = nullptr;
                for (int b = 0; b < 4; ++b) kv_vmm_buf[v][b].r.release();
            }
            if (kv_desc[v].k_f16) { cudaFree(kv_desc[v].k_f16); kv_desc[v].k_f16 = nullptr; }
            if (kv_desc[v].v_f16) { cudaFree(kv_desc[v].v_f16); kv_desc[v].v_f16 = nullptr; }
            if (kv_desc[v].k_f8)  { cudaFree(kv_desc[v].k_f8);  kv_desc[v].k_f8 = nullptr; }
            if (kv_desc[v].v_f8)  { cudaFree(kv_desc[v].v_f8);  kv_desc[v].v_f8 = nullptr; }
            if (kv_desc[v].k_sc)  { cudaFree(kv_desc[v].k_sc);  kv_desc[v].k_sc = nullptr; }
            if (kv_desc[v].v_sc)  { cudaFree(kv_desc[v].v_sc);  kv_desc[v].v_sc = nullptr; }
            free_host_kv_visit(v);
            if (d_sconv_pool[v])  { cudaFree(d_sconv_pool[v]);  d_sconv_pool[v] = nullptr; }
        }
        cudaSetDevice(m.primary_gpu);
        auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fr(d_cur); fr(d_res); fr(d_prelude); fr(d_bank_out);
        for (int i = 0; i < 8; ++i) fr(d_blocks[i]);
        for (int i = 0; i < 2; ++i) fr(d_prelude_blocks[i]);
        for (int i = 0; i < 4; ++i) fr(d_bank[i]);
        fr(d_mixed); fr(d_msgs); fr(d_inp0); fr(d_inp1); fr(d_inp2);
        fr(d_q); fr(d_k_raw); fr(d_v_raw); fr(d_k); fr(d_v); fr(d_r);
        fr(d_k_dyn); fr(d_v_dyn); fr(d_sinks); fr(d_gate_attn); fr(d_rel_table);
        fr(d_attn_out); fr(d_wo_raw); fr(d_wo_conv); fr(d_moe_in); fr(d_moe_raw); fr(d_moe_conv);
        for (int qi = 0; qi < 3; ++qi) fr(d_normq8_q[qi]);   // ink/normq8
        fr(d_h_norm);
        for (int i = 0; i < kInkMaxTaps; ++i) { fr(d_taps[i]); fr(d_taps_compact[i]); }   // ink/taps
        n_taps = 0;
        fr(d_ctrl_cat); fr(d_ctrl_gate); fr(d_ctrl_gain); fr(d_ctrl_forget);
        fr(d_attn_pm); fr(d_attn_pl); fr(d_attn_po);
        fr(d_pf_q); fr(d_pf_k); fr(d_pf_v); fr(d_pf_p); fr(d_pf_s); fr(d_pf_o); fr(d_pf_ot); fr(d_pf_m); fr(d_pf_l);
        fr(d_pk1_o); fr(d_pk1_m); fr(d_pk1_l); pk1_sets = 0;   // ink/pk1
        fr(d_pfdet_fill);   // ink/pfdet
        fr(d_stage_k); fr(d_stage_v); fr(d_stage_sconv);
        fr(d_kv_desc_arr); fr(d_sconv_pool_arr); fr(d_acc_path);
        fr(d_x_bf16); fr(d_w_scratch); fr(d_logits); fr(d_fg_rel_T);
        fr(d_dot_hat); fr(d_h_norm2); fr(d_max_lb); fr(d_cand_ids); fr(d_cand_cnt); fr(d_argmax);
        fr(d_tok_ids); fr(d_slots); fr(d_pos); fr(d_is_img); fr(d_img_emb); fr(d_sconv_lag); fr(d_tree_anc); fr(d_tree_dep);
        if (h_meta_pin) { cudaFreeHost(h_meta_pin); h_meta_pin = nullptr; }
        if (ev_p0) { cudaEventDestroy(ev_p0); ev_p0 = nullptr; }
        if (ev_p1) { cudaEventDestroy(ev_p1); ev_p1 = nullptr; }
        for (auto& e : ink_t8_ev) if (e) { cudaEventDestroy(e); e = nullptr; }   // ink/trace T8
        if (d_b1_rc) { cudaFree(d_b1_rc); d_b1_rc = nullptr; }   // ink/b1 T9
        if (d_kvsim_prev) { cudaFree(d_kvsim_prev); d_kvsim_prev = nullptr; }   // ink/kvsim
        if (d_kvsim_cnt) { cudaFree(d_kvsim_cnt); d_kvsim_cnt = nullptr; }   // ink/kvsim
        d2pf.free_all();   // ink/d2pf
        if (ink_h1_rc_pin) { cudaFreeHost(ink_h1_rc_pin); ink_h1_rc_pin = nullptr; }   // ink/h1 + ink/d2pf
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (st) { cudaStreamDestroy(st); st = nullptr; }
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) (void)cudaDeviceGraphMemTrim(dev);
    }
};

}  // namespace strata::ink
