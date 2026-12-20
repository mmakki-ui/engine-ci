// engine/src/inkling2/cuda/ink_attn.cuh - Fused RelPos + Per-Query Sink Flash-GQA (24:8, head_dim=128) + Paged SWA/Global KV (FP16 & FP8)
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Exact Inkling-2-Mini Attention Invariants:
//   - 24 Q heads, 8 KV heads (3:1 GQA), head_dim = 128, zero RoPE
//   - 40 SWA-1024 visits (sliding window = 1024 -> valid keys have 0 <= q_pos - k_pos < 1024)
//   -  8 Global visits (phys layers 5, 11, 17, 23 -> valid keys have 0 <= k_pos <= q_pos)
//   - Relative position bias: rel_proj_pad [16, 1025] (col 1024 = 0.0f), dist = clamp(q_pos - k_pos, 0, 1024),
//     bias = dot16(r[q, h], rel_proj_pad[:, dist])!
//   - Per-query attention sink folded algebraically EXACTLY into online softmax:
//     Initialize m = sink[q, h], l = 1.0f, acc = 0.0f -> exp(s - m) / (exp(sink - m) + sum exp(s_k - m))!
//   - Supports:
//       * Single-slot & multi-slot continuous batching (B = 1..64) with FP16 or FP8 E4M3 KV!
//       * Tree-16 speculative verify (each tree node attends committed prefix [0..p0-1] + its exact tree ancestors!)
//       * Fast Split-K FlashDecoding for high SM occupancy on RTX 5090 (170 SMs)!
#pragma once

#include "ink_cuda.cuh"
#include <cuda_fp8.h>

namespace strata::ink {

// ---- KV Cache Representation (Native GPU FP16, FP8 E4M3, K8V8 INT8, and K8V4 INT8/INT4!) ----
enum class InkKvDtype : int {
    FP16 = 0,
    FP8  = 1,
    K8V8 = 2,
    K8V4 = 3,
};

// Per-visit KV cache descriptor passed by value to attention kernels (CUDA-Graph friendly!)
// Supports zero-copy Host KV Offloading: global tokens [0..dev_cap-1] live in VRAM and [dev_cap..cap_pos-1]
// live in mapped pinned host RAM (cudaHostAllocMapped + cudaHostGetDevicePointer) so lossless FP16 KV never OOMs!
struct InkKvVisitDesc {
    __half*  k_f16;      // [max_slots, dev_cap, 8, 128] (kv_fmt == 0)
    __half*  v_f16;
    uint8_t* k_f8;       // [max_slots, dev_cap, 8, 128] (FP8 E4M3 / K8V8 int8 / K8V4 int8)
    uint8_t* v_f8;       // [max_slots, dev_cap, 8, 128] (FP8 / K8V8) or [max_slots, dev_cap, 8, 64] (K8V4 packed 4-bit)
    float*   k_sc;       // [max_slots, dev_cap, 8] per-head FP32 scale
    float*   v_sc;
    __half*  h_k_f16;    // Mapped pinned host K [max_slots, host_cap, 8, 128] (global visits only)
    __half*  h_v_f16;
    uint8_t* h_k_f8;
    uint8_t* h_v_f8;
    float*   h_k_sc;
    float*   h_v_sc;
    int      cap_pos;    // SWA: swa_ring; Global: dev_cap + host_cap (total allocated elastic capacity <= max_ctx)
    int      dev_cap;    // Global: VRAM-resident prefix [0..dev_cap-1]; 0 when 100% host-offloaded
    int      host_cap;   // Global: mapped pinned host tail [dev_cap..dev_cap+host_cap-1]; 0 when VRAM-only
    bool     is_swa;
    uint8_t  kv_fmt;     // 0=FP16, 1=FP8, 2=K8V8, 3=K8V4
};

// Unified inline 4-dim KV loader for all 4 formats (FP16 / FP8 / K8V8 / K8V4) + transparent Host KV Offload!
__device__ __forceinline__ void ink_kv_load4(
    const InkKvVisitDesc& kv, int sl, int p_idx, int kh, int lane, float4& kv4, float4& vv4) {
    const bool use_host = (!kv.is_swa && kv.host_cap > 0 && p_idx >= kv.dev_cap);
    const int stride = use_host ? kv.host_cap : (kv.host_cap > 0 ? kv.dev_cap : kv.cap_pos);
    const int pos_l  = use_host ? (p_idx - kv.dev_cap) : p_idx;
    const size_t hbase = ((size_t)sl * stride + pos_l) * kInkKVHeads + kh;
    const size_t base  = hbase * kInkHeadDim + (size_t)lane * 4;
    if (kv.kv_fmt == 0) {
        const __half* pk = use_host ? kv.h_k_f16 : kv.k_f16;
        const __half* pv = use_host ? kv.h_v_f16 : kv.v_f16;
        const uint2 k2 = *(const uint2*)(pk + base);
        const uint2 v2 = *(const uint2*)(pv + base);
        const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k2.x));
        const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k2.y));
        const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v2.x));
        const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v2.y));
        kv4 = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
        vv4 = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
    } else if (kv.kv_fmt == 1) {
        const uint8_t* pk = use_host ? kv.h_k_f8 : kv.k_f8;
        const uint8_t* pv = use_host ? kv.h_v_f8 : kv.v_f8;
        const float sk = (use_host ? kv.h_k_sc : kv.k_sc)[hbase];
        const float sv = (use_host ? kv.h_v_sc : kv.v_sc)[hbase];
        const uint32_t k4 = *(const uint32_t*)(pk + base);
        const uint32_t v4 = *(const uint32_t*)(pv + base);
        const float2 kf0 = e4m3x2_to_f32x2((uint16_t)(k4 & 0xFFFFu));
        const float2 kf1 = e4m3x2_to_f32x2((uint16_t)(k4 >> 16));
        const float2 vf0 = e4m3x2_to_f32x2((uint16_t)(v4 & 0xFFFFu));
        const float2 vf1 = e4m3x2_to_f32x2((uint16_t)(v4 >> 16));
        kv4 = make_float4(kf0.x * sk, kf0.y * sk, kf1.x * sk, kf1.y * sk);
        vv4 = make_float4(vf0.x * sv, vf0.y * sv, vf1.x * sv, vf1.y * sv);
    } else if (kv.kv_fmt == 2) {
        const uint8_t* pk = use_host ? kv.h_k_f8 : kv.k_f8;
        const uint8_t* pv = use_host ? kv.h_v_f8 : kv.v_f8;
        const float sk = (use_host ? kv.h_k_sc : kv.k_sc)[hbase];
        const float sv = (use_host ? kv.h_v_sc : kv.v_sc)[hbase];
        const uint32_t k4 = *(const uint32_t*)(pk + base);
        const uint32_t v4 = *(const uint32_t*)(pv + base);
        kv4 = make_float4((float)(int8_t)(k4 & 0xFFu) * sk, (float)(int8_t)((k4 >> 8) & 0xFFu) * sk,
                          (float)(int8_t)((k4 >> 16) & 0xFFu) * sk, (float)(int8_t)(k4 >> 24) * sk);
        vv4 = make_float4((float)(int8_t)(v4 & 0xFFu) * sv, (float)(int8_t)((v4 >> 8) & 0xFFu) * sv,
                          (float)(int8_t)((v4 >> 16) & 0xFFu) * sv, (float)(int8_t)(v4 >> 24) * sv);
    } else {
        const uint8_t* pk = use_host ? kv.h_k_f8 : kv.k_f8;
        const uint8_t* pv = use_host ? kv.h_v_f8 : kv.v_f8;
        const float sk = (use_host ? kv.h_k_sc : kv.k_sc)[hbase];
        const float sv = (use_host ? kv.h_v_sc : kv.v_sc)[hbase];
        const uint32_t k4 = *(const uint32_t*)(pk + base);
        kv4 = make_float4((float)(int8_t)(k4 & 0xFFu) * sk, (float)(int8_t)((k4 >> 8) & 0xFFu) * sk,
                          (float)(int8_t)((k4 >> 16) & 0xFFu) * sk, (float)(int8_t)(k4 >> 24) * sk);
        const uint16_t vp = *(const uint16_t*)(pv + hbase * (kInkHeadDim / 2) + (size_t)lane * 2);
        const int v0 = (int)(vp & 0xFu) - 8;
        const int v1 = (int)((vp >> 4) & 0xFu) - 8;
        const int v2 = (int)((vp >> 8) & 0xFu) - 8;
        const int v3 = (int)((vp >> 12) & 0xFu) - 8;
        vv4 = make_float4((float)v0 * sv, (float)v1 * sv, (float)v2 * sv, (float)v3 * sv);
    }
}

// Unified 128-thread per-head KV store (all 4 formats + transparent Host KV Offload + FP16 overflow clamp!)
__device__ __forceinline__ void ink_kv_store_128(
    const InkKvVisitDesc& kv, int sl, int p_idx, int kh, int tid, float val, bool is_k, float sh[4]) {
    const bool use_host = (!kv.is_swa && kv.host_cap > 0 && p_idx >= kv.dev_cap);
    const int stride = use_host ? kv.host_cap : (kv.host_cap > 0 ? kv.dev_cap : kv.cap_pos);
    const int pos_l  = use_host ? (p_idx - kv.dev_cap) : p_idx;
    const size_t hbase = ((size_t)sl * stride + pos_l) * kInkKVHeads + kh;
    const size_t base  = hbase * kInkHeadDim;
    if (kv.kv_fmt == 0) {
        __half* dst = is_k ? (use_host ? kv.h_k_f16 : kv.k_f16) : (use_host ? kv.h_v_f16 : kv.v_f16);
        dst[base + tid] = __float2half_rn(fminf(fmaxf(val, -65504.0f), 65504.0f));
        return;
    }
    float mv = warp_max(fabsf(val));
    if ((tid & 31) == 0) sh[tid >> 5] = mv;
    __syncthreads();
    const float am = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
    uint8_t* dst8 = is_k ? (use_host ? kv.h_k_f8 : kv.k_f8) : (use_host ? kv.h_v_f8 : kv.v_f8);
    float* dst_sc = is_k ? (use_host ? kv.h_k_sc : kv.k_sc) : (use_host ? kv.h_v_sc : kv.v_sc);
    if (kv.kv_fmt == 1) {
        const float sc = am > 0.0f ? (am * (1.0f / 448.0f)) : 1.0f;
        const __nv_fp8_e4m3 qv(fminf(fmaxf(val / sc, -448.0f), 448.0f));
        dst8[base + tid] = qv.__x;
        if (tid == 0) dst_sc[hbase] = sc;
    } else if (kv.kv_fmt == 2 || is_k) {
        const float sc = am > 0.0f ? (am * (1.0f / 127.0f)) : 1.0f;
        const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
        const int8_t qv = (int8_t)max(-127, min(127, __float2int_rn(val * inv)));
        dst8[base + tid] = (uint8_t)qv;
        if (tid == 0) dst_sc[hbase] = sc;
    } else {
        // K8V4: V quantized to signed 4-bit [-7..+7] biased by +8 -> [1..15], two dims packed per byte!
        const float sc = am > 0.0f ? (am * (1.0f / 7.0f)) : 1.0f;
        const float inv = am > 0.0f ? (7.0f / am) : 0.0f;
        const uint32_t q = (uint32_t)(max(-7, min(7, __float2int_rn(val * inv))) + 8);
        const uint32_t q_hi = __shfl_xor_sync(0xFFFFFFFFu, q, 1);
        if ((tid & 1) == 0) {
            dst8[hbase * (kInkHeadDim / 2) + (tid >> 1)] = (uint8_t)((q & 0xFu) | ((q_hi & 0xFu) << 4));
        }
        if (tid == 0) dst_sc[hbase] = sc;
    }
}

// Write K, V [M, 8, 128] FP32 into KV cache at positions pos_arr[m] for slot_arr[m]
// (For SWA, writes to ring index pos % cap_pos; for Global, guards 0 <= pos < cap_pos to prevent CUDA error 700!).
__global__ void __launch_bounds__(128) k_ink_kv_write(
    const float* __restrict__ k_in,     // [M, 8, 128]
    const float* __restrict__ v_in,     // [M, 8, 128]
    const int32_t* __restrict__ slots,  // [M] (null -> slot0)
    int slot0,
    const int32_t* __restrict__ pos,    // [M]
    InkKvVisitDesc kv,
    int M) {
    const int m = blockIdx.y;
    const int h = blockIdx.x;  // 0..7
    const int d = threadIdx.x; // 0..127
    if (m >= M || h >= kInkKVHeads) return;

    const int sl = slots ? slots[m] : slot0;
    const int p = pos[m];
    if (p < 0 || (!kv.is_swa && p >= kv.cap_pos)) return;
    const int p_idx = kv.is_swa ? (p % kv.cap_pos) : p;
    const float kv_val = k_in[((size_t)m * kInkKVHeads + h) * kInkHeadDim + d];
    const float vv_val = v_in[((size_t)m * kInkKVHeads + h) * kInkHeadDim + d];
    __shared__ float sk[4], sv[4];
    ink_kv_store_128(kv, sl, p_idx, h, d, kv_val, true, sk);
    ink_kv_store_128(kv, sl, p_idx, h, d, vv_val, false, sv);
}

// ---- FUSED 1-Launch Post-QKV Kernel (K/V ShortConv4 + Q/K/V/R Clip + V RMSNorm + Global Tau + KV Write/Stage!) ----
// Collapses 4 launches + 2 D2D memcpys into ONE launch for M=1 decode, B=1..64 batched, and Tree-16 verify!
// Grid: (64 blocks = 24 Q + 8 K + 8 V + 24 R, M tokens), Block: 128 threads (1 dim/thread!)
__global__ void __launch_bounds__(128) k_ink_post_qkv_fused(
    float* __restrict__ q,                 // [M, 24, 128] in/out
    const float* __restrict__ q_scale, int q_scale_elems,
    const float* __restrict__ k_raw,       // [M, 8, 128]
    const float* __restrict__ v_raw,       // [M, 8, 128]
    const float* __restrict__ sw_k,        // [1024, 4]
    const float* __restrict__ sw_v,        // [1024, 4]
    const float* __restrict__ k_dyn,       // [M, 8, 4] or nullptr
    const float* __restrict__ v_dyn,       // [M, 8, 4] or nullptr
    float* __restrict__ hist_k_pool,       // [max_slots, 3, 1024]
    float* __restrict__ hist_v_pool,       // [max_slots, 3, 1024]
    float* __restrict__ k_out,             // [M, 8, 128] (written in tree mode for tree_k!)
    float* __restrict__ v_out,             // [M, 8, 128] (written in tree mode for tree_v!)
    float* __restrict__ r,                 // [M, 24, 16] in/out
    const float* __restrict__ r_scale, int r_scale_elems,
    const int32_t* __restrict__ slots,     // [M] (null -> slot0)
    int slot0,
    const int32_t* __restrict__ pos_arr,   // [M]
    const int8_t* __restrict__ lag_idx,    // [M, 3] (tree mode only!)
    float* __restrict__ stage_k,           // [16, 1024] (tree mode only!)
    float* __restrict__ stage_v,           // [16, 1024] (tree mode only!)
    float* __restrict__ stage_sconv,       // [16, kInkSconvCh] (tree mode only!)
    InkKvVisitDesc kv,
    bool is_global,
    int mode,                              // 0 = single-tok M=1, 1 = batched B=1..64, 2 = Tree-16 verify
    int M) {
    const int m = blockIdx.y;
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;  // 0..127
    if (m >= M) return;

    float tau = 1.0f;
    if (is_global) {
        const float ratio = (float)(pos_arr[m] + 1) * (1.0f / (float)kInkLogFloor);
        tau = 1.0f + kInkLogAlpha * logf(fmaxf(1.0f, ratio));
    }

    __shared__ float sh[8];
    if (blk < 24) {
        const int h = blk;
        float* qp = q + ((size_t)m * kInkHeads + h) * kInkHeadDim;
        float val = qp[tid];
        if (q_scale) {
            const int si = (q_scale_elems == kInkHeadDim) ? tid : (h * kInkHeadDim + tid);
            val *= q_scale[si];
        }
        float ss = block_sum(val * val, sh);
        const float factor = fminf(1.0f, kInkQkClip / (sqrtf(ss) + 1e-6f)) * tau;
        qp[tid] = val * factor;
    } else if (blk < 40) {
        const bool is_k = (blk < 32);
        const int kh = is_k ? (blk - 24) : (blk - 32);
        const int c  = kh * kInkHeadDim + tid;
        const int sl = ((mode == 1 || mode == 2) && slots) ? slots[m] : slot0;   // ink/msf: forest mode == 2 carries slots
        const float* raw = is_k ? k_raw : v_raw;
        const float* swp = is_k ? sw_k : sw_v;
        const float* dyn = is_k ? k_dyn : v_dyn;
        float* hist = (is_k ? hist_k_pool : hist_v_pool) + (size_t)sl * 3 * kInkKVDim;

        const float cur = raw[(size_t)m * kInkKVDim + c];
        float h0, h1, h2;
        if (mode == 2) {
            auto fetch = [&](int idx) -> float {
                return idx >= 0 ? raw[(size_t)idx * kInkKVDim + c] : hist[(size_t)(3 + idx) * kInkKVDim + c];
            };
            h2 = fetch((int)lag_idx[m * 3 + 0]);
            h1 = fetch((int)lag_idx[m * 3 + 1]);
            h0 = fetch((int)lag_idx[m * 3 + 2]);
            if (stage_sconv) stage_sconv[(size_t)m * kInkSconvCh + (is_k ? 0 : kInkKVDim) + c] = cur;
        } else {
            h0 = hist[0 * kInkKVDim + c];
            h1 = hist[1 * kInkKVDim + c];
            h2 = hist[2 * kInkKVDim + c];
            hist[0 * kInkKVDim + c] = h1;
            hist[1 * kInkKVDim + c] = h2;
            hist[2 * kInkKVDim + c] = cur;
        }
        const float4 sw = reinterpret_cast<const float4*>(swp)[c];
        float acc = h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w;
        const float sc_conv = dyn ? (1.0f / 3.0f) : 0.44721359549995793f;
        if (dyn) {
            const float4 dt = reinterpret_cast<const float4*>(dyn + ((size_t)m * kInkKVHeads + kh) * 4)[0];
            acc += cur * dt.x + h2 * dt.y + h1 * dt.z + h0 * dt.w;
        }
        float val = (cur + acc) * sc_conv;

        // K: L2 clip; V: parameterless RMSNorm
        float ss = block_sum(val * val, sh);
        if (is_k) {
            val *= fminf(1.0f, kInkQkClip / (sqrtf(ss) + 1e-6f));
        } else {
            val *= rsqrtf(ss * (1.0f / (float)kInkHeadDim) + kInkRmsEps);
        }

        if (mode == 2) {
            // Round to FP16 when KV cache is FP16 so tree_k/tree_v are 100% bitwise identical to committed KV reads!
            const float kv_val = (kv.kv_fmt != 0) ? val : __half2float(__float2half_rn(fminf(fmaxf(val, -65504.0f), 65504.0f)));
            (is_k ? k_out : v_out)[(size_t)m * kInkKVDim + c] = kv_val;
            (is_k ? stage_k : stage_v)[(size_t)m * kInkKVDim + c] = val;
        } else {
            // Direct write into KV cache (FP16 / FP8 / K8V8 / K8V4) with defensive OOB guard!
            const int p = pos_arr[m];
            if (p >= 0 && (kv.is_swa || p < kv.cap_pos)) {
                const int p_idx = kv.is_swa ? (p % kv.cap_pos) : p;
                ink_kv_store_128(kv, sl, p_idx, kh, tid, val, is_k, sh);
            }
        }
    } else if (blk < 64) {
        if (tid < kInkDRel) {
            const int h = blk - 40;
            float* rp = r + ((size_t)m * kInkHeads + h) * kInkDRel;
            float val = rp[tid];
            if (r_scale) {
                const int si = (r_scale_elems == kInkDRel) ? tid : (h * kInkDRel + tid);
                val *= r_scale[si];
            }
            float ss = val * val;
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) ss += __shfl_xor_sync(0x0000FFFFu, ss, o);
            const float factor = fminf(1.0f, kInkRelClip / (sqrtf(ss) + 1e-6f)) * tau;
            rp[tid] = val * factor;
        }
    }
}

// ---- Precompute relative-position bias table for a batch of M queries:
//      rel_table[m, h, dist] = sum_{c=0..15} r[m, h, c] * rel_proj_pad[c, dist] for dist in 0..1024!
//      Grid: (24 heads, M tokens) — wait: 1025 cols = 4 iterations of 256 threads! Only 16 FMAs/thread -> < 5 us!
__global__ void __launch_bounds__(256) k_ink_rel_table(
    const float* __restrict__ r,          // [M, 24, 16]
    const float* __restrict__ rel_proj,   // [16, 1024] F32 (note: col 1024 is implicitly 0.0f!)
    float* __restrict__ table,            // [M, 24, 1025] F32
    int M) {
    const int m = blockIdx.y;
    const int h = blockIdx.x;  // 0..23
    if (m >= M || h >= kInkHeads) return;
    __shared__ float sr[kInkDRel];
    if (threadIdx.x < kInkDRel) sr[threadIdx.x] = r[((size_t)m * kInkHeads + h) * kInkDRel + threadIdx.x];
    __syncthreads();

    float* dst = table + ((size_t)m * kInkHeads + h) * (kInkRelExtent + 1);
    for (int d = threadIdx.x; d < kInkRelExtent; d += 256) {
        float acc = 0.0f;
#pragma unroll
        for (int c = 0; c < kInkDRel; ++c) {
            acc = fmaf(sr[c], rel_proj[(size_t)c * kInkRelExtent + d], acc);
        }
        dst[d] = acc;
    }
    if (threadIdx.x == 0) dst[kInkRelExtent] = 0.0f;
}

// ==== ink/attsh (class A): shared rel_proj loader across M<=16 nodes (grid=(24 heads, 4 tiles), block=256) ====
__global__ void __launch_bounds__(256) k_ink_rel_table_sh(
    const float* __restrict__ r,          // [M, 24, 16]
    const float* __restrict__ rel_proj,   // [16, 1024] F32
    float* __restrict__ table,            // [M, 24, 1025] F32
    int M) {
    const int h = blockIdx.x;
    const int d = blockIdx.y * 256 + threadIdx.x;
    // ink/attsh rev1: the guard below is before __syncthreads; d must never trip it: the launch grid is (kInkHeads, 4) x 256 threads
    static_assert(kInkRelExtent == 4 * 256, "ink/attsh: grid y = 4 x 256 threads must cover kInkRelExtent exactly (launch dim3(kInkHeads, 4))");
    if (h >= kInkHeads || d >= kInkRelExtent || M <= 0 || M > 16) return;
    __shared__ float sr[16][kInkDRel];
    const int total_r = M * kInkDRel;
    if (threadIdx.x < total_r) {
        const int rm = threadIdx.x / kInkDRel;
        const int rc = threadIdx.x % kInkDRel;
        sr[rm][rc] = r[((size_t)rm * kInkHeads + h) * kInkDRel + rc];
    }
    __syncthreads();

    float rp[kInkDRel];
#pragma unroll
    for (int c = 0; c < kInkDRel; ++c) {
        rp[c] = rel_proj[(size_t)c * kInkRelExtent + d];
    }
    for (int m = 0; m < M; ++m) {
        float acc = 0.0f;
#pragma unroll
        for (int c = 0; c < kInkDRel; ++c) {
            acc = fmaf(sr[m][c], rp[c], acc);
        }
        table[((size_t)m * kInkHeads + h) * (kInkRelExtent + 1) + d] = acc;
    }
    if (blockIdx.y == 0 && threadIdx.x < M) {
        table[((size_t)threadIdx.x * kInkHeads + h) * (kInkRelExtent + 1) + kInkRelExtent] = 0.0f;
    }
}

// ---- High-Speed Flash-GQA Kernel (Unified for Decode, Batched Decode B=1..64, Prefill, AND Tree-16 Verify!) ----
// One block of 128 threads (4 warps) per (query_idx m, q_head h) — OR Split-K when kv_len is large!
// Each thread owns 1 dimension d in 0..127 (or 4 warps cooperate over K tiles, 4 dims/lane)!
// WAIT: Using 1 warp (32 lanes, 4 dims/lane = float4!) per K-split -> 4 warps = 4-way K-parallelism inside ONE block!
// Let's verify that!
//   - 4 warps = 128 threads per block:
//   - Each warp holds its OWN independent online-softmax state (m_w, l_w, acc_w[4]) over stride-4 keys (k = k0 + warp, k0 + warp + 4, ...)!
//   - Each lane (0..31) holds 4 contiguous dims (d = 4*lane .. 4*lane+3) -> 128-bit float4 / half4 loads!!
//   - Inside the inner loop over keys, dot(q, k) is a single 5-step warp reduction (NO __syncthreads() in the hot loop!!)!
//   - At the end of the K-loop, ONE tiny 4-warp online-softmax merge in shared memory + fold per-query sink + multiply by sigmoid(gate_attn)!
// THAT IS INSANELY FAST!! Zero shared-memory syncs inside the inner loop, 100% coalesced 128-bit loads, and exact online softmax!

__global__ void __launch_bounds__(128) k_ink_flash_gqa(
    const float* __restrict__ q,          // [M, 24, 128]
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    const float* __restrict__ sinks,      // [M, 24]
    const float* __restrict__ gate_attn,  // [M, 24, 128] (optional: fused * sigmoid(gate_attn)!)
    InkKvVisitDesc kv,
    const int32_t* __restrict__ slots,    // [M] (null -> slot 0)
    const int32_t* __restrict__ q_pos,    // [M] query position of each token m
    // Optional tree verify fields (nullptr for normal decode/prefill/batched):
    const float* __restrict__ tree_k,     // [M, 8, 128] current batch's K (uncommitted tree nodes)
    const float* __restrict__ tree_v,     // [M, 8, 128] current batch's V
    const uint8_t* __restrict__ tree_anc, // [M, 16] ancestor node indices for node m (depth+1 entries)
    const uint8_t* __restrict__ tree_dep, // [M] depth of node m in tree (0..15)
    int tree_p0,                          // committed prefix length before tree root (prefix keys = [0..tree_p0-1])
    float* __restrict__ out,              // [M, 24, 128]
    int M) {
    const int m = blockIdx.y;
    const int h = blockIdx.x;  // 0..23
    if (m >= M || h >= kInkHeads) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31 -> dims 4*lane .. 4*lane+3
    const int kh   = h / 3;      // 24:8 GQA (3 Q heads per KV head!)
    const int sl   = slots ? slots[m] : 0;
    const int qp   = q_pos[m];
    const float scale = 0.08838834764831845f;  // 1 / sqrt(128)

    const float4 qv = *(const float4*)(q + ((size_t)m * kInkHeads + h) * kInkHeadDim + lane * 4);
    const float* rt = rel_table + ((size_t)m * kInkHeads + h) * (kInkRelExtent + 1);

    const int tp0 = (tree_k && tree_dep) ? (qp - (int)tree_dep[m]) : (tree_k ? q_pos[0] : tree_p0);   // ink/msf: per-row root pos
    // Determine valid committed KV range [k_start, k_end)
    const int k_start = kv.is_swa ? max(0, qp - kInkSwaWin + 1) : 0;
    const int k_end   = tree_k ? tp0 : (qp + 1);

    // Each of 4 warps maintains its own online-softmax accumulator!
    // Warp 0 initializes with the per-query sink (m = sink, l = 1.0f); warps 1..3 start empty (m = -inf, l = 0.0f)!
    float mw = (warp == 0) ? sinks[(size_t)m * kInkHeads + h] : -1e30f;
    float lw = (warp == 0) ? 1.0f : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    auto attend_kv = [&](float4 kv4, float4 vv4, int k_pos) {
        float dot = qv.x * kv4.x + qv.y * kv4.y + qv.z * kv4.z + qv.w * kv4.w;
        dot = warp_sum(dot) * scale;
        const int dist = min(max(qp - k_pos, 0), kInkRelExtent);
        const float sc = dot + rt[dist];
        const float m_new = fmaxf(mw, sc);
        const float alpha = __expf(mw - m_new);
        const float p = __expf(sc - m_new);
        lw = lw * alpha + p;
        a0 = a0 * alpha + p * vv4.x;
        a1 = a1 * alpha + p * vv4.y;
        a2 = a2 * alpha + p * vv4.z;
        a3 = a3 * alpha + p * vv4.w;
        mw = m_new;
    };

    // 1. Committed KV cache loop (stride 4 across the 4 warps)
    const int k_end_safe = kv.is_swa ? k_end : min(k_end, kv.cap_pos);
    for (int kp = k_start + warp; kp < k_end_safe; kp += 4) {
        const int p_idx = kv.is_swa ? (kp % kv.cap_pos) : kp;
        float4 kv4, vv4;
        ink_kv_load4(kv, sl, p_idx, kh, lane, kv4, vv4);
        attend_kv(kv4, vv4, kp);
    }

    // 2. Tree-32 ancestor keys (only when tree_k != nullptr)
    if (tree_k) {
        const int dep = (int)tree_dep[m];
        for (int d_i = warp; d_i <= dep; d_i += 4) {
            const int anc_node = (int)tree_anc[m * kInkMaxTreeDepth + d_i];
            const int kp = tp0 + d_i;
            if (kv.is_swa && (qp - kp) >= kInkSwaWin) continue;
            const size_t tbase = ((size_t)anc_node * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
            const float4 kv4 = *(const float4*)(tree_k + tbase);
            const float4 vv4 = *(const float4*)(tree_v + tbase);
            attend_kv(kv4, vv4, kp);
        }
    }

    // 3. Merge the 4 warps' online-softmax accumulators in shared memory!
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_a[4][kInkHeadDim];
    if (lane == 0) {
        sm_m[warp] = mw;
        sm_l[warp] = lw;
    }
    sm_a[warp][lane * 4 + 0] = a0;
    sm_a[warp][lane * 4 + 1] = a1;
    sm_a[warp][lane * 4 + 2] = a2;
    sm_a[warp][lane * 4 + 3] = a3;
    __syncthreads();

    if (warp == 0) {
        float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = sm_l[0] > 0.0f ? __expf(sm_m[0] - mg) : 0.0f;
        float w1 = sm_l[1] > 0.0f ? __expf(sm_m[1] - mg) : 0.0f;
        float w2 = sm_l[2] > 0.0f ? __expf(sm_m[2] - mg) : 0.0f;
        float w3 = sm_l[3] > 0.0f ? __expf(sm_m[3] - mg) : 0.0f;
        const float l_tot = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        const float inv_l = 1.0f / l_tot;

        const size_t obase = ((size_t)m * kInkHeads + h) * kInkHeadDim + lane * 4;
        float o0 = (sm_a[0][lane * 4 + 0] * w0 + sm_a[1][lane * 4 + 0] * w1 + sm_a[2][lane * 4 + 0] * w2 + sm_a[3][lane * 4 + 0] * w3) * inv_l;
        float o1 = (sm_a[0][lane * 4 + 1] * w0 + sm_a[1][lane * 4 + 1] * w1 + sm_a[2][lane * 4 + 1] * w2 + sm_a[3][lane * 4 + 1] * w3) * inv_l;
        float o2 = (sm_a[0][lane * 4 + 2] * w0 + sm_a[1][lane * 4 + 2] * w1 + sm_a[2][lane * 4 + 2] * w2 + sm_a[3][lane * 4 + 2] * w3) * inv_l;
        float o3 = (sm_a[0][lane * 4 + 3] * w0 + sm_a[1][lane * 4 + 3] * w1 + sm_a[2][lane * 4 + 3] * w2 + sm_a[3][lane * 4 + 3] * w3) * inv_l;

        if (gate_attn) {
            const float4 gv = *(const float4*)(gate_attn + obase);
            o0 *= 1.0f / (1.0f + __expf(-gv.x));
            o1 *= 1.0f / (1.0f + __expf(-gv.y));
            o2 *= 1.0f / (1.0f + __expf(-gv.z));
            o3 *= 1.0f / (1.0f + __expf(-gv.w));
        }
        *(float4*)(out + obase) = make_float4(o0, o1, o2, o3);
    }
}

// ============================================================================
// Adaptive Split-K FlashDecoding with 3-Head GQA KV Sharing (up to 32 splits -> 256 CTAs on M=1 -> saturates sm_75..sm_120!)
// ============================================================================
constexpr int kInkAttnSplits = 8;
constexpr int kInkAttnMaxSplits = 32;

__global__ void __launch_bounds__(128) k_ink_flash_gqa_splitk(
    const float* __restrict__ q,          // [M, 24, 128]
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    const float* __restrict__ sinks,      // [M, 24]
    InkKvVisitDesc kv,
    const int32_t* __restrict__ slots,    // [M] (null -> slot0)
    int slot0,
    const int32_t* __restrict__ q_pos,    // [M]
    const float* __restrict__ tree_k,     // [M, 8, 128] optional
    const float* __restrict__ tree_v,     // [M, 8, 128] optional
    const uint8_t* __restrict__ tree_anc, // [M, 16]
    const uint8_t* __restrict__ tree_dep, // [M]
    int tree_p0,
    float* __restrict__ part_m,           // [M, 24, n_splits]
    float* __restrict__ part_l,           // [M, 24, n_splits]
    float* __restrict__ part_o,           // [M, 24, n_splits, 128]
    int M,
    int n_splits = kInkAttnSplits) {
    const int kh = blockIdx.x;  // 0..7
    const int sp = blockIdx.y;  // 0..n_splits-1
    const int m  = blockIdx.z;  // 0..M-1
    if (kh >= kInkKVHeads || sp >= n_splits || m >= M) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;  // 0..3
    const int lane = tid & 31;  // 0..31 -> dims 4*lane .. 4*lane+3
    const int sl   = slots ? slots[m] : slot0;
    const int qp   = q_pos[m];
    const float scale = 0.08838834764831845f;

    const int h0 = 3 * kh;
    const float4 qv0 = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 0) * kInkHeadDim + lane * 4);
    const float4 qv1 = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 1) * kInkHeadDim + lane * 4);
    const float4 qv2 = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 2) * kInkHeadDim + lane * 4);
    const float* rt0 = rel_table + ((size_t)m * kInkHeads + h0 + 0) * (kInkRelExtent + 1);
    const float* rt1 = rel_table + ((size_t)m * kInkHeads + h0 + 1) * (kInkRelExtent + 1);
    const float* rt2 = rel_table + ((size_t)m * kInkHeads + h0 + 2) * (kInkRelExtent + 1);

    const int tp0 = (tree_k && tree_dep) ? (qp - (int)tree_dep[m]) : (tree_k ? q_pos[0] : tree_p0);   // ink/msf: per-row root pos
    const int k_start = kv.is_swa ? max(0, qp - kInkSwaWin + 1) : 0;
    const int k_end   = qp + 1;
    const int k_len   = max(0, k_end - k_start);
    const int per_sp  = (k_len + n_splits - 1) / n_splits;
    const int s_beg   = k_start + sp * per_sp;
    const int s_end   = min(k_end, s_beg + per_sp);

    // Split 0 / warp 0 folds the per-query sink!
    float mw[3] = {
        (sp == 0 && warp == 0) ? sinks[(size_t)m * kInkHeads + h0 + 0] : -1e30f,
        (sp == 0 && warp == 0) ? sinks[(size_t)m * kInkHeads + h0 + 1] : -1e30f,
        (sp == 0 && warp == 0) ? sinks[(size_t)m * kInkHeads + h0 + 2] : -1e30f
    };
    float lw[3] = {
        (sp == 0 && warp == 0) ? 1.0f : 0.0f,
        (sp == 0 && warp == 0) ? 1.0f : 0.0f,
        (sp == 0 && warp == 0) ? 1.0f : 0.0f
    };
    float a[3][4] = {};

    auto attend3 = [&](float4 kv4, float4 vv4, int k_pos) {
        const int dist = min(max(qp - k_pos, 0), kInkRelExtent);
        float d0 = warp_sum(qv0.x * kv4.x + qv0.y * kv4.y + qv0.z * kv4.z + qv0.w * kv4.w) * scale + rt0[dist];
        float d1 = warp_sum(qv1.x * kv4.x + qv1.y * kv4.y + qv1.z * kv4.z + qv1.w * kv4.w) * scale + rt1[dist];
        float d2 = warp_sum(qv2.x * kv4.x + qv2.y * kv4.y + qv2.z * kv4.z + qv2.w * kv4.w) * scale + rt2[dist];
        const float sc[3] = {d0, d1, d2};
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float mn = fmaxf(mw[r], sc[r]);
            const float al = __expf(mw[r] - mn);
            const float p  = __expf(sc[r] - mn);
            lw[r] = lw[r] * al + p;
            a[r][0] = a[r][0] * al + p * vv4.x;
            a[r][1] = a[r][1] * al + p * vv4.y;
            a[r][2] = a[r][2] * al + p * vv4.z;
            a[r][3] = a[r][3] * al + p * vv4.w;
            mw[r] = mn;
        }
    };

    // Unified bit-exact loop: every key kp (committed OR tree ancestor!) lands in the EXACT same (split, warp) as M=1!
    for (int kp = s_beg + warp; kp < s_end; kp += 4) {
        float4 kv4, vv4;
        if (tree_k && kp >= tp0) {
            const int anc_node = (int)tree_anc[m * kInkMaxTreeDepth + (kp - tp0)];
            const size_t tbase = ((size_t)anc_node * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
            kv4 = *(const float4*)(tree_k + tbase);
            vv4 = *(const float4*)(tree_v + tbase);
        } else {
            if (!kv.is_swa && (kp < 0 || kp >= kv.cap_pos)) continue;
            const int p_idx = kv.is_swa ? (kp % kv.cap_pos) : kp;
            ink_kv_load4(kv, sl, p_idx, kh, lane, kv4, vv4);
        }
        attend3(kv4, vv4, kp);
    }

    // Merge 4 warps inside this split for each of the 3 Q heads -> write to part_m / part_l / part_o!
    __shared__ float sm_m[4], sm_l[4], sm_a[4][kInkHeadDim];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (lane == 0) { sm_m[warp] = mw[r]; sm_l[warp] = lw[r]; }
        sm_a[warp][lane * 4 + 0] = a[r][0];
        sm_a[warp][lane * 4 + 1] = a[r][1];
        sm_a[warp][lane * 4 + 2] = a[r][2];
        sm_a[warp][lane * 4 + 3] = a[r][3];
        __syncthreads();
        if (warp == 0) {
            float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
            float w0 = sm_l[0] > 0.0f ? __expf(sm_m[0] - mg) : 0.0f;
            float w1 = sm_l[1] > 0.0f ? __expf(sm_m[1] - mg) : 0.0f;
            float w2 = sm_l[2] > 0.0f ? __expf(sm_m[2] - mg) : 0.0f;
            float w3 = sm_l[3] > 0.0f ? __expf(sm_m[3] - mg) : 0.0f;
            const float lt = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
            const size_t idx_sp = ((size_t)m * kInkHeads + h0 + r) * n_splits + sp;
            if (lane == 0) { part_m[idx_sp] = mg; part_l[idx_sp] = lt; }
            *(float4*)(part_o + idx_sp * kInkHeadDim + lane * 4) = make_float4(
                sm_a[0][lane * 4 + 0] * w0 + sm_a[1][lane * 4 + 0] * w1 + sm_a[2][lane * 4 + 0] * w2 + sm_a[3][lane * 4 + 0] * w3,
                sm_a[0][lane * 4 + 1] * w0 + sm_a[1][lane * 4 + 1] * w1 + sm_a[2][lane * 4 + 1] * w2 + sm_a[3][lane * 4 + 1] * w3,
                sm_a[0][lane * 4 + 2] * w0 + sm_a[1][lane * 4 + 2] * w1 + sm_a[2][lane * 4 + 2] * w2 + sm_a[3][lane * 4 + 2] * w3,
                sm_a[0][lane * 4 + 3] * w0 + sm_a[1][lane * 4 + 3] * w1 + sm_a[2][lane * 4 + 3] * w2 + sm_a[3][lane * 4 + 3] * w3);
        }
        __syncthreads();
    }
}

// ==== ink/ATTMMA (INK_ATTMMA=1; class B): the split-K decode attention of an FP16 cache on the tensor cores ==========
// The Maya attn_decode_mma form (maya/src/ik2/ik2_kernels.cu:1587, MIT) on k_ink_flash_gqa_splitk's job. The same
// grid (8 KV heads, n_splits, M) and split count as shipped; a block is one (KV head, split, row). A warp takes runs
// of 16-key steps of the split's range [s_beg, s_end) (the shipped loop takes single keys at stride 4): the keys
// summed are the shipped set. A step: Q K^T and P V on mma.sync m16n8k16 - the K and V rows straight from the cache
// into the fragments (uint2 / uint4 loads, no shared memory, no ldmatrix), q rounded to FP16 in registers from the
// FP32 d_q, FP32 accumulate - and the online softmax in the log2 domain, a lane for the two heads qa = 2 tq and
// qb = 2 tq + 1 (R = 3: only heads 0, 1, 2 exist; Maya's q_ok / a_ok / b_ok masking covers it), the step's max by
// shuffle and a rescale only when it rises. The rel bias is the shipped gather rt[dist] (dist clamped to 0..1024).
// The mapped host part of a global visit is resolved per key like ink_kv_load4; a masked key (past the token, past
// cap_pos or past s_end) reads the clamped newest row and its logits go to -inf, so no load is out of bounds.
// The tail merges the warp's 8 lanes per head by shuffle, then the block's 4 warps into the shipped part_m /
// part_l / part_o (one dim a thread): part_m = log2 max * ln 2 (the p values of the log2 domain are the natural
// ones), part_l and part_o equal, the sink folded into split 0 as shipped. So k_ink_flash_gqa_merge and the part
// buffers run unchanged. Class B: the FP16 products, the q rounding, the log2 domain and the step order change the
// bits. The tree verify (mode == 2) and the other KV formats take the shipped path (the caller's branch).

__device__ __forceinline__ uint32_t ink_attmma_f2u(float a, float b) {   // two floats as an FP16 pair (Maya f2_to_u32)
    const __half2 h2 = __float22half2_rn(make_float2(a, b));
    return (uint32_t)__half_as_ushort(__low2half(h2)) | ((uint32_t)__half_as_ushort(__high2half(h2)) << 16);
}

__device__ __forceinline__ void ink_attmma_mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)c; (void)a; (void)b0; (void)b1; __trap();   // the box is sm_89; below sm_80 the lever does not act
#endif
}

// The cache row of a key: the index of ink_kv_load4 (slot stride, ring, card or mapped host part). The read row is
// clamped to the newest row so a masked key stays in bounds (its logits are masked in the caller).
__device__ __forceinline__ size_t ink_attmma_row(const InkKvVisitDesc& kv, int sl, int kh, int kp, int qp, bool& host) {
    int p = kp;
    if (kv.is_swa) {
        p = kp % kv.cap_pos;
    } else {
        if (p > qp) p = qp;
        if (p >= kv.cap_pos) p = kv.cap_pos - 1;
        if (p < 0) p = 0;
    }
    host = (!kv.is_swa && kv.host_cap > 0 && p >= kv.dev_cap);
    const int stride = host ? kv.host_cap : (kv.host_cap > 0 ? kv.dev_cap : kv.cap_pos);
    const int pos_l = host ? (p - kv.dev_cap) : p;
    return ((size_t)sl * stride + pos_l) * kInkKVHeads + kh;
}

__global__ void __launch_bounds__(128) k_ink_attmma_splitk(
    const float* __restrict__ q,          // [M, 24, 128]
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    const float* __restrict__ sinks,      // [M, 24]
    InkKvVisitDesc kv,
    const int32_t* __restrict__ slots,    // [M] (null -> slot0)
    int slot0,
    const int32_t* __restrict__ q_pos,    // [M]
    float* __restrict__ part_m,           // [M, 24, n_splits]
    float* __restrict__ part_l,           // [M, 24, n_splits]
    float* __restrict__ part_o,           // [M, 24, n_splits, 128]
    int M,
    int n_splits) {
    const int kh = blockIdx.x;  // 0..7
    const int sp = blockIdx.y;  // 0..n_splits-1
    const int m  = blockIdx.z;  // 0..M-1
    if (kh >= kInkKVHeads || sp >= n_splits || m >= M) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;  // 0..3
    const int lane = tid & 31;
    const int gr   = lane >> 2;  // the lane's K row pair, V dim group and B column (a Q head of this KV head when gr < 3)
    const int tq   = lane & 3;   // the lane's C columns: the heads qa = 2 tq and qb = 2 tq + 1
    const int qa = 2 * tq, qb = qa + 1;
    const bool q_ok = gr < 3, a_ok = qa < 3, b_ok = qb < 3;
    const int sl = slots ? slots[m] : slot0;
    const int qp = q_pos[m];
    const float scale = 0.08838834764831845f;
    const float NINF = __uint_as_float(0xff800000u);

    const int h0 = 3 * kh;
    // the q fragment: head h0 + gr, the dims 16 kk + 4 tq .. + 3 as FP16 (Maya's q16; here rounded from the FP32 q)
    uint32_t qf[8][2];
    {
        const float* qr = q + ((size_t)m * kInkHeads + h0 + (q_ok ? gr : 0)) * kInkHeadDim;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const float2 w0 = *(const float2*)(qr + 16 * kk + 4 * tq);
            const float2 w1 = *(const float2*)(qr + 16 * kk + 4 * tq + 2);
            qf[kk][0] = q_ok ? ink_attmma_f2u(w0.x, w0.y) : 0u;
            qf[kk][1] = q_ok ? ink_attmma_f2u(w1.x, w1.y) : 0u;
        }
    }
    const float* rt_a = rel_table + ((size_t)m * kInkHeads + h0 + qa) * (kInkRelExtent + 1);   // read only when a_ok
    const float* rt_b = rel_table + ((size_t)m * kInkHeads + h0 + qb) * (kInkRelExtent + 1);   // read only when b_ok

    // the warp's steps of 16 keys from the split's start (the shipped split range [s_beg, s_end))
    const int k_start = kv.is_swa ? max(0, qp - kInkSwaWin + 1) : 0;
    const int k_end   = qp + 1;
    const int k_len   = max(0, k_end - k_start);
    const int per_sp  = (k_len + n_splits - 1) / n_splits;
    const int s_beg   = k_start + sp * per_sp;
    const int s_end   = min(k_end, s_beg + per_sp);
    const int n_steps = max(0, (s_end - s_beg + 15) >> 4);
    const int per_w   = (n_steps + 3) / 4;
    const int st0 = min(n_steps, warp * per_w), st1 = min(n_steps, st0 + per_w);

    __shared__ float sm_o[4][3][kInkHeadDim];   // the warps' scaled outputs, by head
    __shared__ float sm_ml[4][3][2];            // the warps' (log2 max, sum) per head

    // the online softmax of the lane's two heads, in the log2 domain (the sink comes below, into split 0)
    float ma = NINF, mb = NINF, la = 0.0f, lb = 0.0f;
    float o[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;

    for (int st = st0; st < st1; ++st) {
        const int kt = s_beg + 16 * st;
        // Q K^T: the keys gr and gr + 8 of the step (A = the K rows as they lie in the cache, Maya's dim order)
        float sa[4] = {0.0f, 0.0f, 0.0f, 0.0f}, sb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            bool hk0, hk1;
            const size_t r0 = ink_attmma_row(kv, sl, kh, kt + gr, qp, hk0);
            const size_t r1 = ink_attmma_row(kv, sl, kh, kt + gr + 8, qp, hk1);
            const __half* p0 = (hk0 ? kv.h_k_f16 : kv.k_f16) + r0 * kInkHeadDim + 4 * tq;
            const __half* p1 = (hk1 ? kv.h_k_f16 : kv.k_f16) + r1 * kInkHeadDim + 4 * tq;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const uint2 w0 = *(const uint2*)(p0 + kk * 16);
                const uint2 w1 = *(const uint2*)(p1 + kk * 16);
                uint32_t ka[4];
                ka[0] = w0.x; ka[2] = w0.y;
                ka[1] = w1.x; ka[3] = w1.y;
                ink_attmma_mma16816((kk & 1) ? sb : sa, ka, qf[kk][0], qf[kk][1]);
            }
        }
        // the logits: scale, the rel bias of the head, the mask (the shipped dist clamp; col 1024 is 0)
        const int k0 = kt + gr, k1 = k0 + 8;
        const bool v0k = k0 < s_end && (kv.is_swa || k0 < kv.cap_pos);
        const bool v1k = k1 < s_end && (kv.is_swa || k1 < kv.cap_pos);
        float c0 = (sa[0] + sb[0]) * scale, c1 = (sa[1] + sb[1]) * scale;
        float c2 = (sa[2] + sb[2]) * scale, c3 = (sa[3] + sb[3]) * scale;
        c0 = (a_ok && v0k) ? c0 + rt_a[min(max(qp - k0, 0), kInkRelExtent)] : NINF;
        c1 = (b_ok && v0k) ? c1 + rt_b[min(max(qp - k0, 0), kInkRelExtent)] : NINF;
        c2 = (a_ok && v1k) ? c2 + rt_a[min(max(qp - k1, 0), kInkRelExtent)] : NINF;
        c3 = (b_ok && v1k) ? c3 + rt_b[min(max(qp - k1, 0), kInkRelExtent)] : NINF;
        // the step's max per head (over the warp's 16 keys), a rescale only on a new maximum
        float mxa = fmaxf(c0, c2), mxb = fmaxf(c1, c3);
#pragma unroll
        for (int sh = 4; sh < 32; sh <<= 1) {
            mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, sh));
            mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, sh));
        }
        if (__ballot_sync(0xffffffffu, mxa > ma || mxb > mb)) {
            const float mna = fmaxf(ma, mxa), mnb = fmaxf(mb, mxb);
            const float ca = (ma == NINF) ? 1.0f : exp2f(ma - mna);
            const float cb = (mb == NINF) ? 1.0f : exp2f(mb - mnb);
            ma = mna; mb = mnb;
            la *= ca; lb *= cb;
#pragma unroll
            for (int j = 0; j < 8; ++j) { o[j][0] *= ca; o[j][1] *= cb; o[j][2] *= ca; o[j][3] *= cb; }
        }
        const float ua = (ma == NINF) ? 0.0f : ma, ub = (mb == NINF) ? 0.0f : mb;
        const float p0 = exp2f(c0 - ua), p1 = exp2f(c1 - ub), p2 = exp2f(c2 - ua), p3 = exp2f(c3 - ub);
        la += p0 + p2;
        lb += p1 + p3;
        // P (FP16) to the lanes of its fragment: head gr's P of the keys 2 tq, 2 tq + 1 and 2 tq + 8, 2 tq + 9
        const uint32_t plo = ink_attmma_f2u(p0, p1), phi = ink_attmma_f2u(p2, p3);
        const int src = tq * 8 + (gr >> 1);
        const uint32_t psel = (gr & 1) ? 0x7632u : 0x5410u;
        const uint32_t alo = __shfl_sync(0xffffffffu, plo, src), blo = __shfl_sync(0xffffffffu, plo, src + 4);
        const uint32_t ahi = __shfl_sync(0xffffffffu, phi, src), bhi = __shfl_sync(0xffffffffu, phi, src + 4);
        const uint32_t pb0 = q_ok ? __byte_perm(alo, blo, psel) : 0u;
        const uint32_t pb1 = q_ok ? __byte_perm(ahi, bhi, psel) : 0u;
        // P V: the dims 16 gr .. + 15 of the keys 2 tq, 2 tq + 1, 2 tq + 8, 2 tq + 9
        {
            bool hv0, hv1, hv8, hv9;
            const size_t r0 = ink_attmma_row(kv, sl, kh, kt + 2 * tq, qp, hv0);
            const size_t r1 = ink_attmma_row(kv, sl, kh, kt + 2 * tq + 1, qp, hv1);
            const size_t r8 = ink_attmma_row(kv, sl, kh, kt + 2 * tq + 8, qp, hv8);
            const size_t r9 = ink_attmma_row(kv, sl, kh, kt + 2 * tq + 9, qp, hv9);
            const __half* w0 = (hv0 ? kv.h_v_f16 : kv.v_f16) + r0 * kInkHeadDim + 16 * gr;
            const __half* w1 = (hv1 ? kv.h_v_f16 : kv.v_f16) + r1 * kInkHeadDim + 16 * gr;
            const __half* w8 = (hv8 ? kv.h_v_f16 : kv.v_f16) + r8 * kInkHeadDim + 16 * gr;
            const __half* w9 = (hv9 ? kv.h_v_f16 : kv.v_f16) + r9 * kInkHeadDim + 16 * gr;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint4 t0 = *(const uint4*)(w0 + 8 * i), t1 = *(const uint4*)(w1 + 8 * i);
                const uint4 t8 = *(const uint4*)(w8 + 8 * i), t9 = *(const uint4*)(w9 + 8 * i);
                const uint32_t x0[4] = {t0.x, t0.y, t0.z, t0.w}, x1[4] = {t1.x, t1.y, t1.z, t1.w};
                const uint32_t x8[4] = {t8.x, t8.y, t8.z, t8.w}, x9[4] = {t9.x, t9.y, t9.z, t9.w};
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const uint32_t a[4] = {__byte_perm(x0[jj], x1[jj], 0x5410u), __byte_perm(x0[jj], x1[jj], 0x7632u),
                                           __byte_perm(x8[jj], x9[jj], 0x5410u), __byte_perm(x8[jj], x9[jj], 0x7632u)};
                    ink_attmma_mma16816(o[4 * i + jj], a, pb0, pb1);
                }
            }
        }
    }

    // the warp's heads merged over its 8 lanes (the state of head qa lives in the lanes tq = qa / 2), then the
    // block's 4 warps into the shipped part_m / part_l / part_o; the sink into split 0, as shipped
    float mxa_w = ma, mxb_w = mb;
#pragma unroll
    for (int sh = 4; sh < 32; sh <<= 1) {
        mxa_w = fmaxf(mxa_w, __shfl_xor_sync(0xffffffffu, mxa_w, sh));
        mxb_w = fmaxf(mxb_w, __shfl_xor_sync(0xffffffffu, mxb_w, sh));
    }
    const float ca = (ma > NINF) ? exp2f(ma - mxa_w) : 0.0f;
    const float cb = (mb > NINF) ? exp2f(mb - mxb_w) : 0.0f;
    float la_w = la * ca, lb_w = lb * cb;
#pragma unroll
    for (int sh = 4; sh < 32; sh <<= 1) {
        la_w += __shfl_xor_sync(0xffffffffu, la_w, sh);
        lb_w += __shfl_xor_sync(0xffffffffu, lb_w, sh);
    }
    if (a_ok && gr == 0) { sm_ml[warp][qa][0] = mxa_w; sm_ml[warp][qa][1] = la_w; }
    if (b_ok && gr == 0) { sm_ml[warp][qb][0] = mxb_w; sm_ml[warp][qb][1] = lb_w; }
    if (a_ok) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sm_o[warp][qa][16 * gr + 2 * j]     = o[j][0] * ca;
            sm_o[warp][qa][16 * gr + 2 * j + 1] = o[j][2] * ca;
        }
    }
    if (b_ok) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sm_o[warp][qb][16 * gr + 2 * j]     = o[j][1] * cb;
            sm_o[warp][qb][16 * gr + 2 * j + 1] = o[j][3] * cb;
        }
    }
    __syncthreads();
    const int d = tid;   // one dim a thread
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        float mg = NINF;
#pragma unroll
        for (int w = 0; w < 4; ++w) if (sm_ml[w][r][1] > 0.0f) mg = fmaxf(mg, sm_ml[w][r][0]);
        float lt = 0.0f, acc = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_ml[w][r][1] > 0.0f) {
                const float e = exp2f(sm_ml[w][r][0] - mg);
                lt += sm_ml[w][r][1] * e;
                acc += sm_o[w][r][d] * e;
            }
        }
        if (sp == 0) {   // split 0 folds the per-query sink, as shipped (m in log2, l in the natural units)
            const float sk2 = sinks[(size_t)m * kInkHeads + h0 + r] * 1.4426950408889634f;
            const float mg0 = mg;
            mg = fmaxf(mg, sk2);
            const float sc = (mg0 > NINF) ? exp2f(mg0 - mg) : 0.0f;
            lt = lt * sc + exp2f(sk2 - mg);
            acc *= sc;
        }
        const size_t idx = ((size_t)m * kInkHeads + h0 + r) * n_splits + sp;
        if (d == 0) { part_m[idx] = mg * 0.6931471805599453f; part_l[idx] = lt; }
        part_o[idx * kInkHeadDim + d] = acc;
    }
}

// ==== ink/r1v (INK_R1V=1; class A; lane CTX): split-K tree verify with 4 nodes a block (one load of a shared committed key) =====
// Grid (8 KV heads, n_splits, ceil(M / 4)), 128 threads. For node m = 4 z + g: the parent's sl, qp, k_start, k_end, per_sp, s_beg,
// s_end; warp w attends kp = s_beg + w + 4 j in increasing j (the parent loop, ink_attn.cuh k_ink_flash_gqa_splitk). The score and
// update are the parent attend3 text. part_* get the parent values at the parent index; the parent merge kernel reads them.
__global__ void __launch_bounds__(128) k_ink_flash_gqa_splitk_g4(
    const float* __restrict__ q,          // [M, 24, 128]
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    const float* __restrict__ sinks,      // [M, 24]
    InkKvVisitDesc kv,
    const int32_t* __restrict__ slots,    // [M] (null -> slot0)
    int slot0,
    const int32_t* __restrict__ q_pos,    // [M]
    const float* __restrict__ tree_k,     // [M, 8, 128] optional
    const float* __restrict__ tree_v,     // [M, 8, 128] optional
    const uint8_t* __restrict__ tree_anc, // [M, 16]
    const uint8_t* __restrict__ tree_dep, // [M]
    int tree_p0,
    float* __restrict__ part_m,           // [M, 24, n_splits]
    float* __restrict__ part_l,           // [M, 24, n_splits]
    float* __restrict__ part_o,           // [M, 24, n_splits, 128]
    int M,
    int n_splits) {
    constexpr int G = 4;
    const int kh = blockIdx.x;
    const int sp = blockIdx.y;
    const int mg0 = blockIdx.z * G;
    if (kh >= kInkKVHeads || sp >= n_splits || mg0 >= M) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float scale = 0.08838834764831845f;
    const int h0 = 3 * kh;
    int sl[G], qp[G], tp0[G], s_beg[G], s_end[G];   // ink/msf: per-group root position
    float4 qv0[G], qv1[G], qv2[G];
    float mw[G][3], lw[G][3], a[G][3][4];
    int jn = 0;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int m = mg0 + g;
        const int mm = (m < M) ? m : mg0;   // an idle node slot copies node mg0 and attends nothing
        sl[g] = slots ? slots[mm] : slot0;
        qp[g] = q_pos[mm];
        tp0[g] = (tree_k && tree_dep) ? (qp[g] - (int)tree_dep[mm]) : (tree_k ? q_pos[0] : tree_p0);
        qv0[g] = *(const float4*)(q + ((size_t)mm * kInkHeads + h0 + 0) * kInkHeadDim + lane * 4);
        qv1[g] = *(const float4*)(q + ((size_t)mm * kInkHeads + h0 + 1) * kInkHeadDim + lane * 4);
        qv2[g] = *(const float4*)(q + ((size_t)mm * kInkHeads + h0 + 2) * kInkHeadDim + lane * 4);
        const int k_start = kv.is_swa ? max(0, qp[g] - kInkSwaWin + 1) : 0;
        const int k_end   = qp[g] + 1;
        const int k_len   = max(0, k_end - k_start);
        const int per_sp  = (k_len + n_splits - 1) / n_splits;
        s_beg[g] = k_start + sp * per_sp;
        s_end[g] = (m < M) ? min(k_end, s_beg[g] + per_sp) : s_beg[g];
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            mw[g][r] = (sp == 0 && warp == 0) ? sinks[(size_t)mm * kInkHeads + h0 + r] : -1e30f;
            lw[g][r] = (sp == 0 && warp == 0) ? 1.0f : 0.0f;
            a[g][r][0] = 0.0f; a[g][r][1] = 0.0f; a[g][r][2] = 0.0f; a[g][r][3] = 0.0f;
        }
        const int cnt = s_end[g] - s_beg[g] - warp;
        if (cnt > 0) jn = max(jn, (cnt + 3) / 4);
    }

    for (int j = 0; j < jn; ++j) {
        int c_kp = -1, c_sl = -1;   // the committed key in the registers (position, slot)
        float4 c_k4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), c_v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const int kp = s_beg[g] + warp + 4 * j;   // the parent's key of node g, warp, step j (warp-uniform)
            if (kp >= s_end[g]) continue;
            float4 kv4, vv4;
            if (tree_k && kp >= tp0[g]) {   // ink/msf
                const int anc_node = (int)tree_anc[(mg0 + g) * kInkMaxTreeDepth + (kp - tp0[g])];
                const size_t tbase = ((size_t)anc_node * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
                kv4 = *(const float4*)(tree_k + tbase);
                vv4 = *(const float4*)(tree_v + tbase);
            } else {
                if (!kv.is_swa && (kp < 0 || kp >= kv.cap_pos)) continue;
                const int p_idx = kv.is_swa ? (kp % kv.cap_pos) : kp;
                if (kp == c_kp && sl[g] == c_sl) {
                    kv4 = c_k4; vv4 = c_v4;
                } else {
                    ink_kv_load4(kv, sl[g], p_idx, kh, lane, kv4, vv4);
                    c_kp = kp; c_sl = sl[g]; c_k4 = kv4; c_v4 = vv4;
                }
            }
            // the parent attend3 (k_ink_flash_gqa_splitk), for node g
            const float* rt0 = rel_table + ((size_t)(mg0 + g) * kInkHeads + h0 + 0) * (kInkRelExtent + 1);
            const float* rt1 = rel_table + ((size_t)(mg0 + g) * kInkHeads + h0 + 1) * (kInkRelExtent + 1);
            const float* rt2 = rel_table + ((size_t)(mg0 + g) * kInkHeads + h0 + 2) * (kInkRelExtent + 1);
            const int dist = min(max(qp[g] - kp, 0), kInkRelExtent);
            float d0 = warp_sum(qv0[g].x * kv4.x + qv0[g].y * kv4.y + qv0[g].z * kv4.z + qv0[g].w * kv4.w) * scale + rt0[dist];
            float d1 = warp_sum(qv1[g].x * kv4.x + qv1[g].y * kv4.y + qv1[g].z * kv4.z + qv1[g].w * kv4.w) * scale + rt1[dist];
            float d2 = warp_sum(qv2[g].x * kv4.x + qv2[g].y * kv4.y + qv2[g].z * kv4.z + qv2[g].w * kv4.w) * scale + rt2[dist];
            const float sc[3] = {d0, d1, d2};
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const float mn = fmaxf(mw[g][r], sc[r]);
                const float al = __expf(mw[g][r] - mn);
                const float p  = __expf(sc[r] - mn);
                lw[g][r] = lw[g][r] * al + p;
                a[g][r][0] = a[g][r][0] * al + p * vv4.x;
                a[g][r][1] = a[g][r][1] * al + p * vv4.y;
                a[g][r][2] = a[g][r][2] * al + p * vv4.z;
                a[g][r][3] = a[g][r][3] * al + p * vv4.w;
                mw[g][r] = mn;
            }
        }
    }

    // the parent 4-warp merge, a node at a time (every thread passes each __syncthreads)
    __shared__ float sm_m[4], sm_l[4], sm_a[4][kInkHeadDim];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int m = mg0 + g;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (lane == 0) { sm_m[warp] = mw[g][r]; sm_l[warp] = lw[g][r]; }
            sm_a[warp][lane * 4 + 0] = a[g][r][0];
            sm_a[warp][lane * 4 + 1] = a[g][r][1];
            sm_a[warp][lane * 4 + 2] = a[g][r][2];
            sm_a[warp][lane * 4 + 3] = a[g][r][3];
            __syncthreads();
            if (warp == 0 && m < M) {
                float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
                float w0 = sm_l[0] > 0.0f ? __expf(sm_m[0] - mg) : 0.0f;
                float w1 = sm_l[1] > 0.0f ? __expf(sm_m[1] - mg) : 0.0f;
                float w2 = sm_l[2] > 0.0f ? __expf(sm_m[2] - mg) : 0.0f;
                float w3 = sm_l[3] > 0.0f ? __expf(sm_m[3] - mg) : 0.0f;
                const float lt = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
                const size_t idx_sp = ((size_t)m * kInkHeads + h0 + r) * n_splits + sp;
                if (lane == 0) { part_m[idx_sp] = mg; part_l[idx_sp] = lt; }
                *(float4*)(part_o + idx_sp * kInkHeadDim + lane * 4) = make_float4(
                    sm_a[0][lane * 4 + 0] * w0 + sm_a[1][lane * 4 + 0] * w1 + sm_a[2][lane * 4 + 0] * w2 + sm_a[3][lane * 4 + 0] * w3,
                    sm_a[0][lane * 4 + 1] * w0 + sm_a[1][lane * 4 + 1] * w1 + sm_a[2][lane * 4 + 1] * w2 + sm_a[3][lane * 4 + 1] * w3,
                    sm_a[0][lane * 4 + 2] * w0 + sm_a[1][lane * 4 + 2] * w1 + sm_a[2][lane * 4 + 2] * w2 + sm_a[3][lane * 4 + 2] * w3,
                    sm_a[0][lane * 4 + 3] * w0 + sm_a[1][lane * 4 + 3] * w1 + sm_a[2][lane * 4 + 3] * w2 + sm_a[3][lane * 4 + 3] * w3);
            }
            __syncthreads();
        }
    }
}

// ==== ink/attsh (exact-reordered): 8-warp tree-shared Split-K Flash-GQA (one committed KV read for up to 8 nodes) ====
// Grid: (8 KV heads, n_splits, ceil(M / 8)), Block: 256 threads (8 warps; warp w owns node m = 8*blockIdx.z + w).
// All 8 warps cooperatively stage T=8 committed KV rows in shared memory (8 KiB) once per tile -> 8x less KV DRAM traffic.
__global__ void __launch_bounds__(256) k_ink_flash_gqa_splitk_sh8(
    const float* __restrict__ q,          // [M, 24, 128]
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    const float* __restrict__ sinks,      // [M, 24]
    InkKvVisitDesc kv,
    int slot0,
    const int32_t* __restrict__ q_pos,    // [M]
    const float* __restrict__ tree_k,     // [M, 8, 128]
    const float* __restrict__ tree_v,     // [M, 8, 128]
    const uint8_t* __restrict__ tree_anc, // [M, 16]
    int tree_p0,
    float* __restrict__ part_m,           // [M, 24, n_splits]
    float* __restrict__ part_l,           // [M, 24, n_splits]
    float* __restrict__ part_o,           // [M, 24, n_splits, 128]
    int M,
    int n_splits) {
    const int kh = blockIdx.x;
    const int sp = blockIdx.y;
    const int m0 = blockIdx.z * 8;
    if (kh >= kInkKVHeads || sp >= n_splits || m0 >= M) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31 -> dims 4*lane .. 4*lane+3
    const int m    = m0 + warp;
    const bool active = (m < M);
    const int h0   = 3 * kh;
    const float scale = 0.08838834764831845f;

    const int tp0 = tree_k ? q_pos[0] : tree_p0;
    const int g_end = min(M, m0 + 8);
    int min_qp = q_pos[m0];
    for (int i = m0 + 1; i < g_end; ++i) {
        const int qi = q_pos[i];
        if (qi < min_qp) min_qp = qi;
    }
    const int qp = active ? q_pos[m] : min_qp;
    const int k_start_all = kv.is_swa ? max(0, min_qp - kInkSwaWin + 1) : 0;
    const int k_start_m   = kv.is_swa ? max(0, qp - kInkSwaWin + 1) : 0;
    const int c_len  = max(0, tp0 - k_start_all);
    const int per_sp = (c_len + n_splits - 1) / n_splits;
    const int s_beg  = k_start_all + sp * per_sp;
    const int s_end  = min(tp0, s_beg + per_sp);

    float4 qv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 qv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 qv2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float* rt0 = nullptr;
    const float* rt1 = nullptr;
    const float* rt2 = nullptr;
    if (active) {
        qv0 = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 0) * kInkHeadDim + lane * 4);
        qv1 = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 1) * kInkHeadDim + lane * 4);
        qv2 = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 2) * kInkHeadDim + lane * 4);
        rt0 = rel_table + ((size_t)m * kInkHeads + h0 + 0) * (kInkRelExtent + 1);
        rt1 = rel_table + ((size_t)m * kInkHeads + h0 + 1) * (kInkRelExtent + 1);
        rt2 = rel_table + ((size_t)m * kInkHeads + h0 + 2) * (kInkRelExtent + 1);
    }

    float mw[3] = {
        (active && sp == 0) ? sinks[(size_t)m * kInkHeads + h0 + 0] : -1e30f,
        (active && sp == 0) ? sinks[(size_t)m * kInkHeads + h0 + 1] : -1e30f,
        (active && sp == 0) ? sinks[(size_t)m * kInkHeads + h0 + 2] : -1e30f
    };
    float lw[3] = {
        (active && sp == 0) ? 1.0f : 0.0f,
        (active && sp == 0) ? 1.0f : 0.0f,
        (active && sp == 0) ? 1.0f : 0.0f
    };
    float a[3][4] = {};

    auto attend3 = [&](float4 kv4, float4 vv4, int k_pos) {
        const int dist = min(max(qp - k_pos, 0), kInkRelExtent);
        float d0 = warp_sum(qv0.x * kv4.x + qv0.y * kv4.y + qv0.z * kv4.z + qv0.w * kv4.w) * scale + rt0[dist];
        float d1 = warp_sum(qv1.x * kv4.x + qv1.y * kv4.y + qv1.z * kv4.z + qv1.w * kv4.w) * scale + rt1[dist];
        float d2 = warp_sum(qv2.x * kv4.x + qv2.y * kv4.y + qv2.z * kv4.z + qv2.w * kv4.w) * scale + rt2[dist];
        const float sc[3] = {d0, d1, d2};
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float mn = fmaxf(mw[r], sc[r]);
            const float al = __expf(mw[r] - mn);
            const float p  = __expf(sc[r] - mn);
            lw[r] = lw[r] * al + p;
            a[r][0] = a[r][0] * al + p * vv4.x;
            a[r][1] = a[r][1] * al + p * vv4.y;
            a[r][2] = a[r][2] * al + p * vv4.z;
            a[r][3] = a[r][3] * al + p * vv4.w;
            mw[r] = mn;
        }
    };

    __shared__ float4 sm_k[8][32];
    __shared__ float4 sm_v[8][32];
    __shared__ uint8_t sm_ok[8];

    for (int t0 = s_beg; t0 < s_end; t0 += 8) {
        const int kp_l = t0 + warp;
        const bool ok_l = (kp_l < s_end) && (kv.is_swa || (kp_l >= 0 && kp_l < kv.cap_pos));
        if (lane == 0) sm_ok[warp] = ok_l ? 1 : 0;
        if (ok_l) {
            const int p_idx = kv.is_swa ? (kp_l % kv.cap_pos) : kp_l;
            float4 kv4, vv4;
            ink_kv_load4(kv, slot0, p_idx, kh, lane, kv4, vv4);
            sm_k[warp][lane] = kv4;
            sm_v[warp][lane] = vv4;
        }
        __syncthreads();
        if (active) {
            const int n_tile = min(8, s_end - t0);
            for (int j = 0; j < n_tile; ++j) {
                const int kp = t0 + j;
                if (sm_ok[j] && kp >= k_start_m && kp <= qp) {
                    attend3(sm_k[j][lane], sm_v[j][lane], kp);
                }
            }
        }
        __syncthreads();
    }

    if (active && sp == n_splits - 1 && tree_k) {
        for (int kp = max(tp0, k_start_m); kp <= qp; ++kp) {
            const int anc_node = (int)tree_anc[m * kInkMaxTreeDepth + (kp - tp0)];
            const size_t tbase = ((size_t)anc_node * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
            attend3(*(const float4*)(tree_k + tbase), *(const float4*)(tree_v + tbase), kp);
        }
    }

    if (active) {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const size_t idx_sp = ((size_t)m * kInkHeads + h0 + r) * n_splits + sp;
            if (lane == 0) { part_m[idx_sp] = mw[r]; part_l[idx_sp] = lw[r]; }
            *(float4*)(part_o + idx_sp * kInkHeadDim + lane * 4) = make_float4(a[r][0], a[r][1], a[r][2], a[r][3]);
        }
    }
}

// Merge n_splits (8..32) + fused * sigmoid(gate_attn)! Grid: (24 heads, M), Block: 128 (1 dim/thread!)
__global__ void __launch_bounds__(128) k_ink_flash_gqa_merge(
    const float* __restrict__ part_m,     // [M, 24, n_splits]
    const float* __restrict__ part_l,     // [M, 24, n_splits]
    const float* __restrict__ part_o,     // [M, 24, n_splits, 128]
    const float* __restrict__ gate_attn,  // [M, 24, 128]
    float* __restrict__ out,              // [M, 24, 128]
    int M,
    int n_splits = kInkAttnSplits) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;  // 0..127
    if (h >= kInkHeads || m >= M) return;

    const size_t base_sp = ((size_t)m * kInkHeads + h) * n_splits;
    float mg = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        if (part_l[base_sp + s] > 0.0f) mg = fmaxf(mg, part_m[base_sp + s]);
    }
    float lt = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = part_l[base_sp + s];
        if (ls > 0.0f) {
            const float w = __expf(part_m[base_sp + s] - mg);
            lt += ls * w;
            acc = fmaf(part_o[(base_sp + s) * kInkHeadDim + d], w, acc);
        }
    }
    float val = acc / lt;
    const size_t obase = ((size_t)m * kInkHeads + h) * kInkHeadDim + d;
    if (gate_attn) {
        val *= 1.0f / (1.0f + __expf(-gate_attn[obase]));
    }
    out[obase] = val;
}

// Prefill / Large-M Flash-GQA with 3-Head GQA KV Sharing (reads K and V ONCE for all 3 Q heads -> 3x faster prefill!)
// Grid: (8 KV heads, M tokens), Block: 128 threads (4 warps)
__global__ void __launch_bounds__(128) k_ink_flash_gqa_gqa3(
    const float* __restrict__ q,          // [M, 24, 128]
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    const float* __restrict__ sinks,      // [M, 24]
    const float* __restrict__ gate_attn,  // [M, 24, 128]
    InkKvVisitDesc kv,
    const int32_t* __restrict__ slots,    // [M]
    int slot0,
    const int32_t* __restrict__ q_pos,    // [M]
    float* __restrict__ out,              // [M, 24, 128]
    int M) {
    const int kh = blockIdx.x;  // 0..7
    const int m  = blockIdx.y;  // 0..M-1
    if (kh >= kInkKVHeads || m >= M) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sl   = slots ? slots[m] : slot0;
    const int qp   = q_pos[m];
    const float scale = 0.08838834764831845f;

    const int h0 = 3 * kh;
    const float4 qv0 = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 0) * kInkHeadDim + lane * 4);
    const float4 qv1 = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 1) * kInkHeadDim + lane * 4);
    const float4 qv2 = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 2) * kInkHeadDim + lane * 4);
    const float* rt0 = rel_table + ((size_t)m * kInkHeads + h0 + 0) * (kInkRelExtent + 1);
    const float* rt1 = rel_table + ((size_t)m * kInkHeads + h0 + 1) * (kInkRelExtent + 1);
    const float* rt2 = rel_table + ((size_t)m * kInkHeads + h0 + 2) * (kInkRelExtent + 1);

    const int k_start = kv.is_swa ? max(0, qp - kInkSwaWin + 1) : 0;
    const int k_end   = qp + 1;

    float mw[3] = {
        (warp == 0) ? sinks[(size_t)m * kInkHeads + h0 + 0] : -1e30f,
        (warp == 0) ? sinks[(size_t)m * kInkHeads + h0 + 1] : -1e30f,
        (warp == 0) ? sinks[(size_t)m * kInkHeads + h0 + 2] : -1e30f
    };
    float lw[3] = { (warp == 0) ? 1.0f : 0.0f, (warp == 0) ? 1.0f : 0.0f, (warp == 0) ? 1.0f : 0.0f };
    float a[3][4] = {};

    const int k_end_safe = kv.is_swa ? k_end : min(k_end, kv.cap_pos);
    for (int kp = k_start + warp; kp < k_end_safe; kp += 4) {
        const int p_idx = kv.is_swa ? (kp % kv.cap_pos) : kp;
        float4 kv4, vv4;
        ink_kv_load4(kv, sl, p_idx, kh, lane, kv4, vv4);
        const int dist = min(max(qp - kp, 0), kInkRelExtent);
        const float sc[3] = {
            warp_sum(qv0.x * kv4.x + qv0.y * kv4.y + qv0.z * kv4.z + qv0.w * kv4.w) * scale + rt0[dist],
            warp_sum(qv1.x * kv4.x + qv1.y * kv4.y + qv1.z * kv4.z + qv1.w * kv4.w) * scale + rt1[dist],
            warp_sum(qv2.x * kv4.x + qv2.y * kv4.y + qv2.z * kv4.z + qv2.w * kv4.w) * scale + rt2[dist]
        };
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float mn = fmaxf(mw[r], sc[r]);
            const float al = __expf(mw[r] - mn);
            const float p  = __expf(sc[r] - mn);
            lw[r] = lw[r] * al + p;
            a[r][0] = a[r][0] * al + p * vv4.x;
            a[r][1] = a[r][1] * al + p * vv4.y;
            a[r][2] = a[r][2] * al + p * vv4.z;
            a[r][3] = a[r][3] * al + p * vv4.w;
            mw[r] = mn;
        }
    }

    __shared__ float sm_m[4], sm_l[4], sm_a[4][kInkHeadDim];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (lane == 0) { sm_m[warp] = mw[r]; sm_l[warp] = lw[r]; }
        sm_a[warp][lane * 4 + 0] = a[r][0]; sm_a[warp][lane * 4 + 1] = a[r][1];
        sm_a[warp][lane * 4 + 2] = a[r][2]; sm_a[warp][lane * 4 + 3] = a[r][3];
        __syncthreads();
        if (warp == 0) {
            float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
            float w0 = sm_l[0] > 0.0f ? __expf(sm_m[0] - mg) : 0.0f;
            float w1 = sm_l[1] > 0.0f ? __expf(sm_m[1] - mg) : 0.0f;
            float w2 = sm_l[2] > 0.0f ? __expf(sm_m[2] - mg) : 0.0f;
            float w3 = sm_l[3] > 0.0f ? __expf(sm_m[3] - mg) : 0.0f;
            const float inv = 1.0f / (sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3);
            const size_t ob = ((size_t)m * kInkHeads + h0 + r) * kInkHeadDim + lane * 4;
            float o0 = (sm_a[0][lane * 4 + 0] * w0 + sm_a[1][lane * 4 + 0] * w1 + sm_a[2][lane * 4 + 0] * w2 + sm_a[3][lane * 4 + 0] * w3) * inv;
            float o1 = (sm_a[0][lane * 4 + 1] * w0 + sm_a[1][lane * 4 + 1] * w1 + sm_a[2][lane * 4 + 1] * w2 + sm_a[3][lane * 4 + 1] * w3) * inv;
            float o2 = (sm_a[0][lane * 4 + 2] * w0 + sm_a[1][lane * 4 + 2] * w1 + sm_a[2][lane * 4 + 2] * w2 + sm_a[3][lane * 4 + 2] * w3) * inv;
            float o3 = (sm_a[0][lane * 4 + 3] * w0 + sm_a[1][lane * 4 + 3] * w1 + sm_a[2][lane * 4 + 3] * w2 + sm_a[3][lane * 4 + 3] * w3) * inv;
            if (gate_attn) {
                const float4 gv = *(const float4*)(gate_attn + ob);
                o0 *= 1.0f / (1.0f + __expf(-gv.x)); o1 *= 1.0f / (1.0f + __expf(-gv.y));
                o2 *= 1.0f / (1.0f + __expf(-gv.z)); o3 *= 1.0f / (1.0f + __expf(-gv.w));
            }
            *(float4*)(out + ob) = make_float4(o0, o1, o2, o3);
        }
        __syncthreads();
    }
}

// ============================================================================
// Tensor Core Prefill Flash-GQA Helpers (cuBLAS BF16 on sm_80+ and FP16 on sm_60..sm_75 -> 6-15x faster prefill!)
// ============================================================================
template <bool USE_FP16>
__device__ __forceinline__ uint16_t pf_cvt_from_f32(float v) {
    if constexpr (USE_FP16) {
        v = fminf(fmaxf(v, -65504.0f), 65504.0f);
        __half h = __float2half_rn(v);
        return *reinterpret_cast<const uint16_t*>(&h);
    } else {
        __nv_bfloat16 b = __float2bfloat16_rn(v);
        return *reinterpret_cast<const uint16_t*>(&b);
    }
}

template <bool USE_FP16 = false>
__global__ void __launch_bounds__(128) k_ink_pf_pack_q(
    const float* __restrict__ q,        // [M, 24, 128]
    void* __restrict__ q_out_v,         // [24, M, 128] BF16 or FP16
    int M) {
    const int h = blockIdx.x;  // 0..23
    const int m = blockIdx.y;  // 0..M-1
    const int d = threadIdx.x; // 0..127
    if (h >= kInkHeads || m >= M) return;
    uint16_t* q_out = reinterpret_cast<uint16_t*>(q_out_v);
    q_out[((size_t)h * M + m) * kInkHeadDim + d] = pf_cvt_from_f32<USE_FP16>(q[((size_t)m * kInkHeads + h) * kInkHeadDim + d]);
}

template <bool USE_FP16 = false>
__global__ void __launch_bounds__(128) k_ink_pf_pack_kv(
    InkKvVisitDesc kv,
    int slot0, int k_start, int K_len,
    void* __restrict__ k_out_v,         // [24, K_len, 128] BF16 or FP16
    void* __restrict__ v_out_v) {       // [24, K_len, 128] BF16 or FP16
    const int kh = blockIdx.x;  // 0..7
    const int ki = blockIdx.y;  // 0..K_len-1
    const int d  = threadIdx.x; // 0..127
    if (kh >= kInkKVHeads || ki >= K_len) return;
    const int kp = k_start + ki;
    const int p_idx = kv.is_swa ? (kp % kv.cap_pos) : min(max(kp, 0), kv.cap_pos - 1);
    const bool use_host = (!kv.is_swa && kv.host_cap > 0 && p_idx >= kv.dev_cap);
    const int stride = use_host ? kv.host_cap : (kv.host_cap > 0 ? kv.dev_cap : kv.cap_pos);
    const int pos_l  = use_host ? (p_idx - kv.dev_cap) : p_idx;
    const size_t hbase = ((size_t)slot0 * stride + pos_l) * kInkKVHeads + kh;
    const size_t base  = hbase * kInkHeadDim + d;
    const __half*  pk16 = use_host ? kv.h_k_f16 : kv.k_f16;
    const __half*  pv16 = use_host ? kv.h_v_f16 : kv.v_f16;
    const uint8_t* pk8  = use_host ? kv.h_k_f8  : kv.k_f8;
    const uint8_t* pv8  = use_host ? kv.h_v_f8  : kv.v_f8;
    const float*   pksc = use_host ? kv.h_k_sc  : kv.k_sc;
    const float*   pvsc = use_host ? kv.h_v_sc  : kv.v_sc;
    uint16_t kb, vb;
    if constexpr (USE_FP16) {
        if (kv.kv_fmt == 0) {
            kb = *reinterpret_cast<const uint16_t*>(&pk16[base]);
            vb = *reinterpret_cast<const uint16_t*>(&pv16[base]);
        } else {
            float kf, vf;
            if (kv.kv_fmt == 1) {
                kf = e4m3_to_f32(pk8[base]) * pksc[hbase];
                vf = e4m3_to_f32(pv8[base]) * pvsc[hbase];
            } else if (kv.kv_fmt == 2) {
                kf = (float)(int8_t)pk8[base] * pksc[hbase];
                vf = (float)(int8_t)pv8[base] * pvsc[hbase];
            } else {
                kf = (float)(int8_t)pk8[base] * pksc[hbase];
                const uint8_t pb = pv8[hbase * (kInkHeadDim / 2) + (d >> 1)];
                const int qv = (int)((d & 1) ? (pb >> 4) : (pb & 0xFu)) - 8;
                vf = (float)qv * pvsc[hbase];
            }
            kb = pf_cvt_from_f32<true>(kf);
            vb = pf_cvt_from_f32<true>(vf);
        }
    } else {
        float kf, vf;
        if (kv.kv_fmt == 0) {
            kf = __half2float(pk16[base]);
            vf = __half2float(pv16[base]);
        } else if (kv.kv_fmt == 1) {
            kf = e4m3_to_f32(pk8[base]) * pksc[hbase];
            vf = e4m3_to_f32(pv8[base]) * pvsc[hbase];
        } else if (kv.kv_fmt == 2) {
            kf = (float)(int8_t)pk8[base] * pksc[hbase];
            vf = (float)(int8_t)pv8[base] * pvsc[hbase];
        } else {
            kf = (float)(int8_t)pk8[base] * pksc[hbase];
            const uint8_t pb = pv8[hbase * (kInkHeadDim / 2) + (d >> 1)];
            const int qv = (int)((d & 1) ? (pb >> 4) : (pb & 0xFu)) - 8;
            vf = (float)qv * pvsc[hbase];
        }
        kb = pf_cvt_from_f32<false>(kf);
        vb = pf_cvt_from_f32<false>(vf);
    }
    uint16_t* k_out = reinterpret_cast<uint16_t*>(k_out_v);
    uint16_t* v_out = reinterpret_cast<uint16_t*>(v_out_v);
    const int h0 = 3 * kh;
    k_out[((size_t)(h0 + 0) * K_len + ki) * kInkHeadDim + d] = kb;
    k_out[((size_t)(h0 + 1) * K_len + ki) * kInkHeadDim + d] = kb;
    k_out[((size_t)(h0 + 2) * K_len + ki) * kInkHeadDim + d] = kb;
    v_out[((size_t)(h0 + 0) * K_len + ki) * kInkHeadDim + d] = vb;
    v_out[((size_t)(h0 + 1) * K_len + ki) * kInkHeadDim + d] = vb;
    v_out[((size_t)(h0 + 2) * K_len + ki) * kInkHeadDim + d] = vb;
}

// 1-Pass Register-Cached RelPos + Causal/SWA Mask + Exact Per-Query Sink Softmax -> BF16/FP16 probs [24, C, K_sub]!
template <bool USE_FP16 = false>
__global__ void __launch_bounds__(256) k_ink_pf_softmax_rel_sink(
    const float* __restrict__ scores,     // [24, C, K_len] F32 (already scaled by 1/sqrt(128))
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    const float* __restrict__ sinks,      // [M, 24]
    void* __restrict__ probs_v,           // [24, C, K_len] BF16 or FP16
    int q0, int C, int k_start, int K_len, int p0, bool is_swa) {
    const int ci = blockIdx.x;  // 0..C-1
    const int h  = blockIdx.y;  // 0..23
    if (ci >= C || h >= kInkHeads) return;
    const int tid = threadIdx.x;
    const int m = q0 + ci;
    const int qp = p0 + m;
    const float* sc_row = scores + ((size_t)h * C + ci) * K_len;
    const float* rt = rel_table + ((size_t)m * kInkHeads + h) * (kInkRelExtent + 1);
    const float sk = sinks[(size_t)m * kInkHeads + h];
    uint16_t* pr_row = reinterpret_cast<uint16_t*>(probs_v) + ((size_t)h * C + ci) * K_len;
    __shared__ float sh[32];

    if (K_len <= 2048) {
        float reg_v[8];
        uint8_t reg_ok[8];
        float mx = (tid == 0) ? sk : -1e30f;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int ki = t * 256 + tid;
            if (ki < K_len) {
                const int kp = k_start + ki;
                const int dist = qp - kp;
                const bool ok = (kp <= qp) && (!is_swa || dist < kInkSwaWin);
                reg_ok[t] = ok ? 1 : 0;
                if (ok) {
                    const float v = sc_row[ki] + rt[min(dist, kInkRelExtent)];
                    reg_v[t] = v;
                    mx = fmaxf(mx, v);
                }
            } else {
                reg_ok[t] = 0;
            }
        }
        mx = warp_max(mx);
        if ((tid & 31) == 0) sh[tid >> 5] = mx;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? sh[tid] : -1e30f;
            v = warp_max(v);
            if (tid == 0) sh[0] = v;
        }
        __syncthreads();
        const float mg = sh[0];
        __syncthreads();

        float lsum = (tid == 0) ? __expf(sk - mg) : 0.0f;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (reg_ok[t]) {
                const float e = __expf(reg_v[t] - mg);
                reg_v[t] = e;
                lsum += e;
            }
        }
        lsum = block_sum(lsum, sh);
        const float inv_l = 1.0f / lsum;

#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int ki = t * 256 + tid;
            if (ki < K_len) {
                pr_row[ki] = pf_cvt_from_f32<USE_FP16>(reg_ok[t] ? (reg_v[t] * inv_l) : 0.0f);
            }
        }
        return;
    }

    // General fallback for K_len > 2048
    float mx = (tid == 0) ? sk : -1e30f;
    for (int ki = tid; ki < K_len; ki += 256) {
        const int kp = k_start + ki;
        const int dist = qp - kp;
        if ((kp <= qp) && (!is_swa || dist < kInkSwaWin)) {
            mx = fmaxf(mx, sc_row[ki] + rt[min(dist, kInkRelExtent)]);
        }
    }
    mx = warp_max(mx);
    if ((tid & 31) == 0) sh[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sh[tid] : -1e30f;
        v = warp_max(v);
        if (tid == 0) sh[0] = v;
    }
    __syncthreads();
    const float mg = sh[0];

    float lsum = (tid == 0) ? __expf(sk - mg) : 0.0f;
    for (int ki = tid; ki < K_len; ki += 256) {
        const int kp = k_start + ki;
        const int dist = qp - kp;
        if ((kp <= qp) && (!is_swa || dist < kInkSwaWin)) {
            lsum += __expf(sc_row[ki] + rt[min(dist, kInkRelExtent)] - mg);
        }
    }
    lsum = block_sum(lsum, sh);
    const float inv_l = 1.0f / lsum;
    for (int ki = tid; ki < K_len; ki += 256) {
        const int kp = k_start + ki;
        const int dist = qp - kp;
        float p = 0.0f;
        if ((kp <= qp) && (!is_swa || dist < kInkSwaWin)) {
            p = __expf(sc_row[ki] + rt[min(dist, kInkRelExtent)] - mg) * inv_l;
        }
        pr_row[ki] = pf_cvt_from_f32<USE_FP16>(p);
    }
}

// Unpack O [24, C, 128] F32 -> out [q0..q0+C-1, 24, 128] F32 with fused * sigmoid(gate_attn)!
__global__ void __launch_bounds__(128) k_ink_pf_unpack_o_gate(
    const float* __restrict__ o_in,       // [24, C, 128]
    const float* __restrict__ gate_attn,  // [M, 24, 128]
    float* __restrict__ out,              // [M, 24, 128]
    int q0, int C) {
    const int h  = blockIdx.x;  // 0..23
    const int ci = blockIdx.y;  // 0..C-1
    const int d  = threadIdx.x; // 0..127
    if (h >= kInkHeads || ci >= C) return;
    const size_t ob = ((size_t)(q0 + ci) * kInkHeads + h) * kInkHeadDim + d;
    float v = o_in[((size_t)h * C + ci) * kInkHeadDim + d];
    if (gate_attn) v *= 1.0f / (1.0f + __expf(-gate_attn[ob]));
    out[ob] = v;
}

// ---- O(1)-VRAM KV-Tiled Online-Softmax Tensor Core Prefill Helpers (Fixes #6609 28k OOM & #6605 27k hang!) ----
// Bounded to KV_TILE <= 2048 so prefill workspace is strictly <= ~114 MiB forever (even at 256K..1M context)!
__global__ void __launch_bounds__(128) k_ink_pf_online_init(
    const float* __restrict__ sinks,      // [M, 24]
    float* __restrict__ m_acc,            // [24, C]
    float* __restrict__ l_acc,            // [24, C]
    float* __restrict__ o_acc,            // [24, C, 128]
    int q0, int C) {
    const int h  = blockIdx.x;  // 0..23
    const int ci = blockIdx.y;  // 0..C-1
    const int d  = threadIdx.x; // 0..127
    if (h >= kInkHeads || ci >= C) return;
    if (d == 0) {
        const size_t idx = (size_t)h * C + ci;
        m_acc[idx] = sinks[(size_t)(q0 + ci) * kInkHeads + h];
        l_acc[idx] = 1.0f;
    }
    o_acc[((size_t)h * C + ci) * kInkHeadDim + d] = 0.0f;
}

template <bool USE_FP16 = false>
__global__ void __launch_bounds__(256) k_ink_pf_softmax_tile_online(
    const float* __restrict__ scores,     // [24, C, K_t] F32 (K_t <= 2048)
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    void* __restrict__ probs_v,           // [24, C, K_t] BF16 or FP16 (unnormalized exp(s - m_new))
    float* __restrict__ m_acc,            // [24, C] in/out
    float* __restrict__ l_acc,            // [24, C] in/out
    float* __restrict__ alpha_out,        // [24, C] exp(m_old - m_new)
    int q0, int C, int k_tile_start, int K_t, int p0, bool is_swa) {
    const int ci = blockIdx.x;  // 0..C-1
    const int h  = blockIdx.y;  // 0..23
    if (ci >= C || h >= kInkHeads) return;
    const int tid = threadIdx.x;
    const int m   = q0 + ci;
    const int qp  = p0 + m;
    const size_t st_idx = (size_t)h * C + ci;
    const float* sc_row = scores + st_idx * K_t;
    const float* rt     = rel_table + ((size_t)m * kInkHeads + h) * (kInkRelExtent + 1);
    uint16_t* pr_row    = reinterpret_cast<uint16_t*>(probs_v) + st_idx * K_t;
    __shared__ float sh[32];

    const float m_old = m_acc[st_idx];
    float reg_v[8];
    uint8_t reg_ok[8];
    float mx = (tid == 0) ? m_old : -1e30f;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int ki = t * 256 + tid;
        if (ki < K_t) {
            const int kp = k_tile_start + ki;
            const int dist = qp - kp;
            const bool ok = (kp <= qp) && (!is_swa || dist < kInkSwaWin);
            reg_ok[t] = ok ? 1 : 0;
            if (ok) {
                const float v = sc_row[ki] + rt[min(dist, kInkRelExtent)];
                reg_v[t] = v;
                mx = fmaxf(mx, v);
            }
        } else {
            reg_ok[t] = 0;
        }
    }
    mx = warp_max(mx);
    if ((tid & 31) == 0) sh[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sh[tid] : -1e30f;
        v = warp_max(v);
        if (tid == 0) sh[0] = v;
    }
    __syncthreads();
    const float m_new = sh[0];
    __syncthreads();

    const float alpha = __expf(m_old - m_new);
    float tile_l = 0.0f;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int ki = t * 256 + tid;
        if (ki < K_t) {
            const float e = reg_ok[t] ? __expf(reg_v[t] - m_new) : 0.0f;
            tile_l += e;
            pr_row[ki] = pf_cvt_from_f32<USE_FP16>(e);
        }
    }
    tile_l = block_sum(tile_l, sh);
    if (tid == 0) {
        m_acc[st_idx]     = m_new;
        l_acc[st_idx]     = l_acc[st_idx] * alpha + tile_l;
        alpha_out[st_idx] = alpha;
    }
}

__global__ void __launch_bounds__(128) k_ink_pf_accum_tile(
    const float* __restrict__ o_tile,     // [24, C, 128]
    const float* __restrict__ alpha_in,   // [24, C]
    const float* __restrict__ l_acc,      // [24, C]
    float* __restrict__ o_acc,            // [24, C, 128]
    const float* __restrict__ gate_attn,  // [M, 24, 128]
    float* __restrict__ out,              // [M, 24, 128] (written on is_last!)
    int q0, int C, bool is_last) {
    const int h  = blockIdx.x;  // 0..23
    const int ci = blockIdx.y;  // 0..C-1
    const int d  = threadIdx.x; // 0..127
    if (h >= kInkHeads || ci >= C) return;
    const size_t st_idx = (size_t)h * C + ci;
    const size_t oi = st_idx * kInkHeadDim + d;
    const float v = o_acc[oi] * alpha_in[st_idx] + o_tile[oi];
    if (!is_last) {
        o_acc[oi] = v;
    } else {
        float res = v / l_acc[st_idx];
        const size_t ob = ((size_t)(q0 + ci) * kInkHeads + h) * kInkHeadDim + d;
        if (gate_attn) res *= 1.0f / (1.0f + __expf(-gate_attn[ob]));
        out[ob] = res;
    }
}

// ============================================================================
// ink/fg (INK_PF_FLASH_GQA=1|2; class C; lane N2, batch52; Neon rank 2): the fused read-chunk attention of upstream
// v0.2.23, byte for byte except 3 names (patch_ink_FG.py, list RENAME). Namespace inkfg: no name of the tree changes.
// ============================================================================
namespace inkfg {

// ---- upstream ink_5060ti_fp8.cuh lines 37-89
// ============================================================================
// 1. Hardware Conversion & MMA Intrinsics (sm_89 / sm_120)
// ============================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void mma_fp16_acc16_m16n8k16(
    uint32_t (&d)[2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void fa_cp16_async(void* smem_dst, const void* glob_src) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(glob_src));
}
__device__ __forceinline__ void fa_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void fa_cp_wait0()  { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
#endif

__device__ __forceinline__ __half2 fp8x2_to_h2(uint16_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2_u32;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_u32) : "h"(packed));
    return *reinterpret_cast<const __half2*>(&h2_u32);
#else
    const __nv_fp8x2_storage_t s = packed;
    const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2(s, __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&r);
#endif
}

__device__ __forceinline__ uint16_t f32x2_to_fp8x2(float a, float b) {
    return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint32_t pack_fp16x2_rn(float a, float b) {
    const __half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// ---- upstream ink_rtx5060ti_opt.cuh lines 2211-2451
// ============================================================================
// 9. Fused Hardware-FP8->FP16x2 Register-Q Flash-Attention-2 Prefill Kernel (ZERO d_pf_s/d_pf_p DRAM!)
//    Grid = dim3((M + 63) / 64, kInkHeads), Block = 128 (4 warps x 16 Q-rows = 64 Q-rows/CTA!).
//    Uses single-instruction __nv_cvt_fp8x2_to_halfraw2 + register-resident Q + rt_far fast-path (2.1x faster!).
// ============================================================================
__device__ __forceinline__ __half2 ink_cvt_e4m3x2_f16x2(uint16_t raw2, __half2 sc2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    __nv_fp8x2_storage_t s = raw2;
    __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(s, __NV_E4M3);
    return __hmul2(*reinterpret_cast<const __half2*>(&h), sc2);
#else
    float f0 = e4m3_to_f32((uint8_t)(raw2 & 0xFFu));
    float f1 = e4m3_to_f32((uint8_t)(raw2 >> 8));
    return __hmul2(__float22half2_rn(make_float2(f0, f1)), sc2);
#endif
}

__global__ void __launch_bounds__(128) k_ink_fg_pf_mma(
    const float* __restrict__ q,          // [M, 24, 128]
    InkKvVisitDesc kv,
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    const float* __restrict__ sinks,      // [M, 24]
    const float* __restrict__ gate_attn,  // [M, 24, 128]
    int slot0, int p0, int M, bool is_swa,
    float* __restrict__ out) {            // [M, 24, 128]
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kStr = 136;
    __shared__ alignas(16) __half s_k[32][kStr];
    __shared__ alignas(16) __half s_v[32][kStr];

    const int q_cta = blockIdx.x * 64;
    const int h     = blockIdx.y;
    const int kh    = h / 3;
    if (q_cta >= M || h >= kInkHeads) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tig  = lane & 3;
    const int nq   = min(64, M - q_cta);

    constexpr float scale = 0.08838834764831845f;
    const int r0 = q_cta + warp * 16 + g;
    const int r1 = r0 + 8;
    uint32_t qa[8][4];
    const float* qp_row0 = q + ((size_t)min(r0, M - 1) * kInkHeads + h) * kInkHeadDim;
    const float* qp_row1 = q + ((size_t)min(r1, M - 1) * kInkHeads + h) * kInkHeadDim;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int c0 = ks * 16 + 2 * tig;
        const int c1 = c0 + 8;
        if (r0 < M) {
            __half2 h0 = __float22half2_rn(make_float2(qp_row0[c0] * scale, qp_row0[c0 + 1] * scale));
            __half2 h2 = __float22half2_rn(make_float2(qp_row0[c1] * scale, qp_row0[c1 + 1] * scale));
            qa[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
            qa[ks][2] = *reinterpret_cast<const uint32_t*>(&h2);
        } else { qa[ks][0] = 0u; qa[ks][2] = 0u; }
        if (r1 < M) {
            __half2 h1 = __float22half2_rn(make_float2(qp_row1[c0] * scale, qp_row1[c0 + 1] * scale));
            __half2 h3 = __float22half2_rn(make_float2(qp_row1[c1] * scale, qp_row1[c1 + 1] * scale));
            qa[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
            qa[ks][3] = *reinterpret_cast<const uint32_t*>(&h3);
        } else { qa[ks][1] = 0u; qa[ks][3] = 0u; }
    }

    const int qp0 = p0 + r0;
    const int qp1 = p0 + r1;
    const float* rt0 = rel_table + ((size_t)min(r0, M - 1) * kInkHeads + h) * (kInkRelExtent + 1);
    const float* rt1 = rel_table + ((size_t)min(r1, M - 1) * kInkHeads + h) * (kInkRelExtent + 1);
    const float rt0_far = (r0 < M) ? rt0[kInkRelExtent] : 0.0f;
    const float rt1_far = (r1 < M) ? rt1[kInkRelExtent] : 0.0f;

    float m0 = (r0 < M) ? sinks[(size_t)r0 * kInkHeads + h] : -1e30f;
    float m1 = (r1 < M) ? sinks[(size_t)r1 * kInkHeads + h] : -1e30f;
    float l0 = 1.0f, l1 = 1.0f;
    float o[16][4] = {};

    const int k_beg = is_swa ? max(0, (p0 + q_cta) - kInkSwaWin + 1) : 0;
    const int k_end = p0 + q_cta + nq;
    const int kv_stride = (kv.host_cap > 0) ? kv.dev_cap : kv.cap_pos;

    auto pack_f16x2 = [](float a, float b) -> uint32_t {
        __half2 p = __float22half2_rn(make_float2(a, b));
        return *reinterpret_cast<const uint32_t*>(&p);
    };

    for (int kt = k_beg; kt < k_end; kt += 32) {
        const int nt = min(32, k_end - kt);
        for (int j = warp; j < 32; j += 4) {
            if (j < nt) {
                const int kp = kt + j;
                const int p_idx = is_swa ? (kp % kv.cap_pos) : kp;
                if (kv.kv_fmt == 1 && (is_swa || kv.host_cap == 0 || p_idx < kv.dev_cap)) {
                    const size_t hb = ((size_t)slot0 * kv_stride + p_idx) * kInkKVHeads + kh;
                    const size_t b4 = hb * kInkHeadDim + lane * 4;
                    const uint32_t k4 = *reinterpret_cast<const uint32_t*>(kv.k_f8 + b4);
                    const uint32_t v4 = *reinterpret_cast<const uint32_t*>(kv.v_f8 + b4);
                    const __half2 ksc = __float2half2_rn(kv.k_sc[hb]);
                    const __half2 vsc = __float2half2_rn(kv.v_sc[hb]);
                    *reinterpret_cast<__half2*>(&s_k[j][lane * 4 + 0]) = ink_cvt_e4m3x2_f16x2((uint16_t)(k4 & 0xFFFFu), ksc);
                    *reinterpret_cast<__half2*>(&s_k[j][lane * 4 + 2]) = ink_cvt_e4m3x2_f16x2((uint16_t)(k4 >> 16), ksc);
                    *reinterpret_cast<__half2*>(&s_v[j][lane * 4 + 0]) = ink_cvt_e4m3x2_f16x2((uint16_t)(v4 & 0xFFFFu), vsc);
                    *reinterpret_cast<__half2*>(&s_v[j][lane * 4 + 2]) = ink_cvt_e4m3x2_f16x2((uint16_t)(v4 >> 16), vsc);
                } else {
                    float4 kv4, vv4;
                    ink_kv_load4(kv, slot0, p_idx, kh, lane, kv4, vv4);
                    *reinterpret_cast<__half2*>(&s_k[j][lane * 4 + 0]) = __float22half2_rn(make_float2(kv4.x, kv4.y));
                    *reinterpret_cast<__half2*>(&s_k[j][lane * 4 + 2]) = __float22half2_rn(make_float2(kv4.z, kv4.w));
                    *reinterpret_cast<__half2*>(&s_v[j][lane * 4 + 0]) = __float22half2_rn(make_float2(vv4.x, vv4.y));
                    *reinterpret_cast<__half2*>(&s_v[j][lane * 4 + 2]) = __float22half2_rn(make_float2(vv4.z, vv4.w));
                }
            } else {
                *reinterpret_cast<uint2*>(&s_k[j][lane * 4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&s_v[j][lane * 4]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        float s[4][4] = {};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t b0, b1;
                const uint32_t b_addr = (uint32_t)__cvta_generic_to_shared(&s_k[n * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) << 3)]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(b_addr));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(s[n][0]), "+f"(s[n][1]), "+f"(s[n][2]), "+f"(s[n][3])
                    : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]), "r"(b0), "r"(b1));
            }
        }

        const bool all_far = (!is_swa) && (kt + 31 <= qp0 - kInkRelExtent);
        float rm0 = -1e30f, rm1 = -1e30f;
        if (all_far) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                s[n][0] = (r0 < M) ? (s[n][0] + rt0_far) : -1e30f;
                s[n][1] = (r0 < M) ? (s[n][1] + rt0_far) : -1e30f;
                s[n][2] = (r1 < M) ? (s[n][2] + rt1_far) : -1e30f;
                s[n][3] = (r1 < M) ? (s[n][3] + rt1_far) : -1e30f;
                rm0 = fmaxf(rm0, fmaxf(s[n][0], s[n][1]));
                rm1 = fmaxf(rm1, fmaxf(s[n][2], s[n][3]));
            }
        } else {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int k0 = n * 8 + 2 * tig;
                const int kp_a = kt + k0, kp_b = kt + k0 + 1;
                const bool v0a = (r0 < M) && (k0 < nt)     && (kp_a <= qp0) && (!is_swa || (qp0 - kp_a) < kInkSwaWin);
                const bool v0b = (r0 < M) && (k0 + 1 < nt) && (kp_b <= qp0) && (!is_swa || (qp0 - kp_b) < kInkSwaWin);
                const bool v1a = (r1 < M) && (k0 < nt)     && (kp_a <= qp1) && (!is_swa || (qp1 - kp_a) < kInkSwaWin);
                const bool v1b = (r1 < M) && (k0 + 1 < nt) && (kp_b <= qp1) && (!is_swa || (qp1 - kp_b) < kInkSwaWin);
                s[n][0] = v0a ? (s[n][0] + rt0[min(qp0 - kp_a, kInkRelExtent)]) : -1e30f;
                s[n][1] = v0b ? (s[n][1] + rt0[min(qp0 - kp_b, kInkRelExtent)]) : -1e30f;
                s[n][2] = v1a ? (s[n][2] + rt1[min(qp1 - kp_a, kInkRelExtent)]) : -1e30f;
                s[n][3] = v1b ? (s[n][3] + rt1[min(qp1 - kp_b, kInkRelExtent)]) : -1e30f;
                rm0 = fmaxf(rm0, fmaxf(s[n][0], s[n][1]));
                rm1 = fmaxf(rm1, fmaxf(s[n][2], s[n][3]));
            }
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

        const float m0_new = fmaxf(m0, rm0);
        const float m1_new = fmaxf(m1, rm1);
        const float al0 = (m0_new > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
        const float al1 = (m1_new > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
        m0 = m0_new; m1 = m1_new;
#pragma unroll
        for (int j = 0; j < 16; ++j) { o[j][0] *= al0; o[j][1] *= al0; o[j][2] *= al1; o[j][3] *= al1; }
        float ls0 = 0.0f, ls1 = 0.0f;
        float p[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            p[n][0] = (s[n][0] > -1e29f) ? __expf(s[n][0] - m0) : 0.0f;
            p[n][1] = (s[n][1] > -1e29f) ? __expf(s[n][1] - m0) : 0.0f;
            p[n][2] = (s[n][2] > -1e29f) ? __expf(s[n][2] - m1) : 0.0f;
            p[n][3] = (s[n][3] > -1e29f) ? __expf(s[n][3] - m1) : 0.0f;
            ls0 += p[n][0] + p[n][1]; ls1 += p[n][2] + p[n][3];
        }
        ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 1); ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 2);
        ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 1); ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 2);
        l0 = l0 * al0 + ls0; l1 = l1 * al1 + ls1;

        const uint32_t pa0_0 = pack_f16x2(p[0][0], p[0][1]), pa0_1 = pack_f16x2(p[0][2], p[0][3]);
        const uint32_t pa0_2 = pack_f16x2(p[1][0], p[1][1]), pa0_3 = pack_f16x2(p[1][2], p[1][3]);
        const uint32_t pa1_0 = pack_f16x2(p[2][0], p[2][1]), pa1_1 = pack_f16x2(p[2][2], p[2][3]);
        const uint32_t pa1_2 = pack_f16x2(p[3][0], p[3][1]), pa1_3 = pack_f16x2(p[3][2], p[3][3]);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int d0 = j * 8;
            uint32_t vb0, vb1;
            const uint32_t v0_addr = (uint32_t)__cvta_generic_to_shared(&s_v[lane & 15][d0]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(vb0), "=r"(vb1) : "r"(v0_addr));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(o[j][0]), "+f"(o[j][1]), "+f"(o[j][2]), "+f"(o[j][3])
                : "r"(pa0_0), "r"(pa0_1), "r"(pa0_2), "r"(pa0_3), "r"(vb0), "r"(vb1));
            if (nt > 16) {
                const uint32_t v1_addr = (uint32_t)__cvta_generic_to_shared(&s_v[16 + (lane & 15)][d0]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(vb0), "=r"(vb1) : "r"(v1_addr));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(o[j][0]), "+f"(o[j][1]), "+f"(o[j][2]), "+f"(o[j][3])
                    : "r"(pa1_0), "r"(pa1_1), "r"(pa1_2), "r"(pa1_3), "r"(vb0), "r"(vb1));
            }
        }
        __syncthreads();
    }

    const float inv0 = 1.0f / fmaxf(l0, 1e-20f);
    const float inv1 = 1.0f / fmaxf(l1, 1e-20f);
    const size_t ob0 = ((size_t)r0 * kInkHeads + h) * kInkHeadDim;
    const size_t ob1 = ((size_t)r1 * kInkHeads + h) * kInkHeadDim;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int c0 = j * 8 + 2 * tig;
        if (r0 < M) {
            out[ob0 + c0 + 0] = o[j][0] * inv0 / (1.0f + __expf(-gate_attn[ob0 + c0 + 0]));
            out[ob0 + c0 + 1] = o[j][1] * inv0 / (1.0f + __expf(-gate_attn[ob0 + c0 + 1]));
        }
        if (r1 < M) {
            out[ob1 + c0 + 0] = o[j][2] * inv1 / (1.0f + __expf(-gate_attn[ob1 + c0 + 0]));
            out[ob1 + c0 + 1] = o[j][3] * inv1 / (1.0f + __expf(-gate_attn[ob1 + c0 + 1]));
        }
    }
#else
    (void)q; (void)kv; (void)rel_table; (void)sinks; (void)gate_attn; (void)slot0; (void)p0; (void)M; (void)is_swa; (void)out;
#endif
}

// ---- upstream ink_5060ti_fp8.cuh lines 1238-1581
// ============================================================================
// 5. FP16-Acc Tensor Core FlashAttention-2 Prefill (BN=32 SWA / BN=64 Global)
//    + L1-Resident rel_proj_T (ZERO d_rel_table DRAM!) + Hardware FP8->FP16x2 KV Load!
// ============================================================================
__global__ void __launch_bounds__(256) k_ink_fg_rel_T(
    const float* __restrict__ rel_proj, __half2* __restrict__ rel_proj_T) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= kInkRelExtent) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = rel_proj[(size_t)(2 * j + 0) * kInkRelExtent + d];
        const float b = rel_proj[(size_t)(2 * j + 1) * kInkRelExtent + d];
        rel_proj_T[(size_t)d * 8 + j] = __floats2half2_rn(a, b);
    }
}

__device__ __forceinline__ float rel_dot16_h2(
    const __half2 (&rv)[8], const __half2* __restrict__ rp_T, int dist) {
    if (dist >= kInkRelExtent) return 0.0f;
    const uint4 p0 = __ldg(reinterpret_cast<const uint4*>(rp_T + (size_t)dist * 8));
    const uint4 p1 = __ldg(reinterpret_cast<const uint4*>(rp_T + (size_t)dist * 8 + 4));
    __half2 a0 = __hmul2(rv[0], *reinterpret_cast<const __half2*>(&p0.x));
    __half2 a1 = __hmul2(rv[1], *reinterpret_cast<const __half2*>(&p0.y));
    a0 = __hfma2(rv[2], *reinterpret_cast<const __half2*>(&p0.z), a0);
    a1 = __hfma2(rv[3], *reinterpret_cast<const __half2*>(&p0.w), a1);
    a0 = __hfma2(rv[4], *reinterpret_cast<const __half2*>(&p1.x), a0);
    a1 = __hfma2(rv[5], *reinterpret_cast<const __half2*>(&p1.y), a1);
    a0 = __hfma2(rv[6], *reinterpret_cast<const __half2*>(&p1.z), a0);
    a1 = __hfma2(rv[7], *reinterpret_cast<const __half2*>(&p1.w), a1);
    const float2 f = __half22float2(__hadd2(a0, a1));
    return f.x + f.y;
}

template <int BN = 32>
__global__ void __launch_bounds__(128) k_ink_fg_pf_fp16acc(
    const float* __restrict__ q_in,
    const float* __restrict__ r_in,
    const __half2* __restrict__ rel_proj_T,
    const float* __restrict__ sinks,
    const float* __restrict__ gate_in,
    InkKvVisitDesc kv, int slot0, int p0, int M,
    float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64, D = kInkHeadDim, NK8 = BN / 8, NK16 = BN / 16;
    constexpr float kScale = 0.08838834764831845f;
    const int h = blockIdx.x, q_base = blockIdx.y * BM;
    if (q_base >= M || h >= kInkHeads) return;
    const int kh = h / 3;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int qr0 = q_base + warp * 16 + g, qr1 = qr0 + 8;
    const bool vq0 = (qr0 < M), vq1 = (qr1 < M);
    const int qp0 = p0 + qr0, qp1 = p0 + qr1;

    __shared__ alignas(16) uint16_t s_q[BM][D];
    __shared__ alignas(16) uint16_t s_k[BN][D];
    __shared__ alignas(16) uint16_t s_v[BN][D];
    auto swiz = [](int r, int c8) -> int { return (c8 ^ (r & 7)) * 8; };

    for (int r = 0; r < 16; ++r) {
        const int sr = warp * 16 + r, qr = q_base + sr, c8 = lane >> 1, sub4 = lane & 1;
        uint32_t* dst = reinterpret_cast<uint32_t*>(&s_q[sr][swiz(sr, c8) + sub4 * 4]);
        if (qr < M) {
            const float4 qv = *reinterpret_cast<const float4*>(q_in + ((size_t)qr * kInkHeads + h) * D + lane * 4);
            dst[0] = pack_fp16x2_rn(qv.x, qv.y);
            dst[1] = pack_fp16x2_rn(qv.z, qv.w);
        } else { dst[0] = 0u; dst[1] = 0u; }
    }
    __half2 r0_h2[8], r1_h2[8];
    if (vq0) {
        const float4* rp = reinterpret_cast<const float4*>(r_in + ((size_t)qr0 * kInkHeads + h) * kInkDRel);
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float4 v = rp[j]; r0_h2[2*j] = __floats2half2_rn(v.x, v.y); r0_h2[2*j+1] = __floats2half2_rn(v.z, v.w); }
    }
    if (vq1) {
        const float4* rp = reinterpret_cast<const float4*>(r_in + ((size_t)qr1 * kInkHeads + h) * kInkDRel);
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float4 v = rp[j]; r1_h2[2*j] = __floats2half2_rn(v.x, v.y); r1_h2[2*j+1] = __floats2half2_rn(v.z, v.w); }
    }
    float m_row0 = vq0 ? sinks[(size_t)qr0 * kInkHeads + h] : -1e30f;
    float m_row1 = vq1 ? sinks[(size_t)qr1 * kInkHeads + h] : -1e30f;
    float l_row0 = 1.0f, l_row1 = 1.0f;
    uint32_t acc_o[16][2];
#pragma unroll
    for (int jd = 0; jd < 16; ++jd) { acc_o[jd][0] = 0u; acc_o[jd][1] = 0u; }

    const int q_end = min(M, q_base + BM);
    const bool is_swa = kv.is_swa;
    const int k_beg = is_swa ? max(0, p0 + q_base - kInkSwaWin + 1) : 0;
    const int k_end = is_swa ? (p0 + q_end) : min(p0 + q_end, kv.cap_pos);
    const bool fast_fp16 = (kv.kv_fmt == 0 && kv.host_cap == 0);
    const bool fast_fp8  = (kv.kv_fmt == 1 && kv.host_cap == 0);
    const size_t kv_slot_base = (size_t)slot0 * kv.cap_pos;
    const int ld_r0 = tid >> 4, ld_c8 = tid & 15;
    const int f8_r0 = tid >> 3, f8_c16 = tid & 7;  // 16 rows x 8 lanes/row (16 B/lane = 128 B/row coalesced!)

    auto load_kv_tile_async = [&](uint16_t (&s_dst)[BN][D], const __half* g_ptr, int kt, int n_k) {
        if (fast_fp16) {
#pragma unroll
            for (int rep = 0; rep < NK8; ++rep) {
                const int ki = rep * 8 + ld_r0;
                uint16_t* dptr = &s_dst[ki][swiz(ki, ld_c8)];
                if (ki < n_k) {
                    const int kp = kt + ki;
                    const int p_idx = is_swa ? (kp % kv.cap_pos) : kp;
                    fa_cp16_async(dptr, g_ptr + ((kv_slot_base + p_idx) * kInkKVHeads + kh) * D + ld_c8 * 8);
                } else { *reinterpret_cast<uint4*>(dptr) = make_uint4(0u, 0u, 0u, 0u); }
            }
            fa_cp_commit();
        }
    };
    auto load_kv_tile_fp8 = [&](uint16_t (&s_dst)[BN][D], const uint8_t* g_ptr, const float* sc_ptr, int kt, int n_k) {
        constexpr int NK16_R = BN / 16;
#pragma unroll
        for (int rep = 0; rep < NK16_R; ++rep) {
            const int ki = rep * 16 + f8_r0;
            uint4* dst0 = reinterpret_cast<uint4*>(&s_dst[ki][swiz(ki, f8_c16 * 2 + 0)]);
            uint4* dst1 = reinterpret_cast<uint4*>(&s_dst[ki][swiz(ki, f8_c16 * 2 + 1)]);
            if (ki < n_k) {
                const int kp = kt + ki;
                const int p_idx = is_swa ? (kp % kv.cap_pos) : kp;
                const size_t hbase = (kv_slot_base + p_idx) * kInkKVHeads + kh;
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(g_ptr + hbase * D + f8_c16 * 16));
                const __half2 sc2 = __float2half2_rn(__ldg(sc_ptr + hbase));
                const __half2 h0 = __hmul2(fp8x2_to_h2((uint16_t)(raw.x & 0xFFFFu)), sc2);
                const __half2 h1 = __hmul2(fp8x2_to_h2((uint16_t)(raw.x >> 16)),     sc2);
                const __half2 h2 = __hmul2(fp8x2_to_h2((uint16_t)(raw.y & 0xFFFFu)), sc2);
                const __half2 h3 = __hmul2(fp8x2_to_h2((uint16_t)(raw.y >> 16)),     sc2);
                const __half2 h4 = __hmul2(fp8x2_to_h2((uint16_t)(raw.z & 0xFFFFu)), sc2);
                const __half2 h5 = __hmul2(fp8x2_to_h2((uint16_t)(raw.z >> 16)),     sc2);
                const __half2 h6 = __hmul2(fp8x2_to_h2((uint16_t)(raw.w & 0xFFFFu)), sc2);
                const __half2 h7 = __hmul2(fp8x2_to_h2((uint16_t)(raw.w >> 16)),     sc2);
                *dst0 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                                   *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
                *dst1 = make_uint4(*reinterpret_cast<const uint32_t*>(&h4), *reinterpret_cast<const uint32_t*>(&h5),
                                   *reinterpret_cast<const uint32_t*>(&h6), *reinterpret_cast<const uint32_t*>(&h7));
            } else {
                *dst0 = make_uint4(0u, 0u, 0u, 0u);
                *dst1 = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto load_kv_tile_gen = [&](uint16_t (&s_dst)[BN][D], bool is_k, int kt, int n_k) {
        const int d4 = lane, c8 = lane >> 1, sub4 = lane & 1;
        for (int ki = warp; ki < BN; ki += 4) {
            uint32_t* dptr = reinterpret_cast<uint32_t*>(&s_dst[ki][swiz(ki, c8) + sub4 * 4]);
            if (ki < n_k) {
                const int kp = kt + ki;
                const int p_idx = is_swa ? (kp % kv.cap_pos) : kp;
                const bool use_host = (!is_swa && kv.host_cap > 0 && p_idx >= kv.dev_cap);
                const int stride = use_host ? kv.host_cap : (kv.host_cap > 0 ? kv.dev_cap : kv.cap_pos);
                const int pos_l  = use_host ? (p_idx - kv.dev_cap) : p_idx;
                const size_t hbase = ((size_t)slot0 * stride + pos_l) * kInkKVHeads + kh;
                const size_t base  = hbase * D + (size_t)d4 * 4;
                if (kv.kv_fmt == 0) {
                    const __half* p = is_k ? (use_host ? kv.h_k_f16 : kv.k_f16) : (use_host ? kv.h_v_f16 : kv.v_f16);
                    const uint2 h2 = *reinterpret_cast<const uint2*>(p + base);
                    dptr[0] = h2.x; dptr[1] = h2.y;
                } else if (kv.kv_fmt == 1) {
                    const uint8_t* p = is_k ? (use_host ? kv.h_k_f8 : kv.k_f8) : (use_host ? kv.h_v_f8 : kv.v_f8);
                    const __half2 sc2 = __float2half2_rn((is_k ? (use_host ? kv.h_k_sc : kv.k_sc) : (use_host ? kv.h_v_sc : kv.v_sc))[hbase]);
                    const uint32_t u = *reinterpret_cast<const uint32_t*>(p + base);
                    const __half2 h0 = __hmul2(fp8x2_to_h2((uint16_t)(u & 0xFFFFu)), sc2);
                    const __half2 h1 = __hmul2(fp8x2_to_h2((uint16_t)(u >> 16)), sc2);
                    dptr[0] = *reinterpret_cast<const uint32_t*>(&h0);
                    dptr[1] = *reinterpret_cast<const uint32_t*>(&h1);
                } else if (kv.kv_fmt == 2 || is_k) {
                    const uint8_t* p = is_k ? (use_host ? kv.h_k_f8 : kv.k_f8) : (use_host ? kv.h_v_f8 : kv.v_f8);
                    const float sc = (is_k ? (use_host ? kv.h_k_sc : kv.k_sc) : (use_host ? kv.h_v_sc : kv.v_sc))[hbase];
                    const uint32_t u = *reinterpret_cast<const uint32_t*>(p + base);
                    dptr[0] = pack_fp16x2_rn((float)(int8_t)(u & 0xFFu) * sc, (float)(int8_t)((u >> 8) & 0xFFu) * sc);
                    dptr[1] = pack_fp16x2_rn((float)(int8_t)((u >> 16) & 0xFFu) * sc, (float)(int8_t)(u >> 24) * sc);
                } else {
                    const uint8_t* p = use_host ? kv.h_v_f8 : kv.v_f8;
                    const float sc = (use_host ? kv.h_v_sc : kv.v_sc)[hbase];
                    const uint16_t vp = *reinterpret_cast<const uint16_t*>(p + hbase * (D / 2) + (size_t)d4 * 2);
                    dptr[0] = pack_fp16x2_rn((float)((int)(vp & 0xFu) - 8) * sc, (float)((int)((vp >> 4) & 0xFu) - 8) * sc);
                    dptr[1] = pack_fp16x2_rn((float)((int)((vp >> 8) & 0xFu) - 8) * sc, (float)((int)((vp >> 12) & 0xFu) - 8) * sc);
                }
            } else { dptr[0] = 0u; dptr[1] = 0u; }
        }
    };

    if (k_beg < k_end) {
        const int n_k0 = min(BN, k_end - k_beg);
        if (fast_fp16)     load_kv_tile_async(s_k, kv.k_f16, k_beg, n_k0);
        else if (fast_fp8) load_kv_tile_fp8(s_k, kv.k_f8, kv.k_sc, k_beg, n_k0);
        else               load_kv_tile_gen(s_k, true, k_beg, n_k0);
    }
    const int q_ld_r = warp * 16 + (lane & 15), q_ld_c = (lane >> 4) & 1;
    const int k_ld_r_in = ((lane >> 4) * 8) + (lane & 7), k_ld_c_in = (lane >> 3) & 1;
    const int v_ld_r_in = lane & 15, v_ld_c_in = (lane >> 4) & 1;

    for (int kt = k_beg; kt < k_end; kt += BN) {
        const int n_k = min(BN, k_end - kt);
        if (fast_fp16) fa_cp_wait0();
        __syncthreads();
        if (fast_fp16) load_kv_tile_async(s_v, kv.v_f16, kt, n_k);

        uint32_t s_h2[NK8][2];
#pragma unroll
        for (int kn = 0; kn < NK8; ++kn) { s_h2[kn][0] = 0u; s_h2[kn][1] = 0u; }
#pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a[4];
            ldmatrix_x4(a, &s_q[q_ld_r][swiz(q_ld_r, kd * 2 + q_ld_c)]);
#pragma unroll
            for (int k2 = 0; k2 < NK16; ++k2) {
                uint32_t b[4];
                const int kr = k2 * 16 + k_ld_r_in;
                ldmatrix_x4(b, &s_k[kr][swiz(kr, kd * 2 + k_ld_c_in)]);
                mma_fp16_acc16_m16n8k16(s_h2[2 * k2 + 0], a[0], a[1], a[2], a[3], b[0], b[1]);
                mma_fp16_acc16_m16n8k16(s_h2[2 * k2 + 1], a[0], a[1], a[2], a[3], b[2], b[3]);
            }
        }
        float s_reg[NK8][4];
#pragma unroll
        for (int kn = 0; kn < NK8; ++kn) {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[kn][0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[kn][1]));
            s_reg[kn][0] = f0.x; s_reg[kn][1] = f0.y; s_reg[kn][2] = f1.x; s_reg[kn][3] = f1.y;
        }

        const bool all_far = (!is_swa && n_k == BN && (p0 + q_base - (kt + BN - 1)) >= kInkRelExtent);
        float tm0 = -1e30f, tm1 = -1e30f;
        if (all_far) {
#pragma unroll
            for (int kn = 0; kn < NK8; ++kn) {
                if (vq0) { const float va = s_reg[kn][0]*kScale, vb = s_reg[kn][1]*kScale; s_reg[kn][0]=va; s_reg[kn][1]=vb; tm0=fmaxf(tm0,fmaxf(va,vb)); }
                else     { s_reg[kn][0]=-1e30f; s_reg[kn][1]=-1e30f; }
                if (vq1) { const float va = s_reg[kn][2]*kScale, vb = s_reg[kn][3]*kScale; s_reg[kn][2]=va; s_reg[kn][3]=vb; tm1=fmaxf(tm1,fmaxf(va,vb)); }
                else     { s_reg[kn][2]=-1e30f; s_reg[kn][3]=-1e30f; }
            }
        } else {
#pragma unroll
            for (int kn = 0; kn < NK8; ++kn) {
                const int ki0 = kn * 8 + 2 * tig, kp_a = kt + ki0, kp_b = kp_a + 1;
                const bool in_a = (ki0 < n_k), in_b = (ki0 + 1 < n_k);
                if (vq0) {
                    const int da = qp0 - kp_a, db = qp0 - kp_b;
                    const bool oka = in_a && (da >= 0) && (!is_swa || da < kInkSwaWin);
                    const bool okb = in_b && (db >= 0) && (!is_swa || db < kInkSwaWin);
                    const float va = oka ? (s_reg[kn][0] * kScale + rel_dot16_h2(r0_h2, rel_proj_T, da)) : -1e30f;
                    const float vb = okb ? (s_reg[kn][1] * kScale + rel_dot16_h2(r0_h2, rel_proj_T, db)) : -1e30f;
                    s_reg[kn][0] = va; s_reg[kn][1] = vb; tm0 = fmaxf(tm0, fmaxf(va, vb));
                } else { s_reg[kn][0] = -1e30f; s_reg[kn][1] = -1e30f; }
                if (vq1) {
                    const int da = qp1 - kp_a, db = qp1 - kp_b;
                    const bool oka = in_a && (da >= 0) && (!is_swa || da < kInkSwaWin);
                    const bool okb = in_b && (db >= 0) && (!is_swa || db < kInkSwaWin);
                    const float va = oka ? (s_reg[kn][2] * kScale + rel_dot16_h2(r1_h2, rel_proj_T, da)) : -1e30f;
                    const float vb = okb ? (s_reg[kn][3] * kScale + rel_dot16_h2(r1_h2, rel_proj_T, db)) : -1e30f;
                    s_reg[kn][2] = va; s_reg[kn][3] = vb; tm1 = fmaxf(tm1, fmaxf(va, vb));
                } else { s_reg[kn][2] = -1e30f; s_reg[kn][3] = -1e30f; }
            }
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1)); tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1)); tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));
        const float mn0 = fmaxf(m_row0, tm0), mn1 = fmaxf(m_row1, tm1);
        const float al0 = (m_row0 > -1e29f) ? __expf(m_row0 - mn0) : 0.0f;
        const float al1 = (m_row1 > -1e29f) ? __expf(m_row1 - mn1) : 0.0f;
        l_row0 *= al0; l_row1 *= al1;
        const __half2 h_al0 = __float2half2_rn(al0), h_al1 = __float2half2_rn(al1);
#pragma unroll
        for (int jd = 0; jd < 16; ++jd) {
            __half2 o0 = __hmul2(*reinterpret_cast<const __half2*>(&acc_o[jd][0]), h_al0);
            __half2 o1 = __hmul2(*reinterpret_cast<const __half2*>(&acc_o[jd][1]), h_al1);
            acc_o[jd][0] = *reinterpret_cast<const uint32_t*>(&o0);
            acc_o[jd][1] = *reinterpret_cast<const uint32_t*>(&o1);
        }
        m_row0 = mn0; m_row1 = mn1;

        float tl0 = 0.0f, tl1 = 0.0f;
        uint32_t rp[NK16][4];
#pragma unroll
        for (int kk = 0; kk < NK16; ++kk) {
            const float p00 = (s_reg[2*kk+0][0] > -1e29f) ? __expf(s_reg[2*kk+0][0] - mn0) : 0.0f;
            const float p01 = (s_reg[2*kk+0][1] > -1e29f) ? __expf(s_reg[2*kk+0][1] - mn0) : 0.0f;
            const float p02 = (s_reg[2*kk+1][0] > -1e29f) ? __expf(s_reg[2*kk+1][0] - mn0) : 0.0f;
            const float p03 = (s_reg[2*kk+1][1] > -1e29f) ? __expf(s_reg[2*kk+1][1] - mn0) : 0.0f;
            tl0 += (p00 + p01) + (p02 + p03);
            const float p10 = (s_reg[2*kk+0][2] > -1e29f) ? __expf(s_reg[2*kk+0][2] - mn1) : 0.0f;
            const float p11 = (s_reg[2*kk+0][3] > -1e29f) ? __expf(s_reg[2*kk+0][3] - mn1) : 0.0f;
            const float p12 = (s_reg[2*kk+1][2] > -1e29f) ? __expf(s_reg[2*kk+1][2] - mn1) : 0.0f;
            const float p13 = (s_reg[2*kk+1][3] > -1e29f) ? __expf(s_reg[2*kk+1][3] - mn1) : 0.0f;
            tl1 += (p10 + p11) + (p12 + p13);
            rp[kk][0] = pack_fp16x2_rn(p00, p01); rp[kk][1] = pack_fp16x2_rn(p10, p11);
            rp[kk][2] = pack_fp16x2_rn(p02, p03); rp[kk][3] = pack_fp16x2_rn(p12, p13);
        }
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1); tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1); tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
        l_row0 += tl0; l_row1 += tl1;

        if (fast_fp16)     fa_cp_wait0();
        else if (fast_fp8) load_kv_tile_fp8(s_v, kv.v_f8, kv.v_sc, kt, n_k);
        else               load_kv_tile_gen(s_v, false, kt, n_k);
        __syncthreads();
        if (kt + BN < k_end) {
            const int n_kn = min(BN, k_end - (kt + BN));
            if (fast_fp16)     load_kv_tile_async(s_k, kv.k_f16, kt + BN, n_kn);
            else if (fast_fp8) load_kv_tile_fp8(s_k, kv.k_f8, kv.k_sc, kt + BN, n_kn);
            else               load_kv_tile_gen(s_k, true, kt + BN, n_kn);
        }
#pragma unroll
        for (int kk = 0; kk < NK16; ++kk) {
            const uint32_t a0 = rp[kk][0], a1 = rp[kk][1], a2 = rp[kk][2], a3 = rp[kk][3];
            const int vr = kk * 16 + v_ld_r_in;
#pragma unroll
            for (int j2 = 0; j2 < 8; ++j2) {
                uint32_t v[4];
                ldmatrix_x4_trans(v, &s_v[vr][swiz(vr, j2 * 2 + v_ld_c_in)]);
                mma_fp16_acc16_m16n8k16(acc_o[2 * j2 + 0], a0, a1, a2, a3, v[0], v[1]);
                mma_fp16_acc16_m16n8k16(acc_o[2 * j2 + 1], a0, a1, a2, a3, v[2], v[3]);
            }
        }
    }

    const float inv0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    if (vq0) {
        const size_t ob = ((size_t)qr0 * kInkHeads + h) * D;
#pragma unroll
        for (int jd = 0; jd < 16; ++jd) {
            const int c0 = jd * 8 + 2 * tig;
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&acc_o[jd][0]));
            float v0 = f.x * inv0, v1 = f.y * inv0;
            if (gate_in) { v0 *= 1.0f / (1.0f + __expf(-gate_in[ob + c0])); v1 *= 1.0f / (1.0f + __expf(-gate_in[ob + c0 + 1])); }
            out[ob + c0] = v0; out[ob + c0 + 1] = v1;
        }
    }
    if (vq1) {
        const size_t ob = ((size_t)qr1 * kInkHeads + h) * D;
#pragma unroll
        for (int jd = 0; jd < 16; ++jd) {
            const int c0 = jd * 8 + 2 * tig;
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&acc_o[jd][1]));
            float v0 = f.x * inv1, v1 = f.y * inv1;
            if (gate_in) { v0 *= 1.0f / (1.0f + __expf(-gate_in[ob + c0])); v1 *= 1.0f / (1.0f + __expf(-gate_in[ob + c0 + 1])); }
            out[ob + c0] = v0; out[ob + c0 + 1] = v1;
        }
    }
#else
    (void)q_in; (void)r_in; (void)rel_proj_T; (void)sinks; (void)gate_in; (void)kv; (void)slot0; (void)p0; (void)M; (void)out;
#endif
}

// ============================================================================
// ink/fg3 (INK_PF_FLASH_GQA=3; class C; lane N2b, batch52b): k_ink_fg_pf_bf16 = the BF16 form of k_ink_fg_pf_mma with the
// rounding and the softmax order of the parent read-chunk branch (ink_runner.cuh: k_ink_pf_pack_q / k_ink_pf_pack_kv <false>,
// cuBLAS S = alpha * K^T Q, k_ink_pf_softmax_rel_sink <false> when K_len <= kv_tile, else k_ink_pf_softmax_tile_online <false> and
// k_ink_pf_accum_tile, k_ink_pf_unpack_o_gate). Grid = dim3((M + 63) / 64, kInkHeads), Block = 128 (4 warps x 16 rows).
// ============================================================================
__device__ __forceinline__ uint32_t fg3_pack_bf16x2(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);   // .x = a (low 16 bits) = __float2bfloat16_rn(a)
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void fg3_mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// One 32-key step of K (and V) as BF16 rows: the value of k_ink_pf_pack_kv<false> (the FP32 decode, then __float2bfloat16_rn).
__device__ __forceinline__ void fg3_load_kv(const InkKvVisitDesc& kv, int slot0, int kh, int kt, int nt, int warp, int lane, bool with_v,
                                            uint16_t (*s_k)[136], uint16_t (*s_v)[136]) {
    for (int j = warp; j < 32; j += 4) {
        uint2 kw = make_uint2(0u, 0u), vw = make_uint2(0u, 0u);
        if (j < nt) {
            const int kp = kt + j;
            const int p_idx = kv.is_swa ? (kp % kv.cap_pos) : min(max(kp, 0), kv.cap_pos - 1);   // = k_ink_pf_pack_kv
            float4 k4, v4;
            ink_kv_load4(kv, slot0, p_idx, kh, lane, k4, v4);
            kw = make_uint2(fg3_pack_bf16x2(k4.x, k4.y), fg3_pack_bf16x2(k4.z, k4.w));
            vw = make_uint2(fg3_pack_bf16x2(v4.x, v4.y), fg3_pack_bf16x2(v4.z, v4.w));
        }
        *reinterpret_cast<uint2*>(&s_k[j][lane * 4]) = kw;
        if (with_v) *reinterpret_cast<uint2*>(&s_v[j][lane * 4]) = vw;
    }
}

// The scores of one 32-key step for the 2 rows of this thread: s = __fadd_rn(__fmul_rn(sum, 1/sqrt(128)), rt[min(dist, 1024)]), or
// -1e30f for a key that the row does not see (the masks of k_ink_pf_softmax_rel_sink).
__device__ __forceinline__ void fg3_scores(float (&s)[4][4], const uint32_t (&qa)[8][4], uint16_t (*s_k)[136], int lane, int tig,
                                           int kt, int nt, bool v0, bool v1, int qp0, int qp1,
                                           const float* __restrict__ rt0, const float* __restrict__ rt1, bool is_swa) {
    constexpr float sc_qk = 0.08838834764831845f;
#pragma unroll
    for (int n = 0; n < 4; ++n) { s[n][0] = 0.0f; s[n][1] = 0.0f; s[n][2] = 0.0f; s[n][3] = 0.0f; }
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            uint32_t b0, b1;
            const uint32_t b_addr = (uint32_t)__cvta_generic_to_shared(&s_k[n * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) << 3)]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(b_addr));
            fg3_mma_bf16(s[n], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
        }
    }
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int k0 = n * 8 + 2 * tig;
        const int kp_a = kt + k0, kp_b = kp_a + 1;
        const bool ok0a = v0 && (k0 < nt)     && (kp_a <= qp0) && (!is_swa || (qp0 - kp_a) < kInkSwaWin);
        const bool ok0b = v0 && (k0 + 1 < nt) && (kp_b <= qp0) && (!is_swa || (qp0 - kp_b) < kInkSwaWin);
        const bool ok1a = v1 && (k0 < nt)     && (kp_a <= qp1) && (!is_swa || (qp1 - kp_a) < kInkSwaWin);
        const bool ok1b = v1 && (k0 + 1 < nt) && (kp_b <= qp1) && (!is_swa || (qp1 - kp_b) < kInkSwaWin);
        s[n][0] = ok0a ? __fadd_rn(__fmul_rn(s[n][0], sc_qk), rt0[min(qp0 - kp_a, kInkRelExtent)]) : -1e30f;
        s[n][1] = ok0b ? __fadd_rn(__fmul_rn(s[n][1], sc_qk), rt0[min(qp0 - kp_b, kInkRelExtent)]) : -1e30f;
        s[n][2] = ok1a ? __fadd_rn(__fmul_rn(s[n][2], sc_qk), rt1[min(qp1 - kp_a, kInkRelExtent)]) : -1e30f;
        s[n][3] = ok1b ? __fadd_rn(__fmul_rn(s[n][3], sc_qk), rt1[min(qp1 - kp_b, kInkRelExtent)]) : -1e30f;
    }
}

__global__ void __launch_bounds__(128) k_ink_fg_pf_bf16(
    const float* __restrict__ q,          // [M, 24, 128]
    InkKvVisitDesc kv,
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    const float* __restrict__ sinks,      // [M, 24]
    const float* __restrict__ gate_attn,  // [M, 24, 128]
    int slot0, int p0, int M, bool is_swa, int kv_tile,
    float* __restrict__ out) {            // [M, 24, 128]
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kStr = 136;
    constexpr int kQCh = 256;             // = Q_CH of the parent read-chunk branch
    __shared__ alignas(16) uint16_t s_k[32][kStr];
    __shared__ alignas(16) uint16_t s_v[32][kStr];

    const int q_cta = blockIdx.x * 64;
    const int h     = blockIdx.y;
    const int kh    = h / 3;
    if (q_cta >= M || h >= kInkHeads) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tig  = lane & 3;
    const int nq   = min(64, M - q_cta);
    const int r0 = q_cta + warp * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = (r0 < M), v1 = (r1 < M);

    // Q as BF16 with no scale (k_ink_pf_pack_q<false>); the mma A fragment of rows r0 / r1
    uint32_t qa[8][4];
    const float* qp_row0 = q + ((size_t)min(r0, M - 1) * kInkHeads + h) * kInkHeadDim;
    const float* qp_row1 = q + ((size_t)min(r1, M - 1) * kInkHeads + h) * kInkHeadDim;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int c0 = ks * 16 + 2 * tig;
        const int c1 = c0 + 8;
        qa[ks][0] = v0 ? fg3_pack_bf16x2(qp_row0[c0], qp_row0[c0 + 1]) : 0u;
        qa[ks][2] = v0 ? fg3_pack_bf16x2(qp_row0[c1], qp_row0[c1 + 1]) : 0u;
        qa[ks][1] = v1 ? fg3_pack_bf16x2(qp_row1[c0], qp_row1[c0 + 1]) : 0u;
        qa[ks][3] = v1 ? fg3_pack_bf16x2(qp_row1[c1], qp_row1[c1 + 1]) : 0u;
    }
    const int qp0 = p0 + r0;
    const int qp1 = p0 + r1;
    const float* rt0 = rel_table + ((size_t)min(r0, M - 1) * kInkHeads + h) * (kInkRelExtent + 1);
    const float* rt1 = rel_table + ((size_t)min(r1, M - 1) * kInkHeads + h) * (kInkRelExtent + 1);
    const size_t ob0 = ((size_t)r0 * kInkHeads + h) * kInkHeadDim;
    const size_t ob1 = ((size_t)r1 * kInkHeads + h) * kInkHeadDim;

    // The key ranges of the parent: k_start, K_len (the rule), the Q chunk q0 of this CTA and its k_sub_beg
    const int k_start = is_swa ? max(0, p0 - kInkSwaWin + 1) : 0;
    const int K_len   = (p0 + M) - k_start;
    const bool online = (K_len > kv_tile);
    const int q0c   = (q_cta / kQCh) * kQCh;
    const int kb0   = is_swa ? max(k_start, p0 + q0c - kInkSwaWin + 1) : k_start;   // k_sub_beg of the parent
    const int k_cta = is_swa ? max(kb0, (p0 + q_cta) - kInkSwaWin + 1) : kb0;        // keys before it: P = 0 for each row here
    const int k_end = p0 + q_cta + nq;                                               // keys from it: P = 0 for each row here
    const int t_step = online ? kv_tile : (k_end - kb0);

    float m0 = v0 ? sinks[(size_t)r0 * kInkHeads + h] : -1e30f;   // the sink first (the parent: mx and m_acc start at the sink)
    float m1 = v1 ? sinks[(size_t)r1 * kInkHeads + h] : -1e30f;
    float l0 = 1.0f, l1 = 1.0f;                                     // exp(sink - sink) (the parent: lsum term of the sink; l_acc = 1)
    bool first = true;
    float o[16][4];

    for (int ts = kb0; ts < k_end; ts += t_step) {
        const int te = min(ts + t_step, k_end);
        if (te <= k_cta) continue;   // no key of this CTA in the tile: the parent adds 0 and scales by __expf(0)
        const int ka = ts + ((max(k_cta, ts) - ts) / 32) * 32;   // the first 32-key step with a key of this CTA, on the parent grid

        // ---- pass A: the exact max of the tile; the two-pass rule also makes l here (online, a 32-key step)
        float pm0 = m0, pm1 = m1;
        for (int kt = ka; kt < te; kt += 32) {
            const int nt = min(32, te - kt);
            fg3_load_kv(kv, slot0, kh, kt, nt, warp, lane, false, s_k, s_v);
            __syncthreads();
            float s[4][4];
            fg3_scores(s, qa, s_k, lane, tig, kt, nt, v0, v1, qp0, qp1, rt0, rt1, is_swa);
            __syncthreads();
            float rm0 = -1e30f, rm1 = -1e30f;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                rm0 = fmaxf(rm0, fmaxf(s[n][0], s[n][1]));
                rm1 = fmaxf(rm1, fmaxf(s[n][2], s[n][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));
            const float mn0 = fmaxf(pm0, rm0), mn1 = fmaxf(pm1, rm1);
            if (!online) {
                const float al0 = (mn0 > -1e29f) ? __expf(pm0 - mn0) : 0.0f;
                const float al1 = (mn1 > -1e29f) ? __expf(pm1 - mn1) : 0.0f;
                float ls0 = 0.0f, ls1 = 0.0f;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const float e0 = (s[n][0] > -1e29f) ? __expf(s[n][0] - mn0) : 0.0f;
                    const float e1 = (s[n][1] > -1e29f) ? __expf(s[n][1] - mn0) : 0.0f;
                    const float e2 = (s[n][2] > -1e29f) ? __expf(s[n][2] - mn1) : 0.0f;
                    const float e3 = (s[n][3] > -1e29f) ? __expf(s[n][3] - mn1) : 0.0f;
                    ls0 = __fadd_rn(ls0, __fadd_rn(e0, e1));
                    ls1 = __fadd_rn(ls1, __fadd_rn(e2, e3));
                }
                ls0 = __fadd_rn(ls0, __shfl_xor_sync(0xFFFFFFFFu, ls0, 1)); ls0 = __fadd_rn(ls0, __shfl_xor_sync(0xFFFFFFFFu, ls0, 2));
                ls1 = __fadd_rn(ls1, __shfl_xor_sync(0xFFFFFFFFu, ls1, 1)); ls1 = __fadd_rn(ls1, __shfl_xor_sync(0xFFFFFFFFu, ls1, 2));
                l0 = __fadd_rn(__fmul_rn(l0, al0), ls0);
                l1 = __fadd_rn(__fmul_rn(l1, al1), ls1);
            }
            pm0 = mn0; pm1 = mn1;
        }
        const float al0 = __expf(m0 - pm0), al1 = __expf(m1 - pm1);            // online: alpha of k_ink_pf_softmax_tile_online
        const float inv0 = (!online && v0) ? (1.0f / l0) : 0.0f;               // two-pass: inv_l = 1.0f / lsum
        const float inv1 = (!online && v1) ? (1.0f / l1) : 0.0f;

        // ---- pass B: P (two-pass: BF16(e * inv_l); online: BF16(e)), tile_l and O = P @ V (FP32)
#pragma unroll
        for (int j = 0; j < 16; ++j) { o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f; }
        float tl0 = 0.0f, tl1 = 0.0f;
        for (int kt = ka; kt < te; kt += 32) {
            const int nt = min(32, te - kt);
            fg3_load_kv(kv, slot0, kh, kt, nt, warp, lane, true, s_k, s_v);
            __syncthreads();
            float s[4][4];
            fg3_scores(s, qa, s_k, lane, tig, kt, nt, v0, v1, qp0, qp1, rt0, rt1, is_swa);
            float p[4][4];
            float ls0 = 0.0f, ls1 = 0.0f;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float e0 = (s[n][0] > -1e29f) ? __expf(s[n][0] - pm0) : 0.0f;
                const float e1 = (s[n][1] > -1e29f) ? __expf(s[n][1] - pm0) : 0.0f;
                const float e2 = (s[n][2] > -1e29f) ? __expf(s[n][2] - pm1) : 0.0f;
                const float e3 = (s[n][3] > -1e29f) ? __expf(s[n][3] - pm1) : 0.0f;
                ls0 = __fadd_rn(ls0, __fadd_rn(e0, e1));
                ls1 = __fadd_rn(ls1, __fadd_rn(e2, e3));
                p[n][0] = online ? e0 : __fmul_rn(e0, inv0);
                p[n][1] = online ? e1 : __fmul_rn(e1, inv0);
                p[n][2] = online ? e2 : __fmul_rn(e2, inv1);
                p[n][3] = online ? e3 : __fmul_rn(e3, inv1);
            }
            ls0 = __fadd_rn(ls0, __shfl_xor_sync(0xFFFFFFFFu, ls0, 1)); ls0 = __fadd_rn(ls0, __shfl_xor_sync(0xFFFFFFFFu, ls0, 2));
            ls1 = __fadd_rn(ls1, __shfl_xor_sync(0xFFFFFFFFu, ls1, 1)); ls1 = __fadd_rn(ls1, __shfl_xor_sync(0xFFFFFFFFu, ls1, 2));
            tl0 = __fadd_rn(tl0, ls0); tl1 = __fadd_rn(tl1, ls1);
            const uint32_t pa0_0 = fg3_pack_bf16x2(p[0][0], p[0][1]), pa0_1 = fg3_pack_bf16x2(p[0][2], p[0][3]);
            const uint32_t pa0_2 = fg3_pack_bf16x2(p[1][0], p[1][1]), pa0_3 = fg3_pack_bf16x2(p[1][2], p[1][3]);
            const uint32_t pa1_0 = fg3_pack_bf16x2(p[2][0], p[2][1]), pa1_1 = fg3_pack_bf16x2(p[2][2], p[2][3]);
            const uint32_t pa1_2 = fg3_pack_bf16x2(p[3][0], p[3][1]), pa1_3 = fg3_pack_bf16x2(p[3][2], p[3][3]);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int d0 = j * 8;
                uint32_t vb0, vb1;
                const uint32_t v0_addr = (uint32_t)__cvta_generic_to_shared(&s_v[lane & 15][d0]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n" : "=r"(vb0), "=r"(vb1) : "r"(v0_addr));
                fg3_mma_bf16(o[j], pa0_0, pa0_1, pa0_2, pa0_3, vb0, vb1);
                if (nt > 16) {
                    const uint32_t v1_addr = (uint32_t)__cvta_generic_to_shared(&s_v[16 + (lane & 15)][d0]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n" : "=r"(vb0), "=r"(vb1) : "r"(v1_addr));
                    fg3_mma_bf16(o[j], pa1_0, pa1_1, pa1_2, pa1_3, vb0, vb1);
                }
            }
            __syncthreads();
        }
        if (online) {
            // k_ink_pf_softmax_tile_online + k_ink_pf_accum_tile: l = l * alpha + tile_l; o_acc = o_acc * alpha + O_tile (o_acc in out)
            l0 = l0 * al0 + tl0;
            l1 = l1 * al1 + tl1;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int c0 = j * 8 + 2 * tig;
                if (v0) {
                    float* po = out + ob0 + c0;
                    if (first) { po[0] = o[j][0]; po[1] = o[j][1]; }
                    else       { po[0] = po[0] * al0 + o[j][0]; po[1] = po[1] * al0 + o[j][1]; }
                }
                if (v1) {
                    float* po = out + ob1 + c0;
                    if (first) { po[0] = o[j][2]; po[1] = o[j][3]; }
                    else       { po[0] = po[0] * al1 + o[j][2]; po[1] = po[1] * al1 + o[j][3]; }
                }
            }
            first = false;
        }
        m0 = pm0; m1 = pm1;
    }

#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int c0 = j * 8 + 2 * tig;
        if (!online) {   // k_ink_pf_unpack_o_gate: v = O; v *= 1 / (1 + exp(-gate))
            if (v0) {
                float va = o[j][0], vb = o[j][1];
                if (gate_attn) { va *= 1.0f / (1.0f + __expf(-gate_attn[ob0 + c0])); vb *= 1.0f / (1.0f + __expf(-gate_attn[ob0 + c0 + 1])); }
                out[ob0 + c0] = va; out[ob0 + c0 + 1] = vb;
            }
            if (v1) {
                float va = o[j][2], vb = o[j][3];
                if (gate_attn) { va *= 1.0f / (1.0f + __expf(-gate_attn[ob1 + c0])); vb *= 1.0f / (1.0f + __expf(-gate_attn[ob1 + c0 + 1])); }
                out[ob1 + c0] = va; out[ob1 + c0 + 1] = vb;
            }
        } else {         // k_ink_pf_accum_tile, last tile: res = o_acc / l; res *= 1 / (1 + exp(-gate))
            if (v0) {
                float ra = out[ob0 + c0] / l0, rb = out[ob0 + c0 + 1] / l0;
                if (gate_attn) { ra *= 1.0f / (1.0f + __expf(-gate_attn[ob0 + c0])); rb *= 1.0f / (1.0f + __expf(-gate_attn[ob0 + c0 + 1])); }
                out[ob0 + c0] = ra; out[ob0 + c0 + 1] = rb;
            }
            if (v1) {
                float ra = out[ob1 + c0] / l1, rb = out[ob1 + c0 + 1] / l1;
                if (gate_attn) { ra *= 1.0f / (1.0f + __expf(-gate_attn[ob1 + c0])); rb *= 1.0f / (1.0f + __expf(-gate_attn[ob1 + c0 + 1])); }
                out[ob1 + c0] = ra; out[ob1 + c0 + 1] = rb;
            }
        }
    }
#else
    (void)q; (void)kv; (void)rel_table; (void)sinks; (void)gate_attn; (void)slot0; (void)p0; (void)M; (void)is_swa; (void)kv_tile; (void)out;
#endif
}

}  // namespace inkfg (ink/fg)

}  // namespace strata::ink
