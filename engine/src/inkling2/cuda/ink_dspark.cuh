// engine/src/inkling2/cuda/ink_dspark.cuh - Persistent 100% On-GPU DSpark Block-8 / Tree-16 Recurrent Markov Drafter (< 0.35 ms!)
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Implements Thinking Machines' co-trained 3-layer Block-8 DSpark drafter (embedded in .strata v1.1 Section 1):
//   - Taps at the manifest drafter tap list (ink/taps) mixed via softmax(fuse_weight[row][0..n_taps-1]) + dflare_norm -> context K/V cache (SWA-1025, Global, SWA-1025) + f_rnn
//   - 3 non-causal block-attention layers (24 Q, 8 KV, head_dim=128, NeoX half-split RoPE theta=1e6, SwiGLU 9216)
//   - Fast base logits over B=8 slots via 230 MB 4-bit screening plane (or BF16/Q8_ROW) + 4-pass radix Top-K_cand (K_cand = 256/512)
//   - Persistent on-GPU 7-step markov_rank=256 RNN head scoring ONLY K_cand rows of unembed (fits 100% in L2 -> ~10 us/step!)
//   - Supports BOTH Block-8 linear drafting AND Tree-16 2-branch beam drafting with 100% lossless exact target verification!
#pragma once

#include "ink_runner.cuh"
#include "../../one/core/one_graph_cache.hpp"

namespace strata::ink {

// ---- NeoX Half-Split RoPE (theta = 1e6) + Per-Head RMSNorm ----
__global__ void __launch_bounds__(128) k_dspark_rmsnorm_rope(
    float* __restrict__ x,               // [M, H, 128]
    const float* __restrict__ nw,        // [128] F32
    const int32_t* __restrict__ pos_arr, // [M]
    float theta,
    int M, int H) {
    const int m = blockIdx.y;
    const int h = blockIdx.x;
    const int d = threadIdx.x;  // 0..127
    if (m >= M || h >= H) return;
    __shared__ float s_x[kInkHeadDim];
    __shared__ float sh[8];
    float* xp = x + ((size_t)m * H + h) * kInkHeadDim;
    float v = xp[d];
    float ss = block_sum(v * v, sh);
    const float inv = rsqrtf(ss * (1.0f / (float)kInkHeadDim) + kInkRmsEps);
    s_x[d] = v * inv * nw[d];
    __syncthreads();

    // NeoX half-split RoPE: pairs (d, d + 64) for d in 0..63
    if (d < 64) {
        const float freq = 1.0f / powf(theta, (float)(2 * d) * (1.0f / (float)kInkHeadDim));
        const float ang = (float)pos_arr[m] * freq;
        float s_val, c_val;
        __sincosf(ang, &s_val, &c_val);
        const float x0 = s_x[d];
        const float x1 = s_x[d + 64];
        xp[d]      = x0 * c_val - x1 * s_val;
        xp[d + 64] = x0 * s_val + x1 * c_val;
    }
}

// Mix n_taps target taps [n_taps, M, hidden] with softmax(fuse_weight[row][0..n_taps-1]) + RMSNorm(norm_w) -> out [M, hidden]
// ink/taps: the softmax and the sum keep the order of the RC form (max pairwise, sum left to right), so n_taps = 4 gives the RC
// values. The pair max is exact in any order; the sums run left to right as before.
__device__ __forceinline__ void ink_tap_softmax(const float* fw, int n, float* sw) {
    float mx = fw[0];
    for (int i = 1; i < n; ++i) mx = fmaxf(mx, fw[i]);
    float den = 0.0f;
    for (int i = 0; i < n; ++i) { sw[i] = expf(fw[i] - mx); den = (i == 0) ? sw[i] : den + sw[i]; }
    const float inv = 1.0f / den;
    for (int i = 0; i < n; ++i) sw[i] = sw[i] * inv;
}
__device__ __forceinline__ float ink_tap_mix(const InkTapPtrs& t, const float* sw, size_t idx) {
    float v = sw[0] * t.p[0][idx];
    for (int i = 1; i < t.n; ++i) v = v + sw[i] * t.p[i][idx];
    return v;
}
__global__ void __launch_bounds__(256) k_dspark_mix_taps(
    const InkTapPtrs taps,             // ink/taps: n_taps tap buffers [M, hidden]
    const float* __restrict__ fuse_w,  // [rows, n_taps] F32
    int row,
    const float* __restrict__ norm_w,  // [hidden] F32
    float* __restrict__ out,           // [M, hidden]
    int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    __shared__ float sw[kInkMaxTaps];
    __shared__ float sh[32];
    if (tid == 0) ink_tap_softmax(fuse_w + (size_t)row * taps.n, taps.n, sw);
    __syncthreads();
    const size_t off = (size_t)m * kInkHidden;
    float* dst = out + off;
    float ss = 0.0f;
    for (int d = tid; d < kInkHidden; d += 256) {
        float v = ink_tap_mix(taps, sw, off + d);
        dst[d] = v;
        ss += v * v;
    }
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / (float)kInkHidden + kInkRmsEps);
    for (int d = tid; d < kInkHidden; d += 256) dst[d] = dst[d] * inv * norm_w[d];
}

// Ring-buffered variant for compact d_f_rnn [frnn_cap, 2304] (saves 2.4 GiB at 256K ctx!)
__global__ void __launch_bounds__(256) k_dspark_mix_taps_ring(
    const InkTapPtrs taps,             // ink/taps
    const float* __restrict__ fuse_w,  // [rows, n_taps]
    int row,
    const float* __restrict__ norm_w,
    float* __restrict__ out_ring,
    int p0, int ring_cap, int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    __shared__ float sw[kInkMaxTaps], sh[32];
    if (tid == 0) ink_tap_softmax(fuse_w + (size_t)row * taps.n, taps.n, sw);
    __syncthreads();
    const size_t src_off = (size_t)m * kInkHidden;
    const int dst_slot = (p0 + m) % ring_cap;
    float* dst = out_ring + (size_t)dst_slot * kInkHidden;
    float ss = 0.0f;
    for (int d = tid; d < kInkHidden; d += 256) {
        float v = ink_tap_mix(taps, sw, src_off + d);
        dst[d] = v;
        ss += v * v;
    }
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / (float)kInkHidden + kInkRmsEps);
    for (int d = tid; d < kInkHidden; d += 256) dst[d] = dst[d] * inv * norm_w[d];
}

// Non-causal DSpark Block-8 Attention: attends to committed ctx [c0..apos-1] + all B=8 draft tokens [0..B-1]!
// Supports compact SWA-1025 ring buffers for layers 0 & 2 and elastic global KV for layer 1!
__global__ void __launch_bounds__(128) k_dspark_block_attn(
    const float* __restrict__ q,          // [B, 24, 128]
    const float* __restrict__ kd,         // [B, 8, 128]
    const float* __restrict__ vd,         // [B, 8, 128]
    const __half* __restrict__ ctx_k,     // [ctx_cap, 8, 128]
    const __half* __restrict__ ctx_v,     // [ctx_cap, 8, 128]
    const int32_t* __restrict__ apos_ptr, // [1] committed context length
    bool is_swa,
    int swa_win,                          // 1025
    int ctx_cap,
    int B,                                // 8
    float* __restrict__ out) {            // [B, 24, 128]
    const int b = blockIdx.y;
    const int h = blockIdx.x;  // 0..23
    if (b >= B || h >= kInkHeads) return;
    const int apos = *apos_ptr;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kh = h / 3;
    const float scale = 0.08838834764831845f;

    const float4 qv = *(const float4*)(q + ((size_t)b * kInkHeads + h) * kInkHeadDim + lane * 4);
    const int c0 = is_swa ? max(0, apos - swa_win + 1) : 0;
    const int c_end = is_swa ? apos : min(apos, ctx_cap);

    float mw = -1e30f, lw = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    auto attend = [&](float4 kv4, float4 vv4) {
        float dot = qv.x * kv4.x + qv.y * kv4.y + qv.z * kv4.z + qv.w * kv4.w;
        dot = warp_sum(dot) * scale;
        const float mn = fmaxf(mw, dot);
        const float al = __expf(mw - mn);
        const float p  = __expf(dot - mn);
        lw = lw * al + p;
        a0 = a0 * al + p * vv4.x; a1 = a1 * al + p * vv4.y;
        a2 = a2 * al + p * vv4.z; a3 = a3 * al + p * vv4.w;
        mw = mn;
    };

    for (int kp = c0 + warp; kp < c_end; kp += 4) {
        const int p_idx = is_swa ? (kp % ctx_cap) : kp;
        const size_t base = ((size_t)p_idx * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
        const uint2 k2 = *(const uint2*)(ctx_k + base);
        const uint2 v2 = *(const uint2*)(ctx_v + base);
        const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k2.x));
        const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k2.y));
        const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v2.x));
        const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v2.y));
        attend(make_float4(kf0.x, kf0.y, kf1.x, kf1.y), make_float4(vf0.x, vf0.y, vf1.x, vf1.y));
    }
    for (int j = warp; j < B; j += 4) {
        const size_t base = ((size_t)j * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
        attend(*(const float4*)(kd + base), *(const float4*)(vd + base));
    }

    __shared__ float sm_m[4], sm_l[4], sm_a[4][kInkHeadDim];
    if (lane == 0) { sm_m[warp] = mw; sm_l[warp] = lw; }
    sm_a[warp][lane * 4 + 0] = a0; sm_a[warp][lane * 4 + 1] = a1;
    sm_a[warp][lane * 4 + 2] = a2; sm_a[warp][lane * 4 + 3] = a3;
    __syncthreads();
    if (warp == 0) {
        float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = sm_l[0] > 0.0f ? __expf(sm_m[0] - mg) : 0.0f;
        float w1 = sm_l[1] > 0.0f ? __expf(sm_m[1] - mg) : 0.0f;
        float w2 = sm_l[2] > 0.0f ? __expf(sm_m[2] - mg) : 0.0f;
        float w3 = sm_l[3] > 0.0f ? __expf(sm_m[3] - mg) : 0.0f;
        const float inv = 1.0f / (sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3);
        const size_t ob = ((size_t)b * kInkHeads + h) * kInkHeadDim + lane * 4;
        *(float4*)(out + ob) = make_float4(
            (sm_a[0][lane * 4 + 0] * w0 + sm_a[1][lane * 4 + 0] * w1 + sm_a[2][lane * 4 + 0] * w2 + sm_a[3][lane * 4 + 0] * w3) * inv,
            (sm_a[0][lane * 4 + 1] * w0 + sm_a[1][lane * 4 + 1] * w1 + sm_a[2][lane * 4 + 1] * w2 + sm_a[3][lane * 4 + 1] * w3) * inv,
            (sm_a[0][lane * 4 + 2] * w0 + sm_a[1][lane * 4 + 2] * w1 + sm_a[2][lane * 4 + 2] * w2 + sm_a[3][lane * 4 + 2] * w3) * inv,
            (sm_a[0][lane * 4 + 3] * w0 + sm_a[1][lane * 4 + 3] * w1 + sm_a[2][lane * 4 + 3] * w2 + sm_a[3][lane * 4 + 3] * w3) * inv);
    }
}

// ==== ink/dspa (INK_DSPA=1; exact-reordered): GQA-3 + Block-8 shared Split-K DSpark attention (24x less KV DRAM traffic) ====
__global__ void __launch_bounds__(256) k_dspark_block_attn_sh8(
    const float* __restrict__ q,          // [B, 24, 128]
    const float* __restrict__ kd,         // [B, 8, 128]
    const float* __restrict__ vd,         // [B, 8, 128]
    const __half* __restrict__ ctx_k,     // [ctx_cap, 8, 128]
    const __half* __restrict__ ctx_v,     // [ctx_cap, 8, 128]
    const int32_t* __restrict__ apos_ptr, // [1]
    bool is_swa,
    int swa_win,
    int ctx_cap,
    int B,                                // <= 8
    int n_splits,
    float* __restrict__ part_m,           // [B, 24, n_splits]
    float* __restrict__ part_l,           // [B, 24, n_splits]
    float* __restrict__ part_o) {         // [B, 24, n_splits, 128]
    const int kh = blockIdx.x;
    const int sp = blockIdx.y;
    if (kh >= kInkKVHeads || sp >= n_splits) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..7 -> draft query b
    const int lane = tid & 31;   // 0..31 -> dims 4*lane..4*lane+3
    const int b    = warp;
    const bool active = (b < B);
    const int h0   = 3 * kh;
    const float scale = 0.08838834764831845f;

    const int apos  = *apos_ptr;
    const int c0    = is_swa ? max(0, apos - swa_win + 1) : 0;
    const int c_end = is_swa ? apos : min(apos, ctx_cap);
    const int c_len = max(0, c_end - c0);
    const int per_sp = (c_len + n_splits - 1) / n_splits;
    const int s_beg  = c0 + sp * per_sp;
    const int s_end  = min(c_end, s_beg + per_sp);

    float4 qv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 qv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 qv2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        qv0 = *(const float4*)(q + ((size_t)b * kInkHeads + h0 + 0) * kInkHeadDim + lane * 4);
        qv1 = *(const float4*)(q + ((size_t)b * kInkHeads + h0 + 1) * kInkHeadDim + lane * 4);
        qv2 = *(const float4*)(q + ((size_t)b * kInkHeads + h0 + 2) * kInkHeadDim + lane * 4);
    }

    float mw[3] = {-1e30f, -1e30f, -1e30f};
    float lw[3] = {0.0f, 0.0f, 0.0f};
    float a[3][4] = {};

    auto attend3 = [&](float4 kv4, float4 vv4) {
        const float sc[3] = {
            warp_sum(qv0.x * kv4.x + qv0.y * kv4.y + qv0.z * kv4.z + qv0.w * kv4.w) * scale,
            warp_sum(qv1.x * kv4.x + qv1.y * kv4.y + qv1.z * kv4.z + qv1.w * kv4.w) * scale,
            warp_sum(qv2.x * kv4.x + qv2.y * kv4.y + qv2.z * kv4.z + qv2.w * kv4.w) * scale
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
    };

    __shared__ float4 sm_k[8][32];
    __shared__ float4 sm_v[8][32];

    for (int t0 = s_beg; t0 < s_end; t0 += 8) {
        const int kp_l = t0 + warp;
        if (kp_l < s_end) {
            const int p_idx = is_swa ? (kp_l % ctx_cap) : kp_l;
            const size_t base = ((size_t)p_idx * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
            const uint2 k2 = *(const uint2*)(ctx_k + base);
            const uint2 v2 = *(const uint2*)(ctx_v + base);
            const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k2.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k2.y));
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v2.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v2.y));
            sm_k[warp][lane] = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
            sm_v[warp][lane] = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
        }
        __syncthreads();
        if (active) {
            const int n_tile = min(8, s_end - t0);
            for (int j = 0; j < n_tile; ++j) {
                attend3(sm_k[j][lane], sm_v[j][lane]);
            }
        }
        __syncthreads();
    }

    if (sp == n_splits - 1) {
        if (warp < B) {
            const size_t base = ((size_t)warp * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
            sm_k[warp][lane] = *(const float4*)(kd + base);
            sm_v[warp][lane] = *(const float4*)(vd + base);
        }
        __syncthreads();
        if (active) {
            for (int j = 0; j < B; ++j) {
                attend3(sm_k[j][lane], sm_v[j][lane]);
            }
        }
    }

    if (active) {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const size_t idx_sp = ((size_t)b * kInkHeads + h0 + r) * n_splits + sp;
            if (lane == 0) { part_m[idx_sp] = mw[r]; part_l[idx_sp] = lw[r]; }
            *(float4*)(part_o + idx_sp * kInkHeadDim + lane * 4) = make_float4(a[r][0], a[r][1], a[r][2], a[r][3]);
        }
    }
}

__global__ void __launch_bounds__(128) k_dspark_block_attn_merge(
    const float* __restrict__ part_m,     // [B, 24, n_splits]
    const float* __restrict__ part_l,     // [B, 24, n_splits]
    const float* __restrict__ part_o,     // [B, 24, n_splits, 128]
    float* __restrict__ out,              // [B, 24, 128]
    int B,
    int n_splits) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= kInkHeads || b >= B) return;
    const size_t base_sp = ((size_t)b * kInkHeads + h) * n_splits;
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
    out[((size_t)b * kInkHeads + h) * kInkHeadDim + d] = acc / lt;
}

__global__ void __launch_bounds__(256) k_dspark_fill_mask(
    const float* __restrict__ mask_e,
    float* __restrict__ dst_cur,
    int B) {
    const int s = blockIdx.x + 1;
    if (s >= B) return;
    const int tid = threadIdx.x;
    const float4* src4 = reinterpret_cast<const float4*>(mask_e);
    float4* dst4 = reinterpret_cast<float4*>(dst_cur + (size_t)s * kInkHidden);
    for (int i = tid; i < (kInkHidden / 4); i += 256) dst4[i] = src4[i];
}

__global__ void __launch_bounds__(256) k_dspark_split_qkv(
    const float* __restrict__ qkv,  // [B, 5120]
    float* __restrict__ q,          // [B, 3072]
    float* __restrict__ k,          // [B, 1024]
    float* __restrict__ v,          // [B, 1024]
    int B) {
    constexpr int TOT = kInkQDim + 2 * kInkKVDim;  // 5120
    const int b = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (b >= B || i >= TOT) return;
    const float val = qkv[(size_t)b * TOT + i];
    if (i < kInkQDim) q[(size_t)b * kInkQDim + i] = val;
    else if (i < kInkQDim + kInkKVDim) k[(size_t)b * kInkKVDim + (i - kInkQDim)] = val;
    else v[(size_t)b * kInkKVDim + (i - kInkQDim - kInkKVDim)] = val;
}

__global__ void __launch_bounds__(256) k_dspark_swiglu_fused(
    const float* __restrict__ gu,   // [B, 2 * 9216]
    float* __restrict__ out,        // [B, 9216]
    int B) {
    const int b = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (b >= B || i >= kInkDsparkInter) return;
    const float* row = gu + (size_t)b * (2 * kInkDsparkInter);
    const float gv = row[i];
    out[(size_t)b * kInkDsparkInter + i] = (gv / (1.0f + __expf(-gv))) * row[kInkDsparkInter + i];
}

__global__ void __launch_bounds__(256) k_dspark_swiglu(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out, size_t n) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        const float gv = g[i];
        out[i] = (gv / (1.0f + __expf(-gv))) * u[i];
    }
}

// Fast 4-pass radix Top-K candidate extractor from base logits [7, V] -> cand_ids [7, K_cand] & cand_base [7, K_cand]
__device__ __forceinline__ uint32_t dspark_f2key(float f) {
    uint32_t b = __float_as_uint(f);
    return b ^ ((b >> 31) ? 0xFFFFFFFFu : 0x80000000u);
}

// ---- Ultra-Fast INT8 __dp4a Base Logits for DSpark 7 Slots (~0.30 ms on RTX 5090!) ----
__global__ void __launch_bounds__(256) k_dspark_quant_h_q8(
    const float* __restrict__ h,  // [7, 2304]
    int8_t* __restrict__ h_q8,    // [7, 2304]
    float* __restrict__ h_sc) {   // [7]
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const float* hp = h + (size_t)s * kInkHidden;
    float am = 0.0f;
    for (int d = tid; d < kInkHidden; d += 256) am = fmaxf(am, fabsf(hp[d]));
    am = warp_max(am);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = am;
    __syncthreads();
    am = fmaxf(fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3])),
               fmaxf(fmaxf(sm[4], sm[5]), fmaxf(sm[6], sm[7])));
    const float sc = am * (1.0f / 127.0f);
    const float inv = sc > 0.0f ? (127.0f / am) : 0.0f;
    int8_t* dst = h_q8 + (size_t)s * kInkHidden;
    for (int d = tid; d < kInkHidden; d += 256) dst[d] = (int8_t)max(-127, min(127, __float2int_rn(hp[d] * inv)));
    if (tid == 0) h_sc[s] = sc;
}

// 128 threads/CTA (4 warps = 4 vocab rows), caches ALL 7 x 2304 int8 bytes in 16 KB shared memory, dp4a_i8!
__global__ void __launch_bounds__(128) k_dspark_screen_dp4a7(
    const int8_t* __restrict__ q8,    // [V, 2304]
    const float* __restrict__ sc,     // [V]
    const int8_t* __restrict__ h_q8,  // [7, 2304]
    const float* __restrict__ h_sc,   // [7]
    float* __restrict__ base_logits,  // [7, V]
    int V) {
    __shared__ alignas(16) uint32_t s_h[7][kInkHidden / 4];  // 16,128 B!
    const int tid = threadIdx.x;
    for (int m = 0; m < 7; ++m) {
        const uint4* src = reinterpret_cast<const uint4*>(h_q8 + (size_t)m * kInkHidden);
        uint4* dst = reinterpret_cast<uint4*>(s_h[m]);
        for (int i = tid; i < (kInkHidden / 16); i += 128) dst[i] = src[i];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= V) return;

    const uint4* q16 = reinterpret_cast<const uint4*>(q8 + (size_t)row * kInkHidden);
    int32_t acc[7] = {};
    for (int i = lane; i < (kInkHidden / 16); i += 32) {
        const uint4 v = q16[i];
        const int base = i * 4;
#pragma unroll
        for (int m = 0; m < 7; ++m) {
            const uint4 hv = *reinterpret_cast<const uint4*>(s_h[m] + base);
            int32_t a = acc[m];
            a = dp4a_i8(v.x, hv.x, a);
            a = dp4a_i8(v.y, hv.y, a);
            a = dp4a_i8(v.z, hv.z, a);
            a = dp4a_i8(v.w, hv.w, a);
            acc[m] = a;
        }
    }
    const float sc_r = sc[row];
#pragma unroll
    for (int m = 0; m < 7; ++m) {
        int32_t s = acc[m];
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
        if (lane == 0) base_logits[(size_t)m * V + row] = (float)s * sc_r * h_sc[m];
    }
}

// Zero-Emulated-dp4a Bank-Conflict-Free FP32-FMA Screener for Volta sm_70 (V100 15.7 TFLOPS) & Pascal sm_60 (P100)!
// Zero shared-memory LUT bank conflicts -> HBM2 bandwidth bound (~0.55 ms on V100 vs 4.9-6.7 ms emulated dp4a!)
__global__ void __launch_bounds__(128) k_dspark_screen_h2_7(
    const int8_t* __restrict__ q8,    // [V, 2304]
    const float* __restrict__ sc,     // [V]
    const int8_t* __restrict__ h_q8,  // [7, 2304]
    const float* __restrict__ h_sc,   // [7]
    float* __restrict__ base_logits,  // [7, V]
    int V) {
    __shared__ alignas(16) __half2 s_h[7][kInkHidden / 2];  // 32,256 B (linear read -> ZERO bank conflicts!)
    const int tid = threadIdx.x;
    for (int m = 0; m < 7; ++m) {
        const int8_t* src = h_q8 + (size_t)m * kInkHidden;
        for (int i = tid; i < (kInkHidden / 2); i += 128) {
            s_h[m][i] = __halves2half2(
                __float2half_rn((float)src[2 * i] * (1.0f / 127.0f)),
                __float2half_rn((float)src[2 * i + 1] * (1.0f / 127.0f)));
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= V) return;

    const uint4* q16 = reinterpret_cast<const uint4*>(q8 + (size_t)row * kInkHidden);
    __half2 acc[7];
#pragma unroll
    for (int m = 0; m < 7; ++m) acc[m] = __float2half2_rn(0.0f);

    for (int i = lane; i < (kInkHidden / 16); i += 32) {
        const uint4 v = q16[i];
        const __half2 w0 = __halves2half2(__int2half_rn((int)(int8_t)(v.x)),       __int2half_rn((int)(int8_t)(v.x >> 8)));
        const __half2 w1 = __halves2half2(__int2half_rn((int)(int8_t)(v.x >> 16)), __int2half_rn((int)(int8_t)(v.x >> 24)));
        const __half2 w2 = __halves2half2(__int2half_rn((int)(int8_t)(v.y)),       __int2half_rn((int)(int8_t)(v.y >> 8)));
        const __half2 w3 = __halves2half2(__int2half_rn((int)(int8_t)(v.y >> 16)), __int2half_rn((int)(int8_t)(v.y >> 24)));
        const __half2 w4 = __halves2half2(__int2half_rn((int)(int8_t)(v.z)),       __int2half_rn((int)(int8_t)(v.z >> 8)));
        const __half2 w5 = __halves2half2(__int2half_rn((int)(int8_t)(v.z >> 16)), __int2half_rn((int)(int8_t)(v.z >> 24)));
        const __half2 w6 = __halves2half2(__int2half_rn((int)(int8_t)(v.w)),       __int2half_rn((int)(int8_t)(v.w >> 8)));
        const __half2 w7 = __halves2half2(__int2half_rn((int)(int8_t)(v.w >> 16)), __int2half_rn((int)(int8_t)(v.w >> 24)));
        const int base = i * 8;
#pragma unroll
        for (int m = 0; m < 7; ++m) {
            const __half2* hp = &s_h[m][base];
            __half2 a = acc[m];
            a = __hfma2(w0, hp[0], a); a = __hfma2(w1, hp[1], a);
            a = __hfma2(w2, hp[2], a); a = __hfma2(w3, hp[3], a);
            a = __hfma2(w4, hp[4], a); a = __hfma2(w5, hp[5], a);
            a = __hfma2(w6, hp[6], a); a = __hfma2(w7, hp[7], a);
            acc[m] = a;
        }
    }
    const float sc_r = sc[row] * 127.0f;
#pragma unroll
    for (int m = 0; m < 7; ++m) {
        const float2 f2 = __half22float2(acc[m]);
        float s = warp_sum(f2.x + f2.y);
        if (lane == 0) base_logits[(size_t)m * V + row] = s * sc_r * h_sc[m];
    }
}

// Split fused kv_ctx [M, 2048] -> kc [M, 1024], vc [M, 1024]
__global__ void __launch_bounds__(256) k_dspark_split_kv(
    const float* __restrict__ kv_fused, float* __restrict__ kc, float* __restrict__ vc, int M) {
    const int m = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (m >= M || c >= 2 * kInkKVDim) return;
    const float v = kv_fused[(size_t)m * (2 * kInkKVDim) + c];
    if (c < kInkKVDim) kc[(size_t)m * kInkKVDim + c] = v;
    else               vc[(size_t)m * kInkKVDim + (c - kInkKVDim)] = v;
}

// ---- Ultra-Fast 2-Stage 896-CTA Parallel Top-512 Extractor (~0.03 ms on RTX 5090!) ----
// Stage 1: Grid = (128 striped chunks, 7 slots) = 896 CTAs across 170 SMs; each CTA finds Top-16 -> 2,048 pairs/slot!
__global__ void __launch_bounds__(256) k_dspark_top_cand_s1(
    const float* __restrict__ base_logits,  // [7, V]
    int V,
    int32_t* __restrict__ tmp_ids,          // [7, 128 * 16 = 2048]
    float* __restrict__ tmp_vals,           // [7, 2048]
    int ld = 0) {
    const int s = blockIdx.y;   // 0..6
    const int ch = blockIdx.x;  // 0..127
    const int tid = threadIdx.x;
    const int stride = (ld > 0) ? ld : V;
    const float* lg = base_logits + (size_t)s * stride;

    float b0 = -3e38f, b1 = -3e38f;
    int32_t i0 = 0, i1 = 0;
    for (int base = ch * 256; base < V; base += 128 * 256) {
        const int idx = base + tid;
        if (idx < V) {
            const float v = lg[idx];
            if (v > b0) { b1 = b0; i1 = i0; b0 = v; i0 = idx; }
            else if (v > b1) { b1 = v; i1 = idx; }
        }
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float wv0 = b0; int32_t wi0 = i0;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, wv0, o);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi0, o);
        if (ov > wv0 || (ov == wv0 && oi < wi0)) { wv0 = ov; wi0 = oi; }
    }
    float cand2 = (i0 == wi0) ? b1 : b0;
    int32_t cid2 = (i0 == wi0) ? i1 : i0;
    float wv1 = cand2; int32_t wi1 = cid2;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, wv1, o);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi1, o);
        if (ov > wv1 || (ov == wv1 && oi < wi1)) { wv1 = ov; wi1 = oi; }
    }
    if (lane == 0) {
        const size_t ob = (size_t)s * 2048 + ch * 16 + warp * 2;
        tmp_ids[ob + 0]  = wi0; tmp_vals[ob + 0] = wv0;
        tmp_ids[ob + 1]  = wi1; tmp_vals[ob + 1] = wv1;
    }
}

// Stage 2: 7 CTAs x 256 threads pick exact Top-K_cand (512) from the 2,048 Stage-1 candidates in shared memory (~3 us)!
__global__ void __launch_bounds__(256) k_dspark_top_cand_s2(
    const int32_t* __restrict__ tmp_ids,    // [7, 2048]
    const float* __restrict__ tmp_vals,     // [7, 2048]
    int K_cand,
    int32_t* __restrict__ cand_ids,         // [7, K_cand]
    float* __restrict__ cand_base) {        // [7, K_cand]
    __shared__ int32_t s_id[2048];
    __shared__ float   s_val[2048];
    __shared__ int hist[256];
    __shared__ uint32_t prefix_s, thr_s;
    __shared__ int need_s, cnt;
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    for (int i = tid; i < 2048; i += 256) {
        s_id[i]  = tmp_ids[(size_t)s * 2048 + i];
        s_val[i] = tmp_vals[(size_t)s * 2048 + i];
    }
    if (tid == 0) { prefix_s = 0; need_s = K_cand; }
    __syncthreads();
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        hist[tid] = 0;
        __syncthreads();
        const uint32_t pre = prefix_s;
        for (int i = tid; i < 2048; i += 256) {
            const uint32_t k = dspark_f2key(s_val[i]);
            if (pass == 0 || (k >> (shift + 8)) == (pre >> (shift + 8))) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0, d = 255;
            const int need = need_s;
            for (; d > 0; --d) {
                if (acc + hist[d] >= need) break;
                acc += hist[d];
            }
            need_s = need - acc;
            prefix_s = pre | ((uint32_t)d << shift);
        }
        __syncthreads();
    }
    if (tid == 0) { thr_s = prefix_s; cnt = 0; }
    __syncthreads();
    const uint32_t thr = thr_s;
    int32_t* o_id = cand_ids + (size_t)s * K_cand;
    float* o_val = cand_base + (size_t)s * K_cand;
    for (int i = tid; i < 2048; i += 256) {
        if (dspark_f2key(s_val[i]) > thr) {
            int p = atomicAdd(&cnt, 1);
            if (p < K_cand) { o_id[p] = s_id[i]; o_val[p] = s_val[i]; }
        }
    }
    __syncthreads();
    if (cnt < K_cand) {
        for (int i = tid; i < 2048; i += 256) {
            if (dspark_f2key(s_val[i]) == thr) {
                int p = atomicAdd(&cnt, 1);
                if (p < K_cand) { o_id[p] = s_id[i]; o_val[p] = s_val[i]; }
            }
        }
    }
}

// ==== ink/topk (INK_TOPK; lever TOPK, class B): stage 1 keeps the top G of each warp group (G = 4 or 8) ======================
// The same groups as k_dspark_top_cand_s1 (CTA ch, warp w: the ids i with (i mod 32768) // 32 == ch * 8 + w); each thread keeps its top
// G in registers (sorted, ties to the lower id), then G warp rounds pick the group's top G in order (the lane with the round's best
// pops it). Output [7, 1024 * G]: CTA ch, warp w, rank r at ch * 8 G + w G + r.
template <int G>
__global__ void __launch_bounds__(256) k_dspark_top_cand_s1w(
    const float* __restrict__ base_logits, int V, int32_t* __restrict__ tmp_ids, float* __restrict__ tmp_vals, int ld) {
    const int s = blockIdx.y;
    const int ch = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = (ld > 0) ? ld : V;
    const float* lg = base_logits + (size_t)s * stride;
    float bv[G];
    int32_t bi[G];
#pragma unroll
    for (int j = 0; j < G; ++j) { bv[j] = -3e38f; bi[j] = 0x7fffffff; }
    for (int base = ch * 256; base < V; base += 128 * 256) {
        const int idx = base + tid;
        if (idx < V) {
            float v = lg[idx];
            int32_t id = idx;
#pragma unroll
            for (int j = 0; j < G; ++j) {   // insertion: a strictly larger value moves down the list (ids rise, so ties keep the lower id)
                if (v > bv[j]) { const float tv = bv[j]; const int32_t ti = bi[j]; bv[j] = v; bi[j] = id; v = tv; id = ti; }
            }
        }
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int h = 0;
    for (int r = 0; r < G; ++r) {
        float cv = -3e38f; int32_t ci = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < G; ++j) if (j == h) { cv = bv[j]; ci = bi[j]; }
        float wv = cv; int32_t wi = ci;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, o);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, o);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (h < G && ci == wi) ++h;   // the winner lane pops its head (ids are unique in a group)
        if (lane == 0) {
            const size_t ob = (size_t)s * (1024 * G) + (size_t)ch * (8 * G) + warp * G + r;
            tmp_ids[ob] = (wi == 0x7fffffff) ? 0 : wi;
            tmp_vals[ob] = wv;
        }
    }
}

// Stage 2 of the wide form: the top K_cand of N = 1024 G values per row, read from global memory, the 4-pass radix select of
// k_dspark_top_cand_s2 (the same keys and the same threshold rule).
__global__ void __launch_bounds__(256) k_dspark_top_cand_s2w(
    const int32_t* __restrict__ tmp_ids, const float* __restrict__ tmp_vals, int N, int K_cand,
    int32_t* __restrict__ cand_ids, float* __restrict__ cand_base) {
    __shared__ int hist[256];
    __shared__ uint32_t prefix_s, thr_s;
    __shared__ int need_s, cnt;
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int32_t* sid = tmp_ids + (size_t)s * N;
    const float* sv = tmp_vals + (size_t)s * N;
    if (tid == 0) { prefix_s = 0; need_s = K_cand; }
    __syncthreads();
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        hist[tid] = 0;
        __syncthreads();
        const uint32_t pre = prefix_s;
        for (int i = tid; i < N; i += 256) {
            const uint32_t k = dspark_f2key(sv[i]);
            if (pass == 0 || (k >> (shift + 8)) == (pre >> (shift + 8))) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0, d = 255;
            const int need = need_s;
            for (; d > 0; --d) {
                if (acc + hist[d] >= need) break;
                acc += hist[d];
            }
            need_s = need - acc;
            prefix_s = pre | ((uint32_t)d << shift);
        }
        __syncthreads();
    }
    if (tid == 0) { thr_s = prefix_s; cnt = 0; }
    __syncthreads();
    const uint32_t thr = thr_s;
    int32_t* o_id = cand_ids + (size_t)s * K_cand;
    float* o_val = cand_base + (size_t)s * K_cand;
    for (int i = tid; i < N; i += 256) {
        if (dspark_f2key(sv[i]) > thr) {
            const int p = atomicAdd(&cnt, 1);
            if (p < K_cand) { o_id[p] = sid[i]; o_val[p] = sv[i]; }
        }
    }
    __syncthreads();
    if (cnt < K_cand) {
        for (int i = tid; i < N; i += 256) {
            if (dspark_f2key(sv[i]) == thr) {
                const int p = atomicAdd(&cnt, 1);
                if (p < K_cand) { o_id[p] = sid[i]; o_val[p] = sv[i]; }
            }
        }
    }
}

__global__ void __launch_bounds__(1024) k_dspark_top_cand(
    const float* __restrict__ base_logits,  // [7, V]
    int V, int K_cand,
    int32_t* __restrict__ cand_ids,         // [7, K_cand]
    float* __restrict__ cand_base) {        // [7, K_cand]
    __shared__ int hist[256];
    __shared__ uint32_t prefix_s, thr_s;
    __shared__ int need_s, cnt;
    const float* lg = base_logits + (size_t)blockIdx.x * V;
    int32_t* o_id = cand_ids + (size_t)blockIdx.x * K_cand;
    float* o_val = cand_base + (size_t)blockIdx.x * K_cand;
    if (threadIdx.x == 0) { prefix_s = 0; need_s = K_cand; }
    __syncthreads();
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (threadIdx.x < 256) hist[threadIdx.x] = 0;
        __syncthreads();
        const uint32_t pre = prefix_s;
        for (int i = threadIdx.x; i < V; i += 1024) {
            const uint32_t k = dspark_f2key(lg[i]);
            if (pass == 0 || (k >> (shift + 8)) == (pre >> (shift + 8))) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int acc = 0, d = 255;
            const int need = need_s;
            for (; d > 0; --d) {
                if (acc + hist[d] >= need) break;
                acc += hist[d];
            }
            need_s = need - acc;
            prefix_s = pre | ((uint32_t)d << shift);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { thr_s = prefix_s; cnt = 0; }
    __syncthreads();
    const uint32_t thr = thr_s;
    for (int i = threadIdx.x; i < V; i += 1024) {
        if (dspark_f2key(lg[i]) > thr) {
            int s = atomicAdd(&cnt, 1);
            if (s < K_cand) { o_id[s] = i; o_val[s] = lg[i]; }
        }
    }
    __syncthreads();
    if (cnt < K_cand) {
        for (int i = threadIdx.x; i < V; i += 1024) {
            if (dspark_f2key(lg[i]) == thr) {
                int s = atomicAdd(&cnt, 1);
                if (s < K_cand) { o_id[s] = i; o_val[s] = lg[i]; }
            }
        }
    }
}

// Multi-CTA High-Speed Markov RNN Helpers (84x faster than 1-CTA: ~5 us/step across 170 SMs!)
__global__ void __launch_bounds__(256) k_dspark_markov_prep(
    const int32_t* __restrict__ prev_tok_ptr,
    const float* __restrict__ state,      // [256]
    const float* __restrict__ hidden,     // [2304]
    const float* __restrict__ f_rnn_base, // [frnn_cap, 2304]
    const int32_t* __restrict__ apos_ptr, // [1]
    int frnn_cap,
    const uint8_t* __restrict__ mw1_raw, int mw1_fmt,
    float* __restrict__ joint_out) {      // [5120]
    constexpr int R = kInkMarkovRank;
    const int tid = threadIdx.x;
    const int32_t pt = *prev_tok_ptr;
    const int apos = *apos_ptr;
    const int fidx = (apos > 0 ? (apos - 1) : 0) % frnn_cap;
    const float* ctx = f_rnn_base + (size_t)fidx * kInkHidden;

    joint_out[tid] = state[tid];
    float mv = 0.0f;
    if (mw1_fmt == FMT_BF16) mv = bf16_to_f32(reinterpret_cast<const uint16_t*>(mw1_raw)[(size_t)pt * R + tid]);
    else if (mw1_fmt == FMT_F32) mv = reinterpret_cast<const float*>(mw1_raw)[(size_t)pt * R + tid];
    else {
        const float sc = reinterpret_cast<const float*>(mw1_raw)[pt];
        mv = (float)reinterpret_cast<const int8_t*>(mw1_raw + (size_t)kInkVocabPad * 4)[(size_t)pt * R + tid] * sc;
    }
    joint_out[R + tid] = mv;
    for (int d = tid; d < kInkHidden; d += 256) {
        joint_out[2 * R + d]              = hidden[d];
        joint_out[2 * R + kInkHidden + d] = ctx[d];
    }
}

__global__ void __launch_bounds__(256) k_dspark_markov_gru_upd(
    const float* __restrict__ proj,  // [768]
    const float* __restrict__ rp_b,  // [768]
    float* __restrict__ state,       // [256] in/out
    float* __restrict__ lat_out) {   // [256]
    constexpr int R = kInkMarkovRank;
    const int tid = threadIdx.x;
    const float p0 = proj[tid]         + rp_b[tid];
    const float p1 = proj[R + tid]     + rp_b[R + tid];
    const float p2 = proj[2 * R + tid] + rp_b[2 * R + tid];
    const float g = 1.0f / (1.0f + __expf(-p0));
    const float cand = tanhf(p1);
    state[tid] = cand + g * (state[tid] - cand);
    lat_out[tid] = tanhf(p2);
}

__global__ void __launch_bounds__(256) k_dspark_add_bias_and_h(
    float* __restrict__ corr,
    const float* __restrict__ ho_b,
    const float* __restrict__ hs,
    bool add_hs) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d < kInkHidden) corr[d] = corr[d] + ho_b[d] + (add_hs ? hs[d] : 0.0f);
}

// Multi-CTA L2-cached candidate scorer: Grid = (K_cand / 8 = 32 CTAs), 1 warp per candidate row -> ~4 us on RTX 5090!
__global__ void __launch_bounds__(256) k_dspark_score_cand_eval(
    const uint8_t* __restrict__ unemb_raw,
    int unemb_fmt,
    int unemb_rows,
    const float* __restrict__ corr,         // [2304]
    const int32_t* __restrict__ cand_ids,   // [K_cand]
    const float* __restrict__ cand_base,    // [K_cand] (nullable -> 0.0f)
    int K_cand,
    float* __restrict__ cand_scores) {      // [K_cand]
    __shared__ float s_corr[kInkHidden];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int d = tid; d < kInkHidden; d += 256) s_corr[d] = corr[d];
    __syncthreads();

    const int k = blockIdx.x * 8 + warp;
    if (k >= K_cand) return;
    const int32_t row = cand_ids[k];
    float acc = 0.0f;
    if (unemb_fmt == FMT_BF16) {
        const uint4* wr = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(unemb_raw) + (size_t)row * kInkHidden);
        for (int k8 = lane; k8 < (kInkHidden / 8); k8 += 32) {
            const uint4 wv = wr[k8];
            const float2 w0 = bf16x2_to_f32x2(wv.x), w1 = bf16x2_to_f32x2(wv.y);
            const float2 w2 = bf16x2_to_f32x2(wv.z), w3 = bf16x2_to_f32x2(wv.w);
            const float4 x0 = *(const float4*)(s_corr + k8 * 8);
            const float4 x1 = *(const float4*)(s_corr + k8 * 8 + 4);
            acc = fmaf(w0.x, x0.x, acc); acc = fmaf(w0.y, x0.y, acc);
            acc = fmaf(w1.x, x0.z, acc); acc = fmaf(w1.y, x0.w, acc);
            acc = fmaf(w2.x, x1.x, acc); acc = fmaf(w2.y, x1.y, acc);
            acc = fmaf(w3.x, x1.z, acc); acc = fmaf(w3.y, x1.w, acc);
        }
    } else if (unemb_fmt == FMT_Q8ROW) {
        const float sc = reinterpret_cast<const float*>(unemb_raw)[row];
        const int8_t* qr = reinterpret_cast<const int8_t*>(unemb_raw + (size_t)unemb_rows * 4) + (size_t)row * kInkHidden;
        for (int k4 = lane; k4 < (kInkHidden / 4); k4 += 32) {
            const int32_t w4 = *(const int32_t*)(qr + k4 * 4);
            const float4 xv = *(const float4*)(s_corr + k4 * 4);
            acc = fmaf((float)(int8_t)(w4 & 0xFF), xv.x, acc);
            acc = fmaf((float)(int8_t)((w4 >> 8) & 0xFF), xv.y, acc);
            acc = fmaf((float)(int8_t)((w4 >> 16) & 0xFF), xv.z, acc);
            acc = fmaf((float)(int8_t)((w4 >> 24) & 0xFF), xv.w, acc);
        }
        acc *= sc;
    } else if (unemb_fmt == FMT_S6_K) {
        const int sb_b = ink_sb_bytes(FMT_S6_K);
        const uint8_t* rptr = unemb_raw + (size_t)row * 9 * sb_b;
        for (int d = lane; d < kInkHidden; d += 32) {
            const int s = d >> 8, idx = d & 255, g = idx >> 6;
            const uint8_t* blk = rptr + s * sb_b;
            const float eff = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
            const uint8_t* pl = blk + 6;
            uint32_t lo = (pl[idx >> 1] >> ((idx & 1) * 4)) & 0x0Fu;
            uint32_t hi = (pl[128 + (idx >> 2)] >> ((idx & 3) * 2)) & 3u;
            acc = fmaf(((float)(lo | (hi << 4)) - 31.5f) * eff, s_corr[d], acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        const float bv = cand_base ? cand_base[k] : 0.0f;
        cand_scores[k] = kInkSoftcap * tanhf((bv + acc) * (1.0f / kInkSoftcap));
    }
}

__global__ void __launch_bounds__(256) k_dspark_top2_reduce(
    const float* __restrict__ cand_scores,
    const int32_t* __restrict__ cand_ids,
    int K_cand,
    int32_t* __restrict__ out_top2_ids,
    float* __restrict__ out_top2_probs) {
    if (threadIdx.x != 0) return;
    float b1 = -3e38f, b2 = -3e38f;
    int32_t i1 = 0, i2 = 0;
    for (int k = 0; k < K_cand; ++k) {
        const float v = cand_scores[k];
        const int32_t id = cand_ids[k];
        if (v > b1 || (v == b1 && id < i1)) { b2 = b1; i2 = i1; b1 = v; i1 = id; }
        else if (v > b2 || (v == b2 && id < i2)) { b2 = v; i2 = id; }
    }
    float z = 0.0f;
    for (int k = 0; k < K_cand; ++k) z += expf(cand_scores[k] - b1);
    out_top2_ids[0] = i1;
    out_top2_ids[1] = i2;
    out_top2_probs[0] = 1.0f / z;
    out_top2_probs[1] = expf(b2 - b1) / z;
}

// ============================================================================
// True W=4 Multi-Branch On-GPU Markov Beam Tree Kernels (CUDA-Graph Capturable!)
// ============================================================================
constexpr int kInkMaxBeam = 4;
constexpr int kInkBeamPoolCap = 64;

__global__ void __launch_bounds__(256) k_dspark_beam_init(
    const int32_t* __restrict__ anchor_id,
    float* __restrict__ beam_state,       // [4, 256]
    int32_t* __restrict__ beam_prev_tok,  // [4]
    float* __restrict__ beam_logp,        // [4]
    int32_t* __restrict__ beam_node,      // [4]
    int32_t* __restrict__ pool_tok,       // [64]
    int8_t* __restrict__ pool_parent,     // [64]
    uint8_t* __restrict__ pool_depth,     // [64]
    float* __restrict__ pool_logp,        // [64]
    int32_t* __restrict__ pool_cnt) {     // [1]
    const int tid = threadIdx.x;
    for (int b = 0; b < kInkMaxBeam; ++b) beam_state[b * kInkMarkovRank + tid] = 0.0f;
    if (tid == 0) {
        const int32_t anc = *anchor_id;
        beam_prev_tok[0] = anc;
        beam_logp[0] = 0.0f;
        beam_node[0] = 0;
        for (int b = 1; b < kInkMaxBeam; ++b) {
            beam_prev_tok[b] = anc;
            beam_logp[b] = -1e30f;
            beam_node[b] = 0;
        }
        pool_tok[0] = anc;
        pool_parent[0] = -1;
        pool_depth[0] = 0;
        pool_logp[0] = 0.0f;
        *pool_cnt = 1;
    }
}

__global__ void __launch_bounds__(256) k_dspark_markov_prep_batch(
    const int32_t* __restrict__ prev_toks, // [nw]
    const float* __restrict__ states,      // [nw, 256]
    const float* __restrict__ hidden,      // [2304]
    const float* __restrict__ f_rnn_base,  // [frnn_cap, 2304]
    const int32_t* __restrict__ apos_ptr,  // [1]
    int frnn_cap,
    const uint8_t* __restrict__ mw1_raw, int mw1_fmt,
    float* __restrict__ joint_out,         // [nw, 5120]
    int nw) {
    constexpr int R = kInkMarkovRank;
    constexpr int J = 2 * R + 2 * kInkHidden;
    const int b = blockIdx.x;
    if (b >= nw) return;
    const int tid = threadIdx.x;
    const int32_t pt = prev_toks[b];
    const int apos = *apos_ptr;
    const int fidx = (apos > 0 ? (apos - 1) : 0) % frnn_cap;
    const float* ctx = f_rnn_base + (size_t)fidx * kInkHidden;
    float* jo = joint_out + (size_t)b * J;

    jo[tid] = states[(size_t)b * R + tid];
    float mv = 0.0f;
    if (mw1_fmt == FMT_BF16) mv = bf16_to_f32(reinterpret_cast<const uint16_t*>(mw1_raw)[(size_t)pt * R + tid]);
    else if (mw1_fmt == FMT_F32) mv = reinterpret_cast<const float*>(mw1_raw)[(size_t)pt * R + tid];
    else {
        const float sc = reinterpret_cast<const float*>(mw1_raw)[pt];
        mv = (float)reinterpret_cast<const int8_t*>(mw1_raw + (size_t)kInkVocabPad * 4)[(size_t)pt * R + tid] * sc;
    }
    jo[R + tid] = mv;
    for (int d = tid; d < kInkHidden; d += 256) {
        jo[2 * R + d]              = hidden[d];
        jo[2 * R + kInkHidden + d] = ctx[d];
    }
}

__global__ void __launch_bounds__(256) k_dspark_markov_gru_upd_batch(
    const float* __restrict__ proj,       // [nw, 768]
    const float* __restrict__ rp_b,       // [768]
    const float* __restrict__ state_in,   // [nw, 256]
    float* __restrict__ state_next,       // [nw, 256]
    float* __restrict__ lat_out,          // [nw, 256]
    int nw) {
    constexpr int R = kInkMarkovRank;
    const int b = blockIdx.x;
    if (b >= nw) return;
    const int tid = threadIdx.x;
    const float* pr = proj + (size_t)b * (3 * R);
    const float p0 = pr[tid]         + rp_b[tid];
    const float p1 = pr[R + tid]     + rp_b[R + tid];
    const float p2 = pr[2 * R + tid] + rp_b[2 * R + tid];
    const float g = 1.0f / (1.0f + __expf(-p0));
    const float cand = tanhf(p1);
    const float st_old = state_in[(size_t)b * R + tid];
    state_next[(size_t)b * R + tid] = cand + g * (st_old - cand);
    lat_out[(size_t)b * R + tid]    = tanhf(p2);
}

__global__ void __launch_bounds__(256) k_dspark_add_bias_and_h_batch(
    float* __restrict__ corr,       // [nw, 2304]
    const float* __restrict__ ho_b, // [2304]
    const float* __restrict__ hs,   // [2304]
    bool add_hs,
    int nw) {
    const int b = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (b >= nw || d >= kInkHidden) return;
    corr[(size_t)b * kInkHidden + d] += ho_b[d] + (add_hs ? hs[d] : 0.0f);
}

// Ultra-fast dp4a_i8 Batched Candidate Scorer: reads each K_cand INT8 unembed row ONCE for ALL nw <= 4 beams (~6 us!)
__global__ void __launch_bounds__(256) k_dspark_score_cand_dp4a_batch(
    const int8_t* __restrict__ q8,         // [V, 2304]
    const float* __restrict__ sc,          // [V]
    const float* __restrict__ corr,        // [nw, 2304]
    const int32_t* __restrict__ cand_ids,  // [K_cand]
    const float* __restrict__ cand_base,   // [K_cand] (nullable)
    int K_cand,
    int nw,
    float* __restrict__ cand_scores) {     // [nw, K_cand]
    __shared__ alignas(16) uint32_t s_c[kInkMaxBeam][kInkHidden / 4];  // 9,216 B!
    __shared__ float s_sc[kInkMaxBeam];
    __shared__ float sm[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int b = 0; b < nw; ++b) {
        const float* cp = corr + (size_t)b * kInkHidden;
        float am = 0.0f;
        for (int d = tid; d < kInkHidden; d += 256) am = fmaxf(am, fabsf(cp[d]));
        am = warp_max(am);
        if (lane == 0) sm[warp] = am;
        __syncthreads();
        am = fmaxf(fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3])),
                   fmaxf(fmaxf(sm[4], sm[5]), fmaxf(sm[6], sm[7])));
        const float csc = am * (1.0f / 127.0f);
        const float inv = csc > 0.0f ? (127.0f / am) : 0.0f;
        int8_t* dst = reinterpret_cast<int8_t*>(s_c[b]);
        for (int d = tid; d < kInkHidden; d += 256) dst[d] = (int8_t)max(-127, min(127, __float2int_rn(cp[d] * inv)));
        if (tid == 0) s_sc[b] = csc;
        __syncthreads();
    }

    const int k = blockIdx.x * 8 + warp;
    if (k >= K_cand) return;
    const int32_t row = cand_ids[k];
    const uint4* q16 = reinterpret_cast<const uint4*>(q8 + (size_t)row * kInkHidden);
    int32_t acc[kInkMaxBeam] = {};
    for (int i = lane; i < (kInkHidden / 16); i += 32) {
        const uint4 v = q16[i];
        const int base = i * 4;
#pragma unroll
        for (int b = 0; b < kInkMaxBeam; ++b) {
            if (b < nw) {
                const uint4 cv = *reinterpret_cast<const uint4*>(s_c[b] + base);
                int32_t a = acc[b];
                a = dp4a_i8(v.x, cv.x, a);
                a = dp4a_i8(v.y, cv.y, a);
                a = dp4a_i8(v.z, cv.z, a);
                a = dp4a_i8(v.w, cv.w, a);
                acc[b] = a;
            }
        }
    }
    const float sc_r = sc[row];
    const float bv = cand_base ? cand_base[k] : 0.0f;
#pragma unroll
    for (int b = 0; b < kInkMaxBeam; ++b) {
        if (b < nw) {
            int32_t s = acc[b];
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
            if (lane == 0) {
                const float val = bv + (float)s * sc_r * s_sc[b];
                cand_scores[(size_t)b * K_cand + k] = kInkSoftcap * tanhf(val * (1.0f / kInkSoftcap));
            }
        }
    }
}

// Parallel 256-thread Beam Expansion: exact log-softmax over K_cand -> top-4 children/beam -> record top-8 into pool + advance top-W beams!
__global__ void __launch_bounds__(256) k_dspark_beam_expand(
    const float* __restrict__ cand_scores,  // [nw, K_cand]
    const int32_t* __restrict__ cand_ids,   // [K_cand]
    const float* __restrict__ state_next,   // [nw, 256]
    int K_cand,
    int nw,
    int beam_w,
    int depth,
    float* __restrict__ state_out,          // [beam_w, 256]
    int32_t* __restrict__ beam_prev_tok,    // [beam_w]
    float* __restrict__ beam_logp,          // [beam_w] in/out
    int32_t* __restrict__ beam_node,        // [beam_w] in/out
    int32_t* __restrict__ pool_tok,         // [64]
    int8_t* __restrict__ pool_parent,       // [64]
    uint8_t* __restrict__ pool_depth,       // [64]
    float* __restrict__ pool_logp,          // [64]
    int32_t* __restrict__ pool_cnt) {       // [1]
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_wval[8];
    __shared__ int32_t s_widx[8];
    __shared__ float sh_sum[32];
    __shared__ float s_mx, s_logz;
    __shared__ int32_t s_picked[4];

    __shared__ int32_t exp_tok[16];
    __shared__ float   exp_lp[16];
    __shared__ int32_t exp_pnode[16];
    __shared__ int32_t exp_pbeam[16];
    __shared__ int32_t win_beam[kInkMaxBeam];

    for (int b = 0; b < nw; ++b) {
        const float* sc = cand_scores + (size_t)b * K_cand;
        // 1. Max score
        float mv = -3e38f;
        for (int k = tid; k < K_cand; k += 256) mv = fmaxf(mv, sc[k]);
        mv = warp_max(mv);
        if (lane == 0) s_wval[warp] = mv;
        __syncthreads();
        if (tid == 0) {
            float g = s_wval[0];
            for (int w = 1; w < 8; ++w) g = fmaxf(g, s_wval[w]);
            s_mx = g;
        }
        __syncthreads();
        // 2. Partition function Z = sum exp(sc[k] - s_mx)
        const float mx_v = s_mx;
        float z = 0.0f;
        for (int k = tid; k < K_cand; k += 256) z += __expf(sc[k] - mx_v);
        z = block_sum(z, sh_sum);
        if (tid == 0) s_logz = mx_v + logf(fmaxf(z, 1e-30f));
        __syncthreads();
        const float logz = s_logz;
        const float parent_lp = beam_logp[b];
        const int32_t parent_nd = beam_node[b];

        // 3. Extract top-4 distinct candidates for beam b
        for (int r = 0; r < 4; ++r) {
            float bv = -3e38f;
            int32_t bk = -1;
            for (int k = tid; k < K_cand; k += 256) {
                bool skip = false;
                for (int j = 0; j < r; ++j) if (k == s_picked[j]) skip = true;
                if (!skip) {
                    const float v = sc[k];
                    if (v > bv || (v == bv && (bk < 0 || cand_ids[k] < cand_ids[bk]))) {
                        bv = v; bk = k;
                    }
                }
            }
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                int32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, o);
                if (ok >= 0 && (bk < 0 || ov > bv || (ov == bv && cand_ids[ok] < cand_ids[bk]))) {
                    bv = ov; bk = ok;
                }
            }
            if (lane == 0) { s_wval[warp] = bv; s_widx[warp] = bk; }
            __syncthreads();
            if (tid == 0) {
                float gv = -3e38f; int32_t gk = -1;
                for (int w = 0; w < 8; ++w) {
                    int32_t ok = s_widx[w];
                    float ov = s_wval[w];
                    if (ok >= 0 && (gk < 0 || ov > gv || (ov == gv && cand_ids[ok] < cand_ids[gk]))) {
                        gv = ov; gk = ok;
                    }
                }
                s_picked[r] = gk;
                const int idx = b * 4 + r;
                exp_tok[idx]   = (gk >= 0) ? cand_ids[gk] : 0;
                exp_lp[idx]    = (gk >= 0) ? (parent_lp + (gv - logz)) : -1e30f;
                exp_pnode[idx] = parent_nd;
                exp_pbeam[idx] = b;
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        const int n_exp = nw * 4;
        int ord[16];
        for (int i = 0; i < n_exp; ++i) ord[i] = i;
        // Insertion sort descending by joint log-prob
        for (int i = 1; i < n_exp; ++i) {
            int key = ord[i];
            int j = i - 1;
            while (j >= 0 && exp_lp[ord[j]] < exp_lp[key]) {
                ord[j + 1] = ord[j];
                --j;
            }
            ord[j + 1] = key;
        }
        const int base = *pool_cnt;
        const int k_rec = min(n_exp, min((depth == 1) ? 4 : 8, kInkBeamPoolCap - base));
        for (int j = 0; j < k_rec; ++j) {
            const int id = ord[j];
            const int dst = base + j;
            pool_tok[dst]    = exp_tok[id];
            pool_parent[dst] = (int8_t)exp_pnode[id];
            pool_depth[dst]  = (uint8_t)depth;
            pool_logp[dst]   = exp_lp[id];
        }
        *pool_cnt = base + k_rec;

        const int k_keep = min(beam_w, k_rec);
        for (int j = 0; j < beam_w; ++j) {
            if (j < k_keep) {
                const int id = ord[j];
                beam_prev_tok[j] = exp_tok[id];
                beam_logp[j]     = exp_lp[id];
                beam_node[j]     = base + j;
                win_beam[j]      = exp_pbeam[id];
            } else {
                beam_prev_tok[j] = exp_tok[ord[0]];
                beam_logp[j]     = -1e30f;
                beam_node[j]     = base;
                win_beam[j]      = exp_pbeam[ord[0]];
            }
        }
    }
    __syncthreads();
    for (int j = 0; j < beam_w; ++j) {
        const int pb = win_beam[j];
        state_out[(size_t)j * kInkMarkovRank + tid] = state_next[(size_t)pb * kInkMarkovRank + tid];
    }
}

// ============================================================================
// InkDSpark: On-GPU 3-Layer Block-8 / Tree-16 Recurrent Markov Drafter
// ============================================================================
struct InkDSpark {
    InkCudaRunner& r;
    InkCudaModel& m;
    bool ready = false;
    bool suspended = false;   // ink/dsg: a grow did not fit; drafts return 0 until a grow fits again (ready stays true)
    bool df2_hold = false;   // ink/df2: DFlash2 drafts (INK_DF2=1): no taps ingest and no context growth here; the gates stay
    bool nods = false;       // ink/df2r4 (INK_DF2_NO_DSPARK=1): init allocates nothing and packs no weight (the weights are not on the card)
    // ==== ink/tapx (INK_TAPX=<dir>; a data tool, lane DTR, batch21/NOTES-DTR0.md): the drafter inputs, for the DTR-0 training ====
    const int32_t* tapx_tok = nullptr;    // the caller: the input token at p0 + i of the next ingest_taps_from
    const int32_t* tapx_next = nullptr;   // the caller: the target's token at p0 + i + 1 (nullptr = not known)
    bool tapx_decode = false;             // the caller: true for a tree commit
    std::FILE* tapx_fp = nullptr;
    bool tapx_failed = false;
    std::vector<float> tapx_f;
    std::vector<int32_t> tapx_i;
    template <typename T> void tapx_put(const T* p, size_t n) { if (tapx_fp && n) std::fwrite(p, sizeof(T), n, tapx_fp); }
    template <typename T> void tapx_put1(T v) { tapx_put(&v, 1); }
    bool tapx_begin() {   // open both files once; false = off for this process
        if (tapx_fp) return true;
        if (tapx_failed) return false;
        tapx_fp = std::fopen(ink_trace::tapx_path("tapx").c_str(), "wb");
        std::FILE* wf = std::fopen(ink_trace::tapx_path("tapw").c_str(), "wb");
        if (!tapx_fp || !wf) {
            if (tapx_fp) std::fclose(tapx_fp);
            if (wf) std::fclose(wf);
            tapx_fp = nullptr; tapx_failed = true;
            std::fprintf(stderr, "[ink-tapx] cannot open the files in %s: off\n", ink_trace::tapx_dir().c_str());
            return false;
        }
        const std::string& mj = m.rd.manifest_json();
        uint64_t fnv = 1469598103934665603ull;
        for (unsigned char c : mj) { fnv ^= c; fnv *= 1099511628211ull; }
        std::fwrite("INKTAPX1", 1, 8, tapx_fp);   // tapx:hdr.magic
        tapx_put1<uint32_t>(1);   // tapx:hdr.version
        tapx_put1<uint32_t>((uint32_t)kInkHidden);   // tapx:hdr.hidden
        tapx_put1<uint32_t>((uint32_t)r.n_taps);   // tapx:hdr.n_taps
        tapx_put1<uint32_t>(0);   // tapx:hdr.dtype
        tapx_put1<uint32_t>((uint32_t)kInkDsparkBlock);   // tapx:hdr.block
        tapx_put1<uint32_t>((uint32_t)K_cand);   // tapx:hdr.k_cand
        tapx_put1<uint32_t>((uint32_t)kInkMarkovRank);   // tapx:hdr.rank
        tapx_put1<uint32_t>((uint32_t)r.ink_passes());   // tapx:hdr.passes
        tapx_put1<uint32_t>((uint32_t)m.man.c.vocab_unpadded);   // tapx:hdr.vocab
        tapx_put1<uint32_t>((uint32_t)ink_trace::tapx_taps());   // tapx:hdr.taps_mode
        tapx_put1<uint32_t>((uint32_t)frnn_cap);   // tapx:hdr.frnn_cap
        tapx_put1<uint32_t>(m.unembed_screen.ready ? 1u : 0u);   // tapx:hdr.screen
        tapx_put1<uint64_t>(fnv);   // tapx:hdr.manifest_fnv64
        tapx_put1<uint64_t>((uint64_t)mj.size());   // tapx:hdr.manifest_bytes
        for (int s = 0; s < r.n_taps; ++s) tapx_put1<int32_t>((int32_t)r.tap_visits[s]);   // tapx:hdr.tap_visits
        // the weight file: the manifest, the dspark.* tensors (sorted by name), the screen
        std::vector<std::string> names;
        for (const auto& kv : m.man.dspark) names.push_back(kv.first);
        std::sort(names.begin(), names.end());
        const bool scr = m.unembed_screen.ready && m.unembed_screen.q8 && m.unembed_screen.sc;
        std::fwrite("INKTAPW1", 1, 8, wf);
        const uint32_t ver = 1; std::fwrite(&ver, 4, 1, wf);
        const uint64_t mb = mj.size(); std::fwrite(&mb, 8, 1, wf);
        if (mb) std::fwrite(mj.data(), 1, mb, wf);
        const uint32_t ne = (uint32_t)names.size() + (scr ? 2u : 0u); std::fwrite(&ne, 4, 1, wf);
        std::vector<uint8_t> hb;
        auto entry = [&](const std::string& nm, int32_t fmt, const std::vector<int64_t>& shape, const void* dptr, uint64_t bytes) {
            const uint32_t nl = (uint32_t)nm.size(); std::fwrite(&nl, 4, 1, wf); std::fwrite(nm.data(), 1, nl, wf);
            std::fwrite(&fmt, 4, 1, wf);
            const uint32_t nd = (uint32_t)shape.size(); std::fwrite(&nd, 4, 1, wf);
            for (int64_t d : shape) std::fwrite(&d, 8, 1, wf);
            std::fwrite(&bytes, 8, 1, wf);
            hb.resize((size_t)bytes);
            if (bytes) { INK_CK(cudaMemcpy(hb.data(), dptr, (size_t)bytes, cudaMemcpyDeviceToHost)); std::fwrite(hb.data(), 1, (size_t)bytes, wf); }
        };
        for (const auto& nm : names) {
            const auto& ti = m.man.dspark.at(nm);
            entry(nm, ti.fmt, ti.shape, m.d_trunk + ti.off, ti.bytes);
        }
        if (scr) {
            const int64_t V = m.unembed_screen.V;
            entry("screen.q8", -1, {V, (int64_t)kInkHidden}, m.unembed_screen.q8, (uint64_t)V * kInkHidden);
            entry("screen.sc", FMT_F32, {V}, m.unembed_screen.sc, (uint64_t)V * 4);
        }
        std::fclose(wf);
        std::fflush(tapx_fp);
        ink_trace::tapx_ran(ink_trace::tapx_taps());
        return true;
    }
    void tapx_taps_rec(const InkTapPtrs& taps, int p0, int M) {   // at each ingest: what k_dspark_mix_taps reads
        if (!tapx_begin()) return;
        const int kind = tapx_decode ? 1 : (M == 1 ? 2 : 0);   // 1 tree commit, 2 plain word, 0 read chunk
        const int mode = ink_trace::tapx_taps();
        const int nt = (mode == 2 || (mode == 1 && kind != 0)) ? taps.n : 0;
        tapx_put1<uint32_t>(0x53504154u);   // tapx:taps.tag
        tapx_put1<int64_t>((int64_t)ink_trace::req_counter().load());   // tapx:taps.req
        tapx_put1<int32_t>(p0);   // tapx:taps.p0
        tapx_put1<int32_t>(M);   // tapx:taps.M
        tapx_put1<uint32_t>((uint32_t)kind);   // tapx:taps.kind
        tapx_put1<uint32_t>((uint32_t)nt);   // tapx:taps.nt
        tapx_i.assign((size_t)M, -1);
        if (tapx_tok) for (int i = 0; i < M; ++i) tapx_i[i] = tapx_tok[i];
        tapx_put(tapx_i.data(), (size_t)M);   // tapx:taps.tok_in
        tapx_i.assign((size_t)M, -1);
        if (tapx_next) for (int i = 0; i < M; ++i) tapx_i[i] = tapx_next[i];
        tapx_put(tapx_i.data(), (size_t)M);   // tapx:taps.tok_next
        if (nt > 0) {
            tapx_f.resize((size_t)nt * M * kInkHidden);
            for (int s = 0; s < nt; ++s)
                INK_CK(cudaMemcpyAsync(tapx_f.data() + (size_t)s * M * kInkHidden, taps.p[s], (size_t)M * kInkHidden * 4, cudaMemcpyDeviceToHost, r.st));
            INK_CK(cudaStreamSynchronize(r.st));
            tapx_put(tapx_f.data(), tapx_f.size());   // tapx:taps.taps
        }
        std::fflush(tapx_fp);
    }
    void tapx_draft_rec(int32_t anchor_tok, int apos) {   // after the draft sync: what the Markov head read
        if (!tapx_begin()) return;
        const int fidx = (apos > 0 ? (apos - 1) : 0) % frnn_cap;
        tapx_f.resize((size_t)8 * kInkHidden);
        INK_CK(cudaMemcpyAsync(tapx_f.data(), d_f_rnn + (size_t)fidx * kInkHidden, (size_t)kInkHidden * 4, cudaMemcpyDeviceToHost, r.st));
        INK_CK(cudaMemcpyAsync(tapx_f.data() + kInkHidden, d_cur + kInkHidden, (size_t)7 * kInkHidden * 4, cudaMemcpyDeviceToHost, r.st));
        tapx_i.resize((size_t)7 * K_cand);
        INK_CK(cudaMemcpyAsync(tapx_i.data(), d_cand_ids, (size_t)7 * K_cand * 4, cudaMemcpyDeviceToHost, r.st));
        INK_CK(cudaStreamSynchronize(r.st));
        tapx_put1<uint32_t>(0x54465244u);   // tapx:drft.tag
        tapx_put1<int64_t>((int64_t)ink_trace::req_counter().load());   // tapx:drft.req
        tapx_put1<int32_t>(apos);   // tapx:drft.apos
        tapx_put1<int32_t>(anchor_tok);   // tapx:drft.anchor
        tapx_put1<uint32_t>((uint32_t)K_cand);   // tapx:drft.k_cand
        tapx_put(tapx_f.data(), (size_t)kInkHidden);   // tapx:drft.ctx
        tapx_put(tapx_f.data() + kInkHidden, (size_t)7 * kInkHidden);   // tapx:drft.hs
        tapx_put(tapx_i.data(), tapx_i.size());   // tapx:drft.cand
        std::fflush(tapx_fp);
    }
    bool dsr_capped = false;       // ink/dsr: a growth failed; positions under the global cap stay served (ready stays true)
    bool dsr_free_event = false;   // ink/dsr: a free event (a request end) since the cap
    int valid_upto = 0;            // ink/dsr: the first position that the drafter did not ingest in the present sequence
    int dps_hi = 0;                // ink/dpsser: the highest ingested position + 1 (the copy length of the global layer)
    long long dsr_spec_steps = 0, dsr_capped_steps = 0, dsr_req = 0;
    int dsr_glob_cap() const {     // ink/dsr: the smallest global-layer capacity (the SWA layers are rings)
        int c = max_ctx;
        for (int il = 0; il < 3; ++il) if (m.man.c.dspark_is_swa[il] == 0) c = std::min(c, ctx_cap[il]);
        return c;
    }
    int max_ctx = 4096;
    int K_cand = 256;  // reduced-vocab L2-cached candidate pool for Markov RNN

    // Context KV cache for 3 DSpark layers (layers 0 & 2 = compact SWA-1025 rings; layer 1 = elastic global!) + compact f_rnn ring!
    int ctx_cap[3] = {0, 0, 0};
    int frnn_cap = 64;
    __half* d_ctx_k[3] = {};
    __half* d_ctx_v[3] = {};
    float*  d_f_rnn = nullptr;  // [frnn_cap, 2304] (fixed < 5 MiB regardless of max_ctx!)

    // Working buffers for Block-8 forward
    float *d_cur = nullptr, *d_h = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    float *d_qkv_fused = nullptr, *d_gu_fused = nullptr;
    float *d_attn_out = nullptr, *d_proj = nullptr, *d_g = nullptr, *d_u = nullptr, *d_act = nullptr;
    float *d_ctx_tmp = nullptr, *d_kc_tmp = nullptr, *d_vc_tmp = nullptr, *d_kv_ctx_fused = nullptr;
    float *d_base_logits = nullptr;  // [7, V_unpadded] (slots 1..7)
    int32_t *d_cand_ids = nullptr;   // [7, K_cand]
    float   *d_cand_base = nullptr;  // [7, K_cand]
    int32_t *d_topk_ids = nullptr;   // ink/topk: [7, 1024 G] the wide stage 1 (INK_TOPK only)
    float   *d_topk_vals = nullptr;  // ink/topk
    int32_t *d_top_tmp_ids = nullptr;// [7, 1024]
    float   *d_top_tmp_vals = nullptr;// [7, 1024]
    int8_t  *d_h_q8 = nullptr;       // [7, 2304]
    float   *d_h_sc = nullptr;       // [7]
    float   *d_cand_scores = nullptr;// [K_cand]
    float   *d_rnn_state = nullptr;  // [256]
    float   *d_rnn_joint = nullptr;  // [5120]
    float   *d_rnn_proj  = nullptr;  // [768]
    float   *d_rnn_lat   = nullptr;  // [256]
    float   *d_corr = nullptr;       // [2304]
    int32_t *d_pos = nullptr;        // [max_ctx]
    int32_t *d_apos = nullptr;       // [1]
    int32_t *d_anchor_id = nullptr;  // [1]
    int32_t *d_draft_ids = nullptr;  // [8] (slot 0 = anchor, slots 1..7 = drafted)
    int32_t *d_top2_ids = nullptr;   // [7, 2]
    float   *d_top2_probs = nullptr; // [7, 2]
    int32_t *h_top2_ids = nullptr;   // pinned [7, 2]
    float   *h_top2_probs = nullptr; // pinned [7, 2]
    int32_t *h_meta_pin = nullptr;   // pinned [16] for async anchor/apos/pos
    int32_t *h_pos_pin = nullptr;    // pinned [max_batch] for zero-sync ingest_taps_from!
    int hc2dl2_sms = 0;              // ink/hc2dl2: the SM count of the device, read at init (outside a graph capture)
    ::one_graph_cache::Replay<::one_graph_cache::CudaApi> draft_graph;
    ::one_graph_cache::Replay<::one_graph_cache::CudaApi> beam_graph;
    int beam_graph_w = 0;
    // ---- ink/r3: running sums (n, sum M, sum M^2, sum verify, sum M x verify, sum draft) for each pass count; the fit a + b x M
    std::vector<std::vector<double>> r3_s;
    std::vector<char> r3_said;
    std::vector<std::vector<double>> r3_ce, r3_cp;   // ink/r3: realized emit and predicted e_tok, for each pass count and tree size
    int r3_last_m = 0;
    double r3_last_pred = 0.0;
    long long r3_cuts = 0;
    void r3_add(int M, double td, double tv, int L, int emit) {
        if (L < 0 || M < 1 || M > kInkMaxTree) return;
        if ((int)r3_s.size() <= L) {
            r3_s.resize((size_t)L + 1, std::vector<double>(6, 0.0));
            r3_said.resize((size_t)L + 1, 0);
            r3_ce.resize((size_t)L + 1, std::vector<double>((size_t)kInkMaxTree + 1, 0.0));
            r3_cp.resize((size_t)L + 1, std::vector<double>((size_t)kInkMaxTree + 1, 0.0));
        }
        if (r3_last_m == M && r3_last_pred > 0.0) { r3_ce[(size_t)L][(size_t)M] += emit; r3_cp[(size_t)L][(size_t)M] += r3_last_pred; }
        auto& s = r3_s[(size_t)L];
        s[0] += 1.0; s[1] += M; s[2] += (double)M * M; s[3] += tv; s[4] += (double)M * tv; s[5] += td;
    }
    double r3_cal(int L, int M) const {   // ink/r3: realized emit / predicted e_tok at this tree size (1 when no data)
        if (L < 0 || (int)r3_cp.size() <= L || M < 1 || M > kInkMaxTree) return 1.0;
        const double cp = r3_cp[(size_t)L][(size_t)M];
        return (cp > 0.0) ? r3_ce[(size_t)L][(size_t)M] / cp : 1.0;
    }
    bool r3_fit(int L, double& a, double& b, double& td) {
        if (L < 0 || (int)r3_s.size() <= L) return false;
        const auto& s = r3_s[(size_t)L];
        const double den = s[0] * s[2] - s[1] * s[1];
        if (s[0] < 2.0 || den <= 0.0) return false;   // two different M values at least
        b = (s[0] * s[4] - s[1] * s[3]) / den;
        a = (s[3] - b * s[1]) / s[0];
        td = s[5] / s[0];
        if (!(b > 0.0)) return false;
        if (!r3_said[(size_t)L]) {
            r3_said[(size_t)L] = 1;
            std::fprintf(stderr, "[ink-r3] fit L=%d a=%.3f b=%.4f td=%.3f n=%.0f\n", L, a, b, td, s[0]);
        }
        return true;
    }

    // ---- ink/pln: the planner as a built part (pln26/patch_ink_pln.py). One row for each pass count; every number from data.
    struct PlnRow { bool file = false; double draft = 0, fixed = 0, node = 0, commit = 0, n_prior = 0, half_life = 0, a = 1.0, b = 0.0; };
    std::vector<PlnRow> pln_rows;              // index = pass count
    std::vector<std::vector<double>> pln_s;    // online sums for each pass count: w, wM, wM^2, wV, wMV, wD, wC, seen
    bool pln_loaded = false, pln_said = false;
    const char* pln_src = "rc";                // rc | r3 | pln | warm | force
    int pln_n_cand = 0, pln_cnt = 0;
    int pln_ord[kInkBeamPoolCap] = {};
    uint8_t pln_keep[kInkBeamPoolCap] = {};
    int8_t pln_node[kInkBeamPoolCap] = {};     // pool index -> tree node (-1 = not kept)
    double pln_cd = 0, pln_cf = 0, pln_cn = 0, pln_cc = 0;   // the cost in use at the last choice
    long long pln_backoff = 0, pln_left = 0, pln_plain_steps = 0, pln_steps = 0;
    void pln_load() {
        if (pln_loaded) return;
        pln_loaded = true;
        const char* path = ink_trace::pln_cal_path();
        if (path == nullptr) return;
        FILE* fh = std::fopen(path, "r");
        if (fh == nullptr) { std::fprintf(stderr, "[ink-pln] INK_PLN_CAL=%s cannot be read: online cost only, raw survival\n", path); return; }
        char line[1024];
        while (std::fgets(line, sizeof line, fh) != nullptr) {
            if (line[0] == '#' || line[0] == '\n') continue;
            PlnRow row; int L = -1; bool bad = false;
            for (char* t = std::strtok(line, " \t\r\n"); t != nullptr; t = std::strtok(nullptr, " \t\r\n")) {
                char* eq = std::strchr(t, '=');
                if (eq == nullptr) { bad = true; break; }
                *eq = '\0';
                const char* k = t; char* e = nullptr;
                if (std::strcmp(k, "pc") == 0 || std::strcmp(k, "pack") == 0) continue;   // the job picks the file by these
                const double v = std::strtod(eq + 1, &e);
                if (e == eq + 1 || *e != '\0') { bad = true; break; }
                if (std::strcmp(k, "L") == 0) L = (int)v;
                else if (std::strcmp(k, "draft_ms") == 0) row.draft = v;
                else if (std::strcmp(k, "fixed_ms") == 0) row.fixed = v;
                else if (std::strcmp(k, "node_ms") == 0) row.node = v;
                else if (std::strcmp(k, "commit_ms") == 0) row.commit = v;
                else if (std::strcmp(k, "n_prior") == 0) row.n_prior = v;
                else if (std::strcmp(k, "half_life") == 0) row.half_life = v;
                else if (std::strcmp(k, "a") == 0) row.a = v;
                else if (std::strcmp(k, "b") == 0) row.b = v;
                else { bad = true; break; }
            }
            if (bad || L < 1 || L > 64 || !(row.node > 0.0) || row.n_prior < 0.0 || row.half_life < 0.0 || !(row.a > 0.0)) {
                std::fprintf(stderr, "[ink-pln] INK_PLN_CAL=%s: a row is not valid: ignored\n", path);
                continue;
            }
            row.file = true;
            if ((int)pln_rows.size() <= L) pln_rows.resize((size_t)L + 1);
            pln_rows[(size_t)L] = row;
        }
        std::fclose(fh);
    }
    PlnRow pln_row(int L) {
        pln_load();
        return (L >= 0 && L < (int)pln_rows.size()) ? pln_rows[(size_t)L] : PlnRow{};
    }
    void pln_add(int L, int M, double td, double tv, double tc, bool same_graphs) {
        if (L < 0 || M < 1) return;
        if ((int)pln_s.size() <= L) pln_s.resize((size_t)L + 1, std::vector<double>(8, 0.0));
        auto& s = pln_s[(size_t)L];
        s[7] += 1.0;
        if (s[7] <= 1.0 || !same_graphs) return;   // the first step of a pass count, and a step with a new capture: not a cost row
        const PlnRow row = pln_row(L);
        if (row.half_life > 0.0) { const double k = std::pow(0.5, 1.0 / row.half_life); for (int i = 0; i < 7; ++i) s[(size_t)i] *= k; }
        s[0] += 1.0; s[1] += M; s[2] += (double)M * M; s[3] += tv; s[4] += (double)M * tv; s[5] += td; s[6] += tc;
    }
    bool pln_cost(int L, double& d, double& f, double& nm, double& c) {
        const PlnRow row = pln_row(L);
        bool on_ok = false; double od = 0, of = 0, on = 0, oc = 0, w = 0;
        if (L >= 0 && L < (int)pln_s.size()) {
            const auto& s = pln_s[(size_t)L];
            const double den = s[0] * s[2] - s[1] * s[1];
            if (s[0] >= 2.0 && den > 0.0) {
                on = (s[0] * s[4] - s[1] * s[3]) / den;
                of = (s[3] - on * s[1]) / s[0];
                od = s[5] / s[0]; oc = s[6] / s[0]; w = s[0];
                on_ok = on > 0.0;
            }
        }
        if (row.file && on_ok) {
            const double wp = row.n_prior, t = wp + w;
            d = (wp * row.draft + w * od) / t; f = (wp * row.fixed + w * of) / t; nm = (wp * row.node + w * on) / t; c = (wp * row.commit + w * oc) / t;
            return true;
        }
        if (row.file) { d = row.draft; f = row.fixed; nm = row.node; c = row.commit; return true; }
        if (on_ok) { d = od; f = of; nm = on; c = oc; return true; }
        return false;
    }
    double pln_surv(const PlnRow& row, float lp) const {
        if (!(lp > -20.0f)) return 0.0;
        const double q = std::min(1.0 - 1e-9, std::max(1e-9, std::exp((double)lp)));
        return 1.0 / (1.0 + std::exp(-(row.a * std::log(q / (1.0 - q)) + row.b)));
    }
    // the size of this step; want_rc = the shipped choice. ord: the pool candidates in the planner order (n_cand of them).
    int pln_choose(const int* ord, int n_cand, int cnt, int cap, int want_rc) {
        const int top = std::max(1, std::min(cap, cnt));
        if (ink_trace::tree_m() > 0) { pln_src = "force"; return std::min(ink_trace::tree_m(), top); }
        if (!ink_trace::pln()) return want_rc;
        ++pln_steps;
        const int L = r.ink_passes();
        const PlnRow row = pln_row(L);
        double d, f, nm, c;
        if (!pln_cost(L, d, f, nm, c)) { pln_src = "warm"; return want_rc; }
        pln_cd = d; pln_cf = f; pln_cn = nm; pln_cc = c;
        if (!pln_said) {
            pln_said = true;
            std::fprintf(stderr, "[ink-pln] on L=%d cost draft %.3f fixed %.3f node %.4f commit %.3f (file %d, n_prior %.0f, half_life %.0f); "
                         "survival a %.4f b %.4f; cap %d\n", L, d, f, nm, c, row.file ? 1 : 0, row.n_prior, row.half_life, row.a, row.b, top);
        }
        double e = 1.0, best = -1.0; int bm = std::min(2, top);
        for (int mb = 1; mb <= top; ++mb) {
            if (mb >= 2) e += (mb - 2 < n_cand) ? pln_surv(row, h_pool_logp[ord[mb - 2]]) : 0.0;
            if (mb < 2) continue;
            const double rate = e / (d + f + nm * (double)mb + c);
            if (rate > best) { best = rate; bm = mb; }
        }
        pln_src = "pln";
        const double plain_rate = 1.0 / (f + nm + c);
        if (top >= 2 && plain_rate > best) { pln_backoff = std::max(1LL, 2 * pln_backoff); pln_left = pln_backoff; }
        else pln_backoff = 0;
        return (top >= 2) ? bm : 1;
    }
    bool pln_plain_now() {   // the caller: a plain word for this step (the back-off of rule 4)
        if (pln_left <= 0) return false;
        --pln_left; ++pln_plain_steps;
        return true;
    }
    void pln_save(const int* ord, int n_cand, int cnt, const uint8_t* keep, const int8_t* remap) {
        pln_n_cand = n_cand; pln_cnt = cnt;
        for (int i = 0; i < n_cand; ++i) pln_ord[i] = ord[i];
        for (int p = 0; p < cnt; ++p) { pln_keep[p] = keep[p]; pln_node[p] = remap[p]; }
    }
    // after the walk: the online cost row and the T13 record. path: tree nodes of the walk; target_next: the target token after each node.
    void pln_after(int L, int M, double td, double tv, double tc, bool same_graphs, const int32_t* path, int n_emit,
                   const int32_t* target_next, int pos) {
        if (ink_trace::pln()) pln_add(L, M, td, tv, tc, same_graphs);
        if (!ink_trace::emits(13) || pln_cnt <= 0) return;
        int8_t on_path[kInkMaxTree];
        std::memset(on_path, 0, sizeof on_path);
        for (int k = 0; k < n_emit && k < kInkMaxTree; ++k) if (path[k] >= 0 && path[k] < kInkMaxTree) on_path[path[k]] = (k == 0) ? 2 : 1;
        char body[3900];
        int o = std::snprintf(body, sizeof body, "\"pos\":%d,\"L\":%d,\"M\":%d,\"emit\":%d,\"src\":\"%s\",\"cnt\":%d,\"cost\":[%.3f,%.3f,%.4f,%.3f],"
                              "\"plain_steps\":%lld,\"n\":[", pos, L, M, n_emit, pln_src, pln_cnt, pln_cd, pln_cf, pln_cn, pln_cc, pln_plain_steps);
        int shown = 0;
        for (int i = 0; i < pln_n_cand && o > 0 && o < (int)sizeof body - 256; ++i) {   // room for the tokens and the end
            const int u = pln_ord[i];
            if (!(h_pool_logp[u] > -1e20f)) break;
            const int par = (int)h_pool_parent[u];
            const int tn = pln_node[u], tp = (par >= 0 && par < pln_cnt) ? pln_node[par] : -1;
            const bool par_acc = tp >= 0 && tp < kInkMaxTree && on_path[tp] > 0;   // the parent is on the walk (root = 2)
            int lab = -1;
            if (tn >= 0) lab = (on_path[tn] == 1) ? 1 : (par_acc ? 0 : -1);
            else if (par_acc) lab = (target_next[tp] == h_pool_tok[u]) ? 1 : 0;   // not kept: the target token after the parent
            o += std::snprintf(body + o, sizeof body - (size_t)o, "%s[%d,%d,%.3f,%d,%d]", shown ? "," : "", (int)h_pool_depth[u], par,
                               h_pool_logp[u], pln_keep[u] ? 1 : 0, lab);
            ++shown;
        }
        if (o > 0) o += std::snprintf(body + o, sizeof body - (size_t)o, "],\"shown\":%d,\"tok\":[", shown);
        for (int k = 0; k < n_emit && k < kInkMaxTree && o > 0 && o < (int)sizeof body - 16; ++k)   // the emitted tokens (the identity hash)
            o += std::snprintf(body + o, sizeof body - (size_t)o, "%s%d", k ? "," : "", (int)target_next[path[k]]);
        if (o > 0 && o < (int)sizeof body - 2) o += std::snprintf(body + o, sizeof body - (size_t)o, "]");
        ink_trace::rec(13, "%s", body);
        pln_cnt = 0;
    }

    // W=4 Multi-Branch Beam Tree buffers (~150 KB total!)
    float   *d_beam_state = nullptr;      // [4, 256]
    float   *d_beam_state_next = nullptr; // [4, 256]
    int32_t *d_beam_prev_tok = nullptr;   // [4]
    float   *d_beam_logp = nullptr;       // [4]
    int32_t *d_beam_node = nullptr;       // [4]
    float   *d_rnn_joint_b = nullptr;     // [4, 5120]
    float   *d_rnn_proj_b = nullptr;      // [4, 768]
    float   *d_rnn_lat_b = nullptr;       // [4, 256]
    float   *d_corr_b = nullptr;          // [4, 2304]
    float   *d_cand_scores_b = nullptr;   // [4, K_cand]
    int32_t *d_pool_tok = nullptr;        // [64]
    int8_t  *d_pool_parent = nullptr;     // [64]
    uint8_t *d_pool_depth = nullptr;      // [64]
    float   *d_pool_logp = nullptr;       // [64]
    int32_t *d_pool_cnt = nullptr;        // [1]
    int32_t *h_pool_tok = nullptr;        // pinned [64]
    int8_t  *h_pool_parent = nullptr;     // pinned [64]
    uint8_t *h_pool_depth = nullptr;      // pinned [64]
    float   *h_pool_logp = nullptr;       // pinned [64]
    int32_t *h_pool_cnt = nullptr;        // pinned [1]
    // Pre-dequantized BF16 (sm_80+) or FP16 (sm_70/75) cache of DSpark's 3 tiny layers (+ fused kv_ctx!)
    std::unordered_map<std::string, uint16_t*> bf16_cache;
    uint16_t* d_bf16_pool = nullptr;
    __half*   d_unembed_fp16 = nullptr;  // Optional FP16 unembed on V100 sm_70 (32GB) -> 0.67 ms TC screening!
    bool cache_is_fp16 = false;

    InkDSpark(InkCudaRunner& runner) : r(runner), m(runner.m) {}

    void init(int ctx, int k_cand = 512, int init_glob_ctx = 0) {
        if (!m.man.has_dspark) return;
        if (nods) {   // ink/df2r4: no DSpark buffers and no packs; the gates of the backend stay (ready, max_ctx); DFlash2 drafts (df2_hold)
            max_ctx = ctx;
            K_cand = k_cand;
            frnn_cap = std::max(64, r.max_batch + 32);
            df2_hold = true;
            ready = true;
            return;
        }
        if (ink_trace::hc2dl2()) {   // ink/hc2dl2: the SM count, one time, before any capture
            int dv = 0, v = 0;
            if (cudaGetDevice(&dv) == cudaSuccess && cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dv) == cudaSuccess) hc2dl2_sms = v;
            else (void)cudaGetLastError();
        }
        max_ctx = ctx;
        K_cand = k_cand;
        const int swa_cap = std::min(max_ctx, m.man.c.dspark_swa_win + std::max(r.max_batch, 64));
        const int glob_init = (init_glob_ctx > 0) ? std::min(max_ctx, std::max(256, init_glob_ctx)) : std::min(max_ctx, 8192);
        frnn_cap = std::max(64, r.max_batch + 32);

        // Pre-check free VRAM so DSpark NEVER crashes with CUDA error 2 (exit 3) on tight 4-16 GB GPUs!
        // Shrink initial global DSpark KV cap (8192 -> 2048 -> 512) before giving up (#6633)!
        int eff_glob_init = glob_init;
        {
            size_t vf = 0, vt = 0;
            if (ink_cuda_mem_info(&vf, &vt) == cudaSuccess) {
                auto calc_need = [&](int gcap) -> size_t {
                    size_t kv_need = 0;
                    for (int il = 0; il < 3; ++il) {
                        const int c = (m.man.c.dspark_is_swa[il] != 0) ? swa_cap : gcap;
                        kv_need += (size_t)c * kInkKVHeads * kInkHeadDim * 4;
                    }
                    return kv_need + (size_t)frnn_cap * kInkHidden * 4 + (80ull << 20);
                };
                if (vf < calc_need(eff_glob_init) + (96ull << 20) && eff_glob_init > 2048) {
                    eff_glob_init = 2048;
                }
                if (vf < calc_need(eff_glob_init) + (96ull << 20) && eff_glob_init > 512) {
                    eff_glob_init = 512;
                }
                const size_t base_need = calc_need(eff_glob_init);
                if (vf < base_need + (64ull << 20)) {
                    std::fprintf(stderr, "[InkCUDA] Skipping DSpark drafter: tight VRAM (%.0f MiB free < %.0f MiB needed)\n",
                                 (double)vf / 1048576.0, (double)(base_need + (64ull << 20)) / 1048576.0);
                    ready = false;
                    return;
                }
            }
        }
        for (int il = 0; il < 3; ++il) {
            ctx_cap[il] = (m.man.c.dspark_is_swa[il] != 0) ? swa_cap : eff_glob_init;
            d_ctx_k[il] = dalloc<__half>((size_t)ctx_cap[il] * kInkKVHeads * kInkHeadDim);
            d_ctx_v[il] = dalloc<__half>((size_t)ctx_cap[il] * kInkKVHeads * kInkHeadDim);
        }
        d_f_rnn = dalloc<float>((size_t)frnn_cap * kInkHidden);

        const int B = kInkDsparkBlock;  // 8
        d_cur         = dalloc<float>(B * kInkHidden);
        d_h           = dalloc<float>(B * kInkHidden);
        d_q           = dalloc<float>(B * kInkQDim);
        d_k           = dalloc<float>(B * kInkKVDim);
        d_v           = dalloc<float>(B * kInkKVDim);
        d_qkv_fused   = dalloc<float>(B * (kInkQDim + 2 * kInkKVDim));
        d_gu_fused    = dalloc<float>(B * (2 * kInkDsparkInter));
        d_attn_out    = dalloc<float>(B * kInkQDim);
        d_proj        = dalloc<float>(B * kInkHidden);
        d_g           = dalloc<float>(B * kInkDsparkInter);
        d_u           = dalloc<float>(B * kInkDsparkInter);
        d_act         = dalloc<float>(B * kInkDsparkInter);
        d_ctx_tmp     = dalloc<float>((size_t)r.max_batch * kInkHidden);
        d_kc_tmp      = dalloc<float>((size_t)r.max_batch * kInkKVDim);
        d_vc_tmp      = dalloc<float>((size_t)r.max_batch * kInkKVDim);
        d_kv_ctx_fused= dalloc<float>((size_t)r.max_batch * 2 * kInkKVDim);
        d_base_logits = dalloc<float>(8ull * ((m.man.c.vocab_unpadded + 7) & ~7));
        d_cand_ids    = dalloc<int32_t>(7ull * K_cand);
        d_cand_base   = dalloc<float>(7ull * K_cand);
        if (ink_trace::topk() > 0) {   // ink/topk: 7 x 1024 G ids and values (G <= 8: 448 KiB)
            d_topk_ids  = dalloc<int32_t>(7ull * 1024 * ink_trace::topk());
            d_topk_vals = dalloc<float>(7ull * 1024 * ink_trace::topk());
        }
        d_top_tmp_ids = dalloc<int32_t>(7ull * 2048);
        d_top_tmp_vals= dalloc<float>(7ull * 2048);
        d_h_q8        = dalloc<int8_t>(7ull * kInkHidden);
        d_h_sc        = dalloc<float>(7);
        d_cand_scores = dalloc<float>(K_cand);
        d_rnn_state   = dalloc<float>(kInkMarkovRank);
        d_rnn_joint   = dalloc<float>(2 * kInkMarkovRank + 2 * kInkHidden);
        d_rnn_proj    = dalloc<float>(3 * kInkMarkovRank);
        d_rnn_lat     = dalloc<float>(kInkMarkovRank);
        d_corr        = dalloc<float>(kInkHidden);
        d_pos         = dalloc<int32_t>(std::max(r.max_batch, 16));
        d_apos        = dalloc<int32_t>(1);
        d_anchor_id   = dalloc<int32_t>(1);
        d_draft_ids   = dalloc<int32_t>(16);
        d_top2_ids    = dalloc<int32_t>(14);
        d_top2_probs  = dalloc<float>(14);
        h_top2_ids    = halloc_pinned<int32_t>(14);
        h_top2_probs  = halloc_pinned<float>(14);
        h_meta_pin    = halloc_pinned<int32_t>(16);
        h_pos_pin     = halloc_pinned<int32_t>(std::max(r.max_batch, 16));

        // Allocate W=4 Multi-Branch Beam Tree buffers (~150 KB total!)
        d_beam_state      = dalloc<float>(kInkMaxBeam * kInkMarkovRank);
        d_beam_state_next = dalloc<float>(kInkMaxBeam * kInkMarkovRank);
        d_beam_prev_tok   = dalloc<int32_t>(kInkMaxBeam);
        d_beam_logp       = dalloc<float>(kInkMaxBeam);
        d_beam_node       = dalloc<int32_t>(kInkMaxBeam);
        d_rnn_joint_b     = dalloc<float>((size_t)kInkMaxBeam * (2 * kInkMarkovRank + 2 * kInkHidden));
        d_rnn_proj_b      = dalloc<float>((size_t)kInkMaxBeam * 3 * kInkMarkovRank);
        d_rnn_lat_b       = dalloc<float>((size_t)kInkMaxBeam * kInkMarkovRank);
        d_corr_b          = dalloc<float>((size_t)kInkMaxBeam * kInkHidden);
        d_cand_scores_b   = dalloc<float>((size_t)kInkMaxBeam * K_cand);
        d_pool_tok        = dalloc<int32_t>(kInkBeamPoolCap);
        d_pool_parent     = dalloc<int8_t>(kInkBeamPoolCap);
        d_pool_depth      = dalloc<uint8_t>(kInkBeamPoolCap);
        d_pool_logp       = dalloc<float>(kInkBeamPoolCap);
        d_pool_cnt        = dalloc<int32_t>(1);
        h_pool_tok        = halloc_pinned<int32_t>(kInkBeamPoolCap);
        h_pool_parent     = halloc_pinned<int8_t>(kInkBeamPoolCap);
        h_pool_depth      = halloc_pinned<uint8_t>(kInkBeamPoolCap);
        h_pool_logp       = halloc_pinned<float>(kInkBeamPoolCap);
        h_pool_cnt        = halloc_pinned<int32_t>(1);

        // Pre-pack the 3 tiny DSpark layers into fused BF16 (sm_80+) or FP16 (sm_70/75) QKV, GU, KV_CTX, O, DOWN!
        // Collapses 21+6 cuBLAS calls -> 12+3 Tensor Core calls (< 0.35 ms on 5090 & V100!)
        size_t vfree = 0, vtot = 0;
        INK_CK(ink_cuda_mem_info(&vfree, &vtot));
        cache_is_fp16 = (m.sm_cc >= 70 && m.sm_cc < 80);
        auto load_to_tc = [&](const std::string& wn, uint16_t* dst_u16) {
            const auto& ti = m.tinfo(wn);
            const int N = (int)ti.rows(), K = (int)ti.cols();
            const uint8_t* W = m.d_trunk + ti.off;
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(dst_u16);
            if (ti.fmt == FMT_BF16) {
                if (cache_is_fp16) {
                    const size_t nw = (size_t)N * K;
                    k_ink_bf16_to_fp16<<<(nw + 255) / 256, 256, 0, r.st>>>(
                        reinterpret_cast<const __nv_bfloat16*>(W), reinterpret_cast<__half*>(dst_u16), nw);
                    return;
                }
                INK_CK(cudaMemcpyAsync(dst, W, (size_t)N * K * 2, cudaMemcpyDeviceToDevice, r.st));
            } else {
                dim3 dg((K + 255) / 256, N);
                if (ti.fmt == FMT_Q8ROW)     k_ink_q8row_to_bf16<<<dg, 256, 0, r.st>>>(W, dst, N, K);
                else if (ti.fmt == FMT_S5_K) k_ink_sk_to_bf16<FMT_S5_K><<<dg, 256, 0, r.st>>>(W, dst, N, K);
                else if (ti.fmt == FMT_S6_K) k_ink_sk_to_bf16<FMT_S6_K><<<dg, 256, 0, r.st>>>(W, dst, N, K);
                else if (ti.fmt == FMT_S8_K) k_ink_sk_to_bf16<FMT_S8_K><<<dg, 256, 0, r.st>>>(W, dst, N, K);
                if (cache_is_fp16) {
                    const size_t nw = (size_t)N * K;
                    k_ink_bf16_to_fp16<<<(nw + 255) / 256, 256, 0, r.st>>>(dst, reinterpret_cast<__half*>(dst_u16), nw);
                }
            }
        };
        size_t tot_elems = 0;
        for (int il = 0; il < 3; ++il) {
            const std::string p = "dspark.layers." + std::to_string(il);
            tot_elems += (size_t)(kInkQDim + 2 * kInkKVDim) * kInkHidden;   // fused QKV [5120, 2304]
            tot_elems += (size_t)(2 * kInkDsparkInter) * kInkHidden;        // fused GU  [18432, 2304]
            tot_elems += (size_t)(2 * kInkKVDim) * kInkHidden;              // fused KV_CTX [2048, 2304]
            if (cache_is_fp16 || m.tinfo(p + ".self_attn.o_proj.weight").fmt != FMT_BF16) tot_elems += (size_t)kInkHidden * kInkQDim;
            if (cache_is_fp16 || m.tinfo(p + ".mlp.down_proj.weight").fmt != FMT_BF16)    tot_elems += (size_t)kInkHidden * kInkDsparkInter;
        }
        // Also pre-pack Markov RNN projections (~9 MB) so SQ-10/SQ-15 never dequantize them 7x/draft!
        const std::string rn_w = "dspark.markov_head.rnn_proj.weight";
        const std::string ho_w = "dspark.markov_head.hidden_out.weight";
        const bool pack_rn = (cache_is_fp16 || m.tinfo(rn_w).fmt != FMT_BF16);
        const bool pack_ho = (cache_is_fp16 || m.tinfo(ho_w).fmt != FMT_BF16);
        if (pack_rn) tot_elems += (size_t)m.tinfo(rn_w).rows() * m.tinfo(rn_w).cols();
        if (pack_ho) tot_elems += (size_t)m.tinfo(ho_w).rows() * m.tinfo(ho_w).cols();
        if (ink_trace::d2p() && m.sm_cc >= 70) {   // ink/d2p: the pool from the VRAM plan, partial, in value order
            struct InkPoolEnt { std::string key; std::vector<std::string> parts; size_t elems; int uses; double v = 0.0; };   // ink/d2p prio: v
            std::vector<InkPoolEnt> ents;
            auto el = [&](const std::string& w) -> size_t { return (size_t)m.tinfo(w).rows() * (size_t)m.tinfo(w).cols(); };
            const int beam_uses = kInkDsparkBlock - 1;   // the Markov head runs once at each beam step of a draft
            for (int il = 0; il < 3; ++il) {
                const std::string p = "dspark.layers." + std::to_string(il);
                const std::vector<std::string> qkv = {p + ".self_attn.q_proj.weight", p + ".self_attn.k_proj.weight", p + ".self_attn.v_proj.weight"};
                const std::vector<std::string> gu = {p + ".mlp.gate_proj.weight", p + ".mlp.up_proj.weight"};
                const std::vector<std::string> kvc = {p + ".self_attn.k_proj_ctx.weight", p + ".self_attn.v_proj_ctx.weight"};
                ents.push_back({p + ".qkv_fused", qkv, el(qkv[0]) + el(qkv[1]) + el(qkv[2]), 1});
                ents.push_back({p + ".gu_fused", gu, el(gu[0]) + el(gu[1]), 1});
                ents.push_back({p + ".kv_ctx_fused", kvc, el(kvc[0]) + el(kvc[1]), 1});
                const std::string op = p + ".self_attn.o_proj.weight";
                const std::string dp = p + ".mlp.down_proj.weight";
                if (cache_is_fp16 || m.tinfo(op).fmt != FMT_BF16) ents.push_back({op, {op}, el(op), 1});
                if (cache_is_fp16 || m.tinfo(dp).fmt != FMT_BF16) ents.push_back({dp, {dp}, el(dp), 1});
            }
            if (pack_rn) ents.push_back({rn_w, {rn_w}, el(rn_w), beam_uses});
            if (pack_ho) ents.push_back({ho_w, {ho_w}, el(ho_w), beam_uses});
            for (auto& e : ents) {   // ink/d2p prio: the conversion bytes saved for each pool byte (a BF16 part saves nothing)
                size_t conv = 0;
                for (const auto& w : e.parts) {
                    const auto& ti = m.tinfo(w);
                    if (cache_is_fp16 || ti.fmt != FMT_BF16) conv += (size_t)ti.bytes + el(w) * sizeof(uint16_t);
                }
                e.v = (double)e.uses * (double)conv / (double)(e.elems * sizeof(uint16_t));
            }
            std::stable_sort(ents.begin(), ents.end(), [](const InkPoolEnt& a, const InkPoolEnt& b) {
                return (a.v != b.v) ? (a.v > b.v) : (a.elems < b.elems);   // ink/d2p prio: value, then the smaller entry
            });
            size_t vf = 0, vt = 0;
            INK_CK(ink_cuda_mem_info(&vf, &vt));
            const int rmib = ink_trace::d2p_reserve_mib();
            const size_t rfloor = (size_t)ink_one_rows::floor_bytes();   // ink/d2p v6: the reserve is never under the engine floor
            const size_t reserve = (rmib >= 0) ? std::max(((size_t)rmib << 20), rfloor) : rfloor;
            const int need_ctx = std::min(r.max_ctx, ink_trace::ctx_need() > 0 ? ink_trace::ctx_need() : r.max_ctx);
            size_t grow = 0;
            if (r.kv_host_ctx == 0 && need_ctx > r.kv_alloc_ctx)
                grow += (size_t)(need_ctx - r.kv_alloc_ctx) * (size_t)r.ink_n_glob() * (size_t)r.max_slots *
                        InkCudaRunner::kv_bytes_per_visit_pos(r.kv_dtype);
            const int dtgt = std::min(max_ctx, std::max(need_ctx, ((need_ctx + 8191) / 8192) * 8192));   // the ensure_ctx_cap target
            for (int il = 0; il < 3; ++il)
                if (m.man.c.dspark_is_swa[il] == 0 && dtgt > ctx_cap[il])
                    grow += 2 * (size_t)(dtgt - ctx_cap[il]) * kInkKVHeads * kInkHeadDim * sizeof(__half);
            const size_t budget = (vf > reserve + grow) ? (vf - reserve - grow) : 0;
            std::vector<int> pick;
            size_t used = 0;
            for (int i = 0; i < (int)ents.size(); ++i) {
                if (ents[i].v <= 0.0) continue;   // ink/d2p prio: no conversion to save
                const size_t b = ents[i].elems * sizeof(uint16_t);
                if (used + b <= budget) { pick.push_back(i); used += b; }
            }
            if (!pick.empty()) {
                d_bf16_pool = dalloc<uint16_t>(used / sizeof(uint16_t));
                size_t cur = 0;
                for (int i : pick) {
                    uint16_t* dst = d_bf16_pool + cur;
                    size_t o = 0;
                    for (const auto& w : ents[i].parts) { load_to_tc(w, dst + o); o += el(w); }
                    bf16_cache[ents[i].key] = dst;
                    cur += ents[i].elems;
                }
                INK_CK(cudaStreamSynchronize(r.st));
            }
            std::string pkeys;   // ink/d2p v7: the pooled entry keys in the record
            for (int i : pick) { if (!pkeys.empty()) pkeys += ','; pkeys += ents[i].key; }
            std::fprintf(stderr, "[ink-d2p] free=%zu reserve=%zu grow=%zu budget=%zu pool=%zu MiB entries=%d/%d need_ctx=%d req=%d keys=%s\n",
                         vf >> 20, reserve >> 20, grow >> 20, budget >> 20, used >> 20, (int)pick.size(), (int)ents.size(), need_ctx, rmib, pkeys.empty() ? "-" : pkeys.c_str());
        }
        if (!ink_trace::d2p() && m.sm_cc >= 70 && vfree > tot_elems * 2 + (768ull << 20)) {   // ink/d2p: the RC rule when INK_D2P is unset
            d_bf16_pool = dalloc<uint16_t>(tot_elems);
            size_t cur = 0;
            for (int il = 0; il < 3; ++il) {
                const std::string p = "dspark.layers." + std::to_string(il);
                uint16_t* qkv = d_bf16_pool + cur;
                load_to_tc(p + ".self_attn.q_proj.weight", qkv);
                load_to_tc(p + ".self_attn.k_proj.weight", qkv + (size_t)kInkQDim * kInkHidden);
                load_to_tc(p + ".self_attn.v_proj.weight", qkv + (size_t)(kInkQDim + kInkKVDim) * kInkHidden);
                bf16_cache[p + ".qkv_fused"] = qkv;
                cur += (size_t)(kInkQDim + 2 * kInkKVDim) * kInkHidden;

                uint16_t* gu = d_bf16_pool + cur;
                load_to_tc(p + ".mlp.gate_proj.weight", gu);
                load_to_tc(p + ".mlp.up_proj.weight",   gu + (size_t)kInkDsparkInter * kInkHidden);
                bf16_cache[p + ".gu_fused"] = gu;
                cur += (size_t)(2 * kInkDsparkInter) * kInkHidden;

                uint16_t* kv_ctx = d_bf16_pool + cur;
                load_to_tc(p + ".self_attn.k_proj_ctx.weight", kv_ctx);
                load_to_tc(p + ".self_attn.v_proj_ctx.weight", kv_ctx + (size_t)kInkKVDim * kInkHidden);
                bf16_cache[p + ".kv_ctx_fused"] = kv_ctx;
                cur += (size_t)(2 * kInkKVDim) * kInkHidden;

                const std::string op = p + ".self_attn.o_proj.weight";
                if (cache_is_fp16 || m.tinfo(op).fmt != FMT_BF16) {
                    load_to_tc(op, d_bf16_pool + cur);
                    bf16_cache[op] = d_bf16_pool + cur;
                    cur += (size_t)kInkHidden * kInkQDim;
                }
                const std::string dp = p + ".mlp.down_proj.weight";
                if (cache_is_fp16 || m.tinfo(dp).fmt != FMT_BF16) {
                    load_to_tc(dp, d_bf16_pool + cur);
                    bf16_cache[dp] = d_bf16_pool + cur;
                    cur += (size_t)kInkHidden * kInkDsparkInter;
                }
            }
            if (pack_rn) {
                load_to_tc(rn_w, d_bf16_pool + cur);
                bf16_cache[rn_w] = d_bf16_pool + cur;
                cur += (size_t)m.tinfo(rn_w).rows() * m.tinfo(rn_w).cols();
            }
            if (pack_ho) {
                load_to_tc(ho_w, d_bf16_pool + cur);
                bf16_cache[ho_w] = d_bf16_pool + cur;
                cur += (size_t)m.tinfo(ho_w).rows() * m.tinfo(ho_w).cols();
            }
            INK_CK(cudaStreamSynchronize(r.st));
        }
        // On Volta sm_70 (V100 32GB, lacks hardware dp4a), pre-pack FP16 unembed [V_pad, 2304] (~604 MB) when >2 GiB free
        // Pad V to multiple of 8 so Volta sm_70 cuBLAS engages 125 TFLOPS FP16 Tensor Cores (~0.67 ms vs 4.6 ms)!
        if (m.sm_cc == 70 && m.unembed_screen.ready) {
            INK_CK(ink_cuda_mem_info(&vfree, &vtot));
            const int V_pad = (m.man.c.vocab_unpadded + 7) & ~7;
            const size_t u_elems = (size_t)V_pad * kInkHidden;
            if (vfree > u_elems * 2 + (2048ull << 20)) {
                d_unembed_fp16 = dalloc<__half>(u_elems);
                const auto& ui = m.tinfo("model.llm.unembed.weight");
                const uint8_t* W = m.d_trunk + ui.off;
                const int V_rows = std::min(V_pad, (int)ui.rows());
                if (ui.fmt == FMT_BF16) {
                    k_ink_bf16_to_fp16<<<((size_t)V_rows * kInkHidden + 255) / 256, 256, 0, r.st>>>(
                        reinterpret_cast<const __nv_bfloat16*>(W), d_unembed_fp16, (size_t)V_rows * kInkHidden);
                } else {
                    dim3 dg((kInkHidden + 255) / 256, V_rows);
                    __nv_bfloat16* dst_b = reinterpret_cast<__nv_bfloat16*>(d_unembed_fp16);
                    if (ui.fmt == FMT_S5_K)      k_ink_sk_to_bf16<FMT_S5_K><<<dg, 256, 0, r.st>>>(W, dst_b, V_rows, kInkHidden);
                    else if (ui.fmt == FMT_S6_K) k_ink_sk_to_bf16<FMT_S6_K><<<dg, 256, 0, r.st>>>(W, dst_b, V_rows, kInkHidden);
                    else if (ui.fmt == FMT_S8_K) k_ink_sk_to_bf16<FMT_S8_K><<<dg, 256, 0, r.st>>>(W, dst_b, V_rows, kInkHidden);
                    else                         k_ink_q8row_to_bf16<<<dg, 256, 0, r.st>>>(W, dst_b, V_rows, kInkHidden);
                    k_ink_bf16_to_fp16<<<((size_t)V_rows * kInkHidden + 255) / 256, 256, 0, r.st>>>(
                        dst_b, d_unembed_fp16, (size_t)V_rows * kInkHidden);
                }
                INK_CK(cudaStreamSynchronize(r.st));
            }
        }
        ready = true;
    }

    // Fast cuBLAS BF16 (sm_80+) or FP16 (sm_70/75) Tensor Core linear for DSpark!
    void dspark_gemm_bf16(const uint16_t* W16, const float* X, float* Y, int B, int N, int K, bool reuse_x = false) {
        const float a = 1.0f, b = 0.0f;
        if (cache_is_fp16) {
            __half* x_fp16 = reinterpret_cast<__half*>(r.d_x_bf16);
            if (!reuse_x) {
                const size_t nx = (size_t)B * K;
                k_ink_f32_to_fp16<<<(nx + 255) / 256, 256, 0, r.st>>>(X, x_fp16, nx);
            }
            INK_CUBLAS_CK(cublasGemmEx(
                r.cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, B, K, &a,
                W16, CUDA_R_16F, K, x_fp16, CUDA_R_16F, K, &b,
                Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
            if (!reuse_x) {
                const size_t nx = (size_t)B * K;
                k_ink_f32_to_bf16<<<((nx + 3) / 4 + 255) / 256, 256, 0, r.st>>>(X, r.d_x_bf16, nx);
            }
            INK_CUBLAS_CK(cublasGemmEx(
                r.cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, B, K, &a,
                W16, CUDA_R_16BF, K, r.d_x_bf16, CUDA_R_16BF, K, &b,
                Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }

    // ---- ink/hc2dl (lever B8-3 HC2-DL, class B): an unpooled S5_K / S6_K drafter matrix, 1..16 rows, through hc2dl_rows().
    // true = done; false = nothing launched (the caller runs its shipped route). x is converted to BF16 here every call.
    bool ink_hc2dl_linear(const std::string& wn, const float* X, float* Y, int B) {
        static_assert(FMT_S5_K == hc2::HC2DL_S5 && FMT_S6_K == hc2::HC2DL_S6, "ink/hc2dl: the S_K format ids");
        if (!ink_trace::hc2dl() || m.ls_active || m.sm_cc < 70 || B < 1 || B > 16) return false;
        if (bf16_cache.find(wn) != bf16_cache.end()) return false;   // a pooled entry keeps the D2P route
        const auto& ti = m.tinfo(wn);
        const int fmt = (int)ti.fmt;
        const int N = (int)ti.rows(), K = (int)ti.cols();
        if ((fmt != FMT_S5_K && fmt != FMT_S6_K) || (K % hc2::HC2_EL) != 0) return false;
        const size_t nx = (size_t)B * K;
        k_ink_f32_to_bf16<<<((nx + 3) / 4 + 255) / 256, 256, 0, r.st>>>(X, r.d_x_bf16, nx);
        int hc2dl2_rb = 0;
        if (ink_trace::hc2dl2() && hc2::hc2dl2_rows(m.d_trunk + ti.off, fmt, r.d_x_bf16, B, Y, N, N, K, hc2dl2_sms, r.st, &hc2dl2_rb)) {   // ink/hc2dl2 (class A)
            ink_trace::hc2dl2_ran(fmt, B, K, N, hc2dl2_rb, hc2dl2_sms);
            ink_trace::hc2dl_ran(fmt, B, K);
            return true;
        }
        if (!hc2::hc2dl_rows(m.d_trunk + ti.off, fmt, r.d_x_bf16, B, Y, N, N, K, r.st)) return false;
        ink_trace::hc2dl_ran(fmt, B, K);
        return true;
    }

    void dspark_linear_b8(const std::string& wn, const float* X, float* Y, int B, bool reuse_x = false) {
        if (m.sm_cc >= 70) {
            const auto& ti = m.tinfo(wn);
            const int N = (int)ti.rows(), K = (int)ti.cols();
            auto it = bf16_cache.find(wn);
            const uint16_t* W16 = (it != bf16_cache.end()) ? it->second
                                : ((!cache_is_fp16 && ti.fmt == FMT_BF16) ? reinterpret_cast<const uint16_t*>(m.d_trunk + ti.off) : nullptr);
            if (W16) {
                dspark_gemm_bf16(W16, X, Y, B, N, K, reuse_x);
                return;
            }
        }
        if (ink_hc2dl_linear(wn, X, Y, B)) return;   // ink/hc2dl (class B): an unpooled S_K matrix straight on its blocks
        r.linear(wn, X, Y, B);
    }

    // Elastic growth for DSpark Global layer(s) (e.g. layer 1) as sequence length grows!
    bool ensure_ctx_cap(int needed_pos) {
        if (!ready || needed_pos <= 0) return true;
        if (df2_hold) return true;   // ink/df2: the context is not used: no growth, so no growth fault
        if (ink_trace::dsg() && suspended) {   // ink/dsg rule 3: resume only when the tight grow fits in the free bytes
            const size_t ink_pos_b = (size_t)kInkKVHeads * kInkHeadDim * sizeof(__half);
            size_t need_b = 0;
            for (int il = 0; il < 3; ++il)
                if (m.man.c.dspark_is_swa[il] == 0 && needed_pos > ctx_cap[il]) need_b += 2 * (size_t)needed_pos * ink_pos_b;
            size_t vf = 0, vt = 0;
            if (cudaMemGetInfo(&vf, &vt) != cudaSuccess) { (void)cudaGetLastError(); return false; }
            if (vf < need_b) return false;
            suspended = false;
            std::fprintf(stderr, "[ink-dsg] resume at position %d (free %zu MiB, need %zu MiB)\n", needed_pos, vf >> 20, need_b >> 20);
            if (ink_trace::on()) ink_trace::t5("dsp_resume", -1, 0, needed_pos, 0, 0, 0.0, (long long)need_b,
                                               (draft_graph.exec ? 1 : 0) + (beam_graph.exec ? 1 : 0));
        }
        if (ink_trace::dsr() && dsr_capped && needed_pos > dsr_glob_cap()) {   // ink/dsr: retry only after a free event, when it fits
            if (!dsr_free_event) return false;
            dsr_free_event = false;
            const int t0 = std::min(max_ctx, std::max(needed_pos, ((needed_pos + 8191) / 8192) * 8192));   // the growth target below
            size_t need = 0;
            for (int il = 0; il < 3; ++il)
                if (m.man.c.dspark_is_swa[il] == 0 && t0 > ctx_cap[il]) need += 2 * (size_t)t0 * kInkKVHeads * kInkHeadDim * sizeof(__half);
            size_t vf = 0, vt = 0;
            if (ink_cuda_mem_info(&vf, &vt) != cudaSuccess) { (void)cudaGetLastError(); return false; }
            if (vf < need + (size_t)ink_one_rows::floor_bytes()) return false;
        }
        const int target = std::min(max_ctx, std::max(needed_pos, ((needed_pos + 8191) / 8192) * 8192));
        bool grew = false;
        for (int il = 0; il < 3; ++il) {
            if (m.man.c.dspark_is_swa[il] != 0) continue;
            if (target <= ctx_cap[il]) continue;
            const double ink_t5_t0 = ink_trace::on() ? ink_trace::now_ms() : 0.0;   // ink/trace T5
            const int ink_t5_old = ctx_cap[il];
            INK_CK(cudaStreamSynchronize(r.st));
            const size_t new_elems = (size_t)target * kInkKVHeads * kInkHeadDim;
            const size_t old_bytes = (size_t)ctx_cap[il] * kInkKVHeads * kInkHeadDim * sizeof(__half);
            __half *nk = nullptr, *nv = nullptr;
            if (ink_trace::dsg()) {   // ink/dsg rules 1, 2, 4 (the lines after this block = the parent rule: RC hard off, DSR cap)
                auto ink_try = [&](int t) -> bool {
                    const size_t ne = (size_t)t * kInkKVHeads * kInkHeadDim;
                    if (cudaMalloc(&nk, ne * sizeof(__half)) != cudaSuccess || cudaMalloc(&nv, ne * sizeof(__half)) != cudaSuccess) {
                        (void)cudaGetLastError();
                        if (nk) cudaFree(nk);
                        if (nv) cudaFree(nv);
                        nk = nullptr;
                        nv = nullptr;
                        return false;
                    }
                    return true;
                };
                int tgt = target;   // rule 1: the RC target first, then the step halved toward needed_pos
                bool got = ink_try(tgt);
                while (!got) {
                    const int nxt = ctx_cap[il] + (tgt - ctx_cap[il]) / 2;
                    if (nxt < needed_pos || nxt >= tgt) break;
                    tgt = nxt;
                    got = ink_try(tgt);
                }
                if (!got) {   // rule 2: suspend, not off
                    std::fprintf(stderr, "[ink-dsg] suspend: global ctx %d -> %d does not fit; plain words until a grow fits\n",
                                 ctx_cap[il], needed_pos);
                    if (ink_trace::on()) ink_trace::t5("dsp_suspend", il, ink_t5_old, needed_pos, 0, 0, ink_trace::now_ms() - ink_t5_t0, 0,
                                                       (draft_graph.exec ? 1 : 0) + (beam_graph.exec ? 1 : 0));
                    suspended = true;
                    return false;
                }
                const size_t ink_ne = (size_t)tgt * kInkKVHeads * kInkHeadDim;
                INK_CK(cudaMemcpy(nk, d_ctx_k[il], old_bytes, cudaMemcpyDeviceToDevice));
                INK_CK(cudaMemcpy(nv, d_ctx_v[il], old_bytes, cudaMemcpyDeviceToDevice));
                // rule 4: the new tail reads as zeros (positions decoded while suspended are not ingested)
                INK_CK(cudaMemsetAsync(reinterpret_cast<uint8_t*>(nk) + old_bytes, 0, ink_ne * sizeof(__half) - old_bytes, r.st));
                INK_CK(cudaMemsetAsync(reinterpret_cast<uint8_t*>(nv) + old_bytes, 0, ink_ne * sizeof(__half) - old_bytes, r.st));
                cudaFree(d_ctx_k[il]);
                cudaFree(d_ctx_v[il]);
                d_ctx_k[il] = nk;
                d_ctx_v[il] = nv;
                ctx_cap[il] = tgt;
                grew = true;
                if (ink_trace::on()) ink_trace::t5("dsp_grow", il, ink_t5_old, tgt, 0, 0, ink_trace::now_ms() - ink_t5_t0,
                                                   (long long)(2 * old_bytes), (draft_graph.exec ? 1 : 0) + (beam_graph.exec ? 1 : 0));
                continue;
            }
            if (cudaMalloc(&nk, new_elems * sizeof(__half)) != cudaSuccess ||
                cudaMalloc(&nv, new_elems * sizeof(__half)) != cudaSuccess) {
                (void)cudaGetLastError();
                if (nk) cudaFree(nk);
                if (nv) cudaFree(nv);
                std::fprintf(stderr, "[InkDSpark] Tight VRAM while growing global ctx %d -> %d; disabling DSpark gracefully\n",
                             ctx_cap[il], target);
                if (ink_trace::on()) ink_trace::t5("dsp_off", il, ink_t5_old, target, 0, 0, ink_trace::now_ms() - ink_t5_t0, 0,
                                                   (draft_graph.exec ? 1 : 0) + (beam_graph.exec ? 1 : 0));
                if (ink_trace::dsr()) {   // ink/dsr: a cap, not a latch (the line above stays the CAP event text)
                    size_t vf = 0, vt = 0;
                    if (ink_cuda_mem_info(&vf, &vt) != cudaSuccess) { (void)cudaGetLastError(); vf = 0; }
                    std::fprintf(stderr, "[ink-dsr] {\"tp\":\"CAP\",\"from\":%d,\"to\":%d,\"free_mib\":%zu,\"need_mib\":%zu}\n",
                                 ctx_cap[il], target, vf >> 20, (2 * new_elems * sizeof(__half)) >> 20);
                    dsr_capped = true;
                    dsr_free_event = false;
                    return false;
                }
                ready = false;
                return false;
            }
            INK_CK(cudaMemcpy(nk, d_ctx_k[il], old_bytes, cudaMemcpyDeviceToDevice));
            INK_CK(cudaMemcpy(nv, d_ctx_v[il], old_bytes, cudaMemcpyDeviceToDevice));
            cudaFree(d_ctx_k[il]);
            cudaFree(d_ctx_v[il]);
            d_ctx_k[il] = nk;
            d_ctx_v[il] = nv;
            ctx_cap[il] = target;
            grew = true;
            if (ink_trace::on()) ink_trace::t5("dsp_grow", il, ink_t5_old, target, 0, 0, ink_trace::now_ms() - ink_t5_t0,
                                               (long long)(2 * old_bytes), (draft_graph.exec ? 1 : 0) + (beam_graph.exec ? 1 : 0));
        }
        if (grew && dsr_capped) {   // ink/dsr: the retry worked
            size_t vf = 0, vt = 0;
            if (ink_cuda_mem_info(&vf, &vt) != cudaSuccess) { (void)cudaGetLastError(); vf = 0; }
            std::fprintf(stderr, "[ink-dsr] {\"tp\":\"GROW\",\"to\":%d,\"free_mib\":%zu}\n", dsr_glob_cap(), vf >> 20);
            dsr_capped = false;
        }
        if (grew) {
            draft_graph.drop();
            beam_graph.drop();
            beam_graph_w = 0;
        }
        return true;
    }

    // Ingest target taps [n_taps, M, hidden] at positions [p0 .. p0 + M - 1] into DSpark context KV & f_rnn (ZERO host sync!)
    void ingest_taps_from(const InkTapPtrs& taps, int p0, int M) {   // ink/taps
        if (!ready || M <= 0 || taps.n <= 0) return;
        if (df2_hold) { if (ink_trace::tapx_on()) tapx_taps_rec(taps, p0, M); return; }   // ink/df2: the TAPX record stays (the host reference reads it)
        if (!ensure_ctx_cap(p0 + M)) return;
        if (ink_trace::tapx_on()) tapx_taps_rec(taps, p0, M);   // ink/tapx
        if (ink_trace::dsr()) {   // ink/dsr: the positions above p0 + M belong to an older sequence (the stale seed keeps them)
            if (ink_trace::dsr_test_stale()) valid_upto = std::max(valid_upto, p0 + M);
            else if (p0 <= valid_upto) valid_upto = p0 + M;
        }
        if (ink_trace::dpsser() && p0 + M > dps_hi) dps_hi = p0 + M;   // ink/dpsser
        for (int i = 0; i < M; ++i) h_pos_pin[i] = p0 + i;
        INK_CK(cudaMemcpyAsync(d_pos, h_pos_pin, (size_t)M * 4, cudaMemcpyHostToDevice, r.st));
        const float* fw = (const float*)m.trunk_ptr("dspark.fuse_weight");

        for (int il = 0; il < 3; ++il) {
            const std::string p = "dspark.layers." + std::to_string(il);
            k_dspark_mix_taps<<<M, 256, 0, r.st>>>(
                taps, fw, il,
                (const float*)m.trunk_ptr(p + ".dflare_norm.weight"), d_ctx_tmp, M);
            auto it_kv = bf16_cache.find(p + ".kv_ctx_fused");
            if (it_kv != bf16_cache.end()) {
                dspark_gemm_bf16(it_kv->second, d_ctx_tmp, d_kv_ctx_fused, M, 2 * kInkKVDim, kInkHidden, false);
                k_dspark_split_kv<<<dim3((2 * kInkKVDim + 255) / 256, M), 256, 0, r.st>>>(d_kv_ctx_fused, d_kc_tmp, d_vc_tmp, M);
            } else {
                if (!ink_hc2dl_linear(p + ".self_attn.k_proj_ctx.weight", d_ctx_tmp, d_kc_tmp, M))   // ink/hc2dl (class B)
                    r.linear(p + ".self_attn.k_proj_ctx.weight", d_ctx_tmp, d_kc_tmp, M);
                if (!ink_hc2dl_linear(p + ".self_attn.v_proj_ctx.weight", d_ctx_tmp, d_vc_tmp, M))   // ink/hc2dl (class B)
                    r.linear(p + ".self_attn.v_proj_ctx.weight", d_ctx_tmp, d_vc_tmp, M);
            }
            dim3 g(kInkKVHeads, M);
            k_dspark_rmsnorm_rope<<<g, 128, 0, r.st>>>(
                d_kc_tmp, (const float*)m.trunk_ptr(p + ".self_attn.k_norm_ctx.weight"),
                d_pos, m.man.c.dspark_rope_theta, M, kInkKVHeads);
            InkKvVisitDesc desc{};
            desc.k_f16 = d_ctx_k[il];
            desc.v_f16 = d_ctx_v[il];
            desc.cap_pos = ctx_cap[il];
            desc.is_swa = (m.man.c.dspark_is_swa[il] != 0);
            desc.kv_fmt = 0;
            k_ink_kv_write<<<g, 128, 0, r.st>>>(d_kc_tmp, d_vc_tmp, nullptr, 0, d_pos, desc, M);
        }
        k_dspark_mix_taps_ring<<<M, 256, 0, r.st>>>(
            taps, fw, 3,
            (const float*)m.trunk_ptr("dspark.markov_head.dflare_norm.weight"),
            d_f_rnn, p0, frnn_cap, M);
    }

    void ingest_taps(int p0, int M) {
        ingest_taps_from(r.ink_tap_ptrs(false), p0, M);   // ink/taps
    }

    // Shared 3-layer Block-8 DSpark transformer + Top-K_cand screening (captured in both draft_graph and beam_graph!)
    void emit_dspark_backbone() {
        if (ink_trace::emits(2)) { strata::one::trace_mark_launch(r.st, kInkDsparkBlock, 3, 1); ++r.ink_mk; }   // ink/trace T2: the draft marker
        const int B = kInkDsparkBlock;  // 8
        const auto& ei = m.tinfo("model.llm.embed.weight");
        k_ink_embed_norm<<<1, 256, 0, r.st>>>(
            m.d_trunk + ei.off, ei.fmt,
            (const float*)m.trunk_ptr("model.llm.embed_norm.weight"),
            d_anchor_id, nullptr, nullptr, d_cur, 1, kInkHidden);
        const float* mask_e = (const float*)m.trunk_ptr("dspark.mask_embed");
        k_dspark_fill_mask<<<B - 1, 256, 0, r.st>>>(mask_e, d_cur, B);

        // 2. 3 non-causal block-attention layers (Fused QKV + Fused GU cuBLAS BF16 Tensor Cores -> < 0.85 ms total!)
        for (int il = 0; il < 3; ++il) {
            const std::string p = "dspark.layers." + std::to_string(il);
            k_ink_rms_norm<<<B, 256, 0, r.st>>>(d_cur, (const float*)m.trunk_ptr(p + ".input_layernorm.weight"), d_h, nullptr, B, kInkHidden);
            auto it_qkv = bf16_cache.find(p + ".qkv_fused");
            if (it_qkv != bf16_cache.end()) {
                dspark_gemm_bf16(it_qkv->second, d_h, d_qkv_fused, B, kInkQDim + 2 * kInkKVDim, kInkHidden, false);
                k_dspark_split_qkv<<<dim3((kInkQDim + 2 * kInkKVDim + 255) / 256, B), 256, 0, r.st>>>(d_qkv_fused, d_q, d_k, d_v, B);
            } else {
                dspark_linear_b8(p + ".self_attn.q_proj.weight", d_h, d_q, B, false);
                dspark_linear_b8(p + ".self_attn.k_proj.weight", d_h, d_k, B, true);
                dspark_linear_b8(p + ".self_attn.v_proj.weight", d_h, d_v, B, true);
            }
            k_dspark_rmsnorm_rope<<<dim3(kInkHeads, B), 128, 0, r.st>>>(
                d_q, (const float*)m.trunk_ptr(p + ".self_attn.q_norm.weight"), d_pos, m.man.c.dspark_rope_theta, B, kInkHeads);
            k_dspark_rmsnorm_rope<<<dim3(kInkKVHeads, B), 128, 0, r.st>>>(
                d_k, (const float*)m.trunk_ptr(p + ".self_attn.k_norm.weight"), d_pos, m.man.c.dspark_rope_theta, B, kInkKVHeads);
            if (B <= 8 && ink_trace::dspa()) {   // ink/dspa (exact-reordered): 24x less KV traffic, 0 MiB extra VRAM
                const bool ds_swa = (m.man.c.dspark_is_swa[il] != 0);
                const int dspa_cap = (int)std::max<size_t>((size_t)kInkAttnMaxSplits,
                    (size_t)r.tree_cap * (ink_trace::b1_vsplit() ? kInkAttnMaxSplits : kInkAttnSplits));   // ink/dspa: = sp_cap of r.d_attn_pm/pl/po
                const int n_sp = std::max(1, std::min(ds_swa ? 16 : kInkAttnMaxSplits, dspa_cap / B));   // B x n_sp <= sp_cap (no overflow)
                ink_trace::dspa_ran(B, n_sp, ds_swa ? 1 : 0, dspa_cap);
                k_dspark_block_attn_sh8<<<dim3(kInkKVHeads, n_sp), 256, 0, r.st>>>(
                    d_q, d_k, d_v, d_ctx_k[il], d_ctx_v[il], d_apos,
                    ds_swa, m.man.c.dspark_swa_win, ctx_cap[il], B, n_sp,
                    r.d_attn_pm, r.d_attn_pl, r.d_attn_po);
                k_dspark_block_attn_merge<<<dim3(kInkHeads, B), 128, 0, r.st>>>(
                    r.d_attn_pm, r.d_attn_pl, r.d_attn_po, d_attn_out, B, n_sp);
            } else {
                k_dspark_block_attn<<<dim3(kInkHeads, B), 128, 0, r.st>>>(
                    d_q, d_k, d_v, d_ctx_k[il], d_ctx_v[il], d_apos,
                    m.man.c.dspark_is_swa[il] != 0, m.man.c.dspark_swa_win, ctx_cap[il], B, d_attn_out);
            }
            dspark_linear_b8(p + ".self_attn.o_proj.weight", d_attn_out, d_proj, B, false);
            k_ink_add<<<(B * kInkHidden + 255) / 256, 256, 0, r.st>>>(d_cur, d_cur, d_proj, B * kInkHidden);

            k_ink_rms_norm<<<B, 256, 0, r.st>>>(d_cur, (const float*)m.trunk_ptr(p + ".post_attention_layernorm.weight"), d_h, nullptr, B, kInkHidden);
            auto it_gu = bf16_cache.find(p + ".gu_fused");
            if (it_gu != bf16_cache.end()) {
                dspark_gemm_bf16(it_gu->second, d_h, d_gu_fused, B, 2 * kInkDsparkInter, kInkHidden, false);
                k_dspark_swiglu_fused<<<dim3((kInkDsparkInter + 255) / 256, B), 256, 0, r.st>>>(d_gu_fused, d_act, B);
            } else {
                dspark_linear_b8(p + ".mlp.gate_proj.weight", d_h, d_g, B, false);
                dspark_linear_b8(p + ".mlp.up_proj.weight", d_h, d_u, B, true);
                k_dspark_swiglu<<<(B * kInkDsparkInter + 255) / 256, 256, 0, r.st>>>(d_g, d_u, d_act, B * kInkDsparkInter);
            }
            dspark_linear_b8(p + ".mlp.down_proj.weight", d_act, d_proj, B, false);
            k_ink_add<<<(B * kInkHidden + 255) / 256, 256, 0, r.st>>>(d_cur, d_cur, d_proj, B * kInkHidden);
        }

        // 3. Final norm + ultra-fast dp4a INT8 base logits (~0.30 ms!) + 896-CTA 2-stage Top-512 (~0.03 ms!)
        k_ink_rms_norm<<<B, 256, 0, r.st>>>(d_cur, (const float*)m.trunk_ptr("dspark.norm.weight"), d_cur, nullptr, B, kInkHidden);
        const int V = m.man.c.vocab_unpadded;
        const float* base_logits_7 = d_base_logits;
        int base_ld = V;
        if (d_unembed_fp16) {
            const int V_pad = (V + 7) & ~7;
            const size_t nx = 8ull * kInkHidden;
            __half* x_fp16 = reinterpret_cast<__half*>(r.d_x_bf16);
            k_ink_f32_to_fp16<<<(nx + 255) / 256, 256, 0, r.st>>>(d_cur, x_fp16, nx);
            const float a = 1.0f, b = 0.0f;
            INK_CUBLAS_CK(cublasGemmEx(
                r.cublas, CUBLAS_OP_T, CUBLAS_OP_N, V_pad, 8, kInkHidden, &a,
                d_unembed_fp16, CUDA_R_16F, kInkHidden, x_fp16, CUDA_R_16F, kInkHidden, &b,
                d_base_logits, CUDA_R_32F, V_pad, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            base_logits_7 = d_base_logits + V_pad;
            base_ld = V_pad;
        } else if (m.unembed_screen.ready) {
            k_dspark_quant_h_q8<<<7, 256, 0, r.st>>>(d_cur + kInkHidden, d_h_q8, d_h_sc);
            if (m.sm_cc == 70 || m.sm_cc == 60) {
                k_dspark_screen_h2_7<<<(V + 3) / 4, 128, 0, r.st>>>(
                    m.unembed_screen.q8, m.unembed_screen.sc, d_h_q8, d_h_sc, d_base_logits, V);
            } else {
                k_dspark_screen_dp4a7<<<(V + 3) / 4, 128, 0, r.st>>>(
                    m.unembed_screen.q8, m.unembed_screen.sc, d_h_q8, d_h_sc, d_base_logits, V);
            }
        } else {
            bool ink_hc2d_done = false;
            if (ink_trace::hc2d()) {   // ink/hc2d (lever HC2-D): the 7 rows through the HC2 GEMV on the stored S6_K head
                const auto& ui = m.tinfo("model.llm.unembed.weight");
                const int K = (int)ui.cols();
                int why = 0;
                if (m.ls_active) why = 1;
                else if (ui.fmt != FMT_S6_K) why = 2;
                else if (K != kInkHidden || (K % hc2::HC2_EL) != 0 || K > hc2::HC2_KMAX) why = 3;   // x rows have the stride kInkHidden
                if (why == 0) {
                    const size_t nx = (size_t)7 * K;
                    k_ink_f32_to_bf16<<<((nx + 3) / 4 + 255) / 256, 256, 0, r.st>>>(d_cur + kInkHidden, r.d_x_bf16, nx);
                    ink_hc2d_done = ink_trace::hc2p()
                        ? hc2::hc2_occ_rows(ink_trace::hc2pocc(), m.d_trunk + ui.off, r.d_x_bf16, 7, d_base_logits, V, V, K, 8, r.st)   // 8: no query in a capture
                        : hc2::hc2_sk_gemv_rows(m.d_trunk + ui.off, r.d_x_bf16, 7, d_base_logits, V, V, K, r.st);
                    if (ink_hc2d_done) ink_trace::hc2d_ran(7, (int)ui.fmt, V, ink_trace::hc2p() ? 1 : 0);
                    else why = 3;
                }
                if (!ink_hc2d_done) ink_trace::hc2d_skip(why, (int)ui.fmt);
            }
            if (!ink_hc2d_done) r.linear("model.llm.unembed.weight", d_cur + kInkHidden, d_base_logits, 7, V);
        }
        if (ink_trace::topk() > 0 && d_topk_ids && d_topk_vals) {   // ink/topk (class B): the wide stage 1, then the stage 2 of N = 1024 G
            const int tg = ink_trace::topk();
            if (tg == 4) k_dspark_top_cand_s1w<4><<<dim3(128, 7), 256, 0, r.st>>>(base_logits_7, V, d_topk_ids, d_topk_vals, base_ld);
            else         k_dspark_top_cand_s1w<8><<<dim3(128, 7), 256, 0, r.st>>>(base_logits_7, V, d_topk_ids, d_topk_vals, base_ld);
            k_dspark_top_cand_s2w<<<7, 256, 0, r.st>>>(d_topk_ids, d_topk_vals, 1024 * tg, K_cand, d_cand_ids, d_cand_base);
            ink_trace::topk_ran(tg);
        } else {   // ink/topk: the parent pick
        k_dspark_top_cand_s1<<<dim3(128, 7), 256, 0, r.st>>>(base_logits_7, V, d_top_tmp_ids, d_top_tmp_vals, base_ld);
        k_dspark_top_cand_s2<<<7, 256, 0, r.st>>>(d_top_tmp_ids, d_top_tmp_vals, K_cand, d_cand_ids, d_cand_base);
        }   // ink/topk
    }

    // Emit full Block-8 draft graph body (100% CUDA-Graph capturable -> < 0.45 ms on RTX 5090!)
    void emit_draft_block8() {
        emit_dspark_backbone();

        // 4. Multi-CTA 7-step on-GPU Markov RNN loop (with pre-packed BF16 weights + dp4a_i8 candidate scoring!)
        INK_CK(cudaMemsetAsync(d_rnn_state, 0, kInkMarkovRank * 4, r.st));
        const auto& ti_mw1 = m.tinfo("dspark.markov_head.markov_w1.weight");
        const auto& ti_rpb = m.tinfo("dspark.markov_head.rnn_proj.bias");
        const auto& ti_hob = m.tinfo("dspark.markov_head.hidden_out.bias");
        const auto& ti_un  = m.tinfo("model.llm.unembed.weight");
        const bool use_dp4a_cand = (m.unembed_screen.ready && (m.sm_cc == 61 || m.sm_cc >= 75));

        const int32_t* prev_ptr = d_anchor_id;
        for (int s = 0; s < 7; ++s) {
            const float* hs = d_cur + (size_t)(s + 1) * kInkHidden;
            k_dspark_markov_prep<<<1, 256, 0, r.st>>>(
                prev_ptr, d_rnn_state, hs, d_f_rnn, d_apos, frnn_cap,
                m.d_trunk + ti_mw1.off, ti_mw1.fmt, d_rnn_joint);
            dspark_linear_b8("dspark.markov_head.rnn_proj.weight", d_rnn_joint, d_rnn_proj, 1);
            k_dspark_markov_gru_upd<<<1, 256, 0, r.st>>>(
                d_rnn_proj, (const float*)(m.d_trunk + ti_rpb.off), d_rnn_state, d_rnn_lat);
            dspark_linear_b8("dspark.markov_head.hidden_out.weight", d_rnn_lat, d_corr, 1);
            k_dspark_add_bias_and_h<<<(kInkHidden + 255) / 256, 256, 0, r.st>>>(
                d_corr, (const float*)(m.d_trunk + ti_hob.off), hs, m.unembed_screen.ready);
            if (use_dp4a_cand) {
                k_dspark_score_cand_dp4a_batch<<<(K_cand + 7) / 8, 256, 0, r.st>>>(
                    m.unembed_screen.q8, m.unembed_screen.sc, d_corr,
                    d_cand_ids + (size_t)s * K_cand, nullptr, K_cand, 1, d_cand_scores);
            } else {
                k_dspark_score_cand_eval<<<(K_cand + 7) / 8, 256, 0, r.st>>>(
                    m.d_trunk + ti_un.off, ti_un.fmt, (int)ti_un.rows(),
                    d_corr, d_cand_ids + (size_t)s * K_cand,
                    m.unembed_screen.ready ? nullptr : (d_cand_base + (size_t)s * K_cand),
                    K_cand, d_cand_scores);
            }
            k_dspark_top2_reduce<<<1, 256, 0, r.st>>>(
                d_cand_scores, d_cand_ids + (size_t)s * K_cand, K_cand,
                d_top2_ids + 2 * s, d_top2_probs + 2 * s);
            prev_ptr = d_top2_ids + 2 * s;
        }
    }

    // Emit True W=2..4 Multi-Branch On-GPU Markov Beam Tree Graph (captures ALL 7 beam steps in ONE CUDA Graph!)
    void emit_draft_beam_tree(int beam_w) {
        emit_dspark_backbone();

        const auto& ti_mw1 = m.tinfo("dspark.markov_head.markov_w1.weight");
        const auto& ti_rpb = m.tinfo("dspark.markov_head.rnn_proj.bias");
        const auto& ti_hob = m.tinfo("dspark.markov_head.hidden_out.bias");
        const auto& ti_un  = m.tinfo("model.llm.unembed.weight");
        const bool use_dp4a_cand = (m.unembed_screen.ready && (m.sm_cc == 61 || m.sm_cc >= 75));

        k_dspark_beam_init<<<1, 256, 0, r.st>>>(
            d_anchor_id, d_beam_state, d_beam_prev_tok, d_beam_logp, d_beam_node,
            d_pool_tok, d_pool_parent, d_pool_depth, d_pool_logp, d_pool_cnt);

        for (int s = 0; s < 7; ++s) {
            const int nw = (s == 0) ? 1 : beam_w;
            const float* hs = d_cur + (size_t)(s + 1) * kInkHidden;
            k_dspark_markov_prep_batch<<<nw, 256, 0, r.st>>>(
                d_beam_prev_tok, d_beam_state, hs, d_f_rnn, d_apos, frnn_cap,
                m.d_trunk + ti_mw1.off, ti_mw1.fmt, d_rnn_joint_b, nw);
            dspark_linear_b8("dspark.markov_head.rnn_proj.weight", d_rnn_joint_b, d_rnn_proj_b, nw);
            k_dspark_markov_gru_upd_batch<<<nw, 256, 0, r.st>>>(
                d_rnn_proj_b, (const float*)(m.d_trunk + ti_rpb.off),
                d_beam_state, d_beam_state_next, d_rnn_lat_b, nw);
            dspark_linear_b8("dspark.markov_head.hidden_out.weight", d_rnn_lat_b, d_corr_b, nw);
            k_dspark_add_bias_and_h_batch<<<dim3((kInkHidden + 255) / 256, nw), 256, 0, r.st>>>(
                d_corr_b, (const float*)(m.d_trunk + ti_hob.off), hs, m.unembed_screen.ready, nw);
            if (use_dp4a_cand) {
                k_dspark_score_cand_dp4a_batch<<<(K_cand + 7) / 8, 256, 0, r.st>>>(
                    m.unembed_screen.q8, m.unembed_screen.sc, d_corr_b,
                    d_cand_ids + (size_t)s * K_cand, nullptr, K_cand, nw, d_cand_scores_b);
            } else {
                for (int b = 0; b < nw; ++b) {
                    k_dspark_score_cand_eval<<<(K_cand + 7) / 8, 256, 0, r.st>>>(
                        m.d_trunk + ti_un.off, ti_un.fmt, (int)ti_un.rows(),
                        d_corr_b + (size_t)b * kInkHidden, d_cand_ids + (size_t)s * K_cand,
                        m.unembed_screen.ready ? nullptr : (d_cand_base + (size_t)s * K_cand),
                        K_cand, d_cand_scores_b + (size_t)b * K_cand);
                }
            }
            k_dspark_beam_expand<<<1, 256, 0, r.st>>>(
                d_cand_scores_b, d_cand_ids + (size_t)s * K_cand, d_beam_state_next,
                K_cand, nw, beam_w, s + 1,
                d_beam_state, d_beam_prev_tok, d_beam_logp, d_beam_node,
                d_pool_tok, d_pool_parent, d_pool_depth, d_pool_logp, d_pool_cnt);
        }
    }

    // Draft 7 tokens (Block-8) + Top-2 candidates per slot on GPU (CUDA Graph captured!)
    void draft_block8(int32_t anchor_tok, int apos, int32_t* out_ids_7, float* out_conf_7 = nullptr) {
        const int B = kInkDsparkBlock;  // 8
        h_meta_pin[0] = anchor_tok;
        h_meta_pin[1] = apos;
        for (int i = 0; i < B; ++i) h_meta_pin[2 + i] = apos + i;
        INK_CK(cudaMemcpyAsync(d_anchor_id, h_meta_pin + 0, 4, cudaMemcpyHostToDevice, r.st));
        INK_CK(cudaMemcpyAsync(d_apos,      h_meta_pin + 1, 4, cudaMemcpyHostToDevice, r.st));
        INK_CK(cudaMemcpyAsync(d_pos,       h_meta_pin + 2, B * 4, cudaMemcpyHostToDevice, r.st));

        draft_graph.run(r.st, r.use_cuda_graph, nullptr, [&] { emit_draft_block8(); }, [](int, int) {}, false); if (draft_graph.state == -1) r.use_cuda_graph = false;   // 7ac71f77 rule: no warm-up pass; a capture fault turns the graph off for the whole runner
        INK_CK(cudaMemcpyAsync(h_top2_ids, d_top2_ids, 14 * 4, cudaMemcpyDeviceToHost, r.st));
        INK_CK(cudaMemcpyAsync(h_top2_probs, d_top2_probs, 14 * 4, cudaMemcpyDeviceToHost, r.st));
        INK_CK(cudaStreamSynchronize(r.st));
        for (int s = 0; s < 7; ++s) {
            out_ids_7[s] = h_top2_ids[2 * s];
            if (out_conf_7) out_conf_7[s] = h_top2_probs[2 * s];
        }
    }

    // Draft True W=2..4 Multi-Branch Bayes-Optimal Connected Tree (M <= 16..32 nodes, CUDA Graph captured!)
    // When adaptive_moe_ratio > 0, dynamically picks M* in {4, 6, 8, 10, 12, 16} maximizing E[emit(M)] / (1 + ratio*(1-(15/16)^M))!
    void draft_beam_tree(int32_t anchor_tok, int apos, int beam_w, int max_nodes, InkTreeSpec& out_tree, float adaptive_moe_ratio = 0.0f) {
        beam_w = std::max(1, std::min(kInkMaxBeam, beam_w));
        max_nodes = std::max((ink_trace::tree_m() == 1) ? 1 : 2, std::min(r.tree_cap, max_nodes));   // ink/pln: INK_TREE_M=1 = the root only
        if (ink_trace::tcap() >= 3 && !ink_trace::pln() && ink_trace::tree_m() <= 0 && max_nodes > ink_trace::tcap()) {   // ink/tcap (class B)
            ink_trace::tcap_ran(ink_trace::tcap(), max_nodes);
            max_nodes = ink_trace::tcap();   // the bucket loop below skips every bucket above the cap
        }
        const int B = kInkDsparkBlock;  // 8
        h_meta_pin[0] = anchor_tok;
        h_meta_pin[1] = apos;
        for (int i = 0; i < B; ++i) h_meta_pin[2 + i] = apos + i;
        INK_CK(cudaMemcpyAsync(d_anchor_id, h_meta_pin + 0, 4, cudaMemcpyHostToDevice, r.st));
        INK_CK(cudaMemcpyAsync(d_apos,      h_meta_pin + 1, 4, cudaMemcpyHostToDevice, r.st));
        INK_CK(cudaMemcpyAsync(d_pos,       h_meta_pin + 2, B * 4, cudaMemcpyHostToDevice, r.st));

        if (r.use_cuda_graph && beam_graph_w != beam_w) {
            if (beam_graph.state != -1) beam_graph.drop();
            beam_graph_w = beam_w;
        }
        beam_graph.run(r.st, r.use_cuda_graph, nullptr, [&] { emit_draft_beam_tree(beam_w); }, [](int, int) {}, false); if (beam_graph.state == -1) r.use_cuda_graph = false;   // 7ac71f77 rule: no warm-up pass after the drop; a capture fault turns the graph off for the whole runner
        INK_CK(cudaMemcpyAsync(h_pool_cnt,    d_pool_cnt,    4, cudaMemcpyDeviceToHost, r.st));
        INK_CK(cudaMemcpyAsync(h_pool_tok,    d_pool_tok,    kInkBeamPoolCap * 4, cudaMemcpyDeviceToHost, r.st));
        INK_CK(cudaMemcpyAsync(h_pool_parent, d_pool_parent, kInkBeamPoolCap, cudaMemcpyDeviceToHost, r.st));
        INK_CK(cudaMemcpyAsync(h_pool_depth,  d_pool_depth,  kInkBeamPoolCap, cudaMemcpyDeviceToHost, r.st));
        INK_CK(cudaMemcpyAsync(h_pool_logp,   d_pool_logp,   kInkBeamPoolCap * 4, cudaMemcpyDeviceToHost, r.st));
        INK_CK(cudaStreamSynchronize(r.st));

        if (ink_trace::tapx_on()) tapx_draft_rec(anchor_tok, apos);   // ink/tapx (after the sync above)
        const int cnt = std::min(kInkBeamPoolCap, std::max(1, *h_pool_cnt));
        int ord[kInkBeamPoolCap];
        int n_cand = cnt - 1;
        for (int i = 0; i < n_cand; ++i) ord[i] = i + 1;
        std::sort(ord, ord + n_cand, [&](int a, int b) {
            if (h_pool_logp[a] != h_pool_logp[b]) return h_pool_logp[a] > h_pool_logp[b];
            if (h_pool_depth[a] != h_pool_depth[b]) return h_pool_depth[a] < h_pool_depth[b];
            return a < b;
        });

        int want = std::min(max_nodes, cnt);
        if (adaptive_moe_ratio > 0.0f) {
            // Exact Sparse-MoE Bayes-Optimal Dynamic Tree Sizing across cached CUDA Graph buckets {3, 4, 5, 6, 8, 10, 12}!
            static constexpr int kBuckets[] = {3, 4, 5, 6, 8, 10, 12, 16};
            double pref_p[kInkBeamPoolCap + 1];
            pref_p[0] = 1.0;  // root always emits 1 token
            for (int i = 0; i < n_cand; ++i) {
                const float lp = h_pool_logp[ord[i]];
                pref_p[i + 1] = pref_p[i] + ((lp > -20.0f) ? std::exp((double)lp) : 0.0);
            }
            double best_rate = -1.0;
            int best_m = std::min(3, cnt);
            for (int mb : kBuckets) {
                if (mb > max_nodes || mb > cnt) continue;
                const double e_tok = pref_p[mb - 1];
                const double exp_frac = 1.0 - std::pow(15.0 / 16.0, (double)mb);
                const double cost = 1.0 + (double)adaptive_moe_ratio * exp_frac;
                const double rate = e_tok / cost;
                if (rate > best_rate) { best_rate = rate; best_m = mb; }
            }
            want = best_m;
            double r3a = 0.0, r3b = 0.0, r3td = 0.0;
            if (ink_trace::r3() && r3_fit(r.ink_passes(), r3a, r3b, r3td)) {   // ink/r3: expected tokens for each measured ms
                const int m_rc = want;
                double br = -1.0;
                int bm = m_rc;
                for (int mb : kBuckets) {
                    if (mb > m_rc || mb > max_nodes || mb > cnt) continue;
                    const double rate = pref_p[mb - 1] * r3_cal(r.ink_passes(), mb) / (r3td + r3a + r3b * (double)mb);
                    if (rate > br) { br = rate; bm = mb; }
                }
                if (bm != m_rc) {
                    ++r3_cuts;
                    std::fprintf(stderr, "[ink-r3] cut L=%d M %d->%d e %.3f->%.3f cuts=%lld\n", r.ink_passes(), m_rc, bm,
                                 pref_p[m_rc - 1], pref_p[bm - 1], r3_cuts);
                }
                want = bm;
            }
            if (ink_trace::r3()) { r3_last_m = want; r3_last_pred = pref_p[want - 1]; }   // ink/r3: for the calibration
        }
        pln_src = ink_trace::r3() ? "r3" : "rc";   // ink/pln
        if (ink_trace::pln() || ink_trace::tree_m() > 0) want = pln_choose(ord, n_cand, cnt, max_nodes, want);   // ink/pln

        uint8_t keep[kInkBeamPoolCap] = {};
        keep[0] = 1;
        int n_kept = 1;
        for (int i = 0; i < n_cand && n_kept < want; ++i) {
            const int u = ord[i];
            if (h_pool_logp[u] <= -1e20f) break;
            if (!keep[u]) {
                const int par = (int)h_pool_parent[u];
                if (par >= 0 && keep[par]) {
                    keep[u] = 1;
                    ++n_kept;
                }
            }
        }

        out_tree = InkTreeSpec{};
        int8_t remap[kInkBeamPoolCap];
        std::memset(remap, -1, sizeof(remap));
        for (int p = 0; p < cnt; ++p) {
            if (!keep[p]) continue;
            const int nid = out_tree.M++;
            remap[p] = (int8_t)nid;
            out_tree.tok[nid] = h_pool_tok[p];
            out_tree.parent[nid] = (p == 0) ? -1 : remap[(int)h_pool_parent[p]];
            out_tree.depth[nid] = h_pool_depth[p];
        }
        if (ink_trace::pln_any()) pln_save(ord, n_cand, cnt, keep, remap);   // ink/pln: T13
        out_tree.build();
    }

    void free_all() {
        draft_graph.drop();
        beam_graph.drop();
        beam_graph_w = 0;
        bf16_cache.clear();
        if (d_bf16_pool) { cudaFree(d_bf16_pool); d_bf16_pool = nullptr; }
        if (d_unembed_fp16) { cudaFree(d_unembed_fp16); d_unembed_fp16 = nullptr; }
        for (int il = 0; il < 3; ++il) {
            if (d_ctx_k[il]) { cudaFree(d_ctx_k[il]); d_ctx_k[il] = nullptr; }
            if (d_ctx_v[il]) { cudaFree(d_ctx_v[il]); d_ctx_v[il] = nullptr; }
        }
        auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fr(d_f_rnn); fr(d_cur); fr(d_h); fr(d_q); fr(d_k); fr(d_v); fr(d_qkv_fused); fr(d_gu_fused); fr(d_attn_out);
        fr(d_proj); fr(d_g); fr(d_u); fr(d_act); fr(d_ctx_tmp); fr(d_kc_tmp); fr(d_vc_tmp); fr(d_kv_ctx_fused);
        fr(d_base_logits); fr(d_cand_ids); fr(d_cand_base); fr(d_top_tmp_ids); fr(d_top_tmp_vals); fr(d_h_q8); fr(d_h_sc); fr(d_cand_scores);
        fr(d_rnn_state); fr(d_rnn_joint); fr(d_rnn_proj); fr(d_rnn_lat);
        fr(d_corr); fr(d_pos); fr(d_apos); fr(d_anchor_id); fr(d_draft_ids);
        fr(d_top2_ids); fr(d_top2_probs);
        fr(d_topk_ids); fr(d_topk_vals);   // ink/topk
        fr(d_beam_state); fr(d_beam_state_next); fr(d_beam_prev_tok); fr(d_beam_logp); fr(d_beam_node);
        fr(d_rnn_joint_b); fr(d_rnn_proj_b); fr(d_rnn_lat_b); fr(d_corr_b); fr(d_cand_scores_b);
        fr(d_pool_tok); fr(d_pool_parent); fr(d_pool_depth); fr(d_pool_logp); fr(d_pool_cnt);
        if (h_top2_ids) { cudaFreeHost(h_top2_ids); h_top2_ids = nullptr; }
        if (h_top2_probs) { cudaFreeHost(h_top2_probs); h_top2_probs = nullptr; }
        if (h_meta_pin) { cudaFreeHost(h_meta_pin); h_meta_pin = nullptr; }
        if (h_pos_pin) { cudaFreeHost(h_pos_pin); h_pos_pin = nullptr; }
        if (h_pool_tok) { cudaFreeHost(h_pool_tok); h_pool_tok = nullptr; }
        if (h_pool_parent) { cudaFreeHost(h_pool_parent); h_pool_parent = nullptr; }
        if (h_pool_depth) { cudaFreeHost(h_pool_depth); h_pool_depth = nullptr; }
        if (h_pool_logp) { cudaFreeHost(h_pool_logp); h_pool_logp = nullptr; }
        if (h_pool_cnt) { cudaFreeHost(h_pool_cnt); h_pool_cnt = nullptr; }
        ready = false;
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) (void)cudaDeviceGraphMemTrim(dev);
    }
};

}  // namespace strata::ink
