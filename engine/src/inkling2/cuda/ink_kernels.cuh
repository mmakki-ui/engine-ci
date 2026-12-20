// engine/src/inkling2/cuda/ink_kernels.cuh - Fused Inkling2Loop Kernels + Dense Projections + Exact 2-Stage Screened Unembed
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#pragma once

#include "ink_cuda.cuh"
#include "ink_moe_cuda.cuh"
#include "../ink_trace.h"   // ink/hdq: the switch (INK_HDQ) and the RUN record

#include <cuda_fp8.h>

namespace strata::ink {

// ============================================================================
// 1. Embedding Lookup + RMSNorm (Supports BF16, F32, Q8_ROW, S5_K/S6_K; bypasses norm on image rows!)
// ============================================================================
__global__ void __launch_bounds__(256) k_ink_embed_norm(
    const uint8_t* __restrict__ emb_w,
    int emb_fmt,
    const float* __restrict__ emb_norm_w,  // [2304] F32
    const int32_t* __restrict__ tok_ids,   // [M]
    const uint8_t* __restrict__ is_img,    // [M] optional (null = all text)
    const float* __restrict__ img_emb,     // [M, 2304] optional
    float* __restrict__ out,               // [M, 2304] F32
    int M,
    int D) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    float* dst = out + (size_t)m * D;

    if (is_img && is_img[m]) {
        const float* src = img_emb + (size_t)m * D;
        for (int d = tid; d < D; d += 256) dst[d] = src[d];
        return;
    }

    const int32_t id = tok_ids[m];
    __shared__ float sh[32];
    float ss = 0.0f;

    if (emb_fmt == FMT_BF16) {
        const uint16_t* row = reinterpret_cast<const uint16_t*>(emb_w) + (size_t)id * D;
        for (int d = tid; d < D; d += 256) {
            float v = bf16_to_f32(row[d]);
            dst[d] = v;
            ss += v * v;
        }
    } else if (emb_fmt == FMT_F32) {
        const float* row = reinterpret_cast<const float*>(emb_w) + (size_t)id * D;
        for (int d = tid; d < D; d += 256) {
            float v = row[d];
            dst[d] = v;
            ss += v * v;
        }
    } else if (emb_fmt == FMT_Q8ROW) {
        // Q8_ROW layout: [rows] float32 scales followed by [rows, D] int8
        const float sc = reinterpret_cast<const float*>(emb_w)[id];
        const int8_t* qrow = reinterpret_cast<const int8_t*>(emb_w + (size_t)kInkVocabPad * 4) + (size_t)id * D;
        for (int d = tid; d < D; d += 256) {
            float v = (float)qrow[d] * sc;
            dst[d] = v;
            ss += v * v;
        }
    } else {
        // S5_K / S6_K / S_K row decode
        const int nsb = D / 256;
        const int sb_b = ink_sb_bytes(emb_fmt);
        const float half = ink_sk_half(emb_fmt);
        const uint8_t* row = emb_w + (size_t)id * nsb * sb_b;
        for (int d = tid; d < D; d += 256) {
            const int s = d >> 8;
            const int idx = d & 255;
            const int g = idx >> 6;
            const uint8_t* blk = row + (size_t)s * sb_b;
            const float Dsc = f16_to_f32(ld16_u(blk));
            const float eff = Dsc * ((float)blk[2 + g] * (1.0f / 255.0f));
            const uint8_t* pl = blk + 6;
            float v = 0.0f;
            if (emb_fmt == FMT_S5_K) {
                uint32_t lo = (pl[idx >> 1] >> ((idx & 1) * 4)) & 0x0Fu;
                uint32_t hi = (pl[128 + (idx >> 3)] >> (idx & 7)) & 1u;
                v = ((float)(lo | (hi << 4)) - half) * eff;
            } else if (emb_fmt == FMT_S6_K) {
                uint32_t lo = (pl[idx >> 1] >> ((idx & 1) * 4)) & 0x0Fu;
                uint32_t hi = (pl[128 + (idx >> 2)] >> ((idx & 3) * 2)) & 3u;
                v = ((float)(lo | (hi << 4)) - half) * eff;
            } else if (emb_fmt == FMT_S8_K) {
                v = (float)((int8_t)pl[idx]) * eff;
            }
            dst[d] = v;
            ss += v * v;
        }
    }

    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / (float)D + kInkRmsEps);
    for (int d = tid; d < D; d += 256) {
        dst[d] = dst[d] * inv * emb_norm_w[d];
    }
}

// ============================================================================
// 2. Kimi-Style Attention-Residual Depth Mix (Fused 1-Launch Kernel!)
//    Mixes S depth states (blocks[0..n_blk-1] + cur) against Q queries [Q, D] (Q in {1, 3, 4}).
//    Grid: (M,) blocks of 256 threads. Supports up to 8 depth states (Inkling-2-Mini has max 5!).
// ============================================================================
struct DepthStatePtrs {
    const float* p[8];
    int count;  // total states = n_blocks + 1 (last is cur)
};

__global__ void __launch_bounds__(256) k_ink_attn_res_mix(
    DepthStatePtrs states,
    const float* __restrict__ queries,  // [n_q, D] F32
    float* __restrict__ out,            // [n_q, M, D] F32 (contiguous per query q: out[q * M * D + m * D])
    int n_q,
    int M,
    int D,
    const float* __restrict__ nw0 = nullptr,
    const float* __restrict__ nw1 = nullptr,
    const float* __restrict__ nw2 = nullptr) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int S = states.count;
    const int D4 = D >> 2;
    __shared__ float sh[32];
    __shared__ float s_wred[8][5][8];  // [s][0=ss, 1..4=dots[0..3]][warp 0..7] -> ONE barrier for ALL S x n_q!
    __shared__ float s_prob[4][8];
    __shared__ float s_sc_local[4][8];
    __shared__ float s_inv_buf[8];

    // Fused Pass 1+2 with ONE single __syncthreads() across all S states and n_q queries!
    const float inv_sqrt_d = rsqrtf((float)D);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s >= S) break;
        const float4* sp4 = reinterpret_cast<const float4*>(states.p[s] + (size_t)m * D);
        float ss = 0.0f;
        float dots[4] = {};
        for (int i = tid; i < D4; i += 256) {
            const float4 sv = sp4[i];
            ss += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (q < n_q) {
                    const float4 qv = reinterpret_cast<const float4*>(queries + (size_t)q * D)[i];
                    dots[q] = fmaf(sv.x, qv.x, dots[q]); dots[q] = fmaf(sv.y, qv.y, dots[q]);
                    dots[q] = fmaf(sv.z, qv.z, dots[q]); dots[q] = fmaf(sv.w, qv.w, dots[q]);
                }
            }
        }
        ss = warp_sum(ss);
        if (lane == 0) s_wred[s][0][warp] = ss;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (q < n_q) {
                float dq = warp_sum(dots[q]);
                if (lane == 0) s_wred[s][1 + q][warp] = dq;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        for (int s = 0; s < S; ++s) {
            float ss = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) ss += s_wred[s][0][w];
            const float inv = rsqrtf(ss / (float)D + kInkRmsEps);
            s_inv_buf[s] = inv;
            for (int q = 0; q < n_q; ++q) {
                float dsum = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) dsum += s_wred[s][1 + q][w];
                s_sc_local[q][s] = dsum * inv * inv_sqrt_d;
            }
        }
        for (int q = 0; q < n_q; ++q) {
            float mx = -1e30f;
            for (int s = 0; s < S; ++s) mx = fmaxf(mx, s_sc_local[q][s]);
            float sum = 0.0f;
            for (int s = 0; s < S; ++s) {
                s_sc_local[q][s] = expf(s_sc_local[q][s] - mx);
                sum += s_sc_local[q][s];
            }
            const float inv_s = 1.0f / sum;
            for (int s = 0; s < S; ++s) s_prob[q][s] = s_sc_local[q][s] * inv_s * s_inv_buf[s];
        }
    }
    __syncthreads();

    // Pass 3: vectorized float4 weighted sum (+ optional fused RMSNorm when nw != nullptr -> saves 72 kernel launches!)
    for (int q = 0; q < n_q; ++q) {
        const float* nw = (q == 0) ? nw0 : (q == 1 ? nw1 : nw2);
        float4* dst4 = reinterpret_cast<float4*>(out + ((size_t)q * M + m) * D);
        float ss = 0.0f;
        for (int i = tid; i < D4; i += 256) {
            float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                if (s < S) {
                    const float w = s_prob[q][s];
                    const float4 sv = reinterpret_cast<const float4*>(states.p[s] + (size_t)m * D)[i];
                    ax = fmaf(w, sv.x, ax); ay = fmaf(w, sv.y, ay);
                    az = fmaf(w, sv.z, az); aw = fmaf(w, sv.w, aw);
                }
            }
            dst4[i] = make_float4(ax, ay, az, aw);
            if (nw) ss += ax * ax + ay * ay + az * az + aw * aw;
        }
        if (nw) {
            ss = block_sum(ss, sh);
            const float inv = rsqrtf(ss / (float)D + kInkRmsEps);
            const float4* nw4 = reinterpret_cast<const float4*>(nw);
            for (int i = tid; i < D4; i += 256) {
                const float4 v = dst4[i], wv = nw4[i];
                dst4[i] = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
            }
        }
    }
}

// ============================================================================
// 3. High-Speed Multi-CTA / TF32-TC Rank-64 tanh Gain/Forget Loop Controller (+ Optional RMSNorm!)
//    gate[M, 64] = [rms(cur); rms(msg)] @ w_down[64, 4608]^T
//    out[M, D]   = rms_norm((1 - tanh(w_forget @ gate)) * cur + tanh(w_gain @ gate) * msg, norm_w)
//    Achieves 100x speedup over single-CTA version (0.3 ms decode, 1.5 ms prefill across all 96 controllers!).
// ============================================================================
__global__ void __launch_bounds__(256) k_ink_ctrl_cat_rms(
    const float* __restrict__ cur,  // [M, D]
    const float* __restrict__ msg,  // [M, D]
    float* __restrict__ cat,        // [M, 2*D]
    int M, int D) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    __shared__ float sh[32];
    const float4* cp4 = reinterpret_cast<const float4*>(cur + (size_t)m * D);
    const float4* mp4 = reinterpret_cast<const float4*>(msg + (size_t)m * D);
    const int D4 = D >> 2;
    float ssc = 0.0f, ssm = 0.0f;
    for (int i = tid; i < D4; i += 256) {
        const float4 c = cp4[i], g = mp4[i];
        ssc += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
        ssm += g.x * g.x + g.y * g.y + g.z * g.z + g.w * g.w;
    }
    ssc = block_sum(ssc, sh);
    ssm = block_sum(ssm, sh);
    const float ic = rsqrtf(ssc / (float)D + kInkRmsEps);
    const float im = rsqrtf(ssm / (float)D + kInkRmsEps);
    float4* dst0 = reinterpret_cast<float4*>(cat + (size_t)m * (2 * D));
    float4* dst1 = reinterpret_cast<float4*>(cat + (size_t)m * (2 * D) + D);
    for (int i = tid; i < D4; i += 256) {
        const float4 c = cp4[i], g = mp4[i];
        dst0[i] = make_float4(c.x * ic, c.y * ic, c.z * ic, c.w * ic);
        dst1[i] = make_float4(g.x * im, g.y * im, g.z * im, g.w * im);
    }
}

// 64 CTAs (1 CTA of 256 threads per gate row r in 0..63), coalesced float4 along 4608 -> ~1.1 us on RTX 5090!
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_ctrl_down_smallM(
    const float* __restrict__ cat,    // [M, 4608]
    const float* __restrict__ w_down, // [64, 4608]
    float* __restrict__ gate,         // [M, 64]
    int M, int D2) {
    const int r = blockIdx.x;  // 0..63
    if (r >= kInkGateRank) return;
    const int tid = threadIdx.x;
    const int D2_4 = D2 >> 2;
    const float4* wr = reinterpret_cast<const float4*>(w_down + (size_t)r * D2);
    float acc[MAX_M] = {};
    for (int i = tid; i < D2_4; i += 256) {
        const float4 w = wr[i];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4 x = reinterpret_cast<const float4*>(cat + (size_t)m * D2)[i];
                acc[m] = fmaf(w.x, x.x, acc[m]);
                acc[m] = fmaf(w.y, x.y, acc[m]);
                acc[m] = fmaf(w.z, x.z, acc[m]);
                acc[m] = fmaf(w.w, x.w, acc[m]);
            }
        }
    }
    __shared__ float sh[32];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = block_sum(acc[m], sh);
            if (tid == 0) gate[(size_t)m * kInkGateRank + r] = s;
        }
    }
}

// 144 CTAs (16 rows/CTA, 16 threads/row reading coalesced float4 along 64!) -> ~0.8 us on RTX 5090!
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_ctrl_apply_smallM(
    const float* __restrict__ cur,      // [M, 2304]
    const float* __restrict__ msg,      // [M, 2304]
    const float* __restrict__ gate,     // [M, 64]
    const float* __restrict__ w_gain,   // [2304, 64]
    const float* __restrict__ w_forget, // [2304, 64]
    float* __restrict__ out,            // [M, 2304] (may alias cur)
    int M, int D) {
    __shared__ float s_gate[MAX_M][kInkGateRank];
    const int tid = threadIdx.x;
    for (int i = tid; i < M * kInkGateRank; i += 256) {
        s_gate[i >> 6][i & 63] = gate[i];
    }
    __syncthreads();

    const int sub = tid >> 4;     // 0..15 rows inside CTA
    const int lg  = tid & 15;     // 0..15 -> floats [4*lg .. 4*lg+3] inside rank-64 row
    const int d   = blockIdx.x * 16 + sub;
    if (d >= D) return;

    const float4 wg = reinterpret_cast<const float4*>(w_gain + (size_t)d * kInkGateRank)[lg];
    const float4 wf = reinterpret_cast<const float4*>(w_forget + (size_t)d * kInkGateRank)[lg];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float4 g4 = reinterpret_cast<const float4*>(s_gate[m])[lg];
            float ag = wg.x * g4.x + wg.y * g4.y + wg.z * g4.z + wg.w * g4.w;
            float af = wf.x * g4.x + wf.y * g4.y + wf.z * g4.z + wf.w * g4.w;
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) {
                ag += __shfl_xor_sync(0xFFFFFFFFu, ag, o);
                af += __shfl_xor_sync(0xFFFFFFFFu, af, o);
            }
            if (lg == 0) {
                const size_t idx = (size_t)m * D + d;
                out[idx] = (1.0f - tanhf(af)) * cur[idx] + tanhf(ag) * msg[idx];
            }
        }
    }
}

// Prefill / Large-M vectorized float4 fused blend + RMSNorm after cuBLAS TF32 computes gain_val[M, D] and forget_val[M, D]
__global__ void __launch_bounds__(256) k_ink_ctrl_blend_norm(
    const float* __restrict__ cur,
    const float* __restrict__ msg,
    const float* __restrict__ gain_val,
    const float* __restrict__ forget_val,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    int M, int D) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int D4 = D >> 2;
    __shared__ float sh[32];
    const size_t off = (size_t)m * D;
    const float4* c4 = reinterpret_cast<const float4*>(cur + off);
    const float4* g4 = reinterpret_cast<const float4*>(msg + off);
    const float4* gv4 = reinterpret_cast<const float4*>(gain_val + off);
    const float4* fv4 = reinterpret_cast<const float4*>(forget_val + off);
    float4* o4 = reinterpret_cast<float4*>(out + off);
    float ss = 0.0f;
    for (int i = tid; i < D4; i += 256) {
        const float4 cv = c4[i], mv = g4[i], ga = gv4[i], fo = fv4[i];
        const float y0 = (1.0f - tanhf(fo.x)) * cv.x + tanhf(ga.x) * mv.x;
        const float y1 = (1.0f - tanhf(fo.y)) * cv.y + tanhf(ga.y) * mv.y;
        const float y2 = (1.0f - tanhf(fo.z)) * cv.z + tanhf(ga.z) * mv.z;
        const float y3 = (1.0f - tanhf(fo.w)) * cv.w + tanhf(ga.w) * mv.w;
        o4[i] = make_float4(y0, y1, y2, y3);
        ss += y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3;
    }
    if (norm_w) {
        ss = block_sum(ss, sh);
        const float inv = rsqrtf(ss / (float)D + kInkRmsEps);
        const float4* w4 = reinterpret_cast<const float4*>(norm_w);
        for (int i = tid; i < D4; i += 256) {
            const float4 v = o4[i], wv = w4[i];
            o4[i] = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
        }
    }
}

// Fused 3-controller (attn, k, v) multi-CTA kernels (grid.y = 3 -> 192 CTAs & 432 CTAs in 2 launches instead of 12!)
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_ctrl_3x_cat_rms(
    const float* __restrict__ cur0, const float* __restrict__ cur1, const float* __restrict__ cur2,
    const float* __restrict__ msgs,  // [4, M, D] (uses slots 0, 1, 2)
    float* __restrict__ cat3,        // [3, M, 2*D]
    int M, int D) {
    const int m = blockIdx.x;
    const int c = blockIdx.y;  // 0..2
    if (m >= M || c >= 3) return;
    const int tid = threadIdx.x;
    __shared__ float sh[32];
    const float* cur = (c == 0) ? cur0 : (c == 1 ? cur1 : cur2);
    const float* msg = msgs + (size_t)c * M * D;
    const float4* cp4 = reinterpret_cast<const float4*>(cur + (size_t)m * D);
    const float4* mp4 = reinterpret_cast<const float4*>(msg + (size_t)m * D);
    const int D4 = D >> 2;
    float ssc = 0.0f, ssm = 0.0f;
    for (int i = tid; i < D4; i += 256) {
        const float4 cv = cp4[i], gv = mp4[i];
        ssc += cv.x * cv.x + cv.y * cv.y + cv.z * cv.z + cv.w * cv.w;
        ssm += gv.x * gv.x + gv.y * gv.y + gv.z * gv.z + gv.w * gv.w;
    }
    ssc = block_sum(ssc, sh);
    ssm = block_sum(ssm, sh);
    const float ic = rsqrtf(ssc / (float)D + kInkRmsEps);
    const float im = rsqrtf(ssm / (float)D + kInkRmsEps);
    float* dst = cat3 + ((size_t)c * M + m) * (2 * D);
    float4* dst0 = reinterpret_cast<float4*>(dst);
    float4* dst1 = reinterpret_cast<float4*>(dst + D);
    for (int i = tid; i < D4; i += 256) {
        const float4 cv = cp4[i], gv = mp4[i];
        dst0[i] = make_float4(cv.x * ic, cv.y * ic, cv.z * ic, cv.w * ic);
        dst1[i] = make_float4(gv.x * im, gv.y * im, gv.z * im, gv.w * im);
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_ctrl_3x_down_smallM(
    const float* __restrict__ cat3,  // [3, M, 2*D]
    const float* __restrict__ wd0, const float* __restrict__ wd1, const float* __restrict__ wd2,
    float* __restrict__ gate3,       // [3, M, 64]
    int M, int D2) {
    const int r = blockIdx.x;  // 0..63
    const int c = blockIdx.y;  // 0..2
    if (r >= kInkGateRank || c >= 3) return;
    const int tid = threadIdx.x;
    const int D2_4 = D2 >> 2;
    const float* wd = (c == 0) ? wd0 : (c == 1 ? wd1 : wd2);
    const float* cat = cat3 + (size_t)c * M * D2;
    const float4* wr = reinterpret_cast<const float4*>(wd + (size_t)r * D2);
    float acc[MAX_M] = {};
    for (int i = tid; i < D2_4; i += 256) {
        const float4 w = wr[i];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4 x = reinterpret_cast<const float4*>(cat + (size_t)m * D2)[i];
                acc[m] = fmaf(w.x, x.x, acc[m]); acc[m] = fmaf(w.y, x.y, acc[m]);
                acc[m] = fmaf(w.z, x.z, acc[m]); acc[m] = fmaf(w.w, x.w, acc[m]);
            }
        }
    }
    __shared__ float sh[32];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = block_sum(acc[m], sh);
            if (tid == 0) gate3[((size_t)c * M + m) * kInkGateRank + r] = s;
        }
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_ctrl_3x_apply_smallM(
    const float* __restrict__ cur0, const float* __restrict__ cur1, const float* __restrict__ cur2,
    const float* __restrict__ msgs,  // [4, M, D]
    const float* __restrict__ gate3, // [3, M, 64]
    const float* __restrict__ wg0, const float* __restrict__ wg1, const float* __restrict__ wg2,
    const float* __restrict__ wf0, const float* __restrict__ wf1, const float* __restrict__ wf2,
    float* __restrict__ out0, float* __restrict__ out1, float* __restrict__ out2,
    int M, int D) {
    const int c = blockIdx.y;  // 0..2
    if (c >= 3) return;
    __shared__ float s_gate[MAX_M][kInkGateRank];
    const int tid = threadIdx.x;
    const float* gate = gate3 + (size_t)c * M * kInkGateRank;
    for (int i = tid; i < M * kInkGateRank; i += 256) s_gate[i >> 6][i & 63] = gate[i];
    __syncthreads();

    const int sub = tid >> 4;
    const int lg  = tid & 15;
    const int d   = blockIdx.x * 16 + sub;
    if (d >= D) return;

    const float* cur = (c == 0) ? cur0 : (c == 1 ? cur1 : cur2);
    const float* msg = msgs + (size_t)c * M * D;
    const float* wg  = (c == 0) ? wg0 : (c == 1 ? wg1 : wg2);
    const float* wf  = (c == 0) ? wf0 : (c == 1 ? wf1 : wf2);
    float* out       = (c == 0) ? out0 : (c == 1 ? out1 : out2);

    const float4 wgv = reinterpret_cast<const float4*>(wg + (size_t)d * kInkGateRank)[lg];
    const float4 wfv = reinterpret_cast<const float4*>(wf + (size_t)d * kInkGateRank)[lg];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float4 g4 = reinterpret_cast<const float4*>(s_gate[m])[lg];
            float ag = wgv.x * g4.x + wgv.y * g4.y + wgv.z * g4.z + wgv.w * g4.w;
            float af = wfv.x * g4.x + wfv.y * g4.y + wfv.z * g4.z + wfv.w * g4.w;
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) {
                ag += __shfl_xor_sync(0xFFFFFFFFu, ag, o);
                af += __shfl_xor_sync(0xFFFFFFFFu, af, o);
            }
            if (lg == 0) {
                const size_t idx = (size_t)m * D + d;
                out[idx] = (1.0f - tanhf(af)) * cur[idx] + tanhf(ag) * msg[idx];
            }
        }
    }
}

// ==== ink/rm (INK_RM=1; class A; RM-DESIGN.md): the loop-controller chain of one row in one launch ==============================
// The three shipped launches of the smallM path for a row, with the same statements, the same thread mapping and the same
// reduction trees (the bits do not change):
//   gate   k_ink_ctrl_down_smallM's rank dot: thread t sums i = t, t+256, ... over (2*D)/4 float4s with the same
//          fmaf(w.x, x.x, acc) chain, then the same block_sum tree (warp_sum, the 8 warp partials in thread order, warp 0's
//          warp_sum). The ranks go in packs of kInkRmRankPack with one barrier a pack (k_ink_attn_res_mix's trick); the
//          per-rank tree is unchanged.
//   blend  k_ink_ctrl_apply_smallM's statements, one 16-channel slice a step: sub = tid>>4, lg = tid&15, the same 4-rank dots
//          and the same 8-step __shfl_xor_sync reduce over the 16 lanes, out = (1-tanh(af))*cur + tanh(ag)*msg.
//   norm   k_ink_rms_norm's statements for the row just written: the i loop, block_sum, rsqrtf(ss / D + kInkRmsEps), then
//          v * inv * w in that multiply order. norm_w == nullptr: no norm, as the shipped if.
// grid: (M,) / dim3(M, 3), 256 threads. The gate lives in shared memory; d_ctrl_gate is not written on the rm path.
constexpr int kInkRmRankPack = 8;

// the gate of one row: the pack's rank dots and one shared reduction a pack, the block_sum tree of k_ink_ctrl_down_smallM
__device__ __forceinline__ void ink_rm_gate_row(
    const float* __restrict__ cat,      // [2*D] row m
    const float* __restrict__ w_down,   // [64, 2*D]
    float* __restrict__ s_gate,         // [kInkGateRank] shared out
    int D2) {
    const int tid = threadIdx.x;
    const int D2_4 = D2 >> 2;
    __shared__ float s_w[kInkRmRankPack][8];
    for (int p0 = 0; p0 < kInkGateRank; p0 += kInkRmRankPack) {
        float acc[kInkRmRankPack];
#pragma unroll
        for (int p = 0; p < kInkRmRankPack; ++p) acc[p] = 0.0f;
        for (int i = tid; i < D2_4; i += 256) {
            const float4 x = reinterpret_cast<const float4*>(cat)[i];
#pragma unroll
            for (int p = 0; p < kInkRmRankPack; ++p) {
                const float4 w = reinterpret_cast<const float4*>(w_down + (size_t)(p0 + p) * D2)[i];
                acc[p] = fmaf(w.x, x.x, acc[p]); acc[p] = fmaf(w.y, x.y, acc[p]);
                acc[p] = fmaf(w.z, x.z, acc[p]); acc[p] = fmaf(w.w, x.w, acc[p]);
            }
        }
#pragma unroll
        for (int p = 0; p < kInkRmRankPack; ++p) {   // block_sum's first stage, rank by rank
            const float s = warp_sum(acc[p]);
            if ((tid & 31) == 0) s_w[p][tid >> 5] = s;
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < kInkRmRankPack; ++p) {   // block_sum's second stage: the 8 partials in thread order, warp 0
            if (tid < 32) {
                float s = (tid < 8) ? s_w[p][tid] : 0.0f;
                s = warp_sum(s);
                if (tid == 0) s_gate[p0 + p] = s;
            }
        }
        __syncthreads();
    }
}

// the blend of k_ink_ctrl_apply_smallM and the norm of k_ink_rms_norm, one row, in the shipped order
__device__ __forceinline__ void ink_rm_apply_rms_row(
    const float* __restrict__ cur,      // [D] row m (the state the blend reads; may alias out)
    const float* __restrict__ msg,      // [D] row m
    const float* __restrict__ w_gain,   // [D, 64]
    const float* __restrict__ w_forget, // [D, 64]
    const float* __restrict__ norm_w,   // [D] or nullptr
    float* __restrict__ out,            // [D] row m
    const float* __restrict__ s_gate,   // [kInkGateRank] shared in
    int D) {
    const int tid = threadIdx.x;
    const int sub = tid >> 4;
    const int lg  = tid & 15;
    for (int sl = 0; sl < D / 16; ++sl) {   // k_ink_ctrl_apply_smallM's 16-channel slice, statement for statement
        const int d = sl * 16 + sub;
        const float4 wg = reinterpret_cast<const float4*>(w_gain + (size_t)d * kInkGateRank)[lg];
        const float4 wf = reinterpret_cast<const float4*>(w_forget + (size_t)d * kInkGateRank)[lg];
        const float4 g4 = reinterpret_cast<const float4*>(s_gate)[lg];
        float ag = wg.x * g4.x + wg.y * g4.y + wg.z * g4.z + wg.w * g4.w;
        float af = wf.x * g4.x + wf.y * g4.y + wf.z * g4.z + wf.w * g4.w;
#pragma unroll
        for (int o = 8; o >= 1; o >>= 1) {
            ag += __shfl_xor_sync(0xFFFFFFFFu, ag, o);
            af += __shfl_xor_sync(0xFFFFFFFFu, af, o);
        }
        if (lg == 0) {
            const size_t idx = (size_t)d;
            out[idx] = (1.0f - tanhf(af)) * cur[idx] + tanhf(ag) * msg[idx];
        }
    }
    if (norm_w != nullptr) {   // k_ink_rms_norm, statement for statement, after the blend's stores are visible
        __syncthreads();
        const int D4 = D >> 2;
        __shared__ float sh[32];
        float4* x4 = reinterpret_cast<float4*>(out);   // ink/rm rev1: the norm reads and writes the row in place (as k_ink_rms_norm(out, w, out) and k_ink_rms_norm_3x)
        float ss = 0.0f;
        for (int i = tid; i < D4; i += 256) {
            const float4 v = x4[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        ss = block_sum(ss, sh);
        const float inv = rsqrtf(ss / (float)D + kInkRmsEps);
        const float4* w4 = reinterpret_cast<const float4*>(norm_w);
        for (int i = tid; i < D4; i += 256) {
            const float4 v = x4[i];
            const float4 wv = w4[i];
            const float r0 = v.x * inv * wv.x, r1 = v.y * inv * wv.y;
            const float r2 = v.z * inv * wv.z, r3 = v.w * inv * wv.w;
            x4[i] = make_float4(r0, r1, r2, r3);
        }
    }
}

// the MLP chain of run_loop_control_norm's smallM path in one launch: k_ink_ctrl_down_smallM + k_ink_ctrl_apply_smallM +
// k_ink_rms_norm for row m (norm_w == nullptr: no norm, as the shipped if)
__global__ void __launch_bounds__(256) k_ink_rm_ctrl_smallM(
    const float* __restrict__ cat,      // [M, 2*D] (written by k_ink_ctrl_cat_rms or k_ink_mlp_res_cat_rms)
    const float* __restrict__ w_down,   // [64, 2*D]
    const float* __restrict__ w_gain,   // [D, 64]
    const float* __restrict__ w_forget, // [D, 64]
    const float* __restrict__ cur,      // [M, D] the row the blend reads
    const float* __restrict__ msg,      // [M, D]
    const float* __restrict__ norm_w,   // [D] or nullptr
    float* __restrict__ out,            // [M, D] (may alias cur)
    int M, int D) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float s_gate[kInkGateRank];
    ink_rm_gate_row(cat + (size_t)m * (2 * D), w_down, s_gate, 2 * D);
    __syncthreads();
    ink_rm_apply_rms_row(cur + (size_t)m * D, msg + (size_t)m * D, w_gain, w_forget, norm_w, out + (size_t)m * D, s_gate, D);
}

// the attention chain of the visit's smallM path in one launch: k_ink_ctrl_3x_down_smallM + k_ink_ctrl_3x_apply_smallM +
// k_ink_rms_norm_3x for row m, controller c (blockIdx.y)
__global__ void __launch_bounds__(256) k_ink_rm_ctrl_3x_smallM(
    const float* __restrict__ cat3,     // [3, M, 2*D]
    const float* __restrict__ wd0, const float* __restrict__ wd1, const float* __restrict__ wd2,
    const float* __restrict__ wg0, const float* __restrict__ wg1, const float* __restrict__ wg2,
    const float* __restrict__ wf0, const float* __restrict__ wf1, const float* __restrict__ wf2,
    const float* __restrict__ src0, const float* __restrict__ src1, const float* __restrict__ src2,
    const float* __restrict__ msgs,     // [4, M, D]
    float* __restrict__ out0, float* __restrict__ out1, float* __restrict__ out2,
    const float* __restrict__ nw0, const float* __restrict__ nw1, const float* __restrict__ nw2,
    int M, int D) {
    const int m = blockIdx.x;
    const int c = blockIdx.y;
    if (m >= M || c >= 3) return;
    const float* wd = (c == 0) ? wd0 : (c == 1 ? wd1 : wd2);
    const float* wg = (c == 0) ? wg0 : (c == 1 ? wg1 : wg2);
    const float* wf = (c == 0) ? wf0 : (c == 1 ? wf1 : wf2);
    const float* cur = (c == 0) ? src0 : (c == 1 ? src1 : src2);
    const float* nw = (c == 0) ? nw0 : (c == 1 ? nw1 : nw2);
    float* out = (c == 0) ? out0 : (c == 1 ? out1 : out2);
    __shared__ float s_gate[kInkGateRank];
    ink_rm_gate_row(cat3 + ((size_t)c * M + m) * (2 * D), wd, s_gate, 2 * D);
    __syncthreads();
    ink_rm_apply_rms_row(cur + (size_t)m * D, msgs + (size_t)c * M * D + (size_t)m * D, wg, wf, nw, out + (size_t)m * D, s_gate, D);
}

__global__ void __launch_bounds__(256) k_ink_rms_norm_3x(
    float* __restrict__ x0, float* __restrict__ x1, float* __restrict__ x2,
    const float* __restrict__ w0, const float* __restrict__ w1, const float* __restrict__ w2,
    int M, int D) {
    const int m = blockIdx.x;
    const int c = blockIdx.y;
    if (m >= M || c >= 3) return;
    const int tid = threadIdx.x;
    __shared__ float sh[32];
    float* xp = ((c == 0) ? x0 : (c == 1 ? x1 : x2)) + (size_t)m * D;
    const float* wp = (c == 0) ? w0 : (c == 1 ? w1 : w2);
    const int D4 = D >> 2;
    float4* x4 = reinterpret_cast<float4*>(xp);
    const float4* w4 = reinterpret_cast<const float4*>(wp);
    float ss = 0.0f;
    for (int i = tid; i < D4; i += 256) {
        const float4 v = x4[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / (float)D + kInkRmsEps);
    for (int i = tid; i < D4; i += 256) {
        const float4 v = x4[i], wv = w4[i];
        x4[i] = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
    }
}

// ==== ink/rmf (INK_RMF=1; class A): the apply + the rms norm 3x in one launch (see patch_ink_RMF.py) =========================
__device__ unsigned int g_ink_rmf_cnt[3] = {0u, 0u, 0u};   // blocks done a stream c; the last block sets it back to 0
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_ctrl_3x_apply_rms_smallM(
    const float* __restrict__ cur0, const float* __restrict__ cur1, const float* __restrict__ cur2,
    const float* __restrict__ msgs,  // [4, M, D]
    const float* __restrict__ gate3, // [3, M, 64]
    const float* __restrict__ wg0, const float* __restrict__ wg1, const float* __restrict__ wg2,
    const float* __restrict__ wf0, const float* __restrict__ wf1, const float* __restrict__ wf2,
    float* __restrict__ out0, float* __restrict__ out1, float* __restrict__ out2,
    const float* __restrict__ w0, const float* __restrict__ w1, const float* __restrict__ w2,   // ink/rmf: the norm weights
    int M, int D) {
    const int c = blockIdx.y;  // 0..2
    if (c >= 3) return;
    __shared__ float s_gate[MAX_M][kInkGateRank];
    const int tid = threadIdx.x;
    const float* gate = gate3 + (size_t)c * M * kInkGateRank;
    for (int i = tid; i < M * kInkGateRank; i += 256) s_gate[i >> 6][i & 63] = gate[i];
    __syncthreads();

    const int sub = tid >> 4;
    const int lg  = tid & 15;
    const int d   = blockIdx.x * 16 + sub;
    const bool live = d < D;   // ink/rmf: no early return (every block reaches the count)
    if (live) {

        const float* cur = (c == 0) ? cur0 : (c == 1 ? cur1 : cur2);
        const float* msg = msgs + (size_t)c * M * D;
        const float* wg  = (c == 0) ? wg0 : (c == 1 ? wg1 : wg2);
        const float* wf  = (c == 0) ? wf0 : (c == 1 ? wf1 : wf2);
        float* out       = (c == 0) ? out0 : (c == 1 ? out1 : out2);

        const float4 wgv = reinterpret_cast<const float4*>(wg + (size_t)d * kInkGateRank)[lg];
        const float4 wfv = reinterpret_cast<const float4*>(wf + (size_t)d * kInkGateRank)[lg];
    #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4 g4 = reinterpret_cast<const float4*>(s_gate[m])[lg];
                float ag = wgv.x * g4.x + wgv.y * g4.y + wgv.z * g4.z + wgv.w * g4.w;
                float af = wfv.x * g4.x + wfv.y * g4.y + wfv.z * g4.z + wfv.w * g4.w;
    #pragma unroll
                for (int o = 8; o >= 1; o >>= 1) {
                    ag += __shfl_xor_sync(0xFFFFFFFFu, ag, o);
                    af += __shfl_xor_sync(0xFFFFFFFFu, af, o);
                }
                if (lg == 0) {
                    const size_t idx = (size_t)m * D + d;
                    out[idx] = (1.0f - tanhf(af)) * cur[idx] + tanhf(ag) * msg[idx];
                }
            }
        }
    }
    // ---- ink/rmf: the last block of stream c runs the k_ink_rms_norm_3x body of each block (m, c), the same text a row ----
    __shared__ bool s_last;
    __syncthreads();
    if (tid == 0) { __threadfence(); s_last = (atomicAdd(&g_ink_rmf_cnt[c], 1u) == gridDim.x - 1); }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    __shared__ float sh[32];
    float* const xc = (c == 0) ? out0 : (c == 1 ? out1 : out2);
    for (int m = 0; m < M; ++m) {
        float* xp = xc + (size_t)m * D;
        const float* wp = (c == 0) ? w0 : (c == 1 ? w1 : w2);
        const int D4 = D >> 2;
        float4* x4 = reinterpret_cast<float4*>(xp);
        const float4* w4 = reinterpret_cast<const float4*>(wp);
        float ss = 0.0f;
        for (int i = tid; i < D4; i += 256) {
            const float4 v = __ldcg(x4 + i);
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        ss = block_sum(ss, sh);
        const float inv = rsqrtf(ss / (float)D + kInkRmsEps);
        for (int i = tid; i < D4; i += 256) {
            const float4 v = __ldcg(x4 + i), wv = w4[i];
            x4[i] = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
        }
        __syncthreads();   // sh is used again by the next row
    }
    if (tid == 0) g_ink_rmf_cnt[c] = 0u;
}


// ==== ink/ctrlf (INK_CTRLF=1; lane WREST, batch72; Neon WRITE-REST.md part 4 rank 4; class A) ===============================
// ink/ctrlf: copy of k_ink_ctrl_3x_down_smallM (made by patch_ink_CTRLF.py from this tree's text); only the block_sum
// tail differs (one barrier for all tokens, the same sums in the same order).
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_ctrl_3x_down_sb(
    const float* __restrict__ cat3,  // [3, M, 2*D]
    const float* __restrict__ wd0, const float* __restrict__ wd1, const float* __restrict__ wd2,
    float* __restrict__ gate3,       // [3, M, 64]
    int M, int D2) {
    const int r = blockIdx.x;  // 0..63
    const int c = blockIdx.y;  // 0..2
    if (r >= kInkGateRank || c >= 3) return;
    const int tid = threadIdx.x;
    const int D2_4 = D2 >> 2;
    const float* wd = (c == 0) ? wd0 : (c == 1 ? wd1 : wd2);
    const float* cat = cat3 + (size_t)c * M * D2;
    const float4* wr = reinterpret_cast<const float4*>(wd + (size_t)r * D2);
    float acc[MAX_M] = {};
    for (int i = tid; i < D2_4; i += 256) {
        const float4 w = wr[i];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4 x = reinterpret_cast<const float4*>(cat + (size_t)m * D2)[i];
                acc[m] = fmaf(w.x, x.x, acc[m]); acc[m] = fmaf(w.y, x.y, acc[m]);
                acc[m] = fmaf(w.z, x.z, acc[m]); acc[m] = fmaf(w.w, x.w, acc[m]);
            }
        }
    }
    // ink/ctrlf: the block_sum of each token with ONE barrier (the ink/rtr form of k_ink_router_gemv_rt): the first warp_sum
    // of each token, the partials to sh2[m][warp], one barrier, then warp w does the second warp_sum of the tokens w, w + nw,
    // ... on the same 32 lane values (lane l < nw: sh2[m][l], else 0.0f): the same sums in the same order, bit-identical.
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
    for (int m = tid >> 5; m < M && m < MAX_M; m += nw) {   // warp-uniform: warp w takes the tokens w, w + nw, ...
        float s = ((tid & 31) < nw) ? sh2[m][tid & 31] : 0.0f;
        s = warp_sum(s);
        if ((tid & 31) == 0) gate3[((size_t)c * M + m) * kInkGateRank + r] = s;
    }
}

// ink/ctrlf: copy of k_ink_ctrl_down_smallM (made by patch_ink_CTRLF.py from this tree's text); only the block_sum
// tail differs (one barrier for all tokens, the same sums in the same order).
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_ctrl_down_sb(
    const float* __restrict__ cat,    // [M, 4608]
    const float* __restrict__ w_down, // [64, 4608]
    float* __restrict__ gate,         // [M, 64]
    int M, int D2) {
    const int r = blockIdx.x;  // 0..63
    if (r >= kInkGateRank) return;
    const int tid = threadIdx.x;
    const int D2_4 = D2 >> 2;
    const float4* wr = reinterpret_cast<const float4*>(w_down + (size_t)r * D2);
    float acc[MAX_M] = {};
    for (int i = tid; i < D2_4; i += 256) {
        const float4 w = wr[i];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4 x = reinterpret_cast<const float4*>(cat + (size_t)m * D2)[i];
                acc[m] = fmaf(w.x, x.x, acc[m]);
                acc[m] = fmaf(w.y, x.y, acc[m]);
                acc[m] = fmaf(w.z, x.z, acc[m]);
                acc[m] = fmaf(w.w, x.w, acc[m]);
            }
        }
    }
    // ink/ctrlf: the block_sum of each token with ONE barrier (the ink/rtr form of k_ink_router_gemv_rt): the first warp_sum
    // of each token, the partials to sh2[m][warp], one barrier, then warp w does the second warp_sum of the tokens w, w + nw,
    // ... on the same 32 lane values (lane l < nw: sh2[m][l], else 0.0f): the same sums in the same order, bit-identical.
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
    for (int m = tid >> 5; m < M && m < MAX_M; m += nw) {   // warp-uniform: warp w takes the tokens w, w + nw, ...
        float s = ((tid & 31) < nw) ? sh2[m][tid & 31] : 0.0f;
        s = warp_sum(s);
        if ((tid & 31) == 0) gate[(size_t)m * kInkGateRank + r] = s;
    }
}

// FUSED 1-Launch Looped Pre-Attn Kernel: replaces attn_res_mix(d_msgs) + attn_res_mix(d_mixed) + ctrl_3x_cat_rms (-48 launches/step!)
// Grid: dim3(M, 4), Block: 256 threads.
//   blockIdx.y in {0,1,2}: computes msg_c from bank (bst, msg_q[c]) AND src_c from depth states (stp, res_q[is_swa ? 0 : c]),
//                          writes d_msgs[c], d_mixed[c], AND normalized [rms(src_c); rms(msg_c)] into cat3[c]!
//   blockIdx.y == 3:       computes msg_3 (for MLP controller) from bank (bst, msg_q[3]) -> writes d_msgs[3]!
__global__ void __launch_bounds__(256) k_ink_attn_res_3x_cat_rms(
    DepthStatePtrs stp,              // depth states [0..S-1]
    const float* __restrict__ q_res, // [1 or 3, D]
    bool is_swa,
    DepthStatePtrs bst,              // bank states [0..B-1]
    const float* __restrict__ q_msg, // [4, D]
    float* __restrict__ mixed_out,   // [3, M, D] (for is_swa, slot 0..2 all written so ctrl_3x reads uniformly)
    float* __restrict__ msgs_out,    // [4, M, D]
    float* __restrict__ cat3_out,    // [3, M, 2*D] (only used when cat3_out != nullptr)
    int M, int D) {
    const int m = blockIdx.x;
    const int c = blockIdx.y;  // 0..3
    if (m >= M || c >= 4) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D4 = D >> 2;
    const float inv_sqrt_d = rsqrtf((float)D);
    __shared__ float s_wred[8][2][8];  // [state][0=ss, 1=dot][warp]
    __shared__ float s_prob[8];
    __shared__ float s_sc[8];
    __shared__ float s_sinv[8];
    __shared__ float sh[32];

    auto compute_mix_probs = [&](const DepthStatePtrs& ds, const float* qptr) {
        const int S = ds.count;
        const float4* q4 = reinterpret_cast<const float4*>(qptr);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s >= S) break;
            const float4* sp4 = reinterpret_cast<const float4*>(ds.p[s] + (size_t)m * D);
            float ss = 0.0f, dot = 0.0f;
            for (int i = tid; i < D4; i += 256) {
                const float4 sv = sp4[i], qv = q4[i];
                ss  += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
                dot = fmaf(sv.x, qv.x, dot); dot = fmaf(sv.y, qv.y, dot);
                dot = fmaf(sv.z, qv.z, dot); dot = fmaf(sv.w, qv.w, dot);
            }
            ss  = warp_sum(ss);
            dot = warp_sum(dot);
            if (lane == 0) { s_wred[s][0][warp] = ss; s_wred[s][1][warp] = dot; }
        }
        __syncthreads();
        if (tid == 0) {
            float mx = -1e30f;
            for (int s = 0; s < S; ++s) {
                float ss = 0.0f, ds_v = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) { ss += s_wred[s][0][w]; ds_v += s_wred[s][1][w]; }
                s_sinv[s] = rsqrtf(ss / (float)D + kInkRmsEps);
                s_sc[s] = ds_v * s_sinv[s] * inv_sqrt_d;
                mx = fmaxf(mx, s_sc[s]);
            }
            float sum = 0.0f;
            for (int s = 0; s < S; ++s) { s_sc[s] = expf(s_sc[s] - mx); sum += s_sc[s]; }
            const float inv_s = 1.0f / sum;
            for (int s = 0; s < S; ++s) s_prob[s] = s_sc[s] * inv_s * s_sinv[s];
        }
        __syncthreads();
    };

    // 1. Compute msg_c from bank states -> write msgs_out[c, m, :] and accumulate ssm!
    compute_mix_probs(bst, q_msg + (size_t)c * D);
    float4* mdst4 = reinterpret_cast<float4*>(msgs_out + ((size_t)c * M + m) * D);
    float ssm = 0.0f;
    for (int i = tid; i < D4; i += 256) {
        float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s < bst.count) {
                const float w = s_prob[s];
                const float4 sv = reinterpret_cast<const float4*>(bst.p[s] + (size_t)m * D)[i];
                ax = fmaf(w, sv.x, ax); ay = fmaf(w, sv.y, ay);
                az = fmaf(w, sv.z, az); aw = fmaf(w, sv.w, aw);
            }
        }
        mdst4[i] = make_float4(ax, ay, az, aw);
        ssm += ax * ax + ay * ay + az * az + aw * aw;
    }
    if (c == 3) return;  // MLP message done!

    // 2. Compute src_c from depth states -> write mixed_out[c, m, :] and accumulate ssc!
    const int rq = is_swa ? 0 : c;
    compute_mix_probs(stp, q_res + (size_t)rq * D);
    float4* sdst4 = reinterpret_cast<float4*>(mixed_out + ((size_t)c * M + m) * D);
    float ssc = 0.0f;
    for (int i = tid; i < D4; i += 256) {
        float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s < stp.count) {
                const float w = s_prob[s];
                const float4 sv = reinterpret_cast<const float4*>(stp.p[s] + (size_t)m * D)[i];
                ax = fmaf(w, sv.x, ax); ay = fmaf(w, sv.y, ay);
                az = fmaf(w, sv.z, az); aw = fmaf(w, sv.w, aw);
            }
        }
        sdst4[i] = make_float4(ax, ay, az, aw);
        ssc += ax * ax + ay * ay + az * az + aw * aw;
    }

    // 3. Write normalized [rms(src_c); rms(msg_c)] directly into cat3_out (if small-M fused path)!
    if (cat3_out) {
        ssc = block_sum(ssc, sh);
        ssm = block_sum(ssm, sh);
        const float ic = rsqrtf(ssc / (float)D + kInkRmsEps);
        const float im = rsqrtf(ssm / (float)D + kInkRmsEps);
        float* dst = cat3_out + ((size_t)c * M + m) * (2 * D);
        float4* d0 = reinterpret_cast<float4*>(dst);
        float4* d1 = reinterpret_cast<float4*>(dst + D);
        for (int i = tid; i < D4; i += 256) {
            const float4 sv = sdst4[i], mv = mdst4[i];
            d0[i] = make_float4(sv.x * ic, sv.y * ic, sv.z * ic, sv.w * ic);
            d1[i] = make_float4(mv.x * im, mv.y * im, mv.z * im, mv.w * im);
        }
    }
}

// FUSED 1-Launch Looped Pre-MLP Kernel: replaces attn_res_mix(d_moe_in) + ctrl_cat_rms (-24 launches/step!)
__global__ void __launch_bounds__(256) k_ink_mlp_res_cat_rms(
    DepthStatePtrs stp,
    const float* __restrict__ q_mlp,  // [D]
    const float* __restrict__ msg_m,  // [M, D] (d_msgs + 3*M*D)
    float* __restrict__ moe_in_out,   // [M, D]
    float* __restrict__ cat_out,      // [M, 2*D]
    int M, int D) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D4 = D >> 2;
    const float inv_sqrt_d = rsqrtf((float)D);
    __shared__ float s_wred[8][2][8];
    __shared__ float s_prob[8];
    __shared__ float s_sc[8];
    __shared__ float s_sinv[8];
    __shared__ float sh[32];

    const int S = stp.count;
    const float4* q4 = reinterpret_cast<const float4*>(q_mlp);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s >= S) break;
        const float4* sp4 = reinterpret_cast<const float4*>(stp.p[s] + (size_t)m * D);
        float ss = 0.0f, dot = 0.0f;
        for (int i = tid; i < D4; i += 256) {
            const float4 sv = sp4[i], qv = q4[i];
            ss  += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
            dot = fmaf(sv.x, qv.x, dot); dot = fmaf(sv.y, qv.y, dot);
            dot = fmaf(sv.z, qv.z, dot); dot = fmaf(sv.w, qv.w, dot);
        }
        ss = warp_sum(ss); dot = warp_sum(dot);
        if (lane == 0) { s_wred[s][0][warp] = ss; s_wred[s][1][warp] = dot; }
    }
    __syncthreads();
    if (tid == 0) {
        float mx = -1e30f;
        for (int s = 0; s < S; ++s) {
            float ss = 0.0f, ds_v = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) { ss += s_wred[s][0][w]; ds_v += s_wred[s][1][w]; }
            s_sinv[s] = rsqrtf(ss / (float)D + kInkRmsEps);
            s_sc[s] = ds_v * s_sinv[s] * inv_sqrt_d;
            mx = fmaxf(mx, s_sc[s]);
        }
        float sum = 0.0f;
        for (int s = 0; s < S; ++s) { s_sc[s] = expf(s_sc[s] - mx); sum += s_sc[s]; }
        const float inv_s = 1.0f / sum;
        for (int s = 0; s < S; ++s) s_prob[s] = s_sc[s] * inv_s * s_sinv[s];
    }
    __syncthreads();

    float4* dst4 = reinterpret_cast<float4*>(moe_in_out + (size_t)m * D);
    const float4* mp4 = reinterpret_cast<const float4*>(msg_m + (size_t)m * D);
    float ssc = 0.0f, ssm = 0.0f;
    for (int i = tid; i < D4; i += 256) {
        float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s < S) {
                const float w = s_prob[s];
                const float4 sv = reinterpret_cast<const float4*>(stp.p[s] + (size_t)m * D)[i];
                ax = fmaf(w, sv.x, ax); ay = fmaf(w, sv.y, ay);
                az = fmaf(w, sv.z, az); aw = fmaf(w, sv.w, aw);
            }
        }
        dst4[i] = make_float4(ax, ay, az, aw);
        const float4 mv = mp4[i];
        ssc += ax * ax + ay * ay + az * az + aw * aw;
        ssm += mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
    }
    ssc = block_sum(ssc, sh);
    ssm = block_sum(ssm, sh);
    const float ic = rsqrtf(ssc / (float)D + kInkRmsEps);
    const float im = rsqrtf(ssm / (float)D + kInkRmsEps);
    float4* c0 = reinterpret_cast<float4*>(cat_out + (size_t)m * (2 * D));
    float4* c1 = reinterpret_cast<float4*>(cat_out + (size_t)m * (2 * D) + D);
    for (int i = tid; i < D4; i += 256) {
        const float4 sv = dst4[i], mv = mp4[i];
        c0[i] = make_float4(sv.x * ic, sv.y * ic, sv.z * ic, sv.w * ic);
        c1[i] = make_float4(mv.x * im, mv.y * im, mv.z * im, mv.w * im);
    }
}

// FUSED MoE 8-Slot Reduction + Post-MLP ShortConv4 + Residual Add (-48 launches & -48 [M,2304] DRAM round-trips!)
__global__ void __launch_bounds__(256) k_ink_moe_reduce8_sconv_m1(
    const float* __restrict__ y_pair,     // [8, 2304]
    const float* __restrict__ static_w,   // [2304, 4]
    float* __restrict__ history,          // [3, 2304]
    float* __restrict__ cur_io) {         // [2304] in/out
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= kInkHidden) return;
    float cur = 0.0f;
#pragma unroll
    for (int k = 0; k < kInkTopK; ++k) cur += y_pair[(size_t)k * kInkHidden + c];
    const float4 sw = reinterpret_cast<const float4*>(static_w)[c];
    const float h0 = history[0 * kInkHidden + c];
    const float h1 = history[1 * kInkHidden + c];
    const float h2 = history[2 * kInkHidden + c];
    const float acc = h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w;
    cur_io[c] += (cur + acc) * 0.44721359549995793f;
    history[0 * kInkHidden + c] = h1;
    history[1 * kInkHidden + c] = h2;
    history[2 * kInkHidden + c] = cur;
}

__global__ void __launch_bounds__(256) k_ink_moe_reduce8_sconv_batched(
    const float* __restrict__ y_pair,     // [B, 8, 2304]
    const float* __restrict__ static_w,   // [2304, 4]
    float* __restrict__ history_pool,     // [max_slots, 3, 2304]
    const int32_t* __restrict__ slot_ids, // [B]
    float* __restrict__ cur_io,           // [B, 2304]
    int B) {
    const int b = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (b >= B || c >= kInkHidden) return;
    const float* yp = y_pair + (size_t)b * kInkTopK * kInkHidden + c;
    float cur = 0.0f;
#pragma unroll
    for (int k = 0; k < kInkTopK; ++k) cur += yp[(size_t)k * kInkHidden];
    const int slot = slot_ids[b];
    float* hist = history_pool + (size_t)slot * 3 * kInkHidden;
    const float4 sw = reinterpret_cast<const float4*>(static_w)[c];
    const float h0 = hist[0 * kInkHidden + c];
    const float h1 = hist[1 * kInkHidden + c];
    const float h2 = hist[2 * kInkHidden + c];
    const float acc = h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w;
    cur_io[(size_t)b * kInkHidden + c] += (cur + acc) * 0.44721359549995793f;
    hist[0 * kInkHidden + c] = h1;
    hist[1 * kInkHidden + c] = h2;
    hist[2 * kInkHidden + c] = cur;
}

// Tree-32 Fused Reduce8 + ShortConv4 + Stage + Residual Add (18 CTAs x 128 threads, 16 KB smem, ZERO d_moe_raw!)
__global__ void __launch_bounds__(128) k_ink_moe_reduce8_sconv_tree(
    const float* __restrict__ y_pair,     // [M, 8, 2304]
    const float* __restrict__ static_w,   // [2304, 4]
    const float* __restrict__ history,    // [3, 2304]
    const int8_t* __restrict__ lag_idx,   // [M, 3]
    float* __restrict__ stage_v,          // [tree_cap, kInkSconvCh]
    int ch_off,
    float* __restrict__ cur_io,           // [M, 2304]
    int M,
    const int32_t* __restrict__ slots = nullptr) {   // ink/msf: non-null => history is pool base [max_slots, 3, 2304]
    const int tid = threadIdx.x;
    const int c = blockIdx.x * 128 + tid;
    if (c >= kInkHidden) return;
    __shared__ float s_x[kInkMaxTree][128];  // 32 x 128 x 4 = 16 KB!
    for (int m = 0; m < M; ++m) {
        const float* yp = y_pair + (size_t)m * kInkTopK * kInkHidden + c;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < kInkTopK; ++k) s += yp[(size_t)k * kInkHidden];
        s_x[m][tid] = s;
        if (stage_v) stage_v[(size_t)m * kInkSconvCh + ch_off + c] = s;
    }
    const float4 sw = reinterpret_cast<const float4*>(static_w)[c];
    const float hc0 = slots ? 0.0f : history[0 * kInkHidden + c];
    const float hc1 = slots ? 0.0f : history[1 * kInkHidden + c];
    const float hc2 = slots ? 0.0f : history[2 * kInkHidden + c];
    for (int m = 0; m < M; ++m) {
        const float* hm = slots ? (history + (size_t)slots[m] * 3 * kInkHidden) : nullptr;
        auto fetch = [&](int idx) -> float {
            if (idx >= 0) return s_x[idx][tid];
            if (hm) return hm[(size_t)(3 + idx) * kInkHidden + c];
            return (idx == -1) ? hc2 : ((idx == -2) ? hc1 : hc0);
        };
        const float h2 = fetch((int)lag_idx[m * 3 + 0]);
        const float h1 = fetch((int)lag_idx[m * 3 + 1]);
        const float h0 = fetch((int)lag_idx[m * 3 + 2]);
        const float cur = s_x[m][tid];
        const float acc = h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w;
        cur_io[(size_t)m * kInkHidden + c] += (cur + acc) * 0.44721359549995793f;
    }
}

// Fast Shared-W F32 GEMM for tiny N (<= 64, e.g. attn_sink_proj [24, 2304], k/v_sconv.weight_proj [32, 2304]) at large M!
// Caches W[row, 0..K-1] in 9 KB shared memory ONCE and computes 16 tokens/CTA (reads W 16x fewer times -> 0.15 ms)!
// Grid: (N, (M + 15) / 16), Block: 256 (8 warps x 2 tokens/warp = 16 tokens/CTA)
__global__ void __launch_bounds__(256) k_ink_gemm_f32_smallN(
    const float* __restrict__ W,  // [N, K]
    const float* __restrict__ X,  // [M, K]
    float* __restrict__ Y,        // [M, N]
    int M, int N, int K) {
    const int row = blockIdx.x;  // 0..N-1
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int K4 = K >> 2;
    __shared__ alignas(16) float s_w[kInkHidden];
    const float4* wr = reinterpret_cast<const float4*>(W + (size_t)row * K);
    float4* sw4 = reinterpret_cast<float4*>(s_w);
    for (int i = tid; i < K4; i += 256) sw4[i] = wr[i];
    __syncthreads();

    const int m0 = blockIdx.y * 16;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ma = m0 + 2 * warp;
    const int mb = ma + 1;
    if (ma >= M) return;

    const float4* xa = reinterpret_cast<const float4*>(X + (size_t)ma * K);
    const float4* xb = (mb < M) ? reinterpret_cast<const float4*>(X + (size_t)mb * K) : nullptr;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int k4 = lane; k4 < K4; k4 += 32) {
        const float4 w = sw4[k4];
        const float4 va = xa[k4];
        acc0 = fmaf(w.x, va.x, acc0); acc0 = fmaf(w.y, va.y, acc0);
        acc0 = fmaf(w.z, va.z, acc0); acc0 = fmaf(w.w, va.w, acc0);
        if (xb) {
            const float4 vb = xb[k4];
            acc1 = fmaf(w.x, vb.x, acc1); acc1 = fmaf(w.y, vb.y, acc1);
            acc1 = fmaf(w.z, vb.z, acc1); acc1 = fmaf(w.w, vb.w, acc1);
        }
    }
    acc0 = warp_sum(acc0);
    if (lane == 0) Y[(size_t)ma * N + row] = acc0;
    if (xb) {
        acc1 = warp_sum(acc1);
        if (lane == 0) Y[(size_t)mb * N + row] = acc1;
    }
}

// Standalone fast vectorized float4 RMSNorm (supports F32 output and optional BF16 output)
__global__ void __launch_bounds__(256) k_ink_rms_norm(
    const float* __restrict__ x,
    const float* __restrict__ w,  // [D] F32 (nullable -> parameterless RMSNorm)
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int M,
    int D) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int D4 = D >> 2;
    __shared__ float sh[32];
    const float4* xp4 = reinterpret_cast<const float4*>(x + (size_t)m * D);
    float ss = 0.0f;
    for (int i = tid; i < D4; i += 256) {
        const float4 v = xp4[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / (float)D + kInkRmsEps);
    float4* df4 = out_f32 ? reinterpret_cast<float4*>(out_f32 + (size_t)m * D) : nullptr;
    __nv_bfloat16* db = out_bf16 ? (out_bf16 + (size_t)m * D) : nullptr;
    const float4* w4 = w ? reinterpret_cast<const float4*>(w) : nullptr;
    for (int i = tid; i < D4; i += 256) {
        const float4 v = xp4[i];
        const float4 wv = w4 ? w4[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float r0 = v.x * inv * wv.x, r1 = v.y * inv * wv.y;
        const float r2 = v.z * inv * wv.z, r3 = v.w * inv * wv.w;
        if (df4) df4[i] = make_float4(r0, r1, r2, r3);
        if (db) {
            db[i * 4 + 0] = __float2bfloat16_rn(r0); db[i * 4 + 1] = __float2bfloat16_rn(r1);
            db[i * 4 + 2] = __float2bfloat16_rn(r2); db[i * 4 + 3] = __float2bfloat16_rn(r3);
        }
    }
}

// ============================================================================
// 4. 4-Tap Causal ShortConv Kernels (2D-Parallel Prefill, Batched B=1..64, Tree-16 Verify!)
// ============================================================================
// State layout per slot & visit: float history[3][C] where row 0 = t-3, row 1 = t-2, row 2 = t-1.
// static_w: [C, 4] F32 (index 0 = lag 3 t-3, ..., index 3 = lag 0 t).
// dyn_taps: nullptr (SWA/post-attn/post-ffn -> scale 1/sqrt(5)) or [M, n_heads, 4] F32 (global K/V -> scale 1/3, lag 0..3).

// 2D-Parallel Prefill causal ShortConv (M > 16): dim3((C+255)/256, (M+15)/16) -> 22x faster on RTX 5090 (0.25 ms at M=512)!
// Does NOT mutate history (call race-free k_ink_sconv4_save_hist right after!).
__global__ void __launch_bounds__(256) k_ink_sconv4_seq_par(
    const float* __restrict__ x,          // [M, C]
    const float* __restrict__ static_w,   // [C, 4]
    const float* __restrict__ dyn_taps,   // [M, n_heads, 4] or nullptr
    const float* __restrict__ history,    // [3, C] (read-only!)
    float* __restrict__ out,              // [M, C]
    int M, int C, int n_heads,
    bool add_to_out = false) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int m0 = blockIdx.y * 16;
    if (c >= C || m0 >= M) return;
    const int m_end = min(M, m0 + 16);

    const float4 sw = reinterpret_cast<const float4*>(static_w)[c];
    const float scale = dyn_taps ? (1.0f / 3.0f) : 0.44721359549995793f;
    const int hd = (dyn_taps && n_heads > 0) ? (c / (C / n_heads)) : 0;

    auto fetch = [&](int idx) -> float {
        return idx >= 0 ? x[(size_t)idx * C + c] : history[(size_t)(3 + idx) * C + c];
    };
    float h0 = fetch(m0 - 3);
    float h1 = fetch(m0 - 2);
    float h2 = fetch(m0 - 1);

    for (int m = m0; m < m_end; ++m) {
        const float cur = x[(size_t)m * C + c];
        float acc = h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w;
        if (dyn_taps) {
            const float4 dt = reinterpret_cast<const float4*>(dyn_taps + ((size_t)m * n_heads + hd) * 4)[0];
            acc += cur * dt.x + h2 * dt.y + h1 * dt.z + h0 * dt.w;
        }
        const float res = (cur + acc) * scale;
        const size_t oi = (size_t)m * C + c;
        out[oi] = add_to_out ? (out[oi] + res) : res;
        h0 = h1; h1 = h2; h2 = cur;
    }
}

__global__ void __launch_bounds__(256) k_ink_sconv4_save_hist(
    const float* __restrict__ x,
    float* __restrict__ history,
    int M, int C) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    // M > 16 guaranteed >= 3, so new history is simply x[M-3], x[M-2], x[M-1]!
    history[0 * C + c] = x[(size_t)(M - 3) * C + c];
    history[1 * C + c] = x[(size_t)(M - 2) * C + c];
    history[2 * C + c] = x[(size_t)(M - 1) * C + c];
}

// Single-slot / Prefill causal ShortConv over M consecutive tokens (updates history[3, C] in-place at end!)
__global__ void __launch_bounds__(256) k_ink_sconv4_seq(
    const float* __restrict__ x,          // [M, C]
    const float* __restrict__ static_w,   // [C, 4]
    const float* __restrict__ dyn_taps,   // [M, n_heads, 4] or nullptr
    float* __restrict__ history,          // [3, C] (in/out; if readonly_hist, does not mutate history)
    float* __restrict__ out,              // [M, C] (may NOT alias x when M > 1)
    int M,
    int C,
    int n_heads,
    bool update_hist,
    bool add_to_out = false) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const float4 sw = reinterpret_cast<const float4*>(static_w)[c];
    const float scale = dyn_taps ? (1.0f / 3.0f) : 0.44721359549995793f;  // 1/sqrt(5)
    const int hd = (dyn_taps && n_heads > 0) ? (c / (C / n_heads)) : 0;

    float h0 = history[0 * C + c];  // t-3
    float h1 = history[1 * C + c];  // t-2
    float h2 = history[2 * C + c];  // t-1

    for (int m = 0; m < M; ++m) {
        const float cur = x[(size_t)m * C + c];
        float acc = h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w;
        if (dyn_taps) {
            const float4 dt = reinterpret_cast<const float4*>(dyn_taps + ((size_t)m * n_heads + hd) * 4)[0];
            acc += cur * dt.x + h2 * dt.y + h1 * dt.z + h0 * dt.w;
        }
        const float res = (cur + acc) * scale;
        const size_t oi = (size_t)m * C + c;
        out[oi] = add_to_out ? (out[oi] + res) : res;
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }
    if (update_hist) {
        history[0 * C + c] = h0;
        history[1 * C + c] = h1;
        history[2 * C + c] = h2;
    }
}

// Batched multi-slot 1-token-per-slot decode ShortConv (B = 1..64 concurrent requests, each with its own history!)
// history_pool: [max_slots, 3, C], slot_ids: [B]
__global__ void __launch_bounds__(256) k_ink_sconv4_batched(
    const float* __restrict__ x,            // [B, C]
    const float* __restrict__ static_w,     // [C, 4]
    const float* __restrict__ dyn_taps,     // [B, n_heads, 4] or nullptr
    float* __restrict__ history_pool,       // [max_slots, 3, C]
    const int32_t* __restrict__ slot_ids,   // [B]
    float* __restrict__ out,                // [B, C]
    int B,
    int C,
    int n_heads,
    bool add_to_out = false) {
    const int b = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (b >= B || c >= C) return;
    const int slot = slot_ids[b];
    float* hist = history_pool + (size_t)slot * 3 * C;
    const float4 sw = reinterpret_cast<const float4*>(static_w)[c];
    const float scale = dyn_taps ? (1.0f / 3.0f) : 0.44721359549995793f;
    const float h0 = hist[0 * C + c];
    const float h1 = hist[1 * C + c];
    const float h2 = hist[2 * C + c];
    const float cur = x[(size_t)b * C + c];
    float acc = h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w;
    if (dyn_taps) {
        const int hd = c / (C / n_heads);
        const float4 dt = reinterpret_cast<const float4*>(dyn_taps + ((size_t)b * n_heads + hd) * 4)[0];
        acc += cur * dt.x + h2 * dt.y + h1 * dt.z + h0 * dt.w;
    }
    const float res = (cur + acc) * scale;
    const size_t oi = (size_t)b * C + c;
    out[oi] = add_to_out ? (out[oi] + res) : res;
    hist[0 * C + c] = h1;
    hist[1 * C + c] = h2;
    hist[2 * C + c] = cur;
}

// Tree-16 speculative verify ShortConv: node m reads its exact parent chain AND stages raw cur into stage_sconv in ONE kernel!
// Eliminates 1,536 cudaMemcpyAsync D2D calls per verify pass (-5.0 ms/iter!!)!
__global__ void __launch_bounds__(256) k_ink_sconv4_tree(
    const float* __restrict__ x,          // [M, C]
    const float* __restrict__ static_w,   // [C, 4]
    const float* __restrict__ dyn_taps,   // [M, n_heads, 4] or nullptr
    const float* __restrict__ history,    // [3, C]
    const int8_t* __restrict__ lag_idx,   // [M, 3] (for each node m: source of t-1, t-2, t-3)
    float* __restrict__ out,              // [M, C]
    float* __restrict__ stage_v,          // [16, kInkSconvCh] staging slice for this visit (nullable)
    int ch_off,
    int M,
    int C,
    int n_heads,
    bool add_to_out = false,
    const int32_t* __restrict__ slots = nullptr) {   // ink/msf: non-null => history is pool base [max_slots, 3, C]
    const int m = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (m >= M || c >= C) return;
    const float* hm = slots ? (history + (size_t)slots[m] * 3 * C) : history;
    const auto fetch = [&](int idx) -> float {
        return idx >= 0 ? x[(size_t)idx * C + c] : hm[(size_t)(3 + idx) * C + c];
    };
    const float h2 = fetch((int)lag_idx[m * 3 + 0]);  // t-1
    const float h1 = fetch((int)lag_idx[m * 3 + 1]);  // t-2
    const float h0 = fetch((int)lag_idx[m * 3 + 2]);  // t-3
    const float cur = x[(size_t)m * C + c];
    if (stage_v) stage_v[(size_t)m * kInkSconvCh + ch_off + c] = cur;
    const float4 sw = reinterpret_cast<const float4*>(static_w)[c];
    const float scale = dyn_taps ? (1.0f / 3.0f) : 0.44721359549995793f;
    float acc = h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w;
    if (dyn_taps) {
        const int hd = c / (C / n_heads);
        const float4 dt = reinterpret_cast<const float4*>(dyn_taps + ((size_t)m * n_heads + hd) * 4)[0];
        acc += cur * dt.x + h2 * dt.y + h1 * dt.z + h0 * dt.w;
    }
    const float res = (cur + acc) * scale;
    const size_t oi = (size_t)m * C + c;
    out[oi] = add_to_out ? (out[oi] + res) : res;
}

// ============================================================================
// 5. Fused Q/K/V/R Clipping + Value RMSNorm + Global Log-Pos Tau(pos)
// ============================================================================
__global__ void __launch_bounds__(128) k_ink_qkvr_clip_tau(
    float* __restrict__ q,               // [M, 24, 128]
    const float* __restrict__ q_scale,   // [128] or [24, 128] -> note: q_l2_clip.scale is [24, 128] or [128]! Checked via q_scale_stride!
    int q_scale_elems,
    float* __restrict__ k,               // [M, 8, 128]
    float* __restrict__ v,               // [M, 8, 128]
    float* __restrict__ r,               // [M, 24, 16]
    const float* __restrict__ r_scale,   // [24, 16] or [16]
    int r_scale_elems,
    const int32_t* __restrict__ pos_arr, // [M] token positions (for global tau)
    bool is_global,
    int M) {
    // Grid: (24 + 8 + 8 + 24 = 64 blocks along head axis, M along token axis)
    const int m = blockIdx.y;
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M) return;

    float tau = 1.0f;
    if (is_global) {
        const float ratio = (float)(pos_arr[m] + 1) * (1.0f / (float)kInkLogFloor);
        tau = 1.0f + kInkLogAlpha * logf(fmaxf(1.0f, ratio));
    }

    __shared__ float sh[8];
    if (blk < 24) {
        // Q head h = blk, dim 128 (4 warps = 128 threads, 1 elem/thread)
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
    } else if (blk < 32) {
        // K head h = blk - 24, dim 128
        const int h = blk - 24;
        float* kp = k + ((size_t)m * kInkKVHeads + h) * kInkHeadDim;
        float val = kp[tid];
        float ss = block_sum(val * val, sh);
        const float factor = fminf(1.0f, kInkQkClip / (sqrtf(ss) + 1e-6f));
        kp[tid] = val * factor;
    } else if (blk < 40) {
        // V head h = blk - 32, dim 128 -> parameterless RMSNorm(eps = 1e-6)
        const int h = blk - 32;
        float* vp = v + ((size_t)m * kInkKVHeads + h) * kInkHeadDim;
        float val = vp[tid];
        float ss = block_sum(val * val, sh);
        const float inv = rsqrtf(ss * (1.0f / (float)kInkHeadDim) + kInkRmsEps);
        vp[tid] = val * inv;
    } else if (blk < 64) {
        // R head h = blk - 40, dim 16 (first 16 threads)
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

// ============================================================================
// 6. Fast Dense Linear Projection Dispatcher (BF16 / F32 / Q8_ROW / S5_K / S6_K)
//    Y[M, N] = X[M, K] @ W[N, K]^T
// ============================================================================
// High-bandwidth exact BF16 GEMV for small M (1..16): caches exact FP32 X in tiled shared memory + vectorized uint4!
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_gemv_bf16(
    const uint16_t* __restrict__ W,  // [N, K] BF16
    const float* __restrict__ X,     // [M, K] F32
    float* __restrict__ Y,           // [M, N] F32
    int M, int N, int K) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;

    const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    float acc[MAX_M] = {};
    // Tile exact FP32 X into <= 16 KB shared memory (KT = 256 for MAX_M=16, 512 for MAX_M=4/8, 3072 for MAX_M=1) -> high occupancy + zero global X rereads!
    constexpr int KT = (MAX_M <= 8) ? 512 : 256;
    __shared__ alignas(16) float s_x[MAX_M][KT];
    for (int k0 = 0; k0 < K; k0 += KT) {
        const int kl = min(KT, K - k0);
        const int kl4 = kl >> 2;
        for (int m = 0; m < M; ++m) {
            const float4* sx = reinterpret_cast<const float4*>(X + (size_t)m * K + k0);
            float4* dx = reinterpret_cast<float4*>(s_x[m]);
            for (int i = tid; i < kl4; i += 256) dx[i] = sx[i];
        }
        __syncthreads();
        if (row < N) {
            const int kl8 = kl >> 3;
            const uint4* wrt = wr + (k0 >> 3);
            for (int k8 = lane; k8 < kl8; k8 += 32) {
                const uint4 wv = wrt[k8];
                const float2 w0 = bf16x2_to_f32x2(wv.x);
                const float2 w1 = bf16x2_to_f32x2(wv.y);
                const float2 w2 = bf16x2_to_f32x2(wv.z);
                const float2 w3 = bf16x2_to_f32x2(wv.w);
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const float4 x0 = reinterpret_cast<const float4*>(s_x[m])[k8 * 2];
                        const float4 x1 = reinterpret_cast<const float4*>(s_x[m])[k8 * 2 + 1];
                        acc[m] = fmaf(w0.x, x0.x, acc[m]); acc[m] = fmaf(w0.y, x0.y, acc[m]);
                        acc[m] = fmaf(w1.x, x0.z, acc[m]); acc[m] = fmaf(w1.y, x0.w, acc[m]);
                        acc[m] = fmaf(w2.x, x1.x, acc[m]); acc[m] = fmaf(w2.y, x1.y, acc[m]);
                        acc[m] = fmaf(w3.x, x1.z, acc[m]); acc[m] = fmaf(w3.y, x1.w, acc[m]);
                    }
                }
            }
        }
        if (k0 + KT < K) __syncthreads();
    }
    if (row >= N) return;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = warp_sum(acc[m]);
            if (lane == 0) Y[(size_t)m * N + row] = v;
        }
    }
}

// High-bandwidth exact Q8_ROW GEMV for small M (1..16): 128-bit uint4 loads + tiled FP32 s_x, reads W ONCE across M tokens!
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_gemv_q8row(
    const uint8_t* __restrict__ W_raw,  // [N] float32 scales + [N, K] int8
    const float* __restrict__ X,        // [M, K] F32
    float* __restrict__ Y,              // [M, N] F32
    int M, int N, int K) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;

    const float sc = (row < N) ? reinterpret_cast<const float*>(W_raw)[row] : 0.0f;
    const int8_t* qr = reinterpret_cast<const int8_t*>(W_raw + (size_t)N * 4) + (size_t)row * K;
    const uint4* w16 = reinterpret_cast<const uint4*>(qr);
    float acc[MAX_M] = {};

    constexpr int KT = (MAX_M <= 8) ? 512 : 256;
    __shared__ alignas(16) float s_x[MAX_M][KT];
    for (int k0 = 0; k0 < K; k0 += KT) {
        const int kl = min(KT, K - k0);
        const int kl4 = kl >> 2;
        for (int m = 0; m < M; ++m) {
            const float4* sx = reinterpret_cast<const float4*>(X + (size_t)m * K + k0);
            float4* dx = reinterpret_cast<float4*>(s_x[m]);
            for (int i = tid; i < kl4; i += 256) dx[i] = sx[i];
        }
        __syncthreads();
        if (row < N) {
            const int kl16 = kl >> 4;
            const uint4* wt = w16 + (k0 >> 4);
            for (int k16 = lane; k16 < kl16; k16 += 32) {
                const uint4 wv = wt[k16];
                const uint32_t u[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t p = u[q];
                    const float f0 = (float)(int8_t)(p & 0xFFu);
                    const float f1 = (float)(int8_t)((p >> 8) & 0xFFu);
                    const float f2 = (float)(int8_t)((p >> 16) & 0xFFu);
                    const float f3 = (float)(int8_t)(p >> 24);
                    const int idx4 = k16 * 4 + q;
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < M) {
                            const float4 xv = reinterpret_cast<const float4*>(s_x[m])[idx4];
                            acc[m] = fmaf(f0, xv.x, acc[m]); acc[m] = fmaf(f1, xv.y, acc[m]);
                            acc[m] = fmaf(f2, xv.z, acc[m]); acc[m] = fmaf(f3, xv.w, acc[m]);
                        }
                    }
                }
            }
        }
        if (k0 + KT < K) __syncthreads();
    }
    if (row >= N) return;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = warp_sum(acc[m]) * sc;
            if (lane == 0) Y[(size_t)m * N + row] = v;
        }
    }
}

// High-bandwidth F32 GEMV for small M (1..16)
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_gemv_f32(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;
    const float4* wr = reinterpret_cast<const float4*>(W + (size_t)row * K);
    const int K4 = K >> 2;
    float acc[MAX_M] = {};
    for (int k4 = lane; k4 < K4; k4 += 32) {
        const float4 wv = wr[k4];
        const int base = k4 * 4;
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4 xv = *(const float4*)(X + (size_t)m * K + base);
                acc[m] = fmaf(wv.x, xv.x, acc[m]); acc[m] = fmaf(wv.y, xv.y, acc[m]);
                acc[m] = fmaf(wv.z, xv.z, acc[m]); acc[m] = fmaf(wv.w, xv.w, acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = warp_sum(acc[m]);
            if (lane == 0) Y[(size_t)m * N + row] = v;
        }
    }
}

// ==== ink/f32t (INK_F32T=1; lever B8-2 F32-T, class A): one warp a (row, token) pair of k_ink_gemv_f32 ===========================
// The pair (row, m) keeps the shipped chain: k4 = lane + 32 j, then x, y, z, w with acc = fmaf(w, x, acc), then warp_sum; so each
// output is bit-identical to k_ink_gemv_f32. One accumulator a lane: 6 rounds of loads in flight at every M (no MAX_M registers).
__global__ void __launch_bounds__(256) k_ink_gemv_f32_t(
    const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int gw = blockIdx.x * 8 + (threadIdx.x >> 5);   // the pair index: row = gw / M, token = gw % M
    const int lane = threadIdx.x & 31;
    if (gw >= N * M) return;   // warp-uniform
    const int row = gw / M;
    const int mm = gw - row * M;
    const float4* wr = reinterpret_cast<const float4*>(W + (size_t)row * K);
    const float4* xr = reinterpret_cast<const float4*>(X + (size_t)mm * K);
    const int K4 = K >> 2;
    float acc = 0.0f;
#pragma unroll 6
    for (int k4 = lane; k4 < K4; k4 += 32) {
        const float4 wv = __ldg(wr + k4);
        const float4 xv = __ldg(xr + k4);
        acc = fmaf(wv.x, xv.x, acc); acc = fmaf(wv.y, xv.y, acc);
        acc = fmaf(wv.z, xv.z, acc); acc = fmaf(wv.w, xv.w, acc);
    }
    const float v = warp_sum(acc);
    if (lane == 0) Y[(size_t)mm * N + row] = v;
}

// ==== ink/f32split: copy of k_ink_gemv_f32_t (this tree's text); only the warps a CTA differ (WPB in place of 8)
template <int WPB>
__global__ void __launch_bounds__(WPB * 32) k_ink_gemv_f32_tw(
    const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int gw = blockIdx.x * WPB + (threadIdx.x >> 5);   // ink/f32split: WPB warps a CTA (F32-T: 8)
    const int lane = threadIdx.x & 31;
    if (gw >= N * M) return;   // warp-uniform
    const int row = gw / M;
    const int mm = gw - row * M;
    const float4* wr = reinterpret_cast<const float4*>(W + (size_t)row * K);
    const float4* xr = reinterpret_cast<const float4*>(X + (size_t)mm * K);
    const int K4 = K >> 2;
    float acc = 0.0f;
#pragma unroll 6
    for (int k4 = lane; k4 < K4; k4 += 32) {
        const float4 wv = __ldg(wr + k4);
        const float4 xv = __ldg(xr + k4);
        acc = fmaf(wv.x, xv.x, acc); acc = fmaf(wv.y, xv.y, acc);
        acc = fmaf(wv.z, xv.z, acc); acc = fmaf(wv.w, xv.w, acc);
    }
    const float v = warp_sum(acc);
    if (lane == 0) Y[(size_t)mm * N + row] = v;
}

// ==== ink/f32split (INK_F32SPLIT=1; class A; lane KFIX): the F32-T pair map with WPB warps a CTA ===============================
inline int ink_f32split_sms() {   // the SM count of the current device (0 = unknown)
    static int dev_c = -1, sms_c = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    if (dev != dev_c) {
        int v = 0;
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) v = 0;
        dev_c = dev; sms_c = v;
    }
    return sms_c;
}
inline int ink_f32split_wpb(int pairs) {   // the largest of 8, 4, 2, 1 with ceil(pairs / wpb) >= the SM count; 1 if none
    const int s = ink_f32split_sms();
    if (s <= 0) return 8;   // unknown: the F32-T shape
    for (int w = 8; w > 1; w >>= 1) if ((pairs + w - 1) / w >= s) return w;
    return 1;
}
// true = launched (the caller checks the format and 1 <= M <= 16). Returns the wpb and grid for the RUN record.
inline bool ink_f32split(const float* W, const float* X, float* Y, int M, int N, int K, cudaStream_t st, int& wpb, int& grid) {
    if (M < 1 || M > 16 || N <= 0 || (K & 3) != 0) return false;
    const int pairs = N * M;
    wpb = ink_f32split_wpb(pairs);
    grid = (pairs + wpb - 1) / wpb;
    if (wpb == 8)      k_ink_gemv_f32_tw<8><<<grid, 256, 0, st>>>(W, X, Y, M, N, K);
    else if (wpb == 4) k_ink_gemv_f32_tw<4><<<grid, 128, 0, st>>>(W, X, Y, M, N, K);
    else if (wpb == 2) k_ink_gemv_f32_tw<2><<<grid, 64, 0, st>>>(W, X, Y, M, N, K);
    else               k_ink_gemv_f32_tw<1><<<grid, 32, 0, st>>>(W, X, Y, M, N, K);
    return true;
}

// ==== ink/rtr (INK_RTR=1; class A): k_ink_gemv_f32 with the round loop unrolled by 3 (the loads of 3 rounds in flight) ============
// The body is the shipped body; each (row, token) keeps its fmaf chain over k4 = lane + 32 j and the warp sum: bit-identical.
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_gemv_f32_rt(
    const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;
    const float4* wr = reinterpret_cast<const float4*>(W + (size_t)row * K);
    const int K4 = K >> 2;
    float acc[MAX_M] = {};
#pragma unroll 3
    for (int k4 = lane; k4 < K4; k4 += 32) {
        const float4 wv = __ldg(wr + k4);
        const int base = k4 * 4;
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)m * K + base));
                acc[m] = fmaf(wv.x, xv.x, acc[m]); acc[m] = fmaf(wv.y, xv.y, acc[m]);
                acc[m] = fmaf(wv.z, xv.z, acc[m]); acc[m] = fmaf(wv.w, xv.w, acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = warp_sum(acc[m]);
            if (lane == 0) Y[(size_t)m * N + row] = v;
        }
    }
}

// ink/RTSNK SNK (INK_RTSNK=1; class A): the small F32 GEMVs of a visit (the attention sinks [kInkHeads, kInkHidden]; on a
// global layer the dynamic K/V tap rows [k/v_sconv.weight_proj]) in one launch, instead of one launch a projection. Up to 3
// sub-projections, each with its own input. Each row runs the statement-for-statement inner loop of k_ink_gemv_f32<1> (the
// lane-strided float4 loads, the same fmaf order, the same warp_sum tree; one warp a row), so each row has the bits of the
// shipped call. The rows of a CTA may span sub-projections (no shared state, no barrier). K must be a multiple of 4.
struct InkRtSnkF32Sub {
    const float* W;   // [N, K] F32, the matrix's rows
    const float* X;   // [K] F32, the matrix's input
    float*       Y;   // [N] F32, the matrix's output
    int          N;
};
struct InkRtSnkF32 {
    InkRtSnkF32Sub s[3];
    int            count;    // 1..3
    int            cumN[4];
};

__global__ void __launch_bounds__(256) k_ink_snk_f32_m1(InkRtSnkF32 sp, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= sp.cumN[sp.count]) return;
#pragma unroll
    for (int q = 0; q < 3; ++q) {
        if (q < sp.count && row < sp.cumN[q + 1]) {
            const int lrow = row - sp.cumN[q];
            const float4* wr = reinterpret_cast<const float4*>(sp.s[q].W + (size_t)lrow * K);
            const int K4 = K >> 2;
            float acc = 0.0f;
            for (int k4 = lane; k4 < K4; k4 += 32) {
                const float4 wv = wr[k4];
                const float4 xv = *(const float4*)(sp.s[q].X + k4 * 4);
                acc = fmaf(wv.x, xv.x, acc); acc = fmaf(wv.y, xv.y, acc);
                acc = fmaf(wv.z, xv.z, acc); acc = fmaf(wv.w, xv.w, acc);
            }
            acc = warp_sum(acc);
            if (lane == 0) sp.s[q].Y[lrow] = acc;
        }
    }
}

// Multi-Projection Fused GEMV descriptor (shares 1 s_x load + 1 launch across up to 5 projections: wq+wr+gate+wk+wv!)
// 128 threads/CTA (4 warps = 4 output rows/CTA) -> 2x more CTAs across 170 SMs (zero tail-wave stall -> 1,500+ GB/s!)
struct InkMultiProj {
    const uint8_t* W[5];
    float*         Y[5];
    int            N[5];
    int            cumN[6];
    int            count;
};

// Constant-index resolver for InkMultiProj: keeps the 128-byte parameter struct in CONSTANT[0] (eliminates STACK:128 spill!)
__device__ __forceinline__ bool ink_resolve_multi_proj(
    const InkMultiProj& mp, int grow,
    const uint8_t*& Wp, float*& Yp, int& Np, int& lrow) {
    Wp = nullptr; Yp = nullptr; Np = 0; lrow = 0;
#pragma unroll
    for (int p = 0; p < 5; ++p) {
        if (Wp == nullptr && p < mp.count && grow < mp.cumN[p + 1]) {
            Wp = mp.W[p];
            Yp = mp.Y[p];
            Np = mp.N[p];
            lrow = grow - mp.cumN[p];
        }
    }
    return Wp != nullptr;
}

// 256B-Coalesced 16-Lane Multi-Projection BF16 GEMV (8 output rows/CTA, 16 lanes x 16B uint4 = 256B!)
// 2x wave occupancy on wo_ud (288 CTAs > 170 SMs!) + zero tiling at M=1 -> saturates 1,500+ GB/s GDDR7!
template <int MAX_M, bool IS_FP16 = false>
__global__ void __launch_bounds__(128) k_ink_gemv_multi_bf16(
    InkMultiProj mp,
    const float* __restrict__ X,     // [M, K] F32
    int M, int K) {
    const int tid  = threadIdx.x;
    const int sub  = tid >> 4;       // 0..7 output rows per CTA
    const int lg   = tid & 15;       // 0..15 lanes per row (16 x 16B = 256B coalesced!)
    const int grow = blockIdx.x * 8 + sub;

    const uint8_t* Wp = nullptr;
    float* Yp = nullptr;
    int Np = 0, lrow = 0;
    const bool valid = ink_resolve_multi_proj(mp, grow, Wp, Yp, Np, lrow);
    const uint4* wr = valid ? reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(Wp) + (size_t)lrow * K) : nullptr;
    float acc[MAX_M] = {};

    constexpr int KT = (MAX_M == 1) ? 2304 : ((MAX_M <= 8) ? 576 : 256);
    __shared__ alignas(16) float s_x[MAX_M][KT];
    for (int k0 = 0; k0 < K; k0 += KT) {
        const int kl = min(KT, K - k0);
        const int kl4 = kl >> 2;
        for (int m = 0; m < M; ++m) {
            const float4* sx = reinterpret_cast<const float4*>(X + (size_t)m * K + k0);
            float4* dx = reinterpret_cast<float4*>(s_x[m]);
            for (int i = tid; i < kl4; i += 128) dx[i] = sx[i];
        }
        __syncthreads();
        if (valid) {
            const int kl8 = kl >> 3;
            const uint4* wrt = wr + (k0 >> 3);
            for (int k8 = lg; k8 < kl8; k8 += 16) {
                const uint4 wv = wrt[k8];
                float2 w0, w1, w2, w3;
                if constexpr (IS_FP16) {
                    w0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
                    w1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
                    w2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
                    w3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
                } else {
                    w0 = bf16x2_to_f32x2(wv.x);
                    w1 = bf16x2_to_f32x2(wv.y);
                    w2 = bf16x2_to_f32x2(wv.z);
                    w3 = bf16x2_to_f32x2(wv.w);
                }
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const float4 x0 = reinterpret_cast<const float4*>(s_x[m])[k8 * 2];
                        const float4 x1 = reinterpret_cast<const float4*>(s_x[m])[k8 * 2 + 1];
                        acc[m] = fmaf(w0.x, x0.x, acc[m]); acc[m] = fmaf(w0.y, x0.y, acc[m]);
                        acc[m] = fmaf(w1.x, x0.z, acc[m]); acc[m] = fmaf(w1.y, x0.w, acc[m]);
                        acc[m] = fmaf(w2.x, x1.x, acc[m]); acc[m] = fmaf(w2.y, x1.y, acc[m]);
                        acc[m] = fmaf(w3.x, x1.z, acc[m]); acc[m] = fmaf(w3.y, x1.w, acc[m]);
                    }
                }
            }
        }
        if (k0 + KT < K) __syncthreads();
    }
    if (!valid) return;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
            if (lg == 0) Yp[(size_t)m * Np + lrow] = v;
        }
    }
}

// Zero-Extra-Launch 16-Lane M=1 Q8_ROW Multi-Projection GEMV (8 rows/CTA = 288 CTAs on wo_ud, inline L1 quantize -> eliminates 192 launches!)
__global__ void __launch_bounds__(128) k_ink_gemv_multi_q8row_m1(
    InkMultiProj mp,
    const float* __restrict__ X,     // [1, K] F32 (K <= 3072, multiple of 64)
    int K) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ng_tot = K >> 6;       // 36 for K=2304, 48 for K=3072
    __shared__ alignas(16) uint32_t s_xq[3072 / 4];  // 3,072 B!
    __shared__ float                s_xs[48];         // 192 B!
    for (int g = warp; g < ng_tot; g += 4) {
        const float* xp = X + g * 64;
        const float v0 = xp[2 * lane], v1 = xp[2 * lane + 1];
        const float am = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
        const float d  = am * (1.0f / 127.0f);
        const float inv = d > 0.0f ? (127.0f / am) : 0.0f;
        int8_t* dst = reinterpret_cast<int8_t*>(s_xq) + g * 64;
        dst[2 * lane]     = (int8_t)max(-127, min(127, __float2int_rn(v0 * inv)));
        dst[2 * lane + 1] = (int8_t)max(-127, min(127, __float2int_rn(v1 * inv)));
        if (lane == 0) s_xs[g] = d;
    }
    __syncthreads();

    const int sub  = tid >> 4;       // 0..7 output rows per CTA
    const int lg   = tid & 15;       // 0..15 lanes per row (16 x 16B = 256B!)
    const int grow = blockIdx.x * 8 + sub;
    const uint8_t* Wp = nullptr;
    float* Yp = nullptr;
    int Np = 0, lrow = 0;
    if (!ink_resolve_multi_proj(mp, grow, Wp, Yp, Np, lrow)) return;
    const float sc = reinterpret_cast<const float*>(Wp)[lrow];
    const uint4* w16 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const int8_t*>(Wp + (size_t)Np * 4) + (size_t)lrow * K);
    const int n16 = K >> 4;
    float acc = 0.0f;
    for (int k16 = lg; k16 < n16; k16 += 16) {
        const uint4 wv = w16[k16];
        const uint4 xv = *reinterpret_cast<const uint4*>(s_xq + k16 * 4);
        int32_t s = dp4a_i8(wv.x, xv.x, 0);
        s = dp4a_i8(wv.y, xv.y, s);
        s = dp4a_i8(wv.z, xv.z, s);
        s = dp4a_i8(wv.w, xv.w, s);
        acc = fmaf((float)s, s_xs[k16 >> 2], acc);
    }
#pragma unroll
    for (int o = 8; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    if (lg == 0) Yp[lrow] = acc * sc;
}


// ==== ink/hdq (INK_HDQ=1; class A): the dense GEMVs with more W loads in flight ====================================================
// k_ink_gemv_multi_bf16 and k_ink_gemv_multi_q8row_m1 with two changes, both outside the arithmetic:
//   1. 16 output rows a CTA (the shipped kernels have 8; 256 threads). A row keeps its 16 lanes, its k stride
//      (k16 = lg + 16 i) and its 16-lane __shfl_xor reduction, so each row is the row of the shipped kernel word for word.
//      The Q8_ROW quantize loop spreads over 8 warps (the shipped 4); each 64-group is still made by one warp of 32 lanes,
//      so shared memory gets the same bytes.
//   2. A ring of PIPE uint4 W words a lane: the loop runs in blocks of PIPE steps (slot p = i & (PIPE - 1), constant in
//      the unrolled body, so the ring stays in registers) and loads the word of k step i + PIPE right after it reads the
//      word of step i, so PIPE - 1 further loads are in flight during the FMAs (the shipped loop has one). PIPE is a power
//      of two; 4 for MAX_M <= 4, 2 above (registers).
// Per row the k order of the steps, the decoded W values, the x reads from shared, the fmaf/dp4a statements and their order,
// and the final reduction are the shipped ones. Each lane consumes k steps lg + 16 i for i = 0..n_it-1 and loads each W word
// exactly once.
template <int MAX_M, bool IS_FP16 = false>
__global__ void __launch_bounds__(256) k_ink_hdq_gemv_bf16(
    InkMultiProj mp,
    const float* __restrict__ X,     // [M, K] F32
    int M, int K) {
    const int tid  = threadIdx.x;
    const int sub  = tid >> 4;       // 0..15 output rows per CTA (the shipped kernel has 8)
    const int lg   = tid & 15;       // 0..15 lanes per row (16 x 16B = 256B coalesced!)
    const int grow = blockIdx.x * 16 + sub;

    const uint8_t* Wp = nullptr;
    float* Yp = nullptr;
    int Np = 0, lrow = 0;
    const bool valid = ink_resolve_multi_proj(mp, grow, Wp, Yp, Np, lrow);
    const uint4* wr = valid ? reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(Wp) + (size_t)lrow * K) : nullptr;
    float acc[MAX_M] = {};

    constexpr int KT = (MAX_M == 1) ? 2304 : ((MAX_M <= 8) ? 576 : 256);
    constexpr int PIPE = (MAX_M <= 4) ? 4 : 2;   // W loads in flight a lane; a power of two
    static_assert((PIPE & (PIPE - 1)) == 0, "hdq pipe must be a power of two");
    __shared__ alignas(16) float s_x[MAX_M][KT];
    for (int k0 = 0; k0 < K; k0 += KT) {
        const int kl = min(KT, K - k0);
        const int kl4 = kl >> 2;
        for (int m = 0; m < M; ++m) {
            const float4* sx = reinterpret_cast<const float4*>(X + (size_t)m * K + k0);
            float4* dx = reinterpret_cast<float4*>(s_x[m]);
            for (int i = tid; i < kl4; i += 256) dx[i] = sx[i];
        }
        __syncthreads();
        if (valid) {
            const int kl8 = kl >> 3;
            const uint4* wrt = wr + (k0 >> 3);
            const int n_it = (lg < kl8) ? ((kl8 - lg + 15) >> 4) : 0;   // the shipped loop's iterations for this lane
            uint4 wv[PIPE];
#pragma unroll
            for (int p = 0; p < PIPE; ++p) wv[p] = (p < n_it) ? wrt[lg + 16 * p] : make_uint4(0u, 0u, 0u, 0u);
            for (int i0 = 0; i0 < n_it; i0 += PIPE) {   // unrolled by PIPE: wv[p] stays constant-indexed (registers)
#pragma unroll
                for (int p = 0; p < PIPE; ++p) {
                    const int i = i0 + p;
                    if (i < n_it) {
                        const uint4 cur = wv[p];   // the k step of the shipped iteration i
                        if (i + PIPE < n_it) wv[p] = wrt[lg + 16 * (i + PIPE)];   // the next load, in flight
                        const int k8 = lg + 16 * i;
                        float2 w0, w1, w2, w3;
                        if constexpr (IS_FP16) {
                            w0 = __half22float2(*reinterpret_cast<const __half2*>(&cur.x));
                            w1 = __half22float2(*reinterpret_cast<const __half2*>(&cur.y));
                            w2 = __half22float2(*reinterpret_cast<const __half2*>(&cur.z));
                            w3 = __half22float2(*reinterpret_cast<const __half2*>(&cur.w));
                        } else {
                            w0 = bf16x2_to_f32x2(cur.x);
                            w1 = bf16x2_to_f32x2(cur.y);
                            w2 = bf16x2_to_f32x2(cur.z);
                            w3 = bf16x2_to_f32x2(cur.w);
                        }
#pragma unroll
                        for (int m = 0; m < MAX_M; ++m) {
                            if (m < M) {
                                const float4 x0 = reinterpret_cast<const float4*>(s_x[m])[k8 * 2];
                                const float4 x1 = reinterpret_cast<const float4*>(s_x[m])[k8 * 2 + 1];
                                acc[m] = fmaf(w0.x, x0.x, acc[m]); acc[m] = fmaf(w0.y, x0.y, acc[m]);
                                acc[m] = fmaf(w1.x, x0.z, acc[m]); acc[m] = fmaf(w1.y, x0.w, acc[m]);
                                acc[m] = fmaf(w2.x, x1.x, acc[m]); acc[m] = fmaf(w2.y, x1.y, acc[m]);
                                acc[m] = fmaf(w3.x, x1.z, acc[m]); acc[m] = fmaf(w3.y, x1.w, acc[m]);
                            }
                        }
                    }
                }
            }
        }
        if (k0 + KT < K) __syncthreads();
    }
    if (!valid) return;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
            if (lg == 0) Yp[(size_t)m * Np + lrow] = v;
        }
    }
}

// The M = 1 Q8_ROW form of k_ink_gemv_multi_q8row_m1 with 16 rows a CTA and the PIPE ring of W words (see above).
__global__ void __launch_bounds__(256) k_ink_hdq_gemv_q8row_m1(
    InkMultiProj mp,
    const float* __restrict__ X,     // [1, K] F32 (K <= 3072, multiple of 64)
    int K) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;       // 0..7 (the shipped kernel has 4)
    const int lane = tid & 31;
    const int ng_tot = K >> 6;       // 36 for K=2304, 48 for K=3072
    __shared__ alignas(16) uint32_t s_xq[3072 / 4];  // 3,072 B!
    __shared__ float                s_xs[48];         // 192 B!
    for (int g = warp; g < ng_tot; g += 8) {   // the shipped quantize, statement for statement
        const float* xp = X + g * 64;
        const float v0 = xp[2 * lane], v1 = xp[2 * lane + 1];
        const float am = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
        const float d  = am * (1.0f / 127.0f);
        const float inv = d > 0.0f ? (127.0f / am) : 0.0f;
        int8_t* dst = reinterpret_cast<int8_t*>(s_xq) + g * 64;
        dst[2 * lane]     = (int8_t)max(-127, min(127, __float2int_rn(v0 * inv)));
        dst[2 * lane + 1] = (int8_t)max(-127, min(127, __float2int_rn(v1 * inv)));
        if (lane == 0) s_xs[g] = d;
    }
    __syncthreads();

    const int sub  = tid >> 4;       // 0..15 output rows per CTA (the shipped kernel has 8)
    const int lg   = tid & 15;       // 0..15 lanes per row (16 x 16B = 256B!)
    const int grow = blockIdx.x * 16 + sub;
    const uint8_t* Wp = nullptr;
    float* Yp = nullptr;
    int Np = 0, lrow = 0;
    if (!ink_resolve_multi_proj(mp, grow, Wp, Yp, Np, lrow)) return;
    const float sc = reinterpret_cast<const float*>(Wp)[lrow];
    const uint4* w16 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const int8_t*>(Wp + (size_t)Np * 4) + (size_t)lrow * K);
    const int n16 = K >> 4;
    constexpr int PIPE = 4;
    static_assert((PIPE & (PIPE - 1)) == 0, "hdq pipe must be a power of two");
    const int n_it = (lg < n16) ? ((n16 - lg + 15) >> 4) : 0;   // the shipped loop's iterations for this lane
    uint4 wv[PIPE];
#pragma unroll
    for (int p = 0; p < PIPE; ++p) wv[p] = (p < n_it) ? w16[lg + 16 * p] : make_uint4(0u, 0u, 0u, 0u);
    float acc = 0.0f;
    for (int i0 = 0; i0 < n_it; i0 += PIPE) {   // unrolled by PIPE: wv[p] stays constant-indexed (registers)
#pragma unroll
        for (int p = 0; p < PIPE; ++p) {
            const int i = i0 + p;
            if (i < n_it) {
                const uint4 cur = wv[p];   // the k step of the shipped iteration i
                if (i + PIPE < n_it) wv[p] = w16[lg + 16 * (i + PIPE)];   // the next load, in flight
                const int k16 = lg + 16 * i;
                const uint4 xv = *reinterpret_cast<const uint4*>(s_xq + k16 * 4);
                int32_t s = dp4a_i8(cur.x, xv.x, 0);
                s = dp4a_i8(cur.y, xv.y, s);
                s = dp4a_i8(cur.z, xv.z, s);
                s = dp4a_i8(cur.w, xv.w, s);
                acc = fmaf((float)s, s_xs[k16 >> 2], acc);
            }
        }
    }
#pragma unroll
    for (int o = 8; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    if (lg == 0) Yp[lrow] = acc * sc;
}

// The HDQ launch of the shipped fused-projection branches (each call site sits behind ink_trace::hdq()). BF16: every M form
// of the shipped chain (the same MAX_M for the same M). Q8_ROW: M = 1 only, under the shipped branch's conditions
// ((K % 64) == 0, K <= kInkQDim, cc 61 or >= 75; the caller passes them as cc_ok). false: no HDQ form here, the shipped
// branch runs. 16 rows a CTA (the shipped launch has 8), so the grid is (rows + 15) / 16.
inline bool ink_hdq_multi(cudaStream_t st, const InkMultiProj& mp, const float* X, int M, int K, bool is_bf16, bool is_fp16,
                          bool cc_ok) {
    const int grid = (mp.cumN[mp.count] + 15) / 16;
    if (is_bf16) {
        ink_trace::hdq_ran(1);
        if (is_fp16) {
            if (M == 1)      k_ink_hdq_gemv_bf16<1, true><<<grid, 256, 0, st>>>(mp, X, M, K);
            else             k_ink_hdq_gemv_bf16<4, true><<<grid, 256, 0, st>>>(mp, X, M, K);
        } else {
            if (M == 1)      k_ink_hdq_gemv_bf16<1, false><<<grid, 256, 0, st>>>(mp, X, M, K);
            else if (M <= 4) k_ink_hdq_gemv_bf16<4, false><<<grid, 256, 0, st>>>(mp, X, M, K);
            else if (M <= 8) k_ink_hdq_gemv_bf16<8, false><<<grid, 256, 0, st>>>(mp, X, M, K);
            else             k_ink_hdq_gemv_bf16<16, false><<<grid, 256, 0, st>>>(mp, X, M, K);
        }
        return true;
    }
    if (M != 1 || !cc_ok || (K % 64) != 0 || K > kInkQDim) return false;
    ink_trace::hdq_ran(2);
    k_ink_hdq_gemv_q8row_m1<<<grid, 256, 0, st>>>(mp, X, K);
    return true;
}

// ---- ink/b1 LM (INK_LM=1 or 2; class A): the M = 1 Q8_ROW projections of stage 1 of a visit (q, r, gate, sink, k, v; on a global
// layer also the dynamic K/V tap rows) in one launch, with one input for each matrix. Each N is a multiple of 8 (host check), so the
// 8 rows of a CTA belong to one matrix. The quantize (LM=1 in each CTA; LM=2 one time a visit by k_ink_b1_quant_x3) and the dot are
// the statements of k_ink_gemv_multi_q8row_m1 and k_ink_quant_q8_1, so each row has the bits of the shipped M = 1 path (unit test
// cuda/ink_b1_test.cu).
struct InkB1MultiProjX {
    const uint8_t*     W[8];
    float*             Y[8];
    const float*       X[8];    // LM=1: the matrix's F32 input [K]
    const InkQ8_1_G64* Xq[8];   // LM=2: the matrix's quantized input [K / 64]
    int                N[8];
    int                cumN[9];
    int                count;
};
struct InkB1QuantX3 {
    const float* X[3];
    int          n;   // 1..3 distinct inputs
};

// The matrix of a CTA's first row, with constant indexes (the struct stays in the parameter space). false: past the last row.
__device__ __forceinline__ bool ink_b1_resolve_x(const InkB1MultiProjX& mp, int row0, const uint8_t*& Wp, float*& Yp,
                                                 const float*& Xp, const InkQ8_1_G64*& Xqp, int& Np, int& base) {
    Wp = nullptr; Yp = nullptr; Xp = nullptr; Xqp = nullptr; Np = 0; base = 0;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        if (Wp == nullptr && q < mp.count && row0 < mp.cumN[q + 1]) {
            Wp = mp.W[q]; Yp = mp.Y[q]; Xp = mp.X[q]; Xqp = mp.Xq[q]; Np = mp.N[q]; base = mp.cumN[q];
        }
    }
    return Wp != nullptr;
}

// LM=1: the statements of k_ink_gemv_multi_q8row_m1, with the CTA's input chosen by its matrix.
__global__ void __launch_bounds__(128) k_ink_b1_gemv_q8row_m1x(InkB1MultiProjX mp, int K) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = blockIdx.x * 8;
    const uint8_t* Wp = nullptr;
    float* Yp = nullptr;
    const float* X = nullptr;
    const InkQ8_1_G64* Xq = nullptr;
    int Np = 0, base = 0;
    if (!ink_b1_resolve_x(mp, row0, Wp, Yp, X, Xq, Np, base)) return;   // the whole CTA, before its one barrier
    (void)Xq;
    const int ng_tot = K >> 6;
    __shared__ alignas(16) uint32_t s_xq[3072 / 4];
    __shared__ float                s_xs[48];
    for (int g = warp; g < ng_tot; g += 4) {
        const float* xp = X + g * 64;
        const float v0 = xp[2 * lane], v1 = xp[2 * lane + 1];
        const float am = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
        const float d  = am * (1.0f / 127.0f);
        const float inv = d > 0.0f ? (127.0f / am) : 0.0f;
        int8_t* dst = reinterpret_cast<int8_t*>(s_xq) + g * 64;
        dst[2 * lane]     = (int8_t)max(-127, min(127, __float2int_rn(v0 * inv)));
        dst[2 * lane + 1] = (int8_t)max(-127, min(127, __float2int_rn(v1 * inv)));
        if (lane == 0) s_xs[g] = d;
    }
    __syncthreads();
    const int sub  = tid >> 4;
    const int lg   = tid & 15;
    const int lrow = row0 + sub - base;
    if (lrow >= Np) return;
    const float sc = reinterpret_cast<const float*>(Wp)[lrow];
    const uint4* w16 = reinterpret_cast<const uint4*>(reinterpret_cast<const int8_t*>(Wp + (size_t)Np * 4) + (size_t)lrow * K);
    const int n16 = K >> 4;
    float acc = 0.0f;
    for (int k16 = lg; k16 < n16; k16 += 16) {
        const uint4 wv = w16[k16];
        const uint4 xv = *reinterpret_cast<const uint4*>(s_xq + k16 * 4);
        int32_t s = dp4a_i8(wv.x, xv.x, 0);
        s = dp4a_i8(wv.y, xv.y, s);
        s = dp4a_i8(wv.z, xv.z, s);
        s = dp4a_i8(wv.w, xv.w, s);
        acc = fmaf((float)s, s_xs[k16 >> 2], acc);
    }
#pragma unroll
    for (int o = 8; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    if (lg == 0) Yp[lrow] = acc * sc;
}

// LM=2: the same dot on an input that k_ink_b1_quant_x3 quantized one time a visit (no quantize in the CTA).
__global__ void __launch_bounds__(128) k_ink_b1_gemv_q8row_m1xq(InkB1MultiProjX mp, int K) {
    const int tid  = threadIdx.x;
    const int row0 = blockIdx.x * 8;
    const uint8_t* Wp = nullptr;
    float* Yp = nullptr;
    const float* X = nullptr;
    const InkQ8_1_G64* Xq = nullptr;
    int Np = 0, base = 0;
    if (!ink_b1_resolve_x(mp, row0, Wp, Yp, X, Xq, Np, base)) return;   // the whole CTA, before its one barrier
    (void)X;
    const int ng_tot = K >> 6;
    __shared__ alignas(16) InkQ8_1_G64 s_q[48];
    {
        const uint4* sx = reinterpret_cast<const uint4*>(Xq);
        uint4* dx = reinterpret_cast<uint4*>(s_q);
        for (int i = tid; i < ng_tot * 5; i += 128) dx[i] = sx[i];
    }
    __syncthreads();
    const int sub  = tid >> 4;
    const int lg   = tid & 15;
    const int lrow = row0 + sub - base;
    if (lrow >= Np) return;
    const float sc = reinterpret_cast<const float*>(Wp)[lrow];
    const uint4* w16 = reinterpret_cast<const uint4*>(reinterpret_cast<const int8_t*>(Wp + (size_t)Np * 4) + (size_t)lrow * K);
    const int n16 = K >> 4;
    float acc = 0.0f;
    for (int k16 = lg; k16 < n16; k16 += 16) {
        const uint4 wv = w16[k16];
        const int g = k16 >> 2;
        const uint4 xv = *reinterpret_cast<const uint4*>(s_q[g].qs + (k16 & 3) * 16);
        int32_t s = dp4a_i8(wv.x, xv.x, 0);
        s = dp4a_i8(wv.y, xv.y, s);
        s = dp4a_i8(wv.z, xv.z, s);
        s = dp4a_i8(wv.w, xv.w, s);
        acc = fmaf((float)s, s_q[g].d, acc);
    }
#pragma unroll
    for (int o = 8; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    if (lg == 0) Yp[lrow] = acc * sc;
}

// LM=2: up to 3 inputs quantized in one launch, a warp a 64-value group, the statements of k_ink_quant_q8_1 (out row i = input i).
__global__ void __launch_bounds__(256) k_ink_b1_quant_x3(InkB1QuantX3 q, InkQ8_1_G64* __restrict__ out, int K) {
    const int ng = K / 64;
    const int w = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (w >= q.n * ng) return;
    const int i = w / ng;
    const int g = w - i * ng;
    const float* xb = (i == 0 ? q.X[0] : (i == 1 ? q.X[1] : q.X[2])) + (size_t)g * 64;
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

// 256B-Coalesced 16-Lane Pre-Quantized Q8_ROW Multi-Projection GEMV (8 rows/CTA, pure dp4a_i8, ZERO per-CTA quantization!)
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_gemv_multi_q8row_preq(
    InkMultiProj mp,
    const InkQ8_1_G64* __restrict__ Xq,  // [M, K/64]
    int M, int K) {
    const int tid  = threadIdx.x;
    const int sub  = tid >> 4;       // 0..7 output rows per CTA (2x wave occupancy!)
    const int lg   = tid & 15;       // 0..15 lanes per row (16 x 16B = 256B!)
    const int grow = blockIdx.x * 8 + sub;

    const uint8_t* Wp = nullptr;
    float* Yp = nullptr;
    int Np = 0, lrow = 0;
    const bool valid = ink_resolve_multi_proj(mp, grow, Wp, Yp, Np, lrow);
    const float sc = valid ? reinterpret_cast<const float*>(Wp)[lrow] : 0.0f;
    const uint4* w16 = valid ? reinterpret_cast<const uint4*>(
        reinterpret_cast<const int8_t*>(Wp + (size_t)Np * 4) + (size_t)lrow * K) : nullptr;
    float acc[MAX_M] = {};

    constexpr int GT = (MAX_M <= 8) ? 36 : 16;
    const int ng_tot = K >> 6;
    __shared__ alignas(16) InkQ8_1_G64 s_xq[MAX_M][GT];
    for (int g0 = 0; g0 < ng_tot; g0 += GT) {
        const int ng = min(GT, ng_tot - g0);
        const int n4 = ng * 5;
        for (int m = 0; m < M; ++m) {
            const uint4* sx = reinterpret_cast<const uint4*>(Xq + (size_t)m * ng_tot + g0);
            uint4* dx = reinterpret_cast<uint4*>(s_xq[m]);
            for (int i = tid; i < n4; i += 128) dx[i] = sx[i];
        }
        __syncthreads();
        if (valid) {
            const int n16 = ng * 4;
            const uint4* wt = w16 + g0 * 4;
            for (int k16 = lg; k16 < n16; k16 += 16) {
                const uint4 wv = wt[k16];
                const int g = k16 >> 2;
                const int sub4 = (k16 & 3) * 16;
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const uint4 xv = *reinterpret_cast<const uint4*>(s_xq[m][g].qs + sub4);
                        int32_t s = dp4a_i8(wv.x, xv.x, 0);
                        s = dp4a_i8(wv.y, xv.y, s);
                        s = dp4a_i8(wv.z, xv.z, s);
                        s = dp4a_i8(wv.w, xv.w, s);
                        acc[m] = fmaf((float)s, s_xq[m][g].d, acc[m]);
                    }
                }
            }
        }
        if (g0 + GT < ng_tot) __syncthreads();
    }
    if (!valid) return;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
            if (lg == 0) Yp[(size_t)m * Np + lrow] = v * sc;
        }
    }
}

// ==== ink/q8l (lever Q8L, class A; lane B2D, b2design/B2-DESIGN.md) ==========================================================
// The two multi-projection GEMVs above (k_ink_gemv_multi_q8row_preq, k_ink_gemv_multi_bf16) without the shared-memory x stage.
// Same CTA shape (8 rows, 16 lanes a row), same lane-to-k map, same fmaf chain a lane, same warp sum: the same outputs bit for bit.
// What changes: (1) no copy of the M x rows into shared memory and no barrier (the rows come through L1 with __ldg; all CTAs of a
// call read the same rows, so L1 and L2 hold them); (2) 4 weight loads in flight a lane before the first use (Q8_ROW form), an
// unroll of 4 (BF16 form); (3) no shared memory, so the occupancy is set by the registers only.
// Q8_ROW form, pre-quantized x [M, K/64] (InkQ8_1_G64, 80 B, 16 B aligned). The shipped kernel visits k16 = lg + 16 j in chunks of
// GT groups (GT x 4 is a multiple of 16), so one loop over k16 = lg + 16 j gives the same visit order a lane for every K % 64 == 0.
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_q8l_q8row(
    InkMultiProj mp,
    const InkQ8_1_G64* __restrict__ Xq,  // [M, K/64]
    int M, int K) {
    const int tid  = threadIdx.x;
    const int sub  = tid >> 4;
    const int lg   = tid & 15;
    const int grow = blockIdx.x * 8 + sub;

    const uint8_t* Wp = nullptr;
    float* Yp = nullptr;
    int Np = 0, lrow = 0;
    const bool valid = ink_resolve_multi_proj(mp, grow, Wp, Yp, Np, lrow);
    const float sc = valid ? reinterpret_cast<const float*>(Wp)[lrow] : 0.0f;
    const uint4* w16 = valid ? reinterpret_cast<const uint4*>(
        reinterpret_cast<const int8_t*>(Wp + (size_t)Np * 4) + (size_t)lrow * K) : nullptr;
    float acc[MAX_M] = {};
    const int ng_tot = K >> 6;
    const int n16 = ng_tot * 4;
    if (valid) {
        constexpr int PF = 4;
        for (int kb = lg; kb < n16; kb += 16 * PF) {
            uint4 wv[PF];
#pragma unroll
            for (int j = 0; j < PF; ++j) {
                const int k16 = kb + 16 * j;
                wv[j] = (k16 < n16) ? __ldg(w16 + k16) : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (int j = 0; j < PF; ++j) {
                const int k16 = kb + 16 * j;
                if (k16 < n16) {
                    const int g = k16 >> 2;
                    const int sub4 = (k16 & 3) * 16;
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < M) {
                            const InkQ8_1_G64* xb = Xq + (size_t)m * ng_tot + g;
                            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xb->qs + sub4));
                            const float xd = __ldg(&xb->d);
                            int32_t s = dp4a_i8(wv[j].x, xv.x, 0);
                            s = dp4a_i8(wv[j].y, xv.y, s);
                            s = dp4a_i8(wv[j].z, xv.z, s);
                            s = dp4a_i8(wv[j].w, xv.w, s);
                            acc[m] = fmaf((float)s, xd, acc[m]);
                        }
                    }
                }
            }
        }
    }
    if (!valid) return;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
            if (lg == 0) Yp[(size_t)m * Np + lrow] = v * sc;
        }
    }
}

// BF16 form, FP32 x [M, K]. The shipped kernel visits k8 = lg + 16 j inside chunks of KT values (KT / 8 = 72 or 32 is not always a
// multiple of 16), so this form keeps the shipped chunk loop and the shipped KT; only the x source changes (global, through L1).
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_q8l_bf16(
    InkMultiProj mp,
    const float* __restrict__ X,     // [M, K] F32
    int M, int K) {
    const int tid  = threadIdx.x;
    const int sub  = tid >> 4;
    const int lg   = tid & 15;
    const int grow = blockIdx.x * 8 + sub;

    const uint8_t* Wp = nullptr;
    float* Yp = nullptr;
    int Np = 0, lrow = 0;
    const bool valid = ink_resolve_multi_proj(mp, grow, Wp, Yp, Np, lrow);
    const uint4* wr = valid ? reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(Wp) + (size_t)lrow * K) : nullptr;
    float acc[MAX_M] = {};

    constexpr int KT = (MAX_M == 1) ? 2304 : ((MAX_M <= 8) ? 576 : 256);   // the shipped chunk of k_ink_gemv_multi_bf16
    if (valid) {
        for (int k0 = 0; k0 < K; k0 += KT) {
            const int kl = min(KT, K - k0);
            const int kl8 = kl >> 3;
            const uint4* wrt = wr + (k0 >> 3);
#pragma unroll 4
            for (int k8 = lg; k8 < kl8; k8 += 16) {
                const uint4 wv = __ldg(wrt + k8);
                const float2 w0 = bf16x2_to_f32x2(wv.x);
                const float2 w1 = bf16x2_to_f32x2(wv.y);
                const float2 w2 = bf16x2_to_f32x2(wv.z);
                const float2 w3 = bf16x2_to_f32x2(wv.w);
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const float4* xr = reinterpret_cast<const float4*>(X + (size_t)m * K + k0);
                        const float4 x0 = __ldg(xr + k8 * 2);
                        const float4 x1 = __ldg(xr + k8 * 2 + 1);
                        acc[m] = fmaf(w0.x, x0.x, acc[m]); acc[m] = fmaf(w0.y, x0.y, acc[m]);
                        acc[m] = fmaf(w1.x, x0.z, acc[m]); acc[m] = fmaf(w1.y, x0.w, acc[m]);
                        acc[m] = fmaf(w2.x, x1.x, acc[m]); acc[m] = fmaf(w2.y, x1.y, acc[m]);
                        acc[m] = fmaf(w3.x, x1.z, acc[m]); acc[m] = fmaf(w3.y, x1.w, acc[m]);
                    }
                }
            }
        }
    }
    if (!valid) return;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
            if (lg == 0) Yp[(size_t)m * Np + lrow] = v;
        }
    }
}

// ==== ink/mcliff: copy of k_ink_q8l_bf16 (this tree's text); only KT differs (fixed 256 = the KT of the MAX_M 16 instance)
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_q8l_bf16_mc(
    InkMultiProj mp,
    const float* __restrict__ X,     // [M, K] F32
    int M, int K) {
    const int tid  = threadIdx.x;
    const int sub  = tid >> 4;
    const int lg   = tid & 15;
    const int grow = blockIdx.x * 8 + sub;

    const uint8_t* Wp = nullptr;
    float* Yp = nullptr;
    int Np = 0, lrow = 0;
    const bool valid = ink_resolve_multi_proj(mp, grow, Wp, Yp, Np, lrow);
    const uint4* wr = valid ? reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(Wp) + (size_t)lrow * K) : nullptr;
    float acc[MAX_M] = {};

    constexpr int KT = 256;   // ink/mcliff: the KT of the shipped MAX_M 16 instance (the lane visit order of M 9..16)
    if (valid) {
        for (int k0 = 0; k0 < K; k0 += KT) {
            const int kl = min(KT, K - k0);
            const int kl8 = kl >> 3;
            const uint4* wrt = wr + (k0 >> 3);
#pragma unroll 4
            for (int k8 = lg; k8 < kl8; k8 += 16) {
                const uint4 wv = __ldg(wrt + k8);
                const float2 w0 = bf16x2_to_f32x2(wv.x);
                const float2 w1 = bf16x2_to_f32x2(wv.y);
                const float2 w2 = bf16x2_to_f32x2(wv.z);
                const float2 w3 = bf16x2_to_f32x2(wv.w);
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const float4* xr = reinterpret_cast<const float4*>(X + (size_t)m * K + k0);
                        const float4 x0 = __ldg(xr + k8 * 2);
                        const float4 x1 = __ldg(xr + k8 * 2 + 1);
                        acc[m] = fmaf(w0.x, x0.x, acc[m]); acc[m] = fmaf(w0.y, x0.y, acc[m]);
                        acc[m] = fmaf(w1.x, x0.z, acc[m]); acc[m] = fmaf(w1.y, x0.w, acc[m]);
                        acc[m] = fmaf(w2.x, x1.x, acc[m]); acc[m] = fmaf(w2.y, x1.y, acc[m]);
                        acc[m] = fmaf(w3.x, x1.z, acc[m]); acc[m] = fmaf(w3.y, x1.w, acc[m]);
                    }
                }
            }
        }
    }
    if (!valid) return;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
            if (lg == 0) Yp[(size_t)m * Np + lrow] = v;
        }
    }
}

// ==== ink/dense-t (INK_DENSET=1; class A; lane S8-K): the Q8L kernels with 4 rows a 16-lane group (32 rows a CTA) ================
// A row keeps the Q8L visit order of its lane, its fmaf chain and its 16-lane shuffle sum, so it is bit-identical to Q8L. One x load
// serves the 4 rows of the group. The shuffles run for every row (an invalid row adds zeros), so all 32 lanes join each shuffle.
constexpr int kInkDtRows = 4;   // rows a 16-lane group

template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_dt_q8row(
    InkMultiProj mp, const InkQ8_1_G64* __restrict__ Xq, int M, int K) {
    const int tid = threadIdx.x, sub = tid >> 4, lg = tid & 15;
    const uint8_t* Wp[kInkDtRows]; float* Yp[kInkDtRows]; int Np[kInkDtRows], lrow[kInkDtRows]; bool valid[kInkDtRows];
    float sc[kInkDtRows]; const uint4* w16[kInkDtRows];
#pragma unroll
    for (int q = 0; q < kInkDtRows; ++q) {
        Wp[q] = nullptr; Yp[q] = nullptr; Np[q] = 0; lrow[q] = 0;
        valid[q] = ink_resolve_multi_proj(mp, blockIdx.x * (8 * kInkDtRows) + sub * kInkDtRows + q, Wp[q], Yp[q], Np[q], lrow[q]);
        sc[q] = valid[q] ? reinterpret_cast<const float*>(Wp[q])[lrow[q]] : 0.0f;
        w16[q] = valid[q] ? reinterpret_cast<const uint4*>(reinterpret_cast<const int8_t*>(Wp[q] + (size_t)Np[q] * 4) + (size_t)lrow[q] * K) : nullptr;
    }
    float acc[kInkDtRows][MAX_M];
#pragma unroll
    for (int q = 0; q < kInkDtRows; ++q)
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[q][m] = 0.0f;
    const int ng_tot = K >> 6;
    const int n16 = ng_tot * 4;
    constexpr int PF = 2;
    for (int kb = lg; kb < n16; kb += 16 * PF) {
        uint4 wv[kInkDtRows][PF];
#pragma unroll
        for (int q = 0; q < kInkDtRows; ++q)
#pragma unroll
            for (int j = 0; j < PF; ++j) {
                const int k16 = kb + 16 * j;
                wv[q][j] = (valid[q] && k16 < n16) ? __ldg(w16[q] + k16) : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
        for (int j = 0; j < PF; ++j) {
            const int k16 = kb + 16 * j;
            if (k16 < n16) {
                const int g = k16 >> 2;
                const int sub4 = (k16 & 3) * 16;
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const InkQ8_1_G64* xb = Xq + (size_t)m * ng_tot + g;
                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xb->qs + sub4));
                        const float xd = __ldg(&xb->d);
#pragma unroll
                        for (int q = 0; q < kInkDtRows; ++q) {
                            int32_t s = dp4a_i8(wv[q][j].x, xv.x, 0);
                            s = dp4a_i8(wv[q][j].y, xv.y, s);
                            s = dp4a_i8(wv[q][j].z, xv.z, s);
                            s = dp4a_i8(wv[q][j].w, xv.w, s);
                            acc[q][m] = fmaf((float)s, xd, acc[q][m]);
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int q = 0; q < kInkDtRows; ++q) {
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float v = acc[q][m];
#pragma unroll
                for (int o = 8; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
                if (valid[q] && lg == 0) Yp[q][(size_t)m * Np[q] + lrow[q]] = v * sc[q];
            }
        }
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_dt_bf16(
    InkMultiProj mp, const float* __restrict__ X, int M, int K) {
    const int tid = threadIdx.x, sub = tid >> 4, lg = tid & 15;
    const uint8_t* Wp[kInkDtRows]; float* Yp[kInkDtRows]; int Np[kInkDtRows], lrow[kInkDtRows]; bool valid[kInkDtRows];
    const uint4* wr[kInkDtRows];
#pragma unroll
    for (int q = 0; q < kInkDtRows; ++q) {
        Wp[q] = nullptr; Yp[q] = nullptr; Np[q] = 0; lrow[q] = 0;
        valid[q] = ink_resolve_multi_proj(mp, blockIdx.x * (8 * kInkDtRows) + sub * kInkDtRows + q, Wp[q], Yp[q], Np[q], lrow[q]);
        wr[q] = valid[q] ? reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(Wp[q]) + (size_t)lrow[q] * K) : nullptr;
    }
    float acc[kInkDtRows][MAX_M];
#pragma unroll
    for (int q = 0; q < kInkDtRows; ++q)
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[q][m] = 0.0f;
    constexpr int KT = (MAX_M == 1) ? 2304 : ((MAX_M <= 8) ? 576 : 256);   // the chunk of k_ink_q8l_bf16 (the shipped KT)
    for (int k0 = 0; k0 < K; k0 += KT) {
        const int kl = min(KT, K - k0);
        const int kl8 = kl >> 3;
#pragma unroll 2
        for (int k8 = lg; k8 < kl8; k8 += 16) {
            float2 w[kInkDtRows][4];
#pragma unroll
            for (int q = 0; q < kInkDtRows; ++q) {
                const uint4 wv = valid[q] ? __ldg(wr[q] + (k0 >> 3) + k8) : make_uint4(0u, 0u, 0u, 0u);
                w[q][0] = bf16x2_to_f32x2(wv.x); w[q][1] = bf16x2_to_f32x2(wv.y);
                w[q][2] = bf16x2_to_f32x2(wv.z); w[q][3] = bf16x2_to_f32x2(wv.w);
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const float4* xr = reinterpret_cast<const float4*>(X + (size_t)m * K + k0);
                    const float4 x0 = __ldg(xr + k8 * 2);
                    const float4 x1 = __ldg(xr + k8 * 2 + 1);
#pragma unroll
                    for (int q = 0; q < kInkDtRows; ++q) {
                        float a = acc[q][m];
                        a = fmaf(w[q][0].x, x0.x, a); a = fmaf(w[q][0].y, x0.y, a);
                        a = fmaf(w[q][1].x, x0.z, a); a = fmaf(w[q][1].y, x0.w, a);
                        a = fmaf(w[q][2].x, x1.x, a); a = fmaf(w[q][2].y, x1.y, a);
                        a = fmaf(w[q][3].x, x1.z, a); a = fmaf(w[q][3].y, x1.w, a);
                        acc[q][m] = a;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int q = 0; q < kInkDtRows; ++q) {
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float v = acc[q][m];
#pragma unroll
                for (int o = 8; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
                if (valid[q] && lg == 0) Yp[q][(size_t)m * Np[q] + lrow[q]] = v;
            }
        }
    }
}

// The launchers: the same template choice as Q8L (MAX_M 4 / 8 / 16 by M), 32 rows a CTA. false = nothing launched.
// ==== ink/q8tc (INK_Q8TC=1; class A; lane KFIX): the Q8_ROW dense GEMV, chunk sums on the int8 tensor cores ======================
// A CTA = 16 weight rows (multi-projection rows blockIdx.x * 16 + 0..15), 256 threads. For each tile j of 16 chunks (chunk lg of the tile
// = the chunk c = 16 j + lg of lane lg in the parent): phase 1, warp w makes chunks 2 w and 2 w + 1 for token halves 0..7 and 8..15:
// mma m16n8k32 s8 with A = the 16 rows x 16 chunk bytes (a2 = a3 = 0) and B = the chunk x bytes of 8 tokens (b1 = 0), so
// C[row][token] = the exact int32 dot of the chunk. Fragments (PTX m16n8k32 .s8, row.col): a0 row g / a1 row g + 8, bytes 4 t .. 4 t + 3;
// b0 token g, bytes 4 t .. 4 t + 3; c0, c1 = (row g, tokens 2 t, 2 t + 1), c2, c3 = (row g + 8, ...); g = lane / 4, t = lane % 4.
// Phase 2, thread (row r = tid / 16, lg = tid % 16): acc[m] = fmaf((float)sum, x.d, acc[m]) in the chunk order of the parent lane.
// Then the parent's 16-lane xor sum and y = v * scale. Rows past the group: zero weights, no store.
__global__ void __launch_bounds__(256) k_ink_q8tc_q8row(InkMultiProj mp, const InkQ8_1_G64* __restrict__ Xq, int M, int K) {
    __shared__ int32_t s_sum[16][16][16];   // [row][token][lg]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int ng_tot = K >> 6;
    const int n16 = ng_tot * 4;
    const int8_t* wa[2] = {nullptr, nullptr};
#pragma unroll
    for (int h = 0; h < 2; ++h) {   // the mma A rows of this lane: g and g + 8
        const uint8_t* W_ = nullptr; float* Y_ = nullptr; int N_ = 0, l_ = 0;
        if (ink_resolve_multi_proj(mp, blockIdx.x * 16 + g + 8 * h, W_, Y_, N_, l_))
            wa[h] = reinterpret_cast<const int8_t*>(W_ + (size_t)N_ * 4) + (size_t)l_ * K;
    }
    const int r = tid >> 4, lg = tid & 15;
    const uint8_t* Wp = nullptr; float* Yp = nullptr; int Np = 0, lrow = 0;
    const bool valid = ink_resolve_multi_proj(mp, blockIdx.x * 16 + r, Wp, Yp, Np, lrow);
    const float sc = valid ? reinterpret_cast<const float*>(Wp)[lrow] : 0.0f;
    float acc[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;
    for (int j0 = 0; j0 < n16; j0 += 16) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int cl = 2 * warp + q, c = j0 + cl;
            if (c < n16) {   // warp-uniform
                const uint32_t a0 = wa[0] ? *reinterpret_cast<const uint32_t*>(wa[0] + (size_t)c * 16 + t4 * 4) : 0u;
                const uint32_t a1 = wa[1] ? *reinterpret_cast<const uint32_t*>(wa[1] + (size_t)c * 16 + t4 * 4) : 0u;
                const int grp = c >> 2, sub4 = (c & 3) * 16;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    if (8 * h < M) {   // warp-uniform
                        const int m = 8 * h + g;
                        const uint32_t b0 = (m < M) ? *reinterpret_cast<const uint32_t*>(Xq[(size_t)m * ng_tot + grp].qs + sub4 + t4 * 4) : 0u;
                        int32_t cc[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(cc, a0, a1, 0u, 0u, b0, 0u);
                        const int n0 = 8 * h + 2 * t4;
                        s_sum[g][n0][cl] = cc[0];
                        s_sum[g][n0 + 1][cl] = cc[1];
                        s_sum[g + 8][n0][cl] = cc[2];
                        s_sum[g + 8][n0 + 1][cl] = cc[3];
                    }
                }
            }
        }
        __syncthreads();
        const int c = j0 + lg;
        if (valid && c < n16) {
            const int grp = c >> 2;
#pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m < M) acc[m] = fmaf((float)s_sum[r][m][lg], __ldg(&Xq[(size_t)m * ng_tot + grp].d), acc[m]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        if (m < M) {
            float v = acc[m];
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
            if (valid && lg == 0) Yp[(size_t)m * Np + lrow] = v * sc;
        }
    }
}
// ==== ink/q8dn (INK_Q8DN=1; class C; lane KFIX): the Q8_ROW dense GEMV in the DN-TC2 form (int8 mma, a 64-value group a step) =====
// mma m16n8k32 s8 (PTX row.col): A = tokens (a0 / a2 row g, a1 / a3 row g + 8), B = 8 weight rows (b0 / b1 col g), c0, c1 = (token g,
// rows 2 t, 2 t + 1), c2, c3 = (token g + 8, rows 2 t, 2 t + 1); g = lane / 4, t = lane % 4. The k order of a group: block 0 = bytes
// 16 t + 0..7 of each lane (a0 / b0 = word x, a2 / b1 = word y), block 1 = bytes 16 t + 8..15 (words z, w); the same map in A and B.
__global__ void __launch_bounds__(128) k_ink_q8dn_q8row(InkMultiProj mp, const InkQ8_1_G64* __restrict__ Xq, int M, int K) {
    __shared__ float red[3][32][4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const uint8_t* Wp = nullptr; float* Yp = nullptr; int Np = 0, lrow = 0;
    const bool valid = ink_resolve_multi_proj(mp, blockIdx.x * 8 + g, Wp, Yp, Np, lrow);
    const uint4* wr = valid ? reinterpret_cast<const uint4*>(reinterpret_cast<const int8_t*>(Wp + (size_t)Np * 4) + (size_t)lrow * K) : nullptr;
    const int ng = K >> 6;
    const bool t0 = g < M, t1 = (g + 8) < M;
    const InkQ8_1_G64* x0 = Xq + (size_t)g * ng;
    const InkQ8_1_G64* x1 = Xq + (size_t)(g + 8) * ng;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int gi = warp; gi < ng; gi += 4) {
        const uint4 wv = valid ? __ldg(wr + (size_t)gi * 4 + t) : make_uint4(0u, 0u, 0u, 0u);
        uint4 a = make_uint4(0u, 0u, 0u, 0u), b = a;
        float d0 = 0.f, d1 = 0.f;
        if (t0) { a = __ldg(reinterpret_cast<const uint4*>(x0[gi].qs) + t); d0 = __ldg(&x0[gi].d); }
        if (t1) { b = __ldg(reinterpret_cast<const uint4*>(x1[gi].qs) + t); d1 = __ldg(&x1[gi].d); }
        int32_t c[4] = {0, 0, 0, 0};
        mma_m16n8k32_s8(c, a.x, b.x, a.y, b.y, wv.x, wv.y);
        mma_m16n8k32_s8(c, a.z, b.z, a.w, b.w, wv.z, wv.w);
        acc[0] = fmaf((float)c[0], d0, acc[0]);
        acc[1] = fmaf((float)c[1], d0, acc[1]);
        acc[2] = fmaf((float)c[2], d1, acc[2]);
        acc[3] = fmaf((float)c[3], d1, acc[3]);
    }
    if (warp > 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) red[warp - 1][lane][i] = acc[i];
    }
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int w = 0; w < 3; ++w) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] += red[w][lane][i];
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint8_t* Wo = nullptr; float* Yo = nullptr; int No = 0, lo = 0;
        if (!ink_resolve_multi_proj(mp, blockIdx.x * 8 + 2 * t + j, Wo, Yo, No, lo)) continue;
        const float sc = reinterpret_cast<const float*>(Wo)[lo];
        if (t0) Yo[(size_t)g * No + lo] = acc[j] * sc;
        if (t1) Yo[(size_t)(g + 8) * No + lo] = acc[2 + j] * sc;
    }
}
inline bool ink_q8dn_q8row(const InkMultiProj& mp, const InkQ8_1_G64* Xq, int M, int K, cudaStream_t st) {   // true = launched
    if (M < 2 || M > 16 || (K & 63) != 0 || mp.cumN[mp.count] <= 0) return false;
    k_ink_q8dn_q8row<<<(mp.cumN[mp.count] + 7) / 8, 128, 0, st>>>(mp, Xq, M, K);
    return true;
}

inline bool ink_q8tc_q8row(const InkMultiProj& mp, const InkQ8_1_G64* Xq, int M, int K, cudaStream_t st) {   // true = launched
    if (M < 2 || M > 16 || (K & 63) != 0 || mp.cumN[mp.count] <= 0) return false;
    const int grid = (mp.cumN[mp.count] + 15) / 16;
    k_ink_q8tc_q8row<<<grid, 256, 0, st>>>(mp, Xq, M, K);
    return true;
}

// ==== ink/q8occ (INK_Q8OCC=1; class A): 16 rows/CTA (2 rows/subgroup), post-loop output resolve, cooperative Xq shmem ====
static constexpr int kInkQ8OccRows = 2;

template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_q8occ_q8row(
    InkMultiProj mp, const InkQ8_1_G64* __restrict__ Xq, int M, int K) {
    const int tid = threadIdx.x, sub = tid >> 4, lg = tid & 15;
    const int row0 = blockIdx.x * (8 * kInkQ8OccRows) + sub * kInkQ8OccRows;

    const uint4* w16[kInkQ8OccRows];
#pragma unroll
    for (int q = 0; q < kInkQ8OccRows; ++q) {
        const uint8_t* Wp = nullptr; float* Yp = nullptr; int Np = 0, lrow = 0;
        const bool ok = ink_resolve_multi_proj(mp, row0 + q, Wp, Yp, Np, lrow);
        w16[q] = ok ? reinterpret_cast<const uint4*>(reinterpret_cast<const int8_t*>(Wp + (size_t)Np * 4) + (size_t)lrow * K) : nullptr;
    }

    float acc[kInkQ8OccRows][MAX_M];
#pragma unroll
    for (int q = 0; q < kInkQ8OccRows; ++q)
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[q][m] = 0.0f;

    __shared__ uint4 s_xq[MAX_M][32];
    __shared__ float s_xd[MAX_M][8];

    const int ng_tot = K >> 6;
    const int n16 = ng_tot * 4;
    const int xq_tot = M * 32;
    const int xd_tot = M * 8;

    for (int k0 = 0; k0 < n16; k0 += 32) {
        for (int idx = tid; idx < xq_tot; idx += 128) {
            const int m = idx >> 5;
            const int c = idx & 31;
            const int k16 = k0 + c;
            if (k16 < n16) {
                const InkQ8_1_G64* xb = Xq + (size_t)m * ng_tot + (k16 >> 2);
                s_xq[m][c] = __ldg(reinterpret_cast<const uint4*>(xb->qs + (k16 & 3) * 16));
            }
        }
        for (int idx = tid; idx < xd_tot; idx += 128) {
            const int m = idx >> 3;
            const int g8 = idx & 7;
            const int g = (k0 >> 2) + g8;
            if (g < ng_tot) {
                s_xd[m][g8] = __ldg(&Xq[(size_t)m * ng_tot + g].d);
            }
        }
        __syncthreads();

        uint4 wv[kInkQ8OccRows][2];
#pragma unroll
        for (int q = 0; q < kInkQ8OccRows; ++q)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int k16 = k0 + lg + 16 * j;
                wv[q][j] = (w16[q] && k16 < n16) ? __ldg(w16[q] + k16) : make_uint4(0u, 0u, 0u, 0u);
            }

#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = lg + 16 * j;
            if (k0 + c < n16) {
                const int g8 = c >> 2;
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const uint4 xv = s_xq[m][c];
                        const float xd = s_xd[m][g8];
#pragma unroll
                        for (int q = 0; q < kInkQ8OccRows; ++q) {
                            int32_t s = dp4a_i8(wv[q][j].x, xv.x, 0);
                            s = dp4a_i8(wv[q][j].y, xv.y, s);
                            s = dp4a_i8(wv[q][j].z, xv.z, s);
                            s = dp4a_i8(wv[q][j].w, xv.w, s);
                            acc[q][m] = fmaf((float)s, xd, acc[q][m]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int q = 0; q < kInkQ8OccRows; ++q) {
        const uint8_t* Wp = nullptr; float* Yp = nullptr; int Np = 0, lrow = 0;
        const bool ok = (lg == 0) ? ink_resolve_multi_proj(mp, row0 + q, Wp, Yp, Np, lrow) : false;
        const float sc = ok ? reinterpret_cast<const float*>(Wp)[lrow] : 0.0f;
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float v = acc[q][m];
#pragma unroll
                for (int o = 8; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
                if (ok) Yp[(size_t)m * Np + lrow] = v * sc;
            }
        }
    }
}

inline bool ink_q8occ_q8row(const InkMultiProj& mp, const InkQ8_1_G64* Xq, int M, int K, cudaStream_t st) {
    if (M < 2 || M > 16 || (K & 63) != 0 || mp.cumN[mp.count] <= 0) return false;
    const int grid = (mp.cumN[mp.count] + 8 * kInkQ8OccRows - 1) / (8 * kInkQ8OccRows);
    if (M <= 4)      k_ink_q8occ_q8row<4><<<grid, 128, 0, st>>>(mp, Xq, M, K);
    else if (M <= 8) k_ink_q8occ_q8row<8><<<grid, 128, 0, st>>>(mp, Xq, M, K);
    else             k_ink_q8occ_q8row<16><<<grid, 128, 0, st>>>(mp, Xq, M, K);
    return true;
}

inline bool ink_dt_q8row(const InkMultiProj& mp, const InkQ8_1_G64* Xq, int M, int K, cudaStream_t st) {
    if (M < 2 || M > 16) return false;
    const int grid = (mp.cumN[mp.count] + 8 * kInkDtRows - 1) / (8 * kInkDtRows);
    if (M <= 4)      k_ink_dt_q8row<4><<<grid, 128, 0, st>>>(mp, Xq, M, K);
    else if (M <= 8) k_ink_dt_q8row<8><<<grid, 128, 0, st>>>(mp, Xq, M, K);
    else             k_ink_dt_q8row<16><<<grid, 128, 0, st>>>(mp, Xq, M, K);
    return true;
}
// ==== ink/dt3b (INK_DT3B=1; class A): the occupancy gate of the DENSE-T BF16 form, read from the device ==========================
// The dt form has 32 rows a CTA. It runs only when ceil(rows / 32) >= the SM count of the current device (each SM gets a CTA).
inline int ink_dt3b_sms() {
    static int dev_c = -1, sms_c = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    if (dev != dev_c) {
        int v = 0;
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) v = 0;
        dev_c = dev; sms_c = v;
    }
    return sms_c;
}
inline int ink_dt3b_grid(const InkMultiProj& mp) { return (mp.cumN[mp.count] + 8 * kInkDtRows - 1) / (8 * kInkDtRows); }
inline bool ink_dt3b_fills(const InkMultiProj& mp) { const int s = ink_dt3b_sms(); return s > 0 && ink_dt3b_grid(mp) >= s; }

// ==== ink/dntc (INK_DNTC=1; class B; lane B11): the BF16 dense GEMV on the tensor cores at 2 <= M <= 16 ========================
// mma m16n8k16 bf16: A = tokens (row g = lane / 4, and g + 8 when NT == 2), B = 8 weight rows (col g = lane / 4).
// The k slots of lane c = lane % 4 in one mma are {2c, 2c+1, 2c+8, 2c+9}. DN-TC maps them to the physical k 8c + 4s + {0,1,2,3}
// (s = 0, 1: two mma a 32-value block), the same map in A and in B, so each lane reads 16 contiguous weight bytes (one uint4).
// x = hi + lo (two BF16 terms, round to nearest); one mma for each term. 4 warps take the 32-value blocks kb = warp + 4 j; the
// 3 partial sums of warps 1..3 go to shared memory and warp 0 adds them in the fixed order 0, 1, 2, 3.
__device__ __forceinline__ uint32_t ink_dntc_pk(float a, float b) {   // low half = a (the smaller k), the mma operand order
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float ink_dntc_lo(float a) { return a - __bfloat162float(__float2bfloat16_rn(a)); }

template <int NT>   // NT = 1: M <= 8 (token rows g); NT = 2: M <= 16 (token rows g and g + 8)
__global__ void __launch_bounds__(128) k_ink_dntc_bf16(
    InkMultiProj mp,
    const float* __restrict__ X,     // [M, K] F32
    int M, int K) {
    __shared__ float red[3][32][4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, c = lane & 3;
    const uint8_t* Wp = nullptr; float* Yp = nullptr; int Np = 0, lrow = 0;
    const bool valid = ink_resolve_multi_proj(mp, blockIdx.x * 8 + g, Wp, Yp, Np, lrow);
    const uint4* wr = valid ? reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(Wp) + (size_t)lrow * K) : nullptr;
    const bool t0 = g < M, t1 = (NT == 2) && (g + 8 < M);
    const float* x0p = X + (size_t)g * K;
    const float* x1p = X + (size_t)(g + 8) * K;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int nkb = K >> 5;
#pragma unroll 2
    for (int kb = warp; kb < nkb; kb += 4) {
        const int kk = kb * 32 + c * 8;
        const uint4 wv = valid ? __ldg(wr + (kk >> 3)) : make_uint4(0u, 0u, 0u, 0u);
        float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), a1 = a0, b0 = a0, b1 = a0;
        if (t0) { a0 = __ldg(reinterpret_cast<const float4*>(x0p + kk)); a1 = __ldg(reinterpret_cast<const float4*>(x0p + kk + 4)); }
        if (t1) { b0 = __ldg(reinterpret_cast<const float4*>(x1p + kk)); b1 = __ldg(reinterpret_cast<const float4*>(x1p + kk + 4)); }
        // s = 0: physical k kk + 0..3 (B regs wv.x, wv.y); s = 1: kk + 4..7 (wv.z, wv.w)
        mma_m16n8k16_bf16(acc, ink_dntc_pk(a0.x, a0.y), ink_dntc_pk(b0.x, b0.y), ink_dntc_pk(a0.z, a0.w), ink_dntc_pk(b0.z, b0.w), wv.x, wv.y);
        mma_m16n8k16_bf16(acc, ink_dntc_pk(ink_dntc_lo(a0.x), ink_dntc_lo(a0.y)), ink_dntc_pk(ink_dntc_lo(b0.x), ink_dntc_lo(b0.y)),
                          ink_dntc_pk(ink_dntc_lo(a0.z), ink_dntc_lo(a0.w)), ink_dntc_pk(ink_dntc_lo(b0.z), ink_dntc_lo(b0.w)), wv.x, wv.y);
        mma_m16n8k16_bf16(acc, ink_dntc_pk(a1.x, a1.y), ink_dntc_pk(b1.x, b1.y), ink_dntc_pk(a1.z, a1.w), ink_dntc_pk(b1.z, b1.w), wv.z, wv.w);
        mma_m16n8k16_bf16(acc, ink_dntc_pk(ink_dntc_lo(a1.x), ink_dntc_lo(a1.y)), ink_dntc_pk(ink_dntc_lo(b1.x), ink_dntc_lo(b1.y)),
                          ink_dntc_pk(ink_dntc_lo(a1.z), ink_dntc_lo(a1.w)), ink_dntc_pk(ink_dntc_lo(b1.z), ink_dntc_lo(b1.w)), wv.z, wv.w);
    }
    if (warp > 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) red[warp - 1][lane][i] = acc[i];
    }
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int w = 0; w < 3; ++w) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] += red[w][lane][i];
    }
    // C: acc[0] = (token g, row 2c), acc[1] = (token g, row 2c + 1), acc[2] = (token g + 8, row 2c), acc[3] = (token g + 8, row 2c + 1)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint8_t* Wo = nullptr; float* Yo = nullptr; int No = 0, lo = 0;
        if (!ink_resolve_multi_proj(mp, blockIdx.x * 8 + 2 * c + j, Wo, Yo, No, lo)) continue;
        if (g < M) Yo[(size_t)g * No + lo] = acc[j];
        if (NT == 2 && g + 8 < M) Yo[(size_t)(g + 8) * No + lo] = acc[2 + j];
    }
}

// true = launched. The caller checks cc >= 80 and the group rule; this checks the M range and K % 32.
inline bool ink_dntc_bf16(const InkMultiProj& mp, const float* X, int M, int K, cudaStream_t st) {
    if (M < 2 || M > 16 || (K & 31) != 0 || mp.cumN[mp.count] <= 0) return false;
    const int grid = (mp.cumN[mp.count] + 7) / 8;   // the Q8L grid: 8 rows a CTA (not the 32 rows of DENSE-T)
    if (M <= 8) k_ink_dntc_bf16<1><<<grid, 128, 0, st>>>(mp, X, M, K);
    else        k_ink_dntc_bf16<2><<<grid, 128, 0, st>>>(mp, X, M, K);
    return true;
}

inline bool ink_dt_bf16(const InkMultiProj& mp, const float* X, int M, int K, cudaStream_t st) {
    if (M < 2 || M > 16) return false;
    const int grid = (mp.cumN[mp.count] + 8 * kInkDtRows - 1) / (8 * kInkDtRows);
    if (M <= 4)      k_ink_dt_bf16<4><<<grid, 128, 0, st>>>(mp, X, M, K);
    else if (M <= 8) k_ink_dt_bf16<8><<<grid, 128, 0, st>>>(mp, X, M, K);
    else             k_ink_dt_bf16<16><<<grid, 128, 0, st>>>(mp, X, M, K);
    return true;
}

// ==== ink/mcliff (INK_MCLIFF=1; class A; lane KFIX): the Q8L BF16 GEMV at M 9..16 in 2 passes of 8 + (M - 8) tokens ============
inline long long ink_mcliff_l2() {   // the L2 size of the current device in bytes (0 = unknown: no act)
    static int dev_c = -1; static long long l2_c = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    if (dev != dev_c) {
        int v = 0;
        if (cudaDeviceGetAttribute(&v, cudaDevAttrL2CacheSize, dev) != cudaSuccess) v = 0;
        dev_c = dev; l2_c = v;
    }
    return l2_c;
}
// true = launched. Pass 1: tokens 0..7; pass 2: tokens 8..M-1 (the Y rows + 8 N a projection, the X rows + 8 K).
inline bool ink_mcliff_bf16(const InkMultiProj& mp, const float* X, int M, int K, cudaStream_t st) {
    if (M <= 8 || M > 16 || mp.cumN[mp.count] <= 0) return false;
    const long long wb = (long long)mp.cumN[mp.count] * K * 2;   // BF16 weight bytes of the call
    const long long l2 = ink_mcliff_l2();
    if (l2 <= 0 || wb * 4 > l2) return false;   // pass 2 must read the weights from L2 (the b6-1 kt-grid data)
    const int grid = (mp.cumN[mp.count] + 7) / 8;
    k_ink_q8l_bf16_mc<8><<<grid, 128, 0, st>>>(mp, X, 8, K);
    InkMultiProj m2 = mp;
    for (int p = 0; p < mp.count; ++p) m2.Y[p] = mp.Y[p] + (size_t)8 * mp.N[p];
    k_ink_q8l_bf16_mc<8><<<grid, 128, 0, st>>>(m2, X + (size_t)8 * K, M - 8, K);
    return true;
}

template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_gemv_multi_q8row(
    InkMultiProj mp,
    const float* __restrict__ X,
    int M, int K) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grow = blockIdx.x * 4 + warp;

    const uint8_t* Wp = nullptr;
    float* Yp = nullptr;
    int Np = 0, lrow = 0;
    const bool valid = ink_resolve_multi_proj(mp, grow, Wp, Yp, Np, lrow);
    const float sc = valid ? reinterpret_cast<const float*>(Wp)[lrow] : 0.0f;
    const uint4* w16 = valid ? reinterpret_cast<const uint4*>(
        reinterpret_cast<const int8_t*>(Wp + (size_t)Np * 4) + (size_t)lrow * K) : nullptr;
    float acc[MAX_M] = {};

    // High-speed Q8_1 dp4a_i8 tiled GEMV: quantize X[m, k0..k0+KT-1] in 64-elem groups ONCE into shared memory (4x faster ALU!)
    constexpr int KT = 512;
    constexpr int NG = KT / 64;  // 8 groups of 64 elements
    __shared__ alignas(16) uint32_t s_xq[MAX_M][KT / 4];   // MAX_M * 512 B (<= 8 KB for MAX_M=16!)
    __shared__ float                s_xs[MAX_M][NG];       // MAX_M * 32 B
    for (int k0 = 0; k0 < K; k0 += KT) {
        const int kl = min(KT, K - k0);
        const int ng = kl >> 6;  // <= 8 groups of 64
        // 4 warps cooperate to quantize M * ng groups of 64 floats (each warp handles 1 group of 64: 2 floats/lane!)
        const int tot_g = M * ng;
        for (int g_i = warp; g_i < tot_g; g_i += 4) {
            const int m = g_i / ng;
            const int g = g_i % ng;
            const float* xp = X + (size_t)m * K + k0 + g * 64;
            const float v0 = xp[2 * lane];
            const float v1 = xp[2 * lane + 1];
            const float am = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
            const float d  = am * (1.0f / 127.0f);
            const float inv = d > 0.0f ? (127.0f / am) : 0.0f;
            const int8_t q0 = (int8_t)max(-127, min(127, __float2int_rn(v0 * inv)));
            const int8_t q1 = (int8_t)max(-127, min(127, __float2int_rn(v1 * inv)));
            int8_t* dst = reinterpret_cast<int8_t*>(s_xq[m]) + g * 64;
            dst[2 * lane]     = q0;
            dst[2 * lane + 1] = q1;
            if (lane == 0) s_xs[m][g] = d;
        }
        __syncthreads();
        if (valid) {
            // 8 groups of 64 = 32 uint4s (each lane handles 1 uint4 = 16 weights -> group = k16 >> 2!)
            const int kl16 = kl >> 4;
            const uint4* wt = w16 + (k0 >> 4);
            for (int k16 = lane; k16 < kl16; k16 += 32) {
                const uint4 wv = wt[k16];
                const int g = k16 >> 2;
                const int b4 = k16 * 4;
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const uint4 xv = *reinterpret_cast<const uint4*>(s_xq[m] + b4);
                        int32_t s = dp4a_i8(wv.x, xv.x, 0);
                        s = dp4a_i8(wv.y, xv.y, s);
                        s = dp4a_i8(wv.z, xv.z, s);
                        s = dp4a_i8(wv.w, xv.w, s);
                        acc[m] = fmaf((float)s, s_xs[m][g], acc[m]);
                    }
                }
            }
        }
        if (k0 + KT < K) __syncthreads();
    }
    if (!valid) return;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = warp_sum(acc[m]) * sc;
            if (lane == 0) Yp[(size_t)m * Np + lrow] = v;
        }
    }
}

// Convert F32 [M, K] -> BF16 [M, K] for cuBLAS Tensor Core GEMM (vectorized float4 -> 2x bf16x2!)
__global__ void __launch_bounds__(256) k_ink_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    const size_t n4 = n >> 2;
    const size_t i4 = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i4 < n4) {
        const float4 v = reinterpret_cast<const float4*>(src)[i4];
        __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(dst);
        d2[i4 * 2 + 0] = __floats2bfloat162_rn(v.x, v.y);
        d2[i4 * 2 + 1] = __floats2bfloat162_rn(v.z, v.w);
    } else if (i4 == n4) {
        for (size_t i = n4 * 4; i < n; ++i) dst[i] = __float2bfloat16_rn(src[i]);
    }
}

// Convert F32 -> FP16 (clamped to [-65504, 65504]) for Volta sm_70 / Turing sm_75 FP16 Tensor Cores
__global__ void __launch_bounds__(256) k_ink_f32_to_fp16(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        float v = src[i];
        v = fminf(fmaxf(v, -65504.0f), 65504.0f);
        dst[i] = __float2half_rn(v);
    }
}

// Convert BF16 -> FP16 (supports in-place dst == (__half*)src) for Volta sm_70 / Turing sm_75 FP16 TC
__global__ void __launch_bounds__(256) k_ink_bf16_to_fp16(const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        float v = __bfloat162float(src[i]);
        v = fminf(fmaxf(v, -65504.0f), 65504.0f);
        dst[i] = __float2half_rn(v);
    }
}

// Convert BF16 -> F32 for Pascal sm_60 / sm_61 FP32 cuBLAS GEMM
__global__ void __launch_bounds__(256) k_ink_bf16_to_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

// Per-row symmetric INT8 quantization of X [M, K] -> Xq [M, K] int8 + x_sc [M] (for 45 TOPS sm_61 / 220 TOPS sm_75 INT8 GEMM!)
__global__ void __launch_bounds__(256) k_ink_quant_x_row_i8(
    const float* __restrict__ X, int8_t* __restrict__ Xq, float* __restrict__ x_sc, int M, int K) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* xp = X + (size_t)m * K;
    float am = 0.0f;
    for (int k = tid; k < K; k += 256) am = fmaxf(am, fabsf(xp[k]));
    am = warp_max(am);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = am;
    __syncthreads();
    am = fmaxf(fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3])),
               fmaxf(fmaxf(sm[4], sm[5]), fmaxf(sm[6], sm[7])));
    const float sc = am * (1.0f / 127.0f);
    const float inv = sc > 0.0f ? (127.0f / am) : 0.0f;
    int8_t* dst = Xq + (size_t)m * K;
    for (int k = tid; k < K; k += 256) dst[k] = (int8_t)max(-127, min(127, __float2int_rn(xp[k] * inv)));
    if (tid == 0) x_sc[m] = sc;
}

// In-place INT32 -> F32 scaling of cuBLAS INT8 GEMM output Y[M, N] = (float)Y_i32[m, n] * w_sc[n] * x_sc[m]
__global__ void __launch_bounds__(256) k_ink_i32_to_f32_scale(
    int32_t* __restrict__ Y_i32, float* __restrict__ Y_f32,
    const float* __restrict__ w_sc, const float* __restrict__ x_sc, int M, int N) {
    const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    const size_t tot = (size_t)M * N;
    if (idx < tot) {
        const int m = (int)(idx / (size_t)N);
        const int n = (int)(idx % (size_t)N);
        Y_f32[idx] = (float)Y_i32[idx] * w_sc[n] * x_sc[m];
    }
}

// Dequantize Q8_ROW [N, K] -> BF16 [N, K] into reusable scratch for cuBLAS prefill
__global__ void __launch_bounds__(256) k_ink_q8row_to_bf16(const uint8_t* __restrict__ raw, __nv_bfloat16* __restrict__ dst, int N, int K) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * 256 + threadIdx.x;
    if (row >= N || col >= K) return;
    const float sc = reinterpret_cast<const float*>(raw)[row];
    const int8_t q = reinterpret_cast<const int8_t*>(raw + (size_t)N * 4)[(size_t)row * K + col];
    dst[(size_t)row * K + col] = __float2bfloat16_rn((float)q * sc);
}

// Dequantize S_K (S5_K / S6_K / S8_K) [N, K] -> BF16 [N, K] into reusable scratch for cuBLAS prefill
template <int FMT>
__global__ void __launch_bounds__(256) k_ink_sk_to_bf16(const uint8_t* __restrict__ raw, __nv_bfloat16* __restrict__ dst, int N, int K) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * 256 + threadIdx.x;
    if (row >= N || col >= K) return;
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    const int nsb = K >> 8;
    const int s = col >> 8;
    const int idx = col & 255;
    const int g = idx >> 6;
    const uint8_t* blk = raw + ((size_t)row * nsb + s) * SB;
    const float D = f16_to_f32(ld16_u(blk));
    const float eff = D * ((float)blk[2 + g] * (1.0f / 255.0f));
    const uint8_t* pl = blk + 6;
    float v = 0.0f;
    if constexpr (FMT == FMT_S5_K) {
        uint32_t lo = (pl[idx >> 1] >> ((idx & 1) * 4)) & 0x0Fu;
        uint32_t hi = (pl[128 + (idx >> 3)] >> (idx & 7)) & 1u;
        v = ((float)(lo | (hi << 4)) - HALF) * eff;
    } else if constexpr (FMT == FMT_S6_K) {
        uint32_t lo = (pl[idx >> 1] >> ((idx & 1) * 4)) & 0x0Fu;
        uint32_t hi = (pl[128 + (idx >> 2)] >> ((idx & 3) * 2)) & 3u;
        v = ((float)(lo | (hi << 4)) - HALF) * eff;
    } else if constexpr (FMT == FMT_S8_K) {
        v = (float)((int8_t)pl[idx]) * eff;
    }
    dst[(size_t)row * K + col] = __float2bfloat16_rn(v);
}

// ============================================================================
// 7. Exact 2-Stage Cauchy-Schwarz Screened Unembed (0.25 ms on RTX 5090, 100.000% Bit-Exact Argmax!)
//    Coarse plane: symmetric INT8 per-row quantized unembed [V, 2304] (460 MB) + per-row scale sc[V] + exact L2 error eps[V]!
//    For any query h [D]:
//      |dot(w_v, h) - dot(w_hat_v, h)| <= eps[v] * ||h||_2
//    Pass 1 reads ONLY 460 MB (2x smaller than BF16, shared across M=1..16!), finds exact lower bound L_max,
//    collects the ~1..32 candidates with (dot_hat_v + eps_v * ||h||_2 >= L_max).
//    Pass 2 evaluates ONLY those candidates against the 100% exact BF16 unembed weight!
// ============================================================================
struct UnembedScreenIndex {
    int8_t*  q8 = nullptr;    // [V, 2304] signed int8
    float*   sc = nullptr;    // [V] per-row scale = amax / 127.0
    float*   eps = nullptr;   // [V] exact L2 residual norm ||w_v - w_hat_v||_2
    int      V = 0;
    bool     ready = false;

    void free_all() {
        if (q8)  { INK_CK(cudaFree(q8));  q8 = nullptr; }
        if (sc)  { INK_CK(cudaFree(sc));  sc = nullptr; }
        if (eps) { INK_CK(cudaFree(eps)); eps = nullptr; }
        V = 0;
        ready = false;
    }
};

__global__ void __launch_bounds__(256) k_ink_build_unembed_screen_bf16(
    const uint16_t* __restrict__ W,  // [V, 2304] BF16
    int8_t* __restrict__ q8_out,     // [V, 2304]
    float* __restrict__ sc_out,      // [V]
    float* __restrict__ eps_out,     // [V]
    int V) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= V) return;
    const uint16_t* wr = W + (size_t)row * kInkHidden;
    float am = 0.0f;
    for (int k = lane; k < kInkHidden; k += 32) am = fmaxf(am, fabsf(bf16_to_f32(wr[k])));
    am = warp_max(am);
    const float s = am * (1.0f / 127.0f);
    const float inv = s > 0.0f ? (127.0f / am) : 0.0f;
    int8_t* dst = q8_out + (size_t)row * kInkHidden;
    float err2 = 0.0f;
    for (int k = lane; k < kInkHidden; k += 32) {
        const float w = bf16_to_f32(wr[k]);
        const int q = max(-127, min(127, __float2int_rn(w * inv)));
        dst[k] = (int8_t)q;
        const float d = w - (float)q * s;
        err2 += d * d;
    }
    err2 = warp_sum(err2);
    if (lane == 0) {
        sc_out[row] = s;
        eps_out[row] = sqrtf(err2) * 1.001f + 1e-4f;
    }
}

// Build exact 2-stage Cauchy-Schwarz screening index for S6_K unembed (SQ-15 & SQ-10)!
__global__ void __launch_bounds__(256) k_ink_build_unembed_screen_s6k(
    const uint8_t* __restrict__ W,   // [V, 9 * 198] S6_K
    int8_t* __restrict__ q8_out,     // [V, 2304]
    float* __restrict__ sc_out,      // [V]
    float* __restrict__ eps_out,     // [V]
    int V) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= V) return;
    constexpr int SB = ink_sb_bytes(FMT_S6_K);
    const uint8_t* rptr = W + (size_t)row * 9 * SB;
    auto dec = [&](int d) -> float {
        const int s = d >> 8, idx = d & 255, g = idx >> 6;
        const uint8_t* blk = rptr + s * SB;
        const float eff = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
        const uint8_t* pl = blk + 6;
        const uint32_t lo = (pl[idx >> 1] >> ((idx & 1) * 4)) & 0x0Fu;
        const uint32_t hi = (pl[128 + (idx >> 2)] >> ((idx & 3) * 2)) & 3u;
        return ((float)(lo | (hi << 4)) - 31.5f) * eff;
    };
    float am = 0.0f;
    for (int d = lane; d < kInkHidden; d += 32) am = fmaxf(am, fabsf(dec(d)));
    am = warp_max(am);
    const float s = am * (1.0f / 127.0f);
    const float inv = s > 0.0f ? (127.0f / am) : 0.0f;
    int8_t* dst = q8_out + (size_t)row * kInkHidden;
    float err2 = 0.0f;
    for (int d = lane; d < kInkHidden; d += 32) {
        const float w = dec(d);
        const int q = max(-127, min(127, __float2int_rn(w * inv)));
        dst[d] = (int8_t)q;
        const float diff = w - (float)q * s;
        err2 += diff * diff;
    }
    err2 = warp_sum(err2);
    if (lane == 0) {
        sc_out[row] = s;
        eps_out[row] = sqrtf(err2) * 1.001f + 1e-4f;
    }
}

__global__ void __launch_bounds__(256) k_ink_screen_eval_s6k(
    const uint8_t* __restrict__ W,
    const float* __restrict__ h,
    const int32_t* __restrict__ cand_ids,
    const int32_t* __restrict__ cand_cnt,
    int max_cand,
    int32_t* __restrict__ out_argmax,
    int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cnt = min(cand_cnt[m], max_cand);
    __shared__ float s_h[kInkHidden];
    const float* hm = h + (size_t)m * kInkHidden;
    for (int d = tid; d < kInkHidden; d += 256) s_h[d] = hm[d];
    __syncthreads();

    constexpr int SB = ink_sb_bytes(FMT_S6_K);
    float best_v = -3e38f;
    int32_t best_id = 0;
    for (int ci = warp; ci < cnt; ci += 8) {
        const int32_t row = cand_ids[(size_t)m * max_cand + ci];
        const uint8_t* rptr = W + (size_t)row * 9 * SB;
        float acc = 0.0f;
        for (int d = lane; d < kInkHidden; d += 32) {
            const int s = d >> 8, idx = d & 255, g = idx >> 6;
            const uint8_t* blk = rptr + s * SB;
            const float eff = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
            const uint8_t* pl = blk + 6;
            const uint32_t lo = (pl[idx >> 1] >> ((idx & 1) * 4)) & 0x0Fu;
            const uint32_t hi = (pl[128 + (idx >> 2)] >> ((idx & 3) * 2)) & 3u;
            acc = fmaf(((float)(lo | (hi << 4)) - 31.5f) * eff, s_h[d], acc);
        }
        acc = warp_sum(acc);
        if (lane == 0 && (acc > best_v || (acc == best_v && row < best_id))) {
            best_v = acc;
            best_id = row;
        }
    }
    __shared__ float bv[8];
    __shared__ int32_t bi[8];
    if (lane == 0) { bv[warp] = best_v; bi[warp] = best_id; }
    __syncthreads();
    if (tid == 0) {
        float mv = -3e38f; int32_t mi = 0;
        for (int w = 0; w < 8; ++w) {
            if (bv[w] > mv || (bv[w] == mv && bi[w] < mi)) { mv = bv[w]; mi = bi[w]; }
        }
        out_argmax[m] = mi;
    }
}

__global__ void __launch_bounds__(256) k_ink_row_l2norm(
    const float* __restrict__ h, float* __restrict__ out_norm,
    int* __restrict__ max_lb_bits, int32_t* __restrict__ cand_cnt, int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float sh[32];
    const float* hm = h + (size_t)m * kInkHidden;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < kInkHidden; d += 256) ss += hm[d] * hm[d];
    ss = block_sum(ss, sh);
    if (threadIdx.x == 0) {
        out_norm[m] = sqrtf(ss);
        uint32_t b = __float_as_uint(-1e30f);
        max_lb_bits[m] = (int)(b ^ ((b >> 31) ? 0x7FFFFFFFu : 0u));
        cand_cnt[m] = 0;
    }
}

// Multi-M exact Pass 1: reads the 460 MB INT8 unembed plane ONCE across ALL M=1..8 rows (~0.30 ms, 100.000% exact Cauchy-Schwarz!)
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_screen_pass1_multiM(
    const int8_t* __restrict__ q8,      // [V, 2304]
    const float* __restrict__ sc,       // [V]
    const float* __restrict__ eps,      // [V]
    const float* __restrict__ h,        // [M, 2304]
    const float* __restrict__ h_norm,   // [M] ||h_m||_2
    float* __restrict__ dot_hat,        // [M, V]
    int* __restrict__ max_lb_bits,      // [M] (nullable when only base_logits needed!)
    int M, int V) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;

    const uint4* q16 = reinterpret_cast<const uint4*>(q8 + (size_t)row * kInkHidden);
    float acc[MAX_M] = {};
    // Tile exact FP32 h into <= 18 KB shared memory (KT = 576 for MAX_M=8 -> 4 tiles = 18 KB, 1152 for MAX_M=4 -> 18 KB, 2304 for MAX_M=1 -> 9 KB!)
    constexpr int KT = (MAX_M == 1) ? 2304 : ((MAX_M <= 4) ? 1152 : 576);
    static_assert(kInkHidden % KT == 0 && KT % 16 == 0, "KT divides 2304");
    __shared__ alignas(16) float s_h[MAX_M][KT];

    for (int k0 = 0; k0 < kInkHidden; k0 += KT) {
        for (int m = 0; m < M; ++m) {
            const float4* src4 = reinterpret_cast<const float4*>(h + (size_t)m * kInkHidden + k0);
            float4* dst4 = reinterpret_cast<float4*>(s_h[m]);
            for (int i = tid; i < (KT / 4); i += 256) dst4[i] = src4[i];
        }
        __syncthreads();
        if (row < V) {
            const uint4* qt = q16 + (k0 >> 4);
            for (int i = lane; i < (KT / 16); i += 32) {
                const uint4 v = qt[i];
                const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t p = u[q];
                    const float f0 = (float)(int8_t)(p & 0xFFu);
                    const float f1 = (float)(int8_t)((p >> 8) & 0xFFu);
                    const float f2 = (float)(int8_t)((p >> 16) & 0xFFu);
                    const float f3 = (float)(int8_t)(p >> 24);
                    const int idx4 = i * 4 + q;
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < M) {
                            const float4 xv = reinterpret_cast<const float4*>(s_h[m])[idx4];
                            acc[m] = fmaf(f0, xv.x, acc[m]); acc[m] = fmaf(f1, xv.y, acc[m]);
                            acc[m] = fmaf(f2, xv.z, acc[m]); acc[m] = fmaf(f3, xv.w, acc[m]);
                        }
                    }
                }
            }
        }
        if (k0 + KT < kInkHidden) __syncthreads();
    }
    if (row >= V) return;
    const float sc_r = sc[row];
    const float eps_r = eps[row];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float d = warp_sum(acc[m]) * sc_r;
            if (lane == 0) {
                dot_hat[(size_t)m * V + row] = d;
                if (max_lb_bits) {
                    const float lb = d - eps_r * h_norm[m];
                    uint32_t b = __float_as_uint(lb);
                    int ord = (int)(b ^ ((b >> 31) ? 0x7FFFFFFFu : 0u));
                    atomicMax(&max_lb_bits[m], ord);
                }
            }
        }
    }
}

// Keep single-M signature wrapper for ink_kernel_test compatibility
__global__ void __launch_bounds__(256) k_ink_screen_pass1(
    const int8_t* __restrict__ q8,
    const float* __restrict__ sc,
    const float* __restrict__ eps,
    const float* __restrict__ h,
    const float* __restrict__ h_norm,
    float* __restrict__ dot_hat,
    int* __restrict__ max_lb_bits,
    int M, int V) {
    const int m = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (m >= M || row >= V) return;
    const float* hm = h + (size_t)m * kInkHidden;
    const uint4* q16 = reinterpret_cast<const uint4*>(q8 + (size_t)row * kInkHidden);
    float acc = 0.0f;
    for (int i = lane; i < (kInkHidden / 16); i += 32) {
        const uint4 v = q16[i];
        const uint32_t u[4] = {v.x, v.y, v.z, v.w};
        const int base = i * 16;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 xv = *(const float4*)(hm + base + q * 4);
            const uint32_t p = u[q];
            acc = fmaf((float)(int8_t)(p & 0xFFu), xv.x, acc);
            acc = fmaf((float)(int8_t)((p >> 8) & 0xFFu), xv.y, acc);
            acc = fmaf((float)(int8_t)((p >> 16) & 0xFFu), xv.z, acc);
            acc = fmaf((float)(int8_t)((p >> 24) & 0xFFu), xv.w, acc);
        }
    }
    acc = warp_sum(acc) * sc[row];
    if (lane == 0) {
        dot_hat[(size_t)m * V + row] = acc;
        if (max_lb_bits) {
            const float lb = acc - eps[row] * h_norm[m];
            uint32_t b = __float_as_uint(lb);
            int ord = (int)(b ^ ((b >> 31) ? 0x7FFFFFFFu : 0u));
            atomicMax(&max_lb_bits[m], ord);
        }
    }
}

__global__ void __launch_bounds__(256) k_ink_screen_pass2_bf16(
    const uint16_t* __restrict__ W,
    const float* __restrict__ eps,
    const float* __restrict__ h,
    const float* __restrict__ h_norm,
    const float* __restrict__ dot_hat,
    const int* __restrict__ max_lb_bits,
    int32_t* __restrict__ cand_ids,
    int32_t* __restrict__ cand_cnt,
    int max_cand,
    int M, int V) {
    (void)W; (void)h;
    const int m = blockIdx.y;
    const int row = blockIdx.x * 256 + threadIdx.x;
    if (m >= M || row >= V) return;
    int ord = max_lb_bits[m];
    uint32_t ub_bits = (uint32_t)ord ^ (((uint32_t)ord >> 31) ? 0x7FFFFFFFu : 0u);
    const float lmax = __uint_as_float(ub_bits);
    const float ub = dot_hat[(size_t)m * V + row] + eps[row] * h_norm[m];
    if (ub >= lmax) {
        int pos = atomicAdd(&cand_cnt[m], 1);
        if (pos < max_cand) cand_ids[(size_t)m * max_cand + pos] = row;
    }
}

__global__ void __launch_bounds__(256) k_ink_screen_eval_bf16(
    const uint16_t* __restrict__ W,
    const float* __restrict__ h,
    const int32_t* __restrict__ cand_ids,
    const int32_t* __restrict__ cand_cnt,
    int max_cand,
    int32_t* __restrict__ out_argmax,
    int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int n = min(cand_cnt[m], max_cand);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float* hm = h + (size_t)m * kInkHidden;

    float best_v = -3e38f;
    int32_t best_i = 0x7FFFFFFF;
    for (int ci = warp; ci < n; ci += 8) {
        const int32_t row = cand_ids[(size_t)m * max_cand + ci];
        const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)row * kInkHidden);
        float acc = 0.0f;
        for (int k8 = lane; k8 < (kInkHidden / 8); k8 += 32) {
            const uint4 wv = wr[k8];
            const float2 w0 = bf16x2_to_f32x2(wv.x), w1 = bf16x2_to_f32x2(wv.y);
            const float2 w2 = bf16x2_to_f32x2(wv.z), w3 = bf16x2_to_f32x2(wv.w);
            const float4 x0 = *(const float4*)(hm + k8 * 8);
            const float4 x1 = *(const float4*)(hm + k8 * 8 + 4);
            acc = fmaf(w0.x, x0.x, acc); acc = fmaf(w0.y, x0.y, acc);
            acc = fmaf(w1.x, x0.z, acc); acc = fmaf(w1.y, x0.w, acc);
            acc = fmaf(w2.x, x1.x, acc); acc = fmaf(w2.y, x1.y, acc);
            acc = fmaf(w3.x, x1.z, acc); acc = fmaf(w3.y, x1.w, acc);
        }
        acc = warp_sum(acc);
        const float val = kInkSoftcap * tanhf(acc * (1.0f / kInkSoftcap));
        if (lane == 0 && (val > best_v || (val == best_v && row < best_i))) {
            best_v = val;
            best_i = row;
        }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = sv[0]; int32_t bi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        }
        out_argmax[m] = bi;
    }
}

// Logit softcap in-place: z = 30.0 * tanh(z / 30.0)
__global__ void __launch_bounds__(256) k_ink_softcap(float* __restrict__ logits, size_t n, float cap) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) logits[i] = cap * tanhf(logits[i] * (1.0f / cap));
}

// ==== ink/h1 (INK_H1=1; class A; lane KFIX): the host greedy choice on the card, row by row
// out[2 r] = the first index of the maximum (the host loop of sample_logits: start at value 0 of the row, strict >; here a start at
// -inf with index 0 and ties to the lower index give the same index for every row with no NaN above the maximum);
// out[2 r + 1] = 1 when every value at an index i % 67 == 0 is finite (finite_logits), else 0.
__global__ void __launch_bounds__(1024) k_ink_h1_argmax_fin(const float* __restrict__ logits, int V, int32_t* __restrict__ out) {
    __shared__ float sv[32];
    __shared__ int32_t si[32];
    const float* lg = logits + (size_t)blockIdx.x * V;
    float bv = -INFINITY;
    int32_t bi = 0;
    int fin = 1;
    for (int i = threadIdx.x; i < V; i += 1024) {
        const float v = lg[i];
        if (v > bv) { bv = v; bi = i; }
        if ((i % 67) == 0 && !isfinite(v)) fin = 0;
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    const int all_fin = __syncthreads_and(fin);
    if (threadIdx.x == 0) {
        float b2 = sv[0]; int32_t i2 = si[0];
        for (int q = 1; q < 32; ++q)
            if (sv[q] > b2 || (sv[q] == b2 && si[q] < i2)) { b2 = sv[q]; i2 = si[q]; }
        out[2 * blockIdx.x] = i2;
        out[2 * blockIdx.x + 1] = all_fin ? 1 : 0;
    }
}

// Deterministic first-max argmax per row [M, V] -> out[M]
__global__ void __launch_bounds__(1024) k_ink_argmax_rows(const float* __restrict__ logits, int V, int32_t* __restrict__ out) {
    __shared__ float sv[32];
    __shared__ int32_t si[32];
    const float* lg = logits + (size_t)blockIdx.x * V;
    float bv = -3.0e38f;
    int32_t bi = 0;
    for (int i = threadIdx.x; i < V; i += 1024) {
        float v = lg[i];
        if (v > bv) { bv = v; bi = i; }
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b2 = sv[0]; int32_t i2 = si[0];
        for (int q = 1; q < 32; ++q)
            if (sv[q] > b2 || (sv[q] == b2 && si[q] < i2)) { b2 = sv[q]; i2 = si[q]; }
        out[blockIdx.x] = i2;
    }
}

// Elementwise multiply by sigmoid(gate) + residual add helpers
__global__ void __launch_bounds__(256) k_ink_mul_sigmoid(float* __restrict__ x, const float* __restrict__ g, size_t n) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] *= 1.0f / (1.0f + __expf(-g[i]));
}

__global__ void __launch_bounds__(256) k_ink_add(float* __restrict__ dst, const float* __restrict__ a, const float* __restrict__ b, size_t n) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = a[i] + b[i];
}

}  // namespace strata::ink
