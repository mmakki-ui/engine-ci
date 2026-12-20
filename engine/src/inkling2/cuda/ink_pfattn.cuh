// engine/src/inkling2/cuda/ink_pfattn.cuh - ink/pfattn (lever PFATTN, class B; wf29-read).
// Native 24:8 GQA prefill attention on cuBLAS BF16/FP16 -> FP32 Tensor Cores:
//   - Q layout: [kh=0..7][m=0..M-1][g=0..2][d=0..127] (3*C contiguous query rows per KV head).
//   - K/V layout: [kh=0..7][ki=0..K_t-1][d=0..127] (NO 3x GQA duplication -> 3x fewer pack writes & K/V reads, -16 MiB).
//   - Q_CH_PF = 128: d_pf_s (24 MiB) + d_pf_p (12 MiB) + d_pf_k/v (8 MiB) = 44 MiB < 64 MiB L2 (-50.45 MiB net VRAM).
//   - For K_len > 2048: kt-outer / q0-inner packs each KV tile ONCE (instead of ceil(M/Q_CH) times) and skips future tiles.
//   - Softmax skips rt[1024] DRAM reads when dist >= 1024 (rt[1024] == 0.0f by k_ink_rel_table) and fast-skips masked tiles.
#pragma once

#include "ink_attn.cuh"
#include "../ink_trace.h"

namespace strata::ink {

constexpr int kInkPfAttnQCh = 128;   // L2-resident Q sub-chunk (44 MiB total working set < 64 MiB AD103 L2)

// Pack Q [M, 24, 128] F32 -> [8, M, 3, 128] BF16/FP16 so each KV head kh sees 3*C contiguous query rows [ci, g]
template <bool USE_FP16 = false>
__global__ void __launch_bounds__(128) k_ink_pfattn_pack_q(
    const float* __restrict__ q,
    void* __restrict__ q_out_v,
    int M) {
    const int h = blockIdx.x;   // 0..23
    const int m = blockIdx.y;   // 0..M-1
    const int d = threadIdx.x;  // 0..127
    if (h >= kInkHeads || m >= M) return;
    const int kh = h / 3;
    const int g  = h - kh * 3;
    uint16_t* q_out = reinterpret_cast<uint16_t*>(q_out_v);
    q_out[(((size_t)kh * M + m) * 3 + g) * kInkHeadDim + d] =
        pf_cvt_from_f32<USE_FP16>(q[((size_t)m * kInkHeads + h) * kInkHeadDim + d]);
}

// Pack K/V [8, K_len, 128] BF16/FP16 WITHOUT 3x GQA head duplication (3x fewer writes than k_ink_pf_pack_kv!)
template <bool USE_FP16 = false>
__global__ void __launch_bounds__(128) k_ink_pfattn_pack_kv(
    InkKvVisitDesc kv,
    int slot0, int k_start, int K_len,
    void* __restrict__ k_out_v,
    void* __restrict__ v_out_v) {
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
    const size_t dst_idx = ((size_t)kh * K_len + ki) * kInkHeadDim + d;
    reinterpret_cast<uint16_t*>(k_out_v)[dst_idx] = kb;
    reinterpret_cast<uint16_t*>(v_out_v)[dst_idx] = vb;
}

// Single-tile softmax for GQA layout [8, C, 3, K_len] (skips rt[1024] DRAM read when dist >= kInkRelExtent)
template <bool USE_FP16 = false>
__global__ void __launch_bounds__(256) k_ink_pfattn_softmax_rel_sink(
    const float* __restrict__ scores,     // [8, C, 3, K_len] F32
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    const float* __restrict__ sinks,      // [M, 24]
    void* __restrict__ probs_v,           // [8, C, 3, K_len] BF16/FP16
    int q0, int C, int k_start, int K_len, int p0, bool is_swa) {
    const int ci = blockIdx.x;  // 0..C-1
    const int h  = blockIdx.y;  // 0..23
    if (ci >= C || h >= kInkHeads) return;
    const int kh  = h / 3;
    const int g   = h - kh * 3;
    const int tid = threadIdx.x;
    const int m   = q0 + ci;
    const int qp  = p0 + m;
    const size_t row_idx = ((size_t)kh * C + ci) * 3 + g;
    const float* sc_row  = scores + row_idx * K_len;
    const float* rt      = rel_table + ((size_t)m * kInkHeads + h) * (kInkRelExtent + 1);
    const float sk       = sinks[(size_t)m * kInkHeads + h];
    uint16_t* pr_row     = reinterpret_cast<uint16_t*>(probs_v) + row_idx * K_len;
    __shared__ float sh[32];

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
                const float rb = (dist < kInkRelExtent) ? rt[dist] : 0.0f;
                const float v  = sc_row[ki] + rb;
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
}

// Unpack O [8, C, 3, 128] F32 -> out [q0..q0+C-1, 24, 128] F32 with fused * sigmoid(gate_attn)
__global__ void __launch_bounds__(128) k_ink_pfattn_unpack_o_gate(
    const float* __restrict__ o_in,
    const float* __restrict__ gate_attn,
    float* __restrict__ out,
    int q0, int C) {
    const int h  = blockIdx.x;  // 0..23
    const int ci = blockIdx.y;  // 0..C-1
    const int d  = threadIdx.x; // 0..127
    if (h >= kInkHeads || ci >= C) return;
    const int kh = h / 3;
    const int g  = h - kh * 3;
    const size_t ob = ((size_t)(q0 + ci) * kInkHeads + h) * kInkHeadDim + d;
    float v = o_in[(((size_t)kh * C + ci) * 3 + g) * kInkHeadDim + d];
    if (gate_attn) v *= 1.0f / (1.0f + __expf(-gate_attn[ob]));
    out[ob] = v;
}

// Initialize online softmax state for ALL M queries once before the kt-outer loop
__global__ void __launch_bounds__(128) k_ink_pfattn_online_init(
    const float* __restrict__ sinks,  // [M, 24]
    float* __restrict__ m_acc,        // [24, M]
    float* __restrict__ l_acc,        // [24, M]
    float* __restrict__ o_acc,        // [24, M, 128]
    int M) {
    const int h = blockIdx.x;   // 0..23
    const int m = blockIdx.y;   // 0..M-1
    const int d = threadIdx.x;  // 0..127
    if (h >= kInkHeads || m >= M) return;
    const size_t idx = (size_t)h * M + m;
    if (d == 0) {
        m_acc[idx] = sinks[(size_t)m * kInkHeads + h];
        l_acc[idx] = 1.0f;
    }
    o_acc[idx * kInkHeadDim + d] = 0.0f;
}

// Online tile softmax for GQA layout [8, C, 3, K_t] (fast-skips masked-out future rows & rt[1024] when dist >= 1024)
template <bool USE_FP16 = false>
__global__ void __launch_bounds__(256) k_ink_pfattn_softmax_tile_online(
    const float* __restrict__ scores,     // [8, C, 3, K_t] F32
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    void* __restrict__ probs_v,           // [8, C, 3, K_t] BF16/FP16
    float* __restrict__ m_acc,            // [24, M] in/out
    float* __restrict__ l_acc,            // [24, M] in/out
    float* __restrict__ alpha_out,        // [24, C]
    int q0, int C, int M, int k_tile_start, int K_t, int p0, bool is_swa) {
    const int ci = blockIdx.x;  // 0..C-1
    const int h  = blockIdx.y;  // 0..23
    if (ci >= C || h >= kInkHeads) return;
    const int kh  = h / 3;
    const int g   = h - kh * 3;
    const int tid = threadIdx.x;
    const int m   = q0 + ci;
    const int qp  = p0 + m;
    const size_t row_idx = ((size_t)kh * C + ci) * 3 + g;
    const size_t ml_idx  = (size_t)h * M + m;
    const size_t al_idx  = (size_t)h * C + ci;
    uint16_t* pr_row     = reinterpret_cast<uint16_t*>(probs_v) + row_idx * K_t;

    // Fast path: entire tile is causally masked out for query m (k_tile_start > qp)
    if (k_tile_start > qp) {
        const uint16_t z16 = pf_cvt_from_f32<USE_FP16>(0.0f);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int ki = t * 256 + tid;
            if (ki < K_t) pr_row[ki] = z16;
        }
        if (tid == 0) alpha_out[al_idx] = 1.0f;
        return;
    }

    const float* sc_row = scores + row_idx * K_t;
    const float* rt     = rel_table + ((size_t)m * kInkHeads + h) * (kInkRelExtent + 1);
    const bool no_rel   = (qp - (k_tile_start + K_t - 1)) >= kInkRelExtent;
    __shared__ float sh[32];

    const float m_old = m_acc[ml_idx];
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
                const float rb = (no_rel || dist >= kInkRelExtent) ? 0.0f : rt[dist];
                const float v  = sc_row[ki] + rb;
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
        m_acc[ml_idx]     = m_new;
        l_acc[ml_idx]     = l_acc[ml_idx] * alpha + tile_l;
        alpha_out[al_idx] = alpha;
    }
}

// Accumulate P@V tile o_tile [8, C, 3, 128] into o_acc [24, M, 128]; finalize on is_last
__global__ void __launch_bounds__(128) k_ink_pfattn_accum_tile(
    const float* __restrict__ o_tile,     // [8, C, 3, 128]
    const float* __restrict__ alpha_in,   // [24, C]
    const float* __restrict__ l_acc,      // [24, M]
    float* __restrict__ o_acc,            // [24, M, 128]
    const float* __restrict__ gate_attn,  // [M, 24, 128]
    float* __restrict__ out,              // [M, 24, 128]
    int q0, int C, int M, bool is_last) {
    const int h  = blockIdx.x;  // 0..23
    const int ci = blockIdx.y;  // 0..C-1
    const int d  = threadIdx.x; // 0..127
    if (h >= kInkHeads || ci >= C) return;
    const int kh = h / 3;
    const int g  = h - kh * 3;
    const int m  = q0 + ci;
    const size_t ml_idx  = (size_t)h * M + m;
    const size_t al_idx  = (size_t)h * C + ci;
    const size_t acc_off = ml_idx * kInkHeadDim + d;
    const size_t ot_off  = (((size_t)kh * C + ci) * 3 + g) * kInkHeadDim + d;
    const float v = o_acc[acc_off] * alpha_in[al_idx] + o_tile[ot_off];
    if (!is_last) {
        o_acc[acc_off] = v;
    } else {
        float res = v / l_acc[ml_idx];
        const size_t ob = ((size_t)m * kInkHeads + h) * kInkHeadDim + d;
        if (gate_attn) res *= 1.0f / (1.0f + __expf(-gate_attn[ob]));
        out[ob] = res;
    }
}

// Host dispatcher for PFATTN (batch=8 GQA cuBLAS GEMMs, Q_CH=128, kt-outer for K_len > kv_tile)
inline void ink_pfattn_launch(
    cudaStream_t st, cublasHandle_t cublas, int cur_cc, bool is_swa,
    int slot0, int p0_val, int M, int max_batch, int kv_tile,
    const InkKvVisitDesc& kv,
    const float* d_q, const float* d_rel_table, const float* d_sinks, const float* d_gate_attn, float* d_attn_out,
    __nv_bfloat16* d_pf_q, __nv_bfloat16* d_pf_k, __nv_bfloat16* d_pf_v,
    float* d_pf_s, __nv_bfloat16* d_pf_p, float* d_pf_o, float* d_pf_ot,
    float* d_pf_m, float* d_pf_l, float* d_alpha_tmp) {
    const bool use_fp16_pf = (cur_cc < 80);
    const cudaDataType_t pf_dt = use_fp16_pf ? CUDA_R_16F : CUDA_R_16BF;
    const cublasGemmAlgo_t pf_algo = (cur_cc >= 70) ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
    const int k_start = is_swa ? std::max(0, p0_val - kInkSwaWin + 1) : 0;
    const int K_len = (p0_val + M) - k_start;

    if (use_fp16_pf) k_ink_pfattn_pack_q<true><<<dim3(kInkHeads, M), 128, 0, st>>>(d_q, d_pf_q, M);
    else             k_ink_pfattn_pack_q<false><<<dim3(kInkHeads, M), 128, 0, st>>>(d_q, d_pf_q, M);

    constexpr int Q_CH = kInkPfAttnQCh;
    const float sc_qk = 0.08838834764831845f;
    const float one = 1.0f, zero = 0.0f;
    const int tiled = (K_len > kv_tile) ? 1 : 0;

    if (!tiled) {
        if (use_fp16_pf) k_ink_pfattn_pack_kv<true><<<dim3(kInkKVHeads, K_len), 128, 0, st>>>(kv, slot0, k_start, K_len, d_pf_k, d_pf_v);
        else             k_ink_pfattn_pack_kv<false><<<dim3(kInkKVHeads, K_len), 128, 0, st>>>(kv, slot0, k_start, K_len, d_pf_k, d_pf_v);
        for (int q0 = 0; q0 < M; q0 += Q_CH) {
            const int C = std::min(Q_CH, M - q0);
            const int k_sub_beg = is_swa ? std::max(k_start, p0_val + q0 - kInkSwaWin + 1) : k_start;
            const int k_sub_end = p0_val + q0 + C;
            const int k_off = k_sub_beg - k_start;
            const int K_sub = std::max(1, k_sub_end - k_sub_beg);
            INK_CUBLAS_CK(cublasGemmStridedBatchedEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                K_sub, 3 * C, kInkHeadDim, &sc_qk,
                d_pf_k + (size_t)k_off * kInkHeadDim, pf_dt, kInkHeadDim, (long long)K_len * kInkHeadDim,
                d_pf_q + (size_t)q0 * 3 * kInkHeadDim, pf_dt, kInkHeadDim, (long long)3 * M * kInkHeadDim,
                &zero, d_pf_s, CUDA_R_32F, K_sub, (long long)3 * C * K_sub,
                kInkKVHeads, CUBLAS_COMPUTE_32F, pf_algo));
            if (use_fp16_pf) {
                k_ink_pfattn_softmax_rel_sink<true><<<dim3(C, kInkHeads), 256, 0, st>>>(
                    d_pf_s, d_rel_table, d_sinks, d_pf_p, q0, C, k_sub_beg, K_sub, p0_val, is_swa);
            } else {
                k_ink_pfattn_softmax_rel_sink<false><<<dim3(C, kInkHeads), 256, 0, st>>>(
                    d_pf_s, d_rel_table, d_sinks, d_pf_p, q0, C, k_sub_beg, K_sub, p0_val, is_swa);
            }
            INK_CUBLAS_CK(cublasGemmStridedBatchedEx(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                kInkHeadDim, 3 * C, K_sub, &one,
                d_pf_v + (size_t)k_off * kInkHeadDim, pf_dt, kInkHeadDim, (long long)K_len * kInkHeadDim,
                d_pf_p, pf_dt, K_sub, (long long)3 * C * K_sub,
                &zero, d_pf_ot, CUDA_R_32F, kInkHeadDim, (long long)3 * C * kInkHeadDim,
                kInkKVHeads, CUBLAS_COMPUTE_32F, pf_algo));
            k_ink_pfattn_unpack_o_gate<<<dim3(kInkHeads, C), 128, 0, st>>>(d_pf_ot, d_gate_attn, d_attn_out, q0, C);
        }
    } else {
        k_ink_pfattn_online_init<<<dim3(kInkHeads, M), 128, 0, st>>>(d_sinks, d_pf_m, d_pf_l, d_pf_o, M);
        for (int kt = k_start; kt < p0_val + M; kt += kv_tile) {
            const int K_t = std::min(kv_tile, (p0_val + M) - kt);
            if (use_fp16_pf) k_ink_pfattn_pack_kv<true><<<dim3(kInkKVHeads, K_t), 128, 0, st>>>(kv, slot0, kt, K_t, d_pf_k, d_pf_v);
            else             k_ink_pfattn_pack_kv<false><<<dim3(kInkKVHeads, K_t), 128, 0, st>>>(kv, slot0, kt, K_t, d_pf_k, d_pf_v);
            for (int q0 = 0; q0 < M; q0 += Q_CH) {
                const int C = std::min(Q_CH, M - q0);
                const int q_k_beg = is_swa ? std::max(k_start, p0_val + q0 - kInkSwaWin + 1) : k_start;
                const int q_k_end = p0_val + q0 + C;
                if (kt + K_t <= q_k_beg || kt >= q_k_end) continue;
                const bool is_last = (kt + K_t >= q_k_end);
                INK_CUBLAS_CK(cublasGemmStridedBatchedEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    K_t, 3 * C, kInkHeadDim, &sc_qk,
                    d_pf_k, pf_dt, kInkHeadDim, (long long)K_t * kInkHeadDim,
                    d_pf_q + (size_t)q0 * 3 * kInkHeadDim, pf_dt, kInkHeadDim, (long long)3 * M * kInkHeadDim,
                    &zero, d_pf_s, CUDA_R_32F, K_t, (long long)3 * C * K_t,
                    kInkKVHeads, CUBLAS_COMPUTE_32F, pf_algo));
                if (use_fp16_pf) {
                    k_ink_pfattn_softmax_tile_online<true><<<dim3(C, kInkHeads), 256, 0, st>>>(
                        d_pf_s, d_rel_table, d_pf_p, d_pf_m, d_pf_l, d_alpha_tmp, q0, C, M, kt, K_t, p0_val, is_swa);
                } else {
                    k_ink_pfattn_softmax_tile_online<false><<<dim3(C, kInkHeads), 256, 0, st>>>(
                        d_pf_s, d_rel_table, d_pf_p, d_pf_m, d_pf_l, d_alpha_tmp, q0, C, M, kt, K_t, p0_val, is_swa);
                }
                INK_CUBLAS_CK(cublasGemmStridedBatchedEx(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    kInkHeadDim, 3 * C, K_t, &one,
                    d_pf_v, pf_dt, kInkHeadDim, (long long)K_t * kInkHeadDim,
                    d_pf_p, pf_dt, K_t, (long long)3 * C * K_t,
                    &zero, d_pf_ot, CUDA_R_32F, kInkHeadDim, (long long)3 * C * kInkHeadDim,
                    kInkKVHeads, CUBLAS_COMPUTE_32F, pf_algo));
                k_ink_pfattn_accum_tile<<<dim3(kInkHeads, C), 128, 0, st>>>(
                    d_pf_ot, d_alpha_tmp, d_pf_l, d_pf_o, d_gate_attn, d_attn_out, q0, C, M, is_last);
            }
        }
    }

    const size_t ws_b = (size_t)kInkHeads * max_batch * kInkHeadDim * 2
                      + 2 * (size_t)kInkKVHeads * kv_tile * kInkHeadDim * 2
                      + (size_t)kInkHeads * Q_CH * kv_tile * 6
                      + (size_t)kInkHeads * (max_batch + Q_CH) * kInkHeadDim * 4
                      + 2 * (size_t)kInkHeads * max_batch * 4;
    ink_trace::pfattn_ran(M, K_len, Q_CH, (double)ws_b / 1048576.0, tiled);
}

}  // namespace strata::ink
