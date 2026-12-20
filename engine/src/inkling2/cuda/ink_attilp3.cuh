// engine/src/inkling2/cuda/ink_attilp3.cuh - ink/attilp3 (lever AT-2 ATT-ILP3, class A; unit wf29-attn, ATTN.md). Made by patch_ink_ATTILP3.py.
// k_ink_flash_gqa_splitk_ilp3: copy of k_ink_flash_gqa_splitk (ink_attn.cuh, this tree's text) with 3 bit-exact add-ons:
// (1) 3 interleaved warp sums, (2) hoisted rt[1024] for global splits with s_end - 1 <= qp - 1024, (3) 3-warp 1-barrier merge.
// No raw-word prefetch; identical __launch_bounds__(128) and float32 operation order as parent.
#pragma once

#include "ink_attn.cuh"
#include "../ink_trace.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace strata::ink {

// ==== ink/attilp3: copy of k_ink_flash_gqa_splitk (this tree's text) with the 3 bit-exact add-ons ====
__global__ void __launch_bounds__(128) k_ink_flash_gqa_splitk_ilp3(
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

    // ==== ink/attilp3 (1): 3 warp sums interleaved by shuffle level o = 16, 8, 4, 2, 1 (identical 5 FADDs/head) ====
    auto attend3_rb = [&](float4 kv4, float4 vv4, float rb0, float rb1, float rb2) {
        float s0 = qv0.x * kv4.x + qv0.y * kv4.y + qv0.z * kv4.z + qv0.w * kv4.w;
        float s1 = qv1.x * kv4.x + qv1.y * kv4.y + qv1.z * kv4.z + qv1.w * kv4.w;
        float s2 = qv2.x * kv4.x + qv2.y * kv4.y + qv2.z * kv4.z + qv2.w * kv4.w;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, o);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, o);
            s2 += __shfl_xor_sync(0xFFFFFFFFu, s2, o);
        }
        float d0 = s0 * scale + rb0;
        float d1 = s1 * scale + rb1;
        float d2 = s2 * scale + rb2;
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

    // ==== ink/attilp3 (2): hoisted rt[1024] load for global splits where s_end - 1 <= qp - 1024 (no raw-word prefetch) ====
    const bool rt_const = (!kv.is_swa) && (s_beg < s_end) && ((qp - (s_end - 1)) >= kInkRelExtent);
    if (rt_const) {
        const float rb0 = rt0[kInkRelExtent];
        const float rb1 = rt1[kInkRelExtent];
        const float rb2 = rt2[kInkRelExtent];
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
            attend3_rb(kv4, vv4, rb0, rb1, rb2);
        }
    } else {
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
            const int dist = min(max(qp - kp, 0), kInkRelExtent);
            attend3_rb(kv4, vv4, rt0[dist], rt1[dist], rt2[dist]);
        }
    }

    // ==== ink/attilp3 (3): 3-head 4-warp merge in 3 parallel warps with 1 __syncthreads() in place of 6 (6,240 B) ====
    __shared__ float sm_m[3][4], sm_l[3][4], sm_a[3][4][kInkHeadDim];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (lane == 0) { sm_m[r][warp] = mw[r]; sm_l[r][warp] = lw[r]; }
        sm_a[r][warp][lane * 4 + 0] = a[r][0];
        sm_a[r][warp][lane * 4 + 1] = a[r][1];
        sm_a[r][warp][lane * 4 + 2] = a[r][2];
        sm_a[r][warp][lane * 4 + 3] = a[r][3];
    }
    __syncthreads();
    if (warp < 3) {
        const int r = warp;
        float mg = fmaxf(fmaxf(sm_m[r][0], sm_m[r][1]), fmaxf(sm_m[r][2], sm_m[r][3]));
        float w0 = sm_l[r][0] > 0.0f ? __expf(sm_m[r][0] - mg) : 0.0f;
        float w1 = sm_l[r][1] > 0.0f ? __expf(sm_m[r][1] - mg) : 0.0f;
        float w2 = sm_l[r][2] > 0.0f ? __expf(sm_m[r][2] - mg) : 0.0f;
        float w3 = sm_l[r][3] > 0.0f ? __expf(sm_m[r][3] - mg) : 0.0f;
        const float lt = sm_l[r][0] * w0 + sm_l[r][1] * w1 + sm_l[r][2] * w2 + sm_l[r][3] * w3;
        const size_t idx_sp = ((size_t)m * kInkHeads + h0 + r) * n_splits + sp;
        if (lane == 0) { part_m[idx_sp] = mg; part_l[idx_sp] = lt; }
        *(float4*)(part_o + idx_sp * kInkHeadDim + lane * 4) = make_float4(
            sm_a[r][0][lane * 4 + 0] * w0 + sm_a[r][1][lane * 4 + 0] * w1 + sm_a[r][2][lane * 4 + 0] * w2 + sm_a[r][3][lane * 4 + 0] * w3,
            sm_a[r][0][lane * 4 + 1] * w0 + sm_a[r][1][lane * 4 + 1] * w1 + sm_a[r][2][lane * 4 + 1] * w2 + sm_a[r][3][lane * 4 + 1] * w3,
            sm_a[r][0][lane * 4 + 2] * w0 + sm_a[r][1][lane * 4 + 2] * w1 + sm_a[r][2][lane * 4 + 2] * w2 + sm_a[r][3][lane * 4 + 2] * w3,
            sm_a[r][0][lane * 4 + 3] * w0 + sm_a[r][1][lane * 4 + 3] * w1 + sm_a[r][2][lane * 4 + 3] * w2 + sm_a[r][3][lane * 4 + 3] * w3);
    }
}

// ==== ink/attilp3: per-device relaxed-capture occupancy/spill guard ============================================================
struct InkAttIlp3Dev { int nb_par; int nb_new; int reg_par; int reg_new; int loc_par; int loc_new; int sms; };
inline bool ink_attilp3_allow(const InkAttIlp3Dev& d, long long blocks) {
    return d.loc_new <= d.loc_par && d.nb_new > 0 && (d.nb_new >= d.nb_par || blocks <= (long long)d.nb_new * d.sms);
}
inline bool ink_attilp3_probe(InkAttIlp3Dev& d) {
    d = InkAttIlp3Dev{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || d.sms <= 0) {
        (void)cudaGetLastError(); return false;
    }
    cudaFuncAttributes ap{}, an{};
    if (cudaFuncGetAttributes(&ap, (const void*)k_ink_flash_gqa_splitk) != cudaSuccess ||
        cudaFuncGetAttributes(&an, (const void*)k_ink_flash_gqa_splitk_ilp3) != cudaSuccess) {
        (void)cudaGetLastError(); return false;
    }
    d.reg_par = ap.numRegs; d.loc_par = (int)ap.localSizeBytes;
    d.reg_new = an.numRegs; d.loc_new = (int)an.localSizeBytes;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&d.nb_par, (const void*)k_ink_flash_gqa_splitk, 128, 0) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&d.nb_new, (const void*)k_ink_flash_gqa_splitk_ilp3, 128, 0) != cudaSuccess) {
        (void)cudaGetLastError(); return false;
    }
    return true;
}
inline const InkAttIlp3Dev* ink_attilp3_dev() {
    static std::mutex mu;
    static std::unordered_map<int, InkAttIlp3Dev> by_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
    std::lock_guard<std::mutex> lk(mu);
    const auto it = by_dev.find(dev);
    if (it != by_dev.end()) return &it->second;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    if (cudaThreadExchangeStreamCaptureMode(&mode) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
    InkAttIlp3Dev d{};
    const bool ok = ink_attilp3_probe(d);
    cudaStreamCaptureMode back = mode;
    (void)cudaThreadExchangeStreamCaptureMode(&back);
    if (!ok) return nullptr;
    const auto ins = by_dev.emplace(dev, d).first;
    const int run = ink_attilp3_allow(d, 512) ? 1 : 0;
    ink_trace::attilp3_ran(dev, run, d.nb_par, d.nb_new, d.reg_par, d.reg_new, d.loc_par, d.loc_new, d.sms);
    return &ins->second;
}
inline bool ink_attilp3_launch(dim3 gsp, cudaStream_t st,
                               const float* q, const float* rel_table, const float* sinks, InkKvVisitDesc kv,
                               const int32_t* slots, int slot0, const int32_t* q_pos,
                               const float* tree_k, const float* tree_v, const uint8_t* tree_anc, const uint8_t* tree_dep, int tree_p0,
                               float* part_m, float* part_l, float* part_o, int M, int n_splits) {
    const InkAttIlp3Dev* d = ink_attilp3_dev();
    if (d == nullptr) return false;
    if (!ink_attilp3_allow(*d, (long long)gsp.x * gsp.y * gsp.z)) return false;
    k_ink_flash_gqa_splitk_ilp3<<<gsp, 128, 0, st>>>(
        q, rel_table, sinks, kv, slots, slot0, q_pos, tree_k, tree_v, tree_anc, tree_dep,
        tree_p0, part_m, part_l, part_o, M, n_splits);
    return true;
}

}  // namespace strata::ink
