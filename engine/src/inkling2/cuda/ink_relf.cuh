// engine/src/inkling2/cuda/ink_relf.cuh - ink/relf (lever AT-1 RELF, class A; unit wf29-attn, ATTN.md). Made by patch_ink_RELF.py.
// k_ink_flash_gqa_splitk_relf: copy of k_ink_flash_gqa_splitk (ink_attn.cuh, this tree's text) with fused shared-memory rel bias
// (exact c = 0..15 fmaf chain of k_ink_rel_table) and identical __launch_bounds__(128), key loop, attend3 softmax, and merge text.
#pragma once

#include "ink_attn.cuh"
#include "../ink_trace.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace strata::ink {

// ==== ink/relf: copy of k_ink_flash_gqa_splitk (this tree's text) with fused shared-memory rel bias ====
__global__ void __launch_bounds__(128) k_ink_flash_gqa_splitk_relf(
    const float* __restrict__ q,          // [M, 24, 128]
    const float* __restrict__ r_in,       // [M, 24, 16] (ink/relf: replaces rel_table)
    const float* __restrict__ rel_proj,   // [16, 1024] F32 (col 1024 implicitly 0.0f)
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
    const int tp0 = (tree_k && tree_dep) ? (qp - (int)tree_dep[m]) : (tree_k ? q_pos[0] : tree_p0);   // ink/msf: per-row root pos
    const int k_start = kv.is_swa ? max(0, qp - kInkSwaWin + 1) : 0;
    const int k_end   = qp + 1;
    const int k_len   = max(0, k_end - k_start);
    const int per_sp  = (k_len + n_splits - 1) / n_splits;
    const int s_beg   = k_start + sp * per_sp;
    const int s_end   = min(k_end, s_beg + per_sp);

    // ==== ink/relf: Stage 0 computes only [d_lo..d_hi] into dynamic smem[] using the exact fmaf chain of k_ink_rel_table ====
    // Done BEFORE loading qv0..2 so Stage 0 registers do not overlap the key loop. Global splits with d_lo == 1024 skip rel_proj.
    extern __shared__ float smem[];
    const int d_lo  = (s_beg < s_end) ? min(max(qp - (s_end - 1), 0), kInkRelExtent) : kInkRelExtent;
    const int d_hi  = (s_beg < s_end) ? min(max(qp - s_beg, 0), kInkRelExtent) : kInkRelExtent;
    const int d_cnt = (s_beg < s_end) ? (d_hi - d_lo + 1) : 0;
    float* sr_base = smem;
    float* rt0 = smem + 3 * kInkDRel;
    float* rt1 = rt0 + d_cnt;
    float* rt2 = rt1 + d_cnt;
    if (d_cnt > 0) {
        if (d_lo < kInkRelExtent) {
            if (tid < 3 * kInkDRel) {
                const int rh = tid >> 4;
                const int rc = tid & 15;
                sr_base[tid] = r_in[((size_t)m * kInkHeads + h0 + rh) * kInkDRel + rc];
            }
            __syncthreads();
            const int d_lim = min(d_hi, kInkRelExtent - 1);
            const int n_comp = d_lim - d_lo + 1;
            for (int i = tid; i < n_comp; i += 128) {
                const int d = d_lo + i;
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
#pragma unroll
                for (int c = 0; c < kInkDRel; ++c) {
                    const float pval = rel_proj[(size_t)c * kInkRelExtent + d];
                    acc0 = fmaf(sr_base[0 * kInkDRel + c], pval, acc0);
                    acc1 = fmaf(sr_base[1 * kInkDRel + c], pval, acc1);
                    acc2 = fmaf(sr_base[2 * kInkDRel + c], pval, acc2);
                }
                rt0[i] = acc0;
                rt1[i] = acc1;
                rt2[i] = acc2;
            }
        }
        if (d_hi == kInkRelExtent && tid == 0) {
            rt0[kInkRelExtent - d_lo] = 0.0f;
            rt1[kInkRelExtent - d_lo] = 0.0f;
            rt2[kInkRelExtent - d_lo] = 0.0f;
        }
        __syncthreads();
    }

    const float4 qv0 = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 0) * kInkHeadDim + lane * 4);
    const float4 qv1 = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 1) * kInkHeadDim + lane * 4);
    const float4 qv2 = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 2) * kInkHeadDim + lane * 4);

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
        const int dist = min(max(qp - k_pos, 0), kInkRelExtent) - d_lo;   // ink/relf: index into rt{0,1,2}[0..d_cnt-1]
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
    __syncthreads();   // ink/relf: all warps done reading rt0..2 from smem[] before Phase 2 aliases smem[]
    float* sm_m = smem;
    float* sm_l = smem + 4;
    float (*sm_a)[kInkHeadDim] = reinterpret_cast<float (*)[kInkHeadDim]>(smem + 8);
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

// ==== ink/relf: dynamic SMEM sizing + per-device relaxed-capture occupancy/spill guard =========================================
inline size_t ink_relf_smem_bytes(bool is_swa, int n_splits) {
    const int sp = (n_splits > 0) ? n_splits : kInkAttnSplits;
    const int max_d = is_swa ? std::min(kInkRelExtent + 1, (kInkSwaWin + sp - 1) / sp) : (kInkRelExtent + 1);
    const size_t rel_b = (size_t)(3 * kInkDRel + 3 * max_d) * sizeof(float);
    const size_t merge_b = (size_t)(4 + 4 + 4 * kInkHeadDim) * sizeof(float);   // 2,080 B
    return std::max(rel_b, merge_b);
}
struct InkRelfDev { int nb_par; int nb_swa; int nb_glob; int reg_par; int reg_new; int loc_par; int loc_new; int sms; };
inline bool ink_relf_allow(const InkRelfDev& d, bool is_swa, int n_splits, long long blocks) {
    if (d.loc_new > d.loc_par) return false;
    const int nb = (is_swa && n_splits >= kInkAttnSplits) ? d.nb_swa : d.nb_glob;
    return nb > 0 && (nb >= d.nb_par || blocks <= (long long)nb * d.sms);
}
inline bool ink_relf_probe(InkRelfDev& d) {
    d = InkRelfDev{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || d.sms <= 0) {
        (void)cudaGetLastError(); return false;
    }
    cudaFuncAttributes ap{}, an{};
    if (cudaFuncGetAttributes(&ap, (const void*)k_ink_flash_gqa_splitk) != cudaSuccess ||
        cudaFuncGetAttributes(&an, (const void*)k_ink_flash_gqa_splitk_relf) != cudaSuccess) {
        (void)cudaGetLastError(); return false;
    }
    d.reg_par = ap.numRegs; d.loc_par = (int)ap.localSizeBytes;
    d.reg_new = an.numRegs; d.loc_new = (int)an.localSizeBytes;
    const size_t sm_swa = ink_relf_smem_bytes(true, kInkAttnSplits);
    const size_t sm_glob = ink_relf_smem_bytes(false, kInkAttnSplits);
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&d.nb_par, (const void*)k_ink_flash_gqa_splitk, 128, 0) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&d.nb_swa, (const void*)k_ink_flash_gqa_splitk_relf, 128, sm_swa) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&d.nb_glob, (const void*)k_ink_flash_gqa_splitk_relf, 128, sm_glob) != cudaSuccess) {
        (void)cudaGetLastError(); return false;
    }
    return true;
}
inline const InkRelfDev* ink_relf_dev() {
    static std::mutex mu;
    static std::unordered_map<int, InkRelfDev> by_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
    std::lock_guard<std::mutex> lk(mu);
    const auto it = by_dev.find(dev);
    if (it != by_dev.end()) return &it->second;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    if (cudaThreadExchangeStreamCaptureMode(&mode) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
    InkRelfDev d{};
    const bool ok = ink_relf_probe(d);
    cudaStreamCaptureMode back = mode;
    (void)cudaThreadExchangeStreamCaptureMode(&back);
    if (!ok) return nullptr;
    const auto ins = by_dev.emplace(dev, d).first;
    const int r_swa = ink_relf_allow(d, true, kInkAttnSplits, 512) ? 1 : 0;
    const int r_glob = ink_relf_allow(d, false, kInkAttnSplits, 512) ? 1 : 0;
    ink_trace::relf_ran(dev, r_swa, r_glob, d.nb_par, d.nb_swa, d.nb_glob, d.reg_par, d.reg_new, d.loc_par, d.loc_new, d.sms);
    return &ins->second;
}
inline bool ink_relf_launch(dim3 gsp, cudaStream_t st,
                            const float* q, const float* r_in, const float* rel_proj, const float* sinks, InkKvVisitDesc kv,
                            const int32_t* slots, int slot0, const int32_t* q_pos,
                            const float* tree_k, const float* tree_v, const uint8_t* tree_anc, const uint8_t* tree_dep, int tree_p0,
                            float* part_m, float* part_l, float* part_o, int M, int n_splits) {
    if (r_in == nullptr || rel_proj == nullptr) return false;
    const InkRelfDev* d = ink_relf_dev();
    if (d == nullptr) return false;
    const long long blocks = (long long)gsp.x * gsp.y * gsp.z;
    if (!ink_relf_allow(*d, kv.is_swa, n_splits, blocks)) return false;
    const size_t smem_b = ink_relf_smem_bytes(kv.is_swa, n_splits);
    k_ink_flash_gqa_splitk_relf<<<gsp, 128, smem_b, st>>>(
        q, r_in, rel_proj, sinks, kv, slots, slot0, q_pos, tree_k, tree_v, tree_anc, tree_dep,
        tree_p0, part_m, part_l, part_o, M, n_splits);
    return true;
}

}  // namespace strata::ink
