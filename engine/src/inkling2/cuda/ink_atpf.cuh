// engine/src/inkling2/cuda/ink_atpf.cuh - ink/atpf (lever ATPF, class A; unit attn, wf28b/attn/DESIGN.md). Made by patch_ink_ATPF.py.
// k_ink_flash_gqa_splitk_atpf<MINB>: a copy of k_ink_flash_gqa_splitk (ink_attn.cuh, this tree's text) with two changes only: the
// head line (name, template min-blocks MINB) and the key loop (FP16 keys on the card: the next key's raw words in flight; the same
// keys, order, addresses and text; other blocks: the parent loop text). ink_atpf_launch: the copy pick and the launch.
#pragma once

#include "ink_attn.cuh"
#include "../ink_trace.h"
#include <algorithm>
#include <mutex>
#include <unordered_map>

namespace strata::ink {

// ==== ink/atpf: copy of k_ink_flash_gqa_splitk (this tree's text); only the head line and the key loop change
template <int MINB>
__global__ void __launch_bounds__(128, MINB) k_ink_flash_gqa_splitk_atpf(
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

    // ==== ink/atpf: the fast loop (FP16 keys on the card). The parent loop (k_ink_flash_gqa_splitk, the else branch below) with the
    // RAW words of the next key of this warp (kp + 4) loaded before the work on key kp, and converted only at their use. The same
    // keys in the same order, the same addresses (ink_kv_load4 with use_host == false: SWA, or no host part, or s_end <= dev_cap),
    // the same FP16 conversion text and the same attend3 text. Tree keys (kp >= tp0) are loaded at use with the parent text.
    // The SWA ring index steps by +4 with one wrap: equal to kp % kv.cap_pos for kp >= 0 and kv.cap_pos >= 4 (else the parent %).
    const bool atpf_fast = kv.kv_fmt == 0 && (kv.is_swa || kv.host_cap == 0 || s_end <= kv.dev_cap);
    if (atpf_fast) {
        const int kp0 = s_beg + warp;
        const bool ring_step = kv.is_swa && kv.cap_pos >= 4 && kp0 >= 0;
        int ring = ring_step ? (kp0 % kv.cap_pos) : 0;
        const int stride = kv.host_cap > 0 ? kv.dev_cap : kv.cap_pos;   // ink_kv_load4 with use_host == false
        const __half* pk = kv.k_f16;
        const __half* pv = kv.v_f16;
        // 0 = no key (the parent's 'continue'), 1 = a committed key (raw words in k2 / v2), 2 = a tree key (loaded at use)
        auto atpf_fetch = [&](int kq, int rq, uint2& k2, uint2& v2) -> int {
            if (tree_k && kq >= tp0) return 2;
            if (!kv.is_swa && (kq < 0 || kq >= kv.cap_pos)) return 0;
            const int p_idx = kv.is_swa ? (ring_step ? rq : (kq % kv.cap_pos)) : kq;
            const int pos_l = p_idx;
            const size_t hbase = ((size_t)sl * stride + pos_l) * kInkKVHeads + kh;
            const size_t base  = hbase * kInkHeadDim + (size_t)lane * 4;
            k2 = *(const uint2*)(pk + base);
            v2 = *(const uint2*)(pv + base);
            return 1;
        };
        uint2 c_k2 = make_uint2(0u, 0u), c_v2 = make_uint2(0u, 0u);
        int c_kind = (kp0 < s_end) ? atpf_fetch(kp0, ring, c_k2, c_v2) : 0;
        for (int kp = kp0; kp < s_end; kp += 4) {
            int r_next = ring + 4;
            if (ring_step && r_next >= kv.cap_pos) r_next -= kv.cap_pos;
            uint2 n_k2 = make_uint2(0u, 0u), n_v2 = make_uint2(0u, 0u);   // no copy of the key in hand (Neon review 002, R1-B)
            const int n_kind = (kp + 4 < s_end) ? atpf_fetch(kp + 4, r_next, n_k2, n_v2) : 0;   // the next key's loads go out first
            if (c_kind != 0) {   // one attend3 call site after the if / else, as in the parent loop
                float4 kv4, vv4;
                if (c_kind == 2) {
                    const int anc_node = (int)tree_anc[m * kInkMaxTreeDepth + (kp - tp0)];
                    const size_t tbase = ((size_t)anc_node * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
                    kv4 = *(const float4*)(tree_k + tbase);
                    vv4 = *(const float4*)(tree_v + tbase);
                } else {
                    const uint2 k2 = c_k2;
                    const uint2 v2 = c_v2;
                    const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k2.x));
                    const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k2.y));
                    const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v2.x));
                    const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v2.y));
                    kv4 = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
                    vv4 = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
                }
                attend3(kv4, vv4, kp);
            }
            c_k2 = n_k2; c_v2 = n_v2; c_kind = n_kind; ring = r_next;
        }
    } else {   // ink/atpf: FP8 / INT KV or host KV keys: the parent loop text, verbatim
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
    }   // ink/atpf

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

// ==== ink/atpf: the copy pick, from the compiled kernels (the SK-M8 form, wf28/sk3/patch_ink_SKM8.py) ===============================
// Candidates: [0] the parent, [1] the copy MINB 8, [2] MINB 7, [3] MINB 6. The probe runs one time a device, with this thread's
// capture mode set to relaxed (the probe calls are not stream work; the mode is restored), and is kept in a map under a mutex.
// If a CUDA call of the probe fails, that launch takes the parent and the probe is not kept (the next launch asks again).
// At a launch of `blocks` blocks, copy i (1, then 2, then 3) runs only if local[i] <= local[0], nb[i] > 0 and
// (nb[i] >= nb[0] or blocks <= nb[i] x SMs): never more waves than the parent. Else the parent runs.
struct InkAtpfDev { int nb[4]; int regs[4]; int loc[4]; int sms; };
inline int ink_atpf_choose(const InkAtpfDev& d, long long blocks) {
    for (int i = 1; i < 4; ++i) {
        if (d.loc[i] <= d.loc[0] && d.nb[i] > 0 && (d.nb[i] >= d.nb[0] || blocks <= (long long)d.nb[i] * d.sms)) return i;
    }
    return 0;
}
inline bool ink_atpf_probe(InkAtpfDev& d) {
    const void* f[4] = {(const void*)k_ink_flash_gqa_splitk, (const void*)k_ink_flash_gqa_splitk_atpf<8>,
                        (const void*)k_ink_flash_gqa_splitk_atpf<7>, (const void*)k_ink_flash_gqa_splitk_atpf<6>};
    d.sms = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || d.sms <= 0) {
        (void)cudaGetLastError(); return false;
    }
    for (int i = 0; i < 4; ++i) {
        d.nb[i] = 0; d.regs[i] = 0; d.loc[i] = 0;
        cudaFuncAttributes a{};
        if (cudaFuncGetAttributes(&a, f[i]) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        d.regs[i] = a.numRegs; d.loc[i] = (int)a.localSizeBytes;
        int n = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, f[i], 128, 0) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        d.nb[i] = n;
    }
    return true;
}
inline const InkAtpfDev* ink_atpf_dev() {
    static std::mutex mu;
    static std::unordered_map<int, InkAtpfDev> by_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
    std::lock_guard<std::mutex> lk(mu);
    const auto it = by_dev.find(dev);
    if (it != by_dev.end()) return &it->second;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;   // the probe calls are allowed during a capture of this thread
    if (cudaThreadExchangeStreamCaptureMode(&mode) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
    InkAtpfDev d{};
    const bool ok = ink_atpf_probe(d);
    cudaStreamCaptureMode back = mode;
    (void)cudaThreadExchangeStreamCaptureMode(&back);   // restore the mode of this thread
    if (!ok) return nullptr;
    const auto ins = by_dev.emplace(dev, d).first;
    const int p = ink_atpf_choose(d, 512);   // 512 = 8 KV heads x 8 splits x 8 tree rows (INK_DF2_MCAP 8, ink_trace.h:1035)
    ink_trace::atpf_ran(dev, p == 1 ? 8 : (p == 2 ? 7 : (p == 3 ? 6 : 0)), d.nb, d.regs, d.loc, d.sms);
    return &ins->second;
}
// The launch with the parent's grid, block, stream and arguments. true = a copy ran; false = the caller runs the parent launch.
inline bool ink_atpf_launch(dim3 gsp, cudaStream_t st,
                            const float* q, const float* rel_table, const float* sinks, InkKvVisitDesc kv,
                            const int32_t* slots, int slot0, const int32_t* q_pos,
                            const float* tree_k, const float* tree_v, const uint8_t* tree_anc, const uint8_t* tree_dep, int tree_p0,
                            float* part_m, float* part_l, float* part_o, int M, int n_splits) {
    const InkAtpfDev* d = ink_atpf_dev();
    if (d == nullptr) return false;
    const int p = ink_atpf_choose(*d, (long long)gsp.x * gsp.y * gsp.z);
    if (p == 1) {
        k_ink_flash_gqa_splitk_atpf<8><<<gsp, 128, 0, st>>>(q, rel_table, sinks, kv, slots, slot0, q_pos, tree_k, tree_v, tree_anc, tree_dep,
                                                            tree_p0, part_m, part_l, part_o, M, n_splits);
        return true;
    }
    if (p == 2) {
        k_ink_flash_gqa_splitk_atpf<7><<<gsp, 128, 0, st>>>(q, rel_table, sinks, kv, slots, slot0, q_pos, tree_k, tree_v, tree_anc, tree_dep,
                                                            tree_p0, part_m, part_l, part_o, M, n_splits);
        return true;
    }
    if (p == 3) {
        k_ink_flash_gqa_splitk_atpf<6><<<gsp, 128, 0, st>>>(q, rel_table, sinks, kv, slots, slot0, q_pos, tree_k, tree_v, tree_anc, tree_dep,
                                                            tree_p0, part_m, part_l, part_o, M, n_splits);
        return true;
    }
    return false;
}

}  // namespace strata::ink
