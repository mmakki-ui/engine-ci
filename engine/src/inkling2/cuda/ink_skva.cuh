// engine/src/inkling2/cuda/ink_skva.cuh - bit-identical shared-KV split-K verify attention (lever SKVA, class A)
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Ported from upstream Strata 0.1.71 commit 8db8753d5585 (engine/src/inkling2/cuda/ink_attn_shared.cuh:1-335).
// SKVA v4 (v16 rebase): the hook sits in the TCATTN fallback; on set v16 it serves the KVC1 K8V8 global visits (kv_fmt 2).
// SKVA v5 (HEAD7): the hook sits after attsh and before r1v / flatv; launch() refuses kv_fmt 1 and 3; the self-check adds FP16 with a host tail.
// A global-visit verify step reads each committed KV cell once for a group of RG tree rows instead of M times
// while keeping the exact per-row split bounds, virtual-warp key order, and FP32 FMA rounding of k_ink_flash_gqa_splitk.
// Capture-safe: selfcheck() runs from InkCudaRunner::init() outside CUDA graph capture and guards cudaStreamIsCapturing()
// so a refusal falls back cleanly to k_ink_flash_gqa_splitk with zero capture invalidation (no CUDA error 901).
// Zero __device__ globals (no SASS symbol shift).
#pragma once

#include "ink_attn.cuh"
#include "../ink_trace.h"
#include <atomic>
#include <cstdio>
#include <cstring>
#include <vector>

namespace strata::ink {
namespace ink_skva {

// RG rows share every committed KV load inside a 128-thread (4-warp) block.
// sm_89 occupancy: RG<=4 uses __launch_bounds__(128, 3) (<=168 regs, 3-4 CTAs/SM, 8,224 B SMEM);
// RG=6,8 uses __launch_bounds__(128, 2) (<=255 regs, 2 CTAs/SM, 11,296-14,368 B SMEM, 0 spill).
template <int RG>
__global__ void __launch_bounds__(128, (RG <= 4 ? 3 : 2)) k_ink_flash_gqa_splitk_shared(
    const float* __restrict__ q,          // [M, 24, 128]
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    const float* __restrict__ sinks,      // [M, 24]
    InkKvVisitDesc kv,
    int slot0,
    const int32_t* __restrict__ q_pos,    // [M]
    const float* __restrict__ tree_k,     // [M, 8, 128]
    const float* __restrict__ tree_v,     // [M, 8, 128]
    const uint8_t* __restrict__ tree_anc, // [M, kInkMaxTreeDepth]
    float* __restrict__ part_m,           // [M, 24, n_splits]
    float* __restrict__ part_l,           // [M, 24, n_splits]
    float* __restrict__ part_o,           // [M, 24, n_splits, 128]
    int M,
    int n_splits) {
    const int n_groups = (M + RG - 1) / RG;
    const int g  = blockIdx.x % n_groups;
    const int kh = (blockIdx.x / n_groups) % kInkKVHeads;
    const int sp = blockIdx.x / (n_groups * kInkKVHeads);
    const int m0 = g * RG;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float scale = 0.08838834764831845f;
    const int tree_p0 = q_pos[0];

    __shared__ float4 sq[RG][3][32];
    __shared__ float sm_m[4], sm_l[4], sm_a[4][128];

    int sb[RG], se[RG], qpr[RG];
    const float* rto[RG][3];
    int u_beg = 0x7fffffff, u_end = 0;
#pragma unroll
    for (int i = 0; i < RG; ++i) {
        const int m = m0 + i;
        if (m < M) {
            const int qp = q_pos[m];
            const int k_end = qp + 1;
            const int per_sp = (k_end + n_splits - 1) / n_splits;
            sb[i] = sp * per_sp;
            se[i] = min(k_end, sb[i] + per_sp);
            qpr[i] = qp;
            if (sb[i] < u_beg) u_beg = sb[i];
            if (se[i] > u_end) u_end = se[i];
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const int h = kh * 3 + r;
                rto[i][r] = rel_table + ((size_t)m * kInkHeads + h) * (kInkRelExtent + 1);
            }
            if (warp < 3) {
                const int h = kh * 3 + warp;
                sq[i][warp][lane] = *reinterpret_cast<const float4*>(q + ((size_t)m * kInkHeads + h) * kInkHeadDim + lane * 4);
            }
        } else {
            sb[i] = 0x3fffffff;
            se[i] = 0;
            qpr[i] = 0;
#pragma unroll
            for (int r = 0; r < 3; ++r) rto[i][r] = nullptr;
        }
    }
    __syncthreads();

    float mw[RG][3], lw[RG][3];
    float4 a[RG][3];
#pragma unroll
    for (int i = 0; i < RG; ++i) {
        const int m = min(m0 + i, M - 1);
        const int vw = (warp + u_beg - sb[i]) & 3;
        const bool first = (sp == 0 && vw == 0);
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            mw[i][r] = first ? sinks[(size_t)m * kInkHeads + kh * 3 + r] : -1e30f;
            lw[i][r] = first ? 1.0f : 0.0f;
            a[i][r]  = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }

    for (int kp = u_beg + warp; kp < u_end; kp += 4) {
        const bool from_tree = (kp >= tree_p0);
        float4 ck, cv;
        if (!from_tree) {
            if (kp < 0 || kp >= kv.cap_pos) continue;
            ink_kv_load4(kv, slot0, kp, kh, lane, ck, cv);
        }
#pragma unroll
        for (int i = 0; i < RG; ++i) {
            if (kp < sb[i] || kp >= se[i]) continue;
            float4 k4, v4;
            if (from_tree) {
                const int m = m0 + i;
                const int anc = (int)tree_anc[(size_t)m * kInkMaxTreeDepth + (kp - tree_p0)];
                k4 = *reinterpret_cast<const float4*>(tree_k + ((size_t)anc * kInkKVHeads + kh) * kInkHeadDim + lane * 4);
                v4 = *reinterpret_cast<const float4*>(tree_v + ((size_t)anc * kInkKVHeads + kh) * kInkHeadDim + lane * 4);
            } else {
                k4 = ck;
                v4 = cv;
            }
            const int dist = min(max(qpr[i] - kp, 0), kInkRelExtent);
            float sc[3];
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const float4 q4 = sq[i][r][lane];
                float t = __fmul_rn(q4.x, k4.x);
                t = __fmaf_rn(q4.y, k4.y, t);
                t = __fmaf_rn(q4.z, k4.z, t);
                t = __fmaf_rn(q4.w, k4.w, t);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, o);
                sc[r] = __fmaf_rn(t, scale, rto[i][r][dist]);
            }
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const float mn = fmaxf(mw[i][r], sc[r]);
                const float al = __expf(mw[i][r] - mn);
                const float pv = __expf(sc[r] - mn);
                lw[i][r] = __fmaf_rn(lw[i][r], al, pv);
                a[i][r].x = __fmaf_rn(pv, v4.x, __fmul_rn(a[i][r].x, al));
                a[i][r].y = __fmaf_rn(pv, v4.y, __fmul_rn(a[i][r].y, al));
                a[i][r].z = __fmaf_rn(pv, v4.z, __fmul_rn(a[i][r].z, al));
                a[i][r].w = __fmaf_rn(pv, v4.w, __fmul_rn(a[i][r].w, al));
                mw[i][r] = mn;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < RG; ++i) {
        const int m = m0 + i;
        if (m >= M) continue;
        const int vw = (warp + u_beg - sb[i]) & 3;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (lane == 0) { sm_m[vw] = mw[i][r]; sm_l[vw] = lw[i][r]; }
            *reinterpret_cast<float4*>(&sm_a[vw][lane * 4]) = a[i][r];
            __syncthreads();
            const float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
            const float w0 = sm_l[0] > 0.f ? __expf(sm_m[0] - mg) : 0.f;
            const float w1 = sm_l[1] > 0.f ? __expf(sm_m[1] - mg) : 0.f;
            const float w2 = sm_l[2] > 0.f ? __expf(sm_m[2] - mg) : 0.f;
            const float w3 = sm_l[3] > 0.f ? __expf(sm_m[3] - mg) : 0.f;
            const size_t idx = ((size_t)m * kInkHeads + (kh * 3 + r)) * n_splits + sp;
            if (tid == 0) {
                part_m[idx] = mg;
                part_l[idx] = __fmaf_rn(sm_l[3], w3, __fmaf_rn(sm_l[2], w2, __fmaf_rn(sm_l[0], w0, __fmul_rn(sm_l[1], w1))));
            }
            part_o[idx * kInkHeadDim + tid] = __fmaf_rn(sm_a[3][tid], w3, __fmaf_rn(sm_a[2][tid], w2, __fmaf_rn(sm_a[0][tid], w0, __fmul_rn(sm_a[1][tid], w1))));
            __syncthreads();
        }
    }
}

__global__ void k_skva_selfcheck_fill(float* p, size_t n, uint32_t seed, float amp) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (size_t k = i; k < n; k += (size_t)gridDim.x * blockDim.x) {
        uint32_t x = (uint32_t)k * 747796405u + seed * 2891336453u + 1u;
        x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
        x = (x >> 22u) ^ x;
        p[k] = ((float)(x & 0xFFFFu) / 32768.0f - 1.0f) * amp;
    }
}

__global__ void k_skva_selfcheck_f16(__half* p, const float* src, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (size_t k = i; k < n; k += (size_t)gridDim.x * blockDim.x) p[k] = __float2half(src[k]);
}

__global__ void k_skva_selfcheck_i8(uint8_t* p, const float* src, size_t n) {   // v4: K8V8 int8 codes from the FP32 fill
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (size_t k = i; k < n; k += (size_t)gridDim.x * blockDim.x) p[k] = (uint8_t)(int8_t)max(-127, min(127, __float2int_rn(src[k] * 20.0f)));
}

__global__ void k_skva_selfcheck_scale(float* p, size_t n, float base) {   // v4: K8V8 per-head scales, positive and not uniform
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (size_t k = i; k < n; k += (size_t)gridDim.x * blockDim.x) p[k] = base * (1.0f + 0.125f * (float)(k % 5));
}

inline const void* kernel_ptr(int rg) {
    switch (rg) {
        case 1: return (const void*)k_ink_flash_gqa_splitk_shared<1>;
        case 2: return (const void*)k_ink_flash_gqa_splitk_shared<2>;
        case 4: return (const void*)k_ink_flash_gqa_splitk_shared<4>;
        case 6: return (const void*)k_ink_flash_gqa_splitk_shared<6>;
        case 8: return (const void*)k_ink_flash_gqa_splitk_shared<8>;
        default: return nullptr;
    }
}

inline bool launch_raw(
    cudaStream_t st, int rg, const float* q, const float* rel_table, const float* sinks, const InkKvVisitDesc& kv, int slot0,
    const int32_t* q_pos, const float* tree_k, const float* tree_v, const uint8_t* tree_anc,
    float* part_m, float* part_l, float* part_o, int M, int n_splits) {
    const int ng = (M + rg - 1) / rg;
    const dim3 gr(ng * kInkKVHeads * n_splits);
    switch (rg) {
        case 1: k_ink_flash_gqa_splitk_shared<1><<<gr, 128, 0, st>>>(q, rel_table, sinks, kv, slot0, q_pos, tree_k, tree_v, tree_anc, part_m, part_l, part_o, M, n_splits); return true;
        case 2: k_ink_flash_gqa_splitk_shared<2><<<gr, 128, 0, st>>>(q, rel_table, sinks, kv, slot0, q_pos, tree_k, tree_v, tree_anc, part_m, part_l, part_o, M, n_splits); return true;
        case 4: k_ink_flash_gqa_splitk_shared<4><<<gr, 128, 0, st>>>(q, rel_table, sinks, kv, slot0, q_pos, tree_k, tree_v, tree_anc, part_m, part_l, part_o, M, n_splits); return true;
        case 6: k_ink_flash_gqa_splitk_shared<6><<<gr, 128, 0, st>>>(q, rel_table, sinks, kv, slot0, q_pos, tree_k, tree_v, tree_anc, part_m, part_l, part_o, M, n_splits); return true;
        case 8: k_ink_flash_gqa_splitk_shared<8><<<gr, 128, 0, st>>>(q, rel_table, sinks, kv, slot0, q_pos, tree_k, tree_v, tree_anc, part_m, part_l, part_o, M, n_splits); return true;
        default: return false;
    }
}

// Startup GPU bit-identity self-check at BOTH n_sp = 8 (kInkAttnSplits) and n_sp = 32 (VSPLIT) with diverging sb[i],
// v4: for 3 KV forms: FP16 device-only, K8V8 device-only, K8V8 with a host tail (dev_cap 40 + host_cap 32 = cap_pos 72); v5: and FP16 with a host tail.
// MUST NEVER run while a CUDA stream capture is active (returns false with why="capture" without touching cudaMalloc).
inline bool selfcheck(int rg, const char*& why_out) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(0, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
        (void)cudaGetLastError();
        why_out = "capture";
        return false;
    }
    constexpr int kM = 8, kCap = 72, kTp0 = 64;
    const int sp_list[2] = {kInkAttnSplits, kInkAttnMaxSplits};
    const size_t kv_n = (size_t)kCap * kInkKVHeads * kInkHeadDim;
    const size_t np_max = (size_t)kM * kInkHeads * kInkAttnMaxSplits;
    float *fk = nullptr, *fv = nullptr, *q = nullptr, *rel = nullptr, *sinks = nullptr, *tk = nullptr, *tv = nullptr;
    float *pm[2] = {}, *pl[2] = {}, *po[2] = {};
    __half *hk = nullptr, *hv = nullptr;
    uint8_t *qk = nullptr, *qv = nullptr;   // v4: K8V8 int8 codes [kCap, 8, 128]
    float *ks = nullptr, *vs = nullptr;     // v4: K8V8 scales [kCap, 8]
    int32_t* pos = nullptr;
    uint8_t *anc = nullptr, *dep = nullptr;
    bool ok = true;
    ok = ok && cudaMalloc(&fk, kv_n * 4) == cudaSuccess && cudaMalloc(&fv, kv_n * 4) == cudaSuccess
            && cudaMalloc(&hk, kv_n * 2) == cudaSuccess && cudaMalloc(&hv, kv_n * 2) == cudaSuccess;
    ok = ok && cudaMalloc(&q, (size_t)kM * kInkHeads * kInkHeadDim * 4) == cudaSuccess
            && cudaMalloc(&rel, (size_t)kM * kInkHeads * (kInkRelExtent + 1) * 4) == cudaSuccess;
    ok = ok && cudaMalloc(&sinks, (size_t)kM * kInkHeads * 4) == cudaSuccess
            && cudaMalloc(&tk, (size_t)kM * kInkKVHeads * kInkHeadDim * 4) == cudaSuccess;
    ok = ok && cudaMalloc(&tv, (size_t)kM * kInkKVHeads * kInkHeadDim * 4) == cudaSuccess
            && cudaMalloc(&pos, kM * 4) == cudaSuccess;
    ok = ok && cudaMalloc(&anc, 32 * kInkMaxTreeDepth) == cudaSuccess && cudaMalloc(&dep, 32) == cudaSuccess;
    ok = ok && cudaMalloc(&qk, kv_n) == cudaSuccess && cudaMalloc(&qv, kv_n) == cudaSuccess
            && cudaMalloc(&ks, (size_t)kCap * kInkKVHeads * 4) == cudaSuccess && cudaMalloc(&vs, (size_t)kCap * kInkKVHeads * 4) == cudaSuccess;
    for (int i = 0; i < 2 && ok; ++i)
        ok = ok && cudaMalloc(&pm[i], np_max * 4) == cudaSuccess && cudaMalloc(&pl[i], np_max * 4) == cudaSuccess
                && cudaMalloc(&po[i], np_max * kInkHeadDim * 4) == cudaSuccess;
    if (!ok) why_out = "alloc";
    bool same = ok;
    if (ok) {
        k_skva_selfcheck_fill<<<256, 256>>>(fk, kv_n, 1, 6.0f);
        k_skva_selfcheck_fill<<<256, 256>>>(fv, kv_n, 2, 4.0f);
        k_skva_selfcheck_f16<<<256, 256>>>(hk, fk, kv_n);
        k_skva_selfcheck_f16<<<256, 256>>>(hv, fv, kv_n);
        k_skva_selfcheck_fill<<<256, 256>>>(q, (size_t)kM * kInkHeads * kInkHeadDim, 3, 6.0f);
        k_skva_selfcheck_fill<<<256, 256>>>(rel, (size_t)kM * kInkHeads * (kInkRelExtent + 1), 4, 4.0f);
        k_skva_selfcheck_fill<<<8, 256>>>(sinks, (size_t)kM * kInkHeads, 5, 8.0f);
        k_skva_selfcheck_fill<<<64, 256>>>(tk, (size_t)kM * kInkKVHeads * kInkHeadDim, 6, 4.0f);
        k_skva_selfcheck_fill<<<64, 256>>>(tv, (size_t)kM * kInkKVHeads * kInkHeadDim, 7, 4.0f);
        k_skva_selfcheck_i8<<<256, 256>>>(qk, fk, kv_n);
        k_skva_selfcheck_i8<<<256, 256>>>(qv, fv, kv_n);
        k_skva_selfcheck_scale<<<8, 256>>>(ks, (size_t)kCap * kInkKVHeads, 0.047f);
        k_skva_selfcheck_scale<<<8, 256>>>(vs, (size_t)kCap * kInkKVHeads, 0.0315f);
        int32_t hp[kM];
        uint8_t ha[32 * kInkMaxTreeDepth] = {}, hd[32] = {};
        for (int i = 0; i < kM; ++i) {
            hp[i] = kTp0 + i;
            hd[i] = (uint8_t)i;
            for (int d = 0; d <= i && d < kInkMaxTreeDepth; ++d) ha[i * kInkMaxTreeDepth + d] = (uint8_t)d;
        }
        cudaMemcpy(pos, hp, sizeof(hp), cudaMemcpyHostToDevice);
        cudaMemcpy(anc, ha, sizeof(ha), cudaMemcpyHostToDevice);
        cudaMemcpy(dep, hd, sizeof(hd), cudaMemcpyHostToDevice);
        InkKvVisitDesc kvs[4] = {};
        kvs[0].k_f16 = hk; kvs[0].v_f16 = hv; kvs[0].cap_pos = kCap; kvs[0].dev_cap = kCap; kvs[0].host_cap = 0; kvs[0].is_swa = false; kvs[0].kv_fmt = 0;
        kvs[1].k_f8 = qk; kvs[1].v_f8 = qv; kvs[1].k_sc = ks; kvs[1].v_sc = vs;   // v4: K8V8 device-only (the KVC1 v3 format)
        kvs[1].cap_pos = kCap; kvs[1].dev_cap = kCap; kvs[1].host_cap = 0; kvs[1].is_swa = false; kvs[1].kv_fmt = 2;
        constexpr int kDev = 40;   // v4: K8V8 with a host tail: rows [0, 40) on the device part, rows [40, 72) on the host part
        kvs[2].k_f8 = qk; kvs[2].v_f8 = qv; kvs[2].k_sc = ks; kvs[2].v_sc = vs;
        kvs[2].h_k_f8 = qk + (size_t)kDev * kInkKVHeads * kInkHeadDim; kvs[2].h_v_f8 = qv + (size_t)kDev * kInkKVHeads * kInkHeadDim;
        kvs[2].h_k_sc = ks + (size_t)kDev * kInkKVHeads; kvs[2].h_v_sc = vs + (size_t)kDev * kInkKVHeads;
        kvs[2].cap_pos = kCap; kvs[2].dev_cap = kDev; kvs[2].host_cap = kCap - kDev; kvs[2].is_swa = false; kvs[2].kv_fmt = 2;
        kvs[3].k_f16 = hk; kvs[3].v_f16 = hv;   // v5: FP16 with a host tail (the same split as kvs[2])
        kvs[3].h_k_f16 = hk + (size_t)kDev * kInkKVHeads * kInkHeadDim; kvs[3].h_v_f16 = hv + (size_t)kDev * kInkKVHeads * kInkHeadDim;
        kvs[3].cap_pos = kCap; kvs[3].dev_cap = kDev; kvs[3].host_cap = kCap - kDev; kvs[3].is_swa = false; kvs[3].kv_fmt = 0;
        for (int ci = 0; ci < 8 && same; ++ci) {
            const InkKvVisitDesc& kv = kvs[ci / 2];
            const int si = ci % 2;
            const int kSp = sp_list[si];
            const size_t np = (size_t)kM * kInkHeads * kSp;
            cudaMemset(pm[0], 0xFF, np * 4); cudaMemset(pl[0], 0xFF, np * 4); cudaMemset(po[0], 0xFF, np * kInkHeadDim * 4);
            cudaMemset(pm[1], 0x00, np * 4); cudaMemset(pl[1], 0x00, np * 4); cudaMemset(po[1], 0x00, np * kInkHeadDim * 4);
            k_ink_flash_gqa_splitk<<<dim3(kInkKVHeads, kSp, kM), 128>>>(q, rel, sinks, kv, nullptr, 0, pos, tk, tv, anc, dep, 0, pm[0], pl[0], po[0], kM, kSp);
            const bool launched = launch_raw(0, rg, q, rel, sinks, kv, 0, pos, tk, tv, anc, pm[1], pl[1], po[1], kM, kSp);
            if (!launched || cudaDeviceSynchronize() != cudaSuccess) { why_out = "launch"; same = false; break; }
            std::vector<float> a(np), b(np), c(np), d(np), e(np * kInkHeadDim), f(np * kInkHeadDim);
            cudaMemcpy(a.data(), pm[0], np * 4, cudaMemcpyDeviceToHost); cudaMemcpy(b.data(), pm[1], np * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(c.data(), pl[0], np * 4, cudaMemcpyDeviceToHost); cudaMemcpy(d.data(), pl[1], np * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(e.data(), po[0], np * kInkHeadDim * 4, cudaMemcpyDeviceToHost); cudaMemcpy(f.data(), po[1], np * kInkHeadDim * 4, cudaMemcpyDeviceToHost);
            same = (std::memcmp(a.data(), b.data(), np * 4) == 0 &&
                    std::memcmp(c.data(), d.data(), np * 4) == 0 &&
                    std::memcmp(e.data(), f.data(), np * kInkHeadDim * 4) == 0);
            if (!same) why_out = (ci < 2) ? "mismatch" : (ci < 4 ? "mismatch_k8v8" : (ci < 6 ? "mismatch_k8v8_host" : "mismatch_fp16_host"));
        }
    }
    (void)cudaGetLastError();
    for (void* p : {(void*)fk, (void*)fv, (void*)hk, (void*)hv, (void*)qk, (void*)qv, (void*)ks, (void*)vs, (void*)q, (void*)rel, (void*)sinks, (void*)tk, (void*)tv,
                    (void*)pos, (void*)anc, (void*)dep, (void*)pm[0], (void*)pm[1], (void*)pl[0], (void*)pl[1], (void*)po[0], (void*)po[1]})
        if (p) cudaFree(p);
    if (ok && same) why_out = "ok";
    return ok && same;
}

struct Cfg {
    int mode = 0;   // 0 = off, 1 = all global visits, 2 = host-tail global visits only
    int rg = 0;
    int regs = -1, local = -1, smem = -1;
};

inline std::atomic<bool>& cfg_ready() {
    static std::atomic<bool> ready{false};
    return ready;
}

inline const Cfg& cfg() {
    static const Cfg c = [] {
        Cfg out;
        const int mode = ink_trace::skva_mode();
        if (mode <= 0) { cfg_ready().store(true); return out; }
        const int rg = ink_trace::skva_rows();
        const void* fn = kernel_ptr(rg);
        cudaFuncAttributes a{};
        if (fn && cudaFuncGetAttributes(&a, fn) == cudaSuccess) {
            out.regs = a.numRegs;
            out.local = (int)a.localSizeBytes;
            out.smem = (int)a.sharedSizeBytes;
        } else {
            (void)cudaGetLastError();
        }
        const char* why = "unknown";
        if (!selfcheck(rg, why)) {
            ink_trace::skva_rec("REFUSE", mode, rg, 0, 0, out.regs, out.local, out.smem, why);
            cfg_ready().store(true);
            return out;
        }
        out.mode = mode;
        out.rg = rg;
        ink_trace::skva_rec("READY", mode, rg, 0, 0, out.regs, out.local, out.smem, "ok");   // v4: self-check passed at init
        cfg_ready().store(true);
        return out;
    }();
    return c;
}

// Called from InkCudaRunner::init() outside any CUDA graph capture.
inline void init_check() {
    if (ink_trace::skva_mode() <= 0) return;
    (void)cfg();
}

inline bool launch(
    cudaStream_t st, const float* q, const float* rel_table, const float* sinks, const InkKvVisitDesc& kv, int slot0,
    const int32_t* q_pos, const float* tree_k, const float* tree_v, const uint8_t* tree_anc,
    float* part_m, float* part_l, float* part_o, int M, int n_splits) {
    if (kv.is_swa || M < 2) return false;
    if (kv.kv_fmt != 0 && kv.kv_fmt != 2) {   // v5: the self-check covers FP16 (0) and K8V8 (2) only; FP8 (1) and K8V4 (3) run the parent
        static std::atomic<int> refused{0};
        const int bit = 1 << (kv.kv_fmt & 7);
        if ((refused.fetch_or(bit) & bit) == 0)
            ink_trace::skva_rec("REFUSE", ink_trace::skva_mode(), ink_trace::skva_rows(), M, n_splits, -1, -1, -1,
                                kv.kv_fmt == 1 ? "kv_fmt_1" : (kv.kv_fmt == 3 ? "kv_fmt_3" : "kv_fmt_other"));
        return false;
    }
    if (!cfg_ready().load(std::memory_order_acquire)) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
            (void)cudaGetLastError();
            static std::atomic<bool> cap_warn{false};
            if (!cap_warn.exchange(true)) {
                ink_trace::skva_rec("REFUSE", ink_trace::skva_mode(), ink_trace::skva_rows(), M, n_splits, -1, -1, -1, "capture");
            }
            return false;   // clean fallback to parent without poisoning active CUDA graph capture!
        }
    }
    const Cfg& c = cfg();
    if (c.rg <= 0 || (c.mode == 2 && kv.host_cap <= 0)) return false;
    const bool ok = launch_raw(st, c.rg, q, rel_table, sinks, kv, slot0, q_pos, tree_k, tree_v, tree_anc, part_m, part_l, part_o, M, n_splits);
    if (ok) {
        static std::atomic<bool> seen{false};
        if (!seen.exchange(true)) ink_trace::skva_rec("RUN", c.mode, c.rg, M, n_splits, c.regs, c.local, c.smem, "ok");
    }
    return ok;
}

}  // namespace ink_skva
}  // namespace strata::ink
