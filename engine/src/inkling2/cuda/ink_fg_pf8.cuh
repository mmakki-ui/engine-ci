// engine/src/inkling2/cuda/ink_fg_pf8.cuh - ink/fgpf8 (unit T6b; lever UB-T6, class B; plan 19.12.2). INK_PF_FLASH_GQA=4.
// Port of upstream 9eb92bda5 (k_ink_flash_gqa_pf_sm120, FP8-KV register-prefetch tile loader) by the closure of T6a (option A, form of a
// new file): inkfg::k_ink_fg_pf_pf8 = the text of inkfg::k_ink_fg_pf_fp16acc (ink_attn.cuh, not changed) with 2 changes only:
//   (1) the FP8 tile loader of VRAM KV is the upstream prefetch pair fp8_issue / fp8_store (K of the next tile and V of this tile are read
//       into registers at the top of the tile loop, stored after the softmax);
//   (2) every FP8 conversion is the upstream form (e4m3 -> f32, x the f32 scale, round to FP16), also the generic loader (host KV rows).
// Other formats (FP16 KV cp.async, INT8, INT4 V) keep the text of k_ink_fg_pf_fp16acc. No card name here: the enable is the selector
// value 4 plus a pair fact (card x model) in the set data.
#pragma once

#include "ink_attn.cuh"

namespace strata::ink {
namespace inkfg {

template <int BN = 32>
__global__ void __launch_bounds__(128) k_ink_fg_pf_pf8(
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
#ifdef INK_FGPF8_LEGACY_LOADER   // test only (ink_fg_pf8_test.cu): force the generic loader
    const bool fast_fp8  = false;
#else
    const bool fast_fp8  = (kv.kv_fmt == 1 && kv.host_cap == 0);
#endif
    const size_t kv_slot_base = (size_t)slot0 * kv.cap_pos;
    const int ld_r0 = tid >> 4, ld_c8 = tid & 15;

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
    // upstream 9eb92bda5: FP8 E4M3 KV in VRAM: 16-byte loads of the next K tile and the current V tile go into registers at the top of the
    // tile loop and are converted after the softmax (e4m3 -> f32, x the per-cell scale, round to FP16): the same text as the generic loader.
    constexpr int NP8 = BN / 16;   // 16-byte pieces per thread and tile: 8 threads per 128-byte row, 16 rows per pass
    uint4 raw_k8[NP8], raw_v8[NP8];
    float sc_k8[NP8], sc_v8[NP8];
    auto fp8_issue = [&](uint4 (&rr)[NP8], float (&rs)[NP8], bool is_k, int kt, int n_k) {
        const int piece = tid & 7;
#pragma unroll
        for (int ps = 0; ps < NP8; ++ps) {
            const int ki = ps * 16 + (tid >> 3);
            rr[ps] = make_uint4(0u, 0u, 0u, 0u);
            rs[ps] = 0.0f;
            if (ki < n_k) {
                const int kp = kt + ki;
                const int p_idx = is_swa ? (kp % kv.cap_pos) : kp;
                const size_t hbase = (kv_slot_base + p_idx) * kInkKVHeads + kh;
                rr[ps] = __ldcs(reinterpret_cast<const uint4*>((is_k ? kv.k_f8 : kv.v_f8) + hbase * D) + piece);
                rs[ps] = __ldg((is_k ? kv.k_sc : kv.v_sc) + hbase);
            }
        }
    };
    auto fp8_store = [&](uint16_t (&s_dst)[BN][D], const uint4 (&rr)[NP8], const float (&rs)[NP8]) {
        const int piece = tid & 7;
#pragma unroll
        for (int ps = 0; ps < NP8; ++ps) {
            const int ki = ps * 16 + (tid >> 3);
            const float sc = rs[ps];
            const uint32_t u[4] = {rr[ps].x, rr[ps].y, rr[ps].z, rr[ps].w};
            uint32_t w[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f0 = e4m3x2_to_f32x2((uint16_t)(u[i] & 0xFFFFu));
                const float2 f1 = e4m3x2_to_f32x2((uint16_t)(u[i] >> 16));
                w[2 * i] = pack_fp16x2_rn(f0.x * sc, f0.y * sc);
                w[2 * i + 1] = pack_fp16x2_rn(f1.x * sc, f1.y * sc);
            }
            *reinterpret_cast<uint4*>(&s_dst[ki][swiz(ki, 2 * piece)]) = make_uint4(w[0], w[1], w[2], w[3]);
            *reinterpret_cast<uint4*>(&s_dst[ki][swiz(ki, 2 * piece + 1)]) = make_uint4(w[4], w[5], w[6], w[7]);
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
                    const float sc = (is_k ? (use_host ? kv.h_k_sc : kv.k_sc) : (use_host ? kv.h_v_sc : kv.v_sc))[hbase];
                    const uint32_t u = *reinterpret_cast<const uint32_t*>(p + base);
                    const float2 f0 = e4m3x2_to_f32x2((uint16_t)(u & 0xFFFFu));
                    const float2 f1 = e4m3x2_to_f32x2((uint16_t)(u >> 16));
                    dptr[0] = pack_fp16x2_rn(f0.x * sc, f0.y * sc);
                    dptr[1] = pack_fp16x2_rn(f1.x * sc, f1.y * sc);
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
        else if (fast_fp8) { fp8_issue(raw_k8, sc_k8, true, k_beg, n_k0); fp8_store(s_k, raw_k8, sc_k8); }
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
        else if (fast_fp8) {
            fp8_issue(raw_v8, sc_v8, false, kt, n_k);
            if (kt + BN < k_end) fp8_issue(raw_k8, sc_k8, true, kt + BN, min(BN, k_end - (kt + BN)));
        }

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
        else if (fast_fp8) fp8_store(s_v, raw_v8, sc_v8);
        else               load_kv_tile_gen(s_v, false, kt, n_k);
        __syncthreads();
        if (kt + BN < k_end) {
            const int n_kn = min(BN, k_end - (kt + BN));
            if (fast_fp16)     load_kv_tile_async(s_k, kv.k_f16, kt + BN, n_kn);
            else if (fast_fp8) fp8_store(s_k, raw_k8, sc_k8);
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

}  // namespace inkfg (ink/fgpf8)
}  // namespace strata::ink
