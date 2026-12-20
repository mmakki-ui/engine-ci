// engine/src/inkling2/cuda/ink_hybrid.cuh - Strata Hyper-Inference Hybrid Engine for 8/12/16 GB GPUs
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Zero quality loss, zero per-layer host sync during decode, and 5,000-10,000+ ppts prefill even when experts spill:
//   1. CUDA-Graph Mapped-Memory Doorbell + Multi-Thread AVX2/FMA CPU Expert Pool (for M=1 decode on cold host experts):
//      GPU runs resident VRAM experts (tier==0) IN PARALLEL with CPU evaluating cold host experts (tier==2) in DDR5
//      (80-120 GB/s), transferring only 9 KB activations over PCIe (zero cudaStreamSynchronize inside the decode graph!).
//   2. Decayed-Frequency Dynamic VRAM Promotion Ring (decay=0.97/tok):
//      Tracks per-expert hit frequency on device; promotes hottest cold experts over a side cudaStream_t into a dynamic
//      VRAM ring and flips their InkExpertDev tier 2 -> 0 seamlessly!
//   3. Chunked Double-Buffered Async DMA Prefill Expert Streamer (for M >= 16 when host experts exist):
//      Never runs CPU or PCIe zero-copy during prefill! Overlaps bulk H2D DMA of a layer's spilled experts into two
//      ping-pong VRAM staging buffers with Blackwell sm_120a FP4 / INT8 Tensor Core GEMMs!
#pragma once

#include "ink_cuda.cuh"
#include "ink_moe_cuda.cuh"
#include "../ink_cold_store.hpp"
#include "../ink_host_avx2.h"
#include "../ink_trace.h"   // ink/h1 (S2t): the host-tier counters (H1Acc) of T10
#include "../ink_rep_probe.h"   // WP6REP: the repeat probe (INK_REPTRACE=1 only)
#include "../ink_one_rows.hpp"
#include "../../one/core/one_place.hpp"
#include "../ink_one_stage.h"   // one/wp4b: the one stage engine (T1STAGE card buffers, the arena with STRATA_ONE_HUGE)
#include "../ink_flow.hpp"   // U9: the visit of the staged chunks is driver B of the core (the slot form BUFFERS)
#include "../../one/core/one_stage_ring.hpp"   // one/wp4e: the stage plan of the core (sizes and slot rules as data)
#include "../../one/core/one_lane_pool.hpp"   // U-B3a-2 (R09): the worker pool is class Pool of the core
#include "../../one/opt/one_graph_host.hpp"   // one/a3 (AOT2): host nodes in a CUDA graph; STRATA_ONE_GRAPH_HOST unset = the parent path
#include "../../one/trace/one_trace_lane.hpp"   // the lane record (LC) of the ONE trace (lane_run_note)
#include "../ink_one_huge.h"   // one/wp4: the huge-page rule (STRATA_ONE_HUGE; unset = no effect)
#include "strata/core/moe_wave_plan.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cstdlib>
#include <sys/mman.h>
#endif

#if defined(__ARM_NEON) && !defined(__CUDACC__)
#include <arm_neon.h>
#define INK_HOST_NEON 1
#endif

namespace strata::ink {

inline uint64_t ink_ram_available_bytes() noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    return GlobalMemoryStatusEx(&ms) ? (uint64_t)ms.ullAvailPhys : 0ull;
#else
    uint64_t avail = 0, mfree = 0, mbuf = 0, mcache = 0;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long kb = 0;
        while (std::fgets(line, sizeof(line), f)) {
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) avail = kb * 1024ull;
            else if (std::sscanf(line, "MemFree: %llu kB", &kb) == 1) mfree = kb * 1024ull;
            else if (std::sscanf(line, "Buffers: %llu kB", &kb) == 1) mbuf = kb * 1024ull;
            else if (std::sscanf(line, "Cached: %llu kB", &kb) == 1) mcache = kb * 1024ull;
        }
        std::fclose(f);
    }
    if (avail == 0) avail = mfree + mbuf + mcache;
    if (FILE* fm = std::fopen("/sys/fs/cgroup/memory.max", "r")) {
        char buf[64] = {};
        if (std::fgets(buf, sizeof(buf), fm) && buf[0] >= '0' && buf[0] <= '9') {
            const uint64_t lim = std::strtoull(buf, nullptr, 10);
            uint64_t cur = 0, inact = 0;
            if (FILE* fc = std::fopen("/sys/fs/cgroup/memory.current", "r")) {
                if (std::fscanf(fc, "%llu", (unsigned long long*)&cur) != 1) cur = 0;   // S2t build-clean fix (not trace code)
                std::fclose(fc);
            }
            if (FILE* fs = std::fopen("/sys/fs/cgroup/memory.stat", "r")) {
                char line[256];
                unsigned long long v = 0;
                while (std::fgets(line, sizeof(line), fs))
                    if (std::sscanf(line, "inactive_file %llu", &v) == 1) { inact = v; break; }
                std::fclose(fs);
            }
            const uint64_t used = cur > inact ? (cur - inact) : 0;
            const uint64_t cg_av = lim > used ? (lim - used) : 0;
            if (lim > 0 && (avail == 0 || cg_av < avail)) avail = cg_av;
        }
        std::fclose(fm);
    }
    return avail;
#endif
}

inline int ink_logical_cpus() noexcept {
#ifdef _WIN32
    const DWORD n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (n > 0) return (int)n;
#endif
    return std::max(1, (int)std::thread::hardware_concurrency());
}

// ============================================================================
// 1. Fast Host-Side Expert Evaluator (SF4, MX8, S1.5..S8_K) — Bit-Exact to GPU!
// ============================================================================
struct InkHostExpertMeta {
    const uint8_t* body = nullptr;  // pinned host RAM body pointer (nullptr when cold_ssd == true)
    uint32_t body_bytes = 0;
    uint32_t dn_off     = 0;
    uint8_t  gu_code    = 0;
    uint8_t  dn_code    = 0;
    bool     cold_ssd   = false;    // true in GPU+SSD Only mode: streamed via InkColdStore pinned DMA ring!
};

namespace host_eval {

inline float f16_to_f32_h(uint16_t h) noexcept {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            uint32_t mm = m, ee = 127 - 14;
            while ((mm & 0x0400u) == 0) { mm <<= 1; --ee; }
            f = s | (ee << 23) | ((mm & 0x03FFu) << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

// U6 part 1 (the CPU path did not repeat): the 3 host tables below are made one time by a C++11 thread-safe static (ink/cpuk fix 1), with the lane switch on or off.
// The parent form (a static flag, no lock) was a data race: the first call came from the worker threads, and a second thread could read a table that the first had not finished.
inline const float* e4m3_lut_h() noexcept {
    struct Tbl {
        float t[256];
        Tbl() noexcept {
            for (int c = 0; c < 256; ++c) {
                const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
                float v;
                if (e == 15 && m == 7) v = 0.0f;
                else if (e == 0) v = (float)m * (1.0f / 512.0f);
                else v = (1.0f + (float)m * 0.125f) * std::ldexp(1.0f, e - 7);
                t[c] = s ? -v : v;
            }
        }
    };
    static const Tbl tbl{};
    return tbl.t;
}

inline const float* ue8m0_lut_h() noexcept {
    struct Tbl {
        float t[256];
        Tbl() noexcept {
            for (int e = 0; e < 256; ++e) {
                if (e == 255) t[e] = 0.0f;
                else if (e == 0) t[e] = 5.877471754111438e-39f;
                else {
                    uint32_t u = (uint32_t)e << 23;
                    std::memcpy(&t[e], &u, 4);
                }
            }
        }
    };
    static const Tbl tbl{};
    return tbl.t;
}

inline float dot_sf4_row_h(const uint8_t* p, const uint8_t* sc, float w_outer, const float* x, int cols) noexcept {
    const float* e4 = e4m3_lut_h();
    if (host_avx2::available()) {
        return host_avx2::dot_sf4_row(p, sc, w_outer, x, cols, e4);
    }
    const int nb = cols >> 4;
#if defined(INK_HOST_NEON)
    static const int8_t kLut2x[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const int8x16_t lut2x = vld1q_s8(kLut2x);
    const uint8x8_t m0f   = vdup_n_u8(0x0F);
    float32x4_t vsum = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; ++b) {
        const uint8x8_t raw = vld1_u8(p + b * 8);
        const uint8x8_t lo  = vand_u8(raw, m0f);
        const uint8x8_t hi  = vshr_n_u8(raw, 4);
        const uint8x8x2_t zp = vzip_u8(lo, hi);
        const uint8x16_t nib = vcombine_u8(zp.val[0], zp.val[1]);
        const int8x16_t w8 = vqtbl1q_s8(lut2x, nib);
        const int16x8_t w16_0 = vmovl_s8(vget_low_s8(w8));
        const int16x8_t w16_1 = vmovl_s8(vget_high_s8(w8));
        const float* xb = x + b * 16;
        float32x4_t acc = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16_0))),  vld1q_f32(xb + 0));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16_0))), vld1q_f32(xb + 4));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16_1))),  vld1q_f32(xb + 8));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16_1))), vld1q_f32(xb + 12));
        vsum = vfmaq_n_f32(vsum, acc, 0.5f * e4[sc[b]]);
    }
    return vaddvq_f32(vsum) * w_outer;
#else
    static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* pb = p + b * 8;
        const float* xb = x + b * 16;
        float bs = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const uint8_t byte = pb[i];
            bs += kE2M1[byte & 0xFu] * xb[2 * i] + kE2M1[byte >> 4] * xb[2 * i + 1];
        }
        sum += bs * e4[sc[b]];
    }
    return sum * w_outer;
#endif
}

inline float dot_mx8_row_h(const uint8_t* w, const uint8_t* sc, const float* x, int cols) noexcept {
    const float* e4 = e4m3_lut_h();
    const float* u8 = ue8m0_lut_h();
    if (host_avx2::available()) {
        return host_avx2::dot_mx8_row(w, sc, x, cols, e4, u8);
    }
    const int nb = cols >> 5;
#if defined(INK_HOST_NEON)
    float32x4_t vsum = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* wb = w + b * 32;
        const float* xb = x + b * 32;
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int k = 0; k < 32; k += 4) {
            const float tmp[4] = {e4[wb[k + 0]], e4[wb[k + 1]], e4[wb[k + 2]], e4[wb[k + 3]]};
            acc = vfmaq_f32(acc, vld1q_f32(tmp), vld1q_f32(xb + k));
        }
        vsum = vfmaq_n_f32(vsum, acc, u8[sc[b]]);
    }
    return vaddvq_f32(vsum);
#else
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* wb = w + b * 32;
        const float* xb = x + b * 32;
        float bs = 0.0f;
        for (int i = 0; i < 32; ++i) bs += e4[wb[i]] * xb[i];
        sum += bs * u8[sc[b]];
    }
    return sum;
#endif
}

inline void quant_q8_1_h(const float* x, InkQ8_1_G64* out, int cols) noexcept {
    const int ng = cols >> 6;
    for (int g = 0; g < ng; ++g) {
        const float* xg = x + g * 64;
        float am = 0.0f;
        for (int i = 0; i < 64; ++i) am = std::max(am, std::fabs(xg[i]));
        const float d = am * (1.0f / 127.0f);
        const float inv = d > 0.0f ? (127.0f / am) : 0.0f;
        int s = 0;
        for (int i = 0; i < 64; ++i) {
            int q = std::max(-127, std::min(127, (int)std::lrintf(xg[i] * inv)));
            out[g].qs[i] = (int8_t)q;
            s += q;
        }
        out[g].d = d;
        out[g].s = d * (float)s;
    }
}

inline const int8_t (*s15_trit_lut_h() noexcept)[5] {
    struct Tbl {
        int8_t lut[256][5];
        Tbl() noexcept {
            for (int b = 0; b < 256; ++b) {
                int v = b;
                for (int k = 0; k < 5; ++k) {
                    lut[b][k] = (int8_t)((v % 3) - 1);
                    v /= 3;
                }
            }
        }
    };
    static const Tbl tbl{};
    return tbl.lut;
}

inline void s15_unpack64_h(const uint8_t* pl, int g, int8_t out[64]) noexcept {
    const auto* lut = s15_trit_lut_h();
    const int base = g * 64;
    int i = 0;
    int byte_idx = base / 5;
    int rem = base % 5;
    if (rem != 0) {
        const int8_t* t = lut[pl[byte_idx++]];
        for (int k = rem; k < 5 && i < 64; ++k) out[i++] = t[k];
    }
    while (i + 5 <= 64) {
        const int8_t* t = lut[pl[byte_idx++]];
        out[i + 0] = t[0]; out[i + 1] = t[1]; out[i + 2] = t[2]; out[i + 3] = t[3]; out[i + 4] = t[4];
        i += 5;
    }
    if (i < 64) {
        const int8_t* t = lut[pl[byte_idx]];
        for (int k = 0; i < 64; ++k) out[i++] = t[k];
    }
}

inline float dot_sk_sub64_h(const uint8_t* pl, int fmt, int g, const InkQ8_1_G64& xb, float eff) noexcept {
    if (host_avx2::available()) {
        return host_avx2::dot_sk_sub64(pl, fmt, g, xb.qs, xb.d, xb.s, eff, s15_trit_lut_h());
    }
    const int8_t* qs = xb.qs;
    int32_t isum = 0;
#if defined(INK_HOST_NEON)
    auto neon_dot_s8_64 = [&](const int8_t* w8) -> int32_t {
        int32x4_t acc = vdupq_n_s32(0);
        for (int i = 0; i < 64; i += 16) {
            const int8x16_t a = vld1q_s8(w8 + i);
            const int8x16_t b = vld1q_s8(qs + i);
            const int16x8_t p0 = vmull_s8(vget_low_s8(a),  vget_low_s8(b));
            const int16x8_t p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));
            acc = vpadalq_s16(acc, p0);
            acc = vpadalq_s16(acc, p1);
        }
        return vaddvq_s32(acc);
    };
    if (fmt == FMT_S8_K) {
        isum = neon_dot_s8_64(reinterpret_cast<const int8_t*>(pl + g * 64));
        return eff * xb.d * (float)isum;
    } else if (fmt == FMT_S4_K) {
        alignas(16) int8_t u[64];
        const uint8_t* p = pl + g * 32;
        const uint8x16_t m0f = vdupq_n_u8(0x0F);
        for (int k = 0; k < 2; ++k) {
            const uint8x16_t raw = vld1q_u8(p + k * 16);
            const uint8x16_t lo  = vandq_u8(raw, m0f);
            const uint8x16_t hi  = vshrq_n_u8(raw, 4);
            const uint8x16x2_t zp = vzipq_u8(lo, hi);
            vst1q_s8(u + k * 32 +  0, vreinterpretq_s8_u8(zp.val[0]));
            vst1q_s8(u + k * 32 + 16, vreinterpretq_s8_u8(zp.val[1]));
        }
        isum = neon_dot_s8_64(u);
        return eff * (xb.d * (float)isum - 7.5f * xb.s);
    }
#endif
    if (fmt == FMT_S2_K) {
        const uint8_t* p = pl + g * 16;
        for (int i = 0; i < 16; ++i) {
            const uint8_t b = p[i];
            isum += (int32_t)(b & 3u) * qs[4 * i + 0] + (int32_t)((b >> 2) & 3u) * qs[4 * i + 1]
                  + (int32_t)((b >> 4) & 3u) * qs[4 * i + 2] + (int32_t)(b >> 6) * qs[4 * i + 3];
        }
        return eff * (xb.d * (float)isum - 1.5f * xb.s);
    } else if (fmt == FMT_S3_K) {
        const uint8_t* p = pl + g * 16;
        const uint8_t* hp = pl + 64 + g * 8;
        for (int i = 0; i < 8; ++i) {
            const uint8_t b0 = p[2 * i], b1 = p[2 * i + 1], h = hp[i];
            isum += (int32_t)((b0 & 3u) | ((h & 1u) << 2)) * qs[8 * i + 0]
                  + (int32_t)(((b0 >> 2) & 3u) | (((h >> 1) & 1u) << 2)) * qs[8 * i + 1]
                  + (int32_t)(((b0 >> 4) & 3u) | (((h >> 2) & 1u) << 2)) * qs[8 * i + 2]
                  + (int32_t)((b0 >> 6) | (((h >> 3) & 1u) << 2)) * qs[8 * i + 3]
                  + (int32_t)((b1 & 3u) | (((h >> 4) & 1u) << 2)) * qs[8 * i + 4]
                  + (int32_t)(((b1 >> 2) & 3u) | (((h >> 5) & 1u) << 2)) * qs[8 * i + 5]
                  + (int32_t)(((b1 >> 4) & 3u) | (((h >> 6) & 1u) << 2)) * qs[8 * i + 6]
                  + (int32_t)((b1 >> 6) | (((h >> 7) & 1u) << 2)) * qs[8 * i + 7];
        }
        return eff * (xb.d * (float)isum - 3.5f * xb.s);
    } else if (fmt == FMT_S4_K) {
        const uint8_t* p = pl + g * 32;
        for (int i = 0; i < 32; ++i) {
            const uint8_t b = p[i];
            isum += (int32_t)(b & 0xFu) * qs[2 * i] + (int32_t)(b >> 4) * qs[2 * i + 1];
        }
        return eff * (xb.d * (float)isum - 7.5f * xb.s);
    } else if (fmt == FMT_S5_K) {
        const uint8_t* p = pl + g * 32;
        const uint8_t* hp = pl + 128 + g * 8;
        for (int i = 0; i < 8; ++i) {
            const uint8_t h = hp[i];
            for (int k = 0; k < 4; ++k) {
                const uint8_t b = p[4 * i + k];
                isum += (int32_t)((b & 0xFu) | (((h >> (2 * k)) & 1u) << 4)) * qs[8 * i + 2 * k]
                      + (int32_t)((b >> 4) | (((h >> (2 * k + 1)) & 1u) << 4)) * qs[8 * i + 2 * k + 1];
            }
        }
        return eff * (xb.d * (float)isum - 15.5f * xb.s);
    } else if (fmt == FMT_S6_K) {
        const uint8_t* p = pl + g * 32;
        const uint8_t* hp = pl + 128 + g * 16;
        for (int i = 0; i < 16; ++i) {
            const uint8_t h = hp[i];
            const uint8_t b0 = p[2 * i], b1 = p[2 * i + 1];
            isum += (int32_t)((b0 & 0xFu) | ((h & 3u) << 4)) * qs[4 * i + 0]
                  + (int32_t)((b0 >> 4) | (((h >> 2) & 3u) << 4)) * qs[4 * i + 1]
                  + (int32_t)((b1 & 0xFu) | (((h >> 4) & 3u) << 4)) * qs[4 * i + 2]
                  + (int32_t)((b1 >> 4) | ((h >> 6) << 4)) * qs[4 * i + 3];
        }
        return eff * (xb.d * (float)isum - 31.5f * xb.s);
    } else if (fmt == FMT_S8_K) {
        const int8_t* p = reinterpret_cast<const int8_t*>(pl + g * 64);
        for (int i = 0; i < 64; ++i) isum += (int32_t)p[i] * qs[i];
        return eff * xb.d * (float)isum;
    } else if (fmt == FMT_S1_5) {
        alignas(16) int8_t tr[64];
        s15_unpack64_h(pl, g, tr);
#if defined(INK_HOST_NEON)
        isum = neon_dot_s8_64(tr);
#else
        for (int i = 0; i < 64; ++i) isum += (int32_t)tr[i] * (int32_t)qs[i];
#endif
        return eff * xb.d * (float)isum;
    }
    return 0.0f;
}

// Lossless SIMD host evaluator for native FMT_GGUF_RAW experts (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ3_XXS, IQ2_XXS, IQ1_M/S, etc.)
// Uses strata::quant runtime CPUID SIMD kernels (AVX-512 VNNI 4-row / AVX2 / AVX1 / NEON / Scalar) with zero SF4 quality loss!
inline void eval_gguf_raw_batch_h(
    const InkHostExpertMeta& em,
    const uint8_t* body,
    const float* const* xs,
    float* const* ys,
    int T,
    void (*wait_down)(void*), void* wait_ctx) noexcept {
    constexpr int D = kInkHidden;
    constexpr int I = kInkInter;
    constexpr int MAX_T = 16;
    InkGgufExpertHeader hdr{};
    std::memcpy(&hdr, body, sizeof(hdr));
    float act[MAX_T][I];

    auto dot_f32_h = [](const float* a, const float* b, int n) noexcept -> float {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            s0 += a[i + 0] * b[i + 0]; s1 += a[i + 1] * b[i + 1];
            s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3];
        }
        float s = (s0 + s1) + (s2 + s3);
        for (; i < n; ++i) s += a[i] * b[i];
        return s;
    };

    auto deq_gguf_row_h = [](uint32_t gtype, const uint8_t* src, float* dst, int K) noexcept {
        if (gtype == 0) {
            std::memcpy(dst, src, (size_t)K * 4u);
        } else if (gtype == 1) {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
            for (int c = 0; c < K; ++c) dst[c] = f16_to_f32_h(p[c]);
        } else if (gtype == 30) {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
            for (int c = 0; c < K; ++c) {
                uint32_t u = (uint32_t)p[c] << 16;
                std::memcpy(&dst[c], &u, 4);
            }
        } else {
            strata::quant::dequant_row(static_cast<strata::quant::Type>(gtype), src, dst, K);
        }
    };

    const auto arith = strata::quant::default_arith();

    // 1. Gate + Up + SITU(4.0, 25.0)
    {
        const auto qt = static_cast<strata::quant::Type>(hdr.gu_type);
        const auto* ti = strata::quant::type_info(qt);
        const size_t rb = strata::quant::row_bytes((int)hdr.gu_type, D);
        const auto* dk = (ti && ti->has_dot) ? strata::quant::dot_kernel(qt, arith) : nullptr;
        const auto* dk4 = (ti && ti->has_dot) ? strata::quant::dot_x4_kernel(qt, arith) : nullptr;
        const auto* ak = (dk && ti && ti->act != qt) ? strata::quant::act_kernel(ti->act, arith) : nullptr;
        const size_t act_rb = ak ? strata::quant::row_bytes((int)ti->act, D) : 0;
        const uint8_t* w_base = body + sizeof(InkGgufExpertHeader);
        if (dk && ak && act_rb > 0 && rb > 0) {
            alignas(32) uint8_t qa[MAX_T][3072];  // max Q8_K(2304) = 9 * 292 = 2628 B < 3072 B
            for (int t = 0; t < T; ++t) ak->fn(xs[t], qa[t], D);
            int j = 0;
            if (dk4) {
                for (; j + 4 <= I; j += 4) {
                    const uint8_t* wg = w_base + (size_t)j * rb;
                    const uint8_t* wu = w_base + (size_t)(I + j) * rb;
                    for (int t = 0; t < T; ++t) {
                        float g4[4], u4[4];
                        dk4->fn(D, g4, wg, rb, qa[t]);
                        dk4->fn(D, u4, wu, rb, qa[t]);
                        for (int k = 0; k < 4; ++k) {
                            const float g = g4[k] * hdr.gate_scale;
                            const float u = u4[k] * hdr.up_scale;
                            const float sig = 1.0f / (1.0f + std::exp(-g));
                            act[t][j + k] = (kInkSituBeta * std::tanh(g / kInkSituBeta) * sig) *
                                            (kInkSituLb * std::tanh(u / kInkSituLb));
                        }
                    }
                }
            }
            for (; j < I; ++j) {
                const uint8_t* wg = w_base + (size_t)j * rb;
                const uint8_t* wu = w_base + (size_t)(I + j) * rb;
                for (int t = 0; t < T; ++t) {
                    float gs = 0.0f, us = 0.0f;
                    dk->fn(D, &gs, wg, qa[t]);
                    dk->fn(D, &us, wu, qa[t]);
                    const float g = gs * hdr.gate_scale;
                    const float u = us * hdr.up_scale;
                    const float sig = 1.0f / (1.0f + std::exp(-g));
                    act[t][j] = (kInkSituBeta * std::tanh(g / kInkSituBeta) * sig) *
                                (kInkSituLb * std::tanh(u / kInkSituLb));
                }
            }
        } else {
            float wg_f[D], wu_f[D];
            for (int j = 0; j < I; ++j) {
                deq_gguf_row_h(hdr.gu_type, w_base + (size_t)j * rb, wg_f, D);
                deq_gguf_row_h(hdr.gu_type, w_base + (size_t)(I + j) * rb, wu_f, D);
                for (int t = 0; t < T; ++t) {
                    const float g = dot_f32_h(wg_f, xs[t], D) * hdr.gate_scale;
                    const float u = dot_f32_h(wu_f, xs[t], D) * hdr.up_scale;
                    const float sig = 1.0f / (1.0f + std::exp(-g));
                    act[t][j] = (kInkSituBeta * std::tanh(g / kInkSituBeta) * sig) *
                                (kInkSituLb * std::tanh(u / kInkSituLb));
                }
            }
        }
    }

    // 2. Down projection [D, I]
    if (wait_down) wait_down(wait_ctx);
    {
        const auto qt = static_cast<strata::quant::Type>(hdr.dn_type);
        const auto* ti = strata::quant::type_info(qt);
        const size_t rb = strata::quant::row_bytes((int)hdr.dn_type, I);
        const auto* dk = (ti && ti->has_dot) ? strata::quant::dot_kernel(qt, arith) : nullptr;
        const auto* dk4 = (ti && ti->has_dot) ? strata::quant::dot_x4_kernel(qt, arith) : nullptr;
        const auto* ak = (dk && ti && ti->act != qt) ? strata::quant::act_kernel(ti->act, arith) : nullptr;
        const size_t act_rb = ak ? strata::quant::row_bytes((int)ti->act, I) : 0;
        const uint8_t* w_base = body + em.dn_off;
        if (dk && ak && act_rb > 0 && rb > 0) {
            alignas(32) uint8_t qa[MAX_T][2048];  // max Q8_0(1152) = 36 * 34 = 1224 B < 2048 B
            for (int t = 0; t < T; ++t) ak->fn(act[t], qa[t], I);
            int r = 0;
            if (dk4) {
                for (; r + 4 <= D; r += 4) {
                    const uint8_t* wr = w_base + (size_t)r * rb;
                    for (int t = 0; t < T; ++t) {
                        float s4[4];
                        dk4->fn(I, s4, wr, rb, qa[t]);
                        ys[t][r + 0] = s4[0] * hdr.dn_scale;
                        ys[t][r + 1] = s4[1] * hdr.dn_scale;
                        ys[t][r + 2] = s4[2] * hdr.dn_scale;
                        ys[t][r + 3] = s4[3] * hdr.dn_scale;
                    }
                }
            }
            for (; r < D; ++r) {
                const uint8_t* wr = w_base + (size_t)r * rb;
                for (int t = 0; t < T; ++t) {
                    float s = 0.0f;
                    dk->fn(I, &s, wr, qa[t]);
                    ys[t][r] = s * hdr.dn_scale;
                }
            }
        } else {
            float wd_f[I];
            for (int r = 0; r < D; ++r) {
                deq_gguf_row_h(hdr.dn_type, w_base + (size_t)r * rb, wd_f, I);
                for (int t = 0; t < T; ++t) {
                    ys[t][r] = dot_f32_h(wd_f, act[t], I) * hdr.dn_scale;
                }
            }
        }
    }
}

inline void eval_expert_f32_h(const InkHostExpertMeta& em, const float* x, float* y_out,
                              const uint8_t* body_override = nullptr,
                              void (*wait_down)(void*) = nullptr, void* wait_ctx = nullptr) noexcept {
    constexpr int D = kInkHidden;
    constexpr int I = kInkInter;
    const uint8_t* body = body_override ? body_override : em.body;
    if (!body) {
        std::memset(y_out, 0, (size_t)D * sizeof(float));
        return;
    }
    if (em.gu_code == FMT_GGUF_RAW || em.dn_code == FMT_GGUF_RAW) {
        const float* xs[1] = {x};
        float* ys[1] = {y_out};
        eval_gguf_raw_batch_h(em, body, xs, ys, 1, wait_down, wait_ctx);
        return;
    }
    float act[I];

    // 1. Gate + Up + SITU(4.0, 25.0)
    if (em.gu_code == FMT_SF4) {
        float hdr[4];
        std::memcpy(hdr, body, 16);
        const float w_outer = hdr[0] / hdr[1];
        const uint8_t* bp = body + 16;
        const uint8_t* bs = bp + (size_t)(2 * I) * (D / 2);
        for (int j = 0; j < I; ++j) {
            const float g = dot_sf4_row_h(bp + (size_t)(2 * j) * (D / 2), bs + (size_t)(2 * j) * (D / 16), w_outer, x, D);
            const float u = dot_sf4_row_h(bp + (size_t)(2 * j + 1) * (D / 2), bs + (size_t)(2 * j + 1) * (D / 16), w_outer, x, D);
            const float sig = 1.0f / (1.0f + std::exp(-g));
            act[j] = (kInkSituBeta * std::tanh(g / kInkSituBeta) * sig) * (kInkSituLb * std::tanh(u / kInkSituLb));
        }
    } else if (em.gu_code == FMT_MX8) {
        const uint8_t* bp = body;
        const uint8_t* bs = bp + (size_t)(2 * I) * D;
        for (int j = 0; j < I; ++j) {
            const float g = dot_mx8_row_h(bp + (size_t)(2 * j) * D, bs + (size_t)(2 * j) * (D / 32), x, D);
            const float u = dot_mx8_row_h(bp + (size_t)(2 * j + 1) * D, bs + (size_t)(2 * j + 1) * (D / 32), x, D);
            const float sig = 1.0f / (1.0f + std::exp(-g));
            act[j] = (kInkSituBeta * std::tanh(g / kInkSituBeta) * sig) * (kInkSituLb * std::tanh(u / kInkSituLb));
        }
    } else {
        InkQ8_1_G64 xq[D / 64];
        quant_q8_1_h(x, xq, D);
        const int sb = ink_sb_bytes(em.gu_code);
        const size_t row_b = 9ull * sb;
        const uint8_t* gu_base = body + I * 2;
        for (int j = 0; j < I; ++j) {
            const uint8_t* gr = gu_base + (size_t)(2 * j) * row_b;
            const uint8_t* ur = gr + row_b;
            float g = 0.0f, u = 0.0f;
            for (int s = 0; s < 9; ++s) {
                const uint8_t* bg = gr + s * sb;
                const uint8_t* bu = ur + s * sb;
                uint16_t dg, du;
                std::memcpy(&dg, bg, 2); std::memcpy(&du, bu, 2);
                const float Dg = f16_to_f32_h(dg), Du = f16_to_f32_h(du);
                for (int sg = 0; sg < 4; ++sg) {
                    g += dot_sk_sub64_h(bg + 6, em.gu_code, sg, xq[s * 4 + sg], Dg * ((float)bg[2 + sg] * (1.0f / 255.0f)));
                    u += dot_sk_sub64_h(bu + 6, em.gu_code, sg, xq[s * 4 + sg], Du * ((float)bu[2 + sg] * (1.0f / 255.0f)));
                }
            }
            uint16_t sq_bits;
            std::memcpy(&sq_bits, body + j * 2, 2);
            const float inv_sq = 1.0f / f16_to_f32_h(sq_bits);
            const float sig = 1.0f / (1.0f + std::exp(-g));
            act[j] = (kInkSituBeta * std::tanh(g / kInkSituBeta) * sig) * (kInkSituLb * std::tanh(u / kInkSituLb)) * inv_sq;
        }
    }

    // 2. Down projection [D, I] (overlaps gate+up+SITU compute with down NVMe read when wait_down is set!)
    if (wait_down) wait_down(wait_ctx);
    if (em.dn_code == FMT_SF4) {
        float hdr[4];
        std::memcpy(hdr, body, 16);
        const float w_outer = hdr[2] / hdr[3];
        const uint8_t* bp = body + em.dn_off;
        const uint8_t* bs = bp + (size_t)D * (I / 2);
        for (int r = 0; r < D; ++r) {
            y_out[r] = dot_sf4_row_h(bp + (size_t)r * (I / 2), bs + (size_t)r * (I / 16), w_outer, act, I);
        }
    } else if (em.dn_code == FMT_MX8) {
        const uint8_t* bp = body + em.dn_off;
        const uint8_t* bs = bp + (size_t)D * I;
        for (int r = 0; r < D; ++r) {
            y_out[r] = dot_mx8_row_h(bp + (size_t)r * I, bs + (size_t)r * (I / 32), act, I);
        }
    } else {
        InkQ8_1_G64 hq[I / 64];
        quant_q8_1_h(act, hq, I);
        const int sb = ink_sb_bytes(em.dn_code);
        const size_t pair_b = 9ull * sb;
        const uint8_t* dn_base = body + em.dn_off;
        for (int pr = 0; pr < D / 2; ++pr) {
            const uint8_t* blk0 = dn_base + (size_t)pr * pair_b;
            float y0 = 0.0f, y1 = 0.0f;
            for (int s = 0; s < 9; ++s) {
                const uint8_t* blk = blk0 + s * sb;
                uint16_t d16;
                std::memcpy(&d16, blk, 2);
                const float Dsc = f16_to_f32_h(d16);
                for (int sg = 0; sg < 4; ++sg) {
                    const int sub_g = s * 4 + sg;
                    const float eff = Dsc * ((float)blk[2 + sg] * (1.0f / 255.0f));
                    if (sub_g < 18) y0 += dot_sk_sub64_h(blk + 6, em.dn_code, sg, hq[sub_g], eff);
                    else            y1 += dot_sk_sub64_h(blk + 6, em.dn_code, sg, hq[sub_g - 18], eff);
                }
            }
            y_out[2 * pr]     = y0;
            y_out[2 * pr + 1] = y1;
        }
    }
}

// Expert-grouped multi-token CPU evaluator (M=2..16 verify): reads each weight block ONCE across all `cnt` routed tokens!
inline void eval_expert_batch_f32_h(
    const InkHostExpertMeta& em,
    const float* const* xs,
    float* const* ys,
    int cnt,
    const uint8_t* body_override = nullptr,
    void (*wait_down)(void*) = nullptr, void* wait_ctx = nullptr) noexcept {
    if (cnt <= 0) return;
    if (cnt == 1) {
        eval_expert_f32_h(em, xs[0], ys[0], body_override, wait_down, wait_ctx);
        return;
    }
    constexpr int D = kInkHidden;
    constexpr int I = kInkInter;
    const uint8_t* body = body_override ? body_override : em.body;
    if (!body) {
        for (int t = 0; t < cnt; ++t) std::memset(ys[t], 0, (size_t)D * sizeof(float));
        return;
    }
    constexpr int MAX_T = 16;
    const int T = std::min(cnt, MAX_T);
    if (em.gu_code == FMT_GGUF_RAW || em.dn_code == FMT_GGUF_RAW) {
        eval_gguf_raw_batch_h(em, body, xs, ys, T, wait_down, wait_ctx);
        return;
    }
    float act[MAX_T][I];

    // 1. Gate + Up + SITU(4.0, 25.0) — reuse each weight row across all T tokens in L1!
    if (em.gu_code == FMT_SF4) {
        float hdr[4];
        std::memcpy(hdr, body, 16);
        const float w_outer = hdr[0] / hdr[1];
        const uint8_t* bp = body + 16;
        const uint8_t* bs = bp + (size_t)(2 * I) * (D / 2);
        for (int j = 0; j < I; ++j) {
            const uint8_t* pg = bp + (size_t)(2 * j) * (D / 2);
            const uint8_t* sg = bs + (size_t)(2 * j) * (D / 16);
            const uint8_t* pu = bp + (size_t)(2 * j + 1) * (D / 2);
            const uint8_t* su = bs + (size_t)(2 * j + 1) * (D / 16);
            for (int t = 0; t < T; ++t) {
                const float g = dot_sf4_row_h(pg, sg, w_outer, xs[t], D);
                const float u = dot_sf4_row_h(pu, su, w_outer, xs[t], D);
                const float sig = 1.0f / (1.0f + std::exp(-g));
                act[t][j] = (kInkSituBeta * std::tanh(g / kInkSituBeta) * sig) * (kInkSituLb * std::tanh(u / kInkSituLb));
            }
        }
    } else if (em.gu_code == FMT_MX8) {
        const uint8_t* bp = body;
        const uint8_t* bs = bp + (size_t)(2 * I) * D;
        for (int j = 0; j < I; ++j) {
            const uint8_t* pg = bp + (size_t)(2 * j) * D;
            const uint8_t* sg = bs + (size_t)(2 * j) * (D / 32);
            const uint8_t* pu = bp + (size_t)(2 * j + 1) * D;
            const uint8_t* su = bs + (size_t)(2 * j + 1) * (D / 32);
            for (int t = 0; t < T; ++t) {
                const float g = dot_mx8_row_h(pg, sg, xs[t], D);
                const float u = dot_mx8_row_h(pu, su, xs[t], D);
                const float sig = 1.0f / (1.0f + std::exp(-g));
                act[t][j] = (kInkSituBeta * std::tanh(g / kInkSituBeta) * sig) * (kInkSituLb * std::tanh(u / kInkSituLb));
            }
        }
    } else {
        InkQ8_1_G64 xq[MAX_T][D / 64];
        for (int t = 0; t < T; ++t) quant_q8_1_h(xs[t], xq[t], D);
        const int sb = ink_sb_bytes(em.gu_code);
        const size_t row_b = 9ull * sb;
        const uint8_t* gu_base = body + I * 2;
        for (int j = 0; j < I; ++j) {
            const uint8_t* gr = gu_base + (size_t)(2 * j) * row_b;
            const uint8_t* ur = gr + row_b;
            float g[MAX_T] = {}, u[MAX_T] = {};
            for (int s = 0; s < 9; ++s) {
                const uint8_t* bg = gr + s * sb;
                const uint8_t* bu = ur + s * sb;
                uint16_t dg, du;
                std::memcpy(&dg, bg, 2); std::memcpy(&du, bu, 2);
                const float Dg = f16_to_f32_h(dg), Du = f16_to_f32_h(du);
                for (int sg = 0; sg < 4; ++sg) {
                    const float effg = Dg * ((float)bg[2 + sg] * (1.0f / 255.0f));
                    const float effu = Du * ((float)bu[2 + sg] * (1.0f / 255.0f));
                    const int idx = s * 4 + sg;
                    for (int t = 0; t < T; ++t) {
                        g[t] += dot_sk_sub64_h(bg + 6, em.gu_code, sg, xq[t][idx], effg);
                        u[t] += dot_sk_sub64_h(bu + 6, em.gu_code, sg, xq[t][idx], effu);
                    }
                }
            }
            uint16_t sq_bits;
            std::memcpy(&sq_bits, body + j * 2, 2);
            const float inv_sq = 1.0f / f16_to_f32_h(sq_bits);
            for (int t = 0; t < T; ++t) {
                const float sig = 1.0f / (1.0f + std::exp(-g[t]));
                act[t][j] = (kInkSituBeta * std::tanh(g[t] / kInkSituBeta) * sig) * (kInkSituLb * std::tanh(u[t] / kInkSituLb)) * inv_sq;
            }
        }
    }

    // 2. Down projection [D, I]
    if (wait_down) wait_down(wait_ctx);
    if (em.dn_code == FMT_SF4) {
        float hdr[4];
        std::memcpy(hdr, body, 16);
        const float w_outer = hdr[2] / hdr[3];
        const uint8_t* bp = body + em.dn_off;
        const uint8_t* bs = bp + (size_t)D * (I / 2);
        for (int r = 0; r < D; ++r) {
            const uint8_t* pr = bp + (size_t)r * (I / 2);
            const uint8_t* sr = bs + (size_t)r * (I / 16);
            for (int t = 0; t < T; ++t) ys[t][r] = dot_sf4_row_h(pr, sr, w_outer, act[t], I);
        }
    } else if (em.dn_code == FMT_MX8) {
        const uint8_t* bp = body + em.dn_off;
        const uint8_t* bs = bp + (size_t)D * I;
        for (int r = 0; r < D; ++r) {
            const uint8_t* pr = bp + (size_t)r * I;
            const uint8_t* sr = bs + (size_t)r * (I / 32);
            for (int t = 0; t < T; ++t) ys[t][r] = dot_mx8_row_h(pr, sr, act[t], I);
        }
    } else {
        InkQ8_1_G64 hq[MAX_T][I / 64];
        for (int t = 0; t < T; ++t) quant_q8_1_h(act[t], hq[t], I);
        const int sb = ink_sb_bytes(em.dn_code);
        const size_t pair_b = 9ull * sb;
        const uint8_t* dn_base = body + em.dn_off;
        for (int pr = 0; pr < D / 2; ++pr) {
            const uint8_t* blk0 = dn_base + (size_t)pr * pair_b;
            float y0[MAX_T] = {}, y1[MAX_T] = {};
            for (int s = 0; s < 9; ++s) {
                const uint8_t* blk = blk0 + s * sb;
                uint16_t d16;
                std::memcpy(&d16, blk, 2);
                const float Dsc = f16_to_f32_h(d16);
                for (int sg = 0; sg < 4; ++sg) {
                    const int sub_g = s * 4 + sg;
                    const float eff = Dsc * ((float)blk[2 + sg] * (1.0f / 255.0f));
                    if (sub_g < 18) {
                        for (int t = 0; t < T; ++t) y0[t] += dot_sk_sub64_h(blk + 6, em.dn_code, sg, hq[t][sub_g], eff);
                    } else {
                        for (int t = 0; t < T; ++t) y1[t] += dot_sk_sub64_h(blk + 6, em.dn_code, sg, hq[t][sub_g - 18], eff);
                    }
                }
            }
            for (int t = 0; t < T; ++t) {
                ys[t][2 * pr]     = y0[t];
                ys[t][2 * pr + 1] = y1[t];
            }
        }
    }
}

#include "../cpuk/cpuk_host_eval.inc"   // WP6: the CPUK v3 block, moved with its bytes (engine/src/inkling2/cpuk/)
#include "../cpuk/ink_lane_group.inc"   // WP6F: the formats and the matrix views of the body for the core expert job (model data)
}  // namespace host_eval

// ============================================================================
// 2. CUDA-Graph Mapped-Memory Doorbell + Spin-Wait CPU Pool (Zero Per-Layer Sync!)
// ============================================================================
struct alignas(64) InkMappedDoorbell {
    volatile uint32_t ring;
    uint32_t pad0[15];
    volatile uint32_t ack;
    uint32_t pad1[15];
    int32_t layer;
    int32_t n_jobs;
    int32_t slot_k[kInkTopK];
    int32_t expert_id[kInkTopK];
    uint32_t pad2[14];
    float x[kInkHidden];
    float y[kInkTopK][kInkHidden];
};

// Runs INSIDE CUDA Graph right after topk8 router! Inspects tier==2 experts, records misses, rings CPU doorbell!
__global__ void __launch_bounds__(256) k_ink_doorbell_ring(
    int layer,
    const InkExpertDev* __restrict__ experts,
    const int32_t* __restrict__ topk_idx,     // [8]
    const float* __restrict__ x_f32,          // [2304]
    float* __restrict__ use_cnt,              // [24 * 128] optional frequency tracker
    int32_t* __restrict__ want_keys,          // [64] promotion candidates
    int32_t* __restrict__ n_want,             // [1]
    InkMappedDoorbell* bell,
    uint32_t* __restrict__ seq_dev,           // [1]
    uint32_t* __restrict__ cur_seq) {         // [1]
    __shared__ int s_nj;
    const int tid = threadIdx.x;
    if (tid == 0) {
        int nj = 0;
        int nw = n_want ? *n_want : 0;
        for (int k = 0; k < kInkTopK; ++k) {
            const int e = topk_idx[k];
            const int key = layer * kInkExperts + e;
            if (use_cnt) use_cnt[key] += 1.0f;
            if (experts[e].tier == 2) {
                bell->slot_k[nj] = k;
                bell->expert_id[nj] = e;
                ++nj;
                if (want_keys && nw < 64) {
                    bool dup = false;
                    for (int i = 0; i < nw; ++i) dup |= (want_keys[i] == key);
                    if (!dup) want_keys[nw++] = key;
                }
            }
        }
        if (n_want) *n_want = nw;
        s_nj = nj;
    }
    __syncthreads();
    if (s_nj == 0) {
        if (tid == 0) *cur_seq = 0u;
        return;
    }
    for (int i = tid; i < kInkHidden; i += 256) bell->x[i] = x_f32[i];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        bell->layer = layer;
        bell->n_jobs = s_nj;
        __threadfence_system();
        const uint32_t s = ++(*seq_dev);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(const_cast<uint32_t*>(&bell->ring)), "r"(s) : "memory");   // U6 part 1: ink/cpuk v3 fix 3b, with the lane switch on or off
#else
        bell->ring = s;
        __threadfence_system();
#endif
        *cur_seq = s;
    }
}

// Runs INSIDE CUDA Graph right after GPU VRAM experts finish! Collects CPU y[k] * topk_w[k] into y_pair!
__global__ void __launch_bounds__(256) k_ink_doorbell_wait_collect(
    const InkMappedDoorbell* bell,
    const uint32_t* __restrict__ cur_seq,
    const float* __restrict__ topk_w,         // [8]
    float* __restrict__ y_pair) {             // [8, 2304]
    const uint32_t s = *cur_seq;
    if (s == 0u) return;
    __shared__ int s_nj;
    const int tid = threadIdx.x;
    if (tid == 0) {
        for (;;) {   // brief spin until the CPU pool completes the expert evaluation (about 0.1 to 0.4 ms)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            uint32_t a = 0u;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(a) : "l"(const_cast<const uint32_t*>(&bell->ack)) : "memory");   // U6 part 1: ink/cpuk v3 fix 3b, with the lane switch on or off
            if (a == s) break;
#else
            if (bell->ack == s) break;
#endif
        }
        __threadfence_system();
        s_nj = __ldcv(&bell->n_jobs);
    }
    __syncthreads();
    __threadfence_system();   // ink/cpuk v3 fix 3b: ALL 256 threads observe system-scope CPU PCIe writes before reading bell->y[k]
    const int j = blockIdx.x;
    if (j >= s_nj) return;
    const int k = __ldcv(&bell->slot_k[j]);
    const float rw = topk_w[k];
    const float4* src = reinterpret_cast<const float4*>(bell->y[k]);
    float4* dst = reinterpret_cast<float4*>(y_pair + (size_t)k * kInkHidden);
    for (int i = tid; i < (kInkHidden / 4); i += 256) {
        const float4 v = __ldcv(src + i);
        dst[i] = make_float4(v.x * rw, v.y * rw, v.z * rw, v.w * rw);
    }
}

// ---- one/b1e (UB-T1) and U6 (INK-TOKEN): the exact lane, M = 1, inside the CUDA graph. The cold experts of a visit are copied by the card itself from the pinned arena into staging slots and then
// computed by the card's own expert kernels, so the bits of a token do not depend on where an expert lives. Since U6 the 3 steps are the core step (core/one_pxc.cuh, Stage::exact_visit before the
// dispatch of the tier <= 1 experts, Stage::exact_close after it; rules in core/one_pxc.hpp: exact_plan, copy_part, exact_give), the single-visit form of ESC-EVE-14dec.md section 6. The exact stage
// is one_pxc_exact_g(); only the elastic pool arms it (InkHybridEngine::exact_prepare_elastic). With the pool off nothing here is launched: the parent lanes run.
// The heat of the 8 picks (the pool promotes by it) is a family count: one small kernel.
__global__ void __launch_bounds__(32) k_ink_use_heat(int layer, const int32_t* __restrict__ topk_idx, float* __restrict__ use_cnt) {
    const int k = threadIdx.x;
    if (k < kInkTopK && use_cnt) atomicAdd(&use_cnt[layer * kInkExperts + topk_idx[k]], 1.0f);
}

__global__ void __launch_bounds__(256) k_ink_decay_use_cnt(float* __restrict__ cnt, int n, float decay) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) cnt[i] *= decay;
}

// Multi-threaded spin-wait CPU worker pool attached to InkMappedDoorbell
// FIX-INK-POOL17 (Fable ruling INKRESTORE section 3 item 2b): a pick of tier 2 (the CPU path) that is not in a card slot, has no host body and has no disk source cannot be computed.
// The route lists skipped such a key with no sign (their filters read body or cold_ssd). It is now a FAULT: one FAULT line and the count of one_pxc; the backend ends the step (one_fault_check).
// tier: the value of e2_tier, -1 = no E2 mirror (the shipped layout: nothing is decided here). slot: key_to_slot, -1 = none.
inline bool ink_pick_lost(int key, int tier, int slot, bool has_body, bool cold_ssd) {
    if (tier != 2 || slot >= 0 || has_body || cold_ssd) return false;
    char why[160];
    std::snprintf(why, sizeof(why), "expert key %d is off the card (tier 2) with no host body and no disk source: it cannot run", key);
    ::one_pxc::fault_note(why);
    return true;
}

struct InkHybridEngine {
    bool active = false;
    int n_layers = kInkPhysLayers;
    int n_experts = kInkExperts;

    // Pinned or pageable host expert table (all 3072 experts; body != nullptr for RAM-resident, cold_ssd == true for GPU+SSD Only)
    // On Windows WDDM / tight RAM hosts (#6520), falls back cleanly to pageable VirtualAlloc/mmap + pinned bounce ring!
    std::vector<InkHostExpertMeta> host_meta;  // [24 * 128]
    uint8_t* h_sec4_pinned   = nullptr;
    uint8_t* h_sec4_pageable = nullptr;
    size_t   h_sec4_bytes    = 0;
    bool     sec4_is_pinned  = false;
    uint8_t* h_pf_bounce[2]  = {};
    uint8_t* h_promo_stg     = nullptr;
    std::unique_ptr<ink2::InkColdStore> cold_store;
    bool ssd_only = false;
    std::atomic<uint64_t> step_gen{1};
    uint8_t* h_copyback_buf = nullptr;
    size_t   h_copyback_bytes = 0;

    // Mapped doorbell + device state
    InkMappedDoorbell* h_bell = nullptr;
    InkMappedDoorbell* d_bell = nullptr;
    uint32_t* d_seq = nullptr;
    uint32_t* d_cur_seq = nullptr;

    // Simultaneous PCIe + CPU miss-sharing buffers for M=2..16 DSpark Block-8 verify
    float* h_v_x    = nullptr;   // pinned [16 * kInkHidden]
    float* h_v_y    = nullptr;   // pinned [16 * kInkTopK * kInkHidden]
    int32_t* h_v_p  = nullptr;   // pinned [16 * kInkTopK] pair indices written by CPU
    int32_t* h_v_idx = nullptr;  // pinned [16 * kInkTopK] topk_idx D2H staging (<= 512 B)
    float* d_v_y    = nullptr;   // device mirror for fast scatter
    int32_t* d_v_p  = nullptr;   // device pair indices
    double dec_pcie_share = -1.0; // -1 = auto, 0 = 100% CPU, 1 = 100% PCIe DMA (STRATA_INK_DEC_PCIE_SHARE)
    // ---- one/b1e (UB-T1): the exact lane of the elastic pool (port of 7d1ae1e5d + the 33 lines of 52954a6a0). Off (parent) until the pool arms it (set_lane(true)).
    bool exact_mode  = false;     // the card copies a cold expert in and computes it with its own kernels: no CPU compute of experts, the same bits wherever an expert is
    bool exact_graph = false;     // exact mode with the cold experts of a decode visit staged by the card inside the graph (needs the pinned arena)
    bool needs_eager() const noexcept { return exact_mode && !exact_graph; }   // exact mode without the in-graph staging: decode runs eagerly (host sync per visit)
    bool stage_ready = false;
    // Exact lane on or off. On: the PCIe path takes every cold expert of a step of 2..16 rows too (dec_pcie_share = 1), as 7d1ae1e5d.
    void set_lane(bool exact) {
        exact_mode = exact;
        if (exact) dec_pcie_share = 1.0;
    }
    // The in-graph staging sized for any expert of the pack (which experts will be cold is not known yet). U6: the exact stage of the core (one_pxc_exact_g(): 8 slots of the largest body, the
    // layer tables, the card base, the pinned arena as the source) with a body size table that the pool rewrites whenever an expert leaves the card or returns (exact_set_key_bytes /
    // exact_flush_key_bytes). false: no pinned arena, no room, no staging inside the graph.
    bool exact_prepare_elastic(size_t max_body, size_t n_keys, bool graph_allowed, InkExpertDev* const* layer_tables, uint8_t* card_base) {
        if (stage_ready) return true;
        if (!graph_allowed || !exact_mode || !active || ssd_only || !sec4_is_pinned || !h_sec4_pinned || max_body == 0 || !layer_tables || !card_base) return false;
        if (n_keys == 0 || n_keys % kInkExperts != 0) return false;
        if (!::one_pxc_exact_g().alloc_exact<InkExpertDev>(layer_tables, static_cast<int>(n_keys / kInkExperts), kInkExperts, card_base, h_sec4_pinned, max_body, 0, kInkTopK)) return false;
        stage_ready = true;
        exact_graph = true;
        return true;
    }
    void exact_set_key_bytes(int key, uint32_t bytes) { ::one_pxc_exact_g().set_body(key, bytes); }   // 0 = none; no effect before the lane is armed
    void exact_flush_key_bytes(cudaStream_t s) { ::one_pxc_exact_g().flush_body(s); }
    uint32_t promo_step = 0;     // cadence counter so step_promote does NOT sync every single token!
    ink_trace::H1Acc h1;          // ink/h1: this step's host-tier counters (written only with INK_TRACE)
    void ink_h1_check(long long nw, double t0_ms, long long ctl_b) {   // ink/h1: one promotion check (called only with INK_TRACE)
        ink_trace::H1Acc::add(h1.checks, 1);
        ink_trace::H1Acc::add(h1.want, nw);
        ink_trace::H1Acc::add(h1.ctl_b, ctl_b);
        ink_trace::H1Acc::add(h1.move_ns, ink_trace::H1Acc::ns_since(t0_ms));
    }
    // One CPU-lane run of a visit (M rows, np pairs, ng verify groups; t0_ms = ink_trace::now_ms() before run_verify_groups): with
    // STRATA_ONE_TRACE_LANE one lane record of the ONE trace (LC: layer, rows, groups, pairs, body bytes, time), and with INK_TRACE the
    // T10 sums. Both lane paths call it (the eager path and the graph host node) when one of the 2 switches is on. It calls no CUDA
    // function (the host node rule).
    void lane_run_note(int ip, int M, int np, int ng, double t0_ms) {
        long long b = 0;
        for (int gi = 0; gi < ng; ++gi) b += host_meta[ip * kInkExperts + verify_groups[gi].eid].body_bytes;
        const long long ns = ink_trace::H1Acc::ns_since(t0_ms);
        if (strata::lanetrace::on()) {
            strata::lanetrace::Call c;
            c.call = strata::lanetrace::new_call();
            c.mode = 1;   // verify groups
            c.layer = ip; c.M = M; c.jobs = ng; c.entries = np; c.bytes = b;
            c.ack = strata::lanetrace::now();
            c.seen = c.ack - ns;
            strata::lanetrace::call(c);
        }
        if (!ink_trace::on()) return;   // the T10 sums: with INK_TRACE only
        ink_trace::H1Acc::add(h1.groups, ng);
        ink_trace::H1Acc::add(h1.cpu_body_b, b);
        ink_trace::H1Acc::add(h1.cpu_ns, ns);
        ink_trace::H1Acc::hi(h1.cpu_ns_max, ns);
        ink_trace::H1Acc::add(h1.act_b, (long long)M * kInkHidden * (long long)sizeof(float) +
                                        (long long)np * kInkHidden * (long long)sizeof(float) + (long long)np * (long long)sizeof(int32_t));
    }
    bool l3_pf_enabled = true;    // STRATA_L3_PF: idle-worker next-layer L3 prefetch
    std::atomic<uint32_t> pf_gen{0};
    int pf_layer = -1, pf_n = 0;
    int32_t pf_eids[32] = {};
    int32_t prev_cpu_eids[24][32] = {};
    int prev_cpu_n[24] = {};

    // ---- ink/e2 fork (all empty or null unless INK_E2=1 made the E2 layout at load)
    // e2_tier: the host mirror of each expert's tier (0 card, 1 GPU-read host, 2 CPU path). The M>1 paths decide "off GPU" by
    // host_meta.body (F10); in E2 mode every expert of the host set has a host body, so they also ask this mirror. Empty = shipped.
    std::vector<uint8_t> e2_tier;
    bool pick_lost(int key) const {   // FIX-INK-POOL17 item 2b: true (and one FAULT) when the pick has no way to run
        if (key < 0 || (size_t)key >= host_meta.size()) return false;
        const int tier = ((size_t)key < e2_tier.size()) ? (int)e2_tier[(size_t)key] : -1;
        const int slot = ((size_t)key < key_to_slot.size()) ? key_to_slot[(size_t)key] : -1;
        return ink_pick_lost(key, tier, slot, host_meta[(size_t)key].body != nullptr, host_meta[(size_t)key].cold_ssd);
    }
    uint8_t* e2_arena = nullptr;      // the host copy of each expert of the host set (E2-DESIGN.md 2.2 step 4)
    uint8_t* e2_arena_dev = nullptr;  // its device address when pinned and mapped (tier 1), else null (tier 2)
    size_t e2_arena_bytes = 0;
    uint8_t* e2_arena_map = nullptr;
    size_t e2_arena_map_bytes = 0;
    int e2_arena_kind = 0;            // 0 none, 1 pageable, 2 hugetlbfs 2 MB, 3 transparent 2 MB, 4 mixed 2 MB + 4 KB (ink/e2arena2)
    size_t e2_huge_got = 0, e2_huge_need = 0;
    // one/ink7b1 (Option B, stage B1). Level 1: a fixed table of each layer and row count (b1_gate[rows][layer] = 1: the layer leaves the CUDA graph). It is built from the pair rows and the tier-1 count of the layer,
    // and again when a slab move sets b1_have = false. With the route not auto (or a row missing) every function here returns false at once: today's path.
    InkExpertDev* b1_tab_d = nullptr;   // the card table of a visit with CPU-routed tier-1 experts (a copy of the layer table; made at the first such visit; freed with the pool)
    long long b1_visits = 0, b1_cpu = 0, b1_link = 0;   // visits with at least one CPU-routed tier-1 expert; the experts of the rule by value
    uint8_t b1_gate[17][kInkPhysLayers] = {};
    int b1_any[17] = {};
    int b1_cnt[kInkPhysLayers] = {};
    bool b1_have = false;
    one_graph_host::State gh;   // one/a3 (AOT2): the host node resources and the armed flag of a step (core/one_graph_host.hpp); unused when STRATA_ONE_GRAPH_HOST is unset
    cudaError_t b1_tab_ensure() { return b1_tab_d != nullptr ? cudaSuccess : cudaMalloc(&b1_tab_d, static_cast<size_t>(kInkExperts) * sizeof(InkExpertDev)); }
    // one/ink7f1: the STATIC ROUTE TABLE (one_route_table, core/one_place.hpp). b1_route[key] = 1: the expert of key (layer x kInkExperts + expert) goes to the CPU lane. It is made at a placement plan event
    // (b1_plan_event: a slab demote or promote, the event that clears graphs) from the placement (e2_tier), the context class (max_ctx) and the pick profile (picks of e2_picks); no step reads or changes it.
    uint8_t b1_route[static_cast<size_t>(kInkPhysLayers) * kInkExperts] = {};
    int b1_route_cpu = 0, b1_route_off = 0;
    void b1_table_build(int max_ctx, const std::vector<unsigned long long>& picks) {
        std::memset(b1_route, 0, sizeof(b1_route));
        b1_route_cpu = 0; b1_route_off = 0;
        if (!ink_one_rows::route_table()) return;
        const auto& d = ink_one_rows::route_table_data();
        const OnePairRates& r = ink_one_rows::b1_rates().r;
        const size_t n = static_cast<size_t>(kInkPhysLayers) * kInkExperts;
        if (e2_tier.size() < n || host_meta.size() < n || picks.size() < n) { one_route_nodata(ONE_ROUTE_AUTO); return; }   // no profile = no data = all link
        int cls = -1;
        for (int c = 0; c < d.n; ++c) if (max_ctx <= d.ctx[c] && (cls < 0 || d.ctx[c] < d.ctx[cls])) cls = c;
        if (cls < 0) { one_route_nodata(ONE_ROUTE_AUTO); return; }                         // a context above every class: no data = all link
        double total = 0.0;
        for (size_t k = 0; k < n; ++k) total += static_cast<double>(picks[k]);
        if (!(total > 0.0)) { one_route_nodata(ONE_ROUTE_AUTO); return; }
        const double per_step = d.rows[cls] * kInkTopK * kInkVisits;                       // the picks of one step, all keys
        std::vector<OneTablePick> in;
        std::vector<size_t> keys;
        for (size_t k = 0; k < n; ++k) {
            if (e2_tier[k] != 1 || host_meta[k].body == nullptr) continue;
            in.push_back(OneTablePick{static_cast<int>(k / kInkExperts), static_cast<int>(k % kInkExperts), static_cast<double>(picks[k]) / total * per_step, static_cast<long long>(host_meta[k].body_bytes)});
            keys.push_back(k);
        }
        b1_route_off = static_cast<int>(in.size());
        if (in.empty()) return;
        std::vector<int> out(in.size(), ONE_LINK);
        if (one_route_table(in.data(), static_cast<int>(in.size()), &r, d.k[cls], d.noise * d.k[cls], out.data()) != 0) { one_route_nodata(ONE_ROUTE_AUTO); return; }
        for (size_t i = 0; i < in.size(); ++i) if (out[i] == ONE_CPU) { b1_route[keys[i]] = 1; ++b1_route_cpu; }
        std::fprintf(stderr, "[ink-b1] route table: max_ctx %d class %d (card %.2f ms), off the card %d, cpu %d, link %d\n", max_ctx, d.ctx[cls], d.k[cls], b1_route_off, b1_route_cpu, b1_route_off - b1_route_cpu);
    }
    // the placement plan event: the level-1 gate and the table are made again, here and nowhere else
    void b1_plan_event(int max_ctx, const std::vector<unsigned long long>& picks) {
        gh.plan_event();   // one/a3: an armed host node graph of the old plan gets another key
        b1_have = false;
        if (!ink_one_rows::route_table()) return;   // the old lazy rebuild of level 1
        b1_table_build(max_ctx, picks);
        b1_refresh();
    }
    int b1_table_pick(int ip, const OneColdPick* in, int n, int* out) const {   // the visit: a lookup, the table is read only
        for (int j = 0; j < n; ++j) out[j] = b1_route[static_cast<size_t>(ip) * kInkExperts + static_cast<size_t>(in[j].expert)] != 0 ? ONE_CPU : ONE_LINK;
        return 0;
    }
    void b1_refresh() {
        std::memset(b1_gate, 0, sizeof(b1_gate));
        std::memset(b1_any, 0, sizeof(b1_any));
        std::memset(b1_cnt, 0, sizeof(b1_cnt));
        b1_have = true;
        const size_t n = static_cast<size_t>(kInkPhysLayers) * kInkExperts;
        if (e2_tier.size() < n || host_meta.size() < n) return;
        const OnePairRates& r = ink_one_rows::b1_rates().r;
        for (int il = 0; il < kInkPhysLayers; ++il) {
            int cnt = 0;
            long long by = 0;
            for (int e = 0; e < kInkExperts; ++e) {
                const size_t key = static_cast<size_t>(il) * kInkExperts + static_cast<size_t>(e);
                if (e2_tier[key] == 1 && host_meta[key].body != nullptr) { ++cnt; by += host_meta[key].body_bytes; }
            }
            b1_cnt[il] = cnt;
            if (cnt < 1) continue;
            if (ink_one_rows::route_table()) {   // one/ink7f1: the layer leaves the graph when the table has a CPU expert in it (a function of the plan, not of the rows)
                bool any_cpu = false;
                for (int e = 0; e < kInkExperts && !any_cpu; ++e) any_cpu = b1_route[static_cast<size_t>(il) * kInkExperts + static_cast<size_t>(e)] != 0;
                if (any_cpu) for (int rows = 2; rows <= 16; ++rows) { b1_gate[rows][il] = 1; ++b1_any[rows]; }
                continue;
            }
            if (ink_one_rows::route_det()) {   // one/ink7c1: the gate does not read the row count: the layer leaves the graph when it has a tier-1 expert that the solo rule sends to the CPU
                bool any_cpu = false;
                for (int e = 0; e < kInkExperts && !any_cpu; ++e) {
                    const size_t key = static_cast<size_t>(il) * kInkExperts + static_cast<size_t>(e);
                    if (e2_tier[key] == 1 && host_meta[key].body != nullptr && ink_one_rows::b1_solo_cpu(static_cast<long long>(host_meta[key].body_bytes))) any_cpu = true;
                }
                if (any_cpu) for (int rows = 2; rows <= 16; ++rows) { b1_gate[rows][il] = 1; ++b1_any[rows]; }
                continue;
            }
            for (int rows = 2; rows <= 16; ++rows) {
                if (one_route_b1_gate(&r, cnt, kInkExperts, kInkTopK, rows, by / cnt) != 0) { b1_gate[rows][il] = 1; ++b1_any[rows]; }
            }
        }
    }
    // true when the visit of this layer at M rows takes the host path (route auto with the rows, the CPU pool alive, level 1 = leave the graph)
    bool b1_layer(int ip, int M) {
        if (!active || ssd_only || M < 2 || M > 16 || ip < 0 || ip >= kInkPhysLayers || !ink_one_rows::b1_on()) return false;
        if (!b1_have) b1_refresh();
        return b1_gate[M][ip] != 0;
    }
    // true when at least one layer of a step with M rows takes the host path: the step cannot be a CUDA graph (the visit has a host sync)
    bool b1_host_path(int M) {
        if (!active || ssd_only || M < 2 || M > 16 || !ink_one_rows::b1_on()) return false;
        if (!b1_have) b1_refresh();
        return b1_any[M] > 0;
    }
    size_t e2_huge_collapsed = 0;     // ink/e2arena2: 2 MB blocks that MADV_COLLAPSE added
    int e2_collapse_rc = 1;           // ink/e2arena2: the madvise(MADV_COLLAPSE) return (1 = not tried)
    bool e2_short = false;            // ink/e2arena2: the last e2_alloc_arena() failed only for a 2 MB block shortage
    bool e2_pin4k_ok = false;         // ink/e2arena2: the caller allows the 4 KB pages of a short arena to be pinned (tier 1)
    bool e2_collapse_ok = false;      // ink/e2arena2: the caller allows one MADV_COLLAPSE on a short arena
    bool e2_arena_short = false;      // ink/e2arena2 STABLE API: the full first try of this load met a 2 MB shortage
    bool e2_arena_mixed() const { return e2_arena_kind == ink_trace::kArenaMixed; }   // ink/e2arena2 STABLE API: kind 4

    // The arena: pageable unless pin; with pin (INK_E2_PIN=1) 2 MB pages, every block obtained now (before the page cache fills),
    // registered as mapped with cudaHostRegister, its device address kept (tier 1), and counted in the levers' 8 GB ledger. No
    // fallback to 4 KB pages: a short count fails loudly with the count obtained.
    OneDevStage e2_core;   // one/wp4b: the arena object of the core (empty when STRATA_ONE_HUGE is unset)
    bool e2_alloc_arena(size_t bytes, bool pin, std::string& why) {
        e2_free_arena();
        e2_short = false;                 // ink/e2arena2
        e2_huge_got = e2_huge_need = e2_huge_collapsed = 0;
        e2_collapse_rc = 1;
        char msg[256];
        if (bytes == 0) { why = "the arena would be empty"; return false; }
#ifdef _WIN32
        if (pin) { why = "INK_E2_PIN=1: the 2 MB pinned arena is written for Linux only"; return false; }
        uint8_t* p = static_cast<uint8_t*>(VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        if (!p) { why = "VirtualAlloc of the pageable arena failed"; return false; }
        e2_arena = e2_arena_map = p;
        e2_arena_bytes = e2_arena_map_bytes = bytes;
        e2_arena_kind = 1;
        (void)msg;
        return true;
#else
        if (!pin) {
            void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) { why = "mmap of the pageable arena failed"; return false; }
            e2_arena = e2_arena_map = static_cast<uint8_t*>(p);
            e2_arena_bytes = e2_arena_map_bytes = bytes;
            e2_arena_kind = 1;
            return true;
        }
        const size_t H = static_cast<size_t>(one_plan::kHugeBlock);
        const size_t rb = (bytes + H - 1) / H * H;   // U-B3a-2: whole 2 MB blocks (the core counts the blocks)
        if (!ink_trace::pin_arena_check(static_cast<long long>(rb))) {   // U-B3a-2: the core books the arena (one_huge_alloc); here the cap check only
            std::snprintf(msg, sizeof msg, "INK_E2_PIN=1: %.2f GB would pass the pinned cap of %.2f GB for all levers (ledger %.2f GB)",
                          static_cast<double>(rb) / 1e9, static_cast<double>(ink_trace::pin_cap_bytes()) / 1e9, static_cast<double>(ink_trace::pin_ledger()) / 1e9);   // one/wp4: the real cap (profile row), not the constant
            why = msg;
            return false;
        }
        // U-B3a-2 (R10, B0-10): ONE huge-page allocator, the one of the core (one_huge_alloc through OneDevStage). The raw huge-page mmap lines of this
        // file are gone. STRATA_ONE_HUGE set: that mode. Unset: the parent verdict as a mode (pin the 4 KB pages when the caller allows it, else strict).
        // INK_E2_THP_CAP (a test) caps the 2 MB blocks that the core counts (the count hook of the core); the core tries one MADV_COLLAPSE on a shortage.
        uint8_t* cb = nullptr;
        uint8_t* cd = nullptr;
        int ck = 3;
        size_t cn = 0, cg = 0;
        std::string cw;
        if (ink_trace::thp_cap() > 0) {
            one_huge_state()->count_hook = [](size_t lo, size_t hi) -> long long {
                const long long kb = one_huge_anon_huge_kb(lo, hi);
                const long long cap_kb = static_cast<long long>(ink_trace::thp_cap()) * 2048;
                return kb < cap_kb ? kb : cap_kb;
            };
        }
        const bool core_ok = ink_one_stage::arena_alloc(e2_core, rb, cb, cd, ck, cn, cg, cw, ink_one_stage::arena_mode(e2_pin4k_ok));
        if (ink_trace::thp_cap() > 0) one_huge_state()->count_hook = nullptr;
        if (!core_ok) {
            e2_huge_need = e2_core.res.blocks_need;
            e2_huge_got = e2_core.res.blocks_got;
            e2_short = e2_huge_got < e2_huge_need;   // ink/e2arena2: the caller may shrink and try again (a block shortage, not another fault)
            why = "INK_E2_PIN=1: " + cw;
            return false;
        }
        e2_huge_got = cg;
        e2_huge_need = cn;
        e2_arena = e2_arena_map = cb;
        e2_arena_dev = cd;
        e2_arena_bytes = e2_arena_map_bytes = rb;
        e2_arena_kind = (ck == 3 && cg < cn) ? ink_trace::kArenaMixed : ck;   // ink/e2arena2 OWNS kind 4: 4 KB pages pinned beside the 2 MB blocks
        sec4_is_pinned = true;   // the stage DMA reads the arena directly (no bounce)
        return true;
#endif
    }
    void e2_free_arena() {
        if (!e2_arena_map) return;
        if (e2_core.res.p != nullptr) {   // one/wp4b: the arena came from the one core: unregister, unmap and the core ledger return in release()
            e2_core.release();   // the core gives the ledger bytes back
            sec4_is_pinned = false;
            e2_arena = e2_arena_map = e2_arena_dev = nullptr;
            e2_arena_bytes = e2_arena_map_bytes = 0;
            e2_arena_kind = 0;
            host_meta.clear();
            orig_host_off.clear();
            e2_tier.clear();
            return;
        }
#ifdef _WIN32
        VirtualFree(e2_arena_map, 0, MEM_RELEASE);
#else
        munmap(e2_arena_map, e2_arena_map_bytes);   // U-B3a-2: only the pageable arena (kind 1) is left here; a pinned arena (kind 2 to 4) always came from the core
#endif
        e2_arena = e2_arena_map = e2_arena_dev = nullptr;
        e2_arena_bytes = e2_arena_map_bytes = 0;
        e2_arena_kind = 0;
        host_meta.clear();
        orig_host_off.clear();
        e2_tier.clear();
    }
    // The last tier-2 promotion: stop the pool and free what start_workers and pf_open made; host_meta and the arena stay.
    void e2_stop_pool() {
        if (active) {
            stop_pool_threads();   // U-B3a-2 (R09): the core pool and the two helper threads
            active = false;
        }
        auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fr(d_seq); fr(d_cur_seq); fr(d_use_cnt); fr(d_want_keys); fr(d_n_want);
        pf_stage_free();   // U9: cudaFree through the core stage object
        fr(d_pf_exp_tmp[0]); fr(d_pf_exp_tmp[1]);
        fr(d_v_y); fr(d_v_p);
        fr(b1_tab_d); b1_have = false;   // one/ink7b1
        gh.destroy();   // one/a3: gh.d_y and gh.d_p map h_v_y and h_v_p, freed below; the next armed step makes them again (prepare)
        for (int b = 0; b < 2; ++b) {
            if (h_pf_exp_pin[b]) { cudaFreeHost(h_pf_exp_pin[b]); h_pf_exp_pin[b] = nullptr; }
            if (pf_ev_dma[b])  { cudaEventDestroy(pf_ev_dma[b]);  pf_ev_dma[b] = nullptr; }
            if (pf_ev_done[b]) { cudaEventDestroy(pf_ev_done[b]); pf_ev_done[b] = nullptr; }
            pf_buf_busy[b] = false;
        }
        if (h_v_x) { cudaFreeHost(h_v_x); h_v_x = nullptr; }
        if (h_v_y) { cudaFreeHost(h_v_y); h_v_y = nullptr; }
        if (h_v_p) { cudaFreeHost(h_v_p); h_v_p = nullptr; }
        if (h_v_idx) { cudaFreeHost(h_v_idx); h_v_idx = nullptr; }
        if (h_bell) { cudaFreeHost(h_bell); h_bell = nullptr; d_bell = nullptr; }
        if (promo_st) { cudaStreamDestroy(promo_st); promo_st = nullptr; }
        if (pf_dma_st) { cudaStreamDestroy(pf_dma_st); pf_dma_st = nullptr; }
        for (int il = 0; il < 24; ++il) prev_cpu_n[il] = 0;
    }

    // Allocate host expert arena safely (pinned if within owner caps & avail RAM fraction, else pageable + pinned bounce ring!)
    uint8_t* alloc_host_arena(size_t bytes) {
        h_sec4_bytes = bytes;
        const uint64_t avail = ink_ram_available_bytes();
#ifdef _WIN32
        const bool try_pin = ink_one_rows::try_pin_allowed(static_cast<uint64_t>(bytes), avail, true);
#else
        const bool try_pin = ink_one_rows::try_pin_allowed(static_cast<uint64_t>(bytes), avail, false);
#endif
        if (try_pin) {
            if (cudaHostAlloc(&h_sec4_pinned, bytes, cudaHostAllocDefault) == cudaSuccess) {
                sec4_is_pinned = true;
                return h_sec4_pinned;
            }
            (void)cudaGetLastError();
            h_sec4_pinned = nullptr;
        }
        sec4_is_pinned = false;
#ifdef _WIN32
        h_sec4_pageable = (uint8_t*)VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
#ifdef MADV_HUGEPAGE
            madvise(p, bytes, MADV_HUGEPAGE);
#endif
            h_sec4_pageable = (uint8_t*)p;
        }
#endif
        std::fprintf(stderr, "[InkHybrid] host expert arena %.2f GB allocated as pageable RAM + pinned bounce ring (avail=%.1f GB)\n",
                     (double)bytes / 1e9, (double)avail / 1e9);
        return h_sec4_pageable;
    }

    void kick_l3_prefetch(int layer, const int32_t* eids, int n) noexcept {
        if (!l3_pf_enabled || !active || !eids || n <= 0 || layer < 0 || layer >= n_layers) return;
        const int take = std::min(n, 32);
        if (ink_trace::cpuk()) pf_gen.fetch_add(1, std::memory_order_release);   // WP6d: ink/cpuk fix 4 even/odd seqlock only with the lane switch (odd: writer active)
        pf_layer = layer;
        pf_n = take;
        for (int i = 0; i < take; ++i) pf_eids[i] = eids[i];
        pf_gen.fetch_add(1, std::memory_order_release);   // WP6d: the even step (the parent line; with the lane switch the odd step above comes first)
    }

    // Dynamic Decayed-Frequency Promotion Ring in VRAM (optional when host experts exist!)
    uint8_t*  d_promo_pool = nullptr;
    size_t    promo_slot_bytes = 0;
    int       n_promo_slots = 0;
    float*    d_use_cnt = nullptr;       // [3072]
    int32_t*  d_want_keys = nullptr;     // [64]
    int32_t*  d_n_want = nullptr;        // [1]
    std::vector<int> promo_owner;        // [n_promo_slots] -> expert key or -1
    std::vector<int> key_to_slot;        // [3072] -> slot or -1
    std::vector<uint64_t> orig_host_off; // [3072] original tier-1/2 offset
    cudaStream_t promo_st = nullptr;

    // Double-Buffered Prefill Streaming Arena (2 x 16..64 MiB ping-pong VRAM buffers + pinned descriptors!)
    uint8_t* d_pf_stage[2] = {};
    size_t   pf_stage_bytes = 0;
    OneCardStage pf_core;   // U9: the 2 prefill stage buffers through the core stage object (d_pf_stage keeps their addresses)
    // U9 + U-ADAPT-INK: the numbers of the 2 prefill buffers live in pair data rows (pair.stage.pf_*), read through ink_one_rows::pf_policy().
    static inline one_stage::PfPolicy pf_policy() { return ink_one_rows::pf_policy(); }
    cudaStream_t pf_dma_st = nullptr;
    cudaEvent_t  pf_ev_dma[2] = {};
    cudaEvent_t  pf_ev_done[2] = {};
    InkExpertDev* d_pf_exp_tmp[2] = {};
    InkExpertDev* h_pf_exp_pin[2] = {};
    bool pf_buf_busy[2] = {false, false};
    // ==== ink/t1stage (lever T1STAGE, class A; unit wf28 ctx, desk/inkling2/wf28/ctx/DESIGN.md) ==================================
    // Tier 1 (E2 with INK_E2_PIN=1) and INK_T1STAGE=k: two card stage buffers, a DMA stream, the chunk tables, the masked resident
    // tables and the pick buffer. t1s_get() makes them at the first read chunk that needs them, only if the free VRAM keeps the E2
    // floor after them; t1s_free() frees them (InkE2::promote, when no tier-1 expert is left).
    static constexpr int kT1sMaxPairs = 4096 * kInkTopK;   // the most (token, slot) pairs of one call in the pick buffer
    bool          t1s_ready = false;
    bool          t1s_noroom_said = false;
    uint8_t*      t1s_stage[2] = {};
    OneCardStage  t1s_core;   // one/wp4b: the card stage buffers through the one stage engine (t1s_stage keeps their addresses)
    size_t        t1s_bytes = 0;
    cudaStream_t  t1s_st = nullptr;
    cudaEvent_t   t1s_ev_dma[2] = {};
    cudaEvent_t   t1s_ev_done[2] = {};
    bool          t1s_busy[2] = {false, false};
    InkExpertDev* t1s_exp_dev[2] = {};      // the chunk tables [128] on the card
    InkExpertDev* t1s_exp_pin[2] = {};      // their pinned host sources
    InkExpertDev* t1s_t0_dev = nullptr;     // the masked resident tables [24 x 128] on the card
    InkExpertDev* t1s_t0_pin = nullptr;     // their pinned host sources
    int32_t*      t1s_idx_pin = nullptr;    // the picks of one call [kT1sMaxPairs]
    long long     t1s_calls = 0, t1s_staged = 0, t1s_copied_b = 0;
    long long     t1s_fail_gen = -1;        // the tier-1 expert count at the last refusal: no new try until it changes (Neon 002 bug 2)
    // ==== ink/t1r1 v2 (lever T1R1, class A; lane wf29-lr LONG-READ-V16.md): early tier-1 DMA + a 64-slot pinned descriptor ring ====
    static constexpr int kT1r1Ring = 64;
    using T1r1Chunk = one_stage::Chunk;   // U9: the chunks of T1R1 are the chunks of the core rule (one_stage::chunk)
    bool          t1r1_ready = false;
    InkExpertDev* t1r1_exp_ring = nullptr;                  // [kT1r1Ring x 128] pinned host descriptor ring (128 KiB, 0 B card; sizeof(InkExpertDev) = 16)
    cudaEvent_t   t1r1_ev_copy[kT1r1Ring] = {};             // the copy of each ring slot (on t1s_st)
    bool          t1r1_ring_armed[kT1r1Ring] = {};
    uint64_t      t1r1_ring_pos = 0;
    cudaEvent_t   t1r1_ev_t0[kInkPhysLayers] = {};          // the copy of t1s_t0_pin[ip] to t1s_t0_dev[ip] (on st)
    bool          t1r1_t0_armed[kInkPhysLayers] = {};
    bool          t1r1_t0_valid[kInkPhysLayers] = {};       // t1s_t0_pin[ip] holds the table that was last sent to t1s_t0_dev[ip]
    int           t1r1_prefetched_ip = -1;
    int           t1r1_early_n = 0;
    std::vector<T1r1Chunk> t1r1_chunks;
    std::vector<int>       t1r1_staged;
    long long     t1r1_calls = 0, t1r1_early_chunks = 0;
    void t1r1_release_ring() noexcept {   // ink/t1r1: frees the host descriptor ring and the events only
        for (int i = 0; i < kT1r1Ring; ++i) {
            if (t1r1_ev_copy[i]) cudaEventDestroy(t1r1_ev_copy[i]);
            t1r1_ev_copy[i] = nullptr;
            t1r1_ring_armed[i] = false;
        }
        for (int ip = 0; ip < kInkPhysLayers; ++ip) {
            if (t1r1_ev_t0[ip]) cudaEventDestroy(t1r1_ev_t0[ip]);
            t1r1_ev_t0[ip] = nullptr;
            t1r1_t0_armed[ip] = false;
            t1r1_t0_valid[ip] = false;
        }
        if (t1r1_exp_ring) cudaFreeHost(t1r1_exp_ring);
        t1r1_exp_ring = nullptr;
        t1r1_ring_pos = 0;
        t1r1_prefetched_ip = -1;
        t1r1_early_n = 0;
        t1r1_chunks.clear();
        t1r1_staged.clear();
        t1r1_ready = false;
    }
    void t1r1_issue_chunk(size_t ci, int buf, int ip, const InkExpertDev* host_tab) {   // ink/t1r1: the copy of chunk ci into stage buf
        // the card waits (not the host) for the last dispatch from buf. t1s_busy[buf] stays true (defensive only: the parent
        // path syncs st before it writes t1s_exp_pin[buf], ink_hybrid.cuh:2214, so the clear of version 1 was not a race)
        if (t1s_busy[buf]) INK_CK(cudaStreamWaitEvent(t1s_st, t1s_ev_done[buf], 0));
        const int slot = static_cast<int>(t1r1_ring_pos++ & static_cast<uint64_t>(kT1r1Ring - 1));
        if (t1r1_ring_armed[slot]) {   // the only host wait: a ring slot whose last copy is not done (64 copies ahead)
            INK_CK(cudaEventSynchronize(t1r1_ev_copy[slot]));
            t1r1_ring_armed[slot] = false;
        }
        const size_t kb = static_cast<size_t>(ip) * kInkExperts;
        const auto& ch = t1r1_chunks[ci];
        InkExpertDev* h = t1r1_exp_ring + static_cast<size_t>(slot) * kInkExperts;
        for (int e = 0; e < kInkExperts; ++e) { h[e] = host_tab[e]; h[e].tier = 2; }
        for (size_t i = 0; i < ch.eids.size(); ++i) {
            const int e = ch.eids[i];
            const auto& hm = host_meta[kb + static_cast<size_t>(e)];
            h[e].body_off = static_cast<uint64_t>(ch.offs[i]);
            h[e].tier = 0;
            INK_CK(cudaMemcpyAsync(t1s_stage[buf] + ch.offs[i], hm.body, hm.body_bytes, cudaMemcpyHostToDevice, t1s_st));
            t1s_copied_b += static_cast<long long>(hm.body_bytes);
        }
        INK_CK(cudaMemcpyAsync(t1s_exp_dev[buf], h, static_cast<size_t>(kInkExperts) * sizeof(InkExpertDev), cudaMemcpyHostToDevice, t1s_st));
        INK_CK(cudaEventRecord(t1r1_ev_copy[slot], t1s_st));
        t1r1_ring_armed[slot] = true;
        INK_CK(cudaEventRecord(t1s_ev_dma[buf], t1s_st));
    }
    void t1r1_prefetch(int ip, const InkExpertDev* host_tab) {   // ink/t1r1: run_visit entry, before attention
        t1r1_prefetched_ip = -1;
        t1r1_early_n = 0;
        t1r1_chunks.clear();
        t1r1_staged.clear();
        if (!t1s_ready || !t1r1_ready || ip < 0 || ip >= kInkPhysLayers) return;
        const size_t kb = static_cast<size_t>(ip) * kInkExperts;
        if (kb + kInkExperts > host_meta.size() || kb + kInkExperts > e2_tier.size()) return;
        for (int e = 0; e < kInkExperts; ++e) {   // every tier-1 expert of the layer (at M >= 256 nearly all have picks)
            const size_t key = kb + static_cast<size_t>(e);
            if (host_tab[e].tier != 1 || e2_tier[key] != 1) continue;
            const auto& hm = host_meta[key];
            if (hm.body == nullptr || ((static_cast<size_t>(hm.body_bytes) + 255ull) & ~255ull) > t1s_bytes) continue;
            t1r1_staged.push_back(e);
        }
        if (t1r1_staged.empty()) return;
        size_t bb1[kInkExperts] = {};
        for (const int e : t1r1_staged) bb1[e] = static_cast<size_t>(host_meta[kb + static_cast<size_t>(e)].body_bytes);
        one_stage::chunk(t1r1_staged, bb1, t1s_bytes, t1r1_chunks);   // U9: the chunk rule of the core (no cap), as the parent loop
        const int ne = (t1r1_chunks.size() >= 2) ? 2 : 1;
        for (int c = 0; c < ne; ++c) t1r1_issue_chunk(static_cast<size_t>(c), c, ip, host_tab);
        t1r1_early_n = ne;
        t1r1_early_chunks += ne;
        t1r1_prefetched_ip = ip;
    }
    static size_t t1s_size(size_t max_exp_bytes) noexcept {
        return one_stage::slot_bytes(max_exp_bytes, static_cast<size_t>(16ull << 20));   // one/wp4e: the plan of the core (same text: pad256, floor 16 MiB)
    }
    static size_t t1s_need(size_t max_exp_bytes) noexcept {   // the card bytes of t1s_get: 2 stage buffers + 2 chunk tables + 24 x 128 table
        return 2 * t1s_size(max_exp_bytes) + 2 * static_cast<size_t>(kInkExperts) * sizeof(InkExpertDev) +
               static_cast<size_t>(kInkPhysLayers) * kInkExperts * sizeof(InkExpertDev);
    }
    void t1s_release() noexcept {   // frees every part that exists (also after a part failed to allocate)
        if (t1s_st) (void)cudaStreamSynchronize(t1s_st);
        for (int b = 0; b < 2; ++b) {
            t1s_core.release_one(b);   // one/wp4b: cudaFree through the one stage engine
            if (t1s_exp_dev[b]) cudaFree(t1s_exp_dev[b]);
            if (t1s_exp_pin[b]) cudaFreeHost(t1s_exp_pin[b]);
            if (t1s_ev_dma[b]) cudaEventDestroy(t1s_ev_dma[b]);
            if (t1s_ev_done[b]) cudaEventDestroy(t1s_ev_done[b]);
            t1s_stage[b] = nullptr; t1s_exp_dev[b] = nullptr; t1s_exp_pin[b] = nullptr;
            t1s_ev_dma[b] = nullptr; t1s_ev_done[b] = nullptr; t1s_busy[b] = false;
        }
        if (t1s_t0_dev) cudaFree(t1s_t0_dev);
        if (t1s_t0_pin) cudaFreeHost(t1s_t0_pin);
        if (t1s_idx_pin) cudaFreeHost(t1s_idx_pin);
        if (t1s_st) cudaStreamDestroy(t1s_st);
        t1s_t0_dev = nullptr; t1s_t0_pin = nullptr; t1s_idx_pin = nullptr; t1s_st = nullptr;
        t1r1_release_ring();   // ink/t1r1
        t1s_bytes = 0;
        t1s_ready = false;
        (void)cudaGetLastError();
    }
    void t1s_free() noexcept {
        if (!t1s_ready) return;
        t1s_release();
        std::fprintf(stderr, "[ink-t1stage] {\"v\":1,\"seq\":2,\"tp\":\"FREE\",\"calls\":%lld,\"staged\":%lld,\"copied_mib\":%.1f}\n",
                     t1s_calls, t1s_staged, static_cast<double>(t1s_copied_b) / 1048576.0);
    }
    bool t1s_get(size_t max_exp_bytes, long long gen) noexcept {   // gen: the tier-1 expert count now
        if (t1s_ready) return true;
        if (gen == t1s_fail_gen) return false;   // refused at this placement: no VRAM query on each layer call
        const size_t sb = t1s_size(max_exp_bytes);
        const size_t tab_b = static_cast<size_t>(kInkPhysLayers) * kInkExperts * sizeof(InkExpertDev);
        const size_t need = t1s_need(max_exp_bytes);
        size_t vf = 0, vt = 0;
        if (cudaMemGetInfo(&vf, &vt) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        const long long floor_b = ink_one_rows::floor_bytes();
        bool ok = static_cast<long long>(vf) >= static_cast<long long>(need) + floor_b;
        for (int b = 0; b < 2 && ok; ++b) {
            ok = ok && t1s_core.alloc_one(b, sb, t1s_stage[b]);   // one/wp4b: cudaMalloc through the one stage engine, same order
            ok = ok && cudaMalloc(&t1s_exp_dev[b], static_cast<size_t>(kInkExperts) * sizeof(InkExpertDev)) == cudaSuccess;
            ok = ok && cudaHostAlloc(&t1s_exp_pin[b], static_cast<size_t>(kInkExperts) * sizeof(InkExpertDev), cudaHostAllocDefault) == cudaSuccess;
            ok = ok && cudaEventCreateWithFlags(&t1s_ev_dma[b], cudaEventDisableTiming) == cudaSuccess;
            ok = ok && cudaEventCreateWithFlags(&t1s_ev_done[b], cudaEventDisableTiming) == cudaSuccess;
        }
        ok = ok && cudaMalloc(&t1s_t0_dev, tab_b) == cudaSuccess;
        ok = ok && cudaHostAlloc(&t1s_t0_pin, tab_b, cudaHostAllocDefault) == cudaSuccess;
        ok = ok && cudaHostAlloc(&t1s_idx_pin, static_cast<size_t>(kT1sMaxPairs) * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess;
        ok = ok && cudaStreamCreateWithFlags(&t1s_st, cudaStreamNonBlocking) == cudaSuccess;
        if (!ok) {
            t1s_release();
            t1s_fail_gen = gen;
            if (!t1s_noroom_said) {
                t1s_noroom_said = true;
                std::fprintf(stderr, "[ink-t1stage] {\"v\":1,\"seq\":1,\"tp\":\"NOROOM\",\"free_mib\":%.1f,\"need_mib\":%.1f,\"floor_mib\":%.1f}\n",
                             static_cast<double>(vf) / 1048576.0, static_cast<double>(need) / 1048576.0, static_cast<double>(floor_b) / 1048576.0);
            }
            return false;
        }
        if (ink_trace::t1r1_on()) {   // ink/t1r1: host-only 64-slot descriptor ring + events (0 B card; on a host failure: the parent T1STAGE)
            bool r1ok = cudaHostAlloc(&t1r1_exp_ring, static_cast<size_t>(kT1r1Ring) * kInkExperts * sizeof(InkExpertDev), cudaHostAllocDefault) == cudaSuccess;
            for (int i = 0; i < kT1r1Ring && r1ok; ++i)
                r1ok = r1ok && cudaEventCreateWithFlags(&t1r1_ev_copy[i], cudaEventDisableTiming) == cudaSuccess;
            for (int ip = 0; ip < kInkPhysLayers && r1ok; ++ip)
                r1ok = r1ok && cudaEventCreateWithFlags(&t1r1_ev_t0[ip], cudaEventDisableTiming) == cudaSuccess;
            if (r1ok) t1r1_ready = true;
            else { t1r1_release_ring(); (void)cudaGetLastError(); }
        }
        t1s_bytes = sb;
        t1s_ready = true;
        return true;
    }

    // Spin-wait worker threads (shared by M=1 doorbell AND M=2..16 expert-grouped verify — ZERO std::thread spawns!)
    struct CpuVerifyGroup {
        int eid = 0;
        int count = 0;
        int pids[16] = {};
        int out_slots[16] = {};
    };
    std::atomic<bool> stop_flag{false};
    std::atomic<uint32_t> work_gen{0};   // the epoch of the pool jobs: it grows before each parallel batch; the L3 prefetch stops when it changes
    int cur_layer = 0, cur_nj = 0, cur_ng = 0;
    int cur_slot_k[kInkTopK] = {}, cur_eid[kInkTopK] = {};
    int cur_cold_slot[kInkTopK] = {-1,-1,-1,-1,-1,-1,-1,-1};
    const uint8_t* cur_cold_ptr[kInkTopK] = {};
    float cur_x[kInkHidden] = {};
    CpuVerifyGroup verify_groups[kInkExperts];
    std::unique_ptr<::strata::one::lane::pool::Pool> lpool;   // U-B3a-2 (R09): the core pool (n_threads - 1 workers; the master or the caller helps in Pool::run)
    std::thread pf_thr;   // the L3 prefetch thread (STRATA_L3_PF)
    std::thread master_thr;
    int n_threads = 0;
#include "../cpuk/cpuk_pool_members.inc"   // WP6: the CPUK v3 block, moved with its bytes (engine/src/inkling2/cpuk/)

    // U6 (INK-TOKEN): a cold read that failed (no body, no slot, a wait that did not finish) is a FAULT of the step, not a silent zero (FABLE-LEVER-GAPS: the CPU path gave 0 and went on). The core counts
    // it (one_pxc::fault_note: one FAULT line and the count; the backend fails the step). The rows are written with 0 so that no byte is undefined; the step result is not valid.
    static void cold_fault_zero(float* const* ys, int n) noexcept {
        ::one_pxc::fault_note("a cold expert read failed on the CPU group: the step result is not valid");
        for (int k = 0; k < n; ++k) std::memset(ys[k], 0, (size_t)kInkHidden * sizeof(float));
    }
    static void cold_fault_zero(float* y) noexcept { float* const one[1] = {y}; cold_fault_zero(one, 1); }

    void eval_verify_group(int gi) noexcept {
        const auto& grp = verify_groups[gi];
        const int key = cur_layer * n_experts + grp.eid;
        const auto& hm = host_meta[key];
        const float* xs[16];
        float* ys[16];
        for (int k = 0; k < grp.count; ++k) {
            const int pid = grp.pids[k];
            const int m   = pid / kInkTopK;
            const int os  = grp.out_slots[k];
            h_v_p[os] = pid;
            xs[k] = h_v_x + (size_t)m * kInkHidden;
            ys[k] = h_v_y + (size_t)os * kInkHidden;
        }
        if (hm.body != nullptr) {
            host_eval::eval_expert_batch_f32_h(hm, xs, ys, grp.count);
        } else if (hm.cold_ssd && cold_store) {
            int cslot = -1;
            const uint64_t g_now = step_gen.load(std::memory_order_relaxed);
            const uint8_t* cptr = cold_store->demand_begin(key, cur_layer, g_now, cslot);
            if (cptr && cslot >= 0) {
                struct DwCtx { ink2::InkColdStore* cs; int slot; };
                DwCtx ctx{cold_store.get(), cslot};
                auto dw_cb = +[](void* p) {
                    auto* c = static_cast<DwCtx*>(p);
                    c->cs->wait_down(c->slot);
                };
                if (cold_store->wait_gate_up(cslot)) {
                    host_eval::eval_expert_batch_f32_h(hm, xs, ys, grp.count, cptr, dw_cb, &ctx);
                } else {
                    cold_fault_zero(ys, grp.count);
                }
                cold_store->unpin_slot(cslot);
            } else {
                cold_fault_zero(ys, grp.count);
            }
        } else {
            cold_fault_zero(ys, grp.count);
        }
    }

    void run_verify_groups(int layer, int ng) noexcept {
        if (ng <= 0) return;
        if (cpuk_on && cpuk_groups(layer, ng)) return;   // ink/cpuk: the pairs in row chunks on all pool threads
        cur_layer = layer;
        cur_ng = ng;
        pool_run(ng, [this](int gi) { eval_verify_group(gi); });   // U-B3a-2 (R09): the core pool runs the groups
    }

    void eval_doorbell_job(int j) noexcept {
        const int key = cur_layer * n_experts + cur_eid[j];
        const auto& hm = host_meta[key];
        float* ydst = const_cast<float*>(h_bell->y[cur_slot_k[j]]);
        if (hm.body != nullptr) {
            host_eval::eval_expert_f32_h(hm, cur_x, ydst);
        } else if (hm.cold_ssd && cold_store && cur_cold_slot[j] >= 0 && cur_cold_ptr[j] != nullptr) {
            struct DwCtx { ink2::InkColdStore* cs; int slot; };
            DwCtx ctx{cold_store.get(), cur_cold_slot[j]};
            auto dw_cb = +[](void* p) {
                auto* c = static_cast<DwCtx*>(p);
                c->cs->wait_down(c->slot);
            };
            if (cold_store->wait_gate_up(cur_cold_slot[j])) {
                host_eval::eval_expert_f32_h(hm, cur_x, ydst, cur_cold_ptr[j], dw_cb, &ctx);
            } else {
                cold_fault_zero(ydst);
            }
        } else {
            cold_fault_zero(ydst);
        }
    }

    // U-B3a-2 (R09): n jobs on the core pool (the caller helps). One job, or no pool: the caller runs them in order. One caller at a time, as the parent pool.
    template <class F>
    void pool_run(int n, F&& f) {
        if (n <= 0) return;
        if (!lpool || n <= 1) {
            for (int j = 0; j < n; ++j) f(j);
            return;
        }
        work_gen.fetch_add(1, std::memory_order_seq_cst);
        const std::function<void(int)> fn = [&f](int j) { f(j); };
        lpool->run(n, fn);
    }

    void stop_pool_threads() {
        stop_flag.store(true, std::memory_order_release);
        work_gen.fetch_add(1, std::memory_order_release);
        if (master_thr.joinable()) master_thr.join();
        if (pf_thr.joinable()) pf_thr.join();
        lpool.reset();
    }

    void start_workers(int num_threads = 0) {
        if (active) return;
        const int hw = ink_logical_cpus();
        { const int one_thr = (ink_trace::cpuk() ? ::strata::one::lane::resolve_threads(num_threads) : num_threads); n_threads = (one_thr > 0) ? one_thr : ::strata::one::lane::default_threads(hw); }   // U-B3a-2 (R09): the default count is the core rule one_lane_env.hpp default_threads. WP6b: the one thread rule (--cpu-threads or STRATA_ONE_LANE_THREADS; both with other values = exit 2); U9d: only with the lane switch, lane unset = the parent line (option only: no env, no conflict check)
        // U6 part 1: ink/cpuk fix 1, with the lane switch on or off: warm ALL host tables on the caller thread before the workers start (they are thread-safe statics; this moves the cost only)
        (void)host_eval::e4m3_lut_h(); (void)host_eval::ue8m0_lut_h(); (void)host_eval::s15_trit_lut_h(); (void)host_eval::cpuk_half_lut_h();
        cpuk_on = ink_trace::cpuk() && host_avx2::available();   // ink/cpuk
        host_avx2::cpuk_set(cpuk_on);   // ink/cpuk
        if (cpuk_on) {   // ink/cpuk
            host_eval::one_lane_ink::ensure(n_threads);   // WP6b: rows registered, the one lane made (no pool of this class for the CPUK picks)
            ink_trace::cpuk_ran(n_threads);
        }
        if (const char* e = std::getenv("STRATA_L3_PF")) l3_pf_enabled = (e[0] != '0');
        if (const char* e = std::getenv("STRATA_INK_DEC_PCIE_SHARE")) dec_pcie_share = std::max(0.0, std::min(1.0, std::atof(e)));
        INK_CK(cudaHostAlloc(&h_bell, sizeof(InkMappedDoorbell), cudaHostAllocMapped));
        std::memset(h_bell, 0, sizeof(InkMappedDoorbell));
        INK_CK(cudaHostGetDevicePointer(&d_bell, h_bell, 0));
        d_seq     = dalloc<uint32_t>(1);
        d_cur_seq = dalloc<uint32_t>(1);
        INK_CK(cudaMemset(d_seq, 0, 4));
        INK_CK(cudaMemset(d_cur_seq, 0, 4));
        h_v_x   = halloc_pinned<float>(16 * kInkHidden);
        h_v_y   = halloc_pinned<float>(16 * kInkTopK * kInkHidden);
        h_v_p   = halloc_pinned<int32_t>(16 * kInkTopK);
        h_v_idx = halloc_pinned<int32_t>(16 * kInkTopK);
        d_v_y   = dalloc<float>(16 * kInkTopK * kInkHidden);
        d_v_p   = dalloc<int32_t>(16 * kInkTopK);

        d_use_cnt   = dalloc<float>(n_layers * n_experts);
        d_want_keys = dalloc<int32_t>(64);
        d_n_want    = dalloc<int32_t>(1);
        INK_CK(cudaMemset(d_use_cnt, 0, (size_t)n_layers * n_experts * 4));
        INK_CK(cudaMemset(d_n_want, 0, 4));
        INK_CK(cudaStreamCreateWithFlags(&promo_st, cudaStreamNonBlocking));
        INK_CK(cudaStreamCreateWithFlags(&pf_dma_st, cudaStreamNonBlocking));
        for (int b = 0; b < 2; ++b) {
            INK_CK(cudaEventCreateWithFlags(&pf_ev_dma[b], cudaEventDisableTiming));
            INK_CK(cudaEventCreateWithFlags(&pf_ev_done[b], cudaEventDisableTiming));
            d_pf_exp_tmp[b] = dalloc<InkExpertDev>(kInkExperts);
            h_pf_exp_pin[b] = halloc_pinned<InkExpertDev>(kInkExperts);
            pf_buf_busy[b]  = false;
        }

        // U-B3a-2 (R09, B0-10): the worker pool is the core pool (one_lane_pool.hpp, class Pool): start, wake, spin, sleep and stop are the core text. The doorbell jobs and
        // the verify groups go through Pool::run (pool_run). The L3 prefetch of the idle workers has its own thread (pf_thr), because Pool has one batch at a time.
        if (ink_trace::cpuk()) {   // WP6d: ink/cpuk fix 2 only with the lane switch; unset = the parent line in the else branch
            // ink/cpuk fix 2: reset ALL pool counters before spawning workers so e2_stop_pool()->start_workers() never fires a phantom round
            stop_flag.store(false, std::memory_order_seq_cst);
            work_gen.store(0u, std::memory_order_seq_cst);
            pf_gen.store(0u, std::memory_order_seq_cst);
            cur_nj = 0; cur_ng = 0;
        } else {
        stop_flag.store(false, std::memory_order_relaxed);
        }
        lpool.reset();
        if (n_threads > 1) lpool.reset(new ::strata::one::lane::pool::Pool(n_threads - 1, std::vector<int>(), ::strata::one::lane::pool::lane_spin_us(80000)));   // 80 ms spin before sleep: the parent worker rule (dt > 80), as data of lane_spin_us
        if (l3_pf_enabled) {
            pf_thr = std::thread([this]() {
                const bool ink_v3 = ink_trace::cpuk();   // WP6d: the lane switch, read once for this thread
                uint32_t pf_seen = 0;
                while (!stop_flag.load(std::memory_order_relaxed)) {
                    const uint32_t pg = pf_gen.load(std::memory_order_acquire);
                    if (pg != pf_seen && (!ink_v3 || (pg & 1u) == 0u)) {   // WP6d: ink/cpuk fix 4 (the reader takes a stable even snapshot) only with the lane switch
                        const uint32_t wg = work_gen.load(std::memory_order_acquire);   // the epoch of the pool jobs: a new job stops this prefetch
                        const int pl = pf_layer, pn = std::min(pf_n, 32);
                        int32_t loc_eids[32];
                        for (int i = 0; i < pn; ++i) loc_eids[i] = pf_eids[i];
                        if (ink_v3) {
                            std::atomic_thread_fence(std::memory_order_acquire);
                            if (pf_gen.load(std::memory_order_acquire) != pg) continue;
                        }
                        pf_seen = pg;
                        for (int i = 0; i < pn; ++i) {
                            if (work_gen.load(std::memory_order_acquire) != wg || stop_flag.load(std::memory_order_relaxed)) break;
                            const int key = pl * n_experts + loc_eids[i];
                            if (key >= 0 && key < (int)host_meta.size() && host_meta[key].body) {
                                const char* ptr = reinterpret_cast<const char*>(host_meta[key].body);
                                const size_t len = host_meta[key].body_bytes;
                                for (size_t o = 0; o < len; o += 64) {
                                    if ((o & 16383u) == 0 && work_gen.load(std::memory_order_acquire) != wg) break;
#if defined(__GNUC__) || defined(__clang__)
                                    __builtin_prefetch(ptr + o, 0, 2);
#endif
                                }
                            }
                        }
                        continue;
                    }
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
            });
        }
        master_thr = std::thread([this]() {
            uint32_t seen = 0;
            auto last_t = std::chrono::steady_clock::now();
            while (!stop_flag.load(std::memory_order_relaxed)) {
#if defined(__GNUC__) || defined(__clang__)
                const uint32_t seq = __atomic_load_n(&h_bell->ring, __ATOMIC_ACQUIRE);   // U6 part 1: ink/cpuk fix 3 (atomic acquire load), with the lane switch on or off
#else
                const uint32_t seq = h_bell->ring;
#endif
                if (seq == seen) {
                    auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - last_t).count();
                    if (dt > 15) std::this_thread::sleep_for(std::chrono::microseconds(100));
                    else std::this_thread::yield();
                    continue;
                }
                seen = seq;
                const double ink_h1_t0 = ink_trace::on() ? ink_trace::now_ms() : 0.0;   // ink/h1: the CPU pool's job starts
                std::atomic_thread_fence(std::memory_order_acquire);
                cur_layer = h_bell->layer;
                cur_nj    = std::min((int)h_bell->n_jobs, kInkTopK);
                const uint64_t g_now = step_gen.load(std::memory_order_relaxed);
                for (int j = 0; j < cur_nj; ++j) {
                    cur_slot_k[j]    = h_bell->slot_k[j];
                    cur_eid[j]       = h_bell->expert_id[j];
                    cur_cold_slot[j] = -1;
                    cur_cold_ptr[j]  = nullptr;
                    const int key = cur_layer * n_experts + cur_eid[j];
                    if (cold_store && host_meta[key].cold_ssd && !host_meta[key].body) {
                        cur_cold_ptr[j] = cold_store->demand_begin(key, cur_layer, g_now, cur_cold_slot[j]);
                    }
                }
                std::memcpy(cur_x, const_cast<const float*>(h_bell->x), kInkHidden * sizeof(float));
                const bool ink_cpuk_done = cpuk_on && cpuk_ring();   // ink/cpuk: the ring in row chunks on all pool threads
                if (!ink_cpuk_done) {   // ink/cpuk: the parent plan (one thread a pick), unchanged
                pool_run(cur_nj, [this](int j) { eval_doorbell_job(j); });   // U-B3a-2 (R09): the core pool runs the picks (each pick writes its own output)
                }   // ink/cpuk
                if (cold_store) {
                    for (int j = 0; j < cur_nj; ++j) {
                        if (cur_cold_slot[j] >= 0) {
                            cold_store->unpin_slot(cur_cold_slot[j]);
                            cur_cold_slot[j] = -1;
                        }
                    }
                }
                if (ink_trace::on()) {   // ink/h1: one ring = cur_nj host picks of one M = 1 visit (before the ack: the step's sync orders it)
                    long long b = 0;
                    for (int j = 0; j < cur_nj; ++j) b += host_meta[cur_layer * n_experts + cur_eid[j]].body_bytes;
                    const long long ns = ink_trace::H1Acc::ns_since(ink_h1_t0);
                    ink_trace::H1Acc::add(h1.rings, 1);
                    ink_trace::H1Acc::add(h1.t2, cur_nj);
                    ink_trace::H1Acc::add(h1.t2_uniq, cur_nj);
                    ink_trace::H1Acc::add(h1.cpu_body_b, b);
                    ink_trace::H1Acc::add(h1.act_b, (long long)(1 + cur_nj) * kInkHidden * (long long)sizeof(float));   // x down, y up
                    ink_trace::H1Acc::add(h1.cpu_ns, ns);
                    ink_trace::H1Acc::hi(h1.cpu_ns_max, ns);
                }
                std::atomic_thread_fence(std::memory_order_seq_cst);
#if defined(__GNUC__) || defined(__clang__)
                __atomic_store_n(&h_bell->ack, seq, __ATOMIC_RELEASE);   // U6 part 1: ink/cpuk fix 3 (atomic release store), with the lane switch on or off
#else
                h_bell->ack = seq;
#endif
                last_t = std::chrono::steady_clock::now();
            }
        });
        active = true;
    }

    // #6617: Allocate the 2 ping-pong prefill staging buffers BEFORE d_sec4 and the host pinned arena!
    // Without them, multi-token MoE cannot stream host experts over PCIe; try full size then 16 MiB minimum.
    // U9: the size rule (32..64 MiB, at least 1 expert) is one_stage::pf_tries of the core, the 2 buffers are OneCardStage::alloc_pair of the core.
    bool pf_open(size_t max_exp_bytes) {
        if (d_pf_stage[0]) return true;
        size_t tries[2];
        const int n = one_stage::pf_tries(max_exp_bytes, pf_policy(), tries);
        if (!pf_core.alloc_pair(tries, n)) {
            pf_stage_bytes = 0;
            return false;
        }
        d_pf_stage[0] = pf_core.buf[0];
        d_pf_stage[1] = pf_core.buf[1];
        pf_stage_bytes = pf_core.bytes;
        return true;
    }
    void pf_stage_free() noexcept {   // U9: cudaFree through the core stage object
        pf_core.release_one(0);
        pf_core.release_one(1);
        d_pf_stage[0] = d_pf_stage[1] = nullptr;
        pf_stage_bytes = 0;
    }

    // Allocate ping-pong prefill streaming buffers (unless pf_open already did) + optional dynamic decode promotion ring!
    void alloc_staging(size_t max_exp_bytes, size_t vram_avail) {
        if (!active) return;
        const size_t align_b = (max_exp_bytes + 255ull) & ~255ull;
        promo_slot_bytes = align_b;
        // Reserve 2 x 16..64 MiB ping-pong staging buffers for ultra-fast prefill DMA streaming!
        if (!d_pf_stage[0] && vram_avail > (48ull << 20)) {
            const size_t max_each = (vram_avail - (16ull << 20)) / 2;
            const size_t one = one_stage::pf_slot_bytes(max_exp_bytes, pf_policy(), max_each);   // U9: the size rule is the core's
            if (!pf_core.alloc_pair(&one, 1)) INK_CK(cudaErrorMemoryAllocation);    // the parent: INK_CK(cudaMalloc(...)) stopped with the error
            d_pf_stage[0] = pf_core.buf[0];
            d_pf_stage[1] = pf_core.buf[1];
            pf_stage_bytes = pf_core.bytes;
            vram_avail -= 2 * pf_stage_bytes;
        }
        if (d_pf_stage[0] && !sec4_is_pinned && !h_pf_bounce[0]) {
            for (int b = 0; b < 2; ++b) {
                if (cudaHostAlloc(&h_pf_bounce[b], pf_stage_bytes, cudaHostAllocDefault) != cudaSuccess) {
                    (void)cudaGetLastError();
                    h_pf_bounce[b] = nullptr;
                }
            }
        }
        // Remaining spare VRAM (> 256 MiB headroom) becomes dynamic decayed-frequency promotion ring!
        if (vram_avail > (320ull << 20) && align_b > 0 && !ink_trace::promo_off()) {   // ink/e2: INK_PROMO=0 keeps the ring off
            const size_t ring_bytes = std::min<size_t>(256ull << 20, vram_avail - (256ull << 20));
            n_promo_slots = (int)(ring_bytes / align_b);
            if (n_promo_slots >= 4) {
                INK_CK(cudaMalloc(&d_promo_pool, (size_t)n_promo_slots * align_b));
                if (!sec4_is_pinned) {
                    if (cudaHostAlloc(&h_promo_stg, align_b, cudaHostAllocDefault) != cudaSuccess) {
                        (void)cudaGetLastError();
                        h_promo_stg = nullptr;
                    }
                }
                promo_owner.assign(n_promo_slots, -1);
                key_to_slot.assign(n_layers * n_experts, -1);
            } else {
                n_promo_slots = 0;
            }
        }
    }

    // Periodic decayed-frequency promotion: avoids per-token cudaStreamSynchronize stalls!
    // Fast warmup during first 32 steps (every 4 tokens, up to 16 swaps), then steady-state every 16 tokens (up to 4 swaps).
    void step_promote(uint8_t* d_sec4, InkExpertDev* const d_experts[24], cudaStream_t main_st) {
        if (!active || n_promo_slots <= 0) return;
        const uint32_t stp = ++promo_step;
        const bool in_warmup = (stp <= 32u);
        const uint32_t period = in_warmup ? 4u : 16u;
        if ((stp % period) != 0u) return;
        int32_t nw = 0;
        INK_CK(cudaMemcpyAsync(&nw, d_n_want, 4, cudaMemcpyDeviceToHost, main_st));
        INK_CK(cudaStreamSynchronize(main_st));
        const double ink_h1_t0 = ink_trace::on() ? ink_trace::now_ms() : 0.0;   // ink/h1: the check's own time starts here
        if (nw <= 0) {
            k_ink_decay_use_cnt<<<(n_layers * n_experts + 255) / 256, 256, 0, main_st>>>(d_use_cnt, n_layers * n_experts, 0.94f);
            if (ink_trace::on()) ink_h1_check(0, ink_h1_t0, (long long)sizeof(int32_t));   // ink/h1
            return;
        }
        int32_t wants[64];
        const int n_take = std::min(nw, 64);
        INK_CK(cudaMemcpy(wants, d_want_keys, (size_t)n_take * 4, cudaMemcpyDeviceToHost));
        INK_CK(cudaMemsetAsync(d_n_want, 0, 4, main_st));

        std::vector<float> h_cnt(n_layers * n_experts);
        INK_CK(cudaMemcpy(h_cnt.data(), d_use_cnt, h_cnt.size() * 4, cudaMemcpyDeviceToHost));
        if (ink_trace::cpuk()) std::sort(wants, wants + n_take, [&](int a, int b) { return (h_cnt[a] != h_cnt[b]) ? (h_cnt[a] > h_cnt[b]) : (a < b); });   // WP6d: ink/cpuk fix 5 (tie-break) only with the lane switch
        else std::sort(wants, wants + n_take, [&](int a, int b) { return h_cnt[a] > h_cnt[b]; });

        const int max_swaps = in_warmup ? 16 : 4;
        int promoted = 0;
        std::vector<int> pinned_cold_slots;
        const uint64_t g_now = step_gen.fetch_add(1, std::memory_order_relaxed);
        for (int i = 0; i < n_take && promoted < max_swaps; ++i) {
            const int key = wants[i];
            if (key < 0 || key >= n_layers * n_experts) continue;
            const auto& nm = host_meta[key];
            if (!nm.body && !(nm.cold_ssd && cold_store)) continue;
            if (key_to_slot[key] >= 0) continue;
            // Pick free slot or lowest-use victim
            int victim = -1;
            float vmin = h_cnt[key];
            for (int sl = 0; sl < n_promo_slots; ++sl) {
                if (promo_owner[sl] < 0) { victim = sl; break; }
                if (h_cnt[promo_owner[sl]] < vmin) { vmin = h_cnt[promo_owner[sl]]; victim = sl; }
            }
            if (victim < 0) continue;
            const uint8_t* src_body = nm.body;
            int cold_slot = -1;
            if (!src_body && nm.cold_ssd && cold_store) {
                src_body = cold_store->demand_wait(key, key / n_experts, g_now, cold_slot);
                if (!src_body) continue;
                pinned_cold_slots.push_back(cold_slot);
            }
            const int old_key = promo_owner[victim];
            uint8_t* dst_slot = d_promo_pool + (size_t)victim * promo_slot_bytes;
            if (old_key >= 0) {
                // Full-duplex VRAM -> RAM copyback for SSD-backed evicted experts so future misses hit RAM ring!
                const auto& om = host_meta[old_key];
                if (om.cold_ssd && cold_store && h_copyback_buf && om.body_bytes <= h_copyback_bytes) {
                    INK_CK(cudaMemcpyAsync(h_copyback_buf, dst_slot, om.body_bytes, cudaMemcpyDeviceToHost, promo_st));
                    INK_CK(cudaStreamSynchronize(promo_st));
                    cold_store->insert_from_copyback(old_key, h_copyback_buf, om.body_bytes);
                    if (ink_trace::on()) ink_trace::H1Acc::add(h1.copyback_b, om.body_bytes);   // ink/h1
                }
                key_to_slot[old_key] = -1;
                if (ink_trace::on()) {   // ink/h1: a demote (its descriptor goes up)
                    ink_trace::H1Acc::add(h1.demote, 1);
                    ink_trace::H1Acc::add(h1.ctl_b, (long long)sizeof(InkExpertDev));
                }
                InkExpertDev dem{};
                dem.body_off = orig_host_off[old_key];
                dem.dn_off   = om.dn_off;
                dem.gu_code  = om.gu_code;
                dem.dn_code  = om.dn_code;
                dem.tier     = 2;
                INK_CK(cudaMemcpyAsync(&d_experts[old_key / n_experts][old_key % n_experts], &dem, sizeof(dem), cudaMemcpyHostToDevice, promo_st));
            }
            if (cold_slot < 0 && !sec4_is_pinned && h_promo_stg) {
                INK_CK(cudaStreamSynchronize(promo_st));
                std::memcpy(h_promo_stg, src_body, nm.body_bytes);
                INK_CK(cudaMemcpyAsync(dst_slot, h_promo_stg, nm.body_bytes, cudaMemcpyHostToDevice, promo_st));
            } else {
                INK_CK(cudaMemcpyAsync(dst_slot, src_body, nm.body_bytes, cudaMemcpyHostToDevice, promo_st));
            }
            InkExpertDev pro{};
            pro.body_off = (uint64_t)((intptr_t)dst_slot - (intptr_t)d_sec4);
            pro.dn_off   = nm.dn_off;
            pro.gu_code  = nm.gu_code;
            pro.dn_code  = nm.dn_code;
            pro.tier     = 0;
            INK_CK(cudaMemcpyAsync(&d_experts[key / n_experts][key % n_experts], &pro, sizeof(pro), cudaMemcpyHostToDevice, promo_st));
            promo_owner[victim] = key;
            key_to_slot[key] = victim;
            ++promoted;
            if (ink_trace::on()) {   // ink/h1: a promote (its body and its descriptor go up)
                ink_trace::H1Acc::add(h1.promote, 1);
                ink_trace::H1Acc::add(h1.promo_b, nm.body_bytes);
                ink_trace::H1Acc::add(h1.ctl_b, (long long)sizeof(InkExpertDev));
            }
        }
        if (promoted > 0) INK_CK(cudaStreamSynchronize(promo_st));
        if (cold_store) {
            for (int cs : pinned_cold_slots) cold_store->unpin_slot(cs);
        }
        if (ink_trace::on()) {   // ink/h1: the check ends (counters read: n_want, the candidates, the use counts)
            ink_h1_check(nw, ink_h1_t0, (long long)sizeof(int32_t) * (1 + n_take) + (long long)h_cnt.size() * (long long)sizeof(float));
        }
        k_ink_decay_use_cnt<<<(n_layers * n_experts + 255) / 256, 256, 0, main_st>>>(d_use_cnt, n_layers * n_experts, 0.97f);
    }

    void free_all() {
        if (active) {
            stop_pool_threads();   // U-B3a-2 (R09): the core pool and the two helper threads
            active = false;
        }
        if (t1s_ready) t1s_release();   // ink/t1stage (nothing when the stage buffers were never made)
        e2_free_arena();   // ink/e2 (nothing when E2 made no arena)
        if (::one_pxc::any_live()) ::one_pxc_g().release_mem();   // HS-3 (hot swap): the card stage of the tier-1 bodies of the old model (its slots, tables, side stream, events and host slots) goes with it; no stage live = no CUDA call. The live flag, not the switch: alloc_host does not use STRATA_ONE_PXCW (HS3-S1)
        auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fr(d_seq); fr(d_cur_seq); fr(d_use_cnt); fr(d_want_keys); fr(d_n_want);
        fr(d_promo_pool); pf_stage_free();
        fr(d_pf_exp_tmp[0]); fr(d_pf_exp_tmp[1]);
        fr(d_v_y); fr(d_v_p);
        if (::one_pxc::any_live()) ::one_pxc_exact_g().release_mem();   // U6: the exact stage of the core (nothing when the pool never armed it)
        stage_ready = false; exact_graph = false; exact_mode = false;
        fr(b1_tab_d); b1_have = false;   // one/ink7b1
        gh.destroy();   // one/a3: gh.d_y and gh.d_p map h_v_y and h_v_p, freed below; the next armed step makes them again (prepare)
        for (int b = 0; b < 2; ++b) {
            if (h_pf_exp_pin[b]) { cudaFreeHost(h_pf_exp_pin[b]); h_pf_exp_pin[b] = nullptr; }
            if (h_pf_bounce[b])  { cudaFreeHost(h_pf_bounce[b]);  h_pf_bounce[b]  = nullptr; }
        }
        if (h_promo_stg) { cudaFreeHost(h_promo_stg); h_promo_stg = nullptr; }
        if (h_v_x) { cudaFreeHost(h_v_x); h_v_x = nullptr; }
        if (h_v_y) { cudaFreeHost(h_v_y); h_v_y = nullptr; }
        if (h_v_p) { cudaFreeHost(h_v_p); h_v_p = nullptr; }
        if (h_v_idx) { cudaFreeHost(h_v_idx); h_v_idx = nullptr; }
        if (h_copyback_buf) { cudaFreeHost(h_copyback_buf); h_copyback_buf = nullptr; h_copyback_bytes = 0; }
        cold_store.reset();
        if (h_bell) { cudaFreeHost(h_bell); h_bell = nullptr; d_bell = nullptr; }
        if (h_sec4_pinned) { cudaFreeHost(h_sec4_pinned); h_sec4_pinned = nullptr; h_sec4_bytes = 0; }
        if (h_sec4_pageable) {
#ifdef _WIN32
            VirtualFree(h_sec4_pageable, 0, MEM_RELEASE);
#else
            munmap(h_sec4_pageable, h_sec4_bytes);
#endif
            h_sec4_pageable = nullptr;
            h_sec4_bytes = 0;
        }
        sec4_is_pinned = false;
        if (promo_st) { cudaStreamDestroy(promo_st); promo_st = nullptr; }
        if (pf_dma_st) { cudaStreamDestroy(pf_dma_st); pf_dma_st = nullptr; }
        for (int b = 0; b < 2; ++b) {
            if (pf_ev_dma[b])  { cudaEventDestroy(pf_ev_dma[b]);  pf_ev_dma[b] = nullptr; }
            if (pf_ev_done[b]) { cudaEventDestroy(pf_ev_done[b]); pf_ev_done[b] = nullptr; }
            pf_buf_busy[b] = false;
        }
        // ink/swapmod: reset host tables and scalar state so hybrid <-> E2 model reloads start clean
        host_meta.clear(); host_meta.shrink_to_fit();
        orig_host_off.clear(); orig_host_off.shrink_to_fit();
        e2_tier.clear(); e2_tier.shrink_to_fit();
        promo_owner.clear(); key_to_slot.clear();
        n_promo_slots = 0; promo_slot_bytes = 0; pf_stage_bytes = 0;
        ssd_only = false; promo_step = 0; pf_layer = -1; pf_n = 0;
        for (int il = 0; il < 24; ++il) prev_cpu_n[il] = 0;
        stop_flag.store(false, std::memory_order_release);
        if (ink_trace::swap_model()) {   // one/portswap F1 (b142 SWAP3 segfault): the next pool must not run a phantom round of the old model
            work_gen.store(0u, std::memory_order_seq_cst); pf_gen.store(0u, std::memory_order_seq_cst);
            cur_nj = 0; cur_ng = 0; cur_layer = 0;
        }
    }
};

__global__ void __launch_bounds__(256) k_ink_scatter_cpu_pairs(
    const float* __restrict__ src_y,       // [n_pairs, kInkHidden]
    const int32_t* __restrict__ pair_idx,  // [n_pairs]
    const float* __restrict__ topk_w,      // [M * 8]
    float* __restrict__ y_pair,            // [M * 8, kInkHidden]
    int n_pairs) {
    const int j = blockIdx.x;
    if (j >= n_pairs) return;
    const int pid = pair_idx[j];
    const float rw = topk_w[pid];
    const float4* s4 = reinterpret_cast<const float4*>(src_y + (size_t)j * kInkHidden);
    float4* d4 = reinterpret_cast<float4*>(y_pair + (size_t)pid * kInkHidden);
    for (int i = threadIdx.x; i < (kInkHidden / 4); i += 256) {
        const float4 v = s4[i];
        d4[i] = make_float4(v.x * rw, v.y * rw, v.z * rw, v.w * rw);
    }
}

// ============================================================================
// 3. Hybrid MoE Launcher: Doorbell Parallel CPU+GPU (M=1) + Simultaneous PCIe+CPU Miss-Sharing (M=2..16) + Ping-Pong DMA Streaming (M>16)!
// ============================================================================
// one/ink7b1 (Option B, stage B1): the card table of a visit in which the rule sent tier-1 experts to the CPU. The table is a copy of the layer table; the experts of the 128 bit mask get tier 2,
// so the card does not read them (the same value that a tier-2 expert has) and the CPU pairs fill their slots of y_pair.
__global__ void k_ink_b1_mask_tier2(InkExpertDev* tab, uint64_t lo, uint64_t hi) {
    const int e = static_cast<int>(threadIdx.x);
    if (e < kInkExperts) {
        const uint64_t w = e < 64 ? lo : hi;
        if ((w >> (e & 63)) & 1ull) tab[e].tier = 2;
    }
}

// CPUREP level 2: one hash a row (FNV over the 32 bit words; the 256 partial values fold in thread order: the same bits give the same hash). Written into mapped host memory, no host sync.
__global__ void k_ink_rep_hash(const float* __restrict__ p, int ncols, int rows, unsigned long long* __restrict__ out) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const unsigned* q = reinterpret_cast<const unsigned*>(p + (size_t)r * (size_t)ncols);
    unsigned long long h = 1469598103934665603ULL ^ (unsigned long long)threadIdx.x;
    for (int i = (int)threadIdx.x; i < ncols; i += (int)blockDim.x) { h ^= (unsigned long long)q[i]; h *= 1099511628211ULL; }
    __shared__ unsigned long long sh[256];
    sh[threadIdx.x] = h;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long a = 1469598103934665603ULL;
        for (int t = 0; t < 256; ++t) { a ^= sh[t]; a *= 1099511628211ULL; }
        out[r] = a;
    }
}
inline void ink_rep_dev_hash(cudaStream_t st, const char* tp, int ip, int M, const float* d, int ncols, int rows) {
    if (!ink_rep::on2() || d == nullptr || rows <= 0) return;
    unsigned long long* o = ink_rep::dev_slot(tp, ip, M, rows);
    if (o == nullptr) return;
    k_ink_rep_hash<<<rows, 256, 0, st>>>(d, ncols, rows, o);
}

#include "ink_hybrid_gh.cuh"   // one/a3 (AOT2): the host node visit of launch_ink_moe_hybrid

inline void launch_ink_moe_hybrid(
    cudaStream_t st,
    cublasHandle_t cublas,
    const uint8_t* sec4_base,
    const InkExpertDev* experts,
    const InkLayerMoeInfo& info,
    int ip,
    InkHybridEngine& hyb,
    const float* gate_w,
    const float* gate_b,
    const float* x_f32,
    float* y_out,
    int M,
    InkMoeWorkspace& ws,
    float route_scale = kInkRouteScale,
    bool force_exact_dec = false) {
    // 1. Exact Top-8 / 128 sigmoid router
    if (M <= 16) {
        if (ink_trace::rtr()) {   // ink/rtr (class A): one barrier for all tokens, the same sums
            ink_trace::rtr_ran(1);
            if (M == 1)      k_ink_router_gemv_rt<1><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, M);
            else if (M <= 4) k_ink_router_gemv_rt<4><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, M);
            else if (M <= 8) k_ink_router_gemv_rt<8><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, M);
            else             k_ink_router_gemv_rt<16><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, M);
        } else
        if (M == 1)      k_ink_router_gemv_smallM<1><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, M);
        else if (M <= 4) k_ink_router_gemv_smallM<4><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, M);
        else if (M <= 8) k_ink_router_gemv_smallM<8><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, M);
        else             k_ink_router_gemv_smallM<16><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, M);
    } else {
        const float alpha = 1.0f, beta = 0.0f;
        INK_CUBLAS_CK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, kInkExperts, M, kInkHidden, &alpha,
            gate_w, CUDA_R_32F, kInkHidden, x_f32, CUDA_R_32F, kInkHidden, &beta,
            ws.r_logits, CUDA_R_32F, kInkExperts,
            ink_has_int8_tc() ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    k_ink_router_select_topk8<<<M, 32, 0, st>>>(ws.r_logits, gate_b, ws.topk_idx, ws.topk_w, route_scale, M);
    if (M <= 16 && hyb.gh.armed && !hyb.exact_mode && ink_gh::visit(st, sec4_base, experts, info, ip, hyb, x_f32, y_out, M, ws, force_exact_dec)) return;   // one/a3 (AOT2): the visit as host nodes (STRATA_ONE_GRAPH_HOST=1 and an armed step); else the parent text below

    if (M == 1 && hyb.exact_graph) {
        // one/b1e (exact lane of the pool, 7d1ae1e5d) and U6: the card copies the cold experts in and computes them itself, through the core step (one_pxc_exact_g(), the single-visit form). Only after the pool armed it.
        // A visit that the stage cannot serve, or a cold read that fails, is a fault of the step (one_pxc fault count; the backend fails the step).
        k_ink_use_heat<<<1, 32, 0, st>>>(ip, ws.topk_idx, hyb.d_use_cnt);
        ::one_pxc_exact_g().exact_visit<InkExpertDev>(st, sec4_base, experts, ip, ws.topk_idx, kInkTopK, 2u, 0u);
        launch_ink_moe_dispatch_only(st, sec4_base, experts, info, x_f32, 1, ws, force_exact_dec, false);
        ::one_pxc_exact_g().exact_close<InkExpertDev>(st);
    } else if (M == 1 && !hyb.exact_mode) {
        // WP6d: ink/cpuk v3 fix 3a (the deterministic stream-synchronized host handoff for M==1) only with the lane switch;
        // unset = the parent lines in the else branch. With the switch set and no staging buffers, the else branch runs; its two kernels have fix 3b (U6 part 1: with the switch on or off).
        if (ink_trace::cpuk() && hyb.h_v_idx && hyb.h_v_x && hyb.h_v_y && hyb.h_v_p && hyb.d_v_y && hyb.d_v_p) {
            INK_CK(cudaMemsetAsync(ws.y_pair, 0, (size_t)kInkTopK * kInkHidden * sizeof(float), st));
            INK_CK(cudaMemcpyAsync(hyb.h_v_idx, ws.topk_idx, (size_t)kInkTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            INK_CK(cudaStreamSynchronize(st));
            int ng = 0;
            for (int k = 0; k < kInkTopK; ++k) {
                const int e = hyb.h_v_idx[k];
                const int key = ip * kInkExperts + e;
                if (e >= 0 && e < kInkExperts) (void)hyb.pick_lost(key);   // FIX-INK-POOL17 item 2b
                if (e >= 0 && e < kInkExperts &&
                    (hyb.host_meta[key].body != nullptr || hyb.host_meta[key].cold_ssd) &&
                    (hyb.key_to_slot.empty() || hyb.key_to_slot[key] < 0) &&
                    (hyb.e2_tier.empty() || hyb.e2_tier[key] == 2)) {
                    auto& grp = hyb.verify_groups[ng];
                    grp.eid = e;
                    grp.count = 1;
                    grp.pids[0] = k;
                    grp.out_slots[0] = ng;
                    ++ng;
                }
            }
            if (ng > 0) {
                INK_CK(cudaMemcpyAsync(hyb.h_v_x, x_f32, (size_t)kInkHidden * sizeof(float), cudaMemcpyDeviceToHost, st));
                INK_CK(cudaStreamSynchronize(st));
            }
            launch_ink_moe_dispatch_only(st, sec4_base, experts, info, x_f32, 1, ws, force_exact_dec, false);
            if (ng > 0) {
                const double ink_h1_t0 = ink_trace::on() ? ink_trace::now_ms() : 0.0;
                hyb.run_verify_groups(ip, ng);
                if (ink_trace::on()) {
                    long long b = 0;
                    for (int gi = 0; gi < ng; ++gi) b += hyb.host_meta[ip * kInkExperts + hyb.verify_groups[gi].eid].body_bytes;
                    const long long ns = ink_trace::H1Acc::ns_since(ink_h1_t0);
                    ink_trace::H1Acc::add(hyb.h1.rings, 1);
                    ink_trace::H1Acc::add(hyb.h1.t2, ng);
                    ink_trace::H1Acc::add(hyb.h1.t2_uniq, ng);
                    ink_trace::H1Acc::add(hyb.h1.cpu_body_b, b);
                    ink_trace::H1Acc::add(hyb.h1.act_b, (long long)(1 + ng) * kInkHidden * (long long)sizeof(float) + (long long)kInkTopK * (long long)sizeof(int32_t));
                    ink_trace::H1Acc::add(hyb.h1.cpu_ns, ns);
                    ink_trace::H1Acc::hi(hyb.h1.cpu_ns_max, ns);
                }
                ink_rep::cpu_out(ip, 1, ng, hyb.h_v_y, kInkHidden);   // WP6REP
                INK_CK(cudaMemcpyAsync(hyb.d_v_y, hyb.h_v_y, (size_t)ng * kInkHidden * sizeof(float), cudaMemcpyHostToDevice, st));
                INK_CK(cudaMemcpyAsync(hyb.d_v_p, hyb.h_v_p, (size_t)ng * sizeof(int32_t), cudaMemcpyHostToDevice, st));
                k_ink_scatter_cpu_pairs<<<ng, 256, 0, st>>>(hyb.d_v_y, hyb.d_v_p, ws.topk_w, ws.y_pair, ng);
            }
        } else {
            // Zero-sync CUDA-Graph-capturable Doorbell: CPU DDR5 computes tier==2 experts IN PARALLEL with GPU tier==0!
            k_ink_doorbell_ring<<<1, 256, 0, st>>>(
                ip, experts, ws.topk_idx, x_f32,
                hyb.d_use_cnt, hyb.d_want_keys, hyb.d_n_want,
                hyb.d_bell, hyb.d_seq, hyb.d_cur_seq);
            launch_ink_moe_dispatch_only(st, sec4_base, experts, info, x_f32, 1, ws, force_exact_dec, false);
            k_ink_doorbell_wait_collect<<<kInkTopK, 256, 0, st>>>(hyb.d_bell, hyb.d_cur_seq, ws.topk_w, ws.y_pair);
        }
    } else {
        // #6617: Clear y_pair so no unwritten slot can ever carry an earlier layer's stale output!
        INK_CK(cudaMemsetAsync(ws.y_pair, 0, (size_t)M * kInkTopK * kInkHidden * sizeof(float), st));
        // Double-Buffered Ping-Pong Async DMA Streaming + Simultaneous PCIe/CPU Miss-Sharing (M=2..16) + GPU+SSD Wave Planning!
        std::vector<int> host_list;
        host_list.reserve(kInkExperts);
        std::vector<int> cpu_eids;
        std::vector<std::pair<int, int>> cpu_pairs;  // (pair_id, expert_id)
        auto is_off_gpu = [&](int key) -> bool {
            return (hyb.host_meta[key].body != nullptr || hyb.host_meta[key].cold_ssd) &&
                   (hyb.key_to_slot.empty() || hyb.key_to_slot[key] < 0) &&
                   (hyb.e2_tier.empty() || hyb.e2_tier[key] == 2);   // ink/e2: a card or tier-1 expert has a host body too (F10)
        };
        uint64_t b1_lo = 0ull, b1_hi = 0ull;   // one/ink7b1: the tier-1 experts of this visit that the rule sent to the CPU (bit e of a 128 bit mask); 0 = the parent visit
        size_t b1_nlink = 0;                   // one/ink7b1: the tier-1 experts of this visit that stay on the card (read in place)
        if (M <= 16 && !hyb.ssd_only) {
            int32_t* h_idx = hyb.h_v_idx;
            int32_t h_idx_fallback[16 * kInkTopK] = {};
            if (!h_idx) h_idx = h_idx_fallback;
            int ecnt[kInkExperts] = {};
            // Copy ONLY tiny topk_idx (<= 512 B) first so 0-miss visits and tiny-spill PCIe-only visits NEVER stall on x_f32 D2H!
            INK_CK(cudaMemcpyAsync(h_idx, ws.topk_idx, (size_t)M * kInkTopK * 4, cudaMemcpyDeviceToHost, st));
            INK_CK(cudaStreamSynchronize(st));
            if (ink_rep::on2()) { ink_rep::dev_flush(); ink_rep_dev_hash(st, "X", ip, M, x_f32, kInkHidden, M); }   // CPUREP level 2
            for (int i = 0; i < M * kInkTopK; ++i) {
                const int e = h_idx[i];
                const int key = ip * kInkExperts + e;
                if (e >= 0 && e < kInkExperts) (void)hyb.pick_lost(key);   // FIX-INK-POOL17 item 2b: a tier-2 pick with no body and no disk source is a fault, not a skip
                if (e >= 0 && e < kInkExperts && hyb.host_meta[key].body != nullptr &&
                    (hyb.key_to_slot.empty() || hyb.key_to_slot[key] < 0) &&
                    (hyb.e2_tier.empty() || hyb.e2_tier[key] == 2)) {   // ink/e2: the tier mirror (F10)
                    if (ecnt[e] == 0) host_list.push_back(e);
                    ++ecnt[e];
                }
            }
            // one/ink7b1 (B1): level 1 said that this layer leaves the graph (false with the route off). The unique tier-1 experts of the visit, off the card, with their rows: the candidates of the rule.
            const bool b1_vis = hyb.b1_layer(ip, M);
            std::vector<int> b1_list;
            int ecnt1[kInkExperts] = {};
            if (b1_vis) {
                for (int i = 0; i < M * kInkTopK; ++i) {
                    const int e = h_idx[i];
                    const int key = ip * kInkExperts + e;
                    if (e >= 0 && e < kInkExperts && hyb.host_meta[key].body != nullptr && !hyb.e2_tier.empty() && hyb.e2_tier[key] == 1 &&
                        (hyb.key_to_slot.empty() || hyb.key_to_slot[key] < 0)) {
                        if (ecnt1[e] == 0) b1_list.push_back(e);
                        ++ecnt1[e];
                    }
                }
            }
            if (ink_trace::on()) {   // ink/h1: the host picks and host experts of this visit (the pick list is on the host now)
                long long w = 0;
                for (int e : host_list) w += ecnt[e];
                ink_trace::H1Acc::add(hyb.h1.t2, w);
                ink_trace::H1Acc::add(hyb.h1.t2_uniq, (long long)host_list.size());
                ink_trace::H1Acc::add(hyb.h1.act_b, (long long)M * kInkTopK * (long long)sizeof(int32_t));
            }
            // U-B3a-2 (R11, B0-10): the parent share is the core rule on the pair rates (ink_e2::route_parent_share, core one_route_parent_share); the constants
            // of the old fast path (6 experts, 0.65, 0.55) are gone. --dec-pcie-share (a user value) still wins. No pair row: all by the link when the stage buffers are ready, else all by the CPU lane.
            const bool stream_ready = (hyb.d_pf_stage[0] != nullptr) && (hyb.pf_stage_bytes > 0);
            auto host_body = [&](int e) { return (long long)hyb.host_meta[(size_t)ip * kInkExperts + (size_t)e].body_bytes; };
            const double share = ink_one_rows::route_share((hyb.dec_pcie_share >= 0.0) ? hyb.dec_pcie_share
                               : ink_one_rows::route_parent_share(stream_ready, host_list, ecnt, host_body), host_list, ecnt,
                               host_body);   // one/route (WP5d): STRATA_ONE_ROUTE unset = the parent expression
            if (hyb.active && hyb.h_v_x && hyb.h_v_y && ink_one_rows::route_det() && !host_list.empty()) {   // one/ink7c1: each tier-2 expert goes to the CPU or the link by the solo rule (its body bytes and the pair rates); the picks of the batch are not read
                uint8_t is_cpu[kInkExperts] = {};
                std::vector<int> link_list;
                link_list.reserve(host_list.size());
                for (int e : host_list) {
                    if (ink_one_rows::det_t2_cpu(static_cast<long long>(hyb.host_meta[static_cast<size_t>(ip) * kInkExperts + static_cast<size_t>(e)].body_bytes))) { is_cpu[e] = 1; cpu_eids.push_back(e); }
                    else link_list.push_back(e);
                }
                std::sort(link_list.begin(), link_list.end());
                host_list.swap(link_list);
                for (int p = 0; p < M * kInkTopK; ++p) {
                    const int e = h_idx[p];
                    if (e >= 0 && e < kInkExperts && is_cpu[e]) cpu_pairs.push_back({p, e});
                }
                if (!cpu_pairs.empty()) {
                    INK_CK(cudaMemcpyAsync(hyb.h_v_x, x_f32, (size_t)M * kInkHidden * 4, cudaMemcpyDeviceToHost, st));
                    INK_CK(cudaStreamSynchronize(st));
                }
            } else if (hyb.active && hyb.h_v_x && hyb.h_v_y && (host_list.size() >= 2 || (!host_list.empty() && ink_one_rows::route_all_cpu())) && share < 0.999) {   // one/ink6lanerep
                if (ink_trace::cpuk()) std::sort(host_list.begin(), host_list.end(), [&](int a, int b) { return (ecnt[a] != ecnt[b]) ? (ecnt[a] > ecnt[b]) : (a < b); });   // WP6d: ink/cpuk fix 5 only with the lane switch
                else std::sort(host_list.begin(), host_list.end(), [&](int a, int b) { return ecnt[a] > ecnt[b]; });
                int w_tot = 0;
                for (int e : host_list) w_tot += ecnt[e];
                const double w_goal = share * (double)w_tot;
                int w_acc = 0;
                size_t split = 0;
                while (split < host_list.size() && (double)w_acc < w_goal) {
                    w_acc += ecnt[host_list[split]];
                    ++split;
                }
                uint8_t is_cpu[kInkExperts] = {};
                for (size_t i = split; i < host_list.size(); ++i) {
                    is_cpu[host_list[i]] = 1;
                    cpu_eids.push_back(host_list[i]);
                }
                host_list.resize(split);
                for (int p = 0; p < M * kInkTopK; ++p) {
                    const int e = h_idx[p];
                    if (e >= 0 && e < kInkExperts && is_cpu[e]) cpu_pairs.push_back({p, e});
                }
                // Copy x_f32 D2H ONLY when CPU pool actually has cold misses to evaluate!
                if (!cpu_pairs.empty()) {
                    INK_CK(cudaMemcpyAsync(hyb.h_v_x, x_f32, (size_t)M * kInkHidden * 4, cudaMemcpyDeviceToHost, st));
                    INK_CK(cudaStreamSynchronize(st));
                }
            }
            if (b1_vis && !b1_list.empty() && hyb.h_v_x && hyb.h_v_y && hyb.h_v_p) {   // one/ink7b1 (B1) level 2: the one rule gives link or CPU to each tier-1 expert
                OneColdPick b1_in[kInkExperts];
                int b1_out[kInkExperts];
                const int n1 = static_cast<int>(b1_list.size());
                for (int j = 0; j < n1; ++j) {
                    const int e = b1_list[static_cast<size_t>(j)];
                    b1_in[j] = OneColdPick{e, ecnt1[e], 1, static_cast<long long>(hyb.host_meta[static_cast<size_t>(ip) * kInkExperts + static_cast<size_t>(e)].body_bytes)};
                }
                if ((ink_one_rows::route_table() ? hyb.b1_table_pick(ip, b1_in, n1, b1_out) : ink_one_rows::b1_pick_visit(b1_in, n1, b1_out)) == 0) {   // one/ink7c1; one/ink7f1: the table when it is on (b1_pick_visit and b1_solo_cpu stay for the other values)
                    uint8_t b1_cpu[kInkExperts] = {};
                    const bool x_down = !cpu_pairs.empty();   // the tier-2 CPU pairs have copied x already
                    size_t n_cpu1 = 0;
                    for (int j = 0; j < n1; ++j) {
                        const int e = b1_in[j].expert;
                        if (b1_out[j] == ONE_CPU) {
                            b1_cpu[e] = 1;
                            if (e < 64) b1_lo |= 1ull << e; else b1_hi |= 1ull << (e - 64);
                            cpu_eids.push_back(e);
                            ++n_cpu1;
                        } else {
                            ++b1_nlink;
                        }
                    }
                    if (n_cpu1 > 0) {
                        for (int p = 0; p < M * kInkTopK; ++p) {
                            const int e = h_idx[p];
                            if (e >= 0 && e < kInkExperts && b1_cpu[e]) cpu_pairs.push_back({p, e});
                        }
                        if (!x_down) {   // x goes to the host one time a visit
                            INK_CK(cudaMemcpyAsync(hyb.h_v_x, x_f32, (size_t)M * kInkHidden * 4, cudaMemcpyDeviceToHost, st));
                            INK_CK(cudaStreamSynchronize(st));
                        }
                        if (hyb.b1_visits == 0) std::fprintf(stderr, "[ink-b1] first visit with CPU tier-1 experts: layer %d rows %d candidates %d cpu %zu link %zu\n", ip, M, n1, n_cpu1, b1_nlink);
                        ++hyb.b1_visits;
                        hyb.b1_cpu += static_cast<long long>(n_cpu1);
                    }
                    hyb.b1_link += static_cast<long long>(b1_nlink);
                }
            }
            ink_one_rows::route_note(host_list.size() + b1_nlink, cpu_eids.size());   // one/route (WP5d): the experts the link took and the CPU took; unset = no work   // one/ink7b1: + the tier-1 experts that stay on the card
        } else if (M <= 16 || hyb.ssd_only) {
            std::vector<int32_t> h_idx((size_t)M * kInkTopK);
            INK_CK(cudaMemcpyAsync(h_idx.data(), ws.topk_idx, (size_t)M * kInkTopK * 4, cudaMemcpyDeviceToHost, st));
            INK_CK(cudaStreamSynchronize(st));
            uint8_t seen[kInkExperts] = {};
            std::vector<int32_t> active_all;
            for (int i = 0; i < M * kInkTopK; ++i) {
                const int e = h_idx[i];
                if (e >= 0 && e < kInkExperts && !seen[e]) {
                    seen[e] = 1;
                    (void)hyb.pick_lost(ip * kInkExperts + e);   // FIX-INK-POOL17 item 2b
                    active_all.push_back(e);
                }
            }
            if (ink_trace::on()) {   // ink/h1: the picks and experts of this visit that are off the card
                long long w = 0, u = 0;
                for (int i = 0; i < M * kInkTopK; ++i) {
                    const int e = h_idx[i];
                    if (e >= 0 && e < kInkExperts && is_off_gpu(ip * kInkExperts + e)) ++w;
                }
                for (int32_t e : active_all) u += is_off_gpu(ip * kInkExperts + e) ? 1 : 0;
                ink_trace::H1Acc::add(hyb.h1.t2, w);
                ink_trace::H1Acc::add(hyb.h1.t2_uniq, u);
                ink_trace::H1Acc::add(hyb.h1.act_b, (long long)M * kInkTopK * (long long)sizeof(int32_t));
            }
            // Apply pe128 prompt-end recency wave ordering so hottest prompt-end experts stay resident in cold_store!
            const auto w_pe = strata::core::compute_pe128_scores(h_idx.data(), M, kInkTopK, kInkExperts);
            std::vector<uint8_t> is_res(kInkExperts, 0);
            for (int32_t e : active_all) {
                if (!is_off_gpu(ip * kInkExperts + e)) is_res[e] = 1;
            }
            const int cap_s = hyb.cold_store ? std::max(16, hyb.cold_store->num_slots()) : 64;
            const auto wplan = strata::core::plan_moe_waves(active_all, is_res, w_pe, cap_s);
            for (const auto& wv : wplan.cold_waves) {
                for (int32_t e : wv) host_list.push_back(e);
            }
        } else {
            for (int e = 0; e < kInkExperts; ++e) {
                if (is_off_gpu(ip * kInkExperts + e)) host_list.push_back(e);
            }
            if (ink_trace::on()) ink_trace::H1Acc::add(hyb.h1.t2_unmeasured, 1);   // ink/h1: no pick copy on this path
        }

        // E8 (U6-WINDOW): the host jobs of the window. The experts of the link group whose body is in the pinned RAM arena (not cold SSD) go by the host-job step of the core
        // (one_pxc: ask_visit, the answer of the host, pull, close_visit; the 3 calls host_arm, host_visit and host_close of the card stage) when that stage is ready
        // (STRATA_ONE_PXCW and tier-1 experts, or standby h_sec4_pinned RAM experts). The other bodies (cold SSD experts, a pageable arena) keep the chunk path below.
        // The host set is kInkTopK slots of the largest body (family data), made one time by the core.
        std::vector<int> hj_list;
        if (::one_pxc::on() && !host_list.empty() && hyb.sec4_is_pinned && hyb.h_pf_exp_pin[0] && hyb.d_pf_exp_tmp[0] && ::one_pxc_g().owns_table(ip, experts)) {
            ::one_pxc::Stage& hjs = ::one_pxc_g();
            if (!hjs.host_armed()) {
                size_t mx = 0;
                for (const auto& hm : hyb.host_meta) mx = std::max(mx, static_cast<size_t>(hm.body_bytes));
                (void)hjs.host_arm(mx, kInkTopK);
            }
            if (hjs.host_armed()) {
                std::vector<int> rest;
                rest.reserve(host_list.size());
                for (int e : host_list) {
                    const auto& hm = hyb.host_meta[static_cast<size_t>(ip) * kInkExperts + static_cast<size_t>(e)];
                    if (hm.body != nullptr && hm.body_bytes != 0 && !hm.cold_ssd && static_cast<uint64_t>(hm.body_bytes) <= hjs.host_slot_bytes()) hj_list.push_back(e);
                    else rest.push_back(e);
                }
                host_list.swap(rest);
            }
        }

        // Partition GPU-assigned host_list into ping-pong VRAM chunks fitting inside pf_stage_bytes (and cold_store slots/2 when SSD-only)!
        std::vector<one_stage::Chunk> chunks;   // U9: the chunk rule is the core rule (one_stage::chunk, with the cap of the cold-store slots)
        const size_t max_e_per_chunk = hyb.cold_store ? (size_t)std::max(1, hyb.cold_store->num_slots() / 2 - 2) : (size_t)kInkExperts;
        if (!host_list.empty() && hyb.d_pf_stage[0] && hyb.pf_stage_bytes > 0) {
            size_t bbp[kInkExperts] = {};
            for (int e : host_list) bbp[e] = static_cast<size_t>(hyb.host_meta[ip * kInkExperts + e].body_bytes);
            one_stage::chunk(host_list, bbp, hyb.pf_stage_bytes, chunks, max_e_per_chunk);
        }

        // Track cold_store pinned slots per ping-pong buffer so we unpin only after DMA finishes!
        if (hyb.cold_store) hyb.cold_store->notify_active();
        std::vector<int> buf_cold_slots[2];
        const uint64_t pf_gen = hyb.step_gen.fetch_add(1, std::memory_order_relaxed);
        auto unpin_buf_slots = [&](int buf) {
            if (hyb.cold_store) {
                for (int s : buf_cold_slots[buf]) hyb.cold_store->unpin_slot(s);
            }
            buf_cold_slots[buf].clear();
        };

        // Kick off Chunk `ci` DMA into ping-pong buffer `buf` (uses bounce ring cleanly when host arena is pageable!)
        // U9: the visit of the chunks is driver B of the core (ink_flow::run, the slot form BUFFERS). The parent issue_dma is 3 calls of the card:
        // pf_head (the buffer is free, the table is cleared, the reads of the chunk start), pf_body (one body) and pf_tail (the bounce copy, the table, the event).
        std::vector<const uint8_t*> ptrs;   // the sources of the chunk that is being copied
        std::vector<int> cslots;
        InkExpertDev* h_exp = nullptr;
        bool use_bounce = false;
        auto pf_head = [&](size_t, int buf, const one_stage::Chunk& ch, std::string&) {
            if (hyb.pf_buf_busy[buf]) {
                const double lw0 = ink_trace::on() ? ink_trace::now_ms() : 0.0;   // one/wp10e
                INK_CK(cudaEventSynchronize(hyb.pf_ev_done[buf]));
                if (ink_trace::on()) ink_trace::H1Acc::add(hyb.h1.link_wait_ns, ink_trace::H1Acc::ns_since(lw0));   // one/wp10e: the host wait for the copy over the link
                hyb.pf_buf_busy[buf] = false;
            }
            unpin_buf_slots(buf);
            h_exp = hyb.h_pf_exp_pin[buf];
            for (int e = 0; e < kInkExperts; ++e) { h_exp[e] = {}; h_exp[e].tier = 2; }
            use_bounce = (!hyb.sec4_is_pinned && !hyb.ssd_only && hyb.h_pf_bounce[buf] != nullptr);
            // Pre-issue NVMe demand reads for all cold_ssd experts in this chunk in parallel!
            ptrs.assign(ch.eids.size(), nullptr);
            cslots.assign(ch.eids.size(), -1);
            for (size_t i = 0; i < ch.eids.size(); ++i) {
                const int key = ip * kInkExperts + ch.eids[i];
                const auto& hm = hyb.host_meta[key];
                if (hm.body) {
                    ptrs[i] = hm.body;
                } else if (hm.cold_ssd && hyb.cold_store) {
                    ptrs[i] = hyb.cold_store->demand_begin(key, ip, pf_gen, cslots[i]);
                    if (cslots[i] >= 0) buf_cold_slots[buf].push_back(cslots[i]);
                }
            }
            return true;
        };
        auto pf_body = [&](size_t, int buf, size_t i, int e, size_t off, std::string&) {
            const auto& hm = hyb.host_meta[ip * kInkExperts + e];
            bool ok_io = true;
            if (cslots[i] >= 0 && hyb.cold_store) {
                ok_io = hyb.cold_store->wait_gate_up(cslots[i]) && hyb.cold_store->wait_down(cslots[i]);
            }
            if (!ptrs[i] || !ok_io) {   // U6: a cold read that failed is a fault of the step (the expert would run as nothing), not a message and go on
                ::one_pxc::fault_note("a cold expert read failed in the window DMA: the expert is not copied, the step result is not valid");
                std::fprintf(stderr, "[inkling-cuda] cold_store expert key=%d ptr=%p ok_io=%d slot=%d\n",
                             ip * kInkExperts + e, (const void*)ptrs[i], (int)ok_io, cslots[i]);
                return true;
            }
            h_exp[e].body_off = off;
            h_exp[e].dn_off   = hm.dn_off;
            h_exp[e].gu_code  = hm.gu_code;
            h_exp[e].dn_code  = hm.dn_code;
            h_exp[e].tier     = 0;
            if (use_bounce) {
                std::memcpy(hyb.h_pf_bounce[buf] + off, ptrs[i], hm.body_bytes);
            } else {
                INK_CK(cudaMemcpyAsync(hyb.d_pf_stage[buf] + off, ptrs[i], hm.body_bytes, cudaMemcpyHostToDevice, hyb.pf_dma_st));
            }
            return true;
        };
        auto pf_tail = [&](size_t, int buf, const one_stage::Chunk& ch, std::string&) {
            const size_t total_bytes = ch.offs.back() + one_stage::pad256(static_cast<size_t>(hyb.host_meta[ip * kInkExperts + ch.eids.back()].body_bytes));
            if (use_bounce && total_bytes > 0) {
                INK_CK(cudaMemcpyAsync(hyb.d_pf_stage[buf], hyb.h_pf_bounce[buf], total_bytes, cudaMemcpyHostToDevice, hyb.pf_dma_st));
            }
            if (ink_trace::on()) {   // ink/h1: the bodies and the descriptor table that this chunk copies over the link
                long long b = 0;
                if (use_bounce) b = (long long)total_bytes;
                else for (size_t i = 0; i < ch.eids.size(); ++i) b += ptrs[i] ? (long long)hyb.host_meta[ip * kInkExperts + ch.eids[i]].body_bytes : 0;
                ink_trace::H1Acc::add(hyb.h1.stream_b, b);
                ink_trace::H1Acc::add(hyb.h1.stream_n, (long long)ch.eids.size());
                ink_trace::H1Acc::add(hyb.h1.ctl_b, (long long)kInkExperts * (long long)sizeof(InkExpertDev));
            }
            INK_CK(cudaMemcpyAsync(hyb.d_pf_exp_tmp[buf], h_exp, (size_t)kInkExperts * sizeof(InkExpertDev), cudaMemcpyHostToDevice, hyb.pf_dma_st));
            INK_CK(cudaEventRecord(hyb.pf_ev_dma[buf], hyb.pf_dma_st));
            return true;
        };
        auto pf_resident = [&](std::string&) {
            // Run resident tier==0 VRAM experts on main stream `st` (quantizes x once!)
            if (ink_rep::on2() && M <= 16 && !hyb.ssd_only && hyb.h_v_idx != nullptr) {   // CPUREP level 2: the picks of the visit: expert id, tier, card slot, CPU or not (host memory, no sync)
                uint8_t pc[kInkTopK * 16] = {};
                for (const auto& cp : cpu_pairs) if (cp.first >= 0 && cp.first < kInkTopK * 16) pc[cp.first] = 1;
                std::fprintf(stderr, "[ink-rep2] {\"tp\":\"PK\",\"ip\":%d,\"M\":%d,\"p\":[", ip, M);
                for (int p = 0; p < M * kInkTopK; ++p) {
                    const int e = hyb.h_v_idx[p];
                    const int key = ip * kInkExperts + e;
                    const int tier = (e >= 0 && e < kInkExperts && !hyb.e2_tier.empty()) ? (int)hyb.e2_tier[key] : -1;
                    const int slot = (e >= 0 && e < kInkExperts && !hyb.key_to_slot.empty()) ? (int)hyb.key_to_slot[key] : -1;
                    std::fprintf(stderr, "%s[%d,%d,%d,%d]", p ? "," : "", e, tier, slot, (int)pc[p]);
                }
                std::fprintf(stderr, "]}\n");
            }
            const InkExpertDev* b1_disp = experts;   // one/ink7b1: with CPU-routed tier-1 experts the card reads a copy of the table in which they have tier 2 (stream order: the next visit copies after this launch)
            if ((b1_lo | b1_hi) != 0ull) {
                INK_CK(hyb.b1_tab_ensure());
                INK_CK(cudaMemcpyAsync(hyb.b1_tab_d, experts, (size_t)kInkExperts * sizeof(InkExpertDev), cudaMemcpyDeviceToDevice, st));
                k_ink_b1_mask_tier2<<<1, kInkExperts, 0, st>>>(hyb.b1_tab_d, b1_lo, b1_hi);
                b1_disp = hyb.b1_tab_d;
            }
            launch_ink_moe_dispatch_only(st, sec4_base, b1_disp, info, x_f32, M, ws, force_exact_dec, false);
            return true;
        };
        // Execute each streamed host chunk on GPU Tensor Cores while pf_dma_st overlaps the NEXT chunk!
        auto pf_compute = [&](size_t, int buf, std::string&) {
            INK_CK(cudaStreamWaitEvent(st, hyb.pf_ev_dma[buf], 0));
            launch_ink_moe_dispatch_only(st, hyb.d_pf_stage[buf], hyb.d_pf_exp_tmp[buf], info, x_f32, M, ws, force_exact_dec, true);
            INK_CK(cudaEventRecord(hyb.pf_ev_done[buf], st));
            hyb.pf_buf_busy[buf] = true;
            return true;
        };
        {
            auto pf_card = ink_flow::make_card(pf_head, pf_body, pf_tail, pf_resident, pf_compute);
            std::string pf_err;
            if (!ink_flow::run(pf_card, ip, chunks, pf_err)) {
                std::fprintf(stderr, "[inkling-cuda] the prefill chunk visit of layer %d failed: %s\n", ip, pf_err.c_str());
                ::strata::ink::ink_fatal_exit(3);
            }
        }

        // E8: the waves of the host jobs, at most nhost experts at a time. The resident experts and the chunks have run (x is quantized): the dispatch of a wave reads the host slots of the core stage.
        // A refused or failed visit is closed and counted as a fault by the core; the loop ends and the backend fails the step (one_fault_check).
        if (!hj_list.empty()) {
            ::one_pxc::Stage& hjs = ::one_pxc_g();
            if (hyb.pf_dma_st) INK_CK(cudaStreamSynchronize(hyb.pf_dma_st));   // the last copy of a chunk table has read the pinned table that the waves write
            InkExpertDev* hj_tab = hyb.h_pf_exp_pin[0];
            const auto hj_src = [&](int key, uint64_t* nb) -> const uint8_t* {
                const auto& hm = hyb.host_meta[static_cast<size_t>(key)];
                *nb = static_cast<uint64_t>(hm.body_bytes);
                return hm.body;
            };
            const size_t nh = static_cast<size_t>(hjs.nhost);
            for (size_t i0 = 0; i0 < hj_list.size(); i0 += nh) {
                const size_t n = std::min(nh, hj_list.size() - i0);
                std::vector<int32_t> wv(hj_list.begin() + static_cast<std::ptrdiff_t>(i0), hj_list.begin() + static_cast<std::ptrdiff_t>(i0 + n));
                if (hjs.host_visit<InkExpertDev>(st, ip, wv.data(), static_cast<int>(n), 1u, 2u, hj_src) < 0) break;
                for (int e = 0; e < kInkExperts; ++e) { hj_tab[e] = {}; hj_tab[e].tier = 2; }
                for (size_t j = 0; j < n; ++j) {
                    const int e = wv[j];
                    const auto& hm = hyb.host_meta[static_cast<size_t>(ip) * kInkExperts + static_cast<size_t>(e)];
                    hj_tab[e].body_off = static_cast<uint64_t>(j) * hjs.host_slot_bytes();   // job j = host slot j
                    hj_tab[e].dn_off   = hm.dn_off;
                    hj_tab[e].gu_code  = hm.gu_code;
                    hj_tab[e].dn_code  = hm.dn_code;
                    hj_tab[e].tier     = 0;
                }
                INK_CK(cudaMemcpyAsync(hyb.d_pf_exp_tmp[0], hj_tab, (size_t)kInkExperts * sizeof(InkExpertDev), cudaMemcpyHostToDevice, st));
                launch_ink_moe_dispatch_only(st, hjs.host_base(), hyb.d_pf_exp_tmp[0], info, x_f32, M, ws, force_exact_dec, true);
                if (hjs.host_close(st) != 0) break;
            }
        }

        // Concurrently evaluate CPU-assigned pairs for M=2..16 on the PERSISTENT worker pool (ZERO std::thread spawns!)
        // Deduplicates unique cold experts across M verify tokens -> ONE single weight read per expert!
        if (!cpu_pairs.empty()) {
            const int np = (int)cpu_pairs.size();
            int eid_to_grp[kInkExperts];
            std::memset(eid_to_grp, -1, sizeof(eid_to_grp));
            int ng = 0;
            for (int j = 0; j < np; ++j) {
                const int pid = cpu_pairs[j].first;
                const int e   = cpu_pairs[j].second;
                int gi = eid_to_grp[e];
                if (gi < 0) {
                    gi = ng++;
                    eid_to_grp[e] = gi;
                    hyb.verify_groups[gi].eid = e;
                    hyb.verify_groups[gi].count = 0;
                }
                auto& grp = hyb.verify_groups[gi];
                if (grp.count < 16) {
                    const int k = grp.count++;
                    grp.pids[k] = pid;
                    grp.out_slots[k] = j;
                }
            }
            const double ink_h1_t0 = (ink_trace::on() || strata::lanetrace::on()) ? ink_trace::now_ms() : 0.0;   // ink/h1
            ink_rep::x_in(ip, M, hyb.h_v_x, kInkHidden);   // CPUREP
            hyb.run_verify_groups(ip, ng);
            if (ink_trace::on() || strata::lanetrace::on()) hyb.lane_run_note(ip, M, np, ng, ink_h1_t0);   // ink/h1: one body read a group by the CPU pool; x down, y and the pair ids up
            ink_rep::cpu_out(ip, M, np, hyb.h_v_y, kInkHidden);   // WP6REP
            INK_CK(cudaMemcpyAsync(hyb.d_v_y, hyb.h_v_y, (size_t)np * kInkHidden * 4, cudaMemcpyHostToDevice, st));
            INK_CK(cudaMemcpyAsync(hyb.d_v_p, hyb.h_v_p, (size_t)np * 4, cudaMemcpyHostToDevice, st));
            k_ink_scatter_cpu_pairs<<<np, 256, 0, st>>>(hyb.d_v_y, hyb.d_v_p, ws.topk_w, ws.y_pair, np);
            // Record CPU misses for layer ip and kick L3 prefetch for next layer (STRATA_L3_PF)
            const int cn = std::min((int)cpu_eids.size(), 32);
            hyb.prev_cpu_n[ip] = cn;
            for (int i = 0; i < cn; ++i) hyb.prev_cpu_eids[ip][i] = cpu_eids[i];
            if (ip + 1 < kInkPhysLayers && hyb.prev_cpu_n[ip + 1] > 0) {
                hyb.kick_l3_prefetch(ip + 1, hyb.prev_cpu_eids[ip + 1], hyb.prev_cpu_n[ip + 1]);
            }
        }
        // Unpin cold_store slots after the last chunk's DMA has completed (pf_ev_dma already waited by st).
        if (hyb.cold_store && (!buf_cold_slots[0].empty() || !buf_cold_slots[1].empty())) {
            INK_CK(cudaStreamSynchronize(hyb.pf_dma_st));
            unpin_buf_slots(0);
            unpin_buf_slots(1);
        }
    }

    // 3. Deterministic 8-slot weighted sum -> y_out [M, 2304]
    dim3 rgrid((kInkHidden + 255) / 256, M);
    if (ink_rep::on2() && M <= 16 && !hyb.ssd_only) ink_rep_dev_hash(st, "YP", ip, M, ws.y_pair, kInkHidden, M * kInkTopK);   // CPUREP level 2: the 8 slots of each row before the sum
    k_ink_moe_reduce8<<<rgrid, 256, 0, st>>>(ws.y_pair, y_out, M);
    if (ink_rep::on() && M <= 16 && !hyb.ssd_only) ink_rep::y_out(st, ip, M, y_out, kInkHidden);   // WP6REP
    if (ink_rep::on2() && M <= 16 && !hyb.ssd_only) ink_rep_dev_hash(st, "Y", ip, M, y_out, kInkHidden, M);   // CPUREP level 2
}

// ==== ink/t1stage (lever T1STAGE, class A) ===========================================================================================
// A read chunk (forward_seq, M > 16) of a layer with tier-1 experts: the tier-1 experts with INK_T1STAGE picks or more are copied
// from the pinned E2 arena to the two stage buffers by DMA (ping-pong on t1s_st) and run there; the other experts run from the plain
// table with the staged experts masked to tier 2. Router, expert kernels, 8-slot sum: those of the plain path (launch_ink_moe).
inline void launch_ink_moe_t1stage(
    cudaStream_t st,
    cublasHandle_t cublas,
    const uint8_t* sec4_base,
    const InkExpertDev* dev_tab,     // the plain device table of layer ip (m.d_experts[ip])
    const InkExpertDev* host_tab,    // its host copy (m.e2_hexp of layer ip)
    const InkLayerMoeInfo& info,
    int ip,
    InkHybridEngine& hyb,
    const float* gate_w,
    const float* gate_b,
    const float* x_f32,
    float* y_out,
    int M,
    InkMoeWorkspace& ws,
    float route_scale,
    bool force_exact_dec) {
    // 1. the router of the plain path
    launch_ink_moe_router(st, cublas, gate_w, gate_b, x_f32, M, ws, route_scale, force_exact_dec);
    if (ink_trace::t1r1_on() && hyb.t1r1_ready && hyb.t1r1_prefetched_ip == ip && !hyb.t1r1_chunks.empty() &&
        ip >= 0 && ip < kInkPhysLayers) {   // ink/t1r1 v2 (class A): chunks 0..1 are in flight since run_visit entry; no host sync
        hyb.t1r1_prefetched_ip = -1;
        const size_t kb = static_cast<size_t>(ip) * kInkExperts;
        InkExpertDev t0_tmp[kInkExperts];
        for (int e = 0; e < kInkExperts; ++e) t0_tmp[e] = host_tab[e];
        for (const int e : hyb.t1r1_staged) t0_tmp[e].tier = 2;
        const size_t tab_bytes = static_cast<size_t>(kInkExperts) * sizeof(InkExpertDev);
        InkExpertDev* t0h = hyb.t1s_t0_pin + kb;
        InkExpertDev* t0d = hyb.t1s_t0_dev + kb;
        if (!hyb.t1r1_t0_valid[ip] || std::memcmp(t0h, t0_tmp, tab_bytes) != 0) {   // exact: t0h holds the last table sent to t0d
            if (hyb.t1r1_t0_armed[ip]) {   // the last copy from t0h must be done before the host writes t0h
                INK_CK(cudaEventSynchronize(hyb.t1r1_ev_t0[ip]));
                hyb.t1r1_t0_armed[ip] = false;
            }
            std::memcpy(t0h, t0_tmp, tab_bytes);
            INK_CK(cudaMemcpyAsync(t0d, t0h, tab_bytes, cudaMemcpyHostToDevice, st));
            INK_CK(cudaEventRecord(hyb.t1r1_ev_t0[ip], st));
            hyb.t1r1_t0_armed[ip] = true;
            hyb.t1r1_t0_valid[ip] = true;
        }
        INK_CK(cudaMemsetAsync(ws.y_pair, 0, static_cast<size_t>(M) * kInkTopK * kInkHidden * sizeof(float), st));
        const size_t nc = hyb.t1r1_chunks.size();
        const size_t n_first = (nc >= 2) ? 2 : nc;   // the chunks whose copies ran during attention
        bool qx_done = false;                        // the first dispatch of this layer quantizes x (one time a layer, as the plain path)
        auto run_chunk = [&](size_t ci) {
            const int buf = static_cast<int>(ci & 1);
            INK_CK(cudaStreamWaitEvent(st, hyb.t1s_ev_dma[buf], 0));
            launch_ink_moe_dispatch_only(st, hyb.t1s_stage[buf], hyb.t1s_exp_dev[buf], info, x_f32, M, ws, force_exact_dec, qx_done);
            qx_done = true;
            INK_CK(cudaEventRecord(hyb.t1s_ev_done[buf], st));
            hyb.t1s_busy[buf] = true;
            if (ci + 2 < nc) hyb.t1r1_issue_chunk(ci + 2, buf, ip, host_tab);   // chunks 2..3 copy during the resident call
        };
        for (size_t ci = 0; ci < n_first; ++ci) run_chunk(ci);
        launch_ink_moe_dispatch_only(st, sec4_base, t0d, info, x_f32, M, ws, force_exact_dec, true);   // the resident experts (x is ready)
        for (size_t ci = n_first; ci < nc; ++ci) run_chunk(ci);
        dim3 rgrid((kInkHidden + 255) / 256, M);
        k_ink_moe_reduce8<<<rgrid, 256, 0, st>>>(ws.y_pair, y_out, M);
        ++hyb.t1s_calls;
        hyb.t1s_staged += static_cast<long long>(hyb.t1r1_staged.size());
        ++hyb.t1r1_calls;
        ink_trace::t1r1_rec(ink_trace::t1r1_minm(), ip, M, static_cast<int>(hyb.t1r1_staged.size()), static_cast<int>(nc),
                            hyb.t1r1_early_n, InkHybridEngine::kT1r1Ring, static_cast<double>(2 * hyb.t1s_bytes) / 1048576.0);
        return;
    }
    const int minp = std::max(1, ink_trace::t1stage());
    const int np = M * kInkTopK;
    const size_t kb = static_cast<size_t>(ip) * kInkExperts;
    std::vector<int> staged;
    long long picks = 0;
    if (np <= InkHybridEngine::kT1sMaxPairs && ip >= 0 && ip < kInkPhysLayers && hyb.t1s_ready &&
        kb + kInkExperts <= hyb.host_meta.size() && kb + kInkExperts <= hyb.e2_tier.size()) {
        // the picks of this chunk on the host: one small copy and one sync (as the hybrid path at M <= 16)
        INK_CK(cudaMemcpyAsync(hyb.t1s_idx_pin, ws.topk_idx, static_cast<size_t>(np) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        INK_CK(cudaStreamSynchronize(st));
        int cnt[kInkExperts] = {};
        for (int i = 0; i < np; ++i) {
            const int e = hyb.t1s_idx_pin[i];
            if (e >= 0 && e < kInkExperts) ++cnt[e];
        }
        unsigned char okv[kInkExperts] = {};   // one/wp4b: the pick rule of T1STAGE is one_stage::select (core/one_stage_plan.hpp)
        size_t bbv[kInkExperts] = {};
        for (int e = 0; e < kInkExperts; ++e) {
            const size_t key = kb + static_cast<size_t>(e);
            const auto& hm = hyb.host_meta[key];
            okv[e] = (host_tab[e].tier == 1 && hyb.e2_tier[key] == 1 && hm.body != nullptr) ? 1 : 0;
            bbv[e] = static_cast<size_t>(hm.body_bytes);
        }
        picks = one_stage::select(cnt, okv, bbv, kInkExperts, minp, hyb.t1s_bytes, staged);
    }
    if (staged.empty()) {   // nothing to stage: the plain path, launch for launch
        launch_ink_moe_dispatch_only(st, sec4_base, dev_tab, info, x_f32, M, ws, force_exact_dec, false);
        dim3 rgrid0((kInkHidden + 255) / 256, M);
        k_ink_moe_reduce8<<<rgrid0, 256, 0, st>>>(ws.y_pair, y_out, M);
        return;
    }
    // 2. the chunks: the staged experts in pick order of the expert id, each chunk inside one stage buffer
    using T1sChunk = one_stage::Chunk;   // one/wp4b: the chunk rule of T1STAGE is one_stage::chunk (core/one_stage_plan.hpp)
    std::vector<T1sChunk> chunks;
    {
        size_t bbc[kInkExperts] = {};
        for (const int e : staged) bbc[e] = static_cast<size_t>(hyb.host_meta[kb + static_cast<size_t>(e)].body_bytes);
        one_stage::chunk(staged, bbc, hyb.t1s_bytes, chunks);
    }
    // 3. the resident table: the plain table with the staged experts masked to tier 2 (k_ink_moe_bin skips tier > 1)
    if (ip >= 0 && ip < kInkPhysLayers) hyb.t1r1_t0_valid[ip] = false;   // ink/t1r1: the parent writes t0h; T1R1 sends its table again
    InkExpertDev* t0h = hyb.t1s_t0_pin + kb;
    InkExpertDev* t0d = hyb.t1s_t0_dev + kb;
    for (int e = 0; e < kInkExperts; ++e) t0h[e] = host_tab[e];
    for (const int e : staged) t0h[e].tier = 2;
    INK_CK(cudaMemcpyAsync(t0d, t0h, static_cast<size_t>(kInkExperts) * sizeof(InkExpertDev), cudaMemcpyHostToDevice, st));
    // the rule of the hybrid path (#6617, ink_hybrid.cuh:1806-1807): no slot that no call writes keeps an older value
    INK_CK(cudaMemsetAsync(ws.y_pair, 0, static_cast<size_t>(M) * kInkTopK * kInkHidden * sizeof(float), st));
    // U9: the visit of the chunks is driver B of the core (ink_flow::run, the slot form BUFFERS). The DMA of chunk ci into stage buffer buf (its table too), on t1s_st,
    // is 3 calls of the card (the parent issue lambda): t_head, t_body and t_tail. The resident experts are t_resident, the dispatch of a chunk from its buffer is t_compute.
    InkExpertDev* t_tab = nullptr;   // the table of the buffer that is being copied
    auto t_head = [&](size_t, int buf, const one_stage::Chunk&, std::string&) {
        if (hyb.t1s_busy[buf]) {
            const double lw1 = ink_trace::on() ? ink_trace::now_ms() : 0.0;   // one/wp10e
            INK_CK(cudaEventSynchronize(hyb.t1s_ev_done[buf]));
            if (ink_trace::on()) ink_trace::H1Acc::add(hyb.h1.link_wait_ns, ink_trace::H1Acc::ns_since(lw1));   // one/wp10e: the host wait for the copy over the link
            hyb.t1s_busy[buf] = false;
        }
        t_tab = hyb.t1s_exp_pin[buf];
        for (int e = 0; e < kInkExperts; ++e) { t_tab[e] = host_tab[e]; t_tab[e].tier = 2; }
        return true;
    };
    auto t_body = [&](size_t, int buf, size_t, int e, size_t off, std::string&) {
        const auto& hm = hyb.host_meta[kb + static_cast<size_t>(e)];
        t_tab[e].body_off = static_cast<uint64_t>(off);
        t_tab[e].tier = 0;
        INK_CK(hyb.t1s_core.copy_h2d(buf, off, hm.body, hm.body_bytes, hyb.t1s_st));   // one/wp4b: the one copy form (one_dev_copy_h2d)
        hyb.t1s_copied_b += static_cast<long long>(hm.body_bytes);
        return true;
    };
    auto t_tail = [&](size_t, int buf, const one_stage::Chunk&, std::string&) {
        INK_CK(cudaMemcpyAsync(hyb.t1s_exp_dev[buf], t_tab, static_cast<size_t>(kInkExperts) * sizeof(InkExpertDev), cudaMemcpyHostToDevice, hyb.t1s_st));
        INK_CK(cudaEventRecord(hyb.t1s_ev_dma[buf], hyb.t1s_st));
        return true;
    };
    auto t_resident = [&](std::string&) {
        // 4. the resident experts on the main stream (this call quantizes x one time, as in the plain path)
        launch_ink_moe_dispatch_only(st, sec4_base, t0d, info, x_f32, M, ws, force_exact_dec, false);
        return true;
    };
    auto t_compute = [&](size_t, int buf, std::string&) {
        INK_CK(cudaStreamWaitEvent(st, hyb.t1s_ev_dma[buf], 0));
        launch_ink_moe_dispatch_only(st, hyb.t1s_stage[buf], hyb.t1s_exp_dev[buf], info, x_f32, M, ws, force_exact_dec, true);
        INK_CK(cudaEventRecord(hyb.t1s_ev_done[buf], st));
        hyb.t1s_busy[buf] = true;
        return true;
    };
    // 5. the visit: chunk 0, the resident experts, then each chunk from its stage buffer while t1s_st copies the next chunk
    {
        auto t_card = ink_flow::make_card(t_head, t_body, t_tail, t_resident, t_compute);
        std::string t_err;
        if (!ink_flow::run(t_card, ip, chunks, t_err)) {
            std::fprintf(stderr, "[ink-t1stage] the chunk visit of layer %d failed: %s\n", ip, t_err.c_str());
            ::strata::ink::ink_fatal_exit(3);
        }
    }
    // 6. the 8-slot sum of the plain path
    dim3 rgrid((kInkHidden + 255) / 256, M);
    k_ink_moe_reduce8<<<rgrid, 256, 0, st>>>(ws.y_pair, y_out, M);
    ++hyb.t1s_calls;
    hyb.t1s_staged += static_cast<long long>(staged.size());
    static std::atomic<bool> t1s_said{false};
    if (!t1s_said.exchange(true)) {   // RUN: one a process, at the first staged call
        std::fprintf(stderr, "[ink-t1stage] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"minp\":%d,\"layer\":%d,\"M\":%d,\"staged\":%d,\"picks\":%lld,"
                     "\"chunks\":%d,\"stage_mib\":%.1f}\n",
                     minp, ip, M, static_cast<int>(staged.size()), picks, static_cast<int>(chunks.size()),
                     static_cast<double>(2 * hyb.t1s_bytes) / 1048576.0);
    }
}

}  // namespace strata::ink
