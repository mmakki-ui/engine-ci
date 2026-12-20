// core/kernels/cpu/rows_iqk.hpp - GAP-LP (L12 LANE-PARTS, FABLE-LEVER-GAPS.md L12, G-D1), 29 Nov 2026. ASD-STE100.
// Rows of the ONE interface (one_cpu_kernels.hpp) for the IQ formats from the iqk kernels of ik_llama.cpp (rows_iqk_bridge.cpp).
// Core switch STRATA_ONE_LANE_IQK: "1" = a module may register these rows; unset or "0" = the module (U9e: any other value exits 2) registers its parent rows
// (no call of this file is made: the parent is byte for byte the parent). This file holds NO model name and NO model number (E3):
// the format id, the row bytes, k and the parent activation function come from the module of the engine.
// Arithmetic: the input is the parent Q8_K input (the same quantizer, the same int8 values), moved to the ik block layout.
// The dot of a row is the iqk dot: the float order of the block sums can differ from the parent dot (class B by the float order; the unit test
// lp_test.cpp gives the measured difference). The gate/up epilogue is the parent text (ds4_iq_cpu.cpp:874-880, own_rows epilogue).
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "../../core/one_env.hpp"   // strata::one::env::bad (U9e)
// (no include of one_cpu_kernels.hpp: the rows of this file are reached through the module wrappers of the one_cpu_fmt row)

extern "C" {
int one_iqk_ok(int type);
int one_iqk_max_n(void);
size_t one_iqk_act_bytes(int k);
void one_iqk_from_q8k(const void* src, int k, void* dst);
int one_iqk_rows(int type, int k, const void* w, size_t rb, int nrows, const void* xs, size_t xs_stride, int n, float* s, size_t s_stride);
}

namespace strata::one::cpu::iqk {

/* the reader of the core switch STRATA_ONE_LANE_IQK (once): strata_one_env of core/one_core.hpp (the env, then the profile overlay) */
inline bool on() {
    static const bool v = [] {
        const char* e = strata_one_env("STRATA_ONE_LANE_IQK");   // the one reader (U9e); one_core.hpp is always beside
        if (e == nullptr || std::strcmp(e, "0") == 0) return false;
        if (std::strcmp(e, "1") == 0) return true;
        strata::one::env::bad("STRATA_ONE_LANE_IQK", e, "0 or 1");   // U9e: a bad value exits 2
    }();
    return v;
}
inline bool ok(int type) { return one_iqk_ok(type) == 1; }
inline size_t act_bytes(int k) { return one_iqk_act_bytes(k); }
/* parent Q8_K input (from the parent quantizer) -> the ik layout */
inline void from_parent_q8k(const void* parent, int k, void* xs) { one_iqk_from_q8k(parent, k, xs); }

/* y[i][r - r0] = row r . input i, rows [r0, r1) of a matrix at w (rb bytes a row, k values), n inputs xs[i] (ik layout).
 * The inputs go to one contiguous block when they are not one stride apart; the outputs go through a scratch block. */
inline void rows(int type, const uint8_t* w, size_t rb, int k, int r0, int r1, const void* const* xs, int n, float* const* y) {
    const int nr = r1 - r0;
    if (nr <= 0 || n <= 0) return;
    const size_t ab = act_bytes(k);
    thread_local std::vector<uint8_t> xb;
    thread_local std::vector<float> sb;
    const int mx = one_iqk_max_n();
    for (int i0 = 0; i0 < n; i0 += mx) {
        const int m = n - i0 < mx ? n - i0 : mx;
        bool flat = true;
        for (int i = 1; i < m; ++i)
            if (static_cast<const uint8_t*>(xs[i0 + i]) != static_cast<const uint8_t*>(xs[i0]) + (size_t)i * ab) flat = false;
        const void* x = xs[i0];
        if (!flat) {
            xb.resize((size_t)m * ab);
            for (int i = 0; i < m; ++i) std::memcpy(xb.data() + (size_t)i * ab, xs[i0 + i], ab);
            x = xb.data();
        }
        sb.resize((size_t)m * nr);
        one_iqk_rows(type, k, w + (size_t)r0 * rb, rb, nr, x, ab, m, sb.data(), (size_t)nr);
        for (int i = 0; i < m; ++i) std::memcpy(y[i0 + i], sb.data() + (size_t)i * nr, sizeof(float) * (size_t)nr);
    }
}

/* act[i][r - r0] = the clamped swiglu of (gate row r . input i, up row r . input i); limit 0 = no clamp. The parent epilogue text. */
inline void gate_up(int type, const uint8_t* gate, const uint8_t* up, size_t rb, int k, int r0, int r1, const void* const* xs, int n,
                    float* const* act, float limit) {
    const int nr = r1 - r0;
    if (nr <= 0 || n <= 0) return;
    thread_local std::vector<float> buf;
    thread_local std::vector<float*> go, uo;
    buf.resize((size_t)2 * n * nr);
    go.resize((size_t)n);
    uo.resize((size_t)n);
    for (int t = 0; t < n; ++t) {
        go[(size_t)t] = buf.data() + (size_t)t * nr;
        uo[(size_t)t] = buf.data() + (size_t)(n + t) * nr;
    }
    rows(type, gate, rb, k, r0, r1, xs, n, go.data());
    rows(type, up, rb, k, r0, r1, xs, n, uo.data());
    for (int t = 0; t < n; ++t)
        for (int r = 0; r < nr; ++r) {
            float g = go[(size_t)t][r], u = uo[(size_t)t][r];
            if (limit > 0.0f) {
                g = std::fmin(g, limit);
                u = std::fmin(std::fmax(u, -limit), limit);
            }
            act[t][r] = (g / (1.f + std::exp(-g))) * u;
        }
}

}  // namespace strata::one::cpu::iqk
