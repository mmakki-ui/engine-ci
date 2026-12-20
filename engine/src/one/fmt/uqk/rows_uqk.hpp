// core/kernels/cpu/rows_uqk.hpp - one/univ-uqk, 29 Nov 2026. ASD-STE100. The CPU lane row of the UNIVERSAL QUANT KERNEL in the WP6F row
// interface (one_cpu_kernels.hpp): ONE row function for the 17 GGUF types of core/kernels/one_uqk.hpp (the decode record of the card).
// The format is a row of data: id = kOneUqkFmtBase + the GGML type (the lane id space of the pack formats 1..8 and of the IQ rows
// 16 / 17 / 29 stays free). prep = Q8 records of 32 inputs (int8 q, one scale d = amax / 127). rows = for each row and each input, the groups in one
// serial order: acc = one_uqk_group(acc, dl, ml, xd, sum16(x), dot16(q, x)), then y = acc * outer.
// register_missing(): registers only ids with no row (find_fmt == nullptr). The IQ grid types keep their own rows (iq_fmt, LANEPARTS): no second row path.
// Switch: STRATA_ONE_UQK=1 (strata_one_env). Unset = no row is registered = the parent.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include "../../core/kernels/cpu/one_cpu_kernels.hpp"
#include "../../core/kernels/one_uqk.hpp"
#include "../../core/one_core.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

namespace strata::one::cpu::uqk {

constexpr int kOneUqkFmtBase = 0x5500;
struct Q8g32 { int8_t qs[32]; float d; };
static_assert(sizeof(Q8g32) == 36, "Q8g32 must be 36 B");

inline bool on() {
    const char* v = strata_one_env("STRATA_ONE_UQK");
    return v != nullptr && std::strcmp(v, "1") == 0;
}
inline uint32_t type_of(const one_cpu_fmt* f) { return (uint32_t)(f->id - kOneUqkFmtBase); }

inline size_t act_bytes(const one_cpu_fmt*, int k) { return (size_t)(k / 32) * sizeof(Q8g32); }
inline void quant_block(const float* x, Q8g32* o) {
    float am = 0.0f;
    for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(x[i]));
    o->d = am * (1.0f / 127.0f);
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    for (int i = 0; i < 32; ++i) o->qs[i] = (int8_t)std::max(-127, std::min(127, (int)std::lrintf(x[i] * inv)));
}
inline void prep(const one_cpu_fmt*, const float* x, int k, void* xs) {
    Q8g32* o = static_cast<Q8g32*>(xs);
    for (int b = 0; b < k / 32; ++b) quant_block(x + 32 * b, o + b);
}
inline void prep_blocks(const one_cpu_fmt* f, const float* x, int b0, int b1, void* xs, int) {
    Q8g32* o = static_cast<Q8g32*>(xs);
    const int s = (f != nullptr && f->blk_vals >= 32) ? (f->blk_vals / 32) : 1;
    const int q0 = b0 * s, q1 = b1 * s;
    for (int q = q0; q < q1; ++q) quant_block(x + 32 * (q - q0), o + q);
}
inline bool is_lane_type(int t) { return t >= 0 && one_uqk_lane_type((uint32_t)t) != 0; }
inline int row_id(int t) { return is_lane_type(t) ? kOneUqkFmtBase + t : -1; }
inline bool is_float16_type(uint32_t t) { return t == 1u || t == 30u; }

inline size_t f32_act_bytes(const one_cpu_fmt*, int k) { return (size_t)k * sizeof(float); }
inline void f32_prep(const one_cpu_fmt*, const float* x, int k, void* xs) {
    if (k > 0) std::memcpy(xs, x, (size_t)k * sizeof(float));
}
inline void f32_prep_blocks(const one_cpu_fmt*, const float* x, int b0, int b1, void* xs, int) {
    if (b1 > b0) std::memcpy(static_cast<float*>(xs) + b0, x, (size_t)(b1 - b0) * sizeof(float));
}
inline float row_dot_f16_bf16(uint32_t t, const uint8_t* row, int k, const float* xf) {
    float acc = 0.0f;
    for (int j = 0; j < k; ++j) {
        const uint16_t h = (uint16_t)one_uqk_ld16(row + (size_t)j * 2u);
        acc += xf[j] * (t == 1u ? ::strata::kernels::f32_from_f16(h) : ::strata::kernels::f32_from_bf16(h));
    }
    return acc;
}
// One row against one prepared input (the fixed order: k32 = 0, 1, ...; h = 0, 1).
inline float row_dot(uint32_t t, const uint8_t* row, int k, const Q8g32* xq) {
    float acc = 0.0f;
    int8_t q[16];
    const int k_mode = one_uqk_k_type(t);
    for (int k32 = 0; k32 < k / 32; ++k32) {
        for (int h = 0; h < 2; ++h) {
            float dl = 0.0f, ml = 0.0f;
            if (k_mode) one_uqk_dec16_k(t, row, k32, h, q, &dl, &ml, one_uqk_iq4nl_host);
            else one_uqk_dec16_ext(t, row, k32, h, q, &dl, &ml, one_uqk_iq4nl_host, one_uqk_fp4_host, one_uqk_iq1s_host);
            const int8_t* x = xq[k32].qs + 16 * h;
            int32_t dot = 0, xs = 0;
            for (int j = 0; j < 16; ++j) { dot += (int32_t)q[j] * (int32_t)x[j]; xs += x[j]; }
            acc = one_uqk_group(acc, dl, ml, xq[k32].d, xs, dot);
        }
    }
    return acc;
}
inline void rows(const one_cpu_fmt* f, const one_mat* m, int r0, int r1, const float* const* x, const void* const* xs, int n, float* const* y) {
    const uint32_t t = type_of(f);
    if (is_float16_type(t)) {
        for (int i = 0; i < n; ++i) {
            const float* xf = xs[i] != nullptr ? static_cast<const float*>(xs[i]) : x[i];
            for (int r = r0; r < r1; ++r)
                y[i][r - r0] = row_dot_f16_bf16(t, m->w + (size_t)r * m->row_stride, m->k, xf) * m->outer;
        }
        return;
    }
    for (int i = 0; i < n; ++i)
        for (int r = r0; r < r1; ++r)
            y[i][r - r0] = row_dot(t, m->w + (size_t)r * m->row_stride, m->k, static_cast<const Q8g32*>(xs[i])) * m->outer;
}
inline const char* type_name(uint32_t t) {
    switch (t) {
        case 1u:  return "UQK_F16";
        case 2u:  return "UQK_Q4_0";
        case 3u:  return "UQK_Q4_1";
        case 6u:  return "UQK_Q5_0";
        case 7u:  return "UQK_Q5_1";
        case 8u:  return "UQK_Q8_0";
        case 10u: return "UQK_Q2_K";
        case 11u: return "UQK_Q3_K";
        case 12u: return "UQK_Q4_K";
        case 13u: return "UQK_Q5_K";
        case 14u: return "UQK_Q6_K";
        case 19u: return "UQK_IQ1_S";
        case 23u: return "UQK_IQ4_XS";
        case 30u: return "UQK_BF16";
        case 39u: return "UQK_MXFP4";
        case 40u: return "UQK_NVFP4";
        case 42u: return "UQK_Q2_0";
        default:  return "";
    }
}
inline int self_check() {   // one block of Q8_0 (d = 1.0): the row of q = 1..32 against an input of ones gives 528
    uint8_t b[34] = { 0x00, 0x3c };
    for (int j = 0; j < 32; ++j) b[2 + j] = (uint8_t)(j + 1);
    float x[32];
    for (int j = 0; j < 32; ++j) x[j] = 1.0f;
    Q8g32 xq;
    quant_block(x, &xq);
    const float v = row_dot(8u, b, 32, &xq);
    return std::fabs(v - 528.0f) < 1e-3f ? 0 : 1;
}
inline one_cpu_fmt fmt(uint32_t t) {
    one_cpu_fmt f{};
    int bv = 0, bb = 0;
    ::strata::block_geometry(t, bv, bb);
    f.id = kOneUqkFmtBase + (int)t;
    f.name = type_name(t);
    f.blk_vals = bv;
    f.code_bits = 0;
    f.blk_bytes = bb;
    f.act_bytes = is_float16_type(t) ? &f32_act_bytes : &act_bytes;
    f.prep = is_float16_type(t) ? &f32_prep : &prep;
    f.prep_blocks = is_float16_type(t) ? &f32_prep_blocks : &prep_blocks;
    f.rows = &rows;
    f.max_n = 8;
    f.self_check = &self_check;
    f.source = "core/kernels/cpu/rows_uqk.hpp:rows";
    return f;
}
// The 17 types; a type with a row already (any id) keeps that row. Returns the count of new rows. Switch off: 0, nothing registered.
inline int register_missing(FILE* log) {
    if (!on()) return 0;
    static const uint32_t ts[17] = { 1u, 2u, 3u, 6u, 7u, 8u, 10u, 11u, 12u, 13u, 14u, 19u, 23u, 30u, 39u, 40u, 42u };
    int n = 0;
    for (uint32_t t : ts)
        if (strata::one::lane::find_fmt(kOneUqkFmtBase + (int)t) == nullptr) n += strata::one::lane::register_fmt(fmt(t), log);
    if (log != nullptr) std::fprintf(log, "[one-uqk] {\"tp\":\"STATE\",\"lane_rows\":%d,\"types\":\"1,2,3,6,7,8,10,11,12,13,14,19,23,30,39,40,42\"}\n", n);
    return n;
}

}  // namespace strata::one::cpu::uqk
