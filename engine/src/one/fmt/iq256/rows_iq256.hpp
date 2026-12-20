// fmt/iq256/rows_iq256.hpp - E2 unit FMT (plan step E2 wave 1; desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 6, row FMT). ASD-STE100. Host header, C++17.
// The CPU lane rows of the i-quant formats in the ONE row interface (core/kernels/cpu/one_cpu_kernels.hpp): the 256-value types that iq_avx2.cpp reads
// (ggml ids 16, 17, 18, 21, 22, 29) and IQ4_NL (20; 32-value block, Q8_0 input). The core lane (core/one_lane.hpp) runs them: it calls only fmt->prep, prep_blocks, rows and gu_fused.
// LIFTED from the Qwen4 lane module, engine/src/qwen4/qwen4_lane_fmts.hpp lines 40-336 at commit bb3fd89. The bodies keep their behavior (the test engine/tests/one/e2/FMT.sh compares them with the old file).
// FMT-FIX (ESC-PORT-HOLES row N6): register_all is lifted too (old lines 337-362, with the fault helper, old lines 48-55). It reads no loader. The fault tag is ONE_LANE and the log tag is [one-lane].
// NOT lifted: first_missing_row and require_types (old lines 363-387). They read the Qwen4 loader and stay in the family module.
// Holds NO model name, NO model size and NO PC constant. A ggml type id is a property of the kernel (the ids of iq_avx2.cpp and of rows_uqk.hpp), not of the model.
// Parts:
//   (1) The IQ rows: iq256x_supported() types {16, 17, 18, 21, 22, 29}. Id of a row = the ggml type. rows = iq256x_rows (the down form and the generic gate/up form),
//       gu_fused = iq256_gu_rows (the fused gate/up form). Input = ggml Q8_K, made by q8k_quant_avx2. IQ4_NL (20): iq4nl256_down_rows with a Q8_0 input.
//   (3) Every row has a self check (F-LANE-PARITY, run by register_fmt): the row through the one_cpu_fmt interface equals the direct kernel call bit for bit (row offset r0 > 0),
//       a token gives the same bits alone and in a group, and the fused gate/up form equals the generic form (float order only).
// CONTRACT of gu_fused: the lane calls gu_fused for every group of the format and gives it no act_kind and no post_f16. An expert group with swiglu has act_kind 0 and post_f16 = nullptr.
// gu_fused takes the fused kernel only for lim <= 0 and for a up view that lies after the gate view with the same row stride; else it makes gate and up with the generic form and the swiglu_clamp text.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../../core/kernels/cpu/one_act.hpp"
#include "../../core/kernels/cpu/one_cpu_kernels.hpp"
#include "../../core/one_state.hpp"   /* strata_one_fault, strata_one_fatal_exit */
#include "../uqk/rows_uqk.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/f16_bits.hpp"

namespace strata::one::cpu::iq256 {

namespace L = ::strata::one::lane;
namespace K = ::strata::kernels::cpu;
namespace U = ::strata::one::cpu::uqk;

// ---- layout of the inputs (the ggml block layouts that iq_avx2.cpp reads) ----------------------------------------------------------------------------------------------
constexpr int kQ8KVals = 256;      // block_q8_K: QK_K values
constexpr int kQ8KBytes = 292;     // block_q8_K: float d, int8 qs[256], int16 bsums[16]
constexpr int kQ80Vals = 32;       // block_q8_0: QK8_0 values
constexpr int kQ80Bytes = 34;      // block_q8_0: f16 d, int8 qs[32]
constexpr int kTypeIq4Nl = 20;     // the one 32-value IQ type (iq4nl256_down_rows)
constexpr int kScanTypes = 32;     // iq256x_supported() is false from this ggml type up (iq_avx2.cpp:538 names 16, 17, 18, 21, 22, 29)

// ---- small helpers (no model value) ---------------------------------------------------------------------------------------------------------------------------------
// f32 -> f16 bits, round to nearest even (one core implementation in strata/kernels/f16_bits.hpp).
inline uint16_t f32_to_f16(float f) { return ::strata::kernels::f16_from_f32(f); }

inline const char* type_name(int type) {
    switch (type) {
    case 16: return "IQ2_XXS";
    case 17: return "IQ2_XS";
    case 18: return "IQ3_XXS";
    case 20: return "IQ4_NL";
    case 21: return "IQ3_S";
    case 22: return "IQ2_S";
    case 29: return "IQ1_M";
    default: return "";
    }
}

// ---- (1) the IQ rows with the Q8_K input ------------------------------------------------------------------------------------------------------------------------
inline size_t q8k_act_bytes(const one_cpu_fmt*, int k) { return (size_t) (k / kQ8KVals) * (size_t) kQ8KBytes; }
inline void q8k_prep(const one_cpu_fmt*, const float* x, int k, void* xs) { K::q8k_quant_avx2(x, xs, (int64_t) k); }
inline void q8k_prep_blocks(const one_cpu_fmt*, const float* x, int b0, int b1, void* xs, int) {   // x at block b0; the blocks are 256 values (f->blk_vals)
    K::q8k_quant_avx2(x, static_cast<uint8_t*>(xs) + (size_t) b0 * (size_t) kQ8KBytes, (int64_t) (b1 - b0) * kQ8KVals);
}
inline void scale_outer(const one_mat* m, int n, float* const* y, int nr) {
    if (m->outer == 1.0f) return;
    for (int i = 0; i < n; ++i)
        for (int r = 0; r < nr; ++r) y[i][r] *= m->outer;
}
// rows [r0, r1) of the part against n prepared inputs: y[i][r - r0]. The kernel gets the matrix moved to row r0, so every pointer it forms is inside the part.
inline void iq_rows(const one_cpu_fmt* f, const one_mat* m, int r0, int r1, const float* const*, const void* const* xs, int n, float* const* y) {
    const int nr = r1 - r0;
    if (nr <= 0 || n <= 0) return;
    K::iq256x_rows(f->id, m->w + (size_t) r0 * m->row_stride, m->row_stride, m->k, xs, n, y, 0, nr);
    scale_outer(m, n, y, nr);
}

// ---- (1) the fused gate/up form and the IQ4_NL down form ------------------------------------------------------------------------------------------------------
inline bool fused_type(int type) { return type == 16 || type == 17 || type == 18 || type == 21 || type == 22; }   // the types of iq256_gu_rows (iq_avx2.hpp: "IQ2_XXS, IQ2_XS, IQ3_XXS and IQ3_S"; IQ2_S has the same loops)
// gate and up rows [r0, r1) and the activation in one call. act[i][r - r0] = swiglu_clamp(gate, up, lim). See the CONTRACT in the file head.
inline void iq_gu(const one_cpu_fmt* f, const one_mat* gate, const one_mat* up, int r0, int r1, const void* const* xs, int n, float* const* act, float lim) {
    const int nr = r1 - r0;
    if (nr <= 0 || n <= 0) return;
    const bool up_after = reinterpret_cast<uintptr_t>(up->w) > reinterpret_cast<uintptr_t>(gate->w);
    if (lim <= 0.0f && fused_type(f->id) && up_after && up->row_stride == gate->row_stride && up->k == gate->k && gate->outer == 1.0f && up->outer == 1.0f) {
        const size_t up_off = (size_t) (reinterpret_cast<uintptr_t>(up->w) - reinterpret_cast<uintptr_t>(gate->w));
        K::iq256_gu_rows(f->id, gate->w + (size_t) r0 * gate->row_stride, gate->row_stride, up_off, gate->k, xs, n, act, 0, nr);
        return;
    }
    static thread_local std::vector<float> tmp;
    tmp.resize((size_t) 2 * (size_t) n * (size_t) nr);
    float* gp[16];
    float* upp[16];
    const int nn = n < 16 ? n : 16;
    for (int i = 0; i < nn; ++i) { gp[i] = tmp.data() + (size_t) i * (size_t) nr; upp[i] = tmp.data() + (size_t) (nn + i) * (size_t) nr; }
    iq_rows(f, gate, r0, r1, nullptr, xs, nn, gp);
    iq_rows(f, up, r0, r1, nullptr, xs, nn, upp);
    for (int i = 0; i < nn; ++i)
        for (int r = 0; r < nr; ++r) act[i][r] = ::strata::one::cpu::swiglu_clamp(gp[i][r], upp[i][r], lim);
}

// IQ4_NL (20): 32-value blocks, input = ggml Q8_0 (f16 d, 32 int8; ggml quantize_row_q8_0_ref: d = amax / 127, q = roundf(x / d)).
inline size_t q80_act_bytes(const one_cpu_fmt*, int k) { return (size_t) (k / kQ80Vals) * (size_t) kQ80Bytes; }
inline void q80_block(const float* x, uint8_t* o) {
    float amax = 0.0f;
    for (int j = 0; j < kQ80Vals; ++j) amax = std::fmax(amax, std::fabs(x[j]));
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    const uint16_t h = f32_to_f16(d);
    std::memcpy(o, &h, 2);
    for (int j = 0; j < kQ80Vals; ++j) o[2 + j] = (uint8_t) (int8_t) std::lroundf(x[j] * id);
}
inline void q80_prep(const one_cpu_fmt*, const float* x, int k, void* xs) {
    for (int b = 0; b < k / kQ80Vals; ++b) q80_block(x + (size_t) b * kQ80Vals, static_cast<uint8_t*>(xs) + (size_t) b * kQ80Bytes);
}
inline void q80_prep_blocks(const one_cpu_fmt*, const float* x, int b0, int b1, void* xs, int) {   // x at block b0
    for (int b = b0; b < b1; ++b) q80_block(x + (size_t) (b - b0) * kQ80Vals, static_cast<uint8_t*>(xs) + (size_t) b * kQ80Bytes);
}
inline void iq4nl_rows(const one_cpu_fmt*, const one_mat* m, int r0, int r1, const float* const*, const void* const* xs, int n, float* const* y) {
    const int nr = r1 - r0;
    if (nr <= 0 || n <= 0) return;
    K::iq4nl256_down_rows(m->w + (size_t) r0 * m->row_stride, m->row_stride, m->k, xs, n, y, 0, nr);
    scale_outer(m, n, y, nr);
}

// ---- (3) the self checks (F-LANE-PARITY) --------------------------------------------------------------------------------------------------------------------------
// Block bytes of one super-block (256 values; IQ4_NL: 32 values) of the types of the IQ rows (ggml-common.h static_assert: 66, 74, 98, 110, 82, 56, 18).
inline int block_bytes(int type) {
    switch (type) {
    case 16: return 66;
    case 17: return 74;
    case 18: return 98;
    case 20: return 18;
    case 21: return 110;
    case 22: return 82;
    case 29: return 56;
    default: return 0;
    }
}
inline int block_vals(int type) { return type == kTypeIq4Nl ? 32 : 256; }
struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed * 6364136223846793005ULL + 1442695040888963407ULL) {}
    uint32_t next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return (uint32_t) (s >> 33); }
    float unit() { return (float) (next() & 0xffffu) / 32768.0f - 1.0f; }   // [-1, 1)
};
// Random bytes with a finite f16 scale. IQ1_M keeps its f16 in the top nibbles of the 4 scale words (ggml iq1_m_scale_t).
inline void make_weight_blocks(int type, int nblocks, uint64_t seed, uint8_t* out) {
    Lcg g(seed);
    const int bb = block_bytes(type);
    for (int b = 0; b < nblocks; ++b) {
        uint8_t* p = out + (size_t) b * (size_t) bb;
        for (int i = 0; i < bb; ++i) p[i] = (uint8_t) (g.next() >> 3);
        const uint16_t h = f32_to_f16(0.004f + 0.0001f * (float) (g.next() & 63u));
        if (type == 29) {
            uint16_t sc[4];
            std::memcpy(sc, p + 48, 8);
            for (int i = 0; i < 4; ++i) sc[i] = (uint16_t) ((sc[i] & 0x0fffu) | (((h >> (4 * i)) & 0xfu) << 12));
            std::memcpy(p + 48, sc, 8);
        } else {
            std::memcpy(p, &h, 2);
        }
    }
}
inline bool same_bits(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

// The check of one IQ row. k = 2 blocks, R rows (gate, then up), 3 tokens.
//  A: the rows [1, R) through the one_cpu_fmt interface equal the rows 1..R-1 of one direct kernel call over [0, R) bit for bit (row offset r0 > 0).
//  B: a token alone gives the bits of the same token in a group of 3.
//  C: gu_fused (lim 0) equals swiglu of the generic rows (silu * up) within 1e-4 of the largest value; with lim > 0 it equals the generic form bit for bit.
// the format row without a self check (the self check builds it)
inline one_cpu_fmt iq_fmt_base(int type) {
    one_cpu_fmt f{};
    f.id = type;
    f.name = type_name(type);
    f.scale_lut = nullptr;
    f.code_off = 0.0f;
    f.code_bits = 0;
    f.blk_bytes = block_bytes(type);
    f.max_n = 8;   // the kernels hold 8 tokens (y[8] in iq_avx2.cpp)
    f.prep_round_min = 0;
    f.self_check = nullptr;
    if (type == kTypeIq4Nl) {
        f.blk_vals = kQ80Vals;
        f.act_bytes = &q80_act_bytes; f.prep = &q80_prep; f.prep_blocks = &q80_prep_blocks; f.rows = &iq4nl_rows; f.gu_fused = nullptr;
        f.source = "kernels/cpu/iq_avx2.cpp iq4nl256_down_rows (Q8_0 input)";
    } else {
        f.blk_vals = kQ8KVals;
        f.act_bytes = &q8k_act_bytes; f.prep = &q8k_prep; f.prep_blocks = &q8k_prep_blocks; f.rows = &iq_rows; f.gu_fused = &iq_gu;
        f.source = "kernels/cpu/iq_avx2.cpp iq256x_rows, iq256_gu_rows, q8k_quant_avx2";
    }
    return f;
}

inline int iq_selfcheck(int type) {
    if (!L::cpu_avx2_ok()) return 0;   // the row is not registered on such a CPU (register_all); nothing to check
    const one_cpu_fmt f = iq_fmt_base(type);
    constexpr int kK = 512, kR = 6, kNt = 3;
    const int nb = kK / block_vals(type);
    const size_t rs = (size_t) nb * (size_t) block_bytes(type);
    std::vector<uint8_t> w((size_t) 2 * kR * rs + 64);
    make_weight_blocks(type, 2 * kR * nb, 7000u + (uint64_t) type, w.data());
    const size_t ab = f.act_bytes(&f, kK);
    std::vector<float> x((size_t) kNt * kK);
    Lcg g(31u + (uint64_t) type);
    for (auto& v : x) v = g.unit();
    const size_t astride = (ab + 63) & ~(size_t) 63;
    std::vector<uint8_t> abuf(astride * kNt + 64);
    uint8_t* abase = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(abuf.data()) + 63) & ~(uintptr_t) 63);
    const void* xs[kNt];
    for (int t = 0; t < kNt; ++t) { xs[t] = abase + (size_t) t * astride; f.prep(&f, x.data() + (size_t) t * kK, kK, abase + (size_t) t * astride); }
    one_mat gate{w.data(), rs, nullptr, 0, kK, 1.0f, 1, nullptr};
    one_mat up{w.data() + (size_t) kR * rs, rs, nullptr, 0, kK, 1.0f, 1, nullptr};
    // the direct kernel over [0, kR): the reference of A, B and the generic gate and up of C
    std::vector<float> full((size_t) 2 * kNt * kR);   // [gate|up][t][r]
    float* fg[kNt];
    float* fu[kNt];
    for (int t = 0; t < kNt; ++t) { fg[t] = full.data() + (size_t) t * kR; fu[t] = full.data() + (size_t) (kNt + t) * kR; }
    if (type == kTypeIq4Nl) {
        K::iq4nl256_down_rows(gate.w, rs, kK, xs, kNt, fg, 0, kR);
        K::iq4nl256_down_rows(up.w, rs, kK, xs, kNt, fu, 0, kR);
    } else {
        K::iq256x_rows(type, gate.w, rs, kK, xs, kNt, fg, 0, kR);
        K::iq256x_rows(type, up.w, rs, kK, xs, kNt, fu, 0, kR);
    }
    // A
    {
        float out[kNt][kR];
        float* y[kNt];
        for (int t = 0; t < kNt; ++t) y[t] = out[t];
        f.rows(&f, &gate, 1, kR, nullptr, xs, kNt, y);
        for (int t = 0; t < kNt; ++t)
            if (!same_bits(out[t], fg[t] + 1, (size_t) (kR - 1))) return 1;
        // B
        float one[kR];
        float* y1[1] = { one };
        const void* x1[1] = { xs[1] };
        f.rows(&f, &gate, 1, kR, nullptr, x1, 1, y1);
        if (!same_bits(one, fg[1] + 1, (size_t) (kR - 1))) return 2;
    }
    if (f.gu_fused == nullptr) return 0;
    // C
    {
        float out[kNt][kR];
        float* a[kNt];
        for (int t = 0; t < kNt; ++t) a[t] = out[t];
        float mx = 0.0f;
        for (int t = 0; t < kNt; ++t)
            for (int r = 1; r < kR; ++r) mx = std::fmax(mx, std::fabs(::strata::one::cpu::swiglu_clamp(fg[t][r], fu[t][r], 0.0f)));
        f.gu_fused(&f, &gate, &up, 1, kR, xs, kNt, a, 0.0f);
        for (int t = 0; t < kNt; ++t)
            for (int r = 1; r < kR; ++r)
                if (!(std::fabs(out[t][r - 1] - ::strata::one::cpu::swiglu_clamp(fg[t][r], fu[t][r], 0.0f)) <= 1e-4f * mx + 1e-30f)) return 3;
        f.gu_fused(&f, &gate, &up, 1, kR, xs, kNt, a, 3.0f);   // lim > 0: the generic form, bit for bit
        for (int t = 0; t < kNt; ++t)
            for (int r = 1; r < kR; ++r) {
                const float e = ::strata::one::cpu::swiglu_clamp(fg[t][r], fu[t][r], 3.0f);
                if (std::memcmp(&e, &out[t][r - 1], 4) != 0) return 4;
            }
    }
    return 0;
}
template <int T> inline int sc_iq() { return iq_selfcheck(T); }
inline int (*self_check_of(int type))(void) {
    switch (type) {
    case 16: return &sc_iq<16>;
    case 17: return &sc_iq<17>;
    case 18: return &sc_iq<18>;
    case 20: return &sc_iq<20>;
    case 21: return &sc_iq<21>;
    case 22: return &sc_iq<22>;
    case 29: return &sc_iq<29>;
    default: return nullptr;
    }
}
inline one_cpu_fmt iq_fmt(int type) {
    one_cpu_fmt f = iq_fmt_base(type);
    f.self_check = self_check_of(type);
    return f;
}

// ---- the row id of a ggml type ----------------------------------------------------------------------------------------------------------------------------------------
// IQ rows: id = the ggml type. UQK rows: id = 0x5500 + the ggml type (rows_uqk.hpp kOneUqkFmtBase). -1 = no lane row exists for the type.
inline bool is_iq_row_type(int t) { return t == 16 || t == 17 || t == 18 || t == 20 || t == 21 || t == 22 || t == 29; }
inline bool is_uqk_row_type(int t) { return t == 2 || t == 6 || t == 8 || t == 10 || t == 11 || t == 12 || t == 13 || t == 14 || t == 23; }
inline int row_id_of_type(int t) { return is_iq_row_type(t) ? t : (is_uqk_row_type(t) ? U::kOneUqkFmtBase + t : -1); }
// 1 when the text list "A,B,C" (m.fmt.tensor_types: type names of s1_model_facts.py) names `name`
inline bool types_text_has(const char* text, const char* name) {
    if (text == nullptr) return false;
    const size_t n = std::strlen(name);
    const char* p = text;
    while (*p != '\0') {
        const char* e = p;
        while (*e != '\0' && *e != ',') ++e;
        if ((size_t) (e - p) == n && std::strncmp(p, name, n) == 0) return true;
        p = *e == ',' ? e + 1 : e;
    }
    return false;
}

// ---- the fault: one [one-fault] line, exit 2 (the core calls) ------------------------------------------------------------------------------------------------------
[[noreturn]] inline void die(std::FILE* err, const std::string& why) {
    strata_one_fault(err != nullptr ? err : stderr, "ONE_LANE", why.c_str());
    std::fflush(err != nullptr ? err : stderr);
    strata_one_fatal_exit(2);
    std::abort();   // not reached
}

// ---- register_all ------------------------------------------------------------------------------------------------------------------------------------------------------
// Registers the IQ rows (iq256x_supported types; IQ4_NL only when `tensor_types` (the fact m.fmt.tensor_types) names it) and the UQK rows (STRATA_ONE_UQK=1).
// A row whose self check fails is a fault: [one-fault], exit 2. A CPU without AVX2/FMA/F16C gets no IQ row (a log line); the family then faults for a tensor that needs one.
// Returns the count of rows registered by this call.
inline int register_all(std::FILE* log, const char* tensor_types = nullptr) {
    if (log == nullptr) log = stderr;
    int n = 0;
    if (!L::cpu_avx2_ok()) {
        std::fprintf(log, "[one-lane] no AVX2/FMA/F16C: no IQ lane row is registered\n");
    } else {
        for (int t = 0; t < kScanTypes; ++t) {
            if (t == kTypeIq4Nl) continue;
            if (!K::iq256x_supported(t)) continue;
            const int ok = L::register_fmt(iq_fmt(t), log);
            if (!ok) die(log, std::string("the self check of the lane row ") + type_name(t) + " failed (F-LANE-PARITY)");
            n += ok;
        }
        if (types_text_has(tensor_types, "IQ4_NL")) {
            const int ok = L::register_fmt(iq_fmt(kTypeIq4Nl), log);
            if (!ok) die(log, "the self check of the lane row IQ4_NL failed (F-LANE-PARITY)");
            n += ok;
        }
    }
    n += U::register_missing(log);   // STRATA_ONE_UQK unset: 0 rows, no line
    return n;
}

}  // namespace strata::one::cpu::iq256
