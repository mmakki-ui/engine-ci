// core/kernels/cpu/rows_lin_q8.hpp - WP6F, 29 Nov 2026. ASD-STE100. Rows of linear codes (1.5, 2, 3, 4, 5, 6 and 8 bits) with an int8 input in blocks of 64 values.
// MOVED TEXT, rename map in mk_wp6f_rows.py (block sha in brackets): hsum_epi32 [bcdefa7d510d], dot_u8_i8_64 [80ee2e96b438], s15_unpack64_local [7268a32e4297], s3_unpack32 [e59156c742a8] (the v3 form: the same 64 values
// as the scalar loop of dot_sub64), dot_sub64 = dot_sk_sub64 [0d4a85ed7136] (ink_host_avx2.cpp), quant_q8_1 [e25def111a22] (ink_hybrid.cuh quant_q8_1_h), the trit table (s15_trit_lut_h).
// The kind of the format = code_bits of its row (1 = the trit form S1_5). A block of a row: 2 bytes of scale, 4 bytes of sub-scales, then the codes; blk_bytes = the bytes of one block of 256 values.
// unit_rows 1: the gate and up form (row r = 9 blocks at w + r * row_stride). unit_rows 2: the down form (the rows 2p and 2p+1 share the blocks of unit p).
#pragma once
#include <algorithm>
#include <cmath>
#include "../../core/kernels/cpu/one_act.hpp"
#include "../../core/kernels/cpu/one_cpu_kernels.hpp"
#if defined(ONE_CPU_X86)
#include <immintrin.h>
#endif
namespace strata::one::cpu::lin_q8 {
struct alignas(16) Q8g64 {   // the layout of the parent block: 80 bytes
    int8_t qs[64];
    float d;
    float s;   // d * sum(qs)
};
static_assert(sizeof(Q8g64) == 80, "Q8g64 must be 80 B");
constexpr bool kS3Fast = true;   // the lane uses the v3 unpack of the 3-bit codes (the parent flag g_cpuk_s3 is set when the lane is on)
constexpr int kFmtS1_5 = 1, kFmtS2_K = 2, kFmtS3_K = 3, kFmtS4_K = 4, kFmtS5_K = 5, kFmtS6_K = 6, kFmtS8_K = 8;
using strata::one::cpu::f16_to_f32;
inline void quant_q8_1(const float* x, Q8g64* out, int cols) noexcept {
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

// the trit table of the 1.5-bit form (thread safe static, the text of the parent)
inline const int8_t (*trit_lut() noexcept)[5] {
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
#if defined(ONE_CPU_X86)
ONE_CPU_AVX2 inline int32_t hsum_epi32(__m256i v) noexcept {
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

ONE_CPU_AVX2 inline int32_t dot_u8_i8_64(__m256i u0, __m256i u1, const int8_t* qs) noexcept {
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs));
    const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32));
    const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, q0), ones);
    const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, q1), ones);
    return hsum_epi32(_mm256_add_epi32(p0, p1));
}

ONE_CPU_AVX2 inline void s15_unpack64_local(const uint8_t* pl, int g, int8_t out[64], const int8_t (*lut)[5]) noexcept {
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

// ink/cpuk: 32 S3_K values (value n: 2 low bits at bit 2 (n & 3) of p[n >> 2], the high bit at bit (n & 7) of hp[n >> 3]) as 32 bytes,
// the bytes that the scalar loop of dot_sub64 writes to u[0..31] (p, hp) and u[32..63] (p + 8, hp + 4).
ONE_CPU_AVX2 inline __m256i s3_unpack32(const uint8_t* p, const uint8_t* hp) noexcept {
    const __m256i rep4 = _mm256_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
    const __m256i rep8 = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i a = _mm256_shuffle_epi8(_mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))), rep4);   // byte n = p[n >> 2]
    const __m256i h = _mm256_shuffle_epi8(_mm256_broadcastd_epi32(_mm_loadu_si32(hp)), rep8);                                   // byte n = hp[n >> 3]
    const __m256i m0 = _mm256_set1_epi32(0x00000003), m1 = _mm256_set1_epi32(0x00000300);
    const __m256i m2 = _mm256_set1_epi32(0x00030000), m3 = _mm256_set1_epi32(0x03000000);
    const __m256i low = _mm256_or_si256(
        _mm256_or_si256(_mm256_and_si256(a, m0), _mm256_and_si256(_mm256_srli_epi16(a, 2), m1)),
        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), m2), _mm256_and_si256(_mm256_srli_epi16(a, 6), m3)));
    const __m256i bit = _mm256_set1_epi64x((long long)0x8040201008040201ull);            // byte n: 1 << (n & 7)
    const __m256i high = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(h, bit), bit), _mm256_set1_epi8(4));
    return _mm256_or_si256(low, high);
}

ONE_CPU_AVX2 inline float dot_sub64(const uint8_t* pl, int fmt, int g, const int8_t* qs, float x_d, float x_s,
                   float eff, const int8_t (*s15_lut)[5]) noexcept {
    int32_t isum = 0;
    if (fmt == kFmtS1_5) {
        alignas(32) int8_t tr[64];
        s15_unpack64_local(pl, g, tr, s15_lut);
        const __m256i bias = _mm256_set1_epi8(1);
        const __m256i u0 = _mm256_add_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(tr)), bias);
        const __m256i u1 = _mm256_add_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(tr + 32)), bias);
        isum = dot_u8_i8_64(u0, u1, qs);
        return eff * (x_d * (float)isum - x_s);
    } else if (fmt == kFmtS4_K) {
        const uint8_t* p = pl + g * 32;
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16));
        const __m128i lo0 = _mm_and_si128(v0, m0f), hi0 = _mm_and_si128(_mm_srli_epi16(v0, 4), m0f);
        const __m128i lo1 = _mm_and_si128(v1, m0f), hi1 = _mm_and_si128(_mm_srli_epi16(v1, 4), m0f);
        const __m256i u0 = _mm256_set_m128i(_mm_unpackhi_epi8(lo0, hi0), _mm_unpacklo_epi8(lo0, hi0));
        const __m256i u1 = _mm256_set_m128i(_mm_unpackhi_epi8(lo1, hi1), _mm_unpacklo_epi8(lo1, hi1));
        isum = dot_u8_i8_64(u0, u1, qs);
        return eff * (x_d * (float)isum - 7.5f * x_s);
    } else if (fmt == kFmtS8_K) {
        const int8_t* p = reinterpret_cast<const int8_t*>(pl + g * 64);
        const __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32));
        const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs));
        const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32));
        const __m256i ones = _mm256_set1_epi16(1);
        const __m256i a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(p0), _mm256_sign_epi8(q0, p0)), ones);
        const __m256i a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(p1), _mm256_sign_epi8(q1, p1)), ones);
        isum = hsum_epi32(_mm256_add_epi32(a0, a1));
        return eff * x_d * (float)isum;
    } else {
        alignas(32) uint8_t u[64];
        if (fmt == kFmtS2_K) {
            const uint8_t* p = pl + g * 16;
            for (int i = 0; i < 16; ++i) {
                const uint8_t b = p[i];
                u[4 * i + 0] = (uint8_t)(b & 3u);
                u[4 * i + 1] = (uint8_t)((b >> 2) & 3u);
                u[4 * i + 2] = (uint8_t)((b >> 4) & 3u);
                u[4 * i + 3] = (uint8_t)(b >> 6);
            }
            isum = dot_u8_i8_64(_mm256_load_si256(reinterpret_cast<const __m256i*>(u)),
                                     _mm256_load_si256(reinterpret_cast<const __m256i*>(u + 32)), qs);
            return eff * (x_d * (float)isum - 1.5f * x_s);
        } else if (fmt == kFmtS3_K) {
            const uint8_t* p = pl + g * 16;
            const uint8_t* hp = pl + 64 + g * 8;
            if (kS3Fast) {   // ink/cpuk: the same 64 values without the scalar loop; the same sum and the same float step
                isum = dot_u8_i8_64(s3_unpack32(p, hp), s3_unpack32(p + 8, hp + 4), qs);
                return eff * (x_d * (float)isum - 3.5f * x_s);
            }
            for (int i = 0; i < 8; ++i) {
                const uint8_t b0 = p[2 * i], b1 = p[2 * i + 1], h = hp[i];
                u[8 * i + 0] = (uint8_t)((b0 & 3u) | ((h & 1u) << 2));
                u[8 * i + 1] = (uint8_t)(((b0 >> 2) & 3u) | (((h >> 1) & 1u) << 2));
                u[8 * i + 2] = (uint8_t)(((b0 >> 4) & 3u) | (((h >> 2) & 1u) << 2));
                u[8 * i + 3] = (uint8_t)((b0 >> 6) | (((h >> 3) & 1u) << 2));
                u[8 * i + 4] = (uint8_t)((b1 & 3u) | (((h >> 4) & 1u) << 2));
                u[8 * i + 5] = (uint8_t)(((b1 >> 2) & 3u) | (((h >> 5) & 1u) << 2));
                u[8 * i + 6] = (uint8_t)(((b1 >> 4) & 3u) | (((h >> 6) & 1u) << 2));
                u[8 * i + 7] = (uint8_t)((b1 >> 6) | (((h >> 7) & 1u) << 2));
            }
            isum = dot_u8_i8_64(_mm256_load_si256(reinterpret_cast<const __m256i*>(u)),
                                     _mm256_load_si256(reinterpret_cast<const __m256i*>(u + 32)), qs);
            return eff * (x_d * (float)isum - 3.5f * x_s);
        } else if (fmt == kFmtS5_K) {
            const uint8_t* p = pl + g * 32;
            const uint8_t* hp = pl + 128 + g * 8;
            for (int i = 0; i < 8; ++i) {
                const uint8_t h = hp[i];
                for (int k = 0; k < 4; ++k) {
                    const uint8_t b = p[4 * i + k];
                    u[8 * i + 2 * k + 0] = (uint8_t)((b & 0xFu) | (((h >> (2 * k)) & 1u) << 4));
                    u[8 * i + 2 * k + 1] = (uint8_t)((b >> 4) | (((h >> (2 * k + 1)) & 1u) << 4));
                }
            }
            isum = dot_u8_i8_64(_mm256_load_si256(reinterpret_cast<const __m256i*>(u)),
                                     _mm256_load_si256(reinterpret_cast<const __m256i*>(u + 32)), qs);
            return eff * (x_d * (float)isum - 15.5f * x_s);
        } else if (fmt == kFmtS6_K) {
            const uint8_t* p = pl + g * 32;
            const uint8_t* hp = pl + 128 + g * 16;
            for (int i = 0; i < 16; ++i) {
                const uint8_t h = hp[i], b0 = p[2 * i], b1 = p[2 * i + 1];
                u[4 * i + 0] = (uint8_t)((b0 & 0xFu) | ((h & 3u) << 4));
                u[4 * i + 1] = (uint8_t)((b0 >> 4) | (((h >> 2) & 3u) << 4));
                u[4 * i + 2] = (uint8_t)((b1 & 0xFu) | (((h >> 4) & 3u) << 4));
                u[4 * i + 3] = (uint8_t)((b1 >> 4) | ((h >> 6) << 4));
            }
            isum = dot_u8_i8_64(_mm256_load_si256(reinterpret_cast<const __m256i*>(u)),
                                     _mm256_load_si256(reinterpret_cast<const __m256i*>(u + 32)), qs);
            return eff * (x_d * (float)isum - 31.5f * x_s);
        }
    }
    return 0.0f;
}

#endif
// the parent call of dot_sk_sub64_h: the block and its sums, the trit table
#if defined(ONE_CPU_X86)
ONE_CPU_AVX2 inline float dot_sub64(const uint8_t* pl, int fmt, int g, const Q8g64& xb, float eff) noexcept {
    return dot_sub64(pl, fmt, g, xb.qs, xb.d, xb.s, eff, trit_lut());
}
// one row of 9 blocks (gate or up): the sum in the order of the parent (block s, sub-block sg)
ONE_CPU_AVX2 inline float row_sum(int kind, int sb, int nblk, const uint8_t* row, const Q8g64* xq) noexcept {
    float g = 0.0f;
    for (int s = 0; s < nblk; ++s) {
        const uint8_t* bg = row + s * sb;
        uint16_t dg;
        std::memcpy(&dg, bg, 2);
        const float Dg = f16_to_f32(dg);
        for (int sg = 0; sg < 4; ++sg) g += dot_sub64(bg + 6, kind, sg, xq[s * 4 + sg], Dg * ((float)bg[2 + sg] * (1.0f / 255.0f)));
    }
    return g;
}
#endif
// rows [r0, r1) for n inputs; y[i][r - r0]. unit_rows 2: r0 and r1 are even.
inline void rows(const one_cpu_fmt* f, const one_mat* m, int r0, int r1, const float* const* /*x*/, const void* const* xs, int n, float* const* y) {
#if defined(ONE_CPU_X86)
    const int kind = f->code_bits, sb = f->blk_bytes;
    if (m->unit_rows == 1) {
        const int nblk = m->k / 256;
        for (int r = r0; r < r1; ++r) {
            const uint8_t* row = m->w + (size_t) r * m->row_stride;
            for (int i = 0; i < n; ++i) y[i][r - r0] = row_sum(kind, sb, nblk, row, static_cast<const Q8g64*>(xs[i]));
        }
        return;
    }
    const int nblk = (m->k / 64) * 2 / 4, half = m->k / 64;
    for (int pr = r0 / 2; pr < r1 / 2; ++pr) {
        const uint8_t* blk0 = m->w + (size_t) pr * m->row_stride;
        for (int i = 0; i < n; ++i) {
            const Q8g64* hq = static_cast<const Q8g64*>(xs[i]);
            float y0 = 0.0f, y1 = 0.0f;
            for (int s = 0; s < nblk; ++s) {
                const uint8_t* b = blk0 + s * sb;
                uint16_t d16;
                std::memcpy(&d16, b, 2);
                const float Dsc = f16_to_f32(d16);
                for (int sg = 0; sg < 4; ++sg) {
                    const int sub_g = s * 4 + sg;
                    const float eff = Dsc * ((float)b[2 + sg] * (1.0f / 255.0f));
                    if (sub_g < half) y0 += dot_sub64(b + 6, kind, sg, hq[sub_g], eff);
                    else              y1 += dot_sub64(b + 6, kind, sg, hq[sub_g - half], eff);
                }
            }
            y[i][2 * pr - r0] = y0;
            y[i][2 * pr + 1 - r0] = y1;
        }
    }
#else
    (void) f; (void) m; (void) r0; (void) r1; (void) xs; (void) n; (void) y;
#endif
}
inline size_t act_bytes(const one_cpu_fmt*, int k) { return (size_t)(k / 64) * sizeof(Q8g64); }
inline void prep(const one_cpu_fmt*, const float* x, int k, void* xs) { quant_q8_1(x, static_cast<Q8g64*>(xs), k); }
// The format row of the kind (the id and the block bytes are the data of the pack; prep_round_min = the data of the engine: 0 = never).
inline one_cpu_fmt make_fmt(int id, const char* name, int kind, int blk_bytes, float code_off, int prep_round_min = 0, int (*self_check)(void) = nullptr) {
    one_cpu_fmt f{};
    f.id = id; f.name = name; f.blk_vals = 64; f.code_bits = kind; f.blk_bytes = blk_bytes; f.scale_lut = nullptr; f.code_off = code_off;
    f.act_bytes = &act_bytes; f.prep = &prep; f.rows = &rows; f.max_n = 8; f.prep_round_min = prep_round_min; f.self_check = self_check;
    f.source = "core/kernels/cpu/rows_lin_q8.hpp (the parent text of dot_sk_sub64, quant_q8_1_h, cpuk_gu_range, cpuk_dn_range: mk_wp6f_rows.py)";
    return f;
}
}  // namespace strata::one::cpu::lin_q8
