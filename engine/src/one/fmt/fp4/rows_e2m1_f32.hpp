// core/kernels/cpu/rows_e2m1_f32.hpp - WP6F, 29 Nov 2026. ASD-STE100. Rows of the 4-bit E2M1 codes with an F32 input (the format SF4 of the Inkling2 pack).
// MOVED TEXT, rename map in mk_wp6f_rows.py: hsum_ps = avx2_hsum_ps (ink_host_avx2.cpp, block sha d0727e672c32); rows_1x and rows_xs = cpuk_sf4_rows and cpuk_sf4_rows_xs (cpuk_avx2_rows.inc, block sha d45492283b58).
// Each (row, input) pair keeps its own 8-lane accumulator: the bits of a row do not depend on the number of rows or inputs of a call (bit for bit as dot_sf4_row).
// The scale table (scale_lut of the format row) is 0.5 x e4m3 and is the data of the engine. outer = the outer scale of the matrix.
#pragma once
#include <algorithm>
#include "../../core/kernels/cpu/one_cpu_kernels.hpp"
#if defined(ONE_CPU_X86)
#include <immintrin.h>
#endif
namespace strata::one::cpu::e2m1_f32 {
#if defined(ONE_CPU_X86)
ONE_CPU_AVX2 inline float hsum_ps(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// ==== ink/cpuk (lever CPUK v3): the SF4 row dots, several chains a pass ==============================================================
// Bit-identical to dot_sf4_row: each (row, input) pair keeps its own 8-lane accumulator, the same two products a block, the same
// scale step in the same block order, the same horizontal sum and final product with w_outer.
#define CPUK_UNPACK(P, B, W0, W1)                                                                  \
    {                                                                                              \
        const __m128i raw_ = _mm_loadl_epi64(reinterpret_cast<const __m128i*>((P) + (size_t)(B) * 8)); \
        const __m128i lo_  = _mm_and_si128(raw_, mask0f);                                          \
        const __m128i hi_  = _mm_and_si128(_mm_srli_epi16(raw_, 4), mask0f);                       \
        const __m128i w8_  = _mm_shuffle_epi8(lut2x, _mm_unpacklo_epi8(lo_, hi_));                 \
        W0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8_));                                        \
        W1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w8_, 8)));                     \
    }
#define CPUK_STEP(ACC, W0, W1, X0, X1, HS)                                                         \
    ACC = _mm256_fmadd_ps(_mm256_fmadd_ps(W0, X0, _mm256_mul_ps(W1, X1)), _mm256_set1_ps(HS), ACC);

ONE_CPU_AVX2 inline void rows_1x(const uint8_t* p, size_t pstride, const uint8_t* sc, size_t sstride, int nrows, float w_outer,
                   const float* x, int cols, const float* half, float* out) noexcept {
    const int nb = cols >> 4;
    const __m128i lut2x  = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    int r = 0;
    for (; r + 4 <= nrows; r += 4) {
        const uint8_t* p0 = p + (size_t)r * pstride;  const uint8_t* s0 = sc + (size_t)r * sstride;
        const uint8_t* p1 = p0 + pstride;             const uint8_t* s1 = s0 + sstride;
        const uint8_t* p2 = p1 + pstride;             const uint8_t* s2 = s1 + sstride;
        const uint8_t* p3 = p2 + pstride;             const uint8_t* s3 = s2 + sstride;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (int b = 0; b < nb; ++b) {
            const __m256 x0 = _mm256_loadu_ps(x + b * 16), x1 = _mm256_loadu_ps(x + b * 16 + 8);
            __m256 w0, w1;
            CPUK_UNPACK(p0, b, w0, w1) CPUK_STEP(a0, w0, w1, x0, x1, half[s0[b]])
            CPUK_UNPACK(p1, b, w0, w1) CPUK_STEP(a1, w0, w1, x0, x1, half[s1[b]])
            CPUK_UNPACK(p2, b, w0, w1) CPUK_STEP(a2, w0, w1, x0, x1, half[s2[b]])
            CPUK_UNPACK(p3, b, w0, w1) CPUK_STEP(a3, w0, w1, x0, x1, half[s3[b]])
        }
        out[r]     = hsum_ps(a0) * w_outer;
        out[r + 1] = hsum_ps(a1) * w_outer;
        out[r + 2] = hsum_ps(a2) * w_outer;
        out[r + 3] = hsum_ps(a3) * w_outer;
    }
    for (; r < nrows; ++r) {
        const uint8_t* p0 = p + (size_t)r * pstride;  const uint8_t* s0 = sc + (size_t)r * sstride;
        __m256 a0 = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const __m256 x0 = _mm256_loadu_ps(x + b * 16), x1 = _mm256_loadu_ps(x + b * 16 + 8);
            __m256 w0, w1;
            CPUK_UNPACK(p0, b, w0, w1) CPUK_STEP(a0, w0, w1, x0, x1, half[s0[b]])
        }
        out[r] = hsum_ps(a0) * w_outer;
    }
}

ONE_CPU_AVX2 inline void rows_xs(const uint8_t* p, size_t pstride, const uint8_t* sc, size_t sstride, int nrows, float w_outer,
                      const float* const* xs, int T, int cols, const float* half, float* out) noexcept {
    const int nb = cols >> 4;
    const __m128i lut2x  = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* p0 = p + (size_t)r * pstride;  const uint8_t* s0 = sc + (size_t)r * sstride;
        float* o = out + (size_t)r * T;
        int t = 0;
        for (; t + 4 <= T; t += 4) {
            const float* xa = xs[t]; const float* xb = xs[t + 1]; const float* xc = xs[t + 2]; const float* xd = xs[t + 3];
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            for (int b = 0; b < nb; ++b) {
                __m256 w0, w1;
                CPUK_UNPACK(p0, b, w0, w1)
                const float hs = half[s0[b]];
                CPUK_STEP(a0, w0, w1, _mm256_loadu_ps(xa + b * 16), _mm256_loadu_ps(xa + b * 16 + 8), hs)
                CPUK_STEP(a1, w0, w1, _mm256_loadu_ps(xb + b * 16), _mm256_loadu_ps(xb + b * 16 + 8), hs)
                CPUK_STEP(a2, w0, w1, _mm256_loadu_ps(xc + b * 16), _mm256_loadu_ps(xc + b * 16 + 8), hs)
                CPUK_STEP(a3, w0, w1, _mm256_loadu_ps(xd + b * 16), _mm256_loadu_ps(xd + b * 16 + 8), hs)
            }
            o[t] = hsum_ps(a0) * w_outer; o[t + 1] = hsum_ps(a1) * w_outer;
            o[t + 2] = hsum_ps(a2) * w_outer; o[t + 3] = hsum_ps(a3) * w_outer;
        }
        if (t + 2 <= T) {
            const float* xa = xs[t]; const float* xb = xs[t + 1];
            __m256 a0 = _mm256_setzero_ps(), a1 = a0;
            for (int b = 0; b < nb; ++b) {
                __m256 w0, w1;
                CPUK_UNPACK(p0, b, w0, w1)
                const float hs = half[s0[b]];
                CPUK_STEP(a0, w0, w1, _mm256_loadu_ps(xa + b * 16), _mm256_loadu_ps(xa + b * 16 + 8), hs)
                CPUK_STEP(a1, w0, w1, _mm256_loadu_ps(xb + b * 16), _mm256_loadu_ps(xb + b * 16 + 8), hs)
            }
            o[t] = hsum_ps(a0) * w_outer; o[t + 1] = hsum_ps(a1) * w_outer;
            t += 2;
        }
        if (t < T) {
            const float* xa = xs[t];
            __m256 a0 = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                __m256 w0, w1;
                CPUK_UNPACK(p0, b, w0, w1)
                CPUK_STEP(a0, w0, w1, _mm256_loadu_ps(xa + b * 16), _mm256_loadu_ps(xa + b * 16 + 8), half[s0[b]])
            }
            o[t] = hsum_ps(a0) * w_outer;
        }
    }
}
#undef CPUK_UNPACK
#undef CPUK_STEP


#endif
// rows [r0, r1) of the matrix m for n inputs (n <= 8): y[i][r - r0]
inline void rows(const one_cpu_fmt* f, const one_mat* m, int r0, int r1, const float* const* x, const void* const* /*xs*/, int n, float* const* y) {
#if defined(ONE_CPU_X86)
    const uint8_t* p = m->w + (size_t) r0 * m->row_stride;
    const uint8_t* sc = m->sc + (size_t) r0 * m->sc_stride;
    if (n == 1) { rows_1x(p, m->row_stride, sc, m->sc_stride, r1 - r0, m->outer, x[0], m->k, f->scale_lut, y[0]); return; }
    constexpr int RB = 32;
    float tmp[RB * 8];
    for (int a = 0; a < r1 - r0; a += RB) {
        const int nr = std::min(RB, r1 - r0 - a);
        rows_xs(p + (size_t) a * m->row_stride, m->row_stride, sc + (size_t) a * m->sc_stride, m->sc_stride, nr, m->outer, x, n, m->k, f->scale_lut, tmp);
        for (int r = 0; r < nr; ++r)
            for (int t = 0; t < n; ++t) y[t][a + r] = tmp[r * n + t];
    }
#else
    (void) f; (void) m; (void) r0; (void) r1; (void) x; (void) n; (void) y;
#endif
}
// The format row. half = 0.5 x e4m3 table (data of the engine); self_check = the check of the engine against its own scalar row (may be nullptr).
inline one_cpu_fmt make_fmt(int id, const char* name, const float* half, int (*self_check)(void) = nullptr) {
    one_cpu_fmt f{};
    f.id = id; f.name = name; f.blk_vals = 16; f.code_bits = 4; f.blk_bytes = 0; f.scale_lut = half; f.code_off = 0.0f;
    f.rows = &rows; f.max_n = 8; f.prep_round_min = 0; f.self_check = self_check;
    f.source = "core/kernels/cpu/rows_e2m1_f32.hpp (text of cpuk_avx2_rows.inc)";
    return f;
}
}  // namespace strata::one::cpu::e2m1_f32
