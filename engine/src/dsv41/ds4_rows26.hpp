// ds4_rows26.inl - lane-v26: a decoded word's CPU-lane rows (one token) of IQ1_M (29), IQ2_XXS (16) and IQ2_XS (17), R rows a pass,
// with the decode moved off the vector shuffle port.  ggml-cpu's AVX2 dots to the bit (ggml_vec_dot_iq1_m_q8_K, _iq2_xxs_q8_K,
// _iq2_xs_q8_K, arch/x86/quants.c): per 256-value block the same eight int32 lanes (lane l: values 4l .. 4l+3 of each 32-value chunk
// times its scale, the chunks summed - integers, so any order of the sums gives the same lanes), then ggml's float steps in ggml's
// order: fma(d, float(lanes), acc) block by block, ggml's hsum_float_8, the format's constant.  What differs is only how the integers
// are made:
//  - grid entries and sign masks come as four 8-byte broadcast loads and three dword blends (ggml: scalar loads and pinsrq /
//    inserti128, three shuffle-port uops a vector), the scale vectors from small tables (ggml: movd + broadcast / pshufb);
//  - IQ1_M: (grid + 1) in {0, 1, 2} times q8 by one maddubs, minus the activation's pair sums (made once a call) - the same int16 as
//    ggml's sign / sign / maddubs; the delta term as the pair sums times (delta x scale) - ggml's sign(q8, delta) then maddubs(1, .)
//    gives the same int16 because Q8_K's values are within [-127, 127] (quantize_row_q8_K: iscale = -127 / max);
//  - multiply-adds as AVX-VNNI vpdpwssd (the same int32 sums as madd + add).
// Needs ggml-common.h's block types and grids (GGML_COMMON_DECL_CPP / GGML_COMMON_IMPL_CPP) before it, and AVX2, FMA, F16C,
// BMI2 and AVX-VNNI in the file's flags; elsewhere R26_ROWS is 0 and nothing here exists.
#pragma once
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && defined(__BMI2__) && defined(__AVXVNNI__)
#define R26_ROWS 1
#include <immintrin.h>

#include <cstdint>
#include <cstring>
#include <vector>

namespace r26 {

inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline __m256i bq(const uint64_t* t, unsigned i) { return _mm256_castpd_si256(_mm256_broadcast_sd((const double*) (t + i))); }
// qwords (t[a], t[b], t[c], t[d]) = _mm256_set_epi64x(t[d], t[c], t[b], t[a]) without the shuffle port
inline __m256i tab4(const uint64_t* t, unsigned a, unsigned b, unsigned c, unsigned d) {
    return _mm256_blend_epi32(_mm256_blend_epi32(bq(t, a), bq(t, b), 0x0C), _mm256_blend_epi32(bq(t, c), bq(t, d), 0xC0), 0xF0);
}
inline __m256i ld(const void* p) { return _mm256_loadu_si256((const __m256i*) p); }
inline float hsum8(__m256 x) {   // ggml's hsum_float_8: the same additions in the same order
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

struct Tabs {
    alignas(64) uint64_t signs[128];   // ksigns_iq2xs[i]'s 8 bits -> 8 bytes, 0xFF (bit set) / 0x01
    alignas(64) int16_t sc32[16][16];  // IQ2_XXS: all 16 lanes 2 s + 1
    alignas(64) int16_t sc16[256][16]; // IQ2_XS: lanes 0-7 2 (b & 15) + 1, lanes 8-15 2 (b >> 4) + 1
    alignas(64) int16_t sc1m[64][16];  // IQ1_M chunk: lanes 0-7 2 (x & 7) + 1, lanes 8-15 2 (x >> 3) + 1
    alignas(64) int16_t dl[16][16];    // IQ1_M: int16 lane p -1 where bit p / 4 is set (the group's delta sign), else 1
    alignas(64) uint64_t g1[2048];     // iq1s_grid with 1 added to every byte: {-1, 0, 1} -> {0, 1, 2}
    alignas(64) uint64_t dk[16][4];    // K: qword k = 9 in every byte where bit k is set (the group's delta -1), else 7
};
inline const Tabs& tabs() {
    static const Tabs* t = [] {
        Tabs* p = new Tabs();
        for (int i = 0; i < 128; ++i) {
            uint64_t v = 0;
            for (int k = 0; k < 8; ++k) v |= (uint64_t) (((ksigns_iq2xs[i] >> k) & 1) ? 0xFFu : 0x01u) << (8 * k);
            p->signs[i] = v;
        }
        for (int s = 0; s < 16; ++s)
            for (int l = 0; l < 16; ++l) p->sc32[s][l] = (int16_t) (2 * s + 1);
        for (int b = 0; b < 256; ++b)
            for (int l = 0; l < 8; ++l) p->sc16[b][l] = (int16_t) (2 * (b & 15) + 1), p->sc16[b][l + 8] = (int16_t) (2 * (b >> 4) + 1);
        for (int x = 0; x < 64; ++x)
            for (int l = 0; l < 8; ++l) p->sc1m[x][l] = (int16_t) (2 * (x & 7) + 1), p->sc1m[x][l + 8] = (int16_t) (2 * ((x >> 3) & 7) + 1);
        for (int m = 0; m < 16; ++m)
            for (int l = 0; l < 16; ++l) p->dl[m][l] = (int16_t) (((m >> (l / 4)) & 1) ? -1 : 1);
        for (int m = 0; m < 16; ++m)
            for (int k = 0; k < 4; ++k) p->dk[m][k] = ((m >> k) & 1) ? 0x0909090909090909ull : 0x0707070707070707ull;
        for (int e = 0; e < 2048; ++e) {
            uint64_t v = 0;
            for (int k = 0; k < 8; ++k) v |= (uint64_t) (uint8_t) ((int8_t) (iq1s_grid[e] >> (8 * k)) + 1) << (8 * k);
            p->g1[e] = v;
        }
        return p;
    }();
    return *t;
}

// IQ2_XXS (66-byte blocks: f16 d, then per 32-value chunk 4 grid bytes and a u32 of four 7-bit sign indices + a 4-bit scale)
template <int R>
inline void iq2xxs_pass(const uint8_t* w, size_t rb, int nb, const block_q8_K* y, float* out) {
    const Tabs& T = tabs();
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t* q8 = y[i].qs;
        for (int r = 0; r < R; ++r) {
            const uint8_t* b = w + (size_t) r * rb + (size_t) i * 66;
            _mm_prefetch((const char*) b + 1024, _MM_HINT_T0);
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
#pragma GCC unroll 8
            for (int c = 0; c < 8; ++c) {
                const uint8_t* q = b + 2 + 8 * c;
                const uint32_t s = u32(q + 4);
                const __m256i g = tab4(iq2xxs_grid, q[0], q[1], q[2], q[3]);
                const __m256i sg = tab4(T.signs, s & 127, (s >> 7) & 127, (s >> 14) & 127, (s >> 21) & 127);
                const __m256i p = _mm256_maddubs_epi16(g, _mm256_sign_epi8(ld(q8 + 32 * c), sg));
                if (c & 1) a1 = _mm256_dpwssd_avx_epi32(a1, p, ld(T.sc32[s >> 28]));
                else a0 = _mm256_dpwssd_avx_epi32(a0, p, ld(T.sc32[s >> 28]));
            }
            const float d = _cvtsh_ss(u16(b)) * y[i].d;   // (ggml: GGML_CPU_FP16_TO_FP32(x.d) * y.d)
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(a0, a1)), acc[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = 0.125f * hsum8(acc[r]);
}

// IQ2_XS (74-byte blocks: f16 d, 32 u16 (9-bit grid index + 7-bit sign index), 8 scale bytes - two 4-bit scales a 32-value chunk)
template <int R>
inline void iq2xs_pass(const uint8_t* w, size_t rb, int nb, const block_q8_K* y, float* out) {
    const Tabs& T = tabs();
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t* q8 = y[i].qs;
        for (int r = 0; r < R; ++r) {
            const uint8_t* b = w + (size_t) r * rb + (size_t) i * 74;
            _mm_prefetch((const char*) b + 1024, _MM_HINT_T0);
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
#pragma GCC unroll 8
            for (int c = 0; c < 8; ++c) {
                const uint8_t* q = b + 2 + 8 * c;
                const unsigned v0 = u16(q), v1 = u16(q + 2), v2 = u16(q + 4), v3 = u16(q + 6);
                const __m256i g = tab4(iq2xs_grid, v0 & 511, v1 & 511, v2 & 511, v3 & 511);
                const __m256i sg = tab4(T.signs, v0 >> 9, v1 >> 9, v2 >> 9, v3 >> 9);
                const __m256i p = _mm256_maddubs_epi16(g, _mm256_sign_epi8(ld(q8 + 32 * c), sg));
                if (c & 1) a1 = _mm256_dpwssd_avx_epi32(a1, p, ld(T.sc16[b[66 + c]]));
                else a0 = _mm256_dpwssd_avx_epi32(a0, p, ld(T.sc16[b[66 + c]]));
            }
            const float d = _cvtsh_ss(u16(b)) * y[i].d;
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(a0, a1)), acc[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = 0.125f * hsum8(acc[r]);
}

// IQ1_M (56-byte blocks: qs[32] low grid-index bytes, qh[16] a nibble a group (3 high index bits + the delta sign), 4 u16 of 3-bit
// scales with the block's f16 in their top nibbles).  P: the activation's pair sums maddubs(1, q8), 16 int16 a chunk, 128 a block.
template <int R>
inline void iq1m_pass(const uint8_t* w, size_t rb, int nb, const block_q8_K* y, const int16_t* P, float* out) {
    const Tabs& T = tabs();
    __m256 acc1[R], acc2[R];
    for (int r = 0; r < R; ++r) acc1[r] = acc2[r] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t* q8 = y[i].qs;
        const int16_t* Pi = P + (size_t) i * 128;
        for (int r = 0; r < R; ++r) {
            const uint8_t* b = w + (size_t) r * rb + (size_t) i * 56;
            _mm_prefetch((const char*) b + 1024, _MM_HINT_T0);
            const uint8_t* qh = b + 32;
            const uint8_t* sc = b + 48;
            const uint16_t f16 = (uint16_t) ((u16(sc) >> 12) | ((u16(sc + 2) >> 8) & 0x00f0) | ((u16(sc + 4) >> 4) & 0x0f00) |
                                             (u16(sc + 6) & 0xf000));
            __m256i s1a = _mm256_setzero_si256(), s1b = s1a, s2a = s1a, s2b = s1a;
#pragma GCC unroll 8
            for (int c = 0; c < 8; ++c) {
                const unsigned h = u16(qh + 2 * c);
                const uint8_t* q = b + 4 * c;
                const __m256i g = tab4(T.g1, q[0] | ((h << 8) & 0x700), q[1] | ((h << 4) & 0x700), q[2] | (h & 0x700),
                                       q[3] | ((h >> 4) & 0x700));
                const __m256i scv = ld(T.sc1m[(u16(sc + 2 * (c >> 1)) >> (6 * (c & 1))) & 63]);
                const __m256i dsc = _mm256_sign_epi16(scv, ld(T.dl[_pext_u32(h, 0x8888u)]));
                const __m256i p2 = ld(Pi + 16 * c);
                const __m256i t = _mm256_sub_epi16(_mm256_maddubs_epi16(g, ld(q8 + 32 * c)), p2);
                if (c & 1) {
                    s1b = _mm256_dpwssd_avx_epi32(s1b, t, scv);
                    s2b = _mm256_dpwssd_avx_epi32(s2b, p2, dsc);
                } else {
                    s1a = _mm256_dpwssd_avx_epi32(s1a, t, scv);
                    s2a = _mm256_dpwssd_avx_epi32(s2a, p2, dsc);
                }
            }
            const __m256 d = _mm256_set1_ps(y[i].d * _cvtsh_ss(f16));   // (ggml: y.d * GGML_CPU_FP16_TO_FP32(scale.f16))
            acc1[r] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_add_epi32(s1a, s1b)), acc1[r]);
            acc2[r] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_add_epi32(s2a, s2b)), acc2[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc1[r]) + IQ1M_DELTA * hsum8(acc2[r]);
}
inline void pair_sums(const block_q8_K* y, int nb, int16_t* P) {
    const __m256i one = _mm256_set1_epi8(1);
    for (int i = 0; i < nb; ++i)
        for (int c = 0; c < 8; ++c)
            _mm256_storeu_si256((__m256i*) (P + ((size_t) i * 8 + c) * 16), _mm256_maddubs_epi16(one, ld(y[i].qs + 32 * c)));
}

// ---- G: the grid entries (and IQ2's sign masks) by hardware gathers from indices made in vector registers - the scalar index
// arithmetic (k26-1: ~20-30 integer instructions a 32-value chunk in R1, the reason it lost) leaves the integer ports.  The same
// integer lanes and float steps as R1 (so ggml's bits).  One row a pass.
inline float iq2xxs_grow(const uint8_t* row, int nb, const block_q8_K* y) {
    const Tabs& T = tabs();
    const __m128i sh = _mm_setr_epi32(0, 7, 14, 21), m127 = _mm_set1_epi32(127);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t* q8 = y[i].qs;
        const uint8_t* b = row + (size_t) i * 66;
        _mm_prefetch((const char*) b + 1024, _MM_HINT_T0);
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
#pragma GCC unroll 8
        for (int c = 0; c < 8; ++c) {
            const uint8_t* q = b + 2 + 8 * c;
            const uint32_t s = u32(q + 4);
            const __m256i g = _mm256_i32gather_epi64((const long long*) iq2xxs_grid, _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int) u32(q))), 8);
            const __m256i sg = _mm256_i32gather_epi64((const long long*) T.signs,
                                                      _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) s), sh), m127), 8);
            const __m256i p = _mm256_maddubs_epi16(g, _mm256_sign_epi8(ld(q8 + 32 * c), sg));
            if (c & 1) a1 = _mm256_dpwssd_avx_epi32(a1, p, ld(T.sc32[s >> 28]));
            else a0 = _mm256_dpwssd_avx_epi32(a0, p, ld(T.sc32[s >> 28]));
        }
        const float d = _cvtsh_ss(u16(b)) * y[i].d;
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(a0, a1)), acc);
    }
    return 0.125f * hsum8(acc);
}
inline float iq2xs_grow(const uint8_t* row, int nb, const block_q8_K* y) {
    const Tabs& T = tabs();
    const __m128i m511 = _mm_set1_epi32(511);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t* q8 = y[i].qs;
        const uint8_t* b = row + (size_t) i * 74;
        _mm_prefetch((const char*) b + 1024, _MM_HINT_T0);
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
#pragma GCC unroll 8
        for (int c = 0; c < 8; ++c) {
            const __m128i v = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*) (b + 2 + 8 * c)));
            const __m256i g = _mm256_i32gather_epi64((const long long*) iq2xs_grid, _mm_and_si128(v, m511), 8);
            const __m256i sg = _mm256_i32gather_epi64((const long long*) T.signs, _mm_srli_epi32(v, 9), 8);
            const __m256i p = _mm256_maddubs_epi16(g, _mm256_sign_epi8(ld(q8 + 32 * c), sg));
            if (c & 1) a1 = _mm256_dpwssd_avx_epi32(a1, p, ld(T.sc16[b[66 + c]]));
            else a0 = _mm256_dpwssd_avx_epi32(a0, p, ld(T.sc16[b[66 + c]]));
        }
        const float d = _cvtsh_ss(u16(b)) * y[i].d;
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(a0, a1)), acc);
    }
    return 0.125f * hsum8(acc);
}
// IQ1_M: the eight 11-bit indices of a chunk pair in one register (qs bytes zero-extended | the qh nibbles' low 3 bits << 8), two
// gathers of (grid + 1); the scales as ggml builds them (srlv of the four scale words, pshufb a chunk); the delta signs from a table.
template <int R>
inline void iq1m_gpass(const uint8_t* w, size_t rb, int nb, const block_q8_K* y, const int16_t* P, float* out) {
    const Tabs& T = tabs();
    const __m256i sh = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28), m7 = _mm256_set1_epi32(7);
    const __m256i mask7 = _mm256_set1_epi16(7), mone16 = _mm256_set1_epi16(1), sshift = _mm256_set_epi64x(9, 3, 6, 0);
    __m256 acc1[R], acc2[R];
    for (int r = 0; r < R; ++r) acc1[r] = acc2[r] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t* q8 = y[i].qs;
        const int16_t* Pi = P + (size_t) i * 128;
#pragma GCC unroll 2
      for (int r = 0; r < R; ++r) {
        const uint8_t* b = w + (size_t) r * rb + (size_t) i * 56;
        _mm_prefetch((const char*) b + 1024, _MM_HINT_T0);
        const uint8_t* qh = b + 32;
        const uint8_t* sc = b + 48;
        uint64_t sc64;
        std::memcpy(&sc64, sc, 8);
        const uint16_t f16 = (uint16_t) ((u16(sc) >> 12) | ((u16(sc + 2) >> 8) & 0x00f0) | ((u16(sc + 4) >> 4) & 0x0f00) |
                                         (u16(sc + 6) & 0xf000));
        __m256i scales = _mm256_srlv_epi64(_mm256_set1_epi64x((long long) sc64), sshift);
        scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask7), 1), mone16);
        __m256i s1a = _mm256_setzero_si256(), s1b = s1a, s2a = s1a, s2b = s1a;
#pragma GCC unroll 4
        for (int p = 0; p < 4; ++p) {   // chunks 2p and 2p + 1
            const __m256i lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (b + 8 * p)));
            const __m256i hb = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) u32(qh + 4 * p)), sh), m7), 8);
            const __m256i idx = _mm256_or_si256(lo, hb);
            const __m256i g0 = _mm256_i32gather_epi64((const long long*) T.g1, _mm256_castsi256_si128(idx), 8);
            const __m256i g1 = _mm256_i32gather_epi64((const long long*) T.g1, _mm256_extracti128_si256(idx, 1), 8);
            const __m256i sc0 = _mm256_shuffle_epi8(scales, _mm256_set1_epi16((short) (0x0100 + 0x0202 * p)));
            const __m256i sc1 = _mm256_shuffle_epi8(scales, _mm256_set1_epi16((short) (0x0908 + 0x0202 * p)));
            const __m256i d0 = _mm256_sign_epi16(sc0, ld(T.dl[_pext_u32(u16(qh + 4 * p), 0x8888u)]));
            const __m256i d1 = _mm256_sign_epi16(sc1, ld(T.dl[_pext_u32(u16(qh + 4 * p + 2), 0x8888u)]));
            const __m256i p0 = ld(Pi + 32 * p), p1 = ld(Pi + 32 * p + 16);
            s1a = _mm256_dpwssd_avx_epi32(s1a, _mm256_sub_epi16(_mm256_maddubs_epi16(g0, ld(q8 + 64 * p)), p0), sc0);
            s1b = _mm256_dpwssd_avx_epi32(s1b, _mm256_sub_epi16(_mm256_maddubs_epi16(g1, ld(q8 + 64 * p + 32)), p1), sc1);
            s2a = _mm256_dpwssd_avx_epi32(s2a, p0, d0);
            s2b = _mm256_dpwssd_avx_epi32(s2b, p1, d1);
        }
        const __m256 d = _mm256_set1_ps(y[i].d * _cvtsh_ss(f16));
        acc1[r] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_add_epi32(s1a, s1b)), acc1[r]);
        acc2[r] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_add_epi32(s2a, s2b)), acc2[r]);
      }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc1[r]) + IQ1M_DELTA * hsum8(acc2[r]);
}

// ---- K: IQ1_M with the delta folded into the weights - the approach of ik_llama.cpp's AVX2 mul_mat_iq1_m_q8_K
// (ggml/src/iqk/iqk_gemm_1bit.cpp at 7c00f8788e30; MIT License, Copyright (c) 2024-2025 The ik_llama.cpp authors,
// https://github.com/ikawrakow/ik_llama.cpp/blob/main/AUTHORS), written again here: 8 x value = 8 (grid + 1) - (8 - delta)
// = 8 g + delta in {-9 .. 9} as int8, so one sign / sign / maddubs and one dpwssd a chunk carry both of ggml's sums (sumi1 x 8 + sumi2
// in each int32 lane, exact), one float accumulator, 0.125 x hsum at the end.  NOT ggml's float order (ggml: two accumulators,
// hsum(acc1) + 0.125 hsum(acc2)): the same integers, different float roundings - the bench reports the largest difference.
template <int R>
inline void iq1m_kpass(const uint8_t* w, size_t rb, int nb, const block_q8_K* y, float* out) {
    const Tabs& T = tabs();
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t* q8 = y[i].qs;
        for (int r = 0; r < R; ++r) {
            const uint8_t* b = w + (size_t) r * rb + (size_t) i * 56;
            _mm_prefetch((const char*) b + 1024, _MM_HINT_T0);
            const uint8_t* qh = b + 32;
            const uint8_t* sc = b + 48;
            const uint16_t f16 = (uint16_t) ((u16(sc) >> 12) | ((u16(sc + 2) >> 8) & 0x00f0) | ((u16(sc + 4) >> 4) & 0x0f00) |
                                             (u16(sc + 6) & 0xf000));
            __m256i a0 = _mm256_setzero_si256(), a1 = a0;
#pragma GCC unroll 8
            for (int c = 0; c < 8; ++c) {
                const unsigned h = u16(qh + 2 * c);
                const uint8_t* q = b + 4 * c;
                const __m256i g = tab4(T.g1, q[0] | ((h << 8) & 0x700), q[1] | ((h << 4) & 0x700), q[2] | (h & 0x700),
                                       q[3] | ((h >> 4) & 0x700));
                const __m256i qx = _mm256_sub_epi8(_mm256_slli_epi16(g, 3), ld(T.dk[_pext_u32(h, 0x8888u)]));
                const __m256i scv = ld(T.sc1m[(u16(sc + 2 * (c >> 1)) >> (6 * (c & 1))) & 63]);
                const __m256i p = _mm256_maddubs_epi16(_mm256_sign_epi8(qx, qx), _mm256_sign_epi8(ld(q8 + 32 * c), qx));
                if (c & 1) a1 = _mm256_dpwssd_avx_epi32(a1, p, scv);
                else a0 = _mm256_dpwssd_avx_epi32(a0, p, scv);
            }
            const float d = _cvtsh_ss(f16) * y[i].d;
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(a0, a1)), acc[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = 0.125f * hsum8(acc[r]);
}
// KG: K with G's gathered decode (P-cores)
inline float iq1m_kgrow(const uint8_t* row, int nb, const block_q8_K* y) {
    const Tabs& T = tabs();
    const __m256i sh = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28), m7 = _mm256_set1_epi32(7);
    const __m256i mask7 = _mm256_set1_epi16(7), mone16 = _mm256_set1_epi16(1), sshift = _mm256_set_epi64x(9, 3, 6, 0);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t* q8 = y[i].qs;
        const uint8_t* b = row + (size_t) i * 56;
        _mm_prefetch((const char*) b + 1024, _MM_HINT_T0);
        const uint8_t* qh = b + 32;
        const uint8_t* sc = b + 48;
        uint64_t sc64;
        std::memcpy(&sc64, sc, 8);
        const uint16_t f16 = (uint16_t) ((u16(sc) >> 12) | ((u16(sc + 2) >> 8) & 0x00f0) | ((u16(sc + 4) >> 4) & 0x0f00) |
                                         (u16(sc + 6) & 0xf000));
        __m256i scales = _mm256_srlv_epi64(_mm256_set1_epi64x((long long) sc64), sshift);
        scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask7), 1), mone16);
        __m256i a0 = _mm256_setzero_si256(), a1 = a0;
#pragma GCC unroll 4
        for (int p = 0; p < 4; ++p) {
            const __m256i lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (b + 8 * p)));
            const __m256i hb = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) u32(qh + 4 * p)), sh), m7), 8);
            const __m256i idx = _mm256_or_si256(lo, hb);
            const __m256i g0 = _mm256_i32gather_epi64((const long long*) T.g1, _mm256_castsi256_si128(idx), 8);
            const __m256i g1 = _mm256_i32gather_epi64((const long long*) T.g1, _mm256_extracti128_si256(idx, 1), 8);
            const __m256i x0 = _mm256_sub_epi8(_mm256_slli_epi16(g0, 3), ld(T.dk[_pext_u32(u16(qh + 4 * p), 0x8888u)]));
            const __m256i x1 = _mm256_sub_epi8(_mm256_slli_epi16(g1, 3), ld(T.dk[_pext_u32(u16(qh + 4 * p + 2), 0x8888u)]));
            const __m256i sc0 = _mm256_shuffle_epi8(scales, _mm256_set1_epi16((short) (0x0100 + 0x0202 * p)));
            const __m256i sc1 = _mm256_shuffle_epi8(scales, _mm256_set1_epi16((short) (0x0908 + 0x0202 * p)));
            a0 = _mm256_dpwssd_avx_epi32(a0, _mm256_maddubs_epi16(_mm256_sign_epi8(x0, x0), _mm256_sign_epi8(ld(q8 + 64 * p), x0)), sc0);
            a1 = _mm256_dpwssd_avx_epi32(a1, _mm256_maddubs_epi16(_mm256_sign_epi8(x1, x1), _mm256_sign_epi8(ld(q8 + 64 * p + 32), x1)), sc1);
        }
        const float d = _cvtsh_ss(f16) * y[i].d;
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(a0, a1)), acc);
    }
    return 0.125f * hsum8(acc);
}

// ---- S / S4: IQ2_XXS re-encoded, the same size and lossless - learned from ik_llama.cpp's IQ2_XXS_R4 "sas" bytes (MIT, Copyright (c)
// 2024-2025 The ik_llama.cpp authors; ggml/src/iqk/iqk_gemm_iquants.cpp at 7c00f8788e30), written again here.  A chunk's u32 (four 7-bit
// sign indices + a 4-bit scale) becomes four bytes, one a group: bits 1-7 the group's 8 signs encoded so that b ^ (b >> 1) gives them
// back (bit 7 = s7, bit j = s_j ^ bit j+1 - the 8th sign's even parity makes bit 0 free), bit 0 one bit of the scale.  Decode: three
// vector ops for the signs and one pext for the scale, against four table loads, three inserts and seven integer ops.  The grid bytes
// and the f16 stay.  S: one row as before, its chunk u32 replaced; S4: four rows interleaved a block (4 f16, then a chunk at a time the
// four rows' 4 grid bytes and their 4 sas bytes - 264 bytes for 4 x 66), so one load and one decode serve the four rows.  ggml's
// integer lanes and float steps per row: ggml's bits.  (The engine's store would hold this layout; the card's copies would need it
// undone - not done here, the bench repacks its own copies.)
inline uint8_t sas_byte(uint8_t signs, int scale_bit) {
    int b = 0, nxt = 0;
    for (int j = 7; j >= 1; --j) {
        const int bj = ((signs >> j) & 1) ^ nxt;
        b |= bj << j;
        nxt = bj;
    }
    return (uint8_t) (b | (scale_bit & 1));
}
inline void repack_iq2xxs_s(const uint8_t* src, uint8_t* dst, int rows, size_t rb) {
    const int nb = (int) (rb / 66);
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b = src + (size_t) r * rb + (size_t) i * 66;
            uint8_t* o = dst + (size_t) r * rb + (size_t) i * 66;
            std::memcpy(o, b, 2);
            for (int c = 0; c < 8; ++c) {
                std::memcpy(o + 2 + 8 * c, b + 2 + 8 * c, 4);
                const uint32_t w = u32(b + 6 + 8 * c);
                for (int k = 0; k < 4; ++k) o[6 + 8 * c + k] = sas_byte(ksigns_iq2xs[(w >> (7 * k)) & 127], (int) (w >> (28 + k)));
            }
        }
}
inline void repack_iq2xxs_s4(const uint8_t* src, uint8_t* dst, int rows, size_t rb) {   // (rows % 4 == 0)
    const int nb = (int) (rb / 66);
    for (int g = 0; g < rows / 4; ++g)
        for (int i = 0; i < nb; ++i) {
            uint8_t* o = dst + (size_t) g * 4 * rb + (size_t) i * 264;
            for (int r = 0; r < 4; ++r) {
                const uint8_t* b = src + (size_t) (4 * g + r) * rb + (size_t) i * 66;
                std::memcpy(o + 2 * r, b, 2);
                for (int c = 0; c < 8; ++c) {
                    std::memcpy(o + 8 + 32 * c + 4 * r, b + 2 + 8 * c, 4);
                    const uint32_t w = u32(b + 6 + 8 * c);
                    for (int k = 0; k < 4; ++k)
                        o[8 + 32 * c + 16 + 4 * r + k] = sas_byte(ksigns_iq2xs[(w >> (7 * k)) & 127], (int) (w >> (28 + k)));
                }
            }
        }
}
inline __m256i sas_expand(const __m256i& x, const __m256i& ctl) {   // x: decoded sign bytes (both lanes); ctl: a qword's byte
    const __m256i sel = _mm256_set1_epi64x(0x8040201008040201ll);
    return _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(x, ctl), sel), sel), _mm256_set1_epi8(1));
}
inline float iq2xxs_srow(const uint8_t* row, int nb, const block_q8_K* y) {
    const Tabs& T = tabs();
    const __m256i ctl = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i mfe = _mm256_set1_epi8((char) 0xFE);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t* q8 = y[i].qs;
        const uint8_t* b = row + (size_t) i * 66;
        _mm_prefetch((const char*) b + 1024, _MM_HINT_T0);
        __m256i a0 = _mm256_setzero_si256(), a1 = a0;
#pragma GCC unroll 8
        for (int c = 0; c < 8; ++c) {
            const uint8_t* q = b + 2 + 8 * c;
            const uint32_t sas = u32(q + 4);
            const __m256i g = _mm256_set_epi64x((long long) iq2xxs_grid[q[3]], (long long) iq2xxs_grid[q[2]], (long long) iq2xxs_grid[q[1]],
                                                (long long) iq2xxs_grid[q[0]]);
            __m256i x = _mm256_and_si256(_mm256_set1_epi32((int) sas), mfe);
            x = _mm256_xor_si256(x, _mm256_srli_epi16(x, 1));
            const __m256i p = _mm256_maddubs_epi16(g, _mm256_sign_epi8(ld(q8 + 32 * c), sas_expand(x, ctl)));
            const __m256i sc = ld(T.sc32[_pext_u32(sas, 0x01010101u)]);
            if (c & 1) a1 = _mm256_dpwssd_avx_epi32(a1, p, sc);
            else a0 = _mm256_dpwssd_avx_epi32(a0, p, sc);
        }
        const float d = _cvtsh_ss(u16(b)) * y[i].d;
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(a0, a1)), acc);
    }
    return 0.125f * hsum8(acc);
}
inline void iq2xxs_s4pass(const uint8_t* w4, int nb, const block_q8_K* y, float* out) {   // four rows (an S4 group)
    const Tabs& T = tabs();
    const __m128i mfe = _mm_set1_epi8((char) 0xFE);
    __m256 acc[4];
    for (int r = 0; r < 4; ++r) acc[r] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t* q8 = y[i].qs;
        const uint8_t* b = w4 + (size_t) i * 264;
        _mm_prefetch((const char*) b + 1024, _MM_HINT_T0);
        _mm_prefetch((const char*) b + 1024 + 64, _MM_HINT_T0);
        _mm_prefetch((const char*) b + 1024 + 128, _MM_HINT_T0);
        _mm_prefetch((const char*) b + 1024 + 192, _MM_HINT_T0);
        __m256i a[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
#pragma GCC unroll 8
        for (int c = 0; c < 8; ++c) {
            const uint8_t* q = b + 8 + 32 * c;
            const __m128i sas = _mm_loadu_si128((const __m128i*) (q + 16));
            __m128i x = _mm_and_si128(sas, mfe);
            x = _mm_xor_si128(x, _mm_srli_epi16(x, 1));
            const __m256i xx = _mm256_broadcastsi128_si256(x);
            const unsigned m = (unsigned) _mm_movemask_epi8(_mm_slli_epi16(sas, 7));
            const __m256i yv = ld(q8 + 32 * c);
#pragma GCC unroll 4
            for (int r = 0; r < 4; ++r) {
                const char o = (char) (4 * r);
                const __m256i ctl = _mm256_setr_epi8(o, o, o, o, o, o, o, o, o + 1, o + 1, o + 1, o + 1, o + 1, o + 1, o + 1, o + 1,
                                                     o + 2, o + 2, o + 2, o + 2, o + 2, o + 2, o + 2, o + 2, o + 3, o + 3, o + 3, o + 3,
                                                     o + 3, o + 3, o + 3, o + 3);
                const uint8_t* gq = q + 4 * r;
                const __m256i g = _mm256_set_epi64x((long long) iq2xxs_grid[gq[3]], (long long) iq2xxs_grid[gq[2]],
                                                    (long long) iq2xxs_grid[gq[1]], (long long) iq2xxs_grid[gq[0]]);
                const __m256i p = _mm256_maddubs_epi16(g, _mm256_sign_epi8(yv, sas_expand(xx, ctl)));
                a[r] = _mm256_dpwssd_avx_epi32(a[r], p, ld(T.sc32[(m >> (4 * r)) & 15]));
            }
        }
        for (int r = 0; r < 4; ++r) {
            const float d = _cvtsh_ss(u16(b + 2 * r)) * y[i].d;
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(a[r]), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = 0.125f * hsum8(acc[r]);
}

// ---- the subtraction ablation (k26s; timing only - the values are wrong by design): KG / G with one part taken out at a time.
// IQ1_M KG, A's bits: 1 no gathers (a plain load from the table at a fixed place), 2 no delta, 4 no scale shuffles, 8 no dot (the
// decoded vector added up instead of sign / sign / maddubs / dpwssd).  IQ2_XS G: 1 no gathers, 8 no dot.
template <int A>
inline float iq1m_kgrow_abl(const uint8_t* row, int nb, const block_q8_K* y) {
    const Tabs& T = tabs();
    const __m256i sh = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28), m7 = _mm256_set1_epi32(7);
    const __m256i mask7 = _mm256_set1_epi16(7), mone16 = _mm256_set1_epi16(1), sshift = _mm256_set_epi64x(9, 3, 6, 0);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t* q8 = y[i].qs;
        const uint8_t* b = row + (size_t) i * 56;
        _mm_prefetch((const char*) b + 1024, _MM_HINT_T0);
        const uint8_t* qh = b + 32;
        const uint8_t* sc = b + 48;
        uint64_t sc64;
        std::memcpy(&sc64, sc, 8);
        __m256i scales = _mm256_srlv_epi64(_mm256_set1_epi64x((long long) sc64), sshift);
        scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask7), 1), mone16);
        __m256i a0 = _mm256_setzero_si256(), a1 = a0;
#pragma GCC unroll 4
        for (int p = 0; p < 4; ++p) {
            const __m256i lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (b + 8 * p)));
            const __m256i hb = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) u32(qh + 4 * p)), sh), m7), 8);
            const __m256i idx = _mm256_or_si256(lo, hb);
            __m256i g0, g1;
            if constexpr (A & 1) {
                g0 = _mm256_xor_si256(ld(T.g1 + 8 * p), idx);   // (idx folded in, so its arithmetic stays)
                g1 = ld(T.g1 + 8 * p + 4);
            } else {
                g0 = _mm256_i32gather_epi64((const long long*) T.g1, _mm256_castsi256_si128(idx), 8);
                g1 = _mm256_i32gather_epi64((const long long*) T.g1, _mm256_extracti128_si256(idx, 1), 8);
            }
            __m256i x0 = _mm256_slli_epi16(g0, 3), x1 = _mm256_slli_epi16(g1, 3);
            if constexpr (!(A & 2)) {
                x0 = _mm256_sub_epi8(x0, ld(T.dk[_pext_u32(u16(qh + 4 * p), 0x8888u)]));
                x1 = _mm256_sub_epi8(x1, ld(T.dk[_pext_u32(u16(qh + 4 * p + 2), 0x8888u)]));
            }
            __m256i sc0 = scales, sc1 = scales;
            if constexpr (!(A & 4)) {
                sc0 = _mm256_shuffle_epi8(scales, _mm256_set1_epi16((short) (0x0100 + 0x0202 * p)));
                sc1 = _mm256_shuffle_epi8(scales, _mm256_set1_epi16((short) (0x0908 + 0x0202 * p)));
            }
            if constexpr (A & 8) {
                a0 = _mm256_add_epi32(a0, _mm256_add_epi32(x0, sc0));
                a1 = _mm256_add_epi32(a1, _mm256_add_epi32(x1, sc1));
            } else {
                a0 = _mm256_dpwssd_avx_epi32(a0, _mm256_maddubs_epi16(_mm256_sign_epi8(x0, x0), _mm256_sign_epi8(ld(q8 + 64 * p), x0)), sc0);
                a1 = _mm256_dpwssd_avx_epi32(a1, _mm256_maddubs_epi16(_mm256_sign_epi8(x1, x1), _mm256_sign_epi8(ld(q8 + 64 * p + 32), x1)), sc1);
            }
        }
        const float d = _cvtsh_ss(u16(sc)) * y[i].d;
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(a0, a1)), acc);
    }
    return 0.125f * hsum8(acc);
}
template <int A>
inline float iq2xs_grow_abl(const uint8_t* row, int nb, const block_q8_K* y) {
    const Tabs& T = tabs();
    const __m128i m511 = _mm_set1_epi32(511);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t* q8 = y[i].qs;
        const uint8_t* b = row + (size_t) i * 74;
        _mm_prefetch((const char*) b + 1024, _MM_HINT_T0);
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
#pragma GCC unroll 8
        for (int c = 0; c < 8; ++c) {
            const __m128i v = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*) (b + 2 + 8 * c)));
            __m256i g, sg;
            if constexpr (A & 1) {
                g = _mm256_xor_si256(ld(iq2xs_grid + 4 * c), _mm256_castsi128_si256(_mm_and_si128(v, m511)));
                sg = _mm256_xor_si256(ld(T.signs + 4 * c), _mm256_castsi128_si256(_mm_srli_epi32(v, 9)));
            } else {
                g = _mm256_i32gather_epi64((const long long*) iq2xs_grid, _mm_and_si128(v, m511), 8);
                sg = _mm256_i32gather_epi64((const long long*) T.signs, _mm_srli_epi32(v, 9), 8);
            }
            const __m256i sc = ld(T.sc16[b[66 + c]]);
            if constexpr (A & 8) {
                if (c & 1) a1 = _mm256_add_epi32(a1, _mm256_add_epi32(g, _mm256_add_epi32(sg, sc)));
                else a0 = _mm256_add_epi32(a0, _mm256_add_epi32(g, _mm256_add_epi32(sg, sc)));
            } else {
                const __m256i p = _mm256_maddubs_epi16(g, _mm256_sign_epi8(ld(q8 + 32 * c), sg));
                if (c & 1) a1 = _mm256_dpwssd_avx_epi32(a1, p, sc);
                else a0 = _mm256_dpwssd_avx_epi32(a0, p, sc);
            }
        }
        const float d = _cvtsh_ss(u16(b)) * y[i].d;
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(a0, a1)), acc);
    }
    return 0.125f * hsum8(acc);
}
inline float abl_row(int type, int A, const uint8_t* row, int nb, const block_q8_K* y) {
    if (type == 29) {
        switch (A) {
            case 0: return iq1m_kgrow_abl<0>(row, nb, y);
            case 1: return iq1m_kgrow_abl<1>(row, nb, y);
            case 2: return iq1m_kgrow_abl<2>(row, nb, y);
            case 4: return iq1m_kgrow_abl<4>(row, nb, y);
            case 8: return iq1m_kgrow_abl<8>(row, nb, y);
            default: return iq1m_kgrow_abl<15>(row, nb, y);
        }
    }
    switch (A) {
        case 0: return iq2xs_grow_abl<0>(row, nb, y);
        case 1: return iq2xs_grow_abl<1>(row, nb, y);
        case 8: return iq2xs_grow_abl<8>(row, nb, y);
        default: return iq2xs_grow_abl<9>(row, nb, y);
    }
}

// ---- GS: IQ2_XS with one gather a chunk instead of two (k26s: the gathers are ~55% of G's time) - the grid entries gathered as in G,
// the sign masks made in registers from the 7-bit indices the way ggml's AVX2 dot makes them (sign bits >> 9, the 8th by the parity of
// a nibble through a pshufb table, sixteen groups at a time, then a shuffle / and / cmpeq / or a chunk).  ggml's bits.
inline float iq2xs_gsrow(const uint8_t* row, int nb, const block_q8_K* y) {
    const Tabs& T = tabs();
    const __m128i m511 = _mm_set1_epi32(511);
    const __m256i bhelper = _mm256_setr_epi8(0, (char) 0x80, (char) 0x80, 0, (char) 0x80, 0, 0, (char) 0x80, (char) 0x80, 0, 0, (char) 0x80, 0,
                                             (char) 0x80, (char) 0x80, 0, 0, (char) 0x80, (char) 0x80, 0, (char) 0x80, 0, 0, (char) 0x80,
                                             (char) 0x80, 0, 0, (char) 0x80, 0, (char) 0x80, (char) 0x80, 0);
    const __m256i shuff1 = _mm256_set_epi64x(0x0606060606060606ll, 0x0404040404040404ll, 0x0202020202020202ll, 0);
    const __m256i shuff2 = _mm256_set_epi64x(0x0e0e0e0e0e0e0e0ell, 0x0c0c0c0c0c0c0c0cll, 0x0a0a0a0a0a0a0a0all, 0x0808080808080808ll);
    const __m256i sel = _mm256_set1_epi64x(0x8040201008040201ll), one = _mm256_set1_epi8(1);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t* q8 = y[i].qs;
        const uint8_t* b = row + (size_t) i * 74;
        _mm_prefetch((const char*) b + 1024, _MM_HINT_T0);
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
#pragma GCC unroll 2
        for (int h = 0; h < 2; ++h) {   // four chunks: sixteen u16
            const __m256i q2 = ld(b + 2 + 32 * h);
            const __m256i psb1 = _mm256_srli_epi16(q2, 9);
            const __m256i full = _mm256_or_si256(psb1, _mm256_shuffle_epi8(bhelper, _mm256_xor_si256(psb1, _mm256_srli_epi16(q2, 13))));
            const __m256i f1 = _mm256_broadcastsi128_si256(_mm256_castsi256_si128(full));
            const __m256i f2 = _mm256_broadcastsi128_si256(_mm256_extracti128_si256(full, 1));
#pragma GCC unroll 4
            for (int k = 0; k < 4; ++k) {
                const int c = 4 * h + k;
                const __m256i fs = _mm256_shuffle_epi8(k < 2 ? f1 : f2, (k & 1) ? shuff2 : shuff1);
                const __m256i sg = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(fs, sel), sel), one);
                const __m128i v = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*) (b + 2 + 8 * c)));
                const __m256i g = _mm256_i32gather_epi64((const long long*) iq2xs_grid, _mm_and_si128(v, m511), 8);
                const __m256i p = _mm256_maddubs_epi16(g, _mm256_sign_epi8(ld(q8 + 32 * c), sg));
                if (c & 1) a1 = _mm256_dpwssd_avx_epi32(a1, p, ld(T.sc16[b[66 + c]]));
                else a0 = _mm256_dpwssd_avx_epi32(a0, p, ld(T.sc16[b[66 + c]]));
            }
        }
        const float d = _cvtsh_ss(u16(b)) * y[i].d;
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(a0, a1)), acc);
    }
    return 0.125f * hsum8(acc);
}

// ---- lane-v27: S4 conversions for the engine's RAM store (whole matrices or row ranges; rows a multiple of 4).  Table-driven: enc[s] is
// sas_byte(s, 0) for a full 8-bit sign byte s, dec[b] the 7-bit sign index of a sas byte b ((b & 0xFE) ^ ((b & 0xFE) >> 1), low 7 bits
// - ksigns_iq2xs[i] is i with its parity as bit 7).  pack: original -> S4; unpack: S4 -> original.
struct S4Tabs {
    uint8_t enc[256], dec[256];
};
inline const S4Tabs& s4tabs() {
    static const S4Tabs t = [] {
        S4Tabs x{};
        for (int s = 0; s < 256; ++s) x.enc[s] = sas_byte((uint8_t) s, 0);
        for (int b = 0; b < 256; ++b) {
            const int bp = b & 0xFE;
            x.dec[b] = (uint8_t) ((bp ^ (bp >> 1)) & 127);
        }
        return x;
    }();
    return t;
}
// lane-v36: the same conversions in AVX2 (lane-v27's scalar loops were on a demand miss's path: about 0.66 ms a 2.16 MB matrix while
// the lane ran; these about 0.21).  sas byte k of a chunk word w = (byte-wise prefix xor of index k's 7 bits) << 1 | scale bit k - what
// enc[ksigns_iq2xs[idx]] | scale gives: sas_byte's bit j >= 1 is the xor of sign bits j..7, sign 7 is the index's parity, so bit j is the
// xor of index bits 0..j-1.  Unpack: index = ((b & 0xFE) ^ ((b & 0xFE) >> 1)) & 127, as dec[].  Bytes equal to lane-v27's (s4gate.cpp).
inline __m256i s4_sas8(__m256i w) {   // 8 chunk words -> their 32 sas bytes, in place
    __m256i x = _mm256_or_si256(
        _mm256_or_si256(_mm256_and_si256(w, _mm256_set1_epi32(0x7F)), _mm256_and_si256(_mm256_slli_epi32(w, 1), _mm256_set1_epi32(0x7F00))),
        _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(w, 2), _mm256_set1_epi32(0x7F0000)),
                        _mm256_and_si256(_mm256_slli_epi32(w, 3), _mm256_set1_epi32(0x7F000000))));
    x = _mm256_xor_si256(x, _mm256_and_si256(_mm256_slli_epi32(x, 1), _mm256_set1_epi8((char) 0xFE)));
    x = _mm256_xor_si256(x, _mm256_and_si256(_mm256_slli_epi32(x, 2), _mm256_set1_epi8((char) 0xFC)));
    x = _mm256_xor_si256(x, _mm256_and_si256(_mm256_slli_epi32(x, 4), _mm256_set1_epi8((char) 0xF0)));
    x = _mm256_and_si256(_mm256_slli_epi32(x, 1), _mm256_set1_epi8((char) 0xFE));
    const __m256i s = _mm256_or_si256(
        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w, 28), _mm256_set1_epi32(0x1)),
                        _mm256_and_si256(_mm256_srli_epi32(w, 21), _mm256_set1_epi32(0x100))),
        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w, 14), _mm256_set1_epi32(0x10000)),
                        _mm256_and_si256(_mm256_srli_epi32(w, 7), _mm256_set1_epi32(0x1000000))));
    return _mm256_or_si256(x, s);
}
inline __m256i s4_unsas8(__m256i b) {   // 32 sas bytes -> their 8 chunk words, in place
    const __m256i bp = _mm256_and_si256(b, _mm256_set1_epi8((char) 0xFE));
    const __m256i x = _mm256_and_si256(_mm256_xor_si256(bp, _mm256_srli_epi32(bp, 1)), _mm256_set1_epi8(0x7F));
    const __m256i idx = _mm256_or_si256(
        _mm256_or_si256(_mm256_and_si256(x, _mm256_set1_epi32(0x7F)), _mm256_and_si256(_mm256_srli_epi32(x, 1), _mm256_set1_epi32(0x7F << 7))),
        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(x, 2), _mm256_set1_epi32(0x7F << 14)),
                        _mm256_and_si256(_mm256_srli_epi32(x, 3), _mm256_set1_epi32(0x7F << 21))));
    const __m256i sc = _mm256_and_si256(b, _mm256_set1_epi8(1));
    const __m256i s = _mm256_or_si256(
        _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(sc, 28), _mm256_set1_epi32(1 << 28)),
                        _mm256_and_si256(_mm256_slli_epi32(sc, 21), _mm256_set1_epi32(1 << 29))),
        _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(sc, 14), _mm256_set1_epi32(1 << 30)),
                        _mm256_and_si256(_mm256_slli_epi32(sc, 7), _mm256_set1_epi32((int) (1u << 31)))));
    return _mm256_or_si256(idx, s);
}
inline uint64_t u64le(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
// rows [r0, r1) of an original IQ2_XXS matrix (src: row 0's first byte, rows rb apart) -> S4 at dst (dst: row r0's group's first byte)
inline void s4_pack_rows(const uint8_t* src, size_t rb, int r0, int r1, uint8_t* dst) {
    const int nb = (int) (rb / 66);
    const __m256i sep = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);   // [g0 w0 g1 w1 g2 w2 g3 w3] -> [g0 g1 g2 g3 w0 w1 w2 w3]
    for (int g = r0 / 4; g < r1 / 4; ++g) {
        uint8_t* og = dst + (size_t) (g - r0 / 4) * 4 * rb;
        const uint8_t* s0 = src + (size_t) (4 * g) * rb;
        for (int i = 0; i < nb; ++i) {
            uint8_t* o = og + (size_t) i * 264;
            const uint8_t* b0 = s0 + (size_t) i * 66;
            const uint8_t* b1 = b0 + rb;
            const uint8_t* b2 = b1 + rb;
            const uint8_t* b3 = b2 + rb;
            const uint64_t d4 = (uint64_t) u16(b0) | ((uint64_t) u16(b1) << 16) | ((uint64_t) u16(b2) << 32) | ((uint64_t) u16(b3) << 48);
            std::memcpy(o, &d4, 8);
            for (int c = 0; c < 8; c += 2) {
                const __m256i va = _mm256_permutevar8x32_epi32(
                    _mm256_set_epi64x((long long) u64le(b3 + 2 + 8 * c), (long long) u64le(b2 + 2 + 8 * c), (long long) u64le(b1 + 2 + 8 * c),
                                      (long long) u64le(b0 + 2 + 8 * c)), sep);
                const __m256i vb = _mm256_permutevar8x32_epi32(
                    _mm256_set_epi64x((long long) u64le(b3 + 10 + 8 * c), (long long) u64le(b2 + 10 + 8 * c), (long long) u64le(b1 + 10 + 8 * c),
                                      (long long) u64le(b0 + 10 + 8 * c)), sep);
                const __m256i S = s4_sas8(_mm256_permute2x128_si256(va, vb, 0x31));   // [words of c | words of c+1] -> their sas bytes
                _mm256_storeu_si256((__m256i*) (o + 8 + 32 * c), _mm256_permute2x128_si256(va, S, 0x20));
                _mm256_storeu_si256((__m256i*) (o + 8 + 32 * (c + 1)), _mm256_permute2x128_si256(vb, S, 0x30));
            }
        }
    }
}
// rows [r0, r1) of an S4 matrix (src: row 0's group's first byte) -> original rows at dst (dst: row r0's first byte)
inline void s4_unpack_rows(const uint8_t* src, size_t rb, int r0, int r1, uint8_t* dst) {
    const int nb = (int) (rb / 66);
    const __m256i mrg = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);   // [g0 g1 g2 g3 w0 w1 w2 w3] -> [g0 w0 g1 w1 g2 w2 g3 w3]
    for (int g = r0 / 4; g < r1 / 4; ++g) {
        const uint8_t* og = src + (size_t) g * 4 * rb;
        uint8_t* d0 = dst + (size_t) (4 * g - r0) * rb;
        for (int i = 0; i < nb; ++i) {
            const uint8_t* o = og + (size_t) i * 264;
            uint8_t* b0 = d0 + (size_t) i * 66;
            uint8_t* b1 = b0 + rb;
            uint8_t* b2 = b1 + rb;
            uint8_t* b3 = b2 + rb;
            std::memcpy(b0, o, 2);
            std::memcpy(b1, o + 2, 2);
            std::memcpy(b2, o + 4, 2);
            std::memcpy(b3, o + 6, 2);
            for (int c = 0; c < 8; c += 2) {
                const __m256i va = _mm256_loadu_si256((const __m256i*) (o + 8 + 32 * c));
                const __m256i vb = _mm256_loadu_si256((const __m256i*) (o + 8 + 32 * (c + 1)));
                const __m256i W = s4_unsas8(_mm256_permute2x128_si256(va, vb, 0x31));
                uint64_t qa[4], qb[4];
                _mm256_storeu_si256((__m256i*) qa, _mm256_permutevar8x32_epi32(_mm256_permute2x128_si256(va, W, 0x20), mrg));
                _mm256_storeu_si256((__m256i*) qb, _mm256_permutevar8x32_epi32(_mm256_permute2x128_si256(vb, W, 0x30), mrg));
                std::memcpy(b0 + 2 + 8 * c, &qa[0], 8);
                std::memcpy(b1 + 2 + 8 * c, &qa[1], 8);
                std::memcpy(b2 + 2 + 8 * c, &qa[2], 8);
                std::memcpy(b3 + 2 + 8 * c, &qa[3], 8);
                std::memcpy(b0 + 10 + 8 * c, &qb[0], 8);
                std::memcpy(b1 + 10 + 8 * c, &qb[1], 8);
                std::memcpy(b2 + 10 + 8 * c, &qb[2], 8);
                std::memcpy(b3 + 10 + 8 * c, &qb[3], 8);
            }
        }
    }
}

inline bool supported(int type) { return type == 16 || type == 17 || type == 29; }
// out[r] = row r . act for r0 <= r < r1 (n values a row, rb bytes apart), one Q8_K activation; R (the variant): 1 / 2 the blended
// rows, one or two a pass (R1 / R2); 3 the gathered rows (G); IQ1_M only: 4 K (delta folded, ik's approach), 5 KG (K gathered),
// 6 G two rows a pass (G2); IQ2_XS only: 9 GS (one gather a chunk); IQ2_XXS only: 7 S, 8 S4 (w: rows in that layout, S4 rows from a multiple of 4); 100 + A the ablation
// (timing only).  K / KG are not ggml's float order; the others are ggml's bits.
inline bool exact(int R) { return R != 4 && R != 5; }
inline void rows(int type, const uint8_t* w, size_t rb, int n, const void* act, float* out, int r0, int r1, int R) {
    const int nb = n / 256;
    const block_q8_K* y = (const block_q8_K*) act;
    int r = r0;
    if (R >= 100) {
        for (; r < r1; ++r) out[r] = abl_row(type, R - 100, w + (size_t) r * rb, nb, y);
        return;
    }
    if (type == 17 && R == 9) {
        for (; r < r1; ++r) out[r] = iq2xs_gsrow(w + (size_t) r * rb, nb, y);
        return;
    }
    if (type == 16 && R == 7) {
        for (; r < r1; ++r) out[r] = iq2xxs_srow(w + (size_t) r * rb, nb, y);
        return;
    }
    if (type == 16 && R == 8) {
        for (; r + 4 <= r1; r += 4) iq2xxs_s4pass(w + (size_t) r * rb, nb, y, out + r);
        return;
    }
    if (type == 29) {
        static thread_local std::vector<int16_t> P;
        P.resize((size_t) nb * 128);
        pair_sums(y, nb, P.data());
        if (R == 3 || R == 6) {
            if (R == 6)
                for (; r + 2 <= r1; r += 2) iq1m_gpass<2>(w + (size_t) r * rb, rb, nb, y, P.data(), out + r);
            for (; r < r1; ++r) iq1m_gpass<1>(w + (size_t) r * rb, rb, nb, y, P.data(), out + r);
            return;
        }
        if (R == 4) {
            for (; r < r1; ++r) iq1m_kpass<1>(w + (size_t) r * rb, rb, nb, y, out + r);
            return;
        }
        if (R == 5) {
            for (; r < r1; ++r) out[r] = iq1m_kgrow(w + (size_t) r * rb, nb, y);
            return;
        }
        if (R >= 2)
            for (; r + 2 <= r1; r += 2) iq1m_pass<2>(w + (size_t) r * rb, rb, nb, y, P.data(), out + r);
        for (; r < r1; ++r) iq1m_pass<1>(w + (size_t) r * rb, rb, nb, y, P.data(), out + r);
    } else if (type == 16) {
        if (R == 3) {
            for (; r < r1; ++r) out[r] = iq2xxs_grow(w + (size_t) r * rb, nb, y);
            return;
        }
        if (R >= 2)
            for (; r + 2 <= r1; r += 2) iq2xxs_pass<2>(w + (size_t) r * rb, rb, nb, y, out + r);
        for (; r < r1; ++r) iq2xxs_pass<1>(w + (size_t) r * rb, rb, nb, y, out + r);
    } else {
        if (R == 3) {
            for (; r < r1; ++r) out[r] = iq2xs_grow(w + (size_t) r * rb, nb, y);
            return;
        }
        if (R >= 2)
            for (; r + 2 <= r1; r += 2) iq2xs_pass<2>(w + (size_t) r * rb, rb, nb, y, out + r);
        for (; r < r1; ++r) iq2xs_pass<1>(w + (size_t) r * rb, rb, nb, y, out + r);
    }
}

}  // namespace r26
#else
#define R26_ROWS 0
#endif
