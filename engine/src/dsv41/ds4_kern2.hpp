// ds4_kern2.hpp - lever 3b (DS4_LANE_KERN2): a decoded word's CPU-lane rows (one token) of IQ1_M (29), IQ2_XS (17) and IQ2_XXS in
// lane-v27's S4 layout (16) with fewer instructions a block - the same output bits as the lane-v26 / lane-v27 rows they replace
// (ds4_rows26.hpp: IQ1_M K / KG, IQ2_XS GS / R1, IQ2_XXS S4 - what the adopted set runs).  What changes is only how the integers are made:
//  - IQ1_M: K / KG make x = 8 (g + 1) - dk (x in {-9, -7, -1, 1, 7, 9}) and the pair sums maddubs(sign(x, x), sign(q8, x)).  Here u = x + 9
//    (in [0, 18]) comes from a grid table holding 8 (g + 1) a byte with the delta's +2 / +0 or'ed in, and the same int16 pair sums are
//    maddubs(u, q8) - maddubs(9, q8), the second made once a call (P9).  Equal for every q8 in [-127, 127] - Q8_K's range (ggml's
//    quantize_row_q8_K_ref: iscale = -127 / max, MIN(127, .)); no int16 saturates (|maddubs(u, q8)| <= 4572).  The block's f16 by one
//    pext of the scale words.  Then K / KG's float steps: one accumulator, fma(f16 x y.d, lanes, acc) block by block, 0.125 x hsum8;
//  - IQ2_XS / S4: the sign vector adds_epu8(and(v, sel), 0x7F) (>= 0x80 where the bit is set, 0x7F where not) in place of
//    or(cmpeq(and(v, sel), sel), 1) (-1 / +1): sign_epi8 reads only the sign of it, so the signed q8 and every sum are the same;
//  - on the E-cores (128-bit vector units: a 256-bit op is two uops there), 128-bit kernels (K2X, R1X, S4X): table vectors as movq +
//    pinsrq halves instead of four 256-bit broadcasts and three blends, the eight int32 lanes as two halves (lanes 0-3, 4-7) - every
//    op of these kernels is in-lane - and the float steps per half, then hsum8's adds in its order.
// Every int32 lane of a block is the old one and every float operation is the old one in the old order.  Checked: all variants by
// src/kernels/lane_kern2_parity.cpp; the ones the engine runs once per type at first use (ds4_gg_cpu.cpp, k2_ok).
// Needs ds4_rows26.hpp (and through it ggml-common.h's types and grids) before it; where R26_ROWS is 0, K2_ROWS is 0 and nothing here
// exists.
#pragma once
#if defined(R26_ROWS) && R26_ROWS
#define K2_ROWS 1
#include <immintrin.h>

#include <cstdint>
#include <cstring>
#include <vector>

namespace k2 {

// the variants (the engine runs the bold ones of LEVER-3B-LANE-KERNELS.md: KG2 / K2X, GS2 / R1X, S4A / S4X; the others are the bench's)
enum Var : int { K2Y = 11, K2X = 12, KG2 = 13, KGD = 14, GS2 = 21, R1X = 22, S4A = 31, S4T = 32, S4X = 33 };
inline const char* name(int v) {
    switch (v) {
        case K2Y: return "K2Y";
        case K2X: return "K2X";
        case KG2: return "KG2";
        case KGD: return "KGD";
        case GS2: return "GS2";
        case R1X: return "R1X";
        case S4A: return "S4A";
        case S4T: return "S4T";
        case S4X: return "S4X";
        default: return "?";
    }
}
inline bool of_type(int type, int v) {
    if (type == 29) return v == K2Y || v == K2X || v == KG2 || v == KGD;
    if (type == 17) return v == GS2 || v == R1X;
    if (type == 16) return v == S4A || v == S4T || v == S4X;
    return false;
}

struct Tabs {
    alignas(64) uint64_t g8[2048];    // iq1s_grid with every byte b -> 8 (b + 1): {-1, 0, 1} -> {0, 8, 16}
    alignas(64) uint64_t e2[16][4];   // IQ1_M: qword k = 2 in every byte where bit k is clear (the group's delta +1: x + 9 = 8 (g + 1) + 2), else 0
    alignas(64) uint64_t g8d[4096];   // (KGD) entry d << 11 | i = g8[i] with the delta's +2 (d = 0) or +0 (d = 1) in it
};
inline const Tabs& tabs() {
    static const Tabs* t = [] {
        Tabs* p = new Tabs();
        for (int e = 0; e < 2048; ++e) {
            uint64_t v = 0;
            for (int k = 0; k < 8; ++k) v |= (uint64_t) (uint8_t) (8 * ((int8_t) (uint8_t) (iq1s_grid[e] >> (8 * k)) + 1)) << (8 * k);
            p->g8[e] = v;
            p->g8d[e] = v | 0x0202020202020202ull;   // (8 (g + 1) has bit 1 clear: or = add)
            p->g8d[2048 + e] = v;
        }
        for (int m = 0; m < 16; ++m)
            for (int k = 0; k < 4; ++k) p->e2[m][k] = ((m >> k) & 1) ? 0ull : 0x0202020202020202ull;
        return p;
    }();
    return *t;
}

inline __m128i ld128(const void* p) { return _mm_loadu_si128((const __m128i*) p); }
// qwords (t[a], t[b]) in one 128-bit register: movq + movhpd from memory (a load and a load + shuffle; _mm_set_epi64x of the two loads
// may be built through general registers - two more uops; the double pointer as r26::bq's broadcast_sd: the tables are written once,
// before any read)
inline __m128i qq(const uint64_t* t, unsigned a, unsigned b) {
    return _mm_castpd_si128(_mm_loadh_pd(_mm_castsi128_pd(_mm_loadl_epi64((const __m128i*) (t + a))), (const double*) (t + b)));
}
// r26::hsum8 of the 256-bit vector [lo, hi]: the same additions in the same order
inline float hsum_lh(__m128 lo, __m128 hi) {
    __m128 r = _mm_add_ps(hi, lo);
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}
// the activation's pair sums times 9 - maddubs(9, q8): 16 int16 a 32-value chunk, 128 a block (|.| <= 2286)
inline void pair9(const block_q8_K* y, int nb, int16_t* P) {
    const __m256i nine = _mm256_set1_epi8(9);
    for (int i = 0; i < nb; ++i)
        for (int c = 0; c < 8; ++c)
            _mm256_storeu_si256((__m256i*) (P + ((size_t) i * 8 + c) * 16), _mm256_maddubs_epi16(nine, r26::ld(y[i].qs + 32 * c)));
}

// ---- IQ1_M (56-byte blocks: qs[32], qh[16], 4 u16 scale words with the f16 in their top nibbles).  P9: pair9 of the activation.
// KG2 (P-cores): r26's KG (iq1m_kgrow) - indices in vector registers, gathers - with the pair sums by the bias and the pre-scaled grid
inline float iq1m_kg2_row(const uint8_t* row, int nb, const block_q8_K* y, const int16_t* P9) {
    const Tabs& U = tabs();
    const __m256i sh = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28), m7 = _mm256_set1_epi32(7);
    const __m256i mask7 = _mm256_set1_epi16(7), mone16 = _mm256_set1_epi16(1), sshift = _mm256_set_epi64x(9, 3, 6, 0);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t* q8 = y[i].qs;
        const int16_t* Pi = P9 + (size_t) i * 128;
        const uint8_t* b = row + (size_t) i * 56;
        _mm_prefetch((const char*) b + 1024, _MM_HINT_T0);
        const uint8_t* qh = b + 32;
        uint64_t sc64;
        std::memcpy(&sc64, b + 48, 8);
        const uint16_t f16 = (uint16_t) _pext_u64(sc64, 0xF000F000F000F000ull);   // (the four top nibbles, word 0's lowest)
        __m256i scales = _mm256_srlv_epi64(_mm256_set1_epi64x((long long) sc64), sshift);
        scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask7), 1), mone16);
        __m256i a0 = _mm256_setzero_si256(), a1 = a0;
#pragma GCC unroll 4
        for (int p = 0; p < 4; ++p) {   // chunks 2p and 2p + 1
            const __m256i lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (b + 8 * p)));
            const __m256i hb = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) r26::u32(qh + 4 * p)), sh), m7), 8);
            const __m256i idx = _mm256_or_si256(lo, hb);
            const __m256i g0 = _mm256_i32gather_epi64((const long long*) U.g8, _mm256_castsi256_si128(idx), 8);
            const __m256i g1 = _mm256_i32gather_epi64((const long long*) U.g8, _mm256_extracti128_si256(idx, 1), 8);
            const __m256i u0 = _mm256_or_si256(g0, r26::ld(U.e2[_pext_u32(r26::u16(qh + 4 * p), 0x8888u)]));
            const __m256i u1 = _mm256_or_si256(g1, r26::ld(U.e2[_pext_u32(r26::u16(qh + 4 * p + 2), 0x8888u)]));
            const __m256i sc0 = _mm256_shuffle_epi8(scales, _mm256_set1_epi16((short) (0x0100 + 0x0202 * p)));
            const __m256i sc1 = _mm256_shuffle_epi8(scales, _mm256_set1_epi16((short) (0x0908 + 0x0202 * p)));
            const __m256i t0 = _mm256_sub_epi16(_mm256_maddubs_epi16(u0, r26::ld(q8 + 64 * p)), r26::ld(Pi + 32 * p));
            const __m256i t1 = _mm256_sub_epi16(_mm256_maddubs_epi16(u1, r26::ld(q8 + 64 * p + 32)), r26::ld(Pi + 32 * p + 16));
            a0 = _mm256_dpwssd_avx_epi32(a0, t0, sc0);
            a1 = _mm256_dpwssd_avx_epi32(a1, t1, sc1);
        }
        const float d = _cvtsh_ss(f16) * y[i].d;
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(a0, a1)), acc);
    }
    return 0.125f * r26::hsum8(acc);
}
// KGD (bench): KG2 with the delta bit in the gather index (12 bits, the 32 KB table g8d) - no pext, no e2, no or
inline float iq1m_kgd_row(const uint8_t* row, int nb, const block_q8_K* y, const int16_t* P9) {
    const Tabs& U = tabs();
    const __m256i sh = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28), m15 = _mm256_set1_epi32(15);
    const __m256i mask7 = _mm256_set1_epi16(7), mone16 = _mm256_set1_epi16(1), sshift = _mm256_set_epi64x(9, 3, 6, 0);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t* q8 = y[i].qs;
        const int16_t* Pi = P9 + (size_t) i * 128;
        const uint8_t* b = row + (size_t) i * 56;
        _mm_prefetch((const char*) b + 1024, _MM_HINT_T0);
        const uint8_t* qh = b + 32;
        uint64_t sc64;
        std::memcpy(&sc64, b + 48, 8);
        const uint16_t f16 = (uint16_t) _pext_u64(sc64, 0xF000F000F000F000ull);
        __m256i scales = _mm256_srlv_epi64(_mm256_set1_epi64x((long long) sc64), sshift);
        scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask7), 1), mone16);
        __m256i a0 = _mm256_setzero_si256(), a1 = a0;
#pragma GCC unroll 4
        for (int p = 0; p < 4; ++p) {
            const __m256i lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (b + 8 * p)));
            const __m256i hb = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) r26::u32(qh + 4 * p)), sh), m15), 8);
            const __m256i idx = _mm256_or_si256(lo, hb);
            const __m256i u0 = _mm256_i32gather_epi64((const long long*) U.g8d, _mm256_castsi256_si128(idx), 8);
            const __m256i u1 = _mm256_i32gather_epi64((const long long*) U.g8d, _mm256_extracti128_si256(idx, 1), 8);
            const __m256i sc0 = _mm256_shuffle_epi8(scales, _mm256_set1_epi16((short) (0x0100 + 0x0202 * p)));
            const __m256i sc1 = _mm256_shuffle_epi8(scales, _mm256_set1_epi16((short) (0x0908 + 0x0202 * p)));
            const __m256i t0 = _mm256_sub_epi16(_mm256_maddubs_epi16(u0, r26::ld(q8 + 64 * p)), r26::ld(Pi + 32 * p));
            const __m256i t1 = _mm256_sub_epi16(_mm256_maddubs_epi16(u1, r26::ld(q8 + 64 * p + 32)), r26::ld(Pi + 32 * p + 16));
            a0 = _mm256_dpwssd_avx_epi32(a0, t0, sc0);
            a1 = _mm256_dpwssd_avx_epi32(a1, t1, sc1);
        }
        const float d = _cvtsh_ss(f16) * y[i].d;
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(a0, a1)), acc);
    }
    return 0.125f * r26::hsum8(acc);
}
// K2Y (bench): r26's K (iq1m_kpass<1>, E-cores) with the bias, the pre-scaled grid and the pext f16, still in 256-bit registers
inline float iq1m_k2y_row(const uint8_t* row, int nb, const block_q8_K* y, const int16_t* P9) {
    const r26::Tabs& T = r26::tabs();
    const Tabs& U = tabs();
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t* q8 = y[i].qs;
        const int16_t* Pi = P9 + (size_t) i * 128;
        const uint8_t* b = row + (size_t) i * 56;
        _mm_prefetch((const char*) b + 1024, _MM_HINT_T0);
        const uint8_t* qh = b + 32;
        const uint8_t* sc = b + 48;
        uint64_t sc64;
        std::memcpy(&sc64, sc, 8);
        const uint16_t f16 = (uint16_t) _pext_u64(sc64, 0xF000F000F000F000ull);
        __m256i a0 = _mm256_setzero_si256(), a1 = a0;
#pragma GCC unroll 8
        for (int c = 0; c < 8; ++c) {
            const unsigned h = r26::u16(qh + 2 * c);
            const uint8_t* q = b + 4 * c;
            const __m256i g = r26::tab4(U.g8, q[0] | ((h << 8) & 0x700), q[1] | ((h << 4) & 0x700), q[2] | (h & 0x700),
                                        q[3] | ((h >> 4) & 0x700));
            const __m256i u = _mm256_or_si256(g, r26::ld(U.e2[_pext_u32(h, 0x8888u)]));
            const __m256i scv = r26::ld(T.sc1m[(r26::u16(sc + 2 * (c >> 1)) >> (6 * (c & 1))) & 63]);
            const __m256i t = _mm256_sub_epi16(_mm256_maddubs_epi16(u, r26::ld(q8 + 32 * c)), r26::ld(Pi + 16 * c));
            if (c & 1) a1 = _mm256_dpwssd_avx_epi32(a1, t, scv);
            else a0 = _mm256_dpwssd_avx_epi32(a0, t, scv);
        }
        const float d = _cvtsh_ss(f16) * y[i].d;
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(a0, a1)), acc);
    }
    return 0.125f * r26::hsum8(acc);
}
// K2X (E-cores): K2Y in 128-bit registers - a chunk's grid as two movq + pinsrq halves (groups 0, 1 | 2, 3), lanes 0-3 and 4-7 apart
inline float iq1m_k2x_row(const uint8_t* row, int nb, const block_q8_K* y, const int16_t* P9) {
    const r26::Tabs& T = r26::tabs();
    const Tabs& U = tabs();
    __m128 accl = _mm_setzero_ps(), acch = _mm_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t* q8 = y[i].qs;
        const int16_t* Pi = P9 + (size_t) i * 128;
        const uint8_t* b = row + (size_t) i * 56;
        _mm_prefetch((const char*) b + 1024, _MM_HINT_T0);
        const uint8_t* qh = b + 32;
        const uint8_t* sc = b + 48;
        uint64_t sc64;
        std::memcpy(&sc64, sc, 8);
        const uint16_t f16 = (uint16_t) _pext_u64(sc64, 0xF000F000F000F000ull);
        __m128i a0l = _mm_setzero_si128(), a0h = a0l, a1l = a0l, a1h = a0l;
#pragma GCC unroll 8
        for (int c = 0; c < 8; ++c) {
            const unsigned h = r26::u16(qh + 2 * c);
            const uint8_t* q = b + 4 * c;
            const __m128i gl = qq(U.g8, q[0] | ((h << 8) & 0x700), q[1] | ((h << 4) & 0x700));
            const __m128i gh = qq(U.g8, q[2] | (h & 0x700), q[3] | ((h >> 4) & 0x700));
            const uint64_t* e = U.e2[_pext_u32(h, 0x8888u)];
            const int16_t* s = T.sc1m[(r26::u16(sc + 2 * (c >> 1)) >> (6 * (c & 1))) & 63];
            const __m128i tl = _mm_sub_epi16(_mm_maddubs_epi16(_mm_or_si128(gl, ld128(e)), ld128(q8 + 32 * c)), ld128(Pi + 16 * c));
            const __m128i th = _mm_sub_epi16(_mm_maddubs_epi16(_mm_or_si128(gh, ld128(e + 2)), ld128(q8 + 32 * c + 16)), ld128(Pi + 16 * c + 8));
            if (c & 1) {
                a1l = _mm_dpwssd_avx_epi32(a1l, tl, ld128(s));
                a1h = _mm_dpwssd_avx_epi32(a1h, th, ld128(s + 8));
            } else {
                a0l = _mm_dpwssd_avx_epi32(a0l, tl, ld128(s));
                a0h = _mm_dpwssd_avx_epi32(a0h, th, ld128(s + 8));
            }
        }
        const float d = _cvtsh_ss(f16) * y[i].d;
        const __m128 dv = _mm_set1_ps(d);
        accl = _mm_fmadd_ps(dv, _mm_cvtepi32_ps(_mm_add_epi32(a0l, a1l)), accl);
        acch = _mm_fmadd_ps(dv, _mm_cvtepi32_ps(_mm_add_epi32(a0h, a1h)), acch);
    }
    return 0.125f * hsum_lh(accl, acch);
}

// ---- IQ2_XS (74-byte blocks: f16 d, 32 u16 = 9-bit grid index + 7-bit sign index, 8 scale bytes).  ggml's bits.
// GS2 (P-cores): r26's GS (iq2xs_gsrow) with the one-add sign vector
inline float iq2xs_gs2_row(const uint8_t* row, int nb, const block_q8_K* y) {
    const r26::Tabs& T = r26::tabs();
    const __m128i m511 = _mm_set1_epi32(511);
    const __m256i bhelper = _mm256_setr_epi8(0, (char) 0x80, (char) 0x80, 0, (char) 0x80, 0, 0, (char) 0x80, (char) 0x80, 0, 0, (char) 0x80, 0,
                                             (char) 0x80, (char) 0x80, 0, 0, (char) 0x80, (char) 0x80, 0, (char) 0x80, 0, 0, (char) 0x80,
                                             (char) 0x80, 0, 0, (char) 0x80, 0, (char) 0x80, (char) 0x80, 0);
    const __m256i shuff1 = _mm256_set_epi64x(0x0606060606060606ll, 0x0404040404040404ll, 0x0202020202020202ll, 0);
    const __m256i shuff2 = _mm256_set_epi64x(0x0e0e0e0e0e0e0e0ell, 0x0c0c0c0c0c0c0c0cll, 0x0a0a0a0a0a0a0a0all, 0x0808080808080808ll);
    const __m256i sel = _mm256_set1_epi64x(0x8040201008040201ll), k7f = _mm256_set1_epi8(0x7F);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t* q8 = y[i].qs;
        const uint8_t* b = row + (size_t) i * 74;
        _mm_prefetch((const char*) b + 1024, _MM_HINT_T0);
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
#pragma GCC unroll 2
        for (int h = 0; h < 2; ++h) {   // four chunks: sixteen u16
            const __m256i w16 = r26::ld(b + 2 + 32 * h);
            const __m256i psb1 = _mm256_srli_epi16(w16, 9);
            const __m256i full = _mm256_or_si256(psb1, _mm256_shuffle_epi8(bhelper, _mm256_xor_si256(psb1, _mm256_srli_epi16(w16, 13))));
            const __m256i f1 = _mm256_broadcastsi128_si256(_mm256_castsi256_si128(full));
            const __m256i f2 = _mm256_broadcastsi128_si256(_mm256_extracti128_si256(full, 1));
#pragma GCC unroll 4
            for (int k = 0; k < 4; ++k) {
                const int c = 4 * h + k;
                const __m256i fs = _mm256_shuffle_epi8(k < 2 ? f1 : f2, (k & 1) ? shuff2 : shuff1);
                const __m256i sg = _mm256_adds_epu8(_mm256_and_si256(fs, sel), k7f);
                const __m128i v = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*) (b + 2 + 8 * c)));
                const __m256i g = _mm256_i32gather_epi64((const long long*) iq2xs_grid, _mm_and_si128(v, m511), 8);
                const __m256i p = _mm256_maddubs_epi16(g, _mm256_sign_epi8(r26::ld(q8 + 32 * c), sg));
                if (c & 1) a1 = _mm256_dpwssd_avx_epi32(a1, p, r26::ld(T.sc16[b[66 + c]]));
                else a0 = _mm256_dpwssd_avx_epi32(a0, p, r26::ld(T.sc16[b[66 + c]]));
            }
        }
        const float d = _cvtsh_ss(r26::u16(b)) * y[i].d;
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(a0, a1)), acc);
    }
    return 0.125f * r26::hsum8(acc);
}
// R1X (E-cores): 128-bit - the grid entries as movq + pinsrq halves from the scalar indices (r26's R1), the sign vectors made in
// registers the way GS makes them (eight groups a register: their 7-bit indices, the parity by a pshufb table) with the one-add form
inline float iq2xs_r1x_row(const uint8_t* row, int nb, const block_q8_K* y) {
    const r26::Tabs& T = r26::tabs();
    const __m128i bhelper = _mm_setr_epi8(0, (char) 0x80, (char) 0x80, 0, (char) 0x80, 0, 0, (char) 0x80, (char) 0x80, 0, 0, (char) 0x80, 0,
                                          (char) 0x80, (char) 0x80, 0);
    // chunk k (0, 1) of eight u16: the low byte of u16 lane 4k + j (its group j's eight sign bits) to every byte of qword j - groups 0, 1
    // in the low register (sa), 2, 3 in the high one (sb)
    const __m128i sa0 = _mm_set_epi64x(0x0202020202020202ll, 0), sb0 = _mm_set_epi64x(0x0606060606060606ll, 0x0404040404040404ll);
    const __m128i sa1 = _mm_set_epi64x(0x0a0a0a0a0a0a0a0all, 0x0808080808080808ll), sb1 = _mm_set_epi64x(0x0e0e0e0e0e0e0e0ell, 0x0c0c0c0c0c0c0c0cll);
    const __m128i sel = _mm_set1_epi64x(0x8040201008040201ll), k7f = _mm_set1_epi8(0x7F);
    __m128 accl = _mm_setzero_ps(), acch = _mm_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t* q8 = y[i].qs;
        const uint8_t* b = row + (size_t) i * 74;
        _mm_prefetch((const char*) b + 1024, _MM_HINT_T0);
        __m128i a0l = _mm_setzero_si128(), a0h = a0l, a1l = a0l, a1h = a0l;
#pragma GCC unroll 4
        for (int hh = 0; hh < 4; ++hh) {   // chunks 2 hh and 2 hh + 1: eight u16
            const __m128i w8 = ld128(b + 2 + 16 * hh);
            const __m128i psb1 = _mm_srli_epi16(w8, 9);
            const __m128i full = _mm_or_si128(psb1, _mm_shuffle_epi8(bhelper, _mm_xor_si128(psb1, _mm_srli_epi16(w8, 13))));
#pragma GCC unroll 2
            for (int k = 0; k < 2; ++k) {
                const int c = 2 * hh + k;
                const __m128i sl = _mm_adds_epu8(_mm_and_si128(_mm_shuffle_epi8(full, k ? sa1 : sa0), sel), k7f);
                const __m128i sh = _mm_adds_epu8(_mm_and_si128(_mm_shuffle_epi8(full, k ? sb1 : sb0), sel), k7f);
                const uint8_t* q = b + 2 + 8 * c;
                const __m128i gl = qq(iq2xs_grid, r26::u16(q) & 511u, r26::u16(q + 2) & 511u);
                const __m128i gh = qq(iq2xs_grid, r26::u16(q + 4) & 511u, r26::u16(q + 6) & 511u);
                const int16_t* s = T.sc16[b[66 + c]];
                const __m128i pl = _mm_maddubs_epi16(gl, _mm_sign_epi8(ld128(q8 + 32 * c), sl));
                const __m128i ph = _mm_maddubs_epi16(gh, _mm_sign_epi8(ld128(q8 + 32 * c + 16), sh));
                if (c & 1) {
                    a1l = _mm_dpwssd_avx_epi32(a1l, pl, ld128(s));
                    a1h = _mm_dpwssd_avx_epi32(a1h, ph, ld128(s + 8));
                } else {
                    a0l = _mm_dpwssd_avx_epi32(a0l, pl, ld128(s));
                    a0h = _mm_dpwssd_avx_epi32(a0h, ph, ld128(s + 8));
                }
            }
        }
        const float d = _cvtsh_ss(r26::u16(b)) * y[i].d;
        const __m128 dv = _mm_set1_ps(d);
        accl = _mm_fmadd_ps(dv, _mm_cvtepi32_ps(_mm_add_epi32(a0l, a1l)), accl);
        acch = _mm_fmadd_ps(dv, _mm_cvtepi32_ps(_mm_add_epi32(a0h, a1h)), acch);
    }
    return 0.125f * hsum_lh(accl, acch);
}

// ---- IQ2_XXS in the S4 layout (four rows a group; a group's block: 4 f16, then a chunk at a time the four rows' 4 grid bytes and 4
// sas bytes - ds4_rows26.hpp).  ggml's bits.
// S4A (P-cores; TAB: S4T, the grid entries by broadcasts + blends instead of movq / pinsrq / inserti128): r26's iq2xxs_s4pass with the
// one-add sign vector
template <bool TAB>
inline void iq2xxs_s4a_pass(const uint8_t* w4, int nb, const block_q8_K* y, float* out) {
    const r26::Tabs& T = r26::tabs();
    const __m128i mfe = _mm_set1_epi8((char) 0xFE);
    const __m256i sel = _mm256_set1_epi64x(0x8040201008040201ll), k7f = _mm256_set1_epi8(0x7F);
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
            const __m256i yv = r26::ld(q8 + 32 * c);
#pragma GCC unroll 4
            for (int r = 0; r < 4; ++r) {
                const char o = (char) (4 * r);
                const __m256i ctl = _mm256_setr_epi8(o, o, o, o, o, o, o, o, o + 1, o + 1, o + 1, o + 1, o + 1, o + 1, o + 1, o + 1,
                                                     o + 2, o + 2, o + 2, o + 2, o + 2, o + 2, o + 2, o + 2, o + 3, o + 3, o + 3, o + 3,
                                                     o + 3, o + 3, o + 3, o + 3);
                const uint8_t* gq = q + 4 * r;
                __m256i g;
                if constexpr (TAB) {
                    g = r26::tab4(iq2xxs_grid, gq[0], gq[1], gq[2], gq[3]);
                } else {
                    g = _mm256_set_epi64x((long long) iq2xxs_grid[gq[3]], (long long) iq2xxs_grid[gq[2]], (long long) iq2xxs_grid[gq[1]],
                                          (long long) iq2xxs_grid[gq[0]]);
                }
                const __m256i sg = _mm256_adds_epu8(_mm256_and_si256(_mm256_shuffle_epi8(xx, ctl), sel), k7f);
                const __m256i p = _mm256_maddubs_epi16(g, _mm256_sign_epi8(yv, sg));
                a[r] = _mm256_dpwssd_avx_epi32(a[r], p, r26::ld(T.sc32[(m >> (4 * r)) & 15]));
            }
        }
        for (int r = 0; r < 4; ++r) {
            const float d = _cvtsh_ss(r26::u16(b + 2 * r)) * y[i].d;
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(a[r]), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = 0.125f * r26::hsum8(acc[r]);
}
// S4X (E-cores): the same in 128-bit registers - each row's grid as two movq + pinsrq halves, its signs as two pshufb / and / adds halves
inline void iq2xxs_s4x_pass(const uint8_t* w4, int nb, const block_q8_K* y, float* out) {
    const r26::Tabs& T = r26::tabs();
    const __m128i mfe = _mm_set1_epi8((char) 0xFE), sel = _mm_set1_epi64x(0x8040201008040201ll), k7f = _mm_set1_epi8(0x7F);
    __m128 accl[4], acch[4];
    for (int r = 0; r < 4; ++r) accl[r] = acch[r] = _mm_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t* q8 = y[i].qs;
        const uint8_t* b = w4 + (size_t) i * 264;
        _mm_prefetch((const char*) b + 1024, _MM_HINT_T0);
        _mm_prefetch((const char*) b + 1024 + 64, _MM_HINT_T0);
        _mm_prefetch((const char*) b + 1024 + 128, _MM_HINT_T0);
        _mm_prefetch((const char*) b + 1024 + 192, _MM_HINT_T0);
        __m128i al[4], ah[4];
        for (int r = 0; r < 4; ++r) al[r] = ah[r] = _mm_setzero_si128();
#pragma GCC unroll 8
        for (int c = 0; c < 8; ++c) {
            const uint8_t* q = b + 8 + 32 * c;
            const __m128i sas = ld128(q + 16);
            __m128i x = _mm_and_si128(sas, mfe);
            x = _mm_xor_si128(x, _mm_srli_epi16(x, 1));
            const unsigned m = (unsigned) _mm_movemask_epi8(_mm_slli_epi16(sas, 7));
            const __m128i yl = ld128(q8 + 32 * c), yh = ld128(q8 + 32 * c + 16);
#pragma GCC unroll 4
            for (int r = 0; r < 4; ++r) {
                const char o = (char) (4 * r);
                const __m128i cl = _mm_setr_epi8(o, o, o, o, o, o, o, o, o + 1, o + 1, o + 1, o + 1, o + 1, o + 1, o + 1, o + 1);
                const __m128i ch = _mm_setr_epi8(o + 2, o + 2, o + 2, o + 2, o + 2, o + 2, o + 2, o + 2, o + 3, o + 3, o + 3, o + 3, o + 3,
                                                 o + 3, o + 3, o + 3);
                const uint8_t* gq = q + 4 * r;
                const __m128i gl = qq(iq2xxs_grid, gq[0], gq[1]), gh = qq(iq2xxs_grid, gq[2], gq[3]);
                const __m128i sl = _mm_adds_epu8(_mm_and_si128(_mm_shuffle_epi8(x, cl), sel), k7f);
                const __m128i sh = _mm_adds_epu8(_mm_and_si128(_mm_shuffle_epi8(x, ch), sel), k7f);
                const __m128i s = ld128(T.sc32[(m >> (4 * r)) & 15]);   // (all 16 lanes 2 s + 1: the low half serves both)
                al[r] = _mm_dpwssd_avx_epi32(al[r], _mm_maddubs_epi16(gl, _mm_sign_epi8(yl, sl)), s);
                ah[r] = _mm_dpwssd_avx_epi32(ah[r], _mm_maddubs_epi16(gh, _mm_sign_epi8(yh, sh)), s);
            }
        }
        for (int r = 0; r < 4; ++r) {
            const float d = _cvtsh_ss(r26::u16(b + 2 * r)) * y[i].d;
            const __m128 dv = _mm_set1_ps(d);
            accl[r] = _mm_fmadd_ps(dv, _mm_cvtepi32_ps(al[r]), accl[r]);
            acch[r] = _mm_fmadd_ps(dv, _mm_cvtepi32_ps(ah[r]), acch[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = 0.125f * hsum_lh(accl[r], acch[r]);
}

// out[r] = row r . act for r0 <= r < r1 (n values a row, rb bytes apart; type 16: w in the S4 layout, r0 and r1 multiples of 4), one
// Q8_K activation, variant v (of_type(type, v)) - r26::rows' conventions
inline void rows(int type, int v, const uint8_t* w, size_t rb, int n, const void* act, float* out, int r0, int r1) {
    const int nb = n / 256;
    const block_q8_K* y = (const block_q8_K*) act;
    if (type == 29) {
        static thread_local std::vector<int16_t> P;
        P.resize((size_t) nb * 128);
        pair9(y, nb, P.data());
        const int16_t* p9 = P.data();
        switch (v) {
            case KG2: for (int r = r0; r < r1; ++r) out[r] = iq1m_kg2_row(w + (size_t) r * rb, nb, y, p9); return;
            case KGD: for (int r = r0; r < r1; ++r) out[r] = iq1m_kgd_row(w + (size_t) r * rb, nb, y, p9); return;
            case K2Y: for (int r = r0; r < r1; ++r) out[r] = iq1m_k2y_row(w + (size_t) r * rb, nb, y, p9); return;
            default: for (int r = r0; r < r1; ++r) out[r] = iq1m_k2x_row(w + (size_t) r * rb, nb, y, p9); return;
        }
    }
    if (type == 17) {
        if (v == GS2)
            for (int r = r0; r < r1; ++r) out[r] = iq2xs_gs2_row(w + (size_t) r * rb, nb, y);
        else
            for (int r = r0; r < r1; ++r) out[r] = iq2xs_r1x_row(w + (size_t) r * rb, nb, y);
        return;
    }
    if (type == 16) {
        for (int r = r0; r + 4 <= r1; r += 4) {
            if (v == S4X) iq2xxs_s4x_pass(w + (size_t) r * rb, nb, y, out + r);
            else if (v == S4T) iq2xxs_s4a_pass<true>(w + (size_t) r * rb, nb, y, out + r);
            else iq2xxs_s4a_pass<false>(w + (size_t) r * rb, nb, y, out + r);
        }
    }
}

}  // namespace k2
#else
#define K2_ROWS 0
#endif
