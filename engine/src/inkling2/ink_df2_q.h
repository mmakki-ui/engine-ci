// ink_df2_q.h - ink/df2 (lane DF2-ENG, 27 Nov 2026): the row arithmetic of the two quantized forms of the drafter's mix file
// ("strata-dflash2-q1", make_mix_from_original.py), as plain functions that run on the host and on the card (the same text):
//   Q8_ROW  int8 values with one F32 scale a row: w = q * scale;
//   SF4     E2M1 codes, two a byte (the first value in the low nibble), one E4M3 scale byte for 16 values, one F32 w_outer a
//           tensor: w = e2m1(code) * (w_outer * e4m3(scale byte)).
// The activations stay F32 (no second rounding). The kernels of cuda/ink_df2.cuh call these functions; the host self-test calls
// them on random data and on the real file against the decode of ink_df2_st.h.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define INK_DF2_HD __host__ __device__ __forceinline__
#else
#define INK_DF2_HD inline
#endif

namespace ink_df2 {

INK_DF2_HD float q_e4m3(uint8_t c) {   // bias 7, 3 mantissa bits, subnormals in steps of 2^-9 (the sign bit is not used)
    const int e = (c >> 3) & 15, m = c & 7;
    float v = (e == 0) ? (float)m : (8.0f + (float)m);   // x 2^-9 or x 2^(e - 10)
    int sh = (e == 0) ? -9 : (e - 10);
    while (sh > 0) { v *= 2.0f; --sh; }
    while (sh < 0) { v *= 0.5f; ++sh; }
    return v;
}

INK_DF2_HD float q_e2m1(uint32_t c) {   // 4-bit code: bit 3 = the sign; magnitudes 0 0.5 1 1.5 2 3 4 6
    const uint32_t m = c & 7u;
    const float v = (m < 4u) ? 0.5f * (float)m : ((m < 6u) ? (float)(m - 2u) : ((m == 6u) ? 4.0f : 6.0f));
    return (c & 8u) ? -v : v;
}

// 16 values of one SF4 block (8 code bytes) against 16 activations; the caller multiplies the sum by the block scale.
INK_DF2_HD float q_sf4_block_dot(const uint8_t* codes8, const float* x16) {
    float acc = 0.0f;
    for (int b = 0; b < 8; ++b) {
        const uint32_t c = codes8[b];
        acc += q_e2m1(c & 15u) * x16[2 * b];
        acc += q_e2m1(c >> 4) * x16[2 * b + 1];
    }
    return acc;
}

// 16 int8 weights against 16 activations; the caller multiplies the row sum by the row scale.
INK_DF2_HD float q_q8_chunk_dot(const int8_t* w16, const float* x16) {
    float acc = 0.0f;
    for (int j = 0; j < 16; ++j) acc += (float)w16[j] * x16[j];
    return acc;
}

// Host reference of one output value (the self-test and a check of the kernels): row `row` of an SF4 card tensor
// ([16 bytes: F32 w_outer][rows * cols / 16 scale bytes][rows * cols / 2 code bytes]) against x [cols].
inline float q_sf4_row(const uint8_t* card, int64_t rows, int64_t cols, int64_t row, const float* x) {
    float wo;
    const uint8_t* p = card;
    uint8_t b4[4] = {p[0], p[1], p[2], p[3]};
    const uint32_t u = (uint32_t)b4[0] | ((uint32_t)b4[1] << 8) | ((uint32_t)b4[2] << 16) | ((uint32_t)b4[3] << 24);
    union { uint32_t u; float f; } cv;
    cv.u = u;
    wo = cv.f;
    const uint8_t* s = card + 16 + (size_t)row * (size_t)(cols / 16);
    const uint8_t* q = card + 16 + (size_t)rows * (size_t)(cols / 16) + (size_t)row * (size_t)(cols / 2);
    float acc = 0.0f;
    for (int64_t blk = 0; blk < cols / 16; ++blk) acc += (wo * q_e4m3(s[blk])) * q_sf4_block_dot(q + blk * 8, x + blk * 16);
    return acc;
}

// Row `row` of a Q8_ROW card tensor ([rows] F32 scales then [rows, cols] int8) against x [cols].
inline float q_q8_row(const uint8_t* card, int64_t rows, int64_t cols, int64_t row, const float* x) {
    union { uint32_t u; float f; } cv;
    const uint8_t* p = card + (size_t)row * 4;
    cv.u = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    const int8_t* w = reinterpret_cast<const int8_t*>(card + (size_t)rows * 4) + (size_t)row * (size_t)cols;
    float acc = 0.0f;
    for (int64_t k = 0; k < cols; k += 16) acc += q_q8_chunk_dot(w + k, x + k);
    return acc * cv.f;
}

}  // namespace ink_df2
