// engine/src/inkling2/cuda/ink_lbxtc.cuh - ink/lbxtc (lever LBXTC, switch INK_LBX_TC=1 with INK_LBX=1; lane LBX3, batch58): the tile
// decode of the tensor-core read kernel k_ink_lbxtc_t64 (cuda/ink_moe_cuda.cuh). ink_lbxtc_dec16 gives 16 weights of one weight row
// (weights 16 h .. 16 h + 15 of the 32-weight step k32) as 16 small integers q and one scale dl: weight j = dl * q[j], the same float
// as the llama.cpp dequantize function of the type (ggml/src/ggml-quants.c: dequantize_row_q2_0, _iq2_xxs, _iq2_xs, _iq2_s,
// _iq3_xxs, _iq3_s, _iq1_s, _iq1_m, _iq4_nl). The integers are in -127 .. 113: exact in FP16.
// Types: the 256-weight types IQ2_XXS 16, IQ2_XS 17, IQ3_XXS 18, IQ1_S 19, IQ3_S 21, IQ2_S 22, IQ1_M 29 (gate / up rows of 2304 =
// 9 blocks) and the 32 / 64-weight types IQ4_NL 20, Q2_0 42 (down rows of 1152 = 36 blocks of 32 or 18 blocks of 64).
// The engine includes this file after cuda/ink_lbx.cuh (inside namespace strata::ink): it uses the decode text and the tables of
// ink_lbx.cuh (kInkLbx*), and the engine tables kInkIq3XxsGrid, kInkIq4NlLut. It defines no table and no device global memory.
// Pure C++ for the host build of the self-test (lbxtc_selftest.py gives kInkIq3XxsGrid and kInkIq4NlLut from the engine text).
#pragma once

// true: this file decodes the type
INK_LBX_HD bool ink_lbxtc_type(uint32_t t) {
    return t == 16u || t == 17u || t == 18u || t == 19u || t == 21u || t == 22u || t == 29u || t == 20u || t == 42u;
}
// true: the expert runs in k_ink_lbxtc_t64: gate / up of a type of this file, down of a 32 / 64-weight type (a down row of 1152 is
// not whole 256-weight blocks)
INK_LBX_HD bool ink_lbxtc_ok(uint32_t gu, uint32_t dn) { return ink_lbxtc_type(gu) && (dn == 20u || dn == 42u); }

INK_LBX_FN void ink_lbxtc_un8(uint32_t w0, uint32_t w1, int8_t* q) {   // 8 signed bytes (w0: q[0..3], w1: q[4..7])
#if defined(__CUDACC__)
#pragma unroll
#endif
    for (int k = 0; k < 4; ++k) {
        q[k] = (int8_t)(uint8_t)((w0 >> (8 * k)) & 255u);
        q[4 + k] = (int8_t)(uint8_t)((w1 >> (8 * k)) & 255u);
    }
}

// The 16 weights 16 h .. 16 h + 15 of the 32-weight step k32 of one row (row = its first byte; h = 0 or 1): q[0..15] and dl.
INK_LBX_FN void ink_lbxtc_dec16(uint32_t t, const uint8_t* row, int k32, int h, int8_t* q, float& dl) {
    if (t == 20u) {            // IQ4_NL: 32 weights = d + 16 B; weight j = d * lut[qs[j] & 15], weight j + 16 = d * lut[qs[j] >> 4]
        const uint8_t* blk = row + (size_t)k32 * 18u;
        dl = ink_lbx_f16(ink_lbx_ld16(blk));
#if defined(__CUDACC__)
#pragma unroll
#endif
        for (int j = 0; j < 16; ++j) {
            const uint32_t b = blk[2 + j];
            q[j] = kInkIq4NlLut[h ? (b >> 4) : (b & 15u)];
        }
    } else if (t == 42u) {     // Q2_0: the chunks 2 h and 2 h + 1 of the 32-element group k32 (ink_lbx.cuh; one scale a 64 weights)
        uint32_t w0, w1, w2, w3;
        float d1;
        ink_lbx_decode_q2_0(row, k32, 2 * h, w0, w1, dl);
        ink_lbx_decode_q2_0(row, k32, 2 * h + 1, w2, w3, d1);
        ink_lbxtc_un8(w0, w1, q);
        ink_lbxtc_un8(w2, w3, q + 8);
    } else if (t == 18u) {     // IQ3_XXS: d, qs[64] grid indices, 32 B scales and signs = 98 B a 256 weights
        const uint8_t* blk = row + (size_t)(k32 >> 3) * 98u;
        const int sub = k32 & 7;
        const float d = ink_lbx_f16(ink_lbx_ld16(blk));
        const uint8_t* qs = blk + 2 + 8 * sub;
        const uint32_t a = ink_lbx_ld32(blk + 66 + 4 * sub);
        dl = d * (0.5f + (float)(a >> 28)) * 0.5f;
#if defined(__CUDACC__)
#pragma unroll
#endif
        for (int c = 0; c < 2; ++c) {
            const int l = 2 * h + c;
            const uint32_t s = ink_lbx_signs7((a >> (7 * l)) & 127u);
            const uint32_t g1 = kInkIq3XxsGrid[qs[2 * l + 0]];
            const uint32_t g2 = kInkIq3XxsGrid[qs[2 * l + 1]];
#if defined(__CUDACC__)
#pragma unroll
#endif
            for (int j = 0; j < 4; ++j) {
                const int m1 = (int)((g1 >> (8 * j)) & 255u);
                const int m2 = (int)((g2 >> (8 * j)) & 255u);
                q[8 * c + j] = (int8_t)(((s >> j) & 1u) ? -m1 : m1);
                q[8 * c + 4 + j] = (int8_t)(((s >> (j + 4)) & 1u) ? -m2 : m2);
            }
        }
    } else {                   // IQ2_XXS, IQ2_XS, IQ1_S, IQ3_S, IQ2_S, IQ1_M: the chunks 2 h and 2 h + 1 of ink_lbx_decode256
        const uint8_t* blk = row + (size_t)(k32 >> 3) * ink_lbx_block_bytes(t);
        uint32_t w0, w1, w2, w3;
        float d1;
        ink_lbx_decode256(t, blk, k32 & 7, 2 * h, w0, w1, dl);       // the chunks 2 h and 2 h + 1 have one scale (all 7 types)
        ink_lbx_decode256(t, blk, k32 & 7, 2 * h + 1, w2, w3, d1);
        ink_lbxtc_un8(w0, w1, q);
        ink_lbxtc_un8(w2, w3, q + 8);
    }
}
