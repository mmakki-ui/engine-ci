// engine/src/inkling2/cuda/ink_uqk.cuh - ink/uqk (lever UQK; switch STRATA_ONE_UQK=1 or INK_UQK=1, with INK_LBX_TC=1 and LBX on).
// one/univ-uqk: the decode text of the 9 integer types is in the core (../../one/core/kernels/one_uqk.hpp, one_uqk_dec16_k), the ONE
// 16-weight decode record of the card and of the CPU lane. This file keeps the names of the gated file (wf28 patch_ink_UQK.py, b98 chain
// sha256 355e0b9f1d25d4a4) for k_ink_uqk_t64 and the dp4a skip test. The 9 LBXTC types go to ink_lbxtc_dec16 (ml = 0), as the parent.
// The engine includes this file after cuda/ink_lbxtc.cuh (inside namespace strata::ink). It defines no table and no device global memory.
#pragma once
#include "../../one/core/kernels/one_uqk.hpp"   // one/univ-uqk

// true: a type of the core decode (not of ink_lbxtc.cuh)
INK_LBX_HD bool ink_uqk_new_type(uint32_t t) { return one_uqk_k_type(t) != 0; }
// true: the type has a min (weight = dl * q - ml with ml != 0)
INK_LBX_HD bool ink_uqk_aff_type(uint32_t t) { return one_uqk_aff_type(t) != 0; }
// true: the expert runs in k_ink_uqk_t64. Gate / up rows of 2304 = 9 x 256: the 18 types. Down rows of 1152 = 36 x 32: only the
// 32 / 64-weight types Q4_0, Q5_0, Q8_0, IQ4_NL, Q2_0 (a row of 1152 is not whole 256-weight blocks).
INK_LBX_HD bool ink_uqk_ok(uint32_t gu, uint32_t dn) {
    return (ink_lbxtc_type(gu) || ink_uqk_new_type(gu)) && (dn == 2u || dn == 6u || dn == 8u || dn == 20u || dn == 42u);
}
INK_LBX_FN void ink_uqk_kscale(const uint8_t* s, int i, uint32_t* d, uint32_t* m) { one_uqk_kscale(s, i, d, m); }
INK_LBX_FN int ink_uqk_q3scale(const uint8_t* s, int i) { return one_uqk_q3scale(s, i); }

// The 16 weights 16 h .. 16 h + 15 of the 32-weight step k32 of one row (row = its first byte; h = 0 or 1): q[0..15], dl, ml.
INK_LBX_FN void ink_uqk_dec16(uint32_t t, const uint8_t* row, int k32, int h, int8_t* q, float* dl, float* ml) {
    *ml = 0.0f;
    if (!ink_uqk_new_type(t)) {   // the 9 LBXTC types: the LBXTC decode, unchanged
        ink_lbxtc_dec16(t, row, k32, h, q, *dl);
        return;
    }
    one_uqk_dec16_k(t, row, k32, h, q, dl, ml, kInkIq4NlLut);   // one/univ-uqk: the core decode (the card IQ4_NL table)
}
