// core/kernels/cpu/one_act.hpp - WP6F, 29 Nov 2026. ASD-STE100. The activation rows of the one expert job (FABLE-CPU-FOLD.md section 1.1).
// The text of each expression is the parent text: swiglu_clamp = the loop of the DeepSeek cpu_experts_mx (ds4_model.cu base lines 9234-9239);
// situ = cpuk_host_eval.inc lines 46-51 (the rows of the Inkling2 gate/up). f16_to_f32 = f16_to_f32_h (ink_hybrid.cuh), block sha 4e21e45148ab.
// The caps are data (the group of the job gives them). No model number is in this file.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
namespace strata::one::cpu {
inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            uint32_t mm = m, ee = 127 - 14;
            while ((mm & 0x0400u) == 0) { mm <<= 1; --ee; }
            f = s | (ee << 23) | ((mm & 0x03FFu) << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

// h = gate / (1 + exp(-gate)) * up, with the clamp of the limit lim (lim > 0: gate <= lim, -lim <= up <= lim; lim <= 0: no clamp)
inline float swiglu_clamp(float gv, float uv, float lim) {
    if (lim > 0.0f) {
        gv = std::min(gv, lim);
        uv = std::min(std::max(uv, -lim), lim);
    }
    return gv / (1.0f + std::exp(-gv)) * uv;
}
// the soft-capped gate and up: (cap_g tanh(g / cap_g) sig(g)) (cap_u tanh(u / cap_u)), sig = 1 / (1 + exp(-g)); the caller multiplies by the post value of the unit when the group has one
inline float situ(float g, float u, float cap_g, float cap_u) {
    const float sig = 1.0f / (1.0f + std::exp(-g));
    return (cap_g * std::tanh(g / cap_g) * sig) * (cap_u * std::tanh(u / cap_u));
}
}  // namespace strata::one::cpu
