// Strata. one/core/one_convert.hpp - the load-time type conversion of a tensor (unit Q4FIX2 + U-GGUF-TYPES). ASD-STE100.
// Host code only, C++17, header only. It is a part of the loader layer (one_loader.hpp gives OneTensorDesc) and it stands in its own header: one_loader.hpp is read by a source
// whose preprocessor output must not change (tests/one/e3/I-LOOP.sh, ink_main.cpp with the switch unset). Include this header where a tensor is converted.
// Holds no model name, no model constant, no PC constant.
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

#include "kernels/one_uqk.hpp"            // the universal decode (one_uqk_dec16_k / one_uqk_dec16_ext)
#include "one_loader.hpp"                 // OneTensorDesc
#include "strata/artifact/gguf_reader.hpp"// strata::block_geometry
#include "strata/kernels/bf16_bits.hpp"   // bf16_from_f32, f32_from_bf16
#include "strata/kernels/f16_bits.hpp"    // f16_from_f32, f32_from_f16
#include "strata/quant/types.hpp"         // the GGUF type ids

namespace strata::one::loader {

inline bool can_convert_from(int from) {
    if (from < 0) return false;
    const uint32_t t = (uint32_t) from;
    return from == (int) strata::quant::Type::F16 || from == (int) strata::quant::Type::BF16 ||
           one_uqk_k_type(t) != 0 || one_uqk_ext_type(t) != 0;
}

// A kernel reads one type and the file can hold a different one. The tensor is converted at load.
// Supports any source in {F16, BF16, one_uqk_k_type, one_uqk_ext_type} to BF16, F16, or F32 (when from != to).
// The bits come from strata/kernels/bf16_bits.hpp (round to nearest, tie to even, NaN preserved) and f16_bits.hpp.
inline bool can_convert(int from, int to) {
    if (from == to) return false;
    if (to == (int) strata::quant::Type::BF16 || to == (int) strata::quant::Type::F16 || to == (int) strata::quant::Type::F32)
        return can_convert_from(from);
    return false;
}

// The n values of one row of type `from` (F16, BF16, or a type of one_uqk.hpp with n a multiple of its block) as floats.
inline void row_to_f32(int from, const uint8_t* row, int64_t n, float* out) {
    if (from == (int) strata::quant::Type::F16) {
        for (int64_t i = 0; i < n; ++i) out[i] = ::strata::kernels::f32_from_f16((uint16_t) one_uqk_ld16(row + 2 * i));
        return;
    }
    if (from == (int) strata::quant::Type::BF16) {
        for (int64_t i = 0; i < n; ++i) out[i] = ::strata::kernels::f32_from_bf16((uint16_t) one_uqk_ld16(row + 2 * i));
        return;
    }
    const uint32_t t = (uint32_t) from;
    const int k_mode = one_uqk_k_type(t);
    for (int64_t k32 = 0; k32 < n / 32; ++k32) {
        for (int h = 0; h < 2; ++h) {
            int8_t q[16];
            float dl = 0.0f, ml = 0.0f;
            if (k_mode) one_uqk_dec16_k(t, row, (int) k32, h, q, &dl, &ml, one_uqk_iq4nl_host);
            else one_uqk_dec16_ext(t, row, (int) k32, h, q, &dl, &ml, one_uqk_iq4nl_host, one_uqk_fp4_host, one_uqk_iq1s_host);
            for (int j = 0; j < 16; ++j) out[32 * k32 + 16 * h + j] = dl * (float) q[j] - ml;
        }
    }
}

// Converts `rows` contiguous rows of width `cols` from type `from` into `dst` as type `to` (BF16, F16, or F32).
inline bool convert_rows(int from, const uint8_t* src, int to, uint8_t* dst, int64_t rows, int64_t cols) {
    int bv = 0, bb = 0;
    if (src == nullptr || dst == nullptr || rows < 0 || cols <= 0 || !can_convert(from, to) ||
        !::strata::block_geometry((uint32_t) from, bv, bb) || bv <= 0 || bb <= 0 || cols % bv != 0) {
        return false;
    }
    const size_t src_rb = (size_t) (cols / bv) * (size_t) bb;
    const size_t dst_eb = to == (int) strata::quant::Type::F32 ? 4u : 2u;
    const size_t dst_rb = (size_t) cols * dst_eb;
    const bool to_bf16 = to == (int) strata::quant::Type::BF16;
    const bool to_f16 = to == (int) strata::quant::Type::F16;
    std::vector<float> f((size_t) cols);
    for (int64_t r = 0; r < rows; ++r) {
        row_to_f32(from, src + (size_t) r * src_rb, cols, f.data());
        uint8_t* out = dst + (size_t) r * dst_rb;
        if (to_bf16) {
            for (int64_t i = 0; i < cols; ++i) {
                const uint16_t h = ::strata::kernels::bf16_from_f32(f[(size_t) i]);
                std::memcpy(out + (size_t) i * 2u, &h, 2u);
            }
        } else if (to_f16) {
            for (int64_t i = 0; i < cols; ++i) {
                const uint16_t h = ::strata::kernels::f16_from_f32(f[(size_t) i]);
                std::memcpy(out + (size_t) i * 2u, &h, 2u);
            }
        } else {
            std::memcpy(out, f.data(), (size_t) cols * 4u);
        }
    }
    return true;
}

// The tensor `t` (rows of n values) as a tensor of type `to` (BF16, F16, or F32). `bytes` owns the new data and out->data points into it.
// false: no such conversion, no mapped bytes, or a row that is not whole blocks.
inline bool convert_tensor(const OneTensorDesc& t, int64_t n, int to, std::vector<uint8_t>* bytes, OneTensorDesc* out) {
    int bv = 0, bb = 0;
    if (t.data == nullptr || bytes == nullptr || out == nullptr || n <= 0 || !can_convert(t.native, to) ||
        !::strata::block_geometry((uint32_t) t.native, bv, bb) || bv <= 0 || bb <= 0 || n % bv != 0) {
        return false;
    }
    const uint64_t rb = (uint64_t) (n / bv) * (uint64_t) bb;
    if (t.bytes % rb != 0) return false;
    const int64_t rows = (int64_t) (t.bytes / rb);
    const size_t dst_eb = to == (int) strata::quant::Type::F32 ? 4u : 2u;
    bytes->resize((size_t) (rows * n) * dst_eb);
    if (!convert_rows(t.native, t.data, to, bytes->data(), rows, n)) return false;
    *out = t;
    out->native = to;
    out->type_name = to == (int) strata::quant::Type::BF16 ? "BF16" : (to == (int) strata::quant::Type::F16 ? "F16" : "F32");
    out->bytes = (uint64_t) bytes->size();
    out->data = bytes->data();
    return true;
}

}  // namespace strata::one::loader
