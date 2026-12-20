#!/usr/bin/env bash
# Failing-first host test for U-GGUF-TYPES: GGUF type coverage, core UQK 17-type parity + banded prep_blocks,
# core one_convert.hpp (all 19 types + NaN preservation), CUDA device-pass check, PLE I8 (FP8 + nvfp4x16) open/decode,
# STRATA_D_FMTS / F16 / DS4 dense types / m.arch=qwen4exp profile rule.
set -euo pipefail

WT="$(cd "$(dirname "$0")/../../../.." && pwd)"
E="$WT/engine"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

fail=0
note_fail() {
    echo "FAIL: $1"
    fail=$((fail + 1))
}

# 1 & 2 & 3a: Runtime checks for gguf_reader, strata_quant (independent non-zero oracles),
#             rows_uqk 17 types (independent F16/BF16 oracles), and prep_blocks band coverage (B5).
cat > "$TMP/gguf_types_test.cpp" <<'EOF'
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/quant/types.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/fp16.hpp"
#include "internal.hpp"
#include "one/core/kernels/one_uqk.hpp"
#include "one/fmt/uqk/rows_uqk.hpp"
#include "one/fmt/iq256/rows_iq256.hpp"

namespace {

int chk(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        return 1;
    }
    return 0;
}

void fill_pattern(std::vector<uint8_t>& buf, uint32_t seed) {
    uint32_t x = seed ? seed : 0x12345678u;
    for (size_t i = 0; i < buf.size(); ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        buf[i] = static_cast<uint8_t>(x & 0xFFu);
    }
}

void sanitize_block(uint32_t t, std::vector<uint8_t>& blk) {
    auto set_f16 = [&](size_t off, float v) {
        uint16_t h = strata::kernels::f16_from_f32(v);
        std::memcpy(blk.data() + off, &h, 2);
    };
    auto set_f32 = [&](size_t off, float v) {
        std::memcpy(blk.data() + off, &v, 4);
    };
    switch (t) {
        case 1: set_f16(0, 0.375f); break;
        case 2: case 3: case 6: case 7: case 8:
            set_f16(0, 0.03125f);
            if (t == 3 || t == 7) set_f16(2, -0.125f);
            break;
        case 10: case 11: case 12: case 13: case 14:
            if (t == 11) set_f16(108, 0.03125f);
            else if (t == 14) set_f16(208, 0.03125f);
            else {
                set_f16(t == 10 ? 80 : 0, 0.03125f);
                set_f16(t == 10 ? 82 : 2, 0.015625f);
            }
            break;
        case 15: set_f32(0, 0.03125f); break;
        case 19: set_f16(0, 0.125f); break;
        case 20: case 23: set_f16(0, 0.03125f); break;
        case 30: {
            uint16_t bh = strata::kernels::bf16_from_f32(0.375f);
            std::memcpy(blk.data(), &bh, 2);
            break;
        }
        case 34: set_f16(52, 0.125f); break;
        case 35: set_f16(64, 0.125f); break;
        case 39: blk[0] = 125; break;
        case 40: blk[0] = 0x38; blk[1] = 0x3C; blk[2] = 0x40; blk[3] = 0x44; break;
        case 41: set_f16(0, 0.25f); break;
        case 42: set_f16(0, 0.0625f); break;
        default: break;
    }
}

// Independent reference oracles for TQ1_0 (34), TQ2_0 (35), Q1_0 (41), Q8_K (15)
void ref_dequant_tq1_0(const uint8_t* raw, int n, std::vector<float>& out) {
    out.resize(static_cast<size_t>(n));
    const uint8_t pow3[5] = {1, 3, 9, 27, 81};
    const int nb = n / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = raw + static_cast<size_t>(b) * 54u;
        uint16_t dh = 0;
        std::memcpy(&dh, blk + 52, 2);
        const float d = strata::kernels::f32_from_f16(dh);
        int idx = b * 256;
        // qs[0..31]: 5 trits per byte in 32-byte block, then qs[32..47]: 5 trits per byte in 16-byte block
        for (int p = 0; p < 5; ++p)
            for (int m = 0; m < 32; ++m) {
                uint8_t q = static_cast<uint8_t>(blk[m] * pow3[p]);
                int t = static_cast<int>((static_cast<uint16_t>(q) * 3u) >> 8) - 1;
                out[idx++] = static_cast<float>(t) * d;
            }
        for (int p = 0; p < 5; ++p)
            for (int m = 0; m < 16; ++m) {
                uint8_t q = static_cast<uint8_t>(blk[32 + m] * pow3[p]);
                int t = static_cast<int>((static_cast<uint16_t>(q) * 3u) >> 8) - 1;
                out[idx++] = static_cast<float>(t) * d;
            }
        // qh[0..3]: 4 trits per byte
        for (int p = 0; p < 4; ++p)
            for (int m = 0; m < 4; ++m) {
                uint8_t q = static_cast<uint8_t>(blk[48 + m] * pow3[p]);
                int t = static_cast<int>((static_cast<uint16_t>(q) * 3u) >> 8) - 1;
                out[idx++] = static_cast<float>(t) * d;
            }
    }
}

void ref_dequant_tq2_0(const uint8_t* raw, int n, std::vector<float>& out) {
    out.resize(static_cast<size_t>(n));
    const int nb = n / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = raw + static_cast<size_t>(b) * 66u;
        uint16_t dh = 0;
        std::memcpy(&dh, blk + 64, 2);
        const float d = strata::kernels::f32_from_f16(dh);
        int idx = b * 256;
        for (int j = 0; j < 64; j += 32)
            for (int l = 0; l < 4; ++l)
                for (int m = 0; m < 32; ++m) {
                    int t = static_cast<int>((blk[j + m] >> (2 * l)) & 3u) - 1;
                    out[idx++] = static_cast<float>(t) * d;
                }
    }
}

void ref_dequant_q1_0(const uint8_t* raw, int n, std::vector<float>& out) {
    out.resize(static_cast<size_t>(n));
    const int nb = n / 128;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = raw + static_cast<size_t>(b) * 18u;
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const float d = strata::kernels::f32_from_f16(dh);
        for (int j = 0; j < 128; ++j) {
            const uint8_t bit = (blk[2 + j / 8] >> (j % 8)) & 1u;
            out[static_cast<size_t>(b) * 128u + static_cast<size_t>(j)] = bit ? d : -d;
        }
    }
}

} // namespace

int main() {
    int fails = 0;

    // (1) gguf_reader: IQ1_M name + block_geometry for 15, 34, 35, 41
    fails += chk(std::strcmp(strata::ggml_type_name(29), "IQ1_M") == 0,
                 "ggml_type_name(29) != IQ1_M");
    struct GeomWant { uint32_t t; int elems; int bytes; };
    const GeomWant geoms[] = {{15u, 256, 292}, {34u, 256, 54}, {35u, 256, 66}, {41u, 128, 18}};
    for (const auto& g : geoms) {
        int e = 0, b = 0;
        bool ok = strata::block_geometry(g.t, e, b);
        if (!ok || e != g.elems || b != g.bytes) {
            std::fprintf(stderr, "FAIL: block_geometry(%u) got ok=%d e=%d b=%d want %d/%d\n",
                         g.t, ok ? 1 : 0, e, b, g.elems, g.bytes);
            ++fails;
        }
    }

    // (2) strata::quant::dequant_row against independent multi-block non-zero oracles for 15, 34, 35, 41
    {
        const int n = 512;
        for (uint32_t t : {15u, 34u, 35u, 41u}) {
            auto qt = static_cast<strata::quant::Type>(t);
            const auto* info = strata::quant::type_info(qt);
            if (!info || !strata::quant::can_dequant(qt)) {
                std::fprintf(stderr, "FAIL: missing quant info/dequant for %u\n", t);
                ++fails;
                continue;
            }
            const int nblk = n / info->blck;
            std::vector<uint8_t> raw(static_cast<size_t>(nblk) * info->bytes);
            for (int b = 0; b < nblk; ++b) {
                std::vector<uint8_t> blk(info->bytes);
                fill_pattern(blk, 700u + t * 17u + static_cast<uint32_t>(b));
                sanitize_block(t, blk);
                std::memcpy(raw.data() + static_cast<size_t>(b) * info->bytes, blk.data(), info->bytes);
            }
            std::vector<float> got(n, NAN), ref(n, 0.0f);
            strata::quant::dequant_row(qt, raw.data(), got.data(), n);
            if (t == 15u) {
                for (int b = 0; b < nblk; ++b) {
                    const auto* blk = reinterpret_cast<const block_q8_K*>(raw.data()) + b;
                    for (int j = 0; j < QK_K; ++j) ref[b * QK_K + j] = blk->d * static_cast<float>(blk->qs[j]);
                }
            } else if (t == 34u) ref_dequant_tq1_0(raw.data(), n, ref);
            else if (t == 35u) ref_dequant_tq2_0(raw.data(), n, ref);
            else ref_dequant_q1_0(raw.data(), n, ref);
            for (int i = 0; i < n; ++i) {
                if (!std::isfinite(got[i]) || std::fabs(got[i] - ref[i]) > 1e-6f) {
                    std::fprintf(stderr, "FAIL: dequant_row(%u)[%d] got %g ref %g\n", t, i, got[i], ref[i]);
                    ++fails;
                    break;
                }
            }
        }
    }

    // (3) rows_uqk 17-type lane: row_dot parity vs independent reference AND prep_blocks band parity vs prep (B5)
    setenv("STRATA_ONE_UQK", "1", 1);
    int reg_cnt = strata::one::cpu::uqk::register_missing(nullptr);
    fails += chk(reg_cnt == 17, "rows_uqk::register_missing count != 17");

    const uint32_t uqk17[17] = {1u, 2u, 3u, 6u, 7u, 8u, 10u, 11u, 12u, 13u, 14u, 19u, 23u, 30u, 39u, 40u, 42u};
    for (uint32_t t : uqk17) {
        const auto* fmt = strata::one::lane::find_fmt(strata::one::cpu::uqk::kOneUqkFmtBase + static_cast<int>(t));
        if (!fmt) {
            std::fprintf(stderr, "FAIL: rows_uqk fmt(%u) not registered\n", t);
            ++fails;
            continue;
        }
        auto qt = static_cast<strata::quant::Type>(t);
        const auto* info = strata::quant::type_info(qt);
        const int bv = fmt->blk_vals;
        if (!info || bv <= 0) {
            std::fprintf(stderr, "FAIL: quant/fmt info invalid for %u\n", t);
            ++fails;
            continue;
        }
        const int n = 512;
        const int nblk_quant = n / info->blck;
        std::vector<uint8_t> w(static_cast<size_t>(nblk_quant) * info->bytes);
        for (int b = 0; b < nblk_quant; ++b) {
            std::vector<uint8_t> blk(info->bytes);
            fill_pattern(blk, 500u + t * 31u + static_cast<uint32_t>(b));
            sanitize_block(t, blk);
            std::memcpy(w.data() + static_cast<size_t>(b) * info->bytes, blk.data(), info->bytes);
        }
        std::vector<float> act(n);
        for (int i = 0; i < n; ++i) act[i] = std::sin(0.07f * static_cast<float>(i)) * 0.5f;

        // Independent reference dequant for F16/BF16 (f16_bits/bf16_bits, NOT one_uqk) and strata::quant::dequant_row
        std::vector<float> wf(n);
        if (t == 1u) {
            for (int i = 0; i < n; ++i) {
                uint16_t h = 0;
                std::memcpy(&h, w.data() + i * 2, 2);
                wf[i] = strata::kernels::f32_from_f16(h);
            }
        } else if (t == 30u) {
            for (int i = 0; i < n; ++i) {
                uint16_t h = 0;
                std::memcpy(&h, w.data() + i * 2, 2);
                wf[i] = strata::kernels::f32_from_bf16(h);
            }
        } else {
            strata::quant::dequant_row(qt, w.data(), wf.data(), n);
        }
        double ref = 0.0, norm_w2 = 0.0, norm_x2 = 0.0;
        for (int i = 0; i < n; ++i) {
            ref += static_cast<double>(wf[i]) * static_cast<double>(act[i]);
            norm_w2 += static_cast<double>(wf[i]) * static_cast<double>(wf[i]);
            norm_x2 += static_cast<double>(act[i]) * static_cast<double>(act[i]);
        }

        std::vector<uint8_t> abuf(fmt->act_bytes(fmt, n));
        fmt->prep(fmt, act.data(), n, abuf.data());
        one_mat mat{w.data(), w.size(), nullptr, 0, n, 1.0f, 1, nullptr};
        const float* xp = act.data();
        const void* xsp = abuf.data();
        float got = 0.0f;
        float* yp = &got;
        fmt->rows(fmt, &mat, 0, 1, &xp, &xsp, 1, &yp);
        float tol = std::max(5e-3f, static_cast<float>(std::sqrt(norm_w2 * norm_x2)) * 2e-2f);
        if (!std::isfinite(got) || std::fabs(got - static_cast<float>(ref)) > tol) {
            std::fprintf(stderr, "FAIL: uqk row_dot(%u) got %g ref %g tol %g\n", t, got, ref, tol);
            ++fails;
        }

        // B5: prep_blocks band split parity vs prep (using non-zero b0 and sentinel outside band)
        const int nb_lane = n / bv;
        const int mid = nb_lane / 2;
        std::vector<uint8_t> band_full(abuf.size(), 0xA5);
        fmt->prep_blocks(fmt, act.data(), 0, mid, band_full.data(), n);
        fmt->prep_blocks(fmt, act.data() + mid * bv, mid, nb_lane, band_full.data(), n);
        if (std::memcmp(band_full.data(), abuf.data(), abuf.size()) != 0) {
            std::fprintf(stderr, "FAIL: uqk prep_blocks(%u, bv=%d) band split != prep\n", t, bv);
            ++fails;
        }
        if (nb_lane >= 2) {
            // Check sub-band [1, nb_lane-1) leaves edge slots untouched at 0xA5 and matches prep inside
            const int b0 = 1, b1 = nb_lane - 1;
            const size_t slot_b = abuf.size() / static_cast<size_t>(nb_lane);
            std::vector<uint8_t> sub(abuf.size(), 0xA5);
            fmt->prep_blocks(fmt, act.data() + b0 * bv, b0, b1, sub.data(), n);
            bool ok_edge = true;
            for (size_t i = 0; i < slot_b; ++i)
                if (sub[i] != 0xA5 || sub[abuf.size() - 1u - i] != 0xA5) ok_edge = false;
            const bool ok_mid = std::memcmp(sub.data() + static_cast<size_t>(b0) * slot_b,
                                            abuf.data() + static_cast<size_t>(b0) * slot_b,
                                            static_cast<size_t>(b1 - b0) * slot_b) == 0;
            if (!ok_edge || !ok_mid) {
                std::fprintf(stderr, "FAIL: uqk prep_blocks(%u, bv=%d) sub-band [1,%d) corrupts neighbors or bytes\n", t, bv, b1);
                ++fails;
            }
        }
    }

    return fails ? 1 : 0;
}
EOF

# 3b & 4: core one_convert.hpp (all 19 types non-zero -> F32/BF16/F16 + NaN preservation) and PLE I8 (FP8 + nvfp4x16) open & decode.
cat > "$TMP/gguf_types_api_test.cpp" <<'EOF'
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/quant/types.hpp"
#include "strata/quant/dequant.hpp"
#include "one/core/one_convert.hpp"
#include "qwen4/qwen4_ple.hpp"

namespace {

void fill_pattern(std::vector<uint8_t>& buf, uint32_t seed) {
    uint32_t x = seed ? seed : 0x9E3779B9u;
    for (size_t i = 0; i < buf.size(); ++i) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        buf[i] = static_cast<uint8_t>(x & 0xFFu);
    }
}

void sanitize_block(uint32_t t, std::vector<uint8_t>& blk) {
    auto set_f16 = [&](size_t off, float v) {
        uint16_t h = strata::kernels::f16_from_f32(v);
        std::memcpy(blk.data() + off, &h, 2);
    };
    auto set_f32 = [&](size_t off, float v) { std::memcpy(blk.data() + off, &v, 4); };
    switch (t) {
        case 1: set_f16(0, -0.625f); break;
        case 2: case 3: case 6: case 7: case 8:
            set_f16(0, 0.03125f);
            if (t == 3 || t == 7) set_f16(2, -0.125f);
            break;
        case 10: case 11: case 12: case 13: case 14:
            if (t == 11) set_f16(108, 0.03125f);
            else if (t == 14) set_f16(208, 0.03125f);
            else { set_f16(t == 10 ? 80 : 0, 0.03125f); set_f16(t == 10 ? 82 : 2, 0.015625f); }
            break;
        case 15: set_f32(0, 0.03125f); break;
        case 19: set_f16(0, 0.125f); break;
        case 20: case 23: set_f16(0, 0.03125f); break;
        case 30: { uint16_t bh = strata::kernels::bf16_from_f32(-0.625f); std::memcpy(blk.data(), &bh, 2); break; }
        case 39: blk[0] = 126; break;
        case 40: blk[0] = 0x38; blk[1] = 0x3C; blk[2] = 0x40; blk[3] = 0x44; break;
        case 42: set_f16(0, 0.0625f); break;
        default: break;
    }
}

void push_u32(std::vector<uint8_t>& b, uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu)); }
void push_u64(std::vector<uint8_t>& b, uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu)); }
void push_f32(std::vector<uint8_t>& b, float f) { uint32_t u; std::memcpy(&u, &f, 4); push_u32(b, u); }
void push_str(std::vector<uint8_t>& b, const std::string& s) { push_u64(b, s.size()); b.insert(b.end(), s.begin(), s.end()); }

bool write_ple_gguf(const std::string& path, const char* ple_fmt, float ple_scale,
                    uint64_t ne0, uint64_t ne1, const std::vector<uint8_t>& payload) {
    std::vector<uint8_t> h;
    h.insert(h.end(), {'G', 'G', 'U', 'F'});
    push_u32(h, 3u);
    push_u64(h, 1ull); // 1 tensor
    push_u64(h, 3ull); // 3 metadata KVs
    push_str(h, "general.architecture"); push_u32(h, 8u); push_str(h, "strata-ple");
    push_str(h, "strata.ple.format");    push_u32(h, 8u); push_str(h, ple_fmt);
    push_str(h, "strata.ple.scale");     push_u32(h, 6u); push_f32(h, ple_scale);
    push_str(h, "per_layer_token_embd.weight");
    push_u32(h, 2u);
    push_u64(h, ne0);
    push_u64(h, ne1);
    push_u32(h, 24u); // I8
    push_u64(h, 0ull);
    while (h.size() % 32u != 0u) h.push_back(0u);
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    const bool ok = std::fwrite(h.data(), 1, h.size(), fp) == h.size() &&
                    std::fwrite(payload.data(), 1, payload.size(), fp) == payload.size();
    std::fclose(fp);
    return ok;
}

float fp8_e4m3_oracle(uint8_t b, float scale) {
    const uint32_t s = (b >> 7) & 1u, exp = (b >> 3) & 15u, man = b & 7u;
    if ((b & 0x7Fu) == 0x7Fu) return NAN;
    float v = (exp == 0u) ? std::ldexp(static_cast<float>(man), -9)
                          : std::ldexp(1.0f + static_cast<float>(man) / 8.0f, static_cast<int>(exp) - 7);
    return (s ? -v : v) * scale;
}

float nvfp4_e2m1_oracle(uint8_t code) {
    static const float tbl[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                  -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    return tbl[code & 15u];
}

float ue4m3_oracle(uint8_t x) {
    if (x == 0x7Fu || x == 0xFFu) return NAN;
    const uint32_t exp = (x >> 3) & 15u, man = x & 7u;
    return (exp == 0u) ? std::ldexp(static_cast<float>(man), -9)
                       : std::ldexp(1.0f + static_cast<float>(man) / 8.0f, static_cast<int>(exp) - 7);
}

} // namespace

int main(int argc, char** argv) {
    const std::string tmp = argc > 1 ? argv[1] : "/tmp";
    int fails = 0;
    namespace L = ::strata::one::loader;

    // All 19 supported types (including IQ4_NL = 20) on random non-zero multi-row payloads -> F32, BF16, F16
    const int cvt_types[] = {1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15, 19, 20, 23, 30, 39, 40, 42};
    for (int t : cvt_types) {
        auto qt = static_cast<strata::quant::Type>(t);
        const auto* info = strata::quant::type_info(qt);
        if (!info) { ++fails; continue; }
        const int rows = 2, cols = 256;
        const int nblk = cols / info->blck;
        const size_t row_b = static_cast<size_t>(nblk) * info->bytes;
        std::vector<uint8_t> src(static_cast<size_t>(rows) * row_b);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nblk; ++b) {
                std::vector<uint8_t> blk(info->bytes);
                fill_pattern(blk, 1100u + static_cast<uint32_t>(t * 97 + r * 31 + b));
                sanitize_block(static_cast<uint32_t>(t), blk);
                std::memcpy(src.data() + static_cast<size_t>(r) * row_b + static_cast<size_t>(b) * info->bytes,
                            blk.data(), info->bytes);
            }
        }
        L::OneTensorDesc td{};
        td.name = "test"; td.native = t; td.ndim = 2; td.shape[0] = cols; td.shape[1] = rows;
        td.bytes = src.size(); td.data = src.data();

        for (int dst_t : {0, 1, 30}) {
            if (dst_t == t) continue;
            if (!L::can_convert(t, dst_t)) {
                std::fprintf(stderr, "FAIL: can_convert(%d, %d) false\n", t, dst_t);
                ++fails;
                continue;
            }
            std::vector<uint8_t> out_bytes;
            L::OneTensorDesc out_td{};
            if (!L::convert_tensor(td, cols, dst_t, &out_bytes, &out_td)) {
                std::fprintf(stderr, "FAIL: convert_tensor(%d -> %d) failed\n", t, dst_t);
                ++fails;
                continue;
            }
            for (int r = 0; r < rows; ++r) {
                std::vector<float> ref(cols);
                const uint8_t* rsrc = src.data() + static_cast<size_t>(r) * row_b;
                if (t == 1) {
                    for (int i = 0; i < cols; ++i) { uint16_t h; std::memcpy(&h, rsrc + i * 2, 2); ref[i] = strata::kernels::f32_from_f16(h); }
                } else if (t == 30) {
                    for (int i = 0; i < cols; ++i) { uint16_t h; std::memcpy(&h, rsrc + i * 2, 2); ref[i] = strata::kernels::f32_from_bf16(h); }
                } else {
                    strata::quant::dequant_row(qt, rsrc, ref.data(), cols);
                }
                const uint8_t* rdst = out_bytes.data() + static_cast<size_t>(r) * static_cast<size_t>(cols) * (dst_t == 0 ? 4u : 2u);
                for (int i = 0; i < cols; ++i) {
                    if (dst_t == 0) {
                        float got = 0.0f; std::memcpy(&got, rdst + i * 4, 4);
                        if (std::fabs(got - ref[i]) > 1e-5f) {
                            std::fprintf(stderr, "FAIL: convert_tensor(%d->F32) r=%d[%d] got %g ref %g\n", t, r, i, got, ref[i]);
                            ++fails; break;
                        }
                    } else if (dst_t == 30) {
                        uint16_t got_h = 0; std::memcpy(&got_h, rdst + i * 2, 2);
                        uint16_t want_h = strata::kernels::bf16_from_f32(ref[i]);
                        if (got_h != want_h) {
                            std::fprintf(stderr, "FAIL: convert_tensor(%d->BF16) r=%d[%d] got 0x%04x want 0x%04x\n", t, r, i, got_h, want_h);
                            ++fails; break;
                        }
                    } else {
                        uint16_t got_h = 0; std::memcpy(&got_h, rdst + i * 2, 2);
                        uint16_t want_h = strata::kernels::f16_from_f32(ref[i]);
                        if (got_h != want_h) {
                            std::fprintf(stderr, "FAIL: convert_tensor(%d->F16) r=%d[%d] got 0x%04x want 0x%04x\n", t, r, i, got_h, want_h);
                            ++fails; break;
                        }
                    }
                }
            }
        }
    }

    // NaN preservation in one_convert (B2)
    {
        uint16_t bf_nans[3] = {0x7FFFu, 0xFFFFu, 0x7FC1u};
        uint8_t dst_f16[6] = {};
        if (!L::convert_rows(30, reinterpret_cast<const uint8_t*>(bf_nans), 1, dst_f16, 1, 3)) ++fails;
        for (int i = 0; i < 3; ++i) {
            uint16_t h = 0; std::memcpy(&h, dst_f16 + i * 2, 2);
            if (!((h & 0x7C00u) == 0x7C00u && (h & 0x3FFu) != 0u)) {
                std::fprintf(stderr, "FAIL: BF16->F16 NaN lost: 0x%04x -> 0x%04x\n", bf_nans[i], h);
                ++fails;
            }
        }
        uint8_t q8_blk[34] = {0xFFu, 0x7Fu}; // d = NaN f16
        for (int j = 0; j < 32; ++j) q8_blk[2 + j] = static_cast<uint8_t>(j + 1);
        uint8_t dst_bf[64] = {};
        if (!L::convert_rows(8, q8_blk, 30, dst_bf, 1, 32)) ++fails;
        for (int j = 0; j < 32; ++j) {
            uint16_t bh = 0; std::memcpy(&bh, dst_bf + j * 2, 2);
            if (!std::isnan(strata::kernels::f32_from_bf16(bh))) {
                std::fprintf(stderr, "FAIL: Q8_0->BF16 NaN lost at %d: 0x%04x\n", j, bh);
                ++fails; break;
            }
        }
    }

    // PLE geometry + PleTable::open + value decode for BOTH I8 formats: F8_E4M3 and nvfp4x16 (B4)
    {
        ::strata::kernels::PleConsts pc{};
        pc.ngram_size = 2;
        pc.heads_per_ngram = 1;
        pc.ple_head_dim = 64;
        pc.total_rows = 4;
        pc.mult[0] = 3; pc.mult[1] = 5;
        pc.vocab[0] = 4; pc.offset[0] = 0;
        std::string why;
        if (!::qwen4::ple::validate_geometry(pc, 64, 4ull * 64ull, &why, 24)) {
            std::fprintf(stderr, "FAIL: ple I8 FP8 validate_geometry: %s\n", why.c_str());
            ++fails;
        }
        const uint64_t nv_rb = ::strata::kernels::ple_format_info(::strata::kernels::PleFormat::NVFP4).row_bytes_for(64);
        if (nv_rb != 36u || !::qwen4::ple::validate_geometry(pc, 64, 4ull * nv_rb, &why, 24, "nvfp4x16") ||
            ::qwen4::ple::validate_geometry(pc, 64, 4ull * nv_rb - 1ull, &why, 24, "nvfp4x16")) {
            std::fprintf(stderr, "FAIL: ple I8 nvfp4x16 validate_geometry check failed\n");
            ++fails;
        }

        // Real PleTable::open + read_row for F8_E4M3 (I8)
        std::vector<uint8_t> fp8_data(4u * 64u);
        fill_pattern(fp8_data, 333u);
        for (auto& b : fp8_data) if ((b & 0x7Fu) == 0x7Fu) b = 0x38u; // avoid NaN code
        const std::string fp8_gguf = tmp + "/ple_fp8.gguf";
        if (!write_ple_gguf(fp8_gguf, "f8_e4m3", 0.25f, 64, 4, fp8_data)) { ++fails; }
        else {
            ::strata::kernels::PleTable tbl;
            ::strata::kernels::PleIoOptions io{};
            io.mode = ::strata::kernels::PleIo::Mmap;
            io.consts = &pc;
            std::string err;
            if (!tbl.open(fp8_gguf, err, io) || std::strcmp(tbl.format(), "F8_E4M3") != 0) {
                std::fprintf(stderr, "FAIL: PleTable F8_E4M3 open: %s\n", err.c_str());
                ++fails;
            } else {
                std::vector<float> got(64);
                tbl.read_row(2, got.data());
                for (int i = 0; i < 64; ++i) {
                    float want = fp8_e4m3_oracle(fp8_data[2 * 64 + i], 0.25f);
                    if (std::fabs(got[i] - want) > 1e-6f) {
                        std::fprintf(stderr, "FAIL: PleTable F8_E4M3 row 2[%d] got %g want %g\n", i, got[i], want);
                        ++fails; break;
                    }
                }
            }
        }

        // Real PleTable::open + read_row for nvfp4x16 (I8)
        std::vector<uint8_t> nv_data(4u * nv_rb);
        fill_pattern(nv_data, 444u);
        for (size_t r = 0; r < 4; ++r)
            for (size_t s = 0; s < 4; ++s)
                if ((nv_data[r * nv_rb + 32u + s] & 0x7Fu) == 0x7Fu) nv_data[r * nv_rb + 32u + s] = 0x38u;
        const std::string nv_gguf = tmp + "/ple_nvfp4.gguf";
        if (!write_ple_gguf(nv_gguf, "nvfp4x16", 0.5f, nv_rb, 4, nv_data)) { ++fails; }
        else {
            ::strata::kernels::PleTable tbl;
            ::strata::kernels::PleIoOptions io{};
            io.mode = ::strata::kernels::PleIo::Mmap;
            io.consts = &pc;
            std::string err;
            if (!tbl.open(nv_gguf, err, io) || std::strcmp(tbl.format(), "NVFP4") != 0) {
                std::fprintf(stderr, "FAIL: PleTable NVFP4 open: %s\n", err.c_str());
                ++fails;
            } else {
                std::vector<float> got(64);
                tbl.read_row(1, got.data());
                const uint8_t* row = nv_data.data() + nv_rb;
                for (int i = 0; i < 64; ++i) {
                    const uint8_t byte = row[i / 2];
                    const uint8_t code = (i & 1) ? (byte >> 4) : (byte & 15u);
                    const float bs = fp8_e4m3_oracle(row[32 + i / 16], 1.0f);
                    const float want = nvfp4_e2m1_oracle(code) * bs * 0.5f;
                    if (std::fabs(got[i] - want) > 1e-6f) {
                        std::fprintf(stderr, "FAIL: PleTable NVFP4 row 1[%d] got %g want %g\n", i, got[i], want);
                        ++fails; break;
                    }
                }
            }
        }
    }

    return fails ? 1 : 0;
}
EOF

echo "[GGUF-TYPES] compiling runtime harness..."
nice -n 19 g++ -std=c++17 -O1 -Wall -Wextra \
    -I"$E/include" -I"$E/src/quant" -I"$E/src" \
    "$TMP/gguf_types_test.cpp" \
    "$E/src/quant/types.cpp" \
    "$E/src/quant/dequant.cpp" \
    "$E/src/quant/act_ref.cpp" \
    "$E/src/quant/dot_generic.cpp" \
    -lm -o "$TMP/gguf_types_test" 2>"$TMP/compile.err" || {
    echo "FAIL: gguf_types_test compile failed:"
    cat "$TMP/compile.err"
    fail=$((fail + 1))
}

if [ -x "$TMP/gguf_types_test" ]; then
    if ! "$TMP/gguf_types_test"; then
        note_fail "gguf_types_test runtime checks failed"
    fi
fi

echo "[GGUF-TYPES] compiling API harness..."
if nice -n 19 g++ -std=c++17 -O1 -Wall -Wextra \
    -I"$E/include" -I"$E/src/quant" -I"$E/src" \
    "$TMP/gguf_types_api_test.cpp" \
    "$E/src/kernels/ngram.cpp" \
    "$E/src/ngram/ple_reader.cpp" \
    "$E/src/platform/memory.cpp" \
    "$E/src/platform/direct_file.cpp" \
    "$E/src/quant/types.cpp" \
    "$E/src/quant/dequant.cpp" \
    "$E/src/quant/act_ref.cpp" \
    "$E/src/quant/dot_generic.cpp" \
    -lm -lpthread -o "$TMP/gguf_types_api_test" 2>"$TMP/compile_api.err"; then
    if ! "$TMP/gguf_types_api_test" "$TMP"; then
        note_fail "gguf_types_api_test runtime checks failed"
    fi
else
    echo "FAIL: gguf_types_api_test compile failed:"
    cat "$TMP/compile_api.err"
    fail=$((fail + 1))
fi

# 3c. Simulated CUDA device-pass check (B1) + preprocessed declaration parity for one_uqk.hpp
echo "[GGUF-TYPES] checking simulated CUDA device pass..."
cat > "$TMP/nvcc_sim.h" <<'EOF'
#pragma once
#include <cstdint>
#include <cstring>
#include "cuda_runtime.h"
#ifndef __uint_as_float
inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
#endif
#ifndef __float_as_uint
inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
#endif
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaMemGetInfo(size_t* f, size_t* t) { if (f) *f = 0; if (t) *t = 0; return cudaSuccess; }
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
EOF
CUDA_SIM="-D__CUDACC__ -D__CUDA_ARCH__=890 -D__host__= -D__device__= -D__forceinline__=inline -D__global__= -D__shared__= -D__restrict__=__restrict__"
for f in qwen4_family_step.cu qwen4_trunk_ops.cu qwen4_mtp.cu; do
    if ! nice -n 19 g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror $CUDA_SIM \
        -I"$E/tests/one/b3b4cuda/syntax" -include "$TMP/nvcc_sim.h" \
        -x c++ -I"$E/src" -I"$E/include" "$E/src/qwen4/$f" 2>"$TMP/dev_$f.err"; then
        echo "FAIL: device-pass syntax check failed for $f:"
        head -20 "$TMP/dev_$f.err"
        fail=$((fail + 1))
    fi
done
cat > "$TMP/ds4_devpass.cpp" <<'EOF'
#include "dsv41/ds4_lane_fmts.hpp"
#include "one/core/one_convert.hpp"
#include "strata/artifact/gguf_reader.hpp"
int ds4_probe(int ggt, const uint8_t* raw, uint8_t* w, int n, int k) {
    int bv = 0, bb = 0;
    if (!strata::block_geometry((uint32_t)ggt, bv, bb)) return 0;
    if (!strata::one::loader::can_convert(ggt, 30)) return 0;
    return strata::one::loader::convert_rows(ggt, raw, 30, w, n, k) ? 1 : 0;
}
EOF
if ! nice -n 19 g++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror $CUDA_SIM \
    -I"$E/tests/one/b3b4cuda/syntax" -include "$TMP/nvcc_sim.h" \
    -I"$E/src/dsv41/compat" -I"$E/src/dsv41" -I"$E/include" -I"$E/third_party/ggml" -I"$E/third_party/strata-ggml/ggml/include" -I"$E/src" \
    "$TMP/ds4_devpass.cpp" 2>"$TMP/dev_ds4.err"; then
    echo "FAIL: device-pass syntax check failed for ds4_devpass.cpp:"
    head -20 "$TMP/dev_ds4.err"
    fail=$((fail + 1))
fi
nice -n 19 g++ -std=c++17 -E -P -I"$E/src" "$E/src/one/core/kernels/one_uqk.hpp" > "$TMP/uqk_host.i"
nice -n 19 g++ -std=c++17 -E -P $CUDA_SIM -I"$E/src" "$E/src/one/core/kernels/one_uqk.hpp" > "$TMP/uqk_dev.i"
for sym in one_uqk_fp4_host one_uqk_iq1s_host one_uqk_dec16_ext one_uqk_lane_type one_uqk_ext_type; do
    if ! grep -q "$sym" "$TMP/uqk_host.i" || ! grep -q "$sym" "$TMP/uqk_dev.i"; then
        note_fail "one_uqk.hpp device pass missing declaration: $sym"
    fi
done

# 4. qwen4_layer_bind.hpp must use core one_convert.hpp and NOT duplicate convert; one_uqk.hpp must not duplicate bf16/f16/geom
if grep -q 'namespace convert' "$E/src/qwen4/qwen4_layer_bind.hpp"; then
    note_fail "qwen4_layer_bind.hpp still defines local namespace convert"
fi
if ! grep -q 'one_convert\.hpp' "$E/src/qwen4/qwen4_layer_bind.hpp"; then
    note_fail "qwen4_layer_bind.hpp does not include core/one_convert.hpp"
fi
# one_uqk_f32_u32 (INT13-S2, unit U-INK-TIDY): no caller in engine/src; the f32 to bits calls of the core are f16_bits.hpp and bf16_bits.hpp
for bad_sym in one_uqk_f32_to_f16 one_uqk_bf16 one_uqk_f32_to_bf16 one_uqk_any_blk_bytes one_uqk_any_blk_vals one_uqk_can_convert one_uqk_convert_rows one_uqk_f32_u32 __CUDA_ARCH__; do
    if [ "$bad_sym" = "__CUDA_ARCH__" ]; then
        if grep -q '!defined(__CUDA_ARCH__)' "$E/src/one/core/kernels/one_uqk.hpp"; then
            note_fail "one_uqk.hpp still has #if !defined(__CUDA_ARCH__) hiding declarations"
        fi
    elif grep -q "$bad_sym" "$E/src/one/core/kernels/one_uqk.hpp"; then
        note_fail "one_uqk.hpp still defines a helper that is a duplicate or has no caller: $bad_sym"
    fi
done

# 5. iq_kernels.cu STRATA_D_FMTS/GU_FMTS/MMVQ_FMTS must have X(14) unconditionally and X(29) in D_FMTS, plus dq_f16
if ! grep '^#define STRATA_D_FMTS(X)' "$E/src/kernels/cuda/iq_kernels.cu" | grep 'X(14)' >/dev/null || \
   ! grep '^#define STRATA_D_FMTS(X)' "$E/src/kernels/cuda/iq_kernels.cu" | grep 'X(29)' >/dev/null || \
   ! grep '^#define STRATA_GU_FMTS(X)' "$E/src/kernels/cuda/iq_kernels.cu" | grep 'X(14)' >/dev/null || \
   ! grep '^#define STRATA_MMVQ_FMTS(X)' "$E/src/kernels/cuda/iq_kernels.cu" | grep 'X(14)' >/dev/null; then
    note_fail "iq_kernels.cu STRATA_*_FMTS missing X(14) or X(29)"
fi
if grep -q 'STRATA_Q6K_EXPERTS' "$E/src/kernels/cuda/iq_kernels.cu"; then
    note_fail "iq_kernels.cu still gated by STRATA_Q6K_EXPERTS"
fi
if ! grep -q 'dq_f16' "$E/src/kernels/cuda/iq_kernels.cu"; then
    note_fail "iq_kernels.cu missing dq_f16 F16 support"
fi

# 6. qwen4_trunk_ops.cu must support F16 (kTypeF16) in trunk_ops_type_ok and f16_matmul
if ! grep -q 'kTypeF16' "$E/src/qwen4/qwen4_trunk_ops.cu" || ! grep -q 'f16_matmul' "$E/src/qwen4/qwen4_trunk_ops.cu"; then
    note_fail "qwen4_trunk_ops.cu missing kTypeF16 / f16_matmul support"
fi

# 7. ds4_model.cu must allow dense 256-block K/IQ types + F16 + Q4_1 + Q5_1 + NVFP4 + Q2_0 via one_convert.hpp
if ! grep -A 85 'bool mat_bf16(' "$E/src/dsv41/ds4_model.cu" | grep 'type_on_device' >/dev/null; then
    note_fail "ds4_model.cu dense mat() does not route 256-block ds4_iq types via mat_gg"
fi
if ! grep -A 12 'static int dense_gg_type_of(' "$E/src/dsv41/ds4_model.cu" | grep '40' >/dev/null || \
   ! grep -A 12 'static int dense_gg_type_of(' "$E/src/dsv41/ds4_model.cu" | grep '42' >/dev/null || \
   ! grep -q 'strata::one::loader::convert_rows' "$E/src/dsv41/ds4_model.cu"; then
    note_fail "ds4_model.cu dense_gg_type_of / one_convert integration missing"
fi

# 8. one-profile.txt must scope STRATA_ONE_UQK=1 to m.arch=qwen4exp (NOT m.container=gguf) and DATA.SHA256 must pass (B3)
if ! grep -q '^SET|STRATA_ONE_UQK|1|m\.arch=qwen4exp|' "$E/data/one/one-profile.txt" || \
   grep -q '^SET|STRATA_ONE_UQK|1|m\.container=gguf|' "$E/data/one/one-profile.txt"; then
    note_fail "one-profile.txt STRATA_ONE_UQK=1 must be scoped to m.arch=qwen4exp, not m.container=gguf"
fi
if ! (cd "$E/data/one" && sha256sum -c DATA.SHA256 >/dev/null 2>&1); then
    note_fail "DATA.SHA256 verification failed"
fi

if [ "$fail" -ne 0 ]; then
    echo "FAIL GGUF-TYPES ($fail check groups failed)"
    exit 1
fi
echo "PASS GGUF-TYPES"
