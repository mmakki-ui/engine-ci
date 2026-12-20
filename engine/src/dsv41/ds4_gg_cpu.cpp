// Strata. The CPU lane of the DeepSeek-V4.1 engine path for ggml's block types (IQ2_XXS .. Q4_K, the experts of a requantized model):
// ggml-cpu's own row dots (type traits: vec_dot over the Q8_K / Q8_0 activation of vec_dot_type), one row at a time.  Maya's lane for
// these types (native_expert split-base rows) is not in Strata's tree; this one is plain and complete, not tuned.
#include "ds4_gguf_cpu.hpp"
#include "strata/kernels/bf16_bits.hpp"   // bf16_from_f32: the rounding of the core

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(STRATA_DSV41_TQ_CPU)
#include "ggml-cpu.h"
#include "ggml.h"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/iq_avx512.hpp"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <cpuid.h>
#endif

namespace strata::ds4::gguf {
namespace {
void init_once() {
    static std::once_flag f;
    std::call_once(f, [] { ggml_cpu_init(); });
}
size_t row_size(int type, int64_t k) { return ggml_row_size((ggml_type) type, k); }
}  // namespace

bool gg_cpu_type(int type) {
    // every type ggml-cpu has a row dot for (ds4_gguf.cu's known types); the i-quants with a device kernel are usually
    // placed in VRAM, but a pack may hand any of them to this lane
    switch (type) {
        case 10: case 11: case 12: case 13: case 14: case 16: case 17: case 18: case 19: case 20: case 21: case 22:
        case 23: case 29: return true;
        default: return false;
    }
}

static bool dbg() { static const bool on = std::getenv("DS4_DBG_GG") != nullptr; return on; }
bool gg_cpu_fmt(int tg, int td, int n_embd, int n_ff, IqCpu& f, std::string& err) {
    if (dbg()) std::fprintf(stderr, "gg_cpu_fmt %d %d\n", tg, td);
    init_once();
    if (!gg_cpu_type(tg) || !gg_cpu_type(td)) {
        err = "not ggml block types";
        return false;
    }
    const ggml_type_traits_cpu* a = ggml_get_type_traits_cpu((ggml_type) tg);
    const ggml_type_traits_cpu* b = ggml_get_type_traits_cpu((ggml_type) td);
    if (a == nullptr || b == nullptr || a->vec_dot == nullptr || b->vec_dot == nullptr) {
        err = "ggml-cpu has no row dot for these types";
        return false;
    }
    f.tg = tg;
    f.td = td;
    f.n_embd = n_embd;
    f.n_ff = n_ff;
    f.gu_act = (int) a->vec_dot_type;
    f.d_act = (int) b->vec_dot_type;
    f.gu_row = row_size(tg, n_embd);
    f.d_row = row_size(td, n_ff);
    f.act_bytes = row_size(f.gu_act, n_embd);
    f.h_bytes = row_size(f.d_act, n_ff);
    return true;
}

// x (k values) -> the activation type (Q8_K, Q8_0 ..) ggml-cpu's dot takes
void gg_cpu_quant(int act, const float* x, int k, void* dst) {
    init_once();
    if (dbg()) std::fprintf(stderr, "gg_cpu_quant act %d k %d\n", act, k);
    const ggml_type_traits_cpu* tc = ggml_get_type_traits_cpu((ggml_type) act);
    if (tc != nullptr && tc->from_float != nullptr) {
        tc->from_float(x, dst, k);
        return;
    }
    const ggml_type_traits* t = ggml_get_type_traits((ggml_type) act);
    if (dbg()) std::fprintf(stderr, "gg_cpu_quant: no cpu from_float, ref %p\n", (void*) (t ? t->from_float_ref : nullptr));
    t->from_float_ref(x, dst, k);
}

// Strata's AVX2 multi-token rows for the i-quants (iq256x_rows: each 32-value chunk decoded once, every token applies it).  They
// are ggml-cpu's vec_dot bit for bit (the integer sums are ggml's and the float additions come in ggml's order: ds4_gg_bench --exact,
// and own_ok() below checks it once per type on this CPU against the ggml-cpu build in use), so taking them or not never changes an
// answer, at any number of tokens - the choice is speed only.  Measured on the rows alone: no faster than ggml's dot at one token
// (both wait for the codebook lookups), x1.7-2.9 at 2-4 tokens, x1.4 on IQ3_S already at one; so by default ggml's dot below
// min_tokens(type) and these rows from there.  DS4_GG_IQ256=0 never takes them, =1 always (the old opt-in).
static int g_iq256 = -1;   // -1: from the environment and the CPU, 0 off, 1 always, 2 from min_tokens(type)
void gg_cpu_set_iq256(int mode) { g_iq256 = mode; }
// IQ1_M from one token too: ggml's own IQ1_M dot (and IQ1_S's) uses _pdep_u64 where the build has BMI2, which AMD Zen 1/2 run in
// microcode - 1.8 GB/s against these rows' 33 GB/s on an EPYC 7452 (a 2.00 set decodes 3x slower on one card), 19-31 GB/s on Intel.
// The rows are bit-identical, so taking them at every token count only changes the speed.
// IQ1_M at one token (a decoded word's CPU-lane rows) goes to ggml-cpu's dot where that dot has BMI2 and the CPU runs PDEP in hardware
// (iq1m_ggml, below; DS4_IQ1M_GGML=0: these rows from one token, as before; =1: ggml's dot whatever the build).  Measured with
// bench-cpulane on a Core Ultra 9 185H, real Coder-set experts, native ggml-cpu (BMI2): gate/up 2.65 GB/s against 1.69 on a P-core,
// down 2.92 against 2.10, 1.67-1.74 against 1.23-1.25 on an E-core - the same bits (own_ok checks it; the bench compares them).
static bool iq1m_ggml();
// lane-v8: IQ2_XXS (16) / IQ2_XS (17) from one token too (DS4_IQ2_OWN=0: ggml-cpu's dot below 2 tokens, as before) - measured with
// bench-cpulane on the 185H, real Coder-set experts, one thread: x1.12-1.21 on a P-core, x1.04-1.08 on an E-core, the same bits
static bool iq2_own() {
    static const bool on = std::getenv("DS4_IQ2_OWN") == nullptr || std::atoi(std::getenv("DS4_IQ2_OWN")) != 0;
    return on;
}
static int min_tokens(int type) {
    return type == 21 ? 1 : type == 29 ? (iq1m_ggml() ? 2 : 1) : (type == 16 || type == 17) && iq2_own() ? 1 : 2;
}
static bool own_ok(int type, int impl) {
    static std::once_flag once[2][32];
    static bool ok[2][32];
    const int k = type & 31;
    std::call_once(once[impl][k], [&] {
        ok[impl][k] = false;
        const ggml_type_traits_cpu* tc = ggml_get_type_traits_cpu((ggml_type) type);
        const ggml_type_traits_cpu* q8 = tc ? ggml_get_type_traits_cpu(tc->vec_dot_type) : nullptr;
        if (tc == nullptr || tc->vec_dot == nullptr || q8 == nullptr || q8->from_float == nullptr) return;
        const int n = 1024, rows = 7;
        const size_t rb = ggml_row_size((ggml_type) type, n), bb = ggml_type_size((ggml_type) type), ab = ggml_row_size(tc->vec_dot_type, n);
        uint64_t st = 0x9E3779B97F4A7C15ull + (uint64_t) type;
        auto next = [&st] { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; };
        std::vector<uint8_t> w(rb * rows);
        for (auto& b : w) b = (uint8_t) next();
        for (size_t o = 0; o < w.size(); o += bb) {
            const ggml_fp16_t d = ggml_fp32_to_fp16(0.002f + 0.001f * (float) (next() % 16));
            if (type == 29) {   // IQ1_M keeps its f16 in the top nibbles of the four scale words
                uint16_t sc[4];
                std::memcpy(sc, &w[o + 48], 8);
                for (int j = 0; j < 4; ++j) sc[j] = (uint16_t) ((sc[j] & 0x0fff) | ((d >> (4 * j)) & 0xf) << 12);
                std::memcpy(&w[o + 48], sc, 8);
            } else {
                std::memcpy(&w[o], &d, sizeof d);
            }
        }
        for (int nt : {1, 2, 3, 4, 5, 6, 8, 16, 33}) {
            std::vector<std::vector<uint8_t>> a((size_t) nt, std::vector<uint8_t>(ab));
            std::vector<const void*> ap((size_t) nt);
            std::vector<std::vector<float>> o0((size_t) nt, std::vector<float>(rows)), o1 = o0;
            std::vector<float*> p1((size_t) nt);
            for (int t = 0; t < nt; ++t) {
                std::vector<float> x((size_t) n);
                for (auto& v : x) v = ((float) (next() % 2001) - 1000.0f) * 1e-3f;
                q8->from_float(x.data(), a[(size_t) t].data(), n);
                ap[(size_t) t] = a[(size_t) t].data();
                p1[(size_t) t] = o1[(size_t) t].data();
                for (int r = 0; r < rows; ++r) tc->vec_dot(n, &o0[(size_t) t][(size_t) r], 0, w.data() + (size_t) r * rb, 0, ap[(size_t) t], 0, 1);
            }
            if (impl == 1) strata::kernels::cpu::iq512x_rows(type, w.data(), rb, n, ap.data(), nt, p1.data(), 0, rows);
            else strata::kernels::cpu::iq256x_rows(type, w.data(), rb, n, ap.data(), nt, p1.data(), 0, rows);
            for (int t = 0; t < nt; ++t)
                if (std::memcmp(o0[(size_t) t].data(), o1[(size_t) t].data(), rows * sizeof(float)) != 0) {
                    if (dbg() || std::getenv("DS4_GG_VERBOSE")) std::fprintf(stderr, "ds4: CPU lane type %d: AVX2 rows differ from ggml-cpu's dot at %d tokens, not used\n", type, nt);
                    return;
                }
        }
        ok[impl][k] = true;
    });
    return ok[impl][k];
}
// the AMD family (0x19 Zen 3/4, 0x1A Zen 5), 0 on any other vendor or if it cannot be read
static int amd_family() {
    static const int fam = [] {
#if defined(_MSC_VER)
        int r[4];
        __cpuid(r, 0);
        char v[13];
        std::memcpy(v, &r[1], 4); std::memcpy(v + 4, &r[3], 4); std::memcpy(v + 8, &r[2], 4);
        v[12] = 0;
        if (std::strcmp(v, "AuthenticAMD") != 0) return 0;
        __cpuid(r, 1);
        const unsigned eax = (unsigned) r[0];
#elif defined(__x86_64__)
        unsigned a, b, c, d;
        if (!__get_cpuid(0, &a, &b, &c, &d)) return 0;
        char v[13];
        std::memcpy(v, &b, 4); std::memcpy(v + 4, &d, 4); std::memcpy(v + 8, &c, 4);
        v[12] = 0;
        if (std::strcmp(v, "AuthenticAMD") != 0) return 0;
        if (!__get_cpuid(1, &a, &b, &c, &d)) return 0;
        const unsigned eax = a;
#else
        const unsigned eax = 0;   // (not an x86 host: no family)
#endif
        const unsigned base = (eax >> 8) & 0xF;
        return (int) (base == 0xF ? base + ((eax >> 20) & 0xFF) : base);
    }();
    return fam;
}
// unset: on where ggml-cpu was built with BMI2 (its IQ1_M dot takes PDEP; without it, the portable build's case, the dot branches on every
// bit) and the CPU is not AMD Zen 1/2 (PDEP in microcode there, the 1.8 GB/s above)
static bool iq1m_ggml() {
    static const bool on = [] {
        const char* v = std::getenv("DS4_IQ1M_GGML");
        if (v != nullptr) return std::atoi(v) != 0;
        return ggml_cpu_has_bmi2() != 0 && amd_family() != 0x17;
    }();
    return on;
}
// DS4_GG_IQ512: 1 takes the AVX-512 rows (bit-identical too) where the CPU has AVX-512 F/BW/VL/DQ/VNNI/VBMI, 0 never; unset: the rule
// below, from the measurements on Zen 4.
static int g_iq512 = -1;
static bool want_512(int type, int nt) {
    if (g_iq512 < 0) {
        const char* v = std::getenv("DS4_GG_IQ512");
        g_iq512 = !strata::kernels::cpu::cpu_avx512_ok() ? 0 : v == nullptr ? 2 : std::atoi(v) != 0 ? 1 : 0;
    }
    if (g_iq512 == 0 || !strata::kernels::cpu::iq512x_supported(type)) return false;
    if (g_iq512 == 1) return true;
    // by CPU (measured, ds4_gg_bench --expert; the rows are bit-identical to ggml's dot everywhere):
    //  Zen 5 (AMD family 0x1A, Strix Halo, 16 threads, GB/s of weights ggml -> AVX-512 rows): one token IQ2_XXS 35 -> 44, IQ2_XS 37 -> 48,
    //  IQ1_M 32 -> 36 (the sign masks by popcount, IQ1_M's indices by pdep: no table loads), IQ3_XXS 43 -> 45; 4 tokens x2.5-3.5; 16 tokens x4.4-4.8;
    //  Zen 4 (family 0x19, Ryzen 5 7600, 6 threads): one token IQ2_XXS 15.9 -> 19.7, IQ2_XS 20.6 -> 24.2, IQ1_M 16.7 -> 17.6-18.2, IQ3_XXS 22.4 -> 23.8
    //  (noise-level); 2 tokens x1.5-2.2; 4 tokens x2.4-3.3; 16 tokens x2.8-4.6;
    //  anything else with AVX-512 (Intel): not measured, so the AVX2 rows
    const int fam = amd_family();
    if (fam < 0x19) return false;
    if (type == 16 || type == 17) return true;
    if (type == 18) return nt >= 2;
    if (type == 29) return nt >= 2 || fam >= 0x1A;
    return false;
}
// 0: ggml-cpu's dot, 1: the AVX2 rows, 2: the AVX-512 rows
static int use_iq256(int type, int nt) {
    if (g_iq256 < 0) {
        const char* v = std::getenv("DS4_GG_IQ256");
        // (ggml-cpu's own answer: built with AVX2 + FMA + F16C, which is also what makes its dots the AVX2 ones these rows match)
        const bool avx2 = ggml_cpu_has_avx2() && ggml_cpu_has_fma() && ggml_cpu_has_f16c();
        g_iq256 = !avx2 ? 0 : v == nullptr ? 2 : std::atoi(v) != 0 ? 1 : 0;
    }
    if (g_iq256 == 0) return 0;
    if (want_512(type, nt) && own_ok(type, 1)) return 2;
    if (!strata::kernels::cpu::iq256x_supported(type)) return 0;
    if (g_iq256 == 2 && nt < min_tokens(type)) return 0;
    return own_ok(type, 0) ? 1 : 0;
}

// ---- lane-v2: a decoded word's IQ1_M rows (one token), several rows a pass - DS4_LANE_ROWS=0: the rows as before (ggml-cpu's dot or
// Strata's, by the rule above).  ggml-cpu's AVX2 dot (ggml_vec_dot_iq1_m_q8_K) to the bit: per 256-value block the same 8 int32 lanes
// of the grid sum and of the delta sum (lane k: values 4k .. 4k+3 of every 32-value chunk, times its 3-bit scale 2 s + 1), each turned
// into floats and added as ggml does - fma(y.d x d(block), lanes, acc), the blocks in order - then hsum_float_8 of each and
// h1 + 0.125 h2 (0.125 h2 is exact: the same with or without a contraction).  What differs is only how the integers are made:
//  - the grid entries come by broadcast loads and dword blends (ggml: scalar loads and inserts on the shuffle port);
//  - the grid sum's madd + add, and the delta sum's, are one AVX-VNNI vpdpwssd each (the same int32 sums: no lane can overflow);
//  - the delta sum needs no per-row sign of the activation: the activation's pair sums maddubs(1, q8) are made once a call, and a row
//    applies its group signs to its scales instead (delta x (a + b) x s = (a + b) x (delta s), exact);
//  - R rows a pass (DS4_LANE_V2_R, 1 / 2 / 4, default 2): their decodes interleave.
// Checked against ggml-cpu's own dot once per process on random blocks (lv2_ok); a build without AVX2 / FMA / F16C / BMI2 / AVX-VNNI
// in this file's flags (the portable build) has no such rows.
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && defined(__BMI2__) && defined(__AVXVNNI__)
#define DS4_LANE_V2_IQ1M 1
}  // namespace strata::ds4::gguf
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include <immintrin.h>
#include "ds4_rows26.hpp"   // (lane-v26: namespace r26, at file scope)
#include "ds4_kern2.hpp"    // (lever 3b, DS4_LANE_KERN2: namespace k2, at file scope)
namespace strata::ds4::gguf {
namespace {
inline uint64_t lv2_u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
inline uint32_t lv2_u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t lv2_u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline __m256i lv2_bq(const uint64_t* t, unsigned i) { return _mm256_castpd_si256(_mm256_broadcast_sd((const double*) (t + i))); }
// qword k = t[field k of packed] (4 x 16-bit indices) - _mm256_set_epi64x(t[i3], t[i2], t[i1], t[i0]) without the shuffle port
inline __m256i lv2_tab4(const uint64_t* t, uint64_t packed) {
    const unsigned a = (unsigned) (packed & 0xffff), b = (unsigned) ((packed >> 16) & 0xffff), c = (unsigned) ((packed >> 32) & 0xffff),
                   d = (unsigned) (packed >> 48);
    return _mm256_blend_epi32(_mm256_blend_epi32(lv2_bq(t, a), lv2_bq(t, b), 0x0C), _mm256_blend_epi32(lv2_bq(t, c), lv2_bq(t, d), 0xC0),
                              0xF0);
}
inline float lv2_hsum8(__m256 x) {   // ggml's hsum_float_8, the same additions in the same order
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}
// the activation's pair sums maddubs(1, q8): 16 int16 a 32-value chunk, 8 chunks a block
inline void lv2_pairs(const block_q8_K* y, int nb, int16_t* P) {
    const __m256i one = _mm256_set1_epi8(1);
    for (int i = 0; i < nb; ++i)
        for (int c = 0; c < 8; ++c)
            _mm256_storeu_si256((__m256i*) (P + ((size_t) i * 8 + c) * 16),
                                _mm256_maddubs_epi16(one, _mm256_loadu_si256((const __m256i*) (y[i].qs + 32 * c))));
}
template <int R>
inline void lv2_iq1m_pass(const uint8_t* w, size_t rb, int nb, const block_q8_K* y, const int16_t* P, float* out) {
    const __m256i mask7 = _mm256_set1_epi16(7), mone16 = _mm256_set1_epi16(1), two8 = _mm256_set1_epi8(2);
    const __m256i sshift = _mm256_set_epi64x(9, 3, 6, 0);
    // the delta bit of int16 lane j's group (j / 4) in a chunk's 16 qh bits: bits 3, 7, 11, 15
    const __m256i dbit = _mm256_setr_epi16(8, 8, 8, 8, 0x80, 0x80, 0x80, 0x80, 0x800, 0x800, 0x800, 0x800, (short) 0x8000, (short) 0x8000,
                                           (short) 0x8000, (short) 0x8000);
    __m256 acc1[R], acc2[R];
    for (int r = 0; r < R; ++r) acc1[r] = acc2[r] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t* q8 = y[i].qs;
        const int16_t* Pi = P + (size_t) i * 128;
        const float yd = y[i].d;
        for (int r = 0; r < R; ++r) {
            const uint8_t* blk = w + (size_t) r * rb + (size_t) i * sizeof(block_iq1_m);
            const uint8_t* qs = blk;
            const uint8_t* qh = blk + QK_K / 8;
            const uint8_t* scb = blk + QK_K / 8 + QK_K / 16;
            const uint16_t s0 = lv2_u16(scb), s1 = lv2_u16(scb + 2), s2 = lv2_u16(scb + 4), s3 = lv2_u16(scb + 6);
            const uint16_t f16 = (uint16_t) ((s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000));
            __m256i scales = _mm256_srlv_epi64(_mm256_set1_epi64x((long long) lv2_u64(scb)), sshift);
            scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask7), 1), mone16);
            __m256i ix1 = _mm256_set1_epi16(0x0100);
            __m256i ix2 = _mm256_add_epi8(ix1, _mm256_set1_epi8(8));
            __m256i sum1 = _mm256_setzero_si256(), sum2 = _mm256_setzero_si256();
            for (int ib = 0; ib < QK_K / 32; ib += 2) {
                const uint64_t p1 = _pdep_u64(lv2_u32(qs), 0x00ff00ff00ff00ffULL) | _pdep_u64(lv2_u16(qh) & 0x7777u, 0x0f000f000f000f00ULL);
                const uint64_t p2 = _pdep_u64(lv2_u32(qs + 4), 0x00ff00ff00ff00ffULL) | _pdep_u64(lv2_u16(qh + 2) & 0x7777u, 0x0f000f000f000f00ULL);
                const __m256i g1 = lv2_tab4(iq1s_grid, p1), g2 = lv2_tab4(iq1s_grid, p2);
                const __m256i q8a = _mm256_loadu_si256((const __m256i*) (q8 + 32 * ib));
                const __m256i q8b = _mm256_loadu_si256((const __m256i*) (q8 + 32 * ib + 32));
                const __m256i d1 = _mm256_maddubs_epi16(_mm256_sign_epi8(g1, g1), _mm256_sign_epi8(q8a, g1));   // (ggml's mul_add_epi8)
                const __m256i d2 = _mm256_maddubs_epi16(_mm256_sign_epi8(g2, g2), _mm256_sign_epi8(q8b, g2));
                const __m256i sc1 = _mm256_shuffle_epi8(scales, ix1), sc2 = _mm256_shuffle_epi8(scales, ix2);
                ix1 = _mm256_add_epi8(ix1, two8);
                ix2 = _mm256_add_epi8(ix2, two8);
                sum1 = _mm256_dpwssd_avx_epi32(sum1, d1, sc1);
                sum1 = _mm256_dpwssd_avx_epi32(sum1, d2, sc2);
                const __m256i n1 = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16((short) lv2_u16(qh)), dbit), dbit);
                const __m256i n2 = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16((short) lv2_u16(qh + 2)), dbit), dbit);
                const __m256i ss1 = _mm256_sign_epi16(sc1, _mm256_or_si256(n1, mone16));
                const __m256i ss2 = _mm256_sign_epi16(sc2, _mm256_or_si256(n2, mone16));
                sum2 = _mm256_dpwssd_avx_epi32(sum2, _mm256_loadu_si256((const __m256i*) (Pi + (size_t) ib * 16)), ss1);
                sum2 = _mm256_dpwssd_avx_epi32(sum2, _mm256_loadu_si256((const __m256i*) (Pi + (size_t) ib * 16 + 16)), ss2);
                qs += 8;
                qh += 4;
            }
            const __m256 d = _mm256_set1_ps(yd * _cvtsh_ss(f16));
            acc1[r] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sum1), acc1[r]);
            acc2[r] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sum2), acc2[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = lv2_hsum8(acc1[r]) + 0.125f * lv2_hsum8(acc2[r]);
}
// rows [r0, r1) of an IQ1_M matrix (rb bytes a row, n values) against one Q8_K activation, into out[r]
void lv2_iq1m_rows(const uint8_t* w, size_t rb, int n, const void* act, float* out, int r0, int r1, int R) {
    const int nb = n / QK_K;
    static thread_local std::vector<int16_t> P;
    P.resize((size_t) nb * 128);
    const block_q8_K* y = (const block_q8_K*) act;
    lv2_pairs(y, nb, P.data());
    int r = r0;
    if (R >= 4)
        for (; r + 4 <= r1; r += 4) lv2_iq1m_pass<4>(w + (size_t) r * rb, rb, nb, y, P.data(), out + r);
    if (R >= 2)
        for (; r + 2 <= r1; r += 2) lv2_iq1m_pass<2>(w + (size_t) r * rb, rb, nb, y, P.data(), out + r);
    for (; r < r1; ++r) lv2_iq1m_pass<1>(w + (size_t) r * rb, rb, nb, y, P.data(), out + r);
}
}  // namespace
#endif
static int g_v2 = -1;        // lane-v2 rows: -1 from DS4_LANE_ROWS (default on), 0 off, 1 on
static int g_v2_rows = 0;    // rows a pass (0: DS4_LANE_V2_R, default 2)
void gg_cpu_set_v2(int mode) { g_v2 = mode; }
void gg_cpu_set_v2_rows(int r) { g_v2_rows = r; }
static int v2_rows() {
    static const int env = [] { const char* v = std::getenv("DS4_LANE_V2_R"); const int r = v ? std::atoi(v) : 2; return r >= 4 ? 4 : r >= 2 ? 2 : 1; }();
    return g_v2_rows > 0 ? g_v2_rows : env;
}
// the lane-v2 rows of IQ1_M against ggml-cpu's dot on random blocks, bit for bit, once (rows 0..36 cover passes of 4, 2 and 1)
static bool lv2_ok() {
#if defined(DS4_LANE_V2_IQ1M)
    static std::once_flag once;
    static bool ok = false;
    std::call_once(once, [] {
        const ggml_type_traits_cpu* tc = ggml_get_type_traits_cpu(GGML_TYPE_IQ1_M);
        const ggml_type_traits_cpu* q8 = tc ? ggml_get_type_traits_cpu(tc->vec_dot_type) : nullptr;
        if (tc == nullptr || tc->vec_dot == nullptr || q8 == nullptr || q8->from_float == nullptr || tc->vec_dot_type != GGML_TYPE_Q8_K) return;
        bool good = true;
        for (int n : {1024, 2304}) {
            const int rows = 37;
            const size_t rb = ggml_row_size(GGML_TYPE_IQ1_M, n), ab = ggml_row_size(GGML_TYPE_Q8_K, n);
            uint64_t st = 0x9E3779B97F4A7C15ull + (uint64_t) n;
            auto next = [&st] { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; };
            std::vector<uint8_t> w(rb * rows), a(ab);
            for (auto& b : w) b = (uint8_t) next();
            for (size_t o = 0; o < w.size(); o += sizeof(block_iq1_m)) {   // (the block's f16 in the scale words' top nibbles)
                const ggml_fp16_t d = ggml_fp32_to_fp16(0.002f + 0.001f * (float) (next() % 16));
                uint16_t sc[4];
                std::memcpy(sc, &w[o + 48], 8);
                for (int k = 0; k < 4; ++k) sc[k] = (uint16_t) ((sc[k] & 0x0fff) | ((d >> (4 * k)) & 0xf) << 12);
                std::memcpy(&w[o + 48], sc, 8);
            }
            std::vector<float> x((size_t) n), ref((size_t) rows), got((size_t) rows);
            for (int rep = 0; rep < 3 && good; ++rep) {
                for (auto& v : x) v = ((float) (next() % 2001) - 1000.0f) * 1e-3f;
                q8->from_float(x.data(), a.data(), n);
                for (int r = 0; r < rows; ++r) tc->vec_dot(n, &ref[(size_t) r], 0, w.data() + (size_t) r * rb, 0, a.data(), 0, 1);
                for (int R : {1, 2, 4}) {
                    lv2_iq1m_rows(w.data(), rb, n, a.data(), got.data(), 0, rows, R);
                    good = good && std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0;
                }
            }
        }
        ok = good;
        std::fprintf(stderr, "ds4: CPU lane: lane-v2 IQ1_M rows (AVX-VNNI, %d rows a pass) %s\n", v2_rows(),
                     ok ? "checked against ggml-cpu's dot: the same bits" : "DIFFER from ggml-cpu's dot: not used");
    });
    return ok;
#else
    return false;
#endif
}
static bool v2_take(int type, int nt) {
    if (nt != 1 || type != 29) return false;
    if (g_v2 < 0) {
        const char* v = std::getenv("DS4_LANE_ROWS");   // (lane-v8: off by default - slower than ggml-cpu's dot on the E-cores)
        g_v2 = v != nullptr && std::atoi(v) != 0 ? 1 : 0;
    }
    return g_v2 == 1 && lv2_ok();
}
// (bench-cpulane) 1: a one-token call of `type` takes the lane-v2 rows now
int gg_cpu_v2_state(int type) { return v2_take(type, 1) ? 1 : 0; }

// ---- lane-v3: a decoded word's IQ2_XXS (16) and IQ2_XS (17) rows (one token), several rows a pass - DS4_LANE_IQ2=0: the rows as before.
// ggml-cpu's AVX2 dots (ggml_vec_dot_iq2_xxs_q8_K / _iq2_xs_q8_K) to the bit: per 256-value block the same 8 int32 lanes (lane k: values
// 4k .. 4k+3 of every 32-value chunk, times the chunk's - IQ2_XS: the 16-value half's - scale 2 s + 1, the chunks summed), turned into
// floats as ggml does - fma(d(block) x y.d, lanes, acc), the blocks in order - then 0.125 x hsum_float_8 (a power of two: exact).
// The integers come another way:
//  - grid entries and sign patterns (ggml's keven_signs: the 7-bit index and its parity) by broadcast loads and dword blends;
//  - the madd + add of each chunk is one AVX-VNNI vpdpwssd (the same int32 sums: no lane can overflow);
//  - DS4_LANE_IQ2_CT=1 (IQ2_XXS only): one 256 KB table of the grid entries with their signs applied (one lookup instead of two), the
//    activation as q8 + 128 made once a call, and maddubs(q8 + 128, w) - maddubs(128, w) = the pairs ggml's maddubs(|w|, sign(q8)) makes;
//  - R rows a pass (DS4_LANE_V2_R, as the IQ1_M rows).
// Checked against ggml-cpu's own dots once per process and type on random blocks (lv3_ok).
#if defined(DS4_LANE_V2_IQ1M)
#define DS4_LANE_V3_IQ2 1
namespace {
alignas(64) uint64_t lv3_ks[128];          // sign pattern i (7 bits + parity) as 8 bytes of +1 / -1
alignas(64) uint64_t lv3_ct[256 * 128];    // IQ2_XXS grid entry g with sign pattern i applied, at g << 7 | i
void lv3_tables() {
    for (int i = 0; i < 128; ++i) {
        int par = 0;
        for (int b = 0; b < 7; ++b) par ^= (i >> b) & 1;
        const int sgn = i | (par << 7);
        uint64_t v = 0;
        for (int j = 0; j < 8; ++j) v |= (uint64_t) (((sgn >> j) & 1) ? 0xFFu : 0x01u) << (8 * j);
        lv3_ks[i] = v;
    }
    for (int g = 0; g < 256; ++g)
        for (int i = 0; i < 128; ++i) {
            uint64_t v = 0;
            for (int j = 0; j < 8; ++j) {
                const int gb = (int) ((iq2xxs_grid[g] >> (8 * j)) & 255u);
                const int sb = ((lv3_ks[i] >> (8 * j)) & 255u) == 0xFFu ? -gb : gb;
                v |= (uint64_t) (uint8_t) (int8_t) sb << (8 * j);
            }
            lv3_ct[(size_t) g << 7 | (size_t) i] = v;
        }
}
inline __m256i lv3_tab4(const uint64_t* t, unsigned a, unsigned b, unsigned c, unsigned d) {
    return _mm256_blend_epi32(_mm256_blend_epi32(lv2_bq(t, a), lv2_bq(t, b), 0x0C), _mm256_blend_epi32(lv2_bq(t, c), lv2_bq(t, d), 0xC0),
                              0xF0);
}
template <int TY, int R, bool CT>
inline void lv3_pass(const uint8_t* w, size_t rb, int nb, const block_q8_K* y, const uint8_t* U, float* out) {
    constexpr size_t BB = TY == 16 ? sizeof(block_iq2_xxs) : sizeof(block_iq2_xs);
    const __m256i k80 = _mm256_set1_epi8((char) 0x80);
    const __m128i m4 = _mm_set1_epi8(0xf), m1 = _mm_set1_epi8(1);
    // (IQ2_XS) chunk c's scale bytes 2c, 2c + 1 to the 8 + 8 bytes of its two halves: ggml's get_scale_shuffle(c)
    const __m128i shuf0 = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1), two = _mm_set1_epi8(2);
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const int8_t* q8 = y[i].qs;
        const float yd = y[i].d;
        for (int r = 0; r < R; ++r) {
            const uint8_t* blk = w + (size_t) r * rb + (size_t) i * BB;
            __m256i sum = _mm256_setzero_si256();
            if constexpr (TY == 16) {
                for (int c = 0; c < QK_K / 32; ++c) {
                    const uint8_t* q = blk + 2 + 8 * c;
                    const uint32_t a = lv2_u32(q), b = lv2_u32(q + 4);
                    const __m256i sc = _mm256_set1_epi16((short) (2 * (b >> 28) + 1));
                    __m256i dd;
                    if constexpr (CT) {
                        const __m256i g = lv3_tab4(lv3_ct, (a & 255u) << 7 | (b & 127u), ((a >> 8) & 255u) << 7 | ((b >> 7) & 127u),
                                                   ((a >> 16) & 255u) << 7 | ((b >> 14) & 127u), (a >> 24) << 7 | ((b >> 21) & 127u));
                        const __m256i u = _mm256_loadu_si256((const __m256i*) (U + (size_t) i * QK_K + 32 * c));
                        dd = _mm256_sub_epi16(_mm256_maddubs_epi16(u, g), _mm256_maddubs_epi16(k80, g));
                    } else {
                        const __m256i g = lv3_tab4(iq2xxs_grid, a & 255u, (a >> 8) & 255u, (a >> 16) & 255u, a >> 24);
                        const __m256i sg = lv3_tab4(lv3_ks, b & 127u, (b >> 7) & 127u, (b >> 14) & 127u, (b >> 21) & 127u);
                        dd = _mm256_maddubs_epi16(g, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 + 32 * c)), sg));
                    }
                    sum = _mm256_dpwssd_avx_epi32(sum, dd, sc);
                }
            } else {
                __m128i st = _mm_set1_epi64x((long long) lv2_u64(blk + 2 + QK_K / 4));   // (scales[8], after d and qs)
                st = _mm_unpacklo_epi8(_mm_and_si128(st, m4), _mm_and_si128(_mm_srli_epi16(st, 4), m4));
                const __m128i scales = _mm_add_epi8(_mm_slli_epi16(st, 1), m1);
                __m128i shuf = shuf0;
                for (int c = 0; c < QK_K / 32; ++c) {
                    const uint8_t* q = blk + 2 + 8 * c;
                    const unsigned v0 = lv2_u16(q), v1 = lv2_u16(q + 2), v2 = lv2_u16(q + 4), v3 = lv2_u16(q + 6);
                    const __m256i g = lv3_tab4(iq2xs_grid, v0 & 511u, v1 & 511u, v2 & 511u, v3 & 511u);
                    const __m256i sg = lv3_tab4(lv3_ks, v0 >> 9, v1 >> 9, v2 >> 9, v3 >> 9);
                    const __m256i dd = _mm256_maddubs_epi16(g, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 + 32 * c)), sg));
                    const __m256i sc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, shuf));
                    shuf = _mm_add_epi8(shuf, two);
                    sum = _mm256_dpwssd_avx_epi32(sum, dd, sc);
                }
            }
            const float d = _cvtsh_ss(lv2_u16(blk)) * yd;
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum), acc[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = 0.125f * lv2_hsum8(acc[r]);
}
template <int TY, bool CT>
void lv3_rows_t(const uint8_t* w, size_t rb, int nb, const block_q8_K* y, const uint8_t* U, float* out, int r0, int r1, int R) {
    int r = r0;
    if (R >= 4)
        for (; r + 4 <= r1; r += 4) lv3_pass<TY, 4, CT>(w + (size_t) r * rb, rb, nb, y, U, out + r);
    if (R >= 2)
        for (; r + 2 <= r1; r += 2) lv3_pass<TY, 2, CT>(w + (size_t) r * rb, rb, nb, y, U, out + r);
    for (; r < r1; ++r) lv3_pass<TY, 1, CT>(w + (size_t) r * rb, rb, nb, y, U, out + r);
}
// rows [r0, r1) of an IQ2_XXS / IQ2_XS matrix against one Q8_K activation, into out[r]
void lv3_iq2_rows(int type, const uint8_t* w, size_t rb, int n, const void* act, float* out, int r0, int r1, int R, bool ct) {
    const int nb = n / QK_K;
    const block_q8_K* y = (const block_q8_K*) act;
    if (type == 16 && ct) {
        static thread_local std::vector<uint8_t> U;   // (q8 + 128, the u8 operand)
        U.resize((size_t) nb * QK_K);
        const __m256i k80 = _mm256_set1_epi8((char) 0x80);
        for (int i = 0; i < nb; ++i)
            for (int c = 0; c < QK_K / 32; ++c)
                _mm256_storeu_si256((__m256i*) (U.data() + (size_t) i * QK_K + 32 * c),
                                    _mm256_xor_si256(_mm256_loadu_si256((const __m256i*) (y[i].qs + 32 * c)), k80));
        return lv3_rows_t<16, true>(w, rb, nb, y, U.data(), out, r0, r1, R);
    }
    if (type == 16) return lv3_rows_t<16, false>(w, rb, nb, y, nullptr, out, r0, r1, R);
    lv3_rows_t<17, false>(w, rb, nb, y, nullptr, out, r0, r1, R);
}
}  // namespace
#endif
static int g_v3 = -1;      // lane-v3 IQ2 rows: -1 from DS4_LANE_IQ2 (default on), 0 off, 1 on
static int g_v3_ct = -1;   // IQ2_XXS by the signed-grid table: -1 from DS4_LANE_IQ2_CT (default off), 0 off, 1 on
void gg_cpu_set_v3(int mode) { g_v3 = mode; }
void gg_cpu_set_v3_ct(int mode) { g_v3_ct = mode; }
static bool v3_ct() {
    if (g_v3_ct < 0) {
        const char* v = std::getenv("DS4_LANE_IQ2_CT");
        g_v3_ct = v != nullptr && std::atoi(v) != 0 ? 1 : 0;
    }
    return g_v3_ct == 1;
}
// the lane-v3 rows of a type against ggml-cpu's dot on random blocks, bit for bit, once per type (rows 0..36: passes of 4, 2 and 1;
// IQ2_XXS both ways)
static bool lv3_ok(int type) {
#if defined(DS4_LANE_V3_IQ2)
    static std::once_flag tables, once[2];
    static bool ok[2] = {false, false};
    const int k = type == 16 ? 0 : 1;
    std::call_once(tables, lv3_tables);
    std::call_once(once[k], [&] {
        const ggml_type_traits_cpu* tc = ggml_get_type_traits_cpu((ggml_type) type);
        const ggml_type_traits_cpu* q8 = tc ? ggml_get_type_traits_cpu(tc->vec_dot_type) : nullptr;
        if (tc == nullptr || tc->vec_dot == nullptr || q8 == nullptr || q8->from_float == nullptr || tc->vec_dot_type != GGML_TYPE_Q8_K) return;
        bool good = true;
        for (int n : {1024, 2304}) {
            const int rows = 37;
            const size_t rb = ggml_row_size((ggml_type) type, n), ab = ggml_row_size(GGML_TYPE_Q8_K, n), bb = ggml_type_size((ggml_type) type);
            uint64_t st = 0x9E3779B97F4A7C15ull + (uint64_t) n * 31 + (uint64_t) type;
            auto next = [&st] { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; };
            std::vector<uint8_t> w(rb * rows), a(ab);
            for (auto& b : w) b = (uint8_t) next();
            for (size_t o = 0; o < w.size(); o += bb) {   // (the block's f16 d first: a small normal value)
                const ggml_fp16_t d = ggml_fp32_to_fp16(0.002f + 0.001f * (float) (next() % 16));
                std::memcpy(&w[o], &d, sizeof d);
            }
            std::vector<float> x((size_t) n), ref((size_t) rows), got((size_t) rows);
            for (int rep = 0; rep < 3 && good; ++rep) {
                for (auto& v : x) v = ((float) (next() % 2001) - 1000.0f) * 1e-3f;
                q8->from_float(x.data(), a.data(), n);
                for (int r = 0; r < rows; ++r) tc->vec_dot(n, &ref[(size_t) r], 0, w.data() + (size_t) r * rb, 0, a.data(), 0, 1);
                for (int R : {1, 2, 4})
                    for (bool ct : {false, true}) {
                        if (ct && type != 16) continue;
                        lv3_iq2_rows(type, w.data(), rb, n, a.data(), got.data(), 0, rows, R, ct);
                        good = good && std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0;
                    }
            }
        }
        ok[k] = good;
        std::fprintf(stderr, "ds4: CPU lane: lane-v3 %s rows (AVX-VNNI, %d rows a pass%s) %s\n", type == 16 ? "IQ2_XXS" : "IQ2_XS", v2_rows(),
                     type == 16 ? (v3_ct() ? ", signed-grid table" : ", grid + sign tables") : "",
                     ok[k] ? "checked against ggml-cpu's dot: the same bits" : "DIFFER from ggml-cpu's dot: not used");
    });
    return ok[k];
#else
    (void) type;
    return false;
#endif
}
static bool v3_take(int type, int nt) {
    if (nt != 1 || (type != 16 && type != 17)) return false;
    if (g_v3 < 0) {
        const char* v = std::getenv("DS4_LANE_IQ2");   // (lane-v8: off by default - Strata's own rows are faster)
        g_v3 = v != nullptr && std::atoi(v) != 0 ? 1 : 0;
    }
    return g_v3 == 1 && lv3_ok(type);
}
// (bench-cpulane) 1: a one-token call of `type` takes the lane-v3 rows now
int gg_cpu_v3_state(int type) { return v3_take(type, 1) ? 1 : 0; }

// ---- lane-v26 (DS4_ROWS26=1): a decoded word's IQ1_M and IQ2_XS rows (one token) by ds4_rows26.hpp, the variant by the kind of core
// the thread runs on (CPUID leaf 0x1A, read once a thread - the lane's threads are pinned):
//  - IQ1_M: KG on P-cores (gathered decode), K on E-cores - the delta folded into the weights (ik_llama.cpp's approach, MIT): the same
//    integers as ggml's dot, not its float order (one accumulator instead of two), measured at most 1.3e-7 of the largest value apart;
//  - IQ2_XS: G on P-cores, R1 on E-cores - ggml's bits;
//  - IQ2_XXS and the other types: the rows as before.
// bench-cpulane k26-3, the lane's 14 threads on Coder-set rows: IQ1_M x1.19-1.20, IQ2_XS x1.17.  Checked once a type against ggml-cpu's
// dot on random blocks (r26_ok): the exact variants bit for bit, K / KG within 1e-5 of the largest value; a failed check leaves the type
// on the rows as before (stderr says so).  DS4_ROWS26 unset or 0: nothing here runs - the rows and the bits as before.
#if defined(R26_ROWS) && R26_ROWS
static int r26_on() {
    static const int on = [] {
        const char* v = std::getenv("DS4_ROWS26");
        return v != nullptr && std::atoi(v) != 0 ? 1 : 0;
    }();
    return on;
}
static bool r26_p_core() {   // (CPUID 0x1A EAX[31:24]: 0x20 an Atom - E - core; anything else, or no such leaf: a P-core)
    static thread_local int p = -1;
    if (p < 0) {
        unsigned a = 0, b = 0, c = 0, d = 0;
        p = (__get_cpuid_count(0x1a, 0, &a, &b, &c, &d) && (a >> 24) == 0x20) ? 0 : 1;
    }
    return p == 1;
}
static int r27_on() {   // lane-v27 (DS4_ROWS27=1): IQ2_XS GS on P-cores (one gather a chunk, ggml's bits) - and the store's S4 (ds4_model.cu)
    static const int on = [] {
        const char* v = std::getenv("DS4_ROWS27");
        return v != nullptr && std::atoi(v) != 0 ? 1 : 0;
    }();
    return on;
}
static int r26_variant(int type, bool pcore) {   // (ds4_rows26.hpp's numbers: 1 R1, 3 G, 4 K, 5 KG, 9 GS; 0 the rows as before)
    if (type == 29) return pcore ? 5 : 4;
    if (type == 17) return pcore ? (r27_on() ? 9 : 3) : 1;
    return 0;
}
static bool r26_ok(int type) {
    static std::once_flag once[32];
    static bool ok[32];
    const int k = type & 31;
    std::call_once(once[k], [&] {
        ok[k] = false;
        const ggml_type_traits_cpu* tc = ggml_get_type_traits_cpu((ggml_type) type);
        const ggml_type_traits_cpu* q8 = tc ? ggml_get_type_traits_cpu(tc->vec_dot_type) : nullptr;
        if (tc == nullptr || tc->vec_dot == nullptr || q8 == nullptr || q8->from_float == nullptr || tc->vec_dot_type != GGML_TYPE_Q8_K) return;
        bool good = true;
        double worst = 0;
        for (int n : {2304, 5120}) {
            const int rows = 37;
            const size_t rb = ggml_row_size((ggml_type) type, n), bb = ggml_type_size((ggml_type) type), ab = ggml_row_size(GGML_TYPE_Q8_K, n);
            uint64_t st = 0x9E3779B97F4A7C15ull + (uint64_t) n + 977u * (uint64_t) type;
            auto next = [&st] { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; };
            std::vector<uint8_t> w(rb * rows), a(ab);
            for (auto& x : w) x = (uint8_t) next();
            for (size_t o = 0; o < w.size(); o += bb) {
                const ggml_fp16_t d = ggml_fp32_to_fp16(0.002f + 0.001f * (float) (next() % 16));
                if (type == 29) {   // (IQ1_M keeps its f16 in the top nibbles of the four scale words)
                    uint16_t sc[4];
                    std::memcpy(sc, &w[o + 48], 8);
                    for (int j = 0; j < 4; ++j) sc[j] = (uint16_t) ((sc[j] & 0x0fff) | ((d >> (4 * j)) & 0xf) << 12);
                    std::memcpy(&w[o + 48], sc, 8);
                } else {
                    std::memcpy(&w[o], &d, sizeof d);
                }
            }
            std::vector<float> x((size_t) n), ref((size_t) rows), got((size_t) rows);
            for (int rep = 0; rep < 3 && good; ++rep) {
                for (auto& v : x) v = ((float) (next() % 2001) - 1000.0f) * 1e-3f;
                q8->from_float(x.data(), a.data(), n);
                double big = 1e-30;
                for (int r = 0; r < rows; ++r) {
                    tc->vec_dot(n, &ref[(size_t) r], 0, w.data() + (size_t) r * rb, 0, a.data(), 0, 1);
                    big = std::max(big, (double) std::fabs(ref[(size_t) r]));
                }
                for (bool pc : {true, false}) {
                    const int v = r26_variant(type, pc);
                    r26::rows(type, w.data(), rb, n, a.data(), got.data(), 0, rows, v);
                    if (r26::exact(v)) {
                        good = good && std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0;
                    } else {
                        for (int r = 0; r < rows; ++r) worst = std::max(worst, std::fabs((double) got[(size_t) r] - ref[(size_t) r]) / big);
                        good = good && worst <= 1e-5;
                    }
                }
            }
        }
        ok[k] = good;
        std::fprintf(stderr, "ds4: CPU lane: lane-v26 rows (DS4_ROWS26) of type %d %s (K / KG: largest difference %.2g of the largest value)\n",
                     type, good ? "checked against ggml-cpu's dot" : "DIFFER from ggml-cpu's dot: not used", worst);
    });
    return ok[k];
}
// ---- lane-v27 (DS4_ROWS27=1, ds4_model.cu): the RAM store holds its IQ2_XXS matrices in the S4 layout (ds4_rows26.hpp) - a row pointer
// in [g_s4_lo, g_s4_hi) (the store's arena, set by the model) is S4, any other the original.  One token: r26's S4 rows, four rows a pass
// (ggml's bits); several (a prompt's chunk): the rows back to the original layout in a buffer, then the rows as before.
static std::atomic<uintptr_t> g_s4_lo{0}, g_s4_hi{0};     // the dispatch's range (DS4_S4_SEED=L1: left empty, the test of the check)
static std::atomic<uintptr_t> g_s4c_lo{0}, g_s4c_hi{0};   // DS4_S4_CHECK's range: the store's arena
static std::atomic<long> g_s4_lck[2];                     // DS4_S4_CHECK's L1x: ok, bad
static inline bool in_rng(const void* p, const std::atomic<uintptr_t>& lo, const std::atomic<uintptr_t>& hi) {
    const uintptr_t u = (uintptr_t) p;
    return u >= lo.load(std::memory_order_relaxed) && u < hi.load(std::memory_order_relaxed);
}
static bool r26_take(int type, int nt, int& v) {
    if (nt != 1 || r26_on() == 0) return false;
    v = r26_variant(type, r26_p_core());
    return v != 0 && r26_ok(type);
}
// ---- lever 3b (DS4_LANE_KERN2=1, ds4_kern2.hpp): the one-token rows above by kernels with fewer instructions a block and the same bits.
// The thread's r26 variant (its core's) names its twin: IQ1_M KG -> KG2 (P-cores), K -> K2X (E-cores); IQ2_XS GS -> GS2 (P), R1 -> R1X (E);
// IQ2_XS G (DS4_ROWS27 unset) keeps its rows.  lane-v27's S4 rows (s4_dots, one token): S4A on P-cores, S4X on E-cores.  Each type's
// twins are checked once, at its first use, against the current rows on random rows, bit for bit (k2_ok); a difference leaves the type on
// the current rows and stderr says so.  DS4_LANE_KERN2 unset or 0: nothing here runs - the rows and the bits as before.
// DS4_LANE_KERN2_SEED=1 (the check's own test): the twins are given a weight byte flipped, so every type must report DIFFER and stay on
// the current rows.
// DS4_LANE_KERN2=2 (lanev47b): the same as 1 except IQ1_M's P-core twin, KGD (the group's delta bit in the gather index, the 32 KB table
// g8d) instead of KG2 - the lane bench's choice (k2bench-v47-gate-20261122-050903, 14 threads: KG2/K2X x0.953 cold on gate/up, KGD/K2X
// x1.045; down x1.07 / x1.15).  The check, its lines and the seed as mode 1's, with KGD in KG2's place; one start line names the mode.
// Any other non-zero value is mode 1, as before.
static int k2_on() {
    static const int on = [] {
        const char* v = std::getenv("DS4_LANE_KERN2");
        const int m = v != nullptr ? std::atoi(v) : 0;
        const int mode = m == 0 ? 0 : m == 2 ? 2 : 1;
        if (mode == 2)
            std::fprintf(stderr, "ds4: CPU lane: lane-v47 kernels (DS4_LANE_KERN2=2): IQ1_M's P-core twin is KGD (the group's delta in the gather "
                                 "index, a 32 KB table) instead of KG2; every other twin as DS4_LANE_KERN2=1\n");
        return mode;
    }();
    return on;
}
static int k2_twin(int type, int v) {   // (r26 variant v's twin; 0: none)
    if (type == 29) return v == 5 ? (k2_on() == 2 ? k2::KGD : k2::KG2) : v == 4 ? k2::K2X : 0;
    if (type == 17) return v == 9 ? k2::GS2 : v == 1 ? k2::R1X : 0;
    return 0;
}
static bool k2_ok(int type) {
    const int k = type == 29 ? 0 : type == 17 ? 1 : type == 16 ? 2 : -1;
    if (k < 0) return false;
    static std::once_flag once[3];
    static bool ok[3] = {false, false, false};
    std::call_once(once[k], [&] {
        const ggml_type_traits_cpu* q8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
        if (q8 == nullptr || q8->from_float == nullptr) return;
        const char* sv = std::getenv("DS4_LANE_KERN2_SEED");
        const bool seed = sv != nullptr && std::atoi(sv) != 0;
        const int twins[3][2] = {{k2_on() == 2 ? k2::KGD : k2::KG2, k2::K2X}, {k2::GS2, k2::R1X}, {k2::S4A, k2::S4X}};   // (mode 2: KGD)
        bool good = true;
        long nd = 0;
        for (int n : {2304, 5120}) {
            const int rows = 36;   // (whole S4 groups)
            const size_t rb = ggml_row_size((ggml_type) type, n), bb = ggml_type_size((ggml_type) type), ab = ggml_row_size(GGML_TYPE_Q8_K, n);
            uint64_t st = 0x9E3779B97F4A7C15ull + (uint64_t) n * 131 + (uint64_t) type;
            auto next = [&st] { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; };
            std::vector<uint8_t> w(rb * rows), a(ab);
            for (auto& x : w) x = (uint8_t) next();
            for (size_t o = 0; o < w.size(); o += bb) {   // (each block's f16 a small normal value - IQ1_M keeps it in its scale words' top nibbles)
                const ggml_fp16_t d = ggml_fp32_to_fp16(0.002f + 0.001f * (float) (next() % 16));
                if (type == 29) {
                    uint16_t sc[4];
                    std::memcpy(sc, &w[o + 48], 8);
                    for (int j = 0; j < 4; ++j) sc[j] = (uint16_t) ((sc[j] & 0x0fff) | ((d >> (4 * j)) & 0xf) << 12);
                    std::memcpy(&w[o + 48], sc, 8);
                } else {
                    std::memcpy(&w[o], &d, sizeof d);
                }
            }
            if (type == 16) {   // (the S4 layout, as the store holds IQ2_XXS)
                std::vector<uint8_t> p(w.size());
                r26::s4_pack_rows(w.data(), rb, 0, rows, p.data());
                w.swap(p);
            }
            std::vector<uint8_t> wk = w;
            if (seed) wk[rb + 7] ^= 0x10;   // (a grid-index or sign byte of the second row / of the first S4 group)
            std::vector<float> x((size_t) n), ref((size_t) rows), got((size_t) rows);
            for (int rep = 0; rep < 3; ++rep) {
                for (auto& v : x) v = ((float) (next() % 2001) - 1000.0f) * 1e-3f;
                if (rep == 2)
                    for (size_t j = 0; j < x.size(); j += 97) x[j] *= 100.0f;   // (outliers: most q8 small, a few at +-127)
                q8->from_float(x.data(), a.data(), n);
                if (type == 29) r26::rows(29, w.data(), rb, n, a.data(), ref.data(), 0, rows, 4);   // (K: KG gives the same bits)
                else if (type == 17) r26::rows(17, w.data(), rb, n, a.data(), ref.data(), 0, rows, 1);   // (R1: GS the same - ggml's)
                else r26::rows(16, w.data(), rb, n, a.data(), ref.data(), 0, rows, 8);   // (S4)
                for (int t : twins[k]) {
                    k2::rows(type, t, wk.data(), rb, n, a.data(), got.data(), 0, rows);
                    for (int r = 0; r < rows; ++r)
                        if (std::memcmp(&got[(size_t) r], &ref[(size_t) r], sizeof(float)) != 0) {
                            ++nd;
                            good = false;
                        }
                }
            }
        }
        ok[k] = good;
        if (good)
            std::fprintf(stderr, "ds4: CPU lane: lane-v47 kernels (DS4_LANE_KERN2) of type %d (%s / %s) checked against the current rows: the same bits\n",
                         type, k2::name(twins[k][0]), k2::name(twins[k][1]));
        else
            std::fprintf(stderr, "ds4: CPU lane: lane-v47 kernels (DS4_LANE_KERN2) of type %d (%s / %s) DIFFER from the current rows (%ld values%s): not used\n",
                         type, k2::name(twins[k][0]), k2::name(twins[k][1]), nd, seed ? ", DS4_LANE_KERN2_SEED" : "");
    });
    return ok[k];
}
// rows [r0, r1) of `type` by r26 variant v's twin when the switch is on and the type passed its check; false: the caller's rows
static inline bool k2_rows(int type, int v, const uint8_t* w, size_t rb, int n, const void* act, float* out, int r0, int r1) {
    if (k2_on() == 0) return false;
    const int t = k2_twin(type, v);
    if (t == 0 || !k2_ok(type)) return false;
    k2::rows(type, t, w, rb, n, act, out, r0, r1);
    return true;
}
#endif

// lane-v31 (DS4_CTXDRAFT=1, set by the model around a context-draft verify window; 0 at any other time): the rows of a type whose
// one-token variant is not ggml's float order are then computed a token at a time with that variant - see dots_plain
static std::atomic<int> g_ctx_win{0};
// (lane-v27: every row dot of the lane goes through dots() below - an S4 matrix of the store first, at any number of tokens)
static void dots_plain(int type, const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
#if defined(R26_ROWS) && R26_ROWS
    {
        int v = 0;
        if (r26_take(type, nt, v)) {
            if (!k2_rows(type, v, w, rb, n, act[0], out[0], r0, r1)) r26::rows(type, w, rb, n, act[0], out[0], r0, r1, v);   // (lever 3b)
            return;
        }
        // lane-v31: a context-draft verify window (several tokens on one expert).  A plain step computes these rows with the
        // lane-v26 variant; where that variant is not ggml's float order (IQ1_M K / KG) the window's rows must be the same sums,
        // or a kept draft would not be the token a plain step writes: each token through the one-token rows.  The exact variants
        // (and DS4_ROWS26 off) fall through to the rows below, which are ggml's bits at any number of tokens.
        if (nt > 1 && g_ctx_win.load(std::memory_order_relaxed) != 0 && r26_take(type, 1, v) && !r26::exact(v)) {
            for (int t = 0; t < nt; ++t)   // (lever 3b: the plain step's twin, the same bits)
                if (!k2_rows(type, v, w, rb, n, act[t], out[t], r0, r1)) r26::rows(type, w, rb, n, act[t], out[t], r0, r1, v);
            return;
        }
    }
#endif
#if defined(DS4_LANE_V3_IQ2)
    if (v3_take(type, nt)) {
        lv3_iq2_rows(type, w, rb, n, act[0], out[0], r0, r1, v2_rows(), v3_ct());
        return;
    }
#endif
#if defined(DS4_LANE_V2_IQ1M)
    if (v2_take(type, nt)) {
        lv2_iq1m_rows(w, rb, n, act[0], out[0], r0, r1, v2_rows());
        return;
    }
#endif
    if (nt > 0) {
        const int impl = use_iq256(type, nt);
        if (impl == 2) {
            strata::kernels::cpu::iq512x_rows(type, w, rb, n, act, nt, out, r0, r1);
            return;
        }
        if (impl == 1) {
            strata::kernels::cpu::iq256x_rows(type, w, rb, n, act, nt, out, r0, r1);
            return;
        }
    }
    const ggml_type_traits_cpu* tc = ggml_get_type_traits_cpu((ggml_type) type);
    if (dbg()) std::fprintf(stderr, "gg dots type %d n %d rows %d..%d nt %d\n", type, n, r0, r1, nt);
    for (int r = r0; r < r1; ++r)
        for (int t = 0; t < nt; ++t) tc->vec_dot(n, &out[t][r], 0, w + (size_t) r * rb, 0, act[t], 0, 1);
}

#if defined(R26_ROWS) && R26_ROWS
// lane-v27: rows [r0, r1) of an S4 matrix (w: row 0's group), any number of tokens - one: r26's S4 rows, four rows a pass (ggml's bits);
// several (a prompt's chunk, a verify window): the rows back to the original layout in a buffer, then dots_plain (ggml's bits)
static void s4_dots(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    if ((r0 & 3) != 0 || (r1 & 3) != 0) {
        std::fprintf(stderr, "ds4: lane-v27: S4 rows [%d, %d) are not whole groups of four - stopping\n", r0, r1);
        std::abort();
    }
    if (nt == 1) {
        if (k2_on() != 0 && k2_ok(16)) {   // (lever 3b: S4A on P-cores, S4X on E-cores - the same bits)
            k2::rows(16, r26_p_core() ? k2::S4A : k2::S4X, w, rb, n, act[0], out[0], r0, r1);
            return;
        }
        for (int r = r0; r < r1; r += 4) r26::iq2xxs_s4pass(w + (size_t) r * rb, n / 256, (const block_q8_K*) act[0], out[0] + r);
        return;
    }
    static thread_local std::vector<uint8_t> tmp;
    tmp.resize((size_t) (r1 - r0) * rb);
    r26::s4_unpack_rows(w, rb, r0, r1, tmp.data());
    std::vector<float*> o2((size_t) nt);
    for (int t = 0; t < nt; ++t) o2[(size_t) t] = out[t] + r0;
    dots_plain(16, tmp.data(), rb, n, act, nt, o2.data(), 0, r1 - r0);
}
// DS4_S4_CHECK (L1x): the first four rows of a call on an S4 matrix of the store made again from its unpacked rows by ggml-cpu's dot -
// what the lane wrote must be those bits (catches a dispatch that read S4 bytes as the original layout: DS4_S4_SEED=L1)
static void s4_lane_check(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    const ggml_type_traits_cpu* tc = ggml_get_type_traits_cpu(GGML_TYPE_IQ2_XXS);
    if (tc == nullptr || tc->vec_dot == nullptr) return;
    thread_local std::vector<uint8_t> t4;
    t4.resize(4 * rb);
    r26::s4_unpack_rows(w, rb, r0, r0 + 4, t4.data());
    bool same = true;
    for (int r = r0; r < std::min(r1, r0 + 4); ++r)
        for (int t = 0; t < nt; ++t) {
            float v = 0.0f;
            tc->vec_dot(n, &v, 0, t4.data() + (size_t) (r - r0) * rb, 0, act[t], 0, 1);
            same = same && std::memcmp(&v, &out[t][r], sizeof v) == 0;
        }
    g_s4_lck[same ? 0 : 1].fetch_add(1);
    if (!same) std::fprintf(stderr, "ds4: S4 check: MISMATCH at L1x (the CPU lane's rows of an S4 matrix of the store: rows %d.., %d tokens)\n", r0, nt);
}
#endif
static void dots(int type, const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
#if defined(R26_ROWS) && R26_ROWS
    if (type == 16 && in_rng(w, g_s4_lo, g_s4_hi)) s4_dots(w, rb, n, act, nt, out, r0, r1);
    else dots_plain(type, w, rb, n, act, nt, out, r0, r1);
    if (type == 16 && (r0 & 3) == 0 && r1 > r0 && in_rng(w, g_s4c_lo, g_s4c_hi)) s4_lane_check(w, rb, n, act, nt, out, r0, r1);
#else
    dots_plain(type, w, rb, n, act, nt, out, r0, r1);
#endif
}

// lane-v27: the store's S4 range, the conversions (whole matrices) and S4's own check (random IQ2_XXS rows against ggml-cpu's dot, once)
void gg_cpu_set_ctx_win(int on) { g_ctx_win.store(on, std::memory_order_relaxed); }   // (lane-v31)
void gg_cpu_set_s4_range(const void* lo, const void* hi) {
#if defined(R26_ROWS) && R26_ROWS
    g_s4_lo.store((uintptr_t) lo);
    g_s4_hi.store((uintptr_t) hi);
#else
    (void) lo;
    (void) hi;
#endif
}
void gg_cpu_set_s4_check(const void* lo, const void* hi) {   // (DS4_S4_CHECK: the store's arena; null: off)
#if defined(R26_ROWS) && R26_ROWS
    g_s4c_lo.store((uintptr_t) lo);
    g_s4c_hi.store((uintptr_t) hi);
#else
    (void) lo;
    (void) hi;
#endif
}
void gg_cpu_s4_counts(long* ok, long* bad) {
#if defined(R26_ROWS) && R26_ROWS
    *ok = g_s4_lck[0].load();
    *bad = g_s4_lck[1].load();
#else
    *ok = *bad = 0;
#endif
}
void gg_s4_pack(const uint8_t* src, uint8_t* dst, size_t rb, int rows) {
#if defined(R26_ROWS) && R26_ROWS
    r26::s4_pack_rows(src, rb, 0, rows, dst);
#else
    (void) src; (void) dst; (void) rb; (void) rows;
#endif
}
void gg_s4_unpack(const uint8_t* src, uint8_t* dst, size_t rb, int rows) {
#if defined(R26_ROWS) && R26_ROWS
    r26::s4_unpack_rows(src, rb, 0, rows, dst);
#else
    (void) src; (void) dst; (void) rb; (void) rows;
#endif
}
bool gg_cpu_s4_ok() {
#if defined(R26_ROWS) && R26_ROWS
    static const bool ok = [] {
        const ggml_type_traits_cpu* tc = ggml_get_type_traits_cpu(GGML_TYPE_IQ2_XXS);
        const ggml_type_traits_cpu* q8 = tc ? ggml_get_type_traits_cpu(tc->vec_dot_type) : nullptr;
        if (tc == nullptr || tc->vec_dot == nullptr || q8 == nullptr || q8->from_float == nullptr || tc->vec_dot_type != GGML_TYPE_Q8_K) return false;
        bool good = true;
        for (int n : {2304, 5120}) {
            const int rows = 36;
            const size_t rb = ggml_row_size(GGML_TYPE_IQ2_XXS, n), bb = ggml_type_size(GGML_TYPE_IQ2_XXS), ab = ggml_row_size(GGML_TYPE_Q8_K, n);
            uint64_t st = 0x9E3779B97F4A7C15ull + (uint64_t) n;
            auto next = [&st] { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; };
            std::vector<uint8_t> w(rb * rows), p(rb * rows), back(rb * rows), a(ab);
            for (auto& x : w) x = (uint8_t) next();
            for (size_t o = 0; o < w.size(); o += bb) {
                const ggml_fp16_t d = ggml_fp32_to_fp16(0.002f + 0.001f * (float) (next() % 16));
                std::memcpy(&w[o], &d, sizeof d);
            }
            r26::s4_pack_rows(w.data(), rb, 0, rows, p.data());
            r26::s4_unpack_rows(p.data(), rb, 0, rows, back.data());
            good = good && std::memcmp(back.data(), w.data(), w.size()) == 0;
            for (int nt : {1, 3}) {   // (s4_dots: one token r26's S4 rows, three the unpacked rows through dots_plain)
                std::vector<std::vector<uint8_t>> as((size_t) nt, std::vector<uint8_t>(ab));
                std::vector<std::vector<float>> ref((size_t) nt, std::vector<float>((size_t) rows)), got = ref;
                std::vector<const void*> ap((size_t) nt);
                std::vector<float*> gp((size_t) nt);
                std::vector<float> x((size_t) n);
                for (int t = 0; t < nt; ++t) {
                    for (auto& v : x) v = ((float) (next() % 2001) - 1000.0f) * 1e-3f;
                    q8->from_float(x.data(), as[(size_t) t].data(), n);
                    ap[(size_t) t] = as[(size_t) t].data();
                    gp[(size_t) t] = got[(size_t) t].data();
                    for (int r = 0; r < rows; ++r) tc->vec_dot(n, &ref[(size_t) t][(size_t) r], 0, w.data() + (size_t) r * rb, 0, ap[(size_t) t], 0, 1);
                }
                s4_dots(p.data(), rb, n, ap.data(), nt, gp.data(), 0, rows);
                for (int t = 0; t < nt; ++t) good = good && std::memcmp(got[(size_t) t].data(), ref[(size_t) t].data(), (size_t) rows * sizeof(float)) == 0;
            }
        }
        std::fprintf(stderr, "ds4: CPU lane: lane-v27 S4 rows (IQ2_XXS) %s\n", good ? "checked against ggml-cpu's dot: the same bits" : "DIFFER from ggml-cpu's dot: S4 not used");
        return good;
    }();
    return ok;
#else
    return false;
#endif
}

// h[r] = swiglu(g[r], u[r]), the clamp at limit (> 0): the swiglu after gate_up's dots (lane-v7: the iGPU lane's gate / up rows
// go through this same function, so a row's h does not depend on which lane made its dots; h may be g)
void gg_cpu_swiglu(const float* g, const float* u, float* h, int n, float limit) {
    for (int r = 0; r < n; ++r) {
        float gv = g[r], uv = u[r];
        if (limit > 0.0f) {
            gv = gv < limit ? gv : limit;
            uv = uv < -limit ? -limit : (uv > limit ? limit : uv);
        }
        h[r] = gv / (1.0f + std::exp(-gv)) * uv;
    }
}
// lane-v7 (ds4_igpu.hpp): ggml's grids and ggml-cpu's keven signs (ksigns_iq2xs's 8 sign bits as 8 bytes of +1 / -1) for the
// iGPU lane's kernels
bool gg_cpu_igpu_tables(const uint64_t** iq1s, const uint64_t** iq2xxs, const uint64_t** iq2xs, const uint64_t** signs) {
#if defined(DS4_LANE_V2_IQ1M)
    static uint64_t ks[128];
    static std::once_flag once;
    std::call_once(once, [] {
        for (int i = 0; i < 128; ++i) {
            uint64_t v = 0;
            for (int j = 0; j < 8; ++j) v |= (uint64_t) (((ksigns_iq2xs[i] >> j) & 1) ? 0xFFu : 0x01u) << (8 * j);
            ks[i] = v;
        }
    });
    *iq1s = (const uint64_t*) iq1s_grid;
    *iq2xxs = (const uint64_t*) iq2xxs_grid;
    *iq2xs = (const uint64_t*) iq2xs_grid;
    *signs = ks;
    return true;
#else
    (void) iq1s; (void) iq2xxs; (void) iq2xs; (void) signs;
    return false;
#endif
}

void gg_cpu_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt, float* const* ff, int r0,
                    int r1, float limit) {
    constexpr int kMaxTok = 64;   // (the prompt path: a chunk's tokens an expert)
    static thread_local std::vector<float> tmp[kMaxTok];
    float* uo[kMaxTok];
    if (nt > kMaxTok) {   // (more than a pass takes: in pieces)
        for (int t0 = 0; t0 < nt; t0 += kMaxTok)
            gg_cpu_gate_up(f, gate, up, act + t0, nt - t0 < kMaxTok ? nt - t0 : kMaxTok, ff + t0, r0, r1, limit);
        return;
    }
    for (int t = 0; t < nt; ++t) {
        tmp[t].resize((size_t) r1);
        uo[t] = tmp[t].data();
    }
    dots(f.tg, gate, f.gu_row, f.n_embd, act, nt, ff, r0, r1);
    dots(f.tg, up, f.gu_row, f.n_embd, act, nt, uo, r0, r1);
    for (int t = 0; t < nt; ++t) gg_cpu_swiglu(ff[t] + r0, uo[t] + r0, ff[t] + r0, r1 - r0, limit);
}

void gg_cpu_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0, int r1) {
    dots(f.td, down, f.d_row, f.n_ff, hq, nt, out, r0, r1);
}

// a row of any ggml block type -> BF16 on the host (the embedding table's reader; Q5_K / Q4_K / Q6_K / Q8_0 rows of a
// GGUF whose dense tensors are not BF16): ggml's own to_float, then the same round-to-nearest-even to BF16 the Q8_0 path uses
bool gg_row_to_bf16(int type, const uint8_t* row, int k, uint16_t* out) {
    init_once();
    const ggml_type_traits* t = ggml_get_type_traits((ggml_type) type);
    if (t == nullptr || t->to_float == nullptr) return false;
    static thread_local std::vector<float> f;
    f.resize((size_t) k);
    t->to_float(row, f.data(), k);
    for (int i = 0; i < k; ++i) out[i] = ::strata::kernels::bf16_from_f32(f[(size_t) i]);
    return true;
}
}  // namespace strata::ds4::gguf
#else
namespace strata::ds4::gguf {
bool gg_cpu_type(int) { return false; }
bool gg_cpu_fmt(int, int, int, int, IqCpu&, std::string& err) {
    err = "this build has no ggml-cpu lane (STRATA_NATIVE_EXPERTS=OFF)";
    return false;
}
void gg_cpu_quant(int, const float*, int, void*) {}
void gg_cpu_gate_up(const IqCpu&, const uint8_t*, const uint8_t*, const void* const*, int, float* const*, int, int, float) {}
void gg_cpu_down(const IqCpu&, const uint8_t*, const void* const*, int, float* const*, int, int) {}
bool gg_row_to_bf16(int, const uint8_t*, int, uint16_t*) { return false; }
void gg_cpu_swiglu(const float*, const float*, float*, int, float) {}
bool gg_cpu_igpu_tables(const uint64_t**, const uint64_t**, const uint64_t**, const uint64_t**) { return false; }
void gg_cpu_set_ctx_win(int) {}   // (lane-v31)
void gg_cpu_set_s4_range(const void*, const void*) {}
void gg_cpu_set_s4_check(const void*, const void*) {}
void gg_cpu_s4_counts(long* ok, long* bad) { *ok = *bad = 0; }
void gg_s4_pack(const uint8_t*, uint8_t*, size_t, int) {}
void gg_s4_unpack(const uint8_t*, uint8_t*, size_t, int) {}
bool gg_cpu_s4_ok() { return false; }
}  // namespace strata::ds4::gguf
#endif
