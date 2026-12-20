// qwen4_dual_quant_parity_test.cpp - U-B3b-2 host test (DESIGN-QWEN4.md section 5, unit U-B3b-2, "3. Host test"). ASD-STE100. Needs g++ only (no CUDA, no model, no box).
// It tests the lane rows of the core (engine/src/one/fmt/iq256/rows_iq256.hpp) and the check of the Qwen4 file types (engine/src/qwen4/qwen4_lane_fmts.hpp; unit Q-REMOVE removed its old rows):
//  1. IQ3_XXS (18), IQ2_S (22), Q4_K (12), IQ4_XS (23) (and IQ4_NL (20) as a down format): gate/up [inter, hidden] and down [hidden, inter] matrices of two shapes that are not the
//     shapes of any real model (hidden 512 / inter 256 and hidden 2048 / inter 512) run through the one lane (core/one_lane.hpp, a real Lane, a real one_lane_job) at 1, 4, 6 and 12
//     threads. Each result is compared with a scalar reference (dequantize the weights, dequantize the prepared input, dot in double, silu * up, prepare h, dot): max relative L2 error < 1e-3.
//     The bits are equal at every thread count, at two job plans (row bands of the gate/up round and of the down round), and with the up matrix before and after the gate matrix
//     in memory (the fused kernel and its fallback).
//  2. The self checks of the rows (F-LANE-PARITY) pass, and the registered rows are the rows the header names (6 IQ rows + 9 UQK rows; IQ4_NL only when the fact names it).
//  3. q8k_prep and q8k_prep_blocks give the bytes of ggml's quantize_row_q8_K_ref (reference written here).
//  4. first_missing_row: a fixture GGUF (toy dimensions) with expert tensors: a tensor without a row is named; all rows registered: no name.
//  5. init_pool: the P-core list, the thread rule, and the pool (threads, pin).
//  6. qwen4_lane_fmts.hpp holds no model name, no model size and no PC value.
// Desk build (from engine/): g++ -std=c++17 -O2 -mavx2 -mfma -mf16c -I include -I src -I third_party/ggml -c src/kernels/cpu/iq_avx2.cpp -o iq_avx2.o
//   g++ -std=c++17 -O1 -Wall -Wextra -Werror -pthread -DQWEN4_DQ_STANDALONE -I src -I include tests/one/qwen4_dual_quant_parity_test.cpp iq_avx2.o -o dq_test
// Usage: qwen4_dual_quant_parity_test <engine/src folder> [temp folder]
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

#include "qwen4/qwen4_lane_fmts.hpp"

// The two functions of expert_layout.cpp that iq_avx2.cpp calls. The desk build (g++ with iq_avx2.o alone, -DQWEN4_DQ_STANDALONE) defines them and sets the gather variant;
// the CMake build links strata_kernels_cpu, which has them.
#ifdef QWEN4_DQ_STANDALONE
static int g_gather = 0;
namespace strata::kernels::cpu {
int iq256_gather_setting() { return g_gather; }
bool cpu_gather_fast_here() { return false; }
}  // namespace strata::kernels::cpu
#endif

namespace {

namespace LF = ::qwen4::lane_fmts;
namespace IQ = ::strata::one::cpu::iq256;
namespace SL = ::strata::one::lane;
using ::strata::one::cpu::f16_to_f32;
using ::strata::one::cpu::swiglu_clamp;

int g_fail = 0;
void ck(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}
bool has(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }
std::string slurp(const std::string& p) { std::ifstream f(p, std::ios::binary); std::stringstream ss; ss << f.rdbuf(); return ss.str(); }

// ---- scalar reference dequantization (ggml's reference loops, written here from the layouts; the raw byte offsets are the static_assert layouts of strata-quant-common.h) -------------------------
uint16_t rd16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
float h2f(const uint8_t* p) { return f16_to_f32(rd16(p)); }

void deq_iq3xxs(const uint8_t* b, float* y) {   // block_iq3_xxs: f16 d, qs[96] (64 grid bytes, then 8 x u32 signs and scale)
    const float d = h2f(b);
    const uint8_t* qs = b + 2;
    const uint8_t* ss = qs + 64;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t aux32;
        std::memcpy(&aux32, ss + 4 * ib32, 4);
        const float db = d * (0.5f + (float) (aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
            const uint8_t* g1 = reinterpret_cast<const uint8_t*>(iq3xxs_grid + qs[2 * l + 0]);
            const uint8_t* g2 = reinterpret_cast<const uint8_t*>(iq3xxs_grid + qs[2 * l + 1]);
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db * (float) g1[j] * ((signs & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                y[j + 4] = db * (float) g2[j] * ((signs & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
            }
            y += 8;
        }
        qs += 8;
    }
}
void deq_iq2s(const uint8_t* b, float* y) {   // block_iq2_s: f16 d, qs[64], qh[8], scales[8]
    const float d = h2f(b);
    const uint8_t* qs = b + 2;
    const uint8_t* qh = b + 66;
    const uint8_t* sc = b + 74;
    const uint8_t* signs = qs + 32;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db[2] = { d * (0.5f + (float) (sc[ib32] & 0xf)) * 0.25f, d * (0.5f + (float) (sc[ib32] >> 4)) * 0.25f };
        for (int l = 0; l < 4; ++l) {
            const float dl = db[l / 2];
            const uint8_t* grid = reinterpret_cast<const uint8_t*>(iq2s_grid + (qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300)));
            for (int j = 0; j < 8; ++j) y[j] = dl * (float) grid[j] * ((signs[l] & kmask_iq2xs[j]) ? -1.0f : 1.0f);
            y += 8;
        }
        qs += 4;
        signs += 4;
    }
}
void scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (uint8_t) ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)); *m = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)); }
}
void deq_q4k(const uint8_t* b, float* y) {   // block_q4_K: f16 d, f16 dmin, scales[12], qs[128]
    const float d = h2f(b), mn = h2f(b + 2);
    const uint8_t* sc = b + 4;
    const uint8_t* q = b + 16;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t s1, m1, s2, m2;
        scale_min_k4(is + 0, sc, &s1, &m1);
        scale_min_k4(is + 1, sc, &s2, &m2);
        const float d1 = d * s1, mm1 = mn * m1, d2 = d * s2, mm2 = mn * m2;
        for (int l = 0; l < 32; ++l) y[l] = d1 * (float) (q[l] & 0xF) - mm1;
        for (int l = 0; l < 32; ++l) y[32 + l] = d2 * (float) (q[l] >> 4) - mm2;
        y += 64;
        q += 32;
        is += 2;
    }
}
void deq_iq4xs(const uint8_t* b, float* y) {   // block_iq4_xs: f16 d, u16 scales_h, scales_l[4], qs[128]
    const float d = h2f(b);
    const uint16_t sh = rd16(b + 2);
    const uint8_t* sl = b + 4;
    const uint8_t* qs = b + 8;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        for (int j = 0; j < 16; ++j) {
            y[j + 0] = dl * (float) kvalues_iq4nl[qs[j] & 0xf];
            y[j + 16] = dl * (float) kvalues_iq4nl[qs[j] >> 4];
        }
        y += 32;
        qs += 16;
    }
}
void deq_iq4nl(const uint8_t* b, float* y) {   // block_iq4_nl: f16 d, qs[16] (32 values)
    const float d = h2f(b);
    for (int j = 0; j < 16; ++j) {
        y[j + 0] = d * (float) kvalues_iq4nl[b[2 + j] & 0xf];
        y[j + 16] = d * (float) kvalues_iq4nl[b[2 + j] >> 4];
    }
}
void deq_q2_0(const uint8_t* b, float* y) {   // block_q2_0: f16 d, qs[16] (64 values)
    const float d = h2f(b);
    for (int j = 0; j < 64; ++j) {
        const uint8_t q = (uint8_t) ((b[2 + j / 4] >> ((j % 4) * 2)) & 0x03);
        y[j] = (float) ((int) q - 1) * d;
    }
}
void deq_q2k(const uint8_t* b, float* y) {   // block_q2_K: scales[16], qs[64], f16 d, f16 dmin
    const uint8_t* sc_arr = b;
    const uint8_t* q = b + 16;
    const float d = h2f(b + 80), mn = h2f(b + 82);
    int is = 0;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc = sc_arr[is++];
            float dl = d * (float) (sc & 0xF), ml = mn * (float) (sc >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * (float) ((q[l] >> shift) & 3) - ml;
            sc = sc_arr[is++];
            dl = d * (float) (sc & 0xF); ml = mn * (float) (sc >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * (float) ((q[l + 16] >> shift) & 3) - ml;
            shift += 2;
        }
        q += 32;
    }
}
void deq_q3k(const uint8_t* b, float* y) {   // block_q3_K: hmask[32], qs[64], scales[12], f16 d
    const uint8_t* hm = b;
    const uint8_t* q = b + 32;
    const float d_all = h2f(b + 108);
    uint32_t aux[4];
    std::memcpy(aux, b + 96, 12);
    const uint32_t tmp = aux[2], km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
    aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
    aux[3] = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
    aux[0] = (aux[0] & km2) | (((tmp >> 0) & km1) << 4);
    aux[1] = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
    const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
    int is = 0;
    uint8_t m = 1;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            float dl = d_all * (float) (scales[is++] - 32);
            for (int l = 0; l < 16; ++l) *y++ = dl * (float) ((int8_t) ((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
            dl = d_all * (float) (scales[is++] - 32);
            for (int l = 0; l < 16; ++l) *y++ = dl * (float) ((int8_t) ((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
            shift += 2;
            m <<= 1;
        }
        q += 32;
    }
}
void deq_q5k(const uint8_t* b, float* y) {   // block_q5_K: f16 d, f16 dmin, scales[12], qh[32], qs[128]
    const float d = h2f(b), mn = h2f(b + 2);
    const uint8_t* sc = b + 4;
    const uint8_t* qh = b + 16;
    const uint8_t* ql = b + 48;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        uint8_t s1, m1, s2, m2;
        scale_min_k4(is + 0, sc, &s1, &m1);
        scale_min_k4(is + 1, sc, &s2, &m2);
        const float d1 = d * s1, mm1 = mn * m1, d2 = d * s2, mm2 = mn * m2;
        for (int l = 0; l < 32; ++l) y[l] = d1 * (float) ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - mm1;
        for (int l = 0; l < 32; ++l) y[32 + l] = d2 * (float) ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - mm2;
        y += 64;
        ql += 32;
        is += 2;
        u1 <<= 2; u2 <<= 2;
    }
}
int bbytes(int type) {   // bytes of one block; 256 values (IQ4_NL: 32, Q2_0: 64)
    switch (type) {
        case 10: return 84; case 11: return 110; case 12: return 144; case 13: return 176;
        case 18: return 98; case 20: return 18; case 22: return 82; case 23: return 136; case 42: return 18;
    }
    return 0;
}
int bvals(int type) { return type == 20 ? 32 : (type == 42 ? 64 : 256); }
void deq_row(int type, const uint8_t* row, int k, float* y) {
    const int nb = k / bvals(type);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t) b * (size_t) bbytes(type);
        float* o = y + (size_t) b * (size_t) bvals(type);
        switch (type) {
            case 10: deq_q2k(p, o); break; case 11: deq_q3k(p, o); break; case 12: deq_q4k(p, o); break; case 13: deq_q5k(p, o); break;
            case 18: deq_iq3xxs(p, o); break; case 20: deq_iq4nl(p, o); break; case 22: deq_iq2s(p, o); break; case 23: deq_iq4xs(p, o); break;
            case 42: deq_q2_0(p, o); break;
        }
    }
}
// the prepared input of each input form, back to floats: Q8_K (IQ rows), Q8_0 (IQ4_NL), Q8g32 (UQK rows)
void deq_act(int row_id, const void* xs, int k, float* y) {
    const uint8_t* p = static_cast<const uint8_t*>(xs);
    if (row_id >= ::strata::one::cpu::uqk::kOneUqkFmtBase) {
        const auto* q = static_cast<const ::strata::one::cpu::uqk::Q8g32*>(xs);
        for (int b = 0; b < k / 32; ++b) for (int j = 0; j < 32; ++j) y[b * 32 + j] = q[b].d * (float) q[b].qs[j];
    } else if (row_id == 20) {
        for (int b = 0; b < k / 32; ++b) { const float d = h2f(p + (size_t) b * 34); for (int j = 0; j < 32; ++j) y[b * 32 + j] = d * (float) (int8_t) p[(size_t) b * 34 + 2 + j]; }
    } else {
        for (int b = 0; b < k / 256; ++b) {
            float d;
            std::memcpy(&d, p + (size_t) b * 292, 4);
            for (int j = 0; j < 256; ++j) y[b * 256 + j] = d * (float) (int8_t) p[(size_t) b * 292 + 4 + j];
        }
    }
}

// ---- synthetic weights: random blocks, finite f16 scales ------------------------------------------------------------------------------------------------------------------
void make_blocks(int type, int nblocks, uint64_t seed, uint8_t* out) {
    IQ::Lcg g(seed);
    const int bb = bbytes(type);
    for (int b = 0; b < nblocks; ++b) {
        uint8_t* p = out + (size_t) b * (size_t) bb;
        for (int i = 0; i < bb; ++i) p[i] = (uint8_t) (g.next() >> 3);
        const uint16_t d = IQ::f32_to_f16(0.002f + 0.00005f * (float) (g.next() & 63u));
        const uint16_t m = IQ::f32_to_f16(0.001f + 0.00002f * (float) (g.next() & 63u));
        if (type == 10) { std::memcpy(p + 80, &d, 2); std::memcpy(p + 82, &m, 2); }
        else if (type == 11) { std::memcpy(p + 108, &d, 2); }
        else if (type == 12 || type == 13) { std::memcpy(p, &d, 2); std::memcpy(p + 2, &m, 2); }
        else { std::memcpy(p, &d, 2); }
    }
}
struct Mat { std::vector<uint8_t> buf; size_t off = 0; size_t rs = 0; int rows = 0, k = 0; const uint8_t* w() const { return buf.data() + off; } };

double rel_l2(const std::vector<float>& a, const std::vector<double>& ref) {
    double e = 0, n = 0;
    for (size_t i = 0; i < a.size(); ++i) { const double d = (double) a[i] - ref[i]; e += d * d; n += ref[i] * ref[i]; }
    return n > 0 ? std::sqrt(e / n) : std::sqrt(e);
}

// the prepared input of one x row in the row format `id` (aligned buffer)
struct Prep { std::vector<uint8_t> buf; const void* ptr() const { return reinterpret_cast<const void*>((reinterpret_cast<uintptr_t>(buf.data()) + 63) & ~(uintptr_t) 63); } };
Prep prep_of(int id, const float* x, int k) {
    const one_cpu_fmt* f = SL::find_fmt(id);
    Prep p;
    p.buf.assign(f->act_bytes(f, k) + 64, 0);
    f->prep(f, x, k, const_cast<void*>(p.ptr()));
    return p;
}

// ---- one lane run -------------------------------------------------------------------------------------------------------------------------------------------------------
struct Shape { int hidden, inter; };
std::vector<float> run_lane(int threads, int idg, int idd, const Mat& gate, const Mat& up, const Mat& down, const std::vector<float>& x, int nt, int hidden, int inter, int rb_gu, int rb_dn) {
    SL::Lane lane(threads - 1);
    one_lane_group G{};
    std::vector<int> rows((size_t) nt);
    for (int i = 0; i < nt; ++i) rows[(size_t) i] = i;
    G.expert = 0; G.fmt = idg; G.fmt_dn = idd; G.n = nt; G.rows = rows.data(); G.units = inter; G.hid = hidden; G.nh = 1;
    G.gate[0] = one_mat{gate.w(), gate.rs, nullptr, 0, hidden, 1.0f, 1, nullptr};
    G.up[0] = one_mat{up.w(), up.rs, nullptr, 0, hidden, 1.0f, 1, nullptr};
    G.down[0] = one_mat{down.w(), down.rs, nullptr, 0, inter, 1.0f, 1, nullptr};
    G.act_kind = 0; G.lim = 0.0f; G.rb_gu = rb_gu; G.rb_dn = rb_dn;
    std::vector<float> y((size_t) nt * hidden, -12345.0f);
    one_lane_job job{0, 1, &G, x.data(), hidden, y.data(), nullptr};
    const one_lane_ticket t = lane.submit(job);
    if (t <= 0) { std::printf("     submit refused (%d)\n", (int) t); return {}; }
    lane.wait(t);
    return y;
}

// ---- the reference pipeline: dequantized weights x dequantized prepared input, double sums -------------------------------------------------------------------------------------
std::vector<double> ref_pipeline(int tg, int td, int idg, int idd, const Mat& gate, const Mat& up, const Mat& down, const std::vector<float>& x, int nt, int hidden, int inter) {
    std::vector<double> out((size_t) nt * hidden);
    std::vector<float> wr((size_t) std::max(hidden, inter)), xa((size_t) std::max(hidden, inter));
    for (int t = 0; t < nt; ++t) {
        Prep px = prep_of(idg, x.data() + (size_t) t * hidden, hidden);
        deq_act(idg, px.ptr(), hidden, xa.data());
        std::vector<float> act((size_t) inter);
        for (int r = 0; r < inter; ++r) {
            double g = 0, u = 0;
            deq_row(tg, gate.w() + (size_t) r * gate.rs, hidden, wr.data());
            for (int j = 0; j < hidden; ++j) g += (double) wr[(size_t) j] * (double) xa[(size_t) j];
            deq_row(tg, up.w() + (size_t) r * up.rs, hidden, wr.data());
            for (int j = 0; j < hidden; ++j) u += (double) wr[(size_t) j] * (double) xa[(size_t) j];
            act[(size_t) r] = (float) (g / (1.0 + std::exp(-g)) * u);
        }
        Prep ph = prep_of(idd, act.data(), inter);
        deq_act(idd, ph.ptr(), inter, xa.data());
        for (int r = 0; r < hidden; ++r) {
            double s = 0;
            deq_row(td, down.w() + (size_t) r * down.rs, inter, wr.data());
            for (int j = 0; j < inter; ++j) s += (double) wr[(size_t) j] * (double) xa[(size_t) j];
            out[(size_t) t * hidden + (size_t) r] = s;
        }
    }
    return out;
}

// ---- ggml quantize_row_q8_K_ref (reference text) --------------------------------------------------------------------------------------------------------------------------
void ref_q8k(const float* x, uint8_t* out, int k) {
    for (int b = 0; b < k / 256; ++b) {
        const float* xb = x + (size_t) b * 256;
        uint8_t* ob = out + (size_t) b * 292;
        float mx = 0, amax = 0;
        for (int j = 0; j < 256; ++j) { const float ax = std::fabs(xb[j]); if (ax > amax) { amax = ax; mx = xb[j]; } }
        float d = 0;
        int8_t qs[256];
        if (amax == 0.0f) { std::memset(qs, 0, 256); }
        else {
            const float iscale = -127.0f / mx;
            for (int j = 0; j < 256; ++j) { int v = (int) std::nearbyintf(iscale * xb[j]); qs[j] = (int8_t) std::min(127, v); }
            d = 1.0f / iscale;
        }
        std::memcpy(ob, &d, 4);
        std::memcpy(ob + 4, qs, 256);
    }
}

// ---- a GGUF v3 writer (the form of qwen4_loader_guard_test.cpp) ------------------------------------------------------------------------------------------------------------
struct Kv { std::string key; uint32_t type; std::vector<uint8_t> val; };
struct Tn { std::string name; std::vector<uint64_t> shape; uint32_t type; std::vector<uint8_t> data; };
void put32(std::vector<uint8_t>& b, uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back((uint8_t) (v >> (8 * i))); }
void put64(std::vector<uint8_t>& b, uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back((uint8_t) (v >> (8 * i))); }
void putstr(std::vector<uint8_t>& b, const std::string& s) { put64(b, s.size()); b.insert(b.end(), s.begin(), s.end()); }
Kv kv_u32(const std::string& k, uint32_t v) { Kv e{k, 4, {}}; put32(e.val, v); return e; }
Kv kv_f32(const std::string& k, float v) { Kv e{k, 6, {}}; uint32_t u; std::memcpy(&u, &v, 4); put32(e.val, u); return e; }
Kv kv_str(const std::string& k, const std::string& v) { Kv e{k, 8, {}}; putstr(e.val, v); return e; }
Kv kv_arr_u32(const std::string& k, const std::vector<uint32_t>& v) { Kv e{k, 9, {}}; put32(e.val, 4); put64(e.val, v.size()); for (uint32_t x : v) put32(e.val, x); return e; }
Kv kv_arr_str(const std::string& k, int n) { Kv e{k, 9, {}}; put32(e.val, 8); put64(e.val, (uint64_t) n); for (int i = 0; i < n; ++i) putstr(e.val, "t" + std::to_string(i)); return e; }
bool write_gguf(const std::string& path, const std::vector<Kv>& kvs, const std::vector<Tn>& tns) {
    std::vector<uint8_t> h;
    h.push_back('G'); h.push_back('G'); h.push_back('U'); h.push_back('F');
    put32(h, 3); put64(h, tns.size()); put64(h, kvs.size());
    for (const Kv& k : kvs) { putstr(h, k.key); put32(h, k.type); h.insert(h.end(), k.val.begin(), k.val.end()); }
    uint64_t off = 0;
    for (const Tn& t : tns) {
        putstr(h, t.name); put32(h, (uint32_t) t.shape.size());
        for (uint64_t d : t.shape) put64(h, d);
        put32(h, t.type); put64(h, off);
        off += (t.data.size() + 31) / 32 * 32;
    }
    while (h.size() % 32 != 0) h.push_back(0);
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return false;
    std::fwrite(h.data(), 1, h.size(), f);
    for (const Tn& t : tns) {
        std::fwrite(t.data.data(), 1, t.data.size(), f);
        const size_t pad = (32 - t.data.size() % 32) % 32;
        const std::vector<uint8_t> z(pad, 0);
        if (pad != 0) std::fwrite(z.data(), 1, pad, f);
    }
    return std::fclose(f) == 0;
}
// the GGUF block sizes of the fixture types (written here on purpose)
uint64_t row_b(uint32_t type, uint64_t ne0) {
    switch (type) {
        case 0: return ne0 * 4; case 7: return ne0 / 32 * 24; case 10: return ne0 / 256 * 84; case 11: return ne0 / 256 * 110;
        case 12: return ne0 / 256 * 144; case 13: return ne0 / 256 * 176; case 18: return ne0 / 256 * 98; case 30: return ne0 * 2;
        case 42: return ne0 / 64 * 18;
    }
    return 0;
}
Tn tn2(const std::string& name, uint64_t ne0, uint64_t rows, uint32_t type) { Tn t{name, {ne0, rows}, type, {}}; t.data.assign(row_b(type, ne0) * rows, 0x21); return t; }
// A toy model with experts: trunk blocks 0..3 (gate_exps type `tt`), block 4 = the MTP block (up_exps type `dt`). Not the dimensions or the name of any real model.
std::vector<Kv> toy_kvs(const char* arch, int split_no, int tensors_total) {
    const std::string a = std::string(arch) + ".";
    std::vector<Kv> k;
    if (split_no == 0) {
        k.push_back(kv_str("general.architecture", arch));
        k.push_back(kv_str("general.name", "toy model"));
        k.push_back(kv_u32(a + "block_count", 5));
        k.push_back(kv_u32(a + "embedding_length", 512));
        k.push_back(kv_u32(a + "embedding_length_per_layer_input", 32));
        k.push_back(kv_u32(a + "context_length", 4096));
        k.push_back(kv_u32(a + "attention.head_count", 3));
        k.push_back(kv_u32(a + "attention.head_count_kv", 1));
        k.push_back(kv_u32(a + "attention.key_length", 16));
        k.push_back(kv_u32(a + "attention.value_length", 8));
        k.push_back(kv_f32(a + "attention.layer_norm_rms_epsilon", 1e-5f));
        k.push_back(kv_u32(a + "attention.indexer.head_count", 2));
        k.push_back(kv_u32(a + "attention.indexer.key_length", 16));
        k.push_back(kv_u32(a + "attention.indexer.top_k", 8));
        k.push_back(kv_u32(a + "expert_count", 6));
        k.push_back(kv_u32(a + "expert_used_count", 2));
        k.push_back(kv_u32(a + "expert_feed_forward_length", 256));
        k.push_back(kv_u32(a + "expert_shared_feed_forward_length", 64));
        k.push_back(kv_u32(a + "rope.dimension_count", 8));
        k.push_back(kv_f32(a + "rope.freq_base", 10000.0f));
        k.push_back(kv_u32(a + "nextn_predict_layers", 1));
        k.push_back(kv_u32(a + "ple.conv_kernel", 3));
        k.push_back(kv_u32(a + "ple.eos_token_id", 7));
        k.push_back(kv_u32(a + "ple.heads_per_ngram", 2));
        k.push_back(kv_u32(a + "ple.image_token_id", 9));
        k.push_back(kv_u32(a + "ple.ngram_size", 2));
        k.push_back(kv_u32(a + "hyper_connection.count", 3));
        k.push_back(kv_u32(a + "hyper_connection.low_rank", 5));
        k.push_back(kv_arr_u32(a + "rope.dimension_sections", {2, 2, 2, 0}));
        k.push_back(kv_u32(a + "ssm.conv_kernel", 3));
        k.push_back(kv_u32(a + "ssm.group_count", 2));
        k.push_back(kv_u32(a + "ssm.inner_size", 48));
        k.push_back(kv_u32(a + "ssm.state_size", 8));
        k.push_back(kv_u32(a + "ssm.time_step_rank", 6));
        k.push_back(kv_u32(a + "full_attention_interval", 4));
        k.push_back(kv_arr_u32(a + "ple.layers", {1}));
        k.push_back(kv_arr_u32(a + "ple.head_offsets", {0, 100}));
        k.push_back(kv_arr_u32(a + "ple.head_vocab_sizes", {100, 101}));
        k.push_back(kv_arr_u32(a + "ple.layer_multipliers", {5, 7}));
        k.push_back(kv_u32("tokenizer.ggml.eos_token_id", 3));
        k.push_back(kv_u32("tokenizer.ggml.padding_token_id", 4));
        k.push_back(kv_arr_str("tokenizer.ggml.tokens", 37));
    }
    k.push_back(kv_u32("split.no", (uint32_t) split_no));
    k.push_back(kv_u32("split.count", 1));
    k.push_back(kv_u32("split.tensors.count", (uint32_t) tensors_total));
    return k;
}
std::vector<Tn> toy_tensors(uint32_t trunk_type, uint32_t drafter_type) {
    std::vector<Tn> t;
    t.push_back(tn2("token_embd.weight", 512, 37, 30));
    for (int il = 0; il < 4; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        t.push_back(tn2(b + "attn_norm.weight", 512, 1, 0));
        t.push_back(tn2(b + "ffn_gate_exps.weight", 512, 6, trunk_type));
        t.push_back(tn2(b + "ffn_gate_shexp.weight", 512, 4, 30));   // the shared expert: not an expert tensor of the lane
        t.push_back(tn2(b + "ffn_gate_inp.weight", 512, 6, 0));
    }
    t.push_back(tn2("blk.4.nextn_proj.weight", 512, 8, 30));
    t.push_back(tn2("blk.4.ffn_up_exps.weight", 512, 6, drafter_type));
    return t;
}
std::string write_toy(const std::string& dir, const std::string& name, uint32_t trunk_type, uint32_t drafter_type) {
    auto t = toy_tensors(trunk_type, drafter_type);
    const std::string p = dir + "/" + name;
    write_gguf(p, toy_kvs("toyarch", 0, (int) t.size()), t);
    return p;
}

// ---- a child process: the exit code and the stderr text ---------------------------------------------------------------------------------------------------------------------
int run_child(const std::function<void()>& fn, std::string* err_text) {
    int pe[2];
    if (pipe(pe) != 0) return -1;
    std::fflush(stdout); std::fflush(stderr);
    const pid_t pid = fork();
    if (pid == 0) {
        dup2(pe[1], 2); close(pe[0]); close(pe[1]);
        fn();
        std::fflush(stderr);
        _exit(0);
    }
    close(pe[1]);
    char buf[512];
    ssize_t r;
    err_text->clear();
    while ((r = read(pe[0], buf, sizeof buf)) > 0) err_text->append(buf, (size_t) r);
    close(pe[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -2;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <engine/src folder> [temp folder]\n", argv[0]); return 2; }
    const std::string src = argv[1];
    std::string tmp;
    if (argc > 2) tmp = argv[2];
    else { const char* t = std::getenv("TMPDIR"); std::string tpl = std::string(t != nullptr && *t != '\0' ? t : "/tmp") + "/qwen4_dq_test.XXXXXX"; std::vector<char> b(tpl.begin(), tpl.end()); b.push_back(0); if (mkdtemp(b.data()) == nullptr) return 2; tmp = b.data(); }
    ::mkdir(tmp.c_str(), 0755);

    ck(SL::cpu_avx2_ok(), "this CPU runs AVX2/FMA/F16C (the rows are tested here)");
    if (!SL::cpu_avx2_ok()) { std::printf("FAILED %d\n", g_fail + 1); return 1; }

    // ---- 2a. before any registration: no row ----
    ck(SL::find_fmt(18) == nullptr && SL::find_fmt(LF::row_id_of_type(12)) == nullptr, "before register_all: no row of IQ3_XXS (18) and none of Q4_K (12)");
    ck(LF::row_id_of_type(18) == 18 && LF::row_id_of_type(22) == 22 && LF::row_id_of_type(12) == ::strata::one::cpu::uqk::kOneUqkFmtBase + 12 && LF::row_id_of_type(23) == ::strata::one::cpu::uqk::kOneUqkFmtBase + 23 &&
       LF::row_id_of_type(7) == ::strata::one::cpu::uqk::kOneUqkFmtBase + 7 && LF::row_id_of_type(30) == ::strata::one::cpu::uqk::kOneUqkFmtBase + 30 &&
       LF::row_id_of_type(15) == -1 && LF::row_id_of_type(0) == -1 && LF::row_id_of_type(34) == -1,
       "row_id_of_type: IQ = the ggml type, UQK = 0x5500 + the type; Q8_K (15), F32 (0), TQ1_0 (34) have no row");
    ck(IQ::types_text_has("Q4_K,IQ4_NL,BF16", "IQ4_NL") && !IQ::types_text_has("Q4_K,IQ4_XS", "IQ4_NL") && !IQ::types_text_has("none", "IQ4_NL") && !IQ::types_text_has(nullptr, "IQ4_NL"),
       "types_text_has reads the list of type names of the fact m.fmt.tensor_types");

    // ---- 4a. first_missing_row with no row registered, then with the IQ rows only (STRATA_ONE_UQK unset) ----
    {
        const std::string pa = write_toy(tmp, "toy-iq-q4k.gguf", 18, 12), pb = write_toy(tmp, "toy-q8k.gguf", 15, 12);
        qwen4::Qwen4Loader ldA, ldB;
        std::string why;
        ck(ldA.open({pa}, &why), "the toy GGUF (IQ3_XXS trunk experts, Q4_K MTP experts) opens (" + why + ")");
        ck(ldB.open({pb}, &why), "the toy GGUF (Q8_K trunk experts) opens (" + why + ")");
        ck(has(LF::first_missing_row(ldA), "blk.0.ffn_gate_exps.weight") && has(LF::first_missing_row(ldA), "no lane row"), "no row registered: the first missing row is blk.0.ffn_gate_exps.weight (IQ3_XXS)");
        ::unsetenv("STRATA_ONE_UQK");
        const int n_iq = IQ::register_all(stderr, nullptr);
        ck(n_iq == 6, "register_all with STRATA_ONE_UQK unset registers the 6 IQ rows (16, 17, 18, 21, 22, 29), got " + std::to_string(n_iq));
        ck(SL::find_fmt(20) == nullptr && SL::find_fmt(18) != nullptr && SL::find_fmt(22) != nullptr && SL::find_fmt(LF::row_id_of_type(12)) == nullptr, "IQ4_NL (20) is not registered without the fact; 18 and 22 are; no UQK row without the switch");
        const std::string m = LF::first_missing_row(ldA);
        ck(has(m, "blk.4.ffn_up_exps.weight") && has(m, "STRATA_ONE_UQK=1"), "IQ rows only: the MTP expert tensor blk.4 (Q4_K, 12) has no row and the text names STRATA_ONE_UQK=1");
        ck(has(LF::first_missing_row(ldB), "blk.0.ffn_gate_exps.weight") && has(LF::first_missing_row(ldB), "Q8_K"), "a Q8_K (15) expert tensor has no row at all");
        ::setenv("STRATA_ONE_UQK", "1", 1);
        const int n_u = IQ::register_all(stderr, "Q4_K,IQ3_XXS,IQ4_NL");
        ck(n_u == 6 + 1 + 17, "register_all with STRATA_ONE_UQK=1 and the fact naming IQ4_NL: 6 IQ rows, IQ4_NL (1) and the 17 UQK rows, got " + std::to_string(n_u));
        ck(SL::find_fmt(20) != nullptr && SL::find_fmt(LF::row_id_of_type(12)) != nullptr && SL::find_fmt(LF::row_id_of_type(23)) != nullptr && SL::find_fmt(LF::row_id_of_type(7)) != nullptr,
           "IQ4_NL (20), UQK Q4_K, UQK IQ4_XS and UQK Q5_1 are registered");
        ck(LF::first_missing_row(ldA).empty(), "all rows registered: first_missing_row is empty for the IQ3_XXS + Q4_K toy model");
        ck(has(LF::first_missing_row(ldB), "Q8_K"), "all rows registered: the Q8_K (15) expert tensor still has no row");
        const std::string pc = write_toy(tmp, "toy-q2_0-q5k.gguf", 42, 13);
        qwen4::Qwen4Loader ldC;
        ck(ldC.open({pc}, &why), "the toy GGUF (Q2_0 trunk experts, Q5_K MTP experts) opens (" + why + ")");
        ck(LF::first_missing_row(ldC).empty(), "all rows registered: first_missing_row is empty for the Q2_0 (42) + Q5_K (13) toy model");
    }
    ck(IQ::register_all(stderr, nullptr) == 6 && SL::find_fmt(20) != nullptr, "register_all a second time: the 6 IQ rows are replaced, no new UQK row, IQ4_NL stays");

    // ---- 3. q8k prep ----
    {
        const int k = 1024;
        std::vector<float> x((size_t) k);
        IQ::Lcg g(99);
        for (auto& v : x) v = 3.0f * g.unit();
        for (int i = 0; i < 256; ++i) x[(size_t) i] = 0.0f;   // block 0 is all zero: d = 0
        const one_cpu_fmt* f = SL::find_fmt(18);
        std::vector<uint8_t> a(f->act_bytes(f, k)), r(a.size());
        f->prep(f, x.data(), k, a.data());
        ref_q8k(x.data(), r.data(), k);
        bool eq = true;
        for (int b = 0; b < k / 256; ++b) eq = eq && std::memcmp(a.data() + (size_t) b * 292, r.data() + (size_t) b * 292, 4 + 256) == 0;
        ck(f->act_bytes(f, k) == (size_t) (k / 256) * 292 && eq, "q8k_prep: 292 bytes per 256 values; d and qs equal ggml quantize_row_q8_K_ref (4 blocks, one all zero)");
        std::vector<uint8_t> pb(a.size(), 0xEE);
        f->prep_blocks(f, x.data() + 256, 1, 3, pb.data(), k);   // x at block 1, blocks [1, 3)
        ck(std::memcmp(pb.data() + 292, a.data() + 292, 2 * 292) == 0 && (uint8_t) pb[0] == 0xEE && (uint8_t) pb[3 * 292] == 0xEE, "q8k_prep_blocks: blocks [1, 3) at their place, the others untouched, the same bytes as prep");
    }

    // ---- 2b. the self checks ----
    for (int t : {16, 17, 18, 20, 21, 22, 29}) {
        const one_cpu_fmt* f = SL::find_fmt(t);
        ck(f != nullptr && f->self_check != nullptr && f->self_check() == 0 && std::strcmp(f->name, IQ::type_name(t)) == 0, std::string("self check (F-LANE-PARITY) of the row ") + IQ::type_name(t) + " passes");
    }
    {   // the check must be able to fail: a row with a wrong offset in rows() is found
        one_cpu_fmt bad = IQ::iq_fmt_base(18);
        bad.rows = [](const one_cpu_fmt* f, const one_mat* m, int r0, int r1, const float* const* x, const void* const* xs, int n, float* const* y) {
            one_mat m2 = *m; m2.w += m->row_stride;   // reads one row too far
            IQ::iq_rows(f, &m2, r0, r1, x, xs, n, y);
        };
        bad.gu_fused = nullptr;
        // the check function takes the type only; run the same comparison here: the bad row must differ from the kernel
        const int k = 512, R = 4;
        std::vector<uint8_t> w((size_t) (R + 1) * 2 * 98 + 64);
        IQ::make_weight_blocks(18, (R + 1) * 2, 5, w.data());
        std::vector<float> x((size_t) k);
        IQ::Lcg g(3);
        for (auto& v : x) v = g.unit();
        Prep p = prep_of(18, x.data(), k);
        const void* xs[1] = { p.ptr() };
        one_mat m{w.data(), (size_t) 2 * 98, nullptr, 0, k, 1.0f, 1, nullptr};
        float good[R], wrong[R], full[R + 1];
        float* yg[1] = { good }; float* yw[1] = { wrong }; float* yf[1] = { full };
        strata::kernels::cpu::iq256x_rows(18, w.data(), (size_t) 2 * 98, k, xs, 1, yf, 0, R + 1);
        SL::find_fmt(18)->rows(SL::find_fmt(18), &m, 0, R, nullptr, xs, 1, yg);
        bad.rows(&bad, &m, 0, R, nullptr, xs, 1, yw);
        ck(std::memcmp(good, full, R * 4) == 0 && std::memcmp(wrong, full, R * 4) != 0, "mutation: a row function that reads one row too far gives other bits (the bit comparison of the check can fail)");
    }

    // ---- 1. the lane runs ----
    struct Combo { int tg, td; std::string name; };
    std::vector<Combo> combos = { {18, 18, "IQ3_XXS gate/up + IQ3_XXS down"}, {22, 22, "IQ2_S gate/up + IQ2_S down"}, {12, 12, "Q4_K gate/up + Q4_K down (UQK)"}, {23, 23, "IQ4_XS gate/up + IQ4_XS down (UQK)"},
                                  {18, 12, "IQ3_XXS gate/up + Q4_K down"}, {22, 23, "IQ2_S gate/up + IQ4_XS down"}, {18, 20, "IQ3_XXS gate/up + IQ4_NL down (Q8_0 input)"} };
    const char* pair_env = std::getenv("QWEN4_DQ_PAIR_LIST");
    const std::string pair_path = (pair_env != nullptr && *pair_env != '\0') ? std::string(pair_env) : (src + "/../tests/one/data/qwen4_pilot_pairs.txt");
    int n_pilot = 0;
    {
        std::ifstream pf(pair_path);
        std::string line;
        while (std::getline(pf, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            int tg = -1, td = -1;
            std::string lbl;
            if (iss >> tg >> td >> lbl) { combos.push_back({tg, td, lbl + " (pilot)"}); ++n_pilot; }
        }
    }
    ck(n_pilot == 11, "pilot pair list (" + pair_path + ") holds the 11 distinct (gate/up, down) pairs of both pilot headers, got " + std::to_string(n_pilot));
    const Shape shapes[] = { {512, 256}, {2048, 512} };
    const int thread_counts[] = { 1, 4, 6, 12 };
    const int NT = 3;
    for (const Shape& sh : shapes) {
        for (const Combo& c : combos) {
            const int idg = LF::row_id_of_type(c.tg), idd = LF::row_id_of_type(c.td);
            const std::string tag = c.name + " [" + std::to_string(sh.inter) + " x " + std::to_string(sh.hidden) + "]";
            ck(idg >= 0 && idd >= 0 && SL::find_fmt(idg) != nullptr && SL::find_fmt(idd) != nullptr, tag + ": lane format row found");
            if (idg < 0 || idd < 0 || SL::find_fmt(idg) == nullptr || SL::find_fmt(idd) == nullptr) continue;
            // memory: gate | up | down, and the variant up | gate | down
            auto make = [&](int type, int rows, int k, uint64_t seed) {
                Mat m;
                m.k = k; m.rows = rows;
                m.rs = (size_t) (k / bvals(type)) * (size_t) bbytes(type);
                m.buf.assign(m.rs * (size_t) rows + 64, 0);
                make_blocks(type, rows * (k / bvals(type)), seed, m.buf.data());
                return m;
            };
            Mat gate = make(c.tg, sh.inter, sh.hidden, 1000u + (uint64_t) c.tg + (uint64_t) sh.hidden);
            Mat up = make(c.tg, sh.inter, sh.hidden, 2000u + (uint64_t) c.tg + (uint64_t) sh.hidden);
            Mat down = make(c.td, sh.hidden, sh.inter, 3000u + (uint64_t) c.td + (uint64_t) sh.hidden);
            // one buffer: gate then up (up after gate), and the swapped order
            Mat both_a, both_b;
            both_a.buf.assign(gate.buf.size() + up.buf.size(), 0);
            std::memcpy(both_a.buf.data(), gate.buf.data(), gate.rs * (size_t) gate.rows);
            std::memcpy(both_a.buf.data() + gate.rs * (size_t) gate.rows, up.buf.data(), up.rs * (size_t) up.rows);
            both_b.buf = both_a.buf;
            std::memcpy(both_b.buf.data(), up.buf.data(), up.rs * (size_t) up.rows);
            std::memcpy(both_b.buf.data() + up.rs * (size_t) up.rows, gate.buf.data(), gate.rs * (size_t) gate.rows);
            Mat ga = gate, ua = up, gb = gate, ub = up;
            ga.buf = both_a.buf; ga.off = 0;
            ua.buf = both_a.buf; ua.off = gate.rs * (size_t) gate.rows;
            gb.buf = both_b.buf; gb.off = up.rs * (size_t) up.rows;
            ub.buf = both_b.buf; ub.off = 0;
            std::vector<float> x((size_t) NT * sh.hidden);
            IQ::Lcg g(555u + (uint64_t) sh.hidden);
            for (auto& v : x) v = g.unit();
            const std::vector<double> ref = ref_pipeline(c.tg, c.td, idg, idd, ga, ua, down, x, NT, sh.hidden, sh.inter);
            const std::vector<float> y0 = run_lane(1, idg, idd, ga, ua, down, x, NT, sh.hidden, sh.inter, 16, 32);
            ck(y0.size() == ref.size(), tag + ": the lane job is accepted");
            if (y0.size() != ref.size()) continue;
            const double e = rel_l2(y0, ref);
            ck(e < 1e-3, tag + ": relative L2 error to the scalar reference " + [&] { char b[40]; std::snprintf(b, sizeof b, "%.2e", e); return std::string(b); }() + " < 1e-3");
            bool det = true;
            for (int th : thread_counts) {
                for (int plan = 0; plan < 2; ++plan) {
                    const std::vector<float> y = run_lane(th, idg, idd, ga, ua, down, x, NT, sh.hidden, sh.inter, plan == 0 ? 16 : 256, plan == 0 ? 32 : 128);
                    det = det && y.size() == y0.size() && std::memcmp(y.data(), y0.data(), y0.size() * 4) == 0;
                }
            }
            ck(det, tag + ": the bits equal at 1, 4, 6 and 12 threads and at two job plans (row bands of 16/32 and of 256/128)");
            const std::vector<float> yb = run_lane(4, idg, idd, gb, ub, down, x, NT, sh.hidden, sh.inter, 16, 32);
            const double eb = yb.size() == ref.size() ? rel_l2(yb, ref) : 1.0;
            ck(eb < 1e-3, tag + ": up matrix before the gate matrix in memory (the fallback of the fused form): error < 1e-3");
        }
    }
#ifdef QWEN4_DQ_STANDALONE
    {   // the gather variant of the kernels gives the same bits (every variant computes the same bits, iq_avx2.hpp)
        const int k = 512, R = 5;
        std::vector<uint8_t> w((size_t) R * 2 * 98 + 64);
        IQ::make_weight_blocks(18, R * 2, 11, w.data());
        std::vector<float> x((size_t) 2 * k);
        IQ::Lcg g(8);
        for (auto& v : x) v = g.unit();
        Prep p0 = prep_of(18, x.data(), k), p1 = prep_of(18, x.data() + k, k);
        const void* xs[2] = { p0.ptr(), p1.ptr() };
        float a[2][R], b[2][R];
        float* ya[2] = { a[0], a[1] }; float* yb[2] = { b[0], b[1] };
        g_gather = 0; strata::kernels::cpu::iq256x_rows(18, w.data(), 2 * 98, k, xs, 2, ya, 0, R);
        g_gather = 1; strata::kernels::cpu::iq256x_rows(18, w.data(), 2 * 98, k, xs, 2, yb, 0, R);
        g_gather = 0;
        ck(std::memcmp(a, b, sizeof a) == 0, "IQ3_XXS rows: the gathered decode (STRATA_IQ256_GATHER=1) and the scalar decode give the same bits");
    }

#endif

    // ---- 5. init_pool ----
    {
        strata_oc_facts pc;
        strata_oc_facts_init(&pc);
        strata_oc_set(&pc, "pc.cpu.core_kind.cpu_core.cpus", "0-11");
        strata_oc_set(&pc, "pc.cpu.threads", "22");
        const auto pcores = [](const strata_oc_facts* f) { return ::strata::one::one_cpu_list(SL::pcore_text(f)); };
        const std::vector<int> l = pcores(&pc);
        ck(l.size() == 12 && l.front() == 0 && l.back() == 11, "pcore_text reads pc.cpu.core_kind.cpu_core.cpus (0-11 gives 12 CPUs)");
        ck(SL::default_threads(&pc, l.size()) == 12, "default_threads: the P-cores (12) when pc.cpu.threads (22) is larger");
        strata_oc_set(&pc, "pc.cpu.threads", "8");
        ck(SL::default_threads(&pc, l.size()) == 8, "default_threads: at most pc.cpu.threads (8)");
        strata_oc_facts pc2;
        strata_oc_facts_init(&pc2);
        strata_oc_set(&pc2, "pc.machine.cpu.core_kinds.cpu_core.cpus", "2,4,6");
        strata_oc_set(&pc2, "pc.cpu.threads", "10");
        ck(pcores(&pc2) == std::vector<int>({2, 4, 6}), "pcore_text reads the second key pc.machine.cpu.core_kinds.cpu_core.cpus (a comma list)");
        ck(pcores(nullptr).empty() && SL::default_threads(nullptr, 0) >= 2, "no pc facts: an empty list and the core rule for the thread count");
        ck(SL::default_threads(&pc2, 0) == SL::default_threads(10), "no P-core list: the core rule SL::default_threads(pc.cpu.threads)");
        strata_oc_set(&pc, "pc.cpu.core_kind.cpu_core.cpus", "0-3");
        strata_oc_set(&pc, "pc.cpu.threads", "4");
        std::string err;
        const int rc = run_child([&] { SL::Lane* l2 = SL::init_pool(&pc, pcores(&pc), stderr); std::fprintf(stderr, "[test] lane threads %d\n", l2->threads()); }, &err);
        ck(rc == 0 && has(err, "\"threads\":4,\"pcores\":4,\"pinned\":1") && has(err, "[test] lane threads 4"), "init_pool: a lane of 4 threads pinned to the 4 P-cores of the facts: " + err.substr(0, 90));
        ::setenv("STRATA_ONE_LANE_THREADS", "3", 1);
        const int rc2 = run_child([&] { SL::Lane* l2 = SL::init_pool(&pc, pcores(&pc), stderr); std::fprintf(stderr, "[test] lane threads %d\n", l2->threads()); }, &err);
        ::unsetenv("STRATA_ONE_LANE_THREADS");
        ck(rc2 == 0 && has(err, "[test] lane threads 3"), "init_pool: STRATA_ONE_LANE_THREADS=3 wins over the default count");
        strata_oc_facts_free(&pc);
        strata_oc_facts_free(&pc2);
    }

    // ---- 6. no model value, no PC value in the header ----
    {
        const std::string s = slurp(src + "/qwen4/qwen4_lane_fmts.hpp");
        const char* bad[] = { "qwen4exp", "2048", "4096", "8192", "9216", "12288", "248320", "10000019", "msi-stealth", "sm_count", "blk.40", "52 GiB", "57.71" };
        bool clean = !s.empty();
        for (const char* b : bad) if (has(s, b)) { clean = false; std::printf("     qwen4_lane_fmts.hpp holds the literal %s\n", b); }
        ck(clean, "qwen4_lane_fmts.hpp holds no model name, no model size and no PC value");
    }

    std::printf(g_fail == 0 ? "ALL PASS\n" : "FAILED %d\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
