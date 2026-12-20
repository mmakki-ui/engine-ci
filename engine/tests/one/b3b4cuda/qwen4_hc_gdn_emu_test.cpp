// qwen4_hc_gdn_emu_test.cpp - U-B3b-4 desk test, no CUDA device and no nvcc. ASD-STE100.
// run_emu.sh compiles the REAL kernel text of src/qwen4/qwen4_hc.cu (each <<<>>> launch becomes a call of the thread emulator) and cuts the REAL GDN conv kernel text
// out of src/kernels/cuda/verify_kernels.cu (gdn_conv_l2_body and gdn_conv_l2_multi_kernel). Checks:
//   1. hc_read (run-time hidden, hc, low_rank) equals the double oracle (hc_oracle.hpp) for TWO geometries that are not the compiled one (tolerance 2e-4); mixed and inject.
//   2. hc_read with n_tok = T equals T one-token calls BIT FOR BIT.
//   3. hc_read without w_inject (the final mixer) gives the same mixed and writes no inject.
//   4. hc_write equals the oracle; a zero injection is a plain residual add (2 sigmoid(0) = 1).
//   5. The GDN conv + L2 kernel run in chunks of at most kVerifyMaxT tokens (the loop of gdn_conv_l2_multi in verify_kernels.cu, with gdn_chunk) gives the SAME BITS as ONE launch
//      of all the tokens (the old call that exited for n_tok > kVerifyMaxT), for n_tok = 1, kVerifyMaxT, kVerifyMaxT + 1, 2 x kVerifyMaxT + 3.
//   6. The chunks cover the window: t0 values ascend, each n is in 1 .. kVerifyMaxT, the sum is n_tok.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "cuda_runtime.h"
#include "hc_oracle.hpp"
#include "qwen4/qwen4_trunk.cuh"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/verify_kernels.hpp"

// the kernel text of verify_kernels.cu
namespace {
constexpr int S = 128;
#include "gdn_conv_kernel.inc"
}  // namespace

namespace {
int g_fail = 0;
void ck(bool ok, const std::string& what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str()); if (!ok) ++g_fail; }
uint32_t g_rng = 4242;
float frand() { g_rng = g_rng * 1664525u + 1013904223u; return ((float) ((g_rng >> 8) & 0xffff) / 65535.0f) * 2.0f - 1.0f; }
std::string g3(double v) { char b[32]; std::snprintf(b, sizeof b, "%.3g", v); return b; }
bool finite_all(const std::vector<float>& v) { for (float x : v) if (!std::isfinite(x)) return false; return true; }
bool same(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0; }

struct Geo { int hidden, hc, lr, T; };

void test_hc(const Geo& g) {
    const int dim = g.hc * g.hidden;
    std::vector<float> R((size_t) g.T * dim), wn((size_t) dim);
    std::vector<uint16_t> wd((size_t) g.lr * dim), wu((size_t) dim * g.lr), wi((size_t) g.hc * dim);
    for (auto& x : R) x = frand() * 2.0f;
    for (auto& x : wn) x = 0.5f + std::fabs(frand());
    for (auto& x : wd) x = hc_oracle::f_to_bf16(frand() * 0.3f);
    for (auto& x : wu) x = hc_oracle::f_to_bf16(frand() * 0.8f);
    for (auto& x : wi) x = hc_oracle::f_to_bf16(frand() * 0.3f);
    const float eps = 1e-6f;
    const std::string tag = "hidden " + std::to_string(g.hidden) + ", hc " + std::to_string(g.hc) + ", low_rank " + std::to_string(g.lr);
    std::vector<float> xn((size_t) g.T * dim), lo((size_t) g.T * g.lr), mixed((size_t) g.T * g.hidden), inj((size_t) g.T * g.hc);
    qwen4::HcArgs a;
    a.n_tok = g.T; a.hidden = g.hidden; a.hc = g.hc; a.low_rank = g.lr; a.eps = eps;
    a.R = R.data(); a.w_norm = wn.data(); a.w_down = wd.data(); a.w_up = wu.data(); a.w_inject = wi.data();
    a.xn = xn.data(); a.lo = lo.data(); a.mixed = mixed.data(); a.inject = inj.data();
    qwen4::hc_read(a, nullptr);
    double worst = 0;
    for (int t = 0; t < g.T; ++t) {
        std::vector<double> om, oi;
        hc_oracle::read_one(R.data() + (size_t) t * dim, wn.data(), wd.data(), wu.data(), wi.data(), eps, g.hidden, g.hc, g.lr, om, oi);
        for (int d = 0; d < g.hidden; ++d) worst = std::fmax(worst, std::fabs(om[(size_t) d] - mixed[(size_t) t * g.hidden + d]) / (1.0 + std::fabs(om[(size_t) d])));
        for (int c = 0; c < g.hc; ++c) worst = std::fmax(worst, std::fabs(oi[(size_t) c] - inj[(size_t) t * g.hc + c]) / (1.0 + std::fabs(oi[(size_t) c])));
    }
    ck(finite_all(mixed) && finite_all(inj) && worst < 2e-4, "hc_read equals the double oracle (" + tag + ", T " + std::to_string(g.T) + "), worst relative error " + g3(worst));
    // 2. T single-token calls give the same bits
    std::vector<float> mixed1((size_t) g.T * g.hidden), inj1((size_t) g.T * g.hc);
    for (int t = 0; t < g.T; ++t) {
        std::vector<float> xn1((size_t) dim), lo1((size_t) g.lr);
        qwen4::HcArgs b = a;
        b.n_tok = 1; b.R = R.data() + (size_t) t * dim; b.xn = xn1.data(); b.lo = lo1.data(); b.mixed = mixed1.data() + (size_t) t * g.hidden; b.inject = inj1.data() + (size_t) t * g.hc;
        qwen4::hc_read(b, nullptr);
    }
    ck(same(mixed, mixed1) && same(inj, inj1), "hc_read of T tokens = T one-token calls, bit for bit (" + tag + ")");
    // 3. no w_inject
    std::vector<float> mixed2((size_t) g.T * g.hidden), inj2((size_t) g.T * g.hc, -7.0f);
    qwen4::HcArgs c = a;
    c.w_inject = nullptr; c.mixed = mixed2.data(); c.inject = inj2.data();
    qwen4::hc_read(c, nullptr);
    bool untouched = true;
    for (float v : inj2) untouched = untouched && v == -7.0f;
    ck(same(mixed, mixed2) && untouched, "hc_read without w_inject: the same mixed, inject untouched (" + tag + ")");
    // 4. write
    std::vector<float> bo((size_t) g.T * g.hidden), Rw = R;
    for (auto& x : bo) x = frand();
    qwen4::hc_write(Rw.data(), bo.data(), inj.data(), g.T, g.hidden, g.hc, nullptr);
    double wworst = 0;
    for (int t = 0; t < g.T; ++t) {
        std::vector<double> Rd(R.begin() + (size_t) t * dim, R.begin() + (size_t) (t + 1) * dim);
        hc_oracle::write_one(Rd.data(), bo.data() + (size_t) t * g.hidden, inj.data() + (size_t) t * g.hc, g.hidden, g.hc);
        for (int i = 0; i < dim; ++i) wworst = std::fmax(wworst, std::fabs(Rd[(size_t) i] - Rw[(size_t) t * dim + i]));
    }
    ck(finite_all(Rw) && wworst < 1e-5, "hc_write equals the oracle (" + tag + "), worst abs error " + g3(wworst));
    std::vector<float> zero((size_t) g.T * g.hc, 0.0f), Rz = R;
    qwen4::hc_write(Rz.data(), bo.data(), zero.data(), g.T, g.hidden, g.hc, nullptr);
    bool plain = true;
    for (int t = 0; t < g.T; ++t) for (int cc = 0; cc < g.hc; ++cc) for (int d = 0; d < g.hidden; ++d) {
        const size_t i = ((size_t) t * g.hc + cc) * g.hidden + d;
        plain = plain && Rz[i] == R[i] + bo[(size_t) t * g.hidden + d];
    }
    ck(plain, "hc_write with a zero injection is the plain residual add (" + tag + ")");
}

// U-B3b-4 fix turn 1: the three elementwise kernels of the hook bodies (gate_mul_f32, row_sigmoid_scale_f32, swiglu_f32) against a double oracle, on shapes whose rows are NOT contiguous
// (the gate of a head is the second half of a 2 x key_length row: ldg = 2 x cols) and a column count that is not a multiple of the block (cols = 37, 130).
void test_elementwise() {
    for (const int cols : {37, 130}) {
        const int rows = 5, ldy = cols + 3, ldg = 2 * cols;
        std::vector<float> y((size_t) rows * ldy), g((size_t) rows * ldg), y0;
        for (auto& v : y) v = frand() * 3.0f;
        for (auto& v : g) v = frand() * 6.0f;
        y0 = y;
        qwen4::gate_mul_f32(y.data(), ldy, g.data(), ldg, rows, cols, nullptr);
        double worst = 0; bool pad_ok = true;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const double want = (double) y0[(size_t) r * ldy + c] / (1.0 + std::exp(-(double) g[(size_t) r * ldg + c]));
                worst = std::fmax(worst, std::fabs(want - (double) y[(size_t) r * ldy + c]));
            }
            for (int c = cols; c < ldy; ++c) pad_ok = pad_ok && y[(size_t) r * ldy + c] == y0[(size_t) r * ldy + c];
        }
        ck(worst < 1e-5 && pad_ok, "gate_mul_f32: y *= sigmoid(g) with strided rows, cols " + std::to_string(cols) + ", the padding is untouched (worst " + g3(worst) + ")");
        std::vector<float> a((size_t) rows * cols), a0, s(rows);
        for (auto& v : a) v = frand() * 2.0f;
        for (auto& v : s) v = frand() * 4.0f;
        a0 = a;
        qwen4::row_sigmoid_scale_f32(a.data(), cols, s.data(), rows, nullptr);
        worst = 0;
        for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c) worst = std::fmax(worst, std::fabs((double) a0[(size_t) r * cols + c] / (1.0 + std::exp(-(double) s[r])) - (double) a[(size_t) r * cols + c]));
        ck(worst < 1e-5, "row_sigmoid_scale_f32: row r scaled by sigmoid(s[r]), cols " + std::to_string(cols) + " (worst " + g3(worst) + ")");
        const int64_t n = (int64_t) rows * cols + 11;
        std::vector<float> sg((size_t) n), su((size_t) n), so((size_t) n);
        for (auto& v : sg) v = frand() * 5.0f;
        for (auto& v : su) v = frand() * 2.0f;
        qwen4::swiglu_f32(sg.data(), su.data(), so.data(), n, nullptr);
        worst = 0;
        for (int64_t i = 0; i < n; ++i) worst = std::fmax(worst, std::fabs((double) sg[(size_t) i] / (1.0 + std::exp(-(double) sg[(size_t) i])) * (double) su[(size_t) i] - (double) so[(size_t) i]));
        ck(worst < 1e-5, "swiglu_f32: silu(g) x u over " + std::to_string((long long) n) + " values (worst " + g3(worst) + ")");
    }
    // U-B3c-2 fix turn 3 (R23): the mark of the PLE row upload launches and returns (the kernel has no work and no buffer)
    qwen4::ple_rows_h2d_mark(nullptr);
    ck(true, "ple_rows_h2d_mark: the mark kernel launches on the emulator");
}

// U-B3b-5: the three kernels of the MTP block (rms_norm_streams_f32, mtp_concat_f32, argmax_rows_f32) against a double oracle / an exact layout.
void test_mtp_kernels() {
    for (const int width : {37, 130}) {   // not a multiple of the block
        const int rows = 3, streams = 4;
        std::vector<float> x((size_t) rows * streams * width), gamma((size_t) streams * width), out(x.size());
        for (auto& v : x) v = frand() * 3.0f;
        for (auto& v : gamma) v = 0.5f + std::fabs(frand());
        qwen4::rms_norm_streams_f32(x.data(), gamma.data(), out.data(), rows, streams, width, 1e-6f, nullptr);
        double worst = 0;
        for (int r = 0; r < rows; ++r) for (int c = 0; c < streams; ++c) {
            const float* xr = &x[((size_t) r * streams + c) * width];
            double ss = 0;
            for (int d = 0; d < width; ++d) ss += (double) xr[d] * xr[d];
            const double rs = 1.0 / std::sqrt(ss / width + 1e-6);
            for (int d = 0; d < width; ++d) worst = std::fmax(worst, std::fabs((double) xr[d] * rs * (double) gamma[(size_t) c * width + d] - (double) out[((size_t) r * streams + c) * width + d]));
        }
        ck(worst < 1e-5, "rms_norm_streams_f32: each (row, stream) normed with its own weights, width " + std::to_string(width) + " (worst " + g3(worst) + ")");
        std::vector<float> one(x.size()), plain(x.size());
        qwen4::rms_norm_streams_f32(x.data(), gamma.data(), one.data(), rows * streams, 1, width, 1e-6f, nullptr);   // streams = 1: the plain row norm, the weights of the first stream only
        bool ok = true;
        for (int r = 0; r < rows * streams; ++r) {
            double ss = 0;
            for (int d = 0; d < width; ++d) ss += (double) x[(size_t) r * width + d] * x[(size_t) r * width + d];
            const double rs = 1.0 / std::sqrt(ss / width + 1e-6);
            for (int d = 0; d < width; ++d) ok = ok && std::fabs((double) x[(size_t) r * width + d] * rs * (double) gamma[d] - (double) one[(size_t) r * width + d]) < 1e-5;
        }
        ck(ok, "rms_norm_streams_f32: streams = 1 is the plain row RMSNorm, width " + std::to_string(width));
    }
    {
        const int rows = 3, streams = 4, hidden = 130;
        std::vector<float> e((size_t) rows * hidden), hn((size_t) rows * streams * hidden), out((size_t) rows * streams * 2 * hidden, -1.0f);
        for (auto& v : e) v = frand();
        for (auto& v : hn) v = frand();
        qwen4::mtp_concat_f32(e.data(), hn.data(), out.data(), rows, streams, hidden, nullptr);
        bool ok = true;
        for (int r = 0; r < rows; ++r) for (int c = 0; c < streams; ++c) for (int d = 0; d < hidden; ++d) {
            const float* o = &out[((size_t) r * streams + c) * 2 * hidden];
            ok = ok && o[d] == e[(size_t) r * hidden + d] && o[hidden + d] == hn[((size_t) r * streams + c) * hidden + d];
        }
        ck(ok, "mtp_concat_f32: row (r, c) = [ e[r] | hn[r, c] ], bit for bit");
    }
    {
        const int rows = 5, cols = 1000;   // more columns than threads: the strided loop and the tie rule
        std::vector<float> x((size_t) rows * cols);
        for (auto& v : x) v = frand();
        x[(size_t) 0 * cols + 700] = 9.0f; x[(size_t) 0 * cols + 301] = 9.0f; x[(size_t) 0 * cols + 999] = 9.0f;   // a tie: the lowest index wins (301)
        x[(size_t) 1 * cols + 5] = 7.0f;
        x[(size_t) 2 * cols + 257] = 8.0f; x[(size_t) 2 * cols + 1] = std::nanf("");   // a NaN never wins
        for (int i = 0; i < cols; ++i) x[(size_t) 3 * cols + i] = -INFINITY;               // no value above -inf: 0
        std::vector<int32_t> got(rows, -1);
        qwen4::argmax_rows_f32(x.data(), rows, cols, got.data(), nullptr);
        int want4 = 0;
        for (int i = 1; i < cols; ++i) if (x[(size_t) 4 * cols + i] > x[(size_t) 4 * cols + want4]) want4 = i;
        ck(got[0] == 301 && got[1] == 5 && got[2] == 257 && got[3] == 0 && got[4] == want4, "argmax_rows_f32: the largest value, a tie to the lowest index, a NaN never wins, a row of -inf gives 0 (got " + std::to_string(got[0]) + " " + std::to_string(got[1]) + " " + std::to_string(got[2]) + " " + std::to_string(got[3]) + " " + std::to_string(got[4]) + ")");
    }
}

// Unit Q4-ONE-RUN: the F32 matmul of the router (ffn_gate_inp of the GSQ-RCO file is F32) against a double oracle; T tokens = T one-token calls, bit for bit.
void test_f32_matmul() {
    for (const int n_in : {37, 515}) {   // below and above the threads of a block, not a multiple of it
        const int n_out = 6, T = 3;
        std::vector<float> w((size_t) n_out * n_in), x((size_t) T * n_in), y((size_t) T * n_out, -9.0f), y1((size_t) T * n_out, -9.0f);
        for (auto& v : w) v = frand();
        for (auto& v : x) v = frand() * 2.0f;
        qwen4::f32_matmul(w.data(), x.data(), y.data(), n_in, n_out, T, nullptr);
        double worst = 0;
        for (int t = 0; t < T; ++t) for (int o = 0; o < n_out; ++o) {
            double s = 0;
            for (int i = 0; i < n_in; ++i) s += (double) w[(size_t) o * n_in + i] * (double) x[(size_t) t * n_in + i];
            worst = std::fmax(worst, std::fabs(s - (double) y[(size_t) t * n_out + o]) / (1.0 + std::fabs(s)));
        }
        for (int t = 0; t < T; ++t) qwen4::f32_matmul(w.data(), x.data() + (size_t) t * n_in, y1.data() + (size_t) t * n_out, n_in, n_out, 1, nullptr);
        ck(finite_all(y) && worst < 1e-5 && same(y, y1), "f32_matmul: y[t, o] = w[o] . x[t], T tokens = T one-token calls, n_in " + std::to_string(n_in) + " (worst " + g3(worst) + ")");
    }
}

// Unit U-GGUF-TYPES: the F16 matmul (qwen4_hc.cu) against a double oracle; T tokens = T one-token calls, bit for bit.
void test_f16_matmul() {
    for (const int n_in : {37, 515}) {
        const int n_out = 6, T = 3;
        std::vector<uint16_t> w((size_t) n_out * n_in);
        std::vector<float> x((size_t) T * n_in), y((size_t) T * n_out, -9.0f), y1((size_t) T * n_out, -9.0f);
        for (auto& v : w) v = strata::kernels::f16_from_f32(frand());
        for (auto& v : x) v = frand() * 2.0f;
        qwen4::f16_matmul(w.data(), x.data(), y.data(), n_in, n_out, T, nullptr);
        double worst = 0;
        for (int t = 0; t < T; ++t) for (int o = 0; o < n_out; ++o) {
            double s = 0;
            for (int i = 0; i < n_in; ++i) s += (double) strata::kernels::f32_from_f16(w[(size_t) o * n_in + i]) * (double) x[(size_t) t * n_in + i];
            worst = std::fmax(worst, std::fabs(s - (double) y[(size_t) t * n_out + o]) / (1.0 + std::fabs(s)));
        }
        for (int t = 0; t < T; ++t) qwen4::f16_matmul(w.data(), x.data() + (size_t) t * n_in, y1.data() + (size_t) t * n_out, n_in, n_out, 1, nullptr);
        ck(finite_all(y) && worst < 1e-5 && same(y, y1), "f16_matmul: y[t, o] = w[o] . x[t], T tokens = T one-token calls, n_in " + std::to_string(n_in) + " (worst " + g3(worst) + ")");
    }
}

void test_chunks() {
    namespace K = strata::kernels;
    const int KM = K::kVerifyMaxT;
    bool cover = true;
    for (int n : {1, KM - 1, KM, KM + 1, 2 * KM, 2 * KM + 3, 5 * KM + 1}) {
        int sum = 0, next = 0;
        for (int i = 0; i < K::gdn_chunk_count(n); ++i) {
            const K::GdnChunk c = K::gdn_chunk(n, i);
            cover = cover && c.t0 == next && c.n >= 1 && c.n <= KM;
            next += c.n; sum += c.n;
        }
        cover = cover && sum == n && K::gdn_chunk_count(n) == (n + KM - 1) / KM;
    }
    cover = cover && K::gdn_chunk_count(0) == 0;
    ck(cover, "gdn_chunk: the chunks cover the window in order, each of 1 .. kVerifyMaxT = " + std::to_string(KM) + " tokens");

    const int C = 3 * S, QK = 2;   // 3 blocks of S channels; the first QK blocks are the q and k heads (L2 norm)
    for (int n : {1, KM, KM + 1, 2 * KM + 3}) {
        std::vector<float> hist((size_t) C * 3), qkv((size_t) n * C), w((size_t) C * 4);
        for (auto& x : hist) x = frand();
        for (auto& x : qkv) x = frand();
        for (auto& x : w) x = frand();
        const float eps = 1e-6f;
        std::vector<float> h_one((size_t) n * C, 0.0f), h_chunk((size_t) n * C, 0.0f);
        // ONE launch of all n tokens: what the old code did for n <= kVerifyMaxT (and refused above)
        {
            std::vector<float> hs = hist;
            SHIM_LAUNCH(gdn_conv_l2_multi_kernel, dim3((unsigned) (C / S), (unsigned) n), S, hs.data(), qkv.data(), w.data(), h_one.data(), C, QK, eps, 0, false);
        }
        // the chunk loop of gdn_conv_l2_multi (verify_kernels.cu)
        {
            std::vector<float> hs = hist;
            for (int i = 0; i < K::gdn_chunk_count(n); ++i) {
                const K::GdnChunk c = K::gdn_chunk(n, i);
                SHIM_LAUNCH(gdn_conv_l2_multi_kernel, dim3((unsigned) (C / S), (unsigned) c.n), S, hs.data(), qkv.data(), w.data(), h_chunk.data(), C, QK, eps, 0 + c.t0, false);
            }
        }
        ck(same(h_one, h_chunk), "GDN conv + L2, " + std::to_string(n) + " tokens: chunks of kVerifyMaxT give the bits of one launch");
        // a CPU oracle of the conv: window [hist(3) | x_0 .. x_t], SiLU, L2 over the head of S channels for the q and k blocks
        double worst = 0;
        for (int t = 0; t < n; ++t) {
            std::vector<double> y((size_t) C);
            for (int c = 0; c < C; ++c) {
                double win[4];
                for (int j = 0; j < 4; ++j) { const int src = t + j; win[j] = src < 3 ? hist[(size_t) c * 3 + src] : qkv[(size_t) (src - 3) * C + c]; }
                double sum = 0;
                for (int j = 0; j < 4; ++j) sum += win[j] * w[(size_t) c * 4 + j];
                y[(size_t) c] = sum / (1.0 + std::exp(-sum));
            }
            for (int b = 0; b < C / S; ++b) {
                double ss = 0;
                if (b < QK) { for (int i = 0; i < S; ++i) ss += y[(size_t) (b * S + i)] * y[(size_t) (b * S + i)]; ss = 1.0 / std::sqrt(ss + eps); } else ss = 1.0;
                for (int i = 0; i < S; ++i) worst = std::fmax(worst, std::fabs(y[(size_t) (b * S + i)] * ss - h_chunk[(size_t) t * C + b * S + i]));
            }
        }
        ck(finite_all(h_chunk) && worst < 1e-4, "GDN conv + L2, " + std::to_string(n) + " tokens: equals the double oracle, worst abs error " + g3(worst));
    }
}
}  // namespace

int main() {
    test_hc(Geo{24, 3, 5, 3});
    test_hc(Geo{40, 4, 7, 2});
    test_elementwise();
    test_chunks();
    test_mtp_kernels();
    test_f32_matmul();
    test_f16_matmul();
    std::printf("%s\n", g_fail == 0 ? "ALL PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
