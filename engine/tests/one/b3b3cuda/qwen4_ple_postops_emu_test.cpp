// qwen4_ple_postops_emu_test.cpp - U-B3b-3 desk test of the RUN-TIME PLE postops (native_ple_postops.cu), with no CUDA device and no nvcc.
// run_emu.sh turns the launches of the REAL kernel files (native_gr_norm.cu, native_ple_postops.cu, and the frozen backup of the old native_ple_postops.cu) into calls of
// the thread emulator in cuda_runtime.h, compiles them with g++ and links them into this program. So the arithmetic text under test is the text of the .cu files.
// Checks, for three geometries (two that are not the compiled one, and the compiled one through the legacy overload without a geometry):
//   1. native_ple_postops (one token) equals a double-precision CPU oracle of the build_ple formula (tolerance 1e-4).
//   2. native_ple_postops_batch_snap (T tokens) equals T single-token calls with the history advanced after each: the result rows, every snapshot snap[t] (T x history_len x D)
//      and the final history, BIT FOR BIT (the design card check of the unit, on the emulator). native_ple_postops_batch (no snapshots) gives the same result and history.
//   3. A rejected draft token: restoring the history from snap[t] and running token t + 1 again gives the bits of the first run (the roll back).
//   4. For the compiled geometry: the new file equals the OLD file (frozen backup of 7 Dec 21:30) bit for bit, for the three entry points.
//   5. native_ple_geom_valid refuses bad geometry; the launch code throws on it.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "strata/kernels/native_ple_postops.hpp"

namespace strata::kernels::old {
void native_ple_postops(const float*, const float*, const float*, const float*, const PleWeights&, const NativePlePostopsBuffers&, void*);
void native_ple_postops_batch(float*, float*, const float*, float*, const PleWeights&, float*, float*, float*, int, void*);
void native_ple_postops_batch_snap(float*, float*, const float*, float*, const PleWeights&, float*, float*, float*, int, float*, void*);
}  // namespace strata::kernels::old

namespace {
namespace K = ::strata::kernels;
int g_fail = 0;
void ck(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}
uint32_t g_rng = 99;
float frand() { g_rng = g_rng * 1664525u + 1013904223u; return ((float) ((g_rng >> 8) & 0xffff) / 65535.0f) * 2.0f - 1.0f; }
uint16_t f32_to_f16(float f) {   // round to nearest even, normal range
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u; int e = (int) ((x >> 23) & 0xffu) - 127 + 15; uint32_t m = x & 0x7fffffu;
    if (e <= 0 || e >= 31) return (uint16_t) s;
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) (s | h);
}
float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16; const int e = (h >> 10) & 31; const uint32_t m = h & 0x3ffu;
    uint32_t x;
    if (e == 0) { if (m == 0) x = s; else { float v = std::ldexp((float) m, -24); uint32_t t; std::memcpy(&t, &v, 4); x = s | t; } }
    else x = s | ((uint32_t) (e - 15 + 127) << 23) | (m << 13);
    float f; std::memcpy(&f, &x, 4); return f;
}
bool same(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0; }

struct Data {
    K::NativePleGeom g;
    int T = 0;
    size_t N = 0, H = 0, D = 0, HIST = 0, KK = 0;
    std::vector<float> key, hidden, value, history, nk, nq, nc;
    std::vector<uint16_t> taps;
    void make(const K::NativePleGeom& geom, int t) {
        g = geom; T = t;
        N = (size_t) g.n_embd; H = (size_t) g.hc; D = N * H; HIST = (size_t) g.history_len; KK = (size_t) g.conv_kernel;
        auto fill = [&](std::vector<float>& v, size_t n, float scale) { v.resize(n); for (float& x : v) x = frand() * scale; };
        fill(key, (size_t) T * D, 2.0f); fill(hidden, (size_t) T * D, 1.5f); fill(value, (size_t) T * N, 1.0f); fill(history, D * HIST, 1.0f);
        fill(nk, D, 0.5f); fill(nq, D, 0.5f); fill(nc, D, 0.5f);
        for (size_t i = 0; i < D; ++i) { nk[i] += 1.0f; nq[i] += 1.0f; nc[i] += 1.0f; }
        taps.resize(KK * D);
        for (auto& x : taps) x = f32_to_f16(frand() * 0.8f);
    }
    K::PleWeights weights() const {
        K::PleWeights w;
        w.norm_key = nk.data(); w.norm_query = nq.data(); w.norm_conv = nc.data(); w.conv1d_f16 = taps.data();
        return w;
    }
};

// the history after one more token: rows move one place older, the new normalized row comes last
void advance(std::vector<float>& hist, const float* normalized, size_t D, size_t HIST) {
    for (size_t c = 0; c < D; ++c) {
        for (size_t r = 0; r + 1 < HIST; ++r) hist[c * HIST + r] = hist[c * HIST + r + 1];
        hist[c * HIST + HIST - 1] = normalized[c];
    }
}

// ---- the oracle of build_ple (double precision) -------------------------------------------------------------------------------------------------------------------
std::vector<double> oracle_token(const Data& d, const float* key, const float* hidden, const float* value, const std::vector<float>& hist, std::vector<double>* normalized_out) {
    const size_t N = d.N, H = d.H, D = d.D, HIST = d.HIST;
    const int dil = d.g.dilation();
    auto gnorm = [&](const double* in, const float* gamma, std::vector<double>& out) {
        out.assign(D, 0.0);
        for (size_t s = 0; s < H; ++s) {
            double ss = 0;
            for (size_t i = 0; i < N; ++i) ss += in[s * N + i] * in[s * N + i];
            const double sc = 1.0 / std::sqrt(ss / (double) N + (double) d.g.rms_eps);
            for (size_t i = 0; i < N; ++i) out[s * N + i] = sc * in[s * N + i] * gamma[s * N + i];
        }
    };
    std::vector<double> kin(key, key + D), hin(hidden, hidden + D), kn, qn;
    gnorm(kin.data(), d.nk.data(), kn);
    gnorm(hin.data(), d.nq.data(), qn);
    std::vector<double> gate(H), gated(D), conv_in, out(D);
    for (size_t s = 0; s < H; ++s) {
        double sum = 0;
        for (size_t i = 0; i < N; ++i) sum += kn[s * N + i] * qn[s * N + i];
        const double sv = sum / std::sqrt((double) N);
        const double mag = std::sqrt(std::max(std::fabs(sv), 1e-6));
        const double sg = (sv > 0) - (sv < 0);
        gate[s] = 1.0 / (1.0 + std::exp(-sg * mag));
        for (size_t i = 0; i < N; ++i) gated[s * N + i] = (double) value[i] * gate[s];
    }
    gnorm(gated.data(), d.nc.data(), conv_in);
    for (size_t c = 0; c < D; ++c) {
        double sum = 0;
        for (size_t k = 0; k < d.KK; ++k) {
            const double x = k == d.KK - 1 ? conv_in[c] : (double) hist[c * HIST + (size_t) dil * k];
            sum += x * (double) f16_to_f32(d.taps[c * d.KK + k]);
        }
        const double act = sum / (1.0 + std::exp(-sum));
        out[c] = (double) hidden[c] + gated[c] + act;
    }
    if (normalized_out != nullptr) *normalized_out = conv_in;
    return out;
}

struct Run { std::vector<float> result, history, snap; };

// T single-token calls; the history advances after each; snap[t] = the history after token t
template <class Single>
Run run_single(const Data& d, Single call) {
    Run r;
    r.history = d.history;
    r.result.assign((size_t) d.T * d.D, 0.0f);
    r.snap.assign((size_t) d.T * d.HIST * d.D, 0.0f);
    std::vector<float> projected(d.D), hid(d.D), key(d.D), query(d.D), gate(d.H), gated(d.D), normalized(d.D), conv(d.D), result(d.D);
    for (int t = 0; t < d.T; ++t) {
        std::memcpy(projected.data(), d.key.data() + (size_t) t * d.D, d.D * 4);
        std::memcpy(hid.data(), d.hidden.data() + (size_t) t * d.D, d.D * 4);
        K::NativePlePostopsBuffers b{key.data(), query.data(), gate.data(), gated.data(), normalized.data(), conv.data(), result.data()};
        const K::PleWeights w = d.weights();
        call(projected.data(), hid.data(), d.value.data() + (size_t) t * d.N, r.history.data(), w, b);
        std::memcpy(r.result.data() + (size_t) t * d.D, result.data(), d.D * 4);
        advance(r.history, normalized.data(), d.D, d.HIST);
        std::memcpy(r.snap.data() + (size_t) t * d.HIST * d.D, r.history.data(), d.HIST * d.D * 4);
    }
    return r;
}

// the snapshot t of a [T, history_len, D] snapshot array as a history [D, history_len] row-fastest per channel (the layout of the history buffer: [c * HIST + r])
// (snap is written as snap[t][c * HIST + r], the same channel-major layout, so a slice is a copy)
inline std::vector<float> snap_slice(const std::vector<float>& snap, int t, const Data& d) {
    return std::vector<float>(snap.begin() + (size_t) t * d.HIST * d.D, snap.begin() + (size_t) (t + 1) * d.HIST * d.D);
}

void run_geometry(const char* name, const K::NativePleGeom& geom, int T, bool legacy_entry) {
    const std::string tag = name;
    Data d;
    d.make(geom, T);
    std::string err;
    ck(K::native_ple_geom_valid(geom, err), tag + ": the geometry is valid (n_embd " + std::to_string(geom.n_embd) + ", hc " + std::to_string(geom.hc) + ", conv kernel " +
                                                std::to_string(geom.conv_kernel) + ", history " + std::to_string(geom.history_len) + ", dilation " + std::to_string(geom.dilation()) + ")");
    void* stream = (void*) 1;
    const K::PleWeights w = d.weights();

    // 1. one token against the oracle
    const Run single = run_single(d, [&](const float* pk, const float* h, const float* v, const float* hist, const K::PleWeights& ww, const K::NativePlePostopsBuffers& b) {
        if (legacy_entry) K::native_ple_postops(pk, h, v, hist, ww, b, stream);
        else K::native_ple_postops(geom, pk, h, v, hist, ww, b, stream);
    });
    {
        std::vector<float> hist = d.history;
        double worst = 0;
        for (int t = 0; t < std::min(T, 3); ++t) {
            std::vector<double> nrm;
            const std::vector<double> want = oracle_token(d, d.key.data() + (size_t) t * d.D, d.hidden.data() + (size_t) t * d.D, d.value.data() + (size_t) t * d.N, hist, &nrm);
            for (size_t c = 0; c < d.D; ++c) worst = std::max(worst, std::fabs(want[c] - (double) single.result[(size_t) t * d.D + c]) / (1.0 + std::fabs(want[c])));
            std::vector<float> nf(nrm.begin(), nrm.end());
            advance(hist, nf.data(), d.D, d.HIST);
        }
        ck(worst < 1e-4, tag + ": native_ple_postops equals the double precision oracle of build_ple (3 tokens, worst relative error " + std::to_string(worst) + ")");
    }

    // 2. the batch with snapshots against T single calls, bit for bit
    {
        std::vector<float> key = d.key, hidden = d.hidden, hist = d.history, qn(d.key.size()), gated(d.key.size()), gate((size_t) T * d.H), snap((size_t) T * d.HIST * d.D, -1.0f);
        if (legacy_entry) K::native_ple_postops_batch_snap(key.data(), hidden.data(), d.value.data(), hist.data(), w, qn.data(), gated.data(), gate.data(), T, snap.data(), stream);
        else K::native_ple_postops_batch_snap(geom, key.data(), hidden.data(), d.value.data(), hist.data(), w, qn.data(), gated.data(), gate.data(), T, snap.data(), stream);
        ck(same(hidden, single.result), tag + ": batch_snap result rows (T=" + std::to_string(T) + ") = T single-token calls, bit for bit");
        ck(same(snap, single.snap), tag + ": every snapshot snap[t] [T, history_len, n_embd * hc] = the history after token t of the single-token path, bit for bit");
        ck(same(hist, single.history), tag + ": the history after the batch = the history after T single-token advances, bit for bit");
        // 3. the roll back: a draft of T tokens where token t_keep is the last one accepted
        const int t_keep = T / 2 - 1;
        std::vector<float> hist2 = snap_slice(snap, t_keep, d);
        // run tokens t_keep+1 .. T-1 again as a smaller batch from the restored history
        const int rest = T - 1 - t_keep;
        std::vector<float> k2(d.key.begin() + (size_t) (t_keep + 1) * d.D, d.key.end()), h2(d.hidden.begin() + (size_t) (t_keep + 1) * d.D, d.hidden.end());
        std::vector<float> qn2((size_t) rest * d.D), g2((size_t) rest * d.D), gt2((size_t) rest * d.H);
        K::native_ple_postops_batch(geom, k2.data(), h2.data(), d.value.data() + (size_t) (t_keep + 1) * d.N, hist2.data(), w, qn2.data(), g2.data(), gt2.data(), rest, stream);
        const std::vector<float> want_rows(single.result.begin() + (size_t) (t_keep + 1) * d.D, single.result.end());
        ck(same(h2, want_rows) && same(hist2, single.history), tag + ": roll back: history = snap[" + std::to_string(t_keep) + "], the next " + std::to_string(rest) + " tokens run again, the rows and the final history have the same bits");
    }
    // the batch without snapshots
    {
        std::vector<float> key = d.key, hidden = d.hidden, hist = d.history, qn(d.key.size()), gated(d.key.size()), gate((size_t) T * d.H);
        if (legacy_entry) K::native_ple_postops_batch(key.data(), hidden.data(), d.value.data(), hist.data(), w, qn.data(), gated.data(), gate.data(), T, stream);
        else K::native_ple_postops_batch(geom, key.data(), hidden.data(), d.value.data(), hist.data(), w, qn.data(), gated.data(), gate.data(), T, stream);
        ck(same(hidden, single.result) && same(hist, single.history), tag + ": native_ple_postops_batch (no snapshots) = T single-token calls, bit for bit (rows and history)");
    }
    // 4. the old file, the compiled geometry only
    if (legacy_entry) {
        const Run old1 = run_single(d, [&](const float* pk, const float* h, const float* v, const float* hist, const K::PleWeights& ww, const K::NativePlePostopsBuffers& b) {
            K::old::native_ple_postops(pk, h, v, hist, ww, b, stream);
        });
        ck(same(old1.result, single.result) && same(old1.history, single.history) && same(old1.snap, single.snap), tag + ": OLD native_ple_postops (frozen file) = NEW for the compiled geometry, bit for bit");
        std::vector<float> key = d.key, hidden = d.hidden, hist = d.history, qn(d.key.size()), gated(d.key.size()), gate((size_t) T * d.H), snap((size_t) T * d.HIST * d.D, -1.0f);
        K::old::native_ple_postops_batch_snap(key.data(), hidden.data(), d.value.data(), hist.data(), w, qn.data(), gated.data(), gate.data(), T, snap.data(), stream);
        ck(same(hidden, single.result) && same(snap, single.snap) && same(hist, single.history), tag + ": OLD native_ple_postops_batch_snap = NEW (rows, snapshots, history), bit for bit");
        std::vector<float> key2 = d.key, hidden2 = d.hidden, hist2 = d.history;
        K::old::native_ple_postops_batch(key2.data(), hidden2.data(), d.value.data(), hist2.data(), w, qn.data(), gated.data(), gate.data(), T, stream);
        ck(same(hidden2, single.result) && same(hist2, single.history), tag + ": OLD native_ple_postops_batch = NEW, bit for bit");
    }
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);   // the thread emulator is slow: show each line at once
    // A: not the compiled geometry; a norm of 96 columns (the 256-thread block of native_gr_norm), dilation 2
    run_geometry("A (n_embd 96, hc 2, conv 4, history 6)", K::NativePleGeom{96, 2, 4, 6, 1e-5f}, 8, false);
    // B: 1100 columns (the 1024-thread block, a second column pass, three 512-column gate partials), hc 3, conv 3, history 4 (dilation 2)
    run_geometry("B (n_embd 1100, hc 3, conv 3, history 4)", K::NativePleGeom{1100, 3, 3, 4, 1e-6f}, 6, false);
    // C: the compiled geometry through the legacy overloads (no NativePleGeom): n_embd 2560, hc 4, conv 4, history 9; T = 10 > history_len
    {
        K::NativePleGeom def;
        ck(def.n_embd == 2560 && def.hc == 4 && def.conv_kernel == 4 && def.history_len == 9 && def.dilation() == 3 && def.stream_dim() == 10240 && def.rms_eps == 1e-6f,
           "the default NativePleGeom is the compiled geometry (2560, 4, 4, 9, dilation 3, D 10240, eps 1e-6)");
        run_geometry("C (the compiled geometry, legacy overloads)", def, 10, true);
    }
    // 5. the refusals
    {
        std::string e;
        ck(!K::native_ple_geom_valid(K::NativePleGeom{0, 4, 4, 9, 1e-6f}, e), "geometry n_embd 0 -> refused: " + e);
        ck(!K::native_ple_geom_valid(K::NativePleGeom{96, 2, 1, 9, 1e-6f}, e), "geometry conv_kernel 1 -> refused: " + e);
        ck(!K::native_ple_geom_valid(K::NativePleGeom{96, 2, 4, 8, 1e-6f}, e), "geometry history_len 8 with conv_kernel 4 (not a multiple of 3) -> refused: " + e);
        ck(!K::native_ple_geom_valid(K::NativePleGeom{96, 2, 4, 6, -1.0f}, e), "geometry rms_eps < 0 -> refused: " + e);
        Data d;
        d.make(K::NativePleGeom{96, 2, 4, 6, 1e-5f}, 1);
        std::vector<float> key = d.key, hid = d.hidden, hist = d.history, qn(d.D), g(d.D), gt(d.H), snap(d.HIST * d.D);
        bool threw = false;
        try { K::native_ple_postops_batch_snap(K::NativePleGeom{96, 2, 4, 8, 1e-5f}, key.data(), hid.data(), d.value.data(), hist.data(), d.weights(), qn.data(), g.data(), gt.data(), 1, snap.data(), (void*) 1); }
        catch (const std::invalid_argument&) { threw = true; }
        ck(threw, "native_ple_postops_batch_snap with a bad geometry throws invalid_argument");
    }
    std::printf("%s\n", g_fail == 0 ? "ALL PASS" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
