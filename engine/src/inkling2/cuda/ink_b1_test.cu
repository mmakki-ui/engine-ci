// engine/src/inkling2/cuda/ink_b1_test.cu - ink/b1 fork: bit tests of RT and LM against the shipped kernels. Not in CMake: the
// build job (job-build-ink-b1.sh) compiles it with the flags of strata_inkling_cuda; the gate (ink_gate_b1.sh) runs it on the card.
// Exit 0 and the line "B1 KERNEL TEST PASS" only when every compared word is equal.
#include "ink_cuda.cuh"
#include "ink_kernels.cuh"
#include "ink_moe_cuda.cuh"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::ink;

namespace {

struct Tab {
    int32_t* base = nullptr;   // one block: cnt 128, off 129, active 128, nact 1, pairs 8, tok 8, n_tiles 1, pad 1, tiles 2 x 136
    InkMoeTables tb{};
    static constexpr int kWords = 128 + 129 + 128 + 1 + 8 + 8 + 1 + 1 + 2 * 136;   // tiles at word 404: int2 needs 8-byte alignment
    void alloc() {
        base = dalloc<int32_t>(kWords);
        tb.cnt = base; tb.off = base + 128; tb.active = base + 257; tb.nact = base + 385; tb.pairs = base + 386;
        tb.tok_idx = base + 394; tb.n_tiles = base + 402; tb.tiles = reinterpret_cast<int2*>(base + 404);
    }
};

// RT: k_ink_router_select_topk8 + k_ink_moe_bin (the shipped M = 1 pair) against k_ink_b1_route_bin_m1, every output word.
int test_rt(int rows) {
    std::mt19937 rng(20261123);
    std::normal_distribution<float> dn(0.0f, 2.0f);
    std::uniform_real_distribution<float> db(-0.05f, 0.05f);
    std::uniform_int_distribution<int> dt(0, 2), dq(0, 15);
    float* d_lg = dalloc<float>(128);
    float* d_b = dalloc<float>(128);
    InkExpertDev* d_ex = dalloc<InkExpertDev>(128);
    int32_t* d_i[2] = {dalloc<int32_t>(8), dalloc<int32_t>(8)};
    float* d_w[2] = {dalloc<float>(8), dalloc<float>(8)};
    Tab t[2];
    t[0].alloc(); t[1].alloc();
    std::vector<float> lg(128), b(128);
    std::vector<InkExpertDev> ex(128);
    std::vector<int32_t> h[2] = {std::vector<int32_t>(Tab::kWords + 16), std::vector<int32_t>(Tab::kWords + 16)};
    int bad = 0;
    for (int r = 0; r < rows; ++r) {
        const int kind = r % 4;   // 0 random; 1 equal scores (16 values, bias 0); 2 random tiers 0-2; 3 tier 1 everywhere
        for (int e = 0; e < 128; ++e) {
            lg[e] = dn(rng);
            b[e] = (kind == 1) ? 0.0f : db(rng);
            std::memset(&ex[e], 0, sizeof(InkExpertDev));
            ex[e].tier = (uint16_t)(kind == 2 ? dt(rng) : (kind == 3 ? 1 : 0));
        }
        if (kind == 1) for (int e = 16; e < 128; ++e) lg[e] = lg[dq(rng)];
        INK_CK(cudaMemcpy(d_lg, lg.data(), 128 * 4, cudaMemcpyHostToDevice));
        INK_CK(cudaMemcpy(d_b, b.data(), 128 * 4, cudaMemcpyHostToDevice));
        INK_CK(cudaMemcpy(d_ex, ex.data(), 128 * sizeof(InkExpertDev), cudaMemcpyHostToDevice));
        for (int k = 0; k < 2; ++k) {
            INK_CK(cudaMemset(t[k].base, 0x7F, Tab::kWords * 4));
            INK_CK(cudaMemset(d_i[k], 0x7F, 8 * 4));
            INK_CK(cudaMemset(d_w[k], 0x7F, 8 * 4));
        }
        k_ink_router_select_topk8<<<1, 32>>>(d_lg, d_b, d_i[0], d_w[0], kInkRouteScale, 1);
        k_ink_moe_bin<<<1, 128>>>(d_ex, d_i[0], 1, 16, t[0].tb);
        k_ink_b1_route_bin_m1<<<1, kInkExperts>>>(d_lg, d_b, d_ex, d_i[1], d_w[1], kInkRouteScale, t[1].tb);
        INK_CK(cudaDeviceSynchronize());
        for (int k = 0; k < 2; ++k) {
            INK_CK(cudaMemcpy(h[k].data(), t[k].base, Tab::kWords * 4, cudaMemcpyDeviceToHost));
            INK_CK(cudaMemcpy(h[k].data() + Tab::kWords, d_i[k], 8 * 4, cudaMemcpyDeviceToHost));
            INK_CK(cudaMemcpy(h[k].data() + Tab::kWords + 8, d_w[k], 8 * 4, cudaMemcpyDeviceToHost));
        }
        if (std::memcmp(h[0].data(), h[1].data(), h[0].size() * 4) != 0) {
            if (bad < 5) {
                int w = 0;
                while (h[0][(size_t)w] == h[1][(size_t)w]) ++w;
                std::printf("RT MISMATCH row %d (kind %d): word %d shipped %d b1 %d\n", r, kind, w, h[0][(size_t)w], h[1][(size_t)w]);
            }
            ++bad;
        }
    }
    std::printf("%s rows=%d mismatches=%d\n", bad ? "RT FAIL" : "RT PASS", rows, bad);
    return bad;
}

// LM: k_ink_gemv_multi_q8row_m1 (one matrix a launch, its own input) against k_ink_b1_gemv_q8row_m1x (LM=1) and
// k_ink_b1_quant_x3 + k_ink_b1_gemv_q8row_m1xq (LM=2); also k_ink_b1_quant_x3 against k_ink_quant_q8_1.
int test_lm(int reps) {
    const int K = kInkHidden;
    const int N[8] = {kInkQDim, kInkHeads * kInkDRel, kInkQDim, kInkHeads, kInkKVDim, kInkKVDim, 32, 32};
    const int xin[8] = {0, 0, 0, 0, 1, 2, 1, 2};   // q, r, gate, sink: in_q; k, kdyn: in_k; v, vdyn: in_v
    std::mt19937 rng(7);
    std::normal_distribution<float> dn(0.0f, 1.0f);
    std::uniform_int_distribution<int> d8(-127, 127);
    std::uniform_real_distribution<float> ds(0.001f, 0.01f);
    uint8_t* d_W[8];
    float* d_Y[3][8];
    for (int i = 0; i < 8; ++i) {
        std::vector<uint8_t> w((size_t)N[i] * 4 + (size_t)N[i] * K);
        for (int r = 0; r < N[i]; ++r) { const float s = ds(rng); std::memcpy(w.data() + (size_t)r * 4, &s, 4); }
        for (size_t j = (size_t)N[i] * 4; j < w.size(); ++j) w[j] = (uint8_t)(int8_t)d8(rng);
        d_W[i] = dalloc<uint8_t>(w.size());
        INK_CK(cudaMemcpy(d_W[i], w.data(), w.size(), cudaMemcpyHostToDevice));
        for (int v = 0; v < 3; ++v) d_Y[v][i] = dalloc<float>((size_t)N[i]);
    }
    float* d_X[3] = {dalloc<float>(K), dalloc<float>(K), dalloc<float>(K)};
    InkQ8_1_G64* d_xq = dalloc<InkQ8_1_G64>(3 * (K / 64));
    InkQ8_1_G64* d_xr = dalloc<InkQ8_1_G64>(3 * (K / 64));
    int bad = 0;
    for (int rep = 0; rep < reps; ++rep) {
        for (int v = 0; v < 3; ++v) {
            std::vector<float> x(K);
            for (int j = 0; j < K; ++j) x[j] = dn(rng) * ((j % 97 == rep % 97) ? 40.0f : 1.0f);
            if (rep % 5 == 4) for (int j = 0; j < 64; ++j) x[j] = 0.0f;   // an all-zero group (d = 0)
            INK_CK(cudaMemcpy(d_X[v], x.data(), (size_t)K * 4, cudaMemcpyHostToDevice));
        }
        for (int i = 0; i < 8; ++i) {
            InkMultiProj mp{};
            mp.W[0] = d_W[i]; mp.Y[0] = d_Y[0][i]; mp.N[0] = N[i]; mp.cumN[0] = 0; mp.cumN[1] = N[i]; mp.count = 1;
            k_ink_gemv_multi_q8row_m1<<<(N[i] + 7) / 8, 128>>>(mp, d_X[xin[i]], K);
        }
        InkB1MultiProjX mx{};
        mx.count = 8;
        mx.cumN[0] = 0;
        for (int i = 0; i < 8; ++i) {
            mx.W[i] = d_W[i]; mx.Y[i] = d_Y[1][i]; mx.X[i] = d_X[xin[i]]; mx.Xq[i] = d_xq + xin[i] * (K / 64); mx.N[i] = N[i];
            mx.cumN[i + 1] = mx.cumN[i] + N[i];
        }
        k_ink_b1_gemv_q8row_m1x<<<mx.cumN[8] / 8, 128>>>(mx, K);
        InkB1QuantX3 q{};
        q.X[0] = d_X[0]; q.X[1] = d_X[1]; q.X[2] = d_X[2]; q.n = 3;
        k_ink_b1_quant_x3<<<(3 * (K / 64) + 7) / 8, 256>>>(q, d_xq, K);
        for (int i = 0; i < 8; ++i) mx.Y[i] = d_Y[2][i];
        k_ink_b1_gemv_q8row_m1xq<<<mx.cumN[8] / 8, 128>>>(mx, K);
        for (int v = 0; v < 3; ++v) k_ink_quant_q8_1<<<((K / 64) + 7) / 8, 256>>>(d_X[v], d_xr + v * (K / 64), 1, K);
        INK_CK(cudaDeviceSynchronize());
        for (int i = 0; i < 8; ++i) {
            std::vector<float> y0((size_t)N[i]), y1((size_t)N[i]), y2((size_t)N[i]);
            INK_CK(cudaMemcpy(y0.data(), d_Y[0][i], (size_t)N[i] * 4, cudaMemcpyDeviceToHost));
            INK_CK(cudaMemcpy(y1.data(), d_Y[1][i], (size_t)N[i] * 4, cudaMemcpyDeviceToHost));
            INK_CK(cudaMemcpy(y2.data(), d_Y[2][i], (size_t)N[i] * 4, cudaMemcpyDeviceToHost));
            if (std::memcmp(y0.data(), y1.data(), y0.size() * 4) != 0) { if (bad < 5) std::printf("LM MISMATCH rep %d matrix %d: LM=1\n", rep, i); ++bad; }
            if (std::memcmp(y0.data(), y2.data(), y0.size() * 4) != 0) { if (bad < 5) std::printf("LM MISMATCH rep %d matrix %d: LM=2\n", rep, i); ++bad; }
        }
        std::vector<uint8_t> a((size_t)3 * (K / 64) * sizeof(InkQ8_1_G64)), c(a.size());
        INK_CK(cudaMemcpy(a.data(), d_xq, a.size(), cudaMemcpyDeviceToHost));
        INK_CK(cudaMemcpy(c.data(), d_xr, c.size(), cudaMemcpyDeviceToHost));
        if (std::memcmp(a.data(), c.data(), a.size()) != 0) { if (bad < 5) std::printf("LM MISMATCH rep %d: quant_x3 against quant_q8_1\n", rep); ++bad; }
    }
    std::printf("%s reps=%d mismatches=%d\n", bad ? "LM FAIL" : "LM PASS", reps, bad);
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    const int rows = argc > 1 ? std::atoi(argv[1]) : 20000;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 50;
    cudaDeviceProp p{};
    INK_CK(cudaGetDeviceProperties(&p, 0));
    std::printf("ink_b1_test on %s (sm_%d%d)\n", p.name, p.major, p.minor);
    const int bad = test_rt(rows) + test_lm(reps);
    std::printf("%s\n", bad ? "B1 KERNEL TEST FAIL" : "B1 KERNEL TEST PASS");
    return bad ? 1 : 0;
}
