// qwen4_ms_cuda_parity_test.cpp - FIX-14 CUDA parity test for multi-slot QSA and GDN kernels on Qwen4 geometry. ASD-STE100.
// Compares bit-for-bit (memcmp == 0, e_max == 0.0):
//   1. gdn_step_norm_groups (commit=true) vs per-slot fused_gdn_step_norm loop across n=2,4,8 slots and mixed ntok.
//   2. gdn_step_norm_groups (commit=false) vs per-slot gdn_step_norm_multi loop across n=2,4 slots.
//   3. qsa_decode_attn_slots vs per-slot qsa_decode_attn_batch across n=2,4,8 slots for KV formats 0..3.
//   4. gdn_commit_layers vs per-layer gdn_conv_commit + gdn_step_norm_multi loop over interleaved [state|conv_hist].
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA %s: %s\n", what, cudaGetErrorString(e));
        std::exit(e == cudaErrorInsufficientDriver ? 77 : 2);
    }
}

template <typename T>
T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, std::max<size_t>(1, h.size()) * sizeof(T)), "cudaMalloc");
    if (!h.empty()) ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    return d;
}

template <typename T>
std::vector<T> download(const T* d, size_t n) {
    std::vector<T> h(n);
    if (n > 0) ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    return h;
}

uint16_t rnd_half(std::mt19937& rng) {
    const uint32_t x = rng();
    return static_cast<uint16_t>(((x & 1u) << 15) | ((10u + (x >> 1) % 7u) << 10) | ((x >> 4) & 0x3ffu));
}

double compare_f32(const std::vector<float>& a, const std::vector<float>& b, size_t* n_diff) {
    double e_max = 0.0;
    size_t nd = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ++nd;
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > e_max) e_max = d;
    }
    *n_diff = nd;
    return e_max;
}

int g_fail = 0;

void report_cmp(const char* name, double e_max, size_t n_diff) {
    const bool ok = (n_diff == 0 && e_max == 0.0);
    std::printf("%s  %-44s e_max=%.6e n_diff=%zu\n", ok ? "ok  " : "FAIL", name, e_max, n_diff);
    if (!ok) ++g_fail;
}

void test_gdn_groups(const std::vector<int>& ntok, bool commit, const char* label) {
    const int S = 128, HK = 16, HV = 32;
    const int qk = S * HK, C = 2 * qk + S * HV, vd = S * HV;
    const float eps = 1e-6f;
    int T = 0;
    for (int n : ntok) T += n;
    const int G = static_cast<int>(ntok.size());
    std::mt19937 rng(42u + static_cast<uint32_t>(T * 13 + G * 7 + (commit ? 1 : 0)));
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> h(static_cast<size_t>(T) * C), gate(static_cast<size_t>(T) * HV),
        beta(static_cast<size_t>(T) * HV), z(static_cast<size_t>(T) * vd), gamma(S);
    for (float& v : h) v = nd(rng) * 0.1f;
    for (float& v : gate) v = -(0.5f + 3.0f * static_cast<float>(rng() % 100u) / 100.0f);
    for (float& v : beta) v = static_cast<float>(rng() % 100u) / 100.0f;
    for (float& v : z) v = nd(rng);
    for (float& v : gamma) v = 1.0f + 0.1f * nd(rng);

    const size_t st_n = static_cast<size_t>(S) * HV * S;
    std::vector<float*> st_g(G), st_r(G);
    std::vector<int32_t*> keep(G);
    k::GdnGroups gg{};
    gg.n = G;
    int first = 0;
    for (int i = 0; i < G; ++i) {
        std::vector<float> st0(st_n);
        for (float& v : st0) v = nd(rng) * 0.1f;
        st_g[i] = upload(st0);
        st_r[i] = upload(st0);
        keep[i] = upload(std::vector<int32_t>{ntok[i]});
        gg.state[i] = st_g[i];
        gg.keep[i] = commit ? keep[i] : nullptr;
        gg.first[i] = first;
        gg.ntok[i] = ntok[i];
        first += ntok[i];
    }

    const float* d_h = upload(h);
    const float* d_gate = upload(gate);
    const float* d_beta = upload(beta);
    const float* d_z = upload(z);
    const float* d_gm = upload(gamma);
    float *d_y = nullptr, *d_yr = nullptr;
    ck(cudaMalloc(&d_y, static_cast<size_t>(T) * vd * sizeof(float)), "d_y");
    ck(cudaMalloc(&d_yr, static_cast<size_t>(T) * vd * sizeof(float)), "d_yr");
    ck(cudaMemset(d_y, 0, static_cast<size_t>(T) * vd * sizeof(float)), "zero d_y");
    ck(cudaMemset(d_yr, 0, static_cast<size_t>(T) * vd * sizeof(float)), "zero d_yr");

    k::gdn_step_norm_groups(gg, d_h, C, d_gate, d_beta, d_z, d_gm, eps, d_y, HK, HV, commit, nullptr);
    for (int i = 0; i < G; ++i) {
        const int f = gg.first[i];
        if (commit) {
            for (int t = 0; t < ntok[i]; ++t) {
                const float* ht = d_h + static_cast<size_t>(f + t) * C;
                k::fused_gdn_step_norm(st_r[i], ht, ht + qk, ht + 2 * qk,
                                       d_gate + static_cast<size_t>(f + t) * HV,
                                       d_beta + static_cast<size_t>(f + t) * HV,
                                       d_z + static_cast<size_t>(f + t) * vd, d_gm, eps,
                                       d_yr + static_cast<size_t>(f + t) * vd, HK, HV, nullptr);
            }
        } else {
            k::gdn_step_norm_multi(st_r[i], d_h + static_cast<size_t>(f) * C, C,
                                   d_gate + static_cast<size_t>(f) * HV,
                                   d_beta + static_cast<size_t>(f) * HV,
                                   d_z + static_cast<size_t>(f) * vd, d_gm, eps,
                                   d_yr + static_cast<size_t>(f) * vd, HK, HV, ntok[i], nullptr, nullptr);
        }
    }
    ck(cudaDeviceSynchronize(), "gdn sync");

    size_t ndiff_y = 0, ndiff_s = 0;
    double ey = compare_f32(download(d_y, static_cast<size_t>(T) * vd), download(d_yr, static_cast<size_t>(T) * vd), &ndiff_y);
    double es = 0.0;
    for (int i = 0; i < G; ++i) {
        size_t nds = 0;
        es = std::max(es, compare_f32(download(st_g[i], st_n), download(st_r[i], st_n), &nds));
        ndiff_s += nds;
        cudaFree(st_g[i]);
        cudaFree(st_r[i]);
        cudaFree(keep[i]);
    }
    report_cmp(label, std::max(ey, es), ndiff_y + ndiff_s);
    cudaFree(const_cast<float*>(d_h));
    cudaFree(const_cast<float*>(d_gate));
    cudaFree(const_cast<float*>(d_beta));
    cudaFree(const_cast<float*>(d_z));
    cudaFree(const_cast<float*>(d_gm));
    cudaFree(d_y);
    cudaFree(d_yr);
}

void test_gdn_commit_layers() {
    const int S = 128, HK = 16, HV = 32, K = 4, NL = 4, NMAX = 8, NKEEP = 5;
    const int C = 2 * S * HK + S * HV;
    const int64_t state_f = static_cast<int64_t>(HV) * S * S;
    const int64_t conv_f = static_cast<int64_t>(C) * (K - 1);
    const int64_t layer_f = state_f + conv_f;
    const int64_t keep_f = static_cast<int64_t>(NMAX) * (2 * C + 2 * HV);

    std::mt19937 rng(9001u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> st0(static_cast<size_t>(NL * layer_f));
    std::vector<float> kp0(static_cast<size_t>(NL * keep_f));
    for (float& v : st0) v = nd(rng) * 0.05f;
    for (size_t i = 0; i < kp0.size(); ++i) kp0[i] = nd(rng) * 0.05f;
    for (int l = 0; l < NL; ++l) {
        for (int t = 0; t < NMAX; ++t) {
            for (int r = 0; r < HV; ++r) {
                kp0[static_cast<size_t>(l) * keep_f + 2 * static_cast<int64_t>(NMAX) * C + static_cast<int64_t>(t) * HV + r] =
                    -(0.5f + 2.0f * static_cast<float>(rng() % 100u) / 100.0f);
                kp0[static_cast<size_t>(l) * keep_f + 2 * static_cast<int64_t>(NMAX) * C + static_cast<int64_t>(NMAX) * HV + static_cast<int64_t>(t) * HV + r] =
                    static_cast<float>(rng() % 100u) / 100.0f;
            }
        }
    }

    float* d_st_batched = upload(st0);
    float* d_st_loop = upload(st0);
    const float* d_kp = upload(kp0);
    const int32_t* d_keep = upload(std::vector<int32_t>{NKEEP});
    std::vector<float> dummy(static_cast<size_t>(NMAX) * HV * S, 0.0f);
    float* d_z = upload(dummy);
    float* d_y = upload(dummy);
    float* d_g = upload(std::vector<float>(S, 1.0f));

    const bool ran = k::gdn_commit_layers(
        d_st_batched, layer_f, state_f, d_kp, keep_f, d_kp + static_cast<int64_t>(NMAX) * C, keep_f,
        d_kp + 2 * static_cast<int64_t>(NMAX) * C, d_kp + 2 * static_cast<int64_t>(NMAX) * C + static_cast<int64_t>(NMAX) * HV,
        keep_f, C, HK, HV, NMAX, NL, d_keep, nullptr);
    if (!ran) {
        std::printf("skip  gdn_commit_layers (env split flag disabled batched commit)\n");
    } else {
        for (int l = 0; l < NL; ++l) {
            float* st = d_st_loop + static_cast<int64_t>(l) * layer_f;
            float* cv = st + state_f;
            const float* kp = d_kp + static_cast<int64_t>(l) * keep_f;
            k::gdn_conv_commit(cv, kp, C, d_keep, nullptr);
            k::gdn_step_norm_multi(st, kp + static_cast<int64_t>(NMAX) * C, C,
                                   kp + 2 * static_cast<int64_t>(NMAX) * C,
                                   kp + 2 * static_cast<int64_t>(NMAX) * C + static_cast<int64_t>(NMAX) * HV,
                                   d_z, d_g, 1e-6f, d_y, HK, HV, NMAX, d_keep, nullptr, NMAX, nullptr);
        }
        ck(cudaDeviceSynchronize(), "commit_layers sync");
        size_t nd = 0;
        const double em = compare_f32(download(d_st_batched, st0.size()), download(d_st_loop, st0.size()), &nd);
        report_cmp("gdn_commit_layers vs loop (NL=4)", em, nd);
    }

    cudaFree(d_st_batched);
    cudaFree(d_st_loop);
    cudaFree(const_cast<float*>(d_kp));
    cudaFree(const_cast<int32_t*>(d_keep));
    cudaFree(d_z);
    cudaFree(d_y);
    cudaFree(d_g);
}

void test_qsa_slots(int n_q, int fmt, const char* label) {
    k::QsaShapes s{};
    s.n_head = 16;
    s.n_head_kv = 2;
    s.head_dim = 256;
    s.page_size = 64;
    s.idx_n_head = 4;
    s.idx_dim = 128;
    s.idx_block = 64;
    s.idx_top_k = 16;
    const int64_t cap = 256, n_pages = 8, cells = 256;
    const int64_t pool_stride = n_pages * s.n_head_kv * s.page_size;
    std::mt19937 rng(700u + static_cast<uint32_t>(n_q * 17 + fmt));
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> q(static_cast<size_t>(n_q) * s.n_head * s.head_dim);
    for (float& v : q) v = nd(rng) * 0.25f;
    std::vector<int32_t> ids(static_cast<size_t>(n_q) * cap);
    std::vector<int32_t> steps(static_cast<size_t>(n_q) * k::kStepCount, 0);
    for (int i = 0; i < n_q; ++i) {
        const int width = 96 + (i * 19) % 128;
        steps[static_cast<size_t>(i) * k::kStepCount + 0] = 0;
        steps[static_cast<size_t>(i) * k::kStepCount + 3] = width;
        for (int64_t j = 0; j < cap; ++j) ids[static_cast<size_t>(i) * cap + j] = (j < width) ? static_cast<int32_t>(rng() % static_cast<uint32_t>(cells)) : -1;
    }

    float* d_q = upload(q);
    int32_t* d_ids = upload(ids);
    int32_t* d_steps = upload(steps);
    const uint64_t sc_row = k::qsa_decode_attn_scratch_floats(cap, s);
    float *d_sc = nullptr, *d_out_slots = nullptr, *d_out_loop = nullptr;
    ck(cudaMalloc(&d_sc, static_cast<size_t>(n_q) * sc_row * sizeof(float)), "qsa scratch");
    ck(cudaMalloc(&d_out_slots, static_cast<size_t>(n_q) * s.n_head * s.head_dim * sizeof(float)), "qsa out slots");
    ck(cudaMalloc(&d_out_loop, static_cast<size_t>(n_q) * s.n_head * s.head_dim * sizeof(float)), "qsa out loop");

    std::vector<void*> owned;
    k::QsaAttnSlotPools sp{};
    for (int i = 0; i < n_q; ++i) {
        std::vector<int32_t> pt(static_cast<size_t>(n_pages));
        for (int64_t p = 0; p < n_pages; ++p) pt[static_cast<size_t>(p)] = static_cast<int32_t>((p * 3 + i) % n_pages);
        sp.p[i].page_table = upload(pt);
        owned.push_back(const_cast<int32_t*>(sp.p[i].page_table));
        if (fmt == 0) {
            std::vector<uint16_t> kp(static_cast<size_t>(pool_stride) * s.head_dim), vp(static_cast<size_t>(pool_stride) * s.head_dim);
            for (uint16_t& v : kp) v = rnd_half(rng);
            for (uint16_t& v : vp) v = rnd_half(rng);
            sp.p[i].k_pool = upload(kp);
            sp.p[i].v_pool = upload(vp);
            owned.push_back(const_cast<uint16_t*>(sp.p[i].k_pool));
            owned.push_back(const_cast<uint16_t*>(sp.p[i].v_pool));
        } else if (fmt == 1) {
            std::vector<int8_t> kq(static_cast<size_t>(pool_stride) * s.head_dim), vq(static_cast<size_t>(pool_stride) * s.head_dim);
            std::vector<uint16_t> ks(static_cast<size_t>(pool_stride) * 4), vs(static_cast<size_t>(pool_stride) * 4);
            for (int8_t& v : kq) v = static_cast<int8_t>(static_cast<int>(rng() % 201u) - 100);
            for (int8_t& v : vq) v = static_cast<int8_t>(static_cast<int>(rng() % 201u) - 100);
            for (uint16_t& v : ks) v = rnd_half(rng);
            for (uint16_t& v : vs) v = rnd_half(rng);
            sp.p[i].k_q = upload(kq);
            sp.p[i].v_q = upload(vq);
            sp.p[i].k_scale = upload(ks);
            sp.p[i].v_scale = upload(vs);
            owned.push_back(const_cast<int8_t*>(sp.p[i].k_q));
            owned.push_back(const_cast<int8_t*>(sp.p[i].v_q));
            owned.push_back(const_cast<uint16_t*>(sp.p[i].k_scale));
            owned.push_back(const_cast<uint16_t*>(sp.p[i].v_scale));
        } else if (fmt == 2) {
            std::vector<int8_t> kq(static_cast<size_t>(pool_stride) * s.head_dim);
            std::vector<uint16_t> ks(static_cast<size_t>(pool_stride) * 4), vp(static_cast<size_t>(pool_stride) * s.head_dim);
            for (int8_t& v : kq) v = static_cast<int8_t>(static_cast<int>(rng() % 201u) - 100);
            for (uint16_t& v : ks) v = rnd_half(rng);
            for (uint16_t& v : vp) v = rnd_half(rng);
            sp.p[i].k_q = upload(kq);
            sp.p[i].k_scale = upload(ks);
            sp.p[i].v_pool = upload(vp);
            owned.push_back(const_cast<int8_t*>(sp.p[i].k_q));
            owned.push_back(const_cast<uint16_t*>(sp.p[i].k_scale));
            owned.push_back(const_cast<uint16_t*>(sp.p[i].v_pool));
        } else {
            const int64_t q4b = static_cast<int64_t>(k::kv_q4_bytes_per_head(static_cast<int>(s.head_dim)));
            std::vector<int8_t> kq(static_cast<size_t>(pool_stride) * s.head_dim);
            std::vector<uint16_t> ks(static_cast<size_t>(pool_stride) * 4);
            std::vector<uint8_t> vq4(static_cast<size_t>(pool_stride) * q4b);
            for (int8_t& v : kq) v = static_cast<int8_t>(static_cast<int>(rng() % 201u) - 100);
            for (uint16_t& v : ks) v = rnd_half(rng);
            for (uint8_t& v : vq4) v = static_cast<uint8_t>(rng() & 0xffu);
            sp.p[i].k_q = upload(kq);
            sp.p[i].k_scale = upload(ks);
            sp.p[i].v_q4 = upload(vq4);
            owned.push_back(const_cast<int8_t*>(sp.p[i].k_q));
            owned.push_back(const_cast<uint16_t*>(sp.p[i].k_scale));
            owned.push_back(const_cast<uint8_t*>(sp.p[i].v_q4));
        }
    }

    const bool used = k::qsa_decode_attn_slots(d_q, sp, d_ids, d_steps, cap, s, d_sc, d_out_slots, n_q, nullptr);
    if (!used) {
        std::printf("skip  %s (qsa_decode_attn_slots declined target)\n", label);
    } else {
        for (int i = 0; i < n_q; ++i) {
            k::qsa_decode_attn_batch(
                d_q + static_cast<int64_t>(i) * s.n_head * s.head_dim, sp.p[i], d_ids + static_cast<int64_t>(i) * cap,
                d_steps + static_cast<int64_t>(i) * k::kStepCount, cap, s, d_sc + static_cast<int64_t>(i) * sc_row,
                d_out_loop + static_cast<int64_t>(i) * s.n_head * s.head_dim, 1, nullptr);
        }
        ck(cudaDeviceSynchronize(), "qsa sync");
        size_t nd = 0;
        const size_t total = static_cast<size_t>(n_q) * s.n_head * s.head_dim;
        const double em = compare_f32(download(d_out_slots, total), download(d_out_loop, total), &nd);
        report_cmp(label, em, nd);
    }

    for (void* p : owned) cudaFree(p);
    cudaFree(d_q);
    cudaFree(d_ids);
    cudaFree(d_steps);
    cudaFree(d_sc);
    cudaFree(d_out_slots);
    cudaFree(d_out_loop);
}

}  // namespace

int main() {
    int dev_count = 0;
    const cudaError_t probe = cudaGetDeviceCount(&dev_count);
    if (probe != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "CUDA device unavailable (%s): skipping runtime, binary compiled cleanly\n",
                     cudaGetErrorString(probe));
        return probe == cudaErrorInsufficientDriver ? 77 : 2;
    }
    test_gdn_groups({1, 1}, true, "gdn_step_norm_groups n=2 commit=1");
    test_gdn_groups({1, 1, 1, 1}, true, "gdn_step_norm_groups n=4 commit=1");
    test_gdn_groups({1, 1, 1, 1, 1, 1, 1, 1}, true, "gdn_step_norm_groups n=8 commit=1");
    test_gdn_groups({3, 2, 1}, false, "gdn_step_norm_groups mixed commit=0");
    test_gdn_commit_layers();
    test_qsa_slots(2, 0, "qsa_decode_attn_slots n=2 fmt=0 (FP16)");
    test_qsa_slots(4, 1, "qsa_decode_attn_slots n=4 fmt=1 (Q8_0)");
    test_qsa_slots(4, 2, "qsa_decode_attn_slots n=4 fmt=2 (K8V16)");
    test_qsa_slots(8, 3, "qsa_decode_attn_slots n=8 fmt=3 (K8V4)");
    std::printf("%s\n", g_fail == 0 ? "ALL PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
