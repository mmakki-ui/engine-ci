// core/kernels/cpu/rows_iqk_bridge.cpp - GAP-LP (L12 LANE-PARTS, FABLE-LEVER-GAPS.md L12), 29 Nov 2026. ASD-STE100.
// The ONE unit that sees the headers of ik_llama.cpp (third_party/ik-iqk, commit 7c00f8788e30). It gives a C interface with no ggml type in it.
// REUSE, no new math: the kernels are the iqk kernels of ik_llama.cpp, unchanged:
//   IQ2_XXS, IQ2_XS: iqk_set_kernels_iquants (iqk_gemm_iquants.cpp:3332; mul_mat_qX_K_q8_K_IQ<DequantizerIQ2XXS / IQ2XS, ny>)
//   IQ1_M:           iqk_set_kernels_1bit (iqk_gemm_1bit.cpp:2382; mul_mat_iq1_m_q8_K, :997)
// The activation is ik block_q8_K (d, sum, qs[256], bsums[16]: ggml-common.h:442-447 of ik). The parent block_q8_K has no sum
// (strata-ggml ggml-common.h:371-375). one_iqk_from_q8k copies the values; the three kernels do not read sum (grep of the iqk units).
#include "iqk_common.h"
#include "iqk_gemm_iquants.h"
#include "iqk_gemm_1bit.h"
#include <array>
#include <cstring>
#include <mutex>

static_assert(sizeof(block_q8_K) == 4 + 4 + 256 + 32, "ik block_q8_K must be 296 B");

namespace {
struct Tab { bool ok = false; std::array<mul_mat_t, IQK_MAX_NY> f{}; };
Tab make(int type) {
    Tab t; mul_mat_t f16 = nullptr;
    if (type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS) t.ok = iqk_set_kernels_iquants(QK_K, type, GGML_TYPE_Q8_K, t.f, f16);
    else if (type == GGML_TYPE_IQ1_M) t.ok = iqk_set_kernels_1bit(QK_K, type, GGML_TYPE_Q8_K, t.f, f16);
    for (auto p : t.f) if (p == nullptr) t.ok = false;
    return t;
}
const Tab& tab(int type) {
    static const Tab a = make(GGML_TYPE_IQ2_XXS), b = make(GGML_TYPE_IQ2_XS), c = make(GGML_TYPE_IQ1_M), none{};
    return type == GGML_TYPE_IQ2_XXS ? a : type == GGML_TYPE_IQ2_XS ? b : type == GGML_TYPE_IQ1_M ? c : none;
}
}  // namespace

extern "C" {
/* 1 = this build has the iqk rows of the type (16 IQ2_XXS, 17 IQ2_XS, 29 IQ1_M) with a Q8_K input */
int one_iqk_ok(int type) { return tab(type).ok ? 1 : 0; }
int one_iqk_max_n(void) { return IQK_MAX_NY; }
/* bytes of one ik Q8_K input of k values (k a multiple of 256) */
size_t one_iqk_act_bytes(int k) { return (size_t)(k / QK_K) * sizeof(block_q8_K); }
/* the parent Q8_K input (292 B a block: d, qs, bsums) -> the ik Q8_K input (296 B a block). Same values. */
void one_iqk_from_q8k(const void* src, int k, void* dst) {
    const uint8_t* s = static_cast<const uint8_t*>(src);
    block_q8_K* y = static_cast<block_q8_K*>(dst);
    for (int b = 0; b < k / QK_K; ++b, s += 292) {
        std::memcpy(&y[b].d, s, 4);
        std::memcpy(y[b].qs, s + 4, 256);
        std::memcpy(y[b].bsums, s + 260, 32);
        int q = 0;
        for (int j = 0; j < 16; ++j) q += y[b].bsums[j];
        y[b].sum = y[b].d * (float)q;
    }
}
/* s[i * s_stride + r] = row r of w (nrows rows, rb bytes apart, k values) . input i (xs + i * xs_stride, ik Q8_K), i < n <= IQK_MAX_NY */
int one_iqk_rows(int type, int k, const void* w, size_t rb, int nrows, const void* xs, size_t xs_stride, int n, float* s, size_t s_stride) {
    const Tab& t = tab(type);
    if (!t.ok || n < 1 || n > IQK_MAX_NY || nrows < 1) return 1;
    DataInfo info{s, static_cast<const char*>(xs), s_stride, xs_stride, 0, 1, nullptr, 0};
    t.f[n - 1](k, w, rb, info, nrows);
    return 0;
}
}
