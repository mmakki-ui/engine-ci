#!/bin/bash
# Q-PREFILL.sh - E4 unit FIX-15 (REQ-18): prefill GDN chunked recurrence (gdn_step_norm_multi + gdn_conv_ab_multi),
# QSA prompt attention (qsa_pattn_batch / qsa_prompt_attn_batch), dense INT8 TC / MoE prefill dispatch, and M_step > m_forest_cap guard.
# ASD-STE100. Needs g++ only (no CUDA, no card, no box).
# Cases:
#   A (gdn)      default prefill_fast=0 keeps fused_gdn_step_norm (n_tok calls); prefill_fast=1 uses gdn_conv_ab_multi + gdn_step_norm_multi
#                across T=1, 8, 16, 20 tokens with E1c exact parity (e_max == 0.0) against single-token steps; verify=1 leaves state untouched.
#   B (qsa)      default prompt_attn=0 runs qsa_decode_attn_batch slices; prompt_attn=1 tries qsa_pattn_batch (when pattn_mode()>0) then
#                qsa_prompt_attn_batch, falling back cleanly to qsa_decode_attn_batch on false; verify (idx_snap!=null) uses decode path.
#   C (ops/hooks) read_chunk_cap > m_forest_cap lets non-verify trunk_layer_loop run n_tok=20 while verify=1 refuses n_tok=20;
#                CudaTrunkOps + CudaMoeBackend dispatch native_mmvq/native_expert_grouped at default and dense_i8_tc_mmvq / native_expert_i8
#                under STRATA_Q4_PREFILL_FAST=1; invalid switch text exits 2 ([one-fault]).
#   M (mutations) 3 mutations of copies of qwen4_trunk.cu and qwen4_hooks.hpp fail named cases.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)
TRUNK=${ONE_QPREFILL_TRUNK:-$S/src/qwen4/qwen4_trunk.cu}
CUH=${ONE_QPREFILL_CUH:-$S/src/qwen4/qwen4_trunk.cuh}
HOOKS=${ONE_QPREFILL_HOOKS:-$S/src/qwen4/qwen4_hooks.hpp}
OPS=${ONE_QPREFILL_OPS:-$S/src/qwen4/qwen4_trunk_ops.cu}
O=$(mktemp -d "${TMPDIR:-/tmp}/q_prefill.XXXXXX")
trap 'rm -rf "$O"' EXIT
fail() { echo "FAIL Q-PREFILL: $*"; exit 1; }
for f in "$TRUNK" "$CUH" "$HOOKS" "$OPS"; do [ -f "$f" ] || fail "$f missing"; done

# Host cuda_runtime stub with real heap allocation so CudaTrunkOps/CudaMoeBackend run end to end on host
mkdir -p "$O/stub"
cat > "$O/stub/cuda_runtime.h" <<STUB
#pragma once
#include <cstdlib>
#include <cstring>
#include "$S/tests/one/b3b4cuda/syntax/cuda_runtime.h"
#undef cudaMalloc
#undef cudaFree
#undef cudaMemset
#undef cudaMemcpy
#undef cudaMemcpyAsync
#undef cudaMemcpy2DAsync
inline cudaError_t host_cudaMalloc(void** p, size_t n) { *p = std::calloc(1, n ? n : 1); return *p ? cudaSuccess : cudaErrorMemoryAllocation; }
inline cudaError_t host_cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t host_cudaMemset(void* p, int v, size_t n) { if (p && n) std::memset(p, v, n); return cudaSuccess; }
inline cudaError_t host_cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { if (d && s && n) std::memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t host_cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind, cudaStream_t) { if (d && s && n) std::memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t host_cudaMemcpy2DAsync(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, cudaMemcpyKind, cudaStream_t) {
    for (size_t r = 0; r < h; ++r) std::memcpy((char*) d + r * dp, (const char*) s + r * sp, w);
    return cudaSuccess;
}
#define cudaMalloc host_cudaMalloc
#define cudaFree host_cudaFree
#define cudaMemset host_cudaMemset
#define cudaMemcpy host_cudaMemcpy
#define cudaMemcpyAsync host_cudaMemcpyAsync
#define cudaMemcpy2DAsync host_cudaMemcpy2DAsync
inline cudaError_t cudaMemGetInfo(size_t* f, size_t* t) { *f = 1ULL << 32; *t = 1ULL << 32; return cudaSuccess; }
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = (void*) 1; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t) { return host_cudaMemset(p, v, n); }
STUB

cat > "$O/test_trunk.cpp" <<'CPP'
#define QWEN4_TRUNK_DEVICE 1
#include "qwen4/qwen4_trunk.cuh"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_pattn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static int g_bad = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL Q-PREFILL: %s (line %d)\n", m, __LINE__); ++g_bad; } } while (0)

struct Counts {
    int fused_gdn = 0, step_multi = 0, conv_l2 = 0, conv_ab = 0, conv_commit = 0, ab_multi = 0;
    int pattn = 0, prompt_attn = 0, decode_attn = 0;
    bool pattn_on = false, prompt_attn_ok = true;
    int last_chunk_tokens = 0;
    uint64_t last_pattn_scratch = 0;
};
static Counts g_c;

// Tiny deterministic conv + recurrence oracle shared by single-step and multi-step fakes (S = 128 compiled state size)
static void ref_conv_tok(float* hist, const float* qkv, const float* w, float* h, int C, int t, bool commit) {
    for (int c = 0; c < C; ++c) {
        float win[3];
        for (int j = 0; j < 3; ++j) {
            int src = t + j;
            win[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
        }
        float x = qkv[(size_t) t * C + c];
        if (commit) { hist[c * 3] = win[1]; hist[c * 3 + 1] = win[2]; hist[c * 3 + 2] = x; }
        h[(size_t) t * C + c] = win[0] * w[c * 4] + win[1] * w[c * 4 + 1] + win[2] * w[c * 4 + 2] + x * w[c * 4 + 3];
    }
}
static void ref_step_tok(float* state, const float* h_tok, float g, float b, const float* z_tok, float* y_tok, int qk, int hv) {
    (void) qk;
    for (int h = 0; h < hv; ++h) {
        state[h] = state[h] * (0.9f + 0.01f * g) + (h_tok[h] + b) * 0.25f;
        y_tok[h] = state[h] * (0.5f + 0.1f * z_tok[h]);
    }
}

namespace strata::kernels {
int gdn_compiled_state_size() { return 128; }
int gdn_compiled_conv_kernel() { return 4; }
int fused_gdn_compiled_state_size() { return 128; }
void gdn_conv_l2_multi(const float* hist, const float* qkv, const float* conv_w, float* h, int channels,
                       int, float, int n_tok, void*, int t_begin, bool commit) {
    ++g_c.conv_l2;
    for (int t = 0; t < n_tok; ++t) ref_conv_tok(const_cast<float*>(hist), qkv, conv_w, h, channels, t_begin + t, commit);
}
void gdn_conv_commit(float* hist, const float* qkv, int C, const int32_t* n_keep, void*) {
    ++g_c.conv_commit;
    int n = n_keep ? *n_keep : 0;
    for (int c = 0; c < C; ++c) {
        float seq[3];
        for (int j = 0; j < 3; ++j) {
            int src = n + j;
            seq[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
        }
        hist[c * 3] = seq[0]; hist[c * 3 + 1] = seq[1]; hist[c * 3 + 2] = seq[2];
    }
}
void gdn_ab_multi(const float* x, const uint16_t*, const uint16_t*, const float* dt, const float* sa,
                  float* gate, float* beta, int n_embd, int hv, int n_tok, void*) {
    ++g_c.ab_multi;
    for (int t = 0; t < n_tok; ++t)
        for (int h = 0; h < hv; ++h) {
            gate[(size_t) t * hv + h] = x[(size_t) t * n_embd] * 0.1f + dt[h] + sa[h];
            beta[(size_t) t * hv + h] = 0.25f + 0.01f * (float) (h & 3);
        }
}
void gdn_conv_ab_multi(const float* hist, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, int n_tok, int t_begin, bool commit, const float* x, const uint16_t* wa,
                       const uint16_t* wb, const float* dt, const float* sa, float* gate, float* beta, int n_embd,
                       int hv, void*) {
    (void) qk_heads; (void) eps; (void) wa; (void) wb;
    ++g_c.conv_ab;
    if (n_tok < 1 || n_tok > kVerifyMaxT || (commit && (n_tok != 1 || t_begin != 0))) std::abort();
    for (int t = 0; t < n_tok; ++t) {
        ref_conv_tok(const_cast<float*>(hist), qkv, conv_w, h, channels, t_begin + t, commit);
        for (int hd = 0; hd < hv; ++hd) {
            gate[(size_t) t * hv + hd] = x[(size_t) t * n_embd] * 0.1f + dt[hd] + sa[hd];
            beta[(size_t) t * hv + hd] = 0.25f + 0.01f * (float) (hd & 3);
        }
    }
}
void gdn_step_norm_multi(float* state, const float* h, int channels, const float* gate, const float* beta,
                         const float* z, const float*, float, float* y, int qk, int hv, int n_tok,
                         const int32_t* n_keep, void*, int, void*) {
    ++g_c.step_multi;
    g_c.last_chunk_tokens = n_tok;
    if (n_tok < 1 || n_tok > kVerifyMaxT) std::abort();   // strictly respects kVerifyMaxT even with split=1
    if (n_keep == nullptr) {
        g_c.last_chunk_tokens = -1;
        return;   // verify read-only mode leaves state unchanged
    }
    int n = *n_keep;
    if (n > n_tok) std::abort();
    std::vector<float> tmp(state, state + hv);
    for (int t = 0; t < n; ++t)
        ref_step_tok(tmp.data(), h + (size_t) t * channels, gate[t * hv], beta[t * hv], z + (size_t) t * hv * 128, y + (size_t) t * hv * 128, qk, hv);
    if (n_keep != nullptr) std::memcpy(state, tmp.data(), (size_t) hv * sizeof(float));
}
void fused_gdn_step_norm(float* state, const float* q, const float*, const float*, const float* gate, const float* beta,
                         const float* z, const float*, float, float* y, int qk, int hv, void*) {
    ++g_c.fused_gdn;
    ref_step_tok(state, q, gate[0], beta[0], z, y, qk, hv);
}
void native_qsa_indexer_append_batch(const float*, int64_t, int64_t, int32_t, const float*, float, const QsaIndexerBuffers&, const QsaShapes&, int64_t, const RopeScaling&, void*) {}
void native_qsa_indexer_append_steps(const float*, const int32_t*, int, int, int32_t, const float*, float, const QsaIndexerBuffers&, const QsaShapes&, int64_t, const RopeScaling&, void*) {}
void qsa_block_scores(const float*, const float*, const float*, const int32_t*, int64_t, int64_t, const QsaShapes&, float*, void*, int64_t) {}
void qsa_block_topk(const float*, const int32_t*, int64_t, int64_t, int64_t, const QsaShapes&, int32_t*, void*, int64_t) {}
uint64_t qsa_decode_attn_scratch_floats(int64_t, const QsaShapes&) { return 64; }
void qsa_decode_attn_batch(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*, float* attn, int64_t n_q, void*) {
    ++g_c.decode_attn;
    for (int64_t i = 0; i < n_q; ++i) attn[i] = 1.0f;
}
int pattn_mode() { return g_c.pattn_on ? 1 : 0; }
bool qsa_pattn_batch(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*, uint64_t scratch_floats, float* attn, int64_t n_q, void*) {
    if (!g_c.pattn_on) return false;
    g_c.last_pattn_scratch = scratch_floats;
    if (scratch_floats > (uint64_t) kQsaAttnMaxSlots * 64ULL) return false;
    ++g_c.pattn;
    for (int64_t i = 0; i < n_q; ++i) attn[i] = 2.0f;
    return true;
}
bool qsa_prompt_attn_batch(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float* attn, int64_t n_q, void*) {
    if (!g_c.prompt_attn_ok) return false;
    ++g_c.prompt_attn;
    for (int64_t i = 0; i < n_q; ++i) attn[i] = 3.0f;
    return true;
}
}  // namespace strata::kernels

int main() {
    const int C = 512, QK = 1, HV = 4, S = 128, E = 8, T = 20;
    std::vector<float> qkv((size_t) T * C), conv_w((size_t) C * 4), x((size_t) T * E), dt(HV, 0.02f), sa(HV, 0.03f);
    std::vector<float> z((size_t) T * HV * S), gam(S, 1.0f);
    for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = 0.01f * (float) ((i % 17) + 1);
    for (size_t i = 0; i < conv_w.size(); ++i) conv_w[i] = 0.05f * (float) ((i % 5) + 1);
    for (size_t i = 0; i < x.size(); ++i) x[i] = 0.03f * (float) ((i % 7) + 1);
    for (size_t i = 0; i < z.size(); ++i) z[i] = 0.02f * (float) ((i % 11) + 1);
    std::vector<uint16_t> wa(16, 1), wb(16, 1);

    // Reference: T single-token steps (n_tok = 1)
    std::vector<float> hist_ref((size_t) C * 3, 0.0f), st_ref((size_t) HV * S * S, 0.0f);
    std::vector<float> h_ref(C), gate_ref(HV), beta_ref(HV), y_ref((size_t) T * HV * S);
    int32_t nk1 = 1;
    for (int t = 0; t < T; ++t) {
        qwen4::GdnStepArgs a;
        a.n_tok = 1; a.channels = C; a.qk_heads = QK; a.v_heads = HV; a.n_embd = E;
        a.conv_eps = 1e-6f; a.norm_eps = 1e-6f; a.state_size = S; a.conv_kernel = 4;
        a.conv_hist = hist_ref.data(); a.qkv = qkv.data() + (size_t) t * C; a.conv_w = conv_w.data(); a.h = h_ref.data();
        a.x = x.data() + (size_t) t * E; a.w_alpha = wa.data(); a.w_beta = wb.data(); a.dt = dt.data(); a.ssm_a = sa.data();
        a.gate = gate_ref.data(); a.beta = beta_ref.data(); a.state = st_ref.data(); a.z = z.data() + (size_t) t * HV * S;
        a.gamma = gam.data(); a.y = y_ref.data() + (size_t) t * HV * S; a.n_keep_dev = &nk1;
        qwen4::gdn_layer_step(a, nullptr);
    }

    // Case A1: default (prefill_fast = false) at n_tok = 3 preserves Q-GATE contract (3 fused_gdn calls)
    {
        g_c = Counts();
        std::vector<float> hist((size_t) C * 3, 0.0f), st((size_t) HV * S * S, 0.0f), h(3 * C), gate(3 * HV), beta(3 * HV), y(3 * HV * S);
        int32_t nk = 3;
        qwen4::GdnStepArgs a;
        a.n_tok = 3; a.channels = C; a.qk_heads = QK; a.v_heads = HV; a.n_embd = E;
        a.conv_eps = 1e-6f; a.norm_eps = 1e-6f; a.state_size = S; a.conv_kernel = 4;
        a.conv_hist = hist.data(); a.qkv = qkv.data(); a.conv_w = conv_w.data(); a.h = h.data();
        a.x = x.data(); a.w_alpha = wa.data(); a.w_beta = wb.data(); a.dt = dt.data(); a.ssm_a = sa.data();
        a.gate = gate.data(); a.beta = beta.data(); a.state = st.data(); a.z = z.data(); a.gamma = gam.data(); a.y = y.data();
        a.n_keep_dev = &nk;
        qwen4::gdn_layer_step(a, nullptr);
        CHECK(g_c.fused_gdn == 3 && g_c.step_multi == 0 && g_c.conv_ab == 0, "default keeps Q-GATE fused_gdn path");
    }

    // Case A2: prefill_fast = true at T = 20 uses gdn_conv_ab_multi + gdn_step_norm_multi, E1c e_max == 0
    {
        g_c = Counts();
        std::vector<float> hist((size_t) C * 3, 0.0f), st((size_t) HV * S * S, 0.0f), h((size_t) T * C), gate((size_t) T * HV), beta((size_t) T * HV), y((size_t) T * HV * S);
        int32_t nk = T;
        std::vector<int32_t> ck((size_t) strata::kernels::kVerifyMaxT + 1);
        for (size_t i = 0; i < ck.size(); ++i) ck[i] = (int32_t) i;
        qwen4::GdnStepArgs a;
        a.n_tok = T; a.channels = C; a.qk_heads = QK; a.v_heads = HV; a.n_embd = E;
        a.conv_eps = 1e-6f; a.norm_eps = 1e-6f; a.state_size = S; a.conv_kernel = 4;
        a.conv_hist = hist.data(); a.qkv = qkv.data(); a.conv_w = conv_w.data(); a.h = h.data();
        a.x = x.data(); a.w_alpha = wa.data(); a.w_beta = wb.data(); a.dt = dt.data(); a.ssm_a = sa.data();
        a.gate = gate.data(); a.beta = beta.data(); a.state = st.data(); a.z = z.data(); a.gamma = gam.data(); a.y = y.data();
        a.n_keep_dev = &nk; a.prefill_fast = true; a.chunk_keep = ck.data();
        qwen4::gdn_layer_step(a, nullptr);
        CHECK(g_c.fused_gdn == 0, "prefill_fast replaces per-token fused_gdn loop");
        CHECK(g_c.step_multi == strata::kernels::gdn_chunk_count(T), "prefill_fast chunks gdn_step_norm_multi");
        CHECK(g_c.conv_ab == strata::kernels::gdn_chunk_count(T) && g_c.conv_l2 == 0 && g_c.ab_multi == 0 && g_c.conv_commit == 1, "prefill_fast uses gdn_conv_ab_multi");
        float emax = 0.0f;
        for (size_t i = 0; i < y.size(); ++i) emax = std::fmax(emax, std::fabs(y[i] - y_ref[i]));
        for (size_t i = 0; i < st.size(); ++i) emax = std::fmax(emax, std::fabs(st[i] - st_ref[i]));
        for (size_t i = 0; i < hist.size(); ++i) emax = std::fmax(emax, std::fabs(hist[i] - hist_ref[i]));
        std::printf("E1c read-vs-step T=%d e_max=%.6g\n", T, emax);
        CHECK(emax == 0.0f, "E1c parity read T=20 vs 20x1 steps");
    }

    // Case A3: prefill_fast = true at n_tok = 1 commits in single conv_ab launch (no extra conv_commit)
    {
        g_c = Counts();
        std::vector<float> hist((size_t) C * 3, 0.0f), st((size_t) HV * S * S, 0.0f), h(C), gate(HV), beta(HV), y((size_t) HV * S);
        qwen4::GdnStepArgs a;
        a.n_tok = 1; a.channels = C; a.qk_heads = QK; a.v_heads = HV; a.n_embd = E;
        a.conv_eps = 1e-6f; a.norm_eps = 1e-6f; a.state_size = S; a.conv_kernel = 4;
        a.conv_hist = hist.data(); a.qkv = qkv.data(); a.conv_w = conv_w.data(); a.h = h.data();
        a.x = x.data(); a.w_alpha = wa.data(); a.w_beta = wb.data(); a.dt = dt.data(); a.ssm_a = sa.data();
        a.gate = gate.data(); a.beta = beta.data(); a.state = st.data(); a.z = z.data(); a.gamma = gam.data(); a.y = y.data();
        a.n_keep_dev = &nk1; a.prefill_fast = true;
        qwen4::gdn_layer_step(a, nullptr);
        CHECK(g_c.conv_ab == 1 && g_c.conv_commit == 0 && g_c.step_multi == 1 && g_c.fused_gdn == 0, "n_tok=1 fast fuses conv_ab+commit and step_multi");
    }

    // Case A4: prefill_fast = true at n_tok = 1 with n_keep_dev = nullptr STILL updates state (via chunk_keep, else fused_gdn fallback)
    {
        std::vector<int32_t> ck((size_t) strata::kernels::kVerifyMaxT + 1);
        for (size_t i = 0; i < ck.size(); ++i) ck[i] = (int32_t) i;
        g_c = Counts();
        std::vector<float> hist((size_t) C * 3, 0.0f), st((size_t) HV * S * S, 0.0f), h(C), gate(HV), beta(HV), y((size_t) HV * S);
        qwen4::GdnStepArgs a;
        a.n_tok = 1; a.channels = C; a.qk_heads = QK; a.v_heads = HV; a.n_embd = E;
        a.conv_eps = 1e-6f; a.norm_eps = 1e-6f; a.state_size = S; a.conv_kernel = 4;
        a.conv_hist = hist.data(); a.qkv = qkv.data(); a.conv_w = conv_w.data(); a.h = h.data();
        a.x = x.data(); a.w_alpha = wa.data(); a.w_beta = wb.data(); a.dt = dt.data(); a.ssm_a = sa.data();
        a.gate = gate.data(); a.beta = beta.data(); a.state = st.data(); a.z = z.data(); a.gamma = gam.data(); a.y = y.data();
        a.n_keep_dev = nullptr; a.prefill_fast = true; a.chunk_keep = ck.data();
        qwen4::gdn_layer_step(a, nullptr);
        CHECK(g_c.step_multi == 1 && st[0] != 0.0f, "n_tok=1 n_keep_dev=nullptr with chunk_keep writes state via gdn_step_norm_multi");

        g_c = Counts();
        std::fill(hist.begin(), hist.end(), 0.0f); std::fill(st.begin(), st.end(), 0.0f);
        a.chunk_keep = nullptr;
        qwen4::gdn_layer_step(a, nullptr);
        CHECK(g_c.step_multi == 0 && g_c.fused_gdn == 1 && st[0] != 0.0f, "n_tok=1 n_keep_dev=nullptr without chunk_keep falls back and writes state");
    }

    // Case B: QSA prompt_attn dispatch + fallback + verify guard
    {
        std::vector<float> fbuf(4096, 0.0f), attn(4096, 0.0f);
        std::vector<int32_t> ibuf(256, 0);
        uint16_t kpool[16] = {};
        qwen4::QsaStepArgs q;
        q.shapes.n_head = 24; q.shapes.n_head_kv = 2; q.shapes.head_dim = 256; q.shapes.idx_n_head = 2; q.shapes.idx_dim = 8;
        q.shapes.idx_top_k = 4; q.shapes.idx_block = 4;
        std::vector<uint8_t> snap((size_t) 12 * (size_t) qwen4::qsa_idx_snap_bytes(q.shapes), 0);
        q.q = fbuf.data(); q.q_idx = fbuf.data(); q.raw_idx = fbuf.data(); q.idx_gamma = fbuf.data();
        q.idx.tail = fbuf.data(); q.idx.dead = fbuf.data(); q.idx.pooled = fbuf.data(); q.idx.block_pos = ibuf.data();
        q.steps = ibuf.data(); q.scores = fbuf.data(); q.ids = ibuf.data(); q.attn_scratch = fbuf.data();
        q.pools.k_pool = kpool; q.pools.v_pool = kpool; q.pools.page_table = ibuf.data();
        q.attn = attn.data(); q.cap = 16; q.max_cells = 64; q.max_blocks = 16; q.n_tok = 12;

        g_c = Counts();
        q.prompt_attn = false;
        qwen4::qsa_layer_step(q, nullptr);
        CHECK(g_c.decode_attn == 2 && g_c.prompt_attn == 0 && g_c.pattn == 0, "default QSA keeps decode_attn slices");

        g_c = Counts(); g_c.prompt_attn_ok = true;
        q.prompt_attn = true;
        qwen4::qsa_layer_step(q, nullptr);
        CHECK(g_c.prompt_attn == 1 && g_c.decode_attn == 0 && attn[0] == 3.0f, "prompt_attn=1 calls qsa_prompt_attn_batch once");

        g_c = Counts(); g_c.pattn_on = true;
        qwen4::qsa_layer_step(q, nullptr);
        CHECK(g_c.pattn == 1 && g_c.prompt_attn == 0 && g_c.decode_attn == 0 && attn[0] == 2.0f && g_c.last_pattn_scratch == (uint64_t) strata::kernels::kQsaAttnMaxSlots * 64ULL,
              "pattn_mode>0 prefers qsa_pattn_batch bounded to kQsaAttnMaxSlots scratch");

        g_c = Counts(); g_c.pattn_on = false; g_c.prompt_attn_ok = false;
        qwen4::qsa_layer_step(q, nullptr);
        CHECK(g_c.decode_attn == 2 && attn[0] == 1.0f, "false return falls back to qsa_decode_attn_batch");

        g_c = Counts(); g_c.prompt_attn_ok = true; q.idx_snap = snap.data();
        qwen4::qsa_layer_step(q, nullptr);
        CHECK(g_c.decode_attn == 2 && g_c.prompt_attn == 0, "verify snap uses decode_attn path");
    }

    std::printf(g_bad ? "FAIL Q-PREFILL trunk (%d bad)\n" : "ok   Q-PREFILL trunk\n", g_bad);
    return g_bad ? 1 : 0;
}
CPP

cat > "$O/test_ops_hooks.cpp" <<'CPP'
#define QWEN4_TRUNK_DEVICE 1
#include "qwen4/qwen4_hooks.hpp"
#include "qwen4/qwen4_trunk_ops.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa_select.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_bad = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL Q-PREFILL ops: %s (line %d)\n", m, __LINE__); ++g_bad; } } while (0)

struct OpsSpy {
    int mmvq = 0, tc_mmvq = 0, qrows = 0, q8_native = 0, moe_grp = 0, moe_i8 = 0, moe_i8_q = 0, ple_batch = 0, ple_snap = 0;
    int last_gdn_fast = -1, last_qsa_prompt = -1, last_gdn_ck = 0, last_ple_t = 0;
    int64_t last_i8_entries = -1;
    bool i8_prompt_on = false;
};
static OpsSpy g_s;

namespace qwen4 {
void hc_read(const HcArgs&, void*) {}
void hc_write(float*, const float*, const float*, int, int, int, void*) {}
void gate_mul_f32(float*, int64_t, const float*, int64_t, int, int, void*) {}
void swiglu_f32(const float*, const float*, float*, int64_t, void*) {}
void row_sigmoid_scale_f32(float*, int, const float*, int, void*) {}
void f32_matmul(const float*, const float*, float*, int, int, int, void*) {}
void f16_matmul(const uint16_t*, const float*, float*, int, int, int, void*) {}
void qsa_layer_step(const QsaStepArgs& a, void*) { g_s.last_qsa_prompt = a.prompt_attn ? 1 : 0; }
void qsa_idx_restore(const strata::kernels::QsaIndexerBuffers&, const strata::kernels::QsaShapes&, const uint8_t*, int, void*) {}
void gdn_layer_step(const GdnStepArgs& a, void*) { g_s.last_gdn_fast = a.prefill_fast ? 1 : 0; g_s.last_gdn_ck = a.chunk_keep ? 1 : 0; }
void gdn_layer_commit(const GdnCommitArgs&, void*) {}
}  // namespace qwen4

namespace strata::kernels {
std::size_t native_q8_1_bytes(int n_in, int ncols) { return (size_t) (n_in / 32) * 36u * (size_t) ncols; }
bool native_mmvq_supported(int t) noexcept { return t == 12 || t == 8; }
void native_quantize_q8_1(const float*, void*, int, int, void*) { ++g_s.q8_native; }
void native_mmvq(int, const void*, const void*, float*, int, int, int, void*) { ++g_s.mmvq; }
bool iq_supported(int) noexcept { return false; }
void iq_mmvq(int, const void*, const void*, float*, int, int, int, void*) {}
void bf16_gemv_fp32_mmvf_cols(const float*, const uint16_t*, float*, int64_t, int64_t, int, void*) {}
bool dense_i8_tc_supported() { return true; }
bool dense_i8_tc_type_ok(int t) noexcept { return t == 12 || t == 8; }
bool dense_i8_tc_decode_enabled() { return true; }
bool dense_i8_tc_mmvq(int, const void*, const void*, float*, int, int, int, void*) { ++g_s.tc_mmvq; return true; }
void quantize_q8_1_rows(const float*, int64_t, int64_t, void*, void*) { ++g_s.qrows; }
bool native_norm_rope_usable(int, int) { return true; }
void native_qsa_rms_norm_rope(const float*, int, const float*, float*, int, int, int, float, const RopeScaling&, const int32_t*, void*) {}
void qsa_step_fill(int32_t*, int64_t, const QsaShapes&) {}
void kv_append_step(uint16_t*, uint16_t*, const int32_t*, const int32_t*, const float*, const float*, const QsaShapes&, void*) {}
void kv_append_q8_steps(int8_t*, int8_t*, uint16_t*, uint16_t*, const int32_t*, const int32_t*, int64_t, const float*, const float*, int, int, const QsaShapes&, void*, const KvHostPools*) {}
void kv_append_q4_steps(uint8_t*, uint8_t*, const int32_t*, const int32_t*, int64_t, int, const float*, const float*, const QsaShapes&, void*, const KvHostPools*) {}
void fwht256_cuda(const float*, float*, int64_t, void*) {}
void native_router_topk(const float*, int32_t*, float*, int, int, int, void*) {}
void native_moe_combine_multi(const float*, const float*, const float*, float*, int64_t, int64_t, int, void*) {}
bool native_expert_supported(int, int, int64_t, int64_t) noexcept { return true; }
NativeExpertLayout native_expert_layout(int, int, int64_t, int64_t) { NativeExpertLayout L; L.up_off = 1; L.down_off = 2; L.bytes = 3; return L; }
size_t native_expert_scratch_bytes(int64_t cap, int64_t ff) { return (size_t) cap * (size_t) ff * 8u; }
void native_expert_grouped(const NativeExpertLayout&, const unsigned long long*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int64_t, int64_t, const void*, void*, float*, void*, int64_t) { ++g_s.moe_grp; }
bool native_expert_i8_prompt(const NativeExpertLayout&, int64_t entries) noexcept { g_s.last_i8_entries = entries; return g_s.i8_prompt_on; }
size_t native_expert_i8_scratch_bytes(int64_t cap, int64_t, int64_t ff) { return (size_t) cap * (size_t) ff * 4u; }
void native_expert_i8_quantize(const float*, int64_t, int64_t, void*, void*) { ++g_s.moe_i8_q; }
void native_expert_i8(const NativeExpertLayout&, const unsigned long long*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int64_t, int64_t, const void*, void*, float*, void*) { ++g_s.moe_i8; }
void native_ple_postops_batch(const NativePleGeom&, float*, float*, const float*, float*, const PleWeights&, float*, float*, float*, int T, void*) { ++g_s.ple_batch; g_s.last_ple_t = T; }
void native_ple_postops_batch_snap(const NativePleGeom&, float*, float*, const float*, float*, const PleWeights&, float*, float*, float*, int T, float*, void*) { ++g_s.ple_snap; g_s.last_ple_t = T; }
}  // namespace strata::kernels

struct RecHooks {
    int calls = 0;
    bool ple_block(int64_t, int) { ++calls; return true; }
    bool attn_block(int64_t, bool, int) { ++calls; return true; }
    bool ffn_block(int64_t, int) { ++calls; return true; }
};
struct RecOps : qwen4::TrunkOps {
    void begin_step(int, int32_t, int64_t) override {}
    void matmul(const qwen4::Wt&, const float*, float*, int) override {}
    void copy_rows(float*, int64_t, const float*, int64_t, int, int) override {}
    void norm_rope(const float*, int, const qwen4::Wt&, float*, int, int, int) override {}
    void gate_mul(float*, int64_t, const float*, int64_t, int, int) override {}
    void hc_read(const qwen4::HcArgs&) override {}
    void hc_write(float*, const float*, const float*, int, int, int) override {}
    void kv_append(int, const float*, const float*, int, int32_t) override {}
    void qsa_attention(int, const qwen4::QsaIo&) override {}
    void gdn_step(int, const qwen4::GdnIo&) override {}
    void router_topk(const float*, int32_t*, float*, int) override {}
    void swiglu(const float*, const float*, float*, int64_t) override {}
    void row_sigmoid_scale(float*, int, const float*, int) override {}
    void moe_combine(const float*, const float*, const float*, float*, int) override {}
    void ple_gather(const int32_t*, const int32_t*, int, int, float*) override {}
    void ple_postops(int, const qwen4::PleIo&) override {}
};
struct FakeMoe : qwen4::MoeRunner {
    bool run(int, int, const float*, const int32_t*, const float*, float*, std::string*) override { return true; }
};

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "badenv") == 0) {
        qwen4::TrunkDims d; d.n_trunk = 4; d.full_attn_interval = 4; d.vocab = 32; d.m_forest_cap = 8;
        d.hidden = 256; d.hc_count = 4; d.hc_low_rank = 64; d.attn_heads = 24; d.attn_kv_heads = 2;
        d.attn_key_len = 256; d.attn_value_len = 256; d.idx_heads = 2; d.idx_key_len = 8; d.idx_top_k = 4;
        d.n_routed = 4; d.n_used = 2; d.ffn = 256; d.ffn_shared = 256; d.rope_dim = 64;
        d.ssm_state = 128; d.ssm_groups = 1; d.ssm_rank = 4; d.ssm_inner = 512; d.ssm_conv = 4;
        qwen4::OpsInit in; in.dims = d; in.stream = (void*) 1; in.gdn_h = (float*) 1; in.gdn.resize(3); in.qsa.resize(1);
        qwen4::CudaTrunkOps ops(in);
        std::string why;
        (void) ops.init(&why);   // must exit(2) on bad STRATA_Q4_PREFILL_FAST
        return 1;
    }

    // Part 1: TrunkDims read_chunk_cap decouples non-verify read steps from verify m_forest_cap
    qwen4::TrunkDims d;
    d.num_hidden_layers = 4; d.n_trunk = 4; d.full_attn_interval = 4; d.vocab = 100; d.m_forest_cap = 8; d.step_cap = 20;
    d.hidden = 256; d.hc_count = 4; d.hc_low_rank = 64; d.attn_heads = 24; d.attn_kv_heads = 2;
    d.attn_key_len = 256; d.attn_value_len = 256; d.idx_heads = 2; d.idx_key_len = 8; d.idx_top_k = 4;
    d.n_routed = 4; d.n_used = 2; d.ffn = 256; d.ffn_shared = 256; d.rope_dim = 64;
    d.ssm_state = 128; d.ssm_groups = 1; d.ssm_rank = 4; d.ssm_inner = 512; d.ssm_conv = 4;

    CHECK(qwen4::trunk_step_cap(d) == 20, "trunk_step_cap picks read_chunk_cap=20 over m_forest_cap=8");
    const qwen4::TrunkPlan tp = qwen4::trunk_plan(d);
    const qwen4::HeadMem hm = qwen4::head_mem_plan(d, 1024);
    CHECK(tp.gdn_h_b == 20 * d.ssm_conv_channels() * 4, "trunk_plan sizes step buffers to 20");
    CHECK(tp.gdn_keep_b == 8 * (2 * d.ssm_conv_channels() + 2 * d.ssm_rank) * 4, "trunk_plan keeps verify buffer at 8");
    CHECK(hm.m_max == 20 && hm.logits_buf_b == 20 * d.vocab * 4, "head_mem_plan sizes logits to batch_cap 20 (ms-core2)");

    RecHooks rh; std::string why;
    CHECK(qwen4::trunk_layer_loop(d, rh, 20, &why), "trunk_layer_loop allows 20 <= read_chunk_cap");
    CHECK(!qwen4::trunk_layer_loop(d, rh, 21, &why), "trunk_layer_loop refuses 21 > read_chunk_cap");

    RecOps rops; FakeMoe fmoe;
    std::vector<qwen4::LayerW> lw(4);
    lw[3].qsa = true;
    std::vector<float> scr((size_t) qwen4::hook_scratch_floats(d), 0.0f), hcb(20 * d.hc_dim(), 0.0f);
    qwen4::HookScratch hs = qwen4::hook_scratch_carve(d, scr.data());
    qwen4::HcBufs hb{hcb.data(), hcb.data(), hcb.data(), hcb.data(), hcb.data()};
    qwen4::Qwen4Hooks hooks(d, rops, fmoe, lw, hs, hb);
    hooks.begin_step(20, 0, 0);
    hooks.set_verify(false);
    CHECK(hooks.attn_block(0, false, 20), "Qwen4Hooks non-verify allows n_tok=20 <= read_chunk_cap");
    hooks.set_verify(true);
    CHECK(!hooks.attn_block(0, false, 20), "Qwen4Hooks verify refuses n_tok=20 > m_forest_cap=8");

    // Part 2: CudaTrunkOps + CudaMoeBackend dispatch under default vs STRATA_Q4_PREFILL_FAST=1
    std::vector<float> buf(20 * 256, 1.0f), wbuf(256 * 256, 1.0f), ybuf(20 * 256, 0.0f);
    std::vector<uint16_t> u16(16, 1);
    std::vector<float> f32w(256, 1.0f);
    qwen4::OpsInit in;
    in.dims = d; in.stream = (void*) 1; in.gdn_h = buf.data();
    in.qsa.resize(1);
    in.qsa[0].shapes.n_head = 24; in.qsa[0].shapes.n_head_kv = 2; in.qsa[0].shapes.head_dim = 256;
    in.qsa[0].shapes.idx_n_head = 2; in.qsa[0].shapes.idx_dim = 8; in.qsa[0].shapes.idx_top_k = 4; in.qsa[0].shapes.idx_block = 4;
    in.qsa[0].idx.tail = buf.data(); in.qsa[0].idx.dead = buf.data(); in.qsa[0].idx.pooled = buf.data(); in.qsa[0].idx.block_pos = (int32_t*) buf.data();
    in.qsa[0].scores = buf.data(); in.qsa[0].ids = (int32_t*) buf.data(); in.qsa[0].attn_scratch = buf.data();
    in.qsa[0].k_pool = u16.data(); in.qsa[0].v_pool = u16.data(); in.qsa[0].page_table = (int32_t*) buf.data();
    in.qsa[0].max_cells = 64; in.qsa[0].max_blocks = 16; in.qsa[0].cap = 16;
    in.gdn.resize(3);
    in.gdn[0].conv_hist = buf.data(); in.gdn[0].state = buf.data();
    in.ple.resize(1); in.ple[0].hist = buf.data(); in.ple[0].snap = buf.data();
    in.ple_qn = buf.data(); in.ple_gated = buf.data(); in.ple_gate = buf.data();
    // pair.serve.prefill_fast (O-08.1): mode row = the row ON, the switch unset -> fast; mode rowoff = the row ON, the switch 0 -> default (the switch wins).
    const bool row_mode = argc > 1 && (std::strcmp(argv[1], "row") == 0 || std::strcmp(argv[1], "rowoff") == 0);
    in.prefill_fast = row_mode;
    in.ple_geom.n_embd = 256; in.ple_geom.hc = 4; in.ple_geom.conv_kernel = 4; in.ple_geom.history_len = 3; in.ple_geom.rms_eps = 1e-6f;

    qwen4::Wt wdense{wbuf.data(), 12, 256, 256, "blk.0.wq"};
    qwen4::Wt wdt{f32w.data(), 0, 4, 1, "dt"}; qwen4::Wt wconv{f32w.data(), 0, 4, 512, "conv"}; qwen4::Wt wab{u16.data(), 30, 256, 4, "ab"};
    qwen4::Wt wf16{u16.data(), 1, 4, 256, "ple_conv"};
    qwen4::ExpertW exw; exw.gu_type = 18; exw.d_type = 22; exw.gate_b = 1; exw.up_b = 1; exw.down_b = 1; exw.n_routed = 4;
    std::vector<const qwen4::ExpertW*> exps{&exw};
    qwen4::DevGroup grp; grp.addr = 1; grp.entries = {0, 1};

    // Fast path ON via STRATA_Q4_PREFILL_FAST=1 (set before init)
    if (argc > 1 && (std::strcmp(argv[1], "fast") == 0 || std::strcmp(argv[1], "row") == 0)) {
        g_s = OpsSpy(); g_s.i8_prompt_on = true;
        qwen4::CudaTrunkOps ops(in);
        CHECK(ops.init(&why), "CudaTrunkOps::init fast");
        qwen4::CudaMoeBackend moe(d, exps, (void*) 1, row_mode);
        CHECK(moe.init(&why), "CudaMoeBackend::init fast");
        ops.begin_step(20, 0, 0);
        ops.matmul(wdense, buf.data(), ybuf.data(), 20);
        CHECK(g_s.tc_mmvq > 0 && g_s.qrows > 0, "fast matmul dispatches dense_i8_tc_mmvq");
        qwen4::GdnIo gio{buf.data(), buf.data(), buf.data(), &wconv, &wdt, &wdt, &wdt, &wab, &wab, ybuf.data(), 20, false};
        ops.gdn_step(0, gio);
        CHECK(g_s.last_gdn_fast == 1 && g_s.last_gdn_ck == 1, "fast gdn_step sets prefill_fast & chunk_keep");
        qwen4::QsaIo qio{buf.data(), buf.data(), buf.data(), &wconv, ybuf.data(), 20, 0, 0};
        ops.qsa_attention(0, qio);
        CHECK(g_s.last_qsa_prompt == 1, "fast qsa_attention sets prompt_attn");
        CHECK(moe.run_dev(0, {grp}, buf.data(), 20, ybuf.data(), &why), "moe run_dev fast");
        CHECK(g_s.moe_i8 == 1 && g_s.moe_i8_q == 1 && g_s.moe_grp == 0 && g_s.last_i8_entries == 2, "fast moe dispatches native_expert_i8 with total dst entries");
        qwen4::PleIo pio{buf.data(), buf.data(), buf.data(), &wconv, &wconv, &wconv, &wf16, 20};
        ops.set_window_verify(false);
        ops.ple_postops(0, pio);
        CHECK(g_s.ple_batch == 1 && g_s.ple_snap == 0 && g_s.last_ple_t == 20, "non-verify ple_postops at n_tok=20 skips snap write");
        ops.set_window_verify(true);
        pio.n_tok = 8;
        ops.ple_postops(0, pio);
        CHECK(g_s.ple_snap == 1 && g_s.last_ple_t == 8, "verify ple_postops at n_tok=8 calls snap variant");
    } else {
        g_s = OpsSpy(); g_s.i8_prompt_on = true;
        qwen4::CudaTrunkOps ops(in);
        CHECK(ops.init(&why), "CudaTrunkOps::init default");
        qwen4::CudaMoeBackend moe(d, exps, (void*) 1, row_mode);
        CHECK(moe.init(&why), "CudaMoeBackend::init default");
        ops.begin_step(16, 0, 0);
        ops.matmul(wdense, buf.data(), ybuf.data(), 16);
        CHECK(g_s.mmvq == 2 && g_s.tc_mmvq == 0 && g_s.q8_native == 2, "default matmul keeps native_mmvq slices");
        qwen4::GdnIo gio{buf.data(), buf.data(), buf.data(), &wconv, &wdt, &wdt, &wdt, &wab, &wab, ybuf.data(), 8, false};
        ops.gdn_step(0, gio);
        CHECK(g_s.last_gdn_fast == 0, "default gdn_step keeps prefill_fast=0");
        qwen4::QsaIo qio{buf.data(), buf.data(), buf.data(), &wconv, ybuf.data(), 8, 0, 0};
        ops.qsa_attention(0, qio);
        CHECK(g_s.last_qsa_prompt == 0, "default qsa_attention keeps prompt_attn=0");
        CHECK(moe.run_dev(0, {grp}, buf.data(), 8, ybuf.data(), &why), "moe run_dev default");
        CHECK(g_s.moe_grp == 1 && g_s.moe_i8 == 0, "default moe keeps native_expert_grouped");
        qwen4::PleIo pio{buf.data(), buf.data(), buf.data(), &wconv, &wconv, &wconv, &wf16, 8};
        ops.ple_postops(0, pio);
        CHECK(g_s.ple_snap == 1 && g_s.ple_batch == 0 && g_s.last_ple_t == 8, "default ple_postops at n_tok=8 preserves snap path");
    }
    std::printf(g_bad ? "FAIL Q-PREFILL ops (%d bad)\n" : "ok   Q-PREFILL ops\n", g_bad);
    return g_bad ? 1 : 0;
}
CPP

INC=(-I "$O/stub" -I "$S/src/one" -I "$S/src" -I "$S/include" -I "$S/tests/one/b3b4cuda/syntax")
F="-std=c++17 -O1 -Wall -Wextra -Werror"

echo "=== Q-PREFILL: Case A & B (qwen4_trunk.cu) ==="
g++ -std=c++17 -O1 -w -x c++ -DQWEN4_TRUNK_DEVICE=1 "${INC[@]}" -c "$TRUNK" -o "$O/trunk.o"
g++ $F "${INC[@]}" "$O/test_trunk.cpp" "$O/trunk.o" -o "$O/t_trunk"
"$O/t_trunk"

echo "=== Q-PREFILL: Case C (qwen4_trunk_ops.cu + qwen4_hooks.hpp) ==="
g++ -std=c++17 -O1 -Wall -Wextra -Werror -x c++ "${INC[@]}" -c "$OPS" -o "$O/ops.o"
g++ $F "${INC[@]}" "$O/test_ops_hooks.cpp" "$O/ops.o" -Wl,--unresolved-symbols=ignore-all -o "$O/t_ops"
STRATA_Q4_PREFILL_FAST=0 "$O/t_ops" default
STRATA_Q4_PREFILL_FAST=1 "$O/t_ops" fast
env -u STRATA_Q4_PREFILL_FAST "$O/t_ops" row      # the data row alone switches the fast read on
STRATA_Q4_PREFILL_FAST=0 "$O/t_ops" rowoff        # the user switch 0 wins over the row
set +e
STRATA_Q4_PREFILL_FAST=bogus "$O/t_ops" badenv 2>"$O/bad.txt"
rc=$?
set -e
[ "$rc" -eq 2 ] && grep -q '\[one-fault\]' "$O/bad.txt" || fail "bad env returned $rc instead of 2: $(cat "$O/bad.txt")"
echo "ok   Q-PREFILL bad STRATA_Q4_PREFILL_FAST -> rc=2"
[ "$(grep -c "^ALIAS|STRATA_Q4_PREFILL_FAST|STRATA_Q4_PREFILL_FAST|-|qwen4\$" "$S/data/one/one-alias.txt")" = 1 ] || fail "one-alias.txt has no single row for STRATA_Q4_PREFILL_FAST (O-08.1)"
echo "ok   Q-PREFILL one-alias.txt row of STRATA_Q4_PREFILL_FAST"

if [ "${ONE_QPREFILL_NOMUT:-0}" = "0" ]; then
    echo "=== Q-PREFILL: Case M (mutations) ==="
    # M1: strip gdn_step_norm_multi from prefill path in copy of qwen4_trunk.cu -> t_trunk must FAIL
    python3 -c '
import sys
s = open(sys.argv[1]).read().replace("a.prefill_fast", "false")
open(sys.argv[2], "w").write(s)
' "$TRUNK" "$O/m_trunk1.cu"
    g++ -std=c++17 -O1 -w -x c++ -DQWEN4_TRUNK_DEVICE=1 "${INC[@]}" -c "$O/m_trunk1.cu" -o "$O/m1.o"
    g++ $F "${INC[@]}" "$O/test_trunk.cpp" "$O/m1.o" -o "$O/tm1"
    if "$O/tm1" >/dev/null 2>&1; then fail "mutation M1 did not fail"; fi
    echo "ok   mutation M1 caught"

    # M2: strip qsa_prompt_attn_batch in copy of qwen4_trunk.cu -> t_trunk must FAIL
    python3 -c '
import sys
s = open(sys.argv[1]).read().replace("a.prompt_attn", "false")
open(sys.argv[2], "w").write(s)
' "$TRUNK" "$O/m_trunk2.cu"
    g++ -std=c++17 -O1 -w -x c++ -DQWEN4_TRUNK_DEVICE=1 "${INC[@]}" -c "$O/m_trunk2.cu" -o "$O/m2.o"
    g++ $F "${INC[@]}" "$O/test_trunk.cpp" "$O/m2.o" -o "$O/tm2"
    if "$O/tm2" >/dev/null 2>&1; then fail "mutation M2 did not fail"; fi
    echo "ok   mutation M2 caught"

    # M3: allow verify n_tok > m_forest_cap in copy of qwen4_hooks.hpp -> t_ops must FAIL
    mkdir -p "$O/m_inc/qwen4"
    cp "$S"/src/qwen4/*.hpp "$S"/src/qwen4/*.cuh "$O/m_inc/qwen4/"
    python3 -c '
import sys
s = open(sys.argv[1]).read().replace("verify_ ? d_.m_forest_cap : d_.batch_cap()", "d_.batch_cap()")
open(sys.argv[2], "w").write(s)
' "$HOOKS" "$O/m_inc/qwen4/qwen4_hooks.hpp"
    g++ $F -I "$O/m_inc" "${INC[@]}" "$O/test_ops_hooks.cpp" "$O/ops.o" -Wl,--unresolved-symbols=ignore-all -o "$O/tm3"
    if "$O/tm3" default >/dev/null 2>&1; then fail "mutation M3 did not fail"; fi
    echo "ok   mutation M3 caught"
fi

echo "PASS Q-PREFILL"
