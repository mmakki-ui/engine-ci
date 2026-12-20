#!/bin/bash
# Q-GATE.sh - E4 unit Q4-OUTPUT: the ordinary GDN step of the Qwen4 trunk gates its output with sigmoid(z), not with SiLU(z). ASD-STE100.
# The model rule: third_party/strata-llama (and the llama.cpp release b12611) src/models/qwen4exp.cpp, build_norm_gated: "sigmoid output gate, not silu".
# The fault (card runs 5, 6 and 8 of 14 Dec 2026; dump run of unit Q4-OUTPUT): the output of GDN layer 0 was the llama.cpp output x z (normed difference 0.0157), not the llama.cpp output
# (difference 2.86): gdn_layer_step called fused_gdn_step_norm_silu (the Qwen3.6 form, kernels/cuda/fused_gdn.cu:18-19). The text was not language.
# Needs g++ only (no CUDA, no card). qwen4_trunk.cu is compiled for the host with the syntax stub; the kernels that gdn_layer_step calls are fakes here. The 2 step fakes record the call.
set -u
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)
O=$(mktemp -d "${TMPDIR:-/tmp}/q_gate.XXXXXX") || exit 1
trap 'rm -rf "$O"' EXIT
fail() { echo "FAIL Q-GATE $*"; exit 1; }
mkdir -p "$O/stub"
cat > "$O/stub/cuda_runtime.h" <<STUB
#pragma once
#include "$S/tests/one/b3b4cuda/syntax/cuda_runtime.h"
inline cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) { *free_b = 0; *total_b = 0; return cudaSuccess; }
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
STUB
INC=(-I "$O/stub" -I "$S/src" -I "$S/include" -I "$S/tests/one/b3b4cuda/syntax")
cat > "$O/gate.cpp" <<'CPP'
#define QWEN4_TRUNK_DEVICE 1
#include <cuda_runtime.h>
#include "qwen4/qwen4_trunk.cuh"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include <cstdio>
#include <vector>
static int g_sigmoid = 0, g_silu = 0;
static std::vector<const float*> g_z;
namespace strata::kernels {
int gdn_compiled_state_size() { return 128; }
int gdn_compiled_conv_kernel() { return 4; }
void gdn_conv_l2_multi(const float*, const float*, const float*, float*, int, int, float, int, void*, int, bool) {}
void gdn_conv_commit(float*, const float*, int, const int32_t*, void*) {}
void gdn_ab_multi(const float*, const uint16_t*, const uint16_t*, const float*, const float*, float*, float*, int, int, int, void*) {}
void gdn_step_norm_multi(float*, const float*, int, const float*, const float*, const float*, const float*, float, float*, int, int, int, const int32_t*, void*, int, void*) {}
void fused_gdn_step_norm(float*, const float*, const float*, const float*, const float*, const float*, const float* z, const float*, float, float*, int, int, void*) { ++g_sigmoid; g_z.push_back(z); }
void fused_gdn_step_norm_silu(float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, float, float*, int, int, void*) { ++g_silu; }
int fused_gdn_compiled_state_size() { return 128; }
}
int main() {
    static float f[1 << 20];
    static uint16_t u[1 << 16];
    static int32_t nk[1];
    qwen4::GdnStepArgs a;
    a.n_tok = 3; a.channels = 8192; a.qk_heads = 16; a.v_heads = 32; a.n_embd = 2048; a.conv_eps = 1e-6f; a.norm_eps = 1e-6f;
    a.conv_hist = f; a.qkv = f; a.conv_w = f; a.h = f; a.x = f; a.w_alpha = u; a.w_beta = u; a.dt = f; a.ssm_a = f; a.gate = f; a.beta = f;
    a.state = f; a.z = f; a.gamma = f; a.y = f; a.state_size = 128; a.conv_kernel = 4; a.n_keep_dev = nk;
    qwen4::gdn_layer_step(a, nullptr);
    bool ok = g_silu == 0 && g_sigmoid == 3 && g_z.size() == 3;
    for (size_t t = 0; ok && t < g_z.size(); ++t) ok = g_z[t] == f + t * 4096;   // z of token t: t x (v_heads x state_size)
    std::printf("%s the output gate of 3 tokens: sigmoid steps %d, SiLU steps %d\n", ok ? "ok  " : "FAIL", g_sigmoid, g_silu);
    return ok ? 0 : 1;
}
CPP
g++ -std=c++17 -c -w -x c++ "${INC[@]}" "$S/src/qwen4/qwen4_trunk.cu" -o "$O/trunk.o" 2> "$O/trunk.err" || fail "the host compile of qwen4_trunk.cu: $(grep -m2 error "$O/trunk.err")"
g++ -std=c++17 -w "${INC[@]}" "$O/gate.cpp" "$O/trunk.o" -Wl,--unresolved-symbols=ignore-all -o "$O/gate" 2> "$O/gate.err" || fail "the host link: $(grep -m3 error "$O/gate.err")"
"$O/gate" || fail "the output gate of the GDN step"
echo "PASS Q-GATE"
