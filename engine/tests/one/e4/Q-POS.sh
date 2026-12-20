#!/bin/bash
# Q-POS.sh - E4 unit Q4-ONE-RUN: the Qwen4 sparse attention step gives the indexer the position of CELL 0 of the sequence (qsa.hpp:247), not the position of the step. ASD-STE100.
# The fault (card run 5 of 14 Dec 2026, commit a9ac739): the first decode step stopped with "native QSA indexer (batch): bad geometry, positions, parameters or scaling:
# pos_base 5 is not a non-negative multiple of the block 4" (box-steps-14dec-q4onerun/out-run5.txt). The prompt had 5 tokens.
# Needs g++ only (no CUDA, no card). qwen4_trunk.cu is compiled for the host with the syntax stub; the kernels that qsa_layer_step calls are fakes here. The indexer fake
# records the arguments and runs the argument check of the kernel (qsa_batch_check.hpp), so it gives the text of the box.
set -u
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)
O=$(mktemp -d "${TMPDIR:-/tmp}/q_pos.XXXXXX") || exit 1
trap 'rm -rf "$O"' EXIT
fail() { echo "FAIL Q-POS $*"; exit 1; }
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
cat > "$O/pos.cpp" <<'CPP'
#define QWEN4_TRUNK_DEVICE 1
#include <cuda_runtime.h>
#include "qwen4/qwen4_trunk.cuh"
#include "strata/kernels/qsa_batch_check.hpp"
#include "strata/kernels/qsa_select.hpp"
#include <cstring>
#include <vector>
static std::vector<long long> g_base, g_p0;
static int g_bad = 0;
namespace strata::kernels {
void native_qsa_indexer_append_batch(const float*, int64_t n, int64_t p0, int32_t pos_base, const float*, float epsilon, const QsaIndexerBuffers&, const QsaShapes& s, int64_t max_cells,
                                     const RopeScaling&, void*) {
    QsaBatchArgs ca;
    ca.idx_dim = s.idx_dim; ca.idx_block = s.idx_block; ca.n_rot = s.n_rot; ca.want_dim = 128; ca.want_block = 4; ca.want_rot = 64;   // D, R, ROT of native_qsa_indexer.cu
    ca.n = n; ca.p0 = p0; ca.max_cells = max_cells; ca.pos_base = pos_base; ca.epsilon = epsilon;
    const std::string why = qsa_batch_problem(ca);
    if (!why.empty()) { std::printf("  kernel: %s\n", why.c_str()); ++g_bad; }
    g_base.push_back(pos_base); g_p0.push_back(p0);
}
void qsa_block_scores(const float*, const float*, const float*, const int32_t*, int64_t, int64_t, const QsaShapes&, float*, void*, int64_t) {}
void qsa_block_topk(const float*, const int32_t*, int64_t, int64_t, int64_t, const QsaShapes&, int32_t*, void*, int64_t) {}
size_t qsa_decode_attn_scratch_floats(int64_t, const QsaShapes&) { return 1; }
void qsa_decode_attn_batch(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*, float*, int64_t, void*) {}
}
// one call of the step as CudaTrunkOps::qsa_attention makes it: a.pos_base is the position of token 0 of the step, a.p0 its cell
static void step(int32_t pos0, int64_t p0, int n_tok, bool window, const char* what, long long want) {
    static float f[4096];
    static int32_t i[4096];
    static std::vector<uint8_t> snap(1 << 20);
    qwen4::QsaStepArgs a;
    a.shapes.n_head = 16; a.shapes.n_head_kv = 2; a.shapes.head_dim = 256; a.shapes.n_rot = 64; a.shapes.idx_n_head = 4; a.shapes.idx_dim = 128;
    a.shapes.idx_block = 4; a.shapes.idx_top_k = 2048; a.shapes.page_size = 4;
    a.q = f; a.q_idx = f; a.raw_idx = f; a.idx_gamma = f; a.eps = 1e-6f; a.steps = i; a.scores = f; a.ids = i; a.attn_scratch = f; a.attn = f;
    a.idx.tail = f; a.idx.dead = f; a.idx.pooled = f; a.idx.block_pos = i;
    a.p0 = p0; a.pos_base = pos0; a.max_cells = 32768; a.max_blocks = 8194; a.cap = 2048; a.n_tok = n_tok;
    a.idx_snap = window ? snap.data() : nullptr;
    g_base.clear(); g_p0.clear();
    const int bad0 = g_bad;
    qwen4::qsa_layer_step(a, nullptr);
    bool ok = g_bad == bad0 && (int) g_base.size() == (window ? n_tok : 1);
    for (size_t k = 0; k < g_base.size(); ++k) ok = ok && g_base[k] == want && g_p0[k] == p0 + (long long) k;
    std::printf("%s %s: pos0 %d, cell %lld, n_tok %d: %zu indexer calls, pos_base %lld (want %lld)\n", ok ? "ok  " : "FAIL", what, pos0, (long long) p0, n_tok, g_base.size(), g_base.empty() ? -1LL : g_base[0], want);
    if (!ok) ++g_bad;
}
int main() {
    step(0, 0, 5, false, "the prompt", 0);
    step(5, 5, 1, false, "the first decode step", 0);
    step(8, 8, 3, true, "a verify window", 0);
    step(13, 5, 1, false, "positions 8 past the cells", 8);
    return g_bad == 0 ? 0 : 1;
}
CPP
g++ -std=c++17 -c -w -x c++ "${INC[@]}" "$S/src/qwen4/qwen4_trunk.cu" -o "$O/trunk.o" 2> "$O/trunk.err" || fail "the host compile of qwen4_trunk.cu: $(grep -m2 error "$O/trunk.err")"
g++ -std=c++17 -w "${INC[@]}" "$O/pos.cpp" "$O/trunk.o" -Wl,--unresolved-symbols=ignore-all -o "$O/pos" 2> "$O/pos.err" || fail "the host link: $(grep -m2 error "$O/pos.err")"
"$O/pos" || fail "the indexer position of the step"
echo "PASS Q-POS"
