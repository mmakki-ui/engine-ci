#!/bin/bash
# Q-NCOLS.sh - FIX-Q4T3 (the fault of the rehearsal job q4-t3 of fin-r18h, tip 73a3244e): CudaTrunkOps::init must give
# native_q8_1_bytes an ncols value in 1 .. MAX_NCOLS of native_mmvq.cu. On the tip it gave kVerifyLongT (16 in a CUDA build
# whose windows hold 8 rows, MAX_NCOLS 8), and strata-qwen4 stopped before READY with
# "native MMVQ requires 1 <= ncols <= MAX_NCOLS". ASD-STE100. Needs g++ only (no CUDA, no card, no box).
# Cases:
#   A (bound)   The script reads the MAX_NCOLS line and the ncols check of validate_shape from native_mmvq.cu. No copy by hand.
#   B (init)    The REAL qwen4_trunk_ops.cu, built for STRATA_VERIFY_MAX_T = 8 (CUDA "auto"), 12 and 16 (HIP "auto"):
#               CudaTrunkOps::init with STRATA_Q4_PREFILL_FAST unset (the default) and = 1 does not throw, and each ncols
#               that it asks is in 1 .. MAX_NCOLS.
#   C (scratch) The q8_1 scratch still holds kVerifyLongT columns of the widest input (the FIX-15 INT8 TC prefill path):
#               with a batch cap of 8 rows, a fast matmul of kVerifyLongT tokens at n_in = max_in takes ONE
#               dense_i8_tc_mmvq launch. The default matmul (the lever OFF) keeps the native_mmvq slices of 8.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)
OPS=${ONE_QNCOLS_OPS:-$S/src/qwen4/qwen4_trunk_ops.cu}
MMVQ=${ONE_QNCOLS_MMVQ:-$S/src/kernels/cuda/native_mmvq.cu}
O=$(mktemp -d "${TMPDIR:-/tmp}/q_ncols.XXXXXX")
trap 'rm -rf "$O"' EXIT
fail() { echo "FAIL Q-NCOLS: $*"; exit 1; }
for f in "$OPS" "$MMVQ"; do [ -f "$f" ] || fail "$f missing"; done

# ---- A. The bound of the real kernel file ----
mkdir -p "$O/inc" "$O/stub"
grep -E '^constexpr int MAX_NCOLS = ' "$MMVQ" > "$O/inc/q_ncols_max.inc" || true
grep -E '^[[:space:]]*if \(ncols < 1 \|\| ncols > MAX_NCOLS\) throw std::invalid_argument\(' "$MMVQ" > "$O/inc/q_ncols_check.inc" || true
[ "$(wc -l < "$O/inc/q_ncols_max.inc")" -eq 1 ] || fail "native_mmvq.cu: not exactly 1 line 'constexpr int MAX_NCOLS = ...'"
[ "$(wc -l < "$O/inc/q_ncols_check.inc")" -eq 1 ] || fail "native_mmvq.cu: not exactly 1 ncols check of validate_shape"
grep -q 'native_q8_1_bytes(int n_in, int ncols) {' "$MMVQ" || fail "native_mmvq.cu: no native_q8_1_bytes(int n_in, int ncols)"
grep -A1 'native_q8_1_bytes(int n_in, int ncols) {' "$MMVQ" | grep -q 'validate_shape(n_in, ncols);' || fail "native_mmvq.cu: native_q8_1_bytes does not call validate_shape"
echo "ok   Q-NCOLS A: bound from native_mmvq.cu: $(tr -s ' ' < "$O/inc/q_ncols_max.inc")"

# ---- Host cuda_runtime stub with real heap allocation (the form of Q-PREFILL.sh) ----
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

cat > "$O/test_ncols.cpp" <<'CPP'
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
#include "strata/kernels/verify_kernels.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static int g_bad = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL Q-NCOLS: %s (line %d)\n", std::string(m).c_str(), __LINE__); ++g_bad; } } while (0)

struct Spy { int q8_calls = 0, max_ncols = 0, mmvq = 0, tc_mmvq = 0, qrows = 0, q8_native = 0; };
static Spy g_s;

namespace qwen4 {
void hc_read(const HcArgs&, void*) {}
void hc_write(float*, const float*, const float*, int, int, int, void*) {}
void gate_mul_f32(float*, int64_t, const float*, int64_t, int, int, void*) {}
void swiglu_f32(const float*, const float*, float*, int64_t, void*) {}
void row_sigmoid_scale_f32(float*, int, const float*, int, void*) {}
void f32_matmul(const float*, const float*, float*, int, int, int, void*) {}
void f16_matmul(const uint16_t*, const float*, float*, int, int, int, void*) {}
void qsa_layer_step(const QsaStepArgs&, void*) {}
void qsa_idx_restore(const strata::kernels::QsaIndexerBuffers&, const strata::kernels::QsaShapes&, const uint8_t*, int, void*) {}
void gdn_layer_step(const GdnStepArgs&, void*) {}
void gdn_layer_commit(const GdnCommitArgs&, void*) {}
}  // namespace qwen4

namespace strata::kernels {
// Case A: the bound and the ncols check are the lines of native_mmvq.cu (the script writes them to the .inc files).
#include "q_ncols_max.inc"
std::size_t native_q8_1_bytes(int n_in, int ncols) {
    ++g_s.q8_calls;
    g_s.max_ncols = std::max(g_s.max_ncols, ncols);
    if (n_in <= 0 || n_in % 32 != 0) throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
#include "q_ncols_check.inc"
    return std::size_t(ncols) * std::size_t(n_in / 32) * 36u;
}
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
void fwht256_cuda(const float*, float*, int64_t, void*) {}
void native_router_topk(const float*, int32_t*, float*, int, int, int, void*) {}
void native_moe_combine_multi(const float*, const float*, const float*, float*, int64_t, int64_t, int, void*) {}
}  // namespace strata::kernels

int main(int argc, char** argv) {
    namespace K = strata::kernels;
    const bool fast = argc > 1 && std::strcmp(argv[1], "fast") == 0;
    // The trunk of Q-PREFILL.sh with a batch cap of 8 rows (step_cap = m_forest_cap = 8): the M rows term of the q8_1 scratch is
    // smaller than kVerifyLongT columns, so case C sees the kVerifyLongT term alone.
    qwen4::TrunkDims d;
    d.num_hidden_layers = 4; d.n_trunk = 4; d.full_attn_interval = 4; d.vocab = 100; d.m_forest_cap = 8; d.step_cap = 8;
    d.hidden = 256; d.hc_count = 4; d.hc_low_rank = 64; d.attn_heads = 24; d.attn_kv_heads = 2;
    d.attn_key_len = 256; d.attn_value_len = 256; d.idx_heads = 2; d.idx_key_len = 8; d.idx_top_k = 4;
    d.n_routed = 4; d.n_used = 2; d.ffn = 256; d.ffn_shared = 256; d.rope_dim = 64;
    d.ssm_state = 128; d.ssm_groups = 1; d.ssm_rank = 4; d.ssm_inner = 512; d.ssm_conv = 4;
    const int64_t max_in = std::max<int64_t>({d.hidden, 2 * d.hidden, d.attn_heads * d.attn_key_len, d.ssm_inner, d.ffn_shared, d.ffn});
    CHECK(d.batch_cap() < K::kVerifyLongT, "the batch cap of the case is below kVerifyLongT");

    std::vector<float> buf((size_t) (K::kVerifyLongT * max_in), 1.0f), wbuf(256 * 256, 1.0f), ybuf((size_t) (K::kVerifyLongT * 256), 0.0f);
    std::vector<uint16_t> u16(16, 1);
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

    // ---- B. init asks ncols in 1 .. MAX_NCOLS ----
    g_s = Spy();
    qwen4::CudaTrunkOps ops(in);
    std::string why;
    bool ok = false;
    try {
        ok = ops.init(&why);
    } catch (const std::invalid_argument& e) {
        std::printf("FAIL Q-NCOLS B: CudaTrunkOps::init threw '%s' (STRATA_VERIFY_MAX_T=%d, MAX_NCOLS=%d, kVerifyLongT=%d, the largest ncols asked %d, %s)\n",
                    e.what(), STRATA_VERIFY_MAX_T, K::MAX_NCOLS, K::kVerifyLongT, g_s.max_ncols, fast ? "fast" : "default");
        return 1;
    }
    CHECK(ok, "CudaTrunkOps::init returns true: " + why);
    CHECK(g_s.q8_calls > 0, "init sizes the q8_1 scratch with native_q8_1_bytes");
    CHECK(g_s.max_ncols >= 1 && g_s.max_ncols <= K::MAX_NCOLS,
          "init asks ncols " + std::to_string(g_s.max_ncols) + ", MAX_NCOLS is " + std::to_string(K::MAX_NCOLS));

    // ---- C. the q8_1 scratch holds kVerifyLongT columns of n_in = max_in ----
    const qwen4::Wt wlong{wbuf.data(), 12, max_in, 256, "blk.0.wo"};
    g_s = Spy();
    ops.matmul(wlong, buf.data(), ybuf.data(), K::kVerifyLongT);
    if (fast) {
        CHECK(g_s.tc_mmvq == 1 && g_s.qrows == 1 && g_s.mmvq == 0,
              "fast matmul of kVerifyLongT tokens at n_in = max_in takes 1 dense_i8_tc_mmvq launch (tc " + std::to_string(g_s.tc_mmvq) + ", mmvq " + std::to_string(g_s.mmvq) + ")");
    } else {
        const int slices = (K::kVerifyLongT + 7) / 8;
        CHECK(g_s.tc_mmvq == 0 && g_s.mmvq == slices && g_s.q8_native == slices,
              "default matmul (lever OFF) keeps native_mmvq slices of 8 (mmvq " + std::to_string(g_s.mmvq) + ")");
    }
    CHECK(g_s.max_ncols <= K::MAX_NCOLS, "matmul asks ncols " + std::to_string(g_s.max_ncols) + " <= MAX_NCOLS");
    std::printf(g_bad ? "FAIL Q-NCOLS T=%d %s (%d bad)\n" : "ok   Q-NCOLS T=%d %s: init ncols <= MAX_NCOLS %d, scratch holds kVerifyLongT %d columns\n",
                STRATA_VERIFY_MAX_T, fast ? "fast" : "default", g_bad ? g_bad : K::MAX_NCOLS, K::kVerifyLongT);
    return g_bad ? 1 : 0;
}
CPP

INC=(-I "$O/stub" -I "$O/inc" -I "$S/src/one" -I "$S/src" -I "$S/include" -I "$S/tests/one/b3b4cuda/syntax")
F="-std=c++17 -O1 -Wall -Wextra -Werror"
for T in 8 12 16; do
    echo "=== Q-NCOLS: STRATA_VERIFY_MAX_T=$T (B, C) ==="
    nice -n 19 g++ $F -x c++ -DSTRATA_VERIFY_MAX_T=$T "${INC[@]}" -c "$OPS" -o "$O/ops$T.o" || fail "compile qwen4_trunk_ops.cu with STRATA_VERIFY_MAX_T=$T"
    nice -n 19 g++ $F -DSTRATA_VERIFY_MAX_T=$T "${INC[@]}" "$O/test_ncols.cpp" "$O/ops$T.o" -Wl,--unresolved-symbols=ignore-all -o "$O/t$T" || fail "link test with STRATA_VERIFY_MAX_T=$T"
    env -u STRATA_Q4_PREFILL_FAST "$O/t$T" default || fail "B/C default, STRATA_VERIFY_MAX_T=$T"
    STRATA_Q4_PREFILL_FAST=1 "$O/t$T" fast || fail "B/C fast, STRATA_VERIFY_MAX_T=$T"
done
echo "PASS Q-NCOLS"
