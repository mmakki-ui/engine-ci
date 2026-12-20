#!/bin/bash
# Q4-SAVE.sh - CFIX rank 4: KvCard::save_slot and restore_slot copy the pooled indexer rows of the used blocks only (the rows to pos), straight into the image, on the family stream. ASD-STE100.
# It compiles the REAL src/qwen4/qwen4_family_mem.cu with g++ and a fake CUDA runtime (host memory stands for the card; no card, no nvcc). Scratch in $HOME (zero /tmp).
# Cases: A the bytes of the image at pos against the arithmetic; B the bytes that the copy moves; C the content (round trip); D the rows after the image are zero after restore;
#        E a destination that is too small; F a wrong size at restore; G pos above max_ctx; H the copies use the family stream; I the bytes after the image are not touched.
# Prints PASS Q4-SAVE and exits 0.
set -u
D=$(cd "$(dirname "$0")" && pwd)
E=$(cd "$D/../../.." && pwd)
T=$(mktemp -d "${TMPDIR:-$HOME}/tmp-q4save.XXXXXX")
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL Q4-SAVE: $*"; exit 1; }

# the fake runtime: the syntax stub of the desk, with the memory calls made real on the host
mkdir -p "$T/fake"
STUB="$E/tests/one/b3b4cuda/syntax/cuda_runtime.h"
grep -v -E 'inline cudaError_t (cudaMalloc|cudaFree|cudaMemset|cudaHostAlloc|cudaFreeHost|cudaMemcpy|cudaMemcpyAsync|cudaStreamSynchronize)\(' "$STUB" > "$T/fake/cuda_runtime.h"
cat >> "$T/fake/cuda_runtime.h" <<'HDR'
#include <cstdlib>
#include <cstring>
cudaError_t cudaMemGetInfo(size_t*, size_t*);  // The hub includes the graph API. Save and restore never query it.
extern size_t g_d2h_bytes, g_h2d_bytes, g_sync_n;
extern void* g_last_stream;
extern void* g_memcpy_streams_seen[4];
extern size_t g_memcpy_stream_n;
inline cudaError_t cudaMalloc(void** p, size_t n) { *p = std::malloc(n); return *p != nullptr ? cudaSuccess : cudaErrorMemoryAllocation; }
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemset(void* p, int v, size_t n) { std::memset(p, v, n); return cudaSuccess; }
inline cudaError_t cudaHostAlloc(void** p, size_t n, unsigned) { *p = std::malloc(n); return *p != nullptr ? cudaSuccess : cudaErrorMemoryAllocation; }
inline cudaError_t cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { std::memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind k, cudaStream_t st) {
    if (k == cudaMemcpyDeviceToHost) g_d2h_bytes += n;
    if (k == cudaMemcpyHostToDevice) g_h2d_bytes += n;
    if (g_memcpy_stream_n < 4) g_memcpy_streams_seen[g_memcpy_stream_n++] = st;
    std::memcpy(d, s, n);
    return cudaSuccess;
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t st) { ++g_sync_n; g_last_stream = st; return cudaSuccess; }
HDR

cat > "$T/q4save_test.cpp" <<'CPP'
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include <cuda_runtime.h>
size_t g_d2h_bytes = 0, g_h2d_bytes = 0, g_sync_n = 0;
void* g_last_stream = nullptr;
void* g_memcpy_streams_seen[4];
size_t g_memcpy_stream_n = 0;
#include "one/core/one_trace.hpp"
#include "qwen4/qwen4_family_mem.cu"

namespace strata { namespace kernels { uint64_t qsa_decode_attn_scratch_floats(int64_t, const QsaShapes&) { return 0; } } }   // the kernel library is not linked: KvCard::open is not called here
static int g_fail = 0;
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", msg, __LINE__); ++g_fail; } } while (0)

namespace qwen4 {
void kv_card_set_io_stream(const KvCard* kv, void* stream);
struct KvCardTestAccess {   // the friend of KvCard
    static bool& open(KvCard& k) { return k.open_; }
    static KvCardCfg& cfg(KvCard& k) { return k.cfg_; }
    static int64_t& max_blocks(KvCard& k) { return k.max_blocks_; }
    static std::vector<std::vector<QsaLayerState>>& state(KvCard& k) { return k.state_; }
    static void sized_sync(KvCard& k, int n) { k.synced_.assign((size_t) n, std::vector<int>()); k.synced_ok_.assign((size_t) n, 1); }
};
}

int main() {
    using namespace qwen4;
    const int IB = 4, ID = 8, NL = 3, MAXB = 100, WIN = 2;
    const size_t SNAP = 16;
    KvCard kv;
    KvCardTestAccess::open(kv) = true; KvCardTestAccess::sized_sync(kv, 1);
    KvCardTestAccess::cfg(kv).shapes.idx_block = IB; KvCardTestAccess::cfg(kv).shapes.idx_dim = ID; KvCardTestAccess::cfg(kv).win_rows = WIN; KvCardTestAccess::cfg(kv).snap_b = (int64_t) SNAP;
    KvCardTestAccess::max_blocks(kv) = MAXB;
    auto& STATE = KvCardTestAccess::state(kv);
    STATE.emplace_back();
    const size_t tail_n = (size_t) (IB - 1) * ID, dead_n = (size_t) ID, pool_n = (size_t) MAXB * ID;
    for (int l = 0; l < NL; ++l) {
        QsaLayerState st;
        st.idx.tail = (float*) std::calloc(tail_n, 4);
        st.idx.dead = (float*) std::calloc(dead_n, 4);
        st.idx.pooled = (float*) std::calloc(pool_n, 4);
        st.idx.block_pos = (int32_t*) std::calloc(1, 4);
        st.idx_snap = (uint8_t*) std::calloc((size_t) WIN * SNAP, 1);
        for (size_t i = 0; i < tail_n; ++i) st.idx.tail[i] = (float) (100 * l + 1 + (int) i);
        for (size_t i = 0; i < dead_n; ++i) st.idx.dead[i] = (float) (200 * l + 5 + (int) i);
        for (size_t i = 0; i < pool_n; ++i) st.idx.pooled[i] = (float) (1000 * (l + 1) + (int) i);
        st.idx.block_pos[0] = 7 + l;
        STATE[0].push_back(st);
    }
    const size_t row_b = (size_t) ID * 4;
    const size_t fixed_b = tail_n * 4 + dead_n * 4 + 4;
    const int64_t pos = 20;                       // 20 / 4 + 2 = 7 rows
    const size_t rows = 7;
    const size_t want_n = (size_t) NL * (fixed_b + rows * row_b);
    const size_t full_n = (size_t) NL * (fixed_b + (size_t) MAXB * row_b);

    // A the bytes of the image at pos
    CHECK(kv.image_blocks(pos) == (int64_t) rows, "A image_blocks(20) = 20 / 4 + 2");
    CHECK(kv.image_bytes(pos) == want_n, "A image_bytes(20) = L * (tail + dead + 7 rows + block_pos)");
    CHECK(want_n * 5 < full_n, "A the image at pos is less than a fifth of the image for max_ctx");

    // B, C, H, I save: the bytes that move, the content, the stream, the sentinel after the image
    void* const io = (void*) 0x1234;
    kv_card_set_io_stream(&kv, io);
    std::vector<uint8_t> dst(full_n + 64, 0xAB);
    size_t n = 0;
    std::string why;
    g_d2h_bytes = 0; g_sync_n = 0; g_memcpy_stream_n = 0; g_last_stream = nullptr;
    CHECK(kv.save_slot(0, pos, dst.data(), full_n, &n, &why), "B save_slot ok");
    CHECK(n == want_n, "B *n = image_bytes(pos)");
    CHECK(g_d2h_bytes == want_n, "B the copy moves the used bytes only, not the pooled array for max_ctx");
    CHECK(g_sync_n == 1, "H one wait for the whole save");
    CHECK(g_last_stream == io && g_memcpy_stream_n > 0 && g_memcpy_streams_seen[0] == io, "H the copies and the wait use the family stream");
    bool sentinel = true;
    for (size_t i = n; i < dst.size(); ++i) sentinel = sentinel && dst[i] == 0xAB;
    CHECK(sentinel, "I the bytes after the image are not touched");
    {   // the first layer: tail, dead, 7 rows, block_pos in this order
        const uint8_t* p = dst.data();
        CHECK(std::memcmp(p, STATE[0][0].idx.tail, tail_n * 4) == 0, "C layer 0 tail");
        CHECK(std::memcmp(p + tail_n * 4, STATE[0][0].idx.dead, dead_n * 4) == 0, "C layer 0 dead");
        CHECK(std::memcmp(p + (tail_n + dead_n) * 4, STATE[0][0].idx.pooled, rows * row_b) == 0, "C layer 0 pooled rows 0 .. 6");
        int32_t bp = 0;
        std::memcpy(&bp, p + (tail_n + dead_n) * 4 + rows * row_b, 4);
        CHECK(bp == 7, "C layer 0 block_pos");
    }

    // D restore into a slot with older, longer state: the rows after the image are zero, the rows of the image are the saved rows
    std::vector<std::vector<float>> keep_pool;
    for (QsaLayerState& st : STATE[0]) {
        keep_pool.emplace_back(st.idx.pooled, st.idx.pooled + pool_n);
        std::fill(st.idx.pooled, st.idx.pooled + pool_n, 77.0f);
        std::fill(st.idx.tail, st.idx.tail + tail_n, 0.0f);
        std::fill(st.idx.dead, st.idx.dead + dead_n, 0.0f);
        st.idx.block_pos[0] = 0;
    }
    g_h2d_bytes = 0;
    CHECK(kv.restore_slot(0, pos, dst.data(), n, &why), "D restore_slot ok");
    CHECK(g_h2d_bytes == want_n, "D the copy to the card moves the used bytes only");
    bool rows_ok = true, zero_ok = true;
    for (int l = 0; l < NL; ++l) {
        const QsaLayerState& st = STATE[0][(size_t) l];
        for (size_t i = 0; i < rows * (size_t) ID; ++i) rows_ok = rows_ok && st.idx.pooled[i] == keep_pool[(size_t) l][i];
        for (size_t i = rows * (size_t) ID; i < pool_n; ++i) zero_ok = zero_ok && st.idx.pooled[i] == 0.0f;
        CHECK(st.idx.block_pos[0] == 7 + l, "D block_pos restored");
        CHECK(st.idx.tail[0] == (float) (100 * l + 1) && st.idx.dead[0] == (float) (200 * l + 5), "D tail and dead restored");
    }
    CHECK(rows_ok, "D the rows of the image are the saved rows");
    CHECK(zero_ok, "D the rows after the image are zero (as reset_slot leaves them)");

    // E a destination that is too small
    size_t n2 = 0;
    CHECK(!kv.save_slot(0, pos, dst.data(), want_n - 1, &n2, &why), "E save_slot refuses a destination that is too small");
    // F a wrong size at restore
    CHECK(!kv.restore_slot(0, pos, dst.data(), n - 4, &why), "F restore_slot refuses a wrong size");
    CHECK(!kv.restore_slot(0, pos + 40, dst.data(), n, &why), "F restore_slot refuses the size of another pos");
    // G pos above max_ctx: the rows are all max_blocks
    CHECK(kv.image_blocks(1 << 30) == MAXB && kv.image_bytes(1 << 30) == full_n, "G a long pos gives the full array");
    CHECK(kv.image_blocks(0) == 2 && kv.image_blocks(-5) == 2, "G pos 0 gives 2 rows");

    for (QsaLayerState& st : STATE[0]) { std::free(st.idx.tail); std::free(st.idx.dead); std::free(st.idx.pooled); std::free(st.idx.block_pos); std::free(st.idx_snap); }
    if (g_fail != 0) { std::printf("FAIL Q4-SAVE: %d failure(s)\n", g_fail); return 1; }
    std::printf("PASS Q4-SAVE\n");
    return 0;
}
CPP

nice -n 19 g++ -std=c++17 -O1 -g -Wall -Wno-unused-parameter -fsanitize=address,undefined -fno-sanitize-recover=undefined -x c++ \
    -I "$T/fake" -I "$E/src" -I "$E/include" -I "$E/src/one/core" -I "$E/tests/one/b3b4cuda/syntax" "$T/q4save_test.cpp" -o "$T/q4save_test" 2> "$T/cc.txt" || { head -30 "$T/cc.txt"; fail "compile"; }
"$T/q4save_test" || fail "run"
