// ink_flow_stage_test.cpp - unit U9 INK-FLOW, case S: OneCardStage::alloc_pair (core/one_dev_stage.cuh) against the parent text of
// InkHybridEngine::alloc_pf_stage (ink_hybrid.cuh at 7236b851), on the fake card of data/ink_flow_cuda/cuda_runtime.h. ASD-STE100.
// The 2 texts must make the same cudaMalloc and cudaFree calls in the same order, and leave the same buffers, for each memory limit.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "one/core/one_dev_stage.cuh"
#include "one/core/one_stage_ring.hpp"

static int bad = 0;
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL INK-FLOW S: %s (line %d)\n", msg, __LINE__); ++bad; } } while (0)

// the parent: alloc_pf_stage, copied (d_pf_stage and pf_stage_bytes are the 2 members)
struct Parent {
    uint8_t* d_pf_stage[2] = {};
    size_t pf_stage_bytes = 0;
    static size_t pf_stage_size(size_t max_exp_bytes) noexcept {
        const size_t align_b = (max_exp_bytes + 255ull) & ~255ull;
        return std::max(align_b, std::min<size_t>(64ull << 20, std::max<size_t>(16 * align_b, 32ull << 20)));
    }
    bool alloc_pf_stage(size_t max_exp_bytes) {
        if (d_pf_stage[0]) return true;
        const size_t align_b = (max_exp_bytes + 255ull) & ~255ull;
        size_t tries[2] = {pf_stage_size(max_exp_bytes), std::max(align_b, (size_t) (16ull << 20))};
        for (size_t b : tries) {
            if (b == 0) continue;
            if (cudaMalloc((void**) &d_pf_stage[0], b) == cudaSuccess && cudaMalloc((void**) &d_pf_stage[1], b) == cudaSuccess) {
                pf_stage_bytes = b;
                return true;
            }
            (void) cudaGetLastError();
            if (d_pf_stage[0]) { cudaFree(d_pf_stage[0]); d_pf_stage[0] = nullptr; }
            if (d_pf_stage[1]) { cudaFree(d_pf_stage[1]); d_pf_stage[1] = nullptr; }
        }
        pf_stage_bytes = 0;
        return false;
    }
    void release() { for (auto& p : d_pf_stage) { if (p) cudaFree(p); p = nullptr; } pf_stage_bytes = 0; }
};

static const one_stage::PfPolicy kPolicy{32ull << 20, 64ull << 20, 16, 16ull << 20};   // the data row of Inkling2 (ink_hybrid.cuh kPfPolicy)
static void reset(size_t limit, int fail_nth) {
    FakeCuda& f = fake_cuda();
    f = FakeCuda();
    f.limit = limit;
    f.fail_nth = fail_nth;
}

int main() {
    const size_t MiB = 1ull << 20;
    int n_cases = 0, n_second = 0, n_none = 0, n_first = 0;
    for (size_t max_body : {(size_t) 1, (size_t) (3 * MiB), (size_t) (5 * MiB), (size_t) (40 * MiB), (size_t) (80 * MiB)})
        for (size_t limit : {(size_t) 0, (size_t) (15 * MiB), (size_t) (20 * MiB), (size_t) (33 * MiB), (size_t) (63 * MiB), (size_t) (64 * MiB), (size_t) (129 * MiB), (size_t) (1000 * MiB)})
            for (int fail_nth : {-1, 0, 1, 2, 3}) {
                reset(limit, fail_nth);
                Parent p;
                const bool r1 = p.alloc_pf_stage(max_body);
                const std::vector<std::string> log1 = fake_cuda().log;
                const size_t bytes1 = p.pf_stage_bytes;
                const int ser1[2] = {fake_cuda_serial(p.d_pf_stage[0]), fake_cuda_serial(p.d_pf_stage[1])};   // which cudaMalloc call made buffer 0 and buffer 1
                p.release();
                reset(limit, fail_nth);
                OneCardStage s;
                size_t t[2];
                const int n = one_stage::pf_tries(max_body, kPolicy, t);
                const bool r2 = s.alloc_pair(t, n);
                const std::vector<std::string> log2 = fake_cuda().log;
                CHECK(r1 == r2, "alloc_pair gives the result of alloc_pf_stage");
                CHECK(log1 == log2, "alloc_pair makes the same cudaMalloc and cudaFree calls in the same order");
                CHECK(r1 ? (s.buf[0] != nullptr && s.buf[1] != nullptr && s.bytes == bytes1) : (s.buf[0] == nullptr && s.buf[1] == nullptr && s.bytes == 0),
                      "the buffers and the size are the parent ones; after a refusal nothing is held and the size is 0");
                CHECK(!r1 || (ser1[0] == fake_cuda_serial(s.buf[0]) && ser1[1] == fake_cuda_serial(s.buf[1]) && ser1[0] < ser1[1]), "buffer 0 is made by the first call and buffer 1 by the second call, as in the parent");
                CHECK(fake_cuda().live == (r2 ? 2 * s.bytes : 0), "after a refusal no byte stays allocated (a first buffer of a failed try is freed)");
                ++n_cases;
                if (!r1) ++n_none;
                else if (bytes1 == one_stage::pf_slot_bytes(max_body, kPolicy)) ++n_first;
                else ++n_second;
                s.release_one(0);
                s.release_one(1);
                CHECK(fake_cuda().live == 0 && s.bytes == 0, "release_one frees both buffers and clears the size");
            }
    CHECK(n_cases == 200 && n_none > 20 && n_first > 20 && n_second > 5, "the sweep holds refusals, first tries and second tries");
    {   // a size of 0 in the list is skipped (the parent: if (b == 0) continue)
        reset(SIZE_MAX, -1);
        OneCardStage s;
        const size_t t[2] = {0, 4096};
        CHECK(s.alloc_pair(t, 2) && s.bytes == 4096 && fake_cuda().log.size() == 2, "a size of 0 is skipped");
        s.release_one(0);
        s.release_one(1);
    }
    {   // no size can be tried (all sizes are 0, or the list is empty): no call, false, and the old size is cleared (the parent: pf_stage_bytes = 0; return false;)
        reset(SIZE_MAX, -1);
        OneCardStage s;
        s.bytes = 777;
        const size_t t[2] = {0, 0};
        CHECK(!s.alloc_pair(t, 2) && s.bytes == 0 && fake_cuda().log.empty() && s.buf[0] == nullptr && s.buf[1] == nullptr, "all sizes are 0: false, no call, the size is 0");
        s.bytes = 777;
        CHECK(!s.alloc_pair(t, 0) && s.bytes == 0 && fake_cuda().log.empty(), "no size: false, no call, the size is 0");
    }
    if (bad != 0) { std::printf("FAIL INK-FLOW S: %d check(s) failed\n", bad); return 1; }
    std::printf("INK-FLOW stage program: S holds (%d cases: %d refused, %d first try, %d second try)\n", n_cases, n_none, n_first, n_second);
    return 0;
}
