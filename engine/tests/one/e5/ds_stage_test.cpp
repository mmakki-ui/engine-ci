// ds_stage_test.cpp - unit DS-STAGE-CORE, case B: the core pick stage (one_dev_stage_picks of opt/one_stage_pick.cuh, rule in core/one_stage_ring.hpp)
// against the PARENT text of zc_stage (zc_copy_kernel and zc_fix_kernel of ds4_kernels.cu at the base commit, cut by the script into OLD_KERNELS_INC).
// The parent kernels run on the host: the 3 launch ids are globals and the test loops over the grid (64 x k blocks of 256 threads, then 1 block of 32 threads).
// The core runs its host form (no __CUDACC__). Both must leave the same stage bytes and the same plan. ASD-STE100.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define __global__
#define __restrict__ __restrict
struct uint4 { unsigned x, y, z, w; };
struct Dim3 { unsigned x = 0, y = 0, z = 0; };
static Dim3 blockIdx, threadIdx, gridDim, blockDim;
#include OLD_KERNELS_INC
#undef __global__
#undef __restrict__

#include "one/opt/one_stage_pick.cuh"

static int bad = 0;
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL DS-STAGE B: %s (line %d)\n", msg, __LINE__); ++bad; } } while (0)

struct Case {
    int k = 6, n_exp = 16;
    size_t stride = 4096, bytes = 4096;
    std::vector<uint8_t> src;                   // n_exp slots of `bytes` + 16 (aligned), random
    std::vector<unsigned long long> tab;        // device address of slot e (0: none)
    std::vector<int> idx;
    std::vector<unsigned long long> plan0;      // the plan before the stage (0: the VRAM table left it)
};

static Case make(unsigned seed, int k, size_t stride, size_t bytes, bool all_zero_plan) {
    std::srand(seed);
    Case c;
    c.k = k; c.stride = stride; c.bytes = bytes;
    c.src.resize((size_t) c.n_exp * (bytes + 16) + 64);
    for (auto& b : c.src) b = (uint8_t) std::rand();
    c.tab.assign((size_t) c.n_exp, 0);
    for (int e = 0; e < c.n_exp; ++e) {
        uintptr_t p = reinterpret_cast<uintptr_t>(c.src.data()) + (size_t) e * (bytes + 16);
        p = (p + 15) & ~(uintptr_t) 15;
        if (e % 3 != 2) c.tab[(size_t) e] = (unsigned long long) p;   // each third expert has no slot in the store
    }
    c.idx.resize((size_t) k);
    c.plan0.assign((size_t) k, 0);
    for (int i = 0; i < k; ++i) {
        c.idx[(size_t) i] = std::rand() % c.n_exp;
        if (!all_zero_plan && i % 2 == 1) c.plan0[(size_t) i] = 0xC0DE0000ull + (unsigned long long) i;   // the VRAM table has this pick
    }
    return c;
}

struct Out { std::vector<uint8_t> stage; std::vector<long long> plan; };   // plan: -1 = stays as it was, else the offset in the stage

static Out run_old(const Case& c) {
    Out o;
    o.stage.assign((size_t) c.k * c.stride, 0xAB);
    std::vector<unsigned long long> plan = c.plan0;
    gridDim = {64, (unsigned) c.k, 1}; blockDim = {256, 1, 1};
    for (int y = 0; y < c.k; ++y) for (unsigned x = 0; x < 64; ++x) for (unsigned t = 0; t < 256; ++t) {
        blockIdx = {x, (unsigned) y, 0}; threadIdx = {t, 0, 0};
        zc_copy_kernel(plan.data(), c.idx.data(), c.tab.data(), o.stage.data(), c.stride, c.bytes);
    }
    gridDim = {1, 1, 1}; blockDim = {32, 1, 1};
    for (unsigned t = 0; t < 32; ++t) { blockIdx = {0, 0, 0}; threadIdx = {t, 0, 0}; zc_fix_kernel(plan.data(), c.idx.data(), c.tab.data(), c.k, o.stage.data(), c.stride); }
    for (int i = 0; i < c.k; ++i) {
        const unsigned long long p = plan[(size_t) i];
        o.plan.push_back(p == c.plan0[(size_t) i] ? -1 : (long long) (p - (unsigned long long) (uintptr_t) o.stage.data()));
    }
    return o;
}

static Out run_core(const Case& c, int blocks) {
    Out o;
    o.stage.assign((size_t) c.k * c.stride, 0xAB);
    std::vector<unsigned long long> plan = c.plan0;
    if (blocks > 0) one_dev_stage_picks(plan.data(), c.idx.data(), c.tab.data(), c.k, o.stage.data(), c.stride, c.bytes, nullptr, blocks);
    else one_dev_stage_picks(plan.data(), c.idx.data(), c.tab.data(), c.k, o.stage.data(), c.stride, c.bytes, nullptr);
    for (int i = 0; i < c.k; ++i) {
        const unsigned long long p = plan[(size_t) i];
        o.plan.push_back(p == c.plan0[(size_t) i] ? -1 : (long long) (p - (unsigned long long) (uintptr_t) o.stage.data()));
    }
    return o;
}

static bool same(const Out& a, const Out& b) { return a.stage == b.stage && a.plan == b.plan; }

int main() {
    // 1. equal to the parent text, for 3 shapes, with the default block count and with other block counts
    struct Shape { int k; size_t stride, bytes; bool zero; const char* name; };
    const Shape shapes[] = {
        {6, 4096, 4096, false, "k 6, bytes = stride, half of the picks held by the VRAM table"},
        {8, 8192, 4112, true, "k 8, stride above bytes, plan all 0"},
        {5, 4096, 4100, false, "k 5, bytes not a multiple of 16 (the tail is not copied, as in the parent)"},
    };
    int n_copied = 0;
    for (const Shape& s : shapes) {
        const Case c = make(11u + (unsigned) s.k, s.k, s.stride, s.bytes, s.zero);
        const Out old = run_old(c);
        for (int blocks : {0, 64, 1, 3, 7}) {
            const Out nw = run_core(c, blocks);
            char m[200];
            std::snprintf(m, sizeof m, "core equals the parent: %s, blocks %d", s.name, blocks);
            CHECK(same(old, nw), m);
        }
        for (long long p : old.plan) if (p >= 0) ++n_copied;
    }
    CHECK(n_copied > 6, "the cases copy picks (the parent run moved at least 7 picks), so the compare is not empty");

    // 2. the gate, one pick at a time (named rules)
    {
        Case c = make(5, 4, 4096, 4096, true);
        c.idx = {0, 2, 1, 3};                      // tab[2] = 0 (no slot); the others have a slot
        c.plan0 = {0, 0, 0xBEEF, 0};               // pick 2: the VRAM table has it
        std::vector<unsigned long long> plan = c.plan0;
        std::vector<uint8_t> stage(4 * 4096, 0xAB);
        one_dev_stage_picks(plan.data(), c.idx.data(), c.tab.data(), 4, stage.data(), 4096, 4096, nullptr);
        CHECK(plan[0] == (unsigned long long) (uintptr_t) stage.data(), "a pick with plan 0 and a store slot points at stage slot 0");
        CHECK(plan[1] == 0, "a pick with no store slot stays 0");
        CHECK(plan[2] == 0xBEEF, "a pick that the VRAM table has stays as it is");
        CHECK(plan[3] == (unsigned long long) (uintptr_t) (stage.data() + 3 * 4096), "stage slot i is at i * stride (slot 3)");
        CHECK(std::memcmp(stage.data(), reinterpret_cast<const void*>(c.tab[0]), 4096) == 0, "the bytes of the store slot are in stage slot 0");
        bool untouched = true;
        for (size_t o = 4096; o < 3 * 4096; ++o) if (stage[o] != 0xAB) untouched = false;
        CHECK(untouched, "stage slots 1 and 2 are not written (no copy for a held pick or a pick with no slot)");
        // a second call changes nothing: the plan holds the stage address now (the copy kernel runs before the fix kernel)
        std::vector<unsigned long long> plan2 = plan;
        std::vector<uint8_t> stage2 = stage;
        one_dev_stage_picks(plan2.data(), c.idx.data(), c.tab.data(), 4, stage2.data(), 4096, 4096, nullptr);
        CHECK(plan2 == plan && stage2 == stage, "a second call with the same plan changes nothing");
    }
    // 3. the order: a plan pointer is set only when the copy ran (fix after copy). Mark the store slot by a pattern, run, read the pattern in the stage slot.
    {
        Case c = make(7, 2, 4096, 4096, true);
        c.idx = {0, 1};
        std::vector<unsigned long long> plan = {0, 0};
        std::vector<uint8_t> stage(2 * 4096, 0);
        one_dev_stage_picks(plan.data(), c.idx.data(), c.tab.data(), 2, stage.data(), 4096, 4096, nullptr);
        CHECK(plan[0] != 0 && plan[1] != 0 && std::memcmp(stage.data() + 4096, reinterpret_cast<const void*>(c.tab[1]), 4096) == 0,
              "the plan points at a slot that holds the bytes (copy before fix)");
    }
    // 4. a size that is not wide: the bytes of the tail stay untouched (stride 8192, bytes 4100: the words end at 4096)
    {
        Case c = make(9, 1, 8192, 4100, true);
        c.idx = {0};
        std::vector<unsigned long long> plan = {0};
        std::vector<uint8_t> stage(8192, 0xAB);
        one_dev_stage_picks(plan.data(), c.idx.data(), c.tab.data(), 1, stage.data(), 8192, 4100, nullptr);
        CHECK(stage[4095] != 0xAB || std::memcmp(stage.data(), reinterpret_cast<const void*>(c.tab[0]), 4096) == 0, "the 256 whole words are copied");
        CHECK(stage[4096] == 0xAB && stage[4099] == 0xAB, "bytes / 16 whole words are copied (the 4 tail bytes are not, as in the parent)");
    }
    // 6. the fix runs for the picks i < k only: a plan of 32 entries, k 3, the other entries stay 0 (the parent fix block is 32 threads and the guard i >= k)
    {
        Case c = make(13, 3, 4096, 4096, true);
        c.idx.assign(32, 0);                       // tab[0] holds a slot: without the guard, the entries 3 to 31 would get a pointer
        std::vector<unsigned long long> plan(32, 0);
        std::vector<uint8_t> stage(32 * 4096, 0xAB);
        one_dev_stage_picks(plan.data(), c.idx.data(), c.tab.data(), 3, stage.data(), 4096, 4096, nullptr);
        bool rest = true;
        for (int i = 3; i < 32; ++i) if (plan[(size_t) i] != 0) rest = false;
        CHECK(plan[0] != 0 && plan[2] != 0 && rest, "the fix touches the picks below k only");
        const Out old = [&] {   // the parent on the same input
            std::vector<unsigned long long> p(32, 0);
            std::vector<uint8_t> st(32 * 4096, 0xAB);
            gridDim = {1, 1, 1}; blockDim = {32, 1, 1};
            for (unsigned t = 0; t < 32; ++t) { blockIdx = {0, 0, 0}; threadIdx = {t, 0, 0}; zc_fix_kernel(p.data(), c.idx.data(), c.tab.data(), 3, st.data(), 4096); }
            Out o; for (int i = 0; i < 32; ++i) o.plan.push_back(p[(size_t) i] == 0 ? -1 : (long long) (p[(size_t) i] - (unsigned long long) (uintptr_t) st.data()));
            return o;
        }();
        bool eq = true;
        for (int i = 0; i < 32; ++i) {
            const long long mine = plan[(size_t) i] == 0 ? -1 : (long long) (plan[(size_t) i] - (unsigned long long) (uintptr_t) stage.data());
            if (mine != old.plan[(size_t) i]) eq = false;
        }
        CHECK(eq, "the plan after the core call equals the plan of the parent fix kernel");
    }
    // 5. no work: k 0 and blocks 0 do nothing and do not fault
    {
        std::vector<unsigned long long> plan = {7};
        std::vector<uint8_t> stage(16, 1);
        int idx0 = 0;
        unsigned long long tab0 = 0;
        one_dev_stage_picks(plan.data(), &idx0, &tab0, 0, stage.data(), 16, 16, nullptr);
        CHECK(plan[0] == 7 && stage[0] == 1, "k 0 does nothing");
    }
    if (bad == 0) std::printf("DS-STAGE B: ok (%d picks moved by the parent and by the core)\n", n_copied);
    return bad == 0 ? 0 : 1;
}
