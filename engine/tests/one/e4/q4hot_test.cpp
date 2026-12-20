// q4hot_test.cpp - unit Q4HOT: the host program of tests/one/e4/Q4HOT.sh. ASD-STE100. No CUDA, no card.
//   1. tier::FlowState::reset gives the state of a new flow (each field), and keeps the capacity of the vectors.
//   2. serve::park_auto_ram_mib is the rule of the old program (#3493, conversation_memory.hpp:131-139) with the 5 numbers as data.
#include "core/one_tier.hpp"
#include "core/one_park.hpp"
#include <cstdio>
#include <cstdint>

static int bad = 0;
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL Q4HOT: %s (line %d)\n", msg, __LINE__); ++bad; } } while (0)

// The old rule, copied from include/strata/core/conversation_memory.hpp:131-139 (the number of the free RAM in bytes; -1 = no telemetry).
static int64_t old_rule(int64_t avail_b, int64_t min_free_mib) {
    if (avail_b < 0) return 0;
    const int64_t usable = (int64_t) ((uint64_t) avail_b >> 20) - min_free_mib;
    if (usable <= 0) return 0;
    int64_t mib = usable * 2 / 5;
    if (mib > 8192) mib = 8192;
    mib -= mib % 256;
    return mib >= 1024 ? mib : 0;
}

int main() {
    namespace T = strata::one::tier;
    {   // FlowState::reset
        T::FlowState<T::FlowItem> a, fresh;
        a.push_item(1, 2, 3, 4, 5);
        a.push_item(1, 2, 3, 5, 6);
        a.base = 3; a.n_read = 4; a.n_dma = 5; a.n_comp = 6; a.lc_chk = 7; a.spec_begin = 8;
        a.n_file = 9; a.it_spec = 10; a.it_spec_unused = 11;
        a.S = 12; a.ring_n = 13; a.spec_k = 14; a.spec_il = 15; a.n_spec = 16;
        a.stage_item.assign(8, 3); a.fl_layers.assign(8, 3); a.fl_T.assign(8, 3);
        a.fl_yoco = 4; a.fl_cut_k = 5; a.fl_cut_r = 6; a.lm = true; a.form = T::kBuffers;
        a.buf_end.assign(8, 3); a.buf_off.assign(8, 3);
        const size_t cap = a.stage_item.capacity();
        a.reset();
        CHECK(a.items.empty() && a.base == fresh.base && a.n_read == fresh.n_read && a.n_dma == fresh.n_dma && a.n_comp == fresh.n_comp, "reset: items and counters");
        CHECK(a.lc_chk == fresh.lc_chk && a.spec_begin == fresh.spec_begin && a.n_file == fresh.n_file && a.it_spec == fresh.it_spec && a.it_spec_unused == fresh.it_spec_unused, "reset: more counters");
        CHECK(a.S == fresh.S && a.ring_n == fresh.ring_n && a.spec_k == fresh.spec_k && a.spec_il == fresh.spec_il && a.n_spec == fresh.n_spec, "reset: ring fields");
        CHECK(a.stage_item.empty() && a.fl_layers.empty() && a.fl_T.empty() && a.buf_end.empty() && a.buf_off.empty(), "reset: vectors empty");
        CHECK(a.fl_yoco == fresh.fl_yoco && a.fl_cut_k == fresh.fl_cut_k && a.fl_cut_r == fresh.fl_cut_r && a.lm == fresh.lm && a.form == fresh.form, "reset: form fields");
        CHECK(a.stage_item.capacity() == cap, "reset keeps the capacity of the vectors");
    }
    {   // park_auto_live_mib: the live reading, the owner floor, unknown = off (round 2 B1, M3)
        strata::one::serve::ParkAutoRows r;
        r.pct = 40; r.cap_mib = 8192; r.min_mib = 1024; r.step_mib = 256;
        const uint64_t GiBu = 1ull << 30;
        CHECK(strata::one::serve::park_auto_live_mib(~uint64_t{0}, 2560, r) == 0, "unknown RAM reading: off");
        CHECK(strata::one::serve::park_auto_live_mib(0, 2560, r) == 0, "0 MiB free: off");
        CHECK(strata::one::serve::park_auto_live_mib(57 * GiBu, 6144, r) == 8192, "57 GiB live, owner floor 6 GiB: the cap");
        CHECK(strata::one::serve::park_auto_live_mib(8 * GiBu, 6144, r) == 0, "8 GiB live, owner floor 6 GiB: 2 GiB usable gives 768, under the minimum: off");
        CHECK(strata::one::serve::park_auto_live_mib(8 * GiBu, 2560, r) == 2048, "8 GiB live, floor 2560: 2048 (the same as the old rule)");
    }
    {   // park_auto_ram_mib: the 5 data numbers of the Qwen4 row set
        strata::one::serve::ParkAutoRows r;
        r.min_free_mib = 2560; r.pct = 40; r.cap_mib = 8192; r.min_mib = 1024; r.step_mib = 256;
        const int64_t GiB = 1ll << 30;
        CHECK(strata::one::serve::park_auto_ram_mib(0, r) == 0, "no telemetry: off");
        CHECK(strata::one::serve::park_auto_ram_mib(2 * GiB, r) == 0, "below the free floor: off");
        CHECK(strata::one::serve::park_auto_ram_mib(4 * GiB, r) == 0, "4 GiB free: under 1024: off");
        CHECK(strata::one::serve::park_auto_ram_mib(8 * GiB, r) == 2048, "8 GiB free: 2048");
        CHECK(strata::one::serve::park_auto_ram_mib(20 * GiB, r) == 7168, "20 GiB free: 7168");
        CHECK(strata::one::serve::park_auto_ram_mib(40 * GiB, r) == 8192, "40 GiB free: the cap");
        CHECK(strata::one::serve::park_auto_ram_mib(8 * GiB, strata::one::serve::ParkAutoRows()) == 0, "no rows (all 0): off");
        for (int64_t mib = 0; mib < 70000; mib += 97) {   // the same answer as the old rule at each size
            const int64_t got = strata::one::serve::park_auto_ram_mib(mib << 20, r), want = old_rule(mib << 20, 2560);
            if (got != want) { std::printf("FAIL Q4HOT: free %lld MiB: rows %lld, old rule %lld\n", (long long) mib, (long long) got, (long long) want); ++bad; }
        }
        CHECK(strata::one::serve::park_auto_ram_mib(8 * GiB, [] { strata::one::serve::ParkAutoRows x; x.min_free_mib = 2560; x.pct = 40; x.cap_mib = 8192; x.min_mib = 1024; x.step_mib = 0; return x; }()) == 2252,
              "step 0: no rounding");
    }
    if (bad != 0) { std::printf("FAIL Q4HOT: %d check(s) failed\n", bad); return 1; }
    std::printf("Q4HOT test program: holds\n");
    return 0;
}
