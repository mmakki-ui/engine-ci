// engine/tests/one/e4/lane_cfg_test.cpp - the host cases of LANE-CFG.sh (unit U-DS-LANE-CFG). ASD-STE100.
// Each case prints one line "LANE-CFG <case> ..." and a fault stops the program with exit 1. No CUDA, no card.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <random>

#include "one_huge.hpp"
#include "one_lend.hpp"
#include "one_lane.hpp"

#define WANT(c, what)                                                                  \
    do {                                                                               \
        if (!(c)) {                                                                    \
            std::printf("FAULT %s:%d %s\n", __FILE__, __LINE__, what);                 \
            std::fflush(stdout);                                                       \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

// ---- case S: the mode of the stage buffer when STRATA_ONE_HUGE is unset (DS-007) ------------------------------------------------------------
static void case_stage() {
    WANT(one_huge_stage_mode(-1) != -1, "the unset mode must be resolved");
    WANT(one_huge_stage_mode(-1) == ONE_HUGE_ALLOW4K, "the mode that is unset is allow4k");
    WANT(one_huge_stage_mode(ONE_HUGE_STRICT) == ONE_HUGE_STRICT, "strict stays strict");
    WANT(one_huge_stage_mode(ONE_HUGE_SHRINK) == ONE_HUGE_SHRINK, "shrink stays shrink");
    WANT(one_huge_stage_mode(ONE_HUGE_ALLOW4K) == ONE_HUGE_ALLOW4K, "allow4k stays allow4k");
    WANT(one_huge_stage_mode(-2) == -2, "a wrong value stays a fault of the caller");
    // the rule of the parent line (one_huge.hpp one_huge_soft_ok): the modes that go on with 4 KB pinned memory are the unset one and allow4k
    for (int m = -1; m <= ONE_HUGE_ALLOW4K; ++m)
        WANT(one_huge_soft_ok(m) == (one_huge_stage_mode(m) == ONE_HUGE_ALLOW4K), "the stage mode and the soft rule agree");
    // the real core allocation with the default mode: the size of a DeepSeek stage (92 slots of 4 MiB + 64 bytes, the size of halloc)
    const size_t bytes = (size_t) 92 * (4u << 20) + 64;
    one_huge_cap_set_gb(8.0);   // INT-17 merge (U-DS-LANE-CFG + U-ADAPT-CORE): ledger default cap is 0 until set by owner.pin_cap_gb
    one_huge_res r;
    one_huge_req q{bytes, one_huge_stage_mode(-1), "ds4.stage"};
    const int rc = one_huge_alloc(&q, &r);
    WANT(rc == 0 && r.p != nullptr, "the core gives the stage buffer in the default mode");
    WANT(r.kind == ONE_HUGE_FULL || r.kind == ONE_HUGE_PIN4K, "the buffer is full or on 4 KB pages (never a cut size)");
    WANT(r.got >= bytes, "the buffer holds every byte that the parent asked for");
    std::memset(r.p, 0x5a, bytes);   // the pages are real
    const int kind = r.kind;  // one_huge_free clears the result.
    one_huge_free(&r);
    WANT(one_pin_ledger_gb() == 0.0, "the pin ledger returns to 0");
    std::printf("LANE-CFG S: default stage mode allow4k; the core gave %zu bytes (%s) and took them back\n", bytes, one_huge_kind_name(kind));
}

// ---- case L: the lease of a lent tail on the core ledger (DS-053) ---------------------------------------------------------------------------
static void case_lend() {
    // 1. the room: need bytes below keep bytes at the end, and 256 bytes left (the parent text: need + 256 + keep > total refuses)
    WANT(one_lend_tail_fits(1000, 244, 500) == 1, "fits with exactly 256 left");
    WANT(one_lend_tail_fits(1000, 245, 500) == 0, "does not fit with 255 left");
    WANT(one_lend_tail_fits(100, 0, 200) == 0, "need above the region");
    WANT(one_lend_tail_fits(100, 70, 50) == 0, "keep above what need leaves (no wrap of size_t)");
    WANT(one_lend_tail_fits(256, 0, 0) == 1 && one_lend_tail_fits(255, 0, 0) == 0, "the 256 bytes of slack hold for a need of 0");
    // 2. the lease: b0 is the old start; the ledger holds [b0, total) for the owner; the return clears it
    OneLendLedger led;
    one_lend_init(&led);
    size_t b0 = 77;
    WANT(one_lend_tail_take(&led, "ds4.tail.0", 1 << 20, 4096, 70000, &b0) == 0, "a fitting lend is taken");
    WANT(b0 == one_lend_tail_start(1 << 20, 4096, 70000), "b0 is the start of the parent text");
    WANT(led.lent == (size_t) (1 << 20) - b0 && one_lend_reader_check(&led, "ds4.tail.0") == 2, "the lease is on the ledger with its bytes");
    // 3. a lend that does not fit grants nothing and leaves b0 as it was
    b0 = 77;
    const long long refused0 = one_lend_ct()->refused;
    WANT(one_lend_tail_take(&led, "ds4.tail.1", 1000, 0, 900, &b0) == 2 && b0 == 77, "a lend that does not fit is refused, b0 stays");
    WANT(one_lend_ct()->refused == refused0 + 1 && one_lend_reader_check(&led, "ds4.tail.1") == 0, "the refusal is counted and no lease is on the ledger");
    // 4. a lend that repeats on the owner replaces the lease
    const size_t first = led.lent;
    WANT(one_lend_tail_take(&led, "ds4.tail.0", 1 << 20, 0, 1 << 16, &b0) == 0, "the second lend on the owner is taken");
    WANT(led.lent == (size_t) (1 << 20) - b0 && led.lent != first, "the second lease replaced the first");
    // 5. two devices at once; the return of one leaves the other
    WANT(one_lend_tail_take(&led, "ds4.tail.1", 1 << 22, 0, 1 << 20, &b0) == 0, "a second device is lent");
    WANT(one_lend_return(&led, "ds4.tail.0") == 0 && one_lend_reader_check(&led, "ds4.tail.1") == 2 && one_lend_reader_check(&led, "ds4.tail.0") == 0,
         "the return of one device leaves the other");
    WANT(one_lend_return(&led, "ds4.tail.1") == 0 && led.lent == 0, "the ledger is empty again");
    // 6. a room of 0 bytes is no lease
    WANT(one_lend_tail_take(&led, "ds4.tail.0", 4096, 0, 0, &b0) == 0 && b0 == 4096 && led.lent == 0 && one_lend_reader_check(&led, "ds4.tail.0") == 0,
         "a room of 0 bytes holds no lease");
    // 7. a full table refuses and leaves b0
    static char names[ONE_LEND_MAX + 1][16];
    for (int i = 0; i < ONE_LEND_MAX; ++i) {
        std::snprintf(names[i], sizeof names[i], "dev.%d", i);
        WANT(one_lend_tail_take(&led, names[i], 1 << 20, 0, 4096, &b0) == 0, "the table takes 32 devices");
    }
    b0 = 5;
    std::snprintf(names[ONE_LEND_MAX], sizeof names[ONE_LEND_MAX], "dev.%d", ONE_LEND_MAX);
    WANT(one_lend_tail_take(&led, names[ONE_LEND_MAX], 1 << 20, 0, 4096, &b0) == 2 && b0 == 5, "the 33rd device is refused, b0 stays");
    // 8. the rule against the parent arithmetic over random regions (sizes below 2^40: the parent sum does not wrap)
    std::mt19937_64 r(15122026);
    long long took = 0, refused = 0;
    for (int i = 0; i < 20000; ++i) {
        OneLendLedger l2;
        one_lend_init(&l2);
        const size_t total = (size_t) (r() % (1ull << 36)), keep = (size_t) (r() % (1ull << 34)), need = (size_t) (r() % (1ull << 36));
        const bool parent_refuses = need + 256 + keep > total;   // borrow_begin :4130 at 390304d6; vision_lend: total < bytes + 256 (keep 0)
        size_t got = 1;
        const int rc = one_lend_tail_take(&l2, "x", total, keep, need, &got);
        WANT((rc != 0) == parent_refuses, "the core refuses what the parent refuses");
        if (rc == 0) {
            WANT(got == ((total - keep - need) & ~(size_t) 255), "b0 is the parent start");
            ++took;
        } else ++refused;
    }
    WANT(took > 1000 && refused > 1000, "the random run reaches both answers");
    std::printf("LANE-CFG L: fits, lease on the ledger, refusal, replace, two devices, zero room, full table; %lld taken and %lld refused against the parent arithmetic\n", took, refused);
}

// ---- case T: the tune rows, the pick rule and the measure loop of the CPU lane tuning (DS-012) -------------------------------------------------
static void set_rows(strata_one_facts* f, const char* per, const char* sets, const char* rounds, const char* calls, const char* gain, const char* warm,
                     const char* busy, const char* rest) {
    strata_one_facts_free(f);
    *f = strata_one_facts{nullptr, 0, 0};
    if (per) strata_one_set(f, "pair.lane.tune.per", per);
    if (sets) strata_one_set(f, "pair.lane.tune.sets", sets);
    if (rounds) strata_one_set(f, "pair.lane.tune.rounds", rounds);
    if (calls) strata_one_set(f, "pair.lane.tune.calls", calls);
    if (gain) strata_one_set(f, "pair.lane.tune.gain", gain);
    if (warm) strata_one_set(f, "pair.lane.tune.warm_ms", warm);
    if (busy) strata_one_set(f, "pair.lane.tune.busy_ms", busy);
    if (rest) strata_one_set(f, "pair.lane.tune.rest_ms", rest);
}
static void case_tune() {
    namespace L = strata::one::lane;
    strata_one_facts f = {nullptr, 0, 0};
    // 1. the rows: the values of the parent constants (390304d6:ds4_model.cu:8104 kPer 4, kSets 6, kRounds 5, kCalls 8; :8098 kLaneGain 0.05; busy(100), busy(30), sleep 25)
    set_rows(&f, "4", "6", "5", "8", "0.05", "100", "30", "25");
    L::TuneRows r = L::tune_rows(&f);
    WANT(r.ok() && r.per == 4 && r.sets == 6 && r.rounds == 5 && r.calls == 8 && r.gain == 0.05 && r.warm_ms == 100 && r.busy_ms == 30 && r.rest_ms == 25,
         "the rows of today are read");
    // a row that is missing or wrong turns the tuning off (no constant in the code), and the reason names the row
    const char* v[8] = {"4", "6", "5", "8", "0.05", "100", "30", "25"};
    const char* key[8] = {"per", "sets", "rounds", "calls", "gain", "warm_ms", "busy_ms", "rest_ms"};
    for (int k = 0; k < 8; ++k) {
        const char* w[8];
        std::memcpy(w, v, sizeof w);
        w[k] = nullptr;   // missing
        set_rows(&f, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
        L::TuneRows m = L::tune_rows(&f);
        WANT(!m.ok() && m.why != nullptr && std::strstr(m.why, key[k]) != nullptr, "a missing row turns the tuning off and the reason names it");
        w[k] = "x";   // not a number
        set_rows(&f, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
        WANT(!L::tune_rows(&f).ok(), "a row that is no number turns the tuning off");
    }
    const char* bad[][2] = {{"calls", "7"}, {"calls", "0"}, {"per", "0"}, {"sets", "1"}, {"rounds", "0"}, {"gain", "1"}, {"gain", "-0.1"}, {"warm_ms", "-1"}};
    for (const auto& b : bad) {
        const char* w[8];
        std::memcpy(w, v, sizeof w);
        for (int k = 0; k < 8; ++k)
            if (std::strcmp(key[k], b[0]) == 0) w[k] = b[1];
        set_rows(&f, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
        WANT(!L::tune_rows(&f).ok(), "a value out of its range turns the tuning off");
    }
    WANT(!L::tune_rows(nullptr).ok(), "no facts at all turns the tuning off");
    strata_one_facts_free(&f);
    // 2. the pick rule against the rule of the parent (ds4_model.cu:8160-8163 at 390304d6), over random time vectors
    const double tie[] = {1.0, 1.0}, small_gain[] = {1.0, 0.99};
    WANT(L::pick_threads(tie, 2, 0, 0.0) == 0, "a tie keeps the base");
    WANT(L::pick_threads(small_gain, 2, 0, 0.05) == 0, "a gain below the threshold keeps the base");
    std::mt19937_64 rg(20261215);
    long long moved = 0, kept = 0;
    for (int i = 0; i < 100000; ++i) {
        const int n = 2 + (int) (rg() % 5);
        double best[8];
        for (int k = 0; k < n; ++k) best[k] = (rg() % 4 == 0) ? 1.0 : 0.5 + (double) (rg() % 200) / 100.0;
        const int cur = (int) (rg() % (uint64_t) n);
        const double gain = (double) (rg() % 20) / 100.0;
        size_t pick = (size_t) cur;   // the parent's lines
        for (size_t k = 0; k < (size_t) n; ++k)
            if (best[k] < best[pick]) pick = k;
        if (pick != (size_t) cur && best[pick] > best[cur] * (1.0 - gain)) pick = (size_t) cur;
        WANT((size_t) L::pick_threads(best, n, cur, gain) == pick, "pick_threads gives the choice of the parent");
        (pick == (size_t) cur ? kept : moved)++;
    }
    WANT(moved > 10000 && kept > 10000, "the random run reaches both a move and a stay");
    // the case where the first rule of the core differed: base 1.00, set A 0.80, set B 0.79, gain 0.05: the parent takes B (the least), the old core rule took A
    const double three[3] = {1.00, 0.80, 0.79};
    WANT(L::pick_threads(three, 3, 0, 0.05) == 2, "of 3 sets the least time wins (finding F1: the first core rule took set 1)");
    // 3. the measure loop with a virtual clock and a fixed cost for each set
    {
        double clk = 0;
        long long calls = 0, rests = 0, swaps_in = 0, swaps_out = 0;
        const double cost[3] = {2.0, 1.0, 3.0};
        size_t in_use = 1;   // the set of the base is in use; swap(i) puts set i in use, the second swap(i) puts the base back
        std::vector<size_t> trail;
        L::TuneRows rows;
        rows.per = 4; rows.sets = 6; rows.rounds = 3; rows.calls = 4; rows.gain = 0.05; rows.warm_ms = 10; rows.busy_ms = 6; rows.rest_ms = 25;
        const std::vector<double> best = L::tune_measure(
            3, 1, rows, 5, [&] { ++calls; clk += cost[in_use]; }, [&](size_t i) { in_use = in_use == 1 ? i : 1; (in_use == 1 ? swaps_out : swaps_in)++; trail.push_back(i); },
            [&] { return clk; }, [&](int ms) { ++rests; clk += ms; });
        WANT(best.size() == 3 && best[0] == 2.0 && best[1] == 1.0 && best[2] == 3.0, "the best time of each set is its cost");
        WANT(rests == 3 * 3 && swaps_in == 2 * 3 && swaps_out == 2 * 3, "a rest before each of rounds x sets, and a swap in and out for each set that is not the base");
        WANT(in_use == 1, "the base is in use at the end");
        // calls: 5 (the pages read in) + the busy time of warm_ms + for each of 9 visits: the busy time of busy_ms + 4 timed calls
        WANT(calls >= 5 + 9 * 4, "the warm calls and the timed calls run");
        WANT(trail == std::vector<size_t>({0, 0, 2, 2, 2, 2, 0, 0, 2, 2, 0, 0}), "the order of the sets of each round is (j + round) modulo n, the base is never swapped");
    }
    std::printf("LANE-CFG T: rows (8 keys, 9 bad forms turn it off), pick rule against the parent over 100000 vectors (%lld moves, %lld stays), measure loop order\n", moved, kept);
}

// ---- case F (core part): the rule that the lane experts fit the RAM, with a fake port that counts the calls (DS-009) ---------------------------------
struct FakePort {
    bool expl = false, charged_ = false;
    const char* all = nullptr;
    uint64_t avail_ = 0;
    double lane = 0, room = 1e300;
    mutable std::string trail;
    bool explicit_choice() const { trail += "e"; return expl; }
    const char* copy_all() const { trail += "a"; return all; }
    bool charged() const { trail += "c"; return charged_; }
    uint64_t avail() const { trail += "v"; return avail_; }
    double lane_bytes() const { trail += "l"; return lane; }
    double margin() const { trail += "m"; return 8.0; }
    double commit_room() const { trail += "r"; return room; }
};
static void case_fit() {
    namespace L = strata::one::lane;
    WANT(L::copy_fits(100.0, 108, 8.0, 1e300), "lane + margin = avail fits");
    WANT(!L::copy_fits(100.0, 107, 8.0, 1e300), "lane + margin above avail does not fit");
    WANT(!L::copy_fits(100.0, 200, 8.0, 99.0), "a commit room under the lane does not fit");
    WANT(L::copy_fits(100.0, 200, 8.0, 100.0), "a commit room equal to the lane fits");
    WANT(!L::copy_fits(0.0, 200, 8.0, 1e300) && !L::copy_fits(-1.0, 200, 8.0, 1e300), "no lane bytes: no copy");
    WANT(!L::copy_fits(10.0, ~uint64_t{0}, 8.0, 1e300), "an unknown RAM: no copy");
    FakePort p;
    p.expl = true;
    WANT(!L::fits_ram(p) && p.trail == "e", "a choice of the user ends the rule at once");
    p = FakePort();
    p.all = "1"; p.avail_ = 5;
    WANT(L::fits_ram(p) && p.trail == "eav", "the copy-all switch on: only when the RAM is known");
    p = FakePort();
    p.all = "0"; p.avail_ = 5;
    WANT(!L::fits_ram(p) && p.trail == "ea", "the copy-all switch at 0: off, the RAM is not read");
    p = FakePort();
    p.charged_ = true;
    WANT(!L::fits_ram(p) && p.trail == "eac", "a device charged to the commit: no copy, the RAM is not read");
    p = FakePort();
    p.avail_ = ~uint64_t{0};
    WANT(!L::fits_ram(p) && p.trail == "eacv", "an unknown RAM: no copy, the lane is not asked");
    p = FakePort();
    p.avail_ = 200; p.lane = -1.0;
    WANT(!L::fits_ram(p) && p.trail == "eacvl", "a model with no routed experts: no copy, the commit room is not read");
    p = FakePort();
    p.avail_ = 200; p.lane = 100.0;
    WANT(L::fits_ram(p) && p.trail == "eacvlmr", "the full order of the questions");
    std::printf("LANE-CFG F (core): copy_fits boundaries and the order of the 7 questions of fits_ram\n");
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    case_stage();
    case_lend();
    case_tune();
    case_fit();
    std::printf("LANE-CFG: all host cases hold\n");
    return 0;
}
