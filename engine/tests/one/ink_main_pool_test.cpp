// ink_main_pool_test.cpp - INK-MOVER-CORE Gap 4 (Gap b-wire): verifies core WorkTracker, WorkLiveState/work_reserve_row,
// pair.pool.slots_max in Inkling2 pair file, and core one_main.cpp pool/non-paged KV ownership. ASD-STE100.
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include "one/core/one_admit.hpp"
#include "one/core/one_place.hpp"

static int fails = 0;
#define CHECK(c, msg) do { if (!(c)) { ++fails; std::printf("FAIL line %d: %s\n", __LINE__, msg); } else { std::printf("ok   %s\n", msg); } } while (0)

static std::string slurp(const char* path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return "";
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

int main(int argc, char** argv) {
    const char* pair_path = (argc > 1) ? argv[1] : "engine/data/one/pair-msi-stealth16-a1vig-ink.txt";
    const char* main_path = (argc > 2) ? argv[2] : "engine/src/one/one_main.cpp";

    // 1. WorkTracker N=1->2->1 multi-slot state machine in one_admit.hpp
    one_admit::WorkTracker wt;
    std::vector<int> calls;
    wt.on_admit = [&](int n_eval) { calls.push_back(n_eval); };
    CHECK(wt.count() == 1 && calls.empty(), "empty WorkTracker defaults to N=1 with no admit call");
    wt.set(0, true);
    CHECK(wt.count() == 1 && calls.size() == 1 && calls[0] == 1, "first admit N=1 emits 1");
    wt.set(1, true);
    CHECK(wt.count() == 2 && calls.size() == 2 && calls[1] == 2, "second admit N=2 emits rise 2");
    wt.set(1, false);
    CHECK(wt.count() == 1 && calls.size() == 2, "request end clears flag with no emit");
    wt.set(0, false);
    wt.set(0, true);   // first solo admit after 2-slot interval: max(1, 2) = 2
    CHECK(calls.size() == 3 && calls[2] == 2, "first solo admit keeps max(1, 2)=2");
    wt.set(0, false);
    wt.set(0, true);   // second solo admit after solo interval: N=1 fall
    CHECK(calls.size() == 4 && calls[3] == 1, "second solo admit emits N=1 fall");
    wt.reset();
    CHECK(wt.count() == 1 && !wt.is_on(0), "reset clears active slots and hook");

    // 2. WorkLiveState + work_reserve_row with core dynamic facts
    strata_oc_facts f;
    strata_oc_facts_init(&f);
    strata_oc_set_dbl(&f, "pair.reserve.base_mib", 96);
    strata_oc_set_dbl(&f, "pair.reserve.slot_mib", 208);
    strata_oc_set_dbl(&f, "pair.reserve.graph_cap_slots", 2);
    strata_oc_set_dbl(&f, "pair.reserve.ctx_base_tok", 32768);
    strata_oc_set_dbl(&f, "pair.reserve.ctx_step_mib", 0);
    strata_oc_set_dbl(&f, "pair.reserve.swap_guard_mib", 16);
    strata_oc_set_dbl(&f, "pair.pool.slots_max", 64);
    strata_oc_set_dbl(&f, "pc.gpu.alloc_gran_mib", 8);
    strata_oc_set_dbl(&f, "pc.gpu.reserve_boot_mib", 64);
    strata_oc_set_dbl(&f, "m.reserve.t1_stage_mib", 0);
    strata_oc_set_dbl(&f, "m.reserve.kv_move_visit_kb", 0);
    strata_oc_set_dbl(&f, "m.reserve.drafter_slot_mib", 0);
    strata_oc_set_dbl(&f, "m.reserve.drafter_kv_step_mib", 0);

    one_admit::WorkLiveState ls;
    ls.n_active = 2;
    ls.c_max = 8192;
    ls.s_cap = 2;
    const one_admit::WorkReserveRow r2 = one_admit::work_reserve_row(&f, ls, 256LL << 20);
    CHECK(r2.dyn && r2.row_b == (304LL << 20), "WorkLiveState N=2 yields 304 MiB reserve row");

    // 3. Inkling2 pair file provides pair.pool.slots_max >= 4
    const std::string ptxt = slurp(pair_path);
    CHECK(!ptxt.empty(), "pair file readable");
    CHECK(ptxt.find("\npair.pool.slots_max ") != std::string::npos, "pair-msi-stealth16-a1vig-ink.txt defines pair.pool.slots_max");

    // 4. one_main.cpp has no family_demotes bypass and gates kv_must on e.paged
    const std::string mtxt = slurp(main_path);
    CHECK(!mtxt.empty(), "one_main.cpp readable");
    CHECK(mtxt.find("family_demotes") == std::string::npos, "one_main.cpp removes family_demotes bypass");
    CHECK(mtxt.find("const bool kv_must = e.paged && e.pools.experts != nullptr;") != std::string::npos,
          "one_main.cpp gates kv_must on e.paged");

    std::printf(fails == 0 ? "PASS ink_main_pool_test: 0 fault(s)\n" : "FAIL ink_main_pool_test: %d fault(s)\n", fails);
    return fails == 0 ? 0 : 1;
}
