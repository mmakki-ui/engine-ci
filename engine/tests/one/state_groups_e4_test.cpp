// state_groups_e4_test.cpp - U-B3a-2 (B0-09 E4, B0-10 R08-R11). ASD-STE100. Host test, no CUDA, no card.
// What it does:
//   1. It calls each lever module of the core one time with mock facts of three models (Ink, DS4, Qwen4 as plain numbers, no model name in the core).
//   2. It emits the [one-core] STATE line to a temporary file and reads the line back.
//   3. It parses the "g" object and asserts "via":"one" in the groups place, route, stage, lend, kv, sched, huge.<owner>, trace, reserve, pin, drafter.
//   4. It asserts the line holds "bad":0 and "dropped":0.
//   5. Strict rule: a want group with no via=one gives one fault line and the return 2; the same group with via=one gives the return 0.
//   6. With a tree path in argv[1]: it runs "python3 -I -B tools/one/clean_check.py retire --root <tree>" and "... dup --root <tree>" and asserts exit 0.
// Build: g++ -std=c++17 -Wall -Wextra -Werror -pthread -I <engine/src/one/core> state_groups_e4_test.cpp
// Run:   ./state_groups_e4_test [<tree root>] [<tmp dir>]
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>
#include "one_place.hpp"
#include "one_stage_plan.hpp"
#include "one_lend.hpp"
#include "one_kv.hpp"
#include "one_sched.hpp"
#include "one_huge.hpp"
#include "one_trace.hpp"
#include "one_lane_pool.hpp"
#include <atomic>
#include <functional>

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { ++g_fail; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } else { printf("ok   "); printf(__VA_ARGS__); printf("\n"); } } while (0)

static const char* get_none(const char*) { return NULL; }

// The text of the group object "name":{...} of the line (values are strings and numbers in strings: no nested braces). Empty: no group.
static std::string group_text(const std::string& line, const std::string& name) {
    const std::string key = "\"" + name + "\":{";
    const size_t p = line.find(key);
    if (p == std::string::npos) return "";
    const size_t e = line.find('}', p);
    return e == std::string::npos ? "" : line.substr(p, e - p + 1);
}

static std::string emit_line(const std::string& path) {
    FILE* f = fopen(path.c_str(), "w+");
    if (f == NULL) { printf("FAIL cannot open %s\n", path.c_str()); ++g_fail; return ""; }
    strata_one_state_emit(f);
    fflush(f);
    rewind(f);
    char buf[65536];
    std::string out;
    while (fgets(buf, sizeof buf, f) != NULL) out += buf;
    fclose(f);
    return out;
}

static int run_cmd(const std::string& c) {
    const int rc = system(c.c_str());
    return rc == -1 ? -1 : (rc >> 8);
}

int main(int argc, char** argv) {
    const std::string tree = argc > 1 ? argv[1] : "";
    const std::string tmp = argc > 2 ? argv[2] : "/tmp";
    // ---- mock facts: three model forms as numbers (the core has no model name) ----
    struct Mock { const char* name; long long card_free_mib, reserve_mib, body_kib; int kvoc; } mocks[3] = {
        { "m_a", 12000, 200, 4096, 0 }, { "m_b", 9000, 300, 2048, 1 }, { "m_c", 14000, 256, 3072, 1 } };
    strata_one_state_reset();
    for (int m = 0; m < 3; ++m) {
        // place + reserve
        one_plan::PlanIn in;
        in.kvoc = mocks[m].kvoc != 0;
        in.free_b = (int64_t) mocks[m].card_free_mib << 20;
        in.max_ctx = 131072; in.pos_max = 9000 + m; in.kv_dev = 4096; in.kv_base = 2048; in.per_pos_b = 100000;
        const one_plan::PlanOut po = one_plan::plan(in);
        (void) po;
        (void) one_card_room_bytes((double) ((int64_t) mocks[m].card_free_mib << 20), (double) ((int64_t) mocks[m].reserve_mib << 20), 0.0, 1.0);
        // stage
        std::vector<int> cnt(8, 2 + m);
        std::vector<unsigned char> ok(8, 1);
        std::vector<size_t> body(8, (size_t) mocks[m].body_kib << 10);
        std::vector<int> staged;
        one_stage::select(cnt.data(), ok.data(), body.data(), 8, 1, (size_t) 16 << 20, staged);
        std::vector<one_stage::Chunk> ch;
        one_stage::chunk(staged, body.data(), (size_t) 16 << 20, ch);
        // lend
        (void) one_lend_plan((size_t) mocks[m].body_kib << 10, 1 << 20, (size_t) 8 << 20, 4);
        OneLendLedger led;
        one_lend_init(&led);
        (void) one_lend_grant(&led, mocks[m].name, (size_t) 1 << 20);
        (void) one_lend_reader_check(&led, mocks[m].name);
        (void) one_lend_return(&led, mocks[m].name);
        // route
        strata_one_route_note(1, 4 + m, 2, 1);
        // huge
        one_huge_res hr;
        memset(&hr, 0, sizeof hr);
        hr.blocks_need = 100 + (size_t) m; hr.blocks_got = 100 + (size_t) m; hr.kind = ONE_HUGE_FULL; snprintf(hr.why, sizeof hr.why, "test");
        one_huge_record(&hr, "e2arena", 0);
    }
    strata_kv_state(1, 1, 16385, 8192, 0);
    {   // sched: one table with one row, no switch set
        static const one_sched_row rows[] = { { ONE_SCHED_SER, 0u } };
        one_sched_table t;
        memset(&t, 0, sizeof t);
        t.name = "mock"; t.rows = rows; t.nrows = 1; t.auto_ser = 1; t.lcp_thr = -1.0;
        CHECK(one_sched_policy(&t, get_none, NULL) == ONE_SCHED_PARENT, "sched: no switch set, the core policy call gives the parent policy");
    }
    {   // trace: a ring in the temp folder
        strata_ot_state* s = strata_ot_global();
        const std::string base = tmp + "/e4_trace";
        CHECK(strata_ot_init_state(s, base.c_str(), "2", "64", "0", stderr) == 0, "trace: the ring starts");
        strata_ot_step(1, 1, 0, 1000, 1, 0);
    }
    // pin and drafter: the groups of the engine adapters (a want and a report)
    strata_one_state_want("pin", "arena_kind", "2,3");
    strata_one_state_want("drafter", "active", "1");

    // ---- before the adapters report: the strict rule must fault on the two want groups ----
    unsetenv("STRATA_ONE_STRICT");
    setenv("STRATA_ONE_STRICT", "1", 1);
    {
        FILE* lg = fopen((tmp + "/e4_strict1.txt").c_str(), "w+");
        const int rc = strata_one_strict(lg);
        fflush(lg);
        rewind(lg);
        char b[4096]; std::string txt; while (fgets(b, sizeof b, lg) != NULL) txt += b;
        fclose(lg);
        CHECK(rc == 2, "strict: want groups pin and drafter with no via=one give the return 2");
        CHECK(txt.find("state group pin has no via=one") != std::string::npos, "strict: one fault line names group pin");
        CHECK(txt.find("state group drafter has no via=one") != std::string::npos, "strict: one fault line names group drafter");
    }
    strata_one_state_group_via("pin");
    strata_one_state_num("pin", "arena_kind", 2);
    strata_one_state_group_via("drafter");
    strata_one_state_num("drafter", "active", 1);
    {
        FILE* lg = fopen((tmp + "/e4_strict2.txt").c_str(), "w+");
        const int rc = strata_one_strict(lg);
        fflush(lg);
        rewind(lg);
        char b[4096]; std::string txt; while (fgets(b, sizeof b, lg) != NULL) txt += b;
        fclose(lg);
        CHECK(rc == 0, "strict: with via=one in both want groups the return is 0 (%s)", txt.c_str());
    }
    unsetenv("STRATA_ONE_STRICT");

    {   // R09: the Inkling2 job form on the core pool (ink_hybrid.cuh pool_run): n jobs, each index one time, many batches, the caller helps; the core thread rule
        CHECK(::strata::one::lane::default_threads(8) == 4 && ::strata::one::lane::default_threads(2) == 2 && ::strata::one::lane::default_threads(128) == 64 && ::strata::one::lane::threads_rule(128, 16) == 16,
              "pool: default_threads is the rule of the Inkling2 start (half the CPUs, at least 2, at most the row pair.lane.threads_max: here no row, so no cap)");
        ::strata::one::lane::pool::Pool pl(3, std::vector<int>(), ::strata::one::lane::pool::lane_spin_us(80000));
        bool all_once = true;
        for (int b = 0; b < 300 && all_once; ++b) {
            const int n = 2 + (b % 7);
            std::vector<std::atomic<int>> hit((size_t) n);
            for (auto& h : hit) h.store(0);
            const std::function<void(int)> fn = [&hit](int j) { hit[(size_t) j].fetch_add(1); };
            pl.run(n, fn);
            for (int j = 0; j < n; ++j) if (hit[(size_t) j].load() != 1) all_once = false;
        }
        CHECK(all_once, "pool: 300 batches of 2..8 jobs on 3 workers + the caller, each job index ran exactly one time");
    }
    {   // huge: the data row pc.mem.free_2m_blocks of the PC file (design item 5), read by one_huge.hpp; no row, no file = -1
        const std::string pc = tmp + "/e4_pc.txt";
        FILE* pf = fopen(pc.c_str(), "w");
        if (pf != NULL) { fputs("mem.free_2m_blocks 1234\nmem.total_gb 32\n", pf); fclose(pf); }
        unsetenv("STRATA_ONE_PC");
        CHECK(one_huge_free_blocks_row() == -1, "huge: no PC file named, the row reads -1");
        setenv("STRATA_ONE_PC", pc.c_str(), 1);
        CHECK(one_huge_free_blocks_row() == 1234, "huge: the PC file row pc.mem.free_2m_blocks reads 1234");
        pf = fopen(pc.c_str(), "w");
        if (pf != NULL) { fputs("mem.total_gb 32\n", pf); fclose(pf); }
        CHECK(one_huge_free_blocks_row() == -1, "huge: a PC file with no row reads -1");
        pf = fopen(pc.c_str(), "w");
        if (pf != NULL) { fputs("mem.free_2m_blocks 77\n", pf); fclose(pf); }
#if defined(__linux__)
        one_huge_cap_set_gb(1.0);   // U-ADAPT-CORE: the ledger has no cap of its own (no row = 0 = no pin); this case is about the 2 MB shortage, so it sets a cap as the row owner.pin_cap_gb does
        one_huge_state()->count_hook = [](size_t, size_t) -> long long { return 0; };   // a shortage: no 2 MB block counted
        one_huge_state()->madv_hook = [](void*, size_t) -> int { return 1; };
        one_huge_req rq; one_huge_res rs;
        memset(&rq, 0, sizeof rq); rq.bytes = (size_t) 4 << 20; rq.mode = ONE_HUGE_ALLOW4K; rq.owner = "e4row";
        CHECK(one_huge_alloc(&rq, &rs) == 0 && rs.blocks_got < rs.blocks_need, "huge: a shortage in allow4k mode is served with pinned 4 KB pages");
        CHECK(strstr(rs.why, "free_2m_blocks=77") != NULL, "huge: the reason text names the PC row (%s)", rs.why);
        one_huge_free(&rs);
        one_huge_state()->count_hook = NULL;
        one_huge_state()->madv_hook = NULL;
#endif
        unsetenv("STRATA_ONE_PC");
    }

    // ---- the STATE line ----
    const std::string line = emit_line(tmp + "/e4_state.txt");
    CHECK(line.find("[one-core] STATE {") == 0, "the STATE line starts with [one-core] STATE");
    CHECK(line.find("\"bad\":0") != std::string::npos, "bad == 0");
    CHECK(line.find("\"dropped\":0") != std::string::npos, "dropped == 0");
    const char* groups[] = { "place", "route", "stage", "lend", "kv", "sched", "huge.e2arena", "trace", "reserve", "pin", "drafter", "pool" };
    for (const char* g : groups) {
        if (strcmp(g, "pool") == 0) continue;   // pool is written by one_pool_start only (tested in the adapters)
        const std::string t = group_text(line, g);
        CHECK(!t.empty() && t.find("\"via\":\"one\"") != std::string::npos, "group %s holds via=one", g);
    }
    CHECK(group_text(line, "place").find("\"calls\":\"3\"") != std::string::npos, "place: 3 plan calls (3 mock models)");
    CHECK(group_text(line, "reserve").find("\"calls\":\"3\"") != std::string::npos, "reserve: 3 card room calls");
    CHECK(group_text(line, "stage").find("\"select_calls\":\"3\"") != std::string::npos, "stage: 3 select calls");
    CHECK(group_text(line, "lend").find("\"grants\":\"3\"") != std::string::npos, "lend: 3 grants");
    CHECK(group_text(line, "trace").find("\"lost\":\"0\"") != std::string::npos, "trace: lost 0");
    CHECK(line.find("\"route\":{\"cpu\":") != std::string::npos, "the numeric route object (scorer form) stays");

    // ---- R11: the parent share comes from the pair rates (data), with no constant of 6, 0.65 or 0.55 ----
    {
        const int pk[3] = { 5, 3, 1 };
        const long long by[3] = { 4 << 20, 4 << 20, 4 << 20 };
        OnePairRates fast_link = { 0.1, 1.0e9, 0.05, 0.01, 1.0, 0.01, 0.0, 0.01, 8, 0.0, 0.0, 0.0, 0.0, 0 };   // the link is fast, the CPU is slow
        OnePairRates fast_cpu = { 0.1, 1.0, 0.05, 0.01, 1.0e9, 0.01, 0.0, 0.01, 8, 0.0, 0.0, 0.0, 0.0, 0 };    // the link is slow, the CPU is fast
        double sh = -1.0;
        CHECK(one_route_parent_share(pk, by, 3, &fast_link, &sh) == 0 && sh == 1.0, "R11: a fast link gives the share 1.0 (got %.3f)", sh);
        CHECK(one_route_parent_share(pk, by, 3, &fast_cpu, &sh) == 0 && sh == 0.0, "R11: a fast CPU lane gives the share 0.0 (got %.3f)", sh);
        OnePairRates bad = fast_link;
        bad.r_cpu = 0.0;
        CHECK(one_route_parent_share(pk, by, 3, &bad, &sh) == 2, "R11: a rate row that is not valid is refused (2)");
        CHECK(one_route_parent_share(pk, by, 0, &fast_link, &sh) == 2, "R11: no expert is refused (2)");
        CHECK(one_route_parent_share(pk, by, 3, NULL, &sh) == 2, "R11: no rates is refused (2): the engine then keeps the no-data share");
    }

    // ---- retire and dup (E14) on the tree ----
    if (!tree.empty()) {
        const std::string tool = "python3 -I -B " + tree + "/tools/one/clean_check.py ";
        CHECK(run_cmd(tool + "retire --root " + tree) == 0, "clean_check retire exits 0 (R08..R11 done by absent-text)");
        CHECK(run_cmd(tool + "dup --root " + tree) == 0, "clean_check dup exits 0");
    }
    strata_ot_close(strata_ot_global());
    // A CSV want accepts a scalar only, including after an exact want was replaced.
    strata_one_state_reset();
    setenv("STRATA_ONE_STRICT", "1", 1);
    strata_one_state_group_via("pin");
    strata_one_state_want("pin", "arena_kind", "2,3");
    strata_one_state_str("pin", "arena_kind", "2,3");
    CHECK(strata_one_state_bad() == 1 && strata_one_strict(stderr) == 2, "a CSV is not one of its members");
    strata_one_state_num("pin", "arena_kind", 3);
    CHECK(strata_one_state_bad() == 0 && strata_one_strict(stderr) == 0, "CSV accepts its second member");
    strata_one_state_want_exact("pin", "arena_kind", "2,3");
    CHECK(strata_one_state_bad() == 1 && strata_one_strict(stderr) == 2, "exact replaces CSV");
    strata_one_state_str("pin", "arena_kind", "2,3");
    CHECK(strata_one_state_bad() == 0 && strata_one_strict(stderr) == 0, "exact compares the whole value");
    strata_one_state_want("pin", "arena_kind", "2,3");
    CHECK(strata_one_state_bad() == 1 && strata_one_strict(stderr) == 2, "CSV replaces exact");
    const std::string limit(STRATA_ONE_ST_A - 1, 'a');
    strata_one_state_want_exact("pin", "arena_kind", limit.c_str());
    strata_one_state_str("pin", "arena_kind", limit.c_str());
    CHECK(strata_one_state_bad() == 0 && strata_one_strict(stderr) == 0, "exact at the limit");
    strata_one_state_want_exact("pin", "arena_kind", (limit + "b").c_str());
    CHECK(strata_one_st()->dropped && strata_one_strict(stderr) == 2, "overlong exact rejected before truncation");
    unsetenv("STRATA_ONE_STRICT");
    printf("%s state_groups_e4_test: %d fault(s)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
