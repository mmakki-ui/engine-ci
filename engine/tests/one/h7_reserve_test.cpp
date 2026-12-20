// h7_reserve_test.cpp - H7-3 (FIXC U4): one reserve rule for the two promote sites.
//  A  no pair.reserve_mib: both sites give the same bytes as HEAD6 (the HEAD6 formulas are copied below) for unset and for every row 1..4096 MiB.
//  B  one_params.hpp rule 3: pair.reserve_mib wins; else the adapter fallback (single session) or the vram rule (200, 128). Rows and source tags.
//  C  the two sites read through the real table: with pair.reserve_mib both give the row; without it, 32 MiB (planner) and 128 MiB (msf2) as on HEAD6.
// argv[1] = a scratch folder. ASD-STE100.
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "inkling2/ink_one_rows.hpp"


static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
static void wr(const std::string& p, const char* t) { FILE* f = std::fopen(p.c_str(), "wb"); if (f) { std::fputs(t, f); std::fclose(f); } }
static const char* val(const strata_op_table* t, const char* k) { for (int i = 0; i < t->n; ++i) if (!std::strcmp(t->a[i].name, k)) return t->a[i].val; return nullptr; }

// HEAD6 formulas (ink_e2.h:237-250 and ink_e2.cuh:1142-1143 of d08cd65), row_b = 0 means unset.
static int64_t head6_planner(int64_t row_b) { int64_t m = 32LL << 20; if (row_b > 0) m = std::max<int64_t>(m, row_b); return m; }
static int64_t head6_msf2(int64_t row_b) { return std::max(std::max<int64_t>(32LL << 20, 128LL << 20), head6_planner(row_b)); }

static int resolve(const std::string& d, const char* pair, const char* vram, long long single, long long par, strata_op_table* out) {
    wr(d + "/prof.txt", "FORM|one-profile-1\nFAMILY|any|m.n_layers>0\n");
    wr(d + "/pc.txt", vram);
    wr(d + "/model.txt", "n_layers 4\n");
    wr(d + "/pair.txt", pair);
    strata_oc_facts f; strata_oc_facts_init(&f);
    strata_oc_set(&f, "engine", "ink");
    if (single > 0) strata_oc_set_ll(&f, "r.reserve_single_mib", single);
    if (par > 0) strata_oc_set_ll(&f, "r.parallel", par);
    const int rc = strata_op_resolve((d + "/prof.txt").c_str(), (d + "/pc.txt").c_str(), (d + "/model.txt").c_str(), (d + "/pair.txt").c_str(), "B", &f, out, stderr);
    strata_oc_facts_free(&f);
    return rc;
}

int main(int argc, char** argv) {
    if (argc < 2) return 64;
    const std::string d = argv[1];
    ::mkdir(d.c_str(), 0755);
    const char* kVram16 = "pc.gpu.vram_mib 16000\n";

    // A: no data key, same bytes as HEAD6
    CHECK(one_admit::margin_rule(32LL << 20, 0, false) == head6_planner(0));
    CHECK(one_admit::margin_rule(128LL << 20, 0, false) == head6_msf2(0));
    for (int64_t mib = 1; mib <= 4096; ++mib) {
        const int64_t b = mib << 20;
        CHECK(one_admit::margin_rule(32LL << 20, b, false) == head6_planner(b));
        CHECK(one_admit::margin_rule(128LL << 20, b, false) == head6_msf2(b));
    }
    // the data key: one value at both sites, no floor
    CHECK(one_admit::margin_rule(32LL << 20, 16LL << 20, true) == (16LL << 20));
    CHECK(one_admit::margin_rule(128LL << 20, 16LL << 20, true) == (16LL << 20));
    CHECK(one_admit::margin_rule(128LL << 20, 300LL << 20, true) == (300LL << 20));

    // B: the auto rule
    { strata_op_table t = {0, NULL, 0, 0, {0}, 'A', 0ULL, 0, 0, 0, 0, 0, 0}; CHECK(resolve(d, "verify.fixed_us 1\n", kVram16, 32, 1, &t) == 0);
      CHECK(val(&t, "STRATA_ONE_RESERVE_MIB") == nullptr); strata_op_table_free(&t); }   // U-ADAPT-CORE: no reserve data = no row (the old rule made it from the VRAM size)
    { strata_op_table t = {0, NULL, 0, 0, {0}, 'A', 0ULL, 0, 0, 0, 0, 0, 0}; CHECK(resolve(d, "verify.fixed_us 1\n", kVram16, 32, 2, &t) == 0);
      CHECK(val(&t, "STRATA_ONE_RESERVE_MIB") == nullptr); strata_op_table_free(&t); }   // U-ADAPT-CORE: no reserve data = no row (the old rule made it from the VRAM size)
    { strata_op_table t = {0, NULL, 0, 0, {0}, 'A', 0ULL, 0, 0, 0, 0, 0, 0}; CHECK(resolve(d, "verify.fixed_us 1\n", kVram16, 0, 1, &t) == 0);
      CHECK(val(&t, "STRATA_ONE_RESERVE_MIB") == nullptr); strata_op_table_free(&t); }   // U-ADAPT-CORE: no reserve data = no row (the old rule made it from the VRAM size)
    { strata_op_table t = {0, NULL, 0, 0, {0}, 'A', 0ULL, 0, 0, 0, 0, 0, 0}; CHECK(resolve(d, "verify.fixed_us 1\n", "pc.gpu.vram_mib 8000\n", 32, 1, &t) == 0);
      CHECK(val(&t, "STRATA_ONE_RESERVE_MIB") == nullptr); strata_op_table_free(&t); }   // U-ADAPT-CORE: no reserve data = no row (the old rule made it from the VRAM size)
    { strata_op_table t = {0, NULL, 0, 0, {0}, 'A', 0ULL, 0, 0, 0, 0, 0, 0}; CHECK(resolve(d, "reserve_mib 48\n", kVram16, 32, 1, &t) == 0);   // the data key beats the adapter fallback
      CHECK(val(&t, "STRATA_ONE_RESERVE_MIB") && !std::strcmp(val(&t, "STRATA_ONE_RESERVE_MIB"), "48"));
      CHECK(strata_op_table_src(&t, "STRATA_ONE_RESERVE_MIB") && !std::strcmp(strata_op_table_src(&t, "STRATA_ONE_RESERVE_MIB"), "auto:pair.reserve_mib")); strata_op_table_free(&t); }
    { strata_op_table t = {0, NULL, 0, 0, {0}, 'A', 0ULL, 0, 0, 0, 0, 0, 0}; CHECK(resolve(d, "reserve_mib 48\n", kVram16, 32, 2, &t) == 0);   // also for 2 sessions
      CHECK(val(&t, "STRATA_ONE_RESERVE_MIB") && !std::strcmp(val(&t, "STRATA_ONE_RESERVE_MIB"), "48")); strata_op_table_free(&t); }

    // C: the two sites through the real global table (a fork each: the readers keep a static value)
    struct Case { const char* pair; long long exp_planner_mib, exp_msf2_mib; };
    const Case cases[] = { {"e2.promo_margin_mib 32\ne2.msf2_promo_floor_mib 128\n", 32, 128}, {"reserve_mib 48\n", 48, 48}, {"reserve_mib 16\n", 16, 16}, {"reserve_mib 300\n", 300, 300} };
    for (const Case& c : cases) {
        const pid_t pid = fork();
        if (pid == 0) {
            unsetenv("STRATA_ONE_RESERVE_MIB"); unsetenv("INK_ONE_RESERVE_MIB");
            int bad = 0;
            if (resolve(d, c.pair, kVram16, 32, 1, strata_op_global()) != 0) bad |= 1;
            if (ink_one_rows::e2_promo_margin_b() != (c.exp_planner_mib << 20)) { std::printf("planner %lld want %lld\n", (long long) (ink_one_rows::e2_promo_margin_b() >> 20), c.exp_planner_mib); bad |= 2; }
            if (ink_one_rows::e2_msf2_promo_margin_b() != (c.exp_msf2_mib << 20)) { std::printf("msf2 %lld want %lld\n", (long long) (ink_one_rows::e2_msf2_promo_margin_b() >> 20), c.exp_msf2_mib); bad |= 4; }
            std::fflush(stdout);
            _exit(bad);
        }
        int st = 0; waitpid(pid, &st, 0);
        const int rc = WIFEXITED(st) ? WEXITSTATUS(st) : 99;
        if (rc != 0) std::printf("FAIL case \"%s\" rc %d\n", c.pair, rc);
        CHECK(rc == 0);
    }
    std::printf(fails == 0 ? "PASS\n" : "FAILED\n");
    return fails;
}
