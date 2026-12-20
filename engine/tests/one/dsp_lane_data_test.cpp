// dsp_lane_data_test.cpp - DSP (5 Dec 2026, ruling FABLE-RULING-REGR-5DEC.md section 32 item 1): the lane data of the branch through the REAL strata_op_resolve and the REAL decide_auto. ASD-STE100.
// Usage: dsp_lane_data_test PROFILE DS_MODEL_FACTS DS_PAIR INK_MODEL_FACTS INK_PAIR TMPDIR      (the files of engine/data/one and engine/data/one/gen)
// Case 1: family flat-moe (engine ds4): the 3 names (STRATA_ONE_PAIR_LANE, STRATA_ONE_LANE_BYTES, STRATA_ONE_LANE_REF_PICKS) are set and decide_auto = 1.
// Case 2: family loop-moe (engine ink): the 3 names are set and decide_auto is 0 or 1 (a verdict).
// Case 3 (the check itself): the profile with the flat-moe lane rows removed and LANE=auto left gives decide_auto = -1: the data test would FAIL. A family with LANE=auto and a missing lane row is a FAIL.
// Exit 0 = all 3 cases as expected. g++ -std=c++17 -Wall -Wextra -Werror -I <tree>/engine/src -I <tree>/engine/src/one/core
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "one_core.hpp"
#include "one_alias.hpp"
#include "one_params.hpp"
#include "one_lane.hpp"
#include "one_lane_common.hpp"

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static bool names_set() {
    return strata_one_env("STRATA_ONE_PAIR_LANE") != nullptr && strata_one_env("STRATA_ONE_LANE_BYTES") != nullptr && strata_one_env("STRATA_ONE_LANE_REF_PICKS") != nullptr;
}
// U-B3a-4d (RULING-B3A-GATE3.md 3c): the real ink pair file now holds pair.reserve.* rows, so the resolve needs the PC row pc.gpu.alloc_gran_mib: the test gives a PC file with it.
static std::string g_pc;
static int verdict(const char* profile, const char* model, const char* pair, const char* eng, bool* all_names) {
    unsetenv("STRATA_ONE_LANE_REF_PICKS"); unsetenv("STRATA_ONE_PAIR_LANE"); unsetenv("STRATA_ONE_LANE_BYTES");
    strata_one_ov_t* o = strata_one_ov();
    for (int i = 0; i < o->n; ++i) { std::free(o->a[i].k); std::free(o->a[i].v); }
    o->n = 0;
    strata_oc_facts f;
    strata_oc_facts_init(&f);
    strata_oc_set(&f, "engine", eng);
    const int rc = strata_op_resolve(profile, g_pc.c_str(), model, pair, "B", &f, strata_op_global(), stderr);
    *all_names = rc == 0 && names_set();
    const char* why = "";
    const int on = rc == 0 ? strata::one::lane::decide_auto(&why) : -2;
    std::printf("%s: resolve rc %d, names set %d, decide_auto %d (%s)\n", eng, rc, *all_names ? 1 : 0, on, why);
    strata_op_table_free(strata_op_global());
    strata_oc_facts_free(&f);
    return on;
}
int main(int argc, char** argv) {
    if (argc < 7) return 64;
    bool names = false;
    g_pc = std::string(argv[6]) + "/dsp-pc.txt";
    { FILE* pf = std::fopen(g_pc.c_str(), "w"); if (!pf) return 66; std::fputs("gpu.alloc_gran_mib 8\n", pf); std::fclose(pf); }
    CHECK(verdict(argv[1], argv[2], argv[3], "ds4", &names) == 1);
    CHECK(names);
    CHECK(verdict(argv[1], argv[4], argv[5], "ink", &names) >= 0);
    CHECK(names);
    // case 3: the mutant profile (no lane rows for family=flat-moe)
    const std::string mp = std::string(argv[6]) + "/profile-no-flat-lane.txt";
    FILE* in = std::fopen(argv[1], "rb");
    FILE* out = std::fopen(mp.c_str(), "wb");
    if (!in || !out) return 65;
    char buf[8192];
    int dropped = 0;
    while (std::fgets(buf, sizeof buf, in)) {
        if (std::strstr(buf, "family=flat-moe") && (std::strstr(buf, "SET|STRATA_ONE_PAIR_LANE|") == buf || std::strstr(buf, "SET|STRATA_ONE_LANE_BYTES|") == buf || std::strstr(buf, "SET|STRATA_ONE_LANE_REF_PICKS|") == buf)) { ++dropped; continue; }
        std::fputs(buf, out);
    }
    std::fclose(in); std::fclose(out);
    CHECK(dropped == 3);
    CHECK(verdict(mp.c_str(), argv[2], argv[3], "ds4", &names) == -1);   // LANE=auto, lane rows missing: no verdict = the data test FAILS for the real data
    CHECK(!names);
    std::printf("dsp_lane_data_test: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
