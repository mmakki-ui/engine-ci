// dsp_pair_env_test.cpp - DSN2 (6 Dec 2026, ruling FABLE-RULING-REGR-5DEC.md section 36 item A 3): the LEG ENVIRONMENT of the DeepSeek one-lane through the REAL resolver call of the adapter. ASD-STE100.
// Why: dsp_lane_data_test gives the pair path to strata_op_resolve as a function argument. The engine does not. ds4_one.hpp:75-76 reads the 5 names with strata_one_env, and the pair path
// comes from the name STRATA_ONE_PAIR only. A leg set with no row STRATA_ONE_PAIR gave no pair file, so the two @pair lane rows had no value, and decide_auto gave no verdict (box log of dsv41-k17n-r1f-1).
// Usage: dsp_pair_env_test SET_FILE MODEL_FACTS EXPECT [TABLE_OUT]
//   SET_FILE     the DERIVED set of one leg (rows NAME=VALUE; the paths already point to the data folder). Every row is exported to the OS environment (setenv), as the leg environment does.
//   MODEL_FACTS  a file of "key value" lines: it stands in for the pack file ds4.txt, loaded with prefix "m." as ds4_one.hpp:57 does (strata_oc_load_kv).
//   EXPECT       1 (lane ON) or -1 (no verdict) after successful resolution. -2 means the resolver rejected the missing pair before decide_auto.
//   TABLE_OUT    resolver log, required for -2 to check the two missing lane facts.
// The test also runs the hub step of ds4_one_hub.hpp:57-62: strata_op_pair_facts with the two names, then strata_dr_rule_apply, once with the rule as the set has it, once with STRATA_ONE_DRAFT_RULE=on.
// For -2 require rc -1, an empty table and both named faults. g++ -std=c++17 -Wall -Wextra -Werror -I <tree>/engine/src -I <tree>/engine/src/one/core
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "one_core.hpp"
#include "one_alias.hpp"
#include "one_params.hpp"
#include "one_lane.hpp"
#include "one_lane_common.hpp"
#include "one_drafter.hpp"

// Exports every row NAME=VALUE of the set file (name = capital letters, digits, "_"). Returns the number of rows, -1 when the file cannot be read.
static int export_rows(const char* path) {
    FILE* in = std::fopen(path, "rb");
    if (!in) return -1;
    char buf[8192];
    int n = 0;
    while (std::fgets(buf, sizeof buf, in)) {
        std::string s(buf);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
        if (s.empty() || s[0] == '#') continue;
        const size_t eq = s.find('=');
        if (eq == std::string::npos || eq == 0) continue;
        bool ok = true;
        for (size_t i = 0; i < eq; ++i) if (!(std::isupper((unsigned char) s[i]) || std::isdigit((unsigned char) s[i]) || s[i] == '_')) ok = false;
        if (!ok) continue;
        setenv(s.substr(0, eq).c_str(), s.substr(eq + 1).c_str(), 1);
        ++n;
    }
    std::fclose(in);
    return n;
}

static void drafter_state(const char* tag, const strata_one_facts* f) {
    const int rc = strata_dr_rule_apply(f, stdout);
    const strata_dr_rule* r = strata_dr_rule_state();
    std::printf("DRULE %s: rc %d on %d plain_ctx %lld tier_cut %g veto_hybrid %d pause_base %d pause_doublings %d\n", tag, rc, r->on, r->plain_ctx, r->tier_cut, r->veto_hybrid, r->pause_base, r->pause_doublings);
}

static bool missing_pair_faults(FILE* tab) {
    if (!tab || std::fseek(tab, 0, SEEK_SET) != 0) return false;
    std::string log;
    char line[1024];
    while (std::fgets(line, sizeof line, tab)) log += line;
    std::fputs(log.c_str(), stdout);
    return !std::ferror(tab) && log ==
        "[one-fault] one-profile: @pair.lane.row missing for row STRATA_ONE_PAIR_LANE (lane=auto): stop (exit 2)\n"
        "[one-fault] one-profile: @pair.lane.ref_bytes missing for row STRATA_ONE_LANE_BYTES (lane=auto): stop (exit 2)\n";
}

int main(int argc, char** argv) {
    if (argc < 4) return 64;
    const int expect = std::atoi(argv[3]);
    unsetenv("STRATA_ONE_LANE_REF_PICKS"); unsetenv("STRATA_ONE_PAIR_LANE"); unsetenv("STRATA_ONE_LANE_BYTES");
    // DSN2 fix turn 1 (review minor 3): a name set in the parent shell must not leak into a run; the rows of the set file are the only source.
    unsetenv("STRATA_ONE_PAIR"); unsetenv("STRATA_ONE_MODEL"); unsetenv("STRATA_ONE_CLASS_MAX"); unsetenv("STRATA_ONE_DRAFT_RULE");
    const int nrows = export_rows(argv[1]);
    if (nrows < 0) { std::printf("FAIL: cannot read the set file %s\n", argv[1]); return 65; }
    const char* pair = strata_one_env("STRATA_ONE_PAIR");
    std::printf("set rows exported %d; STRATA_ONE_PROFILE=%s; STRATA_ONE_PC=%s; STRATA_ONE_PAIR=%s\n", nrows, strata_one_env("STRATA_ONE_PROFILE") ? strata_one_env("STRATA_ONE_PROFILE") : "(unset)",
                strata_one_env("STRATA_ONE_PC") ? strata_one_env("STRATA_ONE_PC") : "(unset)", pair ? pair : "(unset)");
    strata_oc_facts f;
    strata_oc_facts_init(&f);
    strata_oc_set(&f, "engine", "ds4");
    const int n = strata_oc_load_kv(&f, argv[2], "m.", nullptr);   // the pack facts, as ds4_one.hpp:57
    if (n < 0) { std::printf("FAIL: cannot read the model facts %s\n", argv[2]); return 66; }
    strata_oc_set_ll(&f, "r.ctx", 131072);
    strata_oc_set_ll(&f, "r.slots", 1);
    FILE* tab = argc > 4 ? std::fopen(argv[4], "w+b") : nullptr;
    // the call of ds4_one.hpp:75-76: the 5 names read with strata_one_env
    const int rc = strata_op_resolve(strata_one_env("STRATA_ONE_PROFILE"), strata_one_env("STRATA_ONE_PC"), strata_one_env("STRATA_ONE_MODEL"),
                                     strata_one_env("STRATA_ONE_PAIR"), strata_one_env("STRATA_ONE_CLASS_MAX"), &f, strata_op_global(), tab ? tab : stderr);
    const char* why = "";
    const int on = rc == 0 ? strata::one::lane::decide_auto(&why) : -2;
    const bool ok = expect == -2
        ? rc == -1 && !pair && strata_op_global()->n == 0 && missing_pair_faults(tab)
        : rc == 0 && on == expect;
    if (tab) std::fclose(tab);
    const char* k[3] = {"STRATA_ONE_PAIR_LANE", "STRATA_ONE_LANE_BYTES", "STRATA_ONE_LANE_REF_PICKS"};
    std::printf("resolve rc %d, family %s, entries %d\n", rc, strata_op_global()->family, strata_op_global()->n);
    for (int i = 0; i < 3; ++i) { const char* v = strata_one_env(k[i]); std::printf("%s = %s\n", k[i], v ? v : "(unset)"); }
    if (rc == 0) std::printf("decide_auto %d (%s)\n", on, why);
    else std::printf("decide_auto skipped (resolver rejected the set)\n");
    // the hub step (ds4_one_hub.hpp:57-62): the pair facts with the two names, then the drafter rule
    strata_one_facts fx = {nullptr, 0, 0};
    const int prc = strata_op_pair_facts(&fx, strata_one_env("STRATA_ONE_PROFILE"), strata_one_env("STRATA_ONE_PAIR"), stdout);
    std::printf("pair facts rc %d, count %d\n", prc, fx.n);
    drafter_state("rule as set", &fx);
    setenv("STRATA_ONE_DRAFT_RULE", "on", 1);
    drafter_state("rule on", &fx);
    strata_one_facts_free(&fx);
    strata_op_table_free(strata_op_global());
    strata_oc_facts_free(&f);
    std::printf("dsp_pair_env_test: %s (expected %d, got %d)\n", ok ? "PASS" : "FAIL", expect, on);
    return ok ? 0 : 1;
}
