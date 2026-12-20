// u8d2_family_test.cpp - host test of U8d2 (ASD-STE100): the family facts of an Inkling2 start reach the resolver, the log keeps ONE RESOLVE line.
// It runs the real functions of ink_one_family.h (the code that ink_one_params::pre_open and apply call) on the real profile engine/data/one/one-profile.txt.
// g++ -std=c++17 -Wall -Wextra -Werror -I <tree>/engine/src -I <tree>/engine/src/one/core u8d2_family_test.cpp -o t && ./t <profile> <tmp dir>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>

#include "one_core.hpp"
#include "one_alias.hpp"
#include "one_params.hpp"
#include "inkling2/ink_one_family.h"

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

struct Cfg { int n_phys, n_experts, top_k, hidden, vocab_unpadded, core_start, core_end, num_passes; };
static const Cfg kInk = {43, 256, 8, 4096, 100000, 10, 20, 3};   // Inkling2 shape: loop count 3

static void wr(const std::string& p, const char* t) { FILE* f = std::fopen(p.c_str(), "wb"); if (f) { std::fputs(t, f); std::fclose(f); } }
static const char* val(const strata_op_table* t, const char* k) {
    for (int i = 0; i < t->n; ++i) if (std::strcmp(t->a[i].name, k) == 0) return t->a[i].val;
    return nullptr;
}
static const char* kSix[6] = {"STRATA_ONE_E2_ALIGN_TOKENS", "STRATA_ONE_E2_READ_M", "STRATA_ONE_E2_RESERVE_TOKENS", "STRATA_ONE_LANE_BYTES", "STRATA_ONE_LANE_REF_PICKS", "STRATA_ONE_PAIR_LANE"};

static std::string slurp(std::FILE* f) {
    std::string s; char b[512]; size_t n;
    std::rewind(f);
    while ((n = std::fread(b, 1, sizeof(b), f)) > 0) s.append(b, n);
    return s;
}
static int count_of(const std::string& s, const char* needle) {
    int n = 0; size_t p = 0;
    while ((p = s.find(needle, p)) != std::string::npos) { ++n; p += std::strlen(needle); }
    return n;
}

static std::string g_dir;
// U-B3a-5 (B0-65): a scratch log file under dir (g_dir = argv[2], the test tmp dir), not std::tmpfile() (glibc fixes it to /tmp: rc 1 when /tmp is full). The file is unlinked at once; fclose frees it. nullptr when it cannot open.
static std::FILE* open_scratch_file(const std::string& dir) {
    std::string t = dir + "/scratch.XXXXXX";
    const int fd = ::mkstemp(&t[0]);
    if (fd < 0) { std::printf("FAIL: mkstemp %s\n", t.c_str()); ++fails; return nullptr; }
    ::unlink(t.c_str());
    std::FILE* f = ::fdopen(fd, "w+b");
    if (f == nullptr) { ::close(fd); std::printf("FAIL: fdopen %s\n", t.c_str()); ++fails; }
    return f;
}
static const char* g_prof;
static std::string pcp() { return g_dir + "/pc.txt"; }
static std::string prp() { return g_dir + "/pair.txt"; }

// kind: 0 = Inkling2 pre-open facts (engine + container only); 1 = Inkling2 facts after the open (fill_family_facts); 2 = DeepSeek facts (flat-moe, no loop count); 3 = no model facts
static void make_facts(strata_oc_facts* f, int kind) {
    strata_oc_facts_init(f);
    strata_oc_set(f, "engine", kind == 2 ? "ds4" : "ink");
    strata_oc_set(f, "m.container", "strata");
    if (kind == 1) {
        ink_one_family::fill_family_facts(f, kInk);
        // U-B3a-3 (CS3): the model paths are facts of the model file (rows expert_profile and drafter.file of gen/ink.model-facts.txt), not text of the profile
        strata_oc_set(f, "m.expert_profile", "/x/profile.bin");
        strata_oc_set(f, "m.drafter.file", "/x/drafter.st");
    }
    if (kind == 2) { strata_oc_set_ll(f, "m.num_hidden_layers", 43); strata_oc_set_ll(f, "m.n_routed_experts", 256); strata_oc_set_ll(f, "m.hc_mult", 4); }   // U-B3a-3 (CS3): m.hc_mult marks the DeepSeek rows
}

// The Inkling2 start of ink_main.cpp: pass 1 (pre_open), pass 2 (apply) with the family check. Returns the log text. facts2 = the kind of the pass 2 facts.
static std::string ink_start(int hub_follows, int facts2, strata_op_table* t2, int* fault_lines) {
    std::FILE* log = open_scratch_file(g_dir);
    strata_oc_facts f1, f2;
    strata_op_table t1;
    std::memset(&t1, 0, sizeof(t1));
    make_facts(&f1, 0);
    CHECK(ink_one_family::resolve_pass(g_prof, pcp().c_str(), nullptr, prp().c_str(), "A", &f1, &t1, log, hub_follows) == 0);
    strata_oc_facts_free(&f1);
    strata_op_table_free(&t1);
    if (hub_follows) {
        make_facts(&f2, facts2);
        CHECK(ink_one_family::resolve_pass(g_prof, pcp().c_str(), nullptr, prp().c_str(), "A", &f2, t2, log, 0) == 0);
        strata_oc_facts_free(&f2);
        *fault_lines = ink_one_family::family_check(t2, log);
    }
    const std::string s = slurp(log);
    std::fclose(log);
    return s;
}

int main(int argc, char** argv) {
    if (argc < 3) return 64;
    g_prof = argv[1];
    g_dir = argv[2];
    ::mkdir(g_dir.c_str(), 0755);
    wr(pcp(), "pc_key testpc\n");
    // U-B3a-4 (B0-59): the profile rows STRATA_ONE_E2_{READ_M,RESERVE_TOKENS,ALIGN_TOKENS} are @pair.kv.* rows: the mock pair file holds them as the real pair file of the PC does (CARRIED v16 values)
    wr(prp(), "lane.ref_bytes 4040079\nlane.ref_picks 1.51\nlane.row 0.519491,3.38724e+08,0.00433337,0.196,1.8661e+07,0.112001,1.74593\n"
              "kv.align_tokens 256\nkv.reserve_tokens 256\nkv.grow_quantum_tokens 1024\nkv.read_m_max 16\n");

    // 1. Inkling2 start with a model open after it: ONE RESOLVE line, family loop-moe, the 6 lost rows set, no fault line.
    {
        strata_op_table t; std::memset(&t, 0, sizeof(t)); int fl = -1;
        const std::string s = ink_start(1, 1, &t, &fl);
        CHECK(count_of(s, "\"tp\":\"RESOLVE\"") == 1);
        CHECK(count_of(s, "\"family\":\"loop-moe\"") == 1);
        CHECK(count_of(s, "\"family\":\"unknown\"") == 0);
        CHECK(count_of(s, "[one-fault]") == 0);
        CHECK(fl == 0);
        CHECK(std::strcmp(t.family, "loop-moe") == 0);
        for (int i = 0; i < 6; ++i) CHECK(val(&t, kSix[i]) != nullptr);
        std::printf("inkling2 (hub follows): resolve lines=%d family=%s n_set=%d nomatch=%d six rows set\n", count_of(s, "\"tp\":\"RESOLVE\""), t.family, t.n_set, t.n_nomatch);
        strata_op_table_free(&t);
    }
    // 2. DeepSeek guard: flat-moe, its DS4_ rows set, the 3 E2 plan rows (loop-moe only) not set, the 3 lane rows (LANE_BYTES, LANE_REF_PICKS, PAIR_LANE; DSP, family=flat-moe too) set.
    {
        strata_oc_facts f; strata_op_table t; std::memset(&t, 0, sizeof(t));
        make_facts(&f, 2);
        std::FILE* log = open_scratch_file(g_dir);
        CHECK(ink_one_family::resolve_pass(g_prof, pcp().c_str(), nullptr, prp().c_str(), "A", &f, &t, log, 0) == 0);
        const std::string s = slurp(log);
        std::fclose(log);
        strata_oc_facts_free(&f);
        CHECK(std::strcmp(t.family, "flat-moe") == 0);
        CHECK(count_of(s, "\"family\":\"flat-moe\"") == 1);
        CHECK(val(&t, "DS4_ROWS26") != nullptr);
        CHECK(val(&t, "DS4_RING_LEND") != nullptr);
        CHECK(ink_one_family::family_check(&t, nullptr) == 0);
        // DSP (5 Dec 2026, ruling section 32): the 3 E2 plan rows stay Inkling2 only; the 3 lane rows (LANE_BYTES, LANE_REF_PICKS, PAIR_LANE) now exist for family=flat-moe too (the lane auto rule needs them).
        for (int i = 0; i < 3; ++i) CHECK(val(&t, kSix[i]) == nullptr);
        for (int i = 3; i < 6; ++i) CHECK(val(&t, kSix[i]) != nullptr);
        std::printf("deepseek guard: family=%s n_set=%d nomatch=%d\n", t.family, t.n_set, t.n_nomatch);
        strata_op_table_free(&t);
    }
    // 3. No model facts at the last pass: family unknown and exactly ONE fault line (not silence).
    {
        strata_op_table t; std::memset(&t, 0, sizeof(t)); int fl = -1;
        const std::string s = ink_start(1, 3, &t, &fl);
        CHECK(std::strcmp(t.family, "unknown") == 0);
        CHECK(fl == 1);
        CHECK(count_of(s, "[one-fault]") == 1);
        CHECK(count_of(s, "\"tp\":\"RESOLVE\"") == 1);
        std::printf("no facts: family=%s fault lines=%d\n", t.family, count_of(s, "[one-fault]"));
        strata_op_table_free(&t);
    }
    // 4. No hub after the pre-open pass (--info, --export; the 4 modes selfcheck, bench, kld, dump-ref call the hub now, 95731c6): the pass logs as before (one RESOLVE line, family unknown, no fault line).
    {
        strata_op_table t; std::memset(&t, 0, sizeof(t)); int fl = -1;
        const std::string s = ink_start(0, 0, &t, &fl);
        CHECK(count_of(s, "\"tp\":\"RESOLVE\"") == 1);
        CHECK(count_of(s, "[one-fault]") == 0);
        strata_op_table_free(&t);
    }
    // 5. A failing quiet pass shows its fault lines (the early-switch fault path): invalid class_max gives rc -1 and the fault text in the log.
    {
        std::FILE* log = open_scratch_file(g_dir);
        strata_oc_facts f; strata_op_table t; std::memset(&t, 0, sizeof(t));
        make_facts(&f, 0);
        CHECK(ink_one_family::resolve_pass(g_prof, pcp().c_str(), nullptr, prp().c_str(), "Z", &f, &t, log, 1) != 0);
        const std::string s = slurp(log);
        std::fclose(log);
        strata_oc_facts_free(&f);
        CHECK(count_of(s, "[one-fault] invalid STRATA_ONE_CLASS_MAX=Z") == 1);
    }
    // 6. Unset = parent: no profile path gives rc 0, an empty log, an inactive table and no fault line.
    {
        std::FILE* log = open_scratch_file(g_dir);
        strata_oc_facts f; strata_op_table t; std::memset(&t, 0, sizeof(t));
        make_facts(&f, 1);
        CHECK(ink_one_family::resolve_pass(nullptr, nullptr, nullptr, nullptr, nullptr, &f, &t, log, 1) == 0);
        CHECK(ink_one_family::resolve_pass("", nullptr, nullptr, nullptr, nullptr, &f, &t, log, 0) == 0);
        CHECK(slurp(log).empty());
        CHECK(t.active == 0);
        CHECK(ink_one_family::family_check(&t, log) == 0);
        CHECK(slurp(log).empty());
        std::fclose(log);
        strata_oc_facts_free(&f);
    }
    std::printf(fails == 0 ? "PASS\n" : "FAILED %d\n", fails);
    return fails == 0 ? 0 : 1;
}
