// snap_two_tu_test.cpp - U-B3a-4c (RULING-B3A-GATE3.md 3a, gate run 3 fault). ASD-STE100. Host test, no CUDA, no card.
// Fault of gate run 3: strata_op_facts_snap() was "static inline" with a function-local static: one copy for each translation unit. The resolver filled the copy of
// ink_main.cpp; the readers in the CUDA unit saw an empty copy and stopped every leg: "[one-fault] one-place: missing or invalid pair.kv.grow_quantum_tokens: stop (exit 2)".
// This test has TWO units (this file and snap_two_tu_unit2.cpp), the REAL data files, STRATA_ONE_STRICT=1 and STRATA_ONE_LANE=auto.
// Unit 1 resolves. Unit 2 reads the 5 readers (16, 256, 256, 1024, 8192) and one_reserve_bytes (src auto:pair.reserve.dyn: 112 MiB at N=1, 320 MiB at N=2).
// Usage: snap_two_tu_test PROFILE MODEL_FACTS PAIR TMPDIR [LIST]   (files of engine/data/one and engine/data/one/gen). LIST = text file of the kit (b3a_gate.py strict-rows):
//   lines "reader FACT LO HI EXPECT": each FACT must be one of the 5 readers of unit 2 and give EXPECT; any other line kind is ignored.
// Exit 0 = all checks as expected. g++ -std=c++17 -Wall -Wextra -Werror -I <tree>/engine/src -I <tree>/engine/src/one/core snap_two_tu_test.cpp snap_two_tu_unit2.cpp
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include "one_core.hpp"
#include "one_params.hpp"
#include "one_place.hpp"

extern "C++" int snap_unit2_reader(const char* fact, int* out);
extern "C++" int snap_unit2_reserve(int n, long long c, long long* bytes, const char** src);
extern "C++" int snap_unit2_logit_rows(int s, int* rows);
extern "C++" const void* snap_unit2_addr(void);

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } else { printf("ok   "); printf(__VA_ARGS__); printf("\n"); } } while (0)

static const char* kReaders[5] = { "pair.kv.read_m_max", "pair.kv.reserve_tokens", "pair.kv.align_tokens", "pair.kv.grow_quantum_tokens", "m.drafter.kv_step_tokens" };
static const int kWant[5] = { 16, 256, 256, 1024, 8192 };

int main(int argc, char** argv) {
    if (argc < 5) { printf("usage: snap_two_tu_test PROFILE MODEL PAIR TMPDIR [LIST]\n"); return 64; }
    const std::string tmp = argv[4];
    const char* names[] = { "STRATA_ONE_E2_READ_M", "STRATA_ONE_E2_RESERVE_TOKENS", "STRATA_ONE_E2_ALIGN_TOKENS", "STRATA_ONE_E2_GROW_QUANTUM", "STRATA_ONE_E2_DRAFTER_STEP",
                            "STRATA_ONE_RESERVE_MIB", "INK_ONE_RESERVE_MIB" };
    for (const char* n : names) unsetenv(n);     // the user names would answer for the rows: the test needs the data rows
    setenv("STRATA_ONE_STRICT", "1", 1);
    setenv("STRATA_ONE_LANE", "auto", 1);
    // the PC text: the rows that the gate PC copy holds (machine.memory.available_gb, owner.min_avail_ram_gb 6.0 of b3a-jobs.json pc_gate, pc.gpu.alloc_gran_mib 8)
    const std::string pc = tmp + "/snap-pc.txt";
    { FILE* f = fopen(pc.c_str(), "w"); if (!f) return 65;
      fputs("machine.memory.available_gb 57.71\nowner.pin_cap_gb 8\nowner.min_avail_ram_gb 6.0\ngpu.alloc_gran_mib 8\nmachine.gpus.0.vram_mib 16376\n", f); fclose(f); }
    // before the resolve: the shared snapshot is empty (no facts)
    CHECK(strata_one_params_facts() == NULL, "before the resolve both units see no facts");
    // ---- unit 1: the resolve (as ink_main.cpp does through ink_one_params::apply)
    strata_oc_facts f; strata_oc_facts_init(&f);
    strata_oc_set(&f, "engine", "ink");
    strata_oc_set(&f, "r.reserve_single_mib", "32");
    const int rc = strata_op_resolve(argv[1], pc.c_str(), argv[2], argv[3], "B", &f, strata_op_global(), stderr);
    CHECK(rc == 0, "unit 1: strata_op_resolve with the real profile, model facts, pair and a PC with the gate rows: rc 0 (got %d)", rc);
    CHECK(strata_one_params_facts() != NULL, "unit 1 holds the resolved facts");
    CHECK(snap_unit2_addr() == (const void*) strata_op_facts_snap(), "ONE snapshot object for the whole program: unit 2 address %p = unit 1 address %p", snap_unit2_addr(), (const void*) strata_op_facts_snap());
    // ---- unit 2: the readers
    for (int i = 0; i < 5; ++i) {
        int v = -1;
        const int r = snap_unit2_reader(kReaders[i], &v);
        CHECK(r == 0 && v == kWant[i], "unit 2 reader %s gives %d (rc %d, want %d)", kReaders[i], v, r, kWant[i]);
    }
    long long b1 = 0, b2 = 0; const char* s1 = NULL; const char* s2 = NULL;
    const int r1 = snap_unit2_reserve(1, 8192, &b1, &s1);
    const int r2 = snap_unit2_reserve(2, 18176, &b2, &s2);
    CHECK(r1 == 0 && s1 != NULL && strcmp(s1, "auto:pair.reserve.dyn") == 0, "unit 2 one_reserve_bytes N=1: src %s (want auto:pair.reserve.dyn)", s1 ? s1 : "(null)");
    CHECK(r1 == 0 && b1 == 112LL * 1048576LL, "unit 2 one_reserve_bytes N=1 C=8192: %lld MiB (want 112)", b1 >> 20);
    CHECK(r2 == 0 && s2 != NULL && strcmp(s2, "auto:pair.reserve.dyn") == 0 && b2 == 320LL * 1048576LL, "unit 2 one_reserve_bytes N=2 C=18176: %lld MiB src %s (want 320, auto:pair.reserve.dyn)", b2 >> 20, s2 ? s2 : "(null)");
    int rows = 0;
    CHECK(snap_unit2_logit_rows(1, &rows) == 0 && rows == 8, "unit 2 m.reserve.m_solo gives %d (want 8)", rows);
    CHECK(snap_unit2_logit_rows(2, &rows) == 0 && rows == 32, "unit 2 m.reserve.m_forest_cap gives %d (want 32)", rows);
    // ---- the list of the kit (one list, two users): each reader row of the list must be one of the 5 and give its expected value
    if (argc > 5) {
        FILE* l = fopen(argv[5], "r"); char ln[512]; int n = 0;
        CHECK(l != NULL, "list file %s opens", argv[5]);
        while (l && fgets(ln, sizeof ln, l)) {
            char kind[32], fact[128]; long lo, hi, want;
            if (sscanf(ln, "%31s %127s %ld %ld %ld", kind, fact, &lo, &hi, &want) == 5 && strcmp(kind, "reader") == 0) {
                int v = -1; const int r = snap_unit2_reader(fact, &v);
                CHECK(r == 0 && v == want && v >= lo && v <= hi, "list row %s: unit 2 gives %d (rc %d, want %ld in %ld..%ld)", fact, v, r, want, lo, hi);
                ++n;
            }
        }
        if (l) fclose(l);
        CHECK(n == 5, "the list holds 5 reader rows (got %d)", n);
    }
    strata_op_table_free(strata_op_global());
    strata_oc_facts_free(&f);
    printf("snap_two_tu_test: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
