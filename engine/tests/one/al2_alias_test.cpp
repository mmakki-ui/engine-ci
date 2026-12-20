// al2_alias_test.cpp - AL2 item 2: STRATA_ONE_KV_FMT through strata_one_alias_apply with the TREE table (argv[1] = engine/data/one/one-alias.txt). ASD-STE100.
// Rule of ruling section 27 (c) 4: a check of a new switch value goes through the alias table, not only through the reader.
// Each case runs in a child process: the core keeps an overlay of written values (one_core.hpp:418), so a case must start clean.
// Cases (tag ink): auto with INK_KVC1=1 and with INK_KVC1 unset = rc 0 and no write of INK_KVC1; 0..3 write the same value to an unset INK_KVC1;
// a bad value = rc 2 with one [one-fault] line; a conflict (KV_FMT=1, INK_KVC1=2) = rc 2. Tag ds4: the table has a ONE row and no ALIAS row for this name (AL2 item 4): rc 0 and no write of INK_KVC1.
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "one/core/one_alias.hpp"
static std::string logp;
static const char* table;
static int run(const char* tag, std::string* out) {
    FILE* lg = std::fopen(logp.c_str(), "wb");
    if (!lg) return -1;
    const int rc = strata_one_alias_apply(table, tag, lg);
    std::fclose(lg);
    FILE* r = std::fopen(logp.c_str(), "rb"); char b[4096]; size_t n = r ? std::fread(b, 1, sizeof b - 1, r) : 0; if (r) std::fclose(r);
    b[n] = 0; if (out) *out = b;
    return rc;
}
static int faults(const std::string& s) { int n = 0; size_t p = 0; while ((p = s.find("[one-fault]", p)) != std::string::npos) { ++n; p += 11; } return n; }
static bool is(const char* name, const char* v) { const char* g = strata_one_env(name);   /* core view: the overlay first, then the parent */ return v == nullptr ? g == nullptr : (g != nullptr && strcmp(g, v) == 0); }
// one case: returns 0 = ok, else the number of the failed check
static int cas(int id) {
    std::string o;
    clearenv();   // no STRATA_ONE_* or INK_* word of the caller shell reaches the case (form of x5/AL2/leg_alias_harness.cpp:30)
    switch (id) {
    case 0: setenv("STRATA_ONE_KV_FMT", "auto", 1); setenv("INK_KVC1", "1", 1);   // auto + INK_KVC1=1: rc 0, no write, no fault
        if (run("ink", &o) != 0) return 1;
        if (faults(o) != 0) return 2;
        if (!is("INK_KVC1", "1")) return 3;
        if (!is("STRATA_ONE_KV_FMT", "auto")) return 4;
        return 0;
    case 1: setenv("STRATA_ONE_KV_FMT", "auto", 1);                               // auto + INK_KVC1 unset: rc 0, still unset, no ALIAS line for INK_KVC1
        if (run("ink", &o) != 0) return 1;
        if (faults(o) != 0) return 2;
        if (!is("INK_KVC1", nullptr)) return 3;
        if (o.find("\"name\":\"INK_KVC1\"") != std::string::npos) return 4;
        return 0;
    case 2: case 3: case 4: case 5: { char s[2] = { (char) ('0' + id - 2), 0 };   // 0..3 write the same value to an unset INK_KVC1
        setenv("STRATA_ONE_KV_FMT", s, 1);
        if (run("ink", &o) != 0) return 1;
        if (!is("INK_KVC1", s)) return 3;
        return 0; }
    case 6: setenv("STRATA_ONE_KV_FMT", "banana", 1);                             // bad value: rc 2, one fault line
        if (run("ink", &o) != 2) return 1;
        if (faults(o) != 1) return 2;
        return 0;
    case 7: setenv("STRATA_ONE_KV_FMT", "1", 1); setenv("INK_KVC1", "2", 1);      // conflict stays a fault
        if (run("ink", &o) != 2) return 1;
        if (faults(o) != 1) return 2;
        return 0;
    case 8: setenv("STRATA_ONE_KV_FMT", "2", 1); setenv("INK_KVC1", "2", 1);      // same value on both names: no fault
        if (run("ink", &o) != 0) return 1;
        return 0;
    case 9: setenv("INK_KVC1", "3", 1);                                           // old name alone writes the one name
        if (run("ink", &o) != 0) return 1;
        if (!is("STRATA_ONE_KV_FMT", "3")) return 3;
        return 0;
    case 10: setenv("STRATA_ONE_KV_FMT", "auto", 1);                              // tag ds4: a ONE row, no ALIAS row: rc 0, no write of INK_KVC1
        if (run("ds4", &o) != 0) return 1;
        if (!is("INK_KVC1", nullptr)) return 3;
        return 0;
    case 11: setenv("STRATA_ONE_KV_FMT", "auto", 1);                              // AL2 item 4: the ONE rows note the names as read for their tag
        if (run("ds4", &o) != 0) return 1;
        if (strata_one_read_known("STRATA_ONE_KV_FMT") != 1) return 2;
        if (strata_one_read_known("STRATA_ONE_KV_FIRST") != 1) return 3;
        if (strata_one_read_known("STRATA_ONE_LANE_PROBE") != 1) return 4;
        if (strata_one_read_known("STRATA_ONE_HUGE") != 1) return 5;
        return 0;   // HUGE: the ds4 ALIAS row
    case 12:
        if (run("ink", &o) != 0) return 1;
        if (strata_one_read_known("STRATA_ONE_HUGE") != 1) return 2;
        if (strata_one_read_known("STRATA_ONE_KV_FMT") != 1) return 3;
        return 0;   // HUGE: the ink ONE row; KV_FMT: the ink ALIAS row
    }
    return 99;
}
int main(int argc, char** argv) {
    if (argc < 3) return 2;
    table = argv[1];
    logp = std::string(argv[2]) + "_al2_log.txt";
    int bad = 0;
    const int N = 13;
    for (int id = 0; id < N; ++id) {
        fflush(stdout);
        const pid_t pid = fork();
        if (pid == 0) _exit(cas(id));
        int st = 0; waitpid(pid, &st, 0);
        const int rc = WIFEXITED(st) ? WEXITSTATUS(st) : 98;
        if (rc != 0) { ++bad; std::printf("FAIL case %d: check %d\n", id, rc); }
    }
    std::printf("al2_alias_test: %d cases, %d bad\n", N, bad);
    return bad ? 1 : 0;
}
