// h7_alias_names_test.cpp - H7-5 (REGR 58.3 B): the alias rows of STRATA_ONE_WAVE, INK_ILV (both to STRATA_ONE_SCHED) and STRATA_ONE_PLACE_HOLD (to INK_TM1).
// Use: h7_alias_names_test <one-alias.txt>. Each case runs in a child process (the overlay has no reset). The test writes no file.
// The alias writes to the overlay; the test copies it to the OS environment as the engines do (strata_one_publish_os), then reads getenv.
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include "one_alias.hpp"
#include "inkling2/ink_trace.h"

static const char* PATH;
static const char* NAMES[] = { "STRATA_ONE_SCHED", "STRATA_ONE_WAVE", "INK_ILV", "STRATA_ONE_PLACE_HOLD", "INK_TM1" };
static bool is(const char* n, const char* v) { const char* g = std::getenv(n); return v == nullptr ? g == nullptr : (g != nullptr && !std::strcmp(g, v)); }
static int apply(const char* tag, bool publish = true) {
    FILE* log = std::tmpfile();
    const int rc = strata_one_alias_apply(PATH, tag, log);
    std::fclose(log);
    if (rc == 0 && publish) strata_one_publish_os();
    return rc;
}
// one case: returns 0 = ok, else the number of the failed check
static int cas(int id) {
    for (const char* n : NAMES) unsetenv(n);
    switch (id) {
    case 0: if (apply("ink") != 0) return 1; for (const char* n : NAMES) if (!is(n, nullptr)) return 2; return 0;            // nothing set: nothing written
    case 1: setenv("STRATA_ONE_WAVE", "1", 1); if (apply("ink") != 0) return 1; return is("STRATA_ONE_SCHED", "wavefront") ? 0 : 2;
    case 2: setenv("STRATA_ONE_SCHED", "wavefront", 1); if (apply("ink") != 0) return 1; return is("STRATA_ONE_WAVE", "1") ? 0 : 2;
    case 3: setenv("STRATA_ONE_SCHED", "ser", 1); if (apply("ink") != 0) return 1; return (is("STRATA_ONE_WAVE", nullptr) && is("INK_ILV", nullptr)) ? 0 : 2;   // another policy writes no old name
    case 4: setenv("INK_ILV", "1", 1); if (apply("ink") != 0) return 1; return is("STRATA_ONE_SCHED", "interleave") ? 0 : 2;
    case 5: setenv("STRATA_ONE_SCHED", "interleave", 1); if (apply("ink") != 0) return 1; return is("INK_ILV", "1") ? 0 : 2;
    case 6: setenv("STRATA_ONE_SCHED", "wavefront", 1); setenv("STRATA_ONE_WAVE", "0", 1); return apply("ink") == 2 ? 0 : 1;   // conflict stays a fault
    case 7: setenv("STRATA_ONE_PLACE_HOLD", "1", 1); if (apply("ink") != 0) return 1; return is("INK_TM1", "1") ? 0 : 2;
    case 8: setenv("STRATA_ONE_PLACE_HOLD", "0", 1); if (apply("ink") != 0) return 1; return is("INK_TM1", "0") ? 0 : 2;
    case 9: setenv("INK_TM1", "1", 1); if (apply("ink") != 0) return 1; return is("STRATA_ONE_PLACE_HOLD", "1") ? 0 : 2;
    case 10: setenv("STRATA_ONE_PLACE_HOLD", "9z", 1); return apply("ink") == 2 ? 0 : 1;                                          // bad value: fault
    case 12: setenv("STRATA_ONE_SCHED", "admit", 1); if (apply("ink") != 0) return 1; return (is("STRATA_ONE_WAVE", nullptr) && is("INK_ILV", nullptr) && is("INK_MSF", nullptr) && is("INK_DPSSER", nullptr)) ? 0 : 2;   // admit is a value of the core (one_sched.hpp:44): the map passes it and writes no old name
    case 11: setenv("STRATA_ONE_WAVE", "1", 1); setenv("INK_ILV", "1", 1); setenv("STRATA_ONE_PLACE_HOLD", "1", 1);               // the ds4 tag skips the three rows
             if (apply("ds4") != 0) { return 1; }
             return (is("STRATA_ONE_SCHED", nullptr) && is("INK_TM1", nullptr)) ? 0 : 2;
    case 13:   // Neon MAJOR 2: Inkling2 with NO profile and NO publish to the OS environment: the overlay value of the alias must reach the TM1 reader
        setenv("STRATA_ONE_PLACE_HOLD", "1", 1);
        if (strata_one_params_active()) return 3;                       // the case needs "no profile"
        if (apply("ink", false) != 0) return 1;
        if (std::getenv("INK_TM1") != nullptr) return 4;                // nothing was published: the raw environment has no INK_TM1
        return ink_trace::env_int("INK_TM1", 0, 1, 0) == 1 ? 0 : 2;     // the read of ink_e2.h:96 tm1(): once the alias wrote the overlay, params_active is true (one_params.hpp:93-94) and the read goes to the overlay
    case 14:   // control: no alias name set: tm1_switch() is false
        if (apply("ink", false) != 0) return 1;
        return ink_trace::env_int("INK_TM1", 0, 1, 0) == 1 ? 2 : 0;
    default: return 99;
    }
}
static int count_rows(const char* needle) {
    std::ifstream in(PATH); std::string l; int n = 0;
    while (std::getline(in, l)) if (l.rfind(needle, 0) == 0) ++n;
    return n;
}
int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: h7_alias_names_test one-alias.txt\n"); return 64; }
    PATH = argv[1];
    int bad = 0, n = 0;
    auto ck = [&](bool ok, const char* m) { ++n; std::printf("%s %s\n", ok ? "ok  " : "FAIL", m); if (!ok) ++bad; };
    ck(count_rows("ALIAS|STRATA_ONE_SCHED|STRATA_ONE_WAVE|") == 1, "one row STRATA_ONE_WAVE");
    ck(count_rows("ALIAS|STRATA_ONE_SCHED|INK_ILV|") == 1, "one row INK_ILV");
    ck(count_rows("ALIAS|STRATA_ONE_PLACE_HOLD|INK_TM1|") == 1, "one row STRATA_ONE_PLACE_HOLD");
    static const char* T[] = { "nothing set: nothing written", "WAVE=1 writes SCHED=wavefront", "SCHED=wavefront writes WAVE=1", "SCHED=ser writes no old name",
        "INK_ILV=1 writes SCHED=interleave", "SCHED=interleave writes INK_ILV=1", "SCHED=wavefront + WAVE=0 is a fault (rc 2)", "PLACE_HOLD=1 writes INK_TM1=1",
        "PLACE_HOLD=0 writes INK_TM1=0", "INK_TM1=1 writes PLACE_HOLD=1", "PLACE_HOLD=9z is a fault (rc 2)", "tag ds4 skips the three rows", "STRATA_ONE_SCHED=admit passes the alias check (rc 0, no old name written)",
        "no profile, no publish: PLACE_HOLD=1 reaches the INK_TM1 reader (ink_trace::env_int, overlay read)", "no profile, no publish: nothing set, INK_TM1 reads false" };
    for (int i = 0; i < 15; ++i) {
        const pid_t pid = fork();
        if (pid == 0) _exit(cas(i));
        int st = 0; waitpid(pid, &st, 0);
        const int rc = WIFEXITED(st) ? WEXITSTATUS(st) : 98;
        char m[160]; std::snprintf(m, sizeof m, "%s (rc %d)", T[i], rc);
        ck(rc == 0, m);
    }
    std::printf("h7_alias_names_test: %d checks, %d bad\n", n, bad);
    return bad ? 1 : 0;
}
