// r1f_ds4_hub_test.cpp - R1F item 3: ds4_one_hub::strict_after_load calls ds4_one_wp2::finish (ds4_one_wp2.hpp:42) when STRATA_ONE_STRICT is on.
// unset, "" and "0": returns at once (no stderr line). "1" with no wanted state: finish() = 0, goes on. A bad value: [one-fault] line, exit 2.
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "dsv41/ds4_one_hub.hpp"

#ifndef ONE_HUB_WP2
#error "ONE_HUB_WP2 is not set: the DeepSeek hub does not see ds4_one_wp2.hpp"
#endif
// returns the exit status of the child; *err gets its stderr (first bytes)
static int run(const char* val, char* err, size_t n) {
    int pe[2];
    if (pipe(pe) != 0) return -1;
    fflush(stdout); fflush(stderr);
    const pid_t pid = fork();
    if (pid == 0) {
        dup2(pe[1], 2); close(pe[0]);
        unsetenv("STRATA_ONE_STRICT");
        if (val != nullptr) setenv("STRATA_ONE_STRICT", val, 1);
        ds4_one_hub::strict_after_load();
        fflush(stderr);
        _exit(0);
    }
    close(pe[1]);
    size_t got = 0; ssize_t r;
    while (got < n - 1 && (r = read(pe[0], err + got, n - 1 - got)) > 0) got += (size_t) r;   // to EOF: the child must not get SIGPIPE
    err[got] = 0;
    close(pe[0]);
    int st = 0; waitpid(pid, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -2;
}
int main() {
    int fails = 0;
    char e[2048];
    struct { const char* v; int rc; bool line; } t[] = {
        { nullptr, 0, false }, { "", 0, false }, { "0", 0, false },   // off = the parent path: no line, no scan
        { "x", 2, true },                                              // a bad value: finish() != 0 = exit 2
    };
    for (const auto& c : t) {
        const int rc = run(c.v, e, sizeof e);
        const bool line = std::strstr(e, "[one-fault]") != nullptr;
        const bool ok = rc == c.rc && line == c.line && (c.line || e[0] == 0);
        std::printf("%s STRATA_ONE_STRICT=%s -> rc %d fault-line %d\n", ok ? "ok  " : "FAIL", c.v ? c.v : "(unset)", rc, line);
        if (!ok) ++fails;
    }
    const int rc1 = run("1", e, sizeof e);   // on, no wanted state, no set row: finish() = 0, the start goes on
    const bool okc = rc1 == 0 && std::strstr(e, "[one-fault]") == nullptr;
    std::printf("%s STRATA_ONE_STRICT=1 -> rc %d fault-line 0 (want rc 0)\n", okc ? "ok  " : "FAIL", rc1);
    if (!okc) ++fails;
    std::printf(fails == 0 ? "ALL PASS\n" : "FAILED %d\n", fails);
    return fails;
}
