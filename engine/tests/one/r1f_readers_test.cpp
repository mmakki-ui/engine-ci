// r1f_readers_test.cpp - R1F item 2: the 3 core readers (STRATA_ONE_SER_SLICE, STRATA_ONE_LANE_SPIN_US, STRATA_ONE_STORE).
// A bad value = one [one-fault] line and exit 2; unset (and a good value) keeps its result. Each case runs in a child (the readers cache in a static).
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "one_ser.hpp"
#include "one_lane_pool.hpp"
#include "one_store_cap.hpp"

enum { SER = 0, SPIN = 1, STORE = 2 };
static const char* const kName[3] = { "STRATA_ONE_SER_SLICE", "STRATA_ONE_LANE_SPIN_US", "STRATA_ONE_STORE" };

// the result of the reader as an int (STORE: the cap in MB for parent = 1000 GB, avail unknown), written to the pipe fd
static long result(int which) {
    if (which == SER) return ::strata::one::one_ser_slice();
    if (which == SPIN) return ::strata::one::lane::pool::lane_spin_us(77);
    const size_t parent = (size_t) 1000 << 30;
    return (long) (::strata::one::one_store_ram_cap(parent, false, -1.0) >> 20);
}
// returns the exit status; *out gets the result when the child exits 0; *fault = the stderr had one [one-fault] line
static int run(int which, const char* val, long* out, int* fault) {
    int po[2], pe[2];
    if (pipe(po) != 0 || pipe(pe) != 0) return -1;
    fflush(stdout); fflush(stderr);
    const pid_t pid = fork();
    if (pid == 0) {
        dup2(pe[1], 2); close(po[0]); close(pe[0]);
        for (int i = 0; i < 3; ++i) unsetenv(kName[i]);
        if (val != nullptr) setenv(kName[which], val, 1);
        const long r = result(which);
        if (write(po[1], &r, sizeof r) != (ssize_t) sizeof r) _exit(9);
        _exit(0);
    }
    close(po[1]); close(pe[1]);
    char eb[1024] = {0};
    const ssize_t n = read(pe[0], eb, sizeof eb - 1);
    *fault = n > 0 && std::strstr(eb, "[one-fault]") != nullptr && std::strstr(eb, kName[which]) != nullptr;
    *out = -1;
    if (read(po[0], out, sizeof *out) != (ssize_t) sizeof *out) *out = -1;
    int st = 0; waitpid(pid, &st, 0);
    close(po[0]); close(pe[0]);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -2;
}
static int fails = 0;
static void good(int w, const char* v, long want) {
    long r; int f; const int rc = run(w, v, &r, &f);
    const bool ok = rc == 0 && r == want && !f;
    std::printf("%s %s=%s -> rc %d result %ld (want %ld)\n", ok ? "ok  " : "FAIL", kName[w], v ? v : "(unset)", rc, r, want);
    if (!ok) ++fails;
}
static void bad(int w, const char* v) {
    long r; int f; const int rc = run(w, v, &r, &f);
    const bool ok = rc == 2 && f;
    std::printf("%s %s=%s -> rc %d fault-line %d (want rc 2, one [one-fault] line)\n", ok ? "ok  " : "FAIL", kName[w], v, rc, f);
    if (!ok) ++fails;
}
int main() {
    // unset = the parent value
    good(SER, nullptr, 0); good(SPIN, nullptr, 77); good(STORE, nullptr, 1000L << 10);
    // good values keep their result
    good(SER, "", 0); good(SER, "0", 0); good(SER, "12", 12);
    good(SPIN, "0", 0); good(SPIN, "300", 300); good(SPIN, "", 0);
    good(STORE, "", 1000L << 10); good(STORE, "0", 1000L << 10); good(STORE, "8", 8L << 10); good(STORE, "2.5", 2560);
    // a bad value = exit 2
    const char* const b[] = { "abc", "-5", "1x", "0x10", "99999999999" };
    for (const char* v : b) { bad(SER, v); bad(SPIN, v); }
    const char* const bs[] = { "abc", "-1", "1x", "nan", "inf", "5GB" };
    for (const char* v : bs) bad(STORE, v);
    std::printf(fails == 0 ? "ALL PASS\n" : "FAILED %d\n", fails);
    return fails;
}
