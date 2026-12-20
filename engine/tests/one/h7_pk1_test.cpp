// h7_pk1_test.cpp - H7-5 row PK1 (INK_PK1, lever of KP1): the switch is read by ink_trace::pk1(), default OFF.
// Each case runs in a child process, because pk1() reads the environment one time a process.
// Cases: unset = false; "0" = false; "1" = true; "2" and "x" = false with the "ignored" line; the RUN record prints one time for two calls.
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "inkling2/ink_trace.h"

static int child(const char* val, const std::string& errf, bool* on_out) {
    const pid_t pid = fork();
    if (pid == 0) {
        unsetenv("INK_PK1");
        if (val != nullptr) setenv("INK_PK1", val, 1);
        if (freopen(errf.c_str(), "w", stderr) == nullptr) _exit(90);
        const bool on = ink_trace::pk1();
        ink_trace::pk1_rec("RUN", "\"packs\":1,\"shared\":0");
        ink_trace::pk1_rec("RUN", "\"packs\":2,\"shared\":0");
        std::fflush(stderr);
        _exit(on ? 11 : 10);
    }
    int st = 0; waitpid(pid, &st, 0);
    const int rc = WIFEXITED(st) ? WEXITSTATUS(st) : 99;
    *on_out = rc == 11;
    return rc;
}
static std::string slurp(const std::string& f) {
    std::string s; char b[512]; FILE* in = std::fopen(f.c_str(), "r");
    if (in) { while (std::fgets(b, sizeof b, in)) s += b; std::fclose(in); }
    return s;
}
static int count(const std::string& s, const char* t) { int n = 0; for (size_t p = 0; (p = s.find(t, p)) != std::string::npos; p += std::strlen(t)) ++n; return n; }

int main(int argc, char** argv) {
    const std::string f = std::string(argc > 1 ? argv[1] : ".") + "/pk1.err";
    int fail = 0; bool on = false;
    auto ck = [&](bool ok, const char* m) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", m); if (!ok) ++fail; };
    int rc = child(nullptr, f, &on);  ck((rc == 10 || rc == 11) && !on, "unset: pk1() false (default OFF)");
    ck(slurp(f).find("[ink-trace]") == std::string::npos, "unset: no fault line");
    rc = child("0", f, &on);          ck(rc == 10 && !on, "INK_PK1=0: false");
    rc = child("1", f, &on);          ck(rc == 11 && on, "INK_PK1=1: true");
    const std::string o1 = slurp(f);
    ck(count(o1, "[ink-pk1] {\"v\":1,\"seq\":0,\"tp\":\"RUN\"") == 1, "RUN record prints one time for two calls");
    rc = child("2", f, &on);          ck(rc == 10 && !on && slurp(f).find("INK_PK1=2 is not a whole number") != std::string::npos, "INK_PK1=2: ignored, false, one text line");
    rc = child("x", f, &on);          ck(rc == 10 && !on, "INK_PK1=x: ignored, false");
    std::printf(fail == 0 ? "PASS\n" : "FAILED\n");
    return fail;
}
