// h7_drafter_record_test.cpp - H7-2: ink_one_dr::apply writes one [one-drafter] OPEN record for the kinds lookup and dspark
// (FABLE-RULING-REGR-5DEC.md section 55 item 3). Unset drafter switch: no record. argv[1] = a folder for the stderr files.
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "inkling2/ink_one_dr.h"

// link stub: the test never opens a model file
void strata::artifact::StrataFileReader::close() {}

static std::string run_case(const std::string& dir, const char* kinds, int* rc_out, std::string* env_out) {
    const std::string f = dir + "/case.err";
    const pid_t pid = fork();
    if (pid == 0) {
        unsetenv("STRATA_ONE_DRAFTER"); unsetenv("INK_ONE_DRAFTER"); unsetenv("INK_LKP"); unsetenv("INK_DF2_NO_DSPARK");
        if (kinds != nullptr) setenv("STRATA_ONE_DRAFTER", kinds, 1);
        if (freopen(f.c_str(), "w", stderr) == nullptr) _exit(90);
        ink2::InkModelFile mf;
        const bool ok = ink_one_dr::apply(mf);
        const char* a = strata_one_env("INK_LKP"); const char* b = strata_one_env("INK_DF2_NO_DSPARK");
        std::fprintf(stderr, "ENV lkp=%s nodspark=%s\n", a ? a : "-", b ? b : "-");
        std::fflush(stderr);
        _exit(ok ? 0 : 3);
    }
    int st = 0; waitpid(pid, &st, 0);
    *rc_out = WIFEXITED(st) ? WEXITSTATUS(st) : 99;
    std::string all; char buf[512];
    FILE* in = std::fopen(f.c_str(), "r");
    if (in != nullptr) { while (std::fgets(buf, sizeof buf, in) != nullptr) { if (std::strncmp(buf, "ENV ", 4) == 0) *env_out = buf; else all += buf; } std::fclose(in); }
    return all;
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    int fail = 0, rc = 0;
    std::string env, out;
    auto ck = [&](bool ok, const char* m) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", m); if (!ok) ++fail; };

    out = run_case(dir, "lookup", &rc, &env);
    ck(rc == 0, "lookup: apply returns true");
    ck(out.find("[one-drafter] {\"v\":1,\"tp\":\"OPEN\",\"engine\":\"ink\",\"kind\":\"lookup\"") != std::string::npos, "lookup: OPEN record, engine ink");
    ck(env.find("lkp=1") != std::string::npos, "lookup: INK_LKP=1 (behaviour unchanged)");

    out = run_case(dir, "dspark", &rc, &env);
    ck(rc == 0, "dspark: apply returns true");
    ck(out.find("[one-drafter] {\"v\":1,\"tp\":\"OPEN\",\"engine\":\"ink\",\"kind\":\"dspark\"") != std::string::npos, "dspark: OPEN record, engine ink");
    ck(env.find("nodspark=0") != std::string::npos, "dspark: INK_DF2_NO_DSPARK=0 (behaviour unchanged)");

    out = run_case(dir, nullptr, &rc, &env);
    ck(rc == 0 && out.find("[one-drafter]") == std::string::npos, "unset switch: no record");
    std::printf(fail == 0 ? "PASS\n" : "FAILED\n");
    return fail;
}
