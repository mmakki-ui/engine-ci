// h7_skva_test.cpp - H7-5b: INK_SKVA (lever KK4, class A; REGR 61). Use: h7_skva_test <engine/src/inkling2 dir> <one-alias.txt> <scratch dir>.
// Part A (compiled ink_trace.h, one child process a case): skva_mode() default 0, "1" = 1, "2" = 2, "3" ignored = 0; skva_rows() default 4, "8" = 8, "3" and "9" = 4; the REFUSE record text.
// Part B (the alias row STRATA_ONE_KERN_VATT <- INK_SKVA, real one_alias.hpp): unset writes nothing; consistent values pass; a conflict is a fault (rc 2).
// Part C (text of the patched CUDA files, which no host compiler builds): the hook sits between the attsh branch and the r1v branch, has skva_mode() > 0 as its first term and ONE call;
//   init_check is gated; launch refuses kv_fmt 1 and 3; the self-check has 4 forms (8 cases). The B1 box build is the compile test.
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include "inkling2/ink_trace.h"
#include "one_alias.hpp"

static std::string slurp(const std::string& f) { std::ifstream in(f, std::ios::binary); std::stringstream ss; ss << in.rdbuf(); return ss.str(); }
static int count(const std::string& s, const char* t) { int n = 0; for (size_t p = 0; (p = s.find(t, p)) != std::string::npos; p += std::strlen(t)) ++n; return n; }
static const char* ALIAS_PATH;

// child: INK_SKVA = a, INK_SKVA_ROWS = b (nullptr = unset). exit code = mode * 16 + rows (rows <= 8). The stderr goes to errf.
static int child_trace(const char* a, const char* b, const std::string& errf) {
    const pid_t pid = fork();
    if (pid == 0) {
        unsetenv("INK_SKVA"); unsetenv("INK_SKVA_ROWS");
        if (a) setenv("INK_SKVA", a, 1);
        if (b) setenv("INK_SKVA_ROWS", b, 1);
        if (freopen(errf.c_str(), "w", stderr) == nullptr) _exit(250);
        const int m = ink_trace::skva_mode(), r = ink_trace::skva_rows();
        ink_trace::skva_rec("REFUSE", m, r, 8, 8, -1, -1, -1, "kv_fmt_3");
        std::fflush(stderr);
        _exit(m * 16 + r);
    }
    int st = 0; waitpid(pid, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 255;
}
static bool is(const char* n, const char* v) { const char* g = std::getenv(n); return v == nullptr ? g == nullptr : (g != nullptr && !std::strcmp(g, v)); }
static int apply_ink() {
    FILE* log = std::tmpfile();
    const int rc = strata_one_alias_apply(ALIAS_PATH, "ink", log);
    std::fclose(log);
    if (rc == 0) strata_one_publish_os();
    return rc;
}
static int alias_case(int id) {   // returns 0 = ok
    unsetenv("INK_SKVA"); unsetenv("STRATA_ONE_KERN_VATT");
    switch (id) {
    case 0: if (apply_ink() != 0) return 1; return (is("INK_SKVA", nullptr) && is("STRATA_ONE_KERN_VATT", nullptr)) ? 0 : 2;
    case 1: setenv("INK_SKVA", "1", 1); if (apply_ink() != 0) return 1; return is("INK_SKVA", "1") ? 0 : 2;
    case 2: setenv("INK_SKVA", "1", 1); setenv("STRATA_ONE_KERN_VATT", "skva", 1); return apply_ink() == 0 ? 0 : 1;
    case 3: setenv("INK_SKVA", "1", 1); setenv("STRATA_ONE_KERN_VATT", "parent", 1); return apply_ink() == 2 ? 0 : 1;
    case 4: setenv("INK_SKVA", "2", 1); setenv("STRATA_ONE_KERN_VATT", "skva", 1); return apply_ink() == 2 ? 0 : 1;   // Neon MINOR 2: the value skva means INK_SKVA=1; mode 2 (host tail) is set by INK_SKVA=2 alone: a pair with skva is a fault (a map holds one old value for a one value)
    case 5: setenv("INK_SKVA", "2", 1); setenv("STRATA_ONE_KERN_VATT", "parent", 1); return apply_ink() == 2 ? 0 : 1;
    default: return 99;
    }
}

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: h7_skva_test <engine/src/inkling2> <one-alias.txt> <scratch dir>\n"); return 64; }
    const std::string src = argv[1]; ALIAS_PATH = argv[2]; const std::string f = std::string(argv[3]) + "/skva.err";
    int bad = 0;
    auto ck = [&](bool ok, const char* m) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", m); if (!ok) ++bad; };
    // Part A
    ck(child_trace(nullptr, nullptr, f) == 0 * 16 + 4, "unset: mode 0 (default OFF), rows 4");
    ck(child_trace("0", nullptr, f) == 4, "INK_SKVA=0: mode 0");
    ck(child_trace("1", nullptr, f) == 16 + 4, "INK_SKVA=1: mode 1");
    ck(child_trace("2", "8", f) == 32 + 8, "INK_SKVA=2 INK_SKVA_ROWS=8: mode 2, rows 8");
    ck(child_trace("3", nullptr, f) == 4, "INK_SKVA=3: ignored, mode 0");
    ck(child_trace("1", "3", f) == 16 + 4, "INK_SKVA_ROWS=3: not a row count, rows 4");
    ck(child_trace("1", "9", f) == 16 + 4, "INK_SKVA_ROWS=9: out of range, rows 4");
    child_trace("1", nullptr, f);
    ck(count(slurp(f), "[ink-skva] {\"v\":1,\"seq\":0,\"tp\":\"REFUSE\"") == 1 && slurp(f).find("\"why\":\"kv_fmt_3\"") != std::string::npos, "REFUSE record carries why kv_fmt_3");
    // Part B
    ck(count(slurp(ALIAS_PATH), "ALIAS|STRATA_ONE_KERN_VATT|INK_SKVA|check:") == 1, "one alias row STRATA_ONE_KERN_VATT <- INK_SKVA (check form)");
    static const char* T[] = { "alias: nothing set writes nothing", "alias: INK_SKVA=1 alone: rc 0, no write to other names", "alias: INK_SKVA=1 with KERN_VATT=skva: no fault", "alias: INK_SKVA=1 with KERN_VATT=parent: fault rc 2", "alias: INK_SKVA=2 with KERN_VATT=skva: fault rc 2 (skva = mode 1; documented)", "alias: INK_SKVA=2 with KERN_VATT=parent: fault rc 2" };
    for (int i = 0; i < 6; ++i) {
        const pid_t pid = fork();
        if (pid == 0) _exit(alias_case(i));
        int st = 0; waitpid(pid, &st, 0);
        ck(WIFEXITED(st) && WEXITSTATUS(st) == 0, T[i]);
    }
    // Part C
    const std::string rn = slurp(src + "/cuda/ink_runner.cuh"), sk = slurp(src + "/cuda/ink_skva.cuh");
    const size_t pa = rn.find("k_ink_flash_gqa_splitk_sh8<<<"), ph = rn.find("ink_skva::launch("), pr = rn.find("ink_trace::r1v() || strata_fv_on()");
    ck(pa != std::string::npos && ph != std::string::npos && pr != std::string::npos && pa < ph && ph < pr, "hook order in ink_runner.cuh: attsh < SKVA < r1v");
    ck(count(rn, "ink_skva::launch(") == 1, "one call of ink_skva::launch in ink_runner.cuh");
    ck(rn.find("if (ink_trace::skva_mode() > 0 && mode == 2 && !is_swa && M >= 2 && attn_slots == nullptr &&") != std::string::npos, "hook condition: skva_mode() > 0 first, then mode 2, !is_swa, M >= 2, attn_slots == nullptr");
    ck(rn.find("if (ink_trace::skva_mode() > 0) ink_skva::init_check();") != std::string::npos && count(rn, "ink_skva::init_check()") == 1, "init_check gated by skva_mode() > 0");
    {   // Neon BLOCK (turn 2): the unbraced "} else" of ink/pfdet must still bind to the parent prefill block; init_check sits after that block, before the ls_active block
        const std::string ep = "} else   // ink/pfdet: off = the parent path below, byte for byte\n";
        const size_t pe = rn.find(ep);
        size_t nx = pe == std::string::npos ? pe : pe + ep.size();
        while (nx != std::string::npos && rn.compare(nx, 8, "        ") == 0 && rn.compare(nx + 8, 2, "//") == 0) nx = rn.find('\n', nx) + 1;   // skip comment lines
        ck(pe != std::string::npos && rn.compare(nx, std::strlen("        if (m.sm_cc >= 60 && max_"), "        if (m.sm_cc >= 60 && max_") == 0, "the line after the ink/pfdet else is the parent prefill block (the else binding is intact)");
        const size_t pf = rn.find("ensure_pf_attn(kInkPfKvTile);", pe), pi = rn.find("ink_skva::init_check();", pe), pl = rn.find("        if (m.ls_active) {", pe);
        ck(pf != std::string::npos && pi != std::string::npos && pl != std::string::npos && pf < pi && pi < pl, "init_check sits after the prefill block and before the ls_active block (runs in both pfdet branches)");
    }
    ck(sk.find("kv.kv_fmt != 0 && kv.kv_fmt != 2") != std::string::npos && sk.find("\"kv_fmt_3\"") != std::string::npos && sk.find("\"kv_fmt_1\"") != std::string::npos, "launch refuses kv_fmt 1 and 3");
    ck(sk.find("InkKvVisitDesc kvs[4]") != std::string::npos && sk.find("ci < 8 && same") != std::string::npos, "self-check: 4 KV forms, 8 cases");
    std::printf("h7_skva_test: %s (%d bad)\n", bad ? "FAILED" : "PASS", bad);
    return bad ? 1 : 0;
}
