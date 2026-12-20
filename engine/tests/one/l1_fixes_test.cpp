// l1_fixes_test.cpp - L1 host test for:
//   (1) STRATA_ONE_TOKEN_COMMIT in core/verify.cpp:555-569 (compiled without and with STRATA_USE_HIP; whole numbers, "" = unset, bad value exits 2)
//   (2) INK_ONE_PROFILE bridge in inkling2/ink_one_wp2.h:18-23
//   (3) INK_D2PF_SEED under INK_TEST_BUILD in inkling2/ink_e2.h:141-145 (compiled without and with INK_TEST_BUILD)
// ASD-STE100.
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "one_env.hpp"
#include "inkling2/ink_trace.h"
#if !defined(STRATA_USE_HIP)
#include "inkling2/ink_one_wp2.h"
#endif

bool one_token_self_commit();
#include "verify_tok_body.inc"

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

struct ChildRes {
    int exit_code;
    std::string err;
};

template <class Fn>
static ChildRes run_child(Fn fn) {
    std::fflush(stdout);
    std::fflush(stderr);
    int pfd[2] = {-1, -1};
    if (::pipe(pfd) != 0) return {-1, ""};
    const pid_t pid = ::fork();
    if (pid == 0) {
        ::close(pfd[0]);
        if (::dup2(pfd[1], STDERR_FILENO) < 0) ::_Exit(98);
        ::close(pfd[1]);
        const int rc = fn();
        std::fflush(stderr);
        ::_Exit(rc);
    }
    ::close(pfd[1]);
    std::string err;
    char buf[256];
    ssize_t n = 0;
    while ((n = ::read(pfd[0], buf, sizeof buf)) > 0) err.append(buf, (size_t) n);
    ::close(pfd[0]);
    int st = 0;
    ::waitpid(pid, &st, 0);
    return {WIFEXITED(st) ? WEXITSTATUS(st) : -1, err};
}

static void clear_ov() {
    strata_one_ov_t* o = strata_one_ov();
    for (int i = 0; i < o->n; ++i) { std::free(o->a[i].k); std::free(o->a[i].v); }
    o->n = 0;
}
static void clear_tok_env() {
    unsetenv("STRATA_ONE_TOKEN_COMMIT");
    clear_ov();
}

static void test_token_commit() {
#if defined(STRATA_USE_HIP)
    // HIP: opt-in (unset = false, "" = unset = false)
    CHECK(run_child([] { clear_tok_env(); return one_token_self_commit() ? 1 : 0; }).exit_code == 0);
    CHECK(run_child([] { clear_tok_env(); setenv("STRATA_ONE_TOKEN_COMMIT", "", 1); return one_token_self_commit() ? 1 : 0; }).exit_code == 0);
    CHECK(run_child([] { clear_tok_env(); setenv("STRATA_ONE_TOKEN_COMMIT", "0", 1); return one_token_self_commit() ? 1 : 0; }).exit_code == 0);
    CHECK(run_child([] { clear_tok_env(); setenv("STRATA_ONE_TOKEN_COMMIT", "1", 1); return one_token_self_commit() ? 1 : 0; }).exit_code == 1);
    CHECK(run_child([] { clear_tok_env(); setenv("STRATA_ONE_TOKEN_COMMIT", "2", 1); return one_token_self_commit() ? 1 : 0; }).exit_code == 1);
#else
    // Non-HIP (CUDA): default on (unset = true; "" = unset = true; 0 = false; any non-zero whole number = true)
    CHECK(run_child([] { clear_tok_env(); return one_token_self_commit() ? 1 : 0; }).exit_code == 1);
    CHECK(run_child([] { clear_tok_env(); setenv("STRATA_ONE_TOKEN_COMMIT", "", 1); return one_token_self_commit() ? 1 : 0; }).exit_code == 1);
    CHECK(run_child([] { clear_tok_env(); setenv("STRATA_ONE_TOKEN_COMMIT", "0", 1); return one_token_self_commit() ? 1 : 0; }).exit_code == 0);
    CHECK(run_child([] { clear_tok_env(); setenv("STRATA_ONE_TOKEN_COMMIT", "1", 1); return one_token_self_commit() ? 1 : 0; }).exit_code == 1);
    CHECK(run_child([] { clear_tok_env(); setenv("STRATA_ONE_TOKEN_COMMIT", "2", 1); return one_token_self_commit() ? 1 : 0; }).exit_code == 1);
    CHECK(run_child([] { clear_tok_env(); setenv("STRATA_ONE_TOKEN_COMMIT", "-1", 1); return one_token_self_commit() ? 1 : 0; }).exit_code == 1);
    CHECK(run_child([] { clear_tok_env(); strata_one_setenv("STRATA_ONE_TOKEN_COMMIT", "0"); return one_token_self_commit() ? 1 : 0; }).exit_code == 0);
#endif
    // Bad values exit 2 with a [one-fault] line in both builds
    const ChildRes bad_abc = run_child([] { clear_tok_env(); setenv("STRATA_ONE_TOKEN_COMMIT", "abc", 1); (void) one_token_self_commit(); return 0; });
    CHECK(bad_abc.exit_code == 2 && bad_abc.err.find("[one-fault]") != std::string::npos);
    const ChildRes bad_1x = run_child([] { clear_tok_env(); setenv("STRATA_ONE_TOKEN_COMMIT", "1x", 1); (void) one_token_self_commit(); return 0; });
    CHECK(bad_1x.exit_code == 2 && bad_1x.err.find("[one-fault]") != std::string::npos);
    const ChildRes bad_ovf = run_child([] { clear_tok_env(); setenv("STRATA_ONE_TOKEN_COMMIT", "9999999999999", 1); (void) one_token_self_commit(); return 0; });
    CHECK(bad_ovf.exit_code == 2 && bad_ovf.err.find("[one-fault]") != std::string::npos);
}

static void test_d2pf_seed() {
#if defined(INK_TEST_BUILD)
    // Test build: reads INK_D2PF_SEED (0..3) only when d2pf_on() (INK_E2=1 and INK_D2PF=1)
    CHECK(run_child([] {
        setenv("INK_E2", "1", 1); setenv("INK_D2PF", "1", 1); unsetenv("INK_D2PF_SEED");
        return ink_trace::d2pf_seed();
    }).exit_code == 0);
    CHECK(run_child([] {
        setenv("INK_E2", "1", 1); setenv("INK_D2PF", "0", 1); setenv("INK_D2PF_SEED", "2", 1);
        return ink_trace::d2pf_seed();
    }).exit_code == 0);
    CHECK(run_child([] {
        setenv("INK_E2", "1", 1); setenv("INK_D2PF", "1", 1); setenv("INK_D2PF_SEED", "2", 1);
        return ink_trace::d2pf_seed();
    }).exit_code == 2);
#else
    // Product build: never reads INK_D2PF_SEED, returns constant 0 even when INK_E2=1, INK_D2PF=1, INK_D2PF_SEED=2
    CHECK(run_child([] {
        setenv("INK_E2", "1", 1); setenv("INK_D2PF", "1", 1); setenv("INK_D2PF_SEED", "2", 1);
        return (ink_trace::d2pf_on() && ink_trace::d2pf_seed() == 0) ? 0 : 1;
    }).exit_code == 0);
#endif
}

#if !defined(STRATA_USE_HIP)
static void wr_file(const std::string& p, const char* t) {
    FILE* f = std::fopen(p.c_str(), "wb");
    if (f != nullptr) { std::fputs(t, f); std::fclose(f); }
}

static void test_ink_profile_bridge(const std::string& base) {
    const std::string dir = base + "/wp2_prof";
    ::mkdir(base.c_str(), 0755);
    ::mkdir(dir.c_str(), 0755);
    const std::string prof = dir + "/one-profile.txt";
    const std::string alias = dir + "/one-alias.txt";
    wr_file(prof, "FORM|one-profile-1\n");
    wr_file(alias, "FORM|one-alias-1\nALIAS|STRATA_ONE_PROFILE|INK_ONE_PROFILE|*|ink\n");

    // 1. All unset -> apply() true, STRATA_ONE_PROFILE stays unset
    CHECK(run_child([] {
        unsetenv("STRATA_ONE_ALIAS"); unsetenv("STRATA_ONE_PROFILE"); unsetenv("INK_ONE_PROFILE");
        clear_ov();
        if (!ink_one_wp2::apply()) return 1;
        return strata_one_env_read("STRATA_ONE_PROFILE") == nullptr ? 0 : 2;
    }).exit_code == 0);

    // 2. Empty INK_ONE_PROFILE="" -> treated as unset
    CHECK(run_child([] {
        unsetenv("STRATA_ONE_ALIAS"); unsetenv("STRATA_ONE_PROFILE"); setenv("INK_ONE_PROFILE", "", 1);
        clear_ov();
        if (!ink_one_wp2::apply()) return 1;
        return strata_one_env_read("STRATA_ONE_PROFILE") == nullptr ? 0 : 2;
    }).exit_code == 0);

    // 3. Only INK_ONE_PROFILE set -> bridged to STRATA_ONE_PROFILE, resolves dir/one-alias.txt with no conflict
    CHECK(run_child([&] {
        unsetenv("STRATA_ONE_ALIAS"); unsetenv("STRATA_ONE_PROFILE"); setenv("INK_ONE_PROFILE", prof.c_str(), 1);
        clear_ov();
        if (!ink_one_wp2::apply()) return 1;
        const char* got = strata_one_env_read("STRATA_ONE_PROFILE");
        char ap[1024] = {0};
        if (got == nullptr || std::strcmp(got, prof.c_str()) != 0) return 3;
        if (!strata_one_alias_path(ap, sizeof ap) || std::strcmp(ap, alias.c_str()) != 0) return 4;
        return 0;
    }).exit_code == 0);

    // 4. Conflicting STRATA_ONE_PROFILE and INK_ONE_PROFILE -> bridge does not overwrite, alias detects conflict (apply returns false)
    const ChildRes conf = run_child([&] {
        unsetenv("STRATA_ONE_ALIAS");
        setenv("STRATA_ONE_PROFILE", prof.c_str(), 1);
        setenv("INK_ONE_PROFILE", (dir + "/other.txt").c_str(), 1);
        clear_ov();
        return ink_one_wp2::apply() ? 0 : 2;
    });
    CHECK(conf.exit_code == 2 && conf.err.find("[one-fault]") != std::string::npos);

    // 5. STRATA_ONE_ALIAS set + INK_ONE_PROFILE set (STRATA_ONE_PROFILE unset) -> bridge skipped, alias reverse-maps INK_ONE_PROFILE cleanly
    CHECK(run_child([&] {
        setenv("STRATA_ONE_ALIAS", alias.c_str(), 1);
        unsetenv("STRATA_ONE_PROFILE");
        setenv("INK_ONE_PROFILE", prof.c_str(), 1);
        clear_ov();
        if (!ink_one_wp2::apply()) return 1;
        const char* got = strata_one_env_read("STRATA_ONE_PROFILE");
        return (got != nullptr && std::strcmp(got, prof.c_str()) == 0) ? 0 : 3;
    }).exit_code == 0);
}
#endif

int main(int argc, char** argv) {
    if (argc < 2) return 64;
    test_token_commit();
    test_d2pf_seed();
#if !defined(STRATA_USE_HIP)
    test_ink_profile_bridge(argv[1]);
#else
    (void) argv;
#endif
    std::printf(fails ? "FAILED %d\n" : "l1_fixes_test OK\n", fails);
    return fails ? 1 : 0;
}
