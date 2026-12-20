// h7_ds_aot_publish_test.cpp - H7-4 (FIXC U6 G-1): a DS4_ name read by RAW getenv sees the baked (build) value after ds4_one_hub::apply.
// Built twice: with -DSTRATA_ONE_AOT=1 and -I h7aot (the synthetic build rows), and without (nothing is published).
//  AOT:  ONE "1", ZERO "0", ROW "lookup" are in the OS environment; the environment value of ENV stays; an empty row is not published.
//  no AOT: none of them is published (the parent bytes).
// ASD-STE100.
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "dsv41/ds4_one_hub.hpp"

static const char* kNames[] = {"DS4_H7TEST_ONE", "DS4_H7TEST_ZERO", "DS4_H7TEST_ENV", "DS4_H7TEST_EMPTY", "STRATA_ONE_H7TEST_ROW"};

int main(int argc, char** argv) {
    int fail = 0;
    auto ck = [&](bool ok, const char* m) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", m); if (!ok) ++fail; };
    for (int env_set = 0; env_set < 2; ++env_set) {
        const pid_t pid = fork();
        if (pid == 0) {
            for (const char* n : kNames) unsetenv(n);
            if (argc >= 3) {   // INT-17 merge (H7-4 + U-ADAPT-DS4): ds4_one_hub::apply loads pair.* rows via ds4_one_rows::load
                setenv("STRATA_ONE_PROFILE", argv[1], 1);
                setenv("STRATA_ONE_PAIR", argv[2], 1);
            } else {
                unsetenv("STRATA_ONE_PROFILE");
            }
            if (env_set) setenv("DS4_H7TEST_ENV", "user", 1);
            int bad = 0;
            const bool before = std::getenv("DS4_H7TEST_ONE") == nullptr;   // raw read before the hub: not there
            if (!before) bad |= 1;
            if (!ds4_one_hub::apply("", 0, 1)) bad |= 2;
            const char* one = std::getenv("DS4_H7TEST_ONE"); const char* zero = std::getenv("DS4_H7TEST_ZERO");
            const char* row = std::getenv("STRATA_ONE_H7TEST_ROW"); const char* env = std::getenv("DS4_H7TEST_ENV"); const char* empty = std::getenv("DS4_H7TEST_EMPTY");
#if defined(STRATA_ONE_AOT)
            if (one == nullptr || std::strcmp(one, "1") != 0) bad |= 4;
            if (zero == nullptr || std::strcmp(zero, "0") != 0) bad |= 8;
            if (row == nullptr || std::strcmp(row, "lookup") != 0) bad |= 16;
            if (env == nullptr || std::strcmp(env, env_set ? "user" : "baked") != 0) bad |= 32;
            if (empty != nullptr) bad |= 64;
#else
            if (one != nullptr || zero != nullptr || row != nullptr || empty != nullptr) bad |= 128;
            if (env_set ? (env == nullptr || std::strcmp(env, "user") != 0) : env != nullptr) bad |= 256;
#endif
            _exit(bad != 0 ? 1 : 0);
        }
        int st = 0; waitpid(pid, &st, 0);
        const int rc = WIFEXITED(st) ? WEXITSTATUS(st) : 99;
        std::printf("case env_set=%d rc=%d\n", env_set, rc);
        ck(rc == 0, env_set ? "env value wins over the baked row" : "baked rows reach raw getenv");
    }
    std::printf(fail == 0 ? "PASS\n" : "FAILED\n");
    return fail;
}
