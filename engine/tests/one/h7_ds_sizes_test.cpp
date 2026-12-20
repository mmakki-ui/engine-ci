// h7_ds_sizes_test.cpp - H7-4 (FIXC U6 G-3): the generated DeepSeek size guard (ds4_sizes.gen.h, section DS4_SIZES_GUARD, made by
// one_gen.py sizes from ds.layout.json and ds.model-facts.txt) has the same rows as the hand guard kSizesGuard (ds4_one.hpp). Key, kind, value, count.
// The folder of the generated file is in the include path (run_host_tests.sh makes it). ASD-STE100.
#include <cstdio>
#include <cstring>
#include "dsv41/ds4_one.hpp"

#define DS4_SIZES_GUARD
#include "ds4_sizes.gen.h"
#undef DS4_SIZES_GUARD

int main() {
    int fail = 0;
    auto ck = [&](bool ok, const char* m) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", m); if (!ok) ++fail; };
    ck(DS4_SIZES_GUARD_COUNT == ds4_one::kSizesGuardCount, "row count equal");
    const int n = DS4_SIZES_GUARD_COUNT < ds4_one::kSizesGuardCount ? DS4_SIZES_GUARD_COUNT : ds4_one::kSizesGuardCount;
    for (int i = 0; i < n; ++i) {
        const strata_one_size& g = kDsSizesGuard[i];
        const strata_one_size& h = ds4_one::kSizesGuard[i];
        std::printf("row %d: generated %s %d %g | hand %s %d %g\n", i, g.key, g.kind, g.compiled, h.key, h.kind, h.compiled);
        ck(std::strcmp(g.key, h.key) == 0, "key equal");
        ck(g.kind == h.kind, "kind equal");
        ck(g.compiled == h.compiled, "compiled value equal");
    }
    std::printf(fail == 0 ? "PASS\n" : "FAILED\n");
    return fail;
}
