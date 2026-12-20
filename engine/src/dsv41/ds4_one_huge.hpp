// ds4_one_huge.hpp - WP4: the DeepSeek adapter of the huge-page rule, switch part (consolidation, 29 Nov 2026). ASD-STE100.
// No CUDA include: the hub (ds4_one_hub.hpp, ds4_main.cpp) includes this file. The stage engine is in ds4_one_huge_stage.hpp.
// STRATA_ONE_HUGE unset = the parent path: on() is false and apply() returns true at once.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../one/core/one_huge.hpp"
#include "../one/core/one_core.hpp"   // strata_one_env: the one reader (U9e)

namespace ds4_one_huge {

inline int mode() {
    static const int m = one_huge_mode_parse(strata_one_env("STRATA_ONE_HUGE"));
    return m;
}
inline bool on() { return mode() >= 0; }
inline bool apply() {
    if (mode() == -2) {
        std::fprintf(stderr, "[one-fault] STRATA_ONE_HUGE=%s: the values are strict, shrink and allow4k\n", strata_one_env("STRATA_ONE_HUGE"));
        return false;
    }
    return true;
}
}  // namespace ds4_one_huge
