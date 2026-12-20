// ink_one_huge.h - WP4: the Inkling2 adapter of the huge-page rule (consolidation, 29 Nov 2026). ASD-STE100.
// STRATA_ONE_HUGE unset = the parent path (mode -1; ink_hybrid.cuh behaves as before). strict / shrink / allow4k = the state rule of one_huge.hpp.
// The hub (ink_one_hub.h) calls apply() after core1 and core3. The arena (ink_hybrid.cuh) calls allow4k() and fault(); ink_runner.cuh calls strict_exit().
#pragma once

#include <cstdio>
#include <cstdlib>

#include "../one/core/one_huge.hpp"
#include "../one/core/one_core.hpp"   // strata_one_env: the one reader (U9e)

namespace ink_one_huge {

inline int mode() {
    static const int m = one_huge_mode_parse(strata_one_env("STRATA_ONE_HUGE"));
    return m;
}
inline bool allow4k() { return mode() == ONE_HUGE_ALLOW4K; }

// false = refuse (exit 2): STRATA_ONE_HUGE holds a value that is not strict, shrink or allow4k. Unset = true at once.
inline bool apply() {
    if (mode() == -2) {
        std::fprintf(stderr, "[one-fault] STRATA_ONE_HUGE=%s: the values are strict, shrink and allow4k\n", strata_one_env("STRATA_ONE_HUGE"));
        return false;
    }
    return true;
}

// The arena test after the count (ink_hybrid.cuh:1090). Returns true when the arena must FAIL. Unset: !parent_ok, as before.
inline bool fault(bool parent_ok, size_t need, size_t got, bool reg, const char* via) {
    return one_huge_parent_fault(mode(), parent_ok ? 1 : 0, need, got, reg ? 1 : 0, "ink.e2arena", via) != 0;
}

// STRICT = exit path, no silent degrade (ink_runner.cuh calls this before its e2_release). Not strict, or no pin asked: returns at once.
inline void strict_exit(bool pin, const char* why) {
    if (pin) one_huge_strict_exit(mode(), "ink.e2arena", why);
}

}  // namespace ink_one_huge
