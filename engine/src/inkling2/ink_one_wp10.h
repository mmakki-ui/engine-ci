// engine/src/inkling2/ink_one_wp10.h - one/wp10: the Inkling2 adapter of core/one_trace.hpp. Hub call: ink_one_wp10::apply().
// Switch reads go through strata_one_env of core/one_core.hpp (no CORE5 need, no env write). Off = true at once, zero work.
#pragma once

#include "../one/core/one_core.hpp"
#include "../one/core/one_trace.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ink_one_wp10 {

inline bool read_switch(const char* canonical, const char* alias, const char*& out) {
    const char* a = strata_one_env(canonical);
    const char* b = strata_one_env(alias);
    if (a != nullptr && b != nullptr && std::strcmp(a, b) != 0) {
        std::fprintf(stderr, "[one-fault] switch conflict: %s=%s vs %s=%s\n", canonical, a, alias, b);
        return false;
    }
    out = (a != nullptr) ? a : b;
    return true;
}

inline void at_exit_flush() { strata_ot_flush_exit(); }

inline bool apply() {
    const char* path = nullptr;
    const char* lvl = nullptr;
    const char* ring = nullptr;
    const char* seed = nullptr;
    if (!read_switch("STRATA_ONE_TRACE", "INK_ONE_TRACE", path)) return false;
    if (!read_switch("STRATA_ONE_TRACE_LEVEL", "INK_ONE_TRACE_LEVEL", lvl)) return false;
    if (!read_switch("STRATA_ONE_TRACE_RING", "INK_ONE_TRACE_RING", ring)) return false;
    if (!read_switch("STRATA_ONE_TRACE_SEED", "INK_ONE_TRACE_SEED", seed)) return false;
    if (strata_ot_init_state(strata_ot_global(), path, lvl, ring, seed, stderr) != 0) return false;
    if (strata_ot_on()) std::atexit(at_exit_flush);
    return true;
}

}  // namespace ink_one_wp10
