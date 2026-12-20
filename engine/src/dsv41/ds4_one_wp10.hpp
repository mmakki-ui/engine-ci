// src/dsv41/ds4_one_wp10.hpp - one/wp10: the DeepSeek adapter of core/one_trace.hpp. Hub call: ds4_one_wp10::apply().
// Switch reads go through strata_one_env of core/one_core.hpp (no CORE5 need, no env write). Off = true at once, zero work.
#pragma once

#include "../one/core/one_core.hpp"
#include "../one/core/one_trace.hpp"

#include <cstdio>
#include <cstdlib>

namespace ds4_one_wp10 {

inline void at_exit_flush() { strata_ot_flush_exit(); }

inline bool apply() {
    const char* path = strata_one_env("STRATA_ONE_TRACE");
    const char* lvl = strata_one_env("STRATA_ONE_TRACE_LEVEL");
    const char* ring = strata_one_env("STRATA_ONE_TRACE_RING");
    const char* seed = strata_one_env("STRATA_ONE_TRACE_SEED");
    if (strata_ot_init_state(strata_ot_global(), path, lvl, ring, seed, stderr) != 0) return false;
    if (strata_ot_on()) std::atexit(at_exit_flush);
    return true;
}

}  // namespace ds4_one_wp10
