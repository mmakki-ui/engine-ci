// ds4_stream_retired.hpp - the DeepSeek decode PCIe stream lane is removed (Mo, 14 Dec 2026). ASD-STE100. Host header, C++17.
// The code before the removal is at the tag ds-stream-lane-14dec. A set switch of that lane is ignored: report() writes one line for each.
// The route forms "stream" and "hold" stay in the core for Inkling2. DeepSeek has no route site now.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../one/core/one_core.hpp"   // strata_one_env: the environment, then the profile overlay

namespace ds4_stream_retired {

inline int report(FILE* log) {   // one line for each set switch; returns the number of lines
    // the old DeepSeek names: the environment only, as the lane read them
    static const char* const kOld[] = {"DS4_STREAM",          "STRATA_DS4_STREAM",   "DS4_STREAM_FORCE", "DS4_STREAM_THREADS",     "DS4_STREAM_DIRECT",
                                       "DS4_STREAM_WIN",      "DS4_STREAM_ZC",       "DS4_STREAM_SLOTS", "DS4_STREAM_TOKEN_AB",    "DS4_LAND",
                                       "DS4_LANE_CAL",        "DS4_LANE_CHECK",      "STRATA_DS4_PIN_BY_NEED", "STRATA_DS4_PIN_GB"};
    // the one names: the environment, then the profile overlay
    static const char* const kOne[] = {"STRATA_ONE_STREAM", "STRATA_ONE_STREAM_SLOTS", "STRATA_ONE_ROUTE_STAGE_MAX", "STRATA_ONE_ROUTE",
                                       "STRATA_ONE_PIN_BY_NEED"};
    int n = 0;
    const auto line = [&](const char* k, const char* v) {
        std::fprintf(log, "ds4: %s=%s is ignored: the DeepSeek decode stream lane is removed (the CPU lane computes each expert that VRAM does not hold)\n", k, v);
        ++n;
    };
    for (const char* k : kOld) {
        const char* v = std::getenv(k);
        if (v != nullptr && *v != '\0') line(k, v);
    }
    for (const char* k : kOne) {
        const char* v = strata_one_env(k);
        if (v == nullptr || *v == '\0') continue;
        if (std::strcmp(k, "STRATA_ONE_ROUTE") == 0 && (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0)) continue;   // off = the default
        line(k, v);
    }
    return n;
}

}  // namespace ds4_stream_retired
