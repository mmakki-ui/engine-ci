// Strata. one/core/one_store_cap.hpp - FOLD-REST E3 (29 Nov 2026): the switch of the core store and the RAM tier cap of an engine. ASD-STE100.
// STRATA_ONE_STORE=<gb>: the RAM tier of the experts holds at most <gb> GB (the cap rule one_store_cap_gb of one_place.hpp gives the real size);
// the experts past the RAM tier go to the SSD tier of the engine. Unset, empty or 0: the parent value (R1F: not a finite number >= 0 = [one-fault], exit 2), byte for byte (the helper returns `parent`).
// DeepSeek: not read (its store size is DS4_STORE_GB / --ssd-cache; alias row). Inkling2: ink_runner.cuh, the two RAM caps of the expert loader.
#pragma once

#include <cstddef>
#include <cmath>
#include <cstdlib>

#include "one_place.hpp"   // one_store_cap_gb (the cap rule), strata_one_env (the environment, then the profile overlay)
#include "one_env.hpp"   // R1F: strata::one::env::bad

namespace strata::one {

inline double one_store_env_gb() {
    const char* v = strata_one_env("STRATA_ONE_STORE");
    if (v == nullptr || *v == 0) return 0.0;
    // R1F: a bad value (not a finite number >= 0; the rule of ink_one_store_on) = one [one-fault] line, exit 2
    char* end = nullptr;
    const double gb = std::strtod(v, &end);
    if (end == v || *end != 0 || !std::isfinite(gb) || !(gb >= 0.0)) ::strata::one::env::bad("STRATA_ONE_STORE", v, "a finite number of GB (>= 0)");
    return gb > 0.0 ? gb : 0.0;
}

/// parent: the cap of the engine (bytes). ssd_forced: the engine is in SSD-only mode (its own rule stands). avail_gb: free RAM in GB (< 0: unknown).
/// U-ADAPT-CORE: no constant. The RAM that the owner keeps for the system is the row owner.min_avail_ram_gb (the same row that gives STRATA_ONE_STORE_GB,
/// one_params.hpp), and the least store that is worth a tier is the row pair.store.min_gb (the box carries 4, the value of 495c642c:ds4_model.cu:7612 and :7635). The floor of the cap is 0 (the cap is the switch value).
/// A row that is not there reads 0.
inline size_t one_store_ram_cap(size_t parent, bool ssd_forced, double avail_gb) {
    const double gb = one_store_env_gb();
    if (gb <= 0.0 || ssd_forced) return parent;
    const double cap = avail_gb < 0.0 ? gb : one_store_cap_gb(avail_gb, gb, 0.0, one_row("owner.min_avail_ram_gb"), one_row("pair.store.min_gb"), 0.0);   // (RAM unknown: the switch value)
    const double b = cap * 1073741824.0;
    const size_t bs = b <= 0.0 ? 0u : (size_t) b;
    return bs < parent ? bs : parent;
}

}  // namespace strata::one
