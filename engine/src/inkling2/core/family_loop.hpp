// core/family_loop.hpp - ink/one-es1 (ONE ENGINE, ONE-ENGINE-DESIGN-v3.md section 3(a)): the loop family's E2 fit rule.
// The family owns its validator (design 3(a), review 5.1). The loop rule itself (a prelude or a coda outside the core, even expert
// count) is ink_e2_plan::layout_ok; this file adds the fit to the compiled capacity of the engine build. The capacities are
// parameters (the caller passes its array sizes): no model constant here (rule 7). The loop family's keys in a manifest or a GGUF
// header: loop.start, loop.end, loop.count (core_start, core_end, num_passes).
#pragma once
#include <cstdlib>
#include <cstring>

namespace ink_core {

// ---- ink/one-lf1 (design 3(a) FAMILY PROFILES): the loop family's defaults, used only when a file lacks the key (resolution
// order: user override > the file > the family default). One profile a family; a new loop model of this family = data only.
struct LoopFamilyProfile {
    const char* family;
    int num_passes, core_start, core_end, gate_rank;   // loop.count, loop.start, loop.end, loop.gate_rank
};
inline constexpr LoopFamilyProfile kLoopFamilyInkling2{"inkling2-loop", 3, 6, 18, 64};
// INK_FAMILY=1: the loader names each loop key that fell back to the profile, and takes the drafter taps from the drafter file.
inline bool family_on() {
    static const bool v = [] { const char* s = std::getenv("INK_FAMILY"); return s != nullptr && std::strcmp(s, "1") == 0; }();
    return v;
}

struct LoopShape {
    int n_phys = 0;      // physical layers
    int core_start = 0;  // loop.start
    int core_end = 0;    // loop.end (one past)
    int n_experts = 0;   // routed experts a layer
};

// true: the E2 layout fits this build. n_dir = directory entries; cap_layers = the layer arrays of the build; cap_experts = the
// expert count the build's router and grids are compiled for (an exact fit: the router grid is that size).
inline bool loop_e2_fits(const LoopShape& s, int n_dir, int cap_layers, int cap_experts) {
    return s.n_phys <= cap_layers && s.n_experts == cap_experts && n_dir == s.n_phys * s.n_experts;
}

}  // namespace ink_core
