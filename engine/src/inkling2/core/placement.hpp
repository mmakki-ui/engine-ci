// core/placement.hpp - ink/one-es3 (ONE ENGINE, ONE-ENGINE-DESIGN-v3.md section 3(d)): the placement planner, first named step.
// The tiered start of E2: when the experts do not all fit the card at load, the coldest slabs of the cold order start off the card
// (tier 1: the GPU reads their pinned arena copy), as if E2 had demoted them. A named step of the degrade path (design 3(d)).
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ink_core {

// INK_E2_TIERED=1: the tiered start (read once; "1" only).
inline bool e2_tiered_on() {
    static const bool v = [] { const char* s = std::getenv("INK_E2_TIERED"); return s != nullptr && std::strcmp(s, "1") == 0; }();
    return v;
}

// The number k of leading slabs (the coldest first, in the order of slab_bytes) that start off the card so that the hot block and
// the other slabs fit the budget: the smallest k with hot + sum(slab_bytes[k..]) <= budget. -1: no k fits (the hot block alone is
// over the budget). 0: all fit (the all-card load).
inline int tiered_start_slabs(const std::vector<int64_t>& slab_bytes, int64_t hot_bytes, int64_t budget) {
    int64_t on_card = hot_bytes;
    for (const int64_t b : slab_bytes) on_card += b;
    const int n = static_cast<int>(slab_bytes.size());
    for (int k = 0; k <= n; ++k) {
        if (on_card <= budget) return k;
        if (k < n) on_card -= slab_bytes[static_cast<size_t>(k)];
    }
    return -1;
}

}  // namespace ink_core
