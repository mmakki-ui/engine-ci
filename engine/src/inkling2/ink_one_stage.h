// ink_one_stage.h - WP4b: the Inkling2 adapter of the one stage engine (consolidation, 29 Nov 2026). ASD-STE100.
// Thin adapter: the lever is in core/one_dev_stage.cuh and core/one_stage_plan.hpp; only the model facts (sizes, tables) stay in ink_hybrid.cuh.
// T1STAGE card buffers: OneCardStage (always; same cudaMalloc calls in the same order as the parent). The E2 arena: one_huge_alloc through
// OneDevStage when STRATA_ONE_HUGE is set (arena_on); unset = the parent lines of e2_alloc_arena.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

#include "ink_one_huge.h"
#include "../one/core/one_dev_stage.cuh"

namespace ink_one_stage {

inline bool arena_on() { return ink_one_huge::mode() >= 0; }

// U-B3a-2 (R10): the mode of the arena call. STRATA_ONE_HUGE set: that mode. Unset (parent): allow4k when the caller allows pinned 4 KB pages, else strict.
inline int arena_mode(bool pin4k_ok) {
    const int m = ink_one_huge::mode();
    return m >= 0 ? m : (pin4k_ok ? ONE_HUGE_ALLOW4K : ONE_HUGE_STRICT);
}

// The pinned arena from the core. rb: bytes (a multiple of 2 MB). Returns true with base and dev set and kind 2 (hugetlbfs) or 3
// (transparent pages or pinned 4 KB: AnonHugePages > 0 or PIN4K). SHRINK is a refusal: the planner fixes the arena size.
inline bool arena_alloc(OneDevStage& s, size_t rb, uint8_t*& base, uint8_t*& dev, int& kind, size_t& need_blocks, size_t& got_blocks, std::string& why, int m) {
    if (s.alloc("ink.e2arena", rb, m, true) != 0) {
        why = (ink_one_huge::mode() >= 0 ? std::string("STRATA_ONE_HUGE=") : std::string("the arena, mode ")) + one_huge_mode_name(m) + ": " + s.res.why;
        return false;
    }
    need_blocks = s.res.blocks_need;
    got_blocks = s.res.blocks_got;
    if (s.res.kind == ONE_HUGE_SHRUNK) {
        s.res.kind = ONE_HUGE_FAULT;
        std::snprintf(s.res.why, sizeof s.res.why, "the arena size comes from the planner: a cut size is a fault");
        one_huge_record(&s.res, "ink.e2arena", m);
        why = std::string("STRATA_ONE_HUGE=shrink: ") + s.res.why;
        s.release();
        return false;
    }
    base = static_cast<uint8_t*>(s.res.p);
    dev = static_cast<uint8_t*>(s.dev);
#if defined(__linux__)
    kind = (s.res.kind == ONE_HUGE_FULL && one_huge_anon_huge_kb(reinterpret_cast<size_t>(base), reinterpret_cast<size_t>(base) + s.res.got) == 0) ? 2 : 3;
#else
    kind = 3;
#endif
    return true;
}

}  // namespace ink_one_stage
