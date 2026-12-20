// ink_one_wp2.h - WP2 adapter of the Inkling2 tree: the alias table, the run state, the strict rule (29 Nov 2026). ASD-STE100.
// The hub (ink_one_hub.h) calls apply() FIRST, before ink_one::apply, so a profile row sees the old names that the alias set.
// STRATA_ONE_ALIAS and STRATA_ONE_PROFILE unset: apply() returns true at once (the parent path).
// The reporters are for the owners of the call sites (WP4: the pinned arena; WP9: the drafter). finish() runs the strict rule.
#pragma once

#include <cstdio>
#include <cstdlib>

#include "../one/core/one_core.hpp"
#include "../one/core/one_state.hpp"
#include "../one/core/one_alias.hpp"

namespace ink_one_wp2 {

inline bool apply() {
    char path[1024];
    {   // L1: the old name of the profile (the form of the job build) gives the folder of the alias file. The core reads no old name: the adapter bridges it
        // as STRATA_ONE_PROFILE (the alias row of INK_ONE_PROFILE then sees the same value on both names: no conflict). Both new names unset only.
        const char* old_prof = std::getenv("INK_ONE_PROFILE");
        if (strata_one_env_read("STRATA_ONE_ALIAS") == nullptr && strata_one_env_read("STRATA_ONE_PROFILE") == nullptr && old_prof != nullptr && *old_prof != '\0')
            strata_one_setenv("STRATA_ONE_PROFILE", old_prof);
    }
    if (!strata_one_alias_path_run(path, sizeof path)) return true;   // U8c: the file next to the program is the default (the core no longer reads the old names)
    return strata_one_alias_apply(path, "ink", stderr) == 0;
}

// The pinned arena after the load. wanted: the resolved set has pin on. kind: e2_arena_kind (0 none, 1 pageable, 2 hugetlbfs, 3 THP).
inline void report_pin(bool wanted, int kind, long long got, long long need, const char* why) {
    if (wanted) strata_one_state_want("pin", "arena_kind", "2,3");
    strata_one_state_group_via("pin");   // U-B3a-2 (B0-09): a group with a want says via=one
    strata_one_state_num("pin", "arena_kind", kind);
    strata_one_state_num("pin", "blocks_got", got);
    strata_one_state_num("pin", "blocks_need", need);
    if (why != nullptr) strata_one_state_str("pin", "why", why);
}
// After a free by design (the end of the run): kind 0 is a legal state, the want ends.
inline void report_pin_free() {
    strata_one_state_unwant("pin", "arena_kind");
    strata_one_state_num("pin", "arena_kind", 0);
    strata_one_state_str("pin", "phase", "released");
}
// The drafter. wanted: the resolved set has a drafter. active: it runs. why: the refusal text.
inline void report_drafter(bool wanted, bool active, const char* why) {
    if (wanted) strata_one_state_want("drafter", "active", "1");
    strata_one_state_group_via("drafter");   // U-B3a-2 (B0-09)
    strata_one_state_num("drafter", "active", active ? 1 : 0);
    if (why != nullptr) strata_one_state_str("drafter", "why", why);
}
// After the load and at each request end. 0: go on. 2: the engine stops through fatal_exit(2).
inline int finish() {
    strata_one_state_emit(stderr);
    return strata_one_strict(stderr);
}
inline void fatal_exit(int code) { strata_one_fatal_exit(code); }
// U-B3a-2c (RULING-B3A-GATE3.md 3b, gate run 3 finding F2): the call at each request end that the comment above promises. The groups place and stage are written
// only after the first plan and the first select, which run after the load; the STATE line of the load cannot hold them. The line printed here does.
// STRATA_ONE_STRICT unset, empty or 0 = return at once: no line, no scan = the parent path. Else the same rule as after the load (exit 2 on a fault).
inline void request_end() {
    const char* v = strata_one_env_read("STRATA_ONE_STRICT");
    if (v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return;
    if (finish() != 0) fatal_exit(2);
}

}  // namespace ink_one_wp2
