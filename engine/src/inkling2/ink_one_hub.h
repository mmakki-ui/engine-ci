// ink_one_hub.h - WP0: the one hub of the Inkling2 hooks (consolidation, 29 Nov 2026). Owner: WP0 (table 2.2).
// ink_main.cpp has ONE include of this file and ONE call: ink_one_hub::apply(). Each package gives one adapter header
// (ink_one_<wp>.h) with apply(). WP0 owns the include line and the call line of each package (this file). A package does not edit ink_main.cpp.
// A package row is INACTIVE until the package is stacked: the include line is guarded by __has_include (the adapter file does not
// exist before), and the call line is guarded by the macro ONE_HUB_<WP> that the include line sets. Off = the parent path:
// each apply() returns true at once. WP3, WP7 and WP9 have no row: their adapters (ink_one.h, ink_one_pfx.h, ink_one_dr.h) exist and are patched in place.
#pragma once

#if __has_include("ink_one_wp2.h")
#include "ink_one_wp2.h"   // one/wp2
#define ONE_HUB_WP2 1
#endif

#include "ink_one.h"      // one/core1 (also gives ink_one_params: one/core5)
#include "ink_one_dr.h"   // one/core3
#include "ink_tcattn_rule.h"   // one/fx1 (UB-T8): the host rule of the TC attention; the hub gives it the pair facts
#include "ink_one_rows.hpp"    // U-ADAPT-INK: Inkling2 policy values live in pair data rows
// HUB:INCLUDES (order = the order of one-stack.list)
#if __has_include("ink_one_huge.h")
#include "ink_one_huge.h"   // one/wp4
#define ONE_HUB_WP4 1
#endif
#if __has_include("ink_one_place.h")
#include "ink_one_place.h"   // one/wp5
#define ONE_HUB_WP5 1
#endif
#if __has_include("ink_one_sched.h")
#include "ink_one_sched.h"   // one/wp8
#define ONE_HUB_WP8 1
#endif
#if __has_include("ink_one_wp10.h")
#include "ink_one_wp10.h"   // one/wp10
#define ONE_HUB_WP10 1
#endif
#if __has_include("ink_one_lane.h")
#include "ink_one_lane.h"   // one/wp6
#define ONE_HUB_WP6 1
#endif

namespace ink_one_hub {

// Returns false when a package refuses (the engine then stops with exit 2, as the old hook lines did).
inline bool apply(const ink2::InkModelFile& mf, const ink2::BackendOpts& bo) {
#ifdef ONE_HUB_WP2
    if (!ink_one_wp2::apply()) return false;   // wp2: alias table and fault rule, before the profile hook
#endif
    if (!ink_one::apply(mf, bo)) return false;   // core1: the profile sets the switch defaults; off = true at once
    // one/fx1: the pair facts (STRATA_ONE_PAIR with a profile; else none = the parent) go to the drafter rule (UB-T10) and to the TC attention rule (UB-T8).
    ink_one_params::Paths fx1_p;
    if (!ink_one_params::resolve_paths(fx1_p)) return false;
    strata_one_facts fx1_f = {nullptr, 0, 0};
    if (strata_op_pair_facts(&fx1_f, fx1_p.profile, fx1_p.pair, stderr) != 0) { strata_one_facts_free(&fx1_f); return false; }
    if (fx1_p.profile != nullptr && *fx1_p.profile != '\0' && !ink_one_rows::load(&fx1_f, stderr)) { strata_one_facts_free(&fx1_f); return false; }
    const bool fx1_ok = ink_one_dr::apply(mf, &fx1_f);   // core3: map STRATA_ONE_DRAFTER* to lever switches; off = true at once
    if (fx1_ok) ::strata::ink::tcattn_rule::set_facts(&fx1_f);   // UB-T8: a bad pair.tcattn_min_ctx = exit 2; no fact = no gate
    strata_one_facts_free(&fx1_f);
    if (!fx1_ok) return false;
    // HUB:CALLS (order = the order of one-stack.list)
#ifdef ONE_HUB_WP4
    if (!ink_one_huge::apply()) return false;   // wp4: STRATA_ONE_HUGE value check
#endif
#ifdef ONE_HUB_WP5
    if (!ink_one_place::apply()) return false;   // wp5: place and lend adapter
#endif
#ifdef ONE_HUB_WP8
    if (!ink_one_sched::apply(nullptr)) return false;   // wp8: the scheduler policy
#endif
#ifdef ONE_HUB_WP10
    if (!ink_one_wp10::apply()) return false;   // wp10: the trace init
#endif
#ifdef ONE_HUB_WP6
    if (!ink_one_lane::apply()) return false;   // wp6: the CPU lane switches
#endif
    return true;
}

// one/strictink: the strict rule after the load (the call point of ink_one_wp2.h: "After the load"). STRATA_ONE_STRICT unset, empty or 0 = return at once:
// no state line, no scan = the parent path. Else the rule runs; a fault line is printed by the rule and the engine stops with exit 2.
inline void strict_after_load() {
#ifdef ONE_HUB_WP2
    const char* v = strata_one_env_read("STRATA_ONE_STRICT");
    if (v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return;
    if (ink_one_wp2::finish() != 0) ink_one_wp2::fatal_exit(2);
#endif
}

}  // namespace ink_one_hub
