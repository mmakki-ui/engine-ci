// ds4_one_hub.hpp - WP0: the one hub of the DeepSeek hooks (consolidation, 29 Nov 2026). Owner: WP0 (table 2.2).
// ds4_main.cpp has ONE include of this file and ONE call: ds4_one_hub::apply(). Each package gives one adapter header
// (ds4_one_<wp>.hpp) with apply(). WP0 owns the include line and the call line of each package (this file). A package does not edit ds4_main.cpp.
// A package row is INACTIVE until the package is stacked: the include line is guarded by __has_include and the call line by the macro
// ONE_HUB_<WP> that the include line sets. Off = the parent path: each apply() returns true at once.
// ONE CORE (TREE1): the core is the Inkling2 core (CORE5). Its strata_one_setenv writes an in-memory overlay, not the OS environment.
// The DeepSeek engine reads its switches with getenv. So sync_env() copies the overlay to the OS environment after each apply (same effect as the
// old setenv of the DeepSeek core: the callers set a name only when the user did not).
#pragma once

#include <cstdlib>
#include <string>
#include <cstring>
#include <set>
#if !defined(_WIN32)
#include <unistd.h>   // environ
#endif

#include "../one/core/one_core.hpp"   // one/core: the overlay (strata_one_ov)
#if __has_include("ds4_one_wp2.hpp")
#include "ds4_one_wp2.hpp"   // one/wp2
#define ONE_HUB_WP2 1
#endif

#include "ds4_one.hpp"      // one/core1
#include "ds4_one_dr.hpp"   // one/core3
// HUB:INCLUDES (order = the order of one-stack.list)
#if __has_include("ds4_one_huge.hpp")
#include "ds4_one_huge.hpp"   // one/wp4
#define ONE_HUB_WP4 1
#endif
#if __has_include("ds4_one_place.hpp")
#include "ds4_one_place.hpp"   // one/wp5
#define ONE_HUB_WP5 1
#endif
#if __has_include("ds4_one_sched.hpp")
#include "ds4_one_sched.hpp"   // one/wp8
#define ONE_HUB_WP8 1
#endif
#if __has_include("ds4_one_wp10.hpp")
#include "ds4_one_wp10.hpp"   // one/wp10
#define ONE_HUB_WP10 1
#endif
#if __has_include("ds4_one_lane.hpp")
#include "ds4_one_lane.hpp"   // one/wp6
#define ONE_HUB_WP6 1
#endif
#include "ds4_one_rows.hpp"   // U-ADAPT-DS4: the policy values are data rows of the pair file (last: the order of the earlier includes stays, D-LOOP case J)

namespace ds4_one_hub {

// Copies each overlay entry to the OS environment (the DeepSeek engine reads getenv). Same effect as the old setenv call of the core.
inline void sync_env() { strata_one_publish_os(); }   // one/fold2c4: the loop is a function of the core

// B-4 (DS-ONE-R, 14 Dec 2026): the one main resolves the data files again (one_main.cpp step 2). A name that this hub or the load puts into the OS
// environment is no user row there: the seam takes these names out for that resolve and puts them back after it (ds4_one_seam.hpp). apply() keeps
// the names that stand before the resolver: the names of the user and of the alias rows (wp2).
inline std::set<std::string>& user_env_names() { static std::set<std::string> v; return v; }
inline std::set<std::string> env_names() {
    std::set<std::string> v;
#if defined(_WIN32)
    char** e = _environ;
#else
    char** e = environ;
#endif
    for (; e != nullptr && *e != nullptr; ++e) {
        const char* eq = std::strchr(*e, '=');
        if (eq != nullptr) v.insert(std::string(*e, static_cast<size_t>(eq - *e)));
    }
    return v;
}

// Returns false when a package refuses (the engine then stops with exit 2, as the old hook lines did).
inline bool apply(const std::string& pack, long long max_context, int seqs) {
#ifdef ONE_HUB_WP2
    if (!ds4_one_wp2::apply()) return false;   // wp2: alias table and fault rule, before the profile hook
#endif
    sync_env();
    user_env_names() = env_names();   // B-4: before the resolver
    if (!ds4_one::apply(pack, max_context, seqs)) return false;   // core1 (one/x5-u10d: the core resolver one_params.hpp, as Inkling2): before the config line, so that line shows the resolved set
    sync_env();
    // one/fx1: the pair facts (STRATA_ONE_PAIR with a profile) go to the drafter rule (UB-T10) and to the policy rows.
    // ROWGUARD (rank 22): since U-ADAPT-DS4 (763efa87) a run with no STRATA_ONE_PROFILE or no STRATA_ONE_PAIR has no rows: it is NOT the parent. ds4_one_rows::load refuses it with one clear [one-fault] line (exit 2).
    strata_one_facts fx1_f = {nullptr, 0, 0};
    if (strata_op_pair_facts(&fx1_f, strata_one_env("STRATA_ONE_PROFILE"), strata_one_env("STRATA_ONE_PAIR"), stderr) != 0) { strata_one_facts_free(&fx1_f); return false; }
    // U-ADAPT-DS4: the policy values of the DeepSeek rules are rows of the pair file; a row that is missing or out of range is one [one-fault] line and exit 2 (no copy of a value lives in the code).
    if (!ds4_one_rows::load(&fx1_f, stderr)) { strata_one_facts_free(&fx1_f); return false; }
    const bool fx1_ok = ds4_one_dr::apply(&fx1_f);                // core3: map STRATA_ONE_DRAFTER=lookup to DS4_CTXDRAFT=1; off = true at once
    strata_one_facts_free(&fx1_f);
    if (!fx1_ok) return false;
    sync_env();
    // HUB:CALLS (order = the order of one-stack.list)
#ifdef ONE_HUB_WP4
    if (!ds4_one_huge::apply()) return false;   // wp4: STRATA_ONE_HUGE value check
#endif
    sync_env();
#ifdef ONE_HUB_WP5
    if (!ds4_one_place::apply()) return false;   // wp5: place and lend adapter
#endif
    sync_env();
#ifdef ONE_HUB_WP8
    if (!ds4_one_sched::apply(nullptr)) return false;   // wp8: the scheduler policy
#endif
    sync_env();
#ifdef ONE_HUB_WP10
    if (!ds4_one_wp10::apply()) return false;   // wp10: the trace init
#endif
    sync_env();
#ifdef ONE_HUB_WP6
    if (!ds4_one_lane::apply()) return false;   // wp6: the CPU lane switches (writes DS4_LANE_WAIT, DS4_PREP_OVERLAP, DS4_LANE_KERN2 through the overlay)
#endif
    sync_env();
    strata_one_publish_build_os();   // H7-4 (FIXC U6 G-1): the baked set rows reach the raw getenv sites; last, so no resolver sees them as user rows. No STRATA_ONE_AOT: nothing.
    return true;
}

// R1F item 3 (FABLE-RULING-REGR-5DEC 22): the strict rule after the load, as ink_one_hub::strict_after_load (ink_one_hub.h:77-82, called at
// ink_main.cpp:722 after the backend init). STRATA_ONE_STRICT unset, empty or 0 = return at once: no state line, no scan = the parent path.
// Else ds4_one_wp2::finish() runs (state line, strict rule, read check); a result other than 0 = exit 2 through fatal_exit.
inline void strict_after_load() {
#ifdef ONE_HUB_WP2
    const char* v = strata_one_env_read("STRATA_ONE_STRICT");
    if (v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return;
    if (ds4_one_wp2::finish() != 0) ds4_one_wp2::fatal_exit(2);
#endif
}
// U-B3a-2c (RULING-B3A-GATE3.md 3b): the same at each request end (ds4_one_wp2::request_end: STRATA_ONE_STRICT unset = return at once = the parent path).
inline void strict_at_request_end() {
#ifdef ONE_HUB_WP2
    ds4_one_wp2::request_end();
#endif
}

}  // namespace ds4_one_hub
