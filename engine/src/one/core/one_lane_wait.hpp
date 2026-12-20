// core/one_lane_wait.hpp - INV-MISC B9 lane wait form (29 Nov 2026). ASD-STE100. Part of the ONE lane (core/one_lane.hpp, WP6F):
// the wait form of the one expert job. No second lane: this file only reads the form; the lane and the decode step use it.
// STRATA_ONE_LANE_WAIT=spin|umwait|flag|sync (one name; WP6F reads spin for the pool threads, one_lane_pool.hpp lane_umwait_on):
//   flag = the card waits on flags that the CPU lane sets (the async decode, the parent default)
//   sync = the decode step takes the host-routed path (the old sync switch set; Metal: the old async switch unset)
//   spin, umwait or unset = the decode form of the parent (the old sync and async switches, ds4_model.cu base 1441-1443)
// STRATA_ONE_LANE_ASYNC_T=<rows>  the largest window on the async path (parent 8; ds4_model.cu base 1448)
// The old blocking and timer switches stay alias rows: STRATA_ONE_LANE_BLOCKING (reader ds4_main.cpp:3045; core-base CORE5 owns
//   that line: patch_one_CORE5.py:361-363) and STRATA_ONE_LANE_TIMER_MS (reader ds4_os.hpp:52, Windows only).
// Unset one names = the parent values, bit for bit. A one value against a set old name with another meaning = exit 2.
#pragma once
#include <cstdlib>
#include <cstring>
#include "one_env.hpp"   // the ONE reader file (M3)
namespace strata::one::lane {
// The ONE reader of STRATA_ONE_LANE_WAIT (merge row M6). fold::one = strata_one_env: the same reader as lane::env once the adapter set
// env_fn = &strata_one_env (one_lane_common.hpp:27). The pool form (one_lane_pool.hpp lane_umwait_on) and the decode form read this text.
inline const char* wait_text() { return fold::one("STRATA_ONE_LANE_WAIT"); }
// the pool form: spin = pause loops; any other value or unset = UMWAIT where the CPU has WAITPKG (the parent rule, one_lane_pool.hpp:49-50)
inline bool pool_spin() { const char* v = wait_text(); return v != nullptr && std::strcmp(v, "spin") == 0; }
// the decode form. parent = the value of the parent expression; old_set = the old name of the parent is set (the old sync or async switch)
inline bool decode_sync(bool parent, bool old_set) {
    const char* v = wait_text();
    if (v == nullptr) return parent;
    bool s;
    if (std::strcmp(v, "sync") == 0) s = true;
    else if (std::strcmp(v, "flag") == 0) s = false;
    else return parent;   // spin / umwait: a pool form (WP6F); the decode form is the form of the parent
    if (old_set && s != parent) fold::conflict("STRATA_ONE_LANE_WAIT", v, "the old sync and async switches", "set");
    return s;
}
inline int async_max_t() {
    const char* v = fold::one("STRATA_ONE_LANE_ASYNC_T");
    if (v == nullptr) return 8;   // the parent
    return (int) fold::num("STRATA_ONE_LANE_ASYNC_T", v, 0.0, 64.0);
}
}  // namespace strata::one::lane
