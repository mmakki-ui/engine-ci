// ink_one_lane.h - WP6F, 29 Nov 2026: the Inkling2 adapter of the one CPU lane. ASD-STE100.
// Host code only. WP0 adds one include line (HUB:INCLUDES) and one call line (HUB:CALLS: if (!ink_one_lane::apply()) return false;) to ink_one_hub.h.
// The ONE switch is STRATA_ONE_LANE (unset = the parent path, 0 = off, 1 = on, auto = the auto rule). It is read in ONE place: strata::one::lane::on() (core/one_lane.hpp).
// This adapter checks the values and gives the auto verdict. It does NOT write INK_CPUK: INK_CPUK is an ALIAS row of the overlay (ALIAS|STRATA_ONE_LANE|INK_CPUK|0>0,1>1|ink,
// wp6/one-alias.rows.wp6f.txt): the overlay makes both names equal or stops with exit 2 (E5).
//   STRATA_ONE_PAIR_LANE   "t_link,r_link,t_card,o_cpu,r_cpu,t_row,disk" (ms and bytes a ms): the lane rates of the pair file, set by the resolver
//   STRATA_ONE_LANE_BYTES  the body bytes of the reference expert (the manifest fact)
//   STRATA_ONE_LANE_REF_PICKS  the picks of one unique tier-1 expert in a write step (a profile row with its source record; NO default value in this file)
//                          the three keys PAIR_LANE, BYTES and REF_PICKS are all needed for auto, else NO VERDICT (the lane stays off)
//   STRATA_ONE_LANE_THREADS, _WAIT, _OVERLAP: the core switches of core/one_lane_common.hpp (the same code as DeepSeek). The Inkling2 lane reads them.
//   STRATA_ONE_LANE_KERN is not a switch of this engine any more (it was an alias of INK_CPUK): a value is a fault.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifndef _WIN32
#include <unistd.h>   // WP6e: before one_core.hpp: one_state.hpp (WP2, line 334) declares `extern char** environ;` with C++ linkage; a later unistd.h then fails (reported to WP2)
#endif

#include "../one/core/one_core.hpp"
#include "../one/core/one_drafter.hpp"   // strata_dr_map_env (rule 4: map a core switch to a lever switch, a conflict is a fault)
#include "../one/core/one_lane.hpp"
#include "../one/core/one_lane_common.hpp"

namespace ink_one_lane {

// true = go on; false = the engine stops with exit 2 (as the hub rule says).
inline bool apply() {
    if (!strata::one::lane::any_set()) return true;   // off = the parent path
    if (!strata::one::lane::apply_common("DS4_LANE_WAIT", nullptr)) return false;   // WAIT: the pool of the lane reads the core name; OVERLAP: the lane reads the core name
    const char* sw = strata_one_env("STRATA_ONE_LANE");
    const char* kern = strata_one_env("STRATA_ONE_LANE_KERN");
    int on = -2;                                    // -2 not decided, -1 no verdict, 0 off, 1 on
    const char* why = "switch";
    if (strata::one::lane::set(kern)) {
        std::fprintf(stderr, "[one-fault] STRATA_ONE_LANE_KERN=\"%s\": this engine has no such switch (use STRATA_ONE_LANE)\n", kern);
        return false;
    }
    if (strata::one::lane::set(sw)) {
        if (std::strcmp(sw, "1") == 0) on = 1;
        else if (std::strcmp(sw, "0") == 0) on = 0;
        else if (std::strcmp(sw, "auto") == 0) {
            on = strata::one::lane::decide_auto(&why);
            strata::one::lane::set_auto_verdict(on);   // lane::on() reads it
        } else {
            std::fprintf(stderr, "[one-fault] STRATA_ONE_LANE=\"%s\" is not 0, 1 or auto\n", sw);
            return false;
        }
    }
    strata::one::lane::state_line(stderr, "ink", on < 0 ? 0 : on, why, strata::one::lane::env_threads(), 0, 0, "SF4,S_K", 0ULL);
    if (on == 1) strata::one::lane::state_at_exit("ink", "SF4,S_K");
    return true;
}

}  // namespace ink_one_lane
