// WP8d (FOLD-S1): STRATA_ONE_SCHED=parent is a policy of the core: the read pick runs through the core with the DeepSeek parent row (the preset of table()).
// ds4_one_sched.hpp - WP8: the DeepSeek adapter of core/one_sched.hpp (consolidation, 29 Nov 2026). Owner: WP8.
// apply(): STRATA_ONE_SCHED=interleave (or auto with a CPU lane in the facts) sets DS4_INTERLEAVE=1 when it is unset, before
// the Model is built (ds4_main.cpp:3035 runs the hub, :3038 builds `strata::ds4::Model m`; ilv_on reads the name at ds4_model.cu:1392).
// So ds4_model.cu needs no patch in this exit. STRATA_ONE_SCHED unset: nothing is set (the parent path). ser and forest: a
// fault, because DeepSeek has no such policy. The DeepSeek loop changes in ONE line: the read pick at ds4_main.cpp:2299 calls read_pick() when on() (patch_one_WP8.py). The write rounds (:1989-2160) stay.
#pragma once

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../one/core/one_sched.hpp"   // after TREE1 the core is at src/one/core (same form as ds4_one_hub.hpp:14)

namespace ds4_one_sched {

// U8b (FABLE-PLAN-2040 19.11, ruling 9, decision D1): THE POLICY TABLE OF THIS MODEL. The core (one_sched.hpp) holds no model name; every
// model column and branch of the old core is a row here. The values are the old core values (parent file one_sched.hpp rows 31-85, 107-141).
inline const one_sched_preset& preset() { static const one_sched_preset p = { "ds", 1, 1, 0, 0, 0 }; return p; }   // the parent read pick: a FIFO of the reads, due when no answer runs or rounds >= read_rounds (ds4_main.cpp:2299)
inline const one_sched_table& table() {
    static const one_sched_row rows[] = {
        { ONE_SCHED_SER, 0 }, { ONE_SCHED_INTERLEAVE, 0 }, { ONE_SCHED_PARENT, 0 },
        { ONE_SCHED_LCP, ONE_SCHED_F_PICK },
    };   // no forest, wave, wavefront, admit: this model has no such row (a fault, exit 2, when asked)
    static const one_sched_exp exps[] = { { ONE_SCHED_INTERLEAVE, "DS4_INTERLEAVE", "1" } };
    static const one_sched_leg_row legs[] = { { "DS4_INTERLEAVE", ONE_SCHED_INTERLEAVE, 1 } };   // on when atoi(value) != 0
    static const one_sched_table t = {
        "ds", rows, (int) (sizeof(rows) / sizeof(rows[0])), exps, (int) (sizeof(exps) / sizeof(exps[0])), legs, (int) (sizeof(legs) / sizeof(legs[0])),
        &preset(),
        /*auto_ilv*/ 1,        // a CPU lane gives interleave
        /*auto_ser*/ 0,        // FOLD-REST S3: DeepSeek auto stays the parent (ser only by name)
        /*ilv_on_forest*/ 0,
        /*lcp_thr*/ -1.0,      // every free session qualifies: the pick is the DeepSeek parent rule (ds4_main.cpp base 2213-2234)
        /*admit_min*/ 0
    };
    return t;
}
inline const char* get_env(const char* k) { return std::getenv(k); }

inline bool& on_ref() { static bool v = false; return v; }
inline bool on() { return on_ref(); }
inline bool& lcp_ref() { static bool v = false; return v; }
inline bool lcp_on() { return lcp_ref(); }   // WP8d: STRATA_ONE_SCHED=lcp

// f: the facts (pair.cpu_lane for auto); nullptr: auto sees no lane. false: a fault (exit 2).
inline bool apply(const strata_one_facts* f = nullptr) {
    const char* sw = strata_one_env("STRATA_ONE_SCHED");
    if (sw == nullptr || *sw == '\0') return true;   // off = the parent path
    one_sched_legacy lg;
    std::memset(&lg, 0, sizeof(lg));
    one_sched_leg_read(&table(), get_env, &lg);
    one_sched_res r;
    one_sched_resolve(&table(), sw, &lg, f != nullptr ? strata_one_fact_num(f, "pair.cpu_lane", 0) : 0, 0, &r);
    if (r.fault) { strata_one_fault(stderr, "STRATA_ONE_SCHED", r.why); return false; }
    for (int i = 0; i < table().nexps; ++i) {
        const one_sched_exp& e = table().exps[i];
        if (e.policy == r.policy && std::getenv(e.name) == nullptr) setenv(e.name, e.val, 0);
    }
    strata_one_state_group_via("sched");   // U-B3a-2 (B0-09)
    strata_one_state_str("sched", "policy", one_sched_name(r.policy));
    strata_one_state_str("sched", "src", r.from_user ? "switch" : "auto");
    on_ref() = true;
    lcp_ref() = r.policy == ONE_SCHED_LCP;
    return true;
}

}  // namespace ds4_one_sched
