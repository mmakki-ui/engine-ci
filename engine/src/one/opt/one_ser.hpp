// Strata. one/core/one_ser.hpp - FOLD-REST S3 (29 Nov 2026): the serial slice of P sessions (policy "ser") for an engine loop. ASD-STE100.
// The rule is the core rule of FOLD-S1: one_sched_slice_ends and one_sched_next_lead (one_sched.hpp:175, :179), the same rule that
// Inkling2 runs at ink_serve.h:803-821. This file only keeps the slice state and turns a list of sessions into the core slot array.
// rev2: includes one_sched.hpp itself. U8b: no engine macro; the adapter passes its policy table (one_ser_on takes the table of the model).
// Switch: STRATA_ONE_SCHED=ser (the core policy; DeepSeek row eng_d = 1 by FOLD-REST S3, grant REDACTED 22:4x). STRATA_ONE_SER_SLICE = steps a slice
// (0 or unset = the slice ends at the request end, the Inkling2 parent value of INK_DPSSER_SLICE). Unset STRATA_ONE_SCHED = off = the parent loop.
#pragma once

#include <cstdlib>
#include <cstring>
#include <vector>

#include "../core/one_io_env.hpp"   // M3: STRATA_ONE_RD_ONE (the ONE reader; shipped by E3)
#include "one_ser_state.hpp"       // one_ser_state, one_ser_st()
#include "../core/one_sched.hpp"     // S3 rev2: one_sched_legacy, one_sched_res, one_sched_resolve, one_sched_slot (the header compiles alone; the guard STRATA_ONE_SCHED_HPP makes it a no-op after the engine adapter)

namespace strata::one {

/// DeepSeek: the policy is "ser" (resolved once by the core resolver with the DeepSeek row; a fault = off, the adapter already said it)
inline bool one_ser_on(const one_sched_table* tbl) {   // U8b: the policy table of the model (was: an engine char)
    static const int on = [tbl] {
        const char* sw = STRATA_ONE_RD_ONE("STRATA_ONE_SCHED");   // R1F: the one reader (strata_one_env: environment, profile overlay, build row); "" = unset
        if (sw == nullptr || *sw == 0) return 0;
        one_sched_legacy lg;
        std::memset(&lg, 0, sizeof(lg));
        one_sched_res r;
        one_sched_resolve(tbl, sw, &lg, 0, 0, &r);
        return !r.fault && r.policy == ONE_SCHED_SER ? 1 : 0;
    }();
    return on != 0;
}
inline int one_ser_slice() {
    static const int k = [] {
        const char* v = STRATA_ONE_RD_ONE("STRATA_ONE_SER_SLICE");   // M3 reader; M9: alias INK_DPSSER_SLICE (alias row, ink)
        // R1F: a bad value (not a whole number in 0..2147483647) = one [one-fault] line, exit 2; unset or "" = 0 as before
        const int x = (v != nullptr && *v != 0) ? (int) ::strata::one::env::inum("STRATA_ONE_SER_SLICE", v, 0L, 2147483647L) : 0;
        return x > 0 ? x : 0;
    }();
    return k;
}

/// ids[i], active[i] (an answering session), age order = index order (the oldest first). Returns the index of the lead, or -1 (none active).
/// One call a step: the slice state moves as at ink_serve.h:803-825 (slice end -> the next lead; slice_steps, steps counted).
inline int one_ser_step(one_ser_state& st, const long long* ids, const int* active, int n, int k) {
    if (n <= 0) return -1;
    std::vector<one_sched_slot> sl((size_t) n);
    int lead = -1, n_active = 0;
    for (int i = 0; i < n; ++i) {
        sl[(size_t) i].active = active[i];
        sl[(size_t) i].reading = 0;
        sl[(size_t) i].resident = 1;
        sl[(size_t) i].t_start = (double) i;
        n_active += active[i] ? 1 : 0;
        if (ids[i] == st.lead_id) lead = i;
    }
    if (n_active == 0) return -1;
    const int lead_ok = lead >= 0 && active[lead] ? 1 : 0;
    if (one_sched_slice_ends(lead_ok, k, st.slice_steps, n_active)) {
        const int nl = one_sched_next_lead(sl.data(), n, lead_ok ? lead : 0, lead_ok);
        if (nl != lead) ++st.slices;
        lead = nl;
        st.slice_steps = 0;
    }
    if (lead < 0) return -1;
    st.lead_id = ids[lead];
    st.parked += n_active - 1;
    ++st.slice_steps;
    ++st.steps;
    return lead;
}

}  // namespace strata::one
