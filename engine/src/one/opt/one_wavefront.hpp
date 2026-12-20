// core/one_wavefront.hpp - PORT-PARA lever WAVE (Mo's paradigm idea 3 of 27 Nov 2026: the multi-session loop wavefront). ASD-STE100.
// One core implementation (host code, C++). Design: batch57/PARADIGM.md section C (MixerLoop, arXiv 2608.18230).
// A looped model runs the same core weights in each core pass. Sessions that wait at the SAME pass can share one weight read.
// The rule: at each launch, run the pass that the most waiting sessions are at (equal counts: the lowest pass, the oldest work), and
// put all sessions at that pass in the launch. The parent rule (series): the first session that is not done, alone.
// Switch: the row wavefront of the S1 table (STRATA_ONE_SCHED=wavefront). Else the parent rule (strata_wave_pick gives the series pick).
// Exactness: a session runs its passes in its own order; only the launch groups change. The math of a row does not change, but a
// launch of more rows can change the tile shape of a kernel (PARADIGM.md C: class B or C [U]). The host test shows equal answers.
// Callers: none yet (see HANDBACK.WAVE.md: the batched multi-session pass is the MSF forest of the runner; the call site is owed).
#ifndef STRATA_ONE_WAVEFRONT_HPP
#define STRATA_ONE_WAVEFRONT_HPP

#include <stdio.h>
#include <string.h>
#include "../core/one_core.hpp"

/* D7 / M9 (FABLE-ONE-LEVER-SET.md section 4): WAVE is a ROW of the ONE scheduler table (core/one_sched.hpp, row "wavefront"), not its own
 * switch. On = STRATA_ONE_SCHED=wavefront (the row; read through strata_one_env, so a profile row acts). Any other value or unset: the parent. */
static inline int strata_wave_on(void) {
    static int v = -1;
    if (v < 0) {
        const char* s = strata_one_env("STRATA_ONE_SCHED");
        v = (s != NULL && strcmp(s, "wavefront") == 0) ? 1 : 0;
        if (v) fprintf(stderr, "[one-wave] {\"v\":1,\"tp\":\"ON\",\"row\":\"wavefront\"}\n");
    }
    return v;
}

/* pass[i]: the next pass of session i (0..n_passes-1); ready[i]: 1 when session i waits for a launch. k <= 64.
 * Returns the pass of the launch (-1: no session waits); *mask gets the sessions of the launch. */
static inline int strata_wave_pick(const int* pass, const int* ready, int k, int n_passes, unsigned long long* mask) {
    int i, p, best = -1, bc = 0;
    *mask = 0ULL;
    if (!strata_wave_on()) {
        for (i = 0; i < k; ++i)
            if (ready[i]) { *mask = 1ULL << i; return pass[i]; }
        return -1;
    }
    for (p = 0; p < n_passes; ++p) {
        int c = 0;
        for (i = 0; i < k; ++i) c += (ready[i] && pass[i] == p);
        if (c > bc) { bc = c; best = p; }
    }
    if (best < 0) return -1;
    for (i = 0; i < k; ++i)
        if (ready[i] && pass[i] == best) *mask |= 1ULL << i;
    return best;
}

#endif /* STRATA_ONE_WAVEFRONT_HPP */
