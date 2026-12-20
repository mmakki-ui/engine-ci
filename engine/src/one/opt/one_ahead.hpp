// core/one_ahead.hpp - PORT-DSR lever AHEAD (the guess prefetch of the store path, DS4_AHEAD), 29 Nov 2026. ASD-STE100.
// Mo 29 Nov 22:3x: "Everything goes in". The record of the lever: -2.3 % (FABLE-LEVER-GAPS.md:26); the store note of the parent:
// "measured 4.5 against 4.7 tok/s, 62% of the guesses are right and the SSD is the narrow part" (ds4_model.cu base 7589-7590).
// So the switch is OFF by default and a J5 leg measures it again (J5-LEG.AHEAD.txt).
//   STRATA_ONE_AHEAD = off|0 : no guess prefetch.   1 : the next layer's guesses are read ahead (os::prefetch).   2 : also the layer after.
// Unset (or "") = the parent: strata_ahead_mode returns its parent argument unchanged (the test proves it for each int).
// The mode is the ahead_mode of the store / stage path: the prefetch thread (ds4_model.cu base 4056), the ask (base 11331), the guess (base 16500-16506).
// Class A: only the page cache sees the guesses; the outputs stay equal (the parent comment, base 1452). A bad value = one FAULT line and the parent.
// Inkling2: N/A in this exit: it has no router lookahead guess (the guess of layer L+1 from layer L's input is a DeepSeek device kernel).
#ifndef STRATA_ONE_AHEAD_HPP
#define STRATA_ONE_AHEAD_HPP

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../core/one_core.hpp"   /* strata_one_env: the environment, then the profile overlay */
#if defined(__has_include)
#if __has_include("one_state.hpp")
#include "../core/one_state.hpp"
#define ONE_AHEAD_HAS_STATE 1
#endif
#endif

static inline int strata_ahead_mode(int parent) {
    const char* v = strata_one_env("STRATA_ONE_AHEAD");
    static int said = 0;
    int m;
    if (v == NULL || *v == '\0') return parent;   /* unset = the parent */
    if (strcmp(v, "0") == 0 || strcmp(v, "off") == 0) m = 0;
    else if (strcmp(v, "1") == 0) m = 1;
    else if (strcmp(v, "2") == 0) m = 2;
    else {
        if (!said) fprintf(stderr, "[one-ahead] FAULT: STRATA_ONE_AHEAD=\"%s\" is not off, 0, 1 or 2: the parent value is used\n", v);
        said = 1;
        return parent;
    }
#ifdef ONE_AHEAD_HAS_STATE
    strata_one_state_str("ahead", "mode", m == 0 ? "off" : (m == 1 ? "1" : "2"));
#endif
    return m;
}

#endif /* STRATA_ONE_AHEAD_HPP */
