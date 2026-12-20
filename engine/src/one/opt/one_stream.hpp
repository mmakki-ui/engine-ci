// opt/one_stream.hpp (moved from core/ by U-CORE-HOOKS, 15 Dec 2026: Inkling2 calls it, Qwen4 includes it, DeepSeek has no route site; rev2 source: port/dsr/stream/core/one_stream.rev2.hpp) - the body of the route forms "stream" and "hold" of the ONE route lever R1 (STRATA_ONE_ROUTE), 29 Nov 2026. ASD-STE100.
// Merge row M2 / ruling D1 (FABLE-ONE-LEVER-SET.md section 2 and 4): STREAM is not a second switch. It is the form "stream" of the route
// beside off, auto, link, stage, cpu; "hold" is its test form.
// 14 Dec 2026 (DEL-STREAM, Mo): the DeepSeek side is removed (its decode PCIe stream lane; the code before: tag ds-stream-lane-14dec).
// DeepSeek has no route site now: a set switch of the removed lane gives one "is ignored" line (engine/src/dsv41/ds4_stream_retired.hpp).
// THE ONE SWITCH: STRATA_ONE_ROUTE = stream | hold (and the forms of core/one_place.hpp).
//   stream: Inkling2: ONE_ROUTE_STAGE at the host split (each host expert over the link).
//   hold  : Inkling2: no change.
// ALIAS (read here only when STRATA_ONE_ROUTE is unset or off): STRATA_ONE_STREAM = 1|on > stream, 2|hold > hold, 0|off > off,
//   route > auto.
// core/one_place.hpp: ONE_ROUTE_STREAM = 5 and ONE_ROUTE_HOLD = 6 are forms of one_route_decide (stream = the stage loop, hold = no stream).
// Unset = the parent: strata_stream_route_mode returns its parent argument unchanged (the test proves it).
// A bad value = one "[one-stream] FAULT" line and the parent value (the form of core/one_tree_cost.hpp).
#ifndef STRATA_ONE_STREAM_HPP
#define STRATA_ONE_STREAM_HPP

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../core/one_core.hpp"    /* strata_one_env: the environment, then the profile overlay */
#include "../core/one_place.hpp"   /* ONE_ROUTE_OFF .. ONE_ROUTE_CPU (the one route) */

enum { ONE_STREAM_UNSET = -1, ONE_STREAM_OFF = 0, ONE_STREAM_ON = 1, ONE_STREAM_HOLD = 2, ONE_STREAM_ROUTE = 3, ONE_STREAM_BAD = -2 };

/* the alias STRATA_ONE_STREAM */
static inline int strata_stream_parse(const char* v) {
    if (v == NULL || *v == '\0') return ONE_STREAM_UNSET;
    if (strcmp(v, "0") == 0 || strcmp(v, "off") == 0) return ONE_STREAM_OFF;
    if (strcmp(v, "1") == 0 || strcmp(v, "on") == 0 || strcmp(v, "stream") == 0) return ONE_STREAM_ON;
    if (strcmp(v, "2") == 0 || strcmp(v, "hold") == 0) return ONE_STREAM_HOLD;
    if (strcmp(v, "route") == 0 || strcmp(v, "auto") == 0) return ONE_STREAM_ROUTE;
    return ONE_STREAM_BAD;
}
static inline void strata_stream_fault(const char* sw, const char* v, const char* want) {
    fprintf(stderr, "[one-stream] FAULT: %s=\"%s\" is not %s: the parent value is used\n", sw, v, want);
}
static inline void strata_stream_state(const char* key, const char* val) {
#ifdef ONE_ROUTE_HAS_STATE
    strata_one_state_str("route", key, val);   /* the STATE group of the one route lever */
#else
    (void) key; (void) val;
#endif
}
/* The form of the process: ONE_STREAM_UNSET (the parent) or a form. STRATA_ONE_ROUTE first (stream, hold; any other set value of the
 * route = UNSET here: the route call owns it); then, only when STRATA_ONE_ROUTE is unset, "" or off, the alias STRATA_ONE_STREAM. */
static inline int strata_stream_mode(void) {
    const char* r = strata_one_env("STRATA_ONE_ROUTE");
    const char* v;
    int m;
    static int said = 0;   /* one FAULT line a process */
    if (r != NULL && strcmp(r, "stream") == 0) return ONE_STREAM_ON;
    if (r != NULL && strcmp(r, "hold") == 0) return ONE_STREAM_HOLD;
    if (r != NULL && *r != '\0' && strcmp(r, "0") != 0 && strcmp(r, "off") != 0) return ONE_STREAM_UNSET;   /* auto, link, stage, cpu: the route call */
    v = strata_one_env("STRATA_ONE_STREAM");
    m = strata_stream_parse(v);
    if (m == ONE_STREAM_BAD) { if (!said) strata_stream_fault("STRATA_ONE_STREAM", v, "off, on, hold, route, 0, 1 or 2"); said = 1; return ONE_STREAM_UNSET; }
    return m;
}
/* The route mode of a pick site, with the alias. parent_mode = the mode of STRATA_ONE_ROUTE (one_route_mode_env: stream = ONE_ROUTE_STREAM,
 * hold = ONE_ROUTE_HOLD, core/one_place.hpp). When STRATA_ONE_ROUTE is unset or off, the alias STRATA_ONE_STREAM gives the form:
 * 1|on > ONE_ROUTE_STREAM, 2|hold > ONE_ROUTE_HOLD, route > ONE_ROUTE_AUTO. The body of each form in one_route_decide (one_place.hpp):
 *   stream: each pick over the link, up to max_stage (Inkling2 host split: one_route_link_k).
 *   hold  : nothing streams (every pick on the CPU).
 * split_has_parent: not used (the Inkling2 site passes 0; kept for the call site).
 * Unset, or a form set in STRATA_ONE_ROUTE: parent_mode unchanged. */
static inline int strata_stream_route_mode(int parent_mode, int split_has_parent) {
    const int m = strata_stream_mode();
    (void) split_has_parent;
    if (parent_mode == ONE_ROUTE_STREAM || parent_mode == ONE_ROUTE_HOLD) strata_stream_state("form", parent_mode == ONE_ROUTE_STREAM ? "stream" : "hold");
    if (parent_mode != ONE_ROUTE_OFF || m == ONE_STREAM_UNSET) return parent_mode;
    if (m == ONE_STREAM_ROUTE) { strata_stream_state("form", "auto"); return ONE_ROUTE_AUTO; }
    if (m == ONE_STREAM_ON) { strata_stream_state("form", "stream"); return ONE_ROUTE_STREAM; }
    if (m == ONE_STREAM_HOLD) { strata_stream_state("form", "hold"); return ONE_ROUTE_HOLD; }
    return parent_mode;
}

#endif /* STRATA_ONE_STREAM_HPP */
