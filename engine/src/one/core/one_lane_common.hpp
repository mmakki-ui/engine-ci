// core/one_lane_common.hpp - WP6b, rev c 29 Nov 2026. ASD-STE100. The core switches of the ONE CPU lane, read once for BOTH engines (no copy in an adapter).
// An adapter only adds what is specific to its engine, and it gives the OLD switch names of its engine as data (the arguments of apply_common): the core holds no
// model name. Rule 4 of the hub: a core name maps to its old name; a conflict is a fault (the caller returns false: exit 2).
//   STRATA_ONE_LANE_THREADS  N (1..4096)        the thread count of the lane. Old name: the option --cpu-threads of each engine (value map N -> N, no env).
//                                               Read by lane::resolve_threads (core/one_lane_env.hpp): option and switch together with other values = exit 2.
//   STRATA_ONE_LANE_WAIT     spin | umwait      how an idle worker waits. spin -> the old name of the engine = spin; umwait -> the old name unset (the default).
//   STRATA_ONE_LANE_OVERLAP  0 | 1              the quantization of x and h as rounds on the pool. 0 -> 0, 1 -> 1 on the old name of the engine (when it has one).
//                                               Unset = the engine default. The core Lane reads the core name (lane::env gives an alias value too).
//   STRATA_ONE_LANE_PROF     0 | 1              the per-call counter of the lane (U10a2): one PROF line at each 1000th call and at exit. Any other text = exit 2.
//   STRATA_ONE_LANE_KERN     engine-specific value: checked by the adapter of the engine.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifndef _WIN32
#include <unistd.h>   // WP6e: before one_core.hpp: one_state.hpp (WP2, line 334) declares `extern char** environ;` with C++ linkage; a later unistd.h then fails (reported to WP2)
#endif

#include "one_core.hpp"
#include "one_drafter.hpp"   // strata_dr_map_env
#include "one_lane.hpp"

namespace strata::one::lane {
inline bool set(const char* v) { return v != nullptr && *v != '\0'; }
inline bool probe_check(FILE* log);   // B4, defined below
// true = go on; false = a fault (one line printed, the engine stops with exit 2).
// old_wait / old_overlap: the old switch name of the engine for WAIT and OVERLAP (nullptr = the engine has no old name for it).
inline bool apply_common(const char* old_wait = nullptr, const char* old_overlap = nullptr) {
    env_fn = &strata_one_env;   // the lane files read their switches through the overlay: an alias value reaches them
    const char* wait = strata_one_env("STRATA_ONE_LANE_WAIT");
    const char* ovl = strata_one_env("STRATA_ONE_LANE_OVERLAP");
    const char* thr = strata_one_env("STRATA_ONE_LANE_THREADS");
    if (set(wait)) {
        if (std::strcmp(wait, "spin") == 0) {
            if (old_wait != nullptr && strata_dr_map_env("STRATA_ONE_LANE_WAIT", old_wait, "spin", stderr) != 0) return false;
        } else if (std::strcmp(wait, "umwait") == 0) {
            const char* cur = old_wait != nullptr ? strata_one_env(old_wait) : nullptr;
            if (set(cur) && std::strcmp(cur, "spin") == 0) {
                std::fprintf(stderr, "[one-fault] STRATA_ONE_LANE_WAIT=umwait conflicts with %s=spin\n", old_wait);
                return false;
            }
        } else {
            std::fprintf(stderr, "[one-fault] STRATA_ONE_LANE_WAIT=\"%s\" is not spin or umwait\n", wait);
            return false;
        }
    }
    if (set(ovl)) {
        if (std::strcmp(ovl, "0") != 0 && std::strcmp(ovl, "1") != 0) {
            std::fprintf(stderr, "[one-fault] STRATA_ONE_LANE_OVERLAP=\"%s\" is not 0 or 1\n", ovl);
            return false;
        }
        if (old_overlap != nullptr && strata_dr_map_env("STRATA_ONE_LANE_OVERLAP", old_overlap, ovl, stderr) != 0) return false;
    }
    if (!probe_check(stderr)) return false;   // B4: STRATA_ONE_LANE_PROBE, a bad value = exit 2
    const char* early = strata_one_env("STRATA_ONE_LANE_DOWN_EARLY");
    if (set(early) && std::strcmp(early, "0") != 0 && std::strcmp(early, "1") != 0) {
        std::fprintf(stderr, "[one-fault] STRATA_ONE_LANE_DOWN_EARLY=\"%s\" is not 0 or 1\n", early);
        return false;
    }
    const char* prof = strata_one_env("STRATA_ONE_LANE_PROF");   // U10a2: the counter of the lane (core/one_lane.hpp Prof)
    if (set(prof) && std::strcmp(prof, "0") != 0 && std::strcmp(prof, "1") != 0) {
        std::fprintf(stderr, "[one-fault] STRATA_ONE_LANE_PROF=\"%s\" is not 0 or 1\n", prof);
        return false;
    }
    if (set(thr)) {
        char* e = nullptr;
        const long n = std::strtol(thr, &e, 10);
        if (e == thr || *e != '\0' || n < 1 || n > 4096) {
            std::fprintf(stderr, "[one-fault] STRATA_ONE_LANE_THREADS=\"%s\" is not a number from 1 to 4096\n", thr);
            return false;
        }
    }
    return true;
}
// WP6F: the auto rule for BOTH engines (it was in the Inkling2 adapter). The 7 values of the lane row: "t_link,r_link,t_card,o_cpu,r_cpu,t_row,disk" (ms and bytes a ms), set by the resolver.
inline int parse_rates(const char* s, OnePairRates* r) {
    double v[7];
    char* e = nullptr;
    const char* p = s;
    for (int i = 0; i < 7; ++i) {
        v[i] = std::strtod(p, &e);
        if (e == p || v[i] < 0.0) return -1;
        p = e;
        if (i < 6) {
            if (*p != ',') return -1;
            ++p;
        }
    }
    r->t_link = v[0]; r->r_link = v[1]; r->t_card = v[2]; r->o_cpu = v[3]; r->r_cpu = v[4]; r->t_row = v[5]; r->disk = v[6];
    r->o_stage = 0.0; r->max_stage = 0;   // the 7 values of the lane row hold no stage start cost and no slot count (WP6e): 0 = none; one_pairs_ok accepts them
    return 0;
}
// STRATA_ONE_LANE=auto: 1 = on, 0 = off, -1 = NO VERDICT (the lane stays off). The three keys PAIR_LANE, BYTES and REF_PICKS are all needed. NO default value in code.
inline int decide_auto(const char** why) {
    OnePairRates r{};
    const char* pr = strata_one_env("STRATA_ONE_PAIR_LANE");
    const char* by = strata_one_env("STRATA_ONE_LANE_BYTES");
    const char* rp = strata_one_env("STRATA_ONE_LANE_REF_PICKS");
    const double picks = (rp != nullptr && *rp != '\0') ? std::strtod(rp, nullptr) : 0.0;
    if (pr == nullptr || by == nullptr || picks < 1.0 || parse_rates(pr, &r) != 0) {
        *why = "no verdict: pair rates, body bytes or reference picks missing";
        return -1;
    }
    const int on = auto_on(r, picks, std::atoll(by));
    *why = on < 0 ? "no verdict: rates not valid" : (on ? "auto: cpu cost under link and stage cost" : "auto: link or stage is cheaper");
    return on;
}
// B4p: a bad STRATA_ONE_LANE_PROBE value (the quota cap switch): false = the caller returns false (exit 2). probe::mode() itself exits 2 on a bad value; this form prints the fault line and returns to the caller.
inline bool probe_check(FILE* log) {
    const char* s = env("STRATA_ONE_LANE_PROBE");
    if (probe::mode_parse(s) != probe::MODE_BAD) return true;
    if (log != nullptr) std::fprintf(log, "[one-fault] STRATA_ONE_LANE_PROBE: \"%s\" is not off, best or old: stop (exit 2)\n", s);
    return false;
}
inline bool any_set() {
    static const char* names[] = {"STRATA_ONE_LANE", "STRATA_ONE_LANE_WAIT", "STRATA_ONE_LANE_OVERLAP", "STRATA_ONE_LANE_KERN", "STRATA_ONE_LANE_THREADS", "STRATA_ONE_LANE_DOWN_EARLY", "STRATA_ONE_LANE_PROF", "STRATA_ONE_LANE_PROBE"};
    for (const char* n : names)
        if (set(strata_one_env(n))) return true;
    return false;
}
}  // namespace strata::one::lane
