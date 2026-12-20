// core/one_tree_cost.hpp - GAP-TREECOST (consolidation gap lever TREE-COST, FABLE-LEVER-GAPS L9, 29 Nov 2026). ASD-STE100.
// One core implementation (host code, C++). The planner of a drafter tree picks the node count M with the rule
//   rate(M) = (1 + sum of the joints) / (t_fixed + v_fixed + v_node x M)          (engine/src/inkling2/ink_df2_tree.h, df2_build_tree)
// where v_node is ONE constant of the pair file (INK_DF2_VNODE_US, default 2368 us). A tree row costs more at a long context:
//   row cost = 1.4 ms + 0.046 ms x (position / 1000)                              (FABLE-ENGINE-MODEL.md R4 [C] fit)
// Switch STRATA_ONE_TREE_COST=<n> | auto: n = the growth of v_node in us for each row and each 1000 positions above (or below) the
// reference position. auto = 46 (the R4 fit). Unset = the parent: strata_tc_vnode_ms returns its first argument unchanged (same double).
// STRATA_ONE_TREE_COST_REF=<pos> (default 8192): the position at which the base v_node was calibrated.
// The tree only changes in its SIZE. The verify decides each token, so the output stays equal (class A). A bad value = a FAULT line and the parent.
// Callers: Inkling2 ink_df2.cuh (2 call sites of df2_build_tree). DeepSeek: N/A (no df2_build_tree in src/dsv41; its drafter is the lookup chain
// one_lookup.hpp, which has no verify-row cost rule).
#ifndef STRATA_ONE_TREE_COST_HPP
#define STRATA_ONE_TREE_COST_HPP

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../core/one_place.hpp"   /* strata_one_env, one_row_num */

typedef struct strata_tc_cfg {
    int on;            /* 1 = the lever is on */
    int slope_us;      /* us a row a 1000 positions */
    int ref_pos;       /* the calibration position of the base v_node */
    double min_share;  /* floor share of base_ms (0..1; from pair.verify.min_share) */
} strata_tc_cfg;

/* digits only, lo..hi. 0 = ok. */
static inline int strata_tc_parse_int(const char* s, long lo, long hi, long* out) {
    long v = 0;
    int d = 0;
    if (s == NULL || *s == '\0') return -1;
    for (; *s != '\0'; ++s) {
        if (*s < '0' || *s > '9') return -1;
        v = v * 10L + (long) (*s - '0');
        if (v > 100000000L) return -1;
        ++d;
    }
    if (d == 0 || v < lo || v > hi) return -1;
    *out = v;
    return 0;
}

/* Reads the two switches and the pair rows (pair.verify.ctx_slope_us, ctx_ref_pos, min_share). 0 = off (unset) or on; -1 = a bad value (cfg->on = 0). */
static inline int strata_tc_load(strata_tc_cfg* c, FILE* log) {
    const char* sw = strata_one_env("STRATA_ONE_TREE_COST");
    const char* rf = strata_one_env("STRATA_ONE_TREE_COST_REF");
    long v = 0;
    double row_v = 0.0;
    memset(c, 0, sizeof(*c));
    if (one_row_num("pair.verify.ctx_ref_pos", &row_v) && row_v >= 1.0 && row_v <= 4000000.0) {
        c->ref_pos = (int) row_v;
    }
    if (one_row_num("pair.verify.min_share", &row_v) && row_v >= 0.0 && row_v <= 1.0) {
        c->min_share = row_v;
    }
    if (sw == NULL) return 0;   /* unset = the parent */
    if (strcmp(sw, "auto") == 0) {
        if (!one_row_num("pair.verify.ctx_slope_us", &row_v) || row_v < 1.0 || row_v > 2000.0) {
            if (log != NULL) fprintf(log, "[one-tc] FAULT: pair.verify.ctx_slope_us missing or not in 1..2000: the parent cost line is used\n");
            return -1;
        }
        v = (long) (row_v + 0.5);
    } else if (strata_tc_parse_int(sw, 1L, 2000L, &v) != 0) {
        if (log != NULL) fprintf(log, "[one-tc] FAULT: STRATA_ONE_TREE_COST=\"%s\" is not auto or 1..2000: the parent cost line is used\n", sw);
        return -1;
    }
    if (rf != NULL) {
        long r = 0;
        if (strata_tc_parse_int(rf, 1L, 4000000L, &r) != 0) {
            if (log != NULL) fprintf(log, "[one-tc] FAULT: STRATA_ONE_TREE_COST_REF=\"%s\" is not 1..4000000: the parent cost line is used\n", rf);
            return -1;
        }
        c->ref_pos = (int) r;
    }
    c->on = 1;
    c->slope_us = (int) v;
    return 0;
}

/* The cost line of one tree row at the anchor position pos. cfg off: base_ms, bit for bit. */
static inline double strata_tc_vnode_ms_cfg(const strata_tc_cfg* c, double base_ms, int pos) {
    double v;
    double floor_v;
    if (c == NULL || !c->on) return base_ms;
    v = base_ms + ((double) c->slope_us * ((double) (pos - c->ref_pos) / 1000.0)) / 1000.0;
    floor_v = c->min_share * base_ms;
    if (floor_v < 0.0) floor_v = 0.0;
    if (v < floor_v) v = floor_v;
    return v;
}

/* The process form: the switches are read one time; one [one-tc] line at the first call with the lever on. */
static inline double strata_tc_vnode_ms(double base_ms, int pos) {
    static strata_tc_cfg cfg;
    static int loaded = 0;
    static int said = 0;
    if (!loaded) {
        loaded = 1;
        (void) strata_tc_load(&cfg, stderr);
    }
    if (cfg.on && !said) {
        said = 1;
        fprintf(stderr, "[one-tc] {\"tp\":\"STATE\",\"slope_us\":%d,\"ref_pos\":%d,\"base_ms\":%.4f,\"at_pos\":%d,\"vnode_ms\":%.4f}\n",
                cfg.slope_us, cfg.ref_pos, base_ms, pos, strata_tc_vnode_ms_cfg(&cfg, base_ms, pos));
    }
    return strata_tc_vnode_ms_cfg(&cfg, base_ms, pos);
}

#endif
