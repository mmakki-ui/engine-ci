/* core/one_read_split.hpp - GAP-RS, lever L11 READ-SPLIT (FABLE-LEVER-GAPS.md section 2, backlog row 8), 29 Nov 2026. ASD-STE100.
 * The read of DeepSeek streams each routed off-card body of a (chunk, layer) over the link (the flow, ds4_model.cu flow_rest / flow_layer).
 * This file gives the bodies of one (chunk, layer) that go to the CPU lane beside the stream. It does NOT keep a route of its own:
 * the choice is one_route_decide (core/one_place.hpp, WP5, the ONE route rule: time = max(CPU lane, stage lane) + card work).
 * rev2 (30 Nov): one_rs_rates_env prints the STATE group pair_lane of the leg (joblib/STATE-PAIRLANE.txt).
 * Ruling M2 (FABLE-ONE-LEVER-SET.md D11): STRATA_ONE_ROUTE_READ is the read-route selector and this file is the body of its form "cpu".
 *   STRATA_ONE_READ_SPLIT is the alias of STRATA_ONE_ROUTE_READ=cpu (row ALIAS-ROWS.READSPLIT.txt, applied by strata_one_alias_apply before main
 *   reads a switch); the reader below reads the old name through strata_one_env, so the overlay of the alias reaches it.
 * Switch STRATA_ONE_READ_SPLIT: unset, "", 0 or off = OFF (the site runs the parent code: no body leaves the stream, no copy, no CPU call).
 *   1 or auto = ON: the pair rates come from STRATA_ONE_PAIR_LANE (7 numbers, one_route_pairs_parse) and STRATA_ONE_PAIR_STAGE (o_stage, ms;
 *   unset = 0). No valid rates = no split (the parent), and one [one-rs] line. Any other text = one [one-fault] line and exit 2.
 * The caps: a CPU body has at most ent_cap rows (one CPU-lane entry) and the CPU bodies of a layer hold at most slot_cap rows in all (the
 * output rows of the CPU lane, kSlots). A body over a cap stays on the stream. Return codes: 0 = ok, 2 = refused (the site runs the parent). */
#ifndef STRATA_ONE_READ_SPLIT_HPP
#define STRATA_ONE_READ_SPLIT_HPP
#include "../core/one_place.hpp"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { ONE_RS_OFF = 0, ONE_RS_ON = 1, ONE_RS_BAD = -1 };

static inline int one_rs_mode_parse(const char* v) {
    if (v == NULL || *v == '\0' || strcmp(v, "0") == 0 || strcmp(v, "off") == 0) return ONE_RS_OFF;
    if (strcmp(v, "1") == 0 || strcmp(v, "auto") == 0) return ONE_RS_ON;
    return ONE_RS_BAD;
}
static inline const char* one_rs_env(const char* key) {
#ifdef ONE_ROUTE_HAS_CORE
    return strata_one_env(key);   /* the environment, then the profile overlay (core/one_core.hpp) */
#else
    return getenv(key);
#endif
}
/* The mode of the process. A bad text is a fault (the one fault rule of WP2): exit 2. A site keeps the value in a static const. */
static inline int one_rs_mode_env(void) {
    const char* v = one_rs_env("STRATA_ONE_READ_SPLIT");
    const int m = one_rs_mode_parse(v);
    if (m == ONE_RS_BAD) {
        fprintf(stderr, "[one-fault] STRATA_ONE_READ_SPLIT: STRATA_ONE_READ_SPLIT=%s is not off, 0, 1 or auto: stop (exit 2)\n", v);
        exit(2);
    }
    return m;
}
/* The pair rates of the read split. 0 = ok, 2 = no valid rates (the caller then runs the parent). max_stage is set by the caller. */
static inline int one_rs_rates_text(const char* lane, const char* stage, OnePairRates* r) {
    char* e = NULL;
    double os = 0.0;
    if (r == NULL || one_route_pairs_parse(lane, r) != 0) return 2;
    if (stage != NULL && *stage != '\0') {
        os = strtod(stage, &e);
        if (e == stage || *e != '\0' || os < 0) return 2;
    }
    r->o_stage = os;
    r->max_stage = 0;
    return one_pairs_ok(r) ? 0 : 2;
}
/* rev2: the STATE group pair_lane of a leg (joblib/STATE-PAIRLANE.txt). rates: the 7 numbers in the order of the row, printf %g, comma, no
 * spaces ("-" when there are none). source: profile = the rates came from the profile overlay (strata_one_apply sets the overlay only when the
 * OS has no variable); env = the OS environment (the user's setting wins over the row); none = no valid rates. One STATE line on stderr. */
static inline void one_rs_rates_text7(const OnePairRates* r, char* b, size_t cap) {
    if (r == NULL) { snprintf(b, cap, "-"); return; }
    snprintf(b, cap, "%g,%g,%g,%g,%g,%g,%g", r->t_link, r->r_link, r->t_card, r->o_cpu, r->r_cpu, r->t_row, r->disk);
}
static inline const char* one_rs_rates_source(int rc) {
    if (rc != 0) return "none";
#ifdef ONE_ROUTE_HAS_CORE
    return strata_one_ov_get("STRATA_ONE_PAIR_LANE") != NULL ? "profile" : "env";
#else
    return "env";
#endif
}
static inline void one_rs_state_line(const OnePairRates* r, const char* source) {
    char b[200];
    one_rs_rates_text7(r, b, sizeof b);
#ifdef ONE_ROUTE_HAS_STATE
    strata_one_state_group_via("pair_lane");   /* U-B3a-5 (E4): "via":"one", the word of the other lever groups */
    strata_one_state_str("pair_lane", "rates", b);
    strata_one_state_str("pair_lane", "source", source);
    strata_one_state_emit(stderr);
#else
    fprintf(stderr, "[one-core] STATE {\"v\":1,\"tp\":\"STATE\",\"n\":3,\"bad\":0,\"dropped\":0,\"g\":{\"pair_lane\":{\"via\":\"one\",\"rates\":\"%s\",\"source\":\"%s\"}}}\n", b, source);
#endif
    fflush(stderr);
}
static inline int one_rs_rate_row_name(const char* key, const char* field, char* out, size_t cap) {
    size_t pos = 0, i;
    const char* pfx = "pair.rate.k.";
    if (key == NULL || *key == '\0' || field == NULL || *field == '\0' || out == NULL || cap == 0) return -1;
    while (*pfx != '\0') { if (pos + 1 >= cap) return -1; out[pos++] = *pfx++; }
    for (i = 0; key[i] != '\0'; ++i) {
        const unsigned char ch = (unsigned char) key[i];
        const int ok = (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') ||
                       ch == '.' || ch == '-' || ch == '/';
        if (pos + 1 >= cap) return -1;
        out[pos++] = ok ? (char) ch : '_';
    }
    if (pos + 1 >= cap) return -1;
    out[pos++] = '.';
    while (*field != '\0') { if (pos + 1 >= cap) return -1; out[pos++] = *field++; }
    out[pos] = '\0';
    return 0;
}
static inline int one_rs_rates_from_facts(const strata_oc_facts* f, const char* rate_key, OnePairRates* r) {
    static const char* const kFields[6] = {"r_cpu", "o_cpu", "r_link", "o_stage", "t_card", "disk"};
    const char* rk;
    int got_any = 0, i;
    if (f == NULL || r == NULL) return 2;
    memset(r, 0, sizeof *r);
    {
        const char* lane = strata_oc_get(f, "pair.lane.row");
        const char* stage = strata_oc_get(f, "pair.route.o_stage_ms");
        if (lane != NULL && *lane != '\0') {
            if (one_rs_rates_text(lane, stage, r) == 0) got_any = 1;
        }
    }
    rk = (rate_key != NULL && *rate_key != '\0') ? rate_key : strata_oc_get(f, "pair.rate.key");
    if (rk != NULL && *rk != '\0') {
        double v[6] = {r->r_cpu, r->o_cpu, r->r_link, r->o_stage, r->t_card, r->disk};
        int all6 = 1;
        for (i = 0; i < 6; ++i) {
            char rname[256];
            if (one_rs_rate_row_name(rk, kFields[i], rname, sizeof rname) != 0 || !strata_oc_get_dbl(f, rname, &v[i])) {
                all6 = 0;
                break;
            }
        }
        if (all6) {
            r->r_cpu = v[0]; r->o_cpu = v[1]; r->r_link = v[2]; r->o_stage = v[3]; r->t_card = v[4]; r->disk = v[5];
            got_any = 1;
        }
    }
    return (got_any && one_pairs_ok(r)) ? 0 : 2;
}
static inline int one_rs_rates_env(OnePairRates* r) {
    const char* lane = one_rs_env("STRATA_ONE_PAIR_LANE");
    if (lane != NULL && *lane != '\0') {
        const int rc = one_rs_rates_text(lane, one_rs_env("STRATA_ONE_PAIR_STAGE"), r);
        if (rc != 0)
            fprintf(stderr, "[one-rs] STRATA_ONE_READ_SPLIT is on but STRATA_ONE_PAIR_LANE has no 7 valid rates: no split (the parent)\n");
        one_rs_state_line(rc == 0 ? r : NULL, one_rs_rates_source(rc));   /* rev2: the STATE line of the leg (switch on only) */
        return rc;
    }
    {
        const int rc = one_rs_rates_from_facts(strata_one_params_facts(), NULL, r);
        if (rc != 0)
            fprintf(stderr, "[one-rs] STRATA_ONE_READ_SPLIT is on but STRATA_ONE_PAIR_LANE has no 7 valid rates: no split (the parent)\n");
        one_rs_state_line(rc == 0 ? r : NULL, rc == 0 ? "facts" : "none");
        return rc;
    }
}
/* One (chunk, layer). n routed stream bodies: rows[i] picks (rows) of body i in the chunk, tier[i] 2 (RAM) or 3 (file), bytes the body size.
 * cpu[i] = 1: body i goes to the CPU lane, 0: it stays on the stream. *n_rows = the rows of the CPU bodies. The route of each candidate is
 * one_route_decide(ONE_ROUTE_AUTO) over the candidates (rows 1 to ent_cap); then the caps in index order. 0 = ok, 2 = refused (cpu all 0). */
static inline int one_rs_pick(const int* rows, const int* tier, long long bytes, int n, int ent_cap, int slot_cap, const OnePairRates* r,
                              unsigned char* cpu, int* n_rows) {
    OneColdPick* in;
    int* out;
    int* at;
    int i, m = 0, used = 0, rc;
    OnePairRates q;
    if (cpu == NULL || n_rows == NULL) return 2;
    *n_rows = 0;
    if (n < 0 || rows == NULL || tier == NULL || bytes <= 0 || ent_cap < 1 || slot_cap < 1 || !one_pairs_ok(r)) {
        for (i = 0; i < n; ++i) cpu[i] = 0;
        return 2;
    }
    for (i = 0; i < n; ++i) cpu[i] = 0;
    if (n == 0) return 0;
    in = (OneColdPick*)malloc(sizeof(OneColdPick) * (size_t)n);
    out = (int*)malloc(sizeof(int) * (size_t)n);
    at = (int*)malloc(sizeof(int) * (size_t)n);
    if (in == NULL || out == NULL || at == NULL) { free(in); free(out); free(at); return 2; }
    for (i = 0; i < n; ++i) {
        if (rows[i] < 1 || rows[i] > ent_cap || (tier[i] != 2 && tier[i] != 3)) continue;
        in[m].expert = i; in[m].picks = rows[i]; in[m].tier = tier[i]; in[m].bytes = bytes;
        at[m++] = i;
    }
    q = *r;
    q.max_stage = n;   /* the stream takes any number of bodies: the staging ring paces it, it does not refuse one */
    rc = m > 0 ? one_route_decide(ONE_ROUTE_AUTO, in, m, 1, &q, m, out) : 0;
    if (rc == 0)
        for (i = 0; i < m; ++i)
            if (out[i] == ONE_CPU && used + in[i].picks <= slot_cap) { cpu[at[i]] = 1; used += in[i].picks; }
    free(in); free(out); free(at);
    if (rc != 0) return 2;
    *n_rows = used;
    return 0;
}
/* The batch end of the stream with the CPU bodies out of it: the parent end i1, cut at the first item whose rows do not touch the rows of
 * the item before (a CPU body lay between them). gap(j) = 1 when items j - 1 and j are not side by side. With no CPU body gap() is
 * always 0 (the parent rule: "the slots between them have no rows"), so the result is i1. */
#ifdef __cplusplus
}
template <class Gap>
static inline size_t one_rs_cut(size_t i0, size_t i1, bool any, Gap gap) {
    if (!any) return i1;
    for (size_t j = i0 + 1; j < i1; ++j)
        if (gap(j)) return j;
    return i1;
}
/* No thread of its own (merge row M4, FABLE-ONE-LEVER-SET.md section 4): the site calls cpu_experts, which runs on the ONE lane pool
 * (core/one_lane_pool.hpp class Pool through the engine's run_nodes); the flow thread helps the pool and waits, as every lane call. */
#endif
#endif
