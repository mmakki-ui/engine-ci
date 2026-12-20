/* core/one_place.hpp - WP5 (29 Nov 2026). Place and lend: the load order, the profile reader, the route, the moved plan file.
 * Part A is plain C and C++ (gcc -x c -fsyntax-only passes). Part B is C++ only: the plan file cuda/ink_e2_plan.hpp, moved, made by
 * make_one_place.py from the base file (token edits listed there). The frozen declarations of WP0 (plan 2.1) stay as they were.
 * Return codes: 0 = ok, 2 = refused (the one-fault rule of WP2; the text is in `why`, ONE_WHY_BYTES bytes). */
#ifndef STRATA_ONE_PLACE_HPP
#define STRATA_ONE_PLACE_HPP
/* one/fold2e1: one load order entry (one_load_order), no model name in the code. */
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#ifdef __cplusplus
#include <cmath>
#endif
#include <string.h>
#include <stdint.h>
#include "one_lend.hpp"
#include "one_calib.hpp"   /* U-B3a-4 (B0-59): strata_oc_facts, the reserve and plan rows */
#if defined(__has_include)
#if __has_include("one_state.hpp")
#include "one_state.hpp"   /* one/route: the STATE group route (WP2); the tally of the route call */
#define ONE_ROUTE_HAS_STATE 1
#endif
#endif
#if defined(__has_include)
#if __has_include("one_core.hpp")
#include "one_core.hpp"   /* strata_one_env (the environment, then the profile overlay) */
#define ONE_ROUTE_HAS_CORE 1
#endif
#endif
#ifdef __cplusplus
extern "C" {
#endif

#define ONE_WHY_BYTES 160
#define ONE_PROFILE_EXTRA_ROWS 8      /* the DeepSeek profile holds the layers and at most 8 more rows (ds4_experts_rule.hpp:58) */
enum { ONE_PROFILE_AUTO = 0, ONE_PROFILE_HDR = 1, ONE_PROFILE_ROWS = 2 };

static inline void one_why(char* why, const char* text) {
    if (why != NULL) { strncpy(why, text, ONE_WHY_BYTES - 1); why[ONE_WHY_BYTES - 1] = '\0'; }
}

/* The DeepSeek size rule (ds4_experts_rule.hpp:59-63): rows of 4 x experts bytes, layers to layers + 8 rows. */
static inline int one_profile_fits(unsigned long long bytes, int layers, int experts) {
    if (layers <= 0 || experts <= 0) return 0;
    const unsigned long long row = 4ULL * (unsigned long long)experts;
    return bytes >= row * (unsigned long long)layers && bytes <= row * (unsigned long long)(layers + ONE_PROFILE_EXTRA_ROWS);
}

/* The profile reader. Two forms of file:
 *   INK: u32 layers, u32 experts, then layers x experts u64 picks (ink_e2.h:98-117; the texts of `why` are the old texts).
 *   DS : no header, u32 counts, one row of `experts` a layer, up to 8 more rows (ds4_experts_rule.hpp:53-63).
 * fmt AUTO takes INK when the header names this shape and the size is exact, else DS when the size fits, else it refuses.
 * picks[layers * experts] gets the counts (key = layer * experts + expert id). On a refusal picks is not changed. */
static inline int one_profile_read_fmt(const char* path, int layers, int experts, int fmt, unsigned long long* picks, char* why) {
    char msg[ONE_WHY_BYTES];
    FILE* f;
    long sz;
    uint32_t hdr[2] = {0, 0};
    int hdr_ok = 0;
    size_t i, n;
    unsigned long long need_hdr;
    if (path == NULL || picks == NULL) { one_why(why, "bad request: no path or no buffer"); return 2; }
    f = fopen(path, "rb");
    if (f == NULL) { one_why(why, "cannot open it"); return 2; }
    if (layers == 0 && experts == 0 && fmt == ONE_PROFILE_HDR) {   /* the parent: a header of 0 x 0 and no more bytes is a profile of no counts (true) */
        int zero = 0;
        if (fseek(f, 0, SEEK_END) == 0 && ftell(f) == 8 && fseek(f, 0, SEEK_SET) == 0 && fread(hdr, 4, 2, f) == 2) zero = (hdr[0] == 0 && hdr[1] == 0);
        fclose(f);
        if (zero) return 0;
        snprintf(msg, sizeof msg, "its header is not %d layers x %d experts", layers, experts);
        one_why(why, msg);
        return 2;
    }
    if (layers <= 0 || experts <= 0) {   /* the INK form says what the parent said: the header is not this shape */
        fclose(f);
        snprintf(msg, sizeof msg, fmt == ONE_PROFILE_HDR ? "its header is not %d layers x %d experts" : "bad request: a shape of 0 or less", layers, experts);
        one_why(why, msg);
        return 2;
    }
    if (fseek(f, 0, SEEK_END) != 0 || (sz = ftell(f)) < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        snprintf(msg, sizeof msg, fmt == ONE_PROFILE_HDR ? "its header is not %d layers x %d experts" : "cannot get its size", layers, experts);
        one_why(why, msg);
        return 2;
    }
    need_hdr = 8ULL + 8ULL * (unsigned long long)layers * (unsigned long long)experts;
    if (sz >= 8 && fread(hdr, 4, 2, f) == 2) hdr_ok = ((int)hdr[0] == layers && (int)hdr[1] == experts);
    if (fmt == ONE_PROFILE_HDR || (fmt == ONE_PROFILE_AUTO && hdr_ok && (unsigned long long)sz == need_hdr)) {
        if (!hdr_ok) {
            fclose(f);
            snprintf(msg, sizeof msg, "its header is not %d layers x %d experts", layers, experts);
            one_why(why, msg);
            return 2;
        }
        if ((unsigned long long)sz != need_hdr) { fclose(f); one_why(why, "its size is not 8 + 8 x layers x experts bytes"); return 2; }
        {
            unsigned long long* tmp = (unsigned long long*)malloc(8 * (size_t)layers * (size_t)experts);
            if (tmp == NULL) { fclose(f); one_why(why, "no memory"); return 2; }
            n = fread(tmp, 8, (size_t)layers * (size_t)experts, f);
            fclose(f);
            if (n != (size_t)layers * (size_t)experts) { free(tmp); one_why(why, "its size is not 8 + 8 x layers x experts bytes"); return 2; }
            memcpy(picks, tmp, 8 * n);
            free(tmp);
        }
        return 0;
    }
    if (!one_profile_fits((unsigned long long)sz, layers, experts)) {
        fclose(f);
        if (fmt == ONE_PROFILE_ROWS)
            snprintf(msg, sizeof msg, "its size %ld is not %d to %d rows of %d u32", sz, layers, layers + ONE_PROFILE_EXTRA_ROWS, experts);
        else
            snprintf(msg, sizeof msg, "its shape is not %d x %d (u32 header form or u32 rows form): %ld bytes", layers, experts, sz);
        one_why(why, msg);
        return 2;
    }
    {
        uint32_t* row = (uint32_t*)malloc(sizeof(uint32_t) * (size_t)layers * (size_t)experts);
        if (row == NULL) { fclose(f); one_why(why, "no memory"); return 2; }
        fseek(f, 0, SEEK_SET);
        n = fread(row, 4, (size_t)layers * (size_t)experts, f);
        fclose(f);
        if (n != (size_t)layers * (size_t)experts) { free(row); one_why(why, "a short read"); return 2; }
        for (i = 0; i < n; ++i) picks[i] = row[i];
        free(row);
    }
    return 0;
}
static inline int one_profile_read(const char* path, int layers, int experts, unsigned long long* picks, char* why) {
    return one_profile_read_fmt(path, layers, experts, ONE_PROFILE_AUTO, picks, why);
}
/* one/fold2e2: the rows form with the drafter rows (the form of one engine; the file has no header). picks holds (layers + extra_rows) rows of `experts` values.
 * Rule: a size outside layers .. layers + ONE_PROFILE_EXTRA_ROWS rows is refused (one_profile_read_fmt). The first `layers` rows are read. A file with exactly
 * layers + extra_rows rows gives the extra rows too. 0 = ok, 2 = refused (why). On a refusal picks may hold part of the rows: the caller does not use it. */
static inline int one_profile_read_rows(const char* path, int layers, int experts, int extra_rows, unsigned long long* picks, char* why) {
    FILE* f;
    long sz;
    uint32_t* row;
    size_t n, i, first, cnt;
    const int rc = one_profile_read_fmt(path, layers, experts, ONE_PROFILE_ROWS, picks, why);
    if (rc != 0 || extra_rows <= 0) return rc;
    f = fopen(path, "rb");
    if (f == NULL) { one_why(why, "cannot open it"); return 2; }
    if (fseek(f, 0, SEEK_END) != 0 || (sz = ftell(f)) < 0) { fclose(f); one_why(why, "cannot get its size"); return 2; }
    if ((unsigned long long)sz != 4ULL * (unsigned long long)experts * (unsigned long long)(layers + extra_rows)) { fclose(f); return 0; }
    first = (size_t)layers * (size_t)experts;
    cnt = (size_t)extra_rows * (size_t)experts;
    row = (uint32_t*)malloc(sizeof(uint32_t) * cnt);
    if (row == NULL) { fclose(f); one_why(why, "no memory"); return 2; }
    n = (fseek(f, (long)(4 * first), SEEK_SET) == 0) ? fread(row, 4, cnt, f) : 0;
    fclose(f);
    if (n != cnt) { free(row); one_why(why, "a short read"); return 2; }
    for (i = 0; i < cnt; ++i) picks[first + i] = row[i];
    free(row);
    return 0;
}

/* The sort of the cold order: ascending picks a byte (a before b when picks_a x bytes_b < picks_b x bytes_a, exact in 64 bits,
 * one_plan::cold_order in Part B); a stable merge sort over the keys base .. base + n - 1. bytes NULL = equal bytes. rev: a tie by the
 * higher key first (the one-row form: the card keeps the lower expert id). cls: NULL, or a class a key (index key - base): a lower class first
 * (one/fold2e1: the layers that run once a word before the loop core). out gets the keys. */
static inline void one_sort_keys_cls(const unsigned long long* picks, const long long* bytes, int n, int base, int rev, const unsigned char* cls, int* out) {
    int* tmp = (int*)malloc(sizeof(int) * (size_t)(n > 0 ? n : 1));
    int w, i, lo, mid, hi, a, b, k;
    for (i = 0; i < n; ++i) out[i] = rev ? base + n - 1 - i : base + i;
    if (tmp == NULL) return;
    for (w = 1; w < n; w *= 2) {
        for (lo = 0; lo < n; lo += 2 * w) {
            mid = lo + w < n ? lo + w : n;
            hi = lo + 2 * w < n ? lo + 2 * w : n;
            a = lo; b = mid; k = lo;
            while (a < mid && b < hi) {
                const int x = out[a], y = out[b];
                int take_right;
                if (cls != NULL && cls[x - base] != cls[y - base]) {
                    take_right = cls[y - base] < cls[x - base];
                } else {
                    const unsigned long long l = bytes ? picks[x] * (unsigned long long)bytes[y] : picks[x];
                    const unsigned long long r = bytes ? picks[y] * (unsigned long long)bytes[x] : picks[y];
                    take_right = r < l;   /* equal: the left one (stable) */
                }
                if (take_right) tmp[k++] = out[b++]; else tmp[k++] = out[a++];
            }
            while (a < mid) tmp[k++] = out[a++];
            while (b < hi) tmp[k++] = out[b++];
        }
        for (i = 0; i < n; ++i) out[i] = tmp[i];
    }
    free(tmp);
}
static inline void one_sort_keys(const unsigned long long* picks, const long long* bytes, int n, int base, int rev, int* out) {
    one_sort_keys_cls(picks, bytes, n, base, rev, NULL, out);
}

/* The policy of the load level (one entry, one/fold2e1). Scope GLOBAL: one order over all layers, and the plan moves experts in the run
 * (move 1). Scope LAYER: one order for each layer (the card holds the hottest of each layer), no move in the run. The tie is a data value.
 * key_class: NULL, or a class for each key (layer * experts + expert id) of the scope GLOBAL: a lower class first. */
enum { ONE_SCOPE_GLOBAL = 0, ONE_SCOPE_LAYER = 1 };
typedef struct { int scope; int tie_high_first; int move; const unsigned char* key_class; } OnePlacePolicy;
#define ONE_POLICY_GLOBAL_MOVE { ONE_SCOPE_GLOBAL, 0, 1, NULL }
#define ONE_POLICY_LAYER_FIXED { ONE_SCOPE_LAYER, 1, 0, NULL }
/* order_out[layers * experts]. GLOBAL: all keys, coldest first. LAYER: layer by layer, in each slice the keys of that layer, coldest
 * first (the first n_host keys of a slice leave the card). A body of 0 bytes or less: order_out[0] = -1 and the return is 2. */
static inline int one_load_order(const unsigned long long* picks, const long long* bytes, int layers, int experts, const OnePlacePolicy* pol, int* order_out) {
    int il;
    if (picks == NULL || order_out == NULL || pol == NULL || layers <= 0 || experts <= 0) return 2;
    if (pol->scope == ONE_SCOPE_GLOBAL) {
        const int n = layers * experts;
        int i;
        for (i = 0; i < n; ++i) if (bytes != NULL && bytes[i] <= 0) { order_out[0] = -1; return 2; }
        one_sort_keys_cls(picks, bytes, n, 0, pol->tie_high_first, pol->key_class, order_out);
        return 0;
    }
    for (il = 0; il < layers; ++il) {
        int e;
        if (bytes != NULL) for (e = 0; e < experts; ++e) if (bytes[il * experts + e] <= 0) { order_out[0] = -1; return 2; }
        one_sort_keys(picks, bytes ? bytes + il * experts : NULL, experts, il * experts, pol->tie_high_first, order_out + il * experts);
    }
    return 0;
}
/* The flat cold order (frozen declaration of WP0): out[0] = -1 when a body is 0 bytes or less (as cold_order returns no order). Both forms call one_load_order. */
static inline void one_cold_order_t(const unsigned long long* picks, const long long* bytes, int n, int tie_high_first, int* order_out) {
    OnePlacePolicy pol = ONE_POLICY_GLOBAL_MOVE;
    pol.tie_high_first = tie_high_first;
    (void) one_load_order(picks, bytes, 1, n, &pol, order_out);
}
static inline void one_cold_order(const unsigned long long* picks, const long long* bytes, int n, int* order_out) {
    one_cold_order_t(picks, bytes, n, 0, order_out);
}

/* The pool order of one layer (parent: stable sort, picks descending, a tie: the lower id first).
 * card_first[n] gets the expert ids, the card keeps the first ones. One call of the policy LAYER_FIXED on one row. */
static inline void one_pool_order_u32(const uint32_t* row, int n, int* card_first) {
    unsigned long long* w = (unsigned long long*)malloc(8 * (size_t)(n > 0 ? n : 1));
    int* cf = (int*)malloc(sizeof(int) * (size_t)(n > 0 ? n : 1));
    const OnePlacePolicy pol = ONE_POLICY_LAYER_FIXED;
    int i;
    if (w == NULL || cf == NULL) { free(w); free(cf); for (i = 0; i < n; ++i) card_first[i] = i; return; }
    for (i = 0; i < n; ++i) w[i] = row[i];
    if (one_load_order(w, NULL, 1, n, &pol, cf) != 0) for (i = 0; i < n; ++i) cf[i] = n - 1 - i;   /* cold first, a tie: the higher id first */
    for (i = 0; i < n; ++i) card_first[i] = cf[n - 1 - i];
    free(w); free(cf);
}

/* THE RAM STORE CAP and THE CARD ROOM. In ds4_model.cu, store_gb and store_gb_now call one_store_cap_gb.
 * load, alloc_chunks and place_experts call one_card_room_bytes. The limits come from data rows. Negative avail_gb means unknown. */
static inline double one_store_cap_gb(double avail_gb, double experts_gb, double floor_gb, double system_gb, double min_gb, double extra_gb) {
    const double cap = experts_gb > floor_gb ? experts_gb : floor_gb;     /* store_cap_gb(): max(48, the experts' bytes) */
    const double room = avail_gb < 0 ? 0.0 : avail_gb - system_gb - extra_gb;   /* free RAM less the system, less the context (left to right, as the parent) */
    return room >= min_gb ? (cap < room ? cap : room) : 0.0;
}
/* U-B3a-2 (B0-09, E4): the tallies of the STATE groups "place" (the plan calls) and "reserve" (the card room calls and the last reserve).
 * The first count puts one_place_state_sync on the sync list of core/one_state.hpp. No state header: no tally (the macros are empty). */
#ifdef ONE_ROUTE_HAS_STATE
typedef struct one_place_ct_t {
    long long plan_calls, plan_kvoc, plan_read, plan_move, plan_short, plan_back, plan_fixed, demote, promote;
    long long room_calls, reserve_last_b, room_last_b;
    long long res_calls, res_mib, res_s, res_ctx;   /* U-B3a-4: the last dynamic reserve (one_reserve_bytes) */
    char res_src[48];
    char res_kind_rows[STRATA_ONE_ST_V];
} one_place_ct_t;
STRATA_ONE_FN one_place_ct_t* one_place_ct(void) {
    static one_place_ct_t g;   /* zero at start */
    return &g;
}
/* The copy of the tallies into the table: place{via,calls,kvoc,read,move,short,back,fixed,demote,promote} and reserve{via,calls,reserve_mib,room_mib}. */
STRATA_ONE_FN void one_place_state_sync(void) {
    const one_place_ct_t* c = one_place_ct();
    if (c->plan_calls > 0) {
        strata_one_state_group_via("place");
        strata_one_state_num("place", "calls", c->plan_calls);
        strata_one_state_num("place", "kvoc", c->plan_kvoc);
        strata_one_state_num("place", "read", c->plan_read);
        strata_one_state_num("place", "move", c->plan_move);
        strata_one_state_num("place", "short", c->plan_short);
        strata_one_state_num("place", "back", c->plan_back);
        strata_one_state_num("place", "fixed", c->plan_fixed);
        strata_one_state_num("place", "demote", c->demote);
        strata_one_state_num("place", "promote", c->promote);
    }
    if (c->room_calls > 0) {
        strata_one_state_group_via("reserve");
        strata_one_state_num("reserve", "calls", c->room_calls);
        strata_one_state_num("reserve", "reserve_mib", c->reserve_last_b >> 20);
        strata_one_state_num("reserve", "room_mib", c->room_last_b >> 20);
    }
    if (c->res_calls > 0) {   /* U-B3a-4: reserve{via,src,reserve_mib,s,ctx[,kind_rows]} of the live rule */
        strata_one_state_group_via("reserve");
        strata_one_state_str("reserve", "src", c->res_src);
        strata_one_state_num("reserve", "reserve_mib", c->res_mib);
        strata_one_state_num("reserve", "s", c->res_s);
        strata_one_state_num("reserve", "ctx", c->res_ctx);
        if (c->res_kind_rows[0] != '\0') strata_one_state_str("reserve", "kind_rows", c->res_kind_rows);
    }
}
/* code: one_plan::Code (0 none, 1 read, 2 move, 3 short, 4 back, 5 fixed). */
STRATA_ONE_FN void one_place_note_plan(int kvoc, int code, int n_demote, int n_promote) {
    one_place_ct_t* c = one_place_ct();
    if (STRATA_ONE_CT_ADD(&c->plan_calls, 1) == 0) strata_one_sync_add(one_place_state_sync);   /* the list drops a second add of the same function */
    if (kvoc) STRATA_ONE_CT_ADD(&c->plan_kvoc, 1);
    if (code == 1) STRATA_ONE_CT_ADD(&c->plan_read, 1);
    else if (code == 2) STRATA_ONE_CT_ADD(&c->plan_move, 1);
    else if (code == 3) STRATA_ONE_CT_ADD(&c->plan_short, 1);
    else if (code == 4) STRATA_ONE_CT_ADD(&c->plan_back, 1);
    else if (code == 5) STRATA_ONE_CT_ADD(&c->plan_fixed, 1);
    STRATA_ONE_CT_ADD(&c->demote, n_demote);
    STRATA_ONE_CT_ADD(&c->promote, n_promote);
}
STRATA_ONE_FN void one_place_note_room(double reserve_b, double room_b) {
    one_place_ct_t* c = one_place_ct();
    if (STRATA_ONE_CT_ADD(&c->room_calls, 1) == 0) strata_one_sync_add(one_place_state_sync);
    c->reserve_last_b = (long long) reserve_b;   /* the last value only; a race between lane threads gives one of the two values */
    c->room_last_b = (long long) room_b;
}
STRATA_ONE_FN void one_place_note_reserve(const char* src, const char* kind_rows, long long mib, long long s, long long ctx) {
    one_place_ct_t* c = one_place_ct();
    if (STRATA_ONE_CT_ADD(&c->res_calls, 1) == 0) strata_one_sync_add(one_place_state_sync);
    c->res_mib = mib; c->res_s = s; c->res_ctx = ctx;   /* the last value only, as one_place_note_room */
    snprintf(c->res_src, sizeof c->res_src, "%s", src != NULL ? src : "none");
    snprintf(c->res_kind_rows, sizeof c->res_kind_rows, "%.*s", (int)(sizeof c->res_kind_rows - 1), kind_rows != NULL ? kind_rows : "");
}
#define ONE_PLACE_NOTE_PLAN(kvoc, code, nd, np) one_place_note_plan((kvoc), (code), (nd), (np))
#define ONE_PLACE_NOTE_ROOM(rb, room) one_place_note_room((rb), (room))
#define ONE_PLACE_NOTE_RESERVE(src, kind_rows, mib, s, ctx) one_place_note_reserve((src), (kind_rows), (mib), (s), (ctx))
#else
#define ONE_PLACE_NOTE_PLAN(kvoc, code, nd, np) ((void) 0)
#define ONE_PLACE_NOTE_ROOM(rb, room) ((void) 0)
#define ONE_PLACE_NOTE_RESERVE(src, kind_rows, mib, s, ctx) ((void) 0)
#endif

static inline double one_card_room_bytes(double free_b, double reserve_b, double extra_b, double share) {
    const double r = free_b - reserve_b - extra_b;                         /* the card's free bytes less the reserve, less the UMA extra */
    const double room = (r > 0 ? r : 0.0) * share;                          /* share = --vram-experts */
    ONE_PLACE_NOTE_ROOM(reserve_b, room);                                   /* U-B3a-2: the group "reserve" */
    return room;
}

/* U-B3a-4 (B0-59): the resolved facts of the last global resolve, a deep copy. The live readers (one_reserve_bytes, one_place_*) take it, so the reserve is
 * computed again at each call from the rows and never held in a static value. NULL before the first resolve. */
/* U-B3a-4c (RULING-B3A-GATE3.md 3a, gate run 3): ONE object for the whole program. A function-local static of a "static inline" function is one copy for each translation unit: the resolver
 * filled the copy of ink_main.cpp and the readers in the CUDA unit saw an empty copy ("[one-fault] one-place: missing or invalid pair.kv.grow_quantum_tokens"). Same form as strata_op_global
 * (one_params.hpp:56-65): "inline" in C++ (one symbol for the program), "static inline" in C. */
#ifdef __cplusplus
inline strata_oc_facts* strata_op_facts_snap(void) {
    static strata_oc_facts g;   /* zero: no facts */
    return &g;
}
#else
static inline strata_oc_facts* strata_op_facts_snap(void) {
    static strata_oc_facts g;   /* zero: no facts */
    return &g;
}
#endif
static inline void strata_op_facts_snap_set(const strata_oc_facts* src) {
    strata_oc_facts* g = strata_op_facts_snap();
    int i;
    strata_oc_facts_free(g);
    strata_oc_facts_init(g);
    for (i = 0; i < src->n; ++i) strata_oc_set(g, src->a[i].k, src->a[i].v);
}
static inline const strata_oc_facts* strata_one_params_facts(void) {
    const strata_oc_facts* g = strata_op_facts_snap();
    return g->n > 0 ? g : NULL;
}
/* U-ADAPT-CORE (ADAPT-AUDIT 3.4): the ONE reader of a policy row for the core. A row of the kept facts (pc.*, owner.*, m.*, pair.*) as a number.
 * 1 = the row is there and is a finite number, *out is set. 0 = no resolve yet, no row, or a text that is not a number, *out is not changed.
 * No default lives in the code: a part that needs a value reads its row; no row = the part is off or it refuses, and it says so. */
static inline int one_row_num_from(const strata_oc_facts* f, const char* key, double* out) {
    double d = 0.0;
    if (f == NULL || key == NULL || !strata_oc_get_dbl(f, key, &d) || !(d - d == 0.0)) return 0;
    *out = d;
    return 1;
}
static inline int one_row_num(const char* key, double* out) {
    return one_row_num_from(strata_one_params_facts(), key, out);
}
/* The row as a number, 0.0 when it is not there ("not set" or "off" for the part that reads it: the rule of one_main.cpp). */
static inline double one_row(const char* key) {
    double d = 0.0;
    return one_row_num(key, &d) ? d : 0.0;
}

/* ---- U-B3a-4 (B0-59, DYNRES-DESIGN.md 2.1-2.2): the dynamic card reserve, reserve = f(N, C, pc, model). Plain C. No model constant, no MiB constant:
 * every number is a data row of the PC file (pc.gpu.*), the model facts (m.reserve.*) or the pair file (pair.reserve.*).
 * Return codes of every function here: 0 = a value, 1 = no data and no hard lane (the caller keeps the parent), -1 = a fault (one "[one-fault]" line; the caller exits 2).
 * The hard lane (one_place_hard): STRATA_ONE_STRICT=1 or STRATA_ONE_LANE=auto. */
static inline int one_place_hard(void) {
#ifdef ONE_ROUTE_HAS_CORE
    const char* v = strata_one_env("STRATA_ONE_STRICT");
    const char* l = strata_one_env("STRATA_ONE_LANE");
    return (v != NULL && strcmp(v, "1") == 0) || (l != NULL && strcmp(l, "auto") == 0);
#else
    return 0;
#endif
}
static inline void one_place_fault_row(FILE* log, const char* key) {
    if (log != NULL) fprintf(log, "[one-fault] one-place: missing or invalid %s: stop (exit 2)\n", key);
}
/* One whole number in lo..hi: the user name first (environment, overlay, build row), then the data row `fact_key` of the facts. A name or a row that is set
 * and bad is a fault at once. Both unset: -1 on the hard lane, else 1. */
static inline int one_place_int_row(const strata_oc_facts* f, const char* env_key, const char* fact_key, long lo, long hi, int* out, FILE* log) {
    const char* t = NULL;
    char* end = NULL;
    long v;
#ifdef ONE_ROUTE_HAS_CORE
    t = strata_one_env(env_key);
#ifdef ONE_ROUTE_HAS_STATE
    strata_one_read_note(env_key);
#endif
#endif
    if (t == NULL && f != NULL) t = strata_oc_get(f, fact_key);
    if (t == NULL || *t == '\0') {
        if (!one_place_hard()) return 1;
        one_place_fault_row(log, fact_key);
        return -1;
    }
    v = strtol(t, &end, 10);
    if (end == t || *end != '\0' || v < lo || v > hi) {
        one_place_fault_row(log, fact_key);
        return -1;
    }
    *out = (int) v;
    return 0;
}
static inline int one_place_align_tokens(const strata_oc_facts* f, int* out, FILE* log) { return one_place_int_row(f, "STRATA_ONE_E2_ALIGN_TOKENS", "pair.kv.align_tokens", 1, 65536, out, log); }
static inline int one_place_reserve_tokens(const strata_oc_facts* f, int* out, FILE* log) { return one_place_int_row(f, "STRATA_ONE_E2_RESERVE_TOKENS", "pair.kv.reserve_tokens", 0, 1048576, out, log); }
static inline int one_place_grow_quantum(const strata_oc_facts* f, int* out, FILE* log) { return one_place_int_row(f, "STRATA_ONE_E2_GROW_QUANTUM", "pair.kv.grow_quantum_tokens", 1, 1048576, out, log); }
static inline int one_place_read_m(const strata_oc_facts* f, int* out, FILE* log) { return one_place_int_row(f, "STRATA_ONE_E2_READ_M", "pair.kv.read_m_max", 1, 127, out, log); }
static inline int one_place_drafter_step(const strata_oc_facts* f, int* out, FILE* log) { return one_place_int_row(f, "STRATA_ONE_E2_DRAFTER_STEP", "m.drafter.kv_step_tokens", 1, 1048576, out, log); }

/* The rows of the dynamic rule (DYNRES-DESIGN.md 2.1). */
typedef struct {
    double base, slot, cap_slots, ctx_tok, ctx_step, swap_guard, mod_floor;   /* pair.reserve.* */
    double t1_stage, move_kb, dr_slot, dr_kv_step;                            /* m.reserve.* */
    double gran;                                                              /* pc.gpu.alloc_gran_mib */
    char kind_rows[160];                                                      /* comma-separated winning kind keys (matches STRATA_ONE_ST_V) */
} one_reserve_rows;
static inline void one_place_append_key(char* dst, size_t cap, const char* key) {
    size_t cur, kl;
    if (dst == NULL || cap == 0 || key == NULL || *key == '\0') return;
    cur = strlen(dst);
    kl = strlen(key);
    if (cur > 0) {
        if (cur + 1 + kl >= cap) return;
        dst[cur++] = ',';
    } else if (kl >= cap) {
        return;
    }
    memcpy(dst + cur, key, kl + 1);
}
static inline int one_res_row(const strata_oc_facts* f, const char* k, double lo, double hi, double* out, FILE* log) {
    double v = 0.0;
    if (!strata_oc_get_dbl(f, k, &v) || v < lo || v > hi) { one_place_fault_row(log, k); return -1; }
    *out = v;
    return 0;
}
static inline int one_res_row_dr(const strata_oc_facts* f, const char* k, double lo, double hi, double* out, char* kind_rows, size_t kind_cap, FILE* log) {
    double v = 0.0;
    char used[128];
    const int r = strata_oc_get_dbl_for_drafter(f, k, &v, used, sizeof used);
    if (r <= 0 || v < lo || v > hi) { one_place_fault_row(log, used[0] != '\0' ? used : k); return -1; }
    *out = v;
    if (strcmp(used, k) != 0) one_place_append_key(kind_rows, kind_cap, used);
    return 0;
}
/* 1: no pair.reserve.base_mib (the rule is not dynamic: the caller goes to the scalar row). 0: all rows read. -1: a row is missing, negative, not finite or above 1 TiB (a line for each). */
static inline int one_reserve_rows_load(const strata_oc_facts* f, one_reserve_rows* r, FILE* log) {
    int bad = 0;
    double boot = 0.0;
    double dummy = 0.0;
    if (r != NULL) memset(r, 0, sizeof *r);
    if (f == NULL || strata_oc_get_dbl_for_drafter(f, "pair.reserve.base_mib", &dummy, NULL, 0) == 0) return 1;
    bad |= one_res_row_dr(f, "pair.reserve.base_mib", 0.0, 1048576.0, &r->base, r->kind_rows, sizeof r->kind_rows, log) != 0;
    bad |= one_res_row_dr(f, "pair.reserve.slot_mib", 0.0, 1048576.0, &r->slot, r->kind_rows, sizeof r->kind_rows, log) != 0;
    bad |= one_res_row_dr(f, "pair.reserve.graph_cap_slots", 1.0, 4096.0, &r->cap_slots, r->kind_rows, sizeof r->kind_rows, log) != 0;
    bad |= one_res_row_dr(f, "pair.reserve.ctx_base_tok", 1.0, 1073741824.0, &r->ctx_tok, r->kind_rows, sizeof r->kind_rows, log) != 0;
    bad |= one_res_row_dr(f, "pair.reserve.ctx_step_mib", 0.0, 1048576.0, &r->ctx_step, r->kind_rows, sizeof r->kind_rows, log) != 0;
    bad |= one_res_row_dr(f, "pair.reserve.swap_guard_mib", 0.0, 1048576.0, &r->swap_guard, r->kind_rows, sizeof r->kind_rows, log) != 0;
    bad |= one_res_row_dr(f, "m.reserve.t1_stage_mib", 0.0, 1048576.0, &r->t1_stage, r->kind_rows, sizeof r->kind_rows, log) != 0;
    bad |= one_res_row_dr(f, "m.reserve.kv_move_visit_kb", 0.0, 1048576.0, &r->move_kb, r->kind_rows, sizeof r->kind_rows, log) != 0;
    bad |= one_res_row_dr(f, "m.reserve.drafter_slot_mib", 0.0, 1048576.0, &r->dr_slot, r->kind_rows, sizeof r->kind_rows, log) != 0;
    bad |= one_res_row_dr(f, "m.reserve.drafter_kv_step_mib", 0.0, 1048576.0, &r->dr_kv_step, r->kind_rows, sizeof r->kind_rows, log) != 0;
    bad |= one_res_row(f, "pc.gpu.alloc_gran_mib", 1.0, 4096.0, &r->gran, log) != 0;
    if (strata_oc_get_dbl_for_drafter(f, "pair.reserve.base_mib_mod_floor", &dummy, NULL, 0) != 0) {
        bad |= one_res_row_dr(f, "pair.reserve.base_mib_mod_floor", 0.0, 1048576.0, &r->mod_floor, r->kind_rows, sizeof r->kind_rows, log) != 0;
    } else {   /* the data default of the design: min(base_mib, pc.gpu.reserve_boot_mib); no boot row = base_mib */
        r->mod_floor = r->base;
        if (strata_oc_get_dbl(f, "pc.gpu.reserve_boot_mib", &boot) && boot >= 0.0 && boot < r->mod_floor) r->mod_floor = boot;
    }
    return bad ? -1 : 0;
}
/* The closed form (DYNRES-DESIGN.md 2.2) in MiB, rounded up to the allocation quantum. S_cap 0 = no cap of the card slots. */
static inline double one_reserve_calc(const one_reserve_rows* r, int N, long long C_max, long long C_alloc, int I_t1, int I_grow, int I_swap, int S_cap) {
    int S = N < 1 ? 1 : N;
    double s_eff, g, mv, steps, raw;
    if (S_cap > 0 && S > S_cap) S = S_cap;
    s_eff = (double) S < r->cap_slots ? (double) S : r->cap_slots;
    g = r->base + (s_eff - 1.0) * r->slot;
    mv = r->mod_floor + fmax((double) S * (double) (C_alloc < 0 ? 0 : C_alloc) * r->move_kb / 1024.0, r->dr_kv_step);
    steps = ceil(fmax(0.0, (double) C_max - r->ctx_tok) / r->ctx_tok);
    raw = fmax(g, I_grow ? mv : 0.0) + (double) (S - 1) * r->dr_slot + (I_t1 ? r->t1_stage : 0.0) + steps * r->ctx_step + (I_swap ? r->swap_guard : 0.0);
    return ceil(raw / r->gran - 1e-9) * r->gran;
}
/* The card reserve now, in bytes, and where it came from (*out_src). Order (DYNRES-DESIGN.md 2.1): (1) the user environment STRATA_ONE_RESERVE_MIB
 * (the OS environment only; whole MiB 1..1048576; "user"); (2) the dynamic rule when pair.reserve.base_mib exists ("auto:pair.reserve.dyn"); (3) the scalar row
 * pair.reserve_mib ("auto:pair.reserve_mib"); (4) pc.gpu.reserve_boot_mib ("auto:pc.gpu.reserve_boot_mib"); else 1 and *out_src = "none".
 * N: the open sessions. C_max: the highest context of an active slot in tokens. C_alloc: the card KV tokens a slot has now. I_t1, I_grow, I_swap: the flags of the design.
 * S_cap: the card slots of the engine (0 = none). The function reads the rows each time it is called: no static value, so a change of (N, C) changes the answer at once. */
static inline int one_reserve_bytes(const strata_oc_facts* f, int N, long long C_max, long long C_alloc, int I_t1, int I_grow, int I_swap, int S_cap,
                                    long long* out_bytes, const char** out_src, FILE* log) {
    one_reserve_rows rr;
    double v = 0.0;
    int rc, S = N < 1 ? 1 : N;
    const char* u = NULL;
    memset(&rr, 0, sizeof rr);
    if (S_cap > 0 && S > S_cap) S = S_cap;
#ifdef ONE_ROUTE_HAS_CORE
    u = strata_one_env_os("STRATA_ONE_RESERVE_MIB");
#endif
    if (u != NULL) {
        char* end = NULL;
        const long n = strtol(u, &end, 10);
        if (end == u || *end != '\0' || n < 1 || n > 1048576) { one_place_fault_row(log, "STRATA_ONE_RESERVE_MIB"); return -1; }
        *out_bytes = (long long) n << 20; *out_src = "user";
        ONE_PLACE_NOTE_RESERVE(*out_src, "", n, S, C_max);
        return 0;
    }
    rc = one_reserve_rows_load(f, &rr, log);
    if (rc < 0) return -1;
    if (rc == 0) {
        v = one_reserve_calc(&rr, N, C_max, C_alloc, I_t1, I_grow, I_swap, S_cap);
        if (v < 0.0 || v > 1048576.0) { one_place_fault_row(log, "pair.reserve.base_mib"); return -1; }
        *out_bytes = (long long) v << 20; *out_src = "auto:pair.reserve.dyn";
    } else if (f != NULL && strata_oc_get_dbl(f, "pair.reserve_mib", &v) && v > 0.0) {
        *out_bytes = (long long) v << 20; *out_src = "auto:pair.reserve_mib";
    } else if (f != NULL && strata_oc_get_dbl(f, "pc.gpu.reserve_boot_mib", &v) && v > 0.0) {
        *out_bytes = (long long) v << 20; *out_src = "auto:pc.gpu.reserve_boot_mib";
    } else {
        *out_bytes = 0; *out_src = "none";
        return 1;
    }
    ONE_PLACE_NOTE_RESERVE(*out_src, rc == 0 ? rr.kind_rows : "", *out_bytes >> 20, S, C_max);
    return 0;
}
/* The card reserve for a site that holds its own parent value (legacy_b, bytes). The dynamic rule, when its rows exist, gives its value; else legacy_b, unchanged.
 * A fault of the rows stops the process (exit 2): the line is already printed. */
static inline double one_reserve_or(const strata_oc_facts* f, double legacy_b) {
    long long b = 0;
    const char* src = NULL;
    const int rc = one_reserve_bytes(f, 1, 0, 0, 0, 0, 0, 0, &b, &src, stderr);
    if (rc < 0) exit(2);
    return (rc == 0 && src != NULL && strcmp(src, "auto:pair.reserve.dyn") == 0) ? (double) b : legacy_b;
}
/* The same with the facts of the last global resolve: the form of an engine site that has no facts of its own. */
static inline double one_reserve_or_snap(double legacy_b) { return one_reserve_or(strata_one_params_facts(), legacy_b); }

/* The granule of the slab cut and of the ship estimate (the row pc.gpu.slab_gran_mib of the PC data), in bytes. Fix of U-B3a-4 (review, MAJOR 4), corrected by U-B3a-4e (RULING-B3A-GATE4.md 2.2):
 * two facts had one row. pc.gpu.alloc_gran_mib is the rounding quantum of the reserve sum (8 MiB, one_reserve_calc) and stays there only. The slab cut has its own fact: the 2 MiB granule of r1j
 * (kAllocGran below, the same value as the parent), so the slab placement and the keys of record do not change.
 * 0: the dynamic rule is on (pair.reserve.base_mib exists) and the row is read into *out_bytes. 1: the rule is off (no pair.reserve.base_mib): no data, the caller keeps the
 * parent granule (one_plan::kAllocGran). -1: the rule is on and the row is missing or invalid: one [one-fault] line, the caller exits 2. There is no fallback to pc.gpu.alloc_gran_mib. Reads the rows at each call. */
static inline int one_place_slab_gran_bytes(const strata_oc_facts* f, long long* out_bytes, FILE* log) {
    double g = 0.0;
    if (f == NULL || strata_oc_get(f, "pair.reserve.base_mib") == NULL) return 1;
    if (one_res_row(f, "pc.gpu.slab_gran_mib", 1.0, 4096.0, &g, log) != 0) return -1;
    *out_bytes = (long long) g << 20;
    return 0;
}
/* The rows of d_logits for S sessions (fix of U-B3a-4, review MAJOR 2; DESIGN-QWEN4.md:263): m.reserve.m_solo for S = 1, m.reserve.m_forest_cap for S > 1 (whole rows, 1..4096).
 * 0: the rows are in *out_rows. 1: the dynamic rule is off (no pair.reserve.base_mib): no pre-size. -1: the rule is on and the row is missing or invalid: one [one-fault] line, the caller exits 2. */
static inline int one_place_logit_rows(const strata_oc_facts* f, int S, int* out_rows, FILE* log) {
    double v = 0.0;
    if (f == NULL || strata_oc_get(f, "pair.reserve.base_mib") == NULL) return 1;
    if (one_res_row(f, S > 1 ? "m.reserve.m_forest_cap" : "m.reserve.m_solo", 1.0, 4096.0, &v, log) != 0) return -1;
    *out_rows = (int) v;
    return 0;
}

/* THE ROUTE (FAEP 3.3 level R). The cost form IS the DeepSeek split time (tag ds-stream-lane-14dec, its stream lane file): the CPU lane pays o_cpu ONCE when it has an
 * expert, the stage lane pays o_stage ONCE when it has one, the card work is added after the slower lane, and at most max_stage experts
 * are staged (the slots, the same file). Times in ms, rates in bytes a ms.
 *   CPU  expert: c = b / r_cpu + (p - 1) x t_row            (+ disk for tier 3)
 *   STAGE expert: lane b / r_link (tier 3: disk + lane / 3), card work p x t_card
 *   LINK expert (tier 1 only): card work p x t_link, on no lane   [U: not in the DeepSeek split; the Inkling2 tier-1 read, FAEP 3.3]
 *   time = max(sum CPU + o_cpu, sum STAGE lane + o_stage) + card work.
 * Exact search for up to 12 experts (a tie: fewer experts off the CPU, then the lower code, as the DeepSeek split). The route uses it for
 * n <= 8. For n > 8 it uses one_route_greedy (the k experts of the highest CPU cost to the card, the best k, then one-expert changes) [U]: the gap to the exact best is measured by
 * the self-test. phase_rows is only checked (>= 1): it is not in the cost, the picks p already hold the rows of the phase. */
enum { ONE_LINK = 0, ONE_STAGE = 1, ONE_CPU = 2 };
typedef struct OneColdPick { int expert; int picks; int tier; long long bytes; } OneColdPick;   /* named tag: nvcc 13.0 stops with an internal error for an unnamed typedef struct in std::vector (qwen4_moe_mover.hpp) */
typedef struct OnePairRates { double t_link, r_link, t_card, o_cpu, r_cpu, t_row, disk, o_stage; int max_stage; double r_inpl, o_sync; double par_h, k_card; int nvis; } OnePairRates;   /* named tag: nvcc 13.0 stops with an internal error for an unnamed typedef struct in std::vector (qwen4_family_exp.hpp layer_rates; e2/NVCC-NAMED.sh). one/ink7b1: r_inpl = bytes a ms of the in-place read of a tier-1 expert (0 = no record: the old LINK cost p x t_link); o_sync = ms of a visit that leaves the CUDA graph (0 = no record). Both come from the row STRATA_ONE_PAIR_INPL; the 7 number row leaves them 0. one/routepar: par_h, k_card, nvis = the PAR form (section below); 0 = the old serial form */

static inline int one_finite(double x) {
#ifdef __cplusplus
    return std::isfinite(x) ? 1 : 0;
#else
    return isfinite(x) != 0;
#endif
}

static inline int one_pairs_ok(const OnePairRates* r) {
    return r != NULL && one_finite(r->t_link) && one_finite(r->r_link) && one_finite(r->t_card) && one_finite(r->o_cpu) &&
           one_finite(r->r_cpu) && one_finite(r->t_row) && one_finite(r->disk) && one_finite(r->o_stage) &&
           r->t_link > 0 && r->r_link > 0 && r->t_card >= 0 && r->o_cpu >= 0 && r->r_cpu > 0 && r->t_row >= 0 &&
           r->disk >= 0 && r->o_stage >= 0 && r->max_stage >= 0;
}
static inline double one_route_cpu_ms(const OneColdPick* c, const OnePairRates* r) {
    return (double)c->bytes / r->r_cpu + (double)(c->picks - 1) * r->t_row + (c->tier >= 3 ? r->disk : 0.0);
}
static inline double one_route_lane_ms(const OneColdPick* c, const OnePairRates* r) {   /* the stage lane of one STAGE expert */
    const double l = (double)c->bytes / r->r_link;
    return c->tier >= 3 ? r->disk + l / 3.0 : l;
}
/* one/ink7b1: the card work of a LINK expert. Tier 1 with a record of r_inpl: the body is read one time (bytes / r_inpl) and each pick costs t_card, as a STAGE expert. Else the old form p x t_link. */
static inline double one_route_link_ms(const OneColdPick* c, const OnePairRates* r) {
    return (c->tier == 1 && r->r_inpl > 0) ? (double)c->bytes / r->r_inpl + (double)c->picks * r->t_card : (double)c->picks * r->t_link;
}
static inline double one_route_time_ms(const OneColdPick* in, int n, const OnePairRates* r, const int* route) {
    double cpu = 0, lane = 0, card = 0;
    int i, ncpu = 0, nst = 0;
    for (i = 0; i < n; ++i) {
        if (route[i] == ONE_CPU) { cpu += one_route_cpu_ms(&in[i], r); ++ncpu; }
        else if (route[i] == ONE_STAGE) { lane += one_route_lane_ms(&in[i], r); card += (double)in[i].picks * r->t_card; ++nst; }
        else card += one_route_link_ms(&in[i], r);   /* one/ink7b1 */
    }
    if (ncpu > 0) cpu += r->o_cpu;
    if (nst > 0) lane += r->o_stage;
    return (cpu > lane ? cpu : lane) + card;
}
static inline int one_route_check(const OneColdPick* in, int n, int phase_rows, const OnePairRates* r, int* out) {
    int i;
    if (in == NULL || out == NULL || n < 0 || phase_rows < 1 || !one_pairs_ok(r)) return 2;
    for (i = 0; i < n; ++i) { out[i] = ONE_CPU; if (in[i].picks < 1 || in[i].bytes <= 0 || in[i].tier < 1 || in[i].tier > 3) return 2; }
    return 0;
}
static inline int one_route_digit(int d) { return d == 0 ? ONE_CPU : (d == 1 ? ONE_STAGE : ONE_LINK); }
static inline int one_route_exact(const OneColdPick* in, int n, int phase_rows, const OnePairRates* r, int* out) {
    int dig[12][3], nd[12], pos[12], cur[12], bcur[12];
    int i, best_off = 0;
    double best = -1.0;
    if (one_route_check(in, n, phase_rows, r, out) != 0 || n > 12) return 2;
    if (n == 0) return 0;
    for (i = 0; i < n; ++i) {
        nd[i] = 0;
        dig[i][nd[i]++] = 0;                              /* digit 0 CPU */
        if (r->max_stage > 0) dig[i][nd[i]++] = 1;        /* digit 1 STAGE */
        if (in[i].tier == 1) dig[i][nd[i]++] = 2;         /* digit 2 LINK */
        pos[i] = 0;
        bcur[i] = ONE_CPU;
    }
    for (;;) {
        int off = 0, nst = 0, k = 0;
        for (i = 0; i < n; ++i) {
            cur[i] = one_route_digit(dig[i][pos[i]]);
            if (cur[i] != ONE_CPU) ++off;
            if (cur[i] == ONE_STAGE) ++nst;
        }
        if (nst <= r->max_stage) {
            const double t = one_route_time_ms(in, n, r, cur);
            if (best < 0 || t < best - 1e-9 || (t <= best + 1e-9 && off < best_off)) {
                best = t; best_off = off;
                for (i = 0; i < n; ++i) bcur[i] = cur[i];
            }
        }
        while (k < n && ++pos[k] == nd[k]) { pos[k] = 0; ++k; }
        if (k == n) break;
    }
    for (i = 0; i < n; ++i) out[i] = bcur[i];
    return 0;
}
static inline int one_route_greedy(const OneColdPick* in, int n, int phase_rows, const OnePairRates* r, int* out) {
    int* idx;
    int* cur;
    int i, j, k, best_k = 0, best_off = 0, pass;
    double best = -1.0;
    if (one_route_check(in, n, phase_rows, r, out) != 0) return 2;
    if (n == 0) return 0;
    idx = (int*)malloc(sizeof(int) * (size_t)n);
    cur = (int*)malloc(sizeof(int) * (size_t)n);
    if (idx == NULL || cur == NULL) { free(idx); free(cur); return 2; }
    for (i = 0; i < n; ++i) idx[i] = i;
    for (i = 1; i < n; ++i) {   /* insertion sort: CPU cost descending (the relief of the CPU lane), then expert id ascending, then position (stable) */
        const int v = idx[i];
        for (j = i - 1; j >= 0; --j) {
            const OneColdPick* a = &in[idx[j]]; const OneColdPick* b = &in[v];
            const double ca = one_route_cpu_ms(a, r), cb = one_route_cpu_ms(b, r);
            if (ca > cb || (ca == cb && a->expert <= b->expert)) break;
            idx[j + 1] = idx[j];
        }
        idx[j + 1] = v;
    }
    for (pass = 0; pass < 2; ++pass) {   /* pass 0: find the best k; pass 1: write the route of it */
        for (k = pass ? best_k : 0; k <= (pass ? best_k : n); ++k) {
            double t;
            int nst = 0, off = 0;
            for (i = 0; i < n; ++i) cur[i] = ONE_CPU;
            for (j = 0; j < k; ++j) {
                const OneColdPick* p = &in[idx[j]];
                const double link = one_route_link_ms(p, r), stage = one_route_lane_ms(p, r) + (double)p->picks * r->t_card;   /* one/ink7b1 */
                int want = (p->tier == 1 && link <= stage) ? ONE_LINK : ONE_STAGE;
                if (want == ONE_STAGE && nst >= r->max_stage) want = p->tier == 1 ? ONE_LINK : ONE_CPU;
                if (want == ONE_STAGE) ++nst;
                if (want != ONE_CPU) ++off;
                cur[idx[j]] = want;
            }
            t = one_route_time_ms(in, n, r, cur);
            if (!pass && (best < 0 || t < best - 1e-9 || (t <= best + 1e-9 && off < best_off))) { best = t; best_k = k; best_off = off; }
            if (pass) for (i = 0; i < n; ++i) out[i] = cur[i];
        }
    }
    {   /* then one-expert changes while the time falls (deterministic: expert order, then CPU, STAGE, LINK; at most 8 rounds) */
        int improved = 1, rounds = 0;
        double t0 = one_route_time_ms(in, n, r, out);
        while (improved && rounds++ < 8) {
            improved = 0;
            for (i = 0; i < n; ++i) {
                int d, keep = out[i];
                for (d = 0; d < 3; ++d) {
                    const int cand = one_route_digit(d);
                    int nst = 0, q;
                    if (cand == keep || (cand == ONE_LINK && in[i].tier != 1)) continue;
                    out[i] = cand;
                    for (q = 0; q < n; ++q) if (out[q] == ONE_STAGE) ++nst;
                    if (nst <= r->max_stage) {
                        const double t = one_route_time_ms(in, n, r, out);
                        if (t < t0 - 1e-9) { t0 = t; keep = cand; improved = 1; continue; }
                    }
                    out[i] = keep;
                }
                out[i] = keep;
            }
        }
    }
    free(idx); free(cur);
    return 0;
}
static inline int one_route(const OneColdPick* in, int n, int phase_rows, const OnePairRates* r, int* out) {
    return n <= 8 ? one_route_exact(in, n, phase_rows, r, out) : one_route_greedy(in, n, phase_rows, r, out);
}

/* ==== ONE ROUTE, PAR FORM (one/routepar; FABLE-PLAN-2040.md 16.11 item 1; desk, not built). The lane runs BESIDE the card, so the time of a step is not the sum of the lane and the card.
 * Source of the form: the forced legs lv-cpu-n2, lv-cpu-64k, lv-cpu-128k against the link legs (EXIT/route-par/fit_route_par.py). Tier-1 candidates only. Times in ms.
 *   k_card = the card time of the step with no off-card work (the engine takes it from the step timer; data of the legs: N2 30.0, 64K 35.2, 128K 94.7).
 *   LINK  expert: card time b / r_inpl + p x t_card (one_route_link_ms).
 *   CPU   experts (set C, ncpu > 0): the lane time L = nvis x o_cpu + sum (b / r_cpu + (p - 1) x t_row), the exit cost o_sync (a step that leaves the CUDA graph: ms a STEP, measured 4.62),
 *         the shown part of the lane max(0, L - par_h x k_card) (the lane hides behind par_h of the card time; measured 0.468 at 128K, at least 0.100 at 64K).
 *   time = k_card + sum LINK card time + (ncpu > 0 ? o_sync + max(0, L - par_h x k_card) : 0).
 * This is the MODEL (time of a step for a given route). It is NOT a per-step rule: the engine uses it only through one_route_table (below), at a plan event.
 * Data in the rates: par_h (> 0), k_card (> 0), nvis (visits of the step with CPU experts). o_sync is the field of the INPL row: its value must be the
 * step cost 4.62, not the probe value 0.0076 (that probe measured one stream sync, not the loss of the CUDA graph). */
static inline double one_route_par_time_ms(const OneColdPick* in, int n, const OnePairRates* r, const int* route) {
    double card = r->k_card, lane = 0.0;
    int i, ncpu = 0;
    for (i = 0; i < n; ++i) {
        if (route[i] == ONE_CPU) { lane += (double)in[i].bytes / r->r_cpu + (double)(in[i].picks - 1) * r->t_row; ++ncpu; }
        else card += one_route_link_ms(&in[i], r);
    }
    if (ncpu == 0) return card;
    lane += (double)(r->nvis > 0 ? r->nvis : 1) * r->o_cpu;
    { const double shown = lane - r->par_h * r->k_card; return card + r->o_sync + (shown > 0.0 ? shown : 0.0); }
}
/* THE STATIC ROUTE TABLE (one/routepar, FABLE-PLAN-2040.md 16.12). It is made at a placement plan event, never in a step: it reads the plan and the profile, not the picks, the rows or the sessions of a step,
 * so each expert has ONE route between two plan events and two runs give the same routes (the identity rule of ink7c1). The model is the PAR form above.
 * Input: n off-card tier-1 experts of the plan (layer < 64, expert, picks = EXPECTED picks a step from the pick profile, bytes), the rates (r_inpl, t_card, o_cpu, r_cpu, t_row, o_sync, par_h),
 * k_card = the card time of a step of the context class (ms, data), noise_ms = the noise unit in ms (the engine gives noise_frac x k_card; noise_frac is data).
 * q = 1 - exp(-picks) is the chance that an expert is picked in a step; link time of an expert = q x b / r_inpl + picks x t_card; lane time = q x b / r_cpu + (picks - q) x t_row.
 * Rule: put the experts on the CPU in the fixed order (picks, highest first; a tie: the lower layer, then the lower expert) while the expected lane time (with o_cpu for each layer that has a CPU pick,
 * the expected count of such visits) stays at or below par_h x k_card. If (the link time of that set) - o_sync is not more than noise_ms: all link. out[i] = ONE_CPU or ONE_LINK. 0 = ok, 2 = refused (no valid data). */
typedef struct OneTablePick { int layer; int expert; double picks; long long bytes; } OneTablePick;   /* named tag: an unnamed typedef struct in std::vector (ink_hybrid.cuh b1_table_build) crashes nvcc 13.0 + g++ 15 (lexical.c 22316, stl_construct.h:88) */
typedef struct { double picks; int layer; int expert; int i; } OneTableKey;
static inline int one_route_table_cmp(const void* x, const void* y) {
    const OneTableKey* a = (const OneTableKey*)x;
    const OneTableKey* b = (const OneTableKey*)y;
    if (a->picks != b->picks) return a->picks > b->picks ? -1 : 1;
    if (a->layer != b->layer) return a->layer < b->layer ? -1 : 1;
    if (a->expert != b->expert) return a->expert < b->expert ? -1 : 1;
    return 0;
}
static inline int one_route_table(const OneTablePick* in, int n, const OnePairRates* r, double k_card, double noise_ms, int* out) {
    OneTableKey* ord;
    double* miss;   /* the chance that a layer has no CPU pick yet: one entry for each layer of the input (U-ADAPT-CORE: no fixed layer count) */
    double lane = 0.0, link_set = 0.0, nvis = 0.0;
    size_t nl = 0, li;
    int i, k, best_k = 0;
    if ((in == NULL && n > 0) || (out == NULL && n > 0) || r == NULL || n < 0 || !(k_card > 0.0) || !(noise_ms >= 0.0)) return 2;
    if (!(r->par_h > 0.0) || !(r->r_cpu > 0.0) || !(r->r_inpl > 0.0) || r->t_card < 0.0 || r->t_row < 0.0 || r->o_cpu < 0.0 || r->o_sync < 0.0) return 2;
    for (i = 0; i < n; ++i) {
        out[i] = ONE_LINK;
        if (in[i].layer < 0 || in[i].expert < 0 || !(in[i].picks >= 0.0) || in[i].bytes <= 0) return 2;
        if ((size_t)in[i].layer >= nl) nl = (size_t)in[i].layer + 1;
    }
    if (n == 0) return 0;
    ord = (OneTableKey*)malloc((size_t)n * sizeof(OneTableKey));
    miss = (double*)malloc(nl * sizeof(double));
    if (ord == NULL || miss == NULL) { free(ord); free(miss); return 2; }
    for (i = 0; i < n; ++i) { ord[i].picks = in[i].picks; ord[i].layer = in[i].layer; ord[i].expert = in[i].expert; ord[i].i = i; }
    qsort(ord, (size_t)n, sizeof(OneTableKey), one_route_table_cmp);
    for (li = 0; li < nl; ++li) miss[li] = 1.0;
    for (k = 0; k < n; ++k) {
        const OneTablePick* e = &in[ord[k].i];
        const double q = 1.0 - exp(-e->picks);
        const double dl = q * (double)e->bytes / r->r_cpu + (e->picks > q ? e->picks - q : 0.0) * r->t_row;
        const double dv = miss[e->layer] * q;   /* the chance that this layer gets its first CPU pick */
        if (lane + dl + (nvis + dv) * r->o_cpu > r->par_h * k_card) break;
        lane += dl; nvis += dv; miss[e->layer] *= 1.0 - q;
        link_set += q * (double)e->bytes / r->r_inpl + e->picks * r->t_card;
        best_k = k + 1;
    }
    if (best_k > 0 && link_set - r->o_sync > noise_ms) for (k = 0; k < best_k; ++k) out[ord[k].i] = ONE_CPU;
    free(ord);
    free(miss);
    return 0;
}
/* The row of the PAR form: STRATA_ONE_PAIR_PAR = "o_sync,par_h" (2 finite numbers, one comma): o_sync >= 0 (ms a step), 0 < par_h <= 1. It replaces o_sync of the INPL row. 0 = ok, 2 = refused. */
static inline int one_route_par_parse(const char* csv, OnePairRates* r) {
    double v[2];
    const char* a = csv;
    int i;
    if (csv == NULL || r == NULL) return 2;
    for (i = 0; i < 2; ++i) {
        char* e = NULL;
        v[i] = strtod(a, &e);
        if (e == a || !one_finite(v[i]) || (i < 1 && *e != ',') || (i == 1 && *e != '\0')) return 2;
        a = (i < 1) ? e + 1 : e;
    }
    if (!(v[0] >= 0.0) || !(v[1] > 0.0) || !(v[1] <= 1.0)) return 2;
    r->o_sync = v[0]; r->par_h = v[1];
    return 0;
}

/* ==== THE ROUTE CALL (WP5d, exit check E4). Both engines call these functions at their route site; no engine keeps its own route form.
 * STRATA_ONE_ROUTE: unset, "", 0 or off = ONE_ROUTE_OFF: the caller runs its parent code and nothing below runs (no record, no cost).
 *   auto or 1 = the cost route (one_route above) from the pair rates. link, stage, cpu = a forced route (the J6 legs):
 *   cpu: every expert on the CPU. stage: every expert is copied over the link, at most max_stage of them, the rest on the CPU.
 *   link: a tier-1 expert is read by the card at each pick (ONE_LINK); an expert of tier 2 or 3 is copied as for stage.
 *   Any other text is a fault: one_route_mode_env prints one [one-fault] line and exits 2 (the one fault rule of WP2).
 * The tally goes to the STATE group "route" (core/one_state.hpp, strata_one_route_note) when that file is in the tree. */
enum { ONE_ROUTE_BAD = -1, ONE_ROUTE_OFF = 0, ONE_ROUTE_AUTO = 1, ONE_ROUTE_LINK = 2, ONE_ROUTE_STAGE = 3, ONE_ROUTE_CPU = 4, ONE_ROUTE_STREAM = 5, ONE_ROUTE_HOLD = 6 };   /* one/port-dsr M2: the forms stream and hold (body: core/one_stream.hpp) */
/* U-ADAPT-INK: ONE_ROUTE_MAX_EXPERTS removed; ink_e2.h:route_share uses dynamic std::vector. */
enum { ONE_ROUTE_STACK_N = 16 };   /* U-ADAPT-CORE: the size of a stack buffer for a small call (a speed choice, not a limit: a bigger call takes a block) */
static inline int one_route_mode_parse(const char* v) {
    if (v == NULL || *v == '\0' || strcmp(v, "0") == 0 || strcmp(v, "off") == 0) return ONE_ROUTE_OFF;
    if (strcmp(v, "1") == 0 || strcmp(v, "auto") == 0) return ONE_ROUTE_AUTO;
    if (strcmp(v, "link") == 0) return ONE_ROUTE_LINK;
    if (strcmp(v, "stage") == 0) return ONE_ROUTE_STAGE;
    if (strcmp(v, "cpu") == 0) return ONE_ROUTE_CPU;
    if (strcmp(v, "stream") == 0) return ONE_ROUTE_STREAM;   /* one/port-dsr M2 */
    if (strcmp(v, "hold") == 0) return ONE_ROUTE_HOLD;   /* one/port-dsr M2 */
    return ONE_ROUTE_BAD;
}
/* The mode of the process. Not cached here: a site keeps it in a static const (the value cannot change in a run). */
static inline int one_route_mode_text(const char* v) {
    const int m = one_route_mode_parse(v);
    if (m == ONE_ROUTE_BAD) {
#ifdef ONE_ROUTE_HAS_STATE
        char w[96];
        snprintf(w, sizeof w, "STRATA_ONE_ROUTE=%s is not off, auto, link, stage, cpu, stream or hold", v);
        strata_one_fault(stderr, "STRATA_ONE_ROUTE", w);
#else
        fprintf(stderr, "[one-fault] STRATA_ONE_ROUTE: STRATA_ONE_ROUTE=%s is not off, auto, link, stage, cpu, stream or hold: stop (exit 2)\n", v);
#endif
        exit(2);
    }
    return m;
}
static inline int one_route_mode_env(void) {
    return one_route_mode_text(strata_one_env("STRATA_ONE_ROUTE"));   /* the environment, then the profile overlay (core/one_core.hpp, always beside: U9e) */
}
/* The pair rates of the row STRATA_ONE_PAIR_LANE (WP6 and WP14): "t_link,r_link,t_card,o_cpu,r_cpu,t_row,disk" (7 finite numbers, one_pairs_ok). o_stage and
 * max_stage are 0 in the result: the caller sets them (o_stage: row STRATA_ONE_PAIR_STAGE, ms; max_stage: the slots of the engine). 0 = ok, 2 = refused. */
static inline int one_route_pairs_parse(const char* csv, OnePairRates* r) {
    double v[7];
    OnePairRates q;
    const char* a = csv;
    int i;
    if (csv == NULL || r == NULL) return 2;
    for (i = 0; i < 7; ++i) {
        char* e = NULL;
        v[i] = strtod(a, &e);
        if (e == a || !one_finite(v[i]) || (i < 6 && *e != ',') || (i == 6 && *e != '\0')) return 2;
        a = (i < 6) ? e + 1 : e;
    }
    memset(&q, 0, sizeof q);
    q.t_link = v[0]; q.r_link = v[1]; q.t_card = v[2]; q.o_cpu = v[3]; q.r_cpu = v[4]; q.t_row = v[5]; q.disk = v[6];
    if (!one_pairs_ok(&q)) return 2;
    r->t_link = v[0]; r->r_link = v[1]; r->t_card = v[2]; r->o_cpu = v[3]; r->r_cpu = v[4]; r->t_row = v[5]; r->disk = v[6];
    r->o_stage = 0.0; r->max_stage = 0;
    return 0;
}
/* One decision. mode is AUTO, LINK, STAGE or CPU (not OFF, not BAD). out[i] = ONE_LINK, ONE_STAGE or ONE_CPU. 0 = ok, 2 = refused. */
static inline int one_route_decide(int mode, const OneColdPick* in, int n, int phase_rows, const OnePairRates* r, int max_stage, int* out) {
    int i, ns = 0;
    if (in == NULL || out == NULL || n < 0 || phase_rows < 1 || max_stage < 0 || mode < ONE_ROUTE_AUTO || mode > ONE_ROUTE_HOLD) return 2;   /* one/port-dsr M2: + stream, hold */
    if (mode == ONE_ROUTE_AUTO) {
        OnePairRates q;
        if (r == NULL) return 2;
        q = *r;
        q.max_stage = max_stage;
        return one_route(in, n, phase_rows, &q, out);
    }
    for (i = 0; i < n; ++i) {
        out[i] = ONE_CPU;
        if (in[i].picks < 1 || in[i].bytes <= 0 || in[i].tier < 1 || in[i].tier > 3) return 2;
    }
    if (mode == ONE_ROUTE_CPU || mode == ONE_ROUTE_HOLD) return 0;   /* one/port-dsr M2: hold = nothing streams; stream takes the stage loop below */
    for (i = 0; i < n; ++i) {
        if (mode == ONE_ROUTE_LINK && in[i].tier == 1) out[i] = ONE_LINK;
        else if (ns < max_stage) { out[i] = ONE_STAGE; ++ns; }
    }
    return 0;
}
/* The tally of one decision: link = experts that cross the link (LINK and STAGE), stage = the copied ones, cpu = the CPU ones. */
static inline void one_route_note(int mode, long long n_link, long long n_stage, long long n_cpu) {
#ifdef ONE_ROUTE_HAS_STATE
    strata_one_route_note(mode, n_link, n_stage, n_cpu);
#else
    (void) mode; (void) n_link; (void) n_stage; (void) n_cpu;
#endif
}
static inline void one_route_nodata(int mode) {
#ifdef ONE_ROUTE_HAS_STATE
    strata_one_route_nodata(mode);
#else
    (void) mode;
#endif
}
static inline void one_route_tally(int mode, const int* out, int n) {
    long long nl = 0, ns = 0, nc = 0;
    int i;
    for (i = 0; i < n; ++i) { if (out[i] == ONE_CPU) ++nc; else { ++nl; if (out[i] == ONE_STAGE) ++ns; } }
    one_route_note(mode, nl, ns, nc);
}
/* The Inkling2 form (the site of the M <= 16 host experts, ink_hybrid.cuh): n host experts of tier 2 with picks[i] and bytes[i], any order.
 * *k_link = how many of them the link takes (the others run on the CPU). It does NOT tally: the engine tallies what its split really did
 * (ink_e2.h route_note), because the split needs 2 experts and a live host buffer. 0 = ok, 2 = refused (no rates for auto, n too large). */
static inline int one_route_link_k(int mode, const int* picks, const long long* bytes, int n, const OnePairRates* r, int* k_link) {
    OneColdPick in_s[ONE_ROUTE_STACK_N];   /* a call of a few picks (ink_e2.h:593 gives 1 on the path of each expert) keeps its buffers on the stack: no allocation there */
    int out_s[ONE_ROUTE_STACK_N];
    OneColdPick* in = in_s;
    int* out = out_s;
    int i, k = 0, rc;
    if (picks == NULL || bytes == NULL || k_link == NULL || n < 0) return 2;
    if (n > ONE_ROUTE_STACK_N) {   /* U-ADAPT-CORE: a bigger call takes a block of n entries; no fixed count of experts */
        in = (OneColdPick*)malloc((size_t)n * sizeof(OneColdPick));
        out = (int*)malloc((size_t)n * sizeof(int));
        if (in == NULL || out == NULL) { free(in); free(out); return 2; }
    }
    for (i = 0; i < n; ++i) { in[i].expert = i; in[i].picks = picks[i]; in[i].tier = 2; in[i].bytes = bytes[i]; out[i] = ONE_CPU; }
    rc = one_route_decide(mode, in, n, 1, r, n, out);
    if (rc == 0) for (i = 0; i < n; ++i) if (out[i] != ONE_CPU) ++k;
    if (in != in_s) { free(in); free(out); }
    if (rc != 0) return 2;
    *k_link = k;
    return 0;
}
/* U-B3a-2 (R11, B0-10): the share of the host picks that the link takes, from the pair rates (data), with no constant. The Inkling2 site had the
 * numbers 6 (experts), 0.65 and 0.55 (shares); they are gone. picks[i], bytes[i]: the n host experts of tier 2, SORTED by picks, high first.
 * The route is the one rule of this file: one_route_exact for n <= 8 (its time is one_route_time_ms), else the greedy rule (one_route).
 * *share = 1.0 when no expert goes to the CPU, 0.0 when all go to the CPU, else (picks of the k link experts - 0.5) / all picks (the form of the
 * parent split loop, which takes experts until their picks reach share x total). It does NOT tally. 0 = ok, 2 = refused (no valid rates, n out of 1..max). */
static inline int one_route_parent_share(const int* picks, const long long* bytes, int n, const OnePairRates* r, double* share) {
    OneColdPick in_s[ONE_ROUTE_STACK_N];
    int out_s[ONE_ROUTE_STACK_N];
    OneColdPick* in = in_s;
    int* out = out_s;
    int i, k = 0, rc;
    long long wk = 0, wt = 0;
    if (picks == NULL || bytes == NULL || share == NULL || n < 1 || !one_pairs_ok(r)) return 2;
    if (n > ONE_ROUTE_STACK_N) {   /* U-ADAPT-CORE: a bigger call takes a block of n entries; no fixed count of experts */
        in = (OneColdPick*)malloc((size_t)n * sizeof(OneColdPick));
        out = (int*)malloc((size_t)n * sizeof(int));
        if (in == NULL || out == NULL) { free(in); free(out); return 2; }
    }
    for (i = 0; i < n; ++i) { in[i].expert = i; in[i].picks = picks[i]; in[i].tier = 2; in[i].bytes = bytes[i]; out[i] = ONE_CPU; }
    rc = one_route(in, n, 1, r, out);
    if (in != in_s) free(in);
    if (rc != 0) { if (out != out_s) free(out); return 2; }
    for (i = 0; i < n; ++i) { wt += picks[i]; if (out[i] != ONE_CPU) ++k; }
    if (out != out_s) free(out);
    if (k >= n) { *share = 1.0; return 0; }
    if (k <= 0 || wt <= 0) { *share = 0.0; return 0; }
    for (i = 0; i < k; ++i) wk += picks[i];
    *share = ((double) wk - 0.5) / (double) wt;
    return 0;
}
/* The lane switch auto_on (FABLE-ENGINE-MODEL.md 7.3 items 6 and 7), for the reference expert (tier 1; picks, bytes). The terms are the terms of the route
 * (one_route_cpu_ms, one_route_lane_ms): 1 when o_cpu + b / r_cpu + (p - 1) x t_row < min(p x t_link, o_stage + b / r_link + p x t_card), else 0.
 * -1 = NO VERDICT: no reference expert, a rate with no record (one_pairs_ok), or a tier other than 1. No default value. The lane code (WP6) calls this one. */
static inline int one_route_auto_on(const OneColdPick* ref, const OnePairRates* r) {
    double cpu, link, stage;
    if (ref == NULL || ref->tier != 1 || ref->picks < 1 || ref->bytes <= 0 || !one_pairs_ok(r)) return -1;
    cpu = r->o_cpu + one_route_cpu_ms(ref, r);
    link = (double)ref->picks * r->t_link;
    stage = r->o_stage + one_route_lane_ms(ref, r) + (double)ref->picks * r->t_card;
    return cpu < (link < stage ? link : stage) ? 1 : 0;
}

/* ==== ONE ROUTE, OPTION B, STAGE B1 (OPTION-B-BRIEF.md section 3; row one/ink7b1): tier-1 experts are candidates of the rule. ================================================
 * The rule is the one rule of this file (one_route_decide). B1 changes WHO is a candidate. The two new rates are data of the pair file (row STRATA_ONE_PAIR_INPL = "r_inpl,o_sync"):
 * r_inpl (bytes a ms) = the in-place read of a tier-1 expert by the card; o_sync (ms) = the cost of a visit that leaves the CUDA graph (the pick list goes to the host). No default value in code. */
static inline int one_route_inpl_parse(const char* csv, OnePairRates* r) {
    double v[2];
    const char* a = csv;
    int i;
    if (csv == NULL || r == NULL) return 2;
    for (i = 0; i < 2; ++i) {
        char* e = NULL;
        v[i] = strtod(a, &e);
        if (e == a || !one_finite(v[i]) || (i < 1 && *e != ',') || (i == 1 && *e != '\0')) return 2;
        a = (i < 1) ? e + 1 : e;
    }
    if (!(v[0] > 0.0) || !(v[1] >= 0.0)) return 2;   /* r_inpl > 0, o_sync >= 0, both finite */
    r->r_inpl = v[0]; r->o_sync = v[1];
    return 0;
}
static inline int one_route_b1_ok(const OnePairRates* r) { return one_pairs_ok(r) && one_finite(r->r_inpl) && one_finite(r->o_sync) && r->r_inpl > 0 && r->o_sync >= 0; }
/* Level 2 (in the visit): n tier-1 candidates (unique experts, picks = their rows), the rule with no stage copy (max_stage 0). out[i] = ONE_LINK (the card reads it in place) or ONE_CPU.
 * 0 = ok, 2 = refused (no valid rates, a candidate that is not tier 1, a bad pick). */
static inline int one_route_b1_pick(const OneColdPick* in, int n, const OnePairRates* r, int* out) {
    int i;
    if (in == NULL || out == NULL || n < 0 || !one_route_b1_ok(r)) return 2;
    for (i = 0; i < n; ++i) if (in[i].tier != 1) return 2;
    return one_route_decide(ONE_ROUTE_AUTO, in, n, 1, r, 0, out);
}
/* Level 1 (a fixed table of each layer and row count, built from the pair rows): 1 = the layer leaves the CUDA graph, 0 = it stays (today's path).
 * n_t1 tier-1 experts in the layer, n_exp experts of the layer, topk picks of a row, rows in the visit, bytes of one body. The expected visit: each expert is picked by at least one row with the chance
 * pe = 1 - (1 - topk / n_exp)^rows; u = n_t1 x pe experts, each with rows x topk / n_exp / pe picks. The gain is the time of all LINK less the time of the rule; the layer leaves the graph when the gain is more than o_sync. */
static inline int one_route_b1_gate(const OnePairRates* r, int n_t1, int n_exp, int topk, int rows, long long bytes) {
    OneColdPick* in;
    int* out;
    int* lnk;
    int i, u, pk, k, gate = 0;
    double q, miss = 1.0, pe;
    if (!one_route_b1_ok(r) || n_t1 < 1 || n_exp < 1 || topk < 1 || topk > n_exp || rows < 1 || bytes <= 0) return 0;
    q = (double)topk / (double)n_exp;
    for (k = 0; k < rows; ++k) miss *= 1.0 - q;
    pe = 1.0 - miss;
    if (!(pe > 0.0)) return 0;
    u = (int)((double)n_t1 * pe + 0.5);
    if (u > n_t1) u = n_t1;
    if (u < 1) u = 1;
    pk = (int)((double)rows * q / pe + 0.5);
    if (pk < 1) pk = 1;
    in = (OneColdPick*)malloc((size_t)u * sizeof(OneColdPick));   /* U-ADAPT-CORE: u entries, no fixed count of experts */
    out = (int*)malloc((size_t)u * sizeof(int));
    lnk = (int*)malloc((size_t)u * sizeof(int));
    if (in == NULL || out == NULL || lnk == NULL) { free(in); free(out); free(lnk); return 0; }
    for (i = 0; i < u; ++i) { in[i].expert = i; in[i].picks = pk; in[i].tier = 1; in[i].bytes = bytes; lnk[i] = ONE_LINK; }
    if (one_route_b1_pick(in, u, r, out) == 0) gate = (one_route_time_ms(in, u, r, lnk) - one_route_time_ms(in, u, r, out)) > r->o_sync ? 1 : 0;
    free(in); free(out); free(lnk);
    return gate;
}

/* one/b1a (UB-T1, FABLE-PLAN-2040 19.12 B1a): the rule rows of the elastic pool (body: core/one_vmm_pool.hpp). Plain C. No model name, no model constant.
 * STRATA_ONE_PLACE_POOL = elastic | off. Unset or empty = the parent placement (one allocation; no pool). Old name STRATA_INK_ELASTIC_EXPERTS
 *   (alias rows: x5/B1a/one-alias.rows.b1a.txt; the old name was ON when unset, the one name is OFF when unset: unset = the parent of THIS engine).
 * STRATA_ONE_PLACE_POOL_MIN_MIB = N, 256..32768 (the floor of the mapped experts). Unset or empty = the default of the adapter (DATA of the model).
 *   Old name STRATA_INK_ELASTIC_MIN_EXP_MIB. A bad text or a value out of range: one [one-fault] line, exit 2 (upstream ignored it).
 * The pool is for ONE slot (upstream c4fb1f7af): with several slots the KV is one block [slot][position] and cannot grow one slot at a time inside one
 *   address range, so no chunk could go to the KV. one_pool_start then returns ONE_POOL_NO_SLOTS and the adapter keeps the parent placement.
 *   A family whose KV is a block table may serve more slots: the data row pair.pool.slots_max (one_pool_slots_allowed, one_pool_start_n). one_pool_start keeps the parent rule.
 * one_pool_start: the one start call of an engine. The adapter gives the switch texts (strata_one_env), the slot count, the answer of
 *   strata::core::vmm_available() and the default floor. Both texts unset: returns ONE_POOL_PARENT, writes nothing, prints nothing. */
enum { ONE_POOL_BAD = -1, ONE_POOL_PARENT = 0, ONE_POOL_ELASTIC = 1, ONE_POOL_OFF = 2, ONE_POOL_NO_SLOTS = 3, ONE_POOL_NO_VMM = 4 };
static inline void one_pool_die(const char* sw, const char* why) {
#ifdef ONE_ROUTE_HAS_STATE
    strata_one_fault(stderr, sw, why);
    strata_one_fatal_exit(2);   /* SW2 (B1a minor 3): the EXIT record, as strata_kv_die */
#else
    fprintf(stderr, "[one-fault] %s: %s: stop (exit 2)\n", sw, why);
#endif
    exit(2);
}
/* The mode text. NULL or "": ONE_POOL_PARENT. "elastic": ONE_POOL_ELASTIC. "off": ONE_POOL_OFF. Else ONE_POOL_BAD. */
static inline int one_pool_mode_parse(const char* v) {
    if (v == NULL || *v == '\0') return ONE_POOL_PARENT;
    if (strcmp(v, "elastic") == 0) return ONE_POOL_ELASTIC;
    if (strcmp(v, "off") == 0) return ONE_POOL_OFF;
    return ONE_POOL_BAD;
}
static inline int one_pool_mode_text(const char* v) {
    const int m = one_pool_mode_parse(v);
    if (m == ONE_POOL_BAD) {
        char w[160];
        snprintf(w, sizeof w, "STRATA_ONE_PLACE_POOL=%.48s is not elastic or off", v);
        one_pool_die("STRATA_ONE_PLACE_POOL", w);
    }
    return m;
}
/* The floor in MiB. NULL or "": dflt_mib. A decimal number from 1 to the VRAM of the card (the row pc.gpu.vram_mib; U-ADAPT-CORE: the old fixed range 256..32768 refused
 * a floor on a card of 48 GiB or more; no row = no upper limit): the number. Else exit 2. */
static inline long long one_pool_min_mib_text(const char* v, long long dflt_mib) {
    long long n = 0;
    const char* p;
    const double vram = one_row("pc.gpu.vram_mib");
    if (v == NULL || *v == '\0') return dflt_mib;
    for (p = v; *p >= '0' && *p <= '9' && p - v < 9; ++p) n = n * 10 + (*p - '0');
    if (*p != '\0' || p == v || n < 1 || (vram > 0.0 && (double)n > vram)) {
        char w[200];
        snprintf(w, sizeof w, "STRATA_ONE_PLACE_POOL_MIN_MIB=%.48s is not a number from 1 to the VRAM of the card (pc.gpu.vram_mib %.0f MiB; 0 = no row)", v, vram);
        one_pool_die("STRATA_ONE_PLACE_POOL_MIN_MIB", w);
    }
    return n;
}
/* The slot rule of the pool. The parent rule is ONE slot (upstream InkElasticSec4Pool::slots_allowed, c4fb1f7af): the KV is one block [slot][position] and cannot grow one slot
 * at a time inside one address range. A family whose KV is a block table (core/one_session_mem.hpp) has no such limit: its slot count is the data row pair.pool.slots_max
 * (a whole number 1..ONE_POOL_SLOTS_HI; desk/qwen4/plan/e1/C8.md:32 and :87). ONE_POOL_SLOTS_PARENT is the value of a data set with no such row: the parent rule, so a family
 * that has no row runs as before. */
#define ONE_POOL_SLOTS_PARENT 1
#define ONE_POOL_SLOTS_HI 4096
static inline int one_pool_slots_ok_n(int slots, int slots_max) { return slots >= 1 && slots <= slots_max; }
static inline int one_pool_slots_ok(int slots) { return one_pool_slots_ok_n(slots, ONE_POOL_SLOTS_PARENT); }
/* The slot count that the pool allows, from the data row pair.pool.slots_max of the facts. No row (or no facts): dflt (the default of the adapter), result 0.
 * A row that is not a whole number in 1..ONE_POOL_SLOTS_HI: one [one-fault] line to `log`, result -1 (the caller exits 2). Reads the row at each call. */
static inline int one_pool_slots_allowed(const strata_oc_facts* f, int dflt, int* out, FILE* log) {
    const char* t = f != NULL ? strata_oc_get(f, "pair.pool.slots_max") : NULL;
    char* end = NULL;
    long v;
    if (t == NULL) { *out = dflt; return 0; }
    v = strtol(t, &end, 10);
    if (end == t || *end != '\0' || v < 1 || v > ONE_POOL_SLOTS_HI) {
        one_place_fault_row(log, "pair.pool.slots_max");
        return -1;
    }
    *out = (int) v;
    return 0;
}
/* The start call. mode_txt, min_txt: the switch texts. slots: the planned slots. slots_max: the slots that the pool allows (one_pool_slots_allowed). vmm_ok: strata::core::vmm_available().
 * dflt_min_mib: the adapter default.
 * min_keep_bytes (out, may be NULL): the floor in bytes, set only when the result is ONE_POOL_ELASTIC.
 * Result: ONE_POOL_PARENT (mode unset: the parent path), ONE_POOL_OFF (mode off), ONE_POOL_NO_SLOTS (more slots than slots_max: the adapter prints one line and keeps the
 * parent placement), ONE_POOL_NO_VMM (mode elastic, no virtual memory: parent placement), ONE_POOL_ELASTIC (build the pool).
 * A bad mode text or a bad floor text: exit 2, also when the pool is not built (a bad value is never ignored). */
static inline int one_pool_start_n(const char* mode_txt, const char* min_txt, int slots, int slots_max, int vmm_ok, long long dflt_min_mib, unsigned long long* min_keep_bytes) {
    const int m = one_pool_mode_text(mode_txt);
    const long long mib = one_pool_min_mib_text(min_txt, dflt_min_mib);   /* a bad floor text stops in every mode */
    if (m == ONE_POOL_PARENT || m == ONE_POOL_OFF) return m;
    if (!one_pool_slots_ok_n(slots, slots_max)) return ONE_POOL_NO_SLOTS;
    if (!vmm_ok) return ONE_POOL_NO_VMM;
    if (min_keep_bytes != NULL) *min_keep_bytes = (unsigned long long)mib << 20;
#ifdef ONE_ROUTE_HAS_STATE
    strata_one_state_group_via("pool");
    strata_one_state_num("pool", "min_mib", mib);
    strata_one_state_num("pool", "slots", slots);
#endif
    return ONE_POOL_ELASTIC;
}
/* The start call of the engines that have no slot row: the parent rule (one slot). Same result codes. */
static inline int one_pool_start(const char* mode_txt, const char* min_txt, int slots, int vmm_ok, long long dflt_min_mib, unsigned long long* min_keep_bytes) {
    return one_pool_start_n(mode_txt, min_txt, slots, ONE_POOL_SLOTS_PARENT, vmm_ok, dflt_min_mib, min_keep_bytes);
}
/* Start size of the elastic expert pool in bytes (PS-POOL). Override: pair.pool.init_mib when set in `f` (>= 0).
 * Otherwise computed dynamically from expert bytes of the open file (m.expert_bytes, else dflt_expert_bytes, else m.experts_gb * 1 GiB)
 * capped at the available card room (room_bytes less pair.kv.range_mib (else pair.kv.pool_floor_mib) and dynamic/fallback reserve). */
static inline unsigned long long one_pool_init_bytes(const strata_oc_facts* f, unsigned long long dflt_expert_bytes, unsigned long long room_bytes, int slots, long long max_ctx) {
    double v = 0.0;
    unsigned long long exp_b = 0ULL, kv_b = 0ULL, keep_b = 0ULL, avail = 0ULL;
    long long res_b = 0;
    const char* rsrc = NULL;
    int rrc = 0;
    if (f != NULL && strata_oc_get_dbl(f, "pair.pool.init_mib", &v) && v >= 0.0) {
        const unsigned long long ov = (unsigned long long) (v * (double) (1ULL << 20));
#ifdef ONE_ROUTE_HAS_STATE
        strata_one_state_group_via("pool");
        strata_one_state_num("pool", "init_mib", (long long) (ov >> 20));
#endif
        return ov;
    }
    if (f != NULL && strata_oc_get_dbl(f, "m.expert_bytes", &v) && v > 0.0) exp_b = (unsigned long long) v;
    else if (dflt_expert_bytes > 0ULL) exp_b = dflt_expert_bytes;
    else if (f != NULL && strata_oc_get_dbl(f, "m.experts_gb", &v) && v > 0.0) exp_b = (unsigned long long) (v * (double) (1ULL << 30));
    if (exp_b == 0ULL) return 0ULL;
    if (f != NULL && strata_oc_get_dbl(f, "pair.kv.range_mib", &v) && v > 0.0) kv_b = (unsigned long long) (v * (double) (1ULL << 20));
    else if (f != NULL && strata_oc_get_dbl(f, "pair.kv.pool_floor_mib", &v) && v > 0.0) kv_b = (unsigned long long) (v * (double) (1ULL << 20));
    rrc = one_reserve_bytes(f, slots > 0 ? slots : 1, max_ctx > 0 ? max_ctx : 0, 0, 0, 0, 0, slots > 0 ? slots : 0, &res_b, &rsrc, NULL);
    if (rrc < 0) res_b = 0;
    if (res_b <= 0 && f != NULL && strata_oc_get_dbl(f, "pair.reserve_fallback_mib", &v) && v > 0.0) res_b = (long long) (v * (double) (1ULL << 20));
    keep_b = kv_b + (res_b > 0 ? (unsigned long long) res_b : 0ULL);
    avail = room_bytes > keep_b ? room_bytes - keep_b : 0ULL;
    {
        const unsigned long long out_b = exp_b < avail ? exp_b : avail;
#ifdef ONE_ROUTE_HAS_STATE
        strata_one_state_group_via("pool");
        strata_one_state_num("pool", "init_mib", (long long) (out_b >> 20));
#endif
        return out_b;
    }
}

#ifdef __cplusplus
}   /* extern "C" */
#endif

#ifdef __cplusplus
/* ---- Part B: the plan file moved from cuda/ink_e2_plan.hpp (make_one_place.py). The namespace is one_plan; the Inkling2 adapter keeps the old name as an alias, so each caller and the
 * host test (ink_e2_tool.py harness-src) work as before. PlanIn holds six tuning sizes as fields; the defaults are the old constants. */
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace one_plan {

// ---- tuning values: the default and the source of each (ink_e2.h owns the one environment override, INK_E2_FLOOR_MIB)
constexpr int kHalves = 2;                    // the slab order's halves of a 1x layer: cold, then hot (E2-DESIGN.md 2.2 steps 2-3)
constexpr int64_t kAllocGran = 2LL << 20;     // cudaMalloc maps a large allocation in 2 MiB pages [unverified: driver behaviour]
constexpr int64_t kBodyAlign = 4096;          // a body's offset in the hot block and in a slab (InkExpertDev: "4 KiB aligned",
                                              // ink_moe_fp4_sm120.cuh:17)
constexpr int64_t kArenaAlign = 64;           // a body's offset in the host arena, as the shipped tiered load (ink_runner.cuh:544)
constexpr int64_t kHugeBlock = 2LL << 20;     // INK_E2_PIN=1: the arena in 2 MB pages (Mo 23 Nov ~10:14, INTENT.md:203)
constexpr int kAlignTokens = 256;             // the card part moves in steps of 256 positions, as the init split (ink_runner.cuh:1983)
constexpr int kReadM = 16;                    // a step of more than 16 tokens is a read chunk: no move (E2-DESIGN.md 3.2 step 3)
constexpr int kDspStep = 8192;                // the drafter grows its global KV in steps of 8,192 positions (ink_dspark.cuh:1400)

// ---- the loop structure, from the manifest (loop_config core_start, core_end; ink_manifest.hpp:153-160). No layer number is fixed.
struct Layout {
    int n_phys = 0;      // physical layers (num_hidden_layers)
    int core_start = 0;  // first looped layer
    int core_end = 0;    // one past the last looped layer
    int n_experts = 0;   // routed experts a layer
};
inline bool layout_ok(const Layout& L) {
    return L.n_phys > 0 && L.n_experts >= kHalves && L.n_experts % kHalves == 0 && L.core_start >= 0 && L.core_start < L.core_end &&
           L.core_end <= L.n_phys && (L.core_start > 0 || L.core_end < L.n_phys);
}
// A 1x layer runs once a word: the prelude [0, core_start) and the coda [core_end, n_phys).
inline bool is_1x(const Layout& L, int il) { return il >= 0 && il < L.n_phys && (il < L.core_start || il >= L.core_end); }
inline int n_1x(const Layout& L) { int n = 0; for (int il = 0; il < L.n_phys; ++il) n += is_1x(L, il) ? 1 : 0; return n; }
// The host budget: as many experts as the 1x layers hold (E2-DESIGN.md 1.3: about 6.1 GB, enough for 128K).
inline int host_max(const Layout& L) { return layout_ok(L) ? n_1x(L) * L.n_experts : 0; }
// The 1x layers in the slab order: the coda from the last layer down to core_end, then the prelude from core_start - 1 down to 0
// (the tail of the shipped fallback load order read backwards, ink_runner.cuh:420-427; E2-DESIGN.md 2.2 step 3).
inline std::vector<int> one_x_order(const Layout& L) {
    std::vector<int> o;
    if (!layout_ok(L)) return o;
    for (int il = L.n_phys - 1; il >= L.core_end; --il) o.push_back(il);
    for (int il = L.core_start - 1; il >= 0; --il) o.push_back(il);
    return o;
}
struct SlabId {
    int layer = -1;
    int half = 0;   // 0 = the cold half (first), 1 = the hot half
};
inline std::vector<SlabId> slab_order(const Layout& L) {
    std::vector<SlabId> o;
    for (const int il : one_x_order(L)) {
        o.push_back(SlabId{il, 0});
        o.push_back(SlabId{il, 1});
    }
    return o;
}
// The half of each expert of one layer: the n/2 hottest experts (lowest rank; a tie by expert id) are the hot half (1).
inline std::vector<int> split_layer(const std::vector<int>& rank) {
    const int n = static_cast<int>(rank.size());
    std::vector<int> idx(rank.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&rank](int a, int b) { return rank[static_cast<size_t>(a)] < rank[static_cast<size_t>(b)]; });
    std::vector<int> half(rank.size(), 0);
    for (int i = 0; i < n / 2; ++i) half[static_cast<size_t>(idx[static_cast<size_t>(i)])] = 1;
    return half;
}
// The order without a profile: the slab order's layers and halves; inside a half the coldest expert (highest rank) first.
// rank[key], key = layer * n_experts + expert id: the pack's load order position, or the expert id.
inline std::vector<int> fallback_order(const Layout& L, const std::vector<int>& rank) {
    std::vector<int> o;
    if (!layout_ok(L) || static_cast<int>(rank.size()) != L.n_phys * L.n_experts) return o;
    for (const SlabId& s : slab_order(L)) {
        const auto b = rank.begin() + static_cast<std::ptrdiff_t>(s.layer) * L.n_experts;
        const std::vector<int> lr(b, b + L.n_experts);
        const std::vector<int> half = split_layer(lr);
        std::vector<int> ks;
        for (int e = 0; e < L.n_experts; ++e) if (half[static_cast<size_t>(e)] == s.half) ks.push_back(e);
        std::stable_sort(ks.begin(), ks.end(), [&lr](int a, int c) { return lr[static_cast<size_t>(a)] > lr[static_cast<size_t>(c)]; });
        for (const int e : ks) o.push_back(s.layer * L.n_experts + e);
    }
    return o;
}
// The order with a profile (MAYA-PORT-PLAN.md 3.1): the experts of the 1x layers first, then the loop core's (the core goes last:
// REDACTED after ink-gate-e2-1, where a cold core expert of layer 10 went first; the profile's core counts already sum the 3
// passes); in each part ascending picks a byte (a before b when picks_a x bytes_b < picks_b x bytes_a, exact in 64 bits), a tie by
// key. picks[key] from the profile; bytes[key] = the body's bytes (above 0); key = layer x n_experts + expert id.
inline std::vector<int> cold_order(const std::vector<unsigned long long>& picks, const std::vector<int64_t>& bytes, const Layout& L) {
    std::vector<int> o;
    if (picks.size() != bytes.size() || !layout_ok(L) || static_cast<int>(picks.size()) != L.n_phys * L.n_experts) return o;
    for (const int64_t b : bytes) if (b <= 0) return o;
    const int NE = L.n_experts;
    std::vector<long long> by(bytes.begin(), bytes.end());
    std::vector<unsigned char> cls(picks.size());
    for (size_t k = 0; k < cls.size(); ++k) cls[k] = is_1x(L, static_cast<int>(k) / NE) ? 0 : 1;   // a 1x expert before a core expert
    OnePlacePolicy pol = ONE_POLICY_GLOBAL_MOVE;   // one/fold2e1: the one load order, with a key class
    pol.key_class = cls.data();
    o.resize(picks.size());
    if (one_load_order(picks.data(), by.data(), L.n_phys, NE, &pol, o.data()) != 0) o.clear();
    return o;
}
// The slabs: runs of consecutive keys of the first host_n keys of the order. A run holds lo..hi keys; the rest goes in one run when
// it is hi keys or fewer. The cut is where the run's last allocation page (gran) wastes the least; a tie: the shorter run.
// sizes[key] = the body's bytes in the slab (kBodyAlign steps).
inline std::vector<std::vector<int>> group_fit(const std::vector<int>& order, int host_n, const std::vector<int64_t>& sizes, int lo, int hi,
                                               int64_t gran) {
    std::vector<std::vector<int>> g;
    const int n = std::min(host_n, static_cast<int>(order.size()));
    if (lo <= 0 || hi < lo || gran <= 0) return g;
    int i = 0;
    while (i < n) {
        int best = n - i;
        if (n - i > hi) {
            int64_t tot = 0, best_w = -1;
            for (int len = 1; len <= hi; ++len) {
                tot += sizes[static_cast<size_t>(order[static_cast<size_t>(i + len - 1)])];
                if (len < lo) continue;
                const int64_t w = (gran - tot % gran) % gran;
                if (best_w < 0 || w < best_w) { best_w = w; best = len; }
            }
        }
        g.emplace_back(order.begin() + i, order.begin() + i + best);
        i += best;
    }
    return g;
}

// ---- the host arena verdicts (mechanism, not policy): before and after the allocation
enum Why { kOk = 0, kWhyCap = 1, kWhyRam = 2, kWhyAlloc = 3, kWhyHuge = 4, kWhyRegister = 5, kWhyEmpty = 6 };
struct Verdict {
    bool ok = true;
    int why = kOk;
};
inline const char* why_text(int w) {
    switch (w) {
        case kOk: return "ok";
        case kWhyCap: return "above the pinned cap of all levers";
        case kWhyRam: return "not enough available RAM beside the OS reserve";
        case kWhyAlloc: return "the allocation failed";
        case kWhyHuge: return "not every 2 MB block obtained (no 4 KB fallback)";
        case kWhyRegister: return "cudaHostRegister or the device mapping failed";
        default: return "the arena would be empty";
    }
}
// U-ADAPT-CORE-2: OS RAM reserve in bytes from pair.arena.os_reserve_{min_mib,max_mib,frac} (facts `f`, or global resolved facts when `f` is nullptr).
// Fail-closed: if any of the 3 rows is absent or invalid (min < 0, max < min, frac <= 0, frac > 1), sets *out = ram_avail and returns false.
inline bool arena_os_reserve(int64_t ram_avail, int64_t* out, const strata_oc_facts* f = nullptr) {
    const strata_oc_facts* src = f != nullptr ? f : strata_one_params_facts();
    double min_mib = 0.0, max_mib = 0.0, frac = 0.0;
    if (!one_row_num_from(src, "pair.arena.os_reserve_min_mib", &min_mib) ||
        !one_row_num_from(src, "pair.arena.os_reserve_max_mib", &max_mib) ||
        !one_row_num_from(src, "pair.arena.os_reserve_frac", &frac) ||
        min_mib < 0.0 || max_mib < min_mib || frac <= 0.0 || frac > 1.0) {
        *out = ram_avail;
        return false;
    }
    const double mib = static_cast<double>(1LL << 20);
    const int64_t min_b = static_cast<int64_t>(min_mib * mib);
    const int64_t max_b = static_cast<int64_t>(max_mib * mib);
    const int64_t frac_b = static_cast<int64_t>(static_cast<double>(ram_avail) * frac);
    *out = std::max<int64_t>(min_b, std::min<int64_t>(frac_b, max_b));
    return true;
}
// Before the allocation. pin: INK_E2_PIN=1. bytes: the arena. ram_avail: MemAvailable (0 = unknown). pin_ledger: the levers'
// pinned bytes now. pin_cap: the cap of all levers together. The OS reserve comes from pair.arena.os_reserve_* (fail-closed if absent).
inline Verdict arena_admit(bool pin, int64_t bytes, int64_t ram_avail, int64_t pin_ledger, int64_t pin_cap, const strata_oc_facts* f = nullptr) {
    if (bytes <= 0) return Verdict{false, kWhyEmpty};
    if (pin) {
        const int64_t rb = (bytes + kHugeBlock - 1) / kHugeBlock * kHugeBlock;
        if (pin_ledger + rb > pin_cap) return Verdict{false, kWhyCap};
    }
    if (ram_avail > 0) {
        int64_t os_res = 0;
        if (!arena_os_reserve(ram_avail, &os_res, f)) return Verdict{false, kWhyRam};
        if (bytes > ram_avail - os_res) return Verdict{false, kWhyRam};
    }
    return Verdict{true, kOk};
}
// After the allocation: a pinned arena needs every 2 MB block and its registration with a device mapping; a pageable one only
// the allocation.
inline Verdict arena_accept(bool pin, bool alloc_ok, int64_t blocks_need, int64_t blocks_got, bool register_ok) {
    if (!alloc_ok) return Verdict{false, kWhyAlloc};
    if (!pin) return Verdict{true, kOk};
    if (blocks_got < blocks_need) return Verdict{false, kWhyHuge};
    if (!register_ok) return Verdict{false, kWhyRegister};
    return Verdict{true, kOk};
}

// one/porte2-e2d: the E2D form. The most arena bytes that arena_admit() admits now (the same OS reserve and the same pinned cap rule):
// pin: the cap minus the ledger in whole 2 MB blocks; ram_avail > 0: the free RAM minus the OS reserve (0 if rows missing). Below 0 = 0.
inline int64_t arena_fit(bool pin, int64_t ram_avail, int64_t pin_ledger, int64_t pin_cap, const strata_oc_facts* f = nullptr) {
    int64_t fit = INT64_MAX;
    if (pin) fit = std::min(fit, (pin_cap - pin_ledger) / kHugeBlock * kHugeBlock);
    if (ram_avail > 0) {
        int64_t os_res = 0;
        if (!arena_os_reserve(ram_avail, &os_res, f)) return 0;
        fit = std::min(fit, ram_avail - os_res);
    }
    return fit > 0 ? fit : 0;
}
// one/porte2-e2d: E2 stays on when the shrunk arena holds at least frac percent of the need (frac 1..100; 0 = never).
inline bool min_frac_ok(int64_t got_b, int64_t need_b, int frac) {
    return frac > 0 && need_b > 0 && got_b > 0 && got_b * 100 >= need_b * static_cast<int64_t>(frac);
}
// ---- the policy interface
enum Event { kStep = 0, kReset = 1 };
enum SlabState { kResident = 0, kDemoted = 1 };
enum Code { kNone = 0, kRead = 1, kMove = 2, kShort = 3, kBack = 4, kFixed = 5 };

struct SlabIn {
    int64_t bytes = 0;          // the slab's VRAM bytes
    int state = kResident;
};
struct PlanIn {
    int event = kStep;
    int pos_max = 0;            // kStep: the step's highest position
    int M = 1;                  // kStep: tokens in the step (a tree verify: its node count; a read chunk: more than 16)
    int kv_dev = 0;             // the card part now (positions)
    int kv_base = 0;            // the card part at init: the lowest card part (the host arrays start there)
    int kv_ship = 0;            // the card part the shipped all-card load would give: E2 moves nothing for a need at or below it
    int max_ctx = 0;
    int tier = 1;               // 1: a demoted expert is read by the GPU from pinned host memory; 2: the CPU path (MAYA-PORT-PLAN 3.1)
    int64_t free_b = 0;         // free VRAM now
    int64_t floor_b = 0;
    int64_t stage_b = 0;        // tier 2: the stage buffers still to allocate at the first demotion (0 when they exist; 0 for tier 1)
    int64_t per_pos_b = 0;      // KV bytes a position: all global visits, all slots
    int64_t visit_pos_b = 0;    // KV bytes a position: one global visit, all slots (the move's transient unit)
    int64_t dsp_pos_b = 0;      // the drafter's global KV bytes a position (0: the drafter is off)
    int dsp_cap = 0;            // the drafter's global KV positions now
    int dsp_max = 0;            // the drafter's max_ctx
    std::vector<SlabIn> slabs;  // every slab, in order (coldest first)
    bool fixed = false;         // the test modes: the placement is fixed
    bool kvoc = false;          // one/kvoc (WP7c; STRATA_ONE_KV_FIRST=2 or INK_KVOC=1): the KV stays on the card first (all M, kv_ship ignored)
    // one/place: the tuning sizes as fields (U-ADAPT-INK: pair.* rows fill them in ink_e2::plan_sizes)
    int reserve_tokens = 0;
    int grow_quantum = 0;
    int align_tokens = kAlignTokens;
    int read_m = kReadM;
    int dsp_step = kDspStep;
    int64_t promo_margin_b = 0;
    // one/porte2-plan: the plan forms (STRATA_ONE_PLACE_PLAN); 0 = the parent rule
    int kv_cap = 0;             // form cap:N (E2PLAN): the most positions of the card part (0 = no cap)
    int read_quantum = 0;       // form read:Q (E2R): plan before a read chunk, target N + Q (0 = the parent kRead code)
};
struct PlanOut {
    int n_demote = 0;
    int n_promote = 0;
    int kv_target = 0;          // 0 = no KV move
    int code = kNone;
};
inline const char* code_text(int c) {
    switch (c) {
        case kNone: return "none";
        case kRead: return "read";
        case kMove: return "move";
        case kShort: return "short";
        case kBack: return "back";
        default: return "fixed";
    }
}

// Bytes that a KV move from kv_dev to d needs free at its peak, with the drafter's growth after it. The peak of the move is the KV
// increment plus one old visit array (the mover allocates a visit's new array before it frees the old one: E2-DESIGN.md 2.4); the
// drafter allocates its new arrays before it frees its old ones (ink_dspark.cuh:1406-1424).
inline int64_t move_need(const PlanIn& in, int d, int64_t dsp_new) {
    const int64_t inc = in.per_pos_b * static_cast<int64_t>(d - in.kv_dev);
    return std::max(inc + in.visit_pos_b * static_cast<int64_t>(in.kv_dev), inc + dsp_new) + in.floor_b;
}
// The largest card part in (kv_dev, want] that `avail` free bytes allow: want itself, or a multiple of 256. kv_dev when none.
inline int best_dev(const PlanIn& in, int want, int64_t avail, int64_t dsp_new) {
    if (in.per_pos_b <= 0 || want <= in.kv_dev) return in.kv_dev;
    if (move_need(in, want, dsp_new) <= avail) return want;
    const int64_t fixed_b = std::max(in.visit_pos_b * static_cast<int64_t>(in.kv_dev), dsp_new) + in.floor_b;
    if (avail <= fixed_b) return in.kv_dev;
    const int64_t rows = (avail - fixed_b) / in.per_pos_b;
    int d = static_cast<int>(std::min<int64_t>(static_cast<int64_t>(want), static_cast<int64_t>(in.kv_dev) + rows));
    d = d / in.align_tokens * in.align_tokens;
    return d > in.kv_dev ? d : in.kv_dev;
}
// one/porte2-plan: the limit of the need and of the target. kv_cap 0: max_ctx (the parent).
inline int plan_lim(const PlanIn& in) {
    return in.kv_cap > 0 ? std::min(in.max_ctx, std::max(in.kv_cap / in.align_tokens * in.align_tokens, in.kv_base)) : in.max_ctx;
}
// one/porte2-plan: the target of a step. read_quantum 0 or a write step: grow_quantum (the parent).
inline int plan_want(const PlanIn& in, int N, int lim) {
    const int q = (in.read_quantum > 0 && in.M > in.read_m) ? in.read_quantum : in.grow_quantum;
    return std::min(lim, (N + q + in.align_tokens - 1) / in.align_tokens * in.align_tokens);
}
// one/porte2-plan: STRATA_ONE_PLACE_PLAN = form[,form]; form cap:N | read | read:Q. 0 = parsed, -1 = unset or empty, -2 = a bad text
// (cap and readq then stay 0). The old names INK_E2PLAN (cap:N) and INK_E2R=1 (read) go through the same parser (ink_e2.h).
inline int form_parse(const char* s, int* cap, int* readq) {
    *cap = 0; *readq = 0;
    if (s == nullptr || *s == '\0') return -1;
    int c = 0, r = 0;
    const char* p = s;
    while (*p != '\0') {
        const char* e = p;
        while (*e != '\0' && *e != ',') ++e;
        const long n = static_cast<long>(e - p);
        long v = -1;
        if (n > 4 && p[0] == 'c' && p[1] == 'a' && p[2] == 'p' && p[3] == ':') {
            v = 0; for (const char* q = p + 4; q < e; ++q) { if (*q < '0' || *q > '9' || v > 100000000L) return -2; v = v * 10 + (*q - '0'); }
            if (v < 256 || v > 4194304 || c != 0) return -2;
            c = static_cast<int>(v);
        } else if (n == 4 && p[0] == 'r' && p[1] == 'e' && p[2] == 'a' && p[3] == 'd') {
            if (r != 0) return -2;
            r = 8192;   // the E2R kReadQuantum (patch_ink_e2r.py: kReadQuantum = 8192)
        } else if (n > 5 && p[0] == 'r' && p[1] == 'e' && p[2] == 'a' && p[3] == 'd' && p[4] == ':') {
            v = 0; for (const char* q = p + 5; q < e; ++q) { if (*q < '0' || *q > '9' || v > 100000000L) return -2; v = v * 10 + (*q - '0'); }
            if (v < 256 || v > 1048576 || r != 0) return -2;
            r = static_cast<int>(v);
        } else {
            return -2;
        }
        p = (*e == ',') ? e + 1 : e;
        if (*e == ',' && *p == '\0') return -2;
    }
    *cap = c; *readq = r;
    return 0;
}

// THE PLACEHOLDER RULE ("KV first", bytes only; no cost model, no CPU/copy split rule):
//   kReset: shrink the card part to kv_base, then promote the last demoted slabs while the freed bytes allow, keeping
//           kPromoMarginBytes free (the only promotion).
//   kStep:  nothing in a read chunk (M > 16) or when N <= max(kv_dev, kv_ship) (the trigger is a need that the shipped engine
//           would spill to the host, never free VRAM alone); else the card part goes to N + 1,024 (rounded up to 256, at most
//           max_ctx), first with the free bytes, then with the resident slabs in order, as few as give the best card part.
inline PlanOut plan_placeholder(const PlanIn& in) {
    PlanOut o;
    if (in.fixed) { o.code = kFixed; return o; }
    if (in.event == kReset) {
        int64_t avail = in.free_b - in.promo_margin_b;
        if (in.kv_dev > in.kv_base) {
            o.kv_target = in.kv_base;
            avail += in.per_pos_b * static_cast<int64_t>(in.kv_dev - in.kv_base);
        }
        for (size_t i = in.slabs.size(); i-- > 0;) {
            if (in.slabs[i].state != kDemoted) continue;
            if (in.slabs[i].bytes > avail) break;
            avail -= in.slabs[i].bytes;
            ++o.n_promote;
        }
        o.code = (o.kv_target > 0 || o.n_promote > 0) ? kBack : kNone;
        return o;
    }
    const int lim = plan_lim(in);   // one/porte2-plan: lim = max_ctx when the form cap is off
    const int N = std::min(lim, in.pos_max + 1 + in.reserve_tokens);   // one/porte2-plan: lim was in.max_ctx
    if (N <= std::max(in.kv_dev, in.kv_ship)) { o.code = kNone; return o; }
    if (in.M > in.read_m && in.read_quantum <= 0) { o.code = kRead; return o; }   // one/porte2-plan: the form read plans the chunk
    const int want = plan_want(in, N, lim);   // one/porte2-plan: the parent value when both forms are off
    int64_t dsp_new = 0;
    if (in.dsp_pos_b > 0) {
        const int Nd = std::min(in.max_ctx, in.pos_max + 1 + in.reserve_tokens);   // one/porte2-plan: the whole need (= N with no cap)
        const int t = std::min(in.dsp_max, (Nd + in.dsp_step - 1) / in.dsp_step * in.dsp_step);
        if (t > in.dsp_cap) dsp_new = in.dsp_pos_b * static_cast<int64_t>(t);
    }
    int64_t avail = in.free_b;
    int best = best_dev(in, want, avail, dsp_new);
    int k = 0, best_k = 0;
    for (size_t i = 0; i < in.slabs.size() && best < N; ++i) {
        if (in.slabs[i].state != kResident) continue;
        avail += in.slabs[i].bytes - (k == 0 ? in.stage_b : 0);
        ++k;
        const int d = best_dev(in, want, avail, dsp_new);
        if (d > best) { best = d; best_k = k; }
    }
    if (best <= in.kv_dev) { o.code = kShort; return o; }
    o.n_demote = best_k;
    o.kv_target = best;
    o.code = (best >= N) ? kMove : kShort;
    return o;
}

// ---- one/kvoc (WP7c): the lever KVOC2 v3 of Inkling2 (class A), ported into the core. The KV stays on the card first; the coldest slabs
// demote by the profile order when the KV grows. It reads only PlanIn (bytes, positions, slab states): no engine type, no model constant (E3).
// It differs from plan_placeholder() in 3 rules: (1) the trigger is any need N above kv_dev: every M (a read chunk too), and kv_ship is ignored;
// (2) no kRead code; (3) the stop rule: when no step of the slabs gives more card part than kv_dev (0 resident slabs, or the VRAM floor blocks
// even 256 more positions), the code is kShort with no demotion and no KV move, and the engine writes the STOP record one time.
// kReset: the same rule as plan_placeholder().
inline PlanOut plan_kvoc(const PlanIn& in) {
    PlanOut o;
    if (in.fixed) { o.code = kFixed; return o; }
    if (in.event == kReset) {
        int64_t avail = in.free_b - in.promo_margin_b;
        if (in.kv_dev > in.kv_base) {
            o.kv_target = in.kv_base;
            avail += in.per_pos_b * static_cast<int64_t>(in.kv_dev - in.kv_base);
        }
        for (size_t i = in.slabs.size(); i-- > 0;) {
            if (in.slabs[i].state != kDemoted) continue;
            if (in.slabs[i].bytes > avail) break;
            avail -= in.slabs[i].bytes;
            ++o.n_promote;
        }
        o.code = (o.kv_target > 0 || o.n_promote > 0) ? kBack : kNone;
        return o;
    }
    const int lim = plan_lim(in);   // one/porte2-plan: lim = max_ctx when the form cap is off
    const int N = std::min(lim, in.pos_max + 1 + in.reserve_tokens);   // one/porte2-plan: lim was in.max_ctx
    if (N <= in.kv_dev) { o.code = kNone; return o; }
    const int want = plan_want(in, N, lim);   // one/porte2-plan: the parent value when both forms are off
    int64_t dsp_new = 0;
    if (in.dsp_pos_b > 0) {
        const int Nd = std::min(in.max_ctx, in.pos_max + 1 + in.reserve_tokens);   // one/porte2-plan: the whole need (= N with no cap)
        const int t = std::min(in.dsp_max, (Nd + in.dsp_step - 1) / in.dsp_step * in.dsp_step);
        if (t > in.dsp_cap) dsp_new = in.dsp_pos_b * static_cast<int64_t>(t);
    }
    int64_t avail = in.free_b;
    int best = best_dev(in, want, avail, dsp_new);
    int k = 0, best_k = 0;
    for (size_t i = 0; i < in.slabs.size() && best < N; ++i) {
        if (in.slabs[i].state != kResident) continue;
        avail += in.slabs[i].bytes - (k == 0 ? in.stage_b : 0);
        ++k;
        const int d = best_dev(in, want, avail, dsp_new);
        if (d > best) { best = d; best_k = k; }
    }
    if (best <= in.kv_dev) { o.code = kShort; return o; }
    o.n_demote = best_k;
    o.kv_target = best;
    o.code = (best >= N) ? kMove : kShort;
    return o;
}

// The one entry point. A ported rule replaces the body of plan_placeholder() or this call; PlanIn and PlanOut stay.
inline PlanOut plan(const PlanIn& in) {
    const PlanOut o = in.kvoc ? plan_kvoc(in) : plan_placeholder(in);
    ONE_PLACE_NOTE_PLAN(in.kvoc ? 1 : 0, o.code, o.n_demote, o.n_promote);   // U-B3a-2: the group "place"
    return o;
}

// ---- U-B3a-4 (B0-59, DYNRES-DESIGN.md 2.4): the live re-plan of the slabs when the open sessions N or the context C change (no restart).
// Pure bytes, no engine type. The engine fills ReserveState (the clean card budget, the free VRAM, reserve_b of one_reserve_bytes, the step's own growth) and does what
// the answer says: demote the n_demote coldest resident slabs before the step; or, at a session close with queue_depth 0, prune the graphs of the higher slots,
// promote the n_promote hottest demoted slabs and free the tier-1 stage buffer. V_clean(t) = V_T1 - delta_slabs - delta_kv - delta_slots is kept by the engine;
// B_runtime_held = max(0, V_clean - free); reserve_rem = max(g_swap + step_move, reserve - B_runtime_held).
struct ReserveState {
    int64_t v_clean_b = 0;      // the clean card budget now (slabs, KV and slots that the engine holds are already taken off)
    int64_t free_b = 0;         // the free VRAM now
    int64_t reserve_b = 0;      // reserve_b(S_new, C_new)
    int64_t step_inc_b = 0;     // rise: step_kv_inc_b + step_slot_ring_b, the bytes the next step allocates
    int64_t g_swap_b = 0;       // the guard of a hot swap (0 when off)
    int64_t step_move_b = 0;    // the overlap of one KV move step (0 when no move is due)
    int64_t graph_back_b = 0;   // fall: the bytes that the prune of the graphs of the higher slots gives back
    int64_t t1stage_b = 0;      // fall: the tier-1 stage buffer (freed when no tier-1 expert is left)
    int queue_depth = 0;        // fall: waiting requests (0 = a session close may promote)
    std::vector<SlabIn> slabs;  // every slab, coldest first (the order of the load)
};
struct ReserveOut {
    int n_demote = 0;           // rise: the coldest resident slabs to demote, before the step
    int n_promote = 0;          // fall: the hottest demoted slabs to promote, from the end of the list
    bool short_ = false;        // rise: all resident slabs are demoted and the budget is still short
    bool prune_graphs = false;  // fall: S_new < S_old: destroy the graphs and lend the rings of the higher slots
    bool free_t1stage = false;  // fall: no demoted slab is left: free the stage buffer
    bool held = false;          // fall: queue_depth > 0 suppressed the whole fall step
};
inline int64_t reserve_rem_b(const ReserveState& s, int64_t cur_v, int64_t cur_f) {
    const int64_t held = std::max<int64_t>(0, cur_v - cur_f);
    return std::max<int64_t>(s.g_swap_b + s.step_move_b, s.reserve_b - held);
}
inline ReserveOut plan_reserve_rise(const ReserveState& s) {
    ReserveOut o;
    int64_t cur_v = s.v_clean_b, cur_f = s.free_b;
    size_t i = 0;
    for (;;) {
        const int64_t need = s.step_inc_b + reserve_rem_b(s, cur_v, cur_f);
        if (cur_v - s.step_inc_b >= s.reserve_b && cur_f >= need) return o;
        while (i < s.slabs.size() && s.slabs[i].state != kResident) ++i;
        if (i >= s.slabs.size()) { o.short_ = true; return o; }
        cur_v += s.slabs[i].bytes;
        cur_f += s.slabs[i].bytes;
        ++o.n_demote;
        ++i;
    }
}
inline ReserveOut plan_reserve_fall(const ReserveState& s, int S_old, int S_new) {
    ReserveOut o;
    if (s.queue_depth > 0) { o.held = true; return o; }   // never mid-burst: a promote copy is about 20 ms
    o.prune_graphs = S_new < S_old;
    int64_t cur_v = s.v_clean_b, cur_f = s.free_b + (o.prune_graphs ? s.graph_back_b : 0);
    const int64_t rem = reserve_rem_b(s, cur_v, cur_f);
    int demoted = 0;
    for (const SlabIn& x : s.slabs) demoted += (x.state == kDemoted) ? 1 : 0;
    for (size_t i = s.slabs.size(); i-- > 0 && demoted > 0;) {
        if (s.slabs[i].state != kDemoted) continue;
        // U-B3a-4h change 1 (ESC-REH6-P3.md 3.2): the promote of the LAST demoted slab frees the tier-1 stage buffer before it (the engine does it), so that slab's free test counts the buffer.
        const int64_t credit = (demoted == 1) ? s.t1stage_b : 0;
        if (cur_v - s.slabs[i].bytes < s.reserve_b || cur_f + credit - s.slabs[i].bytes < rem) break;
        cur_v -= s.slabs[i].bytes;
        cur_f -= s.slabs[i].bytes;
        ++o.n_promote;
        --demoted;
    }
    o.free_t1stage = (demoted == 0 && s.t1stage_b > 0 && o.n_promote > 0);
    return o;
}
inline ReserveOut fall_plan(const ReserveState& rs, int64_t reserve_after_b, int S_new, bool* used_after) {
    if (used_after) *used_after = false;
    if (reserve_after_b >= 0 && reserve_after_b != rs.reserve_b) {
        ReserveState a = rs;
        a.reserve_b = reserve_after_b;
        const ReserveOut oa = plan_reserve_fall(a, S_new, S_new);
        int demoted = 0;
        for (const SlabIn& x : rs.slabs) demoted += (x.state == kDemoted) ? 1 : 0;
        if (!oa.held && demoted > 0 && oa.n_promote >= demoted) { if (used_after) *used_after = true; return oa; }
    }
    return plan_reserve_fall(rs, S_new, S_new);
}
inline int64_t session_ctx(int n_now, int n_old, int64_t hiwater, int64_t base) {
    return n_now < n_old ? hiwater : (hiwater > base ? hiwater : base);
}
inline bool release_due(const ReserveState& rs, const ReserveOut& o) {
    if (o.held) return false;
    ReserveState a = rs;
    a.free_b = INT64_MAX / 4;
    a.queue_depth = 0;
    return plan_reserve_fall(a, 1, 1).n_promote > o.n_promote;
}
inline ReserveOut more_promotes(const ReserveOut& a, const ReserveOut& b) {
    return (!b.held && b.n_promote > a.n_promote) ? b : a;
}
inline std::string fall_trace_tail(double f_before, double f_pruned, double f_shrunk, double f_released, int g_before, int g_after, int stage_credit) {
    char b[320], rel[32];
    if (f_released < 0.0) std::snprintf(rel, sizeof rel, "-"); else std::snprintf(rel, sizeof rel, "%.1f MiB", f_released);
    std::snprintf(b, sizeof b, "; free_before_prune %.1f MiB free_after_prune %.1f MiB free_after_shrink %.1f MiB free_after_release %s graphs_before %d graphs_after %d stage_credit %d",
                  f_before, f_pruned, f_shrunk, rel, g_before, g_after, stage_credit);
    return std::string(b);
}

}  // namespace one_plan

namespace strata::one::rate {

enum Result : int { kFault = -1, kMeasured = 0, kKept = 1, kNoProbe = 2 };

/* The data rows (folded from one_rate.hpp). A row that is not there or not valid is a fault with its name (one_res_row). */
struct Rows {
    int rounds = 0, reps = 0;                 // pair.rate.rounds: the rounds of a probe (the least is kept). pair.rate.reps: the calls of a round (the median is kept)
    double warm_ms = 0, tol = 0, gain = 0;    // pair.rate.warm_ms: the warm-up of the processor. pair.rate.tol: how far a stored row may be off. pair.rate.gain: how much faster STAGE must be (a share)
    double disk_bps = 0;                      // the family sets it from the PC profile (bytes a second). 0: one timed read
};
inline bool rows_read(const strata_oc_facts* f, Rows* w, FILE* log) {
    double rounds = 0, reps = 0;
    if (f == nullptr || w == nullptr) return false;
    int bad = 0;
    bad |= one_res_row(f, "pair.rate.rounds", 1, 64, &rounds, log) != 0;
    bad |= one_res_row(f, "pair.rate.reps", 1, 64, &reps, log) != 0;
    bad |= one_res_row(f, "pair.rate.warm_ms", 0, 10000, &w->warm_ms, log) != 0;
    bad |= one_res_row(f, "pair.rate.tol", 0.01, 10, &w->tol, log) != 0;
    bad |= one_res_row(f, "pair.rate.gain", 0, 1, &w->gain, log) != 0;
    w->rounds = (int) rounds;
    w->reps = (int) reps;
    return bad == 0;
}

/* The key of a class: the form of DS:13676 and DS:12892 of the tag. The build id and the pack are in it: a stored verdict does not bind a later build.
 * fmt names the format and the body size of the class (DS:12880: "... 8687616 B"): a stored rate is bytes a ms for that size. */
inline std::string key(const char* build, const char* pack, const char* card, const char* fmt, int threads, int readers) {
    return std::string(build) + " | " + pack + " | " + card + " | " + fmt + " | " + std::to_string(threads) + " threads, " + std::to_string(readers) + " readers";
}
inline const char kPrefix[] = "pair.rate.k.";
inline const char* const kField[7] = {"r_cpu", "o_cpu", "r_link", "o_stage", "t_card", "disk", "stage_on"};
/* The name of a row of a class. A character that is not a letter, a digit, '.', '-' or '/' becomes '_': a line of the file has one name and one value. */
inline std::string row(const std::string& key, const char* field) {
    std::string s = kPrefix;
    for (char ch : key) s += (std::isalnum((unsigned char) ch) || ch == '.' || ch == '-' || ch == '/') ? ch : '_';
    return s + "." + field;
}
/* The stored rows of a class: the 6 fields in *s and the verdict in *on. false: a row is missing, or the result is not valid. */
inline bool stored(const strata_oc_facts* f, const std::string& key, OnePairRates* s, bool* on) {
    double v[7];
    for (int i = 0; i < 7; ++i)
        if (!strata_oc_get_dbl(f, row(key, kField[i]).c_str(), &v[i])) return false;
    s->r_cpu = v[0]; s->o_cpu = v[1]; s->r_link = v[2]; s->o_stage = v[3]; s->t_card = v[4]; s->disk = v[5];
    *on = v[6] != 0.0;
    return one_pairs_ok(s) != 0;
}
inline void put(strata_oc_facts* f, const std::string& key, const OnePairRates& s, bool on) {
    const double v[7] = {s.r_cpu, s.o_cpu, s.r_link, s.o_stage, s.t_card, s.disk, on ? 1.0 : 0.0};
    for (int i = 0; i < 7; ++i) strata_oc_set_dbl(f, row(key, kField[i]).c_str(), v[i]);
}

/* One lane: the least of the rounds of a call with 1 body and with 3 bodies (interference only adds time). A body costs half the step from 1 to 3 and at least a
 * sixth of the 3; a call costs the rest (DS:13545-13546). false: a call failed. */
template <class F>
inline bool lane(F ms, int rounds, double* per_body, double* per_call) {
    double t1 = 1e30, t3 = 1e30;
    for (int i = 0; i < rounds; ++i) {
        const double a = ms(1), b = ms(3);
        if (!(a > 0) || !(b > 0)) return false;
        t1 = std::min(t1, a); t3 = std::min(t3, b);
    }
    *per_body = std::max(0.5 * (t3 - t1), t3 / 6.0);
    *per_call = std::max(0.0, t1 - *per_body);
    return true;
}

/* The 6 numbers of the class (DS:13530-13576). disk_file: the value that stays when no profile rate and no timed read give one. */
struct Costs { double c = 0, oc = 0, p = 0, op = 0, g = 0, disk = 0; };
template <class P>
inline bool measure(P& p, const Rows& w, long long bytes, int room, double disk_file, Costs* k) {
    for (double spent = 0; spent < w.warm_ms;) {   // an idle processor ramps its clocks up (DS:13539)
        const double x = p.cpu_ms(3, 1);
        if (!(x > 0)) return false;
        spent += x;
    }
    if (!lane([&](int n) { return p.cpu_ms(n, w.reps); }, w.rounds, &k->c, &k->oc)) return false;
    if (!(p.stage_ms(3, 1) > 0)) return false;   // the link and the readers awake (DS:13549)
    if (!lane([&](int n) { return p.stage_ms(n, w.reps); }, w.rounds, &k->p, &k->op)) return false;
    const int ng = std::min(room, p.bodies());   // each slot that the card run reads holds a body (DS:13559-13560)
    if (ng < 1 || !(p.stage_ms(ng, 1) > 0)) return false;
    const double g0 = p.card_ms(0), gn = p.card_ms(ng);
    if (g0 < 0 || gn < 0) return false;
    k->g = std::max(0.0, (gn - g0) / ng);
    k->disk = w.disk_bps > 0 ? 1000.0 * (double) bytes / w.disk_bps : p.disk_ms();
    if (!(k->disk > 0)) k->disk = disk_file;
    return true;
}

/* The start check of a stored row (DS:13693-13702): 3 bodies on each lane after one warm call. Kept when each time is inside the share tol of the stored time. */
template <class P>
inline bool holds(P& p, const Rows& w, const OnePairRates& s, long long bytes) {
    (void) p.cpu_ms(3, w.reps);
    (void) p.stage_ms(3, 1);
    const double tc = p.cpu_ms(3, w.reps), ts = p.stage_ms(3, w.reps);
    const double wc = s.o_cpu + 3.0 * (double) bytes / s.r_cpu, ws = s.o_stage + 3.0 * (double) bytes / s.r_link, f = 1.0 + w.tol;
    return tc > 0 && ts > 0 && tc < f * wc && tc > wc / f && ts < f * ws && ts > ws / f;
}

/* The start of one class. r: in = the file rows of the pair; out = the rates and max_stage. bytes: the size of the body of the class. room: the stage slots (section 4.5).
 * kMeasured: the rows are written. kKept: the stored rows hold. kNoProbe: room 0. kFault: max_stage 0, no row. */
template <class P>
inline int start(P& p, const Rows& w, const std::string& key, long long bytes, int room, strata_oc_facts* f, OnePairRates* r, FILE* log) {
    OnePairRates s = *r, t = *r;
    bool on = false;
    r->max_stage = 0;
    auto fail = [&](const char* why) {
        if (log != nullptr) std::fprintf(log, "[one-rate] %s: %s: max_stage 0, the route is CPU for this class\n", key.c_str(), why);
        return (int) kFault;
    };
    if (room < 1) return kNoProbe;
    if (bytes < 1 || f == nullptr || w.rounds < 1 || w.reps < 1) return fail("an argument is not valid");
    if (stored(f, key, &t, &on) && holds(p, w, t, bytes)) {
        t.max_stage = on ? room : 0;
        *r = t;
        return kKept;
    }
    Costs k;
    if (!measure(p, w, bytes, room, s.disk, &k)) return fail("a probe call failed");
    s.r_cpu = (double) bytes / k.c; s.o_cpu = k.oc; s.r_link = (double) bytes / k.p; s.o_stage = k.op; s.t_card = k.g; s.disk = k.disk;
    if (!one_pairs_ok(&s)) return fail("the rates are not valid (the file rows of the pair give t_link and t_row)");
    OnePairRates arm = s;
    double a = 1e30, b = 1e30;   // the least of the rounds, for the processor and for STAGE
    for (int i = 0; i < w.rounds; ++i) {
        arm.max_stage = 0;
        const double x = p.token_ms(arm);
        arm.max_stage = room;
        const double y = p.token_ms(arm);
        if (!(x > 0) || !(y > 0)) return fail("a token run failed");
        a = std::min(a, x); b = std::min(b, y);
    }
    on = b <= a * (1.0 - w.gain);
    s.max_stage = on ? room : 0;
    put(f, key, s, on);
    *r = s;
    return kMeasured;
}

/* The rows of all classes to a file, in the form of strata_oc_load_kv (a line "name value"), through a temporary file. replace(from, to) renames from to to and
 * replaces to when it is there (the OS call is the caller's: ds4_os.hpp replace_file). */
template <class Replace>
inline bool save(const strata_oc_facts* f, const char* path, Replace replace) {
    const std::string tmp = std::string(path) + ".tmp";
    std::FILE* o = std::fopen(tmp.c_str(), "w");
    if (o == nullptr) return false;
    bool ok = true;
    for (int i = 0; i < f->n; ++i)
        if (std::strncmp(f->a[i].k, kPrefix, sizeof kPrefix - 1) == 0) ok = std::fprintf(o, "%s %s\n", f->a[i].k, f->a[i].v) > 0 && ok;
    ok = std::fclose(o) == 0 && ok;
    if (ok && replace(tmp, std::string(path))) return true;
    std::remove(tmp.c_str());
    return false;
}

}  // namespace strata::one::rate
#endif  /* __cplusplus */
#endif  /* STRATA_ONE_PLACE_HPP */
