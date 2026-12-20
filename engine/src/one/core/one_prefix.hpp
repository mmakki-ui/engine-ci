/* core/one_prefix.hpp - one/core2: the prefix decision of the ONE ENGINE core (merge step 2, 28 Nov 2026).
 * The SAME bytes are in the Inkling2 tree and in the DeepSeek tree. Host code only. It compiles as C and as C++ (no C++ type).
 * It holds no engine type, no model constant and no PC constant (STANDING-RULES 7): the limits are arguments.
 *
 * A prefix cache keeps the state of an engine at the end of a token list (a "kept start"), so that a later prompt that begins
 * with these tokens reads only the rest. This file decides WHICH kept start a prompt takes and WHICH kept start goes when the
 * store is full. The state bytes, the save and the load stay in each engine. An engine gives its store as views:
 *   strata_pfx_ent  tok, n: the tokens of the kept start; bytes: the size of its state; used: the use clock (larger = later);
 *                   skip: 1 when the engine cannot use this kept start for this prompt (its own reason).
 * The rules (each one is a pure function of its arguments):
 *   common(a, b)                        the count of equal leading tokens.
 *   holds(e, prompt, floor, tail)       1: skip is 0, n > floor, n + tail <= the prompt length, and the prompt begins with e.
 *   find(e[], prompt, floor, tail)      the index of the longest entry that holds. Equal lengths: the first one. None: -1.
 *   victim(e[], keep_max, budget)       -1 while the count is 1 or less, or the count <= keep_max and the bytes sum <= budget.
 *                                       If not: the index of the entry with the smallest use clock (equal clocks: the first one).
 * Switch, read one time by the adapter of each engine: STRATA_ONE_PFX. 1: on. Unset, empty or 0: off (the adapter calls no
 * rule; the engine runs its parent lines). Another value: one [one-fault] line, then exit 2 (one/kv).
 * Records, on the log file with the switch on: "[one-pfx] " and one JSON object. tp ON (one time), FIND, HOLD, COMMON, VICTIM.
 */
#ifndef STRATA_ONE_PREFIX_HPP
#define STRATA_ONE_PREFIX_HPP

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "one_core.hpp"
#include "one_state.hpp"   /* one/kv (WP7): strata_one_fault, strata_one_fatal_exit */
#include "one_place.hpp"   /* U-ADAPT-CORE: one_row (the kept data row pair.prefix.radix_grain) */
#include <stdlib.h>

typedef struct strata_pfx_ent {
    const int32_t* tok;
    size_t n;
    unsigned long long bytes;
    unsigned long long used;
    int skip;
} strata_pfx_ent;

/* The value of a switch text. -1: unset or empty. 0: "0". 1: "1". Another text: the one fault rule (exit 2). */
static inline int strata_pfx_value(const char* s, const char* name, FILE* log) {
    if (s == NULL || *s == '\0') return -1;
    if (strcmp(s, "1") == 0) return 1;
    if (strcmp(s, "0") == 0) return 0;
    char why[160];   /* one/kv (WP7): the one fault rule */
    snprintf(why, sizeof why, "the value \"%.64s\" is not 0 or 1: stop (exit 2)", s);
    strata_one_fault(log != NULL ? log : stderr, name, why);
    strata_one_fatal_exit(2);
    exit(2);
}

static inline int strata_pfx_on(FILE* log) { return strata_pfx_value(strata_one_env("STRATA_ONE_PFX"), "STRATA_ONE_PFX", log); }

static inline size_t strata_pfx_common(const int32_t* a, size_t na, const int32_t* b, size_t nb) {
    size_t c = 0;
    while (c < na && c < nb && a[c] == b[c]) ++c;
    return c;
}

static inline int strata_pfx_holds(const strata_pfx_ent* e, const int32_t* prompt, size_t np, size_t floor, size_t tail) {
    if (e->skip != 0 || e->n == 0 || e->n <= floor) return 0;
    if (e->n > np || np - e->n < tail) return 0;
    return strata_pfx_common(e->tok, e->n, prompt, np) == e->n;
}

static inline int strata_pfx_find(const strata_pfx_ent* e, size_t n, const int32_t* prompt, size_t np, size_t floor, size_t tail) {
    int best = -1;
    size_t i;
    for (i = 0; i < n; ++i) {
        if (best >= 0 && e[i].n <= e[best].n) continue;
        if (strata_pfx_holds(&e[i], prompt, np, floor, tail)) best = (int) i;
    }
    return best;
}

static inline int strata_pfx_victim(const strata_pfx_ent* e, size_t n, size_t keep_max, unsigned long long budget) {
    unsigned long long total = 0;
    size_t i, lru = 0;
    if (n <= 1) return -1;
    for (i = 0; i < n; ++i) total += e[i].bytes;
    if (n <= keep_max && total <= budget) return -1;
    for (i = 1; i < n; ++i)
        if (e[i].used < e[lru].used) lru = i;
    return (int) lru;
}

/* One record. n: the entries. np: the prompt length. idx: the entry of the result (-1: none). len: the tokens of the result. */
static inline void strata_pfx_rec(FILE* log, const char* engine, const char* tp, size_t n, size_t np, size_t floor, size_t tail,
                                  int idx, size_t len) {
    if (log == NULL) return;
    fprintf(log, "[one-pfx] {\"v\":1,\"tp\":\"%s\",\"engine\":\"%s\",\"n\":%llu,\"np\":%llu,\"floor\":%llu,\"tail\":%llu,\"idx\":%d,\"len\":%llu}\n",
            tp, engine, (unsigned long long) n, (unsigned long long) np, (unsigned long long) floor, (unsigned long long) tail, idx,
            (unsigned long long) len);
}

static inline void strata_pfx_rec_on(FILE* log, const char* engine, const char* src) {
    if (log == NULL) return;
    fprintf(log, "[one-pfx] {\"v\":1,\"tp\":\"ON\",\"engine\":\"%s\",\"src\":\"%s\"}\n", engine, src);
}

/* ---- one/para-radix (PORT-PARA lever RADIX, Mo's paradigm idea R1 of 27 Nov 2026; batch57/PARADIGM.md section R1). ASD-STE100.
 * The radix form of this prefix store. It is NOT a second prefix path: it uses the entries, the holds rule and find of this file.
 * A radix tree keeps a node at each point where two token lists part (the branch). Here the kept starts are the nodes. The rule below
 * gives the engine the branch of a new prompt, so that the read keeps a start there. The next prompt that parts at the same point
 * then finds a kept start with strata_pfx_find (the parent rule). The state at a kept start is the state of the parent read at that
 * position, so the answers stay equal (class A, the same restore path as the parent shared start).
 *   branch(e[], prompt)                   the longest count of equal leading tokens of the prompt and one entry (skip 0). idx: that entry.
 *   radix_at(parent, ...)                 parent >= 0: parent (the request asked for its own point). Else the branch, down to a multiple
 *                                         of grain, when it is above from, at least min_len, leaves tail tokens to read and is not kept
 *                                         yet. Else -1 (= the parent value -1).
 * Switch: STRATA_ONE_PFX_RADIX. 1: on. Unset, empty or 0: off (the adapters call no radix rule; the parent runs). Another value: the
 * one fault rule (exit 2). STRATA_ONE_PFX_RADIX_GRAIN=<1..65536> (default: the row pair.prefix.radix_grain; U-ADAPT-CORE): the grain of a branch point. A bad value, or no value and no row: exit 2.
 * Records with the switch on: "[one-pfx] " tp BRANCH (idx, len = the branch) and tp RADIX (len = the point that the read keeps, -1: none).
 */
static inline int strata_pfx_radix_on(FILE* log) {
    return strata_pfx_value(strata_one_env("STRATA_ONE_PFX_RADIX"), "STRATA_ONE_PFX_RADIX", log);
}

static inline size_t strata_pfx_radix_grain(FILE* log) {
    const char* s = strata_one_env("STRATA_ONE_PFX_RADIX_GRAIN");
    unsigned long v = 0;
    const char* p;
    if (s == NULL || *s == '\0') {
        const double g = one_row("pair.prefix.radix_grain");   /* U-ADAPT-CORE: the row (the box carries 64); no row = a fault, not a number of the code */
        if (g >= 1.0 && g <= 65536.0) return (size_t) g;
        strata_one_fault(log != NULL ? log : stderr, "STRATA_ONE_PFX_RADIX_GRAIN", "no switch value and no row pair.prefix.radix_grain (1..65536): stop (exit 2)");
        strata_one_fatal_exit(2);
        exit(2);
    }
    for (p = s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9' || v > 65536UL) { v = 0; break; }
        v = v * 10UL + (unsigned long) (*p - '0');
    }
    if (v < 1UL || v > 65536UL) {
        char why[160];
        snprintf(why, sizeof why, "the value \"%.64s\" is not 1..65536: stop (exit 2)", s);
        strata_one_fault(log != NULL ? log : stderr, "STRATA_ONE_PFX_RADIX_GRAIN", why);
        strata_one_fatal_exit(2);
        exit(2);
    }
    return (size_t) v;
}

static inline size_t strata_pfx_branch(const strata_pfx_ent* e, size_t n, const int32_t* prompt, size_t np, int* idx) {
    size_t best = 0, i;
    int bi = -1;
    for (i = 0; i < n; ++i) {
        size_t c;
        if (e[i].skip != 0 || e[i].n == 0) continue;
        c = strata_pfx_common(e[i].tok, e[i].n, prompt, np);
        if (c > best) { best = c; bi = (int) i; }
    }
    if (idx != NULL) *idx = bi;
    return best;
}

static inline long long strata_pfx_radix_at(long long parent, const strata_pfx_ent* e, size_t n, const int32_t* prompt, size_t np,
                                            size_t from, size_t min_len, size_t tail, size_t grain) {
    size_t b, i;
    if (parent >= 0) return parent;
    b = strata_pfx_branch(e, n, prompt, np, NULL);
    if (grain > 1) b -= b % grain;
    if (b <= from || b < min_len || b + tail > np) return -1;
    for (i = 0; i < n; ++i)
        if (e[i].n == b && strata_pfx_common(e[i].tok, e[i].n, prompt, np) == b) return -1;   /* the node is kept already */
    return (long long) b;
}


#endif /* STRATA_ONE_PREFIX_HPP */
