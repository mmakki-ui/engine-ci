/* core/one_lookup.hpp - WP9, 29 Nov 2026. Body of the frozen interface of WP0 (plan 2.1). ASD-STE100.
 * One lookup drafter behind the drafter port (core/one_drafter.hpp). Compiles as C11 and as C++17. Host code only.
 * It has no engine type, no model name and no lever switch name. The engine adapters give the switch names as data.
 * Two source rules, as data (table one_lookup_rules):
 *   "suffix": the rule of the upstream class strata::spec::SuffixDrafter (engine/src/spec/suffix_drafter.cpp).
 *             Key: 3 tokens, mixed hash. Index: the 4 most recent end positions of each key, indexed at observe time.
 *             Source: the longest match (the most recent one on a tie). A match shorter than max(3, min_n) gives no offer.
 *   "suffix_agree": the suffix rule with the agreement variant of the DeepSeek lane (every candidate of at least the floor, longest
 *             first, newer first on a tie; the offer is the leading tokens on which the top 3 agree; last_match is 0 for an empty offer).
 *   "ngram":  the rule of ink_lkp.h (Inkling2). Key: the last min_n tokens, FNV-1a hash. Index: the most recent position.
 *             Indexed at propose time, only the windows that end before the last token. The tokens are compared (a hash
 *             collision gives no offer). Offer at most 64 tokens. The gate of rule 2 of ink_lkp.h is part of this rule.
 * open(kind, min_n, max_n): suffix: min_n and max_n are min_match and max_match of the upstream class.
 *                           ngram:  min_n is the key length NMIN; max_n is the backward extend beyond the key (64).
 * Differences from the old code, on purpose: none in the result. The table of "suffix" has a fixed size (as upstream);
 * the table of "ngram" grows (as the old unordered_map).
 */
#ifndef STRATA_ONE_LOOKUP_HPP
#define STRATA_ONE_LOOKUP_HPP

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "one_drafter.hpp"
#include "one_place.hpp"   /* U-ADAPT-CORE: one_row (the kept data row pair.lookup.gate_decay) */

#define ONE_LK_KEYMAX   64
#define ONE_LK_WAYS_MAX 4

enum { ONE_LK_HASH_MIX3 = 1, ONE_LK_HASH_FNV = 2 };

typedef struct {
    const char* name;
    int key_len;        /* tokens of the key; 0 = take min_n of open() */
    int ways;           /* positions kept for each key */
    int hash;           /* ONE_LK_HASH_* */
    int lazy;           /* 0: index at observe; 1: index at propose, windows that end before the last token */
    int fixed;          /* 1: table size fixed at open (a full table skips the insert); 0: the table grows */
    int floor_abs;      /* match floor = max(floor_abs, min_n); 0 = the key length */
    int cap_plus_key;   /* 0: backward compare cap = max(min_n, max_n); 1: cap = key length + max_n */
    int offer_cap;      /* 0 = none; else the offer is cut to this count */
    int gate;           /* 1: the gate of rule 2 of ink_lkp.h is on */
    int agree;          /* 0 = none; else the offer is the leading tokens on which the top N matches (longest first) agree */
} one_lookup_rule;

static const one_lookup_rule one_lookup_rules[] = {
    /* name           key ways hash              lazy fixed floor cap+key offer gate agree */
    { "suffix",       3,  4,   ONE_LK_HASH_MIX3, 0,   1,    3,    0,      0,    0,   0 },
    { "ngram",        0,  1,   ONE_LK_HASH_FNV,  1,   0,    0,    1,      64,   1,   0 },
    { "suffix_agree", 3,  4,   ONE_LK_HASH_MIX3, 0,   1,    3,    0,      0,    0,   3 },   /* the agreement variant of the suffix rule */
};

typedef struct {
    uint64_t key;
    uint32_t pos[ONE_LK_WAYS_MAX];   /* end positions (index of the last token of the key), most recent first */
    uint8_t n;                       /* 0 = empty slot */
} one_lookup_slot;

typedef struct one_lookup {
    one_lookup_rule rule;
    int key_len, floor, cap;
    int32_t* hist;
    size_t n, hcap;
    one_lookup_slot* tab;
    size_t tcap, mask, used;
    size_t next_p;                   /* lazy rule: the next end position to index */
    int last_match;
    double decay, k0;
    int mix;
    double g[3];
    int cls;
    double e;
} one_lookup;

/* ---- port-side switch map: rows are data of the adapter ---- */
typedef struct { const char* core_sw; const char* lever_sw; const char* val; } one_lookup_swrow;

static inline int one_lookup_map(const one_lookup_swrow* rows, int n, FILE* log) {
    int i;
    for (i = 0; i < n; ++i)
        if (strata_dr_map_env(rows[i].core_sw, rows[i].lever_sw, rows[i].val, log) != 0) return -1;
    return 0;
}

/* ---- internals ---- */
static inline uint64_t one_lk_mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

static inline uint64_t one_lk_key(const one_lookup* h, const int32_t* H, size_t end) {
    if (h->rule.hash == ONE_LK_HASH_MIX3) {
        const uint64_t a = (uint32_t)H[end - 2], b = (uint32_t)H[end - 1], c = (uint32_t)H[end];
        return one_lk_mix(a * 0x9E3779B97F4A7C15ull ^ one_lk_mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
    } else {
        uint64_t x = 1469598103934665603ull;
        size_t i, b = end + 1 - (size_t)h->key_len;
        for (i = 0; i < (size_t)h->key_len; ++i) { x ^= (uint32_t)H[b + i]; x *= 1099511628211ull; }
        return x;
    }
}

static inline int one_lk_grow(one_lookup* h) {
    const size_t nc = h->tcap * 2;
    size_t i;
    one_lookup_slot* nt = (one_lookup_slot*)calloc(nc, sizeof(one_lookup_slot));
    if (nt == NULL) return -1;
    for (i = 0; i < h->tcap; ++i) {
        const one_lookup_slot* s = &h->tab[i];
        size_t j;
        if (s->n == 0) continue;
        for (j = (size_t)(s->key & (nc - 1));; j = (j + 1) & (nc - 1))
            if (nt[j].n == 0) { nt[j] = *s; break; }
    }
    free(h->tab);
    h->tab = nt;
    h->tcap = nc;
    h->mask = nc - 1;
    return 0;
}

/* Returns the slot of key. insert=1: an empty slot is claimed (the caller sets n >= 1 at once). NULL: not found, or full. */
static inline one_lookup_slot* one_lk_find(one_lookup* h, uint64_t key, int insert) {
    size_t i, probes;
    if (insert && !h->rule.fixed && (h->used + 1) * 2 > h->tcap && one_lk_grow(h) != 0) return NULL;
    for (i = (size_t)(key & h->mask), probes = 0; probes <= h->mask; i = (i + 1) & h->mask, ++probes) {
        one_lookup_slot* s = &h->tab[i];
        if (s->n > 0 && s->key == key) return s;
        if (s->n == 0) {
            if (!insert) return NULL;
            s->key = key;
            return s;
        }
    }
    return NULL;
}

static inline void one_lk_index_end(one_lookup* h, const int32_t* H, size_t end) {
    int w;
    one_lookup_slot* s;
    if (end + 1 < (size_t)h->key_len) return;
    s = one_lk_find(h, one_lk_key(h, H, end), 1);
    if (s == NULL) return;
    for (w = h->rule.ways - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
    s->pos[0] = (uint32_t)end;
    if (s->n == 0) h->used++;
    if (s->n < h->rule.ways) ++s->n;
}

static inline int one_lk_hist_room(one_lookup* h, size_t more) {
    if (h->n + more > h->hcap) {
        size_t nc = h->hcap ? h->hcap : 1024;
        int32_t* nh;
        while (nc < h->n + more) nc *= 2;
        nh = (int32_t*)realloc(h->hist, nc * sizeof(int32_t));
        if (nh == NULL) return -1;
        h->hist = nh;
        h->hcap = nc;
    }
    return 0;
}

static inline void one_lk_gate_reset(one_lookup* h) {
    int i;
    for (i = 0; i < 3; ++i) h->g[i] = h->k0;
    h->cls = -1;
    h->e = 1.0;
}

/* ---- the frozen interface (plan 2.1), body ---- */
static inline void one_lookup_close(one_lookup* h) {
    if (h == NULL) return;
    free(h->hist);
    free(h->tab);
    free(h);
}

/* capacity_tokens: size of the fixed table of a "fixed" rule (upstream default 1<<19); 0 = the default. A growing rule ignores it. */
static inline one_lookup* one_lookup_open_cap(const char* kind, int min_n, int max_n, size_t capacity_tokens) {
    one_lookup* h = NULL;
    size_t k, cap;
    int found = -1;
    if (kind == NULL) return NULL;
    for (k = 0; k < sizeof(one_lookup_rules) / sizeof(one_lookup_rules[0]); ++k)
        if (strcmp(kind, one_lookup_rules[k].name) == 0) found = (int)k;
    if (found < 0) return NULL;
    h = (one_lookup*)calloc(1, sizeof(one_lookup));
    if (h == NULL) return NULL;
    h->rule = one_lookup_rules[found];
    h->key_len = h->rule.key_len > 0 ? h->rule.key_len : min_n;
    if (h->key_len < 1 || h->key_len > ONE_LK_KEYMAX) { free(h); return NULL; }
    if (h->rule.floor_abs > 0) h->floor = min_n > h->rule.floor_abs ? min_n : h->rule.floor_abs;   /* upstream: max(3, min_match) */
    else h->floor = h->key_len;
    if (h->rule.cap_plus_key) h->cap = h->key_len + max_n;
    else h->cap = max_n > min_n ? max_n : min_n;   /* upstream: max(min_match, max_match) with the RAW min_match */
    h->decay = one_row("pair.lookup.gate_decay");   /* U-ADAPT-CORE: the row (the box carries 0.75); one_lookup_gate_set gives the live value */
    h->k0 = 1.0;
    h->mix = 0;
    if (h->rule.fixed) {
        if (capacity_tokens == 0) capacity_tokens = (size_t)1 << 19;
        cap = 1;
        while (cap < capacity_tokens * 2) cap <<= 1;
    } else {
        cap = 1024;
    }
    h->tab = (one_lookup_slot*)calloc(cap, sizeof(one_lookup_slot));
    if (h->tab == NULL) { free(h); return NULL; }
    h->tcap = cap;
    h->mask = cap - 1;
    h->next_p = (size_t)h->key_len - 1;
    one_lk_gate_reset(h);
    return h;
}

static inline one_lookup* one_lookup_open(const char* kind, int min_n, int max_n) {
    return one_lookup_open_cap(kind, min_n, max_n, 0);
}

static inline void one_lookup_reset(one_lookup* h) {
    if (h == NULL) return;
    h->n = 0;
    memset(h->tab, 0, h->tcap * sizeof(one_lookup_slot));
    h->used = 0;
    h->next_p = (size_t)h->key_len - 1;
    h->last_match = 0;
    one_lk_gate_reset(h);
}

static inline one_lookup* one_lookup_clone(const one_lookup* s) {
    one_lookup* h;
    if (s == NULL) return NULL;
    h = (one_lookup*)malloc(sizeof(one_lookup));
    if (h == NULL) return NULL;
    *h = *s;
    h->hist = NULL;
    h->tab = (one_lookup_slot*)malloc(s->tcap * sizeof(one_lookup_slot));
    if (h->tab == NULL) { free(h); return NULL; }
    memcpy(h->tab, s->tab, s->tcap * sizeof(one_lookup_slot));
    h->hcap = 0;
    h->n = 0;
    if (s->hist != NULL) {   /* the form of ink_lkp.h keeps no copy of the history */
        if (one_lk_hist_room(h, s->n) != 0) { free(h->tab); free(h); return NULL; }
        if (s->n > 0) memcpy(h->hist, s->hist, s->n * sizeof(int32_t));
    }
    h->n = s->n;
    return h;
}

/* Gate settings of the "ngram" rule (INK_LKP_DECAY, INK_LKP_K0, INK_LKP_MIX): the gate restarts. */
static inline void one_lookup_gate_set(one_lookup* h, double decay, double k0, int mix) {
    if (h == NULL) return;
    h->decay = decay;
    h->k0 = k0;
    h->mix = mix != 0;
    one_lk_gate_reset(h);
}

static inline void one_lookup_observe(one_lookup* h, const int* tokens, int n) {
    int i;
    if (h == NULL || tokens == NULL || n <= 0) return;
    if (one_lk_hist_room(h, (size_t)n) != 0) return;
    for (i = 0; i < n; ++i) {
        h->hist[h->n++] = tokens[i];
        if (!h->rule.lazy) one_lk_index_end(h, h->hist, h->n - 1);
    }
}

/* H, L: the history. The observe path gives the own copy; the form of ink_lkp.h gives the buffer of the caller. */
static inline int one_lk_run(one_lookup* h, const int32_t* H, size_t L, int kmax, int32_t* out) {
    size_t cur, best_end = 0, q;
    int best_len = 0, w, k;
    const one_lookup_slot* s;
    h->last_match = 0;
    h->cls = -1;
    if (h->rule.offer_cap > 0 && kmax > h->rule.offer_cap) kmax = h->rule.offer_cap;
    if (out == NULL || kmax <= 0 || L < (size_t)h->key_len + 1) return 0;
    cur = L - 1;
    if (h->rule.lazy)
        while (h->next_p < cur) { one_lk_index_end(h, H, h->next_p); h->next_p++; }
    s = one_lk_find(h, one_lk_key(h, H, cur), 0);
    if (s == NULL) return 0;
    for (w = 0; w < (int)s->n; ++w) {
        const size_t p = s->pos[w];
        int len = 0;
        if (p >= cur) continue;   /* the current suffix itself */
        while (len < h->cap && (size_t)len <= p && H[p - (size_t)len] == H[cur - (size_t)len]) ++len;
        if (len > best_len) { best_len = len; best_end = p; }   /* most recent first: a tie keeps the newer */
    }
    if (h->rule.agree > 0) {   /* the agreement variant: its own candidate list */
        size_t cend[ONE_LK_WAYS_MAX], j;
        int clen[ONE_LK_WAYS_MAX], m = 0, top, c, i;
        for (w = 0; w < (int)s->n; ++w) {
            const size_t p = s->pos[w];
            int len = 0;
            if (p >= cur) continue;
            while (len < h->cap && (size_t)len <= p && H[p - (size_t)len] == H[cur - (size_t)len]) ++len;
            if (len < h->floor) continue;
            i = m++;
            while (i > 0 && clen[i - 1] < len) { clen[i] = clen[i - 1]; cend[i] = cend[i - 1]; --i; }
            clen[i] = len;
            cend[i] = p;
        }
        if (m == 0) return 0;
        top = m < h->rule.agree ? m : h->rule.agree;
        for (j = 1, k = 0; cend[0] + j <= cur && k < kmax; ++j) {
            const int32_t tok = H[cend[0] + j];
            int ag = 1;
            for (c = 1; c < top && ag; ++c) ag = cend[c] + j <= cur && H[cend[c] + j] == tok;
            if (!ag) break;
            out[k++] = tok;
        }
        if (k > 0) h->last_match = clen[0];
        return k;
    }
    if (best_len < h->floor) return 0;
    h->last_match = best_len;
    if (h->rule.gate) h->cls = (best_len < 2 * h->key_len) ? 0 : (best_len < 4 * h->key_len) ? 1 : 2;
    for (q = best_end + 1, k = 0; q <= cur && k < kmax; ++q) out[k++] = H[q];
    return k;
}

static inline int one_lookup_propose(one_lookup* h, int* out, int kmax) {
    if (h == NULL) return 0;
    return one_lk_run(h, h->hist, h->n, kmax, out);
}

/* As propose, for the history followed by extra (not indexed). Eager rules only; a lazy rule gives 0. */
static inline int one_lookup_propose_after(one_lookup* h, const int32_t* extra, int n_extra, int kmax, int32_t* out) {
    size_t n0;
    int k;
    if (h == NULL) return 0;
    if (n_extra <= 0) return one_lk_run(h, h->hist, h->n, kmax, out);
    if (h->rule.lazy || extra == NULL) return 0;
    n0 = h->n;
    if (one_lk_hist_room(h, (size_t)n_extra) != 0) return 0;
    memcpy(h->hist + h->n, extra, (size_t)n_extra * sizeof(int32_t));
    h->n += (size_t)n_extra;
    k = one_lk_run(h, h->hist, h->n, kmax, out);
    h->n = n0;
    return k;
}

/* The form of ink_lkp.h: the caller owns the history hh (L tokens). The history may only grow, else the index restarts.
 * Do not mix with observe() on one handle: this form keeps no copy of the history. */
static inline int one_lookup_propose_hist(one_lookup* h, const int32_t* hh, size_t L, int kmax, int32_t* out) {
    int k;
    if (h == NULL) return 0;
    h->cls = -1;
    h->last_match = 0;
    if (h->rule.offer_cap > 0 && kmax > h->rule.offer_cap) kmax = h->rule.offer_cap;
    if (out == NULL || kmax <= 0 || L < (size_t)h->key_len + 1) return 0;
    if (h->n > L) one_lookup_reset(h);   /* the history got shorter (a new request or a rewind) */
    k = one_lk_run(h, hh, L, kmax, out);   /* the index reads the buffer of the caller, as the old State did; no copy */
    h->n = L;                              /* h->n = the length at the last full call (upto of the old State) */
    return k;
}

static inline int    one_lookup_last_match(const one_lookup* h) { return h != NULL ? h->last_match : 0; }
static inline size_t one_lookup_size(const one_lookup* h) { return h != NULL ? h->n : 0; }
static inline const int32_t* one_lookup_history(const one_lookup* h) { return h != NULL ? h->hist : NULL; }

/* ---- the gate (rule 2 of ink_lkp.h; rule "ngram") ---- */
static inline double one_lookup_gate(const one_lookup* h, int c) { return (h != NULL && c >= 0 && c < 3) ? h->g[c] : 0.0; }
static inline int one_lookup_gate_len(const one_lookup* h) { return (h != NULL && h->cls >= 0) ? (int)h->g[h->cls] + 1 : 0; }
static inline int one_lookup_mix_ok(const one_lookup* h) {
    return h != NULL && h->mix && h->cls >= 0 && (double)((int)h->g[h->cls] + 1) > h->e;
}
static inline int one_lookup_mix_len(const one_lookup* h) { return one_lookup_mix_ok(h) ? (int)h->g[h->cls] + 1 : 0; }
static inline int one_lookup_class(const one_lookup* h) { return h != NULL ? h->cls : -1; }
static inline double one_lookup_mean_emit(const one_lookup* h) { return h != NULL ? h->e : 0.0; }

/* used = offer tokens that can be checked, acc = accepted offer tokens. */
static inline void one_lookup_update(one_lookup* h, int used, int acc) {
    double* g;
    if (h == NULL || h->cls < 0 || used <= 0) return;
    g = &h->g[h->cls];
    if (acc >= used) { const double up = *g + 1.0, mx = (double)h->rule.offer_cap - 1.0; *g = (mx < up) ? mx : up; }
    else *g = h->decay * *g + (1.0 - h->decay) * (double)acc;
    h->cls = -1;
}

/* After each fused step: the gate learns from the emitted tokens, and e follows the emit. */
static inline void one_lookup_learn(one_lookup* h, const int32_t* offer, int n, const int32_t* emitted, int n_emit) {
    int acc = 0;
    if (h == NULL) return;
    if (n_emit <= 0) { h->cls = -1; return; }
    h->e = h->decay * h->e + (1.0 - h->decay) * (double)n_emit;
    if (offer == NULL || emitted == NULL || n <= 0) { h->cls = -1; return; }
    while (acc < n && acc < n_emit && offer[acc] == emitted[acc]) ++acc;
    one_lookup_update(h, n < n_emit ? n : n_emit, acc);
}

/* ---- WP9C: the lookup kind behind the drafter port (core/one_drafter.hpp, struct strata_drafter) ----
 * One port object holds n_slots lookup handles (slot 0 opens at once, the others on the first use). The port verbs of strata_drafter:
 *   open     no file and no tap: it always fits.
 *   propose  eager rule: the chain of the offer after the anchor token (node 0 = the anchor; score 1.0 for each node, the lookup has no
 *            estimate). Returns the node count, or 0 for no draft (as the fallback of the model drafters). A lazy rule gives 0: it reads
 *            the history of the caller (one_lp_propose_hist).
 *   observe  no taps: nothing.
 *   result   the emitted nodes (path, anchor first) go into the history of the slot.
 *   reset    the history and the gate of the slot restart.
 *   save, restore  -1: the lookup keeps no image (the engine feeds the history again).
 *   close    frees the port.
 * The verbs of the lookup data kind (history and gate; the same names on both engines) follow the port verbs.
 * Room for the lever LKT (lookup rows inside the tree, FABLE-LEVER-GAPS.md): the tree form of propose is a later port option. Not built here. */
typedef struct one_lookup_port {
    strata_drafter base;
    strata_dr_needs needs;
    char kind[32];
    int min_n, max_n, n_slots;
    size_t cap;
    int gate_set;
    double decay, k0;
    int mix;
    one_lookup** lk;
} one_lookup_port;

static inline one_lookup* one_lp_at(one_lookup_port* p, int slot) {
    if (p == NULL || slot < 0 || slot >= p->n_slots) return NULL;
    if (p->lk[slot] == NULL) {
        p->lk[slot] = one_lookup_open_cap(p->kind, p->min_n, p->max_n, p->cap);
        if (p->lk[slot] != NULL && p->gate_set) one_lookup_gate_set(p->lk[slot], p->decay, p->k0, p->mix);
    }
    return p->lk[slot];
}
static inline one_lookup* one_lp_peek(const one_lookup_port* p, int slot) {
    return (p != NULL && slot >= 0 && slot < p->n_slots) ? p->lk[slot] : NULL;
}

static inline int one_lp_cb_open(strata_drafter* d, const strata_reader* file, const strata_dr_target* t, char* why, size_t nwhy) {
    (void)d; (void)file; (void)t; (void)why; (void)nwhy;
    return 0;
}
static inline int one_lp_cb_propose(strata_drafter* d, int slot, int32_t anchor_tok, int64_t anchor_pos,
                                    const strata_dr_budget* b, strata_dr_tree* out) {
    one_lookup_port* p = (one_lookup_port*)d->self;
    one_lookup* h = one_lp_at(p, slot);
    int32_t offer[STRATA_DR_MAX_TREE];
    int k, i, lim = STRATA_DR_MAX_TREE - 1;
    (void)anchor_pos;
    if (h == NULL || b == NULL || out == NULL || out->cap < 2 || out->tok == NULL || out->parent == NULL || out->depth == NULL ||
        out->score == NULL || out->src == NULL) return 0;
    if (b->max_nodes > 0 && b->max_nodes - 1 < lim) lim = b->max_nodes - 1;
    if (b->max_depth > 0 && b->max_depth < lim) lim = b->max_depth;
    if (out->cap - 1 < lim) lim = out->cap - 1;
    if (lim < 1 || h->rule.lazy) return 0;
    k = one_lookup_propose_after(h, &anchor_tok, 1, lim, offer);
    if (k <= 0) return 0;
    out->n = k + 1;
    out->tok[0] = anchor_tok;
    out->parent[0] = -1;
    out->depth[0] = 0;
    out->score[0] = 1.0f;
    out->src[0] = 0;
    for (i = 1; i <= k; ++i) {
        out->tok[i] = offer[i - 1];
        out->parent[i] = (int16_t)(i - 1);
        out->depth[i] = (uint8_t)i;
        out->score[i] = 1.0f;
        out->src[i] = 0;
    }
    return out->n;
}
static inline void one_lp_cb_observe(strata_drafter* d, int slot, const strata_dr_taps* taps, int64_t p0, int n) {
    (void)d; (void)slot; (void)taps; (void)p0; (void)n;
}
static inline void one_lp_cb_result(strata_drafter* d, int slot, const strata_dr_tree* t, const int* path, int n_emit) {
    one_lookup* h = one_lp_at((one_lookup_port*)d->self, slot);
    int i;
    if (h == NULL || t == NULL || n_emit <= 0) return;
    for (i = 0; i < n_emit; ++i) {
        const int nd = path != NULL ? path[i] : i;
        int tk;
        if (nd < 0 || nd >= t->n) return;
        tk = (int)t->tok[nd];
        one_lookup_observe(h, &tk, 1);
    }
}
static inline void one_lp_cb_reset(strata_drafter* d, int slot) { one_lookup_reset(one_lp_peek((one_lookup_port*)d->self, slot)); }
static inline int one_lp_cb_save(strata_drafter* d, int slot, int64_t pos, void* image) { (void)d; (void)slot; (void)pos; (void)image; return -1; }
static inline int one_lp_cb_restore(strata_drafter* d, int slot, int64_t pos, const void* image) { (void)d; (void)slot; (void)pos; (void)image; return -1; }

static inline void one_lp_free(one_lookup_port* p) {
    int i;
    if (p == NULL) return;
    for (i = 0; i < p->n_slots; ++i) one_lookup_close(p->lk[i]);
    free(p->lk);
    free(p);
}
static inline void one_lp_cb_close(strata_drafter* d) { one_lp_free((one_lookup_port*)d->self); }

static inline void one_lp_wire(one_lookup_port* p) {
    memset(&p->base, 0, sizeof p->base);
    memset(&p->needs, 0, sizeof p->needs);
    p->needs.forms = STRATA_DR_FORM_CHAIN;
    p->needs.per_slot_state = 1;
    p->base.needs = &p->needs;
    p->base.open = &one_lp_cb_open;
    p->base.propose = &one_lp_cb_propose;
    p->base.observe = &one_lp_cb_observe;
    p->base.result = &one_lp_cb_result;
    p->base.reset = &one_lp_cb_reset;
    p->base.save = &one_lp_cb_save;
    p->base.restore = &one_lp_cb_restore;
    p->base.close = &one_lp_cb_close;
    p->base.self = p;
}

/* Open the lookup kind with n_slots slots. NULL: the rule is unknown, the key is bad or no memory. */
static inline one_lookup_port* one_lp_open(const char* kind, int min_n, int max_n, size_t capacity_tokens, int n_slots) {
    one_lookup_port* p;
    if (kind == NULL || strlen(kind) >= sizeof p->kind || n_slots < 1) return NULL;
    p = (one_lookup_port*)calloc(1, sizeof *p);
    if (p == NULL) return NULL;
    p->lk = (one_lookup**)calloc((size_t)n_slots, sizeof(one_lookup*));
    if (p->lk == NULL) { free(p); return NULL; }
    memcpy(p->kind, kind, strlen(kind) + 1);
    p->min_n = min_n; p->max_n = max_n; p->cap = capacity_tokens; p->n_slots = n_slots;
    if (one_lp_at(p, 0) == NULL) { one_lp_free(p); return NULL; }
    one_lp_wire(p);
    strata_one_state_str("drafter", "port_lookup", kind);   /* the STATE record: the lookup kind runs behind the core port */
    return p;
}
static inline one_lookup_port* one_lp_clone(const one_lookup_port* s) {
    one_lookup_port* p;
    int i;
    if (s == NULL) return NULL;
    p = (one_lookup_port*)calloc(1, sizeof *p);
    if (p == NULL) return NULL;
    *p = *s;
    p->lk = (one_lookup**)calloc((size_t)s->n_slots, sizeof(one_lookup*));
    if (p->lk == NULL) { free(p); return NULL; }
    for (i = 0; i < s->n_slots; ++i)
        if (s->lk[i] != NULL) {
            p->lk[i] = one_lookup_clone(s->lk[i]);
            if (p->lk[i] == NULL) { one_lp_free(p); return NULL; }
        }
    one_lp_wire(p);
    return p;
}

/* The verbs of the lookup data kind. */
static inline void one_lp_gate_set(one_lookup_port* p, double decay, double k0, int mix) {
    int i;
    if (p == NULL) return;
    p->gate_set = 1; p->decay = decay; p->k0 = k0; p->mix = mix;
    for (i = 0; i < p->n_slots; ++i) one_lookup_gate_set(p->lk[i], decay, k0, mix);
}
static inline void one_lp_append(one_lookup_port* p, int slot, const int32_t* t, size_t n) {
    one_lookup* h = one_lp_at(p, slot);
    size_t i;
    for (i = 0; h != NULL && i < n;) {
        const int c = (n - i > 1000000) ? 1000000 : (int)(n - i);
        one_lookup_observe(h, (const int*)(t + i), c);
        i += (size_t)c;
    }
}
static inline int one_lp_propose_after(one_lookup_port* p, int slot, const int32_t* extra, int n_extra, int kmax, int32_t* out) {
    return one_lookup_propose_after(one_lp_at(p, slot), extra, n_extra, kmax, out);
}
static inline int one_lp_propose_hist(one_lookup_port* p, int slot, const int32_t* hh, size_t L, int kmax, int32_t* out) {
    return one_lookup_propose_hist(one_lp_at(p, slot), hh, L, kmax, out);
}
static inline void one_lp_reset(one_lookup_port* p, int slot) { one_lookup_reset(one_lp_peek(p, slot)); }
static inline int one_lp_last_match(const one_lookup_port* p, int slot) { return one_lookup_last_match(one_lp_peek(p, slot)); }
static inline size_t one_lp_size(const one_lookup_port* p, int slot) { return one_lookup_size(one_lp_peek(p, slot)); }
static inline const int32_t* one_lp_history(const one_lookup_port* p, int slot) { return one_lookup_history(one_lp_peek(p, slot)); }
static inline double one_lp_gate(const one_lookup_port* p, int slot, int c) { return one_lookup_gate(one_lp_peek(p, slot), c); }
static inline int one_lp_gate_len(const one_lookup_port* p, int slot) { return one_lookup_gate_len(one_lp_peek(p, slot)); }
static inline int one_lp_mix_ok(const one_lookup_port* p, int slot) { return one_lookup_mix_ok(one_lp_peek(p, slot)); }
static inline int one_lp_mix_len(const one_lookup_port* p, int slot) { return one_lookup_mix_len(one_lp_peek(p, slot)); }
static inline void one_lp_update(one_lookup_port* p, int slot, int used, int acc) { one_lookup_update(one_lp_peek(p, slot), used, acc); }
static inline void one_lp_learn(one_lookup_port* p, int slot, const int32_t* offer, int n, const int32_t* emitted, int n_emit) {
    one_lookup_learn(one_lp_at(p, slot), offer, n, emitted, n_emit);
}

/* ---- WP9C: the lever LKT, lookup rows inside the draft tree (a port option; default off = the parent tree) ----
 * Source: the lookup chain (rule "suffix") enters the tree of a model drafter as extra rows, and the verify of the target decides.
 * Class A by construction: the verify keeps the target answer, so the emitted tokens do not change; only the tokens a step can.
 * Outside forms: llama.cpp common/ngram-cache.cpp and examples/lookup (Prompt Lookup Decoding); vLLM speculative method "ngram"
 * (prompt_lookup_max, prompt_lookup_min); SAM Decoding sections 3.2 and 3.4 (arXiv 2411.10666): the suffix match gives a chain, and the
 * selection between it and the model drafter keeps the model rows. The LKPF patch of Inkling2 (b130) is the older form of this lever.
 * Switches (core, read through strata_one_env): STRATA_ONE_DRAFTER_LKT = 1 (on; unset or any other value = off),
 *   STRATA_ONE_DRAFTER_LKT_MIN = the shortest suffix match that may add rows (1..64; unset = 3).
 * Selection rule (the SAM 3.4 guard): the rows are added with strata_dr_merge. A branch that the tree already has is reused.
 * A new node is added only while the node budget has room. A model row is never removed or replaced. So the lookup cannot lower the tree.
 * Rows of the lookup have src = 1 and score 0 (the convention of the DFlash2 trees through the port). */
static inline int one_lp_lkt_on(void) {
    const char* v = strata_one_env("STRATA_ONE_DRAFTER_LKT");
    return v != NULL && v[0] == '1' && v[1] == '\0';
}
static inline int one_lp_lkt_min(void) {
    const char* v = strata_one_env("STRATA_ONE_DRAFTER_LKT_MIN");
    int n = 3;
    if (v != NULL && *v != '\0' && strata_dr_parse_int(v, 1, 64, &n) != 0) n = 3;
    return n;
}
/* Add the lookup chain after node 0 (the anchor) of tree t. Returns the count of rows added (0 = none; the tree is not changed). */
static inline int one_lp_lkt_merge(one_lookup_port* p, int slot, strata_dr_tree* t, const strata_dr_budget* b, int min_match) {
    one_lookup* h = one_lp_at(p, slot);
    int32_t offer[STRATA_DR_MAX_TREE];
    int32_t tok[STRATA_DR_MAX_TREE];
    int16_t par[STRATA_DR_MAX_TREE];
    uint8_t dep[STRATA_DR_MAX_TREE], src[STRATA_DR_MAX_TREE];
    float scr[STRATA_DR_MAX_TREE];
    strata_dr_tree add;
    int k, i, lim = STRATA_DR_MAX_TREE - 1;
    if (h == NULL || h->rule.lazy || b == NULL || t == NULL || !strata_dr_tree_valid(t)) return 0;
    if (b->max_depth > 0 && b->max_depth < lim) lim = b->max_depth;
    k = one_lookup_propose_after(h, &t->tok[0], 1, lim, offer);
    if (k <= 0 || one_lookup_last_match(h) < min_match) return 0;
    add.n = k + 1; add.cap = STRATA_DR_MAX_TREE; add.tok = tok; add.parent = par; add.depth = dep; add.score = scr; add.src = src;
    tok[0] = t->tok[0]; par[0] = -1; dep[0] = 0; scr[0] = 1.0f; src[0] = 1;
    for (i = 1; i <= k; ++i) { tok[i] = offer[i - 1]; par[i] = (int16_t)(i - 1); dep[i] = (uint8_t)i; scr[i] = 0.0f; src[i] = 1; }
    i = strata_dr_merge(t, &add, 1, b->max_nodes, b->max_depth);
    return i > 0 ? i : 0;
}

#endif
