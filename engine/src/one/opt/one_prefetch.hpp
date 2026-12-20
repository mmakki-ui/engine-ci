/* one_prefetch.hpp - the shared D2 card-prefetch slot planner (Layer 1 core; dual C11 / C++17). v2.
 *
 * Host code only: no CUDA header, no model name, no machine constant, no switch name (SR 7).
 * For loop-MoE and flat-MoE engines. Deterministic: no clock, no random number; the same pick stream gives the same plan.
 * v2: a slot can be disabled and enabled (an engine can lend slots that belong to another buffer and take them back).
 */
#ifndef STRATA_ONE_PREFETCH_HPP
#define STRATA_ONE_PREFETCH_HPP

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../core/one_place.hpp"

#ifdef __cplusplus
extern "C" {
#endif

#define ONE_D2_POLICY_EWMA     0   /* EWMA heat + recency bonus + admission hysteresis (the engine policy) */
#define ONE_D2_POLICY_PREV     1   /* previous-step picks first, a tie by EWMA (desk replay only) */
#define ONE_D2_POLICY_COOC     2   /* EWMA + a neighbour boost (desk replay only) */

typedef struct {
    int32_t n_layers;
    int32_t n_experts;
    int32_t max_slots;
    int32_t step_budget;     /* the most copies a step */
    int32_t policy;          /* ONE_D2_POLICY_* */
    uint32_t decay_num;      /* EWMA decay numerator */
    uint32_t decay_den;      /* EWMA decay denominator */
    uint32_t hyst_q8;        /* admission hysteresis, Q8 */
    uint32_t recency_boost;  /* score bonus (Q8) for a pick on the last step */
    uint32_t cooc_boost;     /* neighbour bonus in ONE_D2_POLICY_COOC */
} one_d2_cfg_t;

typedef struct one_d2_plan_item_t {   /* named tag: nvcc 13.0 can stop with an internal error for an unnamed typedef struct in std::vector (ink_d2pf.cuh); e2/NVCC-NAMED.sh */
    int32_t slot;
    int32_t new_key;
    int32_t old_key;         /* -1 if the slot was empty */
    int32_t new_layer;
    int32_t new_expert;
    int32_t old_layer;       /* -1 if the slot was empty */
    int32_t old_expert;      /* -1 if the slot was empty */
} one_d2_plan_item_t;

typedef struct {
    int32_t key;             /* -1 = empty */
    int32_t enabled;         /* 0 = the slot memory is not available now */
    uint64_t last_step;
    uint32_t hits;
} one_d2_slot_t;

typedef struct {
    uint64_t steps;
    uint64_t t1_picks;
    uint64_t d2_hits;
    uint64_t copies;
    uint64_t evictions;
} one_d2_stats_t;

typedef struct {
    one_d2_cfg_t cfg;
    int32_t n_keys;
    uint64_t step_id;
    int32_t* key_to_slot;    /* [n_keys], -1 if not in a slot */
    uint32_t* ewma_q8;       /* [n_keys], Q8 decayed pick count */
    uint64_t* last_seen;     /* [n_keys], the last step with a pick */
    uint16_t* prev_picks;    /* [n_keys], the picks of the last step */
    uint8_t* eligible;       /* [n_keys], 1 if the expert is off the card now */
    one_d2_slot_t* slots;    /* [max_slots] */
    one_d2_stats_t stats;
} one_d2_cache_t;

static inline one_d2_cfg_t one_d2_default_cfg(int32_t n_layers, int32_t n_experts, int32_t max_slots,
                                              int32_t step_budget, int32_t policy) {
    one_d2_cfg_t c;
    c.n_layers = n_layers;
    c.n_experts = n_experts;
    c.max_slots = max_slots;
    c.step_budget = step_budget;
    c.policy = policy;
    c.decay_num = (uint32_t)one_row("pair.prefetch.decay_num");
    c.decay_den = (uint32_t)one_row("pair.prefetch.decay_den");
    c.hyst_q8 = (uint32_t)one_row("pair.prefetch.hyst_q8");
    c.recency_boost = (uint32_t)one_row("pair.prefetch.recency_boost");
    c.cooc_boost = (uint32_t)one_row("pair.prefetch.cooc_boost");
    return c;
}

static inline int one_d2_init(one_d2_cache_t* st, const one_d2_cfg_t* cfg) {
    if (!st || !cfg || cfg->n_layers <= 0 || cfg->n_experts <= 0 || cfg->max_slots <= 0) return 0;
    memset(st, 0, sizeof(*st));
    st->cfg = *cfg;
    st->n_keys = cfg->n_layers * cfg->n_experts;
    st->key_to_slot = (int32_t*)malloc((size_t)st->n_keys * sizeof(int32_t));
    st->ewma_q8     = (uint32_t*)calloc((size_t)st->n_keys, sizeof(uint32_t));
    st->last_seen   = (uint64_t*)calloc((size_t)st->n_keys, sizeof(uint64_t));
    st->prev_picks  = (uint16_t*)calloc((size_t)st->n_keys, sizeof(uint16_t));
    st->eligible    = (uint8_t*)calloc((size_t)st->n_keys, sizeof(uint8_t));
    st->slots       = (one_d2_slot_t*)malloc((size_t)cfg->max_slots * sizeof(one_d2_slot_t));
    if (!st->key_to_slot || !st->ewma_q8 || !st->last_seen || !st->prev_picks || !st->eligible || !st->slots) {
        free(st->key_to_slot); free(st->ewma_q8); free(st->last_seen);
        free(st->prev_picks);  free(st->eligible); free(st->slots);
        memset(st, 0, sizeof(*st));
        return 0;
    }
    for (int32_t k = 0; k < st->n_keys; ++k) st->key_to_slot[k] = -1;
    for (int32_t s = 0; s < cfg->max_slots; ++s) {
        st->slots[s].key = -1;
        st->slots[s].enabled = 1;
        st->slots[s].last_step = 0;
        st->slots[s].hits = 0;
    }
    return 1;
}

static inline void one_d2_free(one_d2_cache_t* st) {
    if (!st) return;
    free(st->key_to_slot);
    free(st->ewma_q8);
    free(st->last_seen);
    free(st->prev_picks);
    free(st->eligible);
    free(st->slots);
    memset(st, 0, sizeof(*st));
}

/* Empty one slot. Returns the key it held, or -1. */
static inline int32_t one_d2_evict_slot(one_d2_cache_t* st, int32_t s) {
    if (!st || !st->slots || s < 0 || s >= st->cfg.max_slots) return -1;
    const int32_t k = st->slots[s].key;
    if (k >= 0 && k < st->n_keys) st->key_to_slot[k] = -1;
    st->slots[s].key = -1;
    st->slots[s].last_step = 0;
    st->slots[s].hits = 0;
    return k;
}

/* Enable (1) or disable (0) one slot. A disabled slot is empty and the plan does not use it. Returns the key it held, or -1. */
static inline int32_t one_d2_set_slot_enabled(one_d2_cache_t* st, int32_t s, int32_t en) {
    if (!st || !st->slots || s < 0 || s >= st->cfg.max_slots) return -1;
    const int32_t k = en ? -1 : one_d2_evict_slot(st, s);
    st->slots[s].enabled = en ? 1 : 0;
    return k;
}

static inline void one_d2_flush_slots(one_d2_cache_t* st) {
    if (!st || !st->key_to_slot || !st->slots) return;
    for (int32_t s = 0; s < st->cfg.max_slots; ++s) (void)one_d2_evict_slot(st, s);
}

static inline uint32_t one_d2_score(const one_d2_cache_t* st, int32_t key) {
    const uint32_t ew = st->ewma_q8[key];
    const uint32_t pp = (uint32_t)st->prev_picks[key];
    const uint32_t rec = (st->last_seen[key] == st->step_id && st->step_id > 0) ? st->cfg.recency_boost : 0u;
    if (st->cfg.policy == ONE_D2_POLICY_PREV) {
        return (pp > 0u ? (0x40000000u + (pp << 12)) : 0u) + ew;
    }
    if (st->cfg.policy == ONE_D2_POLICY_COOC) {
        const int32_t ne = st->cfg.n_experts;
        const int32_t l0 = (key / ne) * ne;
        const int32_t e = key - l0;
        uint32_t nb = 0u;
        if (e > 0 && st->prev_picks[key - 1] > 0) nb += st->cfg.cooc_boost;
        if (e + 1 < ne && st->prev_picks[key + 1] > 0) nb += st->cfg.cooc_boost;
        return ew + (pp << 8) + rec + nb;
    }
    return ew + (pp << 7) + rec;
}

/* Observe the picks of one step (delta_picks[n_keys]) and the off-card mask (tier1_mask[n_keys]).
 * Updates stats.t1_picks, stats.d2_hits, the EWMA scores and the recency stamps. */
static inline void one_d2_observe(one_d2_cache_t* st, const uint32_t* delta_picks, const uint8_t* tier1_mask) {
    if (!st || !delta_picks || !tier1_mask || st->n_keys <= 0) return;
    st->step_id++;
    st->stats.steps++;
    const uint32_t dn = st->cfg.decay_num;
    const uint32_t dd = st->cfg.decay_den > 0u ? st->cfg.decay_den : 1u;
    for (int32_t k = 0; k < st->n_keys; ++k) {
        st->eligible[k] = tier1_mask[k] ? 1u : 0u;
        uint32_t ew = (uint32_t)(((uint64_t)st->ewma_q8[k] * dn) / dd);
        const uint32_t dp = delta_picks[k];
        if (dp > 0u) {
            const uint32_t add = (dp > 255u ? 255u : dp) << 8;
            ew = (ew > 0x3FFFFFFFu - add) ? 0x3FFFFFFFu : (ew + add);
            st->last_seen[k] = st->step_id;
            st->prev_picks[k] = (uint16_t)(dp > 65535u ? 65535u : dp);
            if (st->eligible[k]) {
                st->stats.t1_picks += (uint64_t)dp;
                const int32_t sl = st->key_to_slot[k];
                if (sl >= 0 && sl < st->cfg.max_slots && st->slots[sl].key == k) {
                    st->stats.d2_hits += (uint64_t)dp;
                    st->slots[sl].last_step = st->step_id;
                    st->slots[sl].hits += dp;
                }
            }
        } else {
            st->prev_picks[k] = 0u;
        }
        st->ewma_q8[k] = ew;
    }
}

/* Plan up to step_budget copies into empty or lowest-score enabled slots. Mutates the cache for each accepted item and returns
 * the count written to out_plan[0..max_out). */
static inline int32_t one_d2_plan(one_d2_cache_t* st, one_d2_plan_item_t* out_plan, int32_t max_out) {
    if (!st || !out_plan || max_out <= 0 || st->cfg.step_budget <= 0) return 0;
    int32_t lim = st->cfg.step_budget;
    if (lim > max_out) lim = max_out;
    if (lim > st->cfg.max_slots) lim = st->cfg.max_slots;
    if (lim <= 0) return 0;

    int32_t* cand_k = (int32_t*)malloc((size_t)lim * sizeof(int32_t));
    uint32_t* cand_s = (uint32_t*)malloc((size_t)lim * sizeof(uint32_t));
    if (!cand_k || !cand_s) { free(cand_k); free(cand_s); return 0; }
    int32_t nc = 0;
    for (int32_t k = 0; k < st->n_keys; ++k) {
        if (!st->eligible[k] || st->key_to_slot[k] >= 0) continue;
        const uint32_t sc = one_d2_score(st, k);
        if (sc == 0u) continue;
        int32_t pos = nc;
        if (pos < lim) {
            cand_k[pos] = k;
            cand_s[pos] = sc;
            nc++;
        } else if (sc > cand_s[lim - 1]) {
            pos = lim - 1;
            cand_k[pos] = k;
            cand_s[pos] = sc;
        } else {
            continue;
        }
        while (pos > 0 && (cand_s[pos] > cand_s[pos - 1] ||
               (cand_s[pos] == cand_s[pos - 1] && cand_k[pos] < cand_k[pos - 1]))) {
            const int32_t tk = cand_k[pos - 1]; cand_k[pos - 1] = cand_k[pos]; cand_k[pos] = tk;
            const uint32_t ts = cand_s[pos - 1]; cand_s[pos - 1] = cand_s[pos]; cand_s[pos] = ts;
            pos--;
        }
    }

    int32_t n_out = 0;
    const int32_t ne = st->cfg.n_experts;
    for (int32_t ci = 0; ci < nc; ++ci) {
        const int32_t nk = cand_k[ci];
        const uint32_t ns = cand_s[ci];
        int32_t best_sl = -1;
        uint32_t best_vs = 0xFFFFFFFFu;
        uint64_t best_ls = 0xFFFFFFFFFFFFFFFFull;
        for (int32_t s = 0; s < st->cfg.max_slots; ++s) {
            if (!st->slots[s].enabled) continue;
            const int32_t ok = st->slots[s].key;
            if (ok < 0 || !st->eligible[ok]) {
                best_sl = s;
                best_vs = 0u;
                break;
            }
            if (st->slots[s].last_step == st->step_id) continue;   /* a slot hit or filled on this step stays */
            const uint32_t vs = one_d2_score(st, ok);
            if (best_sl < 0 || vs < best_vs || (vs == best_vs && st->slots[s].last_step < best_ls)) {
                best_sl = s;
                best_vs = vs;
                best_ls = st->slots[s].last_step;
            }
        }
        if (best_sl < 0) break;
        const int32_t ok = st->slots[best_sl].key;
        if (ok >= 0 && st->eligible[ok]) {
            const uint64_t thresh = ((uint64_t)best_vs * (uint64_t)st->cfg.hyst_q8) >> 8;
            if ((uint64_t)ns <= thresh) continue;   /* admission hysteresis */
        }
        if (ok >= 0 && ok < st->n_keys) {
            st->key_to_slot[ok] = -1;
            st->stats.evictions++;
        }
        st->slots[best_sl].key = nk;
        st->slots[best_sl].last_step = st->step_id;
        st->slots[best_sl].hits = 0u;
        st->key_to_slot[nk] = best_sl;
        st->stats.copies++;

        one_d2_plan_item_t* it = &out_plan[n_out++];
        it->slot = best_sl;
        it->new_key = nk;
        it->old_key = ok;
        it->new_layer = nk / ne;
        it->new_expert = nk % ne;
        it->old_layer = ok >= 0 ? (ok / ne) : -1;
        it->old_expert = ok >= 0 ? (ok % ne) : -1;
    }
    free(cand_k);
    free(cand_s);
    return n_out;
}

#ifdef __cplusplus
}
#endif

#endif /* STRATA_ONE_PREFETCH_HPP */
