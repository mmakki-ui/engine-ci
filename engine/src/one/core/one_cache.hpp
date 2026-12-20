// core/one_cache.hpp - INV-CACHE (INVENTORY-ALL.md section 1, briefs B1 and B2; 29 Nov 2026). ASD-STE100.
// One core implementation (host code, C and C++) of two parts of the placement of the experts. It is a part of the tier rules of
// core/one_place.hpp (E1 PLACE): it holds no tier and no buffer. Each engine keeps its one tier manager and calls these rules.
//
// B1 the card expert cache policy (DeepSeek ds4_model.cu, the swap rule of the heat cache, the LRU region, the recent slots):
//   one_cache_num(one name, old name, parent default)   a number of the policy: the one name, else the old name, else the default.
//   one_cache_swap_wins(heat in, heat out, margin, bonus) the swap decision: in > out x margin + bonus (the parent expression, float).
//   STRATA_ONE_PLACE_CACHE = parent | lru | recent       the policy form. Unset or parent = the parent defaults.
//       lru:    the default of the LRU region (STRATA_ONE_CACHE_LRU; its old name is an alias row) is the row pair.cache.lru_k (8 on the box) experts a layer.
//       recent: the default of the recent slots (STRATA_ONE_CACHE_RECENT; its old name is an alias row) is the row pair.cache.recent_n (32 on the box) a layer.
//       heat:   the Inkling2 E2 manager orders its slabs by the heat of the pick profile (picks a MiB) through one_cache_swap_wins
//               (one_e2_slab_order: a slab later in the profile order goes first when the current one is hotter than it x margin + bonus).
//               DeepSeek: the parent defaults (its heat rule is the parent already).
//       A set number (one name or old name) always wins over the form default.
//   one_cache_int, one_cache_on: the integer and on/off readers of the other old names (getenv + atoi forms of the parent).
// B2 the RAM copy tier of the experts (the "host tier"), joined to the one pin ledger of core/one_huge.hpp (one_pin_*):
//   STRATA_ONE_HOST_TIER = parent | ledger | pinned
//       parent (or unset): the parent. No pin is booked in the ledger (the parent DeepSeek does not book its pins, FR row H2).
//       ledger: the parent pin decision; each pin of the RAM copies is booked in the one ledger first. A pin that does not fit
//               the cap of the ledger (the row owner.pin_cap_gb, one_huge.hpp) is not made: the copy passes the staging.
//       pinned: ledger + the copies are pinned (DeepSeek: as the copy pin switch on; Inkling2: as the host tier switch on, tier 1 in place).
//   STRATA_ONE_HOST_TIER_GB=<n>: the budget of the copies in GB (its old name is an alias row). STRATA_ONE_PIN_BY_NEED (old name: alias row),
//   STRATA_ONE_PIN_GB (old name: alias row): pin by need. Unset = the old name, else the parent.
// A bad value of a form switch: one "[one-cache] FAULT" line and the parent. Nothing here writes the environment.
#ifndef STRATA_ONE_CACHE_HPP
#define STRATA_ONE_CACHE_HPP

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "one_core.hpp"   /* strata_one_env: the environment, then the profile overlay */
#include "one_huge.hpp"   /* the one pin ledger: one_pin_reserve, one_pin_release */
#include "one_place.hpp"   /* U-ADAPT-CORE: one_row (the kept data rows pair.cache.*) */
/* M3 (FABLE-ONE-LEVER-SET.md D3): the ONE reader of the core, core/one_env.hpp (owner INV-MISC; body = one_fold_env.hpp). When it is in
 * the core, every read of this file goes through it (one name: fold::one; old name: fold::old = std::getenv, the parent read). Without
 * it (C, or a tree before M3) the same two reads are made here: strata_one_env and getenv. Both give the same text. */
#if defined(__cplusplus) && defined(__has_include)
#if __has_include("one_env.hpp")
#include "one_env.hpp"
#define ONE_CACHE_HAS_ONE_ENV 1
#endif
#endif
#ifdef ONE_CACHE_HAS_ONE_ENV
static inline const char* one_cache_one(const char* k) { return strata::one::fold::one(k); }
static inline const char* one_cache_old(const char* k) { return strata::one::fold::old(k); }
#else
static inline const char* one_cache_one(const char* k) { return strata_one_env(k); }
static inline const char* one_cache_old(const char* k) { return getenv(k); }
#endif

/* The value of the one name is read strict (a bad value = a fault, exit 2: fold::num, fold::inum, fold::flag); the value of an old name keeps the parent atof / atoi. */
#ifdef ONE_CACHE_HAS_ONE_ENV
static inline float one_cache_strict_num(const char* k, const char* v) { return (float) strata::one::fold::num(k, v, -1e30, 1e30); }
static inline int one_cache_strict_int(const char* k, const char* v) { return (int) strata::one::fold::inum(k, v, -2147483647L, 2147483647L); }
static inline int one_cache_strict_flag(const char* k, const char* v) { return strata::one::fold::flag(k, v) ? 1 : 0; }
#else
static inline float one_cache_strict_num(const char* k, const char* v) { (void) k; return (float) atof(v); }
static inline int one_cache_strict_int(const char* k, const char* v) { (void) k; return atoi(v); }
static inline int one_cache_strict_flag(const char* k, const char* v) { (void) k; return atoi(v) != 0; }
#endif
#define ONE_CACHE_PARENT 0
#define ONE_CACHE_LRU 1
#define ONE_CACHE_RECENT 2
#define ONE_CACHE_HEAT 3
#define ONE_HOST_PARENT 0
#define ONE_HOST_LEDGER 1
#define ONE_HOST_PINNED 2
/* ONE_HOST_OWNER: the owner text of the host pin booking. The ADAPTER gives it (L1, ruling 5 Dec (f); the DeepSeek adapter: ds4_env_tag.hpp). The core has no default. */

/* The form text of a switch. Returns the index of val in names (count n), -1 for NULL, -2 for a bad value (one FAULT line). */
static inline int one_cache_form(const char* sw, const char* val, const char* const* names, int n) {
    int i;
    if (val == NULL) return -1;
    for (i = 0; i < n; ++i)
        if (strcmp(val, names[i]) == 0) return i;
    fprintf(stderr, "[one-cache] FAULT: %s=\"%s\" is not a known value: the parent is used\n", sw, val);
    return -2;
}

/* STRATA_ONE_PLACE_CACHE, read once. */
static inline int one_cache_mode(void) {
    static int m = -9;
    if (m == -9) {
        static const char* const names[] = {"parent", "lru", "recent", "heat"};
        const int r = one_cache_form("STRATA_ONE_PLACE_CACHE", one_cache_one("STRATA_ONE_PLACE_CACHE"), names, 4);
        m = r < 0 ? ONE_CACHE_PARENT : r;
        if (m != ONE_CACHE_PARENT) fprintf(stderr, "[one-cache] STRATA_ONE_PLACE_CACHE=%s\n", names[m]);
    }
    return m;
}

/* A number of the policy. The one name (environment, then the core overlay), else the old name (std::getenv, as the parent
 * env_f), else dflt. The parse is atof, as the parent (ds4_model.cu env_f): unset = the same float, byte for byte. */
static inline float one_cache_num(const char* one, const char* old, float dflt) {
    const char* v = one != NULL ? one_cache_one(one) : NULL;
    const int from_one = v != NULL;
    if (v == NULL && old != NULL) v = one_cache_old(old);
    return v == NULL ? dflt : from_one ? one_cache_strict_num(one, v) : (float) atof(v);
}

/* The form default of the LRU region (parent: the given parent default). */
/* U-ADAPT-CORE: the form value is the row pair.cache.lru_k (the box carries 8: kg/levers.json, the old name STRATA_ONE_CACHE_LRU); no row reads 0 = no LRU region. */
static inline float one_cache_lru_default(float parent) { return one_cache_mode() == ONE_CACHE_LRU ? (float) one_row("pair.cache.lru_k") : parent; }
/* The form default of the recent slots (parent: the given parent default). */
/* U-ADAPT-CORE: the form value is the row pair.cache.recent_n (the box carries 32: ds4_model.cu recent_n); no row reads 0 = no recent slots. */
static inline float one_cache_recent_default(float parent) { return one_cache_mode() == ONE_CACHE_RECENT ? (float) one_row("pair.cache.recent_n") : parent; }

/* The swap decision of the heat cache: the candidate comes in when its heat is above the held one's x margin + bonus.
 * The parent expression of the 3 DeepSeek sites, in float. */
static inline int one_cache_swap_wins(float heat_in, float heat_out, float margin, float bonus) {
    return heat_in > heat_out * margin + bonus;
}

/* An integer number: the one name, else the old name (std::getenv), parsed with atoi as the parent; else dflt. */
static inline int one_cache_int(const char* one, const char* old, int dflt) {
    const char* v = one != NULL ? one_cache_one(one) : NULL;
    const int from_one = v != NULL;
    if (v == NULL && old != NULL) v = one_cache_old(old);
    return v == NULL ? dflt : from_one ? one_cache_strict_int(one, v) : atoi(v);
}
/* An on/off switch: the one name, else the old name; set = (atoi != 0), unset = dflt (the parent forms "set && atoi != 0" and
 * "unset || atoi != 0"). */
static inline int one_cache_on(const char* one, const char* old, int dflt) {
    const char* v = one != NULL ? one_cache_one(one) : NULL;
    const int from_one = v != NULL;
    if (v == NULL && old != NULL) v = one_cache_old(old);
    return v == NULL ? dflt : from_one ? one_cache_strict_flag(one, v) : atoi(v) != 0;
}

/* M7 (D13): the ONE victim rule of the card cache policy. idx[0..n) = the candidates; key = the heat (or the last-use stamp of an LRU:
 * the smallest goes). Returns the place in idx of the first smallest key, -1 when n <= 0. PXC-W (one_pxc.hpp plan_call) takes its
 * victim from here in its merge row (code later); the E2 slab order uses it now. */
static inline int one_cache_victim(const double* key, const int* idx, int n) {
    int q, best = n > 0 ? 0 : -1;
    for (q = 1; q < n; ++q)
        if (key[idx[q]] < key[idx[best]]) best = q;
    return best;
}

/* The E2 slab order (Inkling2, STRATA_ONE_PLACE_CACHE=heat). out[0..n) = the order in which the slabs demote (the first ones first);
 * a promotion walks it from the end. Parent (any other form, or heat NULL): out = 0..n-1, the profile order of the slabs.
 * heat: the picks a MiB of each slab. At each place p the slab of the parent order stays unless a later slab k is colder:
 * one_cache_swap_wins(heat[out[p]], heat[k], margin, bonus) moves the coldest later slab to p (the others keep their order). */
static inline void one_e2_slab_order(int n, const double* heat, int* out) {
    int p;
    float margin, bonus;
    for (p = 0; p < n; ++p) out[p] = p;
    if (heat == NULL || n <= 1 || one_cache_mode() != ONE_CACHE_HEAT) return;
    margin = one_cache_num("STRATA_ONE_CACHE_MARGIN", NULL, 1.25f);
    bonus = one_cache_num("STRATA_ONE_CACHE_BONUS", NULL, 1.0f);
    for (p = 0; p + 1 < n; ++p) {
        const int best = p + 1 + one_cache_victim(heat, out + p + 1, n - p - 1);
        int k;
        if (!one_cache_swap_wins((float) heat[out[p]], (float) heat[out[best]], margin, bonus)) continue;
        k = out[best];
        memmove(out + p + 1, out + p, (size_t) (best - p) * sizeof(int));
        out[p] = k;
    }
}

/* ---- B2: the host tier ---- */
/* STRATA_ONE_HOST_TIER, read once. */
static inline int one_host_tier(void) {
    static int m = -9;
    if (m == -9) {
        static const char* const names[] = {"parent", "ledger", "pinned"};
        const int r = one_cache_form("STRATA_ONE_HOST_TIER", one_cache_one("STRATA_ONE_HOST_TIER"), names, 3);
        m = r < 0 ? ONE_HOST_PARENT : r;
        if (m != ONE_HOST_PARENT) fprintf(stderr, "[one-host] STRATA_ONE_HOST_TIER=%s: the pins of the RAM copies are booked in the one pin ledger\n", names[m]);
    }
    return m;
}

/* The text of a host-tier number: the one name, else the old name (std::getenv), else NULL (the parent). */
static inline const char* one_host_text(const char* one, const char* old) {
    const char* v = one != NULL ? one_cache_one(one) : NULL;
    return v != NULL ? v : (old != NULL ? one_cache_old(old) : NULL);
}

/* The DeepSeek pin switch (env_tri form: -1 not set, else the value != 0). pinned = 1; else the parent value. */
static inline int one_host_pin_tri(int parent_tri) { return one_host_tier() == ONE_HOST_PINNED ? 1 : parent_tri; }
/* The Inkling2 host tier (the old host tier switch): pinned = 1; else the parent value. */
static inline int one_host_tier_ink(int parent_on) { return one_host_tier() == ONE_HOST_PINNED ? 1 : parent_on; }

/* Book a pin of bytes in the one ledger. Parent: no booking, 1 (the parent pins). Ledger or pinned: 1 when the bytes fit the cap,
 * else 0 and one line (the caller does not pin). */
/* D16 (FABLE-ONE-LEVER-SET.md): the pins are booked in the ledger in the forms ledger and pinned, and in each form when the cap
 * STRATA_ONE_PIN_GB is set. Unset (parent form, no cap set) = no booking = the parent. */
static inline int one_host_books(void) { return one_host_tier() != ONE_HOST_PARENT || one_cache_one("STRATA_ONE_PIN_GB") != NULL; }
static inline int one_host_pin_book(const char* owner, long long bytes) {
    if (!one_host_books()) return 1;
    if (one_pin_reserve(owner, bytes)) return 1;
    fprintf(stderr, "[one-host] the pin ledger has no room for %.2f GB of %s (%.2f GB booked of the cap): not pinned, the staging is used\n",
            (double) bytes / 1e9, owner, one_pin_ledger_gb());
    return 0;
}
static inline void one_host_pin_unbook(const char* owner, long long bytes) {
    if (one_host_books()) one_pin_release(owner, bytes);
}

#endif /* STRATA_ONE_CACHE_HPP */
