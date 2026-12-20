/* core/one_params.hpp - one/core5: unified parameter registry + 5-tier resolver + ZERO env writes.
 * Host-only C11 + C++17. Compiles with gcc -std=c11 -Wall -Wextra -Werror -Wc++-compat.
 * Zero model names, zero PC numbers (SR 7).
 *
 * Precedence (OEP2:238-243, REVC-1.md:124):
 *   Tier 1: User env/CLI override (conflict between core switch & legacy switch -> FAULT, return -1, exit 2).
 *   Tier 2: Explicit pair/PC measured tuning row (TUNE|..., never class A/B/C enable switches).
 *   Tier 3: Composite auto rules from (pc, model, pair, owner) facts.
 *   Tier 4: Capability + format SET rows (FORM|one-profile-2 or one-profile-1) filtered by STRATA_ONE_CLASS_MAX (A|B|C, default A).
 *   Tier 5: Compiled safe default (OFF = parent path).
 */
#ifndef STRATA_ONE_PARAMS_HPP
#define STRATA_ONE_PARAMS_HPP

#include "one_calib.hpp"
#include <errno.h>   /* SW1: ERANGE of the reserve fact check */
#if defined(__has_include)
#if __has_include("one_core.hpp")
#include "one_core.hpp"
#include "one_state.hpp"   /* U-B3a-3 (B0-12): strata_one_read_note for the keys that the table reads */
#include "one_place.hpp"   /* U-B3a-4 (B0-59): the reserve rule rows (one_reserve_rows_load) */
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define STRATA_OP_FORM1 "one-profile-1"
#define STRATA_OP_FORM2 "one-profile-2"

typedef struct strata_op_entry {
    char* name;
    char* val;
    int tier;       /* 1 user, 2 tune, 3 auto, 4 set */
    char cls;       /* 'A', 'B', 'C' */
    char* src;
} strata_op_entry;

typedef struct strata_op_table {
    int active;
    strata_op_entry* a;
    int n;
    int cap;
    char family[64];
    char class_max;
    uint64_t fnv;
    int n_set;
    int n_auto;
    int n_tune;
    int n_user;
    int n_skip_class;
    int n_nomatch;
} strata_op_table;

#ifdef __cplusplus
inline strata_op_table* strata_op_global(void) {
    static strata_op_table g = { 0, NULL, 0, 0, {0}, 'A', 0ULL, 0, 0, 0, 0, 0, 0 };
    return &g;
}
#else
static inline strata_op_table* strata_op_global(void) {
    static strata_op_table g = { 0, NULL, 0, 0, {0}, 'A', 0ULL, 0, 0, 0, 0, 0, 0 };
    return &g;
}
#endif


/* one/x5-u10d: the early list. An engine that reads some switches before the resolver gives the list "A,B" with
 * strata_op_set_early(). A SET or TUNE row for one of them is a fault (the caller exits 2). Unset (NULL) = no check = the parent path. */
#ifdef __cplusplus
inline const char** strata_op_early_slot(void) {
    static const char* g = NULL;
    return &g;
}
#else
static inline const char** strata_op_early_slot(void) {
    static const char* g = NULL;
    return &g;
}
#endif
static inline void strata_op_set_early(const char* csv) { *strata_op_early_slot() = csv; }
static inline int strata_op_is_early(const char* name) {
    const char* a = *strata_op_early_slot();
    const size_t nn = strlen(name);
    if (a == NULL) return 0;
    for (;;) {
        const char* b = a;
        while (*b != '\0' && *b != ',') ++b;
        if ((size_t) (b - a) == nn && strncmp(a, name, nn) == 0) return 1;
        if (*b == '\0') return 0;
        a = b + 1;
    }
}

static inline int strata_one_params_active(void) {
#if defined(STRATA_ONE_CORE_HPP)
    return strata_op_global()->active || strata_one_ov_count() > 0;
#else
    return strata_op_global()->active;
#endif
}

static inline const char* strata_op_env_raw(const char* k) {
    const char* s = getenv(k);
    return s;
}

static inline const char* strata_op_env_nonempty(const char* k) {
    const char* s = strata_op_env_raw(k);
    return (s != NULL && *s != '\0') ? s : NULL;
}

static inline void strata_op_table_free(strata_op_table* t) {
    int i;
    for (i = 0; i < t->n; ++i) {
        free(t->a[i].name);
        free(t->a[i].val);
        free(t->a[i].src);
    }
    free(t->a);
    t->a = NULL;
    t->n = 0;
    t->cap = 0;
    t->active = 0;
    t->family[0] = '\0';
    t->class_max = 'A';
    t->fnv = 0ULL;
    t->n_set = 0;
    t->n_auto = 0;
    t->n_tune = 0;
    t->n_user = 0;
    t->n_skip_class = 0;
    t->n_nomatch = 0;
}

static inline const char* strata_op_table_get_raw(const strata_op_table* t, const char* key) {
    int i;
    const char* ev = strata_op_env_raw(key);
#if defined(STRATA_ONE_STATE_HPP)
    strata_one_read_note(key);   /* U-B3a-3 (B0-12): a reader asked for this key, so strict does not call a row of it unread */
#endif
    for (i = 0; i < t->n; ++i) {
        if (strcmp(t->a[i].name, key) == 0) return t->a[i].val;
    }
    if (ev != NULL && *ev != '\0') return ev;
#if defined(STRATA_ONE_CORE_HPP)
    {
        const char* ov = strata_one_ov_get(key);
        const char* bv;
        if (ov != NULL) return ov;
        bv = strata_one_build_row(key);   /* U-B3a-3 (B0-12), Tier 5: the build layer (kOneBuildSet), the lowest layer, as strata_one_env */
        if (bv != NULL) return bv;
    }
#endif
    return ev;
}

static inline const char* strata_op_table_get(const strata_op_table* t, const char* key) {
    const char* v = strata_op_table_get_raw(t, key);
    return (v != NULL && *v != '\0') ? v : NULL;
}

static inline const char* strata_one_params_get(const char* key) {
    return strata_op_table_get(strata_op_global(), key);
}

static inline const char* strata_one_params_get_raw(const char* key) {
    return strata_op_table_get_raw(strata_op_global(), key);
}

/* H7-3: the source tag of a row of the table ("auto:pair.reserve_mib", "auto:vram_reserve_mib", ...). NULL when the table has no row of this name. */
static inline const char* strata_op_table_src(const strata_op_table* t, const char* key) {
    int i;
    for (i = 0; i < t->n; ++i) {
        if (strcmp(t->a[i].name, key) == 0) return t->a[i].src;
    }
    return NULL;
}

static inline const char* strata_one_params_src(const char* key) {
    return strata_op_table_src(strata_op_global(), key);
}

static inline int strata_op_table_has(const strata_op_table* t, const char* key) {
    int i;
    for (i = 0; i < t->n; ++i) {
        if (strcmp(t->a[i].name, key) == 0) return 1;
    }
    return 0;
}

static inline void strata_op_table_put(strata_op_table* t, const char* name, const char* val, int tier, char cls, const char* src) {
    int i;
    for (i = 0; i < t->n; ++i) {
        if (strcmp(t->a[i].name, name) == 0) {
            if (tier >= t->a[i].tier) return; /* higher-precedence (smaller tier) wins */
            free(t->a[i].val);
            free(t->a[i].src);
            t->a[i].val = strata_oc_dup(val, strlen(val));
            t->a[i].tier = tier;
            t->a[i].cls = cls;
            t->a[i].src = strata_oc_dup(src, strlen(src));
            return;
        }
    }
    if (t->n == t->cap) {
        t->cap = t->cap > 0 ? 2 * t->cap : 64;
        t->a = (strata_op_entry*) strata_oc_mem(t->a, (size_t) t->cap * sizeof(strata_op_entry));
    }
    t->a[t->n].name = strata_oc_dup(name, strlen(name));
    t->a[t->n].val = strata_oc_dup(val, strlen(val));
    t->a[t->n].tier = tier;
    t->a[t->n].cls = cls;
    t->a[t->n].src = strata_oc_dup(src, strlen(src));
    ++t->n;
}

static inline uint64_t strata_op_fnv1a(const char* s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    size_t i;
    for (i = 0; i < n; ++i) {
        h ^= (unsigned char) s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline int strata_op_class_rank(char c) {
    if (c == 'A' || c == 'a') return 1;
    if (c == 'B' || c == 'b') return 2;
    if (c == 'C' || c == 'c') return 3;
    return 0;
}

/* Check core switch vs alias switch (or core vs legacy switch). Conflict -> FAULT, returns -1. */
static inline int strata_op_resolve_pair(const char* canonical, const char* alias, const char** out_val, FILE* log) {
    const char* a = strata_op_env_nonempty(canonical);
    const char* b = alias != NULL ? strata_op_env_nonempty(alias) : NULL;
    if (a != NULL && b != NULL && strcmp(a, b) != 0) {
        if (log != NULL) {
            fprintf(log, "[one-fault] switch conflict: %s=%s vs %s=%s\n", canonical, a, alias, b);
        }
        return -1;
    }
    *out_val = (a != NULL) ? a : b;
    return 0;
}

/* Evaluate one condition token "fact OP value" (OP in ==, =, !=, <=, >=, <, >). */
static inline int strata_op_cond_one(const strata_oc_facts* f, const char* tok) {
    const char* p = tok;
    const char* op_pos = NULL;
    int op = 0; /* 1:= 2:!= 3:< 4:<= 5:> 6:>= */
    int op_len = 0;
    char key[128];
    const char* rhs;
    const char* lhs;
    double dl = 0.0, dr = 0.0;
    size_t kl;

    while (*p != '\0') {
        if (p[0] == '!' && p[1] == '=') { op_pos = p; op = 2; op_len = 2; break; }
        if (p[0] == '<' && p[1] == '=') { op_pos = p; op = 4; op_len = 2; break; }
        if (p[0] == '>' && p[1] == '=') { op_pos = p; op = 6; op_len = 2; break; }
        if (p[0] == '=' && p[1] == '=') { op_pos = p; op = 1; op_len = 2; break; }
        if (p[0] == '=') { op_pos = p; op = 1; op_len = 1; break; }
        if (p[0] == '<') { op_pos = p; op = 3; op_len = 1; break; }
        if (p[0] == '>') { op_pos = p; op = 5; op_len = 1; break; }
        ++p;
    }
    if (op_pos == NULL) return -1;
    kl = (size_t) (op_pos - tok);
    if (kl == 0 || kl >= sizeof(key)) return -1;
    memcpy(key, tok, kl);
    key[kl] = '\0';
    rhs = op_pos + op_len;
    lhs = strata_oc_get(f, key);
    if (lhs == NULL) return 0;
    if (strata_oc_parse_dbl(lhs, &dl) && strata_oc_parse_dbl(rhs, &dr)) {
        if (op == 1) return dl == dr;
        if (op == 2) return dl != dr;
        if (op == 3) return dl < dr;
        if (op == 4) return dl <= dr;
        if (op == 5) return dl > dr;
        if (op == 6) return dl >= dr;
    }
    if (op == 1) return strcmp(lhs, rhs) == 0;
    if (op == 2) return strcmp(lhs, rhs) != 0;
    return 0;
}

static inline int strata_op_cond_all(const strata_oc_facts* f, const char* conds, int* syntax_err) {
    char* copy;
    char* p;
    int ok = 1;
    *syntax_err = 0;
    if (strcmp(conds, "*") == 0) return 1;
    copy = strata_oc_dup(conds, strlen(conds));
    p = copy;
    while (*p != '\0') {
        char* comma = strchr(p, ',');
        char* tok;
        int r;
        if (comma != NULL) *comma = '\0';
        tok = strata_oc_trim(p);
        if (*tok == '\0') { *syntax_err = 1; ok = 0; break; }
        r = strata_op_cond_one(f, tok);
        if (r < 0) { *syntax_err = 1; ok = 0; break; }
        if (r == 0) { ok = 0; break; }
        if (comma == NULL) break;
        p = comma + 1;
    }
    free(copy);
    return ok;
}

typedef struct strata_op_row {
    int kind;   /* 1 FAMILY, 2 SET, 3 TUNE */
    int line;
    char cls;
    char* f1;
    char* f2;
    char* f3;
} strata_op_row;

/* L1 (ruling 5 Dec (f)): the name of a switch that an engine reads by its own name is DATA of the adapter: the fact "r.sw.<key>" holds the name
 * for the value of the fact <key>. No fact = no row (the engine reads its parent value). The core names no engine switch. */
static inline const char* strata_op_sw_name(const strata_oc_facts* f, const char* key) {
    char k[96];
    const char* n;
    snprintf(k, sizeof(k), "r.sw.%s", key);
    n = strata_oc_get(f, k);
    return (n != NULL && *n != '\0') ? n : NULL;
}

/* Tier 3: composite auto rules (OEP2:224-241, REVC-1.md:124). */
/* U-B3a-3 (B0-13): hard = 1 when STRATA_ONE_LANE=auto or STRATA_ONE_STRICT=1. Then a missing owner floor (owner.min_avail_ram_gb) while the fact
 * pc.mem.avail_gb is read is a fault: one line, return -1 (the caller exits 2). No literal floor: the row is not made with no floor. 0: ok. */
static inline int strata_op_eval_auto(const strata_oc_facts* f, strata_op_table* t, int class_max_r, int hard, FILE* log) {
    double pin_cap_gb = 0.0, avail_gb = 0.0, min_avail_gb = 0.0, exp_gb = 0.0;
    double vfix = 0.0, vnode = 0.0, dfix = 0.0, res_mib = 0.0;
    int have_floor = 0, rc = 0;
    const char* s;
    char buf[64];

    /* 1. Mo owner limit: owner.pin_cap_gb (FO:40, INTENT 203/206: <= 8 GB, NO formula). */
    if (strata_oc_get_dbl(f, "owner.pin_cap_gb", &pin_cap_gb) && pin_cap_gb > 0.0) {
        long long cap_b = (long long) (pin_cap_gb * 1000000000.0 + 0.5);
        snprintf(buf, sizeof(buf), "%lld", cap_b);
        strata_op_table_put(t, "STRATA_ONE_PIN_CAP_BYTES", buf, 3, 'A', "auto:owner.pin_cap_gb");
        ++t->n_auto;
    } else if (strata_oc_get(f, "pc.mem.avail_gb") != NULL) {
        /* ROWGUARD (rank 25): no owner.pin_cap_gb row = pin cap 0 (the ledger fails closed). Say it at the start; a hard run stops. */
        if (log != NULL) fprintf(log, "%s one-params: owner.pin_cap_gb missing or not above 0: the pin cap is 0 and no pin is booked%s\n",
                                 hard ? "[one-fault]" : "[one-pin] WARNING", hard ? ": stop (exit 2)" : "");
        if (hard) rc = -1;
    }

    /* 2. Composite 3-input min for E2 arena & store_gb (fires on pilot PC without pc_key override!). */
    have_floor = (strata_oc_get_dbl(f, "owner.min_avail_ram_gb", &min_avail_gb) && min_avail_gb > 0.0);   /* the floor is owner data: no literal (B0-13) */
    if (!have_floor && strata_oc_get(f, "pc.mem.avail_gb") != NULL && hard) {
        if (log != NULL) fprintf(log, "[one-fault] one-params: owner.min_avail_ram_gb missing: stop (exit 2)\n");
        rc = -1;
    }
    if (have_floor && strata_oc_get_dbl(f, "pc.mem.avail_gb", &avail_gb) && avail_gb > min_avail_gb) {
        double free_store = floor(avail_gb - min_avail_gb);
        if (free_store < 0.0) free_store = 0.0;
        snprintf(buf, sizeof(buf), "%lld", (long long) free_store);
        strata_op_table_put(t, "STRATA_ONE_STORE_GB", buf, 3, 'A', "auto:avail_minus_floor");
        ++t->n_auto;
        if (pin_cap_gb > 0.0) {
            double arena = free_store < pin_cap_gb ? free_store : pin_cap_gb;
            if (strata_oc_get_dbl(f, "m.experts_gb", &exp_gb) && exp_gb > 0.0 && exp_gb < arena) {
                arena = exp_gb;
            }
            snprintf(buf, sizeof(buf), "%.2f", arena);
            strata_op_table_put(t, "STRATA_ONE_E2_ARENA_GB", buf, 3, 'A', "auto:min3_e2_arena");
            ++t->n_auto;
        }
    }

    /* 3. Reserve MiB auto rule. Order (U-B3a-4, B0-59): the user name (tier 1, the caller); the dynamic rule when pair.reserve.base_mib exists (NO table row:
     * the value depends on N and C, so the engine asks one_reserve_bytes each time; the rows are checked here, a bad row = a fault); the scalar row pair.reserve_mib;
     * the row pc.gpu.reserve_boot_mib; the row pair.reserve_fallback_mib (the place of the old vram rule); then no row (STRATA_ONE_STRICT=1 is a fault). */
    {
        one_reserve_rows rr;
        const int drc = one_reserve_rows_load(f, &rr, log);
        if (drc < 0) rc = -1;
        if (drc == 0 && rr.kind_rows[0] != '\0' && log != NULL) {
            const char* dk = strata_oc_active_drafter_kind(f);
            fprintf(log, "[one-params] {\"v\":1,\"tp\":\"RESERVE_KIND\",\"src\":\"auto:pair.reserve.dyn\",\"kind\":\"%s\",\"rows\":\"%s\"}\n",
                    dk != NULL ? dk : "", rr.kind_rows);
        }
        if (drc != 1) goto reserve_done;
    }
    if (strata_oc_get_dbl(f, "pair.reserve_mib", &res_mib) && res_mib > 0.0) {
        snprintf(buf, sizeof(buf), "%lld", (long long) res_mib);
        strata_op_table_put(t, "STRATA_ONE_RESERVE_MIB", buf, 3, 'A', "auto:pair.reserve_mib");
        ++t->n_auto;
    } else if (strata_oc_get_dbl(f, "pc.gpu.reserve_boot_mib", &res_mib) && res_mib > 0.0) {
        snprintf(buf, sizeof(buf), "%lld", (long long) res_mib);
        strata_op_table_put(t, "STRATA_ONE_RESERVE_MIB", buf, 3, 'A', "auto:pc.gpu.reserve_boot_mib");
        ++t->n_auto;
    } else if (strata_oc_get_dbl(f, "pair.reserve_fallback_mib", &res_mib) && res_mib > 0.0) {
        /* U-ADAPT-CORE: the place of the old VRAM rule (last in the order): a data row of the pair file, 200 MiB on the box (the old rule gave 200 for a card of 12000 MiB or more). */
        snprintf(buf, sizeof(buf), "%lld", (long long) res_mib);
        strata_op_table_put(t, "STRATA_ONE_RESERVE_MIB", buf, 3, 'A', "auto:pair.reserve_fallback_mib");
        ++t->n_auto;
    } else {
        /* U-ADAPT-CORE: no reserve data = NO row. The table does not make a number from the VRAM size (the old rule held 200 and 128 MiB of the box, and a
         * r.reserve_single_mib fact of the Inkling2 adapter). The value of the box is the row pair.reserve_fallback_mib of the pair file. STRATA_ONE_STRICT=1 = a fault. */
        const char* st = strata_op_env_nonempty("STRATA_ONE_STRICT");
        if (st != NULL && strcmp(st, "1") == 0) {
            if (log != NULL) fprintf(log, "[one-fault] one-params: no reserve row (pair.reserve.*, pair.reserve_mib, pc.gpu.reserve_boot_mib or pair.reserve_fallback_mib): stop (exit 2)\n");
            rc = -1;
        }
    }
reserve_done:

    /* 4. Pair calibration verify/draft cost line (removes hardcoded 15.31 + 2.368 M). */
    if (strata_op_sw_name(f, "pair.verify.fixed_us") != NULL && strata_oc_get_dbl(f, "pair.verify.fixed_us", &vfix) && vfix > 0.0) {
        snprintf(buf, sizeof(buf), "%lld", (long long) (vfix + 0.5));
        strata_op_table_put(t, strata_op_sw_name(f, "pair.verify.fixed_us"), buf, 3, 'A', "auto:pair.verify.fixed_us");
        ++t->n_auto;
    }
    if (strata_op_sw_name(f, "pair.verify.node_us") != NULL && strata_oc_get_dbl(f, "pair.verify.node_us", &vnode) && vnode > 0.0) {
        snprintf(buf, sizeof(buf), "%lld", (long long) (vnode + 0.5));
        strata_op_table_put(t, strata_op_sw_name(f, "pair.verify.node_us"), buf, 3, 'A', "auto:pair.verify.node_us");
        ++t->n_auto;
    }
    if (strata_op_sw_name(f, "pair.draft.fixed_us") != NULL && strata_oc_get_dbl(f, "pair.draft.fixed_us", &dfix) && dfix > 0.0) {
        snprintf(buf, sizeof(buf), "%lld", (long long) (dfix + 0.5));
        strata_op_table_put(t, strata_op_sw_name(f, "pair.draft.fixed_us"), buf, 3, 'A', "auto:pair.draft.fixed_us");
        ++t->n_auto;
    }

    /* 5. Model data file paths (OEP2:225, DRAFTERS-DESIGN.md:254). */
    s = strata_oc_get(f, "m.expert_profile");
    if (s != NULL && *s != '\0' && strata_op_sw_name(f, "m.expert_profile") != NULL) {
        strata_op_table_put(t, strata_op_sw_name(f, "m.expert_profile"), s, 3, 'A', "auto:m.expert_profile");
        ++t->n_auto;
    }
    s = strata_oc_get(f, "m.drafter.file");
    if (s != NULL && *s != '\0' && class_max_r >= 2 && strata_op_sw_name(f, "m.drafter.file") != NULL) {
        strata_op_table_put(t, strata_op_sw_name(f, "m.drafter.file"), s, 3, 'B', "auto:m.drafter.file");
        ++t->n_auto;
    }

    /* 6. Measured PC calibration micro-probe verdicts (FAR:45: NEVER from inventory).
     * L1: the switch names (and any mapped value for verdict 1) are adapter data (r.sw.pc.probe.*, r.swv.pc.probe.*).
     * The adapter that owns the probes gives the one names of one-alias.txt:152, :385, :386; an engine without those facts gets no row (unset = the parent). */
    s = strata_oc_get(f, "pc.probe.stage_thp");
    if (s != NULL && (*s == '0' || *s == '1') && s[1] == '\0' && strata_op_sw_name(f, "pc.probe.stage_thp") != NULL) {
        if (*s == '1') {
            const char* v1 = strata_oc_get(f, "r.swv.pc.probe.stage_thp");
            strata_op_table_put(t, strata_op_sw_name(f, "pc.probe.stage_thp"), (v1 != NULL && *v1 != '\0') ? v1 : s, 3, 'A', "auto:pc.probe.stage_thp");
            ++t->n_auto;
        }
    }
    s = strata_oc_get(f, "pc.probe.direct_dma");
    if (s != NULL && (*s == '0' || *s == '1') && s[1] == '\0' && strata_op_sw_name(f, "pc.probe.direct_dma") != NULL) {
        strata_op_table_put(t, strata_op_sw_name(f, "pc.probe.direct_dma"), s, 3, 'A', "auto:pc.probe.direct_dma");
        ++t->n_auto;
    }
    s = strata_oc_get(f, "pc.probe.io_pcores");
    if (s != NULL && (*s == '0' || *s == '1') && s[1] == '\0' && strata_op_sw_name(f, "pc.probe.io_pcores") != NULL) {
        strata_op_table_put(t, strata_op_sw_name(f, "pc.probe.io_pcores"), s, 3, 'A', "auto:pc.probe.io_pcores");
        ++t->n_auto;
    }
    return rc;
}

/* U-B3a-3 (B0-13): 1 when the lane is "auto" (the user env, a tier 1..3 row of the table, or the first SET row that holds for these facts) or
 * STRATA_ONE_STRICT=1. Then a row "@fact" with no fact is a fault, not a silent skip. */
static inline int strata_op_hard_lane(const strata_oc_facts* f, const strata_op_table* tmp, const strata_op_row* rows, int nrows, int class_max_r) {
    const char* v = strata_op_env_nonempty("STRATA_ONE_STRICT");
    const char* l = strata_op_env_nonempty("STRATA_ONE_LANE");
    int i, serr = 0;
    if (v != NULL && strcmp(v, "1") == 0) return 1;
    if (l == NULL) {
        for (i = 0; i < tmp->n; ++i) if (strcmp(tmp->a[i].name, "STRATA_ONE_LANE") == 0) { l = tmp->a[i].val; break; }
    }
    for (i = 0; l == NULL && i < nrows; ++i) {
        if (rows[i].kind != 2 || strcmp(rows[i].f1, "STRATA_ONE_LANE") != 0) continue;
        if (strata_op_class_rank(rows[i].cls) > class_max_r) continue;
        if (strata_op_cond_all(f, rows[i].f3, &serr)) l = rows[i].f2;
    }
    return l != NULL && strcmp(l, "auto") == 0;
}

/* Resolve profile + 3 data files into table `out`.
 * Returns 0 on success (profile active or off), -1 on any fault (nothing committed to `out`).
 * HOT SWAP (unit HS-1): extra_facts (NULL: none) are the rows that the family probe of a NEW model file found in memory. They are set into `facts` right after the 3 files are loaded
 * and before any rule runs, so they win over a row of the same key in the model file of the old model; the rows of the files that they do not name stay. strata_op_resolve below is this
 * call with no extra rows. */
static inline int strata_op_resolve_ov(const char* profile_path,
                                       const char* pc_path,
                                       const char* model_path,
                                       const char* pair_path,
                                       const char* class_max_str,
                                       const strata_oc_facts* extra_facts,
                                       strata_oc_facts* facts,
                                       strata_op_table* out,
                                       FILE* log) {
    size_t n = 0, pos = 0;
    char* raw = NULL;
    char* line = NULL;
    int form_ver = 0;
    int lineno = 0;
    int faults = 0;
    strata_op_row* rows = NULL;
    int nrows = 0, rcap = 0;
    char class_max = 'A';
    int class_max_r = 1;
    int i;
    strata_op_table tmp;

    memset(&tmp, 0, sizeof(tmp));
    if (profile_path == NULL || *profile_path == '\0') return 0;

    if (class_max_str != NULL && *class_max_str != '\0') {
        if (strlen(class_max_str) != 1 || strata_op_class_rank(class_max_str[0]) == 0) {
            if (log != NULL) fprintf(log, "[one-fault] invalid STRATA_ONE_CLASS_MAX=%s (must be A, B, or C)\n", class_max_str);
            return -1;
        }
        class_max = (char) toupper((unsigned char) class_max_str[0]);
        class_max_r = strata_op_class_rank(class_max);
    }

    if (strata_oc_load_three(facts, pc_path, model_path, pair_path, log) != 0) {
        return -1;
    }
    if (extra_facts != NULL) {
        for (i = 0; i < extra_facts->n; ++i) strata_oc_set(facts, extra_facts->a[i].k, extra_facts->a[i].v);
    }
    {
        char cm_s[2] = { class_max, '\0' };
        strata_oc_set(facts, "policy.class_max", cm_s);
        strata_oc_set_ll(facts, "policy.class_max_num", (long long) class_max_r);
    }

    raw = strata_oc_read_file(profile_path, &n);
    if (raw == NULL) {
        if (log != NULL) fprintf(log, "[one-fault] cannot read profile: %s\n", profile_path);
        return -1;
    }
    tmp.fnv = strata_op_fnv1a(raw, n);
    tmp.class_max = class_max;

    while (strata_oc_next_line(raw, n, &pos, &line)) {
        char* s;
        char* flds[8];
        int nf = 0;
        char* p;
        ++lineno;
        s = strata_oc_trim(line);
        if (*s == '\0' || *s == '#') continue;
        p = s;
        while (nf < 7) {
            char* bar = strchr(p, '|');
            flds[nf++] = p;
            if (bar == NULL) break;
            *bar = '\0';
            p = bar + 1;
        }
        if (form_ver == 0) {
            if (nf == 2 && strcmp(flds[0], "FORM") == 0) {
                if (strcmp(flds[1], STRATA_OP_FORM1) == 0) { form_ver = 1; continue; }
                if (strcmp(flds[1], STRATA_OP_FORM2) == 0) { form_ver = 2; continue; }
            }
            if (log != NULL) fprintf(log, "[one-fault] %s:%d bad FORM header\n", profile_path, lineno);
            ++faults;
            break;
        }
        if (strcmp(flds[0], "FAMILY") == 0) {
            if (nf != 3) {
                if (log != NULL) fprintf(log, "[one-fault] %s:%d FAMILY needs 3 fields\n", profile_path, lineno);
                ++faults;
                continue;
            }
            if (nrows == rcap) {
                rcap = rcap > 0 ? 2 * rcap : 64;
                rows = (strata_op_row*) strata_oc_mem(rows, (size_t) rcap * sizeof(strata_op_row));
            }
            rows[nrows].kind = 1;
            rows[nrows].line = lineno;
            rows[nrows].cls = 'A';
            rows[nrows].f1 = strata_oc_dup(flds[1], strlen(flds[1]));
            rows[nrows].f2 = strata_oc_dup(flds[2], strlen(flds[2]));
            rows[nrows].f3 = NULL;
            ++nrows;
        } else if (strcmp(flds[0], "SET") == 0 || strcmp(flds[0], "TUNE") == 0) {
            int is_tune = (strcmp(flds[0], "TUNE") == 0);
            char rc_cls = 'A';
            const char* name_s;
            const char* val_s;
            const char* cond_s;
            if (form_ver == 2) {
                if (nf < 5 || nf > 6 || strlen(flds[3]) != 1 || strata_op_class_rank(flds[3][0]) == 0) {
                    if (log != NULL) fprintf(log, "[one-fault] %s:%d %s needs 5..6 fields with class A|B|C\n", profile_path, lineno, flds[0]);
                    ++faults;
                    continue;
                }
                name_s = flds[1];
                val_s = flds[2];
                rc_cls = (char) toupper((unsigned char) flds[3][0]);
                cond_s = flds[4];
            } else {
                if (nf < 4 || nf > 5 || is_tune) {
                    if (log != NULL) fprintf(log, "[one-fault] %s:%d bad %s row in one-profile-1\n", profile_path, lineno, flds[0]);
                    ++faults;
                    continue;
                }
                name_s = flds[1];
                val_s = flds[2];
                cond_s = flds[3];
            }
            if (*name_s == '\0') {
                if (log != NULL) fprintf(log, "[one-fault] %s:%d empty switch name\n", profile_path, lineno);
                ++faults;
                continue;
            }
            if (strata_op_is_early(name_s)) {   /* one/x5-u10d: the engine reads this switch before the resolver */
                if (log != NULL) fprintf(log, "[one-fault] %s:%d the engine reads %s before the profile (the early list)\n", profile_path, lineno, name_s);
                ++faults;
                continue;
            }
            if (nrows == rcap) {
                rcap = rcap > 0 ? 2 * rcap : 64;
                rows = (strata_op_row*) strata_oc_mem(rows, (size_t) rcap * sizeof(strata_op_row));
            }
            rows[nrows].kind = is_tune ? 3 : 2;
            rows[nrows].line = lineno;
            rows[nrows].cls = rc_cls;
            rows[nrows].f1 = strata_oc_dup(name_s, strlen(name_s));
            rows[nrows].f2 = strata_oc_dup(val_s, strlen(val_s));
            rows[nrows].f3 = strata_oc_dup(cond_s, strlen(cond_s));
            ++nrows;
        } else {
            if (log != NULL) fprintf(log, "[one-fault] %s:%d unknown row kind %s\n", profile_path, lineno, flds[0]);
            ++faults;
        }
    }
    free(raw);

    if (form_ver == 0 && faults == 0) {
        if (log != NULL) fprintf(log, "[one-fault] %s empty profile\n", profile_path);
        ++faults;
    }

    /* Validate all condition syntax before committing anything. */
    if (faults == 0) {
        const char* fam = "unknown";
        {   /* one/x5-u8a: a present r.reserve_single_mib must be a whole number 1..1048576 (MiB; the range of STRATA_ONE_RESERVE_MIB); else fault, the caller exits 2. */
            const char* rs = strata_oc_get(facts, "r.reserve_single_mib");
            if (rs != NULL) {
                char* rend = NULL;
                errno = 0;   /* SW1 (U8a MINOR 1): an overflow gives ERANGE; a leading blank or sign is not a whole number of the form */
                long long rv = strtoll(rs, &rend, 10);
                if (*rs < '0' || *rs > '9' || rend == rs || *rend != '\0' || rv < 1 || errno == ERANGE || rv > 1048576LL) {
                    if (log != NULL) fprintf(log, "[one-fault] bad fact r.reserve_single_mib=%s (need a whole number 1..1048576)\n", rs);
                    ++faults;
                }
            }
        }
        for (i = 0; i < nrows; ++i) {
            int serr = 0;
            if (rows[i].kind == 1) {
                int m = strata_op_cond_all(facts, rows[i].f2, &serr);
                if (serr) {
                    if (log != NULL) fprintf(log, "[one-fault] %s:%d bad FAMILY condition: %s\n", profile_path, rows[i].line, rows[i].f2);
                    ++faults;
                } else if (m && strcmp(fam, "unknown") == 0) {
                    fam = rows[i].f1;
                }
            }
        }
        strata_oc_set(facts, "family", fam);
        snprintf(tmp.family, sizeof(tmp.family), "%s", fam);
        for (i = 0; i < nrows; ++i) {
            int serr = 0;
            if (rows[i].kind >= 2) {
                (void) strata_op_cond_all(facts, rows[i].f3, &serr);
                if (serr) {
                    if (log != NULL) fprintf(log, "[one-fault] %s:%d bad condition: %s\n", profile_path, rows[i].line, rows[i].f3);
                    ++faults;
                }
            }
        }
    }

    if (faults == 0) {
        /* Tier 1: user env overrides for any switch mentioned in profile or auto rules. */
        for (i = 0; i < nrows; ++i) {
            if (rows[i].kind >= 2) {
                const char* u = strata_op_env_nonempty(rows[i].f1);
                if (u != NULL && !strata_op_table_has(&tmp, rows[i].f1)) {
                    strata_op_table_put(&tmp, rows[i].f1, u, 1, rows[i].cls, "user");
                    ++tmp.n_user;
                }
            }
        }
        const int hard = strata_op_hard_lane(facts, &tmp, rows, nrows, class_max_r);   /* U-B3a-3 (B0-13) */
        int at_faults = 0;
        /* Tier 2: TUNE rows (explicit pc_key measured tuning overrides). */
        for (i = 0; i < nrows; ++i) {
            int serr = 0;
            if (rows[i].kind != 3) continue;
            if (strata_op_class_rank(rows[i].cls) > class_max_r) { ++tmp.n_skip_class; continue; }
            if (strata_op_cond_all(facts, rows[i].f3, &serr)) {
                const char* val = rows[i].f2;
                if (val[0] == '@') {
                    val = strata_oc_get(facts, val + 1);
                    if (val == NULL) {
                        if (hard && !strata_op_table_has(&tmp, rows[i].f1)) {   /* B0-13: a row that holds and has no fact is loud under lane=auto or strict (a user env value answers the row) */
                            if (log != NULL) fprintf(log, "[one-fault] one-profile: @%s missing for row %s (lane=auto): stop (exit 2)\n", rows[i].f2 + 1, rows[i].f1);
                            ++at_faults;
                        }
                        ++tmp.n_nomatch;
                        continue;
                    }
                }
                if (!strata_op_table_has(&tmp, rows[i].f1)) {
                    strata_op_table_put(&tmp, rows[i].f1, val, 2, rows[i].cls, "tune");
                    ++tmp.n_tune;
                }
            } else {
                ++tmp.n_nomatch;
            }
        }
        /* Tier 3: composite auto rules (run BEFORE generic SET rows so pilot PC exercises them!). */
        if (strata_op_eval_auto(facts, &tmp, class_max_r, hard, log) != 0) ++at_faults;   /* B0-13: owner.min_avail_ram_gb missing */
        /* Respect user env override on any auto-rule switch. */
        for (i = 0; i < tmp.n; ++i) {
            if (tmp.a[i].tier == 3) {
                const char* u = strata_op_env_nonempty(tmp.a[i].name);
                if (u != NULL) {
                    strata_op_table_put(&tmp, tmp.a[i].name, u, 1, tmp.a[i].cls, "user");
                    ++tmp.n_user;
                }
            }
        }
        /* Tier 4: capability + format SET rows, filtered by class_max. */
        for (i = 0; i < nrows; ++i) {
            int serr = 0;
            if (rows[i].kind != 2) continue;
            if (strata_op_class_rank(rows[i].cls) > class_max_r) { ++tmp.n_skip_class; continue; }
            if (strata_op_cond_all(facts, rows[i].f3, &serr)) {
                const char* val = rows[i].f2;
                if (val[0] == '@') {
                    val = strata_oc_get(facts, val + 1);
                    if (val == NULL) {
                        if (hard && !strata_op_table_has(&tmp, rows[i].f1)) {   /* B0-13: an earlier tier that gave the switch answers the row */
                            if (log != NULL) fprintf(log, "[one-fault] one-profile: @%s missing for row %s (lane=auto): stop (exit 2)\n", rows[i].f2 + 1, rows[i].f1);
                            ++at_faults;
                        }
                        ++tmp.n_nomatch;
                        continue;
                    }
                }
                if (!strata_op_table_has(&tmp, rows[i].f1)) {
                    strata_op_table_put(&tmp, rows[i].f1, val, 4, rows[i].cls, "profile");
                    ++tmp.n_set;
                }
            } else {
                ++tmp.n_nomatch;
            }
        }
        if (at_faults > 0) {   /* B0-13: nothing is committed to out; the caller exits 2 */
            faults += at_faults;
            strata_op_table_free(&tmp);
        } else {
        tmp.active = 1;
        strata_op_table_free(out);
        *out = tmp;
        if (out == strata_op_global()) strata_op_facts_snap_set(facts);   /* U-B3a-4 (B0-59): the live readers take these facts */
#if defined(STRATA_ONE_CORE_HPP)
        if (out == strata_op_global()) {
            for (i = 0; i < out->n; ++i) {
                strata_one_ov_set(out->a[i].name, out->a[i].val);
            }
        }
#endif
        if (log != NULL) {
            const char* eng = strata_oc_get(facts, "engine");
            const char* pck = strata_oc_get(facts, "pc.pc_key");
            for (i = 0; i < out->n; ++i) {
                fprintf(log, "[one-params] {\"v\":1,\"tp\":\"SET\",\"name\":\"%s\",\"val\":\"%s\",\"tier\":%d,\"class\":\"%c\",\"src\":\"%s\"}\n",
                        out->a[i].name, out->a[i].val, out->a[i].tier, out->a[i].cls, out->a[i].src);
            }
            fprintf(log, "[one-params] {\"v\":1,\"tp\":\"RESOLVE\",\"engine\":\"%s\",\"family\":\"%s\",\"pc\":\"%s\",\"class_max\":\"%c\",\"fnv\":\"%016llx\",\"set\":%d,\"auto\":%d,\"tune\":%d,\"user\":%d,\"skip_class\":%d,\"nomatch\":%d}\n",
                    eng ? eng : "unknown", out->family, pck ? pck : "none", out->class_max,
                    (unsigned long long) out->fnv, out->n_set, out->n_auto, out->n_tune,
                    out->n_user, out->n_skip_class, out->n_nomatch);
        }
        }   /* at_faults == 0 */
    } else {
        strata_op_table_free(&tmp);
    }

    for (i = 0; i < nrows; ++i) {
        free(rows[i].f1);
        free(rows[i].f2);
        free(rows[i].f3);
    }
    free(rows);
    return faults == 0 ? 0 : -1;
}

static inline int strata_op_resolve(const char* profile_path,
                                    const char* pc_path,
                                    const char* model_path,
                                    const char* pair_path,
                                    const char* class_max_str,
                                    strata_oc_facts* facts,
                                    strata_op_table* out,
                                    FILE* log) {
    return strata_op_resolve_ov(profile_path, pc_path, model_path, pair_path, class_max_str, NULL, facts, out, log);
}

#if defined(STRATA_ONE_CORE_HPP)
/* FX1 (UB-T10, UB-T8): the pair facts for the hubs. The hub gives them to strata_dr_rule_apply and to the model rule kernels.
 * Same gate as strata_op_resolve: no profile path or no pair path = no facts loaded (out stays as it is: the parent).
 * 0: ok (loaded or nothing to load); -1: the pair file cannot be read (one line in log; the caller exits 2).
 * The keys are "pair.<key>" as in strata_oc_load_three. The caller frees `out` with strata_one_facts_free. */
static inline int strata_op_pair_facts(strata_one_facts* out, const char* profile_path, const char* pair_path, FILE* log) {
    strata_oc_facts f;
    int i;
    if (profile_path == NULL || *profile_path == '\0' || pair_path == NULL || *pair_path == '\0') return 0;
    strata_oc_facts_init(&f);
    if (strata_oc_load_kv(&f, pair_path, "pair.", "pair.") < 0) {
        if (log != NULL) fprintf(log, "[one-fault] cannot read pair file: %s\n", pair_path);
        strata_oc_facts_free(&f);
        return -1;
    }
    for (i = 0; i < f.n; ++i) strata_one_set(out, f.a[i].k, f.a[i].v);
    strata_oc_facts_free(&f);
    return 0;
}

#endif /* STRATA_ONE_CORE_HPP */

#ifdef __cplusplus
}
#endif

#endif /* STRATA_ONE_PARAMS_HPP */
