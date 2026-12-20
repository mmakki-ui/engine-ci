/* core/one_drafter.hpp - one/core3: the shared drafter port of the ONE ENGINE core (step D1, 28 Nov 2026).
 * The SAME bytes are in the Inkling2 tree and in the DeepSeek tree. Host code only. Compiles as C11 and as C++17.
 * Holds no engine type, no model name, no model constant, no PC constant and no lever switch name (STANDING-RULES 7).
 *
 * Design: desk/one-engine/DRAFTERS-DESIGN.md (sections 2.2, 2.3, 2.5, 2.6, 2.7).
 * Core switches (each read through strata_one_env of core/one_core.hpp):
 *   STRATA_ONE_DRAFTER        comma list of kind ids in priority order (unset/empty = off, parent path)
 *   STRATA_ONE_DRAFTER_FILE   path to drafter file, or @m.drafter
 *   STRATA_ONE_DRAFTER_TAPS   comma list of tap visit/layer ids (unset = file header, then manifest)
 *   STRATA_ONE_DRAFT_FORM     "tree" or "chain" (unset = tree when engine and drafter support it)
 *   STRATA_ONE_DRAFT_NODES    integer upper bound on max_nodes (unset = engine limit)
 *   STRATA_ONE_DRAFT_RULE     "on" or "off" (unset = off = parent): the on/off rule of B10 below; constants are pair facts
 * Records on stderr: "[one-drafter] " + one JSON object (tp: OPEN, REFUSED, RUN).
 * Faults: "[one-drafter] FAULT: ..." (unknown kind, bad form/nodes/taps, core vs lever switch conflict -> return -1).
 */
#ifndef STRATA_ONE_DRAFTER_HPP
#define STRATA_ONE_DRAFTER_HPP

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "one_core.hpp"
#include "one_reader.hpp"
#include "one_facts.hpp"   /* B10: the rule reads its constants as pair facts */

#define STRATA_DR_MAX_TAPS  16
#define STRATA_DR_MAX_KINDS 8
#define STRATA_DR_MAX_TREE  64

enum {
    STRATA_DR_KV_NONE = 0,
    STRATA_DR_KV_RING = 1,
    STRATA_DR_KV_GROW = 2,
    STRATA_DR_KV_FULL = 3
};

enum {
    STRATA_DR_FORM_CHAIN = 1,
    STRATA_DR_FORM_TREE  = 2,
    STRATA_DR_FORM_BOTH  = 3
};

enum {
    STRATA_DR_TAP_NONE   = 0,
    STRATA_DR_TAP_ALL    = 1,
    STRATA_DR_TAP_WINDOW = 2,
    STRATA_DR_TAP_STEP   = 3
};

/* The tree that the verify loop takes (DRAFTERS-DESIGN.md section 2.2). */
typedef struct strata_dr_tree {
    int      n;        /* nodes; node 0 = the anchor */
    int      cap;      /* capacity of arrays */
    int32_t* tok;      /* [cap] token ids */
    int16_t* parent;   /* [cap] parent[i] < i; parent[0] = -1 (topological order) */
    uint8_t* depth;    /* [cap] depth[0] = 0; depth[i] = depth[parent[i]] + 1 */
    float*   score;    /* [cap] joint survival estimate 0..1; 1.0f for anchor */
    uint8_t* src;      /* [cap] index of the drafter that gave the node */
} strata_dr_tree;

/* The tree budget: caller passes it for each step. */
typedef struct strata_dr_budget {
    int    max_nodes;   /* verify rows free in this step */
    int    max_depth;   /* most draft positions after the anchor */
    int    chain_only;  /* 1: engine verify takes one path only */
    double draft_us;    /* measured draft + commit fixed cost (0 = no cost cut) */
    double fixed_us;    /* measured verify fixed cost */
    double node_us;     /* measured cost per verify row (<= 0 = no cost cut) */
} strata_dr_budget;

/* Opaque tap pointers for observe(). */
typedef struct strata_dr_taps {
    int n_taps;
    int tap_width;
    const void* const* ptrs;
} strata_dr_taps;

/* Target model facts for open() compatibility checks. */
typedef struct strata_dr_target {
    const char* engine;
    int vocab_size;
    int hidden_size;
    int n_taps;
    int tap_ids[STRATA_DR_MAX_TAPS];
    int max_slots;
    int max_tree_nodes;
    int max_tree_depth;
    int verify_exact;
} strata_dr_target;

/* Drafter needs declared as data (DRAFTERS-DESIGN.md section 2.3). */
typedef struct strata_dr_needs {
    int n_taps;
    int tap_ids[STRATA_DR_MAX_TAPS];
    int tap_width;
    int tap_positions;
    int needs_embed;
    int needs_head;
    int needs_logits;
    int kv_kind;
    uint64_t kv_bytes_pos;
    int kv_window;
    uint64_t card_fixed_bytes;
    int per_slot_state;
    int forms;
    int block;
    int sampled;
    int vocab_size;
    int hidden_size;
} strata_dr_needs;

/* The drafter port interface (DRAFTERS-DESIGN.md section 2.2). */
typedef struct strata_drafter {
    const strata_dr_needs* needs;
    int  (*open)(struct strata_drafter*, const strata_reader* file, const strata_dr_target* t, char* why, size_t nwhy);
    int  (*propose)(struct strata_drafter*, int slot, int32_t anchor_tok, int64_t anchor_pos,
                    const strata_dr_budget* b, strata_dr_tree* out);
    void (*observe)(struct strata_drafter*, int slot, const strata_dr_taps* taps, int64_t p0, int n);
    void (*result)(struct strata_drafter*, int slot, const strata_dr_tree* t, const int* path, int n_emit);
    void (*reset)(struct strata_drafter*, int slot);
    int  (*save)(struct strata_drafter*, int slot, int64_t pos, void* image);
    int  (*restore)(struct strata_drafter*, int slot, int64_t pos, const void* image);
    void (*close)(struct strata_drafter*);
    void* self;
} strata_drafter;

/* Drafter kind registry row (DRAFTERS-DESIGN.md section 2.5 + step D6). */
typedef struct strata_dr_kind {
    const char* id;
    const char* containers;
    int needs_file;
    int supported;
    const char* refuse_why;
} strata_dr_kind;

static inline const strata_dr_kind* strata_dr_kind_table(int* n_out) {
    static const strata_dr_kind tbl[] = {
        { "dflash2",     "safetensors,gguf",   1, 1, "" },
        { "lookup",      "",                   0, 1, "" },
        { "dspark",      "strata,safetensors", 0, 1, "" }
    };
    if (n_out != NULL) *n_out = (int) (sizeof(tbl) / sizeof(tbl[0]));
    return tbl;
}

/* A drafter kind that is data, not code: the KIND rows of the alias data file (STRATA_ONE_ALIAS; one/wp2). Not found: NULL. */
#include "one_alias.hpp"   /* one/lookup (WP9): the KIND row reader */
typedef struct strata_dr_dkind { strata_dr_kind k; char id[48]; char cont[96]; char why[200]; int used; } strata_dr_dkind;

static inline const strata_dr_kind* strata_dr_kind_data_find(const char* id) {
    static strata_dr_dkind c[4];
    char path[1024];
    int i, nf = 0, sup = 0;
    for (i = 0; i < 4; ++i)
        if (c[i].used && strcmp(c[i].id, id) == 0) return &c[i].k;
    for (i = 0; i < 4 && c[i].used; ++i) { }
    if (i >= 4 || strlen(id) >= sizeof(c[i].id)) return NULL;
    if (!strata_one_alias_path(path, sizeof path)) return NULL;
    if (strata_one_alias_kind(path, id, c[i].cont, sizeof c[i].cont, &nf, &sup, c[i].why, sizeof c[i].why) != 1) return NULL;
    memcpy(c[i].id, id, strlen(id) + 1);
    c[i].k.id = c[i].id;
    c[i].k.containers = c[i].cont;
    c[i].k.needs_file = nf;
    c[i].k.supported = sup;
    c[i].k.refuse_why = c[i].why;
    c[i].used = 1;
    return &c[i].k;
}

static inline const strata_dr_kind* strata_dr_kind_find(const char* id) {
    int n = 0, i;
    const strata_dr_kind* tbl = strata_dr_kind_table(&n);
    if (id == NULL || *id == '\0') return NULL;
    for (i = 0; i < n; ++i)
        if (strcmp(tbl[i].id, id) == 0) return &tbl[i];
    return strata_dr_kind_data_find(id);
}

/* ---- the 5 core switch readers (each read through strata_one_env) ---- */
static inline const char* strata_dr_env_drafter(void) { return strata_one_env("STRATA_ONE_DRAFTER"); }
static inline const char* strata_dr_env_file(void) { return strata_one_env("STRATA_ONE_DRAFTER_FILE"); }
static inline const char* strata_dr_env_taps(void) { return strata_one_env("STRATA_ONE_DRAFTER_TAPS"); }
static inline const char* strata_dr_env_form(void) { return strata_one_env("STRATA_ONE_DRAFT_FORM"); }
static inline const char* strata_dr_env_nodes(void) { return strata_one_env("STRATA_ONE_DRAFT_NODES"); }

static inline int strata_dr_on(void) { return strata_dr_env_drafter() != NULL; }

/* Parsed core switch configuration. */
typedef struct strata_dr_cfg {
    int active;
    int n_kinds;
    char kinds[STRATA_DR_MAX_KINDS][32];
    const char* file;
    int n_taps;
    int tap_ids[STRATA_DR_MAX_TAPS];
    int form;        /* 0 unset, STRATA_DR_FORM_CHAIN, STRATA_DR_FORM_TREE */
    int max_nodes;   /* 0 unset, else 1..STRATA_DR_MAX_TREE */
} strata_dr_cfg;

/* Parse a comma list (optionally wrapped in [...]) of non-negative integers. Returns count, or -1 on error. */
static inline int strata_dr_parse_taps(const char* s, int* out, int cap) {
    const char* p = s;
    int n = 0;
    if (s == NULL || *s == '\0') return 0;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == '[') ++p;
    for (;;) {
        long v = 0;
        int digits = 0;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == ']' && n > 0) { ++p; break; }
        while (*p >= '0' && *p <= '9') {
            if (v > 1000000L) return -1;
            v = v * 10L + (long) (*p - '0');
            ++p;
            ++digits;
        }
        if (digits == 0 || n >= cap) return -1;
        out[n++] = (int) v;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == ',') { ++p; continue; }
        if (*p == ']') { ++p; break; }
        if (*p == '\0') break;
        return -1;
    }
    while (*p == ' ' || *p == '\t') ++p;
    return (*p == '\0') ? n : -1;
}

/* Parse an integer in [lo, hi]. 0: ok; -1: fault. */
static inline int strata_dr_parse_int(const char* s, int lo, int hi, int* out) {
    long v = 0;
    int digits = 0;
    if (s == NULL || *s == '\0') return -1;
    for (; *s != '\0'; ++s) {
        if (*s < '0' || *s > '9') return -1;
        if (v > 1000000L) return -1;
        v = v * 10L + (long) (*s - '0');
        ++digits;
    }
    if (digits == 0 || v < (long) lo || v > (long) hi) return -1;
    *out = (int) v;
    return 0;
}

/* Load and validate the 5 core drafter switches. 0: off or ok; -1: fault (message written to log). */
static inline int strata_dr_cfg_load(strata_dr_cfg* cfg, FILE* log) {
    const char* dr = strata_dr_env_drafter();
    const char* fi = strata_dr_env_file();
    const char* tp = strata_dr_env_taps();
    const char* fm = strata_dr_env_form();
    const char* nd = strata_dr_env_nodes();
    const char* a;
    memset(cfg, 0, sizeof(*cfg));
    if (dr == NULL) return 0;
    cfg->active = 1;
    cfg->file = fi;

    a = dr;
    for (;;) {
        const char* b = a;
        size_t len;
        char tok[32];
        while (*b != '\0' && *b != ',') ++b;
        len = (size_t) (b - a);
        if (len == 0 || len >= sizeof(tok) || cfg->n_kinds >= STRATA_DR_MAX_KINDS) {
            if (log != NULL) fprintf(log, "[one-drafter] FAULT: bad STRATA_ONE_DRAFTER list \"%s\"\n", dr);
            return -1;
        }
        memcpy(tok, a, len);
        tok[len] = '\0';
        if (strata_dr_kind_find(tok) == NULL) {
            if (log != NULL) fprintf(log, "[one-drafter] FAULT: unknown drafter kind \"%s\" in STRATA_ONE_DRAFTER\n", tok);
            return -1;
        }
        memcpy(cfg->kinds[cfg->n_kinds], tok, len + 1);
        ++cfg->n_kinds;
        if (*b == '\0') break;
        a = b + 1;
    }

    if (tp != NULL) {
        const int nt = strata_dr_parse_taps(tp, cfg->tap_ids, STRATA_DR_MAX_TAPS);
        if (nt <= 0) {
            if (log != NULL) fprintf(log, "[one-drafter] FAULT: bad STRATA_ONE_DRAFTER_TAPS \"%s\"\n", tp);
            return -1;
        }
        cfg->n_taps = nt;
    }

    if (fm != NULL) {
        if (strcmp(fm, "tree") == 0) cfg->form = STRATA_DR_FORM_TREE;
        else if (strcmp(fm, "chain") == 0) cfg->form = STRATA_DR_FORM_CHAIN;
        else {
            if (log != NULL) fprintf(log, "[one-drafter] FAULT: STRATA_ONE_DRAFT_FORM=\"%s\" is not tree or chain\n", fm);
            return -1;
        }
    }

    if (nd != NULL) {
        int mn = 0;
        if (strata_dr_parse_int(nd, 1, STRATA_DR_MAX_TREE, &mn) != 0) {
            if (log != NULL) fprintf(log, "[one-drafter] FAULT: STRATA_ONE_DRAFT_NODES=\"%s\" is not in 1..%d\n", nd, STRATA_DR_MAX_TREE);
            return -1;
        }
        cfg->max_nodes = mn;
    }
    return 0;
}

/* Rule 4 (DRAFTERS-DESIGN.md 2.6): map a core switch to a lever switch; if the lever switch is already set to a
 * different value, record one FAULT line and return -1 (exit 2). */
static inline int strata_dr_map_env(const char* core_sw, const char* lever_sw, const char* want_val, FILE* log) {
    const char* cur = strata_one_env(lever_sw);
    if (cur != NULL) {
        if (strcmp(cur, want_val) != 0) {
            if (log != NULL)
                fprintf(log, "[one-drafter] FAULT: %s conflicts with %s (lever=%s, core=%s)\n",
                        core_sw, lever_sw, cur, want_val);
            return -1;
        }
        return 0;
    }
    strata_one_setenv(lever_sw, want_val);
    return 0;
}

/* ---- pure tree invariant, merge, cut, and target-fit rules ---- */
static inline int strata_dr_tree_valid(const strata_dr_tree* t) {
    int i;
    if (t == NULL || t->n < 1 || t->n > t->cap) return 0;
    if (t->tok == NULL || t->parent == NULL || t->depth == NULL || t->score == NULL || t->src == NULL) return 0;
    if (t->parent[0] != -1 || t->depth[0] != 0) return 0;
    for (i = 1; i < t->n; ++i) {
        const int p = (int) t->parent[i];
        if (p < 0 || p >= i) return 0;
        if ((int) t->depth[i] != (int) t->depth[p] + 1) return 0;
    }
    return 1;
}

/* Merge tree `add` under node 0 of `dst`, reusing matching token branches (DRAFTERS-DESIGN.md section 2.2 step 2).
 * Returns the number of newly added nodes, or -1 if an input tree is invalid. */
static inline int strata_dr_merge(strata_dr_tree* dst, const strata_dr_tree* add, uint8_t src_id, int max_nodes, int max_depth) {
    int map[STRATA_DR_MAX_TREE];
    int i, j, lim, added = 0;
    if (!strata_dr_tree_valid(dst) || !strata_dr_tree_valid(add)) return -1;
    if (add->n > STRATA_DR_MAX_TREE) return -1;
    lim = max_nodes;
    if (lim <= 0 || lim > dst->cap) lim = dst->cap;
    map[0] = 0;
    for (i = 1; i < add->n; ++i) {
        const int p_add = (int) add->parent[i];
        const int p_dst = map[p_add];
        int found = -1;
        map[i] = -1;
        if (p_dst < 0) continue;
        for (j = p_dst + 1; j < dst->n; ++j) {
            if ((int) dst->parent[j] == p_dst && dst->tok[j] == add->tok[i]) { found = j; break; }
        }
        if (found >= 0) {
            map[i] = found;
            continue;
        }
        if (dst->n >= lim) continue;
        if (max_depth > 0 && (int) dst->depth[p_dst] + 1 > max_depth) continue;
        j = dst->n++;
        dst->tok[j] = add->tok[i];
        dst->parent[j] = (int16_t) p_dst;
        dst->depth[j] = (uint8_t) (dst->depth[p_dst] + 1);
        dst->score[j] = add->score[i];
        dst->src[j] = src_id;
        map[i] = j;
        ++added;
    }
    return added;
}

/* Cut tree `t` to budget `b`:
 * - Enforces max_depth (keeping only prefix-closed nodes with depth <= max_depth) and max_nodes.
 * - If b->chain_only: keeps only the best root-to-leaf path by sum of node scores (ties: first node).
 * - Else if b->node_us > 0.0: cuts M in 2..t->n by maximizing rate(M) = (1 + sum score[1..M-1]) / (draft_us + fixed_us + node_us * M).
 *   (Exact cost rule of DRAFTERS-DESIGN.md section 2.2 step 3 and ink_df2_tree.h:91-98.)
 * Returns the resulting node count, or -1 if invalid. */
static inline int strata_dr_cut(strata_dr_tree* t, const strata_dr_budget* b) {
    int lim, i;
    if (!strata_dr_tree_valid(t) || b == NULL) return -1;
    if (t->n > STRATA_DR_MAX_TREE) return -1;
    lim = b->max_nodes;
    if (lim <= 0 || lim > t->cap) lim = t->cap;

    /* Depth filter (preserves topological order because depth[parent] < depth[child]). */
    if (b->max_depth > 0) {
        int map[STRATA_DR_MAX_TREE];
        int nn = 1;
        map[0] = 0;
        for (i = 1; i < t->n; ++i) {
            const int p = map[t->parent[i]];
            if (p >= 0 && (int) t->depth[i] <= b->max_depth) {
                const int k = nn++;
                map[i] = k;
                if (k != i) {
                    t->tok[k] = t->tok[i];
                    t->parent[k] = (int16_t) p;
                    t->depth[k] = t->depth[i];
                    t->score[k] = t->score[i];
                    t->src[k] = t->src[i];
                } else {
                    t->parent[k] = (int16_t) p;
                }
            } else {
                map[i] = -1;
            }
        }
        t->n = nn;
    }

    if (b->chain_only) {
        double path_sum[STRATA_DR_MAX_TREE];
        int best = 0;
        int chain_idx[STRATA_DR_MAX_TREE];
        int clen = 0, cur;
        int32_t tmp_tok[STRATA_DR_MAX_TREE];
        float tmp_sc[STRATA_DR_MAX_TREE];
        uint8_t tmp_src[STRATA_DR_MAX_TREE];
        path_sum[0] = 1.0;
        for (i = 1; i < t->n; ++i) {
            path_sum[i] = path_sum[t->parent[i]] + (double) t->score[i];
            if (path_sum[i] > path_sum[best]) best = i;
        }
        cur = best;
        while (cur >= 0) {
            chain_idx[clen++] = cur;
            cur = (int) t->parent[cur];
        }
        for (i = 0; i < clen; ++i) {
            const int src_i = chain_idx[clen - 1 - i];
            tmp_tok[i] = t->tok[src_i];
            tmp_sc[i] = t->score[src_i];
            tmp_src[i] = t->src[src_i];
        }
        if (clen > lim) clen = lim;
        t->n = clen;
        for (i = 0; i < clen; ++i) {
            t->tok[i] = tmp_tok[i];
            t->parent[i] = (int16_t) (i - 1);
            t->depth[i] = (uint8_t) i;
            t->score[i] = tmp_sc[i];
            t->src[i] = tmp_src[i];
        }
        return t->n;
    }

    if (t->n > lim) t->n = lim;

    if (b->node_us > 0.0 && t->n >= 2) {
        double best_rate = -1.0, acc = 1.0;
        int bm = 2, m;
        for (m = 2; m <= t->n; ++m) {
            const double denom = b->draft_us + b->fixed_us + b->node_us * (double) m;
            double rate;
            acc += (double) t->score[m - 1];
            if (denom <= 0.0) continue;
            rate = acc / denom;
            if (rate > best_rate) { best_rate = rate; bm = m; }
        }
        if (best_rate >= 0.0) t->n = bm;
    }
    return t->n;
}

/* Check drafter needs against target model facts (DRAFTERS-DESIGN.md section 2.3 rule 2). 0: fits; -1: mismatch (why set). */
static inline int strata_dr_fit_target(const strata_dr_needs* needs, const strata_dr_target* t, char* why, size_t nwhy) {
    int i;
    if (needs == NULL || t == NULL) {
        if (why != NULL && nwhy > 0) snprintf(why, nwhy, "null needs or target");
        return -1;
    }
    if (needs->vocab_size > 0 && t->vocab_size > 0 && needs->vocab_size != t->vocab_size) {
        if (why != NULL && nwhy > 0)
            snprintf(why, nwhy, "vocab mismatch: drafter %d != target %d", needs->vocab_size, t->vocab_size);
        return -1;
    }
    if (needs->hidden_size > 0 && t->hidden_size > 0 && needs->hidden_size != t->hidden_size) {
        if (why != NULL && nwhy > 0)
            snprintf(why, nwhy, "hidden size mismatch: drafter %d != target %d", needs->hidden_size, t->hidden_size);
        return -1;
    }
    if (needs->n_taps > 0) {
        if (t->n_taps != needs->n_taps) {
            if (why != NULL && nwhy > 0)
                snprintf(why, nwhy, "tap count mismatch: drafter %d != target %d", needs->n_taps, t->n_taps);
            return -1;
        }
        for (i = 0; i < needs->n_taps; ++i) {
            if (needs->tap_ids[i] >= 0 && t->tap_ids[i] != needs->tap_ids[i]) {
                if (why != NULL && nwhy > 0)
                    snprintf(why, nwhy, "tap[%d] mismatch: drafter %d != target %d", i, needs->tap_ids[i], t->tap_ids[i]);
                return -1;
            }
        }
    }
    return 0;
}

/* ---- [one-drafter] structured JSON records ---- */
static inline void strata_dr_rec_open(FILE* log, const char* engine, const char* kind, const char* file,
                                      const strata_dr_needs* needs, const char* form, int max_nodes, int verify_exact) {
    if (log == NULL) return;
    fprintf(log, "[one-drafter] {\"v\":1,\"tp\":\"OPEN\",\"engine\":\"");
    strata_one_json(log, engine != NULL ? engine : "-");
    fprintf(log, "\",\"kind\":\"");
    strata_one_json(log, kind != NULL ? kind : "-");
    fprintf(log, "\",\"file\":\"");
    strata_one_json(log, file != NULL ? file : "");
    fprintf(log, "\",\"n_taps\":%d,\"kv_kind\":%d,\"card_bytes\":%llu,\"form\":\"",
            needs != NULL ? needs->n_taps : 0, needs != NULL ? needs->kv_kind : 0,
            (unsigned long long) (needs != NULL ? needs->card_fixed_bytes : 0ULL));
    strata_one_json(log, form != NULL ? form : "tree");
    fprintf(log, "\",\"max_nodes\":%d,\"verify_exact\":%d}\n", max_nodes, verify_exact ? 1 : 0);
    fflush(log);
}

static inline void strata_dr_rec_refused(FILE* log, const char* engine, const char* kind, const char* file, const char* why) {
    if (log == NULL) return;
    fprintf(log, "[one-drafter] {\"v\":1,\"tp\":\"REFUSED\",\"engine\":\"");
    strata_one_json(log, engine != NULL ? engine : "-");
    fprintf(log, "\",\"kind\":\"");
    strata_one_json(log, kind != NULL ? kind : "-");
    fprintf(log, "\",\"file\":\"");
    strata_one_json(log, file != NULL ? file : "");
    fprintf(log, "\",\"why\":\"");
    strata_one_json(log, why != NULL ? why : "");
    fprintf(log, "\"}\n");
    fflush(log);
}

static inline void strata_dr_rec_run(FILE* log, const char* engine, const char* kind,
                                     long long steps, long long nodes, long long emit, long long fallback, int verify_exact) {
    if (log == NULL) return;
    fprintf(log, "[one-drafter] {\"v\":1,\"tp\":\"RUN\",\"engine\":\"");
    strata_one_json(log, engine != NULL ? engine : "-");
    fprintf(log, "\",\"kind\":\"");
    strata_one_json(log, kind != NULL ? kind : "-");
    fprintf(log, "\",\"steps\":%lld,\"nodes\":%lld,\"emit\":%lld,\"fallback\":%lld,\"verify_exact\":%d}\n",
            steps, nodes, emit, fallback, verify_exact ? 1 : 0);
    fflush(log);
}


/* ---- B10 (UB-T10): the drafter on/off rule, constants as DATA. Port of upstream 402cd017e (ink_draft_load_rule, ink_draft_plain_step) and
 * f773a83ec (ink_gov.h gov_plain_steps). The upstream constants kDraftTierCutLimit 0.10, kDraftPlainCtxHybrid 2048/3072, kGovPlainBase 40 and
 * kGovMaxDoublings 3 are NOT in this code: with the upstream plain-step constant our adopted DFlash2 drafting at 8K on a hybrid card turns off
 * (SCOPE-B-LEVER-MAP.md line 28). Each value is a pair fact (data of the pair model x PC, given by the profile / the optimizer):
 *   pair.draft_plain_ctx        tokens of context from which a draft step is plain on a hybrid card (absent or 0 = never plain by context)
 *   pair.draft_tier_cut         share of the expert tier that a drafter may take at load (absent or 0 = no tier-cut veto)
 *   pair.draft_residency_veto   1 = veto a drafter that moves full residency to hybrid (absent or 0 = no veto)
 *   pair.draft_pause_base       plain steps after the first failed governor window (absent or 0 = no row: the caller keeps its own pause)
 *   pair.draft_pause_doublings  most doublings of the pause after consecutive failed windows (absent or 0 = fixed pause)
 * Switch STRATA_ONE_DRAFT_RULE: unset = the parent (rule off, nothing changes); "on" = the rule acts with the facts above; "off" = off;
 * another value = FAULT, the caller exits 2. The rule never turns drafting on: it only vetoes a load or turns a step plain. */
typedef struct strata_dr_rule {
    int on;
    long long plain_ctx;
    double tier_cut;
    int veto_hybrid;
    int pause_base;
    int pause_doublings;
    int hybrid;    /* set by the engine: some experts live in host memory */
    int user_on;   /* set by the engine: the user asked for the drafter by name (never vetoed) */
} strata_dr_rule;

/* C++: plain inline, so every translation unit shares ONE state (a static inline function has one copy a unit: the same form as
 * one_core.hpp strata_one_ov). C: static inline. */
#ifdef __cplusplus
inline strata_dr_rule* strata_dr_rule_state(void) {
    static strata_dr_rule s;
    return &s;
}
#else
static inline strata_dr_rule* strata_dr_rule_state(void) {
    static strata_dr_rule s;
    return &s;
}
#endif

/* One fact: absent = 0 (ok). Present and not a number in [0, hi] = fault. */
static inline int strata_dr_rule_fact(const strata_one_facts* f, const char* key, double hi, double* out, FILE* log) {
    double d = 0.0;
    *out = 0.0;
    if (f == NULL || strata_one_get_any(f, key) == NULL) return 0;
    if (!strata_one_fact_dbl(f, key, &d) || !(d >= 0.0 && d <= hi)) {   /* a NaN fails this test */
        if (log != NULL) fprintf(log, "[one-drafter] FAULT: fact %s is \"%s\", not a number in 0..%g\n", key, strata_one_get_any(f, key), hi);
        return -1;
    }
    *out = d;
    return 0;
}

/* Read the switch and the facts into the rule state. 0: ok (off or on); -1: fault (one line in log; the caller exits 2).
 * The facts are copied: the caller may free them after the call. */
static inline int strata_dr_rule_apply(const strata_one_facts* f, FILE* log) {
    strata_dr_rule* r = strata_dr_rule_state();
    const char* sw = strata_one_env("STRATA_ONE_DRAFT_RULE");
    double ctx = 0.0, cut = 0.0, veto = 0.0, base = 0.0, dbl = 0.0;
    memset(r, 0, sizeof(*r));
    if (sw == NULL || strcmp(sw, "off") == 0) return 0;
    if (strcmp(sw, "on") != 0) {
        if (log != NULL) fprintf(log, "[one-drafter] FAULT: STRATA_ONE_DRAFT_RULE=\"%s\" is not on or off\n", sw);
        return -1;
    }
    if (strata_dr_rule_fact(f, "pair.draft_plain_ctx", 1e9, &ctx, log) != 0 ||
        strata_dr_rule_fact(f, "pair.draft_tier_cut", 1.0, &cut, log) != 0 ||
        strata_dr_rule_fact(f, "pair.draft_residency_veto", 1.0, &veto, log) != 0 ||
        strata_dr_rule_fact(f, "pair.draft_pause_base", 100000.0, &base, log) != 0 ||
        strata_dr_rule_fact(f, "pair.draft_pause_doublings", 10.0, &dbl, log) != 0) {
        memset(r, 0, sizeof(*r));
        return -1;
    }
    if (veto != 0.0 && veto != 1.0) {   /* SW2 (B10 minor 1): a veto is 0 or 1; 0.5 is no silent 0 */
        if (log != NULL) fprintf(log, "[one-drafter] FAULT: fact pair.draft_residency_veto is \"%s\", not 0 or 1\n", strata_one_get_any(f, "pair.draft_residency_veto"));
        memset(r, 0, sizeof(*r));
        return -1;
    }
    r->on = 1;
    r->plain_ctx = (long long) ctx;
    r->tier_cut = cut;
    r->veto_hybrid = veto >= 1.0 ? 1 : 0;
    r->pause_base = (int) base;
    r->pause_doublings = (int) dbl;
    if (log != NULL) {
        fprintf(log, "[one-drafter] {\"v\":1,\"tp\":\"RULE\",\"plain_ctx\":%lld,\"tier_cut\":%g,\"veto_hybrid\":%d,\"pause_base\":%d,\"pause_doublings\":%d}\n",
                r->plain_ctx, r->tier_cut, r->veto_hybrid, r->pause_base, r->pause_doublings);
        fflush(log);
    }
    return 0;
}

/* The engine tells the rule what the card state is (after the load plan). Unset rule: no effect. */
static inline void strata_dr_rule_set_card(int hybrid, int user_on) {
    strata_dr_rule* r = strata_dr_rule_state();
    r->hybrid = hybrid ? 1 : 0;
    r->user_on = user_on ? 1 : 0;
}

typedef struct strata_dr_load_in {
    int full_without;        /* all experts fit in VRAM without the drafter */
    int full_with;           /* all experts still fit with the drafter's weights, rings and scratch */
    double tier_budget_mib;  /* VRAM left for experts without the drafter (hybrid cards: the tier's size) */
    double drafter_mib;      /* what the drafter takes (weights + rings + scratch) */
    int user_on;             /* the user asked for it by name: never vetoed */
    int user_off;            /* --draft off */
} strata_dr_load_in;

typedef struct strata_dr_load_out {
    int load;
    int residency_veto;
    int to_hybrid;
    double tier_cut;         /* share of the tier the drafter takes (hybrid cards) */
} strata_dr_load_out;

/* Principle 1 (load time). Rule off (unset): load = 1 for every input except user_off (the parent: no veto). */
static inline strata_dr_load_out strata_dr_rule_load(const strata_dr_rule* r, const strata_dr_load_in* in) {
    strata_dr_load_out o;
    memset(&o, 0, sizeof(o));
    o.load = 1;
    if (in->user_off) { o.load = 0; return o; }
    if (r == NULL || !r->on) return o;
    o.to_hybrid = (in->full_without && !in->full_with) ? 1 : 0;
    o.tier_cut = (!in->full_without && in->tier_budget_mib > 0.0) ? in->drafter_mib / in->tier_budget_mib : 0.0;
    if (in->user_on) return o;
    if ((r->veto_hybrid && o.to_hybrid) || (r->tier_cut > 0.0 && o.tier_cut >= r->tier_cut)) { o.load = 0; o.residency_veto = 1; }
    return o;
}

/* The one veto line (same sentence start on every backend). */
static inline void strata_dr_veto_line(char* out, size_t cap, const char* prefix, const char* drafter, double experts_need_gib,
                                       double fit_with_gib, double drafter_mib, double fit_without_gib) {
    snprintf(out, cap,
             "%s %s not loaded: it would move part of the model off the card (the experts need %.1f GiB, %.1f GiB fit with the drafter's %.0f MiB, %.1f GiB without it): "
             "decode and prompt reading get slower than the drafter's gain. `--draft on` loads it anyway.",
             prefix, drafter, experts_need_gib, fit_with_gib, drafter_mib, fit_without_gib);
}

/* Principle 2 (per step). 1 = this step is a plain step. Rule off, a non-hybrid card, the user's name, or no plain_ctx fact: 0 (the parent). */
static inline int strata_dr_rule_plain_step(const strata_dr_rule* r, int hybrid, long long ctx_pos, int user_on) {
    if (r == NULL || !r->on || user_on || !hybrid || r->plain_ctx <= 0) return 0;
    return ctx_pos >= r->plain_ctx ? 1 : 0;
}

/* The gate that a port calls at the start of propose(): the state set by strata_dr_rule_apply and strata_dr_rule_set_card. */
static inline int strata_dr_rule_plain(long long ctx_pos) {
    const strata_dr_rule* r = strata_dr_rule_state();
    return strata_dr_rule_plain_step(r, r->hybrid, ctx_pos, r->user_on);
}

/* FX1: strata_dr_rule_pause is not in this tree (0 callers: the window governor f773a83ec is not here). Backlog row "UB-T10 pause: port the
 * window governor". The branch one/x5-b10 keeps the function. The facts pair.draft_pause_* stay read and checked by strata_dr_rule_apply. */

/* ---- U-B3b-5 (DESIGN-QWEN4.md:404-438): the live depth. strata_dr_resolve_nodes_live: max_nodes = 1 + d is evaluated again at each change of (N, C), not once at start.
 * The include is here (not at the top) so that the lines above keep their numbers (the settings register cites them). Host code, C11 and C++17.
 * Precedence (each step wins over the next):
 *   (1) the user: the OS environment STRATA_ONE_DRAFT_NODES (strata_one_env_os: a row that an earlier profile resolve put into the overlay is NOT a user value), 1..STRATA_DR_MAX_TREE;
 *   (2) a profile row: the facts r.parallel = S_active and r.ctx = C_max are set in `facts`, then strata_op_resolve runs on a LOCAL table (the global table and the overlay are not touched)
 *       and a row SET|STRATA_ONE_DRAFT_NODES|<1+d>|...,r.parallel<=<N_hi>,r.ctx<=<C_hi> that holds gives the value;
 *   (3) the fact pair.draft.depth_table = "<N_hi>:<C_hi>:<d>,..." (written by B4 CS2): the first entry with S_active <= N_hi and C_max <= C_hi gives d.
 * The result is clamped to the card room: d = min(d_row, d_fit) (d_fit from B0-59), nodes = 1 + d. A drafter that is not on (STRATA_ONE_DRAFTER unset): nodes = 1, return 0.
 * Return 0: *out_nodes is set. Return 1: no value from any source and the strict lane is off (the caller keeps the engine limit, the parent path). Return -1: a fault (one
 * "[one-fault] one-drafter: ..." line, the caller exits 2): a bad user value or table, a profile that does not resolve, or, with STRATA_ONE_STRICT=1, no row for (S_active, C_max). */
#include "one_params.hpp"

/* One table entry list. 1: an entry holds (*out_d is set). 0: no entry holds. -1: the text is not a list of N:C:d entries (N >= 1, C >= 0, 0 <= d, 1 + d <= STRATA_DR_MAX_TREE). */
static inline int strata_dr_depth_table_pick(const char* tbl, int S_active, int64_t C_max, int* out_d) {
    const char* p = tbl;
    int found = 0;
    if (tbl == NULL) return 0;
    while (*p == ' ') ++p;
    if (*p == '\0') return -1;
    for (;;) {
        long long v[3] = { 0, 0, 0 };
        int k;
        for (k = 0; k < 3; ++k) {
            int digits = 0;
            while (*p == ' ') ++p;
            while (*p >= '0' && *p <= '9') {
                if (v[k] > 100000000000LL) return -1;
                v[k] = v[k] * 10LL + (long long) (*p - '0');
                ++p;
                ++digits;
            }
            if (digits == 0) return -1;
            while (*p == ' ') ++p;
            if (k < 2) {
                if (*p != ':') return -1;
                ++p;
            }
        }
        if (v[0] < 1 || v[2] < 0 || 1 + v[2] > STRATA_DR_MAX_TREE) return -1;
        if (!found && (long long) S_active <= v[0] && (long long) C_max <= v[1]) { *out_d = (int) v[2]; found = 1; }
        if (*p == ',') { ++p; continue; }
        if (*p == '\0') break;
        return -1;
    }
    return found;
}

static inline void strata_dr_nodes_rec(FILE* log, const char* src, int S_active, int64_t C_max, int row_nodes, int d_fit, int nodes) {
    if (log == NULL) return;
    fprintf(log, "[one-drafter] {\"v\":1,\"tp\":\"NODES\",\"src\":\"%s\",\"parallel\":%d,\"ctx\":%lld,\"row_nodes\":%d,\"d_fit\":%d,\"nodes\":%d,\"clamped\":%d}\n",
            src, S_active, (long long) C_max, row_nodes, d_fit, nodes, nodes < row_nodes ? 1 : 0);
    fflush(log);
}

static inline int strata_dr_resolve_nodes_live(strata_oc_facts* facts, const char* profile_path, int S_active, int64_t C_max, int d_fit, int* out_nodes, FILE* log) {
    const char* u;
    const char* st;
    int strict, row_nodes = 0, d;
    const char* src = NULL;
    if (out_nodes == NULL || facts == NULL) return -1;
    if (!strata_dr_on()) { *out_nodes = 1; return 0; }
    if (S_active < 1 || C_max < 0) {
        if (log != NULL) fprintf(log, "[one-fault] one-drafter: bad (r.parallel=%d, r.ctx=%lld) for STRATA_ONE_DRAFT_NODES: stop (exit 2)\n", S_active, (long long) C_max);
        return -1;
    }
    if (d_fit < 0) d_fit = 0;
    st = strata_one_env("STRATA_ONE_STRICT");
    strict = (st != NULL && strcmp(st, "1") == 0);
    u = strata_one_env_os("STRATA_ONE_DRAFT_NODES");
    if (u != NULL) {
        if (strata_dr_parse_int(u, 1, STRATA_DR_MAX_TREE, &row_nodes) != 0) {
            if (log != NULL) fprintf(log, "[one-fault] one-drafter: STRATA_ONE_DRAFT_NODES=\"%s\" is not in 1..%d: stop (exit 2)\n", u, STRATA_DR_MAX_TREE);
            return -1;
        }
        src = "user";
    }
    if (src == NULL) {
        strata_oc_set_ll(facts, "r.parallel", (long long) S_active);
        strata_oc_set_ll(facts, "r.ctx", (long long) C_max);
        if (profile_path != NULL && *profile_path != '\0') {
            strata_op_table tbl;
            int rc;
            memset(&tbl, 0, sizeof(tbl));
            rc = strata_op_resolve(profile_path, NULL, NULL, NULL, NULL, facts, &tbl, NULL);   /* quiet; the next call prints the reason */
            if (rc != 0) {
                strata_op_table_free(&tbl);
                memset(&tbl, 0, sizeof(tbl));
                (void) strata_op_resolve(profile_path, NULL, NULL, NULL, NULL, facts, &tbl, log);
                strata_op_table_free(&tbl);
                if (log != NULL) fprintf(log, "[one-fault] one-drafter: the profile %s does not resolve for (r.parallel=%d, r.ctx=%lld): stop (exit 2)\n", profile_path, S_active, (long long) C_max);
                return -1;
            }
            if (strata_op_table_has(&tbl, "STRATA_ONE_DRAFT_NODES")) {
                const char* v = strata_op_table_get(&tbl, "STRATA_ONE_DRAFT_NODES");
                if (v == NULL || strata_dr_parse_int(v, 1, STRATA_DR_MAX_TREE, &row_nodes) != 0) {
                    if (log != NULL) fprintf(log, "[one-fault] one-drafter: the profile row STRATA_ONE_DRAFT_NODES=\"%s\" is not in 1..%d: stop (exit 2)\n", v != NULL ? v : "", STRATA_DR_MAX_TREE);
                    strata_op_table_free(&tbl);
                    return -1;
                }
                src = "profile";
            }
            strata_op_table_free(&tbl);
        }
    }
    if (src == NULL) {
        const char* tb = strata_oc_get(facts, "pair.draft.depth_table");
        if (tb != NULL) {
            int dd = 0;
            const int pr = strata_dr_depth_table_pick(tb, S_active, C_max, &dd);
            if (pr < 0) {
                if (log != NULL) fprintf(log, "[one-fault] one-drafter: pair.draft.depth_table \"%s\" is not a list of N_hi:C_hi:d entries: stop (exit 2)\n", tb);
                return -1;
            }
            if (pr == 1) { row_nodes = 1 + dd; src = "table"; }
        }
    }
    if (src == NULL) {
        if (strict) {
            if (log != NULL)
                fprintf(log, "[one-fault] one-drafter: missing or invalid STRATA_ONE_DRAFT_NODES row for (r.parallel=%d, r.ctx=%lld): stop (exit 2)\n", S_active, (long long) C_max);
            return -1;
        }
        return 1;
    }
    d = row_nodes - 1;
    if (d > d_fit) d = d_fit;
    *out_nodes = 1 + d;
    strata_dr_nodes_rec(log, src, S_active, C_max, row_nodes, d_fit, *out_nodes);
    return 0;
}

#endif /* STRATA_ONE_DRAFTER_HPP */
