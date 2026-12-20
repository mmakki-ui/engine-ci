// core/one_async.hpp - GAP-ASYNC (consolidation gap lever ASYNC, FABLE-LEVER-GAPS L6 / G-I3, 29 Nov 2026). ASD-STE100.
// One core implementation (host code, C++, no model constant). FORM "TAIL-G1" (PEARL post-verify, arXiv 2408.11850, with a rollback):
//   The drafter state of block s+1 needs the context rows of the accepted path and the bonus token. They exist only at the END of the
//   verify of block s (Inkling2: ink_df2.cuh ingest hi = p0 + M; draft_tree refuses hi != apos). So the literal form (a draft at the
//   verify start) has no inputs. This form works inside those facts:
//   1. BEFORE the verify the host GUESSES the result of the verify from the tree: the accepted path = the nodes of the tree on the
//      top-1 chain of the drafter; the bonus token = the next chain token (strata_as_pick).
//   2. When the context rows of ALL tree nodes exist on the card (after the verify body, before the verify head), the engine starts
//      on a SIDE STREAM: the context update (ingest) of the guessed path and the first `layers` layers of the next draft at the
//      guessed anchor. They run during the verify head and the host walk.
//   3. AFTER the walk the host compares the guess with the real result (strata_as_settle):
//      FULL  path and bonus equal: the ingest and the draft layers are kept. Their inputs are THE SAME as the inputs of the
//            sequential draft, so the next tree is the same tree.
//      PATH  the path is equal, the bonus is not: the ingest is kept (the rows depend on the path only); the draft runs again.
//      MISS  the path is not equal: ROLLBACK. The engine restores the drafter state and runs the parent ingest and the parent draft.
//   In each case the drafter state before the next verify is the parent state. The trees are the parent trees. The output is equal.
// Switches (data; the profile overlay of strata_one_env can carry them):
//   STRATA_ONE_ASYNC=1            on. Unset or 0 = the parent: strata_as_cfg_read gives on = 0 and the engine makes no stream, no call.
//   STRATA_ONE_ASYNC_LAYERS=<n>   draft layers on the side stream, 0..max (default 2). 0 = the ingest only. It bounds the cost of a miss.
//   STRATA_ONE_ASYNC_TAU=<n>      permille 0..1000 (default 500): the lowest guess score that starts the side work.
// A bad value = one [one-async] FAULT line and the parent (on = 0).
// Callers: Inkling2 cuda/ink_cuda_backend.cu (the single-session step) + cuda/ink_df2.cuh (the split of draft_tree).
// DeepSeek: N/A today (its drafter is the lookup chain one_lookup.hpp: host only, no context rows, no card draft to move).
#ifndef STRATA_ONE_ASYNC_HPP
#define STRATA_ONE_ASYNC_HPP

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "../core/one_core.hpp"   /* strata_one_env: the environment, then the profile overlay */
#include "../core/one_place.hpp"

#define STRATA_AS_NONE 0   /* no side work for this step */
#define STRATA_AS_MISS 1
#define STRATA_AS_PATH 2
#define STRATA_AS_FULL 3

typedef struct strata_as_cfg {
    int on;       /* 1 = the lever is on */
    int layers;   /* draft layers on the side stream */
    int tau_pm;   /* the gate, permille */
} strata_as_cfg;

typedef struct strata_as_guess {
    int valid;                      /* 1 = a guess that passed the gate */
    int n_path;                     /* nodes of the guessed accepted path (the root is node 0) */
    std::vector<int> path;          /* tree node of each path step */
    long long pos_next;             /* the anchor position of the next block = apos + n_path */
    int has_bonus;                  /* 1 = bonus_tok is a guess of the next anchor token */
    int bonus_tok;
    double score;                   /* the lowest chain probability that the guess uses */
} strata_as_guess;

typedef struct strata_as_ledger {
    strata_as_guess g;
    int pending;                    /* 1 = side work is in flight for g */
    int draft_started;              /* 1 = the side work has draft layers (g.has_bonus and layers > 0) */
    int kept;                       /* STRATA_AS_FULL = the draft layers of g wait for the next draft call */
    long long kept_pos;
    int kept_tok;
    long long n_steps, n_gate, n_launch, n_full, n_path, n_miss, n_claim, n_stale;
} strata_as_ledger;

/* digits only, lo..hi. 0 = ok. */
static inline int strata_as_int(const char* v, long lo, long hi, long* out) {
    char* end = NULL;
    long x;
    size_t i, n = strlen(v);
    if (n == 0 || n > 9) return -1;
    for (i = 0; i < n; ++i) if (v[i] < '0' || v[i] > '9') return -1;
    x = strtol(v, &end, 10);
    if (end == NULL || *end != '\0' || x < lo || x > hi) return -1;
    *out = x;
    return 0;
}

/* Parse the 3 switch values. on == NULL, "" or "0" = the parent. 0 = ok; -1 = a bad value (cfg = off). No line. */
static inline int strata_as_parse(const char* on, const char* layers, const char* tau, int max_layers, strata_as_cfg* c) {
    double dl = 0.0, dt = 0.0;
    const int def_layers = (one_row_num("pair.async.layers", &dl) && dl >= 0.0) ? (int)dl : 0;
    const int def_tau = (one_row_num("pair.async.tau_pm", &dt) && dt >= 0.0 && dt <= 1000.0) ? (int)dt : 0;
    long x = 0;
    c->on = 0;
    c->layers = def_layers < max_layers ? def_layers : max_layers;
    c->tau_pm = def_tau;
    if (on == NULL || on[0] == '\0' || strcmp(on, "0") == 0) return 0;
    if (strcmp(on, "1") != 0) return -1;
    if (layers != NULL && layers[0] != '\0') { if (strata_as_int(layers, 0, max_layers, &x) != 0) return -1; c->layers = (int)x; }
    if (tau != NULL && tau[0] != '\0') { if (strata_as_int(tau, 0, 1000, &x) != 0) return -1; c->tau_pm = (int)x; }
    c->on = 1;
    return 0;
}

/* Read the switches one time for a process. Off = no line. On = one STATE line. Bad = one FAULT line and off. */
static inline strata_as_cfg strata_as_cfg_read(int max_layers) {
    strata_as_cfg c;
    const char* on = strata_one_env("STRATA_ONE_ASYNC");
    if (strata_as_parse(on, strata_one_env("STRATA_ONE_ASYNC_LAYERS"), strata_one_env("STRATA_ONE_ASYNC_TAU"), max_layers, &c) != 0) {
        fprintf(stderr, "[one-async] FAULT bad switch value (STRATA_ONE_ASYNC=1, _LAYERS 0..%d, _TAU 0..1000); the lever stays off\n", max_layers);
        c.on = 0;
    } else if (c.on) fprintf(stderr, "[one-async] STATE on form=tail-g1 layers=%d tau_pm=%d\n", c.layers, c.tau_pm);
    return c;
}

/* The guess. tok / parent: the tree (node 0 = the root = the anchor). chain_tok[d-1], chain_prob[d-1]: the top-1 token of the drafter
 * and its probability at depth d (1..n_chain). emit_cap: the most path nodes a step can take. The path follows the chain with the
 * child rule of the walk (the first child j > node with parent == node and the chain token). The bonus guess is the chain token
 * below the last path node. No chain token there = a path-only guess. Returns 1 when the guess passes the gate, else 0. */
static inline int strata_as_pick(const int* tok, const int* parent, int m, const int* chain_tok, const float* chain_prob, int n_chain,
                                 long long apos, int emit_cap, int tau_pm, strata_as_guess* g) {
    int cur = 0, j, d;
    double mp = 0.0;
    const int max_path = (one_row_num("pair.async.max_path", &mp) && mp >= 1.0) ? (int)mp : emit_cap;
    g->valid = 0;
    g->n_path = 0;
    g->path.clear();
    g->pos_next = 0;
    g->has_bonus = 0;
    g->bonus_tok = -1;
    g->score = 0.0;
    if (m <= 0 || emit_cap <= 0 || chain_tok == NULL || chain_prob == NULL) return 0;
    g->score = 1.0;
    g->path.push_back(0);
    g->n_path = 1;
    for (d = 1; d <= n_chain && g->n_path < emit_cap && g->n_path < max_path; ++d) {
        int next = -1;
        for (j = cur + 1; j < m; ++j) if (parent[j] == cur && tok[j] == chain_tok[d - 1]) { next = j; break; }
        if (next < 0) break;
        if ((double)chain_prob[d - 1] < g->score) g->score = (double)chain_prob[d - 1];
        cur = next;
        g->path.push_back(cur);
        ++g->n_path;
    }
    if (g->n_path - 1 < n_chain) {   /* the chain has a token below the last path node */
        g->has_bonus = 1;
        g->bonus_tok = chain_tok[g->n_path - 1];
        if ((double)chain_prob[g->n_path - 1] < g->score) g->score = (double)chain_prob[g->n_path - 1];
    }
    g->pos_next = apos + g->n_path;
    g->valid = (g->score * 1000.0 >= (double)tau_pm) ? 1 : 0;
    return g->valid;
}

/* A step with a draft starts. gate_pass = the result of strata_as_pick and of the engine conditions. */
static inline void strata_as_step(strata_as_ledger* l, int gate_pass) {
    ++l->n_steps;
    if (!gate_pass) ++l->n_gate;
}

/* The side work of guess g starts. draft_layers > 0 and g->has_bonus = draft layers run too. */
static inline void strata_as_launch(strata_as_ledger* l, const strata_as_guess* g, int draft_layers) {
    l->g = *g;
    l->pending = 1;
    l->kept = STRATA_AS_NONE;
    l->draft_started = (g->has_bonus && draft_layers > 0) ? 1 : 0;
    ++l->n_launch;
}

/* The verify result is on the host. Returns NONE (no side work), MISS (roll back: restore the drafter state, run the parent ingest),
 * PATH (keep the ingest, skip the parent ingest) or FULL (PATH + the draft layers wait for strata_as_claim). */
static inline int strata_as_settle(strata_as_ledger* l, const int* path, int n_emit, int bonus_tok) {
    int i, r;
    if (!l->pending) return STRATA_AS_NONE;
    l->pending = 0;
    r = (n_emit == l->g.n_path) ? STRATA_AS_PATH : STRATA_AS_MISS;
    for (i = 0; r == STRATA_AS_PATH && i < n_emit; ++i) if (path[i] != l->g.path[i]) r = STRATA_AS_MISS;
    if (r == STRATA_AS_PATH && l->draft_started && l->g.bonus_tok == bonus_tok) r = STRATA_AS_FULL;
    if (r == STRATA_AS_FULL) { l->kept = STRATA_AS_FULL; l->kept_pos = l->g.pos_next; l->kept_tok = bonus_tok; ++l->n_full; }
    else if (r == STRATA_AS_PATH) ++l->n_path;
    else ++l->n_miss;
    return r;
}

/* The next draft call. 1 = its first layers are done for this anchor (the engine runs the rest only). 0 = run the parent draft.
 * A kept draft for another anchor is dropped (the ring is right in both cases: its rows came from the real path). */
static inline int strata_as_claim(strata_as_ledger* l, long long apos, int anchor_tok) {
    int ok;
    if (l->kept != STRATA_AS_FULL) return 0;
    ok = (l->kept_pos == apos && l->kept_tok == anchor_tok) ? 1 : 0;
    l->kept = STRATA_AS_NONE;
    if (ok) ++l->n_claim; else ++l->n_stale;
    return ok;
}

static inline void strata_as_run_line(const strata_as_ledger* l) {
    fprintf(stderr, "[one-async] RUN steps=%lld gate=%lld launch=%lld full=%lld path=%lld miss=%lld claim=%lld stale=%lld\n",
            l->n_steps, l->n_gate, l->n_launch, l->n_full, l->n_path, l->n_miss, l->n_claim, l->n_stale);
}

#endif /* STRATA_ONE_ASYNC_HPP */
