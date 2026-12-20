/* core/one_drafter_batch.hpp - one/core3b: the thin batched propose of the ONE ENGINE drafter port (29 Nov 2026).
 * The SAME bytes go in each engine tree that uses it. Host code only. It compiles as C11 and as C++17.
 * It holds no engine type, no model constant and no PC constant. core/one_drafter.hpp is not changed by this file.
 * Ruling: FABLE-REVIEW-BATCHED-PROPOSE.md section 6.1 (lane wf29-one).
 *
 * One new verb beside the one-tree propose of strata_drafter: "draft n trees for n drafter slots". The engine keeps its slot map,
 * its parking, its caps, its selection of the trees, the pack of the trees into one verify pass and the verify. This file has
 * no cut, no selection, no merge and no pack.
 *
 * strata_dr_propose_n(d, reqs, n, per_tree, allow_kernel, out, ok, used_kernel, stat):
 *   -1 = bad input (n outside 1..STRATA_DR_MAX_BATCH, a NULL pointer, a negative slot, two requests with one slot); the ok flags
 *        are 0 when ok is not NULL and n is in range.
 *   else the count of ok trees. Every ok flag is set to 0 before any call. With allow_kernel != 0, a batch verb and n <= its
 *   max_batch, the verb runs: a verb result >= 0 is the result (no loop after it); -1 from the verb = no pass, then the loop
 *   runs. Else the loop calls the one-tree propose for each request in order (ok = a tree of 1 node or more).
 */
#ifndef STRATA_ONE_DRAFTER_BATCH_HPP
#define STRATA_ONE_DRAFTER_BATCH_HPP

#include <stdint.h>
#include <stdio.h>

#include "../core/one_drafter.hpp"
#include "../core/one_place.hpp"

static inline int strata_dr_max_batch(void) {
    const double v = one_row("pair.draft.max_batch");
    return v >= 1.0 ? (int) v : 0;
}

typedef struct strata_dr_req {
    int slot;              /* the drafter state of one session; distinct in one call */
    int32_t anchor_tok;
    int64_t anchor_pos;
} strata_dr_req;

/* The optional batch verb beside a strata_drafter. A NULL verb: the core loops propose(). */
typedef struct strata_drafter_batch {
    strata_drafter* base;
    int max_batch;
    /* >= 0: the pass ran, the value is the count of ok trees. -1: no pass for these requests (the core loops propose()). */
    int (*propose_batch)(strata_drafter* base, const strata_dr_req* reqs, int n, const strata_dr_budget* per_tree,
                         strata_dr_tree* out, int* ok);
} strata_drafter_batch;

typedef struct strata_dr_batch_stat {
    long long calls, kernel_calls, loop_calls, trees_ok, trees_used, nodes, emit;
} strata_dr_batch_stat;

static inline int strata_dr_propose_n(strata_drafter_batch* d, const strata_dr_req* reqs, int n, const strata_dr_budget* per_tree,
                                      int allow_kernel, strata_dr_tree* out, int* ok, int* used_kernel, strata_dr_batch_stat* st) {
    const int mb = strata_dr_max_batch();
    int i, j, r, cnt = 0;
    if (used_kernel != NULL) *used_kernel = 0;
    if (ok != NULL && n >= 1 && (mb <= 0 || n <= mb)) {
        for (i = 0; i < n; ++i) ok[i] = 0;
    }
    if (d == NULL || d->base == NULL || reqs == NULL || per_tree == NULL || out == NULL || ok == NULL) return -1;
    if (n < 1 || (mb > 0 && n > mb)) return -1;
    for (i = 0; i < n; ++i) {
        if (reqs[i].slot < 0) return -1;
        for (j = 0; j < i; ++j) {
            if (reqs[j].slot == reqs[i].slot) return -1;
        }
    }
    if (st != NULL) ++st->calls;
    if (allow_kernel != 0 && d->propose_batch != NULL && n <= d->max_batch) {
        r = d->propose_batch(d->base, reqs, n, per_tree, out, ok);
        if (r >= 0) {
            for (i = 0; i < n; ++i) {
                if (ok[i] != 0) {
                    ok[i] = 1;
                    ++cnt;
                }
            }
            if (used_kernel != NULL) *used_kernel = 1;
            if (st != NULL) {
                ++st->kernel_calls;
                st->trees_ok += cnt;
            }
            return cnt;
        }
        for (i = 0; i < n; ++i) ok[i] = 0;
    }
    if (st != NULL) ++st->loop_calls;
    if (d->base->propose == NULL) return 0;
    for (i = 0; i < n; ++i) {
        r = d->base->propose(d->base, reqs[i].slot, reqs[i].anchor_tok, reqs[i].anchor_pos, per_tree, &out[i]);
        if (r >= 1) {
            ok[i] = 1;
            ++cnt;
        }
    }
    if (st != NULL) st->trees_ok += cnt;
    return cnt;
}

/* "[one-drafter] {"v":1,"tp":"BATCH",...}": a new record type; OPEN, RUN and REFUSED keep their keys. */
static inline void strata_dr_rec_batch(FILE* log, const char* engine, const char* kind, const strata_dr_batch_stat* s) {
    if (log == NULL || s == NULL) return;
    fprintf(log, "[one-drafter] {\"v\":1,\"tp\":\"BATCH\",\"engine\":\"%s\",\"kind\":\"%s\",\"calls\":%lld,\"kernel_calls\":%lld,"
                 "\"loop_calls\":%lld,\"trees_ok\":%lld,\"trees_used\":%lld,\"nodes\":%lld,\"emit\":%lld}\n",
            engine != NULL ? engine : "-", kind != NULL ? kind : "-", s->calls, s->kernel_calls, s->loop_calls, s->trees_ok,
            s->trees_used, s->nodes, s->emit);
}

#endif /* STRATA_ONE_DRAFTER_BATCH_HPP */
