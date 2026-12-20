/* core/one_lend.hpp - WP5 (29 Nov 2026). LEND: one core form for the card room that a path does not keep for itself.
 * Plain C and C++ (gcc -x c and g++ -std=c++17 pass). Host arithmetic only: no CUDA type. The device calls (dalloc, cudaMalloc) stay in
 * the engine file; the engine asks this file how much to lend, where the lent buffer lies, and whether a reader may read.
 * Callers: (1) DeepSeek ring lend, ds4_model.cu:4434 (the switch) and :6330-6334, :6353 (the plan), wired by patch_one_WP5.py.
 *          (2) Inkling2 FREEMEM (card buffers that the running path never reads), WIRED by patch_one_WP5.py (v4): ink_trace.h:1256-1272
 *              (freemem_grant/_return/_lent), ink_runner.cuh:3044-3070, ink_cuda_backend.cu:1045, ink_moe_cuda.cuh:7076-7077. grant = a buffer not kept,
 *              reader check = the refusal of a reader of a buffer that was not kept.
 *          (3) DeepSeek lend of the experts' tail (unit LEND, 14 Dec; unit U-DS-LANE-CFG, row DS-053): ds4_model.cu borrow_begin and the lend of the
 *              picture tower (one_lend_tail_fits, one_lend_tail_take, one_lend_slots_kept); the lease of each device is an entry of the core ledger
 *              (one_lend_tail_take grants it, borrow_end gives it back with one_lend_return).
 *          (4) Inkling2 D2PF loan of the T1STAGE buffers (unit LEND): cuda/ink_d2pf.cuh loan_note (the ledger).
 * Off = the parent path: with the switch unset the callers run their old lines (the plan is the same arithmetic as the old lines). */
#ifndef STRATA_ONE_LEND_HPP
#define STRATA_ONE_LEND_HPP
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include "one_state.hpp"   /* U-B3a-2 (B0-09): the STATE group "lend" (one_state.hpp is a header of the same folder) */
#ifdef __cplusplus
extern "C" {
#endif

/* The tallies of the group "lend": the plan calls and the plans that fit, the grants and the bytes now lent, the returns and the refused readers.
 * The first count puts one_lend_state_sync on the sync list of one_state.hpp. */
typedef struct one_lend_ct_t { long long plan_calls, plan_fits, grants, refused, returns, reader_refused, lent_bytes; } one_lend_ct_t;
STRATA_ONE_FN one_lend_ct_t* one_lend_ct(void) {
    static one_lend_ct_t g;   /* zero at start */
    return &g;
}
STRATA_ONE_FN void one_lend_state_sync(void) {
    const one_lend_ct_t* c = one_lend_ct();
    if (c->plan_calls == 0 && c->grants == 0 && c->refused == 0 && c->returns == 0 && c->reader_refused == 0) return;
    strata_one_state_group_via("lend");
    strata_one_state_num("lend", "plan_calls", c->plan_calls);
    strata_one_state_num("lend", "plan_fits", c->plan_fits);
    strata_one_state_num("lend", "grants", c->grants);
    strata_one_state_num("lend", "refused", c->refused);
    strata_one_state_num("lend", "returns", c->returns);
    strata_one_state_num("lend", "reader_refused", c->reader_refused);
    strata_one_state_num("lend", "lent_bytes", c->lent_bytes);
}
/* Count one event and put the sync function on the list (the list keeps one entry for a function). */
STRATA_ONE_FN void one_lend_note(long long* field, long long add) {
    strata_one_sync_add(one_lend_state_sync);
    (void) STRATA_ONE_CT_ADD(field, add);
}

/* The switch of the DeepSeek ring lend: unset = off, else atoi(value) != 0 (ds4_model.cu:4434). */
static inline int one_lend_flag_atoi(const char* v) { return v != NULL && atoi(v) != 0; }
/* The switch of FREEMEM: an integer 0 .. 1, unset or other = off (ink_trace.h:1261: env_int("INK_FREEMEM", 0, 1, 0) == 1). */
static inline int one_lend_flag_int(int value_after_range) { return value_after_range == 1; }

static inline size_t one_lend_align256(size_t n) { return (n + 255) & ~(size_t)255; }

/* THE LEND OF THE END OF A SLOT REGION (unit LEND, 14 Dec 2026). The last bytes of a card hold expert slots between prompts; a prompt read and
 * the picture tower lend them for a while. Of a region of `total` bytes, `need` bytes are lent below the `keep` bytes at its very end (a ring that
 * lies there; 0 = none). The lent room starts at a multiple of 256 (ds4_model.cu borrow_begin and vision_lend). */
static inline size_t one_lend_tail_start(size_t total, size_t keep, size_t need) { return (total - keep - need) & ~(size_t)255; }
/* How many of one layer's n slots stay whole below the start b0 of the lent room: slot k lies at off + k x step and holds u bytes. */
static inline int one_lend_slots_kept(size_t off, size_t step, size_t u, int n, size_t b0) {
    int keep = 0;
    while (keep < n && off + (size_t) keep * step + u <= b0) ++keep;
    return keep;
}

/* The plan of a lent tail (ds4_model.cu:6330-6334 parent lines):
 *   ring_bytes = the ring that lies in the tail (0 = none); need = chunk_need + ring_bytes;
 *   k = min(ceil(need / step), max(0, min_slots - 1)) slots of every layer; cap = k x step.
 *   fits = cap >= need; ring_off = where the ring lies in the tail ((cap - ring_bytes) rounded down to 256, :6353).
 * step 0 gives k 0 (the parent would divide by 0). */
typedef struct { size_t need; int k; size_t cap; int fits; size_t ring_off; } OneLendPlan;
static inline OneLendPlan one_lend_plan(size_t chunk_need, size_t ring_bytes, size_t step, int min_slots) {
    OneLendPlan p;
    const size_t room = (size_t)(min_slots - 1 > 0 ? min_slots - 1 : 0);
    size_t want;
    p.need = chunk_need + ring_bytes;
    want = step == 0 ? 0 : (p.need + step - 1) / step;
    p.k = (int)(want < room ? want : room);
    p.cap = (size_t)p.k * step;
    p.fits = p.cap >= p.need;
    one_lend_note(&one_lend_ct()->plan_calls, 1);
    if (p.fits) one_lend_note(&one_lend_ct()->plan_fits, 1);
    p.ring_off = p.cap >= ring_bytes ? ((p.cap - ring_bytes) & ~(size_t)255) : 0;
    return p;
}

/* The ledger of lent or not-kept card buffers: grant(owner, bytes), give back, and the reader check. One ledger a device. */
#define ONE_LEND_MAX 32
typedef struct { const char* owner[ONE_LEND_MAX]; size_t bytes[ONE_LEND_MAX]; int n; size_t lent; } OneLendLedger;
static inline void one_lend_init(OneLendLedger* l) { memset(l, 0, sizeof *l); }
/* 0 = ok; 2 = refused (a full table, a name held, or a size of 0). A returned entry is free again: a loan that repeats does not fill the table. */
static inline int one_lend_grant(OneLendLedger* l, const char* owner, size_t bytes) {
    int i, at = -1;
    if (l == NULL || owner == NULL || bytes == 0) { one_lend_note(&one_lend_ct()->refused, 1); return 2; }
    for (i = 0; i < l->n; ++i) {
        if (l->owner[i] == NULL) { if (at < 0) at = i; }
        else if (strcmp(l->owner[i], owner) == 0) { one_lend_note(&one_lend_ct()->refused, 1); return 2; }
    }
    if (at < 0) {
        if (l->n >= ONE_LEND_MAX) { one_lend_note(&one_lend_ct()->refused, 1); return 2; }
        at = l->n++;
    }
    l->owner[at] = owner; l->bytes[at] = bytes; l->lent += bytes;
    one_lend_note(&one_lend_ct()->grants, 1);
    one_lend_note(&one_lend_ct()->lent_bytes, (long long) bytes);
    return 0;
}
/* 0 = ok; 2 = refused (not lent). */
static inline int one_lend_return(OneLendLedger* l, const char* owner) {
    int i;
    if (l == NULL || owner == NULL) return 2;
    for (i = 0; i < l->n; ++i)
        if (l->owner[i] != NULL && strcmp(l->owner[i], owner) == 0) {
            one_lend_note(&one_lend_ct()->returns, 1);
            one_lend_note(&one_lend_ct()->lent_bytes, -(long long) l->bytes[i]);
            l->lent -= l->bytes[i]; l->owner[i] = NULL; l->bytes[i] = 0; return 0;
        }
    return 2;
}
/* THE LEASE OF A LENT TAIL (unit U-DS-LANE-CFG, row DS-053). One rule for the prompt's lend and the picture tower's: the room fits when need bytes lie
 * below the keep bytes at the end of the region and 256 bytes are left (the parent text: need + 256 + keep > total refuses). No wrap of size_t. */
static inline int one_lend_tail_fits(size_t total, size_t keep, size_t need) {
    return need <= total && keep <= total - need && total - need - keep >= 256;
}
/* Take the room and its lease: 0 = lent, *b0 = where the lent room starts (one_lend_tail_start); the lease is the entry `owner` of the ledger l, with the
 * bytes [b0, total). 2 = refused: the room does not fit (nothing is granted), or the ledger refuses (a full table). A lend that is taken again on the same
 * owner replaces the old lease (the parent text had no ledger: a lend that repeats overwrote the old one). A room of 0 bytes (b0 = total) is no lease. */
static inline int one_lend_tail_take(OneLendLedger* l, const char* owner, size_t total, size_t keep, size_t need, size_t* b0) {
    size_t s;
    if (l == NULL || owner == NULL || b0 == NULL) return 2;
    if (!one_lend_tail_fits(total, keep, need)) { one_lend_note(&one_lend_ct()->refused, 1); return 2; }
    s = one_lend_tail_start(total, keep, need);
    (void) one_lend_return(l, owner);
    if (s < total && one_lend_grant(l, owner, total - s) != 0) return 2;
    *b0 = s;
    return 0;
}
/* A reader of the buffer `owner`: 0 when it is not lent (the reader may read), 2 when it is lent (the reader must refuse: the
 * FREEMEM form, ink_trace.h:1263-1272 "a reader of a buffer that INK_FREEMEM=1 did not allocate"). */
static inline int one_lend_reader_check(const OneLendLedger* l, const char* owner) {
    int i;
    if (l == NULL || owner == NULL) return 0;
    for (i = 0; i < l->n; ++i) if (l->owner[i] != NULL && strcmp(l->owner[i], owner) == 0) { one_lend_note(&one_lend_ct()->reader_refused, 1); return 2; }
    return 0;
}

#ifdef __cplusplus
}
#endif
#endif
