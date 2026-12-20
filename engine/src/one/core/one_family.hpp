/* core/one_family.hpp - one/core: the ONE family port of the ONE ENGINE (step E2, unit PORT, 10 Dec 2026).
 * A model family plugs into the core at this one struct of calls. Host code only. Compiles as C11 and as C++17.
 * Holds no engine type, no model name, no model constant, no PC constant and no lever call (STANDING-RULES 7).
 * A build links ONE family. There is no registry table and no selection at run time.
 *
 * Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 1 (the port) and section 2 (the core parts that call it).
 * Form: the drafter port of core/one_drafter.hpp (struct of calls, a self pointer, return 0 = ok, -1 = refuse).
 * Lifted forms (the page names them; the old files stay as they are in this unit):
 *   step      = the rows of a batch (slot, position, token, want-logits) of the Inkling2 StepBatch (inkling2/ink_batch.h:424-431),
 *               of BatchRunner::forward (qwen4/qwen4_sched_batch.hpp:496) and of the DeepSeek step_multi (dsv41/ds4_model.hpp:230).
 *   commit    = BatchRunner::commit(slot, n_keep) (qwen4/qwen4_sched_batch.hpp:497). ONE owner of the commit: the core loop calls
 *               family.commit and then drafter.result. The loop never calls both ways.
 *   experts   = the 5 device copy calls of the DeepSeek struct Hooks (dsv41/ds4_one_pool.hpp:111-117) and the rows of its PoolSlot.
 *   spec      = the state kinds with the 5 rollback methods (desk/qwen4/plan/e1/C9.md:33).
 * The port has no lever call. A lever reaches a family through a core part (the scheduler, the pool, the drafter port).
 *
 * Calls and who must give them:
 *   accepts      required   compare the facts with the compiled kernel shape; on a refusal write the name of the row to why
 *   open, close  required   open binds the tensors of the file through the core loader
 *   spec         required   one row for each state kind of a slot
 *   slot_open, slot_reset   required   make or clear the state of a slot
 *   step         required   one pass for the rows of S slots; one pass count for the whole batch
 *   commit       required   keep the first n_keep rows of a verify window of a slot; the one rollback call
 *   save, restore required  the image of a slot; a family that cannot do it returns -1
 *   experts, expert_base   optional   the expert layout rows and the 5 device copy calls for the mover (NULL = no expert set); the base address of the expert pool of the core
 *   chain_head, chain_observe, chain_catch_up   optional   the head math and the tap window of an MTP chain (all 3 or none)
 *   fused_step   optional   draft, verify and commit in one device call (NULL = the loop uses the drafter port)
 *   save_inside  optional   save for a position inside the next read step (NULL = the core stops the read at the position and calls save)
 *   kv_pos_bytes, kv_table, kv_base   optional   the paged KV: the bytes of a position for each KV format; the core block table that step reads; the base address of the KV range of the core
 *   max_slots, max_ctx   set by the core before spec   the 2 limits of the run
 *
 * The paged KV (review desk/qwen4/plan/reviews/E2-WAVE23-r0-opus.md B2, ruling row N5): the bytes of one KV position are family math, so
 * the family gives them (kv_pos_bytes) and the core table holds the blocks (core/one_session_mem.hpp: Cfg::pos_b, SessionMem).
 * Unit MAIN fills Cfg::pos_b[f] from kv_pos_bytes for f = 0 and f = Cfg::fmt, and sets kv_table before the first slot_open.
 * This header holds the contract only; the MEM header is not changed by it.
 */
#ifndef STRATA_ONE_FAMILY_HPP
#define STRATA_ONE_FAMILY_HPP

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "one_core.hpp"
#include "one_reader.hpp"
#include "one_facts.hpp"      /* the facts that accepts compares; strata_one_fault */
#include "one_drafter.hpp"    /* strata_dr_taps (the tap rows), strata_dr_budget (the budget of a fused step) */

/* The rollback method of a state kind (desk/qwen4/plan/e1/C9.md:33). 0 is not a method: a row that is not set is refused. */
enum {
    STRATA_FAM_RB_LENGTH            = 1,   /* the length goes back; no state copy (attention KV) */
    STRATA_FAM_RB_SNAPSHOT_PER_TOKEN = 2,  /* a snapshot after each token; commit takes the snapshot of token n_keep - 1 */
    STRATA_FAM_RB_REPLAY_FROM_KEEP  = 3,   /* a verify window does not write the state; commit replays n_keep kept tokens */
    STRATA_FAM_RB_SNAPSHOT_THEN_REPLAY = 4,/* a snapshot before the window; commit restores it and replays the kept steps */
    STRATA_FAM_RB_RING_BACKUP       = 5    /* the replaced rows are saved; commit puts the rows after n_keep back */
};

/* One state kind of a slot. */
typedef struct strata_fam_state {
    const char* name;        /* the name of the kind */
    uint64_t    bytes_slot;  /* bytes for one slot; 0 for the paged kind (the core block table holds its bytes; see kv_pos_bytes).
                                RULE: a family lists its paged state kind with bytes_slot 0 in spec (core/one_session_mem.hpp: mem_state_from_spec). */
    int         rollback;    /* STRATA_FAM_RB_* */
    int         in_image;    /* 1: the kind is in the kept-start image of a slot; 0: it is not */
} strata_fam_state;

/* What the loop wants from a row. */
enum {
    STRATA_FAM_WANT_NONE   = 0,   /* no out row */
    STRATA_FAM_WANT_LOGITS = 1,   /* one out row: a HOST logits row */
    STRATA_FAM_WANT_TOKEN  = 2    /* one out row: the token is enough. The core gives this value only for a row that is greedy with no penalty.
                                     The family gives the card token and the finite flag (tok[k] >= 0), or a HOST logits row (tok[k] = -1). */
};

/* One row of a batch. A row that is set to zero is a plain token row with no out row. */
typedef struct strata_fam_row {
    int     slot;
    int64_t pos;          /* position in the slot */
    int32_t tok;          /* input token (not read when embed_row1 > 0) */
    int     want_logits;  /* STRATA_FAM_WANT_* */
    int32_t embed_row1;   /* 0: the input of the row is tok. k >= 1: the input is row k - 1 of batch.embeds */
    int     verify;       /* 1: the row is in a verify window of its slot. The loop calls commit(slot, n_keep) for that slot before the next step.
                             0: a plain row; the state of the slot moves in place. All rows of one slot in one batch have the same value. */
    int     after;        /* read tokens still to come up to the next restore point or prompt end. All rows of one piece have the same value.
                             The core sets 0 on every read piece now (M3 deferred, ruling FABLE-DSREAD-M3-1335, one_serve_step.hpp).
                             0: a decode row, a verify row, or a piece reaching a restore point or prompt end. A family that skips work for a long prompt (DeepSeek) reads it; the others ignore it. */
} strata_fam_row;

/* One batch: the rows of S slots. The whole batch has ONE pass count (desk/qwen4/plan/e1/C11.md:124). */
typedef struct strata_fam_batch {
    int                   n;
    const strata_fam_row* rows;
    int                   n_pass;     /* the passes of the stack that each row of this batch takes; 1 for a family with no pass loop */
    const float*          embeds;     /* HOST memory: rows of m.hidden_size floats for the rows with embed_row1 > 0; NULL when there is none */
    int                   want_taps;  /* 1: the family fills out->taps for the rows of this batch. 0: out->taps.n_taps = 0 */
} strata_fam_batch;

/* THE REQUEST FAULT (unit U-FAULT-CORE, rule R10, D43). step returns 0 (ok), STRATA_FAM_STEP_FAULT or another value (a fatal fault: the process ends, exit 1; a family of today returns -1).
 * STRATA_FAM_STEP_FAULT: the request of one or more slots failed in this step (a lost read of the store, an Engram row that cannot be read). The family names each such slot in
 * out->faults (n_faults >= 1, each slot has a row in the batch, each code is STRATA_FAM_FAULT_REQUEST). The core ends that request on ONE ERR line "request fault: slot <s>: <why>" with no
 * DONE and no BDONE, resets the slot (slot_reset) and goes on with the other slots; the process stays alive. The rows of a failed slot count in n_logits (the row numbers do not move) and their
 * content is not read. A fault record that breaks this contract is a fault of the family against the contract (exit 2).
 * Return STRATA_FAM_STEP_FAULT only to a caller that handles slot faults, such as Step::run_pass. Draft::round treats any nonzero step return as fatal.
 * Use the row's verify flag to identify a verify pass. Both passes can have want_taps 0 or 1 (one_serve_draft.hpp).
 * Draft::plain sets want_taps only when drafting is on and either n_tap_ > 0 or the family has a fused_step.
 * Draft::round sets verify on every row and requests taps only when n_tap_ > 0. */
#define STRATA_FAM_STEP_FAULT    1   /* the return value of step: out->faults names the slots whose request failed */
#define STRATA_FAM_FAULT_REQUEST 1   /* the code of a slot fault: the request of the slot ends; the slot and the process stay */
typedef struct strata_fam_slot_fault {
    int         slot;   /* the slot of the failed request */
    int         code;   /* STRATA_FAM_FAULT_REQUEST */
    const char* why;    /* the reason, with no tag and no slot number (NULL: "no reason"); the family owns it until the next step */
} strata_fam_slot_fault;

/* The result of a step. The family owns the memory; it stays valid until the next step.
 * Out row k = the k-th row of the batch with want_logits != 0, in the order of the batch. n_logits = the count of out rows.
 * The CORE samples (core/one_sample.hpp). The family does not sample and does not read a sampler option. */
typedef struct strata_fam_out {
    const float*   logits;     /* HOST memory: n_logits rows of V floats (V = the vocabulary size of the facts). NULL only when tok[k] >= 0 for each k. */
    int            n_logits;   /* the count of out rows */
    strata_dr_taps taps;       /* the tap rows for the drafter (n_taps = 0: none). The pointers can be card memory; only the drafter reads them. */
    const int32_t* tok;        /* NULL, or n_logits values. tok[k] >= 0: the token of out row k from the card = the lowest index of the largest logit.
                                  It is allowed only for a row with STRATA_FAM_WANT_TOKEN. tok[k] = -1: the loop reads logits row k. */
    const uint8_t* finite;     /* NULL when tok is NULL; else n_logits values. finite[k] = 1: the logits of out row k are finite, by the rule of
                                  finite_logits of core/one_sample.hpp over the same values. The loop reads it only where tok[k] >= 0. */
    const strata_fam_slot_fault* faults;   /* read only when step returned STRATA_FAM_STEP_FAULT: n_faults records, one for each failed slot (see THE REQUEST FAULT above) */
    int            n_faults;
} strata_fam_out;

/* One expert of the layout: its place in the pack (the form of the pool slot row of the mover). */
typedef struct strata_fam_expert_row {
    int      key;
    uint64_t body_off;
    uint32_t body_bytes;
    int      gu_code;   /* the lane code of the gate and up tensors */
    int      dn_code;   /* the lane code of the down tensor */
} strata_fam_expert_row;

struct strata_family;

/* The 5 device copy calls of the mover. Each call takes the family as its first argument. */
typedef struct strata_fam_expert_copy {
    void (*sync)(struct strata_family*);                                                       /* wait for the card */
    int  (*d2d_swap)(struct strata_family*, uint64_t off_a, uint64_t off_b, uint32_t bytes);   /* hot expert <-> cold expert on the card; 1 = done */
    int  (*h2d_reload)(struct strata_family*, int key, uint64_t off, uint32_t bytes);          /* host -> card; 1 = done */
    void (*publish)(struct strata_family*, const int* evicted, int n_evicted,
                    const int* moved_key, const uint64_t* moved_off, int n_moved);             /* the moved keys: host copy and table */
    void (*restore_publish)(struct strata_family*, const int* key, const uint64_t* off, int n); /* the restored keys: table */
} strata_fam_expert_copy;

/* One row of the optional call fused_forest (RULING-ID3-UNITS.md section 4.1). */
#define STRATA_FAM_FUSED_EMIT 16
typedef struct strata_fam_fused {
    int slot; int32_t anchor_tok; int64_t anchor_pos; int max_emit;      /* in: the core fills them; max_emit <= STRATA_FAM_FUSED_EMIT */
    int n_emit; int n_drafted; int32_t emit[STRATA_FAM_FUSED_EMIT];      /* out: n_emit 0 = the family did not run this row */
} strata_fam_fused;

/* The family port. */
struct strata_family;

typedef struct strata_fam_kv_ops {
    int  (*on_step)(struct strata_family*, int64_t pos_max, int batch_m);
    void (*on_reset)(struct strata_family*, int slot, int other_live);
    void (*note_pos)(struct strata_family*, int slot, int64_t pos);
    void (*read_hint)(struct strata_family*, int rem_tokens);
    /* Returns 0 = taken. Not 0 = the family refuses the hooks (its pool totals differ from the core pool: the core stops with a fault). A call with all hooks null gives the hooks back; it returns 0. */
    int  (*set_pool_hooks)(struct strata_family*,
                           int64_t (*reclaim_cb)(void* ctx, int64_t need_chunks),
                           int64_t (*promote_cb)(void* ctx, uint64_t avail_b),
                           int64_t (*stat_cb)(void* ctx, int what),   /* review rank 17: what 0 = total chunks, 1 = mapped chunks, 2 = chunk bytes, 3 = floor chunks (the pool never unmaps below them) */
                           void* ctx);
    /* Optional (FIX-INK-POOL17 item 3). 1 = the family holds the pool hooks and promotes by its own plan (its E2 is armed). 0 = it does not: the core takes the idle promote back. NULL = always 1. */
    int  (*pool_hooks_held)(struct strata_family*);
} strata_fam_kv_ops;

typedef struct strata_family {
    int  (*accepts)(struct strata_family*, const strata_one_facts* facts, char* why, size_t nwhy);
    int  (*open)(struct strata_family*, const strata_reader* file, char* why, size_t nwhy);
    void (*close)(struct strata_family*);
    const strata_fam_state* (*spec)(struct strata_family*, int* n_rows);
    int  (*slot_open)(struct strata_family*, int slot);
    void (*slot_reset)(struct strata_family*, int slot);
    int  (*step)(struct strata_family*, const strata_fam_batch* batch, strata_fam_out* out);
    int  (*commit)(struct strata_family*, int slot, int n_keep);
    int  (*save)(struct strata_family*, int slot, int64_t pos, void* image);
    int  (*restore)(struct strata_family*, int slot, int64_t pos, const void* image);
    /* optional */
    const strata_fam_expert_row* (*experts)(struct strata_family*, int* n_rows, strata_fam_expert_copy* copy);
    /* One batched pass of the chain head for n slots at chain step `step` (1 = the first step: the family makes its own rows from its
     * kept tap window; 2 and more: one row for each slot). anchor_pos[i] and tok[i] are the anchor of slot slots[i] at step 1 and the
     * token of the step before at a later step. next_tok[i] gets the greedy token. The tap rows stay in the family. Returns 0 or -1. */
    int  (*chain_head)(struct strata_family*, const int* slots, const int64_t* anchor_pos, const int32_t* tok, int n, int step, int32_t* next_tok);
    /* The tap rows of the last step of the slot: n rows at the positions p0 .. p0 + n - 1 (taps->ptrs[0], card or host memory of the family).
     * The family keeps them, with the tokens of those rows from its own step call, as the tap window of the slot. It replaces the window before.
     * It runs no head here. Returns 0 or -1.
     * chain_observe gets ALL rows of one pass of the slot (a prompt chunk can have more rows than the window cap of the family).
     * The family cuts them into parts of its window cap; the loop does not cut (opt/one_chain.hpp, observe: one call for all n rows).
     * The old code cut in the same way (qwen4_mtp.cuh:429-430). chain_catch_up(p0 + n) of the same observe then finds a complete head KV. */
    int  (*chain_observe)(struct strata_family*, int slot, const strata_dr_taps* taps, int64_t p0, int n);
    /* Fill the head KV of the slot up to the position end (not included) from the kept tap window; no head token is made.
     * Nothing to fill, or no kept window: return 0. A position that the window does not hold: return -1. */
    int  (*chain_catch_up)(struct strata_family*, int slot, int64_t end);
    /* Draft, verify and commit in one device call for one slot. emit gets the tokens that the slot keeps (at most cap); n_emit their count.
     * n_drafted gets the number of draft tokens that the fused step proposed for the slot in this call (0 when it proposed none); the core
     * reads it for the count of offered drafts (S3 report, open item 4). The core always gives a non-NULL n_drafted.
     * Returns 0 or -1. The port call carries the fused device step of one slot, for the DFlash2 drafter of Inkling2 too: propose, observe and result cannot carry that step
     * (desk/qwen4/plan/rulings/RULING-ID3-UNITS.md section 4: the separate propose call gives no draft under DFlash2). n_emit 0: the family did not run; the core goes on.
     * The call makes its own test of the drafter state of the slot; the hook DraftHooks::ready does not gate it. */
    int  (*fused_step)(struct strata_family*, int slot, int32_t anchor_tok, int64_t anchor_pos, const strata_dr_budget* budget,
                       int32_t* emit, int cap, int* n_emit, int* n_drafted);
    /* optional: draft, verify and commit in one device call for n slots (n >= 2). The family fills the out fields of each row. *n_run = the count of rows that ran:
     * 0 (no row ran; the core runs the oldest slot alone) or 2 and more. A row that ran has n_emit 1 .. max_emit. Returns 0 or -1. A family that sets it sets fused_step too
     * (the core runs the oldest slot alone through fused_step when n_run is 0). The core uses it for a forest and never runs the round of the port drafter for a forest then. */
    int  (*fused_forest)(struct strata_family*, strata_fam_fused* rows, int n, int* n_run);
    /* optional (ESC-ID3-HOLES): the request of the slot is in work (on = 1: the request is accepted; the call comes after the room check and BEFORE the prefix
     * decision and the slot reset) or out of work (on = 0: the request ended; the call comes BEFORE the protocol line of the end). queue_depth = the request
     * lines that wait in the input queue now. NULL: the family has no use for it. The call cannot fail. */
    void (*work)(struct strata_family*, int slot, int on, int queue_depth);
    /* optional (ESC-DS-RESTORE): save for a position INSIDE the next read step of the slot. The core calls it directly before a step whose batch holds, for this slot, the plain
     * rows pos0 .. pos0 + n - 1 (verify 0; the last row is the last prompt token), with pos0 < pos < pos0 + n - 1.
     * 0: the family keeps the state of position pos on the way in that step. image is filled as save fills it. After the step, restore(slot, pos, image) works.
     * -1: decline, with no state change. The core then stops the read at pos and calls save.
     * NULL: the family always declines. */
    int  (*save_inside)(struct strata_family*, int slot, int64_t pos0, int n, int64_t pos, void* image);
    /* Optional used length after save or save_inside. Return 1 through the spec size, or -1 to decline.
     * The core checks this again on compact images and full-size park payloads before restore. Both this hook and restore
     * must read only the used bytes. NULL keeps the full spec size and zero-fills the buffer before save. */
    int64_t (*image_used)(struct strata_family*, const void* image);
    /* optional: the KV of the family is a paged block table of the core (core/one_session_mem.hpp). NULL: the KV is not paged; it stays behind step.
     * The bytes of ONE position of all paged layers (K, V and the indexer) in the KV format fmt (0..3). -1: the family does not serve fmt;
     * why gets the row. The core calls it for the formats that it uses and writes the values to Cfg::pos_b (unit MAIN). */
    int64_t (*kv_pos_bytes)(struct strata_family*, int fmt, char* why, size_t nwhy);
    /* optional (unit U2b, RULING-ISEAM-HOLES 1.2): the family binds its own lever calls to the objects of the core. NULL: nothing to bind (Qwen4, DeepSeek and the toy family).
     * keep is a strata::one::serve::Keep*. draft is a strata::one::serve::Draft*. The core calls it ONE time: after keep.init and draft.add, before the serve loop starts.
     * The family may set only keep->gates, keep->share, keep->swap and draft->hooks.ready, .bind, .forest_pick, .resident, .read_end.
     * A family whose model holds a drafter behind the drafter port (DSpark of DeepSeek) adds it here with draft->add, when draft->on is set (D-LOOP);
     * the core reads draft->cfg from the rows pair.draft.* before this call.
     * A family that pages its KV (kv_pos_bytes is set) must not set keep->share: the core set it in bind_mem. The family must not set draft->hooks.prepare or .commit: the core sets them.
     * Returns 0, or -1 with the row or the reason in why (the core exits 2 and writes the text after "family.serve_bind: "). */
    int  (*serve_bind)(struct strata_family*, void* keep, void* draft, char* why, size_t nwhy);
    /* Set by the core before the first slot_open when kv_pos_bytes is set: the block table (C++: const strata::one::SessionMem*).
     * step reads the block ids of a slot from it. The family never changes it. NULL when kv_pos_bytes is NULL. Unit MAIN sets it. */
    const void* kv_table;
    /* Set by the core with kv_table, before the first slot_open, when kv_pos_bytes is set: the device address of byte 0 of the KV range of the
     * core (C++: strata::one::VmmPool::base() of the KV pool). It never moves. Block id b of kv_table lies at kv_base + b * block bytes
     * (SessionMem::block_bytes of the device format). The table gives a block id only when the mapped room holds the whole block. The family
     * lays out the bytes inside a block. NULL: the core has no KV range (the card has no virtual memory, or the row pair.kv.range_mib is
     * missing). A family that needs the range refuses at slot_open. */
    void*   kv_base;
    /* Set by the core before spec: the slot table size and the most positions of one slot of this run. 0: the core did not set them yet. */
    int     max_slots;
    int64_t max_ctx;
    /* Optional (B3 P3b): maximum total rows (anchor + drafts across all slots) in one verify pass of step. 0: unlimited beyond cfg.max_draft. */
    int     verify_max;
    /* Set by the core after open and before the first slot_open, when experts is set and the core made the expert pool: the device address of
     * byte 0 of the expert pool of the core (C++: strata::one::VmmPool::base() of the expert pool). It never moves. The body of the layout row r
     * lies at expert_base + r.body_off while it is on the card. The offsets of the copy calls d2d_swap, h2d_reload, publish and restore_publish
     * count from expert_base. Before the first slot_open the core calls h2d_reload for each body that the pool holds at the start, and then
     * restore_publish one time for all of them. NULL: the core made no expert pool (the switch STRATA_ONE_PLACE_POOL is not elastic, the slot
     * count is above the row pair.pool.slots_max, or the card has no virtual memory). A family that needs the pool refuses at slot_open. */
    void*   expert_base;
    void* self;
    /* optional (X-DELETE, remove scratch .facts/.pair temp files): in-memory model/pair rows set by the family seam before strata_op_resolve_ov; NULL when unused. */
    const strata_one_facts* boot_facts;
    const strata_fam_kv_ops* kv_ops;
    /* optional (X-DELETE ONE-MAIN-MODES): family entry for modes besides --serve (selfcheck, bench, dump-ref, kld-eval, export-tokenizer, info,
     * pack-info, profile-run, spec-eval, score, multi-check, encode-image, sampler-test, ids, version, help, or direct CLI). mode is the canonical
     * name from one_main's mode table (or NULL for direct CLI / --serve wrapper). Sets *out_rc and returns 1 when handled; returns 0 to continue
     * into core --serve. NULL: no non-serve modes (Qwen4, toy). */
    int (*run_mode)(struct strata_family*, const char* mode, int argc, char** argv, int* out_rc);
    /* optional (FIX-HSINK-86MIB): called by one_main close_model() strictly AFTER e.pools.experts and e.pools.kv release VmmPool mappings. NULL: no post-close device reset. */
    void (*post_close_reset)(struct strata_family*);
    /* Kind provided by the loaded family's built-in chain or fused step, valid until close.
     * A family with dynamic fused availability supplies Draft::fused_kind in serve_bind. */
    const char* drafter_kind;
    /* Native chain implementation for families using the core strict checkpoints.
     * NULL keeps the family's existing checks. This names the math independently of the request. */
    const char* strict_chain_kind;
    /* optional (HOT SWAP, unit HS-1): read the file or the shards of a model that the engine may load next, with no card memory and no change of the loaded model. The family fills the
     * geometry, stop and byte facts of that file (the rows m.*, as its accepts call reads them) into out_facts, and checks that it can open the shards. 0: the file can be loaded.
     * -1: no; why has the reason (the SWAPERR text; a refusal costs no drain). NULL: the family reads no file before the swap; the facts come from the line (facts=) or stay. The swap of a
     * drafter has no family member: the family sets keep->swap.begin_drafter and run_drafter in serve_bind (above), as it does for the swap of a model. */
    int (*probe_file)(struct strata_family*, const char* const* shards, int n_shards, strata_one_facts* out_facts, char* why, size_t nwhy);
    /* optional (HOT SWAP, HS-3 fix 2, finding HS3-B1): a family whose caller loads the model BEFORE the core start (ink_one_port::Cfg::be_ready: the load fills the card and books the pin ledger) gives the card
     * state from BEFORE that load: the free video memory in MiB and the pin ledger in bytes. The core takes them as the boot baseline of the swap rows (STATE swap vram_free_boot_mib, pin_start_b).
     * boot_set = 0: the core reads both when it starts, as before. */
    int       boot_set;
    long long boot_free_mib;
    long long boot_pin_b;
} strata_family;

/* The name of a rollback method, for the STATE line and the faults. */
static inline const char* strata_fam_rollback_name(int rollback) {
    switch (rollback) {
        case STRATA_FAM_RB_LENGTH:             return "length";
        case STRATA_FAM_RB_SNAPSHOT_PER_TOKEN: return "snapshot_per_token";
        case STRATA_FAM_RB_REPLAY_FROM_KEEP:   return "replay_from_keep";
        case STRATA_FAM_RB_SNAPSHOT_THEN_REPLAY: return "snapshot_then_replay";
        case STRATA_FAM_RB_RING_BACKUP:        return "ring_backup";
        default:                               return "unknown";
    }
}

/* 1: each required call is set. 0: one is missing. */
static inline int strata_fam_valid(const strata_family* f) {
    return f != NULL && f->accepts != NULL && f->open != NULL && f->close != NULL && f->spec != NULL &&
           f->slot_open != NULL && f->slot_reset != NULL && f->step != NULL && f->commit != NULL &&
           f->save != NULL && f->restore != NULL;
}

/* 1: the family gives the 3 chain calls. A family gives all 3 or none. */
static inline int strata_fam_chain_valid(const strata_family* f) {
    return f != NULL && f->chain_head != NULL && f->chain_observe != NULL && f->chain_catch_up != NULL;
}

/* The start check. The family compares the facts with its compiled kernel shape. A refusal writes ONE fault line with the name of the
 * row (the one fault rule of core/one_state.hpp) and returns 2: the caller exits with 2. Returns 0 when the family accepts the facts. */
static inline int strata_fam_check(strata_family* f, const strata_one_facts* facts, FILE* log) {
    char why[256];
    char msg[400];
    if (!strata_fam_valid(f)) return strata_one_fault(log, "STRATA_ONE_GUARD", "the family port has a required call that is not set");
    why[0] = '\0';
    if (f->accepts(f, facts, why, sizeof(why)) == 0) return 0;
    snprintf(msg, sizeof(msg), "the family does not accept the facts: row %s", why[0] != '\0' ? why : "?");
    return strata_one_fault(log, "STRATA_ONE_GUARD", msg);
}

#endif /* STRATA_ONE_FAMILY_HPP */
