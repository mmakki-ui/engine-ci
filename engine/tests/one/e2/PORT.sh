#!/bin/bash
# PORT.sh - unit PORT of step E2 (desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 1 and section 6).
# Builds engine/src/one/core/one_family.hpp with a host compiler (g++ C++17 and gcc C11), runs a toy family through the port,
# prints "PASS PORT" and exits 0. Needs g++ and gcc only (no CUDA). ASD-STE100.
set -e
D=$(cd "$(dirname "$0")" && pwd)
C=$D/../../../src/one/core
O=${TMPDIR:-/tmp}/port_test.$$
mkdir -p "$O"; trap 'rm -rf "$O"' EXIT
[ -f "$C/one_family.hpp" ] || { echo "FAIL PORT: engine/src/one/core/one_family.hpp does not exist"; exit 1; }

# 1. The header alone compiles as C11 (the form of one_drafter.hpp) with the C++ compatibility warnings.
printf '#include "one_family.hpp"\nint main(void) { return 0; }\n' > "$O/hdr.c"
gcc -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror -Wc++-compat -I "$C" -c "$O/hdr.c" -o "$O/hdr.o"

# 1b. The new fields and the chain helper compile as C11 too (ruling ESC-PORT-HOLES sections 2.1 and 2.2).
cat > "$O/hdr2.c" <<'EOT'
#include "one_family.hpp"
int main(void) {
    strata_fam_row r;      memset(&r, 0, sizeof r);
    strata_fam_batch b;    memset(&b, 0, sizeof b);
    strata_fam_out o;      memset(&o, 0, sizeof o);
    strata_family f;       memset(&f, 0, sizeof f);
    r.want_logits = STRATA_FAM_WANT_TOKEN; r.embed_row1 = 1; r.verify = 1;
    b.embeds = NULL; b.want_taps = 1;
    o.tok = NULL; o.finite = NULL;
    f.chain_observe = NULL; f.chain_catch_up = NULL;
    f.kv_pos_bytes = NULL; f.kv_table = NULL;
    f.fused_forest = NULL;                                /* ID3 U-FUSED: the optional call for 2 or more slots, in the C11 form too */
    f.work = NULL;                                        /* ID3 U-WORK: the optional work call (slot, on, queue depth), in the C11 form too */
    strata_fam_fused x;    memset(&x, 0, sizeof x);
    x.n_emit = STRATA_FAM_FUSED_EMIT; x.emit[STRATA_FAM_FUSED_EMIT - 1] = 1;
    return strata_fam_chain_valid(&f) + (int) (STRATA_FAM_WANT_NONE + STRATA_FAM_WANT_LOGITS);
}
EOT
gcc -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror -Wc++-compat -I "$C" -c "$O/hdr2.c" -o "$O/hdr2.o"

# 2. A toy family drives each call of the port.
cat > "$O/port_test.cpp" <<'EOT'
#include <stdio.h>
#include <string.h>
#include "one_family.hpp"

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "CHECK failed line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

struct Toy {
    int opened; int closed; int n_slot_open; int n_reset; int last_keep; int last_slot; int steps; int synced;
    int n_observe; int observe_slot; int64_t observe_p0; int observe_n; int n_catch; int catch_slot; int64_t catch_end;
    float embed_seen;      /* the first float of the image row that the last step read (0 when there was none) */
    int   verify_rows;     /* the count of rows with verify = 1 in the last step */
    int   want_taps_seen;  /* batch.want_taps of the last step */
};

static int g_work_n = 0, g_work_slot = -1, g_work_on = -1, g_work_depth = -1;
static void toy_work(strata_family* f, int slot, int on, int queue_depth) { (void) f; ++g_work_n; g_work_slot = slot; g_work_on = on; g_work_depth = queue_depth; }

static int toy_accepts(strata_family* f, const strata_one_facts* facts, char* why, size_t nwhy) {
    (void) f;
    if (strata_one_fact_num(facts, "m.hidden_size", -1) != 64) { snprintf(why, nwhy, "m.hidden_size"); return -1; }
    return 0;
}
static int toy_open(strata_family* f, const strata_reader* file, char* why, size_t nwhy) {
    (void) file; (void) why; (void) nwhy; ((Toy*) f->self)->opened = 1; return 0;
}
static void toy_close(strata_family* f) { ((Toy*) f->self)->closed = 1; }
static const strata_fam_state* toy_spec(strata_family* f, int* n) {
    static const strata_fam_state rows[] = {
        { "kv",   4096, STRATA_FAM_RB_LENGTH,           1 },
        { "conv", 512,  STRATA_FAM_RB_REPLAY_FROM_KEEP, 0 },
        { "hist", 256,  STRATA_FAM_RB_SNAPSHOT_PER_TOKEN, 0 },
        { "ring", 128,  STRATA_FAM_RB_RING_BACKUP,      1 },
        { "sconv", 64,  STRATA_FAM_RB_SNAPSHOT_THEN_REPLAY, 0 }
    };
    (void) f; *n = 5; return rows;
}
static int toy_slot_open(strata_family* f, int slot) { (void) slot; ++((Toy*) f->self)->n_slot_open; return 0; }
static void toy_slot_reset(strata_family* f, int slot) { (void) slot; ++((Toy*) f->self)->n_reset; }
static int toy_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* out) {
    /* 4 logits for each out row (V = 4). Out row k holds the values 1 2 3 4 for a row of the value 1 (the loop samples them), and a
     * row of the value 2 gets the card token = the lowest index of the largest value (here 3) and the finite flag 1. */
    static float lg[4 * 8] = { 1.f, 2.f, 3.f, 4.f, 1.f, 2.f, 3.f, 4.f, 1.f, 2.f, 3.f, 4.f, 1.f, 2.f, 3.f, 4.f,
                               1.f, 2.f, 3.f, 4.f, 1.f, 2.f, 3.f, 4.f, 1.f, 2.f, 3.f, 4.f, 1.f, 2.f, 3.f, 4.f };
    static int32_t tk[8];
    static uint8_t fin[8];
    static const void* tap_ptrs[1] = { lg };
    Toy* t = (Toy*) f->self;
    t->steps += b->n;
    t->embed_seen = 0.f; t->verify_rows = 0; t->want_taps_seen = b->want_taps;
    out->logits = lg; out->n_logits = 0; out->tok = NULL; out->finite = NULL;
    int any_tok = 0;
    for (int i = 0; i < b->n; ++i) {
        const strata_fam_row& r = b->rows[i];
        if (r.verify) ++t->verify_rows;
        if (r.embed_row1 > 0) t->embed_seen = b->embeds[(size_t) (r.embed_row1 - 1) * 4];
        if (r.want_logits == STRATA_FAM_WANT_NONE) continue;
        tk[out->n_logits] = (r.want_logits == STRATA_FAM_WANT_TOKEN) ? 3 : -1;
        fin[out->n_logits] = (r.want_logits == STRATA_FAM_WANT_TOKEN) ? 1 : 0;
        if (r.want_logits == STRATA_FAM_WANT_TOKEN) any_tok = 1;
        ++out->n_logits;
    }
    if (any_tok) { out->tok = tk; out->finite = fin; }
    out->taps.n_taps = b->want_taps ? 1 : 0; out->taps.tap_width = b->want_taps ? 4 : 0; out->taps.ptrs = b->want_taps ? tap_ptrs : NULL;
    return 0;
}
static int toy_chain_head(strata_family* f, const int* slots, const int64_t* ap, const int32_t* tok, int n, int step, int32_t* next) {
    (void) f; (void) slots; (void) ap; (void) tok; (void) step;
    for (int i = 0; i < n; ++i) next[i] = 5;
    return 0;
}
static int toy_chain_observe(strata_family* f, int slot, const strata_dr_taps* taps, int64_t p0, int n) {
    Toy* t = (Toy*) f->self;
    if (taps == NULL || taps->n_taps != 1) return -1;
    ++t->n_observe; t->observe_slot = slot; t->observe_p0 = p0; t->observe_n = n;
    return 0;
}
static int toy_chain_catch_up(strata_family* f, int slot, int64_t end) {
    Toy* t = (Toy*) f->self;
    if (end < 0) return -1;
    ++t->n_catch; t->catch_slot = slot; t->catch_end = end;
    return 0;
}
/* The fused step (optional; UNVERIFIED as a port call until unit I-DSPARK). The toy drafts 3 tokens, keeps 2 and reports both counts. */
static int toy_fused(strata_family* f, int slot, int32_t anchor_tok, int64_t anchor_pos, const strata_dr_budget* budget,
                     int32_t* emit, int cap, int* n_emit, int* n_drafted) {
    (void) f; (void) slot; (void) anchor_pos; (void) budget;
    if (cap < 2) return -1;
    emit[0] = anchor_tok + 1; emit[1] = anchor_tok + 2;
    *n_emit = 2; *n_drafted = 3;
    return 0;
}
static int toy_commit(strata_family* f, int slot, int n_keep) {
    ((Toy*) f->self)->last_slot = slot; ((Toy*) f->self)->last_keep = n_keep; return 0;
}
static int toy_save(strata_family* f, int slot, int64_t pos, void* image) { (void) f; (void) slot; (void) pos; (void) image; return -1; }
static int toy_restore(strata_family* f, int slot, int64_t pos, const void* image) { (void) f; (void) slot; (void) pos; (void) image; return -1; }
static void toy_sync(strata_family* f) { ((Toy*) f->self)->synced = 1; }
static int toy_d2d(strata_family* f, uint64_t a, uint64_t b, uint32_t bytes) { (void) f; (void) a; (void) b; (void) bytes; return 1; }
static int toy_h2d(strata_family* f, int key, uint64_t off, uint32_t bytes) { (void) f; (void) key; (void) off; (void) bytes; return 1; }
static void toy_pub(strata_family* f, const int* ev, int nev, const int* mk, const uint64_t* mo, int nmv) {
    (void) f; (void) ev; (void) nev; (void) mk; (void) mo; (void) nmv;
}
static void toy_rpub(strata_family* f, const int* k, const uint64_t* o, int n) { (void) f; (void) k; (void) o; (void) n; }
static const strata_fam_expert_row* toy_experts(strata_family* f, int* n, strata_fam_expert_copy* cp) {
    static const strata_fam_expert_row rows[] = { { 0, 0, 1024, 1, 2 }, { 1, 1024, 1024, 1, 2 } };
    (void) f;
    cp->sync = toy_sync; cp->d2d_swap = toy_d2d; cp->h2d_reload = toy_h2d; cp->publish = toy_pub; cp->restore_publish = toy_rpub;
    *n = 2; return rows;
}

/* B2 (E2-WAVE23-r0-opus): the bytes of ONE KV position for each format 0..3. The toy serves 0 and 1 and refuses the others with a row name. */
static int64_t toy_kv_pos_bytes(strata_family* f, int fmt, char* why, size_t nwhy) {
    static const int64_t pos_b[2] = { 1152, 640 };
    (void) f;
    if (fmt < 0 || fmt > 1) { snprintf(why, nwhy, "kv_fmt %d does not fit the head width", fmt); return -1; }
    return pos_b[fmt];
}

/* ID3 U-FUSED: the optional call fused_forest: 2 rows, both run; the family fills the out fields of each row. */
static int toy_fused_forest(strata_family* f, strata_fam_fused* rows, int n, int* n_run) {
    (void) f;
    for (int i = 0; i < n; ++i) {
        rows[i].n_emit = 1; rows[i].n_drafted = 0; rows[i].emit[0] = (int32_t) (rows[i].anchor_tok + 1);
    }
    *n_run = n;
    return 0;
}

static strata_family make_toy(Toy* t, int with_optional) {
    strata_family f;
    memset(&f, 0, sizeof f);
    f.accepts = toy_accepts; f.open = toy_open; f.close = toy_close; f.spec = toy_spec;
    f.slot_open = toy_slot_open; f.slot_reset = toy_slot_reset; f.step = toy_step; f.commit = toy_commit;
    f.save = toy_save; f.restore = toy_restore;
    if (with_optional) f.experts = toy_experts;
    f.self = t;
    return f;
}

int main() {
    Toy t; memset(&t, 0, sizeof t);
    strata_family f = make_toy(&t, 0);
    CHECK(strata_fam_valid(&f) == 1);

    /* a required call that is absent is refused, an optional call may be absent */
    { strata_family g = f; g.commit = NULL; CHECK(strata_fam_valid(&g) == 0); }
    { strata_family g = f; g.spec = NULL; CHECK(strata_fam_valid(&g) == 0); }
    { strata_family g = f; g.fused_forest = toy_fused_forest; CHECK(strata_fam_valid(&g) == 1 && strata_fam_chain_valid(&g) == 0); }   /* ID3 U-FUSED: set or NULL, the family is valid */
    /* ID3 U-WORK (ESC-ID3-HOLES section 2, change 1): the optional work call. NULL (the zero-filled family of today): the family is valid. Set: the family is valid too, and the call carries slot, on and queue_depth. */
    CHECK(f.work == NULL && strata_fam_valid(&f) == 1);
    { strata_family g = f; g.work = toy_work; CHECK(strata_fam_valid(&g) == 1); g.work(&g, 2, 1, 5); CHECK(g_work_n == 1 && g_work_slot == 2 && g_work_on == 1 && g_work_depth == 5); }
    { strata_family g = f; g.fused_forest = toy_fused_forest; strata_fam_fused rw[2]; int nr = -1; memset(rw, 0, sizeof rw); rw[0].anchor_tok = 4; rw[1].anchor_tok = 9;
      CHECK(g.fused_forest(&g, rw, 2, &nr) == 0 && nr == 2 && rw[0].n_emit == 1 && rw[0].emit[0] == 5 && rw[1].emit[0] == 10); }
    CHECK(f.experts == NULL && f.chain_head == NULL && f.fused_step == NULL);
    CHECK(f.fused_forest == NULL);                              /* ID3 U-FUSED: optional; NULL is a valid family (valid = 1 above) */
    CHECK(STRATA_FAM_FUSED_EMIT == 16 && sizeof(((strata_fam_fused*) 0)->emit) == 16 * sizeof(int32_t));
    CHECK(f.kv_pos_bytes == NULL && f.kv_table == NULL);       /* B2: both are optional; a family with no paged KV leaves them NULL */

    /* accepts: a row that differs gives the name of the row and the one fault line with exit 2 */
    strata_one_facts facts; memset(&facts, 0, sizeof facts);
    strata_one_set_num(&facts, "m.hidden_size", 32);
    FILE* lg = tmpfile();
    CHECK(strata_fam_check(&f, &facts, lg) == 2);
    { char buf[512] = {0}; rewind(lg); size_t n = fread(buf, 1, sizeof buf - 1, lg); buf[n] = 0;
      CHECK(strstr(buf, "[one-fault] STRATA_ONE_GUARD: ") == buf); CHECK(strstr(buf, "m.hidden_size") != NULL);
      CHECK(strstr(buf, "stop (exit 2)") != NULL); }
    strata_one_set_num(&facts, "m.hidden_size", 64);
    CHECK(strata_fam_check(&f, &facts, lg) == 0);
    strata_one_facts_free(&facts);
    fclose(lg);

    /* open, spec, slots */
    char why[128] = {0};
    CHECK(f.open(&f, NULL, why, sizeof why) == 0 && t.opened == 1);
    int n = 0;
    const strata_fam_state* sp = f.spec(&f, &n);
    CHECK(n == 5 && sp != NULL);
    CHECK(strcmp(strata_fam_rollback_name(sp[0].rollback), "length") == 0);
    CHECK(strcmp(strata_fam_rollback_name(sp[1].rollback), "replay_from_keep") == 0);
    CHECK(strcmp(strata_fam_rollback_name(sp[2].rollback), "snapshot_per_token") == 0);
    CHECK(strcmp(strata_fam_rollback_name(sp[3].rollback), "ring_backup") == 0);
    CHECK(strcmp(strata_fam_rollback_name(sp[4].rollback), "snapshot_then_replay") == 0);
    CHECK(strata_fam_rollback_name(99) != NULL && strcmp(strata_fam_rollback_name(99), "unknown") == 0);
    CHECK(sp[0].in_image == 1 && sp[1].in_image == 0);
    CHECK(f.slot_open(&f, 0) == 0 && f.slot_open(&f, 1) == 0 && t.n_slot_open == 2);
    f.slot_reset(&f, 1); CHECK(t.n_reset == 1);

    /* step: S rows of S slots with one pass count; want-logits rows are counted by the family */
    strata_fam_row rows[3];
    memset(rows, 0, sizeof rows);
    rows[0].slot = 0; rows[0].pos = 10; rows[0].tok = 7; rows[0].want_logits = STRATA_FAM_WANT_LOGITS;
    rows[1].slot = 1; rows[1].pos = 20; rows[1].tok = 8; rows[1].want_logits = STRATA_FAM_WANT_NONE;
    rows[2].slot = 1; rows[2].pos = 21; rows[2].tok = 9; rows[2].want_logits = STRATA_FAM_WANT_LOGITS;
    strata_fam_batch b; memset(&b, 0, sizeof b); b.n = 3; b.rows = rows; b.n_pass = 1;
    strata_fam_out out; memset(&out, 0, sizeof out);
    CHECK(f.step(&f, &b, &out) == 0 && out.n_logits == 2 && out.logits != NULL && t.steps == 3);
    CHECK(rows[2].slot == 1 && rows[2].pos == 21 && rows[2].tok == 9 && rows[2].want_logits == 1);

    /* a row that is set to zero is a plain token row with no out row (the value 0 of each new field keeps the old behavior) */
    CHECK(STRATA_FAM_WANT_NONE == 0 && STRATA_FAM_WANT_LOGITS == 1 && STRATA_FAM_WANT_TOKEN == 2);
    CHECK(rows[0].embed_row1 == 0 && rows[0].verify == 0 && b.embeds == NULL && b.want_taps == 0);
    CHECK(out.tok == NULL && out.finite == NULL && out.taps.n_taps == 0 && t.verify_rows == 0 && t.want_taps_seen == 0);

    /* B2: a row of the value 2 gets the card token and the finite flag; a row of the value 1 gets tok = -1 or no tok */
    {
        strata_fam_row r2[3]; memset(r2, 0, sizeof r2);
        r2[0].slot = 0; r2[0].pos = 11; r2[0].tok = 7; r2[0].want_logits = STRATA_FAM_WANT_TOKEN;
        r2[1].slot = 1; r2[1].pos = 22; r2[1].tok = 8; r2[1].want_logits = STRATA_FAM_WANT_LOGITS;
        r2[2].slot = 2; r2[2].pos = 5;  r2[2].tok = 9; r2[2].want_logits = STRATA_FAM_WANT_TOKEN;
        strata_fam_batch b2; memset(&b2, 0, sizeof b2); b2.n = 3; b2.rows = r2; b2.n_pass = 1;
        strata_fam_out o2; memset(&o2, 0, sizeof o2);
        CHECK(f.step(&f, &b2, &o2) == 0 && o2.n_logits == 3);
        CHECK(o2.tok != NULL && o2.finite != NULL);
        CHECK(o2.tok[0] == 3 && o2.finite[0] == 1);
        CHECK(o2.tok[1] == -1);                       /* out row 1: the loop reads the logits row */
        CHECK(o2.tok[2] == 3 && o2.finite[2] == 1);
        CHECK(o2.logits != NULL);
    }

    /* B3, B3b: an image row, a verify row and the tap switch reach the family */
    {
        static const float emb[2 * 4] = { 0.5f, 0.f, 0.f, 0.f, 7.25f, 0.f, 0.f, 0.f };   /* 2 rows of 4 floats */
        strata_fam_row r3[2]; memset(r3, 0, sizeof r3);
        r3[0].slot = 0; r3[0].pos = 30; r3[0].tok = 0; r3[0].embed_row1 = 2; r3[0].verify = 0;   /* the input = embeds row 1 */
        r3[1].slot = 1; r3[1].pos = 40; r3[1].tok = 4; r3[1].want_logits = STRATA_FAM_WANT_LOGITS; r3[1].verify = 1;
        strata_fam_batch b3; memset(&b3, 0, sizeof b3); b3.n = 2; b3.rows = r3; b3.n_pass = 1; b3.embeds = emb; b3.want_taps = 1;
        strata_fam_out o3; memset(&o3, 0, sizeof o3);
        CHECK(f.step(&f, &b3, &o3) == 0 && o3.n_logits == 1);
        CHECK(t.embed_seen == 7.25f);                 /* embed_row1 = 2 reads row 1 of the image rows */
        CHECK(t.verify_rows == 1);
        CHECK(t.want_taps_seen == 1 && o3.taps.n_taps == 1 && o3.taps.tap_width == 4 && o3.taps.ptrs != NULL);
        CHECK(o3.tok == NULL);                        /* no row of the value 2: the family gives no tok */
        b3.want_taps = 0;
        CHECK(f.step(&f, &b3, &o3) == 0 && o3.taps.n_taps == 0 && t.want_taps_seen == 0);
    }

    /* B1: the 3 chain calls. A family gives all 3 or none. */
    {
        CHECK(strata_fam_chain_valid(NULL) == 0);
        CHECK(strata_fam_chain_valid(&f) == 0);                                  /* none: not a chain family */
        strata_family c = f;
        c.chain_head = toy_chain_head;                                          CHECK(strata_fam_chain_valid(&c) == 0);
        c.chain_observe = toy_chain_observe;                                    CHECK(strata_fam_chain_valid(&c) == 0);
        c.chain_catch_up = toy_chain_catch_up;                                  CHECK(strata_fam_chain_valid(&c) == 1);
        { strata_family d = c; d.chain_head = NULL;     CHECK(strata_fam_chain_valid(&d) == 0); }
        { strata_family d = c; d.chain_observe = NULL;  CHECK(strata_fam_chain_valid(&d) == 0); }
        { strata_family d = c; d.chain_catch_up = NULL; CHECK(strata_fam_chain_valid(&d) == 0); }
        CHECK(strata_fam_valid(&c) == 1);                                       /* the 3 optional calls change no required rule */
        int32_t nx[2] = { 0, 0 }; const int sl[2] = { 0, 1 }; const int64_t ap[2] = { 10, 20 }; const int32_t tk2[2] = { 1, 2 };
        CHECK(c.chain_head(&c, sl, ap, tk2, 2, 1, nx) == 0 && nx[0] == 5 && nx[1] == 5);
        const void* ptr[1] = { &t };
        strata_dr_taps taps; taps.n_taps = 1; taps.tap_width = 4; taps.ptrs = ptr;
        CHECK(c.chain_observe(&c, 1, &taps, 21, 3) == 0);
        CHECK(t.n_observe == 1 && t.observe_slot == 1 && t.observe_p0 == 21 && t.observe_n == 3);
        CHECK(c.chain_catch_up(&c, 1, 24) == 0 && t.n_catch == 1 && t.catch_slot == 1 && t.catch_end == 24);
        CHECK(c.chain_catch_up(&c, 1, -1) == -1);                                /* a position that the window does not hold */
    }

    /* B2: the paged KV. kv_pos_bytes gives the bytes of a position for each format (-1 and a row name for a format that does not fit);
     * kv_table is set by the core and the family step reads it. The required rule does not change. The paged kind has bytes_slot 0 in spec. */
    {
        strata_family p = f;
        CHECK(strata_fam_valid(&p) == 1);
        p.kv_pos_bytes = toy_kv_pos_bytes;
        static const int core_table = 7;                                         /* stands for the core block table (C++: strata::one::SessionMem) */
        p.kv_table = &core_table;
        CHECK(strata_fam_valid(&p) == 1);                                        /* the 2 members change no required rule */
        char w2[96] = {0};
        CHECK(p.kv_pos_bytes(&p, 0, w2, sizeof w2) == 1152 && p.kv_pos_bytes(&p, 1, w2, sizeof w2) == 640);
        w2[0] = 0;
        CHECK(p.kv_pos_bytes(&p, 3, w2, sizeof w2) == -1 && strstr(w2, "kv_fmt 3") != NULL);
        CHECK(p.kv_table != NULL && *(const int*) p.kv_table == 7);
        CHECK(f.kv_pos_bytes == NULL && f.kv_table == NULL);                     /* a copy of the struct does not change the source */
    }

    /* B2 fused_step (S3 report open item 4): n_drafted is a new output of the optional call. A family with no fused_step is unchanged. */
    {
        strata_family u = f;
        CHECK(strata_fam_valid(&u) == 1 && u.fused_step == NULL);
        u.fused_step = toy_fused;
        CHECK(strata_fam_valid(&u) == 1);                                        /* fused_step stays optional */
        int32_t em[4] = { 0, 0, 0, 0 }; int ne2 = -1, nd = -1;
        CHECK(u.fused_step(&u, 0, 10, 50, NULL, em, 4, &ne2, &nd) == 0);
        CHECK(ne2 == 2 && nd == 3 && em[0] == 11 && em[1] == 12);               /* kept 2 of 3 drafted: the loop counts offered = 3 */
        CHECK(u.fused_step(&u, 0, 10, 50, NULL, em, 1, &ne2, &nd) == -1);
    }

    /* the one commit call, save and restore may decline */
    CHECK(f.commit(&f, 1, 4) == 0 && t.last_slot == 1 && t.last_keep == 4);
    CHECK(f.save(&f, 1, 21, NULL) == -1 && f.restore(&f, 1, 21, NULL) == -1);

    /* the optional expert call: rows and the 5 device copy calls */
    strata_family g = make_toy(&t, 1);
    CHECK(strata_fam_valid(&g) == 1);
    strata_fam_expert_copy cp; memset(&cp, 0, sizeof cp);
    int ne = 0;
    const strata_fam_expert_row* er = g.experts(&g, &ne, &cp);
    CHECK(ne == 2 && er[1].body_off == 1024 && er[1].body_bytes == 1024);
    CHECK(cp.sync && cp.d2d_swap && cp.h2d_reload && cp.publish && cp.restore_publish);
    cp.sync(&g); CHECK(t.synced == 1);

    f.close(&f); CHECK(t.closed == 1);
    if (g_fail != 0) { fprintf(stderr, "%d checks failed\n", g_fail); return 1; }
    printf("port_test: all checks passed\n");
    return 0;
}
EOT
g++ -std=c++17 -Wall -Wextra -Werror -pthread -I "$C" "$O/port_test.cpp" -o "$O/port_test"
"$O/port_test"
echo "PASS PORT"
