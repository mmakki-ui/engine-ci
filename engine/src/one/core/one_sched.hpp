/* core/one_sched.hpp - WP8 SCHED (A8), body of the frozen interface of WP0. 29 Nov 2026. ASD-STE100.
 * One file for both engines. Compiles as C99 and as C++ (gcc -x c -fsyntax-only). No state, no allocation, no engine type, no engine name.
 * Three parts: (1) the policy as data, (2) the policy resolver, (3) the common decision "who runs next" as pure functions.
 * U8b (FABLE-PLAN-2040 19.11, plan step 8 + 10e; MERGED-REVIEW ruling 9, decision D1): the engine columns and the engine branches are gone.
 * The adapter of a model passes in ONE policy table (one_sched_table): the policies the model has, the old switches that ask for a policy,
 * the switch values a policy sets, the parent preset, the auto rule and the numbers as data rows. The core holds the policy names and ids only.
 * Changes against the frozen header of WP0: the resolver functions take the table; the enum has one more value, ONE_SCHED_PARENT (no sched
 * switch is set: the parent path). The values 0 to 2 are the same. */
#ifndef STRATA_ONE_SCHED_HPP
#define STRATA_ONE_SCHED_HPP
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "one_core.hpp"
#include "one_state.hpp"
#include "one_facts.hpp"

/* WP8d (FOLD-S1): ONE_SCHED_PARENT is also a NAMED policy value "parent" (the parent rule of the model, as data: the preset of its table).
 * ONE_SCHED_LCP = 4 is the lever SCHED-LCP (FABLE-LEVER-GAPS.md L2): the session pick by the longest common prefix. It is a PICK policy: it
 * is compatible with every old exec switch and it writes no old switch.
 * Outside forms (leverage, not new): llama.cpp server_slot_sched::select (tools/server/server-slot-sched.cpp; the gap file cites :403-406, :430;
 * the text was read by WebFetch on 29 Nov 2026, the line numbers were NOT re-read): lcp_len = common prefix of the slot tokens and the task tokens;
 * f_sim = lcp_len / task tokens; the slot with the best f_sim above slot_prompt_similarity (default 0.10) wins; else an empty slot or the least
 * recently used one (get_free_slot_infos: empty first, then t_last_used). SGLang RadixAttention (arXiv 2312.07104 section 3, as cited by the gap
 * file; not re-read): requests are served in the order of the longest matched prefix.
 * ONE_SCHED_ADMIT = 7 (U8b, plan 19.9): the read floor of upstream Strata e473dc980 (48 lines, read-only diff in WSL ~/or-work/upstream-strata):
 * when the even split of the step budget gives a slot fewer than min tokens, the step serves only budget / min slots, the oldest request first.
 * It is a PICK policy, OFF unless STRATA_ONE_SCHED=admit, and only a table that has the row (admit_min > 0) accepts it. */
enum { ONE_SCHED_SER = 0, ONE_SCHED_FOREST = 1, ONE_SCHED_INTERLEAVE = 2, ONE_SCHED_PARENT = 3, ONE_SCHED_LCP = 4, ONE_SCHED_WAVEFRONT = 5, ONE_SCHED_WAVE = 6, ONE_SCHED_ADMIT = 7 };   /* one/p1-ink8: 6 = WAVE (write-join + read-first, part 6) */

/* ---- (1) the policy as data ---- */
/* The names of the policy values (generic: a name says nothing about a model). */
typedef struct { const char* name; int id; } one_sched_name_row;
static const one_sched_name_row one_sched_names[] = {
    { "ser",        ONE_SCHED_SER },        /* one slot a step, a drafter state for each slot; DeepSeek: one session a round (FOLD-REST S3, one_ser.hpp) */
    { "forest",     ONE_SCHED_FOREST },     /* K = 2..4 draft trees in one step */
    { "interleave", ONE_SCHED_INTERLEAVE }, /* the words of the sessions a layer apart; one/ilv-s2: the ser pick with a slice of 1 step on the resident slots of forest (G = 1; ledger S2) */
    { "parent",     ONE_SCHED_PARENT },     /* WP8d: the parent rule of the model (the preset of its table) run through the core; no old switch */
    { "lcp",        ONE_SCHED_LCP },        /* SCHED-LCP: the session pick by the longest common prefix (part 4 below); a pick policy */
    { "wave",       ONE_SCHED_WAVE },       /* one/p1-ink8: the WAVE scheduler (part 6): write-join T, read-first bound B */
    { "wavefront",  ONE_SCHED_WAVEFRONT },  /* one/para-o9: read / write overlap with a full chunk + the MSF2 chunk match (part 5); a pick policy */
    { "admit",      ONE_SCHED_ADMIT },      /* U8b / upstream e473dc980: the read floor a slot, oldest first (part 8); a pick policy */
};
#define ONE_SCHED_NNAMES ((int) (sizeof(one_sched_names) / sizeof(one_sched_names[0])))
/* A row of a model table: the model has the policy. flags: ONE_SCHED_F_PICK = a pick policy (the old exec switches stay, no conflict);
 * ONE_SCHED_F_NOPARK = the policy cannot run when the sessions are more than the resident slots (one_sched_start_check). */
enum { ONE_SCHED_F_PICK = 1, ONE_SCHED_F_NOPARK = 2 };
typedef struct { int id; unsigned flags; } one_sched_row;
typedef struct { int policy; const char* name; const char* val; } one_sched_exp;   /* old switch names a policy sets (the model's own names; data of the table) */
/* An old exec switch of the model that asks for a policy. The ORDER of the rows is the priority: the first switch that is on wins.
 * num 0: the switch is on when its value is "1"; num 1: on when atoi(value) != 0. */
typedef struct { const char* name; int policy; int num; } one_sched_leg_row;
#define ONE_SCHED_LEGMAX 8
typedef struct { int on[ONE_SCHED_LEGMAX]; } one_sched_legacy;   /* on[i]: the old switch of row i of the table, 0 or 1 */
/* The preset of the parent rule of a model (part 3). */
typedef struct { const char* name; int fifo_reads; int gate_rounds; int oldest_first; int park; int kcap; } one_sched_preset;
/* THE POLICY TABLE. One static table in the adapter of each model. NULL arrays with a count of 0 are allowed.
 *   auto_ilv: 1 = auto may pick interleave when a CPU lane exists (0 = the guard of one/ilv-s2: an installed set with no leg keeps its policy).
 *   auto_ser: 1 = auto may pick ser (0 = ser only by name; DeepSeek, FOLD-REST S3).
 *   ilv_on_forest: 1 = interleave is allowed when the old switches ask forest (the forest switches are its state; one/ilv-s2 ruling 78 item 4).
 *   lcp_thr: the similarity threshold of the lcp pick; -1 = every free session qualifies (the parent pick).
 *   admit_min: the read floor of the row admit, in tokens a slot per step. 0 = no floor. */
typedef struct {
    const char* name;
    const one_sched_row* rows; int nrows;
    const one_sched_exp* exps; int nexps;
    const one_sched_leg_row* legs; int nlegs;
    const one_sched_preset* preset;
    int auto_ilv, auto_ser, ilv_on_forest;
    double lcp_thr;
    int admit_min;
} one_sched_table;
typedef struct { int policy; int fault; int from_user; char why[120]; } one_sched_res;   /* from_user: 1 a switch or a legacy set it */

static inline const char* one_sched_name(int id) {
    int i;
    for (i = 0; i < ONE_SCHED_NNAMES; ++i) if (one_sched_names[i].id == id) return one_sched_names[i].name;
    return "parent";
}
static inline const one_sched_row* one_sched_row_of(const one_sched_table* t, int id) {
    int i;
    for (i = 0; t != NULL && i < t->nrows; ++i) if (t->rows[i].id == id) return &t->rows[i];
    return NULL;
}
static inline int one_sched_has(const one_sched_table* t, int id) { return one_sched_row_of(t, id) != NULL; }
static inline void one_sched_leg_set(const one_sched_table* t, one_sched_legacy* lg, const char* name, int on) {
    int i;
    for (i = 0; i < t->nlegs && i < ONE_SCHED_LEGMAX; ++i) if (strcmp(t->legs[i].name, name) == 0) lg->on[i] = on;
}
typedef const char* (*one_sched_get_fn)(const char* name);   /* the reader of a switch (process env or the params table) */
static inline void one_sched_leg_read(const one_sched_table* t, one_sched_get_fn get, one_sched_legacy* lg) {
    int i;
    memset(lg, 0, sizeof(*lg));
    for (i = 0; i < t->nlegs && i < ONE_SCHED_LEGMAX; ++i) {
        const char* e = get(t->legs[i].name);
        lg->on[i] = e != NULL && (t->legs[i].num ? atoi(e) != 0 : strcmp(e, "1") == 0);
    }
}

/* ---- (2) the resolver ---- */
/* The policy that the old switches ask for: the first switch of the table that is on; else the parent. */
static inline int one_sched_legacy_policy(const one_sched_table* t, const one_sched_legacy* lg) {
    int i;
    for (i = 0; i < t->nlegs && i < ONE_SCHED_LEGMAX; ++i) if (lg->on[i]) return t->legs[i].policy;
    return ONE_SCHED_PARENT;
}
/* auto: a CPU lane gives interleave; a tree drafter gives forest; else serial. A policy that the model does not have is skipped. */
static inline int one_sched_auto(const one_sched_table* t, long long cpu_lane, long long tree) {
    if (cpu_lane > 0 && one_sched_has(t, ONE_SCHED_INTERLEAVE) && t->auto_ilv) return ONE_SCHED_INTERLEAVE;
    if (tree > 0 && one_sched_has(t, ONE_SCHED_FOREST)) return ONE_SCHED_FOREST;
    if (t->auto_ser && one_sched_has(t, ONE_SCHED_SER)) return ONE_SCHED_SER;
    return ONE_SCHED_PARENT;
}
static inline void one_sched_fault(one_sched_res* r, const char* why) {
    r->fault = 1; r->policy = ONE_SCHED_PARENT;
    snprintf(r->why, sizeof(r->why), "%s", why);
}
/* sw: the value of STRATA_ONE_SCHED (NULL or "": not set). Not set: the old switches decide (off = the parent path). */
static inline void one_sched_resolve(const one_sched_table* t, const char* sw, const one_sched_legacy* lg, long long cpu_lane, long long tree,
                                     one_sched_res* r) {
    const int L = one_sched_legacy_policy(t, lg);
    const one_sched_row* row;
    int i, want = -1;
    r->policy = ONE_SCHED_PARENT; r->fault = 0; r->from_user = 0; r->why[0] = '\0';
    if (sw == NULL || sw[0] == '\0') { r->policy = L; r->from_user = L != ONE_SCHED_PARENT; return; }
    if (strcmp(sw, "auto") == 0) {
        if (L != ONE_SCHED_PARENT) { r->policy = L; r->from_user = 1; return; }   /* the user's old switch wins over a guess */
        r->policy = one_sched_auto(t, cpu_lane, tree);
        return;
    }
    for (i = 0; i < ONE_SCHED_NNAMES; ++i) if (strcmp(sw, one_sched_names[i].name) == 0) want = one_sched_names[i].id;
    if (want < 0) { one_sched_fault(r, "STRATA_ONE_SCHED is not auto, ser, forest, interleave, parent, lcp, wave, wavefront or admit"); return; }
    row = one_sched_row_of(t, want);
    if (row == NULL) { one_sched_fault(r, "this engine does not have the policy"); return; }
    if (want == ONE_SCHED_ADMIT && t->admit_min <= 0) { one_sched_fault(r, "this engine has no read floor value (admit_min)"); return; }
    if (row->flags & ONE_SCHED_F_PICK) { r->policy = want; r->from_user = 1; return; }   /* a pick policy: the old exec switches stay (no conflict) */
    if (want == ONE_SCHED_INTERLEAVE && t->ilv_on_forest && L == ONE_SCHED_FOREST) { r->policy = want; r->from_user = 1; return; }   /* one/ilv-s2 (ruling 78 item 4): each other mix stays a fault */
    if (L != ONE_SCHED_PARENT && L != want) { one_sched_fault(r, "STRATA_ONE_SCHED and an old switch ask for two policies"); return; }
    r->policy = want; r->from_user = 1;
}
/* U8b (10h, MERGED-REVIEW M4 + ruling 6): a policy row with ONE_SCHED_F_NOPARK cannot run when the sessions are more than the resident slots:
 * the step mixes sessions in one batch, and a host-parked session has no card slot (box ink-ms-mix-1.log:24, N4: "fatal GPU error: MSF2 park").
 * Returns 0 = ok, 1 = refuse (one line in why). The adapter prints the fault line and the engine stops with exit 2.
 * sessions: the logical sessions P. resident: the card slots that hold a session (P when nothing is parked). */
static inline int one_sched_start_check(const one_sched_table* t, int policy, int sessions, int resident, char* why, size_t nwhy) {
    const one_sched_row* row = one_sched_row_of(t, policy);
    if (row == NULL || !(row->flags & ONE_SCHED_F_NOPARK) || sessions <= 0) return 0;
    if (resident > 0 && sessions <= resident) return 0;   /* SW1 (U8b MINOR 1): resident <= 0 with sessions is a refusal (no card slot holds a session), not an allow */
    if (why != NULL && nwhy > 0) snprintf(why, nwhy, "policy %s cannot run with %d sessions on %d resident slots (a step with several sessions needs every session on a card slot)",
             one_sched_name(policy), sessions, resident);
    return 1;
}
/* The frozen interface: the policy, or -1 after one fault line (strata_one_fault). get: the reader of the switches of the adapter. */
static inline int one_sched_policy(const one_sched_table* t, one_sched_get_fn get, const strata_one_facts* f) {
    one_sched_legacy lg;
    one_sched_res r;
    one_sched_leg_read(t, get, &lg);
    one_sched_resolve(t, get("STRATA_ONE_SCHED"), &lg,
                      f != NULL ? strata_one_fact_num(f, "pair.cpu_lane", 0) : 0,
                      f != NULL ? strata_one_fact_num(f, "m.drafter.tree", 0) : 0, &r);
    if (r.fault) { strata_one_fault(stderr, "STRATA_ONE_SCHED", r.why); return -1; }
    strata_one_state_group_via("sched");   /* U-B3a-2 (B0-09): the group says via=one */
    strata_one_state_str("sched", "policy", one_sched_name(r.policy));
    strata_one_state_str("sched", "src", r.from_user ? "switch" : (r.policy == ONE_SCHED_PARENT ? "parent" : "auto"));
    return r.policy;
}

/* ---- (3) the decision "who runs next": ONE function for all models, the rule of a model is a data preset of its table ---- */
/* A preset says how a model picks the session that reads next. It reproduces the parent rule of that model (the adapter holds the instance):
 *   ink: the oldest reading slot, no gate (INK ink_serve.h base 881-886); the other slots park (:873), the loop unparks (:760).
 *   ds : a FIFO of the reads (read_line, ds4_main.cpp:2283-2284), a read is due when no answer runs or rounds >= read_rounds
 *        (ds4_main.cpp:2299); no sort by start time, no park, no K cap.
 * t_start: the start time of the request. Retire step RETIRE-S1 deletes the parent branches (the else blocks of WP8 and the parent test of
 * ds4_main.cpp:2299), after the N2 identity gate. SCHED-LCP: part 4 below (the policy value lcp). */
typedef struct one_sched_slot { int active; int reading; int resident; double t_start; } one_sched_slot;
enum { ONE_SCHED_KEEP_NO = 0, ONE_SCHED_KEEP_RES = 1, ONE_SCHED_KEEP_WAIT = 2 };

/* The oldest active slot (a tie: the lowest index). want_reading 1: only a reading slot; 0: any. skip: NULL or a byte a slot. -1: none. */
static inline int one_sched_oldest(const one_sched_slot* s, int P, int want_reading, const unsigned char* skip) {
    int i, pick = -1;
    for (i = 0; i < P; ++i) {
        if (!s[i].active || (want_reading && !s[i].reading) || (skip != NULL && skip[i])) continue;
        if (pick < 0 || s[i].t_start < s[pick].t_start) pick = i;
    }
    return pick;
}
/* The read pick, one decision for both engines. INK: the oldest reading active slot (the slot number), or -1. DS: fifo_n = the
 * reads in the queue; the pick is the index 0 of the queue (its front), or -1 when no read is due this turn. */
static inline int one_sched_read_pick(const one_sched_preset* p, const one_sched_slot* s, int P, int fifo_n, int answering,
                                      int rounds, int read_rounds) {
    if (p->fifo_reads) return (fifo_n > 0 && (!answering || !p->gate_rounds || rounds >= read_rounds)) ? 0 : -1;
    return one_sched_oldest(s, P, 1, NULL);
}
/* At most K slots keep running: the first K active resident slots in slot order (KEEP_RES), then the oldest waiting (KEEP_WAIT).
 * keep[P] is written. Returns the kept count. */
static inline int one_sched_keep(const one_sched_slot* s, int P, int K, unsigned char* keep) {
    int i, n = 0, pick;
    memset(keep, 0, (size_t) P);
    for (i = 0; i < P && n < K; ++i)
        if (s[i].active && s[i].resident) { keep[i] = ONE_SCHED_KEEP_RES; ++n; }
    while (n < K) {
        pick = one_sched_oldest(s, P, 0, keep);
        if (pick < 0) break;
        keep[pick] = ONE_SCHED_KEEP_WAIT; ++n;
    }
    return n;
}
/* The serial slice ends (the lead goes on): no lead, or the slice is full and another slot is active. k 0: no slice length. */
static inline int one_sched_slice_ends(int lead_ok, int k, long long slice_steps, int n_active) {
    return !lead_ok || (k > 0 && slice_steps >= k && n_active > 1);
}
/* The next lead: the next active slot after the lead in slot order, else the oldest active slot. -1: none active. */
static inline int one_sched_next_lead(const one_sched_slot* s, int P, int lead, int lead_ok) {
    int d, nl = -1;
    if (lead_ok) for (d = 1; d < P && nl < 0; ++d) { const int x = (lead + d) % P; if (s[x].active) nl = x; }
    if (nl < 0) nl = one_sched_oldest(s, P, 0, NULL);
    return nl;
}

/* ---- (4) SCHED-LCP (WP8d): which session gets a new request. One function for both engines; the engine builds the candidates. ---- */
/* score: the tokens of the request that the session holds and the engine can reuse (INK: one_sched_reuse_len; DS: its restorable length).
 * empty: the session holds no tokens. t_used: the time of the last use (smaller = older). free: 0 = busy, not a candidate. */
typedef struct { int free; long long score; int empty; double t_used; } one_sched_cand;
/* The common prefix of two token lists. */
static inline long long one_sched_prefix_len(const int32_t* held, long long nh, const int32_t* prompt, long long np) {
    long long c = 0;
    while (c < nh && c < np && held[c] == prompt[c]) ++c;
    return c;
}
/* The Inkling2 reuse rule (ink_serve.h base 614-618): the whole held list must be a prefix of a longer prompt, else 0. */
static inline long long one_sched_reuse_len(const int32_t* held, long long nh, const int32_t* prompt, long long np) {
    return (nh > 0 && nh < np && one_sched_prefix_len(held, nh, prompt, np) == nh) ? nh : 0;
}
/* thr: the table value lcp_thr (data). 0.10 = the default of llama.cpp slot_prompt_similarity; -1 = every free session qualifies, so the pick is the parent rule
 * of a model that has no threshold (DeepSeek: ds4_main.cpp base 2213-2234: the most reused, then an empty one, then the least recently used). */
/* The pick (thr from the table). A free session qualifies when score > thr * n_prompt (strict, as in llama.cpp). Best = the highest score; a tie: an empty session,
 * then the older t_used, then the lower index. No session qualifies: parent_pick (the parent rule of the engine; -1 = none). *hit gets the score
 * of the picked session (0 when the parent pick has no score or none is picked). Returns the session, or -1. */
static inline int one_sched_lcp_pick(const one_sched_cand* c, int P, long long n_prompt, double thr, int parent_pick, long long* hit) {
    int i, best = -1;
    for (i = 0; i < P; ++i) {
        int better;
        if (!c[i].free || !((double) c[i].score > thr * (double) n_prompt)) continue;
        if (best < 0 || c[i].score > c[best].score) better = 1;
        else if (c[i].score < c[best].score) better = 0;
        else if ((c[i].empty != 0) != (c[best].empty != 0)) better = c[i].empty != 0;
        else better = c[i].t_used < c[best].t_used;
        if (better) best = i;
    }
    if (best < 0) best = parent_pick;
    if (hit != NULL) *hit = (best >= 0 && best < P) ? c[best].score : 0;
    return best;
}
/* The order of waiting requests (the SGLang rule): the next one is the request with the longest matched prefix; a tie: the earlier arrival, then the
 * lower index. hit[n], t_arr[n]. -1: n is 0. The parent order is the arrival order (FIFO). */
static inline int one_sched_lcp_next(const long long* hit, const double* t_arr, int n) {
    int i, best = -1;
    for (i = 0; i < n; ++i)
        if (best < 0 || hit[i] > hit[best] || (hit[i] == hit[best] && t_arr[i] < t_arr[best])) best = i;
    return best;
}
/* ---- (5) one/para-o9 (PORT-PARA, ledger row O9 = RD5 + S8, 29 Nov 2026). ASD-STE100. Design: batch57/PARADIGM.md R3 and R4.
 * The policy row "wavefront" of the S1 table (no new switch family: STRATA_ONE_SCHED=wavefront). It is a PICK policy, as lcp: the old exec
 * switches (INK_MSF, INK_DPSSER) stay as they are.
 * RD5 read / write overlap (the chunk wavefront of a step): the parent step has token_budget = max(chunk, n_active); each decode row takes one
 * token of it, so a read beside k writers gets chunk - k rows. Its chunk limits drift from the N1 limits, and a PFX rung needs a full chunk
 * (ink_serve.h, prefill_fed == chunk_sz). With the row on: the runner has chunk + slots rows, and the step budget is chunk + (decode rows), so
 * the read keeps a full chunk while the writers run in the same step (one weight read for both).
 * S8 MSF2 chunk match: the serve step feeds the chunk of the runner (the runner computes it at load: msf_want, msf2, sweep width); the serve
 * loop computes its own from msf_active. The rule: the serve chunk = the run chunk.
 * Row off (STRATA_ONE_SCHED unset or another policy): each rule returns its parent argument (the same int). */
static inline int one_sched_wave_rows(int parent_rows, int chunk, int slots, int on) {
    return (on && chunk + slots > parent_rows) ? chunk + slots : parent_rows;
}
static inline int one_sched_wave_budget(int parent_budget, int chunk, int n_dec, int rows, int on) {
    int b;
    if (!on) return parent_budget;
    b = chunk + n_dec;
    if (rows > 0 && b > rows) b = rows;
    return b > parent_budget ? b : parent_budget;
}
static inline int one_sched_chunk_match(int serve_chunk, int run_chunk, int on) { return (on && run_chunk > 0) ? run_chunk : serve_chunk; }
/* ---- (6) one/p1-ink8 WAVE (FABLE-PLAN-2040.md 16.10 form C; ledger value of STRATA_ONE_SCHED, no new lever name). ASD-STE100. ----
 * Aim: the sessions of a wave write in the same forest steps, and the read time leaves the write-busy wall.
 *   Write-join: a session that is ready to write waits up to T seconds for the readers of its wave (a reader that is already admitted).
 *   Read-first: no read chunk starts while a writer is active, except for a reader that waited longer than B seconds (no starvation).
 * T and B are DATA: a row of the table below for each session count (the slots of the serve loop). K = the resident slots (INK_MSF_K).
 * The row values come from the replay of 1 Dec 2026 (desk/inkling2/EXIT/wave-replay): N2 T 0.1 B 5; N4 T 0.1 B 10. A larger K is NOT a row:
 * the lever-1a legs measured +30 % (K=3) and +51 % (K=4) on the 1-writer step (off-card picks 17 and 70 a row against 0.7 at K=2).
 * One session: no row = no decision = the parent order. Pure functions: no state, no clock, no allocation. */
typedef struct { int sessions_min; int k; double t_join; double b_read; } one_sched_wv_row;
/* MEASURED (ink-ms-wave-2, 1 Dec 2026, code 658553f without Fix 1): N2 128.92 tok/s 37.63 s (base 142.2, 34.64 s); N4 141.22 tok/s 39.85 s (base 130.2, 39.73 s); N1 161.52 tok/s 39.90 s.
 * Replay with Fix 1 and the first token at the end of the read: N2 about 142 / 35.0 = no gain over today. WAVE is OFF unless STRATA_ONE_SCHED=wave (FABLE-PLAN-2040.md 16.19). */
static const one_sched_wv_row one_sched_wv_rows[] = {   /* the largest sessions_min first */
    { 4, 2, 0.100, 10.0 },
    { 2, 2, 0.100,  5.0 },
};
/* The row for P slots, or NULL (P < 2: the parent order). */
static inline const one_sched_wv_row* one_sched_wv_row_for(int P) {
    int i;
    for (i = 0; i < (int) (sizeof(one_sched_wv_rows) / sizeof(one_sched_wv_rows[0])); ++i)
        if (P >= one_sched_wv_rows[i].sessions_min) return &one_sched_wv_rows[i];
    return NULL;
}
typedef struct { int active; int reading; double t_start; double t_ready; int started; } one_sched_wv_slot;   /* t_start: arrival of the request; t_ready: the time its read ended; started: 1 when a chunk of its read already ran */
enum { ONE_SCHED_WV_WRITE = 0, ONE_SCHED_WV_READ = 1 };
/* The decision of one turn. now, t_join, b_read: seconds. WRITE: run[i] = 1 for the slots that step this turn (the other active slots wait one turn).
 * READ: *read_slot = the oldest reading slot (the other slots wait one turn, as in the parent). Not all-zero run on WRITE unless no slot is active.
 *  - FIX 1 (1 Dec 2026, round 1 of ink-ms-wave-2): a read that has started goes on (the oldest started reader: READ). The parent read is atomic: all chunks
 *    run back to back. Without this rule each chunk was a new decision and a read of 4 chunks waited up to B between its chunks (rd_wall 6165 ms against 1264 ms).
 *  - no reading slot: WRITE with all writers.
 *  - a writer is ACTIVE when no reader waits, or when it has been ready for t_join seconds or more. A ready writer inside t_join is JOINING.
 *  - readers and no active writer: READ (the joining writers wait for the wave).
 *  - readers and active writers: READ only when the oldest reader waited more than b_read seconds; else WRITE (the reader waits). */
static inline int one_sched_wv_decide(const one_sched_wv_slot* s, int P, double now, double t_join, double b_read, int* read_slot, unsigned char* run) {
    int i, r = -1, n_read = 0, n_run = 0, rs = -1;
    memset(run, 0, (size_t) P);
    for (i = 0; i < P; ++i)
        if (s[i].active && s[i].reading && s[i].started && (rs < 0 || s[i].t_start < s[rs].t_start)) rs = i;
    if (rs >= 0) { if (read_slot != NULL) *read_slot = rs; return ONE_SCHED_WV_READ; }
    for (i = 0; i < P; ++i) {
        if (!s[i].active || !s[i].reading) continue;
        ++n_read;
        if (r < 0 || s[i].t_start < s[r].t_start) r = i;
    }
    for (i = 0; i < P; ++i) {
        if (!s[i].active || s[i].reading) continue;
        if (n_read == 0 || now - s[i].t_ready >= t_join) { run[i] = 1; ++n_run; }
    }
    if (n_read == 0) return ONE_SCHED_WV_WRITE;
    if (n_run == 0 || now - s[r].t_start > b_read) { memset(run, 0, (size_t) P); if (read_slot != NULL) *read_slot = r; return ONE_SCHED_WV_READ; }
    return ONE_SCHED_WV_WRITE;
}
/* ---- (7) one/p1-ink8b: the park of the other slots in a read step (FABLE-PLAN-2040.md 16.20). ASD-STE100. ----
 * Parent (and forest, wave, ser, interleave, unset): a read step runs ONE slot; every other active slot is parked for the step (ink_serve.h block 1b).
 * Row wavefront (RD5): the writers stay active in the read step, so the step budget rule one_sched_wave_budget (chunk + decode rows) can merge one decode row
 * of each writer into the read chunk and the fixed part of the pass is paid one time. The read slot reads; a second reader is parked (one read a step).
 * policy: the resolved policy value. s[P]: the slots (active, reading). keep[P] is written: 1 = the slot stays active in this read step. Returns the count kept. */
static inline int one_sched_read_step_keep(int policy, const one_sched_slot* s, int P, int read_slot, unsigned char* keep) {
    int i, n = 0;
    memset(keep, 0, (size_t) P);
    for (i = 0; i < P; ++i) {
        if (!s[i].active) continue;
        if (i == read_slot || (policy == ONE_SCHED_WAVEFRONT && !s[i].reading)) { keep[i] = 1; ++n; }
    }
    return n;
}
/* ---- (8) U8b: the read floor a slot, oldest first (upstream Strata e473dc980, ink_serve.h hunk "A burst of prompts"). ASD-STE100. ----
 * Parent step: the read part of a step splits the budget evenly: per_slot = max(1, budget / n_reading). With 64 queued prompts that is 8 tokens a slot,
 * and a backend that runs one forward a slot pays every layer's weights for each of them.
 * Row admit (table value admit_min = m > 0): when per_slot < m, the step serves only max(1, budget / m) slots, the oldest request first; the others wait.
 * Row off (admit_min 0, or any other policy): the count is n_reading (the parent: every reading slot). Pure functions: no state, no clock. */
static inline int one_sched_admit_take(int admit_min, int budget, int n_reading) {
    int per_slot, n_take;
    if (admit_min <= 0 || n_reading <= 0 || budget <= 0) return n_reading;
    per_slot = budget / n_reading; if (per_slot < 1) per_slot = 1;
    if (per_slot >= admit_min) return n_reading;
    n_take = budget / admit_min; if (n_take < 1) n_take = 1;
    return n_take < n_reading ? n_take : n_reading;
}
/* The slots that the floor serves: idx[0..n) are the reading slots in slot order. The first n_take after a stable sort by t_start (the oldest request first;
 * a tie: the lower position) stay in idx[0..n_take). n_take >= n: no change. Returns n_take (cut to n). */
static inline int one_sched_admit_select(int* idx, int n, int n_take, const double* t_start) {
    int i, j;
    if (n_take >= n) return n;
    for (i = 1; i < n; ++i) {
        const int x = idx[i];
        for (j = i - 1; j >= 0 && t_start[idx[j]] > t_start[x]; --j) idx[j + 1] = idx[j];
        idx[j + 1] = x;
    }
    return n_take;
}
/* B11 (UB-RF, plan 19.12.2): the value of the floor override and the [ADMIT] trace line. Pure functions. ASD-STE100.
 * one_sched_admit_parse: v is the text of the override value (the override of the old Inkling2 prefill floor, N; 0 = the old split). Only decimal digits, at most 6.
 * Returns 1 and sets *out when the text is good. Returns 0 for a bad text (empty, sign, space, letter, too long): the caller exits 2. */
static inline int one_sched_admit_parse(const char* v, int* out) {
    int i, x = 0;
    if (v == NULL || v[0] == '\0') return 0;
    for (i = 0; v[i] != '\0'; ++i) {
        if (v[i] < '0' || v[i] > '9' || i >= 6) return 0;
        x = x * 10 + (v[i] - '0');
    }
    *out = x;
    return 1;
}
/* One [ADMIT] line, no newline. tp "RUN": the floor in force at the start. tp "FLOOR": a step that the floor cut (reading > served). */
static inline int one_sched_admit_line(char* buf, size_t n, const char* tp, int admit_min, int budget, int reading, int served) {
    const int per_slot = served > 0 ? (budget / served > 1 ? budget / served : 1) : 0;
    return snprintf(buf, n, "[ADMIT] {\"tp\":\"%s\",\"min\":%d,\"budget\":%d,\"reading\":%d,\"served\":%d,\"per_slot\":%d}", tp, admit_min, budget, reading, served, per_slot);
}
#ifdef __cplusplus
/* Shared by all units of the program (C++ inline: one object). The adapter sets wave at apply(); the runner sets chunk and rows at init. */
inline int& one_sched_wave_ref() { static int v = 0; return v; }
inline int& one_sched_run_chunk_ref() { static int v = 0; return v; }
inline int& one_sched_run_rows_ref() { static int v = 0; return v; }
#endif
#endif
