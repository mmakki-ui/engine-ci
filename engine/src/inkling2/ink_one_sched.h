// WP8d (FOLD-S1): STRATA_ONE_SCHED=parent (and ser, forest) turns on() true; the serve loop calls the core with the Inkling2 parent row (the preset of table()).
// ink_one_sched.h - WP8: the Inkling2 adapter of core/one_sched.hpp (consolidation, 29 Nov 2026). Owner: WP8.
// apply(): resolves the policy of STRATA_ONE_SCHED (ser / forest / interleave / auto) and sets the old switch names of the
// policy (INK_DPSSER, or INK_MSF + INK_MSFE2 + INK_MSF2) when the user did not set them. STRATA_ONE_SCHED unset: nothing is
// set and on() is false: the serve loop runs its parent lines. on() true: the serve loop calls the pure functions of the core.
// The hub calls apply() once, after the profile hook and before the backend. The old names are put in the CORE5 table
// (no OS env write) when the table is active; else setenv, because the readers then read the OS env.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../one/core/one_core.hpp"
#include "../one/core/one_params.hpp"
#include "../one/core/one_sched.hpp"

namespace ink_one_sched {

// U8b (FABLE-PLAN-2040 19.11, ruling 9, decision D1): THE POLICY TABLE OF THIS MODEL. The core (one_sched.hpp) holds no model name; every
// model column and branch of the old core is a row here. The values are the old core values (parent file one_sched.hpp rows 31-85, 107-141).
inline const one_sched_preset& preset() { static const one_sched_preset p = { "ink", 0, 0, 1, 1, 1 }; return p; }   // the parent read pick: the oldest reading slot, no gate (ink_serve.h base 881-886)
inline const one_sched_table& table() {
    static const one_sched_row rows[] = {
        { ONE_SCHED_SER, 0 }, { ONE_SCHED_FOREST, 0 }, { ONE_SCHED_INTERLEAVE, 0 }, { ONE_SCHED_PARENT, 0 },
        { ONE_SCHED_LCP, ONE_SCHED_F_PICK },
        { ONE_SCHED_WAVE, ONE_SCHED_F_PICK },
        { ONE_SCHED_WAVEFRONT, ONE_SCHED_F_PICK | ONE_SCHED_F_NOPARK },   // 10h: the mixed read step needs every session on a card slot (box ink-ms-mix-1.log:24)
        { ONE_SCHED_ADMIT, ONE_SCHED_F_PICK },                            // plan 19.9: the read floor a slot (upstream e473dc980); off unless STRATA_ONE_SCHED=admit
    };
    static const one_sched_exp exps[] = {   // the old switches that a policy sets (when unset)
        { ONE_SCHED_SER,        "INK_DPSSER",  "1" },
        { ONE_SCHED_FOREST,     "INK_MSF",     "1" }, { ONE_SCHED_FOREST, "INK_MSFE2", "1" }, { ONE_SCHED_FOREST, "INK_MSF2", "1" },
        { ONE_SCHED_WAVE,       "INK_MSF",     "1" }, { ONE_SCHED_WAVE,   "INK_MSFE2", "1" }, { ONE_SCHED_WAVE,   "INK_MSF2", "1" },   // one/p1-ink8: WAVE runs on the forest state
        { ONE_SCHED_INTERLEAVE, "INK_MSF",     "1" }, { ONE_SCHED_INTERLEAVE, "INK_MSFE2", "1" }, { ONE_SCHED_INTERLEAVE, "INK_MSF2", "1" },   // one/ilv-s2: interleave needs the forest state
        { ONE_SCHED_INTERLEAVE, "INK_MSF2_KV", "0" },   // one/ilv-s2: FP16 KV = the class A value of ILV
    };
    static const one_sched_leg_row legs[] = {   // the order is the priority: INK_MSF wins over INK_DPSSER (ink_serve.h:796 runs the slices only when MSF is not active)
        { "INK_MSF", ONE_SCHED_FOREST, 0 }, { "INK_DPSSER", ONE_SCHED_SER, 0 },
    };
    static const one_sched_table t = {
        "ink", rows, (int) (sizeof(rows) / sizeof(rows[0])), exps, (int) (sizeof(exps) / sizeof(exps[0])), legs, (int) (sizeof(legs) / sizeof(legs[0])),
        &preset(),
        /*auto_ilv*/ 0,        // one/ilv-s2 (ruling 78 item 3): auto does not pick interleave here; a GAIN record of the S2 leg changes this value to 1
        /*auto_ser*/ 1, /*ilv_on_forest*/ 1,
        /*lcp_thr*/ 0.10,      // the default of llama.cpp slot_prompt_similarity
        /*admit_min*/ 128      // upstream CUDA value of min_prefill_tokens_per_slot (e473dc980)
    };
    return t;
}

inline const char* get(const char* k) { return strata_one_params_active() ? strata_one_params_get(k) : strata_one_env(k); }
inline int flag(const char* k) { const char* v = get(k); return v != nullptr && std::strcmp(v, "1") == 0; }
inline bool& on_ref() { static bool v = false; return v; }
inline bool on() { return on_ref(); }
inline bool& lcp_ref() { static bool v = false; return v; }
inline bool lcp_on() { return lcp_ref(); }   // WP8d: STRATA_ONE_SCHED=lcp
inline bool& group1_ref() { static bool v = false; return v; }   // one/ilv-s2: STRATA_ONE_SCHED=interleave (G = 1)
inline bool group1() { return group1_ref(); }
inline int& policy_ref() { static int v = ONE_SCHED_PARENT; return v; }   // U8b: the resolved policy value
inline bool& admit_ref() { static bool v = false; return v; }   // U8b: STRATA_ONE_SCHED=admit
inline int& admit_val_ref() { static int v = 0; return v; }   // B11: the floor value in force (the table value, or the override of STRATA_INK_PREFILL_MIN_SLOT)
inline int admit_min() { return admit_ref() ? admit_val_ref() : 0; }   // the read floor a slot (0 = off = the parent split)
inline bool& wave_ref() { static bool v = false; return v; }   // one/p1-ink8: STRATA_ONE_SCHED=wave
inline bool wave_on() { return wave_ref(); }
inline int& last_lead_ref() { static int v = -1; return v; }   // one/ilv-s2: the slot of the last turn (-1: none)

// f: the facts (pair.cpu_lane, m.drafter.tree for auto); nullptr: auto sees no lane and no tree. false: a fault (exit 2).
inline bool apply(const strata_one_facts* f = nullptr) {
    const char* sw = get("STRATA_ONE_SCHED");
    if (sw == nullptr || *sw == '\0') return true;   // off = the parent path
    one_sched_legacy lg;
    std::memset(&lg, 0, sizeof(lg));
    one_sched_leg_read(&table(), get, &lg);
    one_sched_res r;
    one_sched_resolve(&table(), sw, &lg, f != nullptr ? strata_one_fact_num(f, "pair.cpu_lane", 0) : 0,
                      f != nullptr ? strata_one_fact_num(f, "m.drafter.tree", 0) : 0, &r);
    if (r.fault) { strata_one_fault(stderr, "STRATA_ONE_SCHED", r.why); return false; }
    // SW2 (B11 minor 2): the override is checked before any state, env or params row is written; a bad text leaves the state as it was
    int admit_v = table().admit_min;
    if (r.policy == ONE_SCHED_ADMIT) {
        const char* ov = get("STRATA_INK_PREFILL_MIN_SLOT");
        if (ov != nullptr && *ov != 0 && !one_sched_admit_parse(ov, &admit_v)) { strata_one_fault(stderr, "STRATA_INK_PREFILL_MIN_SLOT", "not a whole number from 0 to 999999"); return false; }
    }
    for (int i = 0; i < table().nexps; ++i) {
        const one_sched_exp& e = table().exps[i];
        if (e.policy != r.policy) continue;
        if (strata_one_params_active()) {
            if (!strata_op_table_has(strata_op_global(), e.name)) strata_op_table_put(strata_op_global(), e.name, e.val, 1, 'A', "sched");
        } else if (std::getenv(e.name) == nullptr) {
            setenv(e.name, e.val, 0);
        }
    }
    strata_one_state_group_via("sched");   // U-B3a-2 (B0-09)
    strata_one_state_str("sched", "policy", one_sched_name(r.policy));
    strata_one_state_str("sched", "src", r.from_user ? "switch" : "auto");
    on_ref() = true;
    policy_ref() = r.policy;
    admit_ref() = r.policy == ONE_SCHED_ADMIT;
    if (admit_ref()) {   // B11 (UB-RF): the value = the table value; STRATA_INK_PREFILL_MIN_SLOT=N (the upstream name) overrides it, 0 = the old split; a bad text exits 2
        const int v = admit_v;
        admit_val_ref() = v;
        char ln[160]; one_sched_admit_line(ln, sizeof(ln), "RUN", v, 0, 0, 0); std::fprintf(stderr, "%s\n", ln);
    }
    lcp_ref() = r.policy == ONE_SCHED_LCP;
    one_sched_wave_ref() = r.policy == ONE_SCHED_WAVEFRONT ? 1 : 0;   // one/para-o9: the row wavefront (read by the runner init and the serve loop)
    wave_ref() = r.policy == ONE_SCHED_WAVE;   // one/p1-ink8: the WAVE decision runs in block 1b of the serve loop
    group1_ref() = r.policy == ONE_SCHED_INTERLEAVE;   // one/ilv-s2: the reader of block 1b (ink_serve.h) runs only with this flag
    return true;
}

// U8b (10h): the start rule of the serve loop. sessions = P; resident = the card slots that hold a session (P when nothing is parked).
// A policy with the table flag NOPARK (wavefront) and parked sessions: one fault line; false = the engine stops with exit 2 (MERGED-REVIEW ruling 6).
inline bool start_check(int sessions, int resident) {
    char why[200];
    if (!one_sched_start_check(&table(), policy_ref(), sessions, resident, why, sizeof(why))) return true;
    strata_one_fault(stderr, "STRATA_ONE_SCHED", why);
    return false;
}

// The slots of the serve loop as the core sees them. resident: 1 (the caller sets it from the backend where it matters).
template <class Reqs>
inline std::vector<one_sched_slot> slots(const Reqs& reqs, int P) {
    std::vector<one_sched_slot> v(static_cast<size_t>(P));
    for (int s = 0; s < P; ++s) {
        v[static_cast<size_t>(s)].active = reqs[static_cast<size_t>(s)].active ? 1 : 0;
        v[static_cast<size_t>(s)].reading = reqs[static_cast<size_t>(s)].prefill_pos < reqs[static_cast<size_t>(s)].prompt_len ? 1 : 0;
        v[static_cast<size_t>(s)].resident = 1;
        v[static_cast<size_t>(s)].t_start = reqs[static_cast<size_t>(s)].t_start;
    }
    return v;
}

// one/p1-ink8 WAVE: the row for P slots (core table one_sched_wv_rows) and the data override. STRATA_ONE_WAVE_T_MS / STRATA_ONE_WAVE_B_MS (whole ms)
// replace T and B of the row (a leg grid; unset = the row). A bad value is ignored with one line. nullptr: P < 2, no row, the parent order.
struct WaveParams { double t_join; double b_read; int k; };
inline const WaveParams* wave_params(int P) {
    static WaveParams w{};
    static int done_for = -1;
    if (done_for == P) return w.k > 0 ? &w : nullptr;
    done_for = P; w = WaveParams{0.0, 0.0, 0};
    const one_sched_wv_row* row = one_sched_wv_row_for(P);
    if (row == nullptr) return nullptr;
    w.t_join = row->t_join; w.b_read = row->b_read; w.k = row->k;
    const char* t = get("STRATA_ONE_WAVE_T_MS");
    const char* b = get("STRATA_ONE_WAVE_B_MS");
    char* end = nullptr;
    if (t != nullptr && *t != '\0') {
        const long v = std::strtol(t, &end, 10);
        if (end != t && *end == '\0' && v >= 0 && v <= 600000) w.t_join = v / 1000.0;
        else std::fprintf(stderr, "[one-sched] STRATA_ONE_WAVE_T_MS=%s ignored (whole ms 0..600000)\n", t);
    }
    if (b != nullptr && *b != '\0') {
        const long v = std::strtol(b, &end, 10);
        if (end != b && *end == '\0' && v >= 0 && v <= 600000) w.b_read = v / 1000.0;
        else std::fprintf(stderr, "[one-sched] STRATA_ONE_WAVE_B_MS=%s ignored (whole ms 0..600000)\n", b);
    }
    std::fprintf(stderr, "[one-sched] {\"tp\":\"WAVE\",\"slots\":%d,\"K\":%d,\"T_ms\":%.0f,\"B_ms\":%.0f}\n", P, w.k, w.t_join * 1000.0, w.b_read * 1000.0);
    return &w;
}
// The ready time of a writer: the first turn in which the WAVE decision sees the request as a writer (keyed by its t_start).
inline std::vector<double>& wave_seen_ref() { static std::vector<double> v; return v; }
inline std::vector<double>& wave_ready_ref() { static std::vector<double> v; return v; }
inline std::vector<double>& wave_started_ref() { static std::vector<double> v; return v; }   // Fix 1: t_start of the request whose read has started (-1: none)
// reqs: the slots (active, prefill_pos, prompt_len, t_start). Returns ONE_SCHED_WV_READ (*read_slot = the slot) or ONE_SCHED_WV_WRITE (run[s] = 1: the slots that step).
// No row (P < 2): WRITE with every active writer = the parent path is not changed (the caller calls this only with n_active > 1).
template <class Reqs>
inline int wave_decide(const Reqs& reqs, int P, double now, int* read_slot, std::vector<unsigned char>& run) {
    std::vector<double>& seen = wave_seen_ref();
    std::vector<double>& ready = wave_ready_ref();
    std::vector<double>& started = wave_started_ref();
    if (seen.size() != static_cast<size_t>(P)) { seen.assign(static_cast<size_t>(P), -1.0); ready.assign(static_cast<size_t>(P), 0.0); started.assign(static_cast<size_t>(P), -1.0); }
    const WaveParams* w = wave_params(P);
    std::vector<one_sched_wv_slot> sl(static_cast<size_t>(P));
    for (int s = 0; s < P; ++s) {
        const auto& q = reqs[static_cast<size_t>(s)];
        one_sched_wv_slot& x = sl[static_cast<size_t>(s)];
        x.active = q.active ? 1 : 0;
        x.reading = q.prefill_pos < q.prompt_len ? 1 : 0;
        x.t_start = q.t_start;
        x.started = (started[static_cast<size_t>(s)] == q.t_start) ? 1 : 0;
        if (q.active && !x.reading && seen[static_cast<size_t>(s)] != q.t_start) { seen[static_cast<size_t>(s)] = q.t_start; ready[static_cast<size_t>(s)] = now; }
        x.t_ready = ready[static_cast<size_t>(s)];
    }
    run.assign(static_cast<size_t>(P), 0);
    if (w == nullptr) { for (int s = 0; s < P; ++s) run[static_cast<size_t>(s)] = (sl[static_cast<size_t>(s)].active && !sl[static_cast<size_t>(s)].reading) ? 1 : 0; return ONE_SCHED_WV_WRITE; }
    const int d = one_sched_wv_decide(sl.data(), P, now, w->t_join, w->b_read, read_slot, run.data());
    if (d == ONE_SCHED_WV_READ && read_slot != nullptr && *read_slot >= 0 && *read_slot < P) started[static_cast<size_t>(*read_slot)] = sl[static_cast<size_t>(*read_slot)].t_start;   // Fix 1: this read goes on
    return d;
}

// one/ilv-s2: the lead of this turn = the ser rule with a slice of 1 step (core one_sched_next_lead): the next active slot after the
// last lead in slot order, else the oldest active slot. -1: none active. It stores the lead for the next turn.
template <class Reqs>
inline int ilv_lead(const Reqs& reqs, int P) {
    const std::vector<one_sched_slot> sl = slots(reqs, P);
    int& last = last_lead_ref();
    const int lead = one_sched_next_lead(sl.data(), P, last, (last >= 0 && last < P) ? 1 : 0);
    if (lead >= 0) last = lead;
    return lead;
}
// one/ilv-s2 (ruling 78 item 2): G is no switch; it is written in the RUN record, one time (the leg stop rule reads it). 1: written now.
inline int run_record(FILE* o, int K) {
    static bool said = false;
    if (said || o == nullptr) return 0;
    said = true;
    std::fprintf(o, "[one-sched] {\"tp\":\"RUN\",\"policy\":\"interleave\",\"G\":1,\"K\":%d}\n", K);
    return 1;
}

}  // namespace ink_one_sched
