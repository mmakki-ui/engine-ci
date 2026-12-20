/* opt/one_chain.hpp - E2 unit CHAIN: the one chain drafter of the ONE ENGINE. ASD-STE100.
 * Host code only. C++17. Holds no engine type, no model name, no model constant, no PC constant (STANDING-RULES 7).
 * Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 2 row CHAIN and section 6 row CHAIN.
 * Ruling that binds this form: desk/qwen4/plan/rulings/ESC-PORT-HOLES.md section 2.3 (unit CHAIN-FIX).
 *
 * WHAT IS HERE. The MTP chain loop and its depth rule, lifted from engine/src/qwen4/qwen4_mtp.cuh (commit bb3fd89, lines 94-182 depth rule;
 * 337-420 config, open, live depth, slots; 450-506 the chain loop; 547-554 and 613-660 the port glue; 558-567 the counters; 583-595 refuse and at()).
 * Each lifted body keeps its behavior, with these changes and no other:
 *   1 The model math of the chain loop (first_rows, line 477, and run_batch, line 487) is ONE call of the family port: strata_family.chain_head (core/one_family.hpp).
 *     The chain holds a strata_family pointer. It has no call table of its own. The rows of step 1, the tap window and the length of the head KV stay in the family.
 *     The chain calls the 3 chain calls of the port (chain_head, chain_observe, chain_catch_up; a family gives all 3 or none: strata_fam_chain_valid) and no other call of the family.
 *     The family clears its own tap state in its required calls (slot reset, restore, commit).
 *   2 The family literal "qwen4" and the kind literal "mtp-q4" are the cfg values `engine` and `kind` (data rows of the family and of the kind row).
 *   3 The dims of the family (TrunkDims) are the two cfg numbers rows_default and per_tok_default.
 *   4 The commit is NOT here. Page section 2, rule 1: ONE owner of the commit and of the KV room (core/one_session_mem.hpp). The loop calls family.commit, then
 *     drafter.result. `result` here moves the chain slot only. The lifted lines 601 and 602 (commit_.commit, pool_.rewind) are not lifted. The chain writes no room call.
 *   5 The live depth is the core function strata_dr_resolve_nodes_live (core/one_drafter.hpp). No second copy and no pointer to it is here.
 *   6 The tap window rules of observe (qwen4_mtp.cuh:435 and :441) are 3 calls in a fixed order: the gap rule, the observe, the prefill rule.
 * The core parts that this file calls: the family port (core/one_family.hpp), the drafter port and its tree (core/one_drafter.hpp: strata_drafter, strata_dr_tree),
 * the kind rows (strata_dr_kind_find), the live depth (strata_dr_resolve_nodes_live), the plain-step rule (strata_dr_rule_plain, strata_dr_rule_state), the cut rule
 * (strata_dr_cut), the target fit (strata_dr_fit_target), the records (strata_dr_rec_open, _refused, _run) and the STATE writer (core/one_state.hpp).
 */
#ifndef STRATA_ONE_CHAIN_HPP
#define STRATA_ONE_CHAIN_HPP

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "one_drafter_batch.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "../core/one_calib.hpp"
#include "../core/one_drafter.hpp"
#include "../core/one_family.hpp"
#include "../core/one_state.hpp"

namespace one_chain {

/* ===================================================================== (1) the depth rule (lifted from qwen4_mtp.cuh:94-182) ================================== */
/* The cost and survival rows (all data; a row that is absent is 0 / not given). pair.mtp.alpha_k: the chance that draft token k is accepted when the k - 1 before it were (k = 1 .. N). */
struct cost {
    double draft_fixed_us = 0, draft_step_us = 0, verify_fixed_us = 0, verify_node_us = 0;
    std::vector<double> alpha = {0.0, 0.0, 0.0, 0.0};
    int n_alpha = 0;    /* the alphas given: alpha_1 .. alpha_n_alpha (they must be a prefix) */
    /* The cut needs the verify row cost and the step cost and at least one alpha; else the depth of the profile row stands (no cost cut). */
    bool known() const { return verify_node_us > 0.0 && draft_step_us > 0.0 && n_alpha >= 1; }
};

inline bool fact_num(const strata_oc_facts* f, const char* key, double lo, double hi, double* out, bool* present, std::string* why) {
    *present = false;
    *out = 0.0;
    if (f == nullptr || strata_oc_get(f, key) == nullptr) return true;
    double v = 0.0;
    if (!strata_oc_get_dbl(f, key, &v) || v < lo || v > hi) {
        if (why) *why = std::string("the fact ") + key + " is \"" + strata_oc_get(f, key) + "\", not a number in " + std::to_string(lo) + " .. " + std::to_string(hi);
        return false;
    }
    *present = true;
    *out = v;
    return true;
}

inline bool cost_from_facts(const strata_oc_facts* f, cost* c, std::string* why) {
    *c = cost();
    bool p = false;
    if (!fact_num(f, "pair.draft.fixed_us", 0.0, 1e9, &c->draft_fixed_us, &p, why) || !fact_num(f, "pair.verify.fixed_us", 0.0, 1e9, &c->verify_fixed_us, &p, why) ||
        !fact_num(f, "pair.verify.node_us", 0.0, 1e9, &c->verify_node_us, &p, why) || !fact_num(f, "pair.mtp.draft_step_us", 0.0, 1e9, &c->draft_step_us, &p, why))
        return false;
    c->alpha.clear();
    char key[64];
    for (int k = 1; ; ++k) {
        std::snprintf(key, sizeof key, "pair.mtp.alpha_%d", k);
        double a = 0.0;
        bool present = false;
        if (!fact_num(f, key, 0.0, 1.0, &a, &present, why)) return false;
        if (!present) break;
        c->alpha.push_back(a);
        ++c->n_alpha;
    }
    if (f != nullptr) {   /* a gap (alpha_3 without alpha_2) is a fault */
        for (int i = 0; i < f->n; ++i) {
            if (strncmp(f->a[i].k, "pair.mtp.alpha_", 15) == 0) {
                char* end = nullptr;
                const long k = strtol(f->a[i].k + 15, &end, 10);
                if (end != f->a[i].k + 15 && *end == '\0' && k > c->n_alpha) {
                    if (why) *why = std::string("the fact ") + f->a[i].k + " is given, but pair.mtp.alpha_" + std::to_string(c->n_alpha + 1) + " is not";
                    return false;
                }
            }
        }
    }
    return true;
}

/* The chance that the first k draft tokens are all accepted (the survival, 0 .. 1): the product of alpha_1 .. alpha_k. Beyond the last given alpha the last one stands (no number is made up). */
inline double joint(const cost& c, int k) {
    double j = 1.0;
    for (int i = 1; i <= k; ++i) j *= c.n_alpha > 0 ? c.alpha[std::min(i, c.n_alpha) - 1] : 0.0;
    return j;
}

/* The score of chain node d (strata_dr_tree::score). The core ranks a tree by it: strata_dr_cut with chain_only keeps the best path by the sum of the scores (ties: first node), in
 * propose below and again in the serve loop (core/one_serve_draft.hpp round).
 *   No alpha row: there is no estimate of the survival. Every node scores 1.0, as the lookup port does when it has no estimate (core/one_lookup.hpp, propose). A score of 0 would say that no
 *   draft token is ever accepted: the cut would keep the root only and propose would give 0 nodes in every round (reviews/BOX-Q4ROWS-r0.md section 7.2). No number is made up: q4-calib-1
 *   measures the alpha rows later. The depth of the profile row stands (best_depth).
 *   Alpha rows given: the joint survival, with a floor above 0 (the form of opt/one_dspark.hpp chain()), so that a measured joint of 0 does not end the chain that the depth rule chose. */
inline float node_score(const cost& c, int d) {
    if (c.n_alpha == 0) return 1.0f;
    return std::max(static_cast<float>(joint(c, d)), 1e-6f);
}

/* The depth d in 0 .. d_max that gives the most tokens a microsecond: rate(d) = (1 + sum_{k <= d} joint_k) / (draft_fixed + d x step + verify_fixed + node x (1 + d)); d = 0 has no draft cost.
 * The rule of strata_dr_cut (one_drafter.hpp) with a draft cost that grows with the depth. A tie goes to the lower depth. Without a known cost it is d_max (the profile row stands). */
inline int best_depth(const cost& c, int d_max) {
    if (d_max <= 0 || !c.known()) return d_max < 0 ? 0 : d_max;
    int best = 0;
    double best_rate = 1.0 / (c.verify_fixed_us + c.verify_node_us);
    double surv = 0.0;
    for (int d = 1; d <= d_max; ++d) {
        surv += joint(c, d);
        const double rate = (1.0 + surv) / (c.draft_fixed_us + d * c.draft_step_us + c.verify_fixed_us + c.verify_node_us * (1.0 + d));
        if (rate > best_rate * (1.0 + 1e-12)) { best_rate = rate; best = d; }
    }
    return best;
}

/* The most depth that the card room and the row caps allow: d_fit = min(rows, window, room).
 *   rows:   S = 1: m.reserve.m_solo rows (= 1 + max_depth); S > 1: m.reserve.m_forest_cap rows shared by the S slots, floor(m_forest_cap / S) for each slot. An absent row is rows_default (the loaded cap of the family).
 *   window: one slot's verify window holds at most window_cap rows: 1 + d <= window_cap.
 *   room:   the verify scratch of S x (1 + d) rows: S x (1 + d) x per_tok bytes <= room_b; per_tok = m.reserve.verify_tok_kib x 1024 when the row is given, else per_tok_default (the family computes it from its dims).
 *           room_b < 0: the room is not known, no clamp.
 * -1: a row is not valid (`why`). */
inline int d_fit(const strata_oc_facts* f, int64_t rows_default, int64_t per_tok_default, int S, int64_t room_b, int window_cap, std::string* why) {
    if (S < 1) { if (why) *why = "S is below 1"; return -1; }
    double solo = (double) rows_default, forest = (double) rows_default, kib = 0.0;
    bool p = false;
    if (!fact_num(f, "m.reserve.m_solo", 1.0, 4096.0, &solo, &p, why)) return -1;
    if (!p) solo = (double) rows_default;
    if (!fact_num(f, "m.reserve.m_forest_cap", 1.0, 4096.0, &forest, &p, why)) return -1;
    if (!p) forest = (double) rows_default;
    if (!fact_num(f, "m.reserve.verify_tok_kib", 0.0, 1048576.0, &kib, &p, why)) return -1;
    const int64_t rows = S == 1 ? (int64_t) solo : (int64_t) forest / S;
    int64_t dd = std::max<int64_t>(0, rows - 1);
    dd = std::min<int64_t>(dd, std::max(0, window_cap - 1));
    if (room_b >= 0) {
        const int64_t per_tok = kib > 0.0 ? (int64_t) (kib * 1024.0) : per_tok_default;
        const int64_t fit_rows = per_tok > 0 ? room_b / ((int64_t) S * per_tok) : 0;
        dd = std::min<int64_t>(dd, std::max<int64_t>(0, fit_rows - 1));
    }
    return (int) dd;
}

/* The chain fields of one slot. */
struct slot_state {
    bool open = false;
    int64_t anchor_pos = 0;
    int32_t anchor_tok = 0;
    int depth = 0;
    bool proposed = false;                 /* set by propose, cleared by result: the rows that observe gets are a verify window (true) or plain rows (false) */
};

/* The texts engine, kind and profile_path are pointers. The chain copies them in its constructor (it keeps its own std::string for each): the caller may end the owner of a text after the
 * constructor (one_main.cpp keeps the kind in a local std::string of the block that makes the chain, and the chain lives on). */
struct cfg {
    int max_slots = 0;
    int win_cap = 0;                       /* the most rows of one slot's verify window; 1 + depth <= win_cap */
    const char* profile_path = nullptr;    /* STRATA_ONE_PROFILE: the file with the SET|STRATA_ONE_DRAFT_NODES rows */
    const char* engine = "";               /* the family name in the records and in STATE (data of the family) */
    const char* kind = "";                 /* the KIND row of the drafter (data: the row mtp-q4 for the Qwen4 pilot) */
    int64_t rows_default = 0;              /* the loaded cap of verify rows (used when the row m.reserve.m_solo or m_forest_cap is absent) */
    int64_t per_tok_default = 0;           /* the bytes of verify scratch for one row (used when the row m.reserve.verify_tok_kib is absent) */
};

/* ===================================================================== (2) the chain object ===================================================================== */
class chain {
public:
    /* f: the family port (core/one_family.hpp) with the 3 chain calls. facts: the facts of the run (m.*, pair.*, pc.*). The objects must outlive the chain. */
    chain(strata_family* f, strata_oc_facts* facts, const cfg& c, FILE* log)
        : f_(f), facts_(facts), cfg_(c), engine_s_(c.engine != nullptr ? c.engine : ""), kind_s_(c.kind != nullptr ? c.kind : ""), profile_s_(c.profile_path != nullptr ? c.profile_path : ""),
          log_(log != nullptr ? log : stderr), sl_((size_t) std::max(0, c.max_slots)) {
        cfg_.engine = engine_s_.c_str();   /* the texts of cfg_ are the chain's own: cfg_ points into these strings, so the chain is not copied */
        cfg_.kind = kind_s_.c_str();
        cfg_.profile_path = c.profile_path != nullptr ? profile_s_.c_str() : nullptr;
        memset(&needs_, 0, sizeof needs_);
        memset(&base_, 0, sizeof base_);
        memset(&batch_base_, 0, sizeof batch_base_);
    }
    chain(const chain&) = delete;
    chain& operator=(const chain&) = delete;

    /* ---- open: the drafter kind, the needs, the record ----------------------------------------------------------------------------------------------- */
    /* 0: ok. -1: refused (one [one-drafter] REFUSED record and one [one-fault] line; the caller exits 2).
     * fam_needs: the needs that the family knows (taps, widths, KV bytes of a position, card bytes, vocab, hidden). family_refuse: a reason of the family (its dims do not fit), or null. */
    int open(const strata_dr_needs& fam_needs, const char* family_refuse) {
        std::string why;
        const strata_dr_kind* k = strata_dr_kind_find(cfg_.kind);
        if (k == nullptr) return refuse((std::string("no KIND row for ") + cfg_.kind + " (the alias data file, STRATA_ONE_ALIAS)").c_str());
        if (!k->supported) return refuse(k->refuse_why != nullptr && k->refuse_why[0] != '\0' ? k->refuse_why : "the KIND row says the kind is not supported");
        if (strata_fam_chain_valid(f_) == 0) return refuse("the family gives not all 3 chain calls (chain_head, chain_observe, chain_catch_up: all 3 or none)");
        if (family_refuse != nullptr) return refuse(family_refuse);
        if (cfg_.max_slots < 1 || cfg_.win_cap < 2) return refuse("max_slots < 1 or win_cap < 2 (a window needs the anchor and one draft token)");
        if (cost_from_facts(facts_, &cost_, &why) == false) return refuse(why.c_str());
        needs_ = fam_needs;
        needs_.per_slot_state = 1; needs_.forms = STRATA_DR_FORM_CHAIN; needs_.block = 0; needs_.sampled = 0;
        verify_exact_ = true;   /* the verify pass decides every token: the output equals the run without the drafter */
        opened_ = true;
        strata_one_state_group_via("drafter");   /* the STATE group of the drafter is written by the one core */
        strata_one_state_str("drafter", "engine", cfg_.engine);
        strata_one_state_str("drafter", "kind", cfg_.kind);
        strata_one_state_num("drafter", "active", 1);
        strata_dr_rec_open(log_, cfg_.engine, cfg_.kind, "", &needs_, "chain", live_nodes_, verify_exact_ ? 1 : 0);
        return 0;
    }
    const strata_dr_needs* needs() const { return &needs_; }
    const cost& cost_rows() const { return cost_; }

    /* ---- the live depth ------------------------------------------------------------------------------------------------------------------------------ */
    /* Called at load and at each change of (N, C): the reserve paths call it with the room they computed.
     * 0: live_nodes() is set. 1: no data and not strict: the engine limit stands (1 + d_fit). -1: a fault (exit 2). */
    int on_regime(int S_new, int64_t C_new, int64_t room_b) {
        std::string why;
        const int fit = d_fit(facts_, cfg_.rows_default, cfg_.per_tok_default, S_new, room_b, cfg_.win_cap, &why);
        if (fit < 0) { std::fprintf(log_, "[one-fault] one-drafter: %s: stop (exit 2)\n", why.c_str()); return -1; }
        d_fit_ = fit;
        int nodes = 0;
        const int rc = strata_dr_resolve_nodes_live(facts_, cfg_.profile_path, S_new, C_new, fit, &nodes, log_);
        if (rc < 0) return -1;
        live_nodes_ = rc == 0 ? nodes : 1 + fit;
        S_live_ = S_new;
        C_live_ = C_new;
        ++regime_changes_;
        return rc;
    }
    int live_nodes() const { return live_nodes_; }
    int d_fit_now() const { return d_fit_; }
    /* The chain depth of one slot at context position ctx_pos: 0 for a plain step (strata_dr_rule_plain), else the live depth, cut by the cost rule when STRATA_ONE_DRAFT_RULE is on. */
    int resolve_slot_depth(int slot, int64_t ctx_pos) const {
        (void) slot;
        int dd = live_nodes_ - 1;
        if (dd < 1) return 0;
        if (strata_dr_rule_plain((long long) ctx_pos)) return 0;
        if (strata_dr_rule_state()->on) dd = best_depth(cost_, dd);
        return dd;
    }

    /* ---- the slots ----------------------------------------------------------------------------------------------------------------------------------- */
    /* These 2 calls change the chain fields only. The loop clears the state of the family with the required calls of the port. */
    bool open_slot(int slot, std::string* why) {
        if (slot < 0 || slot >= (int) sl_.size()) return fail(why, "slot is out of range");
        sl_[(size_t) slot] = slot_state();
        sl_[(size_t) slot].open = true;
        return true;
    }
    void close_slot(int slot) {
        if (slot >= 0 && slot < (int) sl_.size()) sl_[(size_t) slot] = slot_state();
    }
    const slot_state* slot_at(int slot) const { return slot >= 0 && slot < (int) sl_.size() ? &sl_[(size_t) slot] : nullptr; }

    /* The tap rows of a verify window or of a prefill chunk: n rows at the positions p0 .. p0 + n - 1. The family keeps them for its next chain step. 3 calls, in this order
     * (ESC-PORT-HOLES section 2.3 item 5):
     *   1 the gap rule (qwen4_mtp.cuh:435): the chain is open and the position p0 is not a plain step: chain_catch_up(slot, p0) closes the gap of the head KV from the window that goes.
     *   2 chain_observe(slot, taps, p0, n): the family replaces the window.
     *   3 the prefill rule (qwen4_mtp.cuh:441): the rows are plain rows (no propose before them, or p0 is not the anchor position): chain_catch_up(slot, p0 + n).
     * A call that fails stops the order: the later calls do not run. */
    bool observe(int slot, const strata_dr_taps* taps, int64_t p0, int n, std::string* why) {
        slot_state* s = at(slot, why);
        if (s == nullptr) return false;
        if (n < 1) return fail(why, "observe: no rows");
        if (strata_fam_chain_valid(f_) == 0) return fail(why, "the family gives not all 3 chain calls");
        if (opened_ && !strata_dr_rule_plain((long long) p0) && f_->chain_catch_up(f_, slot, p0) != 0) return fail(why, "the family refused the catch-up rows");
        if (f_->chain_observe(f_, slot, taps, p0, n) != 0) return fail(why, "the family refused the tap rows");
        if ((!s->proposed || p0 != s->anchor_pos) && f_->chain_catch_up(f_, slot, p0 + n) != 0) return fail(why, "the family refused the catch-up rows");
        return true;
    }

    /* ---- the draft chain ----------------------------------------------------------------------------------------------------------------------------- */
    /* slots[i] (n_slots of them) with anchor token and position (anchor_tok[i], anchor_pos[i]); depth_per_slot[i] >= 0. trees[i]: the chain [tok_0 = anchor, d_1 .. d_depth]
     * (strata_dr_tree of cap >= 1 + depth; node i has parent i - 1, depth i, score = node_score: the joint survival, or 1.0 when no alpha row is given). Loops d = 1 .. D_max over the slots with depth >= d: the batch of step d is exactly those
     * slots (the batch shrinks as the depths differ). Returns false (nothing in the trees is valid; `why`): the room is short or the head failed. */
    bool draft_step(const int* slots, int n_slots, const int64_t* anchor_pos, const int32_t* anchor_tok, const int* depth_per_slot, strata_dr_tree* trees, std::string* why) {
        if (strata_fam_chain_valid(f_) == 0) return fail(why, "the family gives not all 3 chain calls");
        int d_max = 0;
        for (int i = 0; i < n_slots; ++i) {
            slot_state* s = at(slots[i], why);
            if (s == nullptr) return false;
            if (depth_per_slot[i] < 0 || depth_per_slot[i] + 1 > cfg_.win_cap) return fail(why, "depth " + std::to_string(depth_per_slot[i]) + " is not in 0 .. win_cap - 1");
            if (depth_per_slot[i] + 1 > trees[i].cap) return fail(why, "the tree of slot " + std::to_string(slots[i]) + " has no room for 1 + depth nodes");
            d_max = std::max(d_max, depth_per_slot[i]);
        }
        for (int i = 0; i < n_slots; ++i) {   /* the root of each chain (the room of the verify window is the loop's: the session memory of the core) */
            slot_state& s = sl_[(size_t) slots[i]];
            strata_dr_tree& t = trees[i];
            t.n = 1 + depth_per_slot[i];
            t.tok[0] = anchor_tok[i]; t.parent[0] = -1; t.depth[0] = 0; t.score[0] = 1.0f; t.src[0] = 0;
            s.anchor_pos = anchor_pos[i]; s.anchor_tok = anchor_tok[i]; s.depth = depth_per_slot[i];
        }
        std::vector<int> bs, who;
        std::vector<int64_t> bp;
        std::vector<int32_t> bt, nt;
        for (int dstep = 1; dstep <= d_max; ++dstep) {
            bs.clear(); who.clear(); bp.clear(); bt.clear();
            for (int i = 0; i < n_slots; ++i) {
                if (depth_per_slot[i] < dstep) continue;
                bs.push_back(slots[i]);
                bp.push_back(anchor_pos[i]);
                bt.push_back(trees[i].tok[dstep - 1]);   /* step 1: the anchor token (node 0); step d: the draft token of step d - 1 */
                who.push_back(i);
            }
            nt.assign(who.size(), 0);
            if (f_->chain_head(f_, bs.data(), bp.data(), bt.data(), (int) who.size(), dstep, nt.data()) != 0) return fail(why, "chain_head failed at step " + std::to_string(dstep));   /* the model math */
            ++batches_;
            batch_slots_ += (long long) who.size();
            for (size_t k = 0; k < who.size(); ++k) {
                const int i = who[k];
                strata_dr_tree& t = trees[i];
                t.tok[dstep] = nt[k]; t.parent[dstep] = (int16_t) (dstep - 1); t.depth[dstep] = (uint8_t) dstep;
                t.score[dstep] = node_score(cost_, dstep); t.src[dstep] = 0;
            }
        }
        for (int i = 0; i < n_slots; ++i) {
            nodes_ += trees[i].n;
            ++steps_;
        }
        return true;
    }

    /* ---- the port verbs of strata_drafter (core/one_drafter.hpp) --------------------------------------------------------------------------------------- */
    /*   open     the target fits the needs (vocab, hidden size, one tap). propose  the chain of the live depth after the anchor token: the node count (n >= 2), or 0 for no draft (a plain step, or the
     *   slot has no room: the reason is a [one-drafter] line). observe  the tap rows of the window (taps->ptrs[0], n rows of tap_width floats). result  the emitted nodes (path[0] = the anchor,
     *   then the accepted drafts; n_emit = 1 + j): the chain slot moves; the commit of the family was done by the loop before. reset  the slot starts again. save / restore: -1. */
    strata_drafter* port() {
        memset(&base_, 0, sizeof base_);
        base_.needs = &needs_;
        base_.open = &cb_open; base_.propose = &cb_propose; base_.observe = &cb_observe; base_.result = &cb_result; base_.reset = &cb_reset;
        base_.save = &cb_save; base_.restore = &cb_restore; base_.close = &cb_close;
        base_.self = this;
        return &base_;
    }

    // Batched drafter port: runs multi-slot chain_head in lockstep via draft_step.
    strata_drafter_batch* batch() {
        memset(&batch_base_, 0, sizeof batch_base_);
        batch_base_.base = port();
        batch_base_.max_batch = cfg_.max_slots;
        batch_base_.propose_batch = &cb_propose_batch;
        return &batch_base_;
    }

    long long steps() const { return steps_; }
    long long nodes() const { return nodes_; }
    long long emitted() const { return emitted_; }
    long long batches() const { return batches_; }
    long long batch_slots() const { return batch_slots_; }
    long long regime_changes() const { return regime_changes_; }
    int64_t anchor_pos(int slot) const { return sl_[(size_t) slot].anchor_pos; }
    int32_t anchor_tok(int slot) const { return sl_[(size_t) slot].anchor_tok; }
    void rec_run(long long fallback) const { strata_dr_rec_run(log_, cfg_.engine, cfg_.kind, steps_, nodes_, emitted_, fallback, verify_exact_ ? 1 : 0); }

    /* The chain side of the commit of a verify window: the slot keeps the first n_keep rows. The commit of the family and the rewind of the KV room are NOT here (one owner: the loop).
     * new_tok < 0: the verify token is not known here (the port verb result): the next propose gives it as the anchor.
     * win_nodes >= 0: node count of the verified tree t passed to result() (when merged with another drafter, t->n can exceed D + 1); -1: use the chain window D + 1. */
    bool keep_window(int slot, int n_keep, int32_t new_tok, std::string* why, int win_nodes = -1) {
        slot_state* sp = at(slot, why);
        if (sp == nullptr) return false;
        slot_state& s = *sp;
        const int D = s.depth;
        const int win = win_nodes >= 0 ? win_nodes : D + 1;
        if (n_keep < 1 || n_keep > win) return fail(why, "the commit keeps " + std::to_string(n_keep) + " rows of a window of " + std::to_string(win));
        const int64_t new_pos = s.anchor_pos + n_keep;
        s.anchor_pos = new_pos;
        if (new_tok >= 0) s.anchor_tok = new_tok;
        /* a round with no draft did not run the head: its KV is filled now from the window (no head), so that the KV stays contiguous when the depth rises again. A plain step of the
         * rule (long context on a hybrid card) does not: drafting stays off for the rest of the session, the context only grows. */
        if (opened_ && D == 0 && !strata_dr_rule_plain((long long) new_pos) && f_->chain_catch_up(f_, slot, new_pos) != 0) return fail(why, "the family refused the catch-up rows");
        return true;
    }

private:
    static bool fail(std::string* why, const std::string& s) { if (why) *why = s; return false; }
    int refuse(const char* why) {
        strata_dr_rec_refused(log_, cfg_.engine, cfg_.kind, "", why);
        strata_one_state_group_via("drafter");
        strata_one_state_num("drafter", "active", 0);
        strata_one_state_str("drafter", "why", why);
        std::fprintf(log_, "[one-fault] one-drafter: %s: stop (exit 2)\n", why);
        return -1;
    }
    slot_state* at(int slot, std::string* why) {
        if (slot < 0 || slot >= (int) sl_.size() || !sl_[(size_t) slot].open) { fail(why, "slot " + std::to_string(slot) + " is not open in the chain"); return nullptr; }
        return &sl_[(size_t) slot];
    }

    static chain* self_of(strata_drafter* d) { return static_cast<chain*>(d->self); }
    static int cb_open(strata_drafter* d, const strata_reader* file, const strata_dr_target* t, char* why, size_t nwhy) {
        (void) file;   /* the head is in the model file: no drafter file */
        return strata_dr_fit_target(self_of(d)->needs(), t, why, nwhy) == 0 ? 0 : -1;
    }
    static bool tree_ptrs_ok(const strata_dr_tree& t) {
        return t.cap >= 1 && t.tok != nullptr && t.parent != nullptr && t.depth != nullptr && t.score != nullptr && t.src != nullptr;
    }
    static int clamp_depth(const chain* p, int slot, int64_t anchor_pos, const strata_dr_budget* b, const strata_dr_tree& out) {
        int depth = p->resolve_slot_depth(slot, anchor_pos);
        if (b != nullptr && b->max_depth > 0) depth = std::min(depth, b->max_depth);
        if (b != nullptr && b->max_nodes > 0) depth = std::min(depth, b->max_nodes - 1);
        return std::max(0, std::min({depth, out.cap - 1, p->cfg_.win_cap - 1}));
    }
    static bool cut_unchanged(const chain* p, int slot, int depth, const strata_dr_budget* b, strata_dr_tree* out) {
        if (b == nullptr) return true;   /* the cut rule of the core: the chain keeps the budget (max_nodes, max_depth); the depth above already holds it, so the cut changes nothing */
        strata_dr_budget bud = *b;
        bud.chain_only = 1;
        if (strata_dr_cut(out, &bud) != 1 + depth) {
            std::fprintf(p->log_, "[one-drafter] FAULT: %s slot %d: the cut rule of the core changed the chain\n", p->cfg_.kind, slot);
            return false;
        }
        return true;
    }
    static int cb_propose(strata_drafter* d, int slot, int32_t anchor_tok, int64_t anchor_pos, const strata_dr_budget* b, strata_dr_tree* out) {
        chain* p = self_of(d);
        std::string why;
        if (out == nullptr || !tree_ptrs_ok(*out)) return 0;
        if (slot_state* ss = p->at(slot, &why)) ss->proposed = true;   /* a propose call starts a decode round of the slot */
        const int depth = clamp_depth(p, slot, anchor_pos, b, *out);
        if (!p->draft_step(&slot, 1, &anchor_pos, &anchor_tok, &depth, out, &why)) {
            std::fprintf(p->log_, "[one-drafter] FAULT: %s slot %d: %s\n", p->cfg_.kind, slot, why.c_str());
            return 0;
        }
        if (!cut_unchanged(p, slot, depth, b, out)) return 0;
        return depth >= 1 ? out->n : 0;
    }
    static int cb_propose_batch(strata_drafter* d, const strata_dr_req* reqs, int n, const strata_dr_budget* b, strata_dr_tree* out, int* ok) {
        chain* p = self_of(d);
        /* B1: one slot keeps the per-slot verb (cb_propose): the 1-slot base round and its FAULT line stay as in the old binary. */
        if (reqs == nullptr || out == nullptr || ok == nullptr || n < 2) return -1;
        std::vector<int> slots((size_t) n);
        std::vector<int64_t> apos((size_t) n);
        std::vector<int32_t> atok((size_t) n);
        std::vector<int> depths((size_t) n, 0);
        std::string why;
        for (int i = 0; i < n; ++i) {
            ok[i] = 0;
            if (!tree_ptrs_ok(out[i])) return -1;
            if (slot_state* ss = p->at(reqs[i].slot, &why)) ss->proposed = true;
            slots[(size_t) i] = reqs[i].slot;
            apos[(size_t) i] = reqs[i].anchor_pos;
            atok[(size_t) i] = reqs[i].anchor_tok;
            depths[(size_t) i] = clamp_depth(p, reqs[i].slot, reqs[i].anchor_pos, b, out[i]);
        }
        if (!p->draft_step(slots.data(), n, apos.data(), atok.data(), depths.data(), out, &why)) {
            /* The failed step can belong to any slot of the batch: the line names all of them. */
            std::string names;
            for (int i = 0; i < n; ++i) names += (i ? "," : "") + std::to_string(slots[(size_t) i]);
            std::fprintf(p->log_, "[one-drafter] FAULT: %s slots %s: %s (batch of %d)\n", p->cfg_.kind, names.c_str(), why.c_str(), n);
            return 0;
        }
        int cnt = 0;
        for (int i = 0; i < n; ++i) {
            if (depths[(size_t) i] >= 1 && !cut_unchanged(p, slots[(size_t) i], depths[(size_t) i], b, &out[i])) continue;
            if (depths[(size_t) i] >= 1 && out[i].n >= 1) { ok[i] = 1; ++cnt; }
        }
        return cnt;
    }
    static void cb_observe(strata_drafter* d, int slot, const strata_dr_taps* taps, int64_t p0, int n) {
        chain* p = self_of(d);
        std::string why;
        if (taps == nullptr || taps->ptrs == nullptr || taps->n_taps < 1 || taps->ptrs[0] == nullptr) { std::fprintf(p->log_, "[one-drafter] FAULT: %s observe: no tap\n", p->cfg_.kind); return; }
        if (!p->observe(slot, taps, p0, n, &why))
            std::fprintf(p->log_, "[one-drafter] FAULT: %s observe at %lld (%d rows): %s\n", p->cfg_.kind, (long long) p0, n, why.c_str());
    }
    static void cb_result(strata_drafter* d, int slot, const strata_dr_tree* t, const int* path, int n_emit) {
        chain* p = self_of(d);
        std::string why;
        if (slot_state* ss = p->at(slot, &why)) ss->proposed = false;   /* the round ends here, whatever the path */
        why.clear();
        if (path != nullptr) for (int i = 0; i < n_emit; ++i) if (path[i] != i) { std::fprintf(p->log_, "[one-drafter] FAULT: %s result: the path of a chain is the nodes 0, 1, 2, ...\n", p->cfg_.kind); return; }
        const int win_nodes = t != nullptr ? std::max(0, t->n) : -1;
        if (!p->keep_window(slot, n_emit, -1, &why, win_nodes)) { std::fprintf(p->log_, "[one-drafter] FAULT: %s result: %s\n", p->cfg_.kind, why.c_str()); return; }
        p->emitted_ += n_emit;
    }
    static void cb_reset(strata_drafter* d, int slot) { chain* p = self_of(d); p->close_slot(slot); std::string why; p->open_slot(slot, &why); }
    static int cb_save(strata_drafter*, int, int64_t, void*) { return -1; }
    static int cb_restore(strata_drafter*, int, int64_t, const void*) { return -1; }
    static void cb_close(strata_drafter* d) { self_of(d)->rec_run(0); }

    strata_family* f_;
    strata_oc_facts* facts_;
    cfg cfg_;
    std::string engine_s_, kind_s_, profile_s_;   /* the owners of the texts that cfg_ points to (the constructor sets the pointers) */
    FILE* log_;
    std::vector<slot_state> sl_;
    strata_dr_needs needs_;
    strata_drafter base_;
    strata_drafter_batch batch_base_;
    cost cost_;
    bool opened_ = false, verify_exact_ = true;
    int live_nodes_ = 1, d_fit_ = 0, S_live_ = 0;
    int64_t C_live_ = 0;
    long long steps_ = 0, nodes_ = 0, emitted_ = 0, batches_ = 0, batch_slots_ = 0, regime_changes_ = 0;
};

}  // namespace one_chain

#endif /* STRATA_ONE_CHAIN_HPP */
