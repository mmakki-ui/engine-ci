/* core/one_serve_draft.hpp - one/e2 unit S3 DRAFT: the drafter pass of the one serve loop. ASD-STE100.
 * Host code only (C++17). No model name, no PC value, no env read, no engine type. The family is the PORT struct of core/one_family.hpp.
 * Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 2 (part SERVE, rule 1) and section 6 (unit S3 DRAFT).
 * Rulings: desk/qwen4/plan/rulings/ESC-PORT-HOLES.md sections 2.1 (want_logits = 2, tok and finite), 2.2 and 2.3 (the chain calls, the order of a round).
 *
 * This file is the body of the hook LoopHooks::draft of core/one_serve.hpp. It lifts the draft part of the old loop (the old serve header at
 * commit bb8cce3), and calls the core parts. It holds no second copy of a scheduler, KV pool, graph, reserve, loader, lane, drafter port,
 * trace or state path. Each lifted body keeps its behavior, with the changes in the list below and no other.
 *
 *   run, the sole path    <- lines 1355-1358  the entry test of the fast path
 *   fused                 <- lines 1360-1427  2a: the fused greedy step (the port call fused_step); the accept loop is lines 1384-1420 (the body is fused_apply)
 *   fused_n               <- lines 1272-1359  2c: the fused forest step (the port call fused_forest, 2 or more slots); one call, then fused_apply for each row
 *   round                 <- lines 1422-1496  2b: propose, verify, accept, rollback; the verify pass is ONE family step (verify rows)
 *                            lines 1245-1352  the forest: the same round for 2 or more slots (one verify pass, rows of all slots)
 *   run, the degenerate   <- lines 1328-1351  fewer than 2 forest slots: the oldest slot runs alone, the others park
 *   accept                <- lines 1442-1486  the accept loop of one slot (verify_draft_logits, the stop tests, the T lines)
 * The core parts that this file calls: the PORT struct (step, commit, slot_reset, fused_step), the drafter port (propose, observe, result, reset),
 * strata_dr_propose_n (opt/one_drafter_batch.hpp), strata_dr_merge and strata_dr_cut (core/one_drafter.hpp), the core sampler (core/one_sample.hpp),
 * Step::finish, emit_token, is_stop, loop_hit, want_for (core/one_serve_step.hpp), one_sched_oldest (core/one_sched.hpp), the line writers (core/one_proto.hpp).
 *
 * THE ORDER OF A ROUND (ruling section 2.3; rule 1 of the page: ONE owner of the commit):
 *     propose, prepare (hook), family.step with verify rows, observe, accept, commit (hook or family.commit), result, finish.
 * The commit runs ONCE for each slot and each round, with n_keep = the kept rows (the anchor row and the accepted draft rows). It runs BEFORE
 * drafter.result and BEFORE Step::finish, so the protocol line (DONE, BDONE) is the last write of the request (the order rule of core/one_serve_step.hpp).
 * Changes against the old body, all by the rule above:
 *   1 The old verify pass was one backend call with the snapshot of the slot first (snapshot_slot) and a rollback after it. Now the rows have verify = 1
 *     and the family keeps the rollback state (its own spec rows); the loop calls commit(slot, n_keep) once. The call also runs when all rows are kept
 *     and when the request ends in the round (the old code did not roll back then): the state of the slot then agrees with cached_prefix.
 *   2 A row of a verify pass gets want_logits from Step::want_for: the value 2 (the card token) for a greedy row with no penalty (ruling 2.1 rule 4).
 *   3 A non-finite row: the slot is reset through the family and the drafters (reset), no commit and no result run, and the request ends with the reason nonfinite.
 *   4 The old calls dspark_draft and dspark_spec_step_greedy are the drafter port and the port call fused_step; the old msf_forest_step_greedy is the port call
 *     fused_forest (ID3 U-FUSED, desk/qwen4/plan/rulings/RULING-ID3-UNITS.md section 4.1). The tap rule: a family with fused_step gets tap rows in each plain pass. The old lookup offer (lkp_offer) and the
 *     adl3 choice of the forest slots are family and plan glue: the hooks `ready`, `bind` and `forest_pick`.
 *   5 The hold hold=N:ID (unit U-TQ-HOLD): each token joins the request through Req::push_token (core/one_serve_slots.hpp), the one body of the rule, and the round, the fused step
 *     and the fused forest end the request with the reason hold in the order of Step::run_pass (stop, length, hold, loop). A window takes at most Req::room() tokens (max_new, or the hold
 *     while it is ON), so the hold falls on the last token of a window: a family that keeps a window whole (DeepSeek: ds4_family.hpp:22-24) is never asked to cut it.
 * Not lifted: lines 1252-1283 (the adl3 choice of the slots: hook forest_pick), the GENERATE extra (T <id> <tok>: removed, C2.md:122), the h1 flag.
 *
 * THE OBSERVATION OF A PLAIN PASS. A drafter that needs tap rows must see each pass of its slot (a prompt chunk and a plain decode row too). The loop hook
 * LoopHooks::after_pass (core/one_serve.hpp) gives Draft::after_pass the groups of the pass: PassSlot {slot, first_row, n_rows, pos0} for EVERY slot of the pass
 * (Step::last_slots). Draft::after_pass cuts the tap rows of each group (first_row .. first_row + n_rows - 1) and gives them to the drafters (observe) at once.
 * A pass of 2 or more slots is then no loss. A slot is LOST (no draft for the rest of its request) only when its rows were NOT given to the drafters:
 * the drafters were off in the pass, the family gave no tap rows, or the rows of the slot cannot be cut (first_row > 0 and tap_elem_bytes not set).
 * A new request (a new t_start) resets the drafters of its slot (Draft::run, the start of each hook call).
 */
#ifndef STRATA_ONE_SERVE_DRAFT_HPP
#define STRATA_ONE_SERVE_DRAFT_HPP

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "../opt/one_drafter_batch.hpp"   // strata_dr_propose_n, strata_drafter_batch
#include "one_drafter.hpp"                // strata_drafter, strata_dr_tree, strata_dr_merge, strata_dr_cut
#include "one_family.hpp"                 // strata_family, strata_fam_row, strata_fam_batch, strata_fam_out
#include "one_proto.hpp"
#include "one_sample.hpp"
#include "one_sched.hpp"                  // one_sched_oldest
#include "one_serve.hpp"                  // the draft hook values, Slots, Step

namespace strata {
namespace one {
namespace serve {

/* The numbers of the drafter pass. The caller gives them from the data rows of the model and the PC. A value of 0 is "not set": valid() is false. */
struct DraftConfig {
    int max_draft = 0;        // the most draft tokens after the anchor in one round (old line 1424: the bound of draft_ids)
    int head_tree = 0;        // the rows of room at the end of the context for a verify window (old line 1358)
    int head_fused = 0;       // the same for a fused or forest round (old lines 1360 and 1263)
    int forest = 0;           // the most slots in one verify pass (the old msf K); 0 or 1: no forest
    int tap_elem_bytes = 0;   // the bytes of one tap element: needed to cut the tap rows of one slot out of a pass of 2 or more slots (a plain pass or a forest round)
    bool allow_fused = true;  // true: allow fam_->fused_step / fused_forest; false when STRATA_ONE_DRAFTER puts a port drafter (e.g. lookup) first
    bool read_first = false;  // true (row pair.draft.read_first 1): while a slot reads its prompt and fewer than 2 slots can draft, run ONE plain pass for all slots (Qwen4, 419b3630). false: the old rule, the oldest slot runs drafted alone and the others wait (DeepSeek, Inkling2)
    bool fused_handles_room1 = false;  // G4A-E1: true when fused_step accepts budget.max_depth == 0 (room == 1) and runs/logs a single plain step
    bool valid() const noexcept {
        const int mb = strata_dr_max_batch();
        return max_draft >= 1 && max_draft + 1 <= STRATA_DR_MAX_TREE && head_tree > max_draft && head_fused > max_draft && forest >= 0 &&
               (mb <= 0 || forest <= mb) && tap_elem_bytes >= 0;
    }
};

struct DraftHooks {
    /* The old df2_slot_ready: the drafter state of the slot is valid at this position. No hook: ready. It gates the forest set and the port round;
     * a fused step (fused_step, fused_forest) makes its own test. */
    std::function<bool(int slot, int64_t pos)> ready;
    /* The old df2_bind_slot: the slot that runs alone gets the drafter state (the degenerate forest case). */
    std::function<void(int slot)> bind;
    /* The slot is on the card (the old msf_is_resident). The plan hook reads it for the K cap. No hook: each slot is resident. */
    std::function<bool(int slot)> resident;
    /* The old df2_read_end: the prompt end of a slot whose read rows are in the batch. No hook: nothing. */
    std::function<void(int slot, int prompt_len)> read_end;
    /* The choice of the forest slots: eligible (in slot order) to chosen, at most k_cap. No hook: the first k_cap. */
    std::function<void(const std::vector<int>& eligible, int k_cap, std::vector<int>& chosen)> forest_pick;
    /* The room of a window (SessionMem::prepare_write). False at step 0 (the room of the draft chain): the round is a plain pass with one log line. False at the verify window (step 2): the round ends with an ERR line. */
    std::function<bool(int slot, int64_t pos0, int n)> prepare;
    /* The commit WITH the room (mem_commit of core/one_session_mem.hpp; it calls family.commit once). No hook: family.commit. False: the round ends with an ERR line. */
    std::function<bool(int slot, int64_t pos0, int n_keep)> commit;
};

class Draft {
public:
    DraftConfig cfg;
    DraftHooks hooks;
    bool on = false;   // the drafter switch (the old use_dspark && adl_drafts_ok()): the caller sets it before each pass
    long long rounds = 0, forest_rounds = 0, fused_rounds = 0, offered = 0, accepted = 0, emitted = 0;
    long long depth_lowerings = 0;   // verified rounds that needed a shorter chain for KV room

    Draft(Step& step, strata_family* fam, std::FILE* out, std::FILE* log) : step_(step), fam_(fam), out_(out), log_(log) {}

    /* A drafter, in the order of priority. batch: the optional batch verb of the core (NULL: the core loops propose). All must outlive the Draft. */
    void add(strata_drafter* d, strata_drafter_batch* batch = nullptr, const char* kind = nullptr) {
        if (kind) family_kind_ = kind;
        Dr x;
        x.d = d;
        x.batch.base = d;
        x.batch.max_batch = batch != nullptr ? batch->max_batch : 0;
        x.batch.propose_batch = batch != nullptr ? batch->propose_batch : nullptr;
        x.taps = d->needs != nullptr && d->needs->n_taps > 0;
        if (x.taps) ++n_tap_;
        drs_.push_back(x);
    }
    /* Move a drafter to the back of priority order (called after serve_bind when a fallback kind was added earlier). */
    void move_to_back(const strata_drafter* d) {
        for (size_t i = 0; i + 1 < drs_.size(); ++i) {
            if (drs_[i].d != d) continue;
            Dr x = drs_[i];
            drs_.erase(drs_.begin() + static_cast<decltype(drs_.begin() - drs_.begin())>(i));
            drs_.push_back(x);
            return;
        }
    }
    /* A swap (unit HS-1b): the drafters that were added belong to the old model or the old drafter, and their owner (the chain, the lookup) closes them. Forget them and the track of each slot,
     * so that no call goes to a closed object; the caller adds the new drafters. The counters of the process (rounds, offered, ...) and the config stay. */
    void clear() {
        drs_.clear(); n_tap_ = 0; trk_.clear();
        bound_.clear(); bound_hooks_ = {}; lookup_ = nullptr;
        family_kind_.clear(); fused_kind.clear(); configured_.clear(); family_live = {};
    }

    // The core binds one family kind (port, fused, or both) and optional lookup.
    // serve_bind can name the actual fused implementation of the loaded model.
    std::string fused_kind;
    // A bound port can lose its backend while a request is running.
    std::function<bool()> family_live;
    std::string bind_kinds(strata_drafter* lookup, bool lookup_first) {
        // A family can decline verification in serve_bind after lookup was attached.
        if (!on) clear();
        bound_ = drs_;   // non-owning port and batch references, in serving order
        bound_hooks_ = hooks;
        lookup_ = lookup;
        if (family_kind_.empty() && fused_kind != "lookup") family_kind_ = fused_kind;
        if (!has_lookup()) lookup_ = nullptr;
        // Ordinary proposals merge into bank zero. Only a fused-only
        // implementation has no ordinary port whose position we can read.
        lookup_first_ = lookup_ && bound_.size() > 1 ? bound_.front().d == lookup_ : lookup_first;
        configured_ = activate(true, true);
        return configured_;
    }
    bool has_lookup() const {
        for (const Dr& x : drs_) if (x.d == lookup_) return true;
        return false;
    }
    const std::string& configured_kinds() const { return configured_; }
    bool supports(const std::string& kind) const {
        if (kind == "off") return true;
        if (kind == "lookup") return lookup_ || fused_kind == "lookup";
        return !kind.empty() && (kind == configured_ || kind == family_kind_) &&
               (!family_live || family_live());
    }
    // Only after drain. Reuse add so tap counts and batch verbs follow the
    // selected ports. KV prepare/commit and scheduler hooks stay model-wide.
    std::string select_kind(const std::string& kind, int n_slots) {
        const bool all = kind == configured_ && kind.find(',') != std::string::npos;
        const bool family = all || kind == family_kind_;
        const bool lookup = all || kind == "lookup";
        drs_.clear(); n_tap_ = 0;
        for (Dr& x : bound_) if (x.d == lookup_ ? lookup : family) add(x.d, &x.batch);
        const std::string active = activate(family, lookup);
        reset_all(n_slots);
        return active;
    }
    void reset_all(int n_slots) {
        trk_.clear();
        for (int s = 0; s < n_slots; ++s) {
            for (Dr& x : drs_) if (x.d->reset != nullptr) x.d->reset(x.d, s);
        }
    }
    int n_drafters() const { return static_cast<int>(drs_.size()); }

    /* The hook LoopHooks::draft. kDraftDone: the pass is done. kDraftNo: run the plain pass. kDraftFatal: the ERR line is written. */
    int run(Slots& slots, int n_active, int sole) {
        track_new(slots);
        step_.want_taps = false;
        if (!on) return kDraftNo;
        if (!cfg.valid()) return fatal("draft: max_draft must be set, and head_tree and head_fused must be larger than max_draft");
        if (n_tap_ > 0 && slots.size() >= 2 && cfg.tap_elem_bytes < 1) return fatal("draft: tap_elem_bytes must be set for a drafter with tap rows and 2 or more slots");
        if (fam_->fused_step == nullptr && drs_.empty()) return kDraftNo;
        const int P = slots.size();
        if (n_active >= 2) {
            if (cfg.forest < 2 || (drs_.empty() && fam_->fused_forest == nullptr)) return plain(slots);
            const bool fused_only = (fam_->fused_forest != nullptr);
            std::vector<int> el, ch;
            for (int s = 0; s < P; ++s) {
                const Req& rq = slots[s];
                const bool samp_ok = !fused_only || (rq.s.greedy() && !rq.s.penalties() && rq.s.logprobs < 0);
                if (rq.active && rq.decoding() && samp_ok && rq.room() >= kRoundMin && room_ok(rq, cfg.head_fused) && slot_ok(s, rq.cur_pos))
                    el.push_back(s);
            }
            const int k_cap = std::min(P, cfg.forest);
            if (hooks.forest_pick) hooks.forest_pick(el, k_cap, ch);
            else for (size_t i = 0; i < el.size() && static_cast<int>(ch.size()) < k_cap; ++i) ch.push_back(el[i]);
            if (ch.size() >= 2) {
                if (fam_->fused_forest != nullptr) { if (cfg.allow_fused) { const int r = fused_n(slots, ch); if (r != kRunMore) return r; } }   // kRunMore or !allow_fused: the degenerate case below
                else { return round(slots, ch); }
            }
            // read_first (a data row, on for Qwen4 only): do not park reading slots while they read the prompt: a plain pass moves every reading slot toward a forest round.
            if (cfg.read_first) {
                for (int s = 0; s < P; ++s) {
                    if (slots[s].active && slots[s].reading()) return plain(slots);
                }
            }
            // PREFAULT-gates Fault 4: when no slot is eligible to draft and the family has no fused_forest, run plain(slots) so multi-slot interleave runs.
            if (el.empty() && fam_->fused_forest == nullptr) return plain(slots);
            // The degenerate case (old lines 1328-1351): the oldest active slot runs alone, the others wait one pass.
            std::vector<one_sched_slot> sl;
            slots.fill_sched(sl);
            sole = one_sched_oldest(sl.data(), P, 0, nullptr);
            for (int s = 0; s < P; ++s) if (s != sole && slots[s].active) slots.park(s);
            n_active = 1;
            if (hooks.bind && sole >= 0) hooks.bind(sole);
        }
        if (n_active != 1 || sole < 0) return plain(slots);
        Req& rq = slots[sole];
        // The entry test of the fast path (old lines 1355-1358). The test of ready and lost is behind the fused call: a fused step makes its own test (old lines 1383-1389).
        const bool can_fused = cfg.allow_fused && fam_->fused_step != nullptr && rq.s.greedy() && !rq.s.penalties() && rq.s.logprobs < 0 && room_ok(rq, cfg.head_fused);
        const int min_room = (cfg.fused_handles_room1 && can_fused) ? 1 : kRoundMin;
        if (!(rq.decoding() && rq.room() >= min_room && room_ok(rq, cfg.head_tree))) return plain(slots);
        if (can_fused) {
            const int r = fused(rq);
            if (r != kRunMore) return r;
        }
        if (rq.room() < kRoundMin || drs_.empty() || !slot_ok(sole, rq.cur_pos)) return plain(slots);
        std::vector<int> one(1, sole);
        return round(slots, one);
    }

    /* The loop hook as a function object: loop.hooks.draft = draft.hook(). */
    std::function<int(Slots&, int, int)> hook() {
        return [this](Slots& s, int n, int sole) { return run(s, n, sole); };
    }

    /* The hook LoopHooks::after_pass: after each plain pass. pass: the rows of EVERY slot of the pass (Step::last_slots). The tap rows of each slot go to the
     * drafters that need them (observe: p0 = pos0, n = n_rows). A slot whose rows the drafters did not get is lost for the rest of its request:
     * the drafters are off (the old rule: they missed the rows), the family gave no tap rows, or the rows cannot be cut. A slot that ended in the pass is skipped. */
    void after_pass(Slots& slots, const std::vector<PassSlot>& pass) {
        if (n_tap_ == 0) return;
        if (static_cast<int>(trk_.size()) < slots.size()) trk_.resize(static_cast<size_t>(slots.size()));
        const strata_dr_taps& tp = step_.last_out().taps;
        for (const PassSlot& g : pass) {
            if (g.slot < 0 || g.slot >= slots.size() || !slots[g.slot].active) continue;
            Track& t = trk_[static_cast<size_t>(g.slot)];
            if (t.lost) continue;
            const void* ptrs[STRATA_DR_MAX_TAPS];
            strata_dr_taps sl;
            if (!on || tp.n_taps <= 0 || tp.ptrs == nullptr || !slice_taps(tp, g.first_row, ptrs, sl)) { t.lost = true; continue; }
            observe_all(g.slot, sl, g.pos0, g.n_rows);
        }
    }
    std::function<void(Slots&, const std::vector<PassSlot>&)> after_hook() {
        return [this](Slots& s, const std::vector<PassSlot>& p) { after_pass(s, p); };
    }

private:
    enum { kRunMore = 2 };                // fused gave no token: go on with the drafter round
    static constexpr int kRoundMin = 2;   // a round needs the anchor token and one draft token (old line 1357)

    struct Dr { strata_drafter* d = nullptr; strata_drafter_batch batch = strata_drafter_batch(); bool taps = false; };
    struct Track { double t_start = -1.0; bool lost = false; };
    /* The trees of one drafter for the slots of a round: flat arrays, so no pointer moves. */
    struct Bank {
        std::vector<int32_t> tok; std::vector<int16_t> parent; std::vector<uint8_t> depth; std::vector<float> score; std::vector<uint8_t> src;
        std::vector<strata_dr_tree> t;
        void make(int n, int cap) {
            tok.assign(static_cast<size_t>(n) * static_cast<size_t>(cap), 0);
            parent.assign(tok.size(), 0); depth.assign(tok.size(), 0); score.assign(tok.size(), 0.0f); src.assign(tok.size(), 0);
            t.assign(static_cast<size_t>(n), strata_dr_tree());
            for (int i = 0; i < n; ++i) {
                const size_t o = static_cast<size_t>(i) * static_cast<size_t>(cap);
                strata_dr_tree& x = t[static_cast<size_t>(i)];
                x.n = 1; x.cap = cap;
                x.tok = &tok[o]; x.parent = &parent[o]; x.depth = &depth[o]; x.score = &score[o]; x.src = &src[o];
            }
        }
        void anchor(int i, int32_t a) {
            strata_dr_tree& x = t[static_cast<size_t>(i)];
            x.n = 1; x.tok[0] = a; x.parent[0] = -1; x.depth[0] = 0; x.score[0] = 1.0f; x.src[0] = 0;
        }
    };
    struct Acc { int kept = 0; bool done = false; bool nonfinite = false; const char* fin = nullptr; };

    bool room_ok(const Req& rq, int head) const { return rq.cur_pos + head < step_.cfg.max_ctx; }
    bool slot_ok(int s, int64_t pos) const {
        if (static_cast<size_t>(s) < trk_.size() && trk_[static_cast<size_t>(s)].lost) return false;
        return !hooks.ready || hooks.ready(s, pos);
    }
    /* The plain pass follows: the family fills the tap rows (when a drafter needs them); after_pass gives them to the drafters. */
    int plain(const Slots&) {
        step_.want_taps = on && (n_tap_ > 0 || (cfg.allow_fused && fam_->fused_step != nullptr));   // a fused step needs the tap rows of each pass too (the DFlash2 ring of the backend)
        return kDraftNo;
    }
    int fatal(const std::string& why) const {
        proto::emit(out_, proto::line_err("fatal GPU error: " + why));
        return kDraftFatal;
    }

    strata_dr_budget budget(int depth) const {
        strata_dr_budget b;
        std::memset(&b, 0, sizeof b);
        b.max_depth = depth;
        b.max_nodes = depth + 1;
        b.chain_only = 1;   // the verify pass takes one path (the port row has no tree mask)
        return b;
    }

    /* ---- a new request on a slot: the drafters start again ---- */
    void track_new(Slots& slots) {
        const int P = slots.size();
        if (static_cast<int>(trk_.size()) < P) trk_.resize(static_cast<size_t>(P));
        for (int s = 0; s < P; ++s) {
            Req& rq = slots[s];
            if (!rq.active && !slots.parked(s)) continue;
            Track& t = trk_[static_cast<size_t>(s)];
            if (rq.t_start == t.t_start) continue;
            t = Track();
            t.t_start = rq.t_start;
            for (Dr& x : drs_) if (x.d->reset != nullptr) x.d->reset(x.d, s);
        }
    }
    /* The tap rows of one group of a pass: the taps of the pass, cut at the row first_row. buf gets the pointers (it must outlive out). false: the rows
     * cannot be cut (first_row > 0 and tap_elem_bytes is not set). With first_row = 0 or no tap rows, out = all. */
    bool slice_taps(const strata_dr_taps& all, int first_row, const void** buf, strata_dr_taps& out) const {
        out = all;
        if (first_row <= 0 || all.n_taps <= 0 || all.ptrs == nullptr) return true;
        if (cfg.tap_elem_bytes < 1) return false;
        const int nt = std::min(all.n_taps, static_cast<int>(STRATA_DR_MAX_TAPS));
        for (int t = 0; t < nt; ++t) {
            if (all.ptrs[t] == nullptr || all.tap_width <= 0) { buf[t] = all.ptrs[t]; continue; }
            buf[t] = static_cast<const char*>(all.ptrs[t]) + static_cast<size_t>(first_row) * static_cast<size_t>(all.tap_width) * static_cast<size_t>(cfg.tap_elem_bytes);
        }
        out.ptrs = buf;
        return true;
    }
    void observe_all(int slot, const strata_dr_taps& tp, int64_t p0, int n) {
        for (Dr& x : drs_) if (x.taps && x.d->observe != nullptr) x.d->observe(x.d, slot, &tp, p0, n);
    }

    /* ---- the accept loop: one slot, the out rows k0 .. k0 + nd of a verify pass (old lines 1442-1486) ---- */
    /* draft[i] is the token that the row i + 1 got as input (draft[nd] is not read). */
    Acc accept(Req& rq, int k0, int nd, const int32_t* draft) {
        Acc a;
        const int V = step_.cfg.vocab;
        const strata_fam_out& o = out_rows_;
        for (int i = 0; i <= nd; ++i) {
            const int k = k0 + i;
            const bool card = o.tok != nullptr && o.tok[k] >= 0;
            const float* lg = card ? nullptr : o.logits + static_cast<size_t>(k) * static_cast<size_t>(V);
            const bool fin = card ? (o.finite[k] != 0) : sample::finite_logits(lg, V);
            if (!fin) {   // never leave a poisoned state cached across retries (old lines 1446-1455)
                rq.cached_prefix.clear();
                rq.prompt_ckpt_prefix.clear();
                if (step_.hooks.poisoned) step_.hooks.poisoned(rq);
                fam_->slot_reset(fam_, rq.slot);
                for (Dr& x : drs_) if (x.d->reset != nullptr) x.d->reset(x.d, rq.slot);
                a.nonfinite = true;
                a.done = true;
                return a;
            }
            bool draft_ok = false;
            int32_t tok;
            if (card) {
                tok = o.tok[k];
                draft_ok = (i < nd) && tok == draft[i];
            } else {   // the sampler changes the row (penalties): it works on a copy, the family keeps its rows
                row_.assign(lg, lg + V);
                tok = (i < nd) ? sample::verify_draft_logits(row_.data(), V, rq.s, rq.hist, rq.rng, draft[i], draft_ok)
                               : sample::sample_logits(row_.data(), V, rq.s, rq.hist, rq.rng);
            }
            const bool hit_hold = rq.push_token(tok);   // the history, the count and the hold: the one body (core/one_serve_slots.hpp), as the plain pass calls it
            rq.cached_prefix.push_back(i == 0 ? rq.next_tok : draft[i - 1]);
            step_.emit_token(rq, tok);
            if (rq.is_solo && rq.s.logprobs >= 0) proto::emit(out_, proto::line_lp(lg, V, tok, rq.s.logprobs));
            ++a.kept;   // the rows that stay: the anchor row, each accepted draft row, and the row of the token that ends the round
            if (step_.is_stop(tok)) { a.fin = "stop"; a.done = true; return a; }
            if (rq.generated >= rq.max_new) { a.fin = "length"; a.done = true; return a; }
            if (hit_hold) { a.fin = "hold"; a.done = true; return a; }   // the order of Step::run_pass: stop, length, hold, loop
            if (step_.loop_hit(rq)) {
                if (step_.hooks.note_loop) step_.hooks.note_loop(rq);
                a.fin = "stop"; a.done = true; return a;
            }
            if (i < nd && draft_ok) { ++rq.drafts_accepted; ++accepted; continue; }
            rq.next_tok = tok;
            return a;
        }
        return a;
    }

    /* The sampler contract of the family for the rows of one verify pass: Step::check_out, the one body of the core (the same rules and the same lines as a plain pass).
     * 0: ok. Step 1 (a fatal fault) is kDraftFatal; step 2 (a fault of the family against the contract) is kDraftFault: Serve::run returns 2. */
    int check_out(const std::vector<int>& want) const {
        const int c = step_.check_out(out_rows_, want);
        return c == 0 ? 0 : (c == 2 ? kDraftFault : kDraftFatal);
    }

    /* The commit of a window: the hook (the room and family.commit) or family.commit. ONE call for a slot and a round. */
    bool commit_window(int slot, int64_t pos0, int n_keep) {
        if (hooks.commit) return hooks.commit(slot, pos0, n_keep);
        return fam_->commit(fam_, slot, n_keep) == 0;
    }

    /* ---- the round: 1 .. STRATA_DR_MAX_BATCH slots; each slot has the anchor row and its draft rows in ONE verify pass ---- */
    int round(Slots& slots, const std::vector<int>& ss) {
        const int n = static_cast<int>(ss.size());
        int depth = cfg.max_draft;
        if (fam_->verify_max > 0 && n > 0) depth = std::min(depth, fam_->verify_max / n - 1);
        for (int s : ss) depth = std::min(depth, slots[s].room() - 1);   // the window never passes max_new, or the hold while it is ON
        if (depth < 1) return plain(slots);
        // 0 the room of the draft chain (Q4CHAIN, cause table D2 row 10B): the head row of step d sits at anchor + d - 1, and a family checks it against the blocks of the slot (qwen4_family_mem.hpp head()).
        //   The verify window is prepared after the propose (step 2), so the slot must hold the blocks of anchor .. anchor + depth BEFORE the propose: a prompt that ends on a block edge has no block for the anchor row.
        //   The hook is the same call as the verify room (hooks.prepare = SessionMem::prepare_write: ensure, then the copy of a shared block); a second call for the verify window finds the blocks and changes nothing.
        //   Review minor 2: the room asks depth + 1 rows first. If the pool is short, the depth goes down one step at a time (the blocks that were got stay with the slot), so a round that fits a shorter chain still drafts.
        //   No room even for depth 1: no draft for this round (a plain pass) and one log line; no fault.
        const int first_depth = depth;
        if (hooks.prepare) {
            while (depth >= 1) {
                bool room = true;
                int bad = -1;
                int bad_pos = -1;
                for (int i = 0; i < n && room; ++i) {
                    const Req& rq = slots[ss[static_cast<size_t>(i)]];
                    if (!hooks.prepare(rq.slot, rq.cur_pos, depth + 1)) { room = false; bad = rq.slot; bad_pos = rq.cur_pos; }
                }
                if (room) break;
                if (depth == 1) {
                    if (log_ != nullptr) std::fprintf(log_, "[one-drafter] no room for the draft chain of slot %d (pos %d, first depth %d, last depth tried %d): a plain pass\n", bad, bad_pos, first_depth, depth);
                    return plain(slots);
                }
                --depth;
            }
        }
        const strata_dr_budget b = budget(depth);
        const int cap = cfg.max_draft + 1;
        // 1 propose: each drafter fills its tree; the trees of the later drafters merge into the tree of the first; the cut takes the best path.
        std::vector<Bank> bank(drs_.size());
        std::vector<strata_dr_req> req(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            const Req& rq = slots[ss[static_cast<size_t>(i)]];
            req[static_cast<size_t>(i)].slot = rq.slot;
            req[static_cast<size_t>(i)].anchor_tok = rq.next_tok;
            req[static_cast<size_t>(i)].anchor_pos = rq.cur_pos;
        }
        std::vector<int> okj(static_cast<size_t>(n));
        for (size_t j = 0; j < drs_.size(); ++j) {
            bank[j].make(n, cap);
            for (int i = 0; i < n; ++i) bank[j].anchor(i, req[static_cast<size_t>(i)].anchor_tok);
            std::fill(okj.begin(), okj.end(), 0);
            strata_dr_batch_stat st;
            std::memset(&st, 0, sizeof st);
            int used_kernel = 0;
            strata_dr_propose_n(&drs_[j].batch, req.data(), n, &b, 1, bank[j].t.data(), okj.data(), &used_kernel, &st);
            for (int i = 0; i < n; ++i) {
                const size_t u = static_cast<size_t>(i);
                if (okj[u] && !strata_dr_tree_valid(&bank[j].t[u])) okj[u] = 0;
                if (!okj[u]) bank[j].anchor(i, req[u].anchor_tok);   // no draft: the tree is the anchor only
                else if (j > 0) strata_dr_merge(&bank[0].t[u], &bank[j].t[u], static_cast<uint8_t>(j), b.max_nodes, b.max_depth);
            }
        }
        for (int i = 0; i < n; ++i) strata_dr_cut(&bank[0].t[static_cast<size_t>(i)], &b);
        // 2 the rows: for each slot the anchor row and the draft rows, all with verify = 1.
        std::vector<strata_fam_row> rows;
        std::vector<int> want;
        std::vector<int> r0(static_cast<size_t>(n)), nd(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            Req& rq = slots[ss[static_cast<size_t>(i)]];
            const strata_dr_tree& t = bank[0].t[static_cast<size_t>(i)];
            r0[static_cast<size_t>(i)] = static_cast<int>(rows.size());
            nd[static_cast<size_t>(i)] = t.n - 1;
            const int w = step_.want_for(rq);
            for (int k = 0; k < t.n; ++k) {
                strata_fam_row r;
                std::memset(&r, 0, sizeof r);
                r.slot = rq.slot; r.pos = rq.cur_pos + k; r.tok = t.tok[k]; r.want_logits = w; r.verify = 1;
                rows.push_back(r);
                want.push_back(w);
            }
            rq.drafts_offered += t.n - 1;
            offered += t.n - 1;
            if (hooks.prepare && !hooks.prepare(rq.slot, rq.cur_pos, t.n)) return fatal(proto::fmt("draft: no room for the verify window of slot %d", rq.slot));
        }
        // 3 the verify pass: ONE family step.
        strata_fam_batch batch;
        std::memset(&batch, 0, sizeof batch);
        batch.n = static_cast<int>(rows.size());
        batch.rows = rows.data();
        batch.n_pass = step_.n_pass;
        batch.want_taps = n_tap_ > 0 ? 1 : 0;
        std::memset(&out_rows_, 0, sizeof out_rows_);
        const bool ot_on = strata_ot_on();   // TRACE-CORE: the clock reads and the put stand behind this local (trace off = the parent step, no work)
        const long long ot_t0 = ot_on ? strata_ot_now_ns() : 0;
        if (fam_->step(fam_, &batch, &out_rows_) != 0) return fatal("family step failed");
        if (ot_on) strata_ot_step_one(2, batch.n, n, static_cast<long long>(rows[0].pos), strata_ot_now_ns() - ot_t0, 0, step_.n_pass);
        const int chk = check_out(want);
        if (chk != 0) return chk;
        ++rounds;
        if (depth < first_depth) ++depth_lowerings;
        if (n >= 2) ++forest_rounds;
        // 4 observe the tap rows of each slot (the rows of the whole window, also the rejected ones).
        for (int i = 0; i < n; ++i) {
            const size_t u = static_cast<size_t>(i);
            const void* ptrs[STRATA_DR_MAX_TAPS];
            strata_dr_taps sl;
            if (!slice_taps(out_rows_.taps, r0[u], ptrs, sl)) return fatal("draft: tap_elem_bytes must be set to cut the tap rows of a slot");   // the rows of this slot out of the pass
            observe_all(ss[u], sl, slots[ss[u]].cur_pos, nd[u] + 1);
        }
        // 5 accept, commit, result, finish: for each slot, in this order.
        for (int i = 0; i < n; ++i) {
            const size_t u = static_cast<size_t>(i);
            Req& rq = slots[ss[u]];
            const strata_dr_tree& t = bank[0].t[u];
            const int64_t pos0 = rq.cur_pos;
            const Acc a = accept(rq, r0[u], nd[u], t.tok + 1);
            if (a.nonfinite) { step_.finish(rq, "nonfinite"); continue; }
            if (!commit_window(rq.slot, pos0, a.kept)) return fatal(proto::fmt("draft: the commit of slot %d failed", rq.slot));
            std::vector<int> path(static_cast<size_t>(a.kept));
            for (int k = 0; k < a.kept; ++k) path[static_cast<size_t>(k)] = k;
            for (Dr& x : drs_) if (x.d->result != nullptr) x.d->result(x.d, rq.slot, &t, path.data(), a.kept);
            emitted += a.kept;
            rq.cur_pos += a.kept;
            if (a.fin != nullptr) step_.finish(rq, a.fin);   // the protocol line is the last write
        }
        return kDraftDone;
    }

    /* ---- 2a: the fused step (old lines 1360-1427): the family drafts, verifies and commits in one device call ---- */
    int fused(Req& rq) {
        const int depth = std::min(cfg.max_draft, rq.room() - 1);   // the window never passes max_new, or the hold while it is ON: a family that keeps a window whole is never asked to cut it
        const strata_dr_budget b = budget(depth);
        std::vector<int32_t> emit(static_cast<size_t>(cfg.max_draft) + 1, 0);
        int n_emit = 0;
        int n_drafted = 0;
        const bool ot_on = strata_ot_on();   // TRACE-DUP: the fused calls are device steps too: the core writes their record, as for a family step
        const long long ot_t0 = ot_on ? strata_ot_now_ns() : 0;
        if (fam_->fused_step(fam_, rq.slot, rq.next_tok, rq.cur_pos, &b, emit.data(), static_cast<int>(emit.size()), &n_emit, &n_drafted) != 0) return fatal("fused step failed");
        const long long ot_ns = ot_on ? strata_ot_now_ns() - ot_t0 : 0;
        if (n_emit < 0 || n_emit > static_cast<int>(emit.size())) return fatal(proto::fmt("fused step gave %d tokens for a cap of %d", n_emit, static_cast<int>(emit.size())));
        if (n_drafted < 0 || n_drafted > cfg.max_draft) return fatal(proto::fmt("fused step gave %d draft tokens for a cap of %d", n_drafted, cfg.max_draft));
        if (n_emit == 0) return kRunMore;
        if (ot_on) strata_ot_step_one(2, n_drafted + 1, 1, static_cast<long long>(rq.cur_pos), ot_ns, n_emit, step_.n_pass);   // M = the anchor row and the drafted rows
        ++fused_rounds;
        return fused_apply(rq, emit.data(), n_emit, n_drafted);
    }

    /* The rows of the fused forest call (old lines 1272-1359, msf_forest_step_greedy): ss = the slots, in slot order (the old line 1321). One device call; each row that ran goes through fused_apply.
     * kRunMore: the family ran no row (n_run 0); the caller runs the oldest slot alone. */
    int fused_n(Slots& slots, const std::vector<int>& ss) {
        const int n = static_cast<int>(ss.size());
        std::vector<strata_fam_fused> rows(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            const Req& rq = slots[ss[i]];
            strata_fam_fused& x = rows[i];
            std::memset(&x, 0, sizeof x);
            x.slot = rq.slot; x.anchor_tok = rq.next_tok; x.anchor_pos = rq.cur_pos;
            x.max_emit = std::min(std::min(rq.room(), cfg.max_draft + 1), static_cast<int>(STRATA_FAM_FUSED_EMIT));
        }
        int n_run = 0;
        const bool ot_on = strata_ot_on();   // TRACE-DUP: as in fused: one record for the one device call
        const long long ot_t0 = ot_on ? strata_ot_now_ns() : 0;
        if (fam_->fused_forest(fam_, rows.data(), n, &n_run) != 0) return fatal("fused forest step failed");
        const long long ot_ns = ot_on ? strata_ot_now_ns() - ot_t0 : 0;
        if (n_run == 0) return kRunMore;
        if (n_run < 2 || n_run > n) return fatal(proto::fmt("fused forest ran %d slots of %d", n_run, n));
        if (ot_on) {   // S = the slots that ran; M = their anchor and drafted rows; emit = their tokens; p0 = the anchor of the first row that ran
            int m = 0, em = 0;
            long long p0 = -1;
            for (const strata_fam_fused& x : rows) {
                if (x.n_emit <= 0) continue;
                if (p0 < 0) p0 = static_cast<long long>(x.anchor_pos);
                m += x.n_drafted + 1;
                em += x.n_emit;
            }
            strata_ot_step_one(2, m, n_run, p0, ot_ns, em, step_.n_pass);
        }
        ++forest_rounds;
        for (int i = 0; i < n; ++i) {
            const strata_fam_fused& x = rows[i];
            if (x.n_emit == 0) continue;
            if (x.n_emit < 0 || x.n_emit > x.max_emit) return fatal(proto::fmt("fused forest gave %d tokens for a cap of %d", x.n_emit, x.max_emit));
            if (x.n_drafted < 0 || x.n_drafted > cfg.max_draft) return fatal(proto::fmt("fused forest gave %d draft tokens for a cap of %d", x.n_drafted, cfg.max_draft));
            const int r = fused_apply(slots[ss[i]], x.emit, x.n_emit, x.n_drafted);
            if (r != kDraftDone) return r;
        }
        return kDraftDone;
    }

    /* The accept body of a fused step for one slot: the tokens that the family kept (emit, n_emit >= 1) and the count of its draft tokens. */
    int fused_apply(Req& rq, const int32_t* emit, int n_emit, int n_drafted) {
        rq.drafts_offered += n_drafted;   // the old line 1385: the count of the drafts that the step proposed
        offered += n_drafted;
        int kept = 0;
        bool done = false;
        const char* fin = nullptr;
        for (int i = 0; i < n_emit; ++i) {
            const int32_t tok = emit[static_cast<size_t>(i)];
            const bool hit_hold = rq.push_token(tok);   // the history, the count and the hold: the one body (core/one_serve_slots.hpp)
            rq.cached_prefix.push_back(i == 0 ? rq.next_tok : emit[static_cast<size_t>(i) - 1]);
            ++kept;
            if (i + 1 < n_emit) { ++rq.drafts_accepted; ++accepted; }
            step_.emit_token(rq, tok);
            if (step_.is_stop(tok)) { fin = "stop"; done = true; break; }
            if (rq.generated >= rq.max_new) { fin = "length"; done = true; break; }
            if (hit_hold) { fin = "hold"; done = true; break; }   // the order of Step::run_pass: stop, length, hold, loop
            if (step_.loop_hit(rq)) {
                if (step_.hooks.note_loop) step_.hooks.note_loop(rq);
                fin = "stop"; done = true; break;
            }
        }
        emitted += kept;
        const int64_t pos0 = rq.cur_pos;
        if (!done) {
            rq.next_tok = emit[static_cast<size_t>(n_emit) - 1];
            rq.cur_pos += n_emit;
        } else {
            // the one trim of a window that the family kept whole (the old rollback_slot of line 1415)
            if (kept < n_emit && !commit_window(rq.slot, pos0, kept)) return fatal(proto::fmt("draft: the commit of slot %d failed", rq.slot));
            rq.cur_pos += kept;
            if (fin != nullptr) step_.finish(rq, fin);
        }
        return kDraftDone;
    }

    Step& step_;
    strata_family* fam_;
    std::FILE* out_;
    std::FILE* log_;
    std::vector<Dr> drs_, bound_;
    DraftHooks bound_hooks_;
    const strata_drafter* lookup_ = nullptr;
    std::string family_kind_, configured_;
    bool lookup_first_ = false;

    // Boot, model reload and drafter swap use the same effective selection.
    std::string activate(bool select_family, bool select_lookup) {
        cfg.allow_fused = fused_kind == "lookup" ? select_lookup :
            select_family && !fused_kind.empty() && fused_kind == family_kind_ && !(lookup_first_ && has_lookup());
        const bool lookup = has_lookup() || (cfg.allow_fused && fused_kind == "lookup");
        bool family = cfg.allow_fused && fused_kind == family_kind_;
        for (const Dr& x : drs_) if (x.d != lookup_) family = true;
        hooks = bound_hooks_;
        // A standalone lookup needs no family ring. Preserve generic read
        // notifications when the model has no configured drafter at all.
        if (!family && !cfg.allow_fused && (lookup_ || !family_kind_.empty())) {
            hooks.read_end = {}; hooks.ready = {}; hooks.forest_pick = {};
        }
        on = lookup || (family && !family_kind_.empty());
        if (!family || family_kind_.empty()) return lookup ? "lookup" : "off";
        if (!lookup) return family_kind_;
        const bool first = cfg.allow_fused ? fused_kind == "lookup" : drs_.front().d == lookup_;
        return first ? "lookup," + family_kind_ : family_kind_ + ",lookup";
    }
    int n_tap_ = 0;
    std::vector<Track> trk_;
    strata_fam_out out_rows_ = strata_fam_out();
    std::vector<float> row_;
};

}  // namespace serve
}  // namespace one
}  // namespace strata

#endif  // STRATA_ONE_SERVE_DRAFT_HPP
