/* core/one_serve_step.hpp - one/e2 unit S2 STEP: one pass of the one serve loop, the sample and the output lines. ASD-STE100.
 * Host code only (C++17). No model name, no PC value, no env read, no engine type. The family is the PORT struct of core/one_family.hpp.
 * Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 2 (part SERVE) and section 6 (unit S2 STEP).
 *
 * Lifted from the serve header of Inkling2 (inkling2/ink_serve.h; the old file stays as it is until unit I-LOOP). Each lifted body keeps its behavior:
 *   Step::finish      <- the lambda finish_req              (lines 554-590)   the request end: the protocol line goes LAST (core fix of unit U-B3a-4g)
 *   Step::run_pass    <- the batch build                    (lines 1512-1602) one decode row for each decoding slot, then the read rows
 *                        the pass                           (lines 1604-1632) PP lines, the prompt-end checkpoint
 *                        the sample                         (lines 1633-1711) T, BT, DONE, BDONE and BADM lines at the first token
 *   detect_repetition_loop <- lines 238-254 (outside the loop; S3 calls the same function)
 * The core rules that this file calls (it holds no copy): one_sched_wave_budget, one_sched_admit_take, one_sched_admit_select,
 * one_sched_admit_line (core/one_sched.hpp); sample_logits and finite_logits (core/one_sample.hpp); the line writers (core/one_proto.hpp);
 * the family calls step and slot_reset (core/one_family.hpp).
 *
 * THE ORDER RULE (core fix of 10 Dec 2026, desk/qwen4/plan/rulings/ESC-REH5-FAULT.md section 2): in Step::finish the protocol line (DONE or BDONE)
 * is written LAST, after the hooks req_ending and req_ended. The driver sends the next request when it gets the line. So all work of the request end
 * must be done first. Then the loop reads its queue at once, and the next step of the other slot runs before the next request enters.
 * dec_ms is read at the start. Test: engine/tests/one/e2/S2.sh (a behavior test with a toy family and a source-order test of this file).
 *
 * THE HOLD (unit U-TQ-HOLD, 15 Dec 2026): the key hold=N:ID is the thinking budget. The contract is the reference of Strata (engine/include/strata/core/serve_stop_bound.hpp:50-58):
 * the hold is ON until the token ID is emitted, then OFF for the rest of the request; while it is ON, the request ends with the reason hold when generated >= N and generated < max_new.
 * Req::push_token (core/one_serve_slots.hpp) is the one body of this rule. This file and core/one_serve_draft.hpp call it for each token. The order of the end of a request is
 * the order of the reference (engine/src/program/generate.cpp:17222-17226): stop, length (max_new), hold, length (context), loop. Test: engine/tests/one/e2/TQ-HOLD.sh.
 *
 * THE REQUEST FAULT (unit U-FAULT-CORE, 15 Dec 2026; rule R10, D43; finding F1 of desk/qwen4/plan/reviews/U5C-r0.md): a family step that returns STRATA_FAM_STEP_FAULT and names the slots whose request failed
 * (core/one_family.hpp, THE REQUEST FAULT) does not end the process. For each named slot the request ends on ONE line "ERR request fault: slot <s>: <why>" with no DONE and no BDONE (the form of a refused request:
 * the server reads an ERR line as the end of the request). The slot is poisoned as for a non-finite row (prefix cache cleared, the hook poisoned, slot_reset) and is free for the next request. The other slots of the
 * pass go on in the same pass; run_pass returns 0. Step::last_slots() holds no failed slot, so the drafter (after_pass) never observes a row that the family did not make. Any other non-zero return of step is a
 * fatal fault as before (ERR "fatal GPU error: family step failed", return 1). A fault record that breaks the contract (no record, a slot with no row in the pass, an unknown code) ends nothing and gives return 2.
 * The ERR text has no "fatal GPU error": the server ends the engine on that text only (terminal/serve/server.py, _raise_if_fatal_gpu). Step::req_faults counts the failed requests (the STATE line of the main). Test: engine/tests/one/e5/FAULT-CORE.sh.
 *
 * The end tokens of the model are a DATA ROW: StepConfig::stop_ids (old lambda is_stop_tok, lines 544-546; review E2-WAVE23 N3; MAIN fills it from the facts).
 * The pass count of the batch (old lines 1585-1589, np) is the public field Step::n_pass (review N2; the hook before_forward is gone). The card token of old line
 * 1585-1590 is not a hook: it is the core lever card_tok, see "Who samples".
 * The block table of the core (core/one_session_mem.hpp) is the public pointer Step::mem (review N1): for each slot with rows in the pass, the step calls
 * prepare_write and set_len before the family step, as the old Qwen4 step did for each segment (old qwen4_sched_batch.hpp:615-619).
 *
 * Hooks of this unit (all optional; the family, KEEP and unit I-LOOP fill them; each one is an old inline call of the Inkling2 loop):
 *   req_ending(rq, reason)   old lines 556-562: the trace calls of a request end (before rq.active = false)
 *   req_ended(rq, reason)    old lines 563-565: the flag clear and the STATE line of the request end (after rq.active = false, BEFORE the protocol line)
 *   admit_end(rq)            old lines 1697-1698: a BGEN request that ends at its first token (no finish call): the work flag clears only
 *   shape_budget(b, n)       old lines 1517-1518: the family changes the token budget of the pass (the pf-macro rule)
 *   read_take(rq, remaining) KEEP limits the remaining prompt to the next kept start, before the per-slot budget
 *   read_queued(rq)          old line 1578: the read rows of the slot are in the batch
 *   note_logits(lg, V)       old line 1657: the adaptive-depth trace sees the logits before the sample
 *   note_loop(rq)            old lines 1668-1669: a repetition loop was found
 *   poisoned(rq)             old line 1643: before the slot reset after a non-finite row (release of the read floor)
 *   read_fed(rq, fed, n)     old lines 1611-1619: after a read part is counted: the read floor release and the PFX rung (unit KEEP and the family)
 *   ckpt_save(rq)            old lines 1620-1625: save the prompt-end checkpoint of the slot (true: saved; the table then keeps the prefix)
 *   ckpt_save_inside(rq, n)  the restore point ckpt_at lies inside the read step of n rows that reaches the prompt end (true: the family keeps it on the way; the read is not cut)
 *
 * WHO SAMPLES (ruling desk/qwen4/plan/rulings/ESC-PORT-HOLES.md section 2.1): the CORE samples, on HOST logits (core/one_sample.hpp). The card token is a lever
 * of the core: with cfg.card_tok = true, a row that is greedy with no penalty, with no reader of the logits (hook note_logits), gets want_logits = 2
 * (STRATA_FAM_WANT_TOKEN). The family may then give tok[k] >= 0 and finite[k] for that row (no logits row is read). tok[k] = -1: the loop reads the logits row.
 * A tok[k] >= 0 for a row with want_logits = 1, or with finite = NULL, or a tok[k] >= V, is a fault of the family: one [one-fault] line, ERR line, return 2.
 * The port has no sample call. Step::want_for(rq) is the one rule; the drafter unit S3 calls it for a verify row.
 *
 * THE IMAGE ROWS (ruling section 2.5): Req::embed_idx and Req::embeds (S1) go into the batch. For a read chunk that has an image row, the embeds of the request
 * are appended to batch.embeds (HOST memory); base = the rows that stand in it before; embed_row1 = base + k + 1 for embed_idx[pos] = k >= 0, else 0
 * (old lines 1566-1574 and 1582). The 4 checks are made ONCE, at the admit, by Commands::prepare (core/one_serve_slots.hpp, check_image_rows; review E2-WAVE23 B1):
 * a bad request there gives ONE ERR line, the slot stays free, and no DONE follows (the form of the server). Here the same function runs again for each read chunk;
 * a fault here means the rows changed after the admit: a fault of the caller, a fatal ERR line, return 1. No row of that pass goes to the family.
 * The batch flag want_taps is the public field Step::want_taps (old line 1511 capture_taps): the caller (unit S3, or the loop hook before_batch) sets it before the pass.
 * After each pass, Step::last_slots() gives the rows of each slot (slot, first row, row count, first position); LoopHooks::after_pass in core/one_serve.hpp hands it to the
 * drafter unit S3, so it can observe the tap rows of every slot of the pass. Step::check_out is the sampler contract of the family output; S3 calls it for a verify pass.
 *
 * Not in this file, on purpose: the scheduler glue before the pass (dpsser, PFX first step, msf: unit I-LOOP, through LoopHooks::plan in core/one_serve.hpp);
 * the tap rows for the drafter (the port gives them in strata_fam_out; the drafter unit S3 reads Step::last_out()). */
#ifndef STRATA_ONE_SERVE_STEP_HPP
#define STRATA_ONE_SERVE_STEP_HPP

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "one_family.hpp"        // strata_family, strata_fam_row, strata_fam_batch, strata_fam_out
#include "one_proto.hpp"         // the line writers and emit
#include "one_session_mem.hpp"   // SessionMem (Step::mem: prepare_write and set_len before the family step)
#include "one_sample.hpp"        // sample_logits, finite_logits
#include "one_sched.hpp"         // one_sched_wave_budget and the admit floor rules
#include "one_serve_slots.hpp"   // Req, Slots, now_s
#include "one_trace.hpp"         // TRACE-CORE (RULING-TRACE-ONE): the step record LB at the family step call, the summary LS at the request end

namespace strata {
namespace one {
namespace serve {

/* Old lines 238-254: the same period test. The five numbers are data rows (sample::serve_rows, pair.serve.loop_*): a history shorter than loop_min_len has no loop;
 * the periods 1 .. loop_max_period are tested; a period up to loop_short_period needs loop_short_reps repeats, a longer one needs loop_long_reps. */
inline bool detect_repetition_loop(const std::vector<int32_t>& gen_ids) noexcept {
    const sample::ServeRows& R = sample::serve_rows();
    const size_t n = gen_ids.size();
    if (n < static_cast<size_t>(R.v[sample::kRowLoopMinLen])) return false;
    for (size_t period = 1; period <= static_cast<size_t>(R.v[sample::kRowLoopMaxPeriod]); ++period) {
        const size_t need_reps = static_cast<size_t>((period <= static_cast<size_t>(R.v[sample::kRowLoopShortPeriod])) ? R.v[sample::kRowLoopShortReps] : R.v[sample::kRowLoopLongReps]);
        if (n < period * need_reps) continue;
        bool match = true;
        for (size_t k = 0; k < period * (need_reps - 1); ++k) {
            if (gen_ids[n - 1 - k] != gen_ids[n - 1 - k - period]) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

/* The numbers of the step. The caller gives them from the data rows of the model and the PC. A value of 0 is "not set": valid() is false. */
struct StepConfig {
    int vocab = 0;        // V: the row width of the logits (the vocabulary without the padding)
    int max_ctx = 0;      // eff_max_ctx: the caller sets it again when a model swap changes it
    int chunk = 0;        // chunk_sz: the read chunk of a step
    int read_slot_rows = 0;   // the most read rows of one slot in one pass (pair.serve.read_slot_rows; 0 = no limit)
    int admit_min = 0;    // the read floor of a slot (a data row; 0 = the even split)
    bool anti_loop = false;
    bool card_tok = false;   // the card token lever (0 or 1): want_logits = 2 for a greedy row with no penalty. Unit MAIN sets it from the one switch resolver.
    int hidden = 0;          // the float count of one image row (m.hidden_size); needed only when a request has image rows
    std::vector<int32_t> stop_ids;   // the end tokens of the model (eos, eot): a data row. MAIN fills it from the facts. Empty: no end token.
    bool valid() const noexcept { return vocab > 0 && max_ctx > 0 && chunk > 0 && read_slot_rows >= 0 && admit_min >= 0; }
};

struct StepHooks {
    std::function<void(Req&, const char*)> req_ending;
    std::function<void(Req&, const char*)> req_ended;
    std::function<void(Req&)> admit_end;
    std::function<int(int budget, int n_active)> shape_budget;
    std::function<int(Req&, int remaining)> read_take;
    std::function<void(Req&)> read_queued;
    std::function<void(const float* lg, int V)> note_logits;
    std::function<void(Req&)> note_loop;
    std::function<void(Req&)> poisoned;
    std::function<void(Req&, int fed, int n_active)> read_fed;
    std::function<bool(Req&)> ckpt_save;
    std::function<bool(Req&, int n)> ckpt_save_inside;
};

/* The rows of ONE slot in the last pass: the batch rows first_row .. first_row + n_rows - 1 (the same index as the rows of strata_fam_out.taps),
 * and pos0 = the position of the first row. A slot has one group (its decode row, or its read rows). */
struct PassSlot {
    int slot = 0;
    int first_row = 0;
    int n_rows = 0;
    int64_t pos0 = 0;
};

class Step {
public:
    StepConfig cfg;
    StepHooks hooks;
    /* The batch flag want_taps (old capture_taps): 1 = the family fills out.taps for the rows of the next pass. The caller sets it; the step does not change it. */
    bool want_taps = false;
    /* The pass count of the batch (old np, the adaptive-depth bind of the loop hook before_batch): 1 = one pass. The caller sets it before each pass; the step does not change it. */
    int n_pass = 1;
    /* The block table of the core (review N1). nullptr: the KV is not paged here (the family keeps it behind step). Else, before the family step, for each slot with rows
     * [pos0, pos0 + n): prepare_write (the room, and the copy of a shared block through copy_block) and set_len(pos0 + n). A refusal is fatal: ERR "kv: <why>", return 1. */
    SessionMem* mem = nullptr;
    SessionMem::CopyBlock copy_block;
    /* The count of the requests that ended on a request fault (THE REQUEST FAULT above). The main puts it in the STATE line when it is not 0. */
    int req_faults = 0;

    /* out: the lines to the server (the same FILE* as Commands, so the order of the lines is kept). log: the log lines (NULL: none). */
    Step(strata_family* fam, std::FILE* out, std::FILE* log, const StepConfig& c) : cfg(c), fam_(fam), out_(out), log_(log) {}

    bool is_stop(int32_t tok) const { return std::find(cfg.stop_ids.begin(), cfg.stop_ids.end(), tok) != cfg.stop_ids.end(); }
    bool loop_hit(const Req& rq) const { return cfg.anti_loop && detect_repetition_loop(rq.gen_ids); }

    /* The one rule of the card token: STRATA_FAM_WANT_TOKEN for a greedy row with no penalty, no reader of the logits, no logprobs and cfg.card_tok; else STRATA_FAM_WANT_LOGITS. */
    int want_for(const Req& rq) const noexcept {
        return (cfg.card_tok && !hooks.note_logits && rq.s.greedy() && !rq.s.penalties() && rq.s.logprobs < 0) ? STRATA_FAM_WANT_TOKEN : STRATA_FAM_WANT_LOGITS;
    }

    /* The result of the last family step (the tap rows for the drafter unit S3). It stays valid until the next pass. */
    const strata_fam_out& last_out() const { return out_rows_; }
    /* The rows of each slot in the last pass (empty when the pass had no row). It stays valid until the next pass. */
    const std::vector<PassSlot>& last_slots() const { return pass_slots_; }

    /* The sampler contract of the family output (ruling section 2.1, rule 2) for the wanted rows: kinds[i] = the want_logits value of out row i.
     * 0: ok. 1: a fatal fault (a missing logits row, too few logits rows; the ERR line is written). 2: a fault of the family against the contract
     * (tok >= 0 for a row that did not ask for the card token, finite NULL, tok >= V; the [one-fault] line and the ERR line are written).
     * run_pass calls it for its pass; the drafter unit S3 calls it for a verify pass: one body.
     * skip (optional, n_want values): skip[wi] != 0 = the row belongs to a slot whose request failed in this step; its content is not read (THE REQUEST FAULT). The row still counts in n_logits. */
    int check_out(const strata_fam_out& o, const std::vector<int>& kinds, const std::vector<char>* skip = nullptr) const {
        const int n_want = static_cast<int>(kinds.size());
        const int V = cfg.vocab;
        if (o.n_logits < n_want) return fatal(proto::fmt("family step gave %d logits rows for %d wanted", o.n_logits, n_want));
        for (int wi = 0; wi < n_want; ++wi) {
            if (skip != nullptr && (*skip)[static_cast<size_t>(wi)] != 0) continue;
            if (o.tok != nullptr && o.tok[wi] >= 0) {
                if (kinds[static_cast<size_t>(wi)] != STRATA_FAM_WANT_TOKEN)
                    return fault(proto::fmt("tok[%d] >= 0 for a row that did not ask for the card token", wi));
                if (o.finite == nullptr) return fault(proto::fmt("tok[%d] >= 0 and finite is NULL", wi));
                if (o.tok[wi] >= V) return fault(proto::fmt("tok[%d] = %d is not below the vocabulary size %d", wi, o.tok[wi], V));
            } else if (o.logits == nullptr) {
                return fatal(proto::fmt("family step gave no logits row %d", wi));
            }
        }
        return 0;
    }

    /* One token line: T <id> for a solo request, BT <slot> <id> for a slot request (old lines 1301-1303 and 1700). */
    void emit_token(const Req& rq, int32_t tok) const {
        proto::emit(out_, rq.is_solo ? proto::line_t(tok) : proto::line_bt(rq.slot, tok));
    }

    /* The end of a request (old finish_req, lines 554-595). The protocol line stands LAST (the order rule at the top of the file). */
    void finish(Req& rq, const char* reason) {
        const double dec_ms = (rq.decode_t0 > 0.0) ? (now_s() - rq.decode_t0) * 1000.0 : 0.0;   // read at the start
        if (hooks.req_ending) hooks.req_ending(rq, reason);
        rq.active = false;
        if (hooks.req_ended) hooks.req_ended(rq, reason);
        if (strata_ot_on()) strata_ot_request_end(static_cast<long long>(rq.generated), static_cast<long long>(rq.prompt_len));   // TRACE-CORE: the LB lines of the request and one LS (trace off = no call)
        strict_request_end(fam_);
        log_done(rq, reason, dec_ms);
        // ---- the work of the request end is done; now the line that the driver waits for ----
        proto::DoneFields d;
        d.generated = rq.generated;
        d.prompt_len = rq.prompt_len;
        d.prompt_ms = rq.prompt_ms;
        d.reason = reason;
        d.drafts_accepted = rq.drafts_accepted;
        d.drafts_offered = rq.drafts_offered;
        d.reused = rq.reused_tokens;
        if (rq.is_solo) {
            d.decode_ms = dec_ms;
            proto::emit(out_, proto::line_done(d));
        } else if (!rq.admitted) {
            d.decode_ms = 0.0;
            proto::emit(out_, proto::line_done(d));
            proto::emit(out_, proto::line_badm(rq.slot, false));
        } else {
            proto::emit(out_, proto::line_bdone(rq.slot, rq.generated, reason, dec_ms, rq.prompt_ms, rq.drafts_offered, rq.drafts_accepted));
        }
    }

    /* One pass over the active slots (old lines 1497-1711). n_active: the count after the plan of the loop.
     * 0: done. 1: a fatal fault; the ERR line is written and the loop must end with exit 1. 2: a fault of the family against the sampler contract
 * (the [one-fault] line and the ERR line are written; exit 2). */
    int run_pass(Slots& slots, int n_active) {
        if (!cfg.valid()) return fatal("step: vocab, max_ctx and chunk must be set");
        const int P = slots.size();
        const int V = cfg.vocab;
        rows_.clear();
        want_.clear();
        want_kind_.clear();
        merged_.clear();
        pass_slots_.clear();
        fed_.assign(static_cast<size_t>(P), 0);

        // The count of decode rows counts only with the wave row on (old line 1519).
        const int wave_on = one_sched_wave_ref();
        int dec_rows = 0;
        if (wave_on) for (int s = 0; s < P; ++s) dec_rows += slots[s].decoding() ? 1 : 0;
        int budget = one_sched_wave_budget(std::max(cfg.chunk, n_active), cfg.chunk, dec_rows, one_sched_run_rows_ref(), wave_on);
        if (hooks.shape_budget) budget = hooks.shape_budget(budget, n_active);
        const double t0 = now_s();

        // First one decode token for each decoding slot (no head-of-line block).
        for (int s = 0; s < P; ++s) {
            Req& rq = slots[s];
            if (!rq.decoding()) continue;
            if (rq.prefill_only || rq.max_new == 0 || rq.cur_pos >= cfg.max_ctx) { finish(rq, "length"); continue; }
            const int kind = want_for(rq);
            push_row(s, rq.cur_pos, rq.next_tok, kind, 0);
            want_.push_back(s);
            want_kind_.push_back(kind);
            --budget;
        }

        // Then the rest of the budget goes to the read rows of the reading slots.
        if (budget > 0) {
            std::vector<int> pf;
            for (int s = 0; s < P; ++s) if (slots[s].active && slots[s].reading()) pf.push_back(s);
            if (!pf.empty()) {
                int per_slot = std::max(1, budget / static_cast<int>(pf.size()));
                if (cfg.admit_min > 0) {   // the read floor of a slot, oldest request first (core rules; 0 = the even split)
                    const int n_take = one_sched_admit_take(cfg.admit_min, budget, static_cast<int>(pf.size()));
                    if (n_take < static_cast<int>(pf.size())) {
                        const int n_all = static_cast<int>(pf.size());
                        std::vector<double> ts(static_cast<size_t>(P));
                        for (int s = 0; s < P; ++s) ts[static_cast<size_t>(s)] = slots[s].t_start;
                        one_sched_admit_select(pf.data(), n_all, n_take, ts.data());
                        pf.resize(static_cast<size_t>(n_take));
                        per_slot = std::max(1, budget / n_take);
                        char ln[160];
                        one_sched_admit_line(ln, sizeof(ln), "FLOOR", cfg.admit_min, budget, n_all, n_take);
                        if (log_ != nullptr) std::fprintf(log_, "%s\n", ln);
                    }
                }
                if (cfg.read_slot_rows > 0 && per_slot > cfg.read_slot_rows) per_slot = cfg.read_slot_rows;
                for (int s : pf) {
                    Req& rq = slots[s];
                    // Ask KEEP before applying the budget: KEEP sees the remaining prompt, then the per-slot budget cuts it.
                    const int remaining = rq.prompt_len - rq.prefill_pos;
                    const int limit = hooks.read_take ? hooks.read_take(rq, remaining) : remaining;
                    int take = std::min(limit, per_slot);
                    // The read stops at the checkpoint position (ckpt_at, else one token before the end of the prompt), so the checkpoint is saved there.
                    // ckpt_at only: when this step reaches the prompt end, the family can keep that state inside the step (save_inside); then the read is not cut.
                    const int ck_at = rq.ckpt_at > 0 ? rq.ckpt_at : rq.prompt_len - 1;
                    if (rq.ckpt_pending && rq.prefill_pos < ck_at && rq.prefill_pos + take > ck_at) {
                        const bool inside = rq.prefill_pos + take == rq.prompt_len && hooks.ckpt_save_inside && hooks.ckpt_save_inside(rq, take);
                        if (!inside) take = ck_at - rq.prefill_pos;
                    }
                    // M3 deferred by ruling FABLE-DSREAD-M3-1335: after is 0 on every read piece. Design rule for the fix: a piece that ends with
                    // after above 0 is never a reusable prefix and is never parked; the prefix ends at the last save point. The cost of after 0 at 111K:
                    // 47,889 experts streamed in a split read against 27,944 in one read (PREFAULT-gates-r0.md Fault 6).
                    const int after = 0;
                    // The image rows of the request (old lines 1566-1574): check, then merge into the batch.
                    int img_base = 0;
                    bool has_img = false;
                    if (!rq.embed_idx.empty() || !rq.embeds.empty()) {
                        if (cfg.hidden <= 0) return fatal("step: hidden must be set for image rows");
                        std::string why;
                        if (!check_image_rows(rq, cfg.hidden, rq.prefill_pos, take, has_img, why))   // the admit checked the whole prompt: a fault here is a fault of the caller
                            return fatal("step: the image rows of slot " + std::to_string(rq.slot) + " changed after the admit: " + why);
                        if (has_img) {
                            img_base = static_cast<int>(merged_.size() / static_cast<size_t>(cfg.hidden));
                            merged_.insert(merged_.end(), rq.embeds.begin(), rq.embeds.end());
                        }
                    }
                    for (int k = 0; k < take; ++k) {
                        const int p_i = rq.prefill_pos + k;
                        const bool is_last = (p_i == rq.prompt_len - 1);
                        const bool need_tok = is_last && !rq.prefill_only && rq.max_new > 0;
                        int32_t row1 = 0;   // 0: the input is the token; k + 1: the input is image row k of the batch embeds
                        if (has_img && rq.embed_idx[static_cast<size_t>(p_i)] >= 0) row1 = img_base + rq.embed_idx[static_cast<size_t>(p_i)] + 1;
                        const int kind = need_tok ? want_for(rq) : STRATA_FAM_WANT_NONE;
                        push_row(s, p_i, rq.prompt_ids[static_cast<size_t>(p_i)], kind, row1, after);
                        if (need_tok) { want_.push_back(s); want_kind_.push_back(kind); }
                    }
                    fed_[static_cast<size_t>(s)] = take;
                    if (hooks.read_queued) hooks.read_queued(rq);
                }
            }
        }

        const int n_want = static_cast<int>(want_.size());
        if (rows_.empty()) return 0;   // every active slot ended in the decode loop above: no family call for an empty batch
        group_slots();
        if (mem != nullptr) {   // review N1: the room and the writable blocks of each slot, before the family writes them
            for (const PassSlot& g : pass_slots_) {
                std::string why;
                if (!mem->prepare_write(g.slot, g.pos0, g.n_rows, copy_block, &why) || !mem->set_len(g.slot, g.pos0 + g.n_rows, &why)) return fatal("kv: " + why);
            }
        }
        strata_fam_batch batch;
        batch.n = static_cast<int>(rows_.size());
        batch.rows = rows_.data();
        batch.n_pass = n_pass;
        batch.embeds = merged_.empty() ? nullptr : merged_.data();
        batch.want_taps = want_taps ? 1 : 0;
        std::memset(&out_rows_, 0, sizeof(out_rows_));
        const bool ot_on = strata_ot_on();   // TRACE-CORE: the clock reads and the put stand behind this local (trace off = the parent step, no work)
        bool any_dec = false, any_fed = false;   // G4A-E2: mark pure prefill passes from actual pass_slots_ (independent of wave_on)
        if (ot_on) {
            for (const PassSlot& g : pass_slots_) {
                if (g.slot >= 0 && g.slot < P && fed_[static_cast<size_t>(g.slot)] > 0) any_fed = true;
                else any_dec = true;
            }
        }
        const bool ot_pf = ot_on && batch.n > 0 && any_fed && !any_dec;
        const int ot_pf_prev = ot_pf ? strata_ot_prefill_set(1) : 0;
        const long long ot_t0 = ot_on ? strata_ot_now_ns() : 0;
        const int step_rc = fam_->step(fam_, &batch, &out_rows_);
        if (ot_pf) (void) strata_ot_prefill_set(ot_pf_prev);
        if (step_rc != 0 && step_rc != STRATA_FAM_STEP_FAULT) return fatal("family step failed");
        if (ot_on) strata_ot_step_one(0, batch.n, static_cast<int>(pass_slots_.size()), static_cast<long long>(rows_[0].pos), strata_ot_now_ns() - ot_t0, n_want, n_pass);
        // THE REQUEST FAULT: the requests that the family names end on one ERR line each; the other slots go on in this pass.
        failed_.assign(static_cast<size_t>(P), 0);
        skip_rows_.assign(want_.size(), 0);
        if (step_rc == STRATA_FAM_STEP_FAULT) {
            const int fc = end_faulted(slots);
            if (fc != 0) return fc;
            for (size_t wi = 0; wi < want_.size(); ++wi) skip_rows_[wi] = failed_[static_cast<size_t>(want_[wi])];
        }
        // The sampler contract of the family (ruling section 2.1, rule 2), checked for all rows (but the rows of a failed slot) before the first sample.
        { const int chk = check_out(out_rows_, want_kind_, &skip_rows_); if (chk != 0) return chk; }
        const double step_ms = (now_s() - t0) * 1000.0;
        if (wave_on && dec_rows > 0) {   // the record of a MIXED step (read rows and decode rows in one card step)
            int rd = 0;
            for (int s = 0; s < P; ++s) rd += fed_[static_cast<size_t>(s)];
            if (rd > 0 && log_ != nullptr)
                std::fprintf(log_, "[one-wave] {\"tp\":\"MIX\",\"rows_read\":%d,\"rows_dec\":%d,\"rows\":%d,\"ms\":%.3f}\n", rd, dec_rows, rd + dec_rows, step_ms);
        }

        // Read progress and PP lines (and the prompt-end checkpoint at prompt_len - 1).
        for (int s = 0; s < P; ++s) {
            const int fed = fed_[static_cast<size_t>(s)];
            if (fed <= 0) continue;
            Req& rq = slots[s];
            for (int k = 0; k < fed; ++k) rq.cached_prefix.push_back(rq.prompt_ids[static_cast<size_t>(rq.prefill_pos + k)]);
            rq.prefill_pos += fed;
            rq.cur_pos = rq.prefill_pos;
            rq.prompt_ms += step_ms;
            if (hooks.read_fed) hooks.read_fed(rq, fed, n_active);
            const int ck_at = rq.ckpt_at > 0 ? rq.ckpt_at : rq.prompt_len - 1;
            if (rq.ckpt_pending && rq.prefill_pos == ck_at) {
                rq.ckpt_pending = false;
                if (hooks.ckpt_save && hooks.ckpt_save(rq))
                    rq.prompt_ckpt_prefix.assign(rq.prompt_ids.begin(), rq.prompt_ids.begin() + rq.prefill_pos);
            } else if (rq.ckpt_pending && ck_at > 0 && rq.prefill_pos > ck_at && rq.prefill_pos - fed < ck_at) {
                // this step read across ck_at: only the save_inside path does that (the stop path ends at ck_at). A read that STARTED after ck_at saved nothing.
                rq.ckpt_pending = false;
                rq.prompt_ckpt_prefix.assign(rq.prompt_ids.begin(), rq.prompt_ids.begin() + ck_at);
            }
            if (rq.is_solo || !rq.admitted) {
                const double ppts = step_ms > 0.0 ? (fed * 1000.0 / step_ms) : 0.0;
                proto::emit(out_, proto::line_pp(rq.prefill_pos, rq.prompt_len, rq.prompt_ms, ppts));
            }
            if ((rq.prefill_only || rq.max_new == 0) && rq.prefill_pos >= rq.prompt_len) finish(rq, "length");
        }

        // The sample: the next token of each slot that has a logits row.
        for (int wi = 0; wi < n_want; ++wi) {
            const int s = want_[static_cast<size_t>(wi)];
            if (failed_[static_cast<size_t>(s)] != 0) continue;   // the request of this slot ended on its ERR line above: its row is not read
            Req& rq = slots[s];
            const bool card = card_row(wi);   // the card made the token and the finite flag: no logits row is read
            const float* lg = card ? nullptr : out_rows_.logits + static_cast<size_t>(wi) * static_cast<size_t>(V);
            const bool fin = card ? (out_rows_.finite[wi] != 0) : sample::finite_logits(lg, V);
            if (!fin) {
                // The state of the slot is poisoned: clear it, so a retry starts clean.
                rq.cached_prefix.clear();
                if (hooks.poisoned) hooks.poisoned(rq);
                fam_->slot_reset(fam_, rq.slot);
                finish(rq, "nonfinite");
                continue;
            }
            const bool just_finished_prefill = (fed_[static_cast<size_t>(s)] > 0);
            if (!just_finished_prefill) {
                rq.cached_prefix.push_back(rq.next_tok);
                ++rq.cur_pos;
            }
            if (rq.max_new == 0) { finish(rq, "length"); continue; }
            if (hooks.note_logits && lg != nullptr) hooks.note_logits(lg, V);
            int32_t tok = card ? out_rows_.tok[wi] : -1;
            if (!card) {   // the sampler changes the row (penalties): it works on a copy, the family keeps its rows
                row_.assign(lg, lg + V);
                tok = sample::sample_logits(row_.data(), V, rq.s, rq.hist, rq.rng);
            }
            rq.next_tok = tok;
            const bool hit_hold = rq.push_token(tok);   // the history, the count and the hold: the one body (core/one_serve_slots.hpp)

            const bool stop = is_stop(tok);
            const bool hit_len = (rq.generated >= rq.max_new);
            const bool hit_ctx = (rq.cur_pos + 1 >= cfg.max_ctx);
            const bool hit_loop = loop_hit(rq);
            if (hit_loop && hooks.note_loop) hooks.note_loop(rq);
            // The order of the end of a request is the order of the reference (engine/src/program/generate.cpp:17222-17226): stop, length (max_new), hold, length (context), loop.
            // The Draft calls use the same order. nullptr: the request goes on.
            const char* why = stop ? "stop" : hit_len ? "length" : hit_hold ? "hold" : hit_ctx ? "length" : hit_loop ? "stop" : nullptr;

            if (rq.is_solo) {
                if (just_finished_prefill) rq.decode_t0 = now_s();
                emit_token(rq, tok);
                if (rq.s.logprobs >= 0) proto::emit(out_, proto::line_lp(lg, V, tok, rq.s.logprobs));
                if (why != nullptr) finish(rq, why);
            } else if (!rq.admitted) {
                // BGEN slot protocol: the first token goes on the control lines (T, DONE, BADM <slot> <cont>); the next tokens stream on the slot lines (BT, BDONE).
                rq.decode_t0 = now_s();
                const bool cont = (why == nullptr);
                if (!rq.slot_read) {
                    proto::emit(out_, proto::line_t(tok));
                    if (rq.s.logprobs >= 0) proto::emit(out_, proto::line_lp(lg, V, tok, rq.s.logprobs));
                }
                const char* fin = why != nullptr ? why : "admit";
                proto::DoneFields d;
                d.generated = rq.slot_read ? 0 : 1;
                d.prompt_len = rq.prompt_len;
                d.prompt_ms = rq.prompt_ms;
                d.reason = fin;
                d.reused = rq.reused_tokens;
                if (!cont && strata_ot_on()) strata_ot_request_end(static_cast<long long>(rq.generated), static_cast<long long>(rq.prompt_len));   // TRACE-FIX F1: no finish call follows, so the LB lines and the LS of this request go out here, before DONE (the order rule)
                if (!cont) {
                    strict_request_end(fam_);
                    log_done(rq, fin, 0.0);
                }
                proto::emit(out_, proto::line_done(d));
                proto::emit(out_, proto::line_badm(rq.slot, cont));
                if (rq.slot_read) proto::emit(out_, proto::line_bt(rq.slot, tok));
                rq.admitted = true;
                if (!cont) {
                    if (rq.slot_read) proto::emit(out_, proto::line_bdone(rq.slot, rq.generated, fin, 0.0, rq.prompt_ms, 0, 0));
                    rq.active = false;
                    if (hooks.admit_end) hooks.admit_end(rq);   // this request ends at the admit (no finish call): the work flag clears only
                }
            } else {
                if (just_finished_prefill) rq.decode_t0 = now_s();
                emit_token(rq, tok);
                if (why != nullptr) finish(rq, why);
            }
        }
        return 0;
    }

private:
    /* One row of the batch. The row is cleared first, so each field that is not set here (verify) is 0: a plain row. */
    void push_row(int slot, int64_t pos, int32_t tok, int want, int32_t embed_row1, int after = 0) {
        strata_fam_row r;
        std::memset(&r, 0, sizeof(r));
        r.slot = slot;
        r.pos = pos;
        r.tok = tok;
        r.want_logits = want;
        r.embed_row1 = embed_row1;
        r.after = after;
        rows_.push_back(r);
    }
    /* 1: the family gave the card token for out row wi (tok[wi] >= 0). */
    bool card_row(int wi) const { return out_rows_.tok != nullptr && out_rows_.tok[wi] >= 0; }

    /* The rows of the batch in groups of one slot (the rows of a slot stand together: its decode row, or its read rows). */
    void group_slots() {
        pass_slots_.clear();
        for (size_t i = 0; i < rows_.size(); ++i) {
            if (!pass_slots_.empty() && pass_slots_.back().slot == rows_[i].slot) { ++pass_slots_.back().n_rows; continue; }
            PassSlot g;
            g.slot = rows_[i].slot;
            g.first_row = static_cast<int>(i);
            g.n_rows = 1;
            g.pos0 = rows_[i].pos;
            pass_slots_.push_back(g);
        }
    }
    /* A fault of the family against the sampler contract: one [one-fault] line, the ERR line, return 2. */
    int fault(const std::string& why) const {
        if (log_ != nullptr) std::fprintf(log_, "[one-fault] family step: %s\n", why.c_str());
        proto::emit(out_, proto::line_err("fatal GPU error: family step: " + why));
        return 2;
    }
    int fatal(const std::string& why) const {
        proto::emit(out_, proto::line_err("fatal GPU error: " + why));
        return 1;
    }
    /* THE REQUEST FAULT: the records of the family (out_rows_.faults) after a step that returned STRATA_FAM_STEP_FAULT. The records are checked first and end nothing when one breaks the
     * contract: a fault of the family, return 2 (the [one-fault] line and the ERR line). Then each named slot ends once (a second record of the slot is ignored), failed_[slot] = 1, and the slot
     * leaves the pass: no read progress, no sample, no entry in last_slots(). 0: done. */
    int end_faulted(Slots& slots) {
        const int P = slots.size();
        const int n = out_rows_.n_faults;
        if (out_rows_.faults == nullptr || n <= 0) return fault("STRATA_FAM_STEP_FAULT names no slot");
        std::vector<char> in_pass(static_cast<size_t>(P), 0);
        for (const PassSlot& g : pass_slots_) in_pass[static_cast<size_t>(g.slot)] = 1;
        for (int i = 0; i < n; ++i) {
            const strata_fam_slot_fault& r = out_rows_.faults[i];
            if (r.slot < 0 || r.slot >= P || in_pass[static_cast<size_t>(r.slot)] == 0) return fault(proto::fmt("fault record %d names slot %d that has no row in this pass", i, r.slot));
            if (r.code != STRATA_FAM_FAULT_REQUEST) return fault(proto::fmt("fault record %d (slot %d) has the unknown code %d", i, r.slot, r.code));
        }
        for (int i = 0; i < n; ++i) {
            const strata_fam_slot_fault& r = out_rows_.faults[i];
            if (failed_[static_cast<size_t>(r.slot)] != 0) continue;
            failed_[static_cast<size_t>(r.slot)] = 1;
            fed_[static_cast<size_t>(r.slot)] = 0;
            fail_request(slots[r.slot], r.why);
        }
        pass_slots_.erase(std::remove_if(pass_slots_.begin(), pass_slots_.end(), [this](const PassSlot& g) { return failed_[static_cast<size_t>(g.slot)] != 0; }), pass_slots_.end());
        return 0;
    }
    /* The end of a failed request: no DONE and no BDONE. The state of the slot is not trusted: the prefix cache is cleared, the hook poisoned runs and the family resets the slot (as for a non-finite row).
     * The same 4 steps as Step::finish (the order rule: hooks, then the line; finish stays as it is, its text is pinned by engine/tests/one/e2/S2.sh). The ERR line is the LAST write of the request.
     * The text of the family cannot split the line: a control character becomes a space. */
    void fail_request(Req& rq, const char* why) {
        rq.cached_prefix.clear();
        if (hooks.poisoned) hooks.poisoned(rq);
        fam_->slot_reset(fam_, rq.slot);
        const char* reason = "fault";
        if (hooks.req_ending) hooks.req_ending(rq, reason);
        rq.active = false;
        if (hooks.req_ended) hooks.req_ended(rq, reason);
        if (strata_ot_on()) strata_ot_request_end(static_cast<long long>(rq.generated), static_cast<long long>(rq.prompt_len));
        std::string text = (why != nullptr && why[0] != 0) ? why : "no reason";
        for (char& c : text) if (static_cast<unsigned char>(c) < 32 || c == 127) c = ' ';
        ++req_faults;
        strict_request_end(fam_);
        proto::emit(out_, proto::line_err(proto::fmt("request fault: slot %d: %s", rq.slot, text.c_str())));
    }
    void log_done(const Req& rq, const char* reason, double dec_ms) const {
        if (log_ == nullptr) return;
        std::fprintf(log_, "[one-serve] done cmd=%s slot=%d gen=%d prompt=%d reused=%d prompt_ms=%.1f decode_ms=%.1f reason=%s\n",
                     rq.is_solo ? "GEN" : "BGEN", rq.slot, rq.generated, rq.prompt_len, rq.reused_tokens, rq.prompt_ms, dec_ms, reason);
    }

    strata_family* fam_;
    std::FILE* out_;
    std::FILE* log_;
    std::vector<strata_fam_row> rows_;
    std::vector<int> want_;
    std::vector<int> want_kind_;   // the want_logits value of each out row
    std::vector<float> merged_;    // batch.embeds: the image rows of the reading slots
    std::vector<int> fed_;
    std::vector<char> failed_;      // THE REQUEST FAULT: failed_[slot] = 1 when the request of the slot ended on a request fault in this pass
    std::vector<char> skip_rows_;   // skip_rows_[k] = 1 when out row k belongs to a failed slot
    std::vector<PassSlot> pass_slots_;
    std::vector<float> row_;
    strata_fam_out out_rows_ = strata_fam_out();
};

}  // namespace serve
}  // namespace one
}  // namespace strata

#endif  // STRATA_ONE_SERVE_STEP_HPP
