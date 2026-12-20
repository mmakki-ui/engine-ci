/* core/one_serve.hpp - one/e2 unit S2 STEP: the loop of the one serve engine (the order of the old main loop, lines 901-1060 and 1707-1714). ASD-STE100.
 * Host code only (C++17). No model name, no PC value, no env read, no engine type.
 * Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 2 (part SERVE) and section 6 (units S1, S2, S3, KEEP).
 *
 * The loop calls the parts, in this order, and holds no rule of its own:
 *   1  Slots::unpark_all                  (S1)   the slots that waited for one pass run again
 *   1b no active slot, no quit, no swap/deferred line, no queued line: settle::hook_run (idle settle; cancels on incoming line or EOF)
 *   2  Commands::pump                     (S1)   the queue: wait with no active slot, else read what is queued
 *   3  Commands::cancel_pass(Step::finish) (S1, S2) each cancelled request ends; its line is written LAST (the order rule of one_serve_step.hpp)
 *   4  no active slot: hooks.idle, then the end test Commands::idle_end (S1)
 *   5  hooks.plan                                which slots take part in this pass (the scheduler glue: unit I-LOOP, with the core rules of one_sched.hpp)
 *   6  hooks.draft                               the drafter pass (unit S3 DRAFT: propose, verify, accept, commit, result); it may do the whole pass
 *   7  hooks.before_batch                        the last change of the slot set before the batch is built (the pass count bind)
 *   8  Step::run_pass                     (S2)   the batch, the family step, PP lines, the sample, the T, BT, DONE, BDONE and BADM lines
 *   9  hooks.after_pass                          after each run_pass that returned 0: the rows of each slot of that pass (Step::last_slots; unit S3 observes every slot)
 *  10  hooks.at_end                              after a normal end of the loop: the park store writes its list (unit KEEP); a fatal fault runs no at_end
 * The same FILE* goes to Commands and to Step, so the lines keep their order.
 * A request fault (unit U-FAULT-CORE; a family step that returns STRATA_FAM_STEP_FAULT, core/one_family.hpp) is NOT a fault of the loop: Step::run_pass ends the failed request on one ERR line, goes on with the
 * other slots and returns 0, so run() goes on and the exit code stays 0. Only a step that returns another non-zero value is fatal (return 1 below). The slots of a failed request are not in the list of after_pass.
 * Return of run(): 0 = the loop ended normally (QUIT or the end of the input with no work); 1 = a fatal fault (an ERR line is written);
 * 2 = a fault of the family against the sampler contract (a [one-fault] line and an ERR line are written; see one_serve_step.hpp, WHO SAMPLES).
 * The draft hook gives the same codes: kDraftFatal = 1, kDraftFault = 2 (a contract fault of the family in a verify pass).
 *
 * Which hook belongs to which later unit:
 *   plan         unit I-LOOP (the dpsser, PFX first step and msf glue, old lines 1062-1244), later each family with its own policy; the serial slice is the object SchedPlan (unit U13)
 *   draft        unit S3 DRAFT (old lines 1245-1496: forest verify and the fast path)
 *   before_batch unit I-LOOP (the pass count bind, old lines 1500-1511; it sets Step::n_pass, Step::want_taps)
 *   after_pass   every family with a drafter (unit S3 DRAFT: the observe of the tap rows of each slot of a plain pass)
 *   idle         unit KEEP (the swap of the drafter and the model at an idle moment, old lines 941-1058)
 *   at_end       unit KEEP (the park store stop pass, old lines 1712-1714)
 * Not in this file, on purpose: the start of the engine (config, probes, the park store object: unit MAIN and KEEP). */
#ifndef STRATA_ONE_SERVE_HPP
#define STRATA_ONE_SERVE_HPP

#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "../opt/one_ser.hpp"      // one_ser_state: the slice state of the serial plan (SchedPlan)
#include "../opt/one_settle.hpp"   // strata::one::settle::hook_run: the ONE idle settle entry
#include "one_proto.hpp"
#include "one_serve_slots.hpp"
#include "one_serve_step.hpp"

namespace strata {
namespace one {
namespace serve {

/* The values of the idle hook and of the draft hook. */
enum { kIdleNone = 0, kIdleContinue = 1, kIdleBreak = 2 };
enum { kDraftNo = 0, kDraftDone = 1, kDraftFatal = -1, kDraftFault = -2 };   /* Fatal: run() returns 1. Fault: a contract fault of the family; run() returns 2. */

/* The INFO line and the READY line (old lines 515-521). kv: the pairs of the INFO line, as the family gives them (the data of the model). */
inline void announce(std::FILE* out, const std::vector<std::pair<std::string, std::string> >& kv, int max_ctx) {
    proto::emit(out, proto::line_info(kv));
    proto::emit(out, proto::line_ready(max_ctx));
}

struct LoopHooks {
    /* The slot set of this pass. It may park slots through Slots::park and change n_active and sole. No hook: all active slots take part. */
    std::function<void(Slots&, int& n_active, int& sole)> plan;
    /* The drafter pass for the slot set. kDraftDone: the pass is done (the loop goes to the top). kDraftFatal: the hook wrote the ERR line; the loop returns 1.
     * kDraftFault: the family broke the sampler contract in a verify pass (the hook wrote the [one-fault] line and the ERR line); the loop returns 2. */
    std::function<int(Slots&, int n_active, int sole)> draft;
    /* After the draft hook said no: the last change of the slot set before the batch. */
    std::function<void(Slots&, int n_active, int sole)> before_batch;
    /* No active slot. kIdleContinue: the hook did work (a swap); go to the loop top. kIdleBreak: end the loop. kIdleNone: go to the end test. */
    std::function<int()> idle;
    /* After each Step::run_pass that returned 0 (also a pass with no row: an empty list; never after a draft pass). pass: the rows of each slot in that pass
     * (PassSlot: slot, first_row, n_rows, pos0; the same row index as Step::last_out() taps). The slots may have ended in the pass. A slot whose request failed in the pass (request fault) is not in the list. */
    std::function<void(Slots&, const std::vector<PassSlot>& pass)> after_pass;
    /* The loop ended. */
    std::function<void(Slots&)> at_end;
};

/* U13 CORE-SER (desk/qwen4/plan/rulings/RULING-L-DPSSER.md section 3): the serial slice of the plan hook, for a model that gives the 2 data rows
 * pair.sched.ser and pair.sched.ser_slice. A family whose backend runs ONE session in a step (the card form "P sessions on one card slot") needs a step of
 * one slot. This object makes it, in the order of the old loop (ink_serve.h:1090-1119): (1) fill the slot rows, (2) does the slice end? then the next lead
 * and a count of the slice, (3) park each other active slot (the loop unparks it at its top), n_active = 1, sole = lead, (4) bind(lead), (5) count the step.
 * It holds NO rule of its own: the two decisions are the core rules one_sched_slice_ends and one_sched_next_lead (one_sched.hpp); the park is Slots::park;
 * the state is one_ser_state (opt/one_ser.hpp). It does not call one_ser_step, because that function orders the slots by index and the old loop by start time.
 * st.lead_id holds the SLOT number of the lead here (the old ds.lead). ser 0 = the object does nothing (the parent loop). It holds no model name. */
struct SchedPlan {
    int ser = 0;     /* the row pair.sched.ser: 0 or 1 */
    int slice = 0;   /* the row pair.sched.ser_slice: the steps of a slice; 0 = to the end of the request */
    one_ser_state st;
    std::function<void(int slot)> bind;   /* binds the session of the lead in the backend (the family gives it: Draft::hooks.bind) */
    /* ID3 U-PLAN (desk/qwen4/plan/rulings/RULING-ID3-UNITS.md section 3): the K cap and the read-first pick of the policy forest (old ink_serve.h:1152-1237).
     * keep: the row pair.sched.keep, the most active slots of a pass; 0 = off. resident: the slot is on the card (no call = each slot is resident). */
    int keep = 0;
    std::function<bool(int slot)> resident;
    long long keep_cuts = 0, read_first = 0;

    /* The end of a request (Step::hooks.req_ending): when the lead ends, the lead is gone and the slice count is 0 (the old dpsser_req_end, ink_trace.h:1136).
     * Without it, a new request in the slot of the lead would go on as the lead, and the slice count of the dead request would stay. */
    void end(int slot) {
        if (ser != 0 && st.lead_id == slot) { st.lead_id = -1; st.slice_steps = 0; }
    }

    /* The plan hook body. n_active and sole change as the slice says. No effect when ser is 0, or the table has one slot. */
    void plan(Slots& slots, int& n_active, int& sole) {
        const int P = slots.size();
        if (ser == 0 || P <= 1 || n_active <= 0) return;
        std::vector<one_sched_slot> sl;
        slots.fill_sched(sl);
        const int ld = static_cast<int>(st.lead_id);
        const bool lead_ok = st.lead_id >= 0 && ld < P && slots[ld].active;
        int lead = lead_ok ? ld : -1;
        if (one_sched_slice_ends(lead_ok ? 1 : 0, slice, st.slice_steps, n_active)) {
            const int nl = one_sched_next_lead(sl.data(), P, ld, lead_ok ? 1 : 0);
            if (nl < 0) return;
            if (nl != ld) ++st.slices;
            lead = nl;
            st.lead_id = nl;
            st.slice_steps = 0;
        }
        for (int s = 0; s < P; ++s)
            if (s != lead && slots[s].active) { slots.park(s); ++st.parked; }
        n_active = 1;
        sole = lead;
        if (bind) bind(lead);
        ++st.slice_steps;
        ++st.steps;
    }

    /* The K cap and the read-first pick, after plan(). No effect when keep is 0 or no slot is active. It holds NO rule of its own: the two decisions are the core
     * rules one_sched_keep and one_sched_oldest (one_sched.hpp); the park is Slots::park. */
    void keep_k(Slots& slots, int& n_active, int& sole) {
        const int P = slots.size();
        if (keep <= 0 || n_active <= 0) return;
        if (n_active > keep) {                                   // old ink_serve.h:1154-1187
            std::vector<one_sched_slot> sl;
            slots.fill_sched(sl);
            for (int s = 0; s < P; ++s) sl[static_cast<size_t>(s)].resident = (!resident || resident(s)) ? 1 : 0;
            std::vector<unsigned char> kp(static_cast<size_t>(P));
            one_sched_keep(sl.data(), P, keep, kp.data());
            for (int s = 0; s < P; ++s) if (kp[static_cast<size_t>(s)] == ONE_SCHED_KEEP_RES && bind) bind(s);   // the LRU bump, old :1165
            n_active = 0;
            sole = -1;
            for (int s = 0; s < P; ++s) {
                if (!slots[s].active) continue;
                if (kp[static_cast<size_t>(s)] == ONE_SCHED_KEEP_NO) { slots.park(s); ++st.parked; } else { ++n_active; sole = s; }
            }
            ++keep_cuts;
        }
        if (n_active == 1) { if (bind) bind(sole); return; }     // old :1188-1189
        std::vector<one_sched_slot> sl;                          // old :1190-1195, 1231-1237: the oldest reading slot runs alone
        slots.fill_sched(sl);
        const int rs = one_sched_oldest(sl.data(), P, 1, nullptr);
        if (rs < 0) return;                                      // all slots write: the draft hook forms the forest
        for (int s = 0; s < P; ++s) if (s != rs && slots[s].active) { slots.park(s); ++st.parked; }
        n_active = 1;
        sole = rs;
        if (bind) bind(rs);
        ++read_first;
    }
};

class Serve {
public:
    LoopHooks hooks;

    Serve(Slots& slots, Commands& cmds, Step& step, Intake& in) : slots_(slots), cmds_(cmds), step_(step), in_(in) {}

    int run() {
        int rc = 0;
        while (true) {
            slots_.unpark_all();
            if (!slots_.any_active() && !cmds_.quit_requested() && !cmds_.is_busy() && in_.arm_idle())
                (void) strata::one::settle::hook_run(in_.idle_cancel());
            if (cmds_.pump(in_) != 0) break;
            cmds_.cancel_pass([this](Req& rq, const char* why) { step_.finish(rq, why); });
            int sole = -1;
            int n_active = slots_.count_active(&sole);
            if (n_active == 0) {
                if (hooks.idle) {
                    const int act = hooks.idle();
                    if (act == kIdleContinue) continue;
                    if (act == kIdleBreak) break;
                }
                if (cmds_.idle_end(in_)) break;
                continue;
            }
            if (hooks.plan) hooks.plan(slots_, n_active, sole);
            if (hooks.draft) {
                const int d = hooks.draft(slots_, n_active, sole);
                if (d < 0) { rc = (d == kDraftFault) ? 2 : 1; break; }   // the code of the hook: 1 a fatal fault, 2 a contract fault of the family
                if (d == kDraftDone) continue;
            }
            if (hooks.before_batch) hooks.before_batch(slots_, n_active, sole);
            const int pr = step_.run_pass(slots_, n_active);
            if (pr != 0) { rc = pr; break; }   // 1: a fatal fault; 2: a fault of the family against the sampler contract
            if (hooks.after_pass) hooks.after_pass(slots_, step_.last_slots());
        }
        if (rc == 0 && hooks.at_end) hooks.at_end(slots_);   // a fatal fault returns at once (as the old loop): no stop pass
        return rc;
    }

private:
    Slots& slots_;
    Commands& cmds_;
    Step& step_;
    Intake& in_;
};

}  // namespace serve
}  // namespace one
}  // namespace strata

#endif  // STRATA_ONE_SERVE_HPP
