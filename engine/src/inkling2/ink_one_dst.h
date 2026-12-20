// ink_one_dst.h - unit U3 I-DS (RULING-GENERATE-ILOOP.md section 2.3 row U3): the REAL engine type `DsT` of the `dspark` drafter object (ink_one_dr.h, INK_ONE_DSPARK) over the
// Inkling2 DSpark (cuda/ink_dspark.cuh, struct InkDSpark). ASD-STE100. Host code. Header only. Nothing in the engine includes this file yet (unit U4 / I-LOOP does).
// Test: tests/one/e3/I-DSPARK.sh (part 5): a stub environment fails each guard one at a time and the gate gives no draft.
//
// What the object needs from DsT (ink_one_dr.h, the text above struct InkDsparkNet):  ready, gate, draft8, ingest, reset_slot, and the mask kGateGuards.
//   ready()      = InkDSpark::ready (the drafter is loaded).
//   gate()       = the guards and the side effects of ink_cuda_backend.cu:1603-1621 (dspark_draft before draft_block8), the SAME ORDER, the same short cuts. The sequence is HERE (host code),
//                  so a host test can prove the order and each guard. The 15 items are the bits of ink_one_gate.h.
//   draft8()     = InkDSpark::draft_block8 (7 draft ids and their confidence).
//   ingest()     = a NO-OP. The BACKEND owns the read of the tap rows (RULING-GENERATE-ILOOP.md 2.2; ink_one_port.h item 5). One read for each row: the backend, inside forward_batch.
//   reset_slot() = the drafter context of the slot is void (ink_cuda_backend.cu:794: the slot is not bound any more). It touches no KV and no runner state: the family slot_reset does that.
//   kGateGuards  = ink_one_gate::kAll. The type states it and the compile time check below holds it.
//
// The state that the 15 items read and write is private state of the card backend (initialized_, dps_bound_, dspark_slot_, dps2_*, e2_, runner_, the b1/drc/pln plain positions).
// So DsT does not touch it: it calls ONE method of GateEnv for each item. GateEnv is the small interface that the card backend gives (a nested adapter class of the CUDA backend,
// unit U4 or the box unit, because the CUDA file cannot be built on the host). Each method has the old lines in its comment: the adapter moves those lines, it adds no rule.
// Return value of a guard method: true = the old code goes on; false = the old `return 0` (no draft in this step).
#pragma once

#include <cstdint>

#include "ink_one_gate.h"

namespace ink_one_dst {

class GateEnv {
public:
    virtual ~GateEnv() = default;
    // item 1, cu:1603-1604 (G+S). `if (dps2_n_ > 0) { if (!dps2_map(slot)) return 0; ...`. With dps2_n_ == 0 the method does nothing and gives true. The call maps the slot.
    virtual bool gate_dps2_map(int slot) = 0;
    // item 2, cu:1605 (S). `dps2_hi_ = max(dps2_hi_, min(eff_max_ctx_, anchor_pos + 13))`, only when dps2_n_ > 0.
    virtual void gate_dps2_hi(int anchor_pos) = 0;
    // item 3, cu:1607, first part (G). `initialized_ && !model_.ls_active && dspark_ && dspark_->ready`.
    virtual bool gate_ready() = 0;
    // item 4, cu:1607, second part (G). `slot == dps_bound_ && dspark_slot_ == dps_bound_`.
    virtual bool gate_bound_slot(int slot) = 0;
    // item 5, cu:1608 (G). `!df2_`: the DSpark holds no context under INK_DF2.
    virtual bool gate_df2_off() = 0;
    // item 6, cu:1609 (G). `anchor_pos > 0 && anchor_pos + 8 < eff_max_ctx_ && anchor_pos + 8 < dspark_->max_ctx`.
    virtual bool gate_pos_range(int anchor_pos) = 0;
    // item 7, cu:1610 (S). `if (e2_ && ink_e2::tm1()) e2_->tm1_note(slot, anchor_pos + 7)`.
    virtual void gate_tm1_note(int slot, int anchor_pos) = 0;
    // item 8, cu:1611 (S). `if (e2_) e2_->on_step(anchor_pos + 7, 8)`: the plan before the KV check.
    virtual void gate_e2_plan(int anchor_pos) = 0;
    // item 9, cu:1612 (S). `if (ink_trace::kvseen()) ink_trace::kvseen_step(*runner_, anchor_pos + 7, 8, "draft")`.
    virtual void gate_kvseen(int anchor_pos) = 0;
    // item 10, cu:1613-1616 (G+S). ink/dsr: `anchor_pos + 8 > dsr_glob_cap() && !ensure_ctx_cap(anchor_pos + 8)`: ++dsr_capped_steps and false. Otherwise true.
    virtual bool gate_dsr_cap(int anchor_pos) = 0;
    // item 11, cu:1617 (G). ink/dsr: `anchor_pos > dspark_->valid_upto` gives false.
    virtual bool gate_dsr_valid(int anchor_pos) = 0;
    // item 12, cu:1618 (G+S). `runner_->ensure_global_kv_cap(anchor_pos + 8) && dspark_->ensure_ctx_cap(anchor_pos + 8)` in this order (the calls grow the caps).
    virtual bool gate_kv_caps(int anchor_pos) = 0;
    // item 13, cu:1619 (G). ink/b1 CTL: `anchor_pos == ink_b1_ctl_plain_pos_` gives false (the plain word of this step).
    virtual bool gate_b1_ctl(int anchor_pos) = 0;
    // item 14, cu:1620 (G). ink/drc: the same with ink_drc_plain_pos_.
    virtual bool gate_drc(int anchor_pos) = 0;
    // item 15, cu:1621 (G). ink/pln: the same with ink_pln_plain_pos_.
    virtual bool gate_pln(int anchor_pos) = 0;
    // The drafter context of the slot is void: `if (slot == dps_bound_) { dspark_slot_ = -1; tree_snap_ready_ = false; }` (cu:794). Not the KV, not the runner.
    virtual void drafter_reset(int slot) = 0;
};

// Ds = InkDSpark (or a stub with the same 2 members): `bool ready` (a field) and `void draft_block8(int32_t anchor_tok, int apos, int32_t* ids7, float* conf7)`.
template <class Ds>
class DsT {
public:
    static constexpr unsigned kGateGuards = ink_one_gate::kAll;   // this gate holds all 15 items (the sequence in gate() below)

    DsT(GateEnv& env, Ds& ds) : env_(env), ds_(ds) {}

    bool ready() const { return ds_.ready; }

    // The old range cu:1603-1621, the same order and the same short cuts. The old code ran with `int anchor_pos`; a position above INT32_MAX cannot occur (no draft).
    bool gate(int slot, int64_t anchor_pos) {
        if (anchor_pos > INT32_MAX) return false;
        const int p = static_cast<int>(anchor_pos);
        if (!env_.gate_dps2_map(slot)) return false;               // 1
        env_.gate_dps2_hi(p);                                      // 2
        if (!env_.gate_ready()) return false;                      // 3
        if (!env_.gate_bound_slot(slot)) return false;             // 4
        if (!env_.gate_df2_off()) return false;                    // 5
        if (!env_.gate_pos_range(p)) return false;                 // 6
        env_.gate_tm1_note(slot, p);                               // 7
        env_.gate_e2_plan(p);                                      // 8
        env_.gate_kvseen(p);                                       // 9
        if (!env_.gate_dsr_cap(p)) return false;                   // 10
        if (!env_.gate_dsr_valid(p)) return false;                 // 11
        if (!env_.gate_kv_caps(p)) return false;                   // 12
        if (!env_.gate_b1_ctl(p)) return false;                    // 13
        if (!env_.gate_drc(p)) return false;                       // 14
        if (!env_.gate_pln(p)) return false;                       // 15
        return true;
    }

    void draft8(int32_t anchor_tok, int64_t anchor_pos, int32_t* ids7, float* conf7) { ds_.draft_block8(anchor_tok, static_cast<int>(anchor_pos), ids7, conf7); }

    // NO-OP (ruling 2.2): the backend owns the tap rows. The object (ink_one_dr.h) does not call it; the member exists so that the type meets the contract of the object.
    template <class TapPtrsT>
    void ingest(int /*slot*/, const TapPtrsT& /*taps*/, int /*p0*/, int /*n*/) {}

    void reset_slot(int slot) { env_.drafter_reset(slot); }

private:
    GateEnv& env_;
    Ds& ds_;
};

// The compile time check of the contract (the same test as ink_one_port.h gate_contract_met, here without that header): an adapter writes static_assert(ink_one_dst::gate_holds_all<Adapter>(), "...").
template <class T>
constexpr bool gate_holds_all() { return T::kGateGuards == ink_one_gate::kAll; }

}  // namespace ink_one_dst
