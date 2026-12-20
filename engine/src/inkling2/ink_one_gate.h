// ink_one_gate.h - the guards of the DSpark gate (E34-FIX item 4, E34-WAVE2-r1-opus section 5). ASD-STE100. Host code. Header only. It holds constants and 2 inline functions.
// The old function dspark_draft (ink_cuda_backend.cu:1597-1648) runs a list of guards and side effects BEFORE it calls draft_block8 (lines 1603-1621).
// The object `dspark` (ink_one_dr.h, INK_ONE_DSPARK) calls ONE function of its engine type, `gate(slot, anchor_pos)`, in place of that whole range.
// So the gate of the real engine type MUST hold ALL guards and ALL side effects of the range, in the same order. A gate that holds fewer gives a draft in a step where the old
// code gave the plain word (a wrong draft, a write past a cap) or loses a side effect (the plan, the trace, the cap growth).
// The engine type states which guards its gate holds: `static constexpr unsigned kGateGuards`, a mask of the bits below. The object refuses to open (a REFUSED record) when the mask
// is not kAll. A real adapter adds `static_assert(ink_one_port::gate_contract_met<Adapter>(), "...")` (ink_one_port.h) so the build fails at once.
// The mask is a declaration: the proof that each guard works is the test of the adapter (a guard turned on, one at a time, gives no draft). Test of the object: tests/one/e3/I-DSPARK.sh.
#pragma once

namespace ink_one_gate {

// One bit for each guard (G) and each side effect (S) of ink_cuda_backend.cu:1603-1621, in the order of the old code.
enum Guard : unsigned {
    kDps2Map   = 1u << 0,    // G+S cu:1603-1604: ink/dpsser2: dps2_map(slot) false = no draft; the call maps the slot
    kDps2Hi    = 1u << 1,    // S    cu:1605: dps2_hi_ = max(dps2_hi_, min(eff_max_ctx_, anchor_pos + 13))
    kReady     = 1u << 2,    // G    cu:1607: initialized_, no model_.ls_active, dspark_ and dspark_->ready
    kBoundSlot = 1u << 3,    // G    cu:1607: slot == dps_bound_ and dspark_slot_ == dps_bound_
    kDf2Off    = 1u << 4,    // G    cu:1608: ink/df2: the DSpark holds no context under INK_DF2
    kPosRange  = 1u << 5,    // G    cu:1609: anchor_pos > 0; anchor_pos + 8 below eff_max_ctx_ and below dspark_->max_ctx
    kTm1Note   = 1u << 6,    // S    cu:1610: e2_->tm1_note(slot, anchor_pos + 7) when ink_e2::tm1()
    kE2Plan    = 1u << 7,    // S    cu:1611: e2_->on_step(anchor_pos + 7, 8), the plan before the KV check
    kKvSeen    = 1u << 8,    // S    cu:1612: ink_trace::kvseen_step for the draft
    kDsrCap    = 1u << 9,    // G+S  cu:1613-1616: ink/dsr: above the cap and no growth = no draft; ++dsr_capped_steps
    kDsrValid  = 1u << 10,   // G    cu:1617: ink/dsr: anchor_pos above valid_upto = no draft
    kKvCaps    = 1u << 11,   // G+S  cu:1618: ensure_global_kv_cap and ensure_ctx_cap (they grow the caps); a failure = no draft
    kB1Ctl     = 1u << 12,   // G    cu:1619: ink/b1 CTL: the plain word of this step
    kDrc       = 1u << 13,   // G    cu:1620: ink/drc: the plain word of this step
    kPln       = 1u << 14    // G    cu:1621: ink/pln: the plain word of this step
};
// Enums, not variables: an object that includes this header holds no data symbol (the test of ink_one_port.h checks it).
enum : int { kCount = 15 };
enum : unsigned { kAll = (1u << 15) - 1u };

// The name of the guard of bit i (0 .. kCount - 1): the key of the fault text.
inline const char* name(int i) {
    switch (i) {
        case 0: return "dps2_map (cu:1603-1604)";
        case 1: return "dps2_hi (cu:1605)";
        case 2: return "ready (cu:1607)";
        case 3: return "bound_slot (cu:1607)";
        case 4: return "df2_off (cu:1608)";
        case 5: return "pos_range (cu:1609)";
        case 6: return "tm1_note (cu:1610)";
        case 7: return "e2_plan (cu:1611)";
        case 8: return "kvseen (cu:1612)";
        case 9: return "dsr_cap (cu:1613-1616)";
        case 10: return "dsr_valid (cu:1617)";
        case 11: return "kv_caps (cu:1618)";
        case 12: return "b1_ctl (cu:1619)";
        case 13: return "drc (cu:1620)";
        case 14: return "pln (cu:1621)";
        default: return "?";
    }
}

// The name of the first guard that the mask `declared` does not hold, or nullptr when it holds all.
inline const char* first_missing(unsigned declared) {
    for (int i = 0; i < kCount; ++i)
        if ((declared & (1u << i)) == 0) return name(i);
    return nullptr;
}

}  // namespace ink_one_gate
