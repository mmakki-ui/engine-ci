// one/opt/one_ser_state.hpp - the state of the serial slice (policy "ser"): the lead and the slice counts. ASD-STE100. Host code, no model name.
// Lifted from opt/one_ser.hpp with no change (HOST-I, rows E5-R3-INK-027 and 028): the old Inkling2 loop holds this ONE struct, and it declares no
// second slice state. The users: opt/one_ser.hpp (the DeepSeek loop), core/one_serve.hpp SchedPlan (the one loop), inkling2/ink_serve.h (the old loop).
#pragma once

namespace strata::one {

struct one_ser_state {
    long long lead_id = -1;      // the session that holds the step (an engine id: a request id)
    long long slice_steps = 0, slices = 0, steps = 0, parked = 0;
};
inline one_ser_state& one_ser_st() { static one_ser_state s; return s; }

}  // namespace strata::one
