// engine/src/inkling2/ink_df2g.h - ink/df2g (lever DF2G, unit wf28/gguf, 28 Nov 2026): the DFlash2 drafter on a GGUF target that has
// no DSpark tensors, in the form of set v10 (INK_DF2=1, INK_DF2_NO_DSPARK=1). Host code only (no CUDA types). ASD-STE100.
// INK_DF2G=1 (read one time, 0 / 1, default 0; active only with INK_DF2=1 and INK_DF2_NO_DSPARK=1):
//   - the GGUF loader does not look for a companion dspark-*.gguf / mtp.safetensors file (an explicit --dspark file loads as in the parent);
//     the drafter flag is set with no DSpark tensor, so no dflash tensor goes into section 1 or onto the card;
//   - the tap list comes from INK_TAP_VISITS (no list in code: ink_manifest.h, DrafterSpec target_visits); the runner takes it with no
//     DSpark fuse tensor (the DFlash2 fc.weight reads the 4 taps);
//   - the backend makes the DSpark object in the no-buffer form (nods), so DFlash2 drafts; outside the one-slot one-GPU scope of
//     INK_DF2_NO_DSPARK the object is not ready (no drafter, plain decode).
// Scope: the CUDA backend on one GPU. Unset: each hook gives the parent value (off = the parent path). Records: one "[ink-df2g] {...}"
// JSON line a hook that acts.
#pragma once

#include <cstddef>
#include <cstdio>
#include <string>

#include "ink_trace.h"

namespace ink_df2g {

inline bool sw() {   // INK_DF2G=1 alone: the name prefix fix of the GGUF drafter branch (E7, E8) for any drafter mode
    static const bool v = ink_trace::env_int("INK_DF2G", 0, 1, 0) == 1;
    return v;
}
inline bool on() {   // INK_DF2G=1 with INK_DF2=1 and INK_DF2_NO_DSPARK=1: the DFlash2 path with no DSpark tensors
    static const bool v = ink_trace::df2_no_dspark() && sw();
    return v;
}
// The GGUF loader hook (ink_gguf_loader.h step 3): no auto-find of a drafter file; the drafter flag with no DSpark tensor. One LOAD record.
inline void gguf_mark(bool& present, std::size_t n_list) {
    present = true;
    std::fprintf(stderr, "[ink-df2g] {\"v\":1,\"tp\":\"LOAD\",\"auto_find\":\"skipped\",\"dspark_tensors\":0,\"list\":%zu}\n", n_list);
}
// The runner hook (ink_taps_resolve): the tap list is taken with no fuse tensor. One TAPS record.
inline void taps_mark(int n, const std::string& src) {
    std::fprintf(stderr, "[ink-df2g] {\"v\":1,\"tp\":\"TAPS\",\"n\":%d,\"src\":\"%s\",\"fuse\":\"none\"}\n", n, src == "env" ? "env" : (src == "manifest" ? "manifest" : "none"));
}
// The backend hook: outside the scope of INK_DF2_NO_DSPARK (ds_cut_want false: more than one slot or GPU, a layer split, INK_DSPW or
// INK_TAPX) the nods object is not ready. One SCOPE record.
inline void scope_off(bool& ready) {
    ready = false;
    std::fprintf(stderr, "[ink-df2g] {\"v\":1,\"tp\":\"SCOPE\",\"drafter\":\"off\",\"why\":\"outside the INK_DF2_NO_DSPARK scope (ds_cut_want 0)\"}\n");
}

}  // namespace ink_df2g
