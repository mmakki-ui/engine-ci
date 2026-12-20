// ink_one.h - one/core1: the Inkling2 adapter of core/one_core.hpp (ONE ENGINE merge step 1, 28 Nov 2026).
// The core is the same file in the DeepSeek tree. This file gives the facts of this engine: the manifest of the model file that
// InkModelFile::open() read, and the request. The fact names of the manifest are the keys of the DeepSeek pack file where the
// meaning is the same (num_hidden_layers, n_routed_experts, num_experts_per_tok, hidden_size), so one profile serves both engines.
// One hook line in ink_main.cpp calls apply() after the manifest and before the backend. STRATA_ONE_PROFILE unset: true at once.
#pragma once

#include <cstdio>
#include <cstdlib>

#include "../one/core/one_core.hpp"
#include "ink_one_params.h"   // one/core5: 3-file calibration + unified parameter registry
#include "ink_backend.h"
#include "ink_manifest.h"
#include "ink_one_sizes.h"   // one/wp3: the size guard

namespace ink_one {

// The switches that this engine reads before the hook (main(), the file loaders, and the upstream reader
// engine/src/quant/isa.cpp). A profile row for one of them is a fault.
inline constexpr const char* kEarly = "IK2_EP_SPLIT,IK2_GPUS,INK_FAMILY,STRATA_FORCE_ISA";

// v3: the Inkling2 names of the two core switches. The lever list of the build tool takes only INK_ switch names
// (job-build-ink-lev.sh:94), so a lever row gives INK_ONE_PROFILE and INK_ONE_PC. A STRATA_ name that is set wins.
// Both names unset: nothing is set (the parent path).
inline void alias(const char* ink_name, const char* core_name) {   // one/core5: zero env writes
    (void) ink_name; (void) core_name;
}

// On: delegated to CORE5 ink_one_params (no env writes).
inline bool on() {   // one/core5
    ink_one_params::Paths p;
    return ink_one_params::resolve_paths(p) && p.profile != nullptr;
}

inline bool apply(const ink2::InkModelFile& mf, const ink2::BackendOpts& bo) {
    if (!ink_one_sizes::guard(mf)) return false;   // one/wp3: a manifest size that differs from the compiled size: exit 2
    return ink_one_params::apply(mf, bo);   // one/core5: unified 5-tier resolver replaces CORE1 env-write path
}

}  // namespace ink_one
