// qwen4_one_sizes.hpp - U-B3b-1 (step B3b, DESIGN-QWEN4.md section 5). ASD-STE100. Host header, C++17.
// The size guard of the Qwen4 adapter (X1 of the consolidation plan; form of inkling2/ink_one_sizes.h).
// The compiled sizes are in gen/qwen4_sizes.gen.h, which tools/one/one_gen.py makes from gen/qwen4.layout.json and the model facts (data).
// This file holds no model name and no size. guard() compares each m.* fact with the compiled size. A difference writes ONE
// "[one-fault] STRATA_ONE_GUARD" line and the process stops with exit 2. A fact that the model file does not give is not checked.
// guard() runs BEFORE any GPU allocation. No file is read and no variable is set.
#pragma once

#include <cstdio>

#include "../one/core/one_facts.hpp"
#include "../one/core/one_state.hpp"

namespace qwen4_one_sizes {

#define QWEN4_SIZES_GUARD
#include "gen/qwen4_sizes.gen.h"
#undef QWEN4_SIZES_GUARD

// The count of the guard rows (the macro QWEN4_SIZES_GUARD_COUNT names the array without the namespace, so it works inside this namespace only).
inline constexpr int kGuardCount = QWEN4_SIZES_GUARD_COUNT;

// The count of sizes that differ (0 = the facts agree). The fault line goes to `err`. Nothing stops here: a test reads the count.
inline int check(const strata_one_facts* f, std::FILE* err = stderr) {
    return strata_one_guard(f, kQwen4SizesGuard, QWEN4_SIZES_GUARD_COUNT, err);
}

// The start check: a difference stops the process with exit 2 (strata_one_fatal_exit). Returns 0 when the facts agree.
inline int guard(const strata_one_facts* f, std::FILE* err = stderr) {
    if (check(f, err) != 0) strata_one_fatal_exit(2);
    return 0;
}

}  // namespace qwen4_one_sizes
