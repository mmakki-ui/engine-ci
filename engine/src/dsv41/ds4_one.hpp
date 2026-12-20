// ds4_one.hpp - one/core1: the DeepSeek adapter of the ONE ENGINE core (ONE ENGINE merge step 1, 28 Nov 2026).
// one/x5-u10d: the adapter now calls the one resolver of the core, core/one_params.hpp (strata_op_resolve), the same function as the Inkling2
// adapter (ink_one_params.h). The old call strata_one_apply is not used here. This file gives the facts of this engine: the pack description
// <pack>/ds4.txt ("key value" lines, ds4_packinfo.cpp) as "m.<key>", and the request ("r.ctx", "r.slots"). The three data files
// (STRATA_ONE_PC, STRATA_ONE_MODEL, STRATA_ONE_PAIR) and STRATA_ONE_CLASS_MAX are read by the core. One hook line in ds4_main.cpp calls
// apply() before the config line and before Model::load(). STRATA_ONE_PROFILE unset: true at once.
// The resolver sets the in-memory overlay (strata_one_ov); the hub (ds4_one_hub.hpp) copies it to the OS environment, because the DeepSeek
// engine reads its switches with getenv.
#pragma once

#include <cstdio>
#include <string>

#include "../one/core/one_facts.hpp"   // one/fold2c5: strata_one_guard (it includes one_core.hpp)

#include "../one/core/one_core.hpp"
#include "../one/core/one_loader.hpp"   // LD3: pack_container (the value of the fact m.container)
#include "../one/core/one_params.hpp"  // one/x5-u10d: the one resolver

namespace ds4_one {

// one/fold2c5: the sizes that the DeepSeek kernels compile (ds4_kernels.cu kFaD 512 = the head dim; the index head dim 128 of the load check, ds4_model.cu geometry rule).
// The key is the name of the pack file ds4.txt with the prefix m. (strata_one_load_kv). The value is the compiled size. Data of this adapter, not of the core.
inline const strata_one_size kSizesGuard[] = {
    {"m.head_dim", "kFaD of ds4_kernels.cu", 0, 512.0},
    {"m.index_head_dim", "the index head dim of the load check", 0, 128.0},
};
inline constexpr int kSizesGuardCount = 2;

// The switches that main() reads before the hook. A profile row for one of them is a fault.
inline constexpr const char* kEarly = "DS4_BT";

// The guard compares the sizes of the pack with the compiled sizes (strata_one_guard, core/one_facts.hpp). The guard reads the type of the
// old core, so the guard keys are copied into a small facts list. A key that the pack does not give is not copied (not checked).
inline int guard_sizes(const strata_oc_facts& f) {
    strata_one_facts g = {nullptr, 0, 0};
    for (int i = 0; i < kSizesGuardCount; ++i) {
        const char* v = strata_oc_get(&f, kSizesGuard[i].key);
        if (v != nullptr) strata_one_set(&g, kSizesGuard[i].key, v);
    }
    const int bad = strata_one_guard(&g, kSizesGuard, kSizesGuardCount, stderr);
    strata_one_facts_free(&g);
    return bad;
}

/* L1 (ruling 5 Dec (f)): the DeepSeek PC probe auto rows take the one names of one-alias.txt:152, :385, :386 as adapter data (r.sw.pc.probe.*).
 * Inkling2 sets no r.sw.pc.probe.* fact, so pc.probe.* leaves Inkling2 switches unset (= the parent). */
inline void set_switch_names(strata_oc_facts* f) {
    strata_oc_set(f, "r.sw.pc.probe.stage_thp", "STRATA_ONE_HUGE");
    strata_oc_set(f, "r.swv.pc.probe.stage_thp", "allow4k");
    strata_oc_set(f, "r.sw.pc.probe.direct_dma", "STRATA_ONE_DIRECT_DMA");
    strata_oc_set(f, "r.sw.pc.probe.io_pcores", "STRATA_ONE_IO_PCORES");
}

inline bool apply(const std::string& pack, long long max_context, int seqs) {
    if (!strata_one_on()) return true;
    strata_oc_facts f;
    strata_oc_facts_init(&f);
    strata_oc_set(&f, "engine", "ds4");
    set_switch_names(&f);   // L1: the one switch names of the PC probe auto rows
    const int n = strata_oc_load_kv(&f, (pack + "/ds4.txt").c_str(), "m.", nullptr);
    strata_oc_set(&f, "m.src", n >= 0 ? "ds4.txt" : "none");
    {   // LD3: the fact m.container (the format fact of the lever rows): the pack file key "format" (m.format), "unknown" when it has none
        const char* pf = strata_oc_get(&f, "m.format");
        strata_oc_set(&f, "m.container", strata::one::loader::pack_container(pf).c_str());
    }
    strata_oc_set_ll(&f, "r.ctx", max_context);
    strata_oc_set_ll(&f, "r.slots", seqs);
    if (guard_sizes(f) != 0) {   // one/fold2c5: the manifest differs from the compiled sizes: exit 2 before the load
        strata_oc_facts_free(&f);
        return false;
    }
    // The switches are read with strata_one_env: the OS environment first, then the overlay (an alias row of ds4_one_wp2 may have set one).
    strata_op_set_early(kEarly);
    const int rc = strata_op_resolve(strata_one_env("STRATA_ONE_PROFILE"), strata_one_env("STRATA_ONE_PC"), strata_one_env("STRATA_ONE_MODEL"),
                                     strata_one_env("STRATA_ONE_PAIR"), strata_one_env("STRATA_ONE_CLASS_MAX"), &f, strata_op_global(), stderr);
    strata_op_set_early(nullptr);
    strata_oc_facts_free(&f);
    return rc == 0;
}

}  // namespace ds4_one
