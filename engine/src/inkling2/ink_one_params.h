// engine/src/inkling2/ink_one_params.h - one/core5: Inkling2 adapter for 3-file calibration + unified parameter registry.
// Host code only (C++17). Bridges INK_ONE_* aliases to STRATA_ONE_* with strict exit-2 conflict detection.
#pragma once

#include "../one/core/one_params.hpp"
#include "ink_backend.h"
#include "ink_manifest.h"
#include "ink_one_family.h"   // one/x5-u8d2: model facts of the FAMILY rows, the resolve pass, the family check

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#if (defined(INKLING_ENABLE_CUDA) || defined(INKLING_ENABLE_EP_CUDA)) && defined(__has_include)
#if __has_include(<cuda_runtime_api.h>)
#include <cuda_runtime_api.h>
#define STRATA_ONE_HAS_CUDART 1
#endif
#endif

namespace ink_one_params {
/* U-ADAPT-INK: read the single-session reserve fallback in MiB from pair.reserve.single_mib in the pair file (CARRIED: 32). */
inline long long pair_single_reserve_mib(const char* pair_path) {
    if (pair_path == nullptr || *pair_path == '\0') return 0LL;
    strata_oc_facts pf;
    strata_oc_facts_init(&pf);
    long long v = 0LL;
    double d = 0.0;
    if (strata_oc_load_kv(&pf, pair_path, "pair.", "pair.") == 0 && strata_oc_get_dbl(&pf, "pair.reserve.single_mib", &d) && d > 0.0) {
        v = static_cast<long long>(d);
    }
    strata_oc_facts_free(&pf);
    return v;
}

struct Paths {
    const char* profile = nullptr;
    const char* pc = nullptr;
    const char* model = nullptr;
    const char* pair = nullptr;
    const char* class_max = nullptr;
};

inline bool resolve_paths(Paths& p) {
    if (strata_op_resolve_pair("STRATA_ONE_PROFILE", "INK_ONE_PROFILE", &p.profile, stderr) != 0) return false;
    if (strata_op_resolve_pair("STRATA_ONE_PC", "INK_ONE_PC", &p.pc, stderr) != 0) return false;
    if (strata_op_resolve_pair("STRATA_ONE_MODEL", "INK_ONE_MODEL", &p.model, stderr) != 0) return false;
    if (strata_op_resolve_pair("STRATA_ONE_PAIR", "INK_ONE_PAIR", &p.pair, stderr) != 0) return false;
    if (strata_op_resolve_pair("STRATA_ONE_CLASS_MAX", "INK_ONE_CLASS_MAX", &p.class_max, stderr) != 0) return false;
    return true;
}

/* Live CUDA GPU capability fallback (overridden by explicit pc-*.txt file when provided). */
inline void fill_gpu_fallback(strata_oc_facts* f, int gpu_index) {
#if defined(STRATA_ONE_HAS_CUDART)
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, gpu_index >= 0 ? gpu_index : 0) == cudaSuccess) {
        strata_oc_set_ll(f, "pc.gpu.sm_cc", (long long) (prop.major * 10 + prop.minor));
        strata_oc_set_ll(f, "pc.gpu.sm_count", (long long) prop.multiProcessorCount);
        strata_oc_set_ll(f, "pc.gpu.smem_per_sm_b", (long long) prop.sharedMemPerMultiprocessor);
        strata_oc_set_ll(f, "pc.gpu.vram_mib", (long long) (prop.totalGlobalMem / (1024ULL * 1024ULL)));
    }
#else
    (void) f;
    (void) gpu_index;
#endif
}


/* L1 (ruling 5 Dec (f)): the Inkling2 switch that reads the value of each data fact. The core table row takes the name from the fact r.sw.<key>. */
inline void set_switch_names(strata_oc_facts* f) {
    strata_oc_set(f, "r.sw.pair.verify.fixed_us", "INK_DF2_VFIX_US");
    strata_oc_set(f, "r.sw.pair.verify.node_us", "INK_DF2_VNODE_US");
    strata_oc_set(f, "r.sw.pair.draft.fixed_us", "INK_DF2_TFIX_US");
    strata_oc_set(f, "r.sw.m.expert_profile", "INK_E2_PROFILE");
    strata_oc_set(f, "r.sw.m.drafter.file", "INK_DF2_FILE");
}

/* Pre-open header peek (empties the CORE1 early-switch list before IK2_EP_SPLIT / IK2_GPUS / mf.open()).
 * one/x5-u8d2: no m.* model fact exists before the open, so family "unknown" is true for this pass. hub_follows = 1 (a model open and apply() follow):
 * the pass logs only when it fails; apply() reprints every line with the model facts. hub_follows = 0 (--info, --export: no apply(); selfcheck, bench, kld, dump-ref call the hub now, commit 95731c6):
 * the pass logs as before. */
inline bool pre_open(const std::string& model_path, bool hub_follows) {
    Paths p;
    if (!resolve_paths(p)) return false;
    if (p.profile == nullptr) return true;  /* off: parent path */
    /* Check policy-switch conflicts early (exit 2 before loading gigabytes of weights). */
    const char* dummy = nullptr;
    if (strata_op_resolve_pair("STRATA_ONE_LOOPS", "INK_ONE_LOOPS", &dummy, stderr) != 0) return false;
    if (dummy != nullptr && strata_op_resolve_pair("STRATA_ONE_LOOPS", "INK_LOOPS", &dummy, stderr) != 0) return false;
    if (strata_op_resolve_pair("STRATA_ONE_DRAFT_LOOPS", "INK_ONE_DRAFT_LOOPS", &dummy, stderr) != 0) return false;
    if (strata_op_resolve_pair("STRATA_ONE_ADL", "INK_ONE_ADL", &dummy, stderr) != 0) return false;
    if (strata_op_resolve_pair("STRATA_ONE_VSPLIT", "INK_ONE_VSPLIT", &dummy, stderr) != 0) return false;
    if (strata_op_resolve_pair("STRATA_ONE_RESERVE_MIB", "INK_ONE_RESERVE_MIB", &dummy, stderr) != 0) return false;
    if (strata_op_resolve_pair("STRATA_ONE_TOPK", "INK_ONE_TOPK", &dummy, stderr) != 0) return false;
    /* Peek container magic/extension for early loader facts. */
    strata_oc_facts f;
    strata_oc_facts_init(&f);
    strata_oc_set(&f, "engine", "ink");
    if (const long long sm = pair_single_reserve_mib(p.pair); sm > 0) strata_oc_set_ll(&f, "r.reserve_single_mib", sm);   /* one/x5-u8a + U-ADAPT-INK: pair.reserve.single_mib */
    set_switch_names(&f);   /* L1: the old switch names of the data rows (the core names no engine switch) */
    fill_gpu_fallback(&f, 0);
    if (!model_path.empty() && ink2::SafetensorsAdapter::is_safetensors_path(model_path)) strata_oc_set(&f, "m.container", "safetensors");
    else if (!model_path.empty() && ink2::GgufAdapter::is_gguf_path(model_path)) strata_oc_set(&f, "m.container", "gguf");
    else strata_oc_set(&f, "m.container", "strata");
    const int rc = ink_one_family::resolve_pass(p.profile, p.pc, p.model, p.pair, p.class_max, &f, strata_op_global(), stderr, hub_follows ? 1 : 0);
    strata_oc_facts_free(&f);
    return rc == 0;
}

// LD4: boot and swap use different fact stores. Emit every flag, including zeros.
template<class Facts, class Set>
inline void format_rows(const ink2::InkModelFile& mf, Facts* f, Set set) {
    set(f, "m.container", ink2::source_kind_name(mf.kind));
    const bool native = mf.kind == ink2::ModelSourceKind::Strata;
    set(f, "m.fmt.sf4", native ? "1" : "0");
    set(f, "m.fmt.sk", native ? "1" : "0");
    set(f, "m.fmt.gguf_int", mf.kind == ink2::ModelSourceKind::Gguf ? "1" : "0");
    bool s6k = false, q8 = false, bf16 = false, mx8 = false, f32 = false;
    for (const auto& kv : mf.m.trunk) {
        const int fmt = kv.second.fmt;
        s6k |= fmt == ink2::F_S6;
        q8 |= fmt == ink2::F_Q8ROW;
        bf16 |= fmt == ink2::F_BF16;
        mx8 |= fmt == ink2::F_MX8;
        f32 |= fmt == ink2::F_F32;
    }
    set(f, "m.fmt.s6k", s6k ? "1" : "0");
    set(f, "m.fmt.q8row", q8 ? "1" : "0");
    set(f, "m.fmt.bf16", bf16 ? "1" : "0");
    set(f, "m.fmt.mx8", mx8 ? "1" : "0");
    set(f, "m.fmt.f32", f32 ? "1" : "0");
}

inline bool apply(const ink2::InkModelFile& mf, const ink2::BackendOpts& bopts) {
    Paths p;
    if (!resolve_paths(p)) return false;
    if (p.profile == nullptr) return true;  /* off: parent path byte for byte */

    strata_oc_facts f;
    strata_oc_facts_init(&f);
    strata_oc_set(&f, "engine", "ink");
    if (const long long sm = pair_single_reserve_mib(p.pair); sm > 0) strata_oc_set_ll(&f, "r.reserve_single_mib", sm);   /* one/x5-u8a + U-ADAPT-INK: pair.reserve.single_mib */
    set_switch_names(&f);   /* L1: the old switch names of the data rows (the core names no engine switch) */
    fill_gpu_fallback(&f, bopts.gpu_index);
    format_rows(mf, &f, strata_oc_set);
    ink_one_family::fill_family_facts(&f, mf.m.c);   /* one/x5-u8d2: the facts of the FAMILY rows (m.loop.count, m.n_routed_experts, ...) */
    strata_oc_set_ll(&f, "r.max_context", (long long) bopts.max_ctx);
    strata_oc_set_ll(&f, "r.parallel", (long long) bopts.parallel);

    int has_glob = 0, has_win = 0;
    for (const auto sw : mf.m.c.is_swa) { if (sw) has_win = 1; else has_glob = 1; }
    strata_oc_set_ll(&f, "m.loop.gate_rank", (long long) mf.m.c.gate_rank);   /* the row INK_CTRL16 holds for rank 64 only */
    strata_oc_set(&f, "m.attn.form", has_glob && has_win ? "global-window" : (has_glob ? "global" : "window"));
    const char* dr_kind = ink_one_family::active_drafter_kind(mf.m.dspark.present, bopts.enable_dspark);
    const char* dr_file = strata_one_env("STRATA_ONE_DRAFTER_FILE");
    if (dr_file == nullptr || *dr_file == '\0') dr_file = std::getenv("INK_ONE_DRAFTER_FILE");
    strata_oc_facts extra;
    strata_oc_facts_init(&extra);
    strata_oc_set(&f, "m.drafter.kind", dr_kind);
    strata_oc_set(&extra, "m.drafter.kind", dr_kind);   // preserve runtime drafter kind after strata_oc_load_three reads model-facts
    if (dr_file != nullptr && *dr_file != '\0') {
        strata_oc_set(&f, "m.drafter.file", dr_file);
        strata_oc_set(&extra, "m.drafter.file", dr_file);
    }

    const int rc = ink_one_family::resolve_pass(p.profile, p.pc, p.model, p.pair, p.class_max, &f, strata_op_global(), stderr, 0, &extra);
    strata_oc_facts_free(&extra);
    strata_oc_facts_free(&f);
    if (rc != 0) return false;
    (void) ink_one_family::family_check(strata_op_global(), stderr);   /* one/x5-u8d2: family "unknown" after the open = ONE fault line */

    /* Policy & CLI switch bridge into registry (Tier 1 user policy overrides; zero env writes). */
    const char* v = nullptr;
    if (strata_op_resolve_pair("STRATA_ONE_LOOPS", "INK_ONE_LOOPS", &v, stderr) != 0) return false;
    if (v != nullptr) strata_op_table_put(strata_op_global(), "INK_LOOPS", v, 1, 'C', "user:one_loops");
    if (strata_op_resolve_pair("STRATA_ONE_DRAFT_LOOPS", "INK_ONE_DRAFT_LOOPS", &v, stderr) != 0) return false;
    if (v != nullptr) strata_op_table_put(strata_op_global(), "INK_DRAFT_LOOPS", v, 1, 'C', "user:one_draft_loops");
    if (strata_op_resolve_pair("STRATA_ONE_ADL", "INK_ONE_ADL", &v, stderr) != 0) return false;
    if (v != nullptr) strata_op_table_put(strata_op_global(), "INK_ADL", v, 1, 'C', "user:one_adl");
    if (strata_op_resolve_pair("STRATA_ONE_VSPLIT", "INK_ONE_VSPLIT", &v, stderr) != 0) return false;
    if (v != nullptr) strata_op_table_put(strata_op_global(), "INK_VSPLIT", v, 1, 'B', "user:one_vsplit");
    return true;
}

}  // namespace ink_one_params
