// ink_one_family.h - one/x5-u8d2 (ASD-STE100). The model facts of the FAMILY rows of the profile (one-profile.txt:8-10), the resolve pass, and the family check.
// FACT (box, ink-dp-1 8k-B1 .err): an Inkling2 start prints 2 RESOLVE lines. Pass 1 = ink_one_params::pre_open (before mf.open(): no m.* fact exists,
// so the FAMILY row loop-moe (m.loop.count>1 AND m.n_routed_experts>0) cannot hold: family "unknown", set 0). Pass 2 = ink_one_params::apply (after the open):
// family loop-moe, set 6. The resolver reads ONE store: the strata_oc_facts of its call (one_params.hpp:425). The store of ink_one_sizes.h
// (strata_one_facts) is the size guard store; the resolver does not read it.
// DeepSeek resolves ONCE (ds4_one.hpp:61-76), after it loaded the pack facts, so its only line has the family.
// FIX: pass 1 keeps its job (the early-switch check, exit 2 before the load) but prints its lines only when it fails or when no pass 2 follows.
// Pass 2 reprints every SET line, so the log keeps ONE RESOLVE line with the model facts. If that line still says "unknown": ONE [one-fault] line.
// Host code only, no CUDA. The facts function is a template over the manifest config type, so the host test can use a plain struct.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../one/core/one_params.hpp"

namespace ink_one_family {

// One implementation of the model facts that the FAMILY rows read (the same names as ink_one_sizes.h:24-32 and the DeepSeek pack facts).
template <class C>
inline void fill_family_facts(strata_oc_facts* f, const C& c) {
    strata_oc_set_ll(f, "m.num_hidden_layers", (long long) c.n_phys);
    strata_oc_set_ll(f, "m.n_routed_experts", (long long) c.n_experts);
    strata_oc_set_ll(f, "m.num_experts_per_tok", (long long) c.top_k);
    strata_oc_set_ll(f, "m.hidden_size", (long long) c.hidden);
    strata_oc_set_ll(f, "m.vocab_unpadded", (long long) c.vocab_unpadded);
    strata_oc_set_ll(f, "m.loop.start", (long long) c.core_start);
    strata_oc_set_ll(f, "m.loop.end", (long long) c.core_end);
    strata_oc_set_ll(f, "m.loop.count", (long long) c.num_passes);
}

// Resolve runtime active drafter kind (disabled -> off, core switch -> INK_ONE_DRAFTER -> INK_DF2/NO_DSPARK -> manifest dspark -> none).
inline const char* active_drafter_kind(bool dspark_present, bool draft_on = true) {
    if (!draft_on) return "off";
    const char* dr_kind = strata_one_env("STRATA_ONE_DRAFTER");
    if (dr_kind == nullptr || *dr_kind == '\0') dr_kind = std::getenv("INK_ONE_DRAFTER");
    if (dr_kind != nullptr && *dr_kind != '\0') return dr_kind;
    const char* no_dsp = std::getenv("INK_DF2_NO_DSPARK");
    const char* df2 = std::getenv("INK_DF2");
    if ((no_dsp != nullptr && std::strcmp(no_dsp, "1") == 0) ||
        (df2 != nullptr && std::strcmp(df2, "1") == 0 && (no_dsp == nullptr || std::strcmp(no_dsp, "0") != 0))) {
        return "dflash2";
    }
    return dspark_present ? "dspark" : "none";
}

// One resolve pass. quiet_on_ok = 1: the resolver log goes to a temp file; it is copied to the log only when the pass fails (the faults must show).
// quiet_on_ok = 0: the log is the resolver log as before. A temp file that cannot be made: the pass logs as before.
inline int resolve_pass(const char* profile, const char* pc, const char* model, const char* pair, const char* class_max,
                        strata_oc_facts* f, strata_op_table* out, std::FILE* log, int quiet_on_ok,
                        const strata_oc_facts* extra = nullptr) {
    std::FILE* cap = quiet_on_ok != 0 ? std::tmpfile() : nullptr;
    const int rc = strata_op_resolve_ov(profile, pc, model, pair, class_max, extra, f, out, cap != nullptr ? cap : log);
    if (cap != nullptr) {
        if (rc != 0 && log != nullptr) {
            std::rewind(cap);
            char buf[1024];
            size_t n;
            while ((n = std::fread(buf, 1, sizeof(buf), cap)) > 0) std::fwrite(buf, 1, n, log);
        }
        std::fclose(cap);
    }
    return rc;
}

// After the LAST resolve of a start with a profile: family "unknown" = no FAMILY row held = the model facts did not reach the resolver.
// Writes ONE "[one-fault]" line and returns 1; else returns 0. No exit: the load line diff rule (FABLE-RULING-REGR-5DEC.md section 18 item 3) reads the line.
inline int family_check(const strata_op_table* t, std::FILE* log) {
    if (t == nullptr || !t->active) return 0;   // no profile = the parent: nothing to check
    if (std::strcmp(t->family, "unknown") != 0) return 0;
    if (log != nullptr) std::fprintf(log, "[one-fault] family unknown after the model open: no FAMILY row of the profile holds (the model facts did not reach the resolver)\n");
    return 1;
}

}  // namespace ink_one_family
