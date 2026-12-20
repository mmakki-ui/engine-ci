// engine/src/inkling2/ink_tcattn_rule.h - UB-T8: the host rule of the split-K tensor-core attention (B8, FABLE-PLAN-2040 19.12). ASD-STE100.
// Host code only (no CUDA type), so a host test can compile it. The kernel is ink_tcattn.cuh (a model kernel: no core body).
// Port of the switch logic of upstream Strata 2ea6cff44 (ink_attn_tc.cuh: kv8_enabled, min_ctx_cur, launch). The two env switches
// of upstream (STRATA_INK_TC_ATTN_KV8, _MIN_CTX) are NOT ported. They become:
//   1. a VALUE of the existing selector INK_TCATTN (alias row: STRATA_ONE_KERN_VATT value tc8 = INK_TCATTN=2):
//        unset or 0 = off (the parent), 1 = FP16 and FP8 KV (as before), 2 = also K8V8 and K8V4 KV (class B).
//   2. the pair fact pair.tcattn_min_ctx: the KV capacity (kv.cap_pos) below which the old kernel keeps the global visits. Default 0 = no gate.
// A bad selector value or a bad fact: one [one-fault] line, exit 2.
#pragma once
#include <cstdio>
#include <cstdlib>
#include "../one/core/one_facts.hpp"
#include "../one/core/one_state.hpp"
namespace strata::ink::tcattn_rule {

constexpr long long kMinCtxMax = 1048576;   // the same upper limit as pair.kv_fmt_min_ctx (one_kv.hpp STRATA_KV_CTX_MAX)

// Selector text -> mode. nullptr or "" = 0. Not "0", "1" or "2": a fault (exit 2).
inline int mode_from_text(const char* s) {
    if (s == nullptr || *s == '\0') return 0;
    if (s[0] >= '0' && s[0] <= '2' && s[1] == '\0') return s[0] - '0';
    char why[160];
    std::snprintf(why, sizeof why, "the value \"%.64s\" is not 0, 1 or 2", s);
    strata_one_fault(stderr, "INK_TCATTN", why);
    strata_one_fatal_exit(2);
    std::exit(2);
}

// 1: the KV format has a path in the kernel at this mode. Formats: 0 FP16, 1 FP8, 2 K8V8, 3 K8V4.
inline bool fmt_ok(int mode, int kv_fmt) {
    if (kv_fmt == 0 || kv_fmt == 1) return mode >= 1;
    if (kv_fmt == 2 || kv_fmt == 3) return mode >= 2;
    return false;
}

// 1: the KV capacity is at the threshold or above it.
inline bool ctx_ok(long long cap_pos, long long min_ctx) { return cap_pos >= min_ctx; }

// The threshold from the facts: pair.tcattn_min_ctx, else 0. f nullptr or the fact absent: 0.
// A text that is not a number (64k, abc) or a number out of 0..kMinCtxMax: a fault (exit 2).
inline long long min_ctx_from_facts(const strata_one_facts* f) {
    const char* t = f != nullptr ? strata_one_get_any(f, "pair.tcattn_min_ctx") : nullptr;
    if (t == nullptr) return 0;
    double d = 0.0;
    if (!strata_one_num(t, &d) || d < 0.0 || d > (double)kMinCtxMax) {
        strata_one_fault(stderr, "pair.tcattn_min_ctx", "the fact is not a number from 0 to 1048576");
        strata_one_fatal_exit(2);
        std::exit(2);
    }
    return (long long)d;
}

inline long long& min_ctx_slot() { static long long v = 0; return v; }
// The adapter that holds the facts calls it once at start. Not called = no gate (the parent).
inline void set_facts(const strata_one_facts* f) { min_ctx_slot() = min_ctx_from_facts(f); }
inline long long min_ctx() { return min_ctx_slot(); }

// The whole launch decision of the host side (the kernel side has no other refusal than is_swa and M < 1).
inline bool allowed(int mode, int kv_fmt, long long cap_pos) { return fmt_ok(mode, kv_fmt) && ctx_ok(cap_pos, min_ctx()); }

}  // namespace strata::ink::tcattn_rule
