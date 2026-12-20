// core/one_settle.hpp - INV-MISC B8 SETTLE (29 Nov 2026). ASD-STE100. The settle of the expert placement in idle time.
// Switches (one name; the old names of the DeepSeek parent are alias rows of one-alias.txt; ds4_model.cu base 10369, 10444; ds4_main.cpp base 1294-1297):
//   STRATA_ONE_SETTLE_MS=<ms>        the settle budget after a prompt   (parent 800)
//   STRATA_ONE_SETTLE_IDLE_MS=<ms>   the budget of one idle settle      (parent 6000)
//   STRATA_ONE_SETTLE_IDLE=0|1       the idle settle between requests   (parent on)
// The store switch of the settle stays an alias row (its default is a profile rule: ds4_experts_rule.hpp settle_store_default).
// Unset one names = the parent expressions, bit for bit. An old name with another value than the one name = exit 2 (the alias rows).
// The idle hook (hook_set / hook_run): ONE entry for "the engine is idle". An engine sets its settle function; the
// scheduler of the engine calls hook_run. No function set = nothing runs (the parent).
// A timed leg: work in idle time can taint the leg. Set STRATA_ONE_SETTLE_IDLE=0 in a timed leg unless the leg tests it.
#pragma once
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <functional>
#include "../core/one_env.hpp"   // the ONE reader file (M3)
namespace strata::one::settle {
// the parent form of env_f (ds4_model.cu base 1477): set = atof, unset = the default
inline float one_f(const char* one_k, float d) {
    const char* v = fold::one(one_k);
    if (v == nullptr) return d;
    return (float) fold::num(one_k, v, 0.0, 1e9);
}
inline float ms(float dflt) { return one_f("STRATA_ONE_SETTLE_MS", dflt); }
inline float idle_ms(float dflt) { return one_f("STRATA_ONE_SETTLE_IDLE_MS", dflt); }
inline bool idle_on() {
    const char* v = fold::one("STRATA_ONE_SETTLE_IDLE");
    if (v == nullptr) return true;   // the parent: on
    if (std::strcmp(v, "0") != 0 && std::strcmp(v, "1") != 0) fold::bad("STRATA_ONE_SETTLE_IDLE", v, "0 or 1");
    return v[0] == '1';
}
// the one idle hook
using hook_fn = std::function<void(const std::atomic<bool>& cancel)>;
inline hook_fn& hook_slot() { static hook_fn f; return f; }
inline void hook_set(hook_fn f) { hook_slot() = std::move(f); }
inline bool hook_run(const std::atomic<bool>& cancel) {
    if (!idle_on() || !hook_slot()) return false;
    hook_slot()(cancel);
    return true;
}
}  // namespace strata::one::settle
