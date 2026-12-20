// core/one_lane_env.hpp - WP6, 29 Nov 2026. The one place where the moved lane files read a switch.
// Default: std::getenv, as the DeepSeek parent lines did (off = the parent path). An adapter may set env_fn to the overlay reader
// (strata_one_env of one_core.hpp) before the first call, so that an alias value reaches the lane. Compiles as C++17.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include "one_calib.hpp"   // E2 unit FMT: strata_oc_facts, strata_oc_get, strata_oc_get_dbl (the PC facts); a header with its own guard and std headers only
#include "one_place.hpp"   // U-ADAPT-CORE: one_row (the kept data rows: pair.lane.threads_max)
namespace strata::one::lane {
using env_fn_t = const char* (*)(const char*);
inline env_fn_t env_fn = nullptr;
inline const char* env(const char* name) { return env_fn != nullptr ? env_fn(name) : std::getenv(name); }
// The one thread rule for both engines (STRATA_ONE_LANE_THREADS; the option --cpu-threads of each engine is the old name, its value map is N -> N).
// cli = the option value (0 = not given). Both given and different = a fault: one line, exit 2 (rule 4 of the hub: a conflict is a fault).
inline int env_int(const char* name, int dflt) {
    const char* s = env(name);
    if (s == nullptr || *s == '\0') return dflt;
    char* e = nullptr;
    const long n = std::strtol(s, &e, 10);
    return (e == s || *e != '\0' || n < 0 || n > 4096) ? dflt : (int) n;
}
inline int env_threads() { return env_int("STRATA_ONE_LANE_THREADS", 0); }
// U-B3a-2 (R09, B0-10): the count of lane threads when no option and no STRATA_ONE_LANE_THREADS gives one. It is the rule of the Inkling2 start
// (ink_hybrid.cuh start_workers): half of the logical CPUs, at least 2 (a lane needs a pair) and at most the data row pair.lane.threads_max (U-ADAPT-CORE: the 16 of the
// Inkling2 start is the value of that row in the pair files of the box; a pair with no row has no limit). The engine passes the CPU count.
inline int threads_rule(int logical_cpus, int cap) { const int half = std::max(2, logical_cpus / 2); return cap > 0 ? std::min(cap, half) : half; }
inline int default_threads(int logical_cpus) { return threads_rule(logical_cpus, (int) one_row("pair.lane.threads_max")); }
// E2 unit FMT (lifted from the lane module of a family: pcore_list, default_threads): the PC facts side of the thread rule.
// pcore_text: the P-cores of the PC as text ("0-11" or "0,2,4"): the fact pc.cpu.core_kind.cpu_core.cpus, or the same fact under pc.machine.cpu.core_kinds.cpu_core.cpus.
// "" = no such fact, or no facts. The list of CPUs is ::strata::one::one_cpu_list(pcore_text(pc)) (core/one_io.hpp): one parser, no second one here.
inline const char* pcore_text(const strata_oc_facts* pc) {
    if (pc == nullptr) return "";
    const char* v = strata_oc_get(pc, "pc.cpu.core_kind.cpu_core.cpus");
    if (v == nullptr) v = strata_oc_get(pc, "pc.machine.cpu.core_kinds.cpu_core.cpus");
    return v == nullptr ? "" : v;
}
// The thread count of the lane when no switch gives one: the P-cores (all of them), at most pc.cpu.threads; no P-core list: the core rule above from pc.cpu.threads.
inline int default_threads(const strata_oc_facts* pc, size_t n_pcores) {
    double logical = 0.0;
    const bool have = pc != nullptr && strata_oc_get_dbl(pc, "pc.cpu.threads", &logical) && logical >= 1.0;
    if (n_pcores > 0) return have && (double) n_pcores > logical ? (int) logical : (int) n_pcores;
    return default_threads(have ? (int) logical : (int) std::thread::hardware_concurrency());
}
inline int resolve_threads(int cli) {
    const int e = env_threads();
    if (e > 0 && cli > 0 && e != cli) {
        std::fprintf(stderr, "[one-fault] STRATA_ONE_LANE_THREADS=%d and --cpu-threads %d disagree\n", e, cli);
        std::fflush(stderr);
        std::_Exit(2);
    }
    return cli > 0 ? cli : e;
}
}  // namespace strata::one::lane
