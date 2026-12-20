// core/one_trace_lane.hpp - one/t1c: the lane trace hooks of the MAIN engine (U1_LTRM) on the ONE trace (core/one_trace.hpp).
// Host code only. C++17. Zero model names, zero PC numbers, zero env writes.
// The hooks of batch47/patch_u1_LTRM.py call the API of batch47/lane_trace.hpp (namespace strata::lanetrace). This header keeps
// that API and puts each record into the ONE ring of one_trace.hpp (strata_ot_put). There is no second ring, file or flush.
// Switch: STRATA_ONE_TRACE_LANE=1|2|3, a field of the STRATA_ONE_TRACE family (1 = LB LG LC LS, 2 = also LW and LE reach,
// 3 = also LJ). It has an effect only when STRATA_ONE_TRACE is on. Unset: on() is false, and each hook is one test of a static bool.
// Unset: one_trace.hpp writes no lane record, and its LS line has no lane field (the parent line, byte for byte).
#pragma once

#include "../core/one_trace.hpp"
#include "../core/one_env.hpp"   // the one reader (U9e)

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(__linux__)
#include <sched.h>
#endif

namespace strata::lanetrace {

struct Call {
    uint32_t call = 0;
    int mode = 0;        // 0 one expert a thread, 1 verify groups, 2 shared rows, 3 pool phase, 4 pool dispatch
    int phase = 0;
    int layer = -1, M = 1, jobs = 0, entries = 0, sleepers = 0;
    int64_t bytes = 0;
    int64_t idle = -1;
    int64_t seen = 0, plan = 0, pub = 0, own = 0, join = 0, ack = 0;
    int64_t extra = 0;
};

namespace detail {
// The lane level: 0 = off. Read one time, at the first call, after the engine has set up the one trace.
inline int read_level() {
    if (!strata_ot_on()) return 0;
    const char* v = strata_one_env("STRATA_ONE_TRACE_LANE");
    long long n = 0;
    const int r = strata_ot_parse_int_strict(v, 1, 3, &n);
    if (r == 0) return 0;
    if (r < 0) strata::one::env::bad("STRATA_ONE_TRACE_LANE", v, "1..3");   // U9e: a bad value exits 2
    return (int) n;
}
inline int level() { static const int v = read_level(); return v; }
inline int my_cpu() {
#if defined(__linux__)
    return sched_getcpu();
#else
    return -1;
#endif
}
inline std::atomic<uint32_t>& calls() { static std::atomic<uint32_t> c{0}; return c; }
inline void put(const strata_ot_rec& x) { strata_ot_put(strata_ot_global(), &x); }
}  // namespace detail

inline bool on() { static const bool v = detail::level() >= 1; return v; }
inline bool lvl2() { static const bool v = detail::level() >= 2; return v; }
inline bool lvl3() { static const bool v = detail::level() >= 3; return v; }

// Epoch ns (the clock of one_trace.hpp: CLOCK_REALTIME). A steady time point maps to now - (steady now - tp).
inline int64_t now() { return strata_ot_now_ns(); }
inline int64_t from_steady(std::chrono::steady_clock::time_point tp) {
    const auto d = std::chrono::steady_clock::now() - tp;
    return strata_ot_now_ns() - (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();
}
inline uint32_t new_call() { return detail::calls().fetch_add(1u, std::memory_order_relaxed) + 1u; }

// LB: the step record of the one trace (strata_ot_step: t1 = now, dur = t1 - t0; t0 = 0 = not known: dur 0).
inline void step(int kind, int M, int64_t p0, int64_t t0, int64_t t1, int emit, int mode) {
    (void) t1;
    const int64_t n = now();
    strata_ot_step(kind, M, (long long) p0, t0 != 0 ? (long long) (n - t0) : 0LL, emit, mode);
}
inline void step_ms(double ms) { strata_ot_step(-1, 0, 0, (long long) (ms * 1e6), 0, 0); }

// LG
inline void graph(int g, int why, int64_t cap_ns, int key) {
    strata_ot_rec x; std::memset(&x, 0, sizeof x);
    x.tp = (uint8_t) STRATA_OT_LG; x.i[0] = g; x.i[1] = why; x.i[2] = key; x.i[6] = detail::my_cpu(); x.t[0] = now(); x.t[1] = cap_ns;
    detail::put(x);
}

// LC
inline void call(const Call& c) {
    strata_ot_rec x; std::memset(&x, 0, sizeof x);
    x.tp = (uint8_t) STRATA_OT_LC; x.a = (uint8_t) c.mode; x.b = (uint8_t) c.phase;
    x.i[0] = (int32_t) c.call; x.i[1] = c.layer; x.i[2] = c.M; x.i[3] = c.jobs; x.i[4] = c.entries; x.i[5] = c.sleepers; x.i[6] = detail::my_cpu();
    x.t[0] = c.ack != 0 ? c.ack : now(); x.t[1] = c.seen; x.t[2] = c.plan; x.t[3] = c.pub; x.t[4] = c.own; x.t[5] = c.join;
    x.t[6] = c.idle; x.t[7] = c.bytes != 0 ? c.bytes : c.extra;
    detail::put(x);
}

// LW
inline void worker(uint32_t call_id, int slot, int64_t wake, bool slept, int64_t start, int64_t finish, int done_ord, int mode) {
    if (!lvl2()) return;
    strata_ot_rec x; std::memset(&x, 0, sizeof x);
    x.tp = (uint8_t) STRATA_OT_LW; x.a = (uint8_t) mode; x.b = slept ? 1 : 0;
    x.i[0] = (int32_t) call_id; x.i[1] = slot; x.i[2] = done_ord; x.i[6] = detail::my_cpu();
    x.t[0] = finish; x.t[1] = start; x.t[2] = wake;
    detail::put(x);
}

// LJ
inline void job(uint32_t call_id, int slot, int task, int j, int layer, int eid, int64_t bytes, int phase, int r0, int r1,
                int64_t t0, int64_t t1, int64_t wait, int ord) {
    if (!lvl3()) return;
    strata_ot_rec x; std::memset(&x, 0, sizeof x);
    x.tp = (uint8_t) STRATA_OT_LJ; x.a = (uint8_t) phase; x.b = (uint8_t) (j & 0xff);
    x.i[0] = (int32_t) call_id; x.i[1] = slot; x.i[2] = task; x.i[3] = layer; x.i[4] = eid; x.i[5] = ord; x.i[6] = detail::my_cpu();
    x.t[0] = t1; x.t[1] = t0; x.t[2] = wait; x.t[3] = bytes; x.t[4] = r0; x.t[5] = r1;
    detail::put(x);
}

// LE: the one event record of one_trace.hpp (strata_ot_event, needs STRATA_ONE_TRACE_LEVEL >= 2).
inline void event(int ev, int layer, int eid, int tier, int why, int64_t bytes, int64_t ns) {
    if (!lvl2()) return;
    strata_ot_event(ev, layer, eid, tier, why, (long long) bytes, (long long) ns);
}
// ev 7 = reach: the host waited for the card at a layer (ns = the wait, bytes = the host time after it in ns).
inline void reach(int layer, std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    if (!lvl2()) return;
    const int64_t tb = from_steady(b), t1 = now();
    strata_ot_event(7, layer, -1, 0, 0, (long long) (t1 - tb), (long long) (tb - from_steady(a)));
}

// LS: the one summary of one_trace.hpp (the lane sums follow only when lane records were in the ring).
inline void request_end(long long tokens, long long prompt) { strata_ot_request_end(tokens, prompt); }

// The init of the one trace in the MAIN engine (it has no hub). Off (STRATA_ONE_TRACE unset) = no work and no line.
// A bad switch = one [one-fault] line from one_trace.hpp and exit 2 (the rule of the adapters: ink_one_wp10.h).
inline void at_exit_flush() { strata_ot_flush_exit(); }
inline void init_main() {
    if (strata_ot_on()) return;
    const char* path = strata_one_env("STRATA_ONE_TRACE");
    if (path == nullptr || *path == '\0') return;
    if (strata_ot_init_state(strata_ot_global(), path, strata_one_env("STRATA_ONE_TRACE_LEVEL"), strata_one_env("STRATA_ONE_TRACE_RING"),
                             strata_one_env("STRATA_ONE_TRACE_SEED"), stderr) != 0)
        std::exit(2);
    if (strata_ot_on()) std::atexit(at_exit_flush);
}

}  // namespace strata::lanetrace
