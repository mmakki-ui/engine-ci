// core/one_defer.hpp - GAP-DEFER (consolidation gap lever DEFER, FABLE-LEVER-GAPS L13, backlog row 13, 29 Nov 2026). ASD-STE100.
// One core implementation (host code, C++17). The piece sits beside the CPU lane of WP6F (core/one_lane.hpp, lane::on()):
// the lane (or the parent CPU kernels) computes the deferred experts; this file only decides WHICH experts wait and WHEN their output enters.
// Mechanism (overlap): at a decode step (T = 1) of layer L, the n CPU experts with the LOWEST routing weight are "late experts".
//   Their output does not enter the residual of layer L. The caller thread computes them (stage() + run_staged()) after it
//   publishes / enqueues layer L, while the card runs; their weighted sum enters the MoE output of layer L+1 (one layer later).
// M4 (FABLE-ONE-LEVER-SET.md D4, M4): NO own thread at run time. Both call sites (serve_lane, layer()) use stage() / run_staged() on
//   their own thread; the experts inside run through cpu_experts, so on the ONE lane pool when lane::on() (core/one_lane_pool.hpp).
//   The Worker class and launch() below stay in the file (built code) but no call site calls launch(): the Worker thread is never made.
// Outside form: KTransformers --kt-max-deferred-experts-per-token, 1 to 4 recommended (kt-kernel/README.md:324, :505, :538).
//   The rule "lowest weight first" is OUR rule; the KTransformers pick rule is [U] (not read from its source).
// Switch STRATA_ONE_DEFER=0..4 (the number of deferred experts a token). Unset or 0 = the parent: no worker exists, split() moves no
//   entry, skip_slot() is false, carry_for() is false: the call site runs the parent text. A bad value = one [one-defer] FAULT line, 0.
// Class C: the answers change by design (the output of a late expert enters one layer late).
// Keys: a carry is for (target layer, position p0, plan pointer). A carry that meets another key is a FAULT (one line, a counter):
//   it is added to the current layer (no output is lost) and the leg stop rule reads the counter.
// Callers: DeepSeek ds4_model.cu layer() (the decode MoE block) and cpu_experts() (join at entry). Inkling2: N/A (no CPU expert lane
//   call at the decode MoE of the ink tree for this form; the ink CPU lane is the INK_CPUK alias of WP6F) [see HANDBACK.DEFER.md].
#ifndef STRATA_ONE_DEFER_HPP
#define STRATA_ONE_DEFER_HPP

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#include "../core/one_core.hpp"   /* strata_one_env: the environment, then the profile overlay */
#include "../core/one_place.hpp"

namespace strata { namespace one { namespace defer {

inline int max_defer() { return static_cast<int>(one_row("pair.defer.max")); }

/* 0..max_defer(), or -1 for a bad value. "" and NULL = 0. */
inline int parse(const char* s) {
    if (s == nullptr || *s == '\0') return 0;
    for (const char* p = s; *p != '\0'; ++p) if (*p < '0' || *p > '9') return -1;
    char* end = nullptr;
    const long v = strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < 0) return -1;
    if (v == 0) return 0;
    const int cap = max_defer();
    return (cap > 0 && v <= cap) ? static_cast<int>(v) : -1;
}

inline std::atomic<int>& n_state() { static std::atomic<int> s{-2}; return s; }   /* -2 not read */
inline int n() {
    int v = n_state().load(std::memory_order_relaxed);
    if (v == -2) {
        const char* s = strata_one_env("STRATA_ONE_DEFER");
        v = parse(s);
        if (v < 0) {
            fprintf(stderr, "[one-defer] FAULT: STRATA_ONE_DEFER=\"%s\" is out of range (max=%d): the parent path is used\n", s, max_defer());
            v = 0;
        }
        n_state().store(v, std::memory_order_relaxed);
    }
    return v;
}
inline void n_reset() { n_state().store(-2); }   /* tests */

/* ---------------------------------------------------------------- the worker: one thread, one job at a time
 * M4: kept, not used by a call site (a thread beside the lane pool competes with it on the P-cores; D4). The pool itself cannot take
 * this job: Pool::start runs ONE batch at a time and the late experts' own cpu_experts submits to the same pool (a nested batch). */
class Worker {
public:
    ~Worker() {
        { std::lock_guard<std::mutex> g(m_); stop_ = true; }
        cv_.notify_all();
        if (t_.joinable()) t_.join();
    }
    void submit(std::function<void()> job) {
        wait();
        if (!t_.joinable()) t_ = std::thread([this] { loop(); });
        { std::lock_guard<std::mutex> g(m_); job_ = std::move(job); busy_ = true; }
        cv_.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> g(m_);
        done_.wait(g, [this] { return !busy_; });
    }
    bool busy() { std::lock_guard<std::mutex> g(m_); return busy_; }
private:
    void loop();
    std::thread t_;
    std::mutex m_;
    std::condition_variable cv_, done_;
    std::function<void()> job_;
    bool busy_ = false, stop_ = false;
};

inline bool& in_worker() { static thread_local bool v = false; return v; }

inline void Worker::loop() {
    in_worker() = true;
    for (;;) {
        std::function<void()> job;
        {
            std::unique_lock<std::mutex> g(m_);
            cv_.wait(g, [this] { return stop_ || busy_; });
            if (stop_ && !busy_) return;
            job = std::move(job_);
        }
        job();
        { std::lock_guard<std::mutex> g(m_); busy_ = false; }
        done_.notify_all();
    }
}

/* ---------------------------------------------------------------- the state of one process */
struct State {
    Worker w;
    std::vector<float> x, acc;       /* the input row of the late experts (a copy: the engine writes h_x again) and their sum */
    std::vector<char> skip;          /* the slots of the current call that wait (their c_yd rows are not summed now) */
    bool pending = false;            /* acc holds a carry that no layer took */
    int target = -1;                 /* the layer that takes the carry */
    int64_t p0 = -1;
    const void* key = nullptr;
    long long n_deferred = 0, n_carried = 0, n_fault = 0;
    bool said = false;
};
inline State& st() { static State s; return s; }

/* Waits for the deferred job (the call site calls it before any use of the shared CPU buffers). No-op on the worker itself and when off. */
inline void join() {
    if (in_worker()) return;
    if (n() == 0) return;
    st().w.wait();
}

/* The late experts of this call. allow = the call site's own guard (T == 1, one member, a next layer exists, no skip mode).
 * ents keeps the now experts (same order); later gets the deferred ones. weight(ent) = the routing weight of the entry.
 * Off or !allow: nothing moves, the skip mask is empty. */
template <class EntT, class WFn>
inline void split(bool allow, std::vector<EntT>& ents, WFn weight, int nslots, std::vector<EntT>& later) {
    State& s = st();
    s.skip.clear();
    later.clear();
    const int k = n();
    if (k == 0 || !allow || ents.size() < 2) return;   /* one CPU expert or none: nothing to overlap the card with but itself; keep it now */
    const int take = std::min<int>(k, (int) ents.size() - 1);   /* at least one expert stays now */
    std::vector<int> ord(ents.size());
    for (size_t i = 0; i < ord.size(); ++i) ord[i] = (int) i;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return weight(ents[(size_t) a]) < weight(ents[(size_t) b]); });
    std::vector<char> late(ents.size(), 0);
    for (int i = 0; i < take; ++i) late[(size_t) ord[(size_t) i]] = 1;
    std::vector<EntT> now;
    s.skip.assign((size_t) std::max(nslots, 0), 0);
    for (size_t i = 0; i < ents.size(); ++i) {
        if (late[i]) {
            later.push_back(ents[i]);
            for (int r = 0; r < ents[i].n; ++r)
                if (ents[i].slot0 + r < nslots) s.skip[(size_t) (ents[i].slot0 + r)] = 1;
        } else {
            now.push_back(ents[i]);
        }
    }
    ents.swap(now);
}

inline bool skip_slot(int sl) {
    const State& s = st();
    return sl >= 0 && (size_t) sl < s.skip.size() && s.skip[(size_t) sl] != 0;
}

/* true: a carry waits (the call site enters its CPU block even with no CPU expert of its own). */
inline bool carry_for(int il, int64_t p0, const void* key) {
    (void) il; (void) p0; (void) key;
    if (n() == 0) return false;
    return st().pending;
}

/* Adds the carry to row (D floats) when one waits; waits for the worker first. A key mismatch = a FAULT line (the carry still enters). */
inline bool add_carry(int il, int64_t p0, const void* key, float* row, size_t D) {   /* true: a carry entered (the caller marks the row) */
    State& s = st();
    if (n() == 0 || !s.pending) return false;
    s.w.wait();
    if (s.target != il || s.p0 != p0 || s.key != key) {
        ++s.n_fault;
        if (s.n_fault <= 4)
            fprintf(stderr, "[one-defer] FAULT: a carry for layer %d pos %lld met layer %d pos %lld (it enters here; count %lld)\n",
                    s.target, (long long) s.p0, il, (long long) p0, s.n_fault);
    }
    const size_t m = std::min(D, s.acc.size());
    for (size_t e = 0; e < m; ++e) row[e] += s.acc[e];
    s.pending = false;
    ++s.n_carried;
    return true;
}

/* Starts the late experts on the worker. fn(x, acc) computes them on the copy x and adds their weighted output to acc (zeroed here). */
template <class Fn>
inline void launch(int target_il, int64_t p0, const void* key, const float* x, size_t D, size_t n_late, Fn fn) {
    State& s = st();
    s.w.wait();
    if (s.pending) {   /* a carry no layer took: it cannot be dropped silently */
        ++s.n_fault;
        if (s.n_fault <= 4) fprintf(stderr, "[one-defer] FAULT: a carry for layer %d was not taken before a new launch (count %lld)\n", s.target, s.n_fault);
    }
    s.x.assign(x, x + D);
    if (!s.pending) s.acc.assign(D, 0.0f);   /* a not-taken carry stays in acc: the new sum adds to it */
    s.pending = true;
    s.target = target_il;
    s.p0 = p0;
    s.key = key;
    s.n_deferred += (long long) n_late;
    if (!s.said) {
        s.said = true;
        fprintf(stderr, "[one-defer] {\"tp\":\"STATE\",\"n\":%d,\"first_layer\":%d,\"late\":%zu}\n", n(), target_il - 1, n_late);
    }
    float* xp = s.x.data();
    float* ap = s.acc.data();
    s.w.submit([fn, xp, ap]() mutable { fn(xp, ap); });
}

/* ---------------------------------------------------------------- the serve form (the decode path's CPU lane thread, serve_lane)
 * The lane thread answers one layer request at a time. stage() keeps the late experts of this layer as a job; the call site publishes the
 * answer of this layer (the card goes on) and then calls run_staged(): the SAME thread computes the late experts while the card runs the
 * next layer. add_carry_row() adds them to the answer of the next layer. No worker thread in this form. */
struct Staged { std::function<void(const float*, float*)> fn; bool on = false; size_t n_late = 0; };
inline Staged& staged() { static Staged s; return s; }

template <class Fn>
inline void stage(int target_il, int64_t p0, const void* key, const float* x, size_t D, size_t n_late, Fn fn) {
    State& s = st();
    Staged& g = staged();
    if (s.pending) {
        ++s.n_fault;
        if (s.n_fault <= 4) fprintf(stderr, "[one-defer] FAULT: a carry for layer %d was not taken before a new stage (count %lld)\n", s.target, s.n_fault);
    }
    s.x.assign(x, x + D);
    if (!s.pending) s.acc.assign(D, 0.0f);
    s.pending = true;
    s.target = target_il;
    s.p0 = p0;
    s.key = key;
    s.n_deferred += (long long) n_late;
    g.fn = fn;
    g.on = true;
    g.n_late = n_late;
    if (!s.said) {
        s.said = true;
        fprintf(stderr, "[one-defer] {\"tp\":\"STATE\",\"n\":%d,\"form\":\"serve\",\"first_layer\":%d,\"late\":%zu}\n", n(), target_il - 1, n_late);
    }
}

/* Runs the staged late experts on the caller thread (after the answer of their layer is published). Off or nothing staged: no effect. */
inline void run_staged() {
    Staged& g = staged();
    if (!g.on) return;
    g.on = false;
    State& s = st();
    g.fn(s.x.data(), s.acc.data());
    g.fn = nullptr;
}

/* The serve form of add_carry: row is the answer row of layer il; zero_first = the row holds no CPU part yet (its old bytes are stale). */
inline bool add_carry_row(int il, float* row, size_t D, bool zero_first) {
    State& s = st();
    if (n() == 0 || !s.pending) return false;
    if (s.target != il) return false;   /* the carry of THIS layer's late experts (staged just now) waits for layer il + 1; a lost one is a FAULT at the next stage */
    if (zero_first) for (size_t e = 0; e < D; ++e) row[e] = 0.0f;
    return add_carry(il, s.p0, s.key, row, D);   /* the serve form keys by layer only (p0 and key are the staged ones) */
}

}}}  // namespace strata::one::defer

#endif
