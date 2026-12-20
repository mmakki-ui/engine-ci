// e2_work_test.cpp - U-B3a-4e (RULING-B3A-GATE4.md 3.1): N of the live reserve rule = the sessions in work, from the serve loop, not from the slots that the engine allocated.
// Host test (no CUDA). It tests the tracker of ink_e2.h (e2_work_*) and the way that the backend hook feeds reserve_session_change: the call list for a 2-slot engine goes N = 1, 2, 1.
// ASD-STE100.
#include <cstdio>
#include <string>
#include <vector>
#include "one/core/one_admit.hpp"

static int fails = 0;
#define CHECK(c, msg) do { if (!(c)) { ++fails; std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, msg); } } while (0)

// The stub of the executor: it records each call of reserve_session_change (n_now, queue_depth), as ink_cuda_backend.cu does in its hook.
struct StubE2 {
    std::vector<int> n_calls, q_calls;
    std::vector<int> kinds;   // 1 = rise, -1 = fall, 0 = same, as the branches of ink_e2.cuh reserve_session_change
    int res_n_last = 1;       // as ink_e2.cuh: the open sessions at the last call
    void reserve_anchor(int n_load) { res_n_last = n_load; }   // as ink_e2.cuh reserve_anchor: the N of the load placement
    void reserve_session_change(int n_now, int q) {
        n_calls.push_back(n_now); q_calls.push_back(q);
        kinds.push_back(n_now > res_n_last ? 1 : (n_now < res_n_last ? -1 : 0));
        res_n_last = n_now;
    }
};

int main() {
    one_admit::WorkTracker& wt = one_admit::work_tracker();
    wt.reset();
    StubE2 e2;
    int queue_depth = 0;
    wt.on_admit = [&](int n_now) { e2.reserve_session_change(n_now, queue_depth); };   // the hook of the backend (init)

    // a 2-slot engine that allocated both slots at the start: no request in work, N = 1 (the minimum), no call
    CHECK(wt.count() == 1 && e2.n_calls.empty(), "2 slots allocated, 0 requests in work: N = 1, no call");

    wt.set(0, true);   // admit of request A (slot 0)
    CHECK(wt.count() == 1 && e2.n_calls.size() == 1 && e2.n_calls[0] == 1, "request A: N = 1 (a call with 1)");
    wt.set(0, true);   // the same fact again: no event
    CHECK(e2.n_calls.size() == 1, "the same flag again: no second call");

    queue_depth = 0;
    wt.set(1, true);   // admit of request B (slot 1): the rise
    CHECK(wt.count() == 2 && e2.n_calls.size() == 2 && e2.n_calls[1] == 2, "request B: N = 2 (a rise call with 2)");

    queue_depth = 0;
    wt.set(1, false);  // B ends
    CHECK(wt.count() == 1 && e2.n_calls.size() == 2, "request B ends: N = 1, NO hook call (the flag clears only)");
    wt.set(1, true);   // a new request in slot 1 while A is in work: the count is 2, the same as after the admit before
    CHECK(e2.n_calls.size() == 3 && e2.n_calls[2] == 2, "the next admit with A still in work: the hook gets n_eval 2 (no fall)");
    wt.set(1, false);
    wt.set(0, false);  // both end: N = 1 (minimum), still no call
    CHECK(wt.count() == 1 && e2.n_calls.size() == 3, "both requests end: no hook call");
    wt.set(0, true);   // the first admit of a solo interval: the count is 1, but the admit before it left 2 in work: n_eval 2, NOT a fall
    CHECK(e2.n_calls.size() == 4 && e2.n_calls[3] == 2, "the first admit after a 2-slot interval: n_eval = max(1, 2) = 2 (no fall)");
    wt.set(0, false);
    queue_depth = 3;
    wt.set(0, true);   // the second admit of a solo interval (a full interval with 1 request in work): n_eval 1, the fall, with the queue depth of the loop
    CHECK(e2.n_calls.size() == 5 && e2.n_calls[4] == 1 && e2.q_calls[4] == 3, "the second admit of a solo interval: n_eval 1 (a fall), carries the queue depth (3): the executor holds the step");
    wt.set(0, false);
    CHECK(wt.count() == 1 && e2.n_calls.size() == 5, "last request ends: N = 1, no call");

    // a slot that holds a prefix for reuse and has no request in work is not counted
    CHECK(!wt.is_on(0) && !wt.is_on(1), "no slot in work: both flags false (a lent ring may go; its prefix stays)");
    // a parked request keeps its flag: the serve loop does not clear it at a park (only at the request end)
    wt.set(1, true);
    CHECK(wt.is_on(1) && wt.count() == 1, "request in slot 1 in work (parked or running): flag true");

    // a bad slot number is ignored
    const size_t before = e2.n_calls.size();
    wt.set(-1, true); wt.set(100000, true);
    CHECK(e2.n_calls.size() == before, "a slot out of range: no flag, no call");

    // reset (backend cleanup): no flag, no hook
    wt.reset();
    wt.set(0, true);
    CHECK(e2.n_calls.size() == before && wt.count() == 1, "after reset the hook is gone: no call");

    // U-B3a-4e fix round 1: the first call after the load is a fall from P (the load placement N), so the first N = 1 call prunes, lends and promotes slab 0
    {
        wt.reset();
        StubE2 f;
        f.reserve_anchor(one_admit::work_load_n(2));   // a 2-card-slot engine (msf2 parking K = 2)
        wt.on_admit = [&](int n_now) { f.reserve_session_change(n_now, 0); };
        wt.set(0, true);             // p1: the first request, N = 1
        CHECK(f.kinds.size() == 1 && f.kinds[0] == -1, "the first call after the load (N = 1, K = 2) is a fall from P");
        wt.set(1, true);             // p2: N = 2, a rise
        CHECK(f.kinds.size() == 2 && f.kinds[1] == 1, "the next call (N = 2) is a rise");
        for (int i = 0; i < 24; ++i) { const int s = i % 2; wt.set(s, false); wt.set(s, true); }   // the n2 workload: each request ends and the next enters, the other slot in work
        int falls = 0; for (const int k : f.kinds) falls += (k == -1) ? 1 : 0;
        CHECK(falls == 1, "24 request ends and admits with the other slot in work: no fall after the first (the fault of rehearsal 5: 16 falls in leg n2)");
        wt.reset();
        StubE2 g;
        g.reserve_anchor(one_admit::work_load_n(1));   // dps2 or a 1-slot engine: the load placement is N = 1
        wt.on_admit = [&](int n_now) { g.reserve_session_change(n_now, 0); };
        wt.set(0, true);
        CHECK(g.kinds.size() == 1 && g.kinds[0] == 0, "a 1-slot engine: the first N = 1 call is not a fall");
        CHECK(one_admit::work_load_n(0) == 1 && one_admit::work_load_n(-3) == 1, "the load N is at least 1");
    }

    std::printf(fails == 0 ? "PASS e2_work_test: 0 fault(s)\n" : "FAIL e2_work_test: %d fault(s)\n", fails);
    return fails == 0 ? 0 : 1;
}
