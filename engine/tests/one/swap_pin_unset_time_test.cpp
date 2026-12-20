// swap_pin_unset_time_test.cpp - host test of B0-28 (S21-M-UNSETTIME), U-B3a-5 (ASD-STE100): with STRATA_ONE_KV_SWAP unset the checkpoint vector OnePinnedVec
// (opt/one_swap_pin.cuh) must cost the same wall time as the parent buffer (::operator new, no fill). A page-fill in construct() (the +47 ms regression class at
// one_swap_pin.cuh construct(U*), 64 MB buffer) must fail this test. The test has a control: the same buffer with a memset fill must be seen as slower.
// g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread -I <tree>/engine/tests/one/swapstub -I <tree>/engine/src -I <tree>/engine/src/one/core -I <tree>/engine/src/one/opt swap_pin_unset_time_test.cpp -o t && ./t
// Rule per request: unset <= 1.05 * parent + 50 us (the 50 us is the timer floor, a ratio of two values of 10 us has no meaning) AND unset - parent < 0.5 ms.
// Each time is the minimum of kReps runs (the minimum has the least load noise). Parent and unset runs alternate.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "one/opt/one_swap_pin.cuh"

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { std::printf("FAIL line %d: %s: ", __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); ++fails; } } while (0)

static const size_t kBytes = 64u << 20;   // 64 MB
static const int kReps = 15;
static volatile char* g_sink;             // the compiler may not drop an allocation that has a visible use

static double ns_since(std::chrono::steady_clock::time_point t0) {
    return (double) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}
// parent: the plain buffer of the old path (::operator new, no fill), allocate + release
static double time_parent_ns() {
    const auto t0 = std::chrono::steady_clock::now();
    char* p = static_cast<char*>(::operator new(kBytes));
    g_sink = p;
    ::operator delete(p);
    return ns_since(t0);
}
// control: the parent plus a page-fill of the whole buffer (what a zero-fill in construct() does)
static double time_filled_ns() {
    const auto t0 = std::chrono::steady_clock::now();
    char* p = static_cast<char*>(::operator new(kBytes));
    std::memset(p, 0, kBytes);
    g_sink = p;
    ::operator delete(p);
    return ns_since(t0);
}
// unset: OnePinnedVec with the switch unset, resize to 64 MB, release
static double time_unset_ns() {
    const auto t0 = std::chrono::steady_clock::now();
    {
        OnePinnedVec<char> v;
        v.resize(kBytes);
        g_sink = v.data();
        CHECK(v.size() == kBytes, "size %zu", v.size());
    }
    return ns_since(t0);
}

int main() {
    ::unsetenv("STRATA_ONE_KV_SWAP");
    CHECK(!one_swap_pin_on(), "the switch is on with the variable unset");
    double par = 1e18, unset = 1e18, fill = 1e18;
    time_parent_ns(); time_unset_ns(); time_filled_ns();   // one warm-up of each
    for (int i = 0; i < kReps; ++i) {
        const double a = time_parent_ns(), b = time_unset_ns(), c = time_filled_ns();
        if (a < par) par = a;
        if (b < unset) unset = b;
        if (c < fill) fill = c;
    }
    const double delta_ms = (unset - par) / 1e6;
    std::printf("unset-time: parent %.4f ms, unset %.4f ms, delta %.4f ms, ratio %.3f, control (fill) %.3f ms\n", par / 1e6, unset / 1e6, delta_ms, unset / par, fill / 1e6);
    CHECK(unset <= 1.05 * par + 50e3, "unset %.4f ms is above 1.05 x parent %.4f ms + 50 us", unset / 1e6, par / 1e6);
    CHECK(delta_ms < 0.5, "unset - parent = %.4f ms, the limit is 0.5 ms", delta_ms);
    // control: the rule must catch a page-fill (the regression class): the filled buffer breaks both limits
    CHECK((fill - par) / 1e6 >= 0.5, "control: a page-fill of 64 MB costs only %.4f ms over the parent: the test cannot see the regression class", (fill - par) / 1e6);
    CHECK(fill > 1.05 * par + 50e3, "control: the fill passes the ratio rule");
    // the pinned paths stay untouched: the switch is unset, so no block was booked
    CHECK(one_ckpt_stat().pinned_blocks == 0 && one_ckpt_stat().refused == 0, "a pinned block was made with the switch unset");
    if (fails) { std::printf("swap_pin_unset_time_test: %d FAIL\n", fails); return 1; }
    std::printf("swap_pin_unset_time_test: ALL PASS\n");
    return 0;
}
