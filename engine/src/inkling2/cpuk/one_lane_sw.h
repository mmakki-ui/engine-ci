// cpuk/one_lane_sw.h - WP6F, 29 Nov 2026. ASD-STE100. ink_trace::cpuk() = strata::one::lane::on(): the ONE reader of STRATA_ONE_LANE (core/one_lane.hpp).
// INK_CPUK is an alias row of the overlay (it is not read here). The 17 call sites of cpuk() keep the name until the grant for their lines (the call sites of ink_hybrid.cuh and ink_runner.cuh that
// lie outside the ranges of WP6) is in; then each calls lane::on() and this file is deleted. The RUN line has the same form as before; t_ms is the steady clock in ms, req is 0.
#pragma once
#include <atomic>
#include <chrono>
#include <cstdio>
#include "../one/core/one_lane.hpp"
namespace ink_trace {
inline bool cpuk() { return ::strata::one::lane::on(); }
inline void cpuk_ran(int threads) {   // RUN: one a process, when the CPU pool starts
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    std::fprintf(stderr, "[ink-cpuk] {\"v\":3,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\",\"threads\":%d,\"fix\":\"t2det3\"}\n",
                 ms, 0LL, threads);
}
}  // namespace ink_trace
