// core/one_lane_jobs.hpp - WP6, 29 Nov 2026: the bytes of src/dsv41/ds4_lane_jobs.hpp. Diff: each std::getenv is
// ::strata::one::lane::env (one_lane_env.hpp), and one include line for it. The namespace strata::ds4::lane is strata::one::lane::jobs (WP6 rev c: no model name in the core). Nothing else.
// src/dsv41/ds4_lane_jobs.hpp - lane-v2: how the CPU lane's batches are cut into jobs and which cores take them; shared by the engine
// (ds4_model.cu: cpu_experts_iq, pools_for) and /data/apps/build-dsv41/bench-cpulane.  Neither switch changes an output bit: every row is
// still one job's whole sum, whichever core runs it and however the rows are grouped.
#pragma once
#include "one_lane_env.hpp"
#include "one_env.hpp"   // fold::flag, fold::inum (a bad value = exit 2)

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#if defined(__linux__)
#include <unistd.h>
#endif

namespace strata::one::lane::jobs {

struct Job {
    int e, r0, r1;   // the entry (its place in the call's list), rows [r0, r1) of its part
};

// STRATA_ONE_LANE_TAIL=<rows> (default 16; its old name is an alias row; 0: off - every job RB rows, the old list exactly): a batch's last threads x RB rows go out in jobs of
// this many rows, so the cores end a batch together instead of waiting for the slowest core's last 64-row job (an E-core's gate/up job is
// 1.6x a P-core's, bench-cpulane)
inline int tail_rows() {
    static const int t = [] {
        const char* v = ::strata::one::lane::env("STRATA_ONE_LANE_TAIL");
        return v != nullptr ? (int) ::strata::one::fold::inum("STRATA_ONE_LANE_TAIL", v, 0, 1000000) : 16;
    }();
    return t;
}
// ne entries of n rows, in entry order: jobs of RB rows, then (0 < tail < RB) the last min(ne n, threads RB) rows in jobs of `tail`
inline void plan(std::vector<Job>& jobs, int ne, int n, int RB, int tail, int threads) {
    jobs.clear();
    const long total = (long) ne * n;
    const long small = tail > 0 && tail < RB ? std::min<long>(total, (long) std::max(1, threads) * RB) : 0;
    const long big_end = total - small;
    long at = 0;
    for (int e = 0; e < ne; ++e)
        for (int r = 0; r < n;) {
            int len = at < big_end ? (int) std::min<long>(RB, big_end - at) : tail;
            len = std::min(len, n - r);
            jobs.push_back({e, r, r + len});
            r += len;
            at += len;
        }
}

inline std::string read_text(const std::string& p) {
    std::ifstream f(p);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}
inline bool in_cpu_list(const std::string& s, int cpu) {   // "0-11,14" has cpu
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ',')) {
        if (t.empty() || t[0] < '0' || t[0] > '9') continue;
        const size_t d = t.find('-');
        const int a = std::atoi(t.c_str()), b = d == std::string::npos ? a : std::atoi(t.c_str() + d + 1);
        if (cpu >= a && cpu <= b) return true;
    }
    return false;
}
// A low-power E-core: on a hybrid Intel CPU (Linux: the cpu_atom PMU lists the E-cores), an E-core without an L3 - Meteor Lake's two
// SoC-tile cores (2.5 GHz): 0.35-0.6 GB/s of expert rows against 1.7 on a compute-tile E-core and 2.7 on a P-core (bench-cpulane, Core
// Ultra 9 185H), so a lane job that lands there last holds the whole batch.
inline bool lpe_cpu(int cpu) {
#if defined(__linux__)
    static const std::string atom = read_text("/sys/devices/cpu_atom/cpus");
    if (atom.empty() || !in_cpu_list(atom, cpu)) return false;
    const std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cache/index3";
    return access(p.c_str(), F_OK) != 0;
#else
    (void) cpu;
    return false;
#endif
}
// STRATA_ONE_LANE_LPE=1: the low-power E-cores work in the lane as before; default (0): they are left out of its pools
inline bool lpe_on() {
    static const bool on = [] {
        const char* v = ::strata::one::lane::env("STRATA_ONE_LANE_LPE");
        return v != nullptr && ::strata::one::fold::flag("STRATA_ONE_LANE_LPE", v);
    }();
    return on;
}
// v without its low-power E-cores (unless STRATA_ONE_LANE_LPE=1, or every one of them is one); returns how many it took out
inline int drop_lpe(std::vector<int>& v) {
    if (lpe_on()) return 0;
    std::vector<int> w;
    for (int c : v)
        if (!lpe_cpu(c)) w.push_back(c);
    const int out = (int) (v.size() - w.size());
    if (w.empty()) return 0;
    v.swap(w);
    return out;
}

}  // namespace strata::one::lane::jobs
