// engine/tests/one/e4/lane_cfg_cfgs.cpp - case C of LANE-CFG.sh (rows DS-010 and DS-011). ASD-STE100.
// The parent text (struct LaneCfg and lane_cfgs, cut from ds4_model.cu of the base) runs over random CPU topologies, and so does the core
// function strata::one::lane::cfg_sets. The names, the cpu lists and the measured flags must be equal.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include "one_lane.hpp"

namespace os {
struct Core {
    std::vector<int> cpus;
    int eff = 0;
};
}  // namespace os

struct Impl {
    std::vector<std::vector<os::Core>> core_threads;
    int NH = 1;
    bool file_experts = false;
#include "cfgs_cut.inc"
};

int main() {
    uint64_t x = 0x2545f4914f6cdd1dull;
    auto rnd = [&](uint64_t n) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x % n; };
    long long n_cases = 0, n_cfg = 0;
    bool seen[4] = {false, false, false, false};   // smt, pcores, node, a 2-part split
    for (int it = 0; it < 20000; ++it) {
        Impl I;
        const int nodes = (int) rnd(4);
        int cpu = 0;
        const bool smt = rnd(2) != 0, mixed = rnd(2) != 0;
        for (int n = 0; n < nodes; ++n) {
            std::vector<os::Core> part;
            const int nc = (int) rnd(12);
            for (int c = 0; c < nc; ++c) {
                os::Core co;
                const int th = smt ? 1 + (int) rnd(3) : 1;
                for (int t = 0; t < th; ++t) co.cpus.push_back(cpu++);
                co.eff = mixed ? (int) rnd(3) : 1;
                part.push_back(co);
            }
            I.core_threads.push_back(part);
        }
        I.NH = (int) rnd(4);
        I.file_experts = rnd(2) != 0;
        const auto a = I.lane_cfgs();
        const auto b = strata::one::lane::cfg_sets(I.core_threads, I.NH, I.file_experts);
        if (a.size() != b.size()) { std::printf("FAULT it %d: %zu configs against %zu\n", it, a.size(), b.size()); return 1; }
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i].name != b[i].name || a[i].cpus != b[i].cpus || a[i].measured != b[i].measured) {
                std::printf("FAULT it %d config %zu (%s)\n", it, i, a[i].name.c_str());
                return 1;
            }
        for (const auto& c : a) {
            seen[0] = seen[0] || c.name == "smt";
            seen[1] = seen[1] || c.name == "pcores";
            seen[2] = seen[2] || c.name == "node";
            seen[3] = seen[3] || c.cpus.size() == 2;
        }
        ++n_cases;
        n_cfg += (long long) a.size();
    }
    if (!(seen[0] && seen[1] && seen[2] && seen[3])) { std::printf("FAULT the random run never reached smt, pcores, node or a split of 2 parts\n"); return 1; }
    std::printf("LANE-CFG C: %lld random topologies, %lld configurations (cores, smt, pcores, node, split): the core gives the names, cpu lists and flags of the parent\n", n_cases, n_cfg);
    return 0;
}
