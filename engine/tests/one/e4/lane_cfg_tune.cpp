// engine/tests/one/e4/lane_cfg_tune.cpp - case T of LANE-CFG.sh (row DS-012). ASD-STE100.
// tune_lane of the parent (OLD build) and of the tree (NEW build) are cut from ds4_model.cu and run over random hosts with a VIRTUAL clock: a call of
// the probe adds the cost of the pool that is in use, a sleep adds its time, and no wall time is used. Each run prints what tune_lane leaves behind:
// the pool in use, the lane name and report, the CPU ids, the number of probe calls, the clock, and the line that it wrote to stderr. OLD = NEW.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "one_lane.hpp"
#ifdef TUNE_NEW
#include "ds4_one_lane.hpp"   // the real adapter: tune_rows() reads pair.lane.tune.* of STRATA_ONE_PAIR
#endif

static double g_clock = 0;
static long long g_calls = 0;
static double now_ms() { return g_clock; }
static void pin_self(int) {}
namespace std { namespace this_thread {
inline void vsleep(const std::chrono::milliseconds& d) { g_clock += (double) d.count(); }
}}
#define sleep_for(d) vsleep(d)

namespace os {
struct Core {
    std::vector<int> cpus;
    int eff = 0;
};
}  // namespace os

struct Pool {
    int id;
    int n;
    Pool(int nw, const std::vector<int>&, int) : id(0), n(nw) {}
    int size() const { return n + 1; }
};
struct Layer {
    int n_exp = 0;
    std::vector<int> slot;
};
struct Ent {
    int e = 0, n = 0, slot0 = 0;
    int tok[8] = {};
};
struct Gdims { int nl = 0, dim = 0; };
struct Opt { int cpu_threads = 0; };

static std::vector<double> g_cost;   // the cost of one probe call for the pool id

struct Impl {
    Opt o;
    Gdims g;
    std::vector<Layer> L;
    std::vector<std::unique_ptr<Pool>> pools;
    std::vector<std::vector<int>> cores;
    std::vector<std::vector<os::Core>> core_threads;
    int NH = 1;
    bool file_experts = false;
    std::string lane_name = "cores", lane_report;
    std::vector<int> lane_cpu_ids;
    bool tune_probe_ = false;
    static constexpr double kLaneGain = 0.05;   // the parent's member (the tree text has none)
    int cpu_threads() const {
        int n = 0;
        for (const auto& pl : pools) n += pl->size() - 1;
        return n + 1;
    }
    void cpu_experts(const Layer&, const float*, const std::vector<Ent>&, size_t) {
        ++g_calls;
        g_clock += g_cost[(size_t) pools[0]->id] * (1.0 + 0.004 * (double) (g_calls % 5));
    }
#ifdef TUNE_NEW
    using LaneCfg = ::strata::one::lane::Cfg;
#else
#include "cfgs_cut.inc"
#endif
    std::vector<std::unique_ptr<Pool>> pools_for(const LaneCfg& c, std::vector<int>* ids = nullptr) const {
        std::vector<std::unique_ptr<Pool>> out;
        for (size_t X = 0; X < c.cpus.size(); ++X) {
            auto p = std::make_unique<Pool>((int) c.cpus[X].size(), c.cpus[X], 0);
            size_t k = 0;
            while (k < 8 && c.name != names()[k]) ++k;
            p->id = (int) k;
            out.push_back(std::move(p));
            if (ids != nullptr) ids->insert(ids->end(), c.cpus[X].begin(), c.cpus[X].end());
        }
        return out;
    }
    static const char* const* names() { static const char* const n[9] = {"cores", "smt", "pcores", "node", "", "", "", "", ""}; return n; }
#include "tune_cut.inc"
#ifdef TUNE_NEW
    void run_tune() {   // the call of the tree (ds4_model.cu run_lane_tune): the port of the family and the core flow
        LaneTunePort port(*this);
        ::strata::one::lane::tune_run(port);
    }
#else
    void run_tune() { tune_lane(); }
#endif
};

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    unsetenv("STRATA_DS4_CPU_LANE");
    unsetenv("STRATA_ONE_LANE_THREADS");
#ifdef TUNE_NEW
    setenv("STRATA_ONE_PROFILE", "/dev/null", 1);
    if (std::getenv("TUNE_PAIR") != nullptr) setenv("STRATA_ONE_PAIR", std::getenv("TUNE_PAIR"), 1);
#endif
    uint64_t x = 0x1234567887654321ull;
    auto rnd = [&](uint64_t n) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x % n; };
    long long ran = 0;
    for (int it = 0; it < 600; ++it) {
        Impl I;
        const int nodes = 1 + (int) rnd(3);
        int cpu = 0;
        const bool smt = rnd(2) != 0, mixed = rnd(3) != 0;
        for (int n = 0; n < nodes; ++n) {
            std::vector<os::Core> part;
            const int nc = 2 + (int) rnd(10);
            for (int c = 0; c < nc; ++c) {
                os::Core co;
                for (int t = 0, th = smt ? 2 : 1; t < th; ++t) co.cpus.push_back(cpu++);
                co.eff = mixed ? (int) rnd(3) : 1;
                part.push_back(co);
            }
            I.core_threads.push_back(part);
            std::vector<int> pc;
            for (const auto& co : part) pc.push_back(co.cpus[0]);
            I.cores.push_back(pc);
        }
        I.NH = 1 + (int) rnd(2);
        I.file_experts = rnd(2) != 0;
        I.g.nl = 1 + (int) rnd(5);
        I.g.dim = 8;
        for (int i = 0; i < I.g.nl; ++i) {
            Layer l;
            l.n_exp = rnd(3) == 0 ? (int) rnd(14) : (int) rnd(80);
            for (int e = 0; e < l.n_exp; ++e) l.slot.push_back(rnd(3) == 0 ? (int) e : -1);
            I.L.push_back(l);
        }
        I.o.cpu_threads = 0;
        g_cost.assign(9, 0.0);
        for (auto& c : g_cost) c = 0.5 + (double) rnd(300) / 100.0;
        if (rnd(3) == 0) for (auto& c : g_cost) c = 1.0 + (double) rnd(8) / 100.0;   // within a few percent: the gain rule decides
        // the pools in use at the start: the first configuration of the host (cores), as make_pools does
        {
#ifdef TUNE_NEW
            const auto cfgs = ::strata::one::lane::cfg_sets(I.core_threads, I.NH, I.file_experts);
#else
            const auto cfgs = I.lane_cfgs();
#endif
            I.pools = I.pools_for(cfgs[0], &I.lane_cpu_ids);
        }
        g_clock = 0;
        g_calls = 0;
        std::printf("it=%d pools0=%d\n", it, I.pools.empty() ? -1 : I.pools[0]->id);
        I.run_tune();
        std::printf("it=%d => pool=%d name=%s report=[%s] ids=%zu calls=%lld clock=%.3f\n", it, I.pools.empty() ? -1 : I.pools[0]->id, I.lane_name.c_str(),
                    I.lane_report.c_str(), I.lane_cpu_ids.size(), g_calls, g_clock);
        ran += g_calls > 0;
    }
    std::printf("probes ran in %lld of 600 hosts\n", ran);
    return 0;
}
