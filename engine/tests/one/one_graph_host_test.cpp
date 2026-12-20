// one_graph_host_test.cpp - host test of core/one_graph_host.hpp with the stub runtime (stub/cuda_runtime.h). ASD-STE100.
// Build: g++ -std=c++17 -Wall -Wextra -Werror -I stub -I <worktree>/engine/src/one/core one_graph_host_test.cpp -o t && ./t
// It does NOT test the real CUDA driver. It tests: the env switch, the route rule and the grouping rule against copies of the parent text,
// and the order rules of the fork/join/host node use (random topological replay: a missing edge gives a wrong result).
#include <sys/wait.h>
#include <unistd.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include "cuda_runtime.h"
#include "one_graph_host.hpp"

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

namespace ogh = one_graph_host;
constexpr int E = 32, TOPK = 8;

struct Group { int eid = 0, count = 0, pids[16] = {}, out_slots[16] = {}; };

// ---- the parent text, copied (ink_hybrid.cuh eid_to_grp loop and b1_list loop of launch_ink_moe_hybrid, M = 2..16) ----
static int parent_groups(const std::vector<std::pair<int, int>>& cpu_pairs, Group* g) {
    int eid_to_grp[E]; std::memset(eid_to_grp, -1, sizeof(eid_to_grp));
    int ng = 0; const int np = (int)cpu_pairs.size();
    for (int j = 0; j < np; ++j) {
        const int pid = cpu_pairs[j].first, e = cpu_pairs[j].second;
        int gi = eid_to_grp[e];
        if (gi < 0) { gi = ng++; eid_to_grp[e] = gi; g[gi].eid = e; g[gi].count = 0; }
        auto& grp = g[gi];
        if (grp.count < 16) { const int k = grp.count++; grp.pids[k] = pid; grp.out_slots[k] = j; }
    }
    return ng;
}
static void parent_route(const int* idx, int n, const uint8_t* tier, const uint8_t* route, std::vector<int>& cpu_eids, std::vector<std::pair<int, int>>& cpu_pairs, uint64_t& lo, uint64_t& hi, int& nlink) {
    std::vector<int> b1_list; int ecnt1[E] = {};
    for (int i = 0; i < n; ++i) { const int e = idx[i]; if (e >= 0 && e < E && tier[e] == 1) { if (ecnt1[e] == 0) b1_list.push_back(e); ++ecnt1[e]; } }
    uint8_t b1_cpu[E] = {}; nlink = 0; lo = hi = 0;
    for (int e : b1_list) { if (route[e]) { b1_cpu[e] = 1; if (e < 64) lo |= 1ull << e; else hi |= 1ull << (e - 64); cpu_eids.push_back(e); } else ++nlink; }
    for (int p = 0; p < n; ++p) { const int e = idx[p]; if (e >= 0 && e < E && b1_cpu[e]) cpu_pairs.push_back({p, e}); }
}

static void test_rules() {
    std::mt19937 rng(7);
    for (int it = 0; it < 2000; ++it) {
        const int M = 1 + rng() % 16, n = M * TOPK;
        uint8_t tier[E], route[E];
        for (int e = 0; e < E; ++e) { tier[e] = rng() % 3; route[e] = rng() % 2; }
        int idx[128];
        for (int p = 0; p < n; ++p) idx[p] = (rng() % 20 == 0) ? -1 : (int)(rng() % E);
        std::vector<int> pe; std::vector<std::pair<int, int>> pp; uint64_t lo, hi; int nl;
        parent_route(idx, n, tier, route, pe, pp, lo, hi, nl);
        ogh::State s; ogh::Ctl c; int n_link = 0;
        const int rc = ogh::route_by_table(idx, n, E, [&](int e) { return tier[e] == 1; }, [&](int) { return false; }, [&](int e) { return route[e] != 0; }, s, c, n_link);
        CHECK(rc == 0 && n_link == nl && c.lo == lo && c.hi == hi && s.n_cpu == (int)pe.size() && s.np == (int)pp.size() && c.np == s.np);
        for (size_t i = 0; i < pe.size(); ++i) CHECK(s.cpu_eids[i] == pe[i]);
        for (size_t i = 0; i < pp.size(); ++i) CHECK(s.pair_p[i] == pp[i].first && s.pair_e[i] == pp[i].second);
        Group a[E], b[E];
        const int na = parent_groups(pp, a), nb = ogh::group_pairs(s.pair_p, s.pair_e, s.np, E, b);
        CHECK(na == nb);
        for (int g = 0; g < na && g < nb; ++g) {
            CHECK(a[g].eid == b[g].eid && a[g].count == b[g].count);
            for (int k = 0; k < a[g].count; ++k) CHECK(a[g].pids[k] == b[g].pids[k] && a[g].out_slots[k] == b[g].out_slots[k]);
        }
    }
    // a stray pick = -1; negative experts = -1; > 128 experts is accepted
    ogh::State s; ogh::Ctl c; int nl = 0; int idx[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    CHECK(ogh::route_by_table(idx, 8, E, [](int) { return true; }, [](int e) { return e == 5; }, [](int) { return true; }, s, c, nl) == -1);
    CHECK(ogh::route_by_table(idx, 8, -1, [](int) { return true; }, [](int) { return false; }, [](int) { return true; }, s, c, nl) == -1);
    CHECK(ogh::route_by_table(idx, 8, 129, [](int) { return true; }, [](int) { return false; }, [](int) { return true; }, s, c, nl) == 0);
}

static void test_env() {
    unsetenv(ogh::kEnv); CHECK(ogh::mode() == 0);
    setenv(ogh::kEnv, "", 1); CHECK(ogh::mode() == 0);
    setenv(ogh::kEnv, "0", 1); CHECK(ogh::mode() == 0);
    setenv(ogh::kEnv, "1", 1); CHECK(ogh::mode() == 1 && ogh::on());
    for (const char* bad : {"2", "on", "yes", " 1"}) {   // a bad value exits 2
        fflush(stdout);
        const pid_t pid = fork();
        if (pid == 0) { setenv(ogh::kEnv, bad, 1); freopen("/dev/null", "w", stderr); (void)ogh::mode(); _exit(0); }
        int st = 0; waitpid(pid, &st, 0);
        CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 2);
    }
    unsetenv(ogh::kEnv);
}

// ---- a model of a hybrid visit that uses the core API like ink_hybrid_gh.cuh does ----
struct Mini {
    ogh::State gh;
    int M = 1;
    double dev_x[16];            // device row inputs
    double dev_w[16 * TOPK];     // topk weights
    int dev_idx[16 * TOPK];      // topk indices (device)
    double dev_y_pair[16 * TOPK];
    double dev_out[16];
    int h_idx[16 * TOPK];        // pinned host copies
    double h_x[16];
    double h_y[16 * TOPK];       // lane rows
    int h_p[16 * TOPK];
    uint8_t tier[E], route[E];
    int calls_in_node = 0;
} mn;

static double fexp(int e, double x) { return x * (e + 1) + 0.5; }
static void CUDART_CB node_route(void* p) {
    auto* c = static_cast<ogh::VisitCtx*>(p); int nl = 0;
    const int rc = ogh::route_by_table(mn.h_idx, c->rows * TOPK, E, [&](int e) { return mn.tier[e] == 1; }, [](int) { return false; }, [&](int e) { return mn.route[e] != 0; }, mn.gh, *mn.gh.ctl, nl);
    if (rc != 0) std::abort();
    ++mn.calls_in_node;
}
static void CUDART_CB node_lane(void* p) {
    auto* c = static_cast<ogh::VisitCtx*>(p); (void)c;
    Group g[E]; const int ng = ogh::group_pairs(mn.gh.pair_p, mn.gh.pair_e, mn.gh.np, E, g);
    for (int gi = 0; gi < ng; ++gi) for (int k = 0; k < g[gi].count; ++k) {
        const int pid = g[gi].pids[k], os = g[gi].out_slots[k];
        mn.h_p[os] = pid;
        mn.h_y[os] = fexp(g[gi].eid, mn.h_x[pid / TOPK]);
    }
}
// the visit: stream order of ink_gh::visit (M >= 2 block). The ops stand for the kernels.
static void visit(cudaStream_t st, int layer) {
    const int M = mn.M; auto* c = mn.gh.add(&mn, layer, M);
    stub_issue(st, [M] { for (int p = 0; p < M * TOPK; ++p) mn.dev_y_pair[p] = 0.0; });                      // memset y_pair
    cudaMemcpyAsync(mn.h_idx, mn.dev_idx, M * TOPK * sizeof(int), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(mn.h_x, mn.dev_x, M * sizeof(double), cudaMemcpyDeviceToHost, st);
    ogh::launch_host(st, node_route, c);
    mn.gh.fork(st);
    ogh::launch_host(mn.gh.side, node_lane, c);
    stub_issue(st, [M] {                                                                                      // dispatch with the masked table: reads the mask of the control block
        for (int p = 0; p < M * TOPK; ++p) {
            const int e = mn.dev_idx[p]; const uint64_t w = e < 64 ? mn.gh.ctl->lo : mn.gh.ctl->hi;
            const bool masked = ((w >> (e & 63)) & 1ull) != 0;
            if (!masked) mn.dev_y_pair[p] = fexp(e, mn.dev_x[p / TOPK]) * mn.dev_w[p];
        }
    });
    mn.gh.join(st);
    stub_issue(st, [] { for (int j = 0; j < mn.gh.ctl->np; ++j) mn.dev_y_pair[mn.h_p[j]] = mn.h_y[j] * mn.dev_w[mn.h_p[j]]; });   // scatter, fixed grid, np from the control block
    stub_issue(st, [M] { for (int r = 0; r < M; ++r) { double s = 0; for (int k = 0; k < TOPK; ++k) s += mn.dev_y_pair[r * TOPK + k]; mn.dev_out[r] = mn.dev_x[r] * 0.25 + s * 1e-3; } });   // reduce8 + the residual
    stub_issue(st, [M] { for (int r = 0; r < M; ++r) mn.dev_x[r] = mn.dev_out[r]; });                                 // the next visit reads this output
}
static void route_router(cudaStream_t st, int layer) {   // the device router: idx and weights from x (a pure function)
    const int M = mn.M;
    stub_issue(st, [M, layer] { for (int p = 0; p < M * TOPK; ++p) { const double x = mn.dev_x[p / TOPK]; mn.dev_idx[p] = (int)((long long)std::floor(std::fabs(x) * 1000.0 + p * 7 + layer * 3) % E); mn.dev_w[p] = 0.1 + 0.01 * ((p * 5 + layer) % 9); } });
}
static void ref_step(const double* x_in, int M, int layers, double* out) {   // the parent order: no node, plain loops
    double x[16]; for (int r = 0; r < M; ++r) x[r] = x_in[r];
    for (int l = 0; l < layers; ++l) {
        int idx[128]; double w[128], yp[128];
        for (int p = 0; p < M * TOPK; ++p) { idx[p] = (int)((long long)std::floor(std::fabs(x[p / TOPK]) * 1000.0 + p * 7 + l * 3) % E); w[p] = 0.1 + 0.01 * ((p * 5 + l) % 9); yp[p] = fexp(idx[p], x[p / TOPK]) * w[p]; }
        double o[16]; for (int r = 0; r < M; ++r) { double s = 0; for (int k = 0; k < TOPK; ++k) s += yp[r * TOPK + k]; o[r] = x[r] * 0.25 + s * 1e-3; }
        for (int r = 0; r < M; ++r) x[r] = o[r];
    }
    for (int r = 0; r < M; ++r) out[r] = x[r];
}
static void emit_step(cudaStream_t st, int layers) { for (int l = 0; l < layers; ++l) { route_router(st, l); visit(st, l); } }

static void test_graph() {
    std::mt19937 rng(11);
    for (int e = 0; e < E; ++e) { mn.tier[e] = (e % 3 == 0) ? 1 : 0; mn.route[e] = (e % 2 == 0); }
    CHECK(mn.gh.init() == cudaSuccess && mn.gh.ready);
    cudaStream_t st; cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    const int L = 4;
    for (int M : {2, 5, 16}) {
        mn.M = M;
        // eager emit (the same code, no capture)
        for (int it = 0; it < 20; ++it) {
            double in[16], ref[16];
            for (int r = 0; r < M; ++r) { in[r] = (rng() % 2000) / 100.0 - 10.0; mn.dev_x[r] = in[r]; }
            ref_step(in, M, L, ref); emit_step(st, L);
            for (int r = 0; r < M; ++r) CHECK(ref[r] == mn.dev_out[r]);
        }
        // capture once, replay with new inputs: the node pointers live in the graph
        cudaGraph_t gr = nullptr; cudaGraphExec_t ex = nullptr;
        cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
        emit_step(st, L);
        cudaStreamEndCapture(st, &gr); cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0);
        CHECK(mn.gh.side->cap == nullptr && st->cap == nullptr);   // both streams left the capture
        int used_lane = 0;
        for (int it = 0; it < 200; ++it) {
            double in[16], ref[16];
            for (int r = 0; r < M; ++r) { in[r] = (rng() % 2000) / 100.0 - 10.0; mn.dev_x[r] = in[r]; }
            ref_step(in, M, L, ref); cudaGraphLaunch(ex, st);
            for (int r = 0; r < M; ++r) CHECK(ref[r] == mn.dev_out[r]);
            used_lane += mn.gh.np > 0;
        }
        CHECK(used_lane > 0);   // the test hits the lane
    }
    CHECK(mn.calls_in_node > 0);
    mn.gh.destroy(); CHECK(!mn.gh.ready);
}

// ---- fix try 1: plan epoch and destroy (review BLOCKER 1, 2, MAJOR 3) ----
struct KeyModel { int M, gh; bool operator==(const KeyModel& o) const { return M == o.M && gh == o.gh; } };
static KeyModel key_of(const ogh::State& s, int M) { return KeyModel{M, s.armed ? 1 + (int)(s.epoch & 0x3fffffffu) : 0}; }   // the same form as ink_runner.cuh ghk()

static void test_epoch_destroy() {
    ogh::State s;
    CHECK(s.init() == cudaSuccess && s.ready);
    float hy[4] = {}; int32_t hp[4] = {};
    CHECK(s.map_rows(hy, hp) == cudaSuccess && s.d_y != nullptr && s.d_p != nullptr);
    s.armed = false;
    const KeyModel pre = key_of(s, 4);            // a graph captured before a demote (all GPU, not armed)
    s.plan_event();                                // a slab demote
    s.armed = true; s.armed_m = 4;
    const KeyModel post = key_of(s, 4);            // the same M, armed: it must not find the pre-demote graph
    CHECK(!(pre == post));
    const KeyModel armed_a = post;
    s.plan_event();                                // a promote: a host node graph of the old plan must not replay
    CHECK(!(key_of(s, 4) == armed_a));
    s.armed = false;
    CHECK(key_of(s, 4) == pre);                    // not armed: the parent key, as before (unset = parent)
    // destroy: the buffers go, the flags are clean, prepare() can make them again
    s.armed = true; s.failed = true; const uint32_t e0 = s.epoch;
    s.destroy();
    CHECK(!s.ready && !s.armed && !s.failed && s.d_y == nullptr && s.d_p == nullptr && s.d_ctl == nullptr && s.side == nullptr && s.epoch != e0);
    CHECK(s.init() == cudaSuccess && s.ready);     // a second init after destroy makes new resources
    CHECK(s.map_rows(hy, hp) == cudaSuccess && s.d_y != nullptr);
    s.destroy();
    s.destroy();                                   // a double destroy is safe
}

int main() {
    test_env(); test_rules(); test_graph(); test_epoch_destroy();
    std::printf(g_fail == 0 ? "PASS\n" : "FAILED %d\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
