// qwen4_route_dev_test.cpp - NL-2 DEV-ROUTE host test (desk/qwen4/plan/lev/LEV-UNITS.md unit 3, Q2-MAP.md NL-2). ASD-STE100.
// Built and run by engine/tests/one/e2/routedev.sh (g++ only: no CUDA, no box, no card).
#include "qwen4/qwen4_family_exp.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

using namespace qwen4;

// Fake strata::core VMM driver (same form as tests/one/e4/Q-EXP.sh) so the real VmmPool runs in Case D.
namespace strata::core {
static uint64_t g_gran = 4096;
static unsigned long long g_next = 0;
bool vmm_available() { return true; }
uint64_t vmm_granularity() { return g_gran; }
VmmChunk vmm_chunk_new() { return ++g_next; }
void vmm_chunk_free(VmmChunk) {}
bool VmmRange::reserve(uint64_t bytes) { h_.assign((size_t) ((bytes + g_gran - 1) / g_gran), 0); base_ = 0x100000; return true; }
void VmmRange::release() { h_.clear(); base_ = 0; }
int64_t VmmRange::mapped_count() const { int64_t n = 0; for (auto h : h_) n += h != 0; return n; }
VmmChunk VmmRange::unmap(int64_t i) { if (!mapped(i)) return 0; const VmmChunk h = h_[(size_t) i]; h_[(size_t) i] = 0; return h; }
bool VmmRange::map_one(int64_t i, VmmChunk h) { h_[(size_t) i] = h; return true; }
bool VmmRange::set_access(int64_t, int64_t) { return true; }
bool VmmRange::commit_run(int64_t, int64_t) { return true; }
}  // namespace strata::core

namespace {

int g_bad = 0;
const char* g_case = "?";
#define CHK(c, msg)                                                                   \
    do {                                                                              \
        if (!(c)) {                                                                   \
            std::printf("FAIL routedev %s: %s (line %d)\n", g_case, (msg), __LINE__); \
            ++g_bad;                                                                  \
        }                                                                             \
    } while (0)

struct Lay {
    std::vector<uint8_t> g, u, d;
    ExpertW w;
};

void make_layer(Lay& L, int il, int E, int64_t gb, int64_t ub, int64_t db) {
    L.g.assign((size_t) (E * gb), 0);
    L.u.assign((size_t) (E * ub), 0);
    L.d.assign((size_t) (E * db), 0);
    for (int e = 0; e < E; ++e) {
        std::fill(L.g.begin() + e * gb, L.g.begin() + (e + 1) * gb, (uint8_t) (16 * il + 1 + e));
        std::fill(L.u.begin() + e * ub, L.u.begin() + (e + 1) * ub, (uint8_t) (16 * il + 5 + e));
        std::fill(L.d.begin() + e * db, L.d.begin() + (e + 1) * db, (uint8_t) (16 * il + 9 + e));
    }
    L.w.gate = L.g.data();
    L.w.up = L.u.data();
    L.w.down = L.d.data();
    L.w.gate_b = gb;
    L.w.up_b = ub;
    L.w.down_b = db;
    L.w.gu_type = 18;
    L.w.d_type = 22;
    L.w.n_routed = E;
}

void cpu_eval_expert(const float* x_tok, int hidden, int il, int expert, float* out_row) {
    for (int j = 0; j < hidden; ++j) {
        out_row[j] = x_tok[j] * (float) (1 + expert) + (float) (il * 10 + j);
    }
}

struct RecordingMoeBackend : MoeBackend {
    std::vector<int32_t> routes;
    std::vector<std::string> log;
    int fetch_calls = 0;
    int host_waits = 0;   // qwen4_trunk_ops.cu:488 (fetch_routes sync) + :546 (run_dev table upload sync)
    int dev_calls = 0;
    int dev_res_calls = 0;
    int lane_calls = 0;
    int hidden = 0;
    int n_used = 0;
    int max_res_entries = 128;
    bool reverse_group_order = false;
    uint64_t last_base = 0;
    int64_t last_stride = 0;

    void clear_counts() {
        log.clear();
        fetch_calls = 0;
        host_waits = 0;
        dev_calls = 0;
        dev_res_calls = 0;
        lane_calls = 0;
        last_base = 0;
        last_stride = 0;
    }

    int dev_route_max_entries() const override { return max_res_entries; }

    bool fetch_routes(const int32_t* ids_dev, int n, std::vector<int32_t>* out, std::string*) override {
        (void) ids_dev;
        ++fetch_calls;
        ++host_waits;
        log.push_back("fetch_routes:" + std::to_string(n));
        out->assign(routes.begin(), routes.begin() + n);
        return true;
    }
    bool alloc_dev(int64_t, uint64_t*, std::string*) override { return false; }
    bool put_dev(uint64_t, const void*, int64_t, std::string*) override { return true; }
    bool alloc_stage(int slots, int64_t slot_bytes, uint64_t* base, std::string*) override {
        log.push_back("alloc_stage:" + std::to_string(slots) + "x" + std::to_string(slot_bytes));
        *base = 9000000;
        return true;
    }
    bool stage_put(uint64_t dst, const void*, int64_t n, std::string*) override {
        log.push_back("stage_put:" + std::to_string(dst) + "+" + std::to_string(n));
        return true;
    }
    bool run_dev(int il, const std::vector<DevGroup>& groups, const float* x, int n_tok, float* parts, std::string*) override {
        (void) n_tok;
        ++dev_calls;
        ++host_waits;
        std::string gdesc = "run_dev:" + std::to_string(il);
        for (const DevGroup& g : groups) {
            gdesc += " g(" + std::to_string(g.expert) + ":";
            for (size_t i = 0; i < g.entries.size(); ++i) {
                const int e = g.entries[i];
                const int tok = e / n_used;
                cpu_eval_expert(x + (size_t) tok * (size_t) hidden, hidden, il, g.expert, parts + (size_t) e * (size_t) hidden);
                gdesc += (i ? "," : "") + std::to_string(e);
            }
            gdesc += ")";
        }
        log.push_back(gdesc);
        return true;
    }
    bool run_dev_resident(int il, const float* x, int n_tok, const int32_t* ids_dev, uint64_t base, int64_t stride, float* parts, std::string*) override {
        ++dev_res_calls;
        last_base = base;
        last_stride = stride;
        const int n = n_tok * n_used;
        // Simulate moe_group_resident (s2_expert_grouped.cu:1201-1241): first-appearance order (distinct from ascending host order).
        std::vector<int> order;
        std::map<int, std::vector<int>> grp;
        for (int i = 0; i < n; ++i) {
            const int ex = ids_dev[i];
            if (grp.find(ex) == grp.end()) order.push_back(ex);
            grp[ex].push_back(i);
        }
        if (reverse_group_order) std::reverse(order.begin(), order.end());
        std::string gdesc = "run_dev_resident:" + std::to_string(il) + "@" + std::to_string(base) + "+" + std::to_string(stride);
        for (int ex : order) {
            const uint64_t addr = base + (uint64_t) ex * (uint64_t) stride;
            (void) addr;
            gdesc += " g(" + std::to_string(ex) + ":";
            const std::vector<int>& ents = grp[ex];
            for (size_t i = 0; i < ents.size(); ++i) {
                const int e = ents[i];
                const int tok = e / n_used;
                cpu_eval_expert(x + (size_t) tok * (size_t) hidden, hidden, il, ex, parts + (size_t) e * (size_t) hidden);
                gdesc += (i ? "," : "") + std::to_string(e);
            }
            gdesc += ")";
        }
        log.push_back(gdesc);
        return true;
    }
    bool run_lane(const LaneBatch& b, const float* x, int n_tok, float* parts, std::string*) override {
        (void) n_tok;
        ++lane_calls;
        std::string ldesc = "run_lane:" + std::to_string(b.job.layer);
        for (size_t gi = 0; gi < b.groups.size(); ++gi) {
            const int ex = b.groups[gi].expert;
            ldesc += " l(" + std::to_string(ex) + ":";
            for (size_t i = 0; i < b.entries[gi].size(); ++i) {
                const int e = b.entries[gi][i];
                const int tok = e / n_used;
                cpu_eval_expert(x + (size_t) tok * (size_t) hidden, hidden, b.job.layer, ex, parts + (size_t) e * (size_t) hidden);
                ldesc += (i ? "," : "") + std::to_string(e);
            }
            ldesc += ")";
        }
        log.push_back(ldesc);
        return true;
    }
};

void case_core_unit() {
    g_case = "CORE";
    using namespace strata::one::route_dev;
    unsetenv(kEnv);
    CHK(mode() == 0 && !on(), "unset gives mode 0, on false");
    setenv(kEnv, "", 1);
    CHK(mode() == 0 && !on(), "empty gives mode 0, on false");
    setenv(kEnv, "0", 1);
    CHK(mode() == 0 && !on(), "0 gives mode 0, on false");
    setenv(kEnv, "1", 1);
    CHK(mode() == 1 && on(), "1 gives mode 1, on true");

    // Bad env exits 2 with [one-fault]
    const pid_t pid = fork();
    if (pid == 0) {
        setenv(kEnv, "2", 1);
        if (freopen("/dev/null", "w", stderr) == nullptr) _exit(3);
        (void) mode();
        _exit(0);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    CHK(WIFEXITED(st) && WEXITSTATUS(st) == 2, "invalid STRATA_ONE_ROUTE_DEV=2 exits 2");

    // Pure layout checks
    Layout lay;
    const uint64_t ok4[4] = {1000, 5096, 9192, 13288};
    CHK(check(ok4, 4, 8, 128, &lay) && lay.base == 1000 && lay.stride == 4096, "4 uniform experts give base and stride");
    CHK(can_use(ok4, 4, 8, 128, &lay), "can_use true when switch is 1");
    setenv(kEnv, "0", 1);
    CHK(!can_use(ok4, 4, 8, 128, &lay), "can_use false when switch is 0");
    setenv(kEnv, "1", 1);

    const uint64_t one1[1] = {7777};
    CHK(check(one1, 1, 1, 128, &lay) && lay.base == 7777 && lay.stride == 0, "1 expert gives base and stride 0");
    const uint64_t cold[4] = {1000, 5096, 0, 13288};
    CHK(!check(cold, 4, 8, 128, &lay), "tier-1/cold expert (addr 0) refused");
    const uint64_t desc[4] = {13288, 9192, 5096, 1000};
    CHK(!check(desc, 4, 8, 128, &lay), "descending addresses refused");
    const uint64_t bad_stride[4] = {1000, 5096, 9192, 14000};
    CHK(!check(bad_stride, 4, 8, 128, &lay), "non-uniform stride refused");
    CHK(!check(ok4, 4, 129, 128, &lay), "entries above cap refused");
    CHK(!check(nullptr, 4, 8, 128, &lay), "null addrs refused");
    CHK(!check(ok4, 0, 8, 128, &lay), "0 experts refused");
    CHK(!check(ok4, 4, 0, 128, &lay), "0 entries refused");
}

void case_dev_route(const std::string& log_off_out) {
    g_case = "DEV";
    std::vector<Lay> lay(2);
    const int64_t kG = 256LL * 8, kU = 256LL * 8, kD = 256LL * 8;
    const int64_t kStride = 8192;
    for (int il = 0; il < 2; ++il) make_layer(lay[(size_t) il], il, 4, kG, kU, kD);
    std::vector<const ExpertW*> ptr = {&lay[0].w, &lay[1].w};

    ExpCfg cfg;
    cfg.n_layers = 2;
    cfg.n_routed = 4;
    cfg.n_used = 2;
    cfg.hidden = 16;
    cfg.ff = 16;
    cfg.rb_gu = 64;
    cfg.rb_dn = 32;
    cfg.fmt_of_type = [](int t) { return 1000 + t; };
    cfg.rates_ok = exp_rates("1,1000000,0.01,0.05,2000,0.001,0", "0.05", 2, &cfg.rates);

    RecordingMoeBackend be;
    be.hidden = (int) cfg.hidden;
    be.n_used = cfg.n_used;

    ExpertSet set;
    std::string why;
    unsetenv("STRATA_ONE_ROUTE_DEV");
    CHK(set.init(cfg, ptr, 0, nullptr, &be, &why), ("init failed: " + why).c_str());

    const uint64_t base0 = 1000000;
    std::vector<int> keys;
    std::vector<uint64_t> offs;
    for (int il = 0; il < 2; ++il) {
        for (int e = 0; e < 4; ++e) {
            keys.push_back(il * 4 + e);
            offs.push_back((uint64_t) (il * 4 + e) * (uint64_t) kStride);
        }
    }
    set.restore((void*) (uintptr_t) base0, keys.data(), offs.data(), (int) keys.size());

    ExpertRunner runner_unset(cfg, set, ptr, be);
    CHK(runner_unset.init(&why), ("runner.init failed: " + why).c_str());
    const std::vector<int32_t> ids = {2, 0, 2, 3};   // non-ascending first-appearance order: 2, 0, 3
    be.routes = ids;
    const std::vector<float> x = {
        1.0f, 2.0f, -1.0f, 0.5f, 3.0f, -2.0f, 0.25f, 4.0f, 1.5f, -0.5f, 2.5f, 0.0f, -3.0f, 1.25f, 0.75f, 2.0f,
        -1.0f, 0.5f, 2.0f, 1.0f, -0.5f, 3.5f, 1.25f, -2.5f, 0.0f, 4.0f, -1.5f, 2.25f, 1.0f, -3.0f, 0.5f, 1.75f,
    };
    const std::vector<float> wt(4, 0.5f);
    std::vector<float> parts_host(4 * 16, -99.0f), parts_dev(4 * 16, -99.0f), parts_rev(4 * 16, -99.0f);
    std::vector<float> parts_cpu(4 * 16, 0.0f);
    for (int e = 0; e < 4; ++e) {
        cpu_eval_expert(x.data() + (e / 2) * 16, 16, 0, ids[(size_t) e], parts_cpu.data() + e * 16);
    }

    // 1. Switch unset: runs host path (fetch_routes 1, host_waits 2), writes log for byte-equal comparison
    be.clear_counts();
    CHK(runner_unset.run(0, 2, x.data(), ids.data(), wt.data(), parts_host.data(), &why), ("off run: " + why).c_str());
    CHK(be.fetch_calls == 1 && be.dev_calls == 1 && be.dev_res_calls == 0 && be.host_waits == 2, "unset runs host route");
    CHK(parts_host == parts_cpu, "host route matches CPU reference");
    if (!log_off_out.empty()) {
        std::ofstream lf(log_off_out);
        for (const auto& s : be.log) lf << s << "\n";
    }

    // 2. Switch = 0: identical log to unset
    setenv("STRATA_ONE_ROUTE_DEV", "0", 1);
    const std::vector<std::string> log_unset = be.log;
    ExpertRunner runner_zero(cfg, set, ptr, be);
    CHK(runner_zero.init(&why), ("zero runner.init failed: " + why).c_str());
    be.clear_counts();
    std::vector<float> parts_zero(4 * 16, -99.0f);
    CHK(runner_zero.run(0, 2, x.data(), ids.data(), wt.data(), parts_zero.data(), &why), ("zero run: " + why).c_str());
    CHK(be.log == log_unset && parts_zero == parts_host, "STRATA_ONE_ROUTE_DEV=0 matches unset byte-for-byte");

    // 3. Switch = 1, tier 0 uniform: fetch_routes == 0, host_waits == 0, parts == host == CPU
    setenv("STRATA_ONE_ROUTE_DEV", "1", 1);
    // An open runner keeps its first switch reading (core/one_mover.hpp). Only a new runner sees 1.
    be.clear_counts();
    CHK(runner_zero.run(0, 2, x.data(), ids.data(), wt.data(), parts_zero.data(), &why) &&
        be.fetch_calls == 1 && be.host_waits == 2 && be.dev_calls == 1 && be.dev_res_calls == 0,
        "runner first used at 0 keeps the host route after switching to 1");

    ExpertRunner runner(cfg, set, ptr, be);
    CHK(runner.init(&why), ("device runner.init failed: " + why).c_str());
    be.clear_counts();
    CHK(runner.run(0, 2, x.data(), ids.data(), wt.data(), parts_dev.data(), &why), ("dev run layer 0: " + why).c_str());
    CHK(be.fetch_calls == 0 && be.host_waits == 0 && be.dev_res_calls == 1 && be.dev_calls == 0, "tier-0 uniform layer 0 uses device route with 0 waits");
    CHK(be.last_base == base0 && be.last_stride == kStride, "layer 0 passes exact base and stride");
    CHK(parts_dev == parts_host && parts_dev == parts_cpu, "device route parts equal host route and CPU reference");

    // Also layer 1
    be.clear_counts();
    std::vector<float> parts_l1_dev(4 * 16, 0.0f), parts_l1_cpu(4 * 16, 0.0f);
    for (int e = 0; e < 4; ++e) cpu_eval_expert(x.data() + (e / 2) * 16, 16, 1, ids[(size_t) e], parts_l1_cpu.data() + e * 16);
    CHK(runner.run(1, 2, x.data(), ids.data(), wt.data(), parts_l1_dev.data(), &why), ("dev run layer 1: " + why).c_str());
    CHK(be.fetch_calls == 0 && be.host_waits == 0 && be.last_base == base0 + 4 * (uint64_t) kStride && be.last_stride == kStride, "layer 1 passes exact base and stride");
    CHK(parts_l1_dev == parts_l1_cpu, "layer 1 parts match CPU reference");

    // 4. Different group order (reversed first-appearance order): parts rows do NOT depend on group order
    be.clear_counts();
    be.reverse_group_order = true;
    CHK(runner.run(0, 2, x.data(), ids.data(), wt.data(), parts_rev.data(), &why), ("rev group run: " + why).c_str());
    be.reverse_group_order = false;
    CHK(parts_rev == parts_dev && parts_rev == parts_host, "parts rows do not depend on group order");

    // 5. Layer with one tier-1 / cold expert (expert 3 evicted -> addr 0): falls back to host route (fetch_routes == 1) and obeys max_stage
    const int ev[1] = {3};
    set.publish((void*) (uintptr_t) base0, ev, 1, nullptr, nullptr, 0);
    CHK(set.addr(3) == 0, "expert 3 evicted");
    be.clear_counts();
    std::vector<float> parts_cold(4 * 16, -99.0f);
    CHK(runner.run(0, 2, x.data(), ids.data(), wt.data(), parts_cold.data(), &why), ("cold run: " + why).c_str());
    CHK(be.fetch_calls == 1 && be.dev_res_calls == 0 && be.dev_calls == 1, "layer with one cold expert falls back to host route (count 1)");
    CHK(parts_cold == parts_cpu, "cold fallback parts match CPU reference");
}

void case_pool_and_picks(const std::string& tmp) {
    g_case = "POOL";
    using namespace strata::one;
    setenv("STRATA_ONE_ROUTE_DEV", "1", 1);

    std::vector<Lay> lay(2);
    make_layer(lay[0], 0, 4, 1500, 1500, 1200);
    make_layer(lay[1], 1, 4, 1500, 1500, 1200);
    std::vector<const ExpertW*> ptr = {&lay[0].w, &lay[1].w};

    RecordingMoeBackend be;
    be.hidden = 16;
    be.n_used = 2;

    ExpCfg cfg;
    cfg.n_layers = 2;
    cfg.n_routed = 4;
    cfg.n_used = 2;
    cfg.hidden = 16;
    cfg.ff = 16;
    cfg.rb_gu = 64;
    cfg.rb_dn = 32;
    cfg.fmt_of_type = [](int t) { return 1000 + t; };
    cfg.rates_ok = exp_rates("1,3000,0.01,0.05,10000,0.001,0", "0.05", 0, &cfg.rates);

    // 1. Uniform picks with VmmPool holding 100% of experts: exp_rows puts ties in ascending order, so VmmPool + first_fill gives base + e * stride
    ExpertSet set;
    std::string why;
    CHK(set.init(cfg, ptr, 0, nullptr, &be, &why), ("pool init: " + why).c_str());
    strata_family fam;
    std::memset(&fam, 0, sizeof(fam));
    exp_install(&fam, &set);
    mover::Mover mv;
    char bw[128] = "";
    CHK(mv.bind(&fam, bw, sizeof(bw)) == 0, bw);
    VmmPool pool;
    const uint64_t total = set.layout().total;
    CHK(mover::init_pool(pool, mv, mover::Dims{2, 4, 2}, total, total, 0), "init_pool full");
    fam.expert_base = (void*) pool.base();
    int bad_key = -1;
    CHK(mover::first_fill(pool, mv, &bad_key) == 8, "all 8 experts loaded on card");
    for (int il = 0; il < 2; ++il) {
        const uint64_t b = set.addr(il * 4);
        const uint64_t s = set.addr(il * 4 + 1) - b;
        CHK(b != 0 && s == 8192, ("layer " + std::to_string(il) + " contiguous ascending stride").c_str());
        for (int e = 0; e < 4; ++e) {
            CHK(set.addr(il * 4 + e) == b + (uint64_t) e * s, "expert addr matches base + e * stride");
        }
    }
    ExpertRunner runner(cfg, set, ptr, be);
    CHK(runner.init(&why), ("runner.init failed: " + why).c_str());
    const std::vector<int32_t> ids = {3, 1, 0, 2};
    be.routes = ids;
    std::vector<float> x(2 * 16, 1.0f), wt(4, 0.5f), parts(4 * 16, 0.0f);
    be.clear_counts();
    CHK(runner.run(0, 2, x.data(), ids.data(), wt.data(), parts.data(), &why), ("pool run 0: " + why).c_str());
    CHK(runner.run(1, 2, x.data(), ids.data(), wt.data(), parts.data(), &why), ("pool run 1: " + why).c_str());
    CHK(be.fetch_calls == 0 && be.dev_res_calls == 2, "real VmmPool full tier-0 uses device route for both layers");

    // 2. Non-uniform picks file interleaves layers -> no single stride -> falls back to host route cleanly
    const std::string pfile = tmp + "/picks_interleave.bin";
    {
        std::ofstream po(pfile, std::ios::binary);
        const uint32_t rows[8] = {10, 1, 100, 1, 50, 2, 1, 200};
        po.write((const char*) rows, sizeof(rows));
    }
    ExpertSet set2;
    CHK(set2.init(cfg, ptr, 0, pfile.c_str(), &be, &why), ("picks init: " + why).c_str());
    exp_install(&fam, &set2);
    CHK(mv.bind(&fam, bw, sizeof(bw)) == 0, bw);
    VmmPool pool2;
    CHK(mover::init_pool(pool2, mv, mover::Dims{2, 4, 2}, total, total, 0), "init_pool picks");
    fam.expert_base = (void*) pool2.base();
    CHK(mover::first_fill(pool2, mv, &bad_key) == 8, "all 8 experts loaded with picks");
    ExpertRunner runner2(cfg, set2, ptr, be);
    be.clear_counts();
    CHK(runner2.run(0, 2, x.data(), ids.data(), wt.data(), parts.data(), &why), ("interleaved run: " + why).c_str());
    CHK(be.fetch_calls == 1 && be.dev_res_calls == 0, "interleaved picks fall back to host route safely");
    exp_install(&fam, nullptr);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string tmp = argc > 1 ? argv[1] : ".";
    const std::string log_off_out = argc > 2 ? argv[2] : "";
    case_core_unit();
    case_dev_route(log_off_out);
    case_pool_and_picks(tmp);
    if (g_bad != 0) {
        std::printf("FAIL routedev (%d checks failed)\n", g_bad);
        return 1;
    }
    std::printf("PASS routedev\n");
    return 0;
}
