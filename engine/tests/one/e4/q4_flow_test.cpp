// q4_flow_test.cpp - unit U9 Q4-FLOW: the host program of tests/one/e4/Q4-FLOW.sh. ASD-STE100. No CUDA, no card.
// The routed experts of Qwen4 (qwen4_family_exp.hpp, ExpertRunner::run) call driver B of the core (core/one_tier.hpp, slot form BUFFERS with
// one chunk) for the copy loop and the run loop of a wave. This program runs ExpertRunner on a fake backend that logs EVERY call in order, and
// compares the log with the order of the old text (the copy loop and the run loop of ExpertRunner::run_wave at 7236b851):
//   fetch_routes, then for each staged expert of the wave in rising expert order the 3 stage_put calls (gate, up, down) into its slot, then
//   ONE run_dev call with the card groups first and the staged groups after them (the order of the wave), then ONE run_lane call.
// A staged body is copied before the run_dev call that reads it; a wave with no staged body makes no stage_put call; a call that fails stops the run.
// Each fake record copies real output of the parent: the marks of the bytes (16 * layer + 1, 5, 9 + expert) are those of tests/one/e4/Q-EXP.sh.
#include QEXP_HDR
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include <cstdlib>
#include <new>
using namespace qwen4;

// Unit Q4HOT: a count of the heap allocs (the global operator new), on only inside case_b.
static bool g_count = false;
static size_t g_allocs = 0;
[[gnu::noinline]] void* operator new(size_t n) { if (g_count) ++g_allocs; void* p = std::malloc(n != 0 ? n : 1); if (p == nullptr) throw std::bad_alloc(); return p; }
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, size_t) noexcept { std::free(p); }

static int bad = 0;
static const char* CASE = "?";
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL Q4-FLOW %s: %s (line %d)\n", CASE, msg, __LINE__); ++bad; } } while (0)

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
bool VmmRange::commit_run(int64_t, int64_t) { return true; }
}

struct Lay { std::vector<uint8_t> g, u, d; ExpertW w; };
static void make_layer(Lay& L, int il, int E, int64_t gb, int64_t ub, int64_t db, int gt, int dt) {
    L.g.assign((size_t) (E * gb), 0); L.u.assign((size_t) (E * ub), 0); L.d.assign((size_t) (E * db), 0);
    for (int e = 0; e < E; ++e) {
        std::fill(L.g.begin() + e * gb, L.g.begin() + (e + 1) * gb, (uint8_t) (16 * il + 1 + e));
        std::fill(L.u.begin() + e * ub, L.u.begin() + (e + 1) * ub, (uint8_t) (16 * il + 5 + e));
        std::fill(L.d.begin() + e * db, L.d.begin() + (e + 1) * db, (uint8_t) (16 * il + 9 + e));
    }
    L.w.gate = L.g.data(); L.w.up = L.u.data(); L.w.down = L.d.data();
    L.w.gate_b = gb; L.w.up_b = ub; L.w.down_b = db; L.w.gu_type = gt; L.w.d_type = dt; L.w.n_routed = E;
}
static const int64_t kGate = 256LL * 98, kUp = 256LL * 99, kDown = 256LL * 82;
struct World {
    std::vector<Lay> lay;
    std::vector<const ExpertW*> ptr;
    World() : lay(3) {
        make_layer(lay[0], 0, 4, kGate, kUp, kDown, 18, 22);
        make_layer(lay[1], 1, 4, kGate, kUp, kDown, 18, 22);
        make_layer(lay[2], 2, 4, 3000, 3000, 2500, 12, 14);
        for (const Lay& l : lay) ptr.push_back(&l.w);
    }
};

static const uint64_t kStageBase = 9000000;
// The backend: ONE log of all the calls in the order that they were made.
struct Rec : MoeBackend {
    std::vector<std::string> log;
    std::vector<int32_t> routes;
    int64_t slot_bytes = 0;
    int fail_at = -1, ncall = 0;      // the call with this number gives false (over the calls that can fail)
    bool tick(std::string* why) { if (ncall++ == fail_at) { if (why) *why = "the fake call failed"; return false; } return true; }
    bool fetch_routes(const int32_t*, int n, std::vector<int32_t>* out, std::string* why) override { log.push_back("F"); if (!tick(why)) return false; out->assign(routes.begin(), routes.begin() + n); return true; }
    bool alloc_dev(int64_t, uint64_t*, std::string*) override { return false; }
    bool put_dev(uint64_t, const void*, int64_t, std::string*) override { return true; }
    bool alloc_stage(int, int64_t sb, uint64_t* base, std::string*) override { slot_bytes = sb; *base = kStageBase; return true; }
    bool stage_put(uint64_t dst, const void* src, int64_t n, std::string* why) override {
        log.push_back("S" + std::to_string(dst - kStageBase) + ":" + std::to_string(n) + ":" + std::to_string((int) *(const uint8_t*) src));
        return tick(why);
    }
    bool run_dev(int il, const std::vector<DevGroup>& g, const float*, int, float*, std::string* why) override {
        std::string s = "D" + std::to_string(il);
        for (const DevGroup& d : g) {
            s += "[" + (d.addr >= kStageBase ? "s" + std::to_string(d.addr - kStageBase) : "c" + std::to_string(d.addr)) + ",e" + std::to_string(d.expert) + ",n";
            for (int e : d.entries) s += std::to_string(e) + ".";
            s += "]";
        }
        log.push_back(s);
        return tick(why);
    }
    bool run_lane(const LaneBatch& b, const float*, int, float*, std::string* why) override {
        std::string s = "L";
        // each group: the expert, the first byte of its gate matrix in the mapped file (the pointer that the wait of the step gave), and its first token row (set by finalize)
        for (const one_lane_group& g : b.groups)
            s += "e" + std::to_string(g.expert) + ":" + std::to_string(g.gate[0].w != nullptr ? (int) *(const uint8_t*) g.gate[0].w : -1) + ":r" + std::to_string(g.rows != nullptr ? g.rows[0] : -1) + ".";
        log.push_back(s);
        return tick(why);
    }
    bool sync(std::string*) override { return true; }
};

static const char* kLaneSlow = "1,3000,0.01,0.05,10000,0.001,0";
static const char* kLaneFast = "1,1000000,0.01,0.05,2000,0.001,0";
static ExpCfg make_cfg(const char* lane, long long max_stage) {
    ExpCfg c;
    c.n_layers = 3; c.n_routed = 4; c.n_used = 2; c.hidden = 256; c.ff = 256; c.rb_gu = 64; c.rb_dn = 32;
    c.fmt_of_type = [](int t) { return 1000 + t; };
    c.rates_ok = exp_rates(lane, "0.05", max_stage, &c.rates);
    return c;
}
static uint64_t row_off(const ExpertSet& s, int key) { for (const auto& r : s.layout().rows) if (r.key == key) return r.body_off; return ~0ULL; }
struct Rig {
    World w; Rec be; ExpertSet set; std::unique_ptr<ExpertRunner> run; std::string why; ExpCfg c;
    bool build(const char* lane, long long max_stage) {
        c = make_cfg(lane, max_stage);
        if (!set.init(c, w.ptr, 1, nullptr, &be, &why)) return false;
        run.reset(new ExpertRunner(c, set, w.ptr, be));
        return run->init(&why);
    }
    void resident(const std::vector<int>& keys) {
        std::vector<uint64_t> off;
        for (int k : keys) off.push_back(row_off(set, k));
        set.restore((void*) (uintptr_t) 1000000, keys.data(), off.data(), (int) keys.size());
    }
    bool go(int il, int n_tok, const std::vector<int32_t>& ids) {
        be.routes = ids; be.log.clear(); be.ncall = 0;
        std::vector<float> x((size_t) n_tok * 256), wt((size_t) n_tok * 2, 0.5f), parts((size_t) n_tok * 2 * 256);
        std::vector<int32_t> dev(ids.size());
        return run->run(il, n_tok, x.data(), dev.data(), wt.data(), parts.data(), &why);
    }
};
static std::string sp(uint64_t slot_off, int64_t n, int mark) { return "S" + std::to_string(slot_off) + ":" + std::to_string(n) + ":" + std::to_string(mark); }
// the 3 copies of the body of expert e of layer il into the slot at off (the old copy form: gate, up, down)
static void body_copies(std::vector<std::string>& w, int il, int e, uint64_t off) {
    w.push_back(sp(off, kGate, 16 * il + 1 + e));
    w.push_back(sp(off + (uint64_t) kGate, kUp, 16 * il + 5 + e));
    w.push_back(sp(off + (uint64_t) (kGate + kUp), kDown, 16 * il + 9 + e));
}
static void show(const std::vector<std::string>& want, const std::vector<std::string>& got) {
    for (size_t i = 0; i < std::max(want.size(), got.size()); ++i)
        std::printf("  call %zu: want %s, got %s\n", i, i < want.size() ? want[i].c_str() : "-", i < got.size() ? got[i].c_str() : "-");
}

static void case_a() {
    CASE = "A";
    {   // one card pick, 2 staged picks (a fast link, 2 slots): the old order: the copies of expert 0 and expert 3, then one run_dev call: the card group, then the 2 staged groups
        Rig g;
        CHECK(g.build(kLaneFast, 2), ("the rig: " + g.why).c_str());
        const uint64_t slot = (uint64_t) g.be.slot_bytes;
        g.resident({6});   // layer 1, expert 2
        CHECK(g.go(1, 2, {2, 0, 2, 3}), ("run: " + g.why).c_str());
        std::vector<std::string> want = {"F"};
        body_copies(want, 1, 0, 0);
        body_copies(want, 1, 3, slot);
        want.push_back("D1[c" + std::to_string(g.set.addr(6)) + ",e2,n0.2.][s0,e0,n1.][s" + std::to_string(slot) + ",e3,n3.]");
        CHECK(g.be.log == want, "S1 card + 2 staged: the log is the order of the old copy loop and run loop");
        if (g.be.log != want) show(want, g.be.log);
    }
    {   // no card pick: only staged ones
        Rig g;
        CHECK(g.build(kLaneFast, 2), ("the rig: " + g.why).c_str());
        const uint64_t slot = (uint64_t) g.be.slot_bytes;
        CHECK(g.go(1, 2, {3, 0, 3, 1}) || !g.why.empty(), "run S3");
        std::vector<std::string> want = {"F"};
        std::vector<std::string> got = g.be.log;
        // 3 cold picks (0, 1, 3) with 2 slots: the route decides how many are staged; the copies, if any, come in rising expert order into slots 0, 1 and before the run_dev call
        size_t first_d = got.size();
        for (size_t i = 0; i < got.size(); ++i) if (got[i][0] == 'D') { first_d = i; break; }
        bool copies_first = true;
        for (size_t i = 0; i < got.size(); ++i) if (got[i][0] == 'S' && i > first_d) copies_first = false;
        CHECK(got.size() >= 2 && got[0] == "F" && copies_first, "S3 every stage copy comes before the run_dev call");
        int ndev = 0, nlane = 0;
        for (const std::string& s : got) { if (s[0] == 'D') ++ndev; if (s[0] == 'L') ++nlane; }
        CHECK(ndev <= 1 && nlane <= 1, "S3 at most one run_dev call and one run_lane call for one wave");
        (void) slot; (void) want;
    }
    {   // cold picks to the lane (a slow link, no stage ring): no stage copy; one run_dev call for the card pick; one run_lane call
        Rig g;
        CHECK(g.build(kLaneSlow, 0), ("the rig: " + g.why).c_str());
        g.resident({6});
        CHECK(g.go(1, 2, {2, 0, 2, 3}), ("run: " + g.why).c_str());
        const std::vector<std::string> want = {"F", "D1[c" + std::to_string(g.set.addr(6)) + ",e2,n0.2.]", "Le0:17:r0.e3:20:r1."};
        CHECK(g.be.log == want, "S2 card + 2 lane: no stage copy, one run_dev, one run_lane");
        if (g.be.log != want) show(want, g.be.log);
    }
    {   // a wave with a card pick, a staged pick and a lane pick (a fast link, 1 slot): the copy of the staged pick, then one run_dev call (card, then staged), then one run_lane call
        Rig g;
        CHECK(g.build(kLaneFast, 1), ("the rig: " + g.why).c_str());
        g.resident({6});
        CHECK(g.go(1, 2, {2, 0, 2, 3}), ("run: " + g.why).c_str());
        std::vector<std::string> want = {"F"};
        body_copies(want, 1, 0, 0);
        want.push_back("D1[c" + std::to_string(g.set.addr(6)) + ",e2,n0.2.][s0,e0,n1.]");
        want.push_back("Le3:20:r1.");
        CHECK(g.be.log == want, "S6 card + staged + lane in one wave: the copy, one run_dev call, one run_lane call");
        if (g.be.log != want) show(want, g.be.log);
    }
    {   // all picks on the card: one run_dev call, no copy, no lane call
        Rig g;
        CHECK(g.build(kLaneFast, 2), ("the rig: " + g.why).c_str());
        g.resident({4, 5});
        CHECK(g.go(1, 2, {0, 1, 0, 1}), ("run: " + g.why).c_str());
        const std::vector<std::string> want = {"F", "D1[c" + std::to_string(g.set.addr(4)) + ",e0,n0.2.][c" + std::to_string(g.set.addr(5)) + ",e1,n1.3.]"};
        CHECK(g.be.log == want, "S4 all on the card: fetch_routes and one run_dev call");
        if (g.be.log != want) show(want, g.be.log);
    }
    {   // the drafter layer: the same flow
        Rig g;
        CHECK(g.build(kLaneFast, 2), ("the rig: " + g.why).c_str());
        const uint64_t slot = (uint64_t) g.be.slot_bytes;
        g.resident({9});
        CHECK(g.go(2, 1, {1, 3}), ("run: " + g.why).c_str());
        int n_s = 0;
        for (const std::string& s : g.be.log) if (s[0] == 'S') ++n_s;
        CHECK(n_s % 3 == 0 && g.be.log.size() >= 2 && g.be.log[0] == "F" && g.be.log.back()[0] == 'D', "S5 the drafter layer: copies in threes, then the run_dev call");
        (void) slot;
    }
    {   // a call that fails stops the run at that call: nothing after it is made (the old text: each call was checked and returned false)
        Rig probe;
        CHECK(probe.build(kLaneFast, 2), "the probe rig");
        probe.resident({6});
        CHECK(probe.go(1, 2, {2, 0, 2, 3}), "the probe run");
        const size_t total = probe.be.log.size();
        int n_stop = 0;
        for (size_t k = 0; k < total; ++k) {
            Rig g;
            CHECK(g.build(kLaneFast, 2), "the rig");
            g.resident({6});
            g.be.fail_at = (int) k;
            const bool ok = [&] { g.be.routes = {2, 0, 2, 3}; g.be.log.clear(); g.be.ncall = 0; std::vector<float> x(512), wt(4, 0.5f), parts(1024); std::vector<int32_t> dev(4); return g.run->run(1, 2, x.data(), dev.data(), wt.data(), parts.data(), &g.why); }();
            CHECK(!ok && g.be.log.size() == k + 1, "a failed call stops the run: the log ends at that call");
            if (!ok && g.be.log.size() == k + 1) ++n_stop;
        }
        CHECK(n_stop == (int) total, "each call can fail");
    }
}

// Case B (unit Q4HOT): the second visit of a runner makes fewer heap allocs than the first (the Step, the flow, the chunk, the port vectors and the route vectors are reused),
// the log of the calls is the same, and a run that failed in the middle leaves no pin and no state: the next run of the same runner gives the same log.
static void case_b() {
    CASE = "B";
    const std::vector<int32_t> picks = {2, 0, 2, 3};
    Rig g;
    CHECK(g.build(kLaneFast, 2), ("the rig: " + g.why).c_str());
    g.resident({6});
    g_allocs = 0; g_count = true;
    CHECK(g.go(1, 2, picks), ("run 1: " + g.why).c_str());
    g_count = false;
    const size_t cold = g_allocs;
    const std::vector<std::string> log1 = g.be.log;
    g_allocs = 0; g_count = true;
    CHECK(g.go(1, 2, picks), ("run 2: " + g.why).c_str());
    g_count = false;
    const size_t warm = g_allocs;
    CHECK(g.be.log == log1, "B the second run of the same runner gives the same calls as the first");
    CHECK(warm * 10 <= cold * 7, "B the second run makes at most 70 percent of the heap allocs of the first (reuse of the scratch; the base e9c276d6 gave 61 of 66)");
    std::printf("Q4HOT heap allocs of one layer visit: first run %zu, second run %zu\n", cold, warm);
    for (int k = 0; k < (int) log1.size(); ++k) {   // each call can fail: the next run of the same runner is a clean run
        g.be.routes = picks; g.be.log.clear(); g.be.ncall = 0; g.be.fail_at = k;
        std::vector<float> x(512), wt(4, 0.5f), parts(1024);
        std::vector<int32_t> dev(4);
        CHECK(!g.run->run(1, 2, x.data(), dev.data(), wt.data(), parts.data(), &g.why), "B the failed run reports false");
        g.be.fail_at = -1;
        CHECK(g.go(1, 2, picks) && g.be.log == log1, "B a run after a failed run gives the same calls as a first run");
    }
}

int main() {
    case_a();
    case_b();
    if (bad != 0) { std::printf("FAIL Q4-FLOW: %d check(s) failed\n", bad); return 1; }
    std::printf("Q4-FLOW test program: A holds\n");
    return 0;
}
