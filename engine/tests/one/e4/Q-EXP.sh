#!/bin/bash
# Q-EXP.sh - E4 unit Q-EXP: host test of engine/src/qwen4/qwen4_family_exp.hpp (the expert rows, the 5 copy calls of the family port and the routed-expert runner of Qwen4). ASD-STE100.
# Ruling: desk/qwen4/plan/rulings/ESC-Q-EXP.md section 4 (the design is fixed there). Form of engine/tests/one/e4/Q-MEM.sh (g++ only: no card, no model, no box, no nvcc).
# Cases:
#   A (rows)    3 layers (2 trunk layers and the drafter layer) with 2 blob sizes and 2 code pairs: key, body_bytes, codes, offsets, total; Mover::bind takes the rows through exp_install;
#               a picks file of 3 rows (the drafter row is read) and of 2 rows (the drafter picks stay 1); each bad input is refused with the name of the field; a missing file: pair.picks_file.
#   B (calls)   the 5 copy calls through the port functions with expert_base = 1000000: h2d_reload = 3 put_dev calls and no table change; restore_publish; publish; sync; d2d_swap NULL; refusals.
#   C (run)     ExpertRunner::run: a resident pick, a cold pick to the lane (max_stage 0), a cold pick staged (max_stage 2, fast link), rates not valid (the lane, rule R9), the drafter layer, bad layer and bad id.
#   D (pool)    the real VmmPool on a fake driver: bind, init_pool, first_fill, reclaim_n, return_to_pool; after each step the table is the pool state.
#   E (source)  the header has no card word, no getenv, no literal number of 4 digits or more, no class *Pool, no one_route( call, none of the forbidden names of the ruling.
#   F (build)   tests/one/b3b4cuda/run_syntax.sh passes (the .cu with sync); tests/one/qwen4_trunk_hooks_test.cpp builds and passes as before.
#   M (mutations) 4 changes of a copy of the header; each must make a named case fail: the address taken as off (B and D); publish that does not clear (D); a direct one_route call (E);
#               reload that sets the table (B).
# It prints PASS Q-EXP and exits 0, or it prints the failed check and exits 1. Run from any folder in WSL or Linux.
# ONE_QEXP_SRC (default src/qwen4/qwen4_family_exp.hpp): the header under test; a path that does not exist gives the failing-first run.
# ONE_QEXP_NOF=1: skip case F (the mutation runs of the author use it; the default runs it).
set -e
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
SRC=${ONE_QEXP_SRC:-$S/src/qwen4/qwen4_family_exp.hpp}
O=${TMPDIR:-/tmp}/q_exp_test.$$
mkdir -p "$O"; trap 'rm -rf "$O"' EXIT
F="-std=c++17 -Wall -Wextra -Werror -pthread"
INC="-I $S/src/one -I $S/src -I $S/src/qwen4 -I $S/include"
fail() { echo "FAIL Q-EXP: $*"; exit 1; }

[ -f "$SRC" ] || fail "$SRC does not exist"

# ---- the unit test: cases A, B, C and D ----------------------------------------------------------------------------------------------------------------------
cat > "$O/exptest.cpp" <<'CPP'
#include QEXP_HDR
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/wait.h>
#include <unistd.h>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
using namespace qwen4;
static int bad = 0;
static const char* CASE = "?";
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL Q-EXP %s: %s (line %d)\n", CASE, msg, __LINE__); ++bad; } } while (0)
static bool has(const std::string& s, const char* t) { return s.find(t) != std::string::npos; }

// ---- the fake driver of the virtual memory calls: the real VmmPool runs on it (the form of tests/one/e2/MOVER.sh, the fake of strata::core). One chunk is 4096 bytes.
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
}

// ---- the layers: ExpertW with marked bytes. The marks are those of tests/one/qwen4_trunk_hooks_test.cpp (case 6): gate 16 * il + 1 + e, up 16 * il + 5 + e, down 16 * il + 9 + e.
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
// the sizes of the world of qwen4_trunk_hooks_test.cpp: gate 256 x 98, down 256 x 82 (types 18 and 22); the drafter layer here has its own small sizes.
// F6 (review E4-GROUP-r1): the up matrix of the fixture is 256 x 99, NOT the size of the gate (the real Qwen4 gate and up are equal, but then a wrong up offset in reload cannot be seen).
static const int64_t kGate = 256LL * 98, kUp = 256LL * 99, kDown = 256LL * 82, kBlob = kGate + kUp + kDown;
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

// ---- the fake backend: the form of FakeBack in tests/one/qwen4_trunk_hooks_test.cpp (case 6), with a sync count and the bytes of each copy
struct Put { uint64_t dst; std::vector<uint8_t> bytes; };
struct FakeBack : MoeBackend {
    std::vector<Put> puts, stage_puts;
    std::vector<int32_t> routes;
    std::vector<DevGroup> last_dev;
    int dev_il = -1, dev_calls = 0, lane_calls = 0, syncs = 0, alloc_dev_calls = 0, alloc_stage_calls = 0;
    int stage_slots = 0; int64_t stage_slot_bytes = 0;
    bool put_ok = true, sync_ok = true;
    std::vector<int> lane_experts, lane_rows;
    int lane_units = 0, lane_hid = 0, lane_fmt = 0, lane_fmt_dn = 0, lane_rb_gu = 0, lane_rb_dn = 0;
    size_t lane_row_stride_gate = 0, lane_row_stride_down = 0;
    std::vector<const uint8_t*> lane_gate_ptr;
    std::vector<uint8_t> stage;
    bool fetch_routes(const int32_t*, int n, std::vector<int32_t>* out, std::string*) override { out->assign(routes.begin(), routes.begin() + n); return true; }
    bool alloc_dev(int64_t, uint64_t*, std::string*) override { ++alloc_dev_calls; return false; }
    bool put_dev(uint64_t dst, const void* src, int64_t n, std::string* why) override {
        if (!put_ok) { if (why) *why = "the fake put failed"; return false; }
        puts.push_back(Put{dst, std::vector<uint8_t>((const uint8_t*) src, (const uint8_t*) src + n)});
        return true;
    }
    bool alloc_stage(int slots, int64_t slot_bytes, uint64_t* base, std::string*) override {
        ++alloc_stage_calls; stage_slots = slots; stage_slot_bytes = slot_bytes; stage.assign((size_t) (slots * slot_bytes), 0); *base = 9000000; return true;
    }
    bool stage_put(uint64_t dst, const void* src, int64_t n, std::string*) override {
        stage_puts.push_back(Put{dst, std::vector<uint8_t>((const uint8_t*) src, (const uint8_t*) src + n)});
        std::memcpy(&stage[dst - 9000000], src, (size_t) n);
        return true;
    }
    bool run_dev(int il, const std::vector<DevGroup>& g, const float*, int, float*, std::string*) override { dev_il = il; last_dev = g; ++dev_calls; return true; }
    bool run_lane(const LaneBatch& b, const float*, int, float*, std::string*) override {
        ++lane_calls; lane_experts.clear(); lane_rows.clear(); lane_gate_ptr.clear();
        for (const one_lane_group& g : b.groups) {
            lane_experts.push_back(g.expert);
            for (int i = 0; i < g.n; ++i) lane_rows.push_back(g.rows[i]);
            lane_units = g.units; lane_hid = g.hid; lane_fmt = g.fmt; lane_fmt_dn = g.fmt_dn; lane_rb_gu = g.rb_gu; lane_rb_dn = g.rb_dn;
            lane_row_stride_gate = g.gate[0].row_stride; lane_row_stride_down = g.down[0].row_stride; lane_gate_ptr.push_back(g.gate[0].w);
        }
        return true;
    }
    bool sync(std::string* why) override { ++syncs; if (!sync_ok) { if (why) *why = "the fake wait failed"; return false; } return true; }
};

static const char* kLaneSlow = "1,3000,0.01,0.05,10000,0.001,0";      // the rates of qwen4_trunk_hooks_test.cpp case 6: the CPU lane is the best route of a cold body
static const char* kLaneFast = "1,1000000,0.01,0.05,2000,0.001,0";    // a fast link and a slow CPU (the same case): a cold body goes through the stage ring

static ExpCfg make_cfg(const char* lane, long long max_stage, bool rates_ok_wanted) {
    ExpCfg c;
    c.n_layers = 3; c.n_routed = 4; c.n_used = 2; c.hidden = 256; c.ff = 256; c.rb_gu = 64; c.rb_dn = 32;
    c.fmt_of_type = [](int t) { return 1000 + t; };
    c.rates_ok = rates_ok_wanted && exp_rates(lane, "0.05", max_stage, &c.rates);
    return c;
}
static void write_picks(const std::string& path, const std::vector<std::vector<uint32_t>>& rows) {
    std::ofstream o(path, std::ios::binary);
    for (const auto& r : rows) o.write((const char*) r.data(), (std::streamsize) (r.size() * 4));
}
static int index_of(const ExpertRows& r, int key) { for (size_t i = 0; i < r.rows.size(); ++i) if (r.rows[i].key == key) return (int) i; return -1; }

// ---- case A: the rows --------------------------------------------------------------------------------------------------------------------------------------------
static void case_a(const std::string& tmp) {
    CASE = "A";
    World w; std::string why;
    ExpertRows r;
    CHECK(exp_rows(w.ptr, 1, nullptr, &r, &why), ("the rows are refused: " + why).c_str());
    CHECK(r.rows.size() == 12 && r.uniform, "12 rows, uniform order");
    std::vector<int> seen(12, 0);
    bool fields = true, off_ok = true;
    uint64_t sum = 0, prev_end = 0;
    for (size_t i = 0; i < r.rows.size(); ++i) {
        const strata_fam_expert_row& x = r.rows[i];
        if (x.key < 0 || x.key >= 12) { fields = false; continue; }
        ++seen[(size_t) x.key];
        const int il = x.key / 4;
        const int64_t blob = il == 2 ? 8500 : kBlob;
        const int gu = il == 2 ? 12 : 18, dn = il == 2 ? 14 : 22;
        if (x.body_bytes != (uint32_t) blob || x.gu_code != gu || x.dn_code != dn) fields = false;
        if (x.body_off % 4096 != 0 || (i > 0 && x.body_off <= r.rows[i - 1].body_off)) off_ok = false;
        const uint64_t by = ((uint64_t) blob + 4095) / 4096 * 4096;
        if (x.body_off != prev_end) off_ok = false;
        prev_end += by; sum += by;
    }
    CHECK(std::count(seen.begin(), seen.end(), 1) == 12, "each key 0 .. 11 is in the rows one time");
    CHECK(fields, "each row: body_bytes = blob of its layer, gu_code and dn_code of its layer");
    CHECK(off_ok, "body_off is a multiple of 4096, rises, and each row starts where the row before ends");
    CHECK(r.total == sum && r.total == prev_end, "total = the sum of the aligned bodies");
    {   // the uniform order: the smallest bodies are the hottest (the drafter layer: keys 8 .. 11 are rows 0 .. 3)
        std::vector<int> first;
        for (int i = 0; i < 4; ++i) first.push_back(r.rows[(size_t) i].key);
        std::sort(first.begin(), first.end());
        CHECK(first == std::vector<int>({8, 9, 10, 11}), "uniform picks: the smaller bodies (the drafter layer) come first");
    }
    {   // Mover::bind takes the rows through exp_install
        FakeBack be; World w2; ExpertSet set;
        ExpCfg c = make_cfg(kLaneSlow, 0, true);
        CHECK(set.init(c, w2.ptr, 1, nullptr, &be, &why), ("init is refused: " + why).c_str());
        int n = -1;
        CHECK(set.rows(&n) != nullptr && n == 12, "rows(): 12 rows after init");
        ExpertSet empty; n = -1;
        CHECK(empty.rows(&n) == nullptr, "an empty set gives NULL rows");
        strata_family fam; std::memset(&fam, 0, sizeof(fam));
        exp_install(&fam, &set);
        CHECK(fam.experts != nullptr, "exp_install sets port->experts");
        strata::one::mover::Mover mv; char bw[128] = "";
        CHECK(mv.bind(&fam, bw, sizeof(bw)) == 0 && mv.n_rows == 12, (std::string("Mover::bind refuses the rows: ") + bw).c_str());
        exp_install(&fam, nullptr);
        CHECK(fam.experts == nullptr, "exp_install with NULL sets port->experts to NULL");
        CHECK(be.puts.empty() && set.on_card() == 0, "init copies no byte");
    }
    {   // a picks file of 3 rows (u32): the drafter row is read; the hottest byte-for-byte expert is row 0
        const std::string p3 = tmp + "/picks3.bin", p2 = tmp + "/picks2.bin";
        write_picks(p3, {{5, 1, 1, 1}, {1, 1, 900, 1}, {1, 1, 1, 3000}});
        write_picks(p2, {{5, 1, 1, 1}, {1, 1, 900, 1}});
        ExpertRows r3, r2;
        CHECK(exp_rows(w.ptr, 1, p3.c_str(), &r3, &why) && !r3.uniform, ("the picks file of 3 rows is refused: " + why).c_str());
        CHECK(!r3.rows.empty() && r3.rows[0].key == 11, "3 rows: the drafter expert with 3000 picks in 8500 bytes is row 0 (the drafter row is read)");
        CHECK(index_of(r3, 6) == 1, "3 rows: the expert with 900 picks of layer 1 is row 1");
        CHECK(index_of(r3, 0) < index_of(r3, 1) && index_of(r3, 0) < index_of(r3, 2), "3 rows: 5 picks are hotter than 1 pick in the same layer");
        CHECK(exp_rows(w.ptr, 1, p2.c_str(), &r2, &why) && !r2.uniform, ("the picks file of 2 rows is refused: " + why).c_str());
        CHECK(!r2.rows.empty() && r2.rows[0].key == 6, "2 rows: the expert with 900 picks is row 0");
        CHECK(index_of(r2, 8) < index_of(r2, 0), "2 rows: the drafter picks stay 1 (1 pick in 8500 bytes is hotter than 5 picks in 71168 bytes)");
        ExpertRows rm;
        CHECK(!exp_rows(w.ptr, 1, (tmp + "/no_such_picks.bin").c_str(), &rm, &why) && has(why, "pair.picks_file"), "a missing picks file is refused with pair.picks_file");
        write_picks(tmp + "/picks_bad.bin", {{1, 1, 1, 1}});
        CHECK(!exp_rows(w.ptr, 1, (tmp + "/picks_bad.bin").c_str(), &rm, &why) && has(why, "pair.picks_file"), "a picks file with too few rows is refused with pair.picks_file");
    }
    {   // each bad input of the rule 1 is refused with the name of the field
        ExpertRows rb;
        std::vector<const ExpertW*> none;
        CHECK(!exp_rows(none, 0, nullptr, &rb, &why) && has(why, "layers"), "no layer: the text names layers");
        std::vector<const ExpertW*> nl = w.ptr; nl[1] = nullptr;
        CHECK(!exp_rows(nl, 1, nullptr, &rb, &why) && has(why, "layers[1]"), "a NULL layer: the text names layers[1]");
        { World x; x.lay[1].w.n_routed = 3; CHECK(!exp_rows(x.ptr, 1, nullptr, &rb, &why) && has(why, "n_routed"), "n_routed that differs: the text names n_routed"); }
        { World x; x.lay[0].w.n_routed = 0; x.lay[1].w.n_routed = 0; x.lay[2].w.n_routed = 0; CHECK(!exp_rows(x.ptr, 1, nullptr, &rb, &why) && has(why, "n_routed"), "n_routed below 1: the text names n_routed"); }
        { World x; x.lay[2].w.gate_b = 0; x.lay[2].w.up_b = 0; x.lay[2].w.down_b = 0; CHECK(!exp_rows(x.ptr, 1, nullptr, &rb, &why) && has(why, "blob"), "blob below 1: the text names blob"); }
        { World x; x.lay[2].w.gate_b = 5000000000LL; CHECK(!exp_rows(x.ptr, 1, nullptr, &rb, &why) && has(why, "blob"), "blob above UINT32_MAX: the text names blob"); }
        { World x; x.lay[1].w.gu_type = 256; CHECK(!exp_rows(x.ptr, 1, nullptr, &rb, &why) && has(why, "gu_type"), "gu_type above 255: the text names gu_type"); }
        { World x; x.lay[1].w.gu_type = -1; CHECK(!exp_rows(x.ptr, 1, nullptr, &rb, &why) && has(why, "gu_type"), "gu_type below 0: the text names gu_type"); }
        { World x; x.lay[1].w.d_type = 256; CHECK(!exp_rows(x.ptr, 1, nullptr, &rb, &why) && has(why, "d_type"), "d_type above 255: the text names d_type"); }
        { World x; x.lay[1].w.d_type = -1; CHECK(!exp_rows(x.ptr, 1, nullptr, &rb, &why) && has(why, "d_type"), "d_type below 0: the text names d_type"); }
        CHECK(!exp_rows(w.ptr, 4, nullptr, &rb, &why) && has(why, "n_drafter"), "n_drafter above the layer count: the text names n_drafter");
        CHECK(!exp_rows(w.ptr, -1, nullptr, &rb, &why) && has(why, "n_drafter"), "n_drafter below 0: the text names n_drafter");
    }
    {   // exp_rates: the 7 numbers, the stage row, the row max_stage
        OnePairRates pr{};
        CHECK(exp_rates("1,3000,0.01,0.05,10000,0.001,0", "0.05", 2, &pr) && pr.t_link == 1.0 && pr.r_link == 3000.0 && pr.r_cpu == 10000.0 && pr.o_stage == 0.05 && pr.max_stage == 2, "exp_rates: the rates, o_stage and max_stage");
        OnePairRates p0{};
        CHECK(exp_rates("1,3000,0.01,0.05,10000,0.001,0", nullptr, 0, &p0) && p0.o_stage == 0.0 && p0.max_stage == 0, "exp_rates: no stage text gives o_stage 0");
        OnePairRates pb{};
        CHECK(!exp_rates("1,2", "0.05", 2, &pb), "exp_rates: a lane text of 2 numbers is not valid");
        CHECK(!exp_rates(nullptr, "0.05", 2, &pb), "exp_rates: a NULL lane text is not valid");
        CHECK(!exp_rates("1,3000,0.01,0.05,10000,0.001,0", "x", 2, &pb), "exp_rates: a stage text that is not a number is not valid");
        CHECK(!exp_rates("1,3000,0.01,0.05,10000,0.001,0", "0.05", -1, &pb), "exp_rates: a negative max_stage is not valid");
    }
}

// ---- case B: the 5 copy calls through the port functions ---------------------------------------------------------------------------------------------------------------
static void case_b() {
    CASE = "B";
    World w; FakeBack be; ExpertSet set; std::string why;
    ExpCfg c = make_cfg(kLaneSlow, 0, true);
    CHECK(set.init(c, w.ptr, 1, nullptr, &be, &why), ("init is refused: " + why).c_str());
    strata_family fam; std::memset(&fam, 0, sizeof(fam));
    exp_install(&fam, &set);
    fam.expert_base = (void*) (uintptr_t) 1000000;
    int n = 0; strata_fam_expert_copy cp = strata_fam_expert_copy();
    const strata_fam_expert_row* rows = fam.experts(&fam, &n, &cp);
    CHECK(rows != nullptr && n == 12, "the port function gives 12 rows");
    CHECK(cp.sync != nullptr && cp.h2d_reload != nullptr && cp.publish != nullptr && cp.restore_publish != nullptr, "the 4 copy calls are set");
    CHECK(cp.d2d_swap == nullptr, "d2d_swap is NULL (the layers have different bodies)");
    const strata_fam_expert_row* r5 = nullptr;   // key 5 = layer 1, expert 1
    for (int i = 0; i < n; ++i) if (rows[i].key == 5) r5 = &rows[i];
    CHECK(r5 != nullptr, "the row of key 5 exists");
    if (r5 == nullptr) return;
    CHECK(cp.h2d_reload(&fam, 5, r5->body_off, r5->body_bytes) == 1, "h2d_reload of key 5 gives 1");
    CHECK(be.puts.size() == 3, "h2d_reload makes 3 put_dev calls");
    if (be.puts.size() == 3) {
        const uint64_t dst = 1000000 + r5->body_off;
        CHECK(be.puts[0].dst == dst && be.puts[1].dst == dst + (uint64_t) kGate && be.puts[2].dst == dst + (uint64_t) (kGate + kUp), "the 3 puts: base + off, + gate_b, + gate_b + up_b");
        CHECK(be.puts[0].bytes.size() == (size_t) kGate && be.puts[1].bytes.size() == (size_t) kUp && be.puts[2].bytes.size() == (size_t) kDown, "the 3 puts have gate_b, up_b and down_b bytes");
        CHECK(be.puts[0].bytes[0] == 16 * 1 + 1 + 1 && be.puts[1].bytes[0] == 16 * 1 + 5 + 1 && be.puts[2].bytes[0] == 16 * 1 + 9 + 1 && be.puts[2].bytes.back() == 16 * 1 + 9 + 1,
              "the 3 puts hold the file bytes of expert 1 of layer 1");
    }
    CHECK(set.addr(5) == 0 && set.on_card() == 0, "h2d_reload does not set the table (restore_publish does)");
    CHECK(cp.h2d_reload(&fam, 5, r5->body_off, r5->body_bytes + 1) == 0 && has(set.last_error(), "bytes"), "bytes that are not the blob: 0, and the error text names bytes");
    CHECK(cp.h2d_reload(&fam, 99, 0, (uint32_t) kBlob) == 0 && cp.h2d_reload(&fam, -1, 0, (uint32_t) kBlob) == 0, "a key outside the table: 0");
    be.put_ok = false;
    CHECK(cp.h2d_reload(&fam, 5, r5->body_off, r5->body_bytes) == 0 && has(set.last_error(), "put failed"), "a failing put_dev: 0, and the error text is the text of the backend");
    be.put_ok = true;
    const int ks[2] = {5, 9}; const uint64_t os[2] = {r5->body_off, 4096};
    cp.restore_publish(&fam, ks, os, 2);
    CHECK(set.addr(5) == 1000000 + r5->body_off && set.addr(9) == 1000000 + 4096 && set.on_card() == 2, "restore_publish sets base + off for each key");
    const int ev[1] = {5}; const int mk[1] = {9}; const uint64_t mo[1] = {8192};
    cp.publish(&fam, ev, 1, mk, mo, 1);
    CHECK(set.addr(5) == 0 && set.addr(9) == 1000000 + 8192 && set.on_card() == 1, "publish clears the evicted key and sets the moved key to base + moved_off");
    cp.publish(&fam, ev, 1, nullptr, nullptr, 0);
    CHECK(set.on_card() == 1, "publish of a key that is not on the card changes nothing");
    const int syncs0 = be.syncs;
    cp.sync(&fam);
    CHECK(be.syncs == syncs0 + 1 && be.syncs == 1, "sync gives one backend sync");
    be.sync_ok = false; cp.sync(&fam);
    CHECK(has(set.last_error(), "wait"), "a failing sync keeps its error text");
    be.sync_ok = true;
    // the base is NULL
    fam.expert_base = nullptr;
    be.puts.clear();
    CHECK(cp.h2d_reload(&fam, 5, r5->body_off, r5->body_bytes) == 0 && be.puts.empty() && has(set.last_error(), "expert_base"), "expert_base NULL: h2d_reload gives 0, no put, and the text names expert_base");
    CHECK(!set.ready(&fam, &why) && has(why, "expert_base") && has(why, "STRATA_ONE_PLACE_POOL") && has(why, "elastic") && has(why, "pair.pool.slots_max") && has(why, "virtual memory"),
          "ready is false with the text: the switch, the row and the card");
    CHECK(!set.ready(nullptr, &why), "ready(NULL) is false");
    fam.expert_base = (void*) (uintptr_t) 1000000;
    CHECK(set.ready(&fam, &why), "ready is true with a base");
    // no object: the port function and the copy calls stay safe
    auto fn = fam.experts;
    exp_install(&fam, nullptr);
    int n2 = 5;
    CHECK(fn(&fam, &n2, &cp) == nullptr && n2 == 0, "with no object the port function gives NULL rows");
    strata_fam_expert_copy cp2 = strata_fam_expert_copy();
    exp_install(&fam, &set);
    fam.experts(&fam, &n2, &cp2);
    exp_install(&fam, nullptr);
    CHECK(cp2.h2d_reload(&fam, 5, r5->body_off, r5->body_bytes) == 0, "with no object h2d_reload gives 0");
    cp2.sync(&fam); cp2.publish(&fam, ev, 1, nullptr, nullptr, 0); cp2.restore_publish(&fam, ks, os, 2);
    CHECK(true, "with no object the other calls do nothing");
}

// ---- case C: the runner ---------------------------------------------------------------------------------------------------------------------------------------------
static uint64_t row_off(const ExpertSet& s, int key) { for (const auto& r : s.layout().rows) if (r.key == key) return r.body_off; return ~0ULL; }
struct Rig {
    World w; FakeBack be; ExpertSet set; std::unique_ptr<ExpertRunner> run; std::string why; ExpCfg c;
    bool build(const char* lane, long long max_stage, bool rates_ok_wanted) {
        c = make_cfg(lane, max_stage, rates_ok_wanted);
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
        be.routes = ids; be.last_dev.clear(); be.dev_calls = be.lane_calls = 0; be.stage_puts.clear();
        std::vector<float> x((size_t) n_tok * 256), wt((size_t) n_tok * 2, 0.5f), parts((size_t) n_tok * 2 * 256);
        std::vector<int32_t> dev(ids.size());
        return run->run(il, n_tok, x.data(), dev.data(), wt.data(), parts.data(), &why);
    }
};
static void case_c() {
    CASE = "C";
    {   // max_stage 0: a cold pick goes to the lane with the file pointers
        Rig g;
        CHECK(g.build(kLaneSlow, 0, true), ("the rig: " + g.why).c_str());
        CHECK(g.be.alloc_stage_calls == 0, "max_stage 0: no stage ring");
        g.resident({6});   // layer 1, expert 2
        CHECK(g.go(1, 2, {2, 0, 2, 3}), ("run: " + g.why).c_str());
        CHECK(g.be.dev_calls == 1 && g.be.dev_il == 1 && g.be.last_dev.size() == 1, "one card call for layer 1 with one group");
        if (g.be.last_dev.size() == 1) CHECK(g.be.last_dev[0].expert == 2 && g.be.last_dev[0].entries == std::vector<int>({0, 2}) && g.be.last_dev[0].addr == g.set.addr(6) && g.set.addr(6) != 0,
                                              "the resident pick: the group has addr(key) and the entries 0 and 2");
        CHECK(g.be.lane_calls == 1 && g.be.lane_experts == std::vector<int>({0, 3}) && g.be.lane_rows == std::vector<int>({0, 1}), "the 2 cold picks go to the lane with their token rows (entry / n_used)");
        CHECK(g.be.lane_units == 256 && g.be.lane_hid == 256 && g.be.lane_fmt == 1018 && g.be.lane_fmt_dn == 1022 && g.be.lane_rb_gu == 64 && g.be.lane_rb_dn == 32 &&
              g.be.lane_row_stride_gate == 98 && g.be.lane_row_stride_down == 82, "the lane group: units, hid, the format ids, rb_gu, rb_dn and the row strides of the file formats");
        CHECK(g.be.lane_gate_ptr.size() == 2 && g.be.lane_gate_ptr[0] == g.w.lay[1].g.data() + 0 * kGate && g.be.lane_gate_ptr[1] == g.w.lay[1].g.data() + 3 * kGate, "the lane reads the file bytes (the pointer of the mapped file)");
        CHECK(g.be.stage_puts.empty() && g.be.alloc_dev_calls == 0, "no stage copy, no arena");
        // the drafter layer (index n_trunk = 2)
        g.resident({9});   // layer 2, expert 1
        CHECK(g.go(2, 2, {1, 1, 1, 1}), ("run of the drafter layer: " + g.why).c_str());
        CHECK(g.be.dev_il == 2 && g.be.last_dev.size() == 1 && g.be.last_dev[0].addr == g.set.addr(9) && g.be.last_dev[0].entries == std::vector<int>({0, 1, 2, 3}), "the drafter layer (index 2) runs on the same table");
        // the bad calls
        CHECK(!g.go(3, 2, {0, 0, 0, 0}) && has(g.why, "layer 3"), "layer index n_layers is refused");
        CHECK(!g.go(-1, 2, {0, 0, 0, 0}) && has(g.why, "layer -1"), "layer index -1 is refused");
        CHECK(!g.go(1, 2, {0, 9, 0, 0}) && has(g.why, "expert id 9"), "an expert id above the range is refused with the id");
        CHECK(!g.go(1, 2, {0, -1, 0, 0}) && has(g.why, "expert id -1"), "an expert id below 0 is refused with the id");
    }
    {   // max_stage 2 and a fast link: a cold pick is staged with 3 stage_put calls
        Rig g;
        CHECK(g.build(kLaneFast, 2, true), ("the rig: " + g.why).c_str());
        CHECK(g.be.alloc_stage_calls == 1 && g.be.stage_slots == 2 && g.be.stage_slot_bytes >= kBlob, "max_stage 2: the stage ring has 2 slots of at least one blob");
        g.resident({6});
        CHECK(g.go(1, 2, {2, 0, 2, 3}), ("run: " + g.why).c_str());
        CHECK(g.be.lane_calls == 0 && g.be.stage_puts.size() == 6 && g.be.last_dev.size() == 3, "the 2 cold picks are staged: 6 stage_put calls, 3 groups on the card, no lane call");
        if (g.be.stage_puts.size() == 6) {
            CHECK(g.be.stage_puts[0].dst == 9000000 && g.be.stage_puts[1].dst == 9000000 + (uint64_t) kGate && g.be.stage_puts[2].dst == 9000000 + (uint64_t) (kGate + kUp), "slot 0: the 3 copies at dst, + gate_b, + gate_b + up_b");
            CHECK(g.be.stage_puts[3].dst == 9000000 + (uint64_t) g.be.stage_slot_bytes, "slot 1 starts one slot_bytes after slot 0");
            CHECK(g.be.stage_puts[0].bytes[0] == 17 && g.be.stage_puts[1].bytes[0] == 21 && g.be.stage_puts[2].bytes[0] == 25 && g.be.stage_puts[3].bytes[0] == 20 && g.be.stage_puts[5].bytes[0] == 28,
                  "the staged bodies are the file bytes of expert 0 and expert 3 of layer 1");
        }
        bool slots_ok = true;
        for (const DevGroup& d : g.be.last_dev) if (d.addr != g.set.addr(6)) slots_ok = slots_ok && d.addr >= 9000000 && d.addr < 9000000 + 2 * (uint64_t) g.be.stage_slot_bytes;
        CHECK(slots_ok && g.be.last_dev.size() == 3 && g.be.last_dev[1].addr != g.be.last_dev[2].addr, "the 2 staged groups use 2 different slots of the ring");
    }
    {   // rates that are not valid
        Rig g;
        CHECK(g.build(kLaneSlow, 0, false), ("the rig with no rates: " + g.why).c_str());
        CHECK(!g.c.rates_ok && g.be.alloc_stage_calls == 0, "rates_ok false: no stage ring");
        g.resident({6});
        CHECK(g.go(1, 2, {2, 0, 2, 3}) && g.be.lane_calls == 1 && g.be.lane_experts == std::vector<int>({0, 3}) && g.be.stage_puts.empty(), "a cold pick with rates_ok false goes to the lane (unit U4, design rule R9)");
        CHECK(g.go(1, 2, {2, 2, 2, 2}) && g.be.dev_calls == 1 && g.be.lane_calls == 0, "rates_ok false with all picks resident runs");
    }
}

// ---- case D: the real pool on the fake driver -----------------------------------------------------------------------------------------------------------------------
static void check_state(const strata::one::VmmPool& pool, const ExpertSet& set, const char* when) {
    bool ok = true; size_t res = 0;
    const uint64_t base = (uint64_t) (uintptr_t) pool.base();
    for (const strata::one::PoolSlot& s : pool.slots()) {
        if (s.resident) { ++res; if (set.addr(s.key) == 0 || set.addr(s.key) != base + s.body_off) ok = false; }
        else if (set.addr(s.key) != 0) ok = false;
    }
    if (!ok || set.on_card() != pool.resident_count() || res != pool.resident_count()) {
        std::printf("FAIL Q-EXP %s: the table is not the pool state %s (on_card %zu, resident %zu)\n", CASE, when, set.on_card(), pool.resident_count());
        ++bad;
    }
}
static void case_d() {
    CASE = "D";
    using namespace strata::one;
    std::vector<Lay> lay(3);
    make_layer(lay[0], 0, 4, 1500, 1500, 1200, 18, 22);   // blob 4200: aligned 8192
    make_layer(lay[1], 1, 4, 1500, 1500, 1200, 18, 22);
    make_layer(lay[2], 2, 4, 1000, 1000, 900, 12, 14);    // blob 2900: aligned 4096
    std::vector<const ExpertW*> ptr; for (const Lay& l : lay) ptr.push_back(&l.w);
    FakeBack be; ExpertSet set; std::string why;
    ExpCfg c = make_cfg(kLaneSlow, 0, true);
    CHECK(set.init(c, ptr, 1, nullptr, &be, &why), ("init is refused: " + why).c_str());
    strata_family fam; std::memset(&fam, 0, sizeof(fam));
    exp_install(&fam, &set);
    mover::Mover mv; char bw[128] = "";
    CHECK(mv.bind(&fam, bw, sizeof(bw)) == 0, (std::string("bind: ") + bw).c_str());
    VmmPool pool;
    const uint64_t total = set.layout().total;
    CHECK(total == 8 * 8192 + 4 * 4096, "total of the pack = 8 bodies of 8192 and 4 of 4096");
    CHECK(mover::init_pool(pool, mv, mover::Dims{3, 4, 2}, total, total * 5 / 10, 0), "init_pool");
    CHECK(set.on_card() == 0 && be.puts.empty(), "init_pool copies no byte and the table is empty");
    const size_t res0 = pool.resident_count();
    CHECK(res0 > 0 && res0 < 12, "the first mapping holds some bodies, not all");
    fam.expert_base = (void*) pool.base();
    int bad_key = -1;
    const int64_t filled = mover::first_fill(pool, mv, &bad_key);
    CHECK(filled == (int64_t) res0 && be.puts.size() == 3 * res0 && be.syncs == 2, "first_fill: one reload (3 puts) for each resident body, 2 syncs");
    check_state(pool, set, "after first_fill");
    CHECK(set.on_card() == res0, "after first_fill the table holds the resident bodies");
    const int64_t rec = mover::reclaim_n(pool, mv, 3, false);
    CHECK(rec > 0 && pool.resident_count() < res0, "reclaim_n unmaps chunks and evicts bodies");
    check_state(pool, set, "after reclaim_n");
    const size_t res1 = pool.resident_count();
    const int64_t back = mover::return_to_pool(pool, mv, rec, true);
    CHECK(back > 0 && pool.resident_count() > res1, "return_to_pool maps chunks and reloads bodies");
    check_state(pool, set, "after return_to_pool");
    CHECK(!pool.all_resident_fixed(), "MN-11 partial pool");
    for (bool fixed : {true, false}) {
        CHECK(mover::init_pool(pool, mv, mover::Dims{3, 4, 2}, total, total, fixed ? total - 1 : total - pool.granularity()), "MN-11 full pool");
        fam.expert_base = pool.base();
        CHECK(mover::first_fill(pool, mv, &bad_key) == 12, "MN-11 all trunk and MTP bodies copied");
        CHECK(pool.all_resident_fixed() == fixed, "MN-11 only a floor rounded to the entire mapping protects all bodies");
        CHECK(mover::reclaim_n(pool, mv, 1, false) == (fixed ? 0 : 1), "MN-11 actual reclaim obeys the floor");
        check_state(pool, set, "MN-11 after attempted eviction");
    }
    (void) be;
}

// ---- case G: host pin-book wiring (I-10 one_cache.hpp; the lend and cache-policy checks went with the dead code, unit Q4DEAD) ---------------------------------------------------------------------------
template <class Fn>
static int run_sub(Fn fn) {
    std::fflush(nullptr);
    const pid_t pid = fork();
    if (pid == 0) _exit(fn() ? 0 : 1);
    int st = 0;
    if (pid < 0 || waitpid(pid, &st, 0) != pid) return 1;
    return WIFEXITED(st) ? WEXITSTATUS(st) : 1;
}
static void load_i0910_facts(strata_oc_facts* f) {
    strata_oc_facts_init(f);
    strata_op_facts_snap_set(f);
}
static void case_g() {
    CASE = "G";
    strata_oc_facts f;
    load_i0910_facts(&f);

    CHECK(run_sub([&] { setenv("STRATA_ONE_HOST_TIER", "pinned", 1); return exp_host_pin_tri(0) == 1; }) == 0,
          "STRATA_ONE_HOST_TIER=pinned forces exp_host_pin_tri=1");
    CHECK(run_sub([&] {
              setenv("STRATA_ONE_HOST_TIER", "ledger", 1);
              Rig g;
              if (!g.build(kLaneSlow, 0, true)) return false;
              if (g.run->host_pin_book(4096) || g.run->host_pin_bytes() != 0) return false;
              one_huge_cap_set_gb(1.0);
              if (!g.run->host_pin_book(4096) || g.run->host_pin_bytes() != 4096) return false;
              {
                  Rig g2;
                  if (!g2.build(kLaneSlow, 0, true)) return false;
                  if (!g2.run->host_pin_book(8192) || one_pin_total() != 12288) return false;
                  g.run->host_pin_unbook(16384);
                  if (g.run->host_pin_bytes() != 0 || one_pin_total() != 8192) return false;
                  g.run->host_pin_unbook(4096);
                  if (one_pin_total() != 8192) return false;
              }
              const bool ok = g.run->host_pin_bytes() == 0 && one_pin_total() == 0;
              one_huge_reset();
              return ok;
          }) == 0,
          "STRATA_ONE_HOST_TIER=ledger: host_pin_book/unbook clamps over-unbook and protects peer bookings");

    CHECK(exp_host_pin_tri(0) == 0, "parent host tier keeps exp_host_pin_tri=0");
    strata_oc_facts empty;
    strata_oc_facts_init(&empty);
    strata_op_facts_snap_set(&empty);
    strata_oc_facts_free(&f);
    strata_oc_facts_free(&empty);
}

int main(int argc, char** argv) {
    const std::string tmp = argc > 1 ? argv[1] : ".";
    case_g();
    case_a(tmp);
    case_b();
    case_c();
    case_d();
    if (bad != 0) { std::printf("FAIL Q-EXP: %d checks failed\n", bad); return 1; }
    std::printf("exptest OK (A B C D G)\n");
    return 0;
}
CPP

build_test() {   # $1 = the header, $2 = the output name, $3 = the include flags
    g++ $F $3 -DQEXP_HDR="\"$1\"" "$O/exptest.cpp" -o "$2"
}
build_test "$SRC" "$O/exptest" "$INC" || fail "the build of the unit test (A, B, C, D)"
mkdir -p "$O/tmp"
"$O/exptest" "$O/tmp" || fail "the unit test (A, B, C, D) did not pass"

# ---- case E: the source rules ---------------------------------------------------------------------------------------------------------------------------------------
source_rules() {   # $1 = the header; prints the first broken rule and returns 1
    local code="$O/hdr_code.txt"
    sed 's#//.*$##' "$1" > "$code"
    if grep -qiE 'cuda|nvcc|__global__|<<<' "$code"; then echo "E the header holds a card word: $(grep -niE 'cuda|nvcc|__global__|<<<' "$code" | head -2)"; return 1; fi
    if grep -q 'getenv' "$code"; then echo "E the header reads the environment with getenv"; return 1; fi
    if grep -qE '[^A-Za-z_0-9.][0-9]{4,}[^0-9A-Za-z_]' "$code"; then echo "E the header holds a literal number of 4 digits or more: $(grep -nE '[^A-Za-z_0-9.][0-9]{4,}[^0-9A-Za-z_]' "$code" | head -2)"; return 1; fi
    if grep -qE 'class +[A-Za-z0-9_]*Pool' "$code"; then echo "E the header holds a class *Pool (the core owns the pool)"; return 1; fi
    if grep -qE '(^|[^A-Za-z0-9_])one_route[ ]*\(' "$code"; then echo "E the header calls one_route( (the call is mover::route_step)"; return 1; fi
    local w
    for w in ExpertMover MoverCfg ArenaPlan plan_arenas PlaceIn PlaceOut qwen4_moe_place body_aligned alloc_pinned link_addr alloc_dev; do
        if grep -q -- "$w" "$code"; then echo "E the header holds the forbidden name $w"; return 1; fi
    done
    return 0
}
msg=$(source_rules "$SRC") || fail "$msg"
echo "Q-EXP E: the source rules hold"

# ---- case F: the syntax check of the .cu and the old hooks test ------------------------------------------------------------------------------------------------------
if [ "${ONE_QEXP_NOF:-0}" != 1 ]; then
    bash "$S/tests/one/b3b4cuda/run_syntax.sh" "$S" > "$O/syntax.out" 2>&1 || fail "F run_syntax.sh did not pass: $(tail -5 "$O/syntax.out")"
    grep -q 'qwen4_trunk_ops.cu OK' "$O/syntax.out" || fail "F run_syntax.sh did not check qwen4_trunk_ops.cu"
    grep -q 'bool CudaMoeBackend::sync(std::string\* why)' "$S/src/qwen4/qwen4_trunk_ops.cu" || fail "F qwen4_trunk_ops.cu has no CudaMoeBackend::sync"
    grep -q 'bool sync(std::string\* why) override;' "$S/src/qwen4/qwen4_trunk_ops.hpp" || fail "F qwen4_trunk_ops.hpp has no sync override"
    grep -q 'virtual bool sync(std::string\* why)' "$S/src/qwen4/qwen4_moe_mover.hpp" || fail "F qwen4_moe_mover.hpp has no virtual sync"
    echo "Q-EXP F: $(grep 'qwen4_trunk_ops.cu OK' "$O/syntax.out")"
    g++ $F -I "$S/src" -I "$S/include" "$S/tests/one/qwen4_trunk_hooks_test.cpp" -o "$O/hooks_test" || fail "F the old hooks test does not build"
    mkdir -p "$O/hooks_tmp"
    "$O/hooks_test" "$O/hooks_tmp" > "$O/hooks.out" 2>&1 || fail "F the old hooks test did not pass: $(tail -3 "$O/hooks.out")"
    echo "Q-EXP F: qwen4_trunk_hooks_test builds and passes as before"
fi

# ---- case M: the mutations (each must make a named case fail; the mutated copy must build) ------------------------------------------------------------------------------
# The mutated header stands in a mirror of the source tree (links), so that its relative includes find the real files.
M="$O/mirror"; mkdir -p "$M/src/qwen4"
for e in "$S"/src/*; do [ "$(basename "$e")" = qwen4 ] || ln -s "$e" "$M/src/$(basename "$e")"; done
for e in "$S"/src/qwen4/*; do [ "$(basename "$e")" = qwen4_family_exp.hpp ] || ln -s "$e" "$M/src/qwen4/$(basename "$e")"; done
MINC="-I $M/src/one -I $M/src -I $M/src/qwen4 -I $S/include"
mutate() {   # $1 = name; $2 = sed expression; $3 = a text that the run must print
    local name=$1 expr=$2 want=$3
    rm -f "$M/src/qwen4/qwen4_family_exp.hpp"
    sed "$expr" "$SRC" > "$M/src/qwen4/qwen4_family_exp.hpp"
    if cmp -s "$SRC" "$M/src/qwen4/qwen4_family_exp.hpp"; then fail "M $name: the sed expression changed nothing"; fi
    build_test "$M/src/qwen4/qwen4_family_exp.hpp" "$O/mut_$name" "$MINC" || fail "M $name: the mutated header does not build"
    local rc=0
    "$O/mut_$name" "$O/tmp" > "$O/mut_$name.out" 2>&1 || rc=$?
    if [ "$want" = "SOURCE" ]; then
        if [ "$rc" != 0 ]; then fail "M $name: the unit test failed, but the mutation must break only case E"; fi
        local m
        if m=$(source_rules "$M/src/qwen4/qwen4_family_exp.hpp"); then fail "M $name: the source rules PASSED with the mutation (the test does not see it)"; fi
        echo "Q-EXP M: mutation $name is caught: $m"
        return
    fi
    [ "$rc" != 0 ] || fail "M $name: the unit test PASSED with the mutation (the test does not see it)"
    grep -qE -- "$want" "$O/mut_$name.out" || fail "M $name: the unit test failed, but not in the case that the mutation must break ($want): $(head -3 "$O/mut_$name.out")"
    echo "Q-EXP M: mutation $name is caught: $(grep -E -- "$want" "$O/mut_$name.out" | head -3 | tr '\n' '|')"
}
mutate addr_off 's/(uint64_t) (uintptr_t) base + off\[i\]/off[i] + 0 * (uint64_t) (uintptr_t) base/' "FAIL Q-EXP (B|D)"
mutate publish_keeps 's/for (int i = 0; i < n_evicted; ++i) set_addr(evicted\[i\], 0);/(void) evicted; (void) n_evicted;/' "FAIL Q-EXP D"
mutate direct_route 's/T::Config cfg;/T::Config cfg; if (false) one_route(nullptr, 0, 1, nullptr, nullptr);/' "SOURCE"
mutate up_offset 's/put_dev(dst + (uint64_t) x.gate_b, x.up + e/put_dev(dst + (uint64_t) x.up_b, x.up + e/' "FAIL Q-EXP (B|D)"
mutate reload_sets_table 's/return ok_all;/{ if (ok_all) set_addr(key, dst); } return ok_all;/' "FAIL Q-EXP B"
mutate unbook_clamp 's/const long long rel = std::min(bytes, host_pin_bytes_);/const long long rel = bytes;/' "FAIL Q-EXP G"

echo "PASS Q-EXP"
