#!/bin/bash
# Q-STORE.sh - unit U4 Q4-STORE: host test of the Qwen4 experts that are read from the core store (one/core/one_store.hpp; qwen4/qwen4_family_exp.hpp). ASD-STE100.
# Design: desk/qwen4/plan/rulings/CORE-REDESIGN-14dec.md section 7 row U4: a toy file of 3 layers and a cap of 2 bodies. With the wave rule the run passes; it does not fail on "no slot".
# g++ only: no card, no model, no box. It has the real ExpertSet, the real ExpertRunner, the real core step (core/one_tier.hpp), the real core store on a real file and the real router.
# The recording backend has the card calls of qwen4_moe_mover.hpp only, and it copies the bytes of each copy at the call (a store slot is used again later).
# Cases:
#   A rows     exp_file_rows gives one Tier2Row for each layer: the file index, the offsets and the bytes of ExpertW.
#   B open     STRATA_ONE_STORE unset: the budget is all bodies. A value of 2 slots: 2 slots. A file that does not exist or has 0 bytes: refused with its path.
#              The free memory is not known (not Linux or empty ram_avail) and no cap, or below the floor: no store (the mapped view stays); with a cap the store opens. No fd leaks.
#   C run      a cap of 2 bodies, many visits (residents, STAGE, processor, no valid rates = rule R9): each cold body comes from a store slot, not from the mapped view; its bytes are the file
#              bytes; no pin stays; misses, bytes_read and evictions are above 0; no read fails; some visits have more than one wave.
#   D same     the same visits with no store give the same experts, ways, stage places, entries and bytes (driver B is the body of today).
#   E state    the STATE line has the group "store" with via one, and misses and bytes_read above 0.
#   M          a copy of the header whose SOURCE does not read the store must fail case C.
# ONE_QSTORE_SRC (default src/qwen4/qwen4_family_exp.hpp): the header under test.
# It prints PASS Q-STORE and exits 0, or it prints the failed check and exits 1.
set -e
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
SRC=${ONE_QSTORE_SRC:-$S/src/qwen4/qwen4_family_exp.hpp}
O=${TMPDIR:-/tmp}/q_store_test.$$
mkdir -p "$O"; trap 'rm -rf "$O"' EXIT
F="-std=c++17 -O0 -Wall -Wextra -Werror -pthread"   # -O0: the run takes 0.1 s and the 2 builds are the cost of the test
INC="-I $S/src/one -I $S/src -I $S/src/qwen4 -I $S/include"
fail() { echo "FAIL Q-STORE: $*"; exit 1; }
[ -f "$SRC" ] || fail "$SRC does not exist"

cat > "$O/storetest.cpp" <<'CPP'
#include QSTORE_HDR
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>
using namespace qwen4;
namespace T = strata::one::tier;
static int bad = 0;
static const char* CASE = "?";
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL Q-STORE %s: %s (line %d)\n", CASE, std::string(msg).c_str(), __LINE__); if (++bad > 8) std::exit(1); } } while (0)

static const int kL = 3, kE = 8, kUsed = 4;
static const int64_t kGB[kL] = {5000, 5000, 2000}, kUB[kL] = {5000, 5000, 2100}, kDB[kL] = {3000, 3000, 1500};

// ---- the toy file: a head of 1234 bytes, then for each layer the gate, up and down tensor (the experts of a tensor lie one after another), 77 bytes between 2 tensors --------------------
struct Toy {
    std::string path;
    std::vector<uint8_t> view;   // the mapped view of the family
    std::vector<ExpertW> w;
    std::vector<const ExpertW*> ptr;
    void make(const std::string& p) {
        path = p;
        std::vector<uint8_t> f(1234, 0xEE);
        uint64_t off[kL][3];
        for (int l = 0; l < kL; ++l)
            for (int r = 0; r < 3; ++r) {
                off[l][r] = f.size();
                const int64_t n = r == 0 ? kGB[l] : r == 1 ? kUB[l] : kDB[l];
                for (int e = 0; e < kE; ++e)
                    for (int64_t i = 0; i < n; ++i) f.push_back((uint8_t) (i * 31 + e * 17 + r * 101 + l * 7 + 3));
                f.insert(f.end(), 77, 0xEE);
            }
        std::ofstream o(p, std::ios::binary);
        o.write((const char*) f.data(), (std::streamsize) f.size());
        view = f;
        w.assign((size_t) kL, ExpertW());
        ptr.clear();
        for (int l = 0; l < kL; ++l) {
            ExpertW& x = w[(size_t) l];
            x.gate = view.data() + off[l][0]; x.up = view.data() + off[l][1]; x.down = view.data() + off[l][2];
            x.gate_b = kGB[l]; x.up_b = kUB[l]; x.down_b = kDB[l]; x.gu_type = 18; x.d_type = 22; x.n_routed = kE;
            for (int r = 0; r < 3; ++r) { x.off[r] = off[l][r]; x.file[r] = 0; }
        }
        for (const ExpertW& x : w) ptr.push_back(&x);
    }
    bool in_view(const void* p) const { return (const uint8_t*) p >= view.data() && (const uint8_t*) p < view.data() + view.size(); }
    std::vector<uint8_t> file_body(int l, int r, int e) const {
        const ExpertW& x = w[(size_t) l];
        const int64_t n = r == 0 ? x.gate_b : r == 1 ? x.up_b : x.down_b;
        const uint8_t* b = view.data() + x.off[r] + (uint64_t) e * (uint64_t) n;
        return std::vector<uint8_t>(b, b + n);
    }
};

// ---- the recording backend: the bytes of each body at the call ----------------------------------------------------------------------------------------------------------------------
struct Use {
    int expert = 0, kind = 0;   // 0 card, 1 stage, 2 processor
    uint64_t addr = 0;
    std::vector<int> entries;
    std::vector<uint8_t> m[3];
    bool from_view = false;
    bool operator<(const Use& o) const { return expert < o.expert; }
};
struct Back : MoeBackend {
    const Toy* toy = nullptr;
    int il = 0;
    std::vector<int32_t> routes;
    int64_t slot_bytes = 0;
    std::vector<uint8_t> ring;
    std::vector<char> ring_view;
    std::vector<Use> uses;
    int dev_calls = 0, lane_calls = 0;
    bool fetch_routes(const int32_t*, int n, std::vector<int32_t>* out, std::string*) override { out->assign(routes.begin(), routes.begin() + n); return true; }
    bool alloc_dev(int64_t, uint64_t*, std::string*) override { return false; }
    bool put_dev(uint64_t, const void*, int64_t, std::string*) override { return true; }
    bool alloc_stage(int slots, int64_t sb, uint64_t* base, std::string*) override {
        slot_bytes = sb; ring.assign((size_t) (slots * sb), 0); ring_view.assign((size_t) slots, 0); *base = 9000000; return true;
    }
    bool stage_put(uint64_t dst, const void* src, int64_t n, std::string*) override {
        std::memcpy(&ring[dst - 9000000], src, (size_t) n);
        if (toy->in_view(src)) ring_view[(size_t) ((int64_t) (dst - 9000000) / slot_bytes)] = 1;
        return true;
    }
    bool run_dev(int l, const std::vector<DevGroup>& g, const float*, int, float*, std::string*) override {
        ++dev_calls;
        const ExpertW& x = toy->w[(size_t) l];
        for (const DevGroup& d : g) {
            Use u;
            u.expert = d.expert; u.entries = d.entries; u.addr = d.addr;
            if (d.addr >= 9000000 && d.addr < 9000000 + ring.size()) {
                u.kind = 1;
                const uint8_t* b = &ring[d.addr - 9000000];
                u.m[0].assign(b, b + x.gate_b); u.m[1].assign(b + x.gate_b, b + x.gate_b + x.up_b); u.m[2].assign(b + x.gate_b + x.up_b, b + x.blob());
                const size_t s = (size_t) ((int64_t) (d.addr - 9000000) / slot_bytes);
                u.from_view = ring_view[s] != 0; ring_view[s] = 0;
            }
            uses.push_back(u);
        }
        return true;
    }
    bool run_lane(const LaneBatch& b, const float*, int, float*, std::string*) override {
        ++lane_calls;
        const ExpertW& x = toy->w[(size_t) il];
        for (size_t i = 0; i < b.groups.size(); ++i) {
            const one_lane_group& g = b.groups[i];
            Use u;
            u.expert = g.expert; u.kind = 2; u.entries = b.entries[i];
            u.m[0].assign(g.gate[0].w, g.gate[0].w + x.gate_b); u.m[1].assign(g.up[0].w, g.up[0].w + x.up_b); u.m[2].assign(g.down[0].w, g.down[0].w + x.down_b);
            u.from_view = toy->in_view(g.gate[0].w) || toy->in_view(g.up[0].w) || toy->in_view(g.down[0].w);
            uses.push_back(u);
        }
        return true;
    }
};

static T::FileStore::Opt opt() {   // no RAM floor and fixed 64 GiB fake free RAM: the test never reads /proc/meminfo
    T::FileStore::Opt o;
    o.floor_bytes = 0;
    o.ram_avail = []() { return (uint64_t) (64ull << 30); };
    return o;
}
#if defined(__linux__)
static int open_fd_count() {
    int n = 0;
    std::error_code ec;
    for (auto it = std::filesystem::directory_iterator("/proc/self/fd", ec); !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) ++n;
    return n;
}
#endif

int main(int argc, char** argv) {
    const std::string tmp = argc > 1 ? argv[1] : ".";
    Toy toy;
    toy.make(tmp + "/toy.bin");
    unsetenv("STRATA_ONE_STORE");

    CASE = "A";
    const T::FileRows fr = exp_file_rows(toy.ptr, {toy.path}, kE);
    CHECK(fr.files.size() == 1 && fr.files[0] == toy.path && fr.n_exp == kE && (int) fr.layers.size() == kL, "the file list, the experts and one row for each layer");
    for (int l = 0; l < kL && l < (int) fr.layers.size(); ++l) {
        const auto& t = fr.layers[(size_t) l];
        const ExpertW& x = toy.w[(size_t) l];
        CHECK(t.fd[0] == 0 && t.fd[2] == 0 && t.off[0] == x.off[0] && t.off[1] == x.off[1] && t.off[2] == x.off[2] && t.bytes[0] == (uint64_t) x.gate_b && t.bytes[1] == (uint64_t) x.up_b &&
              t.bytes[2] == (uint64_t) x.down_b && t.stride[1] == (uint64_t) x.up_b, "the row of a layer is the offsets and bytes of ExpertW");
    }

    CASE = "B";
    size_t slot = 0;
    std::string why;
#if defined(__linux__)
    const int fds0 = open_fd_count();
#endif
    {
        T::FileStore all;
        CHECK(all.open(fr, opt(), &why), "the store opens: " + why);
        CHECK(all.get() != nullptr && all.get()->slots_max() == (size_t) (kL * kE), "STRATA_ONE_STORE unset: the budget is all bodies of all layers");
        slot = all.get() != nullptr ? all.get()->slot_bytes() : 0;
        all.close();
        T::FileRows gone = fr;
        gone.files[0] = tmp + "/no-such-file";
        T::FileStore none;
        CHECK(!none.open(gone, opt(), &why) && why.find("no-such-file") != std::string::npos, "a file that does not exist is refused with its path: " + why);
        CHECK(none.get() == nullptr, "no store after a refusal");
        const std::string empty_path = tmp + "/empty.bin";
        { std::ofstream eo(empty_path, std::ios::binary); }
        T::FileRows empty_fr = fr;
        empty_fr.files[0] = empty_path;
        T::FileStore empty_st;
        why.clear();
        CHECK(!empty_st.open(empty_fr, opt(), &why) && why.find("empty.bin") != std::string::npos && empty_st.get() == nullptr,
              "0-byte file is refused with its path: " + why);
        T::FileStore::Opt unk = opt();
        unk.ram_avail = []() { return ~uint64_t{0}; };   // a PC where the free memory is not known: no floor check is possible
        T::FileStore blind;
        why.clear();
        CHECK(!blind.open(fr, unk, &why) && why.find("STRATA_ONE_STORE") != std::string::npos && blind.get() == nullptr, "free memory not known and no cap: no store, and the text names the switch: " + why);
        T::FileStore::Opt nil_ram = opt();
        nil_ram.ram_avail = nullptr;
        T::FileStore nil_st;
        why.clear();
        CHECK(!nil_st.open(fr, nil_ram, &why) && why.find("STRATA_ONE_STORE") != std::string::npos && nil_st.get() == nullptr,
              "empty ram_avail and no cap: no store, and the text names the switch: " + why);
        T::FileStore::Opt low = opt();
        low.floor_bytes = 8ull << 30;
        low.ram_avail = []() { return (uint64_t) (8ull << 30); };
        T::FileStore low_st;
        why.clear();
        CHECK(!low_st.open(fr, low, &why) && low_st.get() == nullptr && why.find("the store did not start") != std::string::npos,
              "free memory below floor: no store, and named reason: " + why);
#if defined(__linux__)
        CHECK(open_fd_count() == fds0, "no file descriptor leaks while failed store object stays alive");
#endif
        setenv("STRATA_ONE_STORE", "1", 1);
        CHECK(blind.open(fr, unk, &why) && blind.get() != nullptr, "free memory not known, a cap of 1 GB: the store opens: " + why);
        blind.close();
        unsetenv("STRATA_ONE_STORE");
    }
#if defined(__linux__)
    CHECK(open_fd_count() == fds0, "no file descriptor leaks after open, close and refusals");
#endif
    char cap[64];
    std::snprintf(cap, sizeof cap, "%.17g", (double) (2 * slot) / 1073741824.0);
    setenv("STRATA_ONE_STORE", cap, 1);
    T::FileStore two;
    CHECK(two.open(fr, opt(), &why), "the store of 2 slots opens: " + why);
    if (two.get() == nullptr) return 1;
    CHECK(two.get()->slots_max() == 2, "STRATA_ONE_STORE of 2 slots: 2 slots, not " + std::to_string(two.get()->slots_max()));

    CASE = "C";
    const char* lanes[3] = {"1,3000,0.01,0.05,10000,0.001,0", "1,1000000,0.01,0.05,2000,0.001,0", "1,200000,0.001,0.01,100000,0.001,0"};
    std::mt19937 rng(20261214u);
    auto pick = [&rng](int n) { return (int) (rng() % (unsigned) n); };
    long n_card = 0, n_stage = 0, n_lane = 0, n_waves = 0, n_norate = 0, n_visit = 0;
    for (int sc = 0; sc < 60; ++sc) {
        ExpCfg c;
        c.n_layers = kL; c.n_routed = kE; c.n_used = kUsed; c.hidden = 256; c.ff = 256; c.rb_gu = 64; c.rb_dn = 32;
        c.fmt_of_type = [](int t) { return 1000 + t; };
        const int lane = pick(3), ms = pick(4);
        c.rates_ok = pick(6) != 0 && exp_rates(lanes[lane], "0.001", ms, &c.rates);
        Back be_s, be_n;
        be_s.toy = be_n.toy = &toy;
        ExpertSet set_s, set_n;
        CHECK(set_s.init(c, toy.ptr, 1, nullptr, &be_s, &why) && set_n.init(c, toy.ptr, 1, nullptr, &be_n, &why), "the sets: " + why);
        ExpertRunner with(c, set_s, toy.ptr, be_s), without(c, set_n, toy.ptr, be_n);
        CHECK(with.init(&why) && without.init(&why), "the runners: " + why);
        with.set_store(two.get());
        const int share = pick(60);
        std::vector<int> keys;
        std::vector<uint64_t> off;
        for (const auto& r : set_s.layout().rows) if (pick(100) < share) { keys.push_back(r.key); off.push_back(r.body_off); }
        set_s.restore((void*) (uintptr_t) 1000000, keys.data(), off.data(), (int) keys.size());
        set_n.restore((void*) (uintptr_t) 1000000, keys.data(), off.data(), (int) keys.size());
        for (int v = 0; v < 8; ++v, ++n_visit) {
            const int il = pick(kL), n_tok = 1 + pick(4), n = n_tok * kUsed;
            std::vector<int32_t> ids((size_t) n);
            for (auto& id : ids) id = pick(kE);
            std::vector<float> x((size_t) n_tok * 256), wt((size_t) n_tok * kUsed, 0.5f), parts((size_t) n * 256);
            std::vector<int32_t> dev((size_t) n);
            be_s.il = be_n.il = il;
            be_s.routes = be_n.routes = ids;
            be_s.uses.clear(); be_n.uses.clear();
            be_s.dev_calls = be_s.lane_calls = 0;
            why.clear();
            CHECK(with.run(il, n_tok, x.data(), dev.data(), wt.data(), parts.data(), &why), "visit " + std::to_string(n_visit) + " with the store: " + why);
            CHECK(two.get()->pins_now() == 0, "visit " + std::to_string(n_visit) + ": a pin stays in the store");
            std::sort(be_s.uses.begin(), be_s.uses.end());
            bool norate_cold = false;
            for (const Use& u : be_s.uses) {
                n_card += u.kind == 0; n_stage += u.kind == 1; n_lane += u.kind == 2;
                if (u.kind == 0) continue;
                norate_cold = norate_cold || !c.rates_ok;
                CHECK(!u.from_view, "visit " + std::to_string(n_visit) + ": expert " + std::to_string(u.expert) + " comes from the view, not from a store slot");
                for (int r = 0; r < 3; ++r) CHECK(u.m[r] == toy.file_body(il, r, u.expert), "visit " + std::to_string(n_visit) + ": the bytes of expert " + std::to_string(u.expert) + " are not the file bytes");
            }
            n_waves += be_s.dev_calls > 1 || be_s.lane_calls > 1;
            n_norate += norate_cold;
            CASE = "D";
            CHECK(without.run(il, n_tok, x.data(), dev.data(), wt.data(), parts.data(), &why), "visit " + std::to_string(n_visit) + " with no store: " + why);
            std::sort(be_n.uses.begin(), be_n.uses.end());
            bool same = be_n.uses.size() == be_s.uses.size();
            for (size_t i = 0; same && i < be_n.uses.size(); ++i) {
                const Use &a = be_s.uses[i], &b = be_n.uses[i];
                same = a.expert == b.expert && a.kind == b.kind && a.addr == b.addr && a.entries == b.entries && a.m[0] == b.m[0] && a.m[1] == b.m[1] && a.m[2] == b.m[2];
                if (b.kind != 0) same = same && b.from_view;   // with no store the body is the mapped view
            }
            CHECK(same, "visit " + std::to_string(n_visit) + ": the ways with the store differ from the ways with no store");
            CASE = "C";
        }
    }
    const auto& st = two.get()->stats();
    CHECK(st.misses.load() > 0 && st.bytes_read.load() > 0 && st.evictions.load() > 0 && st.fails.load() == 0, "misses, bytes_read and evictions above 0, no failed read");
    CHECK(n_card > 0 && n_stage > 0 && n_lane > 0 && n_waves > 0 && n_norate > 0, "the visits have card, stage and processor bodies, more than one wave and cold bodies with no valid rates");
    std::printf("Q-STORE C/D: %ld visits: card %ld stage %ld processor %ld; visits with 2 or more waves %ld; visits with cold bodies and no valid rates %ld; misses %lld bytes_read %lld evictions %lld\n",
                n_visit, n_card, n_stage, n_lane, n_waves, n_norate, (long long) st.misses.load(), (long long) st.bytes_read.load(), (long long) st.evictions.load());

    CASE = "E";
    std::FILE* f = std::tmpfile();
    strata_one_state_emit(f);
    std::rewind(f);
    std::string line;
    for (int ch = std::fgetc(f); ch != EOF; ch = std::fgetc(f)) line.push_back((char) ch);
    std::fclose(f);
    CHECK(line.find("\"store\":{\"via\":\"one\"") != std::string::npos, "STATE has the group store with via one: " + line);
    CHECK(line.find("\"misses\":\"" + std::to_string((long long) st.misses.load()) + "\"") != std::string::npos && line.find("\"bytes_read\":") != std::string::npos, "STATE has misses and bytes_read: " + line);

    if (bad != 0) { std::printf("FAIL Q-STORE: %d checks failed\n", bad); return 1; }
    std::printf("storetest OK (A B C D E)\n");
    return 0;
}
CPP

build() { nice -n 19 g++ $F $3 -DQSTORE_HDR="\"$1\"" "$O/storetest.cpp" -o "$2" 2> "$O/build.err"; }   # $1 = the header, $2 = the output, $3 = the include flags
build "$SRC" "$O/storetest" "$INC" || { head -30 "$O/build.err"; fail "the test does not build"; }
mkdir -p "$O/tmp"
"$O/storetest" "$O/tmp" > "$O/run.txt" 2>&1 || { grep -v '^\[' "$O/run.txt" | head -20; fail "the test did not pass"; }
grep '^Q-STORE\|^storetest' "$O/run.txt"

# ---- M: a header whose SOURCE does not read the store must fail case C ----------------------------------------------------------------------------------------------------------------
M="$O/mirror"; mkdir -p "$M/src/qwen4"
for e in "$S"/src/*; do [ "$(basename "$e")" = qwen4 ] || ln -s "$e" "$M/src/$(basename "$e")"; done
for e in "$S"/src/qwen4/*; do [ "$(basename "$e")" = qwen4_family_exp.hpp ] || ln -s "$e" "$M/src/qwen4/$(basename "$e")"; done
sed 's/out->stored = store_ != nullptr;/out->stored = false;/' "$SRC" > "$M/src/qwen4/qwen4_family_exp.hpp"
cmp -s "$SRC" "$M/src/qwen4/qwen4_family_exp.hpp" && fail "M: the text to change is not in the header"
build "$M/src/qwen4/qwen4_family_exp.hpp" "$O/mut" "-I $M/src/one -I $M/src -I $M/src/qwen4 -I $S/include" || { head -20 "$O/build.err"; fail "M: the changed header does not build"; }
rm -rf "$O/tmp"; mkdir -p "$O/tmp"
"$O/mut" "$O/tmp" > "$O/mut.txt" 2>&1 && fail "M: the test passed with no store read in SOURCE"
grep -q 'comes from the view, not from a store slot' "$O/mut.txt" || { grep '^FAIL' "$O/mut.txt" | head -5; fail "M: the test failed, but not in the check of the view"; }
echo "Q-STORE M: a SOURCE with no store read is caught"
echo "PASS Q-STORE"
