#!/usr/bin/env bash
# engine/tests/one/e4/SLOTS.sh - unit U2A SLOTS (desk/qwen4/plan/rulings/CORE-REDESIGN-14dec.md sections 4.3, 4.4, 4.7 and 10.4; ruling
# ESC-EVE-14dec.md section 6). ASD-STE100.
# engine/src/one/opt/one_pxc.hpp: the ask record, the PULL of the host jobs into fixed host slots, the open-visit rule of the code-1 slots.
# engine/src/one/core/one_mover.hpp: each publish and restore_publish drops the card slots of the layers that it writes.
# Done-test: this script prints "PASS SLOTS" and exits 0. It needs g++ and python3 in WSL or Linux. No CUDA, no card, no box.
# What it does:
#   A  the header builds alone with warnings as errors.
#   B  host run of the same ONE_PXC_HD functions that the kernels run (the card blocks are host threads; the card memory is host memory):
#      driver A asks the host jobs; the pull waits for the host and for each matrix flag; 2 host jobs go into the fixed host slots while the
#      directory holds code-1 keys, with 0 evictions; a bad read fails; a bad count n_pull (negative, or past the host slots) fails with no copy and
#      no wait; no job asked (or n_ask < 0) does not wait for the host; a visit that asks nothing does not move asked (the host is not woken) and the
#      next visit that asks is served; an open visit keeps its slots; a publish of the real mover::Mover drops the slots of the written layers and
#      leaves no table entry on a free slot.
#   M  mutations of a copy of one_pxc.hpp or one_mover.hpp: each must make case B fail in the named check.
set -u
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
E=$(cd "$D/../../.." && pwd)
T=$(mktemp -d /tmp/slots-u2a.XXXXXX)
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL SLOTS: $*"; exit 1; }
CXX="nice -n 19 g++ -std=c++17 -pthread -Wall -Wextra -Werror"
INC="-I $E/src -I $E/include"

# ---- A. the header alone ----------------------------------------------------------------------------------------------------------------
printf '#include "one/opt/one_pxc.hpp"\n#include "one/opt/one_pxc.hpp"\nint main() { return 0; }\n' > "$T/alone.cpp"
$CXX -fsyntax-only $INC "$T/alone.cpp" 2> "$T/alone.err" || { head -20 "$T/alone.err"; fail "A one_pxc.hpp does not build alone"; }
echo "SLOTS A: the header builds alone"

# ---- B. the behaviour -----------------------------------------------------------------------------------------------------------------------
cat > "$T/slots.cpp" <<'CPP'
#include "one/opt/one_pxc.hpp"
#include "one/core/one_mover.hpp"
#include "one/core/one_stage_ring.hpp"
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace P = one_pxc;
namespace M = strata::one::mover;
static int n_bad = 0;
static void on_segv(int) {   // a pull that reads a source address 0 (case 4f) must fail the test with a line, not with a bare signal
    static const char m[] = "FAIL SLOTS B: a null host source was read (SIGSEGV)\n";
    const ssize_t w = write(1, m, sizeof m - 1);
    (void) w;
    _exit(1);
}
#define CHK(c, msg) do { if (!(c)) { std::printf("FAIL SLOTS B: %s (line %d)\n", msg, __LINE__); std::fflush(stdout); ++n_bad; } } while (0)

constexpr int NL = 3, NE = 8, NKEYS = NL * NE;
static const P::Mats kM = {{0, 5120, 9472}, {5000, 4096, 7001}};          // 3 matrices of one body, 16 B aligned
static const uint64_t SB = one_stage::slot_bytes(9472 + 7001, 0);          // one slot: pad256 of the body (the core rule)
struct Ent { uint64_t body_off; uint32_t tier; };                           // tier 0 = card, 1 = pinned arena, 2 = a host job
static const int32_t kRows[NE] = {3, 2, 1, 1, 1, 5, 7, 1};

static uint8_t pat(int key, uint64_t i) { return static_cast<uint8_t>(key * 37 + i * 11 + (i >> 8)); }

// ---- the card of the test: the arena (all code-1 bodies), then the code-1 slots; the layer tables; the directory
struct Card {
    int ns;
    std::vector<uint8_t> mem;
    Ent tab[NL][NE] = {};
    Ent* tabs[NL];
    std::vector<uint64_t> dir;
    std::vector<uint32_t> body;
    P::View v;
    explicit Card(int nslots) : ns(nslots), mem((NKEYS + static_cast<size_t>(nslots)) * SB, 0), dir((P::dir_bytes(NKEYS, nslots) + 7) / 8, 0), body(NKEYS, static_cast<uint32_t>(SB)) {
        for (int il = 0; il < NL; ++il) tabs[il] = tab[il];
        for (int k = 0; k < NKEYS; ++k) {
            for (uint64_t i = 0; i < SB; ++i) mem[static_cast<size_t>(k) * SB + i] = pat(k, i);
            tab[k / NE][k % NE] = Ent{static_cast<uint64_t>(k) * SB, 0};
        }
        for (int e : {0, 1, 3, 4}) tab[0][e].tier = 1;
        for (int e : {5, 6}) tab[0][e].tier = 2;
        for (int e : {2, 3}) tab[1][e].tier = 1;
        for (int e : {0, 1}) tab[2][e].tier = 1;
        v = P::view_at(dir.data(), NKEYS, nslots);
        v.body_b = body.data();
        std::memset(v.slot_of, 0xFF, NKEYS * 4);
        std::memset(v.tag, 0xFF, static_cast<size_t>(nslots) * 4);
    }
    uint8_t* base() { return mem.data(); }
    uint64_t off0() const { return static_cast<uint64_t>(NKEYS) * SB; }
    // step a (and for code 1 also d and e): plan, copy, commit
    int visit(int il, std::vector<int32_t> act, P::Ask* ask, int form = 0) {
        const int nj = P::plan_call(v, tabs, il, NE, act.data(), static_cast<int>(act.size()), 1u, ns, SB, form, ask, 2u, kRows);
        P::copy_part(base(), v, off0(), SB, 0, 1, 0, 1);
        P::commit(v, tabs, NE, off0(), SB);
        return nj;
    }
    // no code-1 entry points at bytes of another body
    bool entries_ok() {
        for (int k = 0; k < NKEYS; ++k) {
            const Ent& x = tab[k / NE][k % NE];
            if (x.tier == 1 && std::memcmp(base() + x.body_off, base() + static_cast<size_t>(k) * SB, SB) != 0) return false;
        }
        return true;
    }
    bool layer_free(int il) const {
        for (int s = 0; s < ns; ++s) if (v.tag[s] >= 0 && v.tag[s] / NE == il) return false;
        return true;
    }
};

// ---- the PULL: each block of the kernel is one host thread
static std::vector<std::thread> start_pull(P::Ask* a, uint32_t* dflag, uint8_t* slot0, const P::Mats* m, int nhost, int nparts, std::atomic<int>* ended = nullptr) {
    std::vector<std::thread> ts;
    for (int p = 0; p < nparts; ++p)
        ts.emplace_back([=] {
            P::PullShared sh;
            P::pull_part(a, dflag, &sh, slot0, SB, *m, nhost, p, nparts, 0, 1);
            if (ended != nullptr) ++*ended;   // this part returned
        });
    return ts;
}
static void join(std::vector<std::thread>& ts) { for (auto& t : ts) t.join(); }
static void nap_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }
static bool mats_equal(const uint8_t* a, const uint8_t* b) {
    for (int r = 0; r < 3; ++r) if (std::memcmp(a + kM.off[r], b + kM.off[r], kM.bytes[r]) != 0) return false;
    return true;
}

// ---- the toy family of the mover: publish evicts to tier 2 (body_off 0xAAAA) or moves; restore_publish puts a key on the card
static Card* g_card = nullptr;
static strata_fam_expert_row g_rows[NKEYS];
static void t_sync(strata_family*) {}
static int t_reload(strata_family*, int, uint64_t, uint32_t) { return 1; }
static void t_publish(strata_family*, const int* ev, int n_ev, const int* mk, const uint64_t* mo, int n_mv) {
    for (int i = 0; i < n_ev; ++i) g_card->tab[ev[i] / NE][ev[i] % NE] = Ent{0xAAAAu, 2};
    for (int i = 0; i < n_mv; ++i) g_card->tab[mk[i] / NE][mk[i] % NE].body_off = mo[i];
}
static void t_restore(strata_family*, const int* key, const uint64_t* off, int n) {
    for (int i = 0; i < n; ++i) g_card->tab[key[i] / NE][key[i] % NE] = Ent{off[i], 0};
}
static const strata_fam_expert_row* t_experts(strata_family*, int* n, strata_fam_expert_copy* c) {
    c->sync = t_sync; c->d2d_swap = nullptr; c->h2d_reload = t_reload; c->publish = t_publish; c->restore_publish = t_restore;
    *n = NKEYS;
    return g_rows;
}
// the body of one_pxc::Stage::on_publish (one_pxc.cuh): the same two core calls, not launched on a card
static void stage_drop(void* ctx, const int* keys, int n) {
    Card* c = static_cast<Card*>(ctx);
    (void) P::restore_all(c->v, c->tabs, NE, c->ns, P::layer_mask(keys, n, NE));
}

int main() {
    // ---- 1. driver A: the card stages code 1 and asks the host jobs
    Card c(4);
    P::Ask a = {};
    CHK(c.visit(0, {0, 1}, nullptr) == 2, "2 code-1 misses are staged");
    CHK(c.v.open[1] == 0u, "a call with no ask opens no visit");
    CHK(c.visit(0, {0, 1, 5, 6, 7}, &a) == 0, "the 2 code-1 bodies are hits");
    CHK(a.n_ask == 2 && a.ask_key[0] == 5 && a.ask_key[1] == 6 && a.ask_rows[0] == 5 && a.ask_rows[1] == 7, "the card asks the 2 host jobs with their rows");
    CHK(a.asked == *c.v.clock && a.asked != 0u, "asked = the visit number");
    CHK(c.v.open[0] == a.asked && c.v.open[1] == 1u, "step a opens the visit");

    // ---- 2. 2 host jobs with ready flags and no arena offset go into the fixed host slots; 0 evictions
    const one_stage::Plan hp = one_stage::fixed_plan(2, 9472 + 7001, 0);
    std::vector<uint8_t> hs(hp.bytes() + SB, 0xEE);                        // 2 host slots and one guard slot
    std::vector<uint8_t> src(3 * SB);
    for (uint64_t i = 0; i < src.size(); ++i) src[i] = pat(100 + static_cast<int>(i / SB), i % SB);
    std::vector<uint32_t> dflag(P::kPullWords, 0);
    int32_t tags[4]; uint32_t stamps[4];
    std::memcpy(tags, c.v.tag, sizeof tags); std::memcpy(stamps, c.v.stamp, sizeof stamps);
    const Ent e5 = c.tab[0][5], e6 = c.tab[0][6];
    auto ts = start_pull(&a, dflag.data(), hs.data(), &kM, 2, 3);
    nap_ms(20);
    CHK(P::flag_get(&a.done) != a.asked && hs[0] == 0xEE, "the pull waits for the sources of the host");
    a.n_pull = 2;
    for (int i = 0; i < 2; ++i) a.src[i] = reinterpret_cast<uint64_t>(src.data() + static_cast<size_t>(i) * SB);
    P::flag_set(&a.seq, a.asked);
    for (int i = 0; i < 2; ++i)
        for (int r = 0; r < 3; ++r) if (!(i == 1 && r == 2)) P::flag_set(&a.ready[i][r], a.asked);
    nap_ms(30);
    CHK(P::flag_get(&a.done) != a.asked, "the pull waits for the ready flag of each matrix");
    CHK(hs[SB + kM.off[2]] == 0xEE, "a matrix is not copied before its flag");
    P::flag_set(&a.ready[1][2], a.asked);
    join(ts);
    CHK(a.done == a.asked && a.failed != a.asked, "the pull ends with done and no fault");
    CHK(mats_equal(hs.data(), src.data()) && mats_equal(hs.data() + SB, src.data() + SB), "host job i lands in host slot i, exact bytes");
    {
        bool clean = true;
        for (uint64_t i = 0; i < hs.size(); ++i) {
            const uint64_t o = i % SB;
            bool in = false;
            for (int r = 0; r < 3; ++r) in = in || (i < 2 * SB && o >= kM.off[r] && o < kM.off[r] + kM.bytes[r]);
            if (!in && hs[i] != 0xEE) clean = false;
        }
        CHK(clean, "the pull writes no byte outside the matrices");
    }
    CHK(c.v.cnt[P::C_EVICT] == 0, "0 evictions in the code-1 slots");
    CHK(std::memcmp(tags, c.v.tag, sizeof tags) == 0 && std::memcmp(stamps, c.v.stamp, sizeof stamps) == 0, "the directory holds the same code-1 keys");
    CHK(c.tab[0][5].body_off == e5.body_off && c.tab[0][6].body_off == e6.body_off, "no commit for a host job: the table entry stays");
    CHK(c.entries_ok(), "no entry on a wrong body after the pull");
    P::visit_close(c.v);
    CHK(c.v.open[0] == 0u && c.v.open[1] == 0u, "step f closes the visit");

    // ---- 3. a bad read: the job is not copied and the visit fails
    CHK(c.visit(0, {5, 6}, &a) == 0 && a.n_ask == 2, "the second host visit");
    std::memset(hs.data(), 0x11, 2 * SB);
    a.n_pull = 2;
    P::flag_set(&a.bad[1], a.asked);
    for (int r = 0; r < 3; ++r) P::flag_set(&a.ready[0][r], a.asked);
    P::flag_set(&a.seq, a.asked);
    ts = start_pull(&a, dflag.data(), hs.data(), &kM, 2, 3);
    join(ts);
    CHK(a.done == a.asked && a.failed == a.asked, "a bad read fails the visit");
    CHK(mats_equal(hs.data(), src.data()) && hs[SB] == 0x11 && hs[SB + kM.off[2]] == 0x11, "a bad read copies no byte of its job");
    P::visit_close(c.v);

    // ---- 4. a bad count n_pull from the host (review S2-B2): past the host slots, or negative. The visit fails, no job is copied and no flag is waited for.
    // The first fixture of this case set the flags of 3 jobs and read only the guard slot (hs[2 * SB]): a pull that failed and then copied the slots 0 and 1,
    // or waited for them, passed it, and a negative count was not tried. Here the host sets no flag, or all flags, and no byte of hs may change.
    std::atomic<int> ended{0};
    auto ends_alone = [&ended](int nparts) {   // each part returns in a bound for a loaded PC; a pull that waits for the host runs to the end of it
        for (int t = 0; t < 1500 && ended.load() < nparts; ++t) nap_ms(1);
        return ended.load() == nparts;
    };
    auto free_pull = [&a] {   // free the threads of a pull that waits for the host (a broken pull)
        a.n_pull = 0;
        for (int i = 0; i < P::kMaxJobs; ++i) for (int r = 0; r < 3; ++r) P::flag_set(&a.ready[i][r], a.asked);
        P::flag_set(&a.seq, a.asked);
    };
    auto bad_count = [&](int32_t npull, bool flags, const char* what) {
        const std::string w = what;
        CHK(c.visit(0, {5, 6}, &a) == 0, "a host visit for a bad count");
        std::memset(hs.data(), 0xEE, hs.size());
        a.n_pull = npull;
        for (int i = 0; i < 3; ++i) a.src[i] = reinterpret_cast<uint64_t>(src.data() + static_cast<size_t>(i) * SB);
        for (int i = 0; flags && i < 3; ++i) for (int r = 0; r < 3; ++r) P::flag_set(&a.ready[i][r], a.asked);
        P::flag_set(&a.seq, a.asked);
        ended = 0;
        ts = start_pull(&a, dflag.data(), hs.data(), &kM, 2, 3, &ended);
        const bool e = ends_alone(3);
        if (!e) free_pull();
        join(ts);
        CHK(e, (w + ": the pull ends with no host flag").c_str());
        CHK(a.failed == a.asked && a.done == a.asked, (w + ": the visit fails (failed and done)").c_str());
        bool clean = true;
        for (uint8_t b : hs) clean = clean && b == 0xEE;
        CHK(clean, (w + ": no byte of a host slot is written").c_str());
        P::visit_close(c.v);
    };
    bad_count(3, false, "n_pull past the slots, no flag");
    bad_count(3, true, "n_pull past the slots, all flags");
    bad_count(-5, false, "n_pull negative, no flag");
    bad_count(INT32_MIN, true, "n_pull INT32_MIN, all flags");
    CHK(c.visit(0, {5}, &a) == 0, "a fourth host visit");
    std::memset(hs.data(), 0xEE, hs.size());
    static const P::Mats big = {{0, 5120, SB - 16}, {5000, 4096, 32}};
    a.n_pull = 1;
    for (int r = 0; r < 3; ++r) P::flag_set(&a.ready[0][r], a.asked);
    P::flag_set(&a.seq, a.asked);
    ts = start_pull(&a, dflag.data(), hs.data(), &big, 2, 2);
    join(ts);
    CHK(a.failed == a.asked && hs[SB] == 0xEE, "a matrix past its slot fails and writes nothing there");
    P::visit_close(c.v);

    // ---- 4b. too many asked (n_ask < 0), then no job asked: the host is not waited for (the test host never writes seq for these visits). The visit with
    // n_ask < 0 comes first: seq of the host is then older than asked, so a pull that waits for seq in a visit with no job does not end.
    CHK(c.visit(0, {5}, &a) == 0 && a.n_ask == 1, "a visit with one host job");
    a.n_ask = -1;                                                           // the card writes -1 when more than kMaxJobs bodies are asked (4d makes the real case)
    ended = 0;
    ts = start_pull(&a, dflag.data(), hs.data(), &kM, 2, 3, &ended);
    const bool y = ends_alone(3);
    if (!y) free_pull();
    join(ts);
    CHK(y && a.failed == a.asked, "n_ask < 0 fails the visit and the host is not waited for");
    P::visit_close(c.v);
    {   // review S2-B1: a visit that asks nothing does not write asked. The host is woken by asked only; no PULL waits for a visit with no job, so the next visit
        // would write the one Ask under the number of this visit (the probe of the review: the host read asked 1, then n_ask 2).
        const uint32_t asked0 = a.asked, failed0 = a.failed;
        CHK(c.visit(0, {0, 1}, &a) == 0 && a.n_ask == 0, "a visit with no host job asks nothing");
        CHK(a.asked == asked0 && a.asked != *c.v.clock, "no job asked: asked keeps its number and the host is not woken");
        std::memset(hs.data(), 0xEE, hs.size());
        ended = 0;
        ts = start_pull(&a, dflag.data(), hs.data(), &kM, 2, 3, &ended);
        const bool z = ends_alone(3);
        if (!z) free_pull();
        join(ts);
        CHK(z && a.failed == failed0, "no job asked: the pull ends with no host flag and no fault");
        CHK(hs[0] == 0xEE && hs[SB] == 0xEE, "no job asked: the pull writes no byte");
        P::visit_close(c.v);
    }

    // ---- 4c. back to back on the one Ask: a visit that asks nothing, then a visit that asks, then the host serves the second
    {
        const uint32_t asked0 = a.asked;                                   // the number that a polling host holds
        CHK(c.visit(0, {0, 1}, &a) == 0 && a.n_ask == 0 && a.asked == asked0, "back to back: visit 1 asks nothing and does not move asked");
        ended = 0;
        ts = start_pull(&a, dflag.data(), hs.data(), &kM, 2, 3, &ended);
        const bool e1 = ends_alone(3);
        if (!e1) free_pull();
        join(ts);
        CHK(e1, "back to back: the pull of visit 1 ends without the host");
        P::visit_close(c.v);
        CHK(c.visit(0, {5, 6}, &a) == 0 && a.n_ask == 2 && a.ask_key[0] == 5 && a.ask_key[1] == 6, "back to back: visit 2 asks 2 jobs");
        CHK(a.asked == *c.v.clock && a.asked != asked0, "back to back: visit 2 writes its own number after the list");
        std::memset(hs.data(), 0xEE, hs.size());
        a.n_pull = 2;
        for (int i = 0; i < 2; ++i) a.src[i] = reinterpret_cast<uint64_t>(src.data() + static_cast<size_t>(i) * SB);
        for (int i = 0; i < 2; ++i) for (int r = 0; r < 3; ++r) P::flag_set(&a.ready[i][r], a.asked);
        P::flag_set(&a.seq, a.asked);
        ts = start_pull(&a, dflag.data(), hs.data(), &kM, 2, 3);
        join(ts);
        CHK(a.done == a.asked && a.failed != a.asked && mats_equal(hs.data(), src.data()) && mats_equal(hs.data() + SB, src.data() + SB),
            "back to back: visit 2 is served, exact bytes");
        P::visit_close(c.v);
    }

    // ---- 4d. more than kMaxJobs host bodies in one call: n_ask = -1 and asked are written (the host and the card both see the failure) and the pull sets
    // failed without the host
    {
        constexpr int NE2 = P::kMaxJobs + 1;
        std::vector<Ent> t2(NE2, Ent{0, 2});
        Ent* tabs2[1] = {t2.data()};
        std::vector<uint64_t> dir2((P::dir_bytes(NE2, 1) + 7) / 8, 0);
        std::vector<uint32_t> body2(NE2, 256);
        P::View v2 = P::view_at(dir2.data(), NE2, 1);
        v2.body_b = body2.data();
        std::vector<int32_t> act2(NE2);
        for (int i = 0; i < NE2; ++i) act2[static_cast<size_t>(i)] = i;
        P::Ask q2 = {};
        CHK(P::plan_call(v2, tabs2, 0, NE2, act2.data(), NE2, 1u, 1, 256, 0, &q2, 2u, nullptr) == 0, "too many host bodies: no code-1 job");
        CHK(q2.n_ask == -1 && q2.asked == *v2.clock && q2.asked != 0u, "too many host bodies: n_ask = -1 and asked is written (the host sees the failure)");
        CHK(q2.ask_key[P::kMaxJobs - 1] == P::kMaxJobs - 1 && q2.ask_rows[0] == 1, "too many host bodies: the first kMaxJobs of the list are written, 1 row each");
        std::vector<uint32_t> dflag2(P::kPullWords, 0);
        ended = 0;
        ts = start_pull(&q2, dflag2.data(), hs.data(), &kM, 2, 3, &ended);
        const bool f = ends_alone(3);
        if (!f) { q2.n_pull = 0; P::flag_set(&q2.seq, q2.asked); }
        join(ts);
        CHK(f && q2.failed == q2.asked, "too many host bodies: the pull fails the visit and does not wait for the host");
    }

    // ---- 4e. a close with no open visit keeps the count at 0; a call with no rows array asks 1 row for each body (the 2 mutants of the review that lived)
    P::visit_close(c.v);
    CHK(c.v.open[1] == 0u && c.v.open[0] == 0u, "a close with no open visit keeps the count at 0");
    {
        P::Ask r2 = {};
        const std::vector<int32_t> act = {5, 6};
        (void) P::plan_call(c.v, c.tabs, 0, NE, act.data(), 2, 1u, c.ns, SB, 0, &r2, 2u, nullptr);
        CHK(r2.n_ask == 2 && r2.ask_rows[0] == 1 && r2.ask_rows[1] == 1, "no rows array: each asked body has 1 row");
        P::visit_close(c.v);
    }

    // ---- 4f. a matrix whose off + bytes wraps past 2^64, and a source address 0 (review S2-S2): the visit fails and nothing is read or written there
    {
        std::signal(SIGSEGV, on_segv);
        std::vector<uint8_t> gb(64 + hp.bytes(), 0xEE);                   // 64 guard bytes before the host slots
        std::vector<uint8_t> sb(64 + SB, 0x55);                            // the source, with 64 readable bytes before it
        static const P::Mats wrap = {{UINT64_MAX - 7, 0, 0}, {8, 0, 0}};   // matrix 0: off + bytes = 2^64, which wraps to 0
        CHK(c.visit(0, {5}, &a) == 0, "a host visit for a wrapped matrix");
        a.n_pull = 1;
        a.src[0] = reinterpret_cast<uint64_t>(sb.data() + 64);
        for (int r = 0; r < 3; ++r) P::flag_set(&a.ready[0][r], a.asked);
        P::flag_set(&a.seq, a.asked);
        ts = start_pull(&a, dflag.data(), gb.data() + 64, &wrap, 2, 1);
        join(ts);
        bool guard = true;
        for (size_t i = 0; i < 64; ++i) guard = guard && gb[i] == 0xEE;
        CHK(a.failed == a.asked && guard, "a matrix with off + bytes wrapping past 2^64 fails and writes nothing");
        P::visit_close(c.v);
        CHK(c.visit(0, {5}, &a) == 0, "a host visit for a null source");
        a.n_pull = 1;
        a.src[0] = 0;
        for (int r = 0; r < 3; ++r) P::flag_set(&a.ready[0][r], a.asked);
        P::flag_set(&a.seq, a.asked);
        ts = start_pull(&a, dflag.data(), hs.data(), &kM, 2, 1);
        join(ts);
        CHK(a.failed == a.asked, "a source address 0 fails the visit and is not read");
        P::visit_close(c.v);
    }

    // ---- 5. the open-visit rule of the code-1 slots, both victim rules (lru and the e2p clock)
    for (int form = 0; form <= 1; ++form) {
        Card d(2);
        P::Ask q = {};
        CHK(d.visit(0, {0, 1}, &q, form) == 2, "visit 1 takes both slots and stays open");
        CHK(d.visit(1, {2}, nullptr, form) == 0 && d.v.cnt[P::C_SKIP] == 1, "a slot of an open visit is never a victim");
        CHK(d.tab[1][2].body_off == static_cast<uint64_t>(NE + 2) * SB && d.entries_ok(), "the skipped body stays in the arena");
        CHK(d.visit(1, {3}, &q, form) == 0, "visit 2 opens while visit 1 is open: no victim for it");
        P::visit_close(d.v);                                               // visit 1 ends first; visit 2 is open
        CHK(d.v.open[0] != 0u && d.visit(1, {2}, nullptr, form) == 0, "with one open visit left the slots stay");
        P::visit_close(d.v);
        CHK(d.v.open[0] == 0u && d.visit(1, {2}, nullptr, form) == 1 && d.v.cnt[P::C_EVICT] == 1, "after the last close the victim rule is the parent rule");
        CHK(d.entries_ok(), "no entry on a wrong body after the open-visit cases");
    }

    // ---- 6. the drop at each table publish of the mover
    Card f(4);
    g_card = &f;
    for (int k = 0; k < NKEYS; ++k) g_rows[k] = strata_fam_expert_row{k, static_cast<uint64_t>(k) * SB, static_cast<uint32_t>(SB), 0, 0};
    strata_family fam = {};
    fam.experts = t_experts;
    M::Mover mv;
    CHK(mv.bind(&fam, nullptr, 0) == 0, "the toy family binds");
    mv.stage_drop = stage_drop;
    mv.stage_ctx = &f;
    CHK(f.visit(0, {0, 1}, nullptr) == 2 && f.visit(1, {2}, nullptr) == 1, "3 code-1 bodies in the slots");
    mv.publish({0}, {});                                                    // the pool evicts key (0,0)
    CHK(f.layer_free(0), "publish: the slots of the written layer 0 are free");
    CHK(f.tab[0][0].body_off == 0xAAAAu && f.tab[0][0].tier == 2, "the entry that the family wrote is not overwritten");
    CHK(f.tab[0][1].body_off == SB, "the other staged entry of layer 0 gets its arena offset back");
    CHK(!f.layer_free(1) && f.tab[1][2].body_off >= f.off0(), "a layer that the publish did not write keeps its slot");
    CHK(f.visit(0, {3, 4}, nullptr) == 2 && f.entries_ok(), "no entry points at a slot that holds another body");
    CHK(f.visit(2, {0}, nullptr) == 1 && !f.layer_free(2), "layer 2 takes a slot");
    mv.publish({}, {{2 * NE + 7, 0x99u}});                                  // a moved key: its layer is written too
    CHK(f.layer_free(2) && f.tab[2][7].body_off == 0x99u && f.entries_ok(), "a moved key drops the slots of its layer");
    mv.restore_publish({{NE + 2, 0x7700u}});                                // the pool takes key (1,2) back onto the card
    CHK(f.layer_free(1) && f.tab[1][2].body_off == 0x7700u && f.tab[1][2].tier == 0, "restore_publish: the slots of its layer are free and its entry is the card address");
    CHK(f.entries_ok(), "no entry on a wrong body at the end");

    // ---- 7. the copy of one range: each byte one time, any part and thread count, aligned or not
    for (int shift = 0; shift <= 3; ++shift) {
        std::vector<uint8_t> in(20000), out(20000, 0xEE);
        for (size_t i = 0; i < in.size(); ++i) in[i] = pat(7, i);
        for (int part = 0; part < 3; ++part)
            for (int tid = 0; tid < 4; ++tid) P::copy_range(out.data() + 16 + shift, in.data() + 16, 9001, part, 3, tid, 4);
        CHK(std::memcmp(out.data() + 16 + shift, in.data() + 16, 9001) == 0, "copy_range copies each byte");
        CHK(out[15 + shift] == 0xEE && out[16 + shift + 9001] == 0xEE, "copy_range copies no byte outside");
    }
    if (n_bad == 0) std::printf("SLOTS B: ask, pull, open visit, drop at publish: OK\n");
    return n_bad ? 1 : 0;
}
CPP
$CXX $INC "$T/slots.cpp" -o "$T/slots" 2> "$T/slots.err" || { grep -m8 -E 'error|Error' "$T/slots.err"; fail "B the test program does not build"; }
timeout 60 "$T/slots" > "$T/slots.out" 2>&1; rc=$?
cat "$T/slots.out"
[ "$rc" = 0 ] || fail "B rc=$rc"

# ---- M. mutations: each must make case B fail in the named check ------------------------------------------------------------------------
mutate() {   # $1 name  $2 header (opt/one_pxc.hpp or core/one_mover.hpp)  $3 old text  $4 new text  $5 a word of the check that must fail
    local m="$T/mut-$1"
    mkdir -p "$m/one/core" "$m/one/opt"
    ln -s "$E"/src/one/core/* "$m/one/core/"   # one process for all the links
    ln -s "$E"/src/one/opt/* "$m/one/opt/"
    rm "$m/one/$2"
    python3 -I - "$E/src/one/$2" "$m/one/$2" "$3" "$4" <<'PY' || fail "M $1: the text to change is not there one time"
import sys
src, dst, old, new = sys.argv[1:5]
t = open(src, encoding="utf-8").read()
if t.count(old) != 1:
    sys.exit(1)
open(dst, "w", encoding="utf-8").write(t.replace(old, new))
PY
    $CXX -I "$m" $INC "$T/slots.cpp" -o "$m/slots" 2> "$m/build.err" || { head -20 "$m/build.err"; fail "M $1 does not build"; }
    timeout 20 "$m/slots" > "$m/out" 2>&1 && fail "M mutation $1 is not caught"
    grep -q -- "$5" "$m/out" || { cat "$m/out"; fail "M mutation $1 is caught by another check, not '$5'"; }
    echo "SLOTS M: mutation $1 is caught: $(grep -m1 -- "$5" "$m/out")"
}
# At most 2 builds at a time (rule 4 of the common brief); the results print in the order of the calls.
NM=0
mutate_bg() { NM=$((NM + 1)); ( mutate "$@" ) > "$T/res-$NM" 2>&1 & if [ $((NM % 2)) = 0 ]; then wait; fi; }
mutate_bg no-open-guard opt/one_pxc.hpp 'stamp >= open_at' 'stamp > clk' 'open visit'
mutate_bg no-wait opt/one_pxc.hpp 'while (flag_get(&a->ready[i][r]) != seq && flag_get(&a->bad[i]) != seq) nap();' '(void) r;' 'waits for the ready flag'
mutate_bg bad-copied opt/one_pxc.hpp 'const bool good = flag_get(&a->bad[i]) != seq;' 'const bool good = true;' 'bad read'
mutate_bg slot-bound opt/one_pxc.hpp '|| sh->n > nhost)' '|| sh->n >= nhost)' 'ends with done and no fault'
mutate_bg count-off-by-one opt/one_pxc.hpp '|| sh->n > nhost)' '|| sh->n > nhost + 1)' 'n_pull past the slots'
mutate_bg neg-count-passes opt/one_pxc.hpp 'sh->n < 0 || ' '' 'n_pull negative'
mutate_bg keep-count opt/one_pxc.hpp 'flag_set(&a->failed, sh->seq); sh->n = 0; }' 'flag_set(&a->failed, sh->seq); }' 'n_pull past the slots'
mutate_bg count-no-fault opt/one_pxc.hpp '{ flag_set(&a->failed, sh->seq); sh->n = 0; }' '{ sh->n = 0; }' 'the visit fails (failed and done)'
mutate_bg asked-for-none opt/one_pxc.hpp 'if (na != 0) flag_set(&ask->asked, clk);' 'flag_set(&ask->asked, clk);' 'host is not woken'
mutate_bg no-publish-too-many opt/one_pxc.hpp 'if (na != 0) flag_set(&ask->asked, clk);' 'if (na != 0 && na <= kMaxJobs) flag_set(&ask->asked, clk);' 'too many host bodies'
mutate_bg stale-n-ask opt/one_pxc.hpp 'ask->n_ask = na <= kMaxJobs ? na : -1;' 'if (na != 0) ask->n_ask = na <= kMaxJobs ? na : -1;' 'asks nothing'
mutate_bg close-underflow opt/one_pxc.hpp 'if (v.open[1] != 0u && --v.open[1] == 0u)' 'if (--v.open[1] == 0u)' 'keeps the count at 0'
mutate_bg rows-default opt/one_pxc.hpp 'rows != nullptr ? rows[e] : 1' 'rows != nullptr ? rows[e] : 0' 'no rows array'
mutate_bg wrap-passes opt/one_pxc.hpp 'moff <= slot_bytes - mby' 'moff + mby <= slot_bytes' 'wrapping past'   # E8: the pull reads moff and mby (the matrix of Mats, or the one range of a job with nbytes)
mutate_bg null-source opt/one_pxc.hpp 'sh->src != nullptr && ' '' 'null host source'
mutate_bg no-write-back opt/one_pxc.hpp 'tabs[k / ne][k % ne].body_off = v.arena_off[k];' '(void) tabs;' 'arena offset back'
mutate_bg all-layers opt/one_pxc.hpp ' || ((mask >> (k / ne)) & 1ull) == 0u' ' || mask == 0u' 'did not write keeps its slot'
mutate_bg publish-no-drop core/one_mover.hpp 'if (stage_drop != nullptr) { stage_drop(stage_ctx, evicted.data(), (int) evicted.size()); stage_drop(stage_ctx, mk.data(), (int) mk.size()); }' '' 'slots of the written layer'
mutate_bg drop-after-write core/one_mover.hpp 'if (stage_drop != nullptr) stage_drop(stage_ctx, k.data(), (int) k.size());
        cp.restore_publish(fam, k.data(), o.data(), (int) restored.size());' 'cp.restore_publish(fam, k.data(), o.data(), (int) restored.size());
        if (stage_drop != nullptr) stage_drop(stage_ctx, k.data(), (int) k.size());' 'its entry is the card address'
mutate_bg wait-for-zero opt/one_pxc.hpp 'else if (na > 0) {' 'else {' 'no job asked'
mutate_bg neg-no-fault opt/one_pxc.hpp 'if (na < 0) flag_set(&a->failed, sh->seq);' 'if (na < 0) (void) na;' 'n_ask < 0'
wait
for i in $(seq 1 "$NM"); do cat "$T/res-$i"; done
if grep -q "^FAIL SLOTS" "$T"/res-*; then fail "M a mutation check did not hold"; fi
echo "PASS SLOTS"
