// ink_flow_test.cpp - unit U9 INK-FLOW: the host program of tests/one/e4/INK-FLOW.sh. ASD-STE100. No CUDA, no card.
// Cases:
//   P  the size rule of the prefill stage buffers: one_stage::pf_slot_bytes and pf_tries equal the parent text of ink_hybrid.cuh
//      (pf_stage_size, alloc_pf_stage, alloc_staging at 7236b851), for each max body from 0 to 80 MiB and for each cap of alloc_staging.
//   C  the chunk rule with the cap on the bodies of a chunk: one_stage::chunk(..., max_items) equals the 2 parent loops (the ping-pong
//      path of launch_ink_moe_hybrid with max_e_per_chunk, and t1r1_prefetch with no cap) for random body sizes.
//   V  the visit of the staged chunks through driver B (ink_flow::run, core/one_tier.hpp, slot form BUFFERS) against the parent loop of
//      launch_ink_moe_t1stage and of launch_ink_moe_hybrid, on a fake card. The 2 call logs must be equal, call for call: the head, the
//      bodies (chunk, buffer, index, expert, offset), the tail, the resident call and the compute of each chunk. The fake card is a state
//      machine: a buffer that is written again before its chunk is computed, a compute before the tail, a chunk out of order or a second
//      compute are faults. A fault of the card (the call k gives false) stops the visit with the same text and no later call.
//   N  the no-op port of the core (tier::FlowPortNop) has each call that driver B makes on a port.
// Each fake record copies the real form of the parent: the bodies, the offsets and the buffer rule (ci & 1) of ink_hybrid.cuh:2662-2760 and :2893-2935.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include INKFLOW_HDR
#include "one/core/one_stage_plan.hpp"
#include "one/core/one_stage_ring.hpp"
#include "one/core/one_tier.hpp"

static int bad = 0;
static const char* CASE = "?";
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL INK-FLOW %s: %s (line %d)\n", CASE, msg, __LINE__); ++bad; } } while (0)

// ---- P: the parent text, copied -------------------------------------------------------------------------------------------------------------------------------
static size_t parent_pf_stage_size(size_t max_exp_bytes) {   // ink_hybrid.cuh pf_stage_size
    const size_t align_b = (max_exp_bytes + 255ull) & ~255ull;
    return std::max(align_b, std::min<size_t>(64ull << 20, std::max<size_t>(16 * align_b, 32ull << 20)));
}
static void parent_tries(size_t max_exp_bytes, size_t t[2]) {   // ink_hybrid.cuh alloc_pf_stage
    const size_t align_b = (max_exp_bytes + 255ull) & ~255ull;
    t[0] = parent_pf_stage_size(max_exp_bytes);
    t[1] = std::max(align_b, (size_t) (16ull << 20));
}
static size_t parent_staging(size_t max_exp_bytes, size_t vram_avail) {   // ink_hybrid.cuh alloc_staging
    const size_t align_b = (max_exp_bytes + 255ull) & ~255ull;
    const size_t max_each = (vram_avail - (16ull << 20)) / 2;
    size_t b = std::min<size_t>(64ull << 20, std::min(max_each, std::max<size_t>(16 * align_b, 32ull << 20)));
    return std::max(b, align_b);
}
static const one_stage::PfPolicy kPolicy{32ull << 20, 64ull << 20, 16, 16ull << 20};   // the data row of Inkling2 (ink_hybrid.cuh kPfPolicy)
static void case_p() {
    CASE = "P";
    std::vector<size_t> ms = {0, 1, 255, 256, 257, 4096, 1u << 20, (2u << 20) - 1, 2u << 20, (2u << 20) + 1, 3u << 20, 4u << 20, 5u << 20, 32u << 20, 64u << 20, 80u << 20};
    std::mt19937_64 rng(7);
    for (int i = 0; i < 400; ++i) ms.push_back((size_t) (rng() % (80ull << 20)));
    size_t n_diff_tries = 0;
    for (size_t m : ms) {
        CHECK(one_stage::pf_slot_bytes(m, kPolicy) == parent_pf_stage_size(m), "pf_slot_bytes is the parent pf_stage_size");
        size_t t[2] = {0, 0}, p[2] = {0, 0};
        const int n = one_stage::pf_tries(m, kPolicy, t);
        parent_tries(m, p);
        CHECK(n == 2 && t[0] == p[0] && t[1] == p[1], "pf_tries is the 2 sizes of alloc_pf_stage: the full size, then 16 MiB or one body");
        if (p[0] != p[1]) ++n_diff_tries;
        for (size_t av : {(size_t) (49ull << 20), (size_t) (64ull << 20), (size_t) (100ull << 20), (size_t) (200ull << 20), (size_t) (1ull << 30), (size_t) (16ull << 30)}) {
            const size_t cap = (av - (16ull << 20)) / 2;
            CHECK(one_stage::pf_slot_bytes(m, kPolicy, cap) == parent_staging(m, av), "pf_slot_bytes with the cap is the parent alloc_staging");
        }
    }
    CHECK(n_diff_tries > 100, "the sweep holds many cases where the 2 tries differ");
    CHECK(one_stage::pf_slot_bytes(1, kPolicy) == (32ull << 20) && one_stage::pf_slot_bytes(3u << 20, kPolicy) == (48ull << 20) && one_stage::pf_slot_bytes(5u << 20, kPolicy) == (64ull << 20) &&
              one_stage::pf_slot_bytes(80u << 20, kPolicy) == (80ull << 20), "the known sizes: 32 MiB for a small body, 16 bodies up to 64 MiB, and one body when it is above 64 MiB");
}

// ---- C: the chunk rule ----------------------------------------------------------------------------------------------------------------------------------------
struct PChunk { std::vector<int> eids; std::vector<size_t> offs; size_t total_bytes = 0; };
static std::vector<PChunk> parent_pp_chunks(const std::vector<int>& host_list, const std::vector<size_t>& body, size_t pf_stage_bytes, size_t max_e_per_chunk) {   // ink_hybrid.cuh launch_ink_moe_hybrid
    std::vector<PChunk> chunks;
    PChunk cur;
    size_t used = 0;
    for (int e : host_list) {
        const size_t b = (body[(size_t) e] + 255ull) & ~255ull;
        if ((used + b > pf_stage_bytes || cur.eids.size() >= max_e_per_chunk) && !cur.eids.empty()) {
            cur.total_bytes = used;
            chunks.push_back(std::move(cur));
            cur = {};
            used = 0;
        }
        cur.eids.push_back(e);
        cur.offs.push_back(used);
        used += b;
    }
    if (!cur.eids.empty()) {
        cur.total_bytes = used;
        chunks.push_back(std::move(cur));
    }
    return chunks;
}
static std::vector<PChunk> parent_t1r1_chunks(const std::vector<int>& staged, const std::vector<size_t>& body, size_t t1s_bytes) {   // ink_hybrid.cuh t1r1_prefetch
    std::vector<PChunk> chunks;
    PChunk cur;
    size_t used = 0;
    for (const int e : staged) {
        const size_t b = (body[(size_t) e] + 255ull) & ~255ull;
        if (used + b > t1s_bytes && !cur.eids.empty()) {
            chunks.push_back(std::move(cur));
            cur = PChunk{};
            used = 0;
        }
        cur.eids.push_back(e);
        cur.offs.push_back(used);
        used += b;
    }
    if (!cur.eids.empty()) chunks.push_back(std::move(cur));
    return chunks;
}
static bool same_chunks(const std::vector<PChunk>& a, const std::vector<one_stage::Chunk>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].eids != b[i].eids || a[i].offs != b[i].offs) return false;
    return true;
}
static void case_c() {
    CASE = "C";
    std::mt19937_64 rng(11);
    int n_multi = 0, n_cap_cut = 0;
    for (int trial = 0; trial < 3000; ++trial) {
        const int n = 1 + (int) (rng() % 128);
        std::vector<size_t> body((size_t) n);
        for (size_t& b : body) b = (rng() % 9 == 0) ? (size_t) (rng() % 400) : (size_t) (1 + rng() % (3u << 20));
        std::vector<int> list;
        for (int e = 0; e < n; ++e) if (rng() % 5 != 0) list.push_back(e);
        if (rng() % 2) std::reverse(list.begin(), list.end());   // the host_list is not always in rising order
        const size_t stage = (size_t) (4u << 20) + (size_t) (rng() % (60u << 20));
        const size_t cap = 1 + (size_t) (rng() % 20);
        const std::vector<PChunk> want = parent_pp_chunks(list, body, stage, cap);
        std::vector<one_stage::Chunk> got;
        one_stage::chunk(list, body.data(), stage, got, cap);
        CHECK(same_chunks(want, got), "chunk with the cap equals the ping-pong loop of the parent");
        for (size_t i = 0; i < got.size(); ++i)   // total_bytes of the parent is the last offset plus its padded body
            CHECK(want[i].total_bytes == got[i].offs.back() + one_stage::pad256(body[(size_t) got[i].eids.back()]), "the total of a chunk is the last offset and the padded last body");
        std::vector<one_stage::Chunk> nocap;
        one_stage::chunk(list, body.data(), stage, nocap);   // the default: no cap (the T1STAGE and the T1R1 form)
        CHECK(same_chunks(parent_t1r1_chunks(list, body, stage), nocap), "chunk with no cap equals the loop of t1r1_prefetch");
        std::vector<one_stage::Chunk> big;
        one_stage::chunk(list, body.data(), stage, big, SIZE_MAX);
        CHECK(same_chunks(parent_t1r1_chunks(list, body, stage), big), "a cap of SIZE_MAX is no cap");
        if (got.size() > 1) ++n_multi;
        if (got.size() > nocap.size()) ++n_cap_cut;
    }
    CHECK(n_multi > 500 && n_cap_cut > 200, "the trials hold many multi-chunk lists, and lists that the cap cuts");
    for (int trial = 0; trial < 200; ++trial) {   // many tiny bodies in a big stage buffer: the chunk holds 100 and more bodies (the form of a layer with 128 small experts)
        const int n = 100 + (int) (rng() % 29);
        std::vector<size_t> body((size_t) n);
        for (size_t& b : body) b = (size_t) (1 + rng() % 500);
        std::vector<int> list;
        for (int e = 0; e < n; ++e) list.push_back(e);
        const size_t stage = (size_t) (8u << 20);
        const size_t cap = (trial % 2) ? SIZE_MAX : 90 + (size_t) (rng() % 40);
        const std::vector<PChunk> want = parent_pp_chunks(list, body, stage, cap);
        std::vector<one_stage::Chunk> got;
        if (cap == SIZE_MAX) one_stage::chunk(list, body.data(), stage, got); else one_stage::chunk(list, body.data(), stage, got, cap);
        CHECK(same_chunks(want, got), "tiny bodies: chunk equals the ping-pong loop of the parent");
        if (cap == SIZE_MAX) CHECK(got.size() == 1 && got[0].eids.size() == (size_t) n, "tiny bodies with no cap: all in one chunk (a default cap below 100 would split them)");
    }
    {   // the edge: the cap is 1, a body above the stage size, an empty list
        std::vector<size_t> body = {100, 5000, 100};
        std::vector<one_stage::Chunk> o;
        one_stage::chunk({0, 1, 2}, body.data(), 256, o, 1);
        CHECK(o.size() == 3 && o[0].eids == std::vector<int>({0}) && o[1].offs == std::vector<size_t>({0}) && o[2].eids == std::vector<int>({2}), "cap 1: one body in each chunk; a body above the stage size stands alone");
        std::vector<one_stage::Chunk> z;
        one_stage::chunk({}, body.data(), 256, z, 1);
        CHECK(z.empty(), "no body gives no chunk");
    }
}

// ---- V: the visit ---------------------------------------------------------------------------------------------------------------------------------------------
struct FakeCard {
    std::vector<std::string> log;
    const std::vector<one_stage::Chunk>* chunks = nullptr;
    int fail_at = -1;                // the call with this number (0 based, over all the calls) gives false
    int ncall = 0;
    std::string bad;                 // the first state fault of the card
    int st[2] = {0, 0};              // 0 free, 1 filling, 2 filled, 3 computed
    long cur[2] = {-1, -1};
    size_t next_head = 0, next_comp = 0;
    size_t bodies_seen = 0;
    bool resident_done = false;
    bool tick(const char* what, std::string& err) {
        const int k = ncall++;
        if (k == fail_at) { err = std::string("the card failed at ") + what; return false; }
        return true;
    }
    void flag(const std::string& s) { if (bad.empty()) bad = s; }
    bool head(size_t ci, int buf, const one_stage::Chunk& ch, std::string& err) {
        log.push_back("H" + std::to_string(ci) + "b" + std::to_string(buf) + "n" + std::to_string(ch.eids.size()));
        if (!tick("head", err)) return false;
        if (ci != next_head) flag("a chunk is issued out of order");
        next_head = ci + 1;
        if (buf != (int) (ci & 1)) flag("the buffer of a chunk is not ci & 1");
        if (st[buf] == 1 || st[buf] == 2) flag("a buffer is written again before its chunk is computed");
        st[buf] = 1;
        cur[buf] = (long) ci;
        bodies_seen = 0;
        return true;
    }
    bool body(size_t ci, int buf, size_t j, int e, size_t off, std::string& err) {
        log.push_back("B" + std::to_string(ci) + "b" + std::to_string(buf) + "j" + std::to_string(j) + "e" + std::to_string(e) + "o" + std::to_string(off));
        if (!tick("body", err)) return false;
        if (st[buf] != 1 || cur[buf] != (long) ci) flag("a body is copied into a buffer that is not open for its chunk");
        const one_stage::Chunk& c = (*chunks)[ci];
        if (j != bodies_seen || j >= c.eids.size() || c.eids[j] != e || c.offs[j] != off) flag("a body has a wrong index, expert or offset");
        ++bodies_seen;
        return true;
    }
    bool tail(size_t ci, int buf, const one_stage::Chunk& ch, std::string& err) {
        log.push_back("T" + std::to_string(ci) + "b" + std::to_string(buf));
        if (!tick("tail", err)) return false;
        if (st[buf] != 1 || cur[buf] != (long) ci || bodies_seen != ch.eids.size()) flag("the tail comes before the last body of the chunk");
        st[buf] = 2;
        return true;
    }
    bool resident(std::string& err) {
        log.push_back("R");
        if (!tick("resident", err)) return false;
        if (resident_done) flag("the resident call is made twice");
        resident_done = true;
        return true;
    }
    bool compute(size_t ci, int buf, std::string& err) {
        log.push_back("C" + std::to_string(ci) + "b" + std::to_string(buf));
        if (!tick("compute", err)) return false;
        if (ci != next_comp) flag("a chunk is computed out of order");
        next_comp = ci + 1;
        if (!resident_done) flag("a chunk is computed before the resident call");
        if (st[buf] != 2 || cur[buf] != (long) ci) flag("a chunk is computed before its tail");
        st[buf] = 3;
        return true;
    }
};

// The parent loop of launch_ink_moe_t1stage (ink_hybrid.cuh:2893-2935, issue lambda and the loop of step 5) and of launch_ink_moe_hybrid
// (:2662-2760): the first chunk, the resident call, then for each chunk the next one into the other buffer and the compute. Copied; the CUDA calls are the card.
static bool parent_visit(FakeCard& c, const std::vector<one_stage::Chunk>& chunks, std::string& err) {
    auto issue = [&](size_t ci, int buf) {
        const one_stage::Chunk& ch = chunks[ci];
        if (!c.head(ci, buf, ch, err)) return false;
        for (size_t i = 0; i < ch.eids.size(); ++i)
            if (!c.body(ci, buf, i, ch.eids[i], ch.offs[i], err)) return false;
        return c.tail(ci, buf, ch, err);
    };
    if (!chunks.empty() && !issue(0, 0)) return false;
    if (!c.resident(err)) return false;
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        const int buf = (int) (ci & 1);
        if (ci + 1 < chunks.size() && !issue(ci + 1, 1 - buf)) return false;
        if (!c.compute(ci, buf, err)) return false;
    }
    return true;
}

static std::vector<one_stage::Chunk> make_chunks(std::mt19937_64& rng, int n_chunks, int max_bodies) {
    std::vector<one_stage::Chunk> v;
    int e = 0;
    for (int c = 0; c < n_chunks; ++c) {
        one_stage::Chunk ch;
        const int nb = 1 + (int) (rng() % (uint64_t) max_bodies);
        size_t off = 0;
        for (int j = 0; j < nb; ++j) {
            ch.eids.push_back(e++);
            ch.offs.push_back(off);
            off += 256 * (1 + rng() % 40);
        }
        v.push_back(std::move(ch));
    }
    return v;
}

static void case_v() {
    CASE = "V";
    std::mt19937_64 rng(5);
    int n_logs = 0, n_long = 0;
    for (int trial = 0; trial < 400; ++trial) {
        const int nc = trial % 12;   // 0 to 11 chunks: none, one, 2 (no wait for a buffer), 3 or more (the buffers are used again)
        const std::vector<one_stage::Chunk> chunks = make_chunks(rng, nc, 1 + trial % 6);
        FakeCard want, got;
        want.chunks = got.chunks = &chunks;
        std::string e1, e2;
        const bool r1 = parent_visit(want, chunks, e1);
        const bool r2 = ink_flow::run(got, 5, chunks, e2);
        CHECK(r1 && r2, "the visit and the parent loop both finish");
        CHECK(want.bad.empty(), ("the parent loop breaks a rule of the fake card: " + want.bad).c_str());
        CHECK(got.bad.empty(), ("the visit breaks a rule of the fake card: " + got.bad).c_str());
        CHECK(want.log == got.log, "the call log of the visit equals the log of the parent loop, call for call");
        if (want.log != got.log && bad < 6) {
            for (size_t i = 0; i < std::max(want.log.size(), got.log.size()); ++i)
                std::printf("  call %zu: parent %s, visit %s\n", i, i < want.log.size() ? want.log[i].c_str() : "-", i < got.log.size() ? got.log[i].c_str() : "-");
        }
        if (nc >= 1) CHECK(got.next_comp == (size_t) nc && got.next_head == (size_t) nc, "each chunk is issued one time and computed one time");
        if (nc >= 1) CHECK(got.log.size() >= 1 && got.log[0].rfind("H0b0", 0) == 0, "the first call is the head of chunk 0 in buffer 0 (the parent: issue(0, 0) before the resident call)");
        ++n_logs;
        if (nc >= 5) ++n_long;
    }
    CHECK(n_logs == 400 && n_long > 100, "the trials hold many visits with more than 4 chunks");
    {   // a fixed log: 3 chunks of 1, 2 and 1 bodies: the order of the parent
        std::vector<one_stage::Chunk> ch(3);
        ch[0].eids = {4}; ch[0].offs = {0};
        ch[1].eids = {7, 9}; ch[1].offs = {0, 512};
        ch[2].eids = {11}; ch[2].offs = {0};
        FakeCard c;
        c.chunks = &ch;
        std::string err;
        CHECK(ink_flow::run(c, 3, ch, err), "the fixed visit finishes");
        const std::vector<std::string> want = {"H0b0n1", "B0b0j0e4o0", "T0b0", "R", "H1b1n2", "B1b1j0e7o0", "B1b1j1e9o512", "T1b1", "C0b0", "H2b0n1", "B2b0j0e11o0", "T2b0", "C1b1", "C2b0"};
        CHECK(c.log == want, "the fixed log: chunk 0, the resident call, chunk 1, compute 0, chunk 2 (after compute 0), compute 1, compute 2");
        if (c.log != want) for (const std::string& s : c.log) std::printf("  %s\n", s.c_str());
    }
    {   // make_card: 5 lambdas make a card (the form of ink_hybrid.cuh); the log is the log of the object
        std::vector<one_stage::Chunk> ch = make_chunks(rng, 4, 3);
        FakeCard a, b;
        a.chunks = b.chunks = &ch;
        std::string e1, e2;
        auto card = ink_flow::make_card(
            [&](size_t ci, int buf, const one_stage::Chunk& c, std::string& er) { return b.head(ci, buf, c, er); },
            [&](size_t ci, int buf, size_t j, int e, size_t off, std::string& er) { return b.body(ci, buf, j, e, off, er); },
            [&](size_t ci, int buf, const one_stage::Chunk& c, std::string& er) { return b.tail(ci, buf, c, er); },
            [&](std::string& er) { return b.resident(er); },
            [&](size_t ci, int buf, std::string& er) { return b.compute(ci, buf, er); });
        CHECK(ink_flow::run(a, 2, ch, e1) && ink_flow::run(card, 2, ch, e2) && a.log == b.log && !a.log.empty(), "a card made of 5 lambdas gives the log of the card object");
    }
    {   // a fault of the card: the visit stops with the text of the card and makes no later call
        std::vector<one_stage::Chunk> ch = make_chunks(rng, 5, 4);
        FakeCard probe;
        probe.chunks = &ch;
        std::string err;
        CHECK(ink_flow::run(probe, 1, ch, err), "the probe visit finishes");
        const int total = probe.ncall;
        int n_ok = 0;
        for (int k = 0; k < total; ++k) {
            FakeCard want, got;
            want.chunks = got.chunks = &ch;
            want.fail_at = got.fail_at = k;
            std::string e1, e2;
            const bool r1 = parent_visit(want, ch, e1), r2 = ink_flow::run(got, 1, ch, e2);
            CHECK(!r1 && !r2 && e1.substr(0, 20) == e2.substr(0, 20), "a fault of the card stops both with the text of the card");
            CHECK(got.ncall == k + 1, "no call is made after the fault");
            if (!r2 && got.ncall == k + 1) ++n_ok;
        }
        CHECK(n_ok == total, "each of the calls can fail, and the visit stops there");
    }
}

// ---- N: the no-op port ---------------------------------------------------------------------------------------------------------------------------------------
struct NopItem : strata::one::tier::FlowItem {};
struct NopPort : strata::one::tier::FlowPortNop {};
static void case_n() {
    CASE = "N";
    // A visit with 3 items in one chunk and the no-op port: driver B finishes, and only the hooks of the family were needed (none here).
    strata::one::tier::FlowState<NopItem> s;
    std::vector<one_stage::Chunk> ch(1);
    ch[0].eids = {1, 2, 3};
    ch[0].offs = {0, 256, 512};
    for (int e : ch[0].eids) s.push_item(0, 0, 0, e, 0);
    s.set_buffers(1, ch);
    s.spec_k = 0;
    s.spec_il = 0;
    s.spec_begin = 0;
    NopPort p;
    std::string err;
    const std::vector<int> none;
    struct BatchPort : NopPort {
        int batches = 0;
        bool batch(size_t, size_t, std::string&) { ++batches; return true; }
        bool copy_in(NopItem&, size_t, std::string&) { return true; }
    } bp;
    CHECK(s.layer(bp, 0, 0, 0, none, err) && bp.batches == 1 && s.n_comp == 3 && s.n_dma == 3, "driver B runs a visit with the no-op port and 2 hooks (batch, copy_in)");
    CHECK(s.chunk_at(0) == 0 && s.chunk_head(0) && !s.chunk_head(1) && !s.chunk_tail(1) && s.chunk_tail(2), "chunk_at, chunk_head and chunk_tail");
    {   // 2 chunks: the head and the tail of each
        strata::one::tier::FlowState<NopItem> t;
        std::vector<one_stage::Chunk> c2(2);
        c2[0].eids = {1, 2}; c2[0].offs = {0, 256};
        c2[1].eids = {3}; c2[1].offs = {0};
        for (int k = 0; k < 3; ++k) t.push_item(0, 0, 0, k + 1, 0);
        t.set_buffers(2, c2);
        CHECK(t.chunk_head(0) && !t.chunk_head(1) && t.chunk_head(2) && !t.chunk_tail(0) && t.chunk_tail(1) && t.chunk_tail(2) && t.chunk_at(1) == 0 && t.chunk_at(2) == 1,
              "chunk_head and chunk_tail with 2 chunks");
    }
    {   // a read that is not done: driver B waits for it; the no-op port has no read, so the wait is a fault with a text (it is not an endless loop)
        strata::one::tier::FlowState<NopItem> w;
        std::vector<one_stage::Chunk> c1(1);
        c1[0].eids = {1};
        c1[0].offs = {0};
        w.push_item(0, 0, 0, 1, 0);
        w.items[0].left.store(1);
        w.set_buffers(1, c1);
        w.spec_k = 0;
        w.spec_il = 0;
        w.spec_begin = 0;
        std::string e2;
        CHECK(!w.layer(p, 0, 0, 0, none, e2) && e2.find("has no read") != std::string::npos, "a wait for a read on the no-op port is a fault with a text");
    }
}

int main() {
    case_p();
    case_c();
    case_v();
    case_n();
    if (bad != 0) {
        std::printf("FAIL INK-FLOW: %d check(s) failed\n", bad);
        return 1;
    }
    std::printf("INK-FLOW test program: P C V N hold\n");
    return 0;
}
