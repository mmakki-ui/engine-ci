// engine/tests/one/e4/flow_lift_test.cpp - unit U8 FLOW-LIFT: driver B of the tier lever (core/one_tier.hpp: FlowState, pick_by_chance). ASD-STE100.
// A host program. Built and run by FLOW-LIFT.sh. No CUDA, no card. The card is a fake: a ring and a staging area in host memory, events that are
// counters. The read queue is the REAL core queue (core/one_io.hpp IoQueueT) on a toy file and on RAM bodies.
// Cases: K flow_kind, T take_stage, N next and rows, E early, P pick_by_chance, S spec, R rest, U count_unpicked, X bounds, Y trim,
//   G pump (scripted port), L layer (hook order), F the slot forms RING and BUFFERS, Z the replay of the read trace of record.
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "one/core/one_io.hpp"
#include "one/core/one_os.hpp"
#include "one/opt/one_read_split.hpp"
#include TIER_HDR

namespace T = strata::one::tier;
using Queue = strata::one::IoQueueT<>;

static int bad = 0;
#define CHK(c, msg)                                                                                \
    do {                                                                                           \
        if (!(c)) {                                                                                \
            std::printf("FAIL FLOW-LIFT: %s (line %d)\n", std::string(msg).c_str(), __LINE__);                       \
            ++bad;                                                                                 \
        }                                                                                          \
    } while (0)
#define CHKS(c, msg, s)                                                                            \
    do {                                                                                           \
        if (!(c)) {                                                                                \
            std::printf("FAIL FLOW-LIFT: %s (line %d): %s\n", msg, __LINE__, std::string(s).c_str()); \
            ++bad;                                                                                 \
        }                                                                                          \
    } while (0)

struct FItem : T::FlowItem {
    bool mem = false;   // the body is read from memory (kind R), not from the file (kind F)
};
using St = T::FlowState<FItem>;

static FItem& add(St& st, int il, int e, int v, int k = 0) {
    st.items.emplace_back();
    FItem& it = st.items.back();
    it.il = il;
    it.e = e;
    it.v = v;
    it.k = k;
    return it;
}

// ---------------------------------------------------------------- K, T, N, E
static void case_kind_stage_next() {
    CHK(T::flow_kind(true, -1, -1, -1, false) == 'M', "K direct is M");
    CHK(T::flow_kind(true, 3, 4, 5, true) == 'M', "K direct before pin");
    CHK(T::flow_kind(false, 0, 4, 5, true) == 'D', "K pin 0 is D");
    CHK(T::flow_kind(false, -1, 0, 5, true) == 'C', "K after 0 is C");
    CHK(T::flow_kind(false, -1, -1, -1, true) == 'P', "K no staging slot is P");
    CHK(T::flow_kind(false, -1, -1, 0, true) == 'R', "K staged from memory is R");
    CHK(T::flow_kind(false, -1, -1, 0, false) == 'F', "K staged from the file is F");
    St st;
    st.S = 3;
    int got[7];
    for (int i = 0; i < 7; ++i) got[i] = st.take_stage();
    const int want[7] = {0, 1, 2, 0, 1, 2, 0};
    CHK(std::equal(got, got + 7, want), "T the staging slot is the ordinal modulo S");
    CHK(st.n_file == 7, "T n_file counts each slot taken");
    // N: the order of the (chunk, layer) visits, against a list made from the plain rule
    for (int lm = 0; lm < 2; ++lm)
        for (int cfg = 0; cfg < 3; ++cfg) {
            St s;
            s.lm = lm != 0;
            s.fl_layers = {0, 1, 3, 4};   // (a device's trunk layers: not all layers)
            s.fl_T = {10, 20, 30};
            s.fl_yoco = cfg == 0 ? -1 : cfg == 1 ? 3 : 1;
            s.fl_cut_k = cfg == 0 ? 0 : cfg == 1 ? 1 : 2;
            s.fl_cut_r = cfg == 0 ? 0 : cfg == 1 ? 4 : 7;
            std::vector<std::pair<int, int>> all;   // every visit in order
            if (s.lm) {
                for (int il : s.fl_layers)
                    for (int k = 0; k < 3; ++k) all.push_back({k, il});
            } else {
                for (int k = 0; k < 3; ++k)
                    for (int il : s.fl_layers) all.push_back({k, il});
            }
            auto has_experts = [&](const std::pair<int, int>& v) { return s.fl_yoco < 0 || v.first >= s.fl_cut_k || v.second < s.fl_yoco; };
            for (size_t i = 0; i < all.size(); ++i) {
                int k2 = -7, il2 = -7;
                const bool got_next = s.next(all[i].first, all[i].second, &k2, &il2);
                bool want_next = false;
                std::pair<int, int> want_v{-1, -1};
                for (size_t j = i + 1; j < all.size() && !want_next; ++j)
                    if (has_experts(all[j])) want_next = true, want_v = all[j];
                CHK(got_next == want_next, "N next exists");
                if (got_next && want_next) CHK(k2 == want_v.first && il2 == want_v.second, "N next is the first visit that has experts");
                const int rows = s.rows(all[i].first, all[i].second);
                const int T0 = s.fl_T[(size_t) all[i].first];
                const bool cut = s.fl_yoco >= 0 && all[i].first == s.fl_cut_k && all[i].second >= s.fl_yoco;
                CHK(rows == (cut ? T0 - s.fl_cut_r : T0), "N the rows of a visit (the cut chunk from the yoco layer on)");
            }
        }
    // E: the rule "early" (the likely items are read early while they hit)
    St e;
    e.ring_n = 92;
    e.it_spec = 183, e.it_spec_unused = 183;
    CHK(e.early(0.2), "E under 2 rings of likely items: early");
    e.it_spec = 200, e.it_spec_unused = 41;
    CHK(!e.early(0.2), "E 41 of 200 unpicked is over the waste share");
    e.it_spec_unused = 40;
    CHK(e.early(0.2), "E 40 of 200 unpicked is the waste share: still early");
}

// ---------------------------------------------------------------- P: pick_by_chance (the form 1 of the pick rule)
template <class Skip>
static std::vector<int> parent_pick(const std::vector<uint32_t>& pr, int n_exp, const std::vector<int>& host, double picks, double spec_q,
                                    bool early, size_t cap, Skip skip) {   // the text of the parent, flow_spec (ds4_model.cu at d9d5dd8c:5648-5669)
    double sum = 0;
    for (int e = 0; e < n_exp; ++e) sum += pr[(size_t) e];
    std::vector<std::pair<double, int>> cand;
    for (int e : host) {
        if (!early) break;
        const double p = sum > 0 ? pr[(size_t) e] / sum : 0.0;
        const double q = p >= 1.0 ? 1.0 : 1.0 - std::exp(picks * std::log1p(-p));
        if (q >= spec_q && spec_q <= 1.0 && !skip(e, picks * p)) cand.push_back({q, e});
    }
    std::stable_sort(cand.begin(), cand.end(), [](const std::pair<double, int>& a, const std::pair<double, int>& b) { return a.first > b.first; });
    if (cand.size() > cap) cand.resize(cap);
    std::vector<int> out;
    for (const auto& x : cand) out.push_back(x.second);
    return out;
}
static void case_pick() {
    std::mt19937 rng(12345);
    int n_cases = 0, n_ties = 0;
    for (int it = 0; it < 300; ++it) {
        const int n_exp = 40 + (int) (rng() % 60);
        std::vector<uint32_t> pr((size_t) n_exp);
        const int mode = it % 3;   // 0: random, 1: many equal values (ties), 2: a zero sum
        for (auto& x : pr) x = mode == 2 ? 0u : mode == 1 ? (uint32_t) (1 + rng() % 3) * 1000u : (uint32_t) (rng() % 100000u);
        std::vector<int> host;
        for (int e = 0; e < n_exp; ++e)
            if (rng() % 4 != 0) host.push_back(e);
        const double picks = (double) (10 + rng() % 400), sq = it % 5 == 4 ? 1.5 : 0.5 + 0.1 * (double) (rng() % 5);
        const bool early = it % 7 != 6;
        const size_t cap = 1 + rng() % 40;
        const int skip_mod = 3 + (int) (rng() % 5);
        auto skip = [&](int e, double) { return e % skip_mod == 0; };
        const std::vector<int> want = parent_pick(pr, n_exp, host, picks, sq, early, cap, skip);
        std::vector<int> got;
        T::pick_by_chance(pr.data(), n_exp, host, picks, sq, early, cap, skip, &got);
        CHK(got == want, "P pick_by_chance equals the text of the parent");
        ++n_cases;
        if (mode == 1 && !want.empty()) {   // ties: equal chance keeps the order of host_list
            ++n_ties;
            std::vector<int> pos_of((size_t) n_exp, -1);
            for (size_t i = 0; i < host.size(); ++i) pos_of[(size_t) host[i]] = (int) i;
            for (size_t i = 1; i < got.size(); ++i)
                if (pr[(size_t) got[i]] == pr[(size_t) got[i - 1]]) CHK(pos_of[(size_t) got[i]] > pos_of[(size_t) got[i - 1]], "P a tie keeps the host_list order");
        }
    }
    CHK(n_cases == 300 && n_ties > 10, "P enough cases with ties");
    // the skip gets the expected picks of the expert: picks * p
    std::vector<uint32_t> pr = {100, 300, 600};
    std::vector<int> got;
    double seen = -1;
    T::pick_by_chance(pr.data(), 3, std::vector<int>{0, 1, 2}, 50.0, 0.0, true, 9, [&](int e, double ep) { if (e == 1) seen = ep; return false; }, &got);
    CHK(std::fabs(seen - 50.0 * 0.3) < 1e-9, "P the skip gets picks times the share");
    CHK((got == std::vector<int>{2, 1, 0}), "P likeliest first");
}

// ---------------------------------------------------------------- S, R, U, X, Y
static void case_spec_rest() {
    St st;
    st.S = 8, st.ring_n = 8;
    add(st, 0, 1, 1);   // an item of the layer before
    std::vector<int> vs(10, -9);
    const std::vector<int> host = {1, 2, 3, 5, 7};
    std::vector<std::pair<int, int>> pushed;
    st.spec(0, 4, 4, host, 10, vs.data(), [&](std::vector<int>* c) { *c = {5, 2}; },
            [&](int e, int v) { CHK(st.n_spec == 0, "S n_spec is set after the pushes"); pushed.push_back({e, v}); });
    CHK(st.spec_k == 0 && st.spec_il == 4, "S the visit is named");
    CHK(st.spec_begin == 1, "S spec_begin is the end of the queue before the pushes");
    CHK(st.n_spec == 2 && st.it_spec == 2, "S n_spec and it_spec");
    CHK(vs[5] == 4 && vs[2] == 5 && vs[1] == 6 && vs[3] == 7 && vs[7] == 8, "S the likely ones take the first virtual slots, the others follow in index order");
    CHK((pushed == std::vector<std::pair<int, int>>{{5, 4}, {2, 5}}), "S the likely ones are pushed in their order with their slots");
    st.spec(0, 5, 4, host, 10, vs.data(), [&](std::vector<int>* c) { c->clear(); }, [&](int, int) { CHK(false, "S no push without a likely one"); });
    CHK(st.n_spec == 0 && vs[1] == 4 && vs[2] == 5 && vs[3] == 6 && vs[5] == 7 && vs[7] == 8, "S no likely one: the slots follow host_list");
    // R: the rest, in host_list order; U: the unpicked likely ones
    St r;
    r.spec_begin = 0;
    r.n_spec = 2;
    add(r, 0, 5, 4), add(r, 0, 2, 5);
    const std::vector<int> host2 = {1, 2, 3, 5, 7, 9};
    std::vector<int> vs2(10, 0);
    vs2[5] = 4, vs2[2] = 5, vs2[1] = 6, vs2[3] = 7, vs2[7] = 8, vs2[9] = 9;
    std::vector<int> b(11 + 1, 0);
    const int rows[11] = {0, 0, 0, 0, 2, 0, 0, 3, 2, 1, 0};   // by slot: slot 4 (expert 5) has 2 rows, slot 5 (expert 2) none, slot 7 (expert 3) 3, slot 8 (expert 7) 2, slot 9 (expert 9) 1
    for (int v = 0; v < 11; ++v) b[(size_t) v + 1] = b[(size_t) v] + rows[v];
    r.count_unpicked(b);
    CHK(r.it_spec_unused == 1, "U one likely one is unpicked");
    std::vector<int> es;
    r.rest(host2, vs2.data(), 4, b, [&](int v) { return v == 9; }, [&](int e, int v) { CHK(v == vs2[(size_t) e], "R slot"); es.push_back(e); });
    CHK((es == std::vector<int>{3, 7}), "R only slots after the likely ones, with rows, not skipped, in host_list order");
    // X: the bounds of a batch
    St x;
    add(x, 0, 5, 4), add(x, 0, 2, 5), add(x, 0, 3, 7);
    int bc[4] = {-1, -1, -1, -1};
    const int rows_x = x.batch_bounds(0, 3, b, bc);
    CHK(bc[0] == b[4] && bc[1] == b[5] && bc[2] == b[7] && bc[3] == b[8], "X the bounds are the starts of the slots of the items and the end of the last");
    CHK(rows_x == bc[3] - bc[0] && rows_x == 5, "X the rows of the batch");
    // Y: the trim of the queue
    St y;
    for (int i = 0; i < 5000; ++i) add(y, 0, i % 256, 0);
    y.n_comp = 4000;
    y.trim();
    CHK(y.items.size() == 4096 && y.base == 904, "Y the trim leaves 4096 items and moves base");
    CHK(y.fit(904).e == 904 % 256 && y.fit(4999).e == 4999 % 256, "Y fit follows base");
    y.n_comp = 904;
    y.trim();
    CHK(y.base == 904, "Y no trim when the items are not computed");
    St z;
    for (int i = 0; i < 4096; ++i) add(z, 0, 0, 0);
    z.n_comp = 4096;
    z.trim();
    CHK(z.items.size() == 4096 && z.base == 0, "Y no trim at 4096 items");
}

// ---------------------------------------------------------------- G: the pump with a scripted port
struct Mini {
    St* st = nullptr;
    std::vector<std::string> log;
    int kicks = 0, rel = 0;
    int stage_answer = 1;
    bool idle_ok = true, copy_ok = true, instant = true;
    void release_ready() { ++rel; log.push_back("rel"); }
    bool ring_idle(size_t r, std::string&) { log.push_back("idle" + std::to_string(r)); return idle_ok; }
    bool issue(FItem& it, size_t idx, std::string&) {
        log.push_back("issue" + std::to_string(idx));
        if (instant) it.left.store(0);
        return true;
    }
    int stage_free(int slot, std::string&) { log.push_back("sf" + std::to_string(slot)); return stage_answer; }
    bool copy_in(FItem&, size_t r, std::string& err) {
        log.push_back("copy" + std::to_string(st->n_dma) + "@" + std::to_string(r));
        if (!copy_ok) err = "copy failed";
        return copy_ok;
    }
    void kick() { ++kicks; log.push_back("kick"); }
};
static std::string joined(const std::vector<std::string>& v) {
    std::string s;
    for (const auto& x : v) s += x + ",";
    return s;
}
static void case_pump() {
    {   // a: reads and DMAs in order; the ring slot is n_dma % R; the DMA window is n_comp + R; one kick at the exit
        St st;
        Mini m;
        m.st = &st;
        st.ring_n = 4, st.S = 8;
        st.stage_item.assign(8, -1);
        for (int i = 0; i < 5; ++i) {
            FItem& it = add(st, 0, i, 0);
            it.stage = st.take_stage();
            it.left.store(1);
        }
        std::string err;
        CHK(st.pump(m, err), "G a pump ok");
        CHK(st.n_read == 5 && st.n_dma == 4, "G a all 5 reads out, 4 DMAs (window n_comp + R)");
        CHK(joined(m.log) == "rel,issue0,issue1,issue2,issue3,issue4,copy0@0,copy1@1,copy2@2,copy3@3,kick,", joined(m.log));
        st.n_comp = 2;
        m.log.clear();
        CHK(st.pump(m, err) && st.n_dma == 5, "G a the window moves with n_comp");
        CHK(joined(m.log) == "rel,copy4@0,kick,", joined(m.log));
        m.log.clear();
        CHK(st.pump(m, err) && joined(m.log) == "rel,", "G a no work: no kick");
    }
    {   // b: a bad item gives the text; the DMAs before it are kicked
        St st;
        Mini m;
        m.st = &st;
        st.ring_n = 4, st.S = 8;
        st.stage_item.assign(8, -1);
        for (int i = 0; i < 3; ++i) {
            FItem& it = add(st, 3, 10 + i, 0);
            it.stage = st.take_stage();
        }
        st.fit(1).bad.store(true);
        std::string err;
        CHK(!st.pump(m, err), "G b a bad item fails the pump");
        CHK(err == "reading layer 3 expert 11 from the model's files failed", err);
        CHK(st.n_dma == 1 && m.kicks == 1, "G b the DMA before the bad item is kicked");
    }
    {   // c: an item that is not read yet stops the DMAs
        St st;
        Mini m;
        m.st = &st;
        st.ring_n = 4, st.S = 8;
        st.stage_item.assign(8, -1);
        for (int i = 0; i < 2; ++i) {
            FItem& it = add(st, 0, i, 0);
            it.stage = st.take_stage();
        }
        st.fit(1).left.store(1);
        m.instant = false;
        st.fit(0).left.store(0);
        std::string err;
        CHK(st.pump(m, err) && st.n_dma == 1, "G c the second item is in flight: one DMA");
    }
    {   // d: the staging slot of an item is free when the item that used it before is DMA'd and the event of its DMA is done
        St st;
        Mini m;
        m.st = &st;
        st.ring_n = 8, st.S = 2;
        st.stage_item.assign(2, -1);
        for (int i = 0; i < 3; ++i) {
            FItem& it = add(st, 0, i, 0);
            it.stage = st.take_stage();   // the slots 0, 1, 0
        }
        std::string err;
        CHK(st.pump(m, err), "G d pump");
        CHK(st.n_read == 2 && st.n_dma == 2, "G d item 2 waits: its slot 0 has item 0, which is not DMA'd when the reads go out");
        CHK(joined(m.log) == "rel,issue0,issue1,copy0@0,copy1@1,kick,", joined(m.log));
        m.stage_answer = 0;   // the event of the slot is not done
        m.log.clear();
        CHK(st.pump(m, err) && st.n_read == 2, "G d2 a busy slot: no read");
        CHK(joined(m.log) == "rel,sf0,", joined(m.log));
        m.stage_answer = -1;
        CHK(!st.pump(m, err), "G d3 a fault of the event query fails the pump");
        m.stage_answer = 1;
        m.log.clear();
        CHK(st.pump(m, err) && st.n_read == 3 && st.n_dma == 3, "G d4 the slot is free: item 2 is read and DMA'd");
        CHK(joined(m.log) == "rel,sf0,issue2,copy2@2,kick,", joined(m.log));
    }
    {   // d5: the item that used the slot is not DMA'd yet: no event query (the event is stale)
        St st;
        Mini m;
        m.st = &st;
        st.ring_n = 1, st.S = 1;
        st.stage_item.assign(1, -1);
        for (int i = 0; i < 2; ++i) {
            FItem& it = add(st, 0, i, 0);
            it.stage = st.take_stage();
        }
        m.instant = false;
        st.fit(0).left.store(1);   // item 0 is in flight: it cannot be DMA'd
        std::string err;
        CHK(st.pump(m, err), "G d5 pump");
        CHK(st.n_read == 1 && st.n_dma == 0, "G d5 item 1 waits for the DMA of item 0");
        CHK(joined(m.log).find("sf") == std::string::npos, "G d5 no event query for a slot whose last item is not DMA'd (the event is stale)");
    }
    {   // e: a direct item (Metal): the ring slot has to be computed and idle
        St st;
        Mini m;
        m.st = &st;
        st.ring_n = 2, st.S = 2;
        st.stage_item.assign(2, -1);
        for (int i = 0; i < 3; ++i) {
            FItem& it = add(st, 0, i, 0);
            it.direct = true;
            it.left.store(0);
        }
        std::string err;
        CHK(st.pump(m, err), "G e pump");
        CHK(st.n_read == 2, "G e item 2 needs ring slot 0: item 0 is not computed");
        st.n_comp = 1;
        m.log.clear();
        CHK(st.pump(m, err) && st.n_read == 3, "G e item 2 goes when item 0 is computed");
        CHK(joined(m.log).find("idle0") != std::string::npos, "G e the ring slot is waited for");
        St s2;
        Mini m2;
        m2.st = &s2;
        s2.ring_n = 1, s2.S = 1;
        s2.stage_item.assign(1, -1);
        for (int i = 0; i < 2; ++i) add(s2, 0, i, 0).direct = true;
        s2.n_comp = 1;
        m2.idle_ok = false;
        CHK(!s2.pump(m2, err), "G e a fault of the ring wait fails the pump");
    }
    {   // f: layer-major: an item that copies out of a slot waits for the reader of the slot; a writer waits for the layer before
        St st;
        Mini m;
        m.st = &st;
        st.ring_n = 8, st.S = 8;
        st.stage_item.assign(8, -1);
        FItem& w = add(st, 0, 1, 0);   // item 0: the writer of the slot
        w.stage = st.take_stage();
        w.left.store(2);
        m.instant = false;
        FItem& rd = add(st, 0, 1, 0);   // item 1: a reader of the slot, after the writer
        rd.stage = st.take_stage();
        rd.after = 0;
        rd.left.store(0);
        std::string err;
        st.pump(m, err);
        CHK(st.n_read == 1, "G f a reader waits while the writer is not done");
        w.left.store(0);
        st.pump(m, err);
        CHK(st.n_read == 2, "G f the reader goes when the writer is done");
        // a writer (keep) waits until the items before it are all read
        St s3;
        Mini m3;
        m3.st = &s3;
        s3.ring_n = 8, s3.S = 8;
        s3.stage_item.assign(8, -1);
        m3.instant = false;
        FItem& a0 = add(s3, 0, 0, 0);
        a0.stage = s3.take_stage(), a0.left.store(1);
        FItem& a1 = add(s3, 0, 1, 0);
        a1.stage = s3.take_stage(), a1.left.store(0);
        FItem& wk = add(s3, 0, 2, 0);
        wk.stage = s3.take_stage(), wk.keep = true, wk.after = 0, wk.left.store(0);
        s3.pump(m3, err);
        CHK(s3.n_read == 2, "G f a keep item waits for the items before the layer's first one");
        a0.left.store(0);
        s3.pump(m3, err);
        CHK(s3.n_read == 3 && s3.lc_chk >= 1, "G f a keep item goes when those items are read");
    }
}

// ---------------------------------------------------------------- L: the hook order of the layer
struct Hooks : Mini {
    std::vector<size_t> cuts;   // answers of cut()
    bool cut_first = false;
    int next_spec_n = 0;
    std::vector<std::pair<int, int>> shares;
    std::vector<bool> tails;   // the tail flag of each share: only the last one
    std::vector<std::pair<size_t, size_t>> batches;
    void layer_begin() { log.push_back("layer_begin"); }
    void rest(int, int il, const std::vector<int>&) { log.push_back("rest" + std::to_string(il)); }
    bool cpu_start(const std::vector<int>&, std::string&) { log.push_back("cpu_start"); return true; }
    void spec(int, int il2, int rows2) { log.push_back("spec" + std::to_string(il2) + "/" + std::to_string(rows2)); }
    bool lane_post(std::string&) { log.push_back("lane_post"); return true; }
    void trace_begin(size_t lb, size_t le) { log.push_back("trace" + std::to_string(lb) + "-" + std::to_string(le)); }
    size_t cut(size_t i0, size_t i1) {
        log.push_back("cut");
        if (cut_first) {
            cut_first = false;
            return i0 + 1 < i1 ? i0 + 1 : i1;
        }
        return i1;
    }
    bool wait_reads(std::string&) {
        log.push_back("wait");
        for (size_t i = st->n_dma; i < st->end(); ++i) st->fit(i).left.store(0);
        return true;
    }
    bool batch(size_t i0, size_t i1, std::string&) { batches.push_back({i0, i1}); log.push_back("batch" + std::to_string(i0) + "-" + std::to_string(i1)); return true; }
    bool mark_done(size_t, size_t, std::string&) { log.push_back("done"); return true; }
    bool vram(int v0, int v1, bool tail, std::string&) {
        shares.push_back({v0, v1});
        tails.push_back(tail);
        log.push_back("vram" + std::to_string(v0) + "-" + std::to_string(v1));
        return true;
    }
    bool cpu_end(std::string&) { log.push_back("cpu_end"); return true; }
    bool lane_land(std::string&) { log.push_back("lane_land"); return true; }
    void layer_end(size_t lb, size_t le) { log.push_back("layer_end" + std::to_string(lb) + "-" + std::to_string(le)); }
};
static void case_layer() {
    {   // out of step
        St st;
        Hooks h;
        h.st = &st;
        st.ring_n = 4, st.S = 4;
        st.spec_k = 0, st.spec_il = 2;
        std::string err;
        std::vector<int> b(3, 0);
        CHK(!st.layer(h, 0, 5, 0, b, err), "L out of step fails");
        CHK(err == "the prompt path's expert stream is out of step (layer 5)", err);
        CHK(h.log.empty(), "L nothing runs before the check");
        err.clear();
        CHK(!st.layer(h, 1, 2, 0, b, err) && err == "the prompt path's expert stream is out of step (layer 2)", "L a wrong chunk is out of step too");
    }
    {   // the order: 6 items in a ring of 4: the batches (0,2), (2,4), (4,6); pv_n 6: the shares 6 * 2 / 6 = 2, 4, 6
        St st;
        Hooks h;
        h.st = &st;
        st.ring_n = 4, st.S = 8;
        st.stage_item.assign(8, -1);
        st.fl_layers = {0, 1}, st.fl_T = {5};
        st.spec_k = 0, st.spec_il = 0, st.spec_begin = 0, st.n_spec = 6;
        for (int i = 0; i < 6; ++i) {
            FItem& it = add(st, 0, i, 6 + i);
            it.stage = st.take_stage();
            it.left.store(1);
        }
        // the first pump of the layer needs the reads done: the hook "wait" ends them
        std::vector<int> b(13, 0);
        for (int v = 0; v < 12; ++v) b[(size_t) v + 1] = b[(size_t) v] + 1;
        std::string err;
        CHK(st.layer(h, 0, 0, 6, b, err), err);
        const std::string want =
            "layer_begin,rest0,cpu_start,spec1/5,lane_post,trace0-6,"
            "cut,rel,issue0,issue1,issue2,issue3,issue4,issue5,copy0@0,copy1@1,copy2@2,copy3@3,kick,batch0-2,done,"
            "rel,copy4@0,copy5@1,kick,vram0-2,"
            "cut,rel,batch2-4,done,rel,vram2-4,"
            "cut,rel,batch4-6,done,rel,vram4-6,"
            "vram6-6,cpu_end,lane_land,layer_end0-6,";
        CHK(joined(h.log) == want, joined(h.log));
        CHK(st.n_comp == 6 && st.n_dma == 6, "L all items computed and DMA'd");
        CHK((h.batches == std::vector<std::pair<size_t, size_t>>{{0, 2}, {2, 4}, {4, 6}}), "L the batches are the ring batches");
        CHK((h.shares == std::vector<std::pair<int, int>>{{0, 2}, {2, 4}, {4, 6}, {6, 6}}), "L the VRAM shares and the tail (pv_n * done / items)");
        CHK((h.tails == std::vector<bool>{false, false, false, true}), "L only the last share is the tail (the family closes its trace span after the CPU rows)");
    }
    {   // the cut of the read split shortens a batch
        St st;
        Hooks h;
        h.st = &st;
        h.cut_first = true;
        st.ring_n = 8, st.S = 8;
        st.stage_item.assign(8, -1);
        st.fl_layers = {0}, st.fl_T = {5};
        st.spec_k = 0, st.spec_il = 0, st.spec_begin = 0, st.n_spec = 4;
        for (int i = 0; i < 4; ++i) {
            FItem& it = add(st, 0, i, i);
            it.stage = st.take_stage();
        }
        std::vector<int> b(5, 0);
        for (int v = 0; v < 4; ++v) b[(size_t) v + 1] = b[(size_t) v] + 1;
        std::string err;
        CHK(st.layer(h, 0, 0, 0, b, err), err);
        CHK((h.batches == std::vector<std::pair<size_t, size_t>>{{0, 1}, {1, 4}}), "L the cut of the read split ends the first batch at item 1");
    }
    {   // no items, no VRAM slots: the tail share is still asked (the parent calls run_vram with an empty range)
        St st;
        Hooks h;
        h.st = &st;
        st.ring_n = 4, st.S = 4;
        st.stage_item.assign(4, -1);
        st.fl_layers = {0}, st.fl_T = {5};
        st.spec_k = 0, st.spec_il = 0;
        std::vector<int> b(2, 0);
        std::string err;
        CHK(st.layer(h, 0, 0, 0, b, err), err);
        CHK(h.batches.empty() && h.shares.size() == 1 && h.shares[0] == std::make_pair(0, 0), "L an empty layer: only the tail share");
        CHK(h.log.back() == "layer_end0-0", "L layer_end is last");
    }
    {   // the trim runs at the end of the layer
        St st;
        Hooks h;
        h.st = &st;
        st.ring_n = 4, st.S = 4;
        st.stage_item.assign(4, -1);
        st.fl_layers = {0}, st.fl_T = {5};
        st.spec_k = 0, st.spec_il = 0, st.spec_begin = 0;
        for (int i = 0; i < 5000; ++i) add(st, 0, i % 256, 0).left.store(0);
        st.n_spec = 0;
        st.n_read = st.n_dma = st.n_comp = 4990;
        st.base = 0;
        // n_comp 4990: the layer starts at spec_begin 0 but its items are all computed already: lb 0, le 5000, so the loop runs 10 items
        std::vector<int> b(2, 0);
        std::string err;
        for (size_t i = 0; i < 5000; ++i) st.fit(i).stage = -1;
        CHK(st.layer(h, 0, 0, 0, b, err), err);
        CHK(st.n_comp == 5000 && st.items.size() == 4096 && st.base == 904, "L the items that are done leave the queue at the end of the layer");
    }
}

// ---------------------------------------------------------------- F: the slot forms
static void case_forms() {
    St st;
    st.form = T::kRing;
    st.ring_n = 92;
    CHK(st.slot(0) == 0 && st.slot(91) == 91 && st.slot(92) == 0 && st.slot(200) == 200 % 92, "F RING: the slot is i modulo R");
    CHK(st.offset(200) == 0, "F RING: one body in a slot, offset 0");
    CHK(st.batch_end(159, 0) == 46 && st.batch_end(159, 46) == 92 && st.batch_end(159, 92) == 138 && st.batch_end(159, 138) == 159,
        "F RING: the batch of the ring");
    CHK(st.batch_end(3, 0) == 3, "F RING: the batch ends at the end of the visit");
    St one;
    one.ring_n = 1;
    CHK(one.batch_end(10, 0) == 1 && one.batch_end(10, 1) == 2, "F RING: a ring of 1 slot: batches of 1 item");
    CHK(st.window_end() == 0 + 92, "F RING: the window is n_comp + R");
    // BUFFERS: the chunks of one_stage::chunk, 2 buffers
    std::mt19937 rng(777);
    for (int round = 0; round < 50; ++round) {
        const int n = 1 + (int) (rng() % 30);
        std::vector<size_t> body((size_t) n);
        for (auto& x : body) x = 1000 + rng() % 9000;
        std::vector<int> staged;
        for (int e = 0; e < n; ++e) staged.push_back(e);
        const size_t buf = 10000 + rng() % 20000;
        std::vector<one_stage::Chunk> ch;
        one_stage::chunk(staged, body.data(), buf, ch);
        St b;
        b.set_buffers(2, ch);
        CHK(b.form == T::kBuffers && b.ring_n == 2, "F BUFFERS: 2 buffers");
        size_t i = 0;
        for (size_t c = 0; c < ch.size(); ++c)
            for (size_t j = 0; j < ch[c].eids.size(); ++j, ++i) {
                CHK(b.slot(i) == c % 2, "F BUFFERS: chunk c is in buffer c modulo 2");
                CHK(b.offset(i) == ch[c].offs[j], "F BUFFERS: the offset of a body is the offset that chunk gives");
            }
        CHK(i == (size_t) n, "F BUFFERS: all bodies placed");
        size_t i0 = 0;
        for (size_t c = 0; c < ch.size(); ++c) {
            CHK(b.batch_end((size_t) n, i0) == i0 + ch[c].eids.size(), "F BUFFERS: the batch is the chunk");
            i0 += ch[c].eids.size();
        }
        b.n_comp = 0;
        CHK(b.window_end() == (ch.size() > 1 ? ch[0].eids.size() + ch[1].eids.size() : ch[0].eids.size()), "F BUFFERS: the window is the next 2 chunks");
    }
}

// ---------------------------------------------------------------- Z: the replay of the read trace of record
struct IRow { int req, run, idx, il, e; char kind; int spec, un, bytes, lent; };
struct LRow { int req, run, k, il, T, kv, lb, le, nspec, nun; };
struct SRow { int req, run, il, a, b, rows; };
struct Trace {
    int ring_n = 0, staging = 0;
    std::vector<LRow> L;
    std::vector<IRow> I;
    std::vector<SRow> B, V;
};
static bool load_trace(const char* path, Trace* t) {
    std::ifstream f(path);
    if (!f) return false;
    std::string ln;
    while (std::getline(f, ln)) {
        if (ln.empty()) continue;
        if (ln[0] == '#') {
            const size_t a = ln.find("ring_n "), s = ln.find("staging ");
            if (a != std::string::npos) t->ring_n = std::atoi(ln.c_str() + a + 7);
            if (s != std::string::npos) t->staging = std::atoi(ln.c_str() + s + 8);
            continue;
        }
        std::vector<std::string> v;
        std::stringstream ss(ln);
        std::string x;
        while (std::getline(ss, x, '\t')) v.push_back(x);
        auto n = [&](size_t i) { return std::atoi(v[i].c_str()); };
        if (v[0] == "L" && v.size() == 11) t->L.push_back({n(1), n(2), n(3), n(4), n(5), n(6), n(7), n(8), n(9), n(10)});
        else if (v[0] == "I" && v.size() == 11) t->I.push_back({n(1), n(2), n(3), n(4), n(5), v[6][0], n(7), n(8), n(9), n(10)});
        else if (v[0] == "B" && v.size() == 7) t->B.push_back({n(1), n(2), n(3), n(4), n(5), n(6)});
        else if (v[0] == "V" && v.size() == 7) t->V.push_back({n(1), n(2), n(3), n(4), n(5), n(6)});
        else return false;
    }
    return f.eof() && t->ring_n > 0 && t->staging > 0 && !t->L.empty();
}

static const size_t kM[3] = {96, 64, 80};   // the 3 matrices of a toy body
static const int kNExp = 256;

struct Replay;
struct World {   // the fake card and the toy bodies
    size_t stride = kM[0] + kM[1] + kM[2];
    int R = 0, S = 0, fd = -1;
    std::vector<uint8_t> ring, staging;
    std::vector<int64_t> owner, ring_idx;
    std::vector<int> ev_busy;
    Queue* q = nullptr;
    std::map<std::pair<int, int>, char> kind;
    std::map<std::pair<int, int>, std::vector<uint8_t>> ram;
    static uint8_t pat(int il, int e, size_t i) { return (uint8_t) (il * 131 + e * 17 + (int) i * 7 + (int) (i >> 8)); }
    std::vector<uint8_t> body(int il, int e) const {
        std::vector<uint8_t> v(stride);
        for (size_t i = 0; i < stride; ++i) v[i] = pat(il, e, i);
        return v;
    }
    uint64_t file_off(int il, int e) const { return ((uint64_t) il * kNExp + (uint64_t) e) * stride; }
};

struct Rec { int64_t idx; int il, e; char kind; int spec, un; };
struct BRec { int il; size_t a, b; int rows; };
struct SRec { int il, a, b, rows; };

struct Replay {   // the port of the replay
    St& st;
    World& w;
    // the tables of the replay, by layer
    std::map<int, std::vector<int>>& host;
    std::map<int, std::vector<int>>& vs;
    std::map<int, int>& pv_n;
    std::map<int, std::vector<uint32_t>>& prof;
    std::map<int, int>& Tof;
    std::vector<Rec> recs;
    std::vector<BRec> batches;
    std::vector<SRec> shares;
    int n_tail = 0, n_loop = 0;
    std::vector<std::pair<int64_t, int>> copies;
    std::vector<int> ordinal_of;   // by item: the staging ordinal (-1 none)
    int cur_il = -1, rt_nspec = 0, n_wait = 0, bad_local = 0;
    const std::vector<int>* cur_b = nullptr;
    std::vector<std::string> faults;
    Replay(St& s, World& w_, std::map<int, std::vector<int>>& h, std::map<int, std::vector<int>>& v, std::map<int, int>& p,
           std::map<int, std::vector<uint32_t>>& pr, std::map<int, int>& t)
        : st(s), w(w_), host(h), vs(v), pv_n(p), prof(pr), Tof(t) {}
    void fault(const std::string& s) { if (faults.size() < 5) faults.push_back(s); }

    // the family places an item: the kind comes from the trace of record
    void place(int il, int e, int v, int k) {
        FItem& it = st.items.emplace_back();
        it.il = il, it.e = e, it.v = v, it.k = k;
        const char kd = w.kind.at({il, e});
        if (kd == 'R' || kd == 'F') {
            it.stage = st.take_stage();
            it.mem = kd == 'R';
            it.left.store(3);
            if (it.mem && !w.ram.count({il, e})) w.ram[{il, e}] = w.body(il, e);
        }
    }
    // ---- the pump hooks
    void release_ready() {}
    bool ring_idle(size_t, std::string&) { return true; }
    bool issue(FItem& it, size_t idx, std::string&) {
        const int s = it.stage;
        uint8_t* sb = w.staging.data() + (size_t) s * w.stride;
        w.owner[(size_t) s] = (int64_t) idx;
        Queue::Job jobs[3];
        size_t off = 0;
        for (int r = 0; r < 3; ++r) {
            Queue::Job& j = jobs[r];
            j = Queue::Job{};
            j.len = kM[r];
            j.dst = sb + off;
            j.left = &it.left;
            j.bad = &it.bad;
            if (it.mem) j.mem = w.ram.at({it.il, it.e}).data() + off;
            else {
                j.fd = w.fd;
                j.off = w.file_off(it.il, it.e) + off;
                j.exact = true;
            }
            off += kM[r];
        }
        w.q->push(jobs, 3);
        return true;
    }
    int stage_free(int slot, std::string&) {
        if (w.ev_busy[(size_t) slot] > 0) {
            --w.ev_busy[(size_t) slot];
            return 0;
        }
        return 1;
    }
    bool copy_in(FItem& it, size_t r, std::string&) {
        const int64_t idx = (int64_t) st.n_dma;
        if (it.left.load() != 0) fault("an item was DMA'd before its reads were done");
        if (w.owner[(size_t) it.stage] != idx) fault("the staging slot of item " + std::to_string(idx) + " was written again before its DMA");
        if (idx >= (int64_t) w.R && st.n_comp + 0 <= (size_t) idx - (size_t) w.R) fault("a ring slot was written before its last item was computed");
        std::memcpy(w.ring.data() + r * w.stride, w.staging.data() + (size_t) it.stage * w.stride, w.stride);
        w.ring_idx[r] = idx;
        copies.push_back({idx, (int) r});
        w.ev_busy[(size_t) it.stage] = 2;
        return true;
    }
    void kick() {}
    // ---- the hooks of the layer
    void layer_begin() { rt_nspec = st.n_spec; }
    void rest(int k, int il, const std::vector<int>& b) {
        cur_b = &b;
        st.count_unpicked(b);
        st.rest(host.at(il), vs.at(il).data(), pv_n.at(il), b, [](int) { return false; }, [&](int e, int v) { place(il, e, v, k); });
    }
    bool cpu_start(const std::vector<int>&, std::string&) { return true; }
    void spec(int k2, int il2, int) {
        const int T0 = Tof.at(il2);
        const double picks = 2000.0;   // (a synthetic profile: the chances stay apart in double, so the order of the likely ones is the order of the trace)
        (void) T0;
        const size_t cap = (size_t) (st.S + st.ring_n);
        const bool early = st.early(0.2);
        auto pick = [&](std::vector<int>* c) {
            T::pick_by_chance(prof.at(il2).data(), kNExp, host.at(il2), picks, 0.9, early, cap, [](int, double) { return false; }, c);
        };
        st.spec(k2, il2, pv_n.at(il2), host.at(il2), kNExp, vs.at(il2).data(), pick, [&](int e, int v) { place(il2, e, v, k2); });
    }
    bool lane_post(std::string&) { return true; }
    void trace_begin(size_t, size_t) {}
    size_t cut(size_t, size_t i1) { return i1; }
    bool wait_reads(std::string&) {
        ++n_wait;
        if (st.n_read > st.n_dma) w.q->wait_any(500);
        else {
            const FItem& it = st.fit(st.n_read);
            if (it.stage >= 0) w.ev_busy[(size_t) it.stage] = 0;
        }
        return true;
    }
    bool batch(size_t i0, size_t i1, std::string&) {
        const std::vector<int>& b = *cur_b;
        std::vector<int> bc(i1 - i0 + 1);
        const int rows = st.batch_bounds(i0, i1, b, bc.data());
        if (rows > 0) {
            for (size_t i = i0; i < i1; ++i) {
                const FItem& it = st.fit(i);
                const size_t r = i % (size_t) w.R;
                if (w.ring_idx[r] != (int64_t) i) fault("ring slot " + std::to_string(r) + " does not hold item " + std::to_string(i));
                const std::vector<uint8_t> want = w.body(it.il, it.e);
                if (std::memcmp(w.ring.data() + r * w.stride, want.data(), w.stride) != 0) fault("the bytes of item " + std::to_string(i) + " are wrong in the ring");
            }
            batches.push_back({cur_il, i0, i1, rows});
        }
        return true;
    }
    bool mark_done(size_t, size_t, std::string&) { return true; }
    bool vram(int v0, int v1, bool tail, std::string&) {
        const std::vector<int>& b = *cur_b;
        ++(tail ? n_tail : n_loop);
        shares.push_back({cur_il, v0, v1, b[(size_t) v1] - b[(size_t) v0]});
        return true;
    }
    bool cpu_end(std::string&) { return true; }
    bool lane_land(std::string&) { return true; }
    void layer_end(size_t lb, size_t le) {
        const std::vector<int>& b = *cur_b;
        for (size_t i = lb; i < le; ++i) {
            const FItem& it = st.fit(i);
            const bool spec = i < lb + (size_t) std::max(0, rt_nspec), un = spec && b[(size_t) it.v + 1] == b[(size_t) it.v];
            recs.push_back({(int64_t) i, it.il, it.e, T::flow_kind(it.direct, it.pin, it.after, it.stage, it.mem), spec ? 1 : 0, un ? 1 : 0});
            ordinal_of.push_back(it.stage);
        }
    }
};

static int replay_trace(const Trace& tr, const char* what, const char* toy_path) {
    int n_layers = 0;
    std::map<int, std::vector<const LRow*>> reqs;   // req -> its layers in order
    for (const LRow& l : tr.L) reqs[l.req].push_back(&l);
    World w;
    w.R = tr.ring_n, w.S = tr.staging;
    w.ring.assign((size_t) w.R * w.stride, 0), w.staging.assign((size_t) w.S * w.stride, 0);
    w.owner.assign((size_t) w.S, -1), w.ring_idx.assign((size_t) w.R, -1), w.ev_busy.assign((size_t) w.S, 0);
    w.fd = ::open(toy_path, O_RDONLY);
    if (w.fd < 0) {
        CHK(false, "Z the toy file does not open");
        return 0;
    }
    Queue q(3);
    w.q = &q;
    for (auto& kv : reqs) {
        const int req = kv.first;
        w.kind.clear();   // (the kind of an expert changes from one read to the next: it was in the RAM store in one and not in the other)
        for (const IRow& r : tr.I)
            if (r.req == req) w.kind[{r.il, r.e}] = r.kind;
        std::map<int, std::vector<int>> host, vs;
        std::map<int, int> pv_n, Tof;
        std::map<int, std::vector<uint32_t>> prof;
        std::map<int, std::vector<const IRow*>> items;
        std::map<int, std::vector<const SRow*>> Bs, Vs;
        for (const IRow& r : tr.I)
            if (r.req == req) items[r.il].push_back(&r);
        for (const SRow& r : tr.B)
            if (r.req == req) Bs[r.il].push_back(&r);
        for (const SRow& r : tr.V)
            if (r.req == req) Vs[r.il].push_back(&r);
        std::vector<int> layers;
        for (const LRow* l : kv.second) {
            const int il = l->il;
            layers.push_back(il);
            Tof[il] = l->T;
            pv_n[il] = Vs[il].empty() ? 0 : Vs[il].back()->b;
            std::vector<char> in((size_t) kNExp, 0);
            for (const IRow* r : items[il]) in[(size_t) r->e] = 1;
            for (int e = 0; e < kNExp; ++e)
                if (in[(size_t) e] || e % 7 == 3) host[il].push_back(e);   // (experts that no item uses: slots with no rows)
            vs[il].assign((size_t) kNExp, -1);
            // the profile: the likely ones in the order of the trace have the largest chances; the others are far below the likely share
            prof[il].assign((size_t) kNExp, 1u);
            int j = 0;
            for (const IRow* r : items[il])
                if (r->spec) prof[il][(size_t) r->e] = 1000000u - 2000u * (uint32_t) j++;
        }
        St st;
        st.S = w.S, st.ring_n = w.R;
        st.stage_item.assign((size_t) w.S, -1);
        st.fl_layers = layers;
        st.fl_T = {kv.second[0]->T};
        Replay rp(st, w, host, vs, pv_n, prof, Tof);
        std::fill(w.owner.begin(), w.owner.end(), -1);
        std::fill(w.ring_idx.begin(), w.ring_idx.end(), -1);
        std::fill(w.ev_busy.begin(), w.ev_busy.end(), 0);
        std::string err;
        rp.spec(0, layers[0], 0);   // the run starts with the likely items of the first layer, then one pump
        CHK(st.pump(rp, err), "Z the first pump");
        for (const LRow* l : kv.second) {
            const int il = l->il;
            // the bounds of the rows by virtual slot, made from the trace: the rows of a batch are put on its first picked item
            const std::vector<int>& vsl = vs.at(il);
            std::vector<int> rows((size_t) pv_n[il] + host[il].size() + 1, 0);
            for (const SRow* s : Vs[il])
                if (s->rows > 0) rows[(size_t) s->a] += s->rows;
            for (const SRow* bs : Bs[il]) {
                std::vector<const IRow*> picked;
                for (const IRow* r : items[il])
                    if (r->idx >= bs->a && r->idx < bs->b && !r->un) picked.push_back(r);
                if ((int) picked.size() > bs->rows) {
                    CHK(false, "Z a batch of the trace has fewer rows than picked items");
                    continue;
                }
                for (size_t m = 0; m < picked.size(); ++m)
                    rows[(size_t) vsl[(size_t) picked[m]->e]] = m == 0 ? bs->rows - ((int) picked.size() - 1) : 1;
            }
            for (const IRow* r : items[il])
                if (!r->spec && r->un == 0 && rows[(size_t) vsl[(size_t) r->e]] == 0) {
                    // a rest item that no batch row covers: the trace holds no batch for it (its batch has rows = 0): a fault of the fixture
                    CHK(false, "Z a picked item is in no batch of the trace");
                }
            std::vector<int> b(rows.size() + 1, 0);
            for (size_t v = 0; v < rows.size(); ++v) b[v + 1] = b[v] + rows[v];
            rp.cur_il = il;
            err.clear();
            if (!st.layer(rp, l->k, il, pv_n[il], b, err)) {
                CHKS(false, "Z the layer fails", err);
                break;
            }
            ++n_layers;
        }
        for (const std::string& f : rp.faults) CHKS(false, "Z the fake card saw a fault", f);
        // compare: the items
        std::vector<const IRow*> want_items;
        for (const LRow* l : kv.second)
            for (const IRow* r : items[l->il]) want_items.push_back(r);
        CHK(rp.recs.size() == want_items.size(), "Z the same number of items as the trace");
        size_t n_ok = 0, ord = 0;
        std::vector<int> ordinal;   // the staging ordinal of the staged items of the trace
        long staged_before = 0;
        for (size_t i = 0; i < std::min(rp.recs.size(), want_items.size()); ++i) {
            const Rec& g = rp.recs[i];
            const IRow& t = *want_items[i];
            const bool same = g.idx == t.idx && g.il == t.il && g.e == t.e && g.kind == t.kind && g.spec == t.spec && g.un == t.un;
            if (same) ++n_ok;
            else if (n_ok + 3 > i) CHKS(false, "Z an item differs from the trace",
                                       "item " + std::to_string(t.idx) + " want layer " + std::to_string(t.il) + " expert " + std::to_string(t.e) + " " +
                                           t.kind + " spec " + std::to_string(t.spec) + " un " + std::to_string(t.un) + " got layer " + std::to_string(g.il) +
                                           " expert " + std::to_string(g.e) + " " + g.kind + " spec " + std::to_string(g.spec) + " un " + std::to_string(g.un));
            // the slot of the item: ring slot idx % R (the copies), staging slot = the ordinal of the staged items % S
            const bool staged = t.kind == 'R' || t.kind == 'F' || t.kind == 'C';
            const int want_stage = staged ? (int) (staged_before % w.S) : -1;
            if (staged) ++staged_before;
            if (rp.ordinal_of[i] != want_stage && ord < 3) {
                ++ord;
                CHKS(false, "Z the staging slot of an item is not the ordinal of the staged items", "item " + std::to_string(t.idx));
            }
        }
        CHK(n_ok == want_items.size(), "Z each item (index, layer, expert, kind, likely, unpicked) is equal to the trace");
        // the ring slot of each item
        CHK(rp.copies.size() == want_items.size(), "Z each item was DMA'd one time");
        size_t n_ring = 0;
        for (const auto& c : rp.copies)
            if (c.second == (int) (c.first % w.R)) ++n_ring;
        CHK(n_ring == rp.copies.size(), "Z the ring slot of each item is its index modulo R");
        // the batches
        std::vector<BRec> want_b;
        for (const LRow* l : kv.second)
            for (const SRow* s : Bs[l->il]) want_b.push_back({l->il, (size_t) s->a, (size_t) s->b, s->rows});
        bool same_b = rp.batches.size() == want_b.size();
        for (size_t i = 0; same_b && i < want_b.size(); ++i)
            same_b = rp.batches[i].il == want_b[i].il && rp.batches[i].a == want_b[i].a && rp.batches[i].b == want_b[i].b && rp.batches[i].rows == want_b[i].rows;
        CHK(same_b, "Z the batch bounds and rows are equal to the B rows of the trace");
        std::vector<SRec> want_v, got_v;
        for (const LRow* l : kv.second)
            for (const SRow* s : Vs[l->il]) want_v.push_back({l->il, s->a, s->b, s->rows});
        for (const SRec& s : rp.shares)
            if (s.b > s.a) got_v.push_back(s);
        bool same_v = got_v.size() == want_v.size();
        for (size_t i = 0; same_v && i < want_v.size(); ++i)
            same_v = got_v[i].il == want_v[i].il && got_v[i].a == want_v[i].a && got_v[i].b == want_v[i].b && got_v[i].rows == want_v[i].rows;
        CHK(same_v, "Z the VRAM shares are equal to the V rows of the trace");
        CHK(rp.n_tail == (int) kv.second.size(), "Z each layer asks for one tail share");
        // the layers: lb, le, n_spec
        std::printf("FLOW-LIFT Z %s: request %d: %zu layers, %zu items, %zu batches, %zu shares equal to the trace; %d waits for a read\n", what, req,
                    kv.second.size(), want_items.size(), want_b.size(), want_v.size(), rp.n_wait);
    }
    ::close(w.fd);
    return n_layers;
}

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::printf("use: flow_lift_test <trace slice> <toy file> [<full trace slice>]\n");
        return 2;
    }
    {   // the toy file: the body of (layer, expert) at file_off
        World wf;
        FILE* f = std::fopen(argv[2], "wb");
        if (f == nullptr) {
            std::printf("FAIL FLOW-LIFT: the toy file does not open\n");
            return 2;
        }
        for (int il = 0; il < 48; ++il)
            for (int e = 0; e < kNExp; ++e) {
                const std::vector<uint8_t> b = wf.body(il, e);
                std::fwrite(b.data(), 1, b.size(), f);
            }
        std::fclose(f);
    }
    std::setvbuf(stdout, nullptr, _IOLBF, 0);   // (a changed header can stop the program: the lines before it stay)
    case_kind_stage_next();
    case_pick();
    case_spec_rest();
    case_pump();
    case_layer();
    case_forms();
    Trace tr;
    const bool loaded = load_trace(argv[1], &tr);
    CHK(loaded, "Z the fixture loads");
    if (loaded) CHK(replay_trace(tr, "fixture", argv[2]) == 12, "Z 12 layers (4 layers of 3 reads)");
    if (argc > 3) {
        Trace full;
        const bool have_full = load_trace(argv[3], &full);
        CHK(have_full, "Z the required full trace loads");
        if (have_full) CHK(replay_trace(full, "full trace", argv[2]) == 120, "Z 120 layers (40 layers of 3 reads)");
    }
    if (bad != 0) {
        std::printf("FAIL FLOW-LIFT: %d checks failed\n", bad);
        return 1;
    }
    std::printf("FLOW-LIFT: all checks hold\n");
    return 0;
}
