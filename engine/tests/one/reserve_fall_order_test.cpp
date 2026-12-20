// reserve_fall_order_test.cpp - U-B3a-4h changes 1 to 4 (ESC-REH6-P3.md 3.2) + INK-MOVER-CORE Gap 1: behavior and source order of the fall path in core/one_mover.hpp. ASD-STE100. Host test, no CUDA, no card.
// Usage: reserve_fall_order_test ONE_MOVER_HPP
// Build: g++ -std=c++17 -Wall -Wextra -Werror -I src -I src/one/core reserve_fall_order_test.cpp
#include <cstdio>
#include <string>
#include <vector>
#include "one_mover.hpp"

namespace M = strata::one::mover;

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { ++g_fail; std::printf("FAIL line %d: ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } else { std::printf("ok   "); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static std::string slurp(const std::string& p) {
    std::string s; std::FILE* f = std::fopen(p.c_str(), "rb"); if (!f) return s;
    char b[8192]; size_t n; while ((n = std::fread(b, 1, sizeof b, f)) > 0) s.append(b, n);
    std::fclose(f); return s;
}
static const size_t NP = std::string::npos;
// the text of a free/inline function in one_mover.hpp: from its head to the first line "}\n" (at column 0) after it
static std::string fn_body(const std::string& src, const char* head) {
    const size_t a = src.find(head);
    if (a == NP) return std::string();
    const size_t b = src.find("\n}\n", a);
    return b == NP ? std::string() : src.substr(a, b - a);
}

static void run_behavioral_checks() {
    const int64_t MiB = 1048576;
    std::vector<std::string> events;
    double free_mib = 277.0;
    int graphs_cnt = 14;
    int slab_state[2] = {one_plan::kDemoted, one_plan::kDemoted};
    int64_t slab_bytes[2] = {236 * MiB, 184 * MiB};
    bool t1s_ready = true;
    int t1_experts = 2;

    M::FallState fs;
    fs.res_ready = true;
    fs.active_ok = true;
    fs.res_n_last = 2;
    fs.hiwater = 9942;
    fs.base = 18176;
    fs.reserve_b = 96 * MiB;
    fs.reserve_after_b = 96 * MiB;
    fs.dyn = true;
    fs.t1stage_b = 32 * MiB;
    fs.slot_mib = 160.0;
    fs.graph_cap_slots = 2.0;

    auto make_rs = [&](int64_t reserve_b, int64_t, int qd) -> one_plan::ReserveState {
        one_plan::ReserveState rs;
        rs.v_clean_b = 554 * MiB;
        rs.free_b = static_cast<int64_t>(free_mib * static_cast<double>(MiB));
        rs.reserve_b = reserve_b;
        rs.g_swap_b = 16 * MiB;
        rs.step_move_b = 0;
        rs.t1stage_b = t1s_ready ? 32 * MiB : 0;
        rs.queue_depth = qd;
        for (int i = 0; i < 2; ++i) {
            one_plan::SlabIn x;
            x.bytes = slab_bytes[i];
            x.state = slab_state[i];
            rs.slabs.push_back(x);
        }
        return rs;
    };

    M::FallCallbacks cb;
    cb.vfree_mib = [&]() { events.push_back("vfree"); return free_mib; };
    cb.graph_count = [&]() { return graphs_cnt; };
    cb.prune_graphs = [&](int s_new) {
        events.push_back("prune:" + std::to_string(s_new));
        int old = graphs_cnt;
        graphs_cnt = s_new;
        return old - graphs_cnt;
    };
    cb.lend_rings = [&]() -> size_t { events.push_back("lend"); return 0; };
    cb.lent_bytes = [&]() -> size_t { return 0; };
    cb.shrink_kv = [&](int64_t c_tok) -> int64_t { events.push_back("shrink:" + std::to_string(c_tok)); return 0; };
    cb.build_state = [&](int64_t rb, int64_t c_tok, int qd) { return make_rs(rb, c_tok, qd); };
    cb.sync_device = [&]() { events.push_back("sync"); };
    cb.clear_graphs = [&]() { events.push_back("clear_graphs"); graphs_cnt = 0; free_mib = 404.0; };
    cb.trim_graph_mem = [&]() { events.push_back("trim_graph"); };
    cb.free_t1stage = [&]() { events.push_back("free_t1stage"); t1s_ready = false; };
    cb.n_slabs = [&]() { return 2; };
    cb.slab_demoted = [&](int i) { return slab_state[i] == one_plan::kDemoted; };
    cb.promote_slab = [&](int i) {
        events.push_back("promote:" + std::to_string(i));
        slab_state[i] = one_plan::kResident;
        if (i == 0) t1_experts = 0;
        return true;
    };
    cb.ensure_rise = [&](int n_new, int64_t c_tok, int64_t) {
        events.push_back("rise:" + std::to_string(n_new) + ":" + std::to_string(c_tok));
        return 0;
    };
    cb.on_same_n = [&](int n_new, int64_t c_tok) {
        events.push_back("same:" + std::to_string(n_new) + ":" + std::to_string(c_tok));
    };

    // 1. release_runtime_memory direct order
    free_mib = 277.0; graphs_cnt = 14;
    M::release_runtime_memory(cb);
    CHECK(events.size() == 3 && events[0] == "sync" && events[1] == "clear_graphs" && events[2] == "trim_graph",
          "behavior release_runtime_memory: sync -> clear_graphs -> trim_graph");

    // 2. held fall preserves res_n_last = old (no prune/lend/shrink/release/promote)
    events.clear();
    free_mib = 277.0; graphs_cnt = 14; slab_state[0] = one_plan::kDemoted; slab_state[1] = one_plan::kDemoted; t1s_ready = true; t1_experts = 2;
    M::reserve_session_change(fs, cb, 1, /*queue_depth=*/2);
    CHECK(fs.res_n_last == 2 && fs.res_held_last && events.empty(), "behavior held fall: queue_depth > 0 keeps res_n_last=2 and calls nothing");

    // 3. unheld fall (N 2 -> 1): vfree -> prune -> lend -> shrink(max(hiwater,base)) -> release(sync,clear,trim) -> promote(1) -> free_t1stage -> promote(0)
    events.clear();
    free_mib = 277.0; graphs_cnt = 14; slab_state[0] = one_plan::kDemoted; slab_state[1] = one_plan::kDemoted; t1s_ready = true; t1_experts = 2;
    M::reserve_session_change(fs, cb, 1, /*queue_depth=*/0);
    CHECK(fs.res_n_last == 1 && !fs.res_held_last, "behavior unheld fall: N becomes 1");
    auto idx_of = [&](const std::string& pfx) -> int {
        for (size_t i = 0; i < events.size(); ++i) if (events[i].rfind(pfx, 0) == 0) return static_cast<int>(i);
        return -1;
    };
    const int iv = idx_of("vfree"), ip = idx_of("prune:"), il = idx_of("lend"), is = idx_of("shrink:18176");
    const int isy = idx_of("sync"), ic = idx_of("clear_graphs"), it = idx_of("trim_graph");
    const int ip1 = idx_of("promote:1"), ift = idx_of("free_t1stage"), ip0 = idx_of("promote:0");
    CHECK(iv >= 0 && ip > iv && il > ip && is > il && isy > is && ic > isy && it > ic && ip1 > it && ift > ip1 && ip0 > ift,
          "behavior full fall order: vfree -> prune -> lend -> shrink -> sync -> clear_graphs -> trim -> promote(1) -> free_t1stage -> promote(0)");

    // 4. rise keeps max(hiwater, base)
    events.clear();
    M::reserve_session_change(fs, cb, 2, 0);
    CHECK(fs.res_n_last == 2 && events.size() == 1 && events[0] == "rise:2:18176", "behavior rise: C = max(hiwater, base) = 18176");
}

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: reserve_fall_order_test ONE_MOVER_HPP\n"); return 64; }
    run_behavioral_checks();
    const std::string src = slurp(argv[1]);
    CHECK(!src.empty(), "one_mover.hpp read (%zu bytes)", src.size());
    // change 2: the session change plans a fall with hiwater
    const std::string sc = fn_body(src, "inline FallResult reserve_session_change(");
    CHECK(!sc.empty(), "reserve_session_change found in one_mover.hpp");
    CHECK(sc.find("one_plan::session_ctx(n_now, old, s.hiwater, s.base)") != NP, "change 2: the context of a session change comes from one_plan::session_ctx (a fall: hiwater)");
    CHECK(sc.find("std::max<int64_t>(s.hiwater, s.base)") == NP && sc.find("std::max<int64_t>(hiwater, base)") == NP,
          "change 2: reserve_session_change has no max(hiwater, base) of its own");
    // changes 1 and 3 and 4: the fall
    const std::string fb = fn_body(src, "inline FallResult on_session_close_reserve(");
    CHECK(!fb.empty(), "on_session_close_reserve found in one_mover.hpp");
    const size_t p_plan = fb.find("one_plan::fall_plan(rs2");
    const size_t p_due = fb.find("one_plan::release_due(");
    const size_t p_rel = fb.find("release_runtime_memory(");
    const size_t p_plan2 = fb.find("one_plan::fall_plan(rs3");
    const size_t p_more = fb.find("one_plan::more_promotes(");
    const size_t p_loop = fb.find("cb.promote_slab(");
    const size_t p_free = fb.find("cb.free_t1stage()");
    CHECK(p_plan != NP && p_due != NP && p_rel != NP && p_plan2 != NP && p_more != NP && p_loop != NP && p_free != NP,
          "the fall has the plan, the release check, the release, the second plan, the choice and the promote loop");
    CHECK(p_plan != NP && p_due != NP && p_plan < p_due, "change 3: the release check stands after the first plan");
    CHECK(p_due != NP && p_rel != NP && p_due < p_rel, "change 3: the release runs only after the check");
    CHECK(p_rel != NP && p_plan2 != NP && p_rel < p_plan2, "change 3: the plan is made again after the release");
    CHECK(p_plan2 != NP && p_more != NP && p_more > p_plan2 && p_loop != NP && p_more < p_loop, "change 3: the plan that promotes more slabs is chosen before the first promote");
    CHECK(p_free != NP && p_loop != NP && p_free < p_loop, "change 1: the first free_t1stage() stands before the promote of the last slab");
    CHECK(fb.find("done + 1 == o2.n_promote") != NP, "change 1: that free_t1stage() runs for the last slab of the plan only");
    CHECK(fb.find("fall_trace_tail(vf_before, vf_pruned, vf_shrunk, vf_released, graphs_before, graphs_after") != NP, "change 4: the fall line ends with the new fields");
    const size_t p_v0 = fb.find("cb.vfree_mib()"), p_prune = fb.find("cb.prune_graphs(S_new)");
    CHECK(p_v0 != NP && p_prune != NP && p_v0 < p_prune, "change 4: the free VRAM is read before the graph prune");
    CHECK(fb.find("cb.shrink_kv(std::max<int64_t>(C_new, s.base))") != NP, "change 2: the KV shrink keeps its old target (max(C_new, base))");
    // change 3: the release
    const std::string rr = fn_body(src, "inline void release_runtime_memory(");
    CHECK(!rr.empty(), "release_runtime_memory found in one_mover.hpp");
    const size_t q_sync = rr.find("cb.sync_device()"), q_clr = rr.find("cb.clear_graphs()"), q_trim = rr.find("cb.trim_graph_mem");
    CHECK(q_sync != NP && q_clr != NP && q_trim != NP && q_sync < q_clr && q_clr < q_trim,
          "change 3: synchronize, clear the graphs, trim the graph memory: in this order");
    std::printf(g_fail == 0 ? "PASS reserve_fall_order_test: 0 fault(s)\n" : "FAIL reserve_fall_order_test: %d fault(s)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
