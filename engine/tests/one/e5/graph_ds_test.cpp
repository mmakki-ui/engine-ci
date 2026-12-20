// graph_ds_test.cpp - case A of GRAPH-DS.sh (unit U-GRAPH-DS, plan row 40): the base block of lever 2a of DeepSeek and the new block, over ONE fake CUDA runtime. ASD-STE100.
// The two blocks are TEXT: GRAPH-DS.sh cuts them out of ds4_model.cu (the base from `git show <pin>`, the new from the tree) and writes old_block.inc, new_block.inc,
// old_teardown.inc, new_teardown.inc. The harness compiles each one inside a small stand-in of Impl. Each driver call and each region call writes a line to fake::log.
// For each seed both sides get the same random calls and the same faults. The two logs, the two texts of stderr and the two results must be equal.
// The abort of the stuck stream is a throw (GRAPH-DS.sh replaces the text std::abort() in both blocks by fake_abort()).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>
#include "graph_ds_cuda_stub.h"
#include "one/core/one_graph_cache.hpp"
#undef stderr
#define stderr (fake::err)
#define DS4_AG_CUDA 1

struct Layer { int il = 1; bool mtp = false; int eg = -1; int nm = 1; };
struct WinPlan { int nrow = 0; bool par = false; bool async = true; };
struct Dev { int id = 0; cudaStream_t st = nullptr; };
struct Geo { int nl = 40; };
static double g_clock = 0;
static double now_ms() { g_clock += 0.25; return g_clock; }
struct FakeAbort {};
[[noreturn]] static void fake_abort() { throw FakeAbort{}; }

namespace ns_old {
struct Impl {
    std::vector<Dev> devs; bool par = false; Geo g; int ilv_phase = 0; const void* dump_s = nullptr; bool prof2_on = false;
#include "old_block.inc"
    void teardown() {
#include "old_teardown.inc"
    }
    long long calls() const { return ag_calls; }
};
}
namespace ns_new {
struct Impl {
    std::vector<Dev> devs; bool par = false; Geo g; int ilv_phase = 0; const void* dump_s = nullptr; bool prof2_on = false;
#include "new_block.inc"
    void teardown() {
#include "new_teardown.inc"
    }
    long long calls() const { return ag_calls; }
};
}

struct Cover { long calls = 0, direct_inelig = 0, launches = 0, refills = 0, made = 0, warm = 0, busy = 0, direct_fail = 0, fallbacks = 0, other_topo = 0, replaced = 0;
               long msg_begin = 0, msg_region = 0, msg_end = 0, msg_nodes = 0, msg_inst = 0, msg_launch = 0, msg_record = 0, aborts = 0, mode_off = 0, mode2 = 0, teardown_destroy = 0, long_seeds = 0; };
static Cover cov;

template <class I>
static std::string run_side(unsigned seed, std::vector<std::string>& log_out, bool count) {
    std::mt19937 scn(seed * 2654435761u + 17u);
    const unsigned kind = seed % 7u;
    const bool is_long = seed % 400u == 0u;
    const unsigned faults = kind == 0 ? 0u : kind == 1 ? 9u : kind == 2 ? 25u : kind == 3 ? 60u : kind == 4 ? 250u : kind == 5 ? 0u : 40u;
    const unsigned busy = 2u + (unsigned)(scn() % 4u), upd = 2u + (unsigned)(scn() % 4u);
    const unsigned stuck = (kind == 6u || seed % 11u == 0u) ? 40u : 0u;
    const unsigned region_bad = (kind == 3u || kind == 6u) ? 30u : 0u;
    fake::reset(seed, faults, busy, stuck, upd);
    g_clock = 0;
    char* buf = nullptr; size_t blen = 0;
    fake::err = open_memstream(&buf, &blen);
    static const char* const sync_names[] = {"DS4_CARD28_CHECK", "DS4_MLP_CHECK", "DS4_SPARSE2_CHECK", "DS4_TAIL_CHECK", "DS4_KVW_CHECK", "DS4_XQ_CHECK"};
    for (const char* n : sync_names) unsetenv(n);
    const unsigned m = (unsigned)(scn() % 10u);
    if (m == 0u) unsetenv("DS4_ATTN_GRAPH"); else if (m == 1u) setenv("DS4_ATTN_GRAPH", "2", 1); else if (m == 2u) setenv("DS4_ATTN_GRAPH", "7", 1); else setenv("DS4_ATTN_GRAPH", "1", 1);
    if (scn() % 25u == 0u) setenv(sync_names[scn() % 6u], "1", 1);
    I im;
    im.devs.push_back(Dev{0, reinterpret_cast<cudaStream_t>(7)});
    if (scn() % 30u == 0u) im.devs.push_back(Dev{1, reinterpret_cast<cudaStream_t>(8)});
    const int n_il = is_long ? 39 : 1 + (int)(scn() % 3u), n_T = is_long ? 5 : 1 + (int)(scn() % 2u);
    const int n_calls = is_long ? 4000 : 30 + (int)(scn() % 60u);
    (void) im.ag_mode();   // (the load)
    std::string res;
    try {
        for (int i = 0; i < n_calls; ++i) {
            Layer l0, l;
            l.il = 1 + (int)(scn() % (unsigned)n_il) * (is_long ? 1 : 7);
            int T = 1 + (int)(scn() % (unsigned)n_T);
            WinPlan wp;
            const unsigned odd = (unsigned)(scn() % 40u);
            if (odd == 0u) l.mtp = true; else if (odd == 1u) l.eg = 3; else if (odd == 2u) l.il = 0; else if (odd == 3u) wp.nrow = 1;
            else if (odd == 4u) wp.async = false; else if (odd == 5u) T = 0; else if (odd == 6u) T = 6; else if (odd == 7u) wp.par = true; else if (odd == 8u) l0.nm = 2;
            std::string err = "e" + std::to_string(i);
            auto region = [&]() -> bool {
                fake::log.push_back("region");
                const bool bad = fake::hit(region_bad);
                if (bad) err = "region failed " + std::to_string(i);
                return !bad;
            };
            const long long c0 = im.calls();
            const bool r = im.ag_run(l0, l, im.devs[0], T, wp, region, err);
            if (count && im.calls() == c0) ++cov.direct_inelig;
            fake::log.push_back(std::string("ret ") + (r ? "1" : "0") + " err " + err);
        }
        if (im.calls() > 0) im.ag_say(true);   // (~Impl: its counts at the end)
        im.teardown();
    } catch (const FakeAbort&) {
        fake::log.push_back("ABORT");
        if (count) ++cov.aborts;
    }
    std::fflush(fake::err);
    fclose(fake::err);
    fake::err = nullptr;
    res = std::string(buf, blen);
    free(buf);
    log_out = fake::log;
    return res;
}

static long num_before(const std::string& s, const char* tag) {   // the integer that stands before `tag` in the last report line
    const size_t at = s.rfind(tag);
    if (at == std::string::npos) return 0;
    size_t b = at;
    while (b > 0 && s[b - 1] == ' ') --b;
    size_t a = b;
    while (a > 0 && s[a - 1] >= '0' && s[a - 1] <= '9') --a;
    return a < b ? std::strtol(s.substr(a, b - a).c_str(), nullptr, 10) : 0;
}
static bool has(const std::string& s, const char* t) { return s.find(t) != std::string::npos; }

static void count_text(const std::string& s, const std::vector<std::string>& log) {
    if (has(s, "cudaStreamBeginCapture failed")) ++cov.msg_begin;
    if (has(s, "a launch inside the capture failed")) ++cov.msg_region;
    if (has(s, "cudaStreamEndCapture failed")) ++cov.msg_end;
    if (has(s, "cudaGraphGetNodes failed")) ++cov.msg_nodes;
    if (has(s, "cudaGraphInstantiate failed")) ++cov.msg_inst;
    if (has(s, "cudaGraphLaunch failed")) ++cov.msg_launch;
    if (has(s, "cudaEventRecord failed")) ++cov.msg_record;
    if (has(s, "OFF - ")) ++cov.mode_off;
    if (has(s, "no graphs; the eligible calls")) ++cov.mode2;
    const size_t at = s.rfind("eligible calls: ");
    if (at != std::string::npos && has(s, "at the end")) {
        const std::string t = s.substr(s.rfind('\n', at) == std::string::npos ? 0 : s.rfind('\n', at));
        cov.calls += num_before(t, " eligible calls");
        cov.launches += num_before(t, " graph launches");
        cov.refills += num_before(t, " graphs refilled");
        cov.made += num_before(t, " made)");
        cov.warm += num_before(t, " a key's first");
        cov.busy += num_before(t, " no idle graph or no room");
        cov.direct_fail += num_before(t, " counted only or after a failure");
        cov.fallbacks += num_before(t, " fallbacks");
        cov.other_topo += num_before(t, " refills met another topology");
        const long made = num_before(t, " made)"), kept = num_before(t, " graphs kept");
        if (made > kept) cov.replaced += made - kept;
    }
    for (const std::string& l : log) if (l.rfind("edestroy", 0) == 0) { ++cov.teardown_destroy; break; }
}

static int g_fail = 0;
static void differ(unsigned seed, const char* what, const std::vector<std::string>& a, const std::vector<std::string>& b) {
    if (++g_fail > 3) return;
    std::printf("FAIL GRAPH-DS A: seed %u: %s: the base made %zu lines, the new block %zu\n", seed, what, a.size(), b.size());
    for (size_t i = 0; i < a.size() || i < b.size(); ++i)
        if (i >= a.size() || i >= b.size() || a[i] != b[i]) { std::printf("  first difference at line %zu: base '%s' new '%s'\n", i, i < a.size() ? a[i].c_str() : "-", i < b.size() ? b[i].c_str() : "-"); break; }
}

int main(int argc, char** argv) {
    const unsigned n_seeds = argc > 1 ? (unsigned)std::atoi(argv[1]) : 6000u;
    for (unsigned seed = 1; seed <= n_seeds; ++seed) {
        std::vector<std::string> la, lb;
        const std::string ta = run_side<ns_old::Impl>(seed, la, true);   // (the count is read from the base side only)
        const std::string tb = run_side<ns_new::Impl>(seed, lb, false);
        if (seed % 400u == 0u) ++cov.long_seeds;
        count_text(ta, la);
        if (la != lb) differ(seed, "driver and region calls", la, lb);
        if (ta != tb) {
            if (++g_fail <= 3) {
                std::printf("FAIL GRAPH-DS A: seed %u: the text of stderr differs\n", seed);
                size_t i = 0; while (i < ta.size() && i < tb.size() && ta[i] == tb[i]) ++i;
                std::printf("  base: '%s'\n  new : '%s'\n", ta.substr(i > 40 ? i - 40 : 0, 120).c_str(), tb.substr(i > 40 ? i - 40 : 0, 120).c_str());
            }
        }
    }
    if (g_fail) return 1;
    const Cover& c = cov;
    if (!c.calls || !c.direct_inelig || !c.launches || !c.refills || !c.made || !c.warm || !c.busy || !c.direct_fail || !c.fallbacks || !c.other_topo || !c.replaced) {
        std::printf("FAIL GRAPH-DS A: a path did not run: calls %ld ineligible %ld launches %ld refills %ld made %ld warm %ld busy %ld direct-after-failure %ld fallbacks %ld other-topology %ld replaced %ld\n",
                    c.calls, c.direct_inelig, c.launches, c.refills, c.made, c.warm, c.busy, c.direct_fail, c.fallbacks, c.other_topo, c.replaced);
        return 1;
    }
    if (!c.msg_begin || !c.msg_region || !c.msg_end || !c.msg_nodes || !c.msg_inst || !c.msg_launch || !c.msg_record || !c.aborts || !c.mode_off || !c.mode2 || !c.teardown_destroy || !c.long_seeds) {
        std::printf("FAIL GRAPH-DS A: a failure path did not run: begin %ld region %ld end %ld nodes %ld instantiate %ld launch %ld record %ld abort %ld mode-off %ld mode2 %ld teardown %ld long %ld\n",
                    c.msg_begin, c.msg_region, c.msg_end, c.msg_nodes, c.msg_inst, c.msg_launch, c.msg_record, c.aborts, c.mode_off, c.mode2, c.teardown_destroy, c.long_seeds);
        return 1;
    }
    std::printf("A ok: %u seeds (%ld long); %ld graph launches, %ld refills, %ld made, %ld replaced, %ld warm, %ld busy, %ld other topology, %ld direct after a failure, %ld ineligible calls;\n"
                "      failure texts: begin %ld, region %ld, end %ld, nodes %ld, instantiate %ld, launch %ld, record %ld; stuck stream aborts %ld; mode off %ld, mode 2 %ld; each line and each text equal\n",
                n_seeds, c.long_seeds, c.launches, c.refills, c.made, c.replaced, c.warm, c.busy, c.other_topo, c.direct_fail, c.direct_inelig,
                c.msg_begin, c.msg_region, c.msg_end, c.msg_nodes, c.msg_inst, c.msg_launch, c.msg_record, c.aborts, c.mode_off, c.mode2);
    return 0;
}
