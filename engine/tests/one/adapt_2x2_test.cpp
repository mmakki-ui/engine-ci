// adapt_2x2_test.cpp - U-ADAPT-TEST (15 Dec 2026): 2 PC fixtures x 2 model fixtures through the REAL planner functions of the one core. ASD-STE100.
// Orders of Mo (15 Dec 2026): "Levers need to work adaptively for different models and hardware pcs" and "Not hardcoded".
// Source of the cases: desk/qwen4/plan/reviews/ADAPT-AUDIT-r0.md section 3.3 (the 8 assert groups). Run by e2/ADAPT-2X2.sh.
// Build: g++ -std=c++17 -Wall -Wextra -Werror -pthread -I src -I src/one/core -I src/one/opt -I tests/one/stub adapt_2x2_test.cpp -o t
// Run:   t <work dir> <engine/data/one> [--strict]
// The fixtures are data files that the test writes into the work dir (the facts format of engine/data/one: pc rows, model rows, pair rows). Every number of a fixture
// is an invented prime or a value that no code of the core holds as a literal, so a literal in the code cannot give the answer by luck.
// The real profile engine/data/one/one-profile.txt and the real resolver strata_op_resolve carry the fixture into the planners (the path of one_main.cpp).
// A case with no owed tag must PASS. A case with an owed tag names the unit that fixes it: today it must FAIL, the run prints "OWED <case> <unit>" and exits 0.
// If an owed case PASSES, the run FAILS with "STALE OWED <case>: remove the tag". The argument --strict makes each owed case a FAIL (the real red list; exit 1).
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "cuda_runtime.h"   // tests/one/stub: the types of the CUDA runtime (no card, no driver)
#include "dsv41/ds4_experts_rule.hpp"
#include "one_async.hpp"
#include "one_cache.hpp"
#include "one_chain.hpp"
#include "one_defer.hpp"
#include "one_df2.hpp"
#include "one_drafter_batch.hpp"
#include "one_flat_verify.hpp"
#include "one_graph_host.hpp"
#include "one_huge.hpp"
#include "one_kv.hpp"
#include "one_lane_env.hpp"
#include "one_lane_pool.hpp"
#include "one_lookup.hpp"
#include "one_lowbit.hpp"
#include "one_params.hpp"
#include "one_prefetch.hpp"
#include "one_prefix.hpp"
#include "one_proto.hpp"
#include "one_pxc.hpp"
#include "one_read_split.hpp"
#include "one_store.hpp"
#include "one_store_cap.hpp"
#include "one_tcms_idx.hpp"
#include "one_tree_cost.hpp"
#include "one_vmm_pool.hpp"
#include "one_vram_guard.hpp"

// U-ADAPT-CORE-2: minimal virtual-memory stub for testing VmmPool::reclaim_chunks on the host.
namespace strata::core {
static uint64_t g_adapt_vmm_gran = 4096;
static unsigned long long g_adapt_vmm_next = 0;
bool vmm_available() { return true; }
uint64_t vmm_granularity() { return g_adapt_vmm_gran; }
VmmChunk vmm_chunk_new() { return ++g_adapt_vmm_next; }
void vmm_chunk_free(VmmChunk) {}
bool VmmRange::reserve(uint64_t bytes) { h_.assign((size_t) ((bytes + g_adapt_vmm_gran - 1) / g_adapt_vmm_gran), 0); base_ = 0x200000; return true; }
void VmmRange::release() { h_.clear(); base_ = 0; }
int64_t VmmRange::mapped_count() const { int64_t n = 0; for (auto h : h_) n += h != 0; return n; }
VmmChunk VmmRange::unmap(int64_t i) { if (!mapped(i)) return 0; const VmmChunk h = h_[(size_t) i]; h_[(size_t) i] = 0; return h; }
bool VmmRange::map_one(int64_t i, VmmChunk h) { h_[(size_t) i] = h; return true; }
bool VmmRange::set_access(int64_t, int64_t) { return true; }
bool VmmRange::commit_run(int64_t, int64_t) { return true; }
}  // namespace strata::core

// ------------------------------------------------------------------------------------------------------------------------------------------------ fixtures
// PC fixtures. Rows of the PC file: pc.* and owner.* (strata_oc_load_three). No value is a literal of the core (checked by the literal-leak cases).
struct PcFx {
    const char* id;
    long vram_mib, avail_gb, min_avail_gb, pin_cap_gb, threads, boot_mib, gran_mib;
    long base_mib;          // the share of the PC in pair.reserve.base_mib
    long link_bytes_ms;     // the PCIe copy rate of the PC in bytes a ms (the pair row pair.lane.row, field r_link)
};
static const PcFx kPc[2] = {
    {"PC-SMALL", 8209, 19, 5, 3, 14, 257, 7, 61, 6100000L},
    {"PC-BIG", 49157, 131, 13, 23, 74, 509, 11, 101, 26100000L},
};
// Model fixtures. layers, experts a layer and top_k are the shape of the model; the rest are the rows of its pair with the PC (values of the pair file).
struct MoFx {
    const char* id;
    int layers, experts, top_k;
    double experts_gb;
    long expert_bytes;
    long base_mib, slot_mib, cap_slots, ctx_base_tok, ctx_step_mib, swap_guard_mib;   // pair.reserve.* (the share of the model; base adds the PC share)
    long t1_stage_mib, drafter_slot_mib, drafter_kv_step_mib;                         // m.reserve.*
    double kv_move_kb;
    double draft_fixed_us, draft_step_us, verify_fixed_us, verify_node_us;           // the rows of the depth rule
    int n_alpha;
    double alpha[6];
    int want_depth;                                                                  // the hand value of the depth rule for d_max 6 (python, independent form of the formula)
    int slope_us;                                                                    // pair.verify.ctx_slope_us
    long g_low, g_target, g_high;                                                    // pair.vram_guard.*_mib
};
// U-ADAPT-CORE: the pair rows of the lever defaults that lived as literals in the core headers (cache, KV floor, lane spin, lookup gate, store cfg, thread cap). Invented primes.
struct ExFx {
    long lru_k, recent_n, kv_floor_mib, spin_us, store_threads, store_floor_mib, store_decay_every, store_reserve, threads_max, radix_grain;
    double gate_decay, store_decay;
    long os_res_min_mib, os_res_max_mib;
    double os_res_frac;
    int top_k_default, last_n_default;
    long heat_half_life, heat_conf, heat_max_swaps;
};
static const ExFx kEx[2] = {
    {11, 37, 97, 53, 5, 3001, 101, 71, 0, 67, 0.61, 0.91, 1009, 3011, 0.19, 17, 43, 11, 47, 2},    // threads_max 0 = no row written for M-SMALL
    {13, 41, 193, 59, 7, 4001, 103, 73, 11, 71, 0.67, 0.93, 1511, 5003, 0.31, 29, 89, 23, 97, 5},
};
static const MoFx kMo[2] = {
    {"M-SMALL", 24, 61, 7, 4.5, 3000017L, 23, 37, 3, 12007, 3, 17, 31, 13, 17, 3.1, 97, 811, 10007, 307, 4, {0.79, 0.53, 0.41, 0.37, 0, 0}, 2, 31, 137, 241, 563},
    {"M-LARGE", 80, 383, 10, 97.0, 12000011L, 71, 79, 7, 12007, 5, 29, 59, 29, 41, 5.3, 131, 211, 20011, 611, 6, {0.93, 0.89, 0.87, 0.83, 0.29, 0.13}, 5, 71, 311, 419, 797},
};
// Hand values of the depth rule (python, a separate form of the formula of one_chain.hpp:96-97; rate(d) in tokens a us, d = 0 .. 6):
//   M-SMALL, 4 alphas: 9.605225e-05 1.552606e-04 1.746422e-04 1.729290e-04 1.642064e-04 1.542019e-04 1.446393e-04 -> d* = 2.
//   M-LARGE, 6 alphas: 4.818580e-05 8.945539e-05 1.231281e-04 1.497825e-04 1.695221e-04 1.708888e-04 1.662971e-04 -> d* = 5; the product of the 6 alphas is 0.022532618.
//   With the alpha[4] cap (alpha_5 and alpha_6 are never read, the last alpha stands) the rate still rises at d = 6, so the planner gives d* = 6 for M-LARGE.

static const long long kBanned[] = {8000000000LL, 14000, 46, 128, 192, 352, 512, 12000, 15310, 2368, 200058};   // ADAPT-AUDIT 3.3 item 8: the literals of the box that the code must not give back

static int g_fails = 0, g_owed = 0, g_stale = 0, g_pass = 0, g_strict_red = 0;
static bool g_strict = false;
static std::string g_work, g_data;

static std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
static std::string fmt(const char* f, ...) {
    char b[1024];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(b, sizeof b, f, ap);
    va_end(ap);
    return b;
}
static void wr(const std::string& p, const std::string& t) {
    FILE* f = std::fopen(p.c_str(), "wb");
    if (f != nullptr) { std::fputs(t.c_str(), f); std::fclose(f); }
}
static std::string slurp(FILE* f) {
    std::string s;
    char b[512];
    size_t n;
    std::fflush(f);
    std::rewind(f);
    while ((n = std::fread(b, 1, sizeof b, f)) > 0) s.append(b, n);
    return s;
}
static bool has(const std::string& s, const char* x) { return s.find(x) != std::string::npos; }

// The literal-leak record: each decision value that a case reads from the code is noted here. A value that equals a banned literal while the fixture gives distinct primes is a leak.
struct Leak { std::string name; long long v; };
static std::vector<Leak> g_leak_core, g_leak_opt;
static void leak(bool opt, const std::string& name, long long v) {
    std::vector<Leak>& l = opt ? g_leak_opt : g_leak_core;
    for (const Leak& x : l) if (x.name == name && x.v == v) return;   // the same value of the same output is one record
    l.push_back({name, v});
}

// ---- the files of one pair (PC x model). full = all rows; bare = a PC with the VRAM row only and a pair with the lane rows only (no reserve row of any kind).
static void write_pair(int p, int m, bool bare) {
    const PcFx& pc = kPc[p];
    const MoFx& mo = kMo[m];
    const std::string t = g_work + "/" + (bare ? "bare" : "full") + "-" + std::to_string(p) + std::to_string(m);
    std::string s;
    s += fmt("pc.gpu.vram_mib %ld\npc.mem.avail_gb %ld\nowner.min_avail_ram_gb %ld\nowner.pin_cap_gb %ld\npc.cpu.threads %ld\n", pc.vram_mib, pc.avail_gb, pc.min_avail_gb, pc.pin_cap_gb, pc.threads);
    if (!bare) s += fmt("pc.gpu.reserve_boot_mib %ld\npc.gpu.alloc_gran_mib %ld\n", pc.boot_mib, pc.gran_mib);
    wr(t + ".pc.txt", s);
    s = fmt("num_hidden_layers %d\nn_routed_experts %d\nnum_experts_per_tok %d\nexperts_gb %.1f\n", mo.layers, mo.experts, mo.top_k, mo.experts_gb);
    if (!bare) s += fmt("reserve.t1_stage_mib %ld\nreserve.kv_move_visit_kb %.1f\nreserve.drafter_slot_mib %ld\nreserve.drafter_kv_step_mib %ld\n", mo.t1_stage_mib, mo.kv_move_kb, mo.drafter_slot_mib, mo.drafter_kv_step_mib);
    wr(t + ".model.txt", s);
    // pair.lane.row = t_link,r_link,t_card,o_cpu,r_cpu,t_row,disk (one_route_pairs_parse): the link rate is the PC, the body bytes are the model.
    s = fmt("pair.lane.row 0.93,%ld,0.011,0.03,4100000,0.28,4.1\npair.lane.ref_bytes %ld\n", pc.link_bytes_ms, mo.expert_bytes);
    if (!bare) {
        s += fmt("pair.reserve.base_mib %ld\npair.reserve.slot_mib %ld\npair.reserve.graph_cap_slots %ld\npair.reserve.ctx_base_tok %ld\npair.reserve.ctx_step_mib %ld\npair.reserve.swap_guard_mib %ld\n",
                 pc.base_mib + mo.base_mib, mo.slot_mib, mo.cap_slots, mo.ctx_base_tok, mo.ctx_step_mib, mo.swap_guard_mib);
        s += fmt("pair.draft.fixed_us %.0f\npair.mtp.draft_step_us %.0f\npair.verify.fixed_us %.0f\npair.verify.node_us %.0f\n", mo.draft_fixed_us, mo.draft_step_us, mo.verify_fixed_us, mo.verify_node_us);
        for (int k = 0; k < mo.n_alpha; ++k) s += fmt("pair.mtp.alpha_%d %.2f\n", k + 1, mo.alpha[k]);
        s += fmt("pair.verify.ctx_slope_us %d\n", mo.slope_us);
        s += fmt("pair.verify.ctx_ref_pos %ld\npair.verify.min_share %.2f\n", m == 0 ? 3001L : 5003L, m == 0 ? 0.30 : 0.70);
        s += fmt("pair.pxc.write_max_m %ld\npair.pxc.e2p_div %ld\n", m == 0 ? 19L : 23L, m == 0 ? 5L : 7L);
        s += fmt("pair.prefetch.decay_num %ld\npair.prefetch.decay_den %ld\npair.prefetch.hyst_q8 %ld\npair.prefetch.recency_boost %ld\npair.prefetch.cooc_boost %ld\n",
                 m == 0 ? 5L : 3L, m == 0 ? 11L : 7L, m == 0 ? 283L : 331L, m == 0 ? 197L : 211L, m == 0 ? 43L : 59L);
        s += fmt("pair.async.layers %ld\npair.async.tau_pm %ld\npair.async.max_path %ld\n", m == 0 ? 3L : 5L, m == 0 ? 613L : 719L, m == 0 ? 41L : 47L);
        s += fmt("pair.defer.max %ld\n", m == 0 ? 5L : 9L);
        s += fmt("pair.flat_verify.rows_per_block %ld\n", m == 0 ? 7L : 11L);
        s += fmt("pair.df2.max_block %ld\npair.df2.ring_margin %ld\npair.lookup.lkt_max %ld\n", m == 0 ? 20L : 24L, m == 0 ? 7L : 11L, m == 0 ? 37L : 53L);
        s += fmt("pair.draft.max_batch %ld\n", m == 0 ? 20L : 24L);
        s += fmt("pair.lowbit.max_tok %ld\npair.lowbit.max_cap %ld\npair.lowbit.max_layers %ld\npair.lowbit.max_experts %ld\n", m == 0 ? 3L : 5L, m == 0 ? 11L : 13L, m == 0 ? 4201L : 4391L, m == 0 ? 1103L : 1201L);
        s += fmt("pair.tcms.rows %ld\n", m == 0 ? 19L : 23L);
        s += fmt("pair.vram_guard.low_mib %ld\npair.vram_guard.target_mib %ld\npair.vram_guard.high_mib %ld\n", mo.g_low, mo.g_target, mo.g_high);
        const ExFx& ex = kEx[m];
        s += fmt("pair.cache.lru_k %ld\npair.cache.recent_n %ld\npair.kv.pool_floor_mib %ld\npair.lane.spin_us %ld\npair.lookup.gate_decay %.2f\n", ex.lru_k, ex.recent_n, ex.kv_floor_mib, ex.spin_us, ex.gate_decay);
        s += fmt("pair.store.threads %ld\npair.store.floor_mib %ld\npair.store.decay %.2f\npair.store.decay_every %ld\npair.store.reserve_slots %ld\n", ex.store_threads, ex.store_floor_mib, ex.store_decay, ex.store_decay_every, ex.store_reserve);
        if (ex.threads_max > 0) s += fmt("pair.lane.threads_max %ld\n", ex.threads_max);
        s += fmt("pair.prefix.radix_grain %ld\n", ex.radix_grain);
        s += fmt("pair.arena.os_reserve_min_mib %ld\npair.arena.os_reserve_max_mib %ld\npair.arena.os_reserve_frac %.2f\n", ex.os_res_min_mib, ex.os_res_max_mib, ex.os_res_frac);
        s += fmt("pair.serve.top_k_cap 128\npair.serve.finite_stride 67\npair.serve.loop_min_len 96\npair.serve.loop_max_period 32\npair.serve.loop_short_period 4\npair.serve.loop_short_reps 24\npair.serve.loop_long_reps 10\npair.serve.top_k_default %d\npair.serve.last_n_default %d\n", ex.top_k_default, ex.last_n_default);
        s += fmt("pair.heat.half_life_tokens %ld\npair.heat.conf_tokens %ld\npair.heat.max_swaps_per_reclaim %ld\n", ex.heat_half_life, ex.heat_conf, ex.heat_max_swaps);
    }
    wr(t + ".pair.txt", s);
}

// ---- the world of the process: the global table, the overlay, the kept facts, the pin ledger, the state. Each case starts from a clean world.
static void reset_world() {
    strata_one_ov_t* o = strata_one_ov();
    for (int i = 0; i < o->n; ++i) { std::free(o->a[i].k); std::free(o->a[i].v); }
    std::free(o->a);
    o->a = nullptr; o->n = 0; o->cap = 0;
    strata_op_table_free(strata_op_global());
    strata_oc_facts_free(strata_op_facts_snap());
    one_huge_reset();
    strata_one_state_reset();
    const char* const names[] = {"STRATA_ONE_STRICT", "STRATA_ONE_LANE", "STRATA_ONE_RESERVE_MIB", "STRATA_ONE_STORE", "STRATA_ONE_TREE_COST", "STRATA_ONE_TREE_COST_REF",
                                 "STRATA_ONE_VRAM_GUARD", "STRATA_ONE_VRAM_LOW_MIB", "STRATA_ONE_VRAM_HIGH_MIB", "STRATA_ONE_PXCW", "STRATA_ONE_PIN_CAP_BYTES", "STRATA_ONE_ROUTE", "STRATA_ONE_PAIR_LANE", "STRATA_ONE_PLACE_POOL_MIN_MIB", "STRATA_ONE_PFX_RADIX_GRAIN",
                                 "STRATA_ONE_FLATV", "STRATA_ONE_ASYNC", "STRATA_ONE_ASYNC_LAYERS", "STRATA_ONE_ASYNC_TAU", "STRATA_ONE_DEFER"};
    for (const char* n : names) unsetenv(n);
}

// Resolve one pair with the REAL profile and the REAL resolver (the call of one_main.cpp). Returns the rc of strata_op_resolve; `log` gets its lines.
static int resolve(int p, int m, bool bare, std::string* log_out = nullptr) {
    reset_world();
    write_pair(p, m, bare);
    const std::string t = g_work + "/" + (bare ? "bare" : "full") + "-" + std::to_string(p) + std::to_string(m);
    strata_oc_facts f;
    strata_oc_facts_init(&f);
    strata_oc_set(&f, "engine", "adapt-2x2");
    FILE* lg = std::tmpfile();
    const int rc = strata_op_resolve((g_data + "/one-profile.txt").c_str(), (t + ".pc.txt").c_str(), (t + ".model.txt").c_str(), (t + ".pair.txt").c_str(), "A", &f, strata_op_global(), lg);
    if (log_out != nullptr) *log_out = slurp(lg);
    std::fclose(lg);
    strata_oc_facts_free(&f);
    // the table is a decision output: a value in it that is a banned box literal is a leak (the reserve row of the parent vram rule is one)
    const strata_op_table* tb = strata_op_global();
    for (int i = 0; i < tb->n; ++i) {
        double d = 0.0;
        if (std::strcmp(tb->a[i].name, "STRATA_ONE_RESERVE_MIB") == 0 && strata_oc_parse_dbl(tb->a[i].val, &d)) leak(false, fmt("%s table %s on %s %s", bare ? "bare" : "full", tb->a[i].name, kPc[p].id, kMo[m].id), (long long) d);
    }
    return rc;
}
static const strata_oc_facts* kept() { return strata_one_params_facts(); }
#define PAIRS for (int p = 0; p < 2; ++p) for (int m = 0; m < 2; ++m)
#define NEED_RESOLVE(p, m, bare) do { std::string lg_; if (resolve((p), (m), (bare), &lg_) != 0) { note = fmt("the fixture %s x %s did not resolve: %s", kPc[p].id, kMo[m].id, lg_.c_str()); return false; } } while (0)

// ------------------------------------------------------------------------------------------------------------------------------------------------ the cases
// A case: fills `note` ("expected ..., found ... (file:line of the hardcode)"), returns true when the planner follows the fixture.
typedef bool (*CaseFn)(std::string& note);
struct Case { const char* name; const char* owed; CaseFn fn; };

// 0 harness: the 4 fixtures pass the real resolver with the real profile (no fault), so that each later case reads data and not a refusal.
static bool c_fixtures_resolve(std::string& note) {
    PAIRS { NEED_RESOLVE(p, m, false); NEED_RESOLVE(p, m, true); }
    note = "expected rc 0 for 4 full and 4 bare fixtures; found rc 0";
    return true;
}

// 1 placement and pin cap ---------------------------------------------------------------------------------------------------------------------
static bool pin_cap_case(int p, std::string& note, bool via_set) {
    NEED_RESOLVE(p, 0, false);
    const long long want = (long long) (kPc[p].pin_cap_gb * 1000000000.0 + 0.5);
    long long got = 0;
    if (via_set) { one_huge_cap_set_gb((double) kPc[p].pin_cap_gb); got = one_huge_state()->cap; }
    else got = one_huge_cap_default();
    leak(false, fmt("pin cap (%s) on %s", via_set ? "one_huge_cap_set_gb" : "one_huge_cap_default", kPc[p].id), got);
    note = fmt("expected pin cap %lld (owner.pin_cap_gb %ld of %s); found %lld%s", want, kPc[p].pin_cap_gb, kPc[p].id, got, got != want ? " (one_huge.hpp:105 and :123 clamp to ONE_HUGE_CAP_BYTES, :64)" : "");
    return got == want;
}
static bool c_pin_cap_small(std::string& note) { return pin_cap_case(0, note, false); }
static bool c_pin_cap_big(std::string& note) { return pin_cap_case(1, note, false); }
static bool c_pin_cap_set_big(std::string& note) { return pin_cap_case(1, note, true); }
static bool c_store_gb_row(std::string& note) {
    PAIRS {
        NEED_RESOLVE(p, m, false);
        const char* v = strata_one_params_get("STRATA_ONE_STORE_GB");
        const std::string want = fmt("%ld", kPc[p].avail_gb - kPc[p].min_avail_gb);
        if (v == nullptr || want != v) { note = fmt("expected STRATA_ONE_STORE_GB %s on %s x %s; found %s", want.c_str(), kPc[p].id, kMo[m].id, v ? v : "(none)"); return false; }
    }
    note = "expected floor(pc.mem.avail_gb - owner.min_avail_ram_gb) = 14 on PC-SMALL and 118 on PC-BIG, for both models; found the same";
    return true;
}
static bool c_arena_gb_row(std::string& note) {
    PAIRS {
        NEED_RESOLVE(p, m, false);
        const char* v = strata_one_params_get("STRATA_ONE_E2_ARENA_GB");
        double a = (double) (kPc[p].avail_gb - kPc[p].min_avail_gb);
        if ((double) kPc[p].pin_cap_gb < a) a = (double) kPc[p].pin_cap_gb;
        if (kMo[m].experts_gb < a) a = kMo[m].experts_gb;
        const std::string want = fmt("%.2f", a);
        if (v == nullptr || want != v) { note = fmt("expected STRATA_ONE_E2_ARENA_GB %s on %s x %s; found %s", want.c_str(), kPc[p].id, kMo[m].id, v ? v : "(none)"); return false; }
    }
    note = "expected the arena min(free store, pin cap, experts_gb): 3.00 3.00 4.50 23.00 for the 4 pairs; found the same";
    return true;
}
static bool store_cap_case(int p, std::string& note) {
    NEED_RESOLVE(p, 0, false);
    setenv("STRATA_ONE_STORE", "1000", 1);   // a switch value far above the RAM: the cap is the RAM less the owner floor
    const size_t got = strata::one::one_store_ram_cap(((size_t) 1) << 46, false, (double) kPc[p].avail_gb);
    unsetenv("STRATA_ONE_STORE");
    const double want_gb = (double) (kPc[p].avail_gb - kPc[p].min_avail_gb);
    leak(false, fmt("store cap GB on %s", kPc[p].id), (long long) (got >> 30));
    note = fmt("expected %.0f GiB (pc.mem.avail_gb %ld - owner.min_avail_ram_gb %ld) on %s; found %.0f GiB%s", want_gb, kPc[p].avail_gb, kPc[p].min_avail_gb, kPc[p].id, (double) got / 1073741824.0,
               (double) got != want_gb * 1073741824.0 ? " (one_store_cap.hpp:31 holds 12.0 and 4.0)" : "");
    return (double) got == want_gb * 1073741824.0;
}
static bool c_store_cap_small(std::string& note) { return store_cap_case(0, note); }
static bool c_store_cap_big(std::string& note) { return store_cap_case(1, note); }

// 2 reserve ------------------------------------------------------------------------------------------------------------------------------------
// The second computation of the closed form (one_place.hpp:448-458): integer steps, flags t1 = 1, grow = 0, swap = 1, no cap of the card slots.
static long long want_reserve_mib(int p, int m, int n, long long c) {
    const MoFx& mo = kMo[m];
    const double base = (double) (kPc[p].base_mib + mo.base_mib);
    const int s_eff = n < mo.cap_slots ? n : (int) mo.cap_slots;
    long long steps = 0;
    if (c > mo.ctx_base_tok) steps = (c - mo.ctx_base_tok + mo.ctx_base_tok - 1) / mo.ctx_base_tok;
    const double raw = base + (s_eff - 1) * (double) mo.slot_mib + (n - 1) * (double) mo.drafter_slot_mib + (double) mo.t1_stage_mib + (double) (steps * mo.ctx_step_mib) + (double) mo.swap_guard_mib;
    return (long long) std::ceil(raw / (double) kPc[p].gran_mib - 1e-9) * kPc[p].gran_mib;
}
static long long reserve_mib(int n, long long c, std::string* src) {
    long long b = 0;
    const char* s = nullptr;
    FILE* lg = std::tmpfile();
    const int rc = one_reserve_bytes(kept(), n, c, 0, 1, 0, 1, 0, &b, &s, lg);
    std::fclose(lg);
    if (src != nullptr) *src = s != nullptr ? s : "";
    return rc == 0 ? (b >> 20) : -1;
}
static bool c_reserve_scales(std::string& note) {
    PAIRS {
        NEED_RESOLVE(p, m, false);
        std::string s1, s8;
        const long long r1 = reserve_mib(1, 8192, &s1), r8 = reserve_mib(8, 409600, &s8);
        leak(false, fmt("reserve N=1 C=8K on %s x %s", kPc[p].id, kMo[m].id), r1);
        leak(false, fmt("reserve N=8 C=400K on %s x %s", kPc[p].id, kMo[m].id), r8);
        if (r1 != want_reserve_mib(p, m, 1, 8192) || r8 != want_reserve_mib(p, m, 8, 409600) || !(r1 < r8) || s1 != "auto:pair.reserve.dyn") {
            note = fmt("on %s x %s expected reserve(N=1,C=8K) %lld < reserve(N=8,C=400K) %lld from the rows (source auto:pair.reserve.dyn); found %lld and %lld (source %s)", kPc[p].id, kMo[m].id,
                       want_reserve_mib(p, m, 1, 8192), want_reserve_mib(p, m, 8, 409600), r1, r8, s1.c_str());
            return false;
        }
    }
    note = "expected and found the closed form of the rows on 4 pairs: the reserve grows with N and C";
    return true;
}
static bool c_reserve_differs_by_pc(std::string& note) {
    for (int m = 0; m < 2; ++m) {
        long long r[2];
        for (int p = 0; p < 2; ++p) { NEED_RESOLVE(p, m, false); r[p] = reserve_mib(1, 8192, nullptr); }
        if (r[0] == r[1] || r[0] < 0 || r[1] < 0) { note = fmt("expected reserve(PC-SMALL) != reserve(PC-BIG) for %s; found %lld and %lld", kMo[m].id, r[0], r[1]); return false; }
    }
    note = "expected a different reserve on the two PCs for each model; found a different value";
    return true;
}
static bool c_reserve_no_literal_row(std::string& note) {   // no reserve data at all: the table must not invent a number from the VRAM size
    for (int p = 0; p < 2; ++p) {
        NEED_RESOLVE(p, 0, true);
        const char* v = strata_one_params_get("STRATA_ONE_RESERVE_MIB");
        const char* s = strata_one_params_src("STRATA_ONE_RESERVE_MIB");
        if (v != nullptr && s != nullptr && std::strcmp(s, "auto:vram_reserve_mib") == 0) {
            note = fmt("expected no reserve row from the VRAM size (no pair.reserve.*, no pc.gpu.reserve_boot_mib) on %s; found STRATA_ONE_RESERVE_MIB=%s from %s (one_params.hpp:396)", kPc[p].id, v, s);
            return false;
        }
    }
    note = "expected no reserve row that the VRAM size makes; found none";
    return true;
}
// A resolve of the bare fixture (a PC with the VRAM row, no reserve row of any kind) with extra rows added to the PC file and to the pair file.
static int resolve_bare_extra(const char* pc_extra, const char* pair_extra, std::string* val, std::string* src) {
    reset_world();
    write_pair(0, 0, true);
    const std::string t = g_work + "/bare-00";
    for (int i = 0; i < 2; ++i) {
        FILE* f = std::fopen((t + (i == 0 ? ".pc.txt" : ".pair.txt")).c_str(), "ab");
        if (f != nullptr) { std::fputs(i == 0 ? pc_extra : pair_extra, f); std::fclose(f); }
    }
    strata_oc_facts f;
    strata_oc_facts_init(&f);
    FILE* lg = std::tmpfile();
    const int rc = strata_op_resolve((g_data + "/one-profile.txt").c_str(), (t + ".pc.txt").c_str(), (t + ".model.txt").c_str(), (t + ".pair.txt").c_str(), "A", &f, strata_op_global(), lg);
    std::fclose(lg);
    strata_oc_facts_free(&f);
    const char* v = strata_one_params_get("STRATA_ONE_RESERVE_MIB");
    const char* o = strata_one_params_src("STRATA_ONE_RESERVE_MIB");
    *val = v != nullptr ? v : "";
    *src = o != nullptr ? o : "";
    return rc;
}
static bool c_reserve_fallback_row(std::string& note) {   // the carried value of the old VRAM rule is the row pair.reserve_fallback_mib, LAST in the order: the PC row of the boot reserve wins
    std::string v1, s1, v2, s2;
    const int r1 = resolve_bare_extra("", "pair.reserve_fallback_mib 67\n", &v1, &s1);
    const int r2 = resolve_bare_extra("pc.gpu.reserve_boot_mib 59\n", "pair.reserve_fallback_mib 67\n", &v2, &s2);
    const bool ok = r1 == 0 && v1 == "67" && s1 == "auto:pair.reserve_fallback_mib" && r2 == 0 && v2 == "59" && s2 == "auto:pc.gpu.reserve_boot_mib";
    note = fmt("expected 67 from auto:pair.reserve_fallback_mib with no PC boot row, and 59 from auto:pc.gpu.reserve_boot_mib with it; found rc %d %s from %s, and rc %d %s from %s (one_params.hpp:396 made 128 or 200 from the VRAM size)", r1, v1.c_str(), s1.c_str(), r2, v2.c_str(), s2.c_str());
    return ok;
}
static bool c_reserve_strict_missing(std::string& note) {   // STRICT and no reserve data: a fault, not a silent 200 or 128
    for (int p = 0; p < 2; ++p) {
        reset_world();
        setenv("STRATA_ONE_STRICT", "1", 1);
        write_pair(p, 0, true);
        const std::string t = g_work + "/bare-" + std::to_string(p) + "0";
        strata_oc_facts f;
        strata_oc_facts_init(&f);
        FILE* lg = std::tmpfile();
        const int rc = strata_op_resolve((g_data + "/one-profile.txt").c_str(), (t + ".pc.txt").c_str(), (t + ".model.txt").c_str(), (t + ".pair.txt").c_str(), "A", &f, strata_op_global(), lg);
        const std::string out = slurp(lg);
        std::fclose(lg);
        strata_oc_facts_free(&f);
        const char* v = strata_one_params_get("STRATA_ONE_RESERVE_MIB");
        const bool faulted = rc == -1 && has(out, "[one-fault]") && has(out, "reserve");
        unsetenv("STRATA_ONE_STRICT");
        if (!faulted) {
            note = fmt("expected rc -1 and a [one-fault] line that names the reserve on %s (STRICT, no reserve rows); found rc %d and STRATA_ONE_RESERVE_MIB=%s (one_params.hpp:396)", kPc[p].id, rc, v ? v : "(none)");
            return false;
        }
    }
    note = "expected a fault under STRICT with no reserve data; found a fault";
    return true;
}

// 3 route, tiers and the card stage ----------------------------------------------------------------------------------------------------------
static bool pair_rates(OnePairRates* r) {
    const char* csv = strata_one_env("STRATA_ONE_PAIR_LANE");
    std::memset(r, 0, sizeof *r);
    if (csv == nullptr || one_route_pairs_parse(csv, r) != 0) return false;
    r->max_stage = 8;
    return true;
}
static bool route_table_case(int m, std::string& note) {
    NEED_RESOLVE(1, m, false);
    OnePairRates r;
    std::memset(&r, 0, sizeof r);
    r.t_card = 0.011; r.o_cpu = 0.03; r.r_cpu = 4100000.0; r.t_row = 0.28; r.r_inpl = 9000000.0; r.o_sync = 0.4; r.par_h = 0.5;
    std::vector<OneTablePick> in((size_t) kMo[m].layers);
    std::vector<int> out((size_t) kMo[m].layers);
    for (int i = 0; i < kMo[m].layers; ++i) { in[(size_t) i].layer = i; in[(size_t) i].expert = (i * 7 + 3) % kMo[m].experts; in[(size_t) i].picks = 0.7; in[(size_t) i].bytes = kMo[m].expert_bytes; }
    const int rc = one_route_table(in.data(), kMo[m].layers, &r, 30.1, 0.3, out.data());
    note = fmt("expected rc 0 for %d layers (%s, one pick in each layer); found rc %d%s", kMo[m].layers, kMo[m].id, rc, rc != 0 ? " (one_place.hpp:733 refuses layer >= 64)" : "");
    return rc == 0;
}
static bool c_route_table_small(std::string& note) { return route_table_case(0, note); }
static bool c_route_table_large(std::string& note) { return route_table_case(1, note); }
static bool parent_share_case(int m, std::string& note) {
    NEED_RESOLVE(1, m, false);
    OnePairRates r;
    if (!pair_rates(&r)) { note = "the pair row pair.lane.row did not reach STRATA_ONE_PAIR_LANE"; return false; }
    const int n = kMo[m].experts;
    std::vector<int> picks((size_t) n);
    std::vector<long long> bytes((size_t) n, kMo[m].expert_bytes);
    for (int i = 0; i < n; ++i) picks[(size_t) i] = n - i;
    double share = -1.0;
    const int rc = one_route_parent_share(picks.data(), bytes.data(), n, &r, &share);
    note = fmt("expected rc 0 for %d experts a layer (%s); found rc %d%s", n, kMo[m].id, rc, rc != 0 ? " (one_place.hpp:895 refuses n > ONE_ROUTE_MAX_EXPERTS = 256, :695 and :780)" : "");
    return rc == 0;
}
static bool c_route_experts_small(std::string& note) { return parent_share_case(0, note); }
static bool c_route_experts_large(std::string& note) { return parent_share_case(1, note); }
static bool c_route_follows_link(std::string& note) {   // a slow link sends more of 8 cold picks to the CPU than a fast link: the rate comes from the pair row
    for (int m = 0; m < 2; ++m) {
        int cpu[2] = {0, 0};
        for (int p = 0; p < 2; ++p) {
            NEED_RESOLVE(p, m, false);
            OnePairRates r;
            if (!pair_rates(&r)) { note = "the pair row pair.lane.row did not reach STRATA_ONE_PAIR_LANE"; return false; }
            OneColdPick in[8];
            int out[8];
            for (int i = 0; i < 8; ++i) { in[i].expert = i; in[i].picks = 1; in[i].tier = 2; in[i].bytes = kMo[m].expert_bytes; }
            if (one_route_decide(ONE_ROUTE_AUTO, in, 8, 1, &r, 8, out) != 0) { note = "one_route_decide refused"; return false; }
            for (int i = 0; i < 8; ++i) cpu[p] += out[i] == ONE_CPU ? 1 : 0;
        }
        if (!(cpu[0] > cpu[1])) { note = fmt("expected more CPU picks on PC-SMALL (slow link) than on PC-BIG for %s; found %d and %d of 8", kMo[m].id, cpu[0], cpu[1]); return false; }
    }
    note = "expected more CPU picks on the slow-link PC for both models; found it";
    return true;
}
static int pxc_auto_slots(int p, int m) {
    std::string lg;
    if (resolve(p, m, false, &lg) != 0) return -1;
    return one_pxc::parse_slots("auto");
}
static bool c_pxc_auto_slots(std::string& note) {
    int v[2][2];
    PAIRS { v[p][m] = pxc_auto_slots(p, m); leak(true, fmt("pxc auto slots on %s x %s", kPc[p].id, kMo[m].id), v[p][m]); }
    note = fmt("expected auto slots that follow free VRAM and expert bytes (4 different pairs, none = 128); found %d %d %d %d (one_pxc.hpp:33 kAutoSlots)", v[0][0], v[0][1], v[1][0], v[1][1]);
    return v[0][0] != v[1][1] && v[0][0] != 128 && v[1][1] != 128;
}
static bool c_pxc_slots_beyond_1024(std::string& note) {
    // M-LARGE on PC-BIG: 1499 slots of 12000011 bytes = 17 GiB, below the 48 GiB of the card: the request is valid.
    const int got = one_pxc::parse_slots("1499");
    note = fmt("expected parse_slots(1499) = 1499 (17 GiB of 48 GiB); found %d%s", got, got != 1499 ? " (one_pxc.hpp:31 kMaxSlots 1024, :45)" : "");
    return got == 1499;
}
struct Ent { int tier; uint64_t body_off; };
static bool pxc_jobs_case(int m, std::string& note) {
    const int ne = kMo[m].experts, rows = 16, nact = ne < rows * kMo[m].top_k ? ne : rows * kMo[m].top_k, nslots = 191;   // 16 rows of a verify window, all experts distinct
    std::vector<uint64_t> buf((one_pxc::dir_bytes(ne, nslots) + 7) / 8 + 8, 0);
    one_pxc::View v = one_pxc::view_at(buf.data(), ne, nslots);
    for (int i = 0; i < ne; ++i) { v.slot_of[i] = -1; const_cast<uint32_t*>(v.body_b)[i] = 4096; }
    for (int s = 0; s < nslots; ++s) { v.tag[s] = -1; v.stamp[s] = 0; }
    *v.clock = 0; *v.njob = 0;
    std::vector<Ent> row((size_t) ne);
    for (int e = 0; e < ne; ++e) { row[(size_t) e].tier = 1; row[(size_t) e].body_off = (uint64_t) e * 4096; }
    Ent* tabs[1] = {row.data()};
    std::vector<int32_t> act((size_t) nact);
    for (int i = 0; i < nact; ++i) act[(size_t) i] = (int32_t) ((i * 7 + 3) % ne);
    const int nj = one_pxc::plan_call<Ent>(v, tabs, 0, ne, act.data(), nact, 1u, nslots, 8192);
    const unsigned long long skip = v.cnt[one_pxc::C_SKIP];
    note = fmt("expected %d copy jobs for %d distinct active experts (%s), 0 skipped; found %d jobs, %llu skipped%s", nact, nact, kMo[m].id, nj, skip, nj != nact ? " (one_pxc.hpp:32 kMaxJobs 128)" : "");
    return nj == nact && skip == 0;
}
static bool c_pxc_jobs_small(std::string& note) { return pxc_jobs_case(0, note); }
static bool c_pxc_jobs_large(std::string& note) { return pxc_jobs_case(1, note); }

// 4 CPU lane --------------------------------------------------------------------------------------------------------------------------------
static bool c_lane_pcore_list(std::string& note) {   // a P-core list: the count of the list, at most the logical CPUs (adaptive today)
    for (int p = 0; p < 2; ++p) {
        NEED_RESOLVE(p, 0, false);
        const size_t n_pc = (size_t) (kPc[p].threads / 2);
        const int got = strata::one::lane::default_threads(kept(), n_pc);
        if (got != (int) n_pc) { note = fmt("expected %zu lane threads (the P-core list) on %s; found %d", n_pc, kPc[p].id, got); return false; }
    }
    note = "expected the P-core count (7 and 37); found the same";
    return true;
}
static bool lane_nolist_case(int p, std::string& note) {
    NEED_RESOLVE(p, 0, false);
    const int got = strata::one::lane::default_threads(kept(), 0);
    leak(false, fmt("lane threads (no P-core list) on %s", kPc[p].id), got);
    const int half = (int) (kPc[p].threads / 2);
    // PC-SMALL (14 CPUs): half = 7, below the cap, so the rule of today holds. PC-BIG (74 CPUs): the rule must not stop at the number 16: more than 16 and at most the logical CPUs.
    const bool ok = kPc[p].threads <= 32 ? got == half : (got > 16 && got <= kPc[p].threads);
    note = fmt("expected %s lane threads (half of pc.cpu.threads %ld = %d) on %s; found %d%s", kPc[p].threads <= 32 ? fmt("%d", half).c_str() : fmt("more than 16 and at most %ld", kPc[p].threads).c_str(),
               kPc[p].threads, half, kPc[p].id, got, !ok ? " (one_lane_env.hpp:27 caps at 16)" : "");
    return ok;
}
static bool c_lane_nolist_small(std::string& note) { return lane_nolist_case(0, note); }
static bool c_lane_nolist_big(std::string& note) { return lane_nolist_case(1, note); }

// 5 drafter depth and tree cost -------------------------------------------------------------------------------------------------------------
static bool depth_case(int m, bool six, std::string& note) {
    NEED_RESOLVE(1, m, false);
    one_chain::cost c;
    std::string why;
    if (!one_chain::cost_from_facts(kept(), &c, &why)) { note = "cost_from_facts refused: " + why; return false; }
    const int d = one_chain::best_depth(c, 6);
    if (!six) { note = fmt("expected depth %d for %s (4 alphas, hand value); found %d", kMo[m].want_depth, kMo[m].id, d); return d == kMo[m].want_depth; }
    double want_joint = 1.0;
    for (int k = 0; k < kMo[m].n_alpha; ++k) want_joint *= kMo[m].alpha[k];
    const double got_joint = one_chain::joint(c, kMo[m].n_alpha);
    note = fmt("expected joint(%d) %.9f and depth %d for %s (%d alphas, hand value); found joint %.9f and depth %d%s", kMo[m].n_alpha, want_joint, kMo[m].want_depth, kMo[m].id, kMo[m].n_alpha, got_joint, d,
               std::fabs(got_joint - want_joint) > 1e-12 ? " (one_chain.hpp:47 alpha[4], :74 and :82 read 4 alphas)" : "");
    return std::fabs(got_joint - want_joint) < 1e-12 && d == kMo[m].want_depth;
}
static bool c_chain_depth_small(std::string& note) { return depth_case(0, false, note); }
static bool c_chain_six_alphas(std::string& note) { return depth_case(1, true, note); }
static bool c_chain_depth_differs(std::string& note) {
    int d[2];
    for (int m = 0; m < 2; ++m) {
        NEED_RESOLVE(1, m, false);
        one_chain::cost c;
        std::string why;
        if (!one_chain::cost_from_facts(kept(), &c, &why)) { note = "cost_from_facts refused: " + why; return false; }
        d[m] = one_chain::best_depth(c, 6);
    }
    note = fmt("expected a different depth for M-SMALL and M-LARGE; found %d and %d", d[0], d[1]);
    return d[0] != d[1];
}
static bool c_tree_cost_auto(std::string& note) {
    PAIRS {
        NEED_RESOLVE(p, m, false);
        setenv("STRATA_ONE_TREE_COST", "auto", 1);
        strata_tc_cfg c;
        FILE* lg = std::tmpfile();
        const int rc = strata_tc_load(&c, lg);
        std::fclose(lg);
        leak(true, fmt("tree cost slope on %s x %s", kPc[p].id, kMo[m].id), c.slope_us);
        if (rc != 0 || !c.on || c.slope_us != kMo[m].slope_us) {
            note = fmt("expected STRATA_ONE_TREE_COST=auto to give the slope of pair.verify.ctx_slope_us (%d for %s); found %d (one_tree_cost.hpp:20 STRATA_TC_AUTO_US, :54)", kMo[m].slope_us, kMo[m].id, c.slope_us);
            return false;
        }
    }
    note = "expected slopes 31 and 71 from the pair rows; found them";
    return true;
}

// 6 VRAM guard and graph host ----------------------------------------------------------------------------------------------------------------
static bool fake_mem(void* ctx, size_t* free_b, size_t* total_b) { *total_b = *(const size_t*) ctx; *free_b = *total_b; return true; }
static bool c_vram_guard(std::string& note) {
    PAIRS {
        NEED_RESOLVE(p, m, false);
        setenv("STRATA_ONE_VRAM_GUARD", "1", 1);
        size_t total = (size_t) kPc[p].vram_mib << 20;
        const int ok = strata::one::vg::vram_guard_start("adapt-2x2", 0, &fake_mem, &total);
        const long long lo = (long long) (strata::one::vg::vram_guard().low_bytes() >> 20), tg = (long long) (strata::one::vg::vram_guard().target_bytes() >> 20), hi = (long long) (strata::one::vg::vram_guard().high_bytes() >> 20);
        strata::one::vg::vram_guard().shutdown();
        leak(false, fmt("vram guard low on %s x %s", kPc[p].id, kMo[m].id), lo);
        leak(false, fmt("vram guard target on %s x %s", kPc[p].id, kMo[m].id), tg);
        leak(false, fmt("vram guard high on %s x %s", kPc[p].id, kMo[m].id), hi);
        if (ok != 1 || lo != kMo[m].g_low || hi != kMo[m].g_high || !(lo < tg && tg < hi)) {
            note = fmt("expected low %ld and high %ld MiB (pair.vram_guard.* of %s); found low %lld, target %lld, high %lld (one_vram_guard.hpp:35 and :59)", kMo[m].g_low, kMo[m].g_high, kMo[m].id, lo, tg, hi);
            return false;
        }
    }
    note = "expected the guard band of the pair rows; found it";
    return true;
}
// The expert picks of 16 rows: distinct experts, the rule of the table is e % 3 == 0 -> CPU. The expected counts come from a second loop, not from the planner.
static bool graph_case(int experts, int n, std::string& note, const char* what) {
    std::vector<int32_t> idx((size_t) n);
    for (int i = 0; i < n; ++i) idx[(size_t) i] = (int32_t) ((i * 7 + 3) % experts);
    std::vector<char> seen((size_t) experts, 0);
    int want_cpu = 0, want_link = 0, want_np = 0;
    for (int i = 0; i < n; ++i) { const int e = idx[(size_t) i]; if (!seen[(size_t) e]) { seen[(size_t) e] = 1; if (e % 3 == 0) ++want_cpu; else ++want_link; } if (e % 3 == 0) ++want_np; }
    one_graph_host::State s;
    one_graph_host::Ctl c;
    int n_link = 0;
    const int rc = one_graph_host::route_by_table(idx.data(), n, experts, [](int) { return true; }, [](int) { return false; }, [](int e) { return e % 3 == 0; }, s, c, n_link);
    note = fmt("expected rc 0, %d CPU experts, %d link experts, %d CPU pairs for %s (%d experts, %d pairs); found rc %d, %d, %d, %d%s", want_cpu, want_link, want_np, what, experts, n, rc, s.n_cpu, n_link, s.np,
               rc != 0 ? " (one_graph_host.hpp:116 n_experts > 128 or n > kMaxPairs 128, :18)" : "");
    return rc == 0 && s.n_cpu == want_cpu && n_link == want_link && s.np == want_np;
}
static bool c_graph_small(std::string& note) { return graph_case(kMo[0].experts, 16 * kMo[0].top_k, note, "M-SMALL"); }
static bool c_graph_experts_gt_128(std::string& note) { return graph_case(kMo[1].experts, 96, note, "M-LARGE experts"); }
static bool c_graph_pairs_gt_128(std::string& note) { return graph_case(kMo[0].experts, 16 * kMo[1].top_k, note, "top_k 10 pairs"); }
static bool c_graph_group_383(std::string& note) {
    struct G { int eid, count, pids[16], out_slots[16]; };
    const int ne = kMo[1].experts, np = 40;
    std::vector<int> pid((size_t) np), eid((size_t) np);
    std::vector<G> g((size_t) np);
    for (int j = 0; j < np; ++j) { pid[(size_t) j] = j; eid[(size_t) j] = (j * 7 + 3) % ne; }
    const int ng = one_graph_host::group_pairs(pid.data(), eid.data(), np, ne, g.data());
    note = fmt("expected %d groups for %d distinct experts of %d; found %d%s", np, np, ne, ng, ng < 0 ? " (one_graph_host.hpp:144 refuses n_experts > 256)" : "");
    return ng == np;
}

// 7 swap limits: not testable on the host (core/one_swap.hpp does not exist at the base; unit HS-1 makes it). The case is added with HS-1.

// 8 the DeepSeek rule of experts a word (U-ADAPT-DS4): no row = the model keeps its own count, whatever the card; a row of the pair is the default count (the rows come from the pair file: ds4_one_rows).
static bool c_ds4_topk(std::string& note) {
    PAIRS {
        const int got = strata::ds4::experts_per_word(-1, kMo[m].top_k);
        leak(true, fmt("experts a word on %s x %s", kPc[p].id, kMo[m].id), got);
        if (got != kMo[m].top_k) {
            note = fmt("expected the %d experts of the model (no data row says fewer) on %s (%ld MiB); found %d (ds4_experts_rule.hpp experts_per_word)", kMo[m].top_k, kPc[p].id, kPc[p].vram_mib, got);
            return false;
        }
        const int row = kMo[m].top_k - 2;   // an invented row value below the count of the model: the pair says how many a word
        const int got_row = strata::ds4::experts_per_word(-1, kMo[m].top_k, row);
        if (got_row != row) {
            note = fmt("expected the row pair.experts.active %d to be the default on %s x %s; found %d", row, kPc[p].id, kMo[m].id, got_row);
            return false;
        }
    }
    note = "expected top_k kept with no row and the row value with a row, on all 4 pairs; found both";
    return true;
}

// 9 the literal-leak check (ADAPT-AUDIT 3.3 item 8): no decision output that the cases read is a banned box literal while the fixture gives distinct primes.
// 9 U-ADAPT-CORE: the lever defaults of the core headers are the pair rows -------------------------------------------------------------------------
static bool c_pin_cap_no_row(std::string& note) {   // no PC row, no switch: no pin (fail closed), not a cap of the box
    reset_world();
    const long long got = one_huge_cap_default();
    note = fmt("expected pin cap 0 with no owner.pin_cap_gb row and no switch; found %lld%s", got, got != 0 ? " (one_huge.hpp: the default cap of the box)" : "");
    return got == 0;
}
static bool c_cache_lru_row(std::string& note) {   // the LRU depth of the lever cache is pair.cache.lru_k
    setenv("STRATA_ONE_PLACE_CACHE", "lru", 1);   // the mode is read once; no other case of this program reads it
    for (int m = 0; m < 2; ++m) {
        NEED_RESOLVE(0, m, false);
        const float got = one_cache_lru_default(0.0f);
        leak(false, fmt("cache lru_k on %s", kMo[m].id), (long long) got);
        if (got != (float) kEx[m].lru_k) { note = fmt("expected lru_k %ld (pair.cache.lru_k of %s); found %.0f (one_cache.hpp: a literal)", kEx[m].lru_k, kMo[m].id, (double) got); return false; }
    }
    note = "expected lru_k 11 and 13 (the pair rows); found them";
    return true;
}
static bool c_kv_floor_row(std::string& note) {   // the free memory that the KV pool keeps on the card is pair.kv.pool_floor_mib
    for (int m = 0; m < 2; ++m) {
        NEED_RESOLVE(0, m, false);
        const unsigned long long got = STRATA_KV_POOL_FLOOR_DFLT >> 20;
        leak(false, fmt("kv pool floor MiB on %s", kMo[m].id), (long long) got);
        if (got != (unsigned long long) kEx[m].kv_floor_mib) { note = fmt("expected %ld MiB (pair.kv.pool_floor_mib of %s); found %llu (one_kv.hpp: a literal)", kEx[m].kv_floor_mib, kMo[m].id, got); return false; }
    }
    note = "expected the KV floor 97 and 193 MiB (the pair rows); found them";
    return true;
}
static bool c_lane_spin_row(std::string& note) {   // the spin time of a pool made with no value is pair.lane.spin_us
    for (int m = 0; m < 2; ++m) {
        NEED_RESOLVE(0, m, false);
        const int got = strata::one::lane::pool::lane_spin_default();
        leak(false, fmt("lane spin us on %s", kMo[m].id), got);
        if (got != kEx[m].spin_us) { note = fmt("expected %ld us (pair.lane.spin_us of %s); found %d (one_lane_pool.hpp: a literal)", kEx[m].spin_us, kMo[m].id, got); return false; }
    }
    note = "expected the spin 53 and 59 us (the pair rows); found them";
    return true;
}
static bool c_lookup_gate_row(std::string& note) {   // the start decay of the lookup gate is pair.lookup.gate_decay
    for (int m = 0; m < 2; ++m) {
        NEED_RESOLVE(0, m, false);
        one_lookup* h = one_lookup_open("suffix", 3, 8);
        if (h == NULL) { note = "one_lookup_open gave no handle"; return false; }
        const double got = h->decay;
        one_lookup_close(h);
        if (std::fabs(got - kEx[m].gate_decay) > 1e-9) { note = fmt("expected decay %.2f (pair.lookup.gate_decay of %s); found %.2f (one_lookup.hpp: a literal)", kEx[m].gate_decay, kMo[m].id, got); return false; }
    }
    note = "expected the gate decay 0.61 and 0.67 (the pair rows); found them";
    return true;
}
struct StubOs {
    typedef int fd_t;
    static constexpr size_t kDirectAlign = 4096;
    static void* range_reserve(size_t n) { void* q = mmap(nullptr, n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); return q == MAP_FAILED ? nullptr : q; }
    static bool range_commit(void* q, size_t n) { return mprotect(q, n, PROT_READ | PROT_WRITE) == 0; }
    static void range_decommit(void* q, size_t n) { madvise(q, n, MADV_DONTNEED); }
    static void range_release(void* q, size_t n) { munmap(q, n); }
};
struct StubIo {
    struct Job {};
    explicit StubIo(int) {}
    double busy_ms() const { return 0.0; }
    void push(Job*, int, bool) {}
    void wait_any(int) {}
};
static bool c_store_cfg_rows(std::string& note) {   // the defaults of the expert store are the pair.store.* rows
    typedef strata::one::ExpertStoreT<StubOs, StubIo> Store;
    for (int m = 0; m < 2; ++m) {
        NEED_RESOLVE(0, m, false);
        const ExFx& e = kEx[m];
        Store::Cfg c;
        leak(false, fmt("store threads on %s", kMo[m].id), c.threads);
        leak(false, fmt("store reserve on %s", kMo[m].id), (long long) c.reserve);
        leak(false, fmt("store floor MiB on %s", kMo[m].id), (long long) (c.floor_bytes >> 20));
        const bool ok = c.threads == e.store_threads && (long) (c.floor_bytes >> 20) == e.store_floor_mib && std::fabs((double) c.decay - e.store_decay) < 1e-6 && c.decay_every == e.store_decay_every && (long) c.reserve == e.store_reserve;
        if (!ok) {
            note = fmt("expected threads %ld, floor %ld MiB, decay %.2f every %ld, reserve %ld (pair.store.* of %s); found %d, %zu MiB, %.2f every %d, %zu (one_store.hpp:77-95: literals)", e.store_threads, e.store_floor_mib, e.store_decay,
                       e.store_decay_every, e.store_reserve, kMo[m].id, c.threads, (size_t) (c.floor_bytes >> 20), (double) c.decay, c.decay_every, c.reserve);
            return false;
        }
    }
    note = "expected the store defaults of the pair rows; found them";
    return true;
}
static int pool_min_child(const char* txt, long long want) {   // the text of the floor is read in a child: a refusal is exit 2
    std::fflush(nullptr);
    const pid_t pid = fork();
    if (pid == 0) { const long long v = one_pool_min_mib_text(txt, 0); _exit(v == want ? 0 : 3); }
    int st = 0;
    if (pid < 0 || waitpid(pid, &st, 0) != pid || !WIFEXITED(st)) return -1;
    return WEXITSTATUS(st);
}
static bool c_pool_min_follows_vram(std::string& note) {   // the range of STRATA_ONE_PLACE_POOL_MIN_MIB is 1 to the VRAM of the card, not 256 to 32768
    NEED_RESOLVE(0, 0, false);
    const int a = pool_min_child("200", 200);
    const int b = pool_min_child(fmt("%ld", kPc[0].vram_mib + 1).c_str(), 0);
    NEED_RESOLVE(1, 0, false);
    const int c = pool_min_child("40000", 40000);
    note = fmt("expected 200 MiB read on %s (exit 0), %ld MiB refused (exit 2), 40000 MiB read on %s (exit 0); found exit %d, %d, %d%s", kPc[0].id, kPc[0].vram_mib + 1, kPc[1].id, a, b, c, (a != 0 || b != 2 || c != 0) ? " (one_place.hpp: a range of 256 to 32768)" : "");
    return a == 0 && b == 2 && c == 0;
}
static bool c_lane_threads_cap_row(std::string& note) {   // the cap of the lane threads is the row pair.lane.threads_max (M-LARGE has 11), not 16
    for (int p = 0; p < 2; ++p) {
        NEED_RESOLVE(p, 1, false);
        const int got = strata::one::lane::default_threads(kept(), 0);
        const int want = std::min((int) (kPc[p].threads / 2), (int) kEx[1].threads_max);
        leak(false, fmt("lane threads with the cap row on %s", kPc[p].id), got);
        if (got != want) { note = fmt("expected %d lane threads (min of half of pc.cpu.threads %ld and pair.lane.threads_max %ld) on %s; found %d (one_lane_env.hpp: a cap of 16)", want, kPc[p].threads, kEx[1].threads_max, kPc[p].id, got); return false; }
    }
    note = "expected 7 and 11 lane threads; found them";
    return true;
}
static bool c_proto_max_new_no_default(std::string& note) {   // the request parser sets max_new; the struct holds no number
    strata::one::proto::ParsedGen g;
    note = fmt("expected max_new 0 in a new request (the parser sets it); found %d (one_proto.hpp:40)", g.max_new);
    return g.max_new == 0;
}

static bool c_prefix_grain_row(std::string& note) {   // the grain of a radix branch point is pair.prefix.radix_grain when no switch value is set
    for (int m = 0; m < 2; ++m) {
        NEED_RESOLVE(0, m, false);
        const size_t got = strata_pfx_radix_grain(stderr);
        leak(false, fmt("prefix radix grain on %s", kMo[m].id), (long long) got);
        if ((long) got != kEx[m].radix_grain) { note = fmt("expected grain %ld (pair.prefix.radix_grain of %s); found %zu (one_prefix.hpp: a literal)", kEx[m].radix_grain, kMo[m].id, got); return false; }
    }
    note = "expected the grain 67 and 71 (the pair rows); found them";
    return true;
}
static bool c_arena_os_reserve_rows(std::string& note) {   // U-ADAPT-CORE-2: arena_admit and arena_fit read pair.arena.os_reserve_* and fail closed when absent
    reset_world();
    const int64_t r12 = 12LL << 30;
    if (one_plan::arena_fit(false, r12, 0, 0) != 0 || one_plan::arena_admit(false, 1024, r12, 0, 0).ok) {
        note = "expected arena_fit == 0 and arena_admit refused when pair.arena.os_reserve_* rows are absent (one_place.hpp: hardcoded OS reserve)";
        return false;
    }
    for (int m = 0; m < 2; ++m) {
        NEED_RESOLVE(0, m, false);
        const ExFx& ex = kEx[m];
        const int64_t min_b = static_cast<int64_t>(ex.os_res_min_mib) << 20;
        const int64_t max_b = static_cast<int64_t>(ex.os_res_max_mib) << 20;
        const int64_t rams[3] = {4LL << 30, 12LL << 30, 32LL << 30};
        for (int64_t ram : rams) {
            const int64_t frac_b = static_cast<int64_t>(static_cast<double>(ram) * ex.os_res_frac);
            const int64_t res = std::max<int64_t>(min_b, std::min<int64_t>(frac_b, max_b));
            const int64_t want_fit = ram - res;
            const int64_t got_fit = one_plan::arena_fit(false, ram, 0, 0);
            leak(false, fmt("arena fit MiB on %s ram %lld GiB", kMo[m].id, (long long) (ram >> 30)), got_fit >> 20);
            if (got_fit != want_fit) {
                note = fmt("expected arena_fit %lld on %s (ram %lld GiB, min %ld, max %ld, frac %.2f); found %lld (one_place.hpp:1301)",
                           (long long) want_fit, kMo[m].id, (long long) (ram >> 30), ex.os_res_min_mib, ex.os_res_max_mib, ex.os_res_frac, (long long) got_fit);
                return false;
            }
            if (!one_plan::arena_admit(false, want_fit, ram, 0, 0).ok || one_plan::arena_admit(false, want_fit + 1, ram, 0, 0).ok) {
                note = fmt("expected arena_admit boundary at %lld on %s (one_place.hpp:1280)", (long long) want_fit, kMo[m].id);
                return false;
            }
        }
    }
    note = "expected arena_admit and arena_fit to follow pair.arena.os_reserve_* and fail closed without rows; found them";
    return true;
}
static bool c_sample_opts_default_rows(std::string& note) {   // U-ADAPT-CORE-2: SampleOpts::top_k and last_n defaults come from pair.serve.* rows
    for (int m = 0; m < 2; ++m) {
        NEED_RESOLVE(0, m, false);
        strata_one_facts of = {nullptr, 0, 0};
        const strata_oc_facts* kf = kept();
        for (int i = 0; kf != nullptr && i < kf->n; ++i) strata_one_set(&of, kf->a[i].k, kf->a[i].v);
        std::string why;
        const int rc = strata::one::sample::serve_rows_from_facts(&of, &why);
        strata_one_facts_free(&of);
        if (rc != 0) { note = fmt("serve_rows_from_facts failed on %s: %s", kMo[m].id, why.c_str()); return false; }
        strata::one::sample::SampleOpts so;
        leak(false, fmt("sample top_k default on %s", kMo[m].id), so.top_k);
        leak(false, fmt("sample last_n default on %s", kMo[m].id), so.last_n);
        if (so.top_k != kEx[m].top_k_default || so.last_n != kEx[m].last_n_default) {
            note = fmt("expected SampleOpts defaults top_k=%d last_n=%d on %s; found top_k=%d last_n=%d (one_sample.hpp:28,33)",
                       kEx[m].top_k_default, kEx[m].last_n_default, kMo[m].id, so.top_k, so.last_n);
            return false;
        }
        std::vector<float> lg(100, 0.0f);
        std::vector<int> idx;
        std::vector<double> p;
        so.temperature = 1.0f;
        const int kept_k = strata::one::sample::cut_top_k(lg.data(), 100, so, idx, p);
        if (kept_k != kEx[m].top_k_default) {
            note = fmt("expected cut_top_k %d on %s; found %d", kEx[m].top_k_default, kMo[m].id, kept_k);
            return false;
        }
        std::vector<float> pen_lg(4, 10.0f);
        std::vector<int32_t> hist(static_cast<size_t>(kEx[m].last_n_default + 5), 0);
        hist[0] = 1;
        so.rep = 2.0f;
        strata::one::sample::apply_penalties(pen_lg.data(), 4, so, hist);
        if (std::fabs(pen_lg[0] - 5.0f) > 1e-5f || std::fabs(pen_lg[1] - 10.0f) > 1e-5f) {
            note = fmt("expected apply_penalties last_n=%d on %s (token 1 outside window); got lg[0]=%.2f lg[1]=%.2f",
                       kEx[m].last_n_default, kMo[m].id, (double) pen_lg[0], (double) pen_lg[1]);
            return false;
        }
    }
    note = "expected SampleOpts top_k (17, 29) and last_n (43, 89) defaults from pair.serve.*; found them";
    return true;
}
static bool c_vmm_heat_rows(std::string& note) {   // U-ADAPT-CORE-2: ExpertHeat and VmmPool::reclaim_chunks read pair.heat.* rows
    for (int m = 0; m < 2; ++m) {
        NEED_RESOLVE(0, m, false);
        const ExFx& ex = kEx[m];
        strata::one::HeatLayout lay;
        lay.n_phys = 1; lay.n_experts = 1; lay.prior_pick_rate = 1.0f; lay.picks_per_token = 1.0;
        strata::one::ExpertHeat eh;
        eh.init(lay, std::vector<uint16_t>{});
        const int32_t k0 = 0;
        eh.record_step(&k0, 1, 1);
        const float decay = std::pow(0.5f, 1.0f / static_cast<float>(ex.heat_half_life));
        const float conf = 1.0f / static_cast<float>(ex.heat_conf);
        const float want_score = (1.0f - conf) * 0.5f + conf * (1.0f - decay);
        const float got_score = eh.score(0);
        if (std::fabs(got_score - want_score) > 1e-6f) {
            note = fmt("expected ExpertHeat score %.7f (half_life=%ld, conf=%ld) on %s; found %.7f (one_vmm_pool.hpp:48-50)",
                       (double) want_score, ex.heat_half_life, ex.heat_conf, kMo[m].id, (double) got_score);
            return false;
        }
        strata::one::VmmPool pool;
        const uint64_t g = strata::core::g_adapt_vmm_gran;
        std::vector<strata::one::PoolSlot> slots(8);
        for (int i = 0; i < 8; ++i) {
            slots[static_cast<size_t>(i)].key = i;
            slots[static_cast<size_t>(i)].body_off = static_cast<uint64_t>(i) * g;
            slots[static_cast<size_t>(i)].body_bytes = static_cast<uint32_t>(g);
        }
        strata::one::PoolConfig pc;
        pc.min_keep_bytes = 0;
        if (!pool.init_vmm(8 * g, 8 * g, slots, pc)) { note = "pool init_vmm failed"; return false; }
        strata::one::HeatLayout play;
        play.n_phys = 1; play.n_experts = 8; play.prior_pick_rate = 0.0f; play.picks_per_token = 1.0;
        pool.heat().init(play, std::vector<uint16_t>{});
        const int32_t hot[4] = {4, 5, 6, 7};
        pool.heat().record_step(hot, 4, 1);
        size_t moved_n = 0;
        pool.reclaim_chunks(4, false, [] {}, [](uint64_t, uint64_t, uint32_t) { return true; },
                            [&](const std::vector<int>&, const std::vector<std::pair<int, uint64_t>>& mv) { moved_n = mv.size() / 2; });
        const size_t want_swaps = static_cast<size_t>(std::min<long>(4, ex.heat_max_swaps));
        leak(false, fmt("vmm reclaim swaps on %s", kMo[m].id), static_cast<long long>(moved_n));
        if (moved_n != want_swaps) {
            note = fmt("expected %zu swaps (pair.heat.max_swaps_per_reclaim=%ld) on %s; found %zu (one_vmm_pool.hpp:269)",
                       want_swaps, ex.heat_max_swaps, kMo[m].id, moved_n);
            return false;
        }
    }
    note = "expected ExpertHeat half_life/conf and VmmPool max_swaps from pair.heat.*; found them";
    return true;
}

static bool c_pool_init_follows_file_and_pc(std::string& note) {   // PS-POOL: 2 pilot files (Q3_K_XXS 10492 MiB, Q3_K 12482 MiB) x 2 PCs (RTX 16 GB class room 13613 MiB, PC-SMALL 8209 MiB)
    struct PilotFile { const char* id; unsigned long long bytes; double gb; long long want_big_mib; };
    static const PilotFile kFiles[2] = {
        {"Q3_K_XXS", 11001659392ULL, 10.24609375, 10492LL},
        {"Q3_K",     13088325632ULL, 12.189453125, 12482LL},
    };
    struct PoolPc { const char* id; long vram_mib, boot_mib; unsigned long long raw_room_mib; long long want_avail_mib; };
    // RTX-16G: raw room 15085 MiB -> minus reserve 768 MiB and kv floor 256 MiB leaves 14061 MiB (13613 MiB with 704 MiB KV); using raw room 13613+768+256 gives avail 13613 MiB.
    // PC-SMALL (kPc[0]): 8209 MiB card, raw room 7400 MiB -> minus reserve 257 MiB and kv floor 256 MiB gives avail 6887 MiB.
    static const PoolPc kPcs[2] = {
        {"RTX-16G",  16376L, 768L,          13613ULL + 768ULL + 256ULL, 13613LL},
        {"PC-SMALL", kPc[0].vram_mib, kPc[0].boot_mib, 7400ULL,          7400LL - kPc[0].boot_mib - 256LL},
    };
    FILE* pf = std::fopen((g_data + "/pair-msi-stealth16-a1vig-q4.txt").c_str(), "rb");
    if (pf == nullptr) { note = "cannot open engine/data/one/pair-msi-stealth16-a1vig-q4.txt"; return false; }
    const std::string q4_pair = slurp(pf);
    std::fclose(pf);
    auto resolve_pilot = [&](int pc_idx, const char* m_id, const std::string& model_txt, const std::string& extra_pair, std::string& lg) -> bool {
        reset_world();
        const PoolPc& pc = kPcs[pc_idx];
        const std::string t = g_work + "/pspool-" + std::to_string(pc_idx) + "-" + m_id;
        wr(t + ".pc.txt", fmt("pc.gpu.vram_mib %ld\npc.mem.avail_gb 40\nowner.min_avail_ram_gb 4\nowner.pin_cap_gb 16\npc.cpu.threads 16\npc.gpu.reserve_boot_mib %ld\n", pc.vram_mib, pc.boot_mib));
        wr(t + ".model.txt", model_txt);
        wr(t + ".pair.txt", q4_pair + "\npair.lane.row 0.93,6100000,0.011,0.03,4100000,0.28,4.1\npair.lane.ref_bytes 1204224\n" + extra_pair);
        strata_oc_facts f;
        strata_oc_facts_init(&f);
        strata_oc_set(&f, "engine", "adapt-2x2");
        FILE* logf = std::tmpfile();
        const int rc = strata_op_resolve((g_data + "/one-profile.txt").c_str(), (t + ".pc.txt").c_str(), (t + ".model.txt").c_str(), (t + ".pair.txt").c_str(), "A", &f, strata_op_global(), logf);
        lg = slurp(logf);
        std::fclose(logf);
        strata_oc_facts_free(&f);
        return rc == 0;
    };
    unsigned long long got_big[2] = {0, 0};
    for (int p = 0; p < 2; ++p) {
        for (int m = 0; m < 2; ++m) {
            std::string lg;
            const std::string mtxt = fmt("arch qwen4exp\nnum_hidden_layers 41\nn_routed_experts 256\nnum_experts_per_tok 8\nexpert_bytes %llu\nexperts_gb %.9f\n",
                                         kFiles[m].bytes, kFiles[m].gb);
            if (!resolve_pilot(p, kFiles[m].id, mtxt, "", lg)) { note = fmt("resolve failed for %s x %s: %s", kPcs[p].id, kFiles[m].id, lg.c_str()); return false; }
            if (strata_oc_get(kept(), "pair.pool.init_mib") != nullptr) {
                note = fmt("pair-msi-stealth16-a1vig-q4.txt still holds static pair.pool.init_mib=%s", strata_oc_get(kept(), "pair.pool.init_mib"));
                return false;
            }
            const unsigned long long got_b = one_pool_init_bytes(kept(), 0ULL, kPcs[p].raw_room_mib << 20, 1, 32768);
            const long long got_mib = (long long)(got_b >> 20);
            leak(false, fmt("pool init MiB on %s x %s", kPcs[p].id, kFiles[m].id), got_mib);
            if (p == 0) {
                got_big[m] = got_b;
                if (got_b != kFiles[m].bytes) {
                    note = fmt("expected %s on %s to start at %lld MiB (%llu B); found %lld MiB (%llu B)", kFiles[m].id, kPcs[p].id, kFiles[m].want_big_mib, kFiles[m].bytes, got_mib, got_b);
                    return false;
                }
            } else {
                const unsigned long long want_b = (unsigned long long)kPcs[p].want_avail_mib << 20;
                if (got_b != want_b || got_b >= kFiles[m].bytes) {
                    note = fmt("expected %s on %s to clamp to %lld MiB (< %lld MiB); found %lld MiB", kFiles[m].id, kPcs[p].id, kPcs[p].want_avail_mib, kFiles[m].want_big_mib, got_mib);
                    return false;
                }
            }
        }
    }
    if (got_big[0] == got_big[1]) { note = "expected Q3_K_XXS and Q3_K to yield different pool init sizes on RTX-16G"; return false; }
    // Verify fallback path (dflt_expert_bytes when m.expert_bytes absent), m.experts_gb fallback, m.expert_bytes precedence, reserve_fallback_mib, and explicit pair.pool.init_mib override.
    std::string lg;
    if (!resolve_pilot(0, "dflt", "arch qwen4exp\nnum_hidden_layers 41\nn_routed_experts 256\nnum_experts_per_tok 8\n", "", lg)) { note = fmt("resolve dflt failed: %s", lg.c_str()); return false; }
    const unsigned long long from_dflt = one_pool_init_bytes(kept(), kFiles[0].bytes, kPcs[0].raw_room_mib << 20, 1, 32768);
    if (from_dflt != kFiles[0].bytes) { note = fmt("expected dflt_expert_bytes fallback %llu; found %llu", kFiles[0].bytes, from_dflt); return false; }
    if (!resolve_pilot(0, "gb", fmt("arch qwen4exp\nnum_hidden_layers 41\nn_routed_experts 256\nnum_experts_per_tok 8\nexperts_gb %.9f\n", kFiles[0].gb), "", lg)) { note = fmt("resolve gb failed: %s", lg.c_str()); return false; }
    const unsigned long long from_gb = one_pool_init_bytes(kept(), 0ULL, kPcs[0].raw_room_mib << 20, 1, 32768);
    if (from_gb != kFiles[0].bytes) { note = fmt("expected m.experts_gb fallback %llu; found %llu", kFiles[0].bytes, from_gb); return false; }
    if (!resolve_pilot(0, "prec", fmt("arch qwen4exp\nnum_hidden_layers 41\nn_routed_experts 256\nnum_experts_per_tok 8\nexpert_bytes %llu\nexperts_gb 10.0\n", kFiles[0].bytes), "", lg)) { note = fmt("resolve prec failed: %s", lg.c_str()); return false; }
    const unsigned long long from_prec = one_pool_init_bytes(kept(), 0ULL, kPcs[0].raw_room_mib << 20, 1, 32768);
    if (from_prec != kFiles[0].bytes) { note = fmt("expected m.expert_bytes %llu over rounded experts_gb; found %llu", kFiles[0].bytes, from_prec); return false; }
    if (!resolve_pilot(0, "ov", "arch qwen4exp\nnum_hidden_layers 41\nn_routed_experts 256\nnum_experts_per_tok 8\nexpert_bytes 11001659392\n", "\npair.pool.init_mib 6144\n", lg)) { note = fmt("resolve ov failed: %s", lg.c_str()); return false; }
    const unsigned long long from_ov = one_pool_init_bytes(kept(), 0ULL, kPcs[0].raw_room_mib << 20, 1, 32768);
    if (from_ov != (6144ULL << 20)) { note = fmt("expected override 6144 MiB; found %llu MiB", (unsigned long long)(from_ov >> 20)); return false; }
    note = "expected 10492 MiB and 12482 MiB on RTX-16G, 6887 MiB clamp on PC-SMALL, dflt fallback, and 6144 MiB override; found them";
    return true;
}

static bool leak_scan(const std::vector<Leak>& v, std::string& note) {
    std::string hits;
    for (const Leak& l : v) for (long long b : kBanned) if (l.v == b) hits += fmt(" [%s = %lld]", l.name.c_str(), l.v);
    note = hits.empty() ? fmt("expected no banned literal in %zu decision outputs; found none", v.size()) : fmt("expected no banned literal in %zu decision outputs; found:%s", v.size(), hits.c_str());
    return hits.empty();
}
static bool c_leak_core(std::string& note) { return leak_scan(g_leak_core, note); }
static bool c_leak_opt(std::string& note) { return leak_scan(g_leak_opt, note); }

// 10 U-ADAPT-OPT: additional one/opt sites beyond the initial 9 cases -------------------------------------------------------------------------
static bool c_pxc_max_m_from_pair(std::string& note) {
    NEED_RESOLVE(0, 0, false);
    const int lru0 = one_pxc::max_m(one_pxc::kFormLru, 200);
    const int e2p0 = one_pxc::max_m(one_pxc::kFormE2p, 70);   // 70 / 5 = 14 (< 19)
    NEED_RESOLVE(0, 1, false);
    const int lru1 = one_pxc::max_m(one_pxc::kFormLru, 200);
    const int e2p1 = one_pxc::max_m(one_pxc::kFormE2p, 140);  // 140 / 7 = 20 (< 23)
    note = fmt("expected lru 19,23 and e2p 14,20 from pair.pxc.*; found %d,%d and %d,%d", lru0, lru1, e2p0, e2p1);
    return lru0 == 19 && lru1 == 23 && e2p0 == 14 && e2p1 == 20;
}
static bool c_tree_cost_ref_and_min_share(std::string& note) {
    NEED_RESOLVE(0, 0, false);
    setenv("STRATA_ONE_TREE_COST", "auto", 1);
    strata_tc_cfg c;
    FILE* lg = std::tmpfile();
    const int rc = strata_tc_load(&c, lg);
    std::fclose(lg);
    const double floored = strata_tc_vnode_ms_cfg(&c, 100.0, 0);   // pos 0 < ref 3001: min_share 0.30 gives < 50.0 (exact: 99.906969)
    const double low_floor = strata_tc_vnode_ms_cfg(&c, 0.01, 0);  // 0.01 + 31 * (-3.001) / 1000 = -0.083 -> clamped to 0.30 * 0.01 = 0.003
    note = fmt("expected ref_pos 3001 and min_share floor 0.003; found rc=%d ref=%d low_floor=%.4f (unused=%.4f)", rc, c.ref_pos, low_floor, floored);
    return rc == 0 && c.ref_pos == 3001 && std::fabs(low_floor - 0.003) < 1e-6;
}
static bool c_prefetch_rows_and_beyond_64(std::string& note) {
    NEED_RESOLVE(0, 0, false);
    const one_d2_cfg_t cfg = one_d2_default_cfg(2, 100, 80, 70, ONE_D2_POLICY_EWMA);
    if (cfg.decay_num != 5u || cfg.decay_den != 11u || cfg.hyst_q8 != 283u || cfg.recency_boost != 197u) {
        note = fmt("expected pair.prefetch.* (5,11,283,197); found (%u,%u,%u,%u)", cfg.decay_num, cfg.decay_den, cfg.hyst_q8, cfg.recency_boost);
        return false;
    }
    one_d2_cache_t st;
    if (!one_d2_init(&st, &cfg)) { note = "one_d2_init failed"; return false; }
    std::vector<uint32_t> dp(200, 1u);
    std::vector<uint8_t> t1(200, 1u);
    one_d2_observe(&st, dp.data(), t1.data());
    std::vector<one_d2_plan_item_t> plan(80);
    const int32_t np = one_d2_plan(&st, plan.data(), 80);
    one_d2_free(&st);
    note = fmt("expected 70 planned items (>64); found %d", (int) np);
    return np == 70;
}
static bool c_async_rows_and_long_path(std::string& note) {
    NEED_RESOLVE(0, 0, false);
    strata_as_cfg c{};
    const int prc = strata_as_parse("1", nullptr, nullptr, 16, &c);
    if (prc != 0 || c.layers != 3 || c.tau_pm != 613) {
        note = fmt("expected pair.async.* layers=3 tau_pm=613; found rc=%d layers=%d tau=%d", prc, c.layers, c.tau_pm);
        return false;
    }
    std::vector<int> tok(42), par(42), ctok(41);
    std::vector<float> cprob(41, 0.99f);
    for (int i = 0; i < 42; ++i) { tok[i] = i + 10; par[i] = i - 1; }
    for (int i = 0; i < 41; ++i) ctok[i] = i + 11;
    strata_as_guess g{};
    const int ok = strata_as_pick(tok.data(), par.data(), 42, ctok.data(), cprob.data(), 41, 0, 40, 500, &g);
    note = fmt("expected n_path 40 (>32); found ok=%d n_path=%d", ok, g.n_path);
    return ok == 1 && g.n_path == 40;
}
static bool c_defer_max_from_pair(std::string& note) {
    NEED_RESOLVE(0, 1, false);   // pair.defer.max = 9
    const int ok7 = strata::one::defer::parse("7");
    NEED_RESOLVE(0, 0, false);   // pair.defer.max = 5
    const int bad7 = strata::one::defer::parse("7");
    note = fmt("expected parse(7)=7 under max=9 and -1 under max=5; found %d and %d", ok7, bad7);
    return ok7 == 7 && bad7 == -1;
}
static bool c_flat_verify_rows_from_pair(std::string& note) {
    NEED_RESOLVE(0, 0, false);   // pair.flat_verify.rows_per_block = 7
    std::fflush(nullptr);
    const pid_t pid = fork();
    if (pid == 0) {
        setenv("STRATA_ONE_FLATV", "1", 1);
        freopen("/dev/null", "w", stderr);
        const int nsp = strata_fv_nsp(4, 10, 100);
        _exit(nsp == 28 ? 0 : 3);
    }
    int st = 0;
    const bool ok = pid > 0 && waitpid(pid, &st, 0) == pid && WIFEXITED(st) && WEXITSTATUS(st) == 0;
    note = fmt("expected strata_fv_nsp(4,10,100)=28 with rows_per_block=7; child status=%d", WIFEXITED(st) ? WEXITSTATUS(st) : -1);
    return ok;
}
static bool c_df2_block_and_margin_from_pair(std::string& note) {
    NEED_RESOLVE(0, 0, false);   // pair.df2.max_block = 20, pair.df2.ring_margin = 7
    const std::string fp = g_work + "/test_df2_b20.df2p";
    std::string idx = "cfg hidden 128\ncfg vocab 1000\ncfg taps 0\ncfg block 20\ncfg mask_token 1\nt x F32 1 1 0 4\n";
    FILE* f = std::fopen(fp.c_str(), "wb");
    if (f == nullptr) { note = "fopen failed"; return false; }
    uint32_t hdr[3] = {0, 1, (uint32_t) idx.size()};
    std::memcpy(&hdr[0], "DF2P", 4);
    std::fwrite(hdr, 4, 3, f);
    std::fwrite(idx.data(), 1, idx.size(), f);
    uint32_t zero = 0;
    std::fwrite(&zero, 4, 1, f);
    std::fclose(f);
    one_df2_dims d{};
    char why[256] = {};
    const int hrc = one_df2_read_header(fp.c_str(), &d, why, sizeof why);
    if (hrc != 0 || d.block != 20) {
        note = fmt("expected one_df2_read_header(block=20) rc=0; found rc=%d (%s)", hrc, why);
        return false;
    }
    d.kv_heads = 1; d.heads = 1; d.head_dim = 64; d.rank = 4; d.inter = 128; d.conv_group = 4; d.layers = 1; d.window = 25;
    one_df2_kfacts kf{1, 1, 64, 4, 64, 256, 20, 32, 4};   // window 25 + margin 7 <= ring 32 (fails with hardcoded +16)
    const int krc = one_df2_kernel_fit(&d, &kf, why, sizeof why);
    note = fmt("expected one_df2_kernel_fit(window=25, ring=32, margin=7) rc=0; found rc=%d (%s)", krc, why);
    return krc == 0;
}
static bool c_drafter_batch_beyond_16(std::string& note) {
    NEED_RESOLVE(0, 0, false);   // pair.draft.max_batch = 20
    strata_drafter base{};
    base.propose = [](strata_drafter*, int, int32_t, int64_t, const strata_dr_budget*, strata_dr_tree* out) -> int { out->n = 1; return 1; };
    strata_drafter_batch b{&base, 20, nullptr};
    strata_dr_budget bud{1, 2, 1, 0, 0, 0};
    std::vector<strata_dr_req> reqs(20);
    std::vector<strata_dr_tree> outs(20);
    std::vector<int> ok(20, 0);
    for (int i = 0; i < 20; ++i) reqs[i] = strata_dr_req{i, 1, 0};
    int uk = 0;
    const int got = strata_dr_propose_n(&b, reqs.data(), 20, &bud, 0, outs.data(), ok.data(), &uk, nullptr);
    note = fmt("expected strata_dr_propose_n(20)=20 under pair.draft.max_batch=20; found %d", got);
    return got == 20;
}
static bool c_lowbit_caps_from_facts(std::string& note) {
    NEED_RESOLVE(0, 0, false);   // pair.lowbit.max_cap = 11, max_layers = 4201, max_experts = 1103
    strata::one::lowbit::Cfg c{};
    const int prc = strata::one::lowbit::parse("500", "11", &c);
    if (prc != 0 || c.max_tok != 11) {
        note = fmt("expected lowbit::parse('500','11') rc=0 max_tok=11; found rc=%d max_tok=%d", prc, c.max_tok);
        return false;
    }
    const std::string cp = g_work + "/lowbit_copies.txt";
    wr(cp, "4150 1050\n");
    const long long rows = strata::one::lowbit::load_copies_from(cp.c_str());
    note = fmt("expected load_copies_from(4150 1050)=1; found %lld", rows);
    return rows == 1;
}
static bool c_read_split_rates_from_facts(std::string& note) {
    NEED_RESOLVE(0, 0, false);   // pair.lane.row in kept facts; clear overlay so STRATA_ONE_PAIR_LANE is absent and kept facts must supply it
    strata_one_ov_clear();
    unsetenv("STRATA_ONE_PAIR_LANE");
    std::fflush(nullptr);
    OnePairRates r{};
    std::memset(&r, 0, sizeof r);
    const int rc = one_rs_rates_env(&r);
    note = fmt("expected one_rs_rates_env from kept facts pair.lane.row rc=0 r_link=%g; found rc=%d r_link=%g", (double) kPc[0].link_bytes_ms, rc, r.r_link);
    return rc == 0 && std::fabs(r.r_link - (double) kPc[0].link_bytes_ms) < 1.0;
}
static bool c_tcms_rows_from_pair(std::string& note) {
    reset_world();
    const int r0 = strata::one::one_tcms_rows();
    NEED_RESOLVE(0, 0, false);
    const int r1 = strata::one::one_tcms_rows();
    NEED_RESOLVE(0, 1, false);
    const int r2 = strata::one::one_tcms_rows();
    note = fmt("expected pair.tcms.rows 0 unset, 19 and 23 on models; found %d, %d, %d", r0, r1, r2);
    return r0 == 0 && r1 == 19 && r2 == 23;
}
static bool c_read_split_u3_rate_rows(std::string& note) {
    strata_oc_facts f;
    strata_oc_facts_init(&f);
    OnePairRates r{};
    const int bad = one_rs_rates_from_facts(&f, "b1 | pack | card | fmt | 4 threads, 1 readers", &r);
    strata_oc_set(&f, "pair.lane.row", "0.93,6100000,0.011,0.03,4100000,0.28,4.1");
    strata_oc_set(&f, "pair.rate.key", "b1 | pack | card | fmt | 4 threads, 1 readers");
    strata_oc_set(&f, "pair.rate.k.b1___pack___card___fmt___4_threads__1_readers.r_cpu", "9700000");
    strata_oc_set(&f, "pair.rate.k.b1___pack___card___fmt___4_threads__1_readers.o_cpu", "0.17");
    strata_oc_set(&f, "pair.rate.k.b1___pack___card___fmt___4_threads__1_readers.r_link", "8300000");
    strata_oc_set(&f, "pair.rate.k.b1___pack___card___fmt___4_threads__1_readers.o_stage", "0.29");
    strata_oc_set(&f, "pair.rate.k.b1___pack___card___fmt___4_threads__1_readers.t_card", "0.023");
    strata_oc_set(&f, "pair.rate.k.b1___pack___card___fmt___4_threads__1_readers.disk", "5.3");
    const int ok = one_rs_rates_from_facts(&f, nullptr, &r);
    strata_oc_facts_free(&f);
    note = fmt("expected bad=2 then ok=0 with U3 rates (r_cpu=9.7e6, r_link=8.3e6, o_stage=0.29, t_card=0.023, disk=5.3); found bad=%d ok=%d r_cpu=%g r_link=%g o_stage=%g", bad, ok, r.r_cpu, r.r_link, r.o_stage);
    return bad == 2 && ok == 0 && std::fabs(r.r_cpu - 9.7e6) < 1.0 && std::fabs(r.r_link - 8.3e6) < 1.0 && std::fabs(r.o_stage - 0.29) < 1e-6 && std::fabs(r.t_card - 0.023) < 1e-6 && std::fabs(r.disk - 5.3) < 1e-6;
}

// The order matters: the two leak cases read what the cases before them noted.
static const Case kCases[] = {
    {"fixtures_resolve", nullptr, c_fixtures_resolve},
    {"pin_cap_small", nullptr, c_pin_cap_small},
    {"pin_cap_big_default", nullptr, c_pin_cap_big},
    {"pin_cap_big_set_gb", nullptr, c_pin_cap_set_big},
    {"store_gb_row", nullptr, c_store_gb_row},
    {"arena_gb_row", nullptr, c_arena_gb_row},
    {"store_cap_small", nullptr, c_store_cap_small},
    {"store_cap_big", nullptr, c_store_cap_big},
    {"reserve_scales_with_n_and_c", nullptr, c_reserve_scales},
    {"reserve_differs_by_pc", nullptr, c_reserve_differs_by_pc},
    {"reserve_no_literal_row", nullptr, c_reserve_no_literal_row},
    {"reserve_strict_missing_faults", nullptr, c_reserve_strict_missing},
    {"reserve_fallback_row_is_last", nullptr, c_reserve_fallback_row},
    {"route_table_24_layers", nullptr, c_route_table_small},
    {"route_table_80_layers", nullptr, c_route_table_large},
    {"route_experts_61", nullptr, c_route_experts_small},
    {"route_experts_383", nullptr, c_route_experts_large},
    {"route_follows_link_rate", nullptr, c_route_follows_link},
    {"pxc_jobs_61_experts", nullptr, c_pxc_jobs_small},
    {"pxc_jobs_160_experts", nullptr, c_pxc_jobs_large},
    {"pxc_slots_beyond_1024", nullptr, c_pxc_slots_beyond_1024},
    {"pxc_auto_slots_follow_fixture", nullptr, c_pxc_auto_slots},
    {"lane_threads_pcore_list", nullptr, c_lane_pcore_list},
    {"lane_threads_no_list_small", nullptr, c_lane_nolist_small},
    {"lane_threads_no_list_big", nullptr, c_lane_nolist_big},
    {"chain_depth_small_4_alphas", nullptr, c_chain_depth_small},
    {"chain_depth_differs_by_model", nullptr, c_chain_depth_differs},
    {"chain_six_alphas", nullptr, c_chain_six_alphas},
    {"tree_cost_auto_from_pair", nullptr, c_tree_cost_auto},
    {"vram_guard_from_pair", nullptr, c_vram_guard},
    {"graph_host_61_experts", nullptr, c_graph_small},
    {"graph_host_383_experts", nullptr, c_graph_experts_gt_128},
    {"graph_host_160_pairs", nullptr, c_graph_pairs_gt_128},
    {"graph_host_group_383_experts", nullptr, c_graph_group_383},
    {"ds4_topk_kept", nullptr, c_ds4_topk},
    {"pin_cap_no_row_is_zero", nullptr, c_pin_cap_no_row},
    {"cache_lru_k_row", nullptr, c_cache_lru_row},
    {"kv_pool_floor_row", nullptr, c_kv_floor_row},
    {"lane_spin_row", nullptr, c_lane_spin_row},
    {"lookup_gate_decay_row", nullptr, c_lookup_gate_row},
    {"store_cfg_rows", nullptr, c_store_cfg_rows},
    {"pool_min_mib_follows_vram", nullptr, c_pool_min_follows_vram},
    {"lane_threads_cap_row", nullptr, c_lane_threads_cap_row},
    {"proto_max_new_no_default", nullptr, c_proto_max_new_no_default},
    {"prefix_radix_grain_row", nullptr, c_prefix_grain_row},
    {"arena_os_reserve_rows", nullptr, c_arena_os_reserve_rows},
    {"sample_opts_default_rows", nullptr, c_sample_opts_default_rows},
    {"vmm_heat_rows", nullptr, c_vmm_heat_rows},
    {"pool_init_follows_file_and_pc", nullptr, c_pool_init_follows_file_and_pc},
    {"literal_leak_core", nullptr, c_leak_core},
    {"literal_leak_opt", nullptr, c_leak_opt},
    {"pxc_max_m_from_pair", nullptr, c_pxc_max_m_from_pair},
    {"tree_cost_ref_and_min_share", nullptr, c_tree_cost_ref_and_min_share},
    {"prefetch_rows_and_beyond_64", nullptr, c_prefetch_rows_and_beyond_64},
    {"async_rows_and_long_path", nullptr, c_async_rows_and_long_path},
    {"defer_max_from_pair", nullptr, c_defer_max_from_pair},
    {"flat_verify_rows_from_pair", nullptr, c_flat_verify_rows_from_pair},
    {"df2_block_and_margin_from_pair", nullptr, c_df2_block_and_margin_from_pair},
    {"drafter_batch_beyond_16", nullptr, c_drafter_batch_beyond_16},
    {"lowbit_caps_from_facts", nullptr, c_lowbit_caps_from_facts},
    {"read_split_rates_from_facts", nullptr, c_read_split_rates_from_facts},
    {"tcms_rows_from_pair", nullptr, c_tcms_rows_from_pair},
    {"read_split_u3_rate_rows", nullptr, c_read_split_u3_rate_rows},
};

int main(int argc, char** argv) {
    if (argc < 3) { std::printf("usage: adapt_2x2_test <work dir> <engine/data/one> [--strict]\n"); return 64; }
    g_work = argv[1];
    g_data = argv[2];
    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--strict") == 0) g_strict = true;
        else { std::printf("unknown argument %s\n", argv[i]); return 64; }
    }
    ::mkdir(g_work.c_str(), 0755);
    for (const Case& k : kCases) {
        std::string note;
        const bool ok = k.fn(note);
        if (ok && k.owed == nullptr) { ++g_pass; std::printf("ok   %s | %s\n", k.name, note.c_str()); }
        else if (ok) { ++g_stale; std::printf("STALE OWED %s: remove the tag (%s) | %s\n", k.name, k.owed, note.c_str()); }
        else if (k.owed == nullptr) { ++g_fails; std::printf("FAIL %s | %s\n", k.name, note.c_str()); }
        else if (g_strict) { ++g_strict_red; std::printf("FAIL %s (owed: %s) | %s\n", k.name, k.owed, note.c_str()); }
        else { ++g_owed; std::printf("OWED %s %s | %s\n", k.name, k.owed, note.c_str()); }
    }
    reset_world();
    std::printf("adapt_2x2: %d ok, %d owed, %d red under --strict, %d stale, %d fail\n", g_pass, g_owed, g_strict_red, g_stale, g_fails);
    return (g_fails > 0 || g_stale > 0 || g_strict_red > 0) ? 1 : 0;
}
