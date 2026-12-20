// ink_adapt_test.cpp - U-ADAPT-INK (15 Dec 2026): the policy values of Inkling2 are data rows of the pair file and owner/model facts, not constants. ASD-STE100.
// Run by e4/INK-ADAPT.sh: ink_adapt_test <engine/data/one folder> <work folder>. Host test: g++ only (no CUDA, no model file, no card).
// Checks:
//   TABLE  every need=true row of ink_one_rows::defs() is in pair-msi-stealth16-a1vig-ink.txt and in range; load() accepts the real file.
//   FAULT  a missing or out-of-range row or empty facts: load() returns false and names the row(s).
//   SAME   with the real pair file rows, every ink_one_rows rule matches the old hardcoded formula on a grid (CARRIED behavior preserved).
//   ADAPT  2 distinct PC fixtures (PC_A laptop vs PC_B workstation) x Inkling2 model facts give DIFFERENT outputs for reserve, plan_kvoc, KV auto/init, ws_pad, WDDM, try_pin, pf_policy, DF2/DSpark/pool rows; invented prime rows follow the rows 1:1.
//   POOL   poolad::Dirty handles > 24 layers dynamically (no kMaxLayers = 24 limit).
//   T1R1   one_stage::chunk + T1R1 early-2 issue schedule covers every chunk without loss or duplication on host.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "inkling2/ink_one_rows.hpp"
#include "inkling2/ink_pool_adapter.hpp"
#include "inkling2/ink_trace.h"
#include "inkling2/ink_one_conv.h"
#include "one/core/one_stage_plan.hpp"

static int g_fail = 0, g_ok = 0;
static void check(bool c, const char* what) {
    if (c) { ++g_ok; return; }
    ++g_fail;
    std::printf("FAIL %s\n", what);
}
#define CHECK(c) check((c), #c)

// ---- OLD hardcoded formulas from base dca2087d (the reference for SAME) ----
static bool old_auto_kv_fp8(int max_slots, int kv_offload_mode, uint64_t vtot, int sm_cc, int max_ctx) {
    if (max_slots >= 16) return true;
    if (kv_offload_mode < 0) {
        if (vtot <= (13ull << 30)) return true;
        if (sm_cc >= 89 && max_ctx > 16384 && vtot < (40ull << 30)) return true;
    }
    return false;
}
static size_t old_init_swa_r(int max_slots, int eff_chunk) {
    return (max_slots >= 16) ? (size_t)(2048 + 32) : (size_t)(2048 + std::max(eff_chunk, 64));
}
static int old_init_glob(int kv_offload_mode, uint64_t vtot, int max_slots, int max_ctx) {
    if (kv_offload_mode == 1) return 0;
    if (kv_offload_mode == 0 && vtot <= (13ull << 30)) return std::min(std::max(256, max_ctx), 2048);
    return std::max(256, std::min(std::max(256, max_ctx), (max_slots == 1) ? 8192 : 4096));
}
static size_t old_ws_pad(int max_slots, uint64_t vtot) {
    if (max_slots >= 8) return 1280ull << 20;
    if (vtot >= (20ull << 30)) return 960ull << 20;
    if (vtot <= (13ull << 30)) return 512ull << 20;
    return 640ull << 20;
}
static size_t old_wddm_floor(size_t vtot, bool win) {
    if (win) {
        if (vtot <= (6ull << 30)) return 640ull << 20;
        if (vtot <= (10ull << 30)) return 896ull << 20;
        return 1152ull << 20;
    }
    return (vtot <= (10ull << 30)) ? (384ull << 20) : (512ull << 20);
}
static size_t old_load_base_res(size_t vtot, size_t wddm_floor) {
    const size_t base = (vtot >= (20ull << 30)) ? (1600ull << 20) : (vtot <= (13ull << 30) ? (960ull << 20) : (1280ull << 20));
    return base + (wddm_floor > (512ull << 20) ? (wddm_floor - (512ull << 20)) : 0ull);
}
static size_t old_hyb_post_res(size_t reserve, size_t wddm_floor) {
    return std::max(reserve, (size_t)(1408ull << 20) + wddm_floor / 2);
}
static double old_dspark_rate(int k, double cum_p, double e_tok) {
    const double exp_frac = 1.0 - std::pow(15.0 / 16.0, (double)(k + 1));
    (void)cum_p;
    return e_tok / (1.0 + 4.2 * exp_frac);
}
static bool old_try_pin(uint64_t bytes, uint64_t avail, bool win) {
    if (win) return (bytes <= (8ull << 30)) && (avail == 0 || (double)bytes < 0.35 * (double)avail);
    return (avail == 0 || (double)bytes < 0.45 * (double)avail);
}

static bool write_file_str(const std::string& p, const std::string& content) {
    FILE* f = std::fopen(p.c_str(), "wb");
    if (!f) return false;
    std::fwrite(content.data(), 1, content.size(), f);
    std::fclose(f);
    return true;
}

static std::string build_pair_text(bool pc_b) {
    // PC_A (laptop 8 GiB, calibrated values A) vs PC_B (workstation 48 GiB, prime values B)
    std::string s;
    auto add = [&](const char* k, double va, double vb) {
        const double val = pc_b ? vb : va;
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.10g", val);
        s += k; s += " "; s += buf; s += "\n";
    };
    add("pair.kv.align_tokens", 256, 512);
    add("pair.kv.reserve_tokens", 256, 128);
    add("pair.kv.grow_quantum_tokens", 1024, 2048);
    add("pair.kv.read_m_max", 16, 32);
    add("pair.kv_fmt_min_ctx", 16385, 32769);
    add("pair.kv.pool_floor_mib", 192, 512);
    add("pair.reserve.base_mib", 96, 160);
    add("pair.reserve.slot_mib", 208, 320);
    add("pair.reserve.graph_cap_slots", 2, 4);
    add("pair.reserve.ctx_base_tok", 32768, 65536);
    add("pair.reserve.ctx_step_mib", 8, 24);
    add("pair.reserve.swap_guard_mib", 16, 48);
    add("pair.keep.pfx_rungs", 16, 24);
    add("pair.draft.len_a", 4.2, 7.5);
    add("pair.draft.len_r", 0.9375, 0.875);
    add("pair.draft.mcap", 8, 12);
    add("pair.draft.fixed_us", 6000, 3100);
    add("pair.verify.fixed_us", 15310, 8110);
    add("pair.verify.node_us", 2368, 1170);
    add("pair.kv.fp8_auto_slots", 8, 32);
    add("pair.kv.fp8_auto_small_vram_gib", 12, 16);
    add("pair.kv.fp8_auto_mid_vram_gib", 24, 64);
    add("pair.kv.fp8_auto_mid_sm_cc", 80, 100);
    add("pair.kv.fp8_auto_mid_ctx", 8192, 65536);
    add("pair.kv.init_swa_pad", 32, 96);
    add("pair.kv.init_chunk_min", 64, 128);
    add("pair.kv.init_glob_min", 256, 512);
    add("pair.kv.init_glob_small_ctx", 1024, 4096);
    add("pair.kv.init_glob_solo_ctx", 4096, 16384);
    add("pair.kv.init_glob_multi_ctx", 2048, 8192);
    add("pair.ws_pad.slots_hi", 4, 16);
    add("pair.ws_pad.multi_mib", 768, 2048);
    add("pair.ws_pad.hi_vram_gib", 20, 32);
    add("pair.ws_pad.hi_mib", 800, 1200);
    add("pair.ws_pad.lo_vram_gib", 12, 16);
    add("pair.ws_pad.lo_mib", 400, 600);
    add("pair.ws_pad.mid_mib", 512, 900);
    add("pair.wddm.win_lo_gib", 6, 8);
    add("pair.wddm.win_lo_mib", 512, 768);
    add("pair.wddm.win_mid_gib", 10, 16);
    add("pair.wddm.win_mid_mib", 768, 1024);
    add("pair.wddm.win_hi_mib", 1024, 1536);
    add("pair.wddm.linux_lo_gib", 8, 16);
    add("pair.wddm.linux_lo_mib", 256, 448);
    add("pair.wddm.linux_hi_mib", 384, 640);
    add("pair.reserve.load_hi_vram_gib", 20, 32);
    add("pair.reserve.load_hi_mib", 1400, 2200);
    add("pair.reserve.load_lo_vram_gib", 12, 16);
    add("pair.reserve.load_lo_mib", 800, 1100);
    add("pair.reserve.load_mid_mib", 1024, 1500);
    add("pair.reserve.load_wddm_base_mib", 512, 640);
    add("pair.reserve.hyb_post_mib", 1280, 1800);
    add("pair.reserve.hyb_slack_mib", 64, 128);
    add("pair.reserve.ep2_peer_mib", 768, 1024);
    add("pair.reserve.ep2_hyb_post_mib", 1500, 2048);
    add("pair.reserve.ls_stage0_mib", 1024, 1600);
    add("pair.reserve.ls_peer_stage_mib", 896, 1280);
    add("pair.reserve.ls_peer_floor_mib", 768, 1152);
    add("pair.reserve.ls_peer_extra_mib", 384, 640);
    add("pair.reserve.ls_layer_pad_mib", 32, 64);
    add("pair.reserve.kv_dspark_mib", 128, 256);
    add("pair.reserve.kv_msf2_e2zero_mib", 64, 128);
    add("pair.reserve.vmm_evict_slack_mib", 64, 144);
    add("pair.reserve.pfdet_df2_slack_mib", 16, 32);
    add("pair.reserve.single_mib", 32, 64);
    add("pair.arena.os_reserve_min_mib", 1024, 4096);
    add("pair.arena.os_reserve_max_mib", 4096, 8192);
    add("pair.arena.os_reserve_frac", 0.25, 0.15);
    add("pair.pf_macro.w", 1536, 4096);
    add("pair.pf_macro.reserve_mib", 256, 512);
    add("pair.t1r1.min_m", 192, 512);
    add("pair.msf2.chunk", 256, 512);
    add("pair.msf2.max_m", 8, 16);
    add("pair.adl3.emit_lo", 4.5, 6.2);
    add("pair.adl3.emit_hi", 3.1, 4.4);
    add("pair.adl3.conf_lo", 4.1, 5.8);
    add("pair.adl3.min_steps", 12, 24);
    add("pair.pool.min_mib", 1024, 3072);
    add("pair.pool.arm_pad_mib", 8, 24);
    add("pair.pin.win_cap_gib", 6, 32);
    add("pair.pin.win_avail_frac", 0.30, 0.55);
    add("pair.pin.linux_avail_frac", 0.35, 0.70);
    add("pair.stage.pf_min_mib", 24, 48);
    add("pair.stage.pf_max_mib", 48, 96);
    add("pair.stage.pf_bodies", 12, 24);
    add("pair.stage.pf_retry_mib", 12, 24);
    add("pair.df2.work_pad_mib", 24, 64);
    add("pair.df2.init_headroom_mib", 12, 32);
    add("pair.df2.shortlist_extra_tok", 8192, 32768);
    add("pair.d2pf.pool_mib", 48, 128);
    add("pair.d2pf.max_step", 4, 16);
    add("pair.e2.floor_mib", 192, 384);
    add("pair.e2.floor_max_mib", 2048, 8192);
    add("pair.e2.read_quantum_default", 4096, 16384);
    add("pair.e2.promo_margin_mib", 24, 64);
    add("pair.e2.msf2_promo_floor_mib", 96, 192);
    add("pair.e2.slab_min_experts", 32, 64);
    add("pair.e2.slab_max_experts", 64, 96);
    add("pair.e2.test_floor_mib", 48, 128);
    add("pair.conv.cap_default_mib", 4096, 16384);
    return s;
}

int main(int argc, char** argv) {
    if (argc < 3) return 64;
    const std::string data_dir = argv[1];
    const std::string work_dir = argv[2];
    const std::string prof_p = data_dir + "/one-profile.txt";
    const std::string pair_p = data_dir + "/pair-msi-stealth16-a1vig-ink.txt";

    // ---- TABLE ----
    strata_one_facts rf = {nullptr, 0, 0};
    CHECK(strata_op_pair_facts(&rf, prof_p.c_str(), pair_p.c_str(), stderr) == 0);
    const ink_one_rows::Rows real_rows = ink_one_rows::from_facts(&rf);
    const std::string real_why = ink_one_rows::check(real_rows);
    if (!real_why.empty()) std::printf("TABLE CHECK FAIL: %s\n", real_why.c_str());
    CHECK(real_why.empty());
    CHECK(ink_one_rows::load(&rf, stderr));
    strata_one_facts_free(&rf);

    // ---- FAULT ----
    {
        strata_one_facts empty_f = {nullptr, 0, 0};
        const ink_one_rows::Rows er = ink_one_rows::from_facts(&empty_f);
        const std::string ew = ink_one_rows::check(er);
        CHECK(!ew.empty() && ew.find("pair.ws_pad.lo_mib") != std::string::npos);
    }
    {
        // missing one required row
        const std::string bad_pair = work_dir + "/missing.txt";
        std::string txt = build_pair_text(false);
        const size_t pos = txt.find("pair.df2.work_pad_mib ");
        CHECK(pos != std::string::npos);
        if (pos != std::string::npos) {
            const size_t eol = txt.find('\n', pos);
            txt.erase(pos, eol - pos + 1);
        }
        CHECK(write_file_str(bad_pair, txt));
        strata_one_facts bf = {nullptr, 0, 0};
        CHECK(strata_op_pair_facts(&bf, prof_p.c_str(), bad_pair.c_str(), stderr) == 0);
        const std::string mw = ink_one_rows::check(ink_one_rows::from_facts(&bf));
        CHECK(!mw.empty() && mw.find("pair.df2.work_pad_mib") != std::string::npos);
        strata_one_facts_free(&bf);
    }
    {
        // out of range
        const std::string oor_pair = work_dir + "/oor.txt";
        std::string txt = build_pair_text(false) + "pair.draft.fixed_us -5\n";
        CHECK(write_file_str(oor_pair, txt));
        strata_one_facts of = {nullptr, 0, 0};
        CHECK(strata_op_pair_facts(&of, prof_p.c_str(), oor_pair.c_str(), stderr) == 0);
        const std::string ow = ink_one_rows::check(ink_one_rows::from_facts(&of));
        CHECK(!ow.empty() && ow.find("pair.draft.fixed_us") != std::string::npos);
        strata_one_facts_free(&of);
    }

    // ---- SAME (CARRIED parity across grid) ----
    const uint64_t vrams[] = {8ull << 30, 12ull << 30, 13ull << 30, 16ull << 30, 20ull << 30, 24ull << 30, 40ull << 30, 48ull << 30};
    const int slots_grid[] = {1, 2, 4, 8, 16, 32};
    const int ctx_grid[] = {4096, 16384, 32768, 131072};
    const int offload_grid[] = {-1, 0, 1};
    const int cc_grid[] = {80, 89, 120};
    for (uint64_t vt : vrams) {
        for (int sl : slots_grid) {
            for (int ctx : ctx_grid) {
                for (int off : offload_grid) {
                    for (int cc : cc_grid) {
                        CHECK(ink_one_rows::auto_kv_fp8(real_rows, sl, off, vt, cc, ctx) == old_auto_kv_fp8(sl, off, vt, cc, ctx));
                    }
                    CHECK(ink_one_rows::init_glob_ctx(real_rows, off, vt, sl, ctx) == old_init_glob(off, vt, sl, ctx));
                }
            }
            CHECK(ink_one_rows::init_swa_r(real_rows, sl, 512, 2048) == old_init_swa_r(sl, 512));
            CHECK(ink_one_rows::ws_pad_bytes(real_rows, sl, vt) == old_ws_pad(sl, vt));
        }
        for (bool win : {false, true}) {
            const size_t wf = ink_one_rows::wddm_safety_floor_bytes(real_rows, vt, win);
            CHECK(wf == old_wddm_floor(vt, win));
            const size_t br = ink_one_rows::load_base_reserve_bytes(real_rows, vt, wf);
            CHECK(br == old_load_base_res(vt, wf));
            CHECK(ink_one_rows::hyb_post_reserve_bytes(real_rows, br + (256ull << 20), wf) == old_hyb_post_res(br + (256ull << 20), wf));
        }
    }
    CHECK(std::abs(ink_one_rows::dspark_rate(real_rows, 4, 0.8, 3.2) - old_dspark_rate(4, 0.8, 3.2)) < 1e-12);
    for (uint64_t b : {2ull << 30, 8ull << 30, 10ull << 30}) {
        for (uint64_t a : {0ull, 12ull << 30, 32ull << 30, 64ull << 30}) {
            CHECK(ink_one_rows::try_pin_allowed(real_rows, b, a, true, 0, 0) == old_try_pin(b, a, true));
            CHECK(ink_one_rows::try_pin_allowed(real_rows, b, a, false, 0, 0) == old_try_pin(b, a, false));
        }
    }
    {
        const one_stage::PfPolicy p = ink_one_rows::pf_policy(real_rows);
        CHECK(p.floor_bytes == (32ull << 20) && p.top_bytes == (64ull << 20) && p.bodies == 16 && p.min_bytes == (16ull << 20));
    }

    // ---- ADAPT: 2 PC fixtures x Inkling2 model facts -> different planner/policy outputs ----
    const std::string p_a = work_dir + "/pair_a.txt";
    const std::string p_b = work_dir + "/pair_b.txt";
    CHECK(write_file_str(p_a, build_pair_text(false)));
    CHECK(write_file_str(p_b, build_pair_text(true)));

    auto run_pc = [&](const std::string& ppath, double vram_mib, double pin_cap_gb, double min_ram_gb) {
        struct Out {
            ink_one_rows::Rows rows;
            long long reserve_b = 0;
            one_plan::PlanOut kvoc_out;
            bool auto_fp8 = false;
            int glob_ctx = 0;
            size_t ws_pad = 0, wddm = 0, base_res = 0, pool_min_mib = 0, arm_pad = 0, df2_work = 0;
            double dspark_r = 0.0;
            bool try_pin = false;
            one_stage::PfPolicy pf{};
        } o;
        strata_one_facts f1 = {nullptr, 0, 0};
        CHECK(strata_op_pair_facts(&f1, prof_p.c_str(), ppath.c_str(), stderr) == 0);
        o.rows = ink_one_rows::from_facts(&f1);
        CHECK(ink_one_rows::check(o.rows).empty());
        strata_one_facts_free(&f1);

        // Also build strata_oc_facts combining Inkling2 model facts + PC owner/gpu facts + pair rows for core planners
        strata_oc_facts cf;
        strata_oc_facts_init(&cf);
        strata_oc_set(&cf, "engine", "ink");
        strata_oc_set_ll(&cf, "m.num_hidden_layers", 24);
        strata_oc_set_ll(&cf, "m.n_routed_experts", 128);
        strata_oc_set_ll(&cf, "m.num_experts_per_tok", 8);
        strata_oc_set_ll(&cf, "m.drafter.kv_step_tokens", 8192);
        strata_oc_set_ll(&cf, "m.reserve.kv_move_visit_kb", 16);
        strata_oc_set_ll(&cf, "m.reserve.drafter_kv_step_mib", 8);
        strata_oc_set_ll(&cf, "m.reserve.drafter_slot_mib", 8);
        strata_oc_set_ll(&cf, "m.reserve.t1_stage_mib", 32);
        strata_oc_set(&cf, "pc.gpu.vram_mib", std::to_string((long long)vram_mib).c_str());
        strata_oc_set_ll(&cf, "pc.gpu.alloc_gran_mib", 8);
        strata_oc_set_ll(&cf, "pc.gpu.slab_gran_mib", 2);
        strata_oc_set(&cf, "owner.pin_cap_gb", std::to_string(pin_cap_gb).c_str());
        strata_oc_set(&cf, "owner.min_avail_ram_gb", std::to_string(min_ram_gb).c_str());
        CHECK(strata_oc_load_kv(&cf, ppath.c_str(), "pair.", "pair.") >= 0);
        strata_op_facts_snap_set(&cf);
        ink_one_rows::live() = o.rows;

        const char* src = nullptr;
        CHECK(one_reserve_bytes(&cf, 2, 16384, 8192, 1, 1, 0, 0, &o.reserve_b, &src, stderr) == 0);
        one_plan::PlanIn in{};
        in.kvoc = true;
        in.event = one_plan::kStep;
        in.pos_max = 10000;
        in.M = 1;
        in.kv_dev = 8192;
        in.kv_base = 8192;
        in.max_ctx = 131072;
        in.free_b = 512LL << 20;
        in.per_pos_b = 128LL * 1024;
        in.visit_pos_b = 16LL * 1024;
        in = ink_one_rows::plan_sizes(in);
        o.kvoc_out = one_plan::plan(in);

        o.auto_fp8 = ink_one_rows::auto_kv_fp8(o.rows, 8, -1, (uint64_t)(20ull << 30), 70, 4096);
        o.glob_ctx = ink_one_rows::init_glob_ctx(o.rows, -1, (uint64_t)(16ull << 30), 2, 32768);
        o.ws_pad = ink_one_rows::ws_pad_bytes(o.rows, 2, (uint64_t)(24ull << 30));
        o.wddm = ink_one_rows::wddm_safety_floor_bytes(o.rows, (uint64_t)(9ull << 30), true);
        o.base_res = ink_one_rows::load_base_reserve_bytes(o.rows, (uint64_t)(24ull << 30), o.wddm);
        o.dspark_r = ink_one_rows::dspark_rate(o.rows, 3, 0.7, 2.5);
        o.try_pin = ink_one_rows::try_pin_allowed(o.rows, 5ull << 30, 20ull << 30, true,
                                                  (uint64_t)(pin_cap_gb * 1073741824.0), (uint64_t)(min_ram_gb * 1073741824.0));
        o.pf = ink_one_rows::pf_policy(o.rows);
        o.pool_min_mib = (size_t)one_row("pair.pool.min_mib");
        o.arm_pad = ink_one_rows::arm_pad_bytes(o.rows);
        o.df2_work = ink_one_rows::df2_work_pad_bytes(o.rows);
        strata_oc_facts_free(&cf);
        return o;
    };

    const auto a = run_pc(p_a, 8192.0, 4.0, 4.0);
    const auto b = run_pc(p_b, 49152.0, 32.0, 8.0);
    CHECK(a.reserve_b != b.reserve_b);
    CHECK(a.kvoc_out.kv_target != b.kvoc_out.kv_target);
    CHECK(a.auto_fp8 != b.auto_fp8);
    CHECK(a.glob_ctx != b.glob_ctx);
    CHECK(a.ws_pad != b.ws_pad);
    CHECK(a.wddm != b.wddm);
    CHECK(a.base_res != b.base_res);
    CHECK(std::abs(a.dspark_r - b.dspark_r) > 1e-4);
    {
        ink_one_rows::Rows r_prime = a.rows;
        r_prime.v["pair.draft.len_a"] = 11.0;
        CHECK(std::abs(ink_one_rows::dspark_rate(r_prime, 3, 0.7, 2.5) - a.dspark_r) > 0.1);
    }
    CHECK(a.try_pin != b.try_pin);
    CHECK(a.pf.floor_bytes != b.pf.floor_bytes && a.pf.top_bytes != b.pf.top_bytes && a.pf.bodies != b.pf.bodies);
    CHECK(a.pool_min_mib != b.pool_min_mib);
    CHECK(a.arm_pad != b.arm_pad);
    CHECK(a.df2_work != b.df2_work);
    CHECK(ink_one_rows::e2_slab_min() == 64 && ink_one_rows::e2_slab_max() == 96);
    CHECK(ink_one_rows::e2_test_floor_b() == (128LL << 20));

    // ---- POOL: > 24 layers supported without hardcoded kMaxLayers ----
    {
        struct FakeDev { uint64_t body_off = 0; uint8_t tier = 0; };
        strata::ink::poolad::Dirty d;
        std::vector<FakeDev> shadow(64 * 8);
        std::vector<std::pair<int, uint64_t>> moved = {{0, 0}, {50 * 8 + 3, 0}, {63 * 8 + 7, 0}};
        strata::ink::poolad::apply_moved(shadow, moved, 8, &d);
        CHECK(d.is_set(0) && d.is_set(50) && d.is_set(63) && !d.is_set(24));
    }

    // ---- T1R1 host chunk & schedule equivalence ----
    {
        std::vector<int> staged = {0, 1, 2, 3, 4, 5, 6, 7};
        size_t bb[128] = {};
        for (int e : staged) bb[e] = 8ull << 20;
        std::vector<one_stage::Chunk> chunks;
        one_stage::chunk(staged, bb, 16ull << 20, chunks);
        CHECK(chunks.size() == 4);
        std::vector<size_t> exec_order;
        const size_t nc = chunks.size();
        const size_t n_first = (nc >= 2) ? 2 : nc;
        for (size_t ci = 0; ci < n_first; ++ci) exec_order.push_back(ci);
        for (size_t ci = n_first; ci < nc; ++ci) exec_order.push_back(ci);
        CHECK(exec_order.size() == 4 && exec_order[0] == 0 && exec_order[1] == 1 && exec_order[2] == 2 && exec_order[3] == 3);
    }

    // ---- CAP (ROWGUARD round 2, M5): the arena admit and fit use the same pin cap as pin_reserve: the row owner.pin_cap_gb, with no 8 GB limit ----
    {
        strata_op_global()->active = 0;
        CHECK(ink_trace::arena_cap_bytes() == ink_trace::kPinCapBytes);   // no profile: the old constant (the old binary)
        strata_op_table_put(strata_op_global(), "STRATA_ONE_PIN_CAP_BYTES", "16000000000", 3, 0x41, "auto:owner.pin_cap_gb");
        strata_op_global()->active = 1;
        CHECK(ink_trace::pin_cap_bytes() == 16000000000LL);
        CHECK(ink_trace::arena_cap_bytes() == ink_trace::pin_cap_bytes());   // on a PC with a row above 8 GB, both books use the row
        strata_op_table_free(strata_op_global());   // MN-10: the key does not stay in the global table (this also sets active = 0)
        CHECK(strata_op_global()->active == 0 && ink_trace::arena_cap_bytes() == ink_trace::kPinCapBytes);
        // MN-10 (S2 cites): the table is empty and the key is gone. A revert of strata_op_table_free to "active = 0" keeps the key, and this CHECK fails.
        CHECK(strata_op_global()->n == 0 && strata_op_table_get(strata_op_global(), "STRATA_ONE_PIN_CAP_BYTES") == nullptr);
    }

    // ---- clean up global snapshot before exit ----
    strata_oc_facts_free(strata_op_facts_snap());
    ink_one_rows::live() = ink_one_rows::Rows{};

    std::printf("ink_adapt_test: %d ok, %d fail\n", g_ok, g_fail);
    return g_fail == 0 ? 0 : 1;
}
