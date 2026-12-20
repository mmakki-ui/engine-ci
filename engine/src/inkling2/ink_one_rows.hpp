// ink_one_rows.hpp - U-ADAPT-INK (15 Dec 2026, ADAPT-AUDIT-r0.md:253): Inkling2 policy constants as pair data rows. ASD-STE100.
// Follows dsv41/ds4_one_rows.hpp directly (Mo rule 14 & 17). Host code only (no CUDA types).
// Every carried default keeps today's value tagged CARRIED in pair-msi-stealth16-a1vig-ink.txt; calibration replaces them.
// Missing or out-of-range required row in ink_one_hub::apply() -> one [one-fault] line on stderr and exit 2.
// When standalone microtests have no loaded hub table, row() reads strata_one_params_facts() via one_row() and returns 0 when unset.
#pragma once

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "../one/core/one_core.hpp"
#include "../one/core/one_admit.hpp"
#include "../one/core/one_env.hpp"
#include "../one/core/one_facts.hpp"
#include "../one/core/one_params.hpp"
#include "../one/core/one_place.hpp"
#include "../one/core/one_stage_ring.hpp"
#include "../one/opt/one_stream.hpp"

namespace ink_one_rows {

struct Def {
    const char* key;
    double lo, hi;
    bool need;
};

inline const std::vector<Def>& defs() {
    static const std::vector<Def> d = {
        // Group 1: KV auto FP8, init KV window, ws_pad, WDDM safety floor, load & hybrid reserves
        {"pair.kv.fp8_auto_slots", 1, 1024, true},
        {"pair.kv.fp8_auto_small_vram_gib", 1, 4096, true},
        {"pair.kv.fp8_auto_mid_vram_gib", 1, 4096, true},
        {"pair.kv.fp8_auto_mid_sm_cc", 0, 1000, true},
        {"pair.kv.fp8_auto_mid_ctx", 256, 1048576, true},
        {"pair.kv.init_swa_pad", 0, 4096, true},
        {"pair.kv.init_chunk_min", 1, 8192, true},
        {"pair.kv.init_glob_min", 16, 65536, true},
        {"pair.kv.init_glob_small_ctx", 256, 1048576, true},
        {"pair.kv.init_glob_solo_ctx", 256, 1048576, true},
        {"pair.kv.init_glob_multi_ctx", 256, 1048576, true},
        {"pair.ws_pad.slots_hi", 1, 1024, true},
        {"pair.ws_pad.multi_mib", 0, 65536, true},
        {"pair.ws_pad.hi_vram_gib", 1, 4096, true},
        {"pair.ws_pad.hi_mib", 0, 65536, true},
        {"pair.ws_pad.lo_vram_gib", 1, 4096, true},
        {"pair.ws_pad.lo_mib", 0, 65536, true},
        {"pair.ws_pad.mid_mib", 0, 65536, true},
        {"pair.wddm.win_lo_gib", 1, 4096, true},
        {"pair.wddm.win_lo_mib", 0, 65536, true},
        {"pair.wddm.win_mid_gib", 1, 4096, true},
        {"pair.wddm.win_mid_mib", 0, 65536, true},
        {"pair.wddm.win_hi_mib", 0, 65536, true},
        {"pair.wddm.linux_lo_gib", 1, 4096, true},
        {"pair.wddm.linux_lo_mib", 0, 65536, true},
        {"pair.wddm.linux_hi_mib", 0, 65536, true},
        {"pair.reserve.load_hi_vram_gib", 1, 4096, true},
        {"pair.reserve.load_hi_mib", 0, 65536, true},
        {"pair.reserve.load_lo_vram_gib", 1, 4096, true},
        {"pair.reserve.load_lo_mib", 0, 65536, true},
        {"pair.reserve.load_mid_mib", 0, 65536, true},
        {"pair.reserve.load_wddm_base_mib", 0, 65536, true},
        {"pair.reserve.hyb_post_mib", 0, 65536, true},
        {"pair.reserve.hyb_slack_mib", 0, 65536, true},
        {"pair.reserve.ep2_peer_mib", 0, 65536, true},
        {"pair.reserve.ep2_hyb_post_mib", 0, 65536, true},
        {"pair.reserve.ls_stage0_mib", 0, 65536, true},
        {"pair.reserve.ls_peer_stage_mib", 0, 65536, true},
        {"pair.reserve.ls_peer_floor_mib", 0, 65536, true},
        {"pair.reserve.ls_peer_extra_mib", 0, 65536, true},
        {"pair.reserve.ls_layer_pad_mib", 0, 65536, true},
        {"pair.reserve.kv_dspark_mib", 0, 65536, true},
        {"pair.reserve.kv_msf2_e2zero_mib", 0, 65536, true},
        {"pair.reserve.vmm_evict_slack_mib", 0, 65536, true},
        {"pair.reserve.pfdet_df2_slack_mib", 0, 65536, true},
        {"pair.reserve.single_mib", 1, 1048576, true},
        {"pair.arena.os_reserve_min_mib", 0, 4194304, true},
        {"pair.arena.os_reserve_max_mib", 0, 4194304, true},
        {"pair.arena.os_reserve_frac", 0, 1, true},
        // Group 2: DSpark cost rule
        {"pair.draft.len_a", 0, 1000, true},
        {"pair.draft.len_r", 0, 1, true},
        // Group 3: trace / planner / lever thresholds & timings
        {"pair.draft.mcap", 2, 16, true},
        {"pair.draft.fixed_us", 0, 1000000, true},
        {"pair.verify.fixed_us", 0, 1000000, true},
        {"pair.verify.node_us", 1, 1000000, true},
        {"pair.keep.pfx_rungs", 1, 64, true},
        {"pair.kv_fmt_min_ctx", 0, 1048576, true},
        {"pair.pf_macro.w", 1024, 8192, true},
        {"pair.pf_macro.reserve_mib", 0, 2048, true},
        {"pair.t1r1.min_m", 128, 4096, true},
        {"pair.msf2.chunk", 64, 512, true},
        {"pair.msf2.max_m", 4, 16, true},
        {"pair.adl3.emit_lo", 1, 8, true},
        {"pair.adl3.emit_hi", 1, 8, true},
        {"pair.adl3.conf_lo", 1, 8, true},
        {"pair.adl3.min_steps", 1, 10000, true},
        // Group 4: pool adapter
        {"pair.pool.min_mib", 0, 4194304, true},
        {"pair.pool.arm_pad_mib", 0, 65536, true},
        // Group 5: host pin guard
        {"pair.pin.win_cap_gib", 0, 4096, true},
        {"pair.pin.win_avail_frac", 0, 1, true},
        {"pair.pin.linux_avail_frac", 0, 1, true},
        // Group 6: U9 prefill stage policy
        {"pair.stage.pf_min_mib", 1, 4096, true},
        {"pair.stage.pf_max_mib", 1, 4096, true},
        {"pair.stage.pf_bodies", 1, 1024, true},
        {"pair.stage.pf_retry_mib", 1, 4096, true},
        // Group 7: DF2, D2PF, E2, conv cache
        {"pair.df2.work_pad_mib", 0, 65536, true},
        {"pair.df2.init_headroom_mib", 0, 65536, true},
        {"pair.df2.shortlist_extra_tok", 0, 1048576, true},
        {"pair.d2pf.pool_mib", 16, 512, true},
        {"pair.d2pf.max_step", 1, 32, true},
        {"pair.e2.floor_mib", 64, 4096, true},
        {"pair.e2.floor_max_mib", 64, 1048576, true},
        {"pair.e2.read_quantum_default", 256, 1048576, true},
        {"pair.e2.promo_margin_mib", 1, 1048576, true},
        {"pair.e2.msf2_promo_floor_mib", 1, 1048576, true},
        {"pair.e2.slab_min_experts", 1, 4096, true},
        {"pair.e2.slab_max_experts", 1, 4096, true},
        {"pair.e2.test_floor_mib", 1, 1048576, true},
        {"pair.kv.align_tokens", 1, 1048576, true},
        {"pair.kv.reserve_tokens", 0, 1048576, true},
        {"pair.kv.grow_quantum_tokens", 0, 1048576, true},
        {"pair.kv.read_m_max", 1, 4096, true},
        {"pair.conv.cap_default_mib", 1, 4194304, true},
    };
    return d;
}

struct Rows {
    std::map<std::string, double> v;
    bool has(const char* k) const { return v.count(k) != 0; }
    double get(const char* k) const { const auto it = v.find(k); return it == v.end() ? 0.0 : it->second; }
    long long geti(const char* k) const { return (long long)get(k); }
};

inline Rows from_facts(const strata_one_facts* f) {
    Rows r;
    if (f == nullptr) return r;
    for (const Def& d : defs()) {
        double x = 0.0;
        if (strata_one_fact_dbl(f, d.key, &x)) r.v[d.key] = x;
    }
    return r;
}

inline std::string check(const Rows& r) {
    std::string miss, bad;
    for (const Def& d : defs()) {
        if (!r.has(d.key)) { if (d.need) miss += std::string(miss.empty() ? "" : ", ") + d.key; continue; }
        const double x = r.get(d.key);
        if (!(x >= d.lo && x <= d.hi)) bad += std::string(bad.empty() ? "" : ", ") + d.key + "=" + std::to_string(x);
    }
    std::string why;
    if (!miss.empty()) why += "rows missing from the pair file: " + miss;
    if (!bad.empty()) why += std::string(why.empty() ? "" : "; ") + "rows out of range: " + bad;
    return why;
}

inline Rows& live() { static Rows r; return r; }

inline bool load(const strata_one_facts* f, FILE* log) {
    Rows r = from_facts(f);
    const std::string why = check(r);
    if (!why.empty()) {
        if (log != nullptr) std::fprintf(log, "[one-fault] ink: the policy values are data rows of the pair file (STRATA_ONE_PAIR): %s: stop (exit 2)\n", why.c_str());
        return false;
    }
    live() = r;
    return true;
}

// Read live row if loaded via hub; else read from one_params global snapshot; else 0.0 (no hardcoded default in code).
inline double row(const char* key) {
    const Rows& l = live();
    if (l.has(key)) return l.get(key);
    return one_row(key);
}
inline long long rowi(const char* key) { return static_cast<long long>(row(key)); }
inline size_t mib_bytes(const char* key) {
    const double m = row(key);
    return m > 0.0 ? static_cast<size_t>(m) << 20 : 0u;
}
inline size_t row_mib_bytes(const Rows& r, const char* key) {
    const double m = r.get(key);
    return m > 0.0 ? static_cast<size_t>(m) << 20 : 0u;
}

// ---- Group 1: KV auto, KV init, ws_pad, WDDM floor, load & hybrid reserves ----
inline bool auto_kv_fp8(const Rows& r, int max_slots, int kv_offload_mode, uint64_t total_vram_bytes, int sm_cc, int max_ctx) {
    const int slots_thr = (int)r.get("pair.kv.fp8_auto_slots");
    if (slots_thr > 0 && max_slots >= slots_thr) return true;
    if (kv_offload_mode < 0) {
        const uint64_t sm_b = static_cast<uint64_t>(r.get("pair.kv.fp8_auto_small_vram_gib")) << 30;
        const uint64_t mid_b = static_cast<uint64_t>(r.get("pair.kv.fp8_auto_mid_vram_gib")) << 30;
        const int mid_cc = (int)r.get("pair.kv.fp8_auto_mid_sm_cc");
        const int mid_ctx = (int)r.get("pair.kv.fp8_auto_mid_ctx");
        if (sm_b > 0 && total_vram_bytes <= sm_b) return true;
        if (mid_b > 0 && sm_cc >= mid_cc && max_ctx > mid_ctx && total_vram_bytes < mid_b) return true;
    }
    return false;
}
inline bool auto_kv_fp8(int max_slots, int kv_offload_mode, uint64_t total_vram_bytes, int sm_cc, int max_ctx) {
    return auto_kv_fp8(live(), max_slots, kv_offload_mode, total_vram_bytes, sm_cc, max_ctx);
}

inline size_t init_swa_r(const Rows& r, int max_slots, int eff_chunk, int swa_win) {
    const int slots_thr = (int)r.get("pair.kv.fp8_auto_slots");
    if (slots_thr > 0 && max_slots >= slots_thr) return static_cast<size_t>(swa_win + (int)r.get("pair.kv.init_swa_pad"));
    const int cmin = (int)r.get("pair.kv.init_chunk_min");
    return static_cast<size_t>(swa_win + std::max(eff_chunk, cmin));
}
inline size_t init_swa_r(int max_slots, int eff_chunk, int swa_win) {
    return init_swa_r(live(), max_slots, eff_chunk, swa_win);
}

inline int init_glob_ctx(const Rows& r, int kv_offload_mode, uint64_t total_vram_bytes, int max_slots, int max_ctx) {
    if (kv_offload_mode == 1) return 0;
    const int gmin = (int)r.get("pair.kv.init_glob_min");
    const uint64_t sm_b = static_cast<uint64_t>(r.get("pair.kv.fp8_auto_small_vram_gib")) << 30;
    const int clamped = std::max(gmin, max_ctx);
    if (kv_offload_mode == 0 && sm_b > 0 && total_vram_bytes <= sm_b) {
        return std::min(clamped, (int)r.get("pair.kv.init_glob_small_ctx"));
    }
    const int cap = (max_slots == 1) ? (int)r.get("pair.kv.init_glob_solo_ctx") : (int)r.get("pair.kv.init_glob_multi_ctx");
    return std::max(gmin, std::min(clamped, cap));
}
inline int init_glob_ctx(int kv_offload_mode, uint64_t total_vram_bytes, int max_slots, int max_ctx) {
    return init_glob_ctx(live(), kv_offload_mode, total_vram_bytes, max_slots, max_ctx);
}

inline size_t ws_pad_bytes(const Rows& r, int max_slots, uint64_t total_vram_bytes) {
    if (max_slots >= (int)r.get("pair.ws_pad.slots_hi")) return row_mib_bytes(r, "pair.ws_pad.multi_mib");
    const uint64_t hi_b = static_cast<uint64_t>(r.get("pair.ws_pad.hi_vram_gib")) << 30;
    const uint64_t lo_b = static_cast<uint64_t>(r.get("pair.ws_pad.lo_vram_gib")) << 30;
    if (hi_b > 0 && total_vram_bytes >= hi_b) return row_mib_bytes(r, "pair.ws_pad.hi_mib");
    if (lo_b > 0 && total_vram_bytes <= lo_b) return row_mib_bytes(r, "pair.ws_pad.lo_mib");
    return row_mib_bytes(r, "pair.ws_pad.mid_mib");
}
inline size_t ws_pad_bytes(int max_slots, uint64_t total_vram_bytes) { return ws_pad_bytes(live(), max_slots, total_vram_bytes); }

inline size_t wddm_safety_floor_bytes(const Rows& r, size_t vtot, bool is_win) {
    if (is_win) {
        const size_t lo_b = static_cast<size_t>(r.get("pair.wddm.win_lo_gib")) << 30;
        const size_t mid_b = static_cast<size_t>(r.get("pair.wddm.win_mid_gib")) << 30;
        if (vtot <= lo_b) return row_mib_bytes(r, "pair.wddm.win_lo_mib");
        if (vtot <= mid_b) return row_mib_bytes(r, "pair.wddm.win_mid_mib");
        return row_mib_bytes(r, "pair.wddm.win_hi_mib");
    }
    const size_t llo_b = static_cast<size_t>(r.get("pair.wddm.linux_lo_gib")) << 30;
    return (vtot <= llo_b) ? row_mib_bytes(r, "pair.wddm.linux_lo_mib") : row_mib_bytes(r, "pair.wddm.linux_hi_mib");
}
inline size_t wddm_safety_floor_bytes(size_t vtot, bool is_win) { return wddm_safety_floor_bytes(live(), vtot, is_win); }

inline size_t load_base_reserve_bytes(const Rows& r, size_t vtot, size_t wddm_floor) {
    const size_t hi_b = static_cast<size_t>(r.get("pair.reserve.load_hi_vram_gib")) << 30;
    const size_t lo_b = static_cast<size_t>(r.get("pair.reserve.load_lo_vram_gib")) << 30;
    const size_t wbase = row_mib_bytes(r, "pair.reserve.load_wddm_base_mib");
    const size_t base = (hi_b > 0 && vtot >= hi_b) ? row_mib_bytes(r, "pair.reserve.load_hi_mib")
                      : ((lo_b > 0 && vtot <= lo_b) ? row_mib_bytes(r, "pair.reserve.load_lo_mib")
                                                    : row_mib_bytes(r, "pair.reserve.load_mid_mib"));
    return base + (wddm_floor > wbase ? (wddm_floor - wbase) : 0u);
}
inline size_t load_base_reserve_bytes(size_t vtot, size_t wddm_floor) { return load_base_reserve_bytes(live(), vtot, wddm_floor); }

inline size_t hyb_post_reserve_bytes(const Rows& r, size_t reserve, size_t wddm_floor) {
    return std::max(reserve, row_mib_bytes(r, "pair.reserve.hyb_post_mib") + wddm_floor / 2);
}
inline size_t hyb_post_reserve_bytes(size_t reserve, size_t wddm_floor) { return hyb_post_reserve_bytes(live(), reserve, wddm_floor); }

inline uint64_t host_os_reserve_bytes(const Rows& r, uint64_t avail) {
    const uint64_t rmin = static_cast<uint64_t>(r.get("pair.arena.os_reserve_min_mib")) << 20;
    const uint64_t rmax = static_cast<uint64_t>(r.get("pair.arena.os_reserve_max_mib")) << 20;
    const double frac = r.get("pair.arena.os_reserve_frac");
    const uint64_t scaled = static_cast<uint64_t>(frac * static_cast<double>(avail));
    return std::max(rmin, rmax > 0 ? std::min(scaled, rmax) : scaled);
}
inline uint64_t host_os_reserve_bytes(uint64_t avail) {
    if (live().has("pair.arena.os_reserve_min_mib")) return host_os_reserve_bytes(live(), avail);
    const uint64_t rmin = static_cast<uint64_t>(one_row("pair.arena.os_reserve_min_mib")) << 20;
    const uint64_t rmax = static_cast<uint64_t>(one_row("pair.arena.os_reserve_max_mib")) << 20;
    const double frac = one_row("pair.arena.os_reserve_frac");
    const uint64_t scaled = static_cast<uint64_t>(frac * static_cast<double>(avail));
    return std::max(rmin, rmax > 0 ? std::min(scaled, rmax) : scaled);
}

// ---- Group 2: DSpark rate ----
inline double dspark_rate(const Rows& r, int k, double, double e_tok) {
    const double len_r = r.get("pair.draft.len_r");
    const double len_a = r.get("pair.draft.len_a");
    if (len_r <= 0.0 || len_a <= 0.0) return e_tok;
    const double exp_frac = 1.0 - std::pow(len_r, static_cast<double>(k + 1));
    return e_tok / (1.0 + len_a * exp_frac);
}
inline double dspark_rate(int k, double cum_p, double e_tok) { return dspark_rate(live(), k, cum_p, e_tok); }

// ---- Group 4: pool pad ----
inline size_t arm_pad_bytes(const Rows& r) { return row_mib_bytes(r, "pair.pool.arm_pad_mib"); }
inline size_t arm_pad_bytes() {
    if (live().has("pair.pool.arm_pad_mib")) return arm_pad_bytes(live());
    return static_cast<size_t>(one_row("pair.pool.arm_pad_mib")) << 20;
}

// ---- Group 5: host pin guard ----
inline bool try_pin_allowed(const Rows& r, uint64_t bytes, uint64_t avail, bool is_win, uint64_t owner_pin_cap_b, uint64_t owner_min_ram_b) {
    if (owner_pin_cap_b > 0 && bytes > owner_pin_cap_b) return false;
    if (owner_min_ram_b > 0 && avail > 0 && (bytes > avail || avail - bytes < owner_min_ram_b)) return false;
    if (is_win) {
        const uint64_t win_cap = static_cast<uint64_t>(r.get("pair.pin.win_cap_gib")) << 30;
        const double frac = r.get("pair.pin.win_avail_frac");
        return (win_cap == 0 || bytes <= win_cap) && (avail == 0 || static_cast<double>(bytes) < frac * static_cast<double>(avail));
    }
    const double frac = r.get("pair.pin.linux_avail_frac");
    return (avail == 0 || static_cast<double>(bytes) < frac * static_cast<double>(avail));
}
inline bool try_pin_allowed(uint64_t bytes, uint64_t avail, bool is_win) {
    const double pcap_gb = one_row("owner.pin_cap_gb");
    const double mram_gb = one_row("owner.min_avail_ram_gb");
    const uint64_t owner_pin_cap_b = pcap_gb > 0.0 ? static_cast<uint64_t>(pcap_gb * 1073741824.0) : 0u;
    const uint64_t owner_min_ram_b = mram_gb > 0.0 ? static_cast<uint64_t>(mram_gb * 1073741824.0) : 0u;
    return try_pin_allowed(live(), bytes, avail, is_win, owner_pin_cap_b, owner_min_ram_b);
}

// ---- Group 6: U9 prefill stage policy ----
inline one_stage::PfPolicy pf_policy(const Rows& r) {
    return one_stage::PfPolicy{
        row_mib_bytes(r, "pair.stage.pf_min_mib"),
        row_mib_bytes(r, "pair.stage.pf_max_mib"),
        static_cast<size_t>(std::max(1.0, r.get("pair.stage.pf_bodies"))),
        row_mib_bytes(r, "pair.stage.pf_retry_mib"),
    };
}
inline one_stage::PfPolicy pf_policy() { return pf_policy(live()); }

// ---- Group 7: DF2 pad helpers ----
inline size_t df2_work_pad_bytes(const Rows& r) { return row_mib_bytes(r, "pair.df2.work_pad_mib"); }
inline size_t df2_work_pad_bytes() { return mib_bytes("pair.df2.work_pad_mib"); }
inline size_t df2_init_headroom_bytes(const Rows& r) { return row_mib_bytes(r, "pair.df2.init_headroom_mib"); }
inline size_t df2_init_headroom_bytes() { return mib_bytes("pair.df2.init_headroom_mib"); }

// ---- Group 8: E2 placement, reserve-floor, profile & route helpers (migrated cleanly from ink_e2.h) ----
inline const char* str_env(const char* key) {
    const char* v = strata_one_params_active() ? strata_one_params_get(key) : strata_one_env(key);
    return (v != nullptr && *v != '\0') ? v : nullptr;
}
inline int parse_env_int(const char* key, int lo, int hi, int dflt) {
    const char* v = strata_one_params_active() ? strata_one_params_get(key) : std::getenv(key);
    if (v == nullptr || *v == '\0') return dflt;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || n < lo || n > hi) {
        std::fprintf(stderr, "[ink-trace] %s=%s is not a whole number %d..%d: ignored\n", key, v, lo, hi);
        return dflt;
    }
    return static_cast<int>(n);
}
inline bool limits_on() { static const bool v = [] { const char* e = strata_one_env("INK_LIMITS"); return e != nullptr && *e != '\0'; }(); return v; }
inline long long floor_bytes() {
    static const char* env_s = strata_one_env("INK_E2_FLOOR_MIB");
    if (env_s != nullptr && *env_s != '\0') {
        const int max_lim = static_cast<int>(rowi("pair.e2.floor_max_mib"));
        static const long long v = static_cast<long long>(parse_env_int("INK_E2_FLOOR_MIB", 64, limits_on() ? (1 << 30) : (max_lim > 0 ? max_lim : (1 << 30)), 0)) << 20;
        if (v > 0) return v;
    }
    return rowi("pair.e2.floor_mib") << 20;
}
inline const char* profile_path() { static const char* p = str_env("INK_E2_PROFILE"); return p; }
inline bool load_profile(const char* path, int n_layers, int n_experts, std::vector<unsigned long long>& counts, std::string& why) {
    std::vector<unsigned long long> tmp((n_layers > 0 && n_experts > 0) ? static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts) : 1, 0ULL);
    char w[ONE_WHY_BYTES];
    if (one_profile_read_fmt(path, n_layers, n_experts, ONE_PROFILE_HDR, tmp.data(), w) != 0) {
        why = w;
        if (why.find("its size") == 0) counts.clear();
        return false;
    }
    if (n_layers <= 0 || n_experts <= 0) counts.clear(); else counts.swap(tmp);
    return true;
}
inline int plan_core(int (*reader)(const strata_oc_facts*, int*, FILE*), int parent) {
    int v = 0;
    const int rc = reader(strata_one_params_facts(), &v, stderr);
    if (rc < 0) { strata_one_fatal_exit(2); std::exit(2); }
    return rc == 0 ? v : parent;
}
inline int e2_read_m() { return plan_core(one_place_read_m, one_plan::kReadM); }
inline int e2_reserve_tokens() { return plan_core(one_place_reserve_tokens, static_cast<int>(rowi("pair.kv.reserve_tokens"))); }
inline int e2_align_tokens() { return plan_core(one_place_align_tokens, one_plan::kAlignTokens); }
inline int e2_grow_quantum() { return plan_core(one_place_grow_quantum, static_cast<int>(rowi("pair.kv.grow_quantum_tokens"))); }
inline int e2_drafter_step() { return plan_core(one_place_drafter_step, one_plan::kDspStep); }
inline int e2_slab_min() { return static_cast<int>(rowi("pair.e2.slab_min_experts")); }
inline int e2_slab_max() { return static_cast<int>(rowi("pair.e2.slab_max_experts")); }
inline int64_t e2_test_floor_b() { return rowi("pair.e2.test_floor_mib") << 20; }
struct PlanForm { int cap = 0; int readq = 0; };
inline PlanForm plan_form() {
    static const PlanForm f = [] {
        PlanForm r;
        const char* one = strata_one_env("STRATA_ONE_PLACE_PLAN");
        int rc = one_plan::form_parse(one, &r.cap, &r.readq);
        if (rc == -2) std::fprintf(stderr, "[one-place] FAULT STRATA_ONE_PLACE_PLAN=%s: the forms are cap:N, read, read:Q; the parent rule\n", one);
        if (rc == -1) {
            int c = 0, q = 0;
            const char* old = str_env("INK_E2PLAN");
            if (old != nullptr && (std::strncmp(old, "cap:", 4) != 0 || one_plan::form_parse(old, &c, &q) != 0)) {
                std::fprintf(stderr, "[one-place] FAULT INK_E2PLAN=%s is not cap:N (N 256..4194304): ignored\n", old);
                c = 0;
            }
            r.cap = c;
            r.readq = parse_env_int("INK_E2R", 0, 1, 0) == 1 ? static_cast<int>(rowi("pair.e2.read_quantum_default")) : 0;
        }
        if (r.cap > 0 || r.readq > 0) std::fprintf(stderr, "[one-place] STATE plan{cap=%d,read_quantum=%d}\n", r.cap, r.readq);
        return r;
    }();
    return f;
}
inline int min_frac() {
    static const int v = [] {
        const char* s = strata_one_env("STRATA_ONE_PLACE_MIN_FRAC");
        if (s == nullptr || *s == '\0') return parse_env_int("INK_E2_MIN_FRAC", 0, 100, 0);
        char* e = nullptr;
        const long n = std::strtol(s, &e, 10);
        if (e == s || *e != '\0' || n < 0 || n > 100) {
            std::fprintf(stderr, "[one-place] FAULT STRATA_ONE_PLACE_MIN_FRAC=%s is not 0..100: the parent\n", s);
            return 0;
        }
        return static_cast<int>(n);
    }();
    return v;
}
inline int64_t env_reserve_override(bool* out_is_data = nullptr) {
    if (out_is_data) *out_is_data = false;
    const char* s = str_env("STRATA_ONE_RESERVE_MIB");
    if (s == nullptr) s = str_env("INK_ONE_RESERVE_MIB");
    if (s != nullptr) {
        char* end = nullptr;
        const long n = std::strtol(s, &end, 10);
        if (end != s && *end == '\0' && n >= 1 && n <= (1L << 20)) {
            if (out_is_data) {
                const char* src = strata_one_params_active() ? strata_one_params_src("STRATA_ONE_RESERVE_MIB") : nullptr;
                *out_is_data = src != nullptr && std::strcmp(src, "auto:pair.reserve_mib") == 0;
            }
            return static_cast<int64_t>(n) << 20;
        }
    }
    return 0;
}
inline one_admit::WorkReserveRow live_reserve_row() {
    bool fb_data = false;
    const int64_t fb = env_reserve_override(&fb_data);
    one_admit::WorkReserveRow r = one_admit::work_reserve_row(strata_one_params_facts(), one_admit::work_live_state(), fb);
    if (!r.dyn) r.is_data = fb_data;
    return r;
}
inline long long plan_floor_bytes() {
    static const bool user = [] { const char* e = strata_one_env("INK_E2_FLOOR_MIB"); return e != nullptr && *e != '\0'; }();
    if (!user) { const one_admit::WorkReserveRow r = live_reserve_row(); if (r.dyn) return static_cast<long long>(r.row_b); }
    return floor_bytes();
}
inline int64_t e2_slab_gran_bytes() {
    long long b = 0;
    const int rc = one_place_slab_gran_bytes(strata_one_params_facts(), &b, stderr);
    if (rc < 0) { strata_one_fatal_exit(2); std::exit(2); }
    return rc == 0 ? static_cast<int64_t>(b) : one_plan::kAllocGran;
}
inline int64_t e2_promo_margin_b() {
    const one_admit::WorkReserveRow r = live_reserve_row();
    return one_admit::margin_rule(rowi("pair.e2.promo_margin_mib") << 20, r.row_b, r.is_data);
}
inline int64_t e2_msf2_promo_margin_b() {
    const one_admit::WorkReserveRow r = live_reserve_row();
    const int64_t f1 = rowi("pair.e2.promo_margin_mib") << 20;
    const int64_t f2 = rowi("pair.e2.msf2_promo_floor_mib") << 20;
    return one_admit::margin_rule(std::max<int64_t>(f1, f2), r.row_b, r.is_data);
}
inline one_plan::PlanIn plan_sizes(one_plan::PlanIn in) {
    in.floor_b = plan_floor_bytes();
    in.read_m = e2_read_m(); in.reserve_tokens = e2_reserve_tokens(); in.align_tokens = e2_align_tokens();
    in.grow_quantum = e2_grow_quantum(); in.dsp_step = e2_drafter_step();
    in.promo_margin_b = e2_promo_margin_b();
    in.kv_cap = plan_form().cap; in.read_quantum = plan_form().readq;
    return in;
}

inline double pair_stage(const char* s) { return s == nullptr ? 0.0 : strata::one::env::num("STRATA_ONE_PAIR_STAGE", s, 0.0, 1.0e18); }
inline void pair_lane_parse(const char* row, OnePairRates* r) { if (one_route_pairs_parse(row, r) != 0) strata::one::env::bad("STRATA_ONE_PAIR_LANE", row, "7 finite numbers (t_link>0,r_link>0,t_card>=0,o_cpu>=0,r_cpu>0,t_row>=0,disk>=0)"); }
inline void pair_stage_check() { (void)pair_stage(str_env("STRATA_ONE_PAIR_STAGE")); }
inline void pair_lane_check() { const char* row = str_env("STRATA_ONE_PAIR_LANE"); if (row != nullptr) { OnePairRates scratch{}; pair_lane_parse(row, &scratch); } pair_stage_check(); }
inline int route_mode() { static const int v = strata_stream_route_mode(one_route_mode_text(str_env("STRATA_ONE_ROUTE")), 0); return v; }
inline bool route_all_cpu() { return route_mode() == ONE_ROUTE_CPU; }
template <class BodyBytes>
inline double route_share(double parent_share, const std::vector<int>& host_list, const int* ecnt, BodyBytes body_bytes) {
    const int mode = route_mode();
    if (mode == ONE_ROUTE_CPU && !host_list.empty()) return 0.0;
    if (mode == ONE_ROUTE_OFF || host_list.size() < 2) return parent_share;
    const int n = static_cast<int>(host_list.size());
    std::vector<int> ord(host_list);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return ecnt[a] > ecnt[b] || (ecnt[a] == ecnt[b] && a < b); });
    std::vector<int> pk(static_cast<size_t>(n));
    std::vector<long long> by(static_cast<size_t>(n));
    long long wt = 0, wk = 0;
    for (int i = 0; i < n; ++i) { pk[static_cast<size_t>(i)] = ecnt[ord[static_cast<size_t>(i)]]; by[static_cast<size_t>(i)] = static_cast<long long>(body_bytes(ord[static_cast<size_t>(i)])); wt += pk[static_cast<size_t>(i)]; }
    OnePairRates r{};
    const OnePairRates* rp = nullptr;
    if (mode == ONE_ROUTE_AUTO) {
        const char* row = str_env("STRATA_ONE_PAIR_LANE");
        if (row == nullptr) { pair_stage_check(); one_route_nodata(mode); return parent_share; }
        pair_lane_parse(row, &r);
        r.o_stage = pair_stage(str_env("STRATA_ONE_PAIR_STAGE"));
        rp = &r;
    }
    int k = 0;
    if (one_route_link_k(mode, pk.data(), by.data(), n, rp, &k) != 0) { one_route_nodata(mode); return parent_share; }
    if (k >= n) return 1.0;
    if (k <= 0) return 0.0;
    for (int i = 0; i < k; ++i) wk += pk[i];
    return (static_cast<double>(wk) - 0.5) / static_cast<double>(wt);
}
template <class BodyBytes>
inline double route_parent_share(bool stream_ready, const std::vector<int>& host_list, const int* ecnt, BodyBytes body_bytes) {
    const double no_data = stream_ready ? 1.0 : 0.0;
    const char* row = str_env("STRATA_ONE_PAIR_LANE");
    if (host_list.empty()) return no_data;
    if (row == nullptr) { pair_stage_check(); return no_data; }
    OnePairRates r{};
    pair_lane_parse(row, &r);
    r.o_stage = pair_stage(str_env("STRATA_ONE_PAIR_STAGE"));
    const int n = static_cast<int>(host_list.size());
    std::vector<int> ord(host_list);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return ecnt[a] > ecnt[b] || (ecnt[a] == ecnt[b] && a < b); });
    std::vector<int> pk(static_cast<size_t>(n));
    std::vector<long long> by(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) { pk[static_cast<size_t>(i)] = ecnt[ord[static_cast<size_t>(i)]]; by[static_cast<size_t>(i)] = static_cast<long long>(body_bytes(ord[static_cast<size_t>(i)])); }
    double share = 0.0;
    if (one_route_parent_share(pk.data(), by.data(), n, &r, &share) != 0) return no_data;
    return share;
}
inline void route_note(size_t n_link, size_t n_cpu) {
    const int m = route_mode();
    if (m == ONE_ROUTE_OFF || n_link + n_cpu == 0) return;
    one_route_note(m, static_cast<long long>(n_link), static_cast<long long>(n_link), static_cast<long long>(n_cpu));
}
struct RouteTableData {
    bool ok = false;
    double noise = 0.0;
    int n = 0;
    int ctx[8] = {};
    double k[8] = {};
    double rows[8] = {};
};
[[noreturn]] inline void tab_bad(const char* tab) { strata::one::env::bad("STRATA_ONE_ROUTE_TABLE", tab, "noise|ctx:k_card:rows,ctx:k_card:rows,..."); }
inline void route_table_parse(const char* tab, RouteTableData* d) {
    char* e = nullptr;
    d->noise = std::strtod(tab, &e);
    if (e == tab || *e != '|' || !std::isfinite(d->noise) || !(d->noise >= 0.0)) tab_bad(tab);
    const char* a = e + 1;
    for (;;) {
        if (d->n >= 8) tab_bad(tab);
        errno = 0;
        const long c = std::strtol(a, &e, 10);
        if (e == a || *e != ':' || errno == ERANGE || c < 1 || c > INT_MAX) tab_bad(tab);
        a = e + 1;
        const double k = std::strtod(a, &e);
        if (e == a || *e != ':' || !std::isfinite(k) || !(k > 0.0)) tab_bad(tab);
        a = e + 1;
        const double rw2 = std::strtod(a, &e);
        if (e == a || !std::isfinite(rw2) || !(rw2 >= 1.0)) tab_bad(tab);
        d->ctx[d->n] = static_cast<int>(c); d->k[d->n] = k; d->rows[d->n] = rw2; ++d->n;
        if (*e == '\0') break;
        if (*e != ',') tab_bad(tab);
        a = e + 1;
    }
    d->ok = true;
}
struct B1Rates { OnePairRates r; bool ok; bool par_row; };
inline const B1Rates& b1_rates() {
    static const B1Rates v = [] {
        B1Rates b{};
        if (route_mode() != ONE_ROUTE_AUTO) return b;
        {
            const char* par0 = str_env("STRATA_ONE_PAIR_PAR");
            if (par0 != nullptr) { OnePairRates scratch{}; if (one_route_par_parse(par0, &scratch) != 0) strata::one::env::bad("STRATA_ONE_PAIR_PAR", par0, "2 numbers (o_sync,par_h)"); }
            const char* tab0 = str_env("STRATA_ONE_ROUTE_TABLE");
            if (tab0 != nullptr) { RouteTableData scratch; route_table_parse(tab0, &scratch); }
        }
        const char* lane = str_env("STRATA_ONE_PAIR_LANE");
        const char* inpl = str_env("STRATA_ONE_PAIR_INPL");
        if (lane == nullptr || inpl == nullptr) {
            pair_lane_check();
            if (inpl != nullptr) { OnePairRates scratch{}; if (one_route_inpl_parse(inpl, &scratch) != 0) strata::one::env::bad("STRATA_ONE_PAIR_INPL", inpl, "2 numbers (r_inpl,o_sync)"); }
            one_route_nodata(ONE_ROUTE_AUTO); return B1Rates{};
        }
        pair_lane_parse(lane, &b.r);
        if (one_route_inpl_parse(inpl, &b.r) != 0) strata::one::env::bad("STRATA_ONE_PAIR_INPL", inpl, "2 numbers (r_inpl,o_sync)");
        b.r.o_stage = pair_stage(str_env("STRATA_ONE_PAIR_STAGE"));
        b.ok = one_route_b1_ok(&b.r) != 0;
        if (!b.ok) strata::one::env::bad("STRATA_ONE_PAIR_LANE", lane, "7 finite numbers (t_link>0,r_link>0,t_card>=0,o_cpu>=0,r_cpu>0,t_row>=0,disk>=0)");
        if (b.ok) {
            const char* par = str_env("STRATA_ONE_PAIR_PAR");
            if (par != nullptr && str_env("STRATA_ONE_ROUTE_TABLE") != nullptr) {
                b.par_row = true;
                if (one_route_par_parse(par, &b.r) != 0) strata::one::env::bad("STRATA_ONE_PAIR_PAR", par, "2 numbers (o_sync,par_h)");
            }
        }
        return b;
    }();
    return v;
}
inline bool b1_on() { return (route_mode() == ONE_ROUTE_AUTO && b1_rates().ok) || route_mode() == ONE_ROUTE_CPU; }
inline const RouteTableData& route_table_data() {
    static const RouteTableData v = [] {
        RouteTableData d;
        if (route_mode() != ONE_ROUTE_AUTO || !b1_rates().ok) return d;
        const char* tab = str_env("STRATA_ONE_ROUTE_TABLE");
        if (!b1_rates().par_row || tab == nullptr) return d;
        const OnePairRates* rw = &b1_rates().r;
        route_table_parse(tab, &d);
        if (d.ok) std::fprintf(stderr, "[ink-b1] route table: o_sync %.3f ms par_h %.3f noise %.3f of the card time, %d context classes\n", rw->o_sync, rw->par_h, d.noise, d.n);
        return d;
    }();
    return v;
}
inline bool route_table() { return route_table_data().ok; }
inline const OnePairRates* det_rates() {
    static OnePairRates r = OnePairRates{};
    static const bool ok = []() -> bool {
        if (route_mode() != ONE_ROUTE_AUTO) return false;
        const char* row = str_env("STRATA_ONE_PAIR_LANE");
        if (row == nullptr) { pair_stage_check(); return false; }
        pair_lane_parse(row, &r);
        r.o_stage = pair_stage(str_env("STRATA_ONE_PAIR_STAGE"));
        if (!one_pairs_ok(&r)) strata::one::env::bad("STRATA_ONE_PAIR_LANE", row, "7 finite numbers (t_link>0,r_link>0,t_card>=0,o_cpu>=0,r_cpu>0,t_row>=0,disk>=0)");
        return true;
    }();
    return ok ? &r : nullptr;
}
inline bool route_det() {
    static const bool v = []() -> bool {
        const int m = route_mode();
        const bool on = m == ONE_ROUTE_CPU || m == ONE_ROUTE_HOLD || (m == ONE_ROUTE_AUTO && det_rates() != nullptr);
        if (on) std::fprintf(stderr, "[ink-b1] route det: each off-card expert is routed alone (1 pick, body bytes and pair rates only; no batch term)\n");
        return on;
    }();
    return v;
}
inline bool det_t2_cpu(long long bytes) {
    if (route_mode() != ONE_ROUTE_AUTO) return true;
    const OnePairRates* r = det_rates();
    int pk = 1, k = 0;
    long long by = bytes;
    if (r == nullptr || one_route_link_k(ONE_ROUTE_AUTO, &pk, &by, 1, r, &k) != 0) return true;
    return k <= 0;
}
inline bool b1_solo_cpu(long long bytes) {
    if (route_mode() == ONE_ROUTE_CPU) return true;
    OneColdPick c = OneColdPick{0, 1, 1, bytes};
    int o = ONE_LINK;
    if (one_route_b1_pick(&c, 1, &b1_rates().r, &o) != 0) return false;
    return o == ONE_CPU;
}
inline int b1_pick_visit(const OneColdPick* in, int n, int* out) {
    if (route_mode() == ONE_ROUTE_CPU) { for (int i = 0; i < n; ++i) out[i] = ONE_CPU; return 0; }
    if (!route_det()) return one_route_b1_pick(in, n, &b1_rates().r, out);
    for (int i = 0; i < n; ++i) {
        OneColdPick c = OneColdPick{in[i].expert, 1, 1, in[i].bytes};
        int o = ONE_LINK;
        if (one_route_b1_pick(&c, 1, &b1_rates().r, &o) != 0) return 2;
        out[i] = o;
    }
    return 0;
}

}  // namespace ink_one_rows
