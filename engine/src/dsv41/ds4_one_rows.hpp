// ds4_one_rows.hpp - U-ADAPT-DS4 (15 Dec 2026, ADAPT-AUDIT-r0.md section 3.4): the policy values of the DeepSeek engine are data rows of the pair file, not constants. ASD-STE100.
// Orders of Mo (15 Dec 2026): "Levers need to work adaptively for different models and hardware pcs" and "Not hardcoded".
// Host code only (no CUDA). The rows come from the pair file of the run (STRATA_ONE_PROFILE and STRATA_ONE_PAIR, the reader of core/one_params.hpp that ds4_one_lane.hpp and ds4_one_hub.hpp use).
// A row that is needed and is not there (or is out of its range) is ONE [one-fault] line that names each such row, and the start stops (exit 2): the code has no copy of the value.
// A row that is optional (an override that a measure may add) is not there: the rule that it feeds keeps its own answer (for example the model's own count of experts).
// The value of each row on the box is the value of the old code (state CARRIED, with its source in the pair file); a measure replaces the row.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "../one/core/one_core.hpp"
#include "../one/core/one_facts.hpp"
#include "../one/core/one_params.hpp"   // strata_op_pair_facts
#include "ds4_experts_rule.hpp"           // ChunkRows, StageRows, SlabRows
#include "ds4_ring_link.hpp"             // LinkRows

namespace ds4_one_rows {

struct Def {
    const char* key;
    double lo, hi;   // the range of a good row (a number below or above it is a fault)
    bool need;       // false: an optional row (an override); true: the start stops without it
};

// One table of all rows of the DeepSeek adapter. The test DS-ADAPT reads this table and checks each row in the pair file.
inline const std::vector<Def>& defs() {
    static const std::vector<Def> d = {
        // experts a word (ds4_experts_rule.hpp: experts_per_word)
        {"pair.experts.active", 1, 1024, false},
        {"pair.experts.active_026", 1, 1024, false},
        // the prompt chunk (prefill_chunk_default)
        {"pair.chunk.share_min", 0, 1, true},
        {"pair.chunk.small", 16, 1048576, true},
        {"pair.chunk.mid", 16, 1048576, true},
        {"pair.chunk.dflt", 16, 1048576, true},
        {"pair.chunk.copy_min_vram_mib", 0, 4194304, true},
        {"pair.chunk.inplace_below_vram_mib", 0, 4194304, true},
        // the staging ring (staging_ring_mb); pair.stage.ring_mib is an override (a measured ring: the rule is not read)
        {"pair.stage.ring_mib", 1, 65536, false},
        {"pair.stage.fit_share", 0, 1, true},
        {"pair.stage.fit_mb", 1, 65536, true},
        {"pair.stage.streamed_mb_per_gb", 0, 65536, true},
        {"pair.stage.streamed_min_mb", 1, 65536, true},
        {"pair.stage.streamed_max_mb", 1, 65536, true},
        {"pair.stage.v026_mb", 1, 65536, true},
        {"pair.stage.band_hi_share", 0, 1, true},
        {"pair.stage.band_lo_share", 0, 1, true},
        {"pair.stage.band_mb_per_gb", 0, 65536, true},
        {"pair.stage.band_min_mb", 1, 65536, true},
        {"pair.stage.band_max_mb", 1, 65536, true},
        // the attention slab (attn_slab_rows, attn_slab_base_mb)
        {"pair.slab.share_min", 0, 1, true},
        {"pair.slab.rows_share", 64, 1048576, true},
        {"pair.slab.rows_auto", 64, 1048576, true},
        {"pair.slab.spare_factor", 1, 1000, true},
        {"pair.slab.spare_pad_mib", 0, 1048576, true},
        {"pair.slab.base_mb", 1, 65536, true},
        {"pair.slab.base_mb_unified", 1, 65536, true},
        // the ring of the host link (ds4_ring_link.hpp)
        {"pair.link.batch_ms", 0.001, 1e6, true},
        {"pair.link.slow_ms", 0.001, 1e6, true},
        {"pair.link.max_mb", 1, 65536, true},
        {"pair.link.room_div", 1, 4096, true},
        // the guards and floors of the parent engine
        {"pair.conv.min_free_mib", 0, 4194304, true},
        {"pair.pool.min_mib", 0, 4194304, true},
        // group 2: the RAM and the card room of the engine (ds4_model.cu)
        {"pair.store.threads", 1, 1024, true},
        {"pair.store.floor_mib", 0, 4194304, true},
        {"pair.store.reserve_slots", 0, 1048576, true},
        {"pair.store.leave_extra_slots", 0, 1048576, true},
        {"pair.store.zc_percent", 0, 100, true},
        {"pair.store.commit_frac", 0, 1, true},
        {"pair.store.cap_parent_gb", 0, 1048576, true},
        {"pair.store.os_reserve_gb", 0, 1048576, true},
        {"pair.store.min_gb", 0, 1048576, true},
        {"pair.store.watch_every", 1, 1048576, true},
        {"pair.store.watch_low_mib", 0, 4194304, true},
        {"pair.store.watch_to_mib", 0, 4194304, true},
        {"pair.store.watch_step_mib", 1, 4194304, true},
        {"pair.mem.uma_headroom_gib", 0, 4096, true},
        {"pair.uma.gpu_base_gib", 0, 4096, true},
        {"pair.uma.gpu_per_tok_gib", 0, 1, true},
        {"pair.uma.store_per_tok_gib", 0, 1, true},
        {"pair.uma.ctx_base_tok", 0, 1073741824, true},
        {"pair.flow.readers", 1, 1024, true},
        {"pair.spec.waste", 0, 1, true},
        {"pair.pick.max_tokens", 1, 1073741824, true},
        {"pair.pick.res_share", 0, 1, true},
        {"pair.cache.margin", 0, 1000, true},
        {"pair.cache.bonus", 0, 1000, true},
        {"pair.cache.decay", 0, 1, true},
        {"pair.cache.inflight", 1, 1024, true},
        {"pair.cache.decay_every", 1, 1073741824, true},
        {"pair.cache.lru_need", 1, 1024, true},
        {"pair.cache.lru_win", 1, 1024, true},
        {"pair.cache.recent_fills", 1, 1024, true},
        {"pair.cache.recent_need", 1, 1024, true},
        {"pair.cache.recent_win", 1, 1024, true},
        {"pair.scratch.par_gib", 0, 4096, true},
        {"pair.scratch.nopar_gib", 0, 4096, true},
        {"pair.scratch.chunk_mib", 0, 4194304, true},
        {"pair.scratch.chunk_gib", 0, 4096, true},
        {"pair.scratch.cache_gib", 0, 4096, true},
        // group 4: the class of the GPUs of the PC (U-ADAPT-DS4: no name of a GPU in a rule; the pair file of the PC says it)
        {"pair.copy.pin_share_min", 0, 1, true},
        {"pair.attn.fast", 0, 1, true},
        {"pair.draft.cum_min", 0, 1, true},
        {"pair.dq.old_in_026", 0, 1, true},
        {"pair.hw.rdna4_class", 0, 1, true},
        // group 3: the load of the engine (ds4_main.cpp, ds4_model.cu)
        {"pair.dsload.reserve_mib", 1, 1048576, true},
        {"pair.dsload.alloc_slack_mib", 0, 4096, false},
        {"pair.dsload.zc_reserve_slack", 0, 1, false},
        // ROWGUARD (rank 39): the wait of the decode lane on the request ring (one_lane_pool.hpp ring_wait_step). Required (round 2, M2): no row = [one-fault] and exit 2; the code holds no copy (CARRIED 250 ms spin, 20 us nap).
        {"pair.lane.ring_spin_ms", 0, 3600000, true},
        {"pair.lane.ring_nap_us", 0, 1000000, true},
    };
    return d;
}

// The values that the hot paths read on each tick or layer. bake() copies them out of the map one time (when load() runs; the engine calls load() one time at the start, and the swap path does not call it).
struct Hot {
    int watch_every = 1;
    uint64_t watch_low = 0, watch_to = 0, watch_step = 1;   // bytes
    int inflight = 0;
    bool attn_fast = false, dq_old_in_026 = false;
    bool rdna4_class = false;   // the row pair.hw.rdna4_class
    double spec_waste = 0.0;    // the row pair.spec.waste; the variable DS4_SPEC_WASTE wins (read here, one time)
};

struct Rows {
    std::map<std::string, double> v;
    Hot hot;
    bool has(const char* k) const { return v.count(k) != 0; }
    double get(const char* k) const { const auto it = v.find(k); return it == v.end() ? 0.0 : it->second; }   // no row = 0 (the rule of the row says what that means)
    long long geti(const char* k) const { return (long long) get(k); }
    void bake() {
        hot.watch_every = (int) get("pair.store.watch_every");
        hot.watch_low = (uint64_t) get("pair.store.watch_low_mib") << 20;
        hot.watch_to = (uint64_t) get("pair.store.watch_to_mib") << 20;
        hot.watch_step = (uint64_t) get("pair.store.watch_step_mib") << 20;
        hot.inflight = (int) get("pair.cache.inflight");
        hot.attn_fast = geti("pair.attn.fast") != 0;
        hot.dq_old_in_026 = geti("pair.dq.old_in_026") != 0;
        hot.rdna4_class = geti("pair.hw.rdna4_class") != 0;
        hot.spec_waste = std::getenv("DS4_SPEC_WASTE") ? std::atof(std::getenv("DS4_SPEC_WASTE")) : get("pair.spec.waste");
    }
};

// The rows of a facts store. A row that is not a number is not kept (a bad row is a fault in check()).
inline Rows from_facts(const strata_one_facts* f) {
    Rows r;
    for (const Def& d : defs()) {
        double x = 0.0;
        if (strata_one_fact_dbl(f, d.key, &x)) r.v[d.key] = x;
    }
    r.bake();
    return r;
}

// "" when each needed row is there and each row that is there is in its range; else one text that names each fault.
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

// The start call (ds4_one_hub.hpp apply): the rows of the pair file of the run. false = the start stops (one [one-fault] line).
inline bool load(const strata_one_facts* f, FILE* log) {
    Rows r = from_facts(f);
    const std::string why = check(r);
    if (!why.empty()) {
        // ROWGUARD (rank 22): a run with no pair file has no rows. The DeepSeek engine has no parent mode without them: say so first, then name each row.
        const bool no_pair = (f == nullptr || f->n == 0);
        if (log != nullptr && no_pair) std::fprintf(log, "[one-fault] ds4: no pair rows are loaded. Set STRATA_ONE_PROFILE and STRATA_ONE_PAIR (the pair file of this PC). The DeepSeek engine has no parent mode without the rows.\n");
        if (log != nullptr) std::fprintf(log, "[one-fault] ds4: the policy values are data rows of the pair file (STRATA_ONE_PAIR): %s: stop (exit 2)\n", why.c_str());
        return false;
    }
    live() = r;
    return true;
}

// The structs of the rules, filled from the rows (a Rows that check() passed). The test builds them from a Rows of its own.
inline strata::ds4::ChunkRows chunk_rows(const Rows& r) {
    strata::ds4::ChunkRows c;
    c.share_min = r.get("pair.chunk.share_min");
    c.small = (int) r.get("pair.chunk.small");
    c.mid = (int) r.get("pair.chunk.mid");
    c.dflt = (int) r.get("pair.chunk.dflt");
    c.copy_min_vram = (uint64_t) r.get("pair.chunk.copy_min_vram_mib") << 20;
    c.inplace_below = (uint64_t) r.get("pair.chunk.inplace_below_vram_mib") << 20;
    return c;
}
inline strata::ds4::StageRows stage_rows(const Rows& r) {
    strata::ds4::StageRows s;
    s.ring_mb = r.get("pair.stage.ring_mib");   // an optional row: no row = 0 = the rule
    s.fit_share = r.get("pair.stage.fit_share");
    s.fit_mb = (int) r.get("pair.stage.fit_mb");
    s.v026_mb = (int) r.get("pair.stage.v026_mb");
    s.mb_per_gb = r.get("pair.stage.streamed_mb_per_gb");
    s.min_mb = r.get("pair.stage.streamed_min_mb");
    s.max_mb = r.get("pair.stage.streamed_max_mb");
    s.band_hi_share = r.get("pair.stage.band_hi_share");
    s.band_lo_share = r.get("pair.stage.band_lo_share");
    s.band_mb_per_gb = r.get("pair.stage.band_mb_per_gb");
    s.band_min_mb = r.get("pair.stage.band_min_mb");
    s.band_max_mb = r.get("pair.stage.band_max_mb");
    return s;
}
inline strata::ds4::SlabRows slab_rows(const Rows& r) {
    strata::ds4::SlabRows s;
    s.share_min = r.get("pair.slab.share_min");
    s.rows_share = (int) r.get("pair.slab.rows_share");
    s.rows_auto = (int) r.get("pair.slab.rows_auto");
    s.spare_factor = r.get("pair.slab.spare_factor");
    s.spare_pad_mib = r.get("pair.slab.spare_pad_mib");
    return s;
}
inline strata::ds4::LinkRows link_rows(const Rows& r) {
    strata::ds4::LinkRows l;
    l.batch_s = r.get("pair.link.batch_ms") / 1000.0;
    l.slow_s = r.get("pair.link.slow_ms") / 1000.0;
    l.max_mb = (int) r.get("pair.link.max_mb");
    l.room_div = r.get("pair.link.room_div");
    return l;
}
// The experts a word of the pair: the row pair.experts.active, or the row of v0.2.6 under DS4_DEFAULTS=026; 0 = no row = the own count of the model.
inline int experts_active(const Rows& r, bool v026) { return (int) r.get(v026 ? "pair.experts.active_026" : "pair.experts.active"); }

// ---- group 2: the arithmetic of ds4_model.cu that held numbers. Each function takes the rows (a test gives its own) and is the old formula with the numbers read.
inline double mib_to_bytes(double mib) { return mib * 1048576.0; }
inline double gib_to_bytes(double gib) { return gib * 1073741824.0; }
// RAM left to the rest of the PC (the system, the churn of the page cache): the row pair.store.floor_mib. The same row is the floor of the store and the first term of the commit margin.
inline uint64_t ram_margin_bytes(const Rows& r) { return (uint64_t) r.get("pair.store.floor_mib") << 20; }
// The commit that the experts must leave to the other programs (Windows): the larger of the floor and a share of the RAM (ram: bytes; ~0 = not known).
inline double commit_margin_bytes(const Rows& r, uint64_t ram) {
    const double a = (double) ram_margin_bytes(r);
    const double b = ram == ~uint64_t{0} ? 0.0 : r.get("pair.store.commit_frac") * (double) ram;
    return a > b ? a : b;
}
// The room that a GPU on the RAM of the PC leaves to the buffers of a prompt, in bytes: grows with the context beyond pair.uma.ctx_base_tok.
inline double uma_gpu_extra_bytes(const Rows& r, double max_context) {
    const double over = max_context - r.get("pair.uma.ctx_base_tok");
    return gib_to_bytes(r.get("pair.uma.gpu_base_gib") + r.get("pair.uma.gpu_per_tok_gib") * (over > 0.0 ? over : 0.0));
}
// The same for the store (GB): what the context takes from the RAM of the store when the GPU shares it.
inline double uma_store_ctx_gb(const Rows& r, double max_context) {
    const double over = max_context - r.get("pair.uma.ctx_base_tok");
    return r.get("pair.uma.store_per_tok_gib") * (over > 0.0 ? over : 0.0);
}
// The watch of the store: every pair.store.watch_every ticks; when the free RAM is under watch_low_mib the store gives back chunks that bring it to watch_to_mib (a chunk is watch_step_mib).
// tick: the count of calls (the caller counts). Returns the chunks to give back; 0 = nothing to do.
inline bool store_watch_due(const Rows& r, int tick) { return tick % (int) r.get("pair.store.watch_every") == 0; }
inline size_t store_watch_chunks(const Rows& r, int tick, uint64_t avail) {
    if (!store_watch_due(r, tick)) return 0;
    if (avail == ~uint64_t{0} || avail >= ((uint64_t) r.get("pair.store.watch_low_mib") << 20)) return 0;
    const uint64_t to = (uint64_t) r.get("pair.store.watch_to_mib") << 20;
    const uint64_t step = (uint64_t) r.get("pair.store.watch_step_mib") << 20;
    return 1 + (size_t) ((to - avail) / step);
}
// The room that the card keeps for the scratch of the load, in bytes: prompt_par = the prompt runs in parallel.
inline double scratch_par_bytes(const Rows& r, bool prompt_par) { return gib_to_bytes(prompt_par ? r.get("pair.scratch.par_gib") : r.get("pair.scratch.nopar_gib")); }
// The buffers of a chunk (a lent device): the fixed part and the part of the cache, in bytes.
inline double scratch_chunk_bytes(const Rows& r) { return mib_to_bytes(r.get("pair.scratch.chunk_mib")) + gib_to_bytes(r.get("pair.scratch.chunk_gib")); }
inline double scratch_cache_bytes(const Rows& r) { return gib_to_bytes(r.get("pair.scratch.cache_gib")); }
// Extra card bytes subtracted in place_experts beyond reserve_mib: optional allocator slack (pair.dsload.alloc_slack_mib)
// plus the ZC staging buffer (k_picks * align4k(max_blob)) and per-layer zc_tab when DS4_STORE_ZC=1 and pair.dsload.zc_reserve_slack > 0.
inline double dsload_extra_reserve_bytes(const Rows& r, bool want_zc, size_t max_blob, int k_picks, size_t zc_tab_bytes) {
    double extra = mib_to_bytes(r.get("pair.dsload.alloc_slack_mib"));
    if (want_zc && r.get("pair.dsload.zc_reserve_slack") > 0.0 && max_blob > 0 && k_picks > 0) {
        const size_t stride = (max_blob + 4095u) & ~(size_t) 4095u;
        extra += (double) (stride * (size_t) k_picks) + (double) zc_tab_bytes;
    }
    return extra;
}

// The row of the run (0 when it is not there; load() has checked each needed row).
inline double row(const char* key) { return live().get(key); }
inline long long rowi(const char* key) { return live().geti(key); }
inline bool has(const char* key) { return live().has(key); }
// The live forms of group 2 (the rows of load()).
inline uint64_t ram_margin_bytes() { return ram_margin_bytes(live()); }
inline double commit_margin_bytes(uint64_t ram) { return commit_margin_bytes(live(), ram); }
inline double uma_gpu_extra_bytes(double max_context) { return uma_gpu_extra_bytes(live(), max_context); }
inline double uma_store_ctx_gb(double max_context) { return uma_store_ctx_gb(live(), max_context); }
// The hot forms read the baked values (no map lookup). A zero or negative watch_every (no row) acts as the old code: modulo by zero is not run.
inline bool store_watch_due(int tick) { const int n = live().hot.watch_every; return n > 0 && tick % n == 0; }
inline size_t store_watch_chunks(int tick, uint64_t avail) {
    const Hot& h = live().hot;
    if (!store_watch_due(tick)) return 0;
    if (avail == ~uint64_t{0} || avail >= h.watch_low) return 0;
    return 1 + (size_t) ((h.watch_to - avail) / h.watch_step);
}
inline int cache_inflight() { return live().hot.inflight; }
inline bool attn_fast() { return live().hot.attn_fast; }
inline bool dq_old_in_026() { return live().hot.dq_old_in_026; }
inline bool rdna4_class() { return live().hot.rdna4_class; }
inline double spec_waste() { return live().hot.spec_waste; }
inline double scratch_par_bytes(bool prompt_par) { return scratch_par_bytes(live(), prompt_par); }
inline double scratch_chunk_bytes() { return scratch_chunk_bytes(live()); }
inline double scratch_cache_bytes() { return scratch_cache_bytes(live()); }
inline double dsload_extra_reserve_bytes(bool want_zc, size_t max_blob, int k_picks, size_t zc_tab_bytes) {
    return dsload_extra_reserve_bytes(live(), want_zc, max_blob, k_picks, zc_tab_bytes);
}
inline uint64_t mib_bytes(const char* key) { return (uint64_t) live().get(key) << 20; }
// The structs of the run (the rows of load()).
inline strata::ds4::ChunkRows chunk_rows() { return chunk_rows(live()); }
inline strata::ds4::StageRows stage_rows() { return stage_rows(live()); }
inline strata::ds4::SlabRows slab_rows() { return slab_rows(live()); }
inline strata::ds4::LinkRows link_rows() { return link_rows(live()); }
inline int experts_active(bool v026) { return experts_active(live(), v026); }

}  // namespace ds4_one_rows
