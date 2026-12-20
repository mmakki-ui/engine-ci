// engine/src/inkling2/ink_pool_adapter.hpp - the Inkling2 side of the elastic expert pool (FABLE-PLAN-2040 19.12 unit B1b, ledger row UB-T1).
// ASD-STE100. Host only: no CUDA type, no CUDA call. The CUDA glue is in cuda/ink_runner.cuh (InkCudaModel, region "elastic pool adapter").
//
// The pool body is ONE core implementation (one/core/one_vmm_pool.hpp, unit B1a). This file holds only what is model data of the pack:
//   - how the directory of the pack becomes the pool slots (pack order, key = layer * experts + expert id);
//   - the book of the host copy (one slot an expert, kept for the whole session);
//   - how a leaving or returning expert rewrites the shadow of the expert table (body offset, tier);
//   - the switch reader (STRATA_ONE_PLACE_POOL; old name STRATA_INK_ELASTIC_EXPERTS).
// The core headers (B1a) must be merged first (19.12.3 order). The switch rows are the core rows; this file holds no second parser.
// Port of: upstream 52954a6a0 engine/src/inkling2/cuda/ink_runner.cuh (load branch, reclaim_experts_for_kv, regrow_experts_from_donated).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "../one/core/one_env.hpp"       // strata_one_env, strata::one::env (the one reader file)
#include "../one/core/one_place.hpp"     // B1a: the pool rule rows (one_pool_start ...)
#include "../one/core/one_vmm_pool.hpp"  // B1a: strata::one::VmmPool, PoolSlot, PoolConfig, HeatLayout
#include "../one/core/one_kv.hpp"        // B1a: the K/V rows of the pool (strata_kv_pool_*)
#include "ink_one_rows.hpp"

namespace strata::ink::poolad {

// the tier values of an expert table entry (InkExpertDev::tier): 0 = on the card, 2 = on the host (served by the hybrid engine)
constexpr uint8_t kTierCard = 0;
constexpr uint8_t kTierHost = 2;

// ---- the switch ------------------------------------------------------------------------------------------------------------
// The rule rows are core (one_place.hpp, unit B1a: one_pool_start, one_pool_mode_text, one_pool_min_mib_text). This adapter only picks the text of each
// switch: the one name, else the old name of the parent (STRATA_INK_ELASTIC_EXPERTS = 1 | 0; STRATA_INK_ELASTIC_MIN_EXP_MIB = N).
// Both names set with a different meaning = a fault (strata::one::env::conflict, exit 2). A bad value = a fault (the core rows, exit 2).
inline long long default_min_mib() { return ink_one_rows::rowi("pair.pool.min_mib"); }

// The mode text for one_pool_start. nullptr = both names unset (the parent path). The old value 1 gives "elastic", 0 gives "off", else a fault.
inline const char* mode_text(const char* one, const char* old) {
    auto set = [](const char* s) { return s != nullptr && *s != '\0'; };
    const char* from_old = nullptr;
    if (set(old)) {
        if (std::strcmp(old, "1") == 0) from_old = "elastic";
        else if (std::strcmp(old, "0") == 0) from_old = "off";
        else strata::one::env::bad("STRATA_INK_ELASTIC_EXPERTS", old, "0 or 1");
    }
    if (set(one)) {
        // a bad one-name value is refused by one_pool_mode_text (the core row); a good one that differs from the old name is a conflict
        if (from_old != nullptr && std::strcmp(one, from_old) != 0 && (std::strcmp(one, "elastic") == 0 || std::strcmp(one, "off") == 0))
            strata::one::env::conflict("STRATA_ONE_PLACE_POOL", one, "STRATA_INK_ELASTIC_EXPERTS", old);
        return one;
    }
    return from_old;
}
// The floor text: the one name, else the old name. Both set and different = a fault.
inline const char* min_text(const char* one, const char* old) {
    auto set = [](const char* s) { return s != nullptr && *s != '\0'; };
    if (set(one) && set(old) && std::strcmp(one, old) != 0)
        strata::one::env::conflict("STRATA_ONE_PLACE_POOL_MIN_MIB", one, "STRATA_INK_ELASTIC_MIN_EXP_MIB", old);
    if (set(one)) return one;
    return set(old) ? old : nullptr;
}
inline const char* read_mode_text() { return mode_text(strata_one_env("STRATA_ONE_PLACE_POOL"), strata::one::env::old_ov("STRATA_INK_ELASTIC_EXPERTS")); }
inline const char* read_min_text() { return min_text(strata_one_env("STRATA_ONE_PLACE_POOL_MIN_MIB"), strata::one::env::old_ov("STRATA_INK_ELASTIC_MIN_EXP_MIB")); }

// The fault check: every load path calls it at its start, so a bad value exits 2 also when the pool is not built (no state is written).
inline bool kv_prealloc_wanted();
inline int exact_lane_pref();
inline bool exact_graph_allowed();
inline void check_switch() {
    (void)one_pool_mode_text(read_mode_text());
    (void)one_pool_min_mib_text(read_min_text(), default_min_mib());
    (void)exact_lane_pref();
    (void)exact_graph_allowed();
    (void)kv_prealloc_wanted();
}
// The start call (one_pool_start of the core). Result: ONE_POOL_PARENT, _OFF, _NO_SLOTS, _NO_VMM or _ELASTIC; min_keep is set only for _ELASTIC.
inline int start(int slots, bool vmm_ok, uint64_t* min_keep) {
    unsigned long long mk = 0;
    const int r = one_pool_start(read_mode_text(), read_min_text(), slots, vmm_ok ? 1 : 0, default_min_mib(), &mk);
    if (min_keep && r == ONE_POOL_ELASTIC) *min_keep = (uint64_t)mk;
    return r;
}

// The lazy start (SW2, B1b minor 2): vmm_f runs only when the mode text is not unset, not empty and not "off". Mode unset or off: no driver query.
// A bad mode text also runs vmm_f, and start() then refuses it (exit 2).
template <class VmmF>
inline int start_lazy(int slots, VmmF&& vmm_f, uint64_t* min_keep) {
    const char* m = read_mode_text();
    const bool want = m != nullptr && m[0] != 0 && std::strcmp(m, "off") != 0;
    return start(slots, want && vmm_f(), min_keep);
}

// The data of the heat tracker: the looped core runs num_passes times for one token; the typical pick rate of an expert for one visit is 1/16
// (upstream 52954a6a0); the picks of one token are top_k x the layer visits of one token.
inline strata::one::HeatLayout heat_layout(int n_phys, int n_experts, int core_start, int core_end, int num_passes, int top_k) {
    strata::one::HeatLayout h;
    h.n_phys = n_phys; h.n_experts = n_experts; h.core_start = core_start; h.core_end = core_end;
    h.loop_mult = (float)std::max(1, num_passes);
    h.prior_pick_rate = 0.0625f;
    const int core_len = std::max(0, core_end - core_start);
    h.picks_per_token = (double)top_k * (double)(n_phys + (std::max(1, num_passes) - 1) * core_len);
    return h;
}

// ---- the pack ---------------------------------------------------------------------------------------------------------------
// The load order of the pool when the reader gives none: the 3x-looped core layers first, then the prelude, then the coda.
inline std::vector<uint16_t> default_order(int n_phys, int n_experts, int core_start, int core_end) {
    std::vector<uint16_t> order;
    order.reserve((size_t)n_phys * (size_t)n_experts);
    for (int il = core_start; il < core_end; ++il)
        for (int r = 0; r < n_experts; ++r) order.push_back((uint16_t)(il * n_experts + r));
    for (int il = 0; il < core_start; ++il)
        for (int r = 0; r < n_experts; ++r) order.push_back((uint16_t)(il * n_experts + r));
    for (int il = core_end; il < n_phys; ++il)
        for (int r = 0; r < n_experts; ++r) order.push_back((uint16_t)(il * n_experts + r));
    return order;
}

template <class Slot>
struct Pack {
    std::vector<Slot> slots;          // slots[i] is the expert of directory entry order[i], body_off = its place in the pool
    std::vector<uint16_t> key_order;  // the keys in pack order (the heat tracker takes it as the static prior)
    uint64_t total_bytes = 0;         // sum of the bodies, no padding (the pool rounds to chunks)
};

// Dir entry needs: expert_id, body_bytes, gu_code_id, dn_code_id. A key that does not fit uint16 is a fault (3072 keys in the pack).
template <class Slot, class DirEntry>
bool build_pack(const std::vector<uint16_t>& order, const std::vector<DirEntry>& dir, int n_experts, Pack<Slot>* out, std::string* why) {
    out->slots.clear();
    out->key_order.clear();
    out->slots.reserve(order.size());
    out->key_order.reserve(order.size());
    uint64_t pack_off = 0;
    std::vector<uint8_t> seen(dir.size(), 0);
    for (uint16_t di : order) {
        if ((size_t)di >= dir.size() || n_experts <= 0) { if (why) *why = "pool order names a directory entry that does not exist"; return false; }
        const auto& e = dir[di];
        const int il = di / n_experts;
        const int key = il * n_experts + (int)e.expert_id;
        if (key < 0 || key >= 65536 || (size_t)key >= dir.size() || seen[(size_t)key]) {
            if (why) *why = "pool pack: the expert id of the directory is bad or repeated";
            return false;
        }
        seen[(size_t)key] = 1;
        out->key_order.push_back((uint16_t)key);
        Slot s{};
        s.key        = key;
        s.body_off   = pack_off;
        s.body_bytes = e.body_bytes;
        s.gu_code    = (uint8_t)e.gu_code_id;
        s.dn_code    = (uint8_t)e.dn_code_id;
        s.resident   = true;
        out->slots.push_back(s);
        pack_off += e.body_bytes;
    }
    out->total_bytes = pack_off;
    return true;
}

// ---- the host copy book -----------------------------------------------------------------------------------------------------
// One slot an expert in the host arena, 64-byte aligned, kept for the session (an expert that leaves twice uses the same slot).
struct ArenaBook {
    std::vector<int64_t> off;   // per key; -1 = no slot yet
    uint64_t used = 0;
    void reset(size_t n_keys) { off.assign(n_keys, -1); used = 0; }
    int64_t slot_of(int key, uint32_t body_bytes) {
        if (key < 0 || (size_t)key >= off.size()) return -1;
        int64_t& o = off[(size_t)key];
        if (o < 0) {
            o = (int64_t)used;
            used += ((uint64_t)body_bytes + 63ull) & ~63ull;
        }
        return o;
    }
};

// How many whole chunks the host copy can take now: a chunk holds at most `gran` bytes of experts plus one expert that straddles its edge.
inline int64_t arena_chunks_free(uint64_t arena_total, uint64_t used, uint64_t max_body, uint64_t gran) {
    if (gran == 0) return 0;
    const uint64_t free_b = arena_total > used ? arena_total - used : 0;
    const uint64_t reserve = max_body + 63ull;   // SW2 (B1b minor 3): the straddling expert also takes up to 63 bytes of 64-byte alignment (slot_of)
    return free_b > reserve ? (int64_t)((free_b - reserve) / gran) : 0;
}

// ---- the shadow of the expert table -----------------------------------------------------------------------------------------
// Dev needs: body_off (uint64), tier (uint8). The shadow is the host copy of d_experts[]; a layer is dirty when its row must go to the card.
struct Dirty {
    std::vector<uint8_t> layer;
    void mark(int il) {
        if (il < 0) return;
        if (static_cast<size_t>(il) >= layer.size()) layer.resize(static_cast<size_t>(il) + 1, 0);
        layer[static_cast<size_t>(il)] = 1;
    }
    bool is_set(int il) const {
        return il >= 0 && static_cast<size_t>(il) < layer.size() && layer[static_cast<size_t>(il)] != 0;
    }
    bool any() const { for (uint8_t b : layer) if (b) return true; return false; }
};

// after a card-to-card swap: the keys sit at new offsets (still tier 0)
template <class Dev>
void apply_moved(std::vector<Dev>& shadow, const std::vector<std::pair<int, uint64_t>>& moved, int n_experts, Dirty* d) {
    for (const auto& mv : moved) {
        shadow[(size_t)mv.first].body_off = mv.second;
        d->mark(mv.first / n_experts);
    }
}

// an expert left the card: its row points at the host copy, tier 2. Returns the layer.
template <class Dev>
int apply_evicted(std::vector<Dev>& shadow, int key, uint64_t arena_off, int n_experts, Dirty* d) {
    const int il = key / n_experts;
    shadow[(size_t)key].body_off = arena_off;
    shadow[(size_t)key].tier     = kTierHost;
    d->mark(il);
    return il;
}

// an expert came back to the card at dst_off
template <class Dev>
void apply_restored(std::vector<Dev>& shadow, const std::vector<std::pair<int, uint64_t>>& restored, int n_experts, Dirty* d) {
    for (const auto& r : restored) {
        shadow[(size_t)r.first].body_off = r.second;
        shadow[(size_t)r.first].tier     = kTierCard;
        d->mark(r.first / n_experts);
    }
}

// does layer il still have an expert off the card? (layer_has_host[il] after a restore)
template <class Dev>
bool layer_has_host(const std::vector<Dev>& shadow, int il, int n_experts) {
    for (int e = 0; e < n_experts; ++e)
        if (shadow[(size_t)il * (size_t)n_experts + (size_t)e].tier != kTierCard) return true;
    return false;
}

// the VRAM the arming needs (set aside at load): 2 prefill staging buffers + a small margin. stage_size = one_stage::pf_slot_bytes(max_body, InkHybridEngine::kPfPolicy) (the core size rule).
// B1e: with the exact lane the arming also needs topk_slots staging slots of one expert body (rounded to 256 bytes); topk_slots = 0: the CPU lane (no slots).
inline size_t arm_vram_bytes(size_t max_body, size_t stage_size, size_t topk_slots = 0) {
    if (max_body == 0) return 0;
    return 2 * stage_size + (((max_body + 255ull) & ~255ull) * topk_slots) + ink_one_rows::arm_pad_bytes();
}
// 0fb8ce7ae: extra chunks to reclaim on the first eviction when the load-time arming reserve was absent (had_reserve = false) and free memory was read
// (have_mem = true). Calls core strata_kv_pool_arm_loss_chunks. With a reserve block (had_reserve = true) or no memory read: 0.
inline int64_t arm_loss_extra_chunks(bool had_reserve, bool have_mem, size_t max_body, size_t stage_size, size_t topk_slots, uint64_t vfree, uint64_t gran) {
    if (had_reserve || !have_mem || max_body == 0 || gran == 0) return 0;
    return (int64_t)strata_kv_pool_arm_loss_chunks((unsigned long long)arm_vram_bytes(max_body, stage_size, topk_slots), (unsigned long long)vfree, (unsigned long long)gran);
}

// ---- B1e: the exact lane (port of 7d1ae1e5d / 52954a6a0) ----------------------------------------------------------------------
// The lane of a cold expert once the pool has evicted one: exact = the card copies the expert in and computes it with its own kernels (the same bits
// wherever the expert lives); else the CPU computes it. The old switch STRATA_INK_EXACT = 1 | 0 (upstream: 0 = the CPU lane). Result: 0 unset (the arming
// picks: exact when the host copy is pinned), 1 exact, 2 CPU. A bad value is a fault (exit 2). The pool is opt-in (STRATA_ONE_PLACE_POOL), so this
// lane never acts with the pool off.
// A 0/1 switch with a one name and an old name: -1 unset, 0, 1. A bad value = a fault (exit 2); both set and different = a fault. Pure (the texts are the arguments).
inline int switch01_text(const char* kone, const char* one, const char* kold, const char* old) {
    auto set = [](const char* s) { return s != nullptr && *s != '\0'; };
    auto val = [](const char* k, const char* s) -> int {
        if (std::strcmp(s, "1") == 0) return 1;
        if (std::strcmp(s, "0") == 0) return 0;
        strata::one::env::bad(k, s, "0 or 1");
    };
    const int vo = set(one) ? val(kone, one) : -1, vd = set(old) ? val(kold, old) : -1;
    if (vo >= 0 && vd >= 0 && vo != vd) strata::one::env::conflict(kone, one, kold, old);
    return vo >= 0 ? vo : vd;
}
// The exact-lane text rule: 0 unset, 1 exact, 2 CPU (the value 0).
inline int exact_lane_pref_text(const char* one, const char* old) {
    const int v = switch01_text("STRATA_ONE_PLACE_EXACT", one, "STRATA_INK_EXACT", old);
    return v < 0 ? 0 : (v == 1 ? 1 : 2);
}
inline int exact_lane_pref() { return exact_lane_pref_text(strata::one::env::one("STRATA_ONE_PLACE_EXACT"), strata::one::env::old_ov("STRATA_INK_EXACT")); }
// 52954a6a0 STRATA_INK_EXACT_GRAPH: 0 keeps the eager copy path of the exact lane (A/B); unset or 1 stages the cold experts inside the graph.
inline bool exact_graph_allowed_text(const char* one, const char* old) {
    return switch01_text("STRATA_ONE_PLACE_EXACT_GRAPH", one, "STRATA_INK_EXACT_GRAPH", old) != 0;
}
inline bool exact_graph_allowed() { return exact_graph_allowed_text(strata::one::env::one("STRATA_ONE_PLACE_EXACT_GRAPH"), strata::one::env::old_ov("STRATA_INK_EXACT_GRAPH")); }
// d5026839f STRATA_INK_KV_PREALLOC (one name STRATA_ONE_KV_PREALLOC): 1 maps the global K/V for max_ctx at start-up; unset or 0 = lazy growth (parent).
inline bool kv_prealloc_wanted_text(const char* one, const char* old) {
    return switch01_text("STRATA_ONE_KV_PREALLOC", one, "STRATA_INK_KV_PREALLOC", old) == 1;
}
inline bool kv_prealloc_wanted() { return kv_prealloc_wanted_text(strata::one::env::one("STRATA_ONE_KV_PREALLOC"), strata::one::env::old_ov("STRATA_INK_KV_PREALLOC")); }
// The lane that the arming uses: exact unless the switch says CPU, or the host copy is not pinned (a pageable copy would sync the card at each visit).
inline bool exact_lane_wanted(int pref, bool arena_pinned) { return pref != 2 && (pref == 1 || arena_pinned); }

// ---- B1e: the K/V in virtual memory (port of d5026839f + 52954a6a0) -----------------------------------------------------------
// fmt: 0 FP16, 1 FP8, 2 K8V8, 3 K8V4 (InkKvDtype). Buffers of one visit: K, V, K scales, V scales (FP16: only K and V). heads * head_dim = the row of one position.
inline int kv_nbuf(int fmt) { return fmt == 0 ? 2 : 4; }
inline uint64_t kv_bpp(int fmt, int b, int heads, int head_dim) {
    const uint64_t row = (uint64_t)heads * (uint64_t)head_dim;
    if (fmt == 0) return b < 2 ? row * 2u : 0u;
    if (b == 0) return row;
    if (b == 1) return fmt == 3 ? row / 2u : row;
    return (uint64_t)heads * 4u;
}
// Chunks of `gran` bytes that hold `pos` positions of a visit buffer with `bpp` bytes a position (ceil; gran 0 = 0). Adapter rule of this layout.
inline int64_t kv_vmm_chunks_for(int64_t pos, uint64_t bpp, uint64_t gran) {
    if (gran == 0 || pos <= 0) return 0;
    return (int64_t)(((uint64_t)pos * bpp + gran - 1ull) / gran);
}
// The size that the K/V goes back to when a slot resets (52954a6a0 kv_vmm_trim_and_regrow_experts): min(cur_ctx, keep_pos), at least 256; no-op = cur_ctx.
inline int kv_vmm_trim_target(int cur_ctx, int keep_pos) {
    const int t = std::max(256, std::min(cur_ctx, keep_pos));
    return t >= cur_ctx ? cur_ctx : t;
}
// Bytes of one more context position on the card (d5026839f kv_bytes_per_position): all global visits plus the classic drafter's global context (4096 B).
inline uint64_t kv_pos_bytes(int n_glob, uint64_t visit_pos_bytes, bool dspark_classic) {
    return (uint64_t)std::max(1, n_glob) * visit_pos_bytes + (dspark_classic ? 4096ull : 0ull);
}
// d5026839f ink_kv_reach_ctx: the context the card can reach with `alloc_ctx` positions mapped, `vfree` bytes available (free VRAM + reclaimable pool tail),
// `floor_b` kept free (core strata_kv_pool_free_room), and `per_pos` bytes per position. 256-aligned, never below `alloc_ctx`, never above `max_ctx`.
inline int kv_reach_ctx(int alloc_ctx, uint64_t vfree, uint64_t floor_b, uint64_t per_pos, int max_ctx) {
    const uint64_t room = strata_kv_pool_free_room((unsigned long long)vfree, (unsigned long long)floor_b);
    const uint64_t more = per_pos > 0 ? room / per_pos : 0;
    const uint64_t reach = (uint64_t)std::max(0, alloc_ctx) + std::min<uint64_t>(more, (uint64_t)1 << 22);
    const int r = (int)std::min<uint64_t>(reach, (uint64_t)std::max(0, max_ctx)) & ~255;
    return std::min(max_ctx, std::max(alloc_ctx, r));
}
// The gates of the K/V in virtual memory. The pool must be active (STRATA_ONE_PLACE_POOL=elastic built it): the pool off = the parent K/V allocation, bit for bit.
// One slot on one card, no layer split, no second card, no experts off the card yet, no E2 layout, no K/V format conversion (kvc1) and no kvoc plan (they free and
// reallocate the K/V buffers themselves).
struct KvGate {
    bool pool_active = false;
    int slots = 1;
    bool ls_active = false, ep2_active = false;
    int kv_offload_mode = 0;        // 0 auto, 1 on, -1 off
    int n_host_experts = 0;
    bool e2_want = false;
    int kvc1 = 0;                   // ink_e2::kvc1(): 0 = no conversion
    bool kvoc = false;
    bool vmm_ok = false;            // strata::core::vmm_available()
};
// The planner branch: the whole global K/V stays on the card and grows; the pool gives chunks when the card has no more. fits = strata_kv_pool_fits(...).
inline bool kv_planner_branch(const KvGate& g, bool fits) {
    return g.pool_active && g.slots == 1 && !g.ls_active && !g.ep2_active && g.kv_offload_mode == 0 && g.n_host_experts == 0 && g.vmm_ok &&
           !g.e2_want && g.kvc1 <= 0 && !g.kvoc && fits;
}
// The K/V buffers of the global visits are address ranges: after the planner chose (host_ctx 0, a start size below max_ctx).
inline bool kv_vmm_wanted(const KvGate& g, int host_ctx, int dev_ctx, int max_ctx) {
    return g.pool_active && g.slots == 1 && !g.ls_active && !g.ep2_active && host_ctx == 0 && dev_ctx > 0 && dev_ctx < max_ctx && g.vmm_ok &&
           !g.e2_want && g.kvc1 <= 0 && !g.kvoc;
}
// Ported from d5026839f in this unit's files: post-drafter max_ctx reach (kv_reach_ctx, kv_pos_bytes), STRATA_ONE_KV_PREALLOC / STRATA_INK_KV_PREALLOC +
// kv_prealloc_all, and the grow-failure message. Owed outside this unit's file list (ink_main.cpp, ink_backend.h, ink_serve.h, ink_dspark.cuh): CLI flag
// --kv-prealloc, InkBackend::kv_reachable_tokens + serve prompt refusal, and DSpark ctx_vmm. See x5/B1e/REPORT.md, OWED.

// Pool chunk movement (reclaim_n / return_to_pool / promote_to_budget) lives in core/one_mover.hpp (O-07 one engine).

// ---- B1e: the K/V flows (the logic that the CUDA glue calls; host-tested here, not copied into the test) ---------------------------------
// Room for a K/V of `pos` positions: the need by the core rule (what the K/V gave back and the free memory above the floor count first), then reclaim.
//   missing_chunks(pos) -> int64_t   chunks that the K/V still has to map
//   reclaim_fn(need) -> int64_t      the glue evicts the coldest experts (chunks gained); it also drops the graphs and writes the log line
template <class MissingF, class ReclaimF>
bool kv_make_room(bool pool_active, uint64_t gran, bool have_mem, uint64_t vfree, int64_t donated, int pos, MissingF&& missing_chunks, ReclaimF&& reclaim_fn) {
    if (!pool_active) return true;
    if (gran == 0) return false;
    const int64_t need = strata_kv_pool_need_chunks(missing_chunks(pos), (long long)donated, have_mem ? (unsigned long long)vfree : 0ull, STRATA_KV_POOL_FLOOR_DFLT, gran);
    if (need <= 0) return true;
    return reclaim_fn(need) >= need;
}
// Growth without a copy (kv_vmm_grow): the target new_cap; when the room is short, the tight size (needed_pos rounded up to 256) if it is above old_cap and
// below the target. When even that does not map, spill_fn() (the tail goes to host RAM) gives the result.
//   make_room(pos) -> bool, map_all(pos) -> bool, publish(cap), spill_fn() -> bool
template <class RoomF, class MapF, class PublishF, class SpillF>
bool kv_grow(int old_cap, int new_cap, int needed_pos, int max_ctx, RoomF&& make_room, MapF&& map_all, PublishF&& publish, SpillF&& spill_fn, int* out_target = nullptr) {
    int target = new_cap;
    const int tight = std::min(max_ctx, ((needed_pos + 255) & ~255));
    if (!make_room(target)) {
        if (tight > old_cap && tight < target && make_room(tight)) target = tight;
    }
    if (!map_all(target)) {
        if (tight > old_cap && tight < target && map_all(tight)) target = tight;
        else return spill_fn();
    }
    publish(target);
    if (out_target) *out_target = target;
    return true;
}
// STRATA_ONE_KV_PREALLOC=1 (old STRATA_INK_KV_PREALLOC=1; d5026839f + 52954a6a0 kv_prealloc_all): map the whole max_ctx at start-up; false: does not fit.
template <class RoomF, class MapF, class PublishF>
bool kv_prealloc(bool kv_vmm, int alloc_ctx, int max_ctx, RoomF&& make_room, MapF&& map_all, PublishF&& publish, bool* did_map = nullptr) {
    if (did_map) *did_map = false;
    if (!kv_vmm || alloc_ctx >= max_ctx) return kv_vmm;
    if (!make_room(max_ctx) || !map_all(max_ctx)) return false;
    publish(max_ctx);
    if (did_map) *did_map = true;
    return true;
}
// A context ended: unmap the chunks above `target` of every global buffer and hand them to donate(h). buf(v, b) gives the buffer (members r, bpp) or nullptr
// (a visit without a global K/V). Returns the chunks given back. Needs the card idle (the glue syncs before).
template <class BufF, class DonateF>
int64_t kv_trim_unmap(int target, uint64_t gran, int n_visits, int nbuf, BufF&& buf, DonateF&& donate) {
    int64_t returned = 0;
    for (int v = 0; v < n_visits; ++v)
        for (int b = 0; b < nbuf; ++b) {
            auto* x = buf(v, b);
            if (!x) continue;
            const int64_t keep_c = kv_vmm_chunks_for(target, x->bpp, gran);
            for (int64_t c = x->r.chunks() - 1; c >= keep_c; --c) {
                const auto h = x->r.unmap(c);
                if (h != 0) { donate(h); ++returned; }
            }
        }
    return returned;
}

}  // namespace strata::ink::poolad
