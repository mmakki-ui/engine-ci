// ds4_one_pool.hpp - B1c / MOVER-DS: the DeepSeek adapter of the elastic pool and mover of the ONE ENGINE core.
// The core is one/core/one_vmm_pool.hpp (VmmPool, PoolSlot, PoolConfig, HeatLayout), one/core/one_mover.hpp (Dims, heat_layout, KvStream,
// KvShape, kv_bytes, chunks_for, Mover, make_slots, init_pool, feed_routing, grow_for_kv, return_to_pool, take_fn), one/core/one_place.hpp
// (one_pool_start) and one/core/one_kv.hpp (strata_kv_pool_*). This file holds only the DeepSeek DATA, slot-major layout, and call glue:
// no switch parser, no pool logic, no mover logic, no KV rule of its own, no model name in the core.
// Switches (rows in one_place.hpp, text read through the one reader strata::one::env::one; no raw getenv):
//   STRATA_ONE_PLACE_POOL=elastic|off   unset or empty = the parent path (every card buffer is one dalloc). A bad value: exit 2.
//   STRATA_ONE_PLACE_POOL_MIN_MIB=N     floor of the mapped experts, 256..32768. A bad value: exit 2, also when the pool is off.
// The model hooks are in ds4_model.cu (region "one/B1c": el_decide, el_prepare, el_kv_ensure, el_return, KV allocation, borrow switch). They call the
// class Elastic below: the layout of the card expert set in the pool, the KV arrays as VmmRange, the grow and return calls. All of its rules are host
// code and are tested on the desk (x5/B1c/pool_adapter_test.cpp, modes layout, kv, evict). The CUDA calls (copies, tables) stay in ds4_model.cu.
// Build without the hooks (-DDS4_ONE_POOL_MODEL_HOOKS=0): "elastic" stops with exit 2 and one [one-fault] line, never a silent parent run.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <utility>
#include <vector>
#include "strata/core/kv_grow_rules.hpp"
#include "../one/core/one_env.hpp"
#include "../one/core/one_mover.hpp"
#include "../one/core/one_place.hpp"
#include "../one/core/one_kv.hpp"
#include "../one/core/one_vmm_pool.hpp"
#include "ds4_one_rows.hpp"   // U-ADAPT-DS4: pair.pool.min_mib
namespace ds4_one_pool {

#ifndef DS4_ONE_POOL_MODEL_HOOKS
#define DS4_ONE_POOL_MODEL_HOOKS 1   // 1: ds4_model.cu has the VmmRange hooks (region one/B1c). 0: test build of the old stop rule
#endif

// DATA of this model: the default floor of the mapped experts is the row pair.pool.min_mib of the pair file (U-ADAPT-DS4; CARRIED: the upstream value of the first model,
// 52954a6a0 env_min_expert_bytes; unverified for DeepSeek).
inline long long default_min_mib() { return ds4_one_rows::rowi("pair.pool.min_mib"); }

// The result of the start call. mode is one of ONE_POOL_*; min_keep_bytes is set only for ONE_POOL_ELASTIC.
struct Start { int mode = ONE_POOL_PARENT; unsigned long long min_keep_bytes = 0; };

// The start call with explicit texts (the test calls it too). vmm_ok = strata::core::vmm_available().
inline Start start_with(const char* mode_txt, const char* min_txt, int slots, int vmm_ok) {
    Start s;
    s.mode = one_pool_start(mode_txt, min_txt, slots, vmm_ok, default_min_mib(), &s.min_keep_bytes);
    return s;
}

// The state of the start call. apply() writes it once; the model hooks read it (mode and min_keep_bytes: the floor goes into PoolConfig, init_pool).
inline Start& start_state() { static Start s; return s; }
// True when the model must build the pool: mode elastic, one slot, virtual memory, hooks built.
inline bool elastic_on() { return DS4_ONE_POOL_MODEL_HOOKS && start_state().mode == ONE_POOL_ELASTIC; }
// The model cannot use the pool on this load (more than one card, no GGUF experts ...): one line, then the parent placement. Called before any allocation.
inline void fall_back(const char* why) {
    std::fprintf(stderr, "[one] STRATA_ONE_PLACE_POOL=elastic: %s: parent placement\n", why);
    start_state().mode = ONE_POOL_PARENT;
    start_state().min_keep_bytes = 0;
}

// The no-virtual-memory fall back, said at load (the model calls it after it set the device).
inline bool vmm_ready() {
    if (strata::core::vmm_available()) return true;
    fall_back("no virtual memory on this card");
    return false;
}

// The one call of ds4_main.cpp (after the hub). slots = --parallel (the pool is for ONE slot, one_pool_slots_ok).
// Returns true. A bad switch value: exit 2 in one_pool_start. "elastic" without the model hooks: exit 2 here.
inline bool apply(int slots) {
    // vmm_ok is 1 here: strata::core::vmm_available() makes a CUDA context on the current device, which is not the engine's device yet and which the
    // parent path (switch unset) must not get. The model asks it at load (el_decide: after cudaSetDevice) and falls back with the NO_VMM line.
    const Start s = start_with(strata::one::env::one("STRATA_ONE_PLACE_POOL"), strata::one::env::one("STRATA_ONE_PLACE_POOL_MIN_MIB"), slots, 1);
    start_state() = s;   // finding 2 of the review: mode and min_keep_bytes are kept for the model (they were dropped before)
    if (s.mode == ONE_POOL_NO_VMM) {
        std::fprintf(stderr, "[one] STRATA_ONE_PLACE_POOL=elastic: no virtual memory on this card: parent placement\n");
        return true;
    }
    if (s.mode == ONE_POOL_NO_SLOTS) {
        std::fprintf(stderr, "[one] STRATA_ONE_PLACE_POOL=elastic: %d slots, the pool is for one slot: parent placement\n", slots);
        return true;
    }
    if (s.mode == ONE_POOL_ELASTIC && !DS4_ONE_POOL_MODEL_HOOKS)
        strata::one::env::stop("STRATA_ONE_PLACE_POOL", "elastic needs the VmmRange allocation in ds4_model.cu (not built in this tree)");
    if (s.mode == ONE_POOL_ELASTIC)
        std::fprintf(stderr, "[one] STRATA_ONE_PLACE_POOL=elastic: floor of the mapped experts %llu MiB\n", s.min_keep_bytes >> 20);
    return true;
}

// HS-4 (hot swap): the model that unloads may have called fall_back, and that decision belongs to its load. The state goes back to its default and the start call runs
// again on the same switches, so the next load decides for itself (the same call as the start of ds4_main.cpp).
inline bool restart(int slots) {
    start_state() = Start();
    return apply(slots);
}

// ---- Core mover aliases (one/core/one_mover.hpp: DS-058 to DS-067 + make_slots, take_fn).
using strata::one::mover::Dims;
using strata::one::mover::heat_layout;
using strata::one::mover::KvStream;
using strata::one::mover::KvShape;
using strata::one::mover::kv_bytes;
using strata::one::mover::chunks_for;

// ---- the callbacks of the DeepSeek model (bridged to strata::one::mover::Mover via HookBridge below)
struct Hooks {
    std::function<void()> sync;                                                                  // wait for the card
    std::function<bool(uint64_t, uint64_t, uint32_t)> d2d_swap;                                  // hot expert <-> cold expert on the card
    std::function<void(const std::vector<int>&, const std::vector<std::pair<int, uint64_t>>&)> publish;   // evicted keys, moved keys: host copy + table
    std::function<bool(int, uint64_t, uint32_t)> h2d_reload;                                     // key, offset, bytes: host -> card
    std::function<void(const std::vector<std::pair<int, uint64_t>>&)> restore_publish;           // restored keys: table
};

using strata::one::mover::make_slots;
using strata::one::mover::init_pool;
using strata::one::mover::feed_routing;
using strata::one::mover::take_fn;

// Thin bridge adapting DeepSeek's Hooks to the core family port (strata_family::experts) and strata::one::mover::Mover.
struct HookBridge {
    const Hooks* h = nullptr;
    strata_family fam{};
    strata_fam_expert_row row{};
    strata::one::mover::Mover mv;

    explicit HookBridge(const Hooks& hooks) : h(&hooks) {
        std::memset(&fam, 0, sizeof(fam));
        row.key = 0;
        row.body_off = 0;
        row.body_bytes = 1;
        row.gu_code = 0;
        row.dn_code = 0;
        fam.self = this;
        fam.experts = &HookBridge::cb_experts;
        char why[128] = "";
        (void) mv.bind(&fam, why, sizeof(why));
    }
    HookBridge(const HookBridge&) = delete;
    HookBridge& operator=(const HookBridge&) = delete;

    static HookBridge* self(strata_family* f) { return static_cast<HookBridge*>(f->self); }
    static void cb_sync(strata_family* f) {
        const Hooks* h = self(f)->h;
        if (h != nullptr && h->sync) h->sync();
    }
    static int cb_d2d_swap(strata_family* f, uint64_t a, uint64_t b, uint32_t bytes) {
        const Hooks* h = self(f)->h;
        return (h != nullptr && h->d2d_swap && h->d2d_swap(a, b, bytes)) ? 1 : 0;
    }
    static int cb_h2d_reload(strata_family* f, int key, uint64_t off, uint32_t bytes) {
        const Hooks* h = self(f)->h;
        return (h != nullptr && h->h2d_reload && h->h2d_reload(key, off, bytes)) ? 1 : 0;
    }
    static void cb_publish(strata_family* f, const int* ev, int nev, const int* mk, const uint64_t* mo, int nm) {
        const Hooks* h = self(f)->h;
        if (h == nullptr || !h->publish) return;
        std::vector<int> e(ev, ev + nev);
        std::vector<std::pair<int, uint64_t>> m;
        m.reserve(static_cast<size_t>(nm));
        for (int i = 0; i < nm; ++i) m.emplace_back(mk[i], mo[i]);
        h->publish(e, m);
    }
    static void cb_restore_publish(strata_family* f, const int* k, const uint64_t* o, int n) {
        const Hooks* h = self(f)->h;
        if (h == nullptr || !h->restore_publish) return;
        std::vector<std::pair<int, uint64_t>> v;
        v.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) v.emplace_back(k[i], o[i]);
        h->restore_publish(v);
    }
    static const strata_fam_expert_row* cb_experts(strata_family* f, int* n, strata_fam_expert_copy* c) {
        HookBridge* b = self(f);
        if (c != nullptr) {
            c->sync = &HookBridge::cb_sync;
            c->d2d_swap = (b->h != nullptr && b->h->d2d_swap) ? &HookBridge::cb_d2d_swap : nullptr;
            c->h2d_reload = &HookBridge::cb_h2d_reload;
            c->publish = &HookBridge::cb_publish;
            c->restore_publish = &HookBridge::cb_restore_publish;
        }
        if (n != nullptr) *n = 1;
        return &b->row;
    }
};

// ======================================================================================================================================
// The DeepSeek pool in the model (UB-T1). Host code only; ds4_model.cu gives the CUDA calls as lambdas.
//
// Layout of the card expert set: SLOT-MAJOR. A "row" holds slot s of every pool layer; row s starts at s * step; the part of layer p in a row
// starts at row_off(p). This is the form of the tail region in ds4_model.cu (sat(): xbase + slot * xstep), so no address code changes: the cold
// tail of the range is the coldest slot of EVERY layer (slot 0 = the hottest expert of the profile). Reclaiming the tail takes a suffix of slots
// from each layer: the slots that stay are a prefix [0, keep), so the layer's n_slots, pv_n and n_vram simply become keep (the form of a layer
// that had a smaller VRAM share from the start). The expert cache (spare and recent slots) is off for pool layers: its slot rotation would move an
// expert between slots under the pool. d2d_swap is not used (it answers false: the core evicts, it does not swap): inside a layer the pack order
// already puts the coldest expert last.
// A swap code (gu_code) is the pool layer's number: the core swaps only between slots of one layer (a slot index is relative to its layer).
// Data of this model, no record: unverified for DeepSeek (the values come from upstream rows of the first model).
constexpr int64_t kKvStartTokens = 4096;    // positions mapped at load (one_kv.hpp: "the KV starts small"; upstream kv-grow: 16384 cells)
constexpr int64_t kKvStepTokens  = 4096;    // one grow maps whole steps of this many positions (kv_grow_target)

struct LayerPlan {
    int      layer = 0;            // index in the model's layer list
    int      n_exp = 0;
    int      n_slots = 0;          // card slots of this layer at the start
    uint64_t unit = 0;             // bytes of one slot (the expert blob)
    uint64_t row_off = 0;          // start of this layer's part in a row
    std::vector<int> order;        // order[s] = the expert in slot s (hottest first); size n_slots
    std::vector<int> slot_of;      // slot_of[e] = the slot of expert e, -1: none (made by plan_layout)
};
struct Layout {
    std::vector<LayerPlan> plans;
    uint64_t step = 0;             // bytes of one row
    int      rows = 0;             // the most slots of any layer
    uint64_t total = 0;            // rows * step
    uint64_t init_bytes = 0;       // the highest used byte + 1
    int      n_exp = 0;            // experts of every pool layer (equal: the key is plan * n_exp + expert)
};
// plans: layer, n_exp, n_slots, unit and order filled; row_off, step, rows, total, init_bytes are made here. align: the part of a layer in a row (256).
// The plans are sorted by n_slots, most first (stable): the layers with fewer slots come last in each row, so the holes of the last rows lie behind the
// used bytes and are not mapped (init_bytes = the highest used byte). The plan number is the place in the sorted list.
inline Layout plan_layout(std::vector<LayerPlan> plans, uint64_t align) {
    Layout L;
    const uint64_t a = align > 0 ? align : 1;
    std::stable_sort(plans.begin(), plans.end(), [](const LayerPlan& x, const LayerPlan& y) { return x.n_slots > y.n_slots; });
    uint64_t off = 0;
    for (LayerPlan& p : plans) {
        p.slot_of.assign((size_t) std::max(0, p.n_exp), -1);
        for (int s = 0; s < p.n_slots && s < (int) p.order.size(); ++s)
            if (p.order[(size_t) s] >= 0 && p.order[(size_t) s] < p.n_exp) p.slot_of[(size_t) p.order[(size_t) s]] = s;
        p.row_off = off;
        off += (p.unit + a - 1) / a * a;
        L.rows = std::max(L.rows, p.n_slots);
        if (L.n_exp == 0) L.n_exp = p.n_exp;
    }
    L.step = off;
    L.total = (uint64_t) L.rows * L.step;
    for (const LayerPlan& p : plans)
        if (p.n_slots > 0) L.init_bytes = std::max(L.init_bytes, (uint64_t) (p.n_slots - 1) * L.step + p.row_off + p.unit);
    L.plans = std::move(plans);
    return L;
}
inline uint64_t slot_off(const Layout& L, int plan, int slot) { return (uint64_t) slot * L.step + L.plans[(size_t) plan].row_off; }
// The slots of a plan that lie wholly below `cut_off` bytes: the prefix that stays on the card.
inline int keep_slots(const Layout& L, int plan, uint64_t cut_off) {
    const LayerPlan& p = L.plans[(size_t) plan];
    if (L.step == 0 || cut_off < p.row_off + p.unit) return 0;
    return (int) std::min<uint64_t>((uint64_t) p.n_slots, (cut_off - p.row_off - p.unit) / L.step + 1);
}
inline int key_of(const Layout& L, int plan, int expert) { return plan * L.n_exp + expert; }
inline int plan_of_key(const Layout& L, int key) { return L.n_exp > 0 ? key / L.n_exp : -1; }
inline int expert_of_key(const Layout& L, int key) { return L.n_exp > 0 ? key % L.n_exp : -1; }
// The slot of `expert` in plan `plan` (-1: it has none).
inline int slot_of_expert(const Layout& L, int plan, int expert) {
    const LayerPlan& p = L.plans[(size_t) plan];
    return expert >= 0 && (size_t) expert < p.slot_of.size() ? p.slot_of[(size_t) expert] : -1;
}
// The slots for the pool core (ascending offsets: row by row). Key = plan * n_exp + expert; gu_code, dn_code = the plan number (two bytes).
inline std::vector<strata::one::PoolSlot> pool_slots(const Layout& L) {
    std::vector<strata::one::PoolSlot> v;
    for (int s = 0; s < L.rows; ++s)
        for (size_t pi = 0; pi < L.plans.size(); ++pi) {
            const LayerPlan& p = L.plans[pi];
            if (s >= p.n_slots) continue;
            strata::one::PoolSlot ps;
            ps.key = key_of(L, (int) pi, p.order[(size_t) s]);
            ps.body_off = slot_off(L, (int) pi, s);
            ps.body_bytes = (uint32_t) p.unit;
            ps.gu_code = (uint8_t) (pi & 0xFF);
            ps.dn_code = (uint8_t) ((pi >> 8) & 0xFF);
            ps.resident = false;
            v.push_back(ps);
        }
    return v;
}

// One KV array (the compressed KV or the index keys of one source): an address range for cap_rows rows whose first chunks are mapped. The base never moves.
struct KvArr {
    strata::core::VmmRange range;
    int64_t  ratio = 1;
    uint64_t row_bytes = 0;
    int64_t  cap_rows = 0;
    int64_t  mapped_chunks = 0;          // a prefix of the range
    uint8_t* base() const { return range.base(); }
};

class Elastic {
public:
    strata::one::VmmPool pool;
    Layout lay;
    std::vector<std::unique_ptr<KvArr>> kv;
    int64_t max_context = 0;
    int64_t start_tokens = kKvStartTokens, step_tokens = kKvStepTokens;
    std::function<void(uint8_t*, uint64_t)> zero;   // zero a newly mapped KV part (the driver does not promise zero memory; the parent's dalloc zeroed)
    int64_t chunks_to_kv = 0, chunks_back = 0, grows = 0, returns = 0;

    // ---- which experts are on the card now. cur_slots[p] = the slots of plan p on the card (a prefix); res[p][s] = slot s holds its expert on the card.
    // The model gives the keys that the pool evicted or restored; these two calls say which (plan, expert, slot) to change and the new prefix.
    struct SlotRef { int plan = 0, expert = 0, slot = 0; uint64_t off = 0; bool demote = false; };
    std::vector<int> cur_slots;
    std::vector<std::vector<char>> res;
    void state_init() {
        cur_slots.clear();
        res.clear();
        for (const LayerPlan& p : lay.plans) { cur_slots.push_back(p.n_slots); res.emplace_back((size_t) std::max(0, p.n_slots), (char) 1); }
    }
    int prefix(int plan) const {
        const std::vector<char>& r = res[(size_t) plan];
        int n = 0;
        while (n < (int) r.size() && r[(size_t) n]) ++n;
        return n;
    }
    std::vector<SlotRef> on_evict(const std::vector<int>& keys) {
        std::vector<SlotRef> out;
        for (int key : keys) {
            const int pi = plan_of_key(lay, key), e = expert_of_key(lay, key);
            if (pi < 0 || (size_t) pi >= lay.plans.size()) continue;
            const int s = slot_of_expert(lay, pi, e);
            if (s < 0 || !res[(size_t) pi][(size_t) s]) continue;
            res[(size_t) pi][(size_t) s] = 0;
            SlotRef r; r.plan = pi; r.expert = e; r.slot = s; r.off = slot_off(lay, pi, s);
            out.push_back(r);
        }
        for (size_t pi = 0; pi < lay.plans.size(); ++pi) cur_slots[pi] = prefix((int) pi);
        return out;
    }
    // restored: (key, offset) as the pool gives them. A slot past a hole (a reload that failed) cannot join the prefix: demote = true, the model sends it to the CPU lane.
    std::vector<SlotRef> on_restore(const std::vector<std::pair<int, uint64_t>>& restored) {
        std::vector<SlotRef> out;
        for (const auto& kv_ : restored) {
            const int pi = plan_of_key(lay, kv_.first), e = expert_of_key(lay, kv_.first);
            if (pi < 0 || (size_t) pi >= lay.plans.size()) continue;
            const int s = slot_of_expert(lay, pi, e);
            if (s < 0 || res[(size_t) pi][(size_t) s]) continue;
            res[(size_t) pi][(size_t) s] = 1;
            SlotRef r; r.plan = pi; r.expert = e; r.slot = s; r.off = kv_.second;
            out.push_back(r);
        }
        for (size_t pi = 0; pi < lay.plans.size(); ++pi) cur_slots[pi] = prefix((int) pi);
        for (SlotRef& r : out)
            if (r.slot >= cur_slots[(size_t) r.plan]) { r.demote = true; res[(size_t) r.plan][(size_t) r.slot] = 0; }
        return out;
    }

    uint64_t gran() const { return strata::core::vmm_granularity(); }
    // rows of an array for `tokens` positions (ds4_model.cu: cap = ceil(tokens / ratio) + 1)
    static int64_t rows_for(const KvArr& a, int64_t tokens) {
        const int64_t r = a.ratio > 0 ? a.ratio : 1;
        const int64_t t = tokens > 0 ? tokens : 0;
        return std::min<int64_t>((t + r - 1) / r + 1, a.cap_rows);
    }
    int64_t chunks_target(const KvArr& a, int64_t tokens) const {
        const uint64_t g = gran();
        if (g == 0) return 0;
        const uint64_t bytes = (uint64_t) rows_for(a, tokens) * a.row_bytes;
        return std::min<int64_t>((int64_t) ((bytes + g - 1) / g), a.range.chunks());
    }
    // A new KV array: reserve, map the first rows from the driver, zero them. Returns the base (nullptr: no memory).
    uint8_t* kv_add(int64_t ratio, uint64_t row_bytes, int64_t cap_rows) {
        auto a = std::make_unique<KvArr>();
        a->ratio = ratio; a->row_bytes = row_bytes; a->cap_rows = cap_rows;
        if (cap_rows <= 0 || row_bytes == 0 || !a->range.reserve((uint64_t) cap_rows * row_bytes)) return nullptr;
        const int64_t c = chunks_target(*a, start_tokens);
        if (c > 0 && !a->range.map_range(0, c, [] { return strata::core::VmmChunk(0); })) return nullptr;
        a->mapped_chunks = c;
        if (zero && c > 0) zero(a->base(), (uint64_t) c * gran());
        uint8_t* b = a->base();
        kv.push_back(std::move(a));
        return b;
    }
    uint64_t kv_mapped_bytes() const { uint64_t n = 0; for (const auto& a : kv) n += (uint64_t) a->mapped_chunks * gran(); return n; }
    // Chunks still missing for `tokens` positions (all arrays).
    int64_t kv_missing(int64_t tokens) const {
        int64_t m = 0;
        for (const auto& a : kv) m += std::max<int64_t>(0, chunks_target(*a, tokens) - a->mapped_chunks);
        return m;
    }
    bool covers(int64_t tokens) const { return kv_missing(tokens) == 0; }
    // Map every array up to `tokens` positions, donated chunks first (take_fn), new ones from the driver after. false: not all mapped.
    bool kv_map(int64_t tokens) {
        bool ok = true;
        for (auto& a : kv) {
            const int64_t want = chunks_target(*a, tokens), old = a->mapped_chunks;
            if (want <= old) continue;
            a->range.map_range(old, want, take_fn(pool));
            while (a->mapped_chunks < a->range.chunks() && a->range.mapped(a->mapped_chunks)) ++a->mapped_chunks;
            if (zero && a->mapped_chunks > old) zero(a->base() + (uint64_t) old * gran(), (uint64_t) (a->mapped_chunks - old) * gran());
            if (a->mapped_chunks < want) ok = false;
        }
        return ok;
    }
    // The KV needs `tokens` positions. avail_bytes: the free memory of the card now; floor_bytes: what it keeps free. The pool gives the chunks that
    // the free room does not cover (grow_for_kv: one_kv.hpp rule). The target is rounded up to a step (kv_grow_target); when that does not fit, the
    // request alone is tried. false: the KV cannot be mapped (the caller stops the request with a message).
    bool ensure(int64_t tokens, unsigned long long avail_bytes, unsigned long long floor_bytes, const Hooks& h) {
        if (covers(tokens)) return true;
        const int64_t want = std::max<int64_t>(tokens, strata::core::kv_grow_target(tokens, step_tokens, max_context));
        // B1d (review finding 1 of B1c): the pool gives the chunks for the whole step, but the request is mapped FIRST in every array. A partial
        // map up to `want` in an early array can not take the chunks that a later array needs for `tokens`. The rest of the step is best effort.
        const int64_t missing = kv_missing(want);
        if (missing > 0) {
            const HookBridge bridge(h);
            chunks_to_kv += strata::one::mover::grow_for_kv(pool, bridge.mv, missing, avail_bytes, floor_bytes, false);
        }
        if (!kv_map(tokens)) return false;
        if (want > tokens) kv_map(want);
        ++grows;
        return true;
    }
    // A conversation ended (reset): every array goes back to its start size; the chunks go to the pool, which maps them behind its experts and reads
    // the experts back (return_to_pool). Returns the chunks that came back to the experts.
    int64_t give_back(const Hooks& h) {
        int64_t freed = 0;
        for (auto& a : kv) {
            const int64_t keep = chunks_target(*a, start_tokens);
            for (int64_t i = a->mapped_chunks - 1; i >= keep; --i) {
                const strata::core::VmmChunk c = a->range.unmap(i);
                if (c != 0) { pool.donate_chunk(c); ++freed; }
            }
            a->mapped_chunks = std::min(a->mapped_chunks, keep);
        }
        if (freed <= 0) return 0;
        const HookBridge bridge(h);
        const int64_t back = strata::one::mover::return_to_pool(pool, bridge.mv, freed, false);
        chunks_back += back;
        ++returns;
        return back;
    }
};

}  // namespace ds4_one_pool
