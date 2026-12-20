/* core/one_mover.hpp - one/core: the expert MOVER of the ONE ENGINE (step E2, unit MOVER, 10 Dec 2026). ASD-STE100. Header-only C++17, host code, no GPU call.
 * The mover is the one place where a model family gives card room to the KV and takes it back, and where a missed expert gets its route.
 * It holds no pool body, no heat rule, no store body, no router body and no stage ring body: it CALLS them (desk/qwen4/plan/e1/C8.md:75-80):
 *   VmmPool, ExpertHeat      core/one_vmm_pool.hpp   the card pool, the 2 MiB chunks, the heat score, evict, swap, regrow
 *   strata_kv_pool_*         core/one_kv.hpp         the KV room rules (how many chunks the pool must give)
 *   one_route                core/one_place.hpp      the cold expert route: LINK, STAGE or CPU; the data row max_stage (OnePairRates)
 *   one_stage::fixed_plan    core/one_stage_ring.hpp the stage slots (their count is the data row max_stage)
 *   ExpertStoreT::LayerGeo   core/one_store.hpp      the tier 2 rows of the loader; the store reads them with its own init call
 * Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 2 (row MOVER), section 6 (unit MOVER) and section 7 item 5.
 *
 * LIFTED (the lines keep their behavior; the old file is not edited in this unit): the pool adapter of the second engine,
 *   dsv41/ds4_one_pool.hpp:85-165 = Dims, heat_layout, KvStream, KvShape, kv_bytes, chunks_for, Hooks, make_slots, init_pool, feed_routing,
 *   grow_for_kv, return_to_pool, take_fn. The struct Hooks (5 std::function calls that each family filled) is replaced by the 5 device copy calls of the
 *   family port (core/one_family.hpp, call experts(), strata_fam_expert_copy): the port is the one place that a family gives them.
 *   A family needs no pool adapter of its own any more.
 *   ESC-Q-EXP first_fill: the copy of the bodies that the pool holds at the start (the pool marks them, the family copies them).
 * NEW (the two texts of C8 for this unit):
 *   C8.md:64 (K4-1) route_step, step_stage_slots, stage_plan: a missed expert is copied to the card inside a step only as far as the data row
 *     max_stage allows (core/one_place.hpp:546). max_stage = 0 = no copy inside a step (the Basalt rule). The router already honors the row; this
 *     file is the one call that the step uses, and it refuses a route that breaks the row.
 *   C8.md:69 (K4-6) tier2_geo: the tier 2 rows of the loader (file, offset, stride, bytes, place in the blob) go into the store as its own LayerGeo.
 *     It is a call of the store, not a new store.
 * NOT lifted: dsv41/ds4_one_pool.hpp:34-83 (the start switch: core/one_place.hpp one_pool_start is the one rule) and :167-end (the slot-major layout of
 *   the card expert set of that engine: it is model data and stays in the family).
 *
 * The slot rule of the pool (core/one_place.hpp one_pool_slots_ok_n, the data row pair.pool.slots_max) belongs to unit ADMIT and is not changed here. */
#ifndef STRATA_ONE_MOVER_HPP
#define STRATA_ONE_MOVER_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "one_family.hpp"      /* strata_family, strata_fam_expert_row, strata_fam_expert_copy: the port call experts() */
#include "one_kv.hpp"          /* strata_kv_pool_need_chunks */
#include "one_env.hpp"         /* route_dev::mode: the switch STRATA_ONE_ROUTE_DEV */
#include "one_place.hpp"       /* one_route, OneColdPick, OnePairRates, ONE_STAGE */
#include "one_stage_ring.hpp"  /* one_stage::Plan, one_stage::fixed_plan */
#include "one_vmm_pool.hpp"    /* strata::one::VmmPool, PoolSlot, PoolConfig, HeatLayout */

namespace strata::one::mover {

/* ---- lifted: the data of the heat layout. All numbers come from the family; none is written here. */
struct Dims { int n_layers = 0, n_experts = 0, top_k = 0; };
inline strata::one::HeatLayout heat_layout(const Dims& d) {
    strata::one::HeatLayout h;                 /* no looped core: loop_mult 1, core range empty */
    h.n_phys = d.n_layers; h.n_experts = d.n_experts; h.core_start = 0; h.core_end = 0; h.loop_mult = 1.0f;
    h.prior_pick_rate = d.n_experts > 0 ? (float) d.top_k / (float) d.n_experts : 0.0f;
    h.picks_per_token = (double) d.n_layers * (double) d.top_k;
    return h;
}

/* ---- lifted: the KV shape as data. A stream of a layer has ceil(tokens / ratio) + 1 rows. The pool is for one slot: no slot factor. */
struct KvStream { int64_t ratio; uint64_t row_bytes; };
struct KvShape { std::vector<KvStream> streams; uint64_t fixed_bytes = 0; };

inline uint64_t kv_bytes(const KvShape& k, int64_t tokens) {
    uint64_t b = k.fixed_bytes;
    for (const KvStream& s : k.streams) {
        const int64_t r = s.ratio > 0 ? s.ratio : 1;
        const int64_t t = tokens > 0 ? tokens : 0;   /* a negative count must not wrap to a huge unsigned value */
        b += (uint64_t) ((t + r - 1) / r + 1) * s.row_bytes;
    }
    return b;
}
inline int64_t chunks_for(uint64_t bytes, uint64_t gran) { return gran == 0 ? 0 : (int64_t) ((bytes + gran - 1) / gran); }

/* ---- the 5 device copy calls of the family port, bound to their family. Replaces the old struct Hooks. */
struct Mover {
    strata_family*               fam = nullptr;
    strata_fam_expert_copy       cp{};
    const strata_fam_expert_row* rows = nullptr;   /* the layout rows; the family owns them */
    int                          n_rows = 0;
    /* The card slot stage (one/opt/one_pxc) sets these two; NULL = no stage. Called BEFORE each publish and restore_publish with the keys that the family is
     * about to write (key = layer * experts of a layer + expert): the stage gives the staged entries of those layers their arena offsets back and frees
     * their slots. Then the family writes. So no table entry is left on a free slot (CORE-REDESIGN-14dec section 10.4 rule 7). */
    void (*stage_drop)(void* ctx, const int* keys, int n) = nullptr;
    void* stage_ctx = nullptr;

    bool bound() const { return fam != nullptr; }

    /* The port call experts(): the rows and the copy calls. 0 = bound. -1 = refused; why gets the name of the call or of the row field.
     * d2d_swap is optional (NULL = the pool evicts and never swaps). The other 4 calls are required. A row must have key >= 0, body_bytes > 0,
     * gu_code and dn_code in 0..255, and body_off in pack order (not falling): the pool reads the slots as a pack. */
    int bind(strata_family* f, char* why, size_t nwhy) {
        fam = nullptr; cp = strata_fam_expert_copy(); rows = nullptr; n_rows = 0;
        auto refuse = [&](const char* what, int row) {
            if (why != nullptr && nwhy > 0) {
                if (row >= 0) std::snprintf(why, nwhy, "%s of row %d", what, row);
                else std::snprintf(why, nwhy, "%s", what);
            }
            return -1;
        };
        if (f == nullptr || f->experts == nullptr) return refuse("experts", -1);
        strata_fam_expert_copy c = strata_fam_expert_copy();
        int n = 0;
        const strata_fam_expert_row* r = f->experts(f, &n, &c);
        if (r == nullptr || n <= 0) return refuse("experts", -1);
        if (c.sync == nullptr) return refuse("sync", -1);
        if (c.h2d_reload == nullptr) return refuse("h2d_reload", -1);
        if (c.publish == nullptr) return refuse("publish", -1);
        if (c.restore_publish == nullptr) return refuse("restore_publish", -1);
        for (int i = 0; i < n; ++i) {
            if (r[i].key < 0) return refuse("key", i);
            if (r[i].body_bytes == 0) return refuse("body_bytes", i);
            if (r[i].gu_code < 0 || r[i].gu_code > 255) return refuse("gu_code", i);
            if (r[i].dn_code < 0 || r[i].dn_code > 255) return refuse("dn_code", i);
            if (i > 0 && r[i].body_off < r[i - 1].body_off) return refuse("body_off", i);
        }
        fam = f; cp = c; rows = r; n_rows = n;
        return 0;
    }

    void sync() const { if (fam != nullptr) cp.sync(fam); }
    bool d2d_swap(uint64_t off_a, uint64_t off_b, uint32_t bytes) const { return fam != nullptr && cp.d2d_swap != nullptr && cp.d2d_swap(fam, off_a, off_b, bytes) != 0; }
    bool h2d_reload(int key, uint64_t off, uint32_t bytes) const { return fam != nullptr && cp.h2d_reload(fam, key, off, bytes) != 0; }
    void publish(const std::vector<int>& evicted, const std::vector<std::pair<int, uint64_t>>& moved) const {
        if (fam == nullptr) return;
        std::vector<int> mk; std::vector<uint64_t> mo;
        mk.reserve(moved.size()); mo.reserve(moved.size());
        for (const auto& p : moved) { mk.push_back(p.first); mo.push_back(p.second); }
        if (stage_drop != nullptr) { stage_drop(stage_ctx, evicted.data(), (int) evicted.size()); stage_drop(stage_ctx, mk.data(), (int) mk.size()); }
        cp.publish(fam, evicted.data(), (int) evicted.size(), mk.data(), mo.data(), (int) moved.size());
    }
    void restore_publish(const std::vector<std::pair<int, uint64_t>>& restored) const {
        if (fam == nullptr) return;
        std::vector<int> k; std::vector<uint64_t> o;
        k.reserve(restored.size()); o.reserve(restored.size());
        for (const auto& p : restored) { k.push_back(p.first); o.push_back(p.second); }
        if (stage_drop != nullptr) stage_drop(stage_ctx, k.data(), (int) k.size());
        cp.restore_publish(fam, k.data(), o.data(), (int) restored.size());
    }
};

/* ---- lifted: the pool slots of the card expert set, in pack order (hottest first = data of the profile). body_of(key) = bytes of the packed expert. */
template <class BodyFn, class GuFn, class DnFn>
std::vector<strata::one::PoolSlot> make_slots(const std::vector<int>& order, BodyFn body_of, GuFn gu_code, DnFn dn_code, uint64_t align) {
    std::vector<strata::one::PoolSlot> v;
    v.reserve(order.size());
    uint64_t off = 0;
    const uint64_t a = align > 0 ? align : 1;
    for (int key : order) {
        strata::one::PoolSlot s;
        s.key = key;
        s.body_off = off;
        s.body_bytes = (uint32_t) body_of(key);
        s.gu_code = (uint8_t) gu_code(key);
        s.dn_code = (uint8_t) dn_code(key);
        s.resident = false;
        v.push_back(s);
        off += (s.body_bytes + a - 1) / a * a;
    }
    return v;
}

/* The pool slots from the layout rows of the family port (the rows that bind() checked). */
inline std::vector<strata::one::PoolSlot> slots_from_rows(const Mover& m) {
    std::vector<strata::one::PoolSlot> v;
    v.reserve((size_t) (m.n_rows > 0 ? m.n_rows : 0));
    for (int i = 0; i < m.n_rows; ++i) {
        strata::one::PoolSlot s;
        s.key = m.rows[i].key;
        s.body_off = m.rows[i].body_off;
        s.body_bytes = m.rows[i].body_bytes;
        s.gu_code = (uint8_t) m.rows[i].gu_code;
        s.dn_code = (uint8_t) m.rows[i].dn_code;
        s.resident = false;
        v.push_back(s);
    }
    return v;
}

/* ---- lifted: builds the pool. total_bytes = the packed expert set, init_bytes = what the card holds at the start. */
inline bool init_pool(strata::one::VmmPool& pool, const Dims& d, const std::vector<strata::one::PoolSlot>& ordered, uint64_t total_bytes,
                      uint64_t init_bytes, unsigned long long min_keep_bytes, const float* prior = nullptr) {
    strata::one::PoolConfig cfg; cfg.min_keep_bytes = min_keep_bytes;   /* the floor of the start call goes into the pool */
    if (!pool.init_vmm(total_bytes, init_bytes, ordered, cfg)) return false;
    std::vector<uint16_t> none;               /* empty order: every prior 0.5 (the pack order is already the hot order); prior: one value for each key */
    pool.heat().init(heat_layout(d), none, prior);
    return true;
}
/* The same, with the slots from the layout rows of the family port. */
inline bool init_pool(strata::one::VmmPool& pool, const Mover& m, const Dims& d, uint64_t total_bytes, uint64_t init_bytes,
                      unsigned long long min_keep_bytes, const float* prior = nullptr) {
    if (!m.bound()) return false;
    return init_pool(pool, d, slots_from_rows(m), total_bytes, init_bytes, min_keep_bytes, prior);
}
/* ---- the first fill (ruling ESC-Q-EXP section 3). init_vmm marks each body that the first mapping holds as resident and copies no byte. This call
 * copies them with the calls of the family port: h2d_reload for each resident slot in pack order, one sync, then restore_publish ONE time with all
 * of them, and one sync. Returns the count of the bodies. -1: the reload of one body failed; *bad_key gets its key and restore_publish is not called
 * (the caller stops: the pool says resident and the card holds no bytes). */
inline int64_t first_fill(const strata::one::VmmPool& pool, const Mover& m, int* bad_key) {
    if (!m.bound()) return 0;
    std::vector<std::pair<int, uint64_t>> done;
    for (const strata::one::PoolSlot& s : pool.slots()) {
        if (!s.resident) continue;
        if (!m.h2d_reload(s.key, s.body_off, s.body_bytes)) { if (bad_key != nullptr) *bad_key = s.key; return -1; }
        done.emplace_back(s.key, s.body_off);
    }
    m.sync();
    if (!done.empty()) { m.restore_publish(done); m.sync(); }
    return (int64_t) done.size();
}
/* ---- lifted: one routing step. The routed keys of one decode token go to the heat tracker (a prefill chunk, batch_m >= 16, changes nothing). */
inline void feed_routing(strata::one::VmmPool& pool, const int32_t* routed_keys, int count, int batch_m) { pool.heat().record_step(routed_keys, count, batch_m); }

/* ---- the one reclaim: the pool unmaps n chunks of its tail into its donor list (never below its floor). The copy calls come from the family port.
 * No rule here: the callers say how many chunks (the room rule of one_kv.hpp runs one time, in the caller). Returns the chunks that the pool unmapped. */
inline int64_t reclaim_n(strata::one::VmmPool& pool, const Mover& m, int64_t n, bool release_to_os) {
    if (!m.bound() || n <= 0) return 0;
    return pool.reclaim_chunks(n, release_to_os,
                               [&m] { m.sync(); },
                               [&m](uint64_t a, uint64_t b, uint32_t k) { return m.d2d_swap(a, b, k); },
                               [&m](const std::vector<int>& ev, const std::vector<std::pair<int, uint64_t>>& mv) { m.publish(ev, mv); });
}
/* ---- lifted: the KV needs `missing` chunks. The rule of one_kv.hpp (donated chunks and the free room above the floor count first) gives the chunks
 * the pool must give; the pool unmaps them (never below its floor). Returns the chunks that the pool unmapped.
 * This is the form of the DeepSeek KV ranges (the old body, identity in MOVER.sh): the chunks stay in the donor list of the EXPERT pool and the KV
 * range takes them with take_fn. The Qwen4 family adapter does NOT call it: the session memory (one_session_mem.hpp mem_grow) already applies the
 * rule, so the adapter calls give_to_kv (below) as the reclaim call of mem_grow. A second rule here would make the grow come out short (review B3). */
inline int64_t grow_for_kv(strata::one::VmmPool& pool, const Mover& m, int64_t missing_chunks, unsigned long long avail_bytes, unsigned long long floor_bytes,
                           bool release_to_os) {
    if (!m.bound()) return 0;
    const int64_t need = strata_kv_pool_need_chunks(missing_chunks, (long long) pool.donated_chunk_count(), avail_bytes, floor_bytes, pool.granularity());
    return reclaim_n(pool, m, need, release_to_os);
}
/* ---- lifted: the conversation ended: the KV is back at its start size; the pool takes chunks back and reloads the experts. */
inline int64_t return_to_pool(strata::one::VmmPool& pool, const Mover& m, int64_t add_chunks, bool allow_os_alloc) {
    if (!m.bound()) return 0;
    return pool.regrow_chunks(add_chunks, allow_os_alloc,
                              [&m](int key, uint64_t off, uint32_t n) { return m.h2d_reload(key, off, n); },
                              [&m] { m.sync(); },
                              [&m](const std::vector<std::pair<int, uint64_t>>& v) { m.restore_publish(v); });
}
/* Promote as many chunks back to the pool as fit inside (free_b - reserve_b), up to max_chunks (0 = all that fit).
 * allow_os_alloc = false: donated KV chunks only; true: map OS chunks up to total_chunks - mapped_chunks. */
inline int64_t promote_to_budget(strata::one::VmmPool& pool, const Mover& m, uint64_t free_b, uint64_t reserve_b,
                                 int64_t max_chunks, bool allow_os_alloc = false) {
    if (!m.bound() || pool.granularity() == 0) return 0;
    if (!allow_os_alloc && pool.donated_chunk_count() == 0) return 0;
    const uint64_t avail = free_b > reserve_b ? free_b - reserve_b : 0;
    int64_t n = (int64_t) (avail / pool.granularity());
    if (max_chunks > 0 && n > max_chunks) n = max_chunks;
    return n > 0 ? return_to_pool(pool, m, n, allow_os_alloc) : 0;
}
/* ---- lifted: the take of VmmRange::map_range for the KV range: the chunk that the pool donated (0 = none). */
inline std::function<strata::core::VmmChunk()> take_fn(strata::one::VmmPool& pool) { return [&pool] { return pool.take_donated_chunk(); }; }

/* ---- the seam of the session memory (review E2-WAVE23-r0-opus.md B3). Two calls; neither one holds a rule.
 * give_to_kv is the reclaim call of mem_grow (core/one_session_mem.hpp): mem_grow applied strata_kv_pool_need_chunks and asks for n chunks. The pool
 * gives n chunks, and they go to the donor list of the KV pool kv (mem_grow maps them from there). Returns the chunks that kv got. */
inline int64_t give_to_kv(strata::one::VmmPool& pool, strata::one::VmmPool& kv, const Mover& m, int64_t n) {
    if (!m.bound() || n <= 0) return 0;
    const int64_t got = reclaim_n(pool, m, n, false);
    int64_t moved = 0;
    for (; moved < got; ++moved) {
        const strata::core::VmmChunk h = pool.take_donated_chunk();
        if (h == 0) break;
        kv.donate_chunk(h);
    }
    return moved;
}
/* After mem_shrink with release_to_os = false: the chunks in the donor list of kv go back to the donor list of the pool. return_to_pool then maps
 * them behind the experts. Returns the chunks that moved. */
inline int64_t take_from_kv(strata::one::VmmPool& pool, strata::one::VmmPool& kv) {
    int64_t n = 0;
    for (strata::core::VmmChunk h = kv.take_donated_chunk(); h != 0; h = kv.take_donated_chunk()) { pool.donate_chunk(h); ++n; }
    return n;
}

/* ---- C8.md:64 (K4-1): a missed expert and the copy inside a step.
 * route_step is the one call of a step for the route of the cold experts. It calls the core router (one_route: LINK, STAGE or CPU) with the pair rates.
 * The count of STAGE experts is at most r->max_stage (the data row, core/one_place.hpp:546). A pair with max_stage = 0 copies no expert inside a step.
 * Returns 0 (the route is in out) or 2 (a bad input, or a route that breaks the row; the code of the router). */
inline int route_step(const OneColdPick* in, int n, int phase_rows, const OnePairRates* r, int* out) {
    const int rc = one_route(in, n, phase_rows, r, out);
    if (rc != 0) return rc;
    int staged = 0;
    for (int i = 0; i < n; ++i) staged += out[i] == ONE_STAGE ? 1 : 0;
    return staged <= r->max_stage ? 0 : 2;
}
/* The stage slots of a step: the data row max_stage (0 when there are no rates). */
inline int step_stage_slots(const OnePairRates* r) { return r != nullptr && r->max_stage > 0 ? r->max_stage : 0; }
/* The stage plan of the card (the core stage ring): max_stage slots of the largest blob (padded to 256), and not below floor_bytes. */
inline one_stage::Plan stage_plan(const OnePairRates* r, size_t max_blob_bytes, size_t floor_bytes) {
    return one_stage::fixed_plan(step_stage_slots(r), max_blob_bytes, floor_bytes);
}

/* ---- C8.md:69 (K4-6): the tier 2 rows of the loader. Matrix r of expert e is read from file fd[r] at off[r] + e * stride[r], bytes[r] long, and
 * lands at tr[r] in the blob of the store slot. file_size[r] = 0: the size of the file is not known. */
struct Tier2Row {
    int      fd[3];
    uint64_t off[3], stride[3], bytes[3], tr[3];
    uint64_t blob;
    uint64_t file_size[3];
};
/* Checks the rows and writes them into *g, a LayerGeo of the core store (ExpertStoreT<Os, Io>::LayerGeo; the store takes it in its init call).
 * gap_min = the bytes that the store needs between two matrices of a blob for its aligned reads (the store gives it: kSlack).
 * 0 = done. -1 = a row is wrong: why names the row (for example "stride[1]"); *g is not changed. */
template <class Geo>
inline int tier2_geo(Geo* g, int n_exp, const Tier2Row& t, uint64_t gap_min, char* why, size_t nwhy) {
    auto refuse = [&](const char* what, int r) {
        if (why != nullptr && nwhy > 0) {
            if (r >= 0) std::snprintf(why, nwhy, "%s[%d]", what, r);
            else std::snprintf(why, nwhy, "%s", what);
        }
        return -1;
    };
    if (g == nullptr || n_exp <= 0) return refuse("n_exp", -1);
    if (t.blob == 0) return refuse("blob", -1);
    for (int r = 0; r < 3; ++r) {
        if (t.fd[r] < 0) return refuse("fd", r);
        if (t.bytes[r] == 0) return refuse("bytes", r);
        if (t.stride[r] < t.bytes[r]) return refuse("stride", r);
        if (t.tr[r] > t.blob || t.bytes[r] > t.blob - t.tr[r]) return refuse("tr", r);
        if (t.file_size[r] != 0 && t.off[r] + (uint64_t) (n_exp - 1) * t.stride[r] + t.bytes[r] > t.file_size[r]) return refuse("file_size", r);
    }
    for (int a = 0; a < 3; ++a)
        for (int b = a + 1; b < 3; ++b) {
            const int lo = t.tr[a] <= t.tr[b] ? a : b, hi = lo == a ? b : a;
            if (t.tr[hi] < t.tr[lo] + t.bytes[lo] + gap_min) return refuse("tr", hi);   /* overlaps, or lies too near, the matrix before it */
        }
    *g = Geo();
    g->n_exp = n_exp;
    for (int r = 0; r < 3; ++r) {
        g->file[r] = t.fd[r]; g->off[r] = t.off[r]; g->stride[r] = t.stride[r]; g->bytes[r] = t.bytes[r]; g->tr[r] = t.tr[r];
    }
    g->blob = t.blob;
    return 0;
}

/* ---- U-B3a-4h: generic reserve-fall & session-change orchestration (no GPU calls inside core; backend supplies callbacks). */
struct FallState {
    bool res_ready = false;
    bool active_ok = false;
    bool res_held_last = false;
    bool dyn = false;
    int res_n_last = 1;
    int64_t hiwater = 0;
    int64_t base = 0;
    int64_t reserve_b = 0;
    int64_t reserve_after_b = -1;
    int64_t t1stage_b = 0;
    double slot_mib = 0.0;
    double graph_cap_slots = 0.0;
};
struct FallCallbacks {
    std::function<double()> vfree_mib;
    std::function<int()> graph_count;
    std::function<int(int S_new)> prune_graphs;
    std::function<size_t()> lend_rings;
    std::function<size_t()> lent_bytes;
    std::function<int64_t(int64_t C_target)> shrink_kv;
    std::function<one_plan::ReserveState(int64_t reserve_b, int64_t c_tokens, int queue_depth)> build_state;
    std::function<void()> sync_device;
    std::function<void()> clear_graphs;
    std::function<void()> trim_graph_mem;
    std::function<void()> free_t1stage;
    std::function<void()> ensure_t1stage_freed;
    std::function<int()> n_slabs;
    std::function<bool(int i)> slab_demoted;
    std::function<bool(int i)> promote_slab;
    std::function<int(int n_new, int64_t c, int64_t lent_b)> ensure_rise;
    std::function<void(int n_new, int64_t c)> on_same_n;
};
struct FallResult {
    bool held = false;
    bool used_after = false;
    int pruned = 0;
    int done = 0;
    size_t lent_b = 0;
    int64_t kv_back_b = 0;
    int64_t plan_reserve_b = 0;
    int64_t lent_now_b = 0;
    one_plan::ReserveState rs_used{};
    one_plan::ReserveOut o2{};
    std::string trace_tail;
};
inline void release_runtime_memory(const FallCallbacks& cb) {
    if (cb.sync_device) cb.sync_device();
    if (cb.clear_graphs) cb.clear_graphs();
    if (cb.trim_graph_mem) cb.trim_graph_mem();
}
inline FallResult on_session_close_reserve(const FallState& s, const FallCallbacks& cb, int S_old, int S_new, int64_t C_new, int queue_depth) {
    FallResult out;
    if (!s.res_ready || !s.active_ok || !s.dyn) return out;
    one_plan::ReserveState rs = cb.build_state(s.reserve_b, C_new, queue_depth);
    if (S_new < S_old && s.slot_mib > 0.0 && s.graph_cap_slots > 0.0) {
        rs.graph_back_b = static_cast<int64_t>((std::min<double>(S_old, s.graph_cap_slots) - std::min<double>(S_new, s.graph_cap_slots)) * s.slot_mib * 1048576.0);
    }
    if (s.t1stage_b > 0) rs.t1stage_b = s.t1stage_b;
    const one_plan::ReserveOut o = one_plan::plan_reserve_fall(rs, S_old, S_new);
    out.held = o.held;
    if (o.held) return out;
    const double vf_before = cb.vfree_mib ? cb.vfree_mib() : -1.0;
    const int graphs_before = cb.graph_count ? cb.graph_count() : 0;
    if (o.prune_graphs && cb.prune_graphs) out.pruned = cb.prune_graphs(S_new);
    const double vf_pruned = cb.vfree_mib ? cb.vfree_mib() : -1.0;
    const int graphs_after = cb.graph_count ? cb.graph_count() : 0;
    if (S_new < S_old && cb.lend_rings) out.lent_b = cb.lend_rings();
    if (cb.shrink_kv) out.kv_back_b = cb.shrink_kv(std::max<int64_t>(C_new, s.base));
    const double vf_shrunk = cb.vfree_mib ? cb.vfree_mib() : -1.0;
    one_plan::ReserveState rs2 = cb.build_state(s.reserve_b, C_new, 0);
    if (s.t1stage_b > 0) rs2.t1stage_b = s.t1stage_b;
    bool used_after = false;
    one_plan::ReserveOut o2 = one_plan::fall_plan(rs2, s.reserve_after_b, S_new, &used_after);
    double vf_released = -1.0;
    {
        one_plan::ReserveState ru = rs2;
        ru.reserve_b = used_after ? s.reserve_after_b : rs2.reserve_b;
        if (one_plan::release_due(ru, o2)) {
            release_runtime_memory(cb);
            vf_released = cb.vfree_mib ? cb.vfree_mib() : -1.0;
            one_plan::ReserveState rs3 = cb.build_state(s.reserve_b, C_new, 0);
            if (s.t1stage_b > 0) rs3.t1stage_b = s.t1stage_b;
            bool used3 = false;
            const one_plan::ReserveOut o3 = one_plan::fall_plan(rs3, s.reserve_after_b, S_new, &used3);
            if (one_plan::more_promotes(o2, o3).n_promote > o2.n_promote) { o2 = o3; used_after = used3; rs2 = rs3; }
        }
    }
    int done = 0;
    const int nsl = cb.n_slabs ? cb.n_slabs() : 0;
    for (int i = nsl - 1; i >= 0 && done < o2.n_promote; --i) {
        if (!cb.slab_demoted || !cb.slab_demoted(i)) continue;
        if (o2.free_t1stage && done + 1 == o2.n_promote && cb.free_t1stage) cb.free_t1stage();
        if (!cb.promote_slab || !cb.promote_slab(i)) break;
        ++done;
    }
    if (o2.free_t1stage && cb.ensure_t1stage_freed) cb.ensure_t1stage_freed();
    out.done = done;
    out.used_after = used_after;
    out.plan_reserve_b = used_after ? s.reserve_after_b : rs2.reserve_b;
    out.rs_used = rs2;
    out.rs_used.reserve_b = out.plan_reserve_b;
    out.o2 = o2;
    out.lent_now_b = cb.lent_bytes ? static_cast<int64_t>(cb.lent_bytes()) : 0;
    out.trace_tail = one_plan::fall_trace_tail(vf_before, vf_pruned, vf_shrunk, vf_released, graphs_before, graphs_after, o2.free_t1stage ? 1 : 0);
    return out;
}
inline FallResult reserve_session_change(FallState& s, const FallCallbacks& cb, int n_now, int queue_depth) {
    FallResult r;
    if (!s.res_ready) { s.res_n_last = n_now; return r; }
    const int old = s.res_n_last;
    s.res_n_last = n_now;
    const int64_t c = one_plan::session_ctx(n_now, old, s.hiwater, s.base);
    if (n_now > old) {
        if (cb.ensure_rise) cb.ensure_rise(n_now, c, cb.lent_bytes ? static_cast<int64_t>(cb.lent_bytes()) : 0);
    } else if (n_now < old) {
        s.res_held_last = false;
        r = on_session_close_reserve(s, cb, old, n_now, c, queue_depth);
        s.res_held_last = r.held;
        if (s.res_held_last) s.res_n_last = old;
    } else if (cb.on_same_n) {
        cb.on_same_n(n_now, c);
    }
    return r;
}

}  // namespace strata::one::mover


/* ---- DEV-ROUTE (NL-2, unit devroute; folded here from core/one_route_dev.hpp by unit FIX-16B: the mover is the one place where an expert gets its route).
 * Says whether a layer can build its expert groups on the card in this step: every routed expert of the layer is on the card (tier 0, addr != 0)
 * and the expert body addresses follow one base and one ascending stride (base + expert_id * stride), with routed entry count within cap.
 * Switch: STRATA_ONE_ROUTE_DEV = 0 (default, off) or 1 (on); any other text is [one-fault] and exits 2 (core/one_env.hpp). No CUDA type, no model name. */
namespace strata::one::route_dev {

inline constexpr const char* kEnv = "STRATA_ONE_ROUTE_DEV";

// 0 = off (default), 1 = on. mode() reads the switch at each call. ExpertRunner (qwen4_family_exp.hpp) keeps its first reading for the life of the runner (made at each model open): an overlay that comes after the open does not apply. Any other text exits 2.
inline int mode() {
    const char* s = strata::one::env::one(kEnv);
    if (s == nullptr || s[0] == '\0' || std::strcmp(s, "0") == 0) return 0;
    if (std::strcmp(s, "1") == 0) return 1;
    strata::one::env::bad(kEnv, s, "0 or 1");
}
inline bool on() { return mode() == 1; }

struct Layout {
    uint64_t base = 0;
    int64_t stride = 0;
};

// Pure check: true when every expert of the layer is resident on the card (addrs[e] != 0), n_entries fits max_entries (0 = no cap),
// and addrs[e] == base + e * stride for every e in 0 .. n_experts - 1 (stride > 0 when n_experts >= 2).
inline bool check(const uint64_t* addrs, int n_experts, int n_entries, int max_entries, Layout* out) {
    if (out != nullptr) *out = Layout();
    if (addrs == nullptr || n_experts < 1 || n_entries < 1) return false;
    if (max_entries > 0 && n_entries > max_entries) return false;
    for (int i = 0; i < n_experts; ++i) {
        if (addrs[i] == 0) return false;
    }
    const uint64_t base = addrs[0];
    int64_t stride = 0;
    if (n_experts >= 2) {
        if (addrs[1] <= base) return false;
        const uint64_t diff = addrs[1] - base;
        if (diff > static_cast<uint64_t>(INT64_MAX)) return false;
        stride = static_cast<int64_t>(diff);
        for (int i = 2; i < n_experts; ++i) {
            if (addrs[i] != base + static_cast<uint64_t>(i) * diff) return false;
        }
    }
    if (out != nullptr) {
        out->base = base;
        out->stride = stride;
    }
    return true;
}

// Switch-gated check: returns true only when STRATA_ONE_ROUTE_DEV is 1 and check() holds.
inline bool can_use(const uint64_t* addrs, int n_experts, int n_entries, int max_entries, Layout* out) {
    if (!on()) {
        if (out != nullptr) *out = Layout();
        return false;
    }
    return check(addrs, n_experts, n_entries, max_entries, out);
}

}  // namespace strata::one::route_dev

#endif  /* STRATA_ONE_MOVER_HPP */
