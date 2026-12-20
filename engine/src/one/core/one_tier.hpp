// core/one_tier.hpp - one/core: the STEP of the tier lever, the phases that both drivers share (unit U1 TIER-STEP). ASD-STE100.
// Header-only C++17, host code, no GPU call. Design: desk/qwen4/plan/rulings/CORE-REDESIGN-14dec.md section 4.3.
// DeepSeek takes Hold (unit U5a: StoreHold in dsv41/ds4_model.cu; test tests/one/e4/DS-HOLD.sh). Unit U4 connects Qwen4 to Step.
// Test: tests/one/e4/TIER-STEP.sh.
// Unit U8 FLOW-LIFT adds driver B, the flow of the prompt read (FlowState, pick_by_chance; the end of this file). Test: tests/one/e4/FLOW-LIFT.sh.
//
// One visit of one layer:
//   CLASSIFY  source() gives each expert the code 0 (card), 1 (pinned arena), 2 (memory) or 3 (SSD).
//   HOLD      Hold: the form of StoreHold (dsv41/ds4_model.cu:10812-10878) on the core store. The step takes the bodies of the store in
//             waves of at most half of the slots that can be given up; plan_moe_waves makes each wave, the bodies that the store holds first.
//   ROUTE     code 1: the route of the plan event (Expert::table), never a search. Code 2 and 3: mover::route_step, only when a body can be
//             staged (valid rates and max_stage above 0); else the processor computes each. Class B (disk_term false): code 3 is code 2
//             for the route. So the route reads the picks and data rows only: no slot state, no store state, no clock.
//   GROUPS    card, link, stage and lane lists, each in rising expert order. A host job (code 2 or 3, STAGE) has its slot of the host set.
//   RELEASE   the pins of a wave go back after the last use of its bodies.
// The driver (the card drives, or the host drives) does the copies and the kernels. A family gives data for each expert and no rule.
// This header holds no pool, router, store or slot body and reads no switch: it calls mover::route_step, one_route_tally, the core store
// and plan_moe_waves.
//
// Use, for one visit:
//   Step<Store> s;
//   if (!s.open(cfg, store, layer, n_exp, ids, n, expert, &why)) fail;
//   while (!s.done()) { Wave w; if (!s.next(&w, &why)) fail; run w (wait(e) before each use of body e); if (!s.release(&why)) fail; }
#ifndef STRATA_ONE_TIER_HPP
#define STRATA_ONE_TIER_HPP

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <map>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "one_mover.hpp"                   // mover::route_step; one_place.hpp: OneColdPick, OnePairRates, ONE_LINK/STAGE/CPU, one_route_tally
#include "one_stage_ring.hpp"              // one_stage::Plan, ring_batch_max, ring_batch_end; one_stage_plan.hpp: Chunk (the form BUFFERS)
#include "strata/core/moe_wave_plan.hpp"   // plan_moe_waves

namespace strata::one::tier {

/* Where the body of an expert lives. */
enum Code : int { kCard = 0, kPinned = 1, kMemory = 2, kSsd = 3 };

/* The data of one expert of a layer. The family fills it. */
struct Expert {
    uint64_t card = 0;              // the card address of the body (a pool slot); 0 = not on the card
    const uint8_t* mem[3] = {};     // the body in memory: the pinned arena (pinned) or the view of the file; null = none
    int64_t bytes[3] = {};          // the bytes of its 3 matrices
    bool pinned = false;            // mem is the pinned arena of the family: code 1
    bool stored = false;            // the store of the layer has the rows of this body: code 2 or 3. mem is then the fallback view (may be null)
    int table = ONE_CPU;            // code 1 only: the route of the plan event (ONE_LINK, ONE_STAGE or ONE_CPU)
};

/* SOURCE: the code of one body. -1: the family gives no place for it. */
template <class Store>
inline int source(const Expert& x, const Store* store, int layer, int expert) {
    if (x.card != 0) return kCard;
    if (x.stored && store != nullptr) return store->find(layer, expert) >= 0 ? kMemory : kSsd;
    if (x.mem[0] == nullptr) return -1;
    return x.pinned ? kPinned : kMemory;
}

/* HOLD and RELEASE: the form of StoreHold on the core store. begin() starts the reads and pins the slots; it does not wait.
 * A null store: each body is ready. A family that gets a slot for a body by its own store call (the rescue of StoreHold) sets ok itself. */
template <class Store>
struct Hold {
    Store* store = nullptr;
    int layer = 0;
    std::vector<int> es, sl;    // the experts in the order of their first appearance, and the slot of each (-1: none)
    std::vector<char> ok;       // 1: a wait found the body good

    Hold() = default;
    Hold(const Hold&) = delete;
    Hold& operator=(const Hold&) = delete;
    ~Hold() { release(); }

    void begin(Store* s, int il, const std::vector<int>& experts) {
        release();
        store = s;
        layer = il;
        for (int e : experts)
            if (std::find(es.begin(), es.end(), e) == es.end()) es.push_back(e);
        if (store != nullptr) store->begin(layer, es.data(), (int) es.size(), ok, sl);
    }
    int idx(int e) const {
        for (size_t i = 0; i < es.size(); ++i)
            if (es[i] == e) return (int) i;
        return -1;
    }
    /* The reads of e are done, or e needs no store, or the rescue of the family read it (ok, with no slot in sl). */
    bool ready(int e) const {
        const int i = idx(e);
        return store == nullptr || i < 0 || (sl[(size_t) i] < 0 && ok[(size_t) i] != 0) || store->loaded(sl[(size_t) i]);
    }
    /* Waits for the read of e. false: the read failed, or e has no slot. */
    bool wait(int e) {
        const int i = idx(e);
        if (store == nullptr || i < 0) return true;
        store->wait_slots(sl, ok, i, i + 1);
        return ok[(size_t) i] != 0;
    }
    /* Waits for each body. true: each body is good, read by the store or by the rescue of the family (ok, with no slot in sl).
     * The return value of wait_slots is not used: it is false for a rescued body (review INT13-NEON-r0 INT13-N1). */
    bool wait_all() {
        if (store == nullptr) return true;
        store->wait_slots(sl, ok, 0, (int) es.size());
        return std::find(ok.begin(), ok.end(), 0) == ok.end();
    }
    /* Each body with a slot and no wait is waited for first, so no pin stays. Then the pins go back.
     * Returns the first expert whose read failed in these waits, or -1. */
    int release() {
        int failed = -1;
        if (store != nullptr) {
            for (size_t i = 0; i < es.size(); ++i) {
                if (sl[i] >= 0 && !ok[i]) {
                    store->wait_slots(sl, ok, (int) i, (int) i + 1);
                    if (!ok[i] && failed < 0) failed = es[i];
                }
            }
            store->release(layer, es.data(), (int) es.size(), ok);
        }
        store = nullptr;
        es.clear();
        sl.clear();
        ok.clear();
        return failed;
    }
};

struct Config {
    const OnePairRates* rates = nullptr;   // the pair rates and max_stage (data rows). null or not valid: the processor computes the cold bodies
    bool disk_term = false;                // false (class B): the route sees code 3 as code 2. true: a class A pair, or the calibration job
    int wait_ms = 0;                       // a data row: how long a wave with no body waits for a store slot; then the request fails
};

/* One expert of a group. */
struct Item {
    int expert = 0;
    int code = kCard;
    int route = ONE_CPU;          // code 1 to 3: ONE_LINK, ONE_STAGE or ONE_CPU
    int stage = -1;               // a host job (code 2 or 3, STAGE): its slot in the host set of the visit, 0 to max_stage - 1
    uint64_t card = 0;            // code 0: the card address
    std::vector<int> entries;     // the picks of the expert (entry = the position in the list of the step)
};
struct Wave {
    std::vector<Item> card, link, stage, lane;
};

template <class Store>
class Step {
public:
    Step() = default;
    Step(const Step&) = delete;
    Step& operator=(const Step&) = delete;
    ~Step() { (void) drop(); }

    /* CLASSIFY, ROUTE, and HOLD of the first wave. ids: the n picks of the layer. n_exp: the routed experts of the layer.
     * expert(e, Expert*) gives the data of expert e. store: the store of the layer (null: the family has none). */
    template <class ExpertFn>
    bool open(const Config& cfg, Store* store, int layer, int n_exp, const int32_t* ids, int n, ExpertFn expert, std::string* why) {
        (void) drop();
        cfg_ = cfg;
        store_ = store;
        layer_ = layer;
        n_exp_ = n_exp;
        items_.clear();
        data_.clear();
        pending_.clear();
        cur_.clear();
        bad_.clear();
        first_ = true;
        std::map<int, std::vector<int>> by_expert;   // rising expert order: the groups do not depend on the pick order
        for (int e = 0; e < n; ++e) {
            const int id = ids[e];
            if (id < 0 || id >= n_exp)
                return stop(why, "expert id " + std::to_string(id) + " (entry " + std::to_string(e) + ") of layer " + std::to_string(layer) +
                                     " is outside 0 .. " + std::to_string(n_exp - 1));
            by_expert[id].push_back(e);
        }
        std::vector<OneColdPick> cold;
        std::vector<size_t> at;
        for (auto& kv : by_expert) {
            Expert x;
            expert(kv.first, &x);
            Item it;
            it.expert = kv.first;
            it.code = source(x, store_, layer_, kv.first);
            it.card = x.card;
            it.entries = std::move(kv.second);
            if (it.code < 0) return stop(why, name(it.expert) + ": the family gives no body");
            if (it.code == kPinned) {
                if (x.table != ONE_LINK && x.table != ONE_STAGE && x.table != ONE_CPU)
                    return stop(why, name(it.expert) + ": the route of the table is not LINK, STAGE or CPU");
                it.route = x.table;
            } else if (it.code != kCard) {
                cold.push_back(OneColdPick{it.expert, (int) it.entries.size(), it.code == kSsd && cfg_.disk_term ? 3 : 2,
                                           (long long) (x.bytes[0] + x.bytes[1] + x.bytes[2])});
                at.push_back(items_.size());
                if (x.stored && store_ != nullptr) pending_.push_back(items_.size());
            }
            items_.push_back(std::move(it));
            data_.push_back(x);
        }
        const bool can_stage = !cold.empty() && cfg_.rates != nullptr && one_pairs_ok(cfg_.rates) && cfg_.rates->max_stage > 0;
        if (can_stage) {
            std::vector<int> route(cold.size(), ONE_CPU);
            if (mover::route_step(cold.data(), (int) cold.size(), 1, cfg_.rates, route.data()) != 0)
                return stop(why, "the route of the cold experts of layer " + std::to_string(layer_) + " was refused (a pick has no bytes)");
            int nst = 0;
            for (size_t i = 0; i < cold.size(); ++i) {
                Item& it = items_[at[i]];
                it.route = route[i];
                if (route[i] == ONE_STAGE) it.stage = nst++;
            }
        }
        else if (!cold.empty() && (cfg_.rates == nullptr || !one_pairs_ok(cfg_.rates))) {
            // ROWGUARD (rank 28): no valid lane rates (no pair.lane.row): every cold body goes to the CPU. Say it, one time.
            static std::atomic<bool> said(false);
            if (!said.exchange(true)) std::fprintf(stderr, "[one-tier] no valid lane rates (pair.lane.row missing or refused): the cold experts go to the CPU, with no route choice\n");
        }
        std::vector<int> routes;
        for (const Item& it : items_)
            if (it.code != kCard) routes.push_back(it.route);
        if (!take(why)) return false;   // HOLD: the reads of the first wave start now; the route above read no store state
        if (!routes.empty()) one_route_tally(ONE_ROUTE_AUTO, routes.data(), (int) routes.size());   // a visit that fails to get a slot is not tallied (review STAGE1-NEON B-N2)
#ifdef ONE_ROUTE_HAS_STATE
        if (!cold.empty()) strata_one_route()->tier_route = can_stage ? "auto" : "cpu_only";
#endif
        return true;
    }

    /* No more waves. A failed step is not done: next() gives the fault again. */
    bool done() const { return bad_.empty() && !waiting_ && pending_.empty(); }

    /* The groups of the next wave. The wave before it must be released. */
    bool next(Wave* w, std::string* why) {
        if (!bad_.empty()) return fail(why, bad_);
        if (!waiting_) {
            if (held_) return fail(why, "layer " + std::to_string(layer_) + ": release the wave before the next one");
            if (pending_.empty()) return fail(why, "layer " + std::to_string(layer_) + ": the visit has no more waves");
            if (!take(why)) return false;
        }
        waiting_ = false;
        held_ = true;
        *w = Wave();
        for (size_t i : cur_) {
            const Item& it = items_[i];
            if (it.code == kCard) w->card.push_back(it);
            else if (it.route == ONE_LINK) w->link.push_back(it);
            else if (it.route == ONE_STAGE) w->stage.push_back(it);
            else w->lane.push_back(it);
        }
        return true;
    }

    /* True when wait() for this body of the wave does not block. */
    bool ready(int expert) const {
        const int h = hold_.idx(expert);
        return h < 0 || hold_.sl[(size_t) h] < 0 || hold_.ready(expert);
    }
    /* The 3 matrices of a body of the wave, after its read. It waits for this body only. A failed read fails the step.
     * Use it after next() and before release(): the pins of the wave are held then (review STAGE1-NEON B-F4). */
    bool wait(int expert, const uint8_t* mat[3], std::string* why) {
        if (!bad_.empty()) return fail(why, bad_);
        if (!held_) return fail(why, name(expert) + ": wait() is valid after next() and before release()");
        size_t i = 0;
        while (i < cur_.size() && items_[cur_[i]].expert != expert) ++i;
        if (i == cur_.size()) return fail(why, name(expert) + " is not in this wave");
        const Expert& x = data_[cur_[i]];
        const int h = hold_.idx(expert);
        if (h >= 0 && hold_.sl[(size_t) h] >= 0) {
            const int slot = hold_.sl[(size_t) h];
            if (!hold_.wait(expert)) return fail(why, read_fault(expert));
            for (int r = 0; r < 3; ++r) mat[r] = store_->slot_mat_s4(slot, r);
            return true;
        }
        if (x.mem[0] == nullptr) return fail(why, name(expert) + ": the body is not in memory");
        for (int r = 0; r < 3; ++r) mat[r] = x.mem[r];
        return true;
    }

    /* The store slot of a body of the wave (the driver reads its device address: dev_blob, slot_dma); -1: no store slot. */
    int slot(int expert) const {
        const int h = hold_.idx(expert);
        return h < 0 ? -1 : hold_.sl[(size_t) h];
    }

    /* RELEASE: the pins of the wave go back (call it after the last use of its bodies). false: a read of the wave failed, the step is failed,
     * or next() did not give the wave yet (the pins go back, and the step is failed: the visit lost its wave) (review STAGE1-NEON B-F4). */
    bool release(std::string* why = nullptr) {
        const bool unseen = waiting_ && !held_;
        const int failed = drop();
        if (failed >= 0) return fail(why, read_fault(failed));
        if (unseen && bad_.empty()) return stop(why, "layer " + std::to_string(layer_) + ": release() came before next(): the wave was not given");
        if (!bad_.empty()) return fail(why, bad_);
        return true;
    }

private:
    /* The pins go back and the wave ends, with no check. Returns the first expert whose read failed in these waits, or -1. */
    int drop() {
        const int failed = hold_.release();
        cur_.clear();
        held_ = waiting_ = false;
        return failed;
    }
    bool fail(std::string* why, const std::string& s) {
        if (why != nullptr) *why = s;
        return false;
    }
    bool stop(std::string* why, const std::string& s) {   // the step is failed from here on
        bad_ = s;
        return fail(why, bad_);
    }
    std::string name(int expert) const { return "layer " + std::to_string(layer_) + " expert " + std::to_string(expert); }
    /* The text of a failed read (the form of the flow of the prompt read); the step is failed from here on. */
    std::string read_fault(int expert) {
        bad_ = "reading " + name(expert) + " from the model's files failed";
        return bad_;
    }
    /* HOLD of the next wave. The first wave has each body that needs no store. The bodies of the store come as far as the planner
     * and the store give them. A body with no slot comes from the view of the family, or waits for a later wave. */
    bool take(std::string* why) {
        cur_.clear();
        if (first_)
            for (size_t i = 0; i < items_.size(); ++i)
                if (std::find(pending_.begin(), pending_.end(), i) == pending_.end()) cur_.push_back(i);
        first_ = false;
        const auto t0 = std::chrono::steady_clock::now();
        while (!pending_.empty()) {
            // the free slots are the allocated ones that a read can take now: a store that cannot grow (RAM floor, shrink_chunks) has no more
            // (review STAGE1-NEON B-F1, B-F5). A wave is at most half of them and at most the pending bodies: the count stops at twice that.
            const long can = std::max(1L, (long) store_->free_slots(2 * pending_.size()));
            std::vector<int32_t> ids;
            std::vector<float> after((size_t) n_exp_, 0.0f);   // the score of the planner: the bodies that the store holds come first
            for (size_t i : pending_) {
                ids.push_back(items_[i].expert);
                after[(size_t) items_[i].expert] = items_[i].code == kSsd ? 1.0f : 0.0f;
            }
            const auto plan = strata::core::plan_moe_waves(ids, {}, after, (int) can, (int) std::max(1L, can / 2));
            const std::vector<int32_t>& batch = plan.cold_waves.front();
            hold_.begin(store_, layer_, std::vector<int>(batch.begin(), batch.end()));
            for (int e : batch) {
                size_t k = 0;
                while (items_[pending_[k]].expert != e) ++k;
                const size_t i = pending_[k];
                if (hold_.sl[(size_t) hold_.idx(e)] < 0 && data_[i].mem[0] == nullptr) continue;   // no slot, no view: a later wave
                cur_.push_back(i);
                pending_.erase(pending_.begin() + (std::ptrdiff_t) k);
            }
            if (!cur_.empty()) break;
            hold_.release();
            if (std::chrono::steady_clock::now() - t0 >= std::chrono::milliseconds(cfg_.wait_ms)) {
                return stop(why, name(batch.front()) + ": no store slot and no view of the files");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        std::sort(cur_.begin(), cur_.end());   // items_ is in rising expert order
        waiting_ = true;
        return true;
    }

    Config cfg_;
    Store* store_ = nullptr;
    int layer_ = 0, n_exp_ = 0;
    Hold<Store> hold_;
    std::vector<Item> items_;       // all experts of the visit, in rising order
    std::vector<Expert> data_;      // the family data of items_
    std::vector<size_t> pending_;   // the items of the store that no wave has yet
    std::vector<size_t> cur_;       // the items of the wave
    std::string bad_;               // the text of the fault of a failed step
    bool first_ = true, waiting_ = false, held_ = false;
};

// =====================================================================================================================================================
// DRIVER B: FLOW (unit U8 FLOW-LIFT). The host drives: the queue of items, the slot of each item, the order of the reads and of the copies, the
// batch bounds, the VRAM shares and the order of the visits. It is the DeepSeek flow of the prompt read (dsv41/ds4_model.cu, 5438bda:5365-6129),
// written one time. The card, the streams, the events, the io jobs and the levers that one family has alone (the read split, the prompt CPU lane,
// the layer cache, the S4 unpack, the parts of a tensor-parallel group, the trace) stay in the family. The core calls them through a port: a
// template parameter, as Hold takes a Store. Test: tests/one/e4/FLOW-LIFT.sh (it replays the read trace of record).
//
// Use (a family):
//   struct Chunk : FlowState<MyItem> { ... };            MyItem derives from FlowItem; the family sets S, ring_n, fl_layers, fl_T at the run start.
//   c.spec(k, il, pv_n, host_list, n_exp, vs, pick, push)   the likely items of the visit (k, il): pick is a family call (pick_by_chance is form 1)
//   c.pump(port, err)                                     the reads, then the copies, as far as they can go now
//   c.layer(port, k, il, pv_n, b, err)                    one visit: its rest, the next visit's likely items, the batches, the VRAM shares
// The port (Port) gives these calls; each returns false (with err) for a fault of the card, except the ones that return void:
//   pump:   void release_ready()                          (the pins of the direct DMA whose copies are done go back)
//           bool ring_idle(size_t r, std::string& err)    (Metal: the last use of ring slot r is done)
//           bool issue(Item& it, size_t idx, std::string& err)    (hook "source parts": the io jobs of item idx; a direct item reads into its ring slot)
//           int  stage_free(int slot, std::string& err)   (the copy out of the staging slot is done: 1 yes, 0 no, -1 fault)
//           bool copy_in(Item& it, size_t slot, std::string& err) (hook "copy form of a matrix": the copies of item it into slot of the plan)
//           void kick()                                   (what was queued is submitted)
//   layer:  void layer_begin(); void rest(int k, int il, const std::vector<int>& b); bool cpu_start(b, err); void spec(int k2, int il2, int rows);
//           bool lane_post(err); void trace_begin(size_t lb, size_t le); size_t cut(size_t i0, size_t i1); bool wait_reads(err);
//           bool batch(size_t i0, size_t i1, err); bool mark_done(size_t i0, size_t i1, err); bool vram(int v0, int v1, bool tail, err);
//           bool cpu_end(err); bool lane_land(err); void layer_end(size_t lb, size_t le)
// =====================================================================================================================================================

/* The letter of an item in the read trace: M direct into the ring (Metal), D a pinned store slot DMA'd direct, C from the layer cache, P a pinned
 * RAM body read in place (no staging slot), R a RAM body copied into a staging slot by a reader, F a file read into a staging slot. */
inline char flow_kind(bool direct, int pin, int64_t after, int stage, bool mem) {
    return direct ? 'M' : pin >= 0 ? 'D' : after >= 0 ? 'C' : stage < 0 ? 'P' : mem ? 'R' : 'F';
}

/* The slot form of the plan (one_stage::Plan): RING = one body in each of ring_n slots; BUFFERS = many bodies in each of ring_n buffers. */
enum FlowForm : int { kRing = 0, kBuffers = 1 };

/* The core fields of one item. A family derives from it and adds its own (source pointers, masks, trace stamps). */
struct FlowItem {
    int il = 0, k = 0, e = 0, v = 0;   // layer, chunk, expert, virtual slot
    int mi = 0;                        // the index of the device in the group of the layer
    int stage = -1;                    // its staging slot; -1: none
    bool direct = false;               // read straight into its ring slot (Metal)
    bool keep = false;                 // layer-major: what is read is also kept in a slot of the layer cache
    int pin = -1;                      // the store slot pinned as its DMA source; -1: none
    int64_t after = -1;                // layer-major: the item waits for the items up to this one (a reader of a slot of the cache, or a writer)
    std::atomic<int> left{0};          // parts still being read
    std::atomic<bool> bad{false};
};

/* The state of one flow and its rules. The family keeps its own fields in the derived struct. */
template <class It>
struct FlowState {
    std::deque<It> items;                 // items[0] is item base; the indices below are absolute
    size_t base = 0, n_read = 0, n_dma = 0, n_comp = 0, lc_chk = 0, spec_begin = 0;
    uint64_t n_file = 0, it_spec = 0, it_spec_unused = 0;
    int S = 0, ring_n = 0, spec_k = -1, spec_il = -1, n_spec = 0;
    std::vector<int64_t> stage_item;      // staging slot -> the item last read into it (-1: none)
    std::vector<int> fl_layers, fl_T;     // the device's trunk layers in order; the run's chunk sizes
    int fl_yoco = -1, fl_cut_k = 0, fl_cut_r = 0;   // what a layer's chunk streams for in a long prompt
    bool lm = false;                      // layer-major: the layers one after another, each through all the chunks
    FlowForm form = kRing;
    std::vector<size_t> buf_end, buf_off;   // BUFFERS: the end (a count of items) of each chunk, and the offset of each item in its buffer

    static constexpr size_t kFlowKeep = 1u << 12;   // the items that are done and stay in the queue

    /* Back to the state of a new flow, and keep the capacity of the vectors. A family that runs one flow for each wave calls it and makes no new flow
     * (unit Q4HOT: the heap allocs of each layer of each token). Each field of this struct is set here: add a new field here too (the test q4hot_test). */
    void reset() {
        items.clear();
        base = n_read = n_dma = n_comp = lc_chk = spec_begin = 0;
        n_file = it_spec = it_spec_unused = 0;
        S = ring_n = n_spec = 0;
        spec_k = spec_il = -1;
        stage_item.clear();
        fl_layers.clear();
        fl_T.clear();
        fl_yoco = -1;
        fl_cut_k = fl_cut_r = 0;
        lm = false;
        form = kRing;
        buf_end.clear();
        buf_off.clear();
    }

    It& fit(size_t i) { return items[i - base]; }
    const It& fit(size_t i) const { return items[i - base]; }
    size_t end() const { return base + items.size(); }
    /* The item gets the next staging slot: the ordinal of the staged items modulo the staging slots. */
    int take_stage() { return (int) (n_file++ % (uint64_t) S); }
    It& push_item(int il, int mi, int k, int e, int v) {
        items.emplace_back();
        It& it = items.back();
        it.il = il;
        it.mi = mi;
        it.k = k;
        it.e = e;
        it.v = v;
        return it;
    }

    // ---- the order of the visits
    /* The next visit (k2, il2) of the device after (k, il) that streams experts (false: none): a long prompt's skip leaves out the early
     * chunks' layers from the yoco layer on. */
    bool next(int k, int il, int* k2, int* il2) const {
        while (next1(k, il, k2, il2)) {
            if (fl_yoco < 0 || *k2 >= fl_cut_k || *il2 < fl_yoco) return true;
            k = *k2;
            il = *il2;
        }
        return false;
    }
    /* The rows chunk k runs layer il on (the cut chunk's from cut_r on, from the yoco layer on). */
    int rows(int k, int il) const {
        const int t = fl_T[(size_t) k];
        return fl_yoco >= 0 && k == fl_cut_k && il >= fl_yoco ? t - fl_cut_r : t;
    }

    // ---- the likely items of a visit, the rest of its picks
    /* The likely items are read early while they hit: once they went unpicked more often than the waste share of the time, the rest of the
     * run reads only what the routing picked. */
    bool early(double waste) const { return it_spec < 2u * (uint64_t) ring_n || (double) it_spec_unused <= waste * (double) it_spec; }
    size_t spec_cap() const { return (size_t) (S + ring_n); }   // no more can be read before the layer routes
    /* The likely items of (k, il): pick (a family call) gives their experts, likeliest first. They take the first virtual slots after the VRAM
     * ones, in that order; the other experts of host_list follow in index order. push(e, v) queues one item, in the order of the likely list. */
    template <class Pick, class Push>
    void spec(int k, int il, int pv_n, const std::vector<int>& host_list, int n_exp, int* vs, Pick pick, Push push) {
        spec_k = k;
        spec_il = il;
        spec_begin = end();
        std::vector<int> cand;
        pick(&cand);
        std::vector<char> is((size_t) n_exp, 0);
        int j = 0;
        for (int e : cand) {
            vs[e] = pv_n + j++;
            is[(size_t) e] = 1;
        }
        for (int e : host_list)
            if (!is[(size_t) e]) vs[e] = pv_n + j++;
        for (int e : cand) push(e, vs[e]);
        n_spec = (int) cand.size();
        it_spec += cand.size();
    }
    /* The likely items of this visit that no row picked (b: the bounds of the rows by virtual slot). Call it before rest(). */
    void count_unpicked(const std::vector<int>& b) {
        for (size_t i = spec_begin; i < spec_begin + (size_t) n_spec; ++i) {
            const int v = fit(i).v;
            if (b[(size_t) v + 1] == b[(size_t) v]) ++it_spec_unused;
        }
    }
    /* The rest of the picks, after the likely ones: the experts of host_list in index order that have rows and that skip(v) leaves in. */
    template <class Skip, class Push>
    void rest(const std::vector<int>& host_list, const int* vs, int pv_n, const std::vector<int>& b, Skip skip, Push push) {
        for (int e : host_list) {
            const int v = vs[e];
            if (v >= pv_n + n_spec && b[(size_t) v + 1] > b[(size_t) v] && !skip(v)) push(e, v);
        }
    }

    // ---- the slot of each item and the batches
    void set_buffers(int nbuf, const std::vector<one_stage::Chunk>& ch) {
        form = kBuffers;
        ring_n = nbuf;
        buf_end.clear();
        buf_off.clear();
        size_t n = 0;
        for (const one_stage::Chunk& c : ch) {
            for (size_t j = 0; j < c.eids.size(); ++j) buf_off.push_back(c.offs[j]);
            n += c.eids.size();
            buf_end.push_back(n);
        }
    }
    /* The slot of item i: RING i modulo the slots; BUFFERS the buffer of its chunk. */
    size_t slot(size_t i) const { return form == kRing ? i % (size_t) ring_n : chunk_of(i) % (size_t) ring_n; }
    size_t offset(size_t i) const { return form == kRing ? 0 : buf_off[i]; }
    /* The end of the batch that starts at item i0 in a visit that ends at item le. */
    size_t batch_end(size_t le, size_t i0) const {
        if (form == kRing) return one_stage::ring_batch_end(le, i0, one_stage::ring_batch_max((size_t) ring_n), (size_t) ring_n);
        const size_t c = chunk_of(i0);
        return c < buf_end.size() ? std::min(le, buf_end[c]) : le;
    }
    /* The items that may be copied now: RING the next ring_n after the last item computed; BUFFERS the chunks of the buffers in use. */
    size_t window_end() const {
        if (form == kRing) return n_comp + (size_t) ring_n;
        if (buf_end.empty()) return n_comp;
        const size_t c = chunk_of(n_comp);
        return buf_end[std::min(c + (size_t) ring_n - 1, buf_end.size() - 1)];
    }
    /* BUFFERS: the chunk of item i, and whether i is the first or the last body of its chunk. A family opens its buffer at the first body and
     * closes it (the table, the event) at the last (unit U9). */
    size_t chunk_at(size_t i) const { return chunk_of(i); }
    bool chunk_head(size_t i) const {
        const size_t c = chunk_of(i);
        return i == (c == 0 ? 0 : buf_end[c - 1]);
    }
    bool chunk_tail(size_t i) const { return i + 1 == buf_end[chunk_of(i)]; }
    /* The bounds of the rows of the items i0 .. i1 - 1: out[m] = the start of the slot of item m, out[n] = the end of the last. Returns the rows. */
    int batch_bounds(size_t i0, size_t i1, const std::vector<int>& b, int* out) const {
        const int n = (int) (i1 - i0);
        for (int m = 0; m < n; ++m) out[m] = b[(size_t) fit(i0 + (size_t) m).v];
        out[n] = b[(size_t) fit(i1 - 1).v + 1];
        return out[n] - out[0];
    }
    /* The items that are read, copied and used leave the queue. */
    void trim() {
        while (base < n_comp && items.size() > kFlowKeep) {
            items.pop_front();
            ++base;
        }
    }

    // ---- the pump: the reads in order, then the copies in order, as far as they can go now
    template <class Port>
    bool pump(Port& pt, std::string& err) {
        pt.release_ready();
        const size_t stop = end();
        while (n_read < stop) {
            It& it = fit(n_read);
            if (it.after >= 0) {   // layer-major: a slot's expert copied out of it once its reader is done; a slot written again once the layer before's items are all read
                bool wait = false;
                if (!it.keep) wait = (size_t) it.after >= base && fit((size_t) it.after).left.load(std::memory_order_acquire) != 0;
                else {
                    while (lc_chk < n_read && (lc_chk < base || fit(lc_chk).left.load(std::memory_order_acquire) == 0)) ++lc_chk;
                    wait = lc_chk <= (size_t) it.after;
                }
                if (wait) break;
            }
            if (it.direct) {
                const size_t r = (size_t) ring_n;
                if (n_read >= r) {   // the slot's last use has to be computed, and finished: the CPU writes it
                    if (n_comp <= n_read - r) break;
                    if (!pt.ring_idle(slot(n_read), err)) return false;
                }
                if (!pt.issue(it, n_read, err)) return false;
            } else if (it.stage >= 0) {
                const int64_t prev = stage_item[(size_t) it.stage];
                if (prev >= 0) {   // the staging slot is free when the item that used it is copied and the event of that copy is done
                    if ((size_t) prev >= n_dma) break;
                    const int q = pt.stage_free(it.stage, err);
                    if (q < 0) return false;
                    if (q == 0) break;
                }
                stage_item[(size_t) it.stage] = (int64_t) n_read;
                if (!pt.issue(it, n_read, err)) return false;
            }
            ++n_read;
        }
        const size_t dma0 = n_dma;
        struct Kick {   // every way out: what was queued is submitted
            Port& pt;
            const size_t& a;
            size_t b;
            ~Kick() {
                if (a != b) pt.kick();
            }
        } kq{pt, n_dma, dma0};
        while (n_dma < n_read && n_dma < window_end()) {
            It& it = fit(n_dma);
            if (it.left.load(std::memory_order_acquire) != 0) break;
            if (it.bad.load(std::memory_order_acquire)) {
                err = "reading layer " + std::to_string(it.il) + " expert " + std::to_string(it.e) + " from the model's files failed";
                return false;
            }
            if (!pt.copy_in(it, slot(n_dma), err)) return false;
            ++n_dma;
        }
        return true;
    }

    // ---- one visit: layer il of chunk k routed (b: the bounds of the rows by virtual slot)
    /* The order: the rest of its picks, the next visit's likely items, the batches (the card computes each batch as it lands, and a share of the
     * VRAM experts after each), the VRAM tail. A batch is fixed by the stream alone (never by what has landed): the sums come out the same on
     * every run whatever the reads' timing. */
    template <class Port>
    bool layer(Port& pt, int k, int il, int pv_n, const std::vector<int>& b, std::string& err) {
        if (spec_k != k || spec_il != il) {
            err = "the prompt path's expert stream is out of step (layer " + std::to_string(il) + ")";
            return false;
        }
        pt.layer_begin();
        pt.rest(k, il, b);
        if (!pt.cpu_start(b, err)) return false;
        const size_t lb = spec_begin, le = end(), n_lay = le - lb;
        int k2 = 0, il2 = 0;
        if (next(k, il, &k2, &il2)) pt.spec(k2, il2, rows(k2, il2));
        if (!pt.lane_post(err)) return false;
        pt.trace_begin(lb, le);
        int v_done = 0;
        while (n_comp < le) {
            const size_t i0 = n_comp, i1 = pt.cut(i0, batch_end(le, i0));
            if (!pump(pt, err)) return false;
            if (n_dma < i1) {   // not all of the batch landed: wait for a read, or for a staging slot's copy
                if (!pt.wait_reads(err)) return false;
                continue;
            }
            if (!pt.batch(i0, i1, err)) return false;
            if (!pt.mark_done(i0, i1, err)) return false;
            n_comp = i1;
            if (!pump(pt, err)) return false;
            const int v_to = (int) ((int64_t) pv_n * (int64_t) (n_comp - lb) / (int64_t) std::max<size_t>(1, n_lay));
            if (!pt.vram(v_done, v_to, false, err)) return false;
            v_done = v_to;
        }
        if (!pt.vram(v_done, pv_n, true, err)) return false;
        if (!pt.cpu_end(err)) return false;
        if (!pt.lane_land(err)) return false;
        pt.layer_end(lb, le);
        trim();
        return true;
    }

private:
    size_t chunk_of(size_t i) const { return (size_t) (std::upper_bound(buf_end.begin(), buf_end.end(), i) - buf_end.begin()); }
    bool next1(int k, int il, int* k2, int* il2) const {
        const auto at = std::find(fl_layers.begin(), fl_layers.end(), il);
        const size_t i = (size_t) (at - fl_layers.begin());
        if (lm) {   // layer-major: the layer's next chunk, then the next layer's first
            if (k + 1 < (int) fl_T.size()) {
                *k2 = k + 1;
                *il2 = il;
                return true;
            }
            if (i + 1 >= fl_layers.size()) return false;
            *k2 = 0;
            *il2 = fl_layers[i + 1];
            return true;
        }
        if (i + 1 < fl_layers.size()) {
            *k2 = k;
            *il2 = fl_layers[i + 1];
            return true;
        }
        if (k + 1 < (int) fl_T.size() && !fl_layers.empty()) {
            *k2 = k + 1;
            *il2 = fl_layers[0];
            return true;
        }
        return false;
    }
};

/* Form 1 of the pick rule of a chunk: by chance, from the profile. The experts of host_list whose chance to be picked at least once,
 * 1 - (1 - share)^picks, is at least spec_q, likeliest first (a tie keeps the order of host_list), at most cap. early false: none. skip(e, p) leaves
 * an expert out (p: its expected picks). pr: the picks of each expert in the profile. Form 2 is one_stage::select (the count of the picks). */
template <class Skip>
inline void pick_by_chance(const uint32_t* pr, int n_exp, const std::vector<int>& host_list, double picks, double spec_q, bool early, size_t cap, Skip skip,
                           std::vector<int>* out) {
    double sum = 0;
    for (int e = 0; e < n_exp; ++e) sum += pr[e];
    std::vector<std::pair<double, int>> cand;
    for (int e : host_list) {
        if (!early) break;
        const double p = sum > 0 ? pr[e] / sum : 0.0;
        const double q = p >= 1.0 ? 1.0 : 1.0 - std::exp(picks * std::log1p(-p));
        if (q >= spec_q && spec_q <= 1.0 && !skip(e, picks * p)) cand.push_back({q, e});
    }
    std::stable_sort(cand.begin(), cand.end(), [](const std::pair<double, int>& a, const std::pair<double, int>& b) { return a.first > b.first; });
    if (cand.size() > cap) cand.resize(cap);
    out->clear();
    for (const auto& x : cand) out->push_back(x.second);
}

/* A port with no work in it (unit U9): each call that driver B makes on a port, done by doing nothing. A family that has no likely items, no read
 * split, no CPU lane and no VRAM share (Qwen4, and the staged chunks of Inkling2) derives from it and gives its own calls: copy_in and batch at least.
 * wait_reads is a fault here: with no read there is nothing to wait for, and a wait that gives no progress would never end. */
struct FlowPortNop {
    void release_ready() {}
    bool ring_idle(size_t, std::string&) { return true; }
    template <class It>
    bool issue(It&, size_t, std::string&) { return true; }
    int stage_free(int, std::string&) { return 1; }
    template <class It>
    bool copy_in(It&, size_t, std::string&) { return true; }
    void kick() {}
    void layer_begin() {}
    void rest(int, int, const std::vector<int>&) {}
    bool cpu_start(const std::vector<int>&, std::string&) { return true; }
    void spec(int, int, int) {}
    bool lane_post(std::string&) { return true; }
    void trace_begin(size_t, size_t) {}
    size_t cut(size_t, size_t i1) { return i1; }
    bool wait_reads(std::string& err) {
        err = "driver B waits for a read, and this family has no read";
        return false;
    }
    bool batch(size_t, size_t, std::string&) { return true; }
    bool mark_done(size_t, size_t, std::string&) { return true; }
    bool vram(int, int, bool, std::string&) { return true; }
    bool cpu_end(std::string&) { return true; }
    bool lane_land(std::string&) { return true; }
    void layer_end(size_t, size_t) {}
};

}  // namespace strata::one::tier

#endif  // STRATA_ONE_TIER_HPP
