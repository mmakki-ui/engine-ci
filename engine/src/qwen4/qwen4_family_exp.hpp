// qwen4_family_exp.hpp - E4 unit Q-EXP (ruling desk/qwen4/plan/rulings/ESC-Q-EXP.md section 4). ASD-STE100. Host header, C++17, no device type.
// The routed experts of Qwen4 on the ONE expert pool of the core. The 41 expert layers (the 40 trunk layers and the MTP block as layer index n_trunk) have ONE table, ONE pool and ONE route.
// This file holds NO pool, NO arena, NO tier plan, NO heat call and NO direct environment read (policy rows come via one_row and core helpers). It calls the core:
//   the host pin book      core/one_cache.hpp      one_host_pin_*
//   the family port        core/one_family.hpp     experts() gives the layout rows and the 5 copy calls; the core sets expert_base and copies the start bodies (mover::first_fill)
//   the mover              core/one_mover.hpp      Mover::bind, init_pool, first_fill, reclaim_n and return_to_pool call the copy calls below; step_stage_slots, stage_plan
//   the step               core/one_tier.hpp       (unit U4) tier::Step: the code of each expert (card, memory, SSD), the store holds in waves, the route (mover::route_step) and the groups
//   the file store         core/one_store.hpp      (unit U4) the core store over the model files; this file gives its rows only (exp_file_rows)
//   the load order         core/one_place.hpp      one_load_order (the pack order, hottest first), one_profile_read_rows (the picks file), one_plan::kBodyAlign, strata::one::rate
//   the pair rates         opt/one_read_split.hpp  one_rs_rates_text (the 7 numbers of pair.lane.row and the stage row)
//   the lane               core/one_lane.hpp       the lane types of a cold body that the CPU computes
// Each device call goes through MoeBackend (qwen4_moe_mover.hpp: put_dev, sync, fetch_routes, alloc_stage, stage_put, run_dev, run_lane). The step unit (Q-STEP) gives the values.
// A cold body comes from a slot of the core store (RAM; a miss reads it from the SSD). With no store or no free slot it comes from the mapped view of the file.
// The route is STAGE (3 copies into a slot of the stage ring) or CPU (the lane reads the bytes). No valid pair rates: the processor computes each cold body (design rule R9).
#pragma once

#include "qwen4_moe_mover.hpp"   // first: it includes <unistd.h> before one_place.hpp. It gives DevGroup, LaneBatch, MoeBackend, ExpertW, MoeRunner.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "../one/core/one_cache.hpp"
#include "../one/core/one_family.hpp"
#include "../one/core/one_mover.hpp"
#include "../one/core/one_place.hpp"
#include "../one/core/one_store.hpp"
#include "../one/core/one_tier.hpp"
#include "../one/opt/one_read_split.hpp"

namespace qwen4 {

struct ExpCfg {
    int n_layers = 0;              // the layers with routed experts: d.n_trunk + d.drafter_layers; the MTP block is the last
    int n_routed = 0, n_used = 0;  // m.n_routed_experts, m.num_experts_per_tok
    int64_t hidden = 0, ff = 0;    // m.hidden_size, m.intermediate_size
    OnePairRates rates{};          // exp_rates
    bool rates_ok = false;
    int rb_gu = 0, rb_dn = 0;      // the rows pair.lane.rb_gu and pair.lane.rb_dn
    std::function<int(int ggml_type)> fmt_of_type;   // the lane format id of a file type
    std::vector<OnePairRates> layer_rates;           // per-layer calibrated rates (empty: use rates/rates_ok)
    std::vector<char> layer_rates_ok;
};

// The 7 pair rates, the stage row and the row max_stage. lane_txt and stage_txt are the texts of STRATA_ONE_PAIR_LANE and STRATA_ONE_PAIR_STAGE;
// max_stage is the row pair.route.max_stage (not there: 0). true: the rates are valid.
inline bool exp_rates(const char* lane_txt, const char* stage_txt, long long max_stage, OnePairRates* r) {
    if (r == nullptr || lane_txt == nullptr || max_stage < 0 || max_stage > INT32_MAX) return false;
    *r = OnePairRates();
    if (one_rs_rates_text(lane_txt, stage_txt, r) != 0) return false;
    r->max_stage = (int) max_stage;
    return one_pairs_ok(r) != 0;
}

struct ExpertRows { std::vector<strata_fam_expert_row> rows; uint64_t total = 0; bool uniform = true; };

// The layout rows of all layers in pack order (hottest first). picks_path: the row pair.picks_file, or NULL or "" (each expert has 1 pick).
// The picks file has the rows form of LayoutPicksRecorder::write_picks: the trunk rows first, then the drafter row (a file with no drafter row leaves 1 pick for each drafter expert).
// Key k = layer * n_routed + expert.
inline bool exp_rows(const std::vector<const ExpertW*>& layers, int n_drafter, const char* picks_path, ExpertRows* out, std::string* why) {
    auto no = [&](const std::string& s) { if (why != nullptr) *why = s; return false; };
    if (out == nullptr) return no("out is NULL");
    *out = ExpertRows();
    const int L = (int) layers.size();
    if (L < 1) return no("layers is empty (the count of layers is below 1)");
    for (int i = 0; i < L; ++i) if (layers[(size_t) i] == nullptr) return no("layers[" + std::to_string(i) + "] is NULL");
    const int E = layers[0]->n_routed;
    if (E < 1) return no("layers[0].n_routed is below 1");
    for (int i = 0; i < L; ++i) {
        const ExpertW& x = *layers[(size_t) i];
        const std::string at = "layers[" + std::to_string(i) + "].";
        if (x.n_routed != E) return no(at + "n_routed (" + std::to_string(x.n_routed) + ") differs from layers[0].n_routed (" + std::to_string(E) + ")");
        if (x.blob() < 1) return no(at + "blob (gate_b + up_b + down_b) is below 1");
        if (x.blob() > (int64_t) UINT32_MAX) return no(at + "blob (gate_b + up_b + down_b) is above UINT32_MAX");
        if (x.gu_type < 0 || x.gu_type > 255) return no(at + "gu_type is outside 0 .. 255");
        if (x.d_type < 0 || x.d_type > 255) return no(at + "d_type is outside 0 .. 255");
    }
    if (n_drafter < 0 || n_drafter > L) return no("n_drafter (" + std::to_string(n_drafter) + ") is outside 0 .. " + std::to_string(L));
    const size_t n = (size_t) L * (size_t) E;
    std::vector<unsigned long long> picks(n, 1ULL);
    const bool uniform = picks_path == nullptr || picks_path[0] == '\0';
    if (!uniform) {
        char w[ONE_WHY_BYTES] = {0};
        if (one_profile_read_rows(picks_path, L - n_drafter, E, n_drafter, picks.data(), w) != 0) return no(std::string("pair.picks_file: ") + w);
    }
    std::vector<long long> by(n);
    for (int i = 0; i < L; ++i)
        for (int e = 0; e < E; ++e) {
            const int64_t a = one_plan::kBodyAlign;
            by[(size_t) i * (size_t) E + (size_t) e] = (layers[(size_t) i]->blob() + a - 1) / a * a;
        }
    std::vector<int> order(n);
    OnePlacePolicy pol = ONE_POLICY_GLOBAL_MOVE;
    if (strata::one::route_dev::on()) pol.tie_high_first = 1;
    if (one_load_order(picks.data(), by.data(), L, E, &pol, order.data()) != 0) return no("one_load_order refused the expert table");
    out->uniform = uniform;
    out->rows.reserve(n);
    uint64_t off = 0;
    for (size_t j = n; j-- > 0;) {   // the LAST of the order is the hottest: it is row 0
        const int k = order[j];
        const ExpertW& x = *layers[(size_t) (k / E)];
        strata_fam_expert_row r;
        r.key = k;
        r.body_off = off;
        r.body_bytes = (uint32_t) x.blob();
        r.gu_code = x.gu_type;
        r.dn_code = x.d_type;
        out->rows.push_back(r);
        off += (uint64_t) by[(size_t) k];
    }
    out->total = off;
    return true;
}

// The file rows of the core store (core/one_store.hpp): for each layer the file (an index into files), the offset of expert 0 and the bytes of one expert of each matrix.
inline strata::one::tier::FileRows exp_file_rows(const std::vector<const ExpertW*>& layers, const std::vector<std::string>& files, int n_routed) {
    strata::one::tier::FileRows fr;
    fr.files = files;
    fr.n_exp = n_routed;
    for (const ExpertW* x : layers) {
        strata::one::mover::Tier2Row t{};
        const int64_t b[3] = {x->gate_b, x->up_b, x->down_b};
        for (int r = 0; r < 3; ++r) { t.fd[r] = x->file[r]; t.off[r] = x->off[r]; t.bytes[r] = t.stride[r] = (uint64_t) b[r]; }
        fr.layers.push_back(t);
    }
    return fr;
}

// The expert set of one run: the layout rows, the table key -> card address, and the bodies of the 5 copy calls.
class ExpertSet {
public:
    ExpertSet() = default;   // empty: rows() gives NULL until init
    // It copies no byte. be is the backend of the card (it must live as long as the set).
    bool init(const ExpCfg& c, const std::vector<const ExpertW*>& layers, int n_drafter, const char* picks_path, MoeBackend* be, std::string* why) {
        reset();
        if (be == nullptr) return fail_init(why, "the backend is NULL");
        ExpertRows r;
        if (!exp_rows(layers, n_drafter, picks_path, &r, why)) return false;
        if (c.n_layers != (int) layers.size()) return fail_init(why, "ExpCfg.n_layers (" + std::to_string(c.n_layers) + ") is not the count of layers (" + std::to_string(layers.size()) + ")");
        if (c.n_routed != layers[0]->n_routed) return fail_init(why, "ExpCfg.n_routed (" + std::to_string(c.n_routed) + ") is not n_routed of the layers (" + std::to_string(layers[0]->n_routed) + ")");
        cfg_ = c; layers_ = layers; be_ = be; layout_ = std::move(r);
        addr_.assign((size_t) c.n_layers * (size_t) c.n_routed, 0);
        on_card_ = 0;
        err_.clear();
        return true;
    }
    // Clears every layout, backend, and address table entry so the next init() starts empty.
    void reset() {
        cfg_ = ExpCfg();
        layers_.clear();
        be_ = nullptr;
        layout_ = ExpertRows();
        addr_.clear();
        on_card_ = 0;
        err_.clear();
    }
    const strata_fam_expert_row* rows(int* n) const {
        if (n != nullptr) *n = (int) layout_.rows.size();
        return layout_.rows.empty() ? nullptr : layout_.rows.data();
    }
    const ExpertRows& layout() const { return layout_; }
    uint64_t addr(int key) const { return key >= 0 && (size_t) key < addr_.size() ? addr_[(size_t) key] : 0; }   // the card address of the body; 0 = not on the card
    size_t on_card() const { return on_card_; }                                                                    // the count of keys with an address
    // false when port->expert_base is NULL: the core made no expert pool.
    bool ready(const strata_family* port, std::string* why) const {
        if (port != nullptr && port->expert_base != nullptr) return true;
        if (why != nullptr)
            *why = "the core made no expert pool (strata_family.expert_base is NULL): the switch STRATA_ONE_PLACE_POOL must be elastic, the row pair.pool.slots_max must hold the slot count, and the card must have virtual memory";
        return false;
    }

    // The bodies of the 5 copy calls. base = strata_family::expert_base at the time of the call.
    void sync() {
        std::string w;
        if (be_ == nullptr || !be_->sync(&w)) err_ = be_ == nullptr ? "the expert set is not initialised" : w;
    }
    // Host to card: the 3 matrices of the body of the key to base + off. It does NOT set the table: the pool calls restore_publish after the reload and a sync.
    bool reload(void* base, int key, uint64_t off, uint32_t bytes) {
        if (be_ == nullptr || layers_.empty()) return fail("the expert set is not initialised");
        if (base == nullptr) return fail("expert_base is NULL: the core made no expert pool");
        if (key < 0 || (size_t) key >= addr_.size()) return fail("the key " + std::to_string(key) + " is outside the table of " + std::to_string(addr_.size()) + " keys");
        const ExpertW& x = *layers_[(size_t) key / (size_t) cfg_.n_routed];
        if ((int64_t) bytes != x.blob()) return fail("bytes (" + std::to_string(bytes) + ") is not the blob of the key " + std::to_string(key) + " (" + std::to_string(x.blob()) + ")");
        const int64_t e = (int64_t) ((size_t) key % (size_t) cfg_.n_routed);
        const uint64_t dst = (uint64_t) (uintptr_t) base + off;
        std::string w;
        const bool ok_all = be_->put_dev(dst, x.gate + e * x.gate_b, x.gate_b, &w) && be_->put_dev(dst + (uint64_t) x.gate_b, x.up + e * x.up_b, x.up_b, &w) &&
                            be_->put_dev(dst + (uint64_t) (x.gate_b + x.up_b), x.down + e * x.down_b, x.down_b, &w);
        if (!ok_all) err_ = w;
        return ok_all;
    }
    // The evicted keys leave the card. The moved keys have a new place (the body is in the mapped model file: no host copy).
    void publish(void* base, const int* evicted, int n_evicted, const int* moved_key, const uint64_t* moved_off, int n_moved) {
        for (int i = 0; i < n_evicted; ++i) set_addr(evicted[i], 0);
        for (int i = 0; i < n_moved; ++i) set_addr(moved_key[i], (uint64_t) (uintptr_t) base + moved_off[i]);
    }
    // The restored keys are on the card.
    void restore(void* base, const int* key, const uint64_t* off, int n) {
        for (int i = 0; i < n; ++i) set_addr(key[i], (uint64_t) (uintptr_t) base + off[i]);
    }
    const std::string& last_error() const { return err_; }   // the text of the last copy call that failed

private:
    bool fail(const std::string& s) { err_ = s; return false; }
    static bool fail_init(std::string* why, const std::string& s) { if (why != nullptr) *why = s; return false; }
    void set_addr(int key, uint64_t a) {
        if (key < 0 || (size_t) key >= addr_.size()) return;
        uint64_t& slot = addr_[(size_t) key];
        if (slot == 0 && a != 0) ++on_card_;
        if (slot != 0 && a == 0) --on_card_;
        slot = a;
    }
    ExpCfg cfg_;
    std::vector<const ExpertW*> layers_;
    MoeBackend* be_ = nullptr;
    ExpertRows layout_;
    std::vector<uint64_t> addr_;
    size_t on_card_ = 0;
    std::string err_;
};

// ONE object for the build: a build links ONE family, so one pointer is enough (the form of Seam::active_slot of the second engine).
inline ExpertSet*& exp_slot() { static ExpertSet* p = nullptr; return p; }

namespace exp_detail {
inline void p_sync(strata_family*) { if (ExpertSet* s = exp_slot()) s->sync(); }
inline int p_reload(strata_family* f, int key, uint64_t off, uint32_t bytes) {
    ExpertSet* s = exp_slot();
    return s != nullptr && f != nullptr && s->reload(f->expert_base, key, off, bytes) ? 1 : 0;
}
inline void p_publish(strata_family* f, const int* evicted, int n_evicted, const int* moved_key, const uint64_t* moved_off, int n_moved) {
    ExpertSet* s = exp_slot();
    if (s != nullptr && f != nullptr) s->publish(f->expert_base, evicted, n_evicted, moved_key, moved_off, n_moved);
}
inline void p_restore(strata_family* f, const int* key, const uint64_t* off, int n) {
    ExpertSet* s = exp_slot();
    if (s != nullptr && f != nullptr) s->restore(f->expert_base, key, off, n);
}
// The port call experts(). d2d_swap stays NULL: the layers have different bodies, and the pool swaps only equal bytes and codes.
inline const strata_fam_expert_row* p_experts(strata_family*, int* n, strata_fam_expert_copy* copy) {
    ExpertSet* s = exp_slot();
    if (n != nullptr) *n = 0;
    if (s == nullptr || copy == nullptr) return nullptr;
    copy->sync = p_sync;
    copy->d2d_swap = nullptr;
    copy->h2d_reload = p_reload;
    copy->publish = p_publish;
    copy->restore_publish = p_restore;
    return s->rows(n);
}
}  // namespace exp_detail

// Sets port->experts to the port function of this header and keeps the pointer. set = NULL: port->experts = NULL.
inline void exp_install(strata_family* port, ExpertSet* set) {
    exp_slot() = set;
    if (port != nullptr) port->experts = set != nullptr ? exp_detail::p_experts : nullptr;
}

// The routed experts of one layer, through the step of the core (core/one_tier.hpp, unit U4). A resident pick runs on the card at addr(key). A cold pick has its body in a slot of
// the core store, or in the mapped view of the file (no store, or no free slot): the route of the core gives STAGE or CPU.
// Unit U9 (Q4-FLOW): the copy loop and the run loop of a wave are driver B of the core (tier::FlowState, the slot form BUFFERS with ONE chunk: the stage ring of max_stage slots, no
// speculation). The items of a wave are its card picks, its staged picks and its lane picks, in that order. The core copies them in order (the hook copy_in: a staged body goes
// to its slot with the 3 copies of stage_copy; a lane body is waited for) and gives the wave to the batch hook as ONE batch: one run_dev call and one run_lane call, as before.
inline int exp_host_pin_tri(int parent_tri) {
    return one_host_pin_tri(parent_tri);
}
inline bool exp_host_pin_book(long long bytes) {
    return one_host_pin_book("qwen4.exp", bytes) != 0;
}
inline void exp_host_pin_unbook(long long bytes) {
    one_host_pin_unbook("qwen4.exp", bytes);
}

class ExpertRunner : public MoeRunner {
public:
    ExpertRunner(const ExpCfg& c, ExpertSet& set, const std::vector<const ExpertW*>& layers, MoeBackend& be) : c_(c), set_(set), ex_(layers), be_(be) {
    }
    ~ExpertRunner() override {
        if (host_pin_bytes_ > 0) host_pin_unbook(host_pin_bytes_);
    }

    // The stage ring: max_stage slots of the largest blob (0 slots when the rates are not valid or the row max_stage is 0).
    bool init(std::string* why) {
        const int slots = c_.rates_ok ? strata::one::mover::step_stage_slots(&c_.rates) : 0;
        return init_stage(slots, why);
    }
    bool init_stage(int slots, std::string* why) {
        if (slots <= 0 || stage_slots_ >= slots) return true;
        int64_t max_blob = 0;
        for (const ExpertW* x : ex_) if (x != nullptr && x->blob() > max_blob) max_blob = x->blob();
        OnePairRates r = c_.rates;
        r.max_stage = slots;
        const one_stage::Plan plan = strata::one::mover::stage_plan(&r, (size_t) max_blob, 0);
        if (!be_.alloc_stage(plan.nslots, (int64_t) plan.slot_bytes, &stage_base_, why)) return false;
        stage_slots_ = plan.nslots;
        stage_slot_bytes_ = (int64_t) plan.slot_bytes;
        return true;
    }
    void set_cfg(const ExpCfg& c) { c_ = c; }

    // The core store over the model files (core/one_store.hpp); NULL: no store, each cold body comes from the mapped view. It must live as long as the runner.
    void set_store(strata::one::tier::FileStoreT* s) { store_ = s; }

    bool run(int il, int n_tok, const float* x, const int32_t* ids_dev, const float* w, float* parts, std::string* why) override {
        (void) w;
        const OnePairRates* r = nullptr;
        if (il >= 0 && (size_t) il < c_.layer_rates.size()) {
            const bool ok = (size_t) il < c_.layer_rates_ok.size() ? c_.layer_rates_ok[(size_t) il] != 0 : c_.rates_ok;
            r = ok ? &c_.layer_rates[(size_t) il] : nullptr;
        } else {
            r = c_.rates_ok ? &c_.rates : nullptr;
        }
        return run_rates(il, n_tok, x, ids_dev, parts, r, why);
    }
    bool run_rates(int il, int n_tok, const float* x, const int32_t* ids_dev, float* parts, const OnePairRates* rates, std::string* why) {
        namespace T = strata::one::tier;
        if (il < 0 || il >= c_.n_layers || (size_t) il >= ex_.size()) return fail(why, "layer " + std::to_string(il) + " has no routed experts");
        if (n_tok < 1 || c_.n_used < 1) return fail(why, "layer " + std::to_string(il) + ": n_tok or n_used is below 1");
        const int n = n_tok * c_.n_used;
        if (route_dev_ < 0) route_dev_ = strata::one::route_dev::on() ? 1 : 0;   // the switch is read one time (the registry scan of each layer of each token is gone; the runner is made at each model open)
        if (c_.n_routed > 0 && route_dev_ == 1) {
            addrs_.resize((size_t) c_.n_routed);
            for (int e = 0; e < c_.n_routed; ++e) addrs_[(size_t) e] = set_.addr(il * c_.n_routed + e);
            strata::one::route_dev::Layout lay;
            if (strata::one::route_dev::check(addrs_.data(), c_.n_routed, n, be_.dev_route_max_entries(), &lay))
                return be_.run_dev_resident(il, x, n_tok, ids_dev, lay.base, lay.stride, parts, why);
        }
        if (!be_.fetch_routes(ids_dev, n, &ids_, why)) return false;
        const ExpertW& xw = *ex_[(size_t) il];
        T::Config cfg;
        cfg.rates = rates;   // no valid rates: the processor computes each cold body (design rule R9)
        const auto source = [&](int e, T::Expert* out) {
            const int64_t k = e;
            out->card = set_.addr(il * c_.n_routed + e);
            out->mem[0] = xw.gate + k * xw.gate_b; out->mem[1] = xw.up + k * xw.up_b; out->mem[2] = xw.down + k * xw.down_b;   // the mapped view: the body that no slot holds
            out->bytes[0] = xw.gate_b; out->bytes[1] = xw.up_b; out->bytes[2] = xw.down_b;
            out->stored = store_ != nullptr;
        };
        // The Step is a member and Step::open starts a new visit (it gives the pins back first). The guard gives the pins back at each exit, as the destructor of a local Step did.
        struct PinGuard { T::Step<T::FileStoreT>& s; ~PinGuard() { (void) s.release(nullptr); } } guard{step_};
        if (!step_.open(cfg, store_, il, c_.n_routed, ids_.data(), n, source, why)) return false;   // CLASSIFY, ROUTE and the HOLD of the first wave
        while (!step_.done()) {   // one wave, or more when the visit needs more bodies than the store has free slots
            T::Wave wave;
            if (!step_.next(&wave, why) || !visit(il, wave, &step_, xw, x, n_tok, parts, why) || !step_.release(why)) return false;
        }
        return true;
    }

    // Host pin-book hooks (I-10 one_cache.hpp).
    bool host_pin_book(long long bytes) {
        if (bytes <= 0) return false;
        const bool ok = exp_host_pin_book(bytes);
        if (ok && one_host_books() != 0) host_pin_bytes_ += bytes;
        return ok;
    }
    void host_pin_unbook(long long bytes) {
        if (bytes <= 0 || one_host_books() == 0) return;
        const long long rel = std::min(bytes, host_pin_bytes_);
        if (rel <= 0) return;
        exp_host_pin_unbook(rel);
        host_pin_bytes_ -= rel;
    }
    long long host_pin_bytes() const { return host_pin_bytes_; }

private:
    friend class RateProbe;
    static bool fail(std::string* why, const std::string& s) { if (why != nullptr) *why = s; return false; }
    // The item of a wave in driver B: its kind and the pick of the step.
    enum Kind : int { kCardPick = 0, kStagePick = 1, kLanePick = 2 };
    struct QItem : strata::one::tier::FlowItem {
        int kind = kCardPick;
        const strata::one::tier::Item* pick = nullptr;
    };
    using Flow = strata::one::tier::FlowState<QItem>;
    // The port of driver B: the copy hook (hook "copy form of a matrix": the 3 copies of a staged body into its slot) and the batch hook (the card groups and the lane batch of the
    // wave, ONE call each). The other calls do nothing (tier::FlowPortNop): no likely items, no read split, no lane post, no VRAM share.
    struct Port : strata::one::tier::FlowPortNop {
        ExpertRunner& r;
        Flow& fs;
        strata::one::tier::Step<strata::one::tier::FileStoreT>* step;
        const ExpertW& xw;
        const float* x;
        int il, n_tok;
        float* parts;
        std::vector<DevGroup>& dev;   // the scratch of the runner: the same vectors for each wave (the capacity stays)
        LaneBatch& lane;
        Port(ExpertRunner& rr, Flow& f, strata::one::tier::Step<strata::one::tier::FileStoreT>* st, const ExpertW& w, const float* xx, int l, int nt, float* pp,
             std::vector<DevGroup>& dv, LaneBatch& lb)
            : r(rr), fs(f), step(st), xw(w), x(xx), il(l), n_tok(nt), parts(pp), dev(dv), lane(lb) {
            dev.clear();
            lane.groups.clear();
            lane.rows.clear();
            lane.entries.clear();
            lane.job = one_lane_job{};
        }
        bool copy_in(QItem& q, size_t, std::string& err) {
            const strata::one::tier::Item& it = *q.pick;
            const uint8_t* m[3] = {nullptr, nullptr, nullptr};
            if (q.kind == kCardPick) {
                dev.push_back(DevGroup{it.card, it.expert, it.entries});
            } else if (q.kind == kStagePick) {
                if (it.stage >= r.stage_slots_) return fail(&err, "the route staged more experts than the stage ring has slots (max_stage)");
                const uint64_t dst = r.stage_base_ + fs.offset(fs.n_dma);
                if (!step->wait(it.expert, m, &err) || !r.stage_copy(xw, m, dst, &err)) return false;
                dev.push_back(DevGroup{dst, it.expert, it.entries});
            } else {
                if (!step->wait(it.expert, m, &err) || !r.lane_group(&lane, xw, m, it.expert, it.entries, &err)) return false;
            }
            return true;
        }
        // run_dev waits for the stream before its launch (qwen4_trunk_ops.cu, run_dev), so each stage copy out of a store slot is done before the release of the wave.
        bool batch(size_t, size_t, std::string& err) {
            if (!dev.empty() && !r.be_.run_dev(il, dev, x, n_tok, parts, &err)) return false;
            if (!lane.groups.empty()) {
                lane.finalize(il);
                if (!r.be_.run_lane(lane, x, n_tok, parts, &err)) return false;
            }
            return true;
        }
    };
    // One wave through driver B: ONE chunk (the offsets are the stage slots of the route), ONE batch.
    bool visit(int il, const strata::one::tier::Wave& wave, strata::one::tier::Step<strata::one::tier::FileStoreT>* step, const ExpertW& xw, const float* x, int n_tok, float* parts, std::string* why) {
        if (!wave.link.empty()) return fail(why, "the router gave LINK for a body in the file");
        Flow& fs = flow_;
        fs.reset();   // the flow of the last wave: the same state as a new flow, with the capacity kept
        one_stage::Chunk& chunk = chunks_[0];
        chunk.eids.clear();
        chunk.offs.clear();
        const auto add = [&](const strata::one::tier::Item& it, int kind) {
            QItem& q = fs.push_item(il, 0, 0, it.expert, 0);
            q.kind = kind;
            q.pick = &it;
            chunk.eids.push_back(it.expert);
            chunk.offs.push_back(kind == kStagePick && it.stage >= 0 ? (size_t) it.stage * (size_t) stage_slot_bytes_ : 0);
        };
        for (const auto& it : wave.card) add(it, kCardPick);
        for (const auto& it : wave.stage) add(it, kStagePick);
        for (const auto& it : wave.lane) add(it, kLanePick);
        if (fs.items.empty()) return true;
        fs.set_buffers(1, chunks_);
        fs.spec_k = 0;
        fs.spec_il = il;
        fs.spec_begin = 0;
        Port pt(*this, fs, step, xw, x, il, n_tok, parts, dev_scratch_, lane_scratch_);
        std::string err;
        const std::vector<int> none;
        if (fs.layer(pt, 0, il, 0, none, err)) return true;
        return fail(why, err);
    }
    // A body into the stage slot at dst: [gate | up | down], 3 copies.
    bool stage_copy(const ExpertW& x, const uint8_t* const m[3], uint64_t dst, std::string* why) {
        return be_.stage_put(dst, m[0], x.gate_b, why) && be_.stage_put(dst + (uint64_t) x.gate_b, m[1], x.up_b, why) && be_.stage_put(dst + (uint64_t) (x.gate_b + x.up_b), m[2], x.down_b, why);
    }
    bool lane_group(LaneBatch* b, const ExpertW& x, const uint8_t* const m[3], int expert, const std::vector<int>& entries, std::string* why) {
        if (c_.rb_gu <= 0 || c_.rb_dn <= 0)
            return fail(why, "cold experts need the CPU lane, but pair.lane.rb_gu (" + std::to_string(c_.rb_gu) + ") and pair.lane.rb_dn (" + std::to_string(c_.rb_dn) + ") are not positive: run calibration leg C3 (tools/one/calib/kit/one_calib.sh)");
        if (!c_.fmt_of_type) return fail(why, "the lane has no format table (ExpCfg::fmt_of_type)");
        const int fg = c_.fmt_of_type(x.gu_type), fd = c_.fmt_of_type(x.d_type);
        if (fg < 0 || fd < 0) return fail(why, "the lane has no row for type " + std::to_string(fg < 0 ? x.gu_type : x.d_type));
        one_lane_group lg{};
        lg.expert = expert; lg.fmt = fg; lg.fmt_dn = fd; lg.n = (int) entries.size();
        lg.units = (int) c_.ff; lg.hid = (int) c_.hidden; lg.nh = 1;
        lg.gate[0] = one_mat{m[0], row_bytes(x.gu_type, c_.hidden), nullptr, 0, (int) c_.hidden, 1.0f, 1, nullptr};
        lg.up[0] = one_mat{m[1], row_bytes(x.gu_type, c_.hidden), nullptr, 0, (int) c_.hidden, 1.0f, 1, nullptr};
        lg.down[0] = one_mat{m[2], row_bytes(x.d_type, c_.ff), nullptr, 0, (int) c_.ff, 1.0f, 1, nullptr};
        lg.act_kind = 0; lg.lim = 0.0f; lg.cap_g = 0.0f; lg.cap_u = 0.0f; lg.post_f16 = nullptr; lg.rb_gu = c_.rb_gu; lg.rb_dn = c_.rb_dn;
        std::vector<int> rows;
        for (int en : entries) rows.push_back(en / c_.n_used);
        b->groups.push_back(lg);
        b->rows.push_back(rows);
        b->entries.push_back(entries);
        return true;
    }

    ExpCfg c_;
    ExpertSet& set_;
    std::vector<const ExpertW*> ex_;
    MoeBackend& be_;
    strata::one::tier::FileStoreT* store_ = nullptr;
    uint64_t stage_base_ = 0;
    int stage_slots_ = 0;
    int64_t stage_slot_bytes_ = 0;
    long long host_pin_bytes_ = 0;
    // The scratch of the hot path (unit Q4HOT): made one time, reused by each layer of each token. ExpertRunner runs one visit at a time.
    int route_dev_ = -1;   // the switch STRATA_ONE_ROUTE_DEV, read at the first call; -1: not read yet
    std::vector<uint64_t> addrs_;
    std::vector<int32_t> ids_;
    strata::one::tier::Step<strata::one::tier::FileStoreT> step_;
    Flow flow_;
    std::vector<one_stage::Chunk> chunks_ = std::vector<one_stage::Chunk>(1);
    std::vector<DevGroup> dev_scratch_;
    LaneBatch lane_scratch_;
};

struct ProbeBufs {
    const float* x = nullptr;
    float* parts = nullptr;
    const int32_t* ids_dev = nullptr;
};
using ProbeBufsFn = std::function<bool(int n_tok, const std::vector<int32_t>& ids, ProbeBufs* out, std::string* why)>;

// The 6 U3 probe hooks (core/one_place.hpp) for one Qwen4 expert class on ExpertRunner and MoeBackend.
class RateProbe {
public:
    RateProbe(const ExpCfg& c, const ExpertSet& set, const std::vector<const ExpertW*>& layers, MoeBackend& be,
              ExpertRunner& runner, strata::one::tier::FileStoreT* store, ProbeBufsFn bufs, int il, int room)
        : c_(c), ex_(layers), be_(be), runner_(runner), store_(store), bufs_(std::move(bufs)), il_(il), room_(room) {
        if (il_ >= 0 && (size_t) il_ < ex_.size() && ex_[(size_t) il_] != nullptr) {
            const int E = ex_[(size_t) il_]->n_routed;
            for (int e = 0; e < E; ++e)
                if (set.addr(il_ * c_.n_routed + e) == 0) cold_.push_back(e);
        }
    }

    int bodies() const { return (int) cold_.size(); }

    double cpu_ms(int n, int reps) {
        if (n < 1 || reps < 1 || cold_.empty() || !bufs_ || il_ < 0 || (size_t) il_ >= ex_.size() || c_.n_used < 1) return -1.0;
        const ExpertW& xw = *ex_[(size_t) il_];
        std::vector<int> picks((size_t) n);
        for (int i = 0; i < n; ++i) picks[(size_t) i] = cold_[(cursor_cpu_ + (size_t) i) % cold_.size()];
        cursor_cpu_ = (cursor_cpu_ + (size_t) n) % cold_.size();
        Pins pins(store_, il_);
        std::vector<std::array<const uint8_t*, 3>> mats((size_t) n);
        for (int i = 0; i < n; ++i)
            if (!pins.get(xw, picks[(size_t) i], mats[(size_t) i].data())) return -1.0;
        LaneBatch batch;
        std::string w;
        std::vector<int> grouped;
        for (int i = 0; i < n; ++i) {
            auto it = std::find(grouped.begin(), grouped.end(), picks[(size_t) i]);
            if (it == grouped.end()) {
                grouped.push_back(picks[(size_t) i]);
                std::vector<int> ent = {i};
                for (int j = i + 1; j < n; ++j)
                    if (picks[(size_t) j] == picks[(size_t) i]) ent.push_back(j);
                if (!runner_.lane_group(&batch, xw, mats[(size_t) i].data(), picks[(size_t) i], ent, &w)) return -1.0;
            }
        }
        batch.finalize(il_);
        const int n_tok = std::max(1, (n + c_.n_used - 1) / c_.n_used);
        std::vector<int32_t> ids((size_t) n_tok * (size_t) c_.n_used, (int32_t) cold_[0]);
        ProbeBufs pb;
        if (!bufs_(n_tok, ids, &pb, &w)) return -1.0;
        std::vector<double> ts;
        ts.reserve((size_t) reps);
        for (int r = 0; r < reps; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!be_.run_lane(batch, pb.x, n_tok, pb.parts, &w)) return -1.0;
            ts.push_back(ms_since(t0));
        }
        return median_ms(ts);
    }

    double stage_ms(int n, int reps) {
        if (n < 1 || reps < 1 || cold_.empty() || runner_.stage_slots_ < 1 || runner_.stage_base_ == 0 || il_ < 0 || (size_t) il_ >= ex_.size()) return -1.0;
        const ExpertW& xw = *ex_[(size_t) il_];
        std::vector<int> picks((size_t) n);
        for (int i = 0; i < n; ++i) picks[(size_t) i] = cold_[(cursor_stage_ + (size_t) i) % cold_.size()];
        cursor_stage_ = (cursor_stage_ + (size_t) n) % cold_.size();
        Pins pins(store_, il_);
        std::vector<std::array<const uint8_t*, 3>> mats((size_t) n);
        for (int i = 0; i < n; ++i)
            if (!pins.get(xw, picks[(size_t) i], mats[(size_t) i].data())) return -1.0;
        std::string w;
        std::vector<double> ts;
        ts.reserve((size_t) reps);
        for (int r = 0; r < reps; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < n; ++i) {
                const int slot = i % runner_.stage_slots_;
                const uint64_t dst = runner_.stage_base_ + (uint64_t) slot * (uint64_t) runner_.stage_slot_bytes_;
                if (!runner_.stage_copy(xw, mats[(size_t) i].data(), dst, &w)) return -1.0;
            }
            if (!be_.sync(&w)) return -1.0;
            ts.push_back(ms_since(t0));
        }
        return median_ms(ts);
    }

    double card_ms(int n) {
        if (n == 0) return 0.0;
        if (n < 0 || n > room_ || n > runner_.stage_slots_ || n > (int) cold_.size() || runner_.stage_base_ == 0 || !bufs_ || c_.n_used < 1) return -1.0;
        const int n_tok = std::max(1, (n + c_.n_used - 1) / c_.n_used);
        std::vector<int32_t> ids((size_t) n_tok * (size_t) c_.n_used, (int32_t) cold_[0]);
        ProbeBufs pb;
        std::string w;
        if (!bufs_(n_tok, ids, &pb, &w)) return -1.0;
        std::vector<DevGroup> dev;
        dev.reserve((size_t) n);
        for (int i = 0; i < n; ++i) {
            const uint64_t addr = runner_.stage_base_ + (uint64_t) i * (uint64_t) runner_.stage_slot_bytes_;
            dev.push_back(DevGroup{addr, cold_[(size_t) i], {i}});
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (!be_.run_dev(il_, dev, pb.x, n_tok, pb.parts, &w) || !be_.sync(&w)) return -1.0;
        return ms_since(t0);
    }

    double disk_ms() {
        if (store_ == nullptr || cold_.empty()) return 0.0;
        int e = -1;
        for (size_t i = cold_.size(); i-- > 0;)
            if (store_->find(il_, cold_[i]) < 0) { e = cold_[i]; break; }
        if (e < 0) return 0.0;
        std::vector<char> ok;
        const auto t0 = std::chrono::steady_clock::now();
        const bool good = store_->ensure(il_, &e, 1, ok);
        const double ms = ms_since(t0);
        store_->release(il_, &e, 1, ok);
        return good && !ok.empty() && ok[0] ? ms : 0.0;
    }

    double token_ms(const OnePairRates& r) {
        if (cold_.empty() || !bufs_ || c_.n_used < 1) return -1.0;
        std::vector<int32_t> ids((size_t) c_.n_used);
        for (int j = 0; j < c_.n_used; ++j) ids[(size_t) j] = cold_[(size_t) j % cold_.size()];
        ProbeBufs pb;
        std::string w;
        if (!bufs_(1, ids, &pb, &w)) return -1.0;
        const auto t0 = std::chrono::steady_clock::now();
        if (!runner_.run_rates(il_, 1, pb.x, pb.ids_dev, pb.parts, &r, &w) || !be_.sync(&w)) return -1.0;
        return ms_since(t0);
    }

private:
    struct Pins {
        strata::one::tier::FileStoreT* st = nullptr;
        int layer = 0;
        std::vector<int> qslots, ensured;
        std::vector<char> eok;
        Pins(strata::one::tier::FileStoreT* s, int l) : st(s), layer(l) {}
        ~Pins() {
            if (st != nullptr) {
                for (int s : qslots) st->unpin_quiet(s);
                if (!ensured.empty()) st->release(layer, ensured.data(), (int) ensured.size(), eok);
            }
        }
        bool get(const ExpertW& x, int e, const uint8_t* m[3]) {
            if (st != nullptr) {
                const int s = st->pin_quiet(layer, e);
                if (s >= 0) {
                    qslots.push_back(s);
                    for (int r = 0; r < 3; ++r) m[r] = st->slot_mat_s4(s, r);
                    return true;
                }
            }
            if (x.gate != nullptr && x.up != nullptr && x.down != nullptr) {
                const int64_t k = e;
                m[0] = x.gate + k * x.gate_b; m[1] = x.up + k * x.up_b; m[2] = x.down + k * x.down_b;
                return true;
            }
            if (st != nullptr) {
                std::vector<char> ok;
                if (st->ensure(layer, &e, 1, ok) && !ok.empty() && ok[0]) {
                    ensured.push_back(e);
                    eok.push_back(ok[0]);
                    const int s = st->find(layer, e);
                    if (s >= 0) {
                        for (int r = 0; r < 3; ++r) m[r] = st->slot_mat_s4(s, r);
                        return true;
                    }
                }
            }
            return false;
        }
    };
    static double ms_since(std::chrono::steady_clock::time_point t0) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return ms > 0.0 ? ms : 1e-6;
    }
    static double median_ms(std::vector<double>& ts) {
        if (ts.empty()) return -1.0;
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    }

    ExpCfg c_;
    std::vector<const ExpertW*> ex_;
    MoeBackend& be_;
    ExpertRunner& runner_;
    strata::one::tier::FileStoreT* store_;
    ProbeBufsFn bufs_;
    int il_ = 0, room_ = 0;
    std::vector<int> cold_;
    size_t cursor_cpu_ = 0, cursor_stage_ = 0;
};

}  // namespace qwen4
