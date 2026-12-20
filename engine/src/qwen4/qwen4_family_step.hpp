// qwen4_family_step.hpp - E4 unit Q-STEP (rulings desk/qwen4/plan/rulings/ESC-Q-MEM.md section 5, ESC-Q-EXP.md section 4.4, ESC-PORT-HOLES.md sections 2.1, 2.2, 2.4). ASD-STE100. Host header, C++17, no card type.
// CardOps: the ONE class that fills FamilyOps (qwen4_family.hpp). It holds the 3 parts of Q-MEM (KvCard, HeadState) and the expert set of Q-EXP as members and calls them. It holds no lever body:
//   each scheduler, KV, mover, chain and drafter decision is a core call (the core Step makes the room and the length before step: ESC-Q-MEM fact 7; the core chain and the core mover call the family).
// What stays on the card side (StepDevice, defined by the .cu): the tensors, the trunk buffers, the trunk pass and the commit of the card state of the slots. The host logic here is tested with a recording StepDevice.
// Overridden for KV-SHARE (unit KV-SHARE, X.8.3 item 2): can_image, save, restore serialize all non-paged state kinds.
// Thread rule (ESC-Q-EXP 4.4, decided here): the table of ExpertSet needs no lock. The reclaim (the admit hook) and the return (the idle hook) run in the serve loop thread, like step: Serve::run reads the lines with
//   in.poll / in.wait_next and calls handle() in the same thread (core/one_serve_slots.hpp:345-349, accept hook at :442); the only other thread of the core serve code is the reader of the input lines (:107-117), which
//   only pushes lines into a queue; the CPU lane threads (core/one_lane_pool.hpp) compute with raw pointers of the mapped file and do not read the table.
#pragma once

#include <unistd.h>   // before the core headers (one_lane.hpp: environ)

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <system_error>
#include <vector>

#include "qwen4_family_exp.hpp"   // first of the Qwen4 headers: it includes qwen4_moe_mover.hpp, which includes <unistd.h> before one_place.hpp
#include "qwen4_family.hpp"
#include "qwen4_sched_batch.hpp"  // BatchPlan, Seg (the plan of one trunk pass), ple_prev_rows: used, not copied
#include "../one/core/one_session_mem.hpp"

namespace qwen4 {

// ---- the QSA shapes from the dims (ESC-Q-MEM fact 11: one page = one indexer block) -------------------------------------------------------------------------------------------------
inline strata::kernels::QsaShapes step_qsa_shapes(const TrunkDims& d, int idx_block) {
    strata::kernels::QsaShapes s;
    s.n_head = d.attn_heads; s.n_head_kv = d.attn_kv_heads; s.head_dim = d.attn_key_len; s.n_rot = d.rope_dim;
    s.idx_n_head = d.idx_heads; s.idx_dim = d.idx_key_len; s.idx_block = idx_block; s.idx_top_k = d.idx_top_k;
    s.page_size = idx_block;
    return s;
}

// ---- the data rows that the family reads at open (ESC-Q-EXP 4.4): the pair rates from the switches STRATA_ONE_PAIR_LANE and STRATA_ONE_PAIR_STAGE, the rows pair.route.max_stage, pair.lane.rb_gu, pair.lane.rb_dn,
// pair.picks_file. A row with no source is ABSENT (ESC-Q-EXP section 5): absent = 0, no lane rates, no picks file. A row that is there and not a whole number is refused with its name.
struct StepRows {
    std::string lane_txt, stage_txt, picks_file;
    bool has_lane = false, has_stage = false;
    long long max_stage = 0;
    int rb_gu = 0, rb_dn = 0;
};
inline bool step_rows_read(const strata_oc_facts* f, StepRows* r, std::string* why) {
    *r = StepRows();
    const char* lane = strata_one_env("STRATA_ONE_PAIR_LANE");
    if (lane != nullptr && lane[0] != '\0') { r->lane_txt = lane; r->has_lane = true; }
    const char* stage = strata_one_env("STRATA_ONE_PAIR_STAGE");
    if (stage != nullptr && stage[0] != '\0') { r->stage_txt = stage; r->has_stage = true; }
    if (f == nullptr) return true;
    auto whole = [&](const char* key, long long* out) -> bool {
        if (strata_oc_get(f, key) == nullptr) return true;
        double v = 0.0;
        if (!strata_oc_get_dbl(f, key, &v) || v < 0.0 || v > (double) INT32_MAX || v != std::floor(v)) {
            if (why != nullptr) *why = std::string("the row ") + key + " is \"" + strata_oc_get(f, key) + "\", not a whole number in 0 .. INT32_MAX";
            return false;
        }
        *out = (long long) v;
        return true;
    };
    long long gu = 0, dn = 0;
    if (!whole("pair.route.max_stage", &r->max_stage) || !whole("pair.lane.rb_gu", &gu) || !whole("pair.lane.rb_dn", &dn)) return false;
    r->rb_gu = (int) gu; r->rb_dn = (int) dn;
    const char* pk = strata_oc_get(f, "pair.picks_file");
    if (pk != nullptr) r->picks_file = pk;
    return true;
}

// ---- the PLE tokens of the slots -----------------------------------------------------------------------------------------------------------------------------------------------------------
// The PLE rows of a window need the n_prev tokens before it (ple_prev_rows of qwen4_sched_batch.hpp). The family keeps the last n_prev COMMITTED tokens of each slot. A verify window is pending until commit(slot, n_keep);
// a plain window is committed at once. A window must start at the committed length of the slot.
class PleSeq {
public:
    void init(int max_slots, int n_prev) { n_prev_ = n_prev; sl_.assign((size_t) std::max(0, max_slots), Slot()); }
    void reset(int slot) { if (in_range(slot)) sl_[(size_t) slot] = Slot(); }
    int64_t len(int slot) const { return in_range(slot) ? sl_[(size_t) slot].len : 0; }
    int n_prev() const { return n_prev_; }
    // out: [n, n_prev] (-1 where there is no token). false: the window does not start at the committed length.
    bool prev(int slot, int64_t p0, const int32_t* tok, int n, int32_t* out, std::string* why) const {
        if (!in_range(slot)) { if (why != nullptr) *why = "slot " + std::to_string(slot) + " is out of range of the PLE tokens"; return false; }
        const Slot& s = sl_[(size_t) slot];
        if (p0 != s.len) {
            if (why != nullptr) *why = "slot " + std::to_string(slot) + ": the window starts at position " + std::to_string((long long) p0) + ", the committed length is " + std::to_string((long long) s.len) + " (the PLE tokens before it)";
            return false;
        }
        ple_prev_rows(s.tail.data(), (int64_t) s.tail.size(), tok, n, n_prev_, out);
        return true;
    }
    // The window of the last step of the slot. verify: it stays pending until commit.
    void window(int slot, int64_t p0, const int32_t* tok, int n, bool verify) {
        if (!in_range(slot)) return;
        Slot& s = sl_[(size_t) slot];
        s.pend_p0 = p0; s.pend.assign(tok, tok + n);
        if (!verify) commit(slot, n);
    }
    // The first n_keep tokens of the pending window are committed.
    void commit(int slot, int n_keep) {
        if (!in_range(slot)) return;
        Slot& s = sl_[(size_t) slot];
        const int n = std::min<int>(n_keep, (int) s.pend.size());
        if (n < 1) return;
        s.tail.insert(s.tail.end(), s.pend.begin(), s.pend.begin() + n);
        if ((int) s.tail.size() > n_prev_) s.tail.erase(s.tail.begin(), s.tail.end() - n_prev_);
        s.len = s.pend_p0 + n;
        s.pend.clear();
    }
    void export_slot(int slot, std::vector<uint8_t>* out) const {
        out->clear();
        if (!in_range(slot)) return;
        const Slot& s = sl_[(size_t) slot];
        const int32_t tn = (int32_t) s.tail.size();
        out->resize(sizeof(int64_t) + sizeof(int32_t) + (size_t) tn * sizeof(int32_t));
        uint8_t* p = out->data();
        std::memcpy(p, &s.len, sizeof(int64_t)); p += sizeof(int64_t);
        std::memcpy(p, &tn, sizeof(int32_t)); p += sizeof(int32_t);
        if (tn > 0) std::memcpy(p, s.tail.data(), (size_t) tn * sizeof(int32_t));
    }
    bool import_slot(int slot, int64_t pos, const uint8_t* src, size_t n) {
        if (!in_range(slot) || src == nullptr) return false;
        const size_t hdr = sizeof(int64_t) + sizeof(int32_t);
        if (n < hdr) return false;
        int64_t slen = 0; int32_t tn = 0;
        std::memcpy(&slen, src, sizeof(int64_t));
        std::memcpy(&tn, src + sizeof(int64_t), sizeof(int32_t));
        if (slen != pos || tn < 0 || tn > n_prev_ || n != hdr + (size_t) tn * sizeof(int32_t)) return false;
        Slot& s = sl_[(size_t) slot];
        s = Slot();
        s.len = slen;
        if (tn > 0) {
            s.tail.resize((size_t) tn);
            std::memcpy(s.tail.data(), src + hdr, (size_t) tn * sizeof(int32_t));
        }
        return true;
    }
private:
    struct Slot { int64_t len = 0, pend_p0 = 0; std::vector<int32_t> tail, pend; };
    bool in_range(int slot) const { return slot >= 0 && slot < (int) sl_.size(); }
    int n_prev_ = 0;
    std::vector<Slot> sl_;
};

// ---- the card side ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
// What a trunk pass gives back. The host rows are n_logits rows of vocab floats (the out rows in batch order). tok and finite: empty, or n_logits values (the card token and its finite flag, ESC-PORT-HOLES 2.1).
// taps: the device pointer of the rows of the stream after the last trunk layer (hc_dim floats each, in batch order), or NULL.
// L7: a device that holds no host wait in trunk_pass (a graph capture of the step needs it) gives the vectors with their sizes and fills their values later, in step_finish (below).
struct StepResult {
    std::vector<float> logits;
    std::vector<int32_t> tok;
    std::vector<uint8_t> finite;
    const void* taps = nullptr;
};

// The device calls that are not a part of Q-MEM (KvCard, HeadState) or of Q-EXP (ExpertSet, ExpertRunner). qwen4_family_step.cu defines CardDev; a desk test records.
class StepDevice {
public:
    virtual ~StepDevice() = default;
    // The bytes of one indexer snapshot (qsa_idx_snap_bytes, the device half of qwen4_trunk.cuh).
    virtual int64_t snap_bytes(const strata::kernels::QsaShapes& s) const = 0;
    // The lane format id of a file type of a routed expert (-1: no row).
    virtual int lane_fmt_of_type(int ggml_type) const = 0;
    // The tensors of the file (the core loader), the trunk buffers, the card state of max_slots slots (GDN, PLE), the expert backend. Not the hooks: they need the expert runner.
    virtual bool open_weights(const TrunkDims& d, const strata::kernels::QsaShapes& shapes, int max_slots, std::string* why) = 0;
    virtual std::vector<const ExpertW*> expert_layers() const = 0;   // the n_trunk layers and then the MTP block
    // (unit U4) The model files that ExpertW::file names; the core store reads the cold experts from them. Empty: no store, the cold experts come from the mapped view.
    virtual std::vector<std::string> model_files() const { return {}; }
    virtual MoeBackend* moe_backend() = 0;
    // The CPU lane of the core (pinned workers), started for calibration or when a cold expert can run on it. It is the call of the core lane module.
    virtual bool lane_start(std::string* why) = 0;
    virtual int lane_threads() const { return 1; }
    // Temporary calibration buffers on the device (or host in tests) for the U3/U7 start probe.
    virtual bool probe_bufs(int n_tok, const std::vector<int32_t>& ids, ProbeBufs* out, std::string* why) {
        (void) n_tok; (void) ids; (void) out; (void) why;
        return false;
    }
    virtual void probe_free() {}
    // The hooks and the MTP engine: they need the expert runner and the KV state of the slots (kv.slot_state(slot) after bind_kv).
    virtual bool open_trunk(MoeRunner& moe, const KvCard& kv, std::string* why) = 0;
    virtual MtpEngine* mtp_engine() = 0;   // NULL when m.drafter.layers is 0
    virtual void close() = 0;
    virtual bool slot_clear(int slot, std::string* why) = 0;   // the GDN and PLE state of the slot is zero
    // One pass of the trunk for the plan. row_tok [m_total]; ple_prev [m_total, n_prev] (empty when the trunk has no PLE layer); row_want [m_total] (0, 1, 2).
    virtual bool trunk_pass(const BatchPlan& plan, const std::vector<int32_t>& row_tok, const std::vector<int32_t>& ple_prev, const std::vector<int>& row_want, bool want_taps, StepResult* res, std::string* why) = 0;
    // The card part of commit(slot, n_keep): the GDN replay, the PLE history, the indexer state.
    virtual bool commit_slot(int slot, int n_keep, std::string* why) = 0;
    // The non-paged device state of one slot (gdn, ple_history, mtp_head): host <-> card for KV-SHARE.
    virtual bool slot_save(int slot, void* dst, size_t cap, size_t* used, std::string* why) = 0;
    virtual bool slot_restore(int slot, const void* src, size_t n, std::string* why) = 0;
    // L7: the card stream of the family (NULL = none).
    virtual void* card_stream() const { return nullptr; }
    // L7: runs ONCE after the family step, outside any graph capture: the one wait for the stream, then the host rows that trunk_pass left open.
    virtual bool step_finish(std::string* why) { (void) why; return true; }
    // L7b GRAPH-REPLAY: the host half of trunk_pass for a REPLAY of a graph that trunk_pass made. It writes the fixed buffers that the nodes of the graph read (the token stage, the position and plan stage,
    // the PLE rows), makes the host rows of THIS step (sizes, and the rows that step_finish fills) and starts no kernel. false: this device does not replay.
    virtual bool replay_stage(const BatchPlan& plan, const std::vector<int32_t>& row_tok, const std::vector<int32_t>& ple_prev, const std::vector<int>& row_want, bool want_taps, StepResult* res, std::string* why) {
        (void) plan; (void) row_tok; (void) ple_prev; (void) row_want; (void) want_taps; (void) res;
        if (why != nullptr) *why = "this device has no graph replay";
        return false;
    }
};

class CardOps : public FamilyOps {
public:
    using RowsFn = std::function<bool(StepRows*, std::string*)>;
    explicit CardOps(StepDevice* dev, RowsFn rows = RowsFn()) : dev_(dev), rows_(std::move(rows)) {
        if (!rows_) rows_ = [](StepRows* r, std::string* why) { return step_rows_read(strata_one_params_facts(), r, why); };
    }
    void set_port(strata_family* p) { port_ = p; }
    void set_facts(strata_oc_facts* f) { facts_ = f; }
    strata_family* port() const { return port_; }
    ExpertSet& expert_set() { return set_; }
    const ExpCfg& exp_cfg() const { return cfg_; }
    HeadState* head() const { return head_.get(); }
    const KvCard& kv() const { return kv_; }
    const strata::one::tier::FileStore& file_store() const { return store_; }
    const PleSeq& ple() const { return ple_; }
    const TrunkDims& dims() const { return d_; }
    int idx_block() const { return idx_block_; }
    bool is_open() const { return open_; }
    // The card bytes that bind_kv allocates after the core read the card (the state of all slots that KvCard holds): the .cu uses it in strata_one_dev_read.
    int64_t kv_state_bytes() const {
        if (port_ == nullptr) return 0;
        return kv_slot_state_bytes(d_, idx_block_, port_->max_ctx, (int) d_.m_forest_cap, snap_b_) * (int64_t) port_->max_slots;
    }
    void set_store_opt(strata::one::tier::FileStore::Opt o) { store_opt_ = std::move(o); }

    // ---- open, close --------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    bool open(const strata_reader* file, const TrunkDims& d, std::string* why) override {
        if (port_ == nullptr) return no(why, "CardOps has no port (set_port)");
        if (file == nullptr) return no(why, "no file");
        if (port_->max_slots < 1 || port_->max_ctx < 2) return no(why, "the core did not set strata_family.max_slots and max_ctx before open");
        if (idx_block_ < 1) return no(why, "open before spec: idx_state_bytes was not called (the indexer block is not known)");
        const int ib = idx_block_;
        if (open_) close();
        idx_block_ = ib;
        StepRows rows;
        if (!rows_(&rows, why)) return false;
        d_ = d;
        shapes_ = step_qsa_shapes(d, idx_block_);
        snap_b_ = dev_->snap_bytes(shapes_);
        const int ms = port_->max_slots;
        std::string w;
        if (!dev_->open_weights(d, shapes_, ms, &w)) return fail_open(why, w);
        // the expert set: the 41 layers (the 40 trunk layers and the MTP block as the last one) on the pool of the core (ESC-Q-EXP OPEN-1, OPEN-2)
        const std::vector<const ExpertW*> layers = dev_->expert_layers();
        cfg_ = ExpCfg();
        cfg_.n_layers = (int) (d.n_trunk + d.drafter_layers);
        cfg_.n_routed = (int) d.n_routed; cfg_.n_used = (int) d.n_used; cfg_.hidden = d.hidden; cfg_.ff = d.ffn;
        cfg_.rb_gu = rows.rb_gu; cfg_.rb_dn = rows.rb_dn;
        cfg_.rates_ok = rows.has_lane && exp_rates(rows.lane_txt.c_str(), rows.has_stage ? rows.stage_txt.c_str() : nullptr, rows.max_stage, &cfg_.rates);
        StepDevice* dev = dev_;
        cfg_.fmt_of_type = [dev](int t) { return dev->lane_fmt_of_type(t); };
        MoeBackend* be = dev_->moe_backend();
        if (be == nullptr) return fail_open(why, "the device gives no expert backend");
        if (!set_.init(cfg_, layers, (int) d.drafter_layers, rows.picks_file.empty() ? nullptr : rows.picks_file.c_str(), be, &w)) return fail_open(why, "the expert set: " + w);
        runner_.reset(new ExpertRunner(cfg_, set_, layers, *be));
        if (!runner_->init_stage((int) rows.max_stage, &w)) return fail_open(why, "the expert runner: " + w);
        // (unit U4) the core store over the model files (core/one_store.hpp). It gives a cold expert in RAM; a miss reads the SSD. No store: the mapped view, as before.
        const std::vector<std::string> files = dev_->model_files();
        if (!files.empty()) {
            if (store_.open(exp_file_rows(layers, files, cfg_.n_routed), store_opt_, &w)) runner_->set_store(store_.get());
            else std::fprintf(stderr, "[qwen4] no core store (%s): the cold experts come from the mapped model files\n", w.c_str());
        }
        // Calibration can dispatch cold jobs before first_fill. Otherwise wait for the core pool at slot_open.
        if (rows.max_stage > 0) {
            if (!start_lane(&w)) return fail_open(why, w);
            calibrate_rates(rows, layers, files, be);
        }
        if (!dev_->open_trunk(*runner_, kv_, &w)) return fail_open(why, w);
        if (d.drafter_layers > 0) {
            MtpEngine* e = dev_->mtp_engine();
            if (e == nullptr) return fail_open(why, "m.drafter.layers is " + std::to_string((long long) d.drafter_layers) + " but the device gives no MTP engine");
            head_.reset(new HeadState(*e, ms, (int) d.m_forest_cap, d.hc_dim()));
        }
        ple_.init(ms, d.n_ple() > 0 ? (int) (d.ple_ngram - 1) : 0);
        open_ = true;
        return true;
    }
    void close() override {
        reset_open_state();
        kv_.close();
        table_ = nullptr;
        kv_ok_ = false;
        kv_err_.clear();
        idx_block_ = 0;
    }
    // Runs after the core set kv_table and kv_base (one_main.cpp, before the first slot_open). It opens KvCard with the port fields. A refusal text is kept: slot_open then returns false with it.
    void bind_kv(const void* table) override {
        kv_.close();
        kv_err_.clear();
        table_ = nullptr;
        kv_ok_ = false;
        if (table == nullptr) { kv_err_ = "the core gave no block table (strata_family.kv_table is NULL)"; return; }
        if (!open_ || port_ == nullptr) { kv_err_ = "bind_kv before open"; return; }
        table_ = static_cast<const strata::one::SessionMem*>(table);
        const strata::one::SessionMem::Cfg& tc = table_->cfg();
        const int fmt = tc.dev_fmt >= 0 ? tc.dev_fmt : tc.fmt;   // ONE pool, ONE format
        KvCardCfg c;
        c.d = d_; c.shapes = shapes_; c.fmt = fmt; c.align = tc.align; c.max_slots = port_->max_slots; c.win_rows = (int) d_.m_forest_cap;
        c.max_ctx = port_->max_ctx; c.table_block_b = table_->block_bytes(fmt); c.snap_b = snap_b_;
        c.kv_base = port_->kv_base;   // KV_BASE
        std::string w;
        if (!kv_.open(c, &w)) { kv_err_ = w; return; }
        kv_ok_ = true;
    }

    // ---- the spec rows ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    int64_t idx_state_bytes(const TrunkDims& d, int idx_block) override {
        d_ = d;
        idx_block_ = idx_block;
        if (port_ == nullptr || port_->max_ctx < 1) return 0;
        shapes_ = step_qsa_shapes(d, idx_block);
        snap_b_ = dev_->snap_bytes(shapes_);
        return kv_slot_state_bytes(d, idx_block, port_->max_ctx, (int) d.m_forest_cap, snap_b_);
    }
    int64_t head_state_bytes(const TrunkDims& d, int) override { return head_slot_state_bytes(d, (int) d.m_forest_cap); }
    bool can_image() override { return true; }
    int save(int slot, int64_t pos, void* image) override {
        if (!open_ || !kv_ok_ || port_ == nullptr || slot < 0 || slot >= port_->max_slots || pos < 0 || image == nullptr) return -1;
        const int64_t cap = image_cap();
        if (cap < (int64_t) sizeof(ImgHdr)) return -1;
        uint8_t* const p = static_cast<uint8_t*>(image);
        size_t dev_n = 0;
        std::string w;
        if (!dev_->slot_save(slot, p + sizeof(ImgHdr), (size_t) cap - sizeof(ImgHdr), &dev_n, &w)) return -1;
        std::vector<uint8_t> ple_b, head_b;
        ple_.export_slot(slot, &ple_b);
        if (head_) head_->export_meta(slot, &head_b);
        // CFIX rank 4: the indexer state goes straight into the image after the device, PLE and head parts; it holds the pooled rows of the used blocks only (KvCard::image_bytes).
        const uint64_t kv_room = (uint64_t) sizeof(ImgHdr) + (uint64_t) dev_n + (uint64_t) ple_b.size() + (uint64_t) head_b.size();
        if (kv_room > (uint64_t) cap) return -1;
        const size_t kv_off = sizeof(ImgHdr) + dev_n + ple_b.size();
        size_t kv_n = 0;
        if (!kv_.save_slot(slot, pos, p + kv_off, (size_t) cap - (size_t) kv_room, &kv_n, nullptr) || kv_n == 0) return -1;   // KV_SAVE
        const uint64_t total = kv_room + (uint64_t) kv_n;
        if (total > (uint64_t) cap) return -1;
        size_t off = sizeof(ImgHdr) + dev_n;
        if (!ple_b.empty()) { std::memcpy(p + off, ple_b.data(), ple_b.size()); off += ple_b.size(); }
        off += kv_n;
        if (!head_b.empty()) { std::memcpy(p + off, head_b.data(), head_b.size()); off += head_b.size(); }
        ImgHdr h;
        h.pos = pos; h.dev_n = (uint64_t) dev_n; h.ple_n = (uint64_t) ple_b.size();
        h.kv_n = (uint64_t) kv_n; h.head_n = (uint64_t) head_b.size(); h.total_b = total;
        std::memcpy(p, &h, sizeof(h));
        return 0;
    }
    // Q4SAVE r2 minor 1: the used bytes of an image that save made = total_b of its header (the core keeps only these bytes; restore reads only these bytes).
    int64_t image_used(const void* image) override {
        if (image == nullptr) return -1;
        ImgHdr h;
        std::memcpy(&h, image, sizeof(h));
        if (h.magic != kImgMagic || h.ver != 1 || h.total_b < (uint64_t) sizeof(ImgHdr)) return -1;
        const int64_t cap = image_cap();
        if (cap < (int64_t) sizeof(ImgHdr) || h.total_b > (uint64_t) cap) return -1;
        return (int64_t) h.total_b;
    }
    int restore(int slot, int64_t pos, const void* image) override {
        if (!open_ || !kv_ok_ || port_ == nullptr || slot < 0 || slot >= port_->max_slots || pos < 0 || image == nullptr) return -1;
        const int64_t cap = image_cap();
        if (cap < (int64_t) sizeof(ImgHdr)) return -1;
        const uint8_t* const p = static_cast<const uint8_t*>(image);
        ImgHdr h;
        std::memcpy(&h, p, sizeof(h));
        if (h.magic != kImgMagic || h.ver != 1 || h.pos != pos || h.kv_n == 0) return -1;
        if (head_ && h.head_n == 0) return -1;
        if (h.total_b > (uint64_t) cap) return -1;
        if ((uint64_t) sizeof(ImgHdr) + h.dev_n + h.ple_n + h.kv_n + h.head_n != h.total_b) return -1;
        std::string w;
        size_t off = sizeof(ImgHdr);
        if (!dev_->slot_restore(slot, p + off, (size_t) h.dev_n, &w)) return -1;
        off += (size_t) h.dev_n;
        if (!ple_.import_slot(slot, pos, p + off, (size_t) h.ple_n)) return -1;   // PLE_RESTORE
        off += (size_t) h.ple_n;
        if (!kv_.restore_slot(slot, pos, p + off, (size_t) h.kv_n, &w)) return -1;   // KV_RESTORE
        off += (size_t) h.kv_n;
        if (head_ && !head_->import_meta(slot, pos, p + off, (size_t) h.head_n)) return -1;   // HEAD_RESTORE
        return 0;
    }

    // ---- the slots ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    bool slot_open(int slot, std::string* why) override {
        std::string w;
        if (!open_) return no(why, "the family is not open");
        if (slot < 0 || slot >= port_->max_slots) return no(why, "the slot is outside 0 .. max_slots - 1 (" + std::to_string(port_->max_slots - 1) + ")");
        if (!kv_err_.empty()) return no(why, kv_err_);
        if (table_ == nullptr || !kv_ok_) return no(why, "the core gave no block table (strata_family.kv_table is NULL)");
        if (!set_.ready(port_, &w)) return no(why, w);   // READY_CHECK
        // Count the published addresses of the entire layout, including MTP, even when drafting is off.
        if ((!table_->cfg().experts_fixed || set_.on_card() != set_.layout().rows.size()) && !start_lane(why)) return false;
        if (!dev_->slot_clear(slot, &w)) return no(why, w);
        if (head_) head_->reset(slot);
        ple_.reset(slot);
        return true;
    }
    void slot_reset(int slot) override {
        if (kv_ok_) kv_.reset_slot(slot);
        std::string w;
        dev_->slot_clear(slot, &w);
        if (head_) head_->reset(slot);
        ple_.reset(slot);
    }

    // ---- step -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    // The core Step made the room and the length before this call (ESC-Q-MEM fact 7). The family never changes the table. A write to a position with no block is refused here: the append kernel would use the identity row (fact 5).
    // L7b: the host half of a step. It checks the batch, makes the plan, the PLE predecessors and the page table of each slot (the copy is async on the stream: KvCard::sync_slot).
    // A graph REPLAY calls it again before the launch (replay_stage below), so the host work of the step is the same code in the capture and in each replay.
    struct StepStage {
        BatchPlan plan;
        std::vector<int32_t> tok, ple_prev;
        std::vector<int> want;
        int n_out = 0;
    };
    bool stage_host(const strata_fam_batch& b, StepStage* st, std::string* why) {
        if (!open_) return no(why, "the family is not open");
        if (!kv_err_.empty()) return no(why, kv_err_);
        if (table_ == nullptr || !kv_ok_) return no(why, "the core gave no block table (strata_family.kv_table is NULL)");
        std::string w;
        BatchPlan& plan = st->plan;
        std::vector<int32_t>& tok = st->tok;
        std::vector<int>& want = st->want;
        std::vector<int32_t>& ple_prev = st->ple_prev;
        tok.assign((size_t) b.n, 0);
        want.assign((size_t) b.n, 0);
        std::set<int> seen;
        int n_out = 0;
        for (int i = 0; i < b.n; ++i) {
            const strata_fam_row& r = b.rows[i];
            if (r.pos >= port_->max_ctx) return no(why, "row " + std::to_string(i) + ": the position " + std::to_string((long long) r.pos) + " is not below max_ctx " + std::to_string((long long) port_->max_ctx));
            if (!table_->is_open(r.slot)) return no(why, "row " + std::to_string(i) + ": slot " + std::to_string(r.slot) + " is not open in the block table");
            if (r.pos >= table_->capacity(r.slot))
                return no(why, "row " + std::to_string(i) + ": slot " + std::to_string(r.slot) + " has no block for the position " + std::to_string((long long) r.pos) + " (it holds " + std::to_string((long long) table_->capacity(r.slot)) + " positions)");
            tok[(size_t) i] = r.tok;
            want[(size_t) i] = r.want_logits;
            if (r.want_logits != STRATA_FAM_WANT_NONE) ++n_out;
            if (!plan.segs.empty() && plan.segs.back().slot == r.slot && r.pos == plan.segs.back().pos0 + plan.segs.back().rows) {
                ++plan.segs.back().rows;
                continue;
            }
            if (!seen.insert(r.slot).second) return no(why, "row " + std::to_string(i) + ": the rows of slot " + std::to_string(r.slot) + " are not one run at consecutive positions");
            Seg s;
            s.slot = r.slot; s.row0 = i; s.rows = 1; s.pos0 = r.pos; s.p0 = r.pos; s.verify = r.verify != 0;
            plan.segs.push_back(s);
        }
        plan.m_total = b.n;
        plan.row_slot.resize((size_t) b.n);
        plan.row_pos.resize((size_t) b.n);
        for (Seg& s : plan.segs) {
            if (s.verify && s.rows > d_.m_forest_cap) return no(why, "verify segment rows (" + std::to_string(s.rows) + ") exceed m.reserve.m_forest_cap (" + std::to_string((long long) d_.m_forest_cap) + ")");
            s.depth = s.verify ? s.rows - 1 : 0;
            for (int k = 0; k < s.rows; ++k) { plan.row_slot[(size_t) (s.row0 + k)] = s.slot; plan.row_pos[(size_t) (s.row0 + k)] = s.pos0 + k; }
        }
        const int np = ple_.n_prev();
        if (np > 0) {
            ple_prev.assign((size_t) b.n * (size_t) np, -1);
            for (const Seg& s : plan.segs)
                if (!ple_.prev(s.slot, s.pos0, tok.data() + s.row0, s.rows, ple_prev.data() + (size_t) s.row0 * (size_t) np, &w)) return no(why, w);
        }
        for (const Seg& s : plan.segs) if (!kv_.sync_slot(s.slot, table_->blocks(s.slot), &w)) return no(why, w);   // SYNC_BEFORE_PASS
        st->n_out = n_out;
        return true;
    }
    bool step(const strata_fam_batch& b, strata_fam_out* out, std::string* why) override {
        StepStage st;
        if (!stage_host(b, &st, why)) return false;
        std::string w;
        res_ = StepResult();
        if (!dev_->trunk_pass(st.plan, st.tok, st.ple_prev, st.want, b.want_taps != 0, &res_, &w)) return no(why, w);   // THE_PASS
        return post_step(b, st, out, why);
    }
    // L7b: the call before the launch of a REPLAY. Same host half as step; the device writes its fixed stages (replay_stage) instead of enqueuing the pass.
    // meta is the out record of the graph in the cache: it gets the pointers of the host rows of THIS step.
    bool replay_stage(const strata_fam_batch& b, strata_fam_out* meta, std::string* why) {
        StepStage st;
        if (!stage_host(b, &st, why)) return false;
        std::string w;
        res_ = StepResult();
        if (!dev_->replay_stage(st.plan, st.tok, st.ple_prev, st.want, b.want_taps != 0, &res_, &w)) return no(why, w);
        std::memset(meta, 0, sizeof(*meta));
        return post_step(b, st, meta, why);
    }
    // L7b: true when the whole batch is the rows of ONE slot (one segment of the plan). Only such a step is captured and replayed; the other steps run eager.
    static bool graph_batch_ok(const strata_fam_batch& b) {
        if (b.rows == nullptr || b.n < 1) return false;
        for (int i = 1; i < b.n; ++i) if (b.rows[i].slot != b.rows[0].slot) return false;
        return true;
    }
private:
    bool post_step(const strata_fam_batch& b, const StepStage& st, strata_fam_out* out, std::string* why) {
        const BatchPlan& plan = st.plan;
        const std::vector<int32_t>& tok = st.tok;
        const int n_out = st.n_out;
        (void) why;
        for (const Seg& s : plan.segs) {
            ple_.window(s.slot, s.pos0, tok.data() + s.row0, s.rows, s.verify);
            if (head_) head_->note_rows(s.slot, s.pos0, tok.data() + s.row0, s.rows);
        }
        out->n_logits = n_out;
        out->logits = res_.logits.empty() ? nullptr : res_.logits.data();
        out->tok = nullptr;
        out->finite = nullptr;
        if (!res_.tok.empty()) {
            if ((int) res_.tok.size() != n_out || (int) res_.finite.size() != n_out)
                return no(why, "the device gave " + std::to_string(res_.tok.size()) + " card tokens and " + std::to_string(res_.finite.size()) + " finite flags for " + std::to_string(n_out) + " out rows");
            out->tok = res_.tok.data();
            out->finite = res_.finite.data();
        }
        out->taps.n_taps = 0;
        if (b.want_taps != 0 && res_.taps != nullptr) {
            tap_ptr_[0] = res_.taps;
            out->taps.n_taps = 1;
            out->taps.tap_width = (int) d_.hc_dim();
            out->taps.ptrs = tap_ptr_;
        }
        return true;
    }
public:
    // Keep the first n_keep rows of the verify window: the card state (GDN replay, PLE history, the indexer state), then the head state.
    bool commit(int slot, int n_keep, std::string* why) override {
        if (!open_) return no(why, "the family is not open");
        if (!dev_->commit_slot(slot, n_keep, why)) return false;
        ple_.commit(slot, n_keep);
        if (head_) head_->rewind(slot, head_->note_p0(slot) + n_keep);   // HEAD_REWIND
        return true;
    }

    // ---- the MTP chain (the 3 calls of the port): the page table of each slot first, the capacity of the core table, then HeadState ----------------------------------------------------------
    bool chain_head(const int* slots, const int64_t* anchor_pos, const int32_t* tok, int n, int step, int32_t* next_tok, std::string* why) override {
        if (!head_) return no(why, "the family has no MTP head (m.drafter.layers is 0)");
        std::vector<int64_t> cap((size_t) n);
        for (int i = 0; i < n; ++i) {
            if (!sync_chain(slots[i], why)) return false;   // CHAIN_HEAD_SYNC
            cap[(size_t) i] = table_->capacity(slots[i]);
        }
        return head_->head(slots, anchor_pos, tok, cap.data(), n, step, next_tok, why);
    }
    bool chain_observe(int slot, const strata_dr_taps* taps, int64_t p0, int n, std::string* why) override {
        if (!head_) return no(why, "the family has no MTP head (m.drafter.layers is 0)");
        if (!sync_chain(slot, why)) return false;
        return head_->observe(slot, static_cast<const float*>(taps->ptrs[0]), p0, n, table_->capacity(slot), why);
    }
    bool chain_catch_up(int slot, int64_t end, std::string* why) override {
        if (!head_) return no(why, "the family has no MTP head (m.drafter.layers is 0)");
        if (!sync_chain(slot, why)) return false;
        return head_->catch_up(slot, end, table_->capacity(slot), why);
    }

private:
    static bool no(std::string* why, const std::string& s) { if (why != nullptr) *why = s; return false; }
    bool start_lane(std::string* why) {
        std::string w;
        if (!lane_started_ && !dev_->lane_start(&w)) return no(why, "the CPU lane: " + w);
        lane_started_ = true;
        return true;
    }
    void reset_open_state() {
        lane_started_ = false;
        head_.reset();
        runner_.reset();
        store_.close();   // after the runner that reads it, before the device drops the files
        set_.reset();
        cfg_ = ExpCfg();
        ple_.init(0, 0);
        res_ = StepResult();
        tap_ptr_[0] = nullptr;
        d_ = TrunkDims();
        shapes_ = strata::kernels::QsaShapes();
        snap_b_ = 0;
        dev_->close();
        open_ = false;
    }
    bool fail_open(std::string* why, const std::string& s) {
        reset_open_state();
        return no(why, s);
    }
    // The page table of the slot on the card from the block ids of the core table.
    bool sync_chain(int slot, std::string* why) {
        if (!open_) return no(why, "the family is not open");
        if (!kv_err_.empty()) return no(why, kv_err_);
        if (table_ == nullptr || !kv_ok_ || !table_->is_open(slot)) return no(why, "slot " + std::to_string(slot) + " has no block table");
        return kv_.sync_slot(slot, table_->blocks(slot), why);
    }

    // Calibrates per-class cold expert rates when pair.route.max_stage is above 0 using the 6 U3 probe hooks.
    void calibrate_rates(const StepRows& rows, const std::vector<const ExpertW*>& layers, const std::vector<std::string>& files, MoeBackend* be) {
        strata_oc_facts* f = facts_ != nullptr ? facts_ : strata_op_facts_snap();
        if (f == nullptr || f->n <= 0 || rows.max_stage < 1 || layers.empty()) return;
        strata::one::rate::Rows rw;
        if (!strata::one::rate::rows_read(f, &rw, stderr)) {
            std::fprintf(stderr, "[one-rate] qwen4: pair.rate.* rows missing or invalid: max_stage 0, the route is CPU\n");
            cfg_.rates.max_stage = 0;
            runner_->set_cfg(cfg_);
            return;
        }
        std::string pack;
        for (const std::string& p : files) {
            std::error_code ec;
            const auto sz = std::filesystem::file_size(p, ec);
            const std::string base = std::filesystem::path(p).filename().string();
            if (!pack.empty()) pack += ",";
            pack += (base.empty() ? p : base) + ":" + std::to_string(ec ? 0ULL : (unsigned long long) sz);
        }
        if (pack.empty()) pack = "qwen4";
        const char* build = strata_oc_get(f, "build.id");
        if (build == nullptr || build[0] == '\0') build = "qwen4";
        const char* card = strata_oc_get(f, "pc.gpu.name");
        if (card == nullptr || card[0] == '\0') card = "card";
        const int threads = dev_->lane_threads();
        const int readers = store_.get() != nullptr ? (int) strata::one::tier::FileStoreT::Cfg().threads : 0;
        StepDevice* dev = dev_;
        ProbeBufsFn bufs = [dev](int nt, const std::vector<int32_t>& ids, ProbeBufs* out, std::string* w) {
            return dev->probe_bufs(nt, ids, out, w);
        };
        OnePairRates base_r = cfg_.rates_ok ? cfg_.rates : OnePairRates();
        if (!cfg_.rates_ok) base_r.t_link = 0.1;   // placeholder for one_pairs_ok (RATE); Qwen4 has no tier-1 body
        struct Cls { int gu, dn; int64_t blob; bool ok; OnePairRates r; };
        std::vector<Cls> cache;
        cfg_.layer_rates.assign(layers.size(), OnePairRates());
        cfg_.layer_rates_ok.assign(layers.size(), 0);
        bool any_ok = false;
        for (size_t il = 0; il < layers.size(); ++il) {
            const ExpertW& xw = *layers[il];
            int hit = -1;
            for (size_t k = 0; k < cache.size(); ++k)
                if (cache[k].gu == xw.gu_type && cache[k].dn == xw.d_type && cache[k].blob == xw.blob()) { hit = (int) k; break; }
            if (hit < 0) {
                RateProbe probe(cfg_, set_, layers, *be, *runner_, store_.get(), bufs, (int) il, (int) rows.max_stage);
                OnePairRates r = base_r;
                const std::string fmt = "gu" + std::to_string(xw.gu_type) + "_dn" + std::to_string(xw.d_type) + "_" + std::to_string((long long) xw.blob()) + "B";
                const std::string key = strata::one::rate::key(build, pack.c_str(), card, fmt.c_str(), threads, readers);
                const int rc = strata::one::rate::start(probe, rw, key, (long long) xw.blob(), (int) rows.max_stage, f, &r, stderr);
                const bool ok = rc == strata::one::rate::kMeasured || rc == strata::one::rate::kKept;
                if (!ok && cfg_.rates_ok) { r = cfg_.rates; r.max_stage = 0; }
                cache.push_back(Cls{xw.gu_type, xw.d_type, xw.blob(), ok || cfg_.rates_ok, r});
                hit = (int) cache.size() - 1;
            }
            cfg_.layer_rates[il] = cache[(size_t) hit].r;
            cfg_.layer_rates_ok[il] = cache[(size_t) hit].ok ? 1 : 0;
            if (cache[(size_t) hit].ok) any_ok = true;
        }
        dev_->probe_free();
        if (any_ok) {
            cfg_.rates = cfg_.layer_rates[0];
            cfg_.rates_ok = cfg_.layer_rates_ok[0] != 0;
        }
        runner_->set_cfg(cfg_);
    }

    struct ImgHdr {
        uint32_t magic = ((uint32_t) 'Q' << 24) | ((uint32_t) '4' << 16) | ((uint32_t) 'I' << 8) | (uint32_t) 'M';
        uint32_t ver = 1;
        int64_t pos = 0;
        uint64_t dev_n = 0, ple_n = 0, kv_n = 0, head_n = 0, total_b = 0;
    };
    static constexpr uint32_t kImgMagic = ((uint32_t) 'Q' << 24) | ((uint32_t) '4' << 16) | ((uint32_t) 'I' << 8) | (uint32_t) 'M';
    // The upper bound of an image (the spec size from max_ctx), not the size that the core keeps: the core keeps image_used() bytes (Q4SAVE r2 minor 1).
    int64_t image_cap() const {
        if (port_ == nullptr || port_->max_ctx < 1 || idx_block_ < 1) return 0;
        const TrunkPlan tp = trunk_plan(d_);
        const int64_t gdn_b = n_gdn_layers(d_) * (tp.gdn_conv_hist_b + tp.gdn_state_b + tp.gdn_keep_b);
        const int64_t ple_b = d_.n_ple() * (tp.ple_hist_b + tp.ple_snap_b);
        const int64_t idx_b = kv_slot_state_bytes(d_, idx_block_, port_->max_ctx, (int) d_.m_forest_cap, snap_b_);
        const int64_t h_b = d_.drafter_layers > 0 ? head_slot_state_bytes(d_, (int) d_.m_forest_cap) : 0;
        return gdn_b + ple_b + idx_b + h_b;
    }
    StepDevice* dev_;
    RowsFn rows_;
    strata_oc_facts* facts_ = nullptr;
    strata_family* port_ = nullptr;
    TrunkDims d_;
    strata::kernels::QsaShapes shapes_;
    int idx_block_ = 0;
    int64_t snap_b_ = 0;
    ExpertSet set_;
    ExpCfg cfg_;
    strata::one::tier::FileStore::Opt store_opt_;
    strata::one::tier::FileStore store_;   // (unit U4) before runner_: the runner reads it
    std::unique_ptr<ExpertRunner> runner_;
    KvCard kv_;
    std::unique_ptr<HeadState> head_;
    PleSeq ple_;
    const strata::one::SessionMem* table_ = nullptr;
    bool open_ = false, kv_ok_ = false, lane_started_ = false;
    std::string kv_err_;
    StepResult res_;
    const void* tap_ptr_[1] = {nullptr};
};

// The build function of the family: ONE Family on ONE CardOps. The expert set is installed here (ESC-Q-EXP 4.4): the port call experts exists from the start, the STATE key experts is 1.
inline strata_family* card_family_bind(Family& fam, CardOps& ops) {
    ops.set_port(fam.port());
    exp_install(fam.port(), &ops.expert_set());
    return fam.port();
}

}  // namespace qwen4
