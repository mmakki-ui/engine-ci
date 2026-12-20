// qwen4_family.hpp - E4 unit Q-FAM (plan step E4, wave 2; 11 Dec 2026). ASD-STE100. Host header, C++17, no CUDA type.
// The Qwen4 family of the ONE engine: the thin adapter that fills the `strata_family` port (core/one_family.hpp) for the model family qwen4exp.
// Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 1 (the port) and section 6 row Q-FAM; rulings desk/qwen4/plan/rulings/ESC-PORT-HOLES.md sections 2.1, 2.2, 2.4.
// What this file is:
//   - `accepts`   : the start check (design C1:93). A fact row that the compiled kernels need and the file lacks gives ONE refusal with the NAME of the row.
//                   A compiled size that differs gives the same, with the row name. The rows are the generated table of qwen4_one_sizes.hpp (data), the dims
//                   rule of trunk_dims_from_facts (qwen4_trunk.cuh), the rows m.reserve.m_forest_cap and m.indexer.block. No number is written here.
//   - `spec`      : the state kinds of a slot with their rollback method (C9:48): kv (paged: bytes_slot 0), gdn, ple_history, index_keys, mtp_head.
//                   The bytes come from the trunk plan of qwen4_trunk.cuh (trunk_plan) and from the backend (the card shapes).
//   - `kv_pos_bytes` : the paged KV (ESC-PORT-HOLES B2 / N5): the bytes of K and V of one position (kv_bytes_per_pos of qwen4_kv_pool.hpp, the table of qwen4_kv_fmt.hpp). One table, no copy.
//                   The indexer keys are NOT paged (ESC-Q-MEM fact 6): they are state of the slot and the spec row `index_keys` counts them. A KV format that the KV range of the core
//                   does not serve (kv_range_serves of qwen4_family_mem.hpp) gives -1 with a reason.
//   - `step`, `commit`, `slot_*`, `save`, `restore`, `chain_head`, `chain_observe`, `chain_catch_up`: each call checks its arguments and forwards to the
//                   backend `FamilyOps`. The backend is the seam to the existing trunk code: unit Q-STEP (qwen4_family_step.cu) fills ALL of it with ONE class (CardOps) from Qwen4Hooks,
//                   TrunkOps and the MTP engine of qwen4_mtp.cuh. Unit Q-MEM writes no method of it: it gives 3 parts in qwen4_family_mem.hpp (KvLayout, KvCard, HeadState) that
//                   CardOps holds and calls (ruling ESC-Q-MEM section 1). A desk test fills the seam with stubs.
//   - `fused_step` : NULL. Qwen4 drafts through the chain calls and the core drafter loop. With a paged KV one_main.cpp refuses a family that has a fused_step.
//   - `experts`   : NULL here. Unit Q-EXP gives the port call and Q-STEP sets it in the build file, not in this header (ruling ESC-Q-MEM section 6).
// What this file is NOT: no scheduler, no KV pool, no sampler, no parser, no drafter loop, no loader, no trace. The core parts do that (ORDERS O-07).
// The old Qwen4 files stay in the tree. Unit Q-REMOVE deletes them later.
//
// Data limits of Qwen4 that the review desk/qwen4/plan/reviews/E2-WAVE234-r1-opus.md names (recorded here, NOT fixed here):
//   N1 (multisession, FIX-13): accepts sets verify_max = m.reserve.m_forest_cap (8) so multi-slot forest rounds cap per-slot draft depth at verify_max / n - 1
//      with pair.draft.forest 4 in the Qwen4 pair file (for n = 2 and n = 4).
//   N5 (owner: unit Q-MEM): an idle slot keeps its KV blocks for the prefix reuse and the admit counts them as held. The old Qwen4 engine freed the blocks at the
//      request end. So a request can be refused where the old engine admitted it. The fix is a reset of the idle slots on a kVram refusal (Keep::reset_slot path).
// Other limits of this unit (named in the report): text rows only (embed_row1 must be 0); one pass per row (n_pass must be 1); n_keep of a commit is 1 or more.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "../one/core/one_family.hpp"
#include "../one/core/one_facts.hpp"
#include "qwen4_family_mem.hpp"  // unit Q-MEM: kv_range_serves (the KV formats that the KV range of the core serves), KvLayout, KvCard, HeadState
#include "qwen4_kv_pool.hpp"     // kv_bytes_per_pos, TrunkDims, trunk_dims_from_facts, trunk_plan (all from the existing Qwen4 code)
#include "qwen4_loader.hpp"      // Qwen4Loader::probe_gguf (unit HS-5: hot swap probe_file)
#include "qwen4_one_sizes.hpp"   // the generated table of the compiled sizes (kQwen4SizesGuard): the data of the `accepts` check

namespace qwen4 {

// ---- the seam to the trunk code ------------------------------------------------------------------------------------------------------------------------
// One object of the card class implements it (unit Q-STEP: CardOps); the desk test implements it with stubs. A method that fails returns false and names the
// fault in `why`; the family then writes ONE [one-fault] line and gives -1 to the core. The family calls it only after `accepts` and (for the slot calls) `open`.
class FamilyOps {
public:
    virtual ~FamilyOps() = default;
    // Bind the tensors of the file (through the core loader) and make the buffers of the trunk and of the MTP block. d: the dims that `accepts` read from the facts.
    virtual bool open(const strata_reader* file, const TrunkDims& d, std::string* why) = 0;
    virtual void close() = 0;
    // The core block table (const strata::one::SessionMem*): step reads the block ids of a slot from it. Called before the first slot_open and when it changes.
    virtual void bind_kv(const void* table) { (void) table; }
    // The state bytes that only the card shapes give (a spec row of each). idx_block = the row m.indexer.block. A value below 1 is a fault of the backend.
    virtual int64_t idx_state_bytes(const TrunkDims& d, int idx_block) = 0;   // the indexer keys and state of all QSA layers for one slot (kv_slot_state_bytes of qwen4_family_mem.hpp)
    virtual int64_t head_state_bytes(const TrunkDims& d, int idx_block) = 0;  // the MTP head state of one slot (the tap window, the previous and the chain stream); only asked when m.drafter.layers > 0
    virtual int64_t image_used(const void*) { return -1; }   // the bytes that save wrote (the header of the image says it); -1: unknown
    virtual bool can_image() { return false; }   // true: save and restore make the image of ALL non-paged kinds (the kept-start share); the kinds are then in_image
    virtual bool slot_open(int slot, std::string* why) = 0;
    virtual void slot_reset(int slot) = 0;       // also: the tap window is empty and the head KV length is 0 (ESC-PORT-HOLES 2.4)
    // One pass for the rows of the batch. The batch is checked (rows, n_pass, embed rows). The backend fills `out` (the family owns the memory until the next step).
    virtual bool step(const strata_fam_batch& b, strata_fam_out* out, std::string* why) = 0;
    // Keep the first n_keep (>= 1) rows of the verify window of the slot: the GDN replay, the PLE history, the indexer state AND the head state (ESC-PORT-HOLES 2.4).
    virtual bool commit(int slot, int n_keep, std::string* why) = 0;
    virtual int save(int slot, int64_t pos, void* image) { (void) slot; (void) pos; (void) image; return -1; }          // -1: the family declines
    virtual int restore(int slot, int64_t pos, const void* image) { (void) slot; (void) pos; (void) image; return -1; }  // also: the head KV length becomes pos
    // The MTP chain (the 3 calls of the port). n slots; step 1 = the first step. Each call must accept n = 0 (no draft): the family answers 0 before it calls these.
    virtual bool chain_head(const int* slots, const int64_t* anchor_pos, const int32_t* tok, int n, int step, int32_t* next_tok, std::string* why) = 0;
    virtual bool chain_observe(int slot, const strata_dr_taps* taps, int64_t p0, int n, std::string* why) = 0;
    virtual bool chain_catch_up(int slot, int64_t end, std::string* why) = 0;
};

// ---- the facts as the trunk reader wants them ----------------------------------------------------------------------------------------------------------
// trunk_dims_from_facts (qwen4_trunk.cuh) reads F with num, get and list over the keys WITHOUT the prefix "m.". This view reads the core facts (strata_one_facts) of
// the one resolver, where the keys carry "m.". It copies no row: a row is read at each call (strata_one_get_any also reads the mapped name: m.vocab_size = m.vocab).
class FactsView {
public:
    explicit FactsView(const strata_one_facts* f) : f_(f) {}
    const std::string* get(const std::string& k) const {
        const char* v = strata_one_get_any(f_, ("m." + k).c_str());
        if (v == nullptr) return nullptr;
        std::string& s = cache_[k];
        s = v;
        return &s;
    }
    long long num(const std::string& k, long long dflt = -1) const { return strata_one_fact_num(f_, ("m." + k).c_str(), dflt); }
    std::vector<long long> list(const std::string& k) const {
        std::vector<long long> out;
        const std::string* s = get(k);
        if (s == nullptr) return out;
        const char* p = s->c_str();
        while (*p != '\0') {
            char* end = nullptr;
            const long long v = std::strtoll(p, &end, 10);
            if (end == p) break;
            out.push_back(v);
            p = end;
            if (*p == ',') ++p;
        }
        return out;
    }
private:
    const strata_one_facts* f_;
    mutable std::map<std::string, std::string> cache_;
};

// ---- the family ------------------------------------------------------------------------------------------------------------------------------------------
// ONE object for the build. port() is the struct that strata_one_family() gives to the core. The object and the backend must outlive the run.
class Family {
public:
    explicit Family(FamilyOps* ops, std::FILE* log = stderr) : ops_(ops), log_(log) {
        std::memset(&f_, 0, sizeof(f_));
        f_.accepts = &Family::cb_accepts;
        f_.open = &Family::cb_open;
        f_.close = &Family::cb_close;
        f_.spec = &Family::cb_spec;
        f_.slot_open = &Family::cb_slot_open;
        f_.slot_reset = &Family::cb_slot_reset;
        f_.step = &Family::cb_step;
        f_.commit = &Family::cb_commit;
        f_.save = &Family::cb_save;
        f_.restore = &Family::cb_restore;
        f_.image_used = &Family::cb_image_used;
        f_.strict_chain_kind = "mtp-q4";
        f_.chain_head = &Family::cb_chain_head;
        f_.chain_observe = &Family::cb_chain_observe;
        f_.chain_catch_up = &Family::cb_chain_catch_up;
        f_.kv_pos_bytes = &Family::cb_kv_pos_bytes;
        f_.probe_file = &Family::cb_probe_file;
        // f_.experts: NULL here (unit Q-EXP gives the call; Q-STEP sets it in the build file). f_.fused_step: NULL (the chain calls and the core drafter loop do the draft). f_.kv_table: set by the core.
        f_.self = this;
    }
    strata_family* port() { return &f_; }
    const TrunkDims& dims() const { return dims_; }
    int idx_block() const { return idx_block_; }
    bool accepted() const { return accepted_; }

private:
    static Family* of(strata_family* f) { return static_cast<Family*>(f->self); }
    int fail(const char* call, const std::string& why) {
        strata_one_fault(log_, "QWEN4_FAMILY", (std::string(call) + ": " + why).c_str());
        return -1;
    }
    void sync_kv() {
        if (f_.kv_table != bound_kv_) { ops_->bind_kv(f_.kv_table); bound_kv_ = f_.kv_table; }
    }
    void sync_step_cap() {
        if (f_.max_slots > 0 && base_chunk_ > 0) {
            const int64_t eff = (read_slot_rows_ > 0)
                ? std::min<int64_t>(base_chunk_, (int64_t) f_.max_slots * read_slot_rows_)
                : base_chunk_;
            const int64_t need = std::max<int64_t>(dims_.m_forest_cap, eff + (int64_t) f_.max_slots);
            dims_.step_cap = need;
        }
    }
    bool is_open_slot(int slot) const { return open_slots_.count(slot) != 0; }

    // Checks compiled kernel sizes from kQwen4SizesGuard; when require_all is true every row must exist.
    bool check_sizes(const strata_one_facts* facts, bool require_all, std::string* w) const {
        namespace Z = qwen4_one_sizes;
        if (require_all) {
            for (int i = 0; i < Z::kGuardCount; ++i)
                if (strata_one_get_any(facts, Z::kQwen4SizesGuard[i].key) == nullptr) { *w = Z::kQwen4SizesGuard[i].key; return false; }
        }
        for (int i = 0; i < Z::kGuardCount; ++i) {
            const char* v = strata_one_get_any(facts, Z::kQwen4SizesGuard[i].key);
            if (v == nullptr) continue;
            if (strata_one_guard(facts, &Z::kQwen4SizesGuard[i], 1, nullptr) != 0) {
                char num[40];
                std::snprintf(num, sizeof num, "%.9g", Z::kQwen4SizesGuard[i].compiled);
                *w = std::string(Z::kQwen4SizesGuard[i].key) + " (the facts give " + v + ", the kernels are built for " +
                     Z::kQwen4SizesGuard[i].name + " = " + num + ")";
                return false;
            }
        }
        return true;
    }

    // The start check. Returns true when the facts fit; else `w` has the name of the row (and a short reason).
    bool check_facts(const strata_one_facts* facts, std::string* w) {
        accepted_ = false;
        if (facts == nullptr) { *w = "m.* (no facts)"; return false; }
        if (!check_sizes(facts, true, w)) return false;
        // 3. the rows that are not sizes of a kernel: the indexer block (the pooled key count of the KV bytes) and the widest forest (the rows of one pass)
        const long long blk = strata_one_fact_num(facts, "m.indexer.block", -1);
        if (blk < 1) { *w = "m.indexer.block (missing or not positive)"; return false; }
        const long long cap = strata_one_fact_num(facts, "m.reserve.m_forest_cap", -1);
        if (cap < 1) { *w = "m.reserve.m_forest_cap (missing or not positive)"; return false; }
        long long rc = 0;
        const char* sw = strata_one_env("STRATA_ONE_READ_CHUNK");
        if (sw != nullptr && sw[0] != '\0') {
            char* end = nullptr;
            const long long v = std::strtoll(sw, &end, 10);
            if (end != sw && *end == '\0' && v > 0) rc = v;
        } else {
            rc = strata_one_fact_num(facts, "pair.serve.read_chunk", 0);
        }
        const long long base_chunk = rc > 0 ? rc : cap;
        const long long rsr = strata_one_fact_num(facts, "pair.serve.read_slot_rows", 0);
        const long long slots = f_.max_slots > 0 ? (long long) f_.max_slots : strata_one_fact_num(facts, "pair.max_slots", 0);
        const long long eff_chunk = (slots > 0 && rsr > 0) ? std::min<long long>(base_chunk, slots * rsr) : base_chunk;
        const long long step_cap = slots > 0 ? std::max<long long>(cap, eff_chunk + slots) : base_chunk;
        // 4. the dims rule of the trunk (the same call as the old engine): it names the first fact that is missing or not valid
        const FactsView view(facts);
        TrunkDims d;
        std::string dw;
        if (!trunk_dims_from_facts(view, cap, d, &dw, step_cap)) {
            static const char kPre[] = "the fact ";
            *w = dw.compare(0, sizeof(kPre) - 1, kPre) == 0 ? dw.substr(sizeof(kPre) - 1) : dw;
            return false;
        }
        base_chunk_ = base_chunk;
        read_slot_rows_ = rsr;
        dims_ = d;
        idx_block_ = (int) blk;
        accepted_ = true;
        return true;
    }

    // ---- the calls of the port --------------------------------------------------------------------------------------------------------------------------
    static int cb_accepts(strata_family* f, const strata_one_facts* facts, char* why, size_t nwhy) {
        Family* s = of(f);
        std::string w;
        if (s->check_facts(facts, &w)) {
            f->verify_max = (int) s->dims_.m_forest_cap;
            return 0;
        }
        f->verify_max = 0;
        if (why != nullptr && nwhy > 0) std::snprintf(why, nwhy, "%s", w.c_str());
        return 1;
    }
    static int cb_open(strata_family* f, const strata_reader* file, char* why, size_t nwhy) {
        Family* s = of(f);
        std::string w;
        if (!s->accepted_) w = "accepts did not pass before open";
        else if (file == nullptr) w = "no file";
        else {
            s->sync_step_cap();
            if (s->ops_->open(file, s->dims_, &w)) {
                s->opened_ = true;
                f->drafter_kind = s->dims_.drafter_layers == 1 ? f->strict_chain_kind : nullptr;
                return 0;
            }
        }
        if (why != nullptr && nwhy > 0) std::snprintf(why, nwhy, "%s", w.empty() ? "the backend refused the file" : w.c_str());
        return -1;
    }
    static int cb_probe_file(strata_family* f, const char* const* shards, int n_shards, strata_one_facts* out, char* why, size_t nwhy) {
        auto bad = [&](const std::string& msg) -> int {
            if (out != nullptr) { strata_one_facts_free(out); std::memset(out, 0, sizeof(*out)); }
            if (why != nullptr && nwhy > 0) std::snprintf(why, nwhy, "%s", msg.c_str());
            return -1;
        };
        if (f == nullptr || shards == nullptr || n_shards < 1) return bad("no GGUF shard path");
        std::vector<std::string> paths;
        paths.reserve((size_t) n_shards);
        for (int i = 0; i < n_shards; ++i) {
            if (shards[i] == nullptr || shards[i][0] == '\0') return bad("empty GGUF shard path");
            paths.emplace_back(shards[i]);
        }
        strata_one_facts tmp;
        std::memset(&tmp, 0, sizeof(tmp));
        strata_one_facts* dst = out != nullptr ? out : &tmp;
        if (out != nullptr) { strata_one_facts_free(out); std::memset(out, 0, sizeof(*out)); }
        std::string w;
        bool ok = Qwen4Loader::probe_gguf(paths, dst, &w);
        if (ok) {
            const char* arch = strata_one_get_any(dst, "m.arch");
            if (arch == nullptr || std::strcmp(arch, "qwen4exp") != 0) {
                w = std::string("m.arch is ") + (arch != nullptr ? arch : "missing") + ", expected qwen4exp";
                ok = false;
            }
        }
        TrunkDims tmp_dims;
        if (ok && (!of(f)->check_sizes(dst, true, &w) || !trunk_dims_from_facts(FactsView(dst), 1, tmp_dims, &w))) ok = false;
        if (ok && strata_one_fact_num(dst, "m.expert_bytes", 0) < 1) { w = "m.expert_bytes is 0"; ok = false; }
        if (!ok) {
            strata_one_facts_free(&tmp);
            return bad(w.empty() ? "the family refused the file" : w);
        }
        strata_one_facts_free(&tmp);
        return 0;
    }
    static void cb_close(strata_family* f) {
        Family* s = of(f);
        if (s->opened_) s->ops_->close();
        f->verify_max = 0;
        f->drafter_kind = nullptr;
        s->opened_ = false;
        s->accepted_ = false;
        s->base_chunk_ = 0;
        s->read_slot_rows_ = 0;
        s->dims_ = TrunkDims();
        s->idx_block_ = 0;
        s->bound_kv_ = nullptr;
        s->open_slots_.clear();
        s->rows_.clear();
    }
    // The state kinds (C9:48). The bytes are the plan of the existing trunk code and the numbers of the backend; nothing is a literal here.
    static const strata_fam_state* cb_spec(strata_family* f, int* n_rows) {
        Family* s = of(f);
        if (n_rows != nullptr) *n_rows = 0;
        if (!s->accepted_) { s->fail("spec", "accepts did not pass before spec"); return nullptr; }
        s->sync_step_cap();
        const TrunkDims& d = s->dims_;
        const TrunkPlan p = trunk_plan(d);
        const int img = s->ops_->can_image() ? 1 : 0;
        s->rows_.clear();
        // the attention KV of the trunk and of the MTP block: paged, the core block table holds its bytes (bytes_slot 0); rollback = the length
        s->rows_.push_back(strata_fam_state{"kv", 0, STRATA_FAM_RB_LENGTH, 0});
        // the GDN conv history, the state and the verify keep buffers of each GDN layer: replay of the kept tokens (qwen4_trunk.cuh TrunkPlan, mtp_state_alloc)
        const int64_t gdn_b = n_gdn_layers(d) * (p.gdn_conv_hist_b + p.gdn_state_b + p.gdn_keep_b);
        if (gdn_b > 0) s->rows_.push_back(strata_fam_state{"gdn", (uint64_t) gdn_b, STRATA_FAM_RB_REPLAY_FROM_KEEP, img});
        // the PLE history and its snapshot after each token of a window (a model with no PLE layer has no row)
        const int64_t ple_b = d.n_ple() * (p.ple_hist_b + p.ple_snap_b);
        if (ple_b > 0) s->rows_.push_back(strata_fam_state{"ple_history", (uint64_t) ple_b, STRATA_FAM_RB_SNAPSHOT_PER_TOKEN, img});
        // the indexer state of the QSA layers (not paged): the card shapes decide the bytes
        const int64_t idx_b = s->ops_->idx_state_bytes(d, s->idx_block_);
        if (idx_b < 1) { s->fail("spec", "the backend gives no indexer state bytes (idx_state_bytes " + std::to_string((long long) idx_b) + ")"); return nullptr; }
        s->rows_.push_back(strata_fam_state{"index_keys", (uint64_t) idx_b, STRATA_FAM_RB_SNAPSHOT_PER_TOKEN, img});
        // the MTP head: the tap window and the streams of the slot (its KV is in the paged kind above); the commit sets the window to n_keep rows
        if (d.drafter_layers > 0) {
            const int64_t head_b = s->ops_->head_state_bytes(d, s->idx_block_);
            if (head_b < 1) { s->fail("spec", "the backend gives no head state bytes (head_state_bytes " + std::to_string((long long) head_b) + ")"); return nullptr; }
            s->rows_.push_back(strata_fam_state{"mtp_head", (uint64_t) head_b, STRATA_FAM_RB_LENGTH, img});
        }
        if (n_rows != nullptr) *n_rows = (int) s->rows_.size();
        return s->rows_.data();
    }
    static int cb_slot_open(strata_family* f, int slot) {
        Family* s = of(f);
        if (!s->opened_) return s->fail("slot_open", "the family is not open");
        if (slot < 0) return s->fail("slot_open", "slot " + std::to_string(slot) + " is negative");
        s->sync_kv();
        std::string w;
        if (!s->ops_->slot_open(slot, &w)) return s->fail("slot_open", "slot " + std::to_string(slot) + ": " + w);
        s->open_slots_.insert(slot);
        return 0;
    }
    static void cb_slot_reset(strata_family* f, int slot) {
        Family* s = of(f);
        if (s->is_open_slot(slot)) s->ops_->slot_reset(slot);
    }
    // One pass. The checks are the contract of the batch (core/one_family.hpp); the work is the backend.
    static int cb_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* out) {
        Family* s = of(f);
        if (b == nullptr || out == nullptr || b->rows == nullptr || b->n < 1) return s->fail("step", "no rows");
        if (!s->opened_) return s->fail("step", "the family is not open");
        if (b->n > s->dims_.batch_cap()) {
            const char* label = s->dims_.step_cap > s->dims_.m_forest_cap ? "step batch cap " : "m.reserve.m_forest_cap ";
            return s->fail("step", std::to_string(b->n) + " rows are above " + label + std::to_string((long long) s->dims_.batch_cap()));
        }
        if (b->n_pass != 1) return s->fail("step", "n_pass " + std::to_string(b->n_pass) + ": the Qwen4 trunk has no pass loop (n_pass must be 1)");
        std::map<int, int> verify_of;   // slot -> verify flag: all rows of one slot give the same value
        int n_out = 0, verify_rows = 0;
        for (int i = 0; i < b->n; ++i) {
            const strata_fam_row& r = b->rows[i];
            if (!s->is_open_slot(r.slot)) return s->fail("step", "row " + std::to_string(i) + ": slot " + std::to_string(r.slot) + " is not open");
            if (r.pos < 0) return s->fail("step", "row " + std::to_string(i) + ": a negative position");
            if (r.want_logits < STRATA_FAM_WANT_NONE || r.want_logits > STRATA_FAM_WANT_TOKEN) return s->fail("step", "row " + std::to_string(i) + ": want_logits is not 0, 1 or 2");
            if (r.verify != 0 && r.verify != 1) return s->fail("step", "row " + std::to_string(i) + ": verify is not 0 or 1");
            if (r.embed_row1 != 0) return s->fail("step", "row " + std::to_string(i) + ": an image row (embed_row1) is not served: the Qwen4 pilot takes text rows only");
            const auto it = verify_of.find(r.slot);
            if (it == verify_of.end()) verify_of[r.slot] = r.verify;
            else if (it->second != r.verify) return s->fail("step", "slot " + std::to_string(r.slot) + ": its rows give two values of verify");
            if (r.verify != 0) ++verify_rows;
            if (r.want_logits != STRATA_FAM_WANT_NONE) ++n_out;
        }
        if (verify_rows > s->dims_.m_forest_cap)
            return s->fail("step", std::to_string(verify_rows) + " verify rows are above m.reserve.m_forest_cap " + std::to_string((long long) s->dims_.m_forest_cap));
        s->sync_kv();
        std::memset(out, 0, sizeof(*out));
        std::string w;
        if (!s->ops_->step(*b, out, &w)) return s->fail("step", w);
        if (b->want_taps == 0) out->taps.n_taps = 0;
        // the out rows: the family owns the contract of tok and finite (core/one_family.hpp, strata_fam_out); a break is a fault here and not a wrong token
        if (out->n_logits != n_out) return s->fail("step", "n_logits is " + std::to_string(out->n_logits) + ", the batch wants " + std::to_string(n_out) + " out rows");
        int k = 0;
        for (int i = 0; i < b->n; ++i) {
            if (b->rows[i].want_logits == STRATA_FAM_WANT_NONE) continue;
            const bool tok_row = out->tok != nullptr && out->tok[k] >= 0;
            if (tok_row && (b->rows[i].want_logits != STRATA_FAM_WANT_TOKEN || out->finite == nullptr))
                return s->fail("step", "out row " + std::to_string(k) + " has a card token but the row did not ask for it (or finite is NULL)");
            if (!tok_row && out->logits == nullptr) return s->fail("step", "out row " + std::to_string(k) + " has no card token and no host logits row");
            ++k;
        }
        return 0;
    }
    static int cb_commit(strata_family* f, int slot, int n_keep) {
        Family* s = of(f);
        if (!s->is_open_slot(slot)) return s->fail("commit", "slot " + std::to_string(slot) + " is not open");
        if (n_keep < 1) return s->fail("commit", "n_keep " + std::to_string(n_keep) + ": a Qwen4 window keeps its anchor row (n_keep >= 1)");
        std::string w;
        if (!s->ops_->commit(slot, n_keep, &w)) return s->fail("commit", "slot " + std::to_string(slot) + ": " + w);
        return 0;
    }
    static int cb_save(strata_family* f, int slot, int64_t pos, void* image) {
        Family* s = of(f);
        if (!s->is_open_slot(slot) || !s->ops_->can_image()) return -1;   // a family that cannot make the image declines (no fault)
        return s->ops_->save(slot, pos, image);
    }
    static int64_t cb_image_used(strata_family* f, const void* image) {
        Family* s = of(f);
        if (image == nullptr || !s->ops_->can_image()) return -1;
        return s->ops_->image_used(image);
    }
    static int cb_restore(strata_family* f, int slot, int64_t pos, const void* image) {
        Family* s = of(f);
        if (!s->is_open_slot(slot) || !s->ops_->can_image()) return -1;
        return s->ops_->restore(slot, pos, image);
    }
    // ---- the MTP chain: each call takes 0 drafted tokens (n = 0, or nothing to fill) and answers 0 with no backend call -----------------------------------
    static int cb_chain_head(strata_family* f, const int* slots, const int64_t* anchor_pos, const int32_t* tok, int n, int step, int32_t* next_tok) {
        Family* s = of(f);
        if (n < 0 || step < 1) return s->fail("chain_head", "n " + std::to_string(n) + ", step " + std::to_string(step));
        if (n == 0) return 0;
        if (slots == nullptr || anchor_pos == nullptr || tok == nullptr || next_tok == nullptr) return s->fail("chain_head", "a NULL argument");
        for (int i = 0; i < n; ++i)
            if (!s->is_open_slot(slots[i])) return s->fail("chain_head", "slot " + std::to_string(slots[i]) + " is not open");
        std::string w;
        if (!s->ops_->chain_head(slots, anchor_pos, tok, n, step, next_tok, &w)) return s->fail("chain_head", w);
        for (int i = 0; i < n; ++i)
            if (next_tok[i] < 0 || next_tok[i] >= s->dims_.vocab) return s->fail("chain_head", "the token of slot " + std::to_string(slots[i]) + " is " + std::to_string(next_tok[i]) + ", not in 0 .. m.vocab - 1");
        return 0;
    }
    static int cb_chain_observe(strata_family* f, int slot, const strata_dr_taps* taps, int64_t p0, int n) {
        Family* s = of(f);
        if (n < 0 || p0 < 0) return s->fail("chain_observe", "n " + std::to_string(n) + ", p0 " + std::to_string((long long) p0));
        if (n == 0) return 0;
        if (!s->is_open_slot(slot)) return s->fail("chain_observe", "slot " + std::to_string(slot) + " is not open");
        if (taps == nullptr || taps->ptrs == nullptr || taps->n_taps < 1 || taps->ptrs[0] == nullptr) return s->fail("chain_observe", "no tap rows");
        std::string w;
        if (!s->ops_->chain_observe(slot, taps, p0, n, &w)) return s->fail("chain_observe", w);
        return 0;
    }
    static int cb_chain_catch_up(strata_family* f, int slot, int64_t end) {
        Family* s = of(f);
        if (end < 0) return s->fail("chain_catch_up", "end " + std::to_string((long long) end));
        if (end == 0) return 0;
        if (!s->is_open_slot(slot)) return s->fail("chain_catch_up", "slot " + std::to_string(slot) + " is not open");
        std::string w;
        if (!s->ops_->chain_catch_up(slot, end, &w)) return s->fail("chain_catch_up", w);
        return 0;
    }
    // The bytes of one position of all paged layers (the trunk QSA layers and the MTP block: K and V) in the KV format fmt: the table of the card pools. The indexer keys are not paged: they
    // are in the spec row index_keys. A format that the KV range of the core does not serve gives -1 with a reason.
    static int64_t cb_kv_pos_bytes(strata_family* f, int fmt, char* why, size_t nwhy) {
        Family* s = of(f);
        std::string w;
        if (!s->accepted_) w = "accepts did not pass before kv_pos_bytes";
        else if (fmt < 0) w = "the KV format " + std::to_string(fmt) + " is negative";
        else {
            const KvBytes b = kv_bytes_per_pos(s->dims_, fmt, s->idx_block_);
            if (!b.err.empty()) w = b.err;
            else if (b.kv_pos_b < 1) w = "the layer table holds no paged layer";
            else if (kv_range_serves(s->dims_, fmt, &w)) return b.kv_pos_b;
        }
        if (why != nullptr && nwhy > 0) std::snprintf(why, nwhy, "%s", w.c_str());
        return -1;
    }

    strata_family f_;
    FamilyOps* ops_;
    std::FILE* log_;
    TrunkDims dims_;
    int64_t base_chunk_ = 0;
    int64_t read_slot_rows_ = 0;
    int idx_block_ = 0;
    bool accepted_ = false, opened_ = false;
    const void* bound_kv_ = nullptr;
    std::set<int> open_slots_;
    std::vector<strata_fam_state> rows_;
};

}  // namespace qwen4
