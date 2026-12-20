// ds4_family.hpp - E5 unit D-FAM (plan "The order of consolidation" row 11; 14 Dec 2026). ASD-STE100. Host header, C++17, no CUDA type.
// DeepSeek as a family of the ONE engine: a thin adapter that fills the `strata_family` port (core/one_family.hpp) over strata::ds4::Model (ds4_model.hpp),
// and the DSpark net of the model behind the ONE dspark drafter object of the core (opt/one_dspark.hpp; core/one_drafter.hpp).
// Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 1 (the port) and section 6 row D-FAM. Forms: ink_one_port.h, ink_one_dr.h, qwen4_family.hpp.
// The one include is ds4_one_seam.hpp (unit D-LOOP), which only a build with DS4_ONE_BIN=L compiles (CMakeLists.txt). That seam also sets the
// optional port calls fused_step, work and serve_bind (they call the DeepSeek decode round and the per-request acts of ds4_main.cpp).
// The file holds no loop, scheduler, KV pool, sampler, parser or lever body. It reads no switch and no environment variable. Each model call is a public Model call.
//
// Port call        Model calls
//   accepts        the compiled size table of the DeepSeek adapter (ds4_one::kSizesGuard), one row at a time; a row that is missing or differs is named
//   open           load (only when the caller did not load the model: at a hot swap, after close, with the pack of the row m.pack_dir; spec loads it first, the core calls spec before open); the vocabulary of the facts must be the vocabulary of the model
//   close          save_profile, then unload (hot swap: the model of the old pack goes; the object stays with the caller)
//   probe_file     the folder of a pack (hot swap): <pack>/ds4.txt rows, the guard rows checked, no card memory, no change of the loaded model
//   spec           window_and_groups (check_bytes: each layer, the DSpark blocks included), compressed_kv (kv_sources), checkpoint_tag (the tag of save)
//   slot_open      seq_count, max_context
//   slot_reset     seq_bind, reset
//   step           plain rows: step (1 row), step_multi (1 row each of 2 or more conversations), feed (a read chunk). Verify rows: step_multi_spec. Then logits
//   commit         sample_multi (the greedy picks of the kept rows), then verify_multi with those picks as drafts: the model keeps n_keep rows
//   save, restore  checkpoint(0), restorable, restore; the image is a tag, so a tag of an old conversation is refused
//   save_inside    marks_cap, marks_inside; the next step call reads that slot with feed_marks in place of feed (the restore point of the old loop, inside one read run)
//   drafter port   propose: draft. propose_batch: can_draft_multi, draft_multi
// Calls that stay NULL (DeepSeek declines them):
//   experts            the model places and moves its experts itself (ds4_one_pool.hpp inside Model)
//   chain_head, chain_observe, chain_catch_up   DeepSeek has no MTP chain; its drafter is DSpark, behind the drafter port
//   fused_step         not set HERE: the seam sets it (one decode round of one conversation). Model has no call that keeps n rows after a round,
//                      so the seam makes sure that no round holds a stop token and the core never cuts a window
//   kv_pos_bytes       the KV of DeepSeek is not a paged block table of the core
//   serve_bind         not set HERE: the seam sets it (the drafter of the drafter port for several conversations, and the bind hook)
//
// Limits of this adapter (each one gives a fault or a decline, and never a wrong token):
//   - A verify window needs Options::seqs >= 2 (Model has step_multi_spec only with --parallel) and a loaded DSpark drafter.
//   - All verify rows of one step are at most verify_max() rows (one device pass: a second pass would drop the windows of the first).
//   - A read chunk can ask for logits on its last row only. Image rows are refused.
//   - The step gives HOST logits, except for the rows of a multi step (step_multi) that ask for the card token (want_logits 2: a greedy row, no penalty, the data row
//     pair.serve.card_tok): their token comes from Model::sample_multi (the old --parallel path, ds4_main.cpp:2318 at 08ce2025^1). Model has
//     no call that gives the finite flag of one row, so card_pick reads the logits rows to the host one time for the call and the core rule finite_logits sets the flag of each row. A sampled row, a prompt read row and a
//     verify row take the host logits.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "../one/core/one_drafter.hpp"       // strata_drafter, strata_dr_tree
#include "../one/core/one_family.hpp"        // strata_family and its rows
#include "../one/core/one_sample.hpp"        // sample::finite_logits: the one finite rule of the loop (strata_fam_out.finite)
#include "../one/core/one_park.hpp"          // strata::one::serve::ParkPort, ParkedState
#include "../one/core/one_trace.hpp"         // strata_ot_prefill_set (G4A-E2)
#include "../one/opt/one_dspark.hpp"         // one_dspark::Object: the ONE dspark drafter port object (with its batch verb)
#include "ds4_model.hpp"                     // strata::ds4::Model
#include "ds4_req_fault.hpp"                 // strata::ds4::is_request_fault, kRequestFaultTag
#include "ds4_one.hpp"                       // ds4_one::kSizesGuard: the one table of the compiled sizes of DeepSeek

namespace ds4_family {

// What the family needs. The caller (unit D-LOOP) owns the model. It must outlive the family.
struct Cfg {
    strata::ds4::Model* model = nullptr;
    strata::ds4::Options opts;   // open() loads the model with these when `loaded` is false (a swap: Options::pack and the profile of the pack come from set_pack)
    bool loaded = false;         // true: the caller loaded the model before the core start (form of ink_one_port::Cfg::be_ready). The core calls spec before open
    std::FILE* log = stderr;
    std::function<void(const std::string&)> model_error;   // optional: the text of each fault of a port call (the caller ends the process on a GPU fault)
    std::vector<int> stops;      // the end tokens of the start (--eos or the default): a pack that has no stop row in its ds4.txt gets them at a swap
    bool eos_given = false;      // HS4-S3: --eos was on the command line: its ids stand for each pack (probe_file and the hook give `stops`, not the stop rows of a ds4.txt), as the core keeps them
    // optional (hot swap): called when open() loaded a model by itself (not the model of the caller), with the pack and its stop ids. The caller refreshes what depends on them.
    std::function<void(const std::string& pack, const std::vector<int>& stops)> on_load;
    // optional (hot swap): runs strictly after unload and VmmPool release to reset CUDA runtime state before the mid-swap free check and next open().
    std::function<void()> on_post_close_reset;
};

// The name of a pack folder (its last path part). The row m.model.name of a pack: the identity of the park layer of the core takes it (one_main.cpp:655), because file_ident (one_main.cpp:328) gives "" for a folder.
inline std::string pack_leaf(std::string p) {
    while (p.size() > 1 && p.back() == '/') p.pop_back();
    const size_t k = p.find_last_of('/');
    return k == std::string::npos ? p : p.substr(k + 1);
}

// The end tokens of a pack: the rows eos_token_id and eot_token_id of <pack>/ds4.txt (with or without the prefix m.; a later row wins). No such row: `fallback`.
inline std::vector<int> pack_stops(const std::string& pack, const std::vector<int>& fallback) {
    strata_oc_facts t;
    strata_oc_facts_init(&t);
    std::vector<int> r = fallback;
    if (strata_oc_load_kv(&t, (pack + "/ds4.txt").c_str(), "m.", "m.") >= 0) {
        const char* a = strata_oc_get(&t, "m.eos_token_id");
        const char* b = strata_oc_get(&t, "m.eot_token_id");
        if (a != nullptr) {
            r.assign(1, std::atoi(a));
            if (b != nullptr) r.push_back(std::atoi(b));
        }
    }
    strata_oc_facts_free(&t);
    return r;
}

// ONE object for the build. port() is the struct that strata_one_family() gives to the core.
class Family {
public:
    explicit Family(const Cfg& c) : c_(c), loaded_(c.loaded) {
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
        f_.save_inside = &Family::cb_save_inside;
        f_.probe_file = &Family::cb_probe_file;
        f_.post_close_reset = &Family::cb_post_close_reset;
        if (c.model != nullptr) f_.verify_max = c.model->seq_count() > 1 ? c.model->verify_max() : 1;
        if (c.loaded) loaded_pack_ = c.opts.pack;
        f_.self = this;
    }
    Family(const Family&) = delete;
    Family& operator=(const Family&) = delete;
    strata_family* port() { return &f_; }
    bool loaded() const { return loaded_; }
    const std::string& loaded_pack() const { return loaded_pack_; }
    bool opened() const { return opened_; }

private:
    // One slot of the core = one conversation of the model.
    struct Slot {
        bool     open = false;
        std::vector<std::pair<int64_t, uint64_t>> live_tags;   // live checkpoint tags by position; overwrite at same pos invalidates old tag
        bool     window = false; // a verify window waits for its commit
        int      run = -1;       // its index in the last step_multi_spec; -1 = a window of one row that ran as a plain row
        int      r0 = 0;         // its first logits row in that pass
        int      n = 0;          // its rows
        int64_t  p0 = 0;         // the position of its first row
        // the restore points that save_inside accepted for the next step: the read run of in_n rows from in_pos0 keeps in_marks (and pos0 + in_n - 1)
        int      in_n = 0;
        int64_t  in_pos0 = 0;
        std::vector<std::pair<int64_t, bool>> in_marks;
        bool     pin_next = true;
        bool     did_feed_mark = false;
    };
    static void set_live_tag(Slot& x, int64_t pos, uint64_t tag) {
        for (auto& kv : x.live_tags) {
            if (kv.first == pos) { kv.second = tag; return; }
        }
        x.live_tags.push_back({pos, tag});
    }
    static bool has_live_tag(const Slot& x, int64_t pos, uint64_t tag) {
        for (const auto& kv : x.live_tags) if (kv.first == pos && kv.second == tag) return true;
        return false;
    }
    // The rows of one slot in the batch that is being run.
    struct Run { int slot; int first; int n; int verify; int64_t pos0; int after; };

    static Family* of(strata_family* f) { return static_cast<Family*>(f->self); }
    int fail(const char* call, const std::string& why) {
        strata_one_fault(c_.log, "DS4_FAMILY", (std::string(call) + ": " + why).c_str());
        if (c_.model_error) c_.model_error(why);
        return -1;
    }
    bool is_open(int slot) const { return slot >= 0 && static_cast<size_t>(slot) < slots_.size() && slots_[static_cast<size_t>(slot)].open; }
    static void say(char* why, size_t nwhy, const std::string& w) {
        if (why != nullptr && nwhy > 0) std::snprintf(why, nwhy, "%s", w.c_str());
    }

    // ---- the start --------------------------------------------------------------------------------------------------------------------------------------
    static int cb_accepts(strata_family* f, const strata_one_facts* facts, char* why, size_t nwhy) {
        Family* s = of(f);
        s->accepted_ = false;
        if (facts == nullptr) { say(why, nwhy, "m.* (no facts)"); return 1; }
        for (int i = 0; i < ds4_one::kSizesGuardCount; ++i) {   // the table is the data; an absent row is a refusal here (the guard of the core skips it)
            const strata_one_size& g = ds4_one::kSizesGuard[i];
            if (strata_one_get_any(facts, g.key) == nullptr) { say(why, nwhy, g.key); return 1; }
            if (strata_one_guard(facts, &g, 1, nullptr) != 0) {
                say(why, nwhy, std::string(g.key) + " (the facts give " + strata_one_get_any(facts, g.key) + ", the kernels are built for " + g.name + ")");
                return 1;
            }
        }
        // The width of one logits row, as the core reads it (one_main.cpp, rows R_VOCAB_UNP and R_VOCAB). open() compares it with the model.
        const char* key = strata_one_get_any(facts, "m.vocab_unpadded") != nullptr ? "m.vocab_unpadded" : "m.vocab";
        const long long v = strata_one_get_any(facts, key) != nullptr ? strata_one_fact_num(facts, key, -1) : -1;
        if (v < 1) { say(why, nwhy, key); return 1; }
        s->vocab_ = v;
        const char* pd = strata_one_get_any(facts, "m.pack_dir");   // hot swap: probe_file gave the pack folder of the model that comes (no row: the pack of the start)
        s->want_pack_ = pd != nullptr ? pd : "";
        s->accepted_ = true;
        return 0;
    }
    // The model reads its own pack (Options::pack): the reader of the core is not used.
    // Hot swap (HS-4). The core calls accepts and spec BEFORE open (one_main.cpp:417 and :432, then :548), and spec reads the loaded model. So the model of a swap is loaded by
    // ensure_loaded, from spec or from open (the first call that needs it), with the pack of the row m.pack_dir (probe_file gave it; no row: the pack of the start).
    // Each early return undoes what the family did: a load that fails, a vocabulary that differs and the hook all end with the model unloaded again. A swap that is refused after
    // spec leaves the model of the new pack loaded until the next accepts: the rollback names the old pack, and ensure_loaded then unloads the one and loads the other.
    // The model of the caller (Cfg::loaded) is not unloaded by a failed open: the process ends there.
    bool ensure_loaded(std::string& w) {
        if (c_.model == nullptr) { w = "no model object in the family"; return false; }
        const std::string pack = want_pack_.empty() ? c_.opts.pack : want_pack_;
        if (loaded_ && loaded_pack_ == pack) return true;
        if (loaded_) unload_model();   // the model of another pack: a swap that did not finish
        strata::ds4::Options o = c_.opts;   // the expert profile beside the pack follows the pack (a profile that the start named by hand stays)
        if (pack != o.pack) {
            if (o.profile == o.pack + "/expert-profile.bin") o.profile = pack + "/expert-profile.bin";
            o.pack = pack;
        }
        std::string err;
        if (!c_.model->load(o, err)) {
            unload_model();   // a load that failed can leave memory behind
            w = err.empty() ? "the model did not load" : err;
            return false;
        }
        loaded_ = true;
        owned_ = true;
        loaded_pack_ = pack;
        if (c_.on_load) c_.on_load(pack, c_.eos_given ? c_.stops : pack_stops(pack, c_.stops));   // HS4-S3: with --eos the core keeps the ids of --eos, so the hook must too (a roll back to a pack whose ds4.txt names other stops)
        return true;
    }
    void unload_model() {
        if (c_.model != nullptr) c_.model->unload();
        loaded_ = false;
        owned_ = false;
        loaded_pack_.clear();
    }
    // The model reads its own pack (Options::pack): the reader of the core is not used.
    static int cb_open(strata_family* f, const strata_reader*, char* why, size_t nwhy) {
        Family* s = of(f);
        std::string w;
        if (s->c_.model == nullptr) w = "no model object in the family";
        else if (!s->accepted_) w = "accepts did not pass before open";
        else s->ensure_loaded(w);
        if (w.empty() && static_cast<long long>(s->c_.model->vocab()) != s->vocab_)
            w = "m.vocab (the facts give " + std::to_string(s->vocab_) + ", the model has " + std::to_string(s->c_.model->vocab()) + ")";
        if (!w.empty()) {
            if (s->owned_) s->unload_model();
            say(why, nwhy, w);
            return -1;
        }
        f->verify_max = s->c_.model->seq_count() > 1 ? s->c_.model->verify_max() : 1;
        s->slots_.assign(static_cast<size_t>(s->c_.model->seq_count()), Slot());
        s->opened_ = true;
        return 0;
    }
    // The model goes with the close: the pack of the next open is another one (the object stays with the caller, empty).
    // CLOSE-AFTER-SPEC contract (HS-4; the core side is HS-2 fix 3, one_main.cpp close_model and the failure paths): this family loads its model in spec, before open runs. So the core calls close
    // for a swap or a boot that fails AFTER spec ran and BEFORE open succeeded (a resolve failure, a refused pair=, a failed roll back), and at QUIT. The model goes when loaded_ is set, even if
    // opened_ is not; the profile is saved only for a model that served (opened_). A second call, or a call on a family that loaded nothing, does nothing.
    static void cb_close(strata_family* f) {
        Family* s = of(f);
        if (s->opened_) s->c_.model->save_profile();   // the old server writes its expert profile at its end (ds4_main.cpp)
        s->opened_ = false;
        s->slots_.clear();
        if (s->loaded_) s->unload_model();
    }

    static void cb_post_close_reset(strata_family* f) {
        Family* s = of(f);
        if (s != nullptr && !s->loaded_ && s->c_.on_post_close_reset) s->c_.on_post_close_reset();
    }
    // Before the drain of a swap: read the folder of the pack (one path, no card memory, the loaded model unchanged). The rows are those of <pack>/ds4.txt with the prefix m.
    // (the rows that accepts reads). A guard row that differs from the compiled sizes is named. A pack with no stop row gets the stops of the start.
    static int cb_probe_file(strata_family* f, const char* const* shards, int n_shards, strata_one_facts* out, char* why, size_t nwhy) {
        Family* s = of(f);
        auto bad = [&](const std::string& msg) -> int {
            if (out != nullptr) { strata_one_facts_free(out); std::memset(out, 0, sizeof(*out)); }
            say(why, nwhy, msg);
            return 1;
        };
        if (shards == nullptr || n_shards != 1 || shards[0] == nullptr || shards[0][0] == '\0') return bad("a DeepSeek pack is one folder: the model path must name the pack folder");
        const std::string dir = shards[0];
        std::error_code ec;
        if (!std::filesystem::is_directory(dir, ec)) return bad("not a pack folder: " + dir);
        const std::string file = dir + "/ds4.txt";
        if (!std::filesystem::is_regular_file(file, ec)) return bad("the pack folder has no ds4.txt: " + dir);
        strata_oc_facts t;
        strata_oc_facts_init(&t);
        if (strata_oc_load_kv(&t, file.c_str(), "m.", "m.") < 0) { strata_oc_facts_free(&t); return bad("ds4.txt cannot be read: " + file); }
        for (int i = 0; i < ds4_one::kSizesGuardCount; ++i) {   // the same table and test as accepts; an absent row is not checked here (accepts refuses it)
            const strata_one_size& g = ds4_one::kSizesGuard[i];
            const char* v = strata_oc_get(&t, g.key);
            if (v == nullptr) continue;
            strata_one_facts one = {nullptr, 0, 0};
            strata_one_set(&one, g.key, v);
            const int diff = strata_one_guard(&one, &g, 1, nullptr);
            strata_one_facts_free(&one);
            if (diff != 0) {
                const std::string msg = std::string(g.key) + " (the pack gives " + v + ", the kernels are built for " + g.name + ")";
                strata_oc_facts_free(&t);
                return bad(msg);
            }
        }
        if (out != nullptr) {
            strata_one_facts_free(out);
            std::memset(out, 0, sizeof(*out));
            const bool own_stops = s->c_.eos_given && !s->c_.stops.empty();   // HS4-S3: with --eos the ids of --eos stand, whatever the pack names
            for (int i = 0; i < t.n; ++i) {
                if (own_stops && (std::strcmp(t.a[i].k, "m.eos_token_id") == 0 || std::strcmp(t.a[i].k, "m.eot_token_id") == 0)) continue;
                strata_one_set(out, t.a[i].k, t.a[i].v);
            }
            if (strata_oc_get(&t, "m.model.name") == nullptr) strata_one_set(out, "m.model.name", pack_leaf(dir).c_str());   // two packs of one family must not share a parked conversation
            strata_one_set(out, "m.pack_dir", dir.c_str());   // accepts and spec read it: the pack that ensure_loaded loads
            if ((own_stops || strata_oc_get(&t, "m.eos_token_id") == nullptr) && !s->c_.stops.empty()) {   // the stops of the start stand for a pack that names none
                strata_one_set(out, "m.eos_token_id", std::to_string(s->c_.stops[0]).c_str());
                if (s->c_.stops.size() > 1) strata_one_set(out, "m.eot_token_id", std::to_string(s->c_.stops[1]).c_str());
            }
        }
        strata_oc_facts_free(&t);
        return 0;
    }
    // The state kinds of one conversation. The bytes come from the loaded model; the core calls spec before open, so the caller loads the model first.
    static const strata_fam_state* cb_spec(strata_family* f, int* n_rows) {
        Family* s = of(f);
        if (n_rows != nullptr) *n_rows = 0;
        {   // hot swap: the model of a swap is not loaded yet (the core calls spec before open): load it now
            std::string w;
            if (!s->ensure_loaded(w)) { s->fail("spec", "the model is not loaded: " + w); return nullptr; }
        }
        const strata::ds4::Model& m = *s->c_.model;
        uint64_t kv = 0;   // a KV source holds one row of compressed KV and of index keys every `ratio` positions
        for (const strata::ds4::KvSource& k : m.kv_sources()) {
            if (k.ratio < 1) { s->fail("spec", "a KV source has no ratio"); return nullptr; }
            kv += static_cast<uint64_t>((m.max_context() + k.ratio - 1) / k.ratio) * static_cast<uint64_t>(k.ckv_row_bytes + k.ik_row_bytes);
        }
        s->rows_.clear();
        // the window ring of each layer and the partial groups of the compressors: a verify window saves the rows that it replaces
        s->rows_.push_back(strata_fam_state{"window_and_groups", static_cast<uint64_t>(m.check_bytes()), STRATA_FAM_RB_RING_BACKUP, 0});
        // the compressed KV and the index keys: append-only, so the length goes back
        s->rows_.push_back(strata_fam_state{"compressed_kv", kv, STRATA_FAM_RB_LENGTH, 0});
        // the checkpoint stays in the model; the image of the core holds its tag only
        s->rows_.push_back(strata_fam_state{"checkpoint_tag", sizeof(uint64_t), STRATA_FAM_RB_LENGTH, 1});
        if (n_rows != nullptr) *n_rows = static_cast<int>(s->rows_.size());
        return s->rows_.data();
    }

    // ---- the slots --------------------------------------------------------------------------------------------------------------------------------------
    static int cb_slot_open(strata_family* f, int slot) {
        Family* s = of(f);
        if (!s->opened_) return s->fail("slot_open", "the family is not open");
        const strata::ds4::Model& m = *s->c_.model;
        if (slot < 0 || static_cast<size_t>(slot) >= s->slots_.size())
            return s->fail("slot_open", "slot " + std::to_string(slot) + ": the model holds " + std::to_string(s->slots_.size()) + " conversations (Options::seqs)");
        if (f->max_ctx > m.max_context())
            return s->fail("slot_open", "the context of the core " + std::to_string(static_cast<long long>(f->max_ctx)) + " is above the context of the model " +
                                            std::to_string(static_cast<long long>(m.max_context())));
        s->slots_[static_cast<size_t>(slot)] = Slot();
        s->slots_[static_cast<size_t>(slot)].open = true;
        return 0;
    }
    static void cb_slot_reset(strata_family* f, int slot) {
        Family* s = of(f);
        if (!s->is_open(slot)) return;
        s->c_.model->seq_bind(slot);
        s->c_.model->reset();   // also drops the checkpoints of the conversation
        s->slots_[static_cast<size_t>(slot)] = Slot();
        s->slots_[static_cast<size_t>(slot)].open = true;
    }

    // ---- one pass ---------------------------------------------------------------------------------------------------------------------------------------
    bool read_logits() {   // the logits rows of the last model call
        return c_.model->logits(buf_);
    }
    bool copy_row(int src, int dst) {   // row src of the last model call to out row dst
        const size_t V = static_cast<size_t>(vocab_);
        if (src < 0 || dst < 0 || buf_.size() < (static_cast<size_t>(src) + 1) * V) return false;
        std::memcpy(lg_.data() + static_cast<size_t>(dst) * V, buf_.data() + static_cast<size_t>(src) * V, V * sizeof(float));
        return true;
    }
    // A row of a multi step that asked for the card token: the greedy pick of the card, with one host read of the logits rows for the finite flag. false: the card gave no token; the caller takes the host row.
    bool card_pick(int j, int dst) {
        if (kind_[static_cast<size_t>(dst)] != STRATA_FAM_WANT_TOKEN) return false;
        c_.model->set_penalties(0, 1.0f, 0.0f, 0.0f);   // no penalty: the pick is the plain greedy pick (as do_commit)
        const int t = c_.model->sample_multi(j, 0.0f, 1.0f, 0, 0.0f, 0, 0);
        if (t < 0 || static_cast<long long>(t) >= vocab_) return false;
        // The finite flag of the contract (one_family.hpp, strata_fam_out.finite) is the rule of finite_logits over the logits of the row. The card gives no such flag,
        // so the logits rows are read to the host one time for the call (host_read_) and the core rule runs on the row: the flag is never a constant.
        if (!host_read_) {
            if (!read_logits()) return false;
            host_read_ = true;
        }
        const size_t V = static_cast<size_t>(vocab_);
        if (buf_.size() < (static_cast<size_t>(j) + 1) * V) return false;
        tok_out_[static_cast<size_t>(dst)] = t;
        fin_[static_cast<size_t>(dst)] = strata::one::sample::finite_logits(buf_.data() + static_cast<size_t>(j) * V, static_cast<int>(vocab_)) ? 1 : 0;
        ++n_card_;
        return true;
    }
    int do_step(const strata_fam_batch* b, strata_fam_out* out) {
        for (Slot& x : slots_) x.window = false;   // a new pass drops the verify windows of the model
        if (b == nullptr || out == nullptr || b->rows == nullptr || b->n < 1) return fail("step", "no rows");
        if (!opened_) return fail("step", "the family is not open");
        if (b->n_pass != 1) return fail("step", "n_pass " + std::to_string(b->n_pass) + ": DeepSeek has no pass loop (n_pass must be 1)");
        strata::ds4::Model& m = *c_.model;
        // 1. the contract of the batch, all rows, before the first model call
        runs_.clear();
        tok_.assign(static_cast<size_t>(b->n), 0);
        dst_.assign(static_cast<size_t>(b->n), -1);
        int n_out = 0;
        kind_.clear();
        n_card_ = 0;
        bool any_verify = false;
        for (int i = 0; i < b->n; ++i) {
            const strata_fam_row& r = b->rows[i];
            const std::string at = "row " + std::to_string(i) + ": ";
            if (!is_open(r.slot)) return fail("step", at + "slot " + std::to_string(r.slot) + " is not open");
            if (r.want_logits < STRATA_FAM_WANT_NONE || r.want_logits > STRATA_FAM_WANT_TOKEN) return fail("step", at + "want_logits is not 0, 1 or 2");
            if (r.verify != 0 && r.verify != 1) return fail("step", at + "verify is not 0 or 1");
            if (r.verify != 0) any_verify = true;
            if (r.embed_row1 != 0) return fail("step", at + "an image row (embed_row1) is not served");
            if (r.tok < 0 || static_cast<long long>(r.tok) >= vocab_) return fail("step", at + "token " + std::to_string(r.tok) + " is out of the vocabulary");
            if (runs_.empty() || runs_.back().slot != r.slot) {
                for (const Run& g : runs_) if (g.slot == r.slot) return fail("step", at + "the rows of slot " + std::to_string(r.slot) + " do not stand together");
                if (r.pos != m.seq_pos(r.slot))   // the model writes a conversation at its end only
                    return fail("step", at + "position " + std::to_string(static_cast<long long>(r.pos)) + ", the conversation is at " + std::to_string(static_cast<long long>(m.seq_pos(r.slot))));
                runs_.push_back(Run{r.slot, i, 0, r.verify, r.pos, r.after});
            } else if (r.verify != runs_.back().verify) {
                return fail("step", "slot " + std::to_string(r.slot) + ": its rows give two values of verify");
            } else if (r.after != runs_.back().after) {
                return fail("step", at + "the rows of this slot give two values of after");
            } else if (r.pos != runs_.back().pos0 + runs_.back().n) {
                return fail("step", at + "the position does not follow the row before it");
            }
            ++runs_.back().n;
            tok_[static_cast<size_t>(i)] = r.tok;
            if (r.want_logits != STRATA_FAM_WANT_NONE) {
                dst_[static_cast<size_t>(i)] = n_out++;
                kind_.push_back(r.want_logits);
            }
        }
        // 2. the limits of the model calls, before the first one
        bool spec = false;   // a verify window of 2 rows or more needs the backups; a window of 1 row is a plain row
        for (const Run& g : runs_) {
            if (g.pos0 + g.n > m.max_context()) return fail("step", "slot " + std::to_string(g.slot) + ": the context is full");
            if (g.verify != 0 && g.n > 1) spec = true;
        }
        int n_spec = 0;
        for (const Run& g : runs_) {
            if (g.verify != 0 && spec) n_spec += g.n;
            else if (g.n > 1)
                for (int i = g.first; i < g.first + g.n - 1; ++i)
                    if (dst_[static_cast<size_t>(i)] >= 0) return fail("step", "row " + std::to_string(i) + ": a read chunk can ask for logits on its last row only");
        }
        if (spec) {
            if (m.seq_count() < 2) return fail("step", "a verify window needs the model with 2 conversations or more (Options::seqs)");
            if (m.draft_block() < 1) return fail("step", "a verify window needs the DSpark drafter of the model, and none is loaded");
            if (n_spec > m.verify_max()) return fail("step", std::to_string(n_spec) + " verify rows are above the " + std::to_string(m.verify_max()) + " rows of one pass");
        }
        for (size_t s = 0; s < slots_.size(); ++s) {   // a stored restore point: this step holds the read run that save_inside was asked for
            const Slot& x = slots_[s];
            if (x.in_n == 0) continue;
            const Run* h = nullptr;
            for (const Run& g : runs_) if (static_cast<size_t>(g.slot) == s) h = &g;
            if (h == nullptr || h->verify != 0 || h->pos0 != x.in_pos0 || h->n != x.in_n || dst_[static_cast<size_t>(h->first + h->n - 1)] < 0)
                return fail("step", "slot " + std::to_string(s) + ": save_inside was for a read of " + std::to_string(x.in_n) + " rows from position " +
                                        std::to_string(static_cast<long long>(x.in_pos0)) + " with logits on its last row; this step does not hold it");
        }
        lg_.resize(static_cast<size_t>(n_out) * static_cast<size_t>(vocab_));   // no zero fill: each row that the core reads is written below (a row of a failed slot or a card token row is not read)
        tok_out_.assign(static_cast<size_t>(n_out), -1);
        fin_.assign(static_cast<size_t>(n_out), 0);
        fault_slots_.clear();
        fault_msgs_.clear();
        faults_.clear();
        // Return STRATA_FAM_STEP_FAULT only on a plain pass (one_family.hpp:100-101): no verify row. The test does not read want_taps: the core sets it to 1 on each plain pass when
        // a drafter is on (core/one_serve_draft.hpp plain()), and DeepSeek fills no tap rows (the model feeds its drafter itself), so the flag does not make the pass a drafter pass.
        // A drafter verify pass has verify rows (any_verify), and Step::run_pass reads the faults of each plain pass whatever the flag.
        const bool can_req_fault = !any_verify;
        std::string err;
        // 3. the plain rows first: each later model call drops the verify windows of the model
        one_s_.clear(); one_t_.clear(); one_row_.clear();
        for (const Run& g : runs_) {
            if (g.verify != 0 && spec) continue;
            if (g.n == 1) {   // one row of this conversation: it runs with the others
                one_s_.push_back(g.slot);
                one_t_.push_back(tok_[static_cast<size_t>(g.first)]);
                one_row_.push_back(g.first);
                continue;
            }
            const int last = g.first + g.n - 1;
            const bool want = dst_[static_cast<size_t>(last)] >= 0;
            m.seq_bind(g.slot);
            Slot& x = slots_[static_cast<size_t>(g.slot)];
            struct PrefillTraceGuard {
                bool on;
                int prev;
                PrefillTraceGuard() : on(strata_ot_on() != 0), prev(on ? strata_ot_prefill_set(1) : 0) {}
                ~PrefillTraceGuard() { if (on) (void) strata_ot_prefill_set(prev); }
            } pf_guard;   // G4A-E2: keep feed()/feed_marks() store & lane waits out of decode-only LS counters (including mixed N>=2 steps)
            if (x.in_n != 0) {   // save_inside only runs on the piece reaching prompt end, so feed_marks needs no trailing tokens (after = 0).
                std::vector<std::pair<int64_t, bool>> at = std::move(x.in_marks);
                std::sort(at.begin(), at.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                at.erase(std::unique(at.begin(), at.end(), [](const auto& a, const auto& b) { return a.first == b.first; }), at.end());
                if (g.pos0 == 0) x.pin_next = true;
                x.did_feed_mark = true;
                x.in_n = 0;
                x.in_marks.clear();
                if (!m.feed_marks(tok_.data() + g.first, g.n, 1, 1, at, err)) {
                    if (can_req_fault && strata::ds4::is_request_fault(err)) { add_req_fault(g.slot, err); continue; }
                    return fail("step", "feed_marks: " + err);
                }
            } else if (!m.feed(tok_.data() + g.first, g.n, want ? 1 : 0, err, g.after)) {   // The core sets after = 0, so forward_chunks keeps the tail of each read piece.
                if (can_req_fault && strata::ds4::is_request_fault(err)) { add_req_fault(g.slot, err); continue; }
                return fail("step", "feed: " + err);
            }
            if (m.cancelled() || m.fed() != g.n) return fail("step", "feed: the read of slot " + std::to_string(g.slot) + " stopped early");
            if (want && (!read_logits() || !copy_row(0, dst_[static_cast<size_t>(last)]))) return fail("step", "feed: no logits row");
        }
        if (one_s_.size() == 1) {
            const int dst = dst_[static_cast<size_t>(one_row_[0])];
            m.seq_bind(one_s_[0]);
            if (!m.step(one_t_[0], dst >= 0, err)) {
                if (can_req_fault && strata::ds4::is_request_fault(err)) add_req_fault(one_s_[0], err);
                else return fail("step", "step: " + err);
            } else if (dst >= 0 && (!read_logits() || !copy_row(0, dst))) {
                return fail("step", "step: no logits row");
            }
        } else {
            const int cap = m.verify_max();
            for (int a = 0; a < static_cast<int>(one_s_.size()); a += cap) {
                const int k = std::min(cap, static_cast<int>(one_s_.size()) - a);
                if (!m.step_multi(one_s_.data() + a, one_t_.data() + a, k, err)) {
                    if (can_req_fault && strata::ds4::is_request_fault(err)) {
                        for (int j = 0; j < k; ++j) add_req_fault(one_s_[static_cast<size_t>(a + j)], err);
                        continue;
                    }
                    return fail("step", "step_multi: " + err);
                }
                host_read_ = false;   // a new model call: the logits rows on the host are old
                host_j_.clear();   // the rows of this call that need the host logits (the card token rows read the host logits one time for the finite rule, in card_pick)
                for (int j = 0; j < k; ++j) {
                    const int dst = dst_[static_cast<size_t>(one_row_[static_cast<size_t>(a + j)])];
                    if (dst >= 0 && !card_pick(j, dst)) host_j_.push_back(j);
                }
                if (host_j_.empty()) continue;
                if (!host_read_ && !read_logits()) return fail("step", "step_multi: no logits rows");
                for (int j : host_j_) {
                    if (!copy_row(j, dst_[static_cast<size_t>(one_row_[static_cast<size_t>(a + j)])])) return fail("step", "step_multi: a logits row is missing");
                }
            }
        }
        // 4. the verify rows: ONE pass for all windows
        if (spec) {
            v_s_.clear(); v_len_.clear(); v_tok_.clear();
            for (const Run& g : runs_) {
                if (g.verify == 0) continue;
                v_s_.push_back(g.slot);
                v_len_.push_back(g.n);
                v_tok_.push_back(tok_.data() + g.first);
            }
            if (!m.step_multi_spec(v_s_.data(), v_tok_.data(), v_len_.data(), static_cast<int>(v_s_.size()), err)) return fail("step", "step_multi_spec: " + err);
            if (!read_logits()) return fail("step", "step_multi_spec: no logits rows");
        }
        int run = 0, r0 = 0;
        for (const Run& g : runs_) {
            if (g.verify == 0) continue;
            Slot& x = slots_[static_cast<size_t>(g.slot)];
            x.window = true;
            x.n = g.n;
            x.p0 = g.pos0;
            if (!spec) { x.run = -1; x.r0 = 0; continue; }
            x.run = run++;
            x.r0 = r0;
            for (int k = 0; k < g.n; ++k) {
                const int dst = dst_[static_cast<size_t>(g.first + k)];
                if (dst >= 0 && !copy_row(r0 + k, dst)) return fail("step", "step_multi_spec: a logits row is missing");
            }
            r0 += g.n;
        }
        std::memset(out, 0, sizeof(*out));   // tok and finite stay NULL unless a card token row was given (below); the core samples the other rows on the host rows; no tap rows: the model feeds its drafter itself
        out->logits = lg_.data();
        out->n_logits = n_out;
        if (n_card_ > 0) { out->tok = tok_out_.data(); out->finite = fin_.data(); }
        if (!fault_slots_.empty()) {
            faults_.resize(fault_slots_.size());
            for (size_t i = 0; i < fault_slots_.size(); ++i) {
                faults_[i] = strata_fam_slot_fault{fault_slots_[i], STRATA_FAM_FAULT_REQUEST, fault_msgs_[i].c_str()};
            }
            out->faults = faults_.data();
            out->n_faults = static_cast<int>(faults_.size());
            return STRATA_FAM_STEP_FAULT;
        }
        return 0;
    }
    static int cb_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* out) { return of(f)->do_step(b, out); }

    // ---- the one rollback call --------------------------------------------------------------------------------------------------------------------------
    // The core samples and then gives the count of rows to keep. The verdict of the model keeps the rows up to the first draft that differs from its greedy
    // pick. So the drafts of the call are the greedy picks of the first n_keep - 1 rows and then no token (-1): the model keeps exactly n_keep rows.
    int do_commit(int slot, int n_keep) {
        if (!is_open(slot)) return fail("commit", "slot " + std::to_string(slot) + " is not open");
        Slot& x = slots_[static_cast<size_t>(slot)];
        if (!x.window) return fail("commit", "slot " + std::to_string(slot) + " has no verify window");
        if (n_keep < 1 || n_keep > x.n) return fail("commit", "n_keep " + std::to_string(n_keep) + " is outside 1 .. " + std::to_string(x.n) + " (a window keeps its anchor row)");
        x.window = false;
        if (x.run < 0) return 0;   // a window of 1 row ran as a plain row: the model holds it already
        strata::ds4::Model& m = *c_.model;
        m.set_penalties(0, 1.0f, 0.0f, 0.0f);   // no penalty: the picks below and the verdict are the plain greedy pick
        drafts_.assign(static_cast<size_t>(x.n - 1), -1);
        for (int k = 0; k + 1 < n_keep; ++k) {
            const int t = m.sample_multi(x.r0 + k, 0.0f, 1.0f, 0, 0.0f, 0, 0);
            if (t < 0) return fail("commit", "no greedy pick for row " + std::to_string(k) + " of slot " + std::to_string(slot));
            drafts_[static_cast<size_t>(k)] = t;
        }
        int accepted = -1, next = -1;
        std::string err;
        if (!m.verify_multi(x.run, drafts_, 0.0f, 1.0f, 0, 0.0f, 0, 0, accepted, next, err)) return fail("commit", "verify_multi: " + err);
        if (accepted != n_keep - 1 || m.seq_pos(slot) != x.p0 + n_keep)
            return fail("commit", "slot " + std::to_string(slot) + ": the model kept " + std::to_string(accepted + 1) + " rows, not " + std::to_string(n_keep));
        return 0;
    }
    static int cb_commit(strata_family* f, int slot, int n_keep) { return of(f)->do_commit(slot, n_keep); }

    // ---- the checkpoint ---------------------------------------------------------------------------------------------------------------------------------
    static int cb_save(strata_family* f, int slot, int64_t pos, void* image) {
        Family* s = of(f);
        if (!s->is_open(slot) || image == nullptr) return -1;   // a decline, not a fault
        strata::ds4::Model& m = *s->c_.model;
        if (m.seq_pos(slot) != pos) return -1;
        m.seq_bind(slot);
        Slot& x = s->slots_[static_cast<size_t>(slot)];
        if (m.marks_cap() > 0 && pos > 0) m.mark(false);
        else m.checkpoint(0);
        if (x.did_feed_mark) {
            if (x.pin_next) m.pin();
            x.did_feed_mark = false;
            x.pin_next = false;
        }
        const uint64_t tag = ++s->tags_;
        std::memcpy(image, &tag, sizeof(tag));
        set_live_tag(x, pos, tag);
        return 0;
    }
    // A restore point inside the next read run (the core calls it directly before the step). The decline tests are the tests of the old loop: a restore point can be kept
    // (ds4_main.cpp:1649, marks_cap) and one read that keeps it costs no more than a stop there (ds4_main.cpp:1742, marks_inside).
    static int cb_save_inside(strata_family* f, int slot, int64_t pos0, int n, int64_t pos, void* image) {
        Family* s = of(f);
        if (!s->is_open(slot) || image == nullptr) return -1;   // a decline, not a fault
        const strata::ds4::Model& m = *s->c_.model;
        const bool at_end = (n >= 2 && pos == pos0 + n - 1);
        if (m.seq_pos(slot) != pos0) return -1;
        Slot& x = s->slots_[static_cast<size_t>(slot)];
        if (x.in_n != n || x.in_pos0 != pos0) {
            x.in_marks.clear();
            x.in_n = 0;
            x.in_pos0 = 0;
        }
        if (!at_end) {
            if (m.marks_cap() <= 0 || pos <= pos0 || pos >= pos0 + n - 1) return -1;
            std::vector<int64_t> rel;
            bool dup = false;
            for (const auto& kv : x.in_marks) {
                if (kv.first == pos) dup = true;
                rel.push_back(kv.first - pos0);
            }
            if (!dup) rel.push_back(pos - pos0);
            std::sort(rel.begin(), rel.end());
            rel.erase(std::unique(rel.begin(), rel.end()), rel.end());
            if (!m.marks_inside(n, rel)) return -1;
            if (!dup) x.in_marks.push_back({pos, false});
        }
        x.in_n = n;
        x.in_pos0 = pos0;
        const uint64_t tag = ++s->tags_;
        std::memcpy(image, &tag, sizeof(tag));
        set_live_tag(x, pos, tag);
        return 0;
    }
    static int cb_restore(strata_family* f, int slot, int64_t pos, const void* image) {
        Family* s = of(f);
        if (!s->is_open(slot) || image == nullptr) return -1;
        uint64_t tag = 0;
        std::memcpy(&tag, image, sizeof(tag));
        Slot& x = s->slots_[static_cast<size_t>(slot)];
        if (tag == 0 || !has_live_tag(x, pos, tag)) return -1;   // an image of a conversation that this slot does not hold now
        strata::ds4::Model& m = *s->c_.model;
        m.seq_bind(slot);
        if (m.restorable(pos) != pos) return -1;   // no call that changes the state when the checkpoint is not at pos
        if (!m.restore(pos) || m.seq_pos(slot) != pos) return -1;
        x.live_tags.erase(std::remove_if(x.live_tags.begin(), x.live_tags.end(),
                                         [pos](const std::pair<int64_t, uint64_t>& kv) { return kv.first > pos; }),
                          x.live_tags.end());
        x.pin_next = true;
        x.did_feed_mark = false;
        x.window = false;
        return 0;
    }

    void add_req_fault(int slot, const std::string& err) {
        for (int s : fault_slots_) if (s == slot) return;
        const size_t tag_len = sizeof(strata::ds4::kRequestFaultTag) - 1;
        std::string msg = strata::ds4::is_request_fault(err) ? err.substr(tag_len) : err;
        fault_slots_.push_back(slot);
        fault_msgs_.push_back(msg.empty() ? "lost read" : msg);
    }

    Cfg c_;
    strata_family f_;
    bool loaded_ = false, accepted_ = false, opened_ = false;
    bool owned_ = false;                      // the family loaded the model (a swap); false: the caller loaded it
    std::string want_pack_, loaded_pack_;     // the pack folder of the facts (m.pack_dir; "" = the pack of Cfg::opts) and the pack of the model that is loaded
    long long vocab_ = 0;
    uint64_t tags_ = 0;
    std::vector<Slot> slots_;
    std::vector<strata_fam_state> rows_;
    std::vector<Run> runs_;
    std::vector<int> kind_, host_j_, tok_out_;
    std::vector<uint8_t> fin_;
    int n_card_ = 0;
    bool host_read_ = false;   // the logits rows of the last multi call are in buf_
    std::vector<int> tok_, dst_, one_s_, one_t_, one_row_, v_s_, v_len_, drafts_, fault_slots_;
    std::vector<const int*> v_tok_;
    std::vector<float> buf_, lg_;
    std::vector<std::string> fault_msgs_;
    std::vector<strata_fam_slot_fault> faults_;
};

// The DSpark net of this model behind the ONE dspark object (opt/one_dspark.hpp; E5 unit DRAFT, row E5-R3-DS-070). The port object, its verbs, the chain
// tree and the batch verb are there. Here: the model calls and their limits. The model keeps the drafter rings in the state of each conversation and fills
// them itself (in its step calls and in verify_multi), so observe and reset do nothing. The batch verb holds the drafts of a round of 2 or more slots inside
// one verify pass.
struct DsparkNet {
    strata::ds4::Model* m = nullptr;
    std::FILE* log = stderr;
    explicit DsparkNet(strata::ds4::Model* model = nullptr, std::FILE* lg = stderr) : m(model), log(lg) {}
    bool bound() const { return true; }   // the model stays with the caller: the close verb changes nothing
    void unbind() {}
    // A verify window needs step_multi_spec (2 or more conversations). With less there is no draft, and the round is a plain step.
    bool live() const { return m != nullptr && m->draft_block() > 0 && m->seq_count() > 1; }
    void say_fault(const std::string& why) const { strata_one_fault(log, "DS4_DSPARK", why.c_str()); }
    int open(const strata_dr_target*, char* why, size_t nwhy) const {
        if (live()) return 0;
        if (why != nullptr && nwhy > 0) std::snprintf(why, nwhy, "%s", "no DSpark drafter, or a model with one conversation (Options::seqs)");
        return -1;
    }
    bool ready(int slot, int64_t anchor_pos) const { return live() && slot >= 0 && slot < m->seq_count() && m->seq_pos(slot) == anchor_pos; }
    int cap(int n) const { return m->verify_max() / n - 1; }   // the share of one window in one verify pass (the old loop: verify_max() / n)
    int draft(int slot, int32_t anchor_tok, int64_t, int32_t* ids, float* conf, int room) {
        std::vector<int> d;
        std::vector<float> c;
        std::string err;
        m->seq_bind(slot);
        if (!m->draft(anchor_tok, d, c, err)) { say_fault("draft: " + err); return 0; }
        const int n = std::min(std::min(static_cast<int>(d.size()), static_cast<int>(c.size())), room);
        for (int i = 0; i < n; ++i) { ids[i] = d[static_cast<size_t>(i)]; conf[i] = c[static_cast<size_t>(i)]; }
        return n;
    }
    void observe(int, const strata_dr_taps*, int64_t, int) {}
    void reset(int) {}   // the rings belong to the conversation: slot_reset clears them; a new request can read on with them
    int max_batch() const {
        if (m == nullptr) return 0;
        const int mb = strata_dr_max_batch();
        return mb > 0 ? std::min(m->seq_count(), mb) : m->seq_count();
    }
    bool can_draft_multi(const int* slots, int k) const { return m->can_draft_multi(slots, k); }
    bool draft_multi(const int* slots, const int32_t* ys, int k, std::vector<std::vector<int>>& dd, std::vector<std::vector<float>>& cc) {
        std::string err;
        if (!m->draft_multi(slots, ys, k, dd, cc, err) || static_cast<int>(dd.size()) != k || static_cast<int>(cc.size()) != k) {
            say_fault("draft_multi: " + err);
            return false;
        }
        return true;
    }
};

// The ONE object over that net. The keep rule of the caller says how many of the n drafts of one conversation the window takes (0 .. n), from their
// confidences: the rule and its numbers are DATA of the caller. The caller adds the drafter with port() and batch().
struct DsparkDrafter : one_dspark::Object<DsparkNet> {
    DsparkDrafter(strata::ds4::Model* model, Keep k, std::FILE* lg = stderr) : one_dspark::Object<DsparkNet>(DsparkNet(model, lg), std::move(k), lg) {}
    strata_drafter* port() { return &drafter; }
};
using Drafter = DsparkDrafter;

// Full DeepSeek conversation state (window rings, partial compressor groups, compressed KV, index keys, checkpoints)
// behind the ONE core ParkPort (core/one_park.hpp). Uses Model::slot_save / slot_load / slot_identity directly;
// no second park store is created (O-07.2). Template so host tests with stub Model without slot_save still link.
struct SlotParkedState : strata::one::serve::ParkedState {
    static constexpr uint64_t kSlotMagic = 0x31544f4c53345344ull;   // "DS4SLOT1" (ds4_model.cu:8312)
    SlotParkedState(std::vector<uint8_t> d, int wp, std::vector<int> ck)
        : data(std::move(d)), whole_pos(wp), cks(std::move(ck)) {}
    size_t bytes() const override { return data.size(); }
    bool serialize(std::vector<uint8_t>& out) const override { out = data; return !data.empty(); }
    std::vector<int> checkpoints() const override { return cks; }
    std::unique_ptr<strata::one::serve::ParkedState> clone() const override {
        return std::unique_ptr<strata::one::serve::ParkedState>(new SlotParkedState(*this));
    }
    std::vector<uint8_t> data;
    int whole_pos = 0;
    std::vector<int> cks;
};

template <class ModelT>
inline strata::one::serve::ParkPort make_park_port(ModelT* m) {
    strata::one::serve::ParkPort p;
    p.park_full_prefix = true;
    p.can_park = [m]() { return m != nullptr && !m->slot_identity().empty(); };
    p.layout_identity = [m]() -> std::string {
        if (m == nullptr) return std::string();
        const std::string id = m->slot_identity();
        if (id.empty()) return std::string();
        return "ds4|" + id + "|ctx=" + std::to_string(static_cast<long long>(m->max_context()));
    };
    p.park = [m](int slot, int n) -> std::unique_ptr<strata::one::serve::ParkedState> {
        if (m == nullptr || slot < 0 || slot >= m->seq_count() || n <= 0) return nullptr;
        m->seq_bind(slot);
        const int64_t cur_pos = m->seq_pos(slot);
        if (cur_pos <= 0 || n > cur_pos) return nullptr;
        std::vector<uint8_t> buf;
        std::string err;
        // Save the full conversation state (with its checkpoints) when parking the slot's full prefix,
        // or the exact checkpoint position `n` when parking a shorter checkpoint prefix.
        const int64_t at = (n == cur_pos) ? cur_pos : static_cast<int64_t>(n);
        if (m->slot_save(buf, err, at) == 0 || buf.empty()) return nullptr;
        std::vector<int> cks;
        for (int64_t cp : m->check_positions()) {
            if (cp > 0 && cp < at) cks.push_back(static_cast<int>(cp));
        }
        return std::unique_ptr<strata::one::serve::ParkedState>(
            new SlotParkedState(std::move(buf), static_cast<int>(at), std::move(cks)));
    };
    p.from_bytes = [m](const uint8_t* b, size_t n) -> std::unique_ptr<strata::one::serve::ParkedState> {
        if (m == nullptr || b == nullptr || n < 32) return nullptr;
        uint64_t m0 = 0, il = 0, m1 = 0;
        std::memcpy(&m0, b, 8);
        std::memcpy(&il, b + 8, 8);
        std::memcpy(&m1, b + n - 8, 8);
        if (m0 != SlotParkedState::kSlotMagic || m1 != SlotParkedState::kSlotMagic) return nullptr;
        // Support both full DS4SLOT1 (magic, id_len, id, n_pos, ...) and compact test payloads (magic, n_pos, ...).
        int wp = 0;
        if (il > 0 && il <= (1u << 20) && 24 + il <= n) {
            uint64_t ntok = 0;
            std::memcpy(&ntok, b + 16 + il, 8);
            wp = static_cast<int>(ntok);
        } else {
            wp = static_cast<int>(il);
        }
        if (wp <= 0) return nullptr;
        return std::unique_ptr<strata::one::serve::ParkedState>(
            new SlotParkedState(std::vector<uint8_t>(b, b + n), wp, {}));
    };
    p.unpark = [m](int slot, int n, strata::one::serve::ParkedState& st) -> bool {
        if (m == nullptr || slot < 0 || slot >= m->seq_count() || n <= 0) return false;
        auto* ds = dynamic_cast<SlotParkedState*>(&st);
        if (ds == nullptr || ds->data.empty() || ds->whole_pos < n) return false;
        m->seq_bind(slot);
        std::string err;
        if (!m->slot_load(ds->data.data(), ds->data.size(), static_cast<int64_t>(ds->whole_pos), err)) {
            m->reset();
            return false;
        }
        if (n < ds->whole_pos) {
            if (!m->restore(static_cast<int64_t>(n)) || m->seq_pos(slot) != n) {
                m->reset();
                return false;
            }
        }
        return m->seq_pos(slot) == n;
    };
    return p;
}

}  // namespace ds4_family
