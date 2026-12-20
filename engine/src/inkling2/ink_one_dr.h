// ink_one_dr.h - one/core3: the Inkling2 adapter of core/one_drafter.hpp and core/one_reader.hpp (step D1, 28 Nov 2026).
// Host code only (no CUDA headers). Included by ink_main.cpp (switch map before backend) and cuda/ink_cuda_backend.cu
// (Port = Df2Adapter around InkDF2). When STRATA_ONE_DRAFTER and INK_ONE_DRAFTER are unset: off = exact parent path, no line.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../one/core/one_drafter.hpp"
#include "../one/core/one_reader.hpp"
#include "../one/opt/one_df2.hpp"   // the ONE tree port of the DFlash2 drafter (it brings the batch verb of one/core3b)
#include "ink_manifest.h"
#include "../one/core/one_lookup.hpp"   // one/lookup (WP9)
#include "ink_one_wp2.h"   // one/wp2: report_drafter

namespace ink_one_dr {

// 5 Inkling2 aliases of the CORE3 switches (job-build-ink-lev.sh:94 accepts only INK_ switch names in lever rows).
// A STRATA_ name that is already set wins over the INK_ alias (same rule as ink_one.h of one/core1 v3).
inline void alias(const char* ink_name, const char* core_name) {
    const char* v = std::getenv(ink_name);
    const char* s = std::getenv(core_name);
    if (v != nullptr && *v != '\0' && (s == nullptr || *s == '\0')) strata_one_setenv(core_name, v);
}

inline bool on() {
    alias("INK_ONE_DRAFTER", "STRATA_ONE_DRAFTER");
    alias("INK_ONE_DRAFTER_FILE", "STRATA_ONE_DRAFTER_FILE");
    alias("INK_ONE_DRAFTER_TAPS", "STRATA_ONE_DRAFTER_TAPS");
    alias("INK_ONE_DRAFT_FORM", "STRATA_ONE_DRAFT_FORM");
    alias("INK_ONE_DRAFT_NODES", "STRATA_ONE_DRAFT_NODES");
    return strata_dr_on() != 0;
}

inline std::string join_taps_csv(const int* ids, int n) {
    std::string s;
    for (int i = 0; i < n; ++i) {
        if (i > 0) s += ",";
        s += std::to_string(ids[i]);
    }
    return s;
}

// Inspect a DFlash2 safetensors file strictly through strata_reader to populate strata_dr_needs from the file header
// (DRAFTERS-DESIGN.md section 2.3 and section 3.1). Returns 0 on success, -1 on refusal (why set).
inline int df2_inspect_needs(const strata_reader* rd, strata_dr_needs* out,
                             const int* taps_override, int n_taps_override,
                             const int* manifest_taps, int n_manifest_taps,
                             char* why, size_t nwhy) {
    if (rd == nullptr || out == nullptr || rd->find == nullptr || rd->count == nullptr || rd->at == nullptr) {
        strata_rd_why(why, nwhy, "invalid strata_reader");
        return -1;
    }
    std::memset(out, 0, sizeof(*out));
    const char* fmt = rd->meta != nullptr ? rd->meta(rd, "format") : nullptr;
    const char* var = rd->meta != nullptr ? rd->meta(rd, "variant") : nullptr;
    const bool mix = (fmt != nullptr && std::strcmp(fmt, "strata-dflash2-q1") == 0);
    if (fmt != nullptr && *fmt != '\0' && !mix && std::strcmp(fmt, "pt") != 0) {
        if (why != nullptr && nwhy > 0) std::snprintf(why, nwhy, "format \"%s\" is not strata-dflash2-q1 or pt", fmt);
        return -1;
    }
    if (mix && (var == nullptr || std::strcmp(var, "mix") != 0)) {
        if (why != nullptr && nwhy > 0) std::snprintf(why, nwhy, "variant \"%s\" is not mix", var != nullptr ? var : "");
        return -1;
    }
    const strata_rd_tensor* hn = rd->find(rd, "hidden_norm.weight");
    const strata_rd_tensor* fc = rd->find(rd, "fc.weight");
    const strata_rd_tensor* cb = rd->find(rd, "candidate_selector.predecessor_codebook");
    if (hn == nullptr || hn->ndim != 1 || hn->shape[0] <= 0) {
        strata_rd_why(why, nwhy, "missing or invalid hidden_norm.weight");
        return -1;
    }
    const int hidden = static_cast<int>(hn->shape[0]);
    if (fc == nullptr || fc->ndim != 2 || fc->shape[0] != hidden || fc->shape[1] <= 0 || (fc->shape[1] % hidden) != 0) {
        strata_rd_why(why, nwhy, "missing or invalid fc.weight");
        return -1;
    }
    const int n_taps = static_cast<int>(fc->shape[1] / hidden);
    if (n_taps <= 0 || n_taps > STRATA_DR_MAX_TAPS) {
        strata_rd_why(why, nwhy, "dflash2 tap count out of range");
        return -1;
    }
    if (cb == nullptr || cb->ndim != 2 || cb->shape[0] <= 0) {
        strata_rd_why(why, nwhy, "missing or invalid candidate_selector.predecessor_codebook");
        return -1;
    }
    const int vocab = static_cast<int>(cb->shape[0]);

    // Sum tensor bytes from the reader as the lower-bound weight footprint.
    uint64_t w_bytes = 0;
    const int nt = rd->count(rd);
    for (int i = 0; i < nt; ++i) {
        const strata_rd_tensor* t = rd->at(rd, i);
        if (t != nullptr) w_bytes += (t->bytes + 255ULL) & ~255ULL;
    }

    // Tap list priority (DRAFTERS-DESIGN.md 2.6, 3.4 B4): profile override > file metadata > target manifest.
    int resolved_n = 0;
    if (taps_override != nullptr && n_taps_override > 0) {
        resolved_n = std::min(n_taps_override, STRATA_DR_MAX_TAPS);
        for (int i = 0; i < resolved_n; ++i) out->tap_ids[i] = taps_override[i];
    } else {
        const char* hdr_taps = rd->meta != nullptr ? rd->meta(rd, "dflash.target_layers") : nullptr;
        if (hdr_taps == nullptr && rd->meta != nullptr) hdr_taps = rd->meta(rd, "target_layers");
        if (hdr_taps != nullptr && *hdr_taps != '\0') {
            resolved_n = strata_dr_parse_taps(hdr_taps, out->tap_ids, STRATA_DR_MAX_TAPS);
            if (resolved_n < 0) { strata_rd_why(why, nwhy, "malformed target_layers metadata in drafter file"); return -1; }
        } else if (manifest_taps != nullptr && n_manifest_taps > 0) {
            resolved_n = std::min(n_manifest_taps, STRATA_DR_MAX_TAPS);
            for (int i = 0; i < resolved_n; ++i) out->tap_ids[i] = manifest_taps[i];
        }
    }
    if (resolved_n > 0 && resolved_n != n_taps) {
        if (why != nullptr && nwhy > 0)
            std::snprintf(why, nwhy, "tap list length %d does not match fc.weight tap count %d", resolved_n, n_taps);
        return -1;
    }
    if (resolved_n == 0) {
        for (int i = 0; i < n_taps; ++i) out->tap_ids[i] = -1;
    }

    out->n_taps = n_taps;
    out->tap_width = hidden;
    out->tap_positions = STRATA_DR_TAP_WINDOW;
    out->needs_embed = 1;
    out->needs_head = 1;
    out->needs_logits = 0;
    out->kv_kind = STRATA_DR_KV_RING;
    out->kv_bytes_pos = 0;
    out->kv_window = 2064;
    out->card_fixed_bytes = w_bytes;
    out->per_slot_state = 1;
    out->forms = STRATA_DR_FORM_BOTH;
    out->block = 7;
    out->sampled = 0;
    out->vocab_size = mix ? vocab : 0;   // original BF16 codebooks may be padded >= target vocab
    out->hidden_size = hidden;
    return 0;
}

// H7-2: the OPEN record of a kind that has no file and no tap list (lookup, dspark): the same record form as the dflash2 open (strata_dr_rec_open, one_drafter.hpp). Fields without a value are 0 and "-".
inline void rec_open_kind(const char* kind) {
    const strata_dr_needs none = {};
    strata_dr_rec_open(stderr, "ink", kind, "", &none, "-", 0, 0);
}

// Switch map called in ink_main.cpp right after ink_one::apply() and before make_default_backend().
// DRAFTERS-DESIGN.md section 2.6 rule 3 & rule 4: map core switches to lever switches; conflict -> exit 2.
inline bool apply(const ink2::InkModelFile& /*mf*/, const strata_one_facts* facts = nullptr) {
    // B10 (UB-T10): read STRATA_ONE_DRAFT_RULE (a bad value = exit 2). FX1: the hub (ink_one_hub.h) loads the pair facts and gives them here.
    // Unset switch, or no facts (no profile or no pair file) = the parent.
    if (strata_dr_rule_apply(facts, stderr) != 0) return false;
    if (!on()) return true;
    strata_dr_cfg cfg;
    if (strata_dr_cfg_load(&cfg, stderr) != 0) return false;
    if (!cfg.active) return true;
    bool wp9_active = false;   // one/wp2: the drafter report
    const char* wp9_why = nullptr;

    for (int i = 0; i < cfg.n_kinds; ++i) {
        const char* kind = cfg.kinds[i];
        const strata_dr_kind* k = strata_dr_kind_find(kind);
        if (std::strcmp(kind, "dflash2") == 0) {
            if (cfg.form == STRATA_DR_FORM_CHAIN) {   // one/core3b: the chain cut keeps the best path by node scores; DFlash2 trees through the port have score 0, so it kept the root only (no draft)
                strata_dr_rec_refused(stderr, "ink", kind, cfg.file != nullptr ? cfg.file : "", "form chain is refused: DFlash2 trees through the port carry score 0, and the chain cut then keeps the root only");   // one/core3b
                return false;   // one/core3b: the engine stops with exit 2 (ink_main.cpp: if (!ink_one_dr::apply(mf)) return 2;)
            }   // one/core3b
            if (strata_dr_map_env("STRATA_ONE_DRAFTER", "INK_DF2", "1", stderr) != 0) return false;
            wp9_active = true;
            if (strata_dr_map_env("STRATA_ONE_DRAFTER", "INK_DF2_NO_DSPARK", "1", stderr) != 0) return false;
            if (strata_dr_map_env("STRATA_ONE_DRAFTER", "INK_DF2G", "1", stderr) != 0) return false;   // one/univ-drafter: DFlash2 on a GGUF target through the port (DF2G v2, batch98; strata pack = the parent path)
            if (cfg.file != nullptr && *cfg.file != '\0') {
                if (std::strcmp(cfg.file, "@m.drafter") == 0) {
                    strata_dr_rec_refused(stderr, "ink", kind, cfg.file, "dflash2 requires an external file, not @m.drafter");
                    ink_one_wp2::report_drafter(true, false, "dflash2 requires an external file, not @m.drafter");
                    return true;
                }
                if (strata_dr_map_env("STRATA_ONE_DRAFTER_FILE", "INK_DF2_FILE", cfg.file, stderr) != 0) return false;
            }
            if (cfg.form == STRATA_DR_FORM_CHAIN) {
                if (strata_dr_map_env("STRATA_ONE_DRAFT_FORM", "INK_DF2_TREE", "0", stderr) != 0) return false;
            } else if (cfg.form == STRATA_DR_FORM_TREE) {
                if (strata_dr_map_env("STRATA_ONE_DRAFT_FORM", "INK_DF2_TREE", "1", stderr) != 0) return false;
            }
            if (cfg.max_nodes > 0) {
                const std::string ns = std::to_string(cfg.max_nodes);
                if (strata_dr_map_env("STRATA_ONE_DRAFT_NODES", "INK_DF2_MCAP", ns.c_str(), stderr) != 0) return false;
            }
            if (cfg.n_taps > 0) {
                const std::string ts = join_taps_csv(cfg.tap_ids, cfg.n_taps);
                if (strata_dr_map_env("STRATA_ONE_DRAFTER_TAPS", "INK_TAP_VISITS", ts.c_str(), stderr) != 0) return false;
            }
        } else if (std::strcmp(kind, "lookup") == 0) {
            { static const one_lookup_swrow rows[1] = { { "STRATA_ONE_DRAFTER", "INK_LKP", "1" } }; if (one_lookup_map(rows, 1, stderr) != 0) return false; }
            rec_open_kind(kind);   // H7-2: the owed [one-drafter] OPEN record (FABLE-RULING-REGR-5DEC.md section 55 item 3)
            wp9_active = true;
        } else if (std::strcmp(kind, "dspark") == 0) {
            if (strata_dr_map_env("STRATA_ONE_DRAFTER", "INK_DF2_NO_DSPARK", "0", stderr) != 0) return false;
            rec_open_kind(kind);   // H7-2
            wp9_active = true;
        } else {
            const char* why = (k != nullptr && k->refuse_why != nullptr && *k->refuse_why != '\0')
                              ? k->refuse_why : "kind not implemented on engine ink";
            strata_dr_rec_refused(stderr, "ink", kind, cfg.file != nullptr ? cfg.file : "", why);
            wp9_why = why;
        }
    }
    ink_one_wp2::report_drafter(true, wp9_active, wp9_why);   // one/wp2: the drafter state for the strict rule
    return true;
}

// The DFlash2 drafter of this model behind the ONE tree port (one/opt/one_df2.hpp TreePort; E5 unit DRAFT, row E5-R3-INK-026). The port object, its
// verbs, the batch verb and the records are there. Here: the target facts of the engine and the header check of the pack (df2_inspect_needs above).
// Instantiated in cuda/ink_cuda_backend.cu and in the host test tests/one/e5/DRAFT.sh.
template <class Df2T, class RunnerT, class TreeSpecT, class TapPtrsT>
struct Df2Adapter : one_df2::TreePort<Df2T, TreeSpecT, TapPtrsT> {
    bool open_df2(const std::string& file_path, RunnerT& r, Df2T* d, int v_exact) {
        strata_dr_target t;
        std::memset(&t, 0, sizeof(t));
        t.engine = "ink";
        t.vocab_size = r.m.man.c.vocab_unpadded;
        t.hidden_size = r.m.man.c.hidden;
        t.n_taps = std::min(static_cast<int>(r.tap_visits.size()), STRATA_DR_MAX_TAPS);
        for (int i = 0; i < t.n_taps; ++i) t.tap_ids[i] = r.tap_visits[static_cast<size_t>(i)];
        t.max_slots = r.max_slots;
        t.max_tree_nodes = r.tree_cap;
        t.max_tree_depth = 7;   // the DFlash2 block of this model: 7 drafts after the anchor
        t.verify_exact = v_exact ? 1 : 0;
        this->net_name = "InkDF2";
        return this->open_net(file_path, d, t, &df2_inspect_needs);
    }
};
// The name that cuda/ink_cuda_backend.cu declares (that file does not change).
template <class Df2T, class RunnerT, class TreeSpecT, class TapPtrsT>
using Port = Df2Adapter<Df2T, RunnerT, TreeSpecT, TapPtrsT>;

// The `dspark` object of the drafter port (core/one_drafter.hpp), in the form of the DFlash2 object (one/opt/one_df2.hpp TreePort): one object, the same 8 verbs, a template over the engine type.
//
// DECISION (E3 I-DSPARK, 11 Dec 2026): the object carries the drafter path of the old loop. The old fused greedy step (ink_backend.h:140 dspark_spec_step_greedy) does
// draft, verify and commit in one device call. It has no place between propose and result, because the verify is a family step. So the fused step is NOT in this object:
// it is the optional port call `fused_step` of the family (core/one_family.hpp, called by core/one_serve_draft.hpp fused()). The object has the other path:
//   old call (ink_serve.h at cb4be61)                            port verb of this object
//   backend.dspark_draft (1453)                                   propose  (gate, draft8, the length rule, a chain)
//   the ingest of the tap rows in forward_batch (ink_cuda_backend.cu 1412, 1508)   observe  (all rows of the verify window, also the rejected ones)
//   the accept and the rollback (1472-1517)                       the core: Draft::accept, family.commit, then result
//   reset_slot, the drafter context of a slot                     reset
// The core loop calls the verbs in this order (core/one_serve_draft.hpp round()): propose, family.step with verify rows, observe, accept, commit, result.
// The tap rows (E34-FIX item 5): the backend reads the rows of each pass of its own forward_batch (the read pass and the verify window, also the rejected rows): ONE read for each row.
// The verb observe stays in the port (the core calls it) and counts the call; it reads no row.
//
// DsT is the engine type that holds the DSpark context. The REAL one is ink_one_dst::DsT<InkDSpark> (ink_one_dst.h, unit U3): gate = the 15 items of ink_cuda_backend.cu:1603-1621 through GateEnv,
// ingest = a no-op, kGateGuards = kAll. It must have these members:
//   bool ready() const;                                            the drafter is loaded (InkDSpark::ready)
//   bool gate(int slot, int64_t anchor_pos);                       ALL guards AND ALL side effects that the old dspark_draft runs before draft_block8, in the same order:
//                                                                  ink_cuda_backend.cu:1603-1621 (15 items; the list with the lines is ink_one_gate.h). false = no draft in this step (the old `return 0`).
//   static constexpr unsigned kGateGuards;                         the bits of ink_one_gate.h that the gate holds. open_dspark REFUSES the type when the mask is not ink_one_gate::kAll
//                                                                  (E34-FIX item 4). The mask is a declaration; the test of the adapter proves each guard (tests/one/e3/I-DSPARK.sh part 2b).
//   void draft8(int32_t anchor_tok, int64_t anchor_pos, int32_t* ids7, float* conf7);   InkDSpark::draft_block8 (7 draft ids and their confidence)
//   void ingest(int slot, const TapPtrsT& taps, int p0, int n);    NOT CALLED by the object (E34-FIX item 5). ONE owner reads the tap rows: the BACKEND, inside forward_batch
//                                                                  (ink_cuda_backend.cu:1412-1414 and :1508-1510, switched by StepBatch::capture_taps). The wrap (ink_one_port.h) sets
//                                                                  capture_taps from want_taps and gives the core a presence handle (n_taps 1, tap_width 0, the row pointer is nullptr):
//                                                                  observe gets the handle and reads no row through it.
//   void reset_slot(int slot);                                     the drafter context of the slot is void (valid_upto = 0, the slot is not bound)
// TapPtrsT has the members `n` and `p[]` (const float* each), as InkTapPtrs.
// The save and restore verbs decline (-1): the park image of the backend holds the DSpark context (ink_cuda_backend.cu 2854-2900), and the core calls the family for it.
// E5 unit DRAFT (row E5-R3-INK-031): the port object, its verbs, the chain tree and the cost rule of the length are one/opt/one_dspark.hpp. Here: the net of this
// model (InkDsparkNet: DsT and its guards) and the open call that reads the 2 length values from data rows (pair.draft.len_a, pair.draft.len_r).
// ---------------------------------------------------------------------------------------------------------------------------------------------
}  // namespace ink_one_dr
#include "ink_one_gate.h"
#include "../one/opt/one_dspark.hpp"
namespace ink_one_dr {

// The DSpark net of this model behind the ONE dspark object (one/opt/one_dspark.hpp): the math and the guards of the engine (the contract DsT above).
template <class DsT, class TapPtrsT>
struct InkDsparkNet {
    DsT* ds = nullptr;
    static constexpr int kDrafts = 7;   // draft_block8 gives 7 ids (the block of 8 rows = the anchor + 7)
    bool bound() const { return ds != nullptr; }
    void unbind() { ds = nullptr; }
    int open(const strata_dr_target* t, char* why, size_t nwhy) const {
        if (ds == nullptr || t == nullptr) {
            strata_rd_why(why, nwhy, "dspark open: missing state or target");
            return -1;
        }
        if (t->n_taps < 1) {
            strata_rd_why(why, nwhy, "dspark open: the target gives no tap rows");
            return -1;
        }
        if (!ds->ready()) {
            strata_rd_why(why, nwhy, "dspark open: the drafter is not ready");
            return -1;
        }
        if (const char* miss = ink_one_gate::first_missing(DsT::kGateGuards)) {   // E34-FIX item 4: the gate must hold ALL guards of ink_cuda_backend.cu:1603-1621
            char m[160];
            std::snprintf(m, sizeof m, "dspark open: the gate of the engine type lacks the guard %s", miss);
            strata_rd_why(why, nwhy, m);
            return -1;
        }
        return 0;
    }
    bool ready(int slot, int64_t anchor_pos) { return ds->gate(slot, anchor_pos); }   // false = the old `return 0` before draft_block8: a plain step
    int cap(int) const { return kDrafts; }
    int draft(int, int32_t anchor_tok, int64_t anchor_pos, int32_t* ids, float* conf, int room) {
        int32_t ids7[kDrafts] = {};
        float conf7[kDrafts] = {};
        ds->draft8(anchor_tok, anchor_pos, ids7, conf7);
        if (conf7[0] < 0.0f) return 0;
        const int lim = std::min(kDrafts, room);
        int n = 0;
        while (n < lim && conf7[n] >= 0.0f) { ids[n] = ids7[n]; conf[n] = conf7[n]; ++n; }
        return n;
    }
    void observe(int slot, const strata_dr_taps* taps, int64_t p0, int n) {
        (void) slot; (void) taps; (void) p0; (void) n;   // E34-FIX item 5: the backend owns the read of the tap rows (ink_cuda_backend.cu:1412-1414, :1508-1510); nothing is read here
    }
    void reset(int slot) { ds->reset_slot(slot); }
};

template <class DsT, class TapPtrsT>
struct DSparkObject : one_dspark::Object<InkDsparkNet<DsT, TapPtrsT>> {
    strata_drafter& port = this->drafter;
    DSparkObject() { this->engine = "ink"; }

    // Open the object over the DSpark of the engine. t: the target facts (the same row as for the DFlash2 adapter). f: the facts that hold the rows
    // pair.draft.len_a and pair.draft.len_r of the cost rule (model x PC). false: refused (a REFUSED record is written).
    bool open_dspark(DsT& d, const strata_dr_target& t, const strata_one_facts* f) {
        this->close();
        this->net.ds = &d;
        double a = 0.0, r = 0.0;
        this->keep = one_dspark::len_rows(f, &a, &r) ? one_dspark::cost_rule(a, r) : one_dspark::Keep();
        strata_dr_needs& nd = this->needs;
        std::memset(&nd, 0, sizeof(nd));
        nd.n_taps = std::max(0, std::min(t.n_taps, STRATA_DR_MAX_TAPS));
        for (int i = 0; i < nd.n_taps; ++i) nd.tap_ids[i] = -1;   // the tap list is the one of the engine; -1 = any (as the DFlash2 object with no list)
        nd.tap_width = t.hidden_size;
        nd.tap_positions = STRATA_DR_TAP_ALL;
        nd.kv_kind = STRATA_DR_KV_GROW;
        nd.per_slot_state = 1;
        nd.forms = STRATA_DR_FORM_CHAIN;
        nd.block = InkDsparkNet<DsT, TapPtrsT>::kDrafts + 1;
        nd.hidden_size = t.hidden_size;
        return this->open_net(t);
    }
};
template <class DsT, class TapPtrsT>
using DSpark = DSparkObject<DsT, TapPtrsT>;

}  // namespace ink_one_dr
