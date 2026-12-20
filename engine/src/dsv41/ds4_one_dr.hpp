// ds4_one_dr.hpp - one/core3: the DeepSeek adapter of core/one_drafter.hpp (step D1, 28 Nov 2026).
// DRAFTERS-DESIGN.md section 3.1: switch map for kind lookup only in step D1 (DS4_CTXDRAFT=1); no call-site change.
// Reads and writes no env directly (uses core/one_drafter.hpp, so no new DeepSeek lint allow row in this file).
#pragma once

#include <cstdio>
#include <cstring>

#include "../one/core/one_drafter.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <vector>

#include "strata/spec/suffix_drafter.hpp"   // u9c: the parent lookup drafter (unset STRATA_ONE_DRAFTER = this class, as before WP9)

#include "../one/core/one_lookup.hpp"   // one/lookup (WP9): the lookup drafter behind the port
#include "ds4_one_wp2.hpp"                  // one/wp2: report_drafter
#include "../one/opt/one_df2.hpp"   // one/ds-df2-eng: the DFlash2 pack, fit and port (STRATA_ONE_DRAFTER=dflash2; unset = no effect)
#include <string>   // one/ds-df2-eng

namespace ds4_one_dr {

// The lookup drafter of the context drafts (DS4_CTXDRAFT=1) through the port. It has the calls of strata::spec::SuffixDrafter
// that ds4_main.cpp uses, with the same results (core one_lookup, rule "suffix" or "suffix_agree"). The core keeps the one history.
struct HistView {   // a read-only view over the core history (data and size, as the calls of std::vector that ds4_main.cpp uses)
    const int32_t* p;
    size_t n;
    const int32_t* data() const { return p; }
    size_t size() const { return n; }
};

// u9c (FABLE-PLAN-2040 19.3 row 9): true when STRATA_ONE_DRAFTER names the kind lookup or dflash2 (set in apply()). Unset = false = the
// parent: the plain suffix drafter is then strata::spec::SuffixDrafter, and the agreement variant is a core lookup handle with no port
// (E5 unit DRAFT, row E5-R3-DS-001: the core rule suffix_agree is the one body of that variant; a handle writes no STATE record).
inline bool& lookup_by_one() { static bool v = false; return v; }

class Lookup {
public:
    // The path is chosen at the construction by lookup_by_one(). kind "suffix" or "suffix_agree" (the rules of core one_lookup).
    Lookup(const char* kind, int min_match, int max_match, size_t capacity_tokens) {
        if (!lookup_by_one()) {
            if (kind != nullptr && std::strcmp(kind, "suffix_agree") == 0) {   // SW1 (U9c MINOR 2): a null kind = the plain suffix drafter, no crash
                h_ = one_lookup_open_cap("suffix_agree", min_match, max_match, capacity_tokens);
                if (h_ == nullptr) throw std::bad_alloc();
            } else
                ps_.reset(new strata::spec::SuffixDrafter(min_match, max_match, capacity_tokens));
            return;
        }
        p_ = one_lp_open(kind, min_match, max_match, capacity_tokens, 1);
        if (p_ == nullptr) throw std::bad_alloc();
    }
    ~Lookup() { one_lookup_close(h_); if (p_ != nullptr) one_lp_free(p_); }
    Lookup(const Lookup&) = delete;
    Lookup& operator=(const Lookup&) = delete;
    bool by_port() const { return p_ != nullptr; }
    void reset() {
        if (ps_) ps_->reset();
        else if (h_ != nullptr) one_lookup_reset(h_);
        else one_lp_reset(p_, 0);
    }
    void append(const int32_t* t, size_t n) {
        if (ps_) ps_->append(t, n);
        else if (h_ != nullptr) {   // the core takes an int count: the blocks of one_lp_append
            for (size_t i = 0; i < n;) {
                const int c = (n - i > 1000000) ? 1000000 : (int) (n - i);
                one_lookup_observe(h_, (const int*) (t + i), c);
                i += (size_t) c;
            }
        } else one_lp_append(p_, 0, t, n);
    }
    // One extra token (the anchor) = the port verb propose (a chain tree). Other forms: the verbs of the lookup data kind.
    int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out) {
        if (ps_) return ps_->propose_after(extra, n_extra, max_k, out);
        if (h_ != nullptr) return one_lookup_propose_after(h_, extra, n_extra, max_k, out);
        if (n_extra == 1 && extra != nullptr && max_k >= 1 && max_k < STRATA_DR_MAX_TREE) {
            int32_t tok[STRATA_DR_MAX_TREE];
            int16_t par[STRATA_DR_MAX_TREE];
            uint8_t dep[STRATA_DR_MAX_TREE];
            float scr[STRATA_DR_MAX_TREE];
            uint8_t src[STRATA_DR_MAX_TREE];
            strata_dr_tree t;
            strata_dr_budget b;
            t.n = 0; t.cap = max_k + 1; t.tok = tok; t.parent = par; t.depth = dep; t.score = scr; t.src = src;
            b.max_nodes = max_k + 1; b.max_depth = max_k; b.chain_only = 1; b.draft_us = 0; b.fixed_us = 0; b.node_us = 0;
            const int n = p_->base.propose(&p_->base, 0, extra[0], 0, &b, &t);
            for (int i = 1; i < n; ++i) out[i - 1] = tok[i];
            return n > 1 ? n - 1 : 0;
        }
        return one_lp_propose_after(p_, 0, extra, n_extra, max_k, out);
    }
    int last_match() const {
        if (ps_) return ps_->last_match();
        if (h_ != nullptr) return one_lookup_last_match(h_);
        return one_lp_last_match(p_, 0);
    }
    size_t size() const {
        if (ps_) return ps_->size();
        if (h_ != nullptr) return one_lookup_size(h_);
        return one_lp_size(p_, 0);
    }
    HistView history() const {
        if (ps_) return HistView{ps_->history().data(), ps_->history().size()};
        if (h_ != nullptr) return HistView{one_lookup_history(h_), one_lookup_size(h_)};
        return HistView{one_lp_history(p_, 0), one_lp_size(p_, 0)};
    }

private:
    one_lookup_port* p_ = nullptr;                      // STRATA_ONE_DRAFTER names lookup or dflash2: the core port
    std::unique_ptr<strata::spec::SuffixDrafter> ps_;   // unset: the parent suffix drafter
    one_lookup* h_ = nullptr;                           // unset: the agreement variant (core handle, rule suffix_agree)
};

// one/m1: true when STRATA_ONE_DRAFTER names the kind dspark (set in apply(); read by main() after the hub). Unset = false = the parent.
inline bool& want_dspark() { static bool v = false; return v; }
// one/m1: the STATE group drafter_rt: the context-draft switches as read after the hub, and the DSpark state. read_before_hub = 0 by rule 5a.
inline void report_read_time(bool ctx_on, int cap, int need, bool dspark, bool dspark_auto, bool spec) {
    strata_one_state_num("drafter_rt", "read_before_hub", 0);
    strata_one_state_num("drafter_rt", "ctx_on", ctx_on ? 1 : 0);
    strata_one_state_num("drafter_rt", "ctx_cap", cap);
    strata_one_state_num("drafter_rt", "ctx_min", need);
    strata_one_state_str("drafter_rt", "dspark", !dspark ? "none" : (!spec ? "off" : (dspark_auto ? "auto" : "on")));
    strata_one_state_num("drafter_rt", "dspark_by_one", want_dspark() ? 1 : 0);
}

// one/ds-df2-eng (29 Nov 2026): the DFlash2 drafter on engine ds4 through the port (kind dflash2, core/one_df2.hpp). STRATA_ONE_DRAFTER
// unset or without dflash2: asked stays false and df2_live() returns false at its first line (the parent path). The network compute is
// the upstream Strata drafter (core/dflash2.cpp) on the card, bound with df2_bind() by the device unit, with the tap source (the
// DeepSeek hidden states at the tap layers of the pack). Not bound: one REFUSED record, the parent path. The verify is Model::verify.
struct Df2State {
    bool asked = false, header_ok = false, checked = false, live = false;
    one_df2_dims dims{};
    std::string file;
    one_df2_net net{};
    one_df2_tap_fn tap = nullptr;
    one_df2_low_fn low = nullptr;   // rev3: the lowest row the tap source holds (optional)
    void* tap_ctx = nullptr;
    strata_drafter* port = nullptr;
    std::vector<int32_t> seen;   // the history the port observed (a restore or another conversation: a new epoch)
};
inline Df2State& df2() {
    static Df2State s;
    return s;
}
// The device unit (or a desk test) binds the net and the tap source before the first round.
inline void df2_bind(one_df2_net net, one_df2_tap_fn tap, void* tap_ctx, one_df2_low_fn low = nullptr) {
    Df2State& s = df2();
    s.net = net;
    s.tap = tap;
    s.tap_ctx = tap_ctx;
    s.low = low;
}
// HS-4 (hot swap): the model that unloads takes its drafter state with it. The port (made at the first round for that model), the net, the tap source and the history are closed
// and cleared, and the next round decides again (df2_live). The switch, the header and the file of the DFlash2 pack stay: they are data of the switch, not of the model.
inline void df2_close() {
    Df2State& s = df2();
    if (s.port != nullptr) {
        s.port->close(s.port);
        s.port = nullptr;
    }
    s.net = one_df2_net{};
    s.tap = nullptr;
    s.low = nullptr;
    s.tap_ctx = nullptr;
    s.checked = false;
    s.live = false;
    s.seen.clear();
}
// rev3: the ds4 model asks this before it sizes the tap buffers: STRATA_ONE_DRAFTER=dflash2 and the pack header read (unset: false, the parent)
inline bool df2_asked_with_pack() { return df2().asked && df2().header_ok; }
inline const one_df2_dims* df2_dims() { return df2().header_ok ? &df2().dims : nullptr; }
// apply(): kind dflash2 in STRATA_ONE_DRAFTER. The pack header is read now (sizes as data); the fit to the target at the first round.
inline bool df2_open_header(const char* file) {
    Df2State& s = df2();
    char why[200] = {0};
    s.asked = true;
    s.file = file != nullptr ? file : "";
    if (one_df2_read_header(file, &s.dims, why, sizeof why) != 0) {
        strata_dr_rec_refused(stderr, "ds4", "dflash2", s.file.c_str(), why);
        return false;
    }
    s.header_ok = true;
    std::fprintf(stderr, "[one-drafter] ds4 dflash2 pack: hidden %d, layers %d, vocab %lld, block %d, window %d, mask_token %d, %d taps, %d tensors, %llu data bytes\n",
                 s.dims.hidden, s.dims.layers, s.dims.vocab, s.dims.block, s.dims.window, s.dims.mask_token, s.dims.n_taps, s.dims.n_tensors,
                 s.dims.data_bytes);
    return true;
}
// The first round decides once: the pack fits the target, a net and a tap source are bound.
inline bool df2_live(int target_dim, int target_vocab) {
    Df2State& s = df2();
    if (!s.asked) return false;
    if (s.checked) return s.live;
    s.checked = true;
    if (!s.header_ok) return false;   // (its REFUSED record is written)
    char why[200] = {0};
    if (one_df2_fit(&s.dims, target_dim, 0, target_vocab, why, sizeof why) != 0) {
        strata_dr_rec_refused(stderr, "ds4", "dflash2", s.file.c_str(), why);
        return false;
    }
    if (s.net.draft == nullptr || s.net.ingest == nullptr || s.tap == nullptr) {
        strata_dr_rec_refused(stderr, "ds4", "dflash2", s.file.c_str(),
                              "no DFlash2 net and tap source are bound on engine ds4 in this build (the device unit: box nvcc)");
        return false;
    }
    s.port = one_df2_port_make(&s.dims, s.net, s.tap, s.tap_ctx);
    if (s.port != nullptr) static_cast<one_df2_port*>(s.port->self)->low = s.low;   // rev3
    if (s.port == nullptr) {
        strata_dr_rec_refused(stderr, "ds4", "dflash2", s.file.c_str(), "no memory for the port");
        return false;
    }
    strata_dr_rec_open(stderr, "ds4", "dflash2", s.file.c_str(), s.port->needs, "chain", s.dims.block, 1);
    // rev2 (architect ruling 23:42: one switch value = one drafter): the STATE line names each live drafter
    std::fprintf(stderr, "[one-drafter] STATE ds4 live drafters: dflash2%s\n", one_lp_lkt_on() ? ",lookup (STRATA_ONE_DRAFTER_LKT=1)" : "");
    s.live = true;
    return true;
}
// rev2: the lookup drafts of lane-v31 run beside DFlash2 only with STRATA_ONE_DRAFTER_LKT=1 (WP9C form). STRATA_ONE_DRAFTER without
// dflash2 (unset, or lookup): true, the parent rule. DS4_CTXDRAFT=1 stays set for dflash2: Model::verify needs its backups (ctx_on).
inline bool df2_lookup_beside() { return !df2().asked || one_lp_lkt_on() != 0; }
// The drafts after y (the token at pos, not fed yet): the committed rows [0, pos) are observed first (only the new ones), then one
// block. h: what the state holds (Model::tokens()). Returns the count of drafts (at most kmax and block - 1).
inline int df2_drafts(const std::vector<int32_t>& h, int64_t pos, int32_t y, int kmax, std::vector<int>& drafts) {
    Df2State& s = df2();
    drafts.clear();
    if (!s.live || kmax <= 0 || (int64_t) h.size() != pos) return 0;
    one_df2_port* p = (one_df2_port*) s.port->self;
    if (s.seen.size() > h.size() || (!s.seen.empty() && std::memcmp(s.seen.data(), h.data(), s.seen.size() * sizeof(int32_t)) != 0)) {
        s.port->reset(s.port, 0);
        s.seen.clear();
    }
    int64_t from = p->next_pos >= 0 ? p->next_pos : 0;
    if (p->next_pos < 0 && s.dims.window > 0 && pos > s.dims.window) from = pos - s.dims.window;
    if (pos > from) s.port->observe(s.port, 0, nullptr, from, (int) (pos - from));
    s.seen.assign(h.begin(), h.end());
    const size_t tcap = (size_t) (s.dims.block > 0 ? s.dims.block : 1) + 1;
    std::vector<int32_t> tok(tcap);
    std::vector<int16_t> par(tcap);
    std::vector<uint8_t> dep(tcap);
    std::vector<float> scr(tcap);
    std::vector<uint8_t> src(tcap);
    strata_dr_tree t;
    strata_dr_budget b;
    t.n = 0; t.cap = (int) tcap; t.tok = tok.data(); t.parent = par.data(); t.depth = dep.data(); t.score = scr.data(); t.src = src.data();
    b.max_nodes = kmax + 1; b.max_depth = kmax; b.chain_only = 1; b.draft_us = 0; b.fixed_us = 0; b.node_us = 0;
    if (strata_dr_rule_plain(pos)) return 0;   // B10 (UB-T10): a plain step by context; rule unset = 0 = the parent
    const int n = s.port->propose(s.port, 0, y, pos, &b, &t);
    for (int i = 1; i < n; ++i) drafts.push_back((int) tok[i]);
    return (int) drafts.size();
}

inline bool apply(const strata_one_facts* facts = nullptr) {
    // B10 (UB-T10): read STRATA_ONE_DRAFT_RULE (a bad value = exit 2). FX1: the hub (ds4_one_hub.hpp) loads the pair facts and gives them here.
    if (strata_dr_rule_apply(facts, stderr) != 0) return false;
    if (!strata_dr_on()) return true;
    strata_dr_cfg cfg;
    if (strata_dr_cfg_load(&cfg, stderr) != 0) return false;
    if (!cfg.active) return true;
    bool wp9_active = false;   // one/wp2: the drafter report
    const char* wp9_why = nullptr;
    for (int i = 0; i < cfg.n_kinds; ++i) {
        const char* kind = cfg.kinds[i];
        const strata_dr_kind* k = strata_dr_kind_find(kind);
        if (std::strcmp(kind, "lookup") == 0) {
            { static const one_lookup_swrow rows[1] = { { "STRATA_ONE_DRAFTER", "DS4_CTXDRAFT", "1" } }; if (one_lookup_map(rows, 1, stderr) != 0) return false; }
            wp9_active = true;
            lookup_by_one() = true;   // u9c: the lookup drafter runs through the core port only when STRATA_ONE_DRAFTER names it
            strata_dr_needs needs;
            std::memset(&needs, 0, sizeof(needs));
            needs.forms = STRATA_DR_FORM_CHAIN;
            needs.per_slot_state = 1;
            strata_dr_rec_open(stderr, "ds4", "lookup", "", &needs, "chain", cfg.max_nodes, 1);
        } else if (std::strcmp(kind, "dspark") == 0) {   // one/m1: the DeepSeek DSpark drafter; main() maps it to --dspark on (ds4_main.cpp, after the hub)
            want_dspark() = true;
            wp9_active = true;
            strata_dr_needs needs;
            std::memset(&needs, 0, sizeof(needs));
            needs.forms = STRATA_DR_FORM_CHAIN;
            strata_dr_rec_open(stderr, "ds4", "dspark", "", &needs, "chain", cfg.max_nodes, 1);
        } else if (std::strcmp(kind, "dflash2") == 0) {   // one/ds-df2-eng: the pack header now, the fit at the first round
            if (df2_open_header(cfg.file)) {
                // verify() of drafts that do not come from DSpark needs its backups (lane-v31 ctx_on): the same map form as lookup
                if (strata_dr_map_env("STRATA_ONE_DRAFTER", "DS4_CTXDRAFT", "1", stderr) != 0) return false;
                lookup_by_one() = true;   // u9c: a lookup beside dflash2 (STRATA_ONE_DRAFTER_LKT=1) uses the core port
                wp9_active = true;
            } else {
                wp9_why = "dflash2 pack refused";
            }
        } else {
            const char* why = (k != nullptr && k->refuse_why != nullptr && *k->refuse_why != '\0')
                              ? k->refuse_why : "kind not wired on engine ds4 in step D1";
            strata_dr_rec_refused(stderr, "ds4", kind, cfg.file != nullptr ? cfg.file : "", why);
            wp9_why = why;
        }
    }
    ds4_one_wp2::report_drafter(true, wp9_active, wp9_why);   // one/wp2: the drafter state for the strict rule
    return true;
}

}  // namespace ds4_one_dr
