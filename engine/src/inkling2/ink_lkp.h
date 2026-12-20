// ink_lkp.h - ink/lkp: the host lookup drafter (lane LKP; fable-path-review/DRAFTERS-26NOV.md rank 2; lkp26/DESK-CHECK.md).
// Header only. No card state: it runs on every slot, at every loop count, and past the DSpark latch.
// One State for each request: an n-gram index over the request history (prompt + output) and a gate in the SpecCtl form.
// Rule 1 (source): the key is the last NMIN tokens of the history. The source is the most recent earlier position with the
//   same key (the tokens are compared, not only the hash). The offer is the tokens that followed the source.
// Rule 2 (gate): the match length m puts the offer in a class (m < 2 NMIN, m < 4 NMIN, else). Each class keeps a decayed mean g of
//   the accepted offer tokens. The gate length is floor(g) + 1. A full accept adds 1 to g (the run can be longer).
//   The offer itself is kmax tokens; the gate length applies only beside the DSpark branch (rule 3).
//   The gate learns on every fused step from the EMITTED tokens (observe): the accepted count is the common prefix of the offer
//   and the emitted tokens, cut at the emit. Thus a class learns also when its offer did not go into the tree.
// Rule 3 (use): a lookup-only step (the drafter is off) uses the full offer: a wrong node costs a small part of the plain word
//   that an accepted token saves. A step with the DSpark branch uses the first mix_len() tokens: only with INK_LKP_MIX=1 and
//   only when the class predicts a run longer than the decayed mean emit e of the request.
//   Reason: DESK-CHECK.md section 5 (lookup-only: full offer -17.2 %, gated -16.2 %; beside DSpark: about 0 [E]).
// Rule 4 (limits): the caller gives kmax. The backend cuts the offer to its own limits (tree cap at load, kernel depth).
// Settings (env, read once; out of range = the default): INK_LKP_NMIN (2..64, default 4: DESK-CHECK.md section 5),
//   INK_LKP_DECAY (0..0.99, default 0.75), INK_LKP_K0 (0..63, default 1), INK_LKP_MIX (0/1, default 0). No model constant.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>   // ink/lkpf: the [ink-lkpf] record
#include <cstdlib>
#include <vector>
#include "../one/core/one_lookup.hpp"   // one/lookup (WP9): the lookup drafter behind the port

namespace ink_lkp {

constexpr int kOfferMax = 64;      // the offer buffer of the caller (a buffer size, not a tree limit)
constexpr int kMatchExtend = 64;   // the backward compare that measures the match length m (a cost bound, not a model value)

inline int env_i(const char* k, int lo, int hi, int dflt) {
    const char* v = strata_one_env(k);   // one/inv-b13: getenv, then the core overlay (alias and profile rows)
    if (!v || !*v) return dflt;
    char* e = nullptr;
    const long x = std::strtol(v, &e, 10);
    return (e == v || *e || x < lo || x > hi) ? dflt : (int)x;
}
inline double env_d(const char* k, double lo, double hi, double dflt) {
    const char* v = strata_one_env(k);   // one/inv-b13: getenv, then the core overlay (alias and profile rows)
    if (!v || !*v) return dflt;
    char* e = nullptr;
    const double x = std::strtod(v, &e);
    return (e == v || *e || !(x >= lo && x <= hi)) ? dflt : x;
}

struct Cfg { int nmin; double decay; double k0; bool mix; };
inline const Cfg& cfg() {
    static const Cfg c{env_i("INK_LKP_NMIN", 2, 64, 4), env_d("INK_LKP_DECAY", 0.0, 0.99, 0.75), env_d("INK_LKP_K0", 0.0, 63.0, 1.0),
                       env_i("INK_LKP_MIX", 0, 1, 0) == 1};
    return c;
}

// ==== ink/lkpf (lever LKPF, class B; lane wf29-draftx package b130, DRAFTING-NEXT.md section 3) ============================
// INK_LKPF=1 (with INK_LKP=1): a long match (m >= INK_LKPF_M, 2..64, default 8) at a long history (length >= INK_LKPF_CTX,
// 0..1048576, default 16384) puts the FULL offer beside the drafter branch; the backend cuts it to its limits (rule 4).
// Other steps keep rule 3. Unset: the parent (mix_len()). Read once. No model constant.
struct LkpfCfg { bool on; int m; long ctx; };
inline const LkpfCfg& lkpf_cfg() {
    static const LkpfCfg c{env_i("INK_LKPF", 0, 1, 0) == 1, env_i("INK_LKPF_M", 2, 64, 8), (long)env_i("INK_LKPF_CTX", 0, 1 << 20, 16384)};
    return c;
}
// ink/lkpf: the RUN record at the first full offer of the process and at each 64th (n = the full offers so far).
inline void lkpf_note(int m, size_t pos, int len) {
    static long long n = 0;
    ++n;
    if ((n & 63) == 1)
        std::fprintf(stderr, "[ink-lkpf] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"n\":%lld,\"m\":%d,\"pos\":%zu,\"len\":%d,\"min_m\":%d,\"min_ctx\":%ld}\n",
                     n, m, pos, len, lkpf_cfg().m, lkpf_cfg().ctx);
}

class State {   // one/lookup (WP9C): a thin shell over the core drafter port (one_lookup_port, slot 0), rule "ngram" (index, source, gate). Same calls as WP9.
public:
    State() : p_(nullptr) {}   // no table yet: a slot with INK_LKP unset allocates nothing more than the parent did (it opens on first use)
    ~State() { one_lp_free(p_); }
    State(const State& o) : p_(o.p_ != nullptr ? one_lp_clone(o.p_) : nullptr) {}
    State& operator=(const State& o) {
        if (this != &o) { one_lookup_port* c = o.p_ != nullptr ? one_lp_clone(o.p_) : nullptr; one_lp_free(p_); p_ = c; }
        return *this;
    }
    State(State&& o) noexcept : p_(o.p_) { o.p_ = nullptr; }
    State& operator=(State&& o) noexcept {
        if (this != &o) { one_lp_free(p_); p_ = o.p_; o.p_ = nullptr; }
        return *this;
    }
    void reset() { one_lp_reset(p_, 0); }   // an unopened State is already the reset State
    // Write up to kmax tokens that follow the most recent earlier copy of the last NMIN tokens of h. Returns the count.
    int propose(const std::vector<int32_t>& h, int kmax, int32_t* out) { return one_lp_propose_hist(use_(), 0, h.data(), h.size(), kmax, out); }
    // Rule 3: the offer may go beside the DSpark branch (INK_LKP_MIX=1 and a predicted run longer than the mean emit).
    bool mix_ok() const { return one_lp_mix_ok(p_, 0) != 0; }
    int mix_len() const { return one_lp_mix_len(p_, 0); }   // the gate length beside the DSpark branch (0 = none)
    int gate_len() const { return one_lp_gate_len(p_, 0); }
    // ink/lkpf: true when the LKPF rule gives the full offer of n tokens (INK_LKPF=1, a valid offer, m and the history long).
    bool lkpf_hit(int n, size_t L) const {   // inv-rec: L = the history length of the offer (rq.hist.size())
        const LkpfCfg& f = lkpf_cfg();
        return f.on && n > 0 && match_len() >= f.m && (long)L >= f.ctx;
    }
    int match_len() const { return one_lp_last_match(p_, 0); }   // ink/lkpf: the match length of the last offer (core)
    // After each fused step: the gate learns from the emitted tokens (rule 2) and e follows the emit.
    void observe(const int32_t* offer, int n, const int32_t* emitted, int n_emit) { one_lp_learn(use_(), 0, offer, n, emitted, n_emit); }
    // used = offer tokens that can be checked, acc = accepted offer tokens.
    void update(int used, int acc) { one_lp_update(p_, 0, used, acc); }   // an unopened State has no class: nothing to learn
    // U9b: before the open the gate is the parent value: k0 for a class 0..2, else 0.0 (the parent State() set g_ = k0).
    // Test: desk x5/U9b/lkp_gate_test.cpp (unset and set env give the parent State of fa7c05b).
    double gate(int c) const { return p_ != nullptr ? one_lp_gate(p_, 0, c) : (c >= 0 && c < 3 ? cfg().k0 : 0.0); }

private:
    one_lookup_port* use_() {
        if (p_ == nullptr) {
            p_ = one_lp_open("ngram", cfg().nmin, kMatchExtend, 0, 1);
            one_lp_gate_set(p_, cfg().decay, cfg().k0, cfg().mix ? 1 : 0);
        }
        return p_;
    }
    one_lookup_port* p_;
};

}  // namespace ink_lkp
