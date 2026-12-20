/* opt/one_dspark.hpp - E5 unit DRAFT (ruling desk/qwen4/plan/rulings/ONE-MOVES-14dec.md section 4, 14 Dec 2026): the ONE DSpark port object (drafter kind
 * dspark) of the ONE ENGINE core. ASD-STE100. Host code only, C++17. No engine type, no model name, no model constant, no switch name.
 * It takes the place of 2 family port objects: the one of unit I-DSPARK (inkling2/ink_one_dr.h) and the one of unit D-FAM (dsv41/ds4_family.hpp).
 * The port verbs (core/one_drafter.hpp) and the batch verb (opt/one_drafter_batch.hpp) are here only. A family gives its NET (the math of its drafter
 * network and its guards) and its length rule. No behaviour change: each family gets the trees, the counts and the records of its old object.
 *
 * NetT, the net of a family. The object calls each member; a member that a family does not need does nothing.
 *   bool bound() const;            false: no engine object (a closed or a refused drafter): no draft and no count
 *   void unbind();                 the close verb
 *   int  open(const strata_dr_target* t, char* why, size_t nwhy);       0: the net runs on the target t; -1: why
 *   bool ready(int slot, int64_t anchor_pos);      false: a plain step for this slot. Each guard and side effect of the family runs inside, before the draft.
 *   int  cap(int n) const;         the most drafts of one window when n conversations draft in one pass
 *   int  draft(int slot, int32_t anchor_tok, int64_t anchor_pos, int32_t* ids, float* conf, int room);   the drafts of one conversation; count (<= 0: none)
 *   void observe(int slot, const strata_dr_taps* taps, int64_t p0, int n);
 *   void reset(int slot);
 * Guards of the port verbs. A port with no object (d or d->self is NULL): each verb declines. A refused open (the verb open, or open_net) unbinds the net:
 * no draft and no count. An open call is not a condition of a draft: a family can add the drafter to the loop with no open call; the guards of its net hold then.
 * Only for a net with a pass of several conversations (needed only when batch() is called):
 *   bool live() const;   int max_batch() const;   bool can_draft_multi(const int* slots, int k);
 *   bool draft_multi(const int* slots, const int32_t* ys, int k, std::vector<std::vector<int>>& ids, std::vector<std::vector<float>>& conf);
 */
#ifndef STRATA_ONE_DSPARK_HPP
#define STRATA_ONE_DSPARK_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

#include "one_drafter_batch.hpp"   /* it brings core/one_drafter.hpp */

namespace one_dspark {

/* The length rule: how many of the n drafts of one conversation the window takes (0 .. n), from their confidences. */
typedef std::function<int(const float* conf, int n)> Keep;

/* The cost rule of the length: nd in [min(2, cap) .. cap] that maximizes (1 + sum of the joint survival) / (1 + a * (1 - r^(nd + 1))).
 * conf: the confidence of the draft k (k = 1 .. cap) is conf[k - 1]; cap >= 1. a and r are data (len_rows below). */
inline int pick_len(const float* conf, int cap, double a, double r) {
    double best_rate = -1.0;
    int best_nd = std::min(2, cap);
    double cum_p = 1.0;
    double e_tok = 1.0;
    for (int k = 1; k <= cap; ++k) {
        cum_p *= std::max(0.0, std::min(1.0, static_cast<double>(conf[k - 1])));
        e_tok += cum_p;
        if (k >= 2 || k == cap) {
            const double exp_frac = 1.0 - std::pow(r, static_cast<double>(k + 1));
            const double rate = e_tok / (1.0 + a * exp_frac);
            if (rate > best_rate) { best_rate = rate; best_nd = k; }
        }
    }
    return best_nd;
}
inline Keep cost_rule(double a, double r) {
    return [a, r](const float* conf, int n) { return pick_len(conf, n, a, r); };
}
/* The values of the cost rule: the data rows pair.draft.len_a (>= 0) and pair.draft.len_r (in 0 .. 1) of the pair file (model x PC).
 * false: a row is not there or its value is bad. */
inline bool len_rows(const strata_one_facts* f, double* a, double* r) {
    if (f == NULL || strata_one_get_any(f, "pair.draft.len_a") == NULL || strata_one_get_any(f, "pair.draft.len_r") == NULL) return false;
    if (!strata_one_fact_dbl(f, "pair.draft.len_a", a) || !(*a >= 0.0 && *a <= 1e9)) return false;
    if (!strata_one_fact_dbl(f, "pair.draft.len_r", r) || !(*r > 0.0 && *r < 1.0)) return false;
    return true;
}

/* The ONE port object. drafter is the port (core/one_drafter.hpp); the family adapter gives it to the core. */
template <class NetT>
struct Object {
    typedef one_dspark::Keep Keep;
    strata_drafter drafter{};
    strata_drafter_batch bport{};
    strata_dr_needs needs{};
    strata_dr_target target{};
    NetT net;
    Keep keep;                        /* the length rule; empty = no draft */
    const char* engine = nullptr;     /* the engine name of the [one-drafter] records; NULL = no record */
    std::FILE* log = stderr;
    bool open_ok = false;
    long long n_steps = 0, n_nodes = 0, n_emit = 0, n_fallback = 0, n_observe = 0;

    explicit Object(NetT n = NetT(), Keep k = Keep(), std::FILE* lg = stderr) : net(std::move(n)), keep(std::move(k)), log(lg) {
        needs.per_slot_state = 1;
        needs.forms = STRATA_DR_FORM_CHAIN;
        wire();
    }
    Object(const Object&) = delete;
    Object& operator=(const Object&) = delete;

    bool active() const { return open_ok && net.bound(); }

    void wire() {
        std::memset(&drafter, 0, sizeof(drafter));
        drafter.needs = &needs;
        drafter.open = &Object::cb_open;
        drafter.propose = &Object::cb_propose;
        drafter.observe = &Object::cb_observe;
        drafter.result = &Object::cb_result;
        drafter.reset = &Object::cb_reset;
        drafter.save = &Object::cb_save;
        drafter.restore = &Object::cb_restore;
        drafter.close = &Object::cb_close;
        drafter.self = this;
    }

    /* Open over the net, through the verb open. The family sets net, needs, keep and engine first. false: refused (a REFUSED record; the verb open unbinds the net). */
    bool open_net(const strata_dr_target& t) {
        n_steps = n_nodes = n_emit = n_fallback = 0;
        target = t;
        wire();
        char why[256] = {};
        if (drafter.open(&drafter, nullptr, &target, why, sizeof(why)) != 0) {
            if (engine != nullptr) strata_dr_rec_refused(log, engine, "dspark", "", why);
            return false;
        }
        if (engine != nullptr) strata_dr_rec_open(log, engine, "dspark", "", &needs, "chain", needs.block, 0);
        return true;
    }
    void close() {
        if (drafter.close != nullptr && open_ok) drafter.close(&drafter);
        open_ok = false;
        net.unbind();
    }

    /* The batch verb: the drafts of several conversations in one pass of the net. Only for a net with such a pass. */
    strata_drafter_batch* batch() {
        bport.base = &drafter;
        bport.max_batch = net.max_batch();
        bport.propose_batch = &Object::cb_propose_batch;
        return &bport;
    }

    /* The tree of one conversation: the anchor and a chain of the drafts that the length rule takes. The score of a node is the joint survival up to it,
     * with a floor above 0, so that the chain cut of the core (the best path by the sum of the scores) keeps the length that the rule chose. */
    int chain(strata_dr_tree* out, int32_t anchor, const int32_t* ids, const float* conf, int n, int room) const {
        if (out == nullptr) return 0;
        const int cap = std::max(0, std::min(std::min(n, room), out->cap - 1));
        if (cap <= 0) return 0;
        const int nd = std::max(0, std::min(keep(conf, cap), cap));
        if (nd == 0) return 0;
        out->n = 1 + nd;
        out->tok[0] = anchor; out->parent[0] = -1; out->depth[0] = 0; out->score[0] = 1.0f; out->src[0] = 0;
        float cum = 1.0f;
        for (int i = 1; i <= nd; ++i) {
            cum *= std::max(0.0f, std::min(1.0f, conf[i - 1]));
            out->tok[i] = ids[i - 1];
            out->parent[i] = static_cast<int16_t>(i - 1);
            out->depth[i] = static_cast<uint8_t>(i);
            out->score[i] = std::max(cum, 1e-6f);
            out->src[i] = 0;
        }
        return out->n;
    }

    static Object* of(strata_drafter* d) { return d != nullptr ? static_cast<Object*>(d->self) : nullptr; }   /* NULL: a port with no object */

    static int cb_open(strata_drafter* d, const strata_reader* /*file*/, const strata_dr_target* t, char* why, size_t nwhy) {
        Object* s = of(d);
        if (s == nullptr) {
            strata_rd_why(why, nwhy, "dspark open: the port has no object");
            return -1;
        }
        s->open_ok = false;
        const auto refused = [s]() { s->net.unbind(); return -1; };   /* a refused open leaves no bound net: no draft and no count */
        if (s->net.open(t, why, nwhy) != 0) return refused();
        if (!s->keep) {
            strata_rd_why(why, nwhy, "dspark open: no length rule (a keep rule of the engine, or the rows pair.draft.len_a and pair.draft.len_r)");
            return refused();
        }
        if (t != nullptr && strata_dr_fit_target(&s->needs, t, why, nwhy) != 0) return refused();
        s->open_ok = true;
        return 0;
    }
    static int cb_propose(strata_drafter* d, int slot, int32_t anchor_tok, int64_t anchor_pos, const strata_dr_budget* b, strata_dr_tree* out) {
        Object* s = of(d);
        if (s == nullptr || !s->net.bound() || !s->keep || b == nullptr || out == nullptr) return 0;
        if (!s->net.ready(slot, anchor_pos)) {   /* a plain step */
            ++s->n_fallback;
            return 0;
        }
        int32_t ids[STRATA_DR_MAX_TREE] = {};
        float conf[STRATA_DR_MAX_TREE] = {};
        const int n = s->net.draft(slot, anchor_tok, anchor_pos, ids, conf, STRATA_DR_MAX_TREE);   /* the draft runs before the cap test, as before */
        const int room = std::min(b->max_depth, s->net.cap(1));
        if (std::min(std::min(n, room), out->cap - 1) <= 0) {
            ++s->n_fallback;
            return 0;
        }
        return s->chain(out, anchor_tok, ids, conf, n, room);
    }
    static int cb_propose_batch(strata_drafter* d, const strata_dr_req* reqs, int n, const strata_dr_budget* per_tree, strata_dr_tree* out, int* ok) {
        Object* s = of(d);
        if (ok == nullptr) return 0;   /* nowhere to say which trees are good: no draft (review INT13-NEON INT13-N2) */
        for (int i = 0; i < n; ++i) ok[i] = 0;
        if (s == nullptr || n < 1 || reqs == nullptr || per_tree == nullptr || out == nullptr || !s->net.bound() || !s->keep || !s->net.live()) return 0;
        const int room = std::min(per_tree->max_depth, s->net.cap(n));   /* the share of one window in one pass */
        if (room <= 0) return 0;
        std::vector<int> idx, seqs, ys;
        for (int i = 0; i < n; ++i) {
            if (!s->net.ready(reqs[i].slot, reqs[i].anchor_pos)) continue;
            idx.push_back(i);
            seqs.push_back(reqs[i].slot);
            ys.push_back(reqs[i].anchor_tok);
        }
        int cnt = 0;
        const int k = static_cast<int>(idx.size());
        if (k > 1 && s->net.can_draft_multi(seqs.data(), k)) {
            std::vector<std::vector<int>> dd;
            std::vector<std::vector<float>> cc;
            if (!s->net.draft_multi(seqs.data(), ys.data(), k, dd, cc)) return 0;
            for (int j = 0; j < k; ++j) {
                const int i = idx[static_cast<size_t>(j)];
                const std::vector<int>& dj = dd[static_cast<size_t>(j)];
                const std::vector<float>& cj = cc[static_cast<size_t>(j)];
                const int m = static_cast<int>(std::min(dj.size(), cj.size()));
                if (s->chain(&out[i], reqs[i].anchor_tok, dj.data(), cj.data(), m, room) > 0) { ok[i] = 1; ++cnt; }
            }
        } else {
            for (int j = 0; j < k; ++j) {
                const int i = idx[static_cast<size_t>(j)];
                int32_t ids[STRATA_DR_MAX_TREE] = {};
                float conf[STRATA_DR_MAX_TREE] = {};
                const int m = s->net.draft(reqs[i].slot, reqs[i].anchor_tok, reqs[i].anchor_pos, ids, conf, STRATA_DR_MAX_TREE);
                if (s->chain(&out[i], reqs[i].anchor_tok, ids, conf, m, room) > 0) { ok[i] = 1; ++cnt; }
            }
        }
        return cnt;   /* never -1: a loop of propose() would not know the share of one window */
    }
    static void cb_observe(strata_drafter* d, int slot, const strata_dr_taps* taps, int64_t p0, int n) {
        Object* s = of(d);
        if (s == nullptr || !s->net.bound()) return;
        ++s->n_observe;
        s->net.observe(slot, taps, p0, n);
    }
    static void cb_result(strata_drafter* d, int /*slot*/, const strata_dr_tree* t, const int* /*path*/, int n_emit) {
        Object* s = of(d);
        if (s == nullptr || !s->net.bound()) return;
        ++s->n_steps;
        s->n_nodes += (t != nullptr) ? t->n : 1;
        s->n_emit += n_emit;
        if (s->engine != nullptr && (s->n_steps & 255) == 0) strata_dr_rec_run(s->log, s->engine, "dspark", s->n_steps, s->n_nodes, s->n_emit, s->n_fallback, 0);
    }
    static void cb_reset(strata_drafter* d, int slot) {
        Object* s = of(d);
        if (s != nullptr && s->net.bound()) s->net.reset(slot);
    }
    static int cb_save(strata_drafter*, int, int64_t, void*) { return -1; }      /* the drafter state is in the conversation or in the park image of the engine */
    static int cb_restore(strata_drafter*, int, int64_t, const void*) { return -1; }
    static void cb_close(strata_drafter* d) {
        Object* s = of(d);
        if (s == nullptr) return;
        if (s->open_ok && s->engine != nullptr) strata_dr_rec_run(s->log, s->engine, "dspark", s->n_steps, s->n_nodes, s->n_emit, s->n_fallback, 0);
        s->open_ok = false;
        s->net.unbind();
    }
};

}  // namespace one_dspark
#endif /* STRATA_ONE_DSPARK_HPP */
