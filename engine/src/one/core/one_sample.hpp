// core/one_sample.hpp - the one token sampler of the core (E2 unit SAMPLE, part SERVE of ONE-PAGE-CORE-DESIGN.md section 2). ASD-STE100.
// Lifted from the old serve header (ink_serve.h lines 63-236): same math, same order of random draws, same result for the same logits,
// options and seed (test: engine/tests/one/e2/SAMPLE.sh). Host code only. No model name, no PC value, no engine type.
// What changed in the lift: the two copies of the penalty step and the two copies of the top-K, min-p and top-p step are now one
// function each (apply_penalties, cut_top_k). The caller owns the random engine, so each request or slot keeps its own state.
// Callers: the core serve loop (E2 unit S2) and the drafter verify path (E2 unit S3); an old loop switches to it in step E3 (I-PARTS).
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "one_facts.hpp"   // strata_one_facts, strata_one_get_any, strata_one_fact_dbl (serve_rows_from_facts)

namespace strata::one::sample {

// ---- the rows of the sampler and of the loop test (E4 unit Q-DATA, U-ADAPT-CORE-2; Mo O-08: a lever value is a data row, not a constant) -------------
// ONE table for the program. The caller sets it ONE time, before the first request: the main of the one engine from the 9 rows pair.serve.* of the pair file
// (one_main.cpp, block 6b), the Inkling2 path through serve_rows_from_pair (ink_one_port.h), a host test with the values of its own case (serve_rows_set).
// E34-FIX F1: the core reads NO file. A read of the table before it was set is one "[one-fault] ONE_ROWS" line that names the first row, and exit 2.
// The table holds no number: the values are in the pair files (engine/data/one/pair-*.txt).
enum ServeRow {
    kRowTopKCap, kRowFiniteStride, kRowLoopMinLen, kRowLoopMaxPeriod, kRowLoopShortPeriod, kRowLoopShortReps, kRowLoopLongReps,
    kRowTopKDefault, kRowLastNDefault, kServeRowN
};
inline const char* serve_row_key(int i) {
    static const char* const k[kServeRowN] = {"pair.serve.top_k_cap",         "pair.serve.finite_stride",     "pair.serve.loop_min_len",
                                              "pair.serve.loop_max_period",   "pair.serve.loop_short_period", "pair.serve.loop_short_reps",
                                              "pair.serve.loop_long_reps",    "pair.serve.top_k_default",     "pair.serve.last_n_default"};
    return k[i];
}
// The optional row pair.serve.sample_order (SAMPLEORD fix, review MERGE-REVIEW-18DEC rank 11): the order of the cut of cut_top_k.
//   1 (the default when the row is absent) = the core order: top-K, top-p on raw logits, min-p on raw logits, then temperature.
//   2 = the order of the old Inkling2 binary (7ac71f77 ink_serve.h:122-150): top-K, temperature, min-p, top-p; top_k <= 0 gives K = 1.
// The rows of the 9 above stay required. This row is NOT in the 9: a pair file without it keeps the core order.
constexpr int kSampleOrderCore = 1, kSampleOrderTempFirst = 2;
inline const char* sample_order_key() { return "pair.serve.sample_order"; }
struct ServeRows {
    int v[kServeRowN] = {};
    int sample_order = kSampleOrderCore;
};
inline ServeRows& serve_rows_live() {
    static ServeRows r;
    return r;
}
inline std::atomic<bool>& serve_rows_ready() {
    static std::atomic<bool> b(false);
    return b;
}

struct SampleOpts {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = serve_rows_ready().load() ? serve_rows_live().v[kRowTopKDefault] : 0;
    float min_p = 0.0f;
    float rep = 1.0f;
    float freq = 0.0f;
    float pres = 0.0f;
    int last_n = serve_rows_ready().load() ? serve_rows_live().v[kRowLastNDefault] : 0;
    uint64_t seed = 0;
    int hold_budget = 0;       // hold=N:ID reasoning budget
    int32_t hold_token_id = -1;
    int pen_from = 0;
    int logprobs = -1;         // logprobs=K (0..20); -1 = off

    bool greedy() const noexcept { return temperature <= 0.0f; }
    bool penalties() const noexcept { return rep != 1.0f || freq != 0.0f || pres != 0.0f; }
    /* The request has a hold: N > 0 and ID >= 0 (the reference, engine/include/strata/core/serve_stop_bound.hpp, slot_hold_from). Else: no hold. The ONE test of the rule. */
    bool hold_armed() const noexcept { return hold_budget > 0 && hold_token_id >= 0; }
};
// Set the rows. Each value is a whole number from 1. It returns -1 when all are good, else the index of the first bad row (the table stays as it was).
inline int serve_rows_set(const int* v) {
    for (int i = 0; i < kServeRowN; ++i)
        if (v[i] < 1) return i;
    ServeRows& r = serve_rows_live();
    for (int i = 0; i < kServeRowN; ++i) r.v[i] = v[i];
    r.sample_order = kSampleOrderCore;   // the 9 rows reset the order too; serve_rows_from_facts sets the optional row after this call
    serve_rows_ready().store(true);
    return -1;
}
// Read the 9 rows from the facts (the keys of serve_row_key: the rows of the pair file) and set the table. 0 = set. -1 = the first row that is missing, or that is not a whole number
// in 1 .. 1073741824; why names the row. On -1 the table stays as it was. ONE reader for all callers: one_main.cpp and the Inkling2 path (serve_rows_from_pair in ink_one_port.h).
inline int serve_rows_from_facts(const strata_one_facts* f, std::string* why) {
    int v[kServeRowN];
    for (int i = 0; i < kServeRowN; ++i) {
        double d = 0.0;
        const char* t = f != nullptr ? strata_one_get_any(f, serve_row_key(i)) : nullptr;
        if (t == nullptr) {
            if (why != nullptr) *why = std::string("the row ") + serve_row_key(i) + " is missing from the data files (the " + std::to_string(kServeRowN) + " serve rows are required)";
            return -1;
        }
        if (!strata_one_fact_dbl(f, serve_row_key(i), &d) || d < 1.0 || d > 1073741824.0 || d != std::floor(d)) {
            if (why != nullptr) *why = std::string("the row ") + serve_row_key(i) + " is \"" + t + "\", not a whole number in 1 .. 1073741824";
            return -1;
        }
        v[i] = static_cast<int>(d);
    }
    int order = kSampleOrderCore;   // the optional row: absent = the core order
    if (f != nullptr && strata_one_get_any(f, sample_order_key()) == nullptr) {
        // An absent row is not silent: a pair file of a model with the temperature-first order must carry the row.
        std::fprintf(stderr, "[one-note] the row %s is absent from the data files: the core sample order 1 applies (a model with the temperature-first order needs the row = 2)\n", sample_order_key());
        std::fflush(stderr);
    }
    if (f != nullptr && strata_one_get_any(f, sample_order_key()) != nullptr) {
        double d = 0.0;
        if (!strata_one_fact_dbl(f, sample_order_key(), &d) || (d != 1.0 && d != 2.0)) {
            if (why != nullptr) *why = std::string("the row ") + sample_order_key() + " is \"" + strata_one_get_any(f, sample_order_key()) + "\", not 1 (core order) or 2 (temperature first)";
            return -1;
        }
        order = static_cast<int>(d);
    }
    const int bad = serve_rows_set(v);
    if (bad >= 0) {
        if (why != nullptr) *why = std::string("the row ") + serve_row_key(bad) + " is not valid";
        return -1;
    }
    serve_rows_live().sample_order = order;
    return 0;
}
inline const ServeRows& serve_rows() {
    if (!serve_rows_ready().load()) {
        std::fprintf(stderr, "[one-fault] ONE_ROWS: the row %s was never set: the main sets the %d rows pair.serve.* from the pair file (serve_rows_set) before the first request: stop (exit 2)\n",
                     serve_row_key(0), static_cast<int>(kServeRowN));
        std::fflush(stderr);
        std::exit(2);
    }
    return serve_rows_live();
}

// The repeat, frequency and presence penalties on the logits of the last last_n ids of hist (ids before pen_from are not counted).
inline void apply_penalties(float* lg, int V, const SampleOpts& s, const std::vector<int32_t>& hist) {
    if (!(s.penalties() && s.last_n > 0)) return;
    size_t start = static_cast<size_t>(std::max(0, s.pen_from));
    if (hist.size() <= start) return;
    size_t from = (hist.size() - start > static_cast<size_t>(s.last_n)) ? (hist.size() - static_cast<size_t>(s.last_n)) : start;
    std::unordered_map<int32_t, int> cnt;
    for (size_t i = from; i < hist.size(); ++i) ++cnt[hist[i]];
    for (const auto& kv : cnt) {
        if (kv.first < 0 || kv.first >= V) continue;
        float& x = lg[kv.first];
        if (s.rep != 1.0f) x = (x > 0.0f) ? (x / s.rep) : (x * s.rep);
        x -= static_cast<float>(kv.second) * s.freq + (s.pres != 0.0f ? s.pres : 0.0f);
    }
}

// Order 1 (pair.serve.sample_order 1, the core order): top-K (0 or below uses pair.serve.top_k_cap, capped at top_k_cap and V), top-p, min-p, then temperature (sampler.cu:384-552).
// Order 2 (pair.serve.sample_order 2, old Inkling2 binary): top-K with top_k <= 0 giving K = 1, then temperature, min-p, top-p.
// idx holds the ids in order of logit (first K valid); p holds their probabilities after temperature. It returns the count of kept entries.
inline int cut_top_k(const float* lg, int V, const SampleOpts& s, std::vector<int>& idx, std::vector<double>& p) {
    const ServeRows& rows = serve_rows();
    const int cap = std::min(V, rows.v[kRowTopKCap]);
    const bool temp_first = rows.sample_order == kSampleOrderTempFirst;
    // Order 2 (old Inkling2 binary): top_k <= 0 gives K = 1 (std::max(1, top_k)); order 1: top_k <= 0 gives the cap.
    const int K = temp_first ? std::min(std::max(1, s.top_k), cap) : ((s.top_k > 0 && s.top_k < cap) ? s.top_k : cap);
    idx.resize(static_cast<size_t>(V));
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                      [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    if (temp_first) {
        // 7ac71f77 ink_serve.h:122-150: temperature first, then min-p and top-p on the tempered probabilities (min-p before top-p).
        p.assign(static_cast<size_t>(K), 0.0);
        const double mx0 = lg[idx[0]];
        double sum0 = 0.0;
        for (int i = 0; i < K; ++i) {
            p[i] = std::exp((static_cast<double>(lg[idx[i]]) - mx0) / static_cast<double>(s.temperature));
            sum0 += p[i];
        }
        for (double& x : p) x /= sum0;
        int kp = K;
        if (s.min_p > 0.0f) {
            const double thr = static_cast<double>(s.min_p) * p[0];
            kp = 1;
            while (kp < K && p[kp] >= thr) ++kp;
        }
        if (s.top_p < 1.0f) {
            double c = 0.0;
            int k2 = 0;
            while (k2 < kp) {
                c += p[k2++];
                if (c >= static_cast<double>(s.top_p)) break;
            }
            kp = std::max(1, k2);
        }
        p.resize(static_cast<size_t>(kp));
        return kp;
    }
    int keep = K;
    const double mx = lg[idx[0]];
    if (s.top_p < 1.0f) {
        p.assign(static_cast<size_t>(K), 0.0);
        double sum = 0.0;
        for (int i = 0; i < K; ++i) {
            p[i] = std::exp(static_cast<double>(lg[idx[i]]) - mx);
            sum += p[i];
        }
        for (double& x : p) x /= sum;
        double c = 0.0;
        int k2 = 0;
        while (k2 < keep) {
            c += p[k2++];
            if (c >= static_cast<double>(s.top_p)) break;
        }
        keep = std::max(1, k2);
    }
    if (s.min_p > 0.0f) {
        const double thr = mx + std::log(static_cast<double>(s.min_p));
        int k2 = 1;
        while (k2 < keep && static_cast<double>(lg[idx[k2]]) >= thr) ++k2;
        keep = k2;
    }
    p.assign(static_cast<size_t>(keep), 0.0);
    double sum = 0.0;
    for (int i = 0; i < keep; ++i) {
        p[i] = std::exp((static_cast<double>(lg[idx[i]]) - mx) / static_cast<double>(s.temperature));
        sum += p[i];
    }
    for (double& x : p) x /= sum;
    return keep;
}

inline int32_t sample_logits(float* lg, int V, const SampleOpts& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
    apply_penalties(lg, V, s, hist);
    if (s.greedy()) {
        int32_t best = 0;
        float mx = lg[0];
        for (int i = 1; i < V; ++i) {
            if (lg[i] > mx) { mx = lg[i]; best = i; }
        }
        return best;
    }
    std::vector<int> idx;
    std::vector<double> p;
    const int keep = cut_top_k(lg, V, s, idx, p);
    double z = 0.0;
    for (int i = 0; i < keep; ++i) z += p[i];
    std::uniform_real_distribution<double> u(0.0, z);
    const double r = u(rng);
    double c = 0.0;
    for (int i = 0; i < keep; ++i) {
        c += p[i];
        if (r <= c) return idx[i];
    }
    return idx[keep - 1];
}

inline bool finite_logits(const float* lg, int V) noexcept {
    for (int i = 0, stride = serve_rows().v[kRowFiniteStride]; i < V; i += stride) if (!std::isfinite(lg[i])) return false;
    return true;
}

// Exact lossless speculative verification sampler (Leviathan et al., 2023):
// Given target logits lg[0..V-1] and a deterministic draft token draft_tok:
//   - If greedy: picks argmax and accepts iff argmax == draft_tok.
//   - If non-greedy (temperature > 0 / top_k / min_p / top_p / penalties):
//     computes the exact target distribution p(x), accepts draft_tok with probability p(draft_tok),
//     else samples from the exact residual p(x) / (1 - p(draft_tok)) over x != draft_tok.
// The marginal distribution of the emitted tokens is the same as the one of sample_logits().
inline int32_t verify_draft_logits(
    float* lg, int V, const SampleOpts& s, const std::vector<int32_t>& hist,
    std::mt19937_64& rng, int32_t draft_tok, bool& accepted) {
    accepted = false;
    if (s.greedy()) {
        const int32_t tok = sample_logits(lg, V, s, hist, rng);
        accepted = (tok == draft_tok);
        return tok;
    }
    apply_penalties(lg, V, s, hist);
    std::vector<int> idx;
    std::vector<double> p;
    const int keep = cut_top_k(lg, V, s, idx, p);
    double z = 0.0;
    int draft_pos = -1;
    for (int i = 0; i < keep; ++i) {
        z += p[i];
        if (idx[i] == draft_tok) draft_pos = i;
    }
    if (z <= 0.0) return idx[0];
    const double p_draft = (draft_pos >= 0) ? (p[draft_pos] / z) : 0.0;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    if (draft_pos >= 0 && (keep == 1 || u01(rng) < p_draft)) {
        accepted = true;
        return draft_tok;
    }
    // Rejected: sample from the residual p(x) over i != draft_pos
    const double z_rem = z - (draft_pos >= 0 ? p[draft_pos] : 0.0);
    if (z_rem <= 0.0) {
        accepted = (draft_pos >= 0);
        return (draft_pos >= 0) ? draft_tok : idx[0];
    }
    const double r = u01(rng) * z_rem;
    double c = 0.0;
    int last_valid = idx[0];
    for (int i = 0; i < keep; ++i) {
        if (i == draft_pos) continue;
        last_valid = idx[i];
        c += p[i];
        if (r <= c) return idx[i];
    }
    return last_valid;
}

}  // namespace strata::one::sample
