// ink_df2_tree.h - ink/df2 (lane DF2-ENG, 27 Nov 2026): the DFlash2 tree planner. Host code only. A port of batch46/df2_tree.py
// build_tree (lane DTR; self-test 8 checks, 0 bad), same order of operations in double, same tie rules.
// Input of one draft (the lattice form of llama.cpp src/models/dflash2.cpp build_dflash2_selector):
//   cand[p][j]      p = 0..P-1 (the drafted position p + 1), j < K: the candidate token ids (the top K of the head);
//   score[p][i][j]  the selector score of candidate j at p after candidate i at p - 1 (p = 0: only i = 0, the anchor), after the
//                   correction and the softcap.
// The planner: q(j | i, p) = softmax over j of score[p][i][:]; a node's joint = its parent's joint x q; best-first, so the M - 1
// nodes with the largest joint (a child never beats its parent: the set is prefix-closed and parents come first); M from the
// cost rule rate(M) = (1 + sum of the joints of the M - 1 nodes) / (t_fixed + v_fixed + v_node x M), M in 2..m_cap.
// chain = true: the upstream greedy walk (the argmax of each row from the previous pick), M = 1 + P.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <cstdio>    // ink/df2cal
#include <cstdlib>   // ink/df2cal
#include <vector>

namespace ink_df2 {

constexpr int kTreeK = 16, kTreeP = 7, kTreeMax = 32;
constexpr double kTreeVFixed = 15.31, kTreeVNode = 2.368;   // our tree verify line in ms (holds to M 8; a cost step above 8 rows)

struct Df2Tree {
    int M = 0;
    int parent[kTreeMax];
    int depth[kTreeMax];
    int32_t tok[kTreeMax];
    int ci[kTreeMax];         // the candidate index of the node at its position
    double joint[kTreeMax];
    double rate = 0.0;        // the rate of the chosen M (0 for a chain or a forced M)
};

inline void df2_softmax16(const float* row, double* q) {
    double m = row[0];
    for (int j = 1; j < kTreeK; ++j) m = std::max(m, (double)row[j]);
    double s = 0.0;
    for (int j = 0; j < kTreeK; ++j) { q[j] = std::exp((double)row[j] - m); s += q[j]; }
    for (int j = 0; j < kTreeK; ++j) q[j] /= s;
}

// ink/df2cal (unit dtr2, 28 Nov 2026): INK_DF2_TEMP = the temperature x 1000 of the tree q at each lattice position p (one value, or 7 values
// "t0,...,t6"; each 250..4000). Unset or empty: off (the parent softmax). A bad value: off, and the record says why. Read once.
static_assert(kTreeP == 7, "ink/df2cal: the record and the parse expect kTreeP == 7");
struct Df2Cal { bool on = false; double t[kTreeP] = {1, 1, 1, 1, 1, 1, 1}; int tx[kTreeP] = {1000, 1000, 1000, 1000, 1000, 1000, 1000}; const char* why = ""; };
inline const Df2Cal& df2_cal() {
    static const Df2Cal c = [] {
        Df2Cal r;
        const char* e = std::getenv("INK_DF2_TEMP");
        if (e == nullptr || *e == '\0') { r.why = "unset"; }
        else {
            int v[kTreeP], n = 0; const char* s = e; bool ok = true;
            while (*s != '\0' && ok) {
                if (*s < '0' || *s > '9') { ok = false; break; }   // no sign, no space
                char* end = nullptr; const long x = std::strtol(s, &end, 10);
                if (end == s || x < 250 || x > 4000 || n >= kTreeP) { ok = false; break; }
                v[n++] = (int)x; s = end;
                if (*s == ',') { ++s; if (*s == '\0') ok = false; } else if (*s != '\0') ok = false;
            }
            if (!ok || (n != 1 && n != kTreeP)) { r.why = "bad INK_DF2_TEMP (1 or 7 integers in 250..4000, comma separated)"; }
            else {
                for (int p = 0; p < kTreeP; ++p) { r.tx[p] = v[n == 1 ? 0 : p]; r.t[p] = (double)r.tx[p] / 1000.0; }
                r.on = true;
            }
        }
        if (e != nullptr && *e != '\0')   // switch unset: no record (identity off = the parent records)
            std::fprintf(stderr, "[ink-df2cal] {\"tp\":\"SW\",\"on\":%d,\"temp_x1000\":[%d,%d,%d,%d,%d,%d,%d],\"why\":\"%s\"}\n", r.on ? 1 : 0,
                         r.tx[0], r.tx[1], r.tx[2], r.tx[3], r.tx[4], r.tx[5], r.tx[6], r.why);
        return r;
    }();
    return c;
}

// the softmax of a row at temperature T (T = 1: the same values as df2_softmax16 up to the division by 1.0)
inline void df2_softmax16_t(const float* row, double* q, double T) {
    double m = row[0];
    for (int j = 1; j < kTreeK; ++j) m = std::max(m, (double)row[j]);
    double s = 0.0;
    for (int j = 0; j < kTreeK; ++j) { q[j] = std::exp(((double)row[j] - m) / T); s += q[j]; }
    for (int j = 0; j < kTreeK; ++j) q[j] /= s;
}

// v_fixed_ms + v_node_ms x M: the verify line of the cost rule (default: 15.31 + 2.368 M; the engine passes its switches).
// cand: [P][K]; score: [P][K][K]; P <= 7. m_cap: the most nodes (root included), 2..kTreeMax. m_force > 0: exactly that many nodes
// (when the lattice has them). t_fixed_ms: the draft + commit ms of a step.
inline void df2_build_tree(const int32_t* cand, const float* score, int P, int32_t anchor_tok, double t_fixed_ms, int m_cap, bool chain, int m_force,
                           Df2Tree& t, double v_fixed_ms = kTreeVFixed, double v_node_ms = kTreeVNode) {
    t = Df2Tree{};
    P = std::max(0, std::min(P, kTreeP));
    t.M = 1; t.parent[0] = -1; t.depth[0] = 0; t.tok[0] = anchor_tok; t.ci[0] = 0; t.joint[0] = 1.0;
    double q[kTreeK];
    if (chain) {
        int i = 0;
        for (int p = 0; p < P && t.M < kTreeMax; ++p) {
            const float* row = score + ((size_t)p * kTreeK + (size_t)(p > 0 ? i : 0)) * kTreeK;
            df2_softmax16(row, q);
            int j = 0;
            for (int k = 1; k < kTreeK; ++k) if (row[k] > row[j]) j = k;   // the first max
            const int n = t.M++;
            t.parent[n] = n - 1; t.depth[n] = p + 1; t.tok[n] = cand[p * kTreeK + j]; t.ci[n] = j; t.joint[n] = t.joint[n - 1] * q[j];
            i = j;
        }
        return;
    }
    struct Ent { double joint; int p, ni, j; };
    struct Worse {   // the python heap order: (-joint, p, ni, j) ascending
        bool operator()(const Ent& a, const Ent& b) const {
            if (a.joint != b.joint) return a.joint < b.joint;
            if (a.p != b.p) return a.p > b.p;
            if (a.ni != b.ni) return a.ni > b.ni;
            return a.j > b.j;
        }
    };
    std::priority_queue<Ent, std::vector<Ent>, Worse> heap;
    auto push_children = [&](int ni) {
        const int p = t.depth[ni];   // the children are at lattice position p (drafted position p + 1)
        if (p >= P) return;
        const float* row = score + ((size_t)p * kTreeK + (size_t)(p > 0 ? t.ci[ni] : 0)) * kTreeK;
        const Df2Cal& cal = df2_cal();   // ink/df2cal: the tree q at temperature T_p
        if (cal.on) df2_softmax16_t(row, q, cal.t[p]);   // ink/df2cal
        else df2_softmax16(row, q);   // ink/df2cal: off = the parent call
        for (int j = 0; j < kTreeK; ++j) heap.push(Ent{t.joint[ni] * q[j], p + 1, ni, j});
    };
    push_children(0);
    const int cap = std::max(1, std::min(kTreeMax, m_force > 0 ? m_force : m_cap));
    while (!heap.empty() && t.M < cap) {
        const Ent e = heap.top();
        heap.pop();
        const int n = t.M++;
        t.parent[n] = e.ni; t.depth[n] = e.p; t.tok[n] = cand[(e.p - 1) * kTreeK + e.j]; t.ci[n] = e.j; t.joint[n] = e.joint;
        push_children(n);
    }
    if (m_force > 0 || t.M < 2) return;
    double best = -1.0, acc = 1.0;
    int bm = 2;
    for (int M = 2; M <= t.M; ++M) {
        acc += t.joint[M - 1];
        const double rate = acc / (t_fixed_ms + v_fixed_ms + v_node_ms * (double)M);
        if (rate > best) { best = rate; bm = M; }
    }
    t.M = bm;
    t.rate = best;
}

// The engine walk (dspark_spec_step_greedy): from the root, the child whose token is the target's next token; emit = accepted + 1.
inline int df2_tree_emit(const Df2Tree& t, const int32_t* labels, int n_labels, int cap = 8) {
    int cur = 0, d = 0, e = 0;
    while (e < cap) {
        ++e;
        if (d >= n_labels || labels[d] < 0) break;
        int nxt = -1;
        for (int k = cur + 1; k < t.M; ++k) if (t.parent[k] == cur && t.tok[k] == labels[d]) { nxt = k; break; }
        if (nxt < 0) break;
        cur = nxt; ++d;
    }
    return e;
}

}  // namespace ink_df2
