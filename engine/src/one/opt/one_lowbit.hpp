// core/one_lowbit.hpp - GAP-LOWBIT (consolidation gap lever LOWBIT, FABLE-LEVER-GAPS L14, backlog row 14, 29 Nov 2026). ASD-STE100.
// One core implementation (host code, C++17) of the HOBBIT rule, section 3.2 "Token-level Dynamic Expert Loading" (arXiv 2411.01433):
//   on a miss (the expert is not on the card), a LESS CRITICAL expert is served from a LOW-PRECISION copy; a critical one from the
//   full copy. Our measure of "critical": the share of the expert in the routing weights of its token (w / sum of the token's k weights).
//   [U]: the HOBBIT gate rule was not read from its source here; the share rule is ours.
// Fold (the desk code of the same class, FABLE-LEVER-GAPS L14):
//   - LBX / LBXTC (batch98/desk/b98-chain/engine/src/inkling2/cuda/ink_lbx.cuh, ink_lbxtc.cuh; patch_ink_LBXTC.v2.py): the CARD decode
//     of the GGUF low-bit expert types (IQ1_S .. IQ3_S, Q2_0). They are the low-bit COMPUTE of Inkling2. patch_one_LBXPORT.py ports them
//     into p1 (the same file bytes); their switch lbx() is INK_LBX=1 or THIS switch in SERVE mode (ink_trace.h). This file is the one
//     POLICY (which miss goes to a low-bit copy) and the copy list (STRATA_ONE_LOWBIT_COPY, the reg_set caller).
//   - MOE-4 SF4Q8X (p1 ink_trace.h:732, INK_SF4Q8X): a lower-precision ACTIVATION class (int8 x, h), class B; rejected by a quality gate
//     (GG 3). Same class C/B axis, other object (activations, not weights). Not a copy of an expert: no call here.
//   - DeepSeek: the low-bit CPU kernels (ds4_iq_cpu.cpp, cpu_experts_iq) and card kernels (ds4_iq.cu) compute IQ types.
// Switch STRATA_ONE_LOWBIT:
//   unset, "" or "0"   off: no call has an effect (the parent, byte for byte: the call sites only read counters through this file).
//   count:<p>          COUNT mode (class A): counts the misses with share < p / 1000 that a low-bit copy WOULD serve. Nothing else changes.
//   <p>                SERVE mode (class C): a miss with share < p / 1000 and a registered low-bit copy is served from the copy.
//                      With no copy registered (reg_set never called) it is the parent and the STATE line says "copies":0.
//                      Inkling2: SERVE also turns on the LBX decode (the low-bit GGUF layers run native, not repacked to SF4).
//   STRATA_ONE_LOWBIT_COPY=<file>: the rows "<layer> <expert>" / "<layer> *" of the experts with a low-bit copy (load_copies_from).
//   p = 1..1000. STRATA_ONE_LOWBIT_MAX=1..8 (default 2): at most this many low-bit picks a token. A bad value = one FAULT line, off.
#ifndef STRATA_ONE_LOWBIT_HPP
#define STRATA_ONE_LOWBIT_HPP

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <vector>
#include "../core/one_core.hpp"   /* strata_one_env: the environment, then the profile overlay */
#include "../core/one_place.hpp"

namespace strata { namespace one { namespace lowbit {

enum Mode { kOff = 0, kCount = 1, kServe = 2 };
struct Cfg { int mode = kOff; int permille = 0; int max_tok = 2; };

/* digits only, lo..hi; 0 = ok */
inline int parse_int(const char* s, long lo, long hi, long* out) {
    long v = 0; int d = 0;
    if (s == nullptr || *s == '\0') return -1;
    for (; *s != '\0'; ++s) {
        if (*s < '0' || *s > '9') return -1;
        v = v * 10 + (*s - '0');
        if (v > 1000000L) return -1;
        ++d;
    }
    if (d == 0 || v < lo || v > hi) return -1;
    *out = v;
    return 0;
}

inline int max_cap_row() {
    double v = 0.0;
    if (one_row_num("pair.lowbit.max_cap", &v) && v >= 1.0) return (int) v;
    if (one_row_num("m.num_experts_per_tok", &v) && v >= 1.0) return (int) v;
    return 0;
}
inline int max_tok_default() {
    double v = 0.0;
    if (one_row_num("pair.lowbit.max_tok", &v) && v >= 1.0) return (int) v;
    return 2;
}

/* 0 = ok (c set), -1 = a bad value (c = off) */
inline int parse(const char* sw, const char* mx, Cfg* c) {
    *c = Cfg();
    if (sw == nullptr || *sw == '\0' || strcmp(sw, "0") == 0) return 0;
    const int cap = max_cap_row();
    const int def_tok = max_tok_default();
    long p = 0, m = (cap > 0 && def_tok > cap) ? cap : def_tok;
    int mode = kServe;
    const char* num = sw;
    if (strncmp(sw, "count:", 6) == 0) { mode = kCount; num = sw + 6; }
    if (parse_int(num, 1, 1000, &p) != 0) return -1;
    if (mx != nullptr && *mx != '\0') {
        if (cap <= 0 || parse_int(mx, 1, cap, &m) != 0) return -1;
    } else if (m < 1) {
        return -1;
    }
    c->mode = mode; c->permille = (int) p; c->max_tok = (int) m;
    return 0;
}

inline Cfg& cfg() {
    static Cfg c;
    static std::once_flag f;
    std::call_once(f, [] {
        const char* sw = strata_one_env("STRATA_ONE_LOWBIT");
        const char* mx = strata_one_env("STRATA_ONE_LOWBIT_MAX");
        if (parse(sw, mx, &c) != 0) {
            fprintf(stderr, "[one-lowbit] FAULT: STRATA_ONE_LOWBIT=\"%s\" STRATA_ONE_LOWBIT_MAX=\"%s\" is not count:<1..1000> or <1..1000> "
                            "with max 1..%d: the parent path is used\n", sw ? sw : "", mx ? mx : "", max_cap_row());
            c = Cfg();
        }
    });
    return c;
}
inline bool on() { return cfg().mode != kOff; }

/* ---------------------------------------------------------------- the copy registry (an engine loader fills it; none does yet) */
struct Reg {
    std::mutex mu;
    std::vector<std::vector<uint8_t>> has;   /* [layer][expert] */
    long long n = 0;
};
inline Reg& reg() { static Reg r; return r; }
inline void reg_set(int il, int e) {
    Reg& r = reg();
    std::lock_guard<std::mutex> g(r.mu);
    if (il < 0 || e < 0) return;
    if ((size_t) il >= r.has.size()) r.has.resize((size_t) il + 1);
    if ((size_t) e >= r.has[(size_t) il].size()) r.has[(size_t) il].resize((size_t) e + 1, 0);
    if (!r.has[(size_t) il][(size_t) e]) { r.has[(size_t) il][(size_t) e] = 1; ++r.n; }
}
inline bool reg_has(int il, int e) {
    Reg& r = reg();
    if (r.n == 0) return false;
    std::lock_guard<std::mutex> g(r.mu);
    return (size_t) il < r.has.size() && (size_t) e < r.has[(size_t) il].size() && r.has[(size_t) il][(size_t) e] != 0;
}

/* The registry loader (the reg_set caller): STRATA_ONE_LOWBIT_COPY=<file>, one row a copy "<layer> <expert>" or "<layer> *" (every
 * expert of the layer, up to 1024); "#" starts a comment. The file names the experts that HAVE a low-bit copy in the engine's copy store.
 * Returns the count of rows read, -1 for a bad row or file (one FAULT line; the registry keeps the rows before it). Called once. */
inline long long load_copies_from(const char* path) {
    if (path == nullptr || *path == '\0') return 0;
    FILE* f = fopen(path, "r");
    if (f == nullptr) { fprintf(stderr, "[one-lowbit] FAULT: STRATA_ONE_LOWBIT_COPY=\"%s\" cannot be read: no copy\n", path); return -1; }
    double ml = 0.0, me = 0.0;
    const int max_l = (one_row_num("pair.lowbit.max_layers", &ml) && ml >= 1.0) ? (int) ml :
                      ((one_row_num("m.num_hidden_layers", &ml) && ml >= 1.0) ? (int) ml : 0);
    const int max_e = (one_row_num("pair.lowbit.max_experts", &me) && me >= 1.0) ? (int) me :
                      ((one_row_num("m.n_routed_experts", &me) && me >= 1.0) ? (int) me : 0);
    char ln[256];
    long long rows = 0;
    int lno = 0;
    while (fgets(ln, sizeof ln, f) != nullptr) {
        ++lno;
        char* p = ln;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '#' || *p == '\n' || *p == '\0') continue;
        int il = -1, e = -1;
        char star = 0;
        if (sscanf(p, "%d %d", &il, &e) == 2 && max_l > 0 && max_e > 0 && il >= 0 && il < max_l && e >= 0 && e < max_e) { reg_set(il, e); ++rows; continue; }
        if (sscanf(p, "%d %c", &il, &star) == 2 && star == '*' && max_l > 0 && max_e > 0 && il >= 0 && il < max_l) { for (int x = 0; x < max_e; ++x) reg_set(il, x); ++rows; continue; }
        fprintf(stderr, "[one-lowbit] FAULT: %s:%d is not \"<layer> <expert>\" or \"<layer> *\"\n", path, lno);
        fclose(f);
        return -1;
    }
    fclose(f);
    return rows;
}
inline void ensure_copies() {
    static std::once_flag f;
    std::call_once(f, [] { (void) load_copies_from(strata_one_env("STRATA_ONE_LOWBIT_COPY")); });
}

/* ---------------------------------------------------------------- the rule (pure: the tests call it with their own cfg) */
/* slots: the missed picks of a step (slot_w = routing weight, slot_tok = token, slot_e = expert); tok_wsum[t] = sum of the k weights of
 * token t. use_low[sl] = 1: serve from the low-bit copy. has_copy(e) decides if a copy exists. Returns the count of low-bit slots.
 * Per token: the slots with share < p / 1000, lowest share first, at most max_tok. */
template <class HasCopy>
inline int pick(const Cfg& c, const float* slot_w, const int* slot_tok, const int* slot_e, int nslots, const float* tok_wsum, int T,
                HasCopy has_copy, uint8_t* use_low) {
    for (int sl = 0; sl < nslots; ++sl) use_low[sl] = 0;
    if (c.mode == kOff || nslots <= 0) return 0;
    const double thr = (double) c.permille / 1000.0;
    int total = 0;
    std::vector<int> cand;
    for (int t = 0; t < T; ++t) {
        cand.clear();
        const double ws = tok_wsum[t] > 0.0f ? (double) tok_wsum[t] : 1.0;
        for (int sl = 0; sl < nslots; ++sl)
            if (slot_tok[sl] == t && (double) slot_w[sl] / ws < thr && has_copy(slot_e[sl])) cand.push_back(sl);
        std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return slot_w[a] < slot_w[b]; });
        for (size_t i = 0; i < cand.size() && (int) i < c.max_tok; ++i) { use_low[cand[i]] = 1; ++total; }
    }
    return total;
}

/* ---------------------------------------------------------------- the process counters and the call site form */
struct Count { std::atomic<long long> steps{0}, misses{0}, low{0}, served{0}; std::atomic<int> said{0}; };
inline Count& count() { static Count c; return c; }

inline void summary() {
    Count& n = count();
    fprintf(stderr, "[one-lowbit] {\"tp\":\"RUN\",\"mode\":\"%s\",\"permille\":%d,\"max\":%d,\"layer_calls\":%lld,\"misses\":%lld,\"low\":%lld,\"served\":%lld}\n",
            cfg().mode == kCount ? "count" : "serve", cfg().permille, cfg().max_tok, n.steps.load(), n.misses.load(), n.low.load(), n.served.load());
}

/* The DeepSeek serve_lane form: one call a layer request after the CPU entries are built. w: the k routing weights of each token
 * (row stride wstride). Off: returns 0 at once (no read, no write). COUNT: counts, returns 0 (the parent runs). SERVE: fills use_low
 * from the registry and returns the count; the CALLER serves them (no DeepSeek caller can yet: see HANDBACK.LOWBIT.md). */
inline int note(int il, int T, int k, const float* w, int wstride, const float* slot_w, const int* slot_tok, const int* slot_e, int nslots,
                uint8_t* use_low) {
    const Cfg& c = cfg();
    if (c.mode == kOff) return 0;
    Count& n = count();
    if (c.mode == kServe) ensure_copies();   /* the reg_set caller: the copy list of the engine's copy store */
    if (n.said.exchange(1) == 0) {
        fprintf(stderr, "[one-lowbit] {\"tp\":\"STATE\",\"mode\":\"%s\",\"permille\":%d,\"max\":%d,\"copies\":%lld}\n",
                c.mode == kCount ? "count" : "serve", c.permille, c.max_tok, reg().n);
        atexit(summary);
    }
    std::vector<float> ws((size_t) std::max(T, 1), 0.0f);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < k; ++i) ws[(size_t) t] += w[(size_t) t * (size_t) wstride + (size_t) i];
    std::vector<uint8_t> tmp((size_t) std::max(nslots, 1), 0);
    uint8_t* out = use_low != nullptr ? use_low : tmp.data();
    int got;
    if (c.mode == kCount) got = pick(c, slot_w, slot_tok, slot_e, nslots, ws.data(), T, [](int) { return true; }, out);
    else got = pick(c, slot_w, slot_tok, slot_e, nslots, ws.data(), T, [il](int e) { return reg_has(il, e); }, out);
    n.steps.fetch_add(1);
    n.misses.fetch_add(nslots);
    n.low.fetch_add(got);
    if (c.mode == kCount) { for (int sl = 0; sl < nslots; ++sl) out[sl] = 0; return 0; }
    n.served.fetch_add(got);
    return got;
}

}}}  // namespace strata::one::lowbit

#endif
