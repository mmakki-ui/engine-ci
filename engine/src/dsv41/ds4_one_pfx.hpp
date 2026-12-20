// ds4_one_pfx.hpp - one/core2: the DeepSeek adapter of core/one_prefix.hpp (ONE ENGINE merge step 2, 28 Nov 2026).
// The core is the same file in the Inkling2 tree. This file gives the core the views of the SHARED STARTS store of this engine
// (ds4_main.cpp: struct Prefix with tokens, data, used; the store is a vector of it). The functions are templates, because
// Prefix and its store are local types of the serve function.
// The engine rules of this store: a kept start is short of the last token of the prompt (kTail 1); a kept start with a picture
// of the prompt inside it is not used (skip).
// Switch: STRATA_ONE_PFX=1. Off: ds4_main.cpp runs its parent lines.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>

#include "../one/core/one_prefix.hpp"

#include "../one/core/one_kv.hpp"

namespace ds4_one_pfx {

static_assert(std::is_same<int32_t, int>::value, "one/core2: the prompt tokens (int) and the state tokens (int32_t) are one type");

inline constexpr std::size_t kTail = 1;

// ---- one/kv (WP7 rev 3): the KV switches of the core (core/one_kv.hpp), the DeepSeek call. The DeepSeek KV is on the card always and has
// one format (no KV switch, no KV kernel: fmt_max 0), so a KV format above 0 is a fault (exit 2). A switch set: STATE kv via=one.
// kv_place(): the call for the place where the engine allocates its KV (ds4_model.cu:3530-3533, a file of another package: see HANDBACK.wp7.md).
inline const strata_kv_cfg& kv_cfg() {
    static const strata_kv_cfg c = [] {
        strata_kv_cfg k = {-1, -1, 16385};
        strata_kv_start("ds4", strata_one_env("STRATA_ONE_KV_FIRST"), strata_one_env("STRATA_ONE_KV_FMT"), nullptr, 16385, 0, 1, &k, stderr);   // one/kvoc (WP7c): DeepSeek has no KVOC (every KV buffer is a card dalloc): value 2 = exit 2
        return k;
    }();
    return c;
}
inline void kv_place(long long kv_dev, long long kv_host) { if (strata_kv_is_set(kv_cfg().first) || strata_kv_is_set(kv_cfg().fmt)) strata_kv_place(kv_dev, kv_host); }   // U10c: auto (-2) counts as set

// U10c (UB-T7): the one KV decision of this engine (core/one_kv.hpp one_kv_decide), the DeepSeek call: ds4_main.cpp, serve start.
// DeepSeek keeps one packed KV format (window FP8, compressed rows FP4: ds4_model.cu ckv_rb) and has no FP8 K/V switch: has_fp8 = 0, so
// STRATA_ONE_KV_FMT=auto gives FP16 with its reason and one line. Unset: the parent value, no output. layers/n_layers: the table of the
// model (Model::kv_sources through kv_table below; NULL = no table: the call gives the decision only).
// U10c2: the layer table. One row a KV source: the bytes of ONE position = the compressed KV row (and the index key row) / ratio, rounded up.
// cls 0: DeepSeek has one packed format, no layer shrinks with a K/V format (fmt_max 0). The window ring is fixed size: no row.
inline strata_kv_layer kv_layer(long long ckv_row_bytes, long long ik_row_bytes, int ratio) {
    strata_kv_layer l;
    l.bytes_fp16 = ratio > 0 ? (ckv_row_bytes + ik_row_bytes + ratio - 1) / ratio : 0;
    l.cls = 0;
    return l;
}
// Rows = a vector of the KvSource of ds4_model.hpp (a template: this header does not include the model).
template <class Rows>
inline std::vector<strata_kv_layer> kv_table(const Rows& rows) {
    std::vector<strata_kv_layer> t;
    t.reserve(rows.size());
    for (const auto& r : rows) t.push_back(kv_layer(r.ckv_row_bytes, r.ik_row_bytes, r.ratio));
    return t;
}
inline one_kv_out kv_decide(const strata_kv_layer* layers, int n_layers, long long room_bytes) {
    one_kv_in in;
    one_kv_out out;
    (void) kv_cfg();   // the one start call first: a KV format above fmt_max 0 or a bad value is exit 2 here, as before
    std::memset(&in, 0, sizeof in);
    in.engine = "ds4"; in.backend = "cuda";
    in.core_fmt = strata_kv_fmt(strata_one_env("STRATA_ONE_KV_FMT"), stderr);
    in.parent_fmt = 0;
    in.auto_in.has_fp8 = 0; in.auto_in.no_fp8_why = "this engine has one packed KV format and no FP8 K/V switch";
    in.layers = layers; in.n_layers = n_layers; in.room_bytes = room_bytes; in.type_now = 0; in.quiet = 0;
    one_kv_decide(&in, &out, stderr);
    return out;
}

// Read one time, at the first request (after the profile hook of one/core1, so a profile row for the switch acts).
inline bool on() {
    static const bool v = [] {
        (void) kv_cfg();   // one/kv (WP7 rev 3): the one KV start call: reads the KV switches, STATE group kv. Unset: no line.
        const int r = strata_pfx_on(stderr);
        if (r == 1) strata_pfx_rec_on(stderr, "ds4", "STRATA_ONE_PFX");
        return r == 1;
    }();
    return v;
}

template <class Store>
inline std::vector<strata_pfx_ent> views(const Store& prefixes) {
    std::vector<strata_pfx_ent> v;
    v.reserve(prefixes.size());
    for (const auto& p : prefixes) {
        strata_pfx_ent e = {p.tokens.data(), p.tokens.size(), static_cast<unsigned long long>(p.data.size()),
                            static_cast<unsigned long long>(p.used), 0};
        v.push_back(e);
    }
    return v;
}

// The index of the longest kept start that the prompt begins with, above floor tokens (-1: none).
template <class Store, class Pics>
inline int find(const Store& prefixes, const std::vector<int>& prompt, const Pics& want, std::size_t floor) {
    std::vector<strata_pfx_ent> v = views(prefixes);
    for (strata_pfx_ent& e : v)
        for (const auto& q : want)
            if (static_cast<std::size_t>(q.start) < e.n) e.skip = 1;
    const int i = strata_pfx_find(v.data(), v.size(), prompt.data(), prompt.size(), floor, kTail);
    strata_pfx_rec(stderr, "ds4", "FIND", v.size(), prompt.size(), floor, kTail, i, i >= 0 ? v[static_cast<std::size_t>(i)].n : 0);
    return i;
}

// The index of the kept start to drop (-1: none).
template <class Store>
inline int victim(const Store& prefixes, int keep_max, unsigned long long budget) {
    const std::vector<strata_pfx_ent> v = views(prefixes);
    const int i = strata_pfx_victim(v.data(), v.size(), keep_max > 0 ? static_cast<std::size_t>(keep_max) : 0, budget);
    if (i >= 0) strata_pfx_rec(stderr, "ds4", "VICTIM", v.size(), 0, 0, 0, i, v[static_cast<std::size_t>(i)].n);
    return i;
}

// The count of the leading tokens that the prompt shares with the state of the model.
inline std::size_t common(const std::vector<int32_t>& state, const std::vector<int>& prompt) {
    const std::size_t c = strata_pfx_common(state.data(), state.size(), prompt.data(), prompt.size());
    strata_pfx_rec(stderr, "ds4", "COMMON", 1, prompt.size(), 0, 0, -1, c);
    return c;
}

// ---- one/para-radix (PORT-PARA RADIX): the branch of the prompt with the kept starts becomes the shared restore point of the read,
// so the store keeps a node where two prompts part (a radix tree). parent >= 0 (the request asked for its own point) or switch off:
// the parent value, unchanged. Read one time.
inline bool radix_on() {
    static const bool v = [] {
        const int r = strata_pfx_radix_on(stderr);
        if (r == 1) strata_pfx_rec_on(stderr, "ds4", "STRATA_ONE_PFX_RADIX");
        return r == 1;
    }();
    return v;
}

template <class Store>
inline long long radix_shared(long long parent, const Store& prefixes, const std::vector<int>& prompt, std::size_t from, std::size_t min_len) {
    if (!on() || !radix_on()) return parent;
    static const std::size_t grain = strata_pfx_radix_grain(stderr);
    static std::vector<std::vector<int32_t>> seen;   // the radix index: the tokens (no state) of the last kSeen prompts
    constexpr std::size_t kSeen = 8;
    std::vector<strata_pfx_ent> v = views(prefixes);
    const std::size_t n_kept = v.size();
    for (const auto& s : seen) { strata_pfx_ent e = {s.data(), s.size(), 0ULL, 0ULL, 0}; v.push_back(e); }
    int bi = -1;
    const std::size_t b = strata_pfx_branch(v.data(), v.size(), prompt.data(), prompt.size(), &bi);
    strata_pfx_rec(stderr, "ds4", "BRANCH", v.size(), prompt.size(), min_len, 2, bi, b);
    long long at = strata_pfx_radix_at(parent, v.data(), v.size(), prompt.data(), prompt.size(), from, min_len, 2, grain);
    for (std::size_t i = 0; at >= 0 && i < n_kept; ++i)   // a kept start at the point already: no second keep
        if (v[i].n == static_cast<std::size_t>(at)) at = parent;
    if (seen.size() >= kSeen) seen.erase(seen.begin());
    seen.emplace_back(prompt.begin(), prompt.end());
    strata_pfx_rec(stderr, "ds4", "RADIX", v.size(), prompt.size(), min_len, 2, at >= 0 ? 0 : -1, at >= 0 ? static_cast<std::size_t>(at) : 0);
    return at;
}

}  // namespace ds4_one_pfx
