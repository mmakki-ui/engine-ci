// ink_one_pfx.h - Inkling2 KV switch init wrapper (core/one_kv.hpp). ASD-STE100.
// KEEP-ONE stage 4 (Ruling AL.1 C2, AL.4): family shared-start helpers (choose/holds/on) retired; core Keep::bind_park_share + ParkStore own shared starts.
#pragma once

#include <cstdio>

#include "../one/core/one_kv.hpp"

namespace ink_one_pfx {

// ---- one/kv (WP7): the KV switches of the core (core/one_kv.hpp). -1: unset (the engine runs its parent switches INK_KVT, INK_KVOC,
// INK_KVC1). A bad value, or a format that this engine has no kernel for (above 3): exit 2.
inline const strata_kv_cfg& kv_cfg() {
    static const strata_kv_cfg c = [] {
        strata_kv_cfg k = {-1, -1, 16385};
        strata_kv_start("ink", strata_one_env("STRATA_ONE_KV_FIRST"), strata_one_env("STRATA_ONE_KV_FMT"), nullptr, 16385, 3, 2, &k, stderr);   // one/kvoc (WP7c): Inkling2 has the KV first value 2 (KVOC)
        return k;
    }();
    return c;
}
inline int kv_first() { return kv_cfg().first; }
inline int kv_fmt() { return kv_cfg().fmt; }
inline long long kv_min_ctx(const strata_one_facts* f, long long dflt) { return strata_kv_min_ctx(f, dflt, stderr); }
inline void kv_state(int fmt, int first, long long min_ctx, long long kv_dev, long long kv_host) { strata_kv_state(fmt, first, min_ctx, kv_dev, kv_host); }
inline void kv_place(long long kv_dev, long long kv_host) { if (strata_kv_is_set(kv_cfg().first) || strata_kv_is_set(kv_cfg().fmt)) strata_kv_place(kv_dev, kv_host); }   // U10c: auto (-2) counts as set

}  // namespace ink_one_pfx
