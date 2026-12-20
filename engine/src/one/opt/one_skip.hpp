// core/one_skip.hpp - INV-MISC B4 SKIP (29 Nov 2026). ASD-STE100. CLASS C: the answers change when the rule is on.
// The one skip rule of an off-card pick: a routed expert with a small share of its token's route weight is not loaded.
// Tier 0 = disk (an expert whose pages are not in RAM), tier 1 = RAM (every expert that the card does not hold).
// Switches (the one names; the old names of the DeepSeek parent, ds4_model.cu base lines 1532-1547 and 4917-4924, are alias rows of one-alias.txt):
//   STRATA_ONE_SKIP_W=<w in 0..1>          the threshold (a share of the route weight sum); 0 = off
//   STRATA_ONE_SKIP_TIER=disk|ram|both     the tiers that STRATA_ONE_SKIP_W sets (default disk)
//       the threshold of one tier alone: STRATA_ONE_SKIP_DISK_W, STRATA_ONE_SKIP_RAM_W
//   STRATA_ONE_SKIP_UNPICKED_ROWS=<n>|all  a chunk of up to n rows streams only its picked experts (all = every chunk)
//       STRATA_ONE_SKIP_UNPICKED_ALL=1 is the same as all (the switch of the parent form)
// Unset one names = the parent expressions, bit for bit. An old name with another value than the one name = exit 2 (the alias rows).
// The window rule names (STRATA_ONE_SKIP_FROM / _AUTO / _WINDOW / _SETTLE / _BUDGET) are alias rows of the data file.
#pragma once
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include "../core/one_env.hpp"   // the ONE reader file (M3)
namespace strata::one::skip {
enum Tier { kDisk = 0, kRam = 1 };
// the threshold of one tier alone (the parent expression, ds4_model.cu base 1532-1543)
inline float tier_w(int tier) {
    const char* v = fold::one(tier == kDisk ? "STRATA_ONE_SKIP_DISK_W" : "STRATA_ONE_SKIP_RAM_W");
    return v != nullptr ? std::max(0.0f, (float) fold::num(tier == kDisk ? "STRATA_ONE_SKIP_DISK_W" : "STRATA_ONE_SKIP_RAM_W", v, 0.0, 1e9)) : 0.0f;
}
// the tiers of STRATA_ONE_SKIP_TIER: bit 0 disk, bit 1 RAM
inline int tiers() {
    const char* t = fold::one("STRATA_ONE_SKIP_TIER");
    if (t == nullptr || std::strcmp(t, "disk") == 0) return 1;
    if (std::strcmp(t, "ram") == 0) return 2;
    if (std::strcmp(t, "both") == 0) return 3;
    fold::bad("STRATA_ONE_SKIP_TIER", t, "disk, ram or both");
}
// the threshold of a tier: the one value if STRATA_ONE_SKIP_W sets this tier, else the value of the tier alone
inline float w(int tier) {
    const char* v = fold::one("STRATA_ONE_SKIP_W");
    if (v == nullptr || (tiers() & (1 << tier)) == 0) return tier_w(tier);
    const float x = (float) fold::num("STRATA_ONE_SKIP_W", v, 0.0, 1.0);
    const char* ok = tier == kDisk ? "STRATA_ONE_SKIP_DISK_W" : "STRATA_ONE_SKIP_RAM_W";
    if (fold::one(ok) != nullptr && tier_w(tier) != x) fold::conflict("STRATA_ONE_SKIP_W", v, ok, fold::one(ok));
    return x;
}
// the rule of the unpicked rows without STRATA_ONE_SKIP_UNPICKED_ROWS (ds4_model.cu base 4917-4924)
inline int parent_unpicked_rows() {
    const char* v = fold::one("STRATA_ONE_SKIP_UNPICKED_ALL");
    if (v != nullptr && fold::flag("STRATA_ONE_SKIP_UNPICKED_ALL", v)) return INT_MAX;
    return 0;
}
inline int unpicked_rows() {
    const char* v = fold::one("STRATA_ONE_SKIP_UNPICKED_ROWS");
    if (v == nullptr) return parent_unpicked_rows();
    const int n = std::strcmp(v, "all") == 0 ? INT_MAX : (int) fold::num("STRATA_ONE_SKIP_UNPICKED_ROWS", v, 0.0, 1e9);
    if (fold::one("STRATA_ONE_SKIP_UNPICKED_ALL") != nullptr && parent_unpicked_rows() != n)
        fold::conflict("STRATA_ONE_SKIP_UNPICKED_ROWS", v, "STRATA_ONE_SKIP_UNPICKED_ALL", fold::one("STRATA_ONE_SKIP_UNPICKED_ALL"));
    return n;
}
// the window rule: from(): ds4_model.cu base 1544-1547. old_f(): the parent env_f (base 1477) at 1576-1579; the engine passes the name that it reads.
// The alias rows (map *) set both names of each pair through the core overlay (fold::old_ov: the environment first, then the overlay).
inline int from() {
    const char* v = fold::one("STRATA_ONE_SKIP_FROM");
    return v != nullptr ? (int) fold::inum("STRATA_ONE_SKIP_FROM", v, 0, 1000000) : 0;
}
inline float old_f(const char* k, float d) {
    const char* ov = strata_one_ov_get(k);   // set by an alias row from the one name (checked first: the apply also wrote the OS env): a bad value = exit 2
    if (ov != nullptr) return (float) fold::num(k, ov, -1e30, 1e30);
    if (std::getenv(k) != nullptr) return (float) std::atof(std::getenv(k));   // the old name set by the user: the parent atof
    return d;
}
// the one rule: a pick is light when its weight is under thr x the token's weight sum (same expression and types as the parent)
template <class W, class T, class S>
inline bool light(W wt, T thr, S wsum) { return wt < thr * wsum; }
}  // namespace strata::one::skip
