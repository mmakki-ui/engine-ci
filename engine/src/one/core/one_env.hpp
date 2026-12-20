// core/one_env.hpp - the ONE reader file of the one engine (merge row M3, FABLE-ONE-LEVER-SET.md D3; INV-MISC, 29 Nov 2026). ASD-STE100.
// Moved from inv/misc/common/one_fold_env.hpp (same body). Every "one name, else old name" reader of the core calls it; no other reader file.
// The one name is read through strata_one_env (core/one_core.hpp: the environment, then the profile overlay; "" = unset).
// The old name is read with std::getenv, as the parent line read it ("" = set): unset one name = the parent value, bit for bit.
// Both names set with a different meaning = a fault (rule 4 of the hub): one [one-fault] line, exit 2. Compiles as C++17.
// AOT-PICK (FABLE-PLAN-2040 19.12 A1): the build layer lives in strata_one_env (core/one_core.hpp), the one lowest reader. A build that defines
//   STRATA_ONE_AOT includes one_build.gen.h (made by tools/one/one_gen.py, unit AG). The set rows are the lowest layer of the one name:
//   environment, then profile overlay, then the build value. All readers of the core, the alias rows and the strict check read that function,
//   so a build value acts as a profile row does. A bad value exits 2 in the caller; an old-name environment value with another meaning exits 2
//   in the alias row. No STRATA_ONE_AOT = no layer = the parent run-time values, bit for bit. The old name has no build layer.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "one_core.hpp"
#include "one_state.hpp"
namespace strata::one::fold {
// the build layer: the generated value of a key, or nullptr (no row, an empty value, or no AOT build)
inline const char* build_row(const char* k) { return strata_one_build_row(k); }
// the generated PC record value of a key, for a record line; nullptr if absent or no AOT build
inline const char* build_pc(const char* k) {
    if (k == nullptr) return nullptr;   // the same answer in an AOT build and in a plain build
#if defined(STRATA_ONE_AOT)
    for (const one_build_row* r = kOneBuildPc; r->key != nullptr; ++r)
        if (std::strcmp(r->key, k) == 0) return r->value;
#else
    (void) k;
#endif
    return nullptr;
}
inline bool aot() {
#if defined(STRATA_ONE_AOT)
    return true;
#else
    return false;
#endif
}
// the one name: environment, then profile overlay, then the build value ("" = unset at every layer): strata_one_env itself
inline const char* one(const char* k) { return strata_one_env_read(k); }   // notes the key: a direct caller without an alias row has a reader
inline const char* old(const char* k) { return std::getenv(k); }
// an old name that an alias row (map *) of the one name sets: the environment first (the parent read), then the core overlay
// (one_core.hpp:367 strata_one_setenv writes the overlay only, no OS environment). Empty overlay = std::getenv = the parent.
inline const char* old_ov(const char* k) { const char* v = std::getenv(k); return v != nullptr ? v : strata_one_ov_get(k); }
[[noreturn]] inline void stop(const char* k, const char* why) {
    strata_one_fault(stderr, k, why);
    std::fflush(stderr);
    std::_Exit(2);
}
[[noreturn]] inline void conflict(const char* k1, const char* v1, const char* k2, const char* v2) {
    char w[320];
    std::snprintf(w, sizeof w, "%s=%s and %s=%s disagree", k1, v1, k2, v2 != nullptr ? v2 : "(unset)");
    stop(k1, w);
}
[[noreturn]] inline void bad(const char* k, const char* v, const char* want) {
    char w[320];
    std::snprintf(w, sizeof w, "%s=%s is not %s", k, v, want);
    stop(k, w);
}
// a number in [lo, hi]; else a fault (bad value)
inline double num(const char* k, const char* v, double lo, double hi) {
    char* e = nullptr;
    const double d = std::strtod(v, &e);
    if (e == v || *e != '\0' || !(d >= lo && d <= hi)) bad(k, v, "a number in range");
    return d;
}
// a whole number in [lo, hi] (all of the text); else a fault (bad value). Not atoi: "abc" and "1x" are not 0 and 1.
inline long inum(const char* k, const char* v, long lo, long hi) {
    char* e = nullptr;
    const long d = std::strtol(v, &e, 10);
    if (e == v || *e != '\0' || d < lo || d > hi) bad(k, v, "a whole number in range");
    return d;
}
// a 0/1 switch of the one name: a whole number, != 0 is on (the parent atoi != 0 rule, with a bad value = a fault)
inline bool flag(const char* k, const char* v) { return inum(k, v, -2147483647L, 2147483647L) != 0; }
}  // namespace strata::one::fold
namespace strata::one { namespace env = fold; }   // the name for new callers: strata::one::env::one / old / old_ov / num / bad / conflict
