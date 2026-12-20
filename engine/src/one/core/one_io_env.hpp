// Strata. one/core/one_io_env.hpp - FOLD-REST B3 + B11 (29 Nov 2026): the ONE reader of the IO and store switches. ASD-STE100.
// one_getenv(old): the engine line keeps its own parse; only the text comes from the core. The rows are DATA: the ALIAS rows of the alias file
// (core/one_alias.hpp: STRATA_ONE_ALIAS, else one-alias.txt in the folder of the profile). No old name is written in this file (FABLE-PLAN-2040 step 8).
// Rule of each row:
//   the STRATA_ONE_ name is set (environment or core overlay) -> its value through the map ("*" = the same text; "a>b" = one value a gives old text b;
//     "a>-" = the old name reads as unset); a value that is not in the map -> one "[one-fault]" line, exit 2 (not a fall back to the old name; SW1: the comment was stale).
//   the STRATA_ONE_ name is unset -> std::getenv(old): the parent, byte for byte. A name that has no row (or no alias file) -> std::getenv(old).
//   A row with the map "-" or a map that starts with "check:" is not a reader row: it is skipped here.
// STRATA_ONE_PREFETCH=off: one_prefetch_off() - every OS read-ahead hint of the engine returns at once (the adapter OS file: prefetch, prefetch_cold).
// rev2 (ruling (e) 23:35, D12): STRATA_ONE_PREFETCH = parent | off | all | cold | serial | guess | ahead1 | ahead2.
//   guess = lane-v25 (the guess-fed VRAM prefetch); ahead1 / ahead2 = AHEAD (STRATA_ONE_AHEAD 1 / 2, and the old names of the STRATA_ONE_PREFETCH rows).
//   parent = the old names decide (as unset). guess and ahead1 / ahead2 are never on together: one [one-fault] line, exit 2 (one_prefetch_check).
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "one_env.hpp"   // fold::flag, fold::inum (a bad value = exit 2)
#include "one_alias.hpp"   // strata_one_alias_each, strata_one_alias_map: the alias rows are the table of this file
#include "one_core.hpp"   // strata_one_env

// M3 (FABLE-ONE-LEVER-SET.md D3): the ONE reader file core/one_env.hpp (owner INV-MISC; body = one_fold_env.hpp: fold::one, fold::old).
// Until it is in the tree, the same two reads here: one name = strata_one_env ("" = unset), old name = std::getenv (the parent read).
#if __has_include("one_env.hpp")
#include "one_env.hpp"
#define STRATA_ONE_RD_ONE(k) ::strata::one::fold::one(k)
#define STRATA_ONE_RD_OLD(k) ::strata::one::fold::old(k)
#else
#define STRATA_ONE_RD_ONE(k) strata_one_env(k)
#define STRATA_ONE_RD_OLD(k) std::getenv(k)
#endif

namespace strata::one {

struct one_env_row { std::string old_name, one_name, map; };
/// the binary tag of the rows that this reader takes. The ADAPTER of a binary defines STRATA_ONE_ENV_TAG before it includes the core (data, not a model name in the core).
/// Not defined = "*": only the rows tagged * (the rows of all binaries) are reader rows; unset = the parent.
#ifndef STRATA_ONE_ENV_TAG
#define STRATA_ONE_ENV_TAG "*"
#endif
inline void one_env_row_add(void* ctx, const char* one, const char* old, const char* map, int check) {
    if (check || std::strcmp(map, "-") == 0) return;   // a check row and a record row write nothing: not a reader row
    static_cast<std::vector<one_env_row>*>(ctx)->push_back({old, one, map});
}
/// the reader rows of the alias file (read once, by the one row reader strata_one_alias_each: the binary tag is honored). No file = no rows = the parent.
inline const std::vector<one_env_row>& one_env_rows() {
    static const std::vector<one_env_row> rows = [] {
        std::vector<one_env_row> v;
        char path[1024];
        if (!strata_one_alias_path_run(path, sizeof path)) return v;
        strata_one_alias_each(path, STRATA_ONE_ENV_TAG, &one_env_row_add, &v);
        return v;
    }();
    return rows;
}

/// the value of one map: 1 out set (out may be nullptr: "-"), 0 not in the map
inline int one_env_map(const char* map, const char* val, const char** out) {
    static char buf[16][160];
    static int k = 0;
    char* b = buf[k++ & 15];
    const int m = strata_one_alias_map(map, val, 1, b, sizeof buf[0]);
    if (m < 0) return 0;
    *out = m == 1 ? b : nullptr;
    return 1;
}

inline void one_prefetch_check();
/// The old name through its rows. Every row of the old name is read: a row that gives a text wins; if none does and a row maps to "-", the old name reads as
/// unset; else the parent. A one value that is not in a map = a fault, exit 2 (as strata_one_alias_apply).
inline const char* one_getenv(const char* old_name) {
    bool hidden = false;
    for (const one_env_row& r : one_env_rows()) {
        if (r.old_name != old_name) continue;
        const bool pf = r.one_name == "STRATA_ONE_PREFETCH";
        if (pf) one_prefetch_check();   // rev2: guess and ahead never together
        const char* v = STRATA_ONE_RD_ONE(r.one_name.c_str());   // M3: the ONE reader
        if (v == nullptr || *v == 0) continue;   // unset: the parent
        if (pf && std::strcmp(v, "parent") == 0) continue;   // rev2: parent = the old names decide
        const char* out = nullptr;
        if (!one_env_map(r.map.c_str(), v, &out)) {
            char w[400];
            std::snprintf(w, sizeof w, "%s=%s is not a value of the map for %s (%s)", r.one_name.c_str(), v, old_name, r.map.c_str());
            strata_one_fault(stderr, r.one_name.c_str(), w);
            std::fflush(stderr);
            std::_Exit(2);
        }
        if (out != nullptr) return out;
        hidden = true;   // "x>-": this one value gives the old name no value
    }
    return hidden ? nullptr : STRATA_ONE_RD_OLD(old_name);   // M3: the ONE reader (the parent read)
}

/// STRATA_ONE_PREFETCH=off: no OS read-ahead hint at all (unset or another value: false = the parent)
inline bool one_prefetch_off() {
    static const bool off = [] {
        const char* v = STRATA_ONE_RD_ONE("STRATA_ONE_PREFETCH");   // M3
        return v != nullptr && std::strcmp(v, "off") == 0;
    }();
    return off;
}

/// rev2: guess (lane-v25) and ahead1 / ahead2 (AHEAD) on together = a fault: one [one-fault] line, exit 2. Only set names count (a parent default does not).
/// guess / ahead: STRATA_ONE_PREFETCH = guess / ahead1 / ahead2, or an old name of a STRATA_ONE_PREFETCH row that is set with the value of that form
/// (the map, read back), or STRATA_ONE_AHEAD set and > 0.
inline bool one_prefetch_conflict() {
    const char* p = STRATA_ONE_RD_ONE("STRATA_ONE_PREFETCH");
    bool guess = p != nullptr && std::strcmp(p, "guess") == 0;
    bool ahead = p != nullptr && (std::strcmp(p, "ahead1") == 0 || std::strcmp(p, "ahead2") == 0);
    const char* oa = STRATA_ONE_RD_ONE("STRATA_ONE_AHEAD");
    if (oa != nullptr && fold::inum("STRATA_ONE_AHEAD", oa, 0, 1000000) > 0) ahead = true;
    for (const one_env_row& r : one_env_rows()) {
        if (r.one_name != "STRATA_ONE_PREFETCH") continue;
        const char* ov = STRATA_ONE_RD_OLD(r.old_name.c_str());
        if (ov == nullptr) continue;
        char out[160];
        if (strata_one_alias_map(r.map.c_str(), ov, 2, out, sizeof out) != 1) continue;
        if (std::strcmp(out, "guess") == 0) guess = true;
        if (std::strcmp(out, "ahead1") == 0 || std::strcmp(out, "ahead2") == 0) ahead = true;
    }
    return guess && ahead;
}
inline void one_prefetch_check() {
    if (!one_prefetch_conflict()) return;
    std::fprintf(stderr, "[one-fault] STRATA_ONE_PREFETCH: guess (lane-v25) and ahead1 / ahead2 (AHEAD, STRATA_ONE_AHEAD) are on together: stop (exit 2)\n");
    std::fflush(stderr);
    std::_Exit(2);
}

}  // namespace strata::one
