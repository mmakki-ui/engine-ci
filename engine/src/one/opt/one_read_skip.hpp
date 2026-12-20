// core/one_read_skip.hpp - INV-MISC B5 YOCO (29 Nov 2026). ASD-STE100. The prompt read skip of the second half of the layers.
// Mode 1 (the default) = the exact skip (class A: the same answers). Mode 2 = the last rows only (class C: the answers shift). 0 = off.
// Switches (the one names; the old names of the DeepSeek parent, ds4_model.cu base lines 15110-15123, are alias rows of one-alias.txt):
//   STRATA_ONE_READ_SKIP=0|1|2          the old names of the mode are the alias rows (the first one set wins, as in the parent)
//   STRATA_ONE_READ_SKIP_KEEP=<rows>    keep rows
// Unset one names = the parent expressions, bit for bit. An old name with another value than the one name = exit 2 (the alias rows).
// The rule "which layer starts the skip" is a function of model facts (first_layer); a model with no ratio list
// (Inkling2: no compress ratios) gets -1 = no skip.
#pragma once
#include <cstdlib>
#include <cstring>
#include "../core/one_env.hpp"   // the ONE reader file (M3)
namespace strata::one::read_skip {
inline int mode() {
    const char* v = fold::one("STRATA_ONE_READ_SKIP");
    if (v == nullptr) return 1;   // the parent: the exact skip
    if (std::strcmp(v, "0") != 0 && std::strcmp(v, "1") != 0 && std::strcmp(v, "2") != 0) fold::bad("STRATA_ONE_READ_SKIP", v, "0, 1 or 2");
    return std::atoi(v);
}
inline int keep_env() {
    const char* v = fold::one("STRATA_ONE_READ_SKIP_KEEP");
    if (v == nullptr) return 0;
    return (int) fold::num("STRATA_ONE_READ_SKIP_KEEP", v, 0.0, 1e9);
}
// The first layer of the skip, or -1. Model facts: nl layers, the compress ratio of each layer (nr entries; nr < nl = no skip),
// kv_src(il) = the layer owns compressed KV / index keys of its own, one_dev(il) = one member, on the device of layer 0.
// The rule: the first layer of ratio 1 (> 0) that owns KV; every layer after it ratio 1 with no KV of its own; every layer one_dev.
template <class KvSrc, class OneDev>
inline int first_layer(int md, int chunk, int nl, const int* ratios, int nr, KvSrc kv_src, OneDev one_dev) {
    if (md == 0 || chunk <= 0 || nl < 2 || ratios == nullptr || nr < nl) return -1;
    int yl = -1;
    for (int il = 0; il < nl && yl < 0; ++il)
        if (ratios[il] == 1) yl = il;
    if (yl <= 0 || !kv_src(yl)) return -1;
    for (int il = 0; il < nl; ++il) {
        if (!one_dev(il)) return -1;
        if (il > yl && (ratios[il] != 1 || kv_src(il))) return -1;
    }
    return yl;
}
}  // namespace strata::one::read_skip
