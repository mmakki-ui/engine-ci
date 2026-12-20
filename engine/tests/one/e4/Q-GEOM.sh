#!/bin/bash
# Q-GEOM.sh - E4 unit Q4-ONE-RUN: strata-qwen4 is built for the shape of the model (geometry q4_lite), and a build of another shape stops at family.open. ASD-STE100.
# The fault (card run 4 of 14 Dec 2026, commit 502fc2a): the box build took the default geometry flash_next (24 query heads, 2 KV heads); the model has 16. The first step stopped
# with "qsa_decode_attn_batch: unsupported geometry or missing buffers" (box-steps-14dec-q4onerun/out-run4.txt) and the process did not end.
# Needs g++ and cmake only (no CUDA, no card, no model, no box).
#   A (configure) STRATA_QWEN4_MAIN=ON with no -DSTRATA_GEOMETRY stops at configure and names -DSTRATA_GEOMETRY=q4_lite; with that option, configure ends.
#                 Each other q4_ geometry of the tree configures too; -DSTRATA_GEOMETRY=flash_next is refused (review Q4FIX-NEON-r0 finding S-2).
#   B (guard)     geometry_ok (qwen4_trunk.cuh) on the real model facts (src/qwen4/gen/qwen4.model-facts.txt): refused with flash_next, ok with q4_lite; open_weights calls it.
set -u
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)
O=$(mktemp -d "${TMPDIR:-/tmp}/q_geom.XXXXXX") || exit 1
trap 'rm -rf "$O"' EXIT
bad=0
nope() { echo "FAIL Q-GEOM $*"; bad=$((bad + 1)); }

# ---- A: configure ---------------------------------------------------------------------------------------------------------------------------------------------
CF=(-S "$S" -DSTRATA_BUILD_QWEN4=ON -DSTRATA_QWEN4_MAIN=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF)
a0=$bad
if cmake "${CF[@]}" -B "$O/a" > "$O/a.log" 2>&1; then nope "A: configure with no -DSTRATA_GEOMETRY ended with rc 0: the build takes the geometry flash_next"
elif ! grep -q 'STRATA_GEOMETRY=q4_lite' "$O/a.log"; then nope "A: configure stopped, but no line names -DSTRATA_GEOMETRY=q4_lite: $(grep -m3 -A2 'Error' "$O/a.log" | tr '\n' ' ' | cut -c1-200)"; fi
cmake "${CF[@]}" -DSTRATA_GEOMETRY=q4_lite -B "$O/b" > "$O/b.log" 2>&1 || nope "A: configure with -DSTRATA_GEOMETRY=q4_lite failed: $(grep -m3 -A2 'Error' "$O/b.log" | tr '\n' ' ' | cut -c1-200)"
for f in "$S"/include/strata/core/geometries/q4_*.hpp; do
    g=$(basename "$f" .hpp); [ "$g" = q4_lite ] && continue
    cmake "${CF[@]}" -DSTRATA_GEOMETRY="$g" -B "$O/a_$g" > "$O/a_$g.log" 2>&1 || nope "A: configure with -DSTRATA_GEOMETRY=$g failed: $(grep -m3 -A2 'Error' "$O/a_$g.log" | tr '\n' ' ' | cut -c1-200)"
done
if cmake "${CF[@]}" -DSTRATA_GEOMETRY=flash_next -B "$O/c" > "$O/c.log" 2>&1; then nope "A: configure with -DSTRATA_GEOMETRY=flash_next ended with rc 0"
elif ! grep -q 'STRATA_GEOMETRY=q4_lite' "$O/c.log"; then nope "A: configure with flash_next stopped, but no line names -DSTRATA_GEOMETRY=q4_lite"; fi
[ $bad = $a0 ] && echo "Q-GEOM A: strata-qwen4 configures with each q4_ geometry and stops with flash_next"

# ---- B: the guard ---------------------------------------------------------------------------------------------------------------------------------------------
cat > "$O/g.cpp" <<'CPP'
#include "qwen4/qwen4_trunk.cuh"
#include <fstream>
#include <map>
#include <sstream>
struct Facts {   // the form of Qwen4Facts (get, num, list) on the lines "key value" of the model-facts file
    std::map<std::string, std::string> kv;
    const std::string* get(const std::string& k) const { const auto it = kv.find(k); return it == kv.end() ? nullptr : &it->second; }
    long long num(const std::string& k, long long d = -1) const { const std::string* s = get(k); return s ? std::stoll(*s) : d; }
    std::vector<long long> list(const std::string& k) const {
        std::vector<long long> v; const std::string* s = get(k);
        if (s) { std::stringstream ss(*s); std::string t; while (std::getline(ss, t, ',')) v.push_back(std::stoll(t)); }
        return v;
    }
};
int main(int, char** argv) {
    Facts f; std::ifstream in(argv[1]); std::string line;
    while (std::getline(in, line)) { const size_t sp = line.find(' '); if (!line.empty() && line[0] != '#' && sp != std::string::npos) f.kv[line.substr(0, sp)] = line.substr(sp + 1); }
    qwen4::TrunkDims d; std::string why;
    if (!qwen4::trunk_dims_from_facts(f, f.num("reserve.m_forest_cap", 8), d, &why)) { std::printf("dims FAILED: %s\n", why.c_str()); return 2; }
    const bool ok = qwen4::geometry_ok(d, strata::core::kCompiledGeometry, strata::core::kGeometryName, &why);
    std::printf("%s %s %s\n", strata::core::kGeometryName, ok ? "ok" : "refused", why.c_str());
    return 0;
}
CPP
mkdir -p "$O/inc/strata/core"
printf '#pragma once\n#include "strata/core/geometries/q4_lite.hpp"\n' > "$O/inc/strata/core/geometry_selected.hpp"
b0=$bad
for g in flash_next q4_lite; do
    I=(-I "$S/src" -I "$S/include"); [ $g = q4_lite ] && I=(-I "$O/inc" "${I[@]}")
    if ! g++ -std=c++17 -O0 "${I[@]}" "$O/g.cpp" -o "$O/g_$g" 2> "$O/g_$g.err"; then nope "B: the guard test does not compile ($g): $(grep -m1 error "$O/g_$g.err" | cut -c1-200)"; continue; fi
    R=$("$O/g_$g" "$S/src/qwen4/gen/qwen4.model-facts.txt")
    case "$g:$R" in
        "flash_next:flash_next refused "*"m.hidden_size"*) echo "Q-GEOM B: $R" ;;
        "q4_lite:q4_lite ok "*) echo "Q-GEOM B: $R" ;;
        *) nope "B: $g gave '$R'" ;;
    esac
done
grep -q 'geometry_ok(d, strata::core::kCompiledGeometry, strata::core::kGeometryName, why)' "$S/src/qwen4/qwen4_family_step.cu" || nope "B: open_weights (qwen4_family_step.cu) does not call geometry_ok"

[ $bad = 0 ] && { echo "PASS Q-GEOM"; exit 0; }
exit 1
