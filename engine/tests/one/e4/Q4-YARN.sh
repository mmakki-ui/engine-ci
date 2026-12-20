#!/bin/bash
# Q4-YARN.sh - unit FIX-18 (E4): host test of m.rope.* facts (one/core/one_facts.hpp) and YaRN / KV-fmt wiring (qwen4/qwen4_family_step.cu). ASD-STE100.
# Use: bash engine/tests/one/e4/Q4-YARN.sh    Needs g++ and python3 only (no CUDA run, no model, no card, no box).
# Cases:
#   A  SRC: one_facts.hpp registers m.rope.* and m.rope.scaling* keys; qwen4_family_step.cu calls rope_scaling_set and has 0 hardcoded q.fmt = 0.
#   B  HOST: extracts resolve_rope_scaling from qwen4_family_step.cu and tests real strata_op_resolve over default none, yarn, linear, pair override, and bad inputs.
#   C  STEP: g++ -fsyntax-only and -c of qwen4_family_step.cu with CUDA stub + nm check for rope_scaling_set symbol reference.
#   D  KV-GUARD: verifies kv_range_serves cleanly refuses formats 1..3 with KV-PITCH until Fable rules on KV-PITCH and 400K overflow.
# It prints PASS Q4-YARN and exits 0, or prints the first failed check and exits 1.
set -eu
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)
FACTS_H=${FIX18_FACTS_H:-$S/src/one/core/one_facts.hpp}
STEP_CU=${FIX18_STEP_CU:-$S/src/qwen4/qwen4_family_step.cu}
MEM_H=${FIX18_MEM_H:-$S/src/qwen4/qwen4_family_mem.hpp}
GENFACTS=$S/src/qwen4/gen/qwen4.model-facts.txt
PAIR=$S/data/one/pair-msi-stealth16-a1vig-q4.txt
PROFILE=$S/data/one/one-profile.txt
O=$(mktemp -d "${TMPDIR:-/tmp}/q4_yarn.XXXXXX") || exit 2
trap 'rm -rf "$O"' EXIT
fail() { echo "FAIL Q4-YARN: $*"; exit 1; }

[ -f "$FACTS_H" ] || fail "missing $FACTS_H"
[ -f "$STEP_CU" ] || fail "missing $STEP_CU"
[ -f "$MEM_H" ] || fail "missing $MEM_H"
CXX="nice -n 19 g++ -std=c++17 -O1 -Wall -Wextra -Werror"

# ---- case A: source checks
grep -qF '"m.rope.scaling.type"' "$FACTS_H" || fail "A one_facts.hpp missing m.rope.scaling.type"
grep -qF '"m.rope.scaling_type"' "$FACTS_H" || fail "A one_facts.hpp missing m.rope.scaling_type"
[ "$(grep -c 'rope_scaling_set' "$STEP_CU")" -ge 1 ] || fail "A qwen4_family_step.cu has 0 rope_scaling_set calls"
if grep -qF 'q.fmt = 0;' "$STEP_CU"; then fail "A qwen4_family_step.cu still hardcodes q.fmt = 0"; fi
grep -qF 'strata_kv_fmt' "$STEP_CU" || fail "A qwen4_family_step.cu does not read strata_kv_fmt"
echo "A ok: one_facts.hpp keys registered, rope_scaling_set wired, q.fmt dynamic"

# ---- case B: extract resolve_rope_scaling and run with real strata_op_resolve
cat > "$O/extract.py" <<'PY'
import sys
src, out = sys.argv[1:3]
lines = open(src, encoding="utf-8").read().split("\n")
i0 = next((i for i, l in enumerate(lines) if l.startswith("bool resolve_rope_scaling(")), None)
if i0 is None: sys.exit("FAIL Q4-YARN B: resolve_rope_scaling not found")
depth, seen = 0, False
end = None
for j in range(i0, len(lines)):
    code = lines[j].split("//")[0]
    depth += code.count("{") - code.count("}")
    seen = seen or "{" in code
    if seen and depth == 0:
        end = j
        break
if end is None: sys.exit("FAIL Q4-YARN B: unclosed resolve_rope_scaling")
open(out, "w", encoding="utf-8").write("\n".join(lines[i0:end + 1]) + "\n")
PY
python3 -I -B "$O/extract.py" "$STEP_CU" "$O/resolve.inc"

cat > "$O/yarn_test.cpp" <<'CPP'
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "qwen4/qwen4_family_step.hpp"
#include "qwen4/qwen4_loader.hpp"
#include "strata/kernels/rope_scaling.hpp"

namespace K = strata::kernels;
using qwen4::TrunkDims;
using qwen4::Qwen4Facts;

#include "resolve.inc"

#define CHK(c, m) do { if (!(c)) { std::fprintf(stderr, "FAIL Q4-YARN B: %s (line %d)\n", (m), __LINE__); return 1; } } while (0)

int main(int argc, char** argv) {
    if (argc < 5) return 2;
    // 1. one_facts.hpp key registration
    const char* keys[] = {
        "m.rope.dim", "m.rope.freq_base", "m.rope.sections",
        "m.rope.scaling.type", "m.rope.scaling.factor", "m.rope.scaling.original_context_length",
        "m.rope.scaling_type", "m.rope.scaling_factor", "m.rope.scaling_orig_ctx",
        "m.rope.scaling_freq_scale", "m.rope.scaling_ext_factor", "m.rope.scaling_attn_factor",
        "m.rope.scaling_beta_fast", "m.rope.scaling_beta_slow"
    };
    for (const char* k : keys) CHK(strata_one_key_known(k) == 1, k);

    strata_oc_facts f; strata_oc_facts_init(&f);
    CHK(strata_op_resolve(argv[1], argv[2], argv[3], argv[4], "B", &f, strata_op_global(), stderr) == 0, "resolve base");

    qwen4::TrunkDims d; d.rope_base = 1e7;
    qwen4::Qwen4Facts mf;
    K::RopeScaling rs;
    std::string why;

    // 2. Default (no scaling rows): None, freq_base 1e7, identity kernel_args
    CHK(resolve_rope_scaling(d, strata_one_params_facts(), mf, &rs, &why), why.c_str());
    CHK(rs.type == K::RopeScalingType::None && std::fabs(rs.freq_base - 1e7) < 1.0, "default none");
    const K::RopeKernelArgs ka0 = rs.kernel_args(64);
    CHK(ka0.freq_scale == 1.0f && ka0.ext_factor == 0.0f && ka0.attn_factor == 1.0f, "default kernel_args identity");

    // 3. Model facts YaRN 2x over 262144
    mf.kv["rope.scaling.type"] = "yarn";
    mf.kv["rope.scaling.factor"] = "2.0";
    mf.kv["rope.scaling.original_context_length"] = "262144";
    CHK(resolve_rope_scaling(d, strata_one_params_facts(), mf, &rs, &why), why.c_str());
    CHK(rs.type == K::RopeScalingType::YaRN && rs.factor == 2.0 && rs.orig_ctx == 262144.0, "yarn factor/orig_ctx");
    CHK(rs.ext_factor == 1.0 && std::fabs(rs.freq_scale() - 0.5) < 1e-12, "yarn ext/freq_scale");
    CHK(std::fabs(rs.mscale() - (1.0 + 0.1 * std::log(2.0))) < 1e-12, "yarn mscale");
    const K::RopeKernelArgs kay = rs.kernel_args(64);
    CHK(std::fabs(kay.freq_scale - 0.5f) < 1e-6f && kay.ext_factor == 1.0f, "yarn kernel_args");

    // 4. pair.* overrides m.* (linear 4x overrides mf yarn)
    strata_oc_set(&f, "pair.rope.scaling_type", "linear");
    strata_oc_set(&f, "pair.rope.scaling_factor", "4.0");
    CHK(resolve_rope_scaling(d, &f, mf, &rs, &why), why.c_str());
    CHK(rs.type == K::RopeScalingType::Linear && rs.factor == 4.0 && rs.ext_factor == 0.0 && rs.mscale() == 1.0, "pair linear override");

    // 5. Invalid factor and invalid type refused cleanly
    strata_oc_set(&f, "pair.rope.scaling_factor", "0.5");
    CHK(!resolve_rope_scaling(d, &f, mf, &rs, &why) && !why.empty(), "factor < 1 refused");
    strata_oc_set(&f, "pair.rope.scaling_type", "bogus");
    CHK(!resolve_rope_scaling(d, &f, mf, &rs, &why) && why.find("bogus") != std::string::npos, "bad type refused");
    return 0;
}
CPP
printf 'gpu.alloc_gran_mib 8\n' > "$O/pc.txt"
$CXX -I "$S/src/one" -I "$S/src" -I "$S/src/qwen4" -I "$S/include" "$O/yarn_test.cpp" -o "$O/yarn_test" -I "$O" || fail "B compile failed"
env -i STRATA_ONE_LANE=off "$O/yarn_test" "$PROFILE" "$O/pc.txt" "$GENFACTS" "$PAIR" || fail "B runtime failed"
echo "B ok: one_facts + resolve_rope_scaling YaRN/linear/override/refusals pass"

# ---- case C: syntax and symbol reference in qwen4_family_step.cu
mkdir -p "$O/stub"
cat > "$O/stub/cuda_runtime.h" <<STUB
#pragma once
#include "$S/tests/one/b3b4cuda/syntax/cuda_runtime.h"
inline cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) { *free_b = 0; *total_b = 0; return cudaSuccess; }
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
STUB
$CXX -std=c++17 -fsyntax-only -x c++ -I "$O/stub" -I "$S/src" -I "$S/include" -I "$S/tests/one/b3b4cuda/syntax" "$STEP_CU" || fail "C syntax check failed"
$CXX -std=c++17 -c -x c++ -I "$O/stub" -I "$S/src" -I "$S/include" -I "$S/tests/one/b3b4cuda/syntax" "$STEP_CU" -o "$O/step.o" || fail "C object compile failed"
nm -C "$O/step.o" | grep -q 'rope_scaling_set' || fail "C step.o has no rope_scaling_set symbol reference"
echo "C ok: qwen4_family_step.cu compiles cleanly and references rope_scaling_set"

# ---- case D: KV-PITCH guard remains intact until unit KV-PITCH
cat > "$O/kv_guard.cpp" <<'CPP'
#include <cstdio>
#include <string>
#include "qwen4/qwen4_family_mem.hpp"
int main() {
    qwen4::TrunkDims d;
    d.n_trunk = 40; d.full_attn_interval = 4; d.drafter_layers = 1; d.num_hidden_layers = 41;
    d.attn_heads = 16; d.attn_kv_heads = 2; d.attn_key_len = 256; d.attn_value_len = 256;
    std::string why;
    if (!qwen4::kv_range_serves(d, 0, &why)) return 1;
    for (int f = 1; f <= 3; ++f) {
        why.clear();
        if (qwen4::kv_range_serves(d, f, &why) || why.find("KV-PITCH") == std::string::npos) return 1;
    }
    return 0;
}
CPP
$CXX -I "$S/src/one" -I "$S/src" -I "$S/src/qwen4" -I "$S/include" "$O/kv_guard.cpp" -o "$O/kv_guard" || fail "D compile failed"
"$O/kv_guard" || fail "D kv_range_serves guard failed"
echo "D ok: kv_range_serves cleanly guards formats 1..3 behind KV-PITCH"
echo "PASS Q4-YARN"
