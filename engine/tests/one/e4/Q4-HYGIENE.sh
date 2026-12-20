#!/bin/bash
# Q4-HYGIENE.sh - Stage E2 regression test for one/fix-e2-q4-hygiene. ASD-STE100.
# Verifies:
#   1) Real one-profile.txt resolves STRATA_ONE_DRAFT_NODES=4 (src=profile) under STRATA_ONE_STRICT=1
#      for qwen4exp across r.ctx = 8192, 32768, 131072, 262144, 409600 (r.parallel = 1, 4, 9),
#      and still refuses r.ctx = 409601 and r.parallel = 10 under STRATA_ONE_STRICT=1.
#   2) The two qwen4exp STRATA_ONE_DRAFT_NODES rows are disjoint (no overlapping r.ctx range).
#   3) qwen4_family_step.cu guards the second cudaStreamSynchronize(st_) in trunk_pass with
#      if (!host_rows.empty()) and keeps strata_ot_wait wrapping intact.
#   4) DATA.SHA256 passes sha256sum -c.
set -euo pipefail

D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)
PROFILE="${ONE_Q4H_PROFILE:-$S/data/one/one-profile.txt}"
STEP="${ONE_Q4H_STEP:-$S/src/qwen4/qwen4_family_step.cu}"
FACTS="${ONE_Q4H_FACTS:-$S/src/qwen4/gen/qwen4.model-facts.txt}"
PAIR="${ONE_Q4H_PAIR:-$S/data/one/pair-msi-stealth16-a1vig-q4.txt}"
SCRATCH_ROOT="${TMPDIR:-$HOME/or-work/_scratch_q4hygiene}"
mkdir -p "$SCRATCH_ROOT"
O=$(mktemp -d "$SCRATCH_ROOT/q4h.XXXXXX")
trap 'rm -rf "$O"' EXIT

fail() { echo "FAIL Q4-HYGIENE: $*" >&2; exit 1; }

[ -f "$PROFILE" ] || fail "missing $PROFILE"
[ -f "$STEP" ] || fail "missing $STEP"
[ -f "$FACTS" ] || fail "missing $FACTS"

# 1. DATA.SHA256 check (only when testing the real profile path)
if [ -z "${ONE_Q4H_PROFILE:-}" ]; then
  (cd "$S/data/one" && sha256sum -c --quiet DATA.SHA256) || fail "DATA.SHA256 check failed"
fi

# 2. Disjoint rows check in one-profile.txt
ROW_CNT=$(grep -c '^SET|STRATA_ONE_DRAFT_NODES|' "$PROFILE" || true)
[ "$ROW_CNT" -eq 2 ] || fail "expected 2 SET|STRATA_ONE_DRAFT_NODES rows in $PROFILE, got $ROW_CNT"
grep -q '^SET|STRATA_ONE_DRAFT_NODES|4|m\.drafter\.layers>0,m\.arch=qwen4exp,r\.parallel<=9,r\.ctx<=131072|' "$PROFILE" \
  || fail "missing <=131072 row in $PROFILE"
grep -q '^SET|STRATA_ONE_DRAFT_NODES|4|m\.drafter\.layers>0,m\.arch=qwen4exp,r\.parallel<=9,r\.ctx>131072,r\.ctx<=409600|' "$PROFILE" \
  || fail "missing (131072, 409600] row in $PROFILE"

# 3. Compile and run real strata_dr_resolve_nodes_live on the real profile and qwen4 model facts
cat > "$O/test_nodes.cpp" <<'CPP'
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "one/core/one_drafter.hpp"

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: test_nodes PROFILE MODEL_FACTS PAIR\n");
        return 2;
    }
    const char* profile = argv[1];
    const char* facts_path = argv[2];
    const char* pair_path = argv[3];

    setenv("STRATA_ONE_DRAFTER", "mtp-q4", 1);
    setenv("STRATA_ONE_STRICT", "1", 1);
    unsetenv("STRATA_ONE_DRAFT_NODES");

    strata_oc_facts facts;
    std::memset(&facts, 0, sizeof(facts));
    if (strata_oc_load_kv(&facts, facts_path, "m.", "pair.") < 0) {
        std::fprintf(stderr, "FAIL: cannot load %s\n", facts_path);
        strata_oc_facts_free(&facts);
        return 1;
    }
    if (strata_oc_load_kv(&facts, pair_path, "pair.", "pair.") < 0) {
        std::fprintf(stderr, "FAIL: cannot load %s\n", pair_path);
        strata_oc_facts_free(&facts);
        return 1;
    }
    // Supply pair lane facts required by one-profile.txt under STRATA_ONE_STRICT=1
    strata_oc_set(&facts, "pair.lane.row", "1,1,1,1,1,1,1");
    strata_oc_set(&facts, "pair.lane.ref_bytes", "1802240");
    // Verify real qwen4 facts already have m.arch=qwen4exp and m.drafter.layers>0
    const char* arch = strata_oc_get(&facts, "m.arch");
    if (arch == nullptr || std::strcmp(arch, "qwen4exp") != 0) {
        std::fprintf(stderr, "FAIL: real facts missing m.arch=qwen4exp\n");
        strata_oc_facts_free(&facts);
        return 1;
    }
    double dlayers = 0.0;
    if (!strata_oc_get_dbl(&facts, "m.drafter.layers", &dlayers) || dlayers <= 0.0) {
        std::fprintf(stderr, "FAIL: real facts missing m.drafter.layers>0\n");
        strata_oc_facts_free(&facts);
        return 1;
    }

    const int parallels[] = {1, 4, 9};
    const int64_t ctxs[] = {8192, 32768, 131072, 262144, 409600};
    for (int par : parallels) {
        for (int64_t ctx : ctxs) {
            int nodes = -1;
            const int rc = strata_dr_resolve_nodes_live(&facts, profile, par, ctx, 7, &nodes, stderr);
            if (rc != 0 || nodes != 4) {
                std::fprintf(stderr, "FAIL: (parallel=%d, ctx=%lld) rc=%d nodes=%d (want rc=0 nodes=4)\n",
                             par, (long long) ctx, rc, nodes);
                strata_oc_facts_free(&facts);
                return 1;
            }
        }
    }

    // Beyond 409600 or beyond 9 slots must still fail under STRATA_ONE_STRICT=1
    struct Bad { int par; int64_t ctx; };
    const Bad bads[] = {{1, 409601}, {4, 409601}, {10, 8192}, {10, 409600}};
    for (const Bad& b : bads) {
        int nodes = -1;
        FILE* sink = std::fopen("/dev/null", "w");
        const int rc = strata_dr_resolve_nodes_live(&facts, profile, b.par, b.ctx, 7, &nodes, sink ? sink : stderr);
        if (sink) std::fclose(sink);
        if (rc != -1) {
            std::fprintf(stderr, "FAIL: expected strict refusal for (parallel=%d, ctx=%lld), got rc=%d nodes=%d\n",
                         b.par, (long long) b.ctx, rc, nodes);
            strata_oc_facts_free(&facts);
            return 1;
        }
    }

    strata_oc_facts_free(&facts);
    std::printf("PASS Q4-HYGIENE nodes: 15 valid + 4 strict-refusal cases\n");
    return 0;
}
CPP

g++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
    -I"$S/src" -I"$S/include" "$O/test_nodes.cpp" -o "$O/test_nodes"
"$O/test_nodes" "$PROFILE" "$FACTS" "$PAIR"

# 4. Source guard check on qwen4_family_step.cu:606
python3 - "$STEP" <<'PY'
import sys
path = sys.argv[1]
txt = open(path).read()
needle = (
    'if (!host_rows.empty()) {\n'
    '                if (strata_ot_wait([&] { return cudaStreamSynchronize(st_); }) != cudaSuccess) '
    '{ cudaGetLastError(); return no(why, "the wait for the logits rows failed"); }\n'
    '            }'
)
if needle not in txt:
    sys.stderr.write("FAIL Q4-HYGIENE: qwen4_family_step.cu missing !host_rows.empty() guard on logits sync\n")
    sys.exit(1)
print("PASS Q4-HYGIENE step_guard: !host_rows.empty() wraps unconditional logits cudaStreamSynchronize")
PY

echo "PASS Q4-HYGIENE"
