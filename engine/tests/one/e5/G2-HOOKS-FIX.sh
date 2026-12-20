#!/bin/bash
# G2-HOOKS-FIX.sh - RED-first host test for FIX-G2HOOKS-R18K (18 Dec 2026). ASD-STE100.
# Needs g++ and python3 only (no CUDA, no card, no box). Prints PASS G2-HOOKS-FIX and exits 0.
# Extracts the real g_swap_b reserve-state logic from engine/src/inkling2/cuda/ink_kv_ops.cuh and drives
# real one_plan::plan_reserve_fall, one_plan::plan_reserve_rise, and strata::one::mover::on_session_close_reserve
# using the real pair data file engine/data/one/pair-msi-stealth16-a1vig-ink.txt.
set -u
D=$(cd "$(dirname "$0")" && pwd)
E=$(cd "$D/../../.." && pwd)
C="$E/src/one/core"
KVOPS="$E/src/inkling2/cuda/ink_kv_ops.cuh"
PAIR="$E/data/one/pair-msi-stealth16-a1vig-ink.txt"
SCRATCH="${G2_HOOKS_TMP:-$HOME}"
case "$SCRATCH" in
  /tmp|/tmp/*) echo "FAIL G2-HOOKS-FIX: G2_HOOKS_TMP must not be under /tmp"; exit 2 ;;
esac
T=$(mktemp -d "$SCRATCH/.g2-hooks-fix.XXXXXX")
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL G2-HOOKS-FIX: $*"; exit 1; }

[ -f "$KVOPS" ] || fail "missing $KVOPS"
[ -f "$PAIR" ] || fail "missing $PAIR"
[ -f "$C/one_place.hpp" ] || fail "missing $C/one_place.hpp"
[ -f "$C/one_mover.hpp" ] || fail "missing $C/one_mover.hpp"
[ -f "$C/one_params.hpp" ] || fail "missing $C/one_params.hpp"

# Extract the real g_swap_b guard lines from InkKvOps::reserve_state() in ink_kv_ops.cuh.
python3 -I -B - "$KVOPS" "$T/kvops_guard.inc" <<'PY' || fail "extract kvops_guard failed"
import sys

lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
i0 = next((i for i, l in enumerate(lines) if "one_plan::ReserveState reserve_state(" in l), None)
if i0 is None:
    raise RuntimeError("reserve_state signature not found in ink_kv_ops.cuh")
i1 = next((i for i in range(i0, min(len(lines), i0 + 30)) if "strata_one_params_facts()" in l), None) if False else None
for j in range(i0, min(len(lines), i0 + 30)):
    if "strata_one_params_facts()" in lines[j]:
        i1 = j
        break
if i1 is None:
    raise RuntimeError("strata_one_params_facts() not found inside reserve_state")
i2 = None
for j in range(i1, min(len(lines), i1 + 10)):
    if "rs.g_swap_b" in lines[j]:
        i2 = j
        break
if i2 is None:
    raise RuntimeError("rs.g_swap_b line not found inside reserve_state")

with open(sys.argv[2], "w", encoding="utf-8") as out:
    out.write("inline void fill_g_swap_from_real_slice(one_plan::ReserveState& rs, const strata_oc_facts* f) {\n")
    out.write("    double g = 0.0;\n")
    for ln in lines[i1 + 1:i2 + 1]:
        if "double g = 0.0;" in ln:
            continue
        out.write(ln + "\n")
    out.write("}\n")
PY

cat > "$T/g2_hooks_fix_test.cpp" <<'EOF'
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "one_core.hpp"
#include "one_params.hpp"
#include "one_place.hpp"
#include "one_mover.hpp"

namespace ink_trace {
static bool g_swap_on = false;
inline bool swap() { return g_swap_on; }
}

#include "kvops_guard.inc"

namespace {
int g_fails = 0;
#define CHECK(c, ...) do { \
    if (!(c)) { ++g_fails; std::fprintf(stderr, "FAIL line %d: ", __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } \
    else { std::fprintf(stdout, "ok   "); std::fprintf(stdout, __VA_ARGS__); std::fprintf(stdout, "\n"); } \
} while (0)

const int64_t MiB = 1048576LL;

std::vector<one_plan::SlabIn> make_pool_chunks(int total_chunks, int demoted_chunks, int64_t chunk_b) {
    std::vector<one_plan::SlabIn> v;
    v.reserve(static_cast<size_t>(total_chunks));
    for (int i = 0; i < total_chunks; ++i) {
        one_plan::SlabIn s;
        s.bytes = chunk_b;
        s.state = (i < demoted_chunks) ? one_plan::kDemoted : one_plan::kResident;
        v.push_back(s);
    }
    return v;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: g2_hooks_fix_test PAIR_FILE\n");
        return 64;
    }

    // Load the real Inkling2 pair file so pair.reserve.swap_guard_mib comes from data (O-08.1).
    strata_oc_facts facts;
    strata_oc_facts_init(&facts);
    const int nloaded = strata_oc_load_kv(&facts, argv[1], "pair.", "pair.");
    CHECK(nloaded > 0 && strata_oc_get(&facts, "pair.reserve.swap_guard_mib") != nullptr,
          "loaded real pair file with pair.reserve.swap_guard_mib (%d rows)", nloaded);

    // Case 1: Reproduces fin-r18k dyn N 2->1 under INK-POOL (2 MiB chunks, swap trace OFF):
    //   v_clean = 434 MiB, free = 189.9 MiB (runtime held = 244.1 MiB >= reserve 136 MiB),
    //   150 demoted 2 MiB chunks. Without g_swap_b enforced when ink_trace::swap() == false,
    //   rem = 0 -> plan_reserve_fall tries 94 chunks -> drains free VRAM to 3.9 MiB -> OOM.
    //   With g_swap_b = pair.reserve.swap_guard_mib (16 MiB), rem = 16 MiB -> promotes 86 chunks,
    //   stopping cleanly at 17.9 MiB >= 16.0 MiB with 0 OOMs.
    {
        ink_trace::g_swap_on = false;
        int64_t free_b = static_cast<int64_t>(std::llround(189.9 * static_cast<double>(MiB)));
        int demoted = 150;
        int oom_count = 0;

        auto make_rs = [&](int64_t rb, int64_t, int qd) {
            one_plan::ReserveState rs;
            rs.v_clean_b = 434LL * MiB;
            rs.free_b = free_b;
            rs.reserve_b = rb;
            rs.queue_depth = qd;
            rs.slabs = make_pool_chunks(2993, demoted, 2LL * MiB);
            fill_g_swap_from_real_slice(rs, &facts);
            return rs;
        };

        const one_plan::ReserveState rs0 = make_rs(136LL * MiB, 0, 0);
        const int64_t rem0 = one_plan::reserve_rem_b(rs0, rs0.v_clean_b, rs0.free_b);
        CHECK(rs0.g_swap_b == 16LL * MiB, "dyn (swap OFF): g_swap_b comes from pair.reserve.swap_guard_mib (%lld MiB)",
              static_cast<long long>(rs0.g_swap_b / MiB));
        CHECK(rem0 == 16LL * MiB, "dyn N 2->1 (held 244 >= 136): rem is 16 MiB, not 0 (%lld MiB)",
              static_cast<long long>(rem0 / MiB));

        strata::one::mover::FallState fs;
        fs.res_ready = true;
        fs.active_ok = true;
        fs.dyn = true;
        fs.res_n_last = 2;
        fs.hiwater = 9942;
        fs.base = 18176;
        fs.reserve_b = 136LL * MiB;
        fs.reserve_after_b = 96LL * MiB;

        strata::one::mover::FallCallbacks cb;
        cb.build_state = make_rs;
        cb.vfree_mib = [&]() { return static_cast<double>(free_b) / static_cast<double>(MiB); };
        cb.n_slabs = [&]() { return 2993; };
        cb.slab_demoted = [&](int oi) { return oi >= 0 && oi < demoted; };
        cb.promote_slab = [&](int) {
            if (free_b < 2LL * MiB + 2LL * MiB) {   // CUDA card floor check: < 4 MiB fails cuMemCreate like dyn/dyn.err
                ++oom_count;
                return false;
            }
            free_b -= 2LL * MiB;
            --demoted;
            return true;
        };

        const strata::one::mover::FallResult fr = strata::one::mover::on_session_close_reserve(fs, cb, 2, 1, 9942, 0);
        const double final_free_mib = static_cast<double>(free_b) / static_cast<double>(MiB);
        CHECK(oom_count == 0, "dyn N 2->1 promote triggers 0 CUDA OOM failures (got %d)", oom_count);
        CHECK(final_free_mib >= 16.0, "dyn N 2->1 keeps free VRAM >= 16.0 MiB guard (got %.1f MiB)", final_free_mib);
        CHECK(fr.done == 86 && demoted == 64, "dyn N 2->1 promotes 86 x 2 MiB chunks and stops cleanly (%d done, %d left)",
              fr.done, demoted);
    }

    // Case 2: Swap trace ON produces identical 16 MiB g_swap_b; held < reserve still uses (reserve - held).
    {
        ink_trace::g_swap_on = true;
        one_plan::ReserveState rs_swap;
        rs_swap.v_clean_b = 434LL * MiB;
        rs_swap.free_b = 189LL * MiB;
        rs_swap.reserve_b = 136LL * MiB;
        fill_g_swap_from_real_slice(rs_swap, &facts);
        CHECK(rs_swap.g_swap_b == 16LL * MiB, "swap ON: g_swap_b is 16 MiB");

        ink_trace::g_swap_on = false;
        one_plan::ReserveState rs_light;
        rs_light.v_clean_b = 370LL * MiB;
        rs_light.free_b = 360LL * MiB;
        rs_light.reserve_b = 136LL * MiB;
        fill_g_swap_from_real_slice(rs_light, &facts);
        const int64_t rem_light = one_plan::reserve_rem_b(rs_light, rs_light.v_clean_b, rs_light.free_b);
        CHECK(rem_light == 126LL * MiB, "held (10 MiB) < reserve (136 MiB): rem stays 126 MiB (swap guard does not inflate)");
    }

    // Case 3: plan_reserve_rise with held >= reserve keeps free VRAM >= step_inc + 16 MiB (swap guard).
    {
        ink_trace::g_swap_on = false;
        one_plan::ReserveState rs_rise;
        rs_rise.v_clean_b = 400LL * MiB;
        rs_rise.free_b = 10LL * MiB;
        rs_rise.reserve_b = 136LL * MiB;
        rs_rise.step_inc_b = 0;
        rs_rise.slabs = make_pool_chunks(10, 0, 2LL * MiB);
        fill_g_swap_from_real_slice(rs_rise, &facts);
        const one_plan::ReserveOut ro = one_plan::plan_reserve_rise(rs_rise);
        CHECK(ro.n_demote == 3 && !ro.short_, "rise with free=10 MiB demotes 3 x 2 MiB chunks to reach 16 MiB guard (got %d)", ro.n_demote);
    }

    strata_oc_facts_free(&facts);
    if (g_fails == 0) {
        std::printf("PASS G2-HOOKS-FIX\n");
        return 0;
    }
    return 1;
}
EOF

nice -n 19 g++ -std=c++17 -Wall -Wextra -Werror -I "$T" -I "$C" -I "$E/include" -I "$E/src" "$T/g2_hooks_fix_test.cpp" -o "$T/g2_hooks_fix_test" || fail "compile failed"
nice -n 19 "$T/g2_hooks_fix_test" "$PAIR"
