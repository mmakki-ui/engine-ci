#!/bin/bash
# INK-FIX.sh - unit FIX-INK (17 Dec 2026). ASD-STE100. Needs g++ and python3 only (no CUDA, no card, no box). Prints PASS INK-FIX and exits 0.
# Tests the real code extracted from engine/src/inkling2/cuda/ink_kv_ops.cuh, engine/src/inkling2/cuda/ink_runner.cuh,
# and the real Inkling2 pair file engine/data/one/pair-msi-stealth16-a1vig-ink.txt:
#   A  PREFAULT-ink fault 2: InkKvOps::start() + init_mover() must set e2_bind_.max_ctx = r.max_ctx (not 0) for both active (state 2)
#      and standby (state 1, pfdet D1_STANDBY) paths, and keep e2_bind_.st = cst in active mode and refresh e2_bind_.max_ctx on demote/promote.
#   B  PREFAULT-ink non-fault defect: e2_load_layout() in ink_runner.cuh must push expert keys (k), not directory indices (key_di[k]),
#      into pack_key_order so VmmPool::heat().init() assigns higher prior to hotter expert keys when key_di is not identity.
#      The core pool ends at the last body. The local pool includes its alignment padding.
#   C  LENS-DEFAULTDIFF / AB.3: pair-msi-stealth16-a1vig-ink.txt keeps pair.draft.forest 0 and pair.park.ram_mib 0,
#      ParkStore::start() returns false when STRATA_ONE_PFX_DISK is unset, and one_pxc::on() returns false when STRATA_ONE_PXCW is unset.
set -u
D=$(cd "$(dirname "$0")" && pwd)
E=$(cd "$D/../../.." && pwd)
C="$E/src/one/core"
P="$E/src/one/opt"
SCRATCH="${INK_FIX_TMP:-$HOME}"
T=$(mktemp -d "$SCRATCH/.ink-fix.XXXXXX")
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL INK-FIX: $*"; exit 1; }

KVOPS="$E/src/inkling2/cuda/ink_kv_ops.cuh"
RUNNER="$E/src/inkling2/cuda/ink_runner.cuh"
PAIR="$E/data/one/pair-msi-stealth16-a1vig-ink.txt"
[ -f "$KVOPS" ]  || fail "missing $KVOPS"
[ -f "$RUNNER" ] || fail "missing $RUNNER"
[ -f "$PAIR" ]   || fail "missing $PAIR"

# Extract exact real code slices from ink_kv_ops.cuh and ink_runner.cuh so this test executes the real source lines.
python3 -I -B - "$KVOPS" "$RUNNER" "$T/kvops_slice.inc" "$T/runner_slice.inc" "$T/runner_total.inc" <<'PY' || fail "source slice extract failed"
import sys

kv_src = open(sys.argv[1], encoding="utf-8").read().splitlines()
run_src = open(sys.argv[2], encoding="utf-8").read().splitlines()

def extract_block(lines, start_marker, end_marker):
    i0 = next((i for i, l in enumerate(lines) if start_marker in l), None)
    if i0 is None:
        raise RuntimeError(f"start marker not found: {start_marker}")
    i1 = next((i for i in range(i0 + 1, len(lines)) if end_marker in lines[i]), None)
    if i1 is None:
        raise RuntimeError(f"end marker not found: {end_marker}")
    return lines[i0:i1 + 1]

# 1. Extract init_mover() body verbatim from ink_kv_ops.cuh
im_lines = extract_block(kv_src, "void init_mover() {", "e2_bind_.bind_into(mover_);")
# Include closing brace of init_mover()
i_im_start = kv_src.index(im_lines[0])
i_im_end = i_im_start + len(im_lines)
while i_im_end < len(kv_src) and kv_src[i_im_end].strip() != "}":
    i_im_end += 1
init_mover_fn = "\n".join(kv_src[i_im_start:i_im_end + 1])

# 2. Extract the active post-activate block in start() from "state = 2;" to "std::fprintf(stderr,"
i_s2 = next(i for i, l in enumerate(kv_src) if l.strip() == "state = 2;")
i_fp = next(i for i in range(i_s2 + 1, len(kv_src)) if "std::fprintf(stderr," in kv_src[i])
start_active_lines = "\n".join(kv_src[i_s2:i_fp])

# 3. Extract the e2_bind_ refresh lines from demote_chunks, promote_chunks, promote_within_budget
def extract_bind_updates(fn_sig):
    i0 = next(i for i, l in enumerate(kv_src) if fn_sig in l)
    out = []
    for j in range(i0, min(len(kv_src), i0 + 30)):
        if "e2_bind_." in kv_src[j]:
            out.append(kv_src[j])
    return "\n".join(out)

dem_upd = extract_bind_updates("int demote_chunks(")
prom_upd = extract_bind_updates("int promote_chunks(")
pwb_upd = extract_bind_updates("int promote_within_budget(")

# Check start() call order relative to activate(why)
i_start = next(i for i, l in enumerate(kv_src) if l.strip() == "void start() {")
i_act = next(i for i in range(i_start, i_start + 15) if "if (!activate(why))" in kv_src[i])
init_before_activate = any("init_mover();" in kv_src[j] for j in range(i_start, i_act))

with open(sys.argv[3], "w", encoding="utf-8") as f:
    f.write(f"static constexpr bool kInitBeforeActivate = {'true' if init_before_activate else 'false'};\n")
    f.write("struct KvOpsHarness {\n")
    f.write("    struct Model { bool e2_tier1 = true; } m;\n")
    f.write("    struct Runner { int max_ctx = 0; void* st = (void*)0x2000; } r;\n")
    f.write("    struct Bind {\n")
    f.write("        Model* m = nullptr;\n")
    f.write("        int evict_tier = 1;\n")
    f.write("        int max_ctx = 0;\n")
    f.write("        void* st = nullptr;\n")
    f.write("        std::function<void()> sync_fn;\n")
    f.write("        std::function<bool(int)> pxc_fn;\n")
    f.write("        std::function<void()> clear_graphs_fn;\n")
    f.write("        void bind_into(bool& mv) { mv = true; }\n")
    f.write("    } e2_bind_{};\n")
    f.write("    bool mover_ = false;\n")
    f.write("    int state = 0;\n")
    f.write("    int tier = 2;\n")
    f.write("    int max_ctx = 0;\n")
    f.write("    void* cst = nullptr;\n")
    f.write("    void sync_all() {}\n")
    f.write("    bool pxc_upload(int) { return false; }\n")
    f.write("    void clear_graphs() {}\n")
    f.write(init_mover_fn + "\n")
    f.write("    void run_start(bool act_ok) {\n")
    f.write("        if (kInitBeforeActivate) init_mover();\n")
    f.write("        if (!act_ok) {\n")
    f.write("            state = 1;\n")
    f.write("            tier = 1;\n")
    f.write("            e2_bind_.evict_tier = tier;\n")
    f.write("            return;\n")
    f.write("        }\n")
    f.write("        max_ctx = r.max_ctx;\n")
    f.write("        cst = (void*)0x1234;\n")
    f.write("        if (!kInitBeforeActivate) init_mover();\n")
    f.write(start_active_lines + "\n")
    f.write("    }\n")
    f.write("    void refresh_demote() {\n" + dem_upd + "\n    }\n")
    f.write("    void refresh_promote() {\n" + prom_upd + "\n    }\n")
    f.write("    void refresh_pwb() {\n" + pwb_upd + "\n    }\n")
    f.write("};\n")

# 4. Keep the runner's total helper at file scope and its alignment lambda with the packing loops.
helper = extract_block(run_src, "static uint64_t e2_core_total_bytes(", "    }")
helper.insert(0, run_src[run_src.index(helper[0]) - 1])  # template declaration
with open(sys.argv[5], "w", encoding="utf-8") as f:
    f.write("\n".join(helper) + "\n")

align = next(l for l in run_src if "auto al = " in l and "one_plan::kBodyAlign" in l)
i_r0 = next(i for i, l in enumerate(run_src) if "std::vector<strata::one::PoolSlot> pack_slots;" in l)
i_r1 = next(i for i in range(i_r0, i_r0 + 50) if "const uint64_t total_b =" in run_src[i])
runner_loop = "\n".join(run_src[i_r0:i_r1 + 1])

with open(sys.argv[4], "w", encoding="utf-8") as f:
    f.write(align + "\n")
    f.write(runner_loop + "\n")
PY

cat > "$T/ink_fix_test.cpp" <<'CPP'
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "one/core/one_calib.hpp"
#include "one/core/one_park.hpp"
#include "one/core/one_place.hpp"
#include "one/core/one_vmm_pool.hpp"
#include "one/opt/one_pxc.hpp"
#include "inkling2/ink_one_rows.hpp"
#include "inkling2/ink_pool_adapter.hpp"

#define INK_CK(x) (void)(x)
static int cudaStreamSynchronize(void*) { return 0; }

#include "kvops_slice.inc"
#include "runner_total.inc"

static int g_fails = 0;
#define CHK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL INK-FIX:%d: %s\n", __LINE__, (msg)); ++g_fails; } \
    else { std::fprintf(stdout, "ok   %s\n", (msg)); } \
} while (0)

struct FakeDirEnt {
    uint32_t body_bytes = 256;
    uint8_t gu_code_id = 1;
    uint8_t dn_code_id = 1;
};

int main(int argc, char** argv) {
    const char* pair_path = (argc > 1) ? argv[1] : "";

    // ---- Case A: PREFAULT-ink fault 2 (InkKvOps::start / init_mover / e2_bind_.max_ctx) ----
    {
        KvOpsHarness h;
        h.r.max_ctx = 65536;
        h.run_start(true);
        CHK(h.mover_, "Case A1: active start binds mover_");
        CHK(h.e2_bind_.max_ctx == 65536, "Case A1: active start sets e2_bind_.max_ctx == r.max_ctx (65536, not 0)");
        CHK(h.e2_bind_.st == (void*)0x1234, "Case A1: active start sets e2_bind_.st == cst");

        KvOpsHarness sb;
        sb.r.max_ctx = 32768;
        sb.run_start(false);
        CHK(sb.mover_, "Case A2: standby start (pfdet D1_STANDBY) still binds mover_");
        CHK(sb.e2_bind_.max_ctx == 32768, "Case A2: standby start sets e2_bind_.max_ctx == r.max_ctx (32768, not 0)");

        h.e2_bind_.max_ctx = 0;
        h.refresh_demote();
        CHK(h.e2_bind_.max_ctx == 65536, "Case A3: demote_chunks refreshes e2_bind_.max_ctx");
        h.e2_bind_.max_ctx = 0;
        h.refresh_promote();
        CHK(h.e2_bind_.max_ctx == 65536, "Case A4: promote_chunks refreshes e2_bind_.max_ctx");
        h.e2_bind_.max_ctx = 0;
        h.refresh_pwb();
        CHK(h.e2_bind_.max_ctx == 65536, "Case A5: promote_within_budget refreshes e2_bind_.max_ctx");
    }

    // ---- Case B: PREFAULT-ink non-fault defect (ink_runner.cuh pack_key_order uses expert keys k, not key_di[k]) ----
    for (bool e2_core_pool : {false, true}) {
        const int n_phys = 2, NE = 4, n_total = 8;
        const uint64_t gran = one_plan::kBodyAlign;
        std::vector<FakeDirEnt> dir((size_t)n_total);
        // Reversed directory layout: key_di[k] = (n_total - 1) - k (non-identity mapping)
        std::vector<int> key_di((size_t)n_total);
        for (int k = 0; k < n_total; ++k) key_di[(size_t)k] = (n_total - 1) - k;
        // Hot keys: 0, 1. Cold keys (coldest-first in e2_order): 7, 6, 5, 4, 3, 2.
        std::vector<int> e2_order = {7, 6, 5, 4, 3, 2};
        const int e2_host_n = (int)e2_order.size();
        std::vector<uint8_t> in_host((size_t)n_total, 0);
        for (int k : e2_order) in_host[(size_t)k] = 1;
        size_t core_b = 0;

#include "runner_slice.inc"
        // Each body occupies one alignment unit. Only the local pool pads the last one.
        if (e2_core_pool)
            CHK(total_b == (n_total - 1) * gran + dir[0].body_bytes, "Case B4: core pool ends at the last body");
        else
            CHK(total_b == n_total * gran, "Case B5: local pool includes the last body's padding");

        CHK((int)pack_key_order.size() == n_total && (int)pack_slots.size() == n_total,
            "Case B1: pack_key_order and pack_slots have n_total entries");
        bool keys_match = true;
        for (int i = 0; i < n_total; ++i) {
            if ((int)pack_key_order[(size_t)i] != pack_slots[(size_t)i].key) keys_match = false;
        }
        CHK(keys_match, "Case B2: pack_key_order[i] equals pack_slots[i].key (expert key, not directory index)");

        strata::one::ExpertHeat heat;
        heat.init(strata::ink::poolad::heat_layout(n_phys, NE, 0, 0, 1, 2), pack_key_order);
        CHK(heat.score(0) > heat.score(7),
            "Case B3: ExpertHeat assigns higher prior score to hot key 0 than coldest key 7");
    }

    // ---- Case C: LENS-DEFAULTDIFF / AB.3 Inkling2 pair rows & default-OFF guards ----
    {
        strata_one_facts rf;
        std::memset(&rf, 0, sizeof rf);
        CHK(strata_one_load_kv(&rf, pair_path, "") > 0, "Case C1: load real pair-msi-stealth16-a1vig-ink.txt");
        CHK(ink_one_rows::load(&rf, stderr), "Case C2: ink_one_rows::load accepts all 93 rows");
        const double forest = strata_one_fact_num(&rf, "pair.draft.forest", -1.0);
        const double park_cap = strata_one_fact_num(&rf, "pair.park.cap_mib", -1.0);
        const double park_ram = strata_one_fact_num(&rf, "pair.park.ram_mib", -1.0);
        const double park_min = strata_one_fact_num(&rf, "pair.park.min_tokens", -1.0);
        strata_one_facts_free(&rf);
        CHK(forest == 0.0, "Case C3: pair.draft.forest is 0 (unchanged from b78ddc4e)");
        CHK(park_ram == 0.0 && park_cap == 8192.0 && park_min == 512.0,
            "Case C4: pair.park rows match CARRIED defaults (ram_mib=0, cap_mib=8192, min_tokens=512)");

        unsetenv("STRATA_ONE_PFX_DISK");
        strata::one::serve::ParkStore ps;
        strata::one::serve::ParkPort pp{};
        pp.can_park = []() { return true; };
        strata::one::serve::ParkConfig pcfg;
        const char* pdir = strata_one_env("STRATA_ONE_PFX_DISK");
        pcfg.dir = pdir ? pdir : "";
        pcfg.cap_default = (int64_t)(park_cap * 1048576.0);
        pcfg.ram_bytes = (int64_t)(park_ram * 1048576.0);
        pcfg.min_tokens = (int)park_min;
        const bool started = ps.start(pp, pcfg, nullptr, nullptr);
        CHK(!started, "Case C5: ParkStore::start returns false when STRATA_ONE_PFX_DISK is unset (L-OFF-04 OFF by default)");

        unsetenv("STRATA_ONE_PXCW");
        CHK(!::one_pxc::on(), "Case C6: one_pxc::on() is false when STRATA_ONE_PXCW is unset (L-OFF-03 OFF by default)");
    }

    if (g_fails == 0) {
        std::printf("PASS INK-FIX\n");
        return 0;
    }
    std::printf("FAIL INK-FIX: %d fault(s)\n", g_fails);
    return 1;
}
CPP

nice -n 19 g++ -std=c++17 -Wall -Wextra -Werror \
    -I "$T" -I "$E/src" -I "$E/src/inkling2" -I "$C" -I "$P" -I "$E/include" -I "$D/../stub" \
    "$T/ink_fix_test.cpp" -o "$T/ink_fix_test" || fail "compile failed"
nice -n 19 "$T/ink_fix_test" "$PAIR"
