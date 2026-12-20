#!/bin/bash
# run_host_tests.sh - host tests of the one core (AL2: al2_alias_test; R1F: r1f_readers_test, r1f_ds4_hub_test; A3: one_graph_host; L1: wave_test, params_sw_test, l1_fixes_test, lint_rules_test; DSP: dsp_lane_data_test; H7: h7_drafter_record_test, h7_reserve_test, h7_pk1_test, h7_skva_test, h7_alias_names_test, h7_ds_sizes_test, h7_ds_aot_publish_test). ASD-STE100.
# U-B3c-1 adds qwen4_picks_test (the pick recorder of the experts; the T record writer and its tests left with unit Q-REMOVE).
# U-B3b-6 adds qwen4_batch_ops_test (the PLE rows and BatchOps of one trunk pass; the scheduler and server cases left with unit Q-REMOVE).
# U-B3b-5 adds qwen4_mtp_drafter_test (the live MTP depth, the MTP block binding and segment order, the KV format table).
# U-B3b-4 adds qwen4_indexer_hc_test (trunk CPU references, B0-26 MEM, GDN chunks) and, in fix turn 1, qwen4_trunk_hooks_test (hook bodies, layer binding, lm_head).
# Q-REMOVE adds e4/Q-REMOVE.sh (strata-qwen4 = the one main with the Qwen4 family; no old body in src/qwen4).
# Q4-ONE-RUN adds e4/Q-GEOM.sh (strata-qwen4 is configured for the geometry q4_lite; open_weights refuses a build of another shape). It needs cmake.
# Q4-ONE-RUN adds e4/Q-POS.sh (the sparse attention step gives the indexer the position of cell 0).
# Q4-OUTPUT adds e4/Q-GATE.sh (the GDN step of the Qwen4 trunk gates its output with sigmoid(z), not SiLU(z)).
# U-B3a-5 adds swap_pin_unset_time_test (B0-28) and read_split_via_test (E4); u8d2_family_test uses mkstemp under its tmp dir (B0-65).
# E2 adds the host tests of the one engine units (engine/tests/one/e2/*.sh, MAIN.sh = the one main with the test family) and the lint of the core.
# Run from any folder in WSL or Linux. Needs g++ and python3, and cmake for e4/Q-GEOM.sh (no CUDA): a stub header stands in for cuda_runtime.h.
set -e
D=$(cd -P -- "$(dirname "$0")" && pwd -P)
S=$(cd -P -- "$D/../../.." && pwd -P)
# Offline serve checks need x86_64 Linux, bwrap user/network namespaces, system
# Python 3.14 + Jinja2, Node and the pinned regex wheel in TESTSTALE_DEPS.
# WEBTEST_MODULES contains chrome-linux64, node_modules/puppeteer-core,
# package-lock.json and libs/usr/lib/x86_64-linux-gnu. teststale.py checks hashes.
export CUDA_INC="${CUDA_INC:-/usr/local/cuda-13.0/include}"
teststale_deps="${TESTSTALE_DEPS:-$HOME/suite/battery-deps}"
teststale_browser="${WEBTEST_MODULES:-$HOME/or-work/astra-ci-19dec/browser}"
export TESTSTALE_DEPS="$teststale_deps" WEBTEST_MODULES="$teststale_browser"
for tool in /usr/bin/bwrap /usr/bin/python3.14 "$teststale_browser/chrome-linux64/chrome"; do
    test -x "$tool" || { echo "Missing TESTSTALE executable: $tool" >&2; exit 1; }
done
if [ -x "$HOME/.local/node/bin/node" ]; then export PATH="$HOME/.local/node/bin:$PATH"; fi
command -v node >/dev/null || { echo "Missing TESTSTALE executable: node" >&2; exit 1; }
test -d "$teststale_deps" || { echo "Missing regex wheel directory: $teststale_deps" >&2; exit 1; }
python3 -IB "$D/teststale.py" --preflight "$teststale_deps" "$teststale_browser"
C=$D/../../src/one/core
P=$D/../../src/one/opt
# Several isolated registrations use O as their HOME and refuse /tmp.
scratch_root=$(cd -P -- "${HOME:?}" && pwd -P)
case "$scratch_root" in
    /tmp|/tmp/*) echo "INCOMPLETE need a private home outside /tmp" >&2; exit 2 ;;
esac
O=$(mktemp -d "$scratch_root/one_host_tests.XXXXXXXX")
trap 'rm -rf "$O"' EXIT
# Keep evidence apart from disposable binaries. Never reuse a previous run.
R=$(mktemp -d "$scratch_root/one_host_receipts.XXXXXXXX")
echo "Host evidence $R"
battery() { python3 -IB "$D/battery/manifest.py" "$1" "$R" "${@:2}"; }
host() {
    # host_units_test checks its own literal registration. Request IDs at dispatch.
    if [[ $1 == engine/tests/one/host_units_test.py ]]; then set -- "$@" -v; fi
    battery run "$@"
}
battery begin "$O"
F="-std=c++17 -Wall -Wextra -Werror -pthread"
sed -n '/^bool one_token_self_commit()/,/^}/p' "$S/engine/src/core/verify.cpp" > "$O/verify_tok_body.inc"
pids=""
run_bg() { "$@" & pids="$pids $!"; }
run_bg host engine/src/one/core/one_params.hpp c-syntax gcc -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror -Wc++-compat -fsyntax-only -I "$C" -x c "$S/engine/src/one/core/one_params.hpp"
run_bg battery build engine/tests/one/one_graph_host_test.cpp one_graph_host_test
run_bg battery build engine/tests/one/env_only_test.cpp env_only_test
run_bg g++ $F -I "$D/../../src" "$D/wave_test.cpp" -o "$O/wave_test"
run_bg g++ $F -I "$S/engine/src" -I "$C" "$D/params_sw_test.cpp" -o "$O/params_sw_test"
run_bg battery build engine/tests/one/l1_fixes_test.cpp l1_fixes_prod
run_bg battery build engine/tests/one/l1_fixes_test.cpp l1_fixes_tb
run_bg battery build engine/tests/one/u8d2_family_test.cpp u8d2_family_test
run_bg g++ -O2 $F -I "$D/swapstub" -I "$S/engine/src" -I "$C" -I "$P" "$D/swap_pin_unset_time_test.cpp" -o "$O/swap_pin_unset_time_test"   # U-B3a-5: B0-28 the unset switch costs the parent wall time (64 MB; needs -O2)
run_bg g++ $F -I "$S/engine/src" -I "$C" -I "$P" "$D/read_split_via_test.cpp" -o "$O/read_split_via_test"   # U-B3a-5: E4 pair_lane STATE has via=one
run_bg g++ $F -I "$S/engine/src" -I "$C" "$D/state_groups_e4_test.cpp" -o "$O/state_groups_e4_test"   # U-B3a-2: the STATE groups (via=one); the tree argument is "" here, CTest runs retire and dup
run_bg battery build engine/tests/one/huge_reason_test.cpp huge_reason_test
run_bg g++ $F -DSTRATA_ONE_AOT=1 -I "$D/b3a3aot" -I "$S/engine/src" -I "$C" "$D/oldname_factfault_cs3_test.cpp" -o "$O/oldname_factfault_cs3_test"   # U-B3a-3: B0-12 old-name build row, B0-13 @fact fault, CS3 profile split (synthetic build rows in b3a3aot)
run_bg g++ $F -I "$S/engine/src" -I "$S/engine/src/inkling2" -I "$C" -I "$S/engine/include" -I "$D/stub" "$D/dyn_reserve_test.cpp" -o "$O/dyn_reserve_test"   # U-B3a-4: B0-59 dynamic card reserve + live re-plan
run_bg g++ $F -I "$S/engine/src" -I "$C" "$D/e2_work_test.cpp" -o "$O/e2_work_test"   # U-B3a-4e: N of the live reserve rule = the sessions in work (host tracker + hook call list)
run_bg g++ $F -I "$S/engine/src" -I "$S/engine/src/inkling2" -I "$C" -I "$S/engine/include" -I "$D/stub" "$D/ink_mover_port_test.cpp" -o "$O/ink_mover_port_test"   # INK-MOVER-CORE gap 2: Inkling2 experts port + promote_to_budget
run_bg g++ $F -I "$S/engine/src" -I "$C" -I "$S/engine/include" "$D/ink_main_pool_test.cpp" -o "$O/ink_main_pool_test"   # INK-MOVER-CORE gap 4: core WorkTracker, pair.pool.slots_max, one_main pool ownership
run_bg g++ $F -I "$S/engine/src" -I "$S/engine/src/inkling2" -I "$C" -I "$S/engine/include" -I "$D/stub" "$D/ink_kv_ops_test.cpp" -o "$O/ink_kv_ops_test"   # INK-MOVER-CORE gap 5: core kv_ops hook, one_kv.hpp boundary plan, E5-R3-INK-029 retire
run_bg g++ $F -I "$S/engine/src" -I "$S/engine/include" -I "$C" "$D/reserve_fall_order_test.cpp" -o "$O/reserve_fall_order_test"   # U-B3a-4h changes 1 to 4: behavior + source order of the fall path in core/one_mover.hpp
run_bg g++ $F -I "$S/engine/src" -I "$C" "$D/snap_two_tu_test.cpp" "$D/snap_two_tu_unit2.cpp" -o "$O/snap_two_tu_test"   # U-B3a-4c: TWO translation units, the real data files, STRICT=1 LANE=auto (gate run 3 fault)
run_bg g++ $F -I "$S/engine/src" -I "$C" "$D/request_end_state_test.cpp" -o "$O/request_end_state_test"   # U-B3a-2c: the STATE line again at each request end (place and stage)
run_bg battery build engine/tests/one/r1f_readers_test.cpp r1f_readers_test
run_bg battery build engine/tests/one/r1f_ds4_hub_test.cpp r1f_ds4_hub_test
run_bg g++ $F -I "$S/engine/src" "$D/al2_alias_test.cpp" -o "$O/al2_alias_test"
run_bg g++ $F -I "$S/engine/src" -I "$S/engine/src/inkling2" -I "$C" -I "$S/engine/include" -I "$D/stub" "$D/h7_alias_names_test.cpp" -o "$O/h7_alias_names_test"
run_bg g++ $F -I "$S/engine/src" -I "$C" "$D/dsp_lane_data_test.cpp" -o "$O/dsp_lane_data_test"
run_bg g++ $F -I "$S/engine/src" -I "$C" -I "$S/engine/include" "$D/rowguard_test.cpp" -o "$O/rowguard_test"   # ROWGUARD (ranks 16, 22, 25, 28, 39): a missing row is a loud line
run_bg battery build engine/tests/one/h7_drafter_record_test.cpp h7_drafter_record_test
run_bg battery build engine/tests/one/h7_reserve_test.cpp h7_reserve_test
run_bg battery build engine/tests/one/h7_pk1_test.cpp h7_pk1_test
run_bg g++ $F -I "$S/engine/src" -I "$S/engine/src/inkling2" -I "$C" -I "$S/engine/include" -I "$D/stub" "$D/h7_skva_test.cpp" -o "$O/h7_skva_test"
mkdir -p "$O/h7s"
python3 -I -B "$S/tools/one/one_gen.py" sizes --layout "$S/engine/data/one/gen/ds.layout.json" --model-facts "$S/engine/data/one/gen/ds.model-facts.txt" --out "$O/h7s/ds4_sizes.gen.h" > /dev/null
run_bg battery build engine/tests/one/h7_ds_sizes_test.cpp h7_ds_sizes_test
run_bg battery build engine/tests/one/h7_ds_aot_publish_test.cpp h7_ds_aot_test
run_bg battery build engine/tests/one/h7_ds_aot_publish_test.cpp h7_ds_noaot_test
run_bg battery build engine/tests/one/qwen4_indexer_hc_test.cpp qwen4_indexer_hc_test
run_bg battery build engine/tests/one/qwen4_trunk_hooks_test.cpp qwen4_trunk_hooks_test
run_bg battery build engine/tests/one/qwen4_mtp_drafter_test.cpp qwen4_mtp_drafter_test
run_bg battery build engine/tests/one/qwen4_batch_ops_test.cpp qwen4_batch_ops_test
run_bg battery build engine/tests/one/qwen4_picks_test.cpp qwen4_picks_test
# E2 (the one engine units, 10 Dec 2026): each unit has its own host test engine/tests/one/e2/<unit>.sh that ends with the line PASS <unit>. MAIN.sh builds one_main.cpp with the test family.
# Each script runs in the background with its own scratch folder; its output stays in the folder and is printed when the script fails.
run_e2() {
    local unit=$1
    shift
    host "engine/tests/one/e2/$unit.sh" full bash "$D/e2/$unit.sh" "$@"
}
for u in PORT PROTO SAMPLE SAMPLEORD CHAIN FMT MEM ADMIT ADMIT-PAGED MOVER S1 S2 S3 KEEP MAIN TRACE PORT-KV PORT-EXP TQ-HOLD SWAP-CORE SWAP-MAIN SETTLE Q4CHAIN INKMISC; do run_bg run_e2 "$u"; done
run_bg run_e2 ADAPT-2X2 --strict
run_bg run_e2 "SWAP-INK"   # HS-3: Inkling2 in the generic swap (one_pxc.cuh release with the counting stub, the seam and wrap with the real one main, the stop-id rows, the source rules)
run_bg run_e2 "SWAP-DS4"   # HS-4 + SCOPE-FIX: DeepSeek in the generic swap (retired CASE SCOPE)
for p in $pids; do wait "$p"; done
host engine/tests/one/one_graph_host_test.cpp one_graph_host_test "$O/one_graph_host_test"
host engine/tests/one/env_only_test.cpp env_only_test "$O/env_only_test"
host engine/tests/one/r1f_readers_test.cpp r1f_readers_test "$O/r1f_readers_test"
host engine/tests/one/r1f_ds4_hub_test.cpp r1f_ds4_hub_test "$O/r1f_ds4_hub_test"
host engine/tests/one/al2_alias_test.cpp al2_alias_test "$O/al2_alias_test" "$S/engine/data/one/one-alias.txt" "$O/al2"
host engine/tests/one/h7_alias_names_test.cpp h7_alias_names_test "$O/h7_alias_names_test" "$S/engine/data/one/one-alias.txt"
host engine/tests/one/wave_test.cpp wave_test "$O/wave_test"
host engine/tests/one/params_sw_test.cpp params_sw_test "$O/params_sw_test" "$O/psw"
host engine/tests/one/l1_fixes_test.cpp l1_fixes_prod "$O/l1_fixes_prod" "$O/l1p"
host engine/tests/one/l1_fixes_test.cpp l1_fixes_tb "$O/l1_fixes_tb" "$O/l1tb"
host engine/tests/one/u8d2_family_test.cpp u8d2_family_test "$O/u8d2_family_test" "$S/engine/data/one/one-profile.txt" "$O/u8d2"
host engine/tests/one/swap_pin_unset_time_test.cpp swap_pin_unset_time_test "$O/swap_pin_unset_time_test"
mkdir -p "$O/rsv"; host engine/tests/one/read_split_via_test.cpp read_split_via_test "$O/read_split_via_test" "$O/rsv"
mkdir -p "$O/e4tmp"; host engine/tests/one/state_groups_e4_test.cpp state_groups_e4_test "$O/state_groups_e4_test" "" "$O/e4tmp"
mkdir -- "$O/huge_reason_files"
TMPDIR="$O/huge_reason_files" host engine/tests/one/huge_reason_test.cpp huge_reason_test "$O/huge_reason_test" "$O/huge_reason_files"
mkdir -p "$O/b3a3tmp"; host engine/tests/one/oldname_factfault_cs3_test.cpp oldname_factfault_cs3_test "$O/oldname_factfault_cs3_test" "$S" "$O/b3a3tmp" "$D/b3a3aot/qwen4.model-facts.txt"
mkdir -p "$O/b3a4tmp"; host engine/tests/one/dyn_reserve_test.cpp dyn_reserve_test "$O/dyn_reserve_test" "$O/b3a4tmp" "$S" "$D/b3a3aot/qwen4.model-facts.txt"
host engine/tests/one/e2_work_test.cpp e2_work_test "$O/e2_work_test"
host engine/tests/one/ink_mover_port_test.cpp ink_mover_port_test "$O/ink_mover_port_test"
host engine/tests/one/ink_main_pool_test.cpp ink_main_pool_test "$O/ink_main_pool_test" "$S/engine/data/one/pair-msi-stealth16-a1vig-ink.txt" "$S/engine/src/one/one_main.cpp"
host engine/tests/one/ink_kv_ops_test.cpp ink_kv_ops_test "$O/ink_kv_ops_test" "$S"
host engine/tests/one/ds4_pc_floor.sh full bash "$D/ds4_pc_floor.sh" "$O/ds4floor"   # DS-SMOKE-DIAG: the PC data of record gives the owner floor
host engine/tests/one/reserve_fall_order_test.cpp reserve_fall_order_test "$O/reserve_fall_order_test" "$C/one_mover.hpp"
mkdir -p "$O/snaptu"; host engine/tests/one/snap_two_tu_test.cpp snap_two_tu_test "$O/snap_two_tu_test" "$S/engine/data/one/one-profile.txt" "$S/engine/data/one/gen/ink.model-facts.txt" "$S/engine/data/one/pair-msi-stealth16-a1vig-ink.txt" "$O/snaptu"
mkdir -p "$O/reend"; host engine/tests/one/request_end_state_test.cpp request_end_state_test "$O/request_end_state_test" "$O/reend" "$S/engine/src/dsv41/ds4_one_seam.hpp"
host engine/tests/one/dsp_lane_data_test.cpp dsp_lane_data_test "$O/dsp_lane_data_test" "$S/engine/data/one/one-profile.txt" "$S/engine/data/one/gen/ds.model-facts.txt" "$S/engine/data/one/pair-msi-stealth16-a1vig-ds.txt" "$S/engine/data/one/gen/ink.model-facts.txt" "$S/engine/data/one/pair-msi-stealth16-a1vig-ink.txt" "$O"
host engine/tests/one/dsp_pair_env_test.sh full bash "$D/dsp_pair_env_test.sh" "$O/dsp_pair_env"
host engine/tests/one/rowguard_test.cpp rowguard_test "$O/rowguard_test" "$S/engine/data/one" "$S/engine/src"   # ROWGUARD
mkdir -p "$O/h7dr"; host engine/tests/one/h7_drafter_record_test.cpp h7_drafter_record_test "$O/h7_drafter_record_test" "$O/h7dr"
host engine/tests/one/h7_reserve_test.cpp h7_reserve_test "$O/h7_reserve_test" "$O/h7res"
mkdir -p "$O/h7pk"; host engine/tests/one/h7_pk1_test.cpp h7_pk1_test "$O/h7_pk1_test" "$O/h7pk"
mkdir -p "$O/h7sk"; host engine/tests/one/h7_skva_test.cpp h7_skva_test "$O/h7_skva_test" "$S/engine/src/inkling2" "$S/engine/data/one/one-alias.txt" "$O/h7sk"
host engine/tests/one/h7_ds_sizes_test.cpp h7_ds_sizes_test "$O/h7_ds_sizes_test"
host engine/tests/one/h7_ds_aot_publish_test.cpp h7_ds_aot_test "$O/h7_ds_aot_test" "$S/engine/data/one/one-profile.txt" "$S/engine/data/one/pair-msi-stealth16-a1vig-ds.txt"
host engine/tests/one/h7_ds_aot_publish_test.cpp h7_ds_noaot_test "$O/h7_ds_noaot_test" "$S/engine/data/one/one-profile.txt" "$S/engine/data/one/pair-msi-stealth16-a1vig-ds.txt"
mkdir -p "$O/b3b4tmp"; host engine/tests/one/qwen4_indexer_hc_test.cpp qwen4_indexer_hc_test "$O/qwen4_indexer_hc_test" "$O/b3b4tmp"   # U-B3b-4
mkdir -p "$O/b3b4htmp"; host engine/tests/one/qwen4_trunk_hooks_test.cpp qwen4_trunk_hooks_test "$O/qwen4_trunk_hooks_test" "$O/b3b4htmp"   # U-B3b-4 fix turn 1
mkdir -p "$O/b3b5tmp"; host engine/tests/one/qwen4_mtp_drafter_test.cpp qwen4_mtp_drafter_test "$O/qwen4_mtp_drafter_test" "$O/b3b5tmp" "$S/engine/data/one/one-alias.txt" "$S/engine/data/one/one-profile.txt"   # U-B3b-5
host engine/tests/one/qwen4_batch_ops_test.cpp qwen4_batch_ops_test "$O/qwen4_batch_ops_test"   # U-B3b-6 (Q-REMOVE)
mkdir -p "$O/b3c1tmp"; host engine/tests/one/qwen4_picks_test.cpp qwen4_picks_test "$O/qwen4_picks_test" "$S" "$O/b3c1tmp"   # U-B3c-1 (Q-REMOVE; the test prints its own lines: run it by hand to read them)
host engine/tests/one/lint_rules_test.sh full bash "$D/lint_rules_test.sh"
host tools/one/clean_check.py lint-one python3 -I -B "$S/tools/one/clean_check.py" lint-one --root "$S/engine/src/one"   # E2: the lint of the core, opt and one_main.cpp (exit 0); U-ADAPT-LINT: the root was one/core, the policy rules need opt and one_main.cpp too
host engine/tests/one/e3/I-WRAP.sh full bash "$D/e3/I-WRAP.sh"   # E3/E4 unit
host engine/tests/one/e3/I-DSPARK.sh full bash "$D/e3/I-DSPARK.sh"   # E3/E4 unit
host engine/tests/one/e3/I-SEAM.sh full bash "$D/e3/I-SEAM.sh"   # E3/E4 unit (ILOOP U2)
host engine/tests/one/e3/I-LOOP.sh full bash "$D/e3/I-LOOP.sh"   # E3/E4 unit (ILOOP U4): the one loop in ink_main.cpp
host engine/tests/one/e4/Q-FAM.sh full bash "$D/e4/Q-FAM.sh"   # E3/E4 unit
host engine/tests/one/e4/Q-DATA.sh full bash "$D/e4/Q-DATA.sh"   # E3/E4 unit
host engine/tests/one/e4/TRACE-Q4.sh full bash "$D/e4/TRACE-Q4.sh"   # the trace feed of the Qwen4 family: launch count, host waits (RULING-TRACE-ONE 8.2)
host engine/tests/one/e4/stepgraph.sh full bash "$D/e4/stepgraph.sh"   # FIX-16B: the Qwen4 step graph through core/one_graph_cache.hpp (L7/L7b capture legality, replay, restage)
host engine/tests/one/e2/routedev.sh full bash "$D/e2/routedev.sh"   # FIX-16B: DEV-ROUTE (core/one_mover.hpp route_dev); switch off = the call log of one/int-17
host engine/tests/one/e4/Q-STEP.sh full bash "$D/e4/Q-STEP.sh"
host engine/tests/one/e4/Q4-SAVE.sh full bash "$D/e4/Q4-SAVE.sh"   # CFIX rank 4: the image save copies pooled rows on the family stream
host engine/tests/one/e5/KEEP-END-SKIP.sh full bash "$D/e5/KEEP-END-SKIP.sh"   # CFIX rank 5: pair.keep.ckpt_end_skip row
host engine/tests/one/e5/KEEP-IMAGE-USED.sh full bash "$D/e5/KEEP-IMAGE-USED.sh"   # Q4SAVE r2 minor 1: the core keeps only the used bytes of an image (family hook image_used)
host engine/tests/one/e4/Q-MEM.sh full bash "$D/e4/Q-MEM.sh"
host engine/tests/one/e4/Q-EXP.sh full bash "$D/e4/Q-EXP.sh"
host engine/tests/one/e4/Q-LANE-LOUD.sh full bash "$D/e4/Q-LANE-LOUD.sh"
host engine/tests/one/e4/Q-NCOLS.sh full bash "$D/e4/Q-NCOLS.sh"   # FIX-Q4T3: CudaTrunkOps::init asks native_q8_1_bytes for 1 .. MAX_NCOLS columns (fault of q4-t3, fin-r18h)
LANE_ROWS_MUTATE=1 host engine/tests/one/e4/LANE-ROWS.sh full bash "$D/e4/LANE-ROWS.sh"
host engine/tests/one/e2/NVCC-NAMED.sh full bash "$D/e2/NVCC-NAMED.sh"   # U-NVCC-NAME: no unnamed typedef struct or union is a template argument in code that nvcc compiles (nvcc 13.0 internal error, BOX-BUILD-17); python3 only, about 1 s
host engine/tests/one/e4/IO-MOVE.sh full bash "$D/e4/IO-MOVE.sh"   # IO-MOVE: the IO body in the core, equal transcripts old and new
host engine/tests/one/e4/TIER-STEP.sh full bash "$D/e4/TIER-STEP.sh"   # U1 TIER-STEP: the shared phases of the step (core/one_tier.hpp)
host engine/tests/one/e4/DS-HOLD.sh full bash "$D/e4/DS-HOLD.sh"   # U5a DS-HOLD: the DeepSeek CPU-lane hold calls the core HOLD and RELEASE
host engine/tests/one/e4/DS-FAULT.sh full bash "$D/e4/DS-FAULT.sh"   # U5c HOLD-FAULT: a lost read gives a request fault and no token (no process exit)
host engine/tests/one/e4/FLOW-LIFT.sh full bash "$D/e4/FLOW-LIFT.sh"   # U8 FLOW-LIFT: driver B of the tier lever in core/one_tier.hpp (the flow of the prompt read), replay of the read trace of record
host engine/tests/one/e4/INK-FLOW.sh full bash "$D/e4/INK-FLOW.sh"   # U9 INK-FLOW: Inkling2 calls the core for the prefill size rule, the 2 stage buffers, the chunk rule and the visit of the chunks (driver B, the slot form BUFFERS)
host engine/tests/one/e4/Q4-FLOW.sh full bash "$D/e4/Q4-FLOW.sh"   # U9 Q4-FLOW: the copy loop and the run loop of a Qwen4 wave are driver B of the core (the slot form BUFFERS, one chunk)
host engine/tests/one/e4/Q4HOT.sh full bash "$D/e4/Q4HOT.sh"   # Q4HOT (review ranks 19 and 35): FlowState::reset and park_auto_ram_mib; the scratch reuse is in Q4-FLOW case B
TMPDIR="$O" host engine/tests/one/e4/PARKCOPY.sh full bash "$D/e4/PARKCOPY.sh"
host engine/tests/one/e4/LANE-CFG.sh full bash "$D/e4/LANE-CFG.sh"   # U8 LANE-CFG: driver B of the tier lever in core/one_tier.hpp (the flow of the prompt read), replay of the read trace of record
host engine/tests/one/e4/Q-STORE.sh full bash "$D/e4/Q-STORE.sh"   # U4 Q-STORE: Qwen4 reads its cold experts from the core store (core/one_file_store.hpp) through the core step
host engine/tests/one/e4/SLOTS.sh full bash "$D/e4/SLOTS.sh"   # U2a SLOTS: the host jobs, the open-visit rule and the drop at a publish (opt/one_pxc.hpp, core/one_mover.hpp)
host engine/tests/one/e4/INK-REPEAT.sh full bash "$D/e4/INK-REPEAT.sh"   # U2a INK-REPEAT: the host jobs, the open-visit rule and the drop at a publish (opt/one_pxc.hpp, core/one_mover.hpp)
host engine/tests/one/e4/EXACT-LANE.sh full bash "$D/e4/EXACT-LANE.sh"   # U2a EXACT-LANE: the host jobs, the open-visit rule and the drop at a publish (opt/one_pxc.hpp, core/one_mover.hpp)
host engine/tests/one/e4/RATE.sh full bash "$D/e4/RATE.sh"   # U3 RATE: the start probe as a calibration job (core/one_rate.hpp)
host engine/tests/one/e5/D-FAM.sh full bash "$D/e5/D-FAM.sh"   # E5: the DeepSeek family port
host engine/tests/one/e5/LEND.sh full bash "$D/e5/LEND.sh"   # E5: the lend rows
host engine/tests/one/e5/CITES.sh full bash "$D/e5/CITES.sh"   # E5: verify pinned sources in the pair files and the huge-page note
host engine/tests/one/e5/INK-RES-ORDER.sh full bash "$D/e5/INK-RES-ORDER.sh"   # FIX-INK-RES-ORDER: reserve before the restore takes card memory
host engine/tests/one/e5/INK-RES-MEMO.sh full bash "$D/e5/INK-RES-MEMO.sh"   # FIX-INK-RESERVE-MEMO: one memo, one test for the step and restore reserve (review rank 15)
host engine/tests/one/e5/INK-IDLE-KEEP.sh full bash "$D/e5/INK-IDLE-KEEP.sh"   # review rank 17: the idle promote keeps the room of the next admit (row pair.pool.idle_keep_mib)
host engine/tests/one/e5/INK-POOL17.sh full bash "$D/e5/INK-POOL17.sh"   # INKPOOL17 (rank 17 round 3): core pool totals, hot staging by the pool floor, a lost pick is a fault, one owner of the idle promote, a refused promote is not a failed move
INK_FIX_TMP="$O" host engine/tests/one/e5/INK-FIX.sh full bash "$D/e5/INK-FIX.sh"
if [ -f "${CUDA_INC:-/usr/local/cuda-13.0/include}/cuda_runtime_api.h" ]; then   # D-LOOP needs the CUDA headers (declarations only, no card)
    host engine/tests/one/e5/MV-TRACE.sh full bash "$D/e5/MV-TRACE.sh"   # E5: the one trace of DeepSeek and Inkling2 (CUDA headers)
    host engine/tests/one/e5/D-LOOP.sh full bash "$D/e5/D-LOOP.sh"   # E5: the DeepSeek build on the one main
else
    echo "INCOMPLETE host battery: CUDA headers required" >&2
    exit 1
fi
host engine/tests/one/e5/DEL-STREAM.sh full bash "$D/e5/DEL-STREAM.sh"   # E5: the DeepSeek decode stream lane is removed
host engine/tests/one/e5/LANE-STREAM.sh full bash "$D/e5/LANE-STREAM.sh"   # CORE-LANE-STREAM: GPU-polled stream-split lane in one_lane.hpp + one_lane_pool.hpp (E5-R3-DS-018)
host engine/tests/one/e4/Q-REMOVE.sh full bash "$D/e4/Q-REMOVE.sh"   # strata-qwen4 = the one main with the family, no old body
host engine/tests/one/e4/Q-GEOM.sh full bash "$D/e4/Q-GEOM.sh"   # strata-qwen4 takes the geometry of the model (q4_lite)
host engine/tests/one/e4/Q-POS.sh full bash "$D/e4/Q-POS.sh"   # the indexer takes the position of cell 0
host engine/tests/one/e4/Q-GATE.sh full bash "$D/e4/Q-GATE.sh"   # the GDN output gate is sigmoid(z)
host engine/tests/one/e5/HOST-I.sh full bash "$D/e5/HOST-I.sh"   # one engine unit 6: the Inkling2 host rows
host engine/tests/one/e5/DRAFT.sh full bash "$D/e5/DRAFT.sh"   # E5: the drafter rows (core lookup, DFlash2 tree form, ONE DSpark object)
host engine/tests/one/e5/GRAPH.sh full bash "$D/e5/GRAPH.sh"   # E5 unit GRAPH: the CUDA graph cache is one core file
host engine/tests/one/e5/GRAPH-DS.sh full bash "$D/e5/GRAPH-DS.sh"   # E5 unit GRAPH-DS (U-GRAPH-DS, row DS-071): the DeepSeek attention graph is the core part Refill
host engine/tests/one/e5/CONVERT.sh full bash "$D/e5/CONVERT.sh"   # E5 unit CONVERT: the DeepSeek host number conversions call the core
host engine/tests/one/e5/FAULT-CORE.sh full bash "$D/e5/FAULT-CORE.sh"   # U-FAULT-CORE: a failed request ends on one ERR line; the other sessions and the process go on
host engine/tests/one/e5/DR-BIND.sh full bash "$D/e5/DR-BIND.sh"   # U-DR-BIND: lookup and DSpark bindings
# U-ADAPT-DS4 (15 Dec 2026): the policy values of the DeepSeek engine are rows of the pair file (g++ only; the syntax pass of the CUDA files needs the CUDA headers)
host engine/tests/one/e5/DS-ADAPT.sh full bash "$D/e5/DS-ADAPT.sh"
host engine/tests/one/e4/INK-ADAPT.sh full bash "$D/e4/INK-ADAPT.sh"
host engine/tests/one/e5/GGUF-TYPES.sh full bash "$D/e5/GGUF-TYPES.sh"
host engine/tests/one/e5/JOBLIB-PIN.sh full bash "$D/e5/JOBLIB-PIN.sh"   # INT13-S1: the pins of the job library (JOBLIB.SHA256, the fields files, the SHA256SUMS) agree
host engine/tests/one/e5/CORE-HOOKS.sh full bash "$D/e5/CORE-HOOKS.sh"   # U-CORE-HOOKS (plan row 43): one_stream.hpp in one/opt, one_reader_none.hpp in the DeepSeek folder, the VRAM guard starts in the one main
host engine/tests/one/e5/MOVER-DS.sh full bash "$D/e5/MOVER-DS.sh"   # MOVER-DS: ds4_one_pool calls core mover and pool (DS-058..067)
host engine/tests/one/e5/DS-STAGE.sh full bash "$D/e5/DS-STAGE.sh"   # DS-STAGE-CORE (row DS-002): the pick stage of the RAM-store bodies is one core call
host engine/tests/one/e5/INK-CONVERT.sh full bash "$D/e5/INK-CONVERT.sh"
host engine/tests/one/e5/SWAPMOD-INIT.sh full bash "$D/e5/SWAPMOD-INIT.sh"
host engine/tests/one/e5/ONE-MODES.sh full bash "$D/e5/ONE-MODES.sh"   # ONE-MAIN-MODES: one_main.cpp owns the single int main() and mode table (E5-R4-08, E5-R4-09, E5-R4-12)
host engine/tests/one/e5/RESUME-ADOPT.sh full bash "$D/e5/RESUME-ADOPT.sh"   # RESUME-FIX: Keep::first_step sends RESUME n on a shared-start adopt (DONE reused = RESUME; BOX-REH18A section 4)
host engine/tests/one/e2/REUSE-PARITY.sh full bash "$D/e2/REUSE-PARITY.sh"   # KEEP-ONE (Ruling AL.3): conversation reuse parity across all 3 family port forms
host engine/tests/one/e5/FIX-DSINK.sh full bash "$D/e5/FIX-DSINK.sh"   # FIX-DSINK (Ruling AN.2 item 7): DeepSeek VRAM slack, conversation park port, and read_chunk
host engine/tests/one/e4/Q-PREFILL.sh full bash "$D/e4/Q-PREFILL.sh"   # Q-PREFILL (Ruling AN.2 item 7): Qwen4 fast prefill parity and mutations
host engine/tests/one/e2/I-07-PARK.sh full bash "$D/e2/I-07-PARK.sh"   # I-07-PARK (Ruling AN.2 item 6): Inkling2 park port bound in Seam::bind_keep and pair park rows
host engine/tests/one/e2/KEEP-REVIEW.sh full bash "$D/e2/KEEP-REVIEW.sh"   # KEEPREVIEW: regression tests for all 12 code defects + O-07.4/O-07.5/O-08.1
host engine/tests/one/e5/DSPARK-PARK.sh full bash "$D/e5/DSPARK-PARK.sh"   # DSPARK-PARK: oversize state copied once
host tools/one/gates/KITAB/DS-PARK.sh full bash "$S/tools/one/gates/KITAB/DS-PARK.sh"   # T12 DSPARK-TEST: the DeepSeek ParkStore write and restore contract (FIX-20 Part B)
( source "$D/battery/register.sh" )
battery finish
