#!/usr/bin/env bash
# lane_rb_cmd.sh - CALIB_LANE_CMD for the Qwen4 family (unit U-LANE-ROWS, 16 Dec 2026). ASD-STE100.
# It builds tools/one/calib/lane/lane_rb_bench.cpp with g++ and runs it on THIS machine's CPU. It writes one file of records of the kind lane_rb:
#   $CALIB_REC_DIR/lanebench-lane-rb-<date>-<time>.jsonl     (one_calib.sh sets CALIB_REC_DIR; this tool takes the folder as argument 1 when the variable is not set)
# one_calib.py (pair q4) turns the records into the 2 rows pair.lane.rb_gu and pair.lane.rb_dn. THIS FILE HOLDS NO MEASURED NUMBER.
# Use: CALIB_LANE_CMD="bash <tree>/tools/one/calib/lane/lane_rb_cmd.sh" bash one_calib.sh JOB pair q4 LIBPIN
# Env (must be the SAME files that the engine job reads, so that the thread choice is the one of the engine):
#   STRATA_ONE_PC     the PC facts file (the P-core list: pc.cpu.core_kind.cpu_core.cpus). Required.
#   STRATA_ONE_PAIR   the pair file of the family (the rows pair.lane.tune.* of the measure loop and pair.lane.threads_max). Required.
#   STRATA_ONE_LANE_THREADS   when the engine job sets it, set it here to the same value.
# Env (optional; each has a default that comes from the tree):
#   LANE_RB_TOP       the root of the source tree (the folder that holds engine/ and tools/). Default: 4 folders above this file.
#   LANE_RB_FACTS     the model facts (hidden_size, intermediate_size, num_experts_per_tok). Default: engine/src/qwen4/gen/qwen4.model-facts.txt.
#   LANE_RB_PAIRS     the list of type pairs of the pilot files. Default: engine/tests/one/data/qwen4_pilot_pairs.txt.
#   LANE_RB_COLD_MB   the size of the cold set of one type pair (a call must not find its bytes in the caches). Default 512 (the set of the d6 lane bench: 513.5 MB).
#   LANE_RB_BUILD     a folder for the objects. Default: a new folder under ${TMPDIR:-/tmp}.
#   LANE_RB_RUN_S     the time limit of the run (the build is not in it). Default 120.
#   LANE_RB_ARGS      more flags for the bench (for example "--rounds 3"; a flag wins over the row pair.lane.tune.rounds of the pair file). Default none.
# Exit: 0 written; 2 a fault of the input; 3 the parity check of the bench failed (a fault, not a time); 5 NO VERDICT; 124 the run is over its time limit.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TOP=${LANE_RB_TOP:-$(cd "$HERE/../../../.." && pwd)}
ENG=$TOP/engine
FACTS=${LANE_RB_FACTS:-$ENG/src/qwen4/gen/qwen4.model-facts.txt}
PAIRS=${LANE_RB_PAIRS:-$ENG/tests/one/data/qwen4_pilot_pairs.txt}
COLD_MB=${LANE_RB_COLD_MB:-512}
RUN_S=${LANE_RB_RUN_S:-120}
OUTD=${CALIB_REC_DIR:-${1:-}}
refuse() { echo "REFUSED: $* (exit 2)"; exit 2; }

[ -n "$OUTD" ] && [ -d "$OUTD" ] || refuse "no record folder: set CALIB_REC_DIR or give the folder as argument 1"
[ -n "${STRATA_ONE_PC:-}" ] && [ -f "$STRATA_ONE_PC" ] || refuse "STRATA_ONE_PC is not set to a file (the PC facts of the engine job)"
[ -n "${STRATA_ONE_PAIR:-}" ] && [ -f "$STRATA_ONE_PAIR" ] || refuse "STRATA_ONE_PAIR is not set to a file (the pair file of the engine job)"
for f in "$FACTS" "$PAIRS" "$ENG/src/kernels/cpu/iq_avx2.cpp" "$ENG/src/kernels/cpu/expert_layout.cpp" "$HERE/lane_rb_bench.cpp"; do [ -f "$f" ] || refuse "missing file $f"; done
command -v g++ > /dev/null 2>&1 || refuse "no g++ on this machine"
fact() { awk -v k="$1" '$1 == k {print $2; exit}' "$FACTS"; }
HIDDEN=$(fact hidden_size); FF=$(fact intermediate_size); PICKS=$(fact num_experts_per_tok)
for v in "$HIDDEN" "$FF" "$PICKS"; do case "$v" in '' | *[!0-9]*) refuse "a model fact is missing or not a number in $FACTS (hidden_size, intermediate_size, num_experts_per_tok)" ;; esac; done

B=${LANE_RB_BUILD:-$(mktemp -d "${TMPDIR:-/tmp}/lane_rb.XXXXXX")}
mkdir -p "$B" || refuse "cannot make $B"
# the flags of the engine build: Release (-O3 -DNDEBUG, engine/CMakeLists.txt:87-88), C++ 17 for the lane code, -mavx2 -mfma -mf16c for the kernel file (cmake/backends/cpu.cmake:334).
# The sections are cut at link time: expert_layout.cpp holds many kernels that the bench does not call.
INC=(-I "$ENG/include" -I "$ENG/src" -I "$ENG/third_party/ggml")
KF=(-std=c++17 -O3 -DNDEBUG -ffunction-sections -fdata-sections -mavx2 -mfma -mf16c "${INC[@]}")
nice -n 19 g++ "${KF[@]}" -c "$ENG/src/kernels/cpu/iq_avx2.cpp" -o "$B/iq_avx2.o" || { echo "FAULT: build of iq_avx2.cpp"; exit 2; }
nice -n 19 g++ "${KF[@]}" -c "$ENG/src/kernels/cpu/expert_layout.cpp" -o "$B/expert_layout.o" || { echo "FAULT: build of expert_layout.cpp"; exit 2; }
nice -n 19 g++ -std=c++17 -O3 -DNDEBUG -pthread "${INC[@]}" "$HERE/lane_rb_bench.cpp" "$B/iq_avx2.o" "$B/expert_layout.o" -Wl,--gc-sections -o "$B/lane_rb_bench" || { echo "FAULT: build of lane_rb_bench.cpp"; exit 2; }

OUT="$OUTD/lanebench-lane-rb-$(date +%Y%m%d-%H%M%S).jsonl"
# groups = the experts of one decode token (num_experts_per_tok): the call with the most cold experts. picks = 1: one token.
echo "lane_rb_cmd: hidden $HIDDEN, ff $FF, groups $PICKS, cold set $COLD_MB MB, pairs $PAIRS, run limit $RUN_S s, out $OUT"
timeout "$RUN_S" "$B/lane_rb_bench" --hidden "$HIDDEN" --ff "$FF" --groups "$PICKS" --picks 1 --cold-mb "$COLD_MB" --pairs-file "$PAIRS" --out "$OUT" ${LANE_RB_ARGS:-}
rc=$?
[ "$rc" = 124 ] && echo "FAULT: the run is over $RUN_S s: $OUT has the records of the type pairs that were done (the parser gives no value for an unfinished run)"
echo "lane_rb_cmd: exit $rc; records: $(grep -c '"kind": "lane_rb"' "$OUT" 2> /dev/null || echo 0)"
exit "$rc"
