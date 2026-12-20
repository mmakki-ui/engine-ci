#!/usr/bin/env bash
# LANE-STREAM.sh - unit CORE-LANE-STREAM (E5-R3-DS-018: GPU-polled stream-split lane in core/one_lane.hpp + one_lane_pool.hpp). ASD-STE100.
# Done-test: prints "PASS LANE-STREAM" and exits 0. Needs g++ and python3 in WSL or Linux. No CUDA, no card, no box.
# Cases:
#   A  retire & source contract: E5-R3-DS-009..012 and E5-R3-DS-018 pass; serve_ring/reduce_window/publish_resp in one_lane.hpp;
#      ring_wait_step/ring_nap_us in one_lane_pool.hpp; void serve_lane( absent from ds4_model.cu and serve_ring( called.
#   B  compile & ring parity: lane_stream_test.cpp builds with -Wall -Wextra -Werror -ffp-contract=off and passes ring_wait_step,
#      idle_step, multi-token stream-split grouping, ent_cap split, bit-exact reduction, skip_slot, empty skip, lane_skip, ring wrap.
#   C  fault-before-seq invariant: faulted() stops reduce_window and writes fault=1 + clears cpu[] before seq becomes visible;
#      zero std::exit/std::abort in serve_ring/reduce_window/publish_resp.
#   D  lanetrace::Call (LC) emission: STRATA_ONE_TRACE=1 STRATA_ONE_TRACE_LANE=1 emits LC with mode=2, layer, M, entries, jobs, bytes, idle, phase.
#   E  lint-one and lint-names clean on engine/src/one/core and tree.
set -u
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
E=$(cd "$D/../../.." && pwd)
ROOT=$(cd "$E/.." && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/lane-stream.XXXXXX") || exit 2
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL LANE-STREAM: $*"; exit 1; }
N=0
bad() { echo "FAIL LANE-STREAM: $*"; N=$((N + 1)); }

CORE="$E/src/one/core"
MODEL="$E/src/dsv41/ds4_model.cu"

# ---- A. retire & source contract
sed -n 's/^#ONE|//p' "$ROOT/tools/one/data/retire-list.tsv" > "$T/rows.tsv"
python3 -I -B "$ROOT/tools/one/clean_check.py" retire --root "$ROOT" --list "$T/rows.tsv" \
    --only E5-R3-DS-009,E5-R3-DS-010,E5-R3-DS-011,E5-R3-DS-012,E5-R3-DS-018 > "$T/retire.txt" 2>&1 \
    || bad "A retire rows failed: $(grep '^retire: ' "$T/retire.txt" | head -2 | tr '\n' ' ')"
grep -q 'ring_wait_step' "$CORE/one_lane_pool.hpp" || bad "A ring_wait_step missing from one_lane_pool.hpp"
grep -q 'ring_nap_us' "$CORE/one_lane_pool.hpp" || bad "A ring_nap_us missing from one_lane_pool.hpp"
for sym in RingEnt reduce_window publish_resp serve_ring; do
    grep -q "$sym" "$CORE/one_lane.hpp" || bad "A $sym missing from one_lane.hpp"
done
if grep -q 'void serve_lane(' "$MODEL"; then
    bad "A void serve_lane( still present in ds4_model.cu"
fi
grep -q 'serve_ring(' "$MODEL" || bad "A serve_ring( call missing from ds4_model.cu"

# ---- B & C. compile and run ring parity + fault-before-seq
CXX_FLAGS="-std=c++17 -O1 -ffp-contract=off -Wall -Wextra -Werror -pthread"
if nice -n 19 g++ $CXX_FLAGS -I "$CORE" -I "$E/src" -I "$E/include" "$D/lane_stream_test.cpp" -o "$T/lane_stream_test" 2> "$T/build.err"; then
    "$T/lane_stream_test" > "$T/run.txt" 2>&1 || bad "B/C host test failed: $(cat "$T/run.txt" | tr '\n' ' ')"
else
    bad "B compile failed: $(head -10 "$T/build.err" | tr '\n' ' ')"
fi

# Static check for C: no std::exit or std::abort in one_lane.hpp / one_lane_pool.hpp serve_ring/reduce_window/publish_resp
if grep -nE 'std::exit|std::abort' "$CORE/one_lane.hpp" "$CORE/one_lane_pool.hpp" > "$T/abort.txt"; then
    bad "C std::exit/std::abort found in core lane: $(head -2 "$T/abort.txt" | tr '\n' ' ')"
fi

# ---- D. lanetrace::Call (LC) emission
if [ -x "$T/lane_stream_test" ]; then
    STRATA_ONE_TRACE=1 STRATA_ONE_TRACE_LANE=1 "$T/lane_stream_test" --trace "$T/ot" > "$T/trace.txt" 2>&1 \
        || bad "D lanetrace test failed: $(cat "$T/trace.txt" | tr '\n' ' ')"
fi

# ---- E. lint-one & lint-names
python3 -I -B "$ROOT/tools/one/clean_check.py" lint-one --root "$CORE" > "$T/lint1.txt" 2>&1 \
    || bad "E lint-one failed: $(head -5 "$T/lint1.txt" | tr '\n' ' ')"
python3 -I -B "$ROOT/tools/one/clean_check.py" lint-names --root "$ROOT" > "$T/lintn.txt" 2>&1 \
    || bad "E lint-names failed: $(head -5 "$T/lintn.txt" | tr '\n' ' ')"

if [ "$N" != 0 ]; then
    echo "LANE-STREAM: $N failures"
    exit 1
fi
echo "PASS LANE-STREAM"
