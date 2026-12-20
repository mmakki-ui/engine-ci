#!/bin/bash
# DEL-STREAM.sh - E5 unit DEL-STREAM: the DeepSeek decode PCIe stream lane is removed (Mo, 14 Dec 2026; the code before the removal: tag ds-stream-lane-14dec).
# ASD-STE100. Needs g++ and python3 only (no CUDA, no model, no box). It reads, and writes no file of the tree.
# Cases (all run; each fault is one line):
#   A  tree: no file of engine/src reads a switch of the removed lane, but for ds4_stream_retired.hpp; no DeepSeek file calls a stream or route function;
#      no ds4_pcie file and no pcie:: name is left; no alias row maps an old DeepSeek stream name.
#      Unit D-KIT (finding INT13-S1 of reviews/INT13-NEON-r0.md): no file of engine/src, engine/data/one or tools/one/joblib/catalog.json names the second lane trace
#      (the switch DS4_LANE_TRACE or the file ds4_lane40.hpp; removed with the unit TRACE; engine/tests/one/e5/MV-TRACE.sh checks the DeepSeek sources only).
#   B  retire rows: the rows E5-R3-DS-019 to DS-052 of tools/one/data/retire-list.tsv pass (the command of engine/tests/one/e5/ONE.sh).
#      The row DS-018 (void serve_lane) was moved into core/one_lane.hpp (serve_ring) and core/one_lane_pool.hpp (ring_wait_step); Case A checks serve_lane is gone and serve_ring is called.
#   C  unit: ds4_stream_retired::report() gives no line with no switch set, and one "is ignored" line for each set switch; the model calls it at load.
#      The values DS4_STREAM=1 and DS4_LANE_CAL={p}.lane-times.txt are the rows of the last run of the lane (desk/qwen4/box-steps-14dec-dsstream/s1_setup.sh:18).
#   D  the Inkling2 side of the route forms stays: STRATA_ONE_STREAM still gives stream and hold at the Inkling2 site (parent mode off, split_has_parent 0).
#   E  the DeepSeek route calibration (tools/one/joblib/one/ds_route_cal.sh) refuses a binary without the lane before a leg runs, and it runs the legs of a binary
#      with the lane. The fake binary holds the text of ds4_stream_retired.hpp: the old names (kOld) and the line of report() (unit MERGE3).
#   F  no alias row declares a switch that only the "is ignored" line names, and lint-names permits such a name in that one file only (unit MERGE3).
# It prints PASS DEL-STREAM and exits 0, or it prints each failed check and exits 1. Run from any folder in WSL or Linux.
set -u
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
ROOT=$(cd "$S/.." && pwd)
O=$(mktemp -d "${TMPDIR:-/tmp}/del_stream.XXXXXX") || exit 2
trap 'rm -rf "$O"' EXIT
N=0
fail() { echo "FAIL DEL-STREAM: $*"; N=$((N + 1)); }
F="-std=c++17 -Wall -Wextra -Werror -pthread"
RET=$S/src/dsv41/ds4_stream_retired.hpp

# ---- A: the tree ------------------------------------------------------------------------------------------------------------------------------------------------
SW='"(DS4_STREAM[A-Z_]*|STRATA_DS4_STREAM|DS4_LAND|DS4_LANE_CAL|DS4_LANE_CHECK|STRATA_ONE_STREAM_SLOTS|STRATA_ONE_ROUTE_STAGE_MAX)"'
hits=$(grep -rnE "$SW" "$S/src" --exclude=ds4_stream_retired.hpp)
[ -z "$hits" ] || fail "A a file reads a switch of the removed lane: $(echo "$hits" | sed "s#$S/##" | head -4 | tr '\n' ' ') ($(echo "$hits" | grep -c .) lines)"
hits=$(grep -rnE 'strata_stream_|one_route_mode_env|one_route_split_costs|one_stream\.hpp' "$S/src/dsv41")
[ -z "$hits" ] || fail "A a DeepSeek file calls a stream or route function: $(echo "$hits" | sed "s#$S/##" | cut -c1-90 | head -4 | tr '\n' ' ')"
hits=$(grep -rnE 'ds4_pcie|pcie::' "$S/src")
[ -z "$hits" ] || fail "A a name of the removed lane files is left: $(echo "$hits" | grep -c .) lines"
[ ! -e "$S/src/dsv41/ds4_pcie.hpp" ] && [ ! -e "$S/src/dsv41/ds4_pcie.cuh" ] || fail "A ds4_pcie.hpp or ds4_pcie.cuh is left"
hits=$(grep -nE '^ALIAS\|[A-Z0-9_]+\|(DS4_STREAM[A-Z_]*|STRATA_DS4_STREAM|DS4_LANE_CAL)\|' "$S/data/one/one-alias.txt")
[ -z "$hits" ] || fail "A an alias row maps an old DeepSeek stream name: $(echo "$hits" | cut -d'|' -f3 | tr '\n' ' ')"
hits=$(grep -rnE 'DS4_LANE_TRACE|ds4_lane40' "$S/src" "$S/data/one" "$ROOT/tools/one/joblib/catalog.json")
[ -z "$hits" ] || fail "A the second lane trace is back (DS4_LANE_TRACE or ds4_lane40; finding INT13-S1): $(echo "$hits" | sed "s#$ROOT/##" | cut -c1-110 | head -3 | tr '\n' ' ') ($(echo "$hits" | grep -c .) lines)"
! grep -q 'void serve_lane(' "$S/src/dsv41/ds4_model.cu" || fail "A void serve_lane( is still in ds4_model.cu (DS-018 closed into core serve_ring)"
grep -q '::strata::one::lane::serve_ring(' "$S/src/dsv41/ds4_model.cu" || fail "A ds4_model.cu does not call core ::strata::one::lane::serve_ring("

# ---- B: the retire rows -----------------------------------------------------------------------------------------------------------------------------------------
sed -n 's/^#ONE|//p' "$ROOT/tools/one/data/retire-list.tsv" > "$O/rows.tsv"
ids=$(awk -F'|' '$1 ~ /^E5-R3-DS-0(19|[234][0-9]|5[0-2])$/ { s = s (s == "" ? "" : ",") $1 } END { print s }' "$O/rows.tsv")
n=$(echo "$ids" | tr ',' '\n' | grep -c .)
[ "$n" = 34 ] || fail "B $n rows of DS-019 to DS-052 in the retire list, 34 are expected"
python3 -I -B "$ROOT/tools/one/clean_check.py" retire --root "$ROOT" --list "$O/rows.tsv" --only "$ids" > "$O/retire.txt" 2>&1
rc=$?
[ "$rc" = 0 ] && grep -q '^clean_check retire: PASS ' "$O/retire.txt" || fail "B retire rc $rc: $(grep -c '^retire: ' "$O/retire.txt") rows fail; first: $(grep '^retire: ' "$O/retire.txt" | head -1 | cut -c1-160)"

# ---- C: the line for a set switch -------------------------------------------------------------------------------------------------------------------------------
if [ -f "$RET" ]; then
    printf '%s\n' '#include <cstdio>' '#include "ds4_stream_retired.hpp"' \
        'int main() { const int n = ds4_stream_retired::report(stdout); std::printf("N=%d\n", n); return 0; }' > "$O/c.cpp"
    if g++ $F -I "$S/src/dsv41" -I "$S/src" "$O/c.cpp" -o "$O/c" 2> "$O/c.err"; then
        clean() { env -i PATH="$PATH" HOME="$HOME" "$@" "$O/c"; }
        out=$(clean)
        [ "$out" = "N=0" ] || fail "C no switch set must give no line: $out"
        for kv in DS4_STREAM=1 DS4_STREAM=0 DS4_STREAM=2 STRATA_DS4_STREAM=1 DS4_STREAM_FORCE=01 DS4_STREAM_THREADS=2 DS4_STREAM_DIRECT=1 DS4_STREAM_WIN=1 \
                  DS4_STREAM_ZC=1 DS4_STREAM_SLOTS=8 DS4_STREAM_TOKEN_AB=0 DS4_LAND=1 'DS4_LANE_CAL={p}.lane-times.txt' DS4_LANE_CHECK=1 \
                  STRATA_ONE_STREAM=1 STRATA_ONE_STREAM=hold STRATA_ONE_STREAM_SLOTS=8 STRATA_ONE_ROUTE_STAGE_MAX=4 STRATA_ONE_ROUTE=stream STRATA_ONE_ROUTE=hold \
                  STRATA_ONE_ROUTE=auto STRATA_ONE_PIN_BY_NEED=1 STRATA_DS4_PIN_BY_NEED=1; do
            out=$(clean "$kv")
            echo "$out" | grep -q '^N=1$' && echo "$out" | grep -qF "$kv is ignored" || fail "C $kv must give one line that names it: $(echo "$out" | tr '\n' ' ' | cut -c1-200)"
        done
        for kv in STRATA_ONE_ROUTE=off STRATA_ONE_ROUTE=0 DS4_STREAM=; do
            out=$(clean "$kv")
            [ "$out" = "N=0" ] || fail "C $kv is the default and must give no line: $out"
        done
        out=$(clean DS4_STREAM=1 STRATA_ONE_ROUTE=hold)
        echo "$out" | grep -q '^N=2$' || fail "C two set switches must give two lines: $(echo "$out" | tr '\n' ' ' | cut -c1-200)"
    else
        fail "C the unit program does not compile: $(head -3 "$O/c.err" | tr '\n' ' ')"
    fi
else
    fail "C src/dsv41/ds4_stream_retired.hpp does not exist: a set switch of the lane gives no line of its own"
fi
grep -q 'ds4_stream_retired::report(stderr)' "$S/src/dsv41/ds4_model.cu" || fail "C ds4_model.cu does not call ds4_stream_retired::report at load"

# ---- D: the Inkling2 side stays ---------------------------------------------------------------------------------------------------------------------------------
cat > "$O/d.cpp" <<'CPP'
#include <cstdio>
#include "one_stream.hpp"
int main() { std::printf("%d\n", strata_stream_route_mode(ONE_ROUTE_OFF, 0)); return 0; }
CPP
if g++ $F -I "$S/src/one/opt" "$O/d.cpp" -o "$O/d" 2> "$O/d.err"; then
    d() { env -i PATH="$PATH" HOME="$HOME" "$@" "$O/d" 2>/dev/null; }
    [ "$(d)" = 0 ] || fail "D unset must give the parent mode off (0): $(d)"
    [ "$(d STRATA_ONE_STREAM=1)" = 5 ] || fail "D STRATA_ONE_STREAM=1 must give ONE_ROUTE_STREAM (5)"
    [ "$(d STRATA_ONE_STREAM=2)" = 6 ] || fail "D STRATA_ONE_STREAM=2 must give ONE_ROUTE_HOLD (6)"
    [ "$(d STRATA_ONE_STREAM=route)" = 1 ] || fail "D STRATA_ONE_STREAM=route must give ONE_ROUTE_AUTO (1)"
else
    fail "D the one_stream.hpp program does not compile: $(head -3 "$O/d.err" | tr '\n' ' ')"
fi

# ---- E: the route calibration gate (finding F1 of reviews/DEL-NEON-r0.md). The new binary still holds the old names, so the names are no proof of the lane.
J=$ROOT/tools/one/joblib/one/ds_route_cal.sh
B=$O/box; P=$B/eng/rel-pkg; mkdir -p "$P" "$O/redacted"
MARK=$(grep -o 'the DeepSeek decode stream lane is removed' "$RET" | head -1)
NAMES=$(sed -n '/kOld\[\] = {/,/};/p' "$RET" | grep -o '"[A-Z0-9_]*"' | tr -d '"' | tr '\n' ' ')
[ -n "$MARK" ] && echo "$NAMES" | grep -q 'DS4_LANE_CAL' || fail "E the text of ds4_stream_retired.hpp is not found"
printf 'import os\nopen(os.environ["LEGS_MARK"], "a").write("legs ran\\n")\n' > "$B/t1_legs.py"
printf 'DS4_ROWS26=1\n' > "$B/set.env"
cal() { env -i HOME="$O/home" PATH="$PATH" LEGS_MARK="$O/legs.mark" DS_DIR="$B/eng" DS_REL=rel DS_PKG=pkg DS_LEGS="$B/t1_legs.py" DS_SHA_LEGS="$(sha256sum < "$B/t1_legs.py" | cut -c1-16)" \
        SET_FILE="$B/set.env" CALIB_REC_DIR="$O/rec" CALIB_JOB=del-stream-test timeout 60 bash "$J"; }
mkbin() { printf '#!/bin/sh\n# %s\n' "$1" > "$P/strata-dsv41"; chmod +x "$P/strata-dsv41"; rm -f "$O/legs.mark"; }
mkbin "$NAMES"; cal > "$O/old.txt" 2>&1; rc=$?
[ -e "$O/legs.mark" ] && ! grep -q '^REFUSED: the binary' "$O/old.txt" || fail "E a binary with the lane: the legs must run (rc $rc): $(head -3 "$O/old.txt" | tr '\n' ' ' | cut -c1-200)"
mkbin "$NAMES $MARK"; cal > "$O/new.txt" 2>&1; rc=$?
[ "$rc" = 3 ] && grep -q '^REFUSED: the binary .* decode stream lane' "$O/new.txt" && [ ! -e "$O/legs.mark" ] \
    || fail "E a binary without the lane: the calibration must refuse before a leg (rc $rc, legs $([ -e "$O/legs.mark" ] && echo ran || echo 'did not run'))"

# ---- F: the dead alias rows (finding F2 of reviews/DEL-NEON-r0.md)
for n in STRATA_ONE_PIN_BY_NEED STRATA_ONE_ROUTE_STAGE_MAX STRATA_ONE_STREAM_SLOTS; do
    other=$(grep -rlF "\"$n\"" "$S/src" | grep -v '/ds4_stream_retired\.hpp$')
    [ -z "$other" ] || continue   # a reader of the name stands in the code: its row is not dead
    ! grep -qE "^(ONE|ALIAS)\|$n\|" "$S/data/one/one-alias.txt" || fail "F the alias table declares $n, and no code reads it but for the line that says it is ignored"
done
python3 -I -B "$ROOT/tools/one/clean_check.py" lint-names --root "$ROOT" > "$O/names.txt" 2>&1 || fail "F lint-names on the tree: $(head -3 "$O/names.txt" | tr '\n' ' ' | cut -c1-200)"
mkdir -p "$O/lr/engine/src/dsv41" "$O/lr/engine/src/other"
printf 'static const char* k = "STRATA_ONE_STREAM_SLOTS";\n' > "$O/lr/engine/src/dsv41/ds4_stream_retired.hpp"
if ! grep -qE '^ONE\|STRATA_ONE_STREAM_SLOTS\|' "$S/data/one/one-alias.txt"; then
    python3 -I -B "$ROOT/tools/one/clean_check.py" lint-names --root "$O/lr" --alias "$S/data/one/one-alias.txt" > "$O/lr1.txt" 2>&1 || fail "F lint-names must permit a retired name in ds4_stream_retired.hpp: $(head -2 "$O/lr1.txt" | tr '\n' ' ')"
    cp "$O/lr/engine/src/dsv41/ds4_stream_retired.hpp" "$O/lr/engine/src/other/reader.hpp"
    python3 -I -B "$ROOT/tools/one/clean_check.py" lint-names --root "$O/lr" --alias "$S/data/one/one-alias.txt" > "$O/lr2.txt" 2>&1 && fail "F lint-names must report a retired name in another file"
    grep -q '^lint-names: engine/src/other/reader.hpp:1:STRATA_ONE_STREAM_SLOTS ' "$O/lr2.txt" || fail "F lint-names names another fault: $(head -2 "$O/lr2.txt" | tr '\n' ' ')"
fi

[ "$N" = 0 ] && { echo "PASS DEL-STREAM"; exit 0; }
echo "DEL-STREAM: $N faults"
exit 1
