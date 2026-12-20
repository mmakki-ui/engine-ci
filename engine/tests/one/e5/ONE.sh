#!/bin/bash
# ONE.sh - the done-test of "one engine" (desk/qwen4/plan/EXECUTION-PLAN.md section 1.1; unit X-ROWS, 14 Dec 2026). ASD-STE100.
# Use: bash engine/tests/one/e5/ONE.sh [<ink.d> <ds.d> <q4.d>]     Needs python3 only. It reads, and writes no file of the tree.
# The 3 arguments are the dependency lists of the 3 family binaries (the .d files of the objects of one binary, joined).
# CMake writes one <object>.o.d file (make form) for each object that a build compiles. One list: find <build folder of the binary> -name '*.o.d' | sort | xargs cat > <list>.
# The binaries are the one main builds: strata-inkling (INK_ONE_BIN=L), strata-dsv41 (DS4_ONE_BIN=L), strata-qwen4. Keep the lists out of the git tree.
# The script holds no check body. It calls commands of tools/one/clean_check.py (retire, lint-one, one-impl, dup) and grep.
#   R1 one main loop             each list names the one main and the 4 serve files of the core
#   R2 each lever body one time  one-impl on the 3 lists; dup on the tree
#   R3 no family lever           retire with the rows E5-R3-* ; lint-one on the core
#   R4 old loops deleted         retire with the rows E5-R4-*
# The rows are the lines "#ONE|..." of tools/one/data/retire-list.tsv (the comment at those lines gives the reason for the "#").
# Output: one line for each fault. The last line is PASS ONE (exit 0) or FAIL ONE <n> (exit 1). With no list only R3 and R4 run, and the last
# line is PARTIAL ONE <n> (exit 3), and the line before it says "R1 and R2 not run: no .d lists". Exit 2: a wrong call. A command that gives no verdict is a fault: it is never a pass.
set -u
[ $# = 0 ] || [ $# = 3 ] || { echo "use: ONE.sh [<ink.d> <ds.d> <q4.d>]" >&2; exit 2; }
D=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$D/../../../.." && pwd)
TOOL=$ROOT/tools/one/clean_check.py
O=$(mktemp -d "${TMPDIR:-/tmp}/one_done.XXXXXX") || exit 2
trap 'rm -rf "$O"' EXIT
N=0
fault() { echo "ONE: $*"; N=$((N + 1)); }

cc() {   # $1 = the command of clean_check; the rest = its arguments. Each fault line of the command is one fault.
    local cmd=$1 rc=0 n
    shift
    python3 -I -B "$TOOL" "$cmd" "$@" > "$O/cc.txt" 2>&1 || rc=$?
    n=$(grep -c "^$cmd: " "$O/cc.txt")
    grep "^$cmd: " "$O/cc.txt"
    N=$((N + n))
    if [ "$rc" = 0 ] && [ "$n" = 0 ] && grep -q "^clean_check $cmd: PASS " "$O/cc.txt"; then return 0; fi
    if [ "$rc" = 1 ] && [ "$n" -gt 0 ]; then return 0; fi
    fault "clean_check $cmd gave no verdict (rc $rc): $(tail -1 "$O/cc.txt")"
}

retire_rows() {   # $1 = the prefix of the row ids
    local ids
    ids=$(awk -F'|' -v p="$1" 'index($1, p) == 1 { s = s (s == "" ? "" : ",") $1 } END { print s }' "$O/rows.tsv")
    if [ -z "$ids" ]; then fault "no row $1* in tools/one/data/retire-list.tsv"; return; fi
    cc retire --root "$ROOT" --list "$O/rows.tsv" --only "$ids"
}

sed -n 's/^#ONE|//p' "$ROOT/tools/one/data/retire-list.tsv" > "$O/rows.tsv"
# a row passes when its text is in no file of its glob: with a family folder gone, the rows would pass on nothing
for f in inkling2 dsv41 qwen4; do [ -d "$ROOT/engine/src/$f" ] || fault "no folder engine/src/$f"; done

# R1 and R2 need the lists
if [ $# = 3 ]; then
    for list in "$@"; do
        if [ ! -s "$list" ]; then fault "R1: no dependency list $list"; continue; fi
        for unit in src/one/one_main.cpp core/one_serve.hpp core/one_serve_step.hpp core/one_serve_draft.hpp core/one_admit.hpp; do
            [ "$(grep -c -F -- "$unit" "$list")" != 0 ] || fault "R1: $list does not name $unit"
        done
    done
    cc one-impl --root "$ROOT" --deps "$1" --deps "$2" --deps "$3"
    cc dup --root "$ROOT"
fi

# R3 and R4
retire_rows E5-R3-
cc lint-one --root "$ROOT/engine/src/one/core"
retire_rows E5-R4-

if [ $# = 0 ]; then echo "NOTE ONE: R1 and R2 not run: no .d lists (use: ONE.sh <ink.d> <ds.d> <q4.d>)"; echo "PARTIAL ONE $N"; exit 3; fi
if [ "$N" != 0 ]; then echo "FAIL ONE $N"; exit 1; fi
echo "PASS ONE"
