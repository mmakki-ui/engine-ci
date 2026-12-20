#!/usr/bin/env bash
# LANE-ROWS.sh - unit U-LANE-ROWS (16 Dec 2026): the 2 data rows pair.lane.rb_gu and pair.lane.rb_dn of the CPU lane have a way to be MEASURED. ASD-STE100.
# Needs g++ (AVX2/FMA/F16C) and python3 only: no CUDA, no card, no model file, no box.
# Parts:
#   1  the kit selftest tools/one/calib/selftest/lane_rb_selftest.py (the parser p_lane_rb of one_calib.py on a fixture; the probe table; the tags).
#   2  the bench tools/one/calib/lane/lane_rb_bench.cpp is built with g++ and run on this PC for a tiny synthetic expert (every type pair of tests/one/data/qwen4_pilot_pairs.txt, hidden 1024, ff 512).
#      Checks on the jsonl records of the kind lane_rb: the records are valid JSON and are the records that the pairs file asks for (a gu and a dn record for each pair); the candidates are the
#      multiples of the unit (the least common multiple of the bv of all pairs of the file) up to the first multiple not below the rows (nothing more, nothing less; dedup lines name the candidates
#      that cut the same jobs); the number of jobs of each candidate is the number that an independent plan (this file) gives; every candidate has the SAME output bits; the best value is a candidate,
#      the least time, a multiple of bv, inside the bounds; the times are finite.
#   3  a value that is off the lattice or below 1 is reported as a refusal and never as a time (--try-rb); the lane itself accepts a value that is not a multiple of bv (it only turns the band form of h
#      off, one_lane.hpp:226): the record says so (lane_accepts).
#   4  the canary: the same bench on a lane whose job plan is wrong must stop with exit 3 and a record with same_bits false (the parity check is alive).
# LANE_ROWS_MUTATE=1 adds the mutation battery: 8 mutations of the bench and 1 of the lane plan, each must be CAUGHT (the checks above fail); the control run comes first; a build error is not a catch.
# Overrides for a mutant: LANE_ROWS_BENCH (the bench source), LANE_ROWS_SRC (the engine/src folder).
set -u
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
S=$(cd "$D/../../.." && pwd)    # engine folder
R=$(cd "$S/.." && pwd)          # the root of the tree
BENCH=${LANE_ROWS_BENCH:-$R/tools/one/calib/lane/lane_rb_bench.cpp}
SRC=${LANE_ROWS_SRC:-$S/src}
PAIRS=$S/tests/one/data/qwen4_pilot_pairs.txt
O=${TMPDIR:-/tmp}/lane_rows.$$
mkdir -p "$O"; trap 'rm -rf "$O"' EXIT
fail() { echo "FAIL LANE-ROWS: $*"; exit 1; }
HIDDEN=1024; FF=512; GROUPS_N=8; THREADS=2; TAIL=16
for f in "$BENCH" "$PAIRS" "$R/tools/one/calib/selftest/lane_rb_selftest.py" "$R/tools/one/calib/kit/one_calib.py"; do [ -f "$f" ] || fail "missing file: $f"; done

# ---- 1. the kit selftest
python3 -I -B "$R/tools/one/calib/selftest/lane_rb_selftest.py" > "$O/selftest.out" 2>&1 || { tail -25 "$O/selftest.out"; fail "the kit selftest (lane_rb_selftest.py)"; }
tail -1 "$O/selftest.out" | grep -q "PASS$" || { tail -5 "$O/selftest.out"; fail "the kit selftest has no PASS line"; }
echo "LANE-ROWS 1: $(tail -1 "$O/selftest.out")"

# ---- 2. the kernel objects of the engine build (cmake/backends/cpu.cmake:334: -mavx2 -mfma -mf16c); expert_layout.cpp gives 2 symbols to iq_avx2.cpp, the rest is cut by gc-sections
INC=(-I "$S/include" -I "$S/third_party/ggml")
KF=(-std=c++17 -O2 -ffunction-sections -fdata-sections -mavx2 -mfma -mf16c -I "$SRC" "${INC[@]}")
( g++ "${KF[@]}" -c "$SRC/kernels/cpu/iq_avx2.cpp" -o "$O/iq_avx2.o" 2> "$O/k1.err" ) &
( g++ "${KF[@]}" -c "$SRC/kernels/cpu/expert_layout.cpp" -o "$O/expert_layout.o" 2> "$O/k2.err" ) &
wait
[ -f "$O/iq_avx2.o" ] && [ -f "$O/expert_layout.o" ] || { head -20 "$O/k1.err" "$O/k2.err"; fail "build of the kernel objects"; }

# the checker (python): reads the jsonl of one bench run; prints one line for each failed check; exit 1 when one failed
cat > "$O/check.py" <<'PY'
import json, math, sys
mode = sys.argv[1]
jsonl = sys.argv[2]
bad = []
def B(msg): bad.append(msg)
recs = []
for i, line in enumerate(open(jsonl, encoding="utf-8"), 1):
    if not line.strip(): continue
    try: recs.append(json.loads(line))
    except ValueError: B("line %d is not valid JSON" % i)
runs = [r for r in recs if r.get("kind") == "lane_rb_run"]
rbs = [r for r in recs if r.get("kind") == "lane_rb"]
# the down type decides bv (the values of one block of the input of the down matrix): the table of tests/one/qwen4_dual_quant_parity_test.cpp bvals(): 20 -> 32, 42 -> 64, else 256
def bv_of(td): return 32 if td == 20 else (64 if td == 42 else 256)
# an independent copy of jobs::plan (core/one_lane_jobs.hpp:37-51)
def plan(ne, n, RB, tail, threads):
    out = []
    total = ne * n
    small = min(total, max(1, threads) * RB) if (tail > 0 and tail < RB) else 0
    big_end = total - small
    at = 0
    for e in range(ne):
        r = 0
        while r < n:
            ln = min(RB, big_end - at) if at < big_end else tail
            ln = min(ln, n - r)
            out.append((e, r, r + ln)); r += ln; at += ln
    return out
if mode == "main":
    hidden, ff, groups, pairs_file, threads, tail = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], int(sys.argv[7]), int(sys.argv[8])
    pairs = []
    for l in open(pairs_file):
        p = l.split()
        if p and not p[0].startswith("#"): pairs.append((int(p[0]), int(p[1])))
    if len(runs) != 1: B("%d lane_rb_run records, want 1" % len(runs))
    else:
        r = runs[0]
        if (r.get("hidden"), r.get("ff"), r.get("groups"), r.get("threads"), r.get("tail"), r.get("pairs")) != (hidden, ff, groups, threads, tail, len(pairs)):
            B("the run record does not hold the asked shape: %s" % {k: r.get(k) for k in ("hidden", "ff", "groups", "threads", "tail", "pairs")})
    want = [(tg, td, role) for tg, td in pairs for role in ("gu", "dn")]
    got = [(r.get("type_gu"), r.get("type_dn"), r.get("role")) for r in rbs]
    if got != want: B("the lane_rb records are not the pairs of the file in order with a gu and a dn record each: got %s" % got)
    # the pair file has ONE row for all pairs: every pair measures the multiples of ONE unit = the least common multiple of the bv of the pairs (a power of 2: the largest)
    unit = 1
    for _, td in pairs: unit = unit * bv_of(td) // math.gcd(unit, bv_of(td))
    for r in rbs:
        tag = "%s %s" % (r.get("pair"), r.get("role"))
        role, td = r.get("role"), r.get("type_dn")
        n = ff if role == "gu" else hidden
        bv = bv_of(td)
        if r.get("rows") != n: B("%s: rows %s, want %d (gu: ff, dn: hidden)" % (tag, r.get("rows"), n))
        if r.get("bv") != bv: B("%s: bv %s, want %d" % (tag, r.get("bv"), bv))
        if r.get("unit") != unit: B("%s: unit %s, want %d (the least common multiple of the bv of all pairs)" % (tag, r.get("unit"), unit))
        lattice = [k * unit for k in range(1, -(-n // unit) + 1)]
        cands = r.get("cands") or []
        crb = [c.get("rb") for c in cands]
        dups = r.get("dups") or []
        if not crb: B("%s: no candidate" % tag); continue
        if crb != sorted(set(crb)): B("%s: the candidates are not distinct and ascending: %s" % (tag, crb))
        if any(rb % bv for rb in crb): B("%s: a candidate that is not a multiple of bv %d: %s" % (tag, bv, crb))
        if max(crb) > lattice[-1] or min(crb) < unit: B("%s: a candidate outside [%d, %d]: %s" % (tag, unit, lattice[-1], crb))
        if set(crb) | set(d.get("rb") for d in dups) != set(lattice): B("%s: the candidates and the dedup lines are not the lattice %s: %s + %s" % (tag, lattice, crb, [d.get("rb") for d in dups]))
        tl = r.get("tail", tail)
        for c in cands:
            if c.get("jobs") != len(plan(groups, n, c["rb"], tl, threads)): B("%s: rb %s has %s jobs, an independent plan gives %d" % (tag, c.get("rb"), c.get("jobs"), len(plan(groups, n, c["rb"], tl, threads))))
            if not (isinstance(c.get("ms"), (int, float)) and math.isfinite(c["ms"]) and c["ms"] > 0): B("%s: rb %s has no finite time: %s" % (tag, c.get("rb"), c.get("ms")))
        plans = [plan(groups, n, rb, tl, threads) for rb in crb]
        if len(set(map(tuple, plans))) != len(plans): B("%s: two candidates cut the same jobs (a dedup line owes one of them)" % tag)
        for d in dups:
            if d.get("same_plan_as") not in crb or plan(groups, n, d["rb"], tl, threads) != plan(groups, n, d["same_plan_as"], tl, threads): B("%s: dup %s is not the plan of %s" % (tag, d.get("rb"), d.get("same_plan_as")))
        if len(set(c.get("hash") for c in cands)) != 1: B("%s: the candidates have different output bits: %s" % (tag, [c.get("hash") for c in cands]))
        if r.get("same_bits") is not True: B("%s: same_bits is not true" % tag)
        ms = [c.get("ms") for c in cands]
        if all(isinstance(x, (int, float)) for x in ms):
            bi = min(range(len(ms)), key=lambda i: (ms[i], i))
            if r.get("best") != crb[bi] or abs(r.get("best_ms", -1) - ms[bi]) > 1e-9: B("%s: best %s is not the least time (%s at rb %s)" % (tag, r.get("best"), ms[bi], crb[bi]))
            if r.get("best") not in crb or r.get("best") % bv: B("%s: best %s is not a candidate that is a multiple of bv" % (tag, r.get("best")))
            sp = (max(ms) - min(ms)) / min(ms) if min(ms) > 0 else 0
            if abs(r.get("spread", -1) - sp) > 1e-3: B("%s: spread %s, want %.4f" % (tag, r.get("spread"), sp))
elif mode == "try":
    ok = [r for r in rbs if r.get("role") == "gu"]
    if len(ok) != 1: B("%d gu records, want 1" % len(ok))
    else:
        r = ok[0]
        refused = {x.get("rb"): x for x in (r.get("refused") or [])}
        crb = [c.get("rb") for c in (r.get("cands") or [])] + [d.get("rb") for d in (r.get("dups") or [])]
        for v in (100, 0):
            if v in crb: B("rb %d is in the candidates: a refused value was timed or listed" % v)
            if v not in refused: B("rb %d has no refusal line" % v)
        if 100 in refused and not (refused[100].get("lane_accepts") is True and "multiple" in refused[100].get("why", "")): B("rb 100: the refusal must say not a multiple, and that the lane accepts it: %s" % refused[100])
        if 0 in refused and not (refused[0].get("lane_accepts") is False and "refused" in refused[0].get("why", "")): B("rb 0: the lane must refuse it: %s" % refused[0])
        if any(x not in (100, 0) for x in refused): B("a refusal for a value that is on the lattice: %s" % sorted(refused))
        if 64 not in crb or 192 not in crb: B("the values 64 and 192 (multiples of bv 64) are missing from the candidates")
elif mode == "canary":
    rc = int(sys.argv[3])
    if rc != 3: B("the bench on a lane with a wrong plan gave exit %d, want 3 (parity fault)" % rc)
    if not any(r.get("same_bits") is False for r in rbs): B("no lane_rb record with same_bits false")
for b in bad: print("  CHECK FAIL: " + b)
sys.exit(1 if bad else 0)
PY

build() {   # build NAME BENCHFILE SRCDIR: $O/NAME.bin; the flags of the engine build for the lane part: Release (-O3 -DNDEBUG, engine/CMakeLists.txt:87-88), here -O1 for the speed of the test
    g++ -std=c++17 -O1 -DNDEBUG -pthread "${INC[@]}" -I "$3" -c "$2" -o "$O/$1.o" 2> "$O/$1.build.err" || return 1
    g++ -pthread -Wl,--gc-sections "$O/$1.o" "$O/iq_avx2.o" "$O/expert_layout.o" -o "$O/$1.bin" 2>> "$O/$1.build.err" || return 1
}
run_bench() {   # run_bench BIN OUT PAIRSFILE [extra args]: the exit code of the bench
    local bin=$1 out=$2 pf=$3; shift 3
    rm -f "$out"
    env -u STRATA_ONE_PC -u STRATA_ONE_PAIR -u STRATA_ONE_LANE_DOWN_EARLY -u STRATA_ONE_LANE_TAIL STRATA_ONE_LANE_THREADS=$THREADS \
        "$bin" --hidden $HIDDEN --ff $FF --groups $GROUPS_N --picks 1 --cold-mb 4 --pairs-file "$pf" --rounds 2 --calls 4 --warm-ms 0 --busy-ms 0 --rest-ms 0 --out "$out" "$@" > "$out.stdout" 2> "$out.err"
}
printf '11 42 Q3_K_gate_Q2_0_down\n' > "$O/pairs1.txt"
printf '10 10 Q2_K_gate_Q2_K_down\n11 42 Q3_K_gate_Q2_0_down\n' > "$O/pairs2.txt"

# scenario NAME BENCHFILE SRCDIR CANARYSRC: 0 = every check ok, 1 = a check failed, 2 = a build error. CANARYSRC empty = no canary part.
scenario() {
    local name=$1 bench=$2 srcdir=$3 canary=$4 rc=0
    build "$name" "$bench" "$srcdir" || { head -20 "$O/$name.build.err"; return 2; }
    run_bench "$O/$name.bin" "$O/$name.jsonl" "$PAIRS"; rc=$?
    if [ $rc -ne 0 ]; then echo "  CHECK FAIL: the bench gave exit $rc: $(tail -2 "$O/$name.jsonl.err" | tr '\n' ' ')"; return 1; fi
    python3 -I -B "$O/check.py" main "$O/$name.jsonl" $HIDDEN $FF $GROUPS_N "$PAIRS" $THREADS $TAIL || return 1
    run_bench "$O/$name.bin" "$O/$name.try.jsonl" "$O/pairs1.txt" --try-rb gu:100,0,64,192; rc=$?
    if [ $rc -ne 0 ]; then echo "  CHECK FAIL: the bench with --try-rb gave exit $rc: $(tail -2 "$O/$name.try.jsonl.err" | tr '\n' ' ')"; return 1; fi
    python3 -I -B "$O/check.py" try "$O/$name.try.jsonl" || return 1
    if [ -n "$canary" ]; then
        build "$name.canary" "$bench" "$canary" || { head -20 "$O/$name.canary.build.err"; return 2; }
        run_bench "$O/$name.canary.bin" "$O/$name.canary.jsonl" "$O/pairs2.txt"; rc=$?
        python3 -I -B "$O/check.py" canary "$O/$name.canary.jsonl" $rc || return 1
    fi
    return 0
}

# the canary and mutation trees: a copy of src (30 MB) with one wrong text. A link does not work: an include "../one/..." of a header in a linked folder would reach the real folder, and the
# compiler would then see two copies of the same header.
mktree() {   # mktree NAME: $O/NAME = a copy of the src folder
    mkdir -p "$O/$1" && cp -r "$SRC/." "$O/$1/" || return 1
}
patch1() {   # patch1 FILE OLD NEW: OLD stands exactly once
    python3 - "$1" "$2" "$3" <<'PY' || return 1
import sys
p, old, new = sys.argv[1:4]
t = open(p, encoding="utf-8").read()
if t.count(old) != 1:
    print("MUTATION TEXT: %d hits in %s for: %s" % (t.count(old), p, old[:80])); sys.exit(1)
open(p, "w", encoding="utf-8").write(t.replace(old, new))
PY
}
# the wrong plan: every job after the first RB > 256 loses its last row (a gap: the partition changes the bits)
canary_patch() { patch1 "$O/$1/one/core/one_lane_jobs.hpp" '            jobs.push_back({e, r, r + len});' '            jobs.push_back({e, r, r + len - (RB > 256 && len > 8 ? 1 : 0)});'; }

mktree canary || fail "cannot make the canary tree"
canary_patch canary || fail "the canary patch does not fit one_lane_jobs.hpp"

# ---- 2 to 4. the control run
echo "LANE-ROWS 2: build and run of the bench (the control run)"
scenario control "$BENCH" "$SRC" "$O/canary"; rc=$?
[ $rc -eq 0 ] || fail "the control run (code $rc: 1 = a check failed, 2 = a build error)"
echo "LANE-ROWS 2: the control run is ok: $(grep -c '"kind": "lane_rb"' "$O/control.jsonl") records, $(grep -c '"same_bits": true' "$O/control.jsonl") with the same bits; the try-rb run and the canary are ok"

# ---- 5. the calib job form (script + fields, card no) and pair rows in the tree (unit E3 LANE-ROWS)
JOB_SH=$R/tools/one/calib/lane/job-q4-lane-calib.sh
JOB_FLD=$R/tools/one/calib/lane/q4-lane-calib-1.fields.json
LINT=$R/tools/one/joblib/job_lint.py
PAIR_Q4=$S/data/one/pair-msi-stealth16-a1vig-q4.txt
[ -f "$JOB_SH" ] || fail "missing calib job script: $JOB_SH"
[ -f "$JOB_FLD" ] || fail "missing calib job fields: $JOB_FLD"
[ -f "$LINT" ] || fail "missing job_lint.py: $LINT"
bash -n "$JOB_SH" || fail "bash -n failed on $JOB_SH"
python3 -I -B "$LINT" script "$JOB_SH" > "$O/lint_script.out" 2>&1 || { cat "$O/lint_script.out"; fail "job_lint script refused $JOB_SH"; }
python3 -I -B "$LINT" fields "$JOB_FLD" --map "/data/apps/qwen4/lane-calib=$R/tools/one/calib/lane" > "$O/lint_fields.out" 2>&1 || { cat "$O/lint_fields.out"; fail "job_lint fields refused $JOB_FLD"; }
python3 -I -B - "$JOB_FLD" <<'PY' || fail "fields check failed for $JOB_FLD"
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
assert d.get("card") == "no", f"card must be no, got {d.get('card')!r}"
assert d.get("name") == "q4-lane-calib-1", f"unexpected name {d.get('name')!r}"
assert d.get("args") == ["q4-lane-calib-1", "pair", "q4"], f"unexpected args {d.get('args')!r}"
assert d.get("script") == "/data/apps/qwen4/lane-calib/job-q4-lane-calib.sh", f"unexpected script {d.get('script')!r}"
PY
INK_DRY=1 bash "$JOB_SH" q4-lane-calib-1 pair q4 > "$O/dry.out" 2>&1 || { cat "$O/dry.out"; fail "INK_DRY=1 failed on $JOB_SH"; }
grep -q '^DRY ' "$O/dry.out" || { cat "$O/dry.out"; fail "INK_DRY=1 printed no DRY lines"; }
# mock CPU-only run using real fixture output (lanebench-fixture.jsonl + machine-fixture.jsonl); card/fan tools refuse if called
mkdir -p "$O/mockbin" "$O/mockroot" "$O/mockpc"
printf '#!/bin/sh\necho "FORBIDDEN nvidia-smi in card=no job" >&2; exit 99\n' > "$O/mockbin/nvidia-smi"
printf '#!/bin/sh\necho "FORBIDDEN host-profile in card=no job" >&2; exit 99\n' > "$O/mockbin/host-profile"
printf '#!/bin/sh\necho "FORBIDDEN pkill in card=no job" >&2; exit 99\n' > "$O/mockbin/pkill"
printf '#!/bin/bash\ncp "%s/tools/one/calib/selftest/fixtures/lane-rb/lanebench-fixture.jsonl" "$CALIB_REC_DIR/lanebench-lane-rb-mock.jsonl"\n' "$R" > "$O/mockbin/mock_lane_cmd.sh"
chmod +x "$O/mockbin/nvidia-smi" "$O/mockbin/host-profile" "$O/mockbin/pkill" "$O/mockbin/mock_lane_cmd.sh"
cp "$R/tools/one/calib/selftest/fixtures/lane-rb/machine-fixture.jsonl" "$O/mockpc/machine-fixture.jsonl"
printf 'pc.cpu.core_kind.cpu_core.cpus 0-1\n' > "$O/mockpc/pc.txt"
env PATH="$O/mockbin:$PATH" Q4_CALIB_ROOT="$O/mockroot" CALIB_KIT_DIR="$R/tools/one/calib/kit" \
    CALIB_LANE_CMD="bash $O/mockbin/mock_lane_cmd.sh" STRATA_ONE_PC="$O/mockpc/pc.txt" STRATA_ONE_PAIR="$PAIR_Q4" \
    Q4_MACHINE_REC="$O/mockpc/machine-fixture.jsonl" \
    bash "$JOB_SH" q4-lane-calib-1 pair q4 > "$O/mockjob.out" 2>&1 || { cat "$O/mockjob.out"; fail "mock CPU run of $JOB_SH failed"; }
tail -1 "$O/mockjob.out" | grep -q '^JOB VERDICT: PASS exit 0$' || { cat "$O/mockjob.out"; fail "mock CPU run did not end with JOB VERDICT: PASS exit 0"; }
PAIR_OUT=$(find "$O/mockroot/q4-lane-calib-1" -name 'pair-*-q4.txt' | head -1)
[ -f "$PAIR_OUT" ] || fail "mock CPU run wrote no pair-*-q4.txt"
grep -q '^VAL|pair\.lane\.rb_gu\.state|MEASURED|' "$PAIR_OUT" || { cat "$PAIR_OUT"; fail "pair-*-q4.txt missing MEASURED rb_gu"; }
grep -q '^VAL|pair\.lane\.rb_dn\.state|MEASURED|' "$PAIR_OUT" || { cat "$PAIR_OUT"; fail "pair-*-q4.txt missing MEASURED rb_dn"; }
grep -q '^pair\.lane\.rb_gu ' "$PAIR_OUT" && grep -q '^pair\.lane\.rb_dn ' "$PAIR_OUT" || { cat "$PAIR_OUT"; fail "pair-*-q4.txt missing plain rb_gu/rb_dn rows"; }
MAN=$(dirname "$PAIR_OUT")/MANIFEST.sha256
[ -f "$MAN" ] && ( cd "$(dirname "$PAIR_OUT")" && sha256sum -c --quiet MANIFEST.sha256 ) || fail "MANIFEST.sha256 missing or invalid"
for rk in pair.lane.rb_gu pair.lane.rb_dn; do
    rv=$(grep -v '^#' "$PAIR_Q4" | awk -v k="$rk" '$1 == k { print $2 }' | head -1)
    [ -n "$rv" ] && [ "$rv" -gt 0 ] 2> /dev/null || fail "$rk is absent or not positive in $PAIR_Q4"
done
echo "LANE-ROWS 5: calib job form lint/dry/mock-cpu ok and pair.lane.rb_gu/rb_dn present in $PAIR_Q4"

# ---- the mutation battery
if [ "${LANE_ROWS_MUTATE:-0}" = 1 ]; then
    caught=0; total=0; survivors=""
    mutant() {   # mutant ID TEXT FILE-KIND OLD NEW [canary]: kind b = the bench copy, c = the plan of the lane (a copy of src)
        local id=$1 text=$2 kind=$3 old=$4 new=$5 canary=${6:-} bf=$BENCH sd=$SRC cs=""
        total=$((total + 1))
        if [ "$kind" = b ]; then
            bf=$O/$id.cpp; cp "$BENCH" "$bf"; patch1 "$bf" "$old" "$new" || { survivors="$survivors $id(patch)"; echo "  M $id: NOT CAUGHT (the patch does not fit)"; return; }
        else
            mktree "$id" || { survivors="$survivors $id(tree)"; return; }
            patch1 "$O/$id/one/core/one_lane_jobs.hpp" "$old" "$new" || { survivors="$survivors $id(patch)"; echo "  M $id: NOT CAUGHT (the patch does not fit)"; return; }
            sd=$O/$id
        fi
        [ -n "$canary" ] && cs=$O/canary
        scenario "$id" "$bf" "$sd" "$cs" > "$O/$id.log" 2>&1; local r=$?
        if [ $r -eq 1 ]; then caught=$((caught + 1)); echo "  M $id: caught ($text): $(grep -m1 'CHECK FAIL' "$O/$id.log" | cut -c1-170)"
        elif [ $r -eq 2 ]; then survivors="$survivors $id(build)"; echo "  M $id: NOT CAUGHT (build error: not a catch)"; head -5 "$O/$id.log"
        else survivors="$survivors $id"; echo "  M $id: NOT CAUGHT ($text)"; fi
    }
    echo "LANE-ROWS M: the mutations"
    mutant M1 "a wrong partition of the lane that changes the bits" c '            jobs.push_back({e, r, r + len});' '            jobs.push_back({e, r, r + len - (RB > 256 && len > 8 ? 1 : 0)});'
    mutant M2 "a candidate list with a value that is not a multiple of bv" b 'for (int rb = unit; ; rb += unit) { lat.push_back(rb); if (rb >= n) break; }' 'for (int rb = unit; ; rb += unit) { lat.push_back(rb + 1); if (rb >= n) break; }'
    mutant M3 "a wrong role name" b 'const char* rname = role == 0 ? "gu" : "dn";' 'const char* rname = role == 0 ? "dn" : "gu";'
    mutant M4 "the parity check dropped" b 'else if (std::memcmp(ref.data(), run.y.data(), ref.size() * sizeof(float)) != 0) same_bits = false;' 'else { (void) ref; }' canary
    mutant M5 "gu and dn swapped in the job" b 'if (!run_call(e, &run, 0, role == 0 ? cand[i].rb : other_rb, role == 1 ? cand[i].rb : other_rb, &w)) {' 'if (!run_call(e, &run, 0, role == 1 ? cand[i].rb : other_rb, role == 0 ? cand[i].rb : other_rb, &w)) {'
    mutant M6 "an unbounded list" b 'for (int rb = unit; ; rb += unit) { lat.push_back(rb); if (rb >= n) break; }' 'for (int rb = unit; ; rb += unit) { lat.push_back(rb); if (rb >= 3 * n) break; }'
    mutant M7 "a refused value is timed" b 'if (rb > 0 && rb % unit == 0) { if (std::find(' 'if (rb > 0) { if (std::find('
    mutant M8 "the best value is the slowest" b 'if (cand[i].ms < cand[bi].ms) bi = i; if (cand[i].ms > cand[wi].ms) wi = i;' 'if (cand[i].ms > cand[bi].ms) bi = i; if (cand[i].ms < cand[wi].ms) wi = i;'
    mutant M9 "the unit is the least bv of the pairs, not the least common multiple" b 'if (v > 0) unit = std::lcm(unit, v);' 'if (v > 0) unit = (unit == 1 ? v : std::min(unit, v));'
    echo "LANE-ROWS M: $caught of $total mutations caught"
    [ "$caught" = "$total" ] || fail "mutations not caught:$survivors"
fi
echo "PASS LANE-ROWS"
