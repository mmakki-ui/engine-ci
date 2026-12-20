#!/usr/bin/env python3
"""test_b10.py (unit B10-K, 5 Dec 2026): the desk test of the stop rule and of the summary of the bisect kit. Run (WSL): python3 -I test_b10.py [TAG]. Exit 0: all cases as expected. ASD-STE100.
DRY=1: print the cases and run nothing. Three parts, with fake legs (no box contact, no card):
  A. b10_stop.py: n for p = 1/4 and alpha 0.05 is 11; decide with MOVES at leg 3, CLEAN after 11 equal keys (12 legs), NOKEY, CONTINUE, the cap.
  B. The SHIPPED code of the job script points/TAG/one-b10-TAG/ink_b10_job.sh: the block between "# ---- B10 bisect" and "k16_run() {" and the hook line after the k16_lane line are cut out of that file and run in bash with stubs
     (jl_row, lev_cfg, k16_key as in the job). A fake loop over the 12 plan legs writes a fake leg.log with the key of the case; the job code must stop at leg 3 (MOVES) and must run 12 legs (CLEAN), stop on a leg with no key (NOKEY), refuse G0 when B10_MAXLEG is not n + 1.
     Then b10_trim_plan cuts the plan to the legs that ran (the full plan stays in k16-plan.full.tsv).
  C. The summary k16_summary.py of the kit on a fake result folder: MOVES at leg 3 (3 legs, plan trimmed, full plan file), CLEAN (12 legs), NO DATA (5 legs, all equal), no key in leg 2; exit codes and rows."""
import json, os, re, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); TAG = sys.argv[1] if len(sys.argv) > 1 else "v7v"
KIT = os.path.join(HERE, "points", TAG, "one-b10-" + TAG); JOBSH = os.path.join(KIT, "ink_b10_job.sh"); STOP = os.path.join(HERE, "b10_stop.py")
K1, K2, K3 = "52b182c47ca44775", "111e1f577ab09145", "b197a97d75938546"
if os.environ.get("DRY") == "1":
    print("DRY: test_b10.py %s would run part A (b10_stop.py n and decide: 9 cases), part B (the shipped block of %s in bash with fake legs: 6 cases) and part C (k16_summary.py on fake result folders: 5 cases); no box contact" % (TAG, JOBSH))
    sys.exit(0)
fails = 0


def ok(name, good, extra=""):
    global fails
    print("%s %s%s" % ("OK  " if good else "FAIL", name, (" " + extra) if extra and not good else "")); fails += (not good)


def stop(*a):
    p = subprocess.run([sys.executable, "-I", STOP] + list(a), capture_output=True, text=True); return p.returncode, p.stdout.strip()


# ---- A
rc, o = stop("n", "0.25", "0.05"); ok("A1 n for p = 1/4, alpha 0.05 is 11", (rc, o) == (0, "11"), "%s %s" % (rc, o))
rc, o = stop("n", "0.25", "0.0501"); ok("A2 n for alpha 0.0501 is still 11 ((3/4)^11 = 0.0422, (3/4)^10 = 0.0563)", (rc, o) == (0, "11"), o)
rc, o = stop("decide", "--max", "12", K1); ok("A3 one key: CONTINUE 1", (rc, o) == (0, "CONTINUE 1"), o)
rc, o = stop("decide", "--max", "12", K1, K1, K2); ok("A4 MOVES at leg 3", (rc, o) == (10, "MOVES 3 %s %s" % (K1, K2)), o)
rc, o = stop("decide", "--max", "12", K1, K1, K1, K1, K1, K1, K1, K1, K1, K1, K1); ok("A5 11 equal keys of 11 legs: CONTINUE (the cap is 12 legs)", (rc, o) == (0, "CONTINUE 11"), o)
rc, o = stop("decide", "--max", "12", *([K1] * 12)); ok("A6 12 legs, 11 equal later keys: CLEAN 12 11", (rc, o) == (11, "CLEAN 12 11"), o)
rc, o = stop("decide", "--max", "12", K1, "none"); ok("A7 leg 2 with no key: NOKEY 2", (rc, o) == (12, "NOKEY 2"), o)
rc, o = stop("decide", "--max", "12", "none"); ok("A8 leg 1 with no key: NOKEY 1", (rc, o) == (12, "NOKEY 1"), o)
rc, o = stop("decide", "--max", "12", K1, K2, K3); ok("A9 the first difference counts (MOVES at leg 2, not 3)", (rc, o) == (10, "MOVES 2 %s %s" % (K1, K2)), o)

# ---- B
t = open(JOBSH, encoding="utf-8").read()
a = t.index("# ---- B10 bisect"); b = t.index("k16_run() {\n"); BLOCK = t[a:b]
KEYLINE = [ln for ln in t.splitlines() if ln.startswith("k16_key() {")][0]
HOOK = [ln.strip() for ln in t.splitlines() if "b10_after_leg \"$lab\" || break" in ln]
ok("B0 the job script has the block, the key reader and exactly one stop hook line", len(HOOK) == 1 and "b10_stop.py" in BLOCK and KEYLINE.startswith("k16_key()"), str(HOOK))
H = HOOK[0] if HOOK else "false"


def shell(case, keys, maxleg="12", trim=True):
    """run the shipped code in bash: a fake loop over the plan; returns (legs run, rows text, exit code of g0, plan files)"""
    d = tempfile.mkdtemp(dir=os.environ.get("TMPDIR")); out = os.path.join(d, "OUT"); os.makedirs(os.path.join(out, "legs"))
    open(os.path.join(d, "blk.sh"), "w").write(BLOCK); open(os.path.join(d, "keyfn.sh"), "w").write(KEYLINE + "\n")
    script = r'''
set -u
HERE=%s; JL_PYTHON=%s; MODE=k16bis; DRY=0; OUT=%s; JL_PYTHON_FLAGS=
lev_cfg() { case "$1" in B10_MAXLEG) echo "%s" ;; B10_P) echo 0.25 ;; B10_ALPHA) echo 0.05 ;; *) echo "${2:-}" ;; esac; }
jl_row() { echo "ROW $1: $3 ($2): $4" >> "$OUT/rows.txt"; }
jl_refuse() { echo "REFUSED $*" >> "$OUT/rows.txt"; return 3; }
k16_plan() { for n in 1 2 3 4 5 6 7 8 9 10 11 12; do echo "n2-B$n|lever|k16one|n2|-|BIS|R"; done; }
. %s/keyfn.sh
. %s/blk.sh
k16_plan > "$OUT/k16-plan.tsv"
b10_g0; echo "g0rc $?" >> "$OUT/rows.txt"
[ "$(grep -c '^REFUSED' "$OUT/rows.txt" 2> /dev/null || true)" = 0 ] || exit 3
KEYS=(%s); i=0
while IFS="|" read -r -u 9 lab kind role pt slots grp cls; do
  [ -n "$lab" ] || continue
  mkdir -p "$OUT/legs/$lab"; k=${KEYS[$i]:-none}; i=$((i + 1))
  if [ "$k" = none ]; then echo "$lab: FAIL | N 2 | read 1 tok, 1.0 tok/s | write 1 tok, 1.0 tok/s | task 1 s | reuse misses 0" > "$OUT/legs/$lab/leg.log"
  else echo "$lab: PASS | N 2 | read 40501 tok, 3292.5 tok/s | write 4101 tok, 141.73 tok/s | task 35.88 s | answers $k | reuse misses 0" > "$OUT/legs/$lab/leg.log"; fi
  %s
done 9< <(k16_plan)
echo "legs_run $(ls "$OUT/legs" | wc -l)" >> "$OUT/rows.txt"
b10_trim_plan
echo "plan_rows $(grep -c . "$OUT/k16-plan.tsv") full_rows $(grep -c . "$OUT/k16-plan.full.tsv" 2> /dev/null || echo 0)" >> "$OUT/rows.txt"
''' % (HERE, sys.executable, out, maxleg, d, d, " ".join(keys), H)
    sp = os.path.join(d, "run.sh"); open(sp, "w").write(script)
    p = subprocess.run(["bash", sp], capture_output=True, text=True)
    rows = open(os.path.join(out, "rows.txt")).read() if os.path.exists(os.path.join(out, "rows.txt")) else ""
    return rows + p.stdout + p.stderr, p.returncode


r, rc = shell("MOVES at leg 3", [K1, K1, K2] + [K1] * 9)
ok("B1 MOVES at leg 3: the job code stops after leg 3, one MOVES row, the plan is cut to 3 legs, the full plan has 12", "legs_run 3" in r and "MOVES at leg 3 (n2-B3)" in r and "plan_rows 3 full_rows 12" in r and "CLEAN" not in r, r)
r, rc = shell("CLEAN", [K1] * 12)
ok("B2 CLEAN: 12 legs run, 11 later keys equal, one CLEAN row, no MOVES row", "legs_run 12" in r and "CLEAN: 11 later keys equal the key of leg 1 in 12 legs" in r and "MOVES" not in r and "plan_rows 12 full_rows 12" in r, r)
r, rc = shell("11 equal then MOVES at the 12th", [K1] * 11 + [K3])
ok("B3 MOVES at the last leg (12): 12 legs run, MOVES at leg 12, not CLEAN", "legs_run 12" in r and "MOVES at leg 12 (n2-B12)" in r and "CLEAN" not in r, r)
r, rc = shell("no key in leg 2", [K1, "none", K1])
ok("B4 a leg with no key: the job stops at leg 2 with a fault row NO VERDICT, no MOVES, no CLEAN", "legs_run 2" in r and "NO VERDICT" in r and "MOVES at leg" not in r and "CLEAN:" not in r, r)
r, rc = shell("G0 refusal", [K1], maxleg="9")
ok("B5 G0 refuses when B10_MAXLEG (9) is not n + 1 (12)", "REFUSED B10_MAXLEG [9] is not n + 1 = 12" in r, r)
r, rc = shell("MOVES at leg 2", [K1, K2])
ok("B6 MOVES at leg 2 (the earliest): 2 legs run", "legs_run 2" in r and "MOVES at leg 2 (n2-B2)" in r, r)

# ---- C
SUM = os.path.join(KIT, "k16_summary.py")
PKGW = re.search(r'_BP = "([^"]+)"', open(SUM).read()).group(1)


def mkres(keys, full=12, noleg_log=()):
    d = tempfile.mkdtemp(dir=os.environ.get("TMPDIR")); os.makedirs(os.path.join(d, "legs"))
    plan = ["n2-B%d|lever|k16one|n2|-|BIS|R" % n for n in range(1, full + 1)]
    open(os.path.join(d, "k16-plan.full.tsv"), "w").write("\n".join(plan) + "\n")
    open(os.path.join(d, "k16-plan.tsv"), "w").write("\n".join(plan[:len(keys)]) + "\n")
    lane = []
    for i, k in enumerate(keys, 1):
        lab = "n2-B%d" % i; ld = os.path.join(d, "legs", lab); os.makedirs(ld)
        if k == "none":
            open(os.path.join(ld, "leg.log"), "w").write("%s: FAIL | N 2 | no result\n" % lab)
        else:
            open(os.path.join(ld, "leg.log"), "w").write("%s: PASS | N 2 | read 40501 tok, 3292.5 tok/s | write 4101 tok, %.2f tok/s (all N in batch: 131.26) | task 35.88 s | answers %s | reuse misses 0\n" % (lab, 141.0 + i / 10.0, k))
        lane.append("%s\t0\t0\t0\t%s" % (lab, k))
    open(os.path.join(d, "lane.tsv"), "w").write("\n".join(lane) + "\n")
    return d


def score(res):
    p = subprocess.run([sys.executable, "-I", SUM, res, "--records", os.path.join(KIT, "k16-records.json"), "--refkeys", os.path.join(KIT, "ref-keys.tsv")], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


rc, o = score(mkres([K1, K1, K2]))
ok("C1 MOVES at leg 3: rc 0, BISECT POINT row says MOVES at leg 3, 3 BISECT LEG rows with write tok/s, no FAIL row, no NO DATA", rc == 0 and "ROW BISECT POINT %s: REPORT | MOVES at leg 3:" % PKGW in o and o.count("ROW BISECT LEG") == 3 and "141.30 tok/s" in o and "DIFFERENT from leg 1" in o and "0 FAIL rows, 0 NO DATA" in o and "Traceback" not in o, "rc %d\n%s" % (rc, "\n".join(x[:200] for x in o.splitlines() if "BISECT" in x or "VERDICT" in x or "Trace" in x)))
rc, o = score(mkres([K1] * 12))
ok("C2 CLEAN: rc 0, BISECT POINT row says CLEAN with 11 later keys, 12 BISECT LEG rows, no FAIL row", rc == 0 and "ROW BISECT POINT %s: REPORT | CLEAN: 11 later keys equal" % PKGW in o and o.count("ROW BISECT LEG") == 12 and "0 FAIL rows" in o, "rc %d\n%s" % (rc, "\n".join(x[:200] for x in o.splitlines() if "BISECT POINT" in x or "VERDICT" in x or "Trace" in x)))
rc, o = score(mkres([K1] * 5))
ok("C3 5 equal legs of 12 (job ended early): NO DATA row, not CLEAN", "ROW BISECT POINT %s: NO DATA | only 5 of 12 legs ran" % PKGW in o and "| CLEAN:" not in o, o[-600:])
rc, o = score(mkres([K1, "none"]))
ok("C4 no key in leg 2: NO DATA / NO VERDICT row for the point and a FAIL row RESULT for the leg (no result line)", "ROW BISECT POINT %s: NO DATA | NO VERDICT: leg 2 has no answers key" % PKGW in o and "ROW RESULT n2-B2: FAIL" in o and rc == 1, "rc %d\n%s" % (rc, o[-800:]))
rc, o = score(mkres([K1, K2, K2]))
ok("C5 MOVES at leg 2 with a later equal key: the first difference counts; no SPEED row and no REPEAT FAIL row for the group BIS", "MOVES at leg 2:" in o and "ROW SPEED" not in o and "ROW REPEAT" not in o and rc == 0, "rc %d\n%s" % (rc, "\n".join(x[:200] for x in o.splitlines() if "SPEED" in x or "REPEAT" in x or "BISECT POINT" in x)))
print("test_b10 %s: %s" % (TAG, "ALL OK" if not fails else "%d case(s) FAILED" % fails)); sys.exit(1 if fails else 0)
