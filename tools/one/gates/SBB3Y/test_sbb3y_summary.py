#!/usr/bin/env python3
"""test_sbb3y_summary.py (unit SBB3Y, 6 Dec 2026): desk test of the summary add files (lvcmp_add.py, sbb3y_add.py) and the 2 asserted edits of k16_summary.py of the sbb3y kit, on FAKE result folders. ASD-STE100.
usage (WSL): python3 -I test_sbb3y_summary.py [KITDIR] [--r]      KITDIR default kit/one-g16s3y-r1f (6 legs, no R). With --r the kit-r form (10 legs) is tested: give kit-r/one-g16s3y-r1f. DRY=1: print the cases and run nothing."""
import os, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
args = [x for x in sys.argv[1:] if not x.startswith("--")]; WITHR = "--r" in sys.argv
KIT = os.path.abspath(args[0]) if args else os.path.join(HERE, "kit", "one-g16s3y-r1f")
if os.environ.get("DRY") == "1":
    print("DRY: test_sbb3y_summary.py would make fake result folders (plan, leg.log, .err) and run %s/k16_summary.py: K set row, K flat, K loss, Y key does not repeat, A keys differ, N1 pair, RF NOT MEASURED (no R) or the R rows (--r)" % KIT)
    sys.exit(0)
K64 = "bb3163c4521b44d8"
PLAN = ["64k-A1|anchor|k16one|64k|S64|BASE|A", "64k-Y1|lever|k16one|64k|S64,Y|Y|B", "64k-Y2|lever|k16one|64k|S64,Y|Y|B", "64k-A2|anchor|k16one|64k|S64|BASE|A"]
if WITHR:
    PLAN += ["n2-A1|anchor|k16one|n2|-|BASE|A", "n2-R1|lever|k16one|n2|R|R|B", "n2-R2|lever|k16one|n2|R|R|B", "n2-A2|anchor|k16one|n2|-|BASE|A"]
PLAN += ["n1-O|anchor|ref|n1|-|N1|-", "n1-N|lever|k16one|n1|-|N1|A"]


def line(key, rd, wms=None, task=0.0, wtok=100, wtps=None):
    w = ("write %d tok, %.3f ms a token" % (wtok, wms)) if wms else ("write %d tok, %.3f tok/s" % (wtok, wtps))
    return "x: PASS | answers %s | read 1000 tok in 1000.0 ms (%.3f tok/s) | %s | task %.1f ms" % (key, rd, w, task * 1000.0)


def mk(res, results):
    os.makedirs(os.path.join(res, "legs"))
    open(os.path.join(res, "k16-plan.tsv"), "w").write("\n".join(PLAN) + "\n")
    for lab, ln in results.items():
        d = os.path.join(res, "legs", lab); os.makedirs(d); open(os.path.join(d, "leg.log"), "w").write(ln + "\n")
        open(os.path.join(d, lab + ".err"), "w").write('[one-params] {"tp":"RESOLVE","family":"loop-moe","set":6}\n')


def run(res):
    p = subprocess.run([sys.executable, "-I", os.path.join(KIT, "k16_summary.py"), res, "--records", os.path.join(KIT, "k16-records.json"), "--refkeys", os.path.join(KIT, "ref-keys.tsv")], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


fails = 0


def want(name, cond, out=""):
    global fails
    print(("OK   " if cond else "FAIL ") + name)
    if not cond:
        fails += 1; print(out[-1800:])


T = tempfile.mkdtemp(prefix="s3ytest.", dir=os.path.join(HERE, "tmp") if os.path.isdir(os.path.join(HERE, "tmp")) else None)
try:
    base = {"64k-A1": line(K64, 800, 40.0, 100.0), "64k-A2": line(K64, 800, 40.0, 100.0), "n1-O": line("cccccccccccccccc", 3000, wtps=159.0, task=42.0, wtok=500), "n1-N": line("dddddddddddddddd", 3092.7, wtps=157.0, task=41.16, wtok=500)}
    if WITHR:
        base.update({"n2-A1": line("aaaaaaaaaaaaaaaa", 1000, wtps=140.0, task=10.0, wtok=100), "n2-A2": line("aaaaaaaaaaaaaaaa", 1000, wtps=140.0, task=10.0, wtok=100)})
    r1 = dict(base); r1.update({"64k-Y1": line("1111111111111111", 800, 38.0, 96.0), "64k-Y2": line("1111111111111111", 800, 38.0, 96.0)})
    if WITHR:
        r1.update({"n2-R1": line("bbbbbbbbbbbbbbbb", 1000, wtps=145.0, task=9.0, wtok=100), "n2-R2": line("bbbbbbbbbbbbbbbb", 1000, wtps=145.0, task=9.0, wtok=100)})
    res = os.path.join(T, "c1"); mk(res, r1); rc, out = run(res)
    want("summary runs (rc 0 or 1)", rc in (0, 1), out)
    want("A KEYREPEAT 64k PASS", "ROW A KEYREPEAT 64k: PASS" in out, out)
    want("Y KEY 64k repeats", "ROW Y KEY 64k: REPORT" in out and "REPEATS" in out, out)
    want("SBB3Y K 64k = SET ROW AT 64K (task - 4 %)", "ROW SBB3Y K 64k: REPORT | K = SET ROW AT 64K" in out, out)
    want("LVCMP 64k Y task = GAIN", "ROW LVCMP 64k Y task s: REPORT | GAIN" in out, out)
    want("N1 PAIR row with both keys", "ROW N1 PAIR: REPORT | old binary (n1-O" in out and "DIFFERENT answers" in out, out)
    want("the N1 anchor of the old binary does not make a FAIL row", "ROW SPEED n1-N" not in out or "ROW SPEED n1-N write: FAIL" not in out, out)
    if WITHR:
        want("R n2 = RF GAIN by task ms for each written token", "ROW SBB3Y R n2: REPORT | RF GAIN: task ms for each written token -10.00 %" in out, out)
    else:
        want("RF: NOT MEASURED row (no R leg)", "ROW RF: REPORT | RF: NOT MEASURED" in out, out)
    r2 = dict(r1); r2.update({"64k-Y1": line("1111111111111111", 800, 39.8, 99.5), "64k-Y2": line("1111111111111111", 800, 39.8, 99.5)})
    res = os.path.join(T, "c2"); mk(res, r2); rc, out = run(res)
    want("K flat: FLAT on the set", "ROW SBB3Y K 64k: REPORT | FLAT on the set" in out, out)
    r3 = dict(r1); r3.update({"64k-Y1": line("1111111111111111", 800, 44.0, 106.0), "64k-Y2": line("1111111111111111", 800, 44.0, 106.0)})
    res = os.path.join(T, "c3"); mk(res, r3); rc, out = run(res)
    want("K loss: LOSS row, no FAIL from the speed row", "ROW SBB3Y K 64k: REPORT | LOSS" in out and "ROW SPEED 64k-Y1 task: FAIL" not in out, out)
    r4 = dict(r1); r4["64k-Y2"] = line("2222222222222222", 800, 38.0, 96.0)
    res = os.path.join(T, "c4"); mk(res, r4); rc, out = run(res)
    want("Y key does not repeat: NO SET ROW", "ROW SBB3Y K 64k: REPORT | NO SET ROW" in out, out)
    r5 = dict(r1); r5["64k-A2"] = line("3333333333333333", 800, 40.0, 100.0)
    res = os.path.join(T, "c5"); mk(res, r5); rc, out = run(res)
    want("A keys differ: A KEYREPEAT FAIL", "ROW A KEYREPEAT 64k: FAIL" in out, out)
    if WITHR:
        r6 = dict(r1); r6.update({"n2-R1": line("bbbbbbbbbbbbbbbb", 1000, wtps=140.0, task=10.0), "n2-R2": line("bbbbbbbbbbbbbbbb", 1000, wtps=140.0, task=10.0)})
        res = os.path.join(T, "c6"); mk(res, r6); rc, out = run(res)
        want("R flat: RF FLAT on the set", "ROW SBB3Y R n2: REPORT | RF FLAT on the set" in out, out)
finally:
    shutil.rmtree(T, ignore_errors=True)
print("ALL OK" if fails == 0 else "FAILS %d" % fails)
sys.exit(1 if fails else 0)
