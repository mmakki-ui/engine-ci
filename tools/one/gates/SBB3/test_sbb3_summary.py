#!/usr/bin/env python3
"""test_sbb3_summary.py (unit SBB3, 6 Dec 2026): desk test of the summary add files (lvcmp_add.py, sbb3_add.py) and the 2 asserted edits of k16_summary.py of the sbb3 kit, on a FAKE result folder. ASD-STE100.
usage (WSL): python3 -I test_sbb3_summary.py [KITDIR]      KITDIR default kit/one-g16s3-r1f. DRY=1: print the cases and run nothing."""
import os, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(HERE, "kit", "one-g16s3-r1f")
if os.environ.get("DRY") == "1":
    print("DRY: test_sbb3_summary.py would make 4 fake result folders (plan, leg.log, .err of each leg) and run %s/k16_summary.py: case 1 task gain + key repeat = SET ROW AT 64K, 128K write step only; case 2 flat; case 3 loss; case 4 X key does not repeat" % KIT)
    sys.exit(0)
K64, K128 = "bb3163c4521b44d8", "a2884456e35b9cb1"
PLAN = ["64k-A1|anchor|k16one|64k|-|BASE|A", "64k-X1|lever|k16one|64k|X|X|B", "64k-X2|lever|k16one|64k|X|X|B", "64k-A2|anchor|k16one|64k|-|BASE|A", "128k-A1|anchor|k16one|128k|-|BASE|A", "128k-X1|lever|k16one|128k|X|X|B"]


def line(key, rd, wms, task):
    return "x: PASS | answers %s | read 1000 tok in 1000.0 ms (%.3f tok/s) | write 100 tok, %.3f ms a token | task %.1f ms" % (key, rd, wms, task * 1000.0)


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


T = tempfile.mkdtemp(prefix="s3test.", dir=os.path.join(HERE, "tmp") if os.path.isdir(os.path.join(HERE, "tmp")) else None)
try:
    base = {"64k-A1": line(K64, 800, 40.0, 100.0), "64k-A2": line(K64, 800, 40.0, 100.0), "128k-A1": line(K128, 900, 44.0, 142.0)}
    # case 1: X task - 5 %, write ms - 18 %, key repeats; 128K: write ms - 22 %, task flat
    r1 = dict(base); r1.update({"64k-X1": line("1111111111111111", 800, 32.8, 95.0), "64k-X2": line("1111111111111111", 800, 32.8, 95.0), "128k-X1": line(K128, 900, 34.3, 142.0)})
    res = os.path.join(T, "c1"); mk(res, r1); rc, out = run(res)
    want("summary runs (rc 0 or 1)", rc in (0, 1), out)
    want("A KEYREPEAT 64k PASS and equal to the T7 key", "ROW A KEYREPEAT 64k: PASS" in out and "EQUAL" in out.split("ROW A KEYREPEAT 64k")[1].split("\n")[0], out)
    want("X KEY 64k: repeats", "ROW X KEY 64k: REPORT" in out and "REPEATS" in out, out)
    want("SBB3 T8 64k = SET ROW AT 64K", "ROW SBB3 T8 64k: REPORT | T8 = SET ROW AT 64K" in out, out)
    want("SBB3 T8 128k = write step only", "ROW SBB3 T8 128k: REPORT | write step only" in out, out)
    want("LVCMP 64k X task = GAIN; 64k X write ms = GAIN", "ROW LVCMP 64k X task s: REPORT | GAIN" in out and "ROW LVCMP 64k X write ms a token: REPORT | GAIN" in out, out)
    want("no Y row text: no W", "ROW SBB3 Y: REPORT | no W given" in out, out)
    want("KEY2 A legs PASS (first leg of the dimension, repeat)", "ROW KEY2 64k-A1: PASS" in out and "ROW KEY2 64k-A2: PASS" in out, out)
    # case 2: flat
    r2 = dict(base); r2.update({"64k-X1": line("1111111111111111", 800, 39.0, 99.0), "64k-X2": line("1111111111111111", 800, 39.0, 99.0), "128k-X1": line(K128, 900, 43.5, 142.0)})
    res = os.path.join(T, "c2"); mk(res, r2); rc, out = run(res)
    want("flat: FLAT on the set at 64K and 128K", "ROW SBB3 T8 64k: REPORT | FLAT on the set" in out and "ROW SBB3 T8 128k: REPORT | FLAT on the set" in out, out)
    # case 3: loss
    r3 = dict(base); r3.update({"64k-X1": line("1111111111111111", 800, 42.0, 106.0), "64k-X2": line("1111111111111111", 800, 42.0, 106.0), "128k-X1": line(K128, 900, 44.0, 142.0)})
    res = os.path.join(T, "c3"); mk(res, r3); rc, out = run(res)
    want("loss: LOSS, a measured row, no FAIL from the speed row", "ROW SBB3 T8 64k: REPORT | LOSS" in out and "ROW SPEED 64k-X1 task: FAIL" not in out, out)
    # case 4: X key does not repeat
    r4 = dict(r1); r4["64k-X2"] = line("2222222222222222", 800, 32.8, 95.0)
    res = os.path.join(T, "c4"); mk(res, r4); rc, out = run(res)
    want("X key does not repeat: NO SET ROW", "ROW SBB3 T8 64k: REPORT | NO SET ROW" in out and "ROW KEY4 64k-X1 64k-X2: FAIL" in out, out)
    # case 5: A keys differ
    r5 = dict(r1); r5["64k-A2"] = line("3333333333333333", 800, 40.0, 100.0)
    res = os.path.join(T, "c5"); mk(res, r5); rc, out = run(res)
    want("A keys differ: A KEYREPEAT FAIL", "ROW A KEYREPEAT 64k: FAIL" in out, out)
finally:
    shutil.rmtree(T, ignore_errors=True)
print("ALL OK" if fails == 0 else "FAILS %d" % fails)
sys.exit(1 if fails else 0)
