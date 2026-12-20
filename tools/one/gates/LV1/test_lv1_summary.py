#!/usr/bin/env python3
"""test_lv1_summary.py (unit SBB2, 5 Dec 2026): desk test of the summary add files (lvcmp_add.py, lv1_add.py) and the 2 asserted edits of k16_summary.py, on a FAKE result folder. ASD-STE100.
usage (WSL): python3 -I test_lv1_summary.py [KITDIR]      KITDIR default kit/one-g16lv1-r1f. A second run with ../SBB2/kit2/one-g16s2-r1f and --sbb2 tests the sbb2 form. DRY=1: print the cases and run nothing."""
import os, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
a = [x for x in sys.argv[1:] if not x.startswith("--")]
SBB2 = "--sbb2" in sys.argv
KIT = os.path.abspath(a[0]) if a else os.path.join(HERE, "kit", "one-g16lv1-r1f")
if os.environ.get("DRY") == "1":
    print("DRY: test_lv1_summary.py would make a fake result folder (plan, leg.log of each leg) and run %s/k16_summary.py on it; cases: the speed rows of a lever leg are REPORT (not FAIL) with a loss; LVCMP rows GAIN/LOSS/FLAT; KEY2 PASS for class A; KEY4 PASS for 2 class B legs; CUT8; RF; N1; N4 STACK" % KIT)
    sys.exit(0)
K0 = "6653c752d86e58de"


def line(key, rd, wms=None, wtps=None, task=0.0):
    w = ("write 100 tok, %.3f ms a token" % wms) if wms else ("write 100 tok, %.3f tok/s" % wtps)
    return "x: PASS | answers %s | read 1000 tok in 1000.0 ms (%.3f tok/s) | %s | task %.1f ms" % (key, rd, w, task * 1000.0)


def mk(res, plan, results):
    os.makedirs(os.path.join(res, "legs"))
    open(os.path.join(res, "k16-plan.tsv"), "w").write("\n".join(plan) + "\n")
    for lab, ln in results.items():
        d = os.path.join(res, "legs", lab); os.makedirs(d); open(os.path.join(d, "leg.log"), "w").write(ln + "\n")
        open(os.path.join(d, lab + ".err"), "w").write('[one-params] {"tp":"RESOLVE","family":"loop-moe","set":6}\n[one-lane] STATE {"on":0,"why":"auto: link or stage is cheaper"}\n[one-core] STATE {"kv":{"via":"one","fmt":"1"}}\n')


def run(res):
    p = subprocess.run([sys.executable, "-I", os.path.join(KIT, "k16_summary.py"), res, "--records", os.path.join(KIT, "k16-records.json"), "--refkeys", os.path.join(KIT, "ref-keys.tsv")], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


fails = 0


def want(name, cond, out=""):
    global fails
    print(("OK   " if cond else "FAIL ") + name)
    if not cond:
        fails += 1; print(out[-1500:])


T = tempfile.mkdtemp(prefix="lvtest.", dir=os.path.join(HERE, "tmp") if os.path.isdir(os.path.join(HERE, "tmp")) else None)
try:
    if not SBB2:
        res = os.path.join(T, "r1")
        plan = ["8k-A1|anchor|k16one|8k|-|BASE|A", "8k-S1|lever|k16one|8k|S|S|A", "8k-K1|lever|k16one|8k|K|K|B", "8k-K2|lever|k16one|8k|K|K|B", "8k-S2|lever|k16one|8k|S|S|A", "8k-A2|anchor|k16one|8k|-|BASE|A",
                "n2-A1|anchor|k16one|n2|-|BASE|A", "n2-S1|lever|k16one|n2|S|S|A", "n2-S2|lever|k16one|n2|S|S|A", "n2-A2|anchor|k16one|n2|-|BASE|A", "n1-A1|anchor|k16one|n1|-|BASE|A",
                "cut8-forced|lever|k16one|cut8|CPU|CUT|A", "cut8-auto|lever|k16one|cut8|-|CUT|-"]
        rs = {"8k-A1": line(K0, 1000, wms=30.0, task=8.0), "8k-A2": line(K0, 1000, wms=30.0, task=8.0),
              "8k-S1": line(K0, 1100, wms=27.0, task=7.2), "8k-S2": line(K0, 1100, wms=27.0, task=7.2),      # S: gain 10 % read, 10 % write ms
              "8k-K1": line("1111111111111111", 900, wms=33.0, task=8.8), "8k-K2": line("1111111111111111", 900, wms=33.0, task=8.8),      # K: loss 10 %, key repeats
              "n2-A1": line("aaaaaaaaaaaaaaaa", 1000, wtps=140.0, task=10.0), "n2-A2": line("aaaaaaaaaaaaaaaa", 1000, wtps=140.0, task=10.0),
              "n2-S1": line("aaaaaaaaaaaaaaaa", 1000, wtps=141.0, task=10.0), "n2-S2": line("aaaaaaaaaaaaaaaa", 1000, wtps=141.0, task=10.0),      # S at N2: flat (0.7 %)
              "n1-A1": line("bbbbbbbbbbbbbbbb", 1000, wtps=160.0, task=9.0),
              "cut8-forced": line("328afd1c8624a46a", 1000, wms=40.0, task=9.0), "cut8-auto": line("328afd1c8624a46a", 1000, wms=36.0, task=8.5)}
        mk(res, plan, rs); rc, out = run(res)
        want("summary runs (rc 0 or 1, not 5)", rc in (0, 1), out)
        want("LVCMP 8k S read tok/s = GAIN", "ROW LVCMP 8k S read tok/s: REPORT | GAIN" in out, out)
        want("LVCMP 8k K read tok/s = LOSS (a REPORT row, not a FAIL)", "ROW LVCMP 8k K read tok/s: REPORT | LOSS" in out, out)
        want("no FAIL row for the loss of K (SPEED row is REPORT)", "ROW SPEED 8k-K1 read: REPORT" in out and "ROW SPEED 8k-K1 read: FAIL" not in out, out)
        want("LVCMP n2 S write tok/s = FLAT", "ROW LVCMP n2 S write tok/s: REPORT | FLAT" in out, out)
        want("KEY2 8k-S1 PASS (class A: key equal to the reference)", "ROW KEY2 8k-S1: PASS" in out, out)
        want("KEY4 8k-K1 8k-K2 PASS (class B test: key repeats)", "ROW KEY4 8k-K1 8k-K2: PASS" in out, out)
        want("LVBASE rows for 8k n2 n1", all(("ROW LVBASE %s: REPORT" % p) in out for p in ("8k", "n2", "n1")), out)
        want("N1 RECORD row", "ROW N1 RECORD n1-A1: REPORT" in out, out)
        want("CUT8 row: equal key, forced slower than auto (no FORCED FASTER)", "ROW CUT8 forced against auto: REPORT" in out and "EQUAL" in out and "FORCED FASTER" not in out, out)
        want("RF: NOT MEASURED row", "RF: NOT MEASURED" in out, out)
        want("N4 STACK row says no N4 leg (N2 flat)", "ROW N4 STACK: REPORT | N2 did not move" in out, out)
        want("LANESTATE rows", "ROW LANESTATE 8k-S1: REPORT | [one-lane] STATE on 0" in out, out)
        want("verdict has no FAIL from the loss", "K16 VERDICT: FAIL" not in out, out)
        res2 = os.path.join(T, "r2"); rs2 = dict(rs); rs2["cut8-forced"] = line("328afd1c8624a46a", 1000, wms=30.0, task=8.0); rs2["cut8-auto"] = line("ffffffffffffffff", 1000, wms=36.0, task=8.5)
        rs2["n2-S1"] = line("aaaaaaaaaaaaaaaa", 1000, wtps=150.0, task=9.0); rs2["n2-S2"] = line("aaaaaaaaaaaaaaaa", 1000, wtps=150.0, task=9.0)
        mk(res2, plan, rs2); rc, out = run(res2)
        want("CUT8 forced faster than auto: the row names the route rule", "FORCED FASTER" in out and "DIFFERENT" in out and "B (other key)" in out, out)
        want("N4 STACK row names N2 moved", "ROW N4 STACK: REPORT | N2 moved" in out, out)
    else:
        res = os.path.join(T, "r3")
        plan = ["base-64k|anchor|k16one|64k|-|BASE|A", "t7-64k-B1|lever|k16one|64k|T7|T7|B", "t4-64k-B1|lever|k16one|64k|T4|T4|B", "t8-64k-B1|lever|k16one|64k|T8|T8|B"]
        rs = {"base-64k": line("694fb7abeaa2ccbe", 800, wms=40.0, task=100.0), "t7-64k-B1": line("694fb7abeaa2ccbe", 800, wms=40.5, task=100.0),
              "t4-64k-B1": line("694fb7abeaa2ccbe", 800, wms=40.0, task=100.0), "t8-64k-B1": line("694fb7abeaa2ccbe", 700, wms=44.0, task=110.0)}
        mk(res, plan, rs); rc, out = run(res)
        want("summary runs", rc in (0, 1), out)
        want("LVCMP 64k T7 write ms = FLAT", "ROW LVCMP 64k T7 write ms a token: REPORT | FLAT" in out, out)
        want("LVCMP 64k T8 read = LOSS and a REPORT SPEED row", "ROW LVCMP 64k T8 read tok/s: REPORT | LOSS" in out and "ROW SPEED t8-64k-B1 read: FAIL" not in out, out)
        want("T7 VIA PASS from the STATE kv object", "ROW T7 VIA t7-64k-B1: PASS" in out, out)
        want("T4 QUOTA row", "ROW T4 QUOTA t4-64k-B1: REPORT | quota cap only" in out, out)
        want("T8 SETDIFF row", "ROW T8 SETDIFF t8-64k-B1: REPORT" in out, out)
finally:
    shutil.rmtree(T, ignore_errors=True)
print("ALL OK" if fails == 0 else "FAILS %d" % fails)
sys.exit(1 if fails else 0)
