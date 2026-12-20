#!/usr/bin/env python3
"""test_g16r_summary.py (unit G16R): fixture test of the summary of the narrow kit (kit-narrow/one-g16n-r1f/k16_summary.py with rescore_add.py and narrow_add.py inserted). Run (WSL): python3 -I test_g16r_summary.py. Exit 0: all cases as expected. ASD-STE100.
DRY=1: print the cases and run nothing. It makes a fake result folder with the 7 legs of the narrow plan (fake request records with ids), runs the kit scorer, and reads the rows:
  case (i), case (ii), case (iii) of ruling item 3; the re-score rows for the 3 A/B pairs; a NO DATA row when a leg has no ids."""
import json, os, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); KIT = os.path.join(HERE, "kit-narrow", "one-g16n-r1f")
LANE, PLAIN, N4ONE, N2OLD, N4OLD = "52b182c47ca44775", "111e1f577ab09145", "b197a97d75938546", "37003f5106f0578a", "65d1e3ca249c9bf8"
PLAN = ["n2-B2|lever|k16one|n2|-|P|A", "n2-A2|anchor|ref|n2|-|P|-", "n2-B3|lever|k16one|n2|-|P|A", "plain-n2-2|lever|k16plain|n2|L0|PL|A", "plain-n2-3|lever|k16plain|n2|L0|PL|A", "n4-A2|anchor|ref|n4|-|P|-", "n4-B2|lever|k16one|n4|-|P|A"]
CASES = ["case (i): lane keys equal, both plain keys = 111e", "case (ii): lane keys equal, plain keys differ", "case (iii): n2-B3 lane key differs", "ids missing in n4-B2: NO DATA for the pair n4-A2 n4-B2", "re-score rows for the 3 pairs and the clock row"]
if os.environ.get("DRY") == "1":
    print("DRY: test_g16r_summary.py would build a fake result folder under TMPDIR for each of %d cases and run: python3 -I k16_summary.py RESULT --records ... --refkeys ..." % len(CASES))
    for c in CASES:
        print("DRY: case: " + c)
    sys.exit(0)
fails = 0


def mk(d, keys, noids=()):
    os.makedirs(os.path.join(d, "legs"))
    open(os.path.join(d, "k16-plan.tsv"), "w").write("\n".join(PLAN) + "\n")
    lane = []
    for ln in PLAN:
        lab, kind, role, pt = ln.split("|")[:4]
        ld = os.path.join(d, "legs", lab); os.makedirs(ld)
        n = 2 if pt == "n2" else 4
        reqs = [{"phase": "work", "slot": i % n, "file": "learn/f%d.json" % i, "step": str(i), "gen": 40 + i, "dec_ms": 500.0 + i, "ids": None if lab in noids else [1, 2, i], "error": None} for i in range(5)]
        open(os.path.join(ld, lab + ".requests.jsonl"), "w").write("\n".join(json.dumps(r) for r in reqs) + "\n")
        open(os.path.join(ld, "leg.log"), "w").write("%s: PASS | N %d | read 40501 tok, 3292.5 tok/s | write 4101 tok, 141.73 tok/s (all N in batch: 131.26) | task 35.88 s | answers %s | reuse misses 0\n" % (lab, n, keys[lab]))
        if role == "k16one":
            lane.append("%s\t0\t0\t0\t%s" % (lab, keys[lab]))
    open(os.path.join(d, "lane.tsv"), "w").write("\n".join(lane) + "\n")


def score(res):
    p = subprocess.run([sys.executable, "-I", os.path.join(KIT, "k16_summary.py"), res, "--records", os.path.join(KIT, "k16-records.json"), "--refkeys", os.path.join(KIT, "ref-keys.tsv")], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def case(name, keys, want, noids=()):
    global fails
    res = tempfile.mkdtemp(dir=os.environ.get("TMPDIR")); mk(res, keys, noids); rc, out = score(res)
    miss = [w for w in want if w not in out]
    print("%s %s (rc %d)" % ("OK  " if not miss and "Traceback" not in out else "FAIL", name, rc)); fails += bool(miss) or "Traceback" in out
    for w in miss:
        print("     missing: %s" % w)
    if miss or "Traceback" in out:
        print("\n".join("       " + x[:240] for x in out.splitlines() if "NARROW" in x or "RESCORE" in x or "Trace" in x or "Error" in x))


base = {"n2-B2": LANE, "n2-A2": N2OLD, "n2-B3": LANE, "plain-n2-2": PLAIN, "plain-n2-3": PLAIN, "n4-A2": N4OLD, "n4-B2": N4ONE}
case(CASES[0], base, ["ROW NARROW CASE: REPORT | case (i)", "ROW NARROW KEY n2-B2: REPORT | key 52b182c47ca44775 against 52b182c47ca44775 (lane form N2, gate leg n2-B1): EQUAL", "ROW NARROW KEY plain-n2-3: REPORT | key 111e1f577ab09145 against 111e1f577ab09145 (plain form N2, gate leg plain-n2): EQUAL", "ROW NARROW KEY n4-A2: REPORT | key 65d1e3ca249c9bf8 against 65d1e3ca249c9bf8 (old binary N4, ref-keys.tsv): EQUAL"])
case(CASES[1], dict(base, **{"plain-n2-2": "aaaaaaaaaaaaaaaa"}), ["ROW NARROW CASE: REPORT | case (ii)", "ROW NARROW KEY plain-n2-2: REPORT | key aaaaaaaaaaaaaaaa against 111e1f577ab09145 (plain form N2, gate leg plain-n2): DIFFERENT"])
case(CASES[2], dict(base, **{"n2-B3": "bbbbbbbbbbbbbbbb"}), ["ROW NARROW CASE: REPORT | case (iii)", "ROW NARROW KEY n2-B3: REPORT | key bbbbbbbbbbbbbbbb against 52b182c47ca44775 (lane form N2, gate leg n2-B1): DIFFERENT; jobs_gu 0, jobs_dn 0, route n_cpu 0"])
case(CASES[3], base, ["ROW RESCORE n4-A2 n4-B2: NO DATA | 0 request(s) in A only, 0 in B only, 5 request(s) without ids"], noids=("n4-B2",))
case(CASES[4], base, ["ROW RESCORE n2-A2 n2-B2 VERDICT: PASS | PASS on write tok/s (5 equal-text requests of 5)", "ROW RESCORE n2-A2 n2-B3 VERDICT: PASS", "ROW RESCORE n4-A2 n4-B2 VERDICT: PASS", "ROW RESCORE n4-A2 n4-B2 clock: REPORT | no busy clock for one leg", "different answers on 0 of 5 requests"])
print("test_g16r_summary: %s" % ("ALL OK" if not fails else "%d case(s) FAILED" % fails)); sys.exit(1 if fails else 0)
