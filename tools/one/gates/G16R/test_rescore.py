#!/usr/bin/env python3
"""test_rescore.py (unit G16R): desk test of rescore_add.py with FAKE legs. Run (WSL): python3 -I test_rescore.py. Exit 0: all cases as expected. ASD-STE100.
DRY=1: print the cases and run nothing. Cases: equal text (PASS), other text (count and list), missing ids (NO DATA), B slower beyond the tolerance (FAIL), an N pair with no steps field (PASS on write tok/s), a request in one leg only (NO DATA)."""
import json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); RS = os.path.join(HERE, "rescore_add.py")
CASES = ["equal text -> PASS on step time and on equal text", "one request with other text -> 1 of 3 listed, first differing token", "missing ids in B -> NO DATA", "B step 5 % slower on equal text -> FAIL",
         "N pair, no steps field -> PASS on write tok/s, step rows NO DATA", "request in A only -> NO DATA", "no request file -> NO DATA"]
if os.environ.get("DRY") == "1":
    print("DRY: test_rescore.py would run %d cases with fake legs in a temp folder under TMPDIR and call: python3 -I %s RESULT_DIR --pair A,B" % (len(CASES), RS))
    for c in CASES:
        print("DRY: case: " + c)
    sys.exit(0)
fails = 0


def leg(res, lab, reqs, w_tps=150.0, task=10.0, wtok=300):
    d = os.path.join(res, "legs", lab); os.makedirs(d)
    if reqs is not None:
        open(os.path.join(d, "x.requests.jsonl"), "w").write("\n".join(json.dumps(r) for r in reqs) + "\n")
    open(os.path.join(d, "leg.log"), "w").write("%s: PASS | read 1000 tok in 100.0 ms (10000.0 tok/s) | write %d tok, %.3f tok/s | task %.1f s | answers 0123456789abcdef | stop quit\n" % (lab, wtok, w_tps, task))


def req(i, ids, steps=10, dec=300.0, split="learn"):
    return {"file": "/d/f%d.json" % i, "split": split, "step": str(i), "gen": len(ids), "steps": steps, "dec_ms": dec, "ids": ids, "error": None}


def run(res, a, b):
    p = subprocess.run([sys.executable, "-I", RS, res, "--pair", "%s,%s" % (a, b)], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def case(name, build, want, rc_want, pair=("A", "B")):
    global fails
    res = tempfile.mkdtemp(dir=os.environ.get("TMPDIR")); build(res); rc, out = run(res, *pair)
    miss = [w for w in want if w not in out]
    ok = not miss and rc == rc_want
    print("%s %s (rc %d, want %d)" % ("OK  " if ok else "FAIL", name, rc, rc_want)); fails += (not ok)
    for w in miss:
        print("     missing: %s" % w)
    if not ok:
        print("\n".join("       " + x[:260] for x in out.splitlines()))


base = lambda: [req(1, [1, 2, 3]), req(2, [4, 5, 6, 7]), req(3, [8, 9])]
case(CASES[0], lambda r: (leg(r, "A", base()), leg(r, "B", base())), ["ROW RESCORE A B VERDICT: PASS | PASS on step time and on equal text (3 equal-text requests of 3)", "different answers on 0 of 3 requests", "other text: REPORT | 0 of 3"], 0)


def b1(r):
    leg(r, "A", base()); x = base(); x[1] = req(2, [4, 5, 99, 7]); leg(r, "B", x, task=11.0)
case(CASES[1], b1, ["2 equal-text", "other text: REPORT | 1 of 3 requests have other text", "f2.json#2 (learn) gen 4/4, steps 10/10, first differing token 2", "different answers on 1 of 3 requests", "equal text on 2, other text on 1"], 0)


def b2(r):
    leg(r, "A", base()); x = base(); x[0]["ids"] = None; leg(r, "B", x)
case(CASES[2], b2, ["ROW RESCORE A B: NO DATA | 0 request(s) in A only, 0 in B only, 1 request(s) without ids"], 4)


def b3(r):
    leg(r, "A", base()); x = base()
    for q in x:
        q["dec_ms"] = 315.0      # 5 % more ms for the same steps
    leg(r, "B", x)
case(CASES[3], b3, ["step ms on equal text: REPORT | A 30.000 ms (30 steps), B 31.500 ms (30 steps), B against A +5.00 %", "VERDICT: FAIL | B is worse than A by more than 2.24 % on: step ms +5.00 %"], 1)


def b4(r):
    a = [dict(req(i, [i, 2, 3]), steps=None, phase="work") for i in (1, 2, 3)]
    for q in a:
        q.pop("steps"); q["slot"] = 0
    leg(r, "A", a); leg(r, "B", [dict(q) for q in a], w_tps=150.5)
case(CASES[4], b4, ["step ms on equal text: NO DATA", "tokens a step on equal text: NO DATA", "VERDICT: PASS | PASS on write tok/s (3 equal-text requests of 3)"], 0)


def b5(r):
    leg(r, "A", base()); leg(r, "B", base()[:2])
case(CASES[5], b5, ["NO DATA | 1 request(s) in A only"], 4)


def b6(r):
    leg(r, "A", base()); leg(r, "B", None)
case(CASES[6], b6, ["NO DATA | no request records"], 4)
print("test_rescore: %s" % ("ALL OK" if not fails else "%d case(s) FAILED" % fails)); sys.exit(1 if fails else 0)
