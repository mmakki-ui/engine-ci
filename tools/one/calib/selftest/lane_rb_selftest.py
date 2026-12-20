#!/usr/bin/env python3
"""lane_rb_selftest.py - the desk test of the parser p_lane_rb of one_calib.py (unit U-LANE-ROWS, 16 Dec 2026). ASD-STE100.
Run from any folder: python3 -I -B tools/one/calib/selftest/lane_rb_selftest.py   (the paths come from the place of this file: ../kit and fixtures/lane-rb).
It needs python3 only (no records of the desk, no box). engine/tests/one/e4/LANE-ROWS.sh runs it as its first part.
The old one_calib_selftest.py of this folder is a byte copy of the desk file: it reads records/, ref/ and joblib-data/ that are NOT in the tree, so it does not run here (see the report of U-LANE-ROWS).
Fixtures (fixtures/lane-rb): lanebench-fixture.jsonl = the real output of tools/one/calib/lane/lane_rb_bench.cpp on a tiny synthetic expert (2 threads, 3 type pairs; the numbers are test values,
never a pair row); machine-fixture.jsonl = the fields of the real machine record of 21 Nov 2026 that the writer reads for the key of the pair file."""
import json, os, shutil, subprocess, sys, tempfile

H = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(H, "..", "kit")
FIX = os.path.join(H, "fixtures", "lane-rb")
sys.path.insert(0, KIT)
import one_calib as oc

N = BAD = 0
T = tempfile.mkdtemp(prefix="lane-rb-selftest-")


def ck(name, ok, info=""):
    global N, BAD
    N += 1
    if not ok:
        BAD += 1
    print("%s %s%s" % ("ok  " if ok else "BAD ", name, (": " + str(info)) if info and not ok else ""))


def cli(*a):
    p = subprocess.run([sys.executable, "-B", os.path.join(KIT, "one_calib.py")] + list(a), capture_output=True, text=True)
    return p.returncode, p.stdout


def recdir(name, lanebench=True, mutate=None):
    d = os.path.join(T, name)
    os.makedirs(d)
    shutil.copy(os.path.join(FIX, "machine-fixture.jsonl"), d)
    if lanebench:
        rows = [json.loads(l) for l in open(os.path.join(FIX, "lanebench-fixture.jsonl")) if l.strip()]
        if mutate:
            rows = mutate(rows)
        with open(os.path.join(d, "lanebench-fixture.jsonl"), "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
    return d


def pair(tag, d):
    o = os.path.join(T, "out-" + os.path.basename(d) + "-" + tag)
    os.makedirs(o)
    rc, out = cli("pair", tag, d, o)
    fs = os.listdir(o)
    return rc, out, (os.path.join(o, fs[0]) if fs else None)


def vals(path):
    return {p[1]: p[2:] for p in (l.rstrip("\n").split("|") for l in open(path)) if p[0] == "VAL"}


def novs(path):
    return [l.split("|")[1] for l in open(path) if l.startswith("NOVERDICT")]


def plain(path):
    return {l.split(" ", 1)[0]: l.rstrip("\n").split(" ", 1)[1] for l in open(path) if " " in l and not l.startswith(("FORM|", "KEY|", "KIND|", "JOB|", "PROBES|", "RECORD|", "VAL|", "NOVERDICT|"))}


# the independent expectation, from the fixture rows (not from the parser): the candidates that every type pair holds, the sum of ms, the least sum (ties: the least rb)
def expect(rows, role):
    rs = [r for r in rows if r.get("kind") == "lane_rb" and r["role"] == role]
    sets = [{c["rb"]: c["ms"] for c in r["cands"]} for r in rs]
    common = set.intersection(*[set(s) for s in sets]) if sets else set()
    if not common:
        return None
    tot = {rb: sum(s[rb] for s in sets) for rb in common}
    return min(common, key=lambda rb: (tot[rb], rb)), tot, sorted(common), len(rs)


FIXROWS = [json.loads(l) for l in open(os.path.join(FIX, "lanebench-fixture.jsonl")) if l.strip()]

# 1 the parser exists, and the table knows it
ck("the parser p_lane_rb exists and is in the parser table", hasattr(oc, "p_lane_rb") and "lane_rb" in oc.PARSERS)
tab = oc.load_table()
ck("calib_probes.json has the probe lane_rb with the 2 keys, and the pair tag q4 lists it", "lane_rb" in tab["probes"] and tab["probes"]["lane_rb"]["keys"] == ["pair.lane.rb_gu", "pair.lane.rb_dn"]
   and "lane_rb" in ((tab["modes"]["pair"].get("tags") or {}).get("q4") or []))
ck("the default pair probes are unchanged (the tags ink and ds keep lane, route, split)", tab["modes"]["pair"]["probes"] == ["lane", "route", "split"])

# 2 the values: against the independent read of the fixture
E_GU, E_DN = expect(FIXROWS, "gu"), expect(FIXROWS, "dn")
ck("the fixture has 3 type pairs in each role and a real choice (at least 2 common candidates)", E_GU and E_DN and E_GU[3] == 3 and E_DN[3] == 3 and len(E_GU[2]) >= 2 and len(E_DN[2]) >= 2, (E_GU, E_DN))
rc, out, P = pair("q4", recdir("a"))
ck("one_calib.py pair q4 writes pair-<key>-q4.txt with the key of the PC from the machine record", rc == 0 and P is not None and os.path.basename(P) == "pair-msi-stealth16-a1vig-q4.txt", out)
V = vals(P) if P else {}
ck("pair.lane.rb_gu and pair.lane.rb_dn equal the independent read of the fixture", V.get("pair.lane.rb_gu", ["", ""])[0] == str(E_GU[0]) and V.get("pair.lane.rb_dn", ["", ""])[0] == str(E_DN[0]), (V.get("pair.lane.rb_gu"), V.get("pair.lane.rb_dn"), E_GU[0], E_DN[0]))
ck("the unit of each value is rows and its record is the jsonl file name", all(V.get(k, ["", "", ""])[1] == "rows" and V[k][-1] == "lanebench-fixture.jsonl" for k in ("pair.lane.rb_gu", "pair.lane.rb_dn")), V)
ck("each row has the state MEASURED", V.get("pair.lane.rb_gu.state", [""])[0] == "MEASURED" and V.get("pair.lane.rb_dn.state", [""])[0] == "MEASURED", V)
SG, SD = V.get("pair.lane.rb_gu.source", [""])[0], V.get("pair.lane.rb_dn.source", [""])[0]
ck("each source row names the jsonl file and the best candidate", "lanebench-fixture.jsonl" in SG and ("best rb %d " % E_GU[0]) in SG and "lanebench-fixture.jsonl" in SD and ("best rb %d " % E_DN[0]) in SD, (SG, SD))
ck("a source row has no pipe and no newline (the VAL form)", "|" not in SG and "\n" not in SG)
PL = plain(P) if P else {}
ck("plain rows pair.lane.rb_gu and pair.lane.rb_dn (the form that the engine loader reads)", PL.get("pair.lane.rb_gu") == str(E_GU[0]) and PL.get("pair.lane.rb_dn") == str(E_DN[0]), PL)
ck("the PROBES row of the q4 file is lane_rb,route,split; route and split have no record, so they are NOVERDICT; no NOVERDICT for the 2 rows",
   "PROBES|lane_rb,route,split" in open(P).read().split("\n") and "pair.lane.rb_gu" not in novs(P) and "pair.lane.rb_dn" not in novs(P) and "pair.vsplit" in novs(P), novs(P) if P else "")
rc2, out2, P2 = pair("q4", recdir("a2"))
ck("a second run on the same records gives the same bytes", P2 is not None and open(P, "rb").read() == open(P2, "rb").read())
rws = oc.rows_for(P)
ck("rows.tsv: the 2 rows have no fault row; each NOVERDICT has one", not any("rb_" in r[0] for r in rws if r[1] == "fault") and sum(1 for r in rws if r[1] == "fault" and r[2] == "NO VERDICT") == len(novs(P)))

# 3 the old tags are not changed
rc3, out3, P3 = pair("ink", recdir("b"))
ck("the tag ink keeps the old probes: no lane_rb row, NOVERDICT pair.lane.* as before", rc3 == 0 and "PROBES|lane,route,split" in open(P3).read().split("\n") and "pair.lane.rb_gu" not in vals(P3) and "pair.lane.*" in novs(P3), novs(P3) if P3 else out3)

# 4 refusals: no number is made up
rc4, out4, P4 = pair("q4", recdir("c", lanebench=False))
ck("no lanebench file: both rows are NOVERDICT and there is no value and no plain row", rc4 == 0 and {"pair.lane.rb_gu", "pair.lane.rb_dn"} <= set(novs(P4)) and "pair.lane.rb_gu" not in vals(P4) and not plain(P4).get("pair.lane.rb_gu"))


def bad_bits(rows):
    for r in rows:
        if r.get("kind") == "lane_rb" and r["role"] == "gu" and r["pair"] == "11:42":
            r["same_bits"] = False
    return rows


rc5, out5, P5 = pair("q4", recdir("d", mutate=bad_bits))
ck("a record with same_bits false (a parity fault) gives no value for any role", rc5 == 0 and {"pair.lane.rb_gu", "pair.lane.rb_dn"} <= set(novs(P5)) and not [k for k in vals(P5) if k.startswith("pair.lane.rb_")])


def no_common(rows):
    for r in rows:
        if r.get("kind") == "lane_rb" and r["role"] == "dn" and r["pair"] == "10:10":
            r["cands"] = [{"rb": 12345, "ms": 1.0, "jobs": 1, "hash": "0"}]
    return rows


rc6, out6, P6 = pair("q4", recdir("e", mutate=no_common))
ck("no candidate in common between the type pairs of a role: NOVERDICT for that role; the other role keeps its value", "pair.lane.rb_dn" in novs(P6) and "pair.lane.rb_dn" not in vals(P6) and vals(P6).get("pair.lane.rb_gu", [""])[0] == str(E_GU[0]))


def only_dn_gone(rows):
    return [r for r in rows if not (r.get("kind") == "lane_rb" and r["role"] == "dn")]


rc7, out7, P7 = pair("q4", recdir("f", mutate=only_dn_gone))
ck("no record of a role: NOVERDICT for that role only", "pair.lane.rb_dn" in novs(P7) and "pair.lane.rb_gu" not in novs(P7) and "pair.lane.rb_gu" in vals(P7))


def bad_ms(rows):
    for r in rows:
        if r.get("kind") == "lane_rb" and r["role"] == "gu":
            for c in r["cands"]:
                c["ms"] = "x" if c["rb"] == r["cands"][0]["rb"] else c["ms"]
    return rows


rc8, out8, P8 = pair("q4", recdir("g", mutate=bad_ms))
ck("a candidate with a time that is not a number is not a candidate (no guess)", "pair.lane.rb_gu" not in vals(P8) or int(vals(P8)["pair.lane.rb_gu"][0]) not in {r["cands"][0]["rb"] for r in FIXROWS if r.get("kind") == "lane_rb" and r["role"] == "gu"})


# 5 the sum rule on hand-made rows (RED: no real record has a split choice): pair A prefers 100, pair B prefers 200, the sum prefers 200; a tie goes to the least rb
def hand(a, b, role="gu"):
    def mk(pair_, ms):
        return {"kind": "lane_rb", "tool": "hand", "pair": pair_, "role": role, "same_bits": True, "bv": 100, "rows": 200,
                "cands": [{"rb": 100, "ms": ms[0], "jobs": 1, "hash": "0"}, {"rb": 200, "ms": ms[1], "jobs": 1, "hash": "0"}]}
    return [mk("1:1", a), mk("2:2", b)]


HAND = [0]


def run_hand(rows):
    HAND[0] += 1
    d = os.path.join(T, "h%d" % HAND[0])
    os.makedirs(d)
    with open(os.path.join(d, "lanebench-hand.jsonl"), "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    return oc.p_lane_rb(os.path.join(d, "lanebench-hand.jsonl"))


def rec(pair, ms_by_rb, dups=(), role="gu", **kw):
    r = {"kind": "lane_rb", "tool": "hand", "pair": pair, "role": role, "same_bits": True, "rows": 200, "groups": 8, "threads": 4, "tail": 16,
         "cands": [{"rb": rb, "ms": ms, "jobs": 1, "hash": "0"} for rb, ms in sorted(ms_by_rb.items())], "dups": [{"rb": a, "same_plan_as": b} for a, b in dups]}
    r.update(kw)
    return r


def runrec(pairs, **kw):
    r = {"kind": "lane_rb_run", "tool": "hand", "pairs": pairs}
    r.update(kw)
    return r


RED = []
# a duplicate line takes the time of the candidate with the same job plan: pair B has no line for rb 200 (the same jobs as rb 100), so rb 200 stays a common candidate: sum 0.5 + 3.0 = 3.5 (least)
g = run_hand([runrec(2), rec("1:1", {100: 1.0, 200: 0.5, 300: 3.0}), rec("2:2", {100: 3.0, 300: 1.0}, dups=[(200, 100)])])
RED.append(g.get("pair.lane.rb_gu", [None])[0] == 200)
print("RED  dup line: the candidate of a dup line has the time of its plan twin: the sum chooses 200: %s" % ("check ok" if RED[-1] else "check BAD"))
g = run_hand([runrec(2), rec("1:1", {100: 1.0, 200: 0.5, 300: 3.0}), rec("2:2", {100: 3.0, 300: 1.0}, dups=[(200, 999)])])
RED.append(g.get("pair.lane.rb_gu", [None])[0] == 100)
print("RED  a dup line that names no candidate adds nothing (rb 200 is not common; 100 and 300 tie at 4.0, the least rb wins): %s" % ("check ok" if RED[-1] else "check BAD"))
g = run_hand([runrec(3), rec("1:1", {100: 1.0, 200: 2.0}), rec("2:2", {100: 1.0, 200: 2.0})])
RED.append(g == {})
print("RED  the run record says 3 type pairs and the file holds 2 (the bench stopped): no value: %s" % ("check ok" if RED[-1] else "check BAD"))
g = run_hand([runrec(1), runrec(1), rec("1:1", {100: 1.0, 200: 2.0})])
RED.append(g == {})
print("RED  a file with two runs: no value: %s" % ("check ok" if RED[-1] else "check BAD"))
g = run_hand([runrec(1), rec("1:1", {100: 1.0, 200: 2.0}), {"kind": "lane_rb_fault", "pair": "2:2", "why": "the lane refused the job"}])
RED.append(g == {})
print("RED  a record of kind lane_rb_fault (the lane refused a job): no value: %s" % ("check ok" if RED[-1] else "check BAD"))
g = run_hand([runrec(2), rec("1:1", {100: 1.0, 200: 2.0}), rec("2:2", {100: 1.0, 200: 2.0}, threads=8)])
RED.append(g == {})
print("RED  two shapes (threads 4 and 8) in one file: no value: %s" % ("check ok" if RED[-1] else "check BAD"))
g = run_hand([rec("1:1", {100: 1.0, 200: 2.0, 300: 3.0}), rec("2:2", {100: 1.0, 200: 2.0, 300: 3.0})])
RED.append("the smallest candidate: a smaller value is not tested" in g["pair.lane.rb_gu.source"][0])
print("RED  best at the smallest of a list of 3: the source row says so: %s" % ("check ok" if RED[-1] else "check BAD"))
g = run_hand([rec("1:1", {100: 3.0, 200: 2.0, 300: 1.0}), rec("2:2", {100: 3.0, 200: 2.0, 300: 1.0})])
RED.append("the largest candidate" in g["pair.lane.rb_gu.source"][0])
print("RED  best at the largest of a list of 3: the source row says so: %s" % ("check ok" if RED[-1] else "check BAD"))
g = run_hand([rec("1:1", {100: 3.0, 200: 1.0, 300: 2.0}), rec("2:2", {100: 3.0, 200: 1.0, 300: 2.0})])
RED.append("candidate" not in g["pair.lane.rb_gu.source"][0].split("least sum of ms over 2 type pairs", 1)[1])
print("RED  best inside the list: no end note: %s" % ("check ok" if RED[-1] else "check BAD"))
g = run_hand(hand([1.0, 1.1], [5.0, 3.0]))
RED.append(g.get("pair.lane.rb_gu", [None])[0] == 200)
print("RED  sum rule: A prefers 100 (1.0 against 1.1), B prefers 200 (3.0 against 5.0): the sum chooses 200: %s" % ("check ok" if RED[-1] else "check BAD"))
g = run_hand(hand([1.0, 2.0], [2.0, 1.0]))
RED.append(g.get("pair.lane.rb_gu", [None])[0] == 100)
print("RED  tie of the sums goes to the least rb (100): %s" % ("check ok" if RED[-1] else "check BAD"))

shutil.rmtree(T, ignore_errors=True)
if not all(RED):
    BAD += 1
print("lane_rb RED: %d checks (hand-made rows; they do not count)" % len(RED))
print("lane_rb selftest: %d checks, %d bad; %s" % (N, BAD, "PASS" if BAD == 0 else "FAIL"))
sys.exit(1 if BAD else 0)
