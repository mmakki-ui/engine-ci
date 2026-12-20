#!/usr/bin/env python3
"""k16_summary.py RESULT_DIR [--control DIR] [--records FILE] [--tol PCT] [--clock-pct PCT] - the rows of the K16 gate kit. ASD-STE100.
Input: RESULT_DIR/k16-plan.tsv (written by the job: label|kind|role|point|slots|group|class), RESULT_DIR/legs/LABEL/leg.log (the result line of the
driver) and RESULT_DIR/legs/LABEL/*.env.gpu (busy SM clock), RESULT_DIR/gates.tsv, RESULT_DIR/lane.tsv.
Rows: KEY1 to KEY4 (the 4 key checks of the step 16 text of FABLE-RULING-5DEC-ESC.md section (c); data file ref-keys.tsv), KEYP (the two legs of a pair on the same build: equal keys),
REPEAT (two legs of one lever: equal keys), SPEED (B against A:
each metric no worse than the old leg by more than the tolerance; the compare is VOID when the busy SM clocks differ by more than the clock band),
LANE (jobs > 0 on a leg whose route chose the CPU), THERMAL (gate_ok of each leg). The control of a leg with no old leg in the job: the record file
(k16-records.json) or, with --control, the same label stem of another result folder.
Exit 0: no FAIL row. Exit 1: a FAIL row. Exit 5: no plan or no leg record (NO VERDICT). Exit 2: a bad ref-keys.tsv.
The 4 key checks (step 16, ruling (c)): (1) each old-binary leg = the key of its set v16 record (ref-keys.tsv row binary old, else k16-records.json); (2) each one-build leg of class A =
its reference key (ref-keys.tsv row binary one); a dimension with no reference row takes the key of its first leg (the gate job: control folder, else the first leg of the job), and each later leg
of that dimension must equal it; (3) plain key (role k16plain: the whole set with STRATA_ONE_LANE=0 and STRATA_ONE_ROUTE=off) = lane key in each dimension; (4) a class B leg passes by the class B test (PLAN 19.12.5: the key repeats in two legs).
--dry PLANFILE: print the 4 checks for the legs of a plan file (the DRY line form of the job) and exit 0. --refkeys FILE: another ref-keys.tsv."""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
a = sys.argv[1:]
if not a:
    sys.exit("usage: k16_summary.py RESULT_DIR [--control DIR] [--records FILE] [--tol PCT] [--clock-pct PCT]")
res = a[0]


def opt(n, d):
    return a[a.index(n) + 1] if n in a else d


TOL = float(opt("--tol", "2.24"))      # score.py:1980 docstring: ink oldfork bar 2.24 % at one valid ABBA block (c x noise unit x sqrt(ref / blocks)); no record sets a single A/B pair bar
CLK = float(opt("--clock-pct", "2.0"))  # score.py:1803 a_clock_pct [E]: no record sets the limit
REC = json.load(open(opt("--records", os.path.join(HERE, "k16-records.json"))))
CTRL = opt("--control", "")
REFK = opt("--refkeys", os.path.join(HERE, "ref-keys.tsv"))
PT_DIM = {"8k": ("8K", "rt8k"), "cut8": ("64K", "cut8"), "64k": ("64K", "long"), "128k": ("128K", "ctx128"), "n2": ("N2", "ms"), "n4": ("N4", "ms")}      # kit point -> (dimension, replay) of ref-keys.tsv
ONE_ROLES = ("k16one", "k16aot")      # the roles of the one build (and the generated build); ref = the old binary; k16plain = the one build with the whole set and LANE=0, ROUTE=off (plain, L0 form)


def load_refkeys(path):
    """rows of ref-keys.tsv: (model, dimension, key, job, leg, binary, replay). A bad row exits 2 (no guess)."""
    rows = []
    try:
        lines = open(path, encoding="utf-8").read().splitlines()
    except OSError as e:
        print("k16_summary.py: cannot read %s: %s" % (path, e)); sys.exit(2)
    for n, ln in enumerate(lines, 1):
        if not ln.strip() or ln.startswith("#"):
            continue
        c = ln.split(chr(9))
        if len(c) != 7 or not re.fullmatch(r"[0-9a-f]{16}", c[2]) or c[5] not in ("one", "old"):
            print("k16_summary.py: %s:%d is not a row of 7 fields with a 16 hex key and binary one or old" % (path, n)); sys.exit(2)
        rows.append(dict(zip(("model", "dim", "key", "job", "leg", "binary", "replay"), c)))
    return rows


RK = load_refkeys(REFK)


def ref_key(pt, binary):
    """(key, source text) of the reference row for a kit point and a binary (one or old), or (None, None)."""
    dr = PT_DIM.get(pt)
    if not dr:
        return None, None
    for r in RK:
        if r["model"] == "inkling2" and r["dim"] == dr[0] and r["replay"] == dr[1] and r["binary"] == binary:
            return r["key"], "ref-keys.tsv row %s %s (%s %s)" % (r["dim"], r["binary"], r["job"], r["leg"])
    return None, None


def old_key(pt):
    """the key of an old-binary leg: ref-keys.tsv (binary old) first, then the record file k16-records.json (v16 record)."""
    k, s = ref_key(pt, "old")
    if k:
        return k, s
    if pt == "128k" and REC.get("old_128k", {}).get("key"):
        return REC["old_128k"]["key"], "k16-records.json old_128k (%s)" % REC["old_128k"].get("source", "record")
    r = REC["points"].get(pt)
    if r and r.get("key") and not r.get("key_not_old"):      # key_not_old: the record key is a one-build key (n4: v7c leg), never an old-binary key: no check 1 on it (review MAJOR)
        return r["key"], "k16-records.json point %s (%s)" % (pt, REC.get("short", "record"))
    return None, None


def dry_checks(planfile):
    """--dry: the 4 key checks for the legs of the plan, one DRY line each, the form of the DRY lines of the job."""
    pl = []
    for ln in open(planfile):
        c = ln.rstrip(chr(10)).split("|")
        if len(c) >= 7 and c[0] and not c[0].startswith("#"):
            pl.append(dict(zip(("lab", "kind", "role", "pt", "slots", "grp", "cls"), c[:7])))
    old = [p for p in pl if p["role"] == "ref"]
    one = [p for p in pl if p["role"] in ONE_ROLES and p["cls"] == "A"]
    plain = [p for p in pl if p["role"] == "k16plain"]
    clb = [p for p in pl if p["role"] in ONE_ROLES and p["cls"] == "B"]
    o = []
    o.append("DRY  key check 1 (each old-binary leg = the key of its set v16 record): %d legs: %s" % (len(old), ", ".join("%s=%s" % (p["lab"], (old_key(p["pt"])[0] or "no record")) for p in old) or "none in this mode"))
    seen, parts = set(), []
    for p in one:
        if p["pt"] in seen:
            continue
        seen.add(p["pt"]); k, _ = ref_key(p["pt"], "one")
        parts.append("%s=%s" % (p["pt"], k if k else "first leg of the dimension"))
    o.append("DRY  key check 2 (each one-build leg of class A = its reference key of ref-keys.tsv; no row = the key of the first leg, each later leg equal): %d legs: %s" % (len(one), ", ".join(parts) or "none in this mode"))
    o.append("DRY  key check 3 (plain key = lane key in each dimension): %d plain legs: %s" % (len(plain), ", ".join("%s against the lane leg of %s" % (p["lab"], p["pt"]) for p in plain) or "none in this mode"))
    o.append("DRY  key check 4 (a class B leg passes by the class B test: the key repeats in two legs of the lever): %d legs: %s" % (len(clb), ", ".join(p["lab"] for p in clb) or "none in this mode"))
    print(chr(10).join(o)); sys.exit(0)


if "--dry" in a:
    dry_checks(opt("--dry", ""))


def result_line(d):
    try:
        t = open(os.path.join(d, "leg.log"), errors="replace").read()
    except OSError:
        return None
    ls = [x for x in t.splitlines() if re.match(r"^[^ ]+: (PASS|FAIL) \|", x)]
    return ls[-1] if ls else None


def metrics(ln):
    """read tok/s, write (ms a token or tok/s), task s, key from the result line of ink_replay.py (8K, 64K, 128K) or ink_ms.py (N2, N4)."""
    m = {"key": None, "rd": None, "w_ms": None, "w_tps": None, "task": None}
    if not ln:
        return m
    k = re.search(r"\| answers ([0-9a-f]{16})", ln)
    m["key"] = k.group(1) if k else None
    r = re.search(r"read \d+ tok in [\d.]+ ms \(([\d.]+) tok/s\)", ln) or re.search(r"read \d+ tok, ([\d.]+) tok/s", ln)
    m["rd"] = float(r.group(1)) if r else None
    w = re.search(r"write \d+ tok, ([\d.]+) ms a token", ln)
    m["w_ms"] = float(w.group(1)) if w else None
    w2 = re.search(r"write \d+ tok, ([\d.]+) tok/s", ln)
    m["w_tps"] = float(w2.group(1)) if w2 else None
    t = re.search(r"task ([\d.]+) ms", ln)
    t2 = re.search(r"task ([\d.]+) s", ln)
    m["task"] = float(t.group(1)) / 1000.0 if t else (float(t2.group(1)) if t2 else None)
    return m


def busy_clock(d):
    """mean SM MHz of the env.gpu rows with util >= 50 % (score.py:178 busy_util default 50.0; columns of score.py:2376)."""
    f = [x for x in os.listdir(d) if x.endswith(".env.gpu")] if os.path.isdir(d) else []
    s = n = 0
    for x in f:
        for ln in open(os.path.join(d, x), errors="replace"):
            c = [y.strip() for y in ln.split(",")]
            if len(c) < 8:
                continue
            try:
                sm = float(c[3].split()[0]); ut = float(c[6].split()[0])
            except (ValueError, IndexError):
                continue
            if ut >= 50.0 and sm > 0:
                s += sm; n += 1
    return (s / n) if n else None


plan = []
pf = os.path.join(res, "k16-plan.tsv")
if os.path.isfile(pf):
    for ln in open(pf):
        c = ln.rstrip("\n").split("|")
        if len(c) >= 7 and c[0] and not c[0].startswith("#"):
            plan.append(dict(zip(("lab", "kind", "role", "pt", "slots", "grp", "cls"), c[:7])))
if not plan:
    print("K16 VERDICT: NO VERDICT (no k16-plan.tsv in %s; a fault, not a lever result)" % res); sys.exit(5)

legs = {}
for p in plan:
    d = os.path.join(res, "legs", p["lab"])
    ln = result_line(d)
    legs[p["lab"]] = dict(p, m=metrics(ln), clk=busy_clock(d), ran=os.path.isdir(d), line=ln)
rows, fail, nodata = [], 0, 0


def row(name, word, text):
    global fail
    rows.append("ROW %s: %s | %s" % (name, word, text))
    if word == "FAIL":
        fail += 1


def ctrl_for(L):
    """the control metrics of a leg: an anchor leg of the same point in this job, else the control folder, else the record file."""
    for q in legs.values():
        if q["pt"] == L["pt"] and q["grp"] == L["grp"] and q["kind"] == "anchor" and q["m"]["key"]:
            return q["m"], q["clk"], "old leg %s of this job" % q["lab"]
    if CTRL:
        for stem in (L["pt"] + "-B1", "lv-ab1-%s-B1" % L["pt"]):
            d = os.path.join(CTRL, "legs", stem)
            ln = result_line(d)
            if ln:
                return metrics(ln), busy_clock(d), "control leg %s of %s" % (stem, os.path.basename(CTRL.rstrip("/")))
    r = REC["points"].get(L["pt"])
    if r:
        return r, None, "%s point %s" % (REC.get("short", "record"), L["pt"])
    return None, None, None


def dims(pt):
    return [("write", "w_ms", False), ("write", "w_tps", True), ("read", "rd", True), ("task", "task", False)]


for lab, L in legs.items():
    if L["kind"] == "anchor":      # the old or hand leg is the control, not a subject of a row
        continue
    pt = L["pt"]
    if not L["ran"]:
        rows.append("ROW %s: NO DATA | the leg did not run (no folder); a slot with no value or a key not in the binary" % lab); nodata += 1
        continue
    m = L["m"]
    if m["key"] is None:
        row("RESULT %s" % lab, "FAIL" if L["kind"] != "other" else "REPORT", "no result line or no answers key in leg.log")
        continue
    if L["grp"] in ("PL", "BIS"):      # B10: the group BIS (bisect legs) has key rows only, no speed row; a plain leg (lane off) is a key leg only (check 3): no speed row against the old leg
        continue
    cm, cclk, src = ctrl_for(L)
    if cm is None:
        rows.append("ROW SPEED %s: REPORT | no control leg and no record for point %s" % (lab, pt)); continue
    clkv = ""
    if L["clk"] and cclk:
        dc = 100.0 * (L["clk"] - cclk) / cclk
        clkv = "busy SM %.0f against %.0f MHz (%+.2f %%, band %.1f %%)" % (L["clk"], cclk, dc, CLK)
        void = abs(dc) > CLK
    else:
        clkv = "no busy clock for one side (record bar or no env.gpu): compare is a REPORT of the raw ratio"
        void = None
    for nm, key, hi in dims(pt):
        v, c = m.get(key), cm.get(key)
        if v is None or c is None:
            continue
        d = 100.0 * (v - c) / c
        worse = (-d if hi else d)      # positive = B worse than A
        unit = {"w_ms": "ms a token", "w_tps": "tok/s", "rd": "tok/s", "task": "s"}[key]
        txt = "%s %.3f against %.3f %s (%+.2f %%, worse positive %+.2f %%, tol %.2f %%); %s; %s" % (key, v, c, unit, d, worse, TOL, src, clkv)
        if void is None:
            rows.append("ROW SPEED %s %s: REPORT | %s" % (lab, nm, txt))
        elif void:
            rows.append("ROW SPEED %s %s: VOID | %s" % (lab, nm, txt)); nodata += 1
        else:
            row("SPEED %s %s" % (lab, nm), "FAIL" if worse > TOL else "PASS", txt)

# ---- the 4 key checks (step 16 text, ruling (c)). The old record key never decides a one-build leg: the U6 fix (class FIX-R) changes the sum order.
def first_key(pt, role_in):
    """the key of the first leg of a dimension: the control folder (leg pt-B1 of the gate job) when the control is a folder, else the first one-build class A leg of this job."""
    if CTRL and role_in:
        for stem in ("%s-B1" % pt,):
            ln = result_line(os.path.join(CTRL, "legs", stem))
            if ln:
                k = metrics(ln)["key"]
                if k:
                    return k, "control leg %s of %s" % (stem, os.path.basename(CTRL.rstrip("/")))
    for q in legs.values():
        if q["pt"] == pt and q["role"] in ONE_ROLES and q["cls"] == "A" and q["m"]["key"]:
            return q["m"]["key"], "first leg %s of this job" % q["lab"]
    return None, None


for lab, L in legs.items():
    pt, k = L["pt"], L["m"]["key"]
    if not L["ran"]:
        continue      # the NO DATA row of the leg is given in the loop above (anchor legs: no row)
    if k is None:
        if L["role"] in ("ref", "k16plain") or (L["role"] in ONE_ROLES and L["cls"] == "A"):
            row("KEY0 %s" % lab, "FAIL", "no answers key in leg.log: the key checks cannot run on this leg")
        continue
    if L["role"] == "ref":      # check 1
        ek, es = old_key(pt)
        if ek is None:
            rows.append("ROW KEY1 %s: REPORT | key %s; no old key (ref-keys.tsv, k16-records.json) for point %s" % (lab, k, pt))
        else:
            row("KEY1 %s" % lab, "PASS" if k == ek else "FAIL", "old-binary key %s against %s: %s" % (k, ek, es))
    elif L["role"] in ONE_ROLES and L["cls"] == "A":      # check 2
        ek, es = ref_key(pt, "one")
        if ek is None:
            ek, es = first_key(pt, L["role"] in ONE_ROLES)
            if ek is not None and es.startswith("first leg %s " % lab):
                row("KEY2 %s" % lab, "PASS", "key %s is the key of the first leg of dimension %s (no reference row; later legs must equal it)" % (k, pt)); continue
        if ek is None:
            rows.append("ROW KEY2 %s: REPORT | key %s; no reference row and no first leg for point %s" % (lab, k, pt))
        else:
            row("KEY2 %s" % lab, "PASS" if k == ek else "FAIL", "one-build key %s against %s: %s (class A: equal)" % (k, ek, es))
        for q in legs.values():      # the two legs of a pair on the same build: equal (the identity of the switch)
            if q["kind"] == "anchor" and q["role"] == L["role"] and q["pt"] == pt and q["grp"] == L["grp"] and q is not L and q["m"]["key"]:
                row("KEYP %s %s" % (q["lab"], lab), "PASS" if q["m"]["key"] == k else "FAIL", "keys %s and %s (pair on the same build, class A: equal)" % (q["m"]["key"], k))
    elif L["role"] == "k16plain":      # check 3
        lk = None
        for q in legs.values():
            if q["pt"] == pt and q["role"] == "k16one" and q["grp"] == "P" and q["kind"] == "lever" and q["m"]["key"]:
                lk = (q["m"]["key"], q["lab"]); break
        if lk is None:
            rows.append("ROW KEY3 %s: REPORT | plain key %s; no lane leg of point %s in this job" % (lab, k, pt))
        else:
            row("KEY3 %s" % lab, "PASS" if k == lk[0] else "FAIL", "plain key %s against lane key %s of leg %s (plain = lane)" % (k, lk[0], lk[1]))
# bisect_add.py (unit B10-K, 5 Dec 2026): summary add file of the bisect jobs ink-b10-<tag>-1 (FABLE-RULING-REGR-5DEC.md section 25 item 4). ASD-STE100.
# mk_k16b.py inserts this text into k16_summary.py before the line "bl = {}" and replaces the word ink-one-v7v and box. Names used: rows, legs, res, nodata, HERE, os, re (k16_summary.py).
# Rows: BISECT LEG (key, equal or different to leg 1, write tok/s, read tok/s, lane facts) for each leg that ran, and one BISECT POINT row: MOVES at leg i, CLEAN, or NO DATA / NO VERDICT.
# The stop rule is read from b10_stop.py beside this file (one source with the job).
import importlib.util as _iu
_BP = "ink-one-v7v"; _BF = "ci-host"
_bs = _iu.spec_from_file_location("b10_stop", os.path.join(HERE, "b10_stop.py")); _bm = _iu.module_from_spec(_bs); _bs.loader.exec_module(_bm)
_BL = [L for L in legs.values() if L["grp"] == "BIS"]
_BL.sort(key=lambda L: int(re.sub(r"\D", "", L["lab"].split("-B")[-1]) or 0))
if _BL:
    _BLANE = {}
    if os.path.isfile(os.path.join(res, "lane.tsv")):
        for _ln in open(os.path.join(res, "lane.tsv")):
            _c = _ln.rstrip("\n").split("\t")
            if len(_c) >= 5:
                _BLANE[_c[0]] = "jobs_gu %s, jobs_dn %s, route n_cpu %s" % (_c[1], _c[2], _c[3])
    _bkeys, _bdone = [], []
    for _i, _L in enumerate(_BL, 1):
        if not _L["ran"]:
            continue
        _k = _L["m"]["key"]; _bkeys.append(_k or "none"); _bdone.append(_L)
        _w = _L["m"]["w_tps"]; _wm = _L["m"]["w_ms"]
        _wtxt = ("%.2f tok/s" % _w) if _w is not None else (("%.3f ms a token" % _wm) if _wm is not None else "not readable")
        _rtxt = ("%.1f tok/s" % _L["m"]["rd"]) if _L["m"]["rd"] is not None else "not readable"
        rows.append("ROW BISECT LEG %s: REPORT | package %s, form %s, leg %d: key %s (%s); write %s; read %s; %s" % (
            _L["lab"], _BP, _BF, len(_bkeys), _k or "NONE", ("the first key" if len(_bkeys) == 1 else ("EQUAL to leg 1" if _k == _bkeys[0] else "DIFFERENT from leg 1 (%s)" % _bkeys[0])), _wtxt, _rtxt, _BLANE.get(_L["lab"], "no lane row")))
    _fp = os.path.join(res, "k16-plan.full.tsv")      # the job keeps the full plan (the legs after a stop are not in k16-plan.tsv); no full file = every leg of the plan ran or the summary runs on a plain plan
    _cap = len([x for x in open(_fp) if x.strip() and "|" in x]) if os.path.isfile(_fp) else len(_BL)
    if not _bkeys:
        rows.append("ROW BISECT POINT %s: NO DATA | no leg ran" % _BP); nodata += 1
    else:
        _bw, _brc, _bt = _bm.decide(_bkeys, _cap)
        if _bw == "MOVES":
            _bi = int(_bt.split()[1])
            rows.append("ROW BISECT POINT %s: REPORT | MOVES at leg %d: key %s against %s of leg 1 (form %s); the job stopped there, %d of %d legs ran; the keys in order: %s" % (_BP, _bi, _bkeys[_bi - 1], _bkeys[0], _BF, len(_bkeys), _cap, ", ".join(_bkeys)))
        elif _bw == "CLEAN":
            rows.append("ROW BISECT POINT %s: REPORT | CLEAN: %d later keys equal the key %s of leg 1 in %d legs (form %s; n = %d from (1 - 1/4)^n <= 0.05); the keys in order: %s" % (_BP, len(_bkeys) - 1, _bkeys[0], len(_bkeys), _BF, len(_bkeys) - 1, ", ".join(_bkeys)))
        elif _bw == "NOKEY":
            rows.append("ROW BISECT POINT %s: NO DATA | NO VERDICT: leg %s has no answers key (the keys in order: %s)" % (_BP, _bt.split()[1], ", ".join(_bkeys))); nodata += 1
        else:
            rows.append("ROW BISECT POINT %s: NO DATA | only %d of %d legs ran and the %d keys are equal: not CLEAN (the job ended early); keys %s" % (_BP, len(_bkeys), _cap, len(_bkeys), ", ".join(_bkeys))); nodata += 1

bl = {}
for lab, L in legs.items():      # check 4: class B legs, the class B test (1): the key repeats in two legs of the lever
    if L["role"] in ONE_ROLES and L["cls"] == "B" and L["kind"] == "lever" and L["ran"]:
        bl.setdefault((L["pt"], L["role"], L["slots"], L["grp"]), []).append(L)
for kk, v in bl.items():
    ks = [x["m"]["key"] for x in v]
    if len(v) < 2:
        rows.append("ROW KEY4 %s: REPORT | key %s; one leg only: the class B test (1) needs a second leg with the same words" % (v[0]["lab"], ks[0]))
    elif None in ks:
        row("KEY4 %s" % v[0]["lab"], "FAIL", "a class B leg has no answers key")
    else:
        rk, _ = ref_key(kk[0], "one")
        row("KEY4 %s %s" % (v[0]["lab"], v[1]["lab"]), "PASS" if len(set(ks)) == 1 else "FAIL", "class B test (1): keys %s (the key repeats in two legs of the lever); against the reference %s: a report" % (", ".join(ks), rk or "none"))

seen = {}
for lab, L in legs.items():      # repeat rows: two legs of one point and one lever (same slots, same role, kind lever)
    if L["kind"] != "lever" or not L["m"]["key"] or L["grp"] == "BIS":      # B10: a bisect point has its own rows (BISECT LEG, BISECT POINT); a different key is a finding, not a FAIL row
        continue
    k = (L["pt"], L["role"], L["slots"], L["grp"])
    if k in seen:
        row("REPEAT %s %s" % (seen[k][0], lab), "PASS" if seen[k][1] == L["m"]["key"] else "FAIL", "keys %s and %s (the key repeats in two legs of the lever)" % (seen[k][1], L["m"]["key"]))
    else:
        seen[k] = (lab, L["m"]["key"])

lp = os.path.join(res, "lane.tsv")
if os.path.isfile(lp):
    for ln in open(lp):
        c = ln.rstrip("\n").split("\t")
        if len(c) >= 5:
            lab, gu, dn, cpu, key = c[:5]
            if cpu in ("na", ""):      # REGR ruling section 3, item 6: a missing route field is NOT a number
                rows.append("ROW LANE %s: REPORT | route n_cpu not readable (no route object in the [one-core] STATE line of the leg log); lane jobs_gu %s" % (lab, gu)); continue
            try:
                jobs = int(gu or 0) + int(dn or 0); ncpu = int(cpu or 0)
            except ValueError:
                rows.append("ROW LANE %s: REPORT | not readable: no number in %s" % (lab, c)); continue
            if ncpu > 0:
                row("LANE %s" % lab, "PASS" if jobs > 0 else "FAIL", "route n_cpu %d, lane jobs %d (jobs must be above 0)" % (ncpu, jobs))
            else:
                rows.append("ROW LANE %s: REPORT | route chose no CPU expert (n_cpu %s); lane jobs %d" % (lab, cpu, jobs))
gp = os.path.join(res, "gates.tsv")
if os.path.isfile(gp):
    g = [ln for ln in open(gp) if ln.strip()]
    bad = [ln.split("\t")[0] for ln in g if "gate_ok=0" in ln]
    rows.append("ROW THERMAL: %s | %d start gates, %d not met%s" % ("PASS" if not bad else "REPORT", len(g), len(bad), (": " + ", ".join(bad)) if bad else ""))
print("\n".join(rows))
word = "FAIL" if fail else ("PASS" if not nodata else "PASS (with %d NO DATA / VOID rows)" % nodata)
print("K16 VERDICT: %s | %d FAIL rows, %d NO DATA or VOID rows, tol %.2f %%, clock band %.1f %% (both from score.py, see the header)" % (word, fail, nodata, TOL, CLK))
sys.exit(1 if fail else 0)
