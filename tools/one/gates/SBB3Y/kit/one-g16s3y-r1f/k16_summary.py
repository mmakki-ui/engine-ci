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
        if q["pt"] == L["pt"] and q["grp"] in (L["grp"], "BASE") and q["kind"] == "anchor" and q["m"]["key"]:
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
    if L["grp"] == "PL":      # a plain leg (lane off) is a key leg only (check 3): no speed row against the old leg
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
            row("SPEED %s %s" % (lab, nm), ("REPORT" if L["grp"] in ("T4", "T6", "T7", "T8", "S", "K", "X", "Y", "R", "N1") else "FAIL") if worse > TOL else "PASS", txt)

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
import difflib, glob      # W11 early data probe (REGR ruling sections 12 B, 13 item 2): the probe legs against the box-file legs of the SAME package (the folder named in probe.ref)
_PR = os.path.join(HERE, "probe.ref")
if os.path.exists(_PR):
    _pat = open(_PR, encoding="utf-8").read().strip()
    _cand = sorted(glob.glob(_pat)); _base = _cand[-1] if _cand else None
    _NORM = re.compile(r'/[^"\s,]*/(one-profile\.txt|pair-[^"\s,]*\.txt|one-alias\.txt)')

    def _err(d, lab):
        fs = glob.glob(os.path.join(d, "legs", lab, "*.err"))
        return open(fs[0], errors="replace").read() if fs else None

    def _load(txt):      # the load lines: [one-params] SET and RESOLVE, [one-core] ALIAS, [one-drafter]; the 3 data paths by file name; the fnv hash of RESOLVE out (it holds the paths)
        out = []
        for ln in txt.splitlines():
            if (ln.startswith("[one-params] ") and ('"tp":"SET"' in ln or '"tp":"RESOLVE"' in ln)) or (ln.startswith("[one-core] ") and '"tp":"ALIAS"' in ln) or ln.startswith("[one-drafter] "):
                if '"name":"STRATA_ONE_ALIAS"' in ln and '"tp":"SET"' in ln:
                    continue      # the probe sets this row on purpose; the baseline has none
                ln = _NORM.sub(lambda m: "<" + m.group(1) + ">", ln)
                out.append(re.sub(r'"fnv":"[0-9a-f]+"', '"fnv":"-"', ln))
        return out

    def _states(txt):
        r = {}
        for ln in txt.splitlines():
            m = re.match(r"\[one-lane\] STATE (\{.*\})", ln)
            if m:
                try:
                    j = json.loads(m.group(1)); r.setdefault("lane", []).append((j.get("on"), j.get("via"), j.get("why"), j.get("jobs_gu"), j.get("jobs_dn")))
                except ValueError:
                    pass
            m = re.match(r"\[one-core\] STATE .*?(\"route\": *\{[^}]*\})", ln)
            if m:
                r["route"] = re.sub(r"\s+", "", m.group(1))
        return r

    def _lanes(d):
        r = {}
        fp = os.path.join(d, "lane.tsv")
        if os.path.isfile(fp):
            for ln in open(fp):
                c = ln.rstrip("\n").split("\t")
                if len(c) >= 5:
                    r[c[0]] = tuple(c[1:4])
        return r

    if _base is None:
        rows.append("ROW PROBE base: REPORT | no baseline folder for %s (the box-file legs of the same package have not run): the data probe rows are not scored" % _pat)
    else:
        rows.append("ROW PROBE base: REPORT | baseline = %s (box-file legs of the same package)" % _base)
        _bl = _lanes(_base); _pl = _lanes(res)
        for lab, L in legs.items():
            if not L["ran"] or L["role"] != "k16one":
                continue
            pe, be = _err(res, lab), _err(_base, lab)
            if pe is None or be is None:
                rows.append("ROW PROBE %s: REPORT | no .err in the probe or the baseline leg folder: load line diff, STATE and via rows not readable" % lab); continue
            a_, b_ = _load(be), _load(pe)
            d = [x for x in difflib.unified_diff(a_, b_, "baseline", "probe", lineterm="", n=0) if not x.startswith(("---", "+++", "@@"))]
            rows.append("ROW PROBE LOADDIFF %s: REPORT | %s | %d baseline lines, %d probe lines, %d differing%s" % (lab, "PASS (empty)" if not d else "FLAG (not empty)", len(a_), len(b_), len(d), ("; first: " + " || ".join(x[:150] for x in d[:6])) if d else ""))
            ps, bs = _states(pe), _states(be)
            lane_eq = ps.get("lane") == bs.get("lane") and _pl.get(lab) == _bl.get(lab)
            rows.append("ROW PROBE STATE %s: REPORT | %s | [one-lane] STATE (on, via, why, jobs_gu, jobs_dn) probe %s baseline %s; lane.tsv (jobs_gu, jobs_dn, n_cpu) probe %s baseline %s; route object %s" % (
                lab, "PASS (equal)" if lane_eq else "FLAG (differs)", ps.get("lane"), bs.get("lane"), _pl.get(lab), _bl.get(lab), "equal" if ps.get("route") == bs.get("route") else "DIFFERS probe %s baseline %s" % (ps.get("route"), bs.get("route"))))
            _al = lambda t: set(re.findall(r'"tp":"ALIAS","name":"([^"]+)","value":"[^"]*","from":"([^"]+)"', t))
            newal = sorted(_al(pe) - _al(be)); newvia = sorted(set(x[1] for x in ps.get("lane", []) if x[1] == "one") - set(x[1] for x in bs.get("lane", []) if x[1] == "one"))
            rows.append("ROW PROBE VIA %s: REPORT | %s | via-one paths new in the probe: %s; alias rows new in the probe: %s" % (lab, "PASS (none new)" if not newal and not newvia else "FLAG (new via-one path or alias row: name the alias row)", newvia or "none", ", ".join("%s<-%s" % x for x in newal[:12]) or "none"))
for lab, L in legs.items():      # PRODUCT-FORM smoke (REGR 20 item 4, 18 item 3): the leg log holds exactly ONE [one-params] RESOLVE line, family loop-moe, set 6; family unknown = FAULT (a FAIL row)
    if not L["ran"] or L["role"] != "k16one":
        continue
    _fs = glob.glob(os.path.join(res, "legs", lab, "*.err"))
    if not _fs:
        rows.append("ROW SMOKE RESOLVE %s: REPORT | no .err in the leg folder: the RESOLVE line is not readable" % lab); continue
    _rl = re.findall(r'\[one-params\][^\n]*"tp":"RESOLVE"[^\n]*', open(_fs[0], errors="replace").read())
    _fam = [(re.search(r'"family":"([^"]*)"', x) or [None, "none"])[1] for x in _rl]
    _set = [int((re.search(r'"set":(\d+)', x) or [None, -1])[1]) for x in _rl]
    if not _rl:
        row("SMOKE RESOLVE %s" % lab, "FAIL", "no RESOLVE line in the leg log: the hub did not run (FAULT)")
    elif "unknown" in _fam:
        row("SMOKE RESOLVE %s" % lab, "FAIL", "FAULT: a RESOLVE line says family unknown (lines: family %s, set %s)" % (_fam, _set))
    elif len(_rl) == 1 and _fam[0] == "loop-moe" and _set[0] == 6:
        row("SMOKE RESOLVE %s" % lab, "PASS", "exactly one RESOLVE line, family loop-moe, set 6")
    else:
        rows.append("ROW SMOKE RESOLVE %s: REPORT | FLAG: %d RESOLVE line(s), families %s, sets %s (want exactly one line, loop-moe, set 6)" % (lab, len(_rl), _fam, _set))
# lvcmp_add.py (unit SBB2, 5 Dec 2026; used by the kits kit2 of sbb2 and x5/LV1/kit): summary add file for the SAME-JOB lever compare. ASD-STE100.
# The makers insert this text into k16_summary.py before the line "bl = {}" (form of x5/G16R/narrow_add.py). Names used: legs, rows, TOL, CLK (k16_summary.py).
# Base legs: plan rows with kind anchor, group BASE, role k16one (the one build with the set and no slot). Lever legs: kind lever, any other group, at a point that has base legs.
# For each (point, group) the row compares the MEAN of the lever legs with the MEAN of the base legs of the point (ABBA mean when the plan has A ... A) in each dimension.
# Word of the text: GAIN (better than the tolerance), LOSS (worse than the tolerance), FLAT (inside the tolerance), VOID (the busy SM clocks differ by more than the clock band). All rows are REPORT rows:
# a loss is a measured row and not a FAIL (FABLE-RULING-REGR-5DEC.md section 28 item 2: "a loss = a measured row, not in the set").
_LVD = (("w_ms", "write ms a token", False), ("w_tps", "write tok/s", True), ("rd", "read tok/s", True), ("task", "task s", False))


def _lvmean(_xs):
    _xs = [x for x in _xs if x is not None]
    return (sum(_xs) / len(_xs)) if _xs else None


_lvbase, _lvgrp = {}, {}
for _l, _L in legs.items():
    if not _L["ran"] or not _L["m"]["key"]:
        continue
    if _L["grp"] == "BASE" and _L["kind"] == "anchor":
        _lvbase.setdefault(_L["pt"], []).append(_L)
for _l, _L in legs.items():
    if _L["ran"] and _L["m"]["key"] and _L["kind"] == "lever" and _L["pt"] in _lvbase and _L["grp"] != "BASE":
        _lvgrp.setdefault((_L["pt"], _L["grp"]), []).append(_L)
for _pt in sorted(_lvbase):
    _bk = sorted(set(x["m"]["key"] for x in _lvbase[_pt]))
    rows.append("ROW LVBASE %s: REPORT | %d base leg(s) %s, keys %s%s" % (_pt, len(_lvbase[_pt]), ", ".join(x["lab"] for x in _lvbase[_pt]), ", ".join(_bk), "" if len(_bk) == 1 else " (the base keys DIFFER: a repeat fault of the base)"))
for (_pt, _gp), _ls in sorted(_lvgrp.items()):
    _bs = _lvbase[_pt]
    _kk = sorted(set(x["m"]["key"] for x in _ls))
    _kt = "lever keys %s against base keys %s: %s" % (", ".join(_kk), ", ".join(sorted(set(x["m"]["key"] for x in _bs))), "EQUAL" if _kk == sorted(set(x["m"]["key"] for x in _bs)) else "DIFFERENT")
    _cb = _lvmean([x["clk"] for x in _bs]); _cl = _lvmean([x["clk"] for x in _ls])
    _void = None
    if _cb and _cl:
        _dc = 100.0 * (_cl - _cb) / _cb; _void = abs(_dc) > CLK
        _ct = "busy SM %.0f against %.0f MHz (%+.2f %%, band %.1f %%)" % (_cl, _cb, _dc, CLK)
    else:
        _ct = "no busy clock for one side"
    for _key, _nm, _hi in _LVD:
        _vb = _lvmean([x["m"].get(_key) for x in _bs]); _vl = _lvmean([x["m"].get(_key) for x in _ls])
        if _vb is None or _vl is None or _vb == 0:
            continue
        _d = 100.0 * (_vl - _vb) / _vb; _w = (-_d if _hi else _d)
        _word = "VOID (clock)" if _void else ("GAIN" if _w < -TOL else ("LOSS" if _w > TOL else "FLAT"))
        rows.append("ROW LVCMP %s %s %s: REPORT | %s: %s %.3f against base %.3f (%+.2f %%, worse positive %+.2f %%, tol %.2f %%); %d lever leg(s) (%s) against %d base leg(s) (%s) of the same job; %s; %s" % (_pt, _gp, _nm, _word, _nm, _vl, _vb, _d, _w, TOL, len(_ls), ", ".join(x["lab"] for x in _ls), len(_bs), ", ".join(x["lab"] for x in _bs), _ct, _kt))

# sbb3y_add.py (unit SBB3Y, 6 Dec 2026): summary add file of the job ink-g16-r1f-sbb3y-1 (FABLE-RULING-REGR-5DEC.md section 35 item 2). ASD-STE100.
# mk_k16s3y.py inserts this text into k16_summary.py after lvcmp_add.py and before the line "bl = {}". Names used: legs, rows, row, TOL, CLK, nodata (k16_summary.py), _lvmean (lvcmp_add.py).
# Rows: A KEYREPEAT 64k, Y KEY 64k (class B test 1), SBB3Y K 64k (the decision text for K = INK_ATPF), SBB3Y R n2 (task ms for each written token, not write tok/s; section 30 item 2), RF (NOT MEASURED when the plan has no R leg), N1 PAIR (old binary against the one build).
# The rows LVCMP of lvcmp_add.py also give Y and R against the A legs of the same job in every dimension (info).
import re as _re


def _s3legs(_pt, _pre):
    return [legs[_l] for _l in sorted(legs) if _l.startswith("%s-%s" % (_pt, _pre)) and legs[_l]["ran"] and legs[_l]["m"]["key"]]


def _s3clock(_ls, _bs):
    _cl = _lvmean([x["clk"] for x in _ls]); _cb = _lvmean([x["clk"] for x in _bs])
    if _cl and _cb:
        _dc = 100.0 * (_cl - _cb) / _cb
        return abs(_dc) <= CLK, "busy SM %.0f against %.0f MHz (%+.2f %%, band %.1f %%)" % (_cl, _cb, _dc, CLK)
    return None, "no busy clock for one side"


def _s3pct(_ls, _bs, _f):
    _vl = _lvmean([_f(x) for x in _ls]); _vb = _lvmean([_f(x) for x in _bs])
    if _vl is None or _vb in (None, 0):
        return None
    return 100.0 * (_vl - _vb) / _vb


def _s3tpt(_L):      # task ms for each written token from the result line (N legs: "write N tok", "task T s" or "task T ms")
    _ln = _L.get("line") or ""
    _w = _re.search(r"write (\d+) tok", _ln); _t = _re.search(r"task ([\d.]+) (ms|s)\b", _ln)
    if not _w or not _t or int(_w.group(1)) == 0:
        return None
    return float(_t.group(1)) * (1.0 if _t.group(2) == "ms" else 1000.0) / int(_w.group(1))


_a64, _y64 = _s3legs("64k", "A"), _s3legs("64k", "Y")
_ak = [x["m"]["key"] for x in _a64]; _yk = [x["m"]["key"] for x in _y64]
if len(_a64) >= 2:
    row("A KEYREPEAT 64k", "PASS" if len(set(_ak)) == 1 else "FAIL", "the A legs (the 64K set after sbb3) at 64K: keys %s (the key repeats in the 2 A legs)" % ", ".join(_ak))
else:
    rows.append("ROW A KEYREPEAT 64k: NO DATA | fewer than 2 A legs at 64K with a key"); nodata += 1
if len(_y64) >= 2:
    rows.append("ROW Y KEY 64k: REPORT | the Y legs (A + INK_ATPF=1) at 64K: keys %s (class B test 1: the key repeats): %s; against the A key %s: %s" % (", ".join(_yk), "REPEATS" if len(set(_yk)) == 1 else "DOES NOT REPEAT", _ak[0] if _ak else "none", "EQUAL" if _ak and set(_yk) == {_ak[0]} else "DIFFERENT (class B: a changed answer is expected)"))
else:
    rows.append("ROW Y KEY 64k: NO DATA | fewer than 2 Y legs at 64K with a key"); nodata += 1
if _a64 and _y64:
    _dt = _s3pct(_y64, _a64, lambda x: x["m"].get("task")); _dw = _s3pct(_y64, _a64, lambda x: x["m"].get("w_ms")); _dr = _s3pct(_y64, _a64, lambda x: x["m"].get("rd"))
    _ok, _ct = _s3clock(_y64, _a64); _rep = len(_y64) >= 2 and len(set(_yk)) == 1
    if _dt is None:
        _v = "NO DATA: no task number"
    elif _ok is False:
        _v = "VOID: the busy SM clocks differ by more than the band"
    elif not _rep:
        _v = "NO SET ROW: the Y key does not repeat in its 2 legs (class B test 1 fails)"
    elif _dt < -TOL:
        _v = "K = SET ROW AT 64K: task %+.2f %% against A, above the tolerance %.2f %%, inside the clock band, one key in the 2 Y legs; class B: quality verdict owed (one class B set arm at 64K)" % (_dt, TOL)
    elif _dt > TOL:
        _v = "LOSS: task %+.2f %% against A: a measured row, not in the set" % _dt
    else:
        _v = "FLAT on the set: task %+.2f %% against A, inside the tolerance %.2f %%: no row" % (_dt, TOL)
    rows.append("ROW SBB3Y K 64k: REPORT | %s; write ms %s, read %s (Y mean against A mean, %d Y legs, %d A legs); %s" % (_v, ("%+.2f %%" % _dw) if _dw is not None else "n/a", ("%+.2f %%" % _dr) if _dr is not None else "n/a", len(_y64), len(_a64), _ct))
else:
    rows.append("ROW SBB3Y K 64k: NO DATA | the A legs or the Y legs at 64K have no result"); nodata += 1
if any(_l.startswith("n2-R") for _l in legs):
    _a2, _r2 = _s3legs("n2", "A"), _s3legs("n2", "R")
    if _a2 and _r2:
        _d = _s3pct(_r2, _a2, _s3tpt); _dw = _s3pct(_r2, _a2, lambda x: x["m"].get("w_tps")); _ok, _ct = _s3clock(_r2, _a2)
        _ak2 = [x["m"]["key"] for x in _a2]; _rk2 = [x["m"]["key"] for x in _r2]
        _rep = len(_r2) >= 2 and len(set(_rk2)) == 1
        if _d is None:
            _v = "NO DATA: no task time or no written token count in the result line"
        elif _ok is False:
            _v = "VOID: the busy SM clocks differ by more than the band"
        elif _d < -TOL:
            _v = "RF GAIN: task ms for each written token %+.2f %% against A, above the tolerance %.2f %%%s" % (_d, TOL, "" if _rep else "; but the R key does not repeat in its 2 legs: no set row")
        elif _d > TOL:
            _v = "RF LOSS: task ms for each written token %+.2f %% against A: a measured row, not in the set" % _d
        else:
            _v = "RF FLAT on the set: task ms for each written token %+.2f %% against A, inside the tolerance %.2f %%: no row" % (_d, TOL)
        rows.append("ROW SBB3Y R n2: REPORT | %s; write tok/s %s (info only at N > 1); keys: A %s, R %s (%s); %d R legs, %d A legs; %s" % (_v, ("%+.2f %%" % _dw) if _dw is not None else "n/a", ", ".join(_ak2), ", ".join(_rk2), "R repeats" if _rep else "R does not repeat", len(_r2), len(_a2), _ct))
        if len(_a2) >= 2 and len(set(_ak2)) != 1:
            row("A KEYREPEAT n2", "FAIL", "the A legs at N2: keys %s differ" % ", ".join(_ak2))
    else:
        rows.append("ROW SBB3Y R n2: NO DATA | the A legs or the R legs at N2 have no result"); nodata += 1
else:
    rows.append("ROW RF: REPORT | RF: NOT MEASURED (no R leg in the plan: the data row K16_SLOT_R is empty because the rule 15 leg alias check refused the value, or no value was given)")
_no, _nn = legs.get("n1-O"), legs.get("n1-N")
if _no and _nn and _no["ran"] and _nn["ran"] and _no["m"]["key"] and _nn["m"]["key"]:
    _t = []
    for _k, _nm, _hi in (("w_tps", "write tok/s", True), ("rd", "read tok/s", True), ("task", "task s", False)):
        _vo, _vn = _no["m"].get(_k), _nn["m"].get(_k)
        if _vo and _vn:
            _d = 100.0 * (_vn - _vo) / _vo; _t.append("%s one %.3f against old %.3f (%+.2f %%, worse positive %+.2f %%)" % (_nm, _vn, _vo, _d, (-_d if _hi else _d)))
    _ok, _ct = _s3clock([_nn], [_no])
    rows.append("ROW N1 PAIR: REPORT | old binary (n1-O, set v16) against the one build (n1-N, gate set) in one job at N1, 32K, 1 session: %s; keys old %s, one %s (%s); %s; a same-job pair for the report, no set row" % ("; ".join(_t) or "no numbers", _no["m"]["key"], _nn["m"]["key"], "EQUAL" if _no["m"]["key"] == _nn["m"]["key"] else "DIFFERENT answers: the speed is not a verdict of equal text", _ct))
else:
    rows.append("ROW N1 PAIR: NO DATA | an N1 leg has no result or no answers key"); nodata += 1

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
    if L["kind"] != "lever" or not L["m"]["key"]:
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
