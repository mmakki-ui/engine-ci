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
#!/usr/bin/env python3
"""rescore_add.py - unit G16R (5 Dec 2026), FABLE-RULING-REGR-5DEC.md section 24 items 1 and 2: the RE-SCORE of an A leg against a B leg on EQUAL TEXT. ASD-STE100.
Form of section 16 item 4 and of x5/W11/SPLIT-v7c-v7v.md section 8: "equal text" = the requests whose answer token ids (field `ids` of the request record) are equal in A and B.
Rows only (REPORT), plus one word per pair: PASS / FAIL / NO DATA.
  Rows of a pair (8K: the request records hold steps and step_ms; N2 and N4: they do not, so the step rows say NO DATA and the equal-text write time is the decode wall ms a token):
    step ms on equal text | tokens a step on equal text | other-text requests (count of all requests, list) | task time with "different answers on N of M requests" | write tok/s and task ms for each written token
  Word: "PASS on step time and on equal text" (8K: step ms and tokens a step on equal text) or "PASS on write tok/s" (N2, N4: the equal-text step rows are NO DATA; the write tok/s of leg.log decides) when B is not worse than A by more than the tolerance (2.24 %, the value of k16_summary.py:28).
  NO DATA: a request record without ids, a request in one leg only, no request file, or no request with equal text. A NO DATA pair never gives PASS.
Two uses of this one file:
  1. Standalone:  python3 -I rescore_add.py RESULT_DIR [--pair A,B ...] [--tol PCT]     (default pairs: 8k-A1,8k-B1 n2-A1,n2-B1 n4-A1,n4-B1; RESULT_DIR holds legs/LABEL/)
  2. Add file of k16_summary.py: the maker mk_k16n.py inserts the whole text before the line "bl = {}" (the form of x5/W11/summary_probe_add.py). The pairs are then read from the plan:
     each old-binary leg (role ref) of point 8k, n2 or n4 against each one-build leg (role k16one, group P, kind lever) of the same point. The names rows, legs, res, row, TOL are those of k16_summary.py.
DRY=1 (environment): print the files and the pairs that the run would read, then exit 0. Nothing is read."""
import glob, json, os, re, sys

_RS_TOL = 2.24      # the tolerance of k16_summary.py:28 (no record sets a single A/B pair bar; the same value here)


def _rs_ids(v):
    if isinstance(v, list):
        return v
    if isinstance(v, str):
        try:
            x = json.loads(v)
            return x if isinstance(x, list) else None
        except ValueError:
            return None
    return None


def _rs_reqs(legdir):
    """the request records of a leg: legs/LABEL/*.requests.jsonl (8K: ink_replay.py; N2, N4: ink_ms.py, field ids written at ink_ms.py:408). (list, path text) or (None, reason)."""
    fs = sorted(glob.glob(os.path.join(legdir, "*.requests.jsonl")))
    if not fs:
        return None, "no *.requests.jsonl in %s" % legdir
    out = []
    for f in fs:
        for ln in open(f, encoding="utf-8", errors="replace"):
            if ln.strip():
                try:
                    out.append(json.loads(ln))
                except ValueError:
                    return None, "%s: a line is not JSON" % f
    return out, ", ".join(os.path.basename(f) for f in fs)


def _rs_keyed(reqs):
    """key of a request = (phase, split, file, nth): nth counts the requests of the same phase, split and file in the order of their slot (the warm-up requests repeat the same file in each slot)."""
    cnt, out = {}, {}
    for r in sorted(reqs, key=lambda x: int(x.get("slot") or 0)):
        k0 = (r.get("phase"), r.get("split"), r.get("file"))
        n = cnt.get(k0, 0); cnt[k0] = n + 1
        out[k0 + (n,)] = r
    return out


def _rs_num(r, k):
    try:
        v = r.get(k)
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def _rs_line(legdir):
    try:
        t = open(os.path.join(legdir, "leg.log"), errors="replace").read()
    except OSError:
        return None
    ls = [x for x in t.splitlines() if re.match(r"^[^ ]+: (PASS|FAIL) \|", x)]
    return ls[-1] if ls else None


def _rs_met(ln):      # the same fields as k16_summary.py metrics()
    m = {"w_tok": None, "w_tps": None, "w_ms": None, "task": None}
    if not ln:
        return m
    x = re.search(r"write (\d+) tok", ln); m["w_tok"] = int(x.group(1)) if x else None
    x = re.search(r"write \d+ tok, ([\d.]+) tok/s", ln); m["w_tps"] = float(x.group(1)) if x else None
    x = re.search(r"write \d+ tok, ([\d.]+) ms a token", ln); m["w_ms"] = float(x.group(1)) if x else None
    t = re.search(r"task ([\d.]+) ms", ln); t2 = re.search(r"task ([\d.]+) s", ln)
    m["task"] = float(t.group(1)) / 1000.0 if t else (float(t2.group(1)) if t2 else None)
    if m["w_tps"] is None and m["w_ms"]:
        m["w_tps"] = 1000.0 / m["w_ms"]
    return m


def _rs_clock(d):      # the busy SM clock of a leg: the same rule as k16_summary.py busy_clock() (rows of *.env.gpu with util >= 50 %)
    s = n = 0
    for x in (sorted(f for f in os.listdir(d) if f.endswith(".env.gpu")) if os.path.isdir(d) else []):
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


def _rs_pct(b, a):
    return 100.0 * (b - a) / a


def rescore_pair(res, A, B, tol=_RS_TOL):
    """(rows, word, text) of the pair. rows = list of "ROW RESCORE ..." lines. word = PASS, FAIL or NO DATA."""
    nm = "%s %s" % (A, B); rows = []
    ra, pa = _rs_reqs(os.path.join(res, "legs", A)); rb, pb = _rs_reqs(os.path.join(res, "legs", B))
    if ra is None or rb is None:
        t = "no request records: A: %s; B: %s" % (pa if ra is None else "ok", pb if rb is None else "ok")
        rows.append("ROW RESCORE %s: NO DATA | %s" % (nm, t))
        return rows, "NO DATA", t
    ka, kb = _rs_keyed(ra), _rs_keyed(rb)
    only_a, only_b = sorted(set(ka) - set(kb), key=str), sorted(set(kb) - set(ka), key=str)
    both = [k for k in ka if k in kb]
    noids = [k for k in both if _rs_ids(ka[k].get("ids")) is None or _rs_ids(kb[k].get("ids")) is None or ka[k].get("error") not in (None, "None", "") or kb[k].get("error") not in (None, "None", "")]
    M = len(both)
    la, lb = _rs_line(os.path.join(res, "legs", A)), _rs_line(os.path.join(res, "legs", B))
    ma, mb = _rs_met(la), _rs_met(lb)
    eq = [k for k in both if k not in noids and _rs_ids(ka[k]["ids"]) == _rs_ids(kb[k]["ids"])]
    oth = [k for k in both if k not in noids and k not in eq]
    if only_a or only_b or noids:
        t = "%d request(s) in A only, %d in B only, %d request(s) without ids or with an error (of %d matched): the count of equal-text requests is not reliable" % (len(only_a), len(only_b), len(noids), M)
        rows.append("ROW RESCORE %s: NO DATA | %s; first: %s" % (nm, t, "; ".join(str(k[2]).split("/")[-1] + ("#%d" % k[3] if k[3] else "") for k in (noids + only_a + only_b)[:6])))
        return rows, "NO DATA", t
    if M == 0:
        rows.append("ROW RESCORE %s: NO DATA | no request in both legs" % nm)
        return rows, "NO DATA", "no request"
    steps = all(_rs_num(ka[k], "steps") and _rs_num(kb[k], "steps") for k in eq) and bool(eq)

    def sums(d, ks, f):
        v = [_rs_num(d[k], f) for k in ks]
        return None if any(x is None for x in v) else sum(v)
    ge_a, ge_b = sums(ka, eq, "gen"), sums(kb, eq, "gen")
    bad = []
    ph = {}
    for k in both:
        ph[k[0] or k[1]] = ph.get(k[0] or k[1], 0) + 1
    rows.append("ROW RESCORE %s requests: REPORT | %d requests matched by (phase, split, file; %s); equal text on %d, other text on %d; A %s, B %s" % (nm, M, ", ".join("%s %d" % x for x in sorted(ph.items(), key=str)), len(eq), len(oth), pa, pb))
    if not eq:
        rows.append("ROW RESCORE %s: NO DATA | no request with equal text" % nm)
        return rows, "NO DATA", "no equal text"
    if steps:
        st_a, st_b = sums(ka, eq, "steps"), sums(kb, eq, "steps"); dm_a, dm_b = sums(ka, eq, "dec_ms"), sums(kb, eq, "dec_ms")
        sa, sb = dm_a / st_a, dm_b / st_b; d = _rs_pct(sb, sa)
        rows.append("ROW RESCORE %s step ms on equal text: REPORT | A %.3f ms (%d steps), B %.3f ms (%d steps), B against A %+.2f %% (worse positive %+.2f %%, tol %.2f %%); step ms = sum dec_ms / sum steps of the %d equal-text requests" % (nm, sa, st_a, sb, st_b, d, d, tol, len(eq)))
        if d > tol:
            bad.append("step ms %+.2f %%" % d)
        ta, tb = ge_a / st_a, ge_b / st_b; d2 = _rs_pct(tb, ta)
        rows.append("ROW RESCORE %s tokens a step on equal text: REPORT | A %.3f (%d tok / %d steps), B %.3f (%d tok / %d steps), B against A %+.2f %% (worse negative; worse positive %+.2f %%, tol %.2f %%); form gen / steps of SPLIT-v7c-v7v.md section 8" % (nm, ta, ge_a, st_a, tb, ge_b, st_b, d2, -d2, tol))
        if -d2 > tol:
            bad.append("tokens a step %+.2f %%" % d2)
    else:
        rows.append("ROW RESCORE %s step ms on equal text: NO DATA | the request records of this leg pair have no steps field (N legs: ink_ms.py writes ids, gen, dec_ms, read_ms; no steps)" % nm)
        rows.append("ROW RESCORE %s tokens a step on equal text: NO DATA | same reason; tokens on equal text: A %s, B %s (equal by the equal-text rule)" % (nm, "%d" % ge_a if ge_a is not None else "unread", "%d" % ge_b if ge_b is not None else "unread"))
        da, db = sums(ka, eq, "dec_ms"), sums(kb, eq, "dec_ms")
        if da and db and ge_a and ge_b:
            wa, wb = da / ge_a, db / ge_b; d = _rs_pct(wb, wa)
            rows.append("ROW RESCORE %s write ms a token on equal text: REPORT | A %.3f ms, B %.3f ms, B against A %+.2f %% (worse positive %+.2f %%, tol %.2f %%); decode wall ms of the request / tokens, in a batch: the wall holds the time that the other slots use and depends on the overlap, so this row is information and is NOT used in the verdict; %d equal-text requests" % (nm, wa, wb, d, d, tol, len(eq)))
    lst = []
    for k in oth:
        a, b = ka[k], kb[k]; ia, ib = _rs_ids(a["ids"]), _rs_ids(b["ids"])
        fd = next((i for i in range(min(len(ia), len(ib))) if ia[i] != ib[i]), min(len(ia), len(ib)))
        lst.append("%s%s#%s (%s) gen %s/%s%s, first differing token %d" % (str(k[2]).split("/")[-1], "" if not k[3] else "#%d" % k[3], a.get("step"), k[0] or k[1], a.get("gen"), b.get("gen"), (", steps %s/%s" % (a.get("steps"), b.get("steps"))) if steps else "", fd))
    rows.append("ROW RESCORE %s other text: REPORT | %d of %d requests have other text (A / B in each entry)%s" % (nm, len(oth), M, (": " + "; ".join(lst)) if lst else ""))
    if ma["task"] and mb["task"]:
        d = _rs_pct(mb["task"], ma["task"])
        rows.append("ROW RESCORE %s task: REPORT | task %.3f s (A) against %.3f s (B), %+.2f %% (leg.log of each leg); different answers on %d of %d requests" % (nm, ma["task"], mb["task"], d, len(oth), M))
    else:
        rows.append("ROW RESCORE %s task: NO DATA | no task time in leg.log of A or B; different answers on %d of %d requests" % (nm, len(oth), M))
    if ma["w_tps"] and mb["w_tps"]:
        d = _rs_pct(mb["w_tps"], ma["w_tps"])
        txt = "write tok/s A %.3f, B %.3f (%+.2f %%, worse positive %+.2f %%, tol %.2f %%)" % (ma["w_tps"], mb["w_tps"], d, -d, tol)
        if ma["task"] and mb["task"] and ma["w_tok"] and mb["w_tok"]:
            pa_, pb_ = 1000.0 * ma["task"] / ma["w_tok"], 1000.0 * mb["task"] / mb["w_tok"]
            txt += "; tokens written A %d, B %d (%+.2f %%); task ms for each written token A %.3f, B %.3f (%+.2f %%)" % (ma["w_tok"], mb["w_tok"], _rs_pct(mb["w_tok"], ma["w_tok"]), pa_, pb_, _rs_pct(pb_, pa_))
        rows.append("ROW RESCORE %s write: REPORT | %s" % (nm, txt))
        if not steps and -d > tol:
            bad.append("write tok/s %+.2f %%" % d)
    else:
        rows.append("ROW RESCORE %s write: NO DATA | no write tok/s in leg.log of A or B" % nm)
    ca, cb = _rs_clock(os.path.join(res, "legs", A)), _rs_clock(os.path.join(res, "legs", B)); cnote = ""
    if ca and cb:
        dc = _rs_pct(cb, ca)
        cnote = "; busy SM clock A %.0f MHz, B %.0f MHz (%+.2f %%): the %s leg has the higher clock%s" % (ca, cb, dc, "B" if dc > 0 else "A", "; OUT OF THE CLOCK BAND of 2.0 %: the speed compare is VOID by the rule of k16_summary.py:29" if abs(dc) > 2.0 else "")
        rows.append("ROW RESCORE %s clock: REPORT | busy SM clock A %.0f MHz, B %.0f MHz (%+.2f %%, B against A): the %s leg has the higher busy clock; band 2.0 %% (k16_summary.py:29)" % (nm, ca, cb, dc, "B" if dc > 0 else "A"))
    else:
        rows.append("ROW RESCORE %s clock: REPORT | no busy clock for one leg (no env.gpu rows with util >= 50 %%)" % nm)
    if bad:
        word, t = "FAIL", "B is worse than A by more than %.2f %% on: %s; different answers on %d of %d requests" % (tol, ", ".join(bad), len(oth), M) + cnote
    elif steps:
        word, t = "PASS", "PASS on step time and on equal text (%d equal-text requests of %d); different answers on %d of %d requests; the quality test decides the text" % (len(eq), M, len(oth), M) + cnote
    else:
        word, t = "PASS", "PASS on write tok/s (%d equal-text requests of %d); step time and tokens a step on equal text: NO DATA for N legs (no steps field in the request records); different answers on %d of %d requests; the quality test decides the text" % (len(eq), M, len(oth), M) + cnote
    rows.append("ROW RESCORE %s VERDICT: %s | %s" % (nm, word, t))
    return rows, word, t


def rescore_plan_pairs(plan_legs):
    """pairs from the legs of the plan (dicts with lab, kind, role, pt, grp, cls): each old-binary leg of 8k, n2, n4 against each one-build lever leg of group P of the same point."""
    out = []
    for a in plan_legs:
        if a["role"] != "ref" or a["pt"] not in ("8k", "n2", "n4"):
            continue
        for b in plan_legs:
            if b["role"] == "k16one" and b["kind"] == "lever" and b["pt"] == a["pt"] and b["grp"] == "P":
                out.append((a["lab"], b["lab"]))
    return out


if os.path.basename(globals().get("__file__", "")) == "rescore_add.py":      # standalone use; not in k16_summary.py (its __file__ has another name)
    _a = sys.argv[1:]
    _dry = os.environ.get("DRY") == "1"
    if not _a or _a[0].startswith("-"):
        sys.exit("usage: rescore_add.py RESULT_DIR [--pair A,B ...] [--tol PCT]   (DRY=1: print what would be read)")
    _res = _a[0]; _tol = float(_a[_a.index("--tol") + 1]) if "--tol" in _a else _RS_TOL
    _pairs = [tuple(_a[i + 1].split(",")) for i, x in enumerate(_a) if x == "--pair"] or [("8k-A1", "8k-B1"), ("n2-A1", "n2-B1"), ("n4-A1", "n4-B1")]
    if _dry:
        print("DRY: rescore_add.py would read, for each pair, RESULT_DIR/legs/LABEL/*.requests.jsonl and RESULT_DIR/legs/LABEL/leg.log; RESULT_DIR = %s; tol %.2f %%" % (_res, _tol))
        for _p in _pairs:
            print("DRY: pair A=%s B=%s: %s %s" % (_p[0], _p[1], os.path.join(_res, "legs", _p[0], "*.requests.jsonl"), os.path.join(_res, "legs", _p[1], "*.requests.jsonl")))
        sys.exit(0)
    print("RESCORE of %s (equal text = equal `ids` in A and B; tol %.2f %%)" % (os.path.abspath(_res), _tol))
    _worst = 0
    for _p in _pairs:
        _rows, _w, _t = rescore_pair(_res, _p[0], _p[1], _tol)
        print("\n".join(_rows)); _worst = max(_worst, {"PASS": 0, "NO DATA": 4, "FAIL": 1}[_w])
    sys.exit(_worst)
elif "rows" in globals() and "legs" in globals() and "row" in globals():      # add file of k16_summary.py (inserted before "bl = {}")
    _RS_PAIRS = rescore_plan_pairs([L for L in legs.values()])
    if not _RS_PAIRS:
        rows.append("ROW RESCORE: REPORT | no pair of an old-binary leg and a one-build leg at 8k, n2 or n4 in this plan")
    for _A, _B in _RS_PAIRS:
        if not (legs[_A]["ran"] and legs[_B]["ran"]):
            rows.append("ROW RESCORE %s %s: NO DATA | a leg did not run (no folder)" % (_A, _B)); nodata += 1
            continue
        _r, _w, _t = rescore_pair(res, _A, _B, TOL)
        for _x in _r[:-1] if _w != "NO DATA" else _r:
            rows.append(_x)
        if _w == "FAIL":
            row("RESCORE %s %s VERDICT" % (_A, _B), "FAIL", _t)
        elif _w == "PASS":
            rows.append("ROW RESCORE %s %s VERDICT: PASS | %s" % (_A, _B, _t))
        else:
            nodata += 1

# narrow_add.py (unit G16R, 5 Dec 2026): summary add file of the narrow job ink-g16-r1f-narrow-1 (FABLE-RULING-REGR-5DEC.md section 24 item 3). ASD-STE100.
# mk_k16n.py inserts this text into k16_summary.py before the line "bl = {}" (after rescore_add.py; the form of x5/W11/summary_probe_add.py). Names used: rows, legs, res (k16_summary.py).
# Rows: the keys of all legs against the reference keys of the gate job (data of this file, from x5/G16R/gate-1/keys.n2, keys.n4 and ref-keys.tsv), and the case word (i), (ii) or (iii) of ruling item 3.
_NK = {"n2_lane": "52b182c47ca44775", "n2_plain": "111e1f577ab09145", "n4_one": "b197a97d75938546", "n2_old": "37003f5106f0578a", "n4_old": "65d1e3ca249c9bf8"}      # the gate job ink-g16-r1f-gate-1: n2-B1, plain-n2, n4-B1; the old keys of ref-keys.tsv (N2, N4)
_NKEY = lambda lab: legs[lab]["m"]["key"] if lab in legs and legs[lab]["ran"] else None
_NLANE = {}
if os.path.isfile(os.path.join(res, "lane.tsv")):
    for _ln in open(os.path.join(res, "lane.tsv")):
        _c = _ln.rstrip("\n").split("\t")
        if len(_c) >= 5:
            _NLANE[_c[0]] = "jobs_gu %s, jobs_dn %s, route n_cpu %s" % (_c[1], _c[2], _c[3])
_nrows = (("n2-B2", "n2_lane", "lane form N2, gate leg n2-B1"), ("n2-B3", "n2_lane", "lane form N2, gate leg n2-B1"), ("plain-n2-2", "n2_plain", "plain form N2, gate leg plain-n2"), ("plain-n2-3", "n2_plain", "plain form N2, gate leg plain-n2"),
          ("n4-B2", "n4_one", "one form N4, gate leg n4-B1"), ("n2-A2", "n2_old", "old binary N2, ref-keys.tsv"), ("n4-A2", "n4_old", "old binary N4, ref-keys.tsv"))
for _lab, _kk, _src in _nrows:
    _k = _NKEY(_lab)
    if _k is None:
        rows.append("ROW NARROW KEY %s: NO DATA | the leg has no answers key (did not run or no result line)" % _lab); nodata += 1
    else:
        rows.append("ROW NARROW KEY %s: REPORT | key %s against %s (%s): %s%s" % (_lab, _k, _NK[_kk], _src, "EQUAL" if _k == _NK[_kk] else "DIFFERENT", ("; " + _NLANE[_lab]) if _lab in _NLANE else ""))
_lane_k = [_NKEY("n2-B2"), _NKEY("n2-B3")]; _plain_k = [_NKEY("plain-n2-2"), _NKEY("plain-n2-3")]
if None in _lane_k + _plain_k:
    rows.append("ROW NARROW CASE: NO DATA | a lane-form or plain N2 leg has no key: the case of ruling item 3 cannot be named"); nodata += 1
else:
    _lane_ok = all(k == _NK["n2_lane"] for k in _lane_k); _plain_ok = all(k == _NK["n2_plain"] for k in _plain_k)
    if _lane_ok and _plain_ok:
        _case = "case (i): the lane-form keys repeat (n2-B2, n2-B3 = %s) and both new plain keys = %s: a stable path difference between ROUTE=auto and ROUTE=off at N2; it is NOT B1; goes to the architect with T1-T3 for the class ruling of the route rule at N2; the N2 set keeps ROUTE=auto and KEY3 at N2 stays FAIL until then" % (_NK["n2_lane"], _NK["n2_plain"])
    elif _lane_ok:
        _case = "case (ii): the lane-form keys repeat (= %s) and the plain keys do not repeat the gate plain key %s (new plain keys %s, %s): the fault is in the plain path at N2 (a product fault: the plain form is the fallback; a fix unit; B1 stays closed)" % (_NK["n2_lane"], _NK["n2_plain"], _plain_k[0], _plain_k[1])
    else:
        _case = "case (iii): the lane-form keys do NOT repeat (n2-B2 %s, n2-B3 %s, gate n2-B1 %s): a repeat fault of the one build at N2; read T2 (lane and route counts: n2-B2 %s; n2-B3 %s): CPU routes or lane jobs above 0 = B1 OPENS AGAIN (step 14 text); 0 CPU routes = new blocker N2 repeat fault on the card path (bisect by merge group, the old binary is the stable control)" % (_lane_k[0], _lane_k[1], _NK["n2_lane"], _NLANE.get("n2-B2", "no lane row"), _NLANE.get("n2-B3", "no lane row"))
    rows.append("ROW NARROW CASE: REPORT | %s. The key gh-n2-A of ink-g16-r1f-sba-1 is not in this job: the REDACTED reads it and adds it to the lane-form list (a different gh-n2-A key makes the case (iii) by ruling item 3)." % _case)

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
