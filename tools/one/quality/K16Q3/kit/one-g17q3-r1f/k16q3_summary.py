#!/usr/bin/env python3
"""k16q3_summary.py RESULT_DIR (unit K16q3, 6 Dec 2026: a copy of k16q_summary.py + the rows KLDS <point> of FABLE-RULING-REGR-5DEC.md section 34 item 3; x5/K16Q3/klds_add.py; exit 0 also for ABOVE OLD, the verdict word is then ABOVE OLD)
k16q_summary.py RESULT_DIR - the rows of the K16 quality arms (mode k16q). ASD-STE100. FABLE-RULING-5DEC-ESC.md section (c), QUALITY TEST.
Input: RESULT_DIR/k16-plan.tsv (label|kind|role|point|slots|group|class) and RESULT_DIR/qlegs/LABEL/leg.log (or RESULT_DIR/legs/LABEL/leg.log) with the line
  [kld-eval] n=N | Mean KLD=X | Top-1=P% | PPL=Y     (the arms qold, qone, qb-*) and [dump-ref] wrote ... (the reference qref).
Arms at each point: OLD (qold: old binary, set v16), ONE-BASE (qone: one build, every class B row off), class B arms (qb-SLOT: ONE-BASE + the words of the slot).
Verdict at a point: PASS if KLD(ONE-BASE) <= KLD(OLD). Else both numbers are in the row, and it is PASS only if the difference is smaller than the KLD step of the smallest class B arm
in the same job (step = |KLD(class B arm) - KLD(ONE-BASE)|); else FAIL (back to the architect). No class B arm = no step = FAIL when ONE-BASE is larger.
A point with no kld line in OLD or ONE-BASE prints NO DATA, never PASS.
K16q2 (FABLE-RULING-K16Q-5DEC.md section 3), two more rows:
  P0 identity (leg qp0-8k): the answers key of the harness build of the old tree at 8K must equal the old key of ref-keys.tsv (inkling2 8K old rt8k). Else FAIL, and the OLD arm is VOID: every point row is NO DATA (VOID), never PASS.
  Chunk check (leg qchk-8k): the Mean KLD of the row form (stride 1, chunk smaller than n) must differ from the Mean KLD of qold-8k (full form) by at most K16Q_CHK_TOL of levers.ink.env (1e-6; the line prints 6 decimals). Else FAIL, and the 64K and 128K rows are VOID (NO DATA). No kld line = NO DATA, and the 64K and 128K rows are NO DATA too.
Exit 0: PASS (all planned points ran and passed). Exit 1: at least one FAIL row. Exit 4: NO DATA (no FAIL row, at least one NO DATA row). Exit 5: no plan.
Option --chk RESULT_DIR (used by the job after the leg qchk-8k): prints only the row CHK 8k; exit 0 if it is PASS, exit 1 if it is FAIL or NO DATA (the job stops: rule 19)."""
import os, re, sys

FAM_DEFAULTS = {
    "inkling2": {"ref_row": ("inkling2", "8K", "old", "rt8k"), "family": "loop-moe", "pair": "pair-msi-stealth16-a1vig-ink.txt"},
    "deepseek": {"ref_row": ("deepseek", "plain-step", "one", "coder"), "family": "flat-moe", "pair": "pair-msi-stealth16-a1vig-ds.txt"},
}
raw_args = sys.argv[1:]
CHK_ONLY = "--chk" in raw_args      # the in-job stop (rule 19): print the row CHK 8k only; exit 0 = PASS, 1 = the chunk check cannot decide
FAM = "inkling2"
pos_args = []
i = 0
while i < len(raw_args):
    if raw_args[i] == "--family" and i + 1 < len(raw_args):
        FAM = raw_args[i + 1]; i += 2
    elif raw_args[i] == "--chk":
        i += 1
    else:
        pos_args.append(raw_args[i]); i += 1
if len(pos_args) != 1 or FAM not in FAM_DEFAULTS:
    sys.exit("usage: k16q3_summary.py [--chk] [--family inkling2|deepseek] RESULT_DIR")
FAM_CFG = FAM_DEFAULTS[FAM]
res = pos_args[0]
pf = os.path.join(res, "k16-plan.tsv")
plan = []
if os.path.isfile(pf):
    for ln in open(pf):
        c = ln.rstrip("\n").split("|")
        if len(c) >= 7 and c[0] and not c[0].startswith("#"):
            plan.append(dict(zip(("lab", "kind", "role", "pt", "slots", "grp", "cls"), c[:7])))
if not plan:
    print("K16Q VERDICT: NO VERDICT (no k16-plan.tsv in %s; a fault, not a quality result)" % res); sys.exit(5)

HERE = os.path.dirname(os.path.abspath(__file__))


def cfg(name):
    """the value of NAME as lev_cfg of ink_k16_job.sh gives it: the environment first, then the data row of levers.ink.env beside this file; off = empty"""
    v = os.environ.get(name, "")
    if not v:
        try:
            for ln in open(os.path.join(HERE, "levers.ink.env"), errors="replace"):
                if ln.startswith(name + "="):
                    v = ln.split("=", 1)[1].strip(); break
        except OSError:
            pass
    return "" if v == "off" else v


def old_key():
    """the reference key of ref-keys.tsv beside this file for the selected family"""
    m, dim, b, rep = FAM_CFG["ref_row"]
    try:
        for ln in open(os.path.join(HERE, "ref-keys.tsv"), errors="replace"):
            c = ln.rstrip("\n").split("\t")
            if len(c) >= 7 and c[0] == m and c[1] == dim and c[5] == b and c[6] == rep:
                return c[2]
    except OSError:
        pass
    return None


def leg_key(lab):
    """the answers key of a replay leg (legs/LAB/leg.log, the line NAME: PASS | ... | answers KEY)"""
    for sub in ("legs", "qlegs"):
        p = os.path.join(res, sub, lab, "leg.log")
        if os.path.isfile(p):
            k = None
            for x in re.finditer(r"^[^ ]+: (?:PASS|FAIL) \|.*\| answers ([0-9a-f]{16})", open(p, errors="replace").read(), re.M):
                k = x.group(1)
            return k
    return None


def kld(lab):
    t = None
    for sub in ("qlegs", "legs"):
        p = os.path.join(res, sub, lab, "leg.log")
        if os.path.isfile(p):
            try:
                t = open(p, errors="replace").read(); break
            except OSError:
                pass
    if t is None:
        return None
    m = None
    for x in re.finditer(r"\[kld-eval\] n=(\d+) \| Mean KLD=([0-9.eE+-]+) \| Top-1=([0-9.]+)% \| PPL=([0-9.eE+-]+)", t):
        m = x
    return dict(n=int(m.group(1)), kld=float(m.group(2)), top1=float(m.group(3)), ppl=float(m.group(4))) if m else None


rows, passed, fail, nodata, above = [], 0, 0, 0, 0
labs = {p["lab"] for p in plan}
# P0 identity: the OLD arm is VOID if it fails
p0_ok = True
if "qp0-8k" in labs:
    want, got = old_key(), leg_key("qp0-8k")
    if want is None:
        rows.append("ROW P0 8k: NO DATA | no old 8K row in ref-keys.tsv beside the summary (inkling2 8K old rt8k): the identity has no key to meet"); nodata += 1; p0_ok = False
    elif got is None:
        rows.append("ROW P0 8k: NO DATA | no answers key in the leg qp0-8k (the leg did not run or has no result line); the OLD arm is VOID until it does"); nodata += 1; p0_ok = False
    elif got != want:
        rows.append("ROW P0 8k: FAIL | the answers key of the harness build of the old tree is %s, ref-keys.tsv needs %s: the OLD arm is VOID; back to the architect" % (got, want)); fail += 1; p0_ok = False
    else:
        rows.append("ROW P0 8k: PASS | the answers key %s equals the old key of ref-keys.tsv (harness build of the old tree, 8K)" % got); passed += 1
else:
    rows.append("ROW P0 8k: NO DATA | no leg qp0-8k in the plan: the P0 identity of the OLD arm is not tested (ruling section 3)"); nodata += 1; p0_ok = False
# chunk check: the 64K and 128K rows are VOID if it fails
chk_ok = True
if "qchk-8k" in labs:
    c, o = kld("qchk-8k"), kld("qold-8k")
    tol = cfg("K16Q_CHK_TOL")
    try:
        tol = float(tol)
    except ValueError:
        tol = None
    if tol is None:
        rows.append("ROW CHK 8k: NO DATA | K16Q_CHK_TOL is not a number in levers.ink.env"); nodata += 1; chk_ok = False
    elif c is None or o is None:
        rows.append("ROW CHK 8k: NO DATA | Mean KLD of the chunk check %s, of the full form qold-8k %s (no [kld-eval] line: the leg did not run); the 64K and 128K rows are VOID" % (c and c["kld"], o and o["kld"])); nodata += 1; chk_ok = False
    elif c["n"] != o["n"]:
        rows.append("ROW CHK 8k: FAIL | the chunk check scored %d rows, the full form %d rows: not the same rows; the 64K and 128K rows are VOID" % (c["n"], o["n"])); fail += 1; chk_ok = False
    elif abs(c["kld"] - o["kld"]) <= tol + 1e-9:      # the line prints 6 decimals: a difference is a whole number of 1e-6
        rows.append("ROW CHK 8k: PASS | Mean KLD %.6f (row form, stride 1, chunk smaller than n) against %.6f (full form): difference %.6f <= %g" % (c["kld"], o["kld"], abs(c["kld"] - o["kld"]), tol)); passed += 1
    else:
        rows.append("ROW CHK 8k: FAIL | Mean KLD %.6f (row form, stride 1, chunk smaller than n) against %.6f (full form): difference %.6f > %g; the 64K and 128K rows are VOID" % (c["kld"], o["kld"], abs(c["kld"] - o["kld"]), tol)); fail += 1; chk_ok = False
else:
    rows.append("ROW CHK 8k: NO DATA | no leg qchk-8k in the plan: the row form is not tested against the full form; the 64K and 128K rows are VOID"); nodata += 1; chk_ok = False
if CHK_ONLY:
    print(rows[-1]); sys.exit(0 if chk_ok else 1)
for p_ in plan:      # REGR ruling section 21 item 2: each one-build leg prints the RESOLVE line with family loop-moe and the profile and pair of the package folder; "unknown" = FAIL
    if p_["role"] != "k16one" or not p_["lab"].startswith(("qone-", "qb-", "qset-")):
        continue
    t_ = None
    for sub in ("qlegs", "legs"):
        fp = os.path.join(res, sub, p_["lab"], "leg.log")
        if os.path.isfile(fp):
            t_ = open(fp, errors="replace").read(); break
    if t_ is None and p_["lab"].startswith(("qb-", "qset-")):
        continue      # a class B arm that did not run has its own NO DATA row in the KLDQ rows
    if t_ is None:
        rows.append("ROW RESOLVE %s: NO DATA | no leg.log (the leg did not run): the family is not readable" % p_["lab"]); nodata += 1; continue
    fam = re.findall(r'\[one-params\][^\n]*"tp":"RESOLVE"[^\n]*"family":"([^"]*)"', t_)
    if not fam:
        rows.append("ROW RESOLVE %s: NO DATA | no [one-params] RESOLVE line in the leg log: the hub did not run (family not readable)" % p_["lab"]); nodata += 1
    elif fam[-1] != FAM_CFG["family"]:
        rows.append("ROW RESOLVE %s: FAIL | family %s, not %s: the profile did not apply to the product configuration" % (p_["lab"], fam[-1], FAM_CFG["family"])); fail += 1
    else:
        rows.append("ROW RESOLVE %s: PASS | family %s" % (p_["lab"], FAM_CFG["family"])); passed += 1
    pv = re.findall(r'"name":"STRATA_ONE_PROFILE","val":"([^"]*)"', t_); pr = re.findall(r'"name":"STRATA_ONE_PAIR","val":"([^"]*)"', t_)
    if not pv or not pr:
        rows.append("ROW ARMPATH %s: NO DATA | STRATA_ONE_PROFILE or STRATA_ONE_PAIR SET line not readable in the leg log" % p_["lab"]); nodata += 1
    elif "/build/" in pv[-1] and "/build/" in pr[-1] and pv[-1].endswith("/one-profile.txt") and pr[-1].endswith("/" + FAM_CFG["pair"]):
        rows.append("ROW ARMPATH %s: PASS | profile %s, pair %s (package folder)" % (p_["lab"], pv[-1], pr[-1])); passed += 1
    else:
        rows.append("ROW ARMPATH %s: FAIL | profile %s, pair %s: not the files of the package folder (box pc path?)" % (p_["lab"], pv[-1], pr[-1])); fail += 1
for pt in ("8k", "64k", "128k"):
    P = {p["lab"]: p for p in plan if p["pt"] == pt and p["lab"].startswith(("qref-", "qold-", "qone-", "qb-"))}
    if not P:
        continue
    if not p0_ok:
        rows.append("ROW KLDQ %s: NO DATA | VOID: the P0 identity of the OLD arm did not pass (see the row P0 8k)" % pt); nodata += 1
        continue
    if pt != "8k" and not chk_ok:
        rows.append("ROW KLDQ %s: NO DATA | VOID: the chunk check at 8K did not pass (see the row CHK 8k)" % pt); nodata += 1
        continue
    o, b = kld("qold-" + pt), kld("qone-" + pt)
    if o is None or b is None:
        rows.append("ROW KLDQ %s: NO DATA | KLD of OLD %s, of ONE-BASE %s (no [kld-eval] line: the leg did not run; see the NO DATA row of the job for the cause)" % (pt, o and o["kld"], b and b["kld"])); nodata += 1
        continue
    if o["n"] != b["n"]:
        fail += 1
        rows.append("ROW KLDQ %s: FAIL | OLD scored %d rows, ONE-BASE %d rows: not the same rows (n differs), so the KLD values do not compare" % (pt, o["n"], b["n"]))
        continue
    txt = "KLD ONE-BASE %.6f against OLD %.6f (n %d and %d; top-1 %.2f %% and %.2f %%; PPL %.3f and %.3f)" % (b["kld"], o["kld"], b["n"], o["n"], b["top1"], o["top1"], b["ppl"], o["ppl"])
    if b["kld"] <= o["kld"]:
        passed += 1
        rows.append("ROW KLDQ %s: PASS | %s: ONE-BASE is not larger" % (pt, txt)); continue
    diff = b["kld"] - o["kld"]
    steps = []
    for lab in P:
        if lab.startswith("qb-"):
            k = kld(lab)
            if k is not None:
                steps.append((abs(k["kld"] - b["kld"]), lab))
    if not steps:
        fail += 1
        rows.append("ROW KLDQ %s: FAIL | %s; difference %.6f; no class B arm with a result in this job, so no KLD step to compare: back to the architect" % (pt, txt, diff))
        continue
    st, sl = min(steps)
    if diff < st:
        passed += 1
        rows.append("ROW KLDQ %s: PASS | %s; difference %.6f is smaller than the KLD step %.6f of the smallest class B arm %s" % (pt, txt, diff, st, sl))
    else:
        fail += 1
        rows.append("ROW KLDQ %s: FAIL | %s; difference %.6f is not smaller than the KLD step %.6f of the smallest class B arm %s: back to the architect" % (pt, txt, diff, st, sl))
# klds_add.py (unit K16q3, 6 Dec 2026): the KLDS rows for k16q3_summary.py. ASD-STE100. FABLE-RULING-REGR-5DEC.md section 34 item 3.
# mk_k16q3.py inserts this text into the new-name copy k16q3_summary.py before the line print("\n".join(rows)). Names used: plan, labs, rows, passed, fail, nodata, p0_ok, chk_ok, kld, cfg (k16q_summary.py); above (set to 0 by an edit of mk_k16q3.py).
# Row "KLDS <point>": the arm qset-<point> = SET FINAL of the dimension with every class B row on (data: set-final.<point>.env).
#   PASS: n is equal and Mean KLD(qset) <= Mean KLD(OLD), both at 6 decimals as the [kld-eval] line prints them. Top-1 and PPL are info.
#   ABOVE OLD: n is equal and Mean KLD(qset) > Mean KLD(OLD). Not PASS, not FAIL. The row has both values, the ratio and the step of each qb arm (KLD of the arm minus KLD of ONE-BASE). It does not hold the generator or the report.
#   FAIL: n differs (the rows are not the same rows: the values do not compare; the form of the KLDQ row).
#   NO DATA: the P0 identity or the chunk check did not pass (VOID), or a [kld-eval] line is missing. Never PASS.
for pt in ("8k", "64k", "128k"):
    qs = "qset-" + pt
    if qs not in labs:
        continue
    words = cfg("K16_SLOT_QS%s" % pt.upper()) or "none (the gate set)"
    if not p0_ok:
        rows.append("ROW KLDS %s: NO DATA | VOID: the P0 identity of the OLD arm did not pass (see the row P0 8k)" % pt); nodata += 1
        continue
    if pt != "8k" and not chk_ok:
        rows.append("ROW KLDS %s: NO DATA | VOID: the chunk check at 8K did not pass (see the row CHK 8k)" % pt); nodata += 1
        continue
    o, s = kld("qold-" + pt), kld(qs)
    if o is None or s is None:
        rows.append("ROW KLDS %s: NO DATA | KLD of OLD %s, of qset %s (no [kld-eval] line: the leg did not run; see the NO DATA row of the job for the cause)" % (pt, o and o["kld"], s and s["kld"])); nodata += 1
        continue
    if o["n"] != s["n"]:
        fail += 1
        rows.append("ROW KLDS %s: FAIL | OLD scored %d rows, qset %d rows: not the same rows (n differs), so the KLD values do not compare" % (pt, o["n"], s["n"]))
        continue
    txt = "KLD qset %.6f against OLD %.6f (n %d and %d; top-1 %.2f %% and %.2f %%; PPL %.3f and %.3f; set rows added to the gate set: %s)" % (s["kld"], o["kld"], s["n"], o["n"], s["top1"], o["top1"], s["ppl"], o["ppl"], words)
    if round(s["kld"], 6) <= round(o["kld"], 6):
        passed += 1
        rows.append("ROW KLDS %s: PASS | %s: the set with every class B row on is not above OLD" % (pt, txt))
        continue
    above += 1
    b = kld("qone-" + pt)
    stp = []
    for lab in sorted(l for l in labs if l.startswith("qb-") and l.endswith("-" + pt)):
        k = kld(lab)
        if k is None:
            stp.append("%s no result" % lab)
        elif b is None:
            stp.append("%s KLD %.6f (no ONE-BASE value: no step)" % (lab, k["kld"]))
        else:
            stp.append("%s step %+.6f (KLD %.6f against ONE-BASE %.6f)" % (lab, k["kld"] - b["kld"], k["kld"], b["kld"]))
    ratio = ("%.3f times" % (s["kld"] / o["kld"])) if o["kld"] > 0 else "n/a (OLD is 0)"
    rows.append("ROW KLDS %s: ABOVE OLD | %s; difference %+.6f, ratio %s; the step of each qb arm: %s. Not PASS and not FAIL: it goes to the architect and does not hold the generator or the report" % (pt, txt, s["kld"] - o["kld"], ratio, "; ".join(stp) if stp else "no qb arm in this job"))
print("\n".join(rows))
word = "FAIL" if fail else ("NO DATA" if nodata else ("ABOVE OLD" if above else "PASS"))
print("K16Q VERDICT: %s | %d PASS rows, %d FAIL rows, %d NO DATA rows, %d ABOVE OLD rows (a KLDS row above OLD is not a FAIL: it goes to the architect, ruling section 34 item 3)" % (word, passed, fail, nodata, above))
sys.exit(1 if fail else (4 if nodata else 0))
