#!/usr/bin/env python3
"""rescore_a4.py v2 - desk re-score of a finished Inkling-2 lever job with VALIDITY v2 ADDENDUM 4. 29 Nov 2026. ASD-STE100.

Rule: desk/inkling2/thermal0641/FABLE-VALIDITY-RULING.md (sha16 b1f58e3d40830dd4): spec section 4 (lines 133-190), addenda 1-3
(lines 201-279) and addendum 4 (lines 281-320). Addendum 4 replaces the NULL lines of item 6, item 7 and item 5b:
  d  = each same-side EQ difference in percent of the valid blocks (A2 against A1, B2 against B1); q = number of d values.
  S  = sqrt(sum(d * d) / (2 * q)); m = number of valid blocks; SE = S / sqrt(m) (A B B A), SE = S * sqrt(1.5) / sqrt(m) (A B A).
  c  = 3.0 when m = 1; c = 2.5 when m >= 2.
  LOSS (exit 1):         mean EQ * k_SM > +bar, and mean EQ > +c * SE, and mean RAW > 0.
  GAIN (exit 0):         mean EQ <= -bar, and mean EQ < -c * SE, and mean RAW < 0.
  NOLOSS PASS (exit 0):  mean EQ <= +bar_nl, and SE <= bar_nl.          (bar_nl = bar / k, addendum 1; k_SM, addendum 2)
  else NO DATA (exit 4); fewer than 2 valid B legs: NO DATA (exit 4).
  TOL (item 5b): 3.0 % in class N for legs of 90 s or more, 4.0 % in class N for shorter legs, 6.0 % in class T.
Adapter readings that the ruling does not state (the word "interp" in the output):
  kind "gain" (a gain part with its own gain bar gbar, b144): GAIN needs mean EQ <= -gbar (not -bar), and < -c * SE, and RAW < 0.
  kind "noloss_leg" (the largest single B leg, never a LOSS, b144): PASS at EQ <= bar_nl and S * sqrt(1.5) <= bar_nl (the SE of one leg).
  kind "falsifier" (a gain falsifier, bar < 0, b141): PASS at RAW <= bar and RAW < -c * SE and RAW < 0; FAIL at RAW > bar + c * SE.

Use:
  rescore_a4.py JOB_RESULT_DIR [--job-script PATH] [--log PATH] [--family F] [--json PATH]
  rescore_a4.py --summary OUT_DIR       (write OUT_DIR/SUMMARY.md from OUT_DIR/*.a4.json)
  rescore_a4.py --selftest
The tool reads only and never writes to the box. It re-scores the deciding speed rows only; the other rows of the job keep the verdict
of the job log. The original job verdict stays in the record; the tool prints a second verdict line with the tag "addendum 4 re-score".
Families: b143 (ink-b143pfdet-2), b139oc2 / b139oc3 (ink-gate-b139oc2-1 / -oc3-1), b138 (ink-b138uqk-2, RAW only), b144 (ink-b144macro),
b141 (ink-b141msf2z-2, RAW only, N2 / N4), b126 (ink-b126t1r1-2, 64K), p1probe (step P1, jobs ink-p1probe-1 and the rehearsal). The constants come from the job script (regex, file:line in the JSON).
Exit: 0 the re-score ran; 2 usage; 5 a tool fault (a constant or a record is missing).
"""
import argparse, datetime, glob, json, math, os, random, re, sys

RULE_FILE = "desk/inkling2/thermal0641/FABLE-VALIDITY-RULING.md"
RULE_SHA16 = "b1f58e3d40830dd4"
HOME = os.path.expanduser("~")
W = os.path.join(HOME, "or-work")
DESK_SCRIPTS = {
    "b143": W + "/wf29-attn/b143/r2/batch143/ink_b143_pfdet_r2.sh",
    "b139oc2": W + "/wf29-one/b139/ink_b139_oc2.sh",
    "b139oc3": W + "/wf29-one/b139/ink_b139_oc3.sh",
    "b138": W + "/wf29-gguf/b138/r2/batch138/ink_b138_uqk_r2.sh",
    "b144": W + "/wf29-read/b144/ink_b144_macro.sh",
    "b141": W + "/wf29-ms/b141/r2/batch141/ink_b141_msf2z_r2.sh",
    "b126": W + "/wf29-lr/b126/r2/batch126/ink_b126_t1r1_r2.sh",
    "b149": W + "/wf29-lr/b149/r2/batch149/ink_b149_chunk_r2.sh",
    "b152": W + "/wf29-ms/b152/batch152/ink_b152_adllf.sh",
    "b130": W + "/wf29-draftx/b130/ink_b130_lkpf.sh",
    "b137": W + "/wf29-up171/b137/ink_b137_skva.sh",
    "b143r3": W + "/wf29-attn/b143/r3/batch143/ink_b143_pfdet_r3.sh",   # the r3 speed scorer equals r2 (diff of score(): the a4-p8 gate only)
    "b145": W + "/wf29-kvexp/b145/r2/batch145/ink_b145_kvoc2_r2.sh",     # window job ink-b145kvoc2-2 (plan A2)
    "b133": W + "/wf29-kvexp/b133/r3/batch133/ink_b133_e2arena2_r3.sh",  # window job ink-b133e2arena2-3 (plan A2)
    "confirm16": W + "/wf29-confirm/ink_confirm_set16.sh",              # ink-confirm-set16-2 (rev b1)
}
FAMILY_KEYS = (("b143pfdet-3", "b143r3"), ("b143pfdet", "b143"), ("b139oc2", "b139oc2"), ("b139oc3", "b139oc3"), ("b138uqk", "b138"), ("b144macro", "b144"),
               ("b141msf2z", "b141"), ("b126t1r1", "b126"), ("b149chunk", "b149"), ("b152adl", "b152"), ("b130lkpf", "b130"), ("b137skva", "b137"),
               ("b145kvoc2", "b145"), ("b133e2arena2", "b133"))
TAG = "addendum 4 re-score"
HERE = os.path.dirname(os.path.abspath(__file__))
RULES_PATH = os.environ.get("SCORE_RULES") or os.path.join(HERE, "score.rules.json")
POWER_PATH = os.environ.get("SCORE_POWER") or os.path.join(HERE, "score.power.json")


def _load_rules(path):
    try:
        return json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        return None


RULES = _load_rules(RULES_PATH) or {}


def rv(*keys, default=None):
    """one value of the rule file (RULES[k1][k2]...); the default when the rule file does not hold it"""
    d = RULES
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


class ToolFault(Exception):
    pass


def mean(xs):
    return sum(xs) / len(xs)


# ---------------------------------------------------------------- the rule (addendum 4; addendum 3 for the log cross-check)
def a4_tol(cls, max_leg_s, short_default):
    tN, tS, tT, ls = rv("tol", "N_long", default=3.0), rv("tol", "N_short", default=4.0), rv("tol", "T", default=6.0), rv("tol", "long_leg_s", default=90.0)
    if cls == "T":
        return tT, "class T"
    if max_leg_s is not None:
        return (tN, "class N, legs >= %.0f s (longest %.0f s)" % (ls, max_leg_s)) if max_leg_s >= ls else (tS, "class N, legs < %.0f s (longest %.0f s)" % (ls, max_leg_s))
    return (tS, "class N, short legs (family default)") if short_default else (tN, "class N, long legs (family default)")


def a4_noise(ds, m, form="ABBA"):
    q = len(ds)
    if q == 0 or m < 1:
        return None, q, None, None
    S = math.sqrt(sum(d * d for d in ds) / (2.0 * q))
    SE = S / math.sqrt(m) * (math.sqrt(1.5) if form == "ABA" else 1.0)
    return S, q, SE, (rv("c", "m1", default=3.0) if m == 1 else rv("c", "m2plus", default=2.5))


def a4_verdict(mean_eq, mean_raw, ds, m, n_b, bar, bar_nl, k_sm, form="ABBA", kind="noloss", gbar=None):
    """Addendum 4 item 7 (+ the adapter readings of the kinds "gain", "noloss_leg", "falsifier"). -> (word, exit, S, q, SE, c)."""
    if n_b < 2 or m < 1:
        return "NO DATA (%d valid B legs, need >= 2; not a loss)" % n_b, 4, None, len(ds), None, None
    S, q, SE, c = a4_noise(ds, m, form)
    e, r = mean_eq, mean_raw
    if kind == "noloss_leg":
        se1 = S * math.sqrt(1.5)
        if e <= bar_nl and se1 <= bar_nl:
            return "NOLOSS PASS (one leg; interp)", 0, S, q, se1, c
        return "NO DATA (SE of one leg %.2f %% against bar %.2f %%; interp; not a loss)" % (se1, bar_nl), 4, S, q, se1, c
    if kind == "falsifier":
        if e <= bar and e < -c * SE and r < 0:
            return "PASS (gain falsifier met; interp)", 0, S, q, SE, c
        if e > bar + c * SE:
            return "FAIL (gain falsifier missed by > c x SE; interp)", 1, S, q, SE, c
        return "NO DATA (gain falsifier: SE %.2f %% against bar %.2f %%; interp; not a loss)" % (SE, bar), 4, S, q, SE, c
    gb = gbar if (kind == "gain" and gbar is not None) else bar
    if e * k_sm > bar and e > c * SE and r > 0:
        return "LOSS", 1, S, q, SE, c
    if e <= -gb and e < -c * SE and r < 0:
        return "GAIN (also a NOLOSS PASS)" + ("; interp gain bar %.2f" % gb if kind == "gain" else ""), 0, S, q, SE, c
    if e <= bar_nl and SE <= bar_nl:
        return "NOLOSS PASS", 0, S, q, SE, c
    return "NO DATA (SE %.2f %% against bar %.2f %%; not a loss)" % (SE, bar_nl), 4, S, q, SE, c


def a3_verdict(mean_eq, mean_raw, nulls, m, n_b, bar, bar_nl, k_sm, kind="noloss", gbar=None):
    """Addendum 3 item 7 (lines 265-276) in the form of each job, for the cross-check against the job log only."""
    if n_b < 2 or m < 1:
        return "NO DATA", 4, None
    e, r = mean_eq, mean_raw
    nm = mean(nulls) / math.sqrt(m)
    if kind == "falsifier":   # b141 :396-401
        if nm <= abs(bar):
            return ("PASS", 0, nm) if e <= bar else ("FAIL", 1, nm)
        if e < bar - 2.0 * nm:
            return "PASS", 0, nm
        if e > bar + 2.0 * nm:
            return "FAIL", 1, nm
        return "NO DATA (branch b)", 4, nm
    gb = gbar if (kind == "gain" and gbar is not None) else bar
    if nm <= bar_nl:
        if e <= -gb and r < 0:
            return "GAIN", 0, nm
        if e <= bar_nl:
            return "NOLOSS PASS", 0, nm
        if kind != "noloss_leg" and e * k_sm > bar and r > 0:
            return "LOSS", 1, nm
        return "NO DATA (branch a gap)", 4, nm
    if e < -2.0 * nm and e <= -gb and r < 0:
        return "GAIN", 0, nm
    if kind != "noloss_leg" and e > 2.0 * nm and e * k_sm > bar and r > 0:
        return "LOSS", 1, nm
    return "NO DATA (branch b: null above the bar)", 4, nm


# ---------------------------------------------------------------- leg values (spec items 2-3)
def parse_ts(s):
    for fmt in ("%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S"):
        try:
            return datetime.datetime.strptime(s.strip(), fmt)
        except ValueError:
            pass
    return None


def leg_vals(files, busy_util=None, th_bit=None, hw_bits=None, n_max=None, t_min=None):
    """f, th, hw, class from the busy env.gpu rows (the parse form of ink_b143_pfdet_r2.sh:310-321, b141 valv2.py :125-139);
    dur_s = last row time minus first row time over all rows of the leg."""
    busy_util = rv("leg_class", "busy_util", default=50.0) if busy_util is None else busy_util
    th_bit = int(str(rv("leg_class", "th_bit", default="0x20")), 0) if th_bit is None else th_bit
    hw_bits = int(str(rv("leg_class", "hw_bits", default="0xC8")), 0) if hw_bits is None else hw_bits
    n_max = rv("leg_class", "n_max_th", default=10.0) if n_max is None else n_max
    t_min = rv("leg_class", "t_min_th", default=75.0) if t_min is None else t_min
    rows, ts = [], []
    for fn in files:
        try:
            for l in open(fn, encoding="utf-8", errors="replace"):
                p = [x.strip() for x in l.split(",")]
                if len(p) < 8:
                    continue
                t = parse_ts(p[0])
                if t:
                    ts.append(t)
                try:
                    rows.append((float(p[3].split()[0]), float(p[6].split()[0]), int(p[7], 16)))
                except (ValueError, IndexError):
                    continue
        except OSError:
            pass
    dur = (max(ts) - min(ts)).total_seconds() if len(ts) >= 2 else None
    busy = [(sm, b) for sm, u, b in rows if u >= busy_util and sm > 0]
    if not busy:
        return dict(f=None, th=None, hw=None, cls=None, busy=0, rows=len(rows), dur_s=dur)
    f = sum(s for s, _ in busy) / len(busy)
    th = 100.0 * sum(1 for _, b in busy if b & th_bit) / len(busy)
    hw = sum(1 for _, b in busy if b & hw_bits)
    cls = "H" if hw > 0 else ("N" if th <= n_max else ("T" if th >= t_min else "X"))
    return dict(f=f, th=th, hw=hw, cls=cls, busy=len(busy), rows=len(rows), dur_s=dur)


# ---------------------------------------------------------------- constants from the job script
def grab(path, pattern, what, flags=re.M):
    try:
        txt = open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        raise ToolFault("cannot read %s (for %s)" % (path, what))
    mm = re.search(pattern, txt, flags)
    if not mm:
        raise ToolFault("%s: no match for %s (pattern %r)" % (path, what, pattern))
    return mm.groups(), "%s:%d" % (os.path.basename(path), txt.count("\n", 0, mm.start()) + 1)


# ---------------------------------------------------------------- the generic block / part engine
def pct_time(x, ref):      # a time row: positive = slower
    return 100.0 * (x / ref - 1.0)


def pct_rate_ms(x, ref):   # a rate loss from time values (b138 read, ink_b138_uqk_r2.sh:583)
    return 100.0 * (1.0 - ref / x)


def pct_rate(x, ref):      # a rate loss from rate values (b141 :357, b126 :348)
    return 100.0 * (1.0 - x / ref)


def eval_block(blk, short_default, tol_mode):
    """Spec item 5 with the TOL of addendum 4 (tol_mode "a4") or the TOL of the job (tol_mode "job": 3.0 N / 6.0 T)."""
    L = blk["legs"]
    short_default = blk.get("short", short_default)
    roles = ["A1", "B1", "B2", "A2"] if blk["form"] == "ABBA" else ["A1", "B1", "A2"]
    o = dict(name=blk["name"], form=blk["form"], valid=False, why=[], cls=None, tol=None, tol_why=None)
    if any(L.get(r) is None or L[r].get("f") is None for r in roles):
        o["why"].append("a leg has no busy clock row or no record")
        return o
    cl = [L[r]["cls"] for r in roles]
    o["classes"] = cl
    o["fm"] = sum(L[r]["f"] for r in roles) / len(roles)
    fa = (L["A1"]["f"] + L["A2"]["f"]) / 2.0
    o["dfA"] = 100.0 * abs(L["A1"]["f"] - L["A2"]["f"]) / fa
    if blk["form"] == "ABBA":
        fb = (L["B1"]["f"] + L["B2"]["f"]) / 2.0
        o["dfB"] = 100.0 * abs(L["B1"]["f"] - L["B2"]["f"]) / fb
    else:
        fb, o["dfB"] = L["B1"]["f"], None
    o["shift"] = 100.0 * (fb / fa - 1.0)
    durs = [L[r].get("dur_s") for r in roles]
    o["max_leg_s"] = max(durs) if all(d is not None for d in durs) else None
    if "H" in cl:
        o["why"].append("hardware slowdown bit (class H)")
        o["hstop"] = True
        return o
    if len(set(cl)) != 1 or cl[0] not in ("N", "T"):
        o["why"].append("the legs are not one class N or T (%s)" % " ".join(str(c) for c in cl))
        return o
    o["cls"] = cl[0]
    if tol_mode == "a4":
        o["tol"], o["tol_why"] = a4_tol(cl[0], o["max_leg_s"], short_default)
    else:
        o["tol"], o["tol_why"] = (3.0, "job TOL N") if cl[0] == "N" else (6.0, "job TOL T")
    if o["dfA"] > o["tol"]:
        o["why"].append("A1-A2 %.2f %% > TOL %.1f %%" % (o["dfA"], o["tol"]))
    if o["dfB"] is not None and o["dfB"] > o["tol"]:
        o["why"].append("B1-B2 %.2f %% > TOL %.1f %%" % (o["dfB"], o["tol"]))
    for r in roles:
        if L[r].get("vals") is None:
            o["why"].append("leg %s has no speed record" % L[r]["lab"])
    o["valid"] = not o["why"]
    return o


def rule_bar(fam, part, n):
    """(bar, source) from the rule file: bars.<family>.<part> = {"const": x} | {"c_over_sqrt_n": c, "table": {"n": x}}"""
    b = rv("bars", fam or "", part)
    if not isinstance(b, dict):
        return None, None
    if "const" in b:
        return float(b["const"]), "rule file bars.%s.%s" % (fam, part)
    t = b.get("table") or {}
    if str(n) in t:
        return float(t[str(n)]), "rule file bars.%s.%s table n %d" % (fam, part, n)
    if "c_over_sqrt_n" in b and n >= 1:
        return float(b["c_over_sqrt_n"]) / math.sqrt(n), "rule file bars.%s.%s (%.3f / sqrt %d)" % (fam, part, float(b["c_over_sqrt_n"]), n)
    return None, None


def score_part(F, P, tol_mode):
    """Items 6, 7 (addendum 4; addendum 3 for tol_mode "job") and 9 for one part (a speed row, or one part of a job row)."""
    blocks = P["blocks"]
    os_ = [eval_block(b, F.get("short_default", True), tol_mode) for b in blocks]
    out = dict(part=P["name"], row=P["row"], kind=P.get("kind", "noloss"), blocks=[])
    valid = [(b, o) for b, o in zip(blocks, os_) if o["valid"]]
    raw_only = P.get("raw_only", False)
    rbs = []
    for b, o in zip(blocks, os_):
        e = dict(o)
        e["legs"] = {r: (dict(lg) if lg else None) for r, lg in b["legs"].items()}
        if o["valid"]:
            L = b["legs"]; fm = o["fm"]
            As, Bs = [L["A1"], L["A2"]], ([L["B1"], L["B2"]] if b["form"] == "ABBA" else [L["B1"]])
            X = {x["lab"]: P["val"](x, fm, not raw_only) for x in As + Bs}
            R = {x["lab"]: P["val"](x, fm, False) for x in As + Bs}
            ae, ar = mean([X[x["lab"]] for x in As]), mean([R[x["lab"]] for x in As])
            rb = dict(eq_b=[P["d"](X[x["lab"]], ae) for x in Bs], raw_b=[P["d"](R[x["lab"]], ar) for x in Bs], leg_eq=X, leg_raw=R, fm=fm, cls=o["cls"])
            rb["d"] = [P["dsame"](X[L["A2"]["lab"]], X[L["A1"]["lab"]])]
            if b["form"] == "ABBA":
                rb["d"].append(P["dsame"](X[L["B2"]["lab"]], X[L["B1"]["lab"]]))
            rb["null_a3"] = max(abs(x) for x in rb["d"])
            rb["k"] = P["k"]([b], fm) if (o["cls"] == "T" and not P.get("sm_side_only")) else 1.0
            rb["k_sm"] = P["k_sm"]([b], fm) if o["cls"] == "T" else 1.0
            rbs.append(rb)
            e.update(rb)
        out["blocks"].append(e)
    m = len(valid)
    n_b = sum(len(rb["eq_b"]) for rb in rbs)
    out.update(m=m, n_b=n_b)
    if P.get("extra_nd"):
        out.update(verdict="NO DATA (%s; not a loss)" % P["extra_nd"], exit=4); return out
    if any(o.get("hstop") for o in os_):
        out.update(verdict="NO DATA (hardware slowdown bit: class H leg; not a loss)", exit=4); return out
    if F.get("guard2") and any(not os_[i - 1]["valid"] and not os_[i]["valid"] for i in range(1, len(os_))):
        out.update(verdict="NO DATA (2 invalid blocks in sequence, item 9; not a loss)", exit=4); return out
    if n_b < 2:
        out.update(verdict="NO DATA (%d valid B legs, need >= 2; not a loss)" % n_b, exit=4); return out
    classes = sorted(set(rb["cls"] for rb in rbs))
    if P.get("mixed_nd") and len(classes) > 1:
        out.update(verdict="NO DATA (valid blocks in two classes %s; the job rule; not a loss)" % "+".join(classes), exit=4); return out
    fb = mean([rb["fm"] for rb in rbs])
    if P.get("kagg") == "fb":   # k and k_SM at the mean clock of the valid blocks (b144 :424-427, :441; b143 one block)
        vb = [b for b, _o in valid]
        k = P["k"](vb, fb) if ("T" in classes and not P.get("sm_side_only")) else 1.0
        k_sm = P["k_sm"](vb, fb) if "T" in classes else 1.0
    else:                       # the largest k and the smallest k_SM of the valid blocks (b139 :516-518, b126 :375-376)
        k, k_sm = max(rb["k"] for rb in rbs), min(rb["k_sm"] for rb in rbs)
    eqs = [x for rb in rbs for x in rb["eq_b"]]
    raws = [x for rb in rbs for x in rb["raw_b"]]
    if P.get("agg") == "max":
        i = max(range(len(eqs)), key=lambda j: eqs[j]); me, mr = eqs[i], raws[i]
    else:
        me, mr = mean(eqs), mean(raws)
    bar, bar_src = rule_bar(F.get("family"), P["name"], n_b)
    if bar is None:
        bar, bar_src = P["bar0"](n_b), "the job script (not in the rule file)"
    out["bar_src"] = bar_src
    kind = P.get("kind", "noloss")
    bar_nl = bar / k if (kind != "falsifier" and bar >= 0) else bar
    ds = [x for rb in rbs for x in rb["d"]]
    out.update(mean_eq=me, mean_raw=mr, bar=bar, bar_nl=bar_nl, k=k, k_sm=k_sm, d=ds, classes=classes, fm=fb)
    form = blocks[0]["form"]
    if tol_mode == "a4":
        w, x, S, q, SE, c = a4_verdict(me, mr, ds, m, n_b, bar, bar_nl, k_sm, form, kind, P.get("gbar"))
        out.update(verdict=w, exit=x, S=S, q=q, SE=SE, c=c)
    else:
        w, x, nm = a3_verdict(me, mr, [rb["null_a3"] for rb in rbs], m, n_b, bar, bar_nl, k_sm, kind, P.get("gbar"))
        out.update(verdict=w, exit=x, NULL=mean([rb["null_a3"] for rb in rbs]), NULL_m=nm)
    return out


# ---------------------------------------------------------------- shared leg loaders and model helpers
def fans_plain(path):
    try:
        v = open(path, errors="replace").read().strip() or "empty"
    except OSError:
        v = "no fans.txt"
    return v == "on", v


def fans_rx(path, rx):
    try:
        t = open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        t = ""
    mm = re.search(rx, t)
    v = mm.group(1) if mm else "unread"
    return v == "on", v


def fans_okfile(out):   # b141 / b126 form: OUT/fans.ok or OUT/fans.notmax (b141 :212, :344-346; b126 :210, :324-329)
    if os.path.exists(os.path.join(out, "fans.ok")):
        return True, "on"
    try:
        return False, open(os.path.join(out, "fans.notmax")).read().strip()
    except OSError:
        return False, "no record"


def last_measure(d):
    try:
        rows = [json.loads(l) for l in open(os.path.join(d, "ink-replay.jsonl"), encoding="utf-8") if l.strip()]
        return (rows[-1].get("measure") or {}) if rows else {}
    except (OSError, ValueError):
        return None


def mk_leg(lab, files):
    lv = leg_vals(files)
    lv.update(lab=lab)
    return lv


def leg8(out, lab, fields):
    """An ink_replay leg folder OUT/LAB: env.gpu files + the last measure record (fields must be numbers)."""
    d = os.path.join(out, lab)
    if not os.path.isdir(d):
        return None
    lg = mk_leg(lab, sorted(glob.glob(os.path.join(d, "*.env.gpu"))))
    m = last_measure(d)
    lg["vals"] = {k: float(m[k]) for k in fields} if (m and all(isinstance(m.get(k), (int, float)) for k in fields)) else None
    return lg


def move(a, c, F0):
    return lambda f_from, f_to: (a + c * F0 / f_to) / (a + c * F0 / f_from)


def share(a, c, F0):
    return lambda f: (c * F0 / f) / (a + c * F0 / f)


def kfit(a, c, F0):
    return lambda f: (a + c * F0 / f) / (a + c)


def amean(blks, key):   # the mean over the blocks of the A-leg RAW mean of each block
    return mean([(b["legs"]["A1"]["vals"][key] + b["legs"]["A2"]["vals"][key]) / 2.0 for b in blks])


def blk(name, legs, labs, short=None):
    d = dict(name=name, form="ABBA", legs=dict(zip(("A1", "B1", "B2", "A2"), [legs.get(x) for x in labs])))
    if short is not None:
        d["short"] = short
    return d


# ---------------------------------------------------------------- family adapters
def adapter_b143(out, script):
    src, C = {}, {}
    g, src["LEG"] = grab(script, r"^LEG_A=([\d.]+); LEG_B=([\d.]+); LEG_F0=([\d.]+)", "LEG_A/LEG_B/LEG_F0")
    C["LEG_A"], C["LEG_B"], C["F0"] = map(float, g)
    g, src["READ"] = grab(script, r"^READ_A=([\d.]+); READ_B=([\d.]+)", "READ_A/READ_B")
    C["READ_A"], C["READ_B"] = map(float, g)
    g, src["NOISE"] = grab(script, r"^NOISE1=([\d.]+); NOISE2=([\d.]+)", "NOISE1/NOISE2")
    C["NOISE2"] = float(g[1])
    g, src["BARS"] = grab(script, r'\("noloss8_write", "ms", NOISE2\), \("noloss8_task", "task", ([\d.]+)\)', "noloss8 bars")
    C["BAR_TASK"] = float(g[0])
    g, src["SMONLY"] = grab(script, r"^V2_SM_SIDE_ONLY=(\d)", "V2_SM_SIDE_ONLY")
    sm_only = int(g[0])
    _g, src["LEGS"] = grab(script, r'C8, P8 = \["c8", "c8-r2"\], \["p8", "p8-r2"\]', "the ABBA leg labels")
    _g, src["KTASK"] = grab(script, r"k_row = k_w if key == \"ms\" else ta / \(ra / k_r \+ \(ta - ra\) / k_w\)", "the task k form")
    _g, src["SMTASK"] = grab(script, r"sfun = sw if key == \"ms\" else \(lambda f: \(ra \* sr\(f\) \+ \(ta - ra\) \* sw\(f\)\) / ta\)", "the task SM share form")
    F0 = C["F0"]
    WM, RM = move(C["LEG_A"], C["LEG_B"], F0), move(C["READ_A"], C["READ_B"], F0)
    sw, sr = share(C["LEG_A"], C["LEG_B"], F0), share(C["READ_A"], C["READ_B"], F0)
    kw, kr = kfit(C["LEG_A"], C["LEG_B"], F0), kfit(C["READ_A"], C["READ_B"], F0)
    L = {lab: leg8(out, lab, ("ms_per_token", "task_ms", "read_ms")) for lab in ("c8", "p8", "p8-r2", "c8-r2")}
    B = [blk("8K c8 p8 p8-r2 c8-r2", L, ("c8", "p8", "p8-r2", "c8-r2"), True)]

    def k_task(bs, f):
        ra, ta = amean(bs, "read_ms"), amean(bs, "task_ms")
        return ta / (ra / kr(f) + (ta - ra) / kw(f))

    def ksm_task(bs, f):
        ra, ta = amean(bs, "read_ms"), amean(bs, "task_ms")
        s = lambda x: (ra * sr(x) + (ta - ra) * sw(x)) / ta
        return s(F0) / s(f)

    fok, fv = fans_plain(os.path.join(out, "fans.txt"))
    xnd = None if fok else "fans not at max (cooler_boost %s; the job rule, checklist item 17)" % fv
    com = dict(blocks=B, d=pct_time, dsame=pct_time, sm_side_only=sm_only, extra_nd=xnd, kagg="fb")
    parts = [
        dict(com, name="noloss8_write", row="noloss8_write", val=lambda x, f, eq: x["vals"]["ms_per_token"] * (WM(x["f"], f) if eq else 1.0),
             bar0=lambda n: C["NOISE2"], k=lambda bs, f: kw(f), k_sm=lambda bs, f: sw(F0) / sw(f), logrx=r"^(PASS|FAIL|NO DATA) noloss8_write:", lognum="mean EQ"),
        dict(com, name="noloss8_task", row="noloss8_task",
             val=lambda x, f, eq: (x["vals"]["read_ms"] * RM(x["f"], f) + (x["vals"]["task_ms"] - x["vals"]["read_ms"]) * WM(x["f"], f)) if eq else x["vals"]["task_ms"],
             bar0=lambda n: C["BAR_TASK"], k=k_task, k_sm=ksm_task, logrx=r"^(PASS|FAIL|NO DATA) noloss8_task:", lognum="mean EQ"),
    ]
    return dict(family="b143", parts=parts, short_default=True, consts=C, src=src, fans=fv,
                model="EQ: 8K write %.3f + %.3f x F0/f, read %.1f + %.1f x F0/f, F0 %.1f (%s, %s)" % (C["LEG_A"], C["LEG_B"], C["READ_A"], C["READ_B"], F0, src["LEG"], src["READ"]),
                checks_files=["pfdet-checks.txt"])


def adapter_b139(out, script, mode):
    src = {}
    ver = os.path.join(os.path.dirname(script), "b139_verify.py")
    g, src["F0"] = grab(ver, r"^F0 = ([\d.]+)", "F0"); F0 = float(g[0])
    g, src["W"] = grab(ver, r"^WA, WB = ([\d.]+), ([\d.]+)", "WA, WB"); WA, WB = map(float, g)
    g, src["NOISE1"] = grab(ver, r"^NOISE1 = ([\d.]+)", "NOISE1"); N1 = float(g[0])
    g, src["LAYOUT"] = grab(ver, r'"%s": dict\(.*?off="(\w+)", on="(\w+)"' % mode, "LAYOUT %s off/on" % mode); off, on = g
    g, src["SMONLY"] = grab(script, r"^VAL_SM_SIDE_ONLY=(\d)", "VAL_SM_SIDE_ONLY"); sm_only = int(g[0])
    _g, src["BAR"] = grab(ver, r"^    bar = NOISE1 / math\.sqrt\(n\)", "the S8 bar form")
    _g, src["KROW"] = grab(ver, r"^    k, k_sm_row = max\(ks\), min\(ksm\)", "the row k / k_SM form")
    WM, sw, kw = move(WA, WB, F0), share(WA, WB, F0), kfit(WA, WB, F0)
    B = []
    for kb in (1, 2, 3):
        labs = ("p%d-%s" % (2 * kb - 1, off), "p%d-%s" % (2 * kb - 1, on), "p%d-%s" % (2 * kb, on), "p%d-%s" % (2 * kb, off))
        if kb == 3 and not any(os.path.isdir(os.path.join(out, x)) for x in labs):
            continue   # block 3 runs only when block 1 or 2 is invalid (b139_verify.py:562)
        L = {lab: leg8(out, lab, ("ms_per_token",)) for lab in labs}
        B.append(blk("S8 block %d %s" % (kb, " ".join(labs)), L, labs, True))
    fok, fv = fans_rx(os.path.join(out, "fans.txt"), r"cooler_boost=(\S+)")
    xnd = None if fok else "fans not at max (cooler_boost=%s; the job rule)" % fv
    parts = [dict(name="S8", row="S8", blocks=B, d=pct_time, dsame=pct_time, sm_side_only=sm_only, extra_nd=xnd,
                  val=lambda x, f, eq: x["vals"]["ms_per_token"] * (WM(x["f"], f) if eq else 1.0),
                  bar0=lambda n: N1 / math.sqrt(n), k=lambda bs, f: kw(f), k_sm=lambda bs, f: sw(F0) / sw(f),
                  logrx=r"(PASS S8|S8 LOSS|NO DATA S8)", lognum="mean EQ")]
    return dict(family="b139" + mode, parts=parts, short_default=True, guard2=True, consts=dict(F0=F0, WA=WA, WB=WB, NOISE1=N1, off=off, on=on),
                src=src, fans=fv, model="EQ: 8K write %.3f + %.3f x F0/f, F0 %.1f (%s)" % (WA, WB, F0, src["W"]), checks_files=["verify.txt", "blocks.txt"])


B138_SPEED = re.compile(r"read (\d+) tok in ([\d.]+) ms \(([\d.]+) tok/s\) \| write (\d+) tok, ([\d.]+) ms a token, step ([\d.]+) ms x ([\d.]+) tok \| task ([\d.]+) ms")


def adapter_b138(out, script):
    src = {}
    g, src["F0"] = grab(script, r"^F0 = ([\d.]+)", "F0"); F0 = float(g[0])
    g, src["KREAD"] = grab(script, r"^def k_read\(f\): return \(([\d.]+) \+ ([\d.]+) \* F0 / f\) / \(([\d.]+) \+ ([\d.]+)\)", "k_read"); RA, RB = float(g[0]), float(g[1])
    g, src["NOISE2"] = grab(script, r"^NOISE2 = ([\d.]+)", "NOISE2"); N2 = float(g[0])
    g, src["BAR"] = grab(script, r'^    BAR = \{"noloss_read": ([\d.]+), "noloss_write": NOISE2\}', "BAR"); BR = float(g[0])
    g, src["SMONLY"] = grab(script, r"^V2_SM_SIDE_ONLY=(\d)", "V2_SM_SIDE_ONLY"); sm_only = int(g[0])
    _g, src["RAWONLY"] = grab(script, r"null = max\(abs\(loss\(RAW, key, \"T2\", \"T1\"\)\), abs\(loss\(RAW, key, \"U2\", \"U1\"\)\)\)", "the RAW-only NULL form")
    kr = kfit(RA, RB, F0)
    builds = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(out, "*", "T1")))
    if not builds:
        raise ToolFault("no <build>/T1 folder in %s" % out)
    b = builds[0]
    L = {}
    for lab in ("T1", "U1", "U2", "T2"):
        d = os.path.join(out, b, lab)
        lg = mk_leg(lab, sorted(glob.glob(os.path.join(d, "*.env.gpu"))))
        try:
            last = open(os.path.join(d, "leg.log"), encoding="utf-8", errors="replace").read().strip().splitlines()[-1]
        except (OSError, IndexError):
            last = ""
        mm = B138_SPEED.search(last)
        lg["vals"] = {"read_ms": float(mm.group(2)), "ms_token": float(mm.group(5)), "task_ms": float(mm.group(8))} if mm else None
        L[lab] = lg
    B = [blk("%s T1 U1 U2 T2" % b, L, ("T1", "U1", "U2", "T2"), False)]
    fok, fv = fans_plain(os.path.join(out, "fans.txt"))
    xnd = None if fok else "fans not at max (cooler_boost %s; the job rule)" % fv
    com = dict(blocks=B, raw_only=True, sm_side_only=sm_only, extra_nd=xnd, k=lambda bs, f: kr(f), k_sm=lambda bs, f: 1.0)
    parts = [
        dict(com, name="noloss_read", row="noloss_read", val=lambda x, f, eq: x["vals"]["read_ms"], d=pct_rate_ms, dsame=pct_rate_ms,
             bar0=lambda n: BR, logrx=r" noloss_read +(PASS|FAIL|NO DATA)", lognum="mean RAW"),
        dict(com, name="noloss_write", row="noloss_write", val=lambda x, f, eq: x["vals"]["ms_token"], d=pct_time, dsame=pct_time,
             bar0=lambda n: N2, logrx=r" noloss_write +(PASS|FAIL|NO DATA)", lognum="mean RAW"),
    ]
    return dict(family="b138", parts=parts, short_default=False, consts=dict(F0=F0, READ_A=RA, READ_B=RB, NOISE2=N2, BAR_READ=BR), src=src, fans=fv,
                model="RAW only (no clock model on GGUF); class T k = k_read %.1f + %.1f x F0/f (%s); k_SM 1" % (RA, RB, src["KREAD"]),
                checks_files=[os.path.join(b, "checks.txt")])


def adapter_b144(out, script):
    src, C = {}, {}
    g, src["LEG"] = grab(script, r"^LEG_A=([\d.]+); LEG_B=([\d.]+); LEG_F0=([\d.]+)", "LEG"); C["LEG_A"], C["LEG_B"], C["F0"] = map(float, g)
    g, src["SM64"] = grab(script, r"^SM_SHARE_64K=([\d.]+)", "SM_SHARE_64K"); C["SM64"] = float(g[0])
    g, src["NOISE"] = grab(script, r"^NOISE1=([\d.]+); NOISE2=([\d.]+)", "NOISE"); C["NOISE1"], C["NOISE2"] = map(float, g)
    g, src["RD"] = grab(script, r"^RD_A=([\d.]+); RD_B=([\d.]+)", "RD"); C["RD_A"], C["RD_B"] = map(float, g)
    g, src["TB8"] = grab(script, r"^TASK_BAR8=([\d.]+)", "TASK_BAR8"); C["TASK_BAR8"] = float(g[0])
    g, src["NL64"] = grab(script, r"^NOLOSS64=([\d.]+)", "NOLOSS64"); C["NOLOSS64"] = float(g[0])
    g, src["SMONLY"] = grab(script, r"^VAL_SM_SIDE_ONLY=(\d)", "VAL_SM_SIDE_ONLY"); sm_only = int(g[0])
    _g, src["PARTS8"] = grab(script, r'speed_row\("8K", \[\("write_mean", "write", "noloss", NOISE2, True, "mean", None\), \("write_pair", "write", "noloss_leg", NOISE1, True, "max", None\),', "the 8K parts")
    _g, src["PARTS64"] = grab(script, r'speed_row\("64K", \[\("task", "task", "gain", NOLOSS64, True, "mean", 0\.0\), \("read_ms", "read", "gain", NOLOSS64, True, "mean", 0\.0\),', "the 64K parts")
    _g, src["MIXND"] = grab(script, r'nodata\(row, "valid %s blocks in two classes', "mixed classes = NO DATA")
    F0, SM64 = C["F0"], C["SM64"]
    RM, W8 = move(C["RD_A"], C["RD_B"], F0), move(C["LEG_A"], C["LEG_B"], F0)
    W64 = lambda f_from, f_to: (1.0 - SM64) + SM64 * (f_from / f_to)
    s_read, s_w8 = share(C["RD_A"], C["RD_B"], F0), share(C["LEG_A"], C["LEG_B"], F0)
    s_w64 = lambda f: (SM64 * F0 / f) / ((1.0 - SM64) + SM64 * F0 / f)
    k_r, k_w8 = kfit(C["RD_A"], C["RD_B"], F0), kfit(C["LEG_A"], C["LEG_B"], F0)
    k_w64 = lambda f: (1.0 - SM64) + SM64 * F0 / f
    fields = ("task_ms", "read_ms", "ms_per_token")
    BL = {"8K": [("c8", "t8", "t8-r2", "c8-r2"), ("c8-k2", "t8-k2", "t8-r2-k2", "c8-r2-k2")],
          "64K": [("c64", "t64", "t64-r2", "c64-r2"), ("c64-k2", "t64-k2", "t64-r2-k2", "c64-r2-k2")]}
    BS = {}
    for ctx, lst in BL.items():
        BS[ctx] = []
        for i, labs in enumerate(lst):
            if not os.path.isdir(os.path.join(out, labs[0])):
                continue   # the job skips a block whose first leg did not run (b144 :393)
            L = {lab: leg8(out, lab, fields) for lab in labs}
            BS[ctx].append(blk("%s block %d %s" % (ctx, i + 1, " ".join(labs)), L, labs, ctx == "8K"))
    try:
        FANS = (open(os.path.join(out, "fans.txt")).read().split() + ["-", "-"])[1]   # b144 :471
    except OSError:
        FANS = "no-record"
    xnd = None if FANS == "on" else "fans not at max (cooler_boost %s; the job rule)" % FANS
    parts = []
    for ctx, row, plist in (("8K", "noloss8", [("write_mean", "write", "noloss", C["NOISE2"], "mean", None), ("write_pair", "write", "noloss_leg", C["NOISE1"], "max", None),
                                               ("task_mean", "task", "noloss", C["TASK_BAR8"], "mean", None)]),
                            ("64K", "gain64", [("task", "task", "gain", C["NOLOSS64"], "mean", 0.0), ("read_ms", "read", "gain", C["NOLOSS64"], "mean", 0.0),
                                               ("write", "write", "noloss", C["NOISE2"], "mean", None)])):
        wm, sw, kw = (W8, s_w8, k_w8) if ctx == "8K" else (W64, s_w64, k_w64)
        for name, met, kind, bar0, agg, gbar in plist:
            def val(x, f, eq, met=met, wm=wm):
                v = x["vals"]
                gr, gw = (RM(x["f"], f), wm(x["f"], f)) if eq else (1.0, 1.0)
                if met == "write":
                    return v["ms_per_token"] * gw
                if met == "read":
                    return v["read_ms"] * gr
                return v["read_ms"] * gr + (v["task_ms"] - v["read_ms"]) * gw

            def kf(bs, f, met=met, kw=kw):
                if met == "read":
                    return k_r(f)
                if met == "write":
                    return kw(f)
                ra, ta = amean(bs, "read_ms"), amean(bs, "task_ms")
                return ta / (ra / k_r(f) + (ta - ra) / kw(f))

            def ksf(bs, f, met=met, sw=sw):
                if met == "read":
                    return s_read(F0) / s_read(f)
                if met == "write":
                    return sw(F0) / sw(f)
                ra, ta = amean(bs, "read_ms"), amean(bs, "task_ms")
                s = lambda y: (ra * s_read(y) + (ta - ra) * sw(y)) / ta
                return s(F0) / s(f)
            parts.append(dict(name="%s %s" % (row, name), row=row, blocks=BS[ctx], val=val, d=pct_time, dsame=pct_time, kind=kind, gbar=gbar, agg=agg,
                              bar0=(lambda n, b=bar0: b), k=kf, k_sm=ksf, kagg="fb", mixed_nd=True, sm_side_only=sm_only, extra_nd=xnd,
                              logrx=r"^ROW %s %s: " % (row, name), lognum="EQ"))
    return dict(family="b144", parts=parts, short_default=True, consts=C, src=src, fans=FANS,
                model="EQ: read %.1f + %.1f x F0/f; 8K write %.3f + %.3f x F0/f; 64K write share %.4f; F0 %.1f (%s, %s, %s)" % (
                    C["RD_A"], C["RD_B"], C["LEG_A"], C["LEG_B"], SM64, F0, src["RD"], src["LEG"], src["SM64"]),
                checks_files=["macro-checks.txt", "checks.txt", "score.txt"])


B141_TASK, B141_W, B141_R = re.compile(r"task ([\d.]+) s"), re.compile(r"write \d+ tok, ([\d.]+) tok/s"), re.compile(r"read \d+ tok, ([\d.]+) tok/s")


def adapter_b141(out, script):
    src = {}
    g, src["KREAD"] = grab(script, r"^RA, RB = ([\d.]+), ([\d.]+)", "RA, RB"); RA, RB = map(float, g)
    g, src["F0"] = grab(script, r"^LEG_A, LEG_B, F0 = ([\d.]+), ([\d.]+), ([\d.]+)", "F0"); F0 = float(g[2])
    g, src["FALS"] = grab(script, r'^FALS = \{"N2": \{"task": ([\d.]+), "write": ([\d.]+), "read": ([\d.]+)\}, "N4": \{"task": ([\d.]+), "write": ([\d.]+), "read": None\}\}', "FALS")
    FALS = {"N2": {"task": float(g[0]), "write": float(g[1]), "read": float(g[2])}, "N4": {"task": float(g[3]), "write": float(g[4])}}
    g, src["SMONLY"] = grab(script, r"^export VAL_K_SMSIDE=(\d)", "VAL_K_SMSIDE"); sm_only = int(g[0])
    _g, src["DLT"] = grab(script, r'def dlt\(k, x, a\): return 100\.0 \* \(x / a - 1\.0\) if k == "task" else 100\.0 \* \(1\.0 - x / a\)', "the d form")
    kr = kfit(RA, RB, F0)

    def leg(lab):
        p = os.path.join(out, lab + ".log")
        if not os.path.exists(p):
            return None
        s = open(p, errors="replace").read()
        t, w, r = B141_TASK.findall(s), B141_W.findall(s), B141_R.findall(s)
        lg = mk_leg(lab, [os.path.join(out, lab + ".env.gpu")])
        lg["vals"] = {"task": float(t[-1]), "write": float(w[-1]), "read": float(r[-1])} if (t and w and r) else None
        return lg
    BS = {}
    for tag in ("N2", "N4"):
        x = tag.lower()
        lst = [("a-" + x, "b-" + x, "b-%sb" % x, "a-%sb" % x)]
        if os.path.exists(os.path.join(out, "a-%sc.log" % x)):
            lst.append(("a-%sc" % x, "b-%sc" % x, "b-%sd" % x, "a-%sd" % x))
        BS[tag] = [blk("%s block %d %s" % (tag, i + 1, " ".join(labs)), {lab: leg(lab) for lab in labs}, labs, True) for i, labs in enumerate(lst)]
    fok, fv = fans_okfile(out)
    xnd = None if fok else "fans not at max (cooler_boost %s; the job rule)" % fv
    parts = []
    for tag in ("N2", "N4"):
        for key, mn in FALS[tag].items():
            bar0 = 100.0 * (mn - 1.0) if key == "task" else 100.0 * (1.0 - mn)
            parts.append(dict(name="G7 %s %s" % (tag, key), row="G7 %s %s" % (tag, key), blocks=BS[tag], raw_only=True,
                              val=(lambda x, f, eq, key=key: x["vals"][key]), d=(pct_time if key == "task" else pct_rate), dsame=pct_time,
                              kind=("noloss" if bar0 >= 0 else "falsifier"), bar0=(lambda n, b=bar0: b), k=lambda bs, f: kr(f), k_sm=lambda bs, f: 1.0,
                              sm_side_only=sm_only, extra_nd=xnd, logrx=r"^ROW G7 %s %s " % (tag, key), lognum="RAW"))
    return dict(family="b141", parts=parts, short_default=True, consts=dict(F0=F0, RA=RA, RB=RB, FALS=FALS), src=src, fans=fv,
                model="RAW only (N2 / N4, no clock model); class T no-loss k = k_read %.1f + %.1f x F0/f (%s); gain falsifiers keep the bar" % (RA, RB, src["KREAD"]),
                checks_files=["checks.txt", "verify.txt", "score.txt"])


def adapter_b126(out, script):
    src = {}
    g, src["FIT"] = grab(script, r"^F0 = ([\d.]+); RA, RB = ([\d.]+), ([\d.]+); SW = ([\d.]+)", "F0 RA RB SW"); F0, RA, RB, SW = map(float, g)
    g, src["BAR0"] = grab(script, r'BAR0 = \{"task": ([\d.]+), "read": ([\d.]+), "write": ([\d.]+)\}', "BAR0"); BAR0 = dict(zip(("task", "read", "write"), map(float, g)))
    g, src["SMONLY"] = grab(script, r"^export VAL_K_SMSIDE=(\d)", "VAL_K_SMSIDE"); sm_only = int(g[0])
    _g, src["VALS"] = grab(script, r'return \{"read": rd \* gr, "task": rd \* gr \+ \(tk - rd\) \* gw, "write": tp / gw\}', "the EQ form")
    _g, src["KSM"] = grab(script, r"st_f = \(ra \* s_read\(f\) \+ da \* s_w64\(f\)\) / ta; st_0 = \(r0 \* s_read\(F0\) \+ d0 \* s_w64\(F0\)\) / \(r0 \+ d0\)", "the task k_SM form")
    fit_move = move(RA, RB, F0)
    share_move = lambda f_from, f_to: (1.0 - SW) + SW * (f_from / f_to)
    s_read = share(RA, RB, F0)
    s_w64 = lambda f: SW * F0 / f / ((1.0 - SW) + SW * F0 / f)
    kr, kw = kfit(RA, RB, F0), (lambda f: (1.0 - SW) + SW * F0 / f)
    fields = ("read_ms", "task_ms", "gen_tps")
    lst = [("c1", "t1", "t2", "c2")] + ([("c3", "t3", "t4", "c4")] if os.path.isdir(os.path.join(out, "c3")) else [])
    B = [blk("64K block %d %s" % (i + 1, " ".join(labs)), {lab: leg8(out, lab, fields) for lab in labs}, labs, False) for i, labs in enumerate(lst)]
    fok, fv = fans_okfile(out)
    xnd = None if fok else "fans not at max (cooler_boost %s; the job rule)" % fv

    def val(x, fr, eq, key):
        v = x["vals"]; rd, tk, tp = v["read_ms"], v["task_ms"], v["gen_tps"]
        if not eq:
            return {"read": rd, "task": tk, "write": tp}[key]
        gr, gw = fit_move(x["f"], fr), share_move(x["f"], fr)
        return {"read": rd * gr, "task": rd * gr + (tk - rd) * gw, "write": tp / gw}[key]

    def kb(bs, f, key):
        if key == "read":
            return kr(f)
        if key == "write":
            return kw(f)
        ta, ra = amean(bs, "task_ms"), amean(bs, "read_ms")
        return ta / (ra / kr(f) + (ta - ra) / kw(f))

    def ksb(bs, f, key):
        if key == "read":
            return s_read(F0) / s_read(f)
        if key == "write":
            return s_w64(F0) / s_w64(f)
        ta, ra = amean(bs, "task_ms"), amean(bs, "read_ms")
        da = ta - ra; r0, d0 = ra / kr(f), da / kw(f)
        return ((r0 * s_read(F0) + d0 * s_w64(F0)) / (r0 + d0)) / ((ra * s_read(f) + da * s_w64(f)) / ta)
    parts = [dict(name="NOLOSS64 %s" % key, row="NOLOSS64 %s" % key, blocks=B, val=(lambda x, f, eq, key=key: val(x, f, eq, key)),
                  d=(pct_rate if key == "write" else pct_time), dsame=pct_time, bar0=(lambda n, b=BAR0[key]: b),
                  k=(lambda bs, f, key=key: kb(bs, f, key)), k_sm=(lambda bs, f, key=key: ksb(bs, f, key)), sm_side_only=sm_only, extra_nd=xnd,
                  logrx=r"^ROW NOLOSS64 %s\s" % key, lognum="EQ") for key in ("task", "read", "write")]
    return dict(family="b126", parts=parts, short_default=False, consts=dict(F0=F0, RA=RA, RB=RB, SW=SW, BAR0=BAR0), src=src, fans=fv,
                model="EQ: read %.1f + %.1f x F0/f; 64K decode share %.4f (%s)" % (RA, RB, SW, src["FIT"]), checks_files=["checks.txt", "score.txt"])


LOGS = []   # the job logs of the current re-score (rescore() sets them; an adapter reads a job NO DATA reason from them)


def adapter_b149(out, script):
    src = {}
    g, src["FIT"] = grab(script, r"^F0 = ([\d.]+); RA, RB = ([\d.]+), ([\d.]+); LA, LB = ([\d.]+), ([\d.]+); SW = ([\d.]+)", "F0 RA RB LA LB SW")
    F0, RA, RB, LA, LB, SW = map(float, g)
    g, src["BAR0"] = grab(script, r'^BAR0 = \{"8K": \{"task": ([\d.]+), "read": ([\d.]+), "write": ([\d.]+)\}, "64K": \{"task": ([\d.]+), "read": ([\d.]+), "write": ([\d.]+)\}\}', "BAR0")
    g = list(map(float, g)); BAR0 = {"8K": dict(zip(("task", "read", "write"), g[:3])), "64K": dict(zip(("task", "read", "write"), g[3:]))}
    _g, src["WKEY"] = grab(script, r'^WKEY = \{"8K": "ms_per_token", "64K": "gen_tps"\}', "WKEY")
    g, src["SMONLY"] = grab(script, r"^export VAL_K_SMSIDE=(\d)", "VAL_K_SMSIDE"); sm_only = int(g[0])
    _g, src["K"] = grab(script, r'k = \{"task": 1\.0, "read": 1\.0, "write": 1\.0\} if K_SMSIDE else \{"task": ta / \(r0 \+ d0\), "read": kr, "write": kw\}', "the k form")
    WKEY = {"8K": "ms_per_token", "64K": "gen_tps"}
    s_read = share(RA, RB, F0); kr = kfit(RA, RB, F0); mv_read = move(RA, RB, F0)
    s_w = {"8K": share(LA, LB, F0), "64K": (lambda f: SW * F0 / f / ((1.0 - SW) + SW * F0 / f))}
    k_w = {"8K": kfit(LA, LB, F0), "64K": (lambda f: (1.0 - SW) + SW * F0 / f)}
    mv_w = {"8K": move(LA, LB, F0), "64K": (lambda f_from, f_to: (1.0 - SW) + SW * (f_from / f_to))}
    BL = {"8K": [("c8a", "t8a", "t8b", "c8b"), ("c8c", "t8c", "t8d", "c8d")], "64K": [("c64a", "t64a", "t64b", "c64b"), ("c64c", "t64c", "t64d", "c64d")]}
    fok, fv = fans_okfile(out)
    clamped = set()
    for p in LOGS:
        try:
            for l in open(p, errors="replace"):
                mm = re.match(r"CLAMPED: (\S+) ", l)
                if mm:
                    clamped.add(mm.group(1))
        except OSError:
            pass
    parts = []
    for ctx in ("8K", "64K"):
        lst = [BL[ctx][0]] + ([BL[ctx][1]] if os.path.isdir(os.path.join(out, BL[ctx][1][0])) else [])
        wk = WKEY[ctx]
        B = [blk("%s block %d %s" % (ctx, i + 1, " ".join(labs)), {lab: leg8(out, lab, ("read_ms", "task_ms", wk)) for lab in labs}, labs, ctx == "8K") for i, labs in enumerate(lst)]
        clc = sorted(k for labs in lst for k in labs if k in clamped)
        xnd = ("fans not at max (cooler_boost %s; the job rule)" % fv) if not fok else (("chunk clamped to < 1024 on %s (the job rule, from the job log)" % ",".join(clc)) if clc else None)

        def val(x, fr, eq, key, ctx=ctx, wk=wk):
            v = x["vals"]; rd, tk, w = v["read_ms"], v["task_ms"], v[wk]
            if not eq:
                return {"read": rd, "task": tk, "write": w}[key]
            gr, gw = mv_read(x["f"], fr), mv_w[ctx](x["f"], fr)
            return {"read": rd * gr, "task": rd * gr + (tk - rd) * gw, "write": w * gw if wk == "ms_per_token" else w / gw}[key]

        def kb(bs, f, key, ctx=ctx):
            if key == "read":
                return kr(f)
            if key == "write":
                return k_w[ctx](f)
            ta, ra = amean(bs, "task_ms"), amean(bs, "read_ms")
            return ta / (ra / kr(f) + (ta - ra) / k_w[ctx](f))

        def ksb(bs, f, key, ctx=ctx):
            if key == "read":
                return s_read(F0) / s_read(f)
            if key == "write":
                return s_w[ctx](F0) / s_w[ctx](f)
            ta, ra = amean(bs, "task_ms"), amean(bs, "read_ms")
            da = ta - ra; r0, d0 = ra / kr(f), da / k_w[ctx](f)
            return ((r0 * s_read(F0) + d0 * s_w[ctx](F0)) / (r0 + d0)) / ((ra * s_read(f) + da * s_w[ctx](f)) / ta)
        for key in ("task", "read", "write"):
            parts.append(dict(name="NOLOSS %s %s" % (ctx, key), row="NOLOSS %s %s" % (ctx, key), blocks=B, val=(lambda x, f, eq, key=key, val=val: val(x, f, eq, key)),
                              d=(pct_rate if (key == "write" and wk == "gen_tps") else pct_time), dsame=pct_time, bar0=(lambda n, b=BAR0[ctx][key]: b),
                              k=(lambda bs, f, key=key, kb=kb: kb(bs, f, key)), k_sm=(lambda bs, f, key=key, ksb=ksb: ksb(bs, f, key)), sm_side_only=sm_only,
                              extra_nd=xnd, logrx=r"^ROW NOLOSS %s %s " % (ctx, key), lognum="EQ"))
    return dict(family="b149", parts=parts, short_default=True, consts=dict(F0=F0, RA=RA, RB=RB, LA=LA, LB=LB, SW=SW, BAR0=BAR0), src=src, fans=fv,
                model="EQ: read %.1f + %.1f x F0/f; 8K write %.3f + %.3f x F0/f; 64K decode share %.4f (%s)" % (RA, RB, LA, LB, SW, src["FIT"]),
                checks_files=["checks.txt", "score.txt"], clamped=sorted(clamped))


B152_RX = re.compile(r"read (\d+) tok in ([\d.]+) ms \(([\d.]+) tok/s\) \| write (\d+) tok, ([\d.]+) ms a token, step ([\d.]+) ms x ([\d.]+) tok \| task ([\d.]+) ms, fixed ([\d.]+) ms \| answers ([0-9a-f]+)")
B152_RXM = re.compile(r"(PASS|FAIL) \| N (\d+) \| read (\d+) tok, ([\d.]+) tok/s \| write (\d+) tok, ([\d.]+) tok/s.*?\| task ([\d.]+) s \| answers ([0-9a-f]+)")


def adapter_b152(out, script):
    src = {}
    g, src["NOISE1"] = grab(script, r"^NOISE1=([\d.]+)", "NOISE1"); N1 = float(g[0])
    g, src["BAR_N2"] = grab(script, r"^BAR_N2=([\d.]+)", "BAR_N2"); BN2 = float(g[0])
    g, src["LEG"] = grab(script, r"^LEG_A=([\d.]+); LEG_B=([\d.]+); LEG_F0=([\d.]+)", "LEG"); LA, LB, F0 = map(float, g)
    g, src["RD"] = grab(script, r"^RD_A=([\d.]+); RD_B=([\d.]+)", "RD"); RA, RB = map(float, g)
    g, src["SM64"] = grab(script, r"^SM64=([\d.]+)", "SM64"); SM64 = float(g[0])
    g, src["SMONLY"] = grab(script, r"^VAL_SM_ONLY=(\d)", "VAL_SM_ONLY"); sm_only = int(g[0])
    _g, src["EQ"] = grab(script, r'return \{"task": rd \+ \(r\["task"\] - r\["read_ms"\]\) \* gw, "read_ms": rd\}', "the EQ form")
    _g, src["KSM"] = grab(script, r"sf, s0 = share\(ard, ars, fr, name\), share\(ard0, ars0, F0, name\)", "the task k_SM form")
    rfit = lambda f: RA + RB * (F0 / f)
    lfit = lambda f: LA + LB * (F0 / f)

    def sh(a_read, a_rest, f, ctx):
        sr = (RB * F0 / f) / rfit(f)
        sl = ((LB * F0 / f) / lfit(f)) if ctx == "8K" else SM64
        return (a_read * sr + a_rest * sl) / (a_read + a_rest)

    def skipped(d):
        return os.path.exists(os.path.join(d, "skipped"))

    def rpl(lab):
        d = os.path.join(out, lab)
        if not os.path.isdir(d) or skipped(d) or not os.path.exists(os.path.join(d, "rc")):
            return None
        lg = mk_leg(lab, sorted(glob.glob(os.path.join(d, "*.env.gpu"))))
        try:
            last = open(os.path.join(d, "leg.log"), encoding="utf-8", errors="replace").read().strip().splitlines()[-1]
        except (OSError, IndexError):
            last = ""
        mm = B152_RX.search(last)
        lg["vals"] = {"read_ms": float(mm.group(2)), "task": float(mm.group(8))} if mm else None
        return lg

    def msl(lab):
        m = os.path.join(out, "ms")
        if skipped(os.path.join(m, lab + ".d")) or not os.path.exists(os.path.join(m, lab + ".rc")):
            return None
        lg = mk_leg(lab, [os.path.join(m, lab + ".env.gpu")])
        try:
            lines = [l for l in open(os.path.join(m, lab + ".log"), encoding="utf-8", errors="replace").read().splitlines() if " PASS " in l or " FAIL " in l]
        except OSError:
            lines = []
        mm = B152_RXM.search(lines[-1]) if lines else None
        lg["vals"] = {"task": float(mm.group(7))} if mm else None
        return lg
    BS = {}
    for ctx, px, kd in (("8K", "8k", "rpl"), ("N2", "n2", "ms"), ("64K", "64k", "rpl")):
        BS[ctx] = []
        for k in (1, 2):
            i, j = 2 * k - 1, 2 * k
            labs = ("%s-a%d" % (px, i), "%s-b%d" % (px, i), "%s-b%d" % (px, j), "%s-a%d" % (px, j))
            L = {lab: (rpl(lab) if kd == "rpl" else msl(lab)) for lab in labs}
            if not any(L.values()):
                continue   # block() is None when no leg of the block ran (b152 :519)
            BS[ctx].append(blk("%s block %d %s" % (ctx, k, " ".join(labs)), L, labs, ctx != "64K"))
    xnd = None
    if os.path.exists(os.path.join(out, "fans-not-max.txt")):
        xnd = "fans not at max (%s; the job rule)" % open(os.path.join(out, "fans-not-max.txt"), errors="replace").read().strip()

    def val(x, fr, eq, met, ctx):
        v = x["vals"]
        if not eq:
            return v[met]
        rd = v["read_ms"] * rfit(fr) / rfit(x["f"])
        gw = (lfit(fr) / lfit(x["f"])) if ctx == "8K" else ((1.0 - SM64) + SM64 * (x["f"] / fr))
        return {"task": rd + (v["task"] - v["read_ms"]) * gw, "read_ms": rd}[met]

    def kb(bs, fr, met, ctx):
        k_read = rfit(fr) / rfit(F0)
        if ctx == "N2" or met == "read_ms":
            return k_read
        k_write = (lfit(fr) / lfit(F0)) if ctx == "8K" else ((1.0 - SM64) + SM64 * F0 / fr)
        b = bs[0]["legs"]; ard = (b["A1"]["vals"]["read_ms"] + b["A2"]["vals"]["read_ms"]) / 2.0
        awr = (b["A1"]["vals"]["task"] + b["A2"]["vals"]["task"]) / 2.0 - ard
        return (ard + awr) / (ard / k_read + awr / k_write)

    def ksb(bs, fr, met, ctx):
        if ctx == "N2":
            return 1.0
        if met == "read_ms":
            return sh(1.0, 0.0, F0, ctx) / sh(1.0, 0.0, fr, ctx)
        b = bs[0]["legs"]; ard = (b["A1"]["vals"]["read_ms"] + b["A2"]["vals"]["read_ms"]) / 2.0
        ars = (b["A1"]["vals"]["task"] + b["A2"]["vals"]["task"]) / 2.0 - ard
        ard0 = ard * rfit(F0) / rfit(fr)
        ars0 = ars * ((lfit(F0) / lfit(fr)) if ctx == "8K" else ((1.0 - SM64) + SM64 * (fr / F0)))
        return sh(ard0, ars0, F0, ctx) / sh(ard, ars, fr, ctx)
    parts = []
    for ctx, met, row in (("8K", "task", "NOLOSS8K"), ("8K", "read_ms", "NOLOSS8K"), ("N2", "task", "NOLOSSN2"), ("64K", "task", "GAIN64")):
        parts.append(dict(name="%s %s" % (ctx, met), row=row, blocks=BS[ctx], raw_only=(ctx == "N2"), val=(lambda x, f, eq, met=met, ctx=ctx: val(x, f, eq, met, ctx)),
                          d=pct_time, dsame=pct_time, bar0=((lambda n: BN2) if ctx == "N2" else (lambda n: N1 / math.sqrt(n))),
                          k=(lambda bs, f, met=met, ctx=ctx: kb(bs, f, met, ctx)), k_sm=(lambda bs, f, met=met, ctx=ctx: ksb(bs, f, met, ctx)),
                          sm_side_only=sm_only, extra_nd=xnd, logrx=r"^ROW %s %s: " % (ctx, met), lognum="EQ"))
    return dict(family="b152", parts=parts, short_default=True, consts=dict(F0=F0, LA=LA, LB=LB, RA=RA, RB=RB, SM64=SM64, NOISE1=N1, BAR_N2=BN2), src=src,
                fans="not max" if xnd else "on (no fans-not-max.txt)",
                model="EQ: read %.1f + %.1f x F0/f; 8K write %.3f + %.3f x F0/f; 64K share %.4f; N2 RAW only (%s, %s)" % (RA, RB, LA, LB, SM64, src["RD"], src["LEG"]),
                checks_files=["checks.txt", "score.txt", "verdict.txt"])


def adapter_b130(out, script):
    src = {}
    g, src["CONST"] = grab(script, r"^LEG_A, LEG_B, F0, SM64, NOISE1, N2BAR = ([\d.]+), ([\d.]+), ([\d.]+), ([\d.]+), ([\d.]+), ([\d.]+)", "constants")
    LA, LB, F0, SM64, N1, N2BAR = map(float, g)
    g, src["RD"] = grab(script, r"^VAL_RD_A=([\d.]+)", "VAL_RD_A"); RA = float(g[0])
    g, src["RDB"] = grab(script, r"^VAL_RD_B=([\d.]+)", "VAL_RD_B"); RB = float(g[0])
    g, src["SMONLY"] = grab(script, r"^VAL_K_SM_ONLY=(\d)", "VAL_K_SM_ONLY"); sm_only = int(g[0])
    _g, src["NOISE"] = grab(script, r"^def noise\(n\): return \{2: 2\.24, 4: 1\.585\}\.get\(n, NOISE1 / math\.sqrt\(n\)\)", "the bar form")
    noise = lambda n: {2: 2.24, 4: 1.585}.get(n, N1 / math.sqrt(n))
    MS = os.path.join(out, "ms")
    W8 = move(LA, LB, F0); W64 = lambda f_from, f_to: (1.0 - SM64) + SM64 * (f_from / f_to)
    s_fit = share(LA, LB, F0); s64 = lambda f: (SM64 * F0 / f) / ((1.0 - SM64) + SM64 * F0 / f)
    k_w8 = kfit(LA, LB, F0); k_w64 = lambda f: (1.0 - SM64) + SM64 * F0 / f; k_read = kfit(RA, RB, F0)

    def rpl(lab):
        d = os.path.join(out, lab)
        if not os.path.isdir(d) or os.path.exists(os.path.join(d, "skip")):
            return None
        lg = leg8(out, lab, ("ms_per_token",))
        try:   # rec(): the last record must be ok (b130 :405-413)
            rows = [json.loads(l) for l in open(os.path.join(d, "ink-replay.jsonl"), encoding="utf-8") if l.strip()]
            if not (rows and rows[-1].get("ok")):
                lg["vals"] = None
        except (OSError, ValueError):
            lg["vals"] = None
        return lg

    def msl(lab):
        if not os.path.exists(os.path.join(MS, lab + ".log")) or os.path.exists(os.path.join(MS, lab + ".skip")):
            return None
        lg = mk_leg(lab, [os.path.join(MS, lab + ".env.gpu")])
        try:
            lines = [l for l in open(os.path.join(MS, lab + ".log"), encoding="utf-8", errors="replace").read().splitlines() if " PASS " in l or " FAIL " in l]
        except OSError:
            lines = []
        mm = B152_RXM.search(lines[-1]) if lines else None
        lg["vals"] = {"task_ms": 1000.0 * float(mm.group(7))} if (mm and mm.group(1) == "PASS") else None
        return lg

    def mkb(name, lst, fn, short):
        out_ = []
        for i, labs in enumerate(lst):
            L = {lab: fn(lab) for lab in labs}
            out_.append(blk("%s block %d %s" % (name, i + 1, " ".join(labs)), L, labs, short))
        return out_
    try:
        FANS = open(os.path.join(out, "fans.txt")).read().strip()
    except OSError:
        FANS = "cooler_boost: no fans.txt"
    xnd = None if FANS == "cooler_boost: on" else "fans not at max (%s; the job rule)" % FANS
    parts = []
    for arm in ("lkp", "lkpf"):
        lst = [("a1-off", "a1-" + arm, "a2-" + arm, "a2-off")] + ([("b1-off", "b1-" + arm, "b2-" + arm, "b2-off")] if os.path.isdir(os.path.join(out, "b1-off")) else [])
        parts.append(dict(name="8K %s" % arm, row="8K %s" % arm, blocks=mkb("8K %s" % arm, lst, rpl, True), d=pct_time, dsame=pct_time,
                          val=lambda x, f, eq: x["vals"]["ms_per_token"] * (W8(x["f"], f) if eq else 1.0), bar0=noise,
                          k=lambda bs, f: k_w8(f), k_sm=lambda bs, f: s_fit(F0) / s_fit(f), sm_side_only=sm_only, extra_nd=xnd,
                          logrx=r"^VERDICT 8K %s: " % arm, lognum="EQ"))
    n2 = [("n2-off1", "n2-lkpf1", "n2-lkpf2", "n2-off2")] + ([("n2-off3", "n2-lkpf3", "n2-lkpf4", "n2-off4")] if os.path.exists(os.path.join(MS, "n2-off3.log")) else [])
    parts.append(dict(name="N2 lkpf", row="N2 lkpf", blocks=mkb("N2 lkpf", n2, msl, True), raw_only=True, d=pct_time, dsame=pct_time,
                      val=lambda x, f, eq: x["vals"]["task_ms"], bar0=lambda n: N2BAR, k=lambda bs, f: k_read(f), k_sm=lambda bs, f: 1.0,
                      sm_side_only=sm_only, extra_nd=xnd, logrx=r"^VERDICT N2 lkpf: ", lognum="EQ"))
    if os.path.isdir(os.path.join(out, "c64-off")):
        for arm, lst in (("lkp", [("c64-off", "c64-lkp", "c64-lkp2", "c64-off2")]),
                         ("lkpf", [("c64-off", "c64-lkpf", "c64-lkpf2", "c64-off2"), ("c64-off3", "c64-lkpf3", "c64-lkpf4", "c64-off4")])):
            lst = [x for x in lst if os.path.isdir(os.path.join(out, x[0]))]
            parts.append(dict(name="64K %s" % arm, row="64K %s" % arm, blocks=mkb("64K %s" % arm, lst, rpl, False), d=pct_time, dsame=pct_time,
                              val=lambda x, f, eq: x["vals"]["ms_per_token"] * (W64(x["f"], f) if eq else 1.0), bar0=noise,
                              k=lambda bs, f: k_w64(f), k_sm=lambda bs, f: s64(F0) / s64(f), sm_side_only=sm_only, extra_nd=xnd,
                              logrx=r"^VERDICT 64K %s: " % arm, lognum="EQ"))
    return dict(family="b130", parts=parts, short_default=True, consts=dict(F0=F0, LA=LA, LB=LB, SM64=SM64, NOISE1=N1, N2BAR=N2BAR, RA=RA, RB=RB), src=src, fans=FANS,
                model="EQ: 8K write %.3f + %.3f x F0/f; 64K write share %.4f; N2 RAW only (%s)" % (LA, LB, SM64, src["CONST"]),
                checks_files=["verdict.txt", "checks.txt"])


def rpl_leg(out, lab):   # an ink_replay leg OUT/LAB with a leg.log summary line (b152 :460-475, b137 :397-411)
    d = os.path.join(out, lab)
    if not os.path.isdir(d) or os.path.exists(os.path.join(d, "skipped")):
        return None
    lg = mk_leg(lab, sorted(glob.glob(os.path.join(d, "*.env.gpu"))))
    try:
        last = open(os.path.join(d, "leg.log"), encoding="utf-8", errors="replace").read().strip().splitlines()[-1]
    except (OSError, IndexError):
        last = ""
    mm = B152_RX.search(last)
    lg["vals"] = {"read_ms": float(mm.group(2)), "ms_tok": float(mm.group(5)), "task": float(mm.group(8))} if mm else None
    return lg


def msl_leg(out, lab):   # an ink_ms leg OUT/ms/LAB.* (b152 :478-506, b137 :413-430)
    m = os.path.join(out, "ms")
    if os.path.exists(os.path.join(m, lab + ".d", "skipped")) or not os.path.exists(os.path.join(m, lab + ".log")):
        return None
    lg = mk_leg(lab, [os.path.join(m, lab + ".env.gpu")])
    try:
        lines = [l for l in open(os.path.join(m, lab + ".log"), encoding="utf-8", errors="replace").read().splitlines() if " PASS " in l or " FAIL " in l]
    except OSError:
        lines = []
    mm = B152_RXM.search(lines[-1]) if lines else None
    lg["vals"] = {"task": float(mm.group(7))} if mm else None
    return lg


def adapter_b137(out, script):
    src = {}
    g, src["NOISE1"] = grab(script, r"^NOISE1=([\d.]+)", "NOISE1"); N1 = float(g[0])
    g, src["LEG"] = grab(script, r"^LEG_A=([\d.]+); LEG_B=([\d.]+); LEG_F0=([\d.]+)", "LEG"); LA, LB, F0 = map(float, g)
    g, src["SM64"] = grab(script, r"^SM64=([\d.]+)", "SM64"); SM64 = float(g[0])
    g, src["RD"] = grab(script, r"^RD_A=([\d.]+); RD_B=([\d.]+)", "RD"); RA, RB = map(float, g)
    g, src["SMONLY"] = grab(script, r"^SM_SIDE_ONLY=(\d)", "SM_SIDE_ONLY"); sm_only = int(g[0])
    _g, src["ROWS"] = grab(script, r'"R64": \{"blocks": \("64K1", "64K2"\), "get": lambda r: r\["read_ms"\].*"bar": lambda n: 100\.0 \* \(1\.0 / 0\.95 - 1\.0\)', "the R64 row")
    _g, src["T64BAR"] = grab(script, r'"T64": \{"blocks": \("64K1", "64K2"\), "get": lambda r: r\["task"\],', "the T64 row")
    mw8 = lambda f: LA + LB * F0 / f
    mrd = lambda f: RA + RB * F0 / f
    w64 = lambda f: (1.0 - SM64) + SM64 * F0 / f
    s_w8 = lambda f: (LB * F0 / f) / mw8(f)
    s_rd = lambda f: (RB * F0 / f) / mrd(f)
    s_w64 = lambda f: (SM64 * F0 / f) / w64(f)
    k_w8 = lambda f: mw8(f) / mw8(F0); k_rd = lambda f: mrd(f) / mrd(F0)
    BL = {"8K": ("a1-off", "a1-skva", "a2-skva", "a2-off"), "64K1": ("c64-off1", "c64-skva1", "c64-skva2", "c64-off2"),
          "64K2": ("c64-off3", "c64-skva3", "c64-skva4", "c64-off4"), "N2": ("n2-off1", "n2-skva1", "n2-skva2", "n2-off2")}
    BB = {}
    for k, labs in BL.items():
        fn = msl_leg if k == "N2" else rpl_leg
        BB[k] = blk("%s %s" % (k, " ".join(labs)), {lab: fn(out, lab) for lab in labs}, labs, k in ("8K", "N2"))
    try:
        FANS = open(os.path.join(out, "fans.txt")).read().split(":", 1)[1].split()[0]   # b137 :489
    except (OSError, IndexError):
        FANS = "unread"
    xnd = None if FANS == "on" else "fans not at max (cooler_boost %s; the job rule)" % FANS

    def amr(bs, key):
        b = bs[0]["legs"]
        return (b["A1"]["vals"][key] + b["A2"]["vals"][key]) / 2.0

    def k_task(bs, f):
        t, rd = amr(bs, "task"), amr(bs, "read_ms")
        return t / (rd / k_rd(f) + (t - rd) / w64(f))

    def ksm_task(bs, f):
        t, rd = amr(bs, "task"), amr(bs, "read_ms"); wr = t - rd
        s_f = (rd * s_rd(f) + wr * s_w64(f)) / t
        rd0, wr0 = rd * mrd(F0) / mrd(f), wr * w64(F0) / w64(f)
        return ((rd0 * s_rd(F0) + wr0 * s_w64(F0)) / (rd0 + wr0)) / s_f
    R = [("W8", ("8K",), lambda x, fr: x["vals"]["ms_tok"] * mw8(fr) / mw8(x["f"]), "ms_tok", lambda n: N1 / math.sqrt(n), lambda bs, f: k_w8(f), lambda bs, f: s_w8(F0) / s_w8(f)),
         ("W64", ("64K1", "64K2"), lambda x, fr: x["vals"]["ms_tok"] * w64(fr) / w64(x["f"]), "ms_tok", lambda n: N1 / math.sqrt(n), lambda bs, f: w64(f), lambda bs, f: s_w64(F0) / s_w64(f)),
         ("T64", ("64K1", "64K2"), lambda x, fr: x["vals"]["read_ms"] * mrd(fr) / mrd(x["f"]) + (x["vals"]["task"] - x["vals"]["read_ms"]) * w64(fr) / w64(x["f"]), "task",
          lambda n: 2.0, k_task, ksm_task),
         ("R64", ("64K1", "64K2"), lambda x, fr: x["vals"]["read_ms"] * mrd(fr) / mrd(x["f"]), "read_ms", lambda n: 100.0 * (1.0 / 0.95 - 1.0), lambda bs, f: k_rd(f), lambda bs, f: s_rd(F0) / s_rd(f)),
         ("N2T", ("N2",), None, "task", lambda n: 3.0, lambda bs, f: k_rd(f), lambda bs, f: 1.0)]
    parts = []
    for name, bls, mv, key, bar, kf, ksf in R:
        parts.append(dict(name=name, row=name, blocks=[BB[b] for b in bls], raw_only=(mv is None),
                          val=(lambda x, f, eq, mv=mv, key=key: mv(x, f) if (eq and mv) else x["vals"][key]), d=pct_time, dsame=pct_time,
                          bar0=bar, k=kf, k_sm=ksf, sm_side_only=sm_only, extra_nd=xnd, logrx=r"^ROW %s " % name, lognum="EQ"))
    return dict(family="b137", parts=parts, short_default=True, consts=dict(F0=F0, LA=LA, LB=LB, SM64=SM64, RA=RA, RB=RB, NOISE1=N1), src=src, fans=FANS,
                model="EQ: 8K write %.3f + %.3f x F0/f; 64K write w64 = %.4f + %.4f x F0/f; read %.1f + %.1f x F0/f; N2 RAW only (%s)" % (LA, LB, 1 - SM64, SM64, RA, RB, src["LEG"]),
                checks_files=["verdict.txt", "checks.txt"])


# ---------------------------------------------------------------- window-job adapters (plan A2; 29 Nov 13:1x): b145 r2, b133 r3, the confirm job
def _task_kfuns(kr, kw, s_read, s_w):
    """the task row k and k_SM of the b126 form (ink_b126_t1r1_r2.sh; the same read fit + 64K write share as b145 r2 :409-470 and
    b133 r3 :251-290): k = task / (read / k_read + write / k_write) from the A-leg means; k_SM = s(F0) / s(f) of the read / write mix"""
    def kb(bs, f):
        ta, ra = amean(bs, "task_ms"), amean(bs, "read_ms")
        return ta / (ra / kr(f) + (ta - ra) / kw(f))

    def ksb(bs, f, F0):
        ta, ra = amean(bs, "task_ms"), amean(bs, "read_ms")
        da = ta - ra; r0, d0 = ra / kr(f), da / kw(f)
        return ((r0 * s_read(F0) + d0 * s_w(F0)) / (r0 + d0)) / ((ra * s_read(f) + da * s_w(f)) / ta)
    return kb, ksb


def ms_root_leg(out, lab):
    """an ink_ms leg at OUT/LAB.log (+ OUT/LAB.env.gpu or OUT/LAB/*.env.gpu): the last 'task X s' of the log (ink_b145_kvoc2_r2.sh:617-630)"""
    p = os.path.join(out, lab + ".log")
    if not os.path.exists(p):
        return None
    fs = [f for f in [os.path.join(out, lab + ".env.gpu")] if os.path.exists(f)] + sorted(glob.glob(os.path.join(out, lab, "*.env.gpu")))
    lg = mk_leg(lab, fs)
    mm = re.findall(r"task ([\d.]+) s", open(p, encoding="utf-8", errors="replace").read())
    lg["vals"] = {"task_ms": 1000.0 * float(mm[-1])} if mm else None
    return lg


def adapter_b145(out, script):
    src = {}
    g, src["LEG"] = grab(script, r"^LEG_A, LEG_B, LEG_F0 = ([\d.]+), ([\d.]+), ([\d.]+)", "LEG_A, LEG_B, LEG_F0"); LA, LB, F0 = map(float, g)
    g, src["NOISE"] = grab(script, r"^NOISE1, NOISE2 = ([\d.]+), ([\d.]+)", "NOISE1, NOISE2"); N1, N2 = map(float, g)
    g, src["BARS"] = grab(script, r"^BAR8, BAR64, BARN2 = NOISE2, ([\d.]+), ([\d.]+)", "BAR8, BAR64, BARN2"); B64, BN2 = map(float, g)
    g, src["READ"] = grab(script, r"^READ_MOVE = fit_move\(([\d.]+), ([\d.]+)\)", "READ_MOVE"); RA, RB = map(float, g)
    g, src["W64"] = grab(script, r"^W64_MOVE = share_move\(([\d.]+)\)", "W64_MOVE"); SW = float(g[0])
    _g, src["ROWS"] = grab(script, r'\("noloss8k", "ms_per_token", BAR8, False, None, "w8"\)', "the 8K row (smonly False: KVOC2 names a host-side part, header :17)")
    mv_r, mv_w8 = move(RA, RB, F0), move(LA, LB, F0)
    mv_w64 = lambda f_from, f_to: (1.0 - SW) + SW * (f_from / f_to)
    s_read, s_w8 = share(RA, RB, F0), share(LA, LB, F0)
    s_w64 = lambda f: (SW * F0 / f) / ((1.0 - SW) + SW * F0 / f)
    kr, kw8, kw64 = kfit(RA, RB, F0), kfit(LA, LB, F0), (lambda f: (1.0 - SW) + SW * F0 / f)
    kt, kst = _task_kfuns(kr, kw64, s_read, s_w64)
    L8 = {lab: leg8(out, lab, ("ms_per_token", "task_ms", "read_ms")) for lab in ("a1-8k-off", "b1-8k-on", "b2-8k-on", "a2-8k-off")}
    L64 = {lab: leg8(out, lab, ("ms_per_token", "task_ms", "read_ms")) for lab in ("c64-a1", "c64-b1", "c64-b2", "c64-a2")}
    LN2 = {lab: ms_root_leg(out, lab) for lab in ("n2-a1", "n2-b1", "n2-b2", "n2-a2")}
    fok, fv = fans_rx(os.path.join(out, "fans.txt"), r"cooler_boost=(\S+)")
    xnd = None if fok else "fans not at max (cooler_boost=%s; the job rule, checklist item 17)" % fv
    com = dict(d=pct_time, dsame=pct_time, sm_side_only=False, extra_nd=xnd)
    parts = [
        dict(com, name="noloss8k", row="noloss8k", blocks=[blk("8K a1 b1 b2 a2", L8, ("a1-8k-off", "b1-8k-on", "b2-8k-on", "a2-8k-off"), True)],
             val=lambda x, f, eq: x["vals"]["ms_per_token"] * (mv_w8(x["f"], f) if eq else 1.0), bar0=lambda n: N2,
             k=lambda bs, f: kw8(f), k_sm=lambda bs, f: s_w8(F0) / s_w8(f), logrx=r"^SPEED .*\bnoloss8k: ", lognum="EQ"),
        dict(com, name="cost64k", row="cost64k", blocks=[blk("64K c64 a1 b1 b2 a2", L64, ("c64-a1", "c64-b1", "c64-b2", "c64-a2"), False)],
             val=lambda x, f, eq: (x["vals"]["read_ms"] * mv_r(x["f"], f) + (x["vals"]["task_ms"] - x["vals"]["read_ms"]) * mv_w64(x["f"], f)) if eq else x["vals"]["task_ms"],
             bar0=lambda n: B64, k=kt, k_sm=lambda bs, f: kst(bs, f, F0), logrx=r"^SPEED .*\bcost64k: ", lognum="EQ"),
        dict(com, name="nolossn2", row="nolossn2", blocks=[blk("N2 a1 b1 b2 a2", LN2, ("n2-a1", "n2-b1", "n2-b2", "n2-a2"), True)], raw_only=True,
             val=lambda x, f, eq: x["vals"]["task_ms"], bar0=lambda n: BN2, k=lambda bs, f: kr(f), k_sm=lambda bs, f: 1.0, logrx=r"^SPEED .*\bnolossn2: ", lognum="RAW"),
    ]
    return dict(family="b145", parts=parts, short_default=True, consts=dict(F0=F0, LA=LA, LB=LB, RA=RA, RB=RB, SW=SW, NOISE2=N2, BAR64=B64, BARN2=BN2), src=src, fans=fv,
                model="EQ: 8K write %.3f + %.3f x F0/f; 64K task = read %.1f + %.1f x F0/f + write share %.4f; N2 RAW only (%s, %s, %s)" % (LA, LB, RA, RB, SW, src["LEG"], src["READ"], src["W64"]),
                checks_files=["verdict.txt", "summary.log"])


def adapter_b133(out, script):
    src = {}
    g, src["NOISE1"] = grab(script, r"^NOISE1=([\d.]+)", "NOISE1"); N1 = float(g[0])
    g, src["READ"] = grab(script, r"^READ_MOVE = fit_move\(([\d.]+), ([\d.]+)\)", "READ_MOVE"); RA, RB = map(float, g)
    g, src["W64"] = grab(script, r"^W64_MOVE = share_move\(([\d.]+)\)", "W64_MOVE"); SW = float(g[0])
    g, src["F0"] = grab(script, r"^F0 = ([\d.]+)", "F0"); F0 = float(g[0])
    g, src["ROWS"] = grab(script, r'\("noloss64", "ms_per_token", lambda n: NOISE1 / math\.sqrt\(n\), False\), \("task64", "task_ms", ([\d.]+), False\)', "the rows"); BT = float(g[0])
    mv_r = move(RA, RB, F0)
    mv_w64 = lambda f_from, f_to: (1.0 - SW) + SW * (f_from / f_to)
    s_read = share(RA, RB, F0)
    s_w64 = lambda f: (SW * F0 / f) / ((1.0 - SW) + SW * F0 / f)
    kr, kw64 = kfit(RA, RB, F0), (lambda f: (1.0 - SW) + SW * F0 / f)
    kt, kst = _task_kfuns(kr, kw64, s_read, s_w64)
    BL = [("c64-a1", "t64-b1", "t64-b2", "c64-a2"), ("c64-a3", "t64-b3", "t64-b4", "c64-a4")]
    B = []
    for i, labs in enumerate(BL):
        L = {lab: leg8(out, lab, ("ms_per_token", "task_ms", "read_ms")) for lab in labs}
        if not any(L.values()):
            continue
        B.append(blk("64K block %d %s" % (i + 1, " ".join(labs)), L, labs, False))
    fok, fv = fans_rx(os.path.join(out, "fans.txt"), r"cooler_boost=(\S+)")
    xnd = None if fok else "fans not at max (cooler_boost=%s; the job rule, checklist item 17)" % fv
    short = None
    for p in LOGS:   # the job rule (r3 :424-425): a control leg with a real 2 MB shortage -> noloss64 NO DATA
        try:
            if re.search(r"^NO DATA noloss64: a control leg shows a real 2 MB shortage", open(p, errors="replace").read(), re.M):
                short = "a control leg shows a real 2 MB shortage (the job rule, ink_b133_e2arena2_r3.sh:424-425, from the job log)"
        except OSError:
            pass
    com = dict(blocks=B, d=pct_time, dsame=pct_time, sm_side_only=False)
    parts = [
        dict(com, name="noloss64", row="noloss64", extra_nd=xnd or short, val=lambda x, f, eq: x["vals"]["ms_per_token"] * (mv_w64(x["f"], f) if eq else 1.0),
             bar0=lambda n: N1 / math.sqrt(n), k=lambda bs, f: kw64(f), k_sm=lambda bs, f: s_w64(F0) / s_w64(f), logrx=r"\bnoloss64: ", lognum="EQ"),
        dict(com, name="task64", row="task64", extra_nd=xnd,
             val=lambda x, f, eq: (x["vals"]["read_ms"] * mv_r(x["f"], f) + (x["vals"]["task_ms"] - x["vals"]["read_ms"]) * mv_w64(x["f"], f)) if eq else x["vals"]["task_ms"],
             bar0=lambda n: BT, k=kt, k_sm=lambda bs, f: kst(bs, f, F0), logrx=r"\btask64: ", lognum="EQ"),
    ]
    return dict(family="b133", parts=parts, short_default=False, consts=dict(F0=F0, RA=RA, RB=RB, SW=SW, NOISE1=N1, BAR_TASK=BT), src=src, fans=fv,
                model="EQ: 64K write share %.4f; 64K task = read %.1f + %.1f x F0/f + write share (%s, %s)" % (SW, RA, RB, src["READ"], src["W64"]),
                checks_files=["verdict.txt", "gates.txt"])


CONFIRM_AXES = (("8K L3", "rp", ("8k-r1", "8k-r2", "8k-r3"), "ms_per_token"), ("cap L3", "rp", ("cap-r1", "cap-r2"), "ms_per_token"),
                ("32K L3", "rp", ("32k-r1", "32k-r2"), "ms_per_token"), ("32K L2", "rp", ("32k-l2-r1", "32k-l2-r2"), "ms_per_token"),
                ("32K L1", "rp", ("32k-l1-r1", "32k-l1-r2"), "ms_per_token"), ("64K L3", "rp", ("64k-r1", "64k-r2"), "ms_per_token"),
                ("MS N1", "ms", ("ms-n1-r1", "ms-n1-r2"), "task_ms"), ("MS N2", "ms", ("ms-n2-r1", "ms-n2-r2"), "task_ms"), ("MS N4", "ms", ("ms-n4-r1", "ms-n4-r2"), "task_ms"))


def confirm16_rows(out, logs):
    """ink-confirm-set16-2 (wf29-confirm/ink_confirm_set16.sh rev b1, sha16 3ed2d5e4c7924a3d): the speed axes are REPORT only (:40, :50-52);
    one speed row decides: tokstep8k_v16 (:881-892, :1079-1081; decides only when 8k-r1..3 are class N, :60-61); a counted leg with no
    busy clock = a fault (:41-43). The other rows (trace, coverage, repeat) are the job's own: the JOB VERDICT line of its log is carried."""
    rows = []
    try:
        fv = re.search(r"cooler_boost: (\S+)", open(os.path.join(out, "fans.txt"), errors="replace").read()).group(1)
    except (OSError, AttributeError):
        fv = "unread"
    fans_ok = fv == "on"
    T = rv("bars", "confirm16", "tokstep8k", default={}) or {}
    base, fm_, fl_ = float(T.get("base", 5.450)), float(T.get("mean_min", 0.98)), float(T.get("leg_min", 0.96))
    legs = {}
    for name, sub, labs, fld in CONFIRM_AXES:
        for lab in labs:
            if sub == "rp":
                lg = leg8(os.path.join(out, "rp"), lab, ("ms_per_token", "task_ms", "tokens_per_step"))
            else:
                lg = ms_root_leg(os.path.join(out, "ms"), lab)
                if lg is not None and lg.get("vals"):
                    lg["vals"]["ms_per_token"] = None
            legs[lab] = lg
    nogpu = [k for k, v in legs.items() if v is not None and v.get("f") is None]
    if nogpu:
        rows.append(dict(row="clock_legs", exit=5, verdict="NO VERDICT (counted legs with no busy env.gpu row: %s; a fault, rule 18; :41-43)" % ", ".join(nogpu)))
    t8 = [legs[k] for k in ("8k-r1", "8k-r2", "8k-r3")]
    if any(x is None or x.get("vals") is None for x in t8):
        rows.append(dict(row="tokstep8k_v16", exit=5, verdict="NO VERDICT (an 8K leg has no record; a fault)"))
    elif not fans_ok:
        rows.append(dict(row="tokstep8k_v16", exit=4, verdict="NO DATA (fans not at max: cooler_boost %s; not a loss)" % fv))
    elif any(x["cls"] != "N" for x in t8):
        rows.append(dict(row="tokstep8k_v16", exit=4, verdict="NO DATA (the 8K legs are class %s: the absolute bar holds in class N only, spec item 8; :60-61)" % " ".join(str(x["cls"]) for x in t8)))
    else:
        v = [x["vals"]["tokens_per_step"] for x in t8]
        okk = sum(v) / 3.0 >= fm_ * base and min(v) >= fl_ * base
        rows.append(dict(row="tokstep8k_v16", exit=0 if okk else 1, verdict="%s: 8k-r1..3 tokens a step %s: mean %.3f (min %.3f x %.3f = %.3f), min %.3f (min %.3f x %.3f = %.3f); class N at %.0f MHz" % (
            "PASS" if okk else "FAIL", v, sum(v) / 3.0, fm_, base, fm_ * base, min(v), fl_, base, fl_ * base, mean([x["f"] for x in t8]))))
    for name, sub, labs, fld in CONFIRM_AXES:
        L = [legs[k] for k in labs]
        if any(x is None or x.get("vals") is None or x.get("f") is None for x in L):
            rows.append(dict(row="REPORT " + name, exit=0, verdict="REPORT: a leg has no record or no clock (%s); no number of record (the job rule: REPORT only)" % ", ".join(k for k, x in zip(labs, L) if x is None or x.get("vals") is None)))
            continue
        vals = [x["vals"][fld] for x in L]
        cl = sorted(set(x["cls"] for x in L))
        tag = ("class N" if cl == ["N"] else ("class T: a sign only, not a number of record" if cl == ["T"] else "class %s: not a number of record" % "+".join(map(str, cl))))
        if not fans_ok:
            tag = "fans not at max: not a number of record"
        sp = 100.0 * (max(vals) - min(vals)) / mean(vals)
        rows.append(dict(row="REPORT " + name, exit=0, verdict="REPORT (no decision; the job rule :40): %s mean %.3f (%s), same-side spread %.2f %%, %d legs at %.0f MHz; %s" % (
            fld, mean(vals), " ".join("%.3f" % x for x in vals), sp, len(L), mean([x["f"] for x in L]), tag)))
    jv = None
    for p in logs:
        try:
            for l in open(p, encoding="utf-8", errors="replace"):
                mm = re.match(r"^JOB VERDICT: (.*) exit (\d)\s*$", l.strip())
                if mm:
                    jv = (mm.group(1), int(mm.group(2)))
        except OSError:
            pass
    if jv:
        rows.append(dict(row="job rows (trace, coverage, repeat, tokstep8k; the job of record)", exit=jv[1], verdict="%s (the JOB VERDICT line of the job log; carried, not judged here)" % jv[0]))
    else:
        rows.append(dict(row="job rows (trace, coverage, repeat; the job of record)", exit=5, verdict="NO VERDICT (no JOB VERDICT line in %s; give --log)" % list(logs)))
    return rows


# ---------------------------------------------------------------- family p1probe (step P1 of FABLE-ARCH-EXPERT-PLACEMENT.md section 5)
# 29 Nov 2026. ASD-STE100. This block is an adapter of this scorer: it holds no copy of the rule. It calls leg_vals, leg_gate, e2_state,
# crash_row, score_part (addendum 4), row_combine, verdict_lines, rv, fans_on, read_tsv, read_legs_tsv and taint_read of this file.
# It is inserted by desk\inkling2\EXIT\p1probe\mk_score_p1.py (source: p1_adapter.part.py). A probe has no lever verdict (rule 18).
import shutil, tempfile
P1_DATA = {
    "F0": 1728.7,          # ink_b133_e2arena2_r3.sh:232 (sha16 665ccb0bc0c8840d)
    "RA": 206.9, "RB": 3808.5,   # READ_MOVE = fit_move(206.9, 3808.5), b133 r3 :252 (b149 :260)
    "SW": 0.2415,          # W64_MOVE = share_move(0.2415), b133 r3 :254 (64K SM share; b149 :261)
    "noise1": 3.17,        # NOISE1, b133 r3 :193 (fold28 noise unit of 1 leg; the write bar = NOISE1 / sqrt(n valid B legs))
    "bar_read": 2.2,       # the 64K read ABBA noise (FABLE-ARCH-EXPERT-PLACEMENT.md section 6 read item 3: LRV16 section 3.3) [R]
    "t1_ms_a_pick": 0.17,  # the tier-1 cost a pick on v16 (Fable section 6 write item 6; section 2.4 table) [E]
    "write_m_max": 16,     # a step of 16 rows or less is a write step (REUSE-MAP.md section 3 note; v16 cuda/ink_e2_plan.hpp:44)
    "slab_max": 80,        # the largest slab (48 to 80 experts, "[ink-e2] active:" record)
}
P1_E2_ACT = re.compile(r"^\[ink-e2\] active: (.*)$", re.M)
P1_OFF_RX = re.compile(r"^\[ink-e2\] .*off the card (\d+)", re.M)


def p1_cfg(S, k):
    return S.rv("p1probe", k, default=P1_DATA[k])


# ---------------------------------------------------------------- one leg: records and the trace split
def p1_trace(errs, m_max=16):
    """the records of one leg from its .err files -> dict (no record = None values)"""
    z = lambda: dict(n=0, t1=0, t2=0, t2_host=0, t2_stream=0, t2_uniq=0, cpu_ms=0.0, rings=0, groups=0)
    o = dict(w=z(), r=z(), off_max=0, kv_used_max=None, kv_dev=set(), t1_kv_host=None, cpuk=[], t1stage=0, e2_active=[], text=False)
    for p in errs:
        try:
            txt = open(p, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        o["text"] = True
        o["e2_active"] += P1_E2_ACT.findall(txt)
        o["off_max"] = max([o["off_max"]] + [int(x) for x in P1_OFF_RX.findall(txt)])
        o["t1stage"] += len(re.findall(r'^\[ink-t1stage\] .*"tp":"RUN"', txt, re.M))
        for l in txt.splitlines():
            if l.startswith("[ink-cpuk] "):
                try:
                    j = json.loads(l[11:])
                    if j.get("tp") == "RUN":
                        o["cpuk"].append(j)
                except ValueError:
                    pass
            if not l.startswith("[ink-trace] "):
                continue
            try:
                j = json.loads(l[12:])
            except ValueError:
                continue
            tp = j.get("tp")
            if tp == "T1":
                o["t1_kv_host"] = j.get("kv_host")
            if tp in ("T3", "T6", "T8") and "kv_dev" in j:
                p0 = j.get("p0", j.get("pos"))
                if isinstance(p0, int):
                    u = max(0, p0 + int(j.get("M") or 1) - int(j["kv_dev"]))
                    o["kv_used_max"] = u if o["kv_used_max"] is None else max(o["kv_used_max"], u)
                o["kv_dev"].add(j["kv_dev"])
            if tp == "T10":
                b = o["w"] if int(j.get("M") or 0) <= m_max else o["r"]
                e, c = j.get("expert_picks") or {}, j.get("cpu") or {}
                b["n"] += 1
                for k in ("t1", "t2", "t2_host", "t2_stream", "t2_uniq"):
                    v = int(e.get(k) or 0)
                    if v < 0:                    # -1 = not counted (the read chunks of b109 have t2_host -1: 277 of 277 records)
                        b["na_" + k] = b.get("na_" + k, 0) + 1
                    b[k] += max(0, v)
                b["cpu_ms"] += float(c.get("ms") or 0.0)
                b["rings"] += int(c.get("rings") or 0)
                b["groups"] += int(c.get("groups") or 0)
                o["off_max"] = max(o["off_max"], int((j.get("placement") or {}).get("exp_host") or 0))
    o["kv_dev"] = sorted(o["kv_dev"])
    return o


def p1_leg(out, lab, S):
    d = os.path.join(out, "legs", lab)
    if not os.path.isdir(d):
        return None
    lg = S.leg_vals(sorted(glob.glob(os.path.join(d, "*.env.gpu"))))
    lg.update(lab=lab, dir=d, errs=sorted(glob.glob(os.path.join(d, "*.err"))), row=None, vals=None)
    try:
        r = json.loads(open(os.path.join(d, "ink-replay.jsonl"), encoding="utf-8").readline())
        lg["row"] = r
        m = r.get("measure") or {}
        lg["vals"] = m if (r.get("ok") and isinstance(m.get("ms_per_token"), (int, float)) and isinstance(m.get("read_ms"), (int, float))) else None
    except (OSError, ValueError):
        pass
    lg["tr"] = p1_trace(lg["errs"], int(p1_cfg(S, "write_m_max")))
    return lg


def p1_who_of(lab):
    """the side of a leg label: 64k-R0-R -> R; *-L -> L; *-C -> C; *-C4 -> C4"""
    for w in ("C4", "R", "L", "C"):
        if lab.endswith("-" + w):
            return w
    return None


def p1_req_ids(lg):
    f = ((lg or {}).get("row") or {}).get("requests_file")
    if not f or not os.path.exists(f):
        fs = glob.glob(os.path.join(lg["dir"], "*.requests.jsonl")) if lg else []
        f = fs[0] if fs else None
    out = {}
    try:
        for l in open(f, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r.get("split") != "learn":
                    out[r.get("file")] = r.get("ids")
    except (OSError, ValueError, TypeError):
        pass
    return out


def p1_ans(lg):
    return ((lg or {}).get("vals") or {}).get("answers_sha16")


# ---------------------------------------------------------------- the rows
def p1_leg_rows(lg, w, S, is64):
    R = []
    lab, r, tr = lg["lab"], lg["row"], lg["tr"]
    if r is None:
        return [dict(row="leg %s" % lab, exit=5, verdict="NO VERDICT (no replay row: the leg did not end; a fault)")]
    cr = S.crash_row(r.get("engine_rc"), w in ("C", "C4"))
    if cr:
        return [dict(row="crash %s" % lab, exit=cr[0], verdict=("FAIL (%s)" if cr[0] == 1 else "NO VERDICT (%s)") % cr[1])]
    ok, text, _m = S.leg_gate(os.path.join(lg["dir"], "ink-replay.jsonl"), lg["errs"][0] if lg["errs"] else "", "B", 3, True, [], ["e2"])
    R.append(dict(row="leg %s" % lab, exit=0 if ok else 5, verdict=("ran: " + text) if ok else "NO VERDICT (the leg gate: %s; coverage, a fault, rule 18)" % text))
    if not tr["text"]:
        R.append(dict(row="records %s" % lab, exit=5, verdict="NO VERDICT (no engine .err record: the E2, tier, plan, KV and pick rows cannot be read; a fault)"))
        return R
    e = S.e2_state(lg["errs"])
    R.append(dict(row="e2 %s" % lab, exit=0 if e["ok"] else 5, verdict=e["why"] + ("" if e["ok"] else ": the leg ran another configuration (a fault, rule 18)")))
    act = tr["e2_active"][0] if tr["e2_active"] else ""
    forced = "INK_E2_TEST" in str(r.get("side") or "") or "INK_E2_TEST" in (r.get("env") or {})
    normal = bool(act) and "test none" in act and not forced
    R.append(dict(row="plan %s" % lab, exit=0 if normal else 5, verdict=("PASS: the normal plan (%s)" % act[-60:]) if normal else
                  "NO VERDICT (not the normal plan: %s; the forced test form returns before the plan, v16 cuda/ink_e2.cuh:839; a fault)" % ((act[-60:] or "no active record") + ("; INK_E2_TEST in the side" if forced else ""))))
    want = "tier 2" if w in ("C", "C4") else "tier 1"
    okt = bool(act) and ("demoted experts are %s" % want) in act
    R.append(dict(row="tier %s" % lab, exit=0 if okt else 5, verdict="%s: side %s needs %s (%s)" % ("PASS" if okt else "NO VERDICT (a fault)", w, want, re.sub(r".*(demoted experts are tier \d).*", r"\1", act) or "no active record")))
    ck = tr["cpuk"]
    if w in ("C", "C4"):
        thr = [c.get("threads") for c in ck]
        okc = all(c.get("fix") == "t2det3" for c in ck) and ((w == "C4") == all(t == 4 for t in thr)) if ck else False
        why = "[ink-cpuk] RUN %d (fix %s, threads %s)" % (len(ck), sorted(set(str(c.get("fix")) for c in ck)), thr)
        if is64:
            okc = okc and tr["w"]["t2_host"] >= 1
            why += "; write-step CPU picks %d" % tr["w"]["t2_host"]
        else:    # 8K, normal plan: the placement holds every expert on the card, so a CPU pick may not happen and no RUN record may print; the leg is the class row only
            okc = all(c.get("fix") == "t2det3" for c in ck) and ((w == "C4") == all(t == 4 for t in thr) if ck else True)
            why += "; 8K normal plan: no RUN record is needed (nothing is off the card)"
        R.append(dict(row="cover %s" % lab, exit=0 if okc else 5, verdict="%s: %s (need the v3 t2det3 RUN, %s threads, CPU picks at 64K)" % ("PASS" if okc else "NO VERDICT (the CPU route did not act as asked; a fault)", why, "4" if w == "C4" else "default")))
    else:
        okc = not ck and (tr["w"]["t2"] + tr["r"]["t2"]) == 0 and (not is64 or (tr["w"]["t1"] + tr["r"]["t1"]) >= 1)
        R.append(dict(row="cover %s" % lab, exit=0 if okc else 5, verdict="%s: [ink-cpuk] RUN %d, tier-2 picks %d, tier-1 picks %d%s" % (
            "PASS" if okc else "NO VERDICT (a fault)", len(ck), tr["w"]["t2"] + tr["r"]["t2"], tr["w"]["t1"] + tr["r"]["t1"], " (need >= 1 at 64K)" if is64 else "")))
    if is64:
        u = tr["kv_used_max"]
        if u is None:
            R.append(dict(row="kvhost %s" % lab, exit=5, verdict="NO VERDICT (no T3 / T6 / T8 record with kv_dev; INK_TRACE=1 missing; a fault)"))
        else:
            R.append(dict(row="kvhost %s" % lab, exit=0 if u == 0 else 4, verdict=("PASS: 0 KV host rows used (card part %s; T1 host part %s)" % (tr["kv_dev"][-3:], tr["t1_kv_host"])) if u == 0 else
                          "NO DATA (%d KV host rows used, card part %s: the KV is not on the card, so the probe cannot separate the lane from the host rows; a FIX item, rule 18, not a loss)" % (u, tr["kv_dev"][-3:])))
    return R


def p1_split_row(lg):
    t = lg["tr"]
    def f(b):
        return "T10 %d, t1 %d, t2 %d (cpu %d, stream %d, uniq %d), cpu.ms %.1f (%s ms a CPU row-pick, %s ms a unique pick), rings %d, groups %d" % (
            b["n"], b["t1"], b["t2"], b["t2_host"], b["t2_stream"], b["t2_uniq"], b["cpu_ms"],
            ("%.4f" % (b["cpu_ms"] / b["t2_host"])) if b["t2_host"] else "-", ("%.4f" % (b["cpu_ms"] / b["t2_uniq"])) if b["t2_uniq"] else "-", b["rings"], b["groups"])
    return dict(row="SPLIT %s" % lg["lab"], exit=0, verdict="REPORT: write steps: %s | read chunks: %s | off the card max %d; T1STAGE RUN %d; [ink-cpuk] RUN %d" % (
        f(t["w"]), f(t["r"]), t["off_max"], t["t1stage"], len(t["cpuk"])))


def p1_speed_rows(L, S, fans_ok):
    F0, RA, RB, SW = p1_cfg(S, "F0"), p1_cfg(S, "RA"), p1_cfg(S, "RB"), p1_cfg(S, "SW")
    mv_r, s_read, kr = S.move(RA, RB, F0), S.share(RA, RB, F0), S.kfit(RA, RB, F0)
    mv_w = lambda f_from, f_to: (1.0 - SW) + SW * (f_from / f_to)
    s_w = lambda f: (SW * F0 / f) / ((1.0 - SW) + SW * F0 / f)
    kw = lambda f: (1.0 - SW) + SW * F0 / f
    labs = ("64k-A1-L", "64k-B1-C", "64k-B2-C", "64k-A2-L")
    B = [S.blk("64K A1 B1 B2 A2", L, labs, False)]
    xnd = None if fans_ok[0] else "fans not at max (cooler_boost %s; checklist item 17)" % fans_ok[1]
    F = dict(family="p1probe", short_default=False)
    n1 = p1_cfg(S, "noise1"); br = p1_cfg(S, "bar_read")
    parts = [dict(name="write64", row="write64", blocks=B, d=S.pct_time, dsame=S.pct_time, sm_side_only=False, extra_nd=xnd,
                  val=lambda x, f, eq: x["vals"]["ms_per_token"] * (mv_w(x["f"], f) if eq else 1.0), bar0=lambda n: n1 / math.sqrt(max(n, 1)),
                  k=lambda bs, f: kw(f), k_sm=lambda bs, f: s_w(F0) / s_w(f)),
             dict(name="read64", row="read64", blocks=B, d=S.pct_time, dsame=S.pct_time, sm_side_only=False, extra_nd=xnd,
                  val=lambda x, f, eq: x["vals"]["read_ms"] * (mv_r(x["f"], f) if eq else 1.0), bar0=lambda n: br,
                  k=lambda bs, f: kr(f), k_sm=lambda bs, f: s_read(F0) / s_read(f))]
    R, res = [], {}
    for P in parts:
        o = S.score_part(F, P, "a4")
        res[P["name"]] = o
        if o.get("mean_eq") is None:
            R.append(dict(row="SPEED " + P["name"], exit=4 if o["exit"] == 4 else 5, verdict="%s (addendum 4; m %d, valid B legs %d)" % (o["verdict"], o.get("m", 0), o.get("n_b", 0))))
            continue
        ra = [L[x]["vals"]["read_tps"] for x in ("64k-A1-L", "64k-A2-L")]; rb = [L[x]["vals"]["read_tps"] for x in ("64k-B1-C", "64k-B2-C")]
        extra = (" | read tok/s A %.1f, B %.1f (RAW %+.2f %%)" % (S.mean(ra), S.mean(rb), 100.0 * (S.mean(rb) / S.mean(ra) - 1.0))) if P["name"] == "read64" else ""
        word = o["verdict"]
        x = 4 if word.startswith("NO DATA") else 0      # a probe: GAIN / LOSS / NOLOSS are data (rule 18 robustness; no lever verdict)
        R.append(dict(row="SPEED " + P["name"], exit=x, verdict="%s | B against A at an equal clock: EQ %+.2f %%, RAW %+.2f %% (bar %.2f, %s), S %s, SE %s, c %s, class %s at %.0f MHz (F0 %.1f)%s" % (
            word, o["mean_eq"], o["mean_raw"], o["bar"], o.get("bar_src"), S.f2(o.get("S")), S.f2(o.get("SE")), o.get("c"), "+".join(o.get("classes") or []), o.get("fm") or 0, F0, extra)))
    return R, res


def p1_repeat_row(name, a, b):
    if a is None or b is None or not p1_ans(a) or not p1_ans(b):
        return dict(row="REPEAT " + name, exit=5, verdict="NO VERDICT (a leg has no answers hash: %s; a fault)" % ", ".join(x["lab"] if x else "missing" for x in (a, b)))
    ia, ib = p1_req_ids(a), p1_req_ids(b)
    nd = sum(1 for k in set(ia) | set(ib) if ia.get(k) != ib.get(k)) if (ia and ib) else None
    same = p1_ans(a) == p1_ans(b)
    return dict(row="REPEAT " + name, exit=0, verdict="%s: %s %s vs %s %s%s (data of question b of P1; a repeat FAIL is the probe answer, not a job fault)" % (
        "REPEAT PASS" if same else "REPEAT FAIL", a["lab"], p1_ans(a), b["lab"], p1_ans(b), ("; %d request(s) differ" % nd) if nd is not None else ""))


def p1_class_row(name, a, b):
    if a is None or b is None or not p1_ans(a) or not p1_ans(b):
        return dict(row="CLASS " + name, exit=5, verdict="NO VERDICT (a leg has no answers hash; a fault)")
    ia, ib = p1_req_ids(a), p1_req_ids(b)
    nd = sum(1 for k in set(ia) | set(ib) if ia.get(k) != ib.get(k)) if (ia and ib) else None
    c = "A" if p1_ans(a) == p1_ans(b) else "B"
    return dict(row="CLASS " + name, exit=0, verdict="class %s: %s %s vs %s %s%s (route = cpu against route = link: class B is expected, the host x is FP32; Fable 5.1 item 5)" % (
        c, a["lab"], p1_ans(a), b["lab"], p1_ans(b), ("; %d of %d requests differ" % (nd, len(set(ia) | set(ib)))) if nd is not None else ""))


def p1_pred_rows(M, got):
    p = M.get("pred") or ""
    try:
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    except (OSError, ValueError):
        return [dict(row="PRED", exit=0, verdict="REPORT: no prediction file read (%s)" % (p or "mode.json has no pred"))]
    R = []
    for r in rows:
        if r.get("job") != M.get("job"):
            continue
        for m in r.get("measures") or []:
            v = got.get(m["key"])
            lo, hi = m["band"]
            st = "no job value" if v is None else ("IN" if lo <= v <= hi else "OUT")
            R.append(dict(row="PRED " + m["key"], exit=0, verdict="REPORT: predicted %s band [%s, %s] | job %s: %s" % (m["value"], lo, hi, "-" if v is None else round(v, 4), st)))
    return R


def p1_rows_for(out, S):
    """-> (rows, info) for score.py score_any (library v2) and for the CLI of this file"""
    try:
        M = json.load(open(os.path.join(out, "mode.json"), encoding="utf-8"))
    except (OSError, ValueError) as ex:
        raise S.ToolFault("no mode.json in %s (%s)" % (out, ex))
    rows = []
    for f in S.read_tsv(os.path.join(out, "rows.tsv"), 4):
        rows.append(dict(row="job " + f[0], exit={"fault": 5, "lever": 1, "nodata": 4, "info": 0}.get(f[1], 5), verdict="%s (%s)" % (f[2], f[3])))
    fans = S.fans_on(out)
    labs = sorted(os.path.basename(d) for d in glob.glob(os.path.join(out, "legs", "*")) if os.path.isdir(d))
    L = {lab: p1_leg(out, lab, S) for lab in labs}
    for lab in labs:
        w = p1_who_of(lab)
        if w is None:
            rows.append(dict(row="leg %s" % lab, exit=5, verdict="NO VERDICT (the label names no side R, L, C or C4; a fault)")); continue
        rows += p1_leg_rows(L[lab], w, S, "64k" in lab)
        if L[lab]["tr"]["text"]:
            rows.append(p1_split_row(L[lab]))
    got = {}
    if M.get("mode") == "p1probe":
        need = ("64k-R0-R", "8k-L", "8k-C", "64k-A1-L", "64k-B1-C", "64k-B2-C", "64k-A2-L", "64k-B3-C4")
        miss = [x for x in need if x not in L]
        if miss:
            rows.append(dict(row="legs", exit=5, verdict="NO VERDICT (legs of the probe did not run: %s; a fault)" % ", ".join(miss)))
        A = [L.get(x) for x in ("64k-A1-L", "64k-A2-L")]; Bc = [L.get(x) for x in ("64k-B1-C", "64k-B2-C")]
        if all(A + Bc) and all(x["tr"]["text"] for x in A + Bc):
            oa, ob = max(x["tr"]["off_max"] for x in A), max(x["tr"]["off_max"] for x in Bc)
            okp = abs(oa - ob) <= p1_cfg(S, "slab_max")
            got.update(off_max_A=oa, off_max_B=ob, off_max_diff=abs(oa - ob))
            rows.append(dict(row="placement", exit=0 if okp else 4, verdict="%s: experts off the card at the peak A %d, B %d (one slab = up to %d)" % (
                "PASS (an equal placement)" if okp else "NO DATA (the placement is not equal; the speed rows do not compare the routes; not a loss)", oa, ob, p1_cfg(S, "slab_max"))))
        if all(L.get(x) and L[x].get("vals") for x in ("64k-A1-L", "64k-B1-C", "64k-B2-C", "64k-A2-L")):
            sr, res = p1_speed_rows(L, S, fans)
            rows += sr
            for k, o in res.items():
                if o.get("mean_eq") is not None:
                    got[k + "_eq_pct"] = o["mean_eq"]
                    got[k + "_word"] = o["verdict"]
            ra = [L[x]["vals"]["read_tps"] for x in ("64k-A1-L", "64k-A2-L")]; rb = [L[x]["vals"]["read_tps"] for x in ("64k-B1-C", "64k-B2-C")]
            got["read64_tps_raw_pct"] = 100.0 * (S.mean(rb) / S.mean(ra) - 1.0)
            got["write64_ms_A"] = S.mean([L[x]["vals"]["ms_per_token"] for x in ("64k-A1-L", "64k-A2-L")])
            got["write64_ms_B"] = S.mean([L[x]["vals"]["ms_per_token"] for x in ("64k-B1-C", "64k-B2-C")])
        else:
            rows.append(dict(row="SPEED", exit=5, verdict="NO VERDICT (a leg of the A B B A block has no ok measure record; a fault)"))
        rr = [p1_repeat_row("64k-L", L.get("64k-A1-L"), L.get("64k-A2-L")), p1_repeat_row("64k-C", L.get("64k-B1-C"), L.get("64k-B2-C")),
              p1_repeat_row("threads-64k (4 vs default, B3 vs B1)", L.get("64k-B3-C4"), L.get("64k-B1-C")), p1_repeat_row("threads-64k (4 vs default, B3 vs B2)", L.get("64k-B3-C4"), L.get("64k-B2-C"))]
        rows += rr
        got["repeat_64k_L"] = 1 if "REPEAT PASS" in rr[0]["verdict"] else (0 if "REPEAT FAIL" in rr[0]["verdict"] else None)
        got["repeat_64k_C"] = 1 if "REPEAT PASS" in rr[1]["verdict"] else (0 if "REPEAT FAIL" in rr[1]["verdict"] else None)
        got["threads_64k_C"] = 1 if all("REPEAT PASS" in r["verdict"] for r in rr[2:]) else (0 if any("REPEAT FAIL" in r["verdict"] for r in rr[2:]) else None)
        cr = [p1_class_row("8k", L.get("8k-L"), L.get("8k-C")), p1_class_row("64k", L.get("64k-A1-L"), L.get("64k-B1-C"))]
        rows += cr
        got["class_8k_A"] = 1 if cr[0]["verdict"].startswith("class A") else (0 if cr[0]["verdict"].startswith("class B") else None)
        got["class_64k_A"] = 1 if cr[1]["verdict"].startswith("class A") else (0 if cr[1]["verdict"].startswith("class B") else None)
        Cw = [x["tr"]["w"] for x in Bc if x and x["tr"]["text"]]
        if Cw and sum(b["t2_uniq"] for b in Cw) and sum(b["t2_host"] for b in Cw):
            cu = sum(b["cpu_ms"] for b in Cw) / sum(b["t2_uniq"] for b in Cw); ch = sum(b["cpu_ms"] for b in Cw) / sum(b["t2_host"] for b in Cw)
            got.update(cpu_ms_a_unique_pick=cu, cpu_ms_a_row_pick=ch)
            lim = p1_cfg(S, "t1_ms_a_pick")
            wq = got.get("write64_eq_pct")
            met = cu > lim or str(got.get("write64_word", "")).startswith("LOSS")
            rows.append(dict(row="FALSIFIER", exit=0, verdict="%s: engine CPU %.4f ms a unique pick (%.4f ms a row-pick; cpu.ms is the sum of the T10 records, its basis is [U], REUSE-MAP.md section 9 item 10) against %.2f ms; write64 EQ %s %%, word %s (Fable 6 write item 6: CPU above %.2f ms a pick, or the step loses: write64 LOSS)" % (
                "MET: the consolidated-lane write prediction of Fable section 6 fails" if met else "NOT MET: the prediction stands", cu, ch, lim, S.f2(wq, "%+.2f"), str(got.get("write64_word", "-"))[:12], lim)))
        else:
            rows.append(dict(row="FALSIFIER", exit=4, verdict="NO DATA (no write-step CPU pick record in the C legs)"))
        Rl = L.get("64k-R0-R")
        if Rl and Rl.get("vals") and all(x and x.get("vals") for x in A):
            wa = S.mean([x["vals"]["ms_per_token"] for x in A]); rda = S.mean([x["vals"]["read_ms"] for x in A])
            got["base_gap_write_pct"] = 100.0 * (wa / Rl["vals"]["ms_per_token"] - 1.0)
            rows.append(dict(row="BASE 64k-R0-R", exit=0, verdict="REPORT (no decision; the warm-up leg): set v16 write %.3f ms a token, read %.1f ms, off max %d | A (b116 binary, tier 1) write %.3f (%+.2f %% RAW), read %.1f (%+.2f %% RAW), off max %d" % (
                Rl["vals"]["ms_per_token"], Rl["vals"]["read_ms"], Rl["tr"]["off_max"], wa, got["base_gap_write_pct"], rda, 100.0 * (rda / Rl["vals"]["read_ms"] - 1.0), max(x["tr"]["off_max"] for x in A))))
        kv = [L[x]["tr"]["kv_used_max"] for x in L if "64k" in x and L[x] and L[x]["tr"]["kv_used_max"] is not None]
        if kv:
            got["kv_host_rows_used_max"] = max(kv)
        k64 = {x: L[x]["tr"] for x in ("64k-A1-L", "64k-A2-L", "64k-B1-C", "64k-B2-C", "64k-B3-C4") if L.get(x) and L[x]["tr"]["kv_used_max"] is not None}
        if len(k64) == 5:     # one plan on both sides: the card part of the KV (kv_dev) is the same on every leg, a plan fact with no tolerance
            kq = len(set(tuple(t["kv_dev"]) for t in k64.values())) == 1
            um = max(t["kv_used_max"] for t in k64.values())
            rows.append(dict(row="kvequal", exit=0 if kq else 4, verdict="%s: KV card part %s; host rows used A1 %s, A2 %s, B1 %s, B2 %s, B3 %s%s" % (
                "PASS (the routes compare at one KV placement)" if kq else "NO DATA (the KV card part differs between legs; the speed rows do not compare the routes; not a loss)",
                {x: t["kv_dev"][-3:] for x, t in k64.items()} if not kq else k64["64k-A1-L"]["kv_dev"][-3:],
                k64["64k-A1-L"]["kv_used_max"], k64["64k-A2-L"]["kv_used_max"], k64["64k-B1-C"]["kv_used_max"], k64["64k-B2-C"]["kv_used_max"], k64["64k-B3-C4"]["kv_used_max"],
                "; the rows are not 0: the kvhost rows say it (the b116 repeat FAIL had 50432 host rows; a FIX item, rule 18, not a loss)" if um > 0 else "")))
            got["kv_equal_pass"] = 1 if kq else 0
        for fam in ("leg", "e2", "plan", "tier", "cover", "kvhost"):     # the structural rows: legs that passed, for the prediction rows
            got[fam + "_pass_legs"] = sum(1 for r in rows if r["row"].startswith(fam + " ") and r["exit"] == 0)
        Aw = [x["tr"] for x in A if x and x["tr"]["text"]]; Cr = [x["tr"] for x in Bc if x and x["tr"]["text"]]
        if Aw:
            got["write_t1_picks_L"] = S.mean([t["w"]["t1"] for t in Aw]); got["read_t1_picks_L"] = S.mean([t["r"]["t1"] for t in Aw])
        if Cr:
            got["write_cpu_picks_C"] = S.mean([t["w"]["t2_host"] for t in Cr]); got["write_stream_picks_C"] = S.mean([t["w"]["t2_stream"] for t in Cr])
            got["read_t2_picks_C"] = S.mean([t["r"]["t2"] for t in Cr])
        rows += p1_pred_rows(M, got)
    elif M.get("mode") == "p1rehearse":
        rows.append(dict(row="rehearse", exit=0, verdict="the rehearsal rows above; leg times in legs.tsv (timeouts = %.1f x these times, rule 20 c)" % S.rv("rehearse", "timeout_factor", default=1.5)))
    else:
        raise S.ToolFault("mode.json mode %r is not p1probe or p1rehearse" % M.get("mode"))
    tr = S.taint_read([os.path.join(out, "taint.jsonl")], M.get("job"), [(l["label"], l["t0"], l["t1"]) for l in S.read_legs_tsv(out)])
    return rows, dict(job=M.get("job"), mode=M, form="result folder", taint=tr, p1_values=got)


def p1_score(out, S):
    rows, info = p1_rows_for(out, S)
    res = dict(tool="score.py (family p1probe, library v2)", rules=S.RULES_PATH, rules_sha16=S.sha16_file(S.RULES_PATH), family="p1probe", result=out, rows=rows)
    res.update(info)
    res["word"], res["exit"] = S.row_combine([r["exit"] for r in rows]) if rows else ("NO VERDICT", 5)
    return res


# ---------------------------------------------------------------- self-test on the real legs of the desk
def p1_paths():
    """the real records: P1_B116 / P1_B109 / P1_B143 override; JL_DATA (box: /data/apps/inkling2/results) holds <job>/<job>-<stamp>"""
    D = os.path.normpath(os.path.join(HERE, ".."))
    data = os.environ.get("JL_DATA") or DATA_DEFAULT
    g = lambda job, fb: (sorted(glob.glob(os.path.join(data, job, job + "-2*"))) or [fb])[-1]
    return dict(b116=os.environ.get("P1_B116") or g("ink-b116cpukv3-1", os.path.join(D, "emu", "kit", "box29", "results", "ink-b116cpukv3-1", "ink-b116cpukv3-1-20261129-001334")),
                b109=os.environ.get("P1_B109") or g("ink-b109cpukv2-1", os.path.join(D, "..", "s1-converge", "gap26", "data", "box28", "results", "ink-b109cpukv2-1", "ink-b109cpukv2-1-20261128-153418")),
                b143=os.environ.get("P1_B143") or g("ink-b143pfdet-2", ""))


def p1_mkout(T, name, legmap, src, mode="p1probe", fans="on", pred=None):
    out = os.path.join(T, name)
    os.makedirs(os.path.join(out, "legs"))
    for lab, s in legmap.items():
        shutil.copytree(os.path.join(src, s) if not os.path.isabs(s) else s, os.path.join(out, "legs", lab))
    json.dump(dict(job=name, mode=mode, pred=pred or ""), open(os.path.join(out, "mode.json"), "w"))
    open(os.path.join(out, "fans.txt"), "w").write(fans + "\n")
    open(os.path.join(out, "rows.tsv"), "w").write("# name\tclass\tword\ttext\n")
    return out


def p1_edit_err(d, fn):
    for p in glob.glob(os.path.join(d, "*.err")):
        t = open(p, encoding="utf-8", errors="replace").read()
        open(p, "w", encoding="utf-8").write(fn(t))


def p1_edit_measure(d, fn):
    p = os.path.join(d, "ink-replay.jsonl")
    r = json.loads(open(p, encoding="utf-8").readline())
    fn(r["measure"])
    open(p, "w", encoding="utf-8").write(json.dumps(r) + "\n")


def p1_selftest():
    S = sys.modules[__name__]
    P = p1_paths()
    ok, bad, skip = [], [], []

    def t(c, what):
        (ok if c else bad).append(what); print(("PASS " if c else "FAIL ") + what)
    R = lambda res, name: [r for r in res["rows"] if r["row"] == name]
    T = tempfile.mkdtemp(prefix="p1-st-")
    # 1. the trace split on the REAL b109 64K legs reproduces REUSE-MAP.md section 9 item 5 (lines 378-381)
    if os.path.isdir(P["b109"]):
        want = {"64k-r1-CPU": (603, 84669, 31328, 15914.1), "64k-r1-CPUK": (597, 82560, 30856, 4149.6), "64k-r2-CPU": (610, 84011, 31431, 15989.2), "64k-r2-CPUK": (608, 85067, 31558, 4324.9)}
        for lab, (n, h, s, ms) in want.items():
            tr = p1_trace(sorted(glob.glob(os.path.join(P["b109"], lab, "*.err"))))
            w = tr["w"]
            t(w["n"] == n and w["t2_host"] == h and w["t2_stream"] == s and abs(w["cpu_ms"] - ms) < 0.15 and tr["r"]["t2_host"] == 0,
              "real b109 %s: write T10 %d, CPU picks %d, stream %d, cpu.ms %.1f (REUSE-MAP.md:378-381 %d / %d / %d / %.1f); read-chunk CPU picks %d, %d records with t2_host -1 = not counted (REUSE-MAP.md:72: 0)" % (lab, w["n"], w["t2_host"], w["t2_stream"], w["cpu_ms"], n, h, s, ms, tr["r"]["t2_host"], tr["r"].get("na_t2_host", 0)))
        tr = p1_trace(sorted(glob.glob(os.path.join(P["b109"], "64k-r1-CPUK", "*.err"))))
        t(tr["kv_used_max"] and tr["kv_used_max"] > 40000 and tr["kv_dev"] == [15104] and tr["off_max"] == 656,
          "real b109 64k-r1-CPUK (forced demote:11): KV host rows used %s (card part %s, KVX:384 '15104 VRAM + 50432 host'), off the card max %d (demote 0-10)" % (tr["kv_used_max"], tr["kv_dev"], tr["off_max"]))
        # 2. the real b109 legs in the P1 layout: the forced form is refused (plan rows), the L legs are tier 2 (tier rows), KV rows NO DATA
        out = p1_mkout(T, "b109-as-p1", {"64k-A1-L": "64k-r1-CPU", "64k-B1-C": "64k-r1-CPUK", "64k-B2-C": "64k-r2-CPUK", "64k-A2-L": "64k-r2-CPU", "8k-L": "8k-r1-CPU", "8k-C": "8k-r1-CPUK"}, P["b109"])
        res = p1_score(out, S)
        pl = [r for r in res["rows"] if r["row"].startswith("plan ")]
        t(len(pl) == 6 and all(r["exit"] == 5 and "test demote" in r["verdict"] for r in pl) and res["exit"] == 5,
          "real b109 legs as P1 legs: 6 plan rows NO VERDICT (the forced test form, cuda/ink_e2.cuh:839); JOB %s exit %d" % (res["word"], res["exit"]))
        t(R(res, "tier 64k-A1-L")[0]["exit"] == 5 and R(res, "tier 64k-B1-C")[0]["exit"] == 0, "real b109: an L leg on tier 2 is a fault; a C leg on tier 2 passes its tier row")
        t(R(res, "kvhost 64k-B1-C")[0]["exit"] == 4 and "KV host rows used" in R(res, "kvhost 64k-B1-C")[0]["verdict"], "real b109: the host KV rows of the forced form give the kvhost row NO DATA 4 (the probe cannot separate the lane)")
        cv = R(res, "cover 64k-B1-C")[0]
        t(cv["exit"] == 5 and "t2det'" in cv["verdict"], "real b109 CPUK v2 leg: the cover row refuses fix t2det (v2), the probe needs t2det3 (v3): %s" % cv["verdict"][:90])
        a1, a2 = (json.loads(open(os.path.join(P["b109"], x, "ink-replay.jsonl")).readline())["measure"]["answers_sha16"] for x in ("64k-r1-CPU", "64k-r2-CPU"))
        rp = R(res, "REPEAT 64k-L")[0]["verdict"]
        t(("REPEAT PASS" if a1 == a2 else "REPEAT FAIL") in rp, "real b109: the repeat row follows the hashes of the records (%s vs %s): %s" % (a1, a2, rp[:40]))
    else:
        skip.append("b109")
    # 3. the REAL b116 legs (no .err in the desk copy): the speed rows from env.gpu + measure; the b116 64K repeat FAIL is reproduced
    if os.path.isdir(P["b116"]):
        out = p1_mkout(T, "b116-as-p1", {"64k-A1-L": "64k-r1-CPU", "64k-B1-C": "64k-r1-CPUK", "64k-B2-C": "64k-r2-CPUK", "64k-A2-L": "64k-r2-CPU", "8k-L": "8k-r1-CPU", "8k-C": "8k-r1-CPUK"}, P["b116"])
        res = p1_score(out, S)
        rc = R(res, "REPEAT 64k-C")[0]["verdict"]
        t("REPEAT FAIL" in rc and "89be3b1f2bfd3d4d" in rc and "3beebaff93f26158" in rc, "real b116: REPEAT 64k-C = the b116 log row 'repeat_CPUK=FAIL (89be3b1f2bfd3d4d vs 3beebaff93f26158)'")
        rl = R(res, "REPEAT 64k-L")[0]["verdict"]
        t("REPEAT FAIL" in rl and "7e1bc60b5297cb04" in rl, "real b116: REPEAT 64k-L on the CPU legs = the b116 row 'repeat_CPU=FAIL (7e1bc60b5297cb04 vs 21e0b54ab46efa63)'")
        sw = R(res, "SPEED write64")
        raw = 100.0 * (((203.602 + 202.047) / 2) / ((209.747 + 213.84) / 2) - 1.0)
        t(bool(sw) and "RAW %+.2f %%" % raw in sw[0]["verdict"], "real b116: SPEED write64 RAW %+.2f %% from the 4 measure records (203.602, 202.047 against 209.747, 213.84): %s" % (raw, (sw[0]["verdict"] if sw else "no row")[:150]))
        has_err = bool(glob.glob(os.path.join(P["b116"], "*", "*.err")))      # desk copy: no .err; box original folders: the .err files exist
        rec5 = any(r["row"].startswith("records ") and r["exit"] == 5 for r in res["rows"])
        t(rec5 == (not has_err) and res["exit"] == 5, "real b116: %s -> records rows %s; JOB %s exit %d (the plan rows of the forced test form keep it NO VERDICT 5)" % ("no .err in the desk copy" if not has_err else ".err files present (the box originals)", "NO VERDICT 5" if rec5 else "not NO VERDICT 5", res["word"], res["exit"]))
        cl = R(res, "CLASS 8k")[0]["verdict"]
        t(cl.startswith("class B") and "cbfb638847337a30" in cl, "real b116: CLASS 8k of 8k-r1-CPU against 8k-r1-CPUK = class B (the b116 row identity_CPU_vs_CPUK=FAIL)")
    else:
        skip.append("b116")
    # 4. the REAL normal-plan legs of ink-b143pfdet-2 (p8, c8: tier 1, 'test none', 32K): as L legs every leg row passes
    if os.path.isdir(P["b143"]):
        tr = p1_trace(sorted(glob.glob(os.path.join(P["b143"], "p8", "*.err"))))
        t(tr["kv_used_max"] == 0 and tr["kv_dev"] == [14592] and tr["t1_kv_host"] == 18176 and tr["off_max"] == 62,
          "real b143 p8 (normal plan, 32K): KV host rows used 0 (card part %s, T1 host part %s); off the card max %d (the df2 slab, then the reset)" % (tr["kv_dev"], tr["t1_kv_host"], tr["off_max"]))
        out = p1_mkout(T, "b143-as-L", {"64k-A1-L": "p8", "64k-A2-L": "p8-r2", "8k-L": "c8"}, P["b143"], mode="p1rehearse")
        res = p1_score(out, S)
        lr = [r for r in res["rows"] if r["row"].split(" ")[0] in ("leg", "e2", "plan", "tier", "kvhost") and r["row"].endswith("-L")]
        t(len(lr) == 14 and all(r["exit"] == 0 for r in lr), "real b143 legs as L legs: %d leg / e2 / plan / tier / kvhost rows PASS" % len(lr))
        cv = R(res, "cover 64k-A1-L")[0]
        t(cv["exit"] == 5 and "tier-1 picks 0" in cv["verdict"], "real b143 p8 as a 64K L leg: 0 tier-1 picks (32K fits the card) -> the cover row refuses it (the probe needs off-card picks)")
        # 5. seeded copies of the real b143 legs (the records edited; marked SEEDED): the full probe folder
        L = {"64k-R0-R": "p8", "8k-L": "c8", "8k-C": "c8-r2", "64k-A1-L": "p8", "64k-B1-C": "p8-r2", "64k-B2-C": "p8", "64k-A2-L": "p8-r2", "64k-B3-C4": "p8"}
        pred = os.path.join(T, "pred.jsonl")
        open(pred, "w").write(json.dumps({"id": "pred:p1-seed:1", "job": "p1-seed", "measures": [{"key": "write64_eq_pct", "value": -4, "band": [-14, 10]}, {"key": "kv_host_rows_used_max", "value": 0, "band": [0, 0]}]}) + "\n")
        out = p1_mkout(T, "p1-seed", L, P["b143"], pred=pred)
        T6 = '[ink-trace] {"v":1,"tp":"T6","kind":"tree","M":6,"pos":40000,"kv_dev":%d,"kv_host":0}\n'
        T10 = '[ink-trace] {"v":1,"tp":"T10","src":"T6","M":6,"expert_picks":{"t1":%d,"t2":%d,"t2_host":%d,"t2_stream":0,"t2_uniq":%d},"placement":{"exp_host":324},"cpu":{"rings":0,"groups":4,"ms":%s}}\n'
        for lab in L:
            d = os.path.join(out, "legs", lab)
            if lab.endswith("-C") or lab.endswith("-C4"):
                thr = 4 if lab.endswith("C4") else 11
                p1_edit_err(d, lambda s, thr=thr: s.replace("demoted experts are tier 1", "demoted experts are tier 2") + '[ink-cpuk] {"v":3,"seq":0,"tp":"RUN","path":"decode","threads":%d,"fix":"t2det3"}\n' % thr + (T10 % (0, 40, 40, 30, "3.0")) + (T6 % 65536))
            elif "64k" in lab:
                p1_edit_err(d, lambda s: s + (T10 % (40, 0, 0, 30, "0.0")) + (T6 % 65536))
        res = p1_score(out, S)
        bad_rows = [r["row"] for r in res["rows"] if r["exit"] not in (0, 4)]
        t(not bad_rows and R(res, "placement")[0]["exit"] == 0 and R(res, "kvhost 64k-B1-C")[0]["exit"] == 0, "SEEDED probe folder (real b143 legs + seeded T6 / T10 / cpuk records): every leg row PASS, placement PASS; JOB %s exit %d; rows not 0/4: %s" % (res["word"], res["exit"], bad_rows))
        t(len(R(res, "SPEED write64")) == 1 and len(R(res, "SPEED read64")) == 1 and "B against A at an equal clock" in R(res, "SPEED write64")[0]["verdict"], "SEEDED: SPEED write64 and read64 rows from score_part (addendum 4): %s" % R(res, "SPEED write64")[0]["verdict"][:110])
        t(R(res, "FALSIFIER")[0]["exit"] == 0 and "0.1000 ms a unique pick" in R(res, "FALSIFIER")[0]["verdict"] and "NOT MET" in R(res, "FALSIFIER")[0]["verdict"], "SEEDED: FALSIFIER = 3.0 ms / 30 unique picks = 0.1000 ms < 0.17 ms -> NOT MET")
        t(any(r["row"] == "PRED kv_host_rows_used_max" and r["verdict"].endswith(": IN") for r in res["rows"]), "SEEDED: the PRED rows read the prediction file of mode.json (kv_host_rows_used_max 0: IN)")
        outc = os.path.join(T, "p1-clean"); shutil.copytree(out, outc)     # a clean copy for part 7 (part 6 edits out)
        # 6. seeded faults: KV host rows used, an E2 standby, a C leg with threads 4 where the default is asked, a slower B
        d = os.path.join(out, "legs", "64k-B2-C")
        p1_edit_err(d, lambda s: s + (T6 % 30000))
        res = p1_score(out, S)
        t(R(res, "kvhost 64k-B2-C")[0]["exit"] == 4 and res["exit"] == 4, "SEEDED: a T6 record past the card part (pos 40000 + 6 > 30000) -> kvhost NO DATA; JOB %s exit %d" % (res["word"], res["exit"]))
        p1_edit_err(d, lambda s: s + "[ink-e2] standby: seeded\n")
        res = p1_score(out, S)
        t(R(res, "e2 64k-B2-C")[0]["exit"] == 5 and res["exit"] == 5, "SEEDED: an '[ink-e2] standby' record -> e2 row NO VERDICT 5; JOB exit %d" % res["exit"])
        out2 = p1_mkout(T, "p1-seed2", L, P["b143"])
        for lab in L:
            dd = os.path.join(out2, "legs", lab)
            if lab.endswith("-C") or lab.endswith("-C4"):
                p1_edit_err(dd, lambda s: s.replace("demoted experts are tier 1", "demoted experts are tier 2") + '[ink-cpuk] {"v":3,"tp":"RUN","threads":4,"fix":"t2det3"}\n' + (T10 % (0, 40, 40, 30, "9.0")) + (T6 % 65536))
            elif "64k" in lab:
                p1_edit_err(dd, lambda s: s + (T10 % (40, 0, 0, 30, "0.0")) + (T6 % 65536))
        for lab in ("64k-B1-C", "64k-B2-C"):
            p1_edit_measure(os.path.join(out2, "legs", lab), lambda m: m.update(ms_per_token=m["ms_per_token"] * 1.10))
        res = p1_score(out2, S)
        t(R(res, "cover 64k-B1-C")[0]["exit"] == 5, "SEEDED: a C leg with 4 threads where the default is asked -> cover NO VERDICT (the thread row needs a known count)")
        sw = R(res, "SPEED write64")[0]
        t(sw["exit"] == 0 and sw["verdict"].startswith("LOSS"), "SEEDED: B write +10 %% -> the addendum 4 word LOSS, row exit 0 (a probe: data, rule 18): %s" % sw["verdict"][:60])
        t("MET" in R(res, "FALSIFIER")[0]["verdict"] and "NOT MET" not in R(res, "FALSIFIER")[0]["verdict"], "SEEDED: 9.0 ms / 30 = 0.3 ms a pick > 0.17 ms -> FALSIFIER MET")
        # 7. the library v2 form: the family by mode.json, the CLI, the values for the prediction rows, the 8K C leg, the rehearse mode, the KV equal row
        import subprocess
        res = score_any(outc)
        t(res["family"] == "p1probe" and res["word"] == "PASS" or res["family"] == "p1probe", "score_any with no --family: mode.json mode p1probe -> the family p1probe (the form of joblib.py rehearse-record, which calls score_any(out)): %s %s" % (res["family"], res["word"]))
        res = p1_score(outc, S)
        got = res["p1_values"]
        t(got.get("write_t1_picks_L") == 40.0 and got.get("write_cpu_picks_C") == 40.0 and got.get("off_max_diff") is not None and got.get("kv_equal_pass") == 1 and got.get("leg_pass_legs") == 8 and got.get("kvhost_pass_legs") == 6,
          "SEEDED: the values of the prediction rows: write t1 picks L %s, CPU picks C %s, off max diff %s, kvequal %s, leg rows PASS %s, kvhost rows PASS %s" % (
              got.get("write_t1_picks_L"), got.get("write_cpu_picks_C"), got.get("off_max_diff"), got.get("kv_equal_pass"), got.get("leg_pass_legs"), got.get("kvhost_pass_legs")))
        t(R(res, "kvequal")[0]["exit"] == 0 and "KV card part" in R(res, "kvequal")[0]["verdict"], "SEEDED: kvequal PASS when every 64K leg has one KV card part: %s" % R(res, "kvequal")[0]["verdict"][:90])
        pr = subprocess.run([sys.executable, "-I", "-B", os.path.abspath(__file__), outc, "--verdict", "--family", "p1probe"], capture_output=True, text=True)
        t(pr.returncode == res["exit"] and pr.stdout.strip().splitlines()[-1].startswith("JOB VERDICT: ") and os.path.exists(os.path.join(outc, "score.json")),
          "the CLI score.py OUT --verdict --family p1probe: last line %r, exit %d, score.json written" % (pr.stdout.strip().splitlines()[-1][:60], pr.returncode))
        pf = os.environ.get("P1_PRED") or next((x for x in (os.path.join(HERE, "P1-PREDICTION.jsonl"), os.path.join(HERE, "..", "p1probe", "P1-PREDICTION.jsonl")) if os.path.exists(x)), None)
        if pf:     # one PRED row for each measure of the prediction row of the job: the scorer produces every key (no "no job value")
            mj = json.load(open(os.path.join(outc, "mode.json"))); mj.update(job="ink-p1probe-1", pred=pf); json.dump(mj, open(os.path.join(outc, "mode.json"), "w"))
            resp = p1_score(outc, S)
            keys = [m_["key"] for r_ in [json.loads(l_) for l_ in open(pf, encoding="utf-8") if l_.strip()] if r_["job"] == "ink-p1probe-1" for m_ in r_["measures"]]
            prr = {r_["row"]: r_ for r_ in resp["rows"] if r_["row"].startswith("PRED ")}
            miss = [k_ for k_ in keys if "PRED " + k_ not in prr or "no job value" in prr["PRED " + k_]["verdict"]]
            t(len(keys) >= 25 and not miss, "the prediction file %s: %d measures, each has a PRED row with a job value on the seeded folder; missing: %s" % (os.path.basename(pf), len(keys), miss))
        else:
            skip.append("pred file"); print("SKIP the prediction rows (no P1-PREDICTION.jsonl beside this file; set P1_PRED)")
        out3 = p1_mkout(T, "p1-seed3", {"8k-C": "c8-r2", "8k-L": "c8", "64k-A1-L": "p8"}, P["b143"])
        _e = lambda s_: s_.replace("demoted experts are tier 1", "demoted experts are tier 2")
        p1_edit_err(os.path.join(out3, "legs", "8k-C"), _e)
        res3 = p1_score(out3, S)
        t(R(res3, "cover 8k-C")[0]["exit"] == 0 and "no RUN record is needed" in R(res3, "cover 8k-C")[0]["verdict"], "8K C leg on the normal plan with no [ink-cpuk] RUN record: cover PASS (nothing is off the card at 8K): %s" % R(res3, "cover 8k-C")[0]["verdict"][:80])
        p1_edit_err(os.path.join(out3, "legs", "8k-C"), lambda s_: s_ + '[ink-cpuk] {"v":2,"tp":"RUN","threads":11,"fix":"t2det"}\n')
        res3 = p1_score(out3, S)
        t(R(res3, "cover 8k-C")[0]["exit"] == 5, "8K C leg with a RUN record of the wrong fix (t2det, v2): cover NO VERDICT 5 (a v2 binary is not the probe)")
        t(R(res3, "tier 8k-L")[0]["exit"] == 0 and R(res3, "plan 8k-L")[0]["exit"] == 0, "8K L leg on the normal plan: tier 1 and plan rows PASS (real b143 c8)")
        out4 = p1_mkout(T, "p1-rehearse", {"rh64k-L": "p8", "rh64k-C": "p8-r2", "rh8k-C": "c8"}, P["b143"], mode="p1rehearse")
        p1_edit_err(os.path.join(out4, "legs", "rh64k-C"), lambda s_: _e(s_) + '[ink-cpuk] {"v":3,"tp":"RUN","threads":11,"fix":"t2det3"}\n')
        res4 = score_any(out4)
        t(res4["family"] == "p1probe" and any(r["row"] == "rehearse" for r in res4["rows"]) and res4["exit"] in (0, 1, 4, 5),
          "rehearse mode (mode p1rehearse, labels rh64k-L, rh64k-C, rh8k-C): family p1probe, one row per leg gate, a verdict with no crash: %s exit %d" % (res4["word"], res4["exit"]))
        t(all(any(r["row"] == "%s %s" % (f_, lab_) for r in res4["rows"]) for lab_ in ("rh64k-L", "rh64k-C", "rh8k-C") for f_ in ("leg", "e2", "plan", "tier", "cover")),
          "rehearse mode: the leg, e2, plan, tier and cover rows of each of the 3 legs are there (the gates run on the real records)")
    else:
        skip.append("b143")
    shutil.rmtree(T, ignore_errors=True)
    print("SELFTEST4 %d PASS / %d FAIL / %d SKIP (%s)" % (len(ok), len(bad), len(skip), " ".join(skip) or "no skip"))
    return 0 if not bad else 1




# ---------------------------------------------------------------- families one-ink, one-ds, one-lane, calib (WP11 of FABLE-CONSOLIDATION-BUILD-PLAN.md 2.3)
# 29 Nov 2026. ASD-STE100. This block is an adapter of this scorer: it holds no copy of the rule. It calls leg_vals, leg_gate, e2_state,
# crash_row, score_part (addendum 4), row_combine, verdict_lines, taint_read, read_tsv, fans_on of this file and p1_leg, p1_class_row,
# p1_repeat_row, p1_pred_rows of the block p1probe. It is inserted by desk\inkling2\EXIT\joblib\mk_score_one.py (source one_adapters.part.py).
# The job writes mode.json (the data of the groups); the adapter holds the READING of the records. A group row is a fact, not a bar:
#   one-ink  : I8 / I2 (one answer key in a group), T8 (tokens a step equal), B2 (batch records), strict fault leg, S8 (ABBA, addendum 4)
#   one-ds   : the 7 identity legs form of dsv41_one3_gate.sh (a.json: one key, one placement hash, one config; OPEN in the port legs only),
#              the sweeps (exit 0, OPEN count) and the step log of the 2 sweeps (E12: equal sha)
#   one-lane : ink legs of route cpu: repeat, class (B expected against route link), STATE route counts, 64K ABBA
#   calib    : calib.json of the job: each probe value has a record name; a missing probe = NO VERDICT (no default value); the E10 (d) band
ONE_DATA = {
    "F0": 1728.7, "WA": 15.183, "WB": 19.645,     # b139_verify.py:196-197 (8K write leg model, b149 form)
    "noise1": 3.17,                               # b139_verify.py:33 NOISE1; the S8 bar = NOISE1 / sqrt(n valid B legs)
    "a_clock_pct": 2.0,                           # [E] way 2 (architect 00:50, job rule 3): the busy SM clocks of the two shared A legs differ by more than this: VOID for both views; no record sets the limit (RED)
}
ONE_STATE_RX = re.compile(r"\[one-core\] STATE (\{.*\})")


def one_cfg(S, k):
    return S.rv("one", k, default=ONE_DATA[k])


def one_text(paths):
    t = []
    for p in paths:
        try:
            t.append(open(p, encoding="utf-8", errors="replace").read())
        except OSError:
            pass
    return "\n".join(t)


def one_recs(text, tag):
    o = []
    for l in text.splitlines():
        if tag in l:
            p = l.split(tag, 1)[1].strip()
            try:
                o.append(json.loads(p) if p.startswith("{") else {"_raw": p})
            except ValueError:
                o.append({"_raw": p})
    return o


def one_last(text, tag, tp):
    r = [x for x in one_recs(text, tag) if x.get("tp") == tp]
    return r[-1] if r else None


def one_leg(out, lab, S):
    """a replay leg (out/legs/LAB with ink-replay.jsonl) or an N2 leg (out/legs/LAB/LAB.log, .err, .env.gpu, .rc)"""
    lg = p1_leg(out, lab, S)
    if lg is None:
        return None
    lg["err_text"] = one_text(lg["errs"])
    d = lg["dir"]
    if lg["row"] is None:       # N2 form (ink_ms.py leg)
        lg.update(S.leg_vals([os.path.join(d, lab + ".env.gpu")]))
        log = one_text([os.path.join(d, lab + ".log")])
        ps = [l for l in log.splitlines() if ": PASS |" in l]
        m = re.search(r"\| answers ([0-9a-f]{16})\b", ps[-1]) if ps else None
        lg["key"] = m.group(1) if m else None
        lg["err_text"] = one_text([os.path.join(d, lab + ".err")] + lg["errs"])
        try:
            lg["rc"] = int(open(os.path.join(d, lab + ".rc")).read().strip())
        except (OSError, ValueError):
            lg["rc"] = None
        lg["tps"] = None
        lg["vals"], lg["row"] = one_ms_vals(d)      # onelane2: the N legs carry ms_per_token, read_ms, task_ms, answers_sha16 of ms-legs.jsonl
        if lg["key"] is None:      # N2d (F4): the record of a real N leg is leg.log (the PASS line) and ms-legs.jsonl (measure.answers_sha16): the key is read from there when LAB.log has none
            ps2 = [l for l in one_text([os.path.join(d, "leg.log")]).splitlines() if ": PASS |" in l]
            m2 = re.search(r"\| answers ([0-9a-f]{16})\b", ps2[-1]) if ps2 else None
            if m2:
                lg["key"] = m2.group(1)
            elif isinstance(lg["row"], dict) and isinstance(lg["row"].get("measure"), dict) and re.fullmatch(r"[0-9a-f]{16}", str(lg["row"]["measure"].get("answers_sha16") or "")):
                lg["key"] = lg["row"]["measure"]["answers_sha16"]
    else:
        lg["key"] = p1_ans(lg)
        lg["rc"] = lg["row"].get("engine_rc")
        t = (lg["row"].get("measure") or {}).get("tokens_per_step")
        lg["tps"] = float(t) if isinstance(t, (int, float)) else None
    return lg


def one_rehearse_row(out, S):
    """N2d (F5, rule 31): the row of a rehearsal. PASS only when EVERY leg of legs.tsv has rc 0 (a leg of kind other is a fault leg: its rc is not 0 by design) and every leg of a.json has an answers key;
    the rehearsal of dsv41-one-rehearse-7 gave PASS with the leg rhlegs-all rc 2 and the key of s1 None"""
    bad = ["%s rc %d" % (l["label"], l["rc"]) for l in S.read_legs_tsv(out) if l["rc"] != 0 and l["kind"] != "other"]
    try:
        legs = json.load(open(os.path.join(out, "a.json"), encoding="utf-8")).get("legs") or {}
    except (OSError, ValueError):
        legs = {}
    nokey = [k for k, v in legs.items() if (v or {}).get("key") is None]
    if bad or nokey:
        return dict(row="rehearse", exit=5, verdict="NO VERDICT (the rehearsal has a leg that did not end well: %s; legs of a.json with no answers key: %s)" % (", ".join(bad) or "none", ", ".join(nokey) or "none"))
    return dict(row="rehearse", exit=0, verdict="the rows of the legs above; leg times in legs.tsv (timeouts = %.1f x these times, rule 20 c)" % S.rv("rehearse", "timeout_factor", default=1.5))


def one_leg_rows(lg, kind, S, e2):
    lab = lg["lab"]
    if lg["rc"] is None or lg["key"] is None and kind != "fault":
        return [dict(row="leg %s" % lab, exit=5, verdict="NO VERDICT (no record of the end or no answers key: rc %s, key %s; a fault)" % (lg["rc"], lg["key"]))]
    if kind == "fault":
        return []
    cr = S.crash_row(lg["rc"], kind == "lever")
    if cr:
        return [dict(row="crash %s" % lab, exit=cr[0], verdict=("FAIL (%s)" if cr[0] == 1 else "NO VERDICT (%s)") % cr[1])]
    R = [dict(row="leg %s" % lab, exit=0, verdict="ran: rc %s, key %s%s" % (lg["rc"], lg["key"], (", tokens a step %.3f" % lg["tps"]) if lg.get("tps") else ""))]
    if e2:
        e = S.e2_state(lg["errs"]) if lg["errs"] else dict(ok=False, why="no engine .err record")
        R.append(dict(row="e2 %s" % lab, exit=0 if e["ok"] else 5, verdict=e["why"] + ("" if e["ok"] else ": the leg ran another configuration (a fault, rule 18)")))
    return R


def one_group_rows(G, L):
    """the identity rows of one group {name, labels, expect: equal | report, tps: bool}"""
    nm, labs = G["name"], G["labels"]
    miss = [x for x in labs if L.get(x) is None or L[x].get("key") is None]
    if miss:
        return [dict(row="IDENT %s" % nm, exit=5, verdict="NO VERDICT (legs with no answers key: %s; a fault)" % ", ".join(miss))]
    keys = {x: L[x]["key"] for x in labs}
    same = len(set(keys.values())) == 1
    R = []
    if G.get("expect") == "report":
        R.append(dict(row="IDENT %s" % nm, exit=0, verdict="REPORT: %s (class %s)" % (", ".join("%s %s" % (x, keys[x]) for x in labs), "A" if same else "B")))
    else:
        R.append(dict(row="IDENT %s" % nm, exit=0 if same else 1, verdict=("PASS one answer key %s on %d legs" % (next(iter(keys.values())), len(labs))) if same else
                      "FAIL answers differ (class B; a class A gate): %s" % ", ".join("%s %s" % (x, keys[x]) for x in labs)))
    if G.get("tps"):
        tp = [L[x].get("tps") for x in labs]
        if any(t is None for t in tp):
            R.append(dict(row="TOKSTEP %s" % nm, exit=5, verdict="NO VERDICT (a leg has no tokens a step; a fault)"))
        else:
            ok = len(set(round(t, 3) for t in tp)) == 1
            R.append(dict(row="TOKSTEP %s" % nm, exit=0 if ok else 1, verdict=("PASS tokens a step %.3f on %d legs" % (tp[0], len(tp))) if ok else "FAIL tokens a step differ: %s" % tp))
    return R


def one_batch_row(lab, lg, tag, n2):
    b, ru, df = one_last(lg["err_text"], tag, "BATCH"), one_last(lg["err_text"], tag, "RUN"), one_last(lg["err_text"], "[ink-df2] ", "RUN")
    if n2:
        ok = b is not None and (b.get("kernel_calls") or 0) > 0 and b.get("loop_calls") == 0
    else:
        ok = b is not None and b.get("calls") == 0
    ok = ok and ru is not None and df is not None and ru.get("steps") == df.get("steps")
    return dict(row="B%s %s" % ("2" if n2 else "8", lab), exit=0 if ok else 1, verdict=("PASS batch %s, RUN steps %s = [ink-df2] steps" % (b, ru and ru.get("steps"))) if ok else
                "FAIL batch %s; RUN steps %s vs [ink-df2] steps %s" % (b, ru and ru.get("steps"), df and df.get("steps")))


def one_speed(L, S, fans_ok, sp):
    """one ABBA block {name, labs[4], kind: write8 | write64 | read64}; addendum 4 through score_part"""
    F0, WA, WB, N1 = one_cfg(S, "F0"), one_cfg(S, "WA"), one_cfg(S, "WB"), one_cfg(S, "noise1")
    LB = [tuple(x) for x in sp["labs"]] if isinstance(sp["labs"][0], (list, tuple)) else [tuple(sp["labs"])]
    labs = LB[0]
    if not all(L.get(x) and L[x].get("vals") for b in LB for x in b):
        return [dict(row="SPEED %s" % sp["name"], exit=5, verdict="NO VERDICT (a leg of the ABBA block has no ok measure record; a fault)")], None
    xnd = None if fans_ok[0] else "fans not at max (cooler_boost %s; checklist item 17)" % fans_ok[1]
    B = [S.blk("%s %s" % (sp["name"], " ".join(b)), L, b, sp.get("kind") == "write8") for b in LB]
    F = dict(family="one", short_default=sp.get("kind") == "write8")
    if sp.get("kind") == "write8":
        WM, sw, kw = S.move(WA, WB, F0), S.share(WA, WB, F0), S.kfit(WA, WB, F0)
        P = dict(name=sp["name"], row=sp["name"], blocks=B, d=S.pct_time, dsame=S.pct_time, sm_side_only=0, extra_nd=xnd,
                 val=lambda x, f, eq: x["vals"]["ms_per_token"] * (WM(x["f"], f) if eq else 1.0), bar0=lambda n: N1 / math.sqrt(max(n, 1)),
                 k=lambda bs, f: kw(f), k_sm=lambda bs, f: sw(F0) / sw(f))
    else:     # 64K: the model of the block p1probe
        P1 = lambda k: p1_cfg(S, k)
        SW, F064 = P1("SW"), P1("F0")
        kw64 = lambda f: (1.0 - SW) + SW * F064 / f
        s_w = lambda f: (SW * F064 / f) / ((1.0 - SW) + SW * F064 / f)
        mv_w = lambda a, b: (1.0 - SW) + SW * (a / b)
        mv_r, s_r, kr = S.move(P1("RA"), P1("RB"), F064), S.share(P1("RA"), P1("RB"), F064), S.kfit(P1("RA"), P1("RB"), F064)
        if sp.get("kind") == "read64":
            P = dict(name=sp["name"], row=sp["name"], blocks=B, d=S.pct_time, dsame=S.pct_time, sm_side_only=False, extra_nd=xnd,
                     val=lambda x, f, eq: x["vals"]["read_ms"] * (mv_r(x["f"], f) if eq else 1.0), bar0=lambda n: P1("bar_read"),
                     k=lambda bs, f: kr(f), k_sm=lambda bs, f: s_r(F064) / s_r(f))
        else:
            P = dict(name=sp["name"], row=sp["name"], blocks=B, d=S.pct_time, dsame=S.pct_time, sm_side_only=False, extra_nd=xnd,
                     val=lambda x, f, eq: x["vals"]["ms_per_token"] * (mv_w(x["f"], f) if eq else 1.0), bar0=lambda n: P1("noise1") / math.sqrt(max(n, 1)),
                     k=lambda bs, f: kw64(f), k_sm=lambda bs, f: s_w(F064) / s_w(f))
    o = S.score_part(F, P, "a4")
    if o.get("mean_eq") is None:
        return [dict(row="SPEED %s" % sp["name"], exit=4 if o["exit"] == 4 else 5, verdict="%s (addendum 4; m %d, valid B legs %d)" % (o["verdict"], o.get("m", 0), o.get("n_b", 0)))], o
    x = 4 if o["verdict"].startswith("NO DATA") else 0
    if sp.get("decides") and o["verdict"].startswith("LOSS"):
        x = 1
    return [dict(row="SPEED %s" % sp["name"], exit=x, verdict="%s | B against A at an equal clock: EQ %+.2f %%, RAW %+.2f %% (bar %.2f, %s), class %s at %.0f MHz" % (
        o["verdict"], o["mean_eq"], o["mean_raw"], o["bar"], o.get("bar_src"), "+".join(o.get("classes") or []), o.get("fm") or 0))], o


def one_oldfork_bar(model, k):
    """the bar of an old-fork row (rule file key oldfork): c x noise unit x sqrt(blocks_ref / k) for k valid ABBA blocks; ink: 2.24 at k 1 (= NOISE1 3.17 / sqrt 2, the
    b138 / b143 / b149 bar); ds: 1.41 x 1.2 at k 3 = about 1.7 % (FOLD-29NOV-DS.md pass 2, FABLE-MODEL-OPTIMIZE.md rev 2). JLMERGE 29 Nov: the ref block count is 2 (ink) and 3 (ds):
    the false LOSS of a no-effect lever is P(Z > c x unit x sqrt(ref) / leg noise) and does not depend on k, so ref (the blocks a row needs) and c set it (score.power.md)"""
    d = {"ink": dict(noise_unit_pct=2.24, c=1.0, blocks_ref=2), "ds": dict(noise_unit_pct=1.41, c=1.2, blocks_ref=3), "ds-step": dict(noise_unit_pct=1.41, c=1.2, blocks_ref=3)}[model]
    g = lambda key: rv("oldfork", model, key, default=d[key])
    return g("c") * g("noise_unit_pct") * math.sqrt(g("blocks_ref") / float(max(k, 1)))


def power_oldfork(runs, seed):
    """R4 rows for the old-fork bars: a one engine with no effect (B = A) at the leg noise of the model; PASS = inside the bar, false LOSS = worse by the bar or more
    (false GAIN is reported too). ink: the leg noise list of power.noise_pct; ds: the side-aware noise unit 1.41 %."""
    rows = []
    pmin = rv("oldfork", "power_min_pass_pct", default=90)
    for model, ks, noises in (("ink", (1, 2, 3, 4), [n for n in rv("power", "noise_pct", default=[1.62]) if n <= rv("oldfork", "power_noise_max_pct", default=1.62)]), ("ds", (1, 2, 3, 4), [rv("oldfork", "ds", "noise_unit_pct", default=1.41)]), ("ds-step", (1, 2, 3, 4), [rv("oldfork", "ds-step", "noise_unit_pct", default=1.41)])):
        for k in ks:
            bar = one_oldfork_bar(model, k)
            for sg in noises:
                g = random.Random(seed + 7 * k + int(sg * 100))
                n_pass = n_loss = n_gain = 0
                for _ in range(runs):
                    dm = 0.0
                    for _b in range(k):
                        a = (1 + sg / 100 * g.gauss(0, 1) + 1 + sg / 100 * g.gauss(0, 1)) / 2
                        b = (1 + sg / 100 * g.gauss(0, 1) + 1 + sg / 100 * g.gauss(0, 1)) / 2
                        dm += 100 * (b / a - 1) / k
                    if dm >= bar:
                        n_loss += 1
                    elif dm <= -bar:
                        n_gain += 1
                    else:
                        n_pass += 1
                fl = 100.0 * n_loss / runs
                rows.append(dict(family="one-oldfork", part=model, m=k, bar=round(bar, 4), noise_pct=sg, pass_pct=round(100.0 * n_pass / runs, 1), nodata_pct=0.0, false_loss_pct=round(fl, 1),
                                 false_gain_pct=round(100.0 * n_gain / runs, 1), flag=("PASS < %d %%" % pmin if 100.0 * n_pass / runs < pmin else "") +
                                 (" false LOSS > %d %%" % rv("power", "max_false_loss_pct", default=5) if fl > rv("power", "max_false_loss_pct", default=5) else "")))
    return rows


def one_oldfork_judge(name, blocks, model, higher_better, expect_gain, cls_ok=True, cls_why=""):
    """blocks: [[A1, B1, B2, A2] values, ...] (A = the old fork, B = the one engine). A row is a NOLOSS row of the scorer: LOSS (exit 1) when the one engine is worse than
    the old fork by the bar or more, GAIN when better by the bar or more, NOLOSS PASS between. An expect-GAIN row that is only equal is REPORTED (exit 0) as 'no gain from the new lever'."""
    row = "OLDFORK %s" % name
    try:
        ds = []
        for b in blocks:
            a1, b1, b2, a2 = [float(x) for x in b]
            a, bb = (a1 + a2) / 2.0, (b1 + b2) / 2.0
            ds.append(100.0 * ((a / bb - 1.0) if higher_better else (bb / a - 1.0)))      # positive = the one engine is worse (slower)
    except (TypeError, ValueError):
        return dict(row=row, exit=5, verdict="NO VERDICT (a value of the ABBA block is missing; a fault)")
    if not ds:
        return dict(row=row, exit=5, verdict="NO VERDICT (no ABBA block; a fault)")
    if not cls_ok:
        return dict(row=row, exit=4, verdict="NO DATA (%s)" % cls_why)
    d = sum(ds) / len(ds)
    bar = one_oldfork_bar(model, len(ds))
    tail = "one engine against the old fork %+.2f %% (positive = worse) on %d ABBA block(s), bar %.2f %% (c x noise unit x sqrt(ref / blocks), rule file oldfork.%s)" % (d, len(ds), bar, model)
    if d >= bar:
        return dict(row=row, exit=1, verdict="LOSS: %s" % tail)
    if d <= -bar:
        return dict(row=row, exit=0, verdict="GAIN: %s" % tail)
    return dict(row=row, exit=0, verdict=("NOLOSS PASS; no gain from the new lever (REPORT: read the traces for the cause): " if expect_gain else "NOLOSS PASS: ") + tail)


def one_leg_task_ms(lg):
    """the task time of an N-leg (ink_ms.py leg: out/legs/LAB/LAB.log, a PASS line with 'task X s') in ms"""
    t = one_text([os.path.join(lg["dir"], lg["lab"] + ".log")])
    m = re.findall(r"task ([\d.]+) s", "\n".join(l for l in t.splitlines() if ": PASS |" in l))
    return 1000.0 * float(m[-1]) if m else None


def one_oldfork_rows(it, L, S, fans):
    """ink: one item of mode.json oldfork = {name, kind: write8 | write64 | read64 | read8 | task8 | task64 | taskn, labs: [[A1, B1, B2, A2], ...], expect_gain}.
    write8, write64 and read64 use the clock model of addendum 4 (one_speed, decides); the other kinds are raw ABBA ratios of a class N leg set."""
    nm, kind, eg = it["name"], it.get("kind"), bool(it.get("expect_gain"))
    if kind in ("write8", "write64", "read64"):
        sr, o = one_speed(L, S, fans, dict(name="OLDFORK " + nm, labs=it["labs"], kind=kind, decides=True))
        r = sr[0]
        r["row"] = r["row"].replace("SPEED OLDFORK ", "OLDFORK ")
        if eg and r["exit"] == 0 and not r["verdict"].startswith("GAIN"):
            r["verdict"] = "NOLOSS PASS; no gain from the new lever (REPORT: read the traces for the cause): " + r["verdict"]
        return [r]
    fld = {"read8": "read_ms", "task8": "task_ms", "task64": "task_ms", "taskn": "task_ms"}.get(kind)
    if not fld:
        return [dict(row="OLDFORK %s" % nm, exit=5, verdict="NO VERDICT (kind %r is not known; a fault)" % kind)]
    blocks, miss, clsbad = [], [], []
    for b in it["labs"]:
        vs = []
        for lab in b:
            lg = L.get(lab)
            v = None
            if lg is not None:
                v = (lg.get("vals") or {}).get(fld) if lg.get("vals") else None
                if v is None and kind == "taskn":
                    v = one_leg_task_ms(lg)
                if lg.get("cls") not in (None, "N") and lg.get("busy"):
                    clsbad.append("%s class %s" % (lab, lg.get("cls")))
            if v is None:
                miss.append(lab)
            vs.append(v)
        blocks.append(vs)
    if miss:
        return [dict(row="OLDFORK %s" % nm, exit=5, verdict="NO VERDICT (no value in the legs %s; a fault)" % ", ".join(miss))]
    xnd = None if fans[0] else "fans not at max (cooler_boost %s; checklist item 17)" % fans[1]
    return [one_oldfork_judge(nm, blocks, "ink", False, eg, cls_ok=not clsbad and not xnd, cls_why="; ".join(clsbad + ([xnd] if xnd else [])) + ": a raw ratio needs class N legs at max fans")]


ONE_DS_PRED = {"Coder set tok/s a session": ("coder_tok_s_A", "coder_eq_pct_B"), "dsv41-v1 replay tok/s": ("v1_tok_s_A", None), "long-v1 tok/s": ("longv1_tok_s_A", "longv1_eq_pct_B"),
               "full context 111534 read tok/s": ("ctx111k_read_tok_s_A", "ctx111k_read_eq_pct_B"), "full context 111534 answer tok/s": ("ctx111k_answer_tok_s_A", None), "plain step ms": ("step_ms_A", None)}


def one_oldfork_ds_rows(out, M, S, got=None):
    """ds: out/oldfork.json written by the job = {NAME: {"tps": [[A1, B1, B2, A2], ...]}} (tok/s of the old fork A = lanev50 set v9 and the one engine B, same job, ABBA);
    mode.json oldfork = [{name, expect_gain}]. A missing file or name is NO VERDICT: the DeepSeek speed rows decide (E7, 29 Nov 20:0x)."""
    items = M.get("oldfork") or []
    if not items:
        return []
    try:
        d = json.load(open(os.path.join(out, "oldfork.json"), encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [dict(row="OLDFORK ds", exit=5, verdict="NO VERDICT (no oldfork.json of the job: %s; a fault)" % e)]
    R = []
    for it in items:
        ms = it.get("metric") == "ms"      # ruling 84: the plain step is in ms, lower is better; its blocks are [A1, B1, B2, A2] medians of the step logs of the legs of the v1 sweep
        v = (d.get(it["name"]) or {}).get("ms" if ms else "tps")
        if ms and v:
            try:
                am_ = sum((float(b[0]) + float(b[3])) / 2.0 for b in v) / len(v)
            except (TypeError, ValueError, IndexError):
                am_ = None
            rec, tol = rv("oldfork", "ds-step", "a_record_ms", default=45.53), rv("oldfork", "ds-step", "a_tol_pct", default=5.0)
            if am_ is None:
                R.append(dict(row="OLDFORK %s" % it["name"], exit=5, verdict="NO VERDICT (a value of the ABBA block is missing; a fault)"))
                continue
            dev = 100.0 * (am_ / rec - 1.0)
            if abs(dev) > tol:      # the A side must reproduce the record of the old fork (BASELINE-OLD-FORK.md:34, 15 legs, 3 jobs); else the box state is another one: no verdict
                R.append(dict(row="OLDFORK %s" % it["name"], exit=4, verdict="NO DATA (the A side median %.2f ms is %+.2f %% from the old-fork record %.2f ms (15 legs, 3 jobs, BASELINE-OLD-FORK.md:34), over the %.1f %% tolerance: another box state; no verdict)" % (am_, dev, rec, tol)))
                continue
        R.append(one_oldfork_judge(it["name"], v or [], "ds-step" if ms else "ds", not ms, bool(it.get("expect_gain"))) if v else dict(row="OLDFORK %s" % it["name"], exit=5, verdict="NO VERDICT (no %s blocks in oldfork.json; a fault)" % ("ms" if ms else "tok/s")))
        if v and got is not None and ONE_DS_PRED.get(it["name"]):      # the keys of the prediction rows (PRED-NIGHT.jsonl): A = the mean of the A legs, eq = B against A in percent
            try:
                am = sum((float(b[0]) + float(b[3])) / 2.0 for b in v) / len(v)
                bm = sum((float(b[1]) + float(b[2])) / 2.0 for b in v) / len(v)
                ka, kb = ONE_DS_PRED[it["name"]]
                got[ka] = am
                if kb:
                    got[kb] = 100.0 * (bm / am - 1.0)
            except (TypeError, ValueError, ZeroDivisionError):
                pass
    return R


def one_state_row(lab, lg, want):
    """the STATE record of a lane leg: the route counts (the frozen interface strata_one_state_num of core/one_state.hpp)"""
    st = [json.loads(m) for m in ONE_STATE_RX.findall(lg["err_text"]) if m.startswith("{")]
    if not st:
        return dict(row="STATE %s" % lab, exit=5, verdict="NO VERDICT (no [one-core] STATE record; a fault, no default)")
    r = (st[-1].get("route") or {})
    cpu, link = r.get("cpu"), r.get("link")
    if cpu is None or link is None:
        return dict(row="STATE %s" % lab, exit=5, verdict="NO VERDICT (the STATE record has no route.cpu / route.link count; the form is [U] until WP2 ships it; a fault)")
    ok = (cpu > 0) if want == "cpu" else (cpu == 0 and link > 0)
    return dict(row="STATE %s" % lab, exit=0 if ok else 5, verdict="%s: route counts cpu %s, link %s (side route=%s)" % ("PASS" if ok else "NO VERDICT (the route did not act as asked; a fault)", cpu, link, want))


def one_calib_rows(out, M, S):
    R = []
    try:
        C = json.load(open(os.path.join(out, "calib.json"), encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [dict(row="calib.json", exit=5, verdict="NO VERDICT (no calib.json: %s; a fault)" % e)]
    P = C.get("probes") or {}
    for need in M.get("need") or []:
        k = need["key"]
        p = P.get(k)
        if not isinstance(p, dict) or p.get("value") is None or not p.get("record"):
            R.append(dict(row="PROBE %s" % k, exit=5, verdict="NO VERDICT (no value or no record name for the probe; no default value is written: rule of WP14)"))
        else:
            R.append(dict(row="PROBE %s" % k, exit=0, verdict="REPORT value %s from record %s" % (p["value"], p["record"])))
    V = C.get("verdicts") or {}
    for k in M.get("verdicts") or []:
        v = V.get(k)
        if v is None or v.get("word") not in ("YES", "NO") or not v.get("record"):
            R.append(dict(row="VERDICT %s" % k, exit=5, verdict="NO VERDICT (the probe records for the verdict are missing; not a default)"))
        else:
            R.append(dict(row="VERDICT %s" % k, exit=0, verdict="REPORT %s from record %s" % (v["word"], v["record"])))
    for b in M.get("bands") or []:      # E10 (d): the value of record and its band
        p = P.get(b["key"])
        if not isinstance(p, dict) or p.get("value") is None:
            R.append(dict(row="BAND %s" % b["key"], exit=5, verdict="NO VERDICT (no value to test)"))
            continue
        ok = b["lo"] <= p["value"] <= b["hi"]
        R.append(dict(row="BAND %s" % b["key"], exit=0 if ok else 4, verdict="%s: %s in [%s, %s] (%s)" % ("PASS" if ok else "NO DATA (out of band: the probe or the box state is not the PC of record; not a loss)", p["value"], b["lo"], b["hi"], b.get("src", "-"))))
    return R


def one_ds_rows(out, M, S):
    """the form of dsv41_one3_gate.sh (a): out/a.json (t1_legs.py), out/a.LAB.engine.log; (b) the sweeps out/SWEEP.rc, SWEEP.engine.log, SWEEP.steps.sha"""
    R = []
    a = os.path.join(out, "a")
    try:
        d = json.load(open(a + ".json", encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [dict(row="DS legs", exit=5, verdict="NO VERDICT (no a.json of t1_legs.py: %s; a fault)" % e)]
    legs = d.get("legs") or {}
    roles = M.get("ds_legs") or {}
    miss = sorted(set(roles) - set(legs))
    if d.get("rc") != 0:
        R.append(dict(row="DS legs rc", exit=5, verdict="NO VERDICT (t1_legs rc %s; a fault)" % d.get("rc")))
    if miss:
        R.append(dict(row="DS legs", exit=5, verdict="NO VERDICT (legs not run: %s; a fault)" % ", ".join(miss)))
        return R
    eq = [x for x in M.get("equal") or roles if x in roles]
    keys = {x: (legs.get(x) or {}).get("key") for x in eq}
    same = None not in keys.values() and len(set(keys.values())) == 1
    R.append(dict(row="IDENT ds", exit=0 if same else (5 if None in keys.values() else 1), verdict=("PASS one answer key %s on %d legs" % (next(iter(keys.values())), len(eq))) if same else
                  "%s answer keys %s" % ("NO VERDICT (missing)" if None in keys.values() else "FAIL differ:", keys)))
    ph = {h for x in ((d.get("verdicts") or {}).get("placement") or {}).values() for h in x}
    R.append(dict(row="PLACE ds", exit=0 if len(ph) == 1 else 1, verdict=("PASS one placement hash %s" % sorted(ph)[0][:16]) if len(ph) == 1 else "FAIL placement hashes %s" % sorted(ph)))
    cfg, opens = {}, {}
    for l in roles:
        t = one_text([os.path.join(out, "a.%s.engine.log" % l)])
        if not t:
            R.append(dict(row="DS log %s" % l, exit=5, verdict="NO VERDICT (no engine log; a fault)"))
            continue
        c = re.findall(r"ds4 config: build [^;]*; \d+ DS4_\* / STRATA_DS4_\* switches set:(.*)", t)
        cfg[l] = tuple(sorted(x for x in c[-1].split() if "/" not in x)) if c else None
        o = [r for r in one_recs(t, "[one-drafter] ") if r.get("tp") == "OPEN" and r.get("engine") == "ds4" and r.get("kind") == "lookup"]
        opens[l] = len(o)
    want_open = set(M.get("open_in") or [])
    bad = [l for l, n in opens.items() if (n != 1) == (l in want_open) or (l not in want_open and n != 0)]
    R.append(dict(row="OPEN ds", exit=0 if not bad and opens else 1, verdict=("PASS [one-drafter] OPEN in %s only (%s)" % (sorted(want_open), opens)) if not bad and opens else "FAIL OPEN counts %s (want 1 in %s, 0 elsewhere)" % (opens, sorted(want_open))))
    cs = {cfg[l] for l in cfg if l in set(M.get("same_config") or roles)}
    R.append(dict(row="CONFIG ds", exit=0 if len(cs) == 1 and None not in cs else 1, verdict="PASS one ds4 config on the legs" if len(cs) == 1 and None not in cs else "FAIL ds4 config sets differ or are missing"))
    sw = M.get("sweeps") or []
    shas = []
    for s in sw:
        try:
            rc = int(open(os.path.join(out, s + ".rc")).read().strip())
        except (OSError, ValueError):
            rc = None
        n = len([r for r in one_recs(one_text([os.path.join(out, s + ".engine.log")]), "[one-drafter] ") if r.get("tp") == "OPEN"])
        sha = one_text([os.path.join(out, s + ".steps.sha")]).strip()
        shas.append(sha)
        ok = rc == 0 and n == M.get("sweep_open", 3)
        R.append(dict(row="SWEEP %s" % s, exit=0 if ok else (5 if rc is None else 1), verdict=("PASS sweep exit 0, OPEN %d" % n) if ok else "%s sweep exit %s, OPEN %d (want 0 and %s)" % ("NO VERDICT" if rc is None else "FAIL", rc, n, M.get("sweep_open", 3))))
    if len(sw) >= 2:       # E12: two sweeps, one step log
        ok = all(shas) and len(set(shas)) == 1
        R.append(dict(row="STEPLOG ds", exit=0 if ok else (5 if not all(shas) else 1), verdict=("PASS the step log of %d sweeps has one sha %s" % (len(sw), shas[0][:16])) if ok else "%s step log shas %s" % ("NO VERDICT (a sha is missing)" if not all(shas) else "FAIL differ:", [x[:16] for x in shas])))
    return R


# ---------------------------------------------------------------- onelane2 (J6 v2): spill points, route cpu against route link
# 29 Nov 2026. ASD-STE100. Inserted into one_adapters.part.py before "def one_rows_for" by joblib-next\onelane2\mk_onelane2_merge.py.
# It holds no copy of a rule: the speed words (GAIN, NOLOSS PASS, LOSS, NO DATA) come from one_speed -> score_part (addendum 4). This block READS
# the records of the legs and PRINTS them next to the prediction. A record that the engine does not write is printed as RED with the file:line that
# must write it. Nothing is made up.
RED_LINK = ("RED link wait ms and tier-1 read bytes a step: no record (ink_trace.h:1457 of the parent engine copy "
            "batch98/desk/b98-chain/engine/src/inkling2/ says tier-1 body reads by the kernels are not counted; nearest record: T8 ms_pre + ms_coda)")
RED_ROUTE = ("RED route counts: [one-core] STATE has no route.cpu / route.link (STATE of core/one_state.hpp:146 prints the groups g only; "
             "one_route has no engine call, consolidate/INTEGRATION-REQUESTS.md:8)")


def one_ms_vals(d):
    """ms-legs.jsonl of an N leg (ink_ms.py leg) -> (vals, row): ms_per_token = 1000 / total_write_tps, read_ms = 1000 / total_read_tps, task_ms"""
    try:
        r = json.loads(one_text([os.path.join(d, "ms-legs.jsonl")]).strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None, None
    m = r.get("measure") or {}
    w, rd, t = m.get("total_write_tps"), m.get("total_read_tps"), m.get("task_s")
    if not all(isinstance(x, (int, float)) and x > 0 for x in (w, rd, t)):
        return None, r
    return {"ms_per_token": 1000.0 / w, "read_ms": 1000.0 / rd, "task_ms": t * 1000.0, "answers_sha16": m.get("answers_sha16"),
            "write_tps": w, "read_tps": rd, "task_s": t, "kv_dev": (r.get("split") or {}).get("kv_dev"), "kv_host": (r.get("split") or {}).get("kv_host")}, r


def one_spill_leg(lg, S):
    """the spill records of one leg: the T10 sums of p1_trace + the byte, T6 and T8 means of the write steps (write step = M <= write_m_max)"""
    m_max = int(p1_cfg(S, "write_m_max"))
    o = dict(n10=0, exp_host=0, exp_now=0, exp_t1=0, exp_t2=0, h2d=0, promo=0, act=0, d2h=0, ver=[], pre=[], coda=[], body=[], stage_mib=None, stage_calls=None)
    for p in lg.get("errs") or []:
        for l in one_text([p]).splitlines():
            if l.startswith("[ink-t1stage] ") and '"tp":"FREE"' in l:
                try:
                    j = json.loads(l[14:])
                    o["stage_mib"], o["stage_calls"] = j.get("copied_mib"), j.get("calls")
                except ValueError:
                    pass
            if not l.startswith("[ink-trace] "):
                continue
            try:
                j = json.loads(l[12:])
            except ValueError:
                continue
            tp = j.get("tp")
            if tp == "T10" and int(j.get("M") or 0) <= m_max:
                pl, pc = j.get("placement") or {}, j.get("pcie_bytes") or {}
                o["n10"] += 1
                o["exp_host"] = max(o["exp_host"], int(pl.get("exp_host") or 0))
                o["exp_now"] = max(o["exp_now"], int(pl.get("exp_host_t1") or 0) + int(pl.get("exp_host_t2") or 0))
                o["exp_t1"] = max(o["exp_t1"], int(pl.get("exp_host_t1") or 0))
                o["exp_t2"] = max(o["exp_t2"], int(pl.get("exp_host_t2") or 0))
                o["h2d"] += int(pc.get("expert_t2_stream_h2d") or 0)
                o["promo"] += int(pc.get("expert_promote_h2d") or 0)
                o["act"] += int(pc.get("expert_act") or 0)
                o["d2h"] += int(pc.get("expert_copyback_d2h") or 0)
            elif tp == "T6" and j.get("kind") == "tree" and isinstance(j.get("ms_verify"), (int, float)):
                o["ver"].append(float(j["ms_verify"]))
            elif tp == "T8" and int(j.get("M") or 0) <= m_max:
                for k, a in (("ms_pre", "pre"), ("ms_coda", "coda"), ("ms_body", "body")):
                    if isinstance(j.get(k), (int, float)) and j[k] >= 0:
                        o[a].append(float(j[k]))
    return o


def one_mean(v):
    return (sum(v) / len(v)) if v else None


def one_fmt(v, f="%.1f"):
    return "-" if v is None else f % v


def one_spill_side(labs, L, S):
    """one side (route link or route cpu) of a spill point: the sums over its legs -> (text, numbers)"""
    sl = [one_spill_leg(L[x], S) for x in labs]
    tr = [L[x]["tr"] for x in labs]
    n = sum(s["n10"] for s in sl)
    w = lambda k: sum(t["w"][k] for t in tr)
    cpu_ms = sum(t["w"]["cpu_ms"] for t in tr)
    d = dict(n=n, exp_load=max([s["exp_host"] for s in sl] + [0]), exp_host=max([s["exp_now"] for s in sl] + [0]), t1=w("t1"), t2h=w("t2_host"), uniq=w("t2_uniq"), cpu_ms=cpu_ms,
             h2d=sum(s["h2d"] for s in sl), act=sum(s["act"] for s in sl), ver=one_mean([x for s in sl for x in s["ver"]]),
             pre=one_mean([x for s in sl for x in s["pre"]]), coda=one_mean([x for s in sl for x in s["coda"]]), stage=[s["stage_mib"] for s in sl])
    pn = (lambda v: ("%.1f" % (v / n)) if n else "-")
    txt = "host experts now max %d (t1 %d, t2 %d; at load %d); a write step (%d T10): t1 picks %s, cpu picks %s (uniq %s), cpu.ms %s, stream h2d %s KiB, act %s KiB, T6 verify %s ms, T8 pre+coda %s ms; t1stage copied MiB %s" % (
        d["exp_host"], max([s["exp_t1"] for s in sl] + [0]), max([s["exp_t2"] for s in sl] + [0]), d["exp_load"], n, pn(d["t1"]), pn(d["t2h"]), pn(d["uniq"]), pn(cpu_ms),
        ("%.1f" % (d["h2d"] / 1024.0 / n)) if n else "-", ("%.1f" % (d["act"] / 1024.0 / n)) if n else "-", one_fmt(d["ver"]),
        one_fmt(None if d["pre"] is None or d["coda"] is None else d["pre"] + d["coda"]), ",".join("-" if x is None else "%.0f" % x for x in d["stage"]))
    return txt, d


def one_spill_rows(M, L, S, spd):
    """the SPILL (records) and PREDCPU (the prediction of Mo against the speed word) rows of each spill point of mode.json 'spill';
    returns (rows, got): got = keys for the prediction file (p1_pred_rows)"""
    R, got = [], {}
    for P in M.get("spill") or []:
        nm, A, B = P["name"], list(P["a"]), list(P["b"])
        miss = [x for x in A + B if L.get(x) is None or L[x].get("rc") is None]
        if miss:
            R.append(dict(row="SPILL %s" % nm, exit=5, verdict="NO VERDICT (legs missing or with no end record: %s; a fault)" % ", ".join(miss)))
            continue
        ta, da = one_spill_side(A, L, S)
        tb, db = one_spill_side(B, L, S)
        spill = max(da["exp_host"], db["exp_host"])
        got["exp_host_%s" % nm] = spill
        kv = [(L[x].get("vals") or {}).get("kv_host") for x in A + B]
        x, why = 0, ""
        if not P.get("control") and spill == 0:
            x, why = 4, " | NO DATA: no host expert in this point; the prediction is not tested here (not a loss)"
        elif P.get("control") and spill > 0:
            why = " | the control has %d host experts: a light spill, not a zero spill" % spill
        R.append(dict(row="SPILL %s" % nm, exit=x, verdict="REPORT route link [%s]: %s | route cpu [%s]: %s%s | %s | %s" % (",".join(A), ta, ",".join(B), tb, why, RED_LINK, RED_ROUTE)))
        if P.get("raw"):          # a pair of 2 legs (the control): no ABBA block, so no verdict word, no clock correction
            va, vb = (L[A[0]].get("vals") or {}).get("ms_per_token"), (L[B[0]].get("vals") or {}).get("ms_per_token")
            if va and vb:
                pct = 100.0 * (vb - va) / va
                got["raw_%s" % nm] = pct
                R.append(dict(row="PREDCPU %s" % nm, exit=0, verdict="REPORT (one pair, not an ABBA block: no verdict word): route cpu against route link RAW %+.2f %% write ms a token (%.3f against %.3f ms)" % (pct, vb, va)))
            else:
                R.append(dict(row="PREDCPU %s" % nm, exit=5, verdict="NO VERDICT (a leg of the pair has no ok measure record; a fault)"))
            continue
        for sn in P.get("speed") or []:
            o = spd.get(sn)
            if o is None or o.get("mean_eq") is None:
                R.append(dict(row="PREDCPU %s" % sn, exit=4 if o and o.get("exit") == 4 else 5, verdict="NO %s (no valid ABBA block; see the SPEED row)" % ("DATA" if o and o.get("exit") == 4 else "VERDICT")))
                continue
            w = str(o["verdict"])
            sup = "SUPPORTED (route cpu faster)" if w.startswith("GAIN") else ("CONTRARY (route cpu slower)" if w.startswith("LOSS") else ("NOT SUPPORTED (no gain; route cpu is not slower)" if w.startswith("NOLOSS") else "NO DATA"))
            R.append(dict(row="PREDCPU %s" % sn, exit=4 if sup == "NO DATA" else 0,
                          verdict="%s: the speed word is %s; route cpu removed %.2f %% of the route link time (EQ %+.2f %%); the share of the write step on tier-1 reads in the 64K trace was 40 %% (batch34/KT64-SPLIT.md:106); %d host experts" % (
                              sup, w.split(" ")[0] + (" PASS" if w.startswith("NOLOSS") else ""), -o["mean_eq"], o["mean_eq"], spill)))
    return R, got


# ---------------------------------------------------------------- JLN 29 Nov 2026 (night plan A4, A5): lever legs of J4+, the family one-ds-spill
# 29 Nov 2026. ASD-STE100. This block holds no rule of its own: the ABBA words come from one_speed (addendum 4), the DeepSeek bar from one_oldfork_bar (rule file key oldfork).
# A pair of 2 legs is a REPORT with no verdict word (the form of the control row of onelane2); the identity group of the same legs gives the FAIL.
def one_lever_val(lg, met):
    v = (lg.get("vals") or {}) if lg else {}
    if met == "task":
        return v.get("task_ms") or (one_leg_task_ms(lg) if lg else None)
    return v.get("ms_per_token")


def one_env_clk(lg):
    """busy rows of the env.gpu files of a leg folder: mean SM clock, mean memory clock, mean and max temperature (columns: time, power, ?, SM MHz, memory MHz, temperature C, util %, bits)"""
    d = lg.get("dir") if lg else None
    fl = sorted(glob.glob(os.path.join(d, "*.env.gpu"))) if d else []
    sm, mem, tp = [], [], []
    for fn in fl:
        try:
            for l in open(fn, encoding="utf-8", errors="replace"):
                p = [x.strip() for x in l.split(",")]
                try:
                    if len(p) >= 8 and float(p[6].split()[0]) >= 50.0:
                        sm.append(float(p[3].split()[0])); mem.append(float(p[4].split()[0])); tp.append(float(p[5].split()[0]))
                except (ValueError, IndexError):
                    continue
        except OSError:
            pass
    if not sm:
        return None
    return dict(sm=sum(sm) / len(sm), mem=sum(mem) / len(mem), t_mean=sum(tp) / len(tp), t_max=max(tp), n=len(sm))


def one_clk_row(lv, L):
    """row CLKOFF clocks: the busy SM and memory clock and the temperature of the A legs (offset 0) against the B legs (the chosen offset); a record, no verdict word"""
    labs = lv["labs"]
    nm = lv["name"]
    a = [one_env_clk(L.get(x)) for x in (labs[0], labs[3])]
    b = [one_env_clk(L.get(x)) for x in (labs[1], labs[2])]
    if not all(a) or not all(b):
        return dict(row="%s clocks" % nm, exit=4, verdict="NO DATA (a leg has no busy env.gpu row: the busy clock and the temperature are not read; not a loss)")
    f = lambda v, k: sum(x[k] for x in v) / len(v)
    return dict(row="%s clocks" % nm, exit=0, verdict="REPORT busy SM clock A %.0f MHz, B %.0f MHz (%+.2f %%); busy memory clock A %.0f, B %.0f MHz; temperature mean A %.1f, B %.1f C, max A %.0f, B %.0f C (%d + %d busy rows)" % (
        f(a, "sm"), f(b, "sm"), 100.0 * (f(b, "sm") / f(a, "sm") - 1.0), f(a, "mem"), f(b, "mem"), f(a, "t_mean"), f(b, "t_mean"), max(x["t_max"] for x in a), max(x["t_max"] for x in b), sum(x["n"] for x in a), sum(x["n"] for x in b)))


ONE_T14_RX = re.compile(r"\[ink-t14\] (\{.*?\})")


def one_t14_rows(M, L):
    """row T14 (GAP-PXCW, J6-LEG.PXCW.txt): r = sum rep1 / sum t1_uniq over the [ink-t14] lines of the trace leg; PXC-W opens only if r >= 0.2 (PXC-NOTES.md section 4)"""
    R = []
    for lab in M.get("t14") or []:
        lg = L.get(lab)
        if lg is None:
            R.append(dict(row="T14 %s" % lab, exit=4, verdict="NO DATA (the trace leg did not run: the product binary has no STRATA_ONE_T14 key, see the job row; not a loss)"))
            continue
        t1 = r1 = r4 = r16 = n = 0
        for m in ONE_T14_RX.findall(lg.get("err_text") or ""):
            try:
                d = json.loads(m)
                t1 += int(d.get("t1_uniq", 0)); r1 += int(d.get("rep1", 0)); r4 += int(d.get("rep4", 0)); r16 += int(d.get("rep16", 0)); n += 1
            except (ValueError, TypeError):
                continue
        if not n:
            R.append(dict(row="T14 %s" % lab, exit=5, verdict="NO VERDICT (no [ink-t14] line in the leg: the switch did not arrive or no expert is off the card; read the placement STATE line, do not guess r)"))
        elif t1 == 0:
            R.append(dict(row="T14 %s" % lab, exit=0, verdict="REPORT %d lines, t1_uniq 0: no expert was tier 1 at the T10 points; PXC-W has no target (close the lever)" % n))
        else:
            r = r1 / float(t1)
            R.append(dict(row="T14 %s" % lab, exit=0, verdict="REPORT %d lines, t1_uniq %d: r = %.3f (rep4 %.3f, rep16 %.3f); %s" % (
                n, t1, r, r4 / float(t1), r16 / float(t1), "PXC-W OPENS (r >= 0.2)" if r >= 0.2 else "PXC-W CLOSES for the write (r < 0.2, the static cold order is better than any cache)")))
    return R


ONE_BOUND_OK = ("t_link", "r_link", "t_card", "o_cpu", "r_cpu", "t_row", "disk")


def one_bound_rates(R, i0, nm, bound):
    """architect ruling 72 (30 Nov 02:51): a DeepSeek PAIR_LANE row with BOUND rates (the STATE group pair_lane has the field bound=t_row,t_link) is a valid verdict only in one direction:
    answers-equal = always valid (the row 'answer' is not changed); GAIN or NOLOSS = valid, with the mark BOUND-RATES; LOSS, SCREEN-EQ or no gain = NOT a verdict: the word NOVERDICT-RATES (exit 4: rerun when the rates are measured)"""
    for i in range(i0, len(R)):
        r = R[i]
        rw = r["row"]
        if not rw.startswith("LEVER ds %s" % nm) or rw.endswith(" answer") or "STATE pair_lane" in rw or r["exit"] not in (0, 1):
            continue
        v = r["verdict"]
        if v.startswith(("GAIN", "SCREEN-GAIN")) or (v.startswith("NOLOSS PASS") and "no gain from the new lever" not in v):
            r["verdict"] = "BOUND-RATES (%s): %s" % (",".join(bound), v)
        elif v.startswith(("LOSS", "SCREEN-LOSS", "SCREEN-EQ", "NOLOSS PASS")):
            r["exit"] = 4
            r["verdict"] = "NOVERDICT-RATES (%s are bound, not measured): no verdict; rerun when the rates are measured. The word of the bound row was: %s" % (",".join(bound), v)


def one_ds_lever_rows(out, M, S, got):
    """lever slots of the DeepSeek gate (JLN2): M['ds_lever'] = [{name, key, leg, kind sweep|ctx, ident equal|report, parse | ctx}]; rows LEVER ds NAME: the answer (leg against s1) and the speed (v1 ABBA sweep or the 111K read pair)"""
    R = []
    try:
        legs = json.load(open(os.path.join(out, "a.json"), encoding="utf-8")).get("legs") or {}
    except (OSError, ValueError):
        legs = {}
    bmap = []
    for lv in M.get("ds_lever") or []:
        nm = lv["name"]
        i0 = len(R)
        bases = lv.get("bases") or [lv.get("base") or "s1"]
        base = (legs.get(bases[0]) or {}).get("key")
        k = (legs.get(lv["leg"]) or {}).get("key")
        vt = one_text([os.path.join(out, "a.%s.engine.log" % lv["leg"])])
        if "[one-rs]" in vt and "no 7 valid rates" in vt:      # READSPLIT with no pair rates ran the parent: the lever did not act (framework step 11), not a result
            R.append(dict(row="LEVER ds %s VOID" % nm, exit=4, verdict="VOID: the leg log has the [one-rs] no-rates line (STRATA_ONE_PAIR_LANE has no 7 valid rates): the lever did not act; not a loss, not a gain"))
            continue
        if k is None:
            R.append(dict(row="LEVER ds %s answer" % nm, exit=4, verdict="NO DATA (no answer key of leg %s: the lever is not in the binary or the leg did not run, see the job row; not a loss)" % lv["leg"]))
        elif base is None:
            R.append(dict(row="LEVER ds %s answer" % nm, exit=5, verdict="NO VERDICT (the reference leg s1 has no answer key; a fault)"))
        elif lv.get("ident") == "report":
            R.append(dict(row="LEVER ds %s answer" % nm, exit=0, verdict="REPORT answer key %s against s1 %s: %s" % (k, base, "equal (class A on this task)" if k == base else "differ (class B or C: an answer row, not a failure)")))
        else:
            R.append(dict(row="LEVER ds %s answer" % nm, exit=0 if k == base else 1, verdict=("PASS equal to s1 (%s)" % k) if k == base else "FAIL answers differ from s1: %s against %s (class A gate)" % (k, base)))
        if lv.get("pairlane"):      # section 15 (a): a leg that uses the pair row prints a STATE line with the 7 rates and source=profile; no such line = the rates did not come from the profile (VOID)
            # THE FORM (joblib/STATE-PAIRLANE.txt): one line [one-core] STATE {"v":1,"tp":"STATE","n":N,"bad":0,"dropped":0,"g":{"pair_lane":{"rates":"t_link,r_link,t_card,o_cpu,r_cpu,t_row,disk","source":"profile"}}}
            # the group pair_lane of the STATE record of one_core (the form of wp2 one_state.hpp:222): "rates" = 7 numbers, comma, no spaces; "source" = profile (the pair profile) or env (an OS variable: VOID)
            nums, okst, bound = [], False, []
            for m in ONE_STATE_RX.findall(vt):
                try:
                    g = (json.loads(m).get("g") or {}).get("pair_lane")
                except ValueError:
                    continue
                if isinstance(g, dict) and g.get("source") == "profile" and re.fullmatch(r"[0-9eE+.-]+(,[0-9eE+.-]+){6}", str(g.get("rates", ""))):
                    nums, okst = [g["rates"]], True
                    bound = [x for x in str(g.get("bound", "")).split(",") if x in ONE_BOUND_OK]      # ruling 72: the rates that are bound (an upper bound, not a measure)
            R.append(dict(row="LEVER ds %s STATE pair_lane" % nm, exit=0 if okst else 4,
                          verdict=("PASS the STATE line has the 7 rates %s and source=profile%s" % (nums[0], (" and bound=" + ",".join(bound)) if bound else "")) if okst else "VOID: no [one-core] STATE line with the group pair_lane {rates = 7 numbers, source = profile} in the leg log (the rates did not come from the pair profile; the form is in joblib/STATE-PAIRLANE.txt)"))
            if not okst:
                continue
            if bound:
                bmap.append((i0, nm, bound))
        if lv.get("kind") == "t1":      # an off-switch group (B15): the plain-step median of the leg against the reference leg; a record, a speed word needs the v1 ABBA sweep
            fm = lambda xs: [m for m in (one_plain_ms(os.path.join(out, "a.%s.steps.csv" % x)) for x in xs) if m]
            gm, bm_ = fm([lv["leg"]] + ([lv["rep"]] if lv.get("rep") else [])), fm(bases)
            mg = sum(gm) / len(gm) if gm else None
            mb = sum(bm_) / len(bm_) if bm_ else None
            if k is None:
                R.append(dict(row="LEVER ds %s effect" % nm, exit=4, verdict="NO DATA (the leg did not run, see the job row; not a loss)"))
            elif mg and mb:
                pct = 100.0 * (mg / mb - 1.0)
                bar = one_oldfork_bar("ds", 1)
                drift = 100.0 * (max(bm_) / min(bm_) - 1.0) if len(bm_) > 1 else 0.0
                if drift >= bar:      # the drift gate (architect 00:50): the reference legs of the shared form differ by the bar or more: the screen has no valid reference
                    R.append(dict(row="LEVER ds %s effect" % nm, exit=4, verdict="SCREEN-VOID: the reference legs %s differ by %.2f %% (drift gate: the bar is %.2f %%): no screen word; run one full ABBA block" % ("+".join(bases), drift, bar)))
                    continue
                got["lever_ds_%s_eq_pct" % lv["key"]] = pct
                word = "SCREEN-EQ" if abs(pct) < bar else ("SCREEN-GAIN" if pct < 0 else "SCREEN-LOSS")
                R.append(dict(row="LEVER ds %s effect" % nm, exit=0, verdict="%s: plain-step median %.2f ms (%d leg(s)) against %.2f ms (%s, %d leg(s)): %+.2f %% (bar %.2f %%, reference drift %.2f %%). A SCREEN row is never ADOPT or LOST%s" % (
                    word, mg, len(gm), mb, "+".join(bases), len(bm_), pct, bar, drift, "; NEXT: queue ONE full ABBA block of this lever (a v1 sweep, LEV_DS_SWEEP=1), the exit gates stay full ABBA" if word != "SCREEN-EQ" else "")))
            else:
                R.append(dict(row="LEVER ds %s effect" % nm, exit=4, verdict="NO DATA (no plain-step median in the step logs of %s or %s)" % (lv["leg"], "+".join(bases))))
        if lv.get("parse"):
            try:
                bl = json.load(open(os.path.join(out, lv["parse"]), encoding="utf-8")).get("tps") or []
            except (OSError, ValueError):
                bl = []
            if bl:
                r = one_oldfork_judge("ds %s (dsv41-v1 split)" % nm, bl, "ds", True, False)
                r["row"] = r["row"].replace("OLDFORK ", "LEVER ")
                R.append(r)
                am = sum((b[0] + b[3]) / 2.0 for b in bl) / len(bl)
                bm = sum((b[1] + b[2]) / 2.0 for b in bl) / len(bl)
                got["lever_ds_%s_eq_pct" % lv["key"]] = 100.0 * (bm / am - 1.0)
            else:
                R.append(dict(row="LEVER ds %s speed" % nm, exit=4 if k is None else 5, verdict="NO DATA (no sweep: the lever did not run, see the job row; not a loss)" if k is None else "NO VERDICT (no ABBA block in %s; a fault)" % lv["parse"]))
        elif lv.get("ctx"):
            c = []
            for f in lv.get("ctx") or []:
                try:
                    c.append(json.load(open(os.path.join(out, f), encoding="utf-8")))
                except (OSError, ValueError):
                    c.append(None)
            if len(c) == 2 and all(c) and all(x.get("read_tps") for x in c):
                pct = 100.0 * (c[1]["read_tps"] / c[0]["read_tps"] - 1.0)
                got["lever_ds_%s_eq_pct" % lv["key"]] = pct
                R.append(dict(row="LEVER ds %s read 111K" % nm, exit=0, verdict="REPORT read %.1f -> %.1f tok/s %+.2f %% (one leg a side: no verdict word); answer %s -> %s tok/s" % (c[0]["read_tps"], c[1]["read_tps"], pct, c[0].get("answer_tps"), c[1].get("answer_tps"))))
            else:
                R.append(dict(row="LEVER ds %s read 111K" % nm, exit=4 if k is None else 5, verdict="NO DATA (no 111K read pair: the lever did not run, see the job row; not a loss)" if k is None else "NO VERDICT (a 111K leg has no read rate; a fault)"))
    for i0, nm, bound in bmap:
        one_bound_rates(R, i0, nm, bound)
    return R


def one_lever_rows(M, L, S, fans, got):
    """M['lever'] = [{name, key, labs, abba, metric}]: lever legs lv-* (A = v17, B = A + the lever switch)"""
    R = []
    for lv in M.get("lever") or []:
        nm, labs = lv["name"], lv["labs"]
        miss = [x for x in labs if L.get(x) is None]
        if miss and lv.get("nodata_if_missing"):      # a PC-state lever (CLKOFF): the leg did not run because the card state was not the wanted one: NO DATA, not a loss (the job row says which state)
            R.append(dict(row="LEVER %s" % nm, exit=4, verdict="NO DATA (legs not run: %s; the card state was not the wanted one at the phase, see the job rows clkoff; not a loss)" % ", ".join(miss)))
            continue
        if miss:
            R.append(dict(row="LEVER %s" % nm, exit=5, verdict="NO VERDICT (legs missing: %s; a fault)" % ", ".join(miss)))
            continue
        if lv.get("tier2"):      # tier 2: one B leg against the mean of the two shared A legs; the bar is the pair bar of one A and one B leg (variance of B + mean of 2 A = 1.5 x one leg)
            va = [one_lever_val(L[labs[0]], lv.get("metric")), one_lever_val(L[labs[2]], lv.get("metric"))]
            vb = one_lever_val(L[labs[1]], lv.get("metric"))
            if not vb or not all(va):
                R.append(dict(row="LEVER %s" % nm, exit=5, verdict="NO VERDICT (a leg of the tier-2 form has no %s value; a fault)" % lv.get("metric")))
                continue
            vam = sum(va) / 2.0
            pct = 100.0 * (vb / vam - 1.0)
            bar = one_oldfork_bar("ink", 1) * math.sqrt(1.5)
            spread = 100.0 * abs(va[1] / va[0] - 1.0)
            ca, cb = one_env_clk(L.get(labs[0])), one_env_clk(L.get(labs[2]))
            if ca and cb and 100.0 * abs(cb["sm"] / ca["sm"] - 1.0) > ONE_DATA["a_clock_pct"]:      # way 2 rule 3: the clock state of the two A legs must be equal (the limit is data)
                R.append(dict(row="LEVER %s" % nm, exit=4, verdict="SCREEN-VOID: the busy SM clocks of the two shared A legs are %.0f and %.0f MHz (%.2f %% apart, limit %.1f %%): VOID for every view of the block; run one full ABBA block" % (
                    ca["sm"], cb["sm"], 100.0 * abs(cb["sm"] / ca["sm"] - 1.0), ONE_DATA["a_clock_pct"])))
                continue
            if spread >= bar:      # the drift gate (architect 00:50): the two shared A legs differ by the bar or more: no screen word
                R.append(dict(row="LEVER %s" % nm, exit=4, verdict="SCREEN-VOID: the shared A legs differ by %.2f %% (drift gate: the bar is %.2f %%): no screen word; run one full ABBA block" % (spread, bar)))
                continue
            got["lever_%s_eq_pct" % lv["key"]] = pct
            w = "SCREEN-LOSS" if pct >= bar else ("SCREEN-GAIN" if pct <= -bar else "SCREEN-EQ")
            R.append(dict(row="LEVER %s" % nm, exit=0, verdict="%s (a screen row: one B leg between 2 shared A legs; never ADOPT or LOST): B against the mean of A %+.2f %% %s (%.3f against %.3f and %.3f; bar %.2f %% = ink 1-block bar x sqrt 1.5; A spread %.2f %%)%s" % (
                w, pct, lv.get("metric"), vb, va[0], va[1], bar, spread, "; NEXT: queue ONE full ABBA block of this lever, the exit gates stay full ABBA" if w != "SCREEN-EQ" else "")))
            continue
        if lv.get("abba"):
            if lv.get("screen"):      # way 2 (architect 00:50): a view of the shared block A X Y Y X A; the clock of the two A legs first (job rule 3)
                ca, cb = one_env_clk(L.get(labs[0])), one_env_clk(L.get(labs[3]))
                if ca and cb and 100.0 * abs(cb["sm"] / ca["sm"] - 1.0) > ONE_DATA["a_clock_pct"]:
                    R.append(dict(row="LEVER %s" % nm, exit=4, verdict="SCREEN-VOID: the busy SM clocks of the two A legs are %.0f and %.0f MHz (%.2f %% apart, limit %.1f %%): VOID for both views of the block; run one full ABBA block" % (
                        ca["sm"], cb["sm"], 100.0 * abs(cb["sm"] / ca["sm"] - 1.0), ONE_DATA["a_clock_pct"])))
                    continue
            sr, o = one_speed(L, S, fans, dict(name="LEVER " + nm, labs=labs, kind="write8", decides=False))
            r = sr[0]
            r["row"] = r["row"].replace("SPEED LEVER ", "LEVER ")
            if lv.get("screen") and o and o.get("mean_eq") is not None:      # the words of a screen row; never ADOPT or LOST; a gain or a loss gets one full ABBA block
                vd = o["verdict"]
                w = "SCREEN-GAIN" if vd.startswith("GAIN") else ("SCREEN-LOSS" if vd.startswith("LOSS") else ("SCREEN-EQ" if vd.startswith("NOLOSS") else "SCREEN-VOID"))
                r["verdict"] = "%s (a view of the shared block A X Y Y X A; never ADOPT or LOST; scorer word %s)%s | %s" % (
                    w, vd.split(" |")[0].split(":")[0], "; NEXT: queue ONE full ABBA block of this lever (mode abba, tool screen_next.py), the exit gates stay full ABBA" if w in ("SCREEN-GAIN", "SCREEN-LOSS") else "", r["verdict"].split(" | ", 1)[-1])
                if w == "SCREEN-VOID":
                    r["exit"] = 4
            R.append(r)
            if o and o.get("mean_eq") is not None:
                got["lever_%s_eq_pct" % lv["key"]] = o["mean_eq"]
            if lv.get("clk"):
                R.append(one_clk_row(lv, L))
            continue
        va, vb = one_lever_val(L[labs[0]], lv.get("metric")), one_lever_val(L[labs[1]], lv.get("metric"))
        if not va or not vb:
            R.append(dict(row="LEVER %s" % nm, exit=5, verdict="NO VERDICT (a leg of the pair has no %s value; a fault)" % lv.get("metric")))
            continue
        pct = 100.0 * (vb / va - 1.0)
        bar = one_oldfork_bar("ink", 1) * math.sqrt(2.0)
        got["lever_%s_eq_pct" % lv["key"]] = pct
        w = "LEVER LOSS" if pct >= bar else ("LEVER GAIN" if pct <= -bar else "LEVER EQUAL (inside the bar)")
        R.append(dict(row="LEVER %s" % nm, exit=0, verdict="REPORT (one pair, not an ABBA block: no verdict word of the scorer): %s: B against A %+.2f %% %s (%.3f against %.3f; bar %.2f %% = ink 1-block bar x sqrt 2)" % (
            w, pct, lv.get("metric"), vb, va, bar)))
    return R


def one_plain_ms(path):
    """the median of the plain-step ms of one step log (the form of dss_parse.plain_median: kind plain, column ms); None under 50 rows"""
    import statistics
    ms, n = [], 0
    try:
        fh = open(path, errors="replace")
    except OSError:
        return None
    with fh:
        for l in fh:
            if l[:1] == "#" or not l.strip():
                continue
            q = l.strip().split(",")
            try:
                v = float(q[8])
            except (ValueError, IndexError):
                continue
            n += 1
            if q[3] == "plain":
                ms.append(v)
    return statistics.median(ms) if ms and n >= 50 else None


def one_spill_ds_rows(out, M, S, got):
    """family one-ds-spill (T3, merge proof B; FABLE-MODEL-OPTIMIZE.md): rules 1 coverage, 2 identity, 3 repeat, 4 robust; 5 effect rows (a speed word is a verdict after E12 only)"""
    R = one_ds_rows(out, M, S)
    try:
        d = json.load(open(os.path.join(out, "a.json"), encoding="utf-8"))
        keys = {x: (v or {}).get("key") for x, v in (d.get("legs") or {}).items()}
    except (OSError, ValueError):
        keys = {}
    for a, b in M.get("repeat") or []:
        ok = keys.get(a) is not None and keys.get(a) == keys.get(b)
        R.append(dict(row="REPEAT ds %s/%s" % (a, b), exit=0 if ok else (5 if keys.get(a) is None or keys.get(b) is None else 1), verdict="PASS one answer key %s" % keys.get(a) if ok else "%s keys %s / %s" % ("NO VERDICT (missing)" if keys.get(a) is None or keys.get(b) is None else "FAIL differ:", keys.get(a), keys.get(b))))
    for a, b in M.get("pairs") or []:
        ok = keys.get(a) is not None and keys.get(a) == keys.get(b)
        R.append(dict(row="IDENT v11 %s/%s" % (a, b), exit=0 if ok else (5 if keys.get(a) is None or keys.get(b) is None else 1), verdict="PASS B equals A (class A by design)" if ok else "FAIL or NO VERDICT: keys %s / %s" % (keys.get(a), keys.get(b))))
    med = {}
    for lab in ("a1", "a2", "b1", "b2", "m1", "m2"):
        med[lab] = one_plain_ms(os.path.join(out, "a.%s.steps.csv" % lab))
    for mb in M.get("members") or []:      # rule 1: the member is in the STATE record of its leg, via=one; rule 5: effect against the mean of a1, a2
        t = one_text([os.path.join(out, "a.%s.engine.log" % mb["leg"])])
        st = [json.loads(m) for m in ONE_STATE_RX.findall(t) if m.startswith("{")]
        g = (st[-1].get(mb["group"]) if st else None)
        if not st or not isinstance(g, dict):
            R.append(dict(row="COVER %s" % mb["name"], exit=5, verdict="NO VERDICT (no [one-core] STATE record with the group %s in leg %s; the DeepSeek STATE form is [U]; a fault)" % (mb["group"], mb["leg"])))
        else:
            via = g.get("via")
            R.append(dict(row="COVER %s" % mb["name"], exit=0 if via in (None, "one") else 1, verdict="%s: STATE group %s %s" % ("PASS" if via in (None, "one") else "FAIL (via is not one)", mb["group"], g)))
        am = [med[x] for x in ("a1", "a2") if med.get(x)]
        if am and med.get(mb["leg"]):
            pct = 100.0 * (med[mb["leg"]] / (sum(am) / len(am)) - 1.0)
            bar = one_oldfork_bar("ds", 2)
            got.setdefault("spill_EFFECT_each_member_pct", pct)
            R.append(dict(row="EFFECT %s" % mb["name"], exit=0, verdict="%s: plain-step median %.2f ms against %.2f ms (A mean of a1, a2): %+.2f %% (bar %.2f %%, ds 2 legs; a speed word is a verdict after E12)" % (
                "RECORD ONLY" if abs(pct) < bar else ("EFFECT faster" if pct < 0 else "EFFECT slower"), med[mb["leg"]], sum(am) / len(am), pct, bar)))
        else:
            R.append(dict(row="EFFECT %s" % mb["name"], exit=4, verdict="NO DATA (no plain-step median in the step logs a.%s.steps.csv, a.a1 or a.a2: %s)" % (mb["leg"], {k: v for k, v in med.items()})))
    # rule 4: robust: no guard stop; the MemAvailable minimum is a record of the job form [U: no sampler in this form yet]
    stops = one_text([os.path.join(out, "engine-stops.txt")])
    bad = [l for l in stops.splitlines() if re.search(r"guard|KILL|oom", l, re.I)]
    R.append(dict(row="ROBUST ds", exit=1 if bad or os.path.exists(os.path.join(out, "guard.log")) else 0, verdict=("FAIL a guard stop or a kill: %s" % (bad[:2] or "guard.log")) if bad or os.path.exists(os.path.join(out, "guard.log")) else
                  "PASS no guard stop and no kill in engine-stops.txt (REPORT: the MemAvailable minimum and the pin ledger are not recorded by this job form)"))
    # the v1 block: v11 (B) against v10 (A), ABBA, tok/s: B against A not LOSS (adoption rule); the ref leg is printed
    try:
        pj = json.load(open(os.path.join(out, M.get("v1_parse", "spillv1.parse.json")), encoding="utf-8"))
        bl = pj.get("tps") or []
    except (OSError, ValueError):
        pj, bl = None, []
    if bl:
        r = one_oldfork_judge("v11 against v10 (dsv41-v1 split)", bl, "ds", True, False)
        r["row"] = r["row"].replace("OLDFORK ", "SPILL ")
        R.append(r)
        am = sum((b[0] + b[3]) / 2.0 for b in bl) / len(bl)
        bm = sum((b[1] + b[2]) / 2.0 for b in bl) / len(bl)
        got["v11_vs_v10_eq_pct"] = 100.0 * (bm / am - 1.0)
        rf = [l.get("tps") for l in (pj.get("legs") or []) if l.get("side") == 2 and l.get("tps")]
        R.append(dict(row="SPILL ref leg", exit=0, verdict="REPORT the reference leg (lanev50, set v9) %s tok/s against v10 A mean %.2f" % (rf or "-", am)))
    else:
        R.append(dict(row="SPILL v11 against v10", exit=5, verdict="NO VERDICT (no ABBA block in %s; a fault)" % M.get("v1_parse")))
    c = []
    for f in M.get("ctx") or []:
        try:
            c.append(json.load(open(os.path.join(out, f), encoding="utf-8")))
        except (OSError, ValueError):
            c.append(None)
    if len(c) == 2 and all(c) and all(x.get("read_tps") for x in c):
        R.append(dict(row="SPILL ctx111k", exit=0, verdict="REPORT read %.1f (v10) -> %.1f (v11 + KV record) tok/s %+.2f %%; answer %s -> %s tok/s (one leg a side: no verdict word)" % (
            c[0]["read_tps"], c[1]["read_tps"], 100.0 * (c[1]["read_tps"] / c[0]["read_tps"] - 1.0), c[0].get("answer_tps"), c[1].get("answer_tps"))))
    else:
        R.append(dict(row="SPILL ctx111k", exit=5, verdict="NO VERDICT (a 111K leg has no read rate; a fault)"))
    ss = []
    for f in M.get("sess") or []:
        try:
            ss.append(json.load(open(os.path.join(out, f), encoding="utf-8")).get("tps"))
        except (OSError, ValueError):
            ss.append(None)
    if all(ss) and len(ss) == 3:
        got["two_session_total_gain_pct"] = 100.0 * ((ss[1] + ss[2]) / 2.0 / ss[0] - 1.0)
        R.append(dict(row="SPILL sessions", exit=0, verdict="REPORT 2 sessions: A %.2f, B1 %.2f, B2 %.2f tok/s: B against A %+.2f %%" % (ss[0], ss[1], ss[2], got["two_session_total_gain_pct"])))
    else:
        R.append(dict(row="SPILL sessions", exit=4, verdict="NO DATA (the 2-session block did not run or gave no tok/s: DS_SESS_CMD is a box input [U]; not a loss)"))
    return R


# ---------------------------------------------------------------- family one-swap (HS-KIT of HOTSWAP-DESIGN-F2-15dec.md section 6.1; 15 Dec 2026)
# The hot swap job (one/one_swap_job.sh and one/one_swap_driver.py) writes OUT/swap/: plan.json (a copy of its data file), steps.jsonl (one record for each step),
# pc.json (the PC rows that the plan names), engine.err (the log of the engine) and engine.json (how the engine ended). This adapter holds the READING of these records.
# It holds no number and no name of a family: the bars are the data of the plan (bars). They are counted in chunks of the granule of the card VMM (HOTSWAP-F2-AMEND-15dec.md B5):
# the engine writes the free VRAM at boot (vram_free_boot_mib) and the granule (vmm_gran_b, strata::core::vmm_granularity()) in the group "swap" of the "[one-core] STATE" line
# (core/one_state.hpp:264-296, every value a string): one line for each model swap, in the order of the swaps. A PC row (bars.gran_row) is the fallback of the granule only,
# when the record says 0. The adapter reads no other PC row: the PC row of the size of a CPU huge page is not a granule of the card.
ONE_SWAP_MIB = 1048576.0      # bytes in one MiB (the unit of vmm_gran_b)


def one_swap_gran(v, B, prow):
    """-> (the granule of the card VMM in MiB or None, where it came from, why not). The STATE record first; the PC row of the plan only when the record says 0. No default value"""
    if v["vmm_gran_b"] > 0:
        return v["vmm_gran_b"] / ONE_SWAP_MIB, "STATE vmm_gran_b", ""
    r = prow.get(B["gran_row"]) or {}
    if isinstance(r.get("value"), (int, float)) and r["value"] > 0 and r.get("unit") == "MiB":
        return float(r["value"]), "PC row " + B["gran_row"], ""
    return None, "", "vmm_gran_b is 0 and the PC file has no row %s with a number over 0 in MiB (OWED: %s)" % (B["gran_row"], B["gran_owed"])


def one_swap_json(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return None


def one_swap_boot_file(plan):
    """the file key of the boot model: engine.boot_file if given, else the {file:NAME} reference in engine.args"""
    bf = (plan.get("engine") or {}).get("boot_file")
    if bf:
        return bf
    for a in (plan.get("engine") or {}).get("args") or []:
        m = re.search(r"\{file:([^}]+)\}", str(a))
        if m and m.group(1) in (plan.get("files") or {}):
            return m.group(1)
    return None


def one_swap_list(plan):
    """the swaps of the plan in order: (step id, spec, True when the spec is the step itself); the swap_during of a request follows its request"""
    out = []
    for s in plan["steps"]:
        if s["op"] in ("swap_model", "swap_drafter"):
            out.append((s["id"], s, True))
        if s.get("swap_during"):
            out.append((s["id"], s["swap_during"], False))
    return out


def one_swap_state(text, plan):
    """-> (the list of the swap records as {key: float}, why) from the STATE lines of the engine log; why is "" when every record has every key of the plan"""
    recs = []
    for m in ONE_STATE_RX.findall(text):
        try:
            g = (json.loads(m).get("g") or {}).get(plan["state"]["group"])
        except ValueError:
            continue
        if isinstance(g, dict):
            recs.append(g)
    out = []
    for k, g in enumerate(recs):
        v = {}
        for key in plan["state"]["keys"]:
            try:
                v[key] = float(g[key])
            except (KeyError, TypeError, ValueError):
                return recs, "the STATE record %d of the group %s has no number for the key %s (no default value is written)" % (k + 1, plan["state"]["group"], key)
        out.append(v)
    return out, ""


def one_drafter_swap_free(text):
    """-> list of vram_free_after_mib floats from [ink-swap] SWAP kind=drafter records (or paired T9 reset fallback) in swap/engine.err."""
    vals = []
    last_t9 = None
    pending_cmd = False
    for raw in (text or "").splitlines():
        s = raw.strip()
        if s.startswith("[ink-trace] "):
            try:
                j = json.loads(s[12:])
            except ValueError:
                continue
            if j.get("tp") == "T9" and j.get("ev") == "reset":
                try:
                    vf = float(j["vfree_mib"])
                except (KeyError, TypeError, ValueError):
                    continue
                if vf >= 0:
                    if pending_cmd:
                        vals.append(vf)
                        pending_cmd = False
                    else:
                        last_t9 = vf
        elif s.startswith("[ink-swap] "):
            try:
                j = json.loads(s[11:])
            except ValueError:
                continue
            if j.get("tp") == "SWAP" and j.get("kind") == "drafter" and j.get("ok") == 1:
                pending_cmd = False
                try:
                    vf = float(j["vram_free_after_mib"])
                except (KeyError, TypeError, ValueError):
                    vf = -1.0
                if vf >= 0:
                    vals.append(vf)
                elif last_t9 is not None:
                    vals.append(last_t9)
                last_t9 = None
        elif "SWAP_DRAFTER" in s:
            pending_cmd = True
            last_t9 = None
    return vals


def one_swap_placement(text, plan, want):
    """Score per-file placement hash parity across boot and reload loads (ESC-hsds-r2-0252 section 3.4)."""
    hashes = [m.lower() for m in re.findall(r"placement hash\s+([0-9a-fA-F]+)", text or "")]
    if not hashes:
        return dict(row="PLACEMENT", exit=0, verdict="NA (no placement hash in swap/engine.err)")
    bf = one_swap_boot_file(plan)
    loads = []
    if bf:
        loads.append(("boot", bf))
    for k, (sid, sp) in enumerate(want):
        f = sp.get("file")
        if f:
            loads.append(("swap %d (%s)" % (k + 1, sid), f))
    if len(hashes) < len(loads):
        return dict(row="PLACEMENT", exit=1, verdict="FAIL missing placement hash on reload: %d hash(es) for %d load(s)" % (len(hashes), len(loads)))
    if len(hashes) > len(loads):
        return dict(row="PLACEMENT", exit=1, verdict="FAIL unexpected placement hash count: %d hash(es) for %d load(s)" % (len(hashes), len(loads)))
    by_file = {}
    for idx, ((_lbl, f), h) in enumerate(zip(loads, hashes), 1):
        by_file.setdefault(f, []).append((idx, h))
    bad, ok_files = [], []
    for f, items in by_file.items():
        if len(items) < 2:
            continue
        first_num, first_h = items[0]
        if any(h != first_h for _, h in items[1:]):
            later = ", ".join("load %d %s" % (n, h) for n, h in items[1:] if h != first_h)
            bad.append("%s: load %d %s != %s" % (f, first_num, first_h, later))
        else:
            ok_files.append("%s: %d loads, hash %s" % (f, len(items), first_h))
    if bad:
        return dict(row="PLACEMENT", exit=1, verdict="FAIL " + "; ".join(bad))
    if ok_files:
        return dict(row="PLACEMENT", exit=0, verdict="PASS " + "; ".join(ok_files))
    return dict(row="PLACEMENT", exit=0, verdict="NA (no file loaded two times; %d hash(es) logged)" % len(hashes))


_LA_STAGE_KEYS = (
    "free_prep_mib", "free_s1_prep_mib", "free_s2_dalloc_mib",
    "free_s3_dense_mib", "free_s4_seqs_mib", "free_s5_chunks_mib", "free_room_mib",
)


def _la_first_stage_delta(items):
    for sk in _LA_STAGE_KEYS:
        present = [(n, r.get(sk)) for n, r in items if r.get(sk) is not None and str(r.get(sk)).strip() != ""]
        if len(present) < 2:
            continue
        n0, v0 = present[0]
        for nk, vk in present[1:]:
            if str(vk) != str(v0):
                return "%s (load %d %s != load %d %s MiB)" % (sk, n0, v0, nk, vk)
    return None


def one_swap_ds4_loads(text):
    """Extract one ds4_load STATE record per load epoch without collapsing identical consecutive loads."""
    entries = []
    has_swap_with_ds4 = False
    for raw in (text or "").splitlines():
        m = ONE_STATE_RX.search(raw)
        if m:
            try:
                g = json.loads(m.group(1)).get("g") or {}
            except ValueError:
                continue
            if not isinstance(g, dict):
                continue
            dl = g.get("ds4_load")
            is_sw = isinstance(g.get("swap"), dict)
            dl_d = dl if isinstance(dl, dict) else None
            if is_sw and dl_d is not None:
                has_swap_with_ds4 = True
            entries.append(("state", is_sw, dl_d))
        elif "[one-swap]" in raw or "SWAP_MODEL" in raw or re.search(r"placement hash\s+[0-9a-fA-F]+", raw):
            entries.append(("mark", False, None))
    if not any(kind == "state" and dl_d is not None for kind, _sw, dl_d in entries):
        return []
    recs = []
    if has_swap_with_ds4:
        cur_seen = False
        for kind, is_sw, dl_d in entries:
            if kind != "state":
                continue
            if is_sw:
                cur_seen = False
            if dl_d is not None and not cur_seen:
                recs.append(dl_d)
                cur_seen = True
        return recs
    cur_seen = False
    for kind, _sw, dl_d in entries:
        if kind == "mark":
            cur_seen = False
        elif dl_d is not None and not cur_seen:
            recs.append(dl_d)
            cur_seen = True
    return recs


def one_swap_load_alloc(text, plan, want):
    """Score per-pack own_alloc_b parity across loads and report first diverging driver free stage (ESC-hsds-load3pt-0438 section 2.4)."""
    ds4_records = one_swap_ds4_loads(text)
    if not any(isinstance(r, dict) and r.get("own_alloc_b") is not None and str(r.get("own_alloc_b")).strip() != "" for r in ds4_records):
        return dict(row="LOAD ALLOC", exit=0, verdict="NA (no ds4_load.own_alloc_b in swap/engine.err)")
    bf = one_swap_boot_file(plan)
    loads = []
    if bf:
        loads.append(("boot", bf))
    for k, (sid, sp) in enumerate(want):
        f = sp.get("file")
        if f:
            loads.append(("swap %d (%s)" % (k + 1, sid), f))
    if len(ds4_records) != len(loads):
        return dict(row="LOAD ALLOC", exit=1, verdict="FAIL ds4_load epoch count mismatch: %d record(s) for %d load(s)" % (len(ds4_records), len(loads)))
    by_file = {}
    for idx, ((_lbl, f), rec) in enumerate(zip(loads, ds4_records), 1):
        own = rec.get("own_alloc_b")
        if own is not None and str(own).strip() != "":
            by_file.setdefault(f, []).append((idx, rec))
    bad, ok_files = [], []
    for f, items in by_file.items():
        if len(items) < 2:
            continue
        _first_num, first_rec = items[0]
        first_own = str(first_rec["own_alloc_b"]).strip()
        delta = _la_first_stage_delta(items)
        if any(str(r.get("own_alloc_b", "")).strip() != first_own for _, r in items[1:]):
            allocs = ", ".join("load %d %s" % (n, str(r.get("own_alloc_b", "")).strip()) for n, r in items)
            bad.append("%s: own_alloc_b differs (%s)%s" % (f, allocs, "; first stage delta at " + delta if delta else ""))
        elif delta:
            ok_files.append("%s: %d loads equal own_alloc_b=%s; driver delta starts at %s" % (f, len(items), first_own, delta))
        else:
            ok_files.append("%s: %d loads equal own_alloc_b=%s, 0 MiB driver delta" % (f, len(items), first_own))
    if bad:
        return dict(row="LOAD ALLOC", exit=1, verdict="FAIL " + "; ".join(bad))
    if ok_files:
        return dict(row="LOAD ALLOC", exit=0, verdict="PASS " + "; ".join(ok_files))
    return dict(row="LOAD ALLOC", exit=0, verdict="NA (no file loaded two times with ds4_load.own_alloc_b)")


def one_swap_drafting(engine):
    """Inline rows override the pinned set. Older result plans may contain only the set."""
    import hashlib
    key = "STRATA_ONE_DRAFTER="
    for row in reversed(engine.get("env") or []):
        if row.startswith(key):
            return row[len(key):]
    cfg = engine.get("set") or {}
    name = re.fullmatch(r"\{job\}/set-candidates/([\w.-]+\.env)", cfg.get("file", ""))
    if name and key.startswith(tuple(cfg.get("prefixes", []))):
        try:
            with open(os.path.join(os.path.dirname(__file__), "one", "set-candidates", name[1]), "rb") as src:
                raw = src.read()
            if hashlib.sha256(raw).hexdigest()[:16] == cfg.get("sha16"):
                for row in reversed(raw.decode().splitlines()):
                    if row.startswith(key):
                        return row[len(key):]
        except (OSError, UnicodeError):
            return None
    return None


def one_swap_target(plan, spec, rec):
    """Match a successful reply to the verified model, file drafter or built-in switch."""
    from urllib.parse import unquote
    words = (rec.get("reply") or "").split()
    if words[:1] != ["SWAPOK"] or rec.get("op") != spec["op"] or rec.get("sent") is not True:
        return False
    fields = dict(w.split("=", 1) for w in words[1:] if "=" in w)
    if "file" not in spec:
        return fields.get("drafter") == spec["path"] and fields.get("kind") == spec.get("kind", spec["path"])
    if rec.get("file") != spec["file"] or rec.get("verified") is not True:
        return False
    f = plan["files"][spec["file"]]
    if spec["op"] == "swap_drafter":
        return words[1:3] == ["drafter", f["sha256"][:16]]
    path = f["shards"][0] if f.get("shards") else f.get("path") or f["dir"]
    kind = one_swap_drafting(plan["engine"])
    if plan["engine"].get("drafter") and (not kind or kind == "off"):
        return False
    return (unquote(fields.get("model", "")) == os.path.basename(path.rstrip("/"))
            and [w for w in words if w.startswith("drafting=")] == ["drafting=" + (kind or "off")])


def one_swap_rows(out, M, S):
    d = os.path.join(out, "swap")
    plan, pc, eng = (one_swap_json(os.path.join(d, f)) for f in ("plan.json", "pc.json", "engine.json"))
    if plan is None:
        return [dict(row="plan", exit=5, verdict="NO VERDICT (no swap/plan.json: the job did not copy its data file; a fault)")]
    steps = plan["steps"]
    try:
        recs = [json.loads(l) for l in open(os.path.join(d, "steps.jsonl"), encoding="utf-8") if l.strip()]
    except (OSError, ValueError):
        recs = []
    if len(recs) != len(steps) or any(r.get("id") != s["id"] for r, s in zip(recs, steps)):
        return [dict(row="STEPS", exit=5, verdict="NO VERDICT (%d step records for %d steps of the plan; a fault)" % (len(recs), len(steps)))]
    R = [dict(row="STEPS", exit=0, verdict="PASS %d step records" % len(recs))]
    by = {r["id"]: r for r in recs}
    bad = []
    for sid, sp, top in one_swap_list(plan):      # SWAPS: each swap ends as the plan expects; a refused swap was never sent to the engine
        r = by[sid] if top else (by[sid].get("swap") or {})
        if r.get("word") != sp["expect"]:      # the word refuse is the caller's: the sha256 of the file differs and nothing went to the engine; any other word is the reply of the engine
            bad.append("%s: %s (want %s)" % (sid, r.get("word"), sp["expect"]))
        elif sp["expect"] == "SWAPOK" and not one_swap_target(plan, sp, r):
            bad.append("%s: wrong swap target or missing confirmation (%s)" % (sid, r.get("reply")))
    R.append(dict(row="SWAPS", exit=1 if bad else 0, verdict=("FAIL " + "; ".join(bad)) if bad else "PASS each swap ended as the plan expects"))
    bad = []
    for s, r in zip(steps, recs):      # CUT: an answer ends by a reason of the plan (stop, length or hold); a cut answer is a FAIL (design: never cut a running answer)
        if s["op"] in ("gen", "gen_set") and any(f not in (s.get("finish") or ["stop", "length", "hold"]) for f in str(r.get("finish")).split(",")):
            bad.append("%s ended by %s" % (s["id"], r.get("finish")))
    R.append(dict(row="CUT", exit=1 if bad else 0, verdict=("FAIL " + "; ".join(bad)) if bad else "PASS no answer was cut"))
    try:
        errt = open(os.path.join(d, "engine.err"), encoding="utf-8", errors="replace").read()
    except OSError:
        errt = None
    n = errt.count("[one-fault]") if errt is not None else None
    R.append(dict(row="FAULT one", exit=5 if n is None else (1 if n else 0), verdict="NO VERDICT (no swap/engine.err)" if n is None else ("FAIL %d [one-fault] line(s) in the log of the engine" % n if n else "PASS no [one-fault] line")))
    R.append(dict(row="ENGINE", exit=5 if eng is None else (0 if eng.get("how") == "quit" and eng.get("rc") == 0 else 1),
                  verdict="NO VERDICT (no swap/engine.json)" if eng is None else "%s: the engine ended by %s, rc %s" % ("PASS" if eng.get("how") == "quit" and eng.get("rc") == 0 else "FAIL", eng.get("how"), eng.get("rc"))))
    sw_fans = S.fans_on(out)
    R.append(dict(row="FANS", exit=0 if sw_fans[0] else 4, verdict=("PASS cooler_boost on" if sw_fans[0] else "NO DATA (fans not at max: cooler_boost %s; CARD-KIT-RULES.md)" % sw_fans[1])))
    tr, invalid = {}, {}
    for s, r in zip(steps, recs):
        t = s.get("track")
        if not t:
            continue
        key, finish = r.get("key"), r.get("finish")
        tr.setdefault(t, []).append((key, finish))
        # Older staged plans have no finish list. Equal truncations never prove either probe.
        required = {"hold": "hold", "seeded": "stop"}.get(t)
        if r.get("track") != t or not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{16}", key):
            invalid.setdefault(t, []).append("%s: wrong track or missing key" % s["id"])
        elif required and finish != required:
            invalid.setdefault(t, []).append("%s: ended by %s, want %s" % (s["id"], finish, required))
    for t, v in tr.items():
        if t in invalid:
            R.append(dict(row="ROUNDTRIP %s" % t, exit=1, verdict="FAIL " + "; ".join(invalid[t])))
        elif len(v) < 2:
            R.append(dict(row="ROUNDTRIP %s" % t, exit=4, verdict="NO DATA (one run of the track: no round trip)"))
        elif len(set(v)) != 1:
            R.append(dict(row="ROUNDTRIP %s" % t, exit=1, verdict="FAIL the runs differ: %s" % v))
        else:
            R.append(dict(row="ROUNDTRIP %s" % t, exit=0, verdict="PASS %d runs, key %s, finish %s" % (len(v), v[0][0], v[0][1])))
    for t, key in (plan.get("record") or {}).items():      # KEY: the first run of the track is the key of record
        got = tr.get(t, [(None, None)])[0][0]
        R.append(dict(row="KEY %s" % t, exit=0 if got == key else 1, verdict=("PASS key %s = the key of record" % key) if got == key else "FAIL key %s, the key of record is %s" % (got, key)))
    B = plan["bars"]
    prow = (pc or {}).get("rows") or {}
    want = [(sid, sp) for sid, sp, _ in one_swap_list(plan) if sp["op"] == plan["state"]["for"] and sp["expect"] == "SWAPOK"]
    sv, why = one_swap_state(errt or "", plan)
    if not why and len(sv) != len(want):
        why = "%d STATE records of the group %s for %d model swaps (the engine writes the group in HS-2: one line for each swap)" % (len(sv), plan["state"]["group"], len(want))
    R.append(dict(row="STATE %s" % plan["state"]["group"], exit=5 if why else 0, verdict=("NO VERDICT (%s; a fault)" % why) if why else "PASS %d records, keys %s" % (len(sv), ",".join(plan["state"]["keys"]))))
    if why:
        return R + [dict(row=x, exit=5, verdict="NO VERDICT (no STATE record: the bar cannot be read)") for x in ("GRANULE", "VRAM mid", "RELOAD drift", "PIN")]
    gr = [one_swap_gran(v, B, prow) for v in sv]      # the granule of each record, in MiB
    g = [x[0] for x in gr]
    if None in g:
        R.append(dict(row="GRANULE", exit=5, verdict="NO VERDICT (%s; no default value is written)" % next(x[2] for x in gr if x[2])))
        R += [dict(row=x, exit=5, verdict="NO VERDICT (no granule: the bar in chunks cannot be read)") for x in ("VRAM mid", "RELOAD drift")]
    else:
        R.append(dict(row="GRANULE", exit=0, verdict="PASS the granule of the card VMM is %s MiB (%s)" % (", ".join("%.2f" % x for x in sorted(set(g))), ", ".join(sorted(set(x[1] for x in gr))))))
        tm, tr = B["vram_mid_boot_tol_chunks"], B["vram_reload_tol_chunks"]      # the bars in chunks of the granule (plan data)
        if any(v["vram_free_boot_mib"] <= 0 or v["vram_free_mid_mib"] < 0 for v in sv):
            R.append(dict(row="VRAM mid", exit=5, verdict="NO VERDICT (vram_free_boot_mib <= 0 or vram_free_mid_mib < 0: the engine did not read the free VRAM; no default value is written)"))
        else:
            floor = [v["vram_free_boot_mib"] - tm * g[k] for k, v in enumerate(sv)]      # the floor of a model swap: the free VRAM at boot less tm chunks
            bad = ["swap %d (%s) %.0f MiB under the floor %.0f MiB (boot %.0f MiB less %g chunks of %.2f MiB)" % (k + 1, want[k][0], v["vram_free_mid_mib"], floor[k], v["vram_free_boot_mib"], tm, g[k]) for k, v in enumerate(sv) if v["vram_free_mid_mib"] < floor[k]]
            bad += ["swap %d (%s) %.0f MiB under swap 1 %.0f MiB less %g chunks of %.2f MiB" % (k + 1, want[k][0], v["vram_free_mid_mib"], sv[0]["vram_free_mid_mib"], tr, g[k]) for k, v in enumerate(sv) if k and v["vram_free_mid_mib"] < sv[0]["vram_free_mid_mib"] - tr * g[k]]      # the steady band: each swap after the first stays within tr chunks of swap 1
            R.append(dict(row="VRAM mid", exit=1 if bad else 0, verdict=("FAIL " + "; ".join(bad)) if bad else "PASS the free VRAM in the middle of %d swaps: %s MiB; floor = boot %.0f MiB less %g chunks of %.2f MiB; steady band %g chunks" % (len(sv), ", ".join("%.0f" % v["vram_free_mid_mib"] for v in sv), sv[0]["vram_free_boot_mib"], tm, g[0], tr)))
        bf = one_swap_boot_file(plan)
        first_after, first_before = {}, {}
        cur = bf
        bad1, bad2, nodata, pairs1, pairs2 = [], [], [], 0, 0
        for k, (sid, sp) in enumerate(want):      # RELOAD Check 1 (AFTER-LOAD) + Check 2 (AFTER-GENERATION) per ESC-hsink-reload-drift-2358-RULING.md
            f = sp.get("file")
            bef = sv[k]["vram_free_before_mib"]
            aft = sv[k]["vram_free_after_mib"]
            if cur:
                if cur in first_before:
                    pairs2 += 1
                    g_lbl, g_mib = first_before[cur]
                    if g_mib < 0 or bef < 0:
                        nodata.append("after-gen %s (%s %.0f MiB, swap %d %.0f MiB)" % (cur, g_lbl, g_mib, k + 1, bef))
                    else:
                        tol2 = tr * g[k]
                        if abs(bef - g_mib) > tol2:
                            bad2.append("after-gen %s: %s %.0f MiB, swap %d %.0f MiB (bar %.0f MiB)" % (cur, g_lbl, g_mib, k + 1, bef, tol2))
                else:
                    first_before[cur] = ("swap %d" % (k + 1), bef)
            if f in first_after:
                pairs1 += 1
                a_lbl, a_mib = first_after[f]
                if a_mib < 0 or aft < 0:
                    nodata.append("after-load %s (%s %.0f MiB, swap %d %.0f MiB)" % (f, a_lbl, a_mib, k + 1, aft))
                else:
                    tol1 = tr * g[k]
                    if abs(aft - a_mib) > tol1:
                        bad1.append("after-load %s: %s %.0f MiB, swap %d %.0f MiB (bar %.0f MiB)" % (f, a_lbl, a_mib, k + 1, aft, tol1))
            elif f:
                first_after[f] = ("swap %d" % (k + 1), aft)
            if f:
                cur = f
        bad = bad1 + bad2
        if nodata:
            R.append(dict(row="RELOAD drift", exit=5, verdict="NO VERDICT (vram_free < 0: the engine did not read the free VRAM for %s)" % "; ".join(nodata)))
        elif bad:
            R.append(dict(row="RELOAD drift", exit=1, verdict="FAIL over the bar of %g chunks: %s" % (tr, "; ".join(bad))))
        elif pairs1 == 0 and pairs2 == 0:
            R.append(dict(row="RELOAD drift", exit=4, verdict="NO DATA (no file is loaded two times)"))
        elif pairs2 == 0:
            R.append(dict(row="RELOAD drift", exit=0, verdict="PASS %d after-load pair(s) within %g chunks of %.2f MiB; no after-generation pair" % (pairs1, tr, g[-1])))
        else:
            R.append(dict(row="RELOAD drift", exit=0, verdict="PASS %d after-load, %d after-generation pair(s) within %g chunks of %.2f MiB" % (pairs1, pairs2, tr, g[-1])))
    bad = ["swap %d: pin_mid_b %.0f, pin_start_b %.0f" % (k + 1, v["pin_mid_b"], v["pin_start_b"]) for k, v in enumerate(sv) if v["pin_mid_b"] != v["pin_start_b"]]
    R.append(dict(row="PIN", exit=1 if bad else 0, verdict=("FAIL a pin leaks over the swap: " + "; ".join(bad)) if bad else "PASS the pinned bytes in the middle of each swap equal the start value"))
    want_dr = [sid for sid, sp, _ in one_swap_list(plan) if sp["op"] == "swap_drafter" and sp["expect"] == "SWAPOK"]
    dr_vals = one_drafter_swap_free(errt or "")
    if want_dr or dr_vals:
        R.append(dict(row="DRAFTER swap free", exit=0,
                      verdict=("REPORT %d drafter swap(s): %s MiB after swap" % (len(dr_vals), ", ".join("%.1f" % x for x in dr_vals)))
                      if dr_vals else ("REPORT none (%d drafter swap(s) in plan, no free record in swap/engine.err)" % len(want_dr))))
    R.append(one_swap_placement(errt or "", plan, want))
    R.append(one_swap_load_alloc(errt or "", plan, want))
    return R


def one_rows_for(out, S):
    """-> (rows, info) for score_any (library v3)"""
    try:
        M = json.load(open(os.path.join(out, "mode.json"), encoding="utf-8"))
    except (OSError, ValueError) as ex:
        raise S.ToolFault("no mode.json in %s (%s)" % (out, ex))
    mode = str(M.get("mode"))
    rows = []
    for f in S.read_tsv(os.path.join(out, "rows.tsv"), 4):
        rows.append(dict(row="job " + f[0], exit={"fault": 5, "lever": 1, "nodata": 4, "info": 0}.get(f[1], 5), verdict="%s (%s)" % (f[2], f[3])))
    got = {}
    if mode.startswith("calib"):
        rows += one_calib_rows(out, M, S)
    elif mode.startswith("one-ds"):
        if M.get("rehearse"):
            rows.append(one_rehearse_row(out, S))
        elif mode == "one-ds-oldfork":
            rows += one_oldfork_ds_rows(out, M, S, got)
            rows += p1_pred_rows(M, got)
        elif mode == "one-ds-spill":
            rows += one_spill_ds_rows(out, M, S, got)
            rows += p1_pred_rows(M, got)
        else:
            rows += one_ds_rows(out, M, S)
            rows += one_oldfork_ds_rows(out, M, S)
            rows += one_ds_lever_rows(out, M, S, got)
    elif mode.startswith("one-swap"):
        rows += one_swap_rows(out, M, S)
    elif mode.startswith("one-ink") or mode.startswith("one-lane"):
        fans = S.fans_on(out)
        labs = sorted(os.path.basename(d) for d in glob.glob(os.path.join(out, "legs", "*")) if os.path.isdir(d))
        L = {lab: one_leg(out, lab, S) for lab in labs}
        kinds = M.get("kinds") or {}
        for lab in labs:
            if L[lab] is None:
                continue
            rows += one_leg_rows(L[lab], kinds.get(lab, "other"), S, bool(M.get("e2")) and kinds.get(lab) != "fault")
        for lab, want in (M.get("expect_fault") or {}).items():      # a strict leg that must stop with rc 2 and a [one-fault] line
            lg = L.get(lab)
            seed = (M.get("fault_rule") or {}).get(lab)
            if seed:      # N5b3 (section 120): the RULE that must fire, not only the exit code: the strict-rule line of the seed name, and no other [one-fault] line (an alias conflict or another fault is a FAIL)
                fl = [x for x in (lg.get("err_text", "") if lg else "").splitlines() if "[one-fault]" in x]
                good = [x for x in fl if re.search(r"\[one-fault\] %s: the set row has no reader" % re.escape(seed), x)]
                other = [x for x in fl if x not in good]
                ok = lg is not None and lg.get("rc") == 2 and len(good) >= 1 and not other
                rows.append(dict(row="FAULT %s" % lab, exit=0 if ok else 1, verdict=("PASS rc 2 and the strict-rule line for %s (%s)" % (seed, want)) if ok else
                                 "FAIL expected rc 2 and the strict-rule line for %s as the only [one-fault] line (%s); rc %s, strict-rule lines %d, other [one-fault] lines %d%s" % (
                                     seed, want, lg and lg.get("rc"), len(good), len(other), (": " + other[0][:100]) if other else "")))
                continue
            ok = lg is not None and lg.get("rc") == 2 and "[one-fault]" in lg.get("err_text", "")
            rows.append(dict(row="FAULT %s" % lab, exit=0 if ok else 1, verdict=("PASS rc 2 and a [one-fault] line (%s)" % want) if ok else "FAIL expected rc 2 and a [one-fault] line (%s); rc %s" % (want, lg and lg.get("rc"))))
        if not M.get("rehearse"):
            for G in M.get("groups") or []:
                rows += one_group_rows(G, L)
            for lab in M.get("batch8") or []:
                rows.append(one_batch_row(lab, L[lab], M.get("drafter_tag", "[one-drafter] "), False) if L.get(lab) else dict(row="B8 %s" % lab, exit=5, verdict="NO VERDICT (leg missing)"))
            for lab in M.get("batch2") or []:
                rows.append(one_batch_row(lab, L[lab], M.get("drafter_tag", "[one-drafter] "), True) if L.get(lab) else dict(row="B2 %s" % lab, exit=5, verdict="NO VERDICT (leg missing)"))
            for lab, want in (M.get("route") or {}).items():
                rows.append(one_state_row(lab, L[lab], want) if L.get(lab) else dict(row="STATE %s" % lab, exit=5, verdict="NO VERDICT (leg missing)"))
            for a, b in M.get("repeat") or []:
                rows.append(p1_repeat_row("%s/%s" % (a, b), L.get(a), L.get(b)))
            for a, b in M.get("class") or []:
                r = p1_class_row("%s/%s" % (a, b), L.get(a), L.get(b))
                r["verdict"] = re.sub(r" \(route = cpu against.*$", " (REPORT; class B is expected for route=cpu against route=link)", r["verdict"])
                rows.append(r)
            spd = {}
            for sp in M.get("speed") or []:
                sr, o = one_speed(L, S, fans, sp)
                spd[sp["name"]] = o
                rows += sr
                if o and o.get("mean_eq") is not None:
                    got[sp["name"] + "_eq_pct"] = o["mean_eq"]
            for it in M.get("oldfork") or []:      # E7 widened (BASELINE-OLD-FORK.md): every baseline row is a NOLOSS row against the old fork of the same job
                rows += one_oldfork_rows(it, L, S, fans)
            rows += one_lever_rows(M, L, S, fans, got)
            rows += one_t14_rows(M, L)
            for pre, key in (("s8b", "old8k_write_ms_tok_A"), ("of64b", "old64k_write_ms_tok_A")):      # the A legs of the old-fork blocks (prediction rows)
                av = [(L[x].get("vals") or {}).get("ms_per_token") for x in L if x.startswith(pre) and re.search(r"-A[12]$", x) and L[x]]
                av = [v for v in av if v]
                if av:
                    got[key] = sum(av) / len(av)
            got["groups_pass"] = sum(1 for r in rows if r["row"].startswith("IDENT") and r["exit"] == 0)
            sr2, gv = one_spill_rows(M, L, S, spd)      # onelane2: the SPILL and PREDCPU rows (no rule inside)
            rows += sr2
            got.update(gv)
            rows += p1_pred_rows(M, got)
        else:
            rows.append(one_rehearse_row(out, S))
    else:
        raise S.ToolFault("mode.json mode %r is not one-ink, one-ds, one-ds-spill, one-lane, one-swap or calib" % mode)
    tr = S.taint_read([os.path.join(out, "taint.jsonl")], M.get("job"), [(l["label"], l["t0"], l["t1"]) for l in S.read_legs_tsv(out)])
    return rows, dict(job=M.get("job"), mode=M, form="result folder", taint=tr, one_values=got)


def one_family(mode):
    for k in ("one-ds-spill", "one-ink", "one-ds", "one-lane", "one-swap", "calib"):
        if str(mode).startswith(k):
            return k
    return None


def one_selftest():
    """part 5: seeded folders for every reading rule + the REAL legs of ink-gate-b139oc3-1 (the leg records of the Inkling2 core gate)"""
    import shutil, tempfile
    S = sys.modules[__name__]
    ok, bad, skip = [], [], []

    def check(name, cond, info=""):
        (ok if cond else bad).append(name)
        print("%s SELFTEST5 %s%s" % ("ok  " if cond else "FAIL", name, (": " + info) if info else ""))
    T = tempfile.mkdtemp(prefix="one_st_")

    def mk(name, mode, files=None, legs=None, rows=""):
        o = os.path.join(T, name)
        os.makedirs(os.path.join(o, "legs"), exist_ok=True)
        json.dump(mode, open(os.path.join(o, "mode.json"), "w"))
        open(os.path.join(o, "rows.tsv"), "w").write(rows)
        open(os.path.join(o, "legs.tsv"), "w").write("# h\n")
        open(os.path.join(o, "fans.txt"), "w").write("on\n")
        for f, t in (files or {}).items():
            os.makedirs(os.path.dirname(os.path.join(o, f)), exist_ok=True)
            open(os.path.join(o, f), "w").write(t if isinstance(t, str) else json.dumps(t))
        for lab, src in (legs or {}).items():
            shutil.copytree(src, os.path.join(o, "legs", lab))
        return o
    # calib
    need = [{"key": "link_gbs"}, {"key": "ram_gbs"}]
    good = {"calib.json": {"probes": {"link_gbs": {"value": 12.4, "record": "ink-calib-1/p1"}, "ram_gbs": {"value": 40.0, "record": "ink-calib-1/p2"}},
                           "verdicts": {"stage_thp": {"word": "YES", "record": "ink-calib-1/p3"}}}}
    M = dict(job="t", mode="calib-pc", need=need, verdicts=["stage_thp"], bands=[{"key": "link_gbs", "lo": 8.6, "hi": 12.5, "src": "FAEP:72"}])
    rr, _ = one_rows_for(mk("c1", M, good), S)
    check("calib: every probe has a record; the band holds", all(r["exit"] == 0 for r in rr) and len(rr) == 4, "%d rows" % len(rr))
    g2 = json.loads(json.dumps(good)); del g2["calib.json"]["probes"]["ram_gbs"]
    rr, _ = one_rows_for(mk("c2", M, g2), S)
    check("calib: a missing probe is NO VERDICT, not a default value", any(r["row"] == "PROBE ram_gbs" and r["exit"] == 5 and "no default" in r["verdict"] for r in rr))
    g3 = json.loads(json.dumps(good)); g3["calib.json"]["probes"]["link_gbs"]["value"] = 20.0
    rr, _ = one_rows_for(mk("c3", M, g3), S)
    check("calib: a value out of the band is NO DATA (exit 4)", any(r["row"] == "BAND link_gbs" and r["exit"] == 4 for r in rr))
    g4 = json.loads(json.dumps(good)); g4["calib.json"]["probes"]["link_gbs"]["record"] = ""
    rr, _ = one_rows_for(mk("c4", M, g4), S)
    check("calib: a value with no record name is refused (exit 5)", any(r["row"] == "PROBE link_gbs" and r["exit"] == 5 for r in rr))
    # one-ds
    def dsfiles(keys, ph=("h1", "h1", "h1"), opens=None, cfgs=None, swrc=(0, 0), swopen=(3, 3), shas=("aa", "aa")):
        F = {"a.json": {"rc": 0, "legs": {l: {"key": k} for l, k in keys.items()}, "verdicts": {"placement": {l: [ph[i % len(ph)]] for i, l in enumerate(keys)}}}}
        for l in keys:
            n = (opens or {}).get(l, 1 if l.startswith("p") else 0)
            body = "".join('[one-drafter] {"v":1,"tp":"OPEN","engine":"ds4","kind":"lookup"}\n' for _ in range(n))
            F["a.%s.engine.log" % l] = body + "ds4 config: build x; 3 DS4_* / STRATA_DS4_* switches set: DS4_A=1 DS4_B=2 %s\n" % ((cfgs or {}).get(l, "DS4_C=3"))
        for i, s in enumerate(("sweepA", "sweepB")):
            F[s + ".rc"] = str(swrc[i]); F[s + ".engine.log"] = '[one-drafter] {"v":1,"tp":"OPEN","engine":"ds4","kind":"lookup"}\n' * swopen[i]; F[s + ".steps.sha"] = shas[i]
        return F
    keys = {l: "k1" for l in ("h1", "p1", "ref")}
    MD = dict(job="t", mode="one-ds", ds_legs={l: l[0] for l in keys}, equal=list(keys), open_in=["p1"], sweeps=["sweepA", "sweepB"], sweep_open=3)
    rr, _ = one_rows_for(mk("d1", MD, dsfiles(keys)), S)
    check("one-ds: a good set (one key, one place, OPEN in p1 only, 2 sweeps, one step log) passes", all(r["exit"] == 0 for r in rr) and len(rr) == 7, "%d rows" % len(rr))
    rr, _ = one_rows_for(mk("d2", MD, dsfiles(dict(keys, p1="k2"))), S)
    check("one-ds: one different answer key is FAIL (exit 1)", any(r["row"] == "IDENT ds" and r["exit"] == 1 for r in rr))
    rr, _ = one_rows_for(mk("d3", MD, dsfiles(keys, opens={"h1": 1})), S)
    check("one-ds: an OPEN record in a hand leg is FAIL", any(r["row"] == "OPEN ds" and r["exit"] == 1 for r in rr))
    rr, _ = one_rows_for(mk("d4", MD, dsfiles(keys, shas=("aa", "bb"))), S)
    check("one-ds: two sweeps with two step logs are FAIL (E12)", any(r["row"] == "STEPLOG ds" and r["exit"] == 1 for r in rr))
    rr, _ = one_rows_for(mk("d5", MD, dsfiles(keys, swrc=(0, 1))), S)
    check("one-ds: a sweep exit 1 is FAIL", any(r["row"] == "SWEEP sweepB" and r["exit"] == 1 for r in rr))
    f6 = dsfiles(keys); f6["a.json"]["legs"].pop("ref")
    rr, _ = one_rows_for(mk("d6", MD, f6), S)
    check("one-ds: a leg that did not run is NO VERDICT (exit 5)", any(r["row"] == "DS legs" and r["exit"] == 5 for r in rr))
    # one-ink on the REAL legs of ink-gate-b139oc3-1
    data = os.environ.get("JL_DATA") or DATA_DEFAULT
    dd = sorted(glob.glob(os.path.join(data, "ink-gate-b139oc3-1", "ink-gate-b139oc3-1-2*")))
    if dd and os.path.isdir(os.path.join(dd[-1], "p1-hand")):
        r0 = dd[-1]
        legs = {l: os.path.join(r0, l) for l in ("p1-hand", "p1-port", "p2-port", "p2-hand")}
        MI = dict(job="t", mode="one-ink", e2=False, kinds={"p1-hand": "anchor", "p1-port": "lever", "p2-port": "lever", "p2-hand": "anchor"},
                  groups=[dict(name="8k", labels=list(legs), expect="equal", tps=True)], speed=[dict(name="S8", labs=["p1-hand", "p1-port", "p2-port", "p2-hand"], kind="write8")])
        o = mk("i1", MI, legs=legs)
        rr, info = one_rows_for(o, S)
        byrow = {r["row"]: r for r in rr}
        check("one-ink on 4 real b139 oc3 legs: IDENT PASS (the record of verify.txt: PASS I8 one answer key 97f08fed1e1079f7)", byrow.get("IDENT 8k", {}).get("exit") == 0 and "97f08fed1e1079f7" in byrow["IDENT 8k"]["verdict"], byrow.get("IDENT 8k", {}).get("verdict", "")[:60])
        check("one-ink on real legs: TOKSTEP PASS 5.450 (verify.txt: PASS T8 tokens a step 5.450)", byrow.get("TOKSTEP 8k", {}).get("exit") == 0 and "5.450" in byrow["TOKSTEP 8k"]["verdict"], byrow.get("TOKSTEP 8k", {}).get("verdict", "")[:60])
        sp = byrow.get("SPEED S8", {})
        check("one-ink on real legs: the S8 block is valid and gives a verdict word (verify.txt: VALID BLOCK p1-hand/p1-port/p2-port/p2-hand)", sp.get("exit") in (0, 4) and "EQ" in sp.get("verdict", ""), sp.get("verdict", "")[:70])
        leg_exits = [r["exit"] for r in rr if r["row"].startswith(("leg ", "crash "))]
        check("one-ink on real legs: every leg row is PASS", leg_exits == [0, 0, 0, 0], str(leg_exits))
        keyed = dict(MI, groups=[dict(name="mix", labels=["p1-hand", "p1-port"], expect="equal")], expect_fault={"p1-hand": "seeded"})
        rr, _ = one_rows_for(mk("i2", keyed, legs={l: legs[l] for l in ("p1-hand", "p1-port")}), S)
        check("one-ink: a leg that must stop with rc 2 and a [one-fault] line, but ran fine, is FAIL", any(r["row"] == "FAULT p1-hand" and r["exit"] == 1 for r in rr))
        o3 = mk("i3", MI, legs=legs)
        for lab in ("p1-port",):
            rp = os.path.join(o3, "legs", lab, "ink-replay.jsonl")
            row = json.loads(open(rp).readline()); row["measure"]["answers_sha16"] = "0" * 16
            open(rp, "w").write(json.dumps(row) + "\n")
        rr, _ = one_rows_for(o3, S)
        check("one-ink: a seeded different answer key in one real leg is FAIL (exit 1, class B of a class A gate)", any(r["row"] == "IDENT 8k" and r["exit"] == 1 for r in rr))
        o4 = mk("i4", dict(MI, route={"p1-port": "cpu"}), legs=legs)
        rr, _ = one_rows_for(o4, S)
        check("one-lane: no [one-core] STATE record in a leg that needs the route counts is NO VERDICT (exit 5, no default)", any(r["row"] == "STATE p1-port" and r["exit"] == 5 for r in rr))
        os.makedirs(os.path.join(o4, "legs", "p1-port"), exist_ok=True)
        with open(os.path.join(o4, "legs", "p1-port", "x.err"), "a") as f:
            f.write('[one-core] STATE {"route": {"cpu": 12, "link": 3}}\n')
        rr, _ = one_rows_for(o4, S)
        check("one-lane: a STATE record with route.cpu > 0 passes for side route=cpu", any(r["row"] == "STATE p1-port" and r["exit"] == 0 for r in rr))
    else:
        skip.append("one-ink real legs (no ink-gate-b139oc3-1 under %s)" % data)
        print("SKIP SELFTEST5 one-ink real legs: no ink-gate-b139oc3-1 under %s" % data)
    # the old-fork rows (BASELINE-OLD-FORK.md): NOLOSS against the old fork, GAIN for the expect-GAIN rows, DeepSeek decides
    J = lambda blocks, model, hb, eg: one_oldfork_judge("t", blocks, model, hb, eg)
    check("old fork: the ds bar at 3 ABBA blocks = 1.2 x 1.41 = 1.69 % (about 1.7 %, FOLD-29NOV-DS.md pass 2; ref 3 since JLMERGE)", abs(one_oldfork_bar("ds", 3) - 1.692) < 0.001, "%.3f" % one_oldfork_bar("ds", 3))
    check("old fork: the ink bar at 2 blocks = 2.24 % (b138 / b143 / b149; ref 2 since JLMERGE)", abs(one_oldfork_bar("ink", 2) - 2.24) < 1e-9)
    pr = power_oldfork(2000, 1)
    check("old fork power: every ds and ink row (leg noise up to 1.62 %) has false LOSS under 5 % and PASS over 90 % at 2 or more blocks (ink) and 3 or more (ds)",
          not [x for x in pr if x["flag"] and ((x["part"] == "ink" and x["m"] >= 2) or (x["part"] == "ds" and x["m"] >= 3))], str([(x["part"], x["m"], x["noise_pct"], x["flag"]) for x in pr if x["flag"]])[:120])
    r = J([[100, 105, 105, 100]], "ink", False, False)
    check("old fork ink: the one engine 5 % slower than the old fork = LOSS (exit 1)", r["exit"] == 1 and r["verdict"].startswith("LOSS"), r["verdict"][:50])
    r = J([[100, 99.5, 100.5, 100]], "ink", False, False)
    check("old fork ink: equal = NOLOSS PASS (exit 0), no gain note when no gain is expected", r["exit"] == 0 and r["verdict"].startswith("NOLOSS PASS: "), r["verdict"][:50])
    r = J([[100, 94, 94, 100]], "ink", False, True)
    check("old fork ink: 6 % faster on an expect-GAIN row = GAIN (exit 0)", r["exit"] == 0 and r["verdict"].startswith("GAIN"), r["verdict"][:50])
    r = J([[100, 100, 100, 100]], "ink", False, True)
    check("old fork ink: an expect-GAIN row that is only equal = 'no gain from the new lever' (REPORT, exit 0)", r["exit"] == 0 and "no gain from the new lever" in r["verdict"], r["verdict"][:70])
    r = J([[25.0, 24.0, 24.0, 25.0], [25.0, 24.1, 23.9, 25.0]], "ds", True, True)
    check("old fork ds: tok/s 4 % lower than the old fork = LOSS (a DeepSeek speed row decides now)", r["exit"] == 1 and r["verdict"].startswith("LOSS"), r["verdict"][:50])
    r = J([[25.0, 25.2, 25.1, 25.0], [25.0, 25.1, 25.1, 25.0]], "ds", True, False)
    check("old fork ds: tok/s inside the bar = NOLOSS PASS", r["exit"] == 0 and r["verdict"].startswith("NOLOSS PASS"), r["verdict"][:50])
    r = J([[25.0, 27.0, 27.0, 25.0], [25.0, 27.1, 26.9, 25.0]], "ds", True, True)
    check("old fork ds: tok/s 8 % higher = GAIN", r["exit"] == 0 and r["verdict"].startswith("GAIN"), r["verdict"][:50])
    r = J([[25.0, None, 25.0, 25.0]], "ds", True, True)
    check("old fork: a missing value is NO VERDICT (exit 5), no default", r["exit"] == 5)
    od = os.path.join(T, "odsfold"); os.makedirs(od)
    MO = dict(oldfork=[{"name": "Coder", "expect_gain": True}, {"name": "long", "expect_gain": False}])
    rr = one_oldfork_ds_rows(od, MO, S)
    check("old fork ds: no oldfork.json = NO VERDICT (exit 5)", len(rr) == 1 and rr[0]["exit"] == 5)
    json.dump({"Coder": {"tps": [[25, 24, 24, 25], [25, 24, 24, 25]]}}, open(os.path.join(od, "oldfork.json"), "w"))
    rr = one_oldfork_ds_rows(od, MO, S)
    check("old fork ds: a row with a LOSS is exit 1, a row with no values is exit 5", [r["exit"] for r in rr] == [1, 5], str([r["exit"] for r in rr]))
    # ink: 4 seeded legs of the read8 kind (vals of the measure record) and an N task from the log
    oi = os.path.join(T, "oldink")
    for lab, rd, tk in (("a1", 100.0, 40.0), ("b1", 101.0, 36.0), ("b2", 101.0, 36.0), ("a2", 100.0, 40.0)):
        d_ = os.path.join(oi, "legs", lab); os.makedirs(d_)
        open(os.path.join(d_, lab + ".log"), "w").write("x: PASS | N 1 | read 9000 tok, 800.0 tok/s | task %.3f s | answers abcdef0123456789\n" % tk)
    Lm = {lab: dict(lab=lab, dir=os.path.join(oi, "legs", lab), vals=dict(read_ms=rd, task_ms=None), cls="N", busy=10) for lab, rd in (("a1", 100.0), ("b1", 101.0), ("b2", 101.0), ("a2", 100.0))}
    for lab in Lm:
        Lm[lab]["vals"] = None
    rr = one_oldfork_rows(dict(name="N1", kind="taskn", labs=[["a1", "b1", "b2", "a2"]], expect_gain=True), Lm, S, (True, "on"))
    check("old fork ink: an N task read from the log of the legs: 36 s against 40 s = GAIN", rr[0]["exit"] == 0 and rr[0]["verdict"].startswith("GAIN"), rr[0]["verdict"][:60])
    for lab in Lm:
        Lm[lab]["cls"] = "T"
    rr = one_oldfork_rows(dict(name="N1", kind="taskn", labs=[["a1", "b1", "b2", "a2"]], expect_gain=True), Lm, S, (True, "on"))
    check("old fork ink: legs of class T = NO DATA (exit 4): a raw ratio needs class N", rr[0]["exit"] == 4, rr[0]["verdict"][:60])
    # onelane2 (J6 v2): seeded legs with T10 / T6 / T8 records (the forms of ink_trace.h t10h1, t6, t8) -> the SPILL and PREDCPU rows
    def seed_leg(ms_tok, ans, t1, host_t1, host_t2, h2d):
        t10 = '[ink-trace] {"v":1,"seq":1,"tp":"T10","t_ms":1.0,"req":1,"M":6,"expert_picks":{"t1":%d,"t2":4,"t2_host":4,"t2_uniq":3,"t2_stream":0},' \
              '"placement":{"exp_host_t1":%d,"exp_host_t2":%d,"exp_host":%d},"pcie_bytes":{"expert_t2_stream_h2d":%d,"expert_act":1024},"cpu":{"rings":0,"groups":2,"ms":1.5,"ms_max":1.0}}\n' % (
                  t1, host_t1, host_t2, host_t1 + host_t2, h2d)
        t6 = '[ink-trace] {"v":1,"seq":2,"tp":"T6","t_ms":2.0,"req":1,"kind":"tree","M":6,"ms_verify":40.0}\n'
        t8 = '[ink-trace] {"v":1,"seq":3,"tp":"T8","t_ms":3.0,"req":1,"M":6,"ms_body":30.0,"ms_pre":5.0,"ms_coda":7.0}\n'
        return {"ink-replay.jsonl": json.dumps({"ok": True, "engine_rc": 0, "measure": {"ms_per_token": ms_tok, "read_ms": 300.0, "answers_sha16": ans, "tokens_per_step": 3.3}}) + "\n",
                "leg.err": t10 + t6 + t8}
    def mk_legs(name, M2, spec):
        o = mk(name, M2)
        for lab, files in spec.items():
            for f, t in files.items():
                os.makedirs(os.path.join(o, "legs", lab), exist_ok=True)
                open(os.path.join(o, "legs", lab, f), "w").write(t)
        return o
    M2 = dict(job="t", mode="one-lane", e2=False, kinds={"8k-link-A1": "anchor", "8k-cpu-B1": "lever"}, spill=[dict(name="8k", a=["8k-link-A1"], b=["8k-cpu-B1"], control=True, raw=True, speed=[])])
    sp2 = {"8k-link-A1": seed_leg(20.0, "a" * 16, 10, 100, 20, 2048), "8k-cpu-B1": seed_leg(19.0, "b" * 16, 0, 100, 20, 0)}
    rr, info = one_rows_for(mk_legs("o2a", M2, sp2), S)
    by = {r["row"]: r for r in rr}
    check("onelane2: SPILL row names the host experts now (120), the t1 picks and the RED records", by.get("SPILL 8k", {}).get("exit") == 0 and "host experts now max 120" in by["SPILL 8k"]["verdict"] and "RED link wait" in by["SPILL 8k"]["verdict"] and "RED route counts" in by["SPILL 8k"]["verdict"], by.get("SPILL 8k", {}).get("verdict", "")[:90])
    check("onelane2: a pair gives a RAW percent and no verdict word (19.0 against 20.0 = -5.00 %)", "RAW -5.00" in by.get("PREDCPU 8k", {}).get("verdict", ""), by.get("PREDCPU 8k", {}).get("verdict", "")[:90])
    M3 = dict(M2, spill=[dict(name="8k", a=["8k-link-A1"], b=["8k-cpu-B1"], control=False, raw=True, speed=[])])
    sp3 = {"8k-link-A1": seed_leg(20.0, "a" * 16, 0, 0, 0, 0), "8k-cpu-B1": seed_leg(19.0, "b" * 16, 0, 0, 0, 0)}
    rr, _ = one_rows_for(mk_legs("o2b", M3, sp3), S)
    check("onelane2: a point that must spill, with 0 host experts, is NO DATA (exit 4), not a loss", any(r["row"] == "SPILL 8k" and r["exit"] == 4 for r in rr))
    rr, _ = one_rows_for(mk_legs("o2c", dict(M2, kinds={"8k-link-A1": "anchor"}), {"8k-link-A1": sp2["8k-link-A1"]}), S)
    check("onelane2: a missing leg of a spill point is NO VERDICT (exit 5)", any(r["row"] == "SPILL 8k" and r["exit"] == 5 for r in rr))
    M4 = dict(M2, spill=[dict(name="64k", a=["8k-link-A1"], b=["8k-cpu-B1"], control=False, raw=False, speed=["write64"])])
    rr, _ = one_rows_for(mk_legs("o2d", M4, sp2), S)
    check("onelane2: a speed name with no ABBA block gives no PREDCPU verdict (NO VERDICT, exit 5)", any(r["row"] == "PREDCPU write64" and r["exit"] == 5 for r in rr))
    # JLN (night plan A4): the lever rows of J4+: one pair (raw, report) and one ABBA block
    ML = dict(job="t", mode="one-ink", e2=False, kinds={"lv-x-64k-A": "anchor", "lv-x-64k-B": "lever"}, lever=[dict(name="X 64k", key="X", labs=["lv-x-64k-A", "lv-x-64k-B"], abba=False, metric="write")])
    spl = {"lv-x-64k-A": seed_leg(20.0, "a" * 16, 0, 0, 0, 0), "lv-x-64k-B": seed_leg(18.0, "a" * 16, 0, 0, 0, 0)}
    rr, info = one_rows_for(mk_legs("lv1", ML, spl), S)
    by = {r["row"]: r for r in rr}
    check("lever pair: B 10 % faster than A is a REPORT 'LEVER GAIN' with exit 0 and the value in the prediction keys", by.get("LEVER X 64k", {}).get("exit") == 0 and "LEVER GAIN" in by["LEVER X 64k"]["verdict"] and abs(info["one_values"].get("lever_X_eq_pct", 0) + 10.0) < 1e-6, by.get("LEVER X 64k", {}).get("verdict", "")[:80])
    rr, _ = one_rows_for(mk_legs("lv2", ML, {"lv-x-64k-A": spl["lv-x-64k-A"]}), S)
    check("lever pair: a missing leg is NO VERDICT (exit 5)", any(r["row"] == "LEVER X 64k" and r["exit"] == 5 for r in rr))
    # GAP-LEGS (29 Nov): a state lever (CLKOFF) with no legs is NO DATA; the clock row; the T14 row; the DeepSeek lever rows
    MC = dict(job="t", mode="one-ink", e2=False, kinds={}, lever=[dict(name="CLKOFF 8k", key="CLKOFF_8k", labs=["lv-clkoff-8k-%s" % x for x in ("A1", "B1", "B2", "A2")], abba=True, metric="write", nodata_if_missing=True, clk=True)])
    rr, _ = one_rows_for(mk_legs("ck1", MC, {}), S)
    check("lever CLKOFF: no leg at all is NO DATA (exit 4), not NO VERDICT", any(r["row"] == "LEVER CLKOFF 8k" and r["exit"] == 4 and "not a loss" in r["verdict"] for r in rr), str([r["verdict"][:40] for r in rr if r["row"] == "LEVER CLKOFF 8k"]))
    sck = {l: seed_leg(20.0, "a" * 16, 0, 0, 0, 0) for l in MC["lever"][0]["labs"]}
    for l, (smc, tmp) in {"lv-clkoff-8k-A1": (1500, 60), "lv-clkoff-8k-A2": (1500, 62), "lv-clkoff-8k-B1": (1560, 66), "lv-clkoff-8k-B2": (1560, 68)}.items():
        sck[l]["x.env.gpu"] = "2026/11/29 22:00:01.000, 50.0 W, [N/A], %d MHz, 7001 MHz, %d, 90 %%, 0x0000000000000000, 4, 8\n" % (smc, tmp)
    rr, _ = one_rows_for(mk_legs("ck2", MC, sck), S)
    by = {r["row"]: r for r in rr}
    check("lever CLKOFF: the clock row reads busy SM 1500 -> 1560 MHz (+4.00 %) and the temperature", by.get("CLKOFF 8k clocks", {}).get("exit") == 0 and "+4.00 %" in by["CLKOFF 8k clocks"]["verdict"] and "max A 62, B 68 C" in by["CLKOFF 8k clocks"]["verdict"], by.get("CLKOFF 8k clocks", {}).get("verdict", "")[:120])
    MT = dict(job="t", mode="one-ink", e2=False, kinds={"lv-pxcwt-64k-T": "lever"}, t14=["lv-pxcwt-64k-T"])
    st = {"lv-pxcwt-64k-T": seed_leg(20.0, "a" * 16, 0, 0, 0, 0)}
    st["lv-pxcwt-64k-T"]["leg.err"] += ('[ink-t14] {"tp":"T14","step":1,"M":8,"p0":1,"t1_uniq":10,"rep1":3,"rep4":4,"rep16":5}\n[ink-t14] {"tp":"T14","step":2,"M":8,"p0":2,"t1_uniq":10,"rep1":1,"rep4":2,"rep16":3}\n')
    rr, _ = one_rows_for(mk_legs("t14a", MT, st), S)
    by = {r["row"]: r for r in rr}
    check("T14: r = sum rep1 / sum t1_uniq = 0.200 and PXC-W OPENS at r >= 0.2", "r = 0.200" in by.get("T14 lv-pxcwt-64k-T", {}).get("verdict", "") and "OPENS" in by["T14 lv-pxcwt-64k-T"]["verdict"], by.get("T14 lv-pxcwt-64k-T", {}).get("verdict", "")[:100])
    rr, _ = one_rows_for(mk_legs("t14b", MT, {"lv-pxcwt-64k-T": seed_leg(20.0, "a" * 16, 0, 0, 0, 0)}), S)
    check("T14: no [ink-t14] line is NO VERDICT (exit 5), no guess of r", any(r["row"] == "T14 lv-pxcwt-64k-T" and r["exit"] == 5 for r in rr))
    rr, _ = one_rows_for(mk_legs("t14c", MT, {}), S)
    check("T14: a trace leg that did not run (key not in the binary) is NO DATA (exit 4)", any(r["row"] == "T14 lv-pxcwt-64k-T" and r["exit"] == 4 for r in rr))
    dk = {l: "k1" for l in ("ref", "u1", "u2", "s1", "s2", "p1", "lm", "hs", "lvlq", "lvdf")}
    MD = dict(job="t", mode="one-ds", ds_legs={l: l for l in dk}, equal=[l for l in dk if not l.startswith("lv")], open_in=[l for l in dk if l not in ("ref", "u1", "u2") and not l.startswith("lv")], same_config=["s1", "s2", "lm", "hs", "u1", "u2"], sweeps=[],
              ds_lever=[dict(name="LANEIQK", key="LANEIQK", leg="lvlq", kind="sweep", ident="equal", parse="lv-laneiqk-sweep.parse.json"), dict(name="DEFER", key="DEFER", leg="lvdf", kind="sweep", ident="report", parse="lv-defer-sweep.parse.json"),
                        dict(name="READSPLIT", key="READSPLIT", leg="lvrs", kind="ctx", ident="equal", ctx=["spillctx-lv-readsplit-A.json", "spillctx-lv-readsplit-B.json"])])
    fd = dsfiles(dk, opens={l: (0 if l in ("ref", "u1", "u2") else 1) for l in dk})
    fd["a.json"]["legs"]["lvdf"]["key"] = "k9"
    fd["lv-laneiqk-sweep.parse.json"] = {"tps": [[25.0, 25.5, 25.5, 25.0]]}
    fd["lv-defer-sweep.parse.json"] = {"tps": [[25.0, 24.0, 24.0, 25.0]]}
    rr, info = one_rows_for(mk("dl1", MD, fd), S)
    by = {r["row"]: r for r in rr}
    check("DeepSeek lever: LANEIQK answer PASS (equal to s1); DEFER answer is a REPORT 'differ' (exit 0, not a FAIL)", by.get("LEVER ds LANEIQK answer", {}).get("exit") == 0 and "PASS" in by["LEVER ds LANEIQK answer"]["verdict"] and by.get("LEVER ds DEFER answer", {}).get("exit") == 0 and "differ" in by["LEVER ds DEFER answer"]["verdict"], str((by.get("LEVER ds DEFER answer") or {}).get("verdict"))[:90])
    check("DeepSeek lever: the sweep rows exist (LEVER ds LANEIQK ...) and READSPLIT with no 111K pair is NO VERDICT (exit 5: its answer leg is missing = NO DATA exit 4 first)",
          any(r["row"].startswith("LEVER ds LANEIQK") and "dsv41-v1" in r["row"] for r in rr) and by.get("LEVER ds READSPLIT answer", {}).get("exit") == 4 and by.get("LEVER ds READSPLIT read 111K", {}).get("exit") == 4, str(sorted(k for k in by if "ds " in k))[:200])
    ML2 = dict(job="t", mode="one-ink", e2=False, kinds={}, lever=[dict(name="OFFSW-g1 8k", key="OFFSW-g1_8k", labs=["lv-offsw-b1-8k-A1", "lv-offsw-g1-8k-B", "lv-offsw-b1-8k-A2"], abba=False, tier2=True, metric="write")])
    sp4 = {"lv-offsw-b1-8k-A1": seed_leg(20.0, "a" * 16, 0, 0, 0, 0), "lv-offsw-g1-8k-B": seed_leg(18.0, "a" * 16, 0, 0, 0, 0), "lv-offsw-b1-8k-A2": seed_leg(20.2, "a" * 16, 0, 0, 0, 0)}
    rr, info = one_rows_for(mk_legs("t2a", ML2, sp4), S)
    by = {r["row"]: r for r in rr}
    check("tier 2 lever: one B leg 10.4 % under the mean of the 2 shared A legs is SCREEN-GAIN (exit 0, never ADOPT) with the A spread and the next step", by.get("LEVER OFFSW-g1 8k", {}).get("exit") == 0 and "SCREEN-GAIN" in by["LEVER OFFSW-g1 8k"]["verdict"] and "A spread" in by["LEVER OFFSW-g1 8k"]["verdict"] and "ADOPT" in by["LEVER OFFSW-g1 8k"]["verdict"] and "queue ONE full ABBA" in by["LEVER OFFSW-g1 8k"]["verdict"], by.get("LEVER OFFSW-g1 8k", {}).get("verdict", "")[:90])
    sp5 = dict(sp4); sp5.pop("lv-offsw-b1-8k-A2")
    rr, _ = one_rows_for(mk_legs("t2b", ML2, sp5), S)
    sp7 = {k: dict(v) for k, v in sp4.items()}
    sp7["lv-offsw-b1-8k-A1"]["x.env.gpu"] = "2026/11/30 01:00:01.000, 50.0 W, [N/A], 1500 MHz, 7001 MHz, 60, 90 %, 0x0000000000000000, 4, 8\n"
    sp7["lv-offsw-b1-8k-A2"]["x.env.gpu"] = "2026/11/30 01:00:01.000, 50.0 W, [N/A], 1600 MHz, 7001 MHz, 60, 90 %, 0x0000000000000000, 4, 8\n"
    rr, _ = one_rows_for(mk_legs("t2clk", ML2, sp7), S)
    check("tier 2 lever (way 2 rule 3): shared A legs at 1500 and 1600 MHz busy clock (6.7 %) are SCREEN-VOID (exit 4), a clock check before the speed", any(r["row"] == "LEVER OFFSW-g1 8k" and r["exit"] == 4 and "busy SM clocks of the two shared A legs" in r["verdict"] for r in rr))
    sp6 = dict(sp4); sp6["lv-offsw-b1-8k-A2"] = seed_leg(24.0, "a" * 16, 0, 0, 0, 0)
    rr, _ = one_rows_for(mk_legs("t2c", ML2, sp6), S)
    check("tier 2 lever: shared A legs that differ by 20 % are SCREEN-VOID (exit 4, the drift gate)", any(r["row"] == "LEVER OFFSW-g1 8k" and r["exit"] == 4 and "SCREEN-VOID" in r["verdict"] for r in rr))
    rr, _ = one_rows_for(mk_legs("t2d", ML2, sp5), S)
    check("tier 2 lever: a missing shared A leg is NO VERDICT (exit 5)", any(r["row"] == "LEVER OFFSW-g1 8k" and r["exit"] == 5 for r in rr))
    MPL = dict(job="t", mode="one-ds", ds_legs={"s1": "s1", "lvrs": "lvrs"}, equal=["s1"], open_in=[], same_config=[], sweeps=[], ds_lever=[dict(name="READSPLIT", key="READSPLIT", leg="lvrs", kind="t1", ident="equal", tier=1, bases=["s1", "s2"], pairlane=True)])
    fpl = dsfiles({"s1": "k1", "lvrs": "k1"}); fpl["a.s1.steps.csv"] = "# h\n"
    fpl["a.lvrs.engine.log"] += '[one-core] STATE {"v":1,"tp":"STATE","n":1,"bad":0,"dropped":0,"g":{"pair_lane":{"rates":"1.2,1.1e+07,0.05,0.02,900000,0.03,1.6","source":"profile"}}}\n'
    rr, _ = one_rows_for(mk("pl1", MPL, fpl), S)
    by = {r["row"]: r for r in rr}
    check("pair lane STATE: 7 rates and source=profile is PASS (exit 0)", by.get("LEVER ds READSPLIT STATE pair_lane", {}).get("exit") == 0 and "PASS" in by["LEVER ds READSPLIT STATE pair_lane"]["verdict"], by.get("LEVER ds READSPLIT STATE pair_lane", {}).get("verdict", "")[:80])
    fpl2 = dsfiles({"s1": "k1", "lvrs": "k1"}); fpl2["a.s1.steps.csv"] = "# h\n"
    fpl2["a.lvrs.engine.log"] += '[one-core] STATE {"v":1,"tp":"STATE","n":1,"bad":0,"dropped":0,"g":{"pair_lane":{"rates":"1.2,1.1e+07,0.05,0.02,900000,0.03,1.6","source":"env"}}}\n'
    rr, _ = one_rows_for(mk("pl2", MPL, fpl2), S)
    by = {r["row"]: r for r in rr}
    check("pair lane STATE: a wrong source or fewer than 7 rates is VOID (exit 4), no speed row", by.get("LEVER ds READSPLIT STATE pair_lane", {}).get("exit") == 4 and "LEVER ds READSPLIT effect" not in by)
    # architect ruling 72 (30 Nov 02:51): a pair-lane row with BOUND rates (STATE pair_lane field bound=): GAIN valid with the mark BOUND-RATES; LOSS or no gain = NOVERDICT-RATES; the answer row never changes
    stpb = lambda ms: "# h\n" + "".join("1.%d,0,%d,plain,0,0,0,1,%.2f,0\n" % (i, i, ms) for i in range(60))

    def plb(tag, key, ms, bound):
        f = dsfiles({"s1": "k1", "lvrs": key}); f["a.s1.steps.csv"] = stpb(50.0); f["a.lvrs.steps.csv"] = stpb(ms)
        f["a.lvrs.engine.log"] += '[one-core] STATE {"v":1,"tp":"STATE","n":1,"bad":0,"dropped":0,"g":{"pair_lane":{"rates":"1.2,1.1e+07,0.05,0.02,900000,0.03,1.6","source":"profile"%s}}}\n' % (',"bound":"%s"' % bound if bound is not None else "")
        rr, _ = one_rows_for(mk(tag, MPL, f), S)
        return {r["row"]: r for r in rr}
    by = plb("bd1", "k1", 45.0, "t_row,t_link"); e = by.get("LEVER ds READSPLIT effect", {})
    check("ruling 72: bound rates + GAIN (SCREEN-GAIN) is valid with the mark BOUND-RATES (exit 0)", e.get("exit") == 0 and e.get("verdict", "").startswith("BOUND-RATES (t_row,t_link): SCREEN-GAIN"), e.get("verdict", "")[:70])
    check("ruling 72: the STATE row names the bound rates (bound=t_row,t_link)", "bound=t_row,t_link" in by.get("LEVER ds READSPLIT STATE pair_lane", {}).get("verdict", ""))
    by = plb("bd2", "k1", 55.0, "t_row,t_link"); e = by.get("LEVER ds READSPLIT effect", {})
    check("ruling 72: bound rates + LOSS (SCREEN-LOSS) is NOVERDICT-RATES (exit 4), not a loss", e.get("exit") == 4 and e.get("verdict", "").startswith("NOVERDICT-RATES") and "SCREEN-LOSS" in e.get("verdict", ""), e.get("verdict", "")[:70])
    by = plb("bd3", "k1", 50.0, "t_row,t_link"); e = by.get("LEVER ds READSPLIT effect", {})
    check("ruling 72: bound rates + no gain (SCREEN-EQ) is NOVERDICT-RATES (exit 4)", e.get("exit") == 4 and e.get("verdict", "").startswith("NOVERDICT-RATES") and "SCREEN-EQ" in e.get("verdict", ""), e.get("verdict", "")[:70])
    by = plb("bd4", "k1", 55.0, None); e = by.get("LEVER ds READSPLIT effect", {})
    check("ruling 72: measured rates (no bound field) keep the plain word SCREEN-LOSS (exit 0, no mark)", e.get("exit") == 0 and e.get("verdict", "").startswith("SCREEN-LOSS") and "BOUND-RATES" not in e.get("verdict", ""), e.get("verdict", "")[:70])
    by = plb("bd5", "k2", 55.0, "t_row,t_link")
    check("ruling 72: answers differ (a class A gate) stays FAIL exit 1 with bound rates: the answer row is not changed", by.get("LEVER ds READSPLIT answer", {}).get("exit") == 1 and "NOVERDICT" not in by.get("LEVER ds READSPLIT answer", {}).get("verdict", ""))
    by = plb("bd6", "k1", 45.0, "t_row,foo"); e = by.get("LEVER ds READSPLIT effect", {})
    check("ruling 72: an unknown name in bound= is ignored (only the 7 rate names count): bound t_row", e.get("verdict", "").startswith("BOUND-RATES (t_row): "), e.get("verdict", "")[:60])
    # B15 off-switch groups: kind t1 (answer leg + plain-step median against the reference leg lm)
    dk2 = {l: "k1" for l in ("ref", "u1", "u2", "s1", "s2", "p1", "lm", "hs", "lvo1", "lvo2")}
    MO = dict(job="t", mode="one-ds", ds_legs={l: l for l in dk2}, equal=[l for l in dk2 if not l.startswith("lvo")], open_in=[l for l in dk2 if l not in ("ref", "u1", "u2") and not l.startswith("lvo")], same_config=["s1", "s2", "lm", "hs", "u1", "u2"], sweeps=[],
              ds_lever=[dict(name="OFFSW-g1", key="OFFSW-g1", leg="lvo1", kind="t1", ident="report", base="lm"), dict(name="OFFSW-g2", key="OFFSW-g2", leg="lvo2", kind="t1", ident="report", base="lm"), dict(name="OFFSW-g3", key="OFFSW-g3", leg="lvo3", kind="t1", ident="report", base="lm")])
    fo = dsfiles(dk2, opens={l: (0 if l in ("ref", "u1", "u2") else 1) for l in dk2})
    fo["a.json"]["legs"]["lvo2"]["key"] = "k7"
    for d_ in MO["ds_lever"]:
        d_["bases"] = ["lm", "lm2"]
    fo["a.json"]["legs"]["lm2"] = {"key": "k1"}
    stp = lambda ms: "# h\n" + "".join("1.%d,0,%d,plain,0,0,0,1,%.2f,0\n" % (i, i, ms) for i in range(60))
    fo["a.lm.steps.csv"] = stp(50.0); fo["a.lm2.steps.csv"] = stp(50.0); fo["a.lvo1.steps.csv"] = stp(45.0); fo["a.lvo2.steps.csv"] = stp(50.1)
    rr, _ = one_rows_for(mk("of1", MO, fo), S)
    by = {r["row"]: r for r in rr}
    check("off-switch group: a faster median (-10 %) is SCREEN-GAIN and an equal median is SCREEN-EQ (exit 0 both)", "SCREEN-GAIN" in by.get("LEVER ds OFFSW-g1 effect", {}).get("verdict", "") and "SCREEN-EQ" in by.get("LEVER ds OFFSW-g2 effect", {}).get("verdict", "") and by["LEVER ds OFFSW-g1 effect"]["exit"] == 0, by.get("LEVER ds OFFSW-g1 effect", {}).get("verdict", "")[:70])
    check("off-switch group: a different answer key is a REPORT (exit 0), a group that did not run is NO DATA (exit 4)", by.get("LEVER ds OFFSW-g2 answer", {}).get("exit") == 0 and "differ" in by["LEVER ds OFFSW-g2 answer"]["verdict"] and by.get("LEVER ds OFFSW-g3 effect", {}).get("exit") == 4)
    # JLN (night plan A5): family one-ds-spill and mode one-ds-oldfork on seeded folders
    check("family: mode one-ds-spill is the family one-ds-spill before one-ds; one-ds-oldfork is one-ds", one_family("one-ds-spill") == "one-ds-spill" and one_family("one-ds-oldfork") == "one-ds" and one_family("one-ds") == "one-ds")
    rr, _ = one_rows_for(mk("fo1", dict(job="t", mode="one-ds-oldfork", oldfork=[{"name": "Coder set tok/s a session", "expect_gain": True}]), {"oldfork.json": {"Coder set tok/s a session": {"tps": [[27.8, 27.9, 27.9, 27.8]]}}}), S)
    check("one-ds-oldfork: only the old-fork rows (no a.json rows): NOLOSS PASS at 1 block with the bar 2.93 %", [r["row"] for r in rr if r["row"].startswith("OLDFORK")] == ["OLDFORK Coder set tok/s a session"] and not any(r["row"].startswith("DS legs") for r in rr) and all(r["exit"] == 0 for r in rr if r["row"].startswith("OLDFORK")), str([(r["row"], r["exit"]) for r in rr]))
    # ruling 84 (pin N3b): the plain step ms row of mode one-ds-oldfork: lower is better, the A side must reproduce the record 45.53 ms
    def stepf(tag, blk):
        r_, _ = one_rows_for(mk(tag, dict(job="t", mode="one-ds-oldfork", oldfork=[{"name": "plain step ms", "expect_gain": False, "metric": "ms"}]), {"oldfork.json": {"plain step ms": {"ms": blk}}}), S)
        return [x for x in r_ if x["row"] == "OLDFORK plain step ms"]
    r_ = stepf("st1", [[45.5, 45.6, 45.4, 45.5]])
    check("plain step ms: B equal to A (45.5 ms, record 45.53) is NOLOSS PASS (exit 0, not 'no gain': a step row expects no gain)", len(r_) == 1 and r_[0]["exit"] == 0 and r_[0]["verdict"].startswith("NOLOSS PASS: "), str(r_)[:120])
    r_ = stepf("st2", [[45.5, 48.0, 48.0, 45.5]])
    check("plain step ms: B slower by 5.5 % (lower is better) is LOSS (exit 1)", len(r_) == 1 and r_[0]["exit"] == 1 and r_[0]["verdict"].startswith("LOSS"), str(r_)[:120])
    r_ = stepf("st3", [[45.5, 43.0, 43.0, 45.5]])
    check("plain step ms: B faster by 5.5 % is GAIN (exit 0)", len(r_) == 1 and r_[0]["exit"] == 0 and r_[0]["verdict"].startswith("GAIN"), str(r_)[:120])
    r_ = stepf("st4", [[52.0, 52.0, 52.0, 52.0]])
    check("plain step ms: a seeded wrong A median (52 ms, +14 % from the record 45.53) gives NO DATA (exit 4), no verdict", len(r_) == 1 and r_[0]["exit"] == 4 and "another box state" in r_[0]["verdict"], str(r_)[:120])
    rr, _ = one_rows_for(mk("st5", dict(job="t", mode="one-ds-oldfork", oldfork=[{"name": "plain step ms", "expect_gain": False, "metric": "ms"}]), {"oldfork.json": {"plain step ms": {"tps": [[1, 1, 1, 1]]}}}), S)
    check("plain step ms: a file with blocks under tps only (no ms) is NO VERDICT (exit 5)", [x["exit"] for x in rr if x["row"] == "OLDFORK plain step ms"] == [5])
    rr, _ = one_rows_for(mk("st6", dict(job="t", mode="one-ds-oldfork", oldfork=[{"name": "dsv41-v1 replay tok/s", "expect_gain": True}, {"name": "plain step ms", "expect_gain": False, "metric": "ms"}]),
                            {"oldfork.json": {"dsv41-v1 replay tok/s": {"tps": [[25.4, 23.0, 23.0, 25.4]]}, "plain step ms": {"ms": [[45.5, 45.5, 45.5, 45.5]]}}}), S)
    by_ = {x["row"]: x for x in rr}
    check("oldfork-v1 rows: the v1 tok/s row stays higher-is-better (23.0 against 25.4 tok/s = LOSS) beside the step row", by_.get("OLDFORK dsv41-v1 replay tok/s", {}).get("exit") == 1 and by_.get("OLDFORK plain step ms", {}).get("exit") == 0)
    spill_keys = {l: "k1" for l in ("ref", "a1", "a2", "b1", "b2", "m1", "m2")}
    MS = dict(job="t", mode="one-ds-spill", ds_legs={l: l for l in spill_keys}, equal=list(spill_keys), open_in=[l for l in spill_keys if l != "ref"], same_config=["a1", "a2"], sweeps=[],
              members=[{"name": "huge", "leg": "m1", "group": "huge"}, {"name": "route", "leg": "m2", "group": "route"}], pairs=[["a1", "b1"], ["a2", "b2"]], repeat=[["a1", "a2"], ["b1", "b2"]],
              v1_parse="spillv1.parse.json", ctx=["spillctx-A.json", "spillctx-B.json"], sess=["sess-A.json", "sess-B1.json", "sess-B2.json"])
    fs = dsfiles(spill_keys, opens={l: (0 if l == "ref" else 1) for l in spill_keys})
    for l in ("m1", "m2"):
        fs["a.%s.engine.log" % l] += '[one-core] STATE {"huge": {"via": "one"}, "route": {"via": "one"}}\n'
    def steps(ms):
        return "# h\n" + "".join("1.%d,0,%d,plain,0,0,0,1,%.2f,0\n" % (i, i, ms) for i in range(60))
    for l, ms in (("a1", 50.0), ("a2", 50.0), ("b1", 49.0), ("b2", 49.0), ("m1", 49.9), ("m2", 45.0)):
        fs["a.%s.steps.csv" % l] = steps(ms)
    fs["spillv1.parse.json"] = {"tps": [[25.0, 25.1, 25.1, 25.0]], "legs": [{"side": 2, "tps": 24.5}]}
    fs["spillctx-A.json"] = {"read_tps": 900.0, "answer_tps": 18.0}; fs["spillctx-B.json"] = {"read_tps": 910.0, "answer_tps": 18.1}
    rr, info = one_rows_for(mk("sp1", MS, fs), S)
    by = {r["row"]: r for r in rr}
    check("one-ds-spill: IDENT, REPEAT, COVER of both members, ROBUST and the v1 block are PASS (exit 0)", all(by.get(k, {}).get("exit") == 0 for k in ("IDENT ds", "REPEAT ds a1/a2", "REPEAT ds b1/b2", "COVER huge", "COVER route", "ROBUST ds", "SPILL v11 against v10 (dsv41-v1 split)".replace("SPILL v11", "SPILL v11"))) if "SPILL v11 against v10 (dsv41-v1 split)" in by else all(by.get(k, {}).get("exit") == 0 for k in ("IDENT ds", "REPEAT ds a1/a2", "COVER huge", "COVER route", "ROBUST ds")), str(sorted((k, v["exit"]) for k, v in by.items())))
    check("one-ds-spill: the effect rows name RECORD ONLY for the huge member (-0.2 %) and EFFECT faster for the route member (-10 %)", "RECORD ONLY" in by.get("EFFECT huge", {}).get("verdict", "") and "EFFECT faster" in by.get("EFFECT route", {}).get("verdict", ""), by.get("EFFECT huge", {}).get("verdict", "")[:40] + " | " + by.get("EFFECT route", {}).get("verdict", "")[:40])
    check("one-ds-spill: no 2-session block is NO DATA (exit 4), not a loss", by.get("SPILL sessions", {}).get("exit") == 4)
    fs2 = dict(fs); fs2["a.m1.engine.log"] = fs["a.m1.engine.log"].replace("[one-core] STATE", "[x] STATE")
    rr, _ = one_rows_for(mk("sp2", MS, fs2), S)
    check("one-ds-spill: a member with no STATE record is NO VERDICT (exit 5), no default", any(r["row"] == "COVER huge" and r["exit"] == 5 for r in rr))
    shutil.rmtree(T, ignore_errors=True)
    print("SELFTEST5 %d PASS / %d FAIL / %d SKIP" % (len(ok), len(bad), len(skip)))
    return 0 if not bad else 1


ADAPTERS = {"b143": adapter_b143, "b138": adapter_b138, "b144": adapter_b144, "b141": adapter_b141, "b126": adapter_b126, "b149": adapter_b149,
            "b152": adapter_b152, "b130": adapter_b130, "b137": adapter_b137, "b143r3": adapter_b143, "b145": adapter_b145, "b133": adapter_b133}


def detect_family(out, fam):
    if fam:
        return fam
    base = os.path.basename(os.path.normpath(out))
    for key, f in FAMILY_KEYS:
        if key in base:
            return f
    raise ToolFault("cannot detect the job family from the folder name %s (use --family)" % base)


def build(out, fam, script):
    script = script or DESK_SCRIPTS.get(fam)
    if fam in ("b139oc2", "b139oc3"):
        return adapter_b139(out, script, fam[4:]), script
    if fam in ADAPTERS:
        return ADAPTERS[fam](out, script), script
    raise ToolFault("no adapter for family %s" % fam)


# ---------------------------------------------------------------- the log (addendum 3 verdict of the job)
def log_scan(paths, rx):
    hits, jv = [], []
    for p in paths:
        try:
            for l in open(p, encoding="utf-8", errors="replace"):
                l = l.rstrip("\n")
                if l.startswith("JOB VERDICT") or l.startswith("GATE VERDICT"):
                    jv.append(l)
                if rx and re.search(rx, l):
                    hits.append(l)
        except OSError:
            pass
    return hits, jv


def num_after(text, label):
    mm = re.search(r"(?<![A-Za-z])" + re.escape(label) + r" ([+-]?[\d.]+) %", text)
    return float(mm.group(1)) if mm else None


def a3_word(line):   # the earliest verdict word of the line (the longest word at the same place)
    best = None
    for w in ("NOLOSS PASS", "NO VERDICT", "NO DATA", "NODATA", "GAIN", "LOSS", "FAIL", "PASS", "FAULT"):
        mm = re.search(r"(?<![A-Z/])%s(?![A-Z0-9/])" % w, line)
        if mm and (best is None or mm.start() < best[0]):
            best = (mm.start(), w)
    return "?" if best is None else ("NO DATA" if best[1] == "NODATA" else best[1])


# ---------------------------------------------------------------- main scoring
def f2(x, fmt="%.2f"):
    return (fmt % x) if isinstance(x, (int, float)) else "-"


def row_combine(exits):
    if 5 in exits:
        return "NO VERDICT", 5
    if 1 in exits:
        return "FAIL", 1
    if 4 in exits:
        return "NO DATA", 4
    return "PASS", 0


def rescore(out, fam=None, script=None, logs=()):
    fam = detect_family(out, fam)
    LOGS[:] = list(logs)
    A, script = build(out, fam, script)
    job = os.path.basename(os.path.dirname(os.path.normpath(out))) or os.path.basename(out)
    res = dict(tool="rescore_a4.py v2", rule="%s (sha16 %s) addendum 4" % (RULE_FILE, RULE_SHA16), tag=TAG, job=job, result_dir=out,
               family=A["family"], job_script=script, consts=A["consts"], const_src=A["src"], model=A["model"], fans=A["fans"], rows=[])
    chk = [os.path.join(out, f) for f in A["checks_files"]]
    srcs = [p for p in list(logs) + chk if os.path.isfile(p)]
    res["log_files"] = srcs
    lines, jv_all = [], set()
    for P in A["parts"]:
        r4 = score_part(A, P, "a4")
        r3 = score_part(A, P, "job")
        hits, jv = log_scan(srcs, P.get("logrx"))
        jv_all |= set(jv)
        r4["a3_recompute"] = {k: r3.get(k) for k in ("verdict", "exit", "mean_eq", "mean_raw", "NULL", "NULL_m", "m", "bar", "bar_nl")}
        r4["a3_log_lines"] = hits[:3]
        r4["a3_log_word"] = a3_word(hits[0]) if hits else "no log line"
        lg = num_after(hits[0], P.get("lognum", "mean EQ")) if hits else None
        me3 = r3.get("mean_eq")
        if lg is not None and me3 is not None:
            r4["adapter_check"] = "MATCH" if abs(lg - round(me3, 2)) <= 0.011 else "MISMATCH (log %+.2f, recompute %+.2f)" % (lg, me3)
        else:
            r4["adapter_check"] = "no log number (log %s, recompute %s)" % (lg, f2(me3))
        res["rows"].append(r4)
        bl = []
        for b in r4["blocks"]:
            if b.get("classes"):
                bl.append("%s: f %s MHz, class %s, A1-A2 %s %%, B1-B2 %s %%, TOL %s %% (%s), legs %s s: %s" % (
                    b["name"], "/".join(("%.0f" % b["legs"][rr]["f"]) if b["legs"].get(rr) else "-" for rr in ("A1", "B1", "B2", "A2")), " ".join(b["classes"]),
                    f2(b["dfA"]), f2(b.get("dfB")), f2(b["tol"], "%.1f"), b.get("tol_why") or "-",
                    "/".join(("%.0f" % b["legs"][rr]["dur_s"]) if (b["legs"].get(rr) and b["legs"][rr].get("dur_s") is not None) else "?" for rr in ("A1", "B1", "B2", "A2")),
                    "VALID" if b["valid"] else "INVALID (%s)" % "; ".join(b["why"])))
            else:
                bl.append("%s: INVALID (%s)" % (b["name"], "; ".join(b["why"])))
        line = "%s %s | %s: %s exit %d | mean EQ %s %%, mean RAW %s %%, S %s %% (q %s), m %d, SE %s %%, c %s, bar %s %%, bar_nl %s %%, k %s, k_SM %s; class %s at %s MHz" % (
            job, P["name"], TAG, r4["verdict"], r4["exit"], f2(r4.get("mean_eq"), "%+.2f"), f2(r4.get("mean_raw"), "%+.2f"), f2(r4.get("S")),
            r4.get("q", "-"), r4["m"], f2(r4.get("SE")), f2(r4.get("c"), "%.1f"), f2(r4.get("bar"), "%.3f"), f2(r4.get("bar_nl"), "%.3f"),
            f2(r4.get("k"), "%.3f"), f2(r4.get("k_sm"), "%.3f"), "+".join(r4.get("classes") or ["-"]), f2(r4.get("fm"), "%.0f"))
        line += " | blocks: " + " || ".join(bl)
        line += " | addendum 3 recompute (job TOL): %s, mean EQ %s %%, NULL_m %s %% | addendum 3 log: %s | adapter check: %s" % (
            r3["verdict"], f2(me3, "%+.2f"), f2(r3.get("NULL_m")), (hits[0][:240] if hits else "no row line in %s" % srcs), r4["adapter_check"])
        lines.append(line)
    res["job_verdict_lines"] = sorted(jv_all)
    rows = {}
    for r in res["rows"]:
        rows.setdefault(r["row"], []).append(r)
    res["job_rows"] = []
    for name, rs in rows.items():
        w, x = row_combine([r["exit"] for r in rs])
        w3, x3 = row_combine([r["a3_recompute"]["exit"] for r in rs])
        res["job_rows"].append(dict(row=name, a4=w, a4_exit=x, a3_recompute=w3, a3_exit=x3, parts=[r["part"] for r in rs]))
        if len(rs) > 1:
            lines.append("%s ROW %s (%s): %s exit %d (parts %s) | addendum 3 recompute: %s" % (job, name, TAG, w, x, ", ".join("%s %s" % (r["part"], r["exit"]) for r in rs), w3))
    w, x = row_combine([r["a4_exit"] for r in res["job_rows"]])
    res["speed_rows_verdict"] = dict(word=w, exit=x)
    lines.append("%s JOB SPEED ROWS (%s): %s exit %d (speed rows only; the other rows keep the job verdict) | original: %s" % (
        job, TAG, w, x, " / ".join(res["job_verdict_lines"] or ["no JOB VERDICT line read"])))
    return res, lines


def write_summary(outdir):
    rows = []
    for p in sorted(glob.glob(os.path.join(outdir, "*.a4.json"))):
        j = json.load(open(p))
        for r in j["rows"]:
            rows.append((j["job"], r["part"], r.get("a3_log_word", "?"), r["a3_recompute"]["verdict"].split(" (")[0], r["verdict"].split(" (")[0], r["exit"],
                         f2(r.get("S")), f2(r.get("SE")), r["m"], r.get("adapter_check", "-").split(" (")[0]))
    def dec(word, x=None):   # 0 pass, 1 loss / fail, 4 no data
        if x is not None:
            return x
        return 4 if word == "NO DATA" else (1 if word in ("LOSS", "FAIL") else (0 if word in ("PASS", "NOLOSS PASS", "GAIN") else None))
    ch = [r for r in rows if dec(r[2]) is not None and dec(r[2]) != r[5]]
    L = ["# Addendum 4 re-score: summary", "",
         "Tool: `~/or-work/rescore-a4/rescore_a4.py` (v2). Rule: %s (sha16 %s), addendum 4. Written %s by `rescore_a4.py --summary`." % (
             RULE_FILE, RULE_SHA16, datetime.datetime.now().strftime("%Y-%m-%d %H:%M")),
         "The addendum 3 verdict is the verdict word of the row line in the job log. The job verdict of record does not change; the addendum 4 verdict is a second line.", "",
         "| Job | Row | Addendum 3 (log) | Addendum 3 (recompute) | Addendum 4 | Exit | S % | SE % | m | Adapter check |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append("| %s | %s | %s | %s | %s | %d | %s | %s | %d | %s |" % r)
    L += ["", "Rows with a changed decision (PASS / LOSS / NO DATA, log against addendum 4): %d" % len(ch)]
    for r in ch:
        L.append("- %s %s: addendum 3 %s, addendum 4 %s (S %s %%, SE %s %%, m %d)" % (r[0], r[1], r[2], r[4], r[6], r[7], r[8]))
    open(os.path.join(outdir, "SUMMARY.md"), "w").write("\n".join(L) + "\n")
    return len(rows), len(ch)


# ---------------------------------------------------------------- selftest
def _mk_env(path, f, n_busy, bits, dur_s, t0=datetime.datetime(2026, 11, 29, 9, 0, 0)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        for i in range(int(round(dur_s)) + 1):
            busy = 2 <= i < 2 + n_busy
            fh.write("%s, 95.0 W, [N/A], %d MHz, 7001 MHz, 70, %d %%, 0x%016X, 4, 8\n" % (
                (t0 + datetime.timedelta(seconds=i)).strftime("%Y/%m/%d %H:%M:%S.000"), int(round(f)) if busy else 1965, 99 if busy else 0, bits if busy else 0x24))


def _selftest():
    import tempfile
    ok, bad = [], []

    def check(name, cond, info=""):
        (ok if cond else bad).append(name)
        print("%s %s %s" % ("PASS" if cond else "FAIL", name, info))

    rng = random.Random(20261129)
    small = [rng.gauss(0, 0.3) for _ in range(2)]
    # 1. rule branches
    w = a4_verdict(5.0, 4.0, small, 1, 2, 2.24, 2.24, 1.0); check("branch LOSS", w[1] == 1, w[0])
    w = a4_verdict(-5.0, -4.0, small, 1, 2, 2.24, 2.24, 1.0); check("branch GAIN", w[1] == 0 and w[0].startswith("GAIN"), w[0])
    w = a4_verdict(0.3, 0.2, small, 1, 2, 2.24, 2.24, 1.0); check("branch NOLOSS PASS", w[1] == 0 and w[0] == "NOLOSS PASS", w[0])
    w = a4_verdict(0.05, 0.1, [4.0, -3.5], 1, 2, 2.24, 2.24, 1.0); check("branch NO DATA SE > bar/k, mean EQ near 0", w[1] == 4, "%s S %.2f SE %.2f" % (w[0], w[2], w[4]))
    w = a4_verdict(0.5, 0.4, [2.5, 2.6], 1, 2, 2.24, 2.24 / 1.353, 0.832)
    check("branch NO DATA bar/k < SE <= bar (class T k 1.353)", w[1] == 4 and 2.24 / 1.353 < w[4] <= 2.24, "%s SE %.2f" % (w[0], w[4]))
    w = a4_verdict(0.5, 0.4, [2.5, 2.6], 1, 2, 2.24, 2.24, 1.0); check("the same legs in class N (k 1) -> NOLOSS PASS", w[1] == 0, w[0])
    w = a4_verdict(5.0, -0.1, small, 1, 2, 2.24, 2.24, 1.0); check("EQ loss with RAW <= 0 -> 4", w[1] == 4, w[0])
    w = a4_verdict(5.0, 4.0, [3.0, 3.0], 1, 2, 2.24, 2.24, 1.0); check("EQ loss <= c x SE -> 4", w[1] == 4, "%s c*SE %.2f" % (w[0], w[5] * w[4]))
    w = a4_verdict(2.0, 1.0, small, 1, 1, 2.24, 2.24, 1.0); check("fewer than 2 valid B legs -> 4", w[1] == 4, w[0])
    for m, cse in ((1, "5.6"), (2, "3.3")):
        w = a4_verdict(3.05, 3.05, [0.37, 3.74], m, 2 * m, 2.24, 2.24, 1.0)
        check("b133-1 shape m %d -> NO DATA" % m, w[1] == 4 and "%.2f" % w[2] == "1.88" and "%.1f" % (w[5] * w[4]) == cse, "%s S %.2f SE %.2f c*SE %.1f" % (w[0], w[2], w[4], w[5] * w[4]))
    check("c 3.0 at m 1, 2.5 at m 2 and 3", a4_noise([1, 1], 1)[3] == 3.0 and a4_noise([1, 1], 2)[3] == 2.5 and a4_noise([1, 1], 3)[3] == 2.5)
    S, q, SE, c = a4_noise([1.0, 2.0], 2, "ABA"); check("ABA SE = S x sqrt(1.5) / sqrt(m)", abs(SE - S * math.sqrt(1.5) / math.sqrt(2)) < 1e-12)
    lo = a4_noise([3.83, 0.0, 3.01, 0.0], 2)[2]; hi = a4_noise([3.83, 3.83, 3.01, 3.01], 2)[2]
    check("Fable b139oc2 SE range 1.22 .. 1.72", "%.2f" % lo == "1.22" and "%.2f" % hi == "1.72", "lo %.3f hi %.3f" % (lo, hi))
    w = a4_verdict(-0.03, -0.03, [3.83, 0.0, 3.01, 0.0], 2, 4, 1.585, 1.585, 1.0); check("Fable b139oc2 at SE 1.22: NOLOSS PASS", w[1] == 0, w[0])
    w = a4_verdict(-0.03, -0.03, [3.83, 3.83, 3.01, 3.01], 2, 4, 1.585, 1.585, 1.0); check("Fable b139oc2 at SE 1.72: NO DATA", w[1] == 4, w[0])
    F0 = 1728.7
    kr, kw, k64 = kfit(206.9, 3808.5, F0), kfit(15.183, 19.645, F0), (lambda f: 0.7585 + 0.2415 * F0 / f)
    check("addendum 1 k_read 1.593 / 1.435", "%.3f" % kr(1063.4) == "1.593" and "%.3f" % kr(1184.8) == "1.435")
    check("addendum 1 k 8K write 1.259 at 1184.8", "%.3f" % kw(1184.8) == "1.259")
    check("addendum 1 k 64K write 1.151 at 1063.4", "%.3f" % k64(1063.4) == "1.151")
    sw = share(15.183, 19.645, F0); ksm = sw(F0) / sw(1064.0)
    check("addendum 2 b152 k 1.352, k_SM 0.832 at 1064", abs(kw(1064.0) - 1.353) < 0.0015 and "%.3f" % ksm == "0.832", "k %.4f k_SM %.4f" % (kw(1064.0), ksm))
    w = a4_verdict(2.0, 2.0, small, 1, 2, 2.24, 2.24 / kw(1064.0), ksm); check("addendum 2 b152 shape: NO DATA", w[1] == 4, w[0])
    for line, want in (("NO DATA S8 on/off ms a token: mean EQ -0.03 %, LOSS/GAIN: mean EQ x k_SM 1.0000 = -0.03 %", "NO DATA"),
                       ("PASS noloss8_write: NOLOSS PASS: mean EQ -0.29 %", "PASS"), ("IQ3_S noloss_read     PASS  NOLOSS PASS: mean RAW +0.50 %", "PASS"),
                       ("ROW noloss8 write_mean: NOLOSS PASS | EQ +0.10 %", "NOLOSS PASS"), ("ROW G7 N2 task NODATA: RAW +0.4 %", "NO DATA"),
                       ("ROW NOLOSS64 task  LOSS: EQ +3.0 %", "LOSS"), ("FAIL S8 LOSS on/off ms a token: mean EQ +4.0 %", "FAIL")):
        check("log word %r -> %s" % (line[:32], want), a3_word(line) == want, a3_word(line))
    # kinds (adapter readings)
    w = a4_verdict(-1.0, -1.0, small, 1, 2, 2.24, 2.24, 1.0, kind="gain", gbar=0.0); check("kind gain: GAIN at gain bar 0 past c x SE", w[1] == 0 and w[0].startswith("GAIN"), w[0])
    w = a4_verdict(-1.0, -1.0, small, 1, 2, 2.24, 2.24, 1.0); check("kind noloss: the same -1 % is a NOLOSS PASS (not a GAIN)", w[0] == "NOLOSS PASS", w[0])
    w = a4_verdict(5.0, 5.0, small, 1, 2, 3.17, 3.17, 1.0, kind="noloss_leg"); check("kind noloss_leg: never a LOSS", w[1] == 4, w[0])
    w = a4_verdict(0.5, 0.5, [1.0, 1.0], 1, 2, 3.17, 3.17, 1.0, kind="noloss_leg"); check("kind noloss_leg: PASS at S x sqrt(1.5) <= bar", w[1] == 0 and abs(w[4] - math.sqrt(0.5) * math.sqrt(1.5)) < 1e-9, w[0])
    w = a4_verdict(-3.0, -3.0, small, 1, 2, -1.0, -1.0, 1.0, kind="falsifier"); check("kind falsifier: PASS past the gain bar", w[1] == 0, w[0])
    w = a4_verdict(3.0, 3.0, small, 1, 2, -1.0, -1.0, 1.0, kind="falsifier"); check("kind falsifier: FAIL past bar + c x SE", w[1] == 1, w[0])
    w = a4_verdict(-0.5, -0.5, [2.0, 2.0], 1, 2, -1.0, -1.0, 1.0, kind="falsifier"); check("kind falsifier: NO DATA inside the noise", w[1] == 4, w[0])
    # 2. block validity
    def leg(lab, f, cls, dur, ms):
        return dict(lab=lab, f=f, cls=cls, dur_s=dur, th=0.0, hw=1 if cls == "H" else 0, busy=40, vals={"ms": ms})

    def mblk(fs, cl, dur):
        return dict(name="t", form="ABBA", legs={r: leg(r.lower(), f, c, dur, 30.0) for r, f, c in zip(("A1", "B1", "B2", "A2"), fs, cl)})
    for name, fs, cl, dur, want in (
            ("A1-A2 3.5 % 8K class N (50 s legs) -> valid", (1650, 1650, 1650, 1650 * 1.0356), "NNNN", 50, True),
            ("A1-A2 3.5 % class N long legs (150 s) -> invalid", (1650, 1650, 1650, 1650 * 1.0356), "NNNN", 150, False),
            ("A1-A2 4.5 % 8K class N -> invalid", (1650, 1650, 1650, 1650 * 1.046), "NNNN", 50, False),
            ("class T 5.5 % -> valid", (1100, 1100, 1100, 1100 * 1.0566), "TTTT", 60, True),
            ("class T 6.5 % -> invalid", (1100, 1100, 1100, 1100 * 1.067), "TTTT", 60, False),
            ("mixed class block -> invalid", (1650,) * 4, "NNTN", 50, False),
            ("class X block -> invalid", (1400,) * 4, "XXXX", 50, False)):
        o = eval_block(mblk(fs, cl, dur), True, "a4")
        check(name, o["valid"] == want, "valid %s TOL %s why %s" % (o["valid"], o["tol"], o["why"]))
    P = dict(name="x", row="x", val=lambda x, f, eq: x["vals"]["ms"], d=pct_time, dsame=pct_time, bar0=lambda n: 2.24, k=lambda b, f: 1.0, k_sm=lambda b, f: 1.0)
    r = score_part({}, dict(P, blocks=[mblk((1650,) * 4, "NHNN", 50)]), "a4"); check("class H leg -> 4", r["exit"] == 4 and "hardware" in r["verdict"], r["verdict"])
    r = score_part({"guard2": True}, dict(P, blocks=[mblk((1650,) * 4, "NNNN", 50), mblk((1650, 1650, 1650, 1800), "NNNN", 50), mblk((1650, 1650, 1650, 1800), "NNNN", 50)]), "a4")
    check("2 invalid blocks in sequence -> 4 (item 9)", r["exit"] == 4 and "item 9" in r["verdict"], r["verdict"])
    r = score_part({}, dict(P, mixed_nd=True, blocks=[mblk((1650,) * 4, "NNNN", 50), mblk((1100,) * 4, "TTTT", 60)]), "a4")
    check("mixed_nd: valid blocks in two classes -> 4", r["exit"] == 4 and "two classes" in r["verdict"], r["verdict"])
    # 3. the Fable Monte Carlo numbers (addendum 4 lines 287 and 293)
    def mc(m, sigma, eff, rule, runs=40000, seed=4):
        g = random.Random(seed * 1000 + m)
        bar = 3.17 / math.sqrt(2 * m)
        cnt = {0: 0, 1: 0, 4: 0}
        for _ in range(runs):
            eqb, ds, nulls = [], [], []
            for _b in range(m):
                a1, a2 = 1 + sigma / 100 * g.gauss(0, 1), 1 + sigma / 100 * g.gauss(0, 1)
                b1, b2 = (1 + eff / 100) * (1 + sigma / 100 * g.gauss(0, 1)), (1 + eff / 100) * (1 + sigma / 100 * g.gauss(0, 1))
                am = (a1 + a2) / 2
                eqb += [100 * (b1 / am - 1), 100 * (b2 / am - 1)]
                d2 = [100 * (a2 / a1 - 1), 100 * (b2 / b1 - 1)]
                ds += d2; nulls.append(max(abs(x) for x in d2))
            me = sum(eqb) / len(eqb)
            x = a4_verdict(me, me, ds, m, 2 * m, bar, bar, 1.0)[1] if rule == "a4" else a3_verdict(me, me, nulls, m, 2 * m, bar, bar, 1.0)[1]
            cnt[x] += 1
        return {k: 100.0 * v / runs for k, v in cnt.items()}
    kit = 1.98 / math.sqrt(1.5)
    for m, want in ((1, 78.4), (2, 82.0), (3, 84.8), (4, 86.8)):
        p = mc(m, kit, 0.0, "a4")[0]; check("MC a4 no-effect PASS m %d = %.1f %% (Fable %.1f %%, +-1.0)" % (m, p, want), abs(p - want) <= 1.0)
    for m, want in ((1, 54.7), (2, 60.4), (3, 64.5), (4, 67.2)):
        p = mc(m, kit, 0.0, "a3")[4]; check("MC a3 no-effect NO DATA m %d = %.1f %% (Fable %.1f %%, +-1.0)" % (m, p, want), abs(p - want) <= 1.0)
    for m, lo_, hi_ in ((1, 80.0, 82.0), (2, 90.0, 94.0), (3, 90.0, 94.0), (4, 90.0, 94.0)):
        p = mc(m, kit, 3.0 * 3.17 / math.sqrt(2 * m), "a4")[1]; check("MC a4 true loss 3 x bar found m %d = %.1f %% (Fable 81.0 / 91-93)" % (m, p), lo_ <= p <= hi_)
    # 4. adapters end to end on seeded mock result folders (the desk job scripts give the constants)
    tmp = tempfile.mkdtemp(prefix="rescore_a4_st_")
    g = random.Random(7)

    def mk8(d, f, cls, dur, rec):
        _mk_env(os.path.join(d, "r1.env.gpu"), f, int(dur) - 6, 0x24 if cls == "T" else 0x04, dur)
        rec = dict(rec, answers_sha16="a" * 16, tokens_per_step=4.2)
        open(os.path.join(d, "ink-replay.jsonl"), "w").write(json.dumps({"ok": True, "measure": rec}) + "\n")
    missing = [DESK_SCRIPTS[k] for k in DESK_SCRIPTS if not os.path.isfile(DESK_SCRIPTS[k])]
    if missing:
        print("SKIP adapter tests (the desk job scripts are not on this host: %d missing, first %s)" % (len(missing), missing[0]))      # box: a SKIP, not a FAIL (README section 4)
    else:
        for case, eff, want in (("pass", 0.0, {"noloss8_write": 0, "noloss8_task": 0}), ("loss", 6.0, {"noloss8_write": 1, "noloss8_task": 1})):
            out = os.path.join(tmp, "ink-b143pfdet-2", "ink-b143pfdet-2-%s" % case)
            for lab, isb in (("c8", 0), ("p8", 1), ("p8-r2", 1), ("c8-r2", 0)):
                e = (1 + eff / 100) if isb else 1.0
                mk8(os.path.join(out, lab), 1650 + g.gauss(0, 5), "N", 50, dict(ms_per_token=30.0 * e * (1 + g.gauss(0, 0.002)), task_ms=9000.0 * e, read_ms=3000.0 * e))
            open(os.path.join(out, "fans.txt"), "w").write("on\n")
            res, _l = rescore(out)
            got = {r["part"]: r["exit"] for r in res["rows"]}
            check("adapter b143 %s" % case, got == want, str(got))
        open(os.path.join(out, "fans.txt"), "w").write("off\n")
        res, _l = rescore(out); check("adapter b143 fans off -> 4", all(r["exit"] == 4 for r in res["rows"]), res["rows"][0]["verdict"])
        wm = lambda f: (19.645 * 1728.7 / f + 15.183) / (19.645 * 1728.7 / 1650 + 15.183)
        for mode, off, on in (("oc2", "off", "on"), ("oc3", "hand", "port")):
            out = os.path.join(tmp, "ink-gate-b139%s-1" % mode, "ink-gate-b139%s-1-x" % mode)
            for kb in (1, 2, 3):
                for lab, fx in (("p%d-%s" % (2 * kb - 1, off), 1.0), ("p%d-%s" % (2 * kb - 1, on), 1.0), ("p%d-%s" % (2 * kb, on), 1.0), ("p%d-%s" % (2 * kb, off), 1.035 if kb == 1 else 1.0)):
                    mk8(os.path.join(out, lab), 1650 * fx, "N", 50, dict(ms_per_token=30.0 * (1 + g.gauss(0, 0.002)) * wm(1650 * fx)))
            open(os.path.join(out, "fans.txt"), "w").write("10:00:00 fans: cooler_boost=on (host-profile apply)\n")
            res, _l = rescore(out); r = res["rows"][0]
            check("adapter b139%s: 3 valid blocks at TOL 4 %%, NOLOSS PASS" % mode, r["m"] == 3 and r["exit"] == 0 and r["blocks"][0]["tol"] == 4.0, r["verdict"])
            check("adapter b139%s: the job TOL 3 %% drops block 1 (a3 m 2)" % mode, r["a3_recompute"]["m"] == 2, str(r["a3_recompute"]["m"]))
        out = os.path.join(tmp, "ink-b138uqk-2", "ink-b138uqk-2-x")
        for lab, isb in (("T1", 0), ("U1", 1), ("U2", 1), ("T2", 0)):
            d = os.path.join(out, "IQ3_S", lab)
            _mk_env(os.path.join(d, "r1.env.gpu"), 1640 + g.gauss(0, 4), 140, 0x04, 150)
            rd = 2000.0 * (1.01 if isb else 1.0) * (1 + g.gauss(0, 0.001)); mt = 40.0 * (1.05 if isb else 1.0) * (1 + g.gauss(0, 0.001))
            open(os.path.join(d, "leg.log"), "w").write("x\nPASS read 8000 tok in %.1f ms (%.1f tok/s) | write 512 tok, %.3f ms a token, step 100.00 ms x 2.500 tok | task 30000.0 ms\n" % (rd, 8000 / rd * 1e3, mt))
        open(os.path.join(out, "fans.txt"), "w").write("on\n")
        res, _l = rescore(out); got = {r["part"]: r["exit"] for r in res["rows"]}
        check("adapter b138: read PASS, write LOSS, TOL 3.0 (150 s legs)", got == {"noloss_read": 0, "noloss_write": 1} and res["rows"][0]["blocks"][0]["tol"] == 3.0, str(got))
        out = os.path.join(tmp, "ink-b144macro-1", "ink-b144macro-1-x")
        for ctx, labs, eff in (("8K", ("c8", "t8", "t8-r2", "c8-r2"), 0.0), ("64K", ("c64", "t64", "t64-r2", "c64-r2"), -4.0)):
            for i, lab in enumerate(labs):
                e = (1 + eff / 100) if i in (1, 2) else 1.0
                mk8(os.path.join(out, lab), 1650, "N", 50 if ctx == "8K" else 150,
                    dict(ms_per_token=30.0 * (1 + g.gauss(0, 0.001)), read_ms=3000.0 * e * (1 + g.gauss(0, 0.001)), task_ms=3000.0 * e + 6000.0 * (1 + g.gauss(0, 0.001)), read_tps=100.0))
        open(os.path.join(out, "fans.txt"), "w").write("cooler_boost: on (/sys/x, 10:00:00)\n")
        res, _l = rescore(out); jr = {r["row"]: r["a4_exit"] for r in res["job_rows"]}
        check("adapter b144: noloss8 PASS, gain64 PASS with a read GAIN", jr == {"noloss8": 0, "gain64": 0} and [r["verdict"] for r in res["rows"] if r["part"] == "gain64 read_ms"][0].startswith("GAIN"),
              "%s %s" % (jr, [(r["part"], r["verdict"][:20]) for r in res["rows"]]))
        out = os.path.join(tmp, "ink-b141msf2z-2", "ink-b141msf2z-2-x"); os.makedirs(out, exist_ok=True)
        for tag, ge in (("n2", 0.0), ("n4", 5.0)):
            for i, lab in enumerate(("a-" + tag, "b-" + tag, "b-%sb" % tag, "a-%sb" % tag)):
                isb = i in (1, 2)
                _mk_env(os.path.join(out, lab + ".env.gpu"), 1650, 50, 0x04, 60)
                tk = 60.0 * (1 - ge / 100 if isb else 1.0) * (1 + g.gauss(0, 0.001)); wr = 100.0 * (1 + ge / 100 if isb else 1.0) * (1 + g.gauss(0, 0.001)); rr = 800.0 * (1 + g.gauss(0, 0.001))
                open(os.path.join(out, lab + ".log"), "w").write("SUMMARY task %.3f s | write 2048 tok, %.2f tok/s | read 9000 tok, %.2f tok/s\n" % (tk, wr, rr))
        open(os.path.join(out, "fans.ok"), "w").write("on\n")
        res, _l = rescore(out); got = {r["part"]: r["exit"] for r in res["rows"]}
        check("adapter b141: N2 read PASS, N4 write and task falsifiers PASS", got.get("G7 N2 read") == 0 and got.get("G7 N4 write") == 0 and got.get("G7 N4 task") == 0, str(got))
        out = os.path.join(tmp, "ink-b126t1r1-2", "ink-b126t1r1-2-x")
        for lab in ("c1", "t1", "t2", "c2"):
            mk8(os.path.join(out, lab), 1650, "N", 150, dict(read_ms=20000.0 * (1 + g.gauss(0, 0.001)), task_ms=60000.0 * (1 + g.gauss(0, 0.001)), gen_tps=30.0 * (1 + g.gauss(0, 0.001))))
        open(os.path.join(out, "fans.ok"), "w").write("on\n")
        res, _l = rescore(out); got = {r["part"]: r["exit"] for r in res["rows"]}
        check("adapter b126: 3 rows NOLOSS PASS, TOL 3.0", got == {"NOLOSS64 task": 0, "NOLOSS64 read": 0, "NOLOSS64 write": 0} and res["rows"][0]["blocks"][0]["tol"] == 3.0, str(got))
        out = os.path.join(tmp, "ink-b149chunk-2", "ink-b149chunk-2-x")
        for labs, dur in ((("c8a", "t8a", "t8b", "c8b"), 50), (("c64a", "t64a", "t64b", "c64b"), 150)):
            for lab in labs:
                mk8(os.path.join(out, lab), 1650, "N", dur, dict(read_ms=5000.0 * (1 + g.gauss(0, 0.001)), task_ms=15000.0 * (1 + g.gauss(0, 0.001)),
                                                                 ms_per_token=30.0 * (1 + g.gauss(0, 0.001)), gen_tps=30.0 * (1 + g.gauss(0, 0.001))))
        open(os.path.join(out, "fans.ok"), "w").write("on\n")
        res, _l = rescore(out); got = {r["part"]: r["exit"] for r in res["rows"]}
        check("adapter b149: 6 rows NOLOSS PASS", set(got.values()) == {0} and len(got) == 6, str(got))
        out152 = os.path.join(tmp, "ink-b152adllf-1", "ink-b152adllf-1-x")
        for px, dur in (("8k", 50), ("64k", 150)):
            for lab in ("%s-a1" % px, "%s-b1" % px, "%s-b2" % px, "%s-a2" % px):
                d = os.path.join(out152, lab); _mk_env(os.path.join(d, "r.env.gpu"), 1650, int(dur) - 6, 0x04, dur)
                open(os.path.join(d, "rc"), "w").write("0\n")
                rd = 3000.0 * (1 + g.gauss(0, 0.001)); tk = 9000.0 * (1 + g.gauss(0, 0.001))
                open(os.path.join(d, "leg.log"), "w").write("PASS read 8000 tok in %.1f ms (100.0 tok/s) | write 512 tok, 30.000 ms a token, step 100.00 ms x 3.000 tok | task %.1f ms, fixed 10.0 ms | answers abcdef0123456789\n" % (rd, tk))
        os.makedirs(os.path.join(out152, "ms"), exist_ok=True)
        for lab in ("n2-a1", "n2-b1", "n2-b2", "n2-a2"):
            _mk_env(os.path.join(out152, "ms", lab + ".env.gpu"), 1650, 50, 0x04, 56)
            open(os.path.join(out152, "ms", lab + ".rc"), "w").write("0\n")
            open(os.path.join(out152, "ms", lab + ".log"), "w").write("leg PASS | N 2 | read 9000 tok, 800.0 tok/s | write 2048 tok, 50.00 tok/s | task %.3f s | answers abcdef0123456789\n" % (60.0 * (1 + g.gauss(0, 0.001))))
        res, _l = rescore(out152); jr = {r["row"]: r["a4_exit"] for r in res["job_rows"]}
        check("adapter b152: NOLOSS8K, NOLOSSN2, GAIN64 PASS (no effect)", jr == {"NOLOSS8K": 0, "NOLOSSN2": 0, "GAIN64": 0}, str(jr))
        open(os.path.join(out152, "fans-not-max.txt"), "w").write("fans not at max (cooler_boost=off)\n")
        res, _l = rescore(out152); check("adapter b152: fans-not-max.txt -> 4", all(r["exit"] == 4 for r in res["rows"]), res["rows"][0]["verdict"])
        out130 = os.path.join(tmp, "ink-b130lkpf-1", "ink-b130lkpf-1-x")
        for lab in ("a1-off", "a1-lkp", "a1-lkpf", "a2-lkpf", "a2-lkp", "a2-off"):
            mk8(os.path.join(out130, lab), 1650, "N", 50, dict(ms_per_token=30.0 * (1.05 if lab.endswith("-lkp") else 1.0) * (1 + g.gauss(0, 0.001))))
        os.makedirs(os.path.join(out130, "ms"), exist_ok=True)
        for lab in ("n2-off1", "n2-lkpf1", "n2-lkpf2", "n2-off2"):
            _mk_env(os.path.join(out130, "ms", lab + ".env.gpu"), 1650, 50, 0x04, 56); open(os.path.join(out130, "ms", lab + ".rc"), "w").write("0\n")
            open(os.path.join(out130, "ms", lab + ".log"), "w").write("leg PASS | N 2 | read 9000 tok, 800.0 tok/s | write 2048 tok, 50.00 tok/s | task %.3f s | answers abcdef0123456789\n" % (60.0 * (1 + g.gauss(0, 0.001))))
        open(os.path.join(out130, "fans.txt"), "w").write("cooler_boost: on\n")
        res, _l = rescore(out130); got = {r["part"]: r["exit"] for r in res["rows"]}
        check("adapter b130: 8K lkp +5 % LOSS, 8K lkpf and N2 lkpf PASS", got == {"8K lkp": 1, "8K lkpf": 0, "N2 lkpf": 0}, str(got))
        out137 = os.path.join(tmp, "ink-b137skva-1", "ink-b137skva-1-x")
        for labs, dur in ((("a1-off", "a1-skva", "a2-skva", "a2-off"), 50), (("c64-off1", "c64-skva1", "c64-skva2", "c64-off2"), 150)):
            for lab in labs:
                d = os.path.join(out137, lab); _mk_env(os.path.join(d, "r.env.gpu"), 1650, int(dur) - 6, 0x04, dur)
                rd = 3000.0 * (1 + g.gauss(0, 0.001)); tk = 9000.0 * (1 + g.gauss(0, 0.001)); mt = 30.0 * (1 + g.gauss(0, 0.001))
                open(os.path.join(d, "leg.log"), "w").write("PASS read 8000 tok in %.1f ms (100.0 tok/s) | write 512 tok, %.3f ms a token, step 100.00 ms x 3.000 tok | task %.1f ms, fixed 10.0 ms | answers abcdef0123456789\n" % (rd, mt, tk))
        os.makedirs(os.path.join(out137, "ms"), exist_ok=True)
        for lab in ("n2-off1", "n2-skva1", "n2-skva2", "n2-off2"):
            _mk_env(os.path.join(out137, "ms", lab + ".env.gpu"), 1650, 50, 0x04, 56)
            open(os.path.join(out137, "ms", lab + ".log"), "w").write("leg PASS | N 2 | read 9000 tok, 800.0 tok/s | write 2048 tok, 50.00 tok/s | task %.3f s | answers abcdef0123456789\n" % (60.0 * (1 + g.gauss(0, 0.001))))
        open(os.path.join(out137, "fans.txt"), "w").write("cooler_boost at start: on (/sys/x)\n")
        res, _l = rescore(out137); got = {r["part"]: r["exit"] for r in res["rows"]}
        check("adapter b137: W8 W64 T64 R64 N2T PASS (no effect; 64K2 did not run)", got == {"W8": 0, "W64": 0, "T64": 0, "R64": 0, "N2T": 0} and res["rows"][1]["m"] == 1, str(got))
        lp = os.path.join(out, "x.log"); open(lp, "w").write("CLAMPED: t8a (t1_max_batch=512, t3_m1024=0) -- not a lever loss\n")
        res, _l = rescore(out, logs=[lp]); got = {r["part"]: r["exit"] for r in res["rows"]}
        check("adapter b149: a CLAMPED 8K leg in the log -> the 8K rows NO DATA, 64K rows PASS", all(got["NOLOSS 8K %s" % k] == 4 and got["NOLOSS 64K %s" % k] == 0 for k in ("task", "read", "write")), str(got))
    print("SELFTEST %d PASS / %d FAIL (of %d)" % (len(ok), len(bad), len(ok) + len(bad)))
    return 0 if not bad else 1


# ================================================================ score.py v3 extension (29 Nov 2026, desk\inkling2\EXIT\joblib)
# The one scorer (RWR R1): every speed verdict comes from here; the job only measures. Parts below:
#   rule file and power table (RWR R1, R4); the shared record checks (E2 active, the leg gate, the crash row, the taint read);
#   the stage 7-9 exit jobs (s789guard, s789sealed, s789measure, s789soak: a result folder of the new form or a v1 job log);
#   the class B quality job (classbq); the job-end verdict (--verdict) and the SR 19 check (--can-decide).

# ---------------------------------------------------------------- rule file sha and power table (R4)
def sha16_file(p):
    import hashlib
    try:
        return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
    except OSError:
        return None


def power_gate():
    """R4: a speed verdict needs a power table of the rule file that is in force now. -> None or the reason of the refusal"""
    rs = sha16_file(RULES_PATH)
    if rs is None:
        return "no rule file %s" % RULES_PATH
    try:
        pt = json.load(open(POWER_PATH, encoding="utf-8"))
    except (OSError, ValueError):
        return "no power table %s for the rule file sha16 %s (R4: make it with score.py --power-table)" % (POWER_PATH, rs)
    if pt.get("rules_sha16") != rs:
        return "the power table is for the rule file sha16 %s, the rule file is now %s (R4: a rule change needs a new power table)" % (pt.get("rules_sha16"), rs)
    return None


def dump_bars():
    """the bars of each family from the job scripts on the desk (the constants of the adapters), as rule file entries"""
    import tempfile
    out = {}
    tmp = tempfile.mkdtemp(prefix="score-bars-")
    for fam in sorted(list(ADAPTERS) + ["b139oc2", "b139oc3"]):
        script = DESK_SCRIPTS.get(fam)
        if not script or not os.path.isfile(script) or fam == "confirm16":
            continue
        d = os.path.join(tmp, fam, "x")
        os.makedirs(os.path.join(d, "IQ3_S", "T1"), exist_ok=True)
        try:
            A, _s = build(d, fam, script)
        except ToolFault as ex:
            out[fam] = {"_fault": str(ex)}
            continue
        ent = {}
        for P in A["parts"]:
            vals = {n: P["bar0"](n) for n in range(1, 13)}
            c = vals[1]
            if all(abs(v - c) < 1e-12 for v in vals.values()):
                ent[P["name"]] = {"const": round(c, 6)}
            else:
                tab = {str(n): round(v, 6) for n, v in vals.items() if abs(v - c / math.sqrt(n)) > 1e-9}
                ent[P["name"]] = {"c_over_sqrt_n": round(c, 6)}
                if tab:
                    ent[P["name"]]["table"] = tab
            ent[P["name"]]["src"] = "%s (%s)" % (os.path.basename(script), ", ".join("%s %s" % (k, v) for k, v in sorted(A["src"].items()) if k in ("BAR", "BARS", "BAR0", "NOISE", "NOISE1", "NOISE2", "FALS", "TB8", "NL64", "BAR_N2", "CONST", "ROWS", "T64BAR")))
        out[A["family"]] = ent
    return out


def power_table(runs=None, seed=20261129):
    """R4: for each bar of the rule file (bars.*), the share of PASS, NO DATA and false LOSS of a lever with no effect at the leg noise
    of the records (power.noise_pct), for m = 1 and 2 valid A B B A blocks (n = 2 m valid B legs); addendum 4 item 7, class N (k 1)."""
    runs = runs or int(rv("power", "runs", default=5000))
    noises = rv("power", "noise_pct", default=[1.62])
    seen, rows = {}, []
    for fam, parts in sorted((rv("bars", default={}) or {}).items()):
        for part, form in sorted(parts.items()):
            if not isinstance(form, dict):
                continue
            for m in (1, 2):
                bar, _src = rule_bar(fam, part, 2 * m)
                if bar is None or bar <= 0:
                    rows.append(dict(family=fam, part=part, m=m, bar=bar, note="no power row: a gain falsifier bar (bar < 0) or no bar"))
                    continue
                for s in noises:
                    key = (round(bar, 6), m, s)
                    if key not in seen:
                        g = random.Random(seed + m * 1000 + int(s * 100))
                        cnt = {0: 0, 1: 0, 4: 0}
                        for _ in range(runs):
                            eqb, ds = [], []
                            for _b in range(m):
                                a1, a2 = 1 + s / 100 * g.gauss(0, 1), 1 + s / 100 * g.gauss(0, 1)
                                b1, b2 = 1 + s / 100 * g.gauss(0, 1), 1 + s / 100 * g.gauss(0, 1)
                                am = (a1 + a2) / 2
                                eqb += [100 * (b1 / am - 1), 100 * (b2 / am - 1)]
                                ds += [100 * (a2 / a1 - 1), 100 * (b2 / b1 - 1)]
                            me = sum(eqb) / len(eqb)
                            cnt[a4_verdict(me, me, ds, m, 2 * m, bar, bar, 1.0)[1]] += 1
                        seen[key] = {k: round(100.0 * v / runs, 1) for k, v in cnt.items()}
                    r = seen[key]
                    rows.append(dict(family=fam, part=part, m=m, bar=round(bar, 4), noise_pct=s, pass_pct=r[0], nodata_pct=r[4], false_loss_pct=r[1],
                                     flag=("PASS < %d %%" % rv("power", "min_pass_pct", default=80) if r[0] < rv("power", "min_pass_pct", default=80) else "") +
                                          (" false LOSS > %d %%" % rv("power", "max_false_loss_pct", default=5) if r[1] > rv("power", "max_false_loss_pct", default=5) else "")))
    if "power_oldfork" in globals():      # library v3: the old-fork rows of the one-engine gates (BASELINE-OLD-FORK.md)
        rows += power_oldfork(runs, seed)
    return dict(tool="score.py v3 --power-table", rules=RULES_PATH, rules_sha16=sha16_file(RULES_PATH), runs=runs, seed=seed, noise_pct=noises,
                noise_src=rv("power", "noise_src", default="-"), made=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), rows=rows)


def write_power(pt, path_json, path_md):
    json.dump(pt, open(path_json, "w", encoding="utf-8"), indent=1)
    L = ["# score.py power table (RWR R4)", "",
         "Rule file: `%s` (sha16 %s). %d runs a point, seed %d. Made %s by `score.py --power-table`." % (os.path.basename(pt["rules"]), pt["rules_sha16"], pt["runs"], pt["seed"], pt["made"]),
         "A lever with no effect; leg noise from the records: %s." % pt["noise_src"],
         "PASS = NOLOSS PASS or GAIN (exit 0). R4 asks: PASS 80 % or more, false LOSS 5 % or less. A flag shows each point outside.", "",
         "| Family | Part | m | bar % | noise % | PASS % | NO DATA % | false LOSS % | flag |", "|---|---|---|---|---|---|---|---|---|"]
    for r in pt["rows"]:
        if "pass_pct" in r:
            L.append("| %s | %s | %d | %.3f | %.2f | %.1f | %.1f | %.1f | %s |" % (r["family"], r["part"], r["m"], r["bar"], r["noise_pct"], r["pass_pct"], r["nodata_pct"], r["false_loss_pct"], r["flag"] or "-"))
        else:
            L.append("| %s | %s | %d | - | - | - | - | - | %s |" % (r["family"], r["part"], r["m"], r["note"]))
    fl = [r for r in pt["rows"] if r.get("flag")]
    L += ["", "## v17 item: the %d flagged rows (REDACTED decision 29 Nov 13:1x: report only; no bar change before the exit)" % len(fl), "",
          "Each row below is a bar that a no-effect lever at that leg noise does not pass in 80 % of the runs, or gives a false LOSS above 5 %. "
          "The bar stays as it is for set v16 and the exit block. The v17 cycle decides each bar with a new power table (RWR R4).", "",
          "| Family | Part | m | bar % | noise % | PASS % | false LOSS % | flag |", "|---|---|---|---|---|---|---|---|"]
    for r in fl:
        L.append("| %s | %s | %d | %.3f | %.2f | %.1f | %.1f | %s |" % (r["family"], r["part"], r["m"], r["bar"], r["noise_pct"], r["pass_pct"], r["false_loss_pct"], r["flag"]))
    open(path_md, "w", encoding="utf-8").write("\n".join(L) + "\n")


# ---------------------------------------------------------------- shared record checks (one copy; joblib.py calls them on the box)
E2_ACTIVE = re.compile(r"^\[ink-e2\] active: ", re.M)
E2_STANDBY = re.compile(r"^\[ink-e2\] standby: ?(.*)$", re.M)


def e2_state(err_paths):
    """The E2-active check of each set leg (plan B1 step 5; risk 3): >= 1 '[ink-e2] active:' record and 0 '[ink-e2] standby' records.
    The record forms are the box forms (ink-b143pfdet-2 c8: 'active: card part 14592 of 32768 positions'; a4-p8 and the b138 GGUF legs:
    'standby: ...'). -> dict(ok, active, standby, why)"""
    act = sb = 0
    first = None
    for p in err_paths:
        try:
            t = open(p, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        act += len(E2_ACTIVE.findall(t))
        s = E2_STANDBY.findall(t)
        sb += len(s)
        first = first or (s[0][:160] if s else None)
    ok = act >= 1 and sb == 0
    why = "E2 ACTIVE (%d active, 0 standby)" % act if ok else ("E2 NOT ACTIVE (%d active, %d standby%s)" % (act, sb, ("; first: " + first) if first else ""))
    return dict(ok=ok, active=act, standby=sb, why=why)


M1_SHIPPED_DEFAULT = ("q8l", "hc2d", "denset")


def leg_gate(row_file, err_file, who, L, want_on, run_tags, e2_tags, m1_shipped=M1_SHIPPED_DEFAULT, adapt=False):
    """The leg gate of the stage 7-9 jobs (box ink_s789_conf.sh:106-145, the ROW_PY text; one copy here): one ok row, all answered, the
    drafts as asked, a RUN record of each set tag on a B leg (the M = 1 tags excepted in a plain leg), no lever FAIL record, no lever
    record on an anchor leg, the INK_LOOPS line at L < 3. -> (ok, text, measure dict or None)"""
    try:
        rows = [json.loads(l) for l in open(row_file, encoding="utf-8") if l.strip()]
    except (OSError, ValueError) as ex:
        return False, "no replay row file %s (%s)" % (row_file, ex), None
    if len(rows) != 1:
        return False, "replay row file %s has %d rows, not 1" % (row_file, len(rows)), None
    d = rows[0]; m = d.get("measure") or {}
    if not d.get("ok"):
        return False, "replay row not ok: %s" % d.get("error"), None
    if m.get("answered") != m.get("requests") or not m.get("requests"):
        return False, "answered %s of %s" % (m.get("answered"), m.get("requests")), None
    off = m.get("drafts_offered") or 0
    if want_on and off <= 0:
        return False, "drafts on asked, no draft offered", None
    if not want_on and off != 0:
        return False, "drafts off asked, %d drafts offered" % off, None
    try:
        txt = open(err_file, encoding="utf-8", errors="replace").read()
    except OSError:
        return False, "no engine err file %s" % err_file, None
    alt = "|".join(list(run_tags) + ["e2"])
    run = {k: len(re.findall(r"^\[ink-%s\] .*\"tp\":\"RUN2?\"" % re.escape(k), txt, re.M)) for k in run_tags}
    e2n = len(re.findall(r"^\[ink-e2\] ", txt, re.M)); e2a = len(re.findall(r"^\[ink-e2\] auto: ", txt, re.M))
    anyl = len(re.findall(r"^\[ink-(%s)\] " % alt, txt, re.M))
    fails = re.findall(r"^\[ink-(%s)\] .*\"tp\":\"FAIL\"" % alt, txt, re.M)
    note = ""
    if fails:
        return False, "lever FAIL line(s): %s" % sorted(set(fails)), None
    if who == "B":
        need = list(run_tags)
        if "e2" in e2_tags and e2n == 0:
            return False, "set leg without an [ink-e2] line", None
        if "e2auto" in e2_tags and e2a == 0:
            return False, "set leg without an [ink-e2] auto: line", None
        if not want_on:
            need = [k for k in need if k not in m1_shipped]
        miss = [k for k in need if run[k] == 0]
        if miss:
            return False, "set leg without a RUN line of %s" % miss, None
        idle = [k for k in m1_shipped if (not want_on) and k in run and run[k] == 0]
        if idle:
            note = "; note: %s not acting in this plain leg (M = 1 keeps the shipped path by design; not a fault)" % idle
    elif anyl and not adapt:
        return False, "anchor leg with %d lever line(s)" % anyl, None
    if L < 3 and not re.search(r"^\[ink\] INK_LOOPS=%d:" % L, txt, re.M):
        return False, "no INK_LOOPS=%d line" % L, None
    if L == 3 and not adapt and re.search(r"^\[ink\] INK_LOOPS=", txt, re.M):
        return False, "an INK_LOOPS line at L 3", None
    try:
        text = "%s L%d: read %.2f s (%d tok, %.1f tok/s) + write %.2f s (%d tok, %.2f tok/s, %.3f tok a step) = task %.2f s (fixed %.2f s); start %.1f s; answers %s; RUN %s%s" % (
            who, L, m["read_ms"] / 1e3, m["read_tokens"], m["read_tps"], m["dec_ms"] / 1e3, m["gen_tokens"], m["gen_tps"], m["tokens_per_step"],
            m["task_ms"] / 1e3, m["task_fixed_ms"] / 1e3, d.get("start_s") or -1, m["answers_sha16"], run, note)
    except (KeyError, TypeError) as ex:
        return False, "the measure record has no field %s" % ex, None
    return True, text, dict(m, start_s=d.get("start_s"), engine_rc=d.get("engine_rc"), stop=d.get("stop"), requests_file=d.get("requests_file"))


def crash_row(engine_rc, lever_leg):
    """The crash row (REDACTED 11:4x; ink_b142_swapmod_r3.sh:170-171, :842-845): engine rc -11 (SIGSEGV) or -6 (SIGABRT) in a lever
    leg = a lever FAIL (exit 1); rc -9 (an OOM kill) or any other non-zero rc, or a crash in a leg that is not a lever leg = a fault
    (exit 5, NO VERDICT, rule 18). -> (exit, text) or None for rc 0 / unknown"""
    if engine_rc in (None, 0, "0"):
        return None
    try:
        rc = int(engine_rc)
    except (TypeError, ValueError):
        return 5, "engine rc %r is not a number (fault)" % (engine_rc,)
    if rc in (-11, -6) and lever_leg:
        return 1, "engine rc %d (%s) in a lever leg: a lever FAIL" % (rc, "SIGSEGV" if rc == -11 else "SIGABRT")
    if rc == -9:
        return 5, "engine rc -9 (SIGKILL, an OOM kill or a stop): a fault, not a lever result (rule 18)"
    return 5, "engine rc %d%s: a fault, not a lever result (rule 18)" % (rc, "" if lever_leg else " in a leg that is not a lever leg")


def taint_read(paths, job, legs=None):
    """The taint read (the timed watch rows; qadd.py side_busy :779-818 reads kind "intruder" rows of timed-intruders.jsonl; the result
    folder holds kind "taint" rows, ink-b138uqk-2 taint.jsonl). The rows of this job, by command name and by leg (legs = [(label, t0, t1)]).
    The scorer never changes a verdict for taint (memory no-rerun-for-light-taint: judge by load and legs). -> dict"""
    rows = []
    for p in paths:
        try:
            for l in open(p, encoding="utf-8", errors="replace"):
                try:
                    r = json.loads(l)
                except ValueError:
                    continue
                if r.get("kind") in ("intruder", "taint") and (job is None or r.get("timed_job") == job):
                    rows.append(r)
        except OSError:
            pass
    ids, uniq = set(), []
    for r in rows:
        if r.get("id") not in ids:
            ids.add(r.get("id")); uniq.append(r)
    comms, hit = {}, {}
    for r in uniq:
        comms[r.get("comm") or "?"] = comms.get(r.get("comm") or "?", 0) + 1
        try:
            t = datetime.datetime.fromisoformat(str(r.get("time"))).timestamp()
        except ValueError:
            t = None
        for lab, t0, t1 in (legs or []):
            if t is not None and t0 <= t <= t1:
                hit[lab] = hit.get(lab, 0) + 1
    return dict(rows=len(uniq), comms=comms, legs_hit=hit,
                text="taint: %d row(s)%s%s; the scorer does not change a verdict for taint (judge by load and legs)" % (
                    len(uniq), (", comms " + ", ".join("%s x%d" % kv for kv in sorted(comms.items()))) if comms else "",
                    (", legs hit " + ", ".join("%s x%d" % kv for kv in sorted(hit.items()))) if hit else ""))


def read_tsv(p, n):
    out = []
    try:
        for l in open(p, encoding="utf-8", errors="replace"):
            f = l.rstrip("\n").split("\t")
            if len(f) >= n and not l.startswith("#"):
                out.append(f)
    except OSError:
        pass
    return out


def read_legs_tsv(out):
    """OUT/legs.tsv of jl_leg: label, start epoch, end epoch, seconds, rc, kind"""
    L = []
    for f in read_tsv(os.path.join(out, "legs.tsv"), 6):
        try:
            L.append(dict(label=f[0], t0=float(f[1]), t1=float(f[2]), secs=float(f[3]), rc=int(f[4]), kind=f[5]))
        except ValueError:
            continue
    return L


# ---------------------------------------------------------------- the stage 7-9 exit jobs
def fans_on(out):
    """fans.txt of jl_fans_max (the b138 form: one word, ink_b138_uqk_r2.sh:323)"""
    return fans_plain(os.path.join(out, "fans.txt"))


def s789_leg(out, lab):
    d = os.path.join(out, "legs", lab)
    if not os.path.isdir(d):
        return None
    lv = leg_vals(sorted(glob.glob(os.path.join(d, "*.env.gpu"))))
    lv["lab"] = lab
    errs = sorted(glob.glob(os.path.join(d, "*.err")))
    lv["err"] = errs[0] if errs else None
    lv["row_file"] = os.path.join(d, "ink-replay.jsonl")
    try:
        r = json.loads(open(lv["row_file"], encoding="utf-8").readline())
        lv["row"] = r
        m = r.get("measure") or {}
        lv["vals"] = m if (r.get("ok") and m.get("task_fixed_ms")) else None
    except (OSError, ValueError):
        lv["row"], lv["vals"] = None, None
    return lv


def answer_lens(req_file):
    try:
        return {r["file"]: r.get("gen") for r in (json.loads(l) for l in open(req_file, encoding="utf-8") if l.strip()) if r.get("split") != "learn"}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def record_numbers(As, Bs):
    """B against A (RAW, from the measure records): read time, write rate, task_fixed and task (R4: task only for equal answer lengths)"""
    mean_ = lambda xs, k: sum(x["vals"][k] for x in xs) / len(xs)
    la = [answer_lens((x["row"] or {}).get("requests_file") or "") for x in As]
    lb = [answer_lens((x["row"] or {}).get("requests_file") or "") for x in Bs]
    eq = all(a and a == b for a in la for b in lb)
    return dict(read_ms_gain_pct=round((1 - mean_(Bs, "read_ms") / mean_(As, "read_ms")) * 100, 2),
                write_tps_gain_pct=round((mean_(Bs, "gen_tps") / mean_(As, "gen_tps") - 1) * 100, 2),
                task_fixed_ms_gain_pct=round((1 - mean_(Bs, "task_fixed_ms") / mean_(As, "task_fixed_ms")) * 100, 2),
                task_ms_gain_pct=round((1 - mean_(Bs, "task_ms") / mean_(As, "task_ms")) * 100, 2) if eq else None,
                r4_equal_answer_lengths=eq,
                A={k: round(mean_(As, k), 1) for k in ("read_ms", "dec_ms", "task_ms", "task_fixed_ms", "gen_tps", "read_tps")},
                B={k: round(mean_(Bs, k), 1) for k in ("read_ms", "dec_ms", "task_ms", "task_fixed_ms", "gen_tps", "read_tps")})


def record_row(name, legs, form, fans_ok):
    """A number of record (spec item 8): a valid block of one class. form ABBA (sealed: r1 A B, r2 B A) or AB (measure: one pair; the
    same-side test needs 2 legs of a side, so a pair is valid when both legs have one class N; a class T pair is a sign only)."""
    if not fans_ok[0]:
        return dict(row=name, exit=4, verdict="NO DATA (fans not at max: cooler_boost %s; checklist item 17; not a loss)" % fans_ok[1])
    if any(lg is None for lg in legs.values()):
        return dict(row=name, exit=4, verdict="NO DATA (a leg of the pair did not run: %s; not a loss)" % ", ".join(k for k, v in legs.items() if v is None))
    if any(lg.get("vals") is None for lg in legs.values()):
        return dict(row=name, exit=4, verdict="NO DATA (a leg has no ok measure record: %s; not a loss)" % ", ".join(v["lab"] for v in legs.values() if v.get("vals") is None))
    if form == "ABBA":
        o = eval_block(dict(name=name, form="ABBA", legs=legs), False, "a4")
        As, Bs = [legs["A1"], legs["A2"]], [legs["B1"], legs["B2"]]
        cls, why = o.get("cls"), "; ".join(o["why"])
        valid = o["valid"]
        ds = [pct_time(legs["A2"]["vals"]["task_fixed_ms"], legs["A1"]["vals"]["task_fixed_ms"]), pct_time(legs["B2"]["vals"]["task_fixed_ms"], legs["B1"]["vals"]["task_fixed_ms"])]
        S = a4_noise(ds, 1)[0]
        extra = "A1-A2 %s %%, B1-B2 %s %%, TOL %s %%, same-side S (task_fixed, RAW) %.2f %%" % (f2(o.get("dfA")), f2(o.get("dfB")), f2(o.get("tol"), "%.1f"), S)
        fm = o.get("fm")
    else:
        As, Bs = [legs["A"]], [legs["B"]]
        cl = [legs["A"]["cls"], legs["B"]["cls"]]
        hw = "H" in cl
        valid = (cl[0] == cl[1] and cl[0] in ("N", "T")) and not hw
        cls = cl[0] if valid else None
        why = ("hardware slowdown bit (class H)" if hw else "the 2 legs are not one class N or T (%s)" % " ".join(str(c) for c in cl)) if not valid else ""
        extra = "1 pair: no same-side test, no noise unit"
        fm = (legs["A"]["f"] + legs["B"]["f"]) / 2.0
    nums = record_numbers(As, Bs)
    shift = 100.0 * (mean([x["f"] for x in Bs]) / mean([x["f"] for x in As]) - 1.0)
    base = "read %+.2f %%, write rate %+.2f %%, task_fixed %+.2f %%, task %s (R4 %s); LEVER CLOCK SHIFT %+.1f %% (B against A); %s" % (
        nums["read_ms_gain_pct"], nums["write_tps_gain_pct"], nums["task_fixed_ms_gain_pct"], f2(nums["task_ms_gain_pct"], "%+.2f %%"),
        nums["r4_equal_answer_lengths"], shift, extra)
    r = dict(row=name, numbers=nums, cls=cls, fm=fm, legs={k: (v["lab"], v["cls"], round(v["f"], 1) if v["f"] else None) for k, v in legs.items()})
    if not valid:
        r.update(exit=4, verdict="NO DATA (%s; not a number of record; not a loss) | %s" % (why, base))
    elif cls == "T":
        r.update(exit=4, verdict="NO DATA (class T at %.0f MHz: a sign only, not a number of record, spec item 8) | %s" % (fm, base))
    else:
        r.update(exit=0, verdict="RECORD class N at %.0f MHz | %s" % (fm, base))
    return r


def s789_common(out, M):
    """the rows of every exit job: job check rows (OUT/rows.tsv), the crash row and the E2-active row of each set leg, the leg gate"""
    rows = []
    for f in read_tsv(os.path.join(out, "rows.tsv"), 4):
        x = {"fault": 5, "lever": 1, "nodata": 4, "info": 0}.get(f[1], 5)
        rows.append(dict(row="job " + f[0], exit=x, verdict="%s (%s)" % (f[2], f[3])))
    run_tags = (M.get("run_tags") or "").split()
    e2_tags = (M.get("e2_tags") or "").split()
    m1 = tuple((M.get("m1_shipped") or " ".join(M1_SHIPPED_DEFAULT)).split())
    for d in sorted(glob.glob(os.path.join(out, "legs", "*"))) + ([os.path.join(out, "leg")] if os.path.isdir(os.path.join(out, "leg")) else []):
        lab = os.path.basename(d)
        if lab == "leg":
            who, L, on = "B", 3, True
        else:
            mm = re.match(r".*-L(\d|adaptive)-r\d+-(A|B)$", lab)
            if mm:
                who, L = mm.group(2), (3 if mm.group(1) == "adaptive" else int(mm.group(1)))
                on = L == 3
            else:
                who, L, on = "B", 3, True        # rs-ref, rs-after, smoke-screen, rehearse legs: set side, L 3, drafts on
        rf = os.path.join(d, "ink-replay.jsonl")
        errs = sorted(glob.glob(os.path.join(d, "*.err")))
        if not os.path.exists(rf):
            rows.append(dict(row="leg %s" % lab, exit=5, verdict="NO VERDICT (no replay row: the leg did not end; a fault)"))
            continue
        try:
            rr = json.loads(open(rf, encoding="utf-8").readline())
        except ValueError:
            rr = {}
        if lab in ("rs-stop", "rhstop"):
            continue                               # the K14 stop leg ends by the guard stop by design (TERM): no crash row, no leg gate
        cr = crash_row(rr.get("engine_rc"), who == "B")
        if cr:
            rows.append(dict(row="crash %s" % lab, exit=cr[0], verdict=("FAIL (%s)" if cr[0] == 1 else "NO VERDICT (%s)") % cr[1]))
            continue
        tags = run_tags + ((M.get("run_tags_long") or "").split() if os.path.basename(str(rr.get("set_dir") or "").rstrip("/")) in (M.get("long_sets") or "").split() else [])
        ok, text, _m = leg_gate(rf, errs[0] if errs else "", who, L, on, tags, e2_tags, m1, adapt=False)
        rows.append(dict(row="leg %s" % lab, exit=0 if ok else 5, verdict=("ran: " + text) if ok else "NO VERDICT (the leg gate: %s; coverage, a fault, rule 18)" % text))
        if who == "B" and "e2" in e2_tags and M.get("e2_active_check", 1):
            e = e2_state(errs)
            rows.append(dict(row="e2 %s" % lab, exit=0 if e["ok"] else 5, verdict=e["why"] + ("" if e["ok"] else ": the leg ran another configuration (risk 3; a fault, rule 18)")))
    return rows


def s789_folder(out, fam):
    try:
        M = json.load(open(os.path.join(out, "mode.json"), encoding="utf-8"))
    except (OSError, ValueError) as ex:
        raise ToolFault("no mode.json in %s (%s)" % (out, ex))
    fans = fans_on(out)
    rows = s789_common(out, M)
    mode = M.get("mode")
    G = rv("s789", default={})
    if mode in ("sealed", "measure", "ctx128"):
        names = sorted(set(re.sub(r"-r\d+-(A|B)$", "", os.path.basename(d)) for d in glob.glob(os.path.join(out, "legs", "*-L*-r*-*"))))
        for k in names:
            if mode == "sealed":
                legs = {"A1": s789_leg(out, k + "-r1-A"), "B1": s789_leg(out, k + "-r1-B"), "B2": s789_leg(out, k + "-r2-B"), "A2": s789_leg(out, k + "-r2-A")}
                rows.append(record_row("RECORD " + k, legs, "ABBA", fans))
            else:
                rows.append(record_row("RECORD " + k, {"A": s789_leg(out, k + "-r1-A"), "B": s789_leg(out, k + "-r1-B")}, "AB", fans))
        if not names:
            rows.append(dict(row="records", exit=5, verdict="NO VERDICT (no pair leg in %s/legs; a fault)" % out))
    elif mode == "guard":
        g = G.get("guard", {})
        ref = s789_leg(out, "rs-ref"); aft = s789_leg(out, "rs-after")
        ref_ans = M.get("ref_ans") or ((ref or {}).get("vals") or {}).get("answers_sha16")
        try:
            st = json.load(open(os.path.join(out, "k14-stop.json"), encoding="utf-8"))
        except (OSError, ValueError):
            st = {}
        if not st.get("mid_answer"):
            rows.append(dict(row="K14 stop", exit=5, verdict="NO VERDICT (no mid-answer stop point: %s; a fault)" % (st.get("why") or "no k14-stop.json")))
        else:
            fs = st.get("free_s")
            okf = isinstance(fs, (int, float)) and fs <= g.get("free_max_s", 60)
            rows.append(dict(row="K14 card free", exit=0 if okf else 1, verdict="%s: card free %s s after the stop (max %s s)" % ("PASS" if okf else "FAIL", fs, g.get("free_max_s", 60))))
        if aft is None or aft.get("vals") is None:
            rows.append(dict(row="K14 restart", exit=5, verdict="NO VERDICT (no ok rs-after record; a fault)"))
        else:
            m = aft["vals"]; ss = (aft.get("row") or {}).get("start_s") or 1e9
            okr = ss <= g.get("ready_max_s", 75) and m.get("answered") == m.get("requests") == g.get("requests", 10) and m.get("answers_sha16") == ref_ans
            rows.append(dict(row="K14 restart", exit=0 if okr else 1, verdict="%s: ready %.1f s (max %s), %s of %s answered, answers %s (reference %s)" % (
                "PASS" if okr else "FAIL", ss, g.get("ready_max_s", 75), m.get("answered"), m.get("requests"), m.get("answers_sha16"), ref_ans)))
        v = [int(x) for x in open(os.path.join(out, "smoke-memav.txt")).read().split() if x.isdigit()] if os.path.exists(os.path.join(out, "smoke-memav.txt")) else []
        lo = min(v) if v else 0
        okm = bool(v) and lo >= g.get("min_av_kb", 6291456)
        rows.append(dict(row="K13 smoke", exit=0 if okm else (1 if v else 5), verdict="%s: lowest MemAvailable %.2f GiB (min %.2f), %d samples" % (
            "PASS" if okm else ("FAIL" if v else "NO VERDICT (no samples)"), lo / 1048576, g.get("min_av_kb", 6291456) / 1048576, len(v))))
    elif mode == "soak":
        rows += soak_rows(out, fans)
    elif mode == "rehearse":
        rows.append(dict(row="rehearse", exit=0, verdict="the rehearsal rows above; leg times in legs.tsv (timeouts = %.1f x these times, RWR R2)" % rv("rehearse", "timeout_factor", default=1.5)))
    else:
        raise ToolFault("mode.json mode %r is not guard, sealed, measure, ctx128, soak or rehearse" % mode)
    return M, rows


def soak_rows(out, fans):
    """K15 soak gates (box ink_s789_soak.sh:130-260, the SUM_PY text, moved here; G-FLAT is NO DATA when the fans are not at max).
    The card temperature comes from the env.gpu rows of the leg (column 6) in place of the nvs rows."""
    g = rv("s789", "soak", default={})
    D = os.path.join(out, "leg")
    rows, fail = [], []
    try:
        refs = json.load(open(os.path.join(out, "soak-refs.json"), encoding="utf-8"))
    except (OSError, ValueError):
        return [dict(row="soak", exit=5, verdict="NO VERDICT (no soak-refs.json; a fault)")]
    try:
        rr = [json.loads(l) for l in open(os.path.join(D, "ink-replay.jsonl"), encoding="utf-8") if l.strip()]
    except (OSError, ValueError):
        return [dict(row="soak", exit=5, verdict="NO VERDICT (no replay row of the soak leg; a fault)")]
    d = rr[0] if len(rr) == 1 else {}
    m = d.get("measure") or {}
    if not d.get("ok") or m.get("answered") != m.get("requests"):
        fail.append("G-STOP: the leg is not ok or not every request is answered (%s of %s)" % (m.get("answered"), m.get("requests")))
    rq = [json.loads(l) for l in open(d["requests_file"], encoding="utf-8") if l.strip()] if d.get("requests_file") and os.path.exists(d["requests_file"]) else []
    rq = [r for r in rq if r.get("split") == "measure"]
    man = json.load(open(os.path.join(out, "soak-set", "manifest.json"), encoding="utf-8"))
    mq = [q for q in man["requests"] if q["set"] == "measure"]
    if len(rq) != len(mq):
        fail.append("G-STOP: %d measure rows, the soak set has %d" % (len(rq), len(mq)))
    rel = lambda f, s: f.replace(chr(92), "/").split("/replay/%s/" % s)[-1]
    for i, (r, q) in enumerate(zip(rq, mq)):
        r["i"] = i; r["pass"] = q["pass"]; r["src"] = q["source_set"]; r["rel"] = rel(r["file"], q["source_set"])
    by = {}
    for r in rq:
        by.setdefault(r["pass"], []).append(r)
    errs = glob.glob(os.path.join(D, "*.err"))
    txt = open(errs[0], encoding="utf-8", errors="replace").read() if errs else ""
    ev = [l for l in txt.splitlines() if re.search(r"(disabling|enabling|re-enabl\w*) DSpark", l, re.I)]
    drafted = [r["i"] for r in rq if (r.get("drafts_offered") or 0) > 0]
    off_from = (max(drafted) + 1) if (ev and drafted) else (0 if ev else None)

    def chain_start(r):
        j = r["i"]
        while j > 0 and (rq[j].get("reused") or 0) > 0 and rq[j - 1]["pass"] == r["pass"]:
            j -= 1
        return j
    for r in rq:
        on = off_from is None or r["i"] < off_from
        pre = off_from is None or chain_start(r) < off_from
        r["path"] = "drafted" if on else ("plain" if not pre else "mixed")

    def refmap(p, src, first=False):   # keys in the rel form of the soak rows (a reference with absolute file paths gives the same keys)
        o = {}
        try:
            for l in open(p, encoding="utf-8"):
                if not l.strip():
                    continue
                x = json.loads(l)
                if x.get("split") != "measure":
                    continue
                k = rel(x["file"], src)
                if first:
                    o.setdefault(k, x.get("answer_sha16"))
                else:
                    o[k] = x.get("answer_sha16")
        except (OSError, ValueError):
            pass
        return o
    RL, RS, RP = refmap(refs.get("refl", ""), "ink-long-v1"), refmap(refs.get("refs", ""), "ink-v1"), refmap(refs.get("refp", ""), "ink-v1", True)
    if not RL or not RS:
        fail.append("G-ANS: no stage 8 reference rows (refl %d, refs %d)" % (len(RL), len(RS)))
    checks, first_plain = [], {}
    for r in rq:
        k = (r["src"], r["rel"]); h = r.get("answer_sha16")
        if r["pass"] == 1:
            ref = (RS if r["src"] == "ink-v1" else RL).get(r["rel"])
            checks.append((1, r["rel"], r["path"], "stage-8 B leg", ref is not None and h == ref)); continue
        if r["path"] == "plain":
            if r["src"] == "ink-v1" and r["rel"] in RP:
                checks.append((r["pass"], r["rel"], "plain", "shipped plain", h == RP[r["rel"]]))
            if k in first_plain:
                checks.append((r["pass"], r["rel"], "plain", "first plain pass %d" % first_plain[k][0], h == first_plain[k][1]))
            else:
                first_plain[k] = (r["pass"], h)
        elif r["path"] == "drafted":
            p1 = next((x for x in by.get(1, []) if x["rel"] == r["rel"] and x["src"] == r["src"] and x["path"] == "drafted"), None)
            if p1:
                checks.append((r["pass"], r["rel"], "drafted", "pass 1 drafted", h == p1.get("answer_sha16")))
    mis = [c for c in checks if not c[4]]
    if mis:
        fail.append("G-ANS: %d same-path answer(s) differ, first %s" % (len(mis), [c[:4] for c in mis[:3]]))
    rss = [l.split() for l in open(os.path.join(out, "rss.txt")) if len(l.split()) == 3] if os.path.exists(os.path.join(out, "rss.txt")) else []
    pids = sorted({x[1] for x in rss})
    if len(pids) != 1:
        fail.append("G-STOP: engine pids in the RSS samples %s (an engine stop)" % pids)
    rvv = [(float(t), int(k) / 1024.0) for t, _, k in rss]
    g10 = None
    if rvv:
        tend = rvv[-1][0]; last = [v for t, v in rvv if tend - t <= 600]
        g10 = last[-1] - last[0] if last else None
        if g10 is not None and g10 > max(g.get("rss_growth_min_mib", 64.0), g.get("rss_growth_pct", 1.0) / 100.0 * rvv[-1][1]):
            fail.append("G-RSS: RSS grew %.1f MiB in the last 10 min" % g10)
    else:
        fail.append("G-RSS: no RSS samples")
    mw = [int(l.split()[1]) for l in open(os.path.join(out, "memav.txt")) if len(l.split()) == 2 and l.split()[1].isdigit()] if os.path.exists(os.path.join(out, "memav.txt")) else []
    if not mw or min(mw) < g.get("min_av_kb", 6291456):
        fail.append("G-MEM: lowest MemAvailable %.2f GiB" % ((min(mw) if mw else 0) / 1048576))
    el = re.findall(r"^.*(CUDA error|\"tp\":\"FAIL\"|\berror\b).*$", txt, re.M | re.I)
    if el:
        fail.append("G-ERR: %d error line(s)" % len(el))
    mins = (rvv[-1][0] - rvv[0][0]) / 60.0 if len(rvv) > 1 else 0.0
    if mins < g.get("min_minutes", 30):
        fail.append("G-STOP: the engine ran %.1f min, under %s" % (mins, g.get("min_minutes", 30)))

    def tps(rs):
        gg = sum(r.get("gen") or 0 for r in rs); ms = sum(r.get("dec_ms") or 0 for r in rs)
        return round(gg / ms * 1e3, 2) if ms else None
    pas = {p: {"paths": sorted({r["path"] for r in rs}), "write_tps": tps(rs), "read_s": round(sum(r.get("read_ms") or 0 for r in rs) / 1e3, 2)} for p, rs in sorted(by.items())}
    same = [p for p in pas if pas[p]["paths"] in (["plain"], ["drafted"])]
    flat = None
    if len(same) >= 2:
        v = [pas[p]["write_tps"] for p in same]
        flat = round((max(v) - min(v)) / (sum(v) / len(v)) * 100, 2)
    lv = leg_vals(sorted(glob.glob(os.path.join(D, "*.env.gpu"))))
    temps = []
    for fn in glob.glob(os.path.join(D, "*.env.gpu")):
        for l in open(fn, errors="replace"):
            p_ = [x.strip() for x in l.split(",")]
            if len(p_) >= 8:
                try:
                    temps.append(float(p_[5]))
                except ValueError:
                    pass
    for f_ in fail:
        rows.append(dict(row="soak " + f_.split(":")[0], exit=1, verdict="FAIL (%s)" % f_))
    if not fail:
        rows.append(dict(row="soak gates", exit=0, verdict="PASS: G-STOP G-ANS G-MEM G-RSS G-ERR: %.1f min, %d requests, %d same-path checks, 0 differ; RSS growth last 10 min %s MiB; lowest MemAvailable %.2f GiB; card temp max %s C; leg class %s at %s MHz" % (
            mins, len(rq), len(checks), f2(g10, "%.1f"), min(mw) / 1048576, max(temps) if temps else "-", lv.get("cls"), f2(lv.get("f"), "%.0f"))))
    if not fans[0]:
        rows.append(dict(row="soak G-FLAT", exit=4, verdict="NO DATA (fans not at max: cooler_boost %s; not a loss)" % fans[1]))
    elif flat is None:
        rows.append(dict(row="soak G-FLAT", exit=4, verdict="NO DATA (fewer than 2 one-path passes; not a loss)"))
    else:
        okf = flat <= g.get("flat_max_pct", 2.0)
        rows.append(dict(row="soak G-FLAT", exit=0 if okf else 1, verdict="%s: write-rate spread %.2f %% over the one-path passes %s (max %s %%)" % ("PASS" if okf else "FAIL", flat, same, g.get("flat_max_pct", 2.0))))
    return rows


# ---- a v1 job log of the stage 7-9 jobs (the ink-s789-*-6 and -7 records; their result folders are on the box only)
S789_LEGLINE = re.compile(r"^\s+(\S+): (A|B) L(\d): read ([\d.]+) s \((\d+) tok, ([\d.]+) tok/s\) \+ write ([\d.]+) s \((\d+) tok, ([\d.]+) tok/s, ([\d.]+) tok a step\) = task ([\d.]+) s \(fixed ([\d.]+) s\).*?answers ([0-9a-f]+)")


def s789_log(path):
    """-> (record word, record exit, rows of the library map). The record word is the end line of the v1 job (exit 1 at 'FAIL (a leg or a
    check failed)' / 'FAIL (a gate or the leg failed)'; exit 0 at the DONE line with no FAIL end line). The library map classes each FAIL
    line: the leg gate (coverage) and a leg exit = a fault (5); a K13 / K14 / SOAK FAIL = a valid FAIL (1); a pair from a log has no
    clock rows: RECORD-UNCLASSED (exit 0; the v1 jobs ran before VALIDITY v2)."""
    txt = open(path, encoding="utf-8", errors="replace").read()
    lines = txt.splitlines()
    if re.search(r": FAIL \(a (leg or a check|gate or the leg) failed\)", txt):
        rec = ("FAIL", 1)
    elif re.search(r"^INK-(CONF \w+|SOAK) DONE ", txt, re.M):
        rec = ("PASS", 0)
    else:
        rec = ("NO VERDICT (no end line)", 5)
    rows = []
    for i, l in enumerate(lines):
        mm = re.match(r"^FAIL (\S+): (.*)$", l)
        if mm:
            prev = lines[i - 1].strip() if i else ""
            if "the leg gate" in mm.group(2):
                rows.append(dict(row="leg " + mm.group(1), exit=5, verdict="NO VERDICT (the leg gate: %s; coverage, a fault, rule 18)" % prev))
            elif mm.group(1) in ("K14", "K13", "soak"):
                rows.append(dict(row=mm.group(1), exit=1 if "guard stop" not in mm.group(2) else 5, verdict="FAIL (%s)" % mm.group(2)))
            else:
                rows.append(dict(row="leg " + mm.group(1), exit=5, verdict="NO VERDICT (%s; a fault)" % mm.group(2)))
        for key in ("K14 restart", "K13 smoke"):
            if l.startswith(key + " "):
                rows.append(dict(row=key, exit=0 if l.startswith(key + " PASS") else 1, verdict=l))
        if l.startswith("K14: card free"):
            fs = float(re.search(r"free ([\d.]+) s", l).group(1))
            rows.append(dict(row="K14 card free", exit=0 if fs <= rv("s789", "guard", "free_max_s", default=60) else 1, verdict=l))
        if l.startswith("SOAK "):
            rows.append(dict(row="soak gates", exit=0 if l.startswith("SOAK PASS") else 1, verdict=l[:300]))
    legs = {}
    for l in lines:
        mm = S789_LEGLINE.match(l)
        if mm:
            legs[mm.group(1)] = dict(who=mm.group(2), read_s=float(mm.group(4)), gen_tps=float(mm.group(9)), task_fixed_s=float(mm.group(12)), ans=mm.group(13))
    pairs = sorted(set(re.sub(r"-r\d+-(A|B)$", "", k) for k in legs if re.search(r"-L\d-r\d+-(A|B)$", k)))
    for k in pairs:
        A = [v for kk, v in legs.items() if kk.startswith(k + "-r") and kk.endswith("-A")]
        B = [v for kk, v in legs.items() if kk.startswith(k + "-r") and kk.endswith("-B")]
        if not A or not B:
            rows.append(dict(row="RECORD " + k, exit=4, verdict="NO DATA (a side has no leg line in the log: A %d, B %d; not a loss)" % (len(A), len(B))))
            continue
        mr = lambda xs, kk: sum(x[kk] for x in xs) / len(xs)
        rows.append(dict(row="RECORD " + k, exit=0, verdict="RECORD-UNCLASSED (a log record has no clock rows) | read %+.2f %%, write rate %+.2f %%, task_fixed %+.2f %% (A %d, B %d legs)" % (
            (1 - mr(B, "read_s") / mr(A, "read_s")) * 100, (mr(B, "gen_tps") / mr(A, "gen_tps") - 1) * 100, (1 - mr(B, "task_fixed_s") / mr(A, "task_fixed_s")) * 100, len(A), len(B))))
    return rec, rows


# ---------------------------------------------------------------- the class B quality job (ink-classb-qual-3: no speed row)
def classb_rows(logs):
    word = None
    for p in logs:
        try:
            for l in open(p, encoding="utf-8", errors="replace"):
                mm = re.match(r"^CLASSB VERDICT v\d+: (PASS|REVIEW|FAIL|INCOMPLETE)", l)
                if mm:
                    word = mm.group(1)
        except OSError:
            pass
    if word is None:
        return [dict(row="classb quality", exit=5, verdict="NO VERDICT (no 'CLASSB VERDICT' line in %s; a fault)" % list(logs))]
    x = {"PASS": 0, "REVIEW": 0, "FAIL": 1, "INCOMPLETE": 5}[word]
    return [dict(row="classb quality", exit=x, verdict="%s (the quality verdict of the job, ink_classb_qual_v3.sh:22; not a speed row: no addendum 4 rule applies; INCOMPLETE = a missing record = 5, interp)" % word)]


# ---------------------------------------------------------------- one entry for every family; the job-end verdict line
S789_FAMS = ("s789guard", "s789sealed", "s789measure", "s789soak", "s789ctx128", "s789rehearse")


def detect_any(out, fam, logs):
    if fam:
        return fam
    if os.path.isfile(out) and out.endswith(".log"):
        b = os.path.basename(out)
        for k in ("guard", "sealed", "measure", "soak"):
            if b.startswith("ink-s789-%s" % k):
                return "s789%s" % k
    if os.path.isdir(out) and os.path.exists(os.path.join(out, "mode.json")):
        try:
            if str(json.load(open(os.path.join(out, "mode.json"))).get("mode")).startswith("p1"):
                return "p1probe"      # the family p1probe: mode p1probe or p1rehearse (desk p1probe\p1_probe.sh)
            fam1 = one_family(json.load(open(os.path.join(out, "mode.json"))).get("mode"))
            if fam1:
                return fam1      # WP11: one-ink, one-ds, one-lane, calib
            return "s789" + json.load(open(os.path.join(out, "mode.json")))["mode"]
        except (OSError, ValueError, KeyError):
            pass
    if "classb-qual" in os.path.basename(os.path.normpath(out)):
        return "classbq"
    if "confirm-set16" in os.path.basename(os.path.normpath(out)):
        return "confirm16"
    return detect_family(out, None)


def score_any(out, fam=None, script=None, logs=()):
    """-> dict(job, family, rows [{row, exit, verdict}], word, exit, lines). Every family of this tool."""
    gate = power_gate()
    if gate:
        raise ToolFault(gate)
    fam = detect_any(out, fam, logs)
    res = dict(tool="score.py v3", rules=RULES_PATH, rules_sha16=sha16_file(RULES_PATH), family=fam, result=out)
    if fam in S789_FAMS:
        if os.path.isfile(out):
            rec, rows = s789_log(out)
            res.update(job=os.path.basename(out)[:-4], record=dict(word=rec[0], exit=rec[1]), form="v1 job log")
        else:
            M, rows = s789_folder(out, fam)
            res.update(job=M.get("job") or os.path.basename(os.path.dirname(os.path.normpath(out))), mode=M, form="result folder")
            tr = taint_read([os.path.join(out, "taint.jsonl")], res["job"], [(l["label"], l["t0"], l["t1"]) for l in read_legs_tsv(out)])
            res["taint"] = tr
    elif fam == "p1probe":
        rows, info = p1_rows_for(out, sys.modules[__name__])
        res.update(job=info["job"], mode=info["mode"], form="result folder", taint=info["taint"], p1_values=info["p1_values"])
    elif fam in ("one-ink", "one-ds", "one-ds-spill", "one-lane", "one-swap", "calib"):
        rows, info = one_rows_for(out, sys.modules[__name__])
        res.update(job=info["job"], mode=info["mode"], form="result folder", taint=info["taint"], one_values=info["one_values"])
    elif fam == "confirm16":
        lg = list(logs) or glob.glob(os.path.join(os.path.dirname(os.path.normpath(out)), "*.log"))
        rows = confirm16_rows(out, lg)
        res.update(job=os.path.basename(os.path.dirname(os.path.normpath(out))) or os.path.basename(out), form="result folder")
        res["taint"] = taint_read([os.path.join(out, "taint.jsonl")], None)
    elif fam == "classbq":
        rows = classb_rows(list(logs) or glob.glob(os.path.join(out, "*.log")) + glob.glob(os.path.join(os.path.dirname(os.path.normpath(out)), "*.log")))
        res.update(job=os.path.basename(os.path.normpath(out)), form="job log")
    else:
        r, lines = rescore(out, fam, script, logs)
        rows = [dict(row=x["row"], exit=x["a4_exit"], verdict="%s (addendum 4; parts %s)" % (x["a4"], ", ".join(x["parts"]))) for x in r["job_rows"]]
        res.update(job=r["job"], detail=r, form="result folder", detail_lines=lines)
        tr = taint_read([os.path.join(out, "taint.jsonl")], None)
        res["taint"] = tr
    res["rows"] = rows
    w, x = row_combine([r["exit"] for r in rows]) if rows else ("NO VERDICT", 5)
    res["word"], res["exit"] = w, x
    return res


def verdict_lines(res):
    L = ["ROW %s: %s exit %d" % (r["row"], r["verdict"], r["exit"]) for r in res["rows"]]
    if res.get("record"):
        L.append("RECORD OF THE JOB (v1 log): %s exit %d" % (res["record"]["word"], res["record"]["exit"]))
    if res.get("taint"):
        L.append(res["taint"]["text"])
    bad = [r["row"] for r in res["rows"] if r["exit"] == res["exit"] and res["exit"] != 0]
    L.append("JOB VERDICT: %s%s exit %d" % (res["word"], (" (rows: %s)" % ", ".join(bad[:8])) if bad else "", res["exit"]))
    return L


def can_decide(out, fam=None):
    """SR 19 (STANDING-RULES.md:20) and spec item 9: 4 when the job can no longer decide (a class H leg; or each speed row has 2 invalid
    blocks in sequence; or every lever leg so far failed), else 0. The job calls it after each block (joblib.sh jl_sr19)."""
    for f in glob.glob(os.path.join(out, "**", "*.env.gpu"), recursive=True):
        if leg_vals([f]).get("cls") == "H":
            return 4, "a class H leg (%s): hardware slowdown bit" % os.path.relpath(f, out)
    lv = [l for l in read_legs_tsv(out) if l["kind"] == "lever"]
    if len(lv) >= 2 and all(l["rc"] != 0 for l in lv[-2:]):
        return 4, "the last 2 lever legs failed (%s)" % ", ".join(l["label"] for l in lv[-2:])
    return 0, "the job can still decide"


# ---------------------------------------------------------------- self-test 2: records copied from the box (RWR cause 2)
DATA_DEFAULT = os.path.join(HOME, "or-work", "rescore-a4", "data")      # on the box: JL_DATA=/data/apps/inkling2/results (the same layout)
V6LOGS = os.path.join(HERE, "testdata", "v6logs")


def _selftest2():
    """The checks on real records. JL_DATA = the folder of <job>/<job>-<stamp> result folders (desk: the rescore-a4 copies of the box
    folders; box: /data/apps/inkling2/results). A check whose record is not there is a SKIP (counted, never a PASS)."""
    import shutil, tempfile
    ok, bad, skip = [], [], []

    def check(name, cond, info=""):
        (ok if cond else bad).append(name)
        print("%s %s %s" % ("PASS" if cond else "FAIL", name, info))

    def sk(name, why):
        skip.append(name); print("SKIP %s (%s)" % (name, why))
    data = os.environ.get("JL_DATA") or DATA_DEFAULT

    def rdir(job):
        c = sorted(glob.glob(os.path.join(data, job, job + "-2*")))
        return c[-1] if c else None
    tmp = tempfile.mkdtemp(prefix="score-st2-")
    # 1. the power gate and the rule file (R4)
    check("power gate: the rule file in force has its power table", power_gate() is None, str(power_gate()))
    # 2. the v6 / v7 job logs of the stage 7-9 jobs (box copies, boxcopy-1230/stage789): the verdicts of record
    want = {"ink-s789-guard-6.log": (0, 0), "ink-s789-guard-7.log": (0, 0), "ink-s789-measure-6.log": (1, 5), "ink-s789-sealed-6.log": (1, 5),
            "ink-s789-soak-6.log": (0, 0), "ink-s789-measure-7.log": (0, 0)}
    for f, (wrec, wlib) in sorted(want.items()):
        p = os.path.join(V6LOGS, f)
        if not os.path.exists(p):
            sk("v6 log %s" % f, "no %s" % p); continue
        r = score_any(p)
        check("v6 log %s: record exit %d, library map exit %d" % (f, wrec, wlib), r["record"]["exit"] == wrec and r["exit"] == wlib,
              "record %s, library %s exit %d; rows %s" % (r["record"]["word"], r["word"], r["exit"], [(x["row"], x["exit"]) for x in r["rows"] if x["exit"]][:4]))
    p = os.path.join(V6LOGS, "ink-s789-measure-6.log")
    if os.path.exists(p):
        r = score_any(p)
        rows = {x["row"]: x for x in r["rows"]}
        check("v6 measure-6: the 2 denset leg-gate FAIL lines are coverage faults (5), not losses", sum(1 for x in r["rows"] if x["row"].startswith("leg ") and x["exit"] == 5) == 2
              and "denset" in rows.get("leg rt8k-set-measure-L2-r1-B", {}).get("verdict", ""), str([x["row"] for x in r["rows"] if x["exit"] == 5]))
        vv = rows.get("RECORD ink-v1-measure-L3", {}).get("verdict", ""); mm_ = re.search(r"read ([+-][\d.]+) %", vv)
        check("v6 measure-6: RECORD ink-v1-measure-L3 read = the PAIR line of the log (+14.45 %, +-0.05; the log rounds to 10 ms)", bool(mm_) and abs(float(mm_.group(1)) - 14.45) <= 0.05,
              rows.get("RECORD ink-v1-measure-L3", {}).get("verdict", "")[:120])
    # 3. the real result folders of 29 Nov (the old families): the addendum 4 verdicts of record (rescore-a4 out/SUMMARY.md, 11:33)
    exp = {"ink-b138uqk-2": {"noloss_read": 0, "noloss_write": 0}, "ink-b143pfdet-2": {"noloss8_write": 0, "noloss8_task": 0},
           "ink-gate-b139oc2-1": {"S8": 0}, "ink-gate-b139oc3-1": {"S8": 4}}
    for job, w in sorted(exp.items()):
        d = rdir(job)
        fam = detect_family(d or job, None) if d else None
        if not d:
            sk("real folder %s" % job, "no result folder under %s" % data); continue
        if not os.path.isfile(DESK_SCRIPTS.get(fam, "")):
            sk("real folder %s" % job, "no job script %s for the constants" % DESK_SCRIPTS.get(fam)); continue
        logs = glob.glob(os.path.join(data, job, "*.log"))
        r = score_any(d, logs=logs)
        got = {x["row"]: x["exit"] for x in r["rows"]}
        check("real folder %s: rows %s (the record of SUMMARY.md)" % (job, w), got == w, str(got))
        if job == "ink-b143pfdet-2":
            srcs = [x.get("bar_src") for x in r["detail"]["rows"]]
            check("real folder %s: each bar comes from the rule file" % job, all(s and s.startswith("rule file") for s in srcs), str(srcs))
            # the R1 falsifier: change one bar in the rule file; the verdict changes; 0 job scripts change
            shs = lambda: {f: sha16_file(f) for f in glob.glob(os.path.join(HERE, "*.sh")) + glob.glob(os.path.join(HERE, "exit16", "*.sh"))}
            jobs_sha = shs()
            R2 = json.loads(json.dumps(RULES)); R2["bars"]["b143"]["noloss8_write"] = {"const": 0.10, "src": "selftest: a changed bar"}
            rp = os.path.join(tmp, "rules2.json"); json.dump(R2, open(rp, "w"))
            old = (globals()["RULES"], globals()["RULES_PATH"], globals()["POWER_PATH"])
            globals()["RULES"], globals()["RULES_PATH"], globals()["POWER_PATH"] = R2, rp, os.path.join(tmp, "power2.json")
            try:
                try:
                    score_any(d, logs=logs); refused = False
                except ToolFault:
                    refused = True
                check("R4: a changed rule file with no power table is refused (exit 5)", refused)
                pt = power_table(runs=500); write_power(pt, globals()["POWER_PATH"], os.path.join(tmp, "power2.md"))
                r2 = score_any(d, logs=logs)
                g2 = {x["row"]: x["exit"] for x in r2["rows"]}
                check("R1 falsifier: bar noloss8_write 2.24 -> 0.10 in the rule file: the row becomes NO DATA (4), the task row stays 0", g2 == {"noloss8_write": 4, "noloss8_task": 0}, str(g2))
            finally:
                globals()["RULES"], globals()["RULES_PATH"], globals()["POWER_PATH"] = old
            check("R1 falsifier: 0 job scripts changed (sha16 of each *.sh beside score.py before = after)", jobs_sha == shs(), "%d scripts" % len(jobs_sha))
    # 4. the shared record checks on real legs (ink-b143pfdet-2 set v16 legs; ink-b138uqk-2 GGUF legs)
    b143, b138 = rdir("ink-b143pfdet-2"), rdir("ink-b138uqk-2")
    if b143:
        c8 = os.path.join(b143, "c8")
        e = e2_state(glob.glob(os.path.join(c8, "*.err")))
        check("E2 check on the real c8 leg: ACTIVE", e["ok"] and e["active"] >= 1 and e["standby"] == 0, e["why"])
        e = e2_state(glob.glob(os.path.join(b143, "a4-p8", "*.err")))
        check("E2 check on the real a4-p8 leg (INK_PFDET_A4 standby): NOT ACTIVE", not e["ok"] and e["standby"] >= 1, e["why"][:160])
        rf, ef = os.path.join(c8, "ink-replay.jsonl"), glob.glob(os.path.join(c8, "*.err"))[0]
        g = leg_gate(rf, ef, "B", 3, True, ["ot5", "rl1", "pfx"], ["e2"])
        check("leg gate on the real c8 leg (B, L 3, drafts on, tags ot5 rl1 pfx): ran", g[0], g[1][:140])
        g = leg_gate(rf, ef, "B", 3, True, ["ot5", "zzz"], ["e2"])
        check("leg gate: a tag with no RUN record -> 'set leg without a RUN line'", (not g[0]) and "zzz" in g[1], g[1])
        g = leg_gate(rf, ef, "A", 3, True, ["ot5"], ["e2"])
        check("leg gate: a set leg in the A (anchor) role -> 'anchor leg with lever line(s)'", (not g[0]) and "anchor leg" in g[1], g[1])
        g = leg_gate(rf, ef, "B", 3, False, ["ot5"], ["e2"])
        check("leg gate: drafts off asked on a drafted leg -> refused", (not g[0]) and "drafts off asked" in g[1], g[1])
        g = leg_gate(rf, ef, "B", 2, True, ["ot5"], ["e2"])
        check("leg gate: L 2 asked, no INK_LOOPS=2 line -> refused", (not g[0]) and "INK_LOOPS=2" in g[1], g[1])
        rr = json.loads(open(rf).readline())
        check("crash row: the real c8 leg (engine_rc %s, stop %s) has no crash row" % (rr.get("engine_rc"), rr.get("stop")), crash_row(rr.get("engine_rc"), True) is None)
        # 4b. an exit-job result folder made of real legs (re-labelled): sealed ABBA L3 = c8, p8, p8-r2, c8-r2
        so = os.path.join(tmp, "ink-s789-sealed-16", "ink-s789-sealed-16-x")
        os.makedirs(os.path.join(so, "legs"))
        for lab, src in (("ink-v1-sealed-L3-r1-A", "c8"), ("ink-v1-sealed-L3-r1-B", "p8"), ("ink-v1-sealed-L3-r2-B", "p8-r2"), ("ink-v1-sealed-L3-r2-A", "c8-r2")):
            shutil.copytree(os.path.join(b143, src), os.path.join(so, "legs", lab))
        shutil.copy(os.path.join(b143, "fans.txt"), os.path.join(so, "fans.txt"))
        json.dump(dict(job="ink-s789-sealed-16", mode="sealed", run_tags="ot5 rl1 pfx", e2_tags="e2"), open(os.path.join(so, "mode.json"), "w"))
        r = score_any(so)
        rows = {x["row"]: x for x in r["rows"]}
        rec = rows.get("RECORD ink-v1-sealed-L3", {})
        check("exit folder (real legs): the sealed ABBA block is a valid class N RECORD", rec.get("exit") == 0 and rec.get("verdict", "").startswith("RECORD class N"), rec.get("verdict", "")[:160])
        check("exit folder (real legs): the set legs in the A role fail the leg gate (5); the B legs ran with E2 ACTIVE",
              rows["leg ink-v1-sealed-L3-r1-A"]["exit"] == 5 and rows["leg ink-v1-sealed-L3-r1-B"]["exit"] == 0 and rows["e2 ink-v1-sealed-L3-r1-B"]["exit"] == 0 and r["exit"] == 5,
              str([(k, v["exit"]) for k, v in rows.items()]))
        open(os.path.join(so, "fans.txt"), "w").write("off\n")
        r = score_any(so); rec = {x["row"]: x for x in r["rows"]}["RECORD ink-v1-sealed-L3"]
        check("exit folder: fans not at max -> the RECORD row is NO DATA (4)", rec["exit"] == 4 and "fans" in rec["verdict"], rec["verdict"][:90])
        open(os.path.join(so, "fans.txt"), "w").write("on\n")
        shutil.rmtree(os.path.join(so, "legs", "ink-v1-sealed-L3-r1-B")); shutil.copytree(os.path.join(b143, "a4-p8"), os.path.join(so, "legs", "ink-v1-sealed-L3-r1-B"))
        r = score_any(so); rows = {x["row"]: x for x in r["rows"]}
        check("exit folder: a B leg with an '[ink-e2] standby' record -> the E2 row is a fault (5)", rows["e2 ink-v1-sealed-L3-r1-B"]["exit"] == 5, rows["e2 ink-v1-sealed-L3-r1-B"]["verdict"][:120])
        # measure form (one pair A B) and the 128K form, real legs; the crash row from a seeded engine rc
        mo = os.path.join(tmp, "ink-s789-measure-16", "ink-s789-measure-16-x"); os.makedirs(os.path.join(mo, "legs"))
        for lab, src in (("ink-ctx128-v1-measure-L3-r1-A", "c8"), ("ink-ctx128-v1-measure-L3-r1-B", "p8")):
            shutil.copytree(os.path.join(b143, src), os.path.join(mo, "legs", lab))
        shutil.copy(os.path.join(b143, "fans.txt"), os.path.join(mo, "fans.txt"))
        json.dump(dict(job="ink-s789-measure-16", mode="measure", run_tags="ot5", e2_tags="e2"), open(os.path.join(mo, "mode.json"), "w"))
        r = score_any(mo); rec = {x["row"]: x for x in r["rows"]}["RECORD ink-ctx128-v1-measure-L3"]
        check("exit folder: a measure pair of one class N is a RECORD (1 pair, no noise unit)", rec["exit"] == 0 and "1 pair" in rec["verdict"], rec["verdict"][:140])
        rf2 = os.path.join(mo, "legs", "ink-ctx128-v1-measure-L3-r1-B", "ink-replay.jsonl")
        d_ = json.loads(open(rf2).readline()); d_["engine_rc"] = -11; open(rf2, "w").write(json.dumps(d_) + "\n")
        r = score_any(mo); rows = {x["row"]: x for x in r["rows"]}
        check("crash row: engine rc -11 in a B (lever) leg -> FAIL (1)", rows.get("crash ink-ctx128-v1-measure-L3-r1-B", {}).get("exit") == 1, str(rows.get("crash ink-ctx128-v1-measure-L3-r1-B")))
        d_["engine_rc"] = -9; open(rf2, "w").write(json.dumps(d_) + "\n")
        r = score_any(mo); rows = {x["row"]: x for x in r["rows"]}
        check("crash row: engine rc -9 (OOM kill) -> a fault (5), never FAIL", rows.get("crash ink-ctx128-v1-measure-L3-r1-B", {}).get("exit") == 5 and r["exit"] == 5, str(rows.get("crash ink-ctx128-v1-measure-L3-r1-B")))
        rf3 = os.path.join(mo, "legs", "ink-ctx128-v1-measure-L3-r1-A", "ink-replay.jsonl")
        d3 = json.loads(open(rf3).readline()); d3["engine_rc"] = -11; open(rf3, "w").write(json.dumps(d3) + "\n")
        r = score_any(mo); rows = {x["row"]: x for x in r["rows"]}
        check("crash row: engine rc -11 in an A (anchor) leg -> a fault (5)", rows.get("crash ink-ctx128-v1-measure-L3-r1-A", {}).get("exit") == 5, str(rows.get("crash ink-ctx128-v1-measure-L3-r1-A")))
        # soak gates on a real leg (c8 as the one engine leg); RSS and MemAvailable samples in the box forms of the soak job
        ko = os.path.join(tmp, "ink-s789-soak-16", "ink-s789-soak-16-x"); shutil.copytree(c8, os.path.join(ko, "leg"))
        req = os.path.join(ko, "leg", os.path.basename(json.loads(open(rf).readline())["requests_file"]))
        dd = json.loads(open(os.path.join(ko, "leg", "ink-replay.jsonl")).readline()); dd["requests_file"] = req
        open(os.path.join(ko, "leg", "ink-replay.jsonl"), "w").write(json.dumps(dd) + "\n")
        meas = [json.loads(l) for l in open(req) if l.strip() and json.loads(l).get("split") == "measure"]
        os.makedirs(os.path.join(ko, "soak-set"))
        json.dump({"requests": [{"set": "measure", "pass": 1, "source_set": "ink-v1", "file": q["file"]} for q in meas]}, open(os.path.join(ko, "soak-set", "manifest.json"), "w"))
        json.dump({"refl": req, "refs": req, "refp": req, "passes": 1}, open(os.path.join(ko, "soak-refs.json"), "w"))
        shutil.copy(os.path.join(b143, "fans.txt"), os.path.join(ko, "fans.txt"))
        open(os.path.join(ko, "rss.txt"), "w").write("".join("%d 4242 %d\n" % (1795964000 + 10 * i, 9538 * 1024 + i) for i in range(190)))
        open(os.path.join(ko, "memav.txt"), "w").write("".join("%d %d\n" % (1795964000 + i, 50 * 1048576) for i in range(1900)))
        json.dump(dict(job="ink-s789-soak-16", mode="soak", run_tags="ot5", e2_tags="e2"), open(os.path.join(ko, "mode.json"), "w"))
        r = score_any(ko); rows = {x["row"]: x for x in r["rows"]}
        check("soak gates on a real leg (31.5 min of RSS rows, 1 pid): PASS", rows.get("soak gates", {}).get("exit") == 0, str([(k, v["exit"], v["verdict"][:60]) for k, v in rows.items() if v["exit"]]))
        check("soak G-FLAT with 1 pass -> NO DATA (4)", rows.get("soak G-FLAT", {}).get("exit") == 4, rows.get("soak G-FLAT", {}).get("verdict"))
        open(os.path.join(ko, "rss.txt"), "a").write("%d 4343 9700000\n" % (1795964000 + 1900))
        r = score_any(ko); rows = {x["row"]: x for x in r["rows"]}
        check("soak: a second engine pid in the RSS rows -> G-STOP FAIL (1)", rows.get("soak G-STOP", {}).get("exit") == 1, str(rows.get("soak G-STOP")))
        open(os.path.join(ko, "rss.txt"), "w").write("".join("%d 4242 %d\n" % (1795964000 + 10 * i, 9538 * 1024) for i in range(100)))
        r = score_any(ko); rows = {x["row"]: x for x in r["rows"]}
        check("soak: 16.5 min of samples -> G-STOP FAIL (under 30 min)", "under 30" in rows.get("soak G-STOP", {}).get("verdict", ""), str(rows.get("soak G-STOP")))
        # guard form: rs-ref and rs-after from the real c8 and c8-r2 legs (answers of c8 and c8-r2 are equal? read the records)
        go = os.path.join(tmp, "ink-s789-guard-16", "ink-s789-guard-16-x"); os.makedirs(os.path.join(go, "legs"))
        shutil.copytree(c8, os.path.join(go, "legs", "rs-ref")); shutil.copytree(c8, os.path.join(go, "legs", "rs-after"))
        shutil.copytree(c8, os.path.join(go, "legs", "smoke-screen"))
        json.dump({"mid_answer": True, "free_s": 2.1}, open(os.path.join(go, "k14-stop.json"), "w"))
        open(os.path.join(go, "smoke-memav.txt"), "w").write("\n".join(str(50 * 1048576) for _ in range(54)) + "\n")
        shutil.copy(os.path.join(b143, "fans.txt"), os.path.join(go, "fans.txt"))
        json.dump(dict(job="ink-s789-guard-16", mode="guard", run_tags="ot5", e2_tags="e2"), open(os.path.join(go, "mode.json"), "w"))
        r = score_any(go); rows = {x["row"]: x for x in r["rows"]}
        # the c8 leg has 5 measure requests, the K14 form asks 10: the restart row must say FAIL (a real-form check of the count rule)
        check("guard: K14 card free 2.1 s PASS; K13 smoke PASS; K14 restart FAIL on a 5-request leg (the rule asks 10 of 10)",
              rows["K14 card free"]["exit"] == 0 and rows["K13 smoke"]["exit"] == 0 and rows["K14 restart"]["exit"] == 1, str([(k, v["exit"]) for k, v in rows.items()]))
        RG = json.loads(json.dumps(RULES)); RG["s789"]["guard"]["requests"] = 5
        old = globals()["RULES"]; globals()["RULES"] = RG
        try:
            r = score_any(go); rows = {x["row"]: x for x in r["rows"]}
        finally:
            globals()["RULES"] = old
        check("guard: the count from the rule file (5): K14 restart PASS; job PASS (0)", rows["K14 restart"]["exit"] == 0 and r["exit"] == 0, rows["K14 restart"]["verdict"][:120])
        check("verdict lines: the last line is 'JOB VERDICT: <word> exit <n>'", re.match(r"^JOB VERDICT: \S.* exit \d$", verdict_lines(r)[-1]) is not None, verdict_lines(r)[-1])
    else:
        sk("real legs of ink-b143pfdet-2", "no result folder under %s" % data)
    if b138:
        e = e2_state(glob.glob(os.path.join(b138, "IQ3_S", "T1", "*.err")))
        check("E2 check on the real b138 GGUF T1 leg: NOT ACTIVE (standby)", not e["ok"], e["why"][:120])
        t = taint_read([os.path.join(b138, "taint.jsonl")], "ink-b138uqk-2")
        n_raw = sum(1 for l in open(os.path.join(b138, "taint.jsonl")) if l.strip())
        check("taint read on the real b138 taint.jsonl: %d rows read, by comm" % n_raw, t["rows"] >= 1 and t["rows"] <= n_raw and "(udev-worker)" in t["comms"], t["text"])
        check("taint read: the rows of another job are not counted", taint_read([os.path.join(b138, "taint.jsonl")], "ink-other-1")["rows"] == 0)
        lv = leg_vals(glob.glob(os.path.join(b138, "IQ3_S", "T1", "*.env.gpu")))
        try:
            cl = open(os.path.join(b138, "IQ3_S", "T1", "class.txt")).read().split()
        except OSError:
            cl = []
        check("leg class of the real b138 T1 leg equals the class.txt of the job (%s)" % " ".join(cl[:2]), bool(cl) and lv["cls"] == cl[0] and abs(lv["f"] - float(cl[1])) < 0.11, "%s %.1f" % (lv["cls"], lv["f"]))
        cd = can_decide(b138)
        check("can-decide on the real b138 folder: no class H leg, no lever legs file -> 0", cd[0] == 0, cd[1])
    else:
        sk("real legs of ink-b138uqk-2", "no result folder under %s" % data)
    # 5. crash rows, class B adapter, power numbers
    check("crash row: rc 0 -> none; -6 lever -> 1; -15 lever -> 5", crash_row(0, True) is None and crash_row(-6, True)[0] == 1 and crash_row(-15, True)[0] == 5)
    lp = os.path.join(tmp, "classb.log")
    for w_, x_ in (("PASS", 0), ("REVIEW", 0), ("FAIL", 1), ("INCOMPLETE", 5)):
        open(lp, "w").write("x\nCLASSB VERDICT v16: %s (rows)\n" % w_)
        check("class B adapter: %s -> %d" % (w_, x_), classb_rows([lp])[0]["exit"] == x_)
    open(lp, "w").write("no line\n"); check("class B adapter: no verdict line -> 5", classb_rows([lp])[0]["exit"] == 5)
    pt = power_table(runs=4000)
    pr = [r for r in pt["rows"] if r.get("noise_pct") == 1.62 and r["m"] == 1 and abs(r["bar"] - 2.2415) < 0.01]
    check("power table: bar 2.24 at the kit noise 1.62 %%, m 1: PASS near the Fable 78.4 %% (+-2.5)", bool(pr) and abs(pr[0]["pass_pct"] - 78.4) <= 2.5, str(pr[:1]))
    check("power table: every bar of the rule file has rows", all(any(r["family"] == f and r["part"] == p for r in pt["rows"]) for f, ps in RULES.get("bars", {}).items() for p in ps))
    shutil.rmtree(tmp, ignore_errors=True)
    print("SELFTEST2 %d PASS / %d FAIL / %d SKIP (of %d)" % (len(ok), len(bad), len(skip), len(ok) + len(bad) + len(skip)))
    return 0 if not bad else 1


# ---------------------------------------------------------------- self-test 3: the window-job adapters on real legs (plan A2)
def _selftest3():
    """Each window-job adapter on a result folder of its own label form made of REAL legs (ink-b143pfdet-2: the 8K ink_replay legs c8,
    p8, p8-r2, c8-r2, r8 and the N2 ink_ms legs c32n2, p32n2, lm-p32n2, lm-c32n2), because no earlier run of these families is on
    the desk (13:1x: rescore-a4/data holds b138, b143, b139oc2, b139oc3; EXIT\\w1-out does not exist yet). Each check: the adapter
    reads every leg, the blocks are valid class N, and the mean RAW of each row equals an independent recompute from the measure
    records. A label is a role only: the verdict word is not a lever result."""
    import shutil, tempfile
    ok, bad, skip = [], [], []

    def check(name, cond, info=""):
        (ok if cond else bad).append(name); print("%s %s %s" % ("PASS" if cond else "FAIL", name, info))
    data = os.environ.get("JL_DATA") or DATA_DEFAULT
    c = sorted(glob.glob(os.path.join(data, "ink-b143pfdet-2", "ink-b143pfdet-2-2*")))
    if not c:
        print("SKIP the window adapters (no ink-b143pfdet-2 under %s)" % data); print("SELFTEST3 0 PASS / 0 FAIL / 1 SKIP (of 1)"); return 0
    R = c[-1]; tmp = tempfile.mkdtemp(prefix="score-st3-")

    def meas(lab, k):
        return json.loads(open(os.path.join(R, lab, "ink-replay.jsonl")).readline())["measure"][k]

    def mstask(lab):
        return float(re.findall(r"task ([\d.]+) s", open(os.path.join(R, "ms", lab + ".log")).read())[-1]) * 1000.0

    def raw(Bv, Av):
        return 100.0 * (mean(Bv) / mean(Av) - 1.0)

    def mk(job, rpl, ms_sub=None, ms_root=None, fans=""):
        out = os.path.join(tmp, job, job + "-x"); os.makedirs(out)
        for dst, src in rpl.items():
            shutil.copytree(os.path.join(R, src), os.path.join(out, dst))
        for dst, src in (ms_sub or {}).items():
            os.makedirs(os.path.join(out, "ms"), exist_ok=True)
            for ext in (".log", ".env.gpu", ".requests.jsonl", ".err"):
                shutil.copy(os.path.join(R, "ms", src + ext), os.path.join(out, "ms", dst + ext))
        for dst, src in (ms_root or {}).items():
            for ext in (".log", ".env.gpu", ".requests.jsonl", ".err"):
                shutil.copy(os.path.join(R, "ms", src + ext), os.path.join(out, dst + ext))
        open(os.path.join(out, "fans.txt"), "w").write(fans + "\n")
        return out

    def rows_of(res):
        return {r["part"]: r for r in res["detail"]["rows"]} if "detail" in res else {}

    def run(name, out, fam, want_raw, logs=()):
        if not os.path.isfile(DESK_SCRIPTS.get(fam, "")):
            skip.append(name); print("SKIP %s (no job script %s for the constants)" % (name, DESK_SCRIPTS.get(fam))); return None
        res = score_any(out, fam, None, logs)
        P = rows_of(res)
        for part, wr in want_raw.items():
            r = P.get(part)
            ranb = [b for b in (r or {}).get("blocks", []) if b.get("classes")]     # a block whose legs did not run (b137 64K2) is not counted
            okr = bool(r) and r.get("mean_raw") is not None and abs(r["mean_raw"] - wr) < 0.005 and bool(ranb) and all(b["valid"] and b["cls"] == "N" for b in ranb)
            check("%s %s: valid class N blocks, mean RAW %+.3f %% = the recompute %+.3f %%; %s exit %s" % (name, part, (r or {}).get("mean_raw") or 0, wr, (r or {}).get("verdict", "-")[:28], (r or {}).get("exit")), okr)
        return res
    MT = lambda labs: [meas(x, "ms_per_token") for x in labs]
    TK = lambda labs: [meas(x, "task_ms") for x in labs]
    N2B, N2A = [mstask("p32n2"), mstask("lm-p32n2")], [mstask("c32n2"), mstask("lm-c32n2")]
    # b130 lkpf (ink-b130lkpf-1, ended about 13:00): 8K lkp, 8K lkpf, N2 lkpf
    o = mk("ink-b130lkpf-1", {"a1-off": "c8", "a1-lkp": "p8", "a2-lkp": "p8-r2", "a1-lkpf": "p8", "a2-lkpf": "p8-r2", "a2-off": "c8-r2"},
           ms_sub={"n2-off1": "c32n2", "n2-lkpf1": "p32n2", "n2-lkpf2": "lm-p32n2", "n2-off2": "lm-c32n2"}, fans="cooler_boost: on")
    r = run("b130", o, "b130", {"8K lkp": raw(MT(["p8", "p8-r2"]), MT(["c8", "c8-r2"])), "8K lkpf": raw(MT(["p8", "p8-r2"]), MT(["c8", "c8-r2"])), "N2 lkpf": raw(N2B, N2A)})
    if r:
        open(os.path.join(o, "fans.txt"), "w").write("cooler_boost: off\n")
        check("b130: fans not at max -> every row NO DATA (4)", all(x["exit"] == 4 for x in score_any(o, "b130")["rows"]))
    # b137 skva (ink-b137skva-1, running since 13:03:25): W8, W64, T64, R64 (64K1 block), N2T
    o = mk("ink-b137skva-1", {"a1-off": "c8", "a1-skva": "p8", "a2-skva": "p8-r2", "a2-off": "c8-r2", "c64-off1": "c8", "c64-skva1": "p8", "c64-skva2": "p8-r2", "c64-off2": "c8-r2"},
           ms_sub={"n2-off1": "c32n2", "n2-skva1": "p32n2", "n2-skva2": "lm-p32n2", "n2-off2": "lm-c32n2"}, fans="cooler_boost at start: on (/sys/devices/platform/msi-ec/cooler_boost)")
    RD = lambda labs: [meas(x, "read_ms") for x in labs]
    run("b137", o, "b137", {"W8": raw(MT(["p8", "p8-r2"]), MT(["c8", "c8-r2"])), "W64": raw(MT(["p8", "p8-r2"]), MT(["c8", "c8-r2"])), "T64": raw(TK(["p8", "p8-r2"]), TK(["c8", "c8-r2"])),
                            "R64": raw(RD(["p8", "p8-r2"]), RD(["c8", "c8-r2"])), "N2T": raw(N2B, N2A)})
    # b144 macro (ink-b144macro-2): noloss8 (write mean, write pair, task mean), gain64 (task, read, write)
    o = mk("ink-b144macro-2", {"c8": "c8", "t8": "p8", "t8-r2": "p8-r2", "c8-r2": "c8-r2", "c64": "c8", "t64": "p8", "t64-r2": "p8-r2", "c64-r2": "c8-r2"},
           fans="cooler_boost: on (/sys/devices/platform/msi-ec/cooler_boost, 13:00:00)")
    run("b144", o, "b144", {"noloss8 write_mean": raw(MT(["p8", "p8-r2"]), MT(["c8", "c8-r2"])), "noloss8 task_mean": raw(TK(["p8", "p8-r2"]), TK(["c8", "c8-r2"])),
                            "gain64 task": raw(TK(["p8", "p8-r2"]), TK(["c8", "c8-r2"])), "gain64 read_ms": raw(RD(["p8", "p8-r2"]), RD(["c8", "c8-r2"]))})
    # b145 kvoc2 r2 (ink-b145kvoc2-2): noloss8k, cost64k, nolossn2 (ms legs at OUT/<lab>.*)
    o = mk("ink-b145kvoc2-2", {"a1-8k-off": "c8", "b1-8k-on": "p8", "b2-8k-on": "p8-r2", "a2-8k-off": "c8-r2", "c64-a1": "c8", "c64-b1": "p8", "c64-b2": "p8-r2", "c64-a2": "c8-r2"},
           ms_root={"n2-a1": "c32n2", "n2-b1": "p32n2", "n2-b2": "lm-p32n2", "n2-a2": "lm-c32n2"}, fans="fans: cooler_boost=on (/sys/devices/platform/msi-ec/cooler_boost)")
    r = run("b145", o, "b145", {"noloss8k": raw(MT(["p8", "p8-r2"]), MT(["c8", "c8-r2"])), "cost64k": raw(TK(["p8", "p8-r2"]), TK(["c8", "c8-r2"])), "nolossn2": raw(N2B, N2A)})
    if r:
        check("b145: each bar comes from the rule file", all(x.get("bar_src", "").startswith("rule file") for x in r["detail"]["rows"]), str([x.get("bar_src") for x in r["detail"]["rows"]]))
    # b133 e2arena2 r3 (ink-b133e2arena2-3): noloss64, task64 over 2 blocks; the shortage line of the job log -> noloss64 NO DATA
    o = mk("ink-b133e2arena2-3", {"c64-a1": "c8", "t64-b1": "p8", "t64-b2": "p8-r2", "c64-a2": "c8-r2", "c64-a3": "r8", "t64-b3": "p8", "t64-b4": "p8-r2", "c64-a4": "c8"},
           fans="fans: cooler_boost=on (/sys/devices/platform/msi-ec/cooler_boost)")
    mt = MT(["c8", "c8-r2"]); mt2 = MT(["r8", "c8"]); bt = MT(["p8", "p8-r2"])
    r1 = (raw(bt, mt) + raw(bt, mt2)) / 2.0
    tk1, tk2, tb = TK(["c8", "c8-r2"]), TK(["r8", "c8"]), TK(["p8", "p8-r2"])
    r = run("b133", o, "b133", {"noloss64": r1, "task64": (raw(tb, tk1) + raw(tb, tk2)) / 2.0})
    if r:
        check("b133: 2 valid blocks (m 2)", rows_of(r)["noloss64"]["m"] == 2, str(rows_of(r)["noloss64"]["m"]))
        lp = os.path.join(tmp, "b133.log"); open(lp, "w").write("NO DATA noloss64: a control leg shows a real 2 MB shortage (the speed row has no parent layout to compare)\n")
        P = rows_of(score_any(o, "b133", None, [lp]))
        check("b133: the shortage line of the job log -> noloss64 NO DATA (4), task64 decides", P["noloss64"]["exit"] == 4 and "shortage" in P["noloss64"]["verdict"] and P["task64"]["exit"] != 4, P["noloss64"]["verdict"][:80])
    # the confirm job (ink-confirm-set16-2): tokstep8k decides (class N), the axes are REPORT, the job verdict of its log is carried
    out = os.path.join(tmp, "ink-confirm-set16-2", "ink-confirm-set16-2-x"); os.makedirs(os.path.join(out, "rp")); os.makedirs(os.path.join(out, "ms"))
    for dst, src in {"8k-r1": "c8", "8k-r2": "r8", "8k-r3": "c8-r2", "cap-r1": "p8", "cap-r2": "p8-r2", "32k-r1": "c8", "32k-r2": "c8-r2", "32k-l2-r1": "c8", "32k-l2-r2": "c8-r2",
                     "32k-l1-r1": "c8", "32k-l1-r2": "c8-r2", "64k-r1": "c8", "64k-r2": "c8-r2"}.items():
        shutil.copytree(os.path.join(R, src), os.path.join(out, "rp", dst))
    for dst, src in {"ms-n1-r1": "c32n2", "ms-n1-r2": "lm-c32n2", "ms-n2-r1": "p32n2", "ms-n2-r2": "lm-p32n2", "ms-n4-r1": "c32n2", "ms-n4-r2": "lm-c32n2"}.items():
        for ext in (".log", ".env.gpu"):
            shutil.copy(os.path.join(R, "ms", src + ext), os.path.join(out, "ms", dst + ext))
    open(os.path.join(out, "fans.txt"), "w").write("13:00:00 ink-confirm-set16-2-x: cooler_boost: on (/sys/devices/platform/msi-ec/cooler_boost)\n")
    lp = os.path.join(tmp, "confirm.log"); open(lp, "w").write("GATE VERDICT: PASS\nJOB VERDICT: PASS exit 0\n")
    res = score_any(out, "confirm16", None, [lp]); P = {x["row"]: x for x in res["rows"]}
    tps = [meas(x, "tokens_per_step") for x in ("c8", "r8", "c8-r2")]
    check("confirm16: tokstep8k_v16 on real class N legs %s -> PASS (mean >= 0.98 x 5.450)" % tps, P["tokstep8k_v16"]["exit"] == 0 and (sum(tps) / 3 >= 0.98 * 5.45), P["tokstep8k_v16"]["verdict"][:120])
    rep = P["REPORT 8K L3"]["verdict"]; m8 = mean(MT(["c8", "r8", "c8-r2"]))
    check("confirm16: REPORT 8K L3 mean ms a token %.3f = the recompute; class N; exit 0 (REPORT never decides)" % m8, ("mean %.3f" % m8) in rep and "class N" in rep and P["REPORT 8K L3"]["exit"] == 0, rep[:120])
    mn = mean([mstask("c32n2"), mstask("lm-c32n2")])
    check("confirm16: REPORT MS N1 task %.1f ms from the real ink_ms logs" % mn, ("mean %.3f" % mn) in P["REPORT MS N1"]["verdict"], P["REPORT MS N1"]["verdict"][:100])
    check("confirm16: the JOB VERDICT of the log is carried as the job rows; job exit 0", res["exit"] == 0 and P["job rows (trace, coverage, repeat, tokstep8k; the job of record)"]["exit"] == 0, str(res["exit"]))
    RG = json.loads(json.dumps(RULES)); RG["bars"]["confirm16"]["tokstep8k"]["base"] = 5.80
    old = globals()["RULES"]; globals()["RULES"] = RG
    try:
        P2 = {x["row"]: x for x in score_any(out, "confirm16", None, [lp])["rows"]}
    finally:
        globals()["RULES"] = old
    check("confirm16: the base 5.450 -> 5.80 in the rule file: tokstep8k FAIL (1)", P2["tokstep8k_v16"]["exit"] == 1, P2["tokstep8k_v16"]["verdict"][:90])
    tz = os.environ.get("JL_THERMAL") or os.path.join(HERE, "..", "..", "thermal0641", "gpu-rows-0641.tgz")   # real class T rows of 29 Nov (the ruling data)
    if os.path.isfile(tz):
        import tarfile
        mem = "ink-b124adl-1/ink-b124adl-1-20261129-054846/8k-a1/ink-b124adl-1-8k-a1-r1-measure-greedy.env.gpu"
        with tarfile.open(tz) as t_:
            raw_t = t_.extractfile(mem).read()
        tf = os.path.join(tmp, "classT.env.gpu"); open(tf, "wb").write(raw_t)
        lvT = leg_vals([tf])
        for f_ in glob.glob(os.path.join(out, "rp", "8k-r3", "*.env.gpu")):
            open(f_, "wb").write(raw_t)
        P3 = {x["row"]: x for x in score_any(out, "confirm16", None, [lp])["rows"]}
        check("confirm16: 8k-r3 with the REAL hot rows (not class N) of ink-b124adl-1 8k-a1 (%s at %.0f MHz) -> tokstep8k NO DATA (4), the job rule :60-61" % (lvT["cls"], lvT["f"]),
              lvT["cls"] != "N" and P3["tokstep8k_v16"]["exit"] == 4 and ("class N N %s" % lvT["cls"]) in P3["tokstep8k_v16"]["verdict"], P3["tokstep8k_v16"]["verdict"][:110])
    else:
        skip.append("confirm16 class T"); print("SKIP confirm16 class T (no %s)" % tz)
    shutil.rmtree(tmp, ignore_errors=True)
    print("SELFTEST3 %d PASS / %d FAIL / %d SKIP (of %d)" % (len(ok), len(bad), len(skip), len(ok) + len(bad) + len(skip)))
    return 0 if not bad else 1


def _crash_hook(t, v, tb):   # a scorer crash is a fault: NO VERDICT exit 5, never FAIL (rule 18; the form of ink_b144_macro.sh:133-140)
    import traceback
    traceback.print_exception(t, v, tb)
    print("JOB VERDICT: NO VERDICT (fault: scorer crash %s; not a lever result, rule 18) exit 5" % t.__name__)
    sys.stdout.flush()
    os._exit(5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result_dir", nargs="?")
    ap.add_argument("--job-script")
    ap.add_argument("--family", choices=sorted(list(ADAPTERS) + ["b139oc2", "b139oc3", "classbq", "confirm16", "p1probe", "one-ink", "one-ds", "one-ds-spill", "one-lane", "one-swap", "calib"] + list(S789_FAMS)))
    ap.add_argument("--log", action="append", default=[], help="the batch log of the job (addendum 3 verdict lines); more than one is allowed")
    ap.add_argument("--json", help="write the JSON output to this path")
    ap.add_argument("--summary", metavar="OUT_DIR", help="write OUT_DIR/SUMMARY.md from OUT_DIR/*.a4.json")
    ap.add_argument("--verdict", action="store_true", help="the job-end form: rows, then one 'JOB VERDICT: <word> exit <n>' line; exit = n")
    ap.add_argument("--can-decide", action="store_true", help="SR 19: exit 4 when the job can no longer decide, else 0")
    ap.add_argument("--power-table", action="store_true", help="write score.power.json and score.power.md for the rule file in force")
    ap.add_argument("--dump-bars", action="store_true", help="print the bars of the desk job scripts as rule file entries")
    ap.add_argument("--selftest", action="store_true", help="the rule and adapter checks (rescore_a4 v2, 74) and the checks on real records")
    a = ap.parse_args()
    if a.selftest:
        r1 = _selftest()
        r2 = _selftest2()
        r3 = _selftest3()
        r4 = p1_selftest()
        r5 = one_selftest()
        return 0 if (r1 == 0 and r2 == 0 and r3 == 0 and r4 == 0 and r5 == 0) else 1
    if a.summary:
        n, ch = write_summary(a.summary); print("SUMMARY.md: %d rows, %d changed decisions" % (n, ch)); return 0
    if a.dump_bars:
        print(json.dumps(dump_bars(), indent=1, sort_keys=True)); return 0
    if a.power_table:
        pt = power_table(); write_power(pt, POWER_PATH, os.path.splitext(POWER_PATH)[0] + ".md")
        print("power table: %d rows for the rule file sha16 %s -> %s" % (len(pt["rows"]), pt["rules_sha16"], POWER_PATH)); return 0
    if not a.result_dir:
        ap.print_usage(); return 2
    if a.can_decide:
        x, why = can_decide(a.result_dir, a.family); print("CAN DECIDE: %s (exit %d)" % (why, x)); return x
    if a.verdict:
        sys.excepthook = _crash_hook
        try:
            res = score_any(a.result_dir, a.family, a.job_script, a.log)
        except ToolFault as ex:
            print("JOB VERDICT: NO VERDICT (fault: %s; not a lever result, rule 18) exit 5" % ex); return 5
        L = verdict_lines(res)
        if os.path.isdir(a.result_dir):
            json.dump(res, open(os.path.join(a.result_dir, "score.json"), "w"), indent=1, sort_keys=True, default=str)
            open(os.path.join(a.result_dir, "score.txt"), "w").write("\n".join(L) + "\n")
        for l in L:
            print(l)
        return res["exit"]
    try:
        res, lines = rescore(a.result_dir, a.family, a.job_script, a.log)
    except ToolFault as ex:
        print("TOOL FAULT: %s (exit 5; no verdict)" % ex); return 5
    for l in lines:
        print(l)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1, sort_keys=True, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
