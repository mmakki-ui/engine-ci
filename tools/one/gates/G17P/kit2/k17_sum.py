#!/usr/bin/env python3
"""k17_sum.py DIR LEGS TGATE NOISE_PCT - the SUMMARY rows of the K17 gate job (FABLE-PLAN-2040.md 19.3 row 17). ASD-STE100.
DIR = the job folder. LEGS = the comma list TAG:KIND. A row compares a candidate leg with its reference leg of the SAME job:
  B against A (old lanev50, set v9); X1..X3 against B (a lever or the generated build against the hand build) when B has the kind, else against A.
A row has a verdict only when (1) both loads started at or under the gate temperature, (2) the mean SM clocks of the two windows agree inside 2 %,
(3) for the 2-session row both loads wrote the fixed token count, (4) for the 111K row the read had 111534 tokens. Else: NO VERDICT and the reason.
Verdict words: EXCEED (better than the old by more than the noise unit), EQUAL (inside the noise unit), LOSS (worse by more than the noise unit).
PASS of a row = EXCEED or EQUAL (the gate says "at least equal"; D2 of 19.5: EXCEED only outside the noise unit).
The pilot bars (PILOT-REPORT.md:13-21 as quoted in ds_final_dim2e.sh) are report rows with no verdict (D2).
Last line: K17 GATE: PASS | FAIL | NO VERDICT. It is not the library scorer line (score.py): wiring the scorer family is a CO item (REPORT open point 5)."""
import json, os, sys, time

D, LEGS, TGATE, NOISE = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
JOBRC = int(sys.argv[5]) if len(sys.argv) > 5 else 0
BARS = {"plain_step": (39.4, "ms", "PILOT-REPORT.md:13"), "sealed": (27.8, "tok/s a session", "PILOT-REPORT.md:14"),
        "read111": (939, "tok/s", "PILOT-REPORT.md:21"), "answer111": (18.1, "tok/s", "PILOT-REPORT.md:21")}


def J(n):
    try:
        return json.load(open(os.path.join(D, n)))
    except Exception:
        return None


def T(n):
    try:
        return open(os.path.join(D, n)).read().strip()
    except Exception:
        return ""


def epoch(ts):
    return time.mktime(time.strptime(ts[:19], "%Y/%m/%d %H:%M:%S")) + float("0" + ts[19:23] if len(ts) > 19 and ts[19] == "." else 0.0)


def sm_mean(label, t0, t1):
    """mean SM clock of the samples with the card busy (util >= 30 %) inside [t0, t1] (the form of sess_form_sum1.py gpu_window)"""
    sm = []
    try:
        for ln in open(os.path.join(D, label + ".env.gpu"), errors="replace"):
            p = [x.strip() for x in ln.split(",")]
            if len(p) < 8:
                continue
            try:
                e = epoch(p[0]); s = int(p[3].split()[0]); u = int(p[6].split()[0])
            except Exception:
                continue
            if t0 <= e <= t1 and u >= 30:
                sm.append(s)
    except OSError:
        return None
    return round(sum(sm) / len(sm), 1) if sm else None


def start_of(label):
    out = {}
    for tok in T(label + ".start").split():
        k, _, v = tok.partition("=")
        out[k] = v
    return out


def W(r, n):
    return next((w for w in (r or {}).get("windows", []) if w["name"] == n), None)


def span(r, names):
    ws = [W(r, n) for n in names]
    ws = [w for w in ws if w and w.get("t0_epoch") and w.get("t1_epoch")]
    return (min(w["t0_epoch"] for w in ws), max(w["t1_epoch"] for w in ws)) if ws else None


def vals(r, kind):
    """row key -> (value, higher_is_better, window names, extra condition text or None)"""
    out = {}
    if kind in ("main", "ctx"):
        cw = [W(r, "coder-%d" % k) for k in (1, 2)]
        if kind == "main" and all(cw):
            ps = [w["summary"].get("plain_step_ms") for w in cw]; n = [w["summary"].get("plain_steps") or 0 for w in cw]
            pw = round(sum(p * c for p, c in zip(ps, n)) / sum(n), 2) if None not in ps and sum(n) else None
            out["plain_step"] = (pw, False, ["coder-1", "coder-2"], None)
            t = [(w.get("totals1") or {}).get("per_session_tps") for w in cw]
            out["sealed"] = (round(sum(t) / len(t), 2) if None not in t else None, True, ["coder-1", "coder-2"], None)
        cx = W(r, "ctx111k")
        if cx:
            bad = None if cx.get("read_tokens") == 111534 else "read tokens %s, not 111534" % cx.get("read_tokens")
            out["read111"] = (cx.get("read_tps"), True, ["ctx111k"], bad)
            out["answer111"] = (cx.get("answer_tps"), True, ["ctx111k"], bad)
    elif kind == "two":
        w = W(r, "sess2")
        if w:
            fx = w.get("fixed") or {}
            out["sess2_total"] = ((w.get("sessions_info") or {}).get("total_tps"), True, ["sess2"], None if fx.get("fixed_ok") else "fixed token count not written (%s of %s)" % (fx.get("got_tokens"), fx.get("expected_tokens")))
    return out


rows, line_no = [], 0
res = {}
for leg in LEGS.split(","):
    tag, _, kind = leg.partition(":")
    res[(tag, kind)] = J("%s-%s.json" % (tag, kind))
print("SUMMARY K17 gate: candidate against the reference of the SAME job; noise unit %.2f %% (plan 16.23 / 19.5 D3); clock band 2 %%; thermal gate %.0f C; pilot bars = report rows" % (NOISE, TGATE))
for leg in LEGS.split(","):
    tag, _, kind = leg.partition(":")
    label = "%s-%s" % (tag, kind)
    if kind == "calib":
        # SWK: the DeepSeek pair-rate calibration leg (FABLE-EXEC-5DEC.md:28). A REPORT row with no gate verdict: the gate legs do not use the pair file.
        rc = T(label + ".rc")
        pf = [f for f in sorted(os.listdir(D)) if f.startswith("pair-") and f.endswith("-ds.txt")]
        n = 0
        try:
            n = sum(1 for ln in open(os.path.join(D, pf[-1]), errors="replace") if ln.strip() and not ln.startswith("#") and "NOVERDICT" not in ln) if pf else 0
        except OSError:
            n = 0
        lane_ok = os.path.exists(os.path.join(D, "pair-lane.facts")) and "pair.lane.row" in T("pair-lane.facts")
        lane_txt = "yes"
        if not lane_ok:
            nv = [ln.strip() for ln in T("pair-lane.out").splitlines() if "NO VERDICT" in ln]
            lane_txt = "no (lane_map.py rc %s%s)" % (T("pair-lane.rc") or "none", ": " + nv[0] if nv else "")
        if rc == "0" and pf:
            print("CALIB %-26s REPORT | pair file %s written (%d value lines; not installed); lane row: %s" % (label, pf[-1], n, lane_txt))
        else:
            print("CALIB %-26s NO VERDICT | no pair file (leg rc %s; see %s.log, %s.writer.log): DeepSeek pair rates have no record" % (label, rc or "none", label, label))
        continue
    if kind == "key":
        k = T(label + ".key")
        ok = "verdict=SAME" in k
        print("ROW %-26s %s | %s" % (label + " identity key", "PASS" if ok else "FAIL", k or "NO KEY LINE"))
        rows.append("PASS" if ok else "LOSS")
        continue
    if kind == "e12":
        et = T(label + ".e12.txt")
        if et.startswith("E12 repeat PASS"):
            st = "PASS"
        elif et.startswith("E12 FIRST DIFF"):
            st = "LOSS"        # E12 names the first token that differs: the row is a FAIL of the gate (the job exit code is 8)
        else:
            st = "NV"
        print("ROW %-26s %s | %s" % (label + " E12", {"PASS": "PASS", "LOSS": "FAIL", "NV": "NO VERDICT"}[st], et or "E12 NO DATA: no e12 text (the leg did not finish)"))
        rows.append(st)
        continue
    if tag == "A" or kind not in ("main", "ctx", "two"):
        continue
    # reference: tag B -> the A load; a candidate X -> the B load, else the A load.
    # A ctx row may take the ctx window of a main load (the main load holds that window).
    ref = None
    for rt in (["A"] if tag == "B" else ["B", "A"]):
        for rk in ([kind, "main"] if kind == "ctx" else [kind]):
            if ref is None and res.get((rt, rk)):
                ref = (rt, rk)
    if ref is None:
        ref = ("A", kind)
    rl = "%s-%s" % ref
    x, y = res.get((tag, kind)), res.get(ref)
    if not x or not y:
        print("ROW %-26s NO VERDICT: a load has no result file (%s %s, %s %s)" % (label, label, bool(x), rl, bool(y))); rows.append("NV"); continue
    vx, vy = vals(x, kind), vals(y, kind)
    sx, sy = start_of(label), start_of(rl)
    for key, (a, hi, wn, bad) in vx.items():
        b, _, wn2, bad2 = vy.get(key, (None, hi, wn, "no value in the reference"))
        why = []
        if a is None or b is None: why.append("a value is missing (%s against %s)" % (a, b))
        elif b == 0: why.append("the reference value is 0 (no percent)")
        if bad: why.append("%s: %s" % (label, bad))
        if bad2: why.append("%s: %s" % (rl, bad2))
        if not (sx.get("gate_ok") == "1" and sy.get("gate_ok") == "1"): why.append("gate: a load started above %.0f C" % TGATE)
        s1, s2 = span(x, wn), span(y, wn2)
        c1 = sm_mean(label, *s1) if s1 else None; c2 = sm_mean(rl, *s2) if s2 else None
        if not c1 or not c2: why.append("clock: no env.gpu data")
        elif abs(c1 - c2) / c2 * 100 > 2.0: why.append("clock: %.1f %% apart (%s against %s MHz)" % ((c1 - c2) / c2 * 100, c1, c2))
        bar = BARS.get(key)
        bt = " | pilot bar %s %s (%s): report row, no verdict" % (bar[0], bar[2], bar[1]) if bar else ""
        if why:
            print("ROW %-26s %-12s NO VERDICT (%s); raw %s against %s%s" % (label, key, "; ".join(why), a, b, bt)); rows.append("NV"); continue
        pct = ((a - b) / b if hi else (b - a) / b) * 100
        word = "EXCEED" if pct > NOISE else ("EQUAL (inside the noise unit)" if pct >= -NOISE else "LOSS")
        print("ROW %-26s %-12s %s | %s %s against %s %s (%+.2f %% better; clock %s / %s MHz)%s" % (label, key, word, label, a, rl, b, pct, c1, c2, bt))
        rows.append("LOSS" if word == "LOSS" else "PASS")
def memline(label):
    """UB-T5 (19.12.5): the memory line of a load that runs anyway = the lowest MemAvailable in LABEL.env (envlog.sh field memavail_kb). A report row, no verdict.
    It is host memory, not the RSS of one process: the leg logs no per-process RSS (unverified that the two agree)."""
    lo = None
    try:
        for ln in open(os.path.join(D, label + ".env"), errors="replace"):
            p = ln.split()
            if "memavail_kb" in p:
                try:
                    v = int(p[p.index("memavail_kb") + 1])
                except (ValueError, IndexError):
                    continue
                lo = v if lo is None else min(lo, v)
    except OSError:
        return None
    return lo


for leg in LEGS.split(","):
    label = leg.replace(":", "-")
    if leg.partition(":")[2] in ("key", "e12", "calib"):
        continue
    m = memline(label)
    print("MEMORY %-26s %s (UB-T5 report row, no verdict)" % (label, "lowest MemAvailable %.1f GiB" % (m / 1048576.0) if m is not None else "no env file or no memavail_kb field"))
if not rows:
    print("K17 GATE: NO VERDICT (no row)")
elif "LOSS" in rows:
    print("K17 GATE: FAIL (%d rows: %d PASS, %d LOSS, %d NO VERDICT)" % (len(rows), rows.count("PASS"), rows.count("LOSS"), rows.count("NV")))
elif "NV" in rows:
    print("K17 GATE: NO VERDICT (%d rows: %d PASS, %d NO VERDICT)" % (len(rows), rows.count("PASS"), rows.count("NV")))
elif JOBRC != 0:
    print("K17 GATE: NO VERDICT (the job exit code is %d: a load or a check stopped the job; %d rows PASS)" % (JOBRC, len(rows)))
else:
    print("K17 GATE: PASS (%d rows, each at least equal to the old leg of the job)" % len(rows))
