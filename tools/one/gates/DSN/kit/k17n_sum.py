#!/usr/bin/env python3
"""k17n_sum.py DIR LEGS TGATE NOISE_PCT [JOBRC] - the SUMMARY rows of the DSN narrow job and of the gate job form (5 Dec 2026). ASD-STE100.
NEW NAME: a copy of x5/G17P/kit2/k17_sum.py with the fixes of FABLE-RULING-REGR-5DEC.md section 29 item 3 (lines 573-637) and section 31 item 1 (lines 695-758). k17_sum.py is not changed.
DIR = the job folder. LEGS = the comma list TAG:KIND. KIND coder and KIND main both hold the windows coder-1, coder-2, ... (kind main also holds ctx111k). Kind two holds sess2.
A row compares a candidate load with a reference load of the SAME job: B and X1..X3 against A; X1..X3 also against B.
FIXES against k17_sum.py:
 1. CLOCK RULE (section 29 item 3). The clock of a window is the mean SM clock of the busy samples of the window (as before). Inside the band of 2 %: the verdict is on the raw value.
    Outside the band, the clock helps the side that has the higher clock (a rate follows the clock: the value of a side at the clock of the other side is value x clock ratio; this is the form of the desk arithmetic of section 29 fact k).
    - The clock is in favour of the LOSING side: the raw value has a verdict (the losing side lost with the help of the clock), the value at an equal clock stands beside it.
    - The clock is in favour of the WINNING side: no verdict on the raw value alone. The row prints the raw value and the value at an equal clock, and the word of the LOWER END (the end of the two that is nearer to zero).
 2. The row of a window: plain_step, sealed and ms_token are rows BY WINDOW (coder-1, coder-2, ...). The weighted row over all Coder windows is an info row (a mix share hides a window, section 31 fact b).
 3. answer111 = the WHOLE answer: tokens and decode ms of the one 111K request (rows[0].answer_tokens, rows[0].decode_ms). The first engine line (the first segment, the old answer111 value) is the info row answer111_seg1.
    The row needs equal tokens and equal finish word in the two loads. The clock is the mean SM clock in [t1 - decode ms, t1] of the window (when it has no busy sample: the whole window, said in the row).
 4. sess2_total in the 16.23 form (FABLE-PLAN-2040.md:930-938): the row is valid when the same requests stop at the same place (the same deviation files, the same finish words for each request file) and the tokens are inside 2 %. The old rule (fixed_ok only) stays as a second valid form.
    Word for a value inside the noise unit: NOT LOWER.
NEW rows for the narrow job: KEYCLASS (the answers of each load against the reference by request: tokens and finish word; the Coder form has no token ids because DS4_TRACE_T is unset), STATE (the [one-lane] STATE lines of <label>.engine.log:
 PRODUCT STATE = lane ON with jobs above 0 at the end line, or OFF with a price ("auto: link or stage is cheaper"); a "no verdict" line is NOT the product state), DSN DECISION (section 31 item 1, see decide()).
Verdict words: EXCEED (better than the reference by more than the noise unit), EQUAL (inside the noise unit), LOSS (worse by more than the noise unit). PASS of a row = EXCEED or EQUAL.
DECISION WORDS (section 31 item 1): the plain step of the candidate against A, mean of the window values (each by the clock rule; the lower end where the rule says so):
 loss <= noise unit: PASS.  loss <= 3 % and ms a token and sealed both not lower (inside the noise unit): TO THE ARCHITECT.  else: BISECT, CODER FORM.
The pilot bars are report rows with no verdict. Last lines: DSN PRODUCT STATE, DSN VERDICT, K17 GATE (the gate line of k17_sum.py; it counts the rows with a verdict)."""
import json, os, re, sys, time

D, LEGS, TGATE, NOISE = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
JOBRC = int(sys.argv[5]) if len(sys.argv) > 5 else 0
BAND = 2.0
BARS = {"plain_step": (39.4, "ms", "PILOT-REPORT.md:13"), "sealed": (27.8, "tok/s a session", "PILOT-REPORT.md:14"),
        "read111": (939, "tok/s", "PILOT-REPORT.md:21"), "answer111": (18.1, "tok/s", "PILOT-REPORT.md:21")}
CODER_KINDS = ("main", "coder")


def J(n):
    try:
        return json.load(open(os.path.join(D, n)))
    except Exception:
        return None


def T(n):
    try:
        return open(os.path.join(D, n), errors="replace").read().strip()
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


def coder_names(r):
    names = [w["name"] for w in (r or {}).get("windows", []) if re.fullmatch(r"coder-\d+", w["name"])]
    return sorted(names, key=lambda s: int(s.split("-")[1]))


def sig(w):
    """the answers of a Coder window: (request file, answer tokens, finish word) in the order of the window"""
    return [(q.get("file"), q.get("answer_tokens"), q.get("finish")) for q in (w or {}).get("rows", [])]


def word_of(pct):
    return "EXCEED" if pct > NOISE else ("EQUAL" if pct >= -NOISE else "LOSS")


def judge(a, b, hi, c1, c2):
    """the clock rule. a = candidate value, b = reference value, c1 / c2 = their clocks. Returns a dict: raw, eq, dec (the value the word is taken from), mode, cl (clock difference in percent)."""
    raw = ((a - b) / b if hi else (b - a) / b) * 100
    cl = (c1 - c2) / c2 * 100
    a_eq = a * c2 / c1 if hi else a * c1 / c2          # the value of the candidate at the clock of the reference
    eq = ((a_eq - b) / b if hi else (b - a_eq) / b) * 100
    if abs(cl) <= BAND or raw == 0:
        return {"raw": raw, "eq": eq, "dec": raw, "mode": "band", "cl": cl}
    cand_loses = raw < 0
    clock_cand = cl > 0                                 # the clock is in favour of the candidate
    if clock_cand == cand_loses:                        # the clock is in favour of the losing side: the raw value stands
        return {"raw": raw, "eq": eq, "dec": raw, "mode": "stands", "cl": cl}
    # the clock is in favour of the winning side: the lower end = the end nearer to zero; a range that holds 0 (the two ends have other signs) gives 0 = EQUAL (fix try 1, finding 1)
    dec = 0.0 if raw * eq < 0 else (min(raw, eq) if raw > 0 else max(raw, eq))
    return {"raw": raw, "eq": eq, "dec": dec, "mode": "lower", "cl": cl}


def vals(r, kind):
    """row key -> dict(v, hi, wn (window names for the clock), bad, info (True = no verdict count), tok, fin, win)"""
    out = {}
    if kind in CODER_KINDS and r:
        cn = coder_names(r)
        for n in cn:
            w = W(r, n); s = w.get("summary") or {}
            out["plain_step@%s" % n] = {"v": s.get("plain_step_ms"), "hi": False, "wn": [n], "bad": None, "win": n}
            out["sealed@%s" % n] = {"v": (w.get("totals1") or {}).get("per_session_tps"), "hi": True, "wn": [n], "bad": None, "win": n}
            out["ms_token@%s" % n] = {"v": s.get("ms_per_token"), "hi": False, "wn": [n], "bad": None, "win": n, "info": True}
        if cn:
            ws = [W(r, n) for n in cn]
            ps = [w["summary"].get("plain_step_ms") for w in ws]; c = [w["summary"].get("plain_steps") or 0 for w in ws]
            pw = round(sum(p * k for p, k in zip(ps, c)) / sum(c), 2) if None not in ps and sum(c) else None
            out["plain_step_all"] = {"v": pw, "hi": False, "wn": cn, "bad": None, "info": True}
            t = [(w.get("totals1") or {}).get("per_session_tps") for w in ws]
            out["sealed_all"] = {"v": round(sum(t) / len(t), 2) if None not in t else None, "hi": True, "wn": cn, "bad": None, "info": True}
    if kind in CODER_KINDS + ("ctx",) and r:
        cx = W(r, "ctx111k")
        if cx:
            bad = None if cx.get("read_tokens") == 111534 else "read tokens %s, not 111534" % cx.get("read_tokens")
            out["read111"] = {"v": cx.get("read_tps"), "hi": True, "wn": ["ctx111k"], "bad": bad}
            q = (cx.get("rows") or [{}])[0]
            tok, ms = q.get("answer_tokens"), q.get("decode_ms")
            out["answer111"] = {"v": ms, "hi": False, "wn": ["ctx111k"], "bad": bad, "tok": tok, "fin": q.get("finish"), "answer_span": ms, "unit": "ms"}
            out["answer111_seg1"] = {"v": cx.get("answer_tps"), "hi": True, "wn": ["ctx111k"], "bad": bad, "info": True}
    if kind == "two" and r:
        w = W(r, "sess2")
        if w:
            out["sess2_total"] = {"v": (w.get("sessions_info") or {}).get("total_tps"), "hi": True, "wn": ["sess2"], "bad": None, "sess2": w}
    return out


def sess2_valid(wx, wy):
    """the 16.23 form: same requests stop at the same place (deviation files, finish words by request file), tokens inside 2 %; or the old fixed_ok form"""
    fx, fy = (wx.get("fixed") or {}), (wy.get("fixed") or {})
    if fx.get("fixed_ok") and fy.get("fixed_ok"):
        return None
    dx = sorted(set(d[0] for d in fx.get("deviations") or [])); dy = sorted(set(d[0] for d in fy.get("deviations") or []))

    def fin(w):
        m = {}
        for q in w.get("rows", []):
            m.setdefault(q.get("file"), []).append(q.get("finish"))
        return {k: sorted(v) for k, v in m.items()}
    tx, ty = fx.get("got_tokens"), fy.get("got_tokens")
    why = []
    if dx != dy:
        why.append("the deviation files differ (%s against %s)" % (dx, dy))
    if fin(wx) != fin(wy):
        why.append("the finish words by request file differ")
    if not tx or not ty:
        why.append("no token count")
    elif abs(tx - ty) / ty * 100 > 2.0:
        why.append("tokens %.2f %% apart (%s against %s)" % ((tx - ty) / ty * 100, tx, ty))
    return "; ".join(why) if why else None


def cstate(label):
    """the [one-lane] STATE lines of <label>.engine.log -> list of dict"""
    out = []
    for ln in T(label + ".engine.log").splitlines():
        m = re.search(r"\[one-lane\] STATE (\{.*\})", ln)
        if m:
            try:
                out.append(json.loads(m.group(1)))
            except ValueError:
                out.append({"parse_fault": m.group(1)[:120]})
    return out


def lane_class(lines):
    """-> (is_product_state, word)"""
    if not lines:
        return False, "NO LINE"
    first = lines[0]; last = lines[-1]
    if "parse_fault" in first or "parse_fault" in last:
        return False, "PARSE FAULT"
    jobs = (last.get("jobs_gu") or 0) + (last.get("jobs_dn") or 0)
    if first.get("on") == 1:
        if last.get("why") == "exit" and jobs > 0:
            return True, "ON, jobs above 0 (gu %s, dn %s)" % (last.get("jobs_gu"), last.get("jobs_dn"))
        return False, "ON but jobs 0 or no end line (FLAG)"
    if first.get("on") == 0 and str(first.get("why", "")).startswith("auto:"):
        return True, "OFF with a price (%s)" % first.get("why")
    return False, "NO VERDICT, jobs 0 (%s): not the product state" % first.get("why")


rows = []
res, labels, kinds = {}, [], {}
for leg in LEGS.split(","):
    tag, _, kind = leg.partition(":")
    res[(tag, kind)] = J("%s-%s.json" % (tag, kind))
    labels.append((tag, kind))
print("SUMMARY DSN (k17n_sum.py): candidate against the reference of the SAME job; noise unit %.2f %%; clock band %.0f %% (clock rule of section 29 item 3); thermal gate %.0f C; pilot bars = report rows" % (NOISE, BAND, TGATE))
byrow = {}      # (cand label, ref label) -> {base key: {win: dec pct or None}}


def compare(tag, kind, rt, rk):
    label, rl = "%s-%s" % (tag, kind), "%s-%s" % (rt, rk)
    x, y = res.get((tag, kind)), res.get((rt, rk))
    if not x or not y:
        print("ROW %-22s %-18s NO VERDICT: a load has no result file (%s %s, %s %s)" % (label, "(all)", label, bool(x), rl, bool(y)))
        rows.append("NV")
        return
    vx, vy = vals(x, kind), vals(y, rk)
    sx, sy = start_of(label), start_of(rl)
    acc = byrow.setdefault((label, rl), {})
    for key, d in vx.items():
        e = vy.get(key) or {"v": None, "hi": d["hi"], "wn": d["wn"], "bad": "no value in the reference"}
        a, b, hi, info = d["v"], e["v"], d["hi"], d.get("info", False)
        base, _, win = key.partition("@")
        why = []
        if a is None or b is None:
            why.append("a value is missing (%s against %s)" % (a, b))
        elif b == 0:
            why.append("the reference value is 0 (no percent)")
        if d.get("bad"): why.append("%s: %s" % (label, d["bad"]))
        if e.get("bad"): why.append("%s: %s" % (rl, e["bad"]))
        if key == "answer111" and not why:
            if d.get("tok") != e.get("tok") or d.get("fin") != e.get("fin"):
                why.append("work not equal: tokens %s|%s, finish %s|%s" % (d.get("tok"), e.get("tok"), d.get("fin"), e.get("fin")))
        if key == "sess2_total":
            sv = sess2_valid(d["sess2"], e["sess2"]) if e.get("sess2") else "no sess2 window in the reference"
            if sv: why.append("2-session form 16.23 not met: %s" % sv)
        if not (sx.get("gate_ok") == "1" and sy.get("gate_ok") == "1"):
            why.append("gate: a load started above %.0f C" % TGATE)
        c1 = c2 = None
        if key == "answer111" and d.get("answer_span") and e.get("answer_span"):
            wx, wy = W(x, "ctx111k"), W(y, "ctx111k")
            c1 = sm_mean(label, wx["t1_epoch"] - d["answer_span"] / 1000.0, wx["t1_epoch"]); c2 = sm_mean(rl, wy["t1_epoch"] - e["answer_span"] / 1000.0, wy["t1_epoch"])
            clk_note = "answer span clock"
            if not c1 or not c2:
                s1, s2 = span(x, d["wn"]), span(y, e["wn"]); c1 = sm_mean(label, *s1) if s1 else None; c2 = sm_mean(rl, *s2) if s2 else None
                clk_note = "whole window clock (no busy sample in the answer span)"
        else:
            s1, s2 = span(x, d["wn"]), span(y, e["wn"])
            c1 = sm_mean(label, *s1) if s1 else None; c2 = sm_mean(rl, *s2) if s2 else None
            clk_note = "clock"
        if not c1 or not c2:
            why.append("clock: no env.gpu data")
        bar = BARS.get(base)
        bt = " | pilot bar %s %s (%s): report row, no verdict" % (bar[0], bar[2], bar[1]) if bar and base in ("read111", "answer111", "sess2_total") else ""
        tag_k = key.replace("@", " ")
        eqtxt = ""
        if key.startswith(("plain_step@", "sealed@", "ms_token@")) and x and y and win:
            sa, sb = sig(W(x, win)), sig(W(y, win))
            same = sum(1 for p, q in zip(sa, sb) if p == q)
            eqtxt = "; same answers (tokens, finish) %d of %d" % (same, max(len(sa), len(sb)))
        if why:
            print("ROW %-22s %-18s NO VERDICT (%s); raw %s against %s%s" % (label, tag_k, "; ".join(why), a, b, bt))
            if not info: rows.append("NV")
            if base in ("plain_step", "sealed", "ms_token"): acc.setdefault(base, {})[win] = None
            continue
        j = judge(a, b, hi, c1, c2)
        wd = word_of(j["dec"])
        if info:
            print("INFO %-22s %-18s %s %s against %s %s (%+.2f %% better; clock %s / %s MHz = %+.2f %%)%s" % (label, tag_k, label, a, rl, b, j["raw"], c1, c2, j["cl"], eqtxt))
            if base == "ms_token": acc.setdefault(base, {})[win] = j["dec"]
            continue
        if j["mode"] == "band":
            ctext = "%s inside the %.0f %% band (%s / %s MHz = %+.2f %%)" % (clk_note, BAND, c1, c2, j["cl"])
        elif j["mode"] == "stands":
            ctext = "%s %s / %s MHz = %+.2f %%: outside the band and in favour of the LOSING side (%s): the raw value stands; value at an equal clock %+.2f %%" % (clk_note, c1, c2, j["cl"], label if j["cl"] > 0 else rl, j["eq"])
        else:
            lo = "EXCEED not proven" if word_of(j["raw"]) == "EXCEED" and wd != "EXCEED" else "word of the lower end"
            ctext = "%s %s / %s MHz = %+.2f %%: outside the band and in favour of the WINNING side (%s): raw %+.2f %%, value at an equal clock %+.2f %%, %s (%+.2f %%)" % (clk_note, c1, c2, j["cl"], label if j["cl"] > 0 else rl, j["raw"], j["eq"], lo, j["dec"])
        wtxt = wd if wd != "EQUAL" else ("NOT LOWER (inside the %.2f %% unit)" % NOISE if base == "sess2_total" else "EQUAL (inside the noise unit)")
        unit = "" if d.get("unit") is None else " " + d["unit"]
        print("ROW %-22s %-18s %s | %s %s%s against %s %s%s (%+.2f %% better; value change %+.2f %%; %s)%s%s" % (label, tag_k, wtxt, label, a, unit, rl, b, unit, j["raw"], -j["raw"] if not hi else j["raw"], ctext, bt, eqtxt))
        rows.append("LOSS" if wd == "LOSS" else "PASS")
        if base in ("plain_step", "sealed"): acc.setdefault(base, {})[win] = j["dec"]


# ---- key rows, identity rows (other kinds), calib rows: as k17_sum.py
for tag, kind in labels:
    label = "%s-%s" % (tag, kind)
    if kind == "calib":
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
    elif kind == "key":
        k = T(label + ".key"); ok = "verdict=SAME" in k
        print("ROW %-26s %s | %s" % (label + " identity key", "PASS" if ok else "FAIL", k or "NO KEY LINE"))
        rows.append("PASS" if ok else "LOSS")
    elif kind == "e12":
        et = T(label + ".e12.txt")
        st = "PASS" if et.startswith("E12 repeat PASS") else ("LOSS" if et.startswith("E12 FIRST DIFF") else "NV")
        print("ROW %-26s %s | %s" % (label + " E12", {"PASS": "PASS", "LOSS": "FAIL", "NV": "NO VERDICT"}[st], et or "E12 NO DATA: no e12 text (the leg did not finish)"))
        rows.append(st)

# ---- value rows: B and X against A; X also against B
tags = []
for tag, kind in labels:
    if kind in CODER_KINDS + ("ctx", "two"):
        tags.append((tag, kind))
for tag, kind in tags:
    if tag == "A":
        continue
    refs = []
    if res.get(("A", kind)) is not None or ("A", kind) in res:
        refs.append(("A", kind))
    elif kind == "ctx" and ("A", "main") in res:
        refs.append(("A", "main"))
    if tag.startswith("X") and ("B", kind) in res and tag != "B":
        refs.append(("B", kind))
    if not refs:
        refs = [("A", kind)]
    for rt, rk in refs:
        compare(tag, kind, rt, rk)

# ---- KEYCLASS rows (answers by request: tokens and finish word); the proxy of the key in a load with no token ids
printed_kc = False
for tag, kind in tags:
    if kind not in CODER_KINDS or tag == "A":
        continue
    label = "%s-%s" % (tag, kind); x = res.get((tag, kind))
    if not x:
        continue
    cn = coder_names(x)
    sigs = [sig(W(x, n)) for n in cn]
    repeat = bool(sigs) and all(s == sigs[0] for s in sigs)
    for rt in (["A"] + (["B"] if tag.startswith("X") else [])):
        y = res.get((rt, kind))
        if not y:
            continue
        cy = coder_names(y); diffw = []; nreq = 0; nbad = 0
        for n in cn:
            if n in cy:
                sa, sb = sig(W(x, n)), sig(W(y, n)); nreq += max(len(sa), len(sb)); dd = sum(1 for p, q in zip(sa, sb) if p != q) + abs(len(sa) - len(sb)); nbad += dd
                if dd: diffw.append(n)
        if not cn or nreq == 0:
            print("KEYCLASS %-22s against %s: NO DATA (no Coder window)" % (label, rt)); continue
        if not diffw:
            word = "SAME answers (tokens and finish word) in all %d windows: class A against %s" % (len(cn), rt)
        else:
            word = "DIFFERS from %s in %d of %d windows (%d of %d requests with other tokens or finish word); %s" % (rt, len(diffw), len(cn), nbad, nreq, "repeats inside the load (rounds equal): class B form" if repeat else "does NOT repeat inside the load (rounds differ): no class")
        print("KEYCLASS %-22s against %s: %s" % (label, rt, word))
        if tag == "X2" and rt == "B":
            print("KEYCLASS X2 SEPARATION: %s" % ("ALLOWED (key class A against B: the trace row is separated from the code)" if not diffw else "NOT SEPARATED (X2 answers differ from B: the trace row changes the answers or the engine does not repeat; read the rows as a class B pair)"))
    printed_kc = True
if printed_kc:
    print("KEYCLASS NOTE: tokens and finish word only. The Coder form has no token ids (DS4_TRACE_T unset). The identity key 1a5ee31d7e64f73f is not measured by a load of kind coder.")

# ---- STATE rows
prod = {}
for tag, kind in labels:
    if kind not in CODER_KINDS + ("ctx", "two"):
        continue
    label = "%s-%s" % (tag, kind)
    lines = cstate(label)
    if tag == "A":
        print("STATE %-22s old binary: %d [one-lane] STATE lines (an old binary writes none)" % (label, len(lines)))
        continue
    ok, wd = lane_class(lines)
    prod[tag] = ok
    print("STATE %-22s [one-lane] %s | %s | %d STATE lines | first: %s" % (label, "PRODUCT STATE" if ok else "FLAG", wd, len(lines), json.dumps(lines[0])[:260] if lines else "none"))
if prod and not any(prod.values()):
    print("STATE NOTE: no load has the product lane state (%s). A product row has no verdict in this job." % ", ".join("%s-%s" % (t, k) for (t, k) in labels if t in prod))

# ---- memory rows
def memline(label):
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


for tag, kind in labels:
    if kind in ("key", "e12", "calib"):
        continue
    label = "%s-%s" % (tag, kind); m = memline(label)
    print("MEMORY %-26s %s (UB-T5 report row, no verdict)" % (label, "lowest MemAvailable %.1f GiB" % (m / 1048576.0) if m is not None else "no env file or no memavail_kb field"))


# ---- DSN DECISION (section 31 item 1)
def mean(v):
    v = [t for t in v if t is not None]
    return sum(v) / len(v) if v else None


def decide(cand, ref):
    acc = byrow.get((cand, ref)) or {}
    ps = acc.get("plain_step") or {}
    if not ps:
        return None
    vals_ps = [t for t in ps.values() if t is not None]
    if not vals_ps:
        return "NO VERDICT", "no plain step value with a verdict"
    m = mean(vals_ps); loss = -m
    ms = mean((acc.get("ms_token") or {}).values()); se = mean((acc.get("sealed") or {}).values())
    detail = "plain step mean %+.2f %% better over %d of %d windows (loss %.2f %%); ms a token %s %% better; sealed %s %% better" % (
        m, len(vals_ps), len(ps), max(loss, 0.0), "%+.2f" % ms if ms is not None else "n/a", "%+.2f" % se if se is not None else "n/a")
    if loss <= NOISE:
        return "PASS", detail + " (not worse than the reference by more than %.2f %%)" % NOISE
    if loss <= 3.0 and ms is not None and se is not None and ms >= -NOISE and se >= -NOISE:
        return "TO THE ARCHITECT", detail + " (loss <= 3 %, ms a token and sealed not lower: a D3-form ruling, report row)"
    return "BISECT, CODER FORM", detail + " (loss above 3 %, or ms a token or sealed lower)"


verdicts = {}
for (cand, ref) in sorted(byrow):
    r = decide(cand, ref)
    if r:
        verdicts[(cand, ref)] = r
        print("DSN DECISION %-18s against %-8s %s | %s" % (cand, ref, r[0], r[1]))
pt = "X1" if prod.get("X1") else ("B" if prod.get("B") else None)
if pt:
    cl = [k for k in verdicts if k[0].startswith(pt + "-") and k[1].startswith("A-")]
    print("DSN PRODUCT STATE: %s (%s)" % (pt, "X1 lane state is the product state" if pt == "X1" else "X1 is absent or has no product state: B is used"))
    for k in cl:
        print("DSN VERDICT %s against A: %s" % (pt, verdicts[k][0]))
else:
    print("DSN PRODUCT STATE: NONE (FLAG: no [one-lane] STATE line of B or X1 shows lane ON with jobs above 0 or OFF with a price; see the STATE rows above); no DSN VERDICT for a product row")
if "X2" in [t for t, _ in labels] and "B" in [t for t, _ in labels]:
    for k in verdicts:
        if k[0].startswith("X2-") and k[1].startswith("B-"):
            print("DSN X2 AGAINST B (trace row): %s | %s" % (verdicts[k][0], verdicts[k][1]))

if not rows:
    print("K17 GATE: NO VERDICT (no row)")
elif "LOSS" in rows:
    print("K17 GATE: FAIL (%d rows: %d PASS, %d LOSS, %d NO VERDICT)" % (len(rows), rows.count("PASS"), rows.count("LOSS"), rows.count("NV")))
elif "NV" in rows:
    print("K17 GATE: NO VERDICT (%d rows: %d PASS, %d NO VERDICT)" % (len(rows), rows.count("PASS"), rows.count("NV")))
elif JOBRC != 0:
    print("K17 GATE: NO VERDICT (the job exit code is %d: a load or a check stopped the job; %d rows PASS)" % (JOBRC, len(rows)))
else:
    print("K17 GATE: PASS (%d rows, each at least equal to the reference load of the job)" % len(rows))
