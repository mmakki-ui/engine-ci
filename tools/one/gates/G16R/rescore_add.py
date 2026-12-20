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
