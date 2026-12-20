#!/usr/bin/env python3
"""ds_dp_sum.py OUTD BASEDIR RECORD.json - summary rows of the DeepSeek early data probe (FABLE-RULING-REGR-5DEC.md sections 12 B and 14 items 1-3). ASD-STE100.
OUTD = the folder of the probe leg (a.u1.steps.csv, a.u1.engine.log). BASEDIR = the same files of the box-file leg of the SAME package (bisect-ds-w11-2). RECORD.json = the numbers of the record dsv41-gate-onecore1-2 (leg ref).
Rows: STEP (ms of a plain step, mean and median, against the record and against the baseline; REPORT only; speed verdict uses CORE-REDESIGN-14dec.md:563-570 8-run order rule), STATE (the STATE lines against the baseline and the record),
VIA (a new via-one path or a new alias row = FLAG, the alias rows named). Exit 0 always (rows only)."""
import json, os, re, statistics, sys

outd, based, recp = sys.argv[1:4]
rec = json.load(open(recp))


def plain(path):
    try:
        v = []
        for ln in open(path, errors="replace"):
            if ln.startswith("#"):
                continue
            c = ln.rstrip("\n").split(",")
            if len(c) > 8 and c[3] == "plain":
                v.append(float(c[8]))
        return v
    except OSError:
        return None


def txt(path):
    try:
        return open(path, errors="replace").read()
    except OSError:
        return None


def states(t):
    out = []
    for ln in t.splitlines():
        if "STATE" in ln and ln.startswith("["):
            m = re.match(r"(\[[a-z-]+\]) STATE (\{.*\})", ln)
            if m:
                try:
                    j = json.loads(m.group(2)); out.append("%s via=%s on=%s why=%s jobs_gu=%s jobs_dn=%s" % (m.group(1), j.get("via"), j.get("on"), j.get("why"), j.get("jobs_gu"), j.get("jobs_dn")))
                    continue
                except ValueError:
                    pass
            out.append(re.sub(r"[0-9]+(\.[0-9]+)?", "#", ln)[:200])
    return out


def aliases(t):
    return set(re.findall(r'"tp":"ALIAS","name":"([^"]+)","value":"[^"]*","from":"([^"]+)"', t))


def worse(v, r):
    return 100.0 * (v - r) / r


pe, be = plain(os.path.join(outd, "a.u1.steps.csv")), plain(os.path.join(based, "a.u1.steps.csv"))
if not pe:
    print("ROW STEP: REPORT | probe steps.csv not readable or no plain step (%s)" % os.path.join(outd, "a.u1.steps.csv"))
else:
    mean, med = statistics.mean(pe), statistics.median(pe)
    for nm, v, rv, src in (("mean", mean, rec["plain_mean_ms"], "record %s" % rec["leg"]), ("median", med, rec["plain_median_ms"], "record %s" % rec["leg"]),
                           ("mean", mean, statistics.mean(be) if be else None, "baseline (same package, box files)"), ("median", med, statistics.median(be) if be else None, "baseline (same package, box files)")):
        if rv is None:
            print("ROW STEP %s against %s: REPORT | baseline steps.csv not readable" % (nm, src)); continue
        d = worse(v, rv)
        print("ROW STEP %s against %s: REPORT | probe %.3f ms against %.3f ms a plain step (%+.2f %%, n=%d probe)%s" % (nm, src, v, rv, d, len(pe), " | INFO only (not a gate bar; speed verdict uses CORE-REDESIGN-14dec.md:563-570 8-run order rule)"))
pt, bt = txt(os.path.join(outd, "a.u1.engine.log")), txt(os.path.join(based, "a.u1.engine.log"))
if pt is None:
    print("ROW STATE: REPORT | probe engine log not readable")
else:
    ps = states(pt)
    print("ROW STATE record: REPORT | the record %s holds %d STATE lines (old binary, a.ref.engine.log.gz): its via-one paths cannot be compared; the baseline below is the check" % (rec["leg"], rec["state_lines"]))
    if bt is None:
        print("ROW STATE baseline: REPORT | baseline engine log not readable; probe STATE lines: %s" % ps)
    else:
        bs = states(bt)
        print("ROW STATE baseline: REPORT | %s | probe %s | baseline %s" % ("PASS (equal)" if ps == bs else "FLAG (differs)", ps, bs))
        newvia = sorted(set(re.findall(r"via=(\w+)", " ".join(ps))) - set(re.findall(r"via=(\w+)", " ".join(bs))))
        newal = sorted(aliases(pt) - aliases(bt))
        print("ROW VIA: REPORT | %s | via paths new in the probe: %s; alias rows new in the probe (name<-old name): %s" % ("PASS (none new)" if not newvia and not newal else "FLAG (name the alias row)", newvia or "none", ", ".join("%s<-%s" % x for x in newal[:20]) or "none"))
if pt is not None:      # RESOLVE rows (REGR 18 item 3, 20 item 4): the family and the set count of each [one-params] RESOLVE line; "unknown" = FAULT; baseline lines for the same package form
    def _res(t):
        out = []
        for ln in t.splitlines():
            if ln.startswith("[one-params]") and '"tp":"RESOLVE"' in ln:
                f = re.search(r'"family":"([^"]*)"', ln); s = re.search(r'"set":(\d+)', ln); n = re.search(r'"nomatch":(\d+)', ln)
                out.append((f.group(1) if f else "none", int(s.group(1)) if s else -1, int(n.group(1)) if n else -1))
        return out
    pr, br = _res(pt), (_res(bt) if bt is not None else None)
    word = "FAULT (family unknown)" if any(x[0] == "unknown" for x in pr) else ("PASS (one line, flat-moe)" if len(pr) == 1 and pr[0][0] == "flat-moe" else "FLAG (want exactly one line, family flat-moe)")
    print("ROW RESOLVE: REPORT | %s | probe lines (family, set, nomatch) %s | baseline %s" % (word, pr, br))
