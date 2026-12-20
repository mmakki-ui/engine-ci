#!/usr/bin/env python3
"""ds_rates_probe.py - the 2 BOUND rates of the DeepSeek route probe, measured (DS-ROUTECAL step 2; architect ruling 72, 30 Nov 2026 02:51). ASD-STE100.
Rule of ruling 72: a row leaves the state BOUND only by a measured value with its source job. Each key K of this probe has 2 more calib_value rows:
  K.state = BOUND | MEASURED   and   K.source = the job name (CALIB_JOB) and the leg of the record. No measured value = no row change (the BOUND row stays).
  ds_rates_probe.py trow LOG... --job JOB [--out FILE] [--data ds_route_probe.json]
      t_row (pair.route.cpu_row_ms) from the DS4_PROF CPU-lane lines of decode legs (ds4_model.cu:9682-9692, f1-continuation copy). The line is cumulative
      (sums / n, printed each 1000 calls): the blocks between 2 lines are exact means of 1000 calls. Fit over the blocks of all legs:
        ms a call = o + c x entries + t_row x (rows - entries).
      The existing line has "entries/call" only (acc[5] += ne, ne = ents.size(): the entries, NOT the rows en.n). A line with "rows/call R" (the GAP-RS
      engine field) is needed: without it, NO VERDICT and t_row stays BOUND.
  ds_rates_probe.py tlink PREFIX_OR_DIR... --job JOB [--out FILE]
      t_link (pair.route.t_link_ms) = dp + g of a decode leg with the stream lane pulled in place (DS4_STREAM=1, DS4_STREAM_ZC=1). dp = decode's own timing of
      the stream lane (lane_note, ds4_model.cu:11640: with ln_zc it is t_dev, the device's own time of the in-place pull), field 9 of the times file
      (lane_vals: C.cost.p when decode changed it, else 0). The leg log must hold the line "streamed ones pulled in place" (or "those pulled in place").
      dp = 0 (decode kept the start value within 15 %) or no in-place line: NO VERDICT and t_link stays BOUND.
  rc 0 = the key is MEASURED; rc 5 = NO VERDICT (BOUND stays); rc 3 = input fault.
"""
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from route_probe import opt, put_rows  # noqa: E402
from ds_route_probe import data, legs_of, times_classes  # noqa: E402

PROF = re.compile(r"ds4 prof CPU lane \(IQ rows\) per call: n ([0-9.]+), entries/call ([0-9.]+),(?: rows/call ([0-9.]+),)? prep ([0-9.]+) ms, gate\+up ([0-9.]+) ms, "
                  r"h-quant ([0-9.]+) ms, down ([0-9.]+) ms")
ZCLINE = re.compile(r"ds4: PCIe lane: .*(streamed ones pulled in place|those pulled in place)")


def prof_blocks(path):
    """-> [(calls, entries, rows or None, ms)] blocks between the cumulative lines of one log (the first block from 0)"""
    out, prev = [], (0.0, 0.0, 0.0, 0.0)
    for line in open(path, encoding="utf-8", errors="replace"):
        m = PROF.search(line)
        if not m:
            continue
        n, e = float(m.group(1)), float(m.group(2))
        r = float(m.group(3)) if m.group(3) else None
        ms = sum(float(m.group(i)) for i in (4, 5, 6, 7))
        cur = (n, n * e, (n * r) if r is not None else None, n * ms)
        dn = cur[0] - prev[0]
        if dn > 0:
            out.append((dn, (cur[1] - prev[1]) / dn, ((cur[2] - prev[2]) / dn) if (r is not None and prev[2] is not None) else None, (cur[3] - prev[3]) / dn))
        prev = cur
    return out


def ols3(rows):
    """y = a + b x1 + d x2; rows (x1, x2, y) -> (a, b, d, se_d, n) or None"""
    n = len(rows)
    if n < 4:
        return None
    m1 = sum(r[0] for r in rows) / n
    m2 = sum(r[1] for r in rows) / n
    my = sum(r[2] for r in rows) / n
    X = [(r[0] - m1, r[1] - m2, r[2] - my) for r in rows]
    a = sum(x[0] * x[0] for x in X)
    b = sum(x[0] * x[1] for x in X)
    d = sum(x[1] * x[1] for x in X)
    det = a * d - b * b
    if det <= 1e-9 * max(a * d, 1e-12):
        return None
    p = sum(x[0] * x[2] for x in X)
    q = sum(x[1] * x[2] for x in X)
    b1 = (p * d - q * b) / det
    b2 = (a * q - b * p) / det
    res = [x[2] - b1 * x[0] - b2 * x[1] for x in X]
    s2 = sum(e * e for e in res) / (n - 3)
    return my - b1 * m1 - b2 * m2, b1, b2, (s2 * a / det) ** 0.5, n


def rows_for(K, U, name, val, job, src, basis):
    k = K[name]
    return {k: {"kind": "calib_value", "key": k, "value": "%.6g" % val, "unit": U[name], "basis": basis},
            k + ".state": {"kind": "calib_value", "key": k + ".state", "value": "MEASURED", "unit": "", "basis": "ruling 72: a measured value with its source job"},
            k + ".source": {"kind": "calib_value", "key": k + ".source", "value": "%s/%s" % (job, src), "unit": "", "basis": "the job and the leg of the record"}}


def main(argv):
    a = list(argv)
    if not a or a[0] in ("-h", "--help"):
        print(__doc__)
        return 3
    cmd = a.pop(0)
    D = data(opt(a, "--data"))
    out, job = opt(a, "--out"), opt(a, "--job")
    if cmd not in ("trow", "tlink") or not a or not job:
        print("REFUSED: usage: ds_rates_probe.py trow LOG... --job JOB | tlink PREFIX_OR_DIR... --job JOB [--out FILE]")
        return 3
    K, U = D["keys"], D["units"]
    rows = {}
    if cmd == "trow":
        blocks, norows, legs = [], 0, []
        for f in a:
            for p in (sorted(glob.glob(os.path.join(f, "*.engine.log"))) if os.path.isdir(f) else [f]):
                bl = prof_blocks(p)
                legs.append(os.path.basename(p).replace(".engine.log", ""))
                norows += sum(1 for x in bl if x[2] is None)
                blocks += [x for x in bl if x[2] is not None]
                print("REPORT %s: %d blocks of the DS4_PROF CPU-lane line, %d with rows/call" % (p, len(bl), sum(1 for x in bl if x[2] is not None)))
        if not blocks:
            print("NO VERDICT %s: %s; t_row stays BOUND" % (K["cpu_row"], "no DS4_PROF CPU-lane line in the logs" if not norows else
                  "the line has entries/call but no rows/call (ds4_model.cu:9688 acc[5] += ne: entries, not rows): the GAP-RS field rows/call is needed"))
            return 5
        f3 = ols3([(e, r - e, ms) for _, e, r, ms in blocks])
        if f3 is None:
            print("NO VERDICT %s: %d blocks, the entries and the extra rows do not change apart (need legs of more than one draft window size); t_row stays BOUND" % (K["cpu_row"], len(blocks)))
            return 5
        o, c, tr, se, n = f3
        print("REPORT fit: %d blocks, ms a call = %.4f + %.4f x entries + %.4f x (rows - entries), se of t_row %.4f" % (n, o, c, tr, se))
        if not (tr > 0 and se > 0 and tr / se >= D.get("min_t_stat", 3.0)):
            print("NO VERDICT %s: t_row %.4f +- %.4f (need > 0 and t-stat >= %.1f); t_row stays BOUND" % (K["cpu_row"], tr, se, D.get("min_t_stat", 3.0)))
            return 5
        rows = rows_for(K, U, "cpu_row", tr, job, "+".join(legs), "ds_rates_probe.py trow: %d blocks of 1000 calls, DS4_PROF CPU-lane line, t-stat %.1f" % (n, tr / se))
    else:
        got = []
        for leg in legs_of(a):
            lab, tf, lf = leg
            zc = lf is not None and any(ZCLINE.search(l) for l in open(lf, encoding="utf-8", errors="replace"))
            dps = []
            if tf:
                for line in open(tf, encoding="utf-8", errors="replace"):
                    v = line.rstrip("\r\n").rsplit("\t", 1)[-1].split()
                    if len(v) >= 9 and line.split("\t")[0].strip().split(" | ")[-1] != "lane":
                        try:
                            dps.append((float(v[8]), float(v[4])))
                        except ValueError:
                            pass
            ok = [p + g for p, g in dps if p > 0]
            print("REPORT leg %s: in-place line %s; %d class(es), %d with a decode value dp > 0" % (lab, "yes" if zc else "no", len(dps), len(ok)))
            if zc and ok:
                got.append((lab, sum(ok) / len(ok)))
        if not got:
            print("NO VERDICT %s: no leg with the in-place pull line and a decode value dp > 0 (dp 0 = decode kept the start value within 15 %%); t_link stays BOUND" % K["t_link"])
            return 5
        v = sorted(x[1] for x in got)[len(got) // 2]
        rows = rows_for(K, U, "t_link", v, job, "+".join(x[0] for x in got), "ds_rates_probe.py tlink: dp + g, dp = decode's in-place pull time (lane_note t_dev, ds4_model.cu:11640), %d leg(s)" % len(got))
    if out:
        put_rows(out, rows)
    for k, r in rows.items():
        print("ROW %s = %s %s" % (k, r["value"], r["unit"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
