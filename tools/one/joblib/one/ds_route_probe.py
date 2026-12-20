#!/usr/bin/env python3
"""ds_route_probe.py - the DeepSeek route probe of the one clean product (DS-ROUTECAL, 30 Nov 2026; FABLE-EXEC-FRAMEWORK.md section 66 (b)). ASD-STE100.
It only measures (rule 20). REUSE: the probe is the lane calibration of the DeepSeek engine (DS4_LANE_CAL, the times file of ds4_pcie.hpp cal_put and
ds4_model.cu lane_vals), no new measure code. It reads the times files (and the engine log lines as a second source) of the calibration legs and writes
calib_value rows in the form of route_probe.py (its put_rows: the other rows of the file stay). The map of each key is DATA (ds_route_probe.json "map").
  ds_route_probe.py fit PREFIX... [--out FILE] [--data ds_route_probe.json]
      PREFIX = the --out prefix of t1_legs.py; the files PREFIX.LABEL.lane-times.txt (and PREFIX.LABEL.engine.log) of each leg are read.
      A folder is read as the prefix of all its *.lane-times.txt and *.engine.log files.
      rc 0 = all 7 keys have a row; rc 5 = at least one key has NO VERDICT (no row, no default value); rc 3 = input fault.
Times file line (ds4_pcie.hpp cal_get / cal_put: "key<TAB>values"): key = "<version> | <pack> | <bus> <gpu> | <fmt ... N B> | T threads, R readers[, copies]",
  values = "c oc p op g disk direct dc dp v0 v1" (ds4_model.cu lane_vals: the start-up timing C.start). A line "... | lane<TAB>on|off" is not a class.
Engine log line (ds4_model.cu lane_setup_gpus): "ds4: PCIe lane: CUDA0 <fmt>: an expert C ms on the CPU lane (+OC a call), P streamed (+OP a request...),
  G on the GPU, D from the disk -> ...". It is read only for a leg with no times file class (the same values, 3 decimals).
"""
import glob
import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from route_probe import opt, put_rows  # noqa: E402  (the library form: one writer of calib_value rows)

LOGRX = re.compile(r"ds4: PCIe lane: CUDA(\d+) (.+?): an expert ([0-9.]+) ms on the CPU lane \(\+([0-9.]+) a call\), ([0-9.]+) streamed "
                   r"\(\+([0-9.]+) a request(, read in place)?\), ([0-9.]+) on the GPU, ([0-9.]+) from the disk")
BLOBRX = re.compile(r"(\d+) B$")
TIMEDRX = re.compile(r"ds4: PCIe lane: \d+ layers on \d+ GPU\(s\).*\((\d+) reading threads; (timed|the times file's)")


def data(path=None):
    return json.load(open(path or os.path.join(HERE, "ds_route_probe.json"), encoding="utf-8"))


def blob_of(fmt):
    m = BLOBRX.search(fmt.strip())
    return int(m.group(1)) if m else None


def times_classes(path):
    """-> {fmt: dict(c, oc, p, op, g, disk, direct, blob)} of one times file"""
    out = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.rstrip("\r\n")
        if "\t" not in line:
            continue
        key, vals = line.rsplit("\t", 1)
        parts = [x.strip() for x in key.split(" | ")]
        if len(parts) < 5 or parts[-1] == "lane":
            continue
        fmt = parts[3]
        v = vals.split()
        try:
            c, oc, p, op, g, disk = (float(x) for x in v[:6])
            direct = int(v[6]) if len(v) > 6 else 0
        except (ValueError, IndexError):
            continue
        b = blob_of(fmt)
        if b and c > 0 and p > 0:
            out[fmt] = dict(c=c, oc=oc, p=p, op=op, g=g, disk=disk, direct=direct, blob=b, src="times file")
    return out


def log_classes(path):
    out, timed = {}, None
    for line in open(path, encoding="utf-8", errors="replace"):
        m = LOGRX.search(line)
        if m:
            fmt = m.group(2)
            b = blob_of(fmt)
            if b:
                out[fmt] = dict(c=float(m.group(3)), oc=float(m.group(4)), p=float(m.group(5)), op=float(m.group(6)), direct=1 if m.group(7) else 0,
                                g=float(m.group(8)), disk=float(m.group(9)), blob=b, src="engine log")
        t = TIMEDRX.search(line)
        if t:
            timed = t.group(2) == "timed"
    return out, timed


def legs_of(args):
    """-> [(label, times_file or None, log_file or None)]"""
    pre = []
    for a in args:
        if os.path.isdir(a):
            pre += sorted({f[:-len(s)] for s in (".lane-times.txt", ".engine.log") for f in glob.glob(os.path.join(a, "*" + s))})
        else:
            pre.append(a)
    out = []
    for p in sorted(set(pre)):
        tf, lf = p + ".lane-times.txt", p + ".engine.log"
        if os.path.isfile(tf) or os.path.isfile(lf):
            out.append((os.path.basename(p), tf if os.path.isfile(tf) else None, lf if os.path.isfile(lf) else None))
    return out


def leg_values(leg):
    """-> (classes {fmt: values}, report line)"""
    lab, tf, lf = leg
    cls = times_classes(tf) if tf else {}
    lc, timed = log_classes(lf) if lf else ({}, None)
    if not cls:
        cls = lc
    why = "%s: %d class(es) from the %s" % (lab, len(cls), "times file" if tf and times_classes(tf) else ("engine log" if lc else "records (none)"))
    if timed is False:
        why += "; WARN the engine log says 'the times file's' (not timed afresh)"
    return cls, timed, why


def pooled(classes):
    """the 7 values of one leg, pooled over its classes: rates = sum of bytes / sum of ms; times = mean over the classes"""
    C = list(classes.values())
    n = len(C)
    sb = sum(x["blob"] for x in C)
    return {"t_card": sum(x["g"] for x in C) / n, "stage_copy": sb / sum(x["p"] for x in C) / 1e6, "cpu_open": sum(x["oc"] for x in C) / n,
            "cpu_rate": sb / sum(x["c"] for x in C) / 1e6, "cpu_row": sum(x["c"] for x in C) / n, "t_link": sum(x["p"] + x["g"] for x in C) / n,
            "ref_bytes": sb / n, "stage_open": sum(x["op"] for x in C) / n, "disk": sum(x["disk"] for x in C) / n,
            "direct": max(x["direct"] for x in C)}


def main(argv):
    a = list(argv)
    if not a or a[0] in ("-h", "--help"):
        print(__doc__)
        return 3
    cmd = a.pop(0)
    D = data(opt(a, "--data"))
    out = opt(a, "--out")
    if cmd != "fit" or not a:
        print("REFUSED: usage: ds_route_probe.py fit PREFIX... [--out FILE]")
        return 3
    legs = legs_of(a)
    if not legs:
        print("REFUSED: no leg file (PREFIX.LABEL.lane-times.txt or PREFIX.LABEL.engine.log) in the arguments")
        return 3
    K, U, M = D["keys"], D["units"], D["map"]
    per, nov, rows = [], [], {}
    for leg in legs:
        cls, timed, why = leg_values(leg)
        print("REPORT leg " + why)
        for f, v in sorted(cls.items()):
            print("REPORT   class %s: c %.4f oc %.4f p %.4f op %.4f g %.4f disk %.4f ms, direct %d (%s)" % (f, v["c"], v["oc"], v["p"], v["op"], v["g"], v["disk"], v["direct"], v["src"]))
        if cls:
            per.append(pooled(cls))
    if len(per) < D["min_reps"]:
        for n in K:
            nov.append((n, "%d leg(s) with a timed class, need %d (the lane timing ran in no leg: DS4_STREAM unset, every expert in VRAM, or the times file said lane off)" % (len(per), D["min_reps"])))
    else:
        med = {n: statistics.median(p[n] for p in per) for n in per[0]}
        for n in K:
            v = [p[n] for p in per]
            sp = (max(v) - min(v)) / med[n] if med[n] > 0 else float("inf")
            if n == "t_link" and not D["t_link_bound"]:
                nov.append((n, "not timed by DS4_LANE_CAL on this GPU (no in-place pull timing) and t_link_bound is false"))
                continue
            if not med[n] > 0:
                nov.append((n, "median %.6g is not > 0" % med[n]))
                continue
            if sp > D["max_rep_spread_rel"]:
                nov.append((n, "spread of the %d legs %.3f > %.2f (values %s)" % (len(v), sp, D["max_rep_spread_rel"], ", ".join("%.6g" % x for x in v))))
                continue
            rows[K[n]] = {"kind": "calib_value", "key": K[n], "value": ("%.0f" % med[n]) if n == "ref_bytes" else "%.6g" % med[n], "unit": U[n],
                          "basis": "ds_route_probe.py: DS4_LANE_CAL lane calibration, median of %d legs (spread %.3f); %s" % (len(v), sp, M[n])}
        for n in D.get("bound_keys", []):   # ruling 72: the bound rows carry their state; only ds_rates_probe.py (a measured value with its source job) makes them MEASURED
            if K[n] in rows:
                rows[K[n] + ".state"] = {"kind": "calib_value", "key": K[n] + ".state", "value": "BOUND", "unit": "", "basis": "ruling 72: an upper bound, not a measure (map %s)" % n}
        print("REPORT not a pair key: the stage lane open cost op %.4f ms (STRATA_ONE_PAIR_STAGE, PAIRLANE-KEYMAP.txt env_2: no producer key); the engine disk %.3f ms a body; read in place %d" %
              (med["stage_open"], med["disk"], med["direct"]))
    if out and rows:
        put_rows(out, rows)
    for k, r in rows.items():
        print("ROW %s = %s %s" % (k, r["value"], r["unit"]))
    for n, why in nov:
        print("NO VERDICT %s: %s" % (K[n], why))
    return 5 if nov else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
