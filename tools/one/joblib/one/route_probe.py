#!/usr/bin/env python3
"""route_probe.py - the route probe of the one clean product (WP14 gap ROUTECAL, 29 Nov 2026). ASD-STE100.
It only measures (rule 20): it reads the engine records of the forced-demotion legs (form of job b129: INK_E2_TEST=demote:K at 8K, K = 1, 5, 10)
and writes calib_value rows. The scorer and the mapper (lane_map.py) give the values to the pair file. No default value: a key that the records cannot give
gets NO VERDICT and no row.
  route_probe.py fit LEGDIR... [--lane FILE...] [--out FILE] [--data route_probe.json]
      LEGDIR = a leg folder with the engine *.err (T8, T12, T9 records; the link group of WP10c when it is there).
      writes (replaces its own keys in FILE, other rows stay): pair.route.t_link_ms, pair.route.t_card_ms, pair.route.stage_copy_gbps, pair.route.cpu_open_ms
      --lane FILE...: T10 records of lane-ON legs (the CPU lane rings) for cpu_open. rc 0 = 4 rows; rc 5 = at least one key has NO VERDICT; rc 3 = input fault.
      Fewer K levels than min_k_levels: prints WAIT, writes nothing, rc 0 (the job calls the probe once for each K).
FIT of t_link and t_card (the only form that the b129 records allow; the b129 job gave NO VERDICT on its own fit because of its clock rule):
  step time (T8 ms_body of a write step) = a(leg, M) + t_card * (card experts of the step) + t_link * (tier-1 experts of the step)
  the experts are the unique experts of the step (T12 exp_union_tier, the sum over the layers). a(leg, M) = one constant for each leg and each row count M
  (this removes the clock and the base cost of the leg: only the change inside a leg gives the slope).
cpu_open: records of lane-ON legs, a record = one write step with rings > 0:  cpu.ms = cpu_open * rings + t_pick * picks   (no constant: a step with 0 rings has 0 ms).
stage_copy_gbps: only from the link feed of WP10c (T10 group link t1_b / ms_wait, or the LS fields link_bytes / link_wait_ms). The host wait is at most the
  copy time, so the rate is an upper bound; an upper bound of r_link makes the CPU lane less likely ON (it is the safe side).
"""
import glob
import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEM = re.compile(r"^\[ink-e2\] demote slab (\d+) \(test\): (\d+) experts in (\d+) layers, ([0-9.]+) MiB freed")


def data(path=None):
    return json.load(open(path or os.path.join(HERE, "route_probe.json"), encoding="utf-8"))


def jrec(line):
    """the JSON object of a trace line (after the tag), or None"""
    i = line.find("{")
    if i < 0:
        return None
    try:
        return json.loads(line[i:])
    except ValueError:
        return None


def leg_files(d):
    fs = sorted(glob.glob(os.path.join(d, "*.err")))
    fs += sorted(f for f in glob.glob(os.path.join(d, "*.jsonl")) if os.path.basename(f) not in ("ink-replay.jsonl",) and "requests" not in f)
    return fs


def busy_mhz(d):
    """the clock of the leg while the card was busy (the form of ink_b129_lr.sh): median SM clock of the env.gpu rows with util >= 50 %. REPORT only."""
    v = []
    for p in glob.glob(os.path.join(d, "*.env.gpu")):
        for l in open(p, errors="replace"):
            f = [x.strip() for x in l.split(",")]
            try:
                if float(f[6].rstrip(" %")) >= 50:
                    v.append(float(f[3].split()[0]))
            except (IndexError, ValueError):
                pass
    return statistics.median(v) if v else None


def read_leg(d, maxrows):
    """-> dict: k, steps [(M, card, t1, ms)], body_bytes, t1_b, wait_ms (T10 link group), ls_bytes, ls_wait (LS fields), chunks {(req,p0): ms}, tier1_gb"""
    t8, t12 = {}, {}
    k = 0
    gb = 0.0
    nexp = 0
    bodies = []
    t1b = wait = 0.0
    nlink = 0
    ls_b = ls_w = 0.0
    nls = 0
    chunks = {}
    for f in leg_files(d):
        for line in open(f, errors="replace"):
            m = DEM.match(line)
            if m:
                k += 1
                gb += float(m.group(4)) * 1048576 / 1e9
                nexp += int(m.group(2))
                continue
            if "{" not in line or ("[ink-" not in line[:12] and not line.startswith("{") and '"link_bytes"' not in line):
                continue
            if '"tp":"T8"' in line or '"tp":"T12"' in line or '"tp":"T9"' in line or '"tp":"T10"' in line or '"tp":"T3"' in line:
                j = jrec(line)
                if j is None:
                    continue
                tp = j.get("tp")
                if tp == "T8":
                    t8[(j["src"], j["M"], j["p0"])] = j
                elif tp == "T12":
                    t12[(j["src"], j["M"], j["p0"])] = j
                elif tp == "T10":
                    lk = j.get("link")
                    if lk and lk.get("ms_wait") is not None:
                        t1b += float(lk.get("t1_b", 0))
                        wait += float(lk["ms_wait"])
                        nlink += 1
                elif tp == "T3":
                    if j.get("kind") == "read" and j.get("M") == 512:
                        chunks[(j["req"], j["p0"])] = j["ms"]
            elif '"link_bytes"' in line and '"link_wait_ms"' in line:
                j = jrec(line)
                if j:
                    ls_b += float(j["link_bytes"])
                    ls_w += float(j["link_wait_ms"])
                    nls += 1
    steps = []
    for key in set(t8) & set(t12):
        M = key[1]
        if M > maxrows:
            continue
        u = t12[key].get("exp_union_tier")
        if not u:
            continue
        steps.append((M, sum(u["card"]), sum(u["t1"]), t8[key]["ms_body"]))
    return {"dir": d, "k": k, "tier1_gb": gb, "steps": steps, "body": (gb * 1e9 / nexp) if nexp else None, "t1_b": t1b, "wait_ms": wait, "n_link": nlink,
            "ls_b": ls_b, "ls_w": ls_w, "n_ls": nls, "chunks": chunks, "mhz": busy_mhz(d)}


def fit2(groups):
    """groups: {name: [(x1, x2, y)]}. Within-group (fixed effect) OLS of y on x1, x2. -> (b1, se1, b2, se2, r2, n, ng) or None"""
    X, y = [], []
    ng = 0
    for v in groups.values():
        if len(v) < 2:
            continue
        ng += 1
        m1 = statistics.mean(r[0] for r in v)
        m2 = statistics.mean(r[1] for r in v)
        my = statistics.mean(r[2] for r in v)
        for r in v:
            X.append((r[0] - m1, r[1] - m2))
            y.append(r[2] - my)
    n = len(y)
    if n - ng - 2 < 1:
        return None
    a = sum(x[0] * x[0] for x in X)
    b = sum(x[0] * x[1] for x in X)
    d = sum(x[1] * x[1] for x in X)
    det = a * d - b * b
    if det <= 1e-9 * max(a * d, 1e-12):
        return None
    p = sum(x[0] * t for x, t in zip(X, y))
    q = sum(x[1] * t for x, t in zip(X, y))
    b1 = (p * d - q * b) / det
    b2 = (a * q - b * p) / det
    res = [t - b1 * x[0] - b2 * x[1] for x, t in zip(X, y)]
    s2 = sum(e * e for e in res) / (n - ng - 2)
    ss = sum(t * t for t in y)
    return b1, (s2 * d / det) ** 0.5, b2, (s2 * a / det) ** 0.5, (1 - sum(e * e for e in res) / ss) if ss > 0 else 0.0, n, ng


def fit_route(legs, D):
    """-> (result dict or None, report lines)"""
    rep = []
    groups = {}
    for L in legs:
        by = {}
        for M, c, t, ms in L["steps"]:
            by.setdefault(M, []).append((c, t, ms))
        for M, v in by.items():
            if len(v) >= D["min_steps_per_group"]:
                groups[(L["dir"], M)] = v
    ks = sorted({L["k"] for L in legs if L["k"] > 0 and L["steps"]})
    out = {"k_levels": ks}
    if len(ks) < D["min_k_levels"]:
        return None, rep, out
    mean_t1 = {}
    for kk in ks:
        v = [r[2] for L in legs if L["k"] == kk for r in L["steps"]]
        mean_t1[kk] = statistics.mean(v)
    rep.append("REPORT K levels %s; mean tier-1 experts a step: %s" % (ks, ", ".join("K=%d %.1f" % (k, mean_t1[k]) for k in ks)))
    out["grow"] = all(mean_t1[ks[i]] < mean_t1[ks[i + 1]] for i in range(len(ks) - 1))
    f = fit2(groups)
    if f is None:
        return None, rep + ["REPORT fit: not enough steps or the two counts have no independent change"], out
    c, sec, l, sel, r2, n, ng = f
    out.update(t_card=c, t_card_se=sec, t_link=l, t_link_se=sel, r2=r2, n=n, groups=ng)
    rep.append("REPORT fit (a leg and a row count M = 1 constant): n %d steps, %d groups, R2 %.3f; t_link %.4f +- %.4f ms, t_card %.5f +- %.5f ms" % (n, ng, r2, l, sel, c, sec))
    for kk in ks:   # the slope of each K alone (is the cost linear in the tier-1 count?)
        g = {key: v for key, v in groups.items() if any(L["dir"] == key[0] and L["k"] == kk for L in legs)}
        fk = fit2(g)
        if fk:
            rep.append("REPORT slope of K=%-2d legs alone: t_link %.4f +- %.4f ms, t_card %.5f +- %.5f ms (%d steps)" % (kk, fk[2], fk[3], fk[0], fk[1], fk[5]))
            out.setdefault("by_k", {})[kk] = fk[2]
    for kk in ks:   # repeats of one K
        reps = [L for L in legs if L["k"] == kk]
        if len(reps) > 1:
            sl = []
            for L in reps:
                fk = fit2({key: v for key, v in groups.items() if key[0] == L["dir"]})
                if fk:
                    sl.append(fk[2])
            if len(sl) > 1:
                rep.append("REPORT repeats of K=%d: t_link %s" % (kk, ", ".join("%.4f" % s for s in sl)))
    cl = [(os.path.basename(L["dir"]), L["mhz"]) for L in legs if L["mhz"]]
    if cl:
        mm = statistics.mean(x[1] for x in cl)
        rep.append("REPORT busy SM clock of the legs: %s; spread %.1f %% (the fit uses the change inside a leg: the clock level of a leg is removed)" %
                   (", ".join("%s %.0f" % x for x in cl), 100.0 * (max(x[1] for x in cl) - min(x[1] for x in cl)) / mm))
    bodies = [L["body"] for L in legs if L["body"]]
    if bodies:
        out["body"] = statistics.median(bodies)
        rep.append("REPORT bytes of one tier-1 expert (the MiB freed of the demote lines / the experts; the slab size): %.0f; t_link as a copy rate if all of it were copy: %.2f GB/s" % (out["body"], out["body"] / (l * 1e6)) if l > 0 else "REPORT body bytes %.0f" % out["body"])
    # the b129 form on the read chunks (REPORT only: ms for 1 GB of tier-1 bytes, matched chunks)
    dl = [L for L in legs if L["chunks"] and L["tier1_gb"] > 0]
    if len({L["k"] for L in dl}) >= 2:
        common = set.intersection(*[set(L["chunks"]) for L in dl])
        if common:
            lo = min(dl, key=lambda L: L["k"])
            hi = max(dl, key=lambda L: L["k"])
            dm = statistics.mean(hi["chunks"][c_] for c_ in common) - statistics.mean(lo["chunks"][c_] for c_ in common)
            dg = hi["tier1_gb"] - lo["tier1_gb"]
            if dg > 0 and dm > 0:
                perexp = dm / dg * (out.get("body") or 0) / 1e9 if out.get("body") else None
                rep.append("REPORT b129 read-chunk form: K=%d against K=%d: %+.1f ms a 512-token chunk for %+.3f GB = %.1f ms a GB%s (a 512-token chunk is a read step, not a write step)" %
                           (hi["k"], lo["k"], dm, dg, dm / dg, (", %.4f ms an expert" % perexp) if perexp else ""))
    return out, rep, out


def stage_rate(legs):
    """-> (GB/s, line) or (None, why). The T10 link group first; the LS fields when no T10 group is there."""
    b = sum(L["t1_b"] for L in legs)
    w = sum(L["wait_ms"] for L in legs)
    if w > 0 and b > 0:
        return b / w / 1e6, "T10 link group: %d records, %.0f bytes, %.3f ms of host wait" % (sum(L["n_link"] for L in legs), b, w)
    b = sum(L["ls_b"] for L in legs)
    w = sum(L["ls_w"] for L in legs)
    if w > 0 and b > 0:
        return b / w / 1e6, "LS fields: %d lines, %.0f bytes, %.3f ms of host wait" % (sum(L["n_ls"] for L in legs), b, w)
    return None, "no link feed in the records (WP10c: link_wait_ms, link_bytes; T10 group link): the stage copy rate has no record"


def lane_rows(files, maxrows):
    out = []
    for f in files:
        for line in open(f, errors="replace"):
            if '"tp":"T10"' not in line:
                continue
            j = jrec(line)
            if not j or j.get("M", 0) > maxrows:
                continue
            c = j.get("cpu") or {}
            if c.get("rings", 0) > 0:
                out.append((c["rings"], max(0, (j.get("expert_picks") or {}).get("t2_host", 0)), c.get("ms", 0.0)))
    return out


def fit_open(rows, D):
    """ms = open * rings + t_pick * picks (no constant). -> (open, se, t_pick, r2, n) or None"""
    n = len(rows)
    if n < 3:
        return None
    a = sum(r[0] * r[0] for r in rows)
    b = sum(r[0] * r[1] for r in rows)
    d = sum(r[1] * r[1] for r in rows)
    det = a * d - b * b
    if det <= 1e-9 * max(a * d, 1e-12):
        return None
    p = sum(r[0] * r[2] for r in rows)
    q = sum(r[1] * r[2] for r in rows)
    o = (p * d - q * b) / det
    t = (a * q - b * p) / det
    res = [r[2] - o * r[0] - t * r[1] for r in rows]
    s2 = sum(e * e for e in res) / (n - 2)
    my = statistics.mean(r[2] for r in rows)
    ss = sum((r[2] - my) ** 2 for r in rows)
    return o, (s2 * d / det) ** 0.5, t, (1 - sum(e * e for e in res) / ss) if ss > 0 else 0.0, n


def put_rows(path, rows):
    """replace the rows of the keys in rows (a dict key -> row) in the jsonl file; the other rows stay"""
    keep = []
    if os.path.isfile(path):
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            try:
                if json.loads(line).get("key") in rows:
                    continue
            except ValueError:
                pass
            keep.append(line.rstrip("\n"))
    with open(path, "w", newline="\n", encoding="utf-8") as fh:
        for line in keep + [json.dumps(r) for r in rows.values()]:
            fh.write(line + "\n")


def opt(a, name, many=False, dflt=None):
    out = []
    while name in a:
        i = a.index(name)
        if many:
            j = i + 1
            while j < len(a) and not a[j].startswith("--"):
                out.append(a[j])
                j += 1
            del a[i:j]
        else:
            out.append(a[i + 1])
            del a[i:i + 2]
    return out if many else (out[-1] if out else dflt)


def main(argv):
    a = list(argv)
    if not a or a[0] in ("-h", "--help"):
        print(__doc__)
        return 3
    cmd = a.pop(0)
    D = data(opt(a, "--data"))
    out = opt(a, "--out")
    lane = opt(a, "--lane", many=True)
    if cmd != "fit":
        print("REFUSED: usage: route_probe.py fit LEGDIR... [--lane FILE...] [--out FILE]")
        return 3
    dirs = [x for x in a if os.path.isdir(x)]
    if not dirs:
        print("REFUSED: no leg folder in the arguments")
        return 3
    legs = [read_leg(d, D["write_step_max_rows"]) for d in dirs]
    legs = [L for L in legs if L["steps"] or L["t1_b"] or L["ls_b"]]
    ks = sorted({L["k"] for L in legs if L["k"] > 0})
    if len(ks) < D["min_k_levels"] and not lane:
        print("WAIT: %d of %d K levels in the leg folders (%s): no row yet" % (len(ks), D["min_k_levels"], ks))
        return 0
    rows, nov = {}, []
    K = D["keys"]
    U = D["units"]

    def row(name, val, basis):
        rows[K[name]] = {"kind": "calib_value", "key": K[name], "value": ("%.0f" % val) if name == "ref_bytes" else "%.6g" % val, "unit": U[name], "basis": basis}

    if len(ks) >= D["min_k_levels"]:
        res, rep, fo = fit_route(legs, D)
        if fo.get("body"):      # the body bytes of the engine, from the J2 measure itself: lane_map.py needs them for the field disk and LANE_BYTES (any engine, no ref_format table)
            row("ref_bytes", fo["body"], "route_probe.py: median bytes of one tier-1 expert slab of the legs (freed MiB / experts of the demote lines)")
        for line in rep:
            print(line)
        if res is None or "t_link" not in res:
            nov += [("t_link", "the fit has no result"), ("t_card", "the fit has no result")]
        else:
            tl = res["t_link"] / res["t_link_se"] if res["t_link_se"] > 0 else 0
            tc = res["t_card"] / res["t_card_se"] if res["t_card_se"] > 0 else 0
            basis = "route_probe.py fit: %d steps, %d groups, K levels %s, R2 %.3f" % (res["n"], res["groups"], res["k_levels"], res["r2"])
            if res["t_link"] > 0 and tl >= D["min_t_stat"] and (res["grow"] or not D["t_link_must_grow_with_k"]):
                row("t_link", res["t_link"], basis + ", t-stat %.1f" % tl)
            else:
                nov.append(("t_link", "slope %.4f ms, t-stat %.1f (need >= %.1f and > 0), tier-1 count grows with K: %s" % (res["t_link"], tl, D["min_t_stat"], res["grow"])))
            if res["t_card"] > 0 and tc >= D["min_t_stat"]:
                row("t_card", res["t_card"], basis + ", t-stat %.1f" % tc)
            else:
                nov.append(("t_card", "slope %.5f ms +- %.5f, t-stat %.1f (need >= %.1f and > 0)" % (res["t_card"], res["t_card_se"], tc, D["min_t_stat"])))
        g, why = stage_rate(legs)
        if g is None:
            nov.append(("stage_copy", why))
        else:
            row("stage_copy", g, "route_probe.py link feed (upper bound of the rate): " + why)
    else:
        print("WAIT: %d of %d K levels: t_link, t_card and the stage copy rate have no row yet" % (len(ks), D["min_k_levels"]))
    if lane:
        lr = lane_rows(lane, D["write_step_max_rows"])
        f = fit_open(lr, D)
        if f is None:
            nov.append(("cpu_open", "%d lane-ON write steps with rings > 0 (need 3 and independent rings and picks)" % len(lr)))
        else:
            o, se, t, r2, n = f
            print("REPORT cpu_open fit: %d steps, cpu.ms = %.4f * rings + %.4f * picks (R2 %.3f), open %.4f +- %.4f ms" % (n, o, t, r2, o, se))
            if o > 0 and se > 0 and o / se >= D["min_t_stat"]:
                row("cpu_open", o, "route_probe.py: %d lane-ON write steps, ms = open * rings + t_pick * picks, R2 %.3f, t-stat %.1f" % (n, r2, o / se))
            else:
                nov.append(("cpu_open", "open %.4f +- %.4f ms, t-stat %.1f (need >= %.1f and > 0)" % (o, se, o / se if se > 0 else 0, D["min_t_stat"])))
    else:
        nov.append(("cpu_open", "no lane-ON T10 file given (--lane): the cost of an empty ring has no record"))
    if out and rows:
        put_rows(out, rows)
    for k, r in rows.items():
        print("ROW %s = %s %s [%s]" % (k, r["value"], r["unit"], r["basis"]))
    for n_, why in nov:
        print("NO VERDICT %s: %s" % (K[n_], why))
    return 5 if nov else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
