#!/usr/bin/env python3
"""lane_map.py - the mapper from the calibration output to the lane rates (WP14, 29 Nov 2026; review W-B of REVIEW.wp6.md). ASD-STE100.
It writes the 7-field row STRATA_ONE_PAIR_LANE and STRATA_ONE_LANE_BYTES that engine/src/inkling2/ink_one_lane.h reads. The fields, the key names and the
producers are DATA (lane_map.json). No PC name, no model name and no value of a PC is in this file.
  lane_map.py t10 FILE...                              the T10 records of lane-ON write legs -> two calib_value rows (route keys cpu_gbps, cpu_row_ms) on stdout
  lane_map.py row --pair PAIRFILE [--pc PCFILE] [--model MODELFILE] [--engine ink] [--t10 FILE]... [--bytes N] [--assume NAME=V]... [--out FACTS]
                                                       the 7 fields + BYTES; rc 0 = all fields have a record; rc 5 = NO VERDICT (each missing field named with its exit check)
  lane_map.py decide ROW BYTES PICKS                   the auto rule (core/one_lane.hpp auto_on) for a row: prints on/off and the three costs
  lane_map.py probe KEY --pair PAIRFILE [...]          the form of CALIB_TOOL (ink_one_job.sh:125-131): one number on stdout, rc 5 and no output when the key has no value
Exit: 0 done; 4 done with an ASSUMED field (a test only: the output says ASSUMED, no facts file is written); 5 NO VERDICT; 3 input fault.
Rule: a value is written only from a record (VAL row of a pair or PC file, a T10 record, a model fact). A field with no producer is never filled with a default."""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def table(path=None):
    return json.load(open(path or os.path.join(HERE, "lane_map.json"), encoding="utf-8"))


def vals(path):
    """VAL rows of a one-pc-1 / one-pair-1 file -> {key: value text}; plain rows 'key value' too (the loader form)."""
    out = {}
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("VAL|"):
            p = line.split("|")
            if len(p) >= 3:
                out[p[1]] = p[2]
        elif line and not line.startswith(("#", "FORM|", "KEY|", "KIND|", "JOB|", "PROBES|", "MERGE|", "RECORD|", "NOVERDICT|")) and " " in line:
            k, v = line.split(" ", 1)
            out[k] = v.strip()
    return out


def t10_sums(path):
    """the sums of the T10 records of one leg. The rule of wp6/test/mk_b109_data.py: write steps (M <= 16); picks = max(0, t2_host); bytes = doorbell bytes; ms = cpu.ms."""
    rec = picks = 0
    ms = by = 0.0
    for ln in open(path, encoding="utf-8", errors="replace"):
        if '"tp":"T10"' not in ln:
            continue
        try:
            d = json.loads(ln.split("] ", 1)[1])
        except (ValueError, IndexError):
            continue
        if d.get("M", 0) > 16:
            continue
        rec += 1
        picks += max(0, d["expert_picks"]["t2_host"])
        ms += (d.get("cpu") or {}).get("ms", 0.0)
        by += (d.get("host_ram_bytes") or {}).get("expert_body_cpu_doorbell", 0)
    return {"records": rec, "picks": picks, "ms": ms, "bytes": by}


def t10_values(files):
    """pooled over the files -> {'r_cpu': bytes/ms, 't_row': ms a pick}; empty when the files hold no CPU time (a lane-OFF leg has bytes but the parent pool: see note)"""
    s = {"records": 0, "picks": 0, "ms": 0.0, "bytes": 0.0}
    for f in files:
        t = t10_sums(f)
        for k in s:
            s[k] += t[k]
    if s["ms"] <= 0 or s["picks"] <= 0 or s["bytes"] <= 0:
        return {}
    return {"r_cpu": s["bytes"] / s["ms"], "t_row": s["ms"] / s["picks"], "sums": s}


def model_bytes(tab, model_path, engine):
    b = tab["bytes"]
    fmt = (b["ref_format"] or {}).get(engine)
    if fmt is None or fmt not in b["bpw"]:
        return None, "no reference format for engine %s in lane_map.json" % engine
    f = vals(model_path)
    nums = [num(f.get(k)) for k in b["model_keys"]]
    if any(n is None for n in nums):
        return None, "the model file has no %s" % " or ".join(b["model_keys"])
    return int(round(b["matrices"] * nums[0] * nums[1] * b["bpw"][fmt] / 8.0)), "[E] %s bpw %s: %s" % (fmt, b["bpw"][fmt], b["source"].split(";")[0])


def build(tab, pair, pc, model, engine, t10_files, bytes_arg, assume):
    """-> (fields {name: (value, how)}, bytes (value, how) or None, missing [(name, why, exit check)], assumed [name])"""
    P = vals(pair) if pair else {}
    C = vals(pc) if pc else {}
    T = t10_values(t10_files) if t10_files else {}
    by = None
    if bytes_arg is not None:
        by = (int(bytes_arg), "given with --bytes")
    elif P.get("pair.lane.ref_bytes") is not None and num(P["pair.lane.ref_bytes"]):
        by = (int(num(P["pair.lane.ref_bytes"])), "pair.lane.ref_bytes of the pair file")
    elif model:
        v, why = model_bytes(tab, model, engine)
        by = (v, why) if v is not None else None
    out, missing, assumed = {}, [], []
    for f in tab["fields"]:
        n, got = f["name"], None
        if n == "r_link":
            v = num(P.get(f["pair_key"]))
            if v is not None:
                got = (v * f["scale"], f["pair_key"] + " of the pair file")
            elif C:
                key = f["pc_key_yes"] if C.get(f["pc_kind_verdict"]) == "YES" else f["pc_key_no"]
                v = num(C.get(key))
                if v is not None:
                    got = (v * f["scale"], key + " of the PC file (verdict " + f["pc_kind_verdict"] + "=" + str(C.get(f["pc_kind_verdict"])) + ")")
        elif n in ("r_cpu", "t_row"):
            v = num(P.get(f["pair_key"]))
            if v is not None:
                got = (v * f.get("scale", 1.0), f["pair_key"] + " of the pair file")
            elif T:
                got = (T[n], "T10 records of %d file(s): %d records, %d host picks, %.3f ms" % (len(t10_files), T["sums"]["records"], T["sums"]["picks"], T["sums"]["ms"]))
        elif n == "disk":
            v = num(C.get(f["pc_key"]))
            if v is not None and v > 0 and by is not None:
                got = (by[0] / (v * 1000.0), f["pc_key"] + " of the PC file with the body bytes")
        else:
            v = num(P.get(f["pair_key"]))
            if v is not None:
                got = (v, f["pair_key"] + " of the pair file")
        if got is None and n in assume:
            got = (assume[n], "ASSUMED by --assume (a test input, not a record)")
            assumed.append(n)
        if got is None:
            missing.append((n, f["producer"], f["red"]))
        else:
            out[n] = got
    if by is None:
        missing.append(("STRATA_ONE_LANE_BYTES", tab["bytes"]["producer"], tab["bytes"]["red"]))
    return out, by, missing, assumed


def fmt(v):
    return "%.6g" % v


def row_text(tab, fields):
    return ",".join(fmt(fields[f["name"]][0]) for f in tab["fields"])


def auto_decide(r, picks, nbytes):
    """the auto rule of core/one_lane.hpp auto_on (the test checks it against the real header). r = dict of the 7 fields."""
    if r["r_link"] <= 0 or r["r_cpu"] <= 0 or picks < 1.0 or nbytes <= 0:
        return -1, 0, 0, 0
    cpu = r["o_cpu"] + nbytes / r["r_cpu"] + (picks - 1.0) * r["t_row"]
    lnk = picks * r["t_link"]
    stg = nbytes / r["r_link"] + picks * r["t_card"]
    return (1 if cpu < min(lnk, stg) else 0), cpu, lnk, stg


def opt(a, name, many=False, dflt=None):
    out = []
    while name in a:
        i = a.index(name)
        out.append(a[i + 1])
        del a[i:i + 2]
    if many:
        return out
    return out[-1] if out else dflt


def main(argv):
    a = list(argv)
    if not a or a[0] in ("-h", "--help"):
        print(__doc__)
        return 3
    cmd = a.pop(0)
    tab = table(opt(a, "--map"))
    if cmd == "t10":
        v = t10_values(a)
        if not v:
            print("NO VERDICT: the T10 records hold no CPU time (no lane-ON write leg)")
            return 5
        for key, val, unit in (("pair.route.cpu_gbps", v["r_cpu"] / 1e6, "GB/s"), ("pair.route.cpu_row_ms", v["t_row"], "ms")):
            print(json.dumps({"kind": "calib_value", "key": key, "value": "%.6g" % val, "unit": unit}))
        return 0
    if cmd == "decide":
        f = [float(x) for x in a[0].split(",")]
        names = [x["name"] for x in tab["fields"]]
        r = dict(zip(names, f))
        on, cpu, lnk, stg = auto_decide(r, float(a[2]), int(a[1]))
        print("auto %s: cpu %.3f ms, link %.3f ms, stage %.3f ms" % ({1: "ON", 0: "OFF", -1: "NO VERDICT"}[on], cpu, lnk, stg))
        return 0 if on >= 0 else 5
    pair, pc, model = opt(a, "--pair"), opt(a, "--pc"), opt(a, "--model")
    engine, bytes_arg, out = opt(a, "--engine", dflt="ink"), opt(a, "--bytes"), opt(a, "--out")
    t10 = opt(a, "--t10", many=True)
    assume = {}
    for s in opt(a, "--assume", many=True):
        k, v = s.split("=", 1)
        assume[k] = float(v)
    if cmd == "probe":
        key = a[0]
        P = vals(pair) if pair else {}
        names = {f["job_key"]: f for f in tab["fields"]}
        if key in ("lane_rate_pcore", "lane_rate_ecore"):
            typ, role = opt(a, "--type"), opt(a, "--role", dflt="gu")
            core = "P" if key.endswith("pcore") else "E"
            v = P.get("pair.lane.%s.%s.%s.t1.gbps" % (typ, role, core)) if typ else None
        elif key == "split_count":
            v = P.get(tab["pair_vsplit_key"])
        elif key in names:
            fl, _, _, _ = build(tab, pair, pc, model, engine, t10, bytes_arg, {})
            v = fmt(fl[names[key]["name"]][0] / names[key].get("scale", 1.0)) if names[key]["name"] in fl else None
        else:
            print("REFUSED: unknown probe key %s" % key)
            return 3
        if v is None or num(v) is None:
            return 5
        print(v)
        return 0
    if cmd != "row" or not (pair or t10):
        print("REFUSED: usage: lane_map.py row --pair PAIRFILE [...] (or --t10 FILE)")
        return 3
    fl, by, missing, assumed = build(tab, pair, pc, model, engine, t10, bytes_arg, assume)
    for f in tab["fields"]:
        if f["name"] in fl:
            print("FIELD %-6s %-12s %s" % (f["name"], fmt(fl[f["name"]][0]), fl[f["name"]][1]))
    if by:
        print("FIELD BYTES  %-12d %s" % (by[0], by[1]))
    for n, why, red in missing:
        print("NO VERDICT %s: no record. Producer: %s. RED: %s" % (n, why, red))
    if out and not assumed:   # the facts file: plain rows (the loader form of strata_oc_load_kv); the lane row only when all 7 fields have a record
        with open(out, "w", newline="\n", encoding="utf-8") as fh:
            if not missing:
                fh.write("pair.lane.row %s\n" % row_text(tab, fl))
            if by:
                fh.write("pair.lane.ref_bytes %d\n" % by[0])
            for c in tab["carried"]:
                fh.write("%s %s\n" % (c["key"], c["value"]))
        print("wrote %s" % out)
    if missing:
        return 5
    print("STRATA_ONE_PAIR_LANE=%s" % row_text(tab, fl))
    print("STRATA_ONE_LANE_BYTES=%d" % by[0])
    if assumed:
        print("ASSUMED fields: %s: a test result, no facts file is written" % ",".join(assumed))
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
