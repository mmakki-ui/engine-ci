#!/usr/bin/env python3
"""reserve_from_trace.py - unit KR (6 Dec 2026; FIXC/REPORT.md U4-a, line 40), moved to tools/one/calib/pair by U-B3a-4 (B0-59), which adds derive-dyn and check-dyn (DYNRES-DESIGN.md 3.1). ASD-STE100.
Gives the value of the data row pair.reserve_mib of a PC from the free card MiB in the traces of the legs. The rule is in OUTCOME-RULES.md section 3 (written before this code).
The tool reads files only. It writes nothing except the file of --json. No box contact. Python 3 standard library only.

Usage:
  reserve_from_trace.py derive [--guard MIB | --swap | --noswap] [--require-samples] [--json OUT] ERR [ERR ...]
  reserve_from_trace.py check  --value MIB [--guard MIB | --swap | --noswap] ERR [ERR ...]
  reserve_from_trace.py show   ERR [ERR ...]
  reserve_from_trace.py derive-dyn --s1 DIR [--s1 DIR] [--sn DIR:slots=S ...] [--ctx DIR:slots=S:tok=C ...] --ctx-base-tok C0 [--guard MIB] [--quantum MIB] [--knee-mib MIB] [--json OUT]
  reserve_from_trace.py check-dyn --pair F --model F --pc F [--guard MIB] [--drafter-kind KIND] --leg DIR:slots=S[:tok=C][:value=MIB][:swap=0|1][:drafter=KIND] [--leg ...]
ERR = the engine log (.err) of a leg. Next to it the tool looks for the readings after the load: <stem>.free.csv or free.csv (lines "epoch_seconds,free_mib": the sample file of the job) and snaps.jsonl
(the driver snaps: card_total_mib - card_used_mib). A leg with none of them has only the engine readings (a LOWER bound: the output says so).
derive: the value = ceil8(peak transient + guard). guard: --guard N (MiB), --swap = 16 (a drafter swap is in the product: ink_df2.cuh room check), --noswap = 0 (default).
check:  every leg has peak transient <= value - guard (ENOUGH row). Exit 1 when one leg is above.
Exit: 0 ok. 1 a check failed. 2 usage. 5 NO DATA (a file is absent or has no reading).
"""
import json, math, os, re, sys

GUARD_SWAP_MIB = 16.0
UNIT_MIB = 8
PRINT_MIB = 1.0          # vfree_mib has one decimal; the SW fields of [ink-df2] are whole MiB: a drop below this value is read as 0

RX_TRACE = re.compile(r"^\[ink-trace\] (\{.*\})\s*$")
RX_SW = re.compile(r"^\[ink-df2\] (\{.*\"tp\":\"SW\".*\})\s*$")
RX_SWAP = re.compile(r"^\[ink-swap\] (\{.*\})\s*$")
RX_PARAM = re.compile(r"^\[one-params\] (\{.*\"name\":\"STRATA_ONE_RESERVE_MIB\".*\})\s*$")
RX_FREE = re.compile(r"free_before_mib=(\d+) free_after_mib=(\d+)")
RX_REFUSED = re.compile(r"^\[ink-df2\] refused: card memory: .*?(\d+) MiB free, (\d+) MiB necessary")
RX_BAD = re.compile(r"out of memory|cudaErrorMemoryAllocation|^\[one-fault\]", re.I)


def ceil8(x):
    """round up to a multiple of 8 MiB; a value of 0 or less gives 8 (the row must be above 0: one_params.hpp pair.reserve_mib)"""
    return max(UNIT_MIB, int(math.ceil(round(x, 6) / UNIT_MIB)) * UNIT_MIB)


def jl(s):
    try:
        return json.loads(s)
    except ValueError:
        return None


def load_leg(err):
    """parse one engine log: T9 lines, T1 epoch, SW lines, swap records, refused swaps, reserve source line, E2 state, fault lines, drafter kind"""
    leg = {"err": err, "label": os.path.basename(err), "t9": [], "sw": [], "swaps": 0, "refused": [], "param": None, "e2_active": False, "bad": [], "oom": [], "fault": [], "epoch0": None, "t1_ms": None, "dr_param": None, "dr_kind_open": None, "t1_dsp": False}
    with open(err, "r", errors="replace") as f:
        for line in f:
            m = RX_TRACE.match(line)
            if m:
                d = jl(m.group(1))
                if d and d.get("tp") == "T9" and isinstance(d.get("vfree_mib"), (int, float)) and d["vfree_mib"] >= 0:
                    leg["t9"].append(d)
                elif d and d.get("tp") == "T1" and "epoch_ms" in d and "t_ms" in d and leg["epoch0"] is None:
                    leg["epoch0"] = d["epoch_ms"] / 1000.0 - d["t_ms"] / 1000.0
                    leg["t1_ms"] = d["t_ms"]
                    if d.get("dsp") == 1:
                        leg["t1_dsp"] = True
                continue
            m = RX_SW.match(line)
            if m:
                d = jl(m.group(1))
                r = RX_FREE.search(d.get("why", "")) if d else None
                if r:
                    leg["sw"].append({"t_ms": d.get("t_ms", 0.0), "use": float(r.group(1)) - float(r.group(2))})
                continue
            m = RX_SWAP.match(line)
            if m:
                d = jl(m.group(1))
                if d and d.get("why") != "armed" and (d.get("swap_ms", 0) or 0) > 0:
                    leg["swaps"] += 1
                continue
            m = RX_PARAM.match(line)
            if m:
                d = jl(m.group(1))
                if d:
                    leg["param"] = {"val": d.get("val"), "src": d.get("src")}
                continue
            if line.startswith("[one-params] "):
                d = jl(line[len("[one-params] "):])
                if d and d.get("name") == "STRATA_ONE_DRAFTER" and d.get("val"):
                    leg["dr_param"] = d["val"]
                elif d and d.get("tp") == "RESERVE_KIND" and d.get("kind"):
                    leg["dr_param"] = d["kind"]
                continue
            if line.startswith("[one-drafter] "):
                d = jl(line[len("[one-drafter] "):])
                if d and d.get("tp") == "OPEN" and d.get("kind"):
                    if leg["dr_kind_open"] is None or d["kind"] == "dflash2":
                        leg["dr_kind_open"] = d["kind"]
                continue
            m = RX_REFUSED.match(line)
            if m:
                leg["refused"].append({"free_mib": int(m.group(1)), "need_mib": int(m.group(2)), "short_mib": int(m.group(2)) - int(m.group(1))})
                continue
            if line.startswith("[ink-e2] active:"):
                leg["e2_active"] = True
            if RX_BAD.search(line) and not line.startswith("[ink-trace]"):
                leg["bad"].append(line.strip()[:160])
                (leg["fault"] if line.startswith("[one-fault]") else leg["oom"]).append(line.strip()[:160])
    leg["t9"].sort(key=lambda d: d.get("seq", 0))
    return leg


def readings(leg):
    """readings of free card MiB after the load, from the files next to the log: list of (epoch or None, free_mib)"""
    base = leg["err"]
    d = os.path.dirname(os.path.abspath(base))
    stem = os.path.abspath(base)
    stem = stem[:-4] if stem.endswith(".err") else stem
    out = []
    for p in (stem + ".free.csv", os.path.join(d, "free.csv")):
        if os.path.isfile(p):
            for line in open(p):
                a = line.strip().split(",")
                if len(a) == 2:
                    try:
                        out.append((float(a[0]), float(a[1]), "sample"))
                    except ValueError:
                        pass
            leg["samples_file"] = p
            break
    sn = os.path.join(d, "snaps.jsonl")
    if os.path.isfile(sn):
        for line in open(sn):
            x = jl(line)
            if x and "card_used_mib" in x and "card_total_mib" in x and "t" in x:
                out.append((float(x["t"]), float(x["card_total_mib"]) - float(x["card_used_mib"]), "snap"))
        leg["snaps_file"] = sn
    out.sort(key=lambda r: r[0])
    return out


def promotes(leg):
    return [d for d in leg["t9"] if d.get("ev") == "promote"]


def planned_mib(d):
    """planned card use of one T9 line, MiB. ev=promote: the bytes. ev=kv: the bytes are the copy size of the whole new card array and include the old rows (ink_e2.cuh:849-858, :874, :905), so only the share of the new rows is a growth: bytes * (kv_new - kv_old) / kv_new, 0 when kv_new is 0 or a field is missing. Other events: 0."""
    nb = (d.get("bytes", 0) or 0) / 1048576.0
    if d.get("ev") == "promote":
        return nb
    if d.get("ev") == "kv":
        old, new = d.get("kv_old"), d.get("kv_new")
        if not isinstance(old, (int, float)) or not isinstance(new, (int, float)) or new <= 0:
            return 0.0
        return nb * max(0, new - old) / new
    return 0.0


def unplanned_drop(leg):
    """largest drop of free card MiB between two T9 lines that the promote bytes, the planned KV growth (T9 ev=kv: the share of the new rows, see planned_mib) and the SW card use do not explain (OUTCOME-RULES 3.2)"""
    best, where = 0.0, None
    t9 = leg["t9"]
    for a, b in zip(t9, t9[1:]):
        planned = planned_mib(b)
        for s in leg["sw"]:
            if a.get("t_ms", 0) <= s["t_ms"] <= b.get("t_ms", 0):
                planned += s["use"]
        drop = a["vfree_mib"] - b["vfree_mib"] - planned
        if drop < PRINT_MIB:
            drop = 0.0
        if drop > best:
            best, where = drop, (a.get("seq"), b.get("seq"))
    return best, where


def late_drop(leg, rd):
    """OUTCOME-RULES 3.3. Late drop = free(base) - min(free of the later readings), floor 0, all from the SAME source (sample to sample, or snap to snap): the engine vfree_mib and nvidia-smi are not mixed.
    None with a reason when the leg has a swap (a planned use), no reading, or no way to put the readings after the load.
    Engine time goes onto the wall clock with the T1 line: wall = epoch_ms - t_ms of T1 + t_ms of the line. T1 is written after the drafter load and the msf2 allocation (A5 b6-n2-1.err lines 75-79):
    no reading before T1 is a base. Anchor = the later of T1 and the last promote that is after T1. Base = the first sample after the anchor.
    U-B3a-4i (ESC-G5-FAIL 2.4 item 4): the use at a later sample t is base - free(t) + the bytes (exp_b) of each T9 demote line that is after the base sample and not after t, because a demote after the base lifts the free value and hides that part of the use (run 4 leg n4: 118.0 shown, 301.8 real). The late drop is the largest use.
    LIMIT (REDACTED decision 10 Dec 08:50): a leg with any T9 ev=kv line (planned KV growth) keeps the OLD formula, base - min(later samples), with no demote credit, because the T9 kv line is logged after the card allocation, so the credit cannot be matched to the growth (run 4 legs k128 and cut8 would give 2107.8 and 289.8). The rule is blind to a leg with both a demote and a KV growth; no stored leg has both for N>1.
    Without a T1 line the samples cannot be aligned: only the driver snaps are used, snap to snap, the first snap is the base (the driver takes it after READY)."""
    if leg["swaps"] > 0:
        return None, "swap leg"
    if not rd:
        return None, "no reading"
    samples = [(t, f) for (t, f, k) in rd if k == "sample"]
    snaps = [f for (t, f, k) in rd if k == "snap"]
    if samples and leg["epoch0"] is not None and leg["t1_ms"] is not None:
        t_anchor = leg["epoch0"] + leg["t1_ms"] / 1000.0
        pr = [d for d in promotes(leg) if d.get("t_ms", 0) >= leg["t1_ms"]]
        if pr:
            t_anchor = leg["epoch0"] + pr[-1]["t_ms"] / 1000.0
        after = [(t, f) for (t, f) in samples if t > t_anchor]
        if len(after) < 2:
            return None, "fewer than 2 samples after the %s" % ("last promote" if pr else "T1 line")
        t_base, f_base = after[0]
        has_kv = any(d.get("ev") == "kv" for d in leg["t9"])
        dem = [] if has_kv else sorted((leg["epoch0"] + d.get("t_ms", 0) / 1000.0, d["exp_b"] / 1048576.0) for d in leg["t9"]
                     if d.get("ev") == "demote" and isinstance(d.get("exp_b"), (int, float)) and d["exp_b"] > 0 and leg["epoch0"] + d.get("t_ms", 0) / 1000.0 > t_base)
        use = max(f_base - f + sum(b for (td, b) in dem if td <= t) for (t, f) in after[1:])
        return max(0.0, use), "samples after the %s, %d readings" % ("last promote" if pr else "T1 line", len(after) - 1)
    if len(snaps) >= 2:
        return max(0.0, snaps[0] - min(snaps[1:])), "snaps only, %d readings" % (len(snaps) - 1)
    return None, "samples cannot be aligned (no T1 line) and fewer than 2 snaps"


def analyse(err):
    leg = load_leg(err)
    rd = readings(leg)
    pr = promotes(leg)
    up, upw = unplanned_drop(leg)
    ld, ldn = late_drop(leg, rd)
    leg.update({
        "promote_free": [d["vfree_mib"] for d in pr],
        "promote_min": min([d["vfree_mib"] for d in pr]) if pr else None,
        "unplanned_mib": up, "unplanned_at": upw, "late_mib": ld, "late_note": ldn,
        "readings": len(rd), "t9_lines": len(leg["t9"]),
        "peak_mib": max(up, ld or 0.0),
        "evidence": (len(leg["t9"]) > 0) or (ld is not None),
        "engine_only": ld is None,
    })
    return leg


def fmt(x):
    return "none" if x is None else ("%.1f" % x)


def say_leg(L):
    print("LEG %s: t9 %d, promote %d %s, reserve row %s, unplanned %s MiB, late %s (%s), readings %d, peak %.1f MiB%s%s" % (
        L["label"], L["t9_lines"], len(L["promote_free"]), "(free after: %s)" % ", ".join("%.1f" % v for v in L["promote_free"]) if L["promote_free"] else "(NO PROMOTE)",
        ("%s src %s" % (L["param"]["val"], L["param"]["src"])) if L["param"] else "none", fmt(L["unplanned_mib"]), (fmt(L["late_mib"]) + " MiB") if L["late_mib"] is not None else "none", L["late_note"], L["readings"], L["peak_mib"],
        " [engine readings only: lower bound]" if L["engine_only"] else "", " [bad lines: %d]" % len(L["bad"]) if L["bad"] else ""))
    for r in L["refused"]:
        print("REFUSED swap in %s: %d MiB free, %d MiB necessary, short %d MiB" % (L["label"], r["free_mib"], r["need_mib"], r["short_mib"]))


def parse_args(argv):
    o = {"guard": 0.0, "require_samples": False, "json": None, "value": None, "errs": []}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--guard":
            o["guard"] = float(argv[i + 1]); i += 1
        elif a == "--swap":
            o["guard"] = GUARD_SWAP_MIB
        elif a == "--noswap":
            o["guard"] = 0.0
        elif a == "--require-samples":
            o["require_samples"] = True
        elif a == "--json":
            o["json"] = argv[i + 1]; i += 1
        elif a == "--value":
            o["value"] = float(argv[i + 1]); i += 1
        elif a.startswith("--"):
            raise ValueError("unknown option " + a)
        else:
            o["errs"].append(a)
        i += 1
    if o["guard"] < 0 or o["guard"] > 1024:
        raise ValueError("guard out of range 0..1024")
    return o


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# U-B3a-4 (B0-59, DYNRES-DESIGN.md 3.1): derive-dyn and check-dyn. The dynamic rows pair.reserve.* from the free.csv of the K2 legs, and the check of every gate leg against
# reserve_mib(S_leg, C_leg) of the closed form (the same form as core/one_place.hpp one_reserve_calc). The three commands above are not changed.
# A leg is a folder DIR with free.csv (lines "epoch_seconds,free_mib") and, when the leg has it, an engine log (<name>.err, fresh.err or one *.err): with the log the anchor is the T1 line
# (late_drop as above); without it the anchor is the knee of the curve (below). ALIGN OK needs >= 10 samples after the anchor.
# Knee rule (no log): the series ends at its lowest sample (the later rise is the teardown); the anchor is the sample after the last sample above KNEE_MIB (the end of the load).
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
KNEE_MIB = 400.0         # the knee of the free curve: the load ends when free MiB falls below it; a value of the method, set with --knee-mib
ALIGN_MIN = 10           # samples after the anchor (ALIGN OK)
SATURATE_MIB = 8.0       # a leg with more slots that is not above the leg before it by more than this many MiB has saturated the graph set (K2: fn4 246 against fn2 248)


def find_err(d):
    base = os.path.basename(os.path.normpath(d))
    for n in (base + ".err", "fresh.err"):
        p = os.path.join(d, n)
        if os.path.isfile(p):
            return p
    for n in sorted(os.listdir(d)):
        if n.endswith(".err"):
            return os.path.join(d, n)
    return None


def knee_peak(series, knee):
    """series: free MiB in time order. Returns (peak, n_after, anchor_free) or None. The series ends at its last lowest sample (the end of the run lifts free again)."""
    if len(series) < 3:
        return None
    lo = min(series)
    end = len(series) - 1 - series[::-1].index(lo)
    s = series[:end + 1]
    above = [i for i, v in enumerate(s) if v > knee]
    if not above:
        return None
    a = above[-1] + 1
    if a >= len(s):
        return None
    return s[a] - min(s[a:]), len(s) - a - 1, s[a]


def active_drafter_kind(dk):
    """normalize active drafter kind: None when absent, empty, 'none', or 'off' (matches strata_oc_active_drafter_kind)."""
    if not dk:
        return None
    dk = str(dk).strip()
    if not dk or dk in ("none", "off"):
        return None
    return dk


def leg_drafter_kind(d, err_leg=None):
    """detect active drafter kind from leg side.txt and/or parsed engine error log."""
    sp = os.path.join(d, "side.txt")
    if os.path.isfile(sp):
        txt = open(sp, errors="replace").read()
        if re.search(r"(?:^|\s)--draft(?:=|\s+)off(?:\s|$)", txt):
            return "off"
        for rx in (r"(?:^|\s)STRATA_ONE_DRAFTER=([^\s]+)", r"(?:^|\s)INK_ONE_DRAFTER=([^\s]+)"):
            m = re.search(rx, txt)
            if m:
                return m.group(1).strip()
        has_df2_off = re.search(r"(?:^|\s)INK_DF2=0(?:\s|$)", txt) is not None
        has_df2_on = re.search(r"(?:^|\s)INK_DF2=1(?:\s|$)", txt) is not None
        has_nodsp_0 = re.search(r"(?:^|\s)INK_DF2_NO_DSPARK=0(?:\s|$)", txt) is not None
        has_nodsp_1 = re.search(r"(?:^|\s)INK_DF2_NO_DSPARK=1(?:\s|$)", txt) is not None
        if has_nodsp_1 or (has_df2_on and not has_nodsp_0):
            return "dflash2"
        if has_df2_off and has_nodsp_0:
            return "dspark"
    if err_leg is not None:
        if err_leg.get("dr_param"):
            return str(err_leg["dr_param"]).strip()
        if err_leg.get("sw"):
            return "dflash2"
        if err_leg.get("dr_kind_open"):
            return str(err_leg["dr_kind_open"]).strip()
        if err_leg.get("t1_dsp"):
            return "dspark"
    return None


def leg_dir(d, knee):
    """analyse one leg folder: {"label","peak","aligned","n_after","how","bad","drafter_kind"}"""
    d = d.rstrip("/\\")
    label = os.path.basename(d)
    err = find_err(d)
    out = {"label": label, "peak": None, "n_after": 0, "how": "none", "bad": [], "drafter_kind": None}
    if err is not None:
        L = analyse(err)
        out["bad"] = L["bad"]
        out["drafter_kind"] = leg_drafter_kind(d, L)
        rd = readings(L)
        samples = [(t, f) for (t, f, k) in rd if k == "sample"]
        if L["epoch0"] is not None and L["t1_ms"] is not None and samples:
            t_anchor = L["epoch0"] + L["t1_ms"] / 1000.0
            pr = [x for x in promotes(L) if x.get("t_ms", 0) >= L["t1_ms"]]
            if pr:
                t_anchor = L["epoch0"] + pr[-1]["t_ms"] / 1000.0
            after = [f for (t, f) in samples if t > t_anchor]
            out["n_after"] = max(0, len(after) - 1)
            out["peak"] = L["peak_mib"]
            out["how"] = "T1 line of %s" % os.path.basename(err)
            return out
        if L["evidence"]:
            out["peak"] = L["peak_mib"]
            out["how"] = "T9 lines of %s (no T1 line)" % os.path.basename(err)
    if out["drafter_kind"] is None:
        out["drafter_kind"] = leg_drafter_kind(d, None)
    p = os.path.join(d, "free.csv")
    if out["peak"] is None and os.path.isfile(p):
        ser = []
        for line in open(p):
            a = line.strip().split(",")
            if len(a) == 2:
                try:
                    ser.append(float(a[1]))
                except ValueError:
                    pass
        k = knee_peak(ser, knee)
        if k is not None:
            out["peak"], out["n_after"], out["how"] = k[0], k[1], "knee %.0f MiB of free.csv" % knee
    return out


def parse_leg(spec):
    """DIR[:slots=S][:tok=C][:value=MIB][:swap=0|1][:drafter=KIND] -> dict"""
    parts = spec.split(":")
    if len(parts) > 1 and len(parts[0]) == 1 and parts[1][:1] in ("\\", "/"):   # a drive letter of Windows: C:/dir
        parts = [parts[0] + ":" + parts[1]] + parts[2:]
    o = {"dir": parts[0], "slots": 1, "tok": None, "value": None, "swap": None, "drafter": None}
    for p in parts[1:]:
        k, _, v = p.partition("=")
        if k == "slots":
            o["slots"] = int(v)
        elif k == "tok":
            o["tok"] = int(v)
        elif k == "value":
            o["value"] = float(v)
        elif k == "swap":
            o["swap"] = int(v)
        elif k == "drafter":
            o["drafter"] = v
        else:
            raise ValueError("unknown leg field " + k)
    if o["slots"] < 1 or o["slots"] > 4096:
        raise ValueError("slots out of range")
    return o


def ceilq(x, q):
    return max(q, int(math.ceil(round(x, 6) / q)) * q)


def parse_dyn_args(argv):
    o = {"s1": [], "sn": [], "ctx": [], "legs": [], "guard": 0.0, "quantum": float(UNIT_MIB), "knee": KNEE_MIB, "ctx_base_tok": None, "pair": None, "model": None, "pc": None, "json": None, "drafter_kind": None}
    i = 0
    while i < len(argv):
        a = argv[i]
        v = argv[i + 1] if i + 1 < len(argv) else None
        if a in ("--s1", "--sn", "--ctx", "--leg"):
            o[{"--s1": "s1", "--sn": "sn", "--ctx": "ctx", "--leg": "legs"}[a]].append(parse_leg(v)); i += 1
        elif a == "--guard":
            o["guard"] = float(v); i += 1
        elif a == "--quantum":
            o["quantum"] = float(v); i += 1
        elif a == "--knee-mib":
            o["knee"] = float(v); i += 1
        elif a == "--ctx-base-tok":
            o["ctx_base_tok"] = int(v); i += 1
        elif a == "--drafter-kind":
            o["drafter_kind"] = v; i += 1
        elif a in ("--pair", "--model", "--pc", "--json"):
            o[a[2:]] = v; i += 1
        else:
            raise ValueError("unknown option " + a)
        i += 1
    if o["guard"] < 0 or o["guard"] > 1024 or o["quantum"] <= 0 or o["quantum"] > 4096:
        raise ValueError("guard or quantum out of range")
    return o


def cmd_derive_dyn(o):
    """--s1 DIR (one or more) --sn DIR:slots=S (two or more slots values) [--ctx DIR:slots=S:tok=C] --ctx-base-tok C0 --guard G --quantum Q. Prints the pair.reserve.* block."""
    if not o["s1"] or o["ctx_base_tok"] is None or o["ctx_base_tok"] < 1:
        print("derive-dyn: needs --s1 DIR and --ctx-base-tok C0 (the context that the legs ran with)")
        return 2
    q = o["quantum"]
    legs = {}
    for k in ("s1", "sn", "ctx"):
        for x in o[k]:
            r = leg_dir(x["dir"], o["knee"])
            if r["peak"] is None or r["n_after"] < ALIGN_MIN:
                print("NO DATA: leg %s: peak %s, %d samples after the anchor (need %d)" % (r["label"], r["peak"], r["n_after"], ALIGN_MIN))
                return 5
            r.update(x)
            legs[(k, x["dir"])] = r
            print("LEG %s [%s]: slots %d, peak %.1f MiB, %d samples after the anchor (%s)" % (r["label"], k, x["slots"], r["peak"], r["n_after"], r["how"]))
    base = ceilq(max(legs[("s1", x["dir"])]["peak"] for x in o["s1"]), q)
    cap, slot = 1, 0
    snl = sorted((legs[("sn", x["dir"])] for x in o["sn"]), key=lambda r: r["slots"])
    if snl:
        by = {}
        for r in snl:
            by[r["slots"]] = max(by.get(r["slots"], 0.0), r["peak"])
        ss = sorted(by)
        cap = ss[-1]
        for j, s in enumerate(ss):   # the first slots value that no larger value exceeds by more than SATURATE_MIB
            if all(by[t] <= by[s] + SATURATE_MIB for t in ss[j:]):
                cap = s
                break
        slot = 0 if cap <= 1 else ceilq(max(0.0, by[cap] - base) / (cap - 1), q) if by[cap] > base else 0
    step = 0
    for x in o["ctx"]:
        r = legs[("ctx", x["dir"])]
        if x["tok"] is not None and x["tok"] > o["ctx_base_tok"]:
            ref = base + (min(x["slots"], cap) - 1) * slot
            n = int(math.ceil((x["tok"] - o["ctx_base_tok"]) / float(o["ctx_base_tok"])))
            step = max(step, ceilq(max(0.0, r["peak"] - ref) / n, q) if r["peak"] > ref + q else 0)
    rows = [("pair.reserve.base_mib", base), ("pair.reserve.slot_mib", slot), ("pair.reserve.graph_cap_slots", cap), ("pair.reserve.ctx_base_tok", o["ctx_base_tok"]),
            ("pair.reserve.ctx_step_mib", step), ("pair.reserve.swap_guard_mib", int(o["guard"]))]
    for k, v in rows:
        print("%s %d" % (k, v))
    if o["json"]:
        json.dump({k: v for k, v in rows}, open(o["json"], "w"), indent=1)
    return 0


def load_rows(path):
    d = {}
    for line in open(path):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        a = s.split(None, 1)
        if len(a) == 2:
            d[a[0]] = a[1].strip()
    return d


def need_row(d, *keys, drafter_kind=None):
    dk = active_drafter_kind(drafter_kind)
    if dk:
        for k in keys:
            sk = "%s.%s" % (k, dk)
            if sk in d:
                return float(d[sk])
    for k in keys:
        if k in d:
            return float(d[k])
    raise KeyError(keys[0])


def has_row(d, *keys, drafter_kind=None):
    dk = active_drafter_kind(drafter_kind)
    if dk and any("%s.%s" % (k, dk) in d for k in keys):
        return True
    return any(k in d for k in keys)


def reserve_mib(pair, model, pc, n, c_max, c_alloc, i_t1, i_grow, i_swap, s_cap=0, drafter_kind=None):
    """the closed form of DYNRES-DESIGN.md 2.2 (the same as core/one_place.hpp one_reserve_calc); the rows are the files' rows with or without the prefix"""
    if drafter_kind is not None and str(drafter_kind).strip() != "":
        dk = active_drafter_kind(drafter_kind)
    else:
        dk = active_drafter_kind(model.get("m.drafter.kind") or model.get("drafter.kind") or pair.get("m.drafter.kind"))
    base = need_row(pair, "pair.reserve.base_mib", "reserve.base_mib", drafter_kind=dk)
    slot = need_row(pair, "pair.reserve.slot_mib", "reserve.slot_mib", drafter_kind=dk)
    cap = need_row(pair, "pair.reserve.graph_cap_slots", "reserve.graph_cap_slots", drafter_kind=dk)
    ctx0 = need_row(pair, "pair.reserve.ctx_base_tok", "reserve.ctx_base_tok", drafter_kind=dk)
    cstep = need_row(pair, "pair.reserve.ctx_step_mib", "reserve.ctx_step_mib", drafter_kind=dk)
    swap = need_row(pair, "pair.reserve.swap_guard_mib", "reserve.swap_guard_mib", drafter_kind=dk)
    t1 = need_row(model, "m.reserve.t1_stage_mib", "reserve.t1_stage_mib", drafter_kind=dk)
    kb = need_row(model, "m.reserve.kv_move_visit_kb", "reserve.kv_move_visit_kb", drafter_kind=dk)
    dslot = need_row(model, "m.reserve.drafter_slot_mib", "reserve.drafter_slot_mib", drafter_kind=dk)
    dstep = need_row(model, "m.reserve.drafter_kv_step_mib", "reserve.drafter_kv_step_mib", drafter_kind=dk)
    gran = need_row(pc, "pc.gpu.alloc_gran_mib", "gpu.alloc_gran_mib")
    boot = need_row(pc, "pc.gpu.reserve_boot_mib", "gpu.reserve_boot_mib") if has_row(pc, "pc.gpu.reserve_boot_mib", "gpu.reserve_boot_mib") else base
    mod = need_row(pair, "pair.reserve.base_mib_mod_floor", "reserve.base_mib_mod_floor", drafter_kind=dk) if has_row(pair, "pair.reserve.base_mib_mod_floor", "reserve.base_mib_mod_floor", drafter_kind=dk) else min(base, boot)
    s = max(1, n)
    if s_cap > 0:
        s = min(s, s_cap)
    seff = min(float(s), cap)
    g = base + (seff - 1) * slot
    mv = mod + max(s * max(0, c_alloc) * kb / 1024.0, dstep)
    steps = math.ceil(max(0.0, c_max - ctx0) / ctx0)
    raw = max(g, mv if i_grow else 0.0) + (s - 1) * dslot + (t1 if i_t1 else 0.0) + steps * cstep + (swap if i_swap else 0.0)
    return math.ceil(raw / gran - 1e-9) * gran


def cmd_check_dyn(o):
    """--pair F --model F --pc F --guard G [--drafter-kind KIND] --leg DIR:slots=S[:tok=C][:value=MIB][:swap=0|1][:drafter=KIND] ... Every leg: peak <= reserve_mib(S, C) - guard (ENOUGH); fewer than 10 samples after the anchor = NO DATA.
    value=MIB: the leg ran with this fixed row (a leg of the old rule); the check uses it in place of the closed form."""
    if not o["legs"] or not (o["pair"] and o["model"] and o["pc"]):
        print("check-dyn: needs --pair, --model, --pc and at least one --leg")
        return 2
    pair, model, pc = load_rows(o["pair"]), load_rows(o["model"]), load_rows(o["pc"])
    short = 0
    for x in o["legs"]:
        r = leg_dir(x["dir"], o["knee"])
        if r["peak"] is None:
            print("NO DATA: leg %s has no peak" % r["label"])
            return 5
        align = r["n_after"] >= ALIGN_MIN
        raw_dk = next(
            (v for v in (
                x["drafter"],
                r.get("drafter_kind"),
                o.get("drafter_kind"),
                model.get("m.drafter.kind") or model.get("drafter.kind"),
            ) if v is not None and str(v).strip() != ""),
            None,
        )
        tok = x["tok"] if x["tok"] is not None else int(need_row(pair, "pair.reserve.ctx_base_tok", "reserve.ctx_base_tok", drafter_kind=raw_dk))
        swap = x["swap"] if x["swap"] is not None else (1 if o["guard"] > 0 else 0)
        res = x["value"] if x["value"] is not None else reserve_mib(pair, model, pc, x["slots"], tok, 0, 0, 0, swap, drafter_kind=raw_dk)
        lim = res - o["guard"]
        ok = r["peak"] <= lim + 1e-9
        short += 0 if ok else 1
        print("ENOUGH %s: %s | peak %.1f MiB, reserve %.0f (%s) - guard %.0f = %.0f MiB; ALIGN %s (%d samples after the anchor, %s)" % (
            r["label"], "PASS" if ok else "SHORT", r["peak"], res, "row %g" % x["value"] if x["value"] is not None else "S=%d C=%d" % (x["slots"], tok), o["guard"], lim,
            "OK" if align else "FAIL", r["n_after"], r["how"]))
        if not align:
            print("NO DATA: leg %s has %d samples after the anchor (need %d)" % (r["label"], r["n_after"], ALIGN_MIN))
            return 5
    print("VERDICT: %s" % ("ENOUGH" if short == 0 else "SHORT"))
    return 1 if short else 0


def main(argv):
    if argv and argv[0] in ("derive-dyn", "check-dyn"):   # U-B3a-4 (B0-59)
        try:
            od = parse_dyn_args(argv[1:])
        except (ValueError, IndexError, KeyError) as e:
            sys.stderr.write("reserve_from_trace.py: %s\n" % e)
            return 2
        return cmd_derive_dyn(od) if argv[0] == "derive-dyn" else cmd_check_dyn(od)
    if len(argv) < 2 or argv[0] not in ("derive", "check", "show"):
        sys.stderr.write(__doc__)
        return 2
    cmd = argv[0]
    try:
        o = parse_args(argv[1:])
    except (ValueError, IndexError) as e:
        sys.stderr.write("reserve_from_trace.py: %s\n" % e)
        return 2
    if not o["errs"] or (cmd == "check" and (o["value"] is None or o["value"] <= 0)):
        sys.stderr.write("reserve_from_trace.py: no ERR file, or no --value above 0 for check\n")
        return 2
    legs = []
    for e in o["errs"]:
        if not os.path.isfile(e):
            print("NO DATA: %s is not a file" % e)
            return 5
        legs.append(analyse(e))
    for L in legs:
        say_leg(L)
    if cmd == "show":
        return 0
    if cmd == "derive":
        ev = [L for L in legs if L["evidence"]]
        if o["require_samples"]:
            miss = [L["label"] for L in legs if L["engine_only"]]
            if miss:
                print("NO DATA: no reading after the load (sample file or snaps) for: %s" % ", ".join(miss))
                return 5
        if not ev:
            print("NO DATA: no leg has a T9 line or a reading after the load")
            return 5
        peak = max(L["peak_mib"] for L in legs)
        top = max(legs, key=lambda L: L["peak_mib"])
        v0, v16, vg = ceil8(peak), ceil8(peak + GUARD_SWAP_MIB), ceil8(peak + o["guard"])
        lower = any(L["engine_only"] for L in legs)
        print("PEAK TRANSIENT %.1f MiB (leg %s)%s" % (peak, top["label"], "; LOWER bound: a leg has engine readings only" if lower else ""))
        print("VALUE guard %.0f: pair.reserve_mib %d (ceil8(%.1f + %.0f))" % (o["guard"], vg, peak, o["guard"]))
        print("VALUE guard 0: %d; guard 16: %d" % (v0, v16))
        print("RESERVE_MIB=%d" % vg)
        if o["json"]:
            json.dump({"peak_mib": peak, "top_leg": top["label"], "guard_mib": o["guard"], "value_mib": vg, "value_guard0": v0, "value_guard16": v16, "lower_bound": lower,
                       "legs": [{k: L[k] for k in ("label", "t9_lines", "promote_free", "unplanned_mib", "late_mib", "late_note", "readings", "peak_mib", "engine_only", "param", "refused")} for L in legs]},
                      open(o["json"], "w"), indent=1)
        return 0
    lim = o["value"] - o["guard"]
    bad = 0
    for L in legs:
        if not L["evidence"]:
            print("NO DATA: leg %s has no T9 line and no reading" % L["label"])
            return 5
        ok = L["peak_mib"] <= lim + 1e-9
        bad += 0 if ok else 1
        print("ENOUGH %s: %s | peak %.1f MiB, limit value %.0f - guard %.0f = %.0f MiB" % (L["label"], "PASS" if ok else "FAIL", L["peak_mib"], o["value"], o["guard"], lim))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
