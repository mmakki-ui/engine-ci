#!/usr/bin/env python3
"""one_calib.py - the writer of the PC file and the pair files, and the band test (WP14, 29 Nov 2026). ASD-STE100.
No PC name, no model name and no number of a PC is in this file: the probe table is DATA (calib_probes.json).
  one_calib.py pc   RECORDS_DIR OUT [--probes F] [--job NAME]       writes pc-<key>.txt (OUT is a file or a folder)
  one_calib.py pair TAG RECORDS_DIR OUT [--probes F] [--job NAME]   TAG names the pair (a-z, 0-9, -); writes pair-<key>-<tag>.txt
  one_calib.py band REF NEW [--probes F]                            E10 (d): each value of NEW inside its band of REF
  one_calib.py rows FILE                                            rows.tsv lines (name, class, word, text) for the job library
Exit: 0 written / PASS; 1 FAIL (band); 5 NO VERDICT (a missing probe or nothing to compare); 3 input fault.
Rules: a value is written only with a record name (file#sha16). A probe with no record gives a NOVERDICT row. Same records, same bytes
(no clock, no host name in the output; the rows are sorted).
"""
import glob, hashlib, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
FORM_PC, FORM_PAIR = "one-pc-1", "one-pair-1"


def sha16(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def seq(x):
    """a list, or a dict with the keys '0','1',... (a flat file after unflatten), as a list"""
    if isinstance(x, list):
        return x
    if isinstance(x, dict) and x and all(k.isdigit() for k in x):
        return [x[k] for k in sorted(x, key=int)]
    return []


def fmt(v):
    if isinstance(v, float):
        return ("%.6g" % v)
    return str(v).replace("|", "/").replace("\n", " ")


# ---- parsers: (path or dict) -> {key: (value, unit)}; an empty dict means the record has no data for the probe
def machine_dict(path):
    last = None
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            d = json.loads(line)
            if d.get("kind") == "machine":
                last = d
    return last


def p_machine_facts(m):
    out = {}
    cpu, mem = m.get("cpu") or {}, m.get("memory") or {}
    for k, v, u in (("pc.cpu.model", cpu.get("model"), ""), ("pc.cpu.threads", cpu.get("threads"), "n"), ("pc.cpu.cores", cpu.get("cores"), "n"),
                    ("pc.cpu.governor", cpu.get("governor"), ""), ("pc.power.cpu_governor", cpu.get("governor"), ""), ("pc.cpu.freq_driver", cpu.get("freq_driver"), ""),
                    ("pc.mem.total_gb", mem.get("total_gb"), "GB"), ("pc.mem.thp", mem.get("thp"), ""), ("pc.mem.hugepage_kb", mem.get("hugepage_kb"), "kB"),
                    ("pc.host.product", ((m.get("host") or {}).get("dmi") or {}).get("product_name"), "")):
        if v not in (None, ""):
            out[k] = (num(v) if u in ("n", "GB", "kB") else v, u)
    ck = cpu.get("core_kinds") or {}
    for kind in sorted(ck):
        out["pc.cpu.core_kind.%s.n" % kind] = (num(ck[kind].get("n")), "n")
        out["pc.cpu.core_kind.%s.cpus" % kind] = (ck[kind].get("cpus"), "")
    for i, g in enumerate(seq(m.get("gpus"))):
        if g.get("vram_mib") is not None:
            out["pc.gpu.%d.name" % i] = (g.get("name"), "")
            out["pc.gpu.%d.vram_mib" % i] = (num(g.get("vram_mib")), "MiB")
    return out


def p_machine_ram(m):
    out = {}
    for r in seq((m.get("measured") or {}).get("ram")):
        if num(r.get("threads")) and num(r.get("copy_gbps")) is not None:
            out["pc.ram.copy_gbps.t%d" % int(num(r["threads"]))] = (num(r["copy_gbps"]), "GB/s")
    return out


def p_machine_ssd(m):
    out = {}
    for r in seq((m.get("measured") or {}).get("ssd")):
        if r.get("direct") in (True, "True", "true", 1, "1") and num(r.get("mbps")) is not None:
            out["pc.ssd.mbps.qd%d" % int(num(r["qd"]))] = (num(r["mbps"]), "MB/s")
    return out


_H2D = re.compile(r"pcie_probe\s+(alloc|reg4k|regthp|page)\s*:(.*?)(?=pcie_probe|$)", re.S)
_SZ = re.compile(r"(\d+)\s*MB\s+([0-9.]+)\s*GB/s")


def p_pcie_text(text):
    out = {}
    for kind, rest in _H2D.findall(text):
        for mb, g in _SZ.findall(rest):
            out["pc.link.h2d.%s.mb%s_gbps" % (kind, mb)] = (float(g), "GB/s")
        m = re.search(r"flow[^0-9]*[0-9.]+\s*MB items\s+([0-9.]+)\s*GB/s", rest)
        if m:
            out["pc.link.h2d.%s.flow_gbps" % kind] = (float(m.group(1)), "GB/s")
    m = re.search(r"two streams[^:]*:\s*([0-9.]+)\s*GB/s", text)
    if m:
        out["pc.link.h2d.two_streams_gbps"] = (float(m.group(1)), "GB/s")
    m = re.search(r"alloc, GPU busy:\s*(\d+)\s*MB\s+([0-9.]+)\s*GB/s", text)
    if m:
        out["pc.link.h2d.alloc_gpu_busy.mb%s_gbps" % m.group(1)] = (float(m.group(2)), "GB/s")
    m = re.search(r"D2H alloc\s*(\d+)\s*MB:\s*([0-9.]+)\s*GB/s", text)
    if m:
        out["pc.link.d2h.alloc.mb%s_gbps" % m.group(1)] = (float(m.group(2)), "GB/s")
    return out


def p_machine_h2d(m):
    raw = ((m.get("measured") or {}).get("h2d") or {}).get("raw")
    return p_pcie_text(raw) if raw else {}


def rows_jsonl(path):
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            try:
                yield json.loads(line)
            except ValueError:
                pass


def p_lane_kern2(path):
    """the best cold row a (type, role, core class, threads) with the same bits as the reference kernel"""
    best = {}
    for r in rows_jsonl(path):
        if r.get("kind") != "lane_kern2" or r.get("hot") or r.get("same_bits") is not True:
            continue
        ms = num(r.get("ms_per_matrix_best"))
        if ms is None:
            continue
        k = (r["type"], r["role"], r["core"], int(r["threads"]))
        if k not in best or (ms, r["variant"]) < (best[k][0], best[k][1]):
            best[k] = (ms, r["variant"], num(r.get("gbps")))
    out = {}
    for (t, role, core, th), (ms, var, gb) in best.items():
        base = "pair.lane.%s.%s.%s.t%d" % (t, role, core, th)
        out[base + ".ms_per_matrix"] = (ms, "ms")
        out[base + ".variant"] = (var, "")
        if gb is not None:
            out[base + ".gbps"] = (gb, "GB/s")
    return out


def _lane_rb_role(recs, runs, role, key, fname):
    """-> {key: (value, unit)} for one role of the records of kind lane_rb, or {} (no value: the caller writes a NOVERDICT).
    The pair file holds ONE row for all type pairs, so the rule is the same for every pair: the candidates are the rb values that EVERY type pair measured
    (a duplicate line of the bench gets the time of the candidate that has the same job plan: the same jobs, the same work); the value is the candidate with the
    least SUM of ms over the type pairs (equal weight for each pair: the number of layers of each pair is not in the records); a tie goes to the least rb."""
    if not recs:
        return {}
    if len({(r.get("rows"), r.get("groups"), r.get("threads"), r.get("tail")) for r in recs}) != 1:   # records of two shapes in one file
        return {}
    if runs and len(recs) != int(sum(num(r.get("pairs")) or 0 for r in runs)):   # the bench stopped before the last type pair
        return {}
    sets = []
    for r in recs:
        s = {}
        for c in r.get("cands") or []:
            rb, ms = num(c.get("rb")), num(c.get("ms"))
            if rb is not None and ms is not None and ms > 0 and int(rb) == rb and rb > 0:
                s[int(rb)] = ms
        for d in r.get("dups") or []:
            rb, src = num(d.get("rb")), num(d.get("same_plan_as"))
            if rb is not None and src is not None and int(src) in s and int(rb) == rb and rb > 0:
                s[int(rb)] = s[int(src)]
        sets.append(s)
    common = set(sets[0])
    for s in sets[1:]:
        common &= set(s)
    if not common:
        return {}
    tot = {rb: sum(s[rb] for s in sets) for rb in common}
    best = min(common, key=lambda rb: (tot[rb], rb))
    lo, hi = min(common), max(common)
    edge = ""
    if len(common) >= 3 and best in (lo, hi):
        edge = "; the best value is the smallest candidate: a smaller value is not tested" if best == lo else "; the best value is the largest candidate"
    src = "%s: best rb %d of %d candidates (%s to %s), least sum of ms over %d type pairs%s" % (fname, best, len(common), lo, hi, len(recs), edge)
    return {key: (best, "rows"), key + ".source": (src, ""), key + ".state": ("MEASURED", "")}


def p_lane_rb(path):
    """the 2 rows pair.lane.rb_gu and pair.lane.rb_dn from the records of kind lane_rb (tools/one/calib/lane/lane_rb_bench.cpp).
    No value for any role when: the file holds two runs; a record of kind lane_rb_fault (the lane refused a job, a type has no row); a record with same_bits other than true (a parity fault)."""
    runs, by_role, bad = [], {"gu": [], "dn": []}, False
    for r in rows_jsonl(path):
        if r.get("kind") == "lane_rb_run":
            runs.append(r)
        elif r.get("kind") == "lane_rb_fault":
            bad = True
        elif r.get("kind") == "lane_rb" and r.get("role") in by_role:
            by_role[r["role"]].append(r)
            bad = bad or r.get("same_bits") is not True
    if bad or len(runs) > 1:
        return {}
    out = {}
    for role in ("gu", "dn"):
        out.update(_lane_rb_role(by_role[role], runs, role, "pair.lane.rb_" + role, os.path.basename(path)))
    return out


def p_calib_value(path):
    """the form of the new probes of the job: one JSON row {"kind":"calib_value","key":...,"value":...,"unit":...}"""
    out = {}
    for r in rows_jsonl(path):
        if r.get("kind") == "calib_value" and r.get("key") and r.get("value") not in (None, ""):
            out[r["key"]] = (num(r["value"]) if num(r["value"]) is not None else r["value"], r.get("unit", ""))
    return out


def p_calib_ab(path):
    """rows {"kind":"calib_ab","key":K,"arm":"on|off","rep":n,"read_ms":x}; the verdict of the switch (table "ab")"""
    arms, key = {"on": [], "off": []}, None
    for r in rows_jsonl(path):
        if r.get("kind") == "calib_ab" and r.get("arm") in arms and num(r.get("read_ms")) is not None:
            arms[r["arm"]].append(num(r["read_ms"])); key = r.get("key")
    if not key or min(len(v) for v in arms.values()) < _AB["min_reps"]:
        return {}
    return p_ab_verdict(key, arms["on"], arms["off"])


_CTX = {}


def ab_from_read_profile(path, record_switch):
    """the real rows of read-profile.jsonl (side string, requests with read_ms): -> (on_ms list, off_ms list); one value a row = the sum of read_ms of the files that every row of both arms holds"""
    rows = []
    for r in rows_jsonl(path):
        m = re.search(r"%s=(\d)" % re.escape(record_switch), r.get("side") or "")
        if m and isinstance(r.get("requests"), list):
            rows.append((m.group(1), {q["file"]: num(q.get("read_ms")) for q in r["requests"] if q.get("file") and num(q.get("read_ms")) is not None}))
    groups = {}
    for arm, d in rows:
        groups.setdefault(tuple(sorted(d)), []).append((arm, d))
    best = [g for g in groups.values() if {"0", "1"} <= {a for a, _ in g}]
    if not best:
        return [], []
    g = max(best, key=len)   # the rows of one request set (the same files), so the arms read the same work
    return ([sum(d.values()) for a, d in g if a == "1"], [sum(d.values()) for a, d in g if a == "0"])


def p_read_profile(path):
    on, off = ab_from_read_profile(path, _CTX["record_switch"])
    if len(on) < _AB["min_reps"] or len(off) < _AB["min_reps"]:
        return {}
    return p_ab_verdict(_CTX["key"], on, off)


def p_ab_verdict(key, on, off):
    m_on, m_off = sum(on) / len(on), sum(off) / len(off)
    gain = (m_off - m_on) / m_off if m_off else 0.0
    return {key: ("YES" if gain >= _AB["gain_rel"] and max(on) < min(off) else "NO", ""), key + ".gain_rel": (round(gain, 4), "")}


PARSERS = {  # name -> (reader, parser); reader: "machine" (dict of the last machine row), "text", "path"
    "machine_facts": ("machine", p_machine_facts), "machine_ram": ("machine", p_machine_ram), "machine_ssd": ("machine", p_machine_ssd),
    "machine_h2d": ("machine", p_machine_h2d), "pcie_text": ("text", p_pcie_text), "lane_kern2": ("path", p_lane_kern2),
    "lane_rb": ("path", p_lane_rb), "calib_value": ("path", p_calib_value), "calib_ab": ("path", p_calib_ab), "read_profile": ("path", p_read_profile)}


def run_parser(name, path):
    kind, fn = PARSERS[name]
    if kind == "machine":
        m = machine_dict(path)
        return fn(m) if m else {}
    if kind == "text":
        return fn(open(path, encoding="utf-8", errors="replace").read())
    return fn(path)


_AB = {"min_reps": 2, "gain_rel": 0.03}


def free_check(avail, total, table, load1=None, timed=None, max_load1=None):
    """-> list of reasons; an empty list = the box is free (table precondition)"""
    pc, why = table["precondition"], []
    if timed and os.path.exists(timed):
        why.append("a TIMED file exists (%s): a timed job runs" % timed)
    if total and avail / total < pc["min_avail_frac"]:
        why.append("MemAvailable %.1f of %.1f GB = %.2f, under %.2f" % (avail, total, avail / total, pc["min_avail_frac"]))
    lim = pc["max_load1"] if max_load1 is None else max_load1
    if load1 is not None and load1 > lim:
        why.append("load average 1 min %.2f, over %.2f" % (load1, lim))
    return why


def machine_free(path):
    m = machine_dict(path) or {}
    mem = m.get("memory") or {}
    a, t = num(mem.get("available_gb")), num(mem.get("total_gb"))
    if a is None or not t:
        return True, ""
    why = free_check(a, t, load_table())
    return (not why), "; ".join(why)


def load_table(path=None):
    t = json.load(open(path or os.path.join(HERE, "calib_probes.json"), encoding="utf-8"))
    _AB.update(t.get("ab") or {})
    return t


def run_probes(recdir, table, names):
    """-> (vals {key: (value, unit, record)}, records {name: sha16}, novs [(key, probe, why)])"""
    vals, recs, novs = {}, {}, []
    skipped = []
    for pid in names:
        pr = table["probes"][pid]
        if "derive" in pr:
            continue
        got = {}
        _CTX.update(record_switch=pr.get("record_switch", ""), key=(pr.get("keys") or [""])[0])
        for src in pr["sources"]:
            files = sorted(glob.glob(os.path.join(recdir, src["glob"])), reverse=True)
            for f in files:
                if src.get("guard") == "machine_free" and not machine_free(f)[0]:
                    skipped.append("%s: %s" % (os.path.basename(f), machine_free(f)[1]))
                    continue
                try:
                    d = run_parser(src["parser"], f)
                except (ValueError, KeyError, OSError):
                    d = {}
                if d:
                    got = {k: (v, u, os.path.basename(f)) for k, (v, u) in d.items()}
                    recs[os.path.basename(f)] = sha16(f)
                    break
            if got:
                break
        # a probe gives only the keys it declares or the prefixes it declares plus the extra rows of the same parser
        vals.update(got)
        for k in pr.get("keys", []):
            if k not in got:
                novs.append((k, pid, "no record with this value (sources: %s)" % ", ".join(s["glob"] for s in pr["sources"])))
        for p in pr.get("prefixes", []):
            if sum(1 for k in got if k.startswith(p["prefix"])) < p["min"]:
                novs.append((p["prefix"] + "*", pid, "fewer than %d values (sources: %s)" % (p["min"], ", ".join(s["glob"] for s in pr["sources"]))))
    for pid in names:  # derived verdicts, after the values
        d = table["probes"][pid].get("derive")
        if not d:
            continue
        a, b = vals.get(d["num"]), vals.get(d["den"])
        if not a or not b or not num(a[0]) or not num(b[0]):
            novs.append((d["key"], pid, "needs %s and %s" % (d["num"], d["den"])))
        else:
            vals[d["key"]] = (d["yes"] if num(a[0]) / num(b[0]) >= d["ratio"] else d["no"], "", "+".join(sorted({a[2], b[2]})))
    for sk in skipped:
        print("SKIP record (box not free when it was made): " + sk)
    return vals, recs, sorted(novs)


def key_from_machine(recdir, table):
    for f in sorted(glob.glob(os.path.join(recdir, "machine-*.jsonl")), reverse=True):
        m = machine_dict(f)
        if not m:
            continue
        dmi = (m.get("host") or {}).get("dmi") or {}
        vend, prod = dmi.get("sys_vendor") or "", dmi.get("product_name") or ""
        if not prod:
            continue
        al = table["pc_key"]["vendor_alias"]
        v = al.get(vend) or re.sub(r"[^a-z0-9]+", "", (vend.split() or ["pc"])[0].lower())
        words = [w for w in prod.lower().split() if w not in table["pc_key"]["drop_words"]]
        words = ["".join(c for c in w if c.isalnum()) for w in words]
        # a word and a number that follows it join (a name and a number that follows join)
        out, i = [], 0
        while i < len(words):
            if i + 1 < len(words) and words[i + 1].isdigit() and not words[i].isdigit():
                out.append(words[i] + words[i + 1]); i += 2
            else:
                out.append(words[i]); i += 1
        return "-".join([v] + out)
    return None


def render(form, key, job, probes_ids, vals, recs, novs, kind=None, plain=()):
    L = ["FORM|%s" % form, "KEY|%s" % key]
    if kind:
        L.append("KIND|%s" % kind)
    L.append("JOB|%s" % job)
    L.append("PROBES|%s" % ",".join(probes_ids))
    for r in sorted(recs):
        L.append("RECORD|%s|%s" % (r, recs[r]))
    for k in sorted(vals):
        v, u, rec = vals[k]
        L.append("VAL|%s|%s|%s|%s" % (k, fmt(v), u, rec))
    for k, pid, why in novs:
        L.append("NOVERDICT|%s|%s|%s" % (k, pid, why))
    for k in sorted(vals):   # plain rows for jl_pc_state: power.<name> <value>
        if k.startswith("pc.power."):
            L.append("power.%s %s" % (k[len("pc.power."):], fmt(vals[k][0])))
    for k in plain:   # plain rows 'key value' of the keys that the table lists in "plain" (the form of strata_oc_load_kv, one_calib.hpp:168-205: a VAL row does not reach the engine)
        if k in vals:
            L.append("%s %s" % (k, fmt(vals[k][0])))
    return "\n".join(L) + "\n"


def owner_rows():
    """the owner rows (Mo's limits) of the PC profile: DATA in lane_map.json; no row when the file is absent"""
    p = os.path.join(HERE, "lane_map.json")
    return json.load(open(p, encoding="utf-8")).get("owner_rows", []) if os.path.isfile(p) else []


def jobname(recdir, arg):
    if arg:
        return arg
    f = os.path.join(recdir, "JOB")
    return open(f).read().strip() if os.path.isfile(f) else "legacy-records"


def opt(a, name, dflt=None):
    if name in a:
        i = a.index(name)
        v = a[i + 1]
        del a[i:i + 2]
        return v
    return dflt


def main(argv):
    a = list(argv)
    if not a or a[0] in ("-h", "--help"):
        print(__doc__); return 3
    cmd = a.pop(0)
    table_path = opt(a, "--probes"); jarg = opt(a, "--job")
    if cmd in ("pc", "pair"):
        kind = a.pop(0) if cmd == "pair" else None
        if cmd == "pair" and not re.match(r"^[a-z0-9][a-z0-9-]*$", kind):
            print("REFUSED: the pair tag must hold a-z, 0-9 and - only"); return 3
        if len(a) != 2 or not os.path.isdir(a[0]):
            print("REFUSED: usage: one_calib.py %s%s RECORDS_DIR OUT" % (cmd, " KIND" if kind else "")); return 3
        recdir, out = a
        table = load_table(table_path)
        names = (table["modes"][cmd].get("tags") or {}).get(kind) or table["modes"][cmd]["probes"]   # a tag may name its own probe list (q4: lane_rb in place of lane)
        vals, recs, novs = run_probes(recdir, table, names)
        plain = [k for pid in names for k in table["probes"][pid].get("plain", [])]
        key = key_from_machine(recdir, table)
        if not key:
            print("NO VERDICT: no machine record with a product name in %s (the key of the PC is unknown)" % recdir); return 5
        text = render(FORM_PC if cmd == "pc" else FORM_PAIR, key, jobname(recdir, jarg), names, vals, recs, novs, kind, plain)
        if cmd == "pc":   # the owner rows of the PC profile (data: lane_map.json "owner_rows"; plain rows, the loader form of strata_oc_load_kv)
            text += "".join("%s %s\n" % (r["key"], r["value"]) for r in owner_rows())
        fn = "pc-%s.txt" % key if cmd == "pc" else "pair-%s-%s.txt" % (key, kind)
        if os.path.isdir(out):
            out = os.path.join(out, fn)
        with open(out, "w", newline="\n", encoding="utf-8") as f:
            f.write(text)
        print("wrote %s: %d values, %d NOVERDICT, %d records" % (out, len(vals), len(novs), len(recs)))
        return 0
    if cmd == "env":   # env PROBE ARM -> NAME=value for the leg (the core switch, AXIS 1)
        pr = load_table(table_path)["probes"][a[0]]
        print("%s=%s" % (pr["switch"], pr["arms"][a[1]])); return 0
    if cmd == "reader":   # reader NAME -> the state file path of NAME from the table (data); rc 5 and no output when the table has none
        v = (load_table(table_path).get("power_readers") or {}).get(a[0])
        if v:
            print(v); return 0
        return 5
    if cmd == "precheck":
        table = load_table(table_path)
        ml = opt(a, "--max-load1"); rec = opt(a, "--record"); timed = opt(a, "--timed"); l1 = opt(a, "--load1")
        mi, la = opt(a, "--meminfo", "/proc/meminfo"), opt(a, "--loadavg", "/proc/loadavg")
        if rec:
            m = (machine_dict(rec) or {}).get("memory") or {}
            avail, total, load1 = num(m.get("available_gb")), num(m.get("total_gb")), (float(l1) if l1 else None)
        else:
            kb = {l.split(":")[0]: int(l.split()[1]) for l in open(mi) if ":" in l and len(l.split()) > 1}
            avail, total = kb["MemAvailable"] / 1048576.0, kb["MemTotal"] / 1048576.0
            load1 = float(open(la).read().split()[0])
        why = free_check(avail or 0, total or 0, table, load1, timed, float(ml) if ml else None)
        if why:
            print("REFUSED: the box is not free: " + "; ".join(why)); return 3
        print("box free: MemAvailable %.1f of %.1f GB%s" % (avail, total, "" if load1 is None else ", load1 %.2f" % load1)); return 0
    if cmd == "band":
        if len(a) != 2:
            print("REFUSED: usage: one_calib.py band REF NEW"); return 3
        return band(a[0], a[1], load_table(table_path))
    if cmd == "ownvals":
        return own_vals(a[0])
    if cmd == "rows":
        for r in rows_for(a[0]):
            print("\t".join(r))
        return 0
    print("REFUSED: unknown command %s" % cmd); return 3


# ---- the band test (E10 d)
def unflatten(path):
    root = {}
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if " " not in line:
            continue
        k, v = line.split(" ", 1)
        cur = root
        parts = k.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
            if not isinstance(cur, dict):
                break
        else:
            cur[parts[-1]] = v
    return root


def load_vals(path):
    """-> {key: value}. A one-pc-1 file: the VAL rows. An old flat file of record (emu.pc_calibration/1): its machine.* block, through the same parsers."""
    first = open(path, encoding="utf-8").readline().strip()
    out = {}
    if first.startswith("FORM|"):
        for line in open(path, encoding="utf-8"):
            p = line.rstrip("\n").split("|")
            if p[0] == "VAL" and len(p) >= 5:
                out[p[1]] = num(p[2]) if num(p[2]) is not None else p[2]
        return out
    m = (unflatten(path).get("machine") or {})
    m["measured"] = m.get("measured") or {}
    flat = {"cpu": m.get("cpu") or {}, "memory": m.get("memory") or {}, "gpus": m.get("gpus") or {}, "measured": m["measured"], "host": m.get("host") or {}}
    for fn in (p_machine_facts, p_machine_ram, p_machine_ssd, p_machine_h2d):
        for k, (v, u) in fn(flat).items():
            out[k] = v
    return out


def band(ref, new, table):
    rv, nv = load_vals(ref), load_vals(new)
    rows, n_ok, n_bad = [], 0, 0
    for k in sorted(set(rv) & set(nv)):
        if any(k.startswith(s) for s in table["band_skip"]):
            continue
        a, b = rv[k], nv[k]
        if num(a) is None or num(b) is None:
            ok, why = (a == b), "text %s vs %s" % (a, b)
        else:
            rel = next((x["rel"] for x in table["bands"] if k.startswith(x["match"])), table["band_default_rel"])
            d = abs(num(b) - num(a)) / abs(num(a)) if num(a) else abs(num(b))
            ok, why = d <= rel, "ref %s new %s diff %.3f band %.3f" % (a, b, d, rel)
        n_ok, n_bad = n_ok + ok, n_bad + (not ok)
        rows.append("%s %s: %s" % ("IN " if ok else "OUT", k, why))
    print("\n".join(rows))
    only = sorted(set(rv) ^ set(nv))
    print("not compared (in one file only): %d" % len(only))
    if n_ok + n_bad == 0:
        print("band test: NO VERDICT (no value in both files)"); return 5
    print("band test: %s (%d in band, %d out)" % ("PASS" if n_bad == 0 else "FAIL", n_ok, n_bad))
    return 0 if n_bad == 0 else 1


def key_table(mode):
    """PREREQ-P1 v4 (architect 53): the own and the known-owed keys of a mode from calib_keys.json beside this file; None = the mode has no table (the old rule)"""
    p = os.path.join(HERE, "calib_keys.json")
    if not os.path.isfile(p):
        return None
    return json.load(open(p, encoding="utf-8")).get(mode)


def mode_of(path):
    for line in open(path, encoding="utf-8"):
        if line.startswith("FORM|"):
            return {"one-pc-1": "pc", "one-pair-1": "pair"}.get(line.rstrip("\n").split("|")[1])
    return None


def rows_for(path):
    out, nv, nval = [], 0, 0
    kt = key_table(mode_of(path))
    owed = {o["key"]: o for o in (kt or {}).get("owed", [])}
    have, owed_hit = set(), []
    for line in open(path, encoding="utf-8"):
        p = line.rstrip("\n").split("|")
        if p[0] == "NOVERDICT":
            nv += 1
            if p[1] in owed:      # a KNOWN-OWED key: a stated fact, not a fault (architect 53)
                owed_hit.append(p[1])
                out.append(("calib " + p[1], "info", "OWED", "probe %s: owed to %s (architect 53): %s; %s" % (p[2], owed[p[1]]["owner"], owed[p[1]]["reason"], p[3])))
            else:                 # an OWN key (or a key of no table) with no value: a fault
                out.append(("calib " + p[1], "fault", "NO VERDICT", "probe %s: %s" % (p[2], p[3])))
        elif p[0] == "VAL":
            nval += 1
            have.add(p[1])
    if kt is not None:
        for k in kt.get("own", []):
            if k not in have and not any(r[0] == "calib " + k for r in out):
                out.append(("calib " + k, "fault", "NO VERDICT", "own key of the mode with no value and no row (calib_keys.json; architect 53 point 1)"))
        out.append(("calib owed", "info", "OWED", "OWED %d: %s" % (len(owed_hit), " ".join(owed_hit) or "none")))
    out.append(("calib values", "info", "RECORD", "%d values written, %d NOVERDICT: %s" % (nval, nv, os.path.basename(path))))
    return out


def own_vals(path):
    """PREREQ-P1 v4: the VAL rows of the OWN keys only (key, value, record) for calib.json; a mode with no table = every VAL row"""
    kt = key_table(mode_of(path))
    own = None if kt is None else set(kt.get("own", []))
    for line in open(path, encoding="utf-8"):
        p = line.rstrip("\n").split("|")
        if p[0] == "VAL" and (own is None or p[1] in own):
            print("%s	%s	%s" % (p[1], p[2], p[4]))
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
