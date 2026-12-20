#!/usr/bin/env python3
"""one_swap_driver.py - the pipe driver of the hot swap job (unit HS-KIT of HOTSWAP-DESIGN-F2-15dec.md section 6.1; 15 Dec 2026). ASD-STE100.
One driver for every family. The steps, the files, the bars and the keys of record are the data of a plan file (one/swap-<family>.json); this file holds no family name,
no PC name and no number of a family. It holds the engine pipe form only: GEN, SWAP_MODEL, SWAP_DRAFTER, QUIT (core/one_proto.hpp; ink_replay.py:32-37).
The engine is the Engine of the job library (joblib.py: QUIT + stdin EOF, then TERM, then KILL, each with a logged reason). The sha256 of a swap file, or the folder manifest
DATA.SHA256 of a pack directory or of a multi-shard model, is checked HERE, in the caller, with hashlib, before anything goes to the engine (F2 section 1.2 (c), F2-AMEND B4 a and S6).
The wire of a swap line (HOTSWAP-F2-AMEND-15dec.md B4 a, S6): SWAP_MODEL --model PATH [--model PATH ...] id=SHA16 (one --model for each shard, one --model for a pack directory),
SWAP_DRAFTER PATH id=SHA16. A path is percent-coded. The id is an optional tag of 16 hex; no word of the line holds 64 hex. The engine does its own cheap checks and hashes nothing.

  one_swap_driver.py get PLAN KEY      one value of the plan (a dotted key; a list prints one word a line; {root} and {job} are filled)
  one_swap_driver.py check PLAN        exit 0; exit 3 and the reasons: an UNVERIFIED row, a step with no file or no set, a missing key of the plan
  one_swap_driver.py plan PLAN         the dry plan: one line "DRY  step ..." for each step, then the bars
  one_swap_driver.py run PLAN OUT      start the engine, run the steps, write OUT/swap/ (plan.json, steps.jsonl, pc.json, engine.err, engine.json); exit 0, or 5 (a fault)
"""
import glob, hashlib, json, os, re, shutil, sys, time, urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
OPS = ("gen", "gen_set", "swap_model", "swap_drafter")
ZERO = "0" * 64


def load(p):
    return json.load(open(p, encoding="utf-8"))


def non_greedy(opts):
    """True when the options of a GEN line make the request not greedy or give it a penalty: the drafter fused step runs for a greedy request without a penalty only
    (core/one_serve_draft.hpp:166; core/one_sample.hpp:39-40: temperature <= 0 is greedy; the defaults of core/one_sample.hpp:26-32; the keys of core/one_proto.hpp:113,117-119). A value that is not a number counts as 0 (atof)."""
    kv = dict(w.split("=", 1) for w in (opts or "").split() if "=" in w)

    def num(k, d):
        try:
            return float(kv.get(k, d))
        except ValueError:
            return 0.0
    return num("temperature", 0.0) > 0.0 or num("penalty_repeat", 1.0) != 1.0 or num("penalty_freq", 0.0) != 0.0 or num("penalty_present", 0.0) != 0.0


def fill(plan, s):
    """{root} (ONE_IN of the environment, else the root of the plan), {job} (the folder of this file), {file:NAME} (the path of a file of the plan)"""
    s = s.replace("{root}", os.environ.get("ONE_IN") or plan["root"]).replace("{job}", HERE)
    return re.sub(r"\{file:([^}]*)\}", lambda m: fill(plan, plan["files"][m.group(1)].get("path") or plan["files"][m.group(1)]["dir"]), s)


def sha256_file(p):
    with open(p, "rb") as f:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(f, "sha256").hexdigest()
        h = hashlib.sha256()
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
        return h.hexdigest()


def sha16(o):
    return hashlib.sha256(json.dumps(o).encode()).hexdigest()[:16]      # the form of the answers key of ink_replay.py:458


def swaps_of(s):
    return [x for x in (s if s["op"].startswith("swap_") else None, s.get("swap_during")) if x]


# ---------------------------------------------------------------- the files of a swap: the caller check and the wire (F2-AMEND B4 a, S6)
# A file entry of the plan has one of three forms: {"path", "sha256"} (one file; the sha256 is in the plan), {"dir"} (a pack directory: the whole folder manifest, one --model),
# {"dir", "shards": [names]} (a multi-shard model: the shards that the plan names, one --model for each shard). The sha256 words of the two folder forms are in DATA.SHA256 of the folder.
def read_manifest(d):
    """-> {name: sha256} from the folder manifest d/DATA.SHA256 (the form of sha256sum: 64 hex, a space, a space or a star, the name); {} when it cannot be read"""
    out = {}
    try:
        for ln in open(os.path.join(d, "DATA.SHA256"), encoding="utf-8"):
            m = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", ln.rstrip("\r\n"))
            if m:
                out[m.group(2)] = m.group(1)
    except OSError:
        return {}
    return out


def targets(plan, f):
    """one file entry of the plan -> (the paths of the line, [(a file to hash, the sha256 that it must have)], why not)"""
    if "path" in f:
        p = fill(plan, f["path"])
        return [p], [(p, f["sha256"])], ""
    d = fill(plan, f["dir"])
    man = read_manifest(d)
    names = f.get("shards") or sorted(man)
    miss = [n for n in names if n not in man]
    if not man or miss:
        return [d], [], "the folder manifest %s gives no sha256 for: %s" % (os.path.join(d, "DATA.SHA256"), ", ".join(miss) or "any file")
    return ([os.path.join(d, n) for n in f["shards"]] if f.get("shards") else [d]), [(os.path.join(d, n), man[n]) for n in names], ""


def file_paths(plan, f):
    """the paths of one file entry that the job must be able to read: the file, or the folder manifest and the shards (or the folder of a pack)"""
    if "path" in f:
        return [fill(plan, f["path"])]
    d = fill(plan, f["dir"])
    return [os.path.join(d, "DATA.SHA256")] + ([os.path.join(d, n) for n in f["shards"]] if f.get("shards") else [d])


def tag_of(checks):
    """the id tag of a swap, 16 hex: the sha256 of the one file, or the sha256 of the sorted sha256 words of the files (the caller has verified each word)"""
    hs = sorted(w for _, w in checks)
    return hs[0][:16] if len(hs) == 1 else hashlib.sha256("\n".join(hs).encode()).hexdigest()[:16]


def swap_line(op, send, tag, extra=()):
    """the line of the engine pipe (core/one_proto.hpp): SWAP_MODEL --model PATH [--model PATH ...] [facts=PATH] [pair=PATH] [id=TAG], SWAP_DRAFTER PATH [kind=DKIND] [id=TAG]. A path is percent-coded (one_proto.hpp:45
    decodes it): a space never splits a word. No word of the line holds 64 hex."""
    q = [urllib.parse.quote(p, safe="/") for p in send]
    body = " ".join("--model " + x for x in q) if op == "swap_model" else q[0]
    kv = ["%s=%s" % (k, urllib.parse.quote(v, safe="/")) for k, v in extra if v]
    if tag:
        kv.append("id=" + tag)
    return "%s %s%s" % (op.upper(), body, (" " + " ".join(kv)) if kv else "")


# ---------------------------------------------------------------- check, get, plan
def check(plan_path):
    why = []
    try:
        txt = open(plan_path, encoding="utf-8").read()
    except OSError as ex:
        return ["cannot read the plan %s (%s)" % (plan_path, ex.__class__.__name__)]
    for w in ("UNVERIFIED", "[U]"):
        if w in txt:
            why.append("the plan has an %s row (a queued job holds none: CARD-KIT-RULES.md)" % ("UNVERIFIED" if w == "UNVERIFIED" else "[U]"))
    try:
        p = json.loads(txt)
    except ValueError as ex:
        return why + ["the plan %s is not JSON (%s)" % (plan_path, ex)]
    for k in ("root", "engine", "files", "sets", "pc", "bars", "state", "steps"):
        if k not in p:
            why.append("no key %s in the plan" % k)
    if why:
        return why
    for k in ("gran_row", "gran_owed", "vram_mid_boot_tol_chunks", "vram_reload_tol_chunks"):
        if k not in p["bars"]:
            why.append("no bars.%s in the plan (no default value)" % k)
    if "drafter" not in p["engine"]:
        why.append("no engine.drafter in the plan (true when the engine runs with a drafter: the rule of the hold request reads it)")
    for n, f in p["files"].items():
        if ("path" in f) == ("dir" in f):
            why.append("file %s: give path and sha256 (one file) or dir (a pack directory, or a folder with shards)" % n)
        elif "path" in f and not re.fullmatch(r"[0-9a-f]{64}", str(f.get("sha256"))):
            why.append("file %s: no sha256 of 64 hex" % n)
        elif "dir" in f and f.get("shards") is not None and not (isinstance(f["shards"], list) and f["shards"]):
            why.append("file %s: shards is not a list of file names" % n)
    for sname, s in p["sets"].items():
        if not s.get("dir") or not s.get("split"):
            why.append("set %s: give dir and split" % sname)
        if not re.fullmatch(r"[0-9a-f]{64}", str(s.get("manifest_sha256", ""))):
            why.append("set %s: manifest_sha256 must be 64 hex (not %s)" % (sname, s.get("manifest_sha256")))
    for s in p["steps"]:
        if s["op"] not in OPS:
            why.append("step %s: op %s is not one of %s" % (s.get("id"), s["op"], ", ".join(OPS)))
            continue
        if s["op"] in ("gen", "gen_set") and s.get("set") not in p["sets"]:
            why.append("step %s: no set %s" % (s["id"], s.get("set")))
        if s["op"] in ("gen", "gen_set") and p["engine"].get("drafter") and any(w.startswith("hold=") for w in (s.get("opts") or "").split()) and non_greedy(s["opts"]):
            why.append("step %s: a hold request on a job with a drafter must be greedy (temperature 0, no penalty): the fused step of the drafter does not run for another request (core/one_serve_draft.hpp:166)" % s["id"])
        if "max_tokens" in s and (s["op"] != "gen" or type(s["max_tokens"]) is not int or s["max_tokens"] <= 0):
            why.append("step %s: max_tokens must be a positive integer on a single gen" % s["id"])
        for x in swaps_of(s):
            if "path" not in x and x.get("file") not in p["files"]:
                why.append("step %s: the swap names no file of the plan (file %s)" % (s["id"], x.get("file")))
            if x.get("expect") not in ("SWAPOK", "SWAPERR", "refuse"):
                why.append("step %s: the swap has no expect (SWAPOK, SWAPERR or refuse)" % s["id"])
    return why


def get(plan_path, key):
    p = load(plan_path)
    if key == "@files":      # the paths that the job must be able to read: each file, each folder manifest and shard
        for f in p["files"].values():
            print("\n".join(file_paths(p, f)))
        return
    v = p
    for k in key.split("."):
        v = v[k]
    for x in (v if isinstance(v, list) else [v]):
        print(fill(p, x) if isinstance(x, str) else json.dumps(x))


def dry_plan(plan_path):
    p = load(plan_path)
    e = p["engine"]
    print("DRY  plan: %s, %d steps, engine %s %s" % (p.get("family"), len(p["steps"]), fill(p, e["bin"]), " ".join(fill(p, a) for a in e["args"])))
    for s in p["steps"]:
        sw = " + ".join("%s %s expect %s" % (x["op"], x.get("file") or x.get("path"), x["expect"]) for x in swaps_of(s))
        if s["op"].startswith("swap_"):
            print("DRY  step %s %s%s" % (s["id"], sw, " (the sha256 of the file is checked in the caller; a bad sha is refused and nothing goes to the engine)" if s["expect"] == "refuse" else ""))
        else:
            print("DRY  step %s %s set %s%s%s%s" % (s["id"], s["op"], s["set"], "" if s["op"] == "gen_set" else " #%d" % s["i"], (" opts " + s["opts"]) if s.get("opts") else "", (" + " + sw) if sw else ""))
    b = p["bars"]
    print("DRY  bars: counted in chunks of the granule vmm_gran_b of the STATE record (the PC row %s only when the record says 0); floor of the free VRAM in the middle of a model swap = vram_free_boot_mib less %s chunks; "
          "steady band = %s chunks; reload drift = %s chunks; STATE group %s keys %s; PC file %s/%s" % (b["gran_row"], b["vram_mid_boot_tol_chunks"], b["vram_reload_tol_chunks"], b["vram_reload_tol_chunks"], p["state"]["group"], ",".join(p["state"]["keys"]), fill(p, p["pc"]["dir"]), p["pc"]["glob"]))
    print("DRY  keys of record: %s; data of the plan: %d files, %d sets" % (json.dumps(p.get("record") or {}), len(p["files"]), len(p["sets"])))


# ---------------------------------------------------------------- run
class Fault(Exception):
    pass


class Pipe:
    """the lines of the engine, read one at a time from the list that Engine._read fills"""
    def __init__(self, e):
        self.e, self.cur = e, 0

    def next(self, timeout):
        end = time.time() + timeout
        while time.time() < end:
            if self.cur < len(self.e.lines):
                self.cur += 1
                return self.e.lines[self.cur - 1]
            if self.e.done.is_set():
                raise Fault("the engine ended (rc %s)" % self.e.p.poll())
            time.sleep(0.005)
        raise Fault("no line of the engine in %.0f s" % timeout)


def prep_swap(plan, spec):
    """the caller side of a swap: the sha256 check (one file) or the folder manifest check (a pack directory, shards) before drain. -> (line to send or None, record)"""
    rec = dict(op=spec["op"], file=spec.get("file"), verified=None, sent=False, word="refuse", reply="", sha_ms=0)
    extra = [(k, fill(plan, str(spec[k]))) for k in ("facts", "pair", "kind") if spec.get(k)]
    if "path" in spec:      # a probe line that goes to the engine as it is (a bad path): no caller check
        rec["sent"] = True
        return swap_line(spec["op"], [fill(plan, spec["path"])], "", extra), rec
    send, checks, why = targets(plan, plan["files"][spec["file"]])
    if why:
        rec["reply"] = why
        return None, rec
    if spec.get("sha") == "wrong":      # the plan forces a mismatch: the caller must refuse (the proof that the caller check works)
        checks = [(p, ZERO) for p, _ in checks]
    t0, bad = time.time(), []
    for p, w in checks:
        try:
            if sha256_file(p) != w:
                bad.append(p)
        except OSError as ex:
            rec["reply"] = "the caller cannot read %s (%s)" % (p, ex.__class__.__name__)
            return None, rec
    rec["sha_ms"], rec["verified"] = int(1000 * (time.time() - t0)), not bad
    if bad:
        rec["reply"] = "the sha256 of %d file(s) differs from the plan or the folder manifest, first %s" % (len(bad), bad[0])
        return None, rec
    rec["sent"] = True
    return swap_line(spec["op"], send, tag_of(checks), extra), rec


def finish_swap(rec, reply):
    rec["reply"] = reply or ""
    rec["word"] = reply.split()[0] if reply else "none"
    return rec


def run_gen(pipe, e, ids, mx, opts, swap, tmo):
    """one request; swap = (line, record) is sent after the first token (the request is active: the engine drains it, F2 finding F1) -> (tokens, reason, swap record)"""
    e.send("GEN %d%s %s" % (mx, (" " + opts) if opts else "", ",".join(str(i) for i in ids)))
    toks, reason, reply, sent = [], None, None, swap is None or swap[0] is None
    while reason is None or (not sent) or (swap and swap[0] and reply is None):
        if reason is not None and not sent:      # no token before DONE: the swap goes now
            e.send(swap[0]); sent = True
        ln = pipe.next(tmo)
        if ln.startswith("T "):
            toks.append(int(ln.split()[1]))
            if not sent:
                e.send(swap[0]); sent = True
        elif ln.startswith("DONE "):
            reason = ln.split()[5]
        elif ln.startswith(("SWAPOK", "SWAPERR")):
            reply = ln
        elif ln.startswith("ERR "):
            raise Fault("engine " + ln)
    return toks, reason, (None if swap is None else (finish_swap(swap[1], reply) if swap[0] else swap[1]))      # a swap that the caller refused has its own record


def read_set(plan, name):
    s = plan["sets"][name]
    d = fill(plan, s["dir"])
    mp = os.path.join(d, "manifest.json")
    got = sha256_file(mp)
    if got != s["manifest_sha256"]:
        raise Fault("the manifest %s has sha256 %s, the plan wants %s" % (mp, got[:16], s["manifest_sha256"][:16]))
    reqs = [q for q in load(mp)["requests"] if q["set"] == s["split"]]
    for q in reqs:
        q["ids"] = load(os.path.join(d, q["file"]))["ids"]
    return reqs


def read_pc(plan):
    d, rows, why = fill(plan, plan["pc"]["dir"]), {}, ""
    fs = sorted(glob.glob(os.path.join(d, plan["pc"]["glob"])))
    if len(fs) != 1:
        return dict(file=None, rows={}, why="%d files %s in %s (the job needs one PC file)" % (len(fs), plan["pc"]["glob"], d))
    for ln in open(fs[0], encoding="utf-8", errors="replace"):
        w = ln.rstrip("\n").split("|")
        if len(w) >= 4 and w[0] == "VAL" and w[1] in plan["pc"]["rows"]:
            try:
                rows[w[1]] = dict(value=float(w[2]), unit=w[3])
            except ValueError:
                pass
    return dict(file=fs[0], rows=rows, why="")


def run(plan_path, out):
    sys.path.insert(0, next(d for d in (os.environ.get("JL_DIR"), os.path.join(HERE, ".."), HERE) if d and os.path.isfile(os.path.join(d, "joblib.py"))))
    from joblib import Engine
    plan = load(plan_path)
    d = os.path.join(out, "swap")
    os.makedirs(d, exist_ok=True)
    shutil.copyfile(plan_path, os.path.join(d, "plan.json"))
    json.dump(read_pc(plan), open(os.path.join(d, "pc.json"), "w"), indent=1)
    eg = plan["engine"]
    env = dict(os.environ)
    if eg.get("set"):      # the rows of the set file of the plan: the engine env of the job (the job checked the file at G0)
        pre = tuple(eg["set"]["prefixes"])
        for ln in open(fill(plan, eg["set"]["file"]), encoding="utf-8"):
            if ln.startswith(pre) and "=" in ln:
                k, v = ln.rstrip("\r\n").split("=", 1)
                env[k] = v
    for w in eg.get("env") or []:
        k, v = w.split("=", 1)
        env[k] = v
    cmd = [fill(plan, eg["bin"])] + [fill(plan, a) for a in eg["args"]]
    e = Engine(cmd, env, os.path.join(d, "engine"), eg.get("proc"), os.path.join(d, "engine-stops.txt"))
    pipe, tmo, err, recs = Pipe(e), float(plan.get("step_s", 900)), None, []
    sets = {}
    try:
        while not pipe.next(float(eg["ready_s"])).startswith("READY "):
            pass
        with open(os.path.join(d, "steps.jsonl"), "w") as fo:
            for i, s in enumerate(plan["steps"]):
                r = dict(i=i, id=s["id"], op=s["op"], track=s.get("track"), swap=None)
                t0 = time.time()
                if s["op"].startswith("swap_"):
                    line, rec = prep_swap(plan, s)
                    if line:
                        e.send(line)
                        while True:
                            ln = pipe.next(tmo)
                            if ln.startswith(("SWAPOK", "SWAPERR")):
                                break
                            if ln.startswith("ERR "):
                                raise Fault("engine " + ln)
                        finish_swap(rec, ln)
                    r.update(rec)
                else:
                    if s["set"] not in sets:
                        sets[s["set"]] = read_set(plan, s["set"])
                    qs = sets[s["set"]] if s["op"] == "gen_set" else [sets[s["set"]][s["i"]]]
                    swap = prep_swap(plan, s["swap_during"]) if s.get("swap_during") else None
                    ans, fins = [], []
                    for q in qs:
                        # A probe can need more room than the reference replay (length precedes hold).
                        limit = s.get("max_tokens", q["max_tokens"])
                        toks, reason, srec = run_gen(pipe, e, q["ids"], limit, s.get("opts", ""), swap if q is qs[0] else None, tmo)
                        ans.append([q["file"], toks]); fins.append(reason)
                        r["swap"] = srec or r["swap"]
                    r.update(key=sha16(ans), finish=",".join(fins), n_tokens=sum(len(a[1]) for a in ans))
                r["ms"] = int(1000 * (time.time() - t0))
                fo.write(json.dumps(r) + "\n"); fo.flush()
                recs.append(r)
    except (Fault, OSError, KeyError, ValueError, IndexError) as ex:
        err = "%s: %s" % (ex.__class__.__name__, ex)
    how, rc = e.stop("end of the swap plan" if err is None else "fault of the driver")
    json.dump(dict(how=how, rc=rc, fault=err, steps=len(recs)), open(os.path.join(d, "engine.json"), "w"))
    print("DRIVER %s: %d of %d steps, engine %s rc %s%s" % ("fault" if err else "done", len(recs), len(plan["steps"]), how, rc, (" (%s)" % err) if err else ""))
    return 5 if err else 0


def main(a):
    if len(a) >= 2 and a[0] == "check":
        why = check(a[1])
        for w in why:
            print(w)
        return 3 if why else 0
    if len(a) >= 3 and a[0] == "get":
        get(a[1], a[2]); return 0
    if len(a) >= 2 and a[0] == "plan":
        dry_plan(a[1]); return 0
    if len(a) >= 3 and a[0] == "run":
        return run(a[1], a[2])
    print(__doc__); return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
