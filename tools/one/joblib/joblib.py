#!/usr/bin/env python3
"""joblib.py - the python half of the job library, first form (29 Nov 2026, desk\\inkling2\\EXIT\\joblib). ASD-STE100.
joblib.sh calls it; it loads score.py from its own folder (one copy of each check: the leg gate, the E2-active check, the crash row,
the leg class and the taint read are score.py functions). No PC or model constant is in this file: tags, paths and names are arguments.

  joblib.py legrow LEGDIR WHO L DRAFTS_ON     the leg gate + the E2-active line of one leg (env S789_RUN, S789_RUN_LONG, S789_E2,
                                              S789_M1, S789_LONG=1 on a long leg); LEGDIR/legrow.json; exit 0 ran, 1 the gate refused
  joblib.py e2check LEGDIR [LEGDIR ...]        "E2 ACTIVE ..." (exit 0) or "E2 NOT ACTIVE ..." (exit 1)
  joblib.py legclass LEGDIR                    "CLASS f th hw busy" (the form of ink_b138_uqk_r2.sh:335-351 leg_class)
  joblib.py taint OUT JOB INTRUDERS.jsonl      the rows of JOB -> OUT/taint.jsonl; one summary line
  joblib.py rehearse-record OUT TAR_SHA BIN_SHA "KIND ..."   OUT/rehearse.json (RWR R2): leg times, timeouts = factor x times,
                                              timeouts hit, missing records, the scorer run on the real records (rc, crash or not)
  joblib.py --selftest                         a fake engine of the real stop form (it ends only at stdin EOF after QUIT) + the commands

The engine driver for a job that owns the engine pipe (a swap or serve driver; ink_replay.py has its own copy of this form):
  from joblib import Engine; e = Engine(cmd, env, prefix, name, log); ...; how, rc = e.stop("reason")
  stop = QUIT, then close stdin and read stdout to EOF (ink_replay.py:241-262; ink_b136_swapdr_r3.sh:705-720), then TERM, then KILL;
  each step that is needed writes one line with its reason. An atexit hook stops an engine that an error path left (b136 r3 :662-667).
"""
import atexit, datetime, glob, hashlib, importlib.util, json, math, os, signal, subprocess, sys, tempfile, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))


def conf(key):
    """A key of lib.conf.json (data: engine and file names). No default: a missing key is a fault."""
    return json.load(open(os.environ.get("JL_CONF") or os.path.join(HERE, "lib.conf.json")))[key]


def sha256_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def score_mod():
    spec = importlib.util.spec_from_file_location("score_jl", os.path.join(HERE, "score.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["score_jl"] = m      # N2d (F3): python 3.14 reads sys.modules[cls.__module__] while score.py is run: without this line a KeyError 'score_jl' crashes the scorer
    try:
        spec.loader.exec_module(m)
    except BaseException:
        sys.modules.pop("score_jl", None)
        raise
    return m


# ---------------------------------------------------------------- the engine driver (the real stop form)
class Engine:
    LIVE = []

    def __init__(self, cmd, env=None, prefix=None, name=None, log=None, quit_s=20.0, term_s=10.0):
        self.name, self.log, self.quit_s, self.term_s = name or os.path.basename(cmd[0]), log, quit_s, term_s
        self.err = open(prefix + ".err", "wb") if prefix else subprocess.DEVNULL
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, env=env)
        self.lines, self.done = [], threading.Event()
        self.th = threading.Thread(target=self._read, daemon=True)
        self.th.start()
        Engine.LIVE.append(self)

    def _read(self):
        for b in self.p.stdout:
            self.lines.append(b.decode("utf-8", "replace").rstrip("\r\n"))
        self.done.set()

    def send(self, s):
        self.p.stdin.write(s.encode() + b"\n")
        self.p.stdin.flush()

    def note(self, s):
        line = "%s ENGINE STOP %s" % (datetime.datetime.now().strftime("%H:%M:%S"), s)
        if self.log:
            with open(self.log, "a") as f:
                f.write(line + "\n")
        return line

    def stop(self, reason="end of the driver"):
        """QUIT + stdin EOF, wait quit_s; then TERM (logged), wait term_s; then KILL (logged). -> (how, rc)"""
        if self.p.poll() is not None:
            how = "exited"
        else:
            for act in (lambda: self.send("QUIT"), self.p.stdin.close):
                try:
                    act()
                except (OSError, ValueError):
                    pass
            try:
                self.p.wait(timeout=self.quit_s)
                how = "quit"
            except subprocess.TimeoutExpired:
                self.note("(%s): no end %.0f s after QUIT + stdin EOF: TERM pid %d" % (reason, self.quit_s, self.p.pid))
                self.p.terminate()
                try:
                    self.p.wait(timeout=self.term_s)
                    how = "term"
                except subprocess.TimeoutExpired:
                    self.note("(%s): no end %.0f s after TERM: KILL pid %d" % (reason, self.term_s, self.p.pid))
                    self.p.kill()
                    self.p.wait()
                    how = "kill"
        self.done.wait(timeout=5)
        if self.err is not subprocess.DEVNULL:
            self.err.close()
        if self in Engine.LIVE:
            Engine.LIVE.remove(self)
        self.note("(%s): %s, rc %s" % (reason, how, self.p.returncode))
        return how, self.p.returncode


@atexit.register
def _stop_left_engines():
    for e in list(Engine.LIVE):
        try:
            e.stop("at exit: an error path left the engine")
        except Exception:
            pass


# ---------------------------------------------------------------- commands
def cmd_legrow(a):
    S = score_mod()
    d, who, L, on = a[0], a[1], int(a[2]), a[3] == "1"
    tags = os.environ.get("S789_RUN", "").split()
    if os.environ.get("S789_LONG") == "1":
        tags += os.environ.get("S789_RUN_LONG", "").split()
    e2t = os.environ.get("S789_E2", "").split()
    m1 = tuple((os.environ.get("S789_M1") or " ".join(S.M1_SHIPPED_DEFAULT)).split())
    errs = sorted(glob.glob(os.path.join(d, "*.err")))
    ok, text, m = S.leg_gate(os.path.join(d, conf("replay_log")), errs[0] if errs else "", who, L, on, tags, e2t, m1, adapt=os.environ.get("S789_ADAPT") == "1")
    rec = dict(ok=ok, text=text, who=who, L=L, drafts_on=on, tags=tags)
    lab = os.path.basename(os.path.normpath(d))
    print("    %s: %s" % (lab, text if ok else "LEG GATE: " + text))
    if who == "B" and "e2" in e2t:
        e = S.e2_state(errs)
        rec["e2"] = e
        print("    %s: %s" % (lab, e["why"]))
        ok = ok and e["ok"]
    json.dump(rec, open(os.path.join(d, "legrow.json"), "w"), indent=1)
    return 0 if ok else 1


def cmd_e2check(a):
    S = score_mod()
    errs = [f for d in a for f in sorted(glob.glob(os.path.join(d, "*.err")))]
    e = S.e2_state(errs)
    print(e["why"])
    return 0 if e["ok"] else 1


def cmd_legclass(a):
    S = score_mod()
    lv = S.leg_vals(sorted(glob.glob(os.path.join(a[0], "*.env.gpu"))))
    if not lv.get("busy"):
        print("NONE - - - 0"); return 0
    print("%s %.1f %.1f %d %d" % (lv["cls"], lv["f"], lv["th"], lv["hw"], lv["busy"]))
    return 0


def cmd_taint(a):
    S = score_mod()
    out, job, src = a[0], a[1], a[2]
    have = set()
    dst = os.path.join(out, "taint.jsonl")
    if os.path.exists(dst):
        for l in open(dst):
            try:
                have.add(json.loads(l).get("id"))
            except ValueError:
                pass
    n = 0
    try:
        with open(dst, "a") as f:
            for l in open(src, encoding="utf-8", errors="replace"):
                try:
                    r = json.loads(l)
                except ValueError:
                    continue
                if r.get("timed_job") == job and r.get("kind") in ("intruder", "taint") and r.get("id") not in have:
                    f.write(json.dumps(r) + "\n"); have.add(r.get("id")); n += 1
    except OSError as ex:
        print("taint: the timed watch file %s is not read (%s)" % (src, ex)); return 0
    legs = [(l["label"], l["t0"], l["t1"]) for l in S.read_legs_tsv(out)]
    print(S.taint_read([dst], job, legs)["text"])
    return 0


def cmd_rehearse_record(a):
    S = score_mod()
    out, tar, binsha = a[0], a[1], a[2]
    kinds = (a[3] if len(a) > 3 else "").split()
    fac = S.rv("rehearse", "timeout_factor", default=1.5)
    legs = S.read_legs_tsv(out)
    secs = {l["label"]: l["secs"] for l in legs}
    tmo = {k: int(math.ceil(fac * v)) for k, v in secs.items()}
    # N5f (30 Nov 13:50, fault of ink-one-rehearse-17): a leg has a record when it has the replay log OR it is an N leg whose answers key the one scorer reads (S.one_leg: the F4 rule, leg.log PASS line or
    #   ms-legs.jsonl measure.answers_sha16). One reader, no second copy.
    def _has_record(d):
        if os.path.exists(os.path.join(d, conf("replay_log"))):
            return True
        k = os.path.basename(d).split("-")[0]
        k = k[2:] if k.startswith("rh") else k
        if os.path.basename(os.path.dirname(d)) != "legs" or not hasattr(S, "one_leg") or not (len(k) > 1 and k[0] == "n" and k[1].isdigit()):
            return False      # only an N leg (kind N2, N4: label rhn2-ref, n2-ref) has the F4 form; a replay leg with no ink-replay.jsonl is still missing
        try:
            lg = S.one_leg(out, os.path.basename(d), S)
        except Exception:
            return False
        return bool(lg) and lg.get("key") is not None
    missing = [os.path.basename(d) for d in glob.glob(os.path.join(out, "legs", "*")) + glob.glob(os.path.join(out, "leg"))
               if os.path.isdir(d) and not _has_record(d)]
    hits = [l["label"] for l in legs if l["rc"] in (124, 137)]
    try:
        res = S.score_any(out)
        sc = dict(ran=True, crash=None, exit=res["exit"], word=res["word"])
    except S.ToolFault as ex:
        sc = dict(ran=True, crash=None, exit=5, word="NO VERDICT (tool fault: %s)" % ex)
    except Exception as ex:   # a scorer crash on real records: the rehearsal says so (prestage_check line 1 refuses it)
        sc = dict(ran=True, crash="%s: %s" % (type(ex).__name__, ex), exit=5, word="NO VERDICT (scorer crash)")
    rec = dict(kind="rehearse", tool="joblib.py v%d" % 1, made=datetime.datetime.now().isoformat(timespec="seconds"), out=out, tar_sha=tar, bin_sha=binsha,
               kinds_wanted=kinds, kinds_ran=sorted(secs), kinds_missing=[k for k in kinds if k not in secs], leg_seconds=secs, timeout_factor=fac,
               timeouts_s=tmo, timeouts_hit=hits, missing_records=missing, scorer=sc,
               ok=bool(secs) and not hits and not missing and not sc["crash"] and not [k for k in kinds if k not in secs] and not [l for l in legs if l["rc"] != 0 and l["kind"] != "other"])
    # decision E (section 122): the record is bound to the library pin and the binary: pin_sha = sha256 of JOBLIB.SHA256, binary_sha = the binary sha of the build-pass file, kinds = the leg kinds
    #   (8K, 64K, N2, FAULT, ...) whose EVERY leg ended as designed (rc 0; a fault leg, kind other, rc 2). The tar sha stays a fact in the record, not a test.
    def _kk(lab):
        k = lab.split("-")[0]
        return (k[2:] if k.startswith("rh") else k).upper()
    badk = {_kk(l["label"]) for l in legs if not (l["rc"] == 0 or (l["kind"] == "other" and l["rc"] == 2))}
    rec["pin_sha"] = sha256_file(os.path.join(HERE, "JOBLIB.SHA256"))
    rec["binary_sha"] = binsha
    rec["kinds"] = sorted({_kk(l["label"]) for l in legs} - badk)
    json.dump(rec, open(os.path.join(out, "rehearse.json"), "w"), indent=1)
    bykind = {}   # the kind of a rehearsal leg = its first label word without "rh" (rh8k -> 8K, rhv1 -> V1, rhlong -> LONG, rh128k -> 128K, rhstop -> STOP)
    for k, v in tmo.items():
        kk = k.split("-")[0]
        kk = (kk[2:] if kk.startswith("rh") else kk).upper()
        bykind[kk] = max(bykind.get(kk, 0), v)
    rec["timeouts_by_kind_s"] = bykind
    json.dump(rec, open(os.path.join(out, "rehearse.json"), "w"), indent=1)
    with open(os.path.join(out, "timeouts.env"), "w") as f:
        f.write("# timeouts = %.1f x the rehearsal leg time (RWR R2), the largest leg of each kind; %s\n" % (fac, out))
        for k, v in sorted(bykind.items()):
            f.write("JL_TMO_%s=%d\n" % (k, v))
    print("REHEARSE %s: %d leg kinds ran, %d missing, %d timeouts hit, %d missing records, scorer %s%s -> %s/rehearse.json" % (
        "PASS" if rec["ok"] else "FAIL", len(secs), len(rec["kinds_missing"]), len(hits), len(missing), sc["word"], (" CRASH " + sc["crash"]) if sc["crash"] else "", out))
    return 0 if rec["ok"] else 1


# ---------------------------------------------------------------- self-test
FAKE = r'''
import os, signal, sys, time
mode = os.environ.get("FAKE_MODE", "real")
if mode == "noterm":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
sys.stdout.write("READY 32768 stop hold holdb\n"); sys.stdout.flush()
quit_seen = False
for line in sys.stdin:
    line = line.strip()
    if line == "QUIT":
        quit_seen = True            # the real form: QUIT marks the end, the engine ends at stdin EOF
        continue
    if line.startswith("GEN"):
        sys.stdout.write("T 101\nDONE 1 3 1.0 0.0 length 0 0 0\n"); sys.stdout.flush()
        if mode == "segv":
            os.kill(os.getpid(), signal.SIGSEGV)
if mode in ("noeof", "noterm"):
    while True:
        time.sleep(1)
sys.exit(0 if quit_seen else 2)
'''


def selftest():
    ok, bad = [], []

    def t(c, what):
        (ok if c else bad).append(what); print("%s %s" % ("ok  " if c else "BAD ", what))
    T = tempfile.mkdtemp(prefix="joblib-st-")
    fk = os.path.join(T, "fake_engine.py"); open(fk, "w").write(FAKE)
    log = os.path.join(T, "stops.log")
    env = dict(os.environ)
    # 1. the b136 / b142 fault form: QUIT with no stdin EOF leaves the real-form engine alive (the rc 124 of 29 Nov)
    p = subprocess.Popen([sys.executable, fk], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
    p.stdout.readline(); p.stdin.write(b"QUIT\n"); p.stdin.flush()
    try:
        p.wait(timeout=2); alive = False
    except subprocess.TimeoutExpired:
        alive = True
    t(alive, "fake engine (real form): QUIT without stdin EOF -> still alive after 2 s (the b136 / b142 driver hang)")
    p.stdin.close(); p.wait(timeout=5)
    t(p.returncode == 0, "fake engine: stdin EOF after QUIT -> rc 0")
    # 2. Engine.stop: QUIT + EOF ends the real form
    e = Engine([sys.executable, fk], env, os.path.join(T, "e1"), "fake", log, quit_s=5, term_s=3)
    time.sleep(0.3); e.send("GEN 1 1,2,3"); time.sleep(0.3)
    how, rc = e.stop("test 1")
    t(how == "quit" and rc == 0 and "DONE 1 3 1.0 0.0 length 0 0 0" in e.lines, "Engine.stop on the real form: quit, rc 0, the stdout read to EOF (%s %s)" % (how, rc))
    # 3. an engine that ignores EOF: TERM with a logged reason
    e = Engine([sys.executable, fk], dict(env, FAKE_MODE="noeof"), os.path.join(T, "e2"), "fake", log, quit_s=1.5, term_s=3)
    time.sleep(0.3); how, rc = e.stop("test 2")
    t(how == "term" and rc == -signal.SIGTERM, "Engine.stop on an engine with no end at EOF: TERM (%s %s)" % (how, rc))
    # 4. an engine that ignores TERM: KILL with a logged reason
    e = Engine([sys.executable, fk], dict(env, FAKE_MODE="noterm"), os.path.join(T, "e3"), "fake", log, quit_s=1, term_s=1)
    time.sleep(0.5); how, rc = e.stop("test 3")
    t(how == "kill" and rc == -signal.SIGKILL, "Engine.stop on an engine that ignores TERM: KILL (%s %s)" % (how, rc))
    lg = open(log).read()
    t("(test 2): no end 2 s after QUIT + stdin EOF: TERM" in lg and "(test 3): no end 1 s after TERM: KILL" in lg, "each TERM and KILL has a line with its reason in the stop log")
    # 5. a crash: rc -11 reaches the crash row of score.py
    e = Engine([sys.executable, fk], dict(env, FAKE_MODE="segv"), os.path.join(T, "e4"), "fake", log, quit_s=2, term_s=2)
    time.sleep(0.3); e.send("GEN 1 1,2,3")
    for _ in range(100):            # wait for the end of the crashed engine (box: apport holds a core dump up to some seconds: the engine is not yet reaped after 0.5 s)
        if e.p.poll() is not None:
            break
        time.sleep(0.1)
    how, rc = e.stop("test 4")
    S = score_mod()
    cr = S.crash_row(rc, True)
    t(how == "exited" and rc == -11 and cr and cr[0] == 1, "a SIGSEGV of the engine: rc -11; score.py crash row in a lever leg = FAIL 1 (%s %s %s)" % (how, rc, cr))
    t(S.crash_row(rc, False)[0] == 5, "the same crash in an anchor leg = a fault 5")
    # 6. atexit: an engine left by an error path is stopped at exit (a child python that raises)
    child = os.path.join(T, "child.py")
    open(child, "w").write("import sys; sys.path.insert(0, %r)\nimport importlib.util as u\ns = u.spec_from_file_location('jl', %r); m = u.module_from_spec(s); s.loader.exec_module(m)\n"
                           "e = m.Engine([sys.executable, %r], None, None, 'fake', %r, quit_s=3, term_s=2)\nraise RuntimeError('an error path')\n" % (HERE, os.path.join(HERE, "joblib.py"), fk, log))
    r = subprocess.run([sys.executable, child], capture_output=True, text=True, timeout=30)
    t(r.returncode == 1 and "(at exit: an error path left the engine): quit, rc 0" in open(log).read(), "atexit: an engine that an error path left is stopped (QUIT + EOF), with its reason")
    # 7. the commands on a seeded leg folder (real record forms come from score.py --selftest; this checks the command plumbing)
    lt = os.path.join(T, "out", "legs"); os.makedirs(lt)
    open(os.path.join(T, "out", "legs.tsv"), "w").write("# h\nrh-B\t100.0\t160.5\t60.5\t0\tlever\nrh-A\t161.0\t190.0\t29.0\t0\tanchor\n")
    open(os.path.join(T, "intr.jsonl"), "w").write(json.dumps({"kind": "intruder", "id": "i1", "time": datetime.datetime.fromtimestamp(120).astimezone().isoformat(), "timed_job": "jx", "comm": "sshd"}) + "\n"
                                                    + json.dumps({"kind": "intruder", "id": "i2", "time": "2026-11-29T10:00:00-05:00", "timed_job": "other", "comm": "x"}) + "\n")
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cmd_taint([os.path.join(T, "out"), "jx", os.path.join(T, "intr.jsonl")])
    t("taint: 1 row(s), comms sshd x1, legs hit rh-B x1" in buf.getvalue(), "taint: the row of this job only, by comm and by leg (%s)" % buf.getvalue().strip()[:90])
    print("joblib.py selftest: %d ok, %d bad; %s" % (len(ok), len(bad), "PASS" if not bad else "FAIL"))
    return 0 if not bad else 1


def cmd_calib_json(a):
    """calib-json OUT PROBES.tsv: rows "key<TAB>value<TAB>record" -> OUT/calib.json. A key "verdict.NAME" with value 1 or 0 is a verdict YES or NO.
    A key with no row is not in the file: the scorer (family calib) says NO VERDICT. No default value is ever written."""
    out, tsv = a[0], a[1]
    P, V = {}, {}
    try:
        rows = [l.rstrip("\n").split("\t") for l in open(tsv, encoding="utf-8") if l.strip()]
    except OSError:
        rows = []
    for r in rows:
        if len(r) != 3:
            continue
        try:
            v = float(r[1])
        except ValueError:
            continue
        if r[0].startswith("verdict."):
            V[r[0][8:]] = {"word": "YES" if v == 1 else "NO", "record": r[2]}
        else:
            P[r[0]] = {"value": v, "record": r[2]}
    json.dump({"probes": P, "verdicts": V}, open(os.path.join(out, "calib.json"), "w"), indent=1)
    print("calib.json: %d probes, %d verdicts" % (len(P), len(V)))
    return 0


def main(a):
    if not a or a[0] in ("-h", "--help"):
        print(__doc__); return 0
    if a[0] == "--selftest":
        return selftest()
    f = {"legrow": cmd_legrow, "e2check": cmd_e2check, "legclass": cmd_legclass, "taint": cmd_taint, "rehearse-record": cmd_rehearse_record, "calib-json": cmd_calib_json}.get(a[0])
    if not f:
        print("usage: see joblib.py --help"); return 2
    return f(a[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
