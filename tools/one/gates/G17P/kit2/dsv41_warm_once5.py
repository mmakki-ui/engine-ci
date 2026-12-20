#!/usr/bin/env python3
"""dsv41_warm_once5.py LOAD SIDE OUT.json (K17 draft, 5 Dec; FABLE-PLAN-2040 19.12 K17). ASD-STE100.
One change against dsv41_warm_once4.py: the load main takes the list DSF_MAIN_WINDOWS (default coder,v1,long,ctx = the once4 form).
The gate job K17 sets DSF_MAIN_WINDOWS=coder,ctx: warm-up, the Coder rounds (the plain step ms is a field of them) and the 111K read and answer.
The windows v1 and long-v1 do not run (19.4, dropped legs item 6). Nothing else is changed. dsv41_warm_once4.py is not changed (a shared script gets a new name).
Text of once4 follows.
dsv41_warm_once4.py LOAD SIDE OUT.json (version 4 of dsv41_warm_once3.py, 1 Dec; FABLE-PLAN-2040 16.21 item 4). ASD-STE100.
One engine load, one warm-up, then the measure windows. dsv41_warm_once3.py is not changed. Reuses dsv41_replay5.py and replay_manifest.py (read only).
Three form fixes against once3 (16.21 item 4 a, b, c):
  (a) FIXED TOKENS: with DSF_CAPS=FILE (a JSON map request file -> max new tokens) every request of the v1 measure split is sent with that cap on the
      load two and the load one. The window result has "fixed": expected tokens, got tokens, each request that did not end at its cap.
      The engine has no ignore-EOS switch, so a request can end early: the result then says fixed_ok false and the compare has no verdict.
  (c) APPLIED SCHEDULER FORM: after the windows the load prints one line "SCHED APPLIED {json}" and writes it to the key sched_applied:
      the asked STRATA_ONE_SCHED and DS4_INTERLEAVE, the DS4_INTERLEAVE item of the engine config line, the first lane-v33 start line, the count of lane-v33
      step lines, and any sched group of a [one-core] STATE line. The engine prints no STRATA_ONE_SCHED value itself (checked: no sched key in any engine
      log of the g-2 job). The lane-v33 lines are the proof that the interleave policy ran.
  The end time of each stream and the end balance (time between the two stream ends) are in the key end_s / end_balance_s of the two-session window.
LOAD = two : engine with --parallel 2. Windows: warm-up (one stream), sess2 (the v1 measure split as 2 streams, capped).
LOAD = one : engine with one conversation, drafts ON (as the main load). Windows: warm-up, one20 = the same 20 requests as the two streams
             (stream 0 order, then stream 1 order) in ONE stream; wall_s and total_tps = tokens / wall (the one-session wall total of the same job).
LOAD = main: as once3 (not used by the job of 16.21).
Each window result has t0_epoch and t1_epoch (the join key to the env.gpu stream of the job: clock and temperature inside the window).
A load stops at once when the engine log says "two policies" (one_sched.hpp:95) or when the engine process is gone: no 900 s wait.
DSF_FAKE=DIR: desk dry run. No engine, no card, no strata: a fake server answers and writes the engine lines; nothing is counted in the real ledger."""
import glob, importlib.machinery, importlib.util, json, os, re, shutil, subprocess, sys, threading, time, http.server

LOAD, SIDE, OUTJ = sys.argv[1:4]
FAKE = os.environ.get("DSF_FAKE")
NSETS = int(os.environ.get("DSF_CODER_SETS", "2"))
if LOAD not in ("main", "two", "one"):
    print("LOAD is main, two or one"); sys.exit(2)
MAINW = [w for w in os.environ.get("DSF_MAIN_WINDOWS", "coder,v1,long,ctx").split(",") if w]
if [w for w in MAINW if w not in ("coder", "v1", "long", "ctx")] or not MAINW:
    print("DSF_MAIN_WINDOWS takes coder, v1, long, ctx (a comma list); got %s" % MAINW); sys.exit(2)
CAPS = json.load(open(os.environ["DSF_CAPS"])) if os.environ.get("DSF_CAPS") else {}
if LOAD in ("two", "one") and not CAPS:
    print("DSF_CAPS is not set: the load %s needs the fixed token counts (16.21 item 4 a)" % LOAD); sys.exit(2)
if FAKE:
    os.makedirs(FAKE, exist_ok=True)
    os.environ["REPLAY_READS_LOG"] = os.path.join(FAKE, "replay-reads.fake.jsonl")
_argv = sys.argv
sys.argv = ["x", "-", SIDE, "1", "x"]      # (replay5 reads argv[2] for CTX: the side asks for context drafts)
_l = importlib.machinery.SourceFileLoader("r5", os.environ.get("DSF_R5") or os.path.expanduser("~/bench/suite/dsv41_replay5.py"))
r5 = importlib.util.module_from_spec(importlib.util.spec_from_loader("r5", _l)); _l.exec_module(r5)
sys.argv = _argv
sp, rm = r5.sp, r5.rm
REL = "0.1.59-linux-x86_64-cuda-cuda13"
CTXSET = os.environ.get("DSF_CTXSET", "/data/apps/build-dsv41/bench-cpulane/replay/dsv41-ctx128-v1")
LONGSET = os.environ.get("DSF_LONGSET", "/data/apps/build-dsv41/bench-cpulane/replay/dsv41-long-v1")
RX_BIG = re.compile(r"maya ds4 serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms .*?, (\d+) generated in (\d+) ms")
RX_ONE_SLOTS = re.compile(r'\[one-core\] STATE \{[^\n]*"main":\{[^}]*"via":"one"[^}]*"max_slots":"(\d+)"')
RX_ONE_PAR = re.compile(r"ds4: --parallel (\d+): (\d+) conversations at once")
STAMP = time.strftime("dsfinal-%Y%m%d-%H%M%S")
DRYP = "dry run, nothing sent to an engine" if FAKE else None


def engine_sessions(text, old_rx):
    """Session count from engine log: one-loop STATE max_slots, old-loop RX_SEQS, or --parallel line."""
    m_state = RX_ONE_SLOTS.findall(text)
    if m_state:
        return int(m_state[-1]), "one-state"
    m_old = old_rx.findall(text)
    if m_old:
        return int(m_old[-1]), "old-serve"
    m_par = RX_ONE_PAR.findall(text)
    if m_par:
        return int(m_par[-1][1]), "one-parallel"
    return 1, "default"


def side_items():
    return [kv.strip() for kv in SIDE.split(",") if kv.strip() and kv.strip() != "-"]


def steps_lines(path):
    try:
        return sum(1 for _ in open(path, errors="replace"))
    except OSError:
        return 0


def take(man, split, purpose):
    return rm.requests(man, split, tool="dsv41_warm_once5.py", job=STAMP, purpose=DRYP or purpose, side="write")


def capped(reqs):
    """the requests with the fixed token count of DSF_CAPS (16.21 item 4 a); a request with no cap stops the load before an engine starts"""
    out = []
    for q in reqs:
        c = CAPS.get(q["file"])
        if not c:
            sys.exit("no token cap for %s in %s - no engine started" % (q["file"], os.environ.get("DSF_CAPS")))
        out.append(dict(q, send_max_tokens=int(c)))
    return out


def fixed_check(rows):
    """each answered request against its cap: the tokens written must be the cap (the finish word is length)"""
    dev = [(r["file"], r["answer_tokens"], CAPS.get(r["file"]), r.get("finish")) for r in rows if r["answer_tokens"] != CAPS.get(r["file"])]
    return {"expected_tokens": sum(CAPS.get(r["file"], 0) for r in rows), "got_tokens": sum(r["answer_tokens"] or 0 for r in rows),
            "deviations": dev[:20], "fixed_ok": not dev}


# ---------------- fake server (desk dry run only)
FAKE_ILV = [False]


def start_fake(logfile):
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b'{"data":[{"id":"fake"}]}')
        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0); body = json.loads(self.rfile.read(n) or b"{}")
            mt = int(body.get("max_tokens") or 8); gen = max(1, min(mt, int(os.environ.get("DSF_FAKE_MAXGEN", "600")))); pr = 6000 if mt < 100000 else 111534
            big = pr >= 100000
            ms = gen * 40.0
            time.sleep(0.02)
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            chunk = {"choices": [{"finish_reason": "length" if gen == mt else "stop"}], "usage": {"prompt_tokens": pr, "completion_tokens": gen},
                     "timings": {"predicted_n": gen, "predicted_ms": ms, "prompt_n": pr, "prompt_ms": 146000.0 if big else 900.0}}
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode()); self.wfile.write(b"data: [DONE]\n\n")
            with open(logfile, "a") as f:
                if FAKE_ILV[0]:
                    FAKE_ILV[0] = False
                    f.write("ds4: lane-v33 DS4_INTERLEAVE=1: interleaved steps (2 conversations in this one: fake)\n")
                    f.write("ds4: lane-v33 interleaved steps: 256 back to back, 2.00 words a step: 63.0 ms a step, CPU lane 26.0 ms a word\n")
                if os.environ.get("DSF_FAKE_MULTI") == "1":
                    f.write("maya ds4 serve: request 1: prompt %d tokens = 0 reused + %d read in 900 ms (6.0 tok/s), %d generated in %d ms (25.0 tok/s, 2 conversations running; drafts 0 of 0 kept)\n" % (pr, pr, gen, ms))
                else:
                    f.write("maya ds4 serve: prompt %d tokens = 0 reused + %d read in %d ms (6.0 tok/s), %d generated in %d ms (25.0 tok/s); CPU lane 60.0%% of the experts\n" % (
                        pr, pr, 146000 if big else 900, gen, ms))
                    f.write("context drafts (lane-v31): 10 rounds verified, 5 plain steps (20 lookups, 12 matched, 8 declined by the policy; mean match 5.0 tokens); 30 of 40 offered drafts kept, 2.9 tokens a verified round; verify 85.0 ms a round, plain step 41.0 ms\n")
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def engine_alive():
    return subprocess.run(["pgrep", "-x", "strata-dsv41"], stdout=subprocess.DEVNULL).returncode == 0


def sched_report(env, config_line, text):
    """the applied scheduler form from the engine's own lines (16.21 item 4 c)"""
    lines = text.splitlines()
    head = [l for l in lines if "lane-v33 DS4_INTERLEAVE=1: interleaved steps" in l]
    stepl = [l for l in lines if "lane-v33 interleaved steps:" in l]
    cfg = config_line or ""
    state = re.findall(r'"sched":\{[^}]*\}', text)
    fault = [l[:200] for l in lines if "two policies" in l]
    return {"asked_STRATA_ONE_SCHED": env.get("STRATA_ONE_SCHED"), "asked_DS4_INTERLEAVE": env.get("DS4_INTERLEAVE"),
            "config_line_has_DS4_INTERLEAVE_1": "DS4_INTERLEAVE=1" in cfg, "lane_v33_start_line": [h[:200] for h in head[:1]],
            "lane_v33_step_lines": len(stepl), "last_step_line": stepl[-1][:200] if stepl else None, "core_state_sched": state[:2], "fault_lines": fault[:2],
            "applied": "interleave" if (head or stepl) else "not interleave (no lane-v33 line)"}


def main():
    sessions = 2 if LOAD == "two" else 1
    folder = open(os.path.join(r5.DIR, ".chosen")).read().strip() if not FAKE else REL + "-FAKE"
    want = os.environ.get("REPLAY_PKG", "")
    if want and folder != want:
        sys.exit("package %s asked (REPLAY_PKG), but .chosen names %s - no engine started" % (want, folder))
    man = r5.MAN = rm.load(r5.REPLAY)
    ctxman = rm.load(CTXSET) if LOAD == "main" and "ctx" in MAINW else None
    longman = rm.load(LONGSET) if LOAD == "main" and "long" in MAINW else None
    learn = take(man, "learn", "warm-up")
    if os.environ.get("DSF_WARM_N") and FAKE:      # (the desk dry run only: a short warm-up; a real load never reads this)
        learn = learn[:int(os.environ["DSF_WARM_N"])]
    if LOAD == "main":
        os.environ["SEALED_OK"] = "1"      # (the Coder set is the sealed split, as ds_speed.sh coder row: REPLAY_MEASURE_SPLIT=sealed SEALED_OK=1; the take is counted)
    coder = take(man, "sealed", "measure leg: Coder sets") if LOAD == "main" and "coder" in MAINW else []
    v1 = take(man, "measure", "measure leg: plain step / sessions") if (LOAD != "main" or "v1" in MAINW) else []
    if LOAD in ("two", "one"):
        v1 = capped(v1)
    ctxq = take(ctxman, "measure", "read at 111K") if ctxman else []
    longq = take(longman, "measure", "long-v1 measure leg") if longman else []
    if not learn or (LOAD != "main" and not v1) or (LOAD == "main" and (("coder" in MAINW and not coder) or ("v1" in MAINW and not v1) or ("ctx" in MAINW and not ctxq) or ("long" in MAINW and not longq))):
        sys.exit("a request split is empty - no engine started")
    env = dict(os.environ, **r5.ENV)
    applied = {}      # (STRATA_* switches are applied too; the list goes into the result file for set_check.py)
    for kv in side_items():
        k, eq, v = kv.partition("=")
        if eq and k.startswith(("DS4_", "STRATA_")):
            env[k] = v; applied[k] = v
    if r5.PROF_OFF:
        env.pop("DS4_PROF", None); env.pop("DS4_PROF2", None)
    at = os.path.join(r5.RES if not FAKE else FAKE, "at-%s-%s-%s" % (STAMP, LOAD, folder.split("cuda13-")[-1]))
    env.setdefault("DS4_TRACE", at + ".route.bin"); env.setdefault("DS4_CTXDRAFT_LOG", at + ".steps.csv")
    steps = env["DS4_CTXDRAFT_LOG"]
    leg = os.path.join(r5.RES, "expert-profile.replay-leg-wo")
    profile = os.environ.get("PROFILE")
    if not FAKE:
        if not profile or not os.path.exists(profile):
            sys.exit("no frozen profile PROFILE=%s" % profile)
        if sp.card():
            sys.exit("the card is in use: %s" % sp.card())
        shutil.copyfile(profile, leg)
        slots = os.path.join(r5.RES, "slots-wo-%d-%d" % (int(time.time()), os.getpid())); os.makedirs(slots)
        env["STRATA_DS4_SLOT_DIR"] = slots
    else:
        slots = None
        logf = os.path.join(FAKE, "fake.engine.log"); open(logf, "w").close()
        if env.get("STRATA_ONE_SCHED") == "interleave" or env.get("DS4_INTERLEAVE") == "1":      # (the fake engine writes the lane-v33 lines of an interleave run)
            FAKE_ILV[0] = True
        srv = start_fake(logf)
        r5.BASE = "http://127.0.0.1:%d" % srv.server_address[1]
        r5.LOGS = logf
    before = r5.log_sizes(); t0 = time.time()
    sets = [kv for kv in os.environ.get("SETS", "reserve-mib=200").split(",") if kv]
    flags = ["--model-path", r5.CODER, "--model", "ista-das-coder", "--family", "deepseek41", "--context", "128k", "--vision", "off",
             "--access", "local", "--port", "8080", "--data-dir", "/data/models/strata", "--drafting", "auto",
             "--set", "expert-profile=" + leg, "--set", "profile-readonly=on"] + [a for kv in sets for a in ("--set", kv)]
    if sessions > 1:
        flags += ["--parallel", str(sessions)]
    res = {"stamp": STAMP, "load": LOAD, "package": folder, "side": SIDE, "env_applied": applied, "steps_csv": steps, "windows": [], "sets": sets,
           "caps_file": os.environ.get("DSF_CAPS")}
    rc = 0
    try:
        if not FAKE:
            subprocess.run(["timeout", "1800", r5.ST, "launch"] + flags, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            model = None
            gone = 0
            for i in range(450):
                model = sp.up()
                if model:
                    break
                time.sleep(2)
                if i % 5 == 4:      # every 10 s: an engine fault ends the wait at once (dim-6 lost 900 s on "two policies")
                    txt = r5.new_text(before)
                    if "two policies" in txt:
                        raise RuntimeError("engine fault: " + [l for l in txt.splitlines() if "two policies" in l][0][:200])
                    gone = 0 if engine_alive() else gone + 1
                    if i >= 19 and gone >= 3:
                        raise RuntimeError("the engine process is not running (3 checks, 10 s apart)")
            if not model:
                raise RuntimeError("the engine did not answer")
        res["start_s"] = round(time.time() - t0)
        L = r5.new_text(before)
        starts = [l for l in L.splitlines() if "engine started:" in l]
        res["used"] = starts[-1].split("engine-dsv41/")[1].split("/")[0] if starts and "engine-dsv41/" in starts[-1] else None
        res["config_line"] = ([l[:1500] for l in L.splitlines() if l.startswith("ds4 config:")] or [None])[-1]
        res["switch_lines"] = sorted(set(l.split("ds4: ", 1)[1][:110] for l in L.splitlines() if "ds4: lane-v" in l))[:12]
        eng_n, eng_src = engine_sessions(L, r5.RX_SEQS)
        res["sessions_engine"] = eng_n
        res["sessions_source"] = eng_src
        if not FAKE and eng_n != sessions:
            raise RuntimeError("%d conversations asked, the engine runs %s" % (sessions, eng_n))
        if not FAKE and LOAD in ("main", "one") and "lane-v31 DS4_CTXDRAFT=1 is off" in " ".join(res["switch_lines"]):
            raise RuntimeError("context drafts are OFF in the load %s" % LOAD)
        multi = sessions > 1 or os.environ.get("DSF_FAKE_MULTI") == "1"

        def window(name, reqs, fn=None):
            n0 = steps_lines(steps); w0 = time.time()
            if fn:
                rows, extra = fn()
            else:
                rows, extra = r5.replay(reqs, name, multi), {}
            ok = [r for r in rows if not r["error"] and r["decode_tps"]]
            w = {"name": name, "secs": round(time.time() - w0, 1), "t0_epoch": round(w0, 2), "t1_epoch": round(time.time(), 2),
                 "steps_lines": [n0, steps_lines(steps)], "requests": len(rows), "answered": len(ok),
                 "summary": r5.summary(rows), "rows": rows}
            if not fn:
                w["totals1"] = r5.totals([rows], sum(r["secs"] for r in rows), 1)
            w.update(extra)
            res["windows"].append(w)
            if any(r["error"] for r in rows):
                raise RuntimeError("window %s: an answer failed" % name)
            return w

        window("warm-up", learn)
        if LOAD == "main":
            if "coder" in MAINW:
                for k in range(1, NSETS + 1):
                    window("coder-%d" % k, coder)
            if "v1" in MAINW:
                window("v1", v1)

            def long_run():      # long-v1 MEASURE split, one leg (the form of PILOT-REPORT.md:17); r5.MAN is the long-v1 manifest during the leg
                r5.MAN = longman; t0l = time.time()
                try:
                    rows = r5.replay(longq, "long-v1", False)
                finally:
                    r5.MAN = man
                return rows, {"totals1": r5.totals([rows], sum(r["secs"] for r in rows), 1)}
            if "long" in MAINW:
                window("long-v1", longq, long_run)

            def ctx_run():
                r5.MAN = ctxman
                try:
                    q = ctxq[0]; body = r5.body_of(q); body["max_tokens"] = min(64, q.get("send_max_tokens") or q["answer_tokens_recorded"])
                    b4 = r5.log_sizes(); r = r5.send(q.get("path") or "/v1/chat/completions", body); txt = ""
                    for _ in range(40):
                        time.sleep(0.2); txt = r5.new_text(b4)
                        if RX_BIG.search(txt):
                            break
                finally:
                    r5.MAN = man
                g = RX_BIG.search(txt)
                q2 = dict(q); q2.setdefault("prompt_tokens_recorded", q.get("read_expected_tokens"))
                row = r5.make_row(q2, r, {}, None, None)
                ex = {"read_tokens": int(g[3]) if g else None, "read_ms": int(g[4]) if g else None,
                      "read_tps": round(int(g[3]) / int(g[4]) * 1000, 1) if g and int(g[4]) else None,
                      "answer_tokens": int(g[5]) if g else None, "answer_ms": int(g[6]) if g else None,
                      "answer_tps": round(int(g[5]) / int(g[6]) * 1000, 2) if g and int(g[6]) else None}
                return [row], ex
            if "ctx" in MAINW:
                window("ctx111k", ctxq, ctx_run)
        elif LOAD == "two":
            def two():
                rows, info = r5.streams(v1, 2, "sess2")
                one_two = (eng_src != "old-serve") and eng_n >= 2 and (info.get("max_in_flight") or 0) >= 2
                if not FAKE and not one_two and (info.get("max_conversations_running") or 0) < 2:
                    raise RuntimeError("the engine never ran 2 conversations at once")
                ends = {}
                for r in rows:
                    ends[r["stream"]] = max(ends.get(r["stream"], 0.0), r["t_end"])
                e = [ends.get(0), ends.get(1)]
                return rows, {"sessions_info": {k: v for k, v in info.items() if k != "per_stream"}, "per_stream": info["per_stream"],
                              "fixed": fixed_check(rows), "end_s": e, "end_balance_s": round(abs(e[0] - e[1]), 2) if None not in e else None}
            window("sess2", v1, two)
        else:
            M = len(v1)
            seq = v1 + v1[M // 2:] + v1[:M // 2]      # the 20 requests of the two streams (stream 0 order, then stream 1 order) in one stream

            def one_run():
                w0 = time.time()
                rows = r5.replay(seq, "one20", False)
                wall = time.time() - w0
                return rows, {"totals1": r5.totals([rows], wall, 1), "wall_s": round(wall, 2), "fixed": fixed_check(rows)}
            window("one20", seq, one_run)
        try:
            res["sched_applied"] = sched_report(applied, res.get("config_line"), r5.new_text(before))
            sp.say("SCHED APPLIED %s" % json.dumps(res["sched_applied"]))
        except Exception as e2:
            res["sched_applied"] = {"error": str(e2)[:200]}
    except Exception as e:      # (the load stops; the windows done stay in the file)
        res["error"] = str(e)[:300]; rc = 1
        sp.say("LOAD ERROR %s" % res["error"])
    finally:
        if not FAKE:
            if not r5.stop(env):
                res["error"] = (res.get("error") or "") + " the engine did not stop"; rc = 1
            if slots:
                shutil.rmtree(slots, ignore_errors=True)
        res["total_s"] = round(time.time() - t0)
        json.dump(res, open(OUTJ, "w"))
    for w in res["windows"]:
        s = w["summary"]
        sp.say("WINDOW %-9s %5.1f s | tok/s per session %s | ms a token %s | plain step %s ms, verify %s ms, %s tokens a step | read %s tok/s answer %s tok/s" % (
            w["name"], w["secs"], (w.get("totals1") or {}).get("per_session_tps") or (w.get("sessions_info") or {}).get("per_session_tps"),
            s.get("ms_per_token"), s.get("plain_step_ms"), s.get("verify_round_ms"), s.get("tokens_per_step"), w.get("read_tps"), w.get("answer_tps")))
        if w.get("fixed"):
            sp.say("FIXED %s: expected %s tokens, got %s, fixed_ok %s, deviations %s" % (w["name"], w["fixed"]["expected_tokens"], w["fixed"]["got_tokens"], w["fixed"]["fixed_ok"], w["fixed"]["deviations"][:4]))
    sys.exit(rc)


main()
