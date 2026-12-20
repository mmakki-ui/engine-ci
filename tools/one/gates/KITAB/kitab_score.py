#!/usr/bin/env python3
"""kitab_score.py ROOT --leg a|b|c (--run RUNDIR | --phase first|final) (unit KIT-AB, 14 Dec 2026). ASD-STE100.
The scorer of kitab_job.sh: the pass line of CORE-REDESIGN-14dec.md section 6.1 for one leg.
--run: parse ROOT/RUNDIR (engine.log, the leg records), write RUNDIR/run.json, print one line. Exit 4 when a decisive value is absent or the
card was in class H (CARD-KIT-RULES.md rule 5), else 0.
--phase: set 1 = runs 1 to 8 (A: 1,2,4,6,8; B: 3,5,7), set 2 = runs 9 to 16 in the same order (A: 9,10,12,14,16; B: 11,13,15).
  probe3 (D-SPEED, SPEED-GATE-KEEP-RULING.md 6.4): check {1:A, 2:A, 3:B}; FAIL/FAULT/NEED_LOCK/NO_DATA as in first; if 3B <= worst(1A,2A) on every decisive value -> early-PASS (rc 0), else CONTINUE (rc 13).
Parts of the line (section 6.1, revision 5):
  0 placement: "placement hash" of each run equal run 1; no NOROOM line that run 1 does not have; no line of a retired stream switch
    ("is ignored: the DeepSeek decode stream lane is removed", unit DEL-STREAM)
  1 tokens (unit KIT-AB-LOCK, ruling PASSLINE-P1-15dec.md 4.1): only the MEASURED requests count: the requests that the client sent inside the measured
    window of the leg (leg a: the 6 answers of a.json; leg b: window sess2; leg c: window ctx111k). The warm-up requests of free length are not compared.
    Case A: all runs A agree and each run B equals run 1 -> pass, 0 extra starts. A run B that differs from run 1 while the runs A agree: a leg
    without a lock row (leg a) = FAIL; a leg with a lock row goes to case B (the 5 runs A can agree by luck on a tip that does not repeat).
    Case B: the runs A differ -> the leg needs its lock row (LOCK_LOAD, LOCK_SETS, LOCK_WIN of
    the leg in kitab_legs.sh; no row = FAULT of the gate). Exit 11: run FA (package A) and FB (package B). FB equal FA (same placement, 0 new NOROOM, no
    retired line, SSD proof) = part 1 passes. FB differs: exit 12, run FA2 (package A): FA2 differs from FA = FAULT (the lock does not repeat),
    FA2 equals FA = FAIL (the candidate changes the tokens). FA2 gets the same checks as FA. A lock start has 1 conversation: it needs the answers of its
    window and the SSD proof, no speed value and no line "serve: request N:". In case B each run B keeps the envelope of the runs A: 0 request errors,
    the count of measured requests of run 1, the finish reason of each request in the set of the runs A; a request that ends by length: its token
    count in [min, max] of the runs A that ended it by length; a request that ends early (tool_calls, stop): a positive token count. The envelope is
    judged after the lock pair: an envelope fault never hides exit 11 or 12.
  2 speed: a value FAILS in a set when each of its 3 runs B is worse (higher) than the worst of its 5 runs A; a FAIL is recorded only
    when the value fails in both sets
  3 SSD proof (ruling PLAN-BENCH-16dec.md T.4 item 4): READ proof only (write proof withdrawn); legs a and c from ds4 prompt stream (it_file > 0 and unbuffered_gb > 0), leg b from /proc/<pid>/io read_bytes > 0.
Decisive values: ms a token, median plain step, prompt read time, store wait a token (legs a, c); ms a token and prompt read time (leg b).
Legs b and c have one more decisive value (ruling PLAN-BENCH-16dec.md L.1, 16 Dec 2026): wall_ms = the sum of (t1 - t0) of the measured requests, from the client
clock of u0ds_tee.py, one definition for both loops. A leg passes only if wall_ms passes too. Report rows do not decide.
The scorer changes no value by a factor. read_ms = the sum of prompt_ms of the timings of the measured requests (both loops, no condition: ruling
PLAN-BENCH-16dec.md N.2 withdrew the slot_read=1 gate). ms_token of legs b and c = the sum of predicted_ms / the sum of the generated tokens, all parts of
each request. Clock check of legs b and c, both loops (N.2): for each measured request, prompt_ms + predicted_ms is not above 1.02 x 1000 x (t1 - t0);
if it is, the run gives NO DATA with the reason "the timings are above the client clock".
Legs a, b, c with the one loop (unit KIT-G4 and unit G4-LEGS): each decisive value comes from a source that BOTH loops give.
  Leg a: steps.csv (ms_token, plain_ms) and "ds4 prompt stream" (read_ms).
  Legs b and c: requests.jsonl timings (DONE/BDONE emitted by both loops: ms_token, read_ms); leg c keeps steps.csv for plain_ms.
  AR D19 ends the I.3 waiver. For timed legs a and c the one loop requires decode LS records from the core trace, with
  store_wait_ms = sum(store_wait_ms) / sum(tokens). Missing or malformed measurements give NO DATA. The old loop uses its store lines.
Leg b window (unit KITB-FIX): the lines of the last N client requests of the log, found by the request numbers (see request_chains).
Each client request (prompt, tokens) must be one chain of lines. If not, the run gives NO DATA.
A run.json of an older scorer (no score_v) is refused: parse the run again with --run.
Exit: 0 PASS, 10 the first set fails (do the second set), 1 FAIL, 2 FAULT (the baseline does not repeat or gives no proof), 4 NO DATA,
11 NEED LOCK (run FA and FB), 12 NEED LOCK CTRL (run FA2)."""
import argparse, datetime, json, os, re, statistics, sys
from collections import Counter

SCORER_V = 9         # 2 = meas (KIT-AB-LOCK); 3 = wall_ms (G4-LEGS-FIX2); 4 = ruling N; 5 = ruling T.4 item 4 (read proof and wall_ms only); 6 = lock req_n; 7 = measured LS; 8 = LS coverage; 9 = terminal emission evidence (D19)
MIN_BUSY_SAMPLES = 11      # ESC-kvshare-taint-0312-RULING.md:18 (smallest count where 1/11 = 9.1% <= 10.0%)
RX_STARTED = re.compile(r"^\[strata\]\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})\s+engine started", re.M)
LOCK_RUNS = {"A": "FA", "B": "FB", "ctrl": "FA2"}      # the lock starts of the ruling PASSLINE-P1-15dec.md 4.1: FA on package A, FB on package B, FA2 on package A
WINDOW = {"b": "sess2", "c": "ctx111k"}      # the measured window of a timed start (leg a has no window file: the 6 answers of a.json)
LEGS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kitab_legs.sh")
RX_LOCKROW = re.compile(r"^LOCK_(LOAD|SETS|WIN|KEEP)_([a-z])=(\S*)[ \t]*(?:#.*)?$", re.M)
WIN_TOL = 0.05       # s: the window file rounds its times to 0.01 s; the margin is right for the LAST window of the file only (see measured_requests)
SETS = [(["1", "2", "4", "6", "8"], ["3", "5", "7"]), (["9", "10", "12", "14", "16"], ["11", "13", "15"])]
DECISIVE = {"a": ["ms_token", "plain_ms", "read_ms", "store_wait_ms"], "b": ["ms_token", "read_ms", "wall_ms"],
            "c": ["ms_token", "plain_ms", "read_ms", "store_wait_ms", "wall_ms"]}      # wall_ms (ruling PLAN-BENCH-16dec.md L.1, 4th point): the client clock of legs b and c
RX_SERVE = re.compile(r"maya ds4 serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms .*?, (\d+) generated in (\d+) ms")
RX_REQ = re.compile(r"maya ds4 serve: request (\d+): prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms .*?, (\d+) generated in (\d+) ms")
CLOCK_FACTOR = 1.02      # ruling N.2: prompt_ms + predicted_ms of a request is not above this factor x its client clock 1000 x (t1 - t0)
INJECT_MAX = 64      # a continuation reads only the tokens that the server injects after an answer (17 in each record of the box)
RX_WORD = re.compile(r"per word \(DS4_PROF, (\d+) words\): .*?waiting for the CPU lane ([\d.]+),")
RX_STORE = re.compile(r"store a word \(DS4_PROF\): [\d.]+% of the CPU lane's experts in RAM \(([\d.]+) hits, ([\d.]+) misses\), read ([\d.]+) MB"
                      r".*?waited ([\d.]+) ms for them")
RX_FLOW = re.compile(r"ds4 prompt stream, CUDA\d+: .*?(\d+) from the files \([\d.]+ GB, [\d.]+ GB/s: ([\d.]+) GB from the disk unbuffered")
RX_ILV = re.compile(r"lane-v33 interleaved steps: (\d+) back to back, [\d.]+ words a step: ([\d.]+) ms a step")
RX_STREAM = re.compile(r"ds4 prompt stream, CUDA\d+: (\d+) tokens in (\d+) ms")      # ds4_model.cu:15197: both loops (the model code), DS4_FLOW_STATS=1
ONE_LOOP = '"main":{"via":"one"'      # the STATE group that only one_main.cpp writes (reviews/DS-ONE-LOOP-TEST-r0.md:14-17)
RX_PLACE = re.compile(r"ds4: placement hash ([0-9a-f]{16})")
RX_PATH = re.compile(r"(ds4: the one-GPU decode path.*)$")
RX_VRAM = re.compile(r"\((\d+) of (\d+) in VRAM\)")
RX_SLOTS = re.compile(r"RAM store: up to (\d+) slots of [\d.]+ MB \(([\d.]+) GB\)")


def read(path):
    try:
        return open(path, "rb").read().decode("utf-8", "replace")
    except OSError:
        return ""


def steps_plain(path, t_from=None):
    out = []
    for ln in read(path).splitlines():
        p = ln.split(",")
        if ln.startswith("#") or len(p) < 9 or p[3] != "plain":
            continue
        try:
            if t_from is None or float(p[0]) >= t_from:
                out.append(float(p[8]))
        except ValueError:
            return []
    return out


def steps_rows(path):
    """the decode steps of steps.csv (DS4_CTXDRAFT_LOG): (kind, kept, ms). A plain row gives 1 token, a verify row kept + 1 (ds4_main.cpp:728, :765)"""
    out = []
    for ln in read(path).splitlines():
        p = ln.split(",")
        if ln.startswith("#") or len(p) < 9 or p[3] not in ("plain", "verify"):
            continue
        try:
            out.append((p[3], int(p[6]), float(p[8])))
        except ValueError:
            return []
    return out


def word_store(lines):
    """the (words, store line) pairs: the 'store a word' line takes the word count of the 'per word' line before it"""
    out, n = [], None
    for l in lines:
        m = RX_WORD.search(l)
        if m:
            n = int(m.group(1))
            continue
        m = RX_STORE.search(l)
        if m and n is not None:
            out.append((n, float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))))
            n = None
    return out


def store_values(pairs):
    words = sum(p[0] for p in pairs)
    if not words:
        return {}
    return {"store_wait_ms": round(sum(p[0] * p[4] for p in pairs) / words, 4), "misses_word": round(sum(p[0] * p[2] for p in pairs) / words, 4),
            "store_words": words}


def valid_measure(value):
    return type(value) in (int, float) and 0 <= value <= sys.float_info.max


def unique_fields(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("duplicate field")
    return record


def complete_store_trace(d, stores, answers, client, lines):
    """Match serial engine calls against the decode log, then reconstruct the client answers."""
    # DS4_CTXDRAFT_LOG numbers requests at ctx_begin. LS numbers them at completion.
    # In these single-session legs the order is the same. The tee numbers POSTs, not calls.
    calls = {}
    last = None
    warm = 0
    depth = None
    for line in read(os.path.join(d, "steps.csv")).splitlines():
        if line.startswith("# ctxdraft-log "):
            limits = re.search(r" max=([0-9]+) rows=([0-9]+)\b", line)
            if not limits:
                return False
            depth = min(int(limits[1]), int(limits[2]) - 1)
        if not line or line.startswith("#"):
            continue
        fields = line.split(",")
        if len(fields) < 9 or fields[3] not in ("plain", "verify"):
            return False
        if not all(fields[i].isascii() and fields[i].isdigit() for i in (1, 2, 5, 6, 7)):
            return False
        try:
            t, ms = float(fields[0]), float(fields[8])
            req, pos = int(fields[1]), int(fields[2])
            offered, kept, rows = map(int, fields[5:8])
        except ValueError:
            return False
        if not valid_measure(t) or not valid_measure(ms):
            return False
        if req <= 1 or (client and t < client["t0"]):  # startup, ping, earlier POSTs
            if calls:
                return False
            warm = max(warm, req)
            continue
        if (fields[3] == "plain") != (offered == 0) or kept > offered or rows != offered + 1:
            return False
        if depth is not None and offered > depth:
            return False
        if req not in calls:
            if last is not None and req != last + 1:
                return False
            calls[req] = (pos, t, t, pos, 0)
            last = req
        prompt, start, prev, expected_pos, count = calls[req]
        if req != last or t < prev or pos != expected_pos:
            return False
        calls[req] = (prompt, start, t, pos + kept + 1, count + 1)

    # An exact sequence rejects missing, duplicate, reordered and stray summaries.
    if not calls or list(calls) != [r["req"] for r in stores]:
        return False
    first_req = next(iter(calls))
    if client:
        if first_req <= 1 or (warm and first_req != warm + 1):
            return False
        prompt = calls[first_req][0]
        usage, timing = client.get("usage") or {}, client.get("timings") or {}
        if not isinstance(usage, dict) or usage.get("prompt_tokens") != prompt:
            return False
        if "cache_n" in timing or "prompt_n" in timing:
            if any(type(timing.get(k)) is not int or timing[k] < 0 for k in ("cache_n", "prompt_n")):
                return False
            if timing["cache_n"] + timing["prompt_n"] != prompt:
                return False
    elif first_req != 2:
        return False

    # Serial done records include the ping and warm calls. An intact mirror
    # cannot replace missing JSONL summaries, but completions must agree.
    done = []
    for line in lines:
        if "[one-serve] done" in line:
            m = re.search(r"\[one-serve\] done cmd=GEN slot=\d+ gen=(\d+) prompt=(\d+)\b", line)
            if not m:
                return False
            done.append(m.groups())
    if done and len(done) != last:
        return False

    # A continuation's prompt includes the preceding generation plus the tokens
    # injected by the server (chain_tokens). They count in answers, never in store_words.
    remaining = 0
    end_pos = 0
    end_time = 0
    for row in stores:
        prompt, first, last_step, step_end, count = calls[row["req"]]
        if done and done[row["req"] - 1] != (str(row["tokens"]), str(prompt)):
            return False
        if type(row.get("prompt")) is not int or row["prompt"] != prompt:
            return False
        # Step times are printed to milliseconds. LS t0_ns is the previous flush.
        if first < round(end_time, 3) or last_step > round(row["t1_ns"] / 1e9, 3):
            return False
        end_time = row["t1_ns"] / 1e9
        continuation = remaining > 0
        if not continuation:
            remaining = next(answers, None)
            if type(remaining) is not int or remaining <= 0:
                return False
        else:
            injected = prompt - end_pos
            if not 0 <= injected < INJECT_MAX:
                return False
            remaining -= injected
        remaining -= row["tokens"]
        if remaining < 0:
            return False
        # Prefill samples once. Validate the final call too, even when the
        # claimed generation consumes the entire answer (including injections).
        end_pos = prompt + row["tokens"]
        extra = end_pos - step_end
        if extra == 1:
            continue
        # Historical continuations could finish with one unlogged room-one
        # step. Require evidence of both extra core steps. A lost event alone
        # proves nothing, and a short LB count cannot supply that evidence.
        if continuation and not remaining and extra == 2 and row.get("steps") == count + 2:
            continue
        # Legacy client-backed cancellation can include the first sample in
        # the CSV. Require a following call and the independent POST total.
        if client and not done and not continuation and remaining and extra == 0 and row.get("steps") == row["tokens"]:
            continue
        return False
    return remaining == 0 and not list(answers)


def ls_store_values(d, lines, win=None, *, measured=False, answers=(), client=None):
    """Prefer trace files to the stderr mirror. Never average a partial measured trace."""
    raw = []
    if os.path.isdir(d):
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".jsonl") and fn != "requests.jsonl":
                raw.extend(read(os.path.join(d, fn)).splitlines())
    if not raw:
        raw = [l for l in lines if "[one-trace] " in l]
    if measured and win is not None:
        # WIN_TOL locates the POST in the rounded window. It must not admit a prior completion.
        if not client or not all(valid_measure(client.get(k)) for k in ("t0", "t1")) or client["t0"] >= client["t1"]:
            return {}
        lo, hi = client["t0"] * 1e9, client["t1"] * 1e9
    elif win is not None:
        if not all(valid_measure(win.get(k)) for k in ("t0_epoch", "t1_epoch")):
            return {}
        lo = (win["t0_epoch"] - WIN_TOL) * 1e9
        hi = (win["t1_epoch"] + WIN_TOL) * 1e9
    stores, lanes, seen = [], [], set()
    for line in raw:
        payload = line.split("[one-trace] ", 1)[-1].strip()
        if not payload:
            continue
        try:
            rec = json.loads(payload, object_pairs_hook=unique_fields if measured else None)
        except ValueError:
            if '"LS"' in payload or '"store_wait_ms"' in payload:
                return {}
            continue
        if not isinstance(rec, dict) or rec.get("tp") != "LS":
            continue
        if measured:
            req = rec.get("req")
            if type(req) is not int or req < 1 or req in seen:
                return {}
            seen.add(req)
            if win is None and req == 1:  # leg a ping
                continue
        if measured or win is not None:
            end = rec.get("t1_ns")
            if type(end) is not int or not 0 < end <= sys.maxsize:
                return {}
            if win is not None and not lo <= end <= hi:
                continue
        tokens = rec.get("tokens")
        if type(tokens) is not int or not 0 < tokens <= sys.maxsize:
            return {}
        if measured and "store_n" in rec and (type(rec["store_n"]) is not int or rec["store_n"] <= 0):
            return {}
        if measured or "store_wait_ms" in rec:
            if not valid_measure(rec.get("store_wait_ms")) or not valid_measure(rec.get("store_misses", 0)):
                return {}
            stores.append(rec)
        if "lane_wait_ms" in rec:
            if not valid_measure(rec["lane_wait_ms"]):
                return {}
            lanes.append(rec)
    if measured and not complete_store_trace(d, stores, iter(answers), client, lines):
        return {}
    out = {}
    if stores:
        words = sum(r["tokens"] for r in stores)
        out["store_words"] = words
        out["store_wait_ms"] = round(sum(r["store_wait_ms"] for r in stores) / words, 4)
        if any("store_misses" in r for r in stores):
            out["misses_word"] = round(sum(r.get("store_misses", 0) for r in stores) / words, 4)
    if lanes:
        out["lane_wait_ms"] = round(sum(r["lane_wait_ms"] for r in lanes) / sum(r["tokens"] for r in lanes), 3)
    return out if all(valid_measure(x) for x in out.values()) else {}


def flow_sum(lines):
    f = [RX_FLOW.search(l) for l in lines]
    f = [m for m in f if m]
    return {"flow_reads": len(f), "it_file": sum(int(m.group(1)) for m in f), "unbuffered_gb": round(sum(float(m.group(2)) for m in f), 2)}


def lane_wait(lines):
    """report row: the ms a token that the card waited for the CPU lane (the "per word" lines, weighted by their word counts)"""
    w = [(int(m.group(1)), float(m.group(2))) for m in (RX_WORD.search(l) for l in lines) if m]
    words = sum(n for n, _ in w)
    return {"lane_wait_ms": round(sum(n * x for n, x in w) / words, 3)} if words else {}


def _parse_env_ts(ts_str):
    base, _, frac = ts_str.strip().partition(".")
    dt = datetime.datetime.strptime(base, "%Y/%m/%d %H:%M:%S")
    return dt.timestamp() + (float("0." + frac) if frac else 0.0)


def _classify_busy(rows):
    busy = [(sm, temp, mask) for _, sm, temp, util, mask in rows if util >= 50.0 and sm > 0]
    if not busy:
        return {"leg_class": "none", "busy_samples": 0}
    med = statistics.median(b[0] for b in busy)
    th = 100.0 * sum(1 for b in busy if b[2] & 0x20) / len(busy)
    hw = sum(1 for b in busy if b[2] & 0xC8)
    return {"leg_class": "H" if hw else "N" if th <= 10.0 else "T" if th >= 75.0 else "X", "th_pct": round(th, 1),
            "clk_med": med, "clk_stable_pct": round(100.0 * sum(1 for b in busy if abs(b[0] - med) <= 0.02 * med) / len(busy), 1),
            "temp_max": max(b[1] for b in busy), "busy_samples": len(busy)}


def leg_env_window(leg, w=None, lines=None, text=""):
    """Rule 3 measured window [t_start, t_end]: req 2..end for leg a (fallback engine started), warm-once window for legs b/c."""
    if leg in ("b", "c") and w is not None and w.get("t0_epoch") is not None and w.get("t1_epoch") is not None:
        return float(w["t0_epoch"]), float(w["t1_epoch"]) + 1.0, "warm_once_win"
    if leg == "a":
        ls_reqs = []
        for l in (lines or ()):
            if "[one-trace] " not in l or '"tp"' not in l:
                continue
            try:
                rec = json.loads(l.split("[one-trace] ", 1)[1])
            except ValueError:
                continue
            if isinstance(rec, dict) and rec.get("tp") == "LS":
                ls_reqs.append(rec)
        r2 = [rec for rec in ls_reqs if rec.get("req") == 2 and isinstance(rec.get("t0_ns"), (int, float))]
        if r2:
            t_start = float(r2[0]["t0_ns"]) / 1e9
            t1s = [float(rec["t1_ns"]) for rec in ls_reqs if isinstance(rec.get("t1_ns"), (int, float))]
            t_end = (max(t1s) / 1e9 + 1.0) if t1s else None
            return t_start, t_end, "leg_a_req2"
        m = RX_STARTED.search(text or "")
        if m:
            t_start = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
            return t_start, None, "engine_started"
    return None, None, "all_rows"


def card_class(path, t_start=None, t_end=None):
    """CARD-KIT-RULES.md rules 2 to 5 on the 1 s samples of envlog.sh, with optional Rule 3 [t_start, t_end] window."""
    parsed = []
    for l in read(path).splitlines():
        if not l.startswith("20"):
            continue
        x = l.split(", ")
        try:
            util, sm, temp, mask = float(x[6].split()[0]), float(x[3].split()[0]), int(x[5]), int(x[7], 16)
        except (IndexError, ValueError):
            continue
        try:
            ts = _parse_env_ts(x[0])
        except ValueError:
            ts = None
        parsed.append((ts, sm, temp, util, mask))
    raw = _classify_busy(parsed)
    used_window = False
    res = dict(raw)
    if t_start is not None:
        win_rows = [r for r in parsed if r[0] is not None and r[0] >= t_start and (t_end is None or r[0] <= t_end)]
        if win_rows:
            res = _classify_busy(win_rows)
            used_window = True
    res["raw_leg_class"] = raw.get("leg_class")
    res["raw_th_pct"] = raw.get("th_pct")
    res["raw_busy_samples"] = raw.get("busy_samples", 0)
    res["window_basis"] = "window" if used_window else "all_rows"
    return res


def load_requests(d):
    out = []
    for l in read(os.path.join(d, "requests.jsonl")).splitlines():
        if l.strip():
            out.append(json.loads(l))
    return sorted(out, key=lambda r: r["n"])


def measured_requests(reqs, w):
    """the client requests of the measured window w (a window of warm-once.json): those that start inside it. The warm-up requests of free length are
    not measured. The window file rounds its times to 0.01 s. The margin WIN_TOL (0.05 s) is right for the LAST window of the file only: no request starts
    after it, and the nearest request that starts before it starts 4.13 s or more before it (records of kitab-u5a-b-1, -b-2, -c-1). It is NOT right
    for a window that another window follows: the next window starts 0.00 to 0.02 s after its t1_epoch and its first request 0.011 to 0.042 s later, so
    the margin takes the first requests of the next window (the warm-up window of kitab-u5a-b-1 and -b-2 gets 20 requests and has 18 rows; that of
    kitab-u5a-c-1 gets 4 and has 3). Each measured window (sess2, one20, ctx111k) is the last window of its load (dsv41_warm_once5.py:291, :303, :313).
    A window that is not the last one gives NO DATA at the count check of parse_run (requests inside the window against the rows of the window)."""
    return [q for q in reqs if w["t0_epoch"] - WIN_TOL <= q["t0"] <= w["t1_epoch"] + WIN_TOL]


def tee_keys(reqs):
    """(key, record): key = (first body of the thread = the stream, place in the thread): stable when 2 streams run in another order"""
    first, count, out = {}, {}, []
    for r in reqs:
        t = r.get("thread", "")
        first.setdefault(t, r["body_sha"])
        count[t] = count.get(t, 0) + 1
        out.append(("%s#%d" % (first[t], count[t]), r))
    return out


def tee_answers(reqs):
    return {k: json.dumps([r.get("content"), r.get("reasoning"), r.get("tools"), r.get("finish"), (r.get("timings") or {}).get("predicted_n")])
            for k, r in tee_keys(reqs)}


def meas_of(finish, tokens, errors):
    """what the envelope of part 1 reads: the count of the measured requests, their errors, the finish reason and the token count of each"""
    return {"requests": len(finish), "errors": errors, "finish": finish, "tokens": tokens}


def tee_meas(reqs, rows):
    kr = tee_keys(reqs)
    return meas_of({k: r.get("finish") for k, r in kr}, {k: (r.get("timings") or {}).get("predicted_n") for k, r in kr}, sum(1 for x in rows if x.get("error")))


def lock_row(leg, path=None):
    """the lock row of the leg = DATA in the leg table of kitab_legs.sh (LOCK_LOAD_<leg>=, LOCK_SETS_<leg>=, LOCK_WIN_<leg>=). {} when one field is empty
    or the file is absent: a leg without a lock row cannot be locked (FAULT of the gate). The scorer holds no family name and no value of a row."""
    row = {f: v for f, l, v in RX_LOCKROW.findall(read(path or LEGS_FILE)) if l == leg}
    return row if all(row.get(f) for f in ("LOAD", "SETS", "WIN")) else {}      # KEEP is optional (empty = no row, the start keeps the launch default): it is in the row so that the score json shows it


def req_counts(reqs):
    """the prefix counts of the measured requests of a start: key (see tee_keys) -> [cache_n, prompt_n] of its timings (None when the request has none)"""
    return {k: [(r.get("timings") or {}).get("cache_n"), (r.get("timings") or {}).get("prompt_n")] for k, r in tee_keys(reqs)}


def req_n_diff(fa, fb):
    """the requests in which the lock starts FA and FB do not have equal cache_n and prompt_n (proof item 3 of the g4-b lock: another prefix depth gives
    another prefill split and other bits). A leg that keeps no requests.jsonl (leg a) has no req_n in both runs: no check, no diff."""
    a, b = fa.get("req_n"), fb.get("req_n")
    if a is None and b is None:
        return []
    if a is None or b is None:
        return ["%s has no request counts in its run.json" % ("FA" if a is None else "FB")]
    bad = ["request %s: FA cache_n %s prompt_n %s, FB cache_n %s prompt_n %s" % (k, a[k][0], a[k][1], b[k][0], b[k][1])
           for k in sorted(set(a) & set(b)) if a[k] != b[k] or None in a[k] or None in b[k]]
    bad += ["request %s is in %s only" % (k, "FA" if k in a else "FB") for k in sorted(set(a) ^ set(b))]
    return bad


def request_chains(lines):
    """The client requests of the engine log. Each one is a list of request lines (number, prompt, reused, read, read ms, generated, decode ms).
    The list holds the requests in the order of their first lines.
    The server can inject a few tokens after an answer and continue. The next line reuses (prompt + generated) of the line before it.
    It reads only the injected tokens (below INJECT_MAX).
    The lines are taken in the order of their numbers: a request gets its number when it starts. 2 chats print their lines in the order of
    the ends, so the order of the log is not used.
    Returns None when a number comes twice: the log holds 2 engine runs."""
    req = sorted(tuple(int(x) for x in m.groups()) for m in map(RX_REQ.search, lines) if m)
    if len({x[0] for x in req}) != len(req):
        return None
    chains, ends = [], {}      # ends: tokens at the end of a line -> the chains that wait for a continuation there
    for x in req:
        rid, prompt, reused, read, _, gen, _ = x
        if read < INJECT_MAX and ends.get(reused):
            c = ends[reused].pop()
            chains[c].append(x)
        else:
            c = len(chains)
            chains.append([x])
        ends.setdefault(prompt + gen, []).append(c)
    return chains


def chain_tokens(c):
    """the tokens that the client got: those that the engine generated + those that the server injected (the read of each continuation)"""
    return sum(x[5] for x in c) + sum(x[3] for x in c[1:])


def req_timings_values(tee, *, require_generated=False):
    """ms_token, read_ms and wall_ms from requests.jsonl, the same definition for both loops (ruling PLAN-BENCH-16dec.md L.1). No value changes by a factor.
    read_ms = the sum of prompt_ms of the timings of the measured requests. ms_token = the sum of predicted_ms / the sum of the generated tokens (all parts of
    each request; the tokens that the server injected are not counted). wall_ms = the sum of (t1 - t0) of the measured requests, the client clock of u0ds_tee.py
    (a request without a valid clock gives no wall_ms: the caller reports it).
    Clock check (ruling N.2, both loops): prompt_ms + predicted_ms of a measured request is not above CLOCK_FACTOR x 1000 x (t1 - t0). If it is: no value
    and the reason "the timings are above the client clock". A request with an invalid clock (no t0 or t1, or t1 below t0) is not checked here: it gives
    no wall_ms, and take_request_values names that."""
    tms = [q.get("timings") for q in tee]
    if not tms or any(not t or t.get("prompt_ms") is None or t.get("predicted_ms") is None for t in tms):
        return None, "requests.jsonl timings absent for %d measured requests" % len(tee)
    for q, t in zip(tee, tms):
        # predicted_n includes injected text. It is not an independent
        # generated-token count for a measured one-loop store comparison.
        if require_generated:
            if (not valid_measure(t.get("prompt_ms")) or type(t.get("predicted_n")) is not int
                    or any(not valid_measure(t.get(k)) or not t[k] for k in ("predicted_ms", "predicted_per_token_ms"))
                    or not valid_measure(t["predicted_ms"] / t["predicted_per_token_ms"])):
                return None, "no independent generation timing"
        a, b = q.get("t0"), q.get("t1")
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and b >= a and float(t["prompt_ms"]) + float(t["predicted_ms"]) > CLOCK_FACTOR * 1000.0 * (b - a):
            return None, "the timings are above the client clock (request %s: prompt_ms + predicted_ms %.0f ms, client clock %.0f ms)" % (
                q.get("n"), float(t["prompt_ms"]) + float(t["predicted_ms"]), 1000.0 * (b - a))
    gen = 0
    dec_ms = 0.0
    read_ms = 0.0
    for t in tms:
        pms = float(t["predicted_ms"])
        pn = int(t.get("predicted_n") or 0)
        dec_ms += pms
        read_ms += float(t["prompt_ms"])
        ppt = t.get("predicted_per_token_ms")
        if ppt and float(ppt) > 0:
            gen += round(pms / float(ppt))
        elif pn > 0:
            gen += pn
    out = {"read_ms": round(read_ms), "gen_tokens": gen, "total_request_ms": round(read_ms + dec_ms)}
    if gen > 0:
        out["ms_token"] = round(dec_ms / gen, 4)
    clocks = [(q.get("t0"), q.get("t1")) for q in tee]
    if clocks and all(isinstance(a, (int, float)) and isinstance(b, (int, float)) and b >= a for a, b in clocks):
        out["wall_ms"] = round(1000.0 * sum(b - a for a, b in clocks))
    return out, None


def take_request_values(r, v, tv):
    """put the values of req_timings_values into the run: the missing items name the reason (NO DATA, exit 4)"""
    v["ms_token"] = tv["ms_token"]
    r["report"]["gen_tokens"] = tv["gen_tokens"]
    r["report"]["total_request_ms"] = tv["total_request_ms"]
    v["read_ms"] = tv["read_ms"]
    if "wall_ms" in tv:
        v["wall_ms"] = tv["wall_ms"]
    else:
        r["missing"].append("wall_ms: a measured request has no valid client clock (t0, t1) in requests.jsonl")


def window(d, name):
    try:
        w = json.load(open(os.path.join(d, "warm-once.json")))
    except (OSError, ValueError):
        return None, {}
    for x in w.get("windows", []):
        if x["name"] == name:
            return x, w
    return None, w


def parse_run(root, rundir, leg):
    d = os.path.join(root, rundir)
    meta = dict(l.split(" ", 1) for l in read(os.path.join(d, "meta.txt")).splitlines() if " " in l)
    text = read(os.path.join(d, "engine.log"))
    lines = text.splitlines()
    r = {"score_v": SCORER_V, "run": meta.get("run"), "side": meta.get("side"), "package": meta.get("package"), "rc": meta.get("rc"), "values": {},
         "answers": {}, "meas": {}, "proof": {}, "report": {}, "missing": []}
    lock = meta.get("run") in LOCK_RUNS.values()      # a lock start (FA, FB, FA2): its measured window is the one of the lock row, not a speed value
    row = lock_row(leg) if lock else {}
    wname = row.get("WIN") if lock else WINDOW.get(leg)
    if lock and not row:
        r["missing"].append("lock run %s: leg %s has no lock row" % (meta.get("run"), leg))
    if meta.get("t0") and meta.get("t1"):
        r["report"]["run_s"] = round(float(meta["t1"]) - float(meta["t0"]))
    r["placement"] = sorted({m.group(1) for m in (RX_PLACE.search(l) for l in lines) if m})
    r["report"]["decode_path"] = sorted({m.group(1).strip()[:120] for m in (RX_PATH.search(l) for l in lines) if m})
    r["retired"] = [l.strip()[:200] for l in lines if "is ignored: the DeepSeek decode stream lane is removed" in l]
    r["noroom"] = sorted({re.sub(r"^.*?\] ", "", l.strip())[:200] for l in lines if "NOROOM" in l})
    for l in lines:
        m = RX_VRAM.search(l)
        if m:
            r["report"]["card_experts"] = "%s of %s" % m.groups()
        m = RX_SLOTS.search(l)
        if m:
            r["report"]["store_slots"] = "%s slots, %s GB" % m.groups()
    r["report"]["pinned"] = sorted({l.split("STATE ", 1)[1][:200] for l in lines if "[one-huge] STATE" in l})
    r["report"]["gave_back"] = sum(1 for l in lines if "gave back" in l)
    w, whole = (window(d, wname) if leg in ("b", "c") else (None, {}))
    wt0, wt1, wbasis = leg_env_window(leg, w=w, lines=lines, text=text)
    cc = card_class(os.path.join(d, "env.gpu"), t_start=wt0, t_end=wt1)
    if cc.get("window_basis") == "window":
        cc["window_basis"] = wbasis
    r["report"].update(cc)
    smp = []
    for l in read(os.path.join(d, "sampler.txt")).splitlines():
        if l.strip():
            smp.append(dict(zip(l.split()[1::2], l.split()[2::2])))
            try:
                smp[-1]["_t"] = float(l.split()[0])      # the samples are read in TIME order (the write proof)
            except ValueError:
                smp[-1]["_t"] = float(len(smp))
    for k in ("VmPin_kb", "VmLck_kb", "card_mib"):
        v = [int(s[k]) for s in smp if s.get(k, "").isdigit()]
        if v:
            r["report"]["max_" + k] = max(v)
    ilv = [m for m in (RX_ILV.search(l) for l in lines) if m]
    if ilv:
        r["report"]["ilv_ms_step"] = "%s ms over %s steps" % (ilv[-1].group(2), ilv[-1].group(1))
    r["report"]["loop"] = "one" if ONE_LOOP in text else "old"
    v = r["values"]
    sv = {}
    one_store = leg in ("a", "c") and r["report"]["loop"] == "one"
    warm = r["run"] in ("W1", "W2", "W3")

    if leg == "a":
        srows = steps_rows(os.path.join(d, "steps.csv"))
        toks = sum(1 if k == "plain" else kept + 1 for k, kept, _ in srows)
        if toks:
            v["ms_token"] = round(sum(ms for _, _, ms in srows) / toks, 4)
            r["report"]["gen_tokens"] = toks
        rd = [(int(m.group(1)), int(m.group(2))) for m in map(RX_STREAM.search, lines) if m]
        if rd:
            v["read_ms"] = sum(x[1] for x in rd)
            r["report"]["read_tokens"] = sum(x[0] for x in rd)
        rows = [tuple(int(x) for x in m.groups()) for m in (RX_SERVE.search(l) for l in lines) if m]      # the old loop only: report rows
        dec = [x for x in rows if x[4] > 1]
        if dec:
            r["report"]["serve_ms_token"] = round(sum(x[5] for x in dec) / sum(x[4] for x in dec), 4)
            r["report"]["serve_gen_tokens"] = sum(x[4] for x in dec)
            r["report"]["serve_read_ms"] = sum(x[3] for x in rows)
            r["report"]["total_request_ms"] = sum(x[3] + x[5] for x in rows)
        r["report"].update(lane_wait(lines))
        p = steps_plain(os.path.join(d, "steps.csv"))
        if p:
            v["plain_ms"] = round(statistics.median(p), 4)
        if not one_store:
            sv = store_values(word_store(lines))
        fs = flow_sum(lines)
        r["report"].update(fs)
        r["proof"] = {"read": fs["it_file"] > 0 and fs["unbuffered_gb"] > 0}
        try:
            u = json.load(open(os.path.join(d, "a.json")))["legs"]["u1"]
            r["report"]["key"] = u.get("key")
            r["report"]["start_s"] = u.get("start_s")
            r["answers"] = {str(i + 1): json.dumps(a, sort_keys=True) for i, a in enumerate(u.get("answers") or [])}
            r["meas"] = meas_of({str(i + 1): a.get("finish") for i, a in enumerate(u["answers"])}, {str(i + 1): a.get("tokens") for i, a in enumerate(u["answers"])}, 0)
        except (OSError, ValueError, KeyError, AttributeError):
            pass
        if len(r["answers"]) != 6:
            r["missing"].append("answers: %d of 6" % len(r["answers"]))

    elif leg == "b":
        reqs = load_requests(d)
        tee = []
        if w is None:
            r["missing"].append("window %s (%s)" % (wname, whole.get("error")))
        else:
            tee = measured_requests(reqs, w)
            r["answers"], r["meas"] = tee_answers(tee), tee_meas(tee, w["rows"])
            if len(tee) != len(w["rows"]):
                r["missing"].append("measured requests: %d in requests.jsonl inside the window %s, %d rows in the window" % (len(tee), wname, len(w["rows"])))
            rows = [x for x in w["rows"] if not x.get("error") and x.get("answer_tokens") and x.get("prompt_tokens")]
            if len(rows) != len(w["rows"]) or not rows:
                r["missing"].append("%s rows with values: %d of %d" % (wname, len(rows), len(w["rows"])))
            elif not lock and len(tee) == len(w["rows"]):
                tv, terr = req_timings_values(tee)
                if terr or not tv.get("ms_token"):
                    r["missing"].append("request timings: %s" % (terr or "0 generated tokens"))
                else:
                    take_request_values(r, v, tv)
            r["report"]["fixed_ok"] = (w.get("fixed") or {}).get("fixed_ok")      # report row (the lock window one20 holds it too: dsv41_warm_once5.py one_run)
            io = [q for q in tee if q.get("p0") and q.get("p1")]
            io = [q for q in io if "read_bytes" in q["p0"] and "read_bytes" in q["p1"]]
            rb = (max(q["p1"]["read_bytes"] for q in io) - min(q["p0"]["read_bytes"] for q in io)) if io else 0
            r["report"]["read_gb_sess2"] = round(rb / 1e9, 2)
            r["proof"] = {"read": rb > 0}
            r["report"].update(flow_sum(lines))
        if not r["proof"]:
            r["proof"] = {"read": False}

    else:
        reqs = load_requests(d)
        tee = []
        rows = []
        if w is None:
            r["missing"].append("window %s (%s)" % (wname, whole.get("error")))
        else:
            tee = measured_requests(reqs, w)
            r["answers"], r["meas"] = tee_answers(tee), tee_meas(tee, w["rows"])
            if len(tee) != len(w["rows"]):
                r["missing"].append("measured requests: %d in requests.jsonl inside the window %s, %d rows in the window" % (len(tee), wname, len(w["rows"])))
            rows = [x for x in (w.get("rows") or []) if not x.get("error") and x.get("answer_tokens") and x.get("prompt_tokens")]
            if len(rows) != len(w.get("rows") or []) or not rows:
                r["missing"].append("%s rows with values: %d of %d" % (wname, len(rows), len(w.get("rows") or [])))
        if w is not None and not r["missing"]:
            r["report"]["read_tokens"] = w.get("read_tokens") or (w.get("summary") or {}).get("read_tokens") or sum(x.get("prompt_tokens") or 0 for x in rows)
            p = steps_plain(os.path.join(d, "steps.csv"), w["t0_epoch"])
            if p:
                v["plain_ms"] = round(statistics.median(p), 4)
            if not lock and len(tee) == len(w["rows"]):
                tv, terr = req_timings_values(tee, require_generated=one_store and not warm)
                if terr or not tv.get("ms_token"):
                    r["missing"].append("request timings: %s" % (terr or "0 generated tokens"))
                else:
                    take_request_values(r, v, tv)
            at = [i for i, l in enumerate(lines) if (m := RX_SERVE.search(l)) and int(m.group(3)) >= 50000]
            if at:
                i = at[-1]
                segs = [m.groups() for l in lines[i:] if (m := RX_SERVE.search(l))]
                sgen = sum(int(g[4]) for g in segs)
                if sgen:
                    r["report"]["serve_ms_token"] = round(sum(int(g[5]) for g in segs) / sgen, 4)
                r["report"]["serve_read_ms"] = sum(int(g[3]) for g in segs)
                r["report"].update(lane_wait(lines[i + 1:]))
                if not one_store:
                    sv = store_values(word_store(lines[i + 1:]))
            big_stream = [l for l in lines if (m := RX_STREAM.search(l)) and int(m.group(1)) >= 50000]
            if big_stream:
                fs = flow_sum(big_stream)
            elif at:
                prev = max([j for j in range(at[-1]) if RX_SERVE.search(lines[j])], default=-1)
                fs = flow_sum(lines[prev + 1:at[-1]])
            else:
                fs = flow_sum(lines)
            r["report"].update(fs)
            r["proof"] = {"read": fs["it_file"] > 0 and fs["unbuffered_gb"] > 0}
        if not r["proof"]:
            r["proof"] = {"read": False}

    if one_store and not lock and (leg == "a" or w is not None):
        # ctx111k has one measured POST, possibly split into multiple engine requests.
        client = tee[0] if leg == "c" and len(tee) == 1 else None
        if client and any(q is not client and (not valid_measure(q.get("t1")) or q["t1"] > client["t0"]) for q in reqs):
            client = None  # the last window cannot share an engine interval with a warm-up
        answers = r["meas"].get("tokens", {}).values()
        sv = ls_store_values(d, lines, w, measured=not warm, answers=answers, client=client)
        if leg == "c" and not warm and sv.get("store_words") != r["report"].get("gen_tokens"):
            sv = {}
    r["report"].update(sv)
    if "store_wait_ms" in sv:
        v["store_wait_ms"] = sv["store_wait_ms"]
    if lock and leg in ("b", "c"):
        r["req_n"] = req_counts(tee)      # unit kitab: the lock judge compares cache_n and prompt_n of FA and FB request by request
    if not lock:      # a lock start gives tokens and proofs, no speed value
        for k in DECISIVE[leg]:
            if k == "store_wait_ms" and one_store and warm:  # unscored warm-up or rehearsal
                continue
            if k not in v:
                r["missing"].append("value " + k)
    if not r["placement"]:
        r["missing"].append("placement hash line")
    return r


def run_line(r, leg):
    vals = " ".join("%s=%s" % (k, r["values"].get(k)) for k in DECISIVE[leg])
    rep = r["report"]
    return "run %-3s %s %s | %s | class %s clk %s temp %s | placement %s | proof %s | %s s" % (
        r["run"], r["side"], r["package"], vals, rep.get("leg_class"), rep.get("clk_med"), rep.get("temp_max"), ",".join(r["placement"]),
        ",".join(k for k, ok in r["proof"].items() if ok) or "none", rep.get("run_s"))


def differ(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def envelope(b, ref, a_list):
    """part 1, case B: the timed run b keeps the envelope of the runs A (PASSLINE-P1-15dec.md 4.1): 0 request errors, the count of measured requests of
    run 1, the finish reason of each request in the set of the runs A. Token count (fix round of KIT-AB-LOCK, finding B2): a request that ends by length
    has the count of the cap, so its count lies in [min, max] of the runs A that ended it by length too; a request that ends early (tool_calls, stop)
    ends where the model ends, its count varies between runs (kitab-u5a-b-2: 170 to 190), so it needs only a positive count (the exact equality of
    the tokens is the test FA equals FB of the lock pair). Returns the list of the faults."""
    bad, m, m1 = [], b["meas"], ref["meas"]
    if m["errors"]:
        bad.append("%d request errors" % m["errors"])
    if m["requests"] != m1["requests"] or set(m["tokens"]) != set(m1["tokens"]):
        bad.append("%d measured requests, run 1 has %d (the requests are the same set: %s)" % (m["requests"], m1["requests"], set(m["tokens"]) == set(m1["tokens"])))
    for k, fin in sorted(m["finish"].items()):
        seen = {a["meas"]["finish"].get(k) for a in a_list}
        if fin not in seen:
            bad.append("request %s: finish reason %s, the runs A have %s" % (k, fin, sorted(str(x) for x in seen)))
    for k, t in sorted(m["tokens"].items()):
        if m["finish"].get(k) == "length":
            ta = [a["meas"]["tokens"].get(k) for a in a_list if a["meas"]["finish"].get(k) == "length" and a["meas"]["tokens"].get(k) is not None]
            if t is None or (ta and not min(ta) <= t <= max(ta)):
                bad.append("request %s: %s tokens, the runs A that ended it by length have %s to %s" % (k, t, min(ta) if ta else None, max(ta) if ta else None))
        elif t is None or t <= 0:
            bad.append("request %s: finish reason %s with %s tokens (an early stop needs a positive token count)" % (k, m["finish"].get(k), t))
    return bad


def lock_judge(out, runs, leg):
    """part 1, case B (the runs A differ): the lock pair of the leg row. Faults and fails go to out; returns 11 (run FA and FB), 12 (run FA2) or 0."""
    row = lock_row(leg)
    lk = out["lock"] = {"row": row, "verdict": None}
    if not row:
        out["fault"].append("part 1: the runs A differ and leg %s has no lock row in kitab_legs.sh (no lock row: the tip does not repeat, FAULT of the gate)" % leg)
        lk["verdict"] = "FAULT"
        return 0
    fa, fb, fa2 = (runs.get(LOCK_RUNS[k]) for k in ("A", "B", "ctrl"))
    if fa is None or fb is None:
        lk["verdict"] = "NEED"
        return 11
    for r, side in ((fa, "FA"), (fb, "FB")):
        if not r["proof"] or not all(r["proof"].values()):
            out["fault" if side == "FA" else "fail"].append("part 3: lock run %s has no SSD proof %s%s" % (side, r["proof"], " (not a baseline)" if side == "FA" else ""))
    if fa["retired"]:
        out["fault"].append("part 0: lock run FA has a retired stream switch line")
    if fb["placement"] != fa["placement"]:
        out["fail"].append("part 0: lock run FB placement %s differs from FA %s" % (fb["placement"], fa["placement"]))
    if set(fb["noroom"]) - set(fa["noroom"]):
        out["fail"].append("part 0: lock run FB has a NOROOM line that FA does not have")
    if fb["retired"]:
        out["fail"].append("part 0: lock run FB has a retired stream switch line: %s" % fb["retired"][0][:120])
    # PASSLINE-P1 §4.1: defer the prefix verdict until FA2 resolves differing answers.
    answer_diff = differ(fa["answers"], fb["answers"])
    if answer_diff and fa2 is None:
        lk["verdict"] = "NEED CTRL"
        return 12
    nd = req_n_diff(fa, fb)
    if nd:      # unit kitab: FA and FB must reuse and read the same tokens in every request, or their answers are no test of the candidate
        out["fail"].append("part 1: lock runs FA and FB differ in cache_n or prompt_n in %d request(s), the lock is not valid: %s" % (len(nd), "; ".join(nd[:8])))
    if not answer_diff:
        lk["verdict"] = "FAIL" if nd else "PASS"
        return 0
    if fa2["placement"] != fa["placement"]:
        out["fault"].append("part 0: lock control FA2 placement %s differs from FA %s" % (fa2["placement"], fa["placement"]))
    if not fa2["proof"] or not all(fa2["proof"].values()):      # FA2 is a start of package A like FA: the same checks (fix round, finding NB1)
        out["fault"].append("part 3: lock run FA2 has no SSD proof %s (not a control)" % fa2["proof"])
    if fa2["retired"]:
        out["fault"].append("part 0: lock run FA2 has a retired stream switch line")
    if set(fa2["noroom"]) - set(fa["noroom"]):
        out["fault"].append("part 0: lock run FA2 has a NOROOM line that FA does not have")
    if differ(fa["answers"], fa2["answers"]):
        lk["verdict"] = "FAULT"
        out["fault"].append("part 1: lock control FA2 differs from FA in %s: the lock row does not repeat (FAULT of the gate)" % differ(fa["answers"], fa2["answers"])[:8])
    else:
        lk["verdict"] = "FAIL"
        out["fail"].append("part 1: lock run FB answers differ from FA in %s and the control FA2 equals FA: the candidate changes the tokens" % answer_diff[:8])
    return 0


def phase(root, leg, which):
    runs = {}
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name, "run.json")
        if name.startswith("run-") and ".taint-" not in name and os.path.exists(p):
            r = json.load(open(p))
            runs[r["run"]] = r
    if which == "probe3":
        a_runs = ["1", "2"]
        b_runs = ["3"]
    else:
        sets = SETS if which == "final" else SETS[:1]
        a_runs = [n for a, _ in sets for n in a]
        b_runs = [n for _, b in sets for n in b]
    out = {"leg": leg, "phase": which, "values": {}, "fault": [], "fail": [], "nodata": [], "lock": {"row": None, "verdict": "NOT NEEDED"},
           "run_classes": {}}
    timed_set = set(a_runs + b_runs)
    want = [(n, "A" if n in a_runs else "B") for n in a_runs + b_runs] + [(LOCK_RUNS[k], s) for k, s in (("A", "A"), ("B", "B"), ("ctrl", "A")) if LOCK_RUNS[k] in runs]
    for n, side in want:
        if n in runs:
            rep = runs[n]["report"]
            out["run_classes"][n] = {
                "side": side,
                "leg_class": rep.get("leg_class"),
                "th_pct": rep.get("th_pct"),
                "clk_med": rep.get("clk_med"),
                "clk_stable_pct": rep.get("clk_stable_pct"),
                "temp_max": rep.get("temp_max"),
                "busy_samples": rep.get("busy_samples", 0),
                "raw_leg_class": rep.get("raw_leg_class"),
                "raw_th_pct": rep.get("raw_th_pct"),
                "window_basis": rep.get("window_basis"),
            }
    for n, side in want:
        if n not in runs:
            out["nodata"].append("run %s is absent" % n)
        elif runs[n].get("score_v") != SCORER_V:
            out["nodata"].append("run %s: run.json is from an older scorer (score_v %s, this scorer %s): parse the run again with --run" % (n, runs[n].get("score_v"), SCORER_V))
        elif runs[n]["missing"]:
            out["nodata"].append("run %s: %s" % (n, "; ".join(runs[n]["missing"])))
        elif n in timed_set and not isinstance(runs[n].get("values"), dict):
            out["nodata"].append("run %s: missing or invalid values" % n)
        elif n in timed_set and (bad := [k for k in DECISIVE[leg] if not valid_measure(runs[n]["values"].get(k))]):
            out["nodata"].append("run %s: missing or invalid value %s" % (n, ", ".join(bad)))
        elif runs[n]["report"].get("leg_class") == "H":
            out["nodata"].append("run %s: class H" % n)
        elif runs[n]["report"].get("leg_class") in ("X", "T"):
            rep = runs[n]["report"]
            out["nodata"].append("run %s: class %s (th_pct=%s, busy=%s): must be re-run, not scored" % (
                n, rep.get("leg_class"), rep.get("th_pct"), rep.get("busy_samples", 0)))
        elif n in timed_set and (runs[n]["report"].get("leg_class", "none") == "none" or (runs[n]["report"].get("busy_samples") or 0) < MIN_BUSY_SAMPLES):
            rep = runs[n]["report"]
            out["nodata"].append("run %s: leg too short for validity rule (class=%s, busy=%s < %d)" % (
                n, rep.get("leg_class", "none"), rep.get("busy_samples", 0), MIN_BUSY_SAMPLES))
        elif runs[n]["side"] != side:
            out["nodata"].append("run %s has side %s" % (n, runs[n]["side"]))
    if out["nodata"]:
        return finish(root, out, 4)
    ref = runs["1"]
    a_diff = {}
    for n in a_runs:
        r = runs[n]
        d = differ(ref["answers"], r["answers"])
        if d:
            a_diff[n] = d
        if set(r["meas"]["tokens"]) != set(ref["meas"]["tokens"]):
            out["fault"].append("part 1: baseline run %s measured other requests than run 1 (%d against %d)" % (n, r["meas"]["requests"], ref["meas"]["requests"]))
        if r["placement"] != ref["placement"]:
            out["fault"].append("part 0: baseline run %s placement %s differs from run 1 %s" % (n, r["placement"], ref["placement"]))
        if set(r["noroom"]) - set(ref["noroom"]) or r["retired"]:
            out["fault"].append("part 0: baseline run %s has a NOROOM line that run 1 does not have, or a retired stream switch line" % n)
        if not r["proof"] or not all(r["proof"].values()):
            out["fault"].append("part 3: baseline run %s has no SSD proof %s (not a baseline)" % (n, r["proof"]))
    b_diff = {n: differ(ref["answers"], runs[n]["answers"]) for n in b_runs if differ(ref["answers"], runs[n]["answers"])}
    has_lock = bool(lock_row(leg))
    need, env = 0, []
    if a_diff or (b_diff and has_lock):      # case B: the tip does not repeat in the timed speed mode (fix round, finding B4: also when the 5 runs A agree by luck, a run B differs and the leg has a lock row)
        if a_diff:
            out["a_differ"] = {n: d[:8] for n, d in a_diff.items()}
        else:
            out["b_differ"] = {n: d[:8] for n, d in b_diff.items()}
        need = lock_judge(out, runs, leg)
        a_list = [runs[n] for n in a_runs]
        for n in b_runs:
            env += ["part 1: run %s envelope: %s" % (n, s) for s in envelope(runs[n], ref, a_list)]
    for n in b_runs:
        r = runs[n]
        if not a_diff and not has_lock and n in b_diff:      # case A on a leg without a lock row (leg a): the tip repeats, each run B equals run 1
            out["fail"].append("part 1: run %s answers differ from run 1: %s" % (n, b_diff[n][:8]))
        if r["placement"] != ref["placement"]:
            out["fail"].append("part 0: run %s placement %s differs from run 1 %s" % (n, r["placement"], ref["placement"]))
        if set(r["noroom"]) - set(ref["noroom"]):
            out["fail"].append("part 0: run %s has a NOROOM line that run 1 does not have" % n)
        if r["retired"]:
            out["fail"].append("part 0: run %s has a retired stream switch line: %s" % (n, r["retired"][0][:120]))
        if not r["proof"] or not all(r["proof"].values()):
            out["fail"].append("part 3: run %s has no SSD proof %s" % (n, r["proof"]))
    first_fails = []
    out["not_compared"] = []  # retained for score JSON readers
    for k in DECISIVE[leg]:
        a = [runs[n]["values"][k] for n in (a_runs if which == "probe3" else SETS[0][0])]
        b1 = [runs[n]["values"][k] for n in (b_runs if which == "probe3" else SETS[0][1])]
        row = {"A": a, "B": b1, "worst_A": max(a), "first": min(b1) > max(a)}
        if row["first"]:
            first_fails.append(k)
        if which == "final":
            a2 = [runs[n]["values"][k] for n in SETS[1][0]]
            b2 = [runs[n]["values"][k] for n in SETS[1][1]]
            row.update({"A2": a2, "B2": b2, "worst_A2": max(a2), "second": min(b2) > max(a2)})
            if row["first"] and row["second"]:
                out["fail"].append("part 2: value %s: fails in both sets (worst A %s and %s)" % (k, max(a), max(a2)))
        every = [runs[n]["values"][k] for n in a_runs + b_runs]
        a_all = [runs[n]["values"][k] for n in a_runs]
        b_all = [runs[n]["values"][k] for n in b_runs]
        mean = sum(every) / len(every)
        sd = statistics.stdev(every)
        row.update({"mean": round(mean, 4), "sd": round(sd, 4), "sd_pct": round(100.0 * sd / mean, 2) if mean else None,
                    "sigma35_pct": round(350.0 * sd / mean, 2) if mean else None, "A_mean": round(sum(a_all) / len(a_all), 4),
                    "B_mean": round(sum(b_all) / len(b_all), 4)})
        out["values"][k] = row
    out["first_fails"] = first_fails
    out["env"] = env
    if out["fault"]:
        return finish(root, out, 2)
    if out["fail"]:
        return finish(root, out, 1)
    if need:      # the lock pair comes before the envelope: a tip that does not repeat can break the envelope, the pair is the test of that (fix round, finding B2)
        return finish(root, out, need)
    if env:
        return finish(root, out, 1)
    if which == "probe3":
        if first_fails:
            return finish(root, out, 13)
        return finish(root, out, 0)
    if which == "first" and first_fails:
        return finish(root, out, 10)
    return finish(root, out, 0)


def finish(root, out, rc):
    out["rc"] = rc
    verdict_map = {
        0: "PROBE-EARLY-PASS" if out["phase"] == "probe3" else "PASS",
        10: "REPEAT",
        13: "CONTINUE",
        1: "FAIL",
        2: "FAULT",
        4: "NO DATA",
        11: "NEED LOCK",
        12: "NEED LOCK CTRL",
    }
    out["verdict"] = verdict_map[rc]
    with open(os.path.join(root, "score-%s.json" % out["phase"]), "w") as f:
        json.dump(out, f, indent=1)
    print("SCORE leg %s phase %s: %s" % (out["leg"], out["phase"], out["verdict"]))
    if out.get("run_classes"):
        rc_parts = [
            "%s%s=%s(%s%%,%s,%s,%s%%)" % (
                n, rc_info.get("side") or "", rc_info.get("leg_class"),
                rc_info.get("th_pct"), rc_info.get("busy_samples"),
                rc_info.get("clk_med"), rc_info.get("clk_stable_pct"),
            )
            for n, rc_info in out["run_classes"].items()
        ]
        print("  run_classes: %s" % " ".join(rc_parts))
    if out["phase"] == "probe3" and rc == 0:
        print("VERDICT PROBE-EARLY-PASS (3 starts: 3B <= worst(1A,2A) on all decisive values)")
    elif out["phase"] == "probe3" and rc == 13:
        print("  probe3 continue: 3B > worst(1A,2A) on %s" % ", ".join(out.get("first_fails") or []))
    for k, row in out["values"].items():
        print("  %-16s set 1: A %s | B %s | %s%s | mean A %s B %s, sd %s (%s %%, 3.5 sd = %s %%)" % (
            k, row["A"], row["B"], "FAIL" if row["first"] else "ok",
            (" || set 2: A %s | B %s | %s" % (row["A2"], row["B2"], "FAIL" if row["second"] else "ok")) if "A2" in row else "",
            row["A_mean"], row["B_mean"], row["sd"], row["sd_pct"], row["sigma35_pct"]))
    if out.get("a_differ"):
        print("  part 1: the runs A differ in the measured requests: %s" % "; ".join("run %s: %s" % (n, d) for n, d in out["a_differ"].items()))
    if out.get("b_differ"):
        print("  part 1: the runs A agree and the runs B differ from run 1 in the measured requests: %s" % "; ".join("run %s: %s" % (n, d) for n, d in out["b_differ"].items()))
    if out.get("a_differ") or out.get("b_differ"):
        print("  lock row: %s -> %s" % (" ".join("%s=%s" % kv for kv in sorted((out["lock"]["row"] or {}).items())) or "none", out["lock"]["verdict"]))
    if rc == 11:
        print("  NEED LOCK: run %s on package A and %s on package B with the lock row, then score again" % (LOCK_RUNS["A"], LOCK_RUNS["B"]))
    if rc == 12:
        print("  NEED LOCK CTRL: run %s on package A with the lock row, then score again" % LOCK_RUNS["ctrl"])
    for k in ("nodata", "fault", "fail"):
        for s in out[k]:
            print("  %s: %s" % (k, s))
    for s in out.get("env", []):      # an envelope fault is a FAIL when no lock pair is open; it is judged after the pair (see phase)
        print("  %s: %s" % ("fail" if rc == 1 else "note (judged after the lock pair)" if rc in (11, 12) else "note", s))
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--leg", required=True, choices=["a", "b", "c"])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run")
    g.add_argument("--phase", choices=["first", "final", "probe3"])
    a = ap.parse_args()
    if a.phase:
        return phase(a.root, a.leg, a.phase)
    r = parse_run(a.root, a.run, a.leg)
    with open(os.path.join(a.root, a.run, "run.json"), "w") as f:
        json.dump(r, f, indent=1)
    print(run_line(r, a.leg))
    if r["missing"]:
        print("  missing: %s" % "; ".join(r["missing"]))
        return 4
    if r["report"].get("leg_class") == "H":
        print("  class H: the card had a hardware throttle - stop")
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
