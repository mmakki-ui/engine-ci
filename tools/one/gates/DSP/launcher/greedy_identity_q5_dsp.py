#!/usr/bin/env python3
"""greedy_identity_q5_dsp.py (DSP copy of greedy_identity_q5.py sha16 bb136cf1327db52f; ONE change: the launch output goes to results/launch-LABEL-TIME.out, the leg json has launch_rc, launch_out and, on "did not answer", launch_tail) A B [--off K=V,K=V..] - the same greedy answers from two DeepSeek-V4.1 engine packages (engine-dsv41/<folder>) on the
Coder set at Mo's bar: DS4_TOPK=5 (Q5_TOPK overrides), DS4_STORE_GB=55 (Q5_STORE), 128k context, port 8080, each started by Strata's own
launch as ~/bench/suite/dsv41_sweep.py starts it, the package picked through engine-dsv41/.chosen.  greedy_identity_ab.py's method: every
leg from a fresh copy of one frozen expert profile (--expert-profile) with --no-expert-cache, so each start puts the same experts in VRAM
and none move; 3 prompts x 64 tokens at temperature 0; each answer's message and token count compared.

Legs: A; A again (the control); with --off, B with that environment (its changes switched off); B.  Exit 0: all identical; 1: an answer
differs; 2: a leg did not start or answer as asked; 3: the control differs (the test cannot decide).  The release package is chosen again
and the engine stopped at the end, whatever happens.  Output: results/greedy-identity-q5-<time>.json beside this file.
"""
import hashlib, json, os, shutil, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.expanduser("~/.local/share/strata/install/engine-dsv41")
REL = "0.1.59-linux-x86_64-cuda-cuda13"
ST = "/data/apps/strata/terminal/0.1.59.1/bin/strata"
ENV = {"STRATA_NO_HANDOVER": "1", "STRATA_COMPONENTS_DIR": "/data/apps/strata/components-0.2.13",
       "DS4_TOPK": os.environ.get("Q5_TOPK", "5"), "DS4_STORE_GB": os.environ.get("Q5_STORE", "55")}
CODER = "/data/models/strata/models/deepseek-v4.1-flash-ISTA-DAS-Coder"
PACK = "/data/models/strata/packs/deepseek-v4.1-flash-ista-das-coder"
LOG = os.path.expanduser("~/.local/state/strata/launch/ista-das-coder-128k.engine.log")
RES = os.path.join(HERE, "results"); os.makedirs(RES, exist_ok=True)
FROZEN0, FROZEN = os.path.join(RES, "expert-profile.frozen-q5"), os.path.join(RES, "expert-profile.leg-q5")
PROMPTS = [
    "Write a Python function that returns the n-th Fibonacci number iteratively. Include a short docstring.",
    "Explain in three sentences what a mutex is and when a program needs one.",
    "Rewrite this loop as one list comprehension:\nresult = []\nfor x in range(20):\n    if x % 3 == 0:\n        result.append(x * x)",
]
MAX_TOKENS = 64

def say(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def card(): return subprocess.run("nvidia-smi --query-compute-apps=pid --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
def up():
    try: return json.load(urllib.request.urlopen("http://127.0.0.1:8080/v1/models", timeout=3))["data"][0]["id"]
    except Exception: return None
def ask(model, prompt):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": MAX_TOKENS, "temperature": 0,
                       "stream": False}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", body,
                                                                {"Content-Type": "application/json"}), timeout=600))
    c = r["choices"][0]
    return {"message": c.get("message"), "finish": c.get("finish_reason"), "tokens": (r.get("usage") or {}).get("completion_tokens")}
def stop(env):
    subprocess.run([ST, "launch", "--stop"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        if not up() and not card(): return True
        time.sleep(2)
    return False

def leg(label, folder, extra_env):
    with open(os.path.join(DIR, ".chosen"), "w") as f: f.write(folder + "\n")
    shutil.copyfile(FROZEN0, FROZEN)
    env = {**os.environ, **ENV, **extra_env}
    since = os.path.getsize(LOG) if os.path.exists(LOG) else 0
    say("leg %s: %s %s" % (label, folder, extra_env or ""))
    t0 = time.time()
    # DSP fix (5 Dec 2026): the output of `strata launch` goes to a leg file, not to DEVNULL (a silent launch fault cost the 2 rates probes of dsv41-k17-r1f-1). The file name has the label and the time.
    launch_out = os.path.join(RES, "launch-%s-%s.out" % (label.replace(" ", "_"), time.strftime("%Y%m%d-%H%M%S")))
    with open(launch_out, "wb") as lo:
        lrc = subprocess.run(["timeout", "900", ST, "launch", "--model-path", CODER, "--model", "ista-das-coder", "--family", "deepseek41", "--context", "128k",
                              "--vision", "off", "--access", "local", "--port", "8080", "--data-dir", "/data/models/strata", "--drafting", "auto",
                              "--set", "no-expert-cache=on", "--set", "expert-profile=" + FROZEN],
                             env=env, stdout=lo, stderr=subprocess.STDOUT).returncode
    say("leg %s: launch rc %d, output %s" % (label, lrc, launch_out))
    model = None
    for _ in range(300):
        model = up()
        if model: break
        time.sleep(2)
    out = {"label": label, "folder": folder, "env": extra_env, "start_s": round(time.time() - t0), "launch_rc": lrc, "launch_out": launch_out}
    try:
        if not model:
            out["error"] = "did not answer"
            try: out["launch_tail"] = open(launch_out, errors="replace").read()[-400:]   # DSP fix: the last words of the launch (a fault line of the engine shows here)
            except OSError: pass
            return out
        out["answers"] = [ask(model, p) for p in PROMPTS]
    except Exception as e:
        out["error"] = str(e)[:300]
    finally:
        try: L = open(LOG, errors="replace").read()[since:]
        except FileNotFoundError: L = ""
        starts = [l for l in L.splitlines() if "engine started:" in l]
        out["engine_line"] = starts[-1][-400:] if starts else None
        out["used"] = starts[-1].split("engine-dsv41/")[1].split("/")[0] if starts and "engine-dsv41/" in starts[-1] else None
        out["flags_ok"] = bool(starts) and "--no-expert-cache" in starts[-1] and FROZEN in starts[-1]
        epw = [l for l in L.splitlines() if "experts per word:" in l]
        out["experts_per_word"] = epw[-1].split("experts per word:")[1].strip()[:40] if epw else None
        if not stop(env): out["error"] = (out.get("error", "") + "; the engine did not stop").strip("; ")
        time.sleep(5)
    return out

def key(o): return hashlib.sha256(json.dumps(o.get("answers"), sort_keys=True).encode()).hexdigest()[:16] if o.get("answers") else None

def main(a, b, off):
    if card(): say("the card is in use: %s" % card()); return 2
    for f in (a, b):
        if not os.path.exists(os.path.join(DIR, f, "strata-dsv41")): say("no package " + f); return 2
    shutil.copyfile(os.path.join(PACK, "expert-profile.bin"), FROZEN0)
    legs = [leg("A", a, {}), leg("A again", a, {})]
    if off: legs.append(leg("B switched off", b, off))
    legs.append(leg("B", b, {}))
    by = {o["label"]: o for o in legs}
    bad = [o for o in legs if o.get("error") or not o.get("answers") or o.get("used") != o["folder"] or not o.get("flags_ok")]
    rc = 0
    if bad:
        for o in bad: say("leg %s not as asked: used %s, flags %s, error %s" % (o["label"], o.get("used"), o.get("flags_ok"), o.get("error")))
        rc = 2
    else:
        for o in legs:
            say("leg %-15s answers %s | %s | tokens %s | first: %r" % (o["label"], key(o), o.get("experts_per_word"), [x["tokens"] for x in o["answers"]],
                                                                    json.dumps(o["answers"][0]["message"])[:80]))
        def agree(x, y):   # (how far two legs' answers agree: the common prefix of each answer's text, in characters, of its length)
            out = []
            for p, q in zip(x["answers"], y["answers"]):
                s, t = json.dumps(p["message"], sort_keys=True), json.dumps(q["message"], sort_keys=True)
                n = 0
                while n < min(len(s), len(t)) and s[n] == t[n]: n += 1
                out.append("%d/%d" % (n, max(len(s), len(t))))
            return " ".join(out)
        for o in legs[1:]:
            say("agreement with A, %-15s (common prefix, characters, a prompt): %s" % (o["label"], agree(by["A"], o)))
        if key(by["A"]) != key(by["A again"]):
            say("CONTROL DIFFERS: %s does not reproduce its own answers here - the test cannot decide" % a); rc = 3
        elif off and key(by["B switched off"]) != key(by["B"]):
            say("DIFFERENT: %s's answers change with %s" % (b, off)); rc = 1
        elif key(by["A"]) != key(by["B"]):
            say("DIFFERENT: %s and %s give different answers" % (a, b)); rc = 1
        else:
            say("IDENTICAL: %s and %s give the same %d answers token for token (topk %s)" % (a, b, len(PROMPTS), ENV["DS4_TOPK"]))
    path = os.path.join(RES, "greedy-identity-q5-%s.json" % time.strftime("%Y%m%d-%H%M%S"))
    json.dump({"rc": rc, "a": a, "b": b, "off": off, "env": ENV, "legs": legs, "prompts": PROMPTS, "max_tokens": MAX_TOKENS}, open(path, "w"), indent=1)
    say("written %s; exit %d" % (path, rc))
    return rc

if __name__ == "__main__":
    args = sys.argv[1:]
    off = {}
    if "--off" in args:
        i = args.index("--off")
        off = dict(kv.split("=", 1) for kv in args[i + 1].split(",") if kv)
        del args[i:i + 2]
    if len(args) != 2: sys.exit(__doc__)
    rc = 2
    try:
        rc = main(args[0], args[1], off)
    finally:
        with open(os.path.join(DIR, ".chosen"), "w") as f: f.write(REL + "\n")
        if up(): stop({**os.environ, **ENV})
        say("release package chosen again")
    sys.exit(rc)
