"""Hot swap in the server layer (unit HS-SUP, design HOTSWAP-DESIGN-F2 sections 2 and 3): POST /v1/admin/swap-model and
swap-drafter drain the running requests (never cut one), hold the new ones, swap the model in the same engine process (Case A,
Case B1: SWAP_MODEL) or replace the engine process (Case B2), reload what the front reads from the model, and roll back when the
new engine does not start.  A bad SHA-256 is a 400 before anything drains.

The two engines below are pipe-backed scripts that speak the real line protocol (INFO / READY / GEN / T / DONE / SWAP_MODEL /
SWAPOK / SWAPERR / QUIT), the form of test_fatal_recovery.py; each reads the facts of the model file it is given and writes what
it received to a trace file, so the order of the lines is read from the engine's side.  Two families have different special-token
ids (and a different chat template), so a front that was not reloaded is seen at once in the text, the ids and the stop."""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service, StrataEngine, serve  # noqa: E402
from serve.test_thinking_hold import ThinkTokenizer  # noqa: E402  (family 1's vocabulary: the one the hold tests use)

ROOT = Path(__file__).resolve().parents[1]
ALPHA = "abcdefghijklmnopqrstuvwxyz"


class OtherTokenizer(ByteTokenizer):
    """Family 2: the same bytes, other ids for every special token (</think> is 257 here and 263 in family 1)."""
    SPECIALS = ["<think>", "</think>", "<|endoftext|>", "<|im_end|>", "<|im_start|>", "<|vision_start|>", "<|image_pad|>",
                "<|vision_end|>"]
    ALWAYS = ("<think>", "</think>")


F2_TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m.role }} F2\n{{ m.content }}<|im_end|>\n{% endfor %}"
               "{% if add_generation_prompt %}<|im_start|>assistant F2\n<think>\n{% endif %}")

FAKE = r'''
import json, os, queue, sys, threading, time, urllib.parse
argv = sys.argv
opt = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d
trace, delay = opt("--trace"), float(opt("--delay", "0"))
def note(*words):
    with open(trace, "a") as f:
        f.write(" ".join(str(w) for w in words) + "\n")
def load(path):
    p = os.path.join(path, "model.json") if os.path.isdir(path) else path
    with open(p) as f:
        data = json.load(f)
    # one_main.cpp keeps process overrides on both initial load and SWAP_MODEL.
    if opt("--max-context"):
        data["ctx"] = int(opt("--max-context"))
    if opt("--max-slots"):
        data["slots"] = int(opt("--max-slots"))
    return data
if opt("--model") and not opt("--model-facts"):
    sys.exit(2)
facts = load(opt("--model") or opt("--native"))
note("START", facts["name"], os.getpid())
note("ARGV", " ".join(sys.argv[1:]))
if facts.get("fail_start"):
    sys.exit(3)
def model_pairs(fx):
    slots = int(fx.get("slots", 1))
    out = [
        "family=%s" % fx.get("family", "qwen4exp"),
        "slots=%d" % slots,
        "chunk=%d" % int(fx.get("chunk", 512)),
        "drafting=%s" % fx.get("drafting", "off"),
    ]
    if not fx.get("omit_batch_slots"):
        bs = int(fx["batch_slots"]) if fx.get("batch_slots") is not None else (slots if slots > 1 else 0)
        out.append("batch_slots=%d" % bs)
    out.append("slot_read=%d" % int(fx.get("slot_read", 1)))
    out.append("stop_ids=%d,%d" % (fx["eos"], fx["eos2"]))
    if fx.get("default_thinking", 1) is not None:
        out.append("default_thinking=%d" % int(fx.get("default_thinking", 1)))
    for k in ("think_start", "think_end", "hold_tok"):
        if fx.get(k) is not None:
            out.append("%s=%d" % (k, int(fx[k])))
    for k in ("card_temp", "card_top_p", "card_top_k"):
        if fx.get(k) is not None:
            out.append("%s=%s" % (k, fx[k]))
    return " ".join(out)
print("INFO engine=one %s" % model_pairs(facts), flush=True)
print("READY %d stop hold%s" % (facts["ctx"], " holdb" if facts.get("ready_holdb") else ""), flush=True)
lines, deferred = queue.Queue(), []
stop_slots = set()
def read():
    for line in sys.stdin:
        s = line.rstrip("\n")
        if s.startswith("BSTOP "):
            try:
                stop_slots.add(int(s.split()[1]))
            except (IndexError, ValueError):
                pass
        lines.put(s)
    lines.put(None)
threading.Thread(target=read, daemon=True).start()
def pct_encode(s):
    # the same rule as the engine (core/one_proto.hpp pct_encode, used at one_main.cpp:915 for SWAPOK model=): each char <= 0x20, 0x7f and % become %XX,
    # so the name stays ONE word of the line and a literal % is %25
    return "".join("%%%02X" % ord(c) if ord(c) <= 0x20 or ord(c) == 0x7f or c == "%" else c for c in s)
def swap(line):
    global facts
    note("WIRE", line)
    parts = line.split()
    kind = parts[0]
    kv = {}
    for w in parts[1:]:
        if "=" in w:
            k, _, v = w.partition("=")
            kv[k] = v
    id_part = (" id=" + kv["id"]) if kv.get("id") else ""
    if kind == "SWAP_DRAFTER":
        path = urllib.parse.unquote(parts[1])
        note(kind, facts["name"], path)
        if facts.get("drafting") == "mtp-q4" and path in ("off", "on", "mtp-q4"):
            active = "off" if path == "off" else "mtp-q4"
            print("SWAPOK drafter=%s kind=%s%s drain_ms=0" % (active, active, id_part), flush=True)
        elif path == "off":
            print("SWAPOK drafter=none%s drafting=off drain_ms=0 load_ms=0" % id_part, flush=True)
        else:
            dk = urllib.parse.unquote(kv.get("kind", "mtp"))
            print("SWAPOK drafter=%s%s drafting=%s drain_ms=0 load_ms=0" % (os.path.basename(path), id_part, dk), flush=True)
        return
    paths = []
    i = 1
    while i < len(parts):
        if parts[i] == "--model" and i + 1 < len(parts):
            paths.append(urllib.parse.unquote(parts[i + 1]))
            i += 2
        elif "=" in parts[i]:
            i += 1
        else:
            paths.append(urllib.parse.unquote(parts[i]))
            i += 1
    path = paths[0]
    note(kind, facts["name"], path)
    note("SWAPPED_PATHS", ",".join(paths))
    new = load(path)
    if new.get("bad"):
        print("SWAPERR bad_model:_%s rolled_back=1" % os.path.basename(path), flush=True)
        return
    facts = new
    ok = "SWAPOK model=%s%s ctx=%d %s drain_ms=0 free_ms=0 load_ms=0" % (
        pct_encode(os.path.basename(path)), id_part, facts["ctx"], model_pairs(facts))
    with open(trace + ".sent", "a") as f:   # the lines of SWAPOK as written to the wire (the test reads the form, not only the result)
        f.write(ok + "\n")
    print(ok, flush=True)
def gen(line):
    note("GEN", facts["name"], line)
    out = list(b"hm") + [facts["think_end"]] + list(facts["reply"].encode()) + [facts["eos"]]
    sent, reason = 0, "stop"
    for t in out:
        time.sleep(delay)
        try:
            other = lines.get_nowait()
        except queue.Empty:
            other = ""
        if other == "STOP":
            reason = "cancel"
            break
        if other:
            deferred.append(other)
            note("DURING_GEN", other.split()[0])
        print("T %d" % t, flush=True)
        sent += 1
    note("DONE", facts["name"])
    print("DONE %d %d 0 1 %s" % (sent, len(line.split()[-1].split(",")), reason), flush=True)
def bgen(line):
    f = line.split()
    slot = int(f[1])
    note("BGEN", facts["name"], slot, line)
    out = list(b"hm") + [facts["think_end"]] + list(facts["reply"].encode()) + [facts["eos"]]
    plen = len(f[-1].split(","))
    print("T %d" % out[0], flush=True)
    print("DONE 1 %d 0 0.5 length" % plen, flush=True)
    print("BADM %d 1" % slot, flush=True)
    def run_slot():
        sent, reason = 1, "stop"
        for t in out[1:]:
            time.sleep(delay)
            if slot in stop_slots:
                stop_slots.discard(slot)
                reason = "cancel"
                break
            print("BT %d %d" % (slot, t), flush=True)
            sent += 1
        print("BDONE %d %d %s 1.0 read=0.1" % (slot, sent, reason), flush=True)
    threading.Thread(target=run_slot, daemon=True).start()
while True:
    line = deferred.pop(0) if deferred else lines.get()
    if line is None or line.startswith("QUIT"):
        note("QUIT", facts["name"])
        break
    if line.startswith("GEN"):
        gen(line)
    elif line.startswith("BGEN"):
        bgen(line)
    elif line.startswith("SWAP_"):
        swap(line)
'''


def sha_of(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Stream(threading.Thread):
    """One streaming chat request on its own connection: every line of the answer with the time it came."""

    def __init__(self, port, **extra):
        super().__init__(daemon=True)
        self.port, self.lines, self.error = port, [], None
        self.body = {"model": "m", "stream": True, "max_tokens": 200, "messages": [{"role": "user", "content": "hi"}], **extra}
        self.first_data = threading.Event()

    def run(self):
        try:
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
            conn.request("POST", "/v1/chat/completions", json.dumps(self.body), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            self.status = resp.status
            for raw in resp:
                text = raw.decode()
                self.lines.append(text)
                if text.startswith("data: {"):
                    self.first_data.set()
            conn.close()
        except Exception as e:     # noqa: BLE001 - the test reads it
            self.error = e

    def chunks(self):
        return [json.loads(x[6:]) for x in self.lines if x.startswith("data: {")]

    def text(self, key="content"):
        return "".join(c["choices"][0]["delta"].get(key) or "" for c in self.chunks() if c.get("choices"))

    def keepalives_before_data(self):
        n = 0
        for x in self.lines:
            if x.startswith("data: {"):
                break
            n += x == ": keep-alive\n"
        return n


class PipeSwapCase(unittest.TestCase):
    DELAY = 0.05

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.trace = self.dir / "trace.txt"
        self.trace.write_text("")
        self.tokens = {"tok1": ThinkTokenizer(), "tok1b": OtherTokenizer(), "tok2": OtherTokenizer()}
        for name in self.tokens:
            (self.dir / name).mkdir()
            (self.dir / name / "vocab.json").write_text("{}")             # only says the folder is a model's (the loader is replaced below)
        (self.dir / "tok2" / "chat_template.jinja").write_text(F2_TEMPLATE)
        for patch in (mock.patch.object(server, "QUEUE_BEAT_S", 0.05),     # the keep-alive beat, shortened for the test
                      mock.patch.object(server, "tokenizer_from_dir", lambda p: self.tokens[Path(p).name], create=True)):
            patch.start()
            self.addCleanup(patch.stop)
        self.exe_a, self.exe_b = self.script("engine-a"), self.script("engine-b")
        self.m1 = self.model("F1", "one-", think_end=263, eos=257, eos2=258, hold_tok=263, family="qwen4exp")
        self.m1a =self.model("F1a", "uno-", think_end=263, eos=257, eos2=258, family="qwen4exp")         # Case A: the same model, another quant
        self.m2 = self.model("F2", "two-", think_end=257, eos=259, eos2=258, ctx=8192, family="qwen35moe")   # family 2's own ids (no hold_tok)
        self.engine = StrataEngine(str(self.exe_a), self.args(self.m1))
        self.addCleanup(lambda: self.engine.alive() and self.engine.close())
        self.svc = Service(self.engine, self.tokens["tok1"], ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="f1-model")
        self.svc.model_arch = "qwen4exp"
        self.pid = self.pids()[-1]

    def script(self, name):
        path = self.dir / f"{name}.py"
        if os.name == "nt":
            path.write_text(FAKE)
            cmd = self.dir / f"{name}.cmd"
            cmd.write_text(f'@"{sys.executable}" "{path}" %*\r\n')
            return cmd
        path.write_text("#!" + sys.executable + "\n" + FAKE)
        path.chmod(0o700)
        return path

    def model(self, name, prefix, ctx=4096, **facts):
        path = self.dir / f"{name}.json"
        path.write_text(json.dumps({"name": name, "reply": prefix + ALPHA[:16], "ctx": ctx, **facts}))
        return path

    def args(self, model):
        return ["--native", str(model), "--trace", str(self.trace), "--delay", str(self.DELAY)]

    def config(self, name, exe, model, tok, arch="qwen4exp", **extra):
        path = self.dir / f"{name}.json.cfg"
        path.write_text(json.dumps({"exe": str(exe), "args": self.args(model), "tokenizer": str(self.dir / tok), "arch": arch,
                                    "model_name": name + "-model", **extra}))
        return str(path)

    def trace_lines(self):
        return [x.split(" ", 2) for x in self.trace.read_text().splitlines()]

    def pids(self):
        return [int(x[2]) for x in self.trace_lines() if x[0] == "START"]


class HostSwapHealth(PipeSwapCase):
    """Exercise the worker, engine pipes and health handler without a listening socket."""

    def health(self):
        handler = mock.Mock(path="/health")
        server.make_handler(self.svc).do_GET(handler)
        return handler._json.call_args.args

    def change(self, path, **extra):
        return self.svc.start_swap("model", dict(path=str(path), sha256=sha_of(path), **extra), wait=True)

    def core_args(self, *shards, context=4096, slots=2, facts=True):
        args = [word for path in shards for word in ("--model", str(path))]
        if facts:
            args.extend(["--model-facts", str(self.m1)])
        return [*args, "--max-context", str(context), "--max-slots", str(slots), "--trace", str(self.trace)]

    def start_core(self):
        self.engine.replace_process((str(self.exe_a), self.core_args(self.m1), None, None, None, False, None))

    def test_c23_incompatible_launch_rejected_before_drain(self):
        self.start_core()
        old = self.engine.spawn
        for options in (dict(context=8192), dict(slots=4), dict(facts=False)):
            with self.subTest(options=options):
                cfg = self.config("incompatible", self.exe_a, self.m2, "tok2", args=self.core_args(self.m2, **options))
                with self.assertRaises(server.SwapError) as caught:
                    self.change(self.m2, config=cfg)
                self.assertEqual((caught.exception.status, caught.exception.code), (400, "bad_config"))
                self.assertIsNone(self.svc.swap_status()["id"])
                self.assertIs(self.engine.spawn, old)
        cfg = self.config("env", self.exe_a, self.m2, "tok2", args=self.core_args(self.m2),
                          env={"STRATA_ONE_PC": str(self.m2)})
        with self.assertRaises(server.SwapError) as caught:
            self.change(self.m2, config=cfg)
        self.assertEqual(caught.exception.code, "bad_config")
        self.assertIsNone(self.svc.swap_status()["id"])
        self.assertNotIn("WIRE ", self.trace.read_text())

    def test_c23_matching_launch_retains_live_settings_after_restart(self):
        self.start_core()
        old = self.engine.spawn
        args = self.core_args(self.m2)
        args[args.index("--model-facts") + 1] = str(self.m1a)
        cfg = self.config("compatible", self.exe_a, self.m2, "tok2", args=args,
                          env={"STRATA_ONE_PAIR": str(self.m2)}, log=str(self.dir / "different.log"))
        self.assertIsNone(self.change(self.m2, config=cfg)["error"])
        self.assertEqual(len(self.pids()), 2)
        self.assertEqual(self.engine.spawn[3], old[3])
        self.assertEqual(self.engine.spawn[1], args)
        self.assertEqual(self.engine.spawn[4]["STRATA_ONE_PAIR"], str(self.m2))
        self.assertIn(f"facts={self.m1a} pair={self.m2}", self.trace.read_text())
        self.assertEqual((self.engine.max_context, self.engine.batch), (4096, 2))
        self.engine.restart(tries=1)
        self.assertEqual((self.engine.max_context, self.engine.batch), (4096, 2))
        self.assertEqual([x[1] for x in self.trace_lines() if x[0] == "START"][-1], "F2")

    def test_c24_symlink_parent_verified_wire_and_restart(self):
        # link/.. names the physical parent of the link target. Lexical simplification would load F1.
        physical = self.dir / "physical"
        child = physical / "child"
        child.mkdir(parents=True)
        (self.dir / "link").symlink_to(child, target_is_directory=True)
        real = physical / self.m1.name
        real.write_bytes(self.m1a.read_bytes())
        alias = self.dir / "link" / ".." / self.m1.name
        self.assertNotEqual(sha_of(alias), sha_of(self.m1))
        for exe in (self.exe_a, self.exe_b):
            cfg = self.config("alias", exe, alias, "tok1")
            with self.subTest(exe=exe):
                self.assertIsNone(self.change(alias, config=cfg)["error"])
                if exe == self.exe_a:
                    self.assertIn(f"SWAPPED_PATHS {real}\n", self.trace.read_text())
                self.assertEqual(self.engine.spawn[1][1], str(real))
                self.engine.restart(tries=1)
                self.assertEqual([x[1] for x in self.trace_lines() if x[0] == "START"][-1], "F1a")

    def test_c24_config_alias_cannot_substitute_a_different_file(self):
        child = self.dir / "physical" / "child"
        child.mkdir(parents=True)
        (self.dir / "link").symlink_to(child, target_is_directory=True)
        (child.parent / self.m1.name).write_bytes(self.m2.read_bytes())
        cfg = self.config("alias", self.exe_b, self.dir / "link" / ".." / self.m1.name, "tok2")
        with self.assertRaises(server.SwapError) as caught:
            self.change(self.m1, config=cfg)
        self.assertEqual(caught.exception.code, "bad_config")
        self.assertIsNone(self.svc.swap_status()["id"])

    def test_c25_first_shard_survives_restart_and_rollback(self):
        self.start_core()
        paths = [str(self.m1a), str(self.m2)]
        done = self.svc.start_swap("model", dict(path=paths, sha256=[sha_of(p) for p in paths]), wait=True)
        self.assertIsNone(done["error"])
        self.assertEqual(self.engine.model_path, paths[0])
        self.assertIn("SWAPPED_PATHS " + ",".join(paths), self.trace.read_text())
        self.engine.restart(tries=1)
        with self.subTest(stage="restart"):
            self.assertEqual(self.engine.model_path, paths[0])
        cfg = self.config("rollback", self.exe_a, self.m1, "tok1", args=self.core_args(self.m1))
        with mock.patch.object(self.svc, "reload_front", side_effect=ValueError("bind")):
            done = self.change(self.m1, config=cfg)
        self.assertTrue(done["rolled_back"])
        self.assertEqual(self.engine.model_path, paths[0])
        self.assertEqual(self.engine.spawn[1][:4], ["--model", paths[0], "--model", paths[1]])

    def test_case_a_restart_and_refusal_identity(self):
        self.assertIsNone(self.change(self.m1a)["error"])
        bad = self.model("bad", "", bad=True)
        self.assertTrue(self.change(bad)["rolled_back"])
        self.assertEqual(self.pids(), [self.pid])
        self.engine.restart(tries=1)
        self.assertEqual([x[1] for x in self.trace_lines() if x[0] == "START"], ["F1", "F1a"])
        self.assertEqual(self.health()[0], 200)

    def test_case_b1_restart_uses_target_vocabulary_and_context(self):
        cfg = self.config("second", self.exe_a, self.m2, "tok2", arch="qwen35moe")
        self.assertIsNone(self.change(self.m2, config=cfg)["error"])
        self.assertEqual(self.pids(), [self.pid])
        self.engine.restart(tries=1)
        status, body = self.health()
        self.assertEqual((status, body["model"], body["max_context"]), (200, "second-model", 8192))
        self.assertIs(self.svc.tok, self.tokens["tok2"])
        self.assertEqual(self.engine.eos_ids, self.svc.stop_ids)

    def test_config_must_name_verified_model_before_drain(self):
        for exe in (self.exe_a, self.exe_b):
            cfg = self.config("wrong", exe, self.m1, "tok2", args=self.args(self.m1) + ["--other", str(self.m2)])
            with self.subTest(exe=exe):
                with self.assertRaises(server.SwapError) as caught:
                    self.change(self.m2, config=cfg)
                self.assertEqual(caught.exception.code, "bad_config")
        self.assertIsNone(self.svc.swap_status()["id"])

    def test_case_a_shards_facts_and_pair_replace_only_model_arguments(self):
        old = ["--model", "old", "--model-facts", "old.txt", "--model", "old2", "--serve"]
        self.engine.spawn = (str(self.exe_a), old, None, None, {"STRATA_ONE_PAIR": "old", "KEEP": "1"}, False, None)
        spec = dict(path=[str(self.m1a), str(self.m2)], sha256=[sha_of(self.m1a), sha_of(self.m2)],
                    facts="next.txt", pair="next")
        self.assertIsNone(self.svc.start_swap("model", spec, wait=True)["error"])
        args = self.engine.spawn[1]
        self.assertEqual([v for k, v in zip(args, args[1:]) if k == "--model"], spec["path"])
        self.assertEqual(args[args.index("--model-facts") + 1], "next.txt")
        self.assertIn("--serve", args)
        self.assertEqual(self.engine.spawn[4], {"STRATA_ONE_PAIR": "next", "KEEP": "1"})
        self.assertEqual(old[1], "old")

    def test_partial_front_failure_restores_previous_engine_and_front(self):
        for exe in (self.exe_a, self.exe_b):
            with self.subTest(exe=exe):
                cfg = self.config("second", exe, self.m2, "tok2", aliases=["other"])
                old = self.engine.spawn
                reload_front = self.svc.reload_front

                def fail(found):
                    reload_front(found)
                    raise RuntimeError("after bind")

                with mock.patch.object(self.svc, "reload_front", fail):
                    done = self.change(self.m2, config=cfg)
                self.assertEqual((done["state"], done["rolled_back"], done["error"]["code"]), ("idle", True, "swap_failed"))
                self.assertEqual(self.engine.spawn, old)
                self.assertEqual(self.svc.model_names(), ["f1-model"])
                self.assertIs(self.svc.tok, self.tokens["tok1"])
                self.assertEqual(self.svc.stop_ids, self.engine.eos_ids)
                self.assertEqual(self.health()[1]["max_context"], 4096)
                self.assertTrue(self.svc.try_enter_swap_gate())
                self.svc.leave_swap_gate()

    def test_case_a_refresh_fault_rolls_back_before_release(self):
        with mock.patch.object(self.svc, "refresh_engine_front", side_effect=ValueError("refresh")):
            done = self.change(self.m2)
        self.assertEqual((done["state"], done["rolled_back"]), ("idle", True))
        self.assertEqual(self.health()[1]["max_context"], 4096)
        self.assertEqual(self.engine.eos_ids, self.svc.stop_ids)

    def test_failed_rollback_refuses_health_and_admission(self):
        cfg = self.config("second", self.exe_a, self.m2, "tok2")
        with mock.patch.object(self.svc, "reload_front", side_effect=ValueError("bind")), \
                mock.patch.object(self.engine, "restart", side_effect=server.EngineDied("restart")):
            done = self.change(self.m2, config=cfg)
        self.assertEqual((done["state"], done["rolled_back"]), ("failed", False))
        self.assertEqual(self.health()[0], 503)
        self.assertFalse(self.svc.try_enter_swap_gate())
        with self.assertRaises(server.EngineDied):
            list(self.svc.wait_swap_ready(threading.Event(), time.monotonic() + 1))
        self.assertFalse(self.svc.fifo.locked())

    def test_configured_drafter_after_off_and_digest_boundaries(self):
        for keyword in ("on", "mtp-q4", "lookup", "dspark"):
            with self.subTest(unconfigured=keyword), self.assertRaises(server.SwapError):
                self.svc.start_swap("drafter", {"path": keyword}, wait=True)
        for configured in ("mtp-q4", "lookup,dspark"):
            target = self.model("draft", "", drafting=configured, eos=257, eos2=258)
            self.assertIsNone(self.change(target)["error"])
            for keyword in ["off", "on", *configured.split(",")]:
                done = self.svc.start_swap("drafter", {"path": keyword}, wait=True)
                self.assertIsNone(done["error"])
                self.assertIn(f"SWAP_DRAFTER {keyword} ", self.trace.read_text())
            for spec in (dict(path="on", drafter_kind="other"), dict(path="other"), dict(path="mtp-q4/foo"),
                         dict(path="on", sha256="x"), dict(path=str(self.m1)), dict(path=str(self.m1), sha256="0" * 64)):
                with self.subTest(spec=spec), self.assertRaises(server.SwapError):
                    self.svc.start_swap("drafter", spec, wait=True)
        with self.assertRaises(server.SwapError):
            self.svc.start_swap("model", {"path": "on"}, wait=True)
        self.assertIsNone(self.svc.start_swap("drafter", dict(path=str(self.m1), sha256=sha_of(self.m1)), wait=True)["error"])

    def test_inkling_requires_a_verified_external_file(self):
        target = self.model("ink", "", family="inkling2", drafting="dspark", eos=257, eos2=258)
        self.assertIsNone(self.change(target)["error"])
        for keyword in ("on", "dspark"):
            with self.subTest(keyword=keyword), self.assertRaises(server.SwapError):
                self.svc.start_swap("drafter", {"path": keyword}, wait=True)
        self.svc.set_family(None)

    def test_batch_holds_waiters_until_front_ready_in_fifo_order(self):
        target = self.model("batch", "", slots=2, eos=259, eos2=258)
        cfg = self.config("batch", self.exe_a, target, "tok2")
        self.assertTrue(self.svc.try_enter_swap_gate())
        self.svc.start_swap("model", dict(path=str(target), sha256=sha_of(target), config=cfg, drain_timeout_s=4))
        seen = []

        def enter(i):
            list(self.svc.wait_swap_ready(threading.Event(), time.monotonic() + 5))
            seen.append((i, self.svc.tok, self.engine.batch))
            self.svc.leave_swap_gate()

        threads = [threading.Thread(target=enter, args=(i,)) for i in range(2)]
        with mock.patch.object(server, "QUEUE_BEAT_S", 10):
            for i, thread in enumerate(threads):
                thread.start()
                with self.svc.admission_changed:
                    self.assertTrue(self.svc.admission_changed.wait_for(lambda: self.svc.swap_held == i + 1, 2))
            self.assertEqual(seen, [])
            self.assertFalse(self.svc.try_enter_swap_gate())
            self.svc.leave_swap_gate()
            for thread in threads:
                thread.join(6)
        self.assertEqual(seen, [(i, self.tokens["tok2"], 2) for i in range(2)])
        self.assertEqual((self.svc.swap_held, self.svc.swap_inflight), (0, 0))


class CoreDrafterSwap(unittest.TestCase):
    """Extend the configured keyword checks with one_main.cpp core_run_drafter replies, without a process or socket."""

    CARD = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}

    def setUp(self):
        self.engine = StrataEngine("one", [], lazy=True)
        self.engine.alive = lambda: True
        self.engine._send = mock.Mock()
        self.engine.lines = mock.Mock()
        self.engine.base_drafting = self.engine.info["drafting"] = "mtp-q4"
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.model_arch = "qwen4exp"

    def props(self):
        handler = mock.Mock(path="/props")
        server.make_handler(self.svc)._props(handler)
        status, body = handler._json.call_args.args
        self.assertEqual(status, 200)
        return body["default_generation_settings"]["params"]

    def request(self, **sampling):
        # Observe the thinking request after the actual sampling merge, before generation.
        with mock.patch.object(self.svc, "reasoning_budget", side_effect=InterruptedError) as budget:
            with self.assertRaises(InterruptedError):
                next(self.svc._run([], True, [], 16, sampling, None))
            return budget.call_args.args[0]

    def test_configured_q4_reactivation(self):
        for path, kind in (("on", None), ("mtp-q4", None), ("on", "on"), ("on", "mtp-q4")):
            for target, requested, active in (("off", None, "off"), (path, kind, "mtp-q4")):
                with self.subTest(path=path, kind=kind, transition=target):
                    self.svc.has_mtp = active == "off"  # stale override must be cleared on success
                    self.engine.lines.get.return_value = f"SWAPOK drafter={active} kind={active} id=check drain_ms=0"
                    result = self.svc.start_swap("drafter", dict(path=target, drafter_kind=requested, id="check"), wait=True)
                    self.assertIsNone(result["error"])
                    suffix = f" kind={requested}" if requested else ""
                    self.engine._send.assert_called_with(f"SWAP_DRAFTER {target}{suffix} id=check")
                    self.assertIsNone(self.svc._has_mtp)
                    self.assertEqual(self.engine.base_drafting, "mtp-q4")
                    expected = self.CARD if active == "off" else {}
                    self.assertEqual((self.engine.info["drafter"], self.engine.info["drafting"], self.svc.has_mtp,
                                      self.props(), self.request()),
                                     (active, active, active != "off", dict(expected, n_predict=-1), expected))

    def test_sampling_overrides(self):
        self.assertEqual(self.request(temperature=0.25), dict(self.CARD, temperature=0.25))
        self.svc.sampling_defaults = {"temperature": 0.6, "top_k": 40}
        self.assertEqual(self.request(), dict(self.CARD, temperature=0.6, top_k=40))
        self.assertEqual(self.props(), dict(self.CARD, temperature=0.6, top_k=40, n_predict=-1))
        self.svc.shared = {"temperature": 0.2}
        self.assertEqual(self.props(), dict(self.CARD, temperature=0.2, top_k=40, n_predict=-1))
        self.assertEqual(self.request(), dict(self.CARD, temperature=0.2, top_k=40))
        self.assertEqual(self.request(temperature=0), dict(self.CARD, temperature=0, top_k=40))

    def test_exact_active_state_and_fallback(self):
        self.engine.info["has_mtp"] = True
        for state in ("mtp", "lookup", "dspark", "mtp-q4-other", "off"):
            with self.subTest(state=state):
                self.engine.info["drafting"] = state
                self.assertEqual(self.svc.has_mtp, state == "mtp")
                expected = {} if state == "mtp" else self.CARD
                self.assertEqual(self.props(), dict(expected, n_predict=-1))
                self.assertEqual(self.request(), expected)
        self.svc.has_mtp = True
        self.assertTrue(self.svc.has_mtp)
        self.svc.has_mtp = None
        self.engine.info.pop("drafting")
        self.assertTrue(self.svc.has_mtp)
        self.engine.info.pop("has_mtp")
        self.assertFalse(self.svc.has_mtp)

    def test_reply_precedence_and_refusal(self):
        for command, reply, expected in (
            ("on kind=on", "drafter=mtp-q4 kind=mtp-q4 drafting=off", "off"),
            ("/draft.bin kind=dspark", "drafter=draft.bin", "dspark"),
            ("/draft.bin kind=dspark", "drafter=draft.bin drafting=mtp", "mtp"),
        ):
            with self.subTest(command=command, reply=reply):
                self.engine.lines.get.return_value = "SWAPOK " + reply
                self.assertTrue(self.engine.swap_cmd("SWAP_DRAFTER " + command)[0])
                self.assertEqual(self.engine.info["drafting"], expected)
        before = self.engine.info.copy()
        self.engine.lines.get.return_value = "SWAPERR unsupported_drafter"
        self.assertFalse(self.engine.swap_cmd("SWAP_DRAFTER off")[0])
        self.assertEqual(self.engine.info, before)


class SwapCase(PipeSwapCase):
    def setUp(self):
        super().setUp()
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.port = self.httpd.server_address[1]

    def gen_ids(self, nth=-1):
        return [int(i) for i in [x for x in self.trace_lines() if x[0] == "GEN"][nth][2].split()[-1].split(",")]

    def gen_line(self, nth=-1):
        return [x for x in self.trace_lines() if x[0] == "GEN"][nth][2]

    def request(self, method, path, body=None, headers=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method=method,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read().decode() or "{}")
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode() or "{}")

    def swap(self, model, kind="model", **extra):
        return self.request("POST", f"/v1/admin/swap-{kind}", {"path": str(model), "sha256": sha_of(model), **extra})

    def status(self):
        return self.request("GET", "/v1/admin/swap-status")[1]

    def wait_idle(self, limit=15.0):
        end = time.monotonic() + limit
        while time.monotonic() < end:
            if self.status()["state"] == "idle":
                return self.status()
            time.sleep(0.02)
        self.fail(f"the swap did not end: {self.status()}")

    def chat(self, **extra):
        status, body = self.request("POST", "/v1/chat/completions", {"model": "m", "max_tokens": 200,
                                    "messages": [{"role": "user", "content": "hi"}], **extra})
        self.assertEqual(status, 200, body)
        return body["choices"][0]["message"]

    def slow_stream(self):
        stream = Stream(self.port)
        stream.start()
        self.assertTrue(stream.first_data.wait(10), "the running request produced nothing")
        return stream


class RefusedBeforeDrain(SwapCase):
    def test_bad_sha_is_400_and_nothing_drains(self):
        running = self.slow_stream()
        before = self.trace.read_text()
        bad = {"path": str(self.m1a), "sha256": "0" * 64}
        status, body = self.request("POST", "/v1/admin/swap-model", bad)
        self.assertEqual((status, body["error"]["code"]), (400, "sha_mismatch"), body)
        for case in ({"path": str(self.m1a), "sha256": "xyz"}, {"path": str(self.dir / "none.json"), "sha256": "0" * 64},
                     {"path": "has a space", "sha256": "0" * 64}, {"sha256": "0" * 64}):
            with self.subTest(case=case):
                self.assertEqual(self.request("POST", "/v1/admin/swap-model", case)[0], 400)
        state = self.status()
        self.assertEqual((state["state"], state["started_at"], state["error"]), ("idle", None, None))   # it never began to drain
        running.join(20)
        self.assertEqual(running.text(), "one-" + ALPHA[:16])                      # the running answer is whole
        self.assertEqual(self.trace.read_text()[len(before):].count("SWAP_MODEL"), 0)    # the engine was sent nothing
        self.assertEqual(self.pids(), [self.pid])                                    # and it is the same process

    def test_a_config_that_cannot_load_is_400_before_the_drain(self):
        running = self.slow_stream()
        good = self.config("f2", self.exe_b, self.m2, "tok2", arch="qwen4exp")
        for what, cfg in (("aliases", self.config("badalias", self.exe_b, self.m2, "tok2", aliases=5)),
                          ("no tokenizer", self.config("notok", self.exe_b, self.m2, "nowhere")),
                          ("no file", str(self.dir / "absent.cfg"))):
            with self.subTest(what=what):
                status, body = self.swap(self.m2, config=cfg)
                self.assertEqual((status, body["error"]["code"]), (400, "bad_config"), body)
        self.assertEqual(self.status()["state"], "idle")                                 # none of them began to drain
        self.assertEqual(self.swap(self.m2, config=good)[0], 202)                         # and the good one is accepted
        running.join(20)
        self.assertEqual(running.text(), "one-" + ALPHA[:16])                            # the running answer is whole
        self.wait_idle()

    def test_the_admin_routes_need_json_and_the_api_key(self):
        spec = {"path": str(self.m1a), "sha256": sha_of(self.m1a)}
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/admin/swap-model", data=json.dumps(spec).encode(),
                                     headers={"Content-Type": "text/plain"})
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(caught.exception.code, 415)
        self.svc.api_key = "fixture0"
        self.assertEqual(self.request("POST", "/v1/admin/swap-model", spec)[0], 401)
        self.assertEqual(self.request("GET", "/v1/admin/swap-status")[0], 401)
        self.assertEqual(self.request("POST", "/v1/admin/swap-model", spec, {"Authorization": "Bearer fixture0"})[0], 202)
        self.svc.api_key = ""
        self.wait_idle()

    def test_verify_swap_target(self):
        verify = server.verify_swap_target
        self.assertEqual(verify(str(self.m1), sha_of(self.m1))["mode"], "full")            # one file: its whole digest
        for bad in ("0" * 64, "short"):
            with self.assertRaises(server.SwapError):
                verify(str(self.m1), bad)
        pack = self.dir / "pack"
        pack.mkdir()
        (pack / "a.bin").write_bytes(b"shard a")
        (pack / "b.bin").write_bytes(b"shard b")
        manifest = "".join(f"{sha_of(pack / n)} *{n}\n" for n in ("a.bin", "b.bin"))
        (pack / "DATA.SHA256").write_text(manifest)
        digest = sha_of(pack / "DATA.SHA256")
        self.assertEqual(verify(str(pack), digest)["mode"], "manifest")                    # a folder: its manifest, by default
        (pack / "b.bin").write_bytes(b"shard X")                                           # the same size, other bytes
        self.assertEqual(verify(str(pack), digest)["mode"], "manifest")                    # the cheap check does not read shards
        with self.assertRaises(server.SwapError) as caught:
            verify(str(pack), digest, "full")                                              # the full check does
        self.assertEqual(caught.exception.code, "sha_mismatch")
        (pack / "b.bin").unlink()
        with self.assertRaises(server.SwapError) as caught:
            verify(str(pack), digest)                                                      # a listed shard that is gone
        self.assertEqual(caught.exception.code, "bad_path")


class SameProcess(SwapCase):
    def test_case_a_swaps_the_model_in_the_same_process_after_the_running_request(self):
        running = self.slow_stream()
        status, body = self.swap(self.m1a)
        self.assertEqual((status, body["status"]), (202, "draining"), body)
        self.assertEqual(body["status_url"], "/v1/admin/swap-status")
        done = self.wait_idle()
        self.assertEqual((done["error"], done["rolled_back"], done["kind"]), (None, None, "model"))
        running.join(20)
        self.assertEqual(running.text(), "one-" + ALPHA[:16])                          # never cut: the whole answer of the old model
        names = [x[0] for x in self.trace_lines()]
        self.assertLess(names.index("DONE"), names.index("SWAP_MODEL"))                # drained first
        self.assertNotIn("DURING_GEN", names)                                          # and the engine was never asked while it ran
        self.assertEqual(self.pids(), [self.pid])                                      # the same engine process
        self.assertEqual(self.chat()["content"], "uno-" + ALPHA[:16])                  # now the new quant answers
        self.assertIs(self.svc.tok, self.tokens["tok1"])                               # Case A: the same model, the front stays

    def test_case_b1_reloads_the_front_in_the_same_process(self):
        m1b = self.model("F1b", "eins-", think_end=257, eos=259, eos2=258, ctx=6000)
        cfg = self.config("F1b", self.exe_a, m1b, "tok1b", arch="qwen35moe", reasoning_effort="low")
        self.assertIsNone(self.svc.effort_default())
        status, body = self.swap(m1b, config=cfg, wait=True)
        self.assertEqual(status, 200, body)
        self.assertEqual(self.pids(), [self.pid])                                      # SWAP_MODEL, no new process
        self.assertIn("SWAP_MODEL", [x[0] for x in self.trace_lines()])
        self.assertIs(self.svc.tok, self.tokens["tok1b"])                              # the target's tokenizer
        self.assertEqual((self.svc.model, self.svc.model_arch), ("F1b-model", "qwen35moe"))
        self.assertEqual(self.svc.effort_default(), "low")                             # the target's own default
        self.assertEqual(self.svc.stop_ids, {259, 258})                                # the end ids of that vocabulary
        self.assertEqual(self.engine.eos_ids, {259, 258})                              # the engine's own, from SWAPOK
        self.assertEqual(self.engine.max_context, 6000)                                # and its context
        message = self.chat(thinking_token_budget=50)
        self.assertEqual((message["reasoning_content"], message["content"]), ("hm", "eins-" + ALPHA[:16]))
        tok = self.tokens["tok1b"]
        self.assertEqual(self.gen_ids()[-2], tok.encode("<think>", parse_special=True)[0])   # thinking is ON, with this model's id
        self.assertIn(f"hold=50:{tok.encode('</think>', parse_special=True)[0]}", self.gen_line())   # and holds at its </think>
        self.assertIn("penalty_present=1.5", self.gen_line())                          # the sampler defaults of its card

    def test_swap_drafter_keeps_the_front(self):
        drafter = self.dir / "drafter.bin"
        drafter.write_bytes(b"drafter")
        status, body = self.swap(drafter, kind="drafter", wait=True)
        self.assertEqual(status, 200, body)
        self.assertIn("SWAP_DRAFTER", [x[0] for x in self.trace_lines()])
        self.assertIs(self.svc.tok, self.tokens["tok1"])
        self.assertEqual(self.status()["kind"], "drafter")

    def test_the_engine_refusing_the_file_is_reported_with_its_rollback(self):
        bad = self.dir / "bad.json"
        bad.write_text(json.dumps({"bad": True}))
        status, body = self.swap(bad, wait=True)
        done = self.status()
        self.assertEqual((status, done["error"]["code"], done["rolled_back"]), (500, "swap_refused", True), body)
        self.assertEqual(self.chat()["content"], "one-" + ALPHA[:16])                  # the old model still answers
        self.assertEqual(self.svc.model, "f1-model")

    def test_a_held_request_that_is_refused_afterwards_gets_the_error_inside_its_stream(self):
        running = self.slow_stream()
        self.assertEqual(self.swap(self.m1a)[0], 202)
        held = Stream(self.port, messages=[])                                          # an empty conversation: a 400 once it is read
        held.start()
        self.wait_idle()
        held.join(20)
        running.join(20)
        self.assertGreaterEqual(held.keepalives_before_data(), 1)
        self.assertEqual(held.status, 200)                                             # the headers went out while it waited
        self.assertIn('"error"', "".join(held.lines))                                  # the refusal is a line of that stream,
        self.assertEqual(sum(x.startswith("HTTP/") for x in held.lines), 0)           # not a second answer
        self.assertEqual(held.lines[-2:], ["data: [DONE]\n", "\n"])

    def test_a_request_that_is_admitted_but_not_running_yet_is_drained_first(self):
        self.assertTrue(self.svc.reserve_inference())                                  # admitted; it has not taken the turn yet
        self.assertEqual(self.swap(self.m1a)[0], 202)
        end = time.monotonic() + 0.5
        while time.monotonic() < end and "SWAP_MODEL" not in [x[0] for x in self.trace_lines()]:
            time.sleep(0.02)                                                           # (a free turn would let it swap at once)
        self.assertEqual(self.status()["state"], "draining")
        self.assertNotIn("SWAP_MODEL", [x[0] for x in self.trace_lines()])
        self.svc.release_inference()
        self.wait_idle()
        self.assertIn("SWAP_MODEL", [x[0] for x in self.trace_lines()])

    def test_the_gate_opens_when_the_front_reload_fails(self):
        m1b = self.model("F1b", "eins-", think_end=257, eos=259, eos2=258)
        cfg = self.config("F1b", self.exe_a, m1b, "tok1b")
        with mock.patch.object(Service, "reload_front", side_effect=RuntimeError("boom")):
            status, body = self.swap(m1b, config=cfg, wait=True)
        done = self.status()
        self.assertEqual((status, done["state"], done["error"]["code"]), (500, "idle", "swap_failed"), body)
        self.assertIn("boom", done["error"]["message"])
        self.assertEqual(self.request("POST", "/v1/chat/completions",                  # a request is not held for ever
                                      {"model": "m", "max_tokens": 20, "messages": [{"role": "user", "content": "hi"}]})[0], 200)

    def test_a_second_swap_while_one_is_pending_is_409(self):
        running = self.slow_stream()
        self.assertEqual(self.swap(self.m1a)[0], 202)
        status, body = self.swap(self.m1a)
        self.assertEqual((status, body["error"]["code"]), (409, "swap_already_pending"), body)
        self.wait_idle()
        running.join(20)

    def test_drain_timeout_cuts_no_running_answer(self):
        running = self.slow_stream()
        status, body = self.swap(self.m1a, wait=True, drain_timeout_s=0.2)
        self.assertEqual((status, self.status()["error"]["code"]), (409, "drain_timeout"), body)
        running.join(20)
        self.assertEqual(running.text(), "one-" + ALPHA[:16])                          # Mo's decision 3: never cut
        self.assertNotIn("SWAP_MODEL", [x[0] for x in self.trace_lines()])
        self.assertEqual(self.chat()["content"], "one-" + ALPHA[:16])                  # nothing changed


class ReplacedProcess(SwapCase):
    def test_case_b2_replaces_the_process_under_an_open_sse_connection(self):
        cfg = self.config("F2", self.exe_b, self.m2, "tok2", arch="qwen35moe", reasoning_effort="low")
        first = self.slow_stream()                                                      # request 1, on engine 1
        status, body = self.swap(self.m2, config=cfg)
        self.assertEqual((status, self.status()["state"]), (202, "draining"), body)
        second = Stream(self.port)                                                      # request 2 arrives during the drain
        second.start()
        self.wait_idle()
        first.join(20)
        second.join(20)
        self.assertIsNone(second.error)
        self.assertEqual(first.text(), "one-" + ALPHA[:16])                            # request 1: whole, from engine 1
        self.assertGreaterEqual(second.keepalives_before_data(), 1)                    # request 2 was held, the stream open
        self.assertEqual(second.text(), "two-" + ALPHA[:16])                           # ... and answered by engine 2, same connection
        self.assertEqual(second.text("reasoning_content"), "hm")                       # </think> read with family 2's id
        self.assertEqual(second.lines[-2:], ["data: [DONE]\n", "\n"])
        names = [(x[0], x[1]) for x in self.trace_lines()]
        self.assertEqual([n for n in names if n[0] in ("START", "DONE", "QUIT", "GEN")],
                         [("START", "F1"), ("GEN", "F1"), ("DONE", "F1"), ("QUIT", "F1"), ("START", "F2"), ("GEN", "F2"),
                          ("DONE", "F2")])
        self.assertEqual(len(self.pids()), 2)                                          # a new process
        self.assertEqual((self.engine.max_context, self.engine.info["family"]), (8192, "qwen35moe"))
        self.assertNotIn("hold_tok", self.engine.info)                                 # no optional fact of the old process is carried over
        self.assertEqual(self.engine.eos_ids, {259, 258})
        tok = self.tokens["tok2"]                                                       # what request 2 was read with:
        self.assertIs(self.svc.tok, tok)
        self.assertEqual(tok.decode(self.gen_ids()), "<|im_start|>user F2\nhi<|im_end|>\n<|im_start|>assistant F2\n<think>\n")
        self.assertIn("penalty_present=1.5", self.gen_line())                          # family 2's card sampler
        self.assertEqual((self.svc.model, self.svc.model_arch, self.svc.effort_default()), ("F2-model", "qwen35moe", "low"))
        self.assertEqual(self.svc.stop_ids, {259, 258})

    def test_a_start_fault_of_engine_two_rolls_back_to_engine_one(self):
        broken = self.model("F2x", "two-", think_end=257, eos=259, eos2=258, fail_start=True)
        cfg = self.config("F2x", self.exe_b, broken, "tok2", arch="qwen35moe")
        first = self.slow_stream()
        self.assertEqual(self.swap(broken, config=cfg)[0], 202)
        second = Stream(self.port)
        second.start()
        done = self.wait_idle()
        first.join(20)
        second.join(20)
        self.assertEqual((done["error"]["code"], done["rolled_back"]), ("engine_start_failed", True), done)
        self.assertTrue(self.engine.alive())
        self.assertEqual(first.text(), "one-" + ALPHA[:16])
        self.assertEqual(second.text(), "one-" + ALPHA[:16])                          # the held request ran on engine 1 again
        self.assertEqual([x[1] for x in self.trace_lines() if x[0] == "START"], ["F1", "F2x", "F1"])
        self.assertIs(self.svc.tok, self.tokens["tok1"])                               # the front never moved
        self.assertEqual((self.svc.model, self.svc.model_arch), ("f1-model", "qwen4exp"))
        self.assertEqual(self.engine.info["family"], "qwen4exp")
        self.assertEqual(self.engine.info["hold_tok"], 263)
        self.assertEqual(self.chat()["content"], "one-" + ALPHA[:16])


class PromptCacheTokenizer(OtherTokenizer):
    """Tokenizer that shifts every token ID by `offset` so stale PromptEncoder cache hits fail visibly."""

    def __init__(self, offset: int = 0):
        super().__init__()
        self.offset = offset

    def encode_marked(self, text, parse_special=False, plain=()):
        ids, marks = super().encode_marked(text, parse_special, plain)
        return [t + self.offset for t in ids], marks

    def decode(self, ids, errors="replace"):
        return super().decode([t - self.offset if t >= self.offset else t for t in ids], errors=errors)


class FixRoundChecks(SwapCase):
    def test_spawn_avoids_duplicate_serve_and_reads_slots_fallback(self):
        m_slots = self.model("FS", "slots-", think_end=263, eos=257, eos2=258, slots=2, omit_batch_slots=True, ready_holdb=1)
        eng = StrataEngine(str(self.exe_a), ["--serve", *self.args(m_slots)])
        try:
            argv_lines = [ln[len("ARGV "):] for ln in self.trace.read_text().splitlines() if ln.startswith("ARGV ")]
            self.assertEqual(argv_lines[-1].split().count("--serve"), 1, argv_lines[-1])
            self.assertEqual(eng.batch, 2)
        finally:
            eng.close()
        m_solo = self.model("FS1", "solo-", think_end=263, eos=257, eos2=258, slots=1, omit_batch_slots=True)
        eng_solo = StrataEngine(str(self.exe_a), self.args(m_solo))
        try:
            self.assertEqual(eng_solo.batch, 0)
        finally:
            eng_solo.close()
        m_zero = self.model("FS0", "zero-", think_end=263, eos=257, eos2=258, slots=4, batch_slots=0)
        eng_zero = StrataEngine(str(self.exe_a), self.args(m_zero))
        try:
            self.assertEqual(eng_zero.batch, 0)
        finally:
            eng_zero.close()

    def test_hold_end_reads_info_hold_tok_after_swap(self):
        m_ht = self.model("HT", "ht-", think_end=257, hold_tok=311, eos=259, eos2=258)
        cfg = self.config("HT", self.exe_a, m_ht, "tok1b", arch="qwen35moe")
        self.assertEqual(self.swap(m_ht, config=cfg, wait=True)[0], 200)
        self.chat(thinking_token_budget=50)
        self.assertIn("hold=50:311", self.gen_line())
        m_no_ht = self.model("NHT", "nht-", think_end=257, hold_tok=-1, eos=259, eos2=258)
        cfg2 = self.config("NHT", self.exe_a, m_no_ht, "tok1b", arch="qwen35moe")
        self.assertEqual(self.swap(m_no_ht, config=cfg2, wait=True)[0], 200)
        self.chat(thinking_token_budget=50)
        self.assertNotIn("hold=", self.gen_line())

    def test_last_load_s_in_status_and_retry_after_during_swap(self):
        st = self.request("GET", "/v1/status")[1]
        self.assertIn("last_load_s", st)
        self.assertIsInstance(st["last_load_s"], (int, float))
        self.assertIn("last_load_s", self.status())
        running = self.slow_stream()
        self.svc.max_queue = 0
        self.svc.last_load_s = 7.4
        self.assertEqual(self.swap(self.m1a)[0], 202)
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=json.dumps({"model": "m", "max_tokens": 20, "messages": [{"role": "user", "content": "hi"}]}).encode(),
            method="POST", headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(caught.exception.code, 503)
        self.assertEqual(caught.exception.headers.get("Retry-After"), "7")
        self.svc.max_queue = None
        self.wait_idle()
        running.join(20)

    def test_swap_inflight_batch_drain_and_fifo_bounded_wait(self):
        # 1) Admitted request before swap finishes on old model even before live_reqs is populated (swap_inflight drain)
        entered = threading.Event()
        release_prep = threading.Event()
        orig_prepare = Service.prepare

        def slow_prepare(svc_self, *a, **kw):
            if not entered.is_set():
                entered.set()
                release_prep.wait(timeout=5)
            return orig_prepare(svc_self, *a, **kw)

        with mock.patch.object(Service, "prepare", slow_prepare):
            self.addCleanup(release_prep.set)
            early = Stream(self.port)
            early.start()
            self.assertTrue(entered.wait(5))
            self.assertEqual(self.swap(self.m2, config=self.config("F2", self.exe_b, self.m2, "tok2"))[0], 202)
            # Bounded wait test while swap drains (non-streaming request gets HTTP 429 queue_wait_timeout)
            self.svc.queue_timeout_s = 0.15
            late = Stream(self.port, stream=False)
            late.start()
            late.join(10)
            self.assertEqual(late.status, 429)
            self.assertEqual(json.loads("".join(late.lines))["error"]["code"], "queue_wait_timeout")
            self.svc.queue_timeout_s = None
            # Request admitted during swap without timeout waits in FIFO order and runs on new model
            queued_during = Stream(self.port)
            queued_during.start()
            time.sleep(0.1)
            self.assertEqual(self.status()["state"], "draining")
            self.assertEqual(len(self.pids()), 1)
            release_prep.set()
            early.join(20)
            self.wait_idle()
            queued_during.join(20)
        self.assertEqual(early.text(), "one-" + ALPHA[:16])
        self.assertEqual(queued_during.text(), "two-" + ALPHA[:16])

    def test_multi_shard_and_pack_dir_wire_and_id_tag(self):
        shard_dir = self.dir / "q4 shards"
        shard_dir.mkdir()
        s1 = shard_dir / "model-00001.json"
        s2 = shard_dir / "model-00002.json"
        s1.write_text(self.m1a.read_text())
        s2.write_bytes(b'{"shard": 2}')
        manifest = f"{sha_of(s1)} *{s1.name}\n{sha_of(s2)} *{s2.name}\n"
        (shard_dir / "DATA.SHA256").write_text(manifest)
        # Multi-shard list with list of sha256s + opaque id=<tag>
        status, body = self.request("POST", "/v1/admin/swap-model", {
            "path": [str(s1), str(s2)],
            "sha256": [sha_of(s1), sha_of(s2)],
            "id": "q4-shards",
            "wait": True,
        })
        self.assertEqual(status, 200, body)
        wire = [ln[len("WIRE "):] for ln in self.trace.read_text().splitlines() if ln.startswith("WIRE ")][-1]
        self.assertIn("--model ", wire)
        self.assertIn("q4%20shards/model-00001.json", wire)
        self.assertIn("q4%20shards/model-00002.json", wire)
        self.assertIn("id=q4-shards", wire)
        self.assertFalse(any(len(w) == 64 for w in wire.split()), wire)
        # Pack directory sends --model <dir> with id=<16-hex> (no 64-hex on wire)
        pack = self.dir / "ds_pack"
        pack.mkdir()
        (pack / "model.json").write_text(self.m1a.read_text())
        (pack / "DATA.SHA256").write_text(f"{sha_of(pack / 'model.json')} *model.json\n")
        pack_status, pack_body = self.request("POST", "/v1/admin/swap-model", {
            "path": str(pack),
            "sha256": sha_of(pack / "DATA.SHA256"),
            "wait": True,
        })
        self.assertEqual(pack_status, 200, pack_body)
        pack_wire = [ln[len("WIRE "):] for ln in self.trace.read_text().splitlines() if ln.startswith("WIRE ")][-1]
        self.assertIn(f"--model {pack}", pack_wire)
        self.assertIn("id=" + sha_of(pack / "DATA.SHA256")[:16], pack_wire)
        self.assertFalse(any(len(w) == 64 for w in pack_wire.split()), pack_wire)
        # Multi-shard list verified by DATA.SHA256 digest
        status2, body2 = self.request("POST", "/v1/admin/swap-model", {
            "path": [str(s1), str(s2)],
            "sha256": sha_of(shard_dir / "DATA.SHA256"),
            "wait": True,
        })
        self.assertEqual(status2, 200, body2)
        wire2 = [ln[len("WIRE "):] for ln in self.trace.read_text().splitlines() if ln.startswith("WIRE ")][-1]
        self.assertIn("id=" + sha_of(shard_dir / "DATA.SHA256")[:16], wire2)
        self.assertFalse(any(len(w) == 64 for w in wire2.split()), wire2)
        # Bad shard digest refuses 400 before drain
        bad_status, bad_body = self.request("POST", "/v1/admin/swap-model", {
            "path": [str(s1), str(s2)],
            "sha256": [sha_of(s1), "0" * 64],
        })
        self.assertEqual((bad_status, bad_body["error"]["code"]), (400, "sha_mismatch"), bad_body)

    def test_full_front_reload_prompts_has_mtp_effort_and_card_sampling_overlay(self):
        self.tokens["pt1"] = PromptCacheTokenizer(offset=0)
        self.tokens["pt2"] = PromptCacheTokenizer(offset=1000)
        (self.dir / "pt1").mkdir()
        (self.dir / "pt1" / "vocab.json").write_text("{}")
        (self.dir / "pt2").mkdir()
        (self.dir / "pt2" / "vocab.json").write_text("{}")
        (self.dir / "pt2" / "chat_template.jinja").write_text(F2_TEMPLATE)
        self.svc.bind_front(self.tokens["pt1"], self.svc.template, self.svc.model)
        self.assertIsNotNone(self.svc.prompts)
        self.chat()
        ids1 = self.gen_ids()
        self.svc.has_mtp = True
        m_ov = self.model("OV", "ov-", think_end=257, eos=259, eos2=258,
                          card_temp="0.65", card_top_p="0.9", card_top_k=30)
        cfg = self.config("OV", self.exe_b, m_ov, "pt2", arch="unknown-family")
        self.assertEqual(self.swap(m_ov, config=cfg, wait=True)[0], 200)
        self.assertIsNone(self.svc._has_mtp)
        self.assertFalse(self.svc.has_mtp)
        self.assertEqual(self.svc.effort_default(), "high")
        self.chat()
        ids2 = self.gen_ids()
        self.assertNotEqual(ids1, ids2)
        self.assertTrue(all(t >= 1000 for t in ids2), ids2)
        self.assertIn("temperature=0.65", self.gen_line())
        self.assertIn("top_p=0.9", self.gen_line())
        self.assertIn("top_k=30", self.gen_line())

    def test_swap_cmd_batch_exclusive_control(self):
        m_batch = self.model("FB", "batch-", think_end=263, eos=257, eos2=258, slots=2, ready_holdb=1)
        eng = StrataEngine(str(self.exe_a), self.args(m_batch))
        try:
            self.assertEqual(eng.batch, 2)
            with mock.patch.object(eng, "_exclusive_control", wraps=eng._exclusive_control) as spy:
                ok, text, fields = eng.swap_cmd(f"SWAP_MODEL --model {self.m1a}")
                self.assertTrue(ok, text)
                self.assertEqual(spy.call_count, 1)
        finally:
            eng.close()


class FixRound2Checks(SwapCase):
    def test_case_a_refreshes_stop_ids_and_info_family_without_config(self):
        # B1: Case A (no config) must refresh Service.stop_ids from SWAPOK stop_ids=
        m_new_stop = self.model("F1stop", "stp-", think_end=263, eos=301, eos2=302, family="qwen4exp")
        self.assertEqual(self.swap(m_new_stop, wait=True)[0], 200)
        self.assertTrue({301, 302}.issubset(self.svc.stop_ids), self.svc.stop_ids)
        msg = self.chat()
        self.assertEqual(msg["content"], "stp-" + ALPHA[:16])
        # B1 + R1: Case B1 on non-inkling exe uses INFO/SWAPOK family= for inkling, model_arch, and frontend._FAMILY
        from serve import frontend
        self.addCleanup(frontend.use_family, None)
        m_ink = self.model("INK", "ink-", think_end=263, eos=257, eos2=258, family="inkling2_loop", default_thinking=0)
        cfg_ink = self.config("INK", self.exe_a, m_ink, "tok1b", arch=None)
        self.assertEqual(self.swap(m_ink, config=cfg_ink, wait=True)[0], 200)
        self.assertTrue(self.svc.inkling)
        self.assertEqual(self.svc.model_arch, "inkling2_loop")
        self.assertEqual(self.svc.family, "inkling2")
        self.assertEqual(frontend._FAMILY, "inkling2")
        self.assertEqual(frontend.effort_kwargs(False), {"reasoning_effort": "none"})
        self.assertIsNone(self.svc.effort_default())
        # Swapping back to qwen4exp restores frontend._FAMILY and thinking default
        m_q = self.model("Q4", "q4-", think_end=263, eos=257, eos2=258, family="qwen4exp", default_thinking=1)
        cfg_q = self.config("Q4", self.exe_a, m_q, "tok1", arch=None)
        self.assertEqual(self.swap(m_q, config=cfg_q, wait=True)[0], 200)
        self.assertFalse(self.svc.inkling)
        self.assertEqual(self.svc.model_arch, "qwen4exp")
        self.assertIsNone(self.svc.family)
        self.assertIsNone(frontend._FAMILY)
        self.assertEqual(frontend.effort_kwargs(False), {"enable_thinking": False})
        self.assertEqual(self.svc.effort_default(), "high")

    def test_wait_swap_ready_cancel_first_disconnect_wakeup_and_no_hol_stall(self):
        import socket
        # 1) B2: cancel.is_set() checked BEFORE state == "idle"
        cancel_direct = threading.Event()
        cancel_direct.set()
        with self.assertRaises(server.ClientGone):
            list(self.svc.wait_swap_ready(cancel_direct))
        self.assertEqual(self.svc.swap_inflight, 0)

        # 2) B2: disconnect wakes wait_swap_ready immediately even with long QUEUE_BEAT_S while swap stays draining
        with mock.patch.object(server, "QUEUE_BEAT_S", 10.0):
            self.assertTrue(self.svc.reserve_inference())
            self.assertEqual(self.swap(self.m1a)[0], 202)
            sock = socket.create_connection(("127.0.0.1", self.port), timeout=5)
            payload = json.dumps({"model": "m", "stream": True, "max_tokens": 20,
                                  "messages": [{"role": "user", "content": "hi"}]}).encode()
            req = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                   f"Content-Length: {len(payload)}\r\n\r\n").encode() + payload
            sock.sendall(req)
            t_wait = time.monotonic() + 3.0
            while time.monotonic() < t_wait and self.svc.swap_held == 0:
                time.sleep(0.02)
            self.assertEqual(self.svc.swap_held, 1)
            t_close = time.monotonic()
            sock.close()
            while time.monotonic() - t_close < 2.0 and self.svc.swap_held > 0:
                time.sleep(0.02)
            elapsed = time.monotonic() - t_close
            try:
                self.assertEqual(self.status()["state"], "draining")
                self.assertEqual(self.svc.swap_held, 0)
                self.assertLess(elapsed, 2.0)
            finally:
                self.svc.release_inference()
                self.wait_idle()

        # 3) B2: blocked keep-alive write of waiter 0 does not hold the head of the queue
        handler_cls = self.httpd.RequestHandlerClass
        orig_sse = handler_cls._sse
        ka_entered = threading.Event()
        release_ka = threading.Event()
        hooked = []

        def hook_sse(h_self):
            orig_sse(h_self)
            if not hooked and not getattr(h_self, "_ka_hooked", False):
                h_self._ka_hooked = True
                hooked.append(h_self)
                orig_write = h_self.wfile.write

                def blocking_write(data):
                    if b": keep-alive" in data and not ka_entered.is_set():
                        ka_entered.set()
                        release_ka.wait(timeout=10)
                    return orig_write(data)

                h_self.wfile.write = blocking_write

        self.addCleanup(release_ka.set)
        running = self.slow_stream()
        self.assertEqual(self.swap(self.m1)[0], 202)
        with mock.patch.object(handler_cls, "_sse", hook_sse):
            waiter1 = Stream(self.port)
            waiter1.start()
            self.assertTrue(ka_entered.wait(5), "waiter1 never entered keep-alive write")
            waiter2 = Stream(self.port)
            waiter2.start()
            time.sleep(0.08)
            running.join(20)
            self.wait_idle()
            # While waiter1 is still blocked in wfile.write, waiter2 and a fresh request must complete!
            waiter2.join(4)
            self.assertFalse(waiter2.is_alive(), "waiter2 stalled behind waiter1 keep-alive write")
            self.assertEqual(waiter2.text(), "one-" + ALPHA[:16])
            self.assertEqual(self.chat()["content"], "one-" + ALPHA[:16])
            release_ka.set()
            waiter1.join(5)
            self.assertEqual(waiter1.text(), "one-" + ALPHA[:16])

    def test_swap_drafter_updates_info_and_wait_true_status_race(self):
        # B3a: SWAP_DRAFTER updates self.info["drafting"] and self.info["drafter"] and Service.has_mtp
        self.engine.info["drafting"] = "mtp"
        self.engine.info["drafter"] = "mtp"
        self.svc._has_mtp = None
        self.assertTrue(self.svc.has_mtp)
        drafter = self.dir / "dspark.bin"
        drafter.write_bytes(b"dspark")
        status, body = self.swap(drafter, kind="drafter", drafter_kind="dspark", wait=True)
        self.assertEqual(status, 200, body)
        self.assertEqual(self.engine.info.get("drafting"), "dspark")
        self.assertEqual(self.engine.info.get("drafter"), "dspark.bin")
        self.assertFalse(self.svc.has_mtp)
        off_status, off_body = self.request("POST", "/v1/admin/swap-drafter", {"path": "off", "wait": True})
        self.assertEqual(off_status, 200, off_body)
        self.assertEqual(self.engine.info.get("drafting"), "off")
        self.assertEqual(self.engine.info.get("drafter"), "none")
        self.assertFalse(self.svc.has_mtp)

        # B3b: wait=True returns its own final swap snapshot even if a second swap starts right after join()
        bad = self.dir / "bad_race.json"
        bad.write_text(json.dumps({"bad": True}))
        running = self.slow_stream()
        # Wait until running finishes, then run failing swap with wait=True and fire swap 2 immediately on join()
        running.join(20)
        orig_join = threading.Thread.join
        fired = threading.Event()
        slow_again = [None]

        def raced_join(t_self, timeout=None):
            orig_join(t_self, timeout=timeout)
            if t_self.name == "strata-swap" and not fired.is_set():
                fired.set()
                slow_again[0] = self.slow_stream()
                self.assertEqual(self.swap(self.m1a, wait=False)[0], 202)

        with mock.patch.object(threading.Thread, "join", raced_join):
            st_code, st_body = self.swap(bad, wait=True)
        self.assertEqual(st_code, 500, st_body)
        self.assertEqual(st_body["error"]["code"], "swap_refused", st_body)
        self.assertEqual(st_body["swap"]["state"], "idle", st_body)
        self.assertNotEqual(st_body["swap"]["id"], self.status()["id"] if self.status()["state"] != "idle" else "")
        self.wait_idle()
        if slow_again[0] is not None:
            slow_again[0].join(20)

    def test_batch_bgen_drain_clears_slot_held_and_reloads_batch_slots(self):
        # B4 (R2) + N1 (batch_slots reload) + N3 (real BGEN drain, 2-waiter FIFO, error codes)
        m_b2 = self.model("B2", "b2-", think_end=263, eos=257, eos2=258, slots=2, batch_slots=2, ready_holdb=1)
        m_b4 = self.model("B4", "b4-", think_end=263, eos=257, eos2=258, slots=4, batch_slots=4, ready_holdb=1)
        eng = StrataEngine(str(self.exe_a), self.args(m_b2))
        self.addCleanup(lambda: eng.alive() and eng.close())
        svc = Service(eng, self.tokens["tok1"], ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="batch-m")
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        port = httpd.server_address[1]

        # Error checks (N3): 400 bad_verify, bad_drain_timeout, bad_id; 409 swap_unavailable & not_loaded
        for bad_spec, want_code in (
            ({"path": str(m_b4), "sha256": sha_of(m_b4), "verify": "bogus"}, "bad_verify"),
            ({"path": str(m_b4), "sha256": sha_of(m_b4), "drain_timeout_s": -1}, "bad_drain_timeout"),
            ({"path": str(m_b4), "sha256": sha_of(m_b4), "id": "bad=id"}, "bad_id"),
        ):
            data = json.dumps(bad_spec).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/admin/swap-model", data=data,
                                         headers={"Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(req, timeout=10)
            self.assertEqual((caught.exception.code, json.loads(caught.exception.read().decode())["error"]["code"]),
                             (400, want_code))

        # Trigger real BGEN by starting 2 concurrent streams on the 2-slot batch engine
        s1 = Stream(port)
        s2 = Stream(port)
        s1.start()
        s2.start()
        self.assertTrue(s1.first_data.wait(5))
        # Seed slot_held and capture slot_held right after SWAP_MODEL completes (before w1/w2 run on the new model)
        eng.slot_held[0] = [11, 22, 33]
        slot_held_at_swap = []
        orig_refresh = svc.refresh_engine_front

        def capture_refresh():
            orig_refresh()
            slot_held_at_swap.append([list(s) for s in eng.slot_held])

        # Start swap while BGEN/GEN is active, then queue 2 waiters in order
        with mock.patch.object(svc, "refresh_engine_front", capture_refresh):
            swap_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/admin/swap-model",
                data=json.dumps({"path": str(m_b4), "sha256": sha_of(m_b4)}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(swap_req, timeout=10) as r:
                self.assertEqual(r.status, 202)
            w1 = Stream(port, messages=[{"role": "user", "content": "w1-alpha"}])
            w1.start()
            t_end = time.monotonic() + 3.0
            while time.monotonic() < t_end and svc.swap_held < 1:
                time.sleep(0.01)
            w2 = Stream(port, messages=[{"role": "user", "content": "w2-beta-longer"}])
            w2.start()
            t_end = time.monotonic() + 3.0
            while time.monotonic() < t_end and svc.swap_held < 2:
                time.sleep(0.01)
            s1.join(20)
            s2.join(20)
            end = time.monotonic() + 15.0
            while time.monotonic() < end:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/admin/swap-status", timeout=10) as r:
                    if json.loads(r.read().decode())["state"] == "idle":
                        break
                time.sleep(0.02)
        w1.join(20)
        w2.join(20)
        self.assertEqual(s1.text(), "b2-" + ALPHA[:16])
        self.assertEqual(s2.text(), "b2-" + ALPHA[:16])
        self.assertEqual(w1.text(), "b4-" + ALPHA[:16])
        self.assertEqual(w2.text(), "b4-" + ALPHA[:16])
        self.assertEqual(eng.batch, 4)
        self.assertEqual(slot_held_at_swap, [[[], [], [], []]])
        trace_txt = self.trace.read_text().splitlines()
        gen_after_swap = [ln for ln in trace_txt[max(i for i, l in enumerate(trace_txt) if l.startswith("SWAP_MODEL ")):]
                          if ln.startswith(("GEN ", "BGEN "))]
        self.assertGreaterEqual(len(gen_after_swap), 2)
        self.assertLess(len(gen_after_swap[0].split()[-1].split(",")),
                        len(gen_after_swap[1].split()[-1].split(",")))
        self.assertTrue(any(l.startswith("BGEN ") for l in trace_txt), trace_txt)

        # 409 not_loaded when engine is closed; 409 swap_unavailable on split/mock engine
        eng.close()
        req_nl = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/admin/swap-model",
            data=json.dumps({"path": str(m_b4), "sha256": sha_of(m_b4), "wait": True}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(urllib.error.HTTPError) as caught_nl:
            urllib.request.urlopen(req_nl, timeout=10)
        self.assertEqual((caught_nl.exception.code, json.loads(caught_nl.exception.read().decode())["error"]["code"]),
                         (409, "not_loaded"))
        eng.split_engine = True
        with self.assertRaises(urllib.error.HTTPError) as caught_unavail:
            urllib.request.urlopen(req_nl, timeout=10)
        self.assertEqual((caught_unavail.exception.code, json.loads(caught_unavail.exception.read().decode())["error"]["code"]),
                         (409, "swap_unavailable"))

    def test_case_b2_reloads_parser_cls_and_rejects_mismatched_path(self):
        # B4 (R4): Case B2 with config whose args do not name `path` is 400 bad_config before drain
        bad_cfg = self.config("mismatch", self.exe_b, self.m1, "tok2", arch="qwen35moe")
        st_bad, body_bad = self.swap(self.m2, config=bad_cfg)
        self.assertEqual((st_bad, body_bad["error"]["code"]), (400, "bad_config"), body_bad)
        self.assertEqual(self.status()["state"], "idle")

        # B4 (R3): parser_cls reloads when target template changes tool-call form
        from serve import frontend
        (self.dir / "tok_ink").mkdir()
        (self.dir / "tok_ink" / "vocab.json").write_text("{}")
        (self.dir / "tok_ink" / "chat_template.jinja").write_text(
            "{% for m in messages %}{{ m.content }}{% endfor %}<|content_invoke_tool_json|>")
        self.tokens["tok_ink"] = OtherTokenizer()
        self.assertIs(self.svc.parser_cls, frontend.OutputParser)
        cfg_ink = self.config("ink_p", self.exe_b, self.m2, "tok_ink", arch="inkling2_loop")
        self.assertEqual(self.swap(self.m2, config=cfg_ink, wait=True)[0], 200)
        self.assertIs(self.svc.parser_cls, frontend.InklingOutputParser)

    def test_swapok_clears_stale_model_facts_and_id(self):
        # B4 (R5) + N1 (id in MODEL_FACTS): stale hold_tok, card_temp, id must be cleared when omitted on next SWAP_MODEL
        m_a = self.model("FA", "fa-", think_end=263, eos=257, eos2=258, hold_tok=311, card_temp="0.65")
        self.assertEqual(self.swap(m_a, id="tag-a", wait=True)[0], 200)
        self.assertEqual(self.engine.info.get("hold_tok"), 311)
        self.assertEqual(self.engine.info.get("card_temp"), "0.65")
        self.assertEqual(self.engine.info.get("id"), "tag-a")
        m_b = self.model("FB_clean", "fb-", think_end=263, eos=257, eos2=258)
        self.assertEqual(self.swap(m_b, id=None, wait=True)[0], 200)
        self.assertNotIn("hold_tok", self.engine.info)
        self.assertNotIn("card_temp", self.engine.info)
        self.assertNotIn("id", self.engine.info)
        self.chat(thinking_token_budget=50)
        self.assertIn("hold=50:263", self.gen_line())

    def test_swapok_model_name_with_space_preserved(self):
        # N1 and I1 (HS-2-REV-r1.md section 3): the engine writes SWAPOK model=<name> with each char <= 0x20, 0x7f and % as %XX (one_proto.hpp
        # pct_encode); the front decodes it once, so engine.info["model"] (and GET /metrics, which reads it) is the real file name.
        cases = [  # (name of the file without .json, the word that the engine writes after model=)
            ("my model", "my%20model.json"),         # a space is %20, not a second word
            ("100%", "100%25.json"),                 # a literal % is %25: it decodes back to %
            ("a%20b", "a%2520b.json"),               # the text %20 in a name is %2520: decoded ONE time it stays %20 (not a space)
            ("c+ model", "c+%20model.json"),         # a + is a +, not a space (unquote, not unquote_plus)
            ("a b=1", "a%20b=1.json"),               # a = inside the name: the word is model=a%20b=1.json, the value starts after the FIRST =
        ]
        for n, (name, wire) in enumerate(cases):
            with self.subTest(name=name):
                m_sp = self.model(name, "sp-", think_end=263, eos=257, eos2=258)
                # id= is echoed as it is (not encoded), so a % in an id must stay: only model= is decoded
                tag = "t%41x" if n == 0 else None
                self.assertEqual(self.swap(m_sp, id=tag, wait=True)[0], 200)
                sent = Path(str(self.trace) + ".sent").read_text().splitlines()[-1]
                self.assertTrue(sent.startswith("SWAPOK model=" + wire + " "), sent)   # the wire is the form of the real engine
                self.assertEqual(self.engine.info.get("model"), name + ".json")
                self.assertEqual(self.engine.info.get("ctx"), 4096)
                self.assertEqual(self.engine.info.get("id"), tag)
                status, metrics = self.request("GET", "/metrics")   # the Monitor tab reads engine.info after the service's own model name
                self.assertEqual(status, 200, metrics)
                self.assertEqual(metrics["engine"]["model"], name + ".json")


if __name__ == "__main__":
    unittest.main()
