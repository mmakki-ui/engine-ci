#!/usr/bin/env python3
"""u0ds_tee.py OUT.jsonl SCRIPT [ARGS..] (unit U0-DS, 14 Dec 2026). ASD-STE100.
Run SCRIPT (dsv41_replay5.py or dsv41_warm_once5.py, not changed) with its own arguments, and write one JSON line for each POST request that
it sends: the answer text (content, reasoning, tool calls), finish, usage, timings, the times, the size of the engine log at the start
(the log slice of the request), and /proc/<engine pid>/io read_bytes at the start and at the end. It reads only; it changes no request."""
import atexit, hashlib, importlib.machinery, json, os, re, runpy, shlex, shutil, subprocess, sys, threading, time, urllib.request

OUT, SCRIPT = (sys.argv[1], sys.argv[2]) if (__name__ == "__main__" and len(sys.argv) >= 3) else ("", "")
ELOG = os.path.expanduser("~/.local/state/strata/launch/ista-das-coder-128k.engine.log")
_real = urllib.request.urlopen
_real_rmtree = shutil.rmtree
_lock = threading.Lock()
_seq = [0]
_store_dirs = {}
_store_end_done = [False]


def engine_pid():
    p = subprocess.run(["pgrep", "-x", "strata-dsv41"], capture_output=True, text=True).stdout.split()
    return int(p[0]) if p else None


def store_dirs_for(pid):
    if pid in _store_dirs:
        return _store_dirs[pid]
    dirs = []
    try:
        raw = open("/proc/%d/environ" % pid, "rb").read()
        env = {}
        for item in raw.split(b"\0"):
            k, _, v = item.partition(b"=")
            if k:
                env[k.decode("utf-8", "replace")] = v.decode("utf-8", "replace")
        seen = set()
        for key in ("STRATA_ONE_PFX_DISK", "STRATA_DS4_SLOT_DIR"):
            val = (env.get(key) or "").strip()
            if val and val != "0":
                rp = os.path.realpath(val)
                if rp not in seen:
                    seen.add(rp)
                    dirs.append(val)
    except OSError:
        pass
    if dirs:
        _store_dirs[pid] = dirs
    return dirs


def dir_stats(paths):
    if isinstance(paths, (str, bytes, os.PathLike)):
        paths = [os.fspath(paths)]
    total = files = 0
    for path in paths or ():
        if not path or not os.path.isdir(path):
            continue
        try:
            for root, _, fnames in os.walk(path):
                for fn in fnames:
                    try:
                        st = os.lstat(os.path.join(root, fn))
                        total += st.st_size
                        files += 1
                    except OSError:
                        pass
        except OSError:
            pass
    return total, files


def _write_store_end(paths):
    if _store_end_done[0]:
        return
    if isinstance(paths, (str, bytes, os.PathLike)):
        paths = [os.fspath(paths)]
    sb, sf = dir_stats(paths)
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(OUT)), "store_end.json"), "w") as f:
            json.dump({"store_dirs": list(paths), "store_bytes": sb, "store_files": sf}, f)
        _store_end_done[0] = True
    except OSError:
        pass


def _rmtree_hook(path, *a, **kw):
    p = os.fspath(path)
    rp = os.path.realpath(p)
    all_dirs = [d for ds in _store_dirs.values() for d in ds]
    known = {os.path.realpath(d) for d in all_dirs}
    if rp in known or os.path.basename(p).startswith("slots-wo-"):
        _write_store_end(all_dirs or [p])
    return _real_rmtree(path, *a, **kw)


if __name__ == "__main__":
    shutil.rmtree = _rmtree_hook


@atexit.register
def _on_exit():
    all_dirs = []
    seen = set()
    for ds in _store_dirs.values():
        for d in ds:
            rp = os.path.realpath(d)
            if rp not in seen:
                seen.add(rp)
                all_dirs.append(d)
    if all_dirs:
        _write_store_end(all_dirs)


def proc_counts(pid):
    r = {}
    try:
        for line in open("/proc/%d/io" % pid):
            k, v = line.split(":")
            if k in ("read_bytes", "write_bytes", "rchar", "wchar"):
                r[k] = int(v)
        for line in open("/proc/%d/status" % pid):
            k = line.split(":")[0]
            if k in ("VmRSS", "VmPin", "VmLck", "VmHWM"):
                r[k + "_kb"] = int(line.split()[1])
    except (OSError, TypeError, ValueError):
        pass
    sb, sf = dir_stats(store_dirs_for(pid))
    r["store_bytes"] = sb
    r["store_files"] = sf
    return r


def elog_size():
    try:
        return os.path.getsize(ELOG)
    except OSError:
        return 0


class Tee:
    def __init__(self, resp, rec, pid):
        self.resp, self.rec, self.pid, self.done = resp, rec, pid, False

    def __enter__(self):
        self.resp.__enter__()
        return self

    def __exit__(self, *a):
        try:
            return self.resp.__exit__(*a)
        finally:
            self.close_record()

    def __getattr__(self, name):
        return getattr(self.resp, name)

    def __iter__(self):
        for raw in self.resp:
            self.take(raw)
            yield raw

    def take(self, raw):
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            return
        try:
            j = json.loads(line[5:])
        except ValueError:
            return
        if j.get("usage"):
            self.rec["usage"] = j["usage"]
        if j.get("timings"):
            self.rec["timings"] = j["timings"]
        for c in j.get("choices") or []:
            d = c.get("delta") or {}
            self.rec["content"] += d.get("content") or ""
            self.rec["reasoning"] += d.get("reasoning_content") or d.get("reasoning") or ""
            for t in d.get("tool_calls") or []:
                f = t.get("function") or {}
                self.rec["tools"] += "%s|%s|%s" % (t.get("index"), f.get("name") or "", f.get("arguments") or "")
            if c.get("finish_reason"):
                self.rec["finish"] = c["finish_reason"]

    def close_record(self):
        if self.done:
            return
        self.done = True
        self.rec["t1"] = time.time()
        self.rec["p1"] = proc_counts(self.pid) if self.pid else {}
        with _lock:
            with open(OUT, "a") as f:
                f.write(json.dumps(self.rec) + "\n")


def urlopen(req, *a, **kw):
    data = getattr(req, "data", None)
    if data is None:
        return _real(req, *a, **kw)
    pid = engine_pid()
    with _lock:
        _seq[0] += 1
        n = _seq[0]
    rec = {"n": n, "thread": threading.current_thread().name, "bytes": len(data), "body_sha": hashlib.sha256(data).hexdigest()[:16],
           "t0": time.time(), "elog0": elog_size(),
           "p0": proc_counts(pid) if pid else {}, "content": "", "reasoning": "", "tools": "", "finish": None}
    return Tee(_real(req, *a, **kw), rec, pid)


if __name__ == "__main__":
    urllib.request.urlopen = urlopen
_hold_refused = [False]


class HoldCopyRefusedError(RuntimeError):
    """Raised when launched strata server.py is not the hold-patched copy."""


_PYTHON_BIN_RX = re.compile(r"^python(?:3(?:\.\d+)?)?$")
_HOLD_SEG_RX = re.compile(r"(?:^|/)terminal-0\.1\.59\.1-hold(?:/|$)")


def _split_argv(cmd_or_argv):
    if isinstance(cmd_or_argv, (list, tuple)):
        return [str(x) for x in cmd_or_argv if str(x)]
    if not cmd_or_argv:
        return []
    try:
        return shlex.split(str(cmd_or_argv))
    except ValueError:
        return str(cmd_or_argv).split()


def _expected_hold_root(strata_bin):
    if not strata_bin:
        return None
    norm = os.path.normpath(strata_bin)
    if os.path.basename(norm) == "strata" and os.path.basename(os.path.dirname(norm)) == "bin":
        root = os.path.normpath(os.path.dirname(os.path.dirname(norm)))
        if os.path.basename(root) == "terminal-0.1.59.1-hold":
            return root
    return None


def _root_matches(path, expected_root, is_file=False):
    if not path:
        return False
    norm = os.path.normpath(path)
    if norm == "/tmp" or norm.startswith("/tmp/"):
        return False
    if expected_root is not None:
        if expected_root == "/tmp" or expected_root.startswith("/tmp/"):
            return False
        if is_file:
            return norm.startswith(expected_root + "/")
        return norm == expected_root
    return bool(_HOLD_SEG_RX.search(norm))


def _parse_serve_invocation(argv):
    if not argv:
        return None, None
    exe = os.path.basename(argv[0])
    if exe == "strata.py":
        return ("script", argv[0]) if len(argv) >= 2 and argv[1] == "serve" else (None, None)
    if not _PYTHON_BIN_RX.match(exe):
        return None, None
    i = 1
    while i < len(argv):
        tok = argv[i]
        if tok == "-c" or tok.startswith("-c"):
            return None, None
        if tok == "-m" or tok.startswith("-m"):
            mod = argv[i + 1] if tok == "-m" and i + 1 < len(argv) else tok[2:]
            return ("module", None) if mod == "serve.server" else (None, None)
        if tok in ("-W", "-X", "--check-hash-based-pycs"):
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        base = os.path.basename(tok)
        if base == "server.py":
            return "script", tok
        if base == "strata.py" and i + 1 < len(argv) and argv[i + 1] == "serve":
            return "script", tok
        return None, None
    return None, None


def _is_hold_serve(cmd_or_argv, cwd="", expected_root=None):
    argv = _split_argv(cmd_or_argv)
    mode, script_arg = _parse_serve_invocation(argv)
    if not mode:
        return False
    if mode == "module":
        return _root_matches(cwd, expected_root, is_file=False) or _root_matches(argv[0], expected_root, is_file=True)
    if os.path.isabs(script_arg):
        return _root_matches(script_arg, expected_root, is_file=True)
    return _root_matches(cwd, expected_root, is_file=False)


def _iter_proc_entries(proc_root=None):
    root = proc_root or os.environ.get("KITAB_PROC_ROOT") or "/proc"
    self_pid = str(os.getpid())
    try:
        names = os.listdir(root)
    except OSError:
        return
    for name in names:
        if not name.isdigit() or name == self_pid:
            continue
        pdir = os.path.join(root, name)
        try:
            with open(os.path.join(pdir, "cmdline"), "rb") as fh:
                raw = fh.read()
        except OSError:
            continue
        if not raw:
            continue
        argv = [p.decode("utf-8", "replace") for p in raw.split(b"\0") if p]
        if not argv:
            continue
        try:
            cwd = os.readlink(os.path.join(pdir, "cwd"))
        except OSError:
            cwd = ""
        yield name, argv, cwd


def verify_hold_terminal(strata_bin, state_path=None, pgrep_text=None, proc_entries=None):
    """Verify running serve process (real argv + /proc/<pid>/cwd) matches expected hold root."""
    del state_path  # Architect ruling AI.6: state file cwd is a stale adopt.py record and must never pass this check.
    _hold_refused[0] = False
    if not strata_bin or "terminal-0.1.59.1-hold" not in strata_bin:
        return
    expected_root = _expected_hold_root(strata_bin)
    if proc_entries is not None:
        for entry in proc_entries:
            pid, cmd = entry[0], entry[1]
            cwd = entry[2] if len(entry) > 2 else ""
            if str(pid) == str(os.getpid()):
                continue
            if _is_hold_serve(cmd, cwd, expected_root):
                return
        _hold_refused[0] = True
        raise HoldCopyRefusedError("REFUSED: terminal is not the hold copy")
    if pgrep_text is None:
        for _, argv, cwd in _iter_proc_entries():
            if _is_hold_serve(argv, cwd, expected_root):
                return
        try:
            p = subprocess.run(
                ["pgrep", "-af", r"(strata\.py[[:space:]]+serve|server\.py|-m[[:space:]]+serve\.server)"],
                capture_output=True, text=True, timeout=10,
            )
            pgrep_text = (p.stdout or "") + (p.stderr or "")
        except Exception:
            pgrep_text = ""
    for line in pgrep_text.splitlines():
        parts = line.strip().split(None, 1)
        cmd = parts[1] if len(parts) == 2 and parts[0].isdigit() else line.strip()
        if _is_hold_serve(cmd, "", expected_root):
            return
    _hold_refused[0] = True
    raise HoldCopyRefusedError("REFUSED: terminal is not the hold copy")


_real_exec_module = importlib.machinery.SourceFileLoader.exec_module


def _hook_exec_module(self, module):
    _real_exec_module(self, module)
    strata_bin = os.environ.get("KITAB_STRATA_BIN")
    if getattr(module, "__name__", None) == "r5" and strata_bin:
        module.ST = strata_bin
        orig_sp = getattr(module, "sp", None)
        if orig_sp is not None and hasattr(orig_sp, "up") and not getattr(orig_sp.up, "_kitab_checked", False):
            orig_up = orig_sp.up
            checked = [False]

            def wrapped_up(*a, **kw):
                res = orig_up(*a, **kw)
                if res and not checked[0]:
                    checked[0] = True
                    verify_hold_terminal(strata_bin)
                return res

            wrapped_up._kitab_checked = True
            orig_sp.up = wrapped_up


if __name__ == "__main__":
    importlib.machinery.SourceFileLoader.exec_module = _hook_exec_module
    _local_r5 = os.path.join(os.path.dirname(os.path.abspath(SCRIPT)), "dsv41_replay5.py")
    if not os.environ.get("DSF_R5") and os.path.isfile(_local_r5):
        os.environ["DSF_R5"] = _local_r5
    sys.argv = [SCRIPT] + sys.argv[3:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(SCRIPT)))
    try:
        runpy.run_path(SCRIPT, run_name="__main__")
    except SystemExit:
        if _hold_refused[0]:
            print("REFUSED: terminal is not the hold copy", flush=True)
            sys.exit(3)
        raise
    if _hold_refused[0]:
        print("REFUSED: terminal is not the hold copy", flush=True)
        sys.exit(3)
