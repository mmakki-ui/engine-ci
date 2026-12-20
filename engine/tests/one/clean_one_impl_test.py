#!/usr/bin/env python3
"""clean_one_impl_test.py - U-B3a-1 (B0-11): the one-impl check scans engine/src/one/core with the default --one-dir. ASD-STE100.
The test follows quoted includes from Inkling2, DeepSeek and the Qwen4 loader, including CUDA branches.
It writes .d lists in a temp folder and runs tools/one/clean_check.py.
Use: clean_one_impl_test.py [TREE]   (default: the tree that holds this file). Exit 0 = pass. Needs python3 only."""
import os, re, subprocess, sys, tempfile
from collections import Counter
from pathlib import Path

TREE = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
CC = os.path.join(TREE, "tools", "one", "clean_check.py")
ONE = "engine/src/one"
Q4_HUB = "engine/src/qwen4/qwen4_one_hub.hpp"
INC = ["engine/src", "engine/src/inkling2", "engine/src/dsv41", "engine/src/one/core", "engine/include"]
ROOTS = {"ink": "engine/src/inkling2", "ds": "engine/src/dsv41", "q4": "engine/src/qwen4/qwen4_loader.hpp"}
RX = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)
fails = 0


def ck(name, got, want):
    global fails
    ok = got == want
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else " (got %r want %r)" % (got, want)))
    fails += 0 if ok else 1


def files(folder):
    return sorted(p.relative_to(TREE).as_posix() for p in Path(TREE, folder).rglob("*") if p.is_file())


def source(f):
    text = Path(TREE, f).read_text(encoding="utf-8", errors="replace")
    return re.sub(r"//[^\n]*|/\*.*?\*/", " ", text, flags=re.S)


def closure(root):
    todo = [root] if Path(TREE, root).is_file() else [
        f for f in files(root) if f.endswith((".h", ".hpp", ".cuh", ".cu", ".cpp", ".c", ".inc"))]
    seen = set()
    while todo:
        f = todo.pop()
        if f in seen or not os.path.isfile(os.path.join(TREE, f)):
            continue
        seen.add(f)
        for h in RX.findall(source(f)):
            cand = [os.path.normpath(os.path.join(os.path.dirname(f), h))] + [os.path.normpath(os.path.join(i, h)) for i in INC]
            for c in cand:
                c = c.replace("\\", "/")
                if os.path.isfile(os.path.join(TREE, c)):
                    todo.append(c)
                    break
    return sorted(seen)


def run(args):
    p = subprocess.run([sys.executable, "-I", CC] + args, cwd=TREE, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


# Count independently of clean_check and check direct hub paths even when a
# transitive include would still put the same header in the dependency list.
core = files(ONE + "/core")
product = files(ONE)
ck("pinned pilot core inventory", len(core), 60)
ck("pinned pilot product inventory", len(product), 98)
hub = source(Q4_HUB)
ck("core folder matches Qwen4 kCoreHeaders", re.findall(r"\bkCoreHeaders\s*=\s*(\d+)\s*;", hub), [str(len(core))])
expected = Counter("../" + f[len("engine/src/"):] for f in core + [ONE + "/opt/one_read_split.hpp"])
actual = Counter(RX.findall(hub))
ck("Qwen4 hub missing includes", expected - actual, Counter())
ck("Qwen4 hub extra or repeated includes", actual - expected, Counter())
tmp = tempfile.mkdtemp(prefix="clean_one_impl_")
lists = {}
for k, root in ROOTS.items():
    paths = closure(root)
    if k == "q4":
        ck("Qwen4 loader reaches the hub", Q4_HUB in paths, True)
    lists[k] = os.path.join(tmp, k + ".norm.d")
    Path(lists[k]).write_text(k + ": " + " ".join(paths) + "\n", encoding="utf-8")


def deps(*ks):
    return sum((["--deps", lists[k]] for k in ks), [])


for keys in (("ink", "ds"), ("ink", "ds", "q4")):
    n = len(keys)
    rc, out = run(["one-impl", "--root", "."] + deps(*keys))
    ck(f"one-impl {n} lists exit 0", rc, 0)
    ck(f"one-impl {len(core)} files, {n} lists", out.strip().splitlines()[-1:],
       [f"clean_check one-impl: PASS {len(core)} files, in all {n} lists, 0 entries unread, "
        f"0 sha compared against another file, {n * len(core)} against itself"])
rc, out = run(["one-impl", "--root", "."] + deps("ink"))
ck("one-impl 1 list exit 2", rc, 2)
# negative: a core file missing in one list is a fault
bad = os.path.join(tmp, "bad.norm.d")
open(bad, "w").write("bad: " + " ".join(f for f in core if not f.endswith("one_kv.hpp")) + "\n")
rc, out = run(["one-impl", "--root", ".", "--deps", lists["ink"], "--deps", bad])
ck("one-impl missing file exit 1", rc, 1)
ck("one-impl names the missing file", "one_kv.hpp is not in the dependency list bad.norm.d" in out, True)
rc, out = run(["dup", "--root", "."])
ck("dup exit 0", rc, 0)
ck(f"dup PASS {len(product)} product files, 0 copies", out.strip().splitlines()[-1:],
   [f"clean_check dup: PASS {len(product)} product files, 0 copies"])
rc, out = run(["lint-one", "--root", "engine/src/one"])
ck("lint-one exit 0", rc, 0)
ck("lint-one 0 hits", bool(re.search(r"^clean_check lint-one: PASS [1-9]\d* files, 0 hits, \d+ allow rows used\Z", out.strip(), re.M)), True)
print(("PASS" if not fails else "FAIL") + " clean_one_impl_test: %d fault(s)" % fails)
sys.exit(1 if fails else 0)
