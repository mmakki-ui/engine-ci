#!/usr/bin/env python3
"""clean_one_impl_test.py - U-B3a-1 (B0-11): the one-impl check scans engine/src/one/core with the default --one-dir. ASD-STE100.
The test reads the include closure of the source folder of each binary, writes .d lists in a temp folder, and runs tools/one/clean_check.py.
Use: clean_one_impl_test.py [TREE]   (default: the tree that holds this file). Exit 0 = pass. Needs python3 only."""
import os, re, subprocess, sys, tempfile

TREE = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
CC = os.path.join(TREE, "tools", "one", "clean_check.py")
SRC = "engine/src"
INC = ["engine/src", "engine/src/inkling2", "engine/src/dsv41", "engine/src/one/core", "engine/include"]
HUBS = {"ink": "engine/src/inkling2", "ds": "engine/src/dsv41", "q4": "engine/src/qwen4"}
RX = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)
fails = 0


def ck(name, got, want):
    global fails
    ok = got == want
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else " (got %r want %r)" % (got, want)))
    fails += 0 if ok else 1


def closure(folder):
    todo = sorted(os.path.relpath(os.path.join(d, n), TREE).replace("\\", "/") for d, _, fs in os.walk(os.path.join(TREE, folder)) for n in fs
                  if n.endswith((".h", ".hpp", ".cuh", ".cu", ".cpp", ".c", ".inc")))
    seen = set()
    while todo:
        f = todo.pop()
        if f in seen or not os.path.isfile(os.path.join(TREE, f)):
            continue
        seen.add(f)
        txt = open(os.path.join(TREE, f), encoding="utf-8", errors="replace").read()
        for h in RX.findall(txt):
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


core = sorted(os.path.relpath(os.path.join(d, n), TREE).replace("\\", "/") for d, _, fs in os.walk(os.path.join(TREE, "engine/src/one/core")) for n in fs)
ck("core folder holds 60 files", len(core), 60)
tmp = tempfile.mkdtemp(prefix="clean_one_impl_")
lists = {}
for k, hub in HUBS.items():
    lists[k] = os.path.join(tmp, k + ".norm.d")
    open(lists[k], "w").write(k + ": " + " ".join(closure(hub)) + "\n")


def deps(*ks):
    return sum((["--deps", lists[k]] for k in ks), [])


rc, out = run(["one-impl", "--root", "."] + deps("ink", "ds"))
ck("one-impl 2 lists exit 0", rc, 0)
ck("one-impl 2 lists cover the core", f"PASS {len(core)} files, in all 2 lists, 0 entries unread" in out, True)
rc, out = run(["one-impl", "--root", "."] + deps("ink", "ds", "q4"))
ck("one-impl 3 lists exit 0", rc, 0)
ck("one-impl 3 lists cover the core", f"PASS {len(core)} files, in all 3 lists, 0 entries unread" in out, True)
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
ck("dup PASS 98 product files, 0 copies", "PASS 98 product files, 0 copies" in out, True)
rc, out = run(["lint-one", "--root", "engine/src/one"])
ck("lint-one exit 0", rc, 0)
ck("lint-one 0 hits", "0 hits" in out, True)
print(("PASS" if not fails else "FAIL") + " clean_one_impl_test: %d fault(s)" % fails)
sys.exit(1 if fails else 0)
