#!/usr/bin/env python3
"""test_g16p_summary.py (unit G16P): fixture test of the load line diff rows that mk_k16p.py --pkgform adds to kits/one-g16-r1f/k16_summary.py. Run (WSL): python3 -I test_g16p_summary.py. Exit 0: all cases as expected. ASD-STE100.
It copies the kit scorer and probe.ref to a temp dir (TMPDIR), makes a baseline folder and a result folder with 2 legs (8k-B1, cpu-64k-B1), and reads the rows."""
import os, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); KIT = os.path.join(HERE, os.environ.get("K16P_KITS", "kits"), "one-g16-r1f"); RK = os.path.join(HERE, "..", "K16", "ref-keys.tsv")
LINE = "x: PASS | read 19674 tok in 3950.4 ms (4980.3 tok/s) | write 1261 tok, 6.293 ms a token, step 32.1 ms x 5.1 tok | task 11885.3 ms, fixed 13716.4 ms | answers %s | reuse model misses 0 | stop quit"
KEYS = {"8k-B1": "6653c752d86e58de", "cpu-64k-B1": "328afd1c8624a46a"}
ERR = ('[one-params] {"tp":"SET","name":"STRATA_ONE_PROFILE","value":"%s/one-profile.txt","from":"env"}\n[one-params] {"tp":"RESOLVE","family":"%s","set":%d,"fnv":"%s"}\n'
       '[one-core] {"tp":"ALIAS","name":"INK_X","value":"1","from":"one-alias.txt"}\n[one-drafter] loaded 3 MiB\n')
fails = 0


def mk(d, legs, profdir, fam="loop-moe", nset=6, fnv="aa", extra=""):
    os.makedirs(d)
    open(os.path.join(d, "k16-plan.tsv"), "w").write("\n".join("%s|lever|k16one|%s|-|P|A" % (l, "8k" if l.startswith("8k") else "cut8") for l in legs) + "\n")
    for l in legs:
        os.makedirs(os.path.join(d, "legs", l))
        open(os.path.join(d, "legs", l, "leg.log"), "w").write(LINE % KEYS[l] + "\n")
        open(os.path.join(d, "legs", l, "x.err"), "w").write(ERR % (profdir, fam, nset, fnv) + extra)


def score(tmp, res, refglob):
    k = os.path.join(tmp, "kit"); os.makedirs(k, exist_ok=True)
    shutil.copyfile(os.path.join(KIT, "k16_summary.py"), os.path.join(k, "k16_summary.py"))
    open(os.path.join(k, "probe.ref"), "w").write(refglob + "\n")
    p = subprocess.run([sys.executable, "-I", os.path.join(k, "k16_summary.py"), res, "--records", os.path.join(KIT, "k16-records.json"), "--refkeys", RK], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def case(name, res_kw, want, refglob_ok=True):
    global fails
    tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
    base = os.path.join(tmp, "base", "ink-smoke-g2-1-X"); mk(base, ["8k-B1", "cpu-64k-B1"], "/data/apps/inkling2/build/ink-one-y-g2")
    res = os.path.join(tmp, "res"); mk(res, ["8k-B1", "cpu-64k-B1"], "/data/apps/inkling2/build/ink-one-y-r1f", **res_kw)
    rc, out = score(tmp, res, os.path.join(tmp, "base", "*", "") if refglob_ok else os.path.join(tmp, "nobase", "*", ""))
    miss = [w for w in want if w not in out]
    print("%s %s" % ("OK  " if not miss else "FAIL", name)); fails += bool(miss)
    for w in miss:
        print("     missing: %s\n     output rows:" % w); [print("       " + x[:230]) for x in out.splitlines() if "PROBE" in x or "SMOKE" in x]


case("equal load lines (paths differ only by package name): LOADDIFF PASS, STATE PASS, RESOLVE PASS", {}, ["ROW PROBE LOADDIFF 8k-B1: REPORT | PASS (empty)", "ROW PROBE LOADDIFF cpu-64k-B1: REPORT | PASS (empty)", "ROW PROBE STATE 8k-B1: REPORT | PASS (equal)", "SMOKE RESOLVE 8k-B1", "exactly one RESOLVE line, family loop-moe, set 6"])
case("a changed load line: LOADDIFF FLAG", {"extra": '[one-drafter] loaded 9 MiB\n'}, ["ROW PROBE LOADDIFF 8k-B1: REPORT | FLAG (not empty)"])
case("family unknown on a product start: a FAIL row", {"fam": "unknown"}, ["SMOKE RESOLVE 8k-B1", "FAIL"])
case("no baseline folder: the row says so, no number", {}, ["ROW PROBE base: REPORT | no baseline folder"], refglob_ok=False)
print("test_g16p_summary: %s" % ("ALL OK" if not fails else "%d case(s) FAILED" % fails)); sys.exit(1 if fails else 0)
