#!/usr/bin/env python3
"""alias_host_test.py ALIAS_FILE [--core-src DIR] - the host test of the ALIAS KIT (architect section 86 A). FABLE-EXEC. WSL, from the EXIT folder.
It compiles the two WP2 adapters of the FINAL product tree as they are (inkling2/ink_one_wp2.h, tag ink; dsv41/ds4_one_wp2.hpp, tag ds4): the hub
calls their apply() first (ink_one_hub.h:43). For each of the 4 set files (v17, v18 = Inkling2; v10, v11 = DeepSeek) the environment is the rows
NAME=value of the set file; STRATA_ONE_PROFILE keeps its file name, its folder becomes a temp folder (the box folder is not on the host).
  case N (no table beside the profile): apply() must give false and the line "[one-fault] STRATA_ONE_ALIAS: the alias file ... cannot be read".
  case T (ALIAS_FILE copied to <folder of the profile>/one-alias.txt): apply() must give true (rc 0) and no "[one-fault]" line.
Last line: "alias host test: N checks, B bad: PASS|FAIL". rc 0 = PASS."""
import os, re, shutil, subprocess, sys, tempfile
a = sys.argv[1:]
if not a: print(__doc__); sys.exit(4)
AF = a[0]
src = a[a.index("--core-src") + 1] if "--core-src" in a else None
if src is None:
    out = [l.split(" ", 1)[1].strip() for l in open("exec/FINAL-5.txt") if l.startswith("out ")][0]
    src = out + "/p1/engine/src"
T = tempfile.mkdtemp(); n = bad = 0
def chk(name, ok, extra=""):
    global n, bad
    n += 1
    if not ok: bad += 1
    print("%s %s %s" % ("ok  " if ok else "BAD ", name, extra))
progs = {}
for tag, inc, ns in (("ink", "inkling2/ink_one_wp2.h", "ink_one_wp2"), ("ds4", "dsv41/ds4_one_wp2.hpp", "ds4_one_wp2")):
    c = T + "/t_" + tag + ".cpp"
    open(c, "w").write('#include "%s/%s"\nint main() { return %s::apply() ? 0 : 2; }\n' % (src, inc, ns))
    r = subprocess.run(["g++", "-std=c++17", "-O0", "-w", c, "-o", T + "/t_" + tag], capture_output=True, text=True)
    chk("g++ of the adapter %s (%s)" % (inc, tag), r.returncode == 0, r.stderr[-300:])
    progs[tag] = T + "/t_" + tag
SETS = (("ink", "adopted-set.inkling2.v17.env"), ("ink", "adopted-set.inkling2.v18.env"), ("ds4", "adopted-set.dsv41.v10.env"), ("ds4", "adopted-set.dsv41.v11.env"))
for tag, sf in SETS:
    env = {"PATH": os.environ.get("PATH", "")}
    for l in open("joblib/one/set-candidates/" + sf, encoding="utf-8").read().split("\n"):
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", l.strip())
        if m: env[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    prof = env.get("STRATA_ONE_PROFILE", "")
    chk("%s names a profile (%s)" % (sf, prof), prof != "")
    if not prof or not os.path.exists(progs[tag]): continue
    d = tempfile.mkdtemp(dir=T); env["STRATA_ONE_PROFILE"] = d + "/" + os.path.basename(prof); open(env["STRATA_ONE_PROFILE"], "w").write("")
    env.pop("STRATA_ONE_ALIAS", None)
    r = subprocess.run([progs[tag]], env=env, capture_output=True, text=True)
    line = [x for x in r.stderr.split("\n") if "[one-fault]" in x]
    chk("%s case N (no table): rc %d, fault line" % (sf, r.returncode), r.returncode == 2 and len(line) >= 1 and "STRATA_ONE_ALIAS" in line[0] and "cannot be read" in line[0],
        (line[0] if line else r.stderr[-200:]).replace(d, "<folder of the profile>")[:230])
    shutil.copy(AF, d + "/one-alias.txt")
    r = subprocess.run([progs[tag]], env=env, capture_output=True, text=True)
    line = [x for x in r.stderr.split("\n") if "[one-fault]" in x]
    chk("%s case T (table beside the profile): rc %d, %d fault lines" % (sf, r.returncode, len(line)), r.returncode == 0 and not line, (line[0][:230] if line else ""))
shutil.rmtree(T)
print("alias host test: %d checks, %d bad: %s" % (n, bad, "PASS" if bad == 0 else "FAIL"))
sys.exit(0 if bad == 0 else 1)
