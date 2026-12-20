#!/usr/bin/env python3
"""set_check.py LABEL SETFILE SIDE [--multi] [--pkg PKG] [--applied FILE.json] - SET CHECK of one load (ASD-STE100).
It reads the switches of the set file (every DS4_*, STRATA_* and INK_* line (ink-fin7d-128k-1: INK_ added); with --multi also the items of the MULTI_SESSION line).
It compares them with the side string (comma list NAME=V) or, with --applied, with the key env_applied of a load result file.
The harness item REPLAY_PROF=off is allowed in the side. With --pkg it also checks the PKG line of the file against PKG.
It prints one SET CHECK line. It exits 0 when the diff is empty, and 1 when it is not."""
import json, re, sys
a = sys.argv[1:]
label, setf, side = a[0], a[1], a[2]
multi = "--multi" in a
pkg = a[a.index("--pkg") + 1] if "--pkg" in a else None
appf = a[a.index("--applied") + 1] if "--applied" in a else None
ALLOW = {"REPLAY_PROF": "off"}
exp, filepkg = {}, None
for ln in open(setf, errors="replace").read().replace("\r", "").split("\n"):
    ln = ln.strip()
    if not ln or ln.startswith("#"):
        continue
    k, eq, v = ln.partition("=")
    if not eq:
        continue
    if re.fullmatch(r"(DS4|STRATA|INK)_[A-Z0-9_]+", k):
        exp[k] = v
    elif k == "PKG":
        filepkg = v
    elif k == "MULTI_SESSION" and multi:
        for it in v.split(","):
            kk, e2, vv = it.partition("=")
            if e2:
                exp[kk.strip()] = vv.strip()
if appf:
    act = json.load(open(appf)).get("env_applied") or {}
    src = "applied env of " + appf.split("/")[-1]
else:
    act = {}
    for it in side.split(","):
        it = it.strip()
        if it and it != "-":
            k, _, v = it.partition("=")
            act[k] = v
    src = "side"
for k, v in ALLOW.items():
    if act.get(k) == v:
        act.pop(k)
miss = sorted(k for k in exp if k not in act)
extra = sorted(k for k in act if k not in exp)
chg = sorted("%s: file %s, %s %s" % (k, exp[k], src, act[k]) for k in exp if k in act and exp[k] != act[k])
pk = ""
if pkg is not None and filepkg != pkg:
    pk = " PKG mismatch: file %s, load %s" % (filepkg, pkg)
ok = not (miss or extra or chg or pk)
print("SET CHECK %s: %s [%d switches of %s vs %s]%s%s%s%s" % (
    label, "diff empty" if ok else "DIFF", len(exp), setf.split("/")[-1], src,
    " missing=%s" % miss if miss else "", " extra=%s" % extra if extra else "", " changed=%s" % chg if chg else "", pk))
sys.exit(0 if ok else 1)
