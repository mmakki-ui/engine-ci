#!/usr/bin/env python3
"""test_launcher_dsp.py - DSP item 5b desk test of greedy_identity_q5_dsp.py: a FAKE `strata launch` that prints a fault line and exits 2 (the r0 case). Run in WSL/bash: python3 -I -B test_launcher_dsp.py
Checks: leg() returns error "did not answer", launch_rc 2, launch_out file exists with the fault line, launch_tail holds it. No box, no engine, no card. DRY=1: print the plan and stop. ASD-STE100."""
import os, sys, tempfile, stat
if os.environ.get("DRY") == "1":
    print("DRY: fake strata (exit 2 + fault line), patched up()/card()/sleep, leg('r0'); no output = FAIL"); sys.exit(0)
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import greedy_identity_q5_dsp as g
t = tempfile.mkdtemp()
fake = os.path.join(t, "strata"); open(fake, "w").write('#!/bin/bash\necho "[one-fault] STRATA_ONE_DRAFTER: STRATA_ONE_DRAFTER=lookup conflicts with DS4_CTXDRAFT=0 (fake)" >&2\nexit 2\n'); os.chmod(fake, 0o755)
g.ST = fake; g.DIR = t; g.RES = t; g.FROZEN0 = os.path.join(t, "f0"); g.FROZEN = os.path.join(t, "f1"); g.LOG = os.path.join(t, "no.log")
open(g.FROZEN0, "w").write("x")
g.up = lambda: None; g.card = lambda: ""; g.time.sleep = lambda s: None
o = g.leg("r0", "folder-x", {"DS4_CTXDRAFT": "0"})
ok = o.get("error") == "did not answer" and o.get("launch_rc") == 2 and os.path.isfile(o["launch_out"]) and "one-fault" in open(o["launch_out"]).read() and "one-fault" in o.get("launch_tail", "")
print("leg result: error=%r launch_rc=%r launch_out=%s tail=%r" % (o.get("error"), o.get("launch_rc"), os.path.basename(o["launch_out"]), o.get("launch_tail", "")[:100]))
print("LAUNCHER TEST:", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
