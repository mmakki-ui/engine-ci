#!/usr/bin/env python3
"""ink_ms_run.py DRIVER leg ... - run the multi-session driver (ink_ms.py) with a clean engine environment. ASD-STE100.
Fault (box, 30 Nov 19:56, job ink-dim-17-1): the N2/N4 leg gives INK_REPLAY_DIR, INK_ENVLOG_SECS and INK_READS to the driver by env.
The driver gives its whole env to the engine process (dict(os.environ, **senv)). The strict rule of the engine refuses an INK_* name that no engine
reader noted: exit 2 before READY.
Steps: 1. Import ink_replay from INK_REPLAY_DIR (it reads INK_READS, INK_ENVLOG_SECS at import; the driver reads INK_REPLAY_DIR at import).
       2. Remove the 3 names from os.environ. 3. Run the driver file as __main__ (its import of ink_replay finds the module in sys.modules).
The driver file and ink_replay.py stay as they are (the sha pins do not change). A name of the SET row is not touched: only these 3 names.
"""
import os, runpy, sys
DRIVER_ONLY = ("INK_REPLAY_DIR", "INK_ENVLOG_SECS", "INK_READS")
if len(sys.argv) < 2:
    sys.exit("usage: ink_ms_run.py DRIVER_FILE leg ...")
drv = sys.argv[1]
rd = os.environ.get("INK_REPLAY_DIR")
if rd:
    sys.path.insert(0, rd)
    import ink_replay  # noqa: F401  (the module keeps its READS, ENVLOG_S, REQ_TMO values)
for k in DRIVER_ONLY:
    os.environ.pop(k, None)
sys.argv = [drv] + sys.argv[2:]
runpy.run_path(drv, run_name="__main__")
