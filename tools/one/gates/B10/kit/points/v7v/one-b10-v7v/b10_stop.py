#!/usr/bin/env python3
"""b10_stop.py - unit B10-K (5 Dec 2026): the stop rule of the bisect job (FABLE-RULING-REGR-5DEC.md section 25 item 4). ASD-STE100.
One source of the rule: the job script (b10_block.sh), the summary add (bisect_add.py) and the desk test (test_b10.py) all call this file.
usage:
  b10_stop.py n P ALPHA                 print the smallest n with (1 - P)^n <= ALPHA (the number of equal keys that makes a point CLEAN); P = 0.25 and ALPHA = 0.05 give 11
  b10_stop.py decide --max N KEY...     KEY = the answers key of leg 1, leg 2, ... (a word that is not 16 hex digits = no key). N = the cap of legs (n + 1).
Output (one line) and exit code of decide:
  CONTINUE m            exit 0   no second key yet, fewer than N legs
  MOVES i K1 Ki         exit 10  leg i is the first leg whose key differs from the key of leg 1 (the job stops)
  CLEAN m n             exit 11  N legs, all keys equal to the key of leg 1 (n = N - 1 equal keys)
  NOKEY i               exit 12  leg i has no key (the job stops: a fault, not a verdict)
The check order is: a leg with no key stops the rule first (also the first leg), then the first key that differs, then the cap."""
import math, re, sys


def min_n(p, alpha):
    """the smallest n with (1 - p)^n <= alpha"""
    n = 1
    while (1.0 - p) ** n > alpha:
        n += 1
    return n


def decide(keys, cap):
    """(word, exit code, text)"""
    for i, k in enumerate(keys, 1):
        if not re.fullmatch(r"[0-9a-f]{16}", k or ""):
            return "NOKEY", 12, "NOKEY %d" % i
        if i >= 2 and k != keys[0]:
            return "MOVES", 10, "MOVES %d %s %s" % (i, keys[0], k)
    if len(keys) >= cap:
        return "CLEAN", 11, "CLEAN %d %d" % (len(keys), len(keys) - 1)
    return "CONTINUE", 0, "CONTINUE %d" % len(keys)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == "n":
        print(min_n(float(a[1]), float(a[2]))); sys.exit(0)
    if len(a) >= 3 and a[0] == "decide" and a[1] == "--max":
        w, rc, t = decide(a[3:], int(a[2])); print(t); sys.exit(rc)
    sys.exit("usage: b10_stop.py n P ALPHA | b10_stop.py decide --max N KEY...")
