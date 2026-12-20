#!/usr/bin/env python3
"""e12_cmp.py RESULT.json [WIN1 WIN2] - K17: check E12 (FABLE-CONSOLIDATION-BUILD-PLAN.md section 1.4 row E12). ASD-STE100.
RESULT.json = the load result of dsv41_warm_once5.py with DS4_TRACE_T=1 (the e12 leg). It names the step log (key steps_csv) and, for each window,
the line range steps_lines [n0, n1] (lines of the log before and after the window). Default windows: coder-1 and coder-2 (the same 5 sealed requests two times).
The step log of version 2 has an 11th column: the token ids of the step, joined by ':' (ds4_main.cpp:439-454 of adfb420; ds4_trace_t.hpp:4, bit 1).
It joins the ids of each request in step order and compares window 1 with window 2 request by request (the request numbers are taken in order of first appearance).
Output: one line. "E12 repeat PASS ..." (exit 0), "E12 FIRST DIFF ..." (exit 1: request, token index, step, position, the two ids), "E12 NO DATA ..." (exit 2).
A step may hold more than one token (a verify step), so the comparison is on the joined ids and not on the step rows."""
import json, sys


def window_ids(path, n0, n1):
    """request ordinal -> list of (id, step line number, pos); needs the 11th column"""
    order, ids, ncol = [], {}, 0
    with open(path, errors="replace") as f:
        for no, ln in enumerate(f):
            if no < n0 or no >= n1 or ln.startswith("#") or not ln.strip():
                continue
            p = ln.rstrip("\n").split(",")
            ncol = max(ncol, len(p))
            if len(p) < 11:
                continue
            rq = p[1]
            if rq not in ids:
                ids[rq] = []; order.append(rq)
            for t in p[10].split(":"):
                if t.strip():
                    ids[rq].append((int(t), no, p[2]))
    return [ids[r] for r in order], ncol


def main(a):
    try:
        res = json.load(open(a[0]))
    except (OSError, ValueError) as e:
        print("E12 NO DATA: the result file %s cannot be read (%s)" % (a[0], e)); return 2
    w1n, w2n = (a[1], a[2]) if len(a) >= 3 else ("coder-1", "coder-2")
    path = res.get("steps_csv")
    ws = {w["name"]: w for w in res.get("windows", [])}
    if not path or w1n not in ws or w2n not in ws:
        print("E12 NO DATA: the result has no step log path or no window %s / %s (windows: %s)" % (w1n, w2n, sorted(ws))); return 2
    try:
        r1, c1 = window_ids(path, *ws[w1n]["steps_lines"])
        r2, c2 = window_ids(path, *ws[w2n]["steps_lines"])
    except (OSError, KeyError, TypeError, ValueError) as e:
        print("E12 NO DATA: the step log %s or the key steps_lines of %s / %s cannot be used (%s: %s)" % (path, w1n, w2n, type(e).__name__, e)); return 2
    if not r1 or not r2:
        print("E12 NO DATA: no token column in the step log %s (columns seen %s, %s; DS4_TRACE_T=1 gives 11)" % (path, c1, c2)); return 2
    if len(r1) != len(r2):
        print("E12 FIRST DIFF: %s has %d requests, %s has %d" % (w1n, len(r1), w2n, len(r2))); return 1
    for q, (x, y) in enumerate(zip(r1, r2)):
        for i in range(max(len(x), len(y))):
            if i >= len(x) or i >= len(y) or x[i][0] != y[i][0]:
                gx = x[i] if i < len(x) else None; gy = y[i] if i < len(y) else None
                print("E12 FIRST DIFF: request %d, token index %d: %s id %s (step line %s, pos %s) against %s id %s (step line %s, pos %s); lengths %d / %d" % (
                    q, i, w1n, gx and gx[0], gx and gx[1], gx and gx[2], w2n, gy and gy[0], gy and gy[1], gy and gy[2], len(x), len(y)))
                return 1
    print("E12 repeat PASS: %d requests, %d tokens in each window, every token id equal (%s against %s, step log %s)" % (len(r1), sum(len(x) for x in r1), w1n, w2n, path.split("/")[-1]))
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(2)
    sys.exit(main(sys.argv[1:]))
