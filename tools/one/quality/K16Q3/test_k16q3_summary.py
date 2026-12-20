#!/usr/bin/env python3
"""test_k16q3_summary.py (unit K16q3, 6 Dec 2026): desk test of the KLDS rows of k16q3_summary.py on FAKE result folders (no box, no card). ASD-STE100.
Cases: 1 PASS (qset < OLD at 8K, equal at 64K to 6 decimals), 2 ABOVE OLD (qset > OLD; the steps of the qb arms in the row; the verdict word ABOVE OLD; exit 0), 3 n differs (FAIL), 4 NO DATA (no qset line), 5 P0 identity wrong (VOID, NO DATA), 6 the KLDQ rows are still there.
usage (WSL): python3 -I test_k16q3_summary.py [KITDIR]      KITDIR default kit/one-g17q3-r1f. DRY=1: print the cases and run nothing."""
import os, re, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(HERE, "kit", "one-g17q3-r1f")
if os.environ.get("DRY") == "1":
    print("DRY: test_k16q3_summary.py would make fake result folders (k16-plan.tsv of the kit plan, qlegs/LABEL/leg.log with [kld-eval] lines) and run %s/k16q3_summary.py: PASS, ABOVE OLD, n differs, NO DATA, P0 wrong, the KLDQ rows" % KIT)
    sys.exit(0)
PLAN = ["qp0-8k|anchor|k16qold|8k|-|QP0|-"]
for pt in ("8k", "64k", "128k"):
    PLAN += ["qref-%s|other|k16qold|%s|REFOFF|Q%s|-" % (pt, pt, pt), "qold-%s|other|k16qold|%s|-|Q%s|-" % (pt, pt, pt), "qone-%s|other|k16one|%s|BASE|Q%s|-" % (pt, pt, pt), "qb-T7-%s|other|k16one|%s|BASE,T7|Q%s|B" % (pt, pt, pt),
             "qset-%s|other|k16one|%s|%s|Q%s|S" % (pt, pt, "-" if pt == "8k" else "QS" + pt.upper(), pt)]
    if pt == "8k":
        PLAN.append("qchk-8k|other|k16qold|8k|-|Q8k|-")
OLDKEY = [c[2] for c in (l.rstrip("\n").split("\t") for l in open(os.path.join(KIT, "ref-keys.tsv"))) if len(c) >= 7 and c[:2] == ["inkling2", "8K"] and c[5:7] == ["old", "rt8k"]][0]
RES = '[one-params] {"tp":"RESOLVE","family":"loop-moe","set":6}\n[one-params] {"tp":"SET","name":"STRATA_ONE_PROFILE","val":"/data/apps/inkling2/build/p/one-profile.txt"}\n[one-params] {"tp":"SET","name":"STRATA_ONE_PAIR","val":"/data/apps/inkling2/build/p/pair-msi-stealth16-a1vig-ink.txt"}\n'


def kl(n, k, t1=90.0, ppl=1.5):
    return "[kld-eval] n=%d | Mean KLD=%.6f | Top-1=%.2f%% | PPL=%.3f\n" % (n, k, t1, ppl)


def mk(vals, p0=OLDKEY, n=None):
    """vals: label -> (n, kld) or None"""
    d = tempfile.mkdtemp(prefix="k16q3t.", dir=os.environ.get("TMPDIR"))
    open(os.path.join(d, "k16-plan.tsv"), "w").write("\n".join(PLAN) + "\n")
    for ln in PLAN:
        lab = ln.split("|")[0]; os.makedirs(os.path.join(d, "qlegs", lab)); t = ""
        if lab == "qp0-8k":
            t = "rt8k: PASS | 1 request | answers %s | read 1 tok in 1 ms (1.0 tok/s) | write 1 tok, 1.0 ms a token | task 1.0 ms\n" % p0
        elif lab.startswith(("qone-", "qb-", "qset-")):
            t = RES
        v = vals.get(lab)
        if v:
            t += kl(*v)
        open(os.path.join(os.path.join(d, "qlegs", lab), "leg.log"), "w").write(t)
    return d


def run(d, extra=()):
    p = subprocess.run([sys.executable, "-I", os.path.join(KIT, "k16q3_summary.py"), d] + list(extra), capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def base():
    v = {}
    for pt, n in (("8k", 8000), ("64k", 1999), ("128k", 2032)):
        v["qold-" + pt] = (n, 0.002000); v["qone-" + pt] = (n, 0.001500); v["qb-T7-" + pt] = (n, 0.001700); v["qset-" + pt] = (n, 0.001900)
    v["qchk-8k"] = (8000, 0.002000)
    return v


fails = 0


def want(name, cond, out=""):
    global fails
    print(("OK   " if cond else "FAIL ") + name)
    if not cond:
        fails += 1; print("\n".join(l for l in out.split("\n") if "KLD" in l or "P0" in l or "CHK" in l)[-2500:])


def row(out, key):
    m = re.search(r"^ROW %s: .*$" % re.escape(key), out, re.M)
    return m.group(0) if m else ""


v = base(); v["qset-64k"] = (1999, 0.002000)      # equal to OLD at 6 decimals = PASS
rc, out = run(mk(v))
want("case 1: KLDS 8k PASS (qset 0.001900 < OLD 0.002000)", row(out, "KLDS 8k").startswith("ROW KLDS 8k: PASS"), out)
want("case 1: KLDS 64k PASS (equal to 6 decimals)", row(out, "KLDS 64k").startswith("ROW KLDS 64k: PASS"), out)
want("case 1: KLDS 128k PASS, verdict PASS, rc 0", row(out, "KLDS 128k").startswith("ROW KLDS 128k: PASS") and "K16Q VERDICT: PASS" in out and rc == 0, out)
want("case 1: the KLDQ rows are still printed (3 rows PASS)", all(row(out, "KLDQ " + p).startswith("ROW KLDQ %s: PASS" % p) for p in ("8k", "64k", "128k")), out)
v = base(); v["qset-64k"] = (1999, 0.002600)
rc, out = run(mk(v)); r = row(out, "KLDS 64k")
want("case 2: KLDS 64k ABOVE OLD (qset 0.002600 > OLD 0.002000)", r.startswith("ROW KLDS 64k: ABOVE OLD") and "0.002600" in r and "0.002000" in r and "1.300 times" in r, out)
want("case 2: the row has the step of each qb arm (qb-T7-64k step +0.000200)", "qb-T7-64k step +0.000200" in r, out)
want("case 2: not PASS, not FAIL in the row; verdict ABOVE OLD; rc 0; the other points PASS", "PASS" not in r.split("|")[0] and "FAIL" not in r.split("|")[0] and "K16Q VERDICT: ABOVE OLD" in out and "1 ABOVE OLD rows" in out and rc == 0 and row(out, "KLDS 8k").startswith("ROW KLDS 8k: PASS"), out)
v = base(); v["qset-128k"] = (2000, 0.001000)
rc, out = run(mk(v)); r = row(out, "KLDS 128k")
want("case 3: n differs = FAIL row, verdict FAIL, rc 1 (the values do not compare)", r.startswith("ROW KLDS 128k: FAIL") and "n differs" in r and "K16Q VERDICT: FAIL" in out and rc == 1, out)
v = base(); del v["qset-8k"]
rc, out = run(mk(v))
want("case 4: no qset line = NO DATA (never PASS), rc 4", row(out, "KLDS 8k").startswith("ROW KLDS 8k: NO DATA") and "K16Q VERDICT: NO DATA" in out and rc == 4, out)
rc, out = run(mk(base(), p0="0123456789abcdef"))
want("case 5: P0 identity wrong = every KLDS row NO DATA (VOID)", all(row(out, "KLDS " + p).startswith("ROW KLDS %s: NO DATA | VOID" % p) for p in ("8k", "64k", "128k")) and "PASS | the set with every class B row" not in out, out)
v = base(); v["qchk-8k"] = (8000, 0.009000)
rc, out = run(mk(v))
want("case 6: chunk check wrong = KLDS 64k and 128k NO DATA (VOID), KLDS 8k not voided", row(out, "KLDS 64k").startswith("ROW KLDS 64k: NO DATA | VOID") and row(out, "KLDS 128k").startswith("ROW KLDS 128k: NO DATA | VOID") and row(out, "KLDS 8k").startswith("ROW KLDS 8k: PASS"), out)
v = base(); v["qset-8k"] = (8000, 0.003000); v["qone-8k"] = None
rc, out = run(mk(v)); r = row(out, "KLDS 8k")
want("case 7: ABOVE OLD with no ONE-BASE value: the step text says so", r.startswith("ROW KLDS 8k: ABOVE OLD") and "no ONE-BASE value" in r, out)

# DeepSeek class B (KL) cases (unit U-QUAL-KITS: --family deepseek, key 1a5ee31d7e64f73f from ref-keys.tsv:14, flat-moe, pair-msi-stealth16-a1vig-ds.txt)
DSKEY = [c[2] for c in (l.rstrip("\n").split("\t") for l in open(os.path.join(KIT, "ref-keys.tsv"))) if len(c) >= 7 and c[:2] == ["deepseek", "plain-step"]][0]
DSRES = '[one-params] {"tp":"RESOLVE","family":"flat-moe","set":3}\n[one-params] {"tp":"SET","name":"STRATA_ONE_PROFILE","val":"/data/apps/dsv41/build/p/one-profile.txt"}\n[one-params] {"tp":"SET","name":"STRATA_ONE_PAIR","val":"/data/apps/dsv41/build/p/pair-msi-stealth16-a1vig-ds.txt"}\n'
def mk_ds(vals, p0=DSKEY):
    d = mk(vals, p0=p0)
    for ln in PLAN:
        lab = ln.split("|")[0]
        if lab.startswith(("qone-", "qb-", "qset-")):
            p = os.path.join(d, "qlegs", lab, "leg.log")
            t = open(p).read().replace(RES, DSRES)
            open(p, "w").write(t)
    return d
rc, out = run(mk_ds(base()), ("--family", "deepseek"))
want("case 8 (ds): DeepSeek class B KLDS PASS with flat-moe & key 1a5ee31d7e64f73f", row(out, "P0 8k").startswith("ROW P0 8k: PASS") and row(out, "RESOLVE qone-8k").startswith("ROW RESOLVE qone-8k: PASS") and "K16Q VERDICT: PASS" in out and rc == 0, out)
rc, out = run(mk_ds(base(), p0="0000000000000000"), ("--family", "deepseek"))
want("case 9 (ds): DeepSeek P0 key mismatch FAIL and KLDS VOID", row(out, "P0 8k").startswith("ROW P0 8k: FAIL") and row(out, "KLDS 8k").startswith("ROW KLDS 8k: NO DATA | VOID") and rc == 1, out)

print("test_k16q3_summary.py: %d failed" % fails); sys.exit(1 if fails else 0)
