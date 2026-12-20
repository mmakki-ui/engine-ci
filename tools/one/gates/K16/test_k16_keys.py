#!/usr/bin/env python3
"""test_k16_keys.py - fixture test of the 4 key checks of k16_summary.py (ruling (c), step 16 text). Run: python3 -I test_k16_keys.py (WSL). ASD-STE100.
It builds a result folder in a temp dir, runs the scorer, and checks the KEY rows. Exit 0: all cases as expected. Exit 1: a case differs."""
import os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
SUM = os.path.join(HERE, "one-k16", "k16_summary.py"); REC = os.path.join(HERE, "one-k16", "k16-records.json"); RK = os.path.join(HERE, "ref-keys.tsv")
LINE = "x: PASS | read 19674 tok in 3950.4 ms (4980.3 tok/s) | write 1261 tok, 6.293 ms a token, step 32.1 ms x 5.1 tok | task 11885.3 ms, fixed 13716.4 ms | answers %s | reuse model misses 0 | stop quit"
OLD8, ONE8, ONE64C = "97f08fed1e1079f7", "6653c752d86e58de", "328afd1c8624a46a"


def run(legs, over=None):
    """legs: list of (label, kind, role, pt, slots, grp, cls, key). Returns (rc, text)."""
    d = tempfile.mkdtemp()
    open(os.path.join(d, "k16-plan.tsv"), "w").write("\n".join("|".join(l[:7]) for l in legs) + "\n")
    for l in legs:
        k = (over or {}).get(l[0], l[7])
        os.makedirs(os.path.join(d, "legs", l[0]))
        open(os.path.join(d, "legs", l[0], "leg.log"), "w").write(LINE % k + "\n")
    p = subprocess.run([sys.executable, "-I", SUM, d, "--records", REC, "--refkeys", RK], capture_output=True, text=True)
    return p.returncode, p.stdout


BASE = [("cpu-64k-B1", "lever", "k16one", "cut8", "CPU", "CPU", "A", ONE64C), ("cpu-64k-B2", "lever", "k16one", "cut8", "CPU", "CPU", "A", ONE64C),
        ("cpu-64k-B3", "lever", "k16one", "cut8", "CPU", "CPU", "A", ONE64C), ("cpu-64k-B4", "lever", "k16one", "cut8", "CPU", "CPU", "A", ONE64C),
        ("n4-A1", "anchor", "ref", "n4", "-", "P", "-", "65d1e3ca249c9bf8"), ("n4-B1", "lever", "k16one", "n4", "-", "P", "A", "4444444444444444"),
        ("8k-A1", "anchor", "ref", "8k", "-", "P", "-", OLD8), ("8k-B1", "lever", "k16one", "8k", "-", "P", "A", ONE8),
        ("n2-A1", "anchor", "ref", "n2", "-", "P", "-", "37003f5106f0578a"), ("n2-B1", "lever", "k16one", "n2", "-", "P", "A", "1111111111111111"),
        ("128k-A1", "anchor", "ref", "128k", "-", "P", "-", "516c4c3f7d38fa1a"), ("128k-B1", "lever", "k16one", "128k", "-", "P", "A", "2222222222222222"), ("128k-B2", "lever", "k16one", "128k", "-", "P", "A", "2222222222222222"),
        ("plain-8k", "lever", "k16plain", "8k", "-", "PL", "A", ONE8), ("plain-n2", "lever", "k16plain", "n2", "-", "PL", "A", "1111111111111111"),
        ("t6-128k-B1", "lever", "k16one", "128k", "T6", "T6", "B", "3333333333333333"), ("t6-128k-B2", "lever", "k16one", "128k", "T6", "T6", "B", "3333333333333333")]
CASES = [("clean data: no FAIL row, the 4 checks give rows", {}, 0, ["ROW KEY1 8k-A1: PASS", "ROW KEY1 n4-A1: PASS", "ROW KEY2 8k-B1: PASS", "ROW KEY2 cpu-64k-B1: PASS", "ROW KEY2 n2-B1: PASS | key 1111111111111111 is the key of the first leg",
                                                                  "ROW KEY2 128k-B2: PASS", "ROW KEY3 plain-8k: PASS", "ROW KEY3 plain-n2: PASS", "ROW KEY4 t6-128k-B1 t6-128k-B2: PASS"]),
         ("check 1: an old leg with a wrong key", {"8k-A1": "aaaaaaaaaaaaaaaa"}, 1, ["ROW KEY1 8k-A1: FAIL"]),
         ("check 2: the one 8K leg has the OLD key (a one key is not compared with an old key)", {"8k-B1": OLD8}, 1, ["ROW KEY2 8k-B1: FAIL"]),
         ("check 2: forced-cpu keys repeat but differ from the 64K reference", {"cpu-64k-B1": "bbbbbbbbbbbbbbbb", "cpu-64k-B2": "bbbbbbbbbbbbbbbb"}, 1, ["ROW KEY2 cpu-64k-B1: FAIL", "ROW KEY2 cpu-64k-B2: FAIL"]),
         ("check 2: forced-cpu leg B4 differs from the reference (4 legs, step 14 text)", {"cpu-64k-B4": "bbbbbbbbbbbbbbbb"}, 1, ["ROW KEY2 cpu-64k-B4: FAIL"]),
         ("check 1: an old N4 leg with a wrong key fails against ink-confirm-set16-2", {"n4-A1": "ffffffffffffffff"}, 1, ["ROW KEY1 n4-A1: FAIL"]),
         ("check 2: a later leg of a dimension with no reference differs from its first leg", {"128k-B2": "cccccccccccccccc"}, 1, ["ROW KEY2 128k-B2: FAIL"]),
         ("check 3: plain key differs from the lane key", {"plain-n2": "dddddddddddddddd"}, 1, ["ROW KEY3 plain-n2: FAIL"]),
         ("check 4: the class B key does not repeat", {"t6-128k-B2": "eeeeeeeeeeeeeeee"}, 1, ["ROW KEY4 t6-128k-B1 t6-128k-B2: FAIL"])]
bad = 0
for name, over, rc_exp, want in CASES:
    rc, out = run(BASE, over)
    miss = [w for w in want if w not in out]
    ok = (rc == rc_exp) and not miss
    print("%s: %s (rc %d, expected %d)%s" % ("OK  " if ok else "FAIL", name, rc, rc_exp, (" missing: %s" % miss) if miss else ""))
    bad += 0 if ok else 1
    if not ok:
        print(out)

# ---- key_not_old guard: when ref-keys.tsv has no N4 row, k16-records.json key_not_old prevents comparing against a one-build key
d_no_n4 = tempfile.mkdtemp()
rk_no_n4 = os.path.join(d_no_n4, "rk.tsv")
open(rk_no_n4, "w").write("".join(l for l in open(RK) if not l.startswith("inkling2\tN4\t")))
open(os.path.join(d_no_n4, "k16-plan.tsv"), "w").write("\n".join("|".join(l[:7]) for l in BASE) + "\n")
for l in BASE:
    os.makedirs(os.path.join(d_no_n4, "legs", l[0]))
    open(os.path.join(d_no_n4, "legs", l[0], "leg.log"), "w").write(LINE % ("ffffffffffffffff" if l[0] == "n4-A1" else l[7]) + "\n")
p_no_n4 = subprocess.run([sys.executable, "-I", SUM, d_no_n4, "--records", REC, "--refkeys", rk_no_n4], capture_output=True, text=True)
ok = p_no_n4.returncode == 0 and "ROW KEY1 n4-A1: REPORT" in p_no_n4.stdout
print("%s: check 1 key_not_old guard: absent ref-keys.tsv N4 row gives REPORT, not FAIL (rc %d)" % ("OK  " if ok else "FAIL", p_no_n4.returncode)); bad += 0 if ok else 1

# ---- k16q_summary.py: the verdict form of ruling (c) QUALITY TEST + K16q2 (P0 identity, chunk check, 64K and 128K arms)
QS = os.path.join(HERE, "one-k16", "k16q_summary.py")
P0KEY = [l.split("\t")[2] for l in open(RK) if l.startswith("inkling2\t8K\t") and l.split("\t")[5] == "old"][0]      # the old 8K key of ref-keys.tsv (the one the summary reads)


def runq(klds, classb=True, big=True, p0=P0KEY, chk=0.010, sub="qlegs", ns=None, fam="loop-moe", pathok=True):
    """klds: label -> Mean KLD of a kld-eval leg. p0: the answers key of the leg qp0-8k (None = no log). chk: Mean KLD of qchk-8k (None = no log). big: 64K and 128K arms in the plan. ns: label -> n of the kld line (default 7999)."""
    d = tempfile.mkdtemp()
    plan = ["qp0-8k|anchor|k16qold|8k|-|QP0|-", "qref-8k|other|k16qold|8k|REFOFF|Q8k|-", "qold-8k|other|k16qold|8k|-|Q8k|-", "qone-8k|other|k16one|8k|BASE|Q8k|-"] + (["qb-T6-8k|other|k16one|8k|BASE,T6|Q8k|B"] if classb else []) + ["qchk-8k|other|k16qold|8k|-|Q8k|-"]
    if big:
        for pt in ("64k", "128k"):
            plan += ["qref-%s|other|k16qold|%s|REFOFF|Q%s|-" % (pt, pt, pt), "qold-%s|other|k16qold|%s|-|Q%s|-" % (pt, pt, pt), "qone-%s|other|k16one|%s|BASE|Q%s|-" % (pt, pt, pt)] + (["qb-T6-%s|other|k16one|%s|BASE,T6|Q%s|B" % (pt, pt, pt)] if classb else [])
    open(os.path.join(d, "k16-plan.tsv"), "w").write("\n".join(plan) + "\n")
    allk = dict(klds)
    if chk is not None:
        allk["qchk-8k"] = chk
    for lab, v in allk.items():
        os.makedirs(os.path.join(d, sub, lab))
        pre = ""
        if lab.startswith(("qone-", "qb-")) and fam is not None:      # REGR ruling section 21 item 2: the one-build legs print the RESOLVE line and the SET lines of the package files
            pk = "/data/apps/inkling2/build/ink-one-y-t/" if pathok else "/data/apps/inkling2/pc/"
            pre = '[one-params] {"v":1,"tp":"SET","name":"STRATA_ONE_PROFILE","val":"%sone-profile.txt","tier":1}\n[one-params] {"v":1,"tp":"SET","name":"STRATA_ONE_PAIR","val":"%spair-msi-stealth16-a1vig-ink.txt","tier":1}\n[one-params] {"v":1,"tp":"RESOLVE","engine":"ink","family":"%s","pc":"x"}\n' % (pk, pk, fam)
        open(os.path.join(d, sub, lab, "leg.log"), "w").write(pre + "[dump-ref] wrote x\n[kld-eval] n=%d | Mean KLD=%.6f | Top-1=90.00%% | PPL=5.000\n" % ((ns or {}).get(lab, 7999), v))
    if p0 is not None:
        os.makedirs(os.path.join(d, "legs", "qp0-8k"))
        open(os.path.join(d, "legs", "qp0-8k", "leg.log"), "w").write("ink-rt8k: PASS | read 1.0 tok/s | answers %s | x\n" % p0)
    p = subprocess.run([sys.executable, "-I", QS, d], capture_output=True, text=True)
    return p.returncode, p.stdout, d


G8 = {"qold-8k": 0.010, "qone-8k": 0.009}
G3 = dict(G8, **{"qold-64k": 0.020, "qone-64k": 0.019, "qold-128k": 0.030, "qone-128k": 0.029})
QC = [("quality: 3 points PASS + P0 PASS + chunk check PASS = PASS (rc 0)", dict(G3), dict(), 0, ["ROW P0 8k: PASS", "ROW CHK 8k: PASS", "ROW KLDQ 8k: PASS", "ROW KLDQ 64k: PASS", "ROW KLDQ 128k: PASS", "K16Q VERDICT: PASS"]),
      ("quality: larger, difference smaller than the class B step = PASS (8K)", dict(G3, **{"qone-8k": 0.0104, "qb-T6-8k": 0.012}), dict(), 0, ["is smaller than the KLD step", "K16Q VERDICT: PASS"]),
      ("quality: larger, difference not smaller than the class B step = FAIL", dict(G3, **{"qone-8k": 0.0115, "qb-T6-8k": 0.012}), dict(), 1, ["ROW KLDQ 8k: FAIL", "K16Q VERDICT: FAIL"]),
      ("quality: larger and no class B arm = FAIL (both numbers in the row)", dict(G3, **{"qone-8k": 0.011}), dict(classb=False), 1, ["no class B arm with a result", "K16Q VERDICT: FAIL"]),
      ("quality: no kld line at all = NO DATA (exit 4), never PASS", {}, dict(chk=None, p0=None), 4, ["ROW P0 8k: NO DATA", "ROW CHK 8k: NO DATA", "K16Q VERDICT: NO DATA"]),
      ("quality: 8K PASS + 64K and 128K legs not run = NO DATA (exit 4), never PASS", dict(G8), dict(), 4, ["ROW KLDQ 8k: PASS", "ROW KLDQ 64k: NO DATA", "ROW KLDQ 128k: NO DATA", "K16Q VERDICT: NO DATA"]),
      ("quality: P0 key differs = FAIL (rc 1), the OLD arm is VOID: no point row PASS", dict(G3), dict(p0="0123456789abcdef"), 1, ["ROW P0 8k: FAIL", "the OLD arm is VOID", "ROW KLDQ 8k: NO DATA | VOID", "K16Q VERDICT: FAIL"]),
      ("quality: P0 leg has no key = NO DATA (rc 4), no point row PASS", dict(G3), dict(p0=None), 4, ["ROW P0 8k: NO DATA", "ROW KLDQ 64k: NO DATA | VOID", "K16Q VERDICT: NO DATA"]),
      ("quality: chunk check differs by 3e-6 = FAIL, 64K and 128K VOID, 8K still scored", dict(G3), dict(chk=0.010003), 1, ["ROW CHK 8k: FAIL", "ROW KLDQ 8k: PASS", "ROW KLDQ 64k: NO DATA | VOID", "ROW KLDQ 128k: NO DATA | VOID", "K16Q VERDICT: FAIL"]),
      ("quality: first one-build leg family unknown = FAIL (REGR 21 item 2)", dict(G3), dict(fam="unknown"), 1, ["ROW RESOLVE qone-8k: FAIL | family unknown", "K16Q VERDICT: FAIL"]),
      ("quality: one-build leg with no RESOLVE line = NO DATA (the hub did not run)", dict(G3), dict(fam=None), 4, ["ROW RESOLVE qone-8k: NO DATA", "K16Q VERDICT: NO DATA"]),
      ("quality: one-build leg reads the box pc profile = ARMPATH FAIL", dict(G3), dict(pathok=False), 1, ["ROW ARMPATH qone-8k: FAIL", "K16Q VERDICT: FAIL"]),
      ("quality: chunk check differs by 1e-6 = PASS (the line prints 6 decimals)", dict(G3), dict(chk=0.010001), 0, ["ROW CHK 8k: PASS", "K16Q VERDICT: PASS"]),
      ("quality: chunk check has no kld line = NO DATA (rc 4), 64K and 128K VOID", dict(G3), dict(chk=None), 4, ["ROW CHK 8k: NO DATA", "ROW KLDQ 64k: NO DATA | VOID", "K16Q VERDICT: NO DATA"]),
      ("quality: chunk check scored another number of rows = FAIL", dict(G3), dict(ns={"qchk-8k": 7000}), 1, ["ROW CHK 8k: FAIL", "not the same rows"]),
      ("quality: OLD and ONE-BASE scored other row counts at 64K = FAIL", dict(G3), dict(ns={"qone-64k": 1999, "qold-64k": 2000}), 1, ["ROW KLDQ 64k: FAIL", "not the same rows"])]
for name, k, kw, rc_exp, want in QC:
    rc, out, qdir = runq(k, **kw)
    miss = [w for w in want if w not in out]
    forbid = (rc_exp != 0 and "K16Q VERDICT: PASS" in out) or (rc_exp == 4 and "K16Q VERDICT: FAIL" in out)
    ok = rc == rc_exp and not miss and not forbid
    print("%s: %s (rc %d, expected %d)" % ("OK  " if ok else "FAIL", name, rc, rc_exp))
    bad += 0 if ok else 1
    if not ok:
        print(out)

# ---- review fixes of K16q2: the in-job chunk-check stop (--chk), the tolerance rule of lev_cfg (environment wins; off = empty), and one source for the package name
for name, k, kw, rc_exp, want in [("--chk: chunk check PASS = rc 0", dict(G3), dict(), 0, ["ROW CHK 8k: PASS"]), ("--chk: chunk check FAIL = rc 1 (the job stops)", dict(G3), dict(chk=0.010003), 1, ["ROW CHK 8k: FAIL"]),
                                  ("--chk: chunk check no kld line = rc 1 (the job stops)", dict(G3), dict(chk=None), 1, ["ROW CHK 8k: NO DATA"])]:
    _, _, qd = runq(k, **kw)
    pc = subprocess.run([sys.executable, "-I", QS, "--chk", qd], capture_output=True, text=True)
    ok = pc.returncode == rc_exp and all(w in pc.stdout for w in want) and "VERDICT" not in pc.stdout and pc.stdout.count(chr(10)) == 1
    print("%s: k16q_summary.py %s (rc %d)" % ("OK  " if ok else "FAIL", name, pc.returncode)); bad += 0 if ok else 1
_, _, qd = runq(dict(G3), chk=0.010003)
for ev, rc_exp, want in [({"K16Q_CHK_TOL": "0.00001"}, 0, "ROW CHK 8k: PASS"), ({"K16Q_CHK_TOL": "off"}, 1, "ROW CHK 8k: NO DATA")]:
    pe = subprocess.run([sys.executable, "-I", QS, "--chk", qd], capture_output=True, text=True, env=dict(os.environ, **ev))
    ok = pe.returncode == rc_exp and want in pe.stdout
    print("%s: K16Q_CHK_TOL=%s in the environment: the summary uses it as lev_cfg does (rc %d)" % ("OK  " if ok else "FAIL", ev["K16Q_CHK_TOL"], pe.returncode)); bad += 0 if ok else 1
def _pkg(path, pat):
    import re as _re
    for l in open(path, errors="replace"):
        m = _re.match(pat, l)
        if m:
            return m.group(1).strip()
    return None
q2d = os.path.join(HERE, "..", "Q2", "q2.data")
if os.path.isfile(q2d):
    a, b = _pkg(q2d, r"^K16Q_OLD_PKG=(.*)$"), _pkg(os.path.join(HERE, "one-k16", "levers.ink.env"), r"^K16Q_OLD_PKG=(.*)$")
    ok = bool(a) and a == b
    print("%s: K16Q_OLD_PKG in x5/Q2/q2.data [%s] equals levers.ink.env [%s]" % ("OK  " if ok else "FAIL", a, b)); bad += 0 if ok else 1
else:
    print("SKIP: no x5/Q2/q2.data beside this folder (K16Q_OLD_PKG sync not tested)")

# ---- score.py on a simulated k16q folder (8K ran in qlegs/, the 64K and 128K arms NO DATA in rows.tsv): JOB VERDICT: NO DATA exit 4, never PASS or NO VERDICT
SCORE = os.path.join(HERE, "boxjoblib", "lib", "score.py")
_, _, qdir = runq(dict(G8), sub="qlegs", p0=None)      # the P0 leg is a full replay leg (the gate form of ink_replay.py, with an end record): not simulated here; its key check is tested above
open(os.path.join(qdir, "mode.json"), "w").write('{"mode":"one-ink","kinds":{"qp0-8k":"anchor","qchk-8k":"other","qref-8k":"other","qold-8k":"other","qone-8k":"other","qold-64k":"other","qone-64k":"other","qold-128k":"other","qone-128k":"other"},"groups":[]}\n')
open(os.path.join(qdir, "fans.txt"), "w").write("cooler_boost=on\n")
open(os.path.join(qdir, "legs.tsv"), "w").write("# label\tstart_epoch\tend_epoch\tseconds\trc\tkind\nqp0-8k\t0\t1\t1.0\t0\tanchor\nqref-8k\t1\t2\t1.0\t0\tother\nqold-8k\t2\t3\t1.0\t0\tother\nqone-8k\t3\t4\t1.0\t0\tother\nqchk-8k\t4\t5\t1.0\t0\tother\n")
open(os.path.join(qdir, "engine-stops.txt"), "w").write("")
open(os.path.join(qdir, "rows.tsv"), "w").write(
    "# name\tclass\tword\ttext\n"
    "k16 qold-64k\tnodata\tNO DATA\tthe binary has no word --kld-chunk: no leg, no card time\n"
    "k16 qone-64k\tnodata\tNO DATA\tthe binary has no word --kld-chunk: no leg, no card time\n"
    "k16 qold-128k\tnodata\tNO DATA\tthe binary has no word --kld-chunk: no leg, no card time\n"
    "k16 qone-128k\tnodata\tNO DATA\tthe binary has no word --kld-chunk: no leg, no card time\n"
    "k16 summary\tnodata\tNO DATA\tk16q_summary.py rc 4: NO DATA on unrun point(s), 0 FAIL rows\n")
ps = subprocess.run([sys.executable, "-I", SCORE, qdir, "--verdict"], capture_output=True, text=True)
ok = (ps.returncode == 4 and "JOB VERDICT: NO DATA" in ps.stdout and "JOB VERDICT: PASS" not in ps.stdout
      and "ROW job k16 qold-64k: NO DATA" in ps.stdout and "ROW job k16 qold-128k: NO DATA" in ps.stdout)
ok = ok and "fault" not in ps.stdout.lower().replace("no fault", "") and "ROW job qp0" not in ps.stdout      # review 2 finding 6: P0 leg present as kind anchor, groups []: no fault row, no row of its own
print("%s: score.py on k16q (P0 anchor leg present, groups []; 8K PASS + 64K/128K no leg) prints NO DATA exit 4, not PASS, no fault row (rc %d)" % ("OK  " if ok else "FAIL", ps.returncode)); bad += 0 if ok else 1
if not ok:
    print(ps.stdout, ps.stderr)
# ---- a bad ref-keys.tsv row exits 2 (no guess), and the DeepSeek key of K17 equals the ref-keys.tsv row (one reference, two readers: review MINOR)
d = tempfile.mkdtemp()
bad_rk = os.path.join(d, "bad.tsv")
open(bad_rk, "w").write("inkling2\t8K\tnothex\tjob\tleg\tone\trt8k\n")
p = subprocess.run([sys.executable, "-I", SUM, d, "--records", REC, "--refkeys", bad_rk], capture_output=True, text=True)
ok = p.returncode == 2
print("%s: a bad ref-keys.tsv row exits 2 (rc %d)" % ("OK  " if ok else "FAIL", p.returncode)); bad += 0 if ok else 1
dsk = [l.split("\t")[2] for l in open(RK) if l.startswith("deepseek\t")]
for f in ("ds_k17_gate.sh", "ds_k17_key.sh"):
    fp = os.path.join(HERE, "..", "K17", f)
    txt = open(fp).read() if os.path.exists(fp) else ""
    ok = bool(dsk) and dsk[0] in txt
    print("%s: K17 %s holds the ref-keys.tsv DeepSeek key" % ("OK  " if ok else "FAIL", f)); bad += 0 if ok else 1
# ---- ruling (c): mode.json of k16gate never puts an old-binary (-A1/-A2) leg and a one-build (-B1/-B2) leg in one identity group
gs = os.path.join(HERE, "dry-summary-k16gate.txt")
if os.path.isfile(gs):
    import json as _j
    mj = _j.loads([l for l in open(gs) if l.startswith('{"mode":')][-1])
    mixed = [g for g in (mj.get("groups") or []) if any("-A" in x for x in g["labels"]) and any("-B" in x for x in g["labels"])]
    ok = not mixed
    print("%s: k16gate mode.json has no old-vs-one identity group (%d groups)" % ("OK  " if ok else "FAIL", len(mj.get("groups") or []))); bad += 0 if ok else 1
sys.exit(1 if bad else 0)
