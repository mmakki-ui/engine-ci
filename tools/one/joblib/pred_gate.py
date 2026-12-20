#!/usr/bin/env python3
"""pred_gate.py - the prediction gate of a card job (desk\\reuse28, 28 Nov 2026). ASD-STE100.
Mo, 28 Nov 2026: "I want to see progress and it needs to be reusable we can't go through this on the next pilot".
Rule source: Mo 28 Nov ~04:1x (SESSION-SYNC.md:51): "a prediction row (never pred=-)"; memory every-card-job-feeds-the-emulator;
FO section 3 row 4 (FRAMEWORK-OPERATION.md:63): "a prediction row is registered before the run".

  pred_gate.py FIELDS.json [FIELDS2.json ...] [--map BOXPREFIX=DESKPREFIX ...] [--now ISO-TIME]
  pred_gate.py --selftest

A fields file needs a prediction when card=yes or type is gate / round / trace (qadd.py v3.3 line 822 asks the same, but only WARNs).
It REFUSES (exit 2) when:
  R1 the fields file has no "pred" key (the 28 Nov jobs ink-cvecap-1, ink-cve-3, ink-b98gguf-1, ink-b97msf-1 had none:
     SESSION-SYNC.md:21, 29)
  R2 "pred" is not FILE#ROW_ID (a file with no row cannot be scored by predscore: one row a job)
  R3 the file cannot be read, or the row id is in it 0 or 2+ times
  R4 the row has no made_at clock time (ISO 8601 with a zone), or a placeholder (B94-PREDICTION.jsonl has "MADE_AT"), or a time
     after now
  R5 the row has no emulator source: a key "emulator" (or "kit") with the emulator kit hash (8+ hex) and not "pending" / "none".
     deploy0130 rev 4: a line with no lever= of type probe / trace / other may give "none: <reason>" (a non-empty reason)
  R6 the row carries only agent prices: every tag in it is [U] or [E] (an agent's desk arithmetic) and no emulator value
  R7 the lever of the fields file is not named in the row
Exit 0 = PASS; 3 = usage fault.
"""
import datetime, json, os, re, sys, tempfile

AGENT_TAGS = {"U", "E"}
PLACEHOLDER = re.compile(r"^(MADE_AT|TODO|TBD|-|none|null)$", re.I)


def map_path(p, maps):
    for a, b in maps:
        if p == a or p.startswith(a.rstrip("/") + "/"): return b.rstrip("/\\") + p[len(a.rstrip("/")):]
    return p


def rows_of(path):
    if path.endswith(".jsonl"):
        out = []
        for n, l in enumerate(open(path, encoding="utf-8"), 1):
            if l.strip():
                try: out.append(json.loads(l))
                except ValueError: raise ValueError("line %d is not JSON" % n)
        return out
    d = json.load(open(path, encoding="utf-8"))
    return d if isinstance(d, list) else (d.get("predictions") or d.get("rows") or [d])


def tags_in(x, acc):
    """every tag of the row: "tag" values and bracket tags [U] / [E] / [M] / [EMU] in text"""
    if isinstance(x, dict):
        for k, v in x.items():
            if k == "tag" and isinstance(v, str): acc.add(v.strip("[] ").upper()[:8])
            tags_in(v, acc)
    elif isinstance(x, list):
        for v in x: tags_in(v, acc)
    elif isinstance(x, str):
        for m in re.finditer(r"\[(U|E|M|EMU|EMULATOR|MEASURED)\]", x): acc.add(m.group(1).upper())
    return acc


def emulator_source(row):
    for k in ("emulator", "kit"):
        v = row.get(k)
        if v is None: continue
        s = json.dumps(v) if not isinstance(v, str) else v
        if re.search(r"\b(pending|none|todo|tbd|not run|missing)\b", s, re.I): return None, "%s = %r (not a value)" % (k, s[:80])
        if re.search(r"\b[0-9a-f]{8,64}\b", s): return s[:120], None
        return None, "%s = %r holds no kit hash (8+ hex)" % (k, s[:80])
    return None, "no key emulator / kit"


def check(fp, maps, now):
    R, info = [], []
    try: f = json.load(open(fp, encoding="utf-8"))
    except (OSError, ValueError) as e: return ["%s: not a fields file: %s" % (fp, e)], info
    need = str(f.get("card", "")).lower() == "yes" or f.get("type") in ("gate", "round", "trace")
    if not need: info.append("card=%s type=%s: no prediction needed" % (f.get("card"), f.get("type"))); return R, info
    pred = f.get("pred")
    if not pred or pred == "-":
        return ["%s: R1: card=yes and no pred key: every card job needs a prediction row made before it (Mo 28 Nov ~04:1x, "
                "SESSION-SYNC.md:51: 'a prediction row (never pred=-)'); qadd only WARNs (qadd.py v3.3 line 822)" % fp], info
    path, _, rid = pred.partition("#")
    if not rid: R.append("%s: R2: pred=%s has no #ROW_ID: name the one row of this job" % (fp, pred))
    d = map_path(path, maps)
    try: rows = rows_of(d)
    except (OSError, ValueError) as e: return R + ["%s: R3: cannot read the prediction file %s: %s" % (fp, d, e)], info
    if not rid: return R, info
    hit = [r for r in rows if isinstance(r, dict) and r.get("id") == rid]
    if len(hit) != 1: return R + ["%s: R3: row %s is %d times in %s" % (fp, rid, len(hit), d)], info
    row = hit[0]; ma = row.get("made_at")
    if not isinstance(ma, str) or PLACEHOLDER.match(ma.strip()):
        R.append("%s: R4: row %s made_at = %r is not a clock time (write the box clock: boxclock.sh)" % (fp, rid, ma))
    else:
        try:
            t = datetime.datetime.fromisoformat(ma)
            if t.tzinfo is None: R.append("%s: R4: row %s made_at %s has no zone" % (fp, rid, ma))
            elif t > now: R.append("%s: R4: row %s made_at %s is after now %s" % (fp, rid, ma, now.isoformat(timespec="seconds")))
        except ValueError: R.append("%s: R4: row %s made_at %r is not ISO 8601" % (fp, rid, ma))
    src, why = emulator_source(row)
    tags = tags_in(row, set())
    if not src and not f.get("lever") and f.get("type") in ("probe", "trace", "other"):      # deploy0130 rev 4: no lever, no price
        nv = row.get("emulator") if "emulator" in row else row.get("kit")
        mm = re.match(r"^\s*none:\s*(\S.*)$", nv) if isinstance(nv, str) else None
        if mm:
            info.append("emulator none (type %s, no lever): %s" % (f.get("type"), mm.group(1).strip()[:80])); src = "none"
    elif src: info.append("emulator %s" % src[:60])
    if not src:
        R.append("%s: R5: row %s has no emulator source (%s). Every card job feeds the emulator and is priced by it first "
                 "(memory every-card-job-feeds-the-emulator; FO:63)" % (fp, rid, why))
        if tags and tags <= AGENT_TAGS:
            R.append("%s: R6: row %s carries only agent prices (tags %s): an [U] / [E] price is not a prediction" % (fp, rid, sorted(tags)))
    lev = f.get("lever")
    if lev and lev not in json.dumps(row): R.append("%s: R7: the lever %s of the fields file is not in row %s" % (fp, lev, rid))
    return R, info


def selftest():
    T = tempfile.mkdtemp(prefix="pred-gate-st-"); n = bad = 0
    now = datetime.datetime(2026, 11, 28, 14, 0, tzinfo=datetime.timezone(datetime.timedelta(hours=-5)))
    def w(name, obj, jsonl=False):
        p = os.path.join(T, name)
        with open(p, "w", encoding="utf-8") as h:
            if jsonl: h.write("\n".join(json.dumps(r) for r in obj) + "\n")
            else: json.dump(obj, h)
        return p
    def t(cond, what, got=None):
        nonlocal n, bad
        n += 1
        print(("ok: " if cond else "BAD: ") + what + ("" if cond or got is None else " | got %s" % got))
        if not cond: bad += 1
    good_row = {"id": "pred:j1:1", "made_at": "2026-11-28T13:15:25-05:00", "lever": "INK_X=1", "emulator": {"kit": "0414c1b47be82fe3", "task_pct": -1.2, "band": [-1.6, -0.8]},
                "step_ms": {"central": -0.5, "tag": "E"}}
    P = w("P.jsonl", [good_row,
                      dict(good_row, id="pred:j1:agent", emulator="pending (fold28 lane running at queue time)"),
                      dict(good_row, id="pred:j1:noemu", emulator=None),
                      dict(good_row, id="pred:j1:mk", made_at="MADE_AT"),
                      dict(good_row, id="pred:j1:fut", made_at="2026-11-28T15:00:00-05:00"),
                      dict(good_row, id="pred:j1:dup"), dict(good_row, id="pred:j1:dup")], jsonl=True)
    base = {"name": "j1", "card": "yes", "type": "other", "lever": "INK_X=1"}
    def run(**k):
        return check(w("f.json", dict(base, **k)), [("/box", T)], now)[0]
    t(run(pred="/box/P.jsonl#pred:j1:1") == [], "a row with an emulator kit hash and made_at before now passes")
    r = run(); t(len(r) == 1 and "R1" in r[0], "card=yes with no pred key is refused (R1)", r)
    r = run(pred="-"); t(len(r) == 1 and "R1" in r[0], "pred=- is refused (R1)", r)
    r = run(pred="/box/P.jsonl"); t(any("R2" in x for x in r), "pred=FILE with no row id is refused (R2)", r)
    r = run(pred="/box/P.jsonl#pred:j1:agent")
    t(any("R5" in x and "pending" in x for x in r) and any("R6" in x for x in r), "emulator 'pending' with only [E] tags is refused (R5 + R6: the B103 form)", r)
    r = run(pred="/box/P.jsonl#pred:j1:noemu"); t(any("R5" in x for x in r), "a row with no emulator value is refused (R5)", r)
    r = run(pred="/box/P.jsonl#pred:j1:mk"); t(any("R4" in x and "MADE_AT" in x for x in r), "made_at MADE_AT (the B94 form) is refused (R4)", r)
    r = run(pred="/box/P.jsonl#pred:j1:fut"); t(any("R4" in x and "after now" in x for x in r), "made_at after now is refused (R4)", r)
    r = run(pred="/box/P.jsonl#pred:j1:dup"); t(any("R3" in x and "2 times" in x for x in r), "a row id 2 times is refused (R3)", r)
    r = run(pred="/box/P.jsonl#pred:j1:1", lever="INK_Y=1"); t(any("R7" in x for x in r), "a lever not in the row is refused (R7)", r)
    r = check(w("g.json", dict(base, card="no", type="build")), [], now)[0]; t(r == [], "a build job with card=no needs no prediction")
    r = check(w("h.json", dict(base, card="no", type="trace")), [], now)[0]; t(any("R1" in x for x in r), "type=trace with card=no still needs one (R1)", r)
    # deploy0130 rev 4: "none: <reason>" for a line with no lever (type probe / trace / other); every other form keeps R5
    Q = w("Q.jsonl", [dict(good_row, id="pred:q:none", emulator="none: box match probe, no lever, no emulator row"),
                      dict(good_row, id="pred:q:bare", emulator="none"), dict(good_row, id="pred:q:empty", emulator="none:  "),
                      {"id": "pred:q:nokey", "made_at": "2026-11-28T13:15:25-05:00"}], jsonl=True)
    def runq(**k): return check(w("q.json", dict({"name": "q1", "card": "yes", "type": "probe"}, **k)), [("/box", T)], now)[0]
    r = runq(pred="/box/Q.jsonl#pred:q:none"); t(r == [], "rev 4: a probe with no lever and emulator 'none: <reason>' passes R5", r)
    r = runq(pred="/box/Q.jsonl#pred:q:none", type="other"); t(r == [], "rev 4: type other, no lever, 'none: <reason>' passes", r)
    r = runq(pred="/box/Q.jsonl#pred:q:bare"); t(any("R5" in x for x in r), "rev 4: a bare 'none' is still refused (R5)", r)
    r = runq(pred="/box/Q.jsonl#pred:q:empty"); t(any("R5" in x for x in r), "rev 4: 'none:' with no reason is still refused (R5)", r)
    r = runq(pred="/box/Q.jsonl#pred:q:nokey"); t(any("R5" in x for x in r), "rev 4: a row with no emulator key is still refused (R5)", r)
    r = runq(pred="/box/Q.jsonl#pred:q:none", lever="INK_X=1"); t(any("R5" in x for x in r), "rev 4: 'none: <reason>' on a line with a lever is refused (R5)", r)
    r = runq(pred="/box/Q.jsonl#pred:q:none", type="gate"); t(any("R5" in x for x in r), "rev 4: 'none: <reason>' on type gate is refused (R5)", r)
    # review claude-019 W2: R6 sits inside the no-emulator branch, so the accepted "none: <reason>" skips R6 too. The row form of
    # ink-boxmatch-51 (wf29-podcap/bm51/BOXMATCH51-PREDICTION.jsonl): every measure tagged E, lever "none (type=probe, no lever)"
    bm = {"id": "pred:ink-boxmatch-51:1", "job": "ink-boxmatch-51", "made_at": "2026-11-29T02:56:46-05:00", "item": "I11",
          "probe": "box-vs-box-match-50", "lever": "none (type=probe, no lever)",
          "emulator": "none: the emulator kit (wf29-emu data/rates26.json) prices kernel step time of lever legs; it has no row for an answer-identity probe with no lever",
          "measures": [{"key": "answer_exact_frac", "unit": "frac", "center": 1.0, "band": [0.98, 1.0], "tag": "E"},
                       {"key": "card_minutes", "unit": "min", "center": 7.6, "band": [5.0, 12.0], "tag": "E"}]}
    BM = w("BM.jsonl", [bm, dict(bm, id="pred:ink-boxmatch-51:bare", emulator="none")], jsonl=True)
    bmf = {"name": "ink-boxmatch-51", "type": "probe", "card": "yes", "step": "S2b", "item": "I11"}
    now51 = datetime.datetime(2026, 11, 29, 3, 10, tzinfo=now.tzinfo)
    r = check(w("bm.json", dict(bmf, pred="/box/BM.jsonl#pred:ink-boxmatch-51:1")), [("/box", T)], now51)[0]
    t(r == [], "rev 4 (claude-019 W2): the ink-boxmatch-51 row form (no lever, only [E] tags, 'none: <reason>') PASSES: no R5 and no R6", r)
    r = check(w("bm2.json", dict(bmf, pred="/box/BM.jsonl#pred:ink-boxmatch-51:bare")), [("/box", T)], now51)[0]
    t(any("R5" in x for x in r) and any("R6" in x for x in r), "rev 4: the same row with a bare 'none' keeps R5 and R6", r)
    print("pred_gate selftest: %d checks, %d bad; %s" % (n, bad, "PASS" if bad == 0 else "FAIL"))
    return 0 if bad == 0 else 1


def main(a):
    if not a or a[0] in ("-h", "--help"): print(__doc__); return 0
    if a[0] == "--selftest": return selftest()
    maps, now = [], datetime.datetime.now().astimezone()
    while "--map" in a:
        i = a.index("--map"); k, _, v = a[i + 1].partition("="); maps.append((k, v)); del a[i:i + 2]
    if "--now" in a:
        i = a.index("--now"); now = datetime.datetime.fromisoformat(a[i + 1]); del a[i:i + 2]
    rc = 0
    for fp in a:
        R, info = check(fp, maps, now)
        for r in R: print("REFUSED: " + r)
        print("RESULT %s: %s%s" % (fp, "REFUSED (%d)" % len(R) if R else "PASS", "" if R or not info else " (" + "; ".join(info) + ")"))
        if R: rc = 2
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
