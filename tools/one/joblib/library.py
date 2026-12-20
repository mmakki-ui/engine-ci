#!/usr/bin/env python3
"""library.py - the findings library of the KG (RECON-26NOV.md section 3.1, proposal P1; lane FIX, 26 Nov 2026).

One source file, library.json (next to this file, or in $KG_LIBRARY_DIR). It holds the rows of both pilots (DeepSeek V4.1 Flash
and Inkling 2 Mini): levers, findings, gates, fault classes, methods, decisions, emulator parts and coverage cells.
kg.py calls main() for 'kg.py library ...'; kg.py build reads the rows into LibraryRow nodes (patch_kg_lib.py).
Standard library only. Reading works wherever Python 3 runs (box, desk).

  query [--op X] [--axis Y] [--words "a b c"] [--model M] [--kind K] [--state S] [--limit N] [--json] [WORD ...]
        print the matching rows of BOTH pilots and append a receipt to library-queries.jsonl:
        {receipt, time, query, rows, library_sha256}. Positional words are added to --words.
  fields FIELDS.json [--limit N]   the query made from a qadd fields file (its name, text and lib.op / lib.axis)
  brief FILE [--limit N]           the same query made from a brief text file (a lane brief before the work)
  show ID [ID ...]                 the full rows
  receipt RID                      the receipt and whether the library hash is still the same (stale or fresh)
  check-verdicts RID FILE          FILE holds lines "<row id>: SAME|SUPERSEDED|CONTRADICTED|NEW ..."; rc 0 when each row has one
  ask [--budget BYTES] [--limit N] [--no-receipt] [--json] [--stdin | TEXT ...]
                                   the question form (lib-2): free text (a prompt of Mo, a proposal, a status line). Rank: rare words first
                                   (IDF), word pairs, row search words. It prints at most N short lines with file:line under the byte budget,
                                   or nothing when no row is near the text. The prompt hook library_prompt.ps1 calls it.
  stop-check FILE                  rc 1 when the text of FILE is a proposal or a status and names no receipt and no file:line (report only)
  stats                            rows by pilot, kind, state
  selftest                         the self-test (R5)
  catalog | transfer | base | applied-base | decide-check   the reuse gate of FABLE-REUSE-RCA.md section 4 (29 Nov 2026): see GATE_HELP below

A receipt is stale when the library sha256 changed after it was written. Verdict words: SAME, SUPERSEDED, CONTRADICTED, NEW.
"""
import datetime, hashlib, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
LIBDIR = os.environ.get("KG_LIBRARY_DIR") or HERE
LIB = os.path.join(LIBDIR, "library.json")
RECEIPTS = os.environ.get("KG_LIBRARY_RECEIPTS") or os.path.join(LIBDIR, "library-queries.jsonl")
VERDICTS = ("SAME", "SUPERSEDED", "CONTRADICTED", "NEW")
COVERED_STATES = ("loss", "rejected", "no gain", "measured")      # P3 rule 3: a record covers a job with these states
AXES = ("base", "context", "multisession", "loop")


def lib_sha(path=None):
    with open(path or LIB, "rb") as f: return hashlib.sha256(f.read()).hexdigest()


def load(path=None):
    with open(path or LIB, encoding="utf-8") as f: d = json.load(f)
    return d


def norm(s): return re.sub(r"\s+", " ", str(s or "").lower()).strip()


def row_text(r):
    parts = [r.get("id"), r.get("title"), r.get("operation"), " ".join(r.get("op_aliases") or []), r.get("resource"), r.get("config"),
             r.get("state"), (r.get("effect") or {}).get("text"), r.get("mechanism"), r.get("source"), " ".join(r.get("words") or []),
             " ".join(r.get("jobs") or []), r.get("worth_elsewhere"), r.get("text") if r.get("ingest") else None]
    return norm(" ".join(str(p) for p in parts if p))


def ask_text(r):
    """The search text of the question form: the row text plus 'text' (for a hand row: the text of the record pieces that it is the home of)."""
    return row_text(r) if r.get("ingest") else norm(row_text(r) + " " + str(r.get("text") or ""))


def op_match(r, op, vocab):
    """op is an op family name (levers.json 'operation' form, e.g. kv.placement) or a prefix (kv) or an alias of the vocabulary."""
    if not op: return True
    op = norm(op); ops = {norm(r.get("operation"))} | {norm(x) for x in (r.get("op_aliases") or [])}
    fam = vocab.get("op_alias", {}).get(op, op)
    for o in ops:
        if o == fam or o.startswith(fam + ".") or o.startswith(op + ".") or o == op: return True
    return False


def axis_match(r, axis):
    if not axis: return True
    ax = r.get("axis") or []
    return norm(axis) in [norm(a) for a in ax] or "all" in ax


def words_of(text):
    return [w for w in re.findall(r"[a-z0-9][a-z0-9_.+-]*", norm(text)) if len(w) > 1]


def score(r, words):
    """3 points for a row search word (a phrase too) found in the query, 1 point for a query word found in the row text."""
    if not words: return 0
    t = row_text(r); q = " " + " ".join(words) + " "; s = 0
    for w in words:
        if re.search(r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])", t): s += 1
    for p in (r.get("words") or []):
        p = norm(p)
        if len(p) > 1 and re.search(r"(?<![a-z0-9])" + re.escape(p) + r"(?![a-z0-9])", q): s += 3
    return s


def rank_key(x):
    s, first, r = x
    covered = 1 if norm(r.get("state")) in COVERED_STATES or norm(r.get("kind")) == "decision" else 0
    secondary = 1 if r.get("kind") in ("coverage", "emu-part") else 0
    return (-s, -first, -covered, secondary, r["id"])


def run_query(d, op=None, axis=None, words=(), model=None, kind=None, state=None, limit=12):
    """Rows of BOTH pilots. Filter: op family and axis (when given). Rank: word hits, then rows that cover a job (loss, rejected,
    no gain, measured, decisions), then levers and findings before coverage cells. With only words, a row needs a hit.
    --model only puts that pilot first; the other pilot keeps at least a third of the slots when it has rows."""
    vocab = d.get("vocab", {}); ws = [norm(w) for w in words if norm(w)]
    out = []
    for r in d["rows"]:
        if not op_match(r, op, vocab): continue
        if not axis_match(r, axis): continue
        if kind and norm(kind) != norm(r.get("kind")): continue
        if state and norm(state) not in norm(r.get("state")): continue
        s = score(r, ws)
        if ws and not (op or axis) and s == 0: continue
        first = 1 if (model and norm(model) in norm((r.get("pilot") or {}).get("model"))) else 0
        out.append((s, first, r))
    out.sort(key=rank_key)
    if limit and len(out) > limit:
        by = {}
        for x in out: by.setdefault((x[2].get("pilot") or {}).get("model"), []).append(x)
        keep = []; share = max(1, limit // 3)
        for k, xs in by.items(): keep += xs[:share]
        for x in out:
            if len(keep) >= limit: break
            if x not in keep: keep.append(x)
        keep.sort(key=rank_key); out = keep[:limit]
    return [x[2] for x in out]


def write_receipt(query, rows, sha, path=None):
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    rid = "LQ-" + hashlib.sha1((now + json.dumps(query, sort_keys=True) + sha).encode()).hexdigest()[:10]
    rec = {"receipt": rid, "time": now, "query": query, "rows": [r["id"] for r in rows], "library_sha256": sha,
           "host": os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME", "desk")}
    p = path or RECEIPTS
    with open(p, "a", encoding="utf-8", newline="\n") as f: f.write(json.dumps(rec, sort_keys=True) + "\n")
    return rec


def find_receipt(rid, path=None):
    p = path or RECEIPTS
    if not os.path.exists(p): return None
    got = None
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try: r = json.loads(line)
            except ValueError: continue
            if r.get("receipt") == rid: got = r
    return got


def parse_verdicts(text):
    """Lines '<row id>: VERDICT ...' or '<row id> VERDICT ...' (also inside a '# LIBRARY' block). Returns {row id: verdict}."""
    v = {}
    for line in str(text).splitlines():
        m = re.match(r"^\s*[-*]?\s*([A-Za-z0-9][A-Za-z0-9_.:+/-]*)\s*[:=]?\s+(SAME|SUPERSEDED|CONTRADICTED|NEW)\b", line)
        if m: v[m.group(1).rstrip(":")] = m.group(2)
    return v


def check_receipt(rid, verdicts, review=False, path=None, lib=None):
    """The P2/P3 rule. Returns (ok, reason, receipt)."""
    rec = find_receipt(rid, path)
    if not rec: return False, "unknown receipt id %s" % rid, None
    cur = lib_sha(lib)
    if rec.get("query", {}).get("auto"): return False, "receipt %s is an auto receipt of 'library.py ask' (not a lane receipt): run library.py query, fields or brief" % rid, rec
    if rec.get("library_sha256") != cur: return False, "stale receipt %s (library sha256 %s..., receipt %s...)" % (rid, cur[:12], str(rec.get("library_sha256"))[:12]), rec
    if review: return True, "review: receipt alone", rec
    miss = [r for r in rec["rows"] if r not in verdicts]
    if miss: return False, "no verdict line for row(s): %s" % ", ".join(miss[:12]), rec
    return True, "ok", rec


def print_rows(rows):
    by = {}
    for r in rows: by.setdefault((r.get("pilot") or {}).get("model") or "?", []).append(r)
    for model, rs in by.items():
        print("== %s (%d rows)" % (model, len(rs)))
        for r in rs:
            e = r.get("effect") or {}
            print("%s  [%s | %s | %s | %s]" % (r["id"], r.get("kind"), r.get("operation"), "/".join(r.get("axis") or []), r.get("state")))
            if r.get("title"): print("   what:   %s" % r["title"][:300])
            if e.get("text"): print("   effect: %s %s" % (e["text"][:300], e.get("tag") or ""))
            if r.get("mechanism"): print("   why:    %s" % r["mechanism"][:300])
            if r.get("config"): print("   config: %s" % r["config"][:200])
            if r.get("superseded_by"): print("   superseded by: %s" % r["superseded_by"])
            print("   source: %s" % (r.get("source") or "-")[:300])


def fields_query(fields, d):
    """The query made from a qadd fields file: lib.op / lib.axis when given, else the vocabulary keyword map on the text."""
    vocab = d.get("vocab", {}); lib = fields.get("lib") or {}
    text = " ".join(str(fields.get(k) or "") for k in ("name", "text", "lever", "step"))
    t = norm(text); ops = []; axes = []
    hit = lambda kw: re.search(r"(?<![a-z0-9_])" + re.escape(norm(kw)) + r"(?![a-z0-9_])", t)
    for kw, op in vocab.get("keyword_op", {}).items():
        if hit(kw) and op not in ops: ops.append(op)
    for kw, ax in vocab.get("keyword_axis", {}).items():
        if hit(kw) and ax not in axes: axes.append(ax)
    if lib.get("op"): ops = [lib["op"]] + [o for o in ops if o != lib["op"]]
    if lib.get("axis"): axes = [lib["axis"]] + [a for a in axes if a != lib["axis"]]
    stop = set(vocab.get("stop_words", []))
    ws = [w for w in words_of(text) if w not in stop]
    return {"ops": ops, "axes": axes, "words": ws}


def run_fields(fields, d, limit=16):
    q = fields_query(fields, d); seen = {}; order = []
    # one ranked query a (op, axis) pair, with the words; then a words-only query; the union keeps the best of each
    pairs = [(o, a) for o in (q["ops"] or [None]) for a in (q["axes"] or [None])]
    for o, a in pairs:
        for r in run_query(d, op=o, axis=a, words=q["words"], limit=10):
            if r["id"] not in seen: seen[r["id"]] = 1; order.append(r)
    for r in run_query(d, words=q["words"], limit=10):
        if r["id"] not in seen: seen[r["id"]] = 1; order.append(r)
    return q, order[:limit] if limit else order


# ---------------------------------------------------------------- lib-2: the question form (RETRIEVAL-DESIGN.md section 4)
ASK_KIND_WEIGHT = {"log": 0.85, "coverage": 0.6, "emu-part": 0.7, "note": 0.9}
ASK_MIN = 1.05           # x ln(1 + rows): no line is printed under this score (more than one rare word: two words, or a word and a pair)
ASK_REL = 0.55           # a row is printed only when its score is this part of the best score, or more


ASK_HAND = 1.25          # a hand row (a lever, a finding, a decision: the home of a fact) ranks before a log line with the same words
ASK_PER_FILE = 2         # at most this number of lines from one source file
ASK_FOLD_W = 0.5         # ret-2: a word that a hand row has only in the folded text of its record pieces counts this part
ASK_OTHER_PILOT = 0.6    # ret-2: a row of a pilot that the text does not name gets this part of the score (vocab.ask_pilot, data)
_STEM = {}
_ASK_CACHE = {}


def stem(w):
    """A small suffix cut, so that 'retrieving', 'retrieval' and 'retrieve' are one word. Words with a digit stay as they are."""
    v = _STEM.get(w)
    if v is None:
        v = w
        if len(w) > 5 and not re.search(r"[0-9_]", w):
            for suf in ("ations", "ation", "ings", "ing", "ies", "als", "al", "ers", "er", "ed", "es", "s", "e"):
                if w.endswith(suf) and len(w) - len(suf) >= 4: v = w[:len(w) - len(suf)]; break
        _STEM[w] = v
    return v


def ask_tokens(text): return [stem(w) for w in re.findall(r"[a-z0-9][a-z0-9_+-]*", norm(text))]


def ask_expand(vocab, text):
    """ret-2 (RETR-FIX fix 1): the synonym map of the vocabulary (data, ingest-sources.json vocab_add.ask_synonyms). Each entry:
    {"when": [phrases of Mo's words], "add": "words of the record"}. When a phrase is in the text, the words are added to the search words."""
    qs = " " + re.sub(r"[^a-z0-9_+ -]", " ", norm(str(text)[:1500])) + " "; add = []
    for e in vocab.get("ask_synonyms") or []:
        if any((" " + norm(p) + " ") in qs for p in e.get("when") or []): add.append(str(e.get("add") or ""))
    return " ".join(add)


def run_ask(d, text, limit=5):
    """Returns [(score, row, matched words)] for a free text. No filter by op or axis. A superseded row gets half the score."""
    import math
    vocab = d.get("vocab", {})
    stop = {stem(w) for w in (vocab.get("ask_stop_words") or vocab.get("stop_words") or [])}
    raw = ask_tokens(str(text)[:1500]); q = [w for w in dict.fromkeys(raw) if w not in stop and len(w) > 1]
    syn = [w for w in dict.fromkeys(ask_tokens(ask_expand(vocab, text))) if w not in stop and len(w) > 1 and w not in q]; q = q + syn
    if not q: return []
    sraw = ask_tokens(ask_expand(vocab, text))                                      # ret-2: the pairs of the synonym words count as pairs of the text
    pairs = [(a, b) for sq in (raw, sraw) for a, b in zip(sq, sq[1:]) if not (a in stop and b in stop) and len(a) > 1 and len(b) > 1]
    pairs = list(dict.fromkeys(pairs)); qs = " " + re.sub(r"[^a-z0-9_+ -]", " ", norm(str(text)[:1500])) + " "
    rows = d["rows"]; n = len(rows)
    if _ASK_CACHE.get("key") != (id(rows), n):            # the word lists of the rows, made one time for each loaded library
        seqs = [ask_tokens(ask_text(r)) for r in rows]
        own = [None if r.get("ingest") else set(ask_tokens(row_text(r))) for r in rows]     # a hand row: its own fields, without the folded text
        _ASK_CACHE.update(key=(id(rows), n), seqs=seqs, toks=[set(tl) for tl in seqs], own=own)
    seqs, toks, owns = _ASK_CACHE["seqs"], _ASK_CACHE["toks"], _ASK_CACHE["own"]
    ap = vocab.get("ask_pilot") or {}; ap_model = ap.get("model")
    qjoin = " " + " ".join(raw) + " "
    other_named = {m: any((" " + stem(x) + " ") in qjoin or x in norm(str(text)) for x in marks) for m, marks in (ap.get("other_markers") or {}).items()}
    df = {w: sum(1 for t in toks if w in t) for w in q}
    idf = {w: math.log(1.0 + n / df[w]) for w in q if df[w]}
    out = []
    for r, tl, ts, ow in zip(rows, seqs, toks, owns):
        hit = [w for w in q if w in ts]
        if not hit: continue
        s = sum(idf[w] * (1.0 if ow is None or w in ow else ASK_FOLD_W) for w in hit)
        got_pairs = [(a, b) for a, b in pairs if a in ts and b in ts]
        if got_pairs:
            adj = set(zip(tl, tl[1:]))
            for a, b in got_pairs:
                if (a, b) in adj: s += 0.5 * (idf.get(a, 1.0) + idf.get(b, 1.0))
        for p in (r.get("words") or []):
            p = norm(p)
            if len(p) > 2 and (" " + p + " ") in qs: s += 4.0
        s *= ASK_KIND_WEIGHT.get(r.get("kind"), 1.0) * (1.0 if r.get("ingest") else ASK_HAND)
        pm = (r.get("pilot") or {}).get("model")
        if ap_model and pm and pm in other_named and not other_named[pm]: s *= ASK_OTHER_PILOT   # ret-2 fix 2: a row of the other pilot, not named by the text
        sb = str(r.get("superseded_by") or "")
        if norm(r.get("state")) == "superseded" or (sb and "(part" not in sb): s *= 0.5
        s /= 1.0 + 0.12 * math.log(1.0 + len(ts) / 80.0)
        out.append((s, r, hit))
    out.sort(key=lambda x: (-x[0], x[1]["id"]))
    floor = ASK_MIN * math.log(1.0 + n)
    if not out or out[0][0] < floor: return []
    keep = []; homes = set(); files = {}
    for s, r, hit in out:
        if s < floor or s < ASK_REL * out[0][0] or len(keep) >= limit: break
        if r["id"] in homes: continue                       # the linked home row is already in the list
        f = re.sub(r":[0-9][0-9, -]*.*$", "", str(r.get("source") or r["id"]))
        if files.get(f, 0) >= ASK_PER_FILE: continue
        files[f] = files.get(f, 0) + 1
        if r.get("see"): homes.add(r["see"])
        keep.append((s, r, hit))
    return keep


FACT_KINDS = ("lever", "finding", "decision", "fault", "gate", "method")
ASK_FACT_SLOTS = 2       # lines kept for the fact rows of the op family x axis that the text names


def ask_facts(d, text, have, slots=ASK_FACT_SLOTS):
    """The structured part: when the text names an op family AND an axis (the vocabulary keyword maps), the best hand rows of
    that family x axis (the query of 'library fields'), which the word rank did not give. Returns rows."""
    q = fields_query({"name": "", "text": str(text)[:1500]}, d)
    if not (q["ops"] and q["axes"]): return []
    out = []; seen = set(have)
    for o in q["ops"][:2]:
        for a in q["axes"][:2]:
            for r in run_query(d, op=o, axis=a, words=q["words"], limit=6):
                if r["id"] in seen or r.get("ingest") or r.get("kind") not in FACT_KINDS or score(r, q["words"]) == 0: continue
                seen.add(r["id"]); out.append(r)
                break
    return out[:slots]


def ask_line(r, width=300):
    e = (r.get("effect") or {}).get("text") or ""; t = r.get("title") or ""
    body = t if not e or e[:40] in t else "%s || %s" % (t[:150], e)
    sb = (" SUPERSEDED BY %s" % r["superseded_by"]) if r.get("superseded_by") else ""
    src = re.sub(r"\s*\((?:box file|desk append script|verify)[^)]*\)", "", r.get("source") or "-")
    head = "%s [%s/%s]%s " % (r["id"], r.get("kind"), r.get("state"), sb); tail = " -> %s" % src[:110]
    room = max(40, width - len(head) - len(tail))
    return head + (body[:room - 2] + ".." if len(body) > room else body) + tail


def ask_block(d, text, sha, limit=5, budget=1500, receipt=True, rpath=None):
    """The text block for the hook (ASCII, at most 'budget' bytes), and the receipt (or None)."""
    got = run_ask(d, text, limit)
    facts = ask_facts(d, text, [r["id"] for _, r, _ in got])
    if facts: got = got[:max(0, limit - len(facts))] + [(0.0, r, ["family x axis"]) for r in facts]
    if not got: return "", None, []
    rec = write_receipt({"ask": norm(text)[:200], "auto": True}, [r for _, r, _ in got], sha, rpath) if receipt else None
    head = "LIBRARY rows for the words of this prompt%s. A record answers it: use the record and cite file:line. Full row: library.py show <id>." % ((" (receipt %s)" % rec["receipt"]) if rec else "")
    lines = [head]; used = len(head.encode("utf-8")) + 1
    for s, r, hit in got:
        ln = ask_line(r).encode("ascii", "replace").decode("ascii")
        if used + len(ln) + 1 > budget: break
        lines.append(ln); used += len(ln) + 1
    if len(lines) == 1: return "", rec, got
    return "\n".join(lines), rec, got


PROPOSAL_MARKS = (r"\bi propose\b", r"\bproposal\b", r"\bi recommend\b", r"\brecommendation\b", r"\bnext step\b", r"\bnew lever\b", r"\bqueue(d)? (the|a) job\b", r"^status\b", r"\bstatus:")


def stop_check(text, rpath=None, lib=None):
    """Report only (RETRIEVAL-DESIGN.md section 5): (ok, reason). A proposal or a status must name a fresh receipt or a file:line."""
    t = str(text); low = t.lower()
    marks = [m for m in PROPOSAL_MARKS if re.search(m, low, re.M)]
    if not marks: return True, "no proposal and no status"
    rids = re.findall(r"\bLQ-[0-9a-f]{10}\b", t)
    for rid in rids:
        rec = find_receipt(rid, rpath)
        if rec and rec.get("library_sha256") == lib_sha(lib): return True, "fresh receipt %s" % rid
    if re.search(r"[A-Za-z0-9_-]+\.(?:md|json|jsonl|py|sh|cuh|txt):\d+|\bINTENT(?:\.md:| )\d{3}\b|\bFO (?:section )?\d", t): return True, "a record is cited with file:line"
    return False, "a proposal or a status with no receipt (LQ-...) and no file:line" + ("; stale or unknown receipt %s" % rids[0] if rids else "")


def opt(a, name, default=None):
    if name in a:
        i = a.index(name); v = a[i + 1] if i + 1 < len(a) else default; del a[i:i + 2]; return v
    return default


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if not a or a[0] in ("-h", "--help", "help"): print(__doc__); return 0
    cmd = a.pop(0)
    if cmd == "selftest": return selftest()
    if cmd in ("catalog", "transfer", "base", "applied-base", "decide-check"): return gate_main(cmd, a)      # the reuse gate (29 Nov): no library.json needed
    d = load(); sha = lib_sha()
    if cmd == "ask":
        as_json = "--json" in a; no_rec = "--no-receipt" in a; from_stdin = "--stdin" in a
        for f in ("--json", "--no-receipt", "--stdin"):
            if f in a: a.remove(f)
        budget = int(opt(a, "--budget", "1500")); limit = int(opt(a, "--limit", "5"))
        text = sys.stdin.buffer.read().decode("utf-8", "replace") if from_stdin else " ".join(a)
        skip = d.get("vocab", {}).get("hook_skip_prefix") or []
        if from_stdin and any(text.lstrip().startswith(p) for p in skip): return 0
        block, rec, got = ask_block(d, text, sha, limit=limit, budget=budget, receipt=not (no_rec or from_stdin))   # ret-2 fix 4: a hook call (--stdin) writes no receipt
        if as_json: print(json.dumps({"receipt": rec, "block": block, "rows": [{"id": r["id"], "score": round(s, 2), "hit": hit, "source": r.get("source")} for s, r, hit in got]}, ensure_ascii=True))
        elif block: print(block)
        return 0
    if cmd == "stop-check":
        ok, why = stop_check(open(a[0], encoding="utf-8", errors="replace").read()); print(("OK " if ok else "NO RECEIPT ") + why); return 0 if ok else 1
    if cmd == "stats":
        import collections
        print("library %s: %d rows, sha256 %s" % (d.get("version"), len(d["rows"]), sha))
        for k in ("pilot", "kind", "state"):
            c = collections.Counter(((r.get(k) or {}).get("model") if k == "pilot" else r.get(k)) for r in d["rows"])
            print("  by %s: %s" % (k, ", ".join("%s %d" % x for x in sorted(c.items(), key=lambda x: -x[1]))))
        return 0
    if cmd == "show":
        ids = set(a); print(json.dumps([r for r in d["rows"] if r["id"] in ids], indent=1, ensure_ascii=False)); return 0
    if cmd == "receipt":
        rec = find_receipt(a[0]) if a else None
        if not rec: print("unknown receipt"); return 1
        print(json.dumps(rec, indent=1)); print("FRESH" if rec["library_sha256"] == sha else "STALE (library changed)"); return 0
    if cmd == "check-verdicts":
        if len(a) < 2: print("check-verdicts RID FILE"); return 2
        ok, why, _ = check_receipt(a[0], parse_verdicts(open(a[1], encoding="utf-8").read()))
        print(("OK " if ok else "REFUSED ") + why); return 0 if ok else 1
    as_json = "--json" in a
    if as_json: a.remove("--json")
    limit = int(opt(a, "--limit", "12"))
    if cmd in ("fields", "brief"):
        fields = json.load(open(a[0], encoding="utf-8")) if cmd == "fields" else {"name": os.path.basename(a[0]), "text": open(a[0], encoding="utf-8").read()}
        q, rows = run_fields(fields, d, limit=limit)
        query = {"from_fields": os.path.basename(a[0]), "ops": q["ops"], "axes": q["axes"], "words": " ".join(q["words"][:40])}
    elif cmd == "query":
        op, axis, words = opt(a, "--op"), opt(a, "--axis"), opt(a, "--words", "")
        model, kind, state = opt(a, "--model"), opt(a, "--kind"), opt(a, "--state")
        words = (words + " " + " ".join(a)).strip()
        if not (op or axis or words or kind or state): print("query needs --op, --axis, --words, --kind, --state or a word"); return 2
        rows = run_query(d, op=op, axis=axis, words=words_of(words), model=model, kind=kind, state=state, limit=limit)
        query = {k: v for k, v in (("op", op), ("axis", axis), ("words", words), ("model", model), ("kind", kind), ("state", state)) if v}
    else:
        print("unknown library command %s; try: library help" % cmd); return 2
    rec = write_receipt(query, rows, sha)
    if as_json: print(json.dumps({"receipt": rec, "rows": rows}, ensure_ascii=False))
    else:
        print_rows(rows)
        print("\nRECEIPT %s  (%d rows, library sha256 %s, file %s)" % (rec["receipt"], len(rows), sha[:16], RECEIPTS))
        print("Brief block:\n# LIBRARY\nreceipt: %s\n%s" % (rec["receipt"], "\n".join("%s: SAME|SUPERSEDED|CONTRADICTED|NEW <why>" % r["id"] for r in rows)))
    return 0


# ------------------------------------------------------------------------------------------------------------------------------
# The reuse gate (FABLE-REUSE-RCA.md sections 4.1 to 4.5; 29 Nov 2026). Mo, 29 Nov: "we shouldn't create new levers for existing
# things, the rule is never to reinvent the wheel but leverage". The catalog (catalog.json) is the index of the functions of every
# pilot; a reuse receipt (reuse-receipts.jsonl, append only) is the record that a lever idea was searched in it; lever_batch.py
# (reuse, brief, plan) and job_lint.py (prestage line 7) refuse work that has no fitting receipt.
CATALOG = os.environ.get("REUSE_CATALOG") or os.path.join(LIBDIR, "catalog.json")
REUSE_RECEIPTS = os.environ.get("REUSE_RECEIPTS") or os.path.join(LIBDIR, "reuse-receipts.jsonl")
VERDICT_WORDS = ("USE", "PORT", "CONSOLIDATE", "NOT-ACTIVE", "N/A")
DECISION_WORDS = ("TAKE", "MERGE", "SHORTCOMING", "NEW-KEY")
MODEL_MODULES = ("src/inkling2", "src/dsv41")
SRC_EXT = (".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".py")
GENERIC_TOKENS = {"the", "and", "for", "with", "from", "that", "this", "new", "lever", "function", "one", "use", "run", "data", "size", "write",
                  "read", "step", "task", "same", "each", "all", "are", "not", "has", "have", "can", "may", "its", "then", "when", "into"}


def cat_load(path=None):
    with open(path or CATALOG, encoding="utf-8") as f: return json.load(f)


def cat_sha(path=None):
    with open(path or CATALOG, "rb") as f: return hashlib.sha256(f.read()).hexdigest()


def row_hash(r): return hashlib.sha256(json.dumps(r, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def cat_by_id(cat): return {r["id"]: r for r in cat["rows"]}


def cat_files(r):
    """the file names of the implementations of a row (impl[].file holds 'name:line' items)"""
    out = []
    for i in r.get("impl") or []:
        for m in re.findall(r"[A-Za-z0-9_.-]+\.(?:hpp|cpp|cuh|cu|h|py)\b", str(i.get("file") or "")): out.append(m)
    return sorted(set(out))


def cat_match(cat, text):
    """the STRONG match: an alias phrase, a family alias (a phrase that the rows of one family share, for example 'cpu lane'), a switch name
    (whole word) or an implementation file name in the text. {row id: [why]}. A match by family alias only is a weak sign of one row."""
    low = norm(text) + " " + norm(re.sub(r"(?<![A-Za-z0-9])(?:INK|DS4|STRATA)_", " ", text)); out = {}      # a lever name inside a switch name (INK_T1R1) counts
    share = {}                                  # a file that more than 2 rows list (a big shared file) says nothing about one row
    for r in cat["rows"]:
        for fn in cat_files(r): share[fn] = share.get(fn, 0) + 1
    for r in cat["rows"]:
        why = []
        for tag, lst in (("alias:", r.get("aliases")), ("family:", r.get("family_aliases"))):
            for a in lst or []:
                na = norm(a)
                if len(na) >= 3 and re.search(r"(?<![a-z0-9_])" + re.escape(na) + r"s?(?![a-z0-9_])", low): why.append(tag + a)
        for s in r.get("switches") or []:
            if re.search(r"(?<![A-Za-z0-9_-])" + re.escape(s) + r"(?![A-Za-z0-9_])", text): why.append("switch:" + s)
        for fn in cat_files(r):
            if share.get(fn, 0) <= 2 and fn in text: why.append("file:" + fn)
        if why: out[r["id"]] = why
    return out


def cat_match_words(cat, words, min_tokens=2, weak_limit=6):
    """the strong match plus a weak match by shared words (at least min_tokens), for a short function description"""
    out = cat_match(cat, words)
    q = {t for t in ask_tokens(words) if len(t) >= 3 and t not in GENERIC_TOKENS}
    weak = []
    for r in cat["rows"]:
        if r["id"] in out: continue
        rt = {t for t in ask_tokens(" ".join([r.get("function", ""), " ".join(r.get("aliases") or []), str(r.get("operation")), str(r.get("resource"))])) if len(t) >= 3}
        hit = q & rt
        if len(hit) >= min_tokens: weak.append((len(hit), r["id"], sorted(hit)))
    for n, rid, hit in sorted(weak, reverse=True)[:weak_limit]: out[rid] = ["words:" + ",".join(hit)]
    return out


def specific(why): return any(not w.startswith("family:") for w in why)


def switch_variants(cat, names):
    """rows whose switch is the base of a variant name: INK_MSF2_E2ZERO is a variant of INK_MSF2 (whole-word prefix up to an underscore)"""
    out = {}
    for r in cat["rows"]:
        for s in r.get("switches") or []:
            for n in names:
                if n != s and n.startswith(s + "_"): out.setdefault(r["id"], []).append("variant:%s of %s" % (n, s))
    return out


def impl_text(r, side=None):
    return "; ".join("%s %s%s" % (i["side"], i["file"], (", switch " + i["switch"]) if i.get("switch") not in (None, "", "-") else "") for i in (r.get("impl") or []) if side in (None, i["side"]))


def effect_text(r):
    e = r.get("effect") or []
    return "; ".join(x["text"] for x in e[:2]) if e else "no measured effect on record"


def axis_class_of(cat, ids, text=""):
    """1 when a matched row is AXIS 1; 2 when only AXIS 2 rows match; with no row: 2 when the words name a format kernel, else 1"""
    by = cat_by_id(cat); cls = {by[i]["axis_class"] for i in ids if i in by}
    if 1 in cls: return 1
    if 2 in cls: return 2
    low = norm(text)
    return 2 if any(norm(w) in low for w in (cat.get("vocab") or {}).get("axis2_words", [])) else 1


def reuse_records(path=None):
    out = []
    try:
        for ln in open(path or REUSE_RECEIPTS, encoding="utf-8"):
            ln = ln.strip()
            if not ln: continue
            try: out.append(json.loads(ln))
            except ValueError: pass
    except OSError: pass
    return out


def reuse_get(rid, path=None):
    """a receipt folded with its later amend records (decisions are merged, other fields are replaced); None when unknown"""
    rec = None
    for r in reuse_records(path):
        if r.get("id") != rid: continue
        if r.get("kind") == "receipt": rec = dict(r)
        elif rec is not None and r.get("kind") == "amend":
            for k, v in r.items():
                if k in ("kind", "id", "time"): continue
                if k == "decisions": rec.setdefault("decisions", {}).update(v)
                else: rec[k] = v
    return rec


def reuse_append(rec, path=None):
    p = path or REUSE_RECEIPTS
    d = os.path.dirname(p)
    if d: os.makedirs(d, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def reuse_new(new, words, axis, model, pc_key="", decide=None, decide_all=None, target="", switches=(), adapters=(), gap="", sign="", cat_path=None, rpath=None, weak=True):
    """one reuse receipt RU-<10 hex>: the rows that match the words, the axis class, the decisions. Returns (receipt, matches)."""
    if axis not in AXES: raise ValueError("axis must be one of %s" % (", ".join(AXES)))
    cat = cat_load(cat_path); m = cat_match_words(cat, words) if weak else cat_match(cat, words); ids = [r["id"] for r in cat["rows"] if r["id"] in m]
    by = cat_by_id(cat); dec = dict(decide or {})
    if decide_all:
        for i in ids: dec.setdefault(i, decide_all)
    for i in dec:
        if i not in by: raise ValueError("unknown function id %s in a decision" % i)
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    rid = "RU-" + hashlib.sha1((now + new + words + str(os.getpid())).encode("utf-8")).hexdigest()[:10]
    rec = {"kind": "receipt", "id": rid, "time": now, "new": new, "words": words, "axis": axis, "model": model, "pc_key": pc_key,
           "catalog_sha256": cat_sha(cat_path), "rows_sha": {i: row_hash(by[i]) for i in ids}, "function_ids": ids, "matches": {i: m[i] for i in ids},
           "axis_class": axis_class_of(cat, ids, words), "decisions": dec, "target": target, "switches": list(switches), "adapters": list(adapters),
           "gap": gap, "sign": sign, "brief_sha256": ""}
    reuse_append(rec, rpath)
    return rec, m


def decision_verb(d): return str(d or "").split(None, 1)[0].split(":", 1)[0].upper() if d else ""


def receipt_base_making(rec):
    """a receipt whose decisions are all TAKE or MERGE: the work that makes the base (no new function, no gap row needed)"""
    v = [decision_verb(x) for x in (rec.get("decisions") or {}).values()]
    return bool(v) and all(x in ("TAKE", "MERGE") for x in v)


# --- the transfer table (RCA 4.4) -------------------------------------------------------------------------------------------
def transfer_new(cat, model, pc):
    rows = [{"function_id": r["id"], "axis_class": r["axis_class"], "sides": sorted({i["side"] for i in r.get("impl") or []}), "verdict": "", "reason": "",
             "trigger": "", "state": "", "from_pc_key": cat.get("pc_key", ""), "manifest": None, "sign": None} for r in cat["rows"]]
    return {"kind": "reuse-transfer", "model": model, "pc_key": pc, "catalog_sha256": "", "rows": rows}


def verdict_word(v): return str(v or "").split("(", 1)[0].strip().upper()


def cond_parts(c):
    m = re.match(r"^\s*([a-z_][a-z0-9_]*)\s*(==|!=|>=|<=|>|<)\s*(-?[0-9.]+)\s*$", str(c or ""))
    return (m.group(1), m.group(2), float(m.group(3))) if m else None


def _find_key(o, key, acc):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == key and isinstance(v, (int, float)) and not isinstance(v, bool): acc.append(v)
            else: _find_key(v, key, acc)
    elif isinstance(o, list):
        for v in o: _find_key(v, key, acc)


def counter_value(records, name, aliases):
    acc = []
    for n in aliases.get(name, [name]): _find_key(records, n, acc)
    return max(acc) if acc else None


def cond_true(cp, val):
    if val is None: return None
    n, op, x = cp
    return {"==": val == x, "!=": val != x, ">=": val >= x, "<=": val <= x, ">": val > x, "<": val < x}[op]


def transfer_check(tf, cat, pc=None, manifest=None):
    """the faults of a transfer table (RCA 4.4): empty list = stage 0a is done for the rows"""
    F = []; by = cat_by_id(cat); have = {r.get("function_id"): r for r in tf.get("rows") or []}
    pc = pc or tf.get("pc_key")
    for i in by:
        if i not in have: F.append("function %s has no transfer row" % i)
    for i in have:
        if i not in by: F.append("transfer row %s is not in the catalog" % i)
    for i, row in have.items():
        if i not in by: continue
        vw = verdict_word(row.get("verdict"))
        if not vw: F.append("row %s has an empty verdict" % i); continue
        if vw not in VERDICT_WORDS: F.append("row %s: verdict %r is not one of %s" % (i, row.get("verdict"), ", ".join(VERDICT_WORDS))); continue
        if row.get("state") == "OPEN": F.append("row %s is OPEN: its trigger fired (%s); give it a new verdict (R7)" % (i, row.get("trigger") or row.get("verdict")))
        reason = str(row.get("reason") or "")
        if re.search(r"another pc", reason, re.I) and row.get("from_pc_key") and row.get("from_pc_key") == pc:
            F.append("row %s: the reason says 'another PC' but both pc_key values are equal (%s): refused (4.4 item 7)" % (i, str(pc)[:40]))
        if vw in ("N/A", "NOT-ACTIVE"):
            ax = by[i]["axis_class"]
            if vw == "N/A" and ax == 1: F.append("row %s is AXIS 1: N/A is never allowed; the weakest verdict is NOT-ACTIVE(condition) (4.4 item 4)" % i)
            sg = row.get("sign") or {}
            sides = {str(x.get("side")) for x in sg.get("lines_read") or []}
            if not (sg.get("name") and sg.get("time") and len(sides) >= 2):
                F.append("row %s: %s needs a sign with name, time and lines read on both sides (old engine and new engine) (4.4 item 6)" % (i, vw))
            if vw == "N/A" and ax == 2:
                mf = row.get("manifest") or {}
                if not (mf.get("field") and mf.get("op") in ("lacks", "equals") and "value" in mf): F.append("row %s: N/A has no manifest field check (field, op lacks|equals, value)" % i)
                elif manifest is None: F.append("row %s: N/A names manifest field %s but no manifest file is given to compare" % (i, mf.get("field")))
                else:
                    cur = manifest.get(mf["field"]); ok = (mf["value"] not in (cur or [])) if mf["op"] == "lacks" else (cur == mf["value"])
                    if not ok: F.append("row %s: manifest field %s is %r; the N/A reason (%s %r) is false" % (i, mf["field"], cur, mf["op"], mf["value"]))
            if vw == "NOT-ACTIVE":
                trig = row.get("trigger") or (re.search(r"\((.*)\)", str(row.get("verdict"))) or [None, ""])[1]
                if not cond_parts(trig): F.append("row %s: NOT-ACTIVE needs a trigger condition like 'exp_host == 0' (4.4 item 5)" % i)
    return F


def transfer_triggers(tf, cat, records):
    """evaluate the trigger of each NOT-ACTIVE row on trace records (T9 / T10 rows): a false condition sets state OPEN. Returns the lines."""
    out = []; al = (cat.get("vocab") or {}).get("counter_alias", {})
    for row in tf.get("rows") or []:
        if verdict_word(row.get("verdict")) != "NOT-ACTIVE" or row.get("state") == "OPEN": continue
        trig = row.get("trigger") or (re.search(r"\((.*)\)", str(row.get("verdict"))) or [None, ""])[1]; cp = cond_parts(trig)
        if not cp: continue
        val = counter_value(records, cp[0], al); ok = cond_true(cp, val)
        if ok is False:
            row["state"] = "OPEN"; row["opened_by"] = "%s = %s" % (cp[0], val)
            out.append("TRIGGER: row %s NOT-ACTIVE(%s) is now OPEN: counter %s = %s" % (row["function_id"], trig, cp[0], val))
    return out


# --- the base set and the applied-base record (RCA 4.1 A2) -------------------------------------------------------------------
def pc_slug(pc): return re.sub(r"[^A-Za-z0-9]+", "-", str(pc)).strip("-")[:48] or "pc"


def base_make(cat, tf, calib, model, pc):
    """the base set of a model and a PC: each USE / CONSOLIDATE function ON with a value that has a source for THIS pc; the rest OFF with a reason"""
    on, off, lines = [], [], []
    by = {r.get("function_id"): r for r in tf.get("rows") or []}
    cvals = (calib or {}).get("values") or {}; cpc = (calib or {}).get("pc_key")
    for r in cat["rows"]:
        row = by.get(r["id"]); vw = verdict_word((row or {}).get("verdict"))
        if not row or not vw: off.append((r["id"], "no verdict in the transfer table")); continue
        if vw == "PORT": off.append((r["id"], "PORT task: not applied until the function runs on this model")); continue
        if vw in ("NOT-ACTIVE", "N/A"): off.append((r["id"], "%s: %s" % (vw, row.get("reason") or row.get("trigger"))) ); continue
        sets, bad = [], None
        for b in r.get("base") or []:
            val = b.get("value")
            if b.get("pc_dependent"):
                c = cvals.get(b["switch"])
                if cpc != pc or not c or not c.get("source") or "value" not in c: bad = "no calibration value with a source for pc %s (switch %s)" % (str(pc)[:40], b["switch"]); break
                val = c["value"]
            sets.append((b["switch"], val))
        if bad: off.append((r["id"], bad)); continue
        on.append((r["id"], sets))
    lines.append("# BASE-SET model=%s pc=%s catalog=%s" % (model, pc, cat_sha()[:16] if os.path.isfile(CATALOG) else "?"))
    for i, sets in on:
        lines.append("# ON %s" % i)
        for s, v in sets: lines.append("%s=%s" % (s, v) if not s.startswith("--") else "# arg %s %s" % (s, v))
    for i, why in off: lines.append("# OFF %s: %s" % (i, why))
    return on, off, lines


def applied_base_load(path):
    with open(path, encoding="utf-8") as f: return json.load(f)


def applied_base_problems(ab_path, set_file, gap_id, fids, cat=None):
    """R9 / R10 facts for one brief: (r9 reason or None, [r10 reasons])"""
    try: ab = applied_base_load(ab_path)
    except (OSError, ValueError, TypeError): return ("no applied-base record %s" % ab_path, [])
    if set_file:
        try: sh = hashlib.sha256(open(set_file, "rb").read()).hexdigest()
        except OSError: return ("the set of record %s is not read" % set_file, [])
        if ab.get("set_sha256") != sh: return ("the applied-base record is older than the set of record (record set %s, set %s)" % (str(ab.get("set_sha256"))[:16], sh[:16]), [])
    gaps = {g.get("id"): g for g in ab.get("gaps") or []}
    if not gap_id or gap_id not in gaps: return ("the record has no gap row %s" % gap_id, [])
    part = gaps[gap_id].get("part"); r10 = []
    for n in ab.get("not_applied") or []:
        if n.get("part") == part: r10.append("function %s as \"not applied\" and the brief works on the same part (%s)" % (n.get("function"), part))
    return (None, r10)


# --- the catalog check (RCA 4.3, 4.5) ---------------------------------------------------------------------------------------
def set_switches(set_file, prefixes):
    names = []
    for ln in open(set_file, encoding="utf-8", errors="replace"):
        m = re.match(r"^([A-Z][A-Z0-9_]+)=", ln)
        if m and any(m.group(1).startswith(p) for p in prefixes): names.append(m.group(1))
    return names


def tree_files(tree):
    for root, dirs, files in os.walk(tree):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "node_modules")]
        for fn in files:
            if fn.endswith(SRC_EXT): yield os.path.join(root, fn)


def in_core_or_device(rel):
    parts = rel.replace("\\", "/").split("/")
    return "core" in parts[:-1] or "device" in parts[:-1]


def catalog_check(cat, set_file=None, tree=None):
    """(faults, info lines). Faults: a row with no id, function, axis class or source; a switch of the set with no row; a getenv name of the
    tree with no row; an AXIS 1 function with two implementations (4.5 items 2 and 5)."""
    F, info = [], []; ids = set(); known = set()
    pref = (cat.get("vocab") or {}).get("switch_prefixes") or ["INK_", "DS4_", "STRATA_"]
    for r in cat.get("rows") or []:
        i = r.get("id")
        if not i or not str(i).startswith("F-"): F.append("row %r has no id of the form F-<AREA>-<NAME>" % i)
        if i in ids: F.append("row id %s is twice" % i)
        ids.add(i)
        if r.get("axis_class") not in (1, 2): F.append("row %s has no axis_class 1 or 2" % i)
        if not r.get("function"): F.append("row %s has no function sentence" % i)
        if not r.get("source"): F.append("row %s has no source line (4.3 'a change by hand needs the source field')" % i)
        known.update(r.get("switches") or [])
        for a in r.get("aliases") or []: known.add(a.upper())
    for n in cat.get("non_function_records") or []: known.add(str(n.get("name", "")).upper())
    info.append("catalog: %d rows, AXIS 1 %d, AXIS 2 %d" % (len(ids), sum(1 for r in cat["rows"] if r.get("axis_class") == 1), sum(1 for r in cat["rows"] if r.get("axis_class") == 2)))
    if set_file:
        sw = set_switches(set_file, pref); miss = [s for s in sw if s not in known]
        for s in miss: F.append("switch %s of the set %s has no catalog row" % (s, os.path.basename(set_file)))
        info.append("set %s: %d switches, %d with no row" % (os.path.basename(set_file), len(sw), len(miss)))
    if tree:
        names = {}; impl = {r["id"]: set() for r in cat["rows"] if r.get("axis_class") == 1}
        for p in tree_files(tree):
            rel = os.path.relpath(p, tree)
            try: text = open(p, encoding="utf-8", errors="replace").read(2000000)
            except OSError: continue
            for m in re.finditer(r"""getenv\(\s*["']([A-Z][A-Z0-9_]+)["']|environ(?:\.get)?\s*[\(\[]\s*["']([A-Z][A-Z0-9_]+)["']""", text):
                n = m.group(1) or m.group(2)
                if any(n.startswith(x) for x in pref): names.setdefault(n, rel)
            for r in cat["rows"]:
                if r.get("axis_class") != 1: continue
                if r["id"] in text or any(re.search(r"(?<![A-Za-z0-9_])" + re.escape(s) + r"(?![A-Za-z0-9_])", text) for s in r.get("switches") or [] if not s.startswith("--") and "=" not in s):
                    impl[r["id"]].add(rel)
        for n, rel in sorted(names.items()):
            if n not in known: F.append("getenv name %s (%s) has no catalog row" % (n, rel))
        two = 0
        for i, fs in sorted(impl.items()):
            core = [f for f in fs if in_core_or_device(f)]; out = [f for f in fs if not in_core_or_device(f)]
            if len(out) > 1 or (core and out):
                two += 1
                F.append("AXIS 1 function %s has %d implementing files (core/device %s; elsewhere %s)" % (i, len(fs), sorted(core), sorted(out)))
        info.append("tree %s: %d getenv names, %d AXIS 1 functions with more than one implementation" % (tree, len(names), two))
    return F, info


# --- command line of the reuse gate ----------------------------------------------------------------------------------------
GATE_HELP = """reuse gate (FABLE-REUSE-RCA.md section 4; 29 Nov 2026):
  library.py catalog --check [--set SETFILE] [--tree DIR] [--catalog FILE]   rows complete; each switch of the set has a row; each getenv name of the
                              tree has a row; no AXIS 1 function with two implementations. Exit 0 = clean, 1 = faults.
  library.py transfer --model M --pc K [--out FILE] [--catalog FILE]        write TRANSFER-<M>.json: one row for each catalog function, verdict empty
  library.py transfer --check FILE [--manifest MANIFEST.json] [--pc K]      exit 0 only when stage 0a is done (4.4 rules 1-8)
  library.py transfer --triggers FILE --records T10.json [--write]          NOT-ACTIVE rows whose condition is false on the records go OPEN
  library.py base --model M --pc K --transfer FILE [--calibration FILE] [--out DIR]   BASE-SET-<M>-<K>.env and the list of the functions that are OFF
  library.py applied-base FILE [--set SETFILE] [--gap ID]                   read an APPLIED-BASE-<M>-<K>.json (R9, R10 facts)
  library.py decide-check SETFILE [--catalog FILE]                          the check that adopter.py decide() runs on a set step (refuses a switch with no row)
"""


def _flag(a, name):
    if name in a: a.remove(name); return True
    return False


def gate_main(cmd, a):
    cpath = opt(a, "--catalog") or CATALOG
    if cmd == "catalog":
        chk = _flag(a, "--check"); sf = opt(a, "--set"); tr = opt(a, "--tree")
        if not chk: print(GATE_HELP); return 2
        cat = cat_load(cpath); F, info = catalog_check(cat, sf, tr)
        for x in info: print(x)
        for x in F: print("FAULT: " + x)
        print("catalog check: %d fault(s); %s" % (len(F), "PASS" if not F else "FAIL")); return 1 if F else 0
    if cmd == "decide-check":
        if not a: print(GATE_HELP); return 2
        cat = cat_load(cpath); F, info = catalog_check(cat, a[0], None)
        miss = [x for x in F if x.startswith("switch ")]
        for x in miss: print("REFUSED: set step: " + x)
        print("decide-check: %s" % ("set step refused: %d switch(es) with no catalog row" % len(miss) if miss else "set step may go on: every switch has a catalog row")); return 3 if miss else 0
    if cmd == "transfer":
        cat = cat_load(cpath)
        if _flag(a, "--check"):
            man = opt(a, "--manifest"); pc = opt(a, "--pc"); f = a.pop(0) if a else None
            if not f: print(GATE_HELP); return 2
            tf = json.load(open(f, encoding="utf-8")); mf = json.load(open(man, encoding="utf-8")) if man else None
            F = transfer_check(tf, cat, pc, mf)
            for x in F: print("FAULT: " + x)
            print("transfer check: %d fault(s); %s" % (len(F), "stage 0a done" if not F else "stage 0a NOT done")); return 1 if F else 0
        trf = opt(a, "--triggers")
        if trf:
            rf = opt(a, "--records"); wr = _flag(a, "--write")
            tf = json.load(open(trf, encoding="utf-8")); txt = open(rf, encoding="utf-8").read()
            try: recs = json.loads(txt)
            except ValueError: recs = [json.loads(x) for x in txt.splitlines() if x.strip().startswith("{")]
            L = transfer_triggers(tf, cat, recs)
            for x in L: print(x)
            if wr and L: json.dump(tf, open(trf, "w", encoding="utf-8", newline="\n"), indent=1, ensure_ascii=False); print("written " + trf)
            print("transfer triggers: %d row(s) opened" % len(L)); return 0
        model = opt(a, "--model"); pc = opt(a, "--pc"); out = opt(a, "--out")
        if not model or not pc: print(GATE_HELP); return 2
        tf = transfer_new(cat, model, pc); tf["catalog_sha256"] = cat_sha(cpath)
        out = out or "TRANSFER-%s.json" % model
        json.dump(tf, open(out, "w", encoding="utf-8", newline="\n"), indent=1, ensure_ascii=False)
        print("transfer: %d rows (one for each catalog function) written to %s; sha256 %s" % (len(tf["rows"]), out, hashlib.sha256(open(out, "rb").read()).hexdigest()[:16])); return 0
    if cmd == "base":
        model = opt(a, "--model"); pc = opt(a, "--pc"); trf = opt(a, "--transfer"); cal = opt(a, "--calibration"); out = opt(a, "--out") or "."
        if not (model and pc and trf): print(GATE_HELP); return 2
        cat = cat_load(cpath); tf = json.load(open(trf, encoding="utf-8")); cb = json.load(open(cal, encoding="utf-8")) if cal else None
        on, off, lines = base_make(cat, tf, cb, model, pc)
        os.makedirs(out, exist_ok=True); p = os.path.join(out, "BASE-SET-%s-%s.env" % (model, pc_slug(pc)))
        open(p, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
        print("base set: %d functions ON, %d OFF; file %s; sha256 %s" % (len(on), len(off), p, hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]))
        for i, why in off: print("OFF %s: %s" % (i, why))
        return 0
    if cmd == "applied-base":
        if not a: print(GATE_HELP); return 2
        f = a.pop(0); sf = opt(a, "--set"); gap = opt(a, "--gap")
        r9, r10 = applied_base_problems(f, sf, gap, [], None)
        if r9: print("R9: " + r9); return 3
        for x in r10: print("R10: " + x)
        print("applied-base: %s" % ("gap %s found; %d function(s) not applied on its part" % (gap, len(r10)))); return 3 if r10 else 0
    print(GATE_HELP); return 2


def selftest():
    import tempfile, shutil
    bad = 0; t = tempfile.mkdtemp()
    try:
        lib = os.path.join(t, "library.json"); rp = os.path.join(t, "q.jsonl")
        d = {"version": "t", "vocab": {"op_alias": {"kv": "kv.placement"}, "keyword_op": {"max-context": "kv.placement"}, "keyword_axis": {"multisession": "multisession"}, "stop_words": ["the"]},
             "rows": [{"id": "a1", "pilot": {"model": "Inkling2"}, "kind": "finding", "operation": "kv.placement", "axis": ["multisession"], "state": "measured", "words": ["kv_dev"], "source": "x:1"},
                      {"id": "b1", "pilot": {"model": "DeepSeek"}, "kind": "lever", "operation": "serving.multi_session", "axis": ["multisession"], "state": "adopted", "words": ["interleave"], "source": "y:2"},
                      {"id": "c1", "pilot": {"model": "DeepSeek"}, "kind": "lever", "operation": "drafting", "axis": ["base"], "state": "loss", "source": "z:3"}]}
        json.dump(d, open(lib, "w")); sha = lib_sha(lib)
        def ck(name, cond):
            nonlocal bad
            print(("ok   " if cond else "FAIL ") + name); bad += 0 if cond else 1
        ck("op alias kv -> kv.placement", [r["id"] for r in run_query(d, op="kv")] == ["a1"])
        ck("axis multisession gives both pilots", sorted(r["id"] for r in run_query(d, axis="multisession")) == ["a1", "b1"])
        ck("words only needs a hit", [r["id"] for r in run_query(d, words=["interleave"])] == ["b1"])
        ck("model puts its pilot first, keeps the other", [r["id"] for r in run_query(d, axis="multisession", model="DeepSeek")] == ["b1", "a1"])
        q, rows = run_fields({"name": "j", "text": "N 2 --max-context 32768 multisession"}, d)
        ck("fields query finds a1", "a1" in [r["id"] for r in rows] and q["ops"] == ["kv.placement"])
        rec = write_receipt({"op": "kv"}, run_query(d, op="kv"), sha, rp)
        ok, why, _ = check_receipt(rec["receipt"], {"a1": "SAME"}, path=rp, lib=lib); ck("receipt + verdicts pass", ok)
        ok, why, _ = check_receipt(rec["receipt"], {}, path=rp, lib=lib); ck("missing verdict refused", not ok and "no verdict" in why)
        ok, why, _ = check_receipt(rec["receipt"], {}, review=True, path=rp, lib=lib); ck("review passes with the receipt alone", ok)
        ok, why, _ = check_receipt("LQ-nothere", {"a1": "SAME"}, path=rp, lib=lib); ck("unknown receipt refused", not ok and "unknown" in why)
        d["rows"].append({"id": "d1", "pilot": {"model": "x"}, "kind": "finding", "operation": "x", "axis": [], "state": "open"}); json.dump(d, open(lib, "w"))
        ok, why, _ = check_receipt(rec["receipt"], {"a1": "SAME"}, path=rp, lib=lib); ck("stale receipt refused", not ok and "stale" in why)
        ck("verdict parser", parse_verdicts("# LIBRARY\nreceipt: LQ-1\na1: SAME keep\n- b1 CONTRADICTED the card\nc1 = maybe") == {"a1": "SAME", "b1": "CONTRADICTED"})
        # lib-2: the question form
        d2 = {"version": "t2", "vocab": {"ask_stop_words": ["the", "is", "what", "on", "my", "we", "it", "a", "of", "for"], "hook_skip_prefix": ["REDACTED loop"]}, "rows": [
            {"id": "intent-9", "kind": "intent", "state": "record", "title": "INTENT 9 Mo on the two items", "effect": {"text": '"yes for both things on my plate"'}, "source": "docs/INTENT.md:9", "text": "class B levers may be adopted before the quality tests", "see": "dec-9"},
            {"id": "dec-9", "kind": "decision", "state": "adopted", "title": "class B adoption does not wait for Mo", "source": "docs/INTENT.md:9", "words": ["class b"], "see": "intent-9"},
            {"id": "old-1", "kind": "rule", "state": "record", "title": "keep the card busy overnight filler jobs", "source": "memory/old.md:1", "superseded_by": "new-1"},
            {"id": "new-1", "kind": "rule", "state": "record", "title": "minimum card time: no filler jobs for an idle card overnight", "source": "memory/new.md:1"},
            {"id": "log-1", "kind": "log", "state": "record", "title": "13:10 the queue ran the smoke job", "source": "RESUME-HERE.md:5"}] +
            [{"id": "pad-%d" % i, "kind": "note", "state": "record", "title": "pad row %d about the kernel trace" % i, "source": "x.md:%d" % i} for i in range(40)]}
        ids = lambda txt: [r["id"] for _, r, _ in run_ask(d2, txt)]
        ck("ask: the words of a prompt find the INTENT line", ids("What is on my plate")[:1] == ["intent-9"])
        ck("ask: a linked home row is printed once", ids("what is on my plate for class b levers quality tests").count("dec-9") + ids("what is on my plate for class b levers quality tests").count("intent-9") == 1)
        ck("ask: a superseded row ranks under the row that replaces it", ids("filler jobs overnight for the card")[:1] == ["new-1"])
        ck("ask: no row for a prompt with no rare word", ids("Fix it") == [] and ids("Where are we") == [])
        json.dump(d2, open(lib, "w")); sha2 = lib_sha(lib)
        blk, rec2, got = ask_block(d2, "what is on my plate", sha2, budget=400, rpath=rp)
        ck("ask: the block is under the byte budget and has file:line", 0 < len(blk.encode("utf-8")) <= 400 and "docs/INTENT.md:9" in blk and rec2["receipt"] in blk)
        blk, _, _ = ask_block(d2, "what is on my plate", sha2, budget=60, receipt=False)
        ck("ask: nothing is printed when no row fits the budget", blk == "")
        ok, why = stop_check("Status: all lanes run. I propose a new lever job.", rpath=rp, lib=lib); ck("stop-check: a proposal with no receipt is named", not ok)
        ok, why = stop_check("I propose TM1. Record: MS-NOTES.md:51 gives the limit.", rpath=rp, lib=lib); ck("stop-check: file:line passes", ok)
        ok, why = stop_check("I propose TM1 (receipt %s)." % rec2["receipt"], rpath=rp, lib=lib); ck("stop-check: a fresh receipt passes", ok)
        ok, why = stop_check("The build passed.", rpath=rp, lib=lib); ck("stop-check: other text passes", ok)
        # ret-2 (RETR-FIX): the synonym map, the pilot weight, the auto receipt
        d3 = {"version": "t3", "vocab": {"ask_stop_words": ["the", "is", "what", "for", "me", "mo", "a"], "hook_skip_prefix": [],
              "ask_synonyms": [{"when": ["held for me"], "add": "what waits for Mo, decided pilot report"}],
              "ask_pilot": {"model": "PilotB", "other_markers": {"PilotA": ["pilota"]}}}, "rows": [
            {"id": "sec7-1", "kind": "note", "ingest": True, "state": "record", "pilot": {"model": "PilotB"}, "title": "REPORT [7. What waits for Mo]: decided items of the pilot report", "text": "what waits for mo decided pilot report", "source": "r.md:7"},
            {"id": "lev-a", "kind": "lever", "state": "open", "pilot": {"model": "PilotA"}, "title": "draft policy host", "words": ["draft"], "source": "a.md:1", "text": "draft policy host cpu side pc"},
            {"id": "lev-b", "kind": "lever", "state": "open", "pilot": {"model": "PilotB"}, "title": "draft policy host", "words": ["draft"], "source": "b.md:1", "text": "draft policy host cpu side pc"}] +
            [{"id": "p3-%d" % i, "kind": "note", "ingest": True, "state": "record", "pilot": {"model": "PilotB"}, "title": "pad %d kernel trace" % i, "text": "pad kernel trace %d" % i, "source": "x.md:%d" % i} for i in range(40)]}
        ids3 = lambda txt: [r["id"] for _, r, _ in run_ask(d3, txt)]
        ck("ask: a synonym phrase finds the record of another wording", ids3("What is held for me")[:1] == ["sec7-1"])
        sc = {r["id"]: s for s, r, _ in run_ask(d3, "draft policy host cpu side pc")}; sc2 = {r["id"]: s for s, r, _ in run_ask(d3, "draft policy host cpu side pc pilota")}
        ck("ask: a row of the other pilot ranks under the same row of the asking pilot", sc.get("lev-b", 0) > sc.get("lev-a", 0) and sc2.get("lev-a", 0) > sc.get("lev-a", 0))
        _, rec3, _ = ask_block(d3, "What is held for me", "x" * 64, receipt=True, rpath=rp)
        json.dump(d3, open(lib, "w")); ok, why, _ = check_receipt(rec3["receipt"], {}, review=True, path=rp, lib=lib); ck("an auto receipt of ask is refused as a lane receipt", not ok and "auto receipt" in why)
    finally:
        shutil.rmtree(t, ignore_errors=True)
    print("library selftest: %d bad" % bad); return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
