#!/usr/bin/env python3
"""job_lint.py - the static lint of a card or build job before qadd and before any dry run (desk\\reuse28, 28 Nov 2026). ASD-STE100.
Mo, 28 Nov 2026: "I want to see progress and it needs to be reusable we can't go through this on the next pilot".
No PC or model constant is in this file (STANDING-RULES rule 7): the dry variable is an option (default INK_DRY, the variable that
qadd G11 sets, qadd.py v3.3 line 611); every path is an argument.

  job_lint.py script FILE.sh [--dry-var NAME]   a job script (the SCRIPT of a fields file; qadd runs it as "bash SCRIPT")
  job_lint.py prep FILE.sh                      a prep script (the ROWS list and the LEVER row-count line)
  job_lint.py fields F1.json [F2.json ...] [--map BOXPREFIX=DESKPREFIX ...]   one group of fields files (all or none)
  job_lint.py cmd "COMMAND LINE"                an ad hoc command (an ssh line, a dry run line) before it runs
  job_lint.py prestage TAR FIELDS.json --rehearse R.json --set SET --joblib DIR [--gap G] [--qadd Q] [--timed F] [--intruders F]
                     [--build-pass F] [--map A=B] [--catalog F] [--receipts F] [--library F] [--applied-base F] [--counter F] [--only-line 7]
                     the one check before every stage (RWR 5b, 7 lines; exit 0 PASS, 3 REFUSED). Line 7 REUSE (29 Nov, RCA 4.2.2): each new
                     lever of the tar has a fresh reuse receipt; WARN for the first 3 jobs that have a new lever, then REFUSED (counter file).
  job_lint.py --selftest
(29 Nov 2026, desk/inkling2/EXIT/joblib: the prestage subcommand is new; every other line of this file is the desk/reuse28 copy
 sha16 3b358c78e6847379 that the box qadd v3.2.1 runs beside it.)

Exit 0 = PASS (WARN lines may show). Exit 2 = REFUSED (one "REFUSED: ..." line for each fault). Exit 3 = input fault.

What it refuses (the 28 Nov faults, SESSION-SYNC.md lines 25, 28, 39; memory inkling2-pilot-lessons.md:37-38):
  D1 a job script that never reads the dry variable (qadd G11 runs it with INK_DRY=1 for 60 s: it runs for real; the DeepSeek
     build job-build-ds4-onecore1.sh left a branch and a worktree, SESSION-SYNC.md:28)
  D2 a job script whose dry branch has no "exit 0" (the dry run goes on into the real steps)
  D3 a job script that reads a dry name that qadd does not set (DRY=1 is not INK_DRY: ink_b96_all3.sh ran outside the queue,
     SESSION-SYNC.md:39), or sets its own DRY from a name other than INK_DRY / ROUND_DRY
  K1 pkill -f / pgrep -f with a pattern that can match its own command line (07:44 ssh exit 255, 12:44 exit 143): the pattern
     must hold a one-character class such as "[s]trata" (memory inkling2-pilot-lessons.md:16), or use -x
  P1 a prep whose LEVER row-count literal differs from the word count of its ROWS list (prep97 from the prep94 form: 6 vs 4,
     SESSION-SYNC.md:25)
  F1 a fields text with an apostrophe (qadd.py v3.3 line 312 refuses it; one refused line of a group put the next line out of
     order, SESSION-SYNC.md:28); F2 "${" in a field (qadd line 310); F3 ADOPTED_SET_VERSION in a field (qadd line 309)
  C1 a command line that sets a dry name other than the dry variable before bash (DRY=1 bash x.sh)
"""
import json, os, re, sys, tempfile

DRY_ALLOWED_SOURCES = ("INK_DRY", "ROUND_DRY")      # qadd.py v3.3 line 611 sets both
ARG_FLAGS = {"-P", "-u", "-U", "-g", "-G", "-s", "-t", "-d", "--signal", "--parent", "--euid", "--uid", "--group", "--session",
             "--terminal", "--delimiter", "--pidfile", "-F", "--ns", "--nslist"}


class Lint:
    def __init__(self): self.refused, self.warns, self.info = [], [], []
    def refuse(self, s): self.refused.append(s)
    def warn(self, s): self.warns.append(s)
    def ok(self, s): self.info.append(s)
    def report(self, what):
        for w in self.warns: print("WARN: " + w)
        for r in self.refused: print("REFUSED: " + r)
        if self.refused: print("RESULT %s: REFUSED (%d fault(s))" % (what, len(self.refused))); return 2
        print("RESULT %s: PASS%s" % (what, (" (" + "; ".join(self.info) + ")") if self.info else "")); return 0


def code_lines(text):
    """(line number, line) of each line that is not a comment line"""
    for n, l in enumerate(text.splitlines(), 1):
        s = l.strip()
        if s and not s.startswith("#"): yield n, l


# ---- K1: pkill / pgrep -f ------------------------------------------------------------------------------------------------
KILL_RX = re.compile(r"(?<![\w./-])(pkill|pgrep)(?=\s)")
SELF_SAFE = re.compile(r"\[[^\]\[\\]\]")        # a one-character class: "[s]trata" cannot match the text "[s]trata"

def kill_uses(line):
    """each pkill / pgrep use in one line: (tool, flags, pattern)"""
    out = []
    for m in KILL_RX.finditer(line):
        rest, flags, pat, i = line[m.end():], [], None, 0
        while True:
            while i < len(rest) and rest[i] in " \t": i += 1
            if i >= len(rest) or rest[i] in ";|&)\n": break
            if rest[i] == "-":
                j = i
                while j < len(rest) and rest[j] not in " \t;|&)": j += 1
                tok = rest[i:j]; flags.append(tok); i = j
                if tok in ARG_FLAGS:                       # the flag takes the next word
                    while i < len(rest) and rest[i] in " \t": i += 1
                    while i < len(rest) and rest[i] not in " \t;|&)": i += 1
                continue
            q = rest[i]
            if q in "\"'":
                j = rest.find(q, i + 1); pat = rest[i + 1:j if j > 0 else len(rest)]
            else:
                j = i
                while j < len(rest) and rest[j] not in " \t;|&)": j += 1
                pat = rest[i:j]
            break
        out.append((m.group(1), flags, pat))
    return out

def full_match_flag(flags):
    for f in flags:
        if f in ("--full",): return True
        if f.startswith("-") and not f.startswith("--") and not re.match(r"^-\d+$", f) and "f" in f[1:] and f[1:].isalpha():
            if f[1:].upper() != f[1:]:          # -f, -af, -fc ... (not a signal name such as -TERM)
                return True
    return False

def check_kill(lint, where, line):
    for tool, flags, pat in kill_uses(line):
        if not full_match_flag(flags): continue
        if "-x" in flags or "--exact" in flags: continue
        if pat and SELF_SAFE.search(pat): continue
        if self_safe_rx(pat, line): continue          # deploy0130 B3: the regex cannot match its own text or its line
        lint.refuse("%s: K1: %s %s %r: the pattern can match the command line of this command itself (pkill -f stopped its own "
                    "ssh at 07:44 and its own shell at 12:44 on 28 Nov). Use a one-character class, e.g. %r, or %s -x NAME"
                    % (where, tool, " ".join(flags), pat, bracket(pat), tool))

def self_safe_rx(pat, line):
    """deploy0130 B3: True when the pattern, read as a regex, matches neither its own text nor the text of its line (the quotes
    out). Then pgrep / pkill -f cannot match the command line that holds it. A shell expansion ($, `) is not known: False."""
    if not pat or "$" in pat or "`" in pat: return False
    try: rx = re.compile(pat)
    except re.error: return False
    return not rx.search(pat) and not rx.search(line.replace("'", "").replace('"', ""))

def bracket(p):
    if not p: return "[s]trata"
    for i, c in enumerate(p):
        if c.isalnum(): return p[:i] + "[" + c + "]" + p[i + 1:]
    return p


# ---- D1-D3: the dry variable --------------------------------------------------------------------------------------------
def dry_names_read(text):
    return set(re.findall(r"\$\{?([A-Z][A-Z0-9_]*DRY[A-Z0-9_]*|DRY)\b", text))

def dry_assigns(text):
    """NAME -> list of (line, value) for each assignment of a *DRY* name"""
    out = {}
    for n, l in code_lines(text):
        for m in re.finditer(r"(?:^|[\s;(])(?:local\s+|export\s+|readonly\s+)?([A-Z][A-Z0-9_]*DRY[A-Z0-9_]*|DRY)=(\"[^\"]*\"|'[^']*'|\S*)", l):
            out.setdefault(m.group(1), []).append((n, m.group(2)))
    return out

DRY_EXIT = re.compile(r"\b(exit|return)\s+0\b")      # deploy0130 B2: "return 0" ends a function's dry branch (lever_batch.py:555-562)

def dry_branch_lines(text, names):
    """deploy0130: the line numbers (1-based) of each line that tests a dry name, and of the if-block that such a line opens"""
    lines = text.splitlines(); out = set()
    ref = re.compile(r"\$\{?(%s)\b" % "|".join(re.escape(x) for x in sorted(names))) if names else None
    if not ref: return out
    for i, l in enumerate(lines):
        s = l.strip()
        if s.startswith("#") or not ref.search(l): continue
        out.add(i + 1)
        if re.search(r"\bthen\s*$", s) or re.search(r";\s*then\b", s):
            depth = 0
            for k in range(i, min(len(lines), i + 400)):
                t = lines[k].strip()
                if t.startswith("#"): continue
                out.add(k + 1)
                if re.search(r"(^|[;\s])if\s", t): depth += len(re.findall(r"(^|[;\s])if\s", t))
                depth -= len(re.findall(r"(^|[;\s])fi\b", t))
                if depth <= 0 and k > i: break
    return out

NEGATED = re.compile(r"!=|\s-ne\s|\[\[?\s*!|!\s*\[")
QUOTED = re.compile(r"'[^']*'|\"(?:\\.|[^\"\\])*\"")
def _unquoted(t): return QUOTED.sub(lambda m: " " * len(m.group(0)), t)      # the same length: a word in quotes is no shell word

IF_TOK = re.compile(r"(?:^|(?<=[\s;]))(if|then|elif|else|fi)\b|\b(?:exit|return)\s+0\b")

def _if_dry_exit(lines, i, ref):
    """deploy0130 W1: an if-statement that opens on line i and tests a dry name: True when an exit 0 / return 0 is in its DRY
    path (the then-part of a positive test, the else-part of a negated test); nested ifs inside a part count with that part."""
    depth, part, neg, cond = 0, None, False, ""
    for k in range(i, min(len(lines), i + 400)):
        t = _unquoted(lines[k])
        if t.strip().startswith("#"): continue
        pos = 0
        for m in IF_TOK.finditer(t):
            w = m.group(1)
            if depth == 0 and w != "if": continue
            if w == "if":
                depth += 1
                if depth == 1: part, pos = "cond", m.end()
            elif w == "then" and depth == 1 and part == "cond":
                cond += t[pos:m.start()]; neg = bool(NEGATED.search(cond)); part = "then"
            elif w in ("else", "elif") and depth == 1: part = "else"
            elif w == "fi":
                depth -= 1
                if depth == 0: return False
            elif w is None and part in ("then", "else") and depth >= 1:
                if (part == "then") != neg: return True
        if part == "cond": cond += t[pos:] + " "; pos = 0
    return False

def dry_exit_found(text, names):
    lines = text.splitlines()
    ref = re.compile(r"\$\{?(%s)\b" % "|".join(re.escape(x) for x in sorted(names))) if names else None
    if not ref: return False
    for i, l in enumerate(lines):
        s = l.strip()
        if s.startswith("#") or not ref.search(l): continue
        u = _unquoted(l); mi = re.search(r"(^|[;\s])if\s", u)
        if mi and ref.search(l[mi.end():]):
            if _if_dry_exit(lines, i, ref): return True           # deploy0130 W1: the dry path of an if-test only
            continue
        m = ref.search(l); rest = u[m.end():]
        a, o = rest.find("&&"), rest.find("||")
        if a >= 0 and (o < 0 or a < o):                            # TEST && ...: the dry path for a positive test
            if not NEGATED.search(u[:m.end() + a]) and DRY_EXIT.search(rest[a:]): return True
        elif o >= 0:                                               # TEST || ...: the dry path only for a negated test (W1, h3)
            if NEGATED.search(u[:m.end() + o]) and DRY_EXIT.search(rest[o:]): return True
        elif DRY_EXIT.search(u): return True                       # no test connector: the old rule of the line (quoted text out)
    return False

ASSIGN_RX = re.compile(r"(?:^|[\s;({])(?:local\s+|export\s+|readonly\s+)?([A-Z][A-Z0-9_]*DRY[A-Z0-9_]*|DRY)=(\"[^\"]*\"|'[^']*'|\S*)")

def passes_switch_on(line, name, value):
    """deploy0130 B1: NAME=VALUE in this line is a command prefix (an env word before a command): ROUND_DRY=1 bash round.sh"""
    for m in ASSIGN_RX.finditer(line):
        if m.group(1) != name or m.group(2) != value: continue
        rest = line[m.end():]
        if rest[:1] in (" ", "\t") and rest.strip() and rest.strip()[0] not in ";&|)}#": return True
    return False

def lint_script(path, dry_var="INK_DRY", lint=None):
    lint = lint or Lint()
    try: text = open(path, encoding="utf-8", errors="replace").read()
    except OSError as e: lint.refuse("%s: cannot read: %s" % (path, e)); return lint
    reads, assigns = dry_names_read(text), dry_assigns(text)
    if dry_var not in reads:
        lint.refuse("%s: D1: the script never reads %s. qadd G11 runs every build / gate / trace / round script with %s=1 for "
                    "60 s, so this script runs for real (SESSION-SYNC.md:28). Add: DRY=${%s:-0} and an early "
                    "'[ \"$DRY\" = 1 ] && { echo \"DRY  end: nothing ran\"; exit 0; }' before the first real step"
                    % (path, dry_var, dry_var, dry_var))
    sourced = {dry_var}
    def reads_src(v, names): return bool(re.search(r"\$\{?(%s)\b" % "|".join(re.escape(x) for x in sorted(names)), v))
    grow = True
    while grow:            # deploy0130 B1: a fixed point (ROUND_DRY=$DRY with DRY=${INK_DRY:-0} is sourced too)
        grow = False
        for name, rows in assigns.items():
            if name not in sourced and any(reads_src(v, sourced | set(DRY_ALLOWED_SOURCES)) for _n, v in rows): sourced.add(name); grow = True
    branch = dry_branch_lines(text, sourced); lines = text.splitlines()
    for name, rows in assigns.items():
        if name == dry_var: continue
        for n, v in rows:
            if reads_src(v, sourced | set(DRY_ALLOWED_SOURCES)): continue
            if name in DRY_ALLOWED_SOURCES and v.strip("\"'") == "1" and (n in branch or passes_switch_on(lines[n - 1], name, v)):
                continue       # deploy0130 B1: the dry switch passed on to a sub-call in the dry branch, or as a command prefix
            lint.refuse("%s:%d: D3: %s=%s is a dry switch of its own: the caller sets %s, so a dry run of the queue never "
                            "reaches it. Set it from %s: %s=${%s:-0}" % (path, n, name, v, dry_var, dry_var, name, dry_var))
    for name in sorted(reads - {dry_var} - set(DRY_ALLOWED_SOURCES)):
        if name not in assigns:
            lint.refuse("%s: D3: the script reads $%s, which no caller sets (qadd sets %s and ROUND_DRY). 'DRY=1 bash script' "
                        "ran ink_b96_all3.sh outside the queue on 28 Nov 07:41 (SESSION-SYNC.md:39)" % (path, name, dry_var))
    if dry_var in reads and not dry_exit_found(text, sourced):
        lint.refuse("%s: D2: no 'exit 0' in the dry branch (a line that tests %s and exits 0, or its if-block): the dry "
                    "run goes on into the real steps" % (path, "/".join(sorted(sourced))))
    for n, l in code_lines(text): check_kill(lint, "%s:%d" % (path, n), l)
    for n, l in code_lines(text):      # P2 (architect 30 Nov 00:2x, section 15 (a)): STRATA_ONE_PAIR_LANE is profile data: an OS variable wins over the profile row, so no leg may set it
        if re.search(r"(?<![\^])STRATA_ONE_PAIR_LANE=", l) and "jl_refuse" not in l and "jl_pairlane_env_refuse" not in l:
            lint.refuse("%s:%d: P2: STRATA_ONE_PAIR_LANE=... in a job script: the OS variable wins over the pair profile row (one_core.hpp pass 3); the rates are profile data, written by the J2 job into the pair profile (jl_pair_profile_add)" % (path, n))
    if not lint.refused: lint.ok("dry variable %s read; dry exit found; no self-matching pkill/pgrep -f; no STRATA_ONE_PAIR_LANE in a leg" % dry_var)
    return lint


# ---- P1: the prep row count ---------------------------------------------------------------------------------------------
def lint_prep(path, lint=None):
    lint = lint or Lint()
    text = open(path, encoding="utf-8", errors="replace").read()
    rows = None
    for n, l in code_lines(text):
        m = re.match(r"^\s*ROWS=\"([^\"]*)\"\s*$", l)
        if m: rows = (n, len(m.group(1).split()))
    nrows = None
    for n, l in code_lines(text):
        m = re.match(r"^\s*NROWS=(\d+)\s*$", l)
        if m: nrows = (n, int(m.group(1)))
        elif re.match(r"^\s*NROWS=", l): nrows = (n, "computed")
    hits = []
    for n, l in code_lines(text):
        for m in re.finditer(r"grep -c ['\"]\^LEVER\|['\"][^\]]*?\)\"?\s*(?:=|-eq)\s*\"?(\$\{?NROWS\}?|\d+)\"?\s*\]", l):
            hits.append((n, m.group(1)))
    if not hits:
        lint.warn("%s: no 'grep -c ^LEVER|' count line found: the row count is not checked by the prep" % path)
        return lint
    if rows is None:
        lint.warn("%s: no one-line ROWS=\"...\" list: the count line cannot be checked against it" % path)
        return lint
    for n, v in hits:
        if v.isdigit():
            if int(v) != rows[1]:
                lint.refuse("%s:%d: P1: the count line wants %s LEVER rows, but ROWS (line %d) holds %d rows (the prep97 fault: a "
                            "form copied from prep94 kept 6 for 4 rows, SESSION-SYNC.md:25). Use NROWS=$(echo $ROWS | wc -w)"
                            % (path, n, v, rows[0], rows[1]))
            else: lint.warn("%s:%d: the count %s is a typed literal (equal to ROWS now); prefer NROWS=$(echo $ROWS | wc -w)" % (path, n, v))
        else:
            if nrows is None: lint.refuse("%s:%d: P1: the count line reads $NROWS, but NROWS is never set" % (path, n))
            elif nrows[1] != "computed" and nrows[1] != rows[1]:
                lint.refuse("%s:%d: P1: NROWS=%d (line %d) but ROWS (line %d) holds %d rows" % (path, n, nrows[1], nrows[0], rows[0], rows[1]))
            elif nrows[1] != "computed": lint.warn("%s:%d: NROWS=%d is a typed literal (equal to ROWS now); prefer NROWS=$(echo $ROWS | wc -w)" % (path, nrows[0], nrows[1]))
    if not lint.refused: lint.ok("ROWS %d rows = the LEVER count line" % rows[1])
    return lint


# ---- F1-F3: fields files ------------------------------------------------------------------------------------------------
def map_path(p, maps):
    for a, b in maps:
        if p == a or p.startswith(a.rstrip("/") + "/"): return b.rstrip("/\\") + p[len(a.rstrip("/")):]
    return p

def lint_fields(paths, maps, dry_var="INK_DRY", lint=None):
    lint = lint or Lint(); names = []
    for fp in paths:
        try: f = json.load(open(fp, encoding="utf-8"))
        except (OSError, ValueError) as e: lint.refuse("%s: not a JSON fields file: %s" % (fp, e)); continue
        if not isinstance(f, dict): lint.refuse("%s: not a JSON object" % fp); continue
        names.append(f.get("name"))
        for k, v in f.items():
            vals = v if isinstance(v, list) else [v]
            for x in vals:
                if not isinstance(x, str): continue
                if k == "text" and "'" in x:
                    lint.refuse("%s: F1: the text holds an apostrophe at %r (qadd.py v3.3 line 312 refuses the line; in a group the "
                                "next line then goes in first, SESSION-SYNC.md:28)" % (fp, x[max(0, x.index("'") - 12):x.index("'") + 12]))
                if "${" in x: lint.refuse("%s: F2: field %s holds ${...} (qadd line 310: systemd-run empties it)" % (fp, k))
                if "ADOPTED_SET_VERSION" in x: lint.refuse("%s: F3: field %s holds ADOPTED_SET_VERSION (qadd line 309)" % (fp, k))
        s = f.get("script")
        if s and maps:
            d = map_path(s, maps)
            if os.path.isfile(d):
                sub = lint_script(d, dry_var)
                for r in sub.refused: lint.refuse("%s (script of %s): %s" % (d, os.path.basename(fp), r))
                for w in sub.warns: lint.warn(w)
            else: lint.warn("%s: script %s is not on the desk at %s: the script lint is not done" % (fp, s, d))
    if len(names) != len(set(names)): lint.refuse("two fields files have the same job name: %s" % names)
    if not lint.refused and len(paths) > 1:
        lint.ok("submit the group one line at a time, in this order, with: qadd.py job FIELDS.json (%s); the box qadd.py has no batch subcommand (28 Nov: qadd.py:868 read batch as a file); read the full qadd output, do not filter it" % ", ".join(os.path.basename(p) for p in paths))
    return lint


# ---- C1 + K1 on a command line ------------------------------------------------------------------------------------------
def lint_cmd(cmd, dry_var="INK_DRY", lint=None):
    lint = lint or Lint()
    for m in re.finditer(r"(?:^|[\s;&|('\"])([A-Z][A-Z0-9_]*DRY[A-Z0-9_]*|DRY)=1\b", cmd):
        if m.group(1) not in (dry_var,) + DRY_ALLOWED_SOURCES:
            lint.refuse("C1: %s=1 is not the dry variable %s: the job scripts read %s (DRY=${%s:-0} overwrites a DRY of the "
                        "caller), so this runs the real job (28 Nov 07:41, SESSION-SYNC.md:39)" % (m.group(1), dry_var, dry_var, dry_var))
    check_kill(lint, "command", cmd)
    if not lint.refused: lint.ok("no wrong dry name, no self-matching pkill/pgrep -f")
    return lint


# ---- self-test ----------------------------------------------------------------------------------------------------------
def selftest():
    T = tempfile.mkdtemp(prefix="job-lint-st-"); n = bad = 0
    def w(name, text):
        p = os.path.join(T, name); open(p, "w", encoding="utf-8", newline="\n").write(text); return p
    def t(cond, what):
        nonlocal n, bad
        n += 1
        if not cond: bad += 1; print("BAD: " + what)
        else: print("ok: " + what)
    good = w("good.sh", "#!/bin/bash\nJOB=${1:?job}; DRY=${INK_DRY:-0}\nleg() {\n  if [ \"$DRY\" = 1 ]; then echo DRY leg; return 0; fi\n  run\n}\n"
                        "[ \"$DRY\" = 1 ] && { echo \"DRY  end: nothing ran; exit 0\"; exit 0; }\npkill -x strata-inkling\n")
    t(not lint_script(good).refused, "a script with DRY=${INK_DRY:-0} and a dry exit passes")
    blk = w("block.sh", "#!/bin/bash\nDRY=${INK_DRY:-0}\nif [ \"$DRY\" = 1 ]; then\n  echo DRY a\n  if [ -f x ]; then echo b; fi\n  echo \"DRY  end\"; exit 0\nfi\nreal\n")
    t(not lint_script(blk).refused, "a dry if-block with a nested if and exit 0 passes")
    nodry = w("nodry.sh", "#!/bin/bash\nset -eu\ngit -C $R branch one/core1-ds4\ngit -C $R worktree add wt/build\nmake\n")
    r = lint_script(nodry).refused
    t(len(r) == 1 and "D1" in r[0], "a script with no INK_DRY read is refused (the DeepSeek build form): " + (r[0][:60] if r else "-"))
    wrong = w("wrongname.sh", "#!/bin/bash\nif [ \"${DRY:-0}\" = 1 ]; then echo dry; exit 0; fi\nreal\n")
    r = lint_script(wrong).refused
    t(any("D1" in x for x in r) and any("D3" in x and "$DRY" in x for x in r), "a script that reads only $DRY is refused (D1 + D3)")
    own = w("own.sh", "#!/bin/bash\nDRY=${INK_DRY:-0}\nDS4_DRY=0\n[ \"$DRY\" = 1 ] && exit 0\n[ \"$DS4_DRY\" = 1 ] && exit 0\nreal\n")
    r = lint_script(own).refused
    t(len(r) == 1 and "DS4_DRY=0" in r[0], "a second dry switch set on its own is refused (D3)")
    noexit = w("noexit.sh", "#!/bin/bash\nDRY=${INK_DRY:-0}\n[ \"$DRY\" = 1 ] && echo \"dry: steps follow\"\nreal\n")
    r = lint_script(noexit).refused
    t(len(r) == 1 and "D2" in r[0], "a dry branch with no exit 0 is refused (D2)")
    kill = w("kill.sh", "#!/bin/bash\nDRY=${INK_DRY:-0}\n[ \"$DRY\" = 1 ] && exit 0\npkill -TERM -f \"strata-inkling --serve.*ink\"\n")
    r = lint_script(kill).refused
    t(len(r) == 1 and "K1" in r[0] and "pkill" in r[0], "pkill -TERM -f with a plain pattern is refused (K1)")
    pl = w("pairlane.sh", "#!/bin/bash\nJOB=${1:?job}; DRY=${INK_DRY:-0}\nrun() { echo \"$*\"; }\nrun STRATA_ONE_PAIR_LANE=1,2,3,4,5,6,7 leg\n[ \"$DRY\" = 1 ] && { echo \"DRY  end: nothing ran\"; exit 0; }\n")
    r = lint_script(pl).refused
    t(len(r) == 1 and "P2" in r[0], "P2: a leg that sets STRATA_ONE_PAIR_LANE is refused")
    pl2 = w("pairlane2.sh", "#!/bin/bash\nJOB=${1:?job}; DRY=${INK_DRY:-0}\n# STRATA_ONE_PAIR_LANE=x in a comment is fine\ncase \" $* \" in *\" STRATA_ONE_PAIR_LANE=\"*) jl_refuse no ;; esac\n[ \"$DRY\" = 1 ] && { echo \"DRY  end: nothing ran\"; exit 0; }\n")
    t(not lint_script(pl2).refused, "P2: a comment and the refusal case of the library are not refused")
    safe = w("safe.sh", "#!/bin/bash\nDRY=${INK_DRY:-0}\n[ \"$DRY\" = 1 ] && exit 0\npkill -TERM -f \"[s]trata-inkling --serve.*ink\"\npgrep -af \"chec[k]:\" || true\n# pkill -f anything in a comment\n")
    t(not lint_script(safe).refused, "pkill -f / pgrep -af with a one-character class pass; a comment line is not read")
    t(bool(lint_cmd("ssh ci-host 'pkill -f \"grep -h ink-e2\" ; D=/data/x; ls $D'").refused), "the 07:44 ssh line (pkill -f \"grep -h ink-e2\") is refused")
    t(bool(lint_cmd("ssh ci-host 'pkill -P 2460720; pkill -TERM -f \"strata-inkling --serve.*ink\"'").refused), "pkill -P N then pkill -TERM -f PATTERN is refused")
    t(not lint_cmd("ssh ci-host 'pkill -P 2460720; pgrep -x strata-inkling'").refused, "pkill -P N and pgrep -x pass")
    t(bool(lint_cmd("DRY=1 bash /data/apps/inkling2/batch96/ink_b96_all3.sh ink-b96all3-1").refused), "the 07:41 line DRY=1 bash ... is refused (C1)")
    t(not lint_cmd("INK_DRY=1 bash /data/apps/inkling2/batch96/ink_b96_all3.sh ink-b96all3-1").refused, "INK_DRY=1 bash ... passes")
    p94 = "set -u\nROWS=\"df2ms:a t1stage:b df2gv:c msfe2:d\"\n  [ \"$(grep -c '^LEVER|' $L.part)\" = 6 ] || { echo \"GEN FAILED\"; exit 1; }\n"
    r = lint_prep(w("prep-bad.sh", p94)).refused
    t(len(r) == 1 and "6 LEVER rows" in r[0] and "4 rows" in r[0], "a prep with 4 ROWS and the literal 6 is refused (P1)")
    t(not lint_prep(w("prep-eq.sh", p94.replace("= 6 ]", "= 4 ]"))).refused, "a prep with 4 ROWS and the literal 4 passes (WARN)")
    pn = "NROWS=$(echo $ROWS | wc -w)\nROWS=\"a:1 b:2\"\n[ \"$(grep -c '^LEVER|' $L.part)\" = \"$NROWS\" ] || exit 1\n"
    lp = lint_prep(w("prep-n.sh", pn)); t(not lp.refused and not lp.warns, "a prep with a computed NROWS passes with no WARN")
    t(bool(lint_prep(w("prep-n7.sh", "NROWS=7\nROWS=\"a:1 b:2\"\n[ \"$(grep -c '^LEVER|' $L.part)\" = \"$NROWS\" ] || exit 1\n")).refused), "NROWS=7 with 2 ROWS is refused")
    f1 = w("a.fields.json", json.dumps({"name": "j-build", "text": "Mo's words", "script": "/x/build.sh"}))
    f2 = w("b.fields.json", json.dumps({"name": "j-test", "text": "plain text", "script": "/x/test.sh"}))
    r = lint_fields([f1, f2], []).refused
    t(len(r) == 1 and "apostrophe" in r[0], "a group with one apostrophe text is refused as a whole (F1)")
    f3 = w("c.fields.json", json.dumps({"name": "j-c", "text": "x ${HOME} y"}))
    t(any("F2" in x for x in lint_fields([f3], []).refused), "a field with ${ is refused (F2)")
    lf = lint_fields([f2, w("d.fields.json", json.dumps({"name": "j-d", "text": "ok", "script": "/box/good.sh"}))], [("/box", T)])
    t(not lf.refused and "qadd.py job" in " ".join(lf.info) and "qadd.py batch" not in " ".join(lf.info).replace("no batch subcommand", ""), "a good group passes and names the qadd.py job calls (no batch call); the mapped script is linted")
    lf = lint_fields([w("e.fields.json", json.dumps({"name": "j-e", "text": "ok", "script": "/box/nodry.sh"}))], [("/box", T)])
    t(any("D1" in x for x in lf.refused), "a fields file whose mapped script has no INK_DRY read is refused")
    # deploy0130 B1-B3 (review claude-011 section 3): the pilot gate-job forms pass; the old faults stay refused
    b1 = w("b1.sh", "#!/bin/bash\nDRY=${INK_DRY:-0}\nif [ \"$DRY\" = 1 ]; then\n  ROUND_DRY=1 X=2 bash round.sh a b\n  echo \"DRY  end\"; exit 0\nfi\nreal\n")
    t(not lint_script(b1).refused, "B1: ROUND_DRY=1 bash round.sh inside the dry if-block passes (stack9:185 form)")
    b1b = w("b1b.sh", "#!/bin/bash\nDRY=${INK_DRY:-0}\nrung() {\n  [ \"$DRY\" = 1 ] && { ROUND_TASK=x ROUND_DRY=1 bash round.sh a > d.txt; return 0; }\n  bash round.sh a\n}\nrung\n")
    t(not lint_script(b1b).refused, "B1 + B2: [ $DRY = 1 ] && { ... ROUND_DRY=1 bash ...; return 0; } in a function passes (batch9/10/11/28 form)")
    b1c = w("b1c.sh", "#!/bin/bash\nDRY=${INK_DRY:-${ROUND_DRY:-0}}\n[ \"$DRY\" = 1 ] && exit 0\nROUND_DRY=$DRY timeout 60 bash round.sh a\n")
    t(not lint_script(b1c).refused, "B1: ROUND_DRY=$DRY with DRY=${INK_DRY:-${ROUND_DRY:-0}} is the dry switch passed on (c9:60 form)")
    b1n = w("b1n.sh", "#!/bin/bash\nDRY=${INK_DRY:-0}\nROUND_DRY=1\n[ \"$DRY\" = 1 ] && exit 0\nreal\n")
    r = lint_script(b1n).refused
    t(len(r) == 1 and "D3" in r[0] and "ROUND_DRY=1" in r[0], "B1: ROUND_DRY=1 alone on a line outside the dry branch is still refused (D3)")
    b1z = w("b1z.sh", "#!/bin/bash\nDRY=${INK_DRY:-0}\nif [ \"$DRY\" = 1 ]; then\n  ROUND_DRY=0 bash round.sh a\n  exit 0\nfi\n")
    t(any("ROUND_DRY=0" in x for x in lint_script(b1z).refused), "B1: ROUND_DRY=0 bash round.sh in the dry branch is still refused (it runs the sub-call for real)")
    b2 = w("b2.sh", "#!/bin/bash\nDRY=${INK_DRY:-0}\ndump() {\n  if [ \"$DRY\" = 1 ]; then echo \"DRY dump\"; return 0; fi\n  real\n}\nrow() {\n  dump a\n  [ \"$DRY\" = 1 ] && { echo \"DRY row\"; return 0; }\n  cmp a b\n}\nrow\n")
    t(not lint_script(b2).refused, "B2: dry branches in functions that end with return 0 pass (one26s_id:38,45 form)")
    b2n = w("b2n.sh", "#!/bin/bash\nDRY=${INK_DRY:-0}\nf() {\n  [ \"$DRY\" = 1 ] && echo \"dry\"\n  return 0\n}\nf\nreal\n")
    t(any("D2" in x for x in lint_script(b2n).refused), "B2: a return 0 that is not in the dry branch does not count (D2 still refused)")
    b3 = w("b3.sh", "#!/bin/bash\nDRY=${INK_DRY:-0}\n[ \"$DRY\" = 1 ] && exit 0\neng() { pgrep -f '/engine/[^ ]*/strata[^ ]* --serve'; }\npgrep -f 'serve\\.server' > /dev/null && echo x\n")
    t(not lint_script(b3).refused, "B3: pgrep -f '/engine/[^ ]*/strata[^ ]* --serve' and 'serve\\.server' pass (b47:75,81 form): the regex cannot match its own text")
    b3n = w("b3n.sh", "#!/bin/bash\nDRY=${INK_DRY:-0}\n[ \"$DRY\" = 1 ] && exit 0\npkill -f \"$PAT\"\npgrep -f 'strata.*serve'\n")
    r = lint_script(b3n).refused
    t(len(r) == 2 and all("K1" in x for x in r), "B3: pkill -f \"$PAT\" (not known) and pgrep -f 'strata.*serve' (matches itself) are still refused (K1)")
    # deploy0130 W1 (re-review claude-017 section 1): the D2 false-PASS forms h1 and h3 are refused; h2 is the known limit
    h1 = w("h1.sh", "#!/bin/bash\nDRY=${INK_DRY:-0}\n[ \"$DRY\" = 1 ] || make_branch || exit 3\ngit worktree add /tmp/x\n")
    t(any("D2" in x for x in lint_script(h1).refused), "W1 h1: [ $DRY = 1 ] || make_branch || exit 3, then git worktree add: refused (D2); || exit N is no dry exit")
    h3 = w("h3.sh", "#!/bin/bash\nDRY=${INK_DRY:-0}\nf() {\n  [ \"$DRY\" = 1 ] || return 0\n  real\n}\nf\n")
    t(any("D2" in x for x in lint_script(h3).refused), "W1 h3: [ $DRY = 1 ] || return 0, then real: refused (D2); the return 0 is on the real path")
    h2 = w("h2.sh", "#!/bin/bash\nDRY=${INK_DRY:-0}\nf() { [ \"$DRY\" = 1 ] && { echo dry; return 0; }; real; }\nf\nrm -rf /tmp/junk\n")
    t(not lint_script(h2).refused, "W1 h2 KNOWN LIMIT (claude-017 section 1): a dry return 0 in a function, then an unguarded top-level command, passes; "
      "the G11 dry run (step 3) still runs it")
    neg = w("neg.sh", "#!/bin/bash\nDRY=${INK_DRY:-0}\n[ \"$DRY\" != 1 ] || exit 0\nreal\n")
    t(not lint_script(neg).refused, "W1: [ $DRY != 1 ] || exit 0 (a negated test) is a dry exit and passes")
    ifn = w("ifn.sh", "#!/bin/bash\nDRY=${INK_DRY:-0}\nif [ \"$DRY\" != 1 ]; then\n  real\n  exit 0\nfi\nreal2\n")
    t(any("D2" in x for x in lint_script(ifn).refused), "W1: exit 0 in the then-part of if [ $DRY != 1 ] (the real path) does not count (D2)")
    ife = w("ife.sh", "#!/bin/bash\nDRY=${INK_DRY:-0}\nif [ \"$DRY\" = 1 ]; then echo d; else real; exit 0; fi\nreal2\n")
    t(any("D2" in x for x in lint_script(ife).refused), "W1: exit 0 in the else-part of if [ $DRY = 1 ] (the real path) does not count (D2)")
    ifo = w("ifo.sh", "#!/bin/bash\nDRY=${INK_DRY:-0}\nif [ \"$DRY\" != 1 ]; then\n  real\nelse\n  echo \"DRY end\"; exit 0\nfi\n")
    t(not lint_script(ifo).refused, "W1: exit 0 in the else-part of if [ $DRY != 1 ] (the dry path) passes")
    print("job_lint selftest: %d checks, %d bad; %s" % (n, bad, "PASS" if bad == 0 else "FAIL"))
    return 0 if bad == 0 else 1


# ---- prestage: the one check before every stage (FABLE-REWORK-REVIEW.md 5b; extension of this file, SR 14: no parallel tool) -----
# job_lint.py prestage TAR FIELDS.json --rehearse REHEARSE.json --set SET_FILE --joblib DIR [--gap GOAL-GAP.json] [--qadd QADD.py]
#                      [--timed FILE] [--intruders FILE] [--build-pass FILE] [--map BOXPREFIX=DESKPREFIX ...]
# Exit 0 = all 6 lines PASS; exit 3 = REFUSED (one "REFUSED: line N ..." row for each reason; every line is checked).
# The 6 lines: 1 REHEARSAL, 2 LIBRARY, 3 SET, 4 TIME, 5 RECORD, 6 SIDE (RWR 5b, its words, item by item in each function below).
LIB_OWN_TEXT = (                    # a job that holds one of these as its own text holds a copy of the library method (RWR 5b line 2)
    (r"^\s*(stop_engine|cleanup|leg_class|card_free|guard_on|guard_off|nvs_on|nvs_off|mw_on|rss_on|jl_[a-z0-9_]+)\s*\(\)\s*\{", "a library function defined in the job"),
    (r"host-profile\s+fans", "the fans form (the library jl_fans_max holds it)"),
    (r"cooler_boost", "the cooler_boost read (jl_fans_max)"),
    (r"NULL_m|SE\s*=\s*S\s*/|a4_verdict|bar_nl", "speed verdict code (score.py holds it, RWR R1)"),
    (r"sys\.excepthook", "a scorer crash hook (score.py --verdict holds it)"),
    (r"echo\s+\"JOB VERDICT", "a JOB VERDICT line of its own (jl_finish writes the one line)"),
)


def _sha(p, n=64):
    import hashlib
    try: return hashlib.sha256(open(p, "rb").read()).hexdigest()[:n]
    except OSError: return None


def _job_script(f, maps):
    """the job script of a fields file: SCRIPT, or args[0] when SCRIPT is a pre-step wrapper (prestep_then.sh)"""
    s = f.get("script") or ""
    if os.path.basename(s) == "prestep_then.sh" and f.get("args"): s = f["args"][0]
    return map_path(s, maps)


def ps_rehearsal(lint, tar_sha, rh_path, f, build_pass):
    """line 1: a rehearse record for this tar sha and the box binary sha; every leg kind ran; every gate and the scorer ran on real
    records; no crash, no missing record, no timeout"""
    try: r = json.load(open(rh_path, encoding="utf-8"))
    except (OSError, ValueError, TypeError) as e: lint.refuse("line 1 REHEARSAL: no rehearse record %s (%s): run the rehearse line in the build window first (RWR R2)" % (rh_path, e)); return None
    # Mo decision E (architect section 122): the record is bound to the library PIN and the BINARY, not to the tar sha (the tar sha is a fact of the record, not a test)
    pins = [str(x) for x in (f.get("args") or [])]
    psh = str(r.get("pin_sha") or "")
    if len(psh) < 16 or psh[:16] not in pins: lint.refuse("line 1 REHEARSAL: the rehearse record is for the library pin %s, this line carries %s" % (psh[:16] or "none", [x for x in pins if re.fullmatch(r"[0-9a-f]{16}", x)] or "none"))
    try: lk = [k for k in json.load(open(f.get("_legs_json"), encoding="utf-8"))["kinds"] if not str(k).startswith("_")]
    except (OSError, ValueError, KeyError, TypeError): lk = []
    miss_k = [k for k in lk if k not in (r.get("kinds") or [])]
    if miss_k: lint.refuse("line 1 REHEARSAL: leg kinds of this line with no rehearsal leg that ended as designed (rc 0): %s" % miss_k)
    if build_pass:
        try: bsha = re.search(r'"binary_sha256":\s*"([0-9a-f]{64})"', open(build_pass, encoding="utf-8").read()).group(1)
        except (OSError, AttributeError): bsha = None
        if not bsha: lint.refuse("line 1 REHEARSAL: the build-pass file %s names no binary sha" % build_pass)
        elif (r.get("binary_sha") or r.get("bin_sha")) != bsha: lint.refuse("line 1 REHEARSAL: the rehearse record ran binary %s, the box binary is %s" % (str(r.get("binary_sha") or r.get("bin_sha"))[:16], bsha[:16]))
    else: lint.refuse("line 1 REHEARSAL: no --build-pass file: the box binary sha is not checked")
    if r.get("kinds_missing"): lint.refuse("line 1 REHEARSAL: leg kinds did not run: %s" % r["kinds_missing"])
    if r.get("timeouts_hit"): lint.refuse("line 1 REHEARSAL: legs ran into a timeout: %s" % r["timeouts_hit"])
    if r.get("missing_records"): lint.refuse("line 1 REHEARSAL: legs with no record: %s" % r["missing_records"])
    sc = r.get("scorer") or {}
    if not sc.get("ran"): lint.refuse("line 1 REHEARSAL: the scorer did not run on the rehearsal records")
    if sc.get("crash"): lint.refuse("line 1 REHEARSAL: the scorer crashed on the rehearsal records: %s" % sc["crash"])
    if not lint.refused: lint.ok("line 1 REHEARSAL PASS (%d leg kinds, scorer %s)" % (len(r.get("kinds_ran") or []), sc.get("word")))
    return r


def ps_library(lint, script, f, joblib_dir):
    """line 2: the job loads the job library at the pinned sha, and holds none of the library functions as its own text"""
    try: text = open(script, encoding="utf-8", errors="replace").read()
    except OSError as e: lint.refuse("line 2 LIBRARY: cannot read the job script %s (%s)" % (script, e)); return
    if not re.search(r'^\s*\.\s+"?\$JL_DIR/joblib\.sh"?', text, re.M): lint.refuse("line 2 LIBRARY: %s does not source $JL_DIR/joblib.sh" % script)
    pin = _sha(os.path.join(joblib_dir, "JOBLIB.SHA256"), 16)
    if not pin: lint.refuse("line 2 LIBRARY: no %s/JOBLIB.SHA256" % joblib_dir)
    elif pin not in [str(x) for x in (f.get("args") or [])]: lint.refuse("line 2 LIBRARY: the fields args do not carry the library pin %s (JOBLIB.SHA256 sha16)" % pin)
    else:
        bad = []
        for line in open(os.path.join(joblib_dir, "JOBLIB.SHA256"), encoding="utf-8"):
            p = line.split()
            if len(p) == 2 and _sha(os.path.join(joblib_dir, p[1].lstrip("*"))) != p[0]: bad.append(p[1])
        if bad: lint.refuse("line 2 LIBRARY: library files differ from JOBLIB.SHA256: %s" % bad)
    for n, l in code_lines(text):
        for rx, what in LIB_OWN_TEXT:
            if re.search(rx, l): lint.refuse("line 2 LIBRARY: %s:%d holds %s: %r" % (script, n, what, l.strip()[:80]))
    if not any(r.startswith("line 2") for r in lint.refused): lint.ok("line 2 LIBRARY PASS (pin %s)" % pin)


def ps_set(lint, script, set_file):
    """line 3: EXP_VER, PKG and the switch list of the job equal the adopted set file now"""
    try: text = open(script, encoding="utf-8", errors="replace").read(); st = open(set_file, encoding="utf-8").read()
    except OSError as e: lint.refuse("line 3 SET: cannot read %s" % e); return
    g = lambda rx, t: (re.search(rx, t, re.M).group(1).strip() if re.search(rx, t, re.M) else None)
    ver, pkg = g(r"^ADOPTED_SET_VERSION=(\S+)", st), g(r"^PKG=(\S+)", st)
    jv, jp, js = g(r"EXP_VER=(\d+)", text), g(r"EXP_PKG=([\w.-]+)", text), g(r"SET_SHA16=([0-9a-f]{16})", text)
    if jv != ver: lint.refuse("line 3 SET: the job has EXP_VER=%s, the set file is version %s" % (jv, ver))
    if jp != pkg: lint.refuse("line 3 SET: the job has EXP_PKG=%s, the set file PKG is %s" % (jp, pkg))
    if js and js != _sha(set_file, 16): lint.refuse("line 3 SET: the job pins set sha16 %s, the set file is %s" % (js, _sha(set_file, 16)))
    have = sorted(set(re.findall(r"^((?:INK|DS4|STRATA_ONE)_[A-Z0-9_]+)=", st, re.M)))
    canon = g(r'^V16CANON="([^"]*)"', text) or g(r'^V\d+CANON="([^"]*)"', text) or ""
    want = sorted(set(re.findall(r"((?:INK|DS4|STRATA_ONE)_[A-Z0-9_]+)=", canon)))
    if want != have: lint.refuse("line 3 SET: the switch names of the job (%d) differ from the set file (%d): job only %s, set only %s" % (len(want), len(have), sorted(set(want) - set(have))[:5], sorted(set(have) - set(want))[:5]))
    if not any(r.startswith("line 3") for r in lint.refused): lint.ok("line 3 SET PASS (v%s, %s, %d switches)" % (ver, pkg, len(have)))


def ps_time(lint, script, f, rh):
    """line 4: each leg timeout and the job timeout come from the rehearsal times x 1.5: the timeouts.env beside the job script holds the
    rehearsal values, and the fields timeout covers the legs of the job (<job>.legs.json beside the fields file: kind -> count)"""
    if rh is None: lint.refuse("line 4 TIME: no rehearse record (line 1)"); return
    te = os.path.join(os.path.dirname(script), "timeouts.env")
    want = {k: int(v) for k, v in (rh.get("timeouts_by_kind_s") or {}).items()}
    if os.path.exists(te):     # a timeouts.env in the tar must be the rehearsal one; else stage_job.sh installs the rehearsal copy after the untar
        have = {m.group(1): int(m.group(2)) for m in re.finditer(r"^JL_TMO_(\w+)=(\d+)", open(te, encoding="utf-8").read(), re.M)}
        if have != want: lint.refuse("line 4 TIME: %s %s is not the rehearsal value %s" % (te, have, want))
    else: lint.ok("line 4: no timeouts.env in the tar: stage_job.sh installs the rehearsal copy beside the job")
    have = want
    lj = f.get("_legs_json")
    try: legs = json.load(open(lj, encoding="utf-8"))["kinds"]
    except (OSError, ValueError, KeyError, TypeError): lint.refuse("line 4 TIME: no legs file %s (kind -> count of the job)" % lj); return
    need = sum(int(n) * have.get(k, 0) for k, n in legs.items()) + int(legs.get("_load_s", 0) if isinstance(legs.get("_load_s"), int) else 0)
    miss = [k for k in legs if not k.startswith("_") and k not in have]
    if miss: lint.refuse("line 4 TIME: leg kinds of the job with no rehearsal time: %s" % miss)
    try: tmo = int(f.get("timeout"))
    except (TypeError, ValueError): lint.refuse("line 4 TIME: the fields file has no timeout"); return
    if tmo < need: lint.refuse("line 4 TIME: the fields timeout %d s is below the sum of the leg timeouts %d s" % (tmo, need))
    if not any(r.startswith("line 4") for r in lint.refused): lint.ok("line 4 TIME PASS (job timeout %d s >= legs %d s)" % (tmo, need))


def ps_record(lint, fp, f, gap, maps):
    """line 5: the lever has a GOAL-GAP row with a part and a predicted size, and the prediction rows pass pred_gate"""
    lev = f.get("lever")
    if lev:
        try: rows = json.load(open(gap, encoding="utf-8"))["levers"]
        except (OSError, ValueError, KeyError, TypeError) as e: lint.refuse("line 5 RECORD: GOAL-GAP %s is not read (%s)" % (gap, e)); rows = []
        norm = lambda s: re.sub(r"[^A-Z0-9]", "", str(s).upper().replace("INK_", "").replace("=1", ""))
        hit = [r for r in rows if norm(r.get("lever")) and (norm(r.get("lever")) in norm(lev) or norm(lev) in norm(r.get("lever")))]
        if not hit: lint.refuse("line 5 RECORD: no GOAL-GAP row for the lever %s (R7)" % lev)
        elif not any(r.get("part") and (r.get("predicted") or r.get("kit_size")) for r in hit):
            lint.refuse("line 5 RECORD: the GOAL-GAP row of %s has no part with a predicted size (keys predicted / kit_size)" % lev)
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("pred_gate_ps", os.path.join(os.path.dirname(os.path.abspath(__file__)), "pred_gate.py"))
        pg = importlib.util.module_from_spec(spec); spec.loader.exec_module(pg)
        import datetime as _dt
        R, _info = pg.check(fp, maps, _dt.datetime.now().astimezone())
        for r in R: lint.refuse("line 5 RECORD: pred_gate: %s" % r)
    except (OSError, ImportError, AttributeError, SyntaxError) as e: lint.refuse("line 5 RECORD: pred_gate.py could not run beside job_lint.py (%s)" % e)
    if not any(r.startswith("line 5") for r in lint.refused): lint.ok("line 5 RECORD PASS%s" % ("" if lev else " (no lever: type %s)" % f.get("type")))


def ps_side(lint, qadd, timed, intruders):
    """line 6: no TIMED mark, and no live row in timed-intruders.jsonl (the same test as qadd side_busy), before the stage"""
    if timed and os.path.exists(timed): lint.refuse("line 6 SIDE: a TIMED mark exists (%s)" % timed)
    if qadd:
        try:
            import importlib.util
            if intruders: os.environ["QADD_INTRUDERS"] = intruders
            spec = importlib.util.spec_from_file_location("qadd_ps", qadd); q = importlib.util.module_from_spec(spec); spec.loader.exec_module(q)
            why = q.side_busy()
            if why: lint.refuse("line 6 SIDE: qadd side_busy: %s" % why)
        except Exception as e: lint.refuse("line 6 SIDE: qadd.py side_busy could not run (%s: %s)" % (type(e).__name__, str(e)[:120]))
    else: lint.refuse("line 6 SIDE: no --qadd path: the side test of qadd is not run")
    if not any(r.startswith("line 6") for r in lint.refused): lint.ok("line 6 SIDE PASS")


# ---- line 7 REUSE (FABLE-REUSE-RCA.md 4.2.2; 29 Nov 2026). Mo, 29 Nov: "we shouldn't create new levers for existing things, the rule is
# never to reinvent the wheel but leverage". The catalog, the receipts and the matching are in library.py (one place; lever_batch.py
# reuse / brief write the receipts). This line reads the lever rows of the .levers file(s) in the tar, finds the new ones, and checks
# that each has a fresh receipt that fits the patch. SR 17 start state: WARN (exit 0) for the first 3 real jobs that have a new lever
# (a counter file, one entry for each distinct tar sha), then REFUSED. A job with no new lever passes with "reuse: none".
REUSE_START_N = 3
REUSE_LEVER_RX = re.compile(r"^#\s*REUSE\|([^|]+)\|(RU-[0-9a-f]{10})\|([0-9a-f]{8,64})")


def _tar_text(tar):
    """{member name: text} of the small text files of a tar (or of a folder); {} when it is neither"""
    import tarfile
    out = {}
    ext = (".levers", ".py", ".sh", ".patch", ".diff", ".json", ".txt", ".md")
    try:
        if os.path.isdir(tar):
            for root, _d, fs in os.walk(tar):
                for fn in fs:
                    p = os.path.join(root, fn)
                    if fn.endswith(ext) and os.path.getsize(p) < 4000000: out[os.path.relpath(p, tar)] = open(p, encoding="utf-8", errors="replace").read()
            return out
        with tarfile.open(tar) as t:
            for m in t.getmembers():
                if m.isfile() and m.size < 4000000 and m.name.endswith(ext): out[m.name] = t.extractfile(m).read().decode("utf-8", "replace")
    except (tarfile.TarError, OSError, EOFError): pass
    return out


def _lever_rows(files):
    rows, recs = [], {}
    for name, text in sorted(files.items()):
        if not name.endswith(".levers"): continue
        for ln in text.splitlines():
            s = ln.strip(); m = REUSE_LEVER_RX.match(s)
            if m: recs[m.group(1)] = (m.group(2), m.group(3)); continue
            if s.startswith("LEVER|"):
                p = s.split("|")
                if len(p) >= 6: rows.append({"name": p[1], "patch": os.path.basename(p[2]), "switch": p[5], "desc": p[14] if len(p) > 14 else ""})
    return rows, recs


def _names(text): return set(re.findall(r"(?<![A-Za-z0-9_])([A-Z][A-Z0-9_]{2,})=", str(text or "")))


def _reuse_lib(path):
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (path, os.environ.get("REUSE_LIBRARY_PY"), os.path.join(here, "library.py"), os.path.expanduser("~/bench/install/library.py"), os.path.expanduser("~/kg/library.py")):
        if p and os.path.isfile(p):
            spec = importlib.util.spec_from_file_location("library_reuse_line7", p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
    return None


def _reuse_state(counter, tsha):
    """('warn', k) for the first REUSE_START_N distinct tars that have a new lever (k = its place), else ('refuse', n)"""
    try: shas = list(json.load(open(counter, encoding="utf-8")).get("shas") or [])
    except (OSError, ValueError, TypeError, AttributeError): shas = []
    if tsha in shas[:REUSE_START_N]: return "warn", shas.index(tsha) + 1
    if len(shas) < REUSE_START_N:
        shas.append(tsha)
        try:
            os.makedirs(os.path.dirname(os.path.abspath(counter)), exist_ok=True)
            with open(counter, "w", encoding="utf-8", newline="\n") as fh: json.dump({"shas": shas}, fh)
        except OSError: pass
        return "warn", len(shas)
    return "refuse", len(shas)


def _reuse_candidates(rows, f, setfile):
    """the new levers of the job: rows (and data-only switches of fields.lever) whose switch names are not all in the adopted set"""
    fl = _names(f.get("lever") or ""); inset = set()
    if setfile:
        try: inset = set(re.findall(r"^([A-Z][A-Z0-9_]+)=", open(setfile, encoding="utf-8", errors="replace").read(), re.M))
        except OSError: inset = set()
    out, seen = [], set()
    for r in rows:
        nm = _names(r["switch"]); seen |= nm
        if not nm: continue
        sel = bool(nm & fl) if fl else bool(nm - inset) if setfile else True
        if sel and not (inset and nm <= inset): out.append(dict(r, names=nm))
    for n in sorted(fl - seen):
        if n not in inset: out.append({"name": n, "patch": "", "switch": n + "=", "desc": "", "names": {n}})
    return out


def _cite_rows(L, cat, ids, limit=8):
    by = L.cat_by_id(cat); parts = []
    for i in ids[:limit]:
        r = by[i]; side = next((x for x in r["impl"] if x["side"] == "dsv41"), r["impl"][0])
        parts.append("%s (%s %s)" % (i, side["side"], side["file"]))
    return ", ".join(parts) + (" and %d more" % (len(ids) - limit) if len(ids) > limit else "")


def _reuse_reasons(L, cat, c, recs, f, files, o):
    """the reasons of line 7 for one new lever"""
    by = L.cat_by_id(cat); ptext = "\n".join(t for n, t in files.items() if c["patch"] and os.path.basename(n) == c["patch"])
    text = "\n".join([c["name"], c["desc"], c["switch"]])      # the patch text is not used to find rows: a patch reads many switches and names many files
    pref = tuple((cat.get("vocab") or {}).get("switch_prefixes") or ())
    added = sorted(c["names"] | {n for n in re.findall(r"[A-Z][A-Z0-9_]{3,}", ptext) if pref and n.startswith(pref)})
    where = sorted(set(re.findall(r"[A-Za-z0-9_/.-]+\.(?:cuh|cu|cpp|hpp|h)\b", ptext)))[:2]
    rid = recs.get(c["name"], (None, None))[0] or f.get("reuse_receipt")
    implied = L.cat_match(cat, text)
    for i, w_ in L.switch_variants(cat, c["names"]).items(): implied.setdefault(i, []).extend(w_)
    ax1 = [i for i in by if i in implied and by[i]["axis_class"] == 1 and by[i].get("impl")]
    ax2 = [i for i in by if i in implied and by[i]["axis_class"] == 2]
    out = []
    if not rid:
        if ax1:
            out.append("lever %s adds %s%s; catalog %s are AXIS 1 with an implementation; no receipt takes them." % (c["name"], ", ".join(sorted(c["names"])), (" in " + ", ".join(where)) if where else "", _cite_rows(L, cat, ax1)))
        elif ax2:
            out.append("lever %s adds %s; catalog %s are AXIS 2 (a format kernel or model data); no receipt gives the decision (TAKE, MERGE or NEW-KEY with its manifest field)." % (c["name"], ", ".join(sorted(c["names"])), ", ".join(ax2[:6])))
        else:
            out.append("lever %s adds %s; no catalog row matches it and no receipt records the search (run lever_batch.py reuse, then brief)." % (c["name"], ", ".join(sorted(c["names"]))))
        return out
    rec = L.reuse_get(rid, o.get("--receipts"))
    if not rec: return ["lever %s: the receipt %s is not in the receipt file." % (c["name"], rid)]
    if rec.get("catalog_sha256") != L.cat_sha(o.get("--catalog")):
        ch = [i for i in rec.get("function_ids", []) if i not in by or L.row_hash(by[i]) != (rec.get("rows_sha") or {}).get(i)]
        if ch: out.append("lever %s: the receipt %s is older than the catalog rows %s (they changed since)." % (c["name"], rid, ", ".join(ch)))
    known = set(rec.get("switches") or [])
    for i in rec.get("function_ids", []):
        if i in by: known |= set(by[i].get("switches") or [])
    miss = [n for n in added if n not in known]
    if miss: out.append("lever %s adds %s; the receipt %s does not list them." % (c["name"], ", ".join(miss), rid))
    if rec.get("axis_class") == 1:
        bad = [m for m in sorted(set(re.findall(r"src/(?:inkling2|dsv41)/[A-Za-z0-9_./-]+", ptext))) if m not in (rec.get("adapters") or [])]
        if bad: out.append("lever %s patches %s in a model module; the receipt %s says AXIS 1 and names no such adapter." % (c["name"], ", ".join(bad[:3]), rid))
    if not L.receipt_base_making(rec):
        ab = o.get("--applied-base")
        if not ab: out.append("lever %s: the receipt %s names no PORT work and no --applied-base record is given for its gap (R9)." % (c["name"], rid))
        else:
            r9, r10 = L.applied_base_problems(ab, o.get("--set"), rec.get("gap"), rec.get("function_ids"), cat)
            if r9: out.append("lever %s: %s (R9)." % (c["name"], r9))
            for x in r10: out.append("lever %s: the applied-base record lists %s (R10)." % (c["name"], x))
    return out


def ps_reuse(lint, tar, f, o, tsha):
    """line 7: each new lever of the job has a fresh reuse receipt that fits its patch (WARN for the first 3 jobs, then REFUSED)"""
    files = _tar_text(tar)
    rows, recs = _lever_rows(files)
    cands = _reuse_candidates(rows, f, o.get("--set"))
    if not cands: lint.ok("line 7 REUSE PASS (reuse: none (no new function))"); return
    L = _reuse_lib(o.get("--library"))
    counter = o.get("--counter") or os.environ.get("REUSE_COUNTER") or os.path.expanduser("~/bench/reuse-line7.counter.json")
    state, k = _reuse_state(counter, tsha)
    reasons = []
    if L is None or not os.path.isfile(o.get("--catalog") or getattr(L, "CATALOG", "") or ""):
        reasons.append("the job has %d new lever(s) (%s) and no catalog is readable (library.py or catalog.json not found; --library, --catalog)." % (len(cands), ", ".join(c["name"] for c in cands)))
    else:
        cat = L.cat_load(o.get("--catalog"))
        for c in cands: reasons += _reuse_reasons(L, cat, c, recs, f, files, o)
    if not reasons: lint.ok("line 7 REUSE PASS (%d new lever(s), each with a fresh receipt)" % len(cands)); return
    for r in reasons:
        if state == "warn": lint.warn("line 7 REUSE (start state, job %d of %d: WARN now, REFUSED after): %s" % (k, REUSE_START_N, r))
        else: lint.refuse("line 7 REUSE: " + r)


def prestage(a):
    o = {"--rehearse": None, "--set": None, "--joblib": None, "--gap": None, "--qadd": None, "--timed": None, "--intruders": None, "--build-pass": None,
         "--catalog": None, "--receipts": None, "--library": None, "--applied-base": None, "--counter": None, "--only-line": None}
    maps = []
    rl = "--rehearsal-line" in a
    if rl: a.remove("--rehearsal-line")
    while "--map" in a:
        i = a.index("--map"); k, _, v = a[i + 1].partition("="); maps.append((k, v)); del a[i:i + 2]
    for k in list(o):
        if k in a: i = a.index(k); o[k] = a[i + 1]; del a[i:i + 2]
    if len(a) != 2: print("usage: job_lint.py prestage TAR FIELDS.json --rehearse R.json --set SET --joblib DIR [--gap G] [--qadd Q] [--timed F] [--intruders F] [--build-pass F] [--map A=B] [--catalog F --receipts F --library F --applied-base F --counter F --only-line 7]"); return 3
    tar, fp = a
    lint = Lint()
    tsha = _sha(tar)
    if not tsha: lint.refuse("the tar %s is not read" % tar); print("REFUSED: the tar %s is not read" % tar); return 3
    try: f = json.load(open(fp, encoding="utf-8"))
    except (OSError, ValueError) as e: print("REFUSED: %s is not a fields file (%s)" % (fp, e)); return 3
    f["_legs_json"] = os.path.join(os.path.dirname(fp), "%s.legs.json" % f.get("name"))
    script = _job_script(f, maps)
    only7 = o["--only-line"] == "7"        # the replay form: line 7 alone (no rehearse record, no library pin, no side test)
    if only7: lint.ok("lines 1 to 6 not run: --only-line 7")
    else:
        if rl:   # the rehearsal line itself (type other): lines 1 and 4 need its own record, so they are not applied to it
            lint.ok("lines 1 and 4 not applied: this is the rehearsal line (RWR R2)"); rh = None
        else: rh = ps_rehearsal(lint, tsha, o["--rehearse"], f, o["--build-pass"])
        ps_library(lint, script, f, o["--joblib"] or "")
        if o["--set"]: ps_set(lint, script, o["--set"])
        else: lint.refuse("line 3 SET: no --set file")
        if not rl: ps_time(lint, script, f, rh)
        ps_record(lint, fp, f, o["--gap"], maps)
        ps_side(lint, o["--qadd"], o["--timed"], o["--intruders"])
    ps_reuse(lint, tar, f, o, tsha)
    for x in lint.info: print("ok: " + x)
    for w in lint.warns: print("WARN: " + w)
    for r in lint.refused: print("REFUSED: " + r)
    print("PRESTAGE %s: %s (%d reason(s)); tar sha16 %s" % (f.get("name"), "REFUSED" if lint.refused else "PASS", len(lint.refused), tsha[:16]))
    return 3 if lint.refused else 0


def importlib_util_load(path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("library_selftest_l7", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def prestage_selftest():
    """the 6 lines on seeded inputs: a good stage passes; one fault a line is refused by that line (the 7 failed stages of RWR 5b are
    not on the desk: their classes are seeded here; the box run of the falsifier is open)"""
    import shutil
    T = tempfile.mkdtemp(prefix="prestage-st-"); n = bad = 0
    os.environ["REUSE_COUNTER"] = os.path.join(T, "reuse-counter.json")      # the self-test never writes the real start-state counter
    here = os.path.dirname(os.path.abspath(__file__))
    def t(cond, what):
        nonlocal n, bad
        n += 1
        if not cond: bad += 1; print("BAD: " + what)
        else: print("ok: " + what)
    def w(p, s):
        os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w", encoding="utf-8", newline="\n").write(s); return p
    lib = os.path.join(T, "joblib"); os.makedirs(lib)
    w(os.path.join(lib, "joblib.sh"), "# lib\n")
    import hashlib
    w(os.path.join(lib, "JOBLIB.SHA256"), "%s  joblib.sh\n" % hashlib.sha256(open(os.path.join(lib, "joblib.sh"), "rb").read()).hexdigest())
    pin = _sha(os.path.join(lib, "JOBLIB.SHA256"), 16)
    setf = w(os.path.join(T, "set.env"), "ADOPTED_SET_VERSION=16\nPKG=ink-b121stk-v1\nINK_E2=1\nINK_OT5=1\n")
    job = w(os.path.join(T, "pkg", "job.sh"), "#!/bin/bash\nDRY=${INK_DRY:-0}\nJL_DIR=/x\n. \"$JL_DIR/joblib.sh\"\nEXP_VER=16; EXP_PKG=ink-b121stk-v1; SET_SHA16=%s\nV16CANON=\"INK_E2=1,INK_OT5=1\"\n[ \"$DRY\" = 1 ] && exit 0\njl_finish\n" % _sha(setf, 16))
    w(os.path.join(T, "pkg", "timeouts.env"), "JL_TMO_8K=60\nJL_TMO_LONG=300\n")
    tar = w(os.path.join(T, "pkg.tar"), "tar bytes")
    bp = w(os.path.join(T, "build-pass.json"), '{"binary_sha256": "%s"}' % ("b" * 64))
    rh = os.path.join(T, "rehearse.json")
    good_rh = dict(tar_sha=_sha(tar), bin_sha="b" * 64, binary_sha="b" * 64, pin_sha=_sha(os.path.join(lib, "JOBLIB.SHA256")), kinds=["8K", "LONG"], kinds_missing=[], timeouts_hit=[], missing_records=[], kinds_ran=["rh8k-a"], scorer=dict(ran=True, crash=None, word="FAIL"), timeouts_by_kind_s={"8K": 60, "LONG": 300})
    json.dump(good_rh, open(rh, "w"))
    pred = w(os.path.join(T, "pred.jsonl"), json.dumps({"id": "pred:j-1:1", "made_at": "2026-11-29T12:00:00-05:00", "emulator": "none: a confirm with no lever"}) + "\n")
    fp = w(os.path.join(T, "pkg", "j-1.fields.json"), json.dumps({"name": "j-1", "type": "probe", "card": "yes", "script": job, "args": ["j-1", "measure", "3", pin], "timeout": 800, "pred": pred + "#pred:j-1:1"}))
    w(os.path.join(T, "pkg", "j-1.legs.json"), json.dumps({"kinds": {"8K": 3, "LONG": 2}}))
    qd = os.path.join(T, "q"); os.makedirs(qd)
    qadd = w(os.path.join(T, "qadd_stub.py"), "import os\ndef side_busy():\n    return os.environ.get('PS_SIDE') or None\n")
    base = ["--rehearse", rh, "--set", setf, "--joblib", lib, "--qadd", qadd, "--timed", os.path.join(qd, "TIMED"), "--build-pass", bp]
    def run(extra=None, fpx=None, tarx=None):
        import io, contextlib
        b = io.StringIO()
        with contextlib.redirect_stdout(b): rc = prestage([tarx or tar, fpx or fp] + base + (extra or []))
        return rc, b.getvalue()
    rc, out = run(); t(rc == 0, "a good stage passes all 6 lines" + ("" if rc == 0 else ": " + out.replace("\n", " | ")[:300]))
    json.dump(dict(good_rh, tar_sha="0" * 64), open(rh, "w")); rc, out = run(); t(rc == 0, "line 1 (decision E): the same pin and binary with another tar sha PASS (the tar sha is a fact, not a test)" + ("" if rc == 0 else ": " + out.replace("\n", " | ")[:200]))
    json.dump(dict(good_rh, pin_sha="f" * 64), open(rh, "w")); rc, out = run(); t(rc == 3 and "is for the library pin" in out, "line 1 (decision E): a rehearsal on another library pin is refused")
    json.dump(dict(good_rh, binary_sha="c" * 64, bin_sha="c" * 64), open(rh, "w")); rc, out = run(); t(rc == 3 and "ran binary" in out, "line 1 (decision E): a rehearsal on another binary is refused")
    json.dump(dict(good_rh, kinds=["8K"]), open(rh, "w")); rc, out = run(); t(rc == 3 and "leg kinds of this line with no rehearsal leg" in out, "line 1 (decision E): a leg kind of the line that the rehearsal did not run as designed (LONG) is refused")
    json.dump(dict(good_rh, scorer=dict(ran=True, crash="KeyError: 'x'", word="NO VERDICT")), open(rh, "w")); rc, out = run(); t(rc == 3 and "scorer crashed" in out, "line 1: a scorer crash on the rehearsal records is refused (the ink-classb-qual-2 / b143pfdet-2 class)")
    json.dump(dict(good_rh, timeouts_hit=["rh128k-measure-L3-r1-B"]), open(rh, "w")); rc, out = run(); t(rc == 3 and "timeout" in out, "line 1: a rehearsal leg that hit its timeout is refused (the b136swapdr-2 / b142swapmod-2 rc 124 class)")
    json.dump(dict(good_rh, bin_sha="c" * 64, binary_sha="c" * 64), open(rh, "w")); rc, out = run(); t(rc == 3 and "ran binary" in out, "line 1: a rehearsal on another binary is refused (the boxmatch-50 class)")
    os.remove(rh); rc, out = run(); t(rc == 3 and "no rehearse record" in out, "line 1: no rehearse record is refused (every one of the 7 failed stages of RWR 5b had none)")
    json.dump(good_rh, open(rh, "w"))
    open(job, "a").write("stop_engine() { pkill -TERM -x strata-inkling; }\nhost-profile fans max\n"); rc, out = run()
    t(rc == 3 and out.count("line 2 LIBRARY") >= 2, "line 2: a job with its own stop_engine and fans text is refused (the 22 hand copies)")
    lines = open(job).read().splitlines()[:-2]; open(job, "w").write("\n".join(lines) + "\n")
    rc, out = run(); t(rc == 0, "the job is good again after the two lines are removed")
    f2 = json.load(open(fp)); f2["args"] = f2["args"][:3]; fp2 = w(os.path.join(T, "pkg", "j-2.fields.json"), json.dumps(dict(f2, name="j-2"))); shutil.copy(os.path.join(T, "pkg", "j-1.legs.json"), os.path.join(T, "pkg", "j-2.legs.json"))
    rc, out = run(fpx=fp2); t(rc == 3 and "do not carry the library pin" in out, "line 2: a fields line with no library pin is refused")
    open(os.path.join(lib, "joblib.sh"), "a").write("# changed\n"); rc, out = run(); t(rc == 3 and "differ from JOBLIB.SHA256" in out, "line 2: a changed library file is refused")
    open(os.path.join(lib, "joblib.sh"), "w").write("# lib\n")
    open(setf, "a").write("INK_NEW=1\n"); rc, out = run(); t(rc == 3 and "line 3 SET" in out, "line 3: a set file that changed under the job is refused (the old-stack class, RWR cause 4)")
    open(setf, "w").write("ADOPTED_SET_VERSION=16\nPKG=ink-b121stk-v1\nINK_E2=1\nINK_OT5=1\n")
    w(os.path.join(T, "pkg", "timeouts.env"), "JL_TMO_8K=30\nJL_TMO_LONG=300\n"); rc, out = run(); t(rc == 3 and "line 4 TIME" in out, "line 4: a leg timeout that is not the rehearsal value is refused")
    w(os.path.join(T, "pkg", "timeouts.env"), "JL_TMO_8K=60\nJL_TMO_LONG=300\n")
    f3 = json.load(open(fp)); f3["timeout"] = 500; w(fp, json.dumps(f3)); rc, out = run(); t(rc == 3 and "below the sum of the leg timeouts 780" in out, "line 4: a job timeout below the legs (3 x 60 + 2 x 300 = 780 s) is refused")
    f3["timeout"] = 800; f3["lever"] = "INK_ZZZ=1"; w(fp, json.dumps(f3)); gp = w(os.path.join(T, "gg.json"), json.dumps({"levers": [{"lever": "SKVA", "part": "attention", "predicted": "-1 %"}]}))
    rc, out = run(["--gap", gp]); t(rc == 3 and "no GOAL-GAP row for the lever INK_ZZZ=1" in out, "line 5: a lever with no GOAL-GAP row is refused (R7)")
    del f3["lever"]; w(fp, json.dumps(f3))
    w(pred, json.dumps({"id": "pred:j-1:1", "made_at": "MADE_AT", "emulator": "none: x"}) + "\n"); rc, out = run(); t(rc == 3 and "R4" in out, "line 5: a prediction row with made_at MADE_AT is refused by pred_gate (R4)")
    w(pred, json.dumps({"id": "pred:j-1:1", "made_at": "2026-11-29T12:00:00-05:00", "emulator": "none: a confirm with no lever"}) + "\n")
    w(os.path.join(qd, "TIMED"), "x"); rc, out = run(); t(rc == 3 and "line 6 SIDE: a TIMED mark" in out, "line 6: a TIMED mark is refused before the stage")
    os.remove(os.path.join(qd, "TIMED")); os.environ["PS_SIDE"] = "the timed watch lists 1 fresh intruder(s)"; rc, out = run(); os.environ.pop("PS_SIDE")
    t(rc == 3 and "qadd side_busy: the timed watch" in out, "line 6: a live intruder row (qadd side_busy) is refused (the v1 waiter stage)")
    rc, out = run(); t(rc == 0, "all 6 lines pass again at the end")
    os.remove(os.path.join(T, "pkg", "timeouts.env")); rc, out = run(); t(rc == 0 and "installs the rehearsal copy" in out, "line 4: no timeouts.env in the tar: PASS, the stage installs the rehearsal copy")
    os.remove(rh); rc, out = run(["--rehearsal-line"]); t(rc == 0 and "not applied: this is the rehearsal line" in out, "the rehearsal line itself: lines 1 and 4 are not applied; lines 2, 3, 5, 6 pass")
    json.dump(good_rh, open(rh, "w"))
    rq = os.path.join(os.path.dirname(here), "boxcopy-1230", "bench", "install", "qadd.py")
    if os.path.isfile(rq):
        base[base.index(qadd)] = rq
        rc, out = run(["--intruders", os.path.join(T, "none.jsonl")])
        t("PRESTAGE j-1" in out and "could not run" not in out, "line 6 with the REAL box qadd.py v3.2.1 (boxcopy-1230): side_busy runs (%s)" % [l for l in out.splitlines() if "line 6" in l or "PRESTAGE" in l][:2])
    # ---- line 7 REUSE (29 Nov): seeded cases on the real library.py and catalog.json beside this file (skipped when they are absent)
    cat_p = os.path.join(here, "catalog.json"); lib_p = os.path.join(here, "library.py")
    if os.path.isfile(cat_p) and os.path.isfile(lib_p):
        import tarfile, json as _j
        rcp = os.path.join(T, "reuse-receipts.jsonl"); cnt = os.environ["REUSE_COUNTER"]
        l7 = ["--catalog", cat_p, "--receipts", rcp, "--library", lib_p, "--only-line", "7"]
        if os.path.exists(cnt): os.remove(cnt)
        rc, out = run(l7); t(rc == 0 and "reuse: none (no new function)" in out, "line 7: a job with no new lever passes with 'reuse: none (no new function)'")
        f7 = _j.load(open(fp)); f7["lever"] = "INK_E2=1"; fp7 = w(os.path.join(T, "pkg", "j-7.fields.json"), _j.dumps(dict(f7, name="j-7"))); shutil.copy(os.path.join(T, "pkg", "j-1.legs.json"), os.path.join(T, "pkg", "j-7.legs.json"))
        rc, out = run(l7, fpx=fp7); t(rc == 0 and "reuse: none (no new function)" in out, "line 7: a lever whose switch is already in the adopted set (a new value of an old function) is not a new function")
        lv = ("LEVER|cpuk|/x/patch_ink_CPUK.py|" + "a" * 64 + "|15 edits|INK_CPUK=1|A|-|-|[x]|/x/st.py|" + "b" * 64 + "|^ok$|CPUK: the CPU kernel for experts that are not on the card\n")
        patch = "# patch\nSW = 'INK_CPUK'\nF = 'src/inkling2/cuda/ink_hybrid.cuh'\n"
        def mktar(name, extra_lines=""):
            d = os.path.join(T, name); os.makedirs(d, exist_ok=True)
            w(os.path.join(d, "b1.levers"), "BATCH=b1\n" + lv + extra_lines); w(os.path.join(d, "patch_ink_CPUK.py"), patch)
            tp = os.path.join(T, name + ".tar")
            with tarfile.open(tp, "w") as tf:
                for fn in os.listdir(d): tf.add(os.path.join(d, fn), arcname=fn)
            return tp
        tcp = mktar("lv1"); f8 = dict(_j.load(open(fp)), lever="INK_CPUK=1", name="j-8"); fp8 = w(os.path.join(T, "pkg", "j-8.fields.json"), _j.dumps(f8)); shutil.copy(os.path.join(T, "pkg", "j-1.legs.json"), os.path.join(T, "pkg", "j-8.legs.json"))
        rc, out = run(l7, fpx=fp8, tarx=tcp)
        t(rc == 0 and "WARN: line 7 REUSE (start state, job 1 of 3" in out and "ds4_pool.hpp:3-6" in out, "line 7: a new lever with no receipt is only a WARN in the start state (exit 0), and it cites the DeepSeek rows by file:line")
        _j.dump({"shas": ["0" * 64, "1" * 64, "2" * 64]}, open(cnt, "w"))
        rc, out = run(l7, fpx=fp8, tarx=tcp)
        t(rc == 3 and "REFUSED: line 7 REUSE: lever cpuk adds INK_CPUK" in out and "AXIS 1 with an implementation; no receipt takes them" in out, "line 7: after the start state a new lever with no receipt is REFUSED (exit 3)")
        sp = importlib_util_load(lib_p)
        rec, _m = sp.reuse_new("cpuk", "worker pool row chunks card wait activation quant thread plan parity check repeat of the cpu path", "base", "m", "", None, "TAKE", "core/one_lane.hpp", ["INK_CPUK"], [], "", "", cat_p, rcp, False)
        tcp2 = mktar("lv2", "#REUSE|cpuk|%s|%s\n" % (rec["id"], "c" * 16))
        rc, out = run(l7, fpx=fp8, tarx=tcp2)
        t(rc == 3 and "src/inkling2/cuda/ink_hybrid.cuh" in out and "AXIS 1" in out, "line 7: a receipt for AXIS 1 work does not allow a patch in a model module (the adapter is not named)")
        sp.reuse_append({"kind": "amend", "id": rec["id"], "time": "t", "adapters": ["src/inkling2/cuda/ink_hybrid.cuh"]}, rcp)
        rc, out = run(l7, fpx=fp8, tarx=tcp2)
        t(rc == 0 and "PASS (1 new lever(s), each with a fresh receipt)" in out, "line 7: a fresh receipt that takes the DeepSeek rows, with the adapter named, passes")
    else: print("ok: line 7 cases skipped: no catalog.json and library.py beside job_lint.py")
    print("prestage selftest: %d checks, %d bad; %s" % (n, bad, "PASS" if bad == 0 else "FAIL"))
    return 0 if bad == 0 else 1


def main(a):
    if not a or a[0] in ("-h", "--help"): print(__doc__); return 0
    if a[0] == "--selftest": r1 = selftest(); r2 = prestage_selftest(); return 0 if (r1 == 0 and r2 == 0) else 1
    if a[0] == "prestage": return prestage(a[1:])
    dry = "INK_DRY"
    if "--dry-var" in a: i = a.index("--dry-var"); dry = a[i + 1]; del a[i:i + 2]
    maps = []
    while "--map" in a:
        i = a.index("--map"); k, _, v = a[i + 1].partition("="); maps.append((k, v)); del a[i:i + 2]
    cmd, rest = a[0], a[1:]
    if cmd == "script" and rest: return lint_script(rest[0], dry).report("script " + rest[0])
    if cmd == "prep" and rest: return lint_prep(rest[0]).report("prep " + rest[0])
    if cmd == "fields" and rest: return lint_fields(rest, maps, dry).report("fields group of %d" % len(rest))
    if cmd == "cmd" and rest: return lint_cmd(" ".join(rest), dry).report("command")
    print("usage: see job_lint.py --help"); return 3


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
