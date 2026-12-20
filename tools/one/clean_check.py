#!/usr/bin/env python3
"""clean_check.py - the clean-tree checks E2, E3, E10 (b), E14 of FABLE-CONSOLIDATION-BUILD-PLAN.md 1.4. WP12, 29 Nov 2026. ASD-STE100.
The tool only reads. It reads no clock, no box and no network. Same inputs give the same bytes.

  clean_check.py one-impl --root TREE --deps FILE[@ROOT] --deps FILE[@ROOT] [--deps FILE[@ROOT] ...] [--one-dir engine/src/one/core] [--na-list FILE]
      E2. Each file of the one core folder exists one time in the tree (by file name), is named in EVERY dependency list (two or more) (.d files, make
      form), and has an equal sha in both lists. A list entry is read from ROOT (default: TREE); an entry that is not on the desk is
      counted as "unread" and does not fail. An optional --na-list TSV (family|core_file|reason|file:line) marks a non-applicable pair only when file:line exists and is non-empty on disk.
  clean_check.py lint-one --root DIR [--rules FILE] [--pattern-glob GLOB]
      E3. Axis-1 code holds no model value and no PC value. Comments are removed first. One line a hit: file:line:rule:text.
      A rule with "scope": "src" (rules form 2) runs over all of engine/src. A rule with "only": REGEX runs on the files whose
      full path matches REGEX. The "allow" list of the rules file names a hit that
      stays (file, rule, line text, reason). An allow row that matches no line is a fault.
  clean_check.py lint-names --root TREE [--alias FILE] [--src engine/src]
      AL1 (ruling 5 Dec (d)). Each quoted STRATA_ONE_* name in the source folder has an ALIAS row (field 2) or a ONE row (field 2) in the alias table
      (default TREE/engine/data/one/one-alias.txt). One line a fault: file:line:name. The allow list NAME_ALLOW below holds the names that are no switch.
  clean_check.py profile-keys --profile FILE [--allow FILE]
      E10 (b). A SET row with "pc.pc_key=" is a fault, except a switch named in the --allow file (the measured tuning rows). A SET
      row with "engine=" is a fault.
  clean_check.py dup --root TREE [--one-dir engine/src/one]
      E14. A file of the one folder that has a copy with the same name elsewhere in the tree: DUP (equal sha) or SHADOW (other sha).
  clean_check.py retire --root TREE [--list retire-list.tsv] [--manifest FILE] [--only ID,ID]
      E14. Each row of the retire list is DONE: its check passes, or the archive manifest holds a row for it (ID|archive path|sha256)
      whose file exists under the tree with that sha. A delete needs the word of Mo: this tool never deletes.
Exit: 0 PASS; 1 FAIL (one line a fault, then the last line "clean_check CMD: FAIL ..."); 2 usage or input fault.
Last line of a PASS: "clean_check CMD: PASS ...".
"""
import fnmatch, glob, hashlib, json, os, posixpath, re, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")   # U11a: data files live in tools/one/data
SKIP_DIRS = {".git", "archive", "retired", "__pycache__"}


class Usage(Exception):
    pass


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def opts(a, name):
    out, i = [], 0
    while i < len(a):
        if a[i] == name:
            if i + 1 >= len(a):
                raise Usage("%s needs a value" % name)
            out.append(a[i + 1])
            i += 2
        else:
            i += 1
    return out


def opt1(a, name, d=None):
    v = opts(a, name)
    return v[-1] if v else d


def walk(root):
    """Yield each regular file. Each skip has a line: a symlink, a folder of SKIP_DIRS."""
    for r, dirs, files in os.walk(root):
        for d in sorted(dirs):
            if d in SKIP_DIRS or os.path.islink(os.path.join(r, d)):
                print("clean_check: SKIPPED %s %s" % ("symlink" if os.path.islink(os.path.join(r, d)) else "folder", os.path.relpath(os.path.join(r, d), root).replace(os.sep, "/")))
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not os.path.islink(os.path.join(r, d)))
        for f in sorted(files):
            p = os.path.join(r, f)
            if os.path.islink(p):
                print("clean_check: SKIPPED symlink %s" % os.path.relpath(p, root).replace(os.sep, "/"))
            elif os.path.isfile(p):
                yield os.path.relpath(p, root).replace(os.sep, "/")


def need_root(a):
    root = opt1(a, "--root")
    if not root or not os.path.isdir(root):
        raise Usage("--root TREE must be a folder")
    return root


def result(cmd, faults, ok_text):
    for f in faults:
        print(f)
    if faults:
        print("clean_check %s: FAIL %d fault(s)" % (cmd, len(faults)))
        return 1
    print("clean_check %s: PASS %s" % (cmd, ok_text))
    return 0


# ------------------------------------------------------------------ one-impl
def parse_dep(path):
    txt = open(path, encoding="utf-8", errors="replace").read().replace("\\\n", " ")
    toks = []
    for line in txt.splitlines():
        if ":" in line:
            line = line.split(":", 1)[1]
        toks += line.split()
    return toks


def norm_tok(t):
    """FIXB U9 (B0-52): one dependency token as a path. "\\" becomes "/"; a "/../" or "/./" inside the token is resolved (the .d files of a build
    in a sub folder name a header as "<src>/core/kernels/cpu/../rows.hpp": the tail compare needs "<src>/core/kernels/rows.hpp"). A token that
    starts with "../" keeps it (it has no folder to resolve against)."""
    t = t.replace("\\", "/")
    return posixpath.normpath(t) if ("/../" in t or "/./" in t) else t


_NA_FAM = {"ink": "inkling2", "inkling2": "inkling2", "ds": "dsv41", "dsv41": "dsv41", "q4": "qwen4", "qwen4": "qwen4"}
_NA_SRC_RE = re.compile(r"(?:^|/)engine/src/(inkling2|dsv41|qwen4)/")


def dep_family(toks):
    """Return the family folder name when a .d list touches one family folder, else None."""
    fams = {m.group(1) for t in toks for m in [_NA_SRC_RE.search(t)] if m}
    return next(iter(fams)) if len(fams) == 1 else None


def verify_na_source(root, spec):
    """Verify semicolon-separated path:line anchors exist as non-empty lines under root."""
    root_abs = os.path.abspath(root)
    anchors = [x.strip() for x in spec.split(";") if x.strip()]
    if not anchors:
        return "no source path:line"
    for anc in anchors:
        m = re.match(r"^(.+):([0-9]+)$", anc)
        if not m:
            return "bad anchor %r (want path:line)" % anc
        rel, ln = m.group(1).strip().replace("\\", "/"), int(m.group(2))
        if ln < 1:
            return "bad line number in %r" % anc
        full = os.path.abspath(os.path.join(root_abs, rel))
        if full != root_abs and not full.startswith(root_abs + os.sep):
            return "path outside --root: %s" % rel
        if not os.path.isfile(full):
            return "missing file %s" % rel
        lines = open(full, encoding="utf-8", errors="replace").read().splitlines()
        if ln > len(lines) or not lines[ln - 1].strip():
            return "line %d missing or empty in %s" % (ln, rel)
    return None


def load_na_list(na_path, root, one_files, faults):
    """Load and verify --na-list rows: family|core_file|reason|file:line."""
    if not os.path.isfile(na_path):
        raise Usage("--na-list FILE must exist: %s" % na_path)
    na_map, file_set = {}, set(one_files)
    for row in read_rows(na_path, 4, "na row family|core_file|reason|file:line"):
        fam_raw, core_raw, reason, src_spec = [x.strip() for x in row[:4]]
        fam = _NA_FAM.get(fam_raw.lower())
        if not fam:
            raise Usage("unknown family %r in --na-list %s" % (fam_raw, na_path))
        core_file = core_raw.replace("\\", "/")
        if not core_file or not reason or not src_spec:
            raise Usage("na row needs family|core_file|reason|file:line in %s" % na_path)
        if (fam, core_file) in na_map:
            raise Usage("duplicate --na-list row (%s, %s)" % (fam, core_file))
        valid = True
        if core_file not in file_set:
            faults.append("one-impl: stale --na-list row (%s, %s): not under --one-dir" % (fam, core_file))
            valid = False
        else:
            err = verify_na_source(root, src_spec)
            if err:
                faults.append("one-impl: --na-list (%s, %s) invalid source (%s)" % (fam, core_file, err))
                valid = False
        na_map[(fam, core_file)] = {"reason": reason, "source": src_spec, "valid": valid}
    return na_map


def cmd_one_impl(a):
    root, od = need_root(a), opt1(a, "--one-dir", "engine/src/one/core").strip("/")
    deps = opts(a, "--deps")
    if len(deps) < 2:
        raise Usage("two or more --deps lists are needed (one for each binary)")
    na_path = opt1(a, "--na-list")
    files = [f for f in walk(root) if f.startswith(od + "/")]
    if not files:
        raise Usage("no file under %s/%s" % (root, od))
    faults, names = [], {}
    for f in walk(root):
        names.setdefault(os.path.basename(f), []).append(f)
    for f in files:
        n = os.path.basename(f)
        if len(names[n]) != 1:
            faults.append("one-impl: %s exists %d times: %s" % (n, len(names[n]), ", ".join(names[n])))
    na_map = load_na_list(na_path, root, files, faults) if na_path else {}
    unread = compared = selfsha = na_count = 0
    for d in deps:
        dfile, _, droot = d.partition("@")
        droot = droot or root
        toks = [norm_tok(t) for t in parse_dep(dfile)]
        fam = dep_family(toks) if na_map else None
        if os.path.abspath(droot) == os.path.abspath(root):
            print("clean_check: NOTE %s is read from the --root tree: its sha is compared with the same file (not a check). Name another root: --deps FILE@ROOT" % os.path.basename(dfile))
        for f in files:
            hit = [t for t in toks if t.endswith("/" + f) or t == f]
            if not hit:
                if fam and (fam, f) in na_map:
                    row = na_map[(fam, f)]
                    if row["valid"]:
                        na_count += 1
                        print("clean_check: NA (%s, %s): %s [%s]" % (fam, f, row["reason"], row["source"]))
                    continue
                faults.append("one-impl: %s is not in the dependency list %s" % (f, os.path.basename(dfile)))
                continue
            if fam and (fam, f) in na_map:
                faults.append("one-impl: stale --na-list row (%s, %s): already in dependency list %s" % (fam, f, os.path.basename(dfile)))
            t = hit[0]
            p = t if os.path.isabs(t) and os.path.isfile(t) else os.path.join(droot, f)
            if not os.path.isfile(p):
                unread += 1
            elif os.path.abspath(p) == os.path.abspath(os.path.join(root, f)):
                selfsha += 1
            else:
                compared += 1
                if sha(p) != sha(os.path.join(root, f)):
                    faults.append("one-impl: %s sha differs in %s (%s)" % (f, os.path.basename(dfile), p))
    na_note = ", %d na rows used" % na_count if na_count else ""
    return result("one-impl", faults, "%d files, in all %d lists, %d entries unread, %d sha compared against another file, %d against itself%s" % (len(files), len(deps), unread, compared, selfsha, na_note))


# ------------------------------------------------------------------ lint-one
def strip_comments(text):
    """C and C++ comments out; the line count stays. Strings are kept (a string is code)."""
    out, i, n, st = [], 0, len(text), None
    while i < n:
        c, d = text[i], text[i:i + 2]
        if st is None:
            if d == "//":
                st = "l"
                i += 2
            elif d == "/*":
                st = "b"
                i += 2
            elif c == '"':
                st = "s"
                out.append(c)
                i += 1
            elif c == "'":
                st = "c"
                out.append(c)
                i += 1
            else:
                out.append(c)
                i += 1
        elif st == "l":
            if c == "\n":
                st = None
                out.append(c)
            i += 1
        elif st == "b":
            if d == "*/":
                st = None
                i += 2
            else:
                out.append("\n" if c == "\n" else " ")
                i += 1
        else:
            q = '"' if st == "s" else "'"
            if c == "\\":
                out.append(text[i:i + 2])
                i += 2
                continue
            if c == q or c == "\n":
                st = None
            out.append(c)
            i += 1
    return "".join(out)


def src_root_of(root):
    """The folder engine/src that holds ROOT, or None. A rule with "scope": "src" runs over this folder."""
    r = os.path.abspath(root if os.path.isdir(root) else os.path.dirname(root)).replace(os.sep, "/")
    k = r.rfind("/engine/src")
    if k < 0:
        return None
    t = r[:k] + "/engine/src"
    return t if r == t or r.startswith(t + "/") else None


def scan_source(p, base, rx, allow, used, faults):
    """One source file: each rule of RX on each code line. A hit that an ALLOW row names is not a fault (the row is marked used)."""
    rel = os.path.relpath(p, base).replace(os.sep, "/")
    full = os.path.abspath(p).replace(os.sep, "/")
    txt = strip_comments(open(p, encoding="utf-8", errors="replace").read())
    for ln, line in enumerate(txt.split("\n"), 1):
        for rid, r, only in rx:
            if (only and not only.search(full)) or not r.search(line):
                continue
            hit = [i for i, row in enumerate(allow) if full.endswith("/" + row["file"]) and rid in row["rules"] and line.strip() == row["line"]]
            if hit:
                used.update(hit)
                continue
            faults.append("lint-one: %s:%d:%s:%s" % (rel, ln, rid, line.strip()[:100]))


def load_lint_rules(rules_p):
    """Rules file, form lint-one-rules-1 or -2. Form 2 adds "scope" to a rule ("core" = the --root folder, default; "src" = all of
    engine/src), an optional "only" (a regex on the full path of the file: the rule runs on a file whose path it matches; U-ADAPT-LINT)
    and the "allow" list: {file, rule (an id or a list of ids), line (the code text, stripped), reason}.
    A bad row is a usage fault (exit 2)."""
    doc = json.load(open(rules_p, encoding="utf-8"))
    rules, allow = [], []
    for r in doc["rules"]:
        sc = r.get("scope", "core")
        if sc not in ("core", "src"):
            raise Usage("rule %s: scope must be core or src" % r.get("id"))
        rules.append((r["id"], re.compile(r["regex"]), sc, re.compile(r["only"]) if r.get("only") else None))
    ids = set(x[0] for x in rules)
    for row in doc.get("allow", []):
        rl = row.get("rule")
        rl = [rl] if isinstance(rl, str) else rl
        if not all(row.get(k) for k in ("file", "line", "reason")) or not rl or any(x not in ids for x in rl):
            raise Usage("allow row needs file, rule (a known id), line and reason: %r" % (row,))
        allow.append({"file": row["file"], "rules": rl, "line": row["line"].strip(), "reason": row["reason"]})
    return rules, allow


SRC_RE = r"\.(h|hpp|hh|c|cc|cpp|cu|cuh)$"


def cmd_lint_one(a):
    root = opt1(a, "--root")
    rules_p = opt1(a, "--rules", os.path.join(DATA, "lint-one-rules.json"))
    pat = opt1(a, "--pattern-glob", "*")
    if not root or not os.path.exists(root):
        raise Usage("--root DIR must exist")
    rules, allow = load_lint_rules(rules_p)
    core_rx = [(i, r, o) for i, r, sc, o in rules if sc == "core"]
    src_rx = [(i, r, o) for i, r, sc, o in rules if sc == "src"]
    isdir = os.path.isdir(root)
    files = [os.path.join(root, f) for f in walk(root) if fnmatch.fnmatch(os.path.basename(f), pat)] if isdir else [root]
    faults, n, used = [], 0, set()
    seen = {"core": set(), "src": set()}   # the files each scope scanned: a row is stale only where its rule scope scanned the file
    for p in files:
        if not re.search(SRC_RE, p):
            print("clean_check: SKIPPED not a source file %s" % os.path.basename(p))
            continue
        n += 1
        seen["core"].add(os.path.abspath(p).replace(os.sep, "/"))
        scan_source(p, root if isdir else os.path.dirname(p), core_rx, allow, used, faults)
    if src_rx:   # the "src" rules: all of engine/src, or the --root folder when it is not inside engine/src
        sroot = src_root_of(root) or (root if isdir else os.path.dirname(root))
        sfiles = [os.path.join(sroot, f) for f in walk(sroot) if re.search(SRC_RE, f)]
        for p in sfiles:
            seen["src"].add(os.path.abspath(p).replace(os.sep, "/"))
            scan_source(p, sroot, src_rx, allow, used, faults)
        n = max(n, len(sfiles))
    for i, row in enumerate(allow):
        scopes = set(sc for rid, _r, sc, _o in rules if rid in row["rules"])
        if i not in used and any(f.endswith("/" + row["file"]) for sc in scopes for f in seen[sc]):
            faults.append("lint-one: allow row %s [%s] matches no line (stale row)" % (row["file"], ",".join(row["rules"])))
    return result("lint-one", faults, "%d files, 0 hits, %d allow rows used" % (n, len(used)))


# ------------------------------------------------------------------ lint-names
NAME_ALLOW = {"STRATA_ONE_GUARD": "a fault label of core/one_facts.hpp:126, not a switch"}   # (name -> reason); the ONLY allow row
# (name -> the ONE file that may hold it): a retired switch has no row, and that file says "is ignored" for it. In each other file the name is a fault as before.
NAME_RETIRED = {n: "engine/src/dsv41/ds4_stream_retired.hpp" for n in ("STRATA_ONE_PIN_BY_NEED", "STRATA_ONE_ROUTE_STAGE_MAX", "STRATA_ONE_STREAM_SLOTS")}
NAME_LIT = re.compile(r'"(STRATA_ONE_[A-Z0-9_]+)"')


def cmd_lint_names(a):
    root = need_root(a)
    alias = opt1(a, "--alias", os.path.join(root, "engine", "data", "one", "one-alias.txt"))
    src = opt1(a, "--src", "engine/src").strip("/")
    if not os.path.isfile(alias):
        raise Usage("--alias FILE must exist: %s" % alias)
    have = set()
    for line in open(alias, encoding="utf-8"):
        c = line.rstrip("\r\n").split("|")
        if c[0] == "ALIAS" and len(c) == 5 or c[0] == "ONE" and len(c) == 4:
            have.add(c[1])
    faults, n, names = [], 0, set()
    if not os.path.isdir(os.path.join(root, src)):
        raise Usage("--src folder must exist under --root: %s" % src)
    for f in (src + "/" + g for g in walk(os.path.join(root, src))):
        n += 1
        text = open(os.path.join(root, f), encoding="utf-8", errors="replace").read()
        for ln, line in enumerate(strip_comments(text).splitlines(), 1):
            for m in NAME_LIT.finditer(line):
                names.add(m.group(1))
                if m.group(1) not in have and m.group(1) not in NAME_ALLOW and NAME_RETIRED.get(m.group(1)) != f:
                    faults.append("lint-names: %s:%d:%s has no ALIAS or ONE row" % (f, ln, m.group(1)))
    return result("lint-names", faults, "%d files, %d names, 0 without a row" % (n, len(names)))


# ------------------------------------------------------------------ profile-keys
def cmd_profile_keys(a):
    prof = opt1(a, "--profile")
    if not prof or not os.path.isfile(prof):
        raise Usage("--profile FILE must exist")
    allow = set()
    if opt1(a, "--allow"):
        allow = {l.split("#")[0].strip() for l in open(opt1(a, "--allow"), encoding="utf-8")} - {""}
    faults, n = [], 0
    for ln, line in enumerate(open(prof, encoding="utf-8"), 1):
        if not line.startswith("SET|"):
            continue
        n += 1
        c = line.rstrip("\n").split("|")
        name, cond = c[1], (c[3] if len(c) > 3 else "")
        if "engine=" in cond:
            faults.append("profile-keys: %s:%d %s has engine= in its condition" % (os.path.basename(prof), ln, name))
        if "pc.pc_key=" in cond and name not in allow:
            faults.append("profile-keys: %s:%d %s has pc.pc_key= and is not a measured tuning row" % (os.path.basename(prof), ln, name))
        # U-B3a-3 (CS3): a model switch is bound to its model by a fact in the condition; a path of the box is a fact, not a row value.
        val = c[2] if len(c) > 2 else ""
        if name.startswith("DS4_") and "m.hc_mult" not in cond:
            faults.append("profile-keys: %s:%d %s has no DeepSeek fact (m.hc_mult) in its condition: a model of family flat-moe would get it" % (os.path.basename(prof), ln, name))
        if name.startswith("INK_") and "family=loop-moe" not in cond:
            faults.append("profile-keys: %s:%d %s has no family=loop-moe in its condition" % (os.path.basename(prof), ln, name))
        if val.startswith("/") and name not in allow:
            faults.append("profile-keys: %s:%d %s has the path %s as its value: use a fact (@m.<key>)" % (os.path.basename(prof), ln, name, val))
    rc = result("profile-keys", faults, "%d SET rows" % n)
    return rc


# ------------------------------------------------------------------ dup
def cmd_dup(a):
    root, od = need_root(a), opt1(a, "--one-dir", "engine/src/one").strip("/")
    allf = list(walk(root))
    mine = [f for f in allf if f.startswith(od + "/")]
    if not mine:
        raise Usage("no file under %s/%s" % (root, od))
    faults = []
    for f in mine:
        n = os.path.basename(f)
        for g in allf:
            if g != f and os.path.basename(g) == n:
                kind = "DUP" if sha(os.path.join(root, f)) == sha(os.path.join(root, g)) else "SHADOW"
                faults.append("dup: %s %s of %s" % (kind, g, f))
    return result("dup", faults, "%d product files, 0 copies" % len(mine))


# ------------------------------------------------------------------ retire
def read_rows(path, ncol, form):
    rows = []
    for ln, line in enumerate(open(path, encoding="utf-8"), 1):
        line = line.rstrip("\n")
        if not line.strip() or line.startswith("#"):
            continue
        c = line.split("|")
        if len(c) < ncol:
            raise Usage("%s:%d: %s needs %d fields" % (path, ln, form, ncol))
        rows.append(c)
    return rows


def cmd_retire(a):
    root = need_root(a)
    lst = opt1(a, "--list", os.path.join(DATA, "retire-list.tsv"))
    man = opt1(a, "--manifest", os.path.join(root, "archive", "RETIRE.manifest.tsv"))
    only = set((opt1(a, "--only") or "").split(",")) - {""}
    rows = read_rows(lst, 6, "retire row ID|KIND|ITEM|CHECK|ARG|REPLACED_BY")
    mrows = {}
    if os.path.isfile(man):
        for c in read_rows(man, 3, "manifest row ID|archive path|sha256"):
            mrows[c[0]] = c
    ids = {r[0] for r in rows}
    if only - ids:
        raise Usage("unknown row id: %s" % ",".join(sorted(only - ids)))
    faults, done = [], 0
    for r in rows:
        rid, kind, item, chk, arg = r[:5]
        if only and rid not in only:
            continue
        ok, why = False, ""
        if chk == "absent-glob":
            hit = [h for g in arg.split(";") for h in glob.glob(os.path.join(root, g), recursive=True)]
            ok = not hit
            why = "still present: %s" % ", ".join(sorted(os.path.relpath(h, root).replace(os.sep, "/") for h in hit)[:4])
        elif chk == "absent-text":
            g, _, text = arg.partition("::")
            hit = []
            for h in glob.glob(os.path.join(root, g), recursive=True):
                if os.path.isfile(h) and text in open(h, encoding="utf-8", errors="replace").read():
                    hit.append(os.path.relpath(h, root).replace(os.sep, "/"))
            ok = not hit
            why = "text %s still in %s" % (text, ", ".join(hit))
        elif chk == "manifest":
            why = "no manifest row (item not moved or marked)"
        else:
            raise Usage("retire list row %s: check %r" % (rid, chk))
        if not ok and rid in mrows:
            m = mrows[rid]
            ap = os.path.join(root, m[1])
            if os.path.isfile(ap) and sha(ap) == m[2]:
                ok = True
            else:
                why = "manifest row of %s: archive file %s missing or sha differs" % (rid, m[1])
        if ok:
            done += 1
        else:
            faults.append("retire: %s [%s] %s: %s" % (rid, kind, item, why))
    return result("retire", faults, "%d rows done" % done)


def main(argv):
    cmds = {"one-impl": cmd_one_impl, "lint-one": cmd_lint_one, "lint-names": cmd_lint_names, "profile-keys": cmd_profile_keys, "dup": cmd_dup, "retire": cmd_retire}
    if not argv or argv[0] not in cmds:
        sys.stdout.write(__doc__)
        return 2
    try:
        return cmds[argv[0]](argv[1:])
    except Usage as e:
        sys.stderr.write("clean_check.py %s: REFUSED: %s\n" % (argv[0], e))
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
