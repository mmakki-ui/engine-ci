#!/usr/bin/env python3
"""one_gen.py - the AOT build generator of the ONE engine (FABLE-PLAN-2040 19.12 unit AG). ASD-STE100.
The build of one model on one PC is made from data, not by hand:

  one_gen.py gen --layout LAYOUT.json --model-facts FACTS.txt --set SET.txt --pc PC.txt --out DIR
  one_gen.py sizes --layout LAYOUT.json --model-facts FACTS.txt --out FILE      (the sizes header only: U11e)

Inputs (all data; this file holds no model name, no PC key and no switch value):
  LAYOUT  json: the size table of the model (sections, rows, guard), the set prefixes, the picks, the defines, the kernel list.
          Unit A2, A2c: a "fuse" list (AOT-FUSE): rows {name, switch, value, define (optional), class A|B, files, when, requires, requires_set}; see gen_fuse.
  FACTS   "key value" lines: the model facts (the manifest values; the pack file form).
  SET     KEY=VALUE lines: the optimizer set file (the lever values that the build fixes).
  PC      "key value" lines: the PC record (the pc-flat form of onboard.py pc); it must hold the line "pc_key KEY".
Outputs in DIR (same inputs = same bytes; no clock, no path, no environment is read):
  inputs/                      byte copies of the 4 inputs (names fixed: layout.json, model-facts.txt, set.txt, pc.txt)
  <sizes_file of the layout>   the sizes header (the sizes header form; U11e)
  one_build.gen.h              build id, the set table, the PC table, the picks
  one_build.gen.cmake          the PC key, the define list, the kernel file list
  BUILD-INPUTS.sha256          sha256 of the inputs and of the outputs; `sha256sum -c` from DIR passes
Exit: 0 ok; 2 refused (one line a fault; no output file is written).
REUSE: the sizes code is the port of consolidate/wp3/onboard_sizes.py (generate, lit, read_facts); the table is data now.
"""
import hashlib
import json
import os
import re
import sys

sys.dont_write_bytecode = True
NUM = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
INT = re.compile(r"^[+-]?\d+$")
NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
SETKEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
SETVAL = re.compile(r"^[1-9][0-9]{0,8}$")   # a fused-path switch value (not 0: 0 is always off)
SAFE = re.compile(r"^[A-Za-z0-9_./:+=@%-]+$")
INPUT_NAMES = (("layout", "layout.json"), ("model-facts", "model-facts.txt"), ("set", "set.txt"), ("pc", "pc.txt"))
OPS = ("eq", "ne", "ge", "le", "gt", "lt", "has")


class Refused(Exception):
    pass


def rbytes(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError as e:
        raise Refused("cannot read %s: %s" % (path, e))


def text_of(raw, path):
    try:
        t = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise Refused("%s is not UTF-8" % path)
    return t.replace("\r\n", "\n")


def read_kv(raw, path, sep):
    """key value (sep ' ') or KEY=VALUE (sep '=') lines; # comments; a repeated key with another value is refused."""
    d = {}
    for n, ln in enumerate(text_of(raw, path).split("\n"), 1):
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        k, s, v = ln.partition(sep)
        k, v = k.strip(), v.strip()
        if not s or not k:
            raise Refused("%s:%d: not a %s line" % (path, n, "\"key value\"" if sep == " " else "KEY=VALUE"))
        if k in d and d[k] != v:
            raise Refused("%s:%d: key %s has two values" % (path, n, k))
        d[k] = v
    return d


def lit(ctype, text, key):
    if not NUM.match(text):
        raise Refused("fact %s is %r: not a number" % (key, text))
    if ctype == "int":
        if not INT.match(text):
            raise Refused("fact %s is %r: not an integer" % (key, text))
        return str(int(text))
    if ctype == "float":
        return repr(float(text)) + "f"
    raise Refused("row type %r: use int or float" % ctype)


def need(F, key):
    if key not in F:
        raise Refused("the model facts have no key %s" % key)
    return F[key]


def check_name(n, what):
    if not isinstance(n, str) or not NAME.match(n):
        raise Refused("%s %r: not a C name" % (what, n))
    return n


# ------------------------------------------------------------------ sizes (U11e)
def gen_sizes(L, F):
    out = [L["sizes_header"]] if isinstance(L.get("sizes_header"), str) else list(L.get("sizes_header", []))
    guard = []
    seen = set()
    for sec in L.get("sizes", []):
        out.append("#ifdef %s   // %s" % (check_name(sec["macro"], "macro"), sec["comment"]))
        rows = sec["rows"]
        if sec.get("packed"):
            lines = {}
            for r in rows:
                lines.setdefault(int(r["line"]), []).append(r)
            for ln in sorted(lines):
                parts = []
                for r in lines[ln]:
                    parts.append("%s = %s" % (check_name(r["name"], "row"), lit("int", need(F, r["key"]), r["key"])))
                out.append("constexpr int " + ", ".join(parts) + ";")
            out.append("#endif")
            continue
        # a derived size comes after its inputs (stable order inside each group)
        for r in sorted(rows, key=lambda r: r["kind"] == "DERIVED"):
            name, kind, ct = check_name(r["name"], "row"), r["kind"], r.get("type", "int")
            if name in seen:
                raise Refused("size name %s twice" % name)
            seen.add(name)
            if kind == "MODEL":
                v = lit(ct, need(F, r["key"]), r["key"])
                if r.get("guard", True):
                    guard.append((r["key"], name, 1 if ct == "float" else 0, v[:-1] if ct == "float" else v))
                note = "%s %s" % (r.get("tag", "MODEL"), r["key"])
            elif kind == "DERIVED":
                v, note = r["expr"], "DERIVED"
            elif kind == "ENGINE":
                v = lit(ct, str(r["value"]), name)
                note = "ENGINE %s" % r["value"]
            else:
                raise Refused("row %s: kind %r (MODEL, DERIVED or ENGINE)" % (name, kind))
            out.append("constexpr %s %-16s = %s;   // %s" % (ct, name, v, note))
        out.append("#endif")
    g = L.get("guard")
    if g:
        out.append("#ifdef %s   // %s" % (check_name(g["macro"], "guard macro"), g["comment"]))
        out.append("static const strata_one_size %s[] = {" % check_name(g["array"], "guard array"))
        for key, name, kind, v in guard:
            out.append('    {"%s%s", "%s", %d, %s},' % (g.get("prefix", ""), key, name, kind, v))
        out.append("};")
        out.append("#define %s ((int) (sizeof(%s) / sizeof(%s[0])))" % (check_name(g["count"], "guard count"), g["array"], g["array"]))
        out.append("#endif")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ conditions, picks, defines, kernels
def cond_true(c, S, P):
    src, key, op, val = c["src"], c["key"], c["op"], str(c.get("value", ""))
    if src not in ("set", "pc") or op not in OPS:
        raise Refused("condition %r: src is set or pc; op is one of %s" % (c, " ".join(OPS)))
    D = S if src == "set" else P
    if op == "has":
        return key in D
    if key not in D:
        return False                      # a missing key never matches (a pick with no match uses its default)
    a = D[key]
    if op in ("eq", "ne"):
        return (a == val) == (op == "eq")
    if not (NUM.match(a) and NUM.match(val)):
        raise Refused("condition %s %s %s: %s is not a number" % (key, op, val, a if not NUM.match(a) else val))
    x, y = float(a), float(val)
    return {"ge": x >= y, "le": x <= y, "gt": x > y, "lt": x < y}[op]


def when_true(w, S, P):
    return all(cond_true(c, S, P) for c in (w or []))


def gen_picks(L, S, P):
    rows = []
    for p in L.get("picks", []):
        name, ct = check_name(p["name"], "pick"), p.get("type", "int")
        val = None
        for r in p.get("rules", []):
            if when_true(r.get("when"), S, P):
                val = r["value"]
                break
        if val is None:
            if "default" not in p:
                raise Refused("pick %s: no rule matches and no default" % name)
            val = p["default"]
        if ct == "str":
            if not isinstance(val, str) or '"' in val or "\\" in val:
                raise Refused("pick %s: a str value has no quote and no backslash" % name)
            rows.append("static const char* const %s = \"%s\";" % (name, val))
        else:
            rows.append("constexpr %s %s = %s;" % (ct, name, lit(ct, str(val), name)))
    return rows


def gen_defines(L, S, P):
    out = []
    for d in L.get("defines", []):
        if when_true(d.get("when"), S, P):
            n = d["name"]
            v = d.get("value")
            tok = n if v is None else "%s=%s" % (n, v)
            if not SAFE.match(tok):
                raise Refused("define %r: letters, digits and _./:+=@%%- only" % tok)
            out.append(tok)
    return out


def gen_kernels(L, S, P):
    out = []
    for k in L.get("kernels", []):
        if when_true(k.get("when"), S, P):
            if not SAFE.match(k["file"]) or k["file"].startswith("/") or ".." in k["file"].split("/"):
                raise Refused("kernel file %r: a relative safe path only" % k["file"])
            out.append(k["file"])
    return out


FUSE_CLASSES = ("A", "B")


def gen_fuse(L, S, P):
    """AOT-FUSE (unit A2, A2c): the fused paths that the build chooses. A row is chosen when its switch holds the row value in the set ("value", default "1";
    a selector switch with many values has one row a value) and its "when" list holds. A chosen row gives its kernel files and a row of kOneBuildFuse.
    The build default of the switch is the build row of the switch (kOneBuildSet, read by core/one_env.hpp): the switch must start with a set prefix of the layout.
    A row may name a "define" (a C macro for a model with no one reader); then the define is written too.
    A row with "requires" (names of rows that must be chosen) or "requires_set" ({key, value} that the set must hold) is refused when the rule fails.
    Class B (the fusion changes the rounding): chosen only when the set key STRATA_ONE_ACCEPT_B (a comma list of row names) names it."""
    rows, seen, chosen = [], set(), {}
    prefixes = L.get("set_prefixes", [])
    allowed = {}   # switch -> the values that the rows of the switch name, and "0"
    for r in L.get("fuse", []):
        if not isinstance(r, dict):
            raise Refused("fuse row %r: not an object" % (r,))
        for k in ("name", "switch"):
            if k not in r:
                raise Refused("fuse row %s: the key %s is missing" % (r.get("name"), k))
        if not isinstance(r["switch"], str):
            raise Refused("fuse row %s: switch %r is not a name" % (r.get("name"), r["switch"]))
        val = str(r.get("value", "1"))
        if not SETVAL.match(val) or val == "0":
            raise Refused("fuse row %s: value %r (a whole number, not 0)" % (r.get("name"), val))
        if val in allowed.setdefault(r["switch"], {"0"}):
            raise Refused("fuse switch %s: the value %s has two rows" % (r["switch"], val))
        allowed[r["switch"]].add(val)
    for r in L.get("fuse", []):
        name = check_name(r["name"], "fuse row")
        if name in seen:
            raise Refused("fuse row %s twice" % name)
        seen.add(name)
        sw, cls, val = r["switch"], r.get("class"), str(r.get("value", "1"))
        defn = check_name(r["define"], "fuse define") if "define" in r else None
        if not isinstance(sw, str) or not SETKEY.match(sw):
            raise Refused("fuse row %s: switch %r is not a name" % (name, sw))
        if cls not in FUSE_CLASSES:
            raise Refused("fuse row %s: class is %r (A or B)" % (name, cls))
        files = r.get("files", [])
        if not isinstance(files, list) or not files:
            raise Refused("fuse row %s: files is a non-empty list" % name)
        for k in files:
            if not isinstance(k, str) or not SAFE.match(k) or k.startswith("/") or ".." in k.split("/"):
                raise Refused("fuse row %s: file %r: a relative safe path only" % (name, k))
        v = S.get(sw)
        if v is not None and v not in allowed[sw]:
            raise Refused("set %s=%s: a fused-path switch is %s" % (sw, v, " or ".join(sorted(allowed[sw]))))
        if v != val or not when_true(r.get("when"), S, P):
            continue
        if not any(sw.startswith(x) for x in prefixes):
            raise Refused("fuse row %s: the switch %s has no set prefix in the layout, so the build row cannot hold it" % (name, sw))
        for q in r.get("requires_set", []):
            if S.get(q["key"]) != str(q["value"]):
                raise Refused("fuse row %s needs %s=%s in the set" % (name, q["key"], q["value"]))
        if cls == "B" and name not in [x.strip() for x in S.get("STRATA_ONE_ACCEPT_B", "").split(",")]:
            raise Refused("fuse row %s is class B (the rounding changes): the set must name it in STRATA_ONE_ACCEPT_B" % name)
        chosen[name] = (sw, defn, cls, files, r.get("requires", []))
        rows.append(name)
    for name in rows:
        for dep in chosen[name][4]:
            if dep not in chosen:
                raise Refused("fuse row %s needs the fuse row %s, which is not chosen" % (name, dep))
    defs = ["%s=1" % chosen[n][1] for n in rows if chosen[n][1] is not None]
    files = []
    for n in rows:
        files += [k for k in chosen[n][3] if k not in files]
    table = ["struct one_build_fuse { const char* name; const char* sw; const char* val; const char* cls; };", "static const one_build_fuse kOneBuildFuse[] = {"]
    table += ["    {%s, %s, %s, %s}," % (cstr(n), cstr(chosen[n][0]), cstr(S[chosen[n][0]]), cstr(chosen[n][2])) for n in rows]
    table += ["    {nullptr, nullptr, nullptr, nullptr}", "};", "#define ONE_BUILD_FUSE_COUNT %d" % len(rows),
              "#define ONE_BUILD_FUSE_B_COUNT %d" % sum(1 for n in rows if chosen[n][2] == "B")]
    return defs, files, (table if "fuse" in L else [])


def cstr(s):
    if '"' in s or "\\" in s or any(ord(c) < 32 for c in s):
        raise Refused("value %r holds a quote, a backslash or a control character" % s)
    return '"%s"' % s


# ------------------------------------------------------------------ build
def sha(b):
    return hashlib.sha256(b).hexdigest()


def load_layout(raw, path):
    try:
        L = json.loads(text_of(raw, path))
    except ValueError as e:
        raise Refused("layout %s: %s" % (path, e))
    if not isinstance(L, dict):
        raise Refused("layout %s: the top level must be a JSON object" % path)
    if L.get("schema") != "one_gen/1":
        raise Refused("layout schema is %r: one_gen/1 is needed" % L.get("schema"))
    return L


def build(layout_p, facts_p, set_p, pc_p):
    raws = {"layout.json": rbytes(layout_p), "model-facts.txt": rbytes(facts_p), "set.txt": rbytes(set_p), "pc.txt": rbytes(pc_p)}
    L = load_layout(raws["layout.json"], layout_p)
    F = read_kv(raws["model-facts.txt"], facts_p, " ")
    S0 = read_kv(raws["set.txt"], set_p, "=")
    S = {k: v for k, v in S0.items() if v != ""}   # an empty value is unset, in the rows and in the conditions
    P = read_kv(raws["pc.txt"], pc_p, " ")
    if "pc_key" not in P:
        raise Refused("the PC record %s has no pc_key line" % pc_p)
    if not SAFE.match(P["pc_key"]):   # empty, or a character that CMake or C would read (a quote, a dollar sign, a space)
        raise Refused("pc_key %r: a non-empty safe name is needed" % P["pc_key"])
    for k in S0:   # every key is checked, also a key with an empty value (it is dropped from S only after this check)
        if not SETKEY.match(k):
            raise Refused("set key %r: not a name" % k)
    prefixes = L.get("set_prefixes", [])
    if not isinstance(prefixes, list) or not all(isinstance(x, str) and x for x in prefixes):
        raise Refused("set_prefixes must be a list of non-empty strings")
    if not prefixes:
        raise Refused("the layout has no set_prefixes: a build with no switch rows is not asked for")
    setrows = sorted((k, v) for k, v in S.items() if any(k.startswith(x) for x in prefixes))
    inputs = "".join("%s  inputs/%s\n" % (sha(raws[n]), n) for n in sorted(raws))
    bid = sha(inputs.encode("ascii"))
    sizes = gen_sizes(L, F)
    picks, defs, kern = gen_picks(L, S, P), gen_defines(L, S, P), gen_kernels(L, S, P)
    fdefs, fkern, ftable = gen_fuse(L, S, P)
    defs += fdefs
    kern += [k for k in fkern if k not in kern]
    h = ["// one_build.gen.h - GENERATED by tools/one/one_gen.py. Do not edit: a hand edit is a fork. ASD-STE100.",
         "// Inputs: layout.json, model-facts.txt, set.txt, pc.txt (see BUILD-INPUTS.sha256). A generated value is a lever value fixed",
         "// at build time; the one reader (core/one_env.hpp) lets an environment value win in a test build.",
         "#pragma once", "#ifndef STRATA_ONE_AOT", "#define STRATA_ONE_AOT 1", "#endif",
         "#define ONE_BUILD_INPUTS_SHA256 %s" % cstr(bid), "#define ONE_BUILD_PC_KEY %s" % cstr(P["pc_key"]),
         "struct one_build_row { const char* key; const char* value; };",
         "static const one_build_row kOneBuildSet[] = {"]
    h += ['    {%s, %s},' % (cstr(k), cstr(v)) for k, v in setrows] + ['    {nullptr, nullptr}', "};",
                                                                    "#define ONE_BUILD_SET_COUNT %d" % len(setrows),
                                                                    "static const one_build_row kOneBuildPc[] = {"]
    h += ['    {%s, %s},' % (cstr(k), cstr(P[k])) for k in sorted(P)] + ['    {nullptr, nullptr}', "};",
                                                                       "#define ONE_BUILD_PC_COUNT %d" % len(P)]
    h += picks + ftable
    cm = ["# one_build.gen.cmake - GENERATED by tools/one/one_gen.py. Do not edit. ASD-STE100.",
          'set(ONE_BUILD_INPUTS_SHA256 "%s")' % bid, 'set(ONE_BUILD_PC_KEY "%s")' % P["pc_key"], "set(ONE_BUILD_DEFINES"]
    cm += ['    "%s"' % d for d in defs] + [")", "set(ONE_BUILD_KERNEL_FILES"] + ['    "%s"' % k for k in kern] + [")"]
    outs = {"one_build.gen.h": "\n".join(h) + "\n", "one_build.gen.cmake": "\n".join(cm) + "\n"}
    if L.get("sizes"):
        outs[check_file(L.get("sizes_file", "sizes.gen.h"))] = sizes
    return raws, inputs, outs


def check_file(n):
    if not isinstance(n, str) or not re.match(r"^[A-Za-z0-9_.-]+$", n) or n in ("BUILD-INPUTS.sha256", "inputs"):
        raise Refused("output file name %r" % n)
    return n


def wr(path, data):
    with open(path, "wb") as f:
        f.write(data)


def cmd_gen(a):
    o = opts(a, ("--layout", "--model-facts", "--set", "--pc", "--out"))
    raws, inputs, outs = build(o["--layout"], o["--model-facts"], o["--set"], o["--pc"])
    d = o["--out"]
    os.makedirs(os.path.join(d, "inputs"), exist_ok=True)
    for n, b in raws.items():
        wr(os.path.join(d, "inputs", n), b)
    lines = [inputs]
    for n in sorted(outs):
        b = outs[n].encode("utf-8")
        wr(os.path.join(d, n), b)
        lines.append("%s  %s\n" % (sha(b), n))
    wr(os.path.join(d, "BUILD-INPUTS.sha256"), "".join(lines).encode("ascii"))


def cmd_sizes(a):
    o = opts(a, ("--layout", "--model-facts", "--out"))
    L = load_layout(rbytes(o["--layout"]), o["--layout"])
    wr(o["--out"], gen_sizes(L, read_kv(rbytes(o["--model-facts"]), o["--model-facts"], " ")).encode("utf-8"))


def opts(a, names):
    o = {}
    i = 0
    while i < len(a):
        if a[i] not in names or i + 1 >= len(a):
            raise Refused("bad or incomplete option %r; known: %s" % (a[i], " ".join(names)))
        o[a[i]] = a[i + 1]
        i += 2
    for n in names:
        if n not in o:
            raise Refused("missing %s" % n)
    return o


def main(argv):
    cmds = {"gen": cmd_gen, "sizes": cmd_sizes}
    if not argv or argv[0] not in cmds:
        sys.stdout.write(__doc__)
        return 2
    try:
        cmds[argv[0]](argv[1:])
        return 0
    except (Refused, KeyError, TypeError, ValueError, AttributeError, OSError) as e:
        why = e if isinstance(e, Refused) else ("missing layout key %s" % e) if isinstance(e, KeyError) else "%s: %s" % (type(e).__name__, e)
        sys.stderr.write("one_gen.py %s: REFUSED: %s\n" % (argv[0], why))
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
