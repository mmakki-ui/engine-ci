#!/bin/bash
# NVCC-NAMED.sh - unit U-NVCC-NAME: host test that no unnamed struct or union is a template argument in code that nvcc compiles. ASD-STE100.
# Cause: BOX-BUILD-17 (desk/qwen4/plan/reviews/BOX-BUILD-17-r0.md section 4): nvcc 13.0 stops with "internal error: assertion failed at: lexical.c, line 22316 in find_allocated_name_reference"
# (stl_construct.h(88)) when a std container holds a type that came from "typedef struct { ... } Name;" (no tag). The same error was found before for OneColdPick (CUDA-DESK-r0.md:57-66).
# The fix is a tag: "typedef struct Name { ... } Name;" (core/one_place.hpp: OneColdPick). This test finds the next case in seconds. It needs python3 only: no g++, no CUDA, no nvcc, no card, no model, no box.
# What it does:
#   1. It lists each unnamed "typedef struct {" and "typedef union {" under engine/src, with its type name Name (the name after the closing brace).
#   2. It finds each use of such a Name as a template argument: <Name>  <Name,  , Name>  , Name,  (a prefix like ns:: is allowed; a list of call or parameter arguments is not a template).
#      The left side is any template: std::vector, std::array, std::map, std::unique_ptr, std::optional, or an own template. A comment or a string is no use.
#   3. Scope (NVCC_NAMED_SCOPE, default nvcc): a use counts when its file is in the include closure of a .cu file (nvcc compiles it). A use in a file that no .cu includes is compiled by g++ only
#      and is no fault. The .cu files of kernels/hip (the HIP compiler) and of split (the layer-split engine; its own build option) are not roots. NVCC_NAMED_SCOPE=all counts each use under engine/src.
#   4. The self-test (control and 10 mutants, a few seconds) runs first on small fixture trees. A mutant is caught only when the exit is 1 and the output has the exact hit line (file:line: Name).
#      A fixture is never compiled, so a build error cannot be taken as a catch.
# NVCC_NAMED_SRC (default engine/src): the folder to scan; the mutation runs of the unit scan a copy.
# It prints PASS NVCC-NAMED and exits 0, or it prints each hit and FAIL NVCC-NAMED and exits 1. Run from any folder in WSL or Linux.
set -u
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
SRC=${NVCC_NAMED_SRC:-$S/src}
SCOPE=${NVCC_NAMED_SCOPE:-nvcc}
O=${TMPDIR:-/tmp}/nvcc_named.$$
mkdir -p "$O"; trap 'rm -rf "$O"' EXIT
fail() { echo "FAIL NVCC-NAMED: $*"; exit 1; }
has() { case "$1" in *"$2"*) return 0;; esac; return 1; }
command -v python3 > /dev/null || fail "python3 is needed"
[ -d "$SRC" ] || fail "the folder $SRC does not exist (NVCC_NAMED_SRC)"
case "$SCOPE" in nvcc|all) ;; *) fail "NVCC_NAMED_SCOPE is $SCOPE, expected nvcc or all" ;; esac

cat > "$O/scan.py" <<'PY'
import os, re, sys

# scan.py ROOT [nvcc|all]: prints each use, as a template argument, of the name of an unnamed "typedef struct {" or "typedef union {" under ROOT.
# Exit 0: no use. Exit 1: at least one use (one line each). Exit 2: error.
EXT = ('.h', '.hh', '.hpp', '.cpp', '.cc', '.cxx', '.cu', '.cuh', '.inc', '.inl')
SKIP_ROOTS = ('kernels/hip/', 'split/')    # the .cu files of these folders are not compiled by nvcc for the engine packages
KEYWORDS = {'return', 'if', 'while', 'for', 'switch', 'case', 'sizeof', 'else', 'and', 'or', 'not', 'do', 'throw'}

if len(sys.argv) not in (2, 3) or not os.path.isdir(sys.argv[1]):
    print("scan.py: usage: scan.py ROOT [nvcc|all] (ROOT is a folder)"); sys.exit(2)
root = os.path.abspath(sys.argv[1])
scope = sys.argv[2] if len(sys.argv) == 3 else 'nvcc'
if scope not in ('nvcc', 'all'):
    print("scan.py: the scope is nvcc or all"); sys.exit(2)

COMMENT_OR_TEXT = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'', re.S)
def blank(m):
    return re.sub(r'[^\n]', ' ', m.group(0))
def strip(t):
    return COMMENT_OR_TEXT.sub(blank, t)

ATTR = r'(?:__attribute__\s*\(\([^{};]*?\)\)\s*|alignas\s*\([^)]*\)\s*)*'
DEF = re.compile(r'\btypedef\s+(struct|union)\s*' + ATTR + r'\{')
TAIL = re.compile(r'\s*' + ATTR + r'(\*?)\s*([A-Za-z_]\w*)')
BRACE = re.compile(r'[{}]')
INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*[<"]([^>"\n]+)[>"]', re.M)

files = []
for d, dn, fn in os.walk(root):
    dn.sort()
    for f in sorted(fn):
        if f.endswith(EXT):
            files.append(os.path.relpath(os.path.join(d, f), root).replace(os.sep, '/'))

raws = {}
for f in files:
    try:
        raws[f] = open(os.path.join(root, f), encoding='utf-8', errors='replace').read()
    except OSError as e:
        print("scan.py: cannot read %s: %s" % (f, e)); sys.exit(2)

def line_of(t, i):
    return t.count('\n', 0, i) + 1

# the files that nvcc compiles: the include closure of each .cu file (resolved by the path tail of the include text)
if scope == 'all':
    in_scope = set(files)
else:
    idx = {}
    for f in files:
        idx.setdefault(os.path.basename(f), []).append(f)
    def includes(f):
        out = []
        for m in INCLUDE.finditer(raws[f]):
            n = re.sub(r'^(?:\.{1,2}/)+', '', m.group(1).strip())
            for c in idx.get(os.path.basename(n), []):
                if c == n or c.endswith('/' + n):
                    out.append(c)
        return out
    in_scope = set()
    stack = [f for f in files if f.endswith('.cu') and not f.startswith(SKIP_ROOTS)]
    in_scope.update(stack)
    while stack:
        x = stack.pop()
        for y in includes(x):
            if y not in in_scope:
                in_scope.add(y); stack.append(y)

# step 1: the unnamed typedefs. name -> list of (file, line, kind)
defs = {}
for f in files:
    if 'typedef' not in raws[f]:
        continue
    t = strip(raws[f])
    for m in DEF.finditer(t):
        depth = 0; end = -1
        for b in BRACE.finditer(t, m.end() - 1):
            depth += 1 if b.group(0) == '{' else -1
            if depth == 0:
                end = b.end(); break
        if end < 0:
            continue
        tm = TAIL.match(t, end)
        if tm is None or tm.group(1) == '*':
            continue
        defs.setdefault(tm.group(2), []).append((f, line_of(t, m.start()), m.group(1)))

summary = "scan: scope %s, %d files (%d in scope), %d unnamed typedef struct or union names, %%d uses as a template argument" % (scope, len(files), len(in_scope), len(defs))
if not defs:
    print(summary % 0); sys.exit(0)

NAMES = re.compile(r'\b(?:' + '|'.join(sorted(defs, key=len, reverse=True)) + r')\b')
LEFTQ = re.compile(r'(?:[A-Za-z_]\w*\s*::\s*|::\s*)*$')

def in_template_args(t, i):
    # i = index of the ',' before the name: walk back to the '<' that opens the argument list. A '(' or '[' that is not closed, or a ';' '{' '}', ends the walk: no template.
    angle = 0; paren = 0
    j = i - 1; lim = max(0, i - 900)
    while j >= lim:
        c = t[j]
        if c in ';{}':
            return False
        if c in ')]':
            paren += 1
        elif c in '([':
            if paren == 0:
                return False
            paren -= 1
        elif paren == 0:
            if c == '>':
                if t[j - 1:j] != '-':
                    angle += 1
            elif c == '<':
                if angle > 0:
                    angle -= 1
                else:
                    if t[j - 1:j] == '<':
                        return False
                    mm = re.search(r'([A-Za-z_]\w*)\s*$', t[max(0, j - 80):j])
                    return bool(mm) and mm.group(1) not in KEYWORDS
        j -= 1
    return False

# step 2: each use of such a name as a template argument: <Name>  <Name,  , Name>  , Name,  (a qualifier like ns:: is allowed before Name)
hits = []
for f in files:
    if f not in in_scope or not NAMES.search(raws[f]):
        continue
    t = strip(raws[f])
    for m in NAMES.finditer(t):
        s, e = m.start(), m.end()
        pre = t[max(0, s - 300):s]
        before = pre[:LEFTQ.search(pre).start()].rstrip()
        after = t[e:e + 200].lstrip()
        prev = before[-1:]; nxt = after[:1]
        if nxt not in ('>', ',') or prev not in ('<', ','):
            continue
        if prev == '<':
            if before[-2:-1] == '<':
                continue
            mm = re.search(r'([A-Za-z_]\w*)\s*$', before[:-1])
            if not mm or mm.group(1) in KEYWORDS:
                continue
        elif not in_template_args(t, s - (len(pre) - len(before))):
            continue
        d = defs[m.group(0)][0]
        hits.append((f, line_of(t, s), m.group(0), d))

for f, l, name, d in hits:
    print("%s:%d: %s is an unnamed typedef %s (%s:%d) used as a template argument" % (f, l, name, d[2], d[0], d[1]))
print(summary % len(hits))
sys.exit(1 if hits else 0)
PY

# scan TREE [SCOPE]: sets RC and OUT
scan() {
    RC=0
    OUT=$(python3 -I -B "$O/scan.py" "$1" "${2:-nvcc}" 2>&1) || RC=$?
}
# catch LABEL TREE HITTEXT [SCOPE]: the mutant must be caught: exit 1 and the exact hit line in the output
catch() {
    scan "$2" "${4:-nvcc}"
    [ "$RC" = 1 ] || fail "self-test $1: exit $RC, expected 1 (the mutant must be caught): $OUT"
    has "$OUT" "$3" || fail "self-test $1: the output has no hit line '$3': $OUT"
    echo "self-test $1: caught: $3"
}
# clean LABEL TREE [SCOPE [NAMES]]: no hit: exit 0 and the summary line (the scanner ran and found the NAMES unnamed names of the fixture; default 2)
clean() {
    scan "$2" "${3:-nvcc}"
    [ "$RC" = 0 ] || fail "self-test $1: exit $RC, expected 0 (no hit): $OUT"
    has "$OUT" "${4:-2} unnamed typedef struct or union names, 0 uses as a template argument" || fail "self-test $1: the summary line is not the expected one: $OUT"
    echo "self-test $1: no hit (as expected)"
}

# ---- the fixture: the shapes are copies of the real lines. Line numbers of exp.hpp stay the same in each mutant, except M8.
mkctl() {
    local T=$1
    mkdir -p "$T/one/core" "$T/qwen4"
    {
        printf '%s\n' 'typedef struct OneColdPick { int expert; int picks; int tier; long long bytes; } OneColdPick;'    # copy of one_place.hpp:562 (the named tag form)
        printf '%s\n' 'typedef struct { double t_link, r_link, t_card, o_cpu, r_cpu, t_row, disk, o_stage; int max_stage; } OnePairRates;'   # shape of one_place.hpp:563
        printf '%s\n' 'typedef union { unsigned int u; float f; } OneBits;'
    } > "$T/one/core/one_place.hpp"
    cat > "$T/qwen4/qwen4_family_exp.hpp" <<'HPP'
#include <vector>
#include "one_place.hpp"
struct Exp {
    OnePairRates rates{};                            // copy of qwen4_family_exp.hpp:40
    OnePairRates* prates = nullptr;
    const OnePairRates* crates = nullptr;
    OneBits bits[4];
    std::vector<OneColdPick> picks;                  // the named tag form: no hit
    std::vector<char> layer_rates_ok;                // copy of qwen4_family_exp.hpp:45; each mutant changes this line (line 9)
    // std::vector<OnePairRates> in a comment, and "std::vector<OnePairRates>" in the string below: no hit
    const char* s = "std::vector<OnePairRates>";
    void put(int, OnePairRates, int);                // a list of parameters: no template
};
HPP
    printf '%s\n' '#include "qwen4_family_exp.hpp"' > "$T/qwen4/qwen4_family_step.hpp"       # copy of qwen4_family_step.hpp:24
    printf '%s\n' '#include "qwen4_family_step.hpp"' > "$T/qwen4/qwen4_family_step.cu"
}
# mut NAME LINE9TEXT: a copy of the control with the line 9 of exp.hpp replaced by LINE9TEXT (the text may hold \n)
mut() {
    rm -rf "$O/$1"; cp -r "$O/ctl" "$O/$1"
    sed -i "9s|.*|$2|" "$O/$1/qwen4/qwen4_family_exp.hpp"
}
EXPH=qwen4/qwen4_family_exp.hpp
DEF2=one/core/one_place.hpp:2

mkctl "$O/ctl"
# control: no hit (an unnamed struct by value, by pointer, in an array, a named tag in a vector, a comment, a string, a list of parameters)
clean "C0 control" "$O/ctl"
# M1: the real fault: std::vector of an unnamed struct (qwen4_family_exp.hpp:44)
mut m1 '    std::vector<OnePairRates> layer_rates;'
catch "M1 vector of an unnamed struct" "$O/m1" "$EXPH:9: OnePairRates is an unnamed typedef struct ($DEF2) used as a template argument"
# M2: the same use, with the named tag form of the fix: not flagged
mut m2 '    std::vector<OnePairRates> layer_rates;'
sed -i '2s|.*|typedef struct OnePairRates { double t_link, r_link, t_card, o_cpu, r_cpu, t_row, disk, o_stage; int max_stage; } OnePairRates;|' "$O/m2/one/core/one_place.hpp"
clean "M2 named tag form (OnePairRates has a tag: 1 unnamed name is left)" "$O/m2" nvcc 1
# M3: an unnamed struct only by value, by pointer, by reference and in a C array: not flagged
mut m3 '    OnePairRates r2[3]; OnePairRates* p2; const OnePairRates\& q2 = rates; static OnePairRates g2;'
clean "M3 pointer, value, reference, array" "$O/m3"
# M4: the union form in a vector
mut m4 '    std::vector<OneBits> bits_v;'
catch "M4 union in a vector" "$O/m4" "$EXPH:9: OneBits is an unnamed typedef union (one/core/one_place.hpp:3) used as a template argument"
# M5: the value of a map
mut m5 '    std::map<int, OnePairRates> by_layer;'
catch "M5 map value" "$O/m5" "$EXPH:9: OnePairRates is an unnamed typedef struct ($DEF2) used as a template argument"
# M6: unique_ptr, optional (the form <Name>)
mut m6 '    std::unique_ptr<OnePairRates> up; std::optional<OnePairRates> op;'
catch "M6 unique_ptr and optional" "$O/m6" "$EXPH:9: OnePairRates is an unnamed typedef struct ($DEF2) used as a template argument"
[ "$(printf '%s\n' "$OUT" | grep -c ':9: OnePairRates is an unnamed')" = 2 ] || fail "self-test M6: expected 2 hits on line 9 (unique_ptr and optional): $OUT"
# M7: std::array (the form <Name,)
mut m7 '    std::array<OnePairRates, 4> arr;'
catch "M7 std::array" "$O/m7" "$EXPH:9: OnePairRates is an unnamed typedef struct ($DEF2) used as a template argument"
# M8: a qualified name, nested in a pair, on the next line
mut m8 '    std::vector<std::pair<int,\n                          one::OnePairRates>> pv;'
catch "M8 qualified name in a nested template, next line" "$O/m8" "$EXPH:10: OnePairRates is an unnamed typedef struct ($DEF2) used as a template argument"
# M9: a use in a file that no .cu includes (g++ only): no hit with the scope nvcc, a hit with the scope all
rm -rf "$O/m9"; cp -r "$O/ctl" "$O/m9"; mkdir -p "$O/m9/host"
printf '%s\n' '#include <vector>' '#include "one_place.hpp"' 'static std::vector<OnePairRates> g_rates;' > "$O/m9/host/host_only.cpp"
clean "M9a host-only use, scope nvcc" "$O/m9" nvcc
catch "M9b host-only use, scope all" "$O/m9" "host/host_only.cpp:3: OnePairRates is an unnamed typedef struct ($DEF2) used as a template argument" all
# M10: a .cu of kernels/hip is not a root (the HIP compiler): no hit
rm -rf "$O/m10"; cp -r "$O/ctl" "$O/m10"; mkdir -p "$O/m10/kernels/hip"
printf '%s\n' '#include <vector>' '#include "one_place.hpp"' 'static std::vector<OnePairRates> g_rates;' > "$O/m10/kernels/hip/hip_unsloth_verify.cu"
clean "M10 a .cu of kernels/hip is not a root" "$O/m10" nvcc
echo "self-test: control and 10 mutants ok"

# ---- the real tree
scan "$SRC" "$SCOPE"
echo "$OUT"
[ "$RC" != 2 ] || fail "the scanner stopped with an error (see above)"
if [ "$RC" = 1 ]; then
    fail "an unnamed typedef struct or union is a template argument (lines above). nvcc 13.0 can stop with an internal error: write a tag, 'typedef struct Name { ... } Name;' (core/one_place.hpp:562 is the model)"
fi
has "$OUT" "scope $SCOPE" || fail "the scanner printed no summary line: $OUT"
echo "PASS NVCC-NAMED"
