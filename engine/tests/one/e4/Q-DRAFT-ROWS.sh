#!/bin/bash
# Q-DRAFT-ROWS.sh - unit Q4-DRAFT-ROWS (15 Dec 2026): the Qwen4 data files hold every row that the ONE engine reads when a chain drafter is on. ASD-STE100.
# Why: with STRATA_ONE_DRAFTER=mtp-q4 the Qwen4 start stopped with "[one-fault] ONE_MAIN: the row pair.draft.win_cap is missing from the data files (a drafter is on): stop (exit 2)"
#      (desk/qwen4/plan/reviews/BOX-SMOKE6-r0.md section 5). The Qwen4 pair file held 0 rows pair.draft.* and the Qwen4 facts file held no row m.drafter.*.
# Orders: ONE-ENGINE-ORDERS.md (the model adds data rows only; the core is not changed) and ORDERS.md O-08.1 (a lever value is a data row, no number in the code).
# What it checks (needs g++ only: no CUDA, no model, no box):
#   1 The key list is READ from the source, not typed here: each row("key", lo, hi) of the drafter block of one_main.cpp, and each fact_num(f, "key", lo, hi, ...) of one_chain.hpp.
#     The 10 keys that the brief names must be in the list (a change of the code that adds a read must change this test).
#   2 Each key of the drafter block of one_main.cpp has a row in the real Qwen4 files (pair.* in the pair file, m.* in the facts file without the prefix "m.") with a
#     whole number inside the bounds of the source line. Check optional values against chain bounds and prove each missing row's fallback with the production chain.
#   3 The relations that the core needs: win_cap <= m.reserve.m_forest_cap, <= pair.kernel.verify_max_t and <= pair.kernel.qsa_attn_max_slots; max_draft = win_cap - 1;
#     head_tree and head_fused above max_draft (DraftConfig::valid); verify_tok_b = 4 x (vocab_size + hc.count x hidden_size) (the old chain: qwen4_mtp.cuh:177 at bb3fd89);
#     tap_n 1, tap_width = hc.count x hidden_size, tap_elem_bytes 4 (float).
#   4 Each new row stands ONE time, with a source comment (the word "Source" and a state SEED, CARRIED or DERIVED) on the line above; a SEED row names the replacing leg.
#   5 The real one_main.cpp, built with the toy family plus 3 stub chain calls, starts with STRATA_ONE_DRAFTER=mtp-q4 on the REAL Qwen4 pair file and the REAL Qwen4 facts file:
#     no "[one-fault] ONE_MAIN: the row" line, READY, the record "[one-drafter]" of the kind mtp-q4. Each of the 10 rows removed in turn = exit 2 and the name of the row. A value out of the bounds = exit 2 and the name.
# It prints PASS Q-DRAFT-ROWS and exits 0, or the failed check and exit 1. Run from any folder in WSL or Linux.
# Switches for the failing-first run and the mutations: ONE_QDR_PAIR, ONE_QDR_FACTS, ONE_QDR_MAIN, ONE_QDR_CHAIN (the files under test); ONE_QDR_RUN_ONLY=1 runs part 5 alone.
set -e
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
MAIN=${ONE_QDR_MAIN:-$S/src/one/one_main.cpp}
CHAIN=${ONE_QDR_CHAIN:-$S/src/one/opt/one_chain.hpp}
PAIR=${ONE_QDR_PAIR:-$S/data/one/pair-msi-stealth16-a1vig-q4.txt}
FACTS=${ONE_QDR_FACTS:-$S/src/qwen4/gen/qwen4.model-facts.txt}
PROFILE=${ONE_QDR_PROFILE:-$S/data/one/one-profile.txt}
ALIAS=${ONE_QDR_ALIAS:-$S/data/one/one-alias.txt}
O=${TMPDIR:-/tmp}/q_draft_rows_test.$$
mkdir -p "$O"; [ -n "${ONE_QDR_KEEP:-}" ] || trap 'rm -rf "$O"' EXIT
F="-std=c++17 -Wall -Wextra -Werror -pthread"
fail() { echo "FAIL Q-DRAFT-ROWS: $*"; exit 1; }
has() { case "$1" in *"$2"*) return 0;; esac; return 1; }
NICE="nice -n 19"
for f in "$MAIN" "$CHAIN" "$PAIR" "$FACTS" "$PROFILE" "$ALIAS"; do [ -f "$f" ] || fail "$f does not exist"; done
rowval() { grep -v '^#' "$2" | awk -v k="$1" '$1 == k { print $2 }' | head -1; }
rowsrc() { grep -B1 "^$1 " "$2" | head -1; }   # the line above the row
rowcount() { grep -c "^$1 " "$2" || true; }
# the file and the file key of a row key: pair.* is a row of the pair file; m.* is a row of the facts file with no prefix
fileof() { case "$1" in pair.*) echo "$PAIR";; m.*) echo "$FACTS";; *) fail "the key $1 is not pair.* or m.*";; esac; }
keyof() { case "$1" in m.*) echo "${1#m.}";; *) echo "$1";; esac; }
getrow() { rowval "$(keyof "$1")" "$(fileof "$1")"; }

# 1 the key list from the source: the drafter block of one_main.cpp (from the lambda row to the line draft.on = true) and the optional facts of one_chain.hpp
python3 - "$MAIN" "$O/main.rows" "$O/main.spec" "$O/main.tsv" <<'PY' || fail "no row(\"key\", lo, hi) call in the drafter block of $MAIN (the block moved: the test must follow it)"
import re, sys
src_path, rows_path, spec_path, tsv_path = sys.argv[1:]
text = open(src_path, encoding="utf-8").read()
m0 = re.search(r"auto\s+row\s*=\s*\[&\]", text)
if not m0:
    sys.exit(1)
m1 = re.search(r"draft\.on\s*=\s*true;", text[m0.start():])
if not m1:
    sys.exit(1)
blk = text[m0.start():m0.start() + m1.end()]

def skip_ws_and_comments(s, i, n):
    while i < n:
        if s[i].isspace():
            i += 1
        elif s.startswith("//", i):
            j = s.find("\n", i)
            i = n if j < 0 else j + 1
        elif s.startswith("/*", i):
            j = s.find("*/", i + 2)
            i = n if j < 0 else j + 2
        else:
            break
    return i

rows, specs, tsvs = [], [], []
i, n = 0, len(blk)
while i < n:
    if blk.startswith("//", i):
        j = blk.find("\n", i)
        i = n if j < 0 else j + 1
        continue
    if blk.startswith("/*", i):
        j = blk.find("*/", i + 2)
        i = n if j < 0 else j + 2
        continue
    if blk[i] in ('"', "'"):
        q = blk[i]
        i += 1
        while i < n and blk[i] != q:
            if blk[i] == "\\":
                i += 2
            else:
                i += 1
        i += 1
        continue
    if blk.startswith("row", i) and (i == 0 or not (blk[i - 1].isalnum() or blk[i - 1] == "_")):
        j = skip_ws_and_comments(blk, i + 3, n)
        if j < n and blk[j] == "(":
            j += 1
            args = []
            cur = []
            depth = 1
            while j < n and depth > 0:
                ch = blk[j]
                if blk.startswith("//", j):
                    k = blk.find("\n", j)
                    j = n if k < 0 else k + 1
                    continue
                if blk.startswith("/*", j):
                    k = blk.find("*/", j + 2)
                    j = n if k < 0 else k + 2
                    continue
                if ch in ('"', "'"):
                    q = ch
                    cur.append(ch)
                    j += 1
                    while j < n and blk[j] != q:
                        if blk[j] == "\\" and j + 1 < n:
                            cur.append(blk[j:j + 2])
                            j += 2
                        else:
                            cur.append(blk[j])
                            j += 1
                    if j < n:
                        cur.append(blk[j])
                        j += 1
                    continue
                if ch == "(":
                    depth += 1
                    cur.append(ch)
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        args.append("".join(cur).strip())
                        j += 1
                        break
                    cur.append(ch)
                elif ch == "," and depth == 1:
                    args.append("".join(cur).strip())
                    cur = []
                else:
                    cur.append(ch)
                j += 1
            if depth == 0 and len(args) == 3:
                km = re.fullmatch(r'"([a-z0-9_.]+)"', args[0])
                if km:
                    k, lo, hi = km.group(1), args[1], args[2]
                    rows.append(f'row("{k}", {lo}, {hi})')
                    specs.append(f'"{k}", {lo}, {hi}')
                    tsvs.append(f'{k}\t{lo}\t{hi}')
            i = j
            continue
    i += 1

if not rows:
    sys.exit(1)
open(rows_path, "w", encoding="utf-8").write("\n".join(rows) + "\n")
open(spec_path, "w", encoding="utf-8").write("\n".join(specs) + "\n")
open(tsv_path, "w", encoding="utf-8").write("\n".join(tsvs) + "\n")
PY
[ -s "$O/main.rows" ] || fail "no row(\"key\", lo, hi) call in the drafter block of $MAIN (the block moved: the test must follow it)"
python3 - "$CHAIN" "$PAIR" "$FACTS" > "$O/chain.rows" <<'PY' || fail "chain key or value check"
import math, re, sys
from pathlib import Path

chain, pair, facts = map(Path, sys.argv[1:])
source = chain.read_text()
calls = re.findall(r'\bfact_num\s*\(\s*\w+\s*,\s*([^,]+),\s*([^,]+),\s*([^,]+),', source)
bounds = {}
for name, lo, hi in calls:
    name = name.strip()
    if name == 'key' and '"pair.mtp.alpha_%d"' in source:
        keys = [f'pair.mtp.alpha_{k}' for k in range(1, 5)]
    elif re.fullmatch(r'"[a-z0-9_.]+"', name):
        keys = [name[1:-1]]
    else:
        sys.exit(f'unrecognized chain read {name}')
    for key in keys:
        if key in bounds:
            sys.exit(f'duplicate chain read {key}')
        bounds[key] = float(lo), float(hi)
        print(key, lo, hi)

# Every discovered key must have a proof below (forest_cap is also mandatory in main).
expected = {'m.reserve.m_solo', 'm.reserve.m_forest_cap', 'm.reserve.verify_tok_kib',
            'pair.draft.fixed_us', 'pair.verify.fixed_us', 'pair.verify.node_us',
            'pair.mtp.draft_step_us', *(f'pair.mtp.alpha_{k}' for k in range(1, 5))}
if expected != bounds.keys():
    sys.exit(f'unverified chain key change: {sorted(expected ^ bounds.keys())}')

# The KV loader skips bare keys and overwrites duplicates. Neither is an absence.
seen = set()
for path, prefix in [(pair, 'pair.'), (facts, 'm.')]:
    for line in path.read_text().splitlines():
        fields = line.split()
        if not fields or fields[0].startswith('#'):
            continue
        key = fields[0] if fields[0].startswith(prefix) else prefix + fields[0]
        if key.startswith('pair.mtp.alpha_') and key not in bounds:
            if not re.fullmatch(r'pair\.mtp\.alpha_[1-9][0-9]*', key):
                sys.exit(f'invalid alpha key {key}')
            bounds[key] = bounds['pair.mtp.alpha_1']
        if key not in bounds:
            continue
        lo, hi = bounds[key]
        if key in seen or len(fields) != 2:
            sys.exit(f'bad or duplicate chain row {key}: {line}')
        seen.add(key)
        try:
            value = float(fields[1])
        except ValueError:
            sys.exit(f'nonnumeric chain row {key}: {line}')
        if '_' in fields[1] or not math.isfinite(value) or not lo <= value <= hi:
            sys.exit(f'invalid chain row {key}: {line} outside {lo} .. {hi}')
        print(f'ROW   {key} = {fields[1]} in {lo} .. {hi}', file=sys.stderr)
PY
for k in pair.draft.win_cap m.reserve.m_forest_cap pair.draft.verify_tok_b m.drafter.tap_n m.drafter.tap_width pair.draft.max_draft pair.draft.head_tree pair.draft.head_fused pair.draft.forest m.drafter.tap_elem_bytes; do
    grep -q "^\"$k\"," "$O/main.spec" || fail "the drafter block of $MAIN does not read the key $k (the list of the brief; the code changed: update this test)"
done
N_MAIN=$(wc -l < "$O/main.spec")
echo "KEYS drafter block of one_main.cpp: $N_MAIN; optional facts of one_chain.hpp: $(wc -l < "$O/chain.rows")"

static_checks() {
# 2 the bounds: one C++ program takes the bound expressions FROM THE SOURCE TEXT (so STRATA_DR_MAX_TAPS and the others are the real macros) and tests the real values
{
    echo '#include <cstdio>'; echo '#include <cstdlib>'; echo '#include <cstring>'; echo '#include <cmath>'
    echo '#include "core/one_drafter.hpp"'; echo '#include "opt/one_drafter_batch.hpp"'
    echo 'static int bad = 0;'
    echo 'static void chk(const char* key, const char* txt, double lo, double hi) {'
    echo '    if (!txt) { std::printf("MISSING %s\n", key); ++bad; return; }'
    echo '    char* e = nullptr; const double d = std::strtod(txt, &e);'
    echo '    if (txt[0] == 0 || *e != 0 || !std::isfinite(d)) { std::printf("BAD %s \"%s\": not a number\n", key, txt); ++bad; return; }'
    echo '    if (d < lo || d > hi) { std::printf("BAD %s %s: not in %lld .. %lld\n", key, txt, (long long) lo, (long long) hi); ++bad; return; }'
    echo '    std::printf("OK  %s %s in %lld .. %lld\n", key, txt, (long long) lo, (long long) hi);'
    echo '}'
    echo 'int main(int argc, char** argv) {'
    echo '    if (argc < 4) return 1;'
    echo '    strata_oc_facts f;'
    echo '    strata_oc_facts_init(&f);'
    echo '    if (strata_oc_load_kv(&f, argv[1], "pair.", "pair.") < 0 || strata_oc_load_kv(&f, argv[2], "m.", "m.") < 0) {'
    echo '        std::printf("BAD load %s %s\n", argv[1], argv[2]); strata_oc_facts_free(&f); return 1;'
    echo '    }'
    echo '    strata_op_facts_snap_set(&f);'
    echo '    const int mb = strata_dr_max_batch();'
    while IFS=$'\t' read -r key lo hi; do
        v=$(getrow "$key")
        if [ -z "$v" ]; then echo "    std::printf(\"MISSING $key\\n\"); ++bad;"; continue; fi
        echo "    chk(\"$key\", strata_oc_get(&f, \"$key\"), (double) ($lo), (double) ($hi));"
    done < "$O/main.tsv"
    cat <<'CPP'
    if (bad) return 1;
    auto absent = [&](const char* key) { return strata_oc_get(&f, key) == nullptr; };
    auto number = [&](const char* key) {
        double v;
        if (!strata_oc_get_dbl(&f, key, &v)) { std::printf("BAD number %s\n", key); std::exit(1); }
        return v;
    };
    std::string why;
    auto check = [&](bool ok, const char* what) {
        if (!ok) { std::printf("BAD %s %s\n", what, why.c_str()); std::exit(1); }
    };
    // one_main.cpp fills the two defaults from these rows. Widen the window
    // for the solo probe so the equal Q4 window cannot mask a broken cap.
    const int rows = (int) number("m.reserve.m_forest_cap");
    const int window = (int) number("pair.draft.win_cap");
    const long long bytes = (long long) number("pair.draft.verify_tok_b");
    if (absent("m.reserve.m_solo")) {
        check(one_chain::d_fit(&f, rows, bytes, 1, -1, rows + 1, &why) == rows - 1 &&
              one_chain::d_fit(&f, rows - 1, bytes, 1, -1, rows + 1, &why) == rows - 2,
              "m.reserve.m_solo rows_default");
        std::printf("FALLBACK m.reserve.m_solo -> m.reserve.m_forest_cap=%d depth=%d\n", rows, rows - 1);
    }
    if (absent("m.reserve.verify_tok_kib")) {
        check(bytes > 0 && one_chain::d_fit(&f, rows, bytes, 1, 2 * bytes - 1, window, &why) == 0 &&
              one_chain::d_fit(&f, rows, bytes, 1, 2 * bytes, window, &why) == 1 &&
              one_chain::d_fit(&f, rows, bytes + 1, 1, 2 * bytes, window, &why) == 0,
              "m.reserve.verify_tok_kib per_tok_default");
        std::printf("FALLBACK m.reserve.verify_tok_kib -> pair.draft.verify_tok_b=%lld depth 0 -> 1 at %lld bytes\n", bytes, 2 * bytes);
    }
    one_chain::cost c;
    check(one_chain::cost_from_facts(&f, &c, &why), "cost_from_facts");
    auto cost_row = [&](const char* key, double actual) {
        check(actual == (absent(key) ? 0.0 : number(key)), key);
        if (absent(key)) std::printf("FALLBACK %s -> cost=%g us\n", key, actual);
    };
    cost_row("pair.draft.fixed_us", c.draft_fixed_us);
    cost_row("pair.verify.fixed_us", c.verify_fixed_us);
    cost_row("pair.mtp.draft_step_us", c.draft_step_us);
    cost_row("pair.verify.node_us", c.verify_node_us);
    check(c.n_alpha == (int)c.alpha.size(), "alpha prefix size");
    for (int k = 1; k <= 4; ++k) {
        const std::string key = "pair.mtp.alpha_" + std::to_string(k);
        if (!absent(key.c_str())) {
            check(k <= c.n_alpha && c.alpha[k-1] == number(key.c_str()), key.c_str());
            continue;
        }
        check(k > c.n_alpha, key.c_str());
        if (c.n_alpha == 0) {
            check(one_chain::node_score(c, k) == 1.0f, key.c_str());
            std::printf("FALLBACK %s -> no alpha prefix, node_score(%d)=1\n", key.c_str(), k);
        } else {
            check(one_chain::joint(c, k) == one_chain::joint(c, k-1) * c.alpha.back(), key.c_str());
            std::printf("FALLBACK %s -> repeat alpha_%d=%g\n", key.c_str(), c.n_alpha, c.alpha.back());
        }
    }
    const int fit = one_chain::d_fit(&f, rows, bytes, 1, -1, window, &why);
    check(fit >= 0, "d_fit");
    if (!c.n_alpha || !c.draft_step_us || !c.verify_node_us) {
        int nodes = 0;
        check(!c.known() && strata_dr_resolve_nodes_live(&f, argv[3], 1, 32768, fit, &nodes, stderr) == 0 &&
              nodes > 1 && one_chain::best_depth(c, nodes - 1) == nodes - 1, "unknown cost must keep profile depth");
        std::printf("CHAIN unknown cost, no cut at profile depth %d\n", nodes - 1);
    }
    strata_oc_facts_free(&f);
    return 0;
}
CPP
} > "$O/bounds.cpp"
$NICE g++ $F -include "$CHAIN" -I "$S/src/one/opt" -I "$S/src/one" -I "$S/src" -I "$S/include" "$O/bounds.cpp" -o "$O/bounds" || fail "the build of the bounds check: $(cat "$O/bounds.cpp" | head -30)"
RC=0; env -i STRATA_ONE_ALIAS="$ALIAS" STRATA_ONE_LANE=off STRATA_ONE_DRAFTER=mtp-q4 "$O/bounds" "$PAIR" "$FACTS" "$PROFILE" > "$O/bounds.out" || RC=$?
cat "$O/bounds.out"
if [ "$RC" != 0 ]; then
    fail "Qwen4 drafter row bounds or chain fallback (see MISSING or BAD above): pair file $PAIR, facts file $FACTS"
fi
# a whole number (row() casts the value with (long long))
while IFS= read -r line; do
    key=$(printf '%s' "$line" | sed -E 's/^"([^"]*)".*$/\1/'); v=$(getrow "$key")
    case "$v" in *[!0-9]*|"") fail "the row $key is '$v': a whole number is needed (one_main.cpp casts it with (long long))";; esac
done < "$O/main.spec"

# 3 the relations
n() { getrow "$1"; }
WIN=$(n pair.draft.win_cap); MAXD=$(n pair.draft.max_draft); HT=$(n pair.draft.head_tree); HF=$(n pair.draft.head_fused)
MFC=$(n m.reserve.m_forest_cap); VMT=$(rowval pair.kernel.verify_max_t "$PAIR"); QSA=$(rowval pair.kernel.qsa_attn_max_slots "$PAIR")
[ "$WIN" -le "$MFC" ] || fail "pair.draft.win_cap $WIN is above m.reserve.m_forest_cap $MFC (the head window of the family is m_forest_cap rows: qwen4_family_step.hpp:215)"
[ "$WIN" -le "$VMT" ] || fail "pair.draft.win_cap $WIN is above pair.kernel.verify_max_t $VMT (one launch window of the build)"
[ "$WIN" -le "$QSA" ] || fail "pair.draft.win_cap $WIN is above pair.kernel.qsa_attn_max_slots $QSA"
[ "$MAXD" -eq $((WIN - 1)) ] || fail "pair.draft.max_draft $MAXD is not win_cap - 1 = $((WIN - 1)) (one_chain.hpp clamps the depth to win_cap - 1: a higher value cuts nothing, a lower value cuts the window)"
[ "$HT" -gt "$MAXD" ] && [ "$HF" -gt "$MAXD" ] || fail "head_tree $HT and head_fused $HF must be above max_draft $MAXD (DraftConfig::valid, one_serve_draft.hpp)"
VOC=$(rowval vocab_size "$FACTS"); HID=$(rowval hidden_size "$FACTS"); HCC=$(rowval hc.count "$FACTS")
[ -n "$VOC" ] && [ -n "$HID" ] && [ -n "$HCC" ] || fail "the facts file lacks vocab_size, hidden_size or hc.count"
[ "$(n pair.draft.verify_tok_b)" -eq $((4 * (VOC + HCC * HID))) ] || fail "pair.draft.verify_tok_b $(n pair.draft.verify_tok_b) is not 4 x (vocab_size + hc.count x hidden_size) = $((4 * (VOC + HCC * HID))) (the old chain: vocab x 4 + hc_dim x 4, qwen4_mtp.cuh:177 at bb3fd89)"
[ "$(n m.drafter.tap_n)" -eq 1 ] || fail "m.drafter.tap_n $(n m.drafter.tap_n) is not 1 (the family gives 1 tap: qwen4_family_step.hpp:348)"
[ "$(n m.drafter.tap_width)" -eq $((HCC * HID)) ] || fail "m.drafter.tap_width $(n m.drafter.tap_width) is not hc.count x hidden_size = $((HCC * HID)) (qwen4_family_step.hpp:349, hc_dim)"
[ "$(n m.drafter.tap_elem_bytes)" -eq 4 ] || fail "m.drafter.tap_elem_bytes $(n m.drafter.tap_elem_bytes) is not 4 (the tap rows are float: chain_observe, qwen4_family_step.hpp:376)"
echo "REL  win_cap $WIN <= m_forest_cap $MFC, verify_max_t $VMT, qsa_attn_max_slots $QSA; max_draft $MAXD = win_cap - 1; head_tree $HT, head_fused $HF > max_draft"

# 4 one time, a source comment with the state
for k in pair.draft.win_cap pair.draft.verify_tok_b pair.draft.max_draft pair.draft.head_tree pair.draft.head_fused pair.draft.forest m.drafter.tap_n m.drafter.tap_width m.drafter.tap_elem_bytes; do
    f=$(fileof "$k"); fk=$(keyof "$k")
    [ "$(rowcount "$fk" "$f")" = 1 ] || fail "the row $fk must stand ONE time in $f (a second row of the same name replaces the first)"
    c=$(rowsrc "$fk" "$f")
    case "$c" in "#"*[Ss]ource*SEED*|"#"*[Ss]ource*CARRIED*|"#"*[Ss]ource*DERIVED*) ;; *) fail "the row $fk in $f has no source comment (the word Source and a state SEED, CARRIED or DERIVED) on the line above: '$c'";; esac
    case "$c" in *SEED*) has "$c" "replaced by" || fail "the SEED row $fk names no replacing leg ('replaced by') in its comment";; esac
done
[ "$(rowcount reserve.m_forest_cap "$FACTS")" = 1 ] || fail "reserve.m_forest_cap must stand ONE time in $FACTS"
# 4b DATA.SHA256, the KIND row mtp-q4 in one-alias.txt, and the STRATA_ONE_DRAFT_NODES row in one-profile.txt
( cd "$S/data/one" && sha256sum -c DATA.SHA256 > "$O/pins.out" 2>&1 ) || fail "sha256sum -c DATA.SHA256 has a non-OK line: $(grep -v ': OK$' "$O/pins.out" | head -3)"
grep -q '^KIND|mtp-q4|[^|]*|[01]|1|' "$ALIAS" || fail "the alias file $ALIAS lacks a supported KIND|mtp-q4 row"
grep -q '^SET|STRATA_ONE_DRAFT_NODES|[0-9][0-9]*|.*m\.arch=qwen4exp' "$PROFILE" || fail "the profile $PROFILE lacks a SET|STRATA_ONE_DRAFT_NODES row for m.arch=qwen4exp"

}
# ONE_QDR_RUN_ONLY=1 skips the parts 2 to 4 (the failing-first run of part 5 on the old data files)
[ -n "${ONE_QDR_RUN_ONLY:-}" ] || static_checks

# 5 the real one_main.cpp on the real Qwen4 rows: the toy family, 3 stub chain calls, the real Qwen4 pair file, the real Qwen4 facts file, the real alias file (the kind mtp-q4) and the real profile
cat > "$O/toy_tu.cpp" <<'CPP'
// The family file is test code. This wrapper sets the name of its one family symbol aside and adds the 3 chain calls as stubs (all 3 or none: strata_fam_chain_valid).
#define strata_one_family toy_strata_one_family_base
#include "toy_family.hpp"
#undef strata_one_family
#include "strata/core/vmm.hpp"
namespace {
int stub_head(strata_family*, const int*, const int64_t*, const int32_t* tok, int n, int, int32_t* next_tok) { for (int i = 0; i < n; ++i) next_tok[i] = (tok[i] + 1) % 16; return 0; }
int stub_observe(strata_family*, int, const strata_dr_taps*, int64_t, int) { return 0; }
int stub_catch_up(strata_family*, int, int64_t) { return 0; }
}  // namespace
strata_family* strata_one_family(void) {
    strata_family* f = toy_strata_one_family_base();
    f->drafter_kind = "mtp-q4";
    f->chain_head = &stub_head; f->chain_observe = &stub_observe; f->chain_catch_up = &stub_catch_up;
    return f;
}
namespace strata::core {
bool vmm_available() { return false; }
uint64_t vmm_granularity() { return 0; }
VmmChunk vmm_chunk_new() { return 0; }
void vmm_chunk_free(VmmChunk) {}
bool vmm_copy_d2d(void*, const void*, uint64_t) { return false; }
bool VmmRange::reserve(uint64_t) { return false; }
void VmmRange::release() {}
VmmChunk VmmRange::unmap(int64_t) { return 0; }
bool VmmRange::map_one(int64_t, VmmChunk) { return false; }
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
}  // namespace strata::core
CPP
$NICE g++ $F -I "$S/src/one" -I "$S/src" -I "$S/include" -I "$S/tests/one/e2" "$MAIN" "$O/toy_tu.cpp" -o "$O/one_main_q4" || fail "the build of one_main.cpp with the toy family and the stub chain calls"
mkdir -p "$O/run"
printf 'FORM|one-profile-1\nFAMILY|dense|m.num_hidden_layers>0\n' > "$O/run/profile-min.txt"
printf 'pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\n' > "$O/run/pc.txt"
# a copy of the pair file and of the facts file with the rows that the toy needs and the real Qwen4 file does not give; the Qwen4 rows are NOT changed
mkrun() {   # $1 = folder; $2 = a key to remove (pair file or facts file); $3 = a "key value" line that replaces a row (pair or facts)
    mkdir -p "$1"
    cp "$PAIR" "$1/pair.txt"; cp "$FACTS" "$1/facts.txt"
    printf 'toy.width 3\nvocab 16\n' >> "$1/facts.txt"   # the 2 rows of the TOY family (the width of its logits row is m.vocab = 16); no row of Qwen4 is changed
    if [ -n "$2" ]; then
        grep -v "^$2 " "$1/pair.txt" > "$1/p.tmp" || true; mv "$1/p.tmp" "$1/pair.txt"
        grep -v "^${2#m.} " "$1/facts.txt" > "$1/f.tmp" || true; mv "$1/f.tmp" "$1/facts.txt"
    fi
    if [ -n "$3" ]; then
        k=${3%% *}
        grep -v "^$k " "$1/pair.txt" > "$1/p.tmp" || true; mv "$1/p.tmp" "$1/pair.txt"
        grep -v "^${k#m.} " "$1/facts.txt" > "$1/f.tmp" || true; mv "$1/f.tmp" "$1/facts.txt"
        case "$k" in m.*) echo "${3#m.}" >> "$1/facts.txt";; *) echo "$3" >> "$1/pair.txt";; esac
    fi
}
run() {   # $1 = folder; the rest = the arguments; stdin = the lines. Sets RC, OUT, ERR.
    local dir=$1; shift
    RC=0
    env -i STRATA_ONE_PROFILE="$PROFILE_USE" STRATA_ONE_PC="$O/run/pc.txt" STRATA_ONE_PAIR="$dir/pair.txt" STRATA_ONE_ALIAS="$ALIAS" ${DRAFTER:+STRATA_ONE_DRAFTER=$DRAFTER} $NICE "$O/one_main_q4" --model x --model-facts "$dir/facts.txt" "$@" > "$dir/out.txt" 2> "$dir/err.txt" || RC=$?
    OUT=$(cat "$dir/out.txt"); ERR=$(cat "$dir/err.txt")
}
PROFILE_USE=$O/run/profile-min.txt
printf 'GEN 12 3\nQUIT\n' > "$O/run/in.txt"
# 5a the failing-first line: the run with the real files. A start with the drafter on must pass every row(...) read.
mkrun "$O/ok" "" ""
DRAFTER=mtp-q4 run "$O/ok" --max-slots 2 --max-context 256 < "$O/run/in.txt"
if has "$ERR" "[one-fault] ONE_MAIN: the row"; then fail "5a: the start with STRATA_ONE_DRAFTER=mtp-q4 stops at a row of the drafter block: $(printf '%s\n' "$ERR" | grep -F '[one-fault]' | head -3)"; fi
[ "$RC" = 0 ] || fail "5a: the start with STRATA_ONE_DRAFTER=mtp-q4 must exit 0, it exited $RC: $(printf '%s\n' "$ERR" | head -5)"
has "$OUT" "READY" || fail "5a: no READY line: $OUT"
has "$ERR" "[one-fault]" && fail "5a: a [one-fault] line: $(printf '%s\n' "$ERR" | grep -F '[one-fault]' | head -3)"
has "$ERR" "mtp-q4" || fail "5a: no record of the kind mtp-q4 on stderr: $ERR"
TOK_ON=$(printf '%s\n' "$OUT" | grep '^T \|^DONE' | sed 's/^DONE \([0-9]*\) \([0-9]*\) [0-9.]* [0-9.]* \([a-z]*\) .*$/DONE \1 \2 \3/' | tr '\n' ';')
DRAFTER= run "$O/ok" --max-slots 2 --max-context 256 < "$O/run/in.txt"
TOK_OFF=$(printf '%s\n' "$OUT" | grep '^T \|^DONE' | sed 's/^DONE \([0-9]*\) \([0-9]*\) [0-9.]* [0-9.]* \([a-z]*\) .*$/DONE \1 \2 \3/' | tr '\n' ';')
[ "$RC" = 0 ] && [ -n "$TOK_OFF" ] || fail "5a: the reference run with no drafter gave no tokens: rc $RC $ERR"
[ "$TOK_ON" = "$TOK_OFF" ] || fail "5a: the run with the drafter must give the tokens of the run with no drafter: [$TOK_ON] against [$TOK_OFF]"
echo "RUN  5a: STRATA_ONE_DRAFTER=mtp-q4 starts on the real Qwen4 pair file and facts file: READY, kind mtp-q4, no [one-fault]; a GEN request gives the tokens of the run with no drafter"
# 5b each of the 10 rows removed in turn = exit 2 and the name of the row
while IFS= read -r line; do
    key=$(printf '%s' "$line" | sed -E 's/^"([^"]*)".*$/\1/')
    mkrun "$O/rm" "$key" ""
    DRAFTER=mtp-q4 run "$O/rm" --max-slots 2 --max-context 256 < "$O/run/in.txt"
    if [ "$RC" != 2 ] || ! has "$ERR" "[one-fault]" || ! has "$ERR" "$key"; then fail "5b: the row $key removed must exit 2 and name the row: rc $RC $(printf '%s\n' "$ERR" | head -3)"; fi
done < "$O/main.spec"
echo "RUN  5b: each of the $N_MAIN rows removed in turn = exit 2 and the row name"
# 5c a value out of the bounds = exit 2 and the name (win_cap 1 is below the lo bound 2; the others one above the hi bound or 0)
for kv in "pair.draft.win_cap 1" "pair.draft.win_cap 4097" "pair.draft.max_draft 0" "pair.draft.max_draft 64" "pair.draft.forest 17" "m.drafter.tap_n 0" "m.drafter.tap_n 17" "m.drafter.tap_width 0" "pair.draft.verify_tok_b -1" "pair.draft.head_tree 0" "pair.draft.head_fused abc"; do
    mkrun "$O/bad" "" "$kv"
    DRAFTER=mtp-q4 run "$O/bad" --max-slots 2 --max-context 256 < "$O/run/in.txt"
    if [ "$RC" != 2 ] || ! has "$ERR" "[one-fault]" || ! has "$ERR" "${kv%% *}"; then fail "5c: the row '$kv' must exit 2 and name the row: rc $RC $(printf '%s\n' "$ERR" | head -3)"; fi
done
echo "RUN  5c: 11 values out of the bounds = exit 2 and the row name"
# 5d no drafter switch: the start does not read the drafter rows (the Qwen4 files change nothing for a run with the drafter off)
mkrun "$O/off" "pair.draft.win_cap" ""
DRAFTER= run "$O/off" --max-slots 2 --max-context 256 < "$O/run/in.txt"
[ "$RC" = 0 ] || fail "5d: the run with no drafter and no row win_cap must start: rc $RC $(printf '%s\n' "$ERR" | head -3)"
echo "RUN  5d: drafter off: the rows are not read"
# 5e T9B form (mtp-q4,lookup) and real one-profile.txt (with STRATA_ONE_LANE=off, as u0q4-rows.json sets it)
RC=0
env -i STRATA_ONE_PROFILE="$PROFILE" STRATA_ONE_PC="$O/run/pc.txt" STRATA_ONE_PAIR="$O/ok/pair.txt" STRATA_ONE_ALIAS="$ALIAS" STRATA_ONE_LANE=off STRATA_ONE_DRAFTER=mtp-q4,lookup $NICE "$O/one_main_q4" --model x --model-facts "$O/ok/facts.txt" --max-slots 1 --max-context 32768 < "$O/run/in.txt" > "$O/ok/t9b.out" 2> "$O/ok/t9b.err" || RC=$?
[ "$RC" = 0 ] || fail "5e: mtp-q4,lookup on real profile must exit 0, it exited $RC: $(cat "$O/ok/t9b.err" | head -5)"
has "$(cat "$O/ok/t9b.err")" "mtp-q4" || fail "5e: no record of mtp-q4 on stderr"
has "$(cat "$O/ok/t9b.err")" '"tp":"NODES"' || fail "5e: no NODES record from real one-profile.txt on stderr"
echo "RUN  5e: STRATA_ONE_DRAFTER=mtp-q4,lookup with real one-profile.txt (STRATA_ONE_LANE=off) resolves NODES and runs"
if [ -n "${ONE_QDR_RUN_ONLY:-}" ]; then echo "PARTIAL Q-DRAFT-ROWS startup only"; exit 1; fi
echo "PASS Q-DRAFT-ROWS"
