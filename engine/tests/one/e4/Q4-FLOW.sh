#!/usr/bin/env bash
# engine/tests/one/e4/Q4-FLOW.sh - unit U9 Q4-FLOW (desk/qwen4/plan/rulings/CORE-REDESIGN-14dec.md row U9, section 4.3). ASD-STE100.
# The copy loop and the run loop of Qwen4 (qwen4_family_exp.hpp, ExpertRunner::run_wave) go: ExpertRunner calls driver B of the core
# (core/one_tier.hpp, unit U8): tier::FlowState with the slot form BUFFERS and ONE chunk (the stage ring of max_stage slots; no speculation).
# Done-test: this script prints "PASS Q4-FLOW" and exits 0. It needs g++ and python3 in WSL or Linux. No CUDA, no card, no box.
# What it does:
#   A  the program q4_flow_test.cpp: ExpertRunner on a fake backend that logs every call in order; the log must be the order of the old text
#      (fetch_routes, the 3 copies of each staged expert in rising order, one run_dev call, one run_lane call); a failed call stops the run.
#      This case also PASSES on the base 7236b851: it is the proof that the order did not change.
#   W  the wiring: qwen4_family_exp.hpp calls driver B (FlowState, set_buffers, layer, offset, FlowPortNop), and holds no copy loop over the
#      staged items of a wave and no run loop of its own.
#   E  the source rules of Q-EXP (no card word, no getenv, no literal of 4 digits, no class *Pool, no one_route call) still hold.
#   M  mutations of a copy of the header (each must make case A or W fail).
# Q4FLOW_SRC (default src/qwen4/qwen4_family_exp.hpp): the header under test. Q4FLOW_QUICK=1: A W E only.
set -u
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
E=$(cd "$D/../../.." && pwd)
SRC=${Q4FLOW_SRC:-$E/src/qwen4/qwen4_family_exp.hpp}
T=$(mktemp -d "${Q4FLOW_TMP:-${TMPDIR:-/tmp}}/.q4-flow.XXXXXX")
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL Q4-FLOW: $*"; exit 1; }
CXX="g++ -std=c++17 -Wall -Wextra -Werror -pthread"
INC="-I $E/src/one -I $E/src -I $E/src/qwen4 -I $E/include"
[ -f "$SRC" ] || fail "$SRC does not exist"

# ---- A. the program ---------------------------------------------------------------------------------------------------------------------------
build_test() {   # $1 = the header; $2 = the output; $3 = the include flags
    nice -n 19 $CXX -O1 $3 -DQEXP_HDR="\"$1\"" "$D/q4_flow_test.cpp" -o "$2" 2> "$T/build.err"
}
build_test "$SRC" "$T/flow" "$INC" || { head -40 "$T/build.err"; fail "A the test program does not build"; }
timeout 600 "$T/flow" > "$T/flow.txt" 2>&1 || { grep -v '^\s*$' "$T/flow.txt" | head -30; fail "A the test program did not pass"; }
grep -v '^\s*$' "$T/flow.txt" | tail -2

# ---- W. the wiring ----------------------------------------------------------------------------------------------------------------------------
cat > "$T/wiring.py" <<'PY'
import re, sys
text = open(sys.argv[1], encoding="utf-8").read()
text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
text = "\n".join(l.split("//")[0] for l in text.split("\n"))
bad = []
def absent(name, rx):
    if re.search(rx, text): bad.append(name)
def present(name, rx, n=1):
    if len(re.findall(rx, text)) < n: bad.append(name)
present("W1 qwen4_family_exp.hpp does not use tier::FlowState (driver B)", r"tier::FlowState<")
present("W2 ExpertRunner does not call the visit of driver B (.layer(...))", r"\.layer\(\s*\w+,\s*\w+,\s*\w+,\s*\w+,")
present("W3 ExpertRunner does not give the chunk to driver B (set_buffers)", r"\.set_buffers\(\s*1\s*,")
present("W4 the copy hook does not take the offset of the body from driver B (offset())", r"stage_base_\s*\+[^;]*\.offset\(")
present("W5 ExpertRunner has no port of driver B (tier::FlowPortNop)", r"tier::FlowPortNop")
absent("W6 ExpertRunner holds a copy loop with a body (a brace or an if) over the staged items of a wave", r"for\s*\(const auto&\s*\w+\s*:\s*wave\.stage\)\s*(\{|if\b)")
absent("W7 ExpertRunner holds a loop with a body (a brace or an if) over the lane items of a wave", r"for\s*\(const auto&\s*\w+\s*:\s*wave\.lane\)\s*(\{|if\b)")
absent("W8 ExpertRunner still has run_wave (the run loop of the old text)", r"bool\s+run_wave\(")
present("W9 the batch hook of the port does not call run_dev", r"bool\s+batch\([^)]*\)\s*\{[^}]*run_dev\(")
if bad:
    for b in bad: print("Q4-FLOW W: " + b)
    sys.exit(1)
print("Q4-FLOW W: ExpertRunner calls driver B for the copy loop and the run loop, and holds no copy of them")
PY
python3 -I -B "$T/wiring.py" "$SRC" || fail "W the wiring of Qwen4"

# ---- E. the source rules of Q-EXP -------------------------------------------------------------------------------------------------------------
source_rules() {   # $1 = the header; prints the first broken rule and returns 1
    local code="$T/hdr_code.txt"
    sed 's#//.*$##' "$1" > "$code"
    if grep -qiE 'cuda|nvcc|__global__|<<<' "$code"; then echo "E the header holds a card word: $(grep -niE 'cuda|nvcc|__global__|<<<' "$code" | head -2)"; return 1; fi
    if grep -q 'getenv' "$code"; then echo "E the header reads the environment with getenv"; return 1; fi
    if grep -qE '[^A-Za-z_0-9.][0-9]{4,}[^0-9A-Za-z_]' "$code"; then echo "E the header holds a literal number of 4 digits or more: $(grep -nE '[^A-Za-z_0-9.][0-9]{4,}[^0-9A-Za-z_]' "$code" | head -2)"; return 1; fi
    if grep -qE 'class +[A-Za-z0-9_]*Pool' "$code"; then echo "E the header holds a class *Pool (the core owns the pool)"; return 1; fi
    if grep -qE '(^|[^A-Za-z0-9_])one_route[ ]*\(' "$code"; then echo "E the header calls one_route( (the call is mover::route_step)"; return 1; fi
    return 0
}
msg=$(source_rules "$SRC") || fail "$msg"
echo "Q4-FLOW E: the source rules of Q-EXP hold"

# ---- M. mutations -----------------------------------------------------------------------------------------------------------------------------
mkdir -p "$T/mirror/src/qwen4"
for e in "$E"/src/*; do [ "$(basename "$e")" = qwen4 ] || ln -s "$e" "$T/mirror/src/$(basename "$e")"; done
for e in "$E"/src/qwen4/*; do [ "$(basename "$e")" = qwen4_family_exp.hpp ] || ln -s "$e" "$T/mirror/src/qwen4/$(basename "$e")"; done
MINC="-I $T/mirror/src/one -I $T/mirror/src -I $T/mirror/src/qwen4 -I $E/include"
NMUT=0
NSURV=0
if [ "${Q4FLOW_QUICK:-0}" = 1 ]; then echo "PASS Q4-FLOW (quick: A W E only, Q4FLOW_QUICK=1; the mutations did not run)"; exit 0; fi
mutate() {   # $1 = name; $2 = the text in the header; $3 = the text that replaces it; $4 = the text that the failing output must hold (A: the program prints it; W: the wiring prints it)
    local h="$T/mirror/src/qwen4/qwen4_family_exp.hpp"
    rm -f "$h"
    python3 -I -B -c 'import sys
s = open(sys.argv[1], encoding="utf-8").read()
if s.count(sys.argv[3]) != 1: sys.exit(1)
open(sys.argv[2], "w", encoding="utf-8").write(s.replace(sys.argv[3], sys.argv[4]))' "$SRC" "$h" "$2" "$3" || fail "M $1: the text to change is not one time in the header"
    if [ "$4" = EQUIVALENT ]; then   # a change that no call of the backend shows: the program must pass, and the mutation is a listed survivor
        build_test "$h" "$T/mut" "$MINC" || { head -20 "$T/build.err"; fail "M $1: the changed header does not build"; }
        timeout 300 "$T/mut" > "$T/mut.txt" 2>&1 || { head -5 "$T/mut.txt"; fail "M $1: this change is listed as equivalent, but the program failed"; }
        NSURV=$((NSURV + 1))
        echo "Q4-FLOW M: mutation $1 SURVIVES (equivalent: no call of the backend shows the change; the program passes)"
        return 0
    fi
    if [ "${4%% *}" = Q4-FLOW ]; then   # a failure of the wiring
        python3 -I -B "$T/wiring.py" "$h" > "$T/mut.txt" 2>&1 && fail "M $1: case W passed with the change"
    else
        build_test "$h" "$T/mut" "$MINC" || { head -20 "$T/build.err"; fail "M $1: the changed header does not build"; }
        timeout 300 "$T/mut" > "$T/mut.txt" 2>&1 && fail "M $1: the program passed with the change"
    fi
    grep -qF -- "$4" "$T/mut.txt" || { head -5 "$T/mut.txt"; fail "M $1: it failed, but not with '$4'"; }
    NMUT=$((NMUT + 1))
    echo "Q4-FLOW M: mutation $1 is caught: $(grep -m1 -F -- "$4" "$T/mut.txt" | cut -c1-140)"
}
# the order and the bytes of the calls (case A)
mutate stage-slot 'chunk.offs.push_back(kind == kStagePick && it.stage >= 0 ? (size_t) it.stage * (size_t) stage_slot_bytes_ : 0);' 'chunk.offs.push_back(kind == kStagePick && it.stage >= 0 ? (size_t) (it.stage + 1) * (size_t) stage_slot_bytes_ : 0);' 'FAIL Q4-FLOW A: S1 card + 2 staged'
mutate offset-item 'const uint64_t dst = r.stage_base_ + fs.offset(fs.n_dma);' 'const uint64_t dst = r.stage_base_ + fs.offset(0);' 'FAIL Q4-FLOW A: S1 card + 2 staged'
mutate stage-first $'        for (const auto& it : wave.card) add(it, kCardPick);\n        for (const auto& it : wave.stage) add(it, kStagePick);' $'        for (const auto& it : wave.stage) add(it, kStagePick);\n        for (const auto& it : wave.card) add(it, kCardPick);' 'FAIL Q4-FLOW A: S1 card + 2 staged'
mutate lane-first $'        for (const auto& it : wave.stage) add(it, kStagePick);\n        for (const auto& it : wave.lane) add(it, kLanePick);' $'        for (const auto& it : wave.lane) add(it, kLanePick);\n        for (const auto& it : wave.stage) add(it, kStagePick);' EQUIVALENT
mutate no-card-group 'dev.push_back(DevGroup{it.card, it.expert, it.entries});' '(void) it;' 'FAIL Q4-FLOW A: S1 card + 2 staged'
mutate no-run-dev 'if (!dev.empty() && !r.be_.run_dev(il, dev, x, n_tok, parts, &err)) return false;' 'if (false && !r.be_.run_dev(il, dev, x, n_tok, parts, &err)) return false;' 'FAIL Q4-FLOW A: S1 card + 2 staged'
mutate no-run-lane 'if (!lane.groups.empty()) {' 'if (false) {' 'FAIL Q4-FLOW A: S2 card + 2 lane'
mutate no-finalize 'lane.finalize(il);' '' 'FAIL Q4-FLOW A: S2 card + 2 lane'
mutate stage-wait 'if (!step->wait(it.expert, m, &err) || !r.stage_copy(xw, m, dst, &err)) return false;' 'if (!step->wait(it.expert + 1, m, &err) || !r.stage_copy(xw, m, dst, &err)) return false;' 'FAIL Q4-FLOW A: run'
mutate lane-wait 'if (!step->wait(it.expert, m, &err) || !r.lane_group(&lane, xw, m, it.expert, it.entries, &err)) return false;' 'if (!r.lane_group(&lane, xw, m, it.expert, it.entries, &err)) return false;' 'FAIL Q4-FLOW A: S2 card + 2 lane'
mutate dev-entries 'dev.push_back(DevGroup{dst, it.expert, it.entries});' 'dev.push_back(DevGroup{dst, it.expert, std::vector<int>()});' 'FAIL Q4-FLOW A: S1 card + 2 staged'
mutate stop-at-fault 'if (fs.layer(pt, 0, il, 0, none, err)) return true;
        return fail(why, err);' 'fs.layer(pt, 0, il, 0, none, err);
        return true;' 'FAIL Q4-FLOW A: a failed call stops the run'
# the wiring (case W): each text of the old copy loop and run loop must not come back, and each call of driver B must stay
mutate old-loop-stage 'for (const auto& it : wave.stage) add(it, kStagePick);' 'for (const auto& it : wave.stage) { add(it, kStagePick); }' 'Q4-FLOW W: W6'
mutate old-loop-lane 'for (const auto& it : wave.lane) add(it, kLanePick);' 'for (const auto& it : wave.lane) { add(it, kLanePick); }' 'Q4-FLOW W: W7'
mutate old-loop-stage-if 'for (const auto& it : wave.stage) add(it, kStagePick);' 'for (const auto& it : wave.stage) if (it.stage >= stage_slots_) return fail(why, "x");' 'Q4-FLOW W: W6'
mutate old-loop-lane-if 'for (const auto& it : wave.lane) add(it, kLanePick);' 'for (const auto& it : wave.lane) if (!step->wait(it.expert, nullptr, why)) return false;' 'Q4-FLOW W: W7'
mutate own-offset 'const uint64_t dst = r.stage_base_ + fs.offset(fs.n_dma);' 'const uint64_t dst = r.stage_base_ + (uint64_t) it.stage * (uint64_t) r.stage_slot_bytes_;' 'Q4-FLOW W: W4'
mutate no-layer 'if (fs.layer(pt, 0, il, 0, none, err)) return true;' 'if (((void) pt, (void) none, true)) return true;' 'Q4-FLOW W: W2'
mutate two-buffers 'fs.set_buffers(1, chunks_);' 'fs.set_buffers(2, chunks_);' 'Q4-FLOW W: W3'
mutate no-nop-port 'struct Port : strata::one::tier::FlowPortNop {' 'struct Port {' 'Q4-FLOW W: W5'
mutate old-run-wave '    static bool fail(' $'    bool run_wave(int) { return true; }\n    static bool fail(' 'Q4-FLOW W: W8'
mutate no-state 'using Flow = strata::one::tier::FlowState<QItem>;' 'using Flow = strata::one::tier::FlowXState<QItem>;' 'Q4-FLOW W: W1'
mutate no-batch-run 'if (!dev.empty() && !r.be_.run_dev(il, dev, x, n_tok, parts, &err)) return false;' '(void) dev; (void) x; (void) n_tok; (void) parts;' 'Q4-FLOW W: W9'

echo "Q4-FLOW: $NMUT mutations caught, $NSURV survivors (listed above)"
echo "PASS Q4-FLOW"
