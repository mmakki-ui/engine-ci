#!/usr/bin/env bash
# engine/tests/one/e4/INK-FLOW.sh - unit U9 INK-FLOW (desk/qwen4/plan/rulings/CORE-REDESIGN-14dec.md row U9, sections 4.3 and 7). ASD-STE100.
# The Inkling2 flow calls driver B of the core (core/one_tier.hpp, unit U8) with the slot form BUFFERS, instead of its own copies:
#   the size rule and the buffers of the prefill stage (retire rows E5-R3-INK-008 pf_stage_size and E5-R3-INK-009 alloc_pf_stage),
#   the chunk rule of the ping-pong path and of T1R1 (one_stage::chunk, with the cap on the bodies of a chunk),
#   the visit of the chunks of T1STAGE and of the ping-pong path (inkling2/ink_flow.hpp: ink_flow::run over tier::FlowState).
# Done-test: this script prints "PASS INK-FLOW" and exits 0. It needs g++ and python3 in WSL or Linux. No CUDA, no card, no box.
# What it does:
#   A  inkling2/ink_flow.hpp builds alone with warnings as errors, and holds no card word and no getenv.
#   B  the program ink_flow_test.cpp: cases P (the size rule), C (the chunk rule), V (the visit against the parent loop on a fake card), N (the no-op port).
#   S  the program ink_flow_stage_test.cpp: OneCardStage::alloc_pair against the parent alloc_pf_stage on a fake card (the same malloc and free calls).
#   W  the wiring of Inkling2 (ink_hybrid.cuh, ink_runner.cuh, ink_e2.cuh): the 2 retire rows are closed; the calls of the core are there; no copy of
#      a moved rule is left. The CUDA text is not compiled here: the nvcc build is the check of its syntax.
#   M  mutations of a copy of each changed file (each must make the named case fail).
# INKFLOW_SRC (default src/inkling2/ink_flow.hpp): the header under test; a path that does not exist gives the failing-first run.
# INKFLOW_QUICK=1: the cases A B S W only.
set -u
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
E=$(cd "$D/../../.." && pwd)
SRC=${INKFLOW_SRC:-$E/src/inkling2/ink_flow.hpp}
HYB=${INKFLOW_HYB:-$E/src/inkling2/cuda/ink_hybrid.cuh}
RUN=${INKFLOW_RUN:-$E/src/inkling2/cuda/ink_runner.cuh}
E2=${INKFLOW_E2:-$E/src/inkling2/cuda/ink_kv_ops.cuh}
T=$(mktemp -d "${INKFLOW_TMP:-${TMPDIR:-/tmp}}/.ink-flow.XXXXXX")
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL INK-FLOW: $*"; exit 1; }
CXX="g++ -std=c++17 -pthread -Wall -Wextra -Werror"
[ -f "$SRC" ] || fail "$SRC does not exist (the header ink_flow.hpp is not written)"

# ---- A. the header ---------------------------------------------------------------------------------------------------------------------------
printf '#include INKFLOW_HDR\n#include INKFLOW_HDR\nint main() { return 0; }\n' > "$T/alone.cpp"
$CXX -fsyntax-only -I "$E/src" -I "$E/include" -DINKFLOW_HDR="\"$SRC\"" "$T/alone.cpp" 2> "$T/alone.err" || { head -30 "$T/alone.err"; fail "A ink_flow.hpp does not build alone"; }
python3 -I -B - "$SRC" <<'PY' || fail "A a source rule of ink_flow.hpp is broken"
import re, sys
text = open(sys.argv[1], encoding="utf-8").read()
text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
text = "\n".join(l.split("//")[0] for l in text.split("\n"))
rules = [("a card word", r"(?i)cuda|nvcc|__global__|<<<"), ("getenv", r"getenv"), ("a literal of 4 digits or more", r"(?<![A-Za-z_0-9.])[0-9]{4,}")]
bad = [name for name, rx in rules if re.search(rx, text)]
if bad:
    print("INK-FLOW A: " + ", ".join(bad))
    sys.exit(1)
PY
echo "INK-FLOW A: ink_flow.hpp builds alone and holds no card word"

# ---- B. the program --------------------------------------------------------------------------------------------------------------------------
build_test() {   # $1 = the header; $2 = the output; $3 = the include flags
    nice -n 19 $CXX -O1 $3 -DINKFLOW_HDR="\"$1\"" "$D/ink_flow_test.cpp" -o "$2" 2> "$T/build.err"
}
build_test "$SRC" "$T/flow" "-I $E/src -I $E/include" || { head -40 "$T/build.err"; fail "B the test program does not build"; }
timeout 600 "$T/flow" > "$T/flow.txt" 2>&1 || { grep -v '^\s*$' "$T/flow.txt" | head -30; fail "B the test program did not pass"; }
grep -v '^\s*$' "$T/flow.txt" | tail -3

# ---- S. alloc_pair on a fake card --------------------------------------------------------------------------------------------------------------
build_stage() {   # $1 = the include flags; $2 = the output
    nice -n 19 $CXX -O1 -I "$D/data/ink_flow_cuda" $1 "$D/ink_flow_stage_test.cpp" -o "$2" 2> "$T/build.err"
}
build_stage "-I $E/src -I $E/include" "$T/stage" || { head -40 "$T/build.err"; fail "S the stage program does not build"; }
timeout 300 "$T/stage" > "$T/stage.txt" 2>&1 || { grep -v '^\s*$' "$T/stage.txt" | head -30; fail "S the stage program did not pass"; }
grep -v '^\s*$' "$T/stage.txt" | tail -2

# ---- W. the wiring of Inkling2 ------------------------------------------------------------------------------------------------------------------
cat > "$T/wiring.py" <<'PY'
import re, sys
hyb, run, e2 = (open(p, encoding="utf-8").read() for p in sys.argv[1:4])
def strip(t):
    t = re.sub(r"/\*.*?\*/", "", t, flags=re.S)
    return "\n".join(l.split("//")[0] for l in t.split("\n"))
H, R, G = strip(hyb), strip(run), strip(e2)
bad = []
def absent(name, text, rx):
    if re.search(rx, text): bad.append(name)
def present(name, text, rx, n=1):
    if len(re.findall(rx, text)) < n: bad.append(name)
# the retire rows E5-R3-INK-008 and E5-R3-INK-009: the 2 texts are gone, and so are their callers
absent("W1 ink_hybrid.cuh holds 'static size_t pf_stage_size(' (retire row E5-R3-INK-008)", H, r"static\s+size_t\s+pf_stage_size\(")
absent("W2 ink_hybrid.cuh holds 'bool alloc_pf_stage(' (retire row E5-R3-INK-009)", H, r"bool\s+alloc_pf_stage\(")
absent("W3 a caller of pf_stage_size (ink_runner.cuh or ink_e2.cuh or ink_hybrid.cuh)", H + R + G, r"pf_stage_size")
absent("W4 a caller of alloc_pf_stage (ink_runner.cuh or ink_e2.cuh or ink_hybrid.cuh)", H + R + G, r"alloc_pf_stage")
# the size rule and the 2 buffers come from the core
present("W5 ink_hybrid.cuh does not call one_stage::pf_slot_bytes (alloc_staging)", H, r"one_stage::pf_slot_bytes\(")
present("W5b ink_hybrid.cuh does not call one_stage::pf_tries (pf_open)", H, r"one_stage::pf_tries\(")
present("W6 the runner does not call one_stage::pf_slot_bytes", R, r"one_stage::pf_slot_bytes\(", 4)
present("W7 ink_hybrid.cuh does not call alloc_pair of the core stage object (pf_open and alloc_staging)", H, r"pf_core\.alloc_pair\(", 2)
absent("W8 ink_hybrid.cuh allocates a prefill stage buffer with its own cudaMalloc", H, r"cudaMalloc\(&(hyb\.)?d_pf_stage")
absent("W9 ink_hybrid.cuh frees a prefill stage buffer with its own cudaFree", H, r"fr\(d_pf_stage")
# the chunk rule is one_stage::chunk (T1STAGE, the ping-pong path, T1R1), with the cap for the ping-pong path
present("W10 one_stage::chunk is not called by the 3 paths (T1STAGE, ping-pong, T1R1)", H, r"one_stage::chunk\(", 3)
absent("W11 ink_hybrid.cuh holds an own chunk loop ('used + b >')", H, r"used\s*\+\s*b\s*>")
present("W12 the ping-pong path does not give the cap to one_stage::chunk", H, r"one_stage::chunk\([^;]*max_e_per_chunk\)")
# the visit is ink_flow::run (driver B, slot form BUFFERS), for T1STAGE and for the ping-pong path
present("W13 T1STAGE and the ping-pong path do not call ink_flow::run", H, r"ink_flow::run\(", 2)
present("W14 ink_hybrid.cuh does not include ink_flow.hpp", hyb, r'#include\s+"\.\./ink_flow\.hpp"')
absent("W15 ink_hybrid.cuh holds the own loop over the chunks of the ping-pong path", H, r"for\s*\(size_t ci = 0; ci < chunks\.size\(\); \+\+ci\)")
absent("W16 ink_hybrid.cuh holds the own first issue of the ping-pong path", H, r"issue_dma\(0,\s*0\)")
absent("W17 ink_hybrid.cuh holds the own first issue of T1STAGE", H, r"issue\(0,\s*0\)")
absent("W18 ink_hybrid.cuh picks the buffer of a chunk of the ping-pong path with its own '(int)(ci & 1)' (the core slot() gives it)", H, r"\(int\)\s*\(ci\s*&\s*1\)")
if bad:
    for b in bad: print("INK-FLOW W: " + b)
    sys.exit(1)
print("INK-FLOW W: Inkling2 calls the core for the size rule, the 2 buffers, the chunk rule and the visit; the retire rows 008 and 009 are closed")
PY
python3 -I -B "$T/wiring.py" "$HYB" "$RUN" "$E2" || fail "W the wiring of Inkling2"
# the retire tool of the repository agrees (the same 2 rows)
python3 -I -B - "$E" "$T" <<'PY' || fail "W the retire rows E5-R3-INK-008 and E5-R3-INK-009 are not closed (clean_check retire)"
import subprocess, sys, os
e, t = sys.argv[1], sys.argv[2]
root = os.path.abspath(os.path.join(e, ".."))
rows = [l[len("#ONE|"):] for l in open(os.path.join(root, "tools/one/data/retire-list.tsv"), encoding="utf-8") if l.startswith("#ONE|E5-R3-INK-00")]
open(os.path.join(t, "rows.tsv"), "w", encoding="utf-8").write("".join(rows))
r = subprocess.run(["python3", "-I", "-B", os.path.join(root, "tools/one/clean_check.py"), "retire", "--root", root, "--list", os.path.join(t, "rows.tsv"), "--only", "E5-R3-INK-008,E5-R3-INK-009"], capture_output=True, text=True)
sys.stdout.write(r.stdout)
sys.exit(0 if r.returncode == 0 and "PASS" in r.stdout else 1)
PY

# ---- M. mutations ----------------------------------------------------------------------------------------------------------------------------
mkdir -p "$T/mirror/one/core" "$T/mirror/inkling2"
for e in "$E"/src/one/core/*; do ln -s "$e" "$T/mirror/one/core/$(basename "$e")"; done
ln -s "$E/src/one/opt" "$T/mirror/one/opt"
cp "$SRC" "$T/mirror/inkling2/ink_flow.hpp"
NMUT=0
if [ "${INKFLOW_QUICK:-0}" = 1 ]; then echo "PASS INK-FLOW (quick: A B S W only, INKFLOW_QUICK=1; the mutations did not run)"; exit 0; fi
mutate() {   # $1 = name; $2 = the file under engine; $3 = the text; $4 = the text that replaces it; $5 = the check that the failing output must hold (P, C, V, N: the program; S: the stage program)
    local name=$1 rel=$2 from=$3 to=$4 want=$5 h="$T/mirror/${2#src/}"
    rm -f "$h"
    python3 -I -B -c 'import sys
s = open(sys.argv[1], encoding="utf-8").read()
if s.count(sys.argv[3]) != 1: sys.exit(1)
open(sys.argv[2], "w", encoding="utf-8").write(s.replace(sys.argv[3], sys.argv[4]))' "$E/$rel" "$h" "$from" "$to" || fail "M $name: the text to change is not one time in $rel"
    local flags="-I $T/mirror -I $E/src -I $E/include"
    if [ "${want%%:*}" = S ]; then
        build_stage "$flags" "$T/mut" || { head -20 "$T/build.err"; fail "M $name: the changed file does not build"; }
    else
        build_test "$T/mirror/inkling2/ink_flow.hpp" "$T/mut" "$flags" || { head -20 "$T/build.err"; fail "M $name: the changed file does not build"; }
    fi
    timeout 300 "$T/mut" > "$T/mut.txt" 2>&1 && fail "M $name: the program passed with the change"
    grep -qF -- "INK-FLOW $want" "$T/mut.txt" || { grep '^FAIL' "$T/mut.txt" | head -5; fail "M $name: the program failed, but not in the check 'INK-FLOW $want'"; }
    NMUT=$((NMUT + 1))
    echo "INK-FLOW M: mutation $name is caught: $(grep -m1 -F -- "INK-FLOW $want" "$T/mut.txt" | cut -c1-140)"
    rm -f "$h"
    if [ "$rel" = src/inkling2/ink_flow.hpp ]; then cp "$SRC" "$h"; else ln -s "$E/$rel" "$h"; fi
}
# the size rule
mutate pf-cap src/one/core/one_stage_ring.hpp 'std::min(cap_each, std::max<size_t>(p.bodies * a, p.floor_bytes))' 'std::max<size_t>(p.bodies * a, p.floor_bytes) + 0 * cap_each' 'P: pf_slot_bytes with the cap is the parent alloc_staging'
mutate pf-top src/one/core/one_stage_ring.hpp 'std::min<size_t>(p.top_bytes, std::min(cap_each' 'std::min<size_t>(p.top_bytes / 2, std::min(cap_each' 'P: pf_slot_bytes is the parent pf_stage_size'
mutate pf-floor src/one/core/one_stage_ring.hpp 'std::max<size_t>(p.bodies * a, p.floor_bytes)))' 'std::max<size_t>(p.bodies * a / 2, p.floor_bytes)))' 'P: pf_slot_bytes is the parent pf_stage_size'
mutate pf-body src/one/core/one_stage_ring.hpp 'return std::max(a, std::min<size_t>(p.top_bytes' 'return std::min(a, std::min<size_t>(p.top_bytes' 'P: pf_slot_bytes is the parent pf_stage_size'
mutate pf-try2 src/one/core/one_stage_ring.hpp 'out[1] = std::max(pad256(max_item_bytes), p.min_bytes);' 'out[1] = std::max(pad256(max_item_bytes), p.min_bytes / 2);' 'P: pf_tries is the 2 sizes'
# the chunk rule
mutate chunk-cap src/one/core/one_stage_plan.hpp 'cur.eids.size() >= max_items' 'cur.eids.size() > max_items' 'C: chunk with the cap equals the ping-pong loop of the parent'
mutate chunk-nocap src/one/core/one_stage_plan.hpp 'size_t max_items = SIZE_MAX' 'size_t max_items = 64' 'C: tiny bodies'
mutate chunk-first src/one/core/one_stage_plan.hpp '!cur.eids.empty() && (used + b > stage_bytes' 'cur.eids.empty() && (used + b > stage_bytes' 'C: chunk with the cap equals the ping-pong loop of the parent'
# the visit
mutate visit-first src/inkling2/ink_flow.hpp 'st.ring_n = 1;' 'st.ring_n = 2;' 'V: the call log of the visit equals the log of the parent loop'
mutate visit-resident src/inkling2/ink_flow.hpp 'if (!card.resident(err)) return false;' '' 'V: the visit breaks a rule of the fake card'
mutate visit-compute-buf src/inkling2/ink_flow.hpp 'return card.compute(st_.chunk_at(i0), static_cast<int>(st_.slot(i0)), err);' 'return card.compute(st_.chunk_at(i0), static_cast<int>(st_.slot(i0)) ^ 1, err);' 'V: the visit breaks a rule of the fake card'
mutate visit-tail src/inkling2/ink_flow.hpp 'if (st_.chunk_tail(i) && !card.tail(' 'if (false && !card.tail(' 'V: the visit breaks a rule of the fake card'
mutate visit-head src/inkling2/ink_flow.hpp 'if (st_.chunk_head(i) && !card.head(' 'if (false && !card.head(' 'V: the visit breaks a rule of the fake card'
mutate visit-offset src/inkling2/ink_flow.hpp 'st_.offset(i), err)' 'st_.offset(i) + 256, err)' 'V: the visit breaks a rule of the fake card'
mutate visit-expert src/inkling2/ink_flow.hpp 'ch.eids[j], st_.offset(i)' 'ch.eids[0], st_.offset(i)' 'V: the visit breaks a rule of the fake card'
mutate visit-empty src/inkling2/ink_flow.hpp 'if (chunks.empty()) return card.resident(err);' 'if (chunks.empty()) return true;' 'V: the call log of the visit equals the log of the parent loop'
mutate visit-step src/inkling2/ink_flow.hpp 'st.spec_il = il;' 'st.spec_il = il + 1;' 'V: the visit and the parent loop both finish'
mutate visit-index src/inkling2/ink_flow.hpp 'const size_t j = i - (ci == 0 ? 0 : st_.buf_end[ci - 1]);' 'const size_t j = 0;' 'V: the visit breaks a rule of the fake card'
# the helpers of the core and the stage object
mutate tail-rule src/one/core/one_tier.hpp 'bool chunk_tail(size_t i) const { return i + 1 == buf_end[chunk_of(i)]; }' 'bool chunk_tail(size_t i) const { return i == buf_end[chunk_of(i)]; }' 'N: chunk_head and chunk_tail with 2 chunks'
mutate head-rule src/one/core/one_tier.hpp 'return i == (c == 0 ? 0 : buf_end[c - 1]);' 'return i == (c == 0 ? 0 : buf_end[c - 1] + 1);' 'N: chunk_head and chunk_tail with 2 chunks'
mutate nop-wait src/one/core/one_tier.hpp 'err = "driver B waits for a read, and this family has no read";' 'err = "";' 'N: a wait for a read on the no-op port is a fault with a text'
mutate alloc-free src/one/core/one_dev_stage.cuh 'if (buf[0]) release_one(0);' 'if (false) release_one(0);' 'S: alloc_pair makes the same cudaMalloc and cudaFree calls in the same order'
mutate alloc-skip src/one/core/one_dev_stage.cuh 'if (tries[i] == 0) continue;' '' 'S: a size of 0 is skipped'
mutate alloc-order src/one/core/one_dev_stage.cuh 'if (alloc_one(0, tries[i], buf[0]) && alloc_one(1, tries[i], buf[1])) return true;' 'if (alloc_one(1, tries[i], buf[1]) && alloc_one(0, tries[i], buf[0])) return true;' 'S: buffer 0 is made by the first call'
mutate alloc-bytes src/one/core/one_dev_stage.cuh '        bytes = 0;
        return false;
    }
    cudaError_t copy_h2d(int b' '        return false;
    }
    cudaError_t copy_h2d(int b' 'S: all sizes are 0'

mutate_hyb() {   # $1 = name; $2 = the text in ink_hybrid.cuh; $3 = the text that replaces it; $4 = the text that the failing wiring output must hold
    local h="$T/hyb_mut.cuh"
    python3 -I -B -c 'import sys
s = open(sys.argv[1], encoding="utf-8").read()
if s.count(sys.argv[3]) != 1: sys.exit(1)
open(sys.argv[2], "w", encoding="utf-8").write(s.replace(sys.argv[3], sys.argv[4]))' "$HYB" "$h" "$2" "$3" || fail "M $1: the text to change is not one time in ink_hybrid.cuh"
    python3 -I -B "$T/wiring.py" "$h" "$RUN" "$E2" > "$T/mut.txt" 2>&1 && fail "M $1: case W passed with the change"
    grep -qF -- "$4" "$T/mut.txt" || { head -5 "$T/mut.txt"; fail "M $1: case W failed, but not with '$4'"; }
    NMUT=$((NMUT + 1))
    echo "INK-FLOW M: mutation $1 (ink_hybrid.cuh) is caught: $(grep -m1 -F -- "$4" "$T/mut.txt" | cut -c1-140)"
}
mutate_hyb own-size 'one_stage::pf_slot_bytes(max_exp_bytes, pf_policy(), max_each)' 'std::max<size_t>((max_exp_bytes + 255ull) & ~255ull, 32ull << 20)' 'W5 ink_hybrid.cuh does not call one_stage::pf_slot_bytes'
mutate_hyb own-tries 'one_stage::pf_tries(max_exp_bytes, pf_policy(), tries)' '(tries[0] = max_exp_bytes, tries[1] = max_exp_bytes, 2)' 'W5b ink_hybrid.cuh does not call one_stage::pf_tries'
mutate_hyb own-alloc 'if (!pf_core.alloc_pair(tries, n)) {' 'if (!(cudaMalloc((void**)&d_pf_stage[0], tries[0]) == cudaSuccess)) {' 'W7 ink_hybrid.cuh does not call alloc_pair'
mutate_hyb own-malloc 'pf_stage_bytes = pf_core.bytes;
        return true;' 'cudaMalloc(&d_pf_stage[0], 1);
        pf_stage_bytes = pf_core.bytes;
        return true;' 'W8 ink_hybrid.cuh allocates a prefill stage buffer'
mutate_hyb own-chunk 'one_stage::chunk(host_list, bbp, hyb.pf_stage_bytes, chunks, max_e_per_chunk);' 'one_stage::chunk(host_list, bbp, hyb.pf_stage_bytes, chunks);' 'W12 the ping-pong path does not give the cap'
mutate_hyb t1r1-own-chunk 'one_stage::chunk(t1r1_staged, bb1, t1s_bytes, t1r1_chunks);' '{ size_t used = 0, b = 1; if (used + b > 0) { } }' 'W11 ink_hybrid.cuh holds an own chunk loop'
mutate_hyb no-visit-pp 'ink_flow::run(pf_card, ip, chunks, pf_err)' 'true' 'W13 T1STAGE and the ping-pong path do not call ink_flow::run'
mutate_hyb no-visit-t1 'ink_flow::run(t_card, ip, chunks, t_err)' 'true' 'W13 T1STAGE and the ping-pong path do not call ink_flow::run'
mutate_hyb own-buf 'auto pf_compute = [&](size_t, int buf, std::string&) {' 'auto pf_compute = [&](size_t ci, int, std::string&) { const int buf = (int)(ci & 1);' 'W18 ink_hybrid.cuh picks the buffer of a chunk'
mutate_hyb old-size 'bool pf_open(size_t max_exp_bytes) {' 'static size_t pf_stage_size(size_t m) noexcept { return m; }
    bool pf_open(size_t max_exp_bytes) {' 'W1 ink_hybrid.cuh holds'
mutate_hyb old-alloc 'bool pf_open(size_t max_exp_bytes) {' 'bool alloc_pf_stage(size_t m) { return pf_open(m); }
    bool pf_open(size_t max_exp_bytes) {' 'W2 ink_hybrid.cuh holds'
mutate_hyb no-include '#include "../ink_flow.hpp"' '' 'W14 ink_hybrid.cuh does not include ink_flow.hpp'

echo "INK-FLOW: $NMUT mutations caught"
echo "PASS INK-FLOW"
