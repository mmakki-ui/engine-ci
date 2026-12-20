#!/usr/bin/env bash
# engine/tests/one/e4/FLOW-LIFT.sh - unit U8 FLOW-LIFT (desk/qwen4/plan/rulings/CORE-REDESIGN-14dec.md sections 4.3 and 7). ASD-STE100.
# engine/src/one/core/one_tier.hpp: driver B of the tier lever, the flow (the host drives): the queue of items, the slot of each item, the
# order of the reads and the copies, the batch bounds, the VRAM shares, the order of the visits. DeepSeek calls it (dsv41/ds4_model.cu).
# Done-test: this script prints "PASS FLOW-LIFT" and exits 0. It needs g++ and python3 in WSL or Linux. No CUDA, no card, no box.
# What it does:
#   A  the header holds driver B (struct FlowState) and builds alone with warnings as errors; no file of a family folder in its dependency list.
#   B  the program flow_lift_test.cpp: K T N E P S R U X Y G L F cases (see its head) and Z, the replay of the read trace of record with a
#      fake card (a ring and a staging area in host memory) and the REAL core queue (core/one_io.hpp) on a toy file:
#        fixture  data/flow_trace_slice.tsv: the first 4 layers of the 3 reads of kitab-a-1/run-W1A/a.u1.read-trace.tsv (values copied);
#        full     the 40 layers of the 3 reads (120 layers, 20075 items), when that file is on the PC (FLOW_TRACE; default: the desk path).
#      The item order (index, layer, expert, kind, likely, unpicked), the batch bounds and rows, the VRAM shares, the ring slot of each item
#      (index modulo the ring) and the staging slot (the ordinal of the staged items modulo the staging slots) must be equal to the trace.
#   D  source rules of one_tier.hpp: no card word, no getenv, no model name, no literal of 4 digits or more, no class *Pool, no one_route( call.
#   W  the wiring of DeepSeek (dsv41/ds4_model.cu, FLOW_MODEL): it calls driver B (pump, layer, spec, rest, push_item, take_stage, early, count_unpicked,
#      pick_by_chance, flow_kind, batch_bounds, slot), it holds no second copy of a moved rule, and its 2 ports have each call that the core makes.
#   M  mutations of a copy of one_tier.hpp (each must make case B fail in the named check) and of a copy of ds4_model.cu (each must make case W fail).
# FLOW_SRC (default src/one/core/one_tier.hpp): the header under test; a path that does not exist, or a header with no driver B, gives the
# failing-first run.
set -u
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
E=$(cd "$D/../../.." && pwd)
SRC=${FLOW_SRC:-$E/src/one/core/one_tier.hpp}
MODEL=${FLOW_MODEL:-$E/src/dsv41/ds4_model.cu}
TRACE_FULL=${FLOW_TRACE:-/redacted/claude-transcripts/portable-ai-drive/desk/qwen4/box-steps-14dec-kitab/kitab-a-1/run-W1A/a.u1.read-trace.tsv}
# the toy file needs a file system that takes plain reads: HOME, not /tmp (tmpfs)
T=$(mktemp -d "${FLOW_TMP:-$HOME}/.flow-lift.XXXXXX")
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL FLOW-LIFT: $*"; exit 1; }
CXX="g++ -std=c++17 -pthread -Wall -Wextra -Werror"
[ -f "$SRC" ] || fail "$SRC does not exist"

# ---- A. the header ---------------------------------------------------------------------------------------------------------------------------
grep -q 'struct FlowState' "$SRC" || fail "A driver B is not in $SRC: it has no struct FlowState"
printf '#include FLOW_HDR\n#include FLOW_HDR\nint main() { return 0; }\n' > "$T/alone.cpp"
$CXX -fsyntax-only -I "$E/src" -I "$E/include" -DFLOW_HDR="\"$SRC\"" "$T/alone.cpp" 2> "$T/alone.err" || { head -30 "$T/alone.err"; fail "A one_tier.hpp does not build alone"; }
g++ -std=c++17 -MM -I "$E/src" -I "$E/include" -DFLOW_HDR="\"$SRC\"" "$T/alone.cpp" > "$T/alone.d" 2> "$T/alone.err" || fail "A the dependency list"
grep -qE 'src/(dsv41|qwen4|inkling2)/' "$T/alone.d" && fail "A the header includes a file of a family folder"
echo "FLOW-LIFT A: the header holds driver B, builds alone; no family file"

# ---- B. the program ---------------------------------------------------------------------------------------------------------------------------
build_test() {   # $1 = the header, $2 = the output, $3 = the include flags
    nice -n 19 $CXX -O1 $3 -DTIER_HDR="\"$1\"" "$D/flow_lift_test.cpp" -o "$2" 2> "$T/build.err"
}
build_test "$SRC" "$T/flow" "-I $E/src -I $E/include" || { head -40 "$T/build.err"; fail "B the test program does not build"; }
python3 -I -B "$D/data/flow_trace_slice.py" "$TRACE_FULL" "$T/full.tsv" 40 > "$T/full.txt" 2>&1 && FULL="$T/full.tsv" || FULL=""
if [ -z "$FULL" ]; then echo "FLOW-LIFT B: the full trace is not on this PC ($TRACE_FULL): only the fixture runs"; fi
# the fixture is run with its own header file (a cut of the same trace)
timeout 600 "$T/flow" "$D/data/flow_trace_slice.tsv" "$T/toy.bin" $FULL > "$T/flow.txt" 2>&1 || { grep -v '^\s*$' "$T/flow.txt" | head -30; fail "B the test program did not pass"; }
grep -v '^\s*$' "$T/flow.txt" | tail -6

# ---- D. the source rules ----------------------------------------------------------------------------------------------------------------------
python3 -I -B - "$SRC" <<'PY' || fail "D a source rule of one_tier.hpp is broken"
import re, sys
text = open(sys.argv[1], encoding="utf-8").read()
text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
text = "\n".join(l.split("//")[0] for l in text.split("\n"))
rules = [("a card word", r"(?i)cuda|nvcc|__global__|<<<"), ("getenv", r"getenv"), ("a literal of 4 digits or more", r"(?<![A-Za-z_0-9.])[0-9]{4,}"),
         ("a class *Pool", r"class +[A-Za-z0-9_]*Pool"), ("a direct one_route( call", r"(?<![A-Za-z0-9_])one_route\s*\("),
         ("a model name", r"(?i)qwen|deepseek|inkling|dsv4|hy4|ds4")]
bad = [name for name, rx in rules if re.search(rx, text)]
if bad:
    print("FLOW-LIFT D: " + ", ".join(bad))
    sys.exit(1)
print("FLOW-LIFT D: the source rules hold")
PY

# ---- W. the wiring of DeepSeek ----------------------------------------------------------------------------------------------------------------
cat > "$T/wiring.py" <<'PY'
import re, sys
core = open(sys.argv[1], encoding="utf-8").read()
model = open(sys.argv[2], encoding="utf-8").read()
bad = []
a = model.find("bool flow_issue(")
b = model.find("bool flow_layer(")
if a < 0 or b < a:
    print("FLOW-LIFT W: the flow region (flow_issue .. flow_layer) is not in ds4_model.cu")
    sys.exit(1)
region = model[a:b]
need = [("struct DsItem : ::strata::one::tier::FlowItem", 1), ("struct Chunk : ::strata::one::tier::FlowState<DsItem>", 1),
        ("return c.pump(pt, err);", 1), ("return c.layer(pt, k, L0.il, L0.pv_n, b, err);", 1), ("c.take_stage()", 2),
        ("c.push_item(l.il, mi, k, e, v)", 1), ("c.early(ds4_one_rows::spec_waste())", 1), ("c.spec(k, il, l.pv_n, l.host_list, l.n_exp, vs,", 1),
        ("::strata::one::tier::pick_by_chance(", 1), ("c.count_unpicked(b);", 1), ("c.rest(l.host_list, vs, l.pv_n, b,", 1),
        ("::strata::one::tier::flow_kind(it.direct, it.pin, it.after, it.stage, it.ram != nullptr)", 1), ("c.batch_bounds(i0, i1, b, bc);", 1),
        ("if (tail) {", 1), ("rt_v1 = rt_v0, rt_vt1 = rt_vt, rt_va = v0;", 1), ("c.dma_ev[c.slot(i)]", 1)]
for text, n in need:
    if model.count(text) != n:
        bad.append("ds4_model.cu has '%s' %d times, it must have %d" % (text, model.count(text), n))
gone = ["flow_next", "fl_rows", "ring_batch_end", "ring_batch_max", "n_file++", "items.size() > 4096", "std::deque<Item> items", "struct Item {"]
for text in gone:
    if text in model:
        bad.append("ds4_model.cu still holds the moved text '%s'" % text)
for text in ["% R", "% (size_t) c.ring_n", "% (uint64_t) c.S", "stable_sort", "std::exp(", "std::log1p("]:
    if text in region:
        bad.append("the flow region of ds4_model.cu holds the moved rule '%s'" % text)
# the order of flow_rest (the parent order): the unpicked likely ones are counted, the read split and the prompt lane decide which experts leave the
# stream, then the rest of the picks is pushed; the pushes come last because the 2 decisions take experts out of them
fr = model.find("void flow_rest(")
body = model[fr:model.find("\n    }\n", fr)] if fr >= 0 else ""
order = ["c.count_unpicked(b);", "rs_plan(c, l, b);", "pl_decide(c, l, b);", "c.rest(l.host_list"]
pos = [body.find(t) for t in order]
if min(pos) < 0 or pos != sorted(pos):
    bad.append("flow_rest does not call count_unpicked, rs_plan, pl_decide and rest in this order (positions %s)" % pos)
# each call that the core makes on a port is a method of a port of the family (the completeness list is read from the core, not written)
calls = sorted(set(re.findall(r"\bpt\.(\w+)\(", core[core.find("bool pump(Port&"):])))
pa = model.find("struct FlowPumpPort {")
ports = model[pa:b] if pa >= 0 else ""
for name in calls:
    if not re.search(r"\b(void|bool|int|size_t)\s+" + name + r"\(", ports):
        bad.append("the core calls pt.%s(...) and a port of ds4_model.cu has no method %s" % (name, name))
if len(calls) < 18:
    bad.append("the list of port calls read from the core has %d names (18 or more are expected)" % len(calls))
if bad:
    for x in bad:
        print("FLOW-LIFT W: " + x)
    sys.exit(1)
print("FLOW-LIFT W: ds4_model.cu calls driver B and holds no second copy of a moved rule; %d port calls, each one has its method" % len(calls))
PY
python3 -I -B "$T/wiring.py" "$SRC" "$MODEL" || fail "W the wiring of DeepSeek"

# ---- M. mutations: each must make case B fail in the named check ------------------------------------------------------------------------------------
mkdir -p "$T/mirror/one/core"
for e in "$E"/src/one/core/*; do [ "$(basename "$e")" = one_tier.hpp ] || ln -s "$e" "$T/mirror/one/core/$(basename "$e")"; done
ln -s "$E/src/one/opt" "$T/mirror/one/opt"
NMUT=0
if [ "${FLOW_QUICK:-0}" = 1 ]; then echo "PASS FLOW-LIFT (quick: A B D only, FLOW_QUICK=1; the mutations did not run)"; exit 0; fi
mutate() {   # $1 = name; $2 = the text in the header; $3 = the text that replaces it; $4 = the text that the failing output must hold
    [ "${FLOW_MUT:-all}" = model ] && return 0   # (a desk switch: only the mutations of ds4_model.cu run)
    local h="$T/mirror/one/core/one_tier.hpp" flags="-I $T/mirror -I $E/src -I $E/include"
    rm -f "$h"
    python3 -I -B -c 'import sys
s = open(sys.argv[1], encoding="utf-8").read()
if s.count(sys.argv[3]) != 1: sys.exit(1)
open(sys.argv[2], "w", encoding="utf-8").write(s.replace(sys.argv[3], sys.argv[4]))' "$SRC" "$h" "$2" "$3" || fail "M $1: the text to change is not one time in the header"
    build_test "$h" "$T/mut" "$flags" || { head -20 "$T/build.err"; fail "M $1: the changed header does not build"; }
    timeout 300 "$T/mut" "$D/data/flow_trace_slice.tsv" "$T/toy.bin" > "$T/mut.txt" 2>&1 && fail "M $1: the program passed with the change"
    grep -qF -- "$4" "$T/mut.txt" || { grep '^FAIL' "$T/mut.txt" | head -5; fail "M $1: the program failed, but not in the check '$4'"; }
    NMUT=$((NMUT + 1))
    echo "FLOW-LIFT M: mutation $1 is caught: $(grep -m1 -F -- "$4" "$T/mut.txt" | cut -c1-150)"
}
# the order of the likely items and the slots (spec, pick_by_chance)
mutate ring-slot 'form == kRing ? i % (size_t) ring_n :' 'form == kRing ? (i + 1) % (size_t) ring_n :' 'the slot is i modulo R'
mutate stage-ordinal 'return (int) (n_file++ % (uint64_t) S);' 'return (int) (n_file++ % (uint64_t) (S - 1));' 'T the staging slot is the ordinal modulo S'
mutate batch-bmax 'one_stage::ring_batch_end(le, i0, one_stage::ring_batch_max((size_t) ring_n), (size_t) ring_n)' 'one_stage::ring_batch_end(le, i0, (size_t) ring_n, (size_t) ring_n)' 'F RING: the batch of the ring'
mutate vram-share '(int64_t) (n_comp - lb)' '(int64_t) (n_comp - lb + 1)' 'L the VRAM shares and the tail'
mutate vram-tail 'if (!pt.vram(v_done, pv_n, true, err)) return false;' '' 'L the VRAM shares and the tail'
mutate vram-flag 'if (!pt.vram(v_done, pv_n, true, err)) return false;' 'if (!pt.vram(v_done, pv_n, false, err)) return false;' 'L only the last share is the tail'
mutate early-ring 'it_spec < 2u * (uint64_t) ring_n' 'it_spec < 3u * (uint64_t) ring_n' 'E 41 of 200 unpicked'
mutate early-waste '(double) it_spec_unused <= waste * (double) it_spec' '(double) it_spec_unused < waste * (double) it_spec' 'E 40 of 200 unpicked'
mutate spec-slots $'        for (int e : cand) {\n            vs[e] = pv_n + j++;' $'        for (int e : cand) {\n            vs[e] = pv_n + j;' 'S the likely ones take the first virtual slots'
mutate pick-unstable 'std::stable_sort(cand.begin()' 'std::sort(cand.begin()' 'FAIL FLOW-LIFT: P '
mutate pick-cap 'if (cand.size() > cap) cand.resize(cap);' 'if (cand.size() > cap + cap) cand.resize(cap);' 'P pick_by_chance equals the text of the parent'
mutate pick-early 'if (!early) break;' 'if (!early && false) break;' 'P pick_by_chance equals the text of the parent'
mutate pick-skip '!skip(e, picks * p)' '!skip(e, p)' 'P the skip gets picks times the share'
mutate unpicked 'if (b[(size_t) v + 1] == b[(size_t) v]) ++it_spec_unused;' 'if (b[(size_t) v + 1] < b[(size_t) v]) ++it_spec_unused;' 'U one likely one is unpicked'
mutate rest-rows 'b[(size_t) v + 1] > b[(size_t) v] && !skip(v)' 'b[(size_t) v + 1] >= b[(size_t) v] && !skip(v)' 'R only slots after the likely ones'
mutate rest-skip 'b[(size_t) v + 1] > b[(size_t) v] && !skip(v)' 'b[(size_t) v + 1] > b[(size_t) v] && !(skip(v) && false)' 'R only slots after the likely ones'
mutate rest-first 'v >= pv_n + n_spec &&' 'v >= pv_n &&' 'R only slots after the likely ones'
# the pump
mutate pump-ready 'if (it.left.load(std::memory_order_acquire) != 0) break;' '' 'G c the second item is in flight'
mutate pump-bad 'if (it.bad.load(std::memory_order_acquire)) {' 'if (false) {' 'G b a bad item fails the pump'
mutate pump-kick 'if (a != b) pt.kick();' '' 'G b the DMA before the bad item is kicked'
mutate pump-stage 'if ((size_t) prev >= n_dma) break;' '' 'G d5 no event query'
mutate pump-window 'while (n_dma < n_read && n_dma < window_end()) {' 'while (n_dma < n_read) {' 'G a all 5 reads out, 4 DMAs'
mutate pump-cache 'wait = (size_t) it.after >= base && fit((size_t) it.after).left.load(std::memory_order_acquire) != 0;' 'wait = false;' 'G f a reader waits while the writer is not done'
mutate pump-direct 'if (n_comp <= n_read - r) break;' '' 'G e item 2 needs ring slot 0'
# the order of the visits
mutate next-lm 'if (lm) {   // layer-major' 'if (!lm) {   // layer-major' 'FAIL FLOW-LIFT: N next'
mutate next-yoco 'if (fl_yoco < 0 || *k2 >= fl_cut_k || *il2 < fl_yoco) return true;' 'if (fl_yoco < 0 || *k2 >= fl_cut_k) return true;' 'N next is the first visit that has experts'
mutate rows-cut 'return fl_yoco >= 0 && k == fl_cut_k && il >= fl_yoco ? t - fl_cut_r : t;' 'return fl_yoco >= 0 && k == fl_cut_k && il >= fl_yoco ? t : t - fl_cut_r;' 'N the rows of a visit'
# the layer
mutate layer-step 'if (spec_k != k || spec_il != il) {' 'if (spec_k != k) {' 'L out of step fails'
mutate layer-cut 'pt.cut(i0, batch_end(le, i0))' 'batch_end(le, i0)' 'L the cut of the read split ends the first batch'
mutate layer-trim $'        pt.layer_end(lb, le);\n        trim();' $'        pt.layer_end(lb, le);' 'L the items that are done leave the queue'
mutate bounds-end 'out[n] = b[(size_t) fit(i1 - 1).v + 1];' 'out[n] = b[(size_t) fit(i1 - 1).v];' 'X the bounds are the starts'
mutate trim-keep 'items.size() > kFlowKeep' 'items.size() > kFlowKeep + 1' 'Y the trim leaves 4096 items'
mutate kind-mem "mem ? 'R' : 'F'" "mem ? 'F' : 'R'" 'K staged from memory is R'
mutate kind-pin "direct ? 'M' : pin >= 0 ? 'D' : after >= 0 ? 'C'" "direct ? 'M' : after >= 0 ? 'C' : pin >= 0 ? 'D'" 'K pin 0 is D'
mutate buf-offset 'return form == kRing ? 0 : buf_off[i];' 'return form == kRing ? 0 : buf_off[i] + 1;' 'F BUFFERS: the offset of a body'
mutate buf-window 'buf_end[std::min(c + (size_t) ring_n - 1, buf_end.size() - 1)]' 'buf_end[std::min(c, buf_end.size() - 1)]' 'F BUFFERS: the window is the next 2 chunks'

mutate_model() {   # $1 = name; $2 = the text in ds4_model.cu; $3 = the text that replaces it; $4 = the text that the failing output must hold
    local h="$T/model_mut.cu"
    python3 -I -B -c 'import sys
s = open(sys.argv[1], encoding="utf-8").read()
if s.count(sys.argv[3]) != 1: sys.exit(1)
open(sys.argv[2], "w", encoding="utf-8").write(s.replace(sys.argv[3], sys.argv[4]))' "$MODEL" "$h" "$2" "$3" || fail "M $1: the text to change is not one time in ds4_model.cu"
    python3 -I -B "$T/wiring.py" "$SRC" "$h" > "$T/mut.txt" 2>&1 && fail "M $1: case W passed with the change"
    grep -qF -- "$4" "$T/mut.txt" || { head -5 "$T/mut.txt"; fail "M $1: case W failed, but not with '$4'"; }
    NMUT=$((NMUT + 1))
    echo "FLOW-LIFT M: mutation $1 (ds4_model.cu) is caught: $(grep -m1 -F -- "$4" "$T/mut.txt" | cut -c1-150)"
}
# the wiring of DeepSeek
mutate_model slot-copy 'c.ring + c.slot(i0) * c.ring_stride, 0, c.ring_stride, bcd, bc, 0, n, T, err' 'c.ring + (i0 % (size_t) c.ring_n) * c.ring_stride, 0, c.ring_stride, bcd, bc, 0, n, T, err' "moved rule '% (size_t) c.ring_n'"
mutate_model stage-copy $'        it.stage = c.take_stage();\n        uint8_t* sb = c.stage' $'        it.stage = (int) (c.n_file++ % (uint64_t) c.S);\n        uint8_t* sb = c.stage' 'n_file++'
mutate_model no-pump 'return c.pump(pt, err);' 'return true;' "'return c.pump(pt, err);' 0 times"
mutate_model no-layer 'return c.layer(pt, k, L0.il, L0.pv_n, b, err);' 'return true;' "'return c.layer(pt, k, L0.il, L0.pv_n, b, err);' 0 times"
mutate_model own-early 'const bool early = c.early(ds4_one_rows::spec_waste());' 'const bool early = true;' "'c.early(ds4_one_rows::spec_waste())' 0 times"
mutate_model no-unpicked 'c.count_unpicked(b);' '' "'c.count_unpicked(b);' 0 times"
mutate_model own-kind '::strata::one::tier::flow_kind(it.direct, it.pin, it.after, it.stage, it.ram != nullptr)' "'F'" "'::strata::one::tier::flow_kind"
mutate_model own-bounds 'c.batch_bounds(i0, i1, b, bc);' 'for (int q = 0; q < n; ++q) bc[q] = b[(size_t) fit(c, i0 + (size_t) q).v]; bc[n] = b[(size_t) fit(c, i1 - 1).v + 1];' "'c.batch_bounds(i0, i1, b, bc);' 0 times"
mutate_model chunk-own 'struct Chunk : ::strata::one::tier::FlowState<DsItem> {' 'struct Chunk {' "'struct Chunk : ::strata::one::tier::FlowState<DsItem>' 0 times"
mutate_model tail-span $'            if (tail) {\n                rt_v1 = rt_v0, rt_vt1 = rt_vt, rt_va = v0;\n                return true;\n            }\n' '' "'if (tail) {' 0 times"
mutate_model unpin-slot 'c.dma_ev[c.slot(i)]' 'c.dma_ev[i % R]' "'c.dma_ev[c.slot(i)]' 0 times"
mutate_model rest-no-split $'        rs_plan(c, l, b);   // one/readsplit: the layer\'s CPU bodies (unset: none)\n' '' 'flow_rest does not call count_unpicked, rs_plan, pl_decide and rest in this order'
mutate_model rest-no-lane $'        if (c.pl_run) pl_decide(c, l, b);   // (lane-v39b: this layer\'s CPU set)\n        // (index order' $'        // (index order' 'flow_rest does not call count_unpicked, rs_plan, pl_decide and rest in this order'
mutate_model rest-swap $'        rs_plan(c, l, b);   // one/readsplit: the layer\'s CPU bodies (unset: none)\n        if (c.pl_run) pl_decide(c, l, b);   // (lane-v39b: this layer\'s CPU set)\n' $'        if (c.pl_run) pl_decide(c, l, b);   // (lane-v39b: this layer\'s CPU set)\n        rs_plan(c, l, b);   // one/readsplit: the layer\'s CPU bodies (unset: none)\n' 'flow_rest does not call count_unpicked, rs_plan, pl_decide and rest in this order'
mutate_model port-kick $'        void kick() { Impl::kick(c.cs); }\n' '' 'has no method kick'
mutate_model port-ring-idle $'        bool ring_idle(size_t r, std::string& err) {' $'        bool ring_idle_x(size_t r, std::string& err) {' 'has no method ring_idle'

echo "FLOW-LIFT: $NMUT mutations caught"
echo "PASS FLOW-LIFT"
