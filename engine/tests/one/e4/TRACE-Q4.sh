#!/bin/bash
# TRACE-Q4.sh - unit TRACE-Q4 (desk/qwen4/plan/rulings/RULING-TRACE-ONE.md section 8.2): the Qwen4 family gives its launch count and its host waits to the ONE step record of the core. ASD-STE100.
# R1 to R4 are source rules: they need no compiler and no card (the form of Q-STEP.sh case J). R5 runs Q-STEP.sh and run_syntax.sh (g++ only).
#   R1  each cudaStreamSynchronize( of the 2 .cu files stands in strata_ot_wait( , and each blocking cudaMemcpy( of qwen4_trunk_ops.cu too (the copy of n_commit). The 2 blocking copies
#       of the plain step in the other files too: CudaMtpPrims::embed (qwen4_mtp.cu, the token ids) and KvCard::sync_slot (qwen4_family_mem.cu, the page table). Unit E4-FIX3, TRACE2-r1 T1 and T2.
#   R2  19 lines Q4_CALL(); in qwen4_trunk_ops.cu, and Q4_CALL(); is the first line of each of the 19 device methods (17 of CudaTrunkOps, run_dev and run_lane of CudaMoeBackend);
#       each of the 2 classes has take_calls(): declared in the .hpp; it gives the count and sets it to 0.
#   R3  exactly 1 strata_ot_launch_add( in qwen4_family_step.cu, in trunk_pass, after its last strata_ot_wait( , with the calls of the 2 objects.
#   R4  no clock, no record and no file in the 3 files of the family (the clock and the record are in core/one_trace.hpp).
#   R5  Q-STEP.sh passes with no change (g++ -c of qwen4_family_step.cu); run_syntax.sh passes (g++ -fsyntax-only of qwen4_trunk_ops.cu and qwen4_mtp.cu); g++ -fsyntax-only of qwen4_family_mem.cu.
#   M   mutations of copies; each must make the named rule fail.
# This test CANNOT check: the nvcc compile, the run on a card, the values of n_launch and n_host_wait in a real leg (CARD OWED: the box build and leg C0).
# It prints PASS TRACE-Q4 and exits 0, or the failed rules and exit 1. Run from any folder in WSL or Linux.
# Switches for the failing-first run: ONE_TRQ4_OPS, ONE_TRQ4_HPP, ONE_TRQ4_STEP, ONE_TRQ4_MTP, ONE_TRQ4_MEM (the 5 files under test).
set -e
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
OPS=${ONE_TRQ4_OPS:-$S/src/qwen4/qwen4_trunk_ops.cu}
HPP=${ONE_TRQ4_HPP:-$S/src/qwen4/qwen4_trunk_ops.hpp}
STEP=${ONE_TRQ4_STEP:-$S/src/qwen4/qwen4_family_step.cu}
MTP=${ONE_TRQ4_MTP:-$S/src/qwen4/qwen4_mtp.cu}
MEM=${ONE_TRQ4_MEM:-$S/src/qwen4/qwen4_family_mem.cu}
O=${TMPDIR:-/tmp}/trace_q4_test.$$
mkdir -p "$O"; trap 'rm -rf "$O"' EXIT
fail() { echo "FAIL TRACE-Q4: $*"; exit 1; }
for f in "$OPS" "$HPP" "$STEP" "$MTP" "$MEM"; do [ -f "$f" ] || fail "$f does not exist"; done

code() { sed 's#//.*$##' "$1"; }                       # the code lines of a file (the comments off)
count() { { grep -oF -- "$1" || true; } | wc -l; }     # how many times the fixed text $1 stands in the standard input (also 2 times on one line)

METHODS_OPS="begin_step matmul copy_rows norm_rope gate_mul hc_read hc_write kv_append qsa_attention gdn_step window_commit router_topk swiglu row_sigmoid_scale moe_combine ple_gather ple_postops"
METHODS_MOE="run_dev run_lane"

body() { awk -v head="^bool $1[(]" '$0 ~ head { f = 1 } f { print } f && /^}/ { exit }'; }   # one function of the code in the standard input ($1 = Class::method)
step_copy() {   # $1 = a .cu, $2 = its function on the plain step: 1 or more blocking cudaMemcpy( and each one in strata_ot_wait. No output = it holds.
    local all in
    all=$(code "$1" | body "$2" | count 'cudaMemcpy(')
    in=$(code "$1" | body "$2" | count 'strata_ot_wait([&] { return cudaMemcpy(')
    if [ "$all" = 0 ] || [ "$all" != "$in" ]; then printf ' %s: %s of %s blocking cudaMemcpy( are bare (there must be 1 or more, and 0 bare).' "$2" "$((all - in))" "$all"; fi
}

rule1() {   # $1 = qwen4_trunk_ops.cu, $2 = qwen4_family_step.cu, $3 = qwen4_mtp.cu, $4 = qwen4_family_mem.cu
    local f all in bare=0 wrapped=0 copies other
    for f in "$1" "$2"; do
        all=$(code "$f" | count 'cudaStreamSynchronize(')
        in=$(code "$f" | count 'strata_ot_wait([&] { return cudaStreamSynchronize(')
        bare=$((bare + all - in)); wrapped=$((wrapped + in))
    done
    all=$(code "$1" | count 'cudaMemcpy(')
    in=$(code "$1" | count 'strata_ot_wait([&] { return cudaMemcpy(')
    copies=$((all - in))
    other="$(step_copy "$3" CudaMtpPrims::embed)$(step_copy "$4" KvCard::sync_slot)"
    if [ "$bare" != 0 ] || [ "$copies" != 0 ] || [ -n "$other" ]; then echo "R1: $bare bare cudaStreamSynchronize( in the 2 .cu files, $copies bare blocking cudaMemcpy( in qwen4_trunk_ops.cu.$other"; return 1; fi
    echo "$wrapped waits, $in blocking copy of qwen4_trunk_ops.cu and the copies of embed and sync_slot stand in strata_ot_wait"
}

first_line_is_call() {   # $1 = the code of the .cu, $2 = class, $3 = method
    awk -v head="^(void|bool) $2::$3[(]" '
        f == 1 { sub(/^[ \t]+/, ""); ok = ($0 ~ /^Q4_CALL[(][)];/); exit }
        $0 ~ head { if ($0 !~ /[{][ \t]*$/) exit; f = 1 }
        END { exit ok ? 0 : 1 }' "$1"
}

rule2() {   # $1 = qwen4_trunk_ops.cu, $2 = qwen4_trunk_ops.hpp
    local n m c miss="" decl reset
    code "$1" > "$O/ops_code.txt"
    n=$(count 'Q4_CALL();' < "$O/ops_code.txt")
    for m in $METHODS_OPS; do first_line_is_call "$O/ops_code.txt" CudaTrunkOps "$m" || miss="$miss CudaTrunkOps::$m"; done
    for m in $METHODS_MOE; do first_line_is_call "$O/ops_code.txt" CudaMoeBackend "$m" || miss="$miss CudaMoeBackend::$m"; done
    if [ "$n" != 19 ] || [ -n "$miss" ]; then echo "R2: $n lines Q4_CALL(); (must be 19); no Q4_CALL(); as the first line of:${miss:- none}"; return 1; fi
    decl=$(code "$2" | count 'long long take_calls();')
    reset=$(count 'p_->n_call = 0;' < "$O/ops_code.txt")
    for c in CudaTrunkOps CudaMoeBackend; do
        [ "$(count "long long $c::take_calls()" < "$O/ops_code.txt")" = 1 ] || { echo "R2: the .cu does not define $c::take_calls() one time"; return 1; }
    done
    if [ "$decl" != 2 ] || [ "$reset" != 2 ]; then echo "R2: take_calls is declared $decl times in the .hpp (must be 2) and the count goes back to 0 in $reset places (must be 2)"; return 1; fi
    echo "19 device methods count their call"
}

rule3() {   # $1 = qwen4_family_step.cu
    local n feed last
    code "$1" > "$O/step_code.txt"
    n=$(count 'strata_ot_launch_add(' < "$O/step_code.txt")
    [ "$n" = 1 ] || { echo "R3: $n strata_ot_launch_add( in qwen4_family_step.cu (must be 1)"; return 1; }
    awk '/bool trunk_pass[(]/ { f = 1 } /bool commit_slot[(]/ { f = 0 } f' "$O/step_code.txt" > "$O/pass.txt"
    feed=$({ grep -nF 'strata_ot_launch_add(' "$O/pass.txt" || true; } | cut -d: -f1)
    last=$({ grep -nF 'strata_ot_wait(' "$O/pass.txt" || true; } | tail -1 | cut -d: -f1)
    if [ -z "$feed" ] || [ -z "$last" ] || [ "$feed" -le "$last" ]; then echo "R3: the feed is not in trunk_pass after its last strata_ot_wait( (feed line '$feed', last wait line '$last' of trunk_pass)"; return 1; fi
    { grep -F 'strata_ot_launch_add(' "$O/pass.txt" | grep -F 'ops_->take_calls()' | grep -qF 'be_->take_calls()'; } || { echo "R3: the feed does not take the calls of ops_ and of be_"; return 1; }
    echo "one feed at the end of trunk_pass"
}

rule4() {   # the 3 files
    local f hit
    for f in "$@"; do
        hit=$(code "$f" | grep -nE 'steady_clock|system_clock|high_resolution_clock|clock_gettime|gettimeofday|strata_ot_now_ns|strata_ot_step|strata_ot_event|strata_ot_mem|strata_ot_request_end|fopen' | head -3)
        [ -z "$hit" ] || { echo "R4: $(basename "$f") holds a clock, a record or a file: $hit"; return 1; }
    done
    echo "no clock, no record and no file in the family"
}

bad=0
run() { local name=$1 msg; shift; if msg=$("$@"); then echo "TRACE-Q4 $name holds: $msg"; else echo "FAIL TRACE-Q4 $msg"; bad=$((bad + 1)); fi; }
run R1 rule1 "$OPS" "$STEP" "$MTP" "$MEM"
run R2 rule2 "$OPS" "$HPP"
run R3 rule3 "$STEP"
run R4 rule4 "$OPS" "$HPP" "$STEP"
[ "$bad" = 0 ] || fail "$bad source rules do not hold"

# ---- R5: the host tests of the 2 .cu files ------------------------------------------------------------------------------------------------------------------------
bash "$D/Q-STEP.sh" > "$O/qstep.out" 2>&1 || fail "R5 Q-STEP.sh did not pass: $(tail -3 "$O/qstep.out")"
[ "$(tail -1 "$O/qstep.out")" = "PASS Q-STEP" ] || fail "R5 Q-STEP.sh did not print PASS Q-STEP"
bash "$S/tests/one/b3b4cuda/run_syntax.sh" "$S" > "$O/syntax.out" 2>&1 || fail "R5 run_syntax.sh did not pass: $(tail -3 "$O/syntax.out")"
grep -q 'qwen4_trunk_ops.cu OK' "$O/syntax.out" || fail "R5 run_syntax.sh did not check qwen4_trunk_ops.cu"
grep -q 'qwen4_mtp.cu OK' "$O/syntax.out" || fail "R5 run_syntax.sh did not check qwen4_mtp.cu"
g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -x c++ -I "$S/src" -I "$S/include" -I "$S/tests/one/b3b4cuda/syntax" "$S/src/qwen4/qwen4_family_mem.cu" > "$O/mem.out" 2>&1 || fail "R5 g++ -fsyntax-only of qwen4_family_mem.cu: $(head -5 "$O/mem.out")"   # the command of Q-MEM.sh case E
echo "TRACE-Q4 R5 holds: Q-STEP.sh passes, run_syntax.sh checks qwen4_trunk_ops.cu and qwen4_mtp.cu, qwen4_family_mem.cu passes the syntax check"

# ---- M: the mutations ----------------------------------------------------------------------------------------------------------------------------------------------
cat > "$O/mut.py" <<'PY'
import sys
src, dst, pairs = sys.argv[1], sys.argv[2], sys.argv[3:]
t = open(src).read()
for old, new in zip(pairs[::2], pairs[1::2]):
    if old not in t:
        sys.exit("the text to change is not in the file: " + old)
    t = t.replace(old, new, 1)
open(dst, "w").write(t)
PY
mutate() {   # $1 = name; $2 = file; pairs "old" "new"; then "--" and the rule with its files (the file $2 is replaced by the changed copy)
    local name=$1 src=$2 a msg pairs=() args=()
    shift 2
    while [ "$1" != "--" ]; do pairs+=("$1" "$2"); shift 2; done
    shift
    python3 -I "$O/mut.py" "$src" "$O/mut_$name" "${pairs[@]}" || fail "M $name: the text to change is not in the file"
    for a in "$@"; do if [ "$a" = "$src" ]; then args+=("$O/mut_$name"); else args+=("$a"); fi; done
    if msg=$("${args[@]}"); then fail "M $name: the rule holds with the mutation (the test does not see it)"; fi
    echo "TRACE-Q4 M: mutation $name is caught: $msg"
}
NL=$'\n'
FEED='strata_ot_launch_add(ops_->take_calls() + be_->take_calls());'
LAST_WAIT='if (strata_ot_wait([&] { return cudaStreamSynchronize(st_); }) != cudaSuccess) { cudaGetLastError(); return no(why, "the wait for the logits rows failed"); }'
mutate one_count_line_removed "$OPS" "    Q4_CALL();$NL" "" -- rule2 "$OPS" "$HPP"
mutate count_line_not_first "$OPS" "Q4_CALL();$NL    Impl& m = *p_;$NL    if (n_tok < 1" "Impl& m = *p_;$NL    Q4_CALL();$NL    if (n_tok < 1" -- rule2 "$OPS" "$HPP"
mutate count_not_reset "$OPS" "p_->n_call = 0;" "" -- rule2 "$OPS" "$HPP"
R1=(rule1 "$OPS" "$STEP" "$MTP" "$MEM")
EMBED_COPY='cudaMemcpy(in_.tok_dev, tok, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice)'
TABLE_COPY='cudaMemcpy(page_table_[(size_t) slot], pt.data(), pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice)'
mutate bare_wait_ops "$OPS" 'strata_ot_wait([&] { return cudaStreamSynchronize(m.st); }), "begin_step sync"' 'cudaStreamSynchronize(m.st), "begin_step sync"' -- "${R1[@]}"
mutate bare_copy_ops "$OPS" 'strata_ot_wait([&] { return cudaMemcpy(m.n_commit, &nk, sizeof nk, cudaMemcpyHostToDevice); })' 'cudaMemcpy(m.n_commit, &nk, sizeof nk, cudaMemcpyHostToDevice)' -- "${R1[@]}"
mutate bare_wait_step "$STEP" "$LAST_WAIT" 'if (cudaStreamSynchronize(st_) != cudaSuccess) { cudaGetLastError(); return no(why, "the wait for the logits rows failed"); }' -- "${R1[@]}"
mutate bare_copy_embed "$MTP" "strata_ot_wait([&] { return $EMBED_COPY; })" "$EMBED_COPY" -- "${R1[@]}"
mutate bare_copy_page_table "$MEM" "strata_ot_wait([&] { return $TABLE_COPY; })" "$TABLE_COPY" -- "${R1[@]}"
mutate no_feed "$STEP" "$FEED" "" -- rule3 "$STEP"
mutate feed_before_the_last_wait "$STEP" "$FEED" "" "$LAST_WAIT" "$FEED$NL        $LAST_WAIT" -- rule3 "$STEP"

echo "PASS TRACE-Q4"
