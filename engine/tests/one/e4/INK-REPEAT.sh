#!/usr/bin/env bash
# engine/tests/one/e4/INK-REPEAT.sh - unit U6 INK-TOKEN, part 1: "the CPU path did not repeat". ASD-STE100.
# Records: desk/inkling2/GOAL-GAP.json levers[69] (CPUK v2: "the PARENT forced tier-2 CPU path is not repeatable", repeat_CPU FAIL at 64K);
#          desk/inkling2/EXIT/FABLE-LEVER-GAPS.md:66; desk/qwen4/box-steps-15dec-base/BASELINES.txt:84,101,112,124.
# Design (CR row U6, rulings/CORE-REDESIGN-14dec.md:646): the fix comes first. In engine/src/inkling2/cuda/ink_hybrid.cuh the 3 fixes of "ink/cpuk v3" that change the
# ORDER of memory operations only (not one sum) stood behind the lane switch ink_trace::cpuk(): fix 1 (the host tables filled once, thread safe), fix 3 (the ring and
# the ack of the doorbell: acquire and release), fix 3b (the 2 doorbell kernels: release store, acquire load, system fence, volatile loads). The parent path (lane
# switch off) had none of them. U6 makes the 3 unconditional. NOT in this unit: fix 2, fix 4 (the L3 prefetch reads no value), fix 3a and fix 5 and cpuk_on (they change the
# algorithm or the order of a sum): a source rule below keeps them behind the switch.
# Done-test: this script prints "PASS INK-REPEAT" and exits 0. It needs g++ with ThreadSanitizer, and python3 (WSL or Linux). No CUDA, no card, no box.
# Cases:
#   A  LUT   the 3 host table functions are cut out of ink_hybrid.cuh and built with g++ -fsanitize=thread; 8 threads call them at the same time, with the lane switch
#            stubbed off (the parent path) and on. A race report or a wrong table value is a FAIL. (The base: a race report for the switch off.)
#   B  SRC   source rules on the same file: no gate of the 3 fixes, no flag g_ink_cpuk_v3, the doorbell text of fix 3 and fix 3b is in place, the algorithm gates stay.
#   M  mutations of a copy of ink_hybrid.cuh: each must make A or B fail (the list is in the table MUT below).
# Test hooks: INK_REPEAT_HYBRID (the file to test), INK_REPEAT_CASES (a list of cases, default "A B M").
set -u

# Selector overrides are diagnostic. Only completed cases earn coverage.
fail() { echo "FAIL INK-REPEAT: $*"; exit 1; }
all_cases="A B M"
CASES=${INK_REPEAT_CASES-$all_cases}
read -r -a selected <<< "${CASES//$'\n'/ }"
(( ${#selected[@]} )) || fail "empty INK_REPEAT_CASES"
available=" $all_cases "
for id in "${selected[@]}"; do
    [[ $available == *" $id "* ]] || fail "unknown or duplicate case $id"
    available=${available/" $id "/ }
done
pending=" $all_cases "
complete_case() {
    [[ $pending == *" $1 "* ]] || fail "unexpected completion $1"
    pending=${pending/" $1 "/ }
    echo "BAT-CASE $1"
}
# End selector

D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
E=$(cd "$D/../../.." && pwd)
H=${INK_REPEAT_HYBRID:-$E/src/inkling2/cuda/ink_hybrid.cuh}
T=$(mktemp -d /tmp/ink-repeat.XXXXXX)
trap 'rm -rf "$T"' EXIT
[ -f "$H" ] || fail "the file $H does not exist"

# ---- the extractor (python3, a script file) ------------------------------------------------------------------------------------------------
cat > "$T/ext.py" <<'PY'
import re, sys
# usage: ext.py <file> <what>   what = lut (the 3 table functions) | master (the master thread lambda) | ring | wait (the doorbell kernels)
src = open(sys.argv[1]).read()
what = sys.argv[2]
def block(start_pat, open_ch="{"):
    m = re.search(start_pat, src)
    if not m:
        sys.stderr.write("no text: %s\n" % start_pat); sys.exit(3)
    i = src.index(open_ch, m.end() - 1) if src[m.end() - 1] != open_ch else m.end() - 1
    depth = 0
    j = i
    while j < len(src):
        c = src[j]
        if c == "{": depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0: return src[m.start():j + 1]
        j += 1
    sys.stderr.write("no end: %s\n" % start_pat); sys.exit(3)
if what == "lut":
    out = []
    for pat in (r"inline const float\* e4m3_lut_h\(\) noexcept \{", r"inline const float\* ue8m0_lut_h\(\) noexcept \{", r"inline const int8_t \(\*s15_trit_lut_h\(\) noexcept\)\[5\] \{"):
        out.append(block(pat))
    print("\n".join(out))
elif what == "master":
    print(block(r"master_thr = std::thread\(\[this\]\(\) \{"))
elif what == "ring":
    print(block(r"__global__ void __launch_bounds__\(256\) k_ink_doorbell_ring\("))
elif what == "wait":
    print(block(r"__global__ void __launch_bounds__\(256\) k_ink_doorbell_wait_collect\("))
elif what == "start":
    print(block(r"void start_workers\(int num_threads = 0\) \{"))
else:
    sys.exit(4)
PY

# ---- A. the host tables under ThreadSanitizer ------------------------------------------------------------------------------------------------
case_A() {
    python3 "$T/ext.py" "$H" lut > "$T/lut.inc" 2> "$T/ext.err" || { cat "$T/ext.err"; echo "CASE A FAIL (the 3 table functions are not in $H)"; return 1; }
    cat > "$T/lut.cpp" <<'CPP'
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>
namespace ink_trace { inline bool cpuk() noexcept { return CPUK_VALUE != 0; } }   // the lane switch: the test builds the parent (0) and the lane form (1)
namespace host_eval {
#include "lut.inc"
}
static float ref_e4(int c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    double v;
    if (e == 15 && m == 7) v = 0.0; else if (e == 0) v = m / 512.0; else v = (1.0 + m * 0.125) * std::ldexp(1.0, e - 7);
    return (float) (s ? -v : v);
}
static float ref_u8(int e) {
    if (e == 255) return 0.0f;
    if (e == 0) return 5.877471754111438e-39f;
    uint32_t u = (uint32_t) e << 23; float f; std::memcpy(&f, &u, 4); return f;
}
int main() {
    std::atomic<int> bad{0};
    std::atomic<bool> go{false};
    auto work = [&] {
        while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
        const float* a = host_eval::e4m3_lut_h();
        const float* b = host_eval::ue8m0_lut_h();
        const int8_t (*c)[5] = host_eval::s15_trit_lut_h();
        for (int i = 0; i < 256; ++i) {
            if (a[i] != ref_e4(i)) ++bad;
            if (b[i] != ref_u8(i)) ++bad;
            int v = i;
            for (int k = 0; k < 5; ++k) { if (c[i][k] != (int8_t) ((v % 3) - 1)) ++bad; v /= 3; }
        }
    };
    std::vector<std::thread> th;
    for (int i = 0; i < 8; ++i) th.emplace_back(work);
    go.store(true, std::memory_order_release);
    for (auto& t : th) t.join();
    std::printf("wrong values: %d\n", bad.load());
    return bad.load() == 0 ? 0 : 1;
}
CPP
    local v msg=""
    for v in 0 1; do
        nice -n 19 g++ -std=c++17 -O1 -g -fsanitize=thread -pthread -DCPUK_VALUE=$v -I "$T" "$T/lut.cpp" -o "$T/lut$v" 2> "$T/lut$v.err" || { head -20 "$T/lut$v.err"; echo "CASE A FAIL (the table functions do not build, switch $v)"; return 1; }
        TSAN_OPTIONS="halt_on_error=0 exitcode=66" "$T/lut$v" > "$T/lut$v.out" 2>&1
        local rc=$?
        if [ "$rc" = 66 ] && grep -q '^WARNING: ThreadSanitizer: data race' "$T/lut$v.out" &&
           grep -qx 'wrong values: 0' "$T/lut$v.out" && ! grep -Eq 'FATAL:|DEADLYSIGNAL' "$T/lut$v.out"; then
            msg="$msg; switch $v: ThreadSanitizer reports a data race in the host tables ($(grep -m1 -E 'Write of|Read of' "$T/lut$v.out" | tr -d '\r' | head -c 90))"
        elif [ "$rc" = 1 ] && [[ $(<"$T/lut$v.out") =~ ^wrong\ values:\ [1-9][0-9]*$ ]]; then
            msg="$msg; switch $v: rc $rc, a table value is wrong ($(grep -m1 'wrong values' "$T/lut$v.out" | head -c 60))"
        elif [ "$rc" != 0 ] || [[ $(<"$T/lut$v.out") != "wrong values: 0" ]]; then
            head -5 "$T/lut$v.out"
            echo "CASE A FAIL (unexpected table process result, switch $v, rc $rc)"
            return 1
        fi
    done
    if [ -n "$msg" ]; then echo "CASE A FAIL (${msg#; })"; return 1; fi
    echo "CASE A PASS (8 threads, switch 0 and 1: no race, 3 x 256 table values equal to the reference)"
}

# ---- B. the source rules -------------------------------------------------------------------------------------------------------------------------
case_B() {
    python3 "$T/ext.py" "$H" lut > "$T/b_lut.txt" 2>/dev/null || { echo "CASE B FAIL (no table functions)"; return 1; }
    python3 "$T/ext.py" "$H" ring > "$T/b_ring.txt" 2>/dev/null || { echo "CASE B FAIL (no doorbell ring kernel)"; return 1; }
    python3 "$T/ext.py" "$H" wait > "$T/b_wait.txt" 2>/dev/null || { echo "CASE B FAIL (no doorbell wait kernel)"; return 1; }
    python3 "$T/ext.py" "$H" master > "$T/b_master.txt" 2>/dev/null || { echo "CASE B FAIL (no master thread)"; return 1; }
    python3 "$T/ext.py" "$H" start > "$T/b_start.txt" 2>/dev/null || { echo "CASE B FAIL (no start_workers)"; return 1; }
    local bad=""
    grep -q "ink_trace::cpuk" "$T/b_lut.txt" && bad="$bad; a table function still reads the lane switch (fix 1 is conditional)"
    grep -q "static bool init" "$T/b_lut.txt" && bad="$bad; a table function still fills a static table with a flag and no lock"
    grep -q "g_ink_cpuk_v3" "$H" && bad="$bad; the flag g_ink_cpuk_v3 still stands (fix 3b is conditional)"
    grep -q 'st.release.sys.global.u32' "$T/b_ring.txt" || bad="$bad; the ring kernel has no release store of the ring word"
    grep -q 'ld.acquire.sys.global.u32' "$T/b_wait.txt" || bad="$bad; the wait kernel has no acquire load of the ack word"
    [ "$(grep -c '__threadfence_system()' "$T/b_wait.txt")" -ge 2 ] || bad="$bad; the wait kernel has fewer than 2 system fences (one after the ack by thread 0, one in all threads)"
    grep -q '__ldcv(&bell->n_jobs)' "$T/b_wait.txt" || bad="$bad; the wait kernel reads n_jobs with a plain load"
    grep -q '__ldcv(&bell->slot_k\[j\])' "$T/b_wait.txt" || bad="$bad; the wait kernel reads slot_k with a plain load"
    grep -q 'ink_v3' "$T/b_wait.txt" && bad="$bad; the wait kernel still has the variable ink_v3"
    grep -q '__atomic_load_n(&h_bell->ring, __ATOMIC_ACQUIRE)' "$T/b_master.txt" || bad="$bad; the master thread has no acquire load of the ring word"
    grep -q '__atomic_store_n(&h_bell->ack, seq, __ATOMIC_RELEASE)' "$T/b_master.txt" || bad="$bad; the master thread has no release store of the ack word"
    grep -q 'ink_v3' "$T/b_master.txt" && bad="$bad; the master thread still has the variable ink_v3 (fix 3 is conditional)"
    grep -q 'ink_trace::cpuk' "$T/b_master.txt" && bad="$bad; the master thread still reads the lane switch"
    grep -q 'e4m3_lut_h()' "$T/b_start.txt" || bad="$bad; start_workers does not warm the host tables"
    grep 'e4m3_lut_h()' "$T/b_start.txt" | grep -q 'ink_trace::cpuk' && bad="$bad; the warm of the host tables stands in an if of the lane switch (one line)"
    python3 - "$T/b_start.txt" <<'PY' || bad="$bad; the warm of the host tables stands inside an if of the lane switch"
import re, sys
s = open(sys.argv[1]).read()
i = s.index("e4m3_lut_h()")
head = s[:i]
k = head.rfind("if (ink_trace::cpuk())")
# a gate that is still open at the warm: an "if (ink_trace::cpuk()) {" with no closing brace before the warm
if k >= 0:
    depth = 0
    for c in head[k:]:
        if c == "{": depth += 1
        elif c == "}": depth -= 1
    if depth > 0: sys.exit(1)
PY
    # what stays behind the lane switch (an algorithm or a sum order, not a memory order): a fix that took them too far is a FAIL
    grep -q 'cpuk_on = ink_trace::cpuk() && host_avx2::available();' "$H" || bad="$bad; cpuk_on (the row chunk sum order) is not behind the lane switch"
    grep -q 'if (ink_trace::cpuk() && hyb.h_v_idx && hyb.h_v_x && hyb.h_v_y && hyb.h_v_p && hyb.d_v_y && hyb.d_v_p) {' "$H" || bad="$bad; fix 3a (the host hand-off at M 1) is not behind the lane switch"
    grep -q 'if (ink_trace::cpuk()) std::sort(host_list.begin(), host_list.end()' "$H" || bad="$bad; fix 5 (the tie break by expert id) is not behind the lane switch"
    if [ -n "$bad" ]; then echo "CASE B FAIL (${bad#; })"; return 1; fi
    echo "CASE B PASS (fix 1, fix 3, fix 3b are unconditional; the algorithm gates stay)"
}

# ---- M. mutations: a copy of the file with ONE change must make A or B fail ----------------------------------------------------------------------
case_M() {
    cat > "$T/mut.py" <<'PY'
import sys
# MUT: id, text of the change, old text (must stand exactly one time), new text
RACY = "static Tbl* p_ = nullptr; static bool init = false;\n    if (!init) { p_ = new Tbl(); init = true; }\n    return p_->%s;\n}\n"
MUT = [
 ("M01", "e4m3 table back to a static flag with no lock",
  "    static const Tbl tbl{};\n    return tbl.t;\n}\n\ninline const float* ue8m0_lut_h()", "    " + RACY % "t" + "\ninline const float* ue8m0_lut_h()"),
 ("M02", "ue8m0 table back to a static flag with no lock",
  "    static const Tbl tbl{};\n    return tbl.t;\n}\n\ninline float dot_sf4_row_h", "    " + RACY % "t" + "\ninline float dot_sf4_row_h"),
 ("M03", "s15 table back to a static flag with no lock",
  "    static const Tbl tbl{};\n    return tbl.lut;\n}\n", "    " + RACY % "lut"),
 ("M04", "the lane switch read again inside the e4m3 function", "inline const float* e4m3_lut_h() noexcept {\n", "inline const float* e4m3_lut_h() noexcept {\n    if (ink_trace::cpuk()) {}\n"),
 ("M05", "ring kernel: a plain store of the ring word", "        asm volatile(\"st.release.sys.global.u32 [%0], %1;\" :: \"l\"(const_cast<uint32_t*>(&bell->ring)), \"r\"(s) : \"memory\");", "        bell->ring = s;"),
 ("M06", "wait kernel: a plain load of the ack word", "            asm volatile(\"ld.acquire.sys.global.u32 %0, [%1];\" : \"=r\"(a) : \"l\"(const_cast<const uint32_t*>(&bell->ack)) : \"memory\");", "            a = bell->ack;"),
 ("M07", "wait kernel: the fence of all threads is gone", "    __threadfence_system();   // ink/cpuk v3 fix 3b: ALL 256 threads", "    // ink/cpuk v3 fix 3b: ALL 256 threads"),
 ("M08", "wait kernel: a plain load of n_jobs", "s_nj = __ldcv(&bell->n_jobs);", "s_nj = bell->n_jobs;"),
 ("M09", "wait kernel: a plain load of slot_k", "const int k = __ldcv(&bell->slot_k[j]);", "const int k = bell->slot_k[j];"),
 ("M10", "master thread: a plain load of the ring word", "const uint32_t seq = __atomic_load_n(&h_bell->ring, __ATOMIC_ACQUIRE);", "const uint32_t seq = h_bell->ring;"),
 ("M11", "master thread: a plain store of the ack word", "__atomic_store_n(&h_bell->ack, seq, __ATOMIC_RELEASE);", "h_bell->ack = seq;"),
 ("M12", "start_workers: the warm of the tables behind the lane switch", "        (void)host_eval::e4m3_lut_h(); (void)host_eval::ue8m0_lut_h();", "        if (ink_trace::cpuk()) (void)host_eval::e4m3_lut_h(); (void)host_eval::ue8m0_lut_h();"),
 ("M13", "cpuk_on (the row chunk sum order) made unconditional", "cpuk_on = ink_trace::cpuk() && host_avx2::available();", "cpuk_on = host_avx2::available();"),
 ("M14", "fix 5 (tie break) made unconditional", "if (ink_trace::cpuk()) std::sort(host_list.begin(), host_list.end()", "if (true) std::sort(host_list.begin(), host_list.end()"),
 ("M15", "fix 3a (the host hand-off at M 1) made unconditional", "if (ink_trace::cpuk() && hyb.h_v_idx && hyb.h_v_x", "if (hyb.h_v_idx && hyb.h_v_x"),
 ("M16", "e4m3 value: the denormal step 1/256", "(float)m * (1.0f / 512.0f)", "(float)m * (1.0f / 256.0f)"),
 ("M17", "ue8m0 value: the denormal constant", "t[e] = 5.877471754111438e-39f;", "t[e] = 5.0e-39f;"),
 ("M18", "s15 value: no -1", "lut[b][k] = (int8_t)((v % 3) - 1);", "lut[b][k] = (int8_t)(v % 3);"),
]
if sys.argv[1] == "list":
    print(" ".join(m[0] for m in MUT)); sys.exit(0)
src = open(sys.argv[2]).read()
for m in MUT:
    if m[0] == sys.argv[3]:
        if src.count(m[2]) != 1:
            sys.stderr.write("mutation %s: the old text stands %d times\n" % (m[0], src.count(m[2]))); sys.exit(3)
        open(sys.argv[4], "w").write(src.replace(m[2], m[3]))
        print(m[1]); sys.exit(0)
sys.exit(4)
PY
    local ids id n=0 surv="" desc out rcA rcB who
    ids=$(python3 "$T/mut.py" list) || return 1
    local expected=(M{01..18})
    [[ $ids == "${expected[*]}" ]] || { echo "CASE M FAIL (unexpected mutation list: $ids)"; return 1; }
    local -a reason=(
        [1]="a table function still fills a static table with a flag and no lock"
        [4]="a table function still reads the lane switch (fix 1 is conditional)"
        "the ring kernel has no release store of the ring word"
        "the wait kernel has no acquire load of the ack word"
        "the wait kernel has fewer than 2 system fences (one after the ack by thread 0, one in all threads)"
        "the wait kernel reads n_jobs with a plain load"
        "the wait kernel reads slot_k with a plain load"
        "the master thread has no acquire load of the ring word"
        "the master thread has no release store of the ack word"
        "the warm of the host tables stands in an if of the lane switch (one line)"
        "cpuk_on (the row chunk sum order) is not behind the lane switch"
        "fix 5 (the tie break by expert id) is not behind the lane switch"
        "fix 3a (the host hand-off at M 1) is not behind the lane switch"
    )
    # 8 threads times 14 signed denormals, one constant, or 256 x 5 trits.
    local -a wrong=([16]=112 8 10240)
    local a b idx why end=$'\nFAIL INK-REPEAT: a case failed'
    for id in $ids; do
        out="$T/mut_$id.cuh"
        desc=$(python3 "$T/mut.py" make "$H" "$id" "$out") || { echo "CASE M FAIL (the mutation $id does not apply to $H)"; return 1; }
        INK_REPEAT_HYBRID="$out" INK_REPEAT_CASES="B" bash "${BASH_SOURCE[0]}" > "$T/mut_$id.B.txt" 2>&1; rcB=$?
        INK_REPEAT_HYBRID="$out" INK_REPEAT_CASES="A" bash "${BASH_SOURCE[0]}" > "$T/mut_$id.A.txt" 2>&1; rcA=$?
        a=$(<"$T/mut_$id.A.txt"); b=$(<"$T/mut_$id.B.txt")
        idx=$((10#${id#M}))
        who=""
        if (( rcA == 0 && rcB == 0 )); then
            : # report survivors below
        elif (( idx <= 15 )); then
            (( idx > 3 )) || idx=1
            if [[ $rcB == 1 && $b == "CASE B FAIL (${reason[idx]})$end" ]]; then
                if [[ $rcA == 0 && $a == "CASE A PASS ("*$')\nBAT-CASE A\nPARTIAL INK-REPEAT' ]]; then
                    who=B
                elif [[ $idx == 1 && $rcA == 1 && $a == "CASE A FAIL (switch "[01]": ThreadSanitizer reports a data race in the host tables ("*"))$end" ]]; then
                    who="B A"
                fi
            fi
        else
            why="rc 1, a table value is wrong (wrong values: ${wrong[idx]})"
            if [[ $rcA == 1 && $a == "CASE A FAIL (switch 0: $why; switch 1: $why)$end" &&
                  $rcB == 0 && $b == "CASE B PASS ("*$')\nBAT-CASE B\nPARTIAL INK-REPEAT' ]]; then
                who=A
            fi
        fi
        if [[ -z $who && ( $rcA != 0 || $rcB != 0 ) ]]; then
            echo "CASE M FAIL ($id unexpected results A=$rcA: $a B=$rcB: $b)"; return 1
        fi
        if [ -z "$who" ]; then surv="$surv $id"; echo "  $id SURVIVED ($desc)"; else echo "  $id CAUGHT by $who ($desc)"; fi
        n=$((n + 1))
    done
    if [ -n "$surv" ] || (( n != ${#expected[@]} )); then echo "CASE M FAIL (ran $n, survivors:$surv)"; return 1; fi
    echo "CASE M PASS ($n mutations, all caught)"
}

rc=0
for c in "${selected[@]}"; do
    case "$c" in
        A) case_A || { rc=1; continue; } ;;
        B) case_B || { rc=1; continue; } ;;
        M) case_M || { rc=1; continue; } ;;
        *) fail "unknown case $c" ;;
    esac
    complete_case "$c"
done
[ $rc -eq 0 ] || fail "a case failed"
# Selector verdict
[ "$pending" != " $all_cases " ] || fail "no cases ran"
if [ "$pending" != " " ]; then echo "PARTIAL INK-REPEAT"; exit 0; fi
echo "PASS INK-REPEAT"
