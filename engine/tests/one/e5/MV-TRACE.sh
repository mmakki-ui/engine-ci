#!/bin/bash
# MV-TRACE.sh - unit TRACE of the one-engine work list (ONE-MOVES-14dec.md, unit 3): one trace for DeepSeek and Inkling2. ASD-STE100.
# Needs g++, python3 and the CUDA headers (CUDA_INC: declarations only, no card, no box).
# S1  the word marker: one kernel in src/one/trace; no marker of its own in src/inkling2.
# S2  the lane counters of Inkling2: one body (lane_run_note) for the eager path and the graph host path; it writes the core lane record.
# S3  DeepSeek: no second trace writer (lane trace, trace/t1, read-trace file); the family writes into the ONE trace.
# S4  ONE.sh: none of the 17 rows of this unit faults. With no .d list ONE.sh says that R1 and R2 did not run (unit U-LINT-GREEN).
# T1  the read-path records of DeepSeek go into the ONE trace at level 3 (the real header, the real core writer); level 2 and off: none.
#     The LS byte sum holds the byte sizes only (an item, a lent room), never a count, an index or a time (F-TR-1).
# T2  Inkling2 writes the lane record when STRATA_ONE_TRACE_LANE is on, with or with no INK_TRACE (F-TR-3): the real lane_run_note and
#     the real 2 call sites, cut from the tree, with the real core writer.
# S5  the host suite runs this test (F-TR-2), in the block that needs the CUDA headers.
# It prints PASS MV-TRACE (exit 0) or FAIL MV-TRACE <n> (exit 1).
set -u
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
CUDA_INC=${CUDA_INC:-/usr/local/cuda-13.0/include}
O=$(mktemp -d "${TMPDIR:-/tmp}/mv_trace.XXXXXX") || exit 2
trap 'rm -rf "$O"' EXIT
N=0
bad() { echo "MV-TRACE: $*"; N=$((N + 1)); }
need() { grep -q -F -- "$2" "$S/$1" 2>/dev/null || bad "$1 does not hold: $2"; }
none() {   # $1 = folder under the engine folder; $2 = extended regular expression that no file of the folder holds
    local hit
    hit=$(grep -r -n -E -- "$2" "$S/$1" | head -3)
    [ -z "$hit" ] || bad "$1 still holds /$2/: $(echo "$hit" | sed "s#$S/##" | cut -c1-150 | tr '\n' ' ')"
}

# ---- S1: the word marker ----
need src/one/trace/one_trace_mark.cu '__global__ void k_one_trace_mark('
need src/inkling2/cuda/CMakeLists.txt 'one/trace/one_trace_mark.cu'
none src/inkling2 'k_ink_trace_mark|ink_trace_mark_launch'
need src/inkling2/cuda/ink_runner.cuh 'strata::one::trace_mark_launch('
need src/inkling2/cuda/ink_dspark.cuh 'strata::one::trace_mark_launch('

# ---- S2: the lane counters of Inkling2 ----
none src/inkling2 'lane_trace\('
need src/inkling2/cuda/ink_hybrid.cuh 'void lane_run_note('
need src/inkling2/cuda/ink_hybrid.cuh 'strata::lanetrace::call('
need src/inkling2/cuda/ink_hybrid.cuh 'if (strata::lanetrace::on()) {'   # no lane record with STRATA_ONE_TRACE_LANE unset (one_trace_lane.hpp:5-7)
need src/inkling2/cuda/ink_hybrid.cuh 'hyb.lane_run_note('
need src/inkling2/cuda/ink_hybrid_gh.cuh 'hyb.lane_run_note('

# ---- S3: DeepSeek ----
for f in ds4_lane40.hpp ds4_trace_t.hpp; do [ ! -e "$S/src/dsv41/$f" ] || bad "src/dsv41/$f is still there"; done
none src/dsv41 'lane40|ds4::tt::|trace_t_mask|trace_t_clock_kv|read_trace_request|lp_take_lane|lp_busy_ns'
grep -q -E 'fopen|fprintf' "$S/src/dsv41/ds4_read_trace.hpp" && bad "src/dsv41/ds4_read_trace.hpp still writes a file of its own"
need src/dsv41/ds4_read_trace.hpp 'strata_ot_event('
need src/one/core/one_lane.hpp 'lanetrace::call('
need src/dsv41/ds4_model.cu '::strata::one::lane::serve_ring('
need src/dsv41/ds4_main.cpp 'seam.run_main('
need src/one/core/one_serve_step.hpp 'strata_ot_request_end('

# ---- S4: the rows of this unit ----
bash "$D/ONE.sh" > "$O/one.txt" 2>&1
grep -q -E '^PARTIAL ONE [0-9]+$|^FAIL ONE [0-9]+$|^PASS ONE' "$O/one.txt" || bad "ONE.sh gave no verdict: $(tail -1 "$O/one.txt")"
grep -q -F 'R1 and R2 not run: no .d lists' "$O/one.txt" || bad "ONE.sh with no list does not say 'R1 and R2 not run: no .d lists'"   # a PARTIAL that hides the skipped rules reads as a pass
ROWS='E5-R3-(DS-0(0[345]|1[3-7]|5[4-7]|6[89])|INK-01[056]) '
[ -z "$(grep -E "^retire: $ROWS" "$O/one.txt")" ] || bad "ONE.sh: $(grep -c -E "^retire: $ROWS" "$O/one.txt") rows of this unit still fault"
echo "INFO ONE.sh: $(tail -1 "$O/one.txt")"

# ---- S5: the host suite runs this test (F-TR-2) ----
awk 'index($0, "if [ -f \"${CUDA_INC") == 1 { g = 1 } g && $0 == "else" { g = 0 } g' "$S/tests/one/run_host_tests.sh" |
    grep -q -F 'bash "$D/e5/MV-TRACE.sh"' || bad "tests/one/run_host_tests.sh does not run e5/MV-TRACE.sh in the CUDA header block"

# ---- T1: the read-path records of DeepSeek on the ONE trace ----
cat > "$O/rd.cpp" <<'CPP'
#include <cuda_runtime_api.h>
#include "ds4_read_trace.hpp"
#include <cstdio>
int main(int argc, char** argv) {   // [trace base path, trace level]; no argument = the ONE trace is off
    if (argc > 2 && strata_ot_init_state(strata_ot_global(), argv[1], argv[2], nullptr, nullptr, stderr) != 0) return 2;
    namespace rt = ::strata::ds4::rtrace;
    rt::Records r;
    r.on = rt::detail_on();
    std::printf("on %d\n", r.on ? 1 : 0);
    if (r.on) {   // the calls of ds4_model.cu: a run, one layer with one item, one wait, one span, one host point
        r.run_begin(4);                                       // a count: n tokens (ds4_model.cu forward_chunks)
        r.layer_begin(2, 7, 4, false, nullptr);
        r.fl_begin(rt::ns(), 8, 11, 6);                       // the layer's flow: 3 items (a count)
        r.fl_harvest();
        r.item(0, 7, 33, 'F', true, false, true, 4096u, 0, 0, 1000, 3500, 0, -1, -1);
        r.fl_wait(1, 2.0);
        r.span('B', 8, 11, 5, rt::ns(), -1, -1);              // 3 items (a count)
        r.put(rt::kEvPick, 7, 33, rt::kLocFile, 0, 9, -1);    // ot_picks: the value is the token index 9
        r.pt(rt::kLend, 8192, 2);                             // borrow_begin: a = lent bytes (a byte size)
        r.layer_end(nullptr);
        r.pt(rt::kBackEnd, 12, 34);
    }
    strata_ot_request_end(1, 1);
    return 0;
}
CPP
if ! nice -n 19 g++ -std=c++20 -O0 -pthread -I "$S/src/dsv41" -I "$S/src" -isystem "$CUDA_INC" "$O/rd.cpp" -o "$O/rd" > "$O/rd.build" 2>&1; then
    bad "T1 the read-path records do not build: $(grep -m2 -E 'error' "$O/rd.build" | cut -c1-200 | tr '\n' ' ')"
else
    ( cd "$O" && mkdir -p l3 l2 off && ./rd "$O/l3/t" 3 > l3.out 2>l3.err && ./rd "$O/l2/t" 2 > l2.out 2>l2.err && cd off && ../rd > ../off.out 2>../off.err ) || bad "T1 the driver stopped: $(tail -1 "$O/l3.err")"
    python3 -I -B - "$O" <<'PY' || bad "T1 the records are not the expected records"
import glob, json, sys
o = sys.argv[1]
def rows(leg):
    return [json.loads(l) for f in glob.glob('%s/%s/*.jsonl' % (o, leg)) for l in open(f)]
def said(leg):
    return open('%s/%s.out' % (o, leg)).read().strip()
ok = True
def chk(name, cond):
    global ok
    if not cond:
        ok = False
        print('MV-TRACE: T1 %s' % name)
chk('level 3 is not on', said('l3') == 'on 1')
chk('level 2 is on', said('l2') == 'on 0')
chk('off is on', said('off') == 'on 0')
chk('the ONE trace off made a file', not rows('off'))
chk('level 2 holds a record of the read path', not [r for r in rows('l2') if r['tp'] == 'LE'])
le = [r for r in rows('l3') if r['tp'] == 'LE']
item = [r for r in le if r['ev'] == 20]
chk('the item record: %r' % item, len(item) == 1 and (item[0]['layer'], item[0]['eid'], item[0]['tier'], item[0]['why'], item[0]['bytes'], item[0]['ns']) == (7, 33, ord('F'), 5, 4096, 2500))
wait = [r for r in le if r['ev'] == 18]
chk('the wait record: %r' % wait, len(wait) == 1 and (wait[0]['layer'], wait[0]['eid'], wait[0]['ns']) == (7, 1, 2000000))
span = [r for r in le if r['ev'] == 21]
chk('the span record: %r' % span, len(span) == 1 and (span[0]['eid'], span[0]['tier'], span[0]['bytes']) == (5, ord('B'), 3))
chk('the layer records', [(r['layer'], r['eid'], r['tier']) for r in le if r['ev'] == 17] == [(7, 2, 0), (7, 0, 2)])
pt = [r for r in le if r['ev'] == 16]
chk('the host points: %r' % [(r['eid'], r['bytes']) for r in pt], [r['bytes'] for r in pt] == [4, 8192, 12] and pt[0]['eid'] == 0 and pt[2]['ns'] == 34)
flow = [r for r in le if r['ev'] == 19]
chk('the flow record: %r' % flow, len(flow) == 1 and (flow[0]['eid'], flow[0]['tier'], flow[0]['bytes']) == (6, 0, 3))
pick = [r for r in le if r['ev'] == 22]
chk('the pick record: %r' % pick, len(pick) == 1 and (pick[0]['eid'], pick[0]['bytes']) == (33, 9))
ls = [r for r in rows('l3') if r['tp'] == 'LS']
chk('the LS byte sum %r is not the byte sizes only (4096 + 8192 = 12288)' % [r['bytes'] for r in ls], len(ls) == 1 and ls[0]['bytes'] == 4096 + 8192)
chk('a record was lost', all(r.get('lost', 0) == 0 for r in rows('l3')))
sys.exit(0 if ok else 1)
PY
fi

# ---- T2: the Inkling2 lane record (F-TR-3) ----
# cut.py <file> <mode> <text>: mode "fn" = the function whose line starts with <text>, by its braces; mode "call" = the line that holds <text> and the
# last line before it that makes a time stamp ("const double ... = ").
cat > "$O/cut.py" <<'PY'
import re, sys
lines = open(sys.argv[1], encoding='utf-8').read().split('\n')
mode, text = sys.argv[2], sys.argv[3]
at = [k for k, l in enumerate(lines) if (l.startswith(text) if mode == 'fn' else text in l)]
if len(at) != 1:
    sys.exit('cut: %d lines for %r in %s' % (len(at), text, sys.argv[1]))
k = at[0]
if mode == 'call':
    j = max(i for i in range(k) if re.search(r'const double \w+ = ', lines[i]))
    print(lines[j])
    print(lines[k])
    sys.exit(0)
depth, seen = 0, False
for line in lines[k:]:
    print(line)
    code = re.sub(r'//.*', '', line)
    depth += code.count('{') - code.count('}')
    seen = seen or '{' in code
    if seen and depth == 0:
        sys.exit(0)
sys.exit('cut: no end of the body')
PY
cat > "$O/ln.cpp" <<'CPP'
#include "one_trace_lane.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
namespace ink_trace {
static bool g_on = false;
inline bool on() { return g_on; }   // INK_TRACE
inline double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#include "h1.inc"
}
constexpr int kInkHidden = 2304, kInkExperts = 128;   // ink_sizes.gen.h
struct Meta { uint32_t body_bytes = 0; };
struct Grp { int eid = 0; };
struct InkHybridEngine {
    Meta host_meta[2 * kInkExperts];
    Grp verify_groups[4];
    ink_trace::H1Acc h1;
#include "note.inc"
};
static void eager(InkHybridEngine& hyb, int ip, int M, int np, int ng) {
#include "eager.inc"
}
struct Gh { int np; };
static void graph(InkHybridEngine& hyb, Gh gh, int ip, int M, int ng) {
#include "gh.inc"
}
int main(int argc, char** argv) {   // <the trace base path> <INK_TRACE 0|1>
    if (argc != 3) return 2;
    ink_trace::g_on = argv[2][0] == '1';
    if (strata_ot_init_state(strata_ot_global(), argv[1], "1", nullptr, nullptr, stderr) != 0) return 2;
    static InkHybridEngine hyb;
    hyb.host_meta[kInkExperts + 5].body_bytes = 1000;
    hyb.host_meta[kInkExperts + 9].body_bytes = 2000;
    hyb.verify_groups[0].eid = 5;
    hyb.verify_groups[1].eid = 9;
    eager(hyb, 1, 4, 6, 2);
    graph(hyb, Gh{6}, 1, 4, 2);
    std::printf("groups %lld bytes %lld\n", hyb.h1.groups.load(), hyb.h1.cpu_body_b.load());
    strata_ot_request_end(1, 1);
    return 0;
}
CPP
py() { python3 -I -B "$O/cut.py" "$@"; }
if ! { py "$S/src/inkling2/ink_trace.h" fn 'struct H1Acc {' > "$O/h1.inc" && py "$S/src/inkling2/cuda/ink_hybrid.cuh" fn '    void lane_run_note(' > "$O/note.inc" &&
       py "$S/src/inkling2/cuda/ink_hybrid.cuh" call 'hyb.lane_run_note(' > "$O/eager.inc" && py "$S/src/inkling2/cuda/ink_hybrid_gh.cuh" call 'hyb.lane_run_note(' > "$O/gh.inc"; }; then
    bad "T2 the cut of the lane note failed"
elif ! nice -n 19 g++ -std=c++20 -O0 -pthread -I "$O" -I "$S/src/one/trace" -I "$S/src" -I "$S/include" "$O/ln.cpp" -o "$O/ln" > "$O/ln.build" 2>&1; then
    bad "T2 the lane note does not build: $(grep -m2 -E 'error' "$O/ln.build" | cut -c1-200 | tr '\n' ' ')"
else
    leg() {   # $1 = the leg  $2 = INK_TRACE  $3 = STRATA_ONE_TRACE_LANE ("" = unset)
        mkdir -p "$O/ln_$1" && env -u STRATA_ONE_TRACE_LANE ${3:+STRATA_ONE_TRACE_LANE=$3} "$O/ln" "$O/ln_$1/t" "$2" > "$O/ln_$1.out" 2> "$O/ln_$1.err" || bad "T2 leg $1 stopped: $(tail -1 "$O/ln_$1.err")"
    }
    leg lane 0 1; leg ink 1 ""; leg both 1 1; leg none 0 ""
    python3 -I -B - "$O" <<'PY' || bad "T2 the lane records are not the expected records"
import glob, json, sys
o = sys.argv[1]
want = {'lane': (2, 'groups 0 bytes 0'), 'ink': (0, 'groups 4 bytes 6000'), 'both': (2, 'groups 4 bytes 6000'), 'none': (0, 'groups 0 bytes 0')}
ok = True
for leg, (n, said) in want.items():
    lc = [r for f in glob.glob('%s/ln_%s/*.jsonl' % (o, leg)) for r in (json.loads(l) for l in open(f)) if r['tp'] == 'LC']
    got = open('%s/ln_%s.out' % (o, leg)).read().strip()
    fields = [(r['mode'], r['layer'], r['M'], r['jobs'], r['entries'], r['bytes']) for r in lc]
    if fields != [(1, 1, 4, 2, 6, 3000)] * n or got != said:
        ok = False
        print('MV-TRACE: T2 leg %s: %d lane records %r (want %d), %s (want %s)' % (leg, len(lc), fields, n, got, said))
sys.exit(0 if ok else 1)
PY
fi

[ "$N" = 0 ] || { echo "FAIL MV-TRACE $N"; exit 1; }
echo "PASS MV-TRACE"
