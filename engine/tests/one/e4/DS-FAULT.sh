#!/usr/bin/env bash
# engine/tests/one/e4/DS-FAULT.sh - unit U5c HOLD-FAULT (15 Dec 2026): a lost read gives a request fault and no token. ASD-STE100.
# Plan row 35 of desk/qwen4/plan/EXECUTION-PLAN.md; rows R10 and D22 of desk/qwen4/plan/rulings/CORE-REDESIGN-14dec.md (the store has no free slot: the process
# exited and stopped all sessions); row D43 of desk/qwen4/plan/reviews/GAPS-15dec-r0.md (an Engram row that could not be read counted as zeros).
# Needs g++, python3 and the CUDA headers (declarations only: CUDA_INC, default /usr/local/cuda-13.0/include). No CUDA run, no card, no box, no nvcc.
# Done-test: it prints "PASS DS-FAULT" and exits 0, or "FAIL DS-FAULT: <n> case(s) failed" and exits 1. Each case prints CASE <name> PASS or FAIL.
# Cases:
#   LATCH   the latch of ds4_req_fault.hpp: the first fault stays, take gives the tag and the text and clears, 8 threads set at once (one wins), is_request_fault.
#   HOLD    the REAL struct StoreHold and the MXFP4 block of cpu_experts, cut out of ds4_model.cu (as e4/DS-HOLD.sh), on the REAL core store and read queue with a toy
#           file. The store has ONE slot, another owner holds it for the whole visit, and the lane has no view of the files: the rescue finds no slot. The visit must
#           END with the fault set (text: layer, expert) and no compute, and the process must live. The old code called std::exit(3) here. A normal visit sets no fault.
#           A FAILED read (the toy file ends before the experts of layer 1) with room in the store and no view gives the same fault.
#           Two runs: the "ready first" loop (wait_expert) and DS4_MISS_SPLIT=0 (wait_all).
#   ENGRAM  the REAL eg_finish of ds4_model.cu on the REAL reader (EgReader) and row cache: a row of a file that cannot be opened sets the fault (file, offset, bytes), its
#           buffers are zeros and the cache keeps no row; a good row sets no fault and is read right.
#   WIRE    the source rules that no host test can run (the card side is CUDA): the answer of the lane (fault written before seq, no part, every cpu[t] = 0), the 4 places
#           where the host has waited for the card (clear at the start, take after the wait and before the token is used), Resp keeps its size, no exit(3) is left.
#   MAIN    the REAL ds4_main.cpp (with src/one/one_main.cpp) over the fake model of e5/D-LOOP.sh, with one hook: the n-th decode step fails with a request fault. One conversation:
#           ONE ERR line, the tokens before it, no token after it, no DONE for that request, the state is dropped (the next request with the same prompt reads it
#           from 0) and the process goes on. Several conversations (--parallel 2, BGEN): the same for the failed slot, and another slot completes.
#           2 conversations in one multi step (--parallel 2, BGEN): both slots end on one ERR line each and no BDONE, and the next request completes.
# SCOPE-FIX (15 Dec 2026): CASE SCOPE retired and archived to desk/qwen4/plan/reviews/SCOPE-FIX-r0.md after U5c merged.
# Test hooks (the failing-first run uses them): DSF_V (the folder dsv41; its ../one must be the core of the same tree), DSF_MODEL, DSF_MAIN, DSF_ONLY (a list of cases).
set -u

# Selector overrides are diagnostic. Only completed cases earn coverage.
fail() { echo "FAIL DS-FAULT: $*"; exit 1; }
all_cases="LATCH HOLD ENGRAM WIRE MAIN"
ONLY=${DSF_ONLY-$all_cases}
read -r -a selected <<< "${ONLY//$'\n'/ }"
(( ${#selected[@]} )) || fail "empty DSF_ONLY"
available=" $all_cases "
for id in "${selected[@]}"; do
    [[ $available == *" $id "* ]] || fail "unknown or duplicate case $id"
    available=${available/" $id "/ }
done
ONLY="${selected[*]}"
want() { case " $ONLY " in *" $1 "*) return 0;; esac; return 1; }
pending=" $all_cases "
complete_case() {
    [[ $pending == *" $1 "* ]] || fail "unexpected completion $1"
    pending=${pending/" $1 "/ }
    echo "BAT-CASE $1"
}
# End selector

D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
S=$(cd "$D/../../../.." && pwd)            # the repository
E="$S/engine"
V=${DSF_V:-$E/src/dsv41}
SRCROOT=$(cd "$V/.." && pwd)               # the folder src of the tree under test (one/, dsv41/)
MODEL=${DSF_MODEL:-$V/ds4_model.cu}
MAIN=${DSF_MAIN:-$V/ds4_main.cpp}
KERN=$V/ds4_kernels.cuh
CUDA_INC=${CUDA_INC:-/usr/local/cuda-13.0/include}
# the toy file needs a file system that takes O_DIRECT: not /tmp (tmpfs)
T=$(mktemp -d "${TIER_TMP:-$HOME}/.ds-fault.XXXXXX") || exit 2
trap 'rm -rf "$T"' EXIT
[ -n "${DSF_KEEP:-}" ] && trap 'echo "kept: $T"' EXIT   # (look at the files of a run)
NFAIL=0
casefail() { echo "CASE $1 FAIL ($2)"; NFAIL=$((NFAIL + 1)); }
casepass() { echo "CASE $1 PASS${2:+ ($2)}"; complete_case "$1"; }
for f in "$MODEL" "$MAIN" "$KERN" "$E/tests/one/e5/D-LOOP.sh"; do [ -f "$f" ] || fail "file missing: $f"; done
CXX="g++ -std=c++17 -pthread -O0 -Wall -Werror"
INC="-I $SRCROOT -I $E/include"

# ---------------------------------------------------------------- LATCH
if want LATCH; then
cat > "$T/latch.cpp" <<'CPP'
#include "dsv41/ds4_req_fault.hpp"
#include <cstdio>
#include <thread>
#include <vector>
using strata::ds4::ReqFault;
using strata::ds4::is_request_fault;
using strata::ds4::kRequestFaultTag;
static int bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("LATCH check failed: %s (line %d)\n", #c, __LINE__); ++bad; } } while (0)
int main() {
    ReqFault f;
    std::string err;
    CHECK(!f.now());
    CHECK(!f.take(err));
    CHECK(f.set("layer 3 expert 5: no store slot"));
    CHECK(f.now());
    CHECK(!f.set("a second fault"));                       // the first fault stays
    CHECK(f.take(err));
    CHECK(err == std::string(kRequestFaultTag) + "layer 3 expert 5: no store slot");
    CHECK(is_request_fault(err));
    CHECK(!f.now());                                        // take clears
    CHECK(!f.take(err));
    CHECK(f.set("again"));
    f.clear();
    CHECK(!f.now());
    CHECK(!is_request_fault("ds4: a window of 9 tokens"));
    CHECK(!is_request_fault(""));
    CHECK(!is_request_fault("request fault"));             // the tag has the colon and the space
    int firsts = 0;
    std::vector<std::thread> th;
    std::atomic<int> won{0};
    for (int i = 0; i < 8; ++i) th.emplace_back([&, i] { if (f.set("thread " + std::to_string(i))) ++won; });
    for (auto& t : th) t.join();
    firsts = won.load();
    CHECK(firsts == 1);
    CHECK(f.take(err) && err.rfind("request fault: thread ", 0) == 0);
    if (bad == 0) std::puts("LATCH ok");
    return bad == 0 ? 0 : 1;
}
CPP
if [ ! -f "$V/ds4_req_fault.hpp" ]; then casefail LATCH "the file $V/ds4_req_fault.hpp does not exist"
elif ! nice -n 19 $CXX -fsanitize=address,undefined $INC "$T/latch.cpp" -o "$T/latch" 2> "$T/latch.err"; then casefail LATCH "the build: $(head -3 "$T/latch.err" | tr '\n' ' ')"
elif out=$("$T/latch" 2>&1); then casepass LATCH; else casefail LATCH "$(echo "$out" | head -3 | tr '\n' ' ')"; fi
fi

# ---------------------------------------------------------------- the cut of a block of ds4_model.cu (the form of e4/DS-HOLD.sh)
cat > "$T/cut.py" <<'PY'
import sys
def body(lines, start):   # the lines from `start` to the end of the braces that open there
    depth, seen, out, block = 0, False, [], False
    for line in lines[start:]:
        out.append(line)
        i, n = 0, len(line)
        while i < n:
            c = line[i]
            if block:
                if line.startswith('*/', i): block, i = False, i + 1
            elif line.startswith('//', i): break
            elif line.startswith('/*', i): block, i = True, i + 1
            elif c in '"\'':
                i += 1
                while i < n and line[i] != c: i += 2 if line[i] == '\\' else 1
            elif c == '{': depth, seen = depth + 1, True
            elif c == '}': depth -= 1
            i += 1
        if seen and depth == 0: return out
    sys.exit("cut: no end of the block at line %d" % (start + 1))
def find(lines, text, after=0):
    for i in range(after, len(lines)):
        if text in lines[i]: return i
    sys.exit("cut: not found: " + text)
if __name__ == "__main__":
    lines = open(sys.argv[1], encoding="utf-8").read().split('\n')
    out = sys.argv[2]
    hold = body(lines, find(lines, '    struct StoreHold {'))
    start = find(lines, '    void cpu_experts(const Layer& l, const float* x,')
    block = body(lines, find(lines, 'if (l.lay.fmt == gg::kFmtMXFP4) {', start))
    eg = body(lines, find(lines, '    void eg_finish(EgBatch& b) {'))
    open(out + "/hold.inc", "w", encoding="utf-8").write('\n'.join(hold) + '\n')
    open(out + "/mx.inc", "w", encoding="utf-8").write('\n'.join(block[1:-1]) + '\n')
    open(out + "/eg.inc", "w", encoding="utf-8").write('\n'.join(eg) + '\n')
PY
CUT=0
if want HOLD || want ENGRAM; then
    mkdir -p "$T/cut"
    python3 -I -B "$T/cut.py" "$MODEL" "$T/cut" && CUT=1
fi

# ---------------------------------------------------------------- HOLD
if want HOLD; then
if [ "$CUT" != 1 ]; then casefail HOLD "the cut of StoreHold, cpu_experts or eg_finish in $MODEL"; else
cat > "$T/hold.cpp" <<'CPP'
#include "one/core/one_os.hpp"
#include "one/core/one_io.hpp"
#include "one/core/one_store.hpp"
#include "one/core/one_tier.hpp"
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#if __has_include("dsv41/ds4_req_fault.hpp")
#include "dsv41/ds4_req_fault.hpp"
#else
// the tree under test has no latch (the code before U5c): a latch that never faults, so that the old hold runs and meets its own exit
namespace strata::ds4 {
struct ReqFault {
    bool set(const std::string&) { return false; }
    bool now() const { return false; }
    bool take(std::string&) { return false; }
    void clear() {}
};
}
#endif
namespace osn = strata::one::os;
using Queue = strata::one::IoQueueT<>;
using Real = strata::one::ExpertStoreT<osn::StoreOs, Queue>;
namespace strata::ds4 {
using ExpertStore = Real;
struct Layer { int il = 0; std::vector<int> ram; };
struct Ent { int e; int n; };
struct Impl {
    std::unique_ptr<ExpertStore> store;
    bool views = true;
    bool meter_on = false;
    std::atomic<long> meter_pins_left{0};
    ReqFault fault;
    int computed = 0;
    // the stub of the lane math: it counts the calls
    void cpu_experts_mx(const Layer&, const float*, const std::vector<Ent>& ents, size_t, const int*) { computed += (int) ents.size(); }
#include "hold.inc"
    void mx(const Layer& l, const float* x, const std::vector<Ent>& ents, size_t ldx, const int* ord) {
#include "mx.inc"
    }
};
}  // namespace strata::ds4
using namespace strata::ds4;
// the toy file: the form of e4/DS-HOLD.sh (8 experts a layer, 3 matrices)
static const uint64_t kB[3] = {5000, 4096, 7001}, kS[3] = {6000, 5000, 7100};
static Real::LayerGeo geo(uint64_t base) {
    Real::LayerGeo g;
    g.n_exp = 8;
    uint64_t at = base, tr = 0;
    for (int r = 0; r < 3; ++r) {
        g.file[r] = 0; g.off[r] = at; g.stride[r] = kS[r]; g.bytes[r] = kB[r]; g.tr[r] = tr;
        at += 8 * kS[r];
        tr += kB[r] + Real::kSlack;
    }
    g.blob = tr - Real::kSlack;
    return g;
}
static std::vector<Real::LayerGeo> G;
static osn::fd_t g_pfd, g_dfd;
static void start(Impl& m, int slots) {
    m.store.reset(new ExpertStore());
    Real::Cfg c;
    c.threads = 2; c.floor_bytes = 0;
    c.budget_bytes = (size_t) slots * ((G[0].blob + 2 * Real::kSlack + 4095) & ~(size_t) 4095);
    if (!m.store->init(c, G, {g_dfd}, {g_pfd}) || m.store->slots_max() != (size_t) slots) { std::printf("init failed\n"); std::exit(1); }
}
static std::vector<Ent> ents(std::initializer_list<int> es) { std::vector<Ent> v; for (int e : es) v.push_back(Ent{e, 1}); return v; }
// another owner of the store holds the slots of its experts until it is destroyed
struct Holder {
    Impl& m;
    std::vector<int> es;
    std::vector<char> ok;
    std::vector<int> sl;
    Holder(Impl& m_, std::vector<int> es_) : m(m_), es(es_) {
        m.store->begin(0, es.data(), (int) es.size(), ok, sl);
        if (!m.store->wait_slots(sl, ok, 0, (int) es.size())) { std::printf("the other owner got no slot\n"); std::exit(1); }
    }
    ~Holder() { m.store->release(0, es.data(), (int) es.size(), ok); }
};
static void visit(const char* what, Impl& m, const std::vector<Ent>& v, int il = 0) {
    Layer l;
    l.il = il;
    m.computed = 0;
    m.mx(l, nullptr, v, 128, nullptr);
    std::string err;
    const bool f = m.fault.take(err);
    std::printf("%s: computed=%d fault=%d text=[%s] pins=%d\n", what, m.computed, f ? 1 : 0, err.c_str(), (int) m.store->pins_now());
}
int main(int, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::vector<uint8_t> F(420000);
    uint32_t x = 2463534242u;
    for (uint8_t& b : F) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; b = (uint8_t) x; }
    const std::string path = std::string(argv[1]) + "/toy.bin";
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (f == nullptr || std::fwrite(F.data(), 1, F.size(), f) != F.size()) return 1;
        std::fflush(f);
        fsync(fileno(f));
        std::fclose(f);
    }
    g_pfd = osn::open_par(path);
    g_dfd = osn::open_direct(path);
    if (g_pfd == osn::kBadFd) return 1;
    G = {geo(100), geo(300000)};
    {   // the store has one slot, another owner holds it, the lane has no view of the files: the rescue finds no slot
        Impl m; start(m, 1);
        m.views = false;
        {
            Holder o(m, {7});
            visit("lost", m, ents({2, 3}));
            std::puts("ALIVE after the lost read");
        }
        visit("normal", m, ents({2}));             // the slot is free again: the body has its slot, no fault
    }
    {   // the store holds the bodies (a slot for each): no fault
        Impl m; start(m, 16);
        m.views = false;
        visit("room", m, ents({1, 2, 3}));
    }
    {   // a FAILED read (the toy file ends before the experts 6 and 7 of layer 1), room in the store, no view: the read fails again at each try
        Impl m; start(m, 16);
        m.views = false;
        visit("failed read", m, ents({6, 7}), 1);
    }
    return 0;
}
CPP
$CXX $INC -I "$T/cut" "$T/hold.cpp" -o "$T/hold" 2> "$T/hold.err" || { head -12 "$T/hold.err"; casefail HOLD "the cut hold does not build (see above)"; }
if [ -x "$T/hold" ]; then
    ok=1; msg=""
    for mode in split nosplit; do
        if [ "$mode" = nosplit ]; then export DS4_MISS_SPLIT=0; else unset DS4_MISS_SPLIT; fi
        t0=$(date +%s)
        rc=0; "$T/hold" "$T" > "$T/hold.$mode.out" 2> "$T/hold.$mode.err" || rc=$?
        secs=$(( $(date +%s) - t0 ))
        unset DS4_MISS_SPLIT
        o=$(cat "$T/hold.$mode.out")
        if [ "$rc" != 0 ]; then ok=0; msg="$msg; $mode: the process ended with exit $rc after the lost read ($(tail -1 "$T/hold.$mode.err" | cut -c1-120))"; continue; fi
        case "$o" in *"lost: computed=0 fault=1 text=[request fault: layer 0 expert 2: no store slot or a failed read, and no view of the files] pins=1"*) ;; *) ok=0; msg="$msg; $mode: no fault for expert 2 of layer 0 ($(echo "$o" | grep -m1 '^lost:' | cut -c1-200))";; esac
        case "$o" in *"ALIVE after the lost read"*) ;; *) ok=0; msg="$msg; $mode: the process did not live";; esac
        case "$o" in *"normal: computed=1 fault=0 text=[] pins=0"*) ;; *) ok=0; msg="$msg; $mode: a visit with a free slot gave a fault or no compute ($(echo "$o" | grep -m1 '^normal:' | cut -c1-200))";; esac
        case "$o" in *"room: computed=3 fault=0 text=[] pins=0"*) ;; *) ok=0; msg="$msg; $mode: a visit with room gave a fault or left a pin ($(echo "$o" | grep -m1 '^room:' | cut -c1-200))";; esac
        echo "$o" | grep -Eq '^failed read: computed=0 fault=1 text=\[request fault: layer 1 expert [67]: no store slot or a failed read, and no view of the files\] pins=0$' || { ok=0; msg="$msg; $mode: a failed read with no view gave no fault ($(echo "$o" | grep -m1 '^failed read:' | cut -c1-200))"; }
        HOLD_SECS="${HOLD_SECS:-} $mode=${secs}s"
    done
    if [ "$ok" = 1 ]; then casepass HOLD "lost read ends the visit, the fault names layer 0 expert 2;${HOLD_SECS:-}"; else casefail HOLD "${msg#; }"; fi
fi
fi
fi

# ---------------------------------------------------------------- ENGRAM
if want ENGRAM; then
if [ "$CUT" != 1 ]; then casefail ENGRAM "the cut of eg_finish in $MODEL"; else
cat > "$T/eg.cpp" <<'CPP'
#include "dsv41/ds4_engram_io.hpp"
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>
#if __has_include("dsv41/ds4_req_fault.hpp")
#include "dsv41/ds4_req_fault.hpp"
#else
namespace strata::ds4 {
struct ReqFault {
    bool set(const std::string&) { return false; }
    bool now() const { return false; }
    bool take(std::string&) { return false; }
    void clear() {}
};
}
#endif
static bool ds4_dbg(const char*) { return false; }
namespace strata::ds4 {
struct Impl {
    struct { int eg_hd = 64; } pk;
    std::mutex eg_cache_mu;
    EgRowCache eg_cache;
    std::atomic<int64_t> eg_io_ns{0}, eg_wait_ns{0};
    EgReader eg_io;
    ReqFault fault;
#include "eg.inc"
};
}  // namespace strata::ds4
using namespace strata::ds4;
int main(int, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string good = std::string(argv[1]) + "/eg.bin";
    std::vector<uint8_t> F(2000);
    for (size_t i = 0; i < F.size(); ++i) F[i] = (uint8_t) (i * 7 + 3);
    {
        std::FILE* f = std::fopen(good.c_str(), "wb");
        if (f == nullptr || std::fwrite(F.data(), 1, F.size(), f) != F.size()) return 1;
        std::fclose(f);
    }
    Impl m;
    m.eg_cache.init(16, 66);                           // hd 64: 64 code bytes and 2 scale bytes
    m.eg_io.start({good, std::string(argv[1]) + "/no-such-file.bin"}, 2);
    uint8_t d1[64], s1[2], d2[64], s2[2];
    std::memset(d2, 0xEE, sizeof d2);
    std::memset(s2, 0xEE, sizeof s2);
    EgBatch b1, b2;
    EgRead r1;                                         // a row of the file that is there: [scale, 32 codes] x 2
    r1.file = 0; r1.mx8 = true; r1.n = 66; r1.off = 10; r1.dst = d1; r1.scales = s1; r1.key = 11;
    b1.reads.push_back(r1);
    m.eg_io.submit(b1);
    m.eg_finish(b1);
    std::string e1;
    const bool f1 = m.fault.take(e1);
    bool match = true;
    for (int k = 0; k < 2; ++k) {
        match = match && s1[k] == F[10 + 33 * k];
        for (int c = 0; c < 32; ++c) match = match && d1[32 * k + c] == F[10 + 33 * k + 1 + c];
    }
    std::printf("good: fault=%d match=%d cached=%d post=%d\n", f1 ? 1 : 0, match ? 1 : 0, m.eg_cache.find(11) != nullptr ? 1 : 0, b1.post.load());
    EgRead r2;                                         // a row of a file that cannot be opened: the read fails
    r2.file = 1; r2.mx8 = true; r2.n = 66; r2.off = 40; r2.dst = d2; r2.scales = s2; r2.key = 22;
    b2.reads.push_back(r2);
    m.eg_io.submit(b2);
    m.eg_finish(b2);
    std::string e2;
    const bool f2 = m.fault.take(e2);
    bool zeros = true;
    for (uint8_t b : d2) zeros = zeros && b == 0;
    for (uint8_t b : s2) zeros = zeros && b == 0;
    std::printf("bad: fault=%d text=[%s] zeros=%d cached=%d post=%d\n", f2 ? 1 : 0, e2.c_str(), zeros ? 1 : 0, m.eg_cache.find(22) != nullptr ? 1 : 0, b2.post.load());
    m.eg_io.stop();
    return 0;
}
CPP
if $CXX -fsanitize=address,undefined $INC -I "$T/cut" "$T/eg.cpp" -o "$T/eg" 2> "$T/eg.err"; then
    mkdir -p "$T/egrun"
    rc=0; "$T/eg" "$T/egrun" > "$T/eg.out" 2> "$T/eg.run.err" || rc=$?
    o=$(cat "$T/eg.out"); ok=1; msg=""
    [ "$rc" = 0 ] || { ok=0; msg="$msg; exit $rc ($(head -2 "$T/eg.run.err" | tr '\n' ' ' | cut -c1-160))"; }
    case "$o" in *"good: fault=0 match=1 cached=1 post=2"*) ;; *) ok=0; msg="$msg; a good row: $(echo "$o" | grep -m1 '^good:')";; esac
    case "$o" in *"bad: fault=1 text=[request fault: an Engram row could not be read (file 1, offset 40, 66 bytes)] zeros=1 cached=0 post=2"*) ;; *) ok=0; msg="$msg; a row that cannot be read gives no fault of its own, zeros, no cache row: $(echo "$o" | grep -m1 '^bad:')";; esac
    if [ "$ok" = 1 ]; then casepass ENGRAM; else casefail ENGRAM "${msg#; }"; fi
else head -12 "$T/eg.err"; casefail ENGRAM "the cut eg_finish does not build (see above)"; fi
fi
fi

# ---------------------------------------------------------------- WIRE
if want WIRE; then
cat > "$T/wire.py" <<'PY'
import re, sys
sys.path.insert(0, sys.argv[4])
from cut import body, find
model, kern, main = sys.argv[1], sys.argv[2], sys.argv[3]
one_lane_path = sys.argv[5]
lines = open(model, encoding="utf-8").read().split('\n')
lane_lines = open(one_lane_path, encoding="utf-8").read().split('\n')
bad = []
def fn(header):
    try:
        return '\n'.join(body(lines, find(lines, header)))
    except SystemExit as e:
        bad.append("the function is not in ds4_model.cu: " + header.strip()); return ""
def fn_core(header):
    try:
        return '\n'.join(body(lane_lines, find(lane_lines, header)))
    except SystemExit as e:
        bad.append("the function is not in one_lane.hpp: " + header.strip()); return ""
def before(txt, a, b, what):
    ia, ib = txt.find(a), txt.find(b)
    if ia < 0: bad.append(what + ": missing: " + a)
    elif ib < 0: bad.append(what + ": missing: " + b)
    elif ia > ib: bad.append(what + ": '" + a + "' stands after '" + b + "'")
src = '\n'.join(lines)
if "std::exit(3)" in src: bad.append("ds4_model.cu still has std::exit(3)")
if "ds4_req_fault.hpp" not in src: bad.append("ds4_model.cu does not include ds4_req_fault.hpp")
# the lane (CORE-LANE-STREAM: serve_ring/reduce_window/publish_resp in core/one_lane.hpp + LaneServePort in ds4_model.cu)
if "void serve_lane(" in src: bad.append("ds4_model.cu still has void serve_lane(")
lsport = fn('    struct LaneServePort {')
if "bool faulted() const { return m.fault.now(); }" not in lsport: bad.append("LaneServePort: faulted() does not read m.fault.now()")
red = fn_core('inline void reduce_window(')
if "t < T && !port.faulted()" not in red: bad.append("reduce_window: no part is made once faulted() is set")
pub = fn_core('inline void publish_resp(')
before(pub, "*fault_ptr = faulted ? 1 : 0;", "*seq_ptr = next;", "publish_resp (the fault field is written before seq)")
if not re.search(r"if \(\*fault_ptr != 0\)\s*\n\s*for \(int t = 0; t < win_cap; \+\+t\) cpu_ptr\[t\] = 0;", pub): bad.append("publish_resp: a fault answer does not clear every cpu[t]")
sring = fn_core('inline void serve_ring(')
before(sring, "reduce_window(", "publish_resp(", "serve_ring (reduce_window runs before publish_resp)")
if "std::exit" in sring or "std::abort" in sring or "std::exit" in pub or "std::abort" in pub or "std::exit" in red or "std::abort" in red: bad.append("core serve_ring ends the process")
ce = fn('    void cpu_experts(const Layer& l, const float* x,')
before(ce, "if (fault.now()) return;", "if (l.lay.fmt == gg::kFmtMXFP4) {", "cpu_experts (no lane work once the fault is set)")
waits = re.findall(r"(!?)hold\.wait_(?:all|expert)\(", ce)
if len(waits) < 4 or any(w != "!" for w in waits): bad.append("cpu_experts: each of the 4 waits for a body must test its result (if (!hold.wait_...(...)) return;); %d waits, %d tested" % (len(waits), sum(1 for w in waits if w == "!")))
hold = '\n'.join(body(lines, find(lines, '    struct StoreHold {')))
for need in ("bool rescue(int a, int b)", "bool wait_expert(int e)", "bool wait_all()", "m->fault.set(why);", "return false;"):
    if need not in hold: bad.append("StoreHold: missing: " + need)
if "exit" in re.sub(r"//[^\n]*", "", hold): bad.append("StoreHold: the word exit is in the code")
# the 4 places where the host has waited for the card
f = fn('    bool forward(const int* tk, int T, int logits_rows, std::string& err, int seed_rows = -1) {')
before(f, "fault.clear();", "toks.push_back(tk[t]);", "forward (the latch is cleared before the window)")
before(f, "CK(cudaStreamSynchronize(d.st));", "if (fault.take(err)) return false;", "forward (the fault is taken after the wait for the card)")
before(f, "if (fault.take(err)) return false;", "pos += T;", "forward (the fault is taken before pos moves)")
fc = fn('    bool forward_chunks(const int* tk, int n, int logits_rows, std::string& err, int snap_slot = -1, int after = 0,')
before(fc, "fault.clear();", "flow_used.store(true);", "forward_chunks (the latch is cleared at the start)")
before(fc, "CK(cudaStreamSynchronize(d.st));", "if (fault.take(err)) return false;", "forward_chunks (the fault is taken after the wait for the card)")
before(fc, "warm_after(took);", "if (fault.take(err)) return false;", "forward_chunks (the store and the cache are settled first)")
before(fc, "if (fault.take(err)) return false;", "seed_drafter(pos - nr", "forward_chunks (the fault is taken before the drafter is seeded)")
sr = fn('    bool step_runs(const int* sv, const int* const* toks, const int* lens, int n, bool spec, std::string& err) {')
before(sr, "fault.clear();", "seq_park();", "step_runs (the latch is cleared at the start)")
before(sr, "const cudaError_t se = cudaStreamSynchronize(d.st);", "if (fault.take(err)) {", "step_runs (the fault is taken after the wait for the card)")
before(sr, "if (fault.take(err)) {", "prof_collect();", "step_runs (the fault is taken before the rows are consumed)")
before(sr, "if (fault.take(err)) {", "sqs[(size_t) sv[i]].pos += lens[i]", "step_runs (the fault is taken before the positions move)")
m = re.search(r"if \(fault\.take\(err\)\) \{(.*?)\n            \}", sr, re.S)
if not m or "rows_back();" not in m.group(1) or "return false;" not in m.group(1): bad.append("step_runs: the fault branch does not give the rows back and return false")
roll = fn('    bool step_multi_roll(const int* sv, const int* tk, int n, int max_rounds, const std::function<int(int, int)>& on_tok,')
before(roll, "fault.clear();", "seq_park();", "step_multi_roll (the latch is cleared at the start)")
before(roll, "cudaEventSynchronize(rl_ev[k])", "if (fault.take(err)) {", "step_multi_roll (the fault is taken after the wait for the token)")
before(roll, "if (fault.take(err)) {", "q.pos += 1;", "step_multi_roll (the fault is taken before the token is used)")
eg = fn('    void eg_finish(EgBatch& b) {')
before(eg, "fault.set(why);", "std::memset(r.dst, 0, (size_t) hd);", "eg_finish (a failed read sets the fault)")
# Resp: the field and the layout
ks = open(kern, encoding="utf-8").read()
mm = re.search(r"struct Resp \{(.*?)\n\};", ks, re.S)
if not mm: bad.append("ds4_kernels.cuh has no struct Resp")
else:
    r = re.sub(r"//[^\n]*", "", mm.group(1))
    if not re.search(r"unsigned seq;\s*int fault;\s*int pad\[2\];\s*int cpu\[kWin\];", r): bad.append("struct Resp: fault, pad[2], then cpu[kWin] must follow seq (the size and the offset of cpu stay)")
if bad:
    print("\n".join(bad)); sys.exit(1)
PY
if out=$(python3 -I -B "$T/wire.py" "$MODEL" "$KERN" "$MAIN" "$T" "$E/src/one/core/one_lane.hpp" 2>&1); then
    # the layout: the card reads cpu[] and part[], so their offsets and the size must stay
    cat > "$T/layout.cpp" <<'CPP'
#include <cstddef>
#include "ds4_kernels.cuh"
using namespace strata::ds4;
static_assert(sizeof(unsigned) == 4 && sizeof(int) == 4, "the layout below counts 4-byte words");
static_assert(offsetof(Resp, seq) == 0, "seq stays the first word");
static_assert(offsetof(Resp, cpu) == 16, "cpu[] stays 16 bytes from the start (the card reads it)");
static_assert(offsetof(Resp, part) == 16 + 4 * kWin, "part[] stays where it was");
static_assert(sizeof(Resp) == 16 + 4 * kWin + 4 * kWin * kMaxDim, "the size of Resp stays");
int main() { return 0; }
CPP
    if nice -n 19 g++ -std=c++17 -fsyntax-only -I "$V/compat" -I "$V" -I "$E/include" -I "$E/src" -isystem "$CUDA_INC" "$T/layout.cpp" 2> "$T/layout.err"; then casepass WIRE
    else casefail WIRE "the layout of Resp: $(grep -m3 -E 'error|static assertion' "$T/layout.err" | cut -c1-200 | tr '\n' ' ')"; fi
else casefail WIRE "$(echo "$out" | head -8 | tr '\n' ';')"; fi
fi

# ---------------------------------------------------------------- MAIN
if want MAIN; then
if [ ! -f "$CUDA_INC/cuda_runtime_api.h" ]; then casefail MAIN "no CUDA headers in $CUDA_INC (set CUDA_INC)"; else
mkdir -p "$T/m"
# the fake model and the stubs: the text of e5/D-LOOP.sh, with 2 hooks: FAKE_FAULT_AT=n makes the n-th decode step (one conversation), FAKE_FAULT_MULTI_AT=n the n-th multi step fail with a request fault
python3 -I -B - "$E/tests/one/e5/D-LOOP.sh" "$T/m" <<'PY' || fail "MAIN: the fake model of D-LOOP.sh is not in the form that this test takes"
import re, sys
s = open(sys.argv[1], encoding="utf-8").read()
def block(name):
    m = re.search(r"cat > \"\$O/" + name + r"\" <<'CPP'\n(.*?)\nCPP\n", s, re.S)
    if not m: sys.exit(1)
    return m.group(1) + "\n"
fake = block("fake.cpp")
old = "bool Model::step(int token, bool logits, std::string&) {"
if fake.count(old) != 1: sys.exit(1)
i = fake.index(old); j = fake.index("\n", i)
hook = ('bool Model::step(int token, bool logits, std::string& err) {\n'
        '    if (env_int("FAKE_FAULT_AT", 0) == p_->steps + 1) {   // U5c test hook: the n-th decode step loses a read\n'
        '        ++p_->steps;\n'
        '        err = "request fault: layer 3 expert 5: no store slot and no view of the files";\n'
        '        return false;\n'
        '    }')
fake = fake[:i] + hook + fake[j:]
old2 = "    ++p_->multis;\n    std::vector<const int*> tp((size_t) n);"
if fake.count(old2) != 1: sys.exit(1)
fake = fake.replace(old2, "    ++p_->multis;\n"
                    "    if (env_int(\"FAKE_FAULT_MULTI_AT\", 0) == p_->multis) {   // U5c test hook: the n-th multi step loses a read\n"
                    "        err = \"request fault: layer 3 expert 5: no store slot and no view of the files\";\n"
                    "        return false;\n"
                    "    }\n"
                    "    std::vector<const int*> tp((size_t) n);")
open(sys.argv[2] + "/fake.cpp", "w", encoding="utf-8").write(fake)
open(sys.argv[2] + "/stubs.cpp", "w", encoding="utf-8").write(block("stubs.cpp"))
PY
MINC="-I $V/compat -I $V -I $E/include -I $E/third_party/ggml -I $E/src/prefill -I $E/third_party/strata-ggml/ggml/include -I $SRCROOT -isystem $CUDA_INC"
MDEF='-DSTRATA_DSV41_TQ_CPU=1 -DSTRATA_HAVE_DFLASH2=1 -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_PREFILL_FUSED=1 -DSTRATA_PREFILL_MMQ=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_VERIFY_MAX_T=8 -DDS4_BUILD_ID="host" -DSTRATA_VERSION="0"'
mcc() { local out=$1; shift; nice -n 19 g++ -std=c++20 -O0 -pthread $MINC $MDEF "$@" -c -o "$T/m/$out.o" 2> "$T/m/$out.err" || { grep -m5 error "$T/m/$out.err"; return 1; }; }
built=1
for spec in "main:$MAIN" "one_main:$SRCROOT/one/one_main.cpp" "fake:$T/m/fake.cpp" "stubs:$T/m/stubs.cpp" "suffix:$E/src/spec/suffix_drafter.cpp" "policy:$V/compat/src/spec/draft_policy.cpp" "io:$E/src/platform/io_priority.cpp" "packinfo:$V/ds4_packinfo.cpp"; do
    mcc "${spec%%:*}" ${spec#*:} || { built=0; break; }
done
if [ "$built" != 1 ] || ! g++ -pthread "$T/m/main.o" "$T/m/one_main.o" "$T/m/fake.o" "$T/m/stubs.o" "$T/m/suffix.o" "$T/m/policy.o" "$T/m/io.o" "$T/m/packinfo.o" -o "$T/m/ds_one" 2> "$T/m/link.err"; then
    head -5 "$T/m/link.err" 2> /dev/null; casefail MAIN "the build of the one loop over the fake model (see above)"
else
    DATA=$E/data/one
    mkdir -p "$T/m/pack"
    printf 'vocab_size 101\nhidden_size 64\neos_token_id 1\n' > "$T/m/pack/ds4.txt"
    printf 'mem.total_gb 64\nmem.avail_gb 60\nowner.min_avail_ram_gb 8\nowner.pin_cap_gb 8\ngpu.vram_mib 16000\ngpu.alloc_gran_mib 8\n' > "$T/m/pc.txt"
    csv() { echo "$*" | tr ' ' ','; }
    cyc() { local i t=$2; for ((i = 0; i < $1; i++)); do printf '%d ' "$t"; t=$(( 20 + (t - 19) % 23 )); done; }
    P1=$(csv $(cyc 60 20)); P2=$(csv $(cyc 33 31))
    # run <name> <env words> -- <args>; stdin = the request lines
    mrun() {
        local name=$1; shift
        local -a envs=()
        while [ "$1" != "--" ]; do envs+=("$1"); shift; done
        shift
        RC=0
        env -i PATH="$PATH" TMPDIR="$T/m" STRATA_ONE_PROFILE="$DATA/one-profile.txt" STRATA_ONE_PC="$T/m/pc.txt" STRATA_ONE_PAIR="$DATA/pair-msi-stealth16-a1vig-ds.txt" STRATA_ONE_MODEL="$DATA/gen/ds.model-facts.txt" "${envs[@]}" \
            timeout 60 "$T/m/ds_one" --serve --pack "$T/m/pack" --max-context 4096 --eos 1 --dspark off "$@" > "$T/m/$name.out" 2> "$T/m/$name.err" || RC=$?
    }
    feed() { local l; for l in "$@"; do printf '%s\n' "$l"; sleep 0.7; done; printf 'QUIT\n'; }
    ok=1; msg=""
    # --- one conversation: the 10th decode step loses a read; the next request has the same prompt
    mrun one FAKE_FAULT_AT=10 -- < <(feed "GEN 40 $P1" "GEN 5 $P1")
    O1=$(cat "$T/m/one.out")
    nerr=$(printf '%s\n' "$O1" | grep -c '^ERR ')
    ndone=$(printf '%s\n' "$O1" | grep -c '^DONE ')
    nt_before=$(printf '%s\n' "$O1" | awk '/^ERR /{exit} /^T /{n++} END{print n+0}')
    nt_all=$(printf '%s\n' "$O1" | grep -c '^T ')
    first_after=$(printf '%s\n' "$O1" | awk 'f&&/^(T|DONE) /{print $1; exit} /^ERR /{f=1}')
    from2=$(printf '%s\n' "$O1" | grep '^DONE ' | head -1 | awk '{print $9}')
    [ "$RC" = 0 ] || { ok=0; msg="$msg; one: the process ended with exit $RC ($(tail -2 "$T/m/one.err" | tr '\n' ' ' | cut -c1-160))"; }
    [ "$nerr" = 1 ] || { ok=0; msg="$msg; one: $nerr ERR lines, not 1"; }
    printf '%s\n' "$O1" | grep -q '^ERR request fault: slot 0: layer 3 expert 5: no store slot and no view of the files$' || { ok=0; msg="$msg; one: the ERR line is not the text of the fault ($(printf '%s\n' "$O1" | grep '^ERR ' | head -1))"; }
    [ "$nt_before" = 10 ] || { ok=0; msg="$msg; one: $nt_before tokens before the ERR line, not 10 (the 10th step gave none)"; }
    [ "$ndone" = 1 ] || { ok=0; msg="$msg; one: $ndone DONE lines, not 1 (the failed request has none; the next one has)"; }
    [ "$first_after" = T ] || { ok=0; msg="$msg; one: the line after the ERR line is '$first_after', not the first token of the next request"; }
    [ "$nt_all" = 15 ] || { ok=0; msg="$msg; one: $nt_all tokens in all, not 15 (10 + 5)"; }
    [ "$from2" = 0 ] || { ok=0; msg="$msg; one: the next request reused $from2 tokens of the lost state (it must read from 0)"; }
    # --- several conversations: slot 0 loses a read at its 10th step; slot 1 runs in its own conversation; slot 0 then re-reads the prompt of slot 0 from 0
    mrun par FAKE_FAULT_AT=10 -- --parallel 2 < <(feed "BGEN 0 40 slot_read=1 $P1" "BGEN 1 6 slot_read=1 $P2" "BGEN 0 5 slot_read=1 $P1")
    O2=$(cat "$T/m/par.out")
    nerr2=$(printf '%s\n' "$O2" | grep -c '^ERR request fault: slot 0: ')
    nt0_before=$(printf '%s\n' "$O2" | awk '/^ERR /{exit} /^BT 0 /{n++} END{print n+0}')
    bdone0_before=$(printf '%s\n' "$O2" | awk '/^ERR /{exit} /^BDONE 0 /{n++} END{print n+0}')
    bdone0_after=$(printf '%s\n' "$O2" | awk 'f&&/^BDONE 0 /{n++} /^ERR /{f=1} END{print n+0}')
    bdone1=$(printf '%s\n' "$O2" | grep -c '^BDONE 1 ')
    nt1=$(printf '%s\n' "$O2" | grep -c '^BT 1 ')
    par_feeds=$(grep '^CALLS' "$T/m/par.err" | tail -1 | tr ' ' '\n' | grep '^feeds=' | cut -d= -f2)
    [ "$RC" = 0 ] || { ok=0; msg="$msg; parallel: the process ended with exit $RC ($(tail -2 "$T/m/par.err" | tr '\n' ' ' | cut -c1-160))"; }
    [ "$nerr2" = 1 ] || { ok=0; msg="$msg; parallel: $nerr2 ERR lines for slot 0, not 1"; }
    [ "$nt0_before" = 10 ] || { ok=0; msg="$msg; parallel: $nt0_before tokens of slot 0 before ERR, not 10"; }
    [ "$bdone0_before" = 0 ] || { ok=0; msg="$msg; parallel: slot 0 has a BDONE line before ERR"; }
    [ "$bdone1" = 1 ] && [ "$nt1" = 6 ] || { ok=0; msg="$msg; parallel: slot 1 gave $nt1 tokens and $bdone1 BDONE lines, not 6 and 1"; }
    [ "$bdone0_after" = 1 ] && [ "${par_feeds:-0}" -ge 3 ] 2> /dev/null || { ok=0; msg="$msg; parallel: slot 0 after ERR gave $bdone0_after BDONE lines and feeds=$par_feeds (expected >=3)"; }
    # --- 2 conversations in one multi step: the 3rd multi step loses a read; both requests end on one ERR line each; slot 0 runs a request after them
    mrun par2 FAKE_FAULT_MULTI_AT=3 -- --parallel 2 < <(printf 'BGEN 0 30 slot_read=1 %s\nBGEN 1 30 slot_read=1 %s\n' "$P1" "$P2"; sleep 1.5; printf 'BGEN 0 6 slot_read=1 %s\n' "$P1"; sleep 1; printf 'QUIT\n')
    O3=$(cat "$T/m/par2.out")
    multis=$(grep '^CALLS' "$T/m/par2.err" | tail -1 | tr ' ' '\n' | grep '^multis=' | cut -d= -f2)
    bdone0_2=$(printf '%s\n' "$O3" | grep -c '^BDONE 0 ')
    bt0_after=$(printf '%s\n' "$O3" | awk '/^ERR /{f=1} f&&/^BT 0 /{n++} END{print n+0}')
    [ "$RC" = 0 ] || { ok=0; msg="$msg; 2 in one step: the process ended with exit $RC ($(tail -2 "$T/m/par2.err" | tr '\n' ' ' | cut -c1-160))"; }
    [ "${multis:-0}" -ge 3 ] 2> /dev/null || { ok=0; msg="$msg; 2 in one step: the scenario made $multis multi steps, not 3 (the hook never fired)"; }
    [ "$(printf '%s\n' "$O3" | grep -c '^ERR request fault: slot 0: ')" = 1 ] && [ "$(printf '%s\n' "$O3" | grep -c '^ERR request fault: slot 1: ')" = 1 ] || { ok=0; msg="$msg; 2 in one step: not one ERR line for each of slot 0 and slot 1"; }
    [ "$(printf '%s\n' "$O3" | grep -c '^BDONE 1 ')" = 0 ] && [ "$bdone0_2" = 1 ] && [ "$bt0_after" = 6 ] || { ok=0; msg="$msg; 2 in one step: post-fault slot 0 gave $bt0_after BT and $bdone0_2 BDONE (slot 1 BDONE=$(printf '%s\n' "$O3" | grep -c '^BDONE 1 '))"; }
    if [ "$ok" = 1 ]; then casepass MAIN; else casefail MAIN "${msg#; }"; fi
fi
fi
fi

# Selector verdict
if [ "$NFAIL" -ne 0 ]; then echo "FAIL DS-FAULT: $NFAIL case(s) failed"; exit 1; fi
[ "$pending" != " $all_cases " ] || fail "no cases ran"
if [ "$pending" != " " ]; then echo "PARTIAL DS-FAULT"; exit 0; fi
echo "PASS DS-FAULT"
