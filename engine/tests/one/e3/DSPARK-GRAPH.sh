#!/bin/bash
# DSPARK-GRAPH.sh - unit I-17 (step E3): CUDA graph capture in engine/src/inkling2/cuda/ink_dspark.cuh uses one core file (one/core/one_graph_cache.hpp). ASD-STE100.
# Use: bash engine/tests/one/e3/DSPARK-GRAPH.sh [A B C]    Needs g++ and python3. No CUDA run, no model, no box.
# Cases:
#   A  SRC: ink_dspark.cuh includes one_graph_cache.hpp, uses Replay<CudaApi> for draft_graph and beam_graph, drops on grow and free_all, and holds 0 raw CUDA graph calls.
#   B  ROW: retire row E5-R3-INK-035 passes, lint-one on core is clean, and real CUDA 13.0 headers compile Replay<CudaApi>.
#   C  HOST: extracts the graph blocks from ink_dspark.cuh over one fake CUDA driver stub and runs deterministic + 1000-seed checks (capture, replay, beam_w switch, grow drop, free_all, faults).
#      The rule is the one of the old binary 7ac71f77 (unit INKMISC, rank 41 of MERGE-REVIEW-18DEC-r0): no warm-up pass (the first call and the first call after a drop capture at once),
#      and a capture fault turns the graph off for the whole runner (r.use_cuda_graph false).
# It prints PASS DSPARK-GRAPH and exits 0, or prints the first failed check and exits 1.
set -u
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)
R=$(cd "$S/.." && pwd)
DSPARK=${DSPARK_SRC:-$S/src/inkling2/cuda/ink_dspark.cuh}
CORE=${DSPARK_CORE:-$S/src/one/core/one_graph_cache.hpp}
CASES=${*:-A B C}
O=$(mktemp -d "${TMPDIR:-/tmp}/dspark_graph.XXXXXX") || exit 2
mkdir -p "$O/inc/one/core" "$O/stub"
trap 'rm -rf "$O"' EXIT
fail() { echo "FAIL DSPARK-GRAPH: $*"; exit 1; }
want_case() { case " $CASES " in *" $1 "*) return 0 ;; esac; return 1; }

[ -f "$DSPARK" ] || fail "no source file $DSPARK"
[ -f "$CORE" ] || fail "no core file $CORE"
cp "$CORE" "$O/inc/one/core/one_graph_cache.hpp"
CXX="nice -n 19 g++ -std=c++20 -O1 -Wall -Wextra -Werror"

# ---- case A: source contract and absence of raw CUDA graph calls
if want_case A; then
    grep -qF '#include "../../one/core/one_graph_cache.hpp"' "$DSPARK" || fail "A missing #include \"../../one/core/one_graph_cache.hpp\" in $DSPARK"
    grep -qF '::one_graph_cache::Replay<::one_graph_cache::CudaApi> draft_graph;' "$DSPARK" || fail "A draft_graph is not one_graph_cache::Replay<CudaApi>"
    grep -qF '::one_graph_cache::Replay<::one_graph_cache::CudaApi> beam_graph;' "$DSPARK" || fail "A beam_graph is not one_graph_cache::Replay<CudaApi>"
    for pat in 'cudaGraphInstantiate' 'cudaGraphExecDestroy' 'cudaGraphDestroy' 'cudaGraphLaunch' 'cudaStreamBeginCapture' 'cudaStreamEndCapture'; do
        if grep -qF "$pat" "$DSPARK"; then
            fail "A raw CUDA graph call $pat still present in $DSPARK"
        fi
    done
    grep -qF 'draft_graph.run(' "$DSPARK" || fail "A draft_block8 does not call draft_graph.run("
    grep -qF 'beam_graph.run(' "$DSPARK" || fail "A draft_beam_tree does not call beam_graph.run("
    grep -qF 'draft_graph.drop();' "$DSPARK" || fail "A missing draft_graph.drop()"
    grep -qF 'beam_graph.drop();' "$DSPARK" || fail "A missing beam_graph.drop()"
    grep -qE 'draft_graph\.run\(.*\}, false\); if \(draft_graph\.state == -1\) r\.use_cuda_graph = false;' "$DSPARK" || fail "A draft_block8 has no 7ac71f77 rule (no warm-up, fault turns r.use_cuda_graph off)"
    grep -qE 'beam_graph\.run\(.*\}, false\); if \(beam_graph\.state == -1\) r\.use_cuda_graph = false;' "$DSPARK" || fail "A draft_beam_tree has no 7ac71f77 rule (no warm-up, fault turns r.use_cuda_graph off)"
    echo "A ok: source contract clean, 0 raw CUDA graph calls"
fi

# ---- case B: retire row, lint-one on core, real CUDA 13.0 syntax check
if want_case B; then
    sed -n 's/^#ONE|//p' "$R/tools/one/data/retire-list.tsv" > "$O/rows.tsv"
    grep -q '^E5-R3-INK-035|' "$O/rows.tsv" || fail "B missing #ONE|E5-R3-INK-035 in tools/one/data/retire-list.tsv"
    python3 -I -B "$R/tools/one/clean_check.py" retire --root "$R" --list "$O/rows.tsv" --only E5-R3-INK-035 > "$O/row.txt" 2>&1 || { cat "$O/row.txt"; fail "B row E5-R3-INK-035 failed"; }
    grep -q '^clean_check retire: PASS ' "$O/row.txt" || { cat "$O/row.txt"; fail "B no PASS line for E5-R3-INK-035"; }
    python3 -I -B "$R/tools/one/clean_check.py" lint-one --root "$S/src/one/core" > "$O/lint.txt" 2>&1 || { cat "$O/lint.txt"; fail "B lint-one on core failed"; }
    CUDA=${CUDA_INC:-/usr/local/cuda-13.0/include}
    [ -f "$CUDA/cuda_runtime.h" ] || fail "B missing real CUDA 13.0 header $CUDA/cuda_runtime.h"
    cat > "$O/real.cpp" <<'CPP'
#include <cuda_runtime.h>
#define __CUDACC__ 1
#include "one/core/one_graph_cache.hpp"
template struct one_graph_cache::Replay<one_graph_cache::CudaApi>;
void check_replay(cudaStream_t st, bool gate) {
    ::one_graph_cache::Replay<::one_graph_cache::CudaApi> r;
    r.run(st, gate, nullptr, [] {}, [](int, int) {});
    r.drop();
}
int main() { return 0; }
CPP
    $CXX -fsyntax-only -I "$CUDA" -I "$O/inc" "$O/real.cpp" 2> "$O/real.err" || { head -30 "$O/real.err"; fail "B real CUDA 13.0 headers rejected Replay<CudaApi>"; }
    echo "B ok: row E5-R3-INK-035 passes, lint-one clean, CUDA 13.0 syntax ok"
fi

# ---- case C: extract live blocks from ink_dspark.cuh and test over fake CUDA driver stub
if want_case C; then
    cat > "$O/extract.py" <<'PY'
import sys
src, out = sys.argv[1:3]
lines = open(src, encoding="utf-8").read().split("\n")
def fail(m): sys.exit("FAIL DSPARK-GRAPH C: " + m)
def find1(sub, lo=0):
    hits = [i for i in range(lo, len(lines)) if sub in lines[i]]
    if len(hits) != 1: fail("%d hits for %r" % (len(hits), sub))
    return hits[0]
def brace_block(start_idx):
    depth, seen = 0, False
    for j in range(start_idx, len(lines)):
        code = lines[j].split("//")[0]
        depth += code.count("{") - code.count("}")
        seen = seen or "{" in code
        if seen and depth == 0: return lines[start_idx:j + 1]
    fail("unclosed block at line %d" % (start_idx + 1))

i_f0 = find1("::one_graph_cache::Replay<::one_graph_cache::CudaApi> draft_graph;")
i_f1 = find1("::one_graph_cache::Replay<::one_graph_cache::CudaApi> beam_graph;")
i_fw = find1("int beam_graph_w = 0;")
open(out + "/fields.inc", "w").write("\n".join([lines[i_f0], lines[i_f1], lines[i_fw]]) + "\n")

i_cap = find1("bool ensure_ctx_cap(")
i_grew = next((i for i in range(i_cap, len(lines)) if lines[i].strip().startswith("if (grew) {")), None)
if i_grew is None: fail("missing if (grew) in ensure_ctx_cap")
open(out + "/grew.inc", "w").write("\n".join(brace_block(i_grew)) + "\n")

i_b8 = find1("void draft_block8(")
i_b8_run = next((i for i in range(i_b8, i_b8 + 80) if "draft_graph.run(" in lines[i]), None)
if i_b8_run is None: fail("missing draft_graph.run in draft_block8")
open(out + "/block8.inc", "w").write(lines[i_b8_run] + "\n")

i_bt = find1("void draft_beam_tree(")
i_bt_end = next((i for i in range(i_bt, i_bt + 80) if "beam_graph.run(" in lines[i]), None)
if i_bt_end is None: fail("missing beam_graph.run in draft_beam_tree")
i_bt_start = next((i for i in range(i_bt_end - 8, i_bt_end + 1) if "beam_graph_w != beam_w" in lines[i] or "beam_graph.run(" in lines[i]), None)
if i_bt_start is None: fail("missing beam_w guard before beam_graph.run")
open(out + "/beam.inc", "w").write("\n".join(lines[i_bt_start:i_bt_end + 1]) + "\n")

i_fa = find1("void free_all()")
i_bf = next((i for i in range(i_fa + 1, i_fa + 8) if "bf16_cache.clear()" in lines[i]), None)
if i_bf is None: fail("free_all missing bf16_cache.clear()")
open(out + "/free.inc", "w").write("\n".join(lines[i_fa + 1:i_bf]) + "\n")
PY
    python3 -I -B "$O/extract.py" "$DSPARK" "$O" || exit 1

    cat > "$O/stub/cuda_runtime.h" <<'CPP'
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <unordered_set>
#include <vector>

struct CUstream_st { bool capturing = false; std::vector<std::function<void()>> ops; };
struct CUgraph_st { std::vector<std::function<void()>> ops; };
struct CUgraphExec_st { std::vector<std::function<void()>> ops; };
typedef CUstream_st* cudaStream_t;
typedef CUgraph_st* cudaGraph_t;
typedef CUgraphExec_st* cudaGraphExec_t;
typedef void* cudaGraphNode_t;
typedef void* cudaEvent_t;
enum cudaError_t { cudaSuccess = 0, cudaErrorMemoryAllocation = 2 };
enum cudaStreamCaptureMode { cudaStreamCaptureModeThreadLocal = 1 };
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0, cudaStreamCaptureStatusActive = 1 };
struct cudaGraphExecUpdateResultInfo { int result = 0; };
#define cudaEventDisableTiming 0x02

namespace fake {
inline std::mt19937 rng;
inline bool faults_on = false;
inline bool force_cap_fail = false;
inline bool force_inst_fail = false;
inline bool force_launch_fail = false;
inline std::unordered_set<cudaGraph_t> live_graphs;
inline std::unordered_set<cudaGraphExec_t> live_execs;
inline long begin_n = 0, end_n = 0, inst_n = 0, launch_n = 0, gdestroy_n = 0, edestroy_n = 0, double_destroy = 0;

inline void reset(unsigned seed, bool faults) {
    rng.seed(seed);
    faults_on = faults;
    force_cap_fail = force_inst_fail = force_launch_fail = false;
    live_graphs.clear();
    live_execs.clear();
    begin_n = end_n = inst_n = launch_n = gdestroy_n = edestroy_n = double_destroy = 0;
}
inline bool bad() { return faults_on && (rng() % 7u == 0u); }
inline void emit(cudaStream_t s, std::function<void()> fn) {
    if (s && s->capturing) s->ops.push_back(std::move(fn));
    else fn();
}
}

inline cudaError_t cudaGetLastError(void) { return cudaSuccess; }
inline const char* cudaGetErrorString(cudaError_t) { return "err"; }
inline cudaError_t cudaStreamBeginCapture(cudaStream_t s, cudaStreamCaptureMode) {
    ++fake::begin_n;
    if (fake::force_cap_fail || fake::bad()) return cudaErrorMemoryAllocation;
    s->capturing = true;
    s->ops.clear();
    return cudaSuccess;
}
inline cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t* g) {
    ++fake::end_n;
    s->capturing = false;
    if (fake::bad()) { *g = nullptr; return cudaErrorMemoryAllocation; }
    *g = new CUgraph_st{std::move(s->ops)};
    s->ops.clear();
    fake::live_graphs.insert(*g);
    return cudaSuccess;
}
inline cudaError_t cudaGraphGetNodes(cudaGraph_t g, cudaGraphNode_t*, size_t* n) {
    if (fake::bad()) return cudaErrorMemoryAllocation;
    *n = g ? g->ops.size() : 0;
    return cudaSuccess;
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, unsigned long long) {
    ++fake::inst_n;
    if (fake::force_inst_fail || fake::bad() || !g) { *e = nullptr; return cudaErrorMemoryAllocation; }
    *e = new CUgraphExec_st{g->ops};
    fake::live_execs.insert(*e);
    return cudaSuccess;
}
static inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, cudaGraphNode_t*, char*, size_t) {
    return ::cudaGraphInstantiate(e, g, 0);
}
inline cudaError_t cudaGraphDestroy(cudaGraph_t g) {
    ++fake::gdestroy_n;
    if (g) {
        if (!fake::live_graphs.erase(g)) ++fake::double_destroy;
        delete g;
    }
    return cudaSuccess;
}
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t e) {
    ++fake::edestroy_n;
    if (e) {
        if (!fake::live_execs.erase(e)) ++fake::double_destroy;
        delete e;
    }
    return cudaSuccess;
}
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t e, cudaStream_t) {
    ++fake::launch_n;
    if (fake::force_launch_fail || fake::bad() || !e || !fake::live_execs.count(e)) return cudaErrorMemoryAllocation;
    for (auto& fn : e->ops) fn();
    return cudaSuccess;
}
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus*) { return cudaSuccess; }
inline cudaError_t cudaGraphExecUpdate(cudaGraphExec_t, cudaGraph_t, cudaGraphExecUpdateResultInfo*) { return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned int) { return cudaSuccess; }
inline cudaError_t cudaEventQuery(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaMemGetInfo(size_t*, size_t*) { return cudaSuccess; }
CPP

    cat > "$O/host_test.cpp" <<'CPP'
#include <cstdio>
#include <random>
#include <cuda_runtime.h>
#define __CUDACC__ 1
#include "one/core/one_graph_cache.hpp"

struct Runner {
    CUstream_st st_obj;
    cudaStream_t st = &st_obj;
    bool use_cuda_graph = true;
};

struct Harness {
    Runner r;
#include "fields.inc"
    int b8_runs = 0;
    int bt_runs = 0;
    int last_bw = -1;

    void emit_draft_block8() {
        fake::emit(r.st, [this]() { ++b8_runs; });
    }
    void emit_draft_beam_tree(int bw) {
        fake::emit(r.st, [this, bw]() { ++bt_runs; last_bw = bw; });
    }
    void run_block8() {
#include "block8.inc"
    }
    void run_beam(int beam_w) {
#include "beam.inc"
    }
    void run_grow(bool grew) {
#include "grew.inc"
    }
    void run_free_all() {
#include "free.inc"
    }
};

#define CHK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL DSPARK-GRAPH C: %s (line %d)\n", (msg), __LINE__); return 1; } } while (0)

int main() {
    // 1. Deterministic checks: warm-up, capture, replay, beam_w switch, grow drop, free_all
    {
        fake::reset(1, false);
        Harness h;
        // block8: the first call captures at once (no warm-up pass), then replays
        h.run_block8();
        CHK(h.b8_runs == 1 && h.draft_graph.state == 2 && fake::live_execs.size() == 1 && fake::inst_n == 1 && fake::launch_n == 1, "block8 first call captures");
        h.run_block8();
        CHK(h.b8_runs == 2 && fake::inst_n == 1 && fake::launch_n == 2, "block8 replay");

        // beam_tree: bw=2 capture -> replay -> switch bw=3 -> capture at once -> replay
        h.run_beam(2);
        CHK(h.bt_runs == 1 && h.last_bw == 2 && h.beam_graph.state == 2 && fake::live_execs.size() == 2 && fake::inst_n == 2, "beam bw=2 first call captures");
        h.run_beam(2);
        CHK(h.bt_runs == 2 && h.last_bw == 2 && fake::inst_n == 2, "beam bw=2 replay");

        h.run_beam(3);
        CHK(h.bt_runs == 3 && h.last_bw == 3 && h.beam_graph.state == 2 && fake::live_execs.size() == 2 && fake::edestroy_n == 1 && fake::inst_n == 3, "beam bw=3 drops the old exec and captures at once (no extra eager pass)");
        h.run_beam(3);
        CHK(h.bt_runs == 4 && h.last_bw == 3 && fake::inst_n == 3, "beam bw=3 replay executes bw=3");
        CHK(h.r.use_cuda_graph, "no fault: the runner graph stays on");

        // grew == false keeps graphs; grew == true drops both
        h.run_grow(false);
        CHK(fake::live_execs.size() == 2 && h.beam_graph_w == 3, "grow=false keeps graphs");
        h.run_grow(true);
        CHK(fake::live_execs.empty() && h.draft_graph.state == 0 && h.beam_graph.state == 0 && h.beam_graph_w == 0, "grow=true drops both graphs");

        // re-capture and free_all
        h.run_block8();
        h.run_beam(4);
        CHK(fake::live_execs.size() == 2, "re-capture before free_all");
        h.run_free_all();
        CHK(fake::live_execs.empty() && fake::live_graphs.empty() && fake::double_destroy == 0 && h.beam_graph_w == 0, "free_all clean");
    }

    // 2. The fault rule of 7ac71f77: a capture fault turns the graph off for the whole runner, the step still runs eager once
    {
        fake::reset(2, false);
        Harness h;
        fake::force_inst_fail = true;
        h.run_block8();
        CHK(h.b8_runs == 1 && h.draft_graph.state == -1 && !h.r.use_cuda_graph, "block8 capture fault turns the runner graph off");
        fake::force_inst_fail = false;
        h.run_beam(2); h.run_beam(2);
        CHK(h.bt_runs == 2 && h.beam_graph.state == 0 && fake::live_execs.empty(), "beam stays eager while the runner graph is off");
        h.run_free_all();
        CHK(fake::live_execs.empty() && fake::live_graphs.empty() && fake::double_destroy == 0, "fault cleanup clean");
    }
    {
        fake::reset(3, false);
        Harness h;
        fake::force_cap_fail = true;
        h.run_beam(2);
        CHK(h.bt_runs == 1 && h.beam_graph.state == -1 && !h.r.use_cuda_graph, "beam begin-capture fault turns the runner graph off");
        fake::force_cap_fail = false;
        h.run_block8();
        CHK(h.b8_runs == 1 && h.draft_graph.state == 0 && fake::live_execs.empty(), "block8 stays eager after the beam fault");
    }

    // 3. 1000 random seeds with injected driver faults
    long cap_hits = 0, rep_hits = 0, bw_hits = 0, grow_hits = 0, fault_hits = 0;
    for (unsigned seed = 1; seed <= 1000; ++seed) {
        fake::reset(seed, true);
        std::mt19937 op_rng(seed * 2654435761u);
        Harness h;
        int prev_bw = 0;
        for (int step = 0; step < 30; ++step) {
            const int op = (int)(op_rng() % 10);
            if (op < 3) {
                const int b = h.b8_runs;
                const long pre_inst = fake::inst_n, pre_launch = fake::launch_n;
                const int pre_st = h.draft_graph.state;
                h.run_block8();
                CHK(h.b8_runs == b + 1, "block8 step did not emit");
                if (fake::inst_n > pre_inst && h.draft_graph.state == 2) ++cap_hits;
                if (pre_st == 2 && fake::launch_n > pre_launch && h.draft_graph.state == 2) ++rep_hits;
                if (h.draft_graph.state == -1) { ++fault_hits; CHK(!h.r.use_cuda_graph, "block8 fault left the runner graph on"); }
            } else if (op < 7) {
                const int bw = 1 + (int)(op_rng() % 4);
                const int b = h.bt_runs;
                if (prev_bw && prev_bw != bw) ++bw_hits;
                prev_bw = bw;
                h.run_beam(bw);
                CHK(h.bt_runs == b + 1 && h.last_bw == bw, "beam step wrong emit or wrong beam_w");
                if (h.beam_graph.state == -1) { ++fault_hits; CHK(!h.r.use_cuda_graph, "beam fault left the runner graph on"); }
            } else if (op == 7) {
                h.run_grow(true);
                prev_bw = 0;
                ++grow_hits;
                CHK(h.draft_graph.exec == nullptr && h.beam_graph.exec == nullptr && h.beam_graph_w == 0, "grow did not reset graphs");
            } else if (op == 8) {
                h.r.use_cuda_graph = !h.r.use_cuda_graph;
            } else {
                h.run_free_all();
                prev_bw = 0;
                CHK(fake::live_execs.empty(), "free_all leaked exec");
            }
            CHK(fake::live_graphs.empty(), "unfreed graph handle");
            CHK(fake::double_destroy == 0, "double destroy");
        }
        h.run_free_all();
        CHK(fake::live_execs.empty() && fake::live_graphs.empty() && fake::double_destroy == 0, "end of seed leak");
    }
    CHK(cap_hits >= 100 && rep_hits >= 100 && bw_hits >= 100 && grow_hits >= 100 && fault_hits >= 20, "insufficient seed coverage");
    std::printf("C ok: 1000 seeds, cap %ld, replay %ld, bw_switch %ld, grow %ld, fault_fallback %ld, 0 leaks\n",
                cap_hits, rep_hits, bw_hits, grow_hits, fault_hits);
    return 0;
}
CPP
    $CXX -I "$O/stub" -I "$O/inc" -I "$O" "$O/host_test.cpp" -o "$O/host_test" 2> "$O/host.err" || { cat "$O/host.err"; fail "C host test compile failed"; }
    "$O/host_test" || exit 1
fi

echo "PASS DSPARK-GRAPH"
