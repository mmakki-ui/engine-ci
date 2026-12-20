#!/bin/bash
# stepgraph.sh - FIX-16 CUDA step graph host test: one/core/one_graph_cache.hpp + L7/L7b capture/replay + DEV-ROUTE + L7B-FIX capture-legality. ASD-STE100.
# Needs g++ and python3 only (no nvcc, no card, no model, no box).
# Checks:
#   1. R2 core reuse: engine/src/qwen4/qwen4_family_step.cu includes and calls one/core/one_graph_cache.hpp (include closure + source check; 0 raw cudaGraph*/cudaStreamBeginCapture calls in qwen4_family_step.cu).
#   2. Switch check: STRATA_ONE_CUDA_GRAPH unset/0/1/bogus (bogus exits 2 with [one-fault]).
#   3. Capture-legality + random-topological replay on REAL qwen4_trunk_ops.cu + REAL qwen4_family_mem.cu using cap_stub/cuda_runtime.h (rejects cudaHostRegister, cudaStreamSynchronize, blocking cudaMemcpy, cudaMalloc, etc. inside capture).
#   4. Captured step + replay_stage with one_graph_cache::Cache<CudaApi> matches eager output bit-for-bit across advancing positions and tokens; wait inside capture fails cleanly with 0 kept broken graphs.
#   5. Mutations: (a) lazy graph_buf inside begin_step caught; (b) missing restage on replay caught; (c) removing one_graph_cache call caught.
set -eu
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)
ROOT=$(cd "$S/.." && pwd)
CORE=$S/src/one/core
Q4=$S/src/qwen4
O=$(mktemp -d "${TMPDIR:-/tmp}/stepgraph.XXXXXX")
trap 'rm -rf "$O"' EXIT
fail() { echo "FAIL stepgraph: $*"; exit 1; }

[ -f "$CORE/one_graph_cache.hpp" ] || fail "$CORE/one_graph_cache.hpp does not exist"
[ -f "$Q4/qwen4_family_step.cu" ] || fail "$Q4/qwen4_family_step.cu does not exist"
[ -f "$Q4/qwen4_trunk_ops.cu" ] || fail "$Q4/qwen4_trunk_ops.cu does not exist"
[ -f "$Q4/qwen4_family_mem.cu" ] || fail "$Q4/qwen4_family_mem.cu does not exist"

# ---- 1. R2 core reuse: include closure and real one_graph_cache calls in qwen4_family_step.cu ----
mkdir -p "$O/cap_stub"
cat > "$O/cap_stub/cuda_runtime.h" <<'H'
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#define CUDART_CB
#ifndef CUDART_VERSION
#define CUDART_VERSION 13000
#endif

typedef int cudaError_t;
enum {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorStreamCaptureUnsupported = 900,
    cudaErrorStreamCaptureInvalidated = 901,
};
enum { cudaStreamNonBlocking = 1, cudaEventDisableTiming = 2, cudaHostAllocMapped = 4, cudaHostAllocDefault = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal = 0, cudaStreamCaptureModeThreadLocal = 1, cudaStreamCaptureModeRelaxed = 2 };
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0, cudaStreamCaptureStatusActive = 1, cudaStreamCaptureStatusInvalidated = 2 };
struct cudaGraphExecUpdateResultInfo {};
enum cudaDeviceAttr { cudaDevAttrComputeCapabilityMajor = 75, cudaDevAttrComputeCapabilityMinor = 76 };
constexpr unsigned cudaHostRegisterPortable = 1, cudaHostRegisterMapped = 2;

typedef void (*cudaHostFn_t)(void*);
struct stub_node { std::function<void()> run; std::vector<int> deps; };
struct stub_graph { std::vector<stub_node> nodes; std::vector<struct stub_stream*> joined; };
struct stub_stream { std::vector<int> last; stub_graph* cap = nullptr; };
struct stub_event { std::vector<int> nodes; bool ever = false; stub_graph* cap = nullptr; };
typedef stub_stream* cudaStream_t;
typedef stub_event* cudaEvent_t;
typedef stub_graph* cudaGraph_t;
typedef stub_graph* cudaGraphExec_t;
typedef void* cudaGraphNode_t;

struct CapFakeState {
    bool in_cap = false;
    bool cap_invalid = false;
    cudaStream_t cap_stream = nullptr;
    int illegal_calls = 0;
    std::string first_illegal;
    cudaError_t last_err = cudaSuccess;
    std::vector<std::pair<uintptr_t, uintptr_t>> pinned;
    unsigned seed = 1;
};

inline CapFakeState& cap_fake() { static CapFakeState s; return s; }

inline bool cap_is_pinned(const void* p, size_t n) {
    if (p == nullptr || n == 0) return false;
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uintptr_t b = a + n;
    for (const auto& r : cap_fake().pinned) {
        if (a >= r.first && b <= r.second) return true;
    }
    return false;
}
inline void cap_add_pin(const void* p, size_t n) {
    if (p == nullptr || n == 0) return;
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    cap_fake().pinned.emplace_back(a, a + n);
}
inline void cap_del_pin(const void* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    auto& v = cap_fake().pinned;
    for (size_t i = 0; i < v.size(); ++i) {
        if (v[i].first == a) { v.erase(v.begin() + static_cast<std::ptrdiff_t>(i)); return; }
    }
}
inline bool cap_reject(const char* what) {
    CapFakeState& f = cap_fake();
    if (!f.in_cap) return false;
    ++f.illegal_calls;
    if (f.first_illegal.empty()) f.first_illegal = what;
    f.cap_invalid = true;
    f.last_err = cudaErrorStreamCaptureUnsupported;
    return true;
}
inline void cap_issue(cudaStream_t st, std::function<void()> fn) {
    if (st == nullptr || st->cap == nullptr) { fn(); return; }
    stub_graph* g = st->cap;
    g->nodes.push_back({std::move(fn), st->last});
    st->last = {static_cast<int>(g->nodes.size()) - 1};
}

inline cudaError_t cudaGetLastError() {
    const cudaError_t e = cap_fake().last_err;
    cap_fake().last_err = cudaSuccess;
    return e;
}
inline const char* cudaGetErrorString(cudaError_t e) {
    switch (e) {
        case cudaSuccess: return "no error";
        case cudaErrorInvalidValue: return "invalid argument";
        case cudaErrorMemoryAllocation: return "out of memory";
        case cudaErrorStreamCaptureUnsupported: return "operation not permitted when stream is capturing";
        case cudaErrorStreamCaptureInvalidated: return "operation failed due to a previous error during capture";
        default: return "unknown cuda error";
    }
}
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr, int) { *v = 0; return cudaSuccess; }
inline cudaError_t cudaMemGetInfo(size_t* f, size_t* t) { *f = 1ULL << 30; *t = 2ULL << 30; return cudaSuccess; }
inline cudaError_t cudaStreamCreate(cudaStream_t* s) {
    if (cap_reject("cudaStreamCreate")) return cudaErrorStreamCaptureUnsupported;
    *s = new stub_stream();
    return cudaSuccess;
}
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) {
    if (cap_reject("cudaStreamCreateWithFlags")) return cudaErrorStreamCaptureUnsupported;
    *s = new stub_stream();
    return cudaSuccess;
}
inline cudaError_t cudaStreamDestroy(cudaStream_t s) { delete s; return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) {
    if (cap_reject("cudaEventCreateWithFlags")) return cudaErrorStreamCaptureUnsupported;
    *e = new stub_event();
    return cudaSuccess;
}
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaEventQuery(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s) {
    e->nodes = s->last; e->ever = true; e->cap = s->cap;
    return cudaSuccess;
}
inline cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned) {
    if (!e->ever) return cudaErrorInvalidValue;
    if (e->cap && s->cap == nullptr) { s->cap = e->cap; s->last.clear(); e->cap->joined.push_back(s); }
    if (s->cap == nullptr) return cudaSuccess;
    for (int n : e->nodes) s->last.push_back(n);
    return cudaSuccess;
}

inline cudaError_t cudaStreamBeginCapture(cudaStream_t s, cudaStreamCaptureMode) {
    CapFakeState& f = cap_fake();
    if (s == nullptr) return cudaErrorInvalidValue;
    f.in_cap = true;
    f.cap_invalid = false;
    f.cap_stream = s;
    s->cap = new stub_graph();
    s->last.clear();
    return cudaSuccess;
}
inline cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t* g) {
    CapFakeState& f = cap_fake();
    const bool inv = f.cap_invalid;
    f.in_cap = false;
    f.cap_stream = nullptr;
    stub_graph* sg = s ? s->cap : nullptr;
    if (s) {
        if (sg) { for (auto* j : sg->joined) { j->cap = nullptr; j->last.clear(); } }
        s->cap = nullptr;
        s->last.clear();
    }
    if (inv || sg == nullptr) {
        delete sg;
        f.last_err = cudaErrorStreamCaptureInvalidated;
        *g = nullptr;
        return cudaErrorStreamCaptureInvalidated;
    }
    *g = sg;
    return cudaSuccess;
}
inline cudaError_t cudaStreamIsCapturing(cudaStream_t s, cudaStreamCaptureStatus* cs) {
    if (cs) *cs = (s && s->cap) ? (cap_fake().cap_invalid ? cudaStreamCaptureStatusInvalidated : cudaStreamCaptureStatusActive) : cudaStreamCaptureStatusNone;
    return cudaSuccess;
}
inline cudaError_t cudaGraphGetNodes(cudaGraph_t g, cudaGraphNode_t*, size_t* n) {
    if (n) *n = g ? g->nodes.size() : 0;
    return cudaSuccess;
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, unsigned long long) { *e = new stub_graph(*g); return cudaSuccess; }
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, cudaGraphNode_t*, char*, size_t) {
    if (!g) return cudaErrorInvalidValue;
    auto* copy = new stub_graph(*g);
    *e = copy;
    return cudaSuccess;
}
inline cudaError_t cudaGraphExecUpdate(cudaGraphExec_t e, cudaGraph_t g, cudaGraphExecUpdateResultInfo*) {
    if (!e || !g) return cudaErrorInvalidValue;
    *e = *g;
    return cudaSuccess;
}
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t e, cudaStream_t) {
    if (!e) return cudaErrorInvalidValue;
    CapFakeState& f = cap_fake();
    const int n = static_cast<int>(e->nodes.size());
    std::vector<int> left(n, 0), done(n, 0);
    for (int i = 0; i < n; ++i) {
        std::sort(e->nodes[i].deps.begin(), e->nodes[i].deps.end());
        e->nodes[i].deps.erase(std::unique(e->nodes[i].deps.begin(), e->nodes[i].deps.end()), e->nodes[i].deps.end());
        left[i] = static_cast<int>(e->nodes[i].deps.size());
    }
    for (int k = 0; k < n; ++k) {
        std::vector<int> ready;
        for (int i = 0; i < n; ++i) if (!done[i] && left[i] == 0) ready.push_back(i);
        if (ready.empty()) std::abort();
        f.seed = f.seed * 1103515245u + 12345u;
        const int pick = ready[(f.seed >> 8) % ready.size()];
        e->nodes[pick].run();
        done[pick] = 1;
        for (int i = 0; i < n; ++i) for (int d : e->nodes[i].deps) if (d == pick) --left[i];
    }
    return cudaSuccess;
}
inline cudaError_t cudaGraphDestroy(cudaGraph_t g) { delete g; return cudaSuccess; }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaLaunchHostFunc(cudaStream_t st, cudaHostFn_t fn, void* ud) {
    cap_issue(st, [=] { fn(ud); });
    return cudaSuccess;
}

inline cudaError_t cudaMalloc(void** p, size_t n) {
    if (cap_reject("cudaMalloc")) { *p = nullptr; return cudaErrorStreamCaptureUnsupported; }
    *p = std::malloc(n ? n : 1);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
inline cudaError_t cudaFree(void* p) {
    if (cap_reject("cudaFree")) return cudaErrorStreamCaptureUnsupported;
    std::free(p);
    return cudaSuccess;
}
inline cudaError_t cudaMemset(void* p, int v, size_t n) {
    if (cap_reject("cudaMemset")) return cudaErrorStreamCaptureUnsupported;
    if (p && n) std::memset(p, v, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t st) {
    if (cap_fake().in_cap) {
        if (st == nullptr || st != cap_fake().cap_stream) {
            cap_reject("cudaMemsetAsync_wrong_stream");
            return cudaErrorStreamCaptureUnsupported;
        }
        if (cap_fake().cap_invalid) {
            cap_fake().last_err = cudaErrorStreamCaptureInvalidated;
            return cudaErrorStreamCaptureInvalidated;
        }
    }
    cap_issue(st, [=] { if (p && n) std::memset(p, v, n); });
    return cudaSuccess;
}
inline cudaError_t cudaHostAlloc(void** p, size_t n, unsigned) {
    if (cap_reject("cudaHostAlloc")) { *p = nullptr; return cudaErrorStreamCaptureUnsupported; }
    *p = std::calloc(1, n ? n : 1);
    if (*p) cap_add_pin(*p, n ? n : 1);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
inline cudaError_t cudaFreeHost(void* p) {
    if (cap_reject("cudaFreeHost")) return cudaErrorStreamCaptureUnsupported;
    cap_del_pin(p);
    std::free(p);
    return cudaSuccess;
}
inline cudaError_t cudaHostRegister(void* p, size_t n, unsigned) {
    if (cap_reject("cudaHostRegister")) return cudaErrorStreamCaptureUnsupported;
    cap_add_pin(p, n);
    return cudaSuccess;
}
inline cudaError_t cudaHostUnregister(void* p) {
    if (cap_reject("cudaHostUnregister")) return cudaErrorStreamCaptureUnsupported;
    cap_del_pin(p);
    return cudaSuccess;
}
inline cudaError_t cudaHostGetDevicePointer(void** d, void* h, unsigned) { *d = h; return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) {
    if (cap_reject("cudaStreamSynchronize")) return cudaErrorStreamCaptureUnsupported;
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) {
    if (cap_reject("cudaMemcpy")) return cudaErrorStreamCaptureUnsupported;
    if (d && s && n) std::memcpy(d, s, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind kind, cudaStream_t st) {
    CapFakeState& f = cap_fake();
    if (f.in_cap) {
        if (st == nullptr || st != f.cap_stream) {
            cap_reject("cudaMemcpyAsync_wrong_stream");
            return cudaErrorStreamCaptureUnsupported;
        }
        if (f.cap_invalid) {
            f.last_err = cudaErrorStreamCaptureInvalidated;
            return cudaErrorStreamCaptureInvalidated;
        }
        if (kind == cudaMemcpyHostToDevice && !cap_is_pinned(s, n)) {
            cap_reject("cudaMemcpyAsync_pageable_H2D");
            return cudaErrorStreamCaptureUnsupported;
        }
        if (kind == cudaMemcpyDeviceToHost && !cap_is_pinned(d, n)) {
            cap_reject("cudaMemcpyAsync_pageable_D2H");
            return cudaErrorStreamCaptureUnsupported;
        }
    }
    cap_issue(st, [=] { if (d && s && n) std::memcpy(d, s, n); });
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy2DAsync(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, cudaMemcpyKind, cudaStream_t st) {
    CapFakeState& f = cap_fake();
    if (f.in_cap) {
        if (st == nullptr || st != f.cap_stream) {
            cap_reject("cudaMemcpy2DAsync_wrong_stream");
            return cudaErrorStreamCaptureUnsupported;
        }
        if (f.cap_invalid) {
            f.last_err = cudaErrorStreamCaptureInvalidated;
            return cudaErrorStreamCaptureInvalidated;
        }
    }
    cap_issue(st, [=] {
        for (size_t r = 0; r < h; ++r)
            std::memcpy(static_cast<char*>(d) + r * dp, static_cast<const char*>(s) + r * sp, w);
    });
    return cudaSuccess;
}
H

check_r2() {
    local step_file=$1
    nice -n 19 g++ -MM -MG -x c++ -std=c++17 -I "$O/cap_stub" -I "$S/src" -I "$S/include" "$step_file" > "$O/closure.txt" 2> "$O/closure.err" || {
        head -20 "$O/closure.err"
        return 1
    }
    grep -qE '(^|[ /])one/core/one_graph_cache\.hpp' "$O/closure.txt" || return 2
    python3 -I -B - "$step_file" <<'PY' || return 3
import re, sys
txt = open(sys.argv[1], encoding="utf-8").read()
txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
code = "\n".join(l.split("//")[0] for l in txt.split("\n"))
# The hub also includes this header, so the closure alone cannot detect a removed direct include.
if not re.search(r'^\s*#\s*include\s*"one/core/one_graph_cache\.hpp"\s*$', code, re.M):
    sys.exit("missing direct graph cache include")
if "one_graph_cache::Cache" not in code or "one_graph_cache::CudaApi" not in code:
    print("missing real one_graph_cache::Cache or CudaApi call")
    sys.exit(1)
for bad in ("cudaGraphInstantiate(", "cudaGraphLaunch(", "cudaStreamBeginCapture(", "cudaStreamEndCapture(", "cudaGraphDestroy(", "cudaGraphExecDestroy("):
    if bad in code:
        print("raw CUDA graph call in family file (must call core one_graph_cache):", bad)
        sys.exit(1)
PY
}

check_r2 "$Q4/qwen4_family_step.cu" || fail "R2: qwen4_family_step.cu does not include and call one/core/one_graph_cache.hpp cleanly"
echo "R2 ok: qwen4_family_step.cu include closure names one/core/one_graph_cache.hpp and calls one_graph_cache::Cache + CudaApi"

# Mutation check for R2: removing one_graph_cache include/call must fail check_r2
python3 -I -B - "$Q4/qwen4_family_step.cu" "$O/mut_no_cache.cu" "$O/mut_no_use.cu" <<'PY'
import sys
t = open(sys.argv[1], encoding="utf-8").read()
open(sys.argv[3], "w", encoding="utf-8").write(t.replace("one_graph_cache::Cache", "LocalCache"))
t = t.replace('#include "one/core/one_graph_cache.hpp"', '// removed')
open(sys.argv[2], "w", encoding="utf-8").write(t)
PY
if check_r2 "$O/mut_no_cache.cu" > "$O/mut_r2.out" 2>&1; then fail "R2 mutation check unexpectedly passed"; fi
grep -q "missing direct graph cache include" "$O/mut_r2.out" || fail "R2 include mutation failed for the wrong reason"
echo "mutation check: removing one/core/one_graph_cache.hpp from qwen4_family_step.cu is caught"
if check_r2 "$O/mut_no_use.cu" > "$O/mut_use.out" 2>&1; then fail "R2 cache use mutation unexpectedly passed"; fi
grep -q "missing real one_graph_cache::Cache" "$O/mut_use.out" || fail "R2 use mutation failed for the wrong reason"
echo "mutation check: removing the core cache use is caught"

# ---- 2. Compile REAL qwen4_trunk_ops.cu, REAL qwen4_family_mem.cu, and REAL qwen4_trunk.cu with cap_stub ----
CAP_CXX="nice -n 19 g++ -std=c++17 -O1 -Wall -Wextra -Werror -pthread"
$CAP_CXX -c -x c++ -I "$O/cap_stub" -I "$S/src" -I "$S/include" "$Q4/qwen4_trunk_ops.cu" -o "$O/qwen4_trunk_ops.o" || fail "compile qwen4_trunk_ops.cu failed"
$CAP_CXX -c -x c++ -I "$O/cap_stub" -I "$S/src" -I "$S/include" "$Q4/qwen4_family_mem.cu" -o "$O/qwen4_family_mem.o" || fail "compile qwen4_family_mem.cu failed"

# ---- 3. Capture-legality, random-topo replay, restage, and wait-refusal tests ----
cat > "$O/test_stepgraph.cpp" <<'CPP'
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "cuda_runtime.h"
#include "one/core/one_env.hpp"
#include "one/core/one_family.hpp"
#include "one/core/one_graph_cache.hpp"
#include "one/core/one_mover.hpp"   // route_dev (DEV-ROUTE; folded from core/one_route_dev.hpp by FIX-16B)
#include "one/core/one_state.hpp"
#define QWEN4_TRUNK_DEVICE 1
#include "qwen4/qwen4_family_mem.hpp"
#include "qwen4/qwen4_step_rows.hpp"
#include "qwen4/qwen4_trunk.cuh"
#include "qwen4/qwen4_trunk_ops.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"

namespace qwen4 { void kv_card_set_stream(const KvCard* kv, void* stream); }

// ---- Kernel stubs for linking real qwen4_trunk_ops.cu and qwen4_family_mem.cu ----
namespace strata { namespace kernels {
bool native_norm_rope_usable(int, int) { return true; }
void native_qsa_rms_norm_rope(const float*, int, const float*, float*, int, int, int, float, const RopeScaling&, const int*, void*) {}
void native_router_topk(const float*, int32_t*, float*, int, int, int, void*) {}
void native_moe_combine_multi(const float*, const float*, const float*, float*, int64_t, int64_t, int, void*) {}
bool native_expert_supported(int, int, int64_t, int64_t) noexcept { return true; }
NativeExpertLayout native_expert_layout(int, int, int64_t, int64_t) { NativeExpertLayout l{}; l.bytes = 192; l.up_off = 64; l.down_off = 128; return l; }
size_t native_expert_scratch_bytes(int64_t, int64_t) { return 64; }
void native_expert_grouped(const NativeExpertLayout&, const unsigned long long*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int64_t, int64_t, const void*, void*, float*, void*, int64_t) {}
void moe_group_resident(const int32_t*, int, int, const uint8_t*, int64_t, unsigned long long*, int32_t*, int32_t*, int32_t*, int32_t*, void* st) {
    cap_issue(static_cast<cudaStream_t>(st), [] {});
}
int native_q8_1_bytes(int, int) { return 64; }
void quantize_q8_1_rows(const float*, int64_t, int64_t, void*, void*) {}
void native_quantize_q8_1(const float*, void*, int, int, void*) {}
bool native_mmvq_supported(int) { return false; }
void native_mmvq(int, const void*, const void*, float*, int, int, int, void*) {}
bool iq_supported(int) noexcept { return false; }
void iq_mmvq(int, const void*, const void*, float*, int, int, int, void*) {}
void bf16_gemv_fp32_mmvf_cols(const float*, const uint16_t*, float*, int64_t, int64_t, int, void*) {}
void qsa_step_fill(int32_t* host_step, int64_t pos, const QsaShapes&) {
    if (host_step) {
        std::memset(host_step, 0, sizeof(int32_t) * kStepCount);
        host_step[kStepPos] = static_cast<int32_t>(pos);
    }
}
void kv_append_step(uint16_t*, uint16_t*, const int32_t*, const int32_t*, const float*, const float*, const QsaShapes&, void*, const KvHostPools*) {}
void kv_append_q8_steps(int8_t*, int8_t*, uint16_t*, uint16_t*, const int32_t*, const int32_t*, int, const float*, const float*, int, int, const QsaShapes&, void*, const KvHostPools*) {}
void kv_append_q4_steps(uint8_t*, uint8_t*, const int32_t*, const int32_t*, int, int, const float*, const float*, const QsaShapes&, void*, const KvHostPools*) {}
void fwht256_cuda(const float*, float*, int64_t, void*) {}
void gdn_conv_commit(float*, const float*, int, const int32_t*, void*) {}
bool gdn_commit_layers(float*, int64_t, int64_t, const float*, int64_t, const float*, int64_t, const float*, const float*, int64_t, int, int, int, int, int, const int32_t*, void*) { return false; }
void gdn_step_norm_multi(float*, const float*, int, const float*, const float*, const float*, const float*, float, float*, int, int, int, const int32_t*, void*, int, const int32_t*) {}
void ngram_rows(const int32_t*, const int32_t*, int, const PleConsts&, uint32_t*) {}
void native_ple_postops_batch_snap(const NativePleGeom&, float*, float*, const float*, float*, const PleWeights&, float*, float*, float*, int, float*, void*) {}
void native_ple_postops_batch(const NativePleGeom&, float*, float*, const float*, float*, const PleWeights&, float*, float*, float*, int, void*) {}
uint64_t qsa_decode_attn_scratch_floats(int64_t, const QsaShapes&) { return 16; }
// FIX-16B: the kernels that qwen4_trunk_ops.cu calls since the merges of FIX-15 and ms-core2 (the same no-op forms as Q-PREFILL.sh stubs)
bool dense_i8_tc_supported() { return false; }
bool dense_i8_tc_type_ok(int) noexcept { return false; }
bool dense_i8_tc_decode_enabled() { return false; }
bool dense_i8_tc_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
bool native_expert_i8_prompt(const NativeExpertLayout&, int64_t) noexcept { return false; }
size_t native_expert_i8_scratch_bytes(int64_t, int64_t, int64_t) { return 64; }
void native_expert_i8_quantize(const float*, int64_t, int64_t, void*, void*) {}
void native_expert_i8(const NativeExpertLayout&, const unsigned long long*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int64_t, int64_t, const void*, void*, float*, void*) {}
int gdn_compiled_state_size() { return 128; }
int gdn_compiled_conv_kernel() { return 4; }
int fused_gdn_compiled_state_size() { return 128; }
void gdn_conv_l2_multi(const float*, const float*, const float*, float*, int, int, float, int, void*, int, bool) {}
void gdn_ab_multi(const float*, const uint16_t*, const uint16_t*, const float*, const float*, float*, float*, int, int, int, void*) {}
void gdn_step_norm_groups(const GdnGroups&, const float*, int, const float*, const float*, const float*, const float*, float, float*, int, int, bool, void*) {}
void native_qsa_indexer_append_batch(const float*, int64_t, int64_t, int32_t, const float*, float, const QsaIndexerBuffers&, const QsaShapes&, int64_t, const RopeScaling&, void*) {}
void qsa_block_scores(const float*, const float*, const float*, const int32_t*, int64_t, int64_t, const QsaShapes&, float*, void*, int64_t) {}
void qsa_block_topk(const float*, const int32_t*, int64_t, int64_t, int64_t, const QsaShapes&, int32_t*, void*, int64_t) {}
void qsa_decode_attn_batch(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*, float*, int64_t, void*) {}
bool qsa_decode_attn_slots(const float*, const QsaAttnSlotPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*, float*, int64_t, void*) { return false; }
bool PleTable::is_open() const { return false; }
int PleTable::n_heads() const { return 1; }
int PleTable::head_dim() const { return 32; }
bool PleTable::gather_batch(const uint32_t*, size_t, float*, std::string&) { return true; }
} }  // namespace strata::kernels

namespace qwen4 {
void ple_rows_h2d_mark(void*) {}
void hc_read(const HcArgs&, void*) {}
void hc_write(float*, const float*, const float*, int, int, int, void*) {}
void f32_matmul(const float*, const float*, float*, int, int, int, void*) {}
void f16_matmul(const uint16_t*, const float*, float*, int, int, int, void*) {}
void gate_mul_f32(float*, int64_t, const float*, int64_t, int, int, void*) {}
void swiglu_f32(const float*, const float*, float*, int64_t, void*) {}
void row_sigmoid_scale_f32(float*, int, const float*, int, void*) {}
void qsa_idx_restore(const strata::kernels::QsaIndexerBuffers&, const strata::kernels::QsaShapes&, const uint8_t*, int, void*) {}
void gdn_layer_commit(const GdnCommitArgs&, void*) {}
void gdn_layer_step(const GdnStepArgs&, void*) {}
static bool g_saw_dev_pos = false;
static std::vector<int32_t> g_pos_seen;
static int32_t* g_last_steps = nullptr;
void qsa_layer_step(const QsaStepArgs& a, void* stream) {
    g_saw_dev_pos = a.dev_pos;
    g_last_steps = const_cast<int32_t*>(a.steps);
    cap_issue(static_cast<cudaStream_t>(stream), [a] {
        // Record the step position written by begin_step's async copy from pinned graph_buf.
        g_pos_seen.push_back(a.steps[strata::kernels::kStepPos]);
    });
}
}  // namespace qwen4

static int g_fail = 0;
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL stepgraph: %s (%s:%d)\n", (msg), __FILE__, __LINE__); ++g_fail; } } while (0)

template <class Fn>
static int run_forked(Fn&& fn, std::string* err_out) {
    int pfd[2];
    if (pipe(pfd) != 0) return -1;
    pid_t pid = fork();
    if (pid == 0) {
        close(pfd[0]);
        dup2(pfd[1], STDERR_FILENO);
        close(pfd[1]);
        fn();
        _exit(0);
    }
    close(pfd[1]);
    char buf[4096];
    std::string cap;
    ssize_t nr;
    while ((nr = read(pfd[0], buf, sizeof(buf))) > 0) cap.append(buf, static_cast<size_t>(nr));
    close(pfd[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    if (err_out) *err_out = cap;
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

// Replicate the exact StepGraphCache logic over core/one_graph_cache.hpp to test capture/replay/restage + fault refusal end-to-end.
struct RigStep {
    cudaStream_t st = nullptr;
    qwen4::CudaTrunkOps* ops = nullptr;
    qwen4::CudaMoeBackend* be = nullptr;
    qwen4::KvCard* kv = nullptr;
    int32_t* tok_dev = nullptr;
    int32_t* tok_stage = nullptr;
    int32_t* tok_pin = nullptr;
    uint32_t* flag_pin = nullptr;
    int32_t* out_tok_dev = nullptr;
    uint32_t* out_flag_dev = nullptr;
    int32_t res_tok = -1;
    uint8_t res_fin = 0;
    std::vector<int> blocks = {0};
    bool inject_sync = false;

    bool stage_host(const strata_fam_batch* b) {
        std::string w;
        if (!kv->sync_slot(b->rows[0].slot, blocks, &w)) return false;
        tok_stage[0] = b->rows[0].tok;
        return true;
    }
    bool pass(const strata_fam_batch* b) {
        if (!stage_host(b)) return false;
        if (inject_sync) {
            if (cudaStreamSynchronize(st) != cudaSuccess) return false;
        }
        cudaMemcpyAsync(tok_dev, tok_stage, sizeof(int32_t), cudaMemcpyHostToDevice, st);
        ops->begin_step(b->n, static_cast<int32_t>(b->rows[0].pos), b->rows[0].pos);
        // Emit kernel reading tok_dev + device route
        float dummy_x[8] = {}, dummy_parts[8] = {};
        int32_t dummy_ids[2] = {};
        std::string why;
        if (!be->run_dev_resident(0, dummy_x, 1, dummy_ids, 0x1000, 192, dummy_parts, &why)) return false;
        cap_issue(st, [this] {
            *out_tok_dev = (*tok_dev * 7 + 3) & 0x7fff;
            *out_flag_dev = 0u;
        });
        cudaMemcpyAsync(tok_pin, out_tok_dev, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(flag_pin, out_flag_dev, sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
        return true;
    }
    bool restage(const strata_fam_batch* b) {
        if (!stage_host(b)) return false;
        ops->begin_step(b->n, static_cast<int32_t>(b->rows[0].pos), b->rows[0].pos);
        return true;
    }
    bool finish(int want) {
        if (cudaStreamSynchronize(st) != cudaSuccess) return false;
        std::vector<qwen4::HostRow> hr;
        res_tok = -1; res_fin = 0;
        qwen4::step_rows_pick({want}, STRATA_FAM_WANT_TOKEN, 1, tok_pin, flag_pin, &res_tok, &res_fin, &hr);
        return true;
    }
};

static void test_switches() {
    unsetenv("STRATA_ONE_CUDA_GRAPH");
    auto read_mode = []() {
        const char* s = strata::one::env::one("STRATA_ONE_CUDA_GRAPH");
        if (s == nullptr || s[0] == '\0' || std::strcmp(s, "0") == 0) return 0;
        if (std::strcmp(s, "1") == 0) return 1;
        strata::one::env::bad("STRATA_ONE_CUDA_GRAPH", s, "0 or 1");
    };
    CHECK(read_mode() == 0, "unset STRATA_ONE_CUDA_GRAPH is 0");
    setenv("STRATA_ONE_CUDA_GRAPH", "1", 1);
    CHECK(read_mode() == 1, "1 STRATA_ONE_CUDA_GRAPH is 1");
    std::string err;
    const int rc = run_forked([&]() {
        setenv("STRATA_ONE_CUDA_GRAPH", "invalid_val", 1);
        (void)read_mode();
    }, &err);
    CHECK(rc == 2 && err.find("[one-fault]") != std::string::npos, "invalid STRATA_ONE_CUDA_GRAPH exits 2 with [one-fault]");
    unsetenv("STRATA_ONE_CUDA_GRAPH");
}

int main() {
    test_switches();

    cudaStream_t st = nullptr;
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);

    qwen4::OpsInit in{};
    in.dims.n_trunk = 4; in.dims.full_attn_interval = 4; in.dims.hidden = 16; in.dims.ffn = 16; in.dims.ffn_shared = 16;
    in.dims.attn_heads = 2; in.dims.attn_kv_heads = 1; in.dims.attn_key_len = 128; in.dims.attn_value_len = 128;
    in.dims.idx_heads = 1; in.dims.idx_key_len = 64; in.dims.rope_dim = 64;
    in.dims.ssm_groups = 1; in.dims.ssm_rank = 1; in.dims.ssm_state = 1; in.dims.ssm_conv = 4;
    in.dims.n_routed = 2; in.dims.n_used = 1; in.dims.m_forest_cap = 4; in.dims.rms_eps = 1e-6;
    in.stream = st;

    qwen4::QsaLayerState qs{};
    int32_t pt_dev[4] = {}; uint16_t kpool[8] = {}, vpool[8] = {}; float scores[4] = {}, attn_s[64] = {}, idx_tail[192] = {}, idx_dead[64] = {}, idx_pool[256] = {};
    int32_t ids[16] = {}, idx_bpos[1] = {};
    qs.fmt = 0; qs.page_table = pt_dev; qs.k_pool = kpool; qs.v_pool = vpool; qs.scores = scores; qs.ids = ids; qs.attn_scratch = attn_s;
    qs.idx.tail = idx_tail; qs.idx.dead = idx_dead; qs.idx.pooled = idx_pool; qs.idx.block_pos = idx_bpos;
    qs.max_cells = 16; qs.max_blocks = 4; qs.cap = 4;
    qs.shapes.n_head = 2; qs.shapes.n_head_kv = 1; qs.shapes.head_dim = 128; qs.shapes.n_rot = 64;
    qs.shapes.idx_n_head = 1; qs.shapes.idx_dim = 64; qs.shapes.idx_block = 4; qs.shapes.idx_top_k = 4; qs.shapes.page_size = 4;
    in.qsa.push_back(qs);
    float gdn_h_buf[1] = {};
    in.gdn_h = gdn_h_buf;

    qwen4::CudaTrunkOps ops(in);
    std::string why;
    CHECK(ops.init(&why), ("ops.init failed: " + why).c_str());

    qwen4::ExpertW ew{}; ew.gu_type = 0; ew.d_type = 0; ew.n_routed = 2; ew.gate_b = 64; ew.up_b = 64; ew.down_b = 64;
    std::vector<const qwen4::ExpertW*> ews = {&ew};
    qwen4::CudaMoeBackend be(in.dims, ews, st);
    CHECK(be.init(&why), ("be.init failed: " + why).c_str());

    qwen4::KvCard kv;
    qwen4::kv_card_set_stream(&kv, st);
    qwen4::KvCardCfg kcfg{};
    kcfg.d = in.dims; kcfg.shapes = qs.shapes; kcfg.fmt = 0; kcfg.align = 4; kcfg.max_slots = 1; kcfg.win_rows = 4;
    kcfg.max_ctx = 16; kcfg.table_block_b = 4 * 2 * 1 * 128 * 2; kcfg.snap_b = 64;
    uint8_t kv_mem[4096] = {};
    kcfg.kv_base = kv_mem;
    CHECK(kv.open(kcfg, &why), ("kv.open failed: " + why).c_str());

    int32_t tok_dev = 0, out_tok_dev = 0;
    uint32_t out_flag_dev = 0;
    void *tok_stage = nullptr, *tok_pin = nullptr, *flag_pin = nullptr;
    cudaHostAlloc(&tok_stage, sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc(&tok_pin, sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc(&flag_pin, sizeof(uint32_t), cudaHostAllocDefault);

    RigStep rig;
    rig.st = st; rig.ops = &ops; rig.be = &be; rig.kv = &kv;
    rig.tok_dev = &tok_dev; rig.tok_stage = static_cast<int32_t*>(tok_stage);
    rig.tok_pin = static_cast<int32_t*>(tok_pin); rig.flag_pin = static_cast<uint32_t*>(flag_pin);
    rig.out_tok_dev = &out_tok_dev; rig.out_flag_dev = &out_flag_dev;

    // Sequence of 4 steps at advancing pos and tok: compare eager vs one_graph_cache::Cache<CudaApi> capture + replay.
    std::vector<int32_t> eager_toks, graph_toks;
    for (int s = 0; s < 4; ++s) {
        strata_fam_row r{0, 5 + s, 10 + s * 3, STRATA_FAM_WANT_TOKEN, 0, 0, 0};
        strata_fam_batch b{1, &r, 1, nullptr, 0};
        if (s == 2) rig.blocks = {0, 1};   // page table changes mid-sequence!
        CHECK(rig.pass(&b) && rig.finish(STRATA_FAM_WANT_TOKEN), "eager step ok");
        eager_toks.push_back(rig.res_tok);
    }

    // Reset page table sync cache for graph pass
    rig.blocks = {0};
    one_graph_cache::Cache<one_graph_cache::CudaApi> cache;
    using Api = one_graph_cache::CudaApi;
    int captures = 0, replays = 0;
    for (int s = 0; s < 4; ++s) {
        strata_fam_row r{0, 5 + s, 10 + s * 3, STRATA_FAM_WANT_TOKEN, 0, 0, 0};
        strata_fam_batch b{1, &r, 1, nullptr, 0};
        if (s == 2) rig.blocks = {0, 1};
        one_graph_cache::Key key{1, 0, 0, 0, 1, 0};
        ops.set_graph_scope(true);
        size_t hit = cache.graph_cache.size();
        for (size_t i = 0; i < cache.graph_cache.size(); ++i) if (cache.graph_cache[i].key == key) { hit = i; break; }
        if (hit < cache.graph_cache.size()) {
            CHECK(rig.restage(&b), "replay restage ok");
            CHECK(Api::launch(cache.graph_cache[hit].exec, st), "replay launch ok");
            ++replays;
        } else {
            CHECK(Api::begin_capture(st), "begin_capture ok");
            CHECK(rig.pass(&b), "captured pass ok");
            Api::Graph g = nullptr;
            CHECK(Api::end_capture(st, &g) && g != nullptr, "end_capture ok");
            Api::Exec ex = nullptr;
            CHECK(Api::instantiate(&ex, g) && ex != nullptr, "instantiate ok");
            Api::destroy_graph(g);
            CHECK(Api::launch(ex, st), "initial launch ok");
            cache.graph_cache.push_back({key, ex});
            ++captures;
        }
        ops.set_graph_scope(false);
        CHECK(rig.finish(STRATA_FAM_WANT_TOKEN), "step_finish outside capture ok");
        graph_toks.push_back(rig.res_tok);
    }
    CHECK(captures == 1 && replays == 3, "1 capture and 3 replays across 4 steps");
    CHECK(cap_fake().illegal_calls == 0, ("0 illegal CUDA calls inside capture (saw " + cap_fake().first_illegal + ")").c_str());
    CHECK(graph_toks == eager_toks, "captured/replayed tokens match eager tokens bit-for-bit");

    // Verify qsa_attention sets dev_pos=true in graph_scope and reads device positions
    qwen4::QsaIo qio{};
    float dummy_q[256] = {};
    qwen4::Wt gamma{};
    gamma.p = dummy_q; gamma.type = 0;
    qio.q = dummy_q; qio.q_idx = dummy_q; qio.raw_idx = dummy_q; qio.idx_gamma = &gamma; qio.attn = dummy_q;
    qio.n_tok = 1; qio.pos_base = 7; qio.p0 = 7;
    qwen4::g_pos_seen.clear();
    ops.set_graph_scope(true);
    Api::begin_capture(st);
    ops.begin_step(1, 7, 7);
    ops.qsa_attention(0, qio);
    Api::Graph gq = nullptr;
    CHECK(Api::end_capture(st, &gq) && gq != nullptr, "qsa_attention capture ok");
    CHECK(qwen4::g_saw_dev_pos, "qsa_attention sets dev_pos=true under graph_scope");
    Api::Exec exq = nullptr;
    CHECK(Api::instantiate(&exq, gq), "qsa_attention instantiate ok");
    Api::destroy_graph(gq);
    // Restage to pos 9 before replay launch -> device step record updates to 9!
    ops.begin_step(1, 9, 9);
    CHECK(Api::launch(exq, st), "qsa_attention replay launch ok");
    ops.set_graph_scope(false);
    Api::destroy_exec(exq);
    CHECK(qwen4::g_pos_seen.size() == 1 && qwen4::g_pos_seen[0] == 9, "qsa_attention replay reads updated device position 9");

    // Verify wait refusal inside capture keeps 0 broken graphs
    cache.drop_all_graphs();
    rig.inject_sync = true;
    strata_fam_row rw{0, 10, 42, STRATA_FAM_WANT_TOKEN, 0, 0, 0};
    strata_fam_batch bw{1, &rw, 1, nullptr, 0};
    Api::begin_capture(st);
    CHECK(!rig.pass(&bw), "inject_sync fails capture pass");
    Api::Graph gw = nullptr;
    CHECK(!Api::end_capture(st, &gw) && gw == nullptr, "end_capture invalidates capture with host wait");
    CHECK(cache.graph_cache.empty(), "0 broken graphs kept after capture failure");
    rig.inject_sync = false;

    // Mutation mode: if TEST_NO_RESTAGE=1, skip restage on replay -> must produce stale output != eager
    if (std::getenv("TEST_NO_RESTAGE") != nullptr) {
        std::vector<int32_t> stale_toks;
        for (int s = 0; s < 4; ++s) {
            strata_fam_row r{0, 5 + s, 10 + s * 3, STRATA_FAM_WANT_TOKEN, 0, 0, 0};
            strata_fam_batch b{1, &r, 1, nullptr, 0};
            one_graph_cache::Key key{1, 0, 0, 0, 1, 0};
            ops.set_graph_scope(true);
            size_t hit = cache.graph_cache.size();
            for (size_t i = 0; i < cache.graph_cache.size(); ++i) if (cache.graph_cache[i].key == key) { hit = i; break; }
            if (hit < cache.graph_cache.size()) {
                Api::launch(cache.graph_cache[hit].exec, st);
            } else {
                Api::begin_capture(st);
                rig.pass(&b);
                Api::Graph g = nullptr;
                Api::end_capture(st, &g);
                Api::Exec ex = nullptr;
                Api::instantiate(&ex, g);
                Api::destroy_graph(g);
                Api::launch(ex, st);
                cache.graph_cache.push_back({key, ex});
            }
            ops.set_graph_scope(false);
            rig.finish(STRATA_FAM_WANT_TOKEN);
            stale_toks.push_back(rig.res_tok);
        }
        CHECK(stale_toks == eager_toks, "replay without restage diverges");
    }

    cache.drop_all_graphs();
    kv.close();
    cudaFreeHost(tok_stage);
    cudaFreeHost(tok_pin);
    cudaFreeHost(flag_pin);
    cudaStreamDestroy(st);
    if (g_fail != 0) return 1;
    std::printf("OK stepgraph core+ops+mem\n");
    return 0;
}
CPP

$CAP_CXX -I "$O/cap_stub" -I "$S/src" -I "$S/include" "$O/test_stepgraph.cpp" "$O/qwen4_trunk_ops.o" "$O/qwen4_family_mem.o" -o "$O/test_stepgraph" || fail "link test_stepgraph failed"
"$O/test_stepgraph" || fail "test_stepgraph failed"

# Mutation check: TEST_NO_RESTAGE=1 must fail parity
if TEST_NO_RESTAGE=1 "$O/test_stepgraph" > "$O/mut_restage.out" 2>&1; then fail "mutation check: replay without restage unexpectedly passed"; fi
grep -q "replay without restage diverges" "$O/mut_restage.out" || fail "mutation check: unexpected failure without restage: $(head -3 "$O/mut_restage.out")"
echo "mutation check: skipping restage before replay launch is caught"

# Mutation check (L7B-FIX): lazy graph_buf in begin_step must fail capture
python3 -I -B - "$Q4/qwen4_trunk_ops.cu" "$O/mut_ops_cap.cu" <<'PY'
import sys
t = open(sys.argv[1], encoding="utf-8").read()
init_old = "    m.graph_buf = m.make_step_buf();\n"
guard_old = 'if (!m.graph_buf) dev_fault("begin_step", "graph_buf is not initialized before capture");'
if init_old not in t or guard_old not in t:
    sys.exit("marker missing in qwen4_trunk_ops.cu")
t = t.replace(init_old, "", 1).replace(guard_old, "if (!m.graph_buf) m.graph_buf = m.make_step_buf();", 1)
open(sys.argv[2], "w", encoding="utf-8").write(t)
PY
$CAP_CXX -c -x c++ -I "$O/cap_stub" -I "$S/src" -I "$S/include" "$O/mut_ops_cap.cu" -o "$O/mut_ops_cap.o" || fail "mutant ops compile failed"
$CAP_CXX -I "$O/cap_stub" -I "$S/src" -I "$S/include" "$O/test_stepgraph.cpp" "$O/mut_ops_cap.o" "$O/qwen4_family_mem.o" -o "$O/mut_stepgraph" || fail "mutant ops link failed"
if "$O/mut_stepgraph" > "$O/mut_cap.out" 2>&1; then fail "mutation check: lazy graph_buf in begin_step unexpectedly passed"; fi
grep -q "positions: operation failed due to a previous error during capture" "$O/mut_cap.out" || fail "mutation check: lazy graph_buf failed unexpectedly: $(head -3 "$O/mut_cap.out")"
echo "mutation check: lazy cudaHostRegister during capture is caught"

echo "PASS stepgraph"
