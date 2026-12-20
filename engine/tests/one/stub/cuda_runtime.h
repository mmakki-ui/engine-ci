// stub cuda_runtime.h for the A3 host test: streams, events, capture, graphs, host nodes on the desk (no nvcc). ASD-STE100.
// Model: eager = each call runs at once in program order (a legal order). Capture = each call becomes a node with dependencies
// (stream order, event record/wait). A graph replay runs the nodes in a RANDOM topological order: a missing dependency shows as a wrong result.
#pragma once
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <functional>
#include <map>
#include <vector>
#define CUDART_CB
typedef int cudaError_t;
enum { cudaSuccess = 0, cudaErrorInvalidValue = 1 };
enum { cudaStreamNonBlocking = 1, cudaEventDisableTiming = 2, cudaHostAllocMapped = 4, cudaHostAllocDefault = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
enum cudaStreamCaptureMode { cudaStreamCaptureModeThreadLocal };
typedef void (*cudaHostFn_t)(void*);
struct stub_graph;
struct stub_stream { std::vector<int> last; stub_graph* cap = nullptr; };
struct stub_event { std::vector<int> nodes; bool ever = false; stub_graph* cap = nullptr; };
typedef stub_stream* cudaStream_t;
typedef stub_event* cudaEvent_t;
struct stub_node { std::function<void()> run; std::vector<int> deps; };
struct stub_graph { std::vector<stub_node> nodes; std::vector<stub_stream*> joined; };
typedef stub_graph* cudaGraph_t;
typedef stub_graph* cudaGraphExec_t;
inline unsigned& stub_seed() { static unsigned s = 1; return s; }
inline void stub_issue(cudaStream_t st, std::function<void()> f) {   // one operation on a stream
    if (!st->cap) { f(); return; }
    stub_graph* g = st->cap;
    g->nodes.push_back({std::move(f), st->last});
    st->last = {static_cast<int>(g->nodes.size()) - 1};
}
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { *s = new stub_stream(); return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t s) { delete s; return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { *e = new stub_event(); return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s) { e->nodes = s->last; e->ever = true; e->cap = s->cap; return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned) {
    if (!e->ever) return cudaErrorInvalidValue;
    if (e->cap && s->cap == nullptr) { s->cap = e->cap; s->last.clear(); e->cap->joined.push_back(s); }   // the side stream joins the capture
    if (s->cap == nullptr) return cudaSuccess;                       // eager: record already ran
    for (int n : e->nodes) s->last.push_back(n);                     // capture: a join edge
    return cudaSuccess;
}
inline cudaError_t cudaLaunchHostFunc(cudaStream_t s, cudaHostFn_t fn, void* ud) { stub_issue(s, [=] { fn(ud); }); return cudaSuccess; }
inline cudaError_t cudaHostAlloc(void** p, size_t n, unsigned) { *p = std::calloc(1, n); return cudaSuccess; }
inline cudaError_t cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaHostGetDevicePointer(void** d, void* h, unsigned) { *d = h; return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind, cudaStream_t st) { stub_issue(st, [=] { std::memcpy(d, s, n); }); return cudaSuccess; }
inline cudaError_t cudaStreamBeginCapture(cudaStream_t s, cudaStreamCaptureMode) { s->cap = new stub_graph(); s->last.clear(); return cudaSuccess; }
inline cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t* g) { *g = s->cap; for (auto* j : s->cap->joined) { j->cap = nullptr; j->last.clear(); } s->cap = nullptr; s->last.clear(); return cudaSuccess; }
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, void*, void*, unsigned long long) { *e = g; return cudaSuccess; }
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t e, cudaStream_t) {   // a random topological order
    const int n = static_cast<int>(e->nodes.size());
    std::vector<int> left(n, 0), done(n, 0);
    for (int i = 0; i < n; ++i) { std::sort(e->nodes[i].deps.begin(), e->nodes[i].deps.end()); e->nodes[i].deps.erase(std::unique(e->nodes[i].deps.begin(), e->nodes[i].deps.end()), e->nodes[i].deps.end()); left[i] = static_cast<int>(e->nodes[i].deps.size()); }
    for (int k = 0; k < n; ++k) {
        std::vector<int> ready;
        for (int i = 0; i < n; ++i) if (!done[i] && left[i] == 0) ready.push_back(i);
        if (ready.empty()) std::abort();
        stub_seed() = stub_seed() * 1103515245u + 12345u;
        const int pick = ready[(stub_seed() >> 8) % ready.size()];
        e->nodes[pick].run(); done[pick] = 1;
        for (int i = 0; i < n; ++i) for (int d : e->nodes[i].deps) if (d == pick) --left[i];
    }
    return cudaSuccess;
}
