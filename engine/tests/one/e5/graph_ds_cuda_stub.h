// graph_ds_cuda_stub.h - the fake CUDA runtime of GRAPH-DS.sh (unit U-GRAPH-DS, plan row 40). ASD-STE100.
// It holds only the calls that lever 2a of DeepSeek (ds4_model.cu, ag_run) and the core graph cache (one_graph_cache.hpp) make. Each call writes one text line to
// fake::log, with ids (a counter), never pointers: the log of the base block and the log of the new block are equal text when the driver calls are equal.
// The faults come from one random generator that both sides reset to the same seed: a different order of calls gives a different fault, so the test sees it.
// Signatures: /usr/local/cuda-13.0/include/cuda_runtime_api.h (BeginCapture, EndCapture, IsCapturing, GraphGetNodes, GraphExecUpdate, GraphInstantiate 3-argument :11609,
// GraphLaunch, EventCreateWithFlags, EventQuery, EventRecord, EventDestroy, MemGetInfo) and cuda_runtime.h (GraphInstantiate 5-argument).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
typedef struct CUstream_st* cudaStream_t;
typedef struct CUgraph_st* cudaGraph_t;
typedef struct CUgraphExec_st* cudaGraphExec_t;
typedef struct CUgraphNode_st* cudaGraphNode_t;
typedef struct CUevent_st* cudaEvent_t;
enum cudaError_t { cudaSuccess = 0, cudaErrorMemoryAllocation = 2, cudaErrorNotReady = 600, cudaErrorGraphExecUpdateFailure = 910 };
enum cudaStreamCaptureMode { cudaStreamCaptureModeThreadLocal = 1 };
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0, cudaStreamCaptureStatusActive = 1 };
struct cudaGraphExecUpdateResultInfo { int result = 0; };
#define cudaEventDisableTiming 0x02
namespace fake {
inline std::vector<std::string> log;
inline std::mt19937 rng;
inline unsigned fault_every = 0;     // 0 = no fault; n = about one call in n fails
inline unsigned busy_every = 3;      // an event is not done in about one query in n
inline unsigned stuck_every = 0;     // 0 = never; n = the stream stays in capture after the end in about one capture in n
inline unsigned update_bad = 3;      // a graph update fails in about one try in n
inline uintptr_t ids = 0;
inline long long free_b = 1ll << 33;
inline cudaError_t last = cudaSuccess;
inline FILE* err = nullptr;          // the text of stderr of the code under test
inline void reset(unsigned seed, unsigned faults, unsigned busy, unsigned stuck, unsigned upd) {
    log.clear(); rng.seed(seed); fault_every = faults; busy_every = busy; stuck_every = stuck; update_bad = upd; ids = 0; free_b = 1ll << 33; last = cudaSuccess;
}
inline bool hit(unsigned n) { return n != 0 && rng() % n == 0u; }
inline bool bad() { return hit(fault_every); }
inline std::string h(const void* p) { return std::to_string(reinterpret_cast<uintptr_t>(p)); }
template <class T> T make() { return reinterpret_cast<T>(++ids); }
inline cudaError_t fail(cudaError_t e) { last = e; return e; }
}
inline const char* cudaGetErrorString(cudaError_t e) {
    switch (e) {
        case cudaSuccess: return "no error";
        case cudaErrorMemoryAllocation: return "out of memory";
        case cudaErrorNotReady: return "device not ready";
        case cudaErrorGraphExecUpdateFailure: return "graph update failed";
    }
    return "unknown error";
}
inline cudaError_t cudaGetLastError(void) { const cudaError_t e = fake::last; fake::last = cudaSuccess; fake::log.push_back(std::string("lasterr ") + cudaGetErrorString(e)); return e; }
inline cudaError_t cudaStreamBeginCapture(cudaStream_t s, enum cudaStreamCaptureMode) {
    const bool b = fake::bad();
    fake::log.push_back("begin " + fake::h(s) + (b ? " ERR" : ""));
    return b ? fake::fail(cudaErrorMemoryAllocation) : cudaSuccess;
}
inline cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t* g) {
    const bool b = fake::bad(), none = fake::bad();
    *g = (b || none) ? nullptr : fake::make<cudaGraph_t>();
    fake::log.push_back("end " + fake::h(s) + " " + fake::h(*g) + (b ? " ERR" : ""));
    return b ? fake::fail(cudaErrorMemoryAllocation) : cudaSuccess;
}
inline cudaError_t cudaStreamIsCapturing(cudaStream_t s, cudaStreamCaptureStatus* st) {
    const bool b = fake::bad();
    *st = fake::hit(fake::stuck_every) ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
    fake::log.push_back("iscap " + fake::h(s) + " " + std::to_string((int)*st) + (b ? " ERR" : ""));
    return b ? fake::fail(cudaErrorMemoryAllocation) : cudaSuccess;
}
inline cudaError_t cudaGraphGetNodes(cudaGraph_t g, cudaGraphNode_t*, size_t* n) {
    const bool b = fake::bad();
    if (!b) *n = 3u + (size_t)(fake::rng() % 3u);
    fake::log.push_back("nodes " + fake::h(g) + (b ? " ERR" : " " + std::to_string(*n)));
    return b ? fake::fail(cudaErrorMemoryAllocation) : cudaSuccess;
}
inline cudaError_t cudaGraphExecUpdate(cudaGraphExec_t e, cudaGraph_t g, cudaGraphExecUpdateResultInfo*) {
    const bool b = fake::hit(fake::update_bad);
    fake::log.push_back("update " + fake::h(e) + " " + fake::h(g) + (b ? " ERR" : ""));
    return b ? fake::fail(cudaErrorGraphExecUpdateFailure) : cudaSuccess;
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, unsigned long long flags) {
    const bool b = fake::bad();
    if (!b) *e = fake::make<cudaGraphExec_t>();
    fake::log.push_back("inst " + fake::h(g) + " flags " + std::to_string(flags) + " " + fake::h(*e) + (b ? " ERR" : ""));
    if (!b) fake::free_b -= 4096;
    return b ? fake::fail(cudaErrorMemoryAllocation) : cudaSuccess;
}
static inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, cudaGraphNode_t*, char*, size_t) { return ::cudaGraphInstantiate(e, g, 0ull); }
inline cudaError_t cudaGraphDestroy(cudaGraph_t g) { fake::log.push_back("gdestroy " + fake::h(g)); return cudaSuccess; }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t e) { fake::log.push_back("edestroy " + fake::h(e)); return cudaSuccess; }
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t e, cudaStream_t s) {
    const bool b = fake::bad();
    fake::log.push_back("launch " + fake::h(e) + " " + fake::h(s) + (b ? " ERR" : ""));
    return b ? fake::fail(cudaErrorMemoryAllocation) : cudaSuccess;
}
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* ev, unsigned int fl) {
    const bool b = fake::bad();
    if (!b) *ev = fake::make<cudaEvent_t>();
    fake::log.push_back("evcreate " + std::to_string(fl) + " " + fake::h(*ev) + (b ? " ERR" : ""));
    return b ? fake::fail(cudaErrorMemoryAllocation) : cudaSuccess;
}
inline cudaError_t cudaEventQuery(cudaEvent_t ev) {
    const bool busy = fake::hit(fake::busy_every);
    fake::log.push_back("evquery " + fake::h(ev) + (busy ? " busy" : " done"));
    return busy ? cudaErrorNotReady : cudaSuccess;   // (cudaErrorNotReady is not a sticky error: no fake::last)
}
inline cudaError_t cudaEventRecord(cudaEvent_t ev, cudaStream_t s) {
    const bool b = fake::bad();
    fake::log.push_back("evrecord " + fake::h(ev) + " " + fake::h(s) + (b ? " ERR" : ""));
    return b ? fake::fail(cudaErrorMemoryAllocation) : cudaSuccess;
}
inline cudaError_t cudaEventDestroy(cudaEvent_t ev) { fake::log.push_back("evdestroy " + fake::h(ev)); return cudaSuccess; }
inline cudaError_t cudaMemGetInfo(size_t* f, size_t* t) {
    *f = (size_t)fake::free_b; *t = (size_t)1 << 34;
    fake::log.push_back("meminfo " + std::to_string(*f));
    return cudaSuccess;
}
inline cudaError_t cudaSetDevice(int d) { fake::log.push_back("setdev " + std::to_string(d)); return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t s) { fake::log.push_back("sync " + fake::h(s)); return cudaSuccess; }
