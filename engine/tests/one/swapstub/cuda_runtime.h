// swapstub/cuda_runtime.h - the smallest stub of cuda_runtime.h that lets opt/one_swap_pin.cuh and opt/one_pxc.cuh compile and run on the desk (U-B3a-5, B0-28; HS-3). ASD-STE100.
// Memory calls use malloc/free. A block has a 16 byte header with its size, so the stub can count the live bytes of the card (cudaMalloc), the live pinned bytes (cudaHostAlloc), the live streams and
// the live events: stub_cuda_live_bytes(), stub_cuda_host_live_bytes(), stub_cuda_live_streams(), stub_cuda_live_events(). A test that releases a stage must see 0 for each. cudaMemGetInfo gives
// stub_cuda_set_vram_total() minus the live bytes. The pinned paths of one_swap_pin.cuh are not under test (the switch STRATA_ONE_KV_SWAP stays unset): they only have to compile.
// The runtime calls that one_pxc.cuh makes are all here (13 more than before): cudaMemGetInfo, cudaMemset, cudaMemcpy, cudaDeviceSynchronize, cudaGetDeviceCount, cudaGetDevice, cudaDeviceGetAttribute,
// cudaStreamCreateWithFlags, cudaStreamDestroy, cudaStreamWaitEvent, cudaEventCreateWithFlags, cudaEventDestroy, cudaEventRecord. A call that no header of the desk makes has no stub.
// HS-3 fix 2: stub_cuda_calls() counts every call; stub_cuda_syncs() and stub_cuda_syncs_at_free_host() show the order of a sync and a cudaFreeHost; stub_cuda_fail_after(n) makes the (n + 1)th call
// that makes a block, a pinned block, a stream or an event fail (cudaErrorMemoryAllocation), so a test can end a stage partway.
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
typedef int cudaError_t;
enum { cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaErrorMemoryAllocation = 2 };
enum { cudaHostAllocPortable = 1, cudaHostAllocMapped = 4, cudaHostRegisterPortable = 1, cudaHostRegisterMapped = 2 };
enum { cudaStreamNonBlocking = 1, cudaEventDisableTiming = 2 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3, cudaMemcpyDefault = 4 };
enum cudaDeviceAttr { cudaDevAttrMultiProcessorCount = 16, cudaDevAttrMaxSharedMemoryPerBlock = 8 };
struct stub_stream_t { int pad; };
struct stub_event_t { int pad; };
typedef stub_stream_t* cudaStream_t;
typedef stub_event_t* cudaEvent_t;

struct stub_cuda_state {
    std::atomic<long long> bytes{0}, host_bytes{0}, streams{0}, events{0};
    std::atomic<size_t> vram_total{static_cast<size_t>(16) << 30};
    // HS-3 fix 2 (S1, S4): the count of all runtime calls (a test sees that a path makes no CUDA call), the count of cudaDeviceSynchronize and its value at the last cudaFreeHost (a test sees
    // that the sync comes before the free of the mapped pinned record), and the failure hook: fail_in >= 0 means that the (fail_in + 1)th call that makes a block, a stream or an event fails.
    std::atomic<long long> calls{0}, syncs{0}, syncs_at_free_host{-1}, stream_syncs{0};
    std::atomic<int> fail_in{-1};
};
inline stub_cuda_state& stub_cuda() { static stub_cuda_state s; return s; }
inline long long stub_cuda_live_bytes() { return stub_cuda().bytes.load(); }
inline long long stub_cuda_host_live_bytes() { return stub_cuda().host_bytes.load(); }
inline long long stub_cuda_live_streams() { return stub_cuda().streams.load(); }
inline long long stub_cuda_live_events() { return stub_cuda().events.load(); }
inline long long stub_cuda_calls() { return stub_cuda().calls.load(); }
inline long long stub_cuda_syncs() { return stub_cuda().syncs.load(); }
inline long long stub_cuda_stream_syncs() { return stub_cuda().stream_syncs.load(); }   // INKMISC rank 30: the count of cudaStreamSynchronize
inline long long stub_cuda_syncs_at_free_host() { return stub_cuda().syncs_at_free_host.load(); }
inline void stub_cuda_set_vram_total(size_t n) { stub_cuda().vram_total.store(n); }
inline void stub_cuda_fail_after(int n) { stub_cuda().fail_in.store(n); }   // the (n + 1)th call of cudaMalloc, cudaHostAlloc, cudaStreamCreateWithFlags or cudaEventCreateWithFlags fails; -1 = no failure
inline bool stub_fail_now() {   // true once, at the chosen call; then the hook is off
    int n = stub_cuda().fail_in.load();
    if (n < 0) return false;
    if (n == 0) { stub_cuda().fail_in.store(-1); return true; }
    stub_cuda().fail_in.store(n - 1);
    return false;
}

inline void* stub_block_alloc(size_t n, std::atomic<long long>& live) {
    char* p = static_cast<char*>(std::malloc(n + 16));
    if (!p) return nullptr;
    std::memcpy(p, &n, sizeof(n));
    live += static_cast<long long>(n);
    return p + 16;
}
inline void stub_block_free(void* q, std::atomic<long long>& live) {
    if (!q) return;
    char* p = static_cast<char*>(q) - 16;
    size_t n = 0;
    std::memcpy(&n, p, sizeof(n));
    live -= static_cast<long long>(n);
    std::free(p);
}

inline cudaError_t cudaMalloc(void** p, size_t n) { ++stub_cuda().calls; *p = nullptr; if (stub_fail_now()) return cudaErrorMemoryAllocation; *p = stub_block_alloc(n, stub_cuda().bytes); return *p ? cudaSuccess : cudaErrorInvalidValue; }
inline cudaError_t cudaFree(void* p) { ++stub_cuda().calls; stub_block_free(p, stub_cuda().bytes); return cudaSuccess; }
inline cudaError_t cudaHostAlloc(void** p, size_t n, unsigned) { ++stub_cuda().calls; *p = nullptr; if (stub_fail_now()) return cudaErrorMemoryAllocation; *p = stub_block_alloc(n, stub_cuda().host_bytes); return *p ? cudaSuccess : cudaErrorInvalidValue; }
inline cudaError_t cudaFreeHost(void* p) { ++stub_cuda().calls; stub_cuda().syncs_at_free_host.store(stub_cuda().syncs.load()); stub_block_free(p, stub_cuda().host_bytes); return cudaSuccess; }
inline cudaError_t cudaHostRegister(void*, size_t, unsigned) { ++stub_cuda().calls; return cudaSuccess; }
inline cudaError_t cudaHostUnregister(void*) { ++stub_cuda().calls; return cudaSuccess; }
inline cudaError_t cudaHostGetDevicePointer(void** d, void* h, unsigned) { ++stub_cuda().calls; *d = h; return cudaSuccess; }
inline cudaError_t cudaGetLastError() { ++stub_cuda().calls; return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { ++stub_cuda().calls; return cudaSuccess; }
inline cudaError_t cudaMemGetInfo(size_t* f, size_t* t) {
    ++stub_cuda().calls;
    const long long live = stub_cuda().bytes.load();
    const size_t total = stub_cuda().vram_total.load();
    *t = total;
    *f = live >= static_cast<long long>(total) ? 0 : total - static_cast<size_t>(live);
    return cudaSuccess;
}
inline cudaError_t cudaMemset(void* p, int v, size_t n) { ++stub_cuda().calls; std::memset(p, v, n); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { ++stub_cuda().calls; std::memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { ++stub_cuda().calls; ++stub_cuda().syncs; return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { ++stub_cuda().calls; ++stub_cuda().stream_syncs; return cudaSuccess; }   // INKMISC rank 30: the host job waits on its stream, not on the device
inline cudaError_t cudaGetDeviceCount(int* n) { ++stub_cuda().calls; *n = 1; return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* d) { ++stub_cuda().calls; *d = 0; return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr, int) { ++stub_cuda().calls; *v = 1; return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { ++stub_cuda().calls; *s = nullptr; if (stub_fail_now()) return cudaErrorMemoryAllocation; *s = new stub_stream_t{0}; ++stub_cuda().streams; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t s) { ++stub_cuda().calls; if (!s) return cudaErrorInvalidValue; delete s; --stub_cuda().streams; return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) { ++stub_cuda().calls; return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { ++stub_cuda().calls; *e = nullptr; if (stub_fail_now()) return cudaErrorMemoryAllocation; *e = new stub_event_t{0}; ++stub_cuda().events; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { ++stub_cuda().calls; if (!e) return cudaErrorInvalidValue; delete e; --stub_cuda().events; return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { ++stub_cuda().calls; return cudaSuccess; }
