// fake cuda_runtime.h for tests/one/e4/INK-FLOW.sh (case S): the calls that core/one_dev_stage.cuh makes, on the host heap. ASD-STE100.
// The card has a memory limit and a call that fails on request: cudaMalloc gives cudaErrorInvalidValue above the limit or at the call that the test names.
// Each call is logged, so that a test can compare the order of the calls of 2 texts.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

typedef int cudaError_t;
enum { cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaErrorMemoryAllocation = 2 };
enum { cudaHostRegisterPortable = 1, cudaHostRegisterMapped = 2 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1 };
struct fake_stream_t {};
typedef fake_stream_t* cudaStream_t;

struct FakeCuda {
    size_t limit = SIZE_MAX;       // the card memory in bytes
    size_t live = 0;
    int fail_nth = -1;             // the cudaMalloc with this number (0 based) fails
    int n_malloc = 0;
    std::vector<std::string> log;
    std::map<void*, size_t> blocks;
    std::map<void*, int> serial;   // the number of the cudaMalloc call that made a live block (a test compares which call made which buffer)
};
inline FakeCuda& fake_cuda() { static FakeCuda f; return f; }

inline int fake_cuda_serial(void* p) { auto it = fake_cuda().serial.find(p); return it == fake_cuda().serial.end() ? -1 : it->second; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaMalloc(void** p, size_t n) {
    FakeCuda& f = fake_cuda();
    const int k = f.n_malloc++;
    f.log.push_back("malloc " + std::to_string(n));
    if (k == f.fail_nth || n > f.limit - f.live) { *p = nullptr; f.log.push_back("  fail"); return cudaErrorMemoryAllocation; }
    *p = std::malloc(n == 0 ? 1 : n);
    f.blocks[*p] = n;
    f.serial[*p] = k;
    f.live += n;
    return cudaSuccess;
}
inline cudaError_t cudaFree(void* p) {
    FakeCuda& f = fake_cuda();
    if (p == nullptr) return cudaSuccess;
    auto it = f.blocks.find(p);
    if (it == f.blocks.end()) { f.log.push_back("free unknown"); return cudaErrorInvalidValue; }
    f.log.push_back("free " + std::to_string(it->second));
    f.live -= it->second;
    f.blocks.erase(it);
    f.serial.erase(p);
    std::free(p);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind, cudaStream_t) { std::memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t cudaHostRegister(void*, size_t, unsigned) { return cudaSuccess; }
inline cudaError_t cudaHostUnregister(void*) { return cudaSuccess; }
inline cudaError_t cudaHostGetDevicePointer(void** d, void* h, unsigned) { *d = h; return cudaSuccess; }
