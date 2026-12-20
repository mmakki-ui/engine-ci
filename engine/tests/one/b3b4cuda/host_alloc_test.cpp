// The syntax stub supplies no storage. A successful allocation would let
// Qwen4's halloc pass a null destination to memset.
#include "syntax/cuda_runtime.h"
#include <cstdio>

int main() {
    int sentinel = 0;
    void* p = &sentinel;
    const auto err = cudaHostAlloc(&p, sizeof(sentinel), cudaHostAllocDefault);
    if (err != cudaErrorMemoryAllocation || p != nullptr) {
        std::fprintf(stderr, "FAIL cudaHostAlloc stub: status=%d, p=%p\n", int(err), p);
        return 1;
    }
    std::puts("PASS cudaHostAlloc stub");
    return 0;
}
