// cuda_runtime.h - the DESK SHIM of U-B3b-3 (tests/one/b3b3cuda). NOT the CUDA header. It lets g++ compile the real kernels of native_gr_norm.cu and
// native_ple_postops.cu (after run_emu.sh turned each <<<grid, block, 0, stream>>> launch into SHIM_LAUNCH) and run them with one std::thread per CUDA thread.
// The shim keeps what the two files use: blockIdx / threadIdx / blockDim / gridDim, __shared__ (static: one block runs at a time), __syncthreads, __shfl_xor_sync
// (a block-wide barrier and a slot per thread), the exact-rounding float intrinsics (compile with -ffp-contract=off) and rsqrtf (1 / sqrtf). The .cu files
// are not edited. This shim does NOT prove nvcc code generation (fast-math, FMA contraction, rsqrtf rounding): that stays a card check.
#pragma once
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static
#define __syncthreads() ::shim::sync()
#define __shfl_xor_sync(mask, v, off, ...) ::shim::shfl_xor((v), (off))

struct dim3 {
    unsigned x = 1, y = 1, z = 1;
    dim3() = default;
    dim3(unsigned a, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
inline thread_local dim3 threadIdx, blockIdx, blockDim, gridDim;

typedef void* cudaStream_t;
enum cudaError_t { cudaSuccess = 0 };
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline const char* cudaGetErrorString(cudaError_t) { return "no error"; }

inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline float __fmul_rn(float a, float b) { volatile float r = a * b; return r; }
inline float __fadd_rn(float a, float b) { volatile float r = a + b; return r; }
inline float __fmaf_rn(float a, float b, float c) { return std::fmaf(a, b, c); }

namespace shim {
struct BlockState {
    std::barrier<> bar;
    std::vector<float> slots;
    explicit BlockState(unsigned n) : bar((std::ptrdiff_t) n), slots(n, 0.0f) {}
};
inline thread_local BlockState* cur = nullptr;
inline void sync() { cur->bar.arrive_and_wait(); }
inline float shfl_xor(float v, int off) {
    cur->slots[threadIdx.x] = v;
    cur->bar.arrive_and_wait();
    const float r = cur->slots[threadIdx.x ^ (unsigned) off];
    cur->bar.arrive_and_wait();
    return r;
}
// blocks run one after the other; the threads of a block run together (a barrier needs them all)
template <class F>
void launch(dim3 grid, dim3 block, F f) {
    const unsigned n = block.x * block.y * block.z;
    for (unsigned bz = 0; bz < grid.z; ++bz)
        for (unsigned by = 0; by < grid.y; ++by)
            for (unsigned bx = 0; bx < grid.x; ++bx) {
                BlockState st(n);
                std::vector<std::thread> ts;
                ts.reserve(n);
                for (unsigned t = 0; t < n; ++t)
                    ts.emplace_back([&, t] {
                        cur = &st;
                        threadIdx = dim3(t, 0, 0);
                        blockIdx = dim3(bx, by, bz);
                        blockDim = block;
                        gridDim = grid;
                        f();
                    });
                for (auto& th : ts) th.join();
            }
}
}  // namespace shim

#define SHIM_LAUNCH(kernel, grid, block, ...) ::shim::launch(dim3(grid), dim3(block), [&] { kernel(__VA_ARGS__); })
