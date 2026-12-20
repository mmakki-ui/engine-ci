// cuda_runtime.h - the DESK SHIM of U-B3b-3 (tests/one/b3b3cuda). NOT the CUDA header. It lets g++ compile the real kernels of native_gr_norm.cu and
// native_ple_postops.cu (after run_emu.sh turned each <<<grid, block, 0, stream>>> launch into SHIM_LAUNCH) and run them with cooperative lanes on one Linux host thread.
// The shim keeps what the two files use: blockIdx / threadIdx / blockDim / gridDim, __shared__ (static: one block runs at a time), __syncthreads, __shfl_xor_sync
// (a block-wide barrier and a slot per thread), the exact-rounding float intrinsics (compile with -ffp-contract=off) and rsqrtf (1 / sqrtf). The .cu files
// are not edited. This shim does NOT prove nvcc code generation (fast-math, FMA contraction, rsqrtf rounding): that stays a card check.
#pragma once
#include <ucontext.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <utility>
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
struct BlockState;
inline thread_local BlockState* cur = nullptr;

// These tests launch one-dimensional blocks with uniform block-wide collectives.
// Keep a private stack per logical lane, reused across blocks of the same launch.
// All lanes run on the caller. Never resume any lane past a barrier until every
// lane has suspended there. Returning from a lane transfers to host via uc_link.
struct BlockState {
    static constexpr size_t stack_bytes = 64 * 1024;
    enum class Stop { done, barrier, published, read };
    Stop stop;
    ucontext_t host;
    std::vector<ucontext_t> lanes;
    std::unique_ptr<char[]> stacks;
    std::vector<float> slots;
    std::function<void()> kernel;

    BlockState(unsigned n, std::function<void()> f)
        : lanes(n), stacks(new char[n * stack_bytes]), slots(n), kernel(std::move(f)) {}

    static void enter() {
        cur->kernel();
        cur->stop = Stop::done;
    }

    void yield(Stop reason) {
        stop = reason;
        if (swapcontext(&lanes[threadIdx.x], &host) == -1) std::abort();
    }

    void run() {
        for (unsigned t = 0; t < lanes.size(); ++t) {
            auto& lane = lanes[t];
            if (getcontext(&lane) == -1) std::abort();
            lane.uc_stack = {};
            lane.uc_stack.ss_sp = stacks.get() + t * stack_bytes;
            lane.uc_stack.ss_size = stack_bytes;
            lane.uc_link = &host;
            makecontext(&lane, enter, 0);
        }
        for (;;) {
            Stop phase = Stop::done;
            for (unsigned t = 0; t < lanes.size(); ++t) {
                threadIdx = dim3(t, 0, 0);
                if (swapcontext(&host, &lanes[t]) == -1) std::abort();
                if (t && stop != phase) {
                    std::fputs("CUDA shim: divergent block barrier or lane completion\n", stderr);
                    std::abort();
                }
                phase = stop;
            }
            if (phase == Stop::done) return;
        }
    }
};

inline void sync() { cur->yield(BlockState::Stop::barrier); }
inline float shfl_xor(float v, int off) {
    cur->slots[threadIdx.x] = v;
    cur->yield(BlockState::Stop::published);
    const float r = cur->slots[threadIdx.x ^ (unsigned) off];
    cur->yield(BlockState::Stop::read);
    return r;
}

template <class F>
void launch(dim3 grid, dim3 block, F f) {
    if (cur || block.x == 0 || block.x > 1024 || block.y != 1 || block.z != 1) std::abort();
    BlockState st(block.x, std::move(f));
    cur = &st;
    blockDim = block;
    gridDim = grid;
    for (unsigned bz = 0; bz < grid.z; ++bz)
        for (unsigned by = 0; by < grid.y; ++by)
            for (unsigned bx = 0; bx < grid.x; ++bx) {
                blockIdx = dim3(bx, by, bz);
                st.run();
            }
    cur = nullptr;
}
}  // namespace shim

#define SHIM_LAUNCH(kernel, grid, block, ...) ::shim::launch(dim3(grid), dim3(block), [&] { kernel(__VA_ARGS__); })
