// opt/one_stage_pick.cuh - DS-STAGE-CORE (row E5-R3-DS-002): the card stage of RAM-store bodies for the picks of a token. ASD-STE100. Host code for nvcc.
// Own file in one/opt (not in core), because it holds 2 kernels and a <<< >>> launch: the stub device pass of e5/GGUF-TYPES.sh (it defines __CUDACC__ and no launch syntax)
// compiles each file that the Qwen4 and Inkling2 sources include, and each file of core/ must be in the dependency list of each family (ONE.sh row R2). The rule of the pick stage is in core/one_stage_ring.hpp. A family that stages store bodies (DeepSeek, ds4_model.cu) includes this file.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <atomic>

#include "../core/one_stage_ring.hpp"

// DS-STAGE-CORE (row E5-R3-DS-002): THE card stage of RAM-store bodies for the picks of a token (DeepSeek, DS4_STORE_ZC). The rule is one_stage::pick_* of one_stage_ring.hpp.
// A copy KERNEL and not one_dev_copy_h2d: the source is tab[idx[i]], known only on the card (see the comment of the rule). Parent text: zc_stage of ds4_kernels.cu.
// Grid of the parent: the copy is `blocks` x k blocks of 256 threads (blocks is a parameter with the default 64 of the parent); the fix is 1 block of 32 threads, so k is at most 32.
// ROWGUARD (rank 39): match ds4_launch.h. Metal uses the host form even when a CUDA or HIP macro is defined.
#if (defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP__)) && !defined(STRATA_METAL)
#define ONE_STAGE_PICK_DEV 1
#endif
#ifdef ONE_STAGE_PICK_DEV
static __global__ void k_one_stage_pick_copy(const unsigned long long* __restrict__ plan, const int* __restrict__ idx, const unsigned long long* __restrict__ tab,
                                             uint8_t* __restrict__ stage, size_t stride, size_t bytes) {
    // DS-ZC-FIX: the word is uint4, as in the parent zc_copy_kernel (one ld.v4 and one st.v4 by type); same size and alignment as one_stage::PickWord
    static_assert(sizeof(uint4) == sizeof(one_stage::PickWord) && alignof(uint4) == alignof(one_stage::PickWord), "uint4 and PickWord differ");
    one_stage::pick_copy_part<uint4>(plan, idx, tab, stage, stride, bytes, static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x),
                              static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
}
static __global__ void k_one_stage_pick_fix(unsigned long long* __restrict__ plan, const int* __restrict__ idx, const unsigned long long* __restrict__ tab, int k,
                                            uint8_t* __restrict__ stage, size_t stride) {
    one_stage::pick_fix(plan, idx, tab, k, stage, stride, static_cast<int>(threadIdx.x));
}
#endif
inline void one_dev_stage_picks(unsigned long long* plan, const int* idx, const unsigned long long* tab, int k, uint8_t* stage, size_t stride, size_t bytes,
                                cudaStream_t st, int blocks = 64) {
    if (k <= 0 || blocks <= 0) return;
#ifdef ONE_STAGE_PICK_DEV
    k_one_stage_pick_copy<<<dim3(blocks, k), 256, 0, st>>>(plan, idx, tab, stage, stride, bytes);
    k_one_stage_pick_fix<<<1, 32, 0, st>>>(plan, idx, tab, k, stage, stride);
    {   // ROWGUARD (rank 39, round 2 M1): a launch check that does NOT clear the error. cudaPeekAtLastError leaves it for the check of the caller. One line, the first failure only.
        const cudaError_t e = cudaPeekAtLastError();
        static std::atomic<bool> said(false);
        if (e != cudaSuccess && !said.exchange(true))
            std::fprintf(stderr, "[one-fault] stage picks: the launch failed or an earlier error is pending: %s (k %d, blocks %d)\n", cudaGetErrorString(e), k, blocks);
    }
#else
    (void) st;   // the host form (e5/DS-STAGE.sh): the same functions, one thread for each block; the fix runs after all copies, as the second launch does
    for (int i = 0; i < k; ++i)
        for (int b = 0; b < blocks; ++b) one_stage::pick_copy_part(plan, idx, tab, stage, stride, bytes, i, b, blocks, 0, 1);
    for (int i = 0; i < 32; ++i) one_stage::pick_fix(plan, idx, tab, k, stage, stride, i);
#endif
}
