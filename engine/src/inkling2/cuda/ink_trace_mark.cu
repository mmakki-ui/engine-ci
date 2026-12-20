// engine/src/inkling2/cuda/ink_trace_mark.cu - the trace kernels of the Inkling2 card path (T9 pick counts; the INK_KVSIM probe). The
// word marker T2 of every family is src/one/trace/one_trace_mark.cu (unit MOVE-TRACE). Its own translation unit, so the CUDA module of
// the base kernels (ink_cuda_backend.cu) keeps its device code. Launched only with INK_TRACE.
#include <cuda_runtime.h>
#include <cstdint>   // ink/b1 T9

namespace strata::ink {

// ink/b1 T9 (INK_TRACE): the pick count of one visit: cnt[e] += 1 for each of the n = M x 8 picks in topk_idx. Integer atomics, so
// the counts do not depend on the order. It only reads topk_idx: the answers do not change. Here, so the base module keeps its code.
__global__ void k_ink_b1_route_count(const int32_t* __restrict__ topk_idx, int n, uint32_t* __restrict__ cnt) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int e = topk_idx[i];
        if (e >= 0 && e < 128) atomicAdd(&cnt[e], 1u);
    }
}

void ink_b1_route_count_launch(cudaStream_t st, const int32_t* topk_idx, int M, uint32_t* cnt) {
    const int n = (M > 0 ? M : 1) * 8;
    const int blk = (n + 255) / 256 < 64 ? (n + 255) / 256 : 64;
    k_ink_b1_route_count<<<blk, 256, 0, st>>>(topk_idx, n, cnt);
}

// ink/kvsim (INK_KVSIM=1, a probe): the expert ids of a token at the passes of one core layer. prev = [3 passes][mb][8] ids of
// this layer; cnt = [3 pairs][2] = (ids in common, tokens) for the pairs 0-1, 1-2, 0-2. It only reads topk_idx.
__global__ void k_ink_kvsim_pick(const int32_t* __restrict__ topk_idx, int M, int pass, int mb, int32_t* prev, uint32_t* cnt) {
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < M; t += gridDim.x * blockDim.x) {
        int32_t cur[8];
        for (int j = 0; j < 8; ++j) {
            cur[j] = topk_idx[(size_t)t * 8 + j];
            prev[((size_t)pass * mb + t) * 8 + j] = cur[j];
        }
        for (int q = 0; q < pass; ++q) {
            unsigned ov = 0;
            for (int j = 0; j < 8; ++j) {
                const int32_t a = prev[((size_t)q * mb + t) * 8 + j];
                for (int i = 0; i < 8; ++i) {
                    if (a == cur[i]) { ++ov; break; }
                }
            }
            const int pair = (pass == 1) ? 0 : ((q == 1) ? 1 : 2);
            atomicAdd(&cnt[pair * 2], ov);
            atomicAdd(&cnt[pair * 2 + 1], 1u);
        }
    }
}

void ink_kvsim_pick_launch(cudaStream_t st, const int32_t* topk_idx, int M, int pass, int mb, int32_t* prev, uint32_t* cnt) {   // ink/kvsim
    if (M <= 0 || M > mb || pass < 0 || pass > 2) return;
    k_ink_kvsim_pick<<<(M + 127) / 128, 128, 0, st>>>(topk_idx, M, pass, mb, prev, cnt);
}

}  // namespace strata::ink
