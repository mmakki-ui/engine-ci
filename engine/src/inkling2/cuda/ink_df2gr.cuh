// engine/src/inkling2/cuda/ink_df2gr.cuh - ink/df2gr (lever DF2GR, class A; unit gaps, GAPS.md rank 3). ASD-STE100.
// Captures InkDF2::draft_tree (~85 eager kernels/step) into a CUDA Graph, stages k_df2_lattice codebooks ONCE per block into
// shared memory (16x fewer PCIe reads of host-mapped codebooks), skips dead df2_select when !dump, and packs d_toptok + d_lat
// into one contiguous 7,616 B D2H copy instead of 5 separate D2H copies.
// Class A: bit-identical float32 operations in the exact same order as cuda/ink_df2.cuh:61-75 (k_df2_lattice) and df2_iota_pos.
// Zero __device__ globals (no SASS symbol address shift). Switch INK_DF2GR=1 (requires INK_DF2=1).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

#include "../../one/core/one_graph_cache.hpp"   // unit GRAPH: the capture and replay of one graph is the core
#include "../ink_trace.h"

namespace ink_df2gr {

constexpr int kPosCnt    = 7;
constexpr int kTopK      = 16;
constexpr int kMaxRank   = 128;   // Inkling-2-Mini DFlash2 selector rank = 128 (256 B/row)
constexpr int kTokWords  = kPosCnt * kTopK;                // 112 int32s (448 B)
constexpr int kLatWords  = kPosCnt * kTopK * kTopK;        // 1792 floats (7,168 B)
constexpr int kPackWords = kTokWords + kLatWords;          // 1904 x 4 B = 7,616 B
constexpr size_t kPackBytes = (size_t)kPackWords * sizeof(uint32_t);

// Device-pointer iota: reads anchor position from d_meta[0] so draft_tree has zero step-varying host kernel args (graph-capturable).
__global__ void __launch_bounds__(32) k_df2gr_iota_pos(int32_t* __restrict__ pos_out, const int32_t* __restrict__ d_meta, int n) {
    const int i = threadIdx.x;
    if (i < n) pos_out[i] = d_meta[0] + i;
}

// SMEM-staged bit-exact selector lattice (parent: cuda/ink_df2.cuh:61 k_df2_lattice).
// Grid: 7 (one block per drafted position p), Block: 256 (i = tid >> 4, j = tid & 15).
// Stages g[p][0..rank-1] (512 B), pred_cb rows (1 row for p == 0, 16 rows for p > 0; 4 KB), and succ_cb rows (16 rows; 4 KB)
// ONCE per block using coalesced uint4 loads when rank % 8 == 0 and aligned, cutting PCIe/DRAM reads of codebooks by 16x.
// Then executes the exact parent fmaf/tanhf loop in identical order: 100% bit-identical.
__global__ void __launch_bounds__(256) k_df2gr_lattice(
    const float* __restrict__ g,
    const float* __restrict__ unary,
    const int32_t* __restrict__ tok,
    const uint16_t* __restrict__ pred_cb,
    const uint16_t* __restrict__ succ_cb,
    const int32_t* __restrict__ anchor_tok,
    float* __restrict__ lat,
    int rank,
    float cap) {
    const int p = blockIdx.x;
    const int tid = threadIdx.x;
    const int i = tid >> 4;
    const int j = tid & 15;

    if (rank <= kMaxRank) {
        __shared__ alignas(16) float    s_g[kMaxRank];
        __shared__ alignas(16) uint16_t s_a[16][kMaxRank];
        __shared__ alignas(16) uint16_t s_b[16][kMaxRank];
        __shared__ int32_t s_pred[16];
        __shared__ int32_t s_cand[16];

        if (tid < 16) {
            s_pred[tid] = (p == 0) ? *anchor_tok : tok[(p - 1) * 16 + tid];
            s_cand[tid] = tok[p * 16 + tid];
        }
        if (tid < rank) s_g[tid] = g[(size_t)p * rank + tid];
        __syncthreads();

        const bool vec8 = ((rank & 7) == 0) &&
                          ((reinterpret_cast<std::uintptr_t>(pred_cb) & 15u) == 0u) &&
                          ((reinterpret_cast<std::uintptr_t>(succ_cb) & 15u) == 0u);
        const int n_pred_rows = (p == 0) ? 1 : 16;
        if (vec8) {
            const int r8 = rank >> 3;   // 16 uint4s per row for rank = 128
            for (int idx = tid; idx < n_pred_rows * r8; idx += 256) {
                const int row = idx / r8;
                const int c8  = idx - row * r8;
                const uint4* src = reinterpret_cast<const uint4*>(pred_cb + (size_t)s_pred[row] * rank);
                reinterpret_cast<uint4*>(s_a[row])[c8] = src[c8];
            }
            for (int idx = tid; idx < 16 * r8; idx += 256) {
                const int row = idx / r8;
                const int c8  = idx - row * r8;
                const uint4* src = reinterpret_cast<const uint4*>(succ_cb + (size_t)s_cand[row] * rank);
                reinterpret_cast<uint4*>(s_b[row])[c8] = src[c8];
            }
        } else {
            for (int idx = tid; idx < n_pred_rows * rank; idx += 256) {
                const int row = idx / rank;
                const int d   = idx - row * rank;
                s_a[row][d] = pred_cb[(size_t)s_pred[row] * rank + d];
            }
            for (int idx = tid; idx < 16 * rank; idx += 256) {
                const int row = idx / rank;
                const int d   = idx - row * rank;
                s_b[row][d] = succ_cb[(size_t)s_cand[row] * rank + d];
            }
        }
        __syncthreads();

        const uint16_t* a = s_a[(p == 0) ? 0 : i];
        const uint16_t* b = s_b[j];
        float acc = 0.0f;
        for (int d = 0; d < rank; ++d) {
            acc = fmaf(__uint_as_float((uint32_t)a[d] << 16) * s_g[d], __uint_as_float((uint32_t)b[d] << 16), acc);
        }
        float s = unary[p * 16 + j] + acc;
        if (cap > 0.0f) s = cap * tanhf(s / cap);
        lat[((size_t)p * 16 + i) * 16 + j] = s;
        return;
    }

    // Fallback for rank > kMaxRank: exact parent loop
    const int pred = (p == 0) ? *anchor_tok : tok[(p - 1) * 16 + i];
    const int cand = tok[p * 16 + j];
    const uint16_t* a = pred_cb + (size_t)pred * rank;
    const uint16_t* b = succ_cb + (size_t)cand * rank;
    const float* gp = g + (size_t)p * rank;
    float acc = 0.0f;
    for (int d = 0; d < rank; ++d) acc = fmaf(__uint_as_float((uint32_t)a[d] << 16) * gp[d], __uint_as_float((uint32_t)b[d] << 16), acc);
    float s = unary[p * 16 + j] + acc;
    if (cap > 0.0f) s = cap * tanhf(s / cap);
    lat[((size_t)p * 16 + i) * 16 + j] = s;
}

// Packs d_toptok (112 int32s) + d_lat (1792 floats) into one contiguous 7,616 B buffer for a single D2H copy.
__global__ void __launch_bounds__(256) k_df2gr_pack_out(
    const int32_t* __restrict__ toptok,
    const float* __restrict__ lat,
    uint32_t* __restrict__ pack) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < kTokWords) {
        pack[idx] = static_cast<uint32_t>(toptok[idx]);
    } else if (idx < kPackWords) {
        pack[idx] = __float_as_uint(lat[idx - kTokWords]);
    }
}

inline void iota_pos(int32_t* pos_out, const int32_t* d_meta, int n, cudaStream_t st) {
    k_df2gr_iota_pos<<<1, 32, 0, st>>>(pos_out, d_meta, n);
}

inline void lattice(
    const float* g, const float* unary, const int32_t* tok,
    const uint16_t* pred_cb, const uint16_t* succ_cb, const int32_t* anchor_tok,
    float* lat, int rank, float cap, cudaStream_t st) {
    k_df2gr_lattice<<<kPosCnt, 256, 0, st>>>(g, unary, tok, pred_cb, succ_cb, anchor_tok, lat, rank, cap);
}

inline void pack_out(const int32_t* toptok, const float* lat, uint32_t* pack, cudaStream_t st) {
    k_df2gr_pack_out<<<(kPackWords + 255) / 256, 256, 0, st>>>(toptok, lat, pack);
}

// The pack buffers and the trace record of DF2GR. The capture and the replay of the graph are the core (one/core/one_graph_cache.hpp Replay).
struct Df2grState {
    uint32_t* d_pack = nullptr;
    uint32_t* h_pack = nullptr;
    ::one_graph_cache::Replay<::one_graph_cache::CudaApi> graph;

    bool ensure_pack() {
        if (d_pack && h_pack) return true;
        if (cudaMalloc(&d_pack, kPackBytes) != cudaSuccess) {
            (void)cudaGetLastError();
            free_all();
            return false;
        }
        if (cudaHostAlloc(&h_pack, kPackBytes, cudaHostAllocDefault) != cudaSuccess) {
            (void)cudaGetLastError();
            free_all();
            return false;
        }
        return true;
    }

    const int32_t* h_tok() const { return reinterpret_cast<const int32_t*>(h_pack); }
    const float*   h_lat() const { return reinterpret_cast<const float*>(h_pack + kTokWords); }

    // single_ring false = the eager path. k0 = the K ring that the graph holds by value. The warm-up step also runs any first-call init (DF2GV cudaFuncGetAttributes) before the capture.
    template <typename EmitFn>
    void run(cudaStream_t st, bool single_ring, const float* k0, EmitFn&& emit_body) {
        graph.run(st, single_ring, k0, emit_body, [](int made, int nodes) { ink_trace::df2gr_ran(made, nodes, (int)kPackBytes); });
    }

    void free_all() {
        graph.drop();
        if (d_pack) { cudaFree(d_pack); d_pack = nullptr; }
        if (h_pack) { cudaFreeHost(h_pack); h_pack = nullptr; }
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) (void)cudaDeviceGraphMemTrim(dev);
    }
};

}  // namespace ink_df2gr
