// engine/src/inkling2/cuda/ink_df2.cuh - ink/df2 (lever DF2, lane DF2-ENG, 27 Nov 2026): the DFlash2 drafter of Inkling 2 Mini
// (incoai/Inkling-2-Mini-DFlash2, Apache-2.0) with a TREE, beside DSpark. Switch INK_DF2=1 + INK_DF2_FILE=<safetensors>.
//
// GLUE, not a new drafter. Taken whole from upstream Strata (MIT, the same project): engine/src/kernels/cuda/dflash2.cu through its
// df2_* functions (include/strata/kernels/dflash2.hpp): the rope table, the grouped dynamic 2-tap convolution, the q / k norm + rope,
// the K/V ring write with slot tags, the windowed non-causal attention (32 heads, 8 K/V heads, 128), the top 16 and the selector walk.
// The order of the graph is upstream engine/src/core/dflash2.cpp record_context / record_kv / record_block (v0.2.22, lines 495-620)
// and llama.cpp 4c73444 src/models/dflash.cpp build_inject / build_layers (355-383, 447-547).
// Ours: (1) the matrices. Upstream df2_gemm refuses an input width that is not a multiple of 512 (dflash2.cu:1788); Inkling has
// 2304 and 6912. They run on the engine's k_ink_gemv_multi_bf16 (BF16 weights, F32 rows, exact F32 sums). (2) the Inkling inputs:
// the 4 runner taps (visits 5, 23, 41 and the final norm, in this order) concatenated; the target's embedding + embed_norm for
// the anchor and the 7 mask tokens (id 200056); the target's unembedding over 200058 ids. (3) the 16 x 16 score lattice a position
// (llama.cpp src/models/dflash2.cpp build_dflash2_selector 117-205; softcap 30 AFTER the correction) and the tree planner
// (ink_df2_tree.h, a port of batch46/df2_tree.py). The tree goes to the existing tree verify (InkTreeSpec).
// State: the ring holds committed positions only. A slot carries the tag (epoch << 32 | position); the attention skips a slot with
// another tag. reset() and a gap in the ingested positions start a new epoch, so the drafter never reads the K/V of another sequence.
// New kernels of this file: k_df2_cat_taps, k_df2_deplanar, k_df2_lattice.
// Round 6 (ink/df2w): the read ingest takes only the rows that a draft can read (the last kWindow rows below the prompt end).
// Round 7 (ink/df2r4, Neon rank 4a): INK_DF2_FAST_INGEST=1: a read chunk of the context runs on cuBLAS BF16 tensor-core GEMMs (256 rows a GEMM).
#pragma once

#include "ink_dspark.cuh"
#include "../ink_one_rows.hpp"
#include "ink_df2_st.h"
#include "ink_df2_tree.h"
#include "ink_df2_q.h"
#include "ink_df2gr.cuh"   // ink/df2gr (class A): draft_tree CUDA Graph + SMEM lattice + 1 packed D2H (INK_DF2GR=1)
#include "../../one/opt/one_async.hpp"   // one/gap-async: the guess, the ledger and the switch of the tail draft (STRATA_ONE_ASYNC; unset = no effect)
#include "ink_df2bftc.cuh"   // ink/df2bftc (class B): Tensor Core m16n8k16 BF16 hi+lo for DF2 BF16 GEMVs (INK_DF2BFTC=1)
#include "strata/kernels/dflash2.hpp"
#include "ink_df2gv.cuh"   // ink/df2gv (class A): the Q8_ROW / SF4 GEMVs without bank conflicts (INK_DF2GV=1)
#include "../../one/opt/one_tree_cost.hpp"   // one/gap-treecost: the cost line of a tree row by position (STRATA_ONE_TREE_COST; unset = no effect)
#include "ink_df2tc.cuh"   // ink/df2tc (class B): Tensor Core m16n8k16 BF16 hi+lo for SF4 / Q8_ROW (INK_DF2TC=1)
#include "ink_hc2tc.cuh"   // ink/hc2tc (class B): Tensor Core m16n8k16 BF16 S6_K head GEMV (INK_HC2TC=1..3)

namespace strata::ink {

constexpr int kDf2RingSlots = 2064;   // upstream Dflash2Drafter::kRing: the 2048 window + slack
constexpr int kDf2CtxRows = 16;       // context rows a launch (the MAX_M of k_ink_gemv_multi_bf16<16>)
constexpr int kDf2GemmRows = 256;     // ink/df2r4: rows a GEMM of the read ingest (upstream v0.2.23 ink_dflash2.cuh kCh)

// x[row][s * H + d] = tap s of row c0 + row (the tap slots are in target_layer_ids order)
__global__ void __launch_bounds__(256) k_df2_cat_taps(InkTapPtrs taps, int c0, float* __restrict__ out, int H) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int row = blockIdx.y;
    if (d >= H) return;
    for (int s = 0; s < taps.n; ++s) out[((size_t)row * taps.n + s) * H + d] = taps.p[s][(size_t)(c0 + row) * H + d];
}

// ink/df2r4: the same rows as BF16 (round to nearest even): the X of the fc GEMM
__global__ void __launch_bounds__(256) k_df2_cat_taps_bf16(InkTapPtrs taps, int c0, __nv_bfloat16* __restrict__ out, int H) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int row = blockIdx.y;
    if (d >= H) return;
    for (int s = 0; s < taps.n; ++s) out[((size_t)row * taps.n + s) * H + d] = __float2bfloat16_rn(taps.p[s][(size_t)(c0 + row) * H + d]);
}

// the planar 8-bit rows of upstream df2_attention (xq int8 [row][K], xd float [row][K / 32]) -> F32 rows
__global__ void __launch_bounds__(256) k_df2_deplanar(const int8_t* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ out, int K) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int row = blockIdx.y;
    if (i >= K) return;
    out[(size_t)row * K + i] = (float)xq[(size_t)row * K + i] * xd[(size_t)row * (K / 32) + (i >> 5)];
}

// The selector lattice of one drafted position p (block p): thread (i, j) = (predecessor i, candidate j):
// lat[p][i][j] = cap * tanh((unary[p][j] + sum_d A[pred_i][d] * g[p][d] * B[cand_j][d]) / cap). Position 0 has one predecessor, the
// anchor; its row is written to all 16 i. Codebooks: BF16 rows of `rank`.
__global__ void __launch_bounds__(256) k_df2_lattice(const float* __restrict__ g, const float* __restrict__ unary, const int32_t* __restrict__ tok,
                                                     const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb,
                                                     const int32_t* __restrict__ anchor_tok, float* __restrict__ lat, int rank, float cap) {
    const int p = blockIdx.x, i = threadIdx.x >> 4, j = threadIdx.x & 15;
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

// ink/df2sl: remap compact shortlist indices [0..V_sl-1] in d_toptok back to true vocab IDs [0..V-1]
__global__ void __launch_bounds__(128) k_df2_remap_toptok(int32_t* __restrict__ toptok, const int32_t* __restrict__ sl_ids, int n, int V_sl) {
    const int i = blockIdx.x * 128 + threadIdx.x;
    if (i < n) {
        const int32_t idx = toptok[i];
        toptok[i] = (idx >= 0 && idx < V_sl) ? sl_ids[idx] : 0;
    }
}

// ---- the two quantized forms of the mix file (ink_df2_q.h has the code tables; the self-test runs them on the host).
// Y [M][N] = X [M][K] x W^T, M <= 8, F32 activations and F32 sums. One warp a row, 8 rows a block; the activations of a tile of 576
// columns are staged in shared memory (the form of k_ink_gemv_multi_bf16). K is a multiple of 16.
__global__ void __launch_bounds__(256) k_df2_gemv_q8row(const uint8_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    constexpr int KT = 576;
    __shared__ float s_x[8][KT];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;
    const bool valid = row < N;
    const float sc = valid ? reinterpret_cast<const float*>(W)[row] : 0.0f;   // [N] F32 scales, then [N][K] int8
    const int8_t* w = reinterpret_cast<const int8_t*>(W + (size_t)N * 4) + (size_t)(valid ? row : 0) * K;
    float acc[8] = {};
    for (int k0 = 0; k0 < K; k0 += KT) {
        const int kl = min(KT, K - k0);
        for (int m = 0; m < M; ++m)
            for (int i = tid; i < kl; i += 256) s_x[m][i] = X[(size_t)m * K + k0 + i];
        __syncthreads();
        if (valid) {
            for (int c = lane; c * 16 < kl; c += 32) {
                float w16[16];
                for (int j = 0; j < 16; ++j) w16[j] = (float)w[k0 + c * 16 + j];
                for (int m = 0; m < M; ++m) {
                    float a = 0.0f;
                    for (int j = 0; j < 16; ++j) a = fmaf(w16[j], s_x[m][c * 16 + j], a);
                    acc[m] += a;
                }
            }
        }
        __syncthreads();
    }
    if (!valid) return;
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
        if (lane == 0) Y[(size_t)m * N + row] = v * sc;
    }
}

// SF4 card form: [16 bytes: F32 w_outer][N * K / 16 scale bytes (E4M3)][N * K / 2 code bytes (E2M1, the first value in the low nibble)].
__global__ void __launch_bounds__(256) k_df2_gemv_sf4(const uint8_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    constexpr int KT = 576;
    __shared__ float s_x[8][KT];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;
    const bool valid = row < N;
    const float wo = *reinterpret_cast<const float*>(W);
    const uint8_t* s = W + 16 + (size_t)(valid ? row : 0) * (size_t)(K / 16);
    const uint8_t* q = W + 16 + (size_t)N * (size_t)(K / 16) + (size_t)(valid ? row : 0) * (size_t)(K / 2);
    float acc[8] = {};
    for (int k0 = 0; k0 < K; k0 += KT) {
        const int kl = min(KT, K - k0);
        for (int m = 0; m < M; ++m)
            for (int i = tid; i < kl; i += 256) s_x[m][i] = X[(size_t)m * K + k0 + i];
        __syncthreads();
        if (valid) {
            for (int b = lane; b * 16 < kl; b += 32) {
                const int blk = (k0 >> 4) + b;
                const float bs = wo * ink_df2::q_e4m3(s[blk]);
                float w16[16];
                for (int j = 0; j < 8; ++j) {
                    const uint32_t cb = q[(size_t)blk * 8 + j];
                    w16[2 * j] = ink_df2::q_e2m1(cb & 15u) * bs;
                    w16[2 * j + 1] = ink_df2::q_e2m1(cb >> 4) * bs;
                }
                for (int m = 0; m < M; ++m) {
                    float a = 0.0f;
                    for (int j = 0; j < 16; ++j) a = fmaf(w16[j], s_x[m][b * 16 + j], a);
                    acc[m] += a;
                }
            }
        }
        __syncthreads();
    }
    if (!valid) return;
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
        if (lane == 0) Y[(size_t)m * N + row] = v;
    }
}

// ==== ink/df2gemv (INK_DF2_GEMV=1; class B): fast vectorized SF4 GEMV and fused Gate+Up+SwiGLU ============================
// 128 threads/CTA (8 rows/CTA, 16 lanes/row). Tile KT = 256 (exact divisor of K = 2304 and K = 6912 -> zero warp tail waste).
// Stages X[0..M-1, k0..k0+255] into 4 KB FP16 __half2 shared memory; 64-bit uint2 coalesced code loads; hardware e4m3_to_f32;
// sf4_decode16_h2_pd + dot16_h2_2acc (proven on target MoE SF4 in v11) with FP32 accumulation per block.
__device__ __forceinline__ float df2_sf4_e4m3_pos(uint8_t c) {
    return e4m3_to_f32(c & 0x7Fu);
}

template <int MAX_M>
__global__ void __launch_bounds__(128) k_df2_sf4_gemv(
    const uint8_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    __shared__ alignas(16) __half2 s_x[MAX_M][128];
    const int tid = threadIdx.x, sub = tid >> 4, lg = tid & 15;
    const int row = blockIdx.x * 8 + sub;
    const bool valid = row < N;
    const float wo = *reinterpret_cast<const float*>(W);
    const uint8_t* s = W + 16 + (size_t)(valid ? row : 0) * (size_t)(K >> 4);
    const uint8_t* q = W + 16 + (size_t)N * (size_t)(K >> 4) + (size_t)(valid ? row : 0) * (size_t)(K >> 1);
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 256) {
        for (int m = 0; m < M; ++m) {
            const float2 f = reinterpret_cast<const float2*>(X + (size_t)m * K + k0)[tid];
            s_x[m][tid] = __floats2half2_rn(fminf(fmaxf(f.x, -65504.0f), 65504.0f),
                                            fminf(fmaxf(f.y, -65504.0f), 65504.0f));
        }
        __syncthreads();
        if (valid) {
            const int blk = (k0 >> 4) + lg;
            const float bs = wo * df2_sf4_e4m3_pos(__ldg(s + blk));
            const uint2 cb = __ldg(reinterpret_cast<const uint2*>(q + (size_t)blk * 8));
            __half2 w[8];
            sf4_decode16_h2_pd(cb.x, cb.y, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) acc[m] = fmaf(bs, dot16_h2_2acc(w, &s_x[m][lg * 8]), acc[m]);
            }
        }
        if (k0 + 256 < K) __syncthreads();
    }
    if (!valid) return;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
            if (lg == 0) Y[(size_t)m * N + row] = v;
        }
    }
}

// Fused Gate + Up + SwiGLU SF4 kernel: stages X once, computes gate[m,row] and up[m,row] in registers, writes silu(g)*u.
template <int MAX_M>
__global__ void __launch_bounds__(128) k_df2_sf4_gu_swiglu(
    const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
    const float* __restrict__ X, float* __restrict__ Out, int M, int N, int K) {
    __shared__ alignas(16) __half2 s_x[MAX_M][128];
    const int tid = threadIdx.x, sub = tid >> 4, lg = tid & 15;
    const int row = blockIdx.x * 8 + sub;
    const bool valid = row < N;
    const float wog = *reinterpret_cast<const float*>(Wg);
    const float wou = *reinterpret_cast<const float*>(Wu);
    const size_t s_row = (size_t)(K >> 4), q_row = (size_t)(K >> 1);
    const uint8_t* sg = Wg + 16 + (size_t)(valid ? row : 0) * s_row;
    const uint8_t* qg = Wg + 16 + (size_t)N * s_row + (size_t)(valid ? row : 0) * q_row;
    const uint8_t* su = Wu + 16 + (size_t)(valid ? row : 0) * s_row;
    const uint8_t* qu = Wu + 16 + (size_t)N * s_row + (size_t)(valid ? row : 0) * q_row;
    float ag[MAX_M], au[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }
    for (int k0 = 0; k0 < K; k0 += 256) {
        for (int m = 0; m < M; ++m) {
            const float2 f = reinterpret_cast<const float2*>(X + (size_t)m * K + k0)[tid];
            s_x[m][tid] = __floats2half2_rn(fminf(fmaxf(f.x, -65504.0f), 65504.0f),
                                            fminf(fmaxf(f.y, -65504.0f), 65504.0f));
        }
        __syncthreads();
        if (valid) {
            const int blk = (k0 >> 4) + lg;
            const float bsg = wog * df2_sf4_e4m3_pos(__ldg(sg + blk));
            const uint2 cg = __ldg(reinterpret_cast<const uint2*>(qg + (size_t)blk * 8));
            __half2 wg[8];
            sf4_decode16_h2_pd(cg.x, cg.y, wg);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) ag[m] = fmaf(bsg, dot16_h2_2acc(wg, &s_x[m][lg * 8]), ag[m]);
            }
            const float bsu = wou * df2_sf4_e4m3_pos(__ldg(su + blk));
            const uint2 cu = __ldg(reinterpret_cast<const uint2*>(qu + (size_t)blk * 8));
            __half2 wu[8];
            sf4_decode16_h2_pd(cu.x, cu.y, wu);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) au[m] = fmaf(bsu, dot16_h2_2acc(wu, &s_x[m][lg * 8]), au[m]);
            }
        }
        if (k0 + 256 < K) __syncthreads();
    }
    if (!valid) return;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float gv = ag[m], uv = au[m];
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) {
                gv += __shfl_xor_sync(0xFFFFFFFFu, gv, o);
                uv += __shfl_xor_sync(0xFFFFFFFFu, uv, o);
            }
            if (lg == 0) Out[(size_t)m * N + row] = (gv / (1.0f + __expf(-gv))) * uv;
        }
    }
}

struct InkDF2 {
    InkCudaRunner& r;
    InkCudaModel& m;
    bool ready = false;

    // ---- weights (one card block; the forms of ink_df2_st.h)
    uint8_t* d_w = nullptr;
    size_t w_bytes = 0;
    struct Layer {
        const uint8_t *akp = nullptr, *mkp = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *g = nullptr, *u = nullptr, *dn = nullptr;
        const float *base_a = nullptr, *base_m = nullptr, *in_ln = nullptr, *post_ln = nullptr, *qn = nullptr, *kn = nullptr;
    } L[ink_df2::kLayers];
    const uint8_t *w_fc = nullptr, *w_hsel = nullptr;
    const uint16_t *w_pred = nullptr, *w_succ = nullptr;
    const float *w_hidden_norm = nullptr, *w_norm = nullptr;
    int fmt_qo = ink_df2::kFmtBF16;   // the form of q_proj / o_proj: BF16 (the original) or Q8_ROW (the mix file)
    int fmt_ff = ink_df2::kFmtBF16;   // the form of gate / up / down: BF16 or SF4
    void* h_cb[2] = {};               // the two codebooks in mapped host memory (INK_DF2_CB_HOST=1), else on the card
    std::vector<int64_t> ck_tags;     // the tags of a checkpoint restore, alive until the caller's sync
    long long n_ck_save = 0, n_ck_restore = 0, n_ck_miss = 0;

    // ---- state
    float* kring[ink_df2::kLayers] = {};
    float* vring[ink_df2::kLayers] = {};
    int64_t* d_tag = nullptr;      // [kDf2RingSlots]
    int32_t* d_epoch = nullptr;    // [1]
    int32_t* h_epoch = nullptr;    // pinned [1]
    int epoch = 1;
    int hi = 0;                    // the next position that an ingest must bring (the ring holds the live sequence below it)
    int epoch_lo = 0;              // the first position of this epoch
    int epoch_writes = 0;          // ink/df2ms: rows written into the ring in this epoch
    int read_end = -1;             // ink/df2w: the prompt end of the read of this slot (the serve gives it; -1 = not known: each row goes in)
    struct RingSlot {              // ink/msf: one resident FP32 DF2 context ring per forest slot
        float* kring[ink_df2::kLayers] = {};
        float* vring[ink_df2::kLayers] = {};
        int64_t* d_tag = nullptr;
        int32_t* d_epoch = nullptr;
        int32_t* h_epoch = nullptr;
        int epoch = 1, hi = 0, epoch_lo = 0, read_end = -1;
        bool lent = false;           // U-B3a-4 fix: the K/V arrays are lent (freed) while the slot is idle
    };
    std::vector<RingSlot> rings_;   // ink/msf: empty unless init_extra_rings(K > 1) ran
    int cur_ring_ = 0;              // ink/msf: index of ring currently aliased into kring/vring/hi/epoch
    long long n_win_skip = 0;      // ink/df2w: read rows with no ingest (below read_end - kWindow)
    // ink/df2sl (INK_DF2_SL=n): static base + request-dynamic token shortlist (null when off)
    int sl_base_n = 0, sl_cap = 0, sl_uploaded = 0;
    std::vector<uint8_t> sl_in;
    std::vector<int32_t> sl_ids;
    int32_t* d_sl_ids = nullptr;
    // ink/df2r4 (INK_DF2_FAST_INGEST=1): the GEMM rows of the read ingest (null when the switch is off: the GEMM loop does not run)
    __nv_bfloat16 *d_xb = nullptr, *d_cb = nullptr;   // [256][4 x hidden] the taps, [256][hidden] the normed fc rows
    float *d_fcy_g = nullptr, *d_kc_g = nullptr, *d_vc_g = nullptr, *d_rt_g = nullptr;
    int32_t* d_pos_g = nullptr;
    long long n_gemm_rows = 0, n_gemm_calls = 0;
    InkQ8_1_G64* d_xq_df2 = nullptr;   // ink/df2gemv: [kBlock * (kQDim / 64)] (40 KB when INK_DF2_GEMV=1; null when off)

    // ---- work buffers
    double* d_rope_inv = nullptr;
    int32_t *d_pos_ctx = nullptr, *d_pos_blk = nullptr, *d_meta = nullptr;   // d_meta: [0] the anchor position, [1] the anchor token, [2..9] the block tokens
    int32_t* h_meta = nullptr;                                               // pinned [16]
    float *d_rt_ctx = nullptr, *d_rt_blk = nullptr;
    float *d_x9 = nullptr, *d_fcy = nullptr, *d_c = nullptr, *d_kc = nullptr, *d_vc = nullptr;
    float *d_h = nullptr, *d_xn = nullptr, *d_a = nullptr, *d_dyn = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_qn = nullptr, *d_kb = nullptr;
    float *d_part = nullptr, *d_xd = nullptr, *d_att = nullptr, *d_o = nullptr, *d_g = nullptr, *d_u = nullptr, *d_act = nullptr, *d_y = nullptr;
    int8_t* d_xq = nullptr;
    float *d_logits = nullptr, *d_topval = nullptr, *d_hsel = nullptr, *d_out_prob = nullptr, *d_lat = nullptr;
    uint32_t* d_topscratch = nullptr;
    int32_t *d_toptok = nullptr, *d_out_tok = nullptr;
    // pinned host results: [0..111] the candidates, then the chain tokens
    int32_t* h_tok = nullptr;     // pinned [7 * 16 + 8]
    float* h_val = nullptr;       // pinned [7 * 16 (unary) + 7 * 256 (lattice) + 8 (chain prob)]
    float* h_rows = nullptr;      // pinned [8 * hidden] (the dump)
    ink_df2gr::Df2grState df2gr{};   // ink/df2gr (class A): captured draft_tree graph + 7616 B packed D2H
    // ink/msf2: batched K-session draft scratch (allocated only when INK_MSF2=1 & INK_MSF2_BATCH_DRAFT=1; ~2.9 MiB for K=2)
    int b_max_k_ = 0;
    int32_t *d_b_pos = nullptr, *d_b_meta = nullptr, *h_b_meta = nullptr;
    float *d_b_rt = nullptr, *d_b_h = nullptr, *d_b_xn = nullptr, *d_b_a = nullptr, *d_b_dyn = nullptr;
    float *d_b_q = nullptr, *d_b_k = nullptr, *d_b_v = nullptr, *d_b_qn = nullptr, *d_b_kb = nullptr;
    float *d_b_att = nullptr, *d_b_o = nullptr, *d_b_g = nullptr, *d_b_u = nullptr, *d_b_act = nullptr, *d_b_y = nullptr;
    float *d_b_head_in = nullptr;
    int32_t* h_b_tok = nullptr;
    float* h_b_val = nullptr;
    double last_exp_emit_slot_[64] = {};   // ink/adl3: free expected-accept sum(t.joint) per slot
    double last_exp_emit(int slot) const { return (slot >= 0 && slot < 64) ? last_exp_emit_slot_[slot] : 0.0; }   // slot = card ring
    double last_exp_emit_cur() const { return last_exp_emit(cur_ring_); }   // ink/adl3: the ring of the last solo draft_tree()
    static size_t batch_scratch_bytes(int max_k) {
        if (max_k < 2) return 0;
        const size_t mb = (size_t)max_k * ink_df2::kBlock;
        return mb * ((size_t)5 * ink_df2::kHid + (size_t)3 * ink_df2::kQDim + (size_t)3 * ink_df2::kKVDim +
                     (size_t)3 * ink_df2::kFF + ink_df2::kDyn + 128 + 4) * sizeof(float)
             + (size_t)16 * ink_df2::kHid * sizeof(float) + (size_t)max_k * 16 * sizeof(int32_t);
    }

    // ---- counters and the records
    long long n_steps = 0, n_fallback = 0, n_short = 0, n_emit_sum = 0, n_sel_ne = 0, n_ingest_rows = 0, n_epochs = 0;
    long long m_hist[ink_df2::kTreeMax + 1] = {};
    double ms_draft = 0.0, ms_ingest = 0.0;
    int V = 0;
    std::FILE* dump_fp = nullptr;
    int dump_left = 0;
    int room_slabs = 0;            // the caller: E2 slabs that went off the card to make room for this drafter
    long long room_bytes = 0;      // the caller: their bytes

    explicit InkDF2(InkCudaRunner& runner) : r(runner), m(runner.m) {}

    static size_t ring_bytes() { return (size_t)ink_df2::kLayers * 2 * kDf2RingSlots * ink_df2::kKVDim * sizeof(float); }
    static size_t gemm_bytes() {   // ink/df2r4: the GEMM rows: taps BF16, fc F32, normed BF16, K and V F32, positions, rope table
        return (size_t)kDf2GemmRows * ((size_t)ink_df2::kTaps * ink_df2::kHid * 2 + (size_t)ink_df2::kHid * 6 + (size_t)ink_df2::kKVDim * 8 + 4 + 2 * 64 * 4);
    }
    static size_t work_bytes() { return (size_t)7 * ink_df2::kVocab * sizeof(float) + ink_one_rows::df2_work_pad_bytes() + (ink_trace::df2_fast_ingest() ? gemm_bytes() : 0); }   // ink/df2r4: + the GEMM rows
    // The card bytes that the drafter takes (weights + rings + buffers), from the file header only. 0 = the file does not open
    // or is not the drafter. The backend adds it to the load reserve, so the expert plan leaves this room.
    static size_t card_need(const std::string& path) {
        ink_df2::StFile f;
        ink_df2::Df2Plan pl;
        std::string err;
        if (path.empty() || !ink_df2::st_open(path, f, err) || !ink_df2::df2_plan(f, pl, err)) return 0;
        size_t at = 0;
        for (const auto& e : pl.e)
            if (!(e.kind == ink_df2::K_CODEBOOK && ink_trace::df2_cbhost())) at += ((size_t)e.card_bytes + 255) & ~(size_t)255;
        return at + ring_bytes() + work_bytes();
    }

    void refuse(const std::string& why) {
        std::fprintf(stderr, "[ink-df2] refused: %s; DSpark stays\n", why.c_str());
        ink_trace::df2_rec("REFUSED", ink_trace::df2_file().c_str(), 0, 0ull, 0, why.c_str());
        free_all();
    }

    bool init(const std::string& path) {
        using namespace ink_df2;
        if (path.empty()) { refuse("INK_DF2_FILE is not set"); return false; }
        if (m.ls_active) { refuse("the layer split is active"); return false; }
        if (r.n_taps != kTaps || r.tap_visits.size() != 4 || r.tap_visits[0] != 5 || r.tap_visits[1] != 23 || r.tap_visits[2] != 41 || r.tap_visits[3] != 48) {
            refuse("the tap list of the engine is not 5,23,41,48 (" + r.ink_taps_text() + ")");
            return false;
        }
        V = m.man.c.vocab_unpadded;
        if (V != kVocab || kInkHidden != kHid) { refuse("the target is not Inkling 2 Mini (vocab or hidden size)"); return false; }
        StFile f;
        Df2Plan pl;
        std::string err;
        if (!st_open(path, f, err) || !df2_plan(f, pl, err)) { refuse(err); return false; }
        size_t at = 0;
        std::vector<size_t> off(pl.e.size());
        for (size_t i = 0; i < pl.e.size(); ++i) {
            if (pl.e[i].kind == K_ATTN_Q8) fmt_qo = pl.e[i].fmt;
            if (pl.e[i].kind == K_FF_SF4) fmt_ff = pl.e[i].fmt;
            off[i] = at;
            if (pl.e[i].kind == K_CODEBOOK && ink_trace::df2_cbhost()) continue;   // in mapped host memory: no card bytes
            at += ((size_t)pl.e[i].card_bytes + 255) & ~(size_t)255;
        }
        const size_t ring_b = ring_bytes(), work_b = work_bytes();
        size_t vf = 0, vt = 0;
        if (ink_cuda_mem_info(&vf, &vt) != cudaSuccess) { (void)cudaGetLastError(); vf = 0; }
        const size_t headroom = ink_one_rows::df2_init_headroom_bytes();
        if (vf < at + ring_b + work_b + headroom) {
            refuse("card memory: room_slabs=" + std::to_string(room_slabs) + ", " + std::to_string(vf >> 20) + " MiB free, " + std::to_string((at + ring_b + work_b + headroom) >> 20) + " MiB necessary");
            return false;
        }
        w_bytes = at;
        d_w = dalloc<uint8_t>(w_bytes);
        std::vector<uint8_t> buf;
        const uint8_t* cb_dev[2] = {nullptr, nullptr};
        int n_cb = 0;
        for (size_t i = 0; i < pl.e.size(); ++i) {
            if (!df2_load(f, pl, pl.e[i], buf, err)) { refuse(err); return false; }
            if (pl.e[i].kind == K_CODEBOOK && ink_trace::df2_cbhost() && n_cb < 2) {
                // The selector reads 7 x 32 rows of the 400116 a draft. The rows stay in pinned host memory that the card reads
                // (cudaHostAllocMapped, the form of the host KV rows: ink_runner.cuh:2695-2701); 205 MiB of card memory stay free.
                void* hp = nullptr;
                void* dp = nullptr;
                if (cudaHostAlloc(&hp, buf.size(), cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess || dp == nullptr) {
                    (void)cudaGetLastError();
                    if (hp) cudaFreeHost(hp);
                    refuse("no mapped host memory for a codebook (set INK_DF2_CB_HOST=0 for the card form)");
                    return false;
                }
                std::memcpy(hp, buf.data(), buf.size());
                h_cb[n_cb] = hp;
                cb_dev[n_cb] = static_cast<const uint8_t*>(dp);
                ++n_cb;
                continue;
            }
            INK_CK(cudaMemcpy(d_w + off[i], buf.data(), buf.size(), cudaMemcpyHostToDevice));
        }
        auto wp = [&](const std::string& n) -> const uint8_t* {
            int cb = 0;
            for (size_t i = 0; i < pl.e.size(); ++i) {
                const bool host = pl.e[i].kind == K_CODEBOOK && ink_trace::df2_cbhost();
                if (pl.e[i].name == n) return host ? cb_dev[cb] : d_w + off[i];
                cb += host ? 1 : 0;
            }
            return nullptr;
        };
        auto fp = [&](const std::string& n) { return reinterpret_cast<const float*>(wp(n)); };
        w_fc = wp("fc.weight");
        w_hsel = wp("candidate_selector.hidden_projection.weight");
        w_pred = reinterpret_cast<const uint16_t*>(wp("candidate_selector.predecessor_codebook"));
        w_succ = reinterpret_cast<const uint16_t*>(wp("candidate_selector.successor_codebook"));
        w_hidden_norm = fp("hidden_norm.weight");
        w_norm = fp("norm.weight");
        for (int l = 0; l < kLayers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            L[l].akp = wp(p + "attention_conv.kernel_projection.weight");
            L[l].mkp = wp(p + "mlp_conv.kernel_projection.weight");
            L[l].q = wp(p + "self_attn.q_proj.weight");
            L[l].k = wp(p + "self_attn.k_proj.weight");
            L[l].v = wp(p + "self_attn.v_proj.weight");
            L[l].o = wp(p + "self_attn.o_proj.weight");
            L[l].g = wp(p + "mlp.gate_proj.weight");
            L[l].u = wp(p + "mlp.up_proj.weight");
            L[l].dn = wp(p + "mlp.down_proj.weight");
            L[l].base_a = fp(p + "attention_conv.base_kernel");
            L[l].base_m = fp(p + "mlp_conv.base_kernel");
            L[l].in_ln = fp(p + "input_layernorm.weight");
            L[l].post_ln = fp(p + "post_attention_layernorm.weight");
            L[l].qn = fp(p + "self_attn.q_norm.weight");
            L[l].kn = fp(p + "self_attn.k_norm.weight");
        }
        for (int l = 0; l < kLayers; ++l) {
            kring[l] = dalloc<float>((size_t)kDf2RingSlots * kKVDim);
            vring[l] = dalloc<float>((size_t)kDf2RingSlots * kKVDim);
        }
        d_tag = dalloc<int64_t>(kDf2RingSlots);
        INK_CK(cudaMemset(d_tag, 0xff, (size_t)kDf2RingSlots * sizeof(int64_t)));   // -1: no row
        d_epoch = dalloc<int32_t>(1);
        h_epoch = halloc_pinned<int32_t>(1);
        d_rope_inv = dalloc<double>(64);
        d_pos_ctx = dalloc<int32_t>(kDf2CtxRows);
        d_pos_blk = dalloc<int32_t>(kBlock);
        d_meta = dalloc<int32_t>(16);
        h_meta = halloc_pinned<int32_t>(16);
        d_rt_ctx = dalloc<float>((size_t)kDf2CtxRows * 2 * 64);
        d_rt_blk = dalloc<float>((size_t)kBlock * 2 * 64);
        d_x9 = dalloc<float>((size_t)kDf2CtxRows * kTaps * kHid);
        d_fcy = dalloc<float>((size_t)kDf2CtxRows * kHid);
        d_c = dalloc<float>((size_t)kDf2CtxRows * kHid);
        d_kc = dalloc<float>((size_t)kDf2CtxRows * kKVDim);
        d_vc = dalloc<float>((size_t)kDf2CtxRows * kKVDim);
        d_h = dalloc<float>((size_t)kBlock * kHid);
        d_xn = dalloc<float>((size_t)kBlock * kHid);
        d_a = dalloc<float>((size_t)kBlock * kHid);
        d_dyn = dalloc<float>((size_t)kBlock * kDyn);
        d_q = dalloc<float>((size_t)kBlock * kQDim);
        d_k = dalloc<float>((size_t)kBlock * kKVDim);
        d_v = dalloc<float>((size_t)kBlock * kKVDim);
        d_qn = dalloc<float>((size_t)kBlock * kQDim);
        d_kb = dalloc<float>((size_t)kBlock * kKVDim);
        d_part = dalloc<float>((size_t)strata::kernels::kDf2MaxChunks * strata::kernels::kDf2Kv * 32 * 130);
        d_xq = dalloc<int8_t>((size_t)kBlock * kQDim);
        d_xd = dalloc<float>((size_t)kBlock * (kQDim / 32));
        d_att = dalloc<float>((size_t)kBlock * kQDim);
        d_o = dalloc<float>((size_t)kBlock * kHid);
        d_g = dalloc<float>((size_t)kBlock * kFF);
        d_u = dalloc<float>((size_t)kBlock * kFF);
        d_act = dalloc<float>((size_t)kBlock * kFF);
        d_y = dalloc<float>((size_t)kBlock * kHid);
        d_logits = dalloc<float>((size_t)7 * V);
        d_topscratch = dalloc<uint32_t>((size_t)7 * strata::kernels::kDf2TopBlocks * strata::kernels::kDf2TopK * 2);
        d_topval = dalloc<float>(7 * kTopK);
        d_toptok = dalloc<int32_t>(7 * kTopK);
        d_hsel = dalloc<float>((size_t)7 * kRank);
        d_out_tok = dalloc<int32_t>(8);
        d_out_prob = dalloc<float>(8);
        d_lat = dalloc<float>(7 * kTopK * kTopK);
        h_tok = halloc_pinned<int32_t>(7 * kTopK + 8);
        h_val = halloc_pinned<float>(7 * kTopK + 7 * kTopK * kTopK + 8);
        h_rows = halloc_pinned<float>((size_t)kBlock * kHid);
        if (ink_trace::df2_fast_ingest()) {   // ink/df2r4: the GEMM rows (gemm_bytes)
            d_xb = dalloc<__nv_bfloat16>((size_t)kDf2GemmRows * kTaps * kHid);
            d_cb = dalloc<__nv_bfloat16>((size_t)kDf2GemmRows * kHid);
            d_fcy_g = dalloc<float>((size_t)kDf2GemmRows * kHid);
            d_kc_g = dalloc<float>((size_t)kDf2GemmRows * kKVDim);
            d_vc_g = dalloc<float>((size_t)kDf2GemmRows * kKVDim);
            d_rt_g = dalloc<float>((size_t)kDf2GemmRows * 2 * 64);
            d_pos_g = dalloc<int32_t>(kDf2GemmRows);
        }
        if (ink_trace::df2_gemv()) d_xq_df2 = dalloc<InkQ8_1_G64>((size_t)kBlock * (kQDim / 64));   // ink/df2gemv: 40 KB
        (void)cudaGetLastError();
        strata::kernels::df2_rope_inv(kRopeTheta, d_rope_inv, r.st);
        *h_epoch = epoch;
        INK_CK(cudaMemcpyAsync(d_epoch, h_epoch, 4, cudaMemcpyHostToDevice, r.st));
        INK_CK(cudaStreamSynchronize(r.st));
        if (!ink_trace::df2_dump().empty()) {
            const std::string dp = ink_trace::df2_dump() + "/df2dump.bin";
            dump_fp = std::fopen(dp.c_str(), "wb");
            if (dump_fp) { std::fwrite("INKDF2D1", 1, 8, dump_fp); dump_left = ink_trace::df2_dump_n(); }
            else std::fprintf(stderr, "[ink-df2] cannot open %s: no dump\n", dp.c_str());
        }
        sl_init();   // ink/df2sl: no-op unless INK_DF2_SL > 0
        ready = true;
        size_t vf1 = 0, vt1 = 0;
        if (ink_cuda_mem_info(&vf1, &vt1) != cudaSuccess) { (void)cudaGetLastError(); vf1 = 0; }
        const std::string form = std::string(pl.mix ? "mix" : "bf16") + (ink_trace::df2_cbhost() ? "+cbhost" : "") + (ink_trace::df2_win() ? "+win" : "") + (ink_trace::df2_fast_ingest() ? "+gemm" : "") + (ink_trace::df2_no_dspark() ? "+nods" : "") + (ink_trace::df2_gemv() ? "+df2gemv" : "");   // ink/df2w: +win; ink/df2r4: +gemm +nods; ink/df2gemv
        const std::string room = "form=" + form + " room_slabs=" + std::to_string(room_slabs) + " room_mib=" + std::to_string(room_bytes >> 20) + " free_before_mib=" + std::to_string(vf >> 20) +
                                 " free_after_mib=" + std::to_string(vf1 >> 20);
        ink_trace::df2_rec("SW", path.c_str(), (int)pl.e.size(), (unsigned long long)(w_bytes + ring_b), ink_trace::df2_tree() ? 1 : 0, room.c_str());
        return true;
    }

    // Y_i [M][N_i] = X [M][K] x W_i^T for up to 5 BF16 matrices that share the input (the engine's exact F32 kernel)
    void gemv(std::initializer_list<const uint8_t*> ws, std::initializer_list<float*> ys, std::initializer_list<int> ns, const float* X, int M, int K) {
        InkMultiProj mp{};
        int c = 0, cum = 0;
        auto y = ys.begin();
        auto n = ns.begin();
        for (const uint8_t* w : ws) {
            mp.W[c] = w; mp.Y[c] = *y++; mp.N[c] = *n; mp.cumN[c] = cum;
            cum += *n++;
            ++c;
        }
        mp.cumN[c] = cum;
        mp.count = c;
        if (ink_trace::df2bftc() && ink_df2bftc::gemv(mp, X, M, K, m.sm_cc, r.st)) return;   // ink/df2bftc (class B); false: v13 path below
        if (ink_trace::df2_gemv() && m.sm_cc >= 80 && M >= 2 && M <= 16 && (K & 31) == 0 && ink_dntc_bf16(mp, X, M, K, r.st)) {   // ink/df2gemv
            ink_trace::df2_gemv_ran("bf16_dntc", M, cum, K);
            return;
        }
        const int grid = (cum + 7) / 8;
        if (M <= 8) k_ink_gemv_multi_bf16<8, false><<<grid, 128, 0, r.st>>>(mp, X, M, K);
        else        k_ink_gemv_multi_bf16<16, false><<<grid, 128, 0, r.st>>>(mp, X, M, K);
    }

    // ink/df2r4: Y [M][N] F32 = X [M][K] BF16 x W [N][K]^T BF16 on the tensor cores (upstream v0.2.23 ink_dflash2.cuh gemm_bf16, lines 577-581)
    void gemm_bf16(const uint8_t* W, const __nv_bfloat16* X, float* Y, int M, int N, int K) {
        const float a = 1.0f, b = 0.0f;
        INK_CUBLAS_CK(cublasGemmEx(r.cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &a, W, CUDA_R_16BF, K, X, CUDA_R_16BF, K, &b, Y, CUDA_R_32F, N,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // ink/df2gemv (INK_DF2_GEMV=1, class B): the fast Q8OCC (Q8_ROW) and H2-PD SF4 paths. true: done; false: the lines of lin() below
    bool df2gemv_lin(const uint8_t* w, int fmt, float* y, int N, const float* X, int M, int K) {
        if (fmt == ink_df2::kFmtQ8Row) {
            if (d_xq_df2 != nullptr && M >= 2 && M <= ink_df2::kBlock && (K & 63) == 0 && K <= ink_df2::kQDim && (m.sm_cc == 61 || m.sm_cc >= 75)) {   // ink/df2gemv: reuse Q8OCC
                const int nblk = M * (K >> 6);
                k_ink_quant_q8_1<<<(nblk + 7) / 8, 256, 0, r.st>>>(X, d_xq_df2, M, K);
                InkMultiProj mp{}; mp.W[0] = w; mp.Y[0] = y; mp.N[0] = N; mp.cumN[0] = 0; mp.cumN[1] = N; mp.count = 1;
                if (ink_q8occ_q8row(mp, d_xq_df2, M, K, r.st)) { ink_trace::df2_gemv_ran("q8_occ", M, N, K); return true; }
            }
            return false;
        }
        if (fmt == ink_df2::kFmtSF4 && M >= 1 && M <= ink_df2::kBlock && (K & 255) == 0 && (((size_t)N * (size_t)(K >> 4)) & 7u) == 0u) {   // ink/df2gemv: fast H2-PD SF4
            k_df2_sf4_gemv<ink_df2::kBlock><<<(N + 7) / 8, 128, 0, r.st>>>(w, X, y, M, N, K);
            ink_trace::df2_gemv_ran("sf4_fast", M, N, K);
            return true;
        }
        return false;
    }

    // Y [M][N] = X [M][K] x W^T for one matrix in the form `fmt` (M <= 8 for the quantized forms)
    void lin(const uint8_t* w, int fmt, float* y, int N, const float* X, int M, int K) {
        if (ink_trace::df2_gemv() && df2gemv_lin(w, fmt, y, N, X, M, K)) return;   // ink/df2gemv (class B); false: the p1 lines below
        if (ink_trace::df2tc() && ink_df2tc::lin(w, fmt, y, N, X, M, K, m.sm_cc, r.st)) return;   // ink/df2tc (class B); false: v13 path below
        if (ink_trace::df2gv() && ink_df2gv::lin(w, fmt, y, N, X, M, K, r.st)) return;   // ink/df2gv (class A); false: the parent below
        if (fmt == ink_df2::kFmtQ8Row) k_df2_gemv_q8row<<<(N + 7) / 8, 256, 0, r.st>>>(w, X, y, M, N, K);
        else if (fmt == ink_df2::kFmtSF4) k_df2_gemv_sf4<<<(N + 7) / 8, 256, 0, r.st>>>(w, X, y, M, N, K);
        else gemv({w}, {y}, {N}, X, M, K);
    }

    void new_epoch(int p0) {
        ++epoch;
        ++n_epochs;
        epoch_lo = p0;
        epoch_writes = 0;   // ink/df2ms
        *h_epoch = epoch;
        INK_CK(cudaMemcpyAsync(d_epoch, h_epoch, 4, cudaMemcpyHostToDevice, r.st));
        INK_CK(cudaStreamSynchronize(r.st));   // h_epoch is one pinned word: the copy ends before the next change
    }

    // ---- ink/df2sl: static base + dynamic prompt/output token shortlist
    void sl_init() {
        const int want = ink_trace::df2_sl();
        if (want <= 0 || want >= V) return;
        const int base = std::max(ink_df2::kTopK, std::min(want, V));
        sl_cap = std::min(V, base + static_cast<int>(ink_one_rows::rowi("pair.df2.shortlist_extra_tok")));
        sl_in.assign((size_t)V, 0);
        sl_ids.clear();
        sl_ids.reserve((size_t)sl_cap);
        const char* src = "prefix";
        const std::string& sf = ink_trace::df2_sl_file();
        if (!sf.empty()) {
            if (std::FILE* fp = std::fopen(sf.c_str(), "r")) {
                src = "file";
                long long id = -1;
                while ((int)sl_ids.size() < base && std::fscanf(fp, "%lld", &id) == 1) {
                    if (id >= 0 && id < V && !sl_in[(size_t)id]) { sl_in[(size_t)id] = 1; sl_ids.push_back((int32_t)id); }
                }
                std::fclose(fp);
            }
        }
        for (int32_t id = 0; (int)sl_ids.size() < base && id < V; ++id) {
            if (!sl_in[(size_t)id]) { sl_in[(size_t)id] = 1; sl_ids.push_back(id); }
        }
        sl_base_n = (int)sl_ids.size();
        d_sl_ids = dalloc<int32_t>((size_t)sl_cap);
        INK_CK(cudaMemcpy(d_sl_ids, sl_ids.data(), (size_t)sl_base_n * sizeof(int32_t), cudaMemcpyHostToDevice));
        sl_uploaded = sl_base_n;
        ink_trace::df2_sl_rec("SW", sl_base_n, 0, sl_cap, V, src);
    }
    void sl_reset() {
        if (!d_sl_ids) return;
        for (int i = sl_base_n; i < (int)sl_ids.size(); ++i) sl_in[(size_t)sl_ids[(size_t)i]] = 0;
        sl_ids.resize((size_t)sl_base_n);
        sl_uploaded = sl_base_n;
    }
    void sl_add_tokens(const int32_t* toks, int n) {
        if (!d_sl_ids || !toks || n <= 0) return;
        for (int i = 0; i < n && (int)sl_ids.size() < sl_cap; ++i) {
            const int32_t id = toks[i];
            if (id >= 0 && id < V && !sl_in[(size_t)id]) { sl_in[(size_t)id] = 1; sl_ids.push_back(id); }
        }
    }
    void sl_sync() {
        const int cur = (int)sl_ids.size();
        if (!d_sl_ids || cur <= sl_uploaded) return;
        INK_CK(cudaMemcpyAsync(d_sl_ids + sl_uploaded, sl_ids.data() + sl_uploaded,
                               (size_t)(cur - sl_uploaded) * sizeof(int32_t), cudaMemcpyHostToDevice, r.st));
        sl_uploaded = cur;
    }

    void reset() {   // the ring belongs to no sequence (a checkpoint restore, a drafter-slot move)
        if (!ready) return;
        new_epoch(0);
        hi = -1;
        read_end = -1;   // ink/df2w
        sl_reset();      // ink/df2sl: drop prior session's dynamic tokens
    }
    // ink/msf: allocate K - 1 extra resident rings on the card (slot 0 aliases the base ring)
    bool init_extra_rings(int n_slots) {
        if (!ready || n_slots <= 1) return true;
        rings_.assign((size_t)n_slots, RingSlot{});
        RingSlot& r0 = rings_[0];
        for (int l = 0; l < ink_df2::kLayers; ++l) { r0.kring[l] = kring[l]; r0.vring[l] = vring[l]; }
        r0.d_tag = d_tag; r0.d_epoch = d_epoch; r0.h_epoch = h_epoch;
        r0.epoch = epoch; r0.hi = hi; r0.epoch_lo = epoch_lo; r0.read_end = read_end;
        cur_ring_ = 0;
        for (int s = 1; s < n_slots; ++s) {
            RingSlot& rs = rings_[(size_t)s];
            for (int l = 0; l < ink_df2::kLayers; ++l) {
                rs.kring[l] = dalloc<float>((size_t)kDf2RingSlots * ink_df2::kKVDim);
                rs.vring[l] = dalloc<float>((size_t)kDf2RingSlots * ink_df2::kKVDim);
            }
            rs.d_tag = dalloc<int64_t>(kDf2RingSlots);
            INK_CK(cudaMemset(rs.d_tag, 0xff, (size_t)kDf2RingSlots * sizeof(int64_t)));
            rs.d_epoch = dalloc<int32_t>(1);
            rs.h_epoch = halloc_pinned<int32_t>(1);
            *rs.h_epoch = rs.epoch;
            INK_CK(cudaMemcpyAsync(rs.d_epoch, rs.h_epoch, 4, cudaMemcpyHostToDevice, r.st));
        }
        INK_CK(cudaStreamSynchronize(r.st));
        return true;
    }
    // U-B3a-4 fix (review, MAJOR 1; DESIGN-QWEN4.md:256): lend the card rings of the idle extra slots (core/one_lend.hpp, the ledger of ink_trace::freemem_ledger). A ring is lent when its slot
    // holds no session and it is not the bound ring; only the K/V arrays are freed (the tag, epoch and the small buffers stay). The ring comes back at bind_ring (the next session of that slot
    // or any read of it); until then hi = -1, so the batched draft and slot_ready refuse it. busy[s] != 0: the slot s holds a session. Returns the bytes freed.
    static const char* ring_owner_(int s) {
        static char tab[ONE_LEND_MAX][16];
        if (s < 0 || s >= ONE_LEND_MAX) return nullptr;
        std::snprintf(tab[s], sizeof tab[s], "df2ring.%d", s);
        return tab[s];
    }
    size_t lend_idle_rings(const std::vector<char>& busy) {
        size_t freed = 0;
        if (!ready || rings_.size() < 2) return 0;
        sync_ring_out_();
        INK_CK(cudaStreamSynchronize(r.st));
        for (size_t s = 1; s < rings_.size(); ++s) {
            RingSlot& rs = rings_[s];
            const char* ow = ring_owner_(static_cast<int>(s));
            if (rs.lent || ow == nullptr || rs.kring[0] == nullptr || static_cast<int>(s) == cur_ring_ || (s < busy.size() && busy[s] != 0)) continue;
            if (one_lend_grant(&ink_trace::freemem_ledger(), ow, ring_bytes()) != 0) continue;
            for (int l = 0; l < ink_df2::kLayers; ++l) {
                if (rs.kring[l]) { cudaFree(rs.kring[l]); rs.kring[l] = nullptr; }
                if (rs.vring[l]) { cudaFree(rs.vring[l]); rs.vring[l] = nullptr; }
            }
            rs.hi = -1;
            rs.lent = true;
            freed += ring_bytes();
        }
        return freed;
    }
    // The ring of slot s back on the card (all tags empty). Called by bind_ring.
    void return_ring_(int s) {
        RingSlot& rs = rings_[static_cast<size_t>(s)];
        if (!rs.lent) return;
        for (int l = 0; l < ink_df2::kLayers; ++l) {
            rs.kring[l] = dalloc<float>((size_t)kDf2RingSlots * ink_df2::kKVDim);
            rs.vring[l] = dalloc<float>((size_t)kDf2RingSlots * ink_df2::kKVDim);
        }
        INK_CK(cudaMemset(rs.d_tag, 0xff, (size_t)kDf2RingSlots * sizeof(int64_t)));
        rs.lent = false;
        rs.hi = -1;
        (void)one_lend_return(&ink_trace::freemem_ledger(), ring_owner_(s));
    }
    void sync_ring_out_() {
        if (rings_.empty() || cur_ring_ < 0 || cur_ring_ >= (int)rings_.size()) return;
        RingSlot& rc = rings_[(size_t)cur_ring_];
        rc.epoch = epoch; rc.hi = hi; rc.epoch_lo = epoch_lo; rc.read_end = read_end;
    }
    void bind_ring(int slot) {
        if (rings_.empty() || slot < 0 || slot >= (int)rings_.size()) return;
        if (ink_trace::msf_fault() == 4 && slot > 0) return;   // ink/msf: fault 4 shares ring 0 across slots
        if (slot == cur_ring_) return;
        sync_ring_out_();
        if (rings_[(size_t)slot].lent) return_ring_(slot);   // U-B3a-4 fix: a lent ring comes back before any read or write of it
        RingSlot& rn = rings_[(size_t)slot];
        for (int l = 0; l < ink_df2::kLayers; ++l) { kring[l] = rn.kring[l]; vring[l] = rn.vring[l]; }
        d_tag = rn.d_tag; d_epoch = rn.d_epoch; h_epoch = rn.h_epoch;
        epoch = rn.epoch; hi = rn.hi; epoch_lo = rn.epoch_lo; read_end = rn.read_end;
        cur_ring_ = slot;
    }
    void reset_slot(int slot) {
        if (!ready) return;
        if (!rings_.empty() && slot >= 0 && slot < (int)rings_.size()) {
            const int prev = cur_ring_;
            bind_ring(slot);
            reset();
            if (prev != slot) bind_ring(prev);
        } else {
            reset();
        }
    }
    void rewind_slot(int slot, int keep_len) {   // ink/msf2: mid-tree EOS rewind keeps prior 2048-tok window intact
        if (!ready) return;
        if (!rings_.empty() && slot >= 0 && slot < (int)rings_.size()) {
            const int prev = cur_ring_;
            bind_ring(slot);
            if (keep_len > 0 && keep_len >= epoch_lo && keep_len <= hi) hi = keep_len;
            else reset();
            if (prev != slot) bind_ring(prev);
        } else if (keep_len > 0 && keep_len >= epoch_lo && keep_len <= hi) {
            hi = keep_len;
        } else {
            reset();
        }
    }
    bool init_batch_scratch(int max_k) {   // ink/msf2: allocate K-session batched DF2 activation scratch
        if (!ready || max_k < 2 || b_max_k_ >= max_k) return b_max_k_ >= max_k;
        using namespace ink_df2;
        const size_t mb = (size_t)max_k * kBlock;
        d_b_pos = dalloc<int32_t>(mb);
        d_b_meta = dalloc<int32_t>((size_t)max_k * 16);
        h_b_meta = halloc_pinned<int32_t>((size_t)max_k * 16);
        d_b_rt = dalloc<float>(mb * 2 * 64);
        d_b_h = dalloc<float>(mb * kHid);
        d_b_xn = dalloc<float>(mb * kHid);
        d_b_a = dalloc<float>(mb * kHid);
        d_b_dyn = dalloc<float>(mb * kDyn);
        d_b_q = dalloc<float>(mb * kQDim);
        d_b_k = dalloc<float>(mb * kKVDim);
        d_b_v = dalloc<float>(mb * kKVDim);
        d_b_qn = dalloc<float>(mb * kQDim);
        d_b_kb = dalloc<float>(mb * kKVDim);
        d_b_att = dalloc<float>(mb * kQDim);
        d_b_o = dalloc<float>(mb * kHid);
        d_b_g = dalloc<float>(mb * kFF);
        d_b_u = dalloc<float>(mb * kFF);
        d_b_act = dalloc<float>(mb * kFF);
        d_b_y = dalloc<float>(mb * kHid);
        d_b_head_in = dalloc<float>((size_t)16 * kHid);
        h_b_tok = halloc_pinned<int32_t>((size_t)max_k * (7 * kTopK + 8));
        h_b_val = halloc_pinned<float>((size_t)max_k * (7 * kTopK + 7 * kTopK * kTopK + 8));
        b_max_k_ = max_k;
        return true;
    }
    void gemv_tiled(std::initializer_list<const uint8_t*> ws, std::initializer_list<float*> ys, std::initializer_list<int> ns, const float* X, int M, int K) {   // ink/msf2: M <= 32 in <=16-row tiles
        if (M <= 16) { gemv(ws, ys, ns, X, M, K); return; }
        for (int m0 = 0; m0 < M; m0 += 16) {
            const int mc = std::min(16, M - m0);
            InkMultiProj mp{}; int c = 0, cum = 0;
            auto y = ys.begin(); auto n = ns.begin();
            for (const uint8_t* w : ws) { const int ni = *n++; mp.W[c] = w; mp.Y[c] = (*y++) + (size_t)m0 * ni; mp.N[c] = ni; mp.cumN[c] = cum; cum += ni; ++c; }
            mp.cumN[c] = cum; mp.count = c;
            const int grid = (cum + 7) / 8;
            if (mc <= 8) k_ink_gemv_multi_bf16<8, false><<<grid, 128, 0, r.st>>>(mp, X + (size_t)m0 * K, mc, K);
            else         k_ink_gemv_multi_bf16<16, false><<<grid, 128, 0, r.st>>>(mp, X + (size_t)m0 * K, mc, K);
        }
    }
    void lin_batch(const uint8_t* w, int fmt, float* y, int N, const float* X, int M, int K) {   // ink/msf2 v2: proven 2-CTA/SM RWW=2 ink_df2gv::lin() in <=8-row tiles (class A, avoids slow 1-CTA/SM 46KB kernel)
        if (fmt == ink_df2::kFmtQ8Row || fmt == ink_df2::kFmtSF4) {
            for (int m0 = 0; m0 < M; m0 += 8) {
                const int mc = std::min(8, M - m0);
                lin(w, fmt, y + (size_t)m0 * N, N, X + (size_t)m0 * K, mc, K);
            }
        } else gemv_tiled({w}, {y}, {N}, X, M, K);
    }
    void head_rows_n(const float* x, int n_rows, float* out_logits) {   // ink/msf2: 1 pass over 230 MB unembed for 1..16 rows
        const auto& ui = m.tinfo("model.llm.unembed.weight");
        const int K = (int)ui.cols();
        bool done = false;
        if (ink_trace::hc2d() && ui.fmt == FMT_S6_K && K == kInkHidden && (K % hc2::HC2_EL) == 0 && K <= hc2::HC2_KMAX && n_rows <= 16) {
            const size_t nx = (size_t)n_rows * K;
            k_ink_f32_to_bf16<<<((nx + 3) / 4 + 255) / 256, 256, 0, r.st>>>(x, r.d_x_bf16, nx);
            if (ink_trace::hc2tc_draft() && ink_hc2tc::rows("draft", m.d_trunk + ui.off, r.d_x_bf16, n_rows, out_logits, V, V, K, m.sm_cc, r.st)) {
                done = true;   // ink/hc2tc (class B, MSF2 v2 N>=2 batched draft head)
            } else
            done = ink_trace::hc2p() ? hc2::hc2_occ_rows(ink_trace::hc2pocc(), m.d_trunk + ui.off, r.d_x_bf16, n_rows, out_logits, V, V, K, 16, r.st)
                                     : hc2::hc2_sk_gemv_rows(m.d_trunk + ui.off, r.d_x_bf16, n_rows, out_logits, V, V, K, r.st);
        }
        if (!done) r.linear("model.llm.unembed.weight", x, out_logits, n_rows, V);
    }
    // ink/msf2 v2: batched K-session DF2 draft (fast 2-CTA/SM RWW=2 DF2GV tiling + 1 unembed pass for K*P_eff<=16 + 1 host sync).
    int draft_trees_batched(const int* slots, const int32_t* anchor_toks, const int* anchor_pos, int K, int per_tree,
                            InkTreeSpec* out_trees, bool* out_ok) {
        using namespace ink_df2;
        namespace sk = strata::kernels;
        if (!ready || K < 2 || K > b_max_k_ || !d_b_h || rings_.empty()) return 0;
        int active_k[4] = {};
        int na = 0;
        sync_ring_out_();
        for (int k = 0; k < K; ++k) {
            out_ok[k] = false;
            const int sl = slots[k];
            if (sl < 0 || sl >= (int)rings_.size() || anchor_pos[k] <= 0 || rings_[(size_t)sl].hi != anchor_pos[k]) { ++n_fallback; continue; }
            active_k[na++] = k;
        }
        if (na < 2) return 0;
        (void)cudaGetLastError();
        const double t0 = ink_trace::now_ms();
        const int M_tot = na * kBlock;
        const int cap = std::max(2, std::min(std::min(per_tree, r.tree_cap), ink_trace::df2_mcap()));
        const int P_eff = std::max(1, std::min(7, cap - 1));
        for (int a = 0; a < na; ++a) {
            const int k = active_k[a];
            int32_t* hm = h_b_meta + (size_t)a * 16;
            hm[0] = anchor_pos[k]; hm[1] = anchor_toks[k]; hm[2] = anchor_toks[k];
            for (int i = 1; i < kBlock; ++i) hm[2 + i] = kMaskTok;
            INK_CK(cudaMemcpyAsync(d_b_meta + (size_t)a * 16, hm, 10 * 4, cudaMemcpyHostToDevice, r.st));
            sk::df2_iota_pos(d_b_pos + (size_t)a * kBlock, anchor_pos[k], kBlock, r.st);
            sk::df2_rope_table_inv(d_b_pos + (size_t)a * kBlock, kBlock, d_rope_inv, d_b_rt + (size_t)a * kBlock * 2 * 64, r.st);
            const auto& ei = m.tinfo("model.llm.embed.weight");
            k_ink_embed_norm<<<kBlock, 256, 0, r.st>>>(m.d_trunk + ei.off, ei.fmt, (const float*)m.trunk_ptr("model.llm.embed_norm.weight"),
                                                       d_b_meta + (size_t)a * 16 + 2, nullptr, nullptr, d_b_h + (size_t)a * kBlock * kHid, kBlock, kHid);
        }
        k_ink_rms_norm<<<M_tot, 256, 0, r.st>>>(d_b_h, L[0].in_ln, d_b_xn, nullptr, M_tot, kHid);
        const int half = kDyn / 2;
        for (int l = 0; l < kLayers; ++l) {
            gemv_tiled({L[l].akp}, {d_b_dyn}, {kDyn}, d_b_xn, M_tot, kHid);
            for (int a = 0; a < na; ++a)
                sk::df2_conv(d_b_xn + (size_t)a * kBlock * kHid, d_b_dyn + (size_t)a * kBlock * kDyn, kDyn, L[l].base_a, nullptr,
                             d_b_a + (size_t)a * kBlock * kHid, kBlock, kHid, 16, r.st);
            if (fmt_qo == kFmtBF16) gemv_tiled({L[l].q, L[l].k, L[l].v}, {d_b_q, d_b_k, d_b_v}, {kQDim, kKVDim, kKVDim}, d_b_a, M_tot, kHid);
            else {
                lin_batch(L[l].q, fmt_qo, d_b_q, kQDim, d_b_a, M_tot, kHid);
                gemv_tiled({L[l].k, L[l].v}, {d_b_k, d_b_v}, {kKVDim, kKVDim}, d_b_a, M_tot, kHid);
            }
            for (int a = 0; a < na; ++a) {
                const RingSlot& rs = rings_[(size_t)slots[active_k[a]]];
                sk::df2_norm_rope_qk(d_b_q + (size_t)a * kBlock * kQDim, d_b_k + (size_t)a * kBlock * kKVDim, L[l].qn, L[l].kn,
                                     d_b_rt + (size_t)a * kBlock * 2 * 64, d_b_qn + (size_t)a * kBlock * kQDim,
                                     d_b_kb + (size_t)a * kBlock * kKVDim, kBlock, kQDim / kHeadDim, kInkKVHeads, kEps, r.st);
                sk::df2_attention(d_b_qn + (size_t)a * kBlock * kQDim, rs.kring[l], rs.vring[l],
                                  d_b_kb + (size_t)a * kBlock * kKVDim, d_b_v + (size_t)a * kBlock * kKVDim,
                                  d_b_meta + (size_t)a * 16, kDf2RingSlots, kWindow, d_part, d_xq, d_xd, r.st, rs.d_tag, rs.d_epoch);
                k_df2_deplanar<<<dim3((kQDim + 255) / 256, kBlock), 256, 0, r.st>>>(d_xq, d_xd, d_b_att + (size_t)a * kBlock * kQDim, kQDim);
            }
            lin_batch(L[l].o, fmt_qo, d_b_o, kHid, d_b_att, M_tot, kQDim);
            for (int a = 0; a < na; ++a)
                sk::df2_conv(d_b_o + (size_t)a * kBlock * kHid, d_b_dyn + (size_t)a * kBlock * kDyn + half, kDyn,
                             L[l].base_a + 2 * kHid, d_b_h + (size_t)a * kBlock * kHid, d_b_h + (size_t)a * kBlock * kHid, kBlock, kHid, 16, r.st);
            k_ink_rms_norm<<<M_tot, 256, 0, r.st>>>(d_b_h, L[l].post_ln, d_b_xn, nullptr, M_tot, kHid);
            gemv_tiled({L[l].mkp}, {d_b_dyn}, {kDyn}, d_b_xn, M_tot, kHid);
            for (int a = 0; a < na; ++a)
                sk::df2_conv(d_b_xn + (size_t)a * kBlock * kHid, d_b_dyn + (size_t)a * kBlock * kDyn, kDyn, L[l].base_m, nullptr,
                             d_b_a + (size_t)a * kBlock * kHid, kBlock, kHid, 16, r.st);
            if (fmt_ff == kFmtBF16) gemv_tiled({L[l].g, L[l].u}, {d_b_g, d_b_u}, {kFF, kFF}, d_b_a, M_tot, kHid);
            else {
                lin_batch(L[l].g, fmt_ff, d_b_g, kFF, d_b_a, M_tot, kHid);
                lin_batch(L[l].u, fmt_ff, d_b_u, kFF, d_b_a, M_tot, kHid);
            }
            k_dspark_swiglu<<<(unsigned)(((size_t)M_tot * kFF + 255) / 256), 256, 0, r.st>>>(d_b_g, d_b_u, d_b_act, (size_t)M_tot * kFF);
            lin_batch(L[l].dn, fmt_ff, d_b_y, kHid, d_b_act, M_tot, kFF);
            for (int a = 0; a < na; ++a)
                sk::df2_conv(d_b_y + (size_t)a * kBlock * kHid, d_b_dyn + (size_t)a * kBlock * kDyn + half, kDyn,
                             L[l].base_m + 2 * kHid, d_b_h + (size_t)a * kBlock * kHid, d_b_h + (size_t)a * kBlock * kHid, kBlock, kHid, 16, r.st);
            k_ink_rms_norm<<<M_tot, 256, 0, r.st>>>(d_b_h, l + 1 < kLayers ? L[l + 1].in_ln : w_norm, d_b_xn, nullptr, M_tot, kHid);
        }
        const int n_head = na * P_eff;   // <= 16 (K=2 P_eff=7 -> 14): ONE unembed pass over 230 MB!
        const bool one_head = (n_head <= 16);
        if (one_head) {
            r.ensure_logits(n_head);
            for (int a = 0; a < na; ++a)
                INK_CK(cudaMemcpyAsync(d_b_head_in + (size_t)a * P_eff * kHid, d_b_xn + ((size_t)a * kBlock + 1) * kHid,
                                       (size_t)P_eff * kHid * sizeof(float), cudaMemcpyDeviceToDevice, r.st));
            head_rows_n(d_b_head_in, n_head, r.d_logits);
        }
        const size_t tok_stride = (size_t)(7 * kTopK + 8);
        const size_t val_stride = (size_t)(7 * kTopK + 7 * kTopK * kTopK + 8);
        for (int a = 0; a < na; ++a) {
            const float* xa = d_b_xn + ((size_t)a * kBlock + 1) * kHid;
            float* lg = one_head ? (r.d_logits + (size_t)a * P_eff * V) : d_logits;
            if (!one_head) head_rows_n(xa, P_eff, d_logits);
            sk::df2_topk(lg, V, nullptr, P_eff, d_topscratch, d_topval, d_toptok, r.st);
            gemv({w_hsel}, {d_hsel}, {kRank}, xa, P_eff, kHid);
            k_df2_lattice<<<P_eff, 256, 0, r.st>>>(d_hsel, d_topval, d_toptok, w_pred, w_succ, d_b_meta + (size_t)a * 16 + 1, d_lat, kRank, kSoftcap);
            INK_CK(cudaMemcpyAsync(h_b_tok + (size_t)a * tok_stride, d_toptok, (size_t)P_eff * kTopK * 4, cudaMemcpyDeviceToHost, r.st));
            INK_CK(cudaMemcpyAsync(h_b_val + (size_t)a * val_stride, d_topval, (size_t)P_eff * kTopK * 4, cudaMemcpyDeviceToHost, r.st));
            INK_CK(cudaMemcpyAsync(h_b_val + (size_t)a * val_stride + 7 * kTopK, d_lat, (size_t)P_eff * kTopK * kTopK * 4, cudaMemcpyDeviceToHost, r.st));
        }
        INK_CK(cudaStreamSynchronize(r.st));   // ONE host sync for all K sessions!
        const double tfix_eff = ((double)ink_trace::df2_tfix_us() * 1e-3) / (double)na;
        const double vfix_eff = ((double)ink_trace::df2_vfix_us() * 1e-3) / (double)na;
        const double vnode_eff = ((double)ink_trace::df2_vnode_us() * 1e-3) * (1.0 + 0.15 * (double)(na - 1));
        int built = 0;
        for (int a = 0; a < na; ++a) {
            const int k = active_k[a];
            const int32_t* cand = h_b_tok + (size_t)a * tok_stride;
            const float* lat = h_b_val + (size_t)a * val_stride + 7 * kTopK;
            Df2Tree t;
            if (ink_trace::df2_tree()) df2_build_tree(cand, lat, P_eff, anchor_toks[k], tfix_eff, cap, false, 0, t, vfix_eff, strata_tc_vnode_ms(vnode_eff, anchor_pos[k]));   // one/gap-treecost
            else { df2_build_tree(cand, lat, P_eff, anchor_toks[k], 0.0, kTreeMax, true, 0, t); t.M = std::min(t.M, cap); }
            InkTreeSpec& tr = out_trees[k];
            tr = InkTreeSpec{};
            tr.M = t.M;
            for (int i = 0; i < t.M; ++i) { tr.tok[i] = t.tok[i]; tr.parent[i] = (int8_t)t.parent[i]; tr.depth[i] = (uint8_t)t.depth[i]; }
            tr.build();
            if (ink_trace::adl3() && slots[k] >= 0 && slots[k] < 64) { double ee = 0.0; for (int i = 0; i < t.M; ++i) ee += t.joint[i]; last_exp_emit_slot_[slots[k]] = ee; }
            out_ok[k] = (tr.M >= 2);
            if (out_ok[k]) ++built;
            const RingSlot& rs = rings_[(size_t)slots[k]];
            if (rs.epoch_lo > std::max(0, anchor_pos[k] - (kWindow - 1))) ++n_short;
        }
        ms_draft += ink_trace::now_ms() - t0;
        return built;
    }
    bool slot_ready(int slot, int anchor_pos) {
        if (!ready || anchor_pos <= 0) return false;
        if (rings_.empty()) return hi == anchor_pos;
        if (slot < 0 || slot >= (int)rings_.size()) return false;
        sync_ring_out_();
        return rings_[(size_t)slot].hi == anchor_pos;
    }

    // ---- the ring in the prompt checkpoint (round 5). Job ink-b46df2-4: 533 of 766 steps of the 8K chain leg had a short window, and
    // the accepted length was 4.726 against 5.29 of the reference with full windows. Layout: [int32 hi, epoch_lo, epoch, 0]
    // [kDf2RingSlots x int64 tags][5 x (K ring, V ring) F32].
    static size_t ckpt_bytes() { return 16 + (size_t)kDf2RingSlots * 8 + ring_bytes(); }
    // Queue the copies of the ring at seq_len into `out` (the caller's sync ends them). Nothing when the ring does not end at seq_len.
    void ckpt_save(std::vector<uint8_t>& out, int seq_len) {
        out.clear();
        if (!ready || hi != seq_len || seq_len <= 0) { ++n_ck_miss; return; }
        out.resize(ckpt_bytes());
        const int32_t hd[4] = {hi, epoch_lo, epoch, 0};
        std::memcpy(out.data(), hd, 16);
        uint8_t* p = out.data() + 16;
        INK_CK(cudaMemcpyAsync(p, d_tag, (size_t)kDf2RingSlots * 8, cudaMemcpyDeviceToHost, r.st));
        p += (size_t)kDf2RingSlots * 8;
        const size_t rb = (size_t)kDf2RingSlots * ink_df2::kKVDim * sizeof(float);
        for (int l = 0; l < ink_df2::kLayers; ++l) {
            INK_CK(cudaMemcpyAsync(p, kring[l], rb, cudaMemcpyDeviceToHost, r.st));
            INK_CK(cudaMemcpyAsync(p + rb, vring[l], rb, cudaMemcpyDeviceToHost, r.st));
            p += 2 * rb;
        }
        ++n_ck_save;
    }
    // The ring of the checkpoint back on the card under a NEW epoch (the saved tags get the new epoch on the host). A checkpoint with
    // no ring, or of another position: reset (the window fills again from the next ingest). The caller's sync ends the copies.
    void ckpt_restore(const std::vector<uint8_t>& in, int seq_len) {
        if (!ready) return;
        int32_t hd[4] = {0, 0, 0, 0};
        if (in.size() == ckpt_bytes()) std::memcpy(hd, in.data(), 16);
        if (in.size() != ckpt_bytes() || hd[0] != seq_len || seq_len <= 0) { ++n_ck_miss; reset(); return; }
        new_epoch(hd[1]);
        ck_tags.resize(kDf2RingSlots);
        std::memcpy(ck_tags.data(), in.data() + 16, (size_t)kDf2RingSlots * 8);
        for (auto& t : ck_tags) t = ((t >> 32) == (int64_t)hd[2] && t >= 0) ? (((int64_t)epoch << 32) | (t & 0xffffffffLL)) : (int64_t)-1;
        INK_CK(cudaMemcpyAsync(d_tag, ck_tags.data(), (size_t)kDf2RingSlots * 8, cudaMemcpyHostToDevice, r.st));
        const uint8_t* p = in.data() + 16 + (size_t)kDf2RingSlots * 8;
        const size_t rb = (size_t)kDf2RingSlots * ink_df2::kKVDim * sizeof(float);
        for (int l = 0; l < ink_df2::kLayers; ++l) {
            INK_CK(cudaMemcpyAsync(kring[l], p, rb, cudaMemcpyHostToDevice, r.st));
            INK_CK(cudaMemcpyAsync(vring[l], p + rb, rb, cudaMemcpyHostToDevice, r.st));
            p += 2 * rb;
        }
        hi = seq_len;
        epoch_lo = hd[1];
        epoch_writes = seq_len;   // ink/df2ms
        if (ink_trace::df2ms()) read_end = -1;   // ink/df2ms: clear stale read_end on checkpoint restore
        ++n_ck_restore;
    }
    // ink/df2ms (INK_DF2MS=1): save/restore the DFlash2 ring in a caller-owned host buffer (ckpt_bytes() bytes)
    // for DPS-SER v2 slice changes and PFX shared-prefix images; store_load allocates a fresh monotonic epoch.
    void store_save(uint8_t* dst, bool sync = false) {
        if (!ready || !dst) return;
        const int32_t hd[4] = {hi, epoch_lo, epoch, 0};
        std::memcpy(dst, hd, 16);
        uint8_t* p = dst + 16;
        INK_CK(cudaMemcpyAsync(p, d_tag, (size_t)kDf2RingSlots * 8, cudaMemcpyDeviceToHost, r.st));
        p += (size_t)kDf2RingSlots * 8;
        const size_t rb = (size_t)kDf2RingSlots * ink_df2::kKVDim * sizeof(float);
        for (int l = 0; l < ink_df2::kLayers; ++l) {
            INK_CK(cudaMemcpyAsync(p, kring[l], rb, cudaMemcpyDeviceToHost, r.st));
            INK_CK(cudaMemcpyAsync(p + rb, vring[l], rb, cudaMemcpyDeviceToHost, r.st));
            p += 2 * rb;
        }
        if (sync) INK_CK(cudaStreamSynchronize(r.st));
    }
    bool store_load(const uint8_t* src, bool sync = false) {
        if (!ready || !src) return false;
        int32_t hd[4] = {0, 0, 0, 0};
        std::memcpy(hd, src, 16);
        if (hd[0] <= 0) { reset(); return false; }
        ++epoch;
        ++n_epochs;
        epoch_lo = hd[1];
        *h_epoch = epoch;
        INK_CK(cudaMemcpyAsync(d_epoch, h_epoch, 4, cudaMemcpyHostToDevice, r.st));
        ck_tags.resize(kDf2RingSlots);
        std::memcpy(ck_tags.data(), src + 16, (size_t)kDf2RingSlots * 8);
        for (auto& t : ck_tags) t = ((t >> 32) == (int64_t)hd[2] && t >= 0) ? (((int64_t)epoch << 32) | (t & 0xffffffffLL)) : (int64_t)-1;
        INK_CK(cudaMemcpyAsync(d_tag, ck_tags.data(), (size_t)kDf2RingSlots * 8, cudaMemcpyHostToDevice, r.st));
        const uint8_t* p = src + 16 + (size_t)kDf2RingSlots * 8;
        const size_t rb = (size_t)kDf2RingSlots * ink_df2::kKVDim * sizeof(float);
        for (int l = 0; l < ink_df2::kLayers; ++l) {
            INK_CK(cudaMemcpyAsync(kring[l], p, rb, cudaMemcpyHostToDevice, r.st));
            INK_CK(cudaMemcpyAsync(vring[l], p + rb, rb, cudaMemcpyHostToDevice, r.st));
            p += 2 * rb;
        }
        hi = hd[0];
        read_end = -1;
        epoch_writes = 1;
        if (sync) INK_CK(cudaStreamSynchronize(r.st));
        return true;
    }

    // Context: spec steps 1-3 for the committed positions p0 .. p0 + M - 1 (upstream record_context + record_kv).
    // ink/df2w (round 6): a draft at anchor s reads the ring positions s - 2047 .. s - 1 only (dflash2.cu attn_part_kernel: lo = s - (window - 1)).
    // The first draft of a request has s = the prompt end, so a read row below read_end - kWindow is never read: no fc, no K/V, no ring write.
    // Its slot keeps the tag of another position, so the attention skips it. hi moves to p0 + M as before (the checkpoint and the gap rule).
    static int df2w_first(int p0, int M, int read_end) {   // the first row of this call that goes in (0 = each row; M = none)
        if (!ink_trace::df2_win() || read_end <= 0 || p0 + M > read_end) return 0;
        return std::max(0, std::min(M, read_end - ink_df2::kWindow - p0));
    }
    void ingest_taps_from(const InkTapPtrs& taps, int p0, int M) {
        using namespace ink_df2;
        if (!ready || M <= 0 || taps.n != kTaps) return;
        (void)cudaGetLastError();   // the upstream df2_* functions test the last error after each launch: start clean
        const double t0 = ink_trace::now_ms();
        const int s0 = df2w_first(p0, M, read_end);   // ink/df2w
        if (hi < 0 || p0 > hi) new_epoch(p0 + s0);   // a gap: the positions between are not in the ring
        else if (p0 < epoch_lo) epoch_lo = p0;
        hi = p0 + M;
        n_ingest_rows += M - s0;
        epoch_writes += M - s0;   // ink/df2ms
        n_win_skip += s0;
        const bool ink_r4 = d_xb != nullptr && M - s0 > kDf2CtxRows;   // ink/df2r4: a read chunk on the GEMMs (INK_DF2_FAST_INGEST=1); a decode commit keeps the GEMV
        for (int c0 = s0; ink_r4 && c0 < M; c0 += kDf2GemmRows) {
            const int n = std::min(kDf2GemmRows, M - c0);
            k_df2_cat_taps_bf16<<<dim3((kHid + 255) / 256, n), 256, 0, r.st>>>(taps, c0, d_xb, kHid);
            gemm_bf16(w_fc, d_xb, d_fcy_g, n, kHid, kTaps * kHid);
            k_ink_rms_norm<<<n, 256, 0, r.st>>>(d_fcy_g, w_hidden_norm, nullptr, d_cb, n, kHid);
            strata::kernels::df2_iota_pos(d_pos_g, p0 + c0, n, r.st);
            strata::kernels::df2_rope_table_inv(d_pos_g, n, d_rope_inv, d_rt_g, r.st);
            for (int l = 0; l < kLayers; ++l) {
                gemm_bf16(L[l].k, d_cb, d_kc_g, n, kKVDim, kHid);
                gemm_bf16(L[l].v, d_cb, d_vc_g, n, kKVDim, kHid);
                strata::kernels::df2_kv_ring(d_kc_g, d_vc_g, L[l].kn, d_pos_g, d_rt_g, kring[l], vring[l], kDf2RingSlots, n, kInkKVHeads, kEps, r.st, d_tag, d_epoch);
            }
            n_gemm_rows += n;
            ++n_gemm_calls;
        }
        for (int c0 = s0; !ink_r4 && c0 < M; c0 += kDf2CtxRows) {   // ink/df2r4: the GEMV form (each call when the switch is off)
            const int n = std::min(kDf2CtxRows, M - c0);
            k_df2_cat_taps<<<dim3((kHid + 255) / 256, n), 256, 0, r.st>>>(taps, c0, d_x9, kHid);
            gemv({w_fc}, {d_fcy}, {kHid}, d_x9, n, kTaps * kHid);
            k_ink_rms_norm<<<n, 256, 0, r.st>>>(d_fcy, w_hidden_norm, d_c, nullptr, n, kHid);
            strata::kernels::df2_iota_pos(d_pos_ctx, p0 + c0, n, r.st);
            strata::kernels::df2_rope_table_inv(d_pos_ctx, n, d_rope_inv, d_rt_ctx, r.st);
            for (int l = 0; l < kLayers; ++l) {
                gemv({L[l].k, L[l].v}, {d_kc, d_vc}, {kKVDim, kKVDim}, d_c, n, kHid);
                strata::kernels::df2_kv_ring(d_kc, d_vc, L[l].kn, d_pos_ctx, d_rt_ctx, kring[l], vring[l], kDf2RingSlots, n, kInkKVHeads, kEps, r.st, d_tag, d_epoch);
            }
        }
        ms_ingest += ink_trace::now_ms() - t0;   // the host time of the launches only (no sync here: the path keeps the form of the DSpark ingest)
    }

    int head_rows(const float* x7) {   // returns active vocab rows written to d_logits [7][V_out] (V_sl under INK_DF2_SL, else V)
        const auto& ui = m.tinfo("model.llm.unembed.weight");
        const int K = (int)ui.cols();
        if (d_sl_ids != nullptr && (int)sl_ids.size() >= ink_df2::kTopK && (int)sl_ids.size() < V
            && ui.fmt == FMT_S6_K && K == kInkHidden && (K % hc2::HC2_EL) == 0 && K <= hc2::HC2_KMAX) {   // ink/df2sl
            sl_sync();
            const int V_sl = (int)sl_ids.size();
            const size_t nx = (size_t)7 * K;
            k_ink_f32_to_bf16<<<((nx + 3) / 4 + 255) / 256, 256, 0, r.st>>>(x7, r.d_x_bf16, nx);
            if (hc2::hc2_v4_shortlist_rows(m.d_trunk + ui.off, d_sl_ids, V_sl, r.d_x_bf16, 7, d_logits, V_sl, K, r.st)) return V_sl;
        }
        bool done = false;
        if (ink_trace::hc2d() && ui.fmt == FMT_S6_K && K == kInkHidden && (K % hc2::HC2_EL) == 0 && K <= hc2::HC2_KMAX) {   // the DSpark HC2-D form (ink_dspark.cuh emit_dspark_backbone)
            const size_t nx = (size_t)7 * K;
            k_ink_f32_to_bf16<<<((nx + 3) / 4 + 255) / 256, 256, 0, r.st>>>(x7, r.d_x_bf16, nx);
            if (ink_trace::hc2tc_draft() && ink_hc2tc::rows("draft", m.d_trunk + ui.off, r.d_x_bf16, 7, d_logits, V, V, K, m.sm_cc, r.st)) {
                done = true;   // ink/hc2tc (class B)
            } else
            done = ink_trace::hc2p() ? hc2::hc2_occ_rows(ink_trace::hc2pocc(), m.d_trunk + ui.off, r.d_x_bf16, 7, d_logits, V, V, K, 8, r.st)
                                     : hc2::hc2_sk_gemv_rows(m.d_trunk + ui.off, r.d_x_bf16, 7, d_logits, V, V, K, r.st);
        }
        if (!done) r.linear("model.llm.unembed.weight", x7, d_logits, 7, V);
        return V;
    }

    void dump_put(const void* p, size_t n) { if (dump_fp && n) std::fwrite(p, 1, n, dump_fp); }
    void dump_rows(const float* d_rows) {   // 8 x hidden from the card (dump only: a sync)
        INK_CK(cudaMemcpyAsync(h_rows, d_rows, (size_t)ink_df2::kBlock * ink_df2::kHid * 4, cudaMemcpyDeviceToHost, r.st));
        INK_CK(cudaStreamSynchronize(r.st));
        dump_put(h_rows, (size_t)ink_df2::kBlock * ink_df2::kHid * 4);
    }

    // The draft of one step: the block of 8, the head, the top 16, the lattice, the planner. False = no DFlash2 draft (the caller uses DSpark).
    bool draft_tree(int32_t anchor_tok, int apos, int max_nodes, InkTreeSpec& out) {
        using namespace ink_df2;
        namespace sk = strata::kernels;
        if (!ready) return false;
        const int as_ph = as_phase; as_phase = 0;   // one/gap-async: 0 = the parent; 1 = the launch part (side stream); 2 = the rest after a FULL hit
        const int as_l0 = as_ph == 2 ? as_layers : 0, as_l1 = as_ph == 1 ? as_layers : kLayers;   // one/gap-async: the parent range is 0..kLayers
        if (hi != apos || apos <= 0) { ++n_fallback; return false; }
        (void)cudaGetLastError();   // as in ingest_taps_from
        const double t0 = ink_trace::now_ms();
        const bool dump = dump_fp != nullptr && dump_left > 0;
        if (as_ph != 2) {   // one/gap-async: the block inputs (as_ph 2: the launch part made them)
        h_meta[0] = apos;
        h_meta[1] = anchor_tok;
        h_meta[2] = anchor_tok;
        for (int i = 1; i < kBlock; ++i) h_meta[2 + i] = kMaskTok;
        INK_CK(cudaMemcpyAsync(d_meta, h_meta, 10 * 4, cudaMemcpyHostToDevice, r.st));
        if (ink_trace::df2gr() && !dump && df2gr.ensure_pack()) {   // ink/df2gr (class A): graph + SMEM lattice + skip dead select + 1 D2H
            auto emit_body = [&]() {
                ink_df2gr::iota_pos(d_pos_blk, d_meta, kBlock, r.st);
                sk::df2_rope_table_inv(d_pos_blk, kBlock, d_rope_inv, d_rt_blk, r.st);
                const auto& ei = m.tinfo("model.llm.embed.weight");
                k_ink_embed_norm<<<kBlock, 256, 0, r.st>>>(m.d_trunk + ei.off, ei.fmt, (const float*)m.trunk_ptr("model.llm.embed_norm.weight"),
                                                           d_meta + 2, nullptr, nullptr, d_h, kBlock, kHid);
                k_ink_rms_norm<<<kBlock, 256, 0, r.st>>>(d_h, L[0].in_ln, d_xn, nullptr, kBlock, kHid);
                const int half = kDyn / 2;
                for (int l = 0; l < kLayers; ++l) {
                    gemv({L[l].akp}, {d_dyn}, {kDyn}, d_xn, kBlock, kHid);
                    sk::df2_conv(d_xn, d_dyn, kDyn, L[l].base_a, nullptr, d_a, kBlock, kHid, 16, r.st);
                    if (fmt_qo == kFmtBF16) gemv({L[l].q, L[l].k, L[l].v}, {d_q, d_k, d_v}, {kQDim, kKVDim, kKVDim}, d_a, kBlock, kHid);
                    else {
                        lin(L[l].q, fmt_qo, d_q, kQDim, d_a, kBlock, kHid);
                        gemv({L[l].k, L[l].v}, {d_k, d_v}, {kKVDim, kKVDim}, d_a, kBlock, kHid);
                    }
                    sk::df2_norm_rope_qk(d_q, d_k, L[l].qn, L[l].kn, d_rt_blk, d_qn, d_kb, kBlock, kQDim / kHeadDim, kInkKVHeads, kEps, r.st);
                    sk::df2_attention(d_qn, kring[l], vring[l], d_kb, d_v, d_meta, kDf2RingSlots, kWindow, d_part, d_xq, d_xd, r.st, d_tag, d_epoch);
                    k_df2_deplanar<<<dim3((kQDim + 255) / 256, kBlock), 256, 0, r.st>>>(d_xq, d_xd, d_att, kQDim);
                    lin(L[l].o, fmt_qo, d_o, kHid, d_att, kBlock, kQDim);
                    sk::df2_conv(d_o, d_dyn + half, kDyn, L[l].base_a + 2 * kHid, d_h, d_h, kBlock, kHid, 16, r.st);
                    k_ink_rms_norm<<<kBlock, 256, 0, r.st>>>(d_h, L[l].post_ln, d_xn, nullptr, kBlock, kHid);
                    gemv({L[l].mkp}, {d_dyn}, {kDyn}, d_xn, kBlock, kHid);
                    sk::df2_conv(d_xn, d_dyn, kDyn, L[l].base_m, nullptr, d_a, kBlock, kHid, 16, r.st);
                    if (fmt_ff == kFmtBF16) gemv({L[l].g, L[l].u}, {d_g, d_u}, {kFF, kFF}, d_a, kBlock, kHid);
                    else {
                        lin(L[l].g, fmt_ff, d_g, kFF, d_a, kBlock, kHid);
                        lin(L[l].u, fmt_ff, d_u, kFF, d_a, kBlock, kHid);
                    }
                    k_dspark_swiglu<<<(unsigned)(((size_t)kBlock * kFF + 255) / 256), 256, 0, r.st>>>(d_g, d_u, d_act, (size_t)kBlock * kFF);
                    lin(L[l].dn, fmt_ff, d_y, kHid, d_act, kBlock, kFF);
                    sk::df2_conv(d_y, d_dyn + half, kDyn, L[l].base_m + 2 * kHid, d_h, d_h, kBlock, kHid, 16, r.st);
                    k_ink_rms_norm<<<kBlock, 256, 0, r.st>>>(d_h, l + 1 < kLayers ? L[l + 1].in_ln : w_norm, d_xn, nullptr, kBlock, kHid);
                }
                head_rows(d_xn + kHid);
                sk::df2_topk(d_logits, V, nullptr, 7, d_topscratch, d_topval, d_toptok, r.st);
                gemv({w_hsel}, {d_hsel}, {kRank}, d_xn + kHid, 7, kHid);
                ink_df2gr::lattice(d_hsel, d_topval, d_toptok, w_pred, w_succ, d_meta + 1, d_lat, kRank, kSoftcap, r.st);
                ink_df2gr::pack_out(d_toptok, d_lat, df2gr.d_pack, r.st);
            };
            df2gr.run(r.st, rings_.empty(), kring[0], emit_body);
            INK_CK(cudaMemcpyAsync(df2gr.h_pack, df2gr.d_pack, ink_df2gr::kPackBytes, cudaMemcpyDeviceToHost, r.st));
            INK_CK(cudaStreamSynchronize(r.st));
            const int32_t* cand = df2gr.h_tok();
            const float* lat = df2gr.h_lat();
            Df2Tree t;
            const int cap = std::max(2, std::min(std::min(max_nodes, r.tree_cap), ink_trace::df2_mcap()));
            if (ink_trace::df2_tree()) df2_build_tree(cand, lat, 7, anchor_tok, (double)ink_trace::df2_tfix_us() * 1e-3, cap, false, 0, t,
                                                      (double)ink_trace::df2_vfix_us() * 1e-3, (double)ink_trace::df2_vnode_us() * 1e-3);
            else { df2_build_tree(cand, lat, 7, anchor_tok, 0.0, kTreeMax, true, 0, t); t.M = std::min(t.M, cap); }
            out = InkTreeSpec{};
            out.M = t.M;
            for (int i = 0; i < t.M; ++i) {
                out.tok[i] = t.tok[i];
                out.parent[i] = (int8_t)t.parent[i];
                out.depth[i] = (uint8_t)t.depth[i];
            }
            out.build();
            const int lo = std::max(0, apos - (kWindow - 1));
            if (epoch_lo > lo) ++n_short;
            ms_draft += ink_trace::now_ms() - t0;
            return true;
        }
        if (dump) {   // the record head: 8 x int32
            const int32_t hd[8] = {(int32_t)ink_trace::req_counter().load(), apos, anchor_tok, epoch_lo, hi, epoch, ink_trace::df2_tree() ? 1 : 0, 0};
            dump_put(hd, sizeof hd);
        }
        sk::df2_iota_pos(d_pos_blk, apos, kBlock, r.st);
        sk::df2_rope_table_inv(d_pos_blk, kBlock, d_rope_inv, d_rt_blk, r.st);
        const auto& ei = m.tinfo("model.llm.embed.weight");
        k_ink_embed_norm<<<kBlock, 256, 0, r.st>>>(m.d_trunk + ei.off, ei.fmt, (const float*)m.trunk_ptr("model.llm.embed_norm.weight"),
                                                   d_meta + 2, nullptr, nullptr, d_h, kBlock, kHid);
        k_ink_rms_norm<<<kBlock, 256, 0, r.st>>>(d_h, L[0].in_ln, d_xn, nullptr, kBlock, kHid);
        }   // one/gap-async
        const int half = kDyn / 2;   // 288: [side 0: tap 0, tap 1][side 1: tap 0, tap 1], 144 groups each
        for (int l = as_l0; l < as_l1; ++l) {   // one/gap-async: the parent range is 0..kLayers
            gemv({L[l].akp}, {d_dyn}, {kDyn}, d_xn, kBlock, kHid);
            sk::df2_conv(d_xn, d_dyn, kDyn, L[l].base_a, nullptr, d_a, kBlock, kHid, 16, r.st);
            if (fmt_qo == kFmtBF16) gemv({L[l].q, L[l].k, L[l].v}, {d_q, d_k, d_v}, {kQDim, kKVDim, kKVDim}, d_a, kBlock, kHid);
            else {
                lin(L[l].q, fmt_qo, d_q, kQDim, d_a, kBlock, kHid);
                gemv({L[l].k, L[l].v}, {d_k, d_v}, {kKVDim, kKVDim}, d_a, kBlock, kHid);
            }
            sk::df2_norm_rope_qk(d_q, d_k, L[l].qn, L[l].kn, d_rt_blk, d_qn, d_kb, kBlock, kQDim / kHeadDim, kInkKVHeads, kEps, r.st);
            sk::df2_attention(d_qn, kring[l], vring[l], d_kb, d_v, d_meta, kDf2RingSlots, kWindow, d_part, d_xq, d_xd, r.st, d_tag, d_epoch);
            k_df2_deplanar<<<dim3((kQDim + 255) / 256, kBlock), 256, 0, r.st>>>(d_xq, d_xd, d_att, kQDim);
            lin(L[l].o, fmt_qo, d_o, kHid, d_att, kBlock, kQDim);
            sk::df2_conv(d_o, d_dyn + half, kDyn, L[l].base_a + 2 * kHid, d_h, d_h, kBlock, kHid, 16, r.st);
            k_ink_rms_norm<<<kBlock, 256, 0, r.st>>>(d_h, L[l].post_ln, d_xn, nullptr, kBlock, kHid);
            gemv({L[l].mkp}, {d_dyn}, {kDyn}, d_xn, kBlock, kHid);
            sk::df2_conv(d_xn, d_dyn, kDyn, L[l].base_m, nullptr, d_a, kBlock, kHid, 16, r.st);
            if (ink_trace::df2_gemv() && fmt_ff == kFmtSF4 && (kHid & 255) == 0 && (((size_t)kFF * (size_t)(kHid >> 4)) & 7u) == 0u) {   // ink/df2gemv: 1 fused launch
                k_df2_sf4_gu_swiglu<kBlock><<<(kFF + 7) / 8, 128, 0, r.st>>>(L[l].g, L[l].u, d_a, d_act, kBlock, kFF, kHid);
                ink_trace::df2_gemv_ran("sf4_gu_swiglu", kBlock, kFF, kHid);
            } else {
                if (fmt_ff == kFmtBF16) gemv({L[l].g, L[l].u}, {d_g, d_u}, {kFF, kFF}, d_a, kBlock, kHid);
                else {
                    lin(L[l].g, fmt_ff, d_g, kFF, d_a, kBlock, kHid);
                    lin(L[l].u, fmt_ff, d_u, kFF, d_a, kBlock, kHid);
                }
                k_dspark_swiglu<<<(unsigned)(((size_t)kBlock * kFF + 255) / 256), 256, 0, r.st>>>(d_g, d_u, d_act, (size_t)kBlock * kFF);
            }
            lin(L[l].dn, fmt_ff, d_y, kHid, d_act, kBlock, kFF);
            sk::df2_conv(d_y, d_dyn + half, kDyn, L[l].base_m + 2 * kHid, d_h, d_h, kBlock, kHid, 16, r.st);
            k_ink_rms_norm<<<kBlock, 256, 0, r.st>>>(d_h, l + 1 < kLayers ? L[l + 1].in_ln : w_norm, d_xn, nullptr, kBlock, kHid);
            if (dump) dump_rows(d_xn);
        }
        if (as_ph == 1) return true;   // one/gap-async: the launch part ends here (no head, no sync, no tree)
        const int head_v = head_rows(d_xn + kHid);   // ink/df2sl: V_sl when active, else V
        sk::df2_topk(d_logits, head_v, nullptr, 7, d_topscratch, d_topval, d_toptok, r.st);
        if (head_v < V) k_df2_remap_toptok<<<1, 128, 0, r.st>>>(d_toptok, d_sl_ids, 7 * kTopK, head_v);   // ink/df2sl
        gemv({w_hsel}, {d_hsel}, {kRank}, d_xn + kHid, 7, kHid);
        sk::df2_select(d_hsel, d_topval, d_toptok, w_pred, w_succ, kRank, 7, d_meta + 1, d_out_tok, d_out_prob, r.st);   // the upstream walk (one path)
        k_df2_lattice<<<7, 256, 0, r.st>>>(d_hsel, d_topval, d_toptok, w_pred, w_succ, d_meta + 1, d_lat, kRank, kSoftcap);
        INK_CK(cudaMemcpyAsync(h_tok, d_toptok, 7 * kTopK * 4, cudaMemcpyDeviceToHost, r.st));
        INK_CK(cudaMemcpyAsync(h_tok + 7 * kTopK, d_out_tok, 7 * 4, cudaMemcpyDeviceToHost, r.st));
        INK_CK(cudaMemcpyAsync(h_val, d_topval, 7 * kTopK * 4, cudaMemcpyDeviceToHost, r.st));
        INK_CK(cudaMemcpyAsync(h_val + 7 * kTopK, d_lat, 7 * kTopK * kTopK * 4, cudaMemcpyDeviceToHost, r.st));
        INK_CK(cudaMemcpyAsync(h_val + 7 * kTopK + 7 * kTopK * kTopK, d_out_prob, 7 * 4, cudaMemcpyDeviceToHost, r.st));
        INK_CK(cudaStreamSynchronize(r.st));

        const int32_t* cand = h_tok;
        const float* lat = h_val + 7 * kTopK;
        Df2Tree chain, t;
        df2_build_tree(cand, lat, 7, anchor_tok, 0.0, kTreeMax, true, 0, chain);
        bool ne = false;
        for (int i = 0; i < 7; ++i) ne = ne || (chain.tok[1 + i] != h_tok[7 * kTopK + i]);
        if (ne) ++n_sel_ne;   // the host walk over the lattice against the upstream card walk: must be 0
        const int cap = std::max(2, std::min(std::min(max_nodes, r.tree_cap), ink_trace::df2_mcap()));
        if (ink_trace::df2_tree()) df2_build_tree(cand, lat, 7, anchor_tok, (double)ink_trace::df2_tfix_us() * 1e-3, cap, false, 0, t,
                                                  (double)ink_trace::df2_vfix_us() * 1e-3, strata_tc_vnode_ms((double)ink_trace::df2_vnode_us() * 1e-3, apos));   // one/gap-treecost
        else { t = chain; t.M = std::min(t.M, cap); }
        out = InkTreeSpec{};
        out.M = t.M;
        for (int i = 0; i < t.M; ++i) {
            out.tok[i] = t.tok[i];
            out.parent[i] = (int8_t)t.parent[i];
            out.depth[i] = (uint8_t)t.depth[i];
        }
        out.build();
        if (ink_trace::adl3()) { double ee = 0.0; for (int i = 0; i < t.M; ++i) ee += t.joint[i]; const int rs_i = (cur_ring_ >= 0 && cur_ring_ < 64) ? cur_ring_ : 0; last_exp_emit_slot_[rs_i] = ee; }
        if (dump) {
            dump_put(h_tok, (7 * kTopK + 7) * 4);                              // the candidates, the upstream chain
            dump_put(h_val, (7 * kTopK + 7 * kTopK * kTopK + 7) * 4);          // the unary scores, the lattice, the chain probabilities
            const int32_t tm = t.M;
            dump_put(&tm, 4);
            for (int i = 0; i < kTreeMax; ++i) { const int32_t rec[3] = {i < t.M ? t.parent[i] : -2, i < t.M ? t.depth[i] : -1, i < t.M ? t.tok[i] : -1}; dump_put(rec, sizeof rec); }
            std::fflush(dump_fp);
            --dump_left;
        }
        const int lo = std::max(0, apos - (kWindow - 1));
        if (epoch_lo > lo) ++n_short;
        ms_draft += ink_trace::now_ms() - t0;
        return true;
    }

    // one/gap-async (STRATA_ONE_ASYNC, core/one_async.hpp, form TAIL-G1). The parent never calls these functions: as_phase stays 0.
    // as_phase: 0 = the parent draft; 1 = the launch part (the block inputs + the layers 0..as_layers-1, no head, no sync);
    // 2 = the rest after a FULL hit (the layers as_layers..kLayers-1, the head, the sync, the tree). draft_tree sets it back to 0.
    static constexpr int kAsMaxLayers = ink_df2::kLayers;
    static constexpr int kAsChain = ink_df2::kBlock - 1;
    int as_phase = 0, as_layers = 0;
    int as_k_hi = 0, as_k_lo = 0, as_k_writes = 0;
    long long as_k_rows = 0, as_k_skip = 0;
    double as_k_ms = 0.0;
    bool as_no_rollback = false;   // host model only (the negative control of the test); the engine never sets it
    const int32_t* as_chain_tok() const { return h_tok + 7 * ink_df2::kTopK; }                                        // the top-1 chain of the last draft (7 tokens)
    const float* as_chain_prob() const { return h_val + 7 * ink_df2::kTopK + 7 * ink_df2::kTopK * ink_df2::kTopK; }   // its 7 probabilities
    bool as_can(int apos, int n_path) const { return ready && apos > 0 && hi == apos && dump_fp == nullptr && n_path > 0 && n_path <= kDf2CtxRows; }
    // The side work of one guess: the ring rows of the guessed path (taps: n_path compact rows), then the launch part of the next
    // draft. Each launch goes to `side`. The ring rows of a wrong guess do no harm: the parent ingest writes the rows of the real
    // path again at the same slots, and the attention reads only positions below its anchor (dflash2.cu: lo + k < s, tag = position).
    bool as_launch(cudaStream_t side, const InkTapPtrs& taps, int p0, int n_path, bool with_draft, int32_t tok, int layers, int max_nodes) {
        as_k_hi = hi; as_k_lo = epoch_lo; as_k_writes = (int)epoch_writes; as_k_rows = n_ingest_rows; as_k_skip = n_win_skip; as_k_ms = ms_ingest;
        const cudaStream_t keep = r.st;
        r.st = side;
        ingest_taps_from(taps, p0, n_path);
        bool started = false;   // true = the launch part of the next draft is on the side stream
        if (with_draft && layers > 0) {
            InkTreeSpec none{};
            as_layers = std::min(layers, (int)kAsMaxLayers);
            as_phase = 1;
            started = draft_tree(tok, p0 + n_path, max_nodes, none);
            as_phase = 0;
        }
        r.st = keep;
        return started;
    }
    // A miss: the host state of the ring goes back. The caller then runs the parent ingest of the real path.
    void as_rollback() {
        if (as_no_rollback) return;
        hi = as_k_hi; epoch_lo = as_k_lo; epoch_writes = as_k_writes; n_ingest_rows = as_k_rows; n_win_skip = as_k_skip; ms_ingest = as_k_ms;
    }

    void after_step(int M, int n_emit) {
        ++n_steps;
        n_emit_sum += n_emit;
        ++m_hist[std::max(0, std::min(ink_df2::kTreeMax, M))];
        if ((n_steps & 255) == 0) run_rec();
    }

    void run_rec() {
        std::string mh;
        for (int i = 1; i <= 16; ++i) mh += (i > 1 ? "," : "") + std::to_string(m_hist[i]);
        ink_trace::df2_run(n_steps, n_fallback, n_short, n_sel_ne, n_epochs, n_emit_sum, mh.c_str(), ms_draft, ms_ingest, n_ingest_rows, n_ck_save, n_ck_restore, n_ck_miss);
        if (d_xb) ink_trace::df2r4_run(n_gemm_rows, n_gemm_calls, n_ingest_rows);   // ink/df2r4
        if (d_sl_ids) ink_trace::df2_sl_rec("RUN", sl_base_n, (int)sl_ids.size() - sl_base_n, sl_cap, V, "active");   // ink/df2sl
    }

    void free_all() {
        if (ready) { run_rec(); ink_trace::df2ms_run(); }   // ink/df2ms
        auto fr = [](auto*& p) { if (p) { cudaFree((void*)p); p = nullptr; } };
        auto frh = [](auto*& p) { if (p) { cudaFreeHost((void*)p); p = nullptr; } };
        fr(d_w);
        if (!rings_.empty()) {   // ink/msf: free all K resident rings cleanly
            bind_ring(0);
            for (size_t s = 1; s < rings_.size(); ++s) {
                for (int l = 0; l < ink_df2::kLayers; ++l) { fr(rings_[s].kring[l]); fr(rings_[s].vring[l]); }
                fr(rings_[s].d_tag); fr(rings_[s].d_epoch); frh(rings_[s].h_epoch);
            }
            rings_.clear();
            cur_ring_ = 0;
        }
        for (int l = 0; l < ink_df2::kLayers; ++l) { fr(kring[l]); fr(vring[l]); }
        fr(d_tag); fr(d_epoch); fr(d_rope_inv); fr(d_pos_ctx); fr(d_pos_blk); fr(d_meta); fr(d_rt_ctx); fr(d_rt_blk);
        fr(d_x9); fr(d_fcy); fr(d_c); fr(d_kc); fr(d_vc); fr(d_h); fr(d_xn); fr(d_a); fr(d_dyn); fr(d_q); fr(d_k); fr(d_v); fr(d_qn); fr(d_kb);
        fr(d_part); fr(d_xq); fr(d_xd); fr(d_att); fr(d_o); fr(d_g); fr(d_u); fr(d_act); fr(d_y);
        fr(d_logits); fr(d_topscratch); fr(d_topval); fr(d_toptok); fr(d_hsel); fr(d_out_tok); fr(d_out_prob); fr(d_lat);
        frh(h_epoch); frh(h_meta); frh(h_tok); frh(h_val); frh(h_rows);
        frh(h_cb[0]); frh(h_cb[1]);
        fr(d_xb); fr(d_cb); fr(d_fcy_g); fr(d_kc_g); fr(d_vc_g); fr(d_rt_g); fr(d_pos_g);   // ink/df2r4
        fr(d_xq_df2);   // ink/df2gemv
        fr(d_b_pos); fr(d_b_meta); frh(h_b_meta); fr(d_b_rt); fr(d_b_h); fr(d_b_xn); fr(d_b_a); fr(d_b_dyn);   // ink/msf2
        fr(d_b_q); fr(d_b_k); fr(d_b_v); fr(d_b_qn); fr(d_b_kb); fr(d_b_att); fr(d_b_o); fr(d_b_g); fr(d_b_u); fr(d_b_act); fr(d_b_y);
        fr(d_b_head_in); frh(h_b_tok); frh(h_b_val); b_max_k_ = 0;
        df2gr.free_all();   // ink/df2gr: destroy captured graph and 7616 B pack buffers
        fr(d_sl_ids); sl_ids.clear(); sl_in.clear(); sl_base_n = sl_cap = sl_uploaded = 0;   // ink/df2sl
        if (dump_fp) { std::fclose(dump_fp); dump_fp = nullptr; }
        ready = false;
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) (void)cudaDeviceGraphMemTrim(dev);
    }
};

}  // namespace strata::ink
