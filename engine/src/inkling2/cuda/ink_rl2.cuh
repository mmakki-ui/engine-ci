// engine/src/inkling2/cuda/ink_rl2.cuh - ink/rl2 (lever RL2, class A; wf29-read).
// Included inside namespace strata::ink from cuda/ink_moe_cuda.cuh right after k_ink_rl1_fp16tc_t64.
// Bit-identical to k_ink_rl1_fp16tc_t64, k_ink_moe_sf4_mx8_fp16tc, and k_ink_moe_sk_tc<GU, 64>:
//   - Keeps the exact (N_WF=2, N_WN=4) warp/lane mapping for TR=64 and (N_WF=8, N_WN=1) for TR=16.
//   - Replaces FP32-LUT sf4_decode16_h2 with bit-identical __byte_perm sf4_decode16_h2_pd.
//   - Splits SF4 weight decode across all 256 threads (16 weights/thread, 2x uint4 STS.128 stores, 0 4-way STS conflicts).
//   - Double-buffers shared memory (33,280 B <= 48 KiB) to halve __syncthreads() and overlap DRAM loads with MMA.
//   - Skips dead ws.h_f32 stores in SF4 GU when out_buf == nullptr (DN reads ws.h_h16 only).
//   - In S_K TC64, hoists row pointers out of the K loop, uses uint2 STS.64 stores, and double-buffers s_wq/s_aq.
#pragma once

// ---- 1. k_ink_rl2_sf4_t64: 256-thread byte-perm decode + STS.128 + double-buffered TR=64 SF4/MX8 prefill ----
template <bool GU>
__global__ void __launch_bounds__(256, 2) k_ink_rl2_sf4_t64(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const __half* __restrict__ act_h,         // GU: x_h [M, 2304]; DN: h_h [P, 1152]
    const float* __restrict__ topk_w,         // DN only
    float* __restrict__ out_buf,              // GU: nullptr (skip dead h_f32 store) or h_f32; DN: y_pair [P, 2304]
    __half* __restrict__ out_h) {             // GU: h_h [P, 1152]; DN: nullptr
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kWR      = 128;
    constexpr int TR       = 64;
    constexpr int K        = GU ? kInkHidden : kInkInter;       // 2304 or 1152
    constexpr int ROWS_N   = GU ? (2 * kInkInter) : kInkHidden; // 2304
    constexpr int NFB      = ROWS_N / kWR;                      // 18 blocks of 128 rows
    constexpr int N32      = K / 32;                            // 72 (GU) or 36 (DN)
    constexpr int N_WN     = TR / 16;                           // 4 token groups
    constexpr int N_WF     = 8 / N_WN;                          // 2 weight-row groups
    constexpr int W_PER_WF = kWR / N_WF;                        // 64 rows a group
    constexpr int NI       = W_PER_WF / 16;                     // 4 blocks of 16 rows

    __shared__ alignas(16) __half s_w[2][kWR][40];    // 20,480 B
    __shared__ alignas(16) __half s_a[2][TR][40];     // 10,240 B
    __shared__ float              s_wsc[2][kWR][2];   //  2,048 B
    __shared__ int32_t            s_row[TR];          //    256 B
    __shared__ float              s_rw[TR];           //    256 B   (total 33,280 B <= 48 KiB)

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wf   = warp / N_WN;
    const int wn   = warp % N_WN;
    const int nb0  = 16 * wn;
    const int g    = lane >> 2;
    const int tig  = lane & 3;

    const int r_w = tid >> 1;   // 0..127 weight row (2 threads/row)
    const int h_w = tid & 1;    // 0..1   half-block (16 weights/thread)
    const int r_a = tid >> 2;   // 0..63  activation row (4 threads/row = 1 pass for TR=64)
    const int j_a = tid & 3;    // 0..3   8 halves (uint4) per thread

    const int total_tiles = *tb.n_tiles;
    const int nwork = total_tiles * NFB;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[w / NFB];
        const int fb = w % NFB;
        const int e = tl.x;
        const int row0 = tl.y;
        const InkExpertDev ed = experts[e];
        const int fmt = GU ? (int)ed.gu_code : (int)ed.dn_code;
        if (ed.tier > 1 || (fmt != FMT_SF4 && fmt != FMT_MX8)) continue;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;

        const uint8_t* body = sec4_base + ed.body_off;
        float w_outer = 1.0f;
        if (fmt == FMT_SF4) {
            float hdr[4];
            memcpy(hdr, body, 16);
            w_outer = GU ? (hdr[0] / hdr[1]) : (hdr[2] / hdr[3]);
        }

        __syncthreads();
        if (tid < TR) {
            if (tid < nrows) {
                s_row[tid] = GU ? tb.tok_idx[row0 + tid] : (row0 + tid);
                if constexpr (!GU) s_rw[tid] = topk_w[tb.pairs[row0 + tid]];
            } else {
                s_row[tid] = -1;
                if constexpr (!GU) s_rw[tid] = 0.0f;
                uint4* z0 = reinterpret_cast<uint4*>(s_a[0][tid]);
                uint4* z1 = reinterpret_cast<uint4*>(s_a[1][tid]);
                const uint4 zv = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int k = 0; k < 4; ++k) { z0[k] = zv; z1[k] = zv; }
            }
        }
        __syncthreads();

        float acc[NI][2][4] = {};
        const bool on0 = nb0 < nrows;
        const bool on1 = nb0 + 8 < nrows;
        const int a_row_idx = (r_a < nrows) ? s_row[r_a] : 0;
        const __half* act_ptr = act_h + (size_t)a_row_idx * K + j_a * 8;

        const int pr_t = GU ? (2 * (fb * 64 + 8 * (r_w >> 4) + (r_w & 7)) + ((r_w >> 3) & 1))
                            : (fb * kWR + r_w);

        if (fmt == FMT_SF4) {
            constexpr size_t W_P_ROW = K / 2;
            constexpr size_t W_S_ROW = K / 16;
            const uint8_t* base_p = GU ? (body + 16) : (body + ed.dn_off);
            const uint8_t* base_s = base_p + (size_t)ROWS_N * W_P_ROW;
            const uint2* wp8 = reinterpret_cast<const uint2*>(base_p + (size_t)pr_t * W_P_ROW);
            const uint8_t* ws1 = base_s + (size_t)pr_t * W_S_ROW;

            // Prologue: stage k32 = 0 into buffer 0
            {
                const uint2 v0 = wp8[h_w];
                const uint8_t sc0 = ws1[h_w];
                s_wsc[0][r_w][h_w] = e4m3_to_f32(sc0) * w_outer;
                __half2 wh[8];
                sf4_decode16_h2_pd(v0.x, v0.y, wh);
                uint4* dw4 = reinterpret_cast<uint4*>(s_w[0][r_w]) + h_w * 2;
                dw4[0] = *reinterpret_cast<const uint4*>(&wh[0]);
                dw4[1] = *reinterpret_cast<const uint4*>(&wh[4]);
                if (r_a < nrows) {
                    reinterpret_cast<uint4*>(s_a[0][r_a])[j_a] = *reinterpret_cast<const uint4*>(act_ptr);
                }
            }
            __syncthreads();

            for (int k32 = 0; k32 < N32; ++k32) {
                const int cur = k32 & 1;
                const int nxt = cur ^ 1;
                uint2 v_nx = make_uint2(0u, 0u);
                uint8_t s_nx = 0u;
                uint4 a_nx = make_uint4(0u, 0u, 0u, 0u);
                if (k32 + 1 < N32) {
                    v_nx = wp8[(k32 + 1) * 2 + h_w];
                    s_nx = ws1[(k32 + 1) * 2 + h_w];
                    if (r_a < nrows) a_nx = *reinterpret_cast<const uint4*>(act_ptr + (k32 + 1) * 32);
                }

                if (on0) {
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int ko = sub * 16;
                        const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(s_a[cur][nb0 + g] + ko + 2 * tig);
                        const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(s_a[cur][nb0 + g] + ko + 8 + 2 * tig);
                        uint32_t b1_0 = 0u, b1_1 = 0u;
                        if (on1) {
                            b1_0 = *reinterpret_cast<const uint32_t*>(s_a[cur][nb0 + 8 + g] + ko + 2 * tig);
                            b1_1 = *reinterpret_cast<const uint32_t*>(s_a[cur][nb0 + 8 + g] + ko + 8 + 2 * tig);
                        }
#pragma unroll
                        for (int i = 0; i < NI; ++i) {
                            const int wr0 = W_PER_WF * wf + 16 * i + g;
                            const int wr1 = wr0 + 8;
                            const float sc0 = s_wsc[cur][wr0][sub];
                            const float sc1 = s_wsc[cur][wr1][sub];
                            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_w[cur][wr0] + ko + 2 * tig);
                            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_w[cur][wr1] + ko + 2 * tig);
                            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_w[cur][wr0] + ko + 8 + 2 * tig);
                            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_w[cur][wr1] + ko + 8 + 2 * tig);
                            float cv[4] = {};
                            mma_m16n8k16_f16(cv, a0, a1, a2, a3, b0_0, b0_1);
                            acc[i][0][0] = fmaf(sc0, cv[0], acc[i][0][0]);
                            acc[i][0][1] = fmaf(sc0, cv[1], acc[i][0][1]);
                            acc[i][0][2] = fmaf(sc1, cv[2], acc[i][0][2]);
                            acc[i][0][3] = fmaf(sc1, cv[3], acc[i][0][3]);
                            if (on1) {
                                float dv[4] = {};
                                mma_m16n8k16_f16(dv, a0, a1, a2, a3, b1_0, b1_1);
                                acc[i][1][0] = fmaf(sc0, dv[0], acc[i][1][0]);
                                acc[i][1][1] = fmaf(sc0, dv[1], acc[i][1][1]);
                                acc[i][1][2] = fmaf(sc1, dv[2], acc[i][1][2]);
                                acc[i][1][3] = fmaf(sc1, dv[3], acc[i][1][3]);
                            }
                        }
                    }
                }

                if (k32 + 1 < N32) {
                    s_wsc[nxt][r_w][h_w] = e4m3_to_f32(s_nx) * w_outer;
                    __half2 wh[8];
                    sf4_decode16_h2_pd(v_nx.x, v_nx.y, wh);
                    uint4* dw4 = reinterpret_cast<uint4*>(s_w[nxt][r_w]) + h_w * 2;
                    dw4[0] = *reinterpret_cast<const uint4*>(&wh[0]);
                    dw4[1] = *reinterpret_cast<const uint4*>(&wh[4]);
                    if (r_a < nrows) reinterpret_cast<uint4*>(s_a[nxt][r_a])[j_a] = a_nx;
                    __syncthreads();
                }
            }
        } else {
            constexpr size_t W_P_ROW = K;
            constexpr size_t W_S_ROW = K / 32;
            const uint8_t* base_p = GU ? body : (body + ed.dn_off);
            const uint8_t* base_s = base_p + (size_t)ROWS_N * W_P_ROW;
            const uint4* wp16 = reinterpret_cast<const uint4*>(base_p + (size_t)pr_t * W_P_ROW);
            const uint8_t* ws = base_s + (size_t)pr_t * W_S_ROW;

            {
                __half2 wh[8];
                mx8_decode16_h2(wp16[h_w], wh);
                uint4* dw4 = reinterpret_cast<uint4*>(s_w[0][r_w]) + h_w * 2;
                dw4[0] = *reinterpret_cast<const uint4*>(&wh[0]);
                dw4[1] = *reinterpret_cast<const uint4*>(&wh[4]);
                if (h_w == 0) s_wsc[0][r_w][0] = ue8m0_to_f32(ws[0]);
                if (r_a < nrows) reinterpret_cast<uint4*>(s_a[0][r_a])[j_a] = *reinterpret_cast<const uint4*>(act_ptr);
            }
            __syncthreads();

            for (int k32 = 0; k32 < N32; ++k32) {
                const int cur = k32 & 1;
                const int nxt = cur ^ 1;
                uint4 w_nx = make_uint4(0u, 0u, 0u, 0u);
                uint8_t s_nx = 0u;
                uint4 a_nx = make_uint4(0u, 0u, 0u, 0u);
                if (k32 + 1 < N32) {
                    w_nx = wp16[(k32 + 1) * 2 + h_w];
                    if (h_w == 0) s_nx = ws[k32 + 1];
                    if (r_a < nrows) a_nx = *reinterpret_cast<const uint4*>(act_ptr + (k32 + 1) * 32);
                }

                if (on0) {
                    float cv[NI][4] = {}, dv[NI][4] = {};
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int ko = sub * 16;
                        const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(s_a[cur][nb0 + g] + ko + 2 * tig);
                        const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(s_a[cur][nb0 + g] + ko + 8 + 2 * tig);
                        uint32_t b1_0 = 0u, b1_1 = 0u;
                        if (on1) {
                            b1_0 = *reinterpret_cast<const uint32_t*>(s_a[cur][nb0 + 8 + g] + ko + 2 * tig);
                            b1_1 = *reinterpret_cast<const uint32_t*>(s_a[cur][nb0 + 8 + g] + ko + 8 + 2 * tig);
                        }
#pragma unroll
                        for (int i = 0; i < NI; ++i) {
                            const int wr0 = W_PER_WF * wf + 16 * i + g;
                            const int wr1 = wr0 + 8;
                            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_w[cur][wr0] + ko + 2 * tig);
                            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_w[cur][wr1] + ko + 2 * tig);
                            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_w[cur][wr0] + ko + 8 + 2 * tig);
                            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_w[cur][wr1] + ko + 8 + 2 * tig);
                            mma_m16n8k16_f16(cv[i], a0, a1, a2, a3, b0_0, b0_1);
                            if (on1) mma_m16n8k16_f16(dv[i], a0, a1, a2, a3, b1_0, b1_1);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < NI; ++i) {
                        const int wr0 = W_PER_WF * wf + 16 * i + g;
                        const int wr1 = wr0 + 8;
                        const float sc0 = s_wsc[cur][wr0][0];
                        const float sc1 = s_wsc[cur][wr1][0];
                        acc[i][0][0] = fmaf(sc0, cv[i][0], acc[i][0][0]);
                        acc[i][0][1] = fmaf(sc0, cv[i][1], acc[i][0][1]);
                        acc[i][0][2] = fmaf(sc1, cv[i][2], acc[i][0][2]);
                        acc[i][0][3] = fmaf(sc1, cv[i][3], acc[i][0][3]);
                        if (on1) {
                            acc[i][1][0] = fmaf(sc0, dv[i][0], acc[i][1][0]);
                            acc[i][1][1] = fmaf(sc0, dv[i][1], acc[i][1][1]);
                            acc[i][1][2] = fmaf(sc1, dv[i][2], acc[i][1][2]);
                            acc[i][1][3] = fmaf(sc1, dv[i][3], acc[i][1][3]);
                        }
                    }
                }

                if (k32 + 1 < N32) {
                    __half2 wh[8];
                    mx8_decode16_h2(w_nx, wh);
                    uint4* dw4 = reinterpret_cast<uint4*>(s_w[nxt][r_w]) + h_w * 2;
                    dw4[0] = *reinterpret_cast<const uint4*>(&wh[0]);
                    dw4[1] = *reinterpret_cast<const uint4*>(&wh[4]);
                    if (h_w == 0) s_wsc[nxt][r_w][0] = ue8m0_to_f32(s_nx);
                    if (r_a < nrows) reinterpret_cast<uint4*>(s_a[nxt][r_a])[j_a] = a_nx;
                    __syncthreads();
                }
            }
        }

        if (on0) {
            if constexpr (GU) {
#pragma unroll
                for (int i = 0; i < NI; ++i) {
                    const int feat = fb * 64 + (W_PER_WF / 2) * wf + 8 * i + g;
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        if (n == 1 && !on1) break;
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            const int r = nb0 + 8 * n + 2 * tig + c;
                            if (r < nrows) {
                                const float hv = situ_f32(acc[i][n][c], acc[i][n][2 + c]);
                                if (out_buf) out_buf[(size_t)(row0 + r) * kInkInter + feat] = hv;
                                out_h[(size_t)(row0 + r) * kInkInter + feat] = __float2half_rn(fminf(fmaxf(hv, -65504.0f), 65504.0f));
                            }
                        }
                    }
                }
            } else {
                const int rbase = fb * kWR + W_PER_WF * wf;
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            const float sc = s_rw[r];
                            float* dst = out_buf + (size_t)tb.pairs[row0 + r] * kInkHidden;
#pragma unroll
                            for (int i = 0; i < NI; ++i) {
                                dst[rbase + 16 * i + g + 0] = acc[i][n][c] * sc;
                                dst[rbase + 16 * i + g + 8] = acc[i][n][2 + c] * sc;
                            }
                        }
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)act_h; (void)topk_w; (void)out_buf; (void)out_h;
#endif
}

// ---- 2. k_ink_rl2_sf4_t16: 256-thread byte-perm decode + STS.128 + double-buffered TR=16 SF4/MX8 prefill (24 <= M <= 128) ----
template <bool GU>
__global__ void __launch_bounds__(256, 2) k_ink_rl2_sf4_t16(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const __half* __restrict__ act_h,
    const float* __restrict__ topk_w,
    float* __restrict__ out_buf,
    __half* __restrict__ out_h) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kWR    = 128;
    constexpr int TR     = 16;
    constexpr int K      = GU ? kInkHidden : kInkInter;
    constexpr int ROWS_N = GU ? (2 * kInkInter) : kInkHidden;
    constexpr int NFB    = ROWS_N / kWR;
    constexpr int N32    = K / 32;

    __shared__ alignas(16) __half s_w[2][kWR][40];    // 20,480 B
    __shared__ alignas(16) __half s_a[2][TR][40];     //  2,560 B
    __shared__ float              s_wsc[2][kWR][2];   //  2,048 B
    __shared__ int32_t            s_row[TR];          //     64 B
    __shared__ float              s_rw[TR];           //     64 B   (total 25,216 B <= 48 KiB)

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..7 (each warp owns 16 weight rows)
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tig  = lane & 3;
    const int r_w  = tid >> 1;
    const int h_w  = tid & 1;
    const int r_a  = tid >> 2;   // 0..15 active for tid < 64
    const int j_a  = tid & 3;

    const int total_tiles = *tb.n_tiles;
    const int nwork = total_tiles * NFB;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[w / NFB];
        const int fb = w % NFB;
        const int e = tl.x;
        const int row0 = tl.y;
        const InkExpertDev ed = experts[e];
        const int fmt = GU ? (int)ed.gu_code : (int)ed.dn_code;
        if (ed.tier > 1 || (fmt != FMT_SF4 && fmt != FMT_MX8)) continue;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;

        const uint8_t* body = sec4_base + ed.body_off;
        float w_outer = 1.0f;
        if (fmt == FMT_SF4) {
            float hdr[4];
            memcpy(hdr, body, 16);
            w_outer = GU ? (hdr[0] / hdr[1]) : (hdr[2] / hdr[3]);
        }

        __syncthreads();
        if (tid < TR) {
            if (tid < nrows) {
                s_row[tid] = GU ? tb.tok_idx[row0 + tid] : (row0 + tid);
                if constexpr (!GU) s_rw[tid] = topk_w[tb.pairs[row0 + tid]];
            } else {
                s_row[tid] = -1;
                if constexpr (!GU) s_rw[tid] = 0.0f;
                uint4* z0 = reinterpret_cast<uint4*>(s_a[0][tid]);
                uint4* z1 = reinterpret_cast<uint4*>(s_a[1][tid]);
                const uint4 zv = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int k = 0; k < 4; ++k) { z0[k] = zv; z1[k] = zv; }
            }
        }
        __syncthreads();

        float acc[2][4] = {};
        const bool on1 = 8 < nrows;
        const int wr0 = 16 * warp + g;
        const int wr1 = wr0 + 8;
        const bool a_act = (r_a < nrows);
        const __half* act_ptr = a_act ? (act_h + (size_t)s_row[r_a] * K + j_a * 8) : nullptr;
        const int pr_t = GU ? (2 * (fb * 64 + 8 * (r_w >> 4) + (r_w & 7)) + ((r_w >> 3) & 1))
                            : (fb * kWR + r_w);

        if (fmt == FMT_SF4) {
            constexpr size_t W_P_ROW = K / 2;
            constexpr size_t W_S_ROW = K / 16;
            const uint8_t* base_p = GU ? (body + 16) : (body + ed.dn_off);
            const uint8_t* base_s = base_p + (size_t)ROWS_N * W_P_ROW;
            const uint2* wp8 = reinterpret_cast<const uint2*>(base_p + (size_t)pr_t * W_P_ROW);
            const uint8_t* ws1 = base_s + (size_t)pr_t * W_S_ROW;

            {
                const uint2 v0 = wp8[h_w];
                const uint8_t sc0 = ws1[h_w];
                s_wsc[0][r_w][h_w] = e4m3_to_f32(sc0) * w_outer;
                __half2 wh[8];
                sf4_decode16_h2_pd(v0.x, v0.y, wh);
                uint4* dw4 = reinterpret_cast<uint4*>(s_w[0][r_w]) + h_w * 2;
                dw4[0] = *reinterpret_cast<const uint4*>(&wh[0]);
                dw4[1] = *reinterpret_cast<const uint4*>(&wh[4]);
                if (a_act) reinterpret_cast<uint4*>(s_a[0][r_a])[j_a] = *reinterpret_cast<const uint4*>(act_ptr);
            }
            __syncthreads();

            for (int k32 = 0; k32 < N32; ++k32) {
                const int cur = k32 & 1;
                const int nxt = cur ^ 1;
                uint2 v_nx = make_uint2(0u, 0u);
                uint8_t s_nx = 0u;
                uint4 a_nx = make_uint4(0u, 0u, 0u, 0u);
                if (k32 + 1 < N32) {
                    v_nx = wp8[(k32 + 1) * 2 + h_w];
                    s_nx = ws1[(k32 + 1) * 2 + h_w];
                    if (a_act) a_nx = *reinterpret_cast<const uint4*>(act_ptr + (k32 + 1) * 32);
                }

#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ko = sub * 16;
                    const float sc0 = s_wsc[cur][wr0][sub];
                    const float sc1 = s_wsc[cur][wr1][sub];
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_w[cur][wr0] + ko + 2 * tig);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_w[cur][wr1] + ko + 2 * tig);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_w[cur][wr0] + ko + 8 + 2 * tig);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_w[cur][wr1] + ko + 8 + 2 * tig);
                    const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(s_a[cur][g] + ko + 2 * tig);
                    const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(s_a[cur][g] + ko + 8 + 2 * tig);
                    float cv[4] = {};
                    mma_m16n8k16_f16(cv, a0, a1, a2, a3, b0_0, b0_1);
                    acc[0][0] = fmaf(sc0, cv[0], acc[0][0]);
                    acc[0][1] = fmaf(sc0, cv[1], acc[0][1]);
                    acc[0][2] = fmaf(sc1, cv[2], acc[0][2]);
                    acc[0][3] = fmaf(sc1, cv[3], acc[0][3]);
                    if (on1) {
                        const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(s_a[cur][8 + g] + ko + 2 * tig);
                        const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(s_a[cur][8 + g] + ko + 8 + 2 * tig);
                        float dv[4] = {};
                        mma_m16n8k16_f16(dv, a0, a1, a2, a3, b1_0, b1_1);
                        acc[1][0] = fmaf(sc0, dv[0], acc[1][0]);
                        acc[1][1] = fmaf(sc0, dv[1], acc[1][1]);
                        acc[1][2] = fmaf(sc1, dv[2], acc[1][2]);
                        acc[1][3] = fmaf(sc1, dv[3], acc[1][3]);
                    }
                }

                if (k32 + 1 < N32) {
                    s_wsc[nxt][r_w][h_w] = e4m3_to_f32(s_nx) * w_outer;
                    __half2 wh[8];
                    sf4_decode16_h2_pd(v_nx.x, v_nx.y, wh);
                    uint4* dw4 = reinterpret_cast<uint4*>(s_w[nxt][r_w]) + h_w * 2;
                    dw4[0] = *reinterpret_cast<const uint4*>(&wh[0]);
                    dw4[1] = *reinterpret_cast<const uint4*>(&wh[4]);
                    if (a_act) reinterpret_cast<uint4*>(s_a[nxt][r_a])[j_a] = a_nx;
                    __syncthreads();
                }
            }
        } else {
            constexpr size_t W_P_ROW = K;
            constexpr size_t W_S_ROW = K / 32;
            const uint8_t* base_p = GU ? body : (body + ed.dn_off);
            const uint8_t* base_s = base_p + (size_t)ROWS_N * W_P_ROW;
            const uint4* wp16 = reinterpret_cast<const uint4*>(base_p + (size_t)pr_t * W_P_ROW);
            const uint8_t* ws = base_s + (size_t)pr_t * W_S_ROW;

            {
                __half2 wh[8];
                mx8_decode16_h2(wp16[h_w], wh);
                uint4* dw4 = reinterpret_cast<uint4*>(s_w[0][r_w]) + h_w * 2;
                dw4[0] = *reinterpret_cast<const uint4*>(&wh[0]);
                dw4[1] = *reinterpret_cast<const uint4*>(&wh[4]);
                if (h_w == 0) s_wsc[0][r_w][0] = ue8m0_to_f32(ws[0]);
                if (a_act) reinterpret_cast<uint4*>(s_a[0][r_a])[j_a] = *reinterpret_cast<const uint4*>(act_ptr);
            }
            __syncthreads();

            for (int k32 = 0; k32 < N32; ++k32) {
                const int cur = k32 & 1;
                const int nxt = cur ^ 1;
                uint4 w_nx = make_uint4(0u, 0u, 0u, 0u);
                uint8_t s_nx = 0u;
                uint4 a_nx = make_uint4(0u, 0u, 0u, 0u);
                if (k32 + 1 < N32) {
                    w_nx = wp16[(k32 + 1) * 2 + h_w];
                    if (h_w == 0) s_nx = ws[k32 + 1];
                    if (a_act) a_nx = *reinterpret_cast<const uint4*>(act_ptr + (k32 + 1) * 32);
                }

                const float sc0 = s_wsc[cur][wr0][0];
                const float sc1 = s_wsc[cur][wr1][0];
                float cv[4] = {}, dv[4] = {};
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ko = sub * 16;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_w[cur][wr0] + ko + 2 * tig);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_w[cur][wr1] + ko + 2 * tig);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_w[cur][wr0] + ko + 8 + 2 * tig);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_w[cur][wr1] + ko + 8 + 2 * tig);
                    const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(s_a[cur][g] + ko + 2 * tig);
                    const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(s_a[cur][g] + ko + 8 + 2 * tig);
                    mma_m16n8k16_f16(cv, a0, a1, a2, a3, b0_0, b0_1);
                    if (on1) {
                        const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(s_a[cur][8 + g] + ko + 2 * tig);
                        const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(s_a[cur][8 + g] + ko + 8 + 2 * tig);
                        mma_m16n8k16_f16(dv, a0, a1, a2, a3, b1_0, b1_1);
                    }
                }
                acc[0][0] = fmaf(sc0, cv[0], acc[0][0]);
                acc[0][1] = fmaf(sc0, cv[1], acc[0][1]);
                acc[0][2] = fmaf(sc1, cv[2], acc[0][2]);
                acc[0][3] = fmaf(sc1, cv[3], acc[0][3]);
                if (on1) {
                    acc[1][0] = fmaf(sc0, dv[0], acc[1][0]);
                    acc[1][1] = fmaf(sc0, dv[1], acc[1][1]);
                    acc[1][2] = fmaf(sc1, dv[2], acc[1][2]);
                    acc[1][3] = fmaf(sc1, dv[3], acc[1][3]);
                }

                if (k32 + 1 < N32) {
                    __half2 wh[8];
                    mx8_decode16_h2(w_nx, wh);
                    uint4* dw4 = reinterpret_cast<uint4*>(s_w[nxt][r_w]) + h_w * 2;
                    dw4[0] = *reinterpret_cast<const uint4*>(&wh[0]);
                    dw4[1] = *reinterpret_cast<const uint4*>(&wh[4]);
                    if (h_w == 0) s_wsc[nxt][r_w][0] = ue8m0_to_f32(s_nx);
                    if (a_act) reinterpret_cast<uint4*>(s_a[nxt][r_a])[j_a] = a_nx;
                    __syncthreads();
                }
            }
        }

        if constexpr (GU) {
            const int feat = fb * 64 + 8 * warp + g;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                if (n == 1 && !on1) break;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int r = 8 * n + 2 * tig + c;
                    if (r < nrows) {
                        const float hv = situ_f32(acc[n][c], acc[n][2 + c]);
                        if (out_buf) out_buf[(size_t)(row0 + r) * kInkInter + feat] = hv;
                        out_h[(size_t)(row0 + r) * kInkInter + feat] = __float2half_rn(fminf(fmaxf(hv, -65504.0f), 65504.0f));
                    }
                }
            }
        } else {
            const int rbase = fb * kWR + 16 * warp;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                if (n == 1 && !on1) break;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int r = 8 * n + 2 * tig + c;
                    if (r < nrows) {
                        const float sc = s_rw[r];
                        float* dst = out_buf + (size_t)tb.pairs[row0 + r] * kInkHidden;
                        dst[rbase + g + 0] = acc[n][c] * sc;
                        dst[rbase + g + 8] = acc[n][2 + c] * sc;
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)act_h; (void)topk_w; (void)out_buf; (void)out_h;
#endif
}

// ---- 3. k_ink_rl2_sk_tc64: double-buffered INT8 TC S_K prefill (TR=64, hoisted row bases, uint2 STS.64, half barriers) ----
template <bool GU, int FMT>
__device__ __forceinline__ void ink_rl2_sk_stage(
    const uint8_t* const (&row_base)[4],
    const int (&dn_odd)[4],
    int xg, int nrows, int tid, int r_in_w, int lg,
    const InkQ8_1_G64* __restrict__ act_sk,
    const int32_t (&s_row)[64],
    int8_t (&s_wq)[128][80],
    int8_t (&s_aq)[64][80],
    float (&s_wsc)[128],
    float (&s_ad)[64],
    float (&s_as)[64]) {
    constexpr int NG = GU ? (kInkHidden / 64) : (kInkInter / 64);
    constexpr int SB = ink_sb_bytes(FMT);
#pragma unroll
    for (int wave = 0; wave < 4; ++wave) {
        const int row_s = wave * 32 + r_in_w;
        const uint8_t* blk;
        int sg;
        if constexpr (GU) {
            blk = row_base[wave] + (size_t)(xg >> 2) * SB;
            sg  = xg & 3;
        } else {
            const int sub_glob = xg + dn_odd[wave] * 18;
            blk = row_base[wave] + (size_t)(sub_glob >> 2) * SB;
            sg  = sub_glob & 3;
        }
        uint32_t w0, w1;
        sk_unpack8_lane8<FMT>(blk + 6, sg, lg, w0, w1);
        reinterpret_cast<uint2*>(s_wq[row_s])[lg] = make_uint2(w0, w1);
        if (lg == 0) s_wsc[row_s] = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + sg] * (1.0f / 255.0f));
    }
    if (tid < nrows * 2) {
        const int r = tid >> 1;
        const int h = tid & 1;
        const InkQ8_1_G64& xb = act_sk[(size_t)s_row[r] * NG + xg];
        const uint4* src = reinterpret_cast<const uint4*>(xb.qs + h * 32);
        uint4* dst = reinterpret_cast<uint4*>(s_aq[r] + h * 32);
        dst[0] = src[0]; dst[1] = src[1];
        if (h == 0) { s_ad[r] = xb.d; s_as[r] = xb.s; }
    }
}

template <bool GU, int FMT>
__device__ __forceinline__ void ink_rl2_sk_kloop(
    const uint8_t* __restrict__ body,
    uint64_t dn_off,
    int fb,
    int nrows,
    int tid, int wf, int nb0, int g, int tig,
    bool on0, bool on1,
    const InkQ8_1_G64* __restrict__ act_sk,
    const int32_t (&s_row)[64],
    int8_t (&s_wq)[2][128][80],
    int8_t (&s_aq)[2][64][80],
    float (&s_wsc)[2][128],
    float (&s_ad)[2][64],
    float (&s_as)[2][64],
    float (&acc)[4][2][4]) {
    constexpr int kWR      = 128;
    constexpr int NG       = GU ? (kInkHidden / 64) : (kInkInter / 64);
    constexpr int W_PER_WF = 64;
    constexpr int NI       = 4;
    constexpr int SB       = ink_sb_bytes(FMT);
    constexpr float HALF   = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);
    constexpr size_t row_b = 9ull * (size_t)SB;

    const uint8_t* gu_base = body + kInkInter * 2;
    const int r_in_w = tid >> 3;
    const int lg     = tid & 7;

    // Hoist physical row pointers out of the NG K-loop
    const uint8_t* row_base[4];
    int dn_odd[4];
#pragma unroll
    for (int wave = 0; wave < 4; ++wave) {
        const int row_s = wave * 32 + r_in_w;
        const int phys_row = GU ? (2 * (fb * 64 + 8 * (row_s >> 4) + (row_s & 7)) + ((row_s >> 3) & 1))
                                : (fb * kWR + row_s);
        if constexpr (GU) {
            row_base[wave] = gu_base + (size_t)phys_row * row_b;
            dn_odd[wave] = 0;
        } else {
            row_base[wave] = body + dn_off + (size_t)(phys_row >> 1) * row_b;
            dn_odd[wave] = phys_row & 1;
        }
    }

    ink_rl2_sk_stage<GU, FMT>(row_base, dn_odd, 0, nrows, tid, r_in_w, lg, act_sk, s_row, s_wq[0], s_aq[0], s_wsc[0], s_ad[0], s_as[0]);
    __syncthreads();

    for (int xg = 0; xg < NG; ++xg) {
        const int cur = xg & 1;
        const int nxt = cur ^ 1;
        if (on0) {
            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(s_aq[cur][nb0 + g] + 4 * tig);
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(s_aq[cur][nb0 + g] + 16 + 4 * tig);
            const uint32_t b0_2 = *reinterpret_cast<const uint32_t*>(s_aq[cur][nb0 + g] + 32 + 4 * tig);
            const uint32_t b0_3 = *reinterpret_cast<const uint32_t*>(s_aq[cur][nb0 + g] + 48 + 4 * tig);
            uint32_t b1_0 = 0, b1_1 = 0, b1_2 = 0, b1_3 = 0;
            if (on1) {
                b1_0 = *reinterpret_cast<const uint32_t*>(s_aq[cur][nb0 + 8 + g] + 4 * tig);
                b1_1 = *reinterpret_cast<const uint32_t*>(s_aq[cur][nb0 + 8 + g] + 16 + 4 * tig);
                b1_2 = *reinterpret_cast<const uint32_t*>(s_aq[cur][nb0 + 8 + g] + 32 + 4 * tig);
                b1_3 = *reinterpret_cast<const uint32_t*>(s_aq[cur][nb0 + 8 + g] + 48 + 4 * tig);
            }
            const float xd00 = s_ad[cur][nb0 + 2 * tig + 0], xs00 = s_as[cur][nb0 + 2 * tig + 0];
            const float xd01 = s_ad[cur][nb0 + 2 * tig + 1], xs01 = s_as[cur][nb0 + 2 * tig + 1];
            const float xd10 = on1 ? s_ad[cur][nb0 + 8 + 2 * tig + 0] : 0.0f;
            const float xs10 = on1 ? s_as[cur][nb0 + 8 + 2 * tig + 0] : 0.0f;
            const float xd11 = on1 ? s_ad[cur][nb0 + 8 + 2 * tig + 1] : 0.0f;
            const float xs11 = on1 ? s_as[cur][nb0 + 8 + 2 * tig + 1] : 0.0f;
#pragma unroll
            for (int i = 0; i < NI; ++i) {
                const int wr0 = W_PER_WF * wf + 16 * i + g;
                const int wr1 = wr0 + 8;
                const float eff0 = s_wsc[cur][wr0];
                const float eff1 = s_wsc[cur][wr1];
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_wq[cur][wr0] + 4 * tig);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_wq[cur][wr1] + 4 * tig);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_wq[cur][wr0] + 16 + 4 * tig);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_wq[cur][wr1] + 16 + 4 * tig);
                const uint32_t a4 = *reinterpret_cast<const uint32_t*>(s_wq[cur][wr0] + 32 + 4 * tig);
                const uint32_t a5 = *reinterpret_cast<const uint32_t*>(s_wq[cur][wr1] + 32 + 4 * tig);
                const uint32_t a6 = *reinterpret_cast<const uint32_t*>(s_wq[cur][wr0] + 48 + 4 * tig);
                const uint32_t a7 = *reinterpret_cast<const uint32_t*>(s_wq[cur][wr1] + 48 + 4 * tig);
                int32_t cv[4] = {};
                mma_m16n8k32_s8(cv, a0, a1, a2, a3, b0_0, b0_1);
                mma_m16n8k32_s8(cv, a4, a5, a6, a7, b0_2, b0_3);
                if constexpr (HAS_HALF) {
                    acc[i][0][0] = fmaf(eff0, xd00 * (float)cv[0] - HALF * xs00, acc[i][0][0]);
                    acc[i][0][1] = fmaf(eff0, xd01 * (float)cv[1] - HALF * xs01, acc[i][0][1]);
                    acc[i][0][2] = fmaf(eff1, xd00 * (float)cv[2] - HALF * xs00, acc[i][0][2]);
                    acc[i][0][3] = fmaf(eff1, xd01 * (float)cv[3] - HALF * xs01, acc[i][0][3]);
                } else {
                    acc[i][0][0] = fmaf(eff0, xd00 * (float)cv[0], acc[i][0][0]);
                    acc[i][0][1] = fmaf(eff0, xd01 * (float)cv[1], acc[i][0][1]);
                    acc[i][0][2] = fmaf(eff1, xd00 * (float)cv[2], acc[i][0][2]);
                    acc[i][0][3] = fmaf(eff1, xd01 * (float)cv[3], acc[i][0][3]);
                }
                if (on1) {
                    int32_t dv[4] = {};
                    mma_m16n8k32_s8(dv, a0, a1, a2, a3, b1_0, b1_1);
                    mma_m16n8k32_s8(dv, a4, a5, a6, a7, b1_2, b1_3);
                    if constexpr (HAS_HALF) {
                        acc[i][1][0] = fmaf(eff0, xd10 * (float)dv[0] - HALF * xs10, acc[i][1][0]);
                        acc[i][1][1] = fmaf(eff0, xd11 * (float)dv[1] - HALF * xs11, acc[i][1][1]);
                        acc[i][1][2] = fmaf(eff1, xd10 * (float)dv[2] - HALF * xs10, acc[i][1][2]);
                        acc[i][1][3] = fmaf(eff1, xd11 * (float)dv[3] - HALF * xs11, acc[i][1][3]);
                    } else {
                        acc[i][1][0] = fmaf(eff0, xd10 * (float)dv[0], acc[i][1][0]);
                        acc[i][1][1] = fmaf(eff0, xd11 * (float)dv[1], acc[i][1][1]);
                        acc[i][1][2] = fmaf(eff1, xd10 * (float)dv[2], acc[i][1][2]);
                        acc[i][1][3] = fmaf(eff1, xd11 * (float)dv[3], acc[i][1][3]);
                    }
                }
            }
        }
        if (xg + 1 < NG) {
            ink_rl2_sk_stage<GU, FMT>(row_base, dn_odd, xg + 1, nrows, tid, r_in_w, lg, act_sk, s_row, s_wq[nxt], s_aq[nxt], s_wsc[nxt], s_ad[nxt], s_as[nxt]);
            __syncthreads();
        }
    }
}

template <bool GU>
__global__ void __launch_bounds__(256, 2) k_ink_rl2_sk_tc64(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ act_sk,
    const float* __restrict__ topk_w,
    float* __restrict__ out_buf) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kWR      = 128;
    constexpr int TR       = 64;
    constexpr int ROWS_N   = GU ? (2 * kInkInter) : kInkHidden;
    constexpr int NFB      = ROWS_N / kWR;
    constexpr int N_WN     = 4;
    constexpr int W_PER_WF = 64;
    constexpr int NI       = 4;

    __shared__ alignas(16) int8_t s_wq[2][kWR][80];   // 20,480 B
    __shared__ alignas(16) int8_t s_aq[2][TR][80];    // 10,240 B
    __shared__ float              s_wsc[2][kWR];      //  1,024 B
    __shared__ float              s_ad[2][TR];        //    512 B
    __shared__ float              s_as[2][TR];        //    512 B
    __shared__ int32_t            s_row[TR];          //    256 B
    __shared__ float              s_rw[TR];           //    256 B   (total 33,280 B <= 48 KiB)

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wf   = warp / N_WN;
    const int wn   = warp % N_WN;
    const int nb0  = 16 * wn;
    const int g    = lane >> 2;
    const int tig  = lane & 3;

    const int total_tiles = *tb.n_tiles;
    const int nwork = total_tiles * NFB;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[w / NFB];
        const int fb = w % NFB;
        const int e = tl.x;
        const int row0 = tl.y;
        const InkExpertDev ed = experts[e];
        const int fmt = GU ? (int)ed.gu_code : (int)ed.dn_code;
        if (ed.tier > 1 || fmt == FMT_SF4 || fmt == FMT_MX8) continue;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;

        const uint8_t* body = sec4_base + ed.body_off;

        __syncthreads();
        if (tid < TR) {
            if (tid < nrows) {
                s_row[tid] = GU ? tb.tok_idx[row0 + tid] : (row0 + tid);
                if constexpr (!GU) s_rw[tid] = topk_w[tb.pairs[row0 + tid]];
            } else {
                s_row[tid] = -1;
                s_ad[0][tid] = 0.0f; s_as[0][tid] = 0.0f;
                s_ad[1][tid] = 0.0f; s_as[1][tid] = 0.0f;
                if constexpr (!GU) s_rw[tid] = 0.0f;
                uint4* z0 = reinterpret_cast<uint4*>(s_aq[0][tid]);
                uint4* z1 = reinterpret_cast<uint4*>(s_aq[1][tid]);
                const uint4 zv = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int k = 0; k < 4; ++k) { z0[k] = zv; z1[k] = zv; }
            }
        }
        __syncthreads();

        float acc[NI][2][4] = {};
        const bool on0 = nb0 < nrows;
        const bool on1 = nb0 + 8 < nrows;

        switch (fmt) {
            case FMT_S2_K: ink_rl2_sk_kloop<GU, FMT_S2_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S3_K: ink_rl2_sk_kloop<GU, FMT_S3_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S4_K: ink_rl2_sk_kloop<GU, FMT_S4_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S5_K: ink_rl2_sk_kloop<GU, FMT_S5_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S6_K: ink_rl2_sk_kloop<GU, FMT_S6_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S8_K: ink_rl2_sk_kloop<GU, FMT_S8_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S1_5: ink_rl2_sk_kloop<GU, FMT_S1_5>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            default: break;
        }

        if (on0) {
            if constexpr (GU) {
                const int fbase = fb * 64 + (W_PER_WF / 2) * wf;
                float inv_sq[NI];
#pragma unroll
                for (int i = 0; i < NI; ++i) {
                    const int feat = fbase + 8 * i + g;
                    inv_sq[i] = 1.0f / f16_to_f32(ld16_u(body + feat * 2));
                }
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            float* dst = out_buf + (size_t)(row0 + r) * kInkInter;
#pragma unroll
                            for (int i = 0; i < NI; ++i) {
                                dst[fbase + 8 * i + g] = situ_f32(acc[i][n][c], acc[i][n][2 + c]) * inv_sq[i];
                            }
                        }
                    }
                }
            } else {
                const int rbase = fb * kWR + W_PER_WF * wf;
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            const float sc = s_rw[r];
                            float* dst = out_buf + (size_t)tb.pairs[row0 + r] * kInkHidden;
#pragma unroll
                            for (int i = 0; i < NI; ++i) {
                                dst[rbase + 16 * i + g + 0] = acc[i][n][c] * sc;
                                dst[rbase + 16 * i + g + 8] = acc[i][n][2 + c] * sc;
                            }
                        }
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)act_sk; (void)topk_w; (void)out_buf;
#endif
}

// ---- Host launch helpers (carveout + one-time RUN record per kind) ----
inline void ink_rl2_note_run(int bit, const char* kind, int M, int tr, const void* fn) {
    static std::atomic<int> seen{0};
    if ((seen.fetch_or(bit) & bit) == 0) {
        cudaFuncAttributes a{};
        const bool ok = cudaFuncGetAttributes(&a, fn) == cudaSuccess;
        if (!ok) (void)cudaGetLastError();
        ink_trace::rl2_ran(kind, M, tr, ok ? a.numRegs : -1, ok ? (int)a.localSizeBytes : -1);
    }
}

inline void ink_rl2_launch_sf4_t64(
    cudaStream_t st, unsigned grid64,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const float* x_f32, uint16_t* x_h16, uint16_t* h_h16,
    const float* topk_w, float* y_pair, int M) {
    static std::atomic<bool> carve{false};
    if (!carve.exchange(true)) {
        (void)cudaFuncSetAttribute((const void*)k_ink_rl2_sf4_t64<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute((const void*)k_ink_rl2_sf4_t64<false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void)cudaGetLastError();
    }
    const size_t nx = (size_t)M * kInkHidden;
    k_ink_rl1_f2h<<<(unsigned)((nx / 4 + 255) / 256), 256, 0, st>>>(x_f32, reinterpret_cast<__half*>(x_h16), nx);
    k_ink_rl2_sf4_t64<true><<<grid64, 256, 0, st>>>(sec4_base, experts, tb, reinterpret_cast<const __half*>(x_h16), nullptr, nullptr, reinterpret_cast<__half*>(h_h16));
    k_ink_rl2_sf4_t64<false><<<grid64, 256, 0, st>>>(sec4_base, experts, tb, reinterpret_cast<const __half*>(h_h16), topk_w, y_pair, nullptr);
    ink_rl2_note_run(1, "sf4_t64", M, 64, (const void*)k_ink_rl2_sf4_t64<true>);
}

inline void ink_rl2_launch_sf4_t16(
    cudaStream_t st, unsigned grid16,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const float* x_f32, uint16_t* x_h16, uint16_t* h_h16,
    const float* topk_w, float* y_pair, int M) {
    static std::atomic<bool> carve{false};
    if (!carve.exchange(true)) {
        (void)cudaFuncSetAttribute((const void*)k_ink_rl2_sf4_t16<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute((const void*)k_ink_rl2_sf4_t16<false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void)cudaGetLastError();
    }
    const size_t nx = (size_t)M * kInkHidden;
    k_ink_rl1_f2h<<<(unsigned)((nx / 4 + 255) / 256), 256, 0, st>>>(x_f32, reinterpret_cast<__half*>(x_h16), nx);
    k_ink_rl2_sf4_t16<true><<<grid16, 256, 0, st>>>(sec4_base, experts, tb, reinterpret_cast<const __half*>(x_h16), nullptr, nullptr, reinterpret_cast<__half*>(h_h16));
    k_ink_rl2_sf4_t16<false><<<grid16, 256, 0, st>>>(sec4_base, experts, tb, reinterpret_cast<const __half*>(h_h16), topk_w, y_pair, nullptr);
    ink_rl2_note_run(2, "sf4_t16", M, 16, (const void*)k_ink_rl2_sf4_t16<true>);
}

inline void ink_rl2_launch_sk_tc64(
    cudaStream_t st, unsigned grid64,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const InkQ8_1_G64* xq_sk, InkQ8_1_G64* hq_sk, float* h_f32,
    const float* topk_w, float* y_pair, int M, int P) {
    static std::atomic<bool> carve{false};
    if (!carve.exchange(true)) {
        (void)cudaFuncSetAttribute((const void*)k_ink_rl2_sk_tc64<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute((const void*)k_ink_rl2_sk_tc64<false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void)cudaGetLastError();
    }
    k_ink_rl2_sk_tc64<true><<<grid64, 256, 0, st>>>(sec4_base, experts, tb, xq_sk, nullptr, h_f32);
    const int nblk_h = P * (kInkInter / 64);
    k_ink_quant_q8_1<<<(nblk_h + 7) / 8, 256, 0, st>>>(h_f32, hq_sk, P, kInkInter);
    k_ink_rl2_sk_tc64<false><<<grid64, 256, 0, st>>>(sec4_base, experts, tb, hq_sk, topk_w, y_pair);
    ink_rl2_note_run(4, "sk_tc64", M, 64, (const void*)k_ink_rl2_sk_tc64<true>);
}
