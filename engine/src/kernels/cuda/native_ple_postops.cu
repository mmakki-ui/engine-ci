// Arithmetic adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// src/models/qwen4exp.cpp and ggml-cuda/{reduce_rows.cuh,sumrows.cu,unary.cu}.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/native_gr_norm.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

// U-B3b-3 (Conflict C4): no model dimension is compiled into this file. N (n_embd), H (hc), D = N * H, the conv kernel K, the
// history length HIST and the epsilon come from the NativePleGeom of the call (the model facts m.hidden_size, m.hc.count,
// m.ple.conv_kernel, (m.ple.conv_kernel - 1) * m.ple.ngram_size, m.rms_eps). The arithmetic of every element is the same
// sequence of operations as before (checked bit for bit against the compiled shape by tests/one/b3b3cuda).
namespace strata::kernels {
namespace {
__device__ float warp_sum(float x) {
    for (int offset = 16; offset; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}
// One block per (token, stream) row of N values; 512 threads. SUM_ROWS keeps one partial per 512 columns (a thread owns the
// columns d = tid, tid + 512, ...) and adds them in column order, each product a materialized MUL (never a dot FMA). The
// partials are zero outside the row, so this loop is the old eight-slot sum for any N.
__global__ void gate_kernel(const float* key, const float* query, float* gate, float scale, int N) {
    float sum = 0;
    for (int d = threadIdx.x; d < N; d += 512) sum += __fmul_rn(key[blockIdx.x * (size_t) N + d], query[blockIdx.x * (size_t) N + d]);
    __shared__ float partials[32];
    sum = warp_sum(sum);
    const int lane = threadIdx.x % 32;
    if (!lane) partials[threadIdx.x / 32] = sum;
    __syncthreads();
    sum = lane < 16 ? partials[lane] : 0.0f;
    sum = warp_sum(sum);
    if (threadIdx.x == 0) {
        const float s = __fmaf_rn(scale, sum, 0.0f); // ggml SCALE's zero bias
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sign = float((s > 0.0f) - (s < 0.0f));
        gate[blockIdx.x] = 1.0f / (1.0f + expf(-__fmul_rn(sign, mag)));
    }
}
__global__ void broadcast_kernel(const float* value, const float* gate, float* gated, int N, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) gated[i] = __fmul_rn(value[i % N], gate[i / N]);
}
// the dilated conv of one token: taps HIST, HIST - dil, ... tokens back from the history, the last tap this token's normalized row
__global__ void conv_residual_kernel(const float* history, const float* normalized,
                                    const uint16_t* weights, const float* hidden,
                                    const float* gated, float* conv, float* result, int D, int K, int HIST, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float sum = 0;
    for (int k = 0; k < K; ++k) {
        const float x = k == K - 1 ? normalized[c] : history[(size_t) c * HIST + dil * k];
        const float w = __half2float(__ushort_as_half(weights[(size_t) c * K + k]));
        const float term = __fmul_rn(x, w);
        sum = k == 0 ? term : __fadd_rn(sum, term);
    }
    const float activation = sum / (1.0f + expf(-sum));
    conv[c] = activation;
    // Exact hidden/result alias is safe: each thread owns one element.
    result[c] = __fadd_rn(hidden[c], __fadd_rn(gated[c], activation));
}
// ---- the batch: T tokens, the same arithmetic per element as the kernels above
// weighted_rms_norm (native_gr_norm.cu) with the gamma row repeating every H rows (one token's H groups). The column count is a
// RUN-TIME divisor, as weighted_rms_norm<BlockSize> (native_gr_rms_norm_weighted, the per-token path) divides: under
// --use_fast_math a division by a constant may become a multiplication by its rounded reciprocal, which is not bitwise the
// run-time division. BlockSize follows native_gr_rms_norm_weighted (256 below 1024 columns, else 1024), so the sum order
// of the partial sums is that of the per-token path for every N.
__device__ float norm_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}
template <int BlockSize>
__global__ void rms_rep_rt_kernel(const float* __restrict__ input, const float* __restrict__ gamma,
                                  float* __restrict__ output, int n_cols, float epsilon, int H) {
    const int tid = threadIdx.x;
    const size_t row_offset = size_t(blockIdx.x) * n_cols;
    input += row_offset;
    output += row_offset;
    gamma += size_t(blockIdx.x % H) * n_cols;
    float partial = 0.0f;
    for (int col = tid; col < n_cols; col += BlockSize) {
        const float value = input[col];
        partial += value * value;
    }
    __shared__ float sums[32];
    partial = norm_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < BlockSize / 32) partial = sums[lane];
    partial = norm_warp_sum(partial);
    const float mean = partial / n_cols;
    const float scale = rsqrtf(mean + epsilon);
    for (int col = tid; col < n_cols; col += BlockSize) output[col] = scale * input[col] * gamma[col];
}
__global__ void broadcast_batch_kernel(const float* value, const float* gate, float* gated, int T, int N, int H) {
    const size_t D = size_t(N) * H;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * D) return;
    const size_t t = i / D, d = i % D;
    gated[i] = __fmul_rn(value[t * N + d % N], gate[t * H + d / N]);
}
// the dilated conv (taps HIST, HIST - dil, ... tokens back and this one) and the residual; a tap before the chunk reads the history
__global__ void conv_residual_batch_kernel(const float* history, const float* normalized, const uint16_t* weights,
                                           float* hidden, const float* gated, int T, int D, int K, int HIST, int dil) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * D) return;
    const int t = int(i / D), c = int(i % D);
    float sum = 0;
    for (int k = 0; k < K; ++k) {
        const int p = t - HIST + dil * k;        // the token this tap reads (k == K - 1: this one)
        const float x = p >= 0 ? normalized[size_t(p) * D + c] : history[size_t(c) * HIST + (HIST + p)];
        const float wk = __half2float(__ushort_as_half(weights[size_t(c) * K + k]));
        const float term = __fmul_rn(x, wk);
        sum = k == 0 ? term : __fadd_rn(sum, term);
    }
    const float activation = sum / (1.0f + expf(-sum));
    hidden[i] = __fadd_rn(hidden[i], __fadd_rn(gated[i], activation));
}
// the history after the chunk: the last HIST normalized rows (older ones from the history when T < HIST). In place: a thread owns
// one channel and writes rows in ascending order; row r reads the history row T + r > r (T >= 1), which no earlier write touched.
__global__ void history_batch_kernel(float* history, const float* normalized, int T, int D, int HIST) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    for (int r = 0; r < HIST; ++r) {
        const int p = T - HIST + r;
        history[size_t(c) * HIST + r] = p >= 0 ? normalized[size_t(p) * D + c] : history[size_t(c) * HIST + (T + r)];
    }
}

// history_batch_kernel that also writes the history after each of the T tokens (`snap`, T x HIST x D): pure copies,
// the values T history advances (ple_history_advance) leave. The snapshots read the history as it was before the chunk (it is
// written only by the last loop), so a rejected draft token restores `snap[t]` bit for bit.
__global__ void history_batch_snap_kernel(float* history, const float* normalized, int T, float* snap, int D, int HIST) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    for (int t = 0; t < T; ++t) {
        float* out = snap + size_t(t) * HIST * D + size_t(c) * HIST;
        for (int r = 0; r < HIST; ++r) {
            const int p = r + t + 1 - HIST;      // after t + 1 advances row r holds token p, or an older row
            out[r] = p >= 0 ? normalized[size_t(p) * D + c] : history[size_t(c) * HIST + (r + t + 1)];
        }
    }
    for (int r = 0; r < HIST; ++r) {
        const int p = r + T - HIST;
        history[size_t(c) * HIST + r] = p >= 0 ? normalized[size_t(p) * D + c] : history[size_t(c) * HIST + (r + T)];
    }
}

struct Span { const void* p; size_t bytes; size_t alignment; };
bool overlaps(Span a, Span b) {
    const auto x = reinterpret_cast<uintptr_t>(a.p), y = reinterpret_cast<uintptr_t>(b.p);
    return x < y + b.bytes && y < x + a.bytes;
}
void validate(Span span) {
    const auto p = reinterpret_cast<uintptr_t>(span.p);
    if (!p || p % span.alignment || p > std::numeric_limits<uintptr_t>::max() - span.bytes)
        throw std::invalid_argument("native PLE postops require nonnull aligned bounded spans");
}
void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(std::string("native PLE postops launch: ") + cudaGetErrorString(error));
}
void require_geom(const NativePleGeom& g) {
    std::string err;
    if (!native_ple_geom_valid(g, err)) throw std::invalid_argument("native PLE postops geometry: " + err);
}
// the grouped norm of `rows` rows of N columns, gamma row = row % H (one launch for T tokens)
void rms_rep(const float* in, const float* gamma, float* out, unsigned rows, const NativePleGeom& g, cudaStream_t st) {
    if (g.n_embd < 1024) rms_rep_rt_kernel<256><<<rows, 256, 0, st>>>(in, gamma, out, g.n_embd, g.rms_eps, g.hc);
    else rms_rep_rt_kernel<1024><<<rows, 1024, 0, st>>>(in, gamma, out, g.n_embd, g.rms_eps, g.hc);
}
unsigned blocks_for(size_t n) { return unsigned((n + 255) / 256); }
} // namespace

void native_ple_postops(const NativePleGeom& g, const float* projected_key, const float* hidden,
                        const float* value, const float* history,
                        const PleWeights& w, const NativePlePostopsBuffers& b, void* stream) {
    if (!stream) throw std::invalid_argument("native PLE postops require an explicit stream");
    require_geom(g);
    const size_t N = (size_t) g.n_embd, H = (size_t) g.hc, D = N * H, HISTORY = (size_t) g.history_len, K = (size_t) g.conv_kernel;
    const Span inputs[] = {{projected_key,D*4,4}, {hidden,D*4,4}, {value,N*4,4},
        {history,HISTORY*D*4,4}, {w.norm_key,D*4,4}, {w.norm_query,D*4,4},
        {w.norm_conv,D*4,4}, {w.conv1d_f16,K*D*2,2}};
    const Span outputs[] = {{b.key,D*4,4}, {b.query,D*4,4}, {b.gate,H*4,4},
        {b.gated,D*4,4}, {b.normalized,D*4,4}, {b.conv,D*4,4}, {b.result,D*4,4}};
    for (const auto& span : inputs) validate(span);
    for (const auto& span : outputs) validate(span);
    for (size_t i = 0; i < 7; ++i) {
        for (size_t j = 0; j < 8; ++j)
            if (!(i == 6 && j == 1 && b.result == hidden) && overlaps(outputs[i], inputs[j]))
                throw std::invalid_argument("native PLE postops output overlaps an input or weight");
        for (size_t j = i + 1; j < 7; ++j)
            if (!(i == 1 && j == 4 && b.query == b.normalized) && overlaps(outputs[i], outputs[j]))
                throw std::invalid_argument("native PLE postops writable spans overlap");
    }
    native_gr_rms_norm_weighted(projected_key,w.norm_key,b.key,g.n_embd,g.hc,g.rms_eps,stream);
    native_gr_rms_norm_weighted(hidden,w.norm_query,b.query,g.n_embd,g.hc,g.rms_eps,stream);
    auto st = static_cast<cudaStream_t>(stream);
    gate_kernel<<<g.hc,512,0,st>>>(b.key,b.query,b.gate,1.0f / std::sqrt(float(g.n_embd)),g.n_embd);
    broadcast_kernel<<<blocks_for(D),256,0,st>>>(value,b.gate,b.gated,g.n_embd,(int) D);
    launch_check();
    native_gr_rms_norm_weighted(b.gated,w.norm_conv,b.normalized,g.n_embd,g.hc,g.rms_eps,stream);
    conv_residual_kernel<<<blocks_for(D),256,0,st>>>(history,b.normalized,w.conv1d_f16,hidden,b.gated,b.conv,b.result,
                                                     (int) D,g.conv_kernel,g.history_len,g.dilation());
    launch_check();
}

void native_ple_postops(const float* projected_key, const float* hidden,
                        const float* value, const float* history,
                        const PleWeights& w, const NativePlePostopsBuffers& b, void* stream) {
    native_ple_postops(NativePleGeom{}, projected_key, hidden, value, history, w, b, stream);
}

void native_ple_postops_batch(const NativePleGeom& g, float* key, float* hidden, const float* value, float* history,
                              const PleWeights& w, float* query_norm, float* gated, float* gate, int T, void* stream) {
    if (!stream || T <= 0 || !key || !hidden || !value || !history || !query_norm || !gated || !gate)
        throw std::invalid_argument("native PLE postops batch: null input or empty batch");
    require_geom(g);
    auto st = static_cast<cudaStream_t>(stream);
    const size_t D = size_t(g.n_embd) * g.hc;
    const unsigned rows = unsigned(T) * unsigned(g.hc);
    const unsigned blocks = blocks_for(size_t(T) * D);
    rms_rep(key, w.norm_key, key, rows, g, st);
    rms_rep(hidden, w.norm_query, query_norm, rows, g, st);
    gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(g.n_embd)), g.n_embd);
    broadcast_batch_kernel<<<blocks, 256, 0, st>>>(value, gate, gated, T, g.n_embd, g.hc);
    rms_rep(gated, w.norm_conv, query_norm, rows, g, st);
    conv_residual_batch_kernel<<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T, (int) D,
                                                       g.conv_kernel, g.history_len, g.dilation());
    history_batch_kernel<<<blocks_for(D), 256, 0, st>>>(history, query_norm, T, (int) D, g.history_len);
    launch_check();
}

void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gated, float* gate, int T, void* stream) {
    native_ple_postops_batch(NativePleGeom{}, key, hidden, value, history, w, query_norm, gated, gate, T, stream);
}

void native_ple_postops_batch_snap(const NativePleGeom& g, float* key, float* hidden, const float* value, float* history,
                                   const PleWeights& w, float* query_norm, float* gated, float* gate, int T, float* snap,
                                   void* stream) {
    if (!stream || T <= 0 || !key || !hidden || !value || !history || !query_norm || !gated || !gate || !snap)
        throw std::invalid_argument("native PLE postops batch (snapshots): null input or empty batch");
    require_geom(g);
    auto st = static_cast<cudaStream_t>(stream);
    const size_t D = size_t(g.n_embd) * g.hc;
    const unsigned rows = unsigned(T) * unsigned(g.hc);
    const unsigned blocks = blocks_for(size_t(T) * D);
    rms_rep(key, w.norm_key, key, rows, g, st);
    rms_rep(hidden, w.norm_query, query_norm, rows, g, st);
    gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(g.n_embd)), g.n_embd);
    broadcast_batch_kernel<<<blocks, 256, 0, st>>>(value, gate, gated, T, g.n_embd, g.hc);
    rms_rep(gated, w.norm_conv, query_norm, rows, g, st);
    conv_residual_batch_kernel<<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T, (int) D,
                                                       g.conv_kernel, g.history_len, g.dilation());
    history_batch_snap_kernel<<<blocks_for(D), 256, 0, st>>>(history, query_norm, T, snap, (int) D, g.history_len);
    launch_check();
}

void native_ple_postops_batch_snap(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                                   float* query_norm, float* gated, float* gate, int T, float* snap, void* stream) {
    native_ple_postops_batch_snap(NativePleGeom{}, key, hidden, value, history, w, query_norm, gated, gate, T, snap, stream);
}
} // namespace strata::kernels
