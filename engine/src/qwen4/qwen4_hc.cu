// qwen4_hc.cu - U-B3b-4 (DESIGN-QWEN4.md lines 380-403). ASD-STE100. CUDA C++17.
// The hyper-connection read and write with RUN-TIME dimensions (hidden, hc, low_rank are arguments; no compiled number). The fused_gr kernels are compiled for
// one geometry (fused_gr.cu: N, HC, LR) and fused_gr_supported() refuses another one, so the trunk uses these plain kernels. They follow the ref/gr.py reading
// pinned by src/kernels/gr_parity.cpp:72-134 and are NOT tuned. The desk test tests/one/b3b4cuda runs THESE kernels through the thread emulator
// (no nvcc on the desk) and compares them with a CPU oracle of the same reading.
#include "qwen4/qwen4_trunk.cuh"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace qwen4 {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float bf16f(uint16_t b) {
    return ::strata::kernels::f32_from_bf16(b);
}

// One block per (stream c, token t): rs = rsqrt(mean_d(R^2) + eps); xn = R * w_norm * rs.   (per-stream RMSNorm: gr_parity.cpp:79-90)
__global__ void hc_norm_kernel(const float* __restrict__ R, const float* __restrict__ w_norm, float* __restrict__ xn, int hidden, int hc, float eps) {
    __shared__ float part[kThreads];
    const int c = blockIdx.x, t = blockIdx.y;
    const size_t base = ((size_t) t * hc + c) * hidden;
    float s = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += kThreads) s += R[base + d] * R[base + d];
    part[threadIdx.x] = s;
    __syncthreads();
    for (int o = kThreads / 2; o > 0; o >>= 1) {
        if ((int) threadIdx.x < o) part[threadIdx.x] += part[threadIdx.x + o];
        __syncthreads();
    }
    const float rs = rsqrtf(part[0] / (float) hidden + eps);
    for (int d = threadIdx.x; d < hidden; d += kThreads) xn[base + d] = R[base + d] * rs * w_norm[(size_t) c * hidden + d];
}

// One block per (row k, token t). Rows 0 .. low_rank-1: lo[k] = silu(w_down[k] . xn / hc). Rows low_rank .. low_rank+hc-1: inject[c] = w_inject[c] . xn.
__global__ void hc_dot_kernel(const float* __restrict__ xn, const uint16_t* __restrict__ w_down, const uint16_t* __restrict__ w_inject, float* __restrict__ lo,
                              float* __restrict__ inject, int hc_dim, int hc, int low_rank) {
    __shared__ float part[kThreads];
    const int k = blockIdx.x, t = blockIdx.y;
    const bool is_lo = k < low_rank;
    const uint16_t* w = is_lo ? w_down + (size_t) k * hc_dim : w_inject + (size_t) (k - low_rank) * hc_dim;
    const float* x = xn + (size_t) t * hc_dim;
    float s = 0.0f;
    for (int i = threadIdx.x; i < hc_dim; i += kThreads) s += x[i] * bf16f(w[i]);
    part[threadIdx.x] = s;
    __syncthreads();
    for (int o = kThreads / 2; o > 0; o >>= 1) {
        if ((int) threadIdx.x < o) part[threadIdx.x] += part[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (is_lo) {
            const float p = part[0] / (float) hc;
            lo[(size_t) t * low_rank + k] = p / (1.0f + expf(-p));
        } else {
            inject[(size_t) t * hc + (k - low_rank)] = part[0];
        }
    }
}

// One thread per (d, token t): mixed[d] = mean_c xn[c, d] * sigmoid(w_up[c * hidden + d] . lo).
__global__ void hc_up_kernel(const float* __restrict__ xn, const uint16_t* __restrict__ w_up, const float* __restrict__ lo, float* __restrict__ mixed, int hidden,
                             int hc, int low_rank) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (d >= hidden) return;
    float m = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const uint16_t* w = w_up + ((size_t) c * hidden + d) * low_rank;
        float g = 0.0f;
        for (int k = 0; k < low_rank; ++k) g += lo[(size_t) t * low_rank + k] * bf16f(w[k]);
        m += xn[((size_t) t * hc + c) * hidden + d] * (1.0f / (1.0f + expf(-g)));
    }
    mixed[(size_t) t * hidden + d] = m / (float) hc;
}

__device__ __forceinline__ float read_w(float w) { return w; }
__device__ __forceinline__ float read_w(uint16_t w) { return ::strata::kernels::f32_from_f16(w); }

// One block per (output row o, token t): y[t, o] = w[o] . x[t] for dense F32 or F16 weights in the fixed reduction order of hc_dot_kernel.
template<typename W>
__global__ void dense_matmul_kernel(const W* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    __shared__ float part[kThreads];
    const int o = blockIdx.x, t = blockIdx.y;
    const W* wr = w + (size_t) o * n_in;
    const float* xr = x + (size_t) t * n_in;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n_in; i += kThreads) s += read_w(wr[i]) * xr[i];
    part[threadIdx.x] = s;
    __syncthreads();
    for (int h = kThreads / 2; h > 0; h >>= 1) {
        if ((int) threadIdx.x < h) part[threadIdx.x] += part[threadIdx.x + h];
        __syncthreads();
    }
    if (threadIdx.x == 0) y[(size_t) t * n_out + o] = part[0];
}

// R[t, c, d] += bo[t, d] * 2 sigmoid(inj[t, c] / hc)
__global__ void hc_write_kernel(float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj, int hidden, int hc) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y, t = blockIdx.z;
    if (d >= hidden) return;
    const float g = 2.0f / (1.0f + expf(-inj[(size_t) t * hc + c] / (float) hc));
    R[((size_t) t * hc + c) * hidden + d] += bo[(size_t) t * hidden + d] * g;
}

// y[r * ldy + c] *= sigmoid(g[r * ldg + c]); grid (ceil(cols / 128), rows)
__global__ void gate_mul_kernel(float* __restrict__ y, long long ldy, const float* __restrict__ g, long long ldg, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (c >= cols) return;
    y[(size_t) r * ldy + c] *= 1.0f / (1.0f + expf(-g[(size_t) r * ldg + c]));
}
// y[r * cols + c] *= sigmoid(s[r]); grid (ceil(cols / 128), rows)
__global__ void row_sigmoid_scale_kernel(float* __restrict__ y, int cols, const float* __restrict__ s) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (c >= cols) return;
    y[(size_t) r * cols + c] *= 1.0f / (1.0f + expf(-s[r]));
}
// out[i] = silu(g[i]) * u[i]; grid (ceil(n / 256))
__global__ void swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = g[i];
    out[i] = a / (1.0f + expf(-a)) * u[i];
}
// U-B3c-2 fix turn 3 (R23): a kernel with no work. Its NAME is the mark of the PLE row upload in a kernel trace (a copy record has no name). grid 1, block 1.
__global__ void ple_rows_h2d_mark_kernel(int) {}

// out[(r * streams + c) * 2 * hidden + d] = e[r * hidden + d]; out[... + hidden + d] = hn[(r * streams + c) * hidden + d]; grid (ceil(hidden / 128), streams, rows)
__global__ void mtp_concat_kernel(const float* __restrict__ e, const float* __restrict__ hn, float* __restrict__ out, int hidden, int streams) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y, r = blockIdx.z;
    if (d >= hidden) return;
    float* o = out + ((size_t) r * streams + c) * 2 * hidden;
    o[d] = e[(size_t) r * hidden + d];
    o[hidden + d] = hn[((size_t) r * streams + c) * hidden + d];
}
// one block per row: the index of the largest value, a tie to the lowest index; a NaN never wins; a row with no value above -inf gives 0
__global__ void argmax_rows_kernel(const float* __restrict__ x, int cols, int32_t* __restrict__ out) {
    __shared__ float bv[kThreads];
    __shared__ int bi[kThreads];
    const float* row = x + (size_t) blockIdx.x * cols;
    float best = -INFINITY;
    int bidx = 0x7fffffff;
    for (int i = threadIdx.x; i < cols; i += kThreads) {
        const float v = row[i];
        if (v > best || (v == best && i < bidx)) { best = v; bidx = i; }
    }
    bv[threadIdx.x] = best;
    bi[threadIdx.x] = bidx;
    __syncthreads();
    for (int o = kThreads / 2; o > 0; o >>= 1) {
        if ((int) threadIdx.x < o) {
            const float ov = bv[threadIdx.x + o];
            const int oi = bi[threadIdx.x + o];
            if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) { bv[threadIdx.x] = ov; bi[threadIdx.x] = oi; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = bi[0] == 0x7fffffff ? 0 : bi[0];
}

void check_launch(const char* what, cudaStream_t st) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    const bool capturing = cudaStreamIsCapturing(st, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone;
    std::fprintf(stderr, "[one-fault] %s: %s%s\n", what, cudaGetErrorString(e), capturing ? " (during CUDA graph capture; the graph is not valid)" : "");
    std::exit(2);
}

}  // namespace

void hc_read(const HcArgs& a, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    if (a.n_tok < 1 || a.hidden < 1 || a.hc < 1 || a.low_rank < 1 || !a.R || !a.w_norm || !a.w_down || !a.w_up || !a.xn || !a.lo || !a.mixed ||
        (a.w_inject != nullptr && a.inject == nullptr)) {
        std::fprintf(stderr, "[one-fault] hc_read: invalid arguments\n");
        std::exit(2);
    }
    const int hc_dim = a.hidden * a.hc;
    hc_norm_kernel<<<dim3((unsigned) a.hc, (unsigned) a.n_tok), kThreads, 0, st>>>(a.R, a.w_norm, a.xn, a.hidden, a.hc, a.eps);
    check_launch("hc_norm", st);
    const int rows = a.low_rank + (a.w_inject != nullptr ? a.hc : 0);
    hc_dot_kernel<<<dim3((unsigned) rows, (unsigned) a.n_tok), kThreads, 0, st>>>(a.xn, a.w_down, a.w_inject, a.lo, a.inject, hc_dim, a.hc, a.low_rank);
    check_launch("hc_dot", st);
    hc_up_kernel<<<dim3((unsigned) ((a.hidden + 127) / 128), (unsigned) a.n_tok), 128, 0, st>>>(a.xn, a.w_up, a.lo, a.mixed, a.hidden, a.hc, a.low_rank);
    check_launch("hc_up", st);
}

void gate_mul_f32(float* y, int64_t ldy, const float* g, int64_t ldg, int rows, int cols, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    if (!y || !g || rows < 1 || cols < 1 || ldy < cols || ldg < cols) { std::fprintf(stderr, "[one-fault] gate_mul_f32: invalid arguments\n"); std::exit(2); }
    gate_mul_kernel<<<dim3((unsigned) ((cols + 127) / 128), (unsigned) rows), 128, 0, st>>>(y, ldy, g, ldg, cols);
    check_launch("gate_mul", st);
}
void row_sigmoid_scale_f32(float* y, int cols, const float* s, int rows, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    if (!y || !s || rows < 1 || cols < 1) { std::fprintf(stderr, "[one-fault] row_sigmoid_scale_f32: invalid arguments\n"); std::exit(2); }
    row_sigmoid_scale_kernel<<<dim3((unsigned) ((cols + 127) / 128), (unsigned) rows), 128, 0, st>>>(y, cols, s);
    check_launch("row_sigmoid_scale", st);
}
void swiglu_f32(const float* g, const float* u, float* out, int64_t n, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    if (!g || !u || !out || n < 1) { std::fprintf(stderr, "[one-fault] swiglu_f32: invalid arguments\n"); std::exit(2); }
    swiglu_kernel<<<dim3((unsigned) ((n + 255) / 256)), 256, 0, st>>>(g, u, out, n);
    check_launch("swiglu", st);
}
// U-B3c-2 fix turn 3 (R23): the mark of the PLE row upload. One block, one thread, no work. See qwen4_trunk.cuh.
void ple_rows_h2d_mark(void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    ple_rows_h2d_mark_kernel<<<1, 1, 0, st>>>(0);
    check_launch("ple_rows_h2d_mark", st);
}

void rms_norm_streams_f32(const float* x, const float* gamma, float* out, int n_rows, int streams, int width, float eps, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    if (!x || !gamma || !out || n_rows < 1 || streams < 1 || width < 1) { std::fprintf(stderr, "[one-fault] rms_norm_streams_f32: invalid arguments\n"); std::exit(2); }
    hc_norm_kernel<<<dim3((unsigned) streams, (unsigned) n_rows), kThreads, 0, st>>>(x, gamma, out, width, streams, eps);   // the same kernel as the hyper-connection read: per (row, stream) RMSNorm
    check_launch("rms_norm_streams", st);
}
void mtp_concat_f32(const float* e, const float* hn, float* out, int n_rows, int streams, int hidden, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    if (!e || !hn || !out || n_rows < 1 || streams < 1 || hidden < 1) { std::fprintf(stderr, "[one-fault] mtp_concat_f32: invalid arguments\n"); std::exit(2); }
    mtp_concat_kernel<<<dim3((unsigned) ((hidden + 127) / 128), (unsigned) streams, (unsigned) n_rows), 128, 0, st>>>(e, hn, out, hidden, streams);
    check_launch("mtp_concat", st);
}
void argmax_rows_f32(const float* x, int n_rows, int cols, int32_t* out, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    if (!x || !out || n_rows < 1 || cols < 1) { std::fprintf(stderr, "[one-fault] argmax_rows_f32: invalid arguments\n"); std::exit(2); }
    argmax_rows_kernel<<<dim3((unsigned) n_rows), kThreads, 0, st>>>(x, cols, out);
    check_launch("argmax_rows", st);
}

void f32_matmul(const float* w, const float* x, float* y, int n_in, int n_out, int n_tok, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    if (!w || !x || !y || n_in < 1 || n_out < 1 || n_tok < 1) { std::fprintf(stderr, "[one-fault] f32_matmul: invalid arguments\n"); std::exit(2); }
    dense_matmul_kernel<float><<<dim3((unsigned) n_out, (unsigned) n_tok), kThreads, 0, st>>>(w, x, y, n_in, n_out);
    check_launch("f32_matmul", st);
}
void f16_matmul(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    if (!w || !x || !y || n_in < 1 || n_out < 1 || n_tok < 1) { std::fprintf(stderr, "[one-fault] f16_matmul: invalid arguments\n"); std::exit(2); }
    dense_matmul_kernel<uint16_t><<<dim3((unsigned) n_out, (unsigned) n_tok), kThreads, 0, st>>>(w, x, y, n_in, n_out);
    check_launch("f16_matmul", st);
}

void hc_write(float* R, const float* bo, const float* inj, int n_tok, int hidden, int hc, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    if (!R || !bo || !inj || n_tok < 1 || hidden < 1 || hc < 1) {
        std::fprintf(stderr, "[one-fault] hc_write: invalid arguments\n");
        std::exit(2);
    }
    hc_write_kernel<<<dim3((unsigned) ((hidden + 127) / 128), (unsigned) hc, (unsigned) n_tok), 128, 0, st>>>(R, bo, inj, hidden, hc);
    check_launch("hc_write", st);
}

}  // namespace qwen4
