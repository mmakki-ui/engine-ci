// engine/src/inkling2/cuda/ink_ctrl16.cuh - ink/ctrl16 (lever CTRL16, CLASS B; unit gaps, GAPS.md rank 2). ASD-STE100.
// Converts the 288 FP32 loop-controller weight tensors (*.controllers.{attn,k,v,mlp}.{down,gain,forget}_weight) in d_trunk
// IN-PLACE to IEEE FP16 (__float2half_rn) once at model load (0 extra persistent VRAM, 2x fewer DRAM weight bytes per decode step:
// 226.5 MB -> 113.2 MB/step across 3 loops).
// CLASS B: 10-bit mantissa rounding of weights changes float32 gate/gain/forget by ~1e-4..1e-3 (matching prefill TF32/FP16).
// Zero __device__ globals (no SASS symbol address shift). Switch INK_CTRL16=1.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "../ink_trace.h"
#include "ink_kernels.cuh"

namespace strata::ink {
namespace ink_ctrl16 {

// Load-time F32 -> IEEE FP16 weight conversion (__float2half_rn). Grid: (n + 255) / 256, Block: 256.
__global__ void __launch_bounds__(256) k_ink_ctrl16_f32_to_fp16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    size_t n) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

// Single-controller (MLP) down projection reading uint4 (8 __half weights = 16 B/load, 2x less DRAM).
// Grid: kInkGateRank (64), Block: 256. Requires (D2 % 8) == 0 and 16-byte aligned w_down.
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_ctrl16_down_smallM(
    const float* __restrict__ cat,     // [M, D2] F32
    const __half* __restrict__ w_down, // [64, D2] FP16
    float* __restrict__ gate,          // [M, 64] F32
    int M, int D2) {
    const int r = blockIdx.x;
    if (r >= kInkGateRank) return;
    const int tid = threadIdx.x;
    const int D2_8 = D2 >> 3;
    const uint4* wr = reinterpret_cast<const uint4*>(w_down + (size_t)r * D2);
    float acc[MAX_M] = {};
    for (int i = tid; i < D2_8; i += 256) {
        const uint4 wh = wr[i];
        const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wh.x));
        const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wh.y));
        const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&wh.z));
        const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&wh.w));
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4* xm = reinterpret_cast<const float4*>(cat + (size_t)m * D2);
                const float4 x0 = xm[2 * i];
                const float4 x1 = xm[2 * i + 1];
                acc[m] = fmaf(w0.x, x0.x, acc[m]); acc[m] = fmaf(w0.y, x0.y, acc[m]);
                acc[m] = fmaf(w1.x, x0.z, acc[m]); acc[m] = fmaf(w1.y, x0.w, acc[m]);
                acc[m] = fmaf(w2.x, x1.x, acc[m]); acc[m] = fmaf(w2.y, x1.y, acc[m]);
                acc[m] = fmaf(w3.x, x1.z, acc[m]); acc[m] = fmaf(w3.y, x1.w, acc[m]);
            }
        }
    }
    __shared__ float sh[32];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = block_sum(acc[m], sh);
            if (tid == 0) gate[(size_t)m * kInkGateRank + r] = s;
        }
    }
}

// Single-controller (MLP) apply reading uint2 (4 __half weights = 8 B/load -> 128 B = 1 cache line per row).
// Grid: D / 16 (144), Block: 256 (16 rows/CTA, 16 lanes/row).
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_ctrl16_apply_smallM(
    const float* __restrict__ cur,
    const float* __restrict__ msg,
    const float* __restrict__ gate,
    const __half* __restrict__ w_gain,
    const __half* __restrict__ w_forget,
    float* __restrict__ out,
    int M, int D) {
    __shared__ float s_gate[MAX_M][kInkGateRank];
    const int tid = threadIdx.x;
    for (int i = tid; i < M * kInkGateRank; i += 256) s_gate[i >> 6][i & 63] = gate[i];
    __syncthreads();

    const int sub = tid >> 4;
    const int lg  = tid & 15;
    const int d   = blockIdx.x * 16 + sub;
    if (d >= D) return;

    const uint2 wgh = reinterpret_cast<const uint2*>(w_gain + (size_t)d * kInkGateRank)[lg];
    const uint2 wfh = reinterpret_cast<const uint2*>(w_forget + (size_t)d * kInkGateRank)[lg];
    const float2 wg0 = __half22float2(*reinterpret_cast<const __half2*>(&wgh.x));
    const float2 wg1 = __half22float2(*reinterpret_cast<const __half2*>(&wgh.y));
    const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&wfh.x));
    const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&wfh.y));
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float4 g4 = reinterpret_cast<const float4*>(s_gate[m])[lg];
            float ag = wg0.x * g4.x + wg0.y * g4.y + wg1.x * g4.z + wg1.y * g4.w;
            float af = wf0.x * g4.x + wf0.y * g4.y + wf1.x * g4.z + wf1.y * g4.w;
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) {
                ag += __shfl_xor_sync(0xFFFFFFFFu, ag, o);
                af += __shfl_xor_sync(0xFFFFFFFFu, af, o);
            }
            if (lg == 0) {
                const size_t idx = (size_t)m * D + d;
                out[idx] = (1.0f - tanhf(af)) * cur[idx] + tanhf(ag) * msg[idx];
            }
        }
    }
}

// Fused 3-controller (attn, k, v) FP16 down projection. Grid: dim3(64, 3), Block: 256.
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_ctrl16_3x_down_smallM(
    const float* __restrict__ cat3,
    const __half* __restrict__ wd0, const __half* __restrict__ wd1, const __half* __restrict__ wd2,
    float* __restrict__ gate3,
    int M, int D2) {
    const int r = blockIdx.x;
    const int c = blockIdx.y;
    if (r >= kInkGateRank || c >= 3) return;
    const int tid = threadIdx.x;
    const int D2_8 = D2 >> 3;
    const __half* wd = (c == 0) ? wd0 : (c == 1 ? wd1 : wd2);
    const float* cat = cat3 + (size_t)c * M * D2;
    const uint4* wr = reinterpret_cast<const uint4*>(wd + (size_t)r * D2);
    float acc[MAX_M] = {};
    for (int i = tid; i < D2_8; i += 256) {
        const uint4 wh = wr[i];
        const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wh.x));
        const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wh.y));
        const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&wh.z));
        const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&wh.w));
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4* xm = reinterpret_cast<const float4*>(cat + (size_t)m * D2);
                const float4 x0 = xm[2 * i];
                const float4 x1 = xm[2 * i + 1];
                acc[m] = fmaf(w0.x, x0.x, acc[m]); acc[m] = fmaf(w0.y, x0.y, acc[m]);
                acc[m] = fmaf(w1.x, x0.z, acc[m]); acc[m] = fmaf(w1.y, x0.w, acc[m]);
                acc[m] = fmaf(w2.x, x1.x, acc[m]); acc[m] = fmaf(w2.y, x1.y, acc[m]);
                acc[m] = fmaf(w3.x, x1.z, acc[m]); acc[m] = fmaf(w3.y, x1.w, acc[m]);
            }
        }
    }
    __shared__ float sh[32];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = block_sum(acc[m], sh);
            if (tid == 0) gate3[((size_t)c * M + m) * kInkGateRank + r] = s;
        }
    }
}

// Fused 3-controller (attn, k, v) FP16 apply. Grid: dim3(D / 16, 3), Block: 256.
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_ctrl16_3x_apply_smallM(
    const float* __restrict__ cur0, const float* __restrict__ cur1, const float* __restrict__ cur2,
    const float* __restrict__ msgs,
    const float* __restrict__ gate3,
    const __half* __restrict__ wg0, const __half* __restrict__ wg1, const __half* __restrict__ wg2,
    const __half* __restrict__ wf0, const __half* __restrict__ wf1, const __half* __restrict__ wf2,
    float* __restrict__ out0, float* __restrict__ out1, float* __restrict__ out2,
    int M, int D) {
    const int c = blockIdx.y;
    if (c >= 3) return;
    __shared__ float s_gate[MAX_M][kInkGateRank];
    const int tid = threadIdx.x;
    const float* gate = gate3 + (size_t)c * M * kInkGateRank;
    for (int i = tid; i < M * kInkGateRank; i += 256) s_gate[i >> 6][i & 63] = gate[i];
    __syncthreads();

    const int sub = tid >> 4;
    const int lg  = tid & 15;
    const int d   = blockIdx.x * 16 + sub;
    if (d >= D) return;

    const float* cur  = (c == 0) ? cur0 : (c == 1 ? cur1 : cur2);
    const float* msg  = msgs + (size_t)c * M * D;
    const __half* wg  = (c == 0) ? wg0 : (c == 1 ? wg1 : wg2);
    const __half* wf  = (c == 0) ? wf0 : (c == 1 ? wf1 : wf2);
    float* out        = (c == 0) ? out0 : (c == 1 ? out1 : out2);

    const uint2 wgh = reinterpret_cast<const uint2*>(wg + (size_t)d * kInkGateRank)[lg];
    const uint2 wfh = reinterpret_cast<const uint2*>(wf + (size_t)d * kInkGateRank)[lg];
    const float2 wg0v = __half22float2(*reinterpret_cast<const __half2*>(&wgh.x));
    const float2 wg1v = __half22float2(*reinterpret_cast<const __half2*>(&wgh.y));
    const float2 wf0v = __half22float2(*reinterpret_cast<const __half2*>(&wfh.x));
    const float2 wf1v = __half22float2(*reinterpret_cast<const __half2*>(&wfh.y));
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float4 g4 = reinterpret_cast<const float4*>(s_gate[m])[lg];
            float ag = wg0v.x * g4.x + wg0v.y * g4.y + wg1v.x * g4.z + wg1v.y * g4.w;
            float af = wf0v.x * g4.x + wf0v.y * g4.y + wf1v.x * g4.z + wf1v.y * g4.w;
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) {
                ag += __shfl_xor_sync(0xFFFFFFFFu, ag, o);
                af += __shfl_xor_sync(0xFFFFFFFFu, af, o);
            }
            if (lg == 0) {
                const size_t idx = (size_t)m * D + d;
                out[idx] = (1.0f - tanhf(af)) * cur[idx] + tanhf(ag) * msg[idx];
            }
        }
    }
}

struct Ctrl16Result {
    bool ok = false;
    int n = 0;
    double f32_mb = 0.0;
    double fp16_mb = 0.0;
};

inline bool is_ctrl_weight(const std::string& name) {
    if (name.find(".controllers.") == std::string::npos) return false;
    auto ends = [&](const char* suf) {
        const size_t sl = std::strlen(suf);
        return name.size() >= sl && name.compare(name.size() - sl, sl, suf) == 0;
    };
    return ends(".down_weight") || ends(".gain_weight") || ends(".forget_weight");
}

// Atomic all-or-nothing in-place F32 -> IEEE FP16 conversion of controller weights in d_trunk (0 extra persistent VRAM).
template <typename T>
inline Ctrl16Result convert_trunk(uint8_t* d_trunk, const std::unordered_map<std::string, T>& trunk, bool ls_active, int fmt_f32) {
    Ctrl16Result r;
    if (ls_active || d_trunk == nullptr) return r;
    std::vector<std::string> names;
    size_t max_elems = 0;
    for (const auto& kv : trunk) {
        if (!is_ctrl_weight(kv.first)) continue;
        const T& ti = kv.second;
        const int64_t N = ti.rows(), K = ti.cols();
        const bool ok = (ti.fmt == fmt_f32) && (ti.shape.size() == 2) && N > 0 && K > 0 &&
                        (K % 8 == 0) && (ti.off % 16 == 0) && (ti.bytes >= (uint64_t)N * (uint64_t)K * 4);
        if (!ok) return r;   // refuse partial conversion: all controller tensors must match cleanly
        names.push_back(kv.first);
        max_elems = std::max(max_elems, (size_t)N * (size_t)K);
    }
    if (names.empty() || max_elems == 0) return r;
    std::sort(names.begin(), names.end());
    __half* tmp = nullptr;
    if (cudaMalloc(&tmp, max_elems * sizeof(__half)) != cudaSuccess) { (void)cudaGetLastError(); return r; }
    bool all_ok = true;
    for (const auto& nm : names) {
        const T& ti = trunk.at(nm);
        const size_t ne = (size_t)ti.rows() * (size_t)ti.cols();
        k_ink_ctrl16_f32_to_fp16<<<(unsigned)((ne + 255) / 256), 256>>>(reinterpret_cast<const float*>(d_trunk + ti.off), tmp, ne);
        if (cudaMemcpy(d_trunk + ti.off, tmp, ne * sizeof(__half), cudaMemcpyDeviceToDevice) != cudaSuccess) {
            all_ok = false;
            break;
        }
        r.f32_mb  += (double)(ne * 4) / 1048576.0;
        r.fp16_mb += (double)(ne * 2) / 1048576.0;
        ++r.n;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) all_ok = false;
    cudaFree(tmp);
    r.ok = all_ok && (r.n == (int)names.size());
    return r;
}

inline void log_once(const Ctrl16Result& res, int M, const void* fn) {
    static std::atomic<bool> logged{false};
    if (logged.exchange(true)) return;
    cudaFuncAttributes a{};
    const bool ok = cudaFuncGetAttributes(&a, fn) == cudaSuccess;
    if (!ok) (void)cudaGetLastError();
    ink_trace::ctrl16_ran(res.n, res.f32_mb, res.fp16_mb, M, ok ? a.numRegs : -1, ok ? (int)a.localSizeBytes : -1);
}

inline void down_apply_smallM(
    const float* cat, const float* cur, const float* msg,
    const __half* w_down, const __half* w_gain, const __half* w_forget,
    float* gate, float* out, int M, int D, int D2, const Ctrl16Result& res, cudaStream_t st) {
    if (M == 1) {
        log_once(res, M, (const void*)k_ink_ctrl16_apply_smallM<1>);
        k_ink_ctrl16_down_smallM<1><<<kInkGateRank, 256, 0, st>>>(cat, w_down, gate, M, D2);
        k_ink_ctrl16_apply_smallM<1><<<D / 16, 256, 0, st>>>(cur, msg, gate, w_gain, w_forget, out, M, D);
    } else if (M <= 4) {
        log_once(res, M, (const void*)k_ink_ctrl16_apply_smallM<4>);
        k_ink_ctrl16_down_smallM<4><<<kInkGateRank, 256, 0, st>>>(cat, w_down, gate, M, D2);
        k_ink_ctrl16_apply_smallM<4><<<D / 16, 256, 0, st>>>(cur, msg, gate, w_gain, w_forget, out, M, D);
    } else if (M <= 8) {
        log_once(res, M, (const void*)k_ink_ctrl16_apply_smallM<8>);
        k_ink_ctrl16_down_smallM<8><<<kInkGateRank, 256, 0, st>>>(cat, w_down, gate, M, D2);
        k_ink_ctrl16_apply_smallM<8><<<D / 16, 256, 0, st>>>(cur, msg, gate, w_gain, w_forget, out, M, D);
    } else {
        log_once(res, M, (const void*)k_ink_ctrl16_apply_smallM<16>);
        k_ink_ctrl16_down_smallM<16><<<kInkGateRank, 256, 0, st>>>(cat, w_down, gate, M, D2);
        k_ink_ctrl16_apply_smallM<16><<<D / 16, 256, 0, st>>>(cur, msg, gate, w_gain, w_forget, out, M, D);
    }
}

inline void down_apply_3x_smallM(
    const float* cat3, const float* cur0, const float* cur1, const float* cur2, const float* msgs,
    const __half* wd0, const __half* wd1, const __half* wd2,
    const __half* wg0, const __half* wg1, const __half* wg2,
    const __half* wf0, const __half* wf1, const __half* wf2,
    float* gate3, float* out0, float* out1, float* out2, int M, int D, int D2, const Ctrl16Result& res, cudaStream_t st) {
    if (M == 1) {
        log_once(res, M, (const void*)k_ink_ctrl16_3x_apply_smallM<1>);
        k_ink_ctrl16_3x_down_smallM<1><<<dim3(kInkGateRank, 3), 256, 0, st>>>(cat3, wd0, wd1, wd2, gate3, M, D2);
        k_ink_ctrl16_3x_apply_smallM<1><<<dim3(D / 16, 3), 256, 0, st>>>(cur0, cur1, cur2, msgs, gate3, wg0, wg1, wg2, wf0, wf1, wf2, out0, out1, out2, M, D);
    } else if (M <= 4) {
        log_once(res, M, (const void*)k_ink_ctrl16_3x_apply_smallM<4>);
        k_ink_ctrl16_3x_down_smallM<4><<<dim3(kInkGateRank, 3), 256, 0, st>>>(cat3, wd0, wd1, wd2, gate3, M, D2);
        k_ink_ctrl16_3x_apply_smallM<4><<<dim3(D / 16, 3), 256, 0, st>>>(cur0, cur1, cur2, msgs, gate3, wg0, wg1, wg2, wf0, wf1, wf2, out0, out1, out2, M, D);
    } else if (M <= 8) {
        log_once(res, M, (const void*)k_ink_ctrl16_3x_apply_smallM<8>);
        k_ink_ctrl16_3x_down_smallM<8><<<dim3(kInkGateRank, 3), 256, 0, st>>>(cat3, wd0, wd1, wd2, gate3, M, D2);
        k_ink_ctrl16_3x_apply_smallM<8><<<dim3(D / 16, 3), 256, 0, st>>>(cur0, cur1, cur2, msgs, gate3, wg0, wg1, wg2, wf0, wf1, wf2, out0, out1, out2, M, D);
    } else {
        log_once(res, M, (const void*)k_ink_ctrl16_3x_apply_smallM<16>);
        k_ink_ctrl16_3x_down_smallM<16><<<dim3(kInkGateRank, 3), 256, 0, st>>>(cat3, wd0, wd1, wd2, gate3, M, D2);
        k_ink_ctrl16_3x_apply_smallM<16><<<dim3(D / 16, 3), 256, 0, st>>>(cur0, cur1, cur2, msgs, gate3, wg0, wg1, wg2, wf0, wf1, wf2, out0, out1, out2, M, D);
    }
}

}  // namespace ink_ctrl16
}  // namespace strata::ink
