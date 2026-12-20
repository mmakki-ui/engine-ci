// engine/src/inkling2/cuda/ink_dq8.cuh - ink/dq8 (lever DQ8, class B; lane S8-K, S8K-REVIEW.md).
// The BF16 dense matrices of the layers as Q8_ROW rows, made on the card at load, in place. Q8_ROW (the shipped format,
// k_ink_gemv_multi_q8row_m1 / k_ink_q8row_to_bf16): N F32 row scales, then N rows of K int8 codes, w = code * scale.
// A row: scale = amax / 127, code = clamp(rint(w * 127 / amax), -127, 127) (the round of the shipped x quantizer); amax 0 gives
// scale 0 and codes 0. The bytes go to a temporary buffer first, then into the start of the tensor's slot (4 N + N K <= 2 N K).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace ink_dq8 {

// One block a row (256 threads): amax by a block reduce, then the codes. src [N, K] BF16 bits; dst = [N] F32 scales + [N, K] int8.
__global__ void __launch_bounds__(256) k_ink_dq8_bf16_to_q8row(const uint16_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int K) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const uint16_t* r = src + (size_t)row * K;
    float am = 0.0f;
    for (int k = threadIdx.x; k < K; k += 256) am = fmaxf(am, fabsf(__uint_as_float((uint32_t)r[k] << 16)));
    __shared__ float s_red[8];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = am;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < 8) ? s_red[threadIdx.x] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
        if (threadIdx.x == 0) s_red[0] = v;
    }
    __syncthreads();
    am = s_red[0];
    const float sc  = am * (1.0f / 127.0f);
    const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
    if (threadIdx.x == 0) reinterpret_cast<float*>(dst)[row] = sc;
    int8_t* q = reinterpret_cast<int8_t*>(dst + (size_t)N * 4) + (size_t)row * K;
    for (int k = threadIdx.x; k < K; k += 256) {
        const float w = __uint_as_float((uint32_t)r[k] << 16);
        q[k] = (int8_t)max(-127, min(127, __float2int_rn(w * inv)));
    }
}

struct Dq8Result { int n = 0; int skipped = 0; int kept_kind = 0; double bf16_mb = 0.0; double q8_mb = 0.0; int why = 0; };   // why: 1 layer_split, 2 sm

// The load-time rule (R-DYN: from the manifest and the PC, no list of names). T = TensorInfo of ink_manifest.hpp.
inline std::string kind_of(const std::string& name) {   // "model.llm.layers.7.attn.wk_dv.weight" -> ".attn.wk_dv.weight"
    const size_t p = name.find(".layers.");
    if (p == std::string::npos) return std::string();
    const size_t q = name.find('.', p + 8);
    return q == std::string::npos ? std::string() : name.substr(q);
}

// mode 1 (the v2 rule): a BF16 layer matrix is converted only when the pack holds its kind as Q8_ROW in another layer. The packer judged
// Q8_ROW good enough for that kind; a kind that is BF16 in every layer is the packer's sensitive set and stays BF16. mode 2: the v1 rule.
template <typename T>
inline Dq8Result convert_trunk(uint8_t* d_trunk, std::unordered_map<std::string, T>& trunk, int sm_cc, bool attn_fp16, bool ls_active,
                               int fmt_bf16, int fmt_q8row, int k_max, size_t tile_cap, int mode) {
    Dq8Result r;
    if (ls_active) { r.why = 1; return r; }
    if (sm_cc < 75) { r.why = 2; return r; }
    std::vector<std::string> q8_kinds;
    for (const auto& kv : trunk) {
        if (kv.second.fmt != fmt_q8row) continue;
        const std::string k = kind_of(kv.first);
        if (!k.empty() && std::find(q8_kinds.begin(), q8_kinds.end(), k) == q8_kinds.end()) q8_kinds.push_back(k);
    }
    std::vector<std::string> names;
    for (const auto& kv : trunk) {
        const T& ti = kv.second;
        const std::string kd = kind_of(kv.first);
        const bool cand = ti.fmt == fmt_bf16 && ti.shape.size() == 2 && !kd.empty();
        if (!cand) continue;
        if (mode != 2 && std::find(q8_kinds.begin(), q8_kinds.end(), kd) == q8_kinds.end()) { ++r.kept_kind; continue; }
        const int64_t N = ti.rows(), K = ti.cols();
        const bool ok = N > 0 && K > 0 && (K % 64) == 0 && K <= k_max && (N % 4) == 0 && (ti.off % 16) == 0
                        && (size_t)N * (size_t)K <= tile_cap && ti.bytes >= (uint64_t)(N * K * 2)
                        && !(attn_fp16 && kv.first.find(".attn.") != std::string::npos);
        if (ok) names.push_back(kv.first); else ++r.skipped;
    }
    std::sort(names.begin(), names.end());
    size_t need = 0;
    for (const auto& nm : names) { const T& ti = trunk[nm]; need = std::max(need, (size_t)ti.rows() * 4 + (size_t)ti.rows() * ti.cols()); }
    if (names.empty() || need == 0) return r;
    uint8_t* tmp = nullptr;
    if (cudaMalloc(&tmp, need) != cudaSuccess) { r.skipped += (int)names.size(); r.why = 3; return r; }
    for (const auto& nm : names) {
        T& ti = trunk[nm];
        const int N = (int)ti.rows(), K = (int)ti.cols();
        const size_t qb = (size_t)N * 4 + (size_t)N * K;
        k_ink_dq8_bf16_to_q8row<<<N, 256>>>(reinterpret_cast<const uint16_t*>(d_trunk + ti.off), tmp, N, K);
        if (cudaMemcpy(d_trunk + ti.off, tmp, qb, cudaMemcpyDeviceToDevice) != cudaSuccess) break;
        r.bf16_mb += (double)N * K * 2 / 1048576.0;
        r.q8_mb += (double)qb / 1048576.0;
        ti.fmt = fmt_q8row;
        ti.bytes = qb;
        ++r.n;
    }
    cudaDeviceSynchronize();
    cudaFree(tmp);
    return r;
}

}  // namespace ink_dq8
