// ds4_s4gpu.cuh - lane-v39a: lane-v27's S4 layout of an IQ2_XXS matrix unpacked on the card, in place (DS4_DIRECT_DMA=1: a store
// expert's S4 bytes are DMA'd straight from its RAM-store slot into its ring slot and unpacked there, instead of an io thread
// unpacking them into pinned staging).  The bytes are r26::s4_unpack_rows' (ds4_rows26.hpp) - s4gpu_gate.cu checks it on random
// matrices against the CPU code and against the original.
//
// The S4 layout (ds4_rows26.hpp): rows in groups of four; group g holds rows 4g..4g+3 in the same 4 x rb bytes the original rows
// take (rb = 66 x nb, nb 256-value blocks a row), block i of the group at i x 264: the four rows' d (2 bytes each), then per 32-value
// chunk c: the four rows' grid dwords (16 bytes), then their sas bytes (16: per row 4 bytes, one a 8-value sign index + scale bit).
// So a group unpacks within its own bytes: one CUDA block loads it into shared memory, writes the original rows there, and stores
// them back over it.  Original row r, block i: d = o[2r..2r+1]; chunk c: grid dword = o[8+32c+4r..], sign/scale word w from the four
// sas bytes s_k = o[8+32c+16+4r+k]: w = sum_k idx(s_k) << 7k | (s_k & 1) << (28 + k), idx(b) = ((b & 0xFE) ^ ((b & 0xFE) >> 1)) & 127.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::ds4::s4gpu {

struct Mats {                 // up to three matrices of one expert (groups[k] 0: none), each 4-byte aligned, unpacked in place
    uint8_t* p[3] = {nullptr, nullptr, nullptr};
    int groups[3] = {0, 0, 0};   // rows / 4
    int rb[3] = {0, 0, 0};       // row bytes (66 x blocks)
};
constexpr int kThreads = 256;
constexpr int kMaxRb = 6144;     // shared memory: 2 x 4 x rb bytes a block (48 KB)

__global__ void unpack_k(Mats m) {
    extern __shared__ __align__(16) uint8_t sm[];
    int g = (int) blockIdx.x, k = 0;
    while (k < 2 && g >= m.groups[k]) {
        g -= m.groups[k];
        ++k;
    }
    if (g >= m.groups[k]) return;
    const int rb = m.rb[k], n = 4 * rb, nw = n / 4;
    uint32_t* gw = (uint32_t*) (m.p[k] + (size_t) g * (size_t) n);
    uint32_t* in = (uint32_t*) sm;
    uint8_t* out = sm + n;
    for (int i = (int) threadIdx.x; i < nw; i += blockDim.x) in[i] = gw[i];
    __syncthreads();
    for (int b = (int) threadIdx.x; b < n; b += blockDim.x) {
        const int r = b / rb, q = b - r * rb, i = q / 66, kk = q - i * 66;
        const uint8_t* o = sm + (size_t) i * 264;
        uint8_t v;
        if (kk < 2) v = o[2 * r + kk];
        else {
            const int c = (kk - 2) >> 3, mm = (kk - 2) & 7;
            if (mm < 4) v = o[8 + 32 * c + 4 * r + mm];
            else {
                const uint8_t* sp = o + 8 + 32 * c + 16 + 4 * r;
                uint32_t w = 0;
                for (int t = 0; t < 4; ++t) {
                    const uint32_t bp = (uint32_t) sp[t] & 0xFEu;
                    w |= ((bp ^ (bp >> 1)) & 127u) << (7 * t);
                    w |= ((uint32_t) sp[t] & 1u) << (28 + t);
                }
                v = (uint8_t) (w >> (8 * (mm - 4)));
            }
        }
        out[b] = v;
    }
    __syncthreads();
    const uint32_t* ow = (const uint32_t*) out;
    for (int i = (int) threadIdx.x; i < nw; i += blockDim.x) gw[i] = ow[i];
}

// the words of a and b (n bytes, 4-byte aligned) that differ, added to *bad
__global__ void cmp_k(const uint32_t* a, const uint32_t* b, size_t nw, unsigned* bad) {
    unsigned d = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < nw; i += (size_t) gridDim.x * blockDim.x) d += a[i] != b[i] ? 1u : 0u;
    if (d != 0) atomicAdd(bad, d);
}

inline bool fits(const Mats& m) {   // (what unpack() can take: aligned bases, whole groups, rows of at most kMaxRb bytes)
    for (int k = 0; k < 3; ++k) {
        if (m.groups[k] == 0) continue;
        if (m.p[k] == nullptr || ((uintptr_t) m.p[k] & 3u) != 0 || m.rb[k] <= 0 || m.rb[k] % 66 != 0 || m.rb[k] > kMaxRb) return false;
    }
    return true;
}
inline cudaError_t unpack(const Mats& m, cudaStream_t s) {
    const int n = m.groups[0] + m.groups[1] + m.groups[2];
    if (n == 0) return cudaSuccess;
    int mrb = 0;
    for (int k = 0; k < 3; ++k)
        if (m.groups[k] > 0 && m.rb[k] > mrb) mrb = m.rb[k];
    unpack_k<<<n, kThreads, (size_t) 8 * (size_t) mrb, s>>>(m);
    return cudaGetLastError();
}
inline cudaError_t compare(const uint8_t* a, const uint8_t* b, size_t n, unsigned* bad, cudaStream_t s) {
    const size_t nw = n / 4;
    if (nw == 0) return cudaSuccess;
    const unsigned blocks = (unsigned) ((nw + kThreads - 1) / kThreads < 1024 ? (nw + kThreads - 1) / kThreads : 1024);
    cmp_k<<<blocks, kThreads, 0, s>>>((const uint32_t*) a, (const uint32_t*) b, nw, bad);
    return cudaGetLastError();
}

}  // namespace strata::ds4::s4gpu
