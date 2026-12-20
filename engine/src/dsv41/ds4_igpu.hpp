// ds4_igpu.hpp - lane-v7: part of the CPU lane's experts on the Core Ultra's own Arc iGPU (OpenCL through the installed Intel compute
// runtime, loaded with dlopen at run time: a PC without it simply has no iGPU lane, and nothing here links to OpenCL).  The iGPU reads
// the experts where they already are, in the RAM store's slots (CL_MEM_USE_HOST_PTR over their 4 KB pages: no copies), so it adds its
// own path to RAM to the cores': the cores alone read ~11-15 GB/s of experts in decode (compute-bound at ~2 GHz), RAM gives ~63 GB/s
// to the cores and the iGPU together (bench-igpu/igpu_probe, 185H).  Only Intel's OpenCL platform is opened: the NVIDIA card is never
// touched here.
//
// The iGPU's rows are ggml-cpu's AVX2 dots bit for bit (the CPU lane's rows: ggml's dot, Strata's rows or lane-v2 / v3's - all the
// same bits): per 256-value block each of the 8 work-items of a row makes one of ggml's 8 int32 lanes (lane m: values 4m .. 4m+3 of
// every 32-value chunk, times the chunk's - or half-chunk's - scale; integer sums, so their order does not matter), turns it into a
// float and adds it as ggml does - fma(d(block) x y.d, lane, acc), the blocks in order - and a row's 8 accumulators are summed in
// hsum_float_8's order ((0+4)+(2+6))+((1+5)+(3+7)); then 0.125 x that (IQ2_XXS / IQ2_XS) or h1 + 0.125 h2 (IQ1_M: the grid sum and
// the delta sum; x 0.125 is exact).  IEEE add and multiply are commutative, fma is fma, int -> float rounds to nearest even on both:
// the same floats.  Built without -cl-fast-relaxed-math / -cl-mad-enable.  Checked on real Coder-set experts (cpulane_bench_igpu
// --check --parts igpu: every row of 8 layers' gate, up and down, all three types: the same bits).  The swiglu between gate / up and
// down stays on the CPU (gg_cpu_swiglu: the very code gg_cpu_gate_up runs), so a word's sums do not depend on which lane took an expert.
//
// Types: IQ1_M (29), IQ2_XXS (16), IQ2_XS (17) against a Q8_K activation (float d, int8 qs[256], int16 bsums[16]: 292 bytes a block),
// up to 32 blocks a row (8192 values).
#pragma once
#include <dlfcn.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::ds4::gguf {   // (ds4_gg_cpu.cpp, lane-v7)
// ggml's iq1s_grid (2048), iq2xxs_grid (256), iq2xs_grid (512), and ggml-cpu's keven_signs_q2xs as 128 x 8 bytes; false: not in this build
bool gg_cpu_igpu_tables(const uint64_t** iq1s, const uint64_t** iq2xxs, const uint64_t** iq2xs, const uint64_t** signs);
// h[r] = swiglu(g[r], u[r]) with the clamp at limit (> 0): what gg_cpu_gate_up does after its dots, the same code
void gg_cpu_swiglu(const float* g, const float* u, float* h, int n, float limit);
}  // namespace strata::ds4::gguf

namespace strata::ds4::igpu {

typedef int32_t cl_int; typedef uint32_t cl_uint; typedef uint64_t cl_ulong; typedef cl_ulong cl_bitfield;
typedef struct _cl_platform_id* cl_platform_id; typedef struct _cl_device_id* cl_device_id; typedef struct _cl_context* cl_context;
typedef struct _cl_command_queue* cl_command_queue; typedef struct _cl_program* cl_program; typedef struct _cl_kernel* cl_kernel;
typedef struct _cl_mem* cl_mem; typedef struct _cl_event* cl_event;

struct Api {
    cl_int (*GetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
    cl_int (*GetPlatformInfo)(cl_platform_id, cl_uint, size_t, void*, size_t*);
    cl_int (*GetDeviceIDs)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id*, cl_uint*);
    cl_int (*GetDeviceInfo)(cl_device_id, cl_uint, size_t, void*, size_t*);
    cl_context (*CreateContext)(const intptr_t*, cl_uint, const cl_device_id*, void*, void*, cl_int*);
    cl_command_queue (*CreateCommandQueueWithProperties)(cl_context, cl_device_id, const cl_bitfield*, cl_int*);
    cl_program (*CreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
    cl_int (*BuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
    cl_int (*GetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*);
    cl_kernel (*CreateKernel)(cl_program, const char*, cl_int*);
    cl_mem (*CreateBuffer)(cl_context, cl_bitfield, size_t, void*, cl_int*);
    cl_int (*SetKernelArg)(cl_kernel, cl_uint, size_t, const void*);
    cl_int (*EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*,
                                   cl_event*);
    cl_int (*EnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*);
    cl_int (*EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*);
    cl_int (*Finish)(cl_command_queue);
    cl_int (*Flush)(cl_command_queue);
    cl_int (*ReleaseMemObject)(cl_mem);
    cl_int (*GetEventInfo)(cl_event, cl_uint, size_t, void*, size_t*);
    cl_int (*ReleaseEvent)(cl_event);
};

inline const char* kernel_source() {
    return R"CL(
// one work-group: 32 rows x 8 work-items (work-item m of a row: ggml's int32 lane m); row groups grid-strided
#define WG 256
#define QB 292
inline float hsum8(__local const float* x) { return ((x[0] + x[4]) + (x[2] + x[6])) + ((x[1] + x[5]) + (x[3] + x[7])); }
inline int dot4(char4 a, char4 b) { return (int) a.x * b.x + (int) a.y * b.y + (int) a.z * b.z + (int) a.w * b.w; }
inline int sum4(char4 b) { return (int) b.x + b.y + b.z + b.w; }
#define STAGE_ACT() \
    for (uint k = lid; k < nb * 256u; k += WG) lq[k] = (char) act[(k >> 8) * QB + 4 + (k & 255u)]; \
    for (uint k = lid; k < nb; k += WG) ld[k] = *(__global const float*) (act + k * QB);

__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void mv_iq2xxs(__global const uchar* W, ulong woff, uint rb, uint nb, uint nrows, __global const uchar* act, __global float* out,
               __global const ulong* grid, __global const ulong* signs) {
    __local char lq[32 * 256]; __local float ld[32]; __local ulong lg[256]; __local ulong ls[128]; __local float red[WG];
    const uint lid = get_local_id(0);
    STAGE_ACT()
    for (uint k = lid; k < 256u; k += WG) lg[k] = grid[k];
    for (uint k = lid; k < 128u; k += WG) ls[k] = signs[k];
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint m = lid & 7u, rr = lid >> 3, e = m >> 1, hb = (m & 1u) * 32u;
    for (uint row0 = get_group_id(0) * 32u; row0 < nrows; row0 += get_num_groups(0) * 32u) {
        const uint row = row0 + rr;
        float acc = 0.0f;
        if (row < nrows) {
            __global const uchar* rp = W + woff + (ulong) row * rb;
            for (uint i = 0; i < nb; ++i) {
                __global const uchar* blk = rp + i * 66u;
                __global const ushort* q = (__global const ushort*) (blk + 2);
                int sum = 0;
                for (uint c = 0; c < 8u; ++c) {
                    const uint a = (uint) q[4 * c] | ((uint) q[4 * c + 1] << 16);
                    const uint b = (uint) q[4 * c + 2] | ((uint) q[4 * c + 3] << 16);
                    const char4 g = as_char4((uint) (lg[(a >> (8u * e)) & 255u] >> hb));
                    const char4 s = as_char4((uint) (ls[(b >> (7u * e)) & 127u] >> hb));
                    const char4 x = vload4(0, lq + i * 256u + 32u * c + 4u * m);
                    sum += dot4(g * s, x) * (int) (2u * (b >> 28) + 1u);
                }
                const float d = vload_half(0, (__global const half*) blk) * ld[i];
                acc = fma(d, (float) sum, acc);
            }
        }
        red[lid] = acc;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (m == 0u && row < nrows) out[row] = 0.125f * hsum8(red + (rr << 3));
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void mv_iq2xs(__global const uchar* W, ulong woff, uint rb, uint nb, uint nrows, __global const uchar* act, __global float* out,
              __global const ulong* grid, __global const ulong* signs) {
    __local char lq[32 * 256]; __local float ld[32]; __local ulong lg[512]; __local ulong ls[128]; __local float red[WG];
    const uint lid = get_local_id(0);
    STAGE_ACT()
    for (uint k = lid; k < 512u; k += WG) lg[k] = grid[k];
    for (uint k = lid; k < 128u; k += WG) ls[k] = signs[k];
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint m = lid & 7u, rr = lid >> 3, e = m >> 1, hb = (m & 1u) * 32u, nsh = m < 4u ? 0u : 4u;
    for (uint row0 = get_group_id(0) * 32u; row0 < nrows; row0 += get_num_groups(0) * 32u) {
        const uint row = row0 + rr;
        float acc = 0.0f;
        if (row < nrows) {
            __global const uchar* rp = W + woff + (ulong) row * rb;
            for (uint i = 0; i < nb; ++i) {
                __global const uchar* blk = rp + i * 74u;
                __global const ushort* q = (__global const ushort*) (blk + 2);
                int sum = 0;
                for (uint c = 0; c < 8u; ++c) {
                    const uint v = (uint) q[4 * c + e];
                    const char4 g = as_char4((uint) (lg[v & 511u] >> hb));
                    const char4 s = as_char4((uint) (ls[v >> 9] >> hb));
                    const char4 x = vload4(0, lq + i * 256u + 32u * c + 4u * m);
                    const uint sc = ((uint) blk[66u + c] >> nsh) & 15u;
                    sum += dot4(g * s, x) * (int) (2u * sc + 1u);
                }
                const float d = vload_half(0, (__global const half*) blk) * ld[i];
                acc = fma(d, (float) sum, acc);
            }
        }
        red[lid] = acc;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (m == 0u && row < nrows) out[row] = 0.125f * hsum8(red + (rr << 3));
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void mv_iq1m(__global const uchar* W, ulong woff, uint rb, uint nb, uint nrows, __global const uchar* act, __global float* out,
             __global const ulong* grid, __global const ulong* unused) {
    __local char lq[32 * 256]; __local float ld[32]; __local ulong lg[2048]; __local float red[2 * WG];
    const uint lid = get_local_id(0);
    STAGE_ACT()
    for (uint k = lid; k < 2048u; k += WG) lg[k] = grid[k];
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint m = lid & 7u, rr = lid >> 3, e = m >> 1, hb = (m & 1u) * 32u, sh = 4u * (e & 1u), hs = m < 4u ? 0u : 3u;
    for (uint row0 = get_group_id(0) * 32u; row0 < nrows; row0 += get_num_groups(0) * 32u) {
        const uint row = row0 + rr;
        float acc1 = 0.0f, acc2 = 0.0f;
        if (row < nrows) {
            __global const uchar* rp = W + woff + (ulong) row * rb;
            for (uint i = 0; i < nb; ++i) {
                __global const uchar* blk = rp + i * 56u;
                __global const ushort* sc = (__global const ushort*) (blk + 48);
                const ushort s0 = sc[0], s1 = sc[1], s2 = sc[2], s3 = sc[3];
                const ushort f16 = (ushort) ((s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000));
                int sum1 = 0, sum2 = 0;
                for (uint c = 0; c < 8u; ++c) {
                    const uint qh = (uint) blk[32u + 2u * c + (e >> 1)] >> sh;
                    const uint idx = (uint) blk[4u * c + e] | ((qh & 7u) << 8);
                    const char4 g = as_char4((uint) (lg[idx] >> hb));
                    const char4 x = vload4(0, lq + i * 256u + 32u * c + 4u * m);
                    const uint w = c < 2u ? s0 : c < 4u ? s1 : c < 6u ? s2 : s3;
                    const int ls = (int) (2u * ((w >> (6u * (c & 1u) + hs)) & 7u) + 1u);
                    sum1 += dot4(g, x) * ls;
                    sum2 += ((qh & 8u) ? -sum4(x) : sum4(x)) * ls;
                }
                const float d = ld[i] * vload_half(0, (__private const half*) &f16);
                acc1 = fma(d, (float) sum1, acc1);
                acc2 = fma(d, (float) sum2, acc2);
            }
        }
        red[lid] = acc1;
        red[WG + lid] = acc2;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (m == 0u && row < nrows) out[row] = hsum8(red + (rr << 3)) + 0.125f * hsum8(red + WG + (rr << 3));
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// ---- v2: 4 work-items a row (work-item e: grid entry e of each chunk = ggml's lanes 2e and 2e + 1), 64 rows a work-group; a chunk's
// 8-byte header in one load, 8 values a lookup
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void mv2_iq2xxs(__global const uchar* W, ulong woff, uint rb, uint nb, uint nrows, __global const uchar* act, __global float* out,
                __global const ulong* grid, __global const ulong* signs) {
    __local char lq[32 * 256]; __local float ld[32]; __local ulong lg[256]; __local ulong ls[128]; __local float red[2 * WG];
    const uint lid = get_local_id(0);
    STAGE_ACT()
    for (uint k = lid; k < 256u; k += WG) lg[k] = grid[k];
    for (uint k = lid; k < 128u; k += WG) ls[k] = signs[k];
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint e = lid & 3u, rr = lid >> 2;
    for (uint row0 = get_group_id(0) * 64u; row0 < nrows; row0 += get_num_groups(0) * 64u) {
        const uint row = row0 + rr;
        float a0 = 0.0f, a1 = 0.0f;
        if (row < nrows) {
            __global const uchar* rp = W + woff + (ulong) row * rb;
            for (uint i = 0; i < nb; ++i) {
                __global const uchar* blk = rp + i * 66u;
                __global const ushort* q = (__global const ushort*) (blk + 2);
                int s0 = 0, s1 = 0;
                for (uint c = 0; c < 8u; ++c) {
                    const ushort4 h = vload4(c, q);
                    const uint a = (uint) h.x | ((uint) h.y << 16), b = (uint) h.z | ((uint) h.w << 16);
                    const char8 w = as_char8(lg[(a >> (8u * e)) & 255u]) * as_char8(ls[(b >> (7u * e)) & 127u]);
                    const char8 x = vload8(0, lq + i * 256u + 32u * c + 8u * e);
                    const int sc = (int) (2u * (b >> 28) + 1u);
                    s0 += dot4(w.lo, x.lo) * sc;
                    s1 += dot4(w.hi, x.hi) * sc;
                }
                const float d = vload_half(0, (__global const half*) blk) * ld[i];
                a0 = fma(d, (float) s0, a0);
                a1 = fma(d, (float) s1, a1);
            }
        }
        red[(rr << 3) + 2u * e] = a0;
        red[(rr << 3) + 2u * e + 1u] = a1;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (e == 0u && row < nrows) out[row] = 0.125f * hsum8(red + (rr << 3));
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void mv2_iq2xs(__global const uchar* W, ulong woff, uint rb, uint nb, uint nrows, __global const uchar* act, __global float* out,
               __global const ulong* grid, __global const ulong* signs) {
    __local char lq[32 * 256]; __local float ld[32]; __local ulong lg[512]; __local ulong ls[128]; __local float red[2 * WG];
    const uint lid = get_local_id(0);
    STAGE_ACT()
    for (uint k = lid; k < 512u; k += WG) lg[k] = grid[k];
    for (uint k = lid; k < 128u; k += WG) ls[k] = signs[k];
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint e = lid & 3u, rr = lid >> 2, nsh = e < 2u ? 0u : 4u;
    for (uint row0 = get_group_id(0) * 64u; row0 < nrows; row0 += get_num_groups(0) * 64u) {
        const uint row = row0 + rr;
        float a0 = 0.0f, a1 = 0.0f;
        if (row < nrows) {
            __global const uchar* rp = W + woff + (ulong) row * rb;
            for (uint i = 0; i < nb; ++i) {
                __global const uchar* blk = rp + i * 74u;
                __global const ushort* q = (__global const ushort*) (blk + 2);
                int s0 = 0, s1 = 0;
                for (uint c = 0; c < 8u; ++c) {
                    const uint v = (uint) q[4 * c + e];
                    const char8 w = as_char8(lg[v & 511u]) * as_char8(ls[v >> 9]);
                    const char8 x = vload8(0, lq + i * 256u + 32u * c + 8u * e);
                    const int sc = (int) (2u * (((uint) blk[66u + c] >> nsh) & 15u) + 1u);
                    s0 += dot4(w.lo, x.lo) * sc;
                    s1 += dot4(w.hi, x.hi) * sc;
                }
                const float d = vload_half(0, (__global const half*) blk) * ld[i];
                a0 = fma(d, (float) s0, a0);
                a1 = fma(d, (float) s1, a1);
            }
        }
        red[(rr << 3) + 2u * e] = a0;
        red[(rr << 3) + 2u * e + 1u] = a1;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (e == 0u && row < nrows) out[row] = 0.125f * hsum8(red + (rr << 3));
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void mv2_iq1m(__global const uchar* W, ulong woff, uint rb, uint nb, uint nrows, __global const uchar* act, __global float* out,
              __global const ulong* grid, __global const ulong* unused) {
    __local char lq[32 * 256]; __local float ld[32]; __local ulong lg[2048]; __local float red[4 * WG];
    const uint lid = get_local_id(0);
    STAGE_ACT()
    for (uint k = lid; k < 2048u; k += WG) lg[k] = grid[k];
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint e = lid & 3u, rr = lid >> 2, sh = 4u * (e & 1u), hs = e < 2u ? 0u : 3u;
    for (uint row0 = get_group_id(0) * 64u; row0 < nrows; row0 += get_num_groups(0) * 64u) {
        const uint row = row0 + rr;
        float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
        if (row < nrows) {
            __global const uchar* rp = W + woff + (ulong) row * rb;
            for (uint i = 0; i < nb; ++i) {
                __global const uchar* blk = rp + i * 56u;
                const ushort4 s = vload4(0, (__global const ushort*) (blk + 48));
                const ushort f16 = (ushort) ((s.x >> 12) | ((s.y >> 8) & 0x00f0) | ((s.z >> 4) & 0x0f00) | (s.w & 0xf000));
                int p0 = 0, p1 = 0, q0 = 0, q1 = 0;
                for (uint c = 0; c < 8u; ++c) {
                    const uint qh = (uint) blk[32u + 2u * c + (e >> 1)] >> sh;
                    const char8 g = as_char8(lg[(uint) blk[4u * c + e] | ((qh & 7u) << 8)]);
                    const char8 x = vload8(0, lq + i * 256u + 32u * c + 8u * e);
                    const uint w = c < 2u ? s.x : c < 4u ? s.y : c < 6u ? s.z : s.w;
                    const int ls = (int) (2u * ((w >> (6u * (c & 1u) + hs)) & 7u) + 1u);
                    p0 += dot4(g.lo, x.lo) * ls;
                    p1 += dot4(g.hi, x.hi) * ls;
                    const int t0 = sum4(x.lo) * ls, t1 = sum4(x.hi) * ls;
                    q0 += (qh & 8u) ? -t0 : t0;
                    q1 += (qh & 8u) ? -t1 : t1;
                }
                const float d = ld[i] * vload_half(0, (__private const half*) &f16);
                a0 = fma(d, (float) p0, a0);
                a1 = fma(d, (float) p1, a1);
                b0 = fma(d, (float) q0, b0);
                b1 = fma(d, (float) q1, b1);
            }
        }
        red[(rr << 3) + 2u * e] = a0;
        red[(rr << 3) + 2u * e + 1u] = a1;
        red[2 * WG + (rr << 3) + 2u * e] = b0;
        red[2 * WG + (rr << 3) + 2u * e + 1u] = b1;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (e == 0u && row < nrows) out[row] = hsum8(red + (rr << 3)) + 0.125f * hsum8(red + 2 * WG + (rr << 3));
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// ---- v3: one sub-group of 16 a row, the row's block read by the whole sub-group at once (work-item k: 4 bytes, the chunk k / 2's
// first or second half - coalesced, one load a block); work-item k makes the 4 ggml lanes of half h = k & 1 (lanes 4h .. 4h+3) for its
// chunk c = k / 2, then the 8 chunks' partial lane sums are added across the sub-group (shuffles: the exact block lane sums, integers),
// turned into floats and added in block order as ggml does; work-items 0 and 1 end with lanes 0-3 and 4-7, summed in hsum_float_8's
// order.  int8 dot products (DP4A where the device has them).
#if defined(__opencl_c_integer_dot_product_input_4x8bit)
#define DOT4(a, b) dot(a, b)
#else
#define DOT4(a, b) dot4(a, b)
#endif
#define STAGE_ACT4() \
    for (uint k = lid; k < nb * 64u; k += WG) lq4[k] = *(__global const uint*) (act + (k >> 6) * QB + 4 + 4 * (k & 63u)); \
    for (uint k = lid; k < nb; k += WG) ld[k] = *(__global const float*) (act + k * QB);
#define SG_SUM3(v) v += intel_sub_group_shuffle_xor(v, 2u); v += intel_sub_group_shuffle_xor(v, 4u); v += intel_sub_group_shuffle_xor(v, 8u);
inline float hsum_lanes(float4 lo, float4 hi) { return ((lo.x + hi.x) + (lo.z + hi.z)) + ((lo.y + hi.y) + (lo.w + hi.w)); }

__kernel __attribute__((reqd_work_group_size(WG, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
void mv3_iq2xxs(__global const uchar* W, ulong woff, uint rb, uint nb, uint nrows, __global const uchar* act, __global float* out,
                __global const ulong* grid, __global const ulong* signs) {
    __local uint lq4[32 * 64]; __local float ld[32]; __local ulong lg[256]; __local ulong ls[128];
    const uint lid = get_local_id(0);
    STAGE_ACT4()
    for (uint k = lid; k < 256u; k += WG) lg[k] = grid[k];
    for (uint k = lid; k < 128u; k += WG) ls[k] = signs[k];
    barrier(CLK_LOCAL_MEM_FENCE);
    __local const char* lq = (__local const char*) lq4;
    const uint k = get_sub_group_local_id(), c = k >> 1, h = k & 1u, nsg = get_num_sub_groups();
    for (uint row = get_group_id(0) * nsg + get_sub_group_id(); row < nrows; row += get_num_groups(0) * nsg) {
        __global const uchar* rp = W + woff + (ulong) row * rb;
        float4 acc = (float4) (0.0f);
        for (uint i = 0; i < nb; ++i) {
            __global const uchar* blk = rp + i * 66u;
            const ushort2 u = vload2(0, (__global const ushort*) (blk + 2 + 4 * k));
            const uint v = (uint) u.x | ((uint) u.y << 16), o = intel_sub_group_shuffle_xor(v, 1u);
            const uint a = h ? o : v, b = h ? v : o;
            const char16 x = vload16(0, lq + i * 256u + 32u * c + 16u * h);
            const char8 w0 = as_char8(lg[(a >> (16u * h)) & 255u]) * as_char8(ls[(b >> (14u * h)) & 127u]);
            const char8 w1 = as_char8(lg[(a >> (16u * h + 8u)) & 255u]) * as_char8(ls[(b >> (14u * h + 7u)) & 127u]);
            int4 p = (int4) (DOT4(w0.lo, x.s0123), DOT4(w0.hi, x.s4567), DOT4(w1.lo, x.s89ab), DOT4(w1.hi, x.scdef)) * (int) (2u * (b >> 28) + 1u);
            SG_SUM3(p)
            const float d = vload_half(0, (__global const half*) blk) * ld[i];
            acc = fma((float4) (d), convert_float4(p), acc);
        }
        const float4 hi = intel_sub_group_shuffle(acc, 1u);
        if (k == 0u) out[row] = 0.125f * hsum_lanes(acc, hi);
    }
}

__kernel __attribute__((reqd_work_group_size(WG, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
void mv3_iq2xs(__global const uchar* W, ulong woff, uint rb, uint nb, uint nrows, __global const uchar* act, __global float* out,
               __global const ulong* grid, __global const ulong* signs) {
    __local uint lq4[32 * 64]; __local float ld[32]; __local ulong lg[512]; __local ulong ls[128];
    const uint lid = get_local_id(0);
    STAGE_ACT4()
    for (uint k = lid; k < 512u; k += WG) lg[k] = grid[k];
    for (uint k = lid; k < 128u; k += WG) ls[k] = signs[k];
    barrier(CLK_LOCAL_MEM_FENCE);
    __local const char* lq = (__local const char*) lq4;
    const uint k = get_sub_group_local_id(), c = k >> 1, h = k & 1u, nsg = get_num_sub_groups();
    for (uint row = get_group_id(0) * nsg + get_sub_group_id(); row < nrows; row += get_num_groups(0) * nsg) {
        __global const uchar* rp = W + woff + (ulong) row * rb;
        float4 acc = (float4) (0.0f);
        for (uint i = 0; i < nb; ++i) {
            __global const uchar* blk = rp + i * 74u;
            const ushort2 u = vload2(0, (__global const ushort*) (blk + 2 + 4 * k));   // (entries 2h, 2h + 1 of chunk c)
            const uint sc = 2u * (((uint) blk[66u + c] >> (4u * h)) & 15u) + 1u;
            const char16 x = vload16(0, lq + i * 256u + 32u * c + 16u * h);
            const char8 w0 = as_char8(lg[u.x & 511u]) * as_char8(ls[u.x >> 9]);
            const char8 w1 = as_char8(lg[u.y & 511u]) * as_char8(ls[u.y >> 9]);
            int4 p = (int4) (DOT4(w0.lo, x.s0123), DOT4(w0.hi, x.s4567), DOT4(w1.lo, x.s89ab), DOT4(w1.hi, x.scdef)) * (int) sc;
            SG_SUM3(p)
            const float d = vload_half(0, (__global const half*) blk) * ld[i];
            acc = fma((float4) (d), convert_float4(p), acc);
        }
        const float4 hi = intel_sub_group_shuffle(acc, 1u);
        if (k == 0u) out[row] = 0.125f * hsum_lanes(acc, hi);
    }
}

__kernel __attribute__((reqd_work_group_size(WG, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
void mv3_iq1m(__global const uchar* W, ulong woff, uint rb, uint nb, uint nrows, __global const uchar* act, __global float* out,
              __global const ulong* grid, __global const ulong* unused) {
    __local uint lq4[32 * 64]; __local float ld[32]; __local ulong lg[2048];
    const uint lid = get_local_id(0);
    STAGE_ACT4()
    for (uint k = lid; k < 2048u; k += WG) lg[k] = grid[k];
    barrier(CLK_LOCAL_MEM_FENCE);
    __local const char* lq = (__local const char*) lq4;
    const uint k = get_sub_group_local_id(), c = k >> 1, h = k & 1u, nsg = get_num_sub_groups();
    const uint ssh = 6u * (c & 1u) + 3u * h;   // (this half-chunk's 3-bit scale in its 16-bit word)
    for (uint row = get_group_id(0) * nsg + get_sub_group_id(); row < nrows; row += get_num_groups(0) * nsg) {
        __global const uchar* rp = W + woff + (ulong) row * rb;
        float4 acc1 = (float4) (0.0f), acc2 = (float4) (0.0f);
        for (uint i = 0; i < nb; ++i) {
            __global const uchar* blk = rp + i * 56u;
            const ushort qs2 = *(__global const ushort*) (blk + 2 * k);          // (groups 2h, 2h + 1 of chunk c: qs bytes 4c + 2h, + 1)
            const uint qh = (uint) blk[32u + 2u * c + h];                       // (their qh nibbles: low, high)
            const ushort4 s = vload4(0, (__global const ushort*) (blk + 48));
            const ushort f16 = (ushort) ((s.x >> 12) | ((s.y >> 8) & 0x00f0) | ((s.z >> 4) & 0x0f00) | (s.w & 0xf000));
            const uint w = c < 2u ? s.x : c < 4u ? s.y : c < 6u ? s.z : s.w;
            const int ls = (int) (2u * ((w >> ssh) & 7u) + 1u);
            const char16 x = vload16(0, lq + i * 256u + 32u * c + 16u * h);
            const char8 g0 = as_char8(lg[(uint) (qs2 & 255u) | ((qh & 7u) << 8)]);
            const char8 g1 = as_char8(lg[(uint) (qs2 >> 8) | (((qh >> 4) & 7u) << 8)]);
            int4 p = (int4) (DOT4(g0.lo, x.s0123), DOT4(g0.hi, x.s4567), DOT4(g1.lo, x.s89ab), DOT4(g1.hi, x.scdef)) * ls;
            const int4 t = (int4) (sum4(x.s0123), sum4(x.s4567), sum4(x.s89ab), sum4(x.scdef)) * ls;
            int4 q = (int4) ((qh & 8u) ? -t.x : t.x, (qh & 8u) ? -t.y : t.y, (qh & 0x80u) ? -t.z : t.z, (qh & 0x80u) ? -t.w : t.w);
            SG_SUM3(p)
            SG_SUM3(q)
            const float d = ld[i] * vload_half(0, (__private const half*) &f16);
            acc1 = fma((float4) (d), convert_float4(p), acc1);
            acc2 = fma((float4) (d), convert_float4(q), acc2);
        }
        const float4 hi1 = intel_sub_group_shuffle(acc1, 1u), hi2 = intel_sub_group_shuffle(acc2, 1u);
        if (k == 0u) out[row] = hsum_lanes(acc1, hi1) + 0.125f * hsum_lanes(acc2, hi2);
    }
}

// ---- v4: v3's arithmetic (the same bits), each sub-group with two rows in flight (row and row + the grid's stride): twice the loads
// outstanding a thread
inline int4 b3_iq2xxs(__global const uchar* blk, __local const char* lqi, __local const ulong* lg, __local const ulong* ls, uint k, uint c, uint h) {
    const ushort2 u = vload2(0, (__global const ushort*) (blk + 2 + 4 * k));
    const uint v = (uint) u.x | ((uint) u.y << 16), o = intel_sub_group_shuffle_xor(v, 1u);
    const uint a = h ? o : v, b = h ? v : o;
    const char16 x = vload16(0, lqi + 32u * c + 16u * h);
    const char8 w0 = as_char8(lg[(a >> (16u * h)) & 255u]) * as_char8(ls[(b >> (14u * h)) & 127u]);
    const char8 w1 = as_char8(lg[(a >> (16u * h + 8u)) & 255u]) * as_char8(ls[(b >> (14u * h + 7u)) & 127u]);
    int4 p = (int4) (DOT4(w0.lo, x.s0123), DOT4(w0.hi, x.s4567), DOT4(w1.lo, x.s89ab), DOT4(w1.hi, x.scdef)) * (int) (2u * (b >> 28) + 1u);
    SG_SUM3(p)
    return p;
}
inline int4 b3_iq2xs(__global const uchar* blk, __local const char* lqi, __local const ulong* lg, __local const ulong* ls, uint k, uint c, uint h) {
    const ushort2 u = vload2(0, (__global const ushort*) (blk + 2 + 4 * k));
    const uint sc = 2u * (((uint) blk[66u + c] >> (4u * h)) & 15u) + 1u;
    const char16 x = vload16(0, lqi + 32u * c + 16u * h);
    const char8 w0 = as_char8(lg[u.x & 511u]) * as_char8(ls[u.x >> 9]);
    const char8 w1 = as_char8(lg[u.y & 511u]) * as_char8(ls[u.y >> 9]);
    int4 p = (int4) (DOT4(w0.lo, x.s0123), DOT4(w0.hi, x.s4567), DOT4(w1.lo, x.s89ab), DOT4(w1.hi, x.scdef)) * (int) sc;
    SG_SUM3(p)
    return p;
}
#define MV4_BODY(BB, BFN, ...) \
    const uint k = get_sub_group_local_id(), c = k >> 1, h = k & 1u, nsg = get_num_sub_groups(); \
    const uint stride = get_num_groups(0) * nsg; \
    for (uint row = get_group_id(0) * nsg + get_sub_group_id(); row < nrows; row += 2u * stride) { \
        const uint row2 = row + stride; \
        const bool two = row2 < nrows; \
        __global const uchar* rp = W + woff + (ulong) row * rb; \
        __global const uchar* rp2 = W + woff + (ulong) (two ? row2 : row) * rb; \
        float4 acc = (float4) (0.0f), acc2 = (float4) (0.0f); \
        for (uint i = 0; i < nb; ++i) { \
            __global const uchar* blk = rp + i * BB; \
            __global const uchar* blk2 = rp2 + i * BB; \
            const int4 p = BFN(blk, lq + i * 256u, __VA_ARGS__, k, c, h); \
            const float d = vload_half(0, (__global const half*) blk) * ld[i]; \
            acc = fma((float4) (d), convert_float4(p), acc); \
            if (two) { \
                const int4 p2 = BFN(blk2, lq + i * 256u, __VA_ARGS__, k, c, h); \
                const float d2 = vload_half(0, (__global const half*) blk2) * ld[i]; \
                acc2 = fma((float4) (d2), convert_float4(p2), acc2); \
            } \
        } \
        const float4 hi = intel_sub_group_shuffle(acc, 1u); \
        const float4 hi2 = intel_sub_group_shuffle(acc2, 1u); \
        if (k == 0u) { \
            out[row] = 0.125f * hsum_lanes(acc, hi); \
            if (two) out[row2] = 0.125f * hsum_lanes(acc2, hi2); \
        } \
    }

__kernel __attribute__((reqd_work_group_size(WG, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
void mv4_iq2xxs(__global const uchar* W, ulong woff, uint rb, uint nb, uint nrows, __global const uchar* act, __global float* out,
                __global const ulong* grid, __global const ulong* signs) {
    __local uint lq4[32 * 64]; __local float ld[32]; __local ulong lg[256]; __local ulong ls[128];
    const uint lid = get_local_id(0);
    STAGE_ACT4()
    for (uint q = lid; q < 256u; q += WG) lg[q] = grid[q];
    for (uint q = lid; q < 128u; q += WG) ls[q] = signs[q];
    barrier(CLK_LOCAL_MEM_FENCE);
    __local const char* lq = (__local const char*) lq4;
    MV4_BODY(66u, b3_iq2xxs, lg, ls)
}

__kernel __attribute__((reqd_work_group_size(WG, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
void mv4_iq2xs(__global const uchar* W, ulong woff, uint rb, uint nb, uint nrows, __global const uchar* act, __global float* out,
               __global const ulong* grid, __global const ulong* signs) {
    __local uint lq4[32 * 64]; __local float ld[32]; __local ulong lg[512]; __local ulong ls[128];
    const uint lid = get_local_id(0);
    STAGE_ACT4()
    for (uint q = lid; q < 512u; q += WG) lg[q] = grid[q];
    for (uint q = lid; q < 128u; q += WG) ls[q] = signs[q];
    barrier(CLK_LOCAL_MEM_FENCE);
    __local const char* lq = (__local const char*) lq4;
    MV4_BODY(74u, b3_iq2xs, lg, ls)
}

// IQ1_M: two sums a row (grid and delta) - its own body
inline void b3_iq1m(__global const uchar* blk, __local const char* lqi, __local const ulong* lg, uint k, uint c, uint h, uint ssh,
                    int4* pp, int4* qq, ushort* f16o) {
    const ushort qs2 = *(__global const ushort*) (blk + 2 * k);
    const uint qh = (uint) blk[32u + 2u * c + h];
    const ushort4 s = vload4(0, (__global const ushort*) (blk + 48));
    *f16o = (ushort) ((s.x >> 12) | ((s.y >> 8) & 0x00f0) | ((s.z >> 4) & 0x0f00) | (s.w & 0xf000));
    const uint w = c < 2u ? s.x : c < 4u ? s.y : c < 6u ? s.z : s.w;
    const int ls = (int) (2u * ((w >> ssh) & 7u) + 1u);
    const char16 x = vload16(0, lqi + 32u * c + 16u * h);
    const char8 g0 = as_char8(lg[(uint) (qs2 & 255u) | ((qh & 7u) << 8)]);
    const char8 g1 = as_char8(lg[(uint) (qs2 >> 8) | (((qh >> 4) & 7u) << 8)]);
    int4 p = (int4) (DOT4(g0.lo, x.s0123), DOT4(g0.hi, x.s4567), DOT4(g1.lo, x.s89ab), DOT4(g1.hi, x.scdef)) * ls;
    const int4 t = (int4) (sum4(x.s0123), sum4(x.s4567), sum4(x.s89ab), sum4(x.scdef)) * ls;
    int4 q = (int4) ((qh & 8u) ? -t.x : t.x, (qh & 8u) ? -t.y : t.y, (qh & 0x80u) ? -t.z : t.z, (qh & 0x80u) ? -t.w : t.w);
    SG_SUM3(p)
    SG_SUM3(q)
    *pp = p;
    *qq = q;
}
__kernel __attribute__((reqd_work_group_size(WG, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
void mv4_iq1m(__global const uchar* W, ulong woff, uint rb, uint nb, uint nrows, __global const uchar* act, __global float* out,
              __global const ulong* grid, __global const ulong* unused) {
    __local uint lq4[32 * 64]; __local float ld[32]; __local ulong lg[2048];
    const uint lid = get_local_id(0);
    STAGE_ACT4()
    for (uint q = lid; q < 2048u; q += WG) lg[q] = grid[q];
    barrier(CLK_LOCAL_MEM_FENCE);
    __local const char* lq = (__local const char*) lq4;
    const uint k = get_sub_group_local_id(), c = k >> 1, h = k & 1u, nsg = get_num_sub_groups();
    const uint ssh = 6u * (c & 1u) + 3u * h;
    const uint stride = get_num_groups(0) * nsg;
    for (uint row = get_group_id(0) * nsg + get_sub_group_id(); row < nrows; row += 2u * stride) {
        const uint row2 = row + stride;
        const bool two = row2 < nrows;
        __global const uchar* rp = W + woff + (ulong) row * rb;
        __global const uchar* rp2 = W + woff + (ulong) (two ? row2 : row) * rb;
        float4 a1 = (float4) (0.0f), a2 = (float4) (0.0f), b1 = (float4) (0.0f), b2 = (float4) (0.0f);
        for (uint i = 0; i < nb; ++i) {
            int4 p, q;
            ushort f16;
            b3_iq1m(rp + i * 56u, lq + i * 256u, lg, k, c, h, ssh, &p, &q, &f16);
            const float d = ld[i] * vload_half(0, (__private const half*) &f16);
            a1 = fma((float4) (d), convert_float4(p), a1);
            a2 = fma((float4) (d), convert_float4(q), a2);
            if (two) {
                int4 p2, q2;
                ushort f2;
                b3_iq1m(rp2 + i * 56u, lq + i * 256u, lg, k, c, h, ssh, &p2, &q2, &f2);
                const float d2 = ld[i] * vload_half(0, (__private const half*) &f2);
                b1 = fma((float4) (d2), convert_float4(p2), b1);
                b2 = fma((float4) (d2), convert_float4(q2), b2);
            }
        }
        const float4 h1 = intel_sub_group_shuffle(a1, 1u), h2 = intel_sub_group_shuffle(a2, 1u);
        const float4 g1 = intel_sub_group_shuffle(b1, 1u), g2 = intel_sub_group_shuffle(b2, 1u);
        if (k == 0u) {
            out[row] = hsum_lanes(a1, h1) + 0.125f * hsum_lanes(a2, h2);
            if (two) out[row2] = hsum_lanes(b1, g1) + 0.125f * hsum_lanes(b2, g2);
        }
    }
}
)CL";
}

class Lane {
   public:
    ~Lane() = default;   // (the process's end releases the runtime's objects)
    bool init(std::string& err) {
        const uint64_t *t1m = nullptr, *txxs = nullptr, *txs = nullptr, *tsg = nullptr;
        if (!gguf::gg_cpu_igpu_tables(&t1m, &txxs, &txs, &tsg)) { err = "this build's CPU lane has no AVX2 grids"; return false; }
        void* h = dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL);
        if (h == nullptr) { err = "no libOpenCL.so.1"; return false; }
#define DS4_IGPU_LD(n) if ((*(void**) &A.n = dlsym(h, "cl" #n)) == nullptr) { err = "libOpenCL.so.1 has no cl" #n; return false; }
        DS4_IGPU_LD(GetPlatformIDs) DS4_IGPU_LD(GetPlatformInfo) DS4_IGPU_LD(GetDeviceIDs) DS4_IGPU_LD(GetDeviceInfo) DS4_IGPU_LD(CreateContext)
        DS4_IGPU_LD(CreateCommandQueueWithProperties) DS4_IGPU_LD(CreateProgramWithSource) DS4_IGPU_LD(BuildProgram)
        DS4_IGPU_LD(GetProgramBuildInfo) DS4_IGPU_LD(CreateKernel) DS4_IGPU_LD(CreateBuffer) DS4_IGPU_LD(SetKernelArg)
        DS4_IGPU_LD(EnqueueNDRangeKernel) DS4_IGPU_LD(EnqueueWriteBuffer) DS4_IGPU_LD(EnqueueReadBuffer) DS4_IGPU_LD(Finish) DS4_IGPU_LD(Flush)
        DS4_IGPU_LD(ReleaseMemObject) DS4_IGPU_LD(GetEventInfo) DS4_IGPU_LD(ReleaseEvent)
#undef DS4_IGPU_LD
        cl_platform_id pl[8];
        cl_uint np = 0;
        if (A.GetPlatformIDs(8, pl, &np) != 0 || np == 0) { err = "no OpenCL platform"; return false; }
        char buf[8192];
        for (cl_uint i = 0; i < np && i < 8 && dev_ == nullptr; ++i) {   // (Intel's platform only: never the NVIDIA card)
            if (A.GetPlatformInfo(pl[i], 0x0902, sizeof buf, buf, nullptr) != 0 || std::strstr(buf, "Intel") == nullptr) continue;
            cl_uint nd = 0;
            if (A.GetDeviceIDs(pl[i], 1u << 2, 1, &dev_, &nd) != 0 || nd == 0) dev_ = nullptr;
        }
        if (dev_ == nullptr) { err = "no Intel GPU through OpenCL"; return false; }
        cl_uint cu = 0, clk = 0;
        cl_ulong ma = 0;
        A.GetDeviceInfo(dev_, 0x102B, sizeof buf, buf, nullptr);
        A.GetDeviceInfo(dev_, 0x1002, sizeof cu, &cu, nullptr);
        A.GetDeviceInfo(dev_, 0x100C, sizeof clk, &clk, nullptr);
        A.GetDeviceInfo(dev_, 0x1010, sizeof ma, &ma, nullptr);
        max_alloc_ = (size_t) ma;
        char d[600];
        std::snprintf(d, sizeof d, "%s, %u EUs, %u MHz", buf, cu, clk);
        desc_ = d;
        cl_int e = 0;
        ctx_ = A.CreateContext(nullptr, 1, &dev_, nullptr, nullptr, &e);
        if (e != 0) { err = "OpenCL context: error " + std::to_string(e); return false; }
        q_ = A.CreateCommandQueueWithProperties(ctx_, dev_, nullptr, &e);   // (in order)
        if (e != 0) { err = "OpenCL queue: error " + std::to_string(e); return false; }
        const char* src = kernel_source();
        cl_program p = A.CreateProgramWithSource(ctx_, 1, &src, nullptr, &e);
        if (e != 0 || A.BuildProgram(p, 1, &dev_, "-cl-std=CL2.0", nullptr, nullptr) != 0) {
            buf[0] = 0;
            A.GetProgramBuildInfo(p, dev_, 0x1183, sizeof buf, buf, nullptr);
            err = std::string("the kernels did not build: ") + buf;
            return false;
        }
        k1m_ = A.CreateKernel(p, "mv_iq1m", &e);
        if (e == 0) kxxs_ = A.CreateKernel(p, "mv_iq2xxs", &e);
        if (e == 0) kxs_ = A.CreateKernel(p, "mv_iq2xs", &e);
        if (e == 0) k1m2_ = A.CreateKernel(p, "mv2_iq1m", &e);
        if (e == 0) kxxs2_ = A.CreateKernel(p, "mv2_iq2xxs", &e);
        if (e == 0) kxs2_ = A.CreateKernel(p, "mv2_iq2xs", &e);
        if (e == 0) k1m3_ = A.CreateKernel(p, "mv3_iq1m", &e);
        if (e == 0) kxxs3_ = A.CreateKernel(p, "mv3_iq2xxs", &e);
        if (e == 0) kxs3_ = A.CreateKernel(p, "mv3_iq2xs", &e);
        if (e == 0) k1m4_ = A.CreateKernel(p, "mv4_iq1m", &e);
        if (e == 0) kxxs4_ = A.CreateKernel(p, "mv4_iq2xxs", &e);
        if (e == 0) kxs4_ = A.CreateKernel(p, "mv4_iq2xs", &e);
        if (e != 0) { err = "kernel objects: error " + std::to_string(e); return false; }
        auto tab = [&](const uint64_t* t, size_t n) -> cl_mem {
            cl_int te = 0;
            cl_mem m = A.CreateBuffer(ctx_, 1u << 2, n * 8, nullptr, &te);
            if (te != 0) return nullptr;
            return A.EnqueueWriteBuffer(q_, m, 1, 0, n * 8, t, 0, nullptr, nullptr) == 0 ? m : nullptr;
        };
        t1m_ = tab(t1m, 2048);
        txxs_ = tab(txxs, 256);
        txs_ = tab(txs, 512);
        tsg_ = tab(tsg, 128);
        if (t1m_ == nullptr || txxs_ == nullptr || txs_ == nullptr || tsg_ == nullptr) { err = "grid tables"; return false; }
        ok_ = true;
        return true;
    }
    const std::string& desc() const { return desc_; }
    // the kernel set: 1 (8 work-items a row) or 2 (4 a row: a chunk's header in one load, 8 values a lookup) - the same bits
    // (0, the default: each type its fastest set in bench-igpu 2026-11-20 - IQ1_M and IQ2_XXS v4, IQ2_XS v2)
    void set_kernels(int v) { kv_ = v >= 0 && v <= 4 ? v : 0; }
    int kernels() const { return kv_; }
    bool ok() const { return ok_; }
    static bool type_ok(int type) { return type == 29 || type == 16 || type == 17; }
    // the host range [lo, hi) for the iGPU to read in place (its 4 KB pages; made once, kept): an id, -1 when it cannot be had
    int region(const void* lo, const void* hi) {
        const uintptr_t a = (uintptr_t) lo & ~(uintptr_t) 4095, b = ((uintptr_t) hi + 4095) & ~(uintptr_t) 4095;
        auto it = by_start_.find(a);
        if (it != by_start_.end() && ranges_[(size_t) it->second].hi >= b) return it->second;
        if (!ok_ || b <= a || b - a > max_alloc_) return -1;
        cl_int e = 0;
        cl_mem m = A.CreateBuffer(ctx_, (1u << 2) | (1u << 3), b - a, (void*) a, &e);   // (READ_ONLY | USE_HOST_PTR)
        if (e != 0) return -1;
        ranges_.push_back({a, b, m});
        by_start_[a] = (int) ranges_.size() - 1;
        return (int) ranges_.size() - 1;
    }
    // a Q8_K activation (bytes) copied in for the next mv calls: an id
    int act(const void* p, size_t bytes) {
        if (nact_ >= acts_.size()) acts_.emplace_back();
        Buf& b = acts_[nact_];
        if (!grow(b, bytes, 1u << 2)) return -1;
        if (A.EnqueueWriteBuffer(q_, b.m, 0, 0, bytes, p, 0, nullptr, nullptr) != 0) return -1;
        return (int) nact_++;
    }
    // rows [0, rows) of the matrix at host address w (inside region rg) of `type` (rb bytes a row, n values) against activation a,
    // into y (host): enqueued; wait() waits for it
    bool mv(int rg, int type, const void* w, size_t rb, int n, int rows, int a, float* y) {
        const int kv = kv_ != 0 ? kv_ : type == 17 ? 2 : 4;
        cl_kernel k = kv == 4 ? (type == 29 ? k1m4_ : type == 16 ? kxxs4_ : type == 17 ? kxs4_ : nullptr) :
                      kv == 3 ? (type == 29 ? k1m3_ : type == 16 ? kxxs3_ : type == 17 ? kxs3_ : nullptr) :
                      kv == 2 ? (type == 29 ? k1m2_ : type == 16 ? kxxs2_ : type == 17 ? kxs2_ : nullptr)
                               : (type == 29 ? k1m_ : type == 16 ? kxxs_ : type == 17 ? kxs_ : nullptr);
        if (!ok_ || k == nullptr || rg < 0 || a < 0 || n % 256 != 0 || n > 32 * 256 || rows <= 0) return false;
        const Range& R = ranges_[(size_t) rg];
        if ((uintptr_t) w < R.lo || (uintptr_t) w + rb * (size_t) rows > R.hi) return false;
        if (nout_ >= outs_.size()) outs_.emplace_back();
        Buf& o = outs_[nout_++];
        if (!grow(o, (size_t) rows * 4, 1u << 0)) return false;
        const cl_ulong woff = (cl_ulong) ((uintptr_t) w - R.lo);
        const cl_uint urb = (cl_uint) rb, unb = (cl_uint) (n / 256), urows = (cl_uint) rows;
        cl_mem tg = type == 29 ? t1m_ : type == 16 ? txxs_ : txs_;
        cl_int e = A.SetKernelArg(k, 0, sizeof(cl_mem), &R.m);
        e |= A.SetKernelArg(k, 1, sizeof woff, &woff);
        e |= A.SetKernelArg(k, 2, sizeof urb, &urb);
        e |= A.SetKernelArg(k, 3, sizeof unb, &unb);
        e |= A.SetKernelArg(k, 4, sizeof urows, &urows);
        e |= A.SetKernelArg(k, 5, sizeof(cl_mem), &acts_[(size_t) a].m);
        e |= A.SetKernelArg(k, 6, sizeof(cl_mem), &o.m);
        e |= A.SetKernelArg(k, 7, sizeof(cl_mem), &tg);
        e |= A.SetKernelArg(k, 8, sizeof(cl_mem), &tsg_);
        const size_t rpg = kv == 4 ? 32 : kv == 3 ? 16 : kv == 2 ? 64 : 32;   // (rows a work-group at a time)
        const size_t ng = std::min<size_t>(256, ((size_t) rows + rpg - 1) / rpg), global = ng * 256, local = 256;
        if (e == 0) e = A.EnqueueNDRangeKernel(q_, k, 1, nullptr, &global, &local, 0, nullptr, nullptr);
        cl_event ev = nullptr;
        if (e == 0) e = A.EnqueueReadBuffer(q_, o.m, 0, 0, (size_t) rows * 4, y, 0, nullptr, &ev);
        if (ev != nullptr) {
            if (last_ != nullptr) A.ReleaseEvent(last_);
            last_ = ev;
        }
        return e == 0;
    }
    void flush() { if (ok_) A.Flush(q_); }
    // waits for every mv enqueued since the last wait, spinning on the last command's status (no sleep and wake-up); false: an
    // error (the results are not to be used)
    bool wait() {
        nact_ = nout_ = 0;
        if (!ok_) return false;
        if (A.Flush(q_) != 0) return false;
        if (last_ == nullptr) return true;
        cl_int st = 1;
        while (A.GetEventInfo(last_, 0x11D3, sizeof st, &st, nullptr) == 0 && st > 0) __builtin_ia32_pause();
        A.ReleaseEvent(last_);
        last_ = nullptr;
        return st == 0;
    }

   private:
    struct Range { uintptr_t lo, hi; cl_mem m; };
    struct Buf { cl_mem m = nullptr; size_t bytes = 0; };
    bool grow(Buf& b, size_t bytes, cl_bitfield flags) {
        if (b.bytes >= bytes) return true;
        if (b.m != nullptr) A.ReleaseMemObject(b.m);
        cl_int e = 0;
        b.m = A.CreateBuffer(ctx_, flags, bytes, nullptr, &e);
        b.bytes = e == 0 ? bytes : 0;
        return e == 0;
    }
    Api A{};
    bool ok_ = false;
    std::string desc_;
    size_t max_alloc_ = 0;
    cl_device_id dev_ = nullptr;
    cl_context ctx_ = nullptr;
    cl_command_queue q_ = nullptr;
    cl_kernel k1m_ = nullptr, kxxs_ = nullptr, kxs_ = nullptr, k1m2_ = nullptr, kxxs2_ = nullptr, kxs2_ = nullptr;
    cl_kernel k1m3_ = nullptr, kxxs3_ = nullptr, kxs3_ = nullptr, k1m4_ = nullptr, kxxs4_ = nullptr, kxs4_ = nullptr;
    int kv_ = 0;
    cl_mem t1m_ = nullptr, txxs_ = nullptr, txs_ = nullptr, tsg_ = nullptr;
    std::vector<Range> ranges_;
    std::unordered_map<uintptr_t, int> by_start_;
    std::vector<Buf> acts_, outs_;
    size_t nact_ = 0, nout_ = 0;
    cl_event last_ = nullptr;
};

}  // namespace strata::ds4::igpu
