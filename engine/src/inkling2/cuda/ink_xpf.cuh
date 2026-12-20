// engine/src/inkling2/cuda/ink_xpf.cuh - ink/xpf (lever MO-1 XPF, class A; MOE.md). ASD-STE100.
// Pass-to-pass L2 prefetch of MoE expert bodies on pass-2 and pass-3 visits of the looped core layers during the
// DRAM-idle attention, norm, and route window. Switch INK_XPF=1 (default 0 = parent path byte-for-byte).
//
// Class A proof:
//   1. k_ink_xpf_plan and k_ink_xpf_prefetch only read sec4_base + experts[] and write private XpfPlan / 4-byte sink;
//      they never write any model weight, activation, KV, or workspace buffer.
//   2. k_ink_xpf_reorder_active stably permutes tb.active[0..nact-1] so prefetched experts occupy blockIdx.y = 0..n_hit-1.
//      It does not modify tb.cnt, tb.off, tb.pairs, tb.tok_idx, or *tb.nact.
//   3. All shipped MoE kernels (k_ink_moe_gu_sf4_mx8_pd, k_ink_moe_dn_sf4_mx8_pd, k_ink_moe_gu_sk_fmt, k_ink_moe_dn_sk_fmt)
//      run completely unmodified: each expert e reads/writes its own disjoint [tb.off[e], tb.off[e] + tb.cnt[e]) slice of h_f32
//      and disjoint y_pair[pid] slots; reduce8 sums slots 0..7 in fixed order. Every output bit is identical to the parent.
//   4. CUDA Graph safe: InkXpfState allocates its side stream, events, and ~15 KiB device state in InkCudaRunner::init()
//      (before any capture); every fork on st joins back into st before MoE dispatch inside the same visit.
#pragma once

#include "ink_cuda.cuh"
#include "ink_moe_fp4_sm120.cuh"
#include "../ink_trace.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace strata::ink::ink_xpf {

constexpr int kMaxCoreLayers = 24;   // generic capacity for looped core layers (Inkling2 uses 12: layers 6..17)
constexpr int kMaxSegs       = 256;  // up to 128 gu + 128 dn segments per visit

struct alignas(16) XpfPlan {
    uint64_t mask[2];            // 128-bit mask of experts whose gu slab is prefetched into L2
    int32_t  n_seg;              // number of valid (seg_off, seg_len) entries in [0, kMaxSegs]
    uint32_t total_bytes;        // total aligned bytes scheduled for prefetch
    uint64_t seg_off[kMaxSegs];  // 16-byte-aligned byte offset from sec4_base
    uint32_t seg_len[kMaxSegs];  // multiple-of-16 byte length
};

// Exact expert dn-matrix byte size from InkExpertDev (matches ink_moe_cuda.cuh and ink_runner.cuh:1363-1364).
__host__ __device__ inline uint32_t expert_dn_bytes(uint8_t dn_code) {
    if (dn_code == FMT_SF4) {
        return (uint32_t)((size_t)kInkHidden * (kInkInter / 2) + (size_t)kInkHidden * (kInkInter / 16));   // 1,492,992 B
    }
    if (dn_code == FMT_MX8) {
        return (uint32_t)((size_t)kInkHidden * kInkInter + (size_t)kInkHidden * (kInkInter / 32));          // 2,737,152 B
    }
    const int sb = ink_sb_bytes((int)dn_code);
    if (sb > 0) {
        return (uint32_t)((size_t)(kInkHidden / 2) * 9u * (size_t)sb);   // paired-2-row S_K: 1152 * 9 * SB
    }
    return 0u;
}

__host__ __device__ inline bool expert_gu_supported(uint8_t gu_code) {
    return (gu_code == FMT_SF4) || (gu_code == FMT_MX8) || (ink_sb_bytes((int)gu_code) > 0);
}

// 1-block (128-thread) device-side planner: ranks tier-0 experts picked in pass p-1 by pick count descending
// (tie-break: lowest expert id) and packs aligned byte segments up to budget_bytes into XpfPlan.
__global__ void __launch_bounds__(128) k_ink_xpf_plan(
    const int32_t* __restrict__ prev_cnt,
    const InkExpertDev* __restrict__ experts,
    uint32_t budget_bytes,
    int part_mode,
    XpfPlan* __restrict__ plan) {
    __shared__ int32_t  s_cnt[kInkExperts];
    __shared__ uint64_t s_off[kInkExperts];
    __shared__ uint32_t s_dnoff[kInkExperts];
    __shared__ uint32_t s_dn[kInkExperts];
    __shared__ int32_t  s_order[kInkExperts];
    __shared__ int32_t  s_nelig;

    const int t = threadIdx.x;
    int32_t c = prev_cnt[t];
    const InkExpertDev ed = experts[t];
    const uint32_t dn_b = expert_dn_bytes(ed.dn_code);
    const bool elig = (c > 0) && (ed.tier == 0) && (ed.dn_off > 0u) && (dn_b > 0u) && expert_gu_supported(ed.gu_code);
    s_cnt[t]   = elig ? c : 0;
    s_off[t]   = ed.body_off;
    s_dnoff[t] = ed.dn_off;
    s_dn[t]    = dn_b;
    s_order[t] = -1;
    if (t == 0) s_nelig = 0;
    __syncthreads();

    if (elig) {
        int rank = 0;
        for (int j = 0; j < kInkExperts; ++j) {
            const int cj = s_cnt[j];
            if (cj > c || (cj == c && j < t)) ++rank;
        }
        s_order[rank] = t;
        atomicAdd(&s_nelig, 1);
    }
    __syncthreads();

    if (t == 0) {
        uint64_t m0 = 0ull, m1 = 0ull;
        int nseg = 0;
        uint32_t used = 0u;
        const int ne = s_nelig;

        auto push_seg = [&](uint64_t raw_off, uint32_t raw_len, int e_mark) {
            if (nseg >= kMaxSegs || raw_len < 16u) return false;
            const uint64_t a_off = (raw_off + 15ull) & ~15ull;
            const uint64_t raw_end = raw_off + (uint64_t)raw_len;
            const uint64_t a_end = raw_end & ~15ull;
            if (a_end <= a_off) return false;
            const uint32_t a_len = (uint32_t)(a_end - a_off);
            if (used + a_len > budget_bytes) return false;
            plan->seg_off[nseg] = a_off;
            plan->seg_len[nseg] = a_len;
            ++nseg;
            used += a_len;
            if (e_mark >= 0) {
                if (e_mark < 64) m0 |= (1ull << e_mark);
                else             m1 |= (1ull << (e_mark - 64));
            }
            return true;
        };

        if (part_mode == 1) {
            // Whole expert (gu + dn) contiguous in descending pick-count order
            for (int i = 0; i < ne && used < budget_bytes; ++i) {
                const int e = s_order[i];
                if (e < 0) continue;
                push_seg(s_off[e], s_dnoff[e] + s_dn[e], e);
            }
        } else {
            // part_mode 0 (default): all gu slabs first (highest L2 survival at M > 1), then dn slabs if budget remains
            // part_mode 2: gu slabs only
            for (int i = 0; i < ne && used < budget_bytes; ++i) {
                const int e = s_order[i];
                if (e < 0) continue;
                push_seg(s_off[e], s_dnoff[e], e);
            }
            if (part_mode == 0) {
                for (int i = 0; i < ne && used < budget_bytes; ++i) {
                    const int e = s_order[i];
                    if (e < 0) continue;
                    push_seg(s_off[e] + (uint64_t)s_dnoff[e], s_dn[e], -1);
                }
            }
        }
        plan->mask[0] = m0;
        plan->mask[1] = m1;
        plan->n_seg = nseg;
        plan->total_bytes = used;
    }
}

// Low-SM-footprint streaming L2 prefetch kernel (runs on lowest-priority side stream during DRAM-idle window).
// MODE 0 (default): coalesced 16-byte uint4 __ldcg loads (cache at L2, bypass L1 -> zero L1 pollution, guaranteed L2 fill).
// MODE 1: PTX prefetch.global.L2 at 128-byte cache-line stride.
template <int MODE>
__global__ void __launch_bounds__(256) k_ink_xpf_prefetch(
    const uint8_t* __restrict__ sec4_base,
    const XpfPlan* __restrict__ plan,
    uint32_t* __restrict__ sink) {
    const int nseg = plan->n_seg;
    if (nseg <= 0) return;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0u;

    if constexpr (MODE == 0) {
        for (int s = 0; s < nseg; ++s) {
            const uint4* p4 = reinterpret_cast<const uint4*>(sec4_base + plan->seg_off[s]);
            const size_t n4 = (size_t)(plan->seg_len[s] >> 4);
            size_t i = tid;
            const size_t s4 = stride * 4u;
            for (; i + stride * 3u < n4; i += s4) {
                const uint4 v0 = __ldcg(p4 + i);
                const uint4 v1 = __ldcg(p4 + i + stride);
                const uint4 v2 = __ldcg(p4 + i + stride * 2u);
                const uint4 v3 = __ldcg(p4 + i + stride * 3u);
                acc ^= (v0.x ^ v1.y ^ v2.z ^ v3.w);
            }
            for (; i < n4; i += stride) {
                const uint4 v = __ldcg(p4 + i);
                acc ^= (v.x ^ v.y ^ v.z ^ v.w);
            }
        }
        if (tid == 0 && sink != nullptr) *sink = acc;
    } else {
        for (int s = 0; s < nseg; ++s) {
            const uint8_t* p = sec4_base + plan->seg_off[s];
            const size_t n128 = (size_t)(plan->seg_len[s] >> 7);
            for (size_t i = tid; i < n128; i += stride) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(p + i * 128ull));
#else
                acc ^= __ldcg(reinterpret_cast<const uint32_t*>(p + i * 128ull));
#endif
            }
        }
        if (tid == 0 && sink != nullptr && acc == 0xFFFFFFFFu) *sink = acc;
    }
}

// 1-block (128-thread) stable partition of tb.active[0..nact-1]: prefetched experts (in plan->mask) first, then cold experts.
// Pure permutation of tb.active[] preserving ascending expert-id order within each half; zero change to any other table word.
__global__ void __launch_bounds__(128) k_ink_xpf_reorder_active(
    InkMoeTables tb,
    const XpfPlan* __restrict__ plan) {
    __shared__ int s_hit[kInkExperts];
    __shared__ int s_miss[kInkExperts];
    const int t = threadIdx.x;
    const int nact = *tb.nact;
    if (nact <= 1 || nact > kInkExperts) return;

    int e = -1;
    int hit = 0;
    int miss = 0;
    if (t < nact) {
        e = tb.active[t];
        const bool h = (e >= 0 && e < kInkExperts) && (((plan->mask[e >> 6] >> (e & 63)) & 1ull) != 0ull);
        hit = h ? 1 : 0;
        miss = h ? 0 : 1;
    }
    s_hit[t] = hit;
    s_miss[t] = miss;
    __syncthreads();

#pragma unroll
    for (int d = 1; d < kInkExperts; d <<= 1) {
        int ah = 0, am = 0;
        if (t >= d) { ah = s_hit[t - d]; am = s_miss[t - d]; }
        __syncthreads();
        s_hit[t] += ah;
        s_miss[t] += am;
        __syncthreads();
    }

    const int n_hit = s_hit[nact - 1];
    if (n_hit == 0 || n_hit == nact) return;
    if (t < nact) {
        const int dst = hit ? (s_hit[t] - 1) : (n_hit + s_miss[t] - 1);
        tb.active[dst] = e;
    }
}

struct InkXpfState {
    bool         ready = false;
    cudaStream_t st = nullptr;
    cudaEvent_t  ev_fork = nullptr;
    cudaEvent_t  ev_join = nullptr;
    int32_t*     d_prev_cnt = nullptr;   // [kMaxCoreLayers * kInkExperts]
    XpfPlan*     d_plan = nullptr;       // [1]
    uint32_t*    d_sink = nullptr;       // [1]
    uint32_t     budget_bytes = 0u;
    int          ctas = 0;
    int          glob_mode = 1;
    int          part_mode = 0;
    int          pf_mode = 0;
    int          l2_bytes = 0;
    int          sm_count = 0;
    int          prio = 0;

    void free_all() noexcept {
        if (st)      { (void)cudaStreamDestroy(st); st = nullptr; }
        if (ev_fork) { (void)cudaEventDestroy(ev_fork); ev_fork = nullptr; }
        if (ev_join) { (void)cudaEventDestroy(ev_join); ev_join = nullptr; }
        if (d_prev_cnt) { (void)cudaFree(d_prev_cnt); d_prev_cnt = nullptr; }
        if (d_plan)     { (void)cudaFree(d_plan); d_plan = nullptr; }
        if (d_sink)     { (void)cudaFree(d_sink); d_sink = nullptr; }
        ready = false;
        (void)cudaGetLastError();
    }

    void init(int dev) noexcept {
        if (ready) return;
        int least = 0, greatest = 0;
        (void)cudaDeviceGetStreamPriorityRange(&least, &greatest);
        (void)cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev);
        (void)cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
        prio = least;
        const int mb_env = ink_trace::xpf_mb();
        budget_bytes = (mb_env > 0) ? ((uint32_t)mb_env << 20)
                                    : ((l2_bytes > 0) ? (uint32_t)(l2_bytes / 2) : (32u << 20));
        const int c_env = ink_trace::xpf_ctas();
        ctas = (c_env > 0) ? c_env : std::max(4, std::min(24, (sm_count > 0 ? sm_count : 64) / 5));
        glob_mode = ink_trace::xpf_glob();
        part_mode = ink_trace::xpf_part();
        pf_mode   = ink_trace::xpf_mode();

        const size_t cnt_b = (size_t)kMaxCoreLayers * kInkExperts * sizeof(int32_t);
        bool ok = true;
        ok = ok && (cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, least) == cudaSuccess);
        ok = ok && (cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming) == cudaSuccess);
        ok = ok && (cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming) == cudaSuccess);
        ok = ok && (cudaMalloc(&d_prev_cnt, cnt_b) == cudaSuccess);
        ok = ok && (cudaMemset(d_prev_cnt, 0, cnt_b) == cudaSuccess);
        ok = ok && (cudaMalloc(&d_plan, sizeof(XpfPlan)) == cudaSuccess);
        ok = ok && (cudaMalloc(&d_sink, sizeof(uint32_t)) == cudaSuccess);
        if (!ok) {
            free_all();
            return;
        }
        ready = true;
    }

    void fork_prefetch(cudaStream_t main_st, const uint8_t* sec4_base, const InkExpertDev* experts, int core_slot) const {
        if (!ready || core_slot < 0 || core_slot >= kMaxCoreLayers) return;
        ink_trace::xpf_ran((double)l2_bytes / 1048576.0, (double)budget_bytes / 1048576.0,
                           ctas, glob_mode, part_mode, pf_mode, sm_count, prio);
        cudaEventRecord(ev_fork, main_st);
        cudaStreamWaitEvent(st, ev_fork, 0);
        k_ink_xpf_plan<<<1, 128, 0, st>>>(d_prev_cnt + (size_t)core_slot * kInkExperts, experts, budget_bytes, part_mode, d_plan);
        if (pf_mode == 1) k_ink_xpf_prefetch<1><<<(unsigned)ctas, 256, 0, st>>>(sec4_base, d_plan, d_sink);
        else              k_ink_xpf_prefetch<0><<<(unsigned)ctas, 256, 0, st>>>(sec4_base, d_plan, d_sink);
        cudaEventRecord(ev_join, st);
    }

    void save_counts(cudaStream_t main_st, const int32_t* tb_cnt, int core_slot) const {
        if (!ready || core_slot < 0 || core_slot >= kMaxCoreLayers || tb_cnt == nullptr) return;
        cudaMemcpyAsync(d_prev_cnt + (size_t)core_slot * kInkExperts, tb_cnt,
                        (size_t)kInkExperts * sizeof(int32_t), cudaMemcpyDeviceToDevice, main_st);
    }
};

}  // namespace strata::ink::ink_xpf
