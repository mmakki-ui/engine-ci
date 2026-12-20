// core/one_graph_host.hpp - A3 (AOT2): host nodes in a CUDA graph, one implementation for both models (FABLE-PLAN-2040 19.12.2 row A3). ASD-STE100.
// Purpose: a step with a CPU-lane visit stays one CUDA graph. The CPU-lane work runs as a host node (cudaLaunchHostFunc) in stream order,
// on a side stream that forks from the main stream and joins back. A host node must not call any CUDA function (CUDA rule).
// Switch: STRATA_ONE_GRAPH_HOST. Unset, empty or 0 = the parent eager path, bit for bit. 1 = on. Any other value = a fault, exit 2.
// Model data comes in as arguments (rows, layer, predicates): no model name and no model constant in this file.
// Source of the grouping rule (moved, same text): the caller's eid_to_grp loop of the hybrid expert visit (M = 2..16).
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <vector>
#include <cuda_runtime.h>
#include "../core/one_graph_host_env.hpp"   // kEnv, mode(), on(): CUDA-free, also read by the start of each caller
#include "../core/one_place.hpp"

namespace one_graph_host {


// The control block of a visit. Mapped host memory: the host node writes it, the next kernel of the graph reads it (graph order).
struct Ctl {
    int32_t np = 0;     // the pairs that the CPU lane filled
    int32_t pad = 0;
    uint64_t lo = 0;    // the CPU experts of the visit: bit e of a 128 bit mask (e < 64 in lo)
    uint64_t hi = 0;
};

// One host node context. It lives as long as the process: a graph keeps the pointer. owner = the engine (a model object), layer, rows.
struct VisitCtx {
    void* owner = nullptr;
    int layer = 0;
    int rows = 0;
};

struct State {
    bool ready = false;      // the resources exist (made before a capture)
    bool failed = false;     // the resources could not be made: the parent path stays
    bool armed = false;      // this step takes the host node path (set by the step before the capture or the eager emit)
    int armed_m = 0;         // the rows of the armed step
    uint32_t epoch = 0;      // plan epoch: plan_event() at each plan change (slab demote or promote), ++ in destroy(); an armed graph key holds it
    cudaStream_t side = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    Ctl* ctl = nullptr;      // mapped host memory
    Ctl* d_ctl = nullptr;    // its device address
    float* d_y = nullptr;    // device addresses of the staging rows and pair ids of the lane (the host buffers are the model's)
    int32_t* d_p = nullptr;
    std::deque<VisitCtx> ctxs;   // stable addresses
    // the visit scratch: only the host nodes of one visit use it, visits run in stream order
    std::vector<int> pair_p;
    std::vector<int> pair_e;
    int np = 0;
    std::vector<int> cpu_eids;
    int n_cpu = 0;
    std::vector<uint64_t> mask_words;
    std::vector<uint8_t> seen_buf;
    std::vector<uint8_t> is_cpu_buf;

    // Make the stream, the two events and the control block. Call before a capture: these calls are not allowed in a capture.
    cudaError_t init() {
        if (ready) return cudaSuccess;
        cudaError_t e = cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking);
        if (e == cudaSuccess) e = cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming);
        if (e == cudaSuccess) e = cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming);
        if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void**>(&ctl), sizeof(Ctl), cudaHostAllocMapped);
        if (e == cudaSuccess) { *ctl = Ctl(); e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ctl), ctl, 0); }
        if (e != cudaSuccess) { destroy(); failed = true; return e; }
        ready = true;
        return cudaSuccess;
    }
    // A host buffer that the kernel must read: its device address (UVA gives the same address; not verified on the box).
    cudaError_t map_rows(float* h_y, int32_t* h_p) {
        cudaError_t e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_y), h_y, 0);
        if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_p), h_p, 0);
        if (e != cudaSuccess) { d_y = nullptr; d_p = nullptr; (void)cudaGetLastError(); }
        return e;
    }
    void plan_event() { ++epoch; }
    // Free the resources, clear the state flags. The model adapter calls it where the host buffers that map_rows used are freed.
    void destroy() {
        if (side) (void)cudaStreamSynchronize(side);
        if (ev_join) cudaEventDestroy(ev_join);
        if (ev_fork) cudaEventDestroy(ev_fork);
        if (side) cudaStreamDestroy(side);
        if (ctl) cudaFreeHost(ctl);
        ev_join = ev_fork = nullptr; side = nullptr; ctl = nullptr; d_ctl = nullptr; d_y = nullptr; d_p = nullptr;
        ready = false; failed = false; armed = false; armed_m = 0;
        ++epoch;
    }
    VisitCtx* add(void* owner, int layer, int rows) {
        ctxs.push_back(VisitCtx{owner, layer, rows});
        return &ctxs.back();
    }
    // fork: the side stream waits for all work that the main stream has now. join: the main stream waits for all work of the side stream.
    // In a capture the two pairs become graph edges; in eager mode they are the normal stream order.
    cudaError_t fork(cudaStream_t st) {
        cudaError_t e = cudaEventRecord(ev_fork, st);
        return e != cudaSuccess ? e : cudaStreamWaitEvent(side, ev_fork, 0);
    }
    cudaError_t join(cudaStream_t st) {
        cudaError_t e = cudaEventRecord(ev_join, side);
        return e != cudaSuccess ? e : cudaStreamWaitEvent(st, ev_join, 0);
    }
};

// The host node of a stream. fn must not call any CUDA function.
inline cudaError_t launch_host(cudaStream_t st, void (CUDART_CB* fn)(void*), void* ud) { return cudaLaunchHostFunc(st, fn, ud); }

[[noreturn]] inline void fault(const char* why) { strata::one::env::stop(kEnv, why); }

// The CPU pairs of a visit that a static table sent to the CPU. idx[n]: the picks of the rows in pair order (pair id = the position).
// cand(e): the expert is a candidate of the table rule. stray(e): the expert is off the card in a way that this path cannot serve (a fault).
// to_cpu(e): the table value. Fills s.pair_p/pair_e/np, s.cpu_eids/n_cpu (first appearance order) and the 128 bit mask in c.
// n_link: the candidates that stay on the card. Returns 0, or -1 when a stray pick or a mask overflow makes the visit unsafe.
template <class Cand, class Stray, class ToCpu>
inline int route_by_table(const int32_t* idx, int n, int n_experts, Cand cand, Stray stray, ToCpu to_cpu, State& s, Ctl& c, int& n_link) {
    s.pair_p.clear(); s.pair_e.clear(); s.cpu_eids.clear();
    s.np = 0; s.n_cpu = 0; n_link = 0; c.lo = 0ull; c.hi = 0ull;
    if (n_experts < 0 || n < 0) return -1;
    const int max_exp = static_cast<int>(one_row("pair.graph_host.max_experts"));
    if (max_exp >= 1 && n_experts > max_exp) return -1;
    s.seen_buf.assign(static_cast<size_t>(n_experts), 0u);
    s.is_cpu_buf.assign(static_cast<size_t>(n_experts), 0u);
    s.mask_words.assign(static_cast<size_t>((n_experts + 63) / 64), 0ull);
    for (int p = 0; p < n; ++p) {
        const int e = idx[p];
        if (e < 0 || e >= n_experts) continue;
        if (stray(e)) return -1;
        if (!cand(e) || s.seen_buf[e]) continue;
        s.seen_buf[e] = 1u;
        if (to_cpu(e)) {
            s.is_cpu_buf[e] = 1u;
            s.mask_words[static_cast<size_t>(e >> 6)] |= 1ull << (e & 63);
            if (e < 64) c.lo |= 1ull << e; else if (e < 128) c.hi |= 1ull << (e - 64);
            s.cpu_eids.push_back(e);
        } else {
            ++n_link;
        }
    }
    s.n_cpu = static_cast<int>(s.cpu_eids.size());
    for (int p = 0; p < n; ++p) {
        const int e = idx[p];
        if (e >= 0 && e < n_experts && s.is_cpu_buf[e]) {
            s.pair_p.push_back(p);
            s.pair_e.push_back(e);
        }
    }
    s.np = static_cast<int>(s.pair_p.size());
    c.np = s.np;
    return 0;
}

// The groups of one expert (one body read for all its pairs). G has eid, count, pids[...], out_slots[...]. Returns the number of groups, -1 for bad input.
template <class G>
inline int group_pairs(const int* pid, const int* eid, int np, int n_experts, G* g) {
    if (n_experts < 0 || np < 0) return -1;
    std::vector<int> to_grp(static_cast<size_t>(n_experts), -1);
    int ng = 0;
    for (int j = 0; j < np; ++j) {
        const int e = eid[j];
        if (e < 0 || e >= n_experts) return -1;
        int gi = to_grp[e];
        if (gi < 0) { gi = ng++; to_grp[e] = gi; g[gi].eid = e; g[gi].count = 0; }
        const int slot_cap = static_cast<int>(sizeof(g[gi].pids) / sizeof(g[gi].pids[0]));
        if (g[gi].count < slot_cap) { const int k = g[gi].count++; g[gi].pids[k] = pid[j]; g[gi].out_slots[k] = j; }
    }
    return ng;
}
template <class G>
inline int group_pairs(const std::vector<int>& pid, const std::vector<int>& eid, int np, int n_experts, G* g) {
    return group_pairs(pid.data(), eid.data(), np, n_experts, g);
}

}  // namespace one_graph_host
