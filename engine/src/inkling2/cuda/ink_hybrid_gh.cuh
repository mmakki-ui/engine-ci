// ink_hybrid_gh.cuh - A3 (AOT2) Inkling2 adapter of core/one_graph_host.hpp (FABLE-PLAN-2040 19.12.2 row A3). ASD-STE100.
// A hybrid visit with CPU-lane work becomes a visit of host nodes: a step with such visits stays one CUDA graph.
// Included by ink_hybrid.cuh after InkHybridEngine and before launch_ink_moe_hybrid. Used only with STRATA_ONE_GRAPH_HOST=1 (gh.armed).
// Parent lines are not changed: the parent eager visit stays in launch_ink_moe_hybrid and runs whenever gh.armed is false.
// Host node rule: the node functions below call no CUDA function. Bit-equal rule: same pair order, same group order, same kernels body.
#pragma once
#include "../../one/opt/one_graph_host.hpp"

// The scatter of the CPU rows: the body of k_ink_scatter_cpu_pairs; the pair count comes from the control block (a fixed grid).
__global__ void __launch_bounds__(256) k_ink_scatter_cpu_pairs_ctl(
    const float* __restrict__ src_y, const int32_t* __restrict__ pair_idx, const float* __restrict__ topk_w,
    float* __restrict__ y_pair, const one_graph_host::Ctl* __restrict__ ctl) {
    const int j = blockIdx.x;
    if (j >= ctl->np) return;
    const int pid = pair_idx[j];
    const float rw = topk_w[pid];
    const float4* s4 = reinterpret_cast<const float4*>(src_y + (size_t)j * kInkHidden);
    float4* d4 = reinterpret_cast<float4*>(y_pair + (size_t)pid * kInkHidden);
    for (int i = threadIdx.x; i < (kInkHidden / 4); i += 256) {
        const float4 v = s4[i];
        d4[i] = make_float4(v.x * rw, v.y * rw, v.z * rw, v.w * rw);
    }
}

// The body of k_ink_b1_mask_tier2; the 128 bit mask comes from the control block.
__global__ void k_ink_b1_mask_tier2_ctl(InkExpertDev* tab, const one_graph_host::Ctl* ctl) {
    const int e = static_cast<int>(threadIdx.x);
    if (e < kInkExperts) {
        const uint64_t w = e < 64 ? ctl->lo : ctl->hi;
        if ((w >> (e & 63)) & 1ull) tab[e].tier = 2;
    }
}

namespace ink_gh {

using one_graph_host::VisitCtx;

inline InkHybridEngine& eng(void* p) { return *static_cast<InkHybridEngine*>(static_cast<VisitCtx*>(p)->owner); }

// Host node, M = 1 (the ink/cpuk lane): the pick scan and the lane run of the parent M = 1 block, in one node on the side stream.
// h_v_idx and h_v_x are filled by the copies before the node (graph order).
inline void CUDART_CB node_m1(void* p) {
    InkHybridEngine& hyb = eng(p);
    const int ip = static_cast<VisitCtx*>(p)->layer;
    int ng = 0;
    for (int k = 0; k < kInkTopK; ++k) {
        const int e = hyb.h_v_idx[k];
        const int key = ip * kInkExperts + e;
        if (e >= 0 && e < kInkExperts) (void)hyb.pick_lost(key);   // FIX-INK-POOL17 item 2b
        if (e >= 0 && e < kInkExperts &&
            (hyb.host_meta[key].body != nullptr || hyb.host_meta[key].cold_ssd) &&
            (hyb.key_to_slot.empty() || hyb.key_to_slot[key] < 0) &&
            (hyb.e2_tier.empty() || hyb.e2_tier[key] == 2)) {
            auto& grp = hyb.verify_groups[ng];
            grp.eid = e; grp.count = 1; grp.pids[0] = k; grp.out_slots[0] = ng;
            ++ng;
        }
    }
    hyb.gh.ctl->np = ng;
    if (ng == 0) return;
    const double t0 = ink_trace::on() ? ink_trace::now_ms() : 0.0;
    hyb.run_verify_groups(ip, ng);
    if (ink_trace::on()) {
        long long b = 0;
        for (int gi = 0; gi < ng; ++gi) b += hyb.host_meta[ip * kInkExperts + hyb.verify_groups[gi].eid].body_bytes;
        const long long ns = ink_trace::H1Acc::ns_since(t0);
        ink_trace::H1Acc::add(hyb.h1.rings, 1);
        ink_trace::H1Acc::add(hyb.h1.t2, ng);
        ink_trace::H1Acc::add(hyb.h1.t2_uniq, ng);
        ink_trace::H1Acc::add(hyb.h1.cpu_body_b, b);
        ink_trace::H1Acc::add(hyb.h1.act_b, (long long)(1 + ng) * kInkHidden * (long long)sizeof(float) + (long long)kInkTopK * (long long)sizeof(int32_t));
        ink_trace::H1Acc::add(hyb.h1.cpu_ns, ns);
        ink_trace::H1Acc::hi(hyb.h1.cpu_ns_max, ns);
    }
}

// Host node 1, M = 2..16 (route, on the main stream): the static route table (b1_route) on the picks of the rows (h_v_idx).
// It writes the 128 bit mask and the pair count into the control block; the table mask kernel and the lane node read them.
inline void CUDART_CB node_route(void* p) {
    InkHybridEngine& hyb = eng(p);
    const int ip = static_cast<VisitCtx*>(p)->layer;
    const int M = static_cast<VisitCtx*>(p)->rows;
    const size_t base = static_cast<size_t>(ip) * kInkExperts;
    int n_link = 0;
    const int rc = one_graph_host::route_by_table(
        hyb.h_v_idx, M * kInkTopK, kInkExperts,
        [&](int e) { return hyb.host_meta[base + e].body != nullptr && !hyb.e2_tier.empty() && hyb.e2_tier[base + e] == 1 &&
                            (hyb.key_to_slot.empty() || hyb.key_to_slot[base + e] < 0); },   // the b1_list rule of the parent
        [&](int e) { return (hyb.host_meta[base + e].body != nullptr && (hyb.key_to_slot.empty() || hyb.key_to_slot[base + e] < 0) &&
                            (hyb.e2_tier.empty() || hyb.e2_tier[base + e] == 2)) ||
                            hyb.pick_lost(base + e); },   // the host_list rule of the parent: a tier-2 pick is not served here; FIX-INK-POOL17 item 2b: a lost pick (no slot, no body, no disk source) is a stray too: one FAULT note, then the fault below
        [&](int e) { return hyb.b1_route[base + e] != 0; },                                   // b1_table_pick
        hyb.gh, *hyb.gh.ctl, n_link);
    if (rc != 0) one_graph_host::fault("graph host visit met a tier-2 pick or a mask overflow: the step must run eager");
    if (n_link + hyb.gh.n_cpu > 0) {   // the parent: b1_list not empty
        if (hyb.gh.n_cpu > 0) {
            if (hyb.b1_visits == 0) std::fprintf(stderr, "[ink-b1] first visit with CPU tier-1 experts: layer %d rows %d candidates %d cpu %d link %d (graph host)\n", ip, M, n_link + hyb.gh.n_cpu, hyb.gh.n_cpu, n_link);
            ++hyb.b1_visits;
            hyb.b1_cpu += hyb.gh.n_cpu;
        }
        hyb.b1_link += n_link;
    }
    ink_one_rows::route_note(static_cast<size_t>(n_link), static_cast<size_t>(hyb.gh.n_cpu));
}

// Host node 2, M = 2..16 (the CPU lane, on the side stream): the groups and the lane run of the parent block; no CUDA function.
inline void CUDART_CB node_lane(void* p) {
    InkHybridEngine& hyb = eng(p);
    auto& gh = hyb.gh;
    if (gh.np <= 0) return;
    const int ip = static_cast<VisitCtx*>(p)->layer;
    const int M = static_cast<VisitCtx*>(p)->rows;
    const int ng = one_graph_host::group_pairs(gh.pair_p, gh.pair_e, gh.np, kInkExperts, hyb.verify_groups);
    const double t0 = (ink_trace::on() || strata::lanetrace::on()) ? ink_trace::now_ms() : 0.0;
    hyb.run_verify_groups(ip, ng);
    if (ink_trace::on() || strata::lanetrace::on()) hyb.lane_run_note(ip, M, gh.np, ng, t0);
    const int cn = std::min(gh.n_cpu, 32);
    hyb.prev_cpu_n[ip] = cn;
    for (int i = 0; i < cn; ++i) hyb.prev_cpu_eids[ip][i] = gh.cpu_eids[i];
    if (ip + 1 < kInkPhysLayers && hyb.prev_cpu_n[ip + 1] > 0) hyb.kick_l3_prefetch(ip + 1, hyb.prev_cpu_eids[ip + 1], hyb.prev_cpu_n[ip + 1]);
}

// Make the resources before a capture (no allocation is allowed in a capture). False = the parent path stays (a line says why).
inline bool prepare(InkHybridEngine& hyb) {
    auto& gh = hyb.gh;
    if (gh.ready) return true;
    if (gh.failed) return false;
    if (!hyb.active || !hyb.h_v_idx || !hyb.h_v_x || !hyb.h_v_y || !hyb.h_v_p) { gh.failed = true; return false; }
    cudaError_t e = gh.init();
    if (e == cudaSuccess) e = gh.map_rows(hyb.h_v_y, hyb.h_v_p);
    if (e == cudaSuccess) e = hyb.b1_tab_ensure();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[one-graph-host] resources not made (cuda error %d): the parent eager path stays\n", static_cast<int>(e));
        gh.destroy(); gh.failed = true;
        return false;
    }
    return true;
}

// One visit as host nodes. Returns false when this visit is not for this path (the parent text runs). Needs gh.armed and armed_m == M.
inline bool visit(cudaStream_t st, const uint8_t* sec4_base, const InkExpertDev* experts, const InkLayerMoeInfo& info, int ip,
                  InkHybridEngine& hyb, const float* x_f32, float* y_out, int M, InkMoeWorkspace& ws, bool force_exact_dec) {
    auto& gh = hyb.gh;
    if (!gh.armed || gh.armed_m != M || !gh.ready || gh.d_y == nullptr) return false;
    if (M == 1) {
        if (!(ink_trace::cpuk() && hyb.h_v_idx && hyb.h_v_x && hyb.h_v_y && hyb.h_v_p)) return false;
        VisitCtx* c = gh.add(&hyb, ip, 1);
        INK_CK(cudaMemsetAsync(ws.y_pair, 0, (size_t)kInkTopK * kInkHidden * sizeof(float), st));
        INK_CK(cudaMemcpyAsync(hyb.h_v_idx, ws.topk_idx, (size_t)kInkTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        INK_CK(cudaMemcpyAsync(hyb.h_v_x, x_f32, (size_t)kInkHidden * sizeof(float), cudaMemcpyDeviceToHost, st));
        INK_CK(gh.fork(st));
        INK_CK(one_graph_host::launch_host(gh.side, node_m1, c));   // the lane runs while the card runs the other experts
        launch_ink_moe_dispatch_only(st, sec4_base, experts, info, x_f32, 1, ws, force_exact_dec, false);
        INK_CK(gh.join(st));
        k_ink_scatter_cpu_pairs_ctl<<<kInkTopK, 256, 0, st>>>(gh.d_y, gh.d_p, ws.topk_w, ws.y_pair, gh.d_ctl);
    } else {
        if (!hyb.b1_layer(ip, M) || hyb.b1_tab_d == nullptr || !hyb.h_v_idx || !hyb.h_v_x || !hyb.h_v_y || !hyb.h_v_p) return false;
        VisitCtx* c = gh.add(&hyb, ip, M);
        INK_CK(cudaMemsetAsync(ws.y_pair, 0, (size_t)M * kInkTopK * kInkHidden * sizeof(float), st));
        INK_CK(cudaMemcpyAsync(hyb.h_v_idx, ws.topk_idx, (size_t)M * kInkTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        INK_CK(cudaMemcpyAsync(hyb.h_v_x, x_f32, (size_t)M * kInkHidden * sizeof(float), cudaMemcpyDeviceToHost, st));
        INK_CK(one_graph_host::launch_host(st, node_route, c));
        INK_CK(gh.fork(st));
        INK_CK(one_graph_host::launch_host(gh.side, node_lane, c));   // the lane runs while the card runs the other experts
        INK_CK(cudaMemcpyAsync(hyb.b1_tab_d, experts, (size_t)kInkExperts * sizeof(InkExpertDev), cudaMemcpyDeviceToDevice, st));
        k_ink_b1_mask_tier2_ctl<<<1, kInkExperts, 0, st>>>(hyb.b1_tab_d, gh.d_ctl);
        launch_ink_moe_dispatch_only(st, sec4_base, hyb.b1_tab_d, info, x_f32, M, ws, force_exact_dec, false);
        INK_CK(gh.join(st));
        k_ink_scatter_cpu_pairs_ctl<<<M * kInkTopK, 256, 0, st>>>(gh.d_y, gh.d_p, ws.topk_w, ws.y_pair, gh.d_ctl);
    }
    dim3 rgrid((kInkHidden + 255) / 256, M);
    k_ink_moe_reduce8<<<rgrid, 256, 0, st>>>(ws.y_pair, y_out, M);
    return true;
}

}  // namespace ink_gh
