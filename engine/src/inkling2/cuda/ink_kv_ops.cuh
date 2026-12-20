// engine/src/inkling2/cuda/ink_kv_ops.cuh - Inkling2 non-paged KV boundary, KVC1 quantization, PFM & TM1 hooks (GAP 5).
// Delegates ALL chunk reclaim/promote to core one/core/one_mover.hpp (via one_main.cpp pool_hooks when owned by core,
// or m.elastic_sec4 + mover_ standalone) and boundary row calculations to one/core/one_kv.hpp (strata_kv_plan_move).
// Zero second mover body; zero InkE2 struct (retire row E5-R3-INK-029).
#pragma once

#include "ink_runner.cuh"
#include "ink_dspark.cuh"
#include "../../one/core/one_admit.hpp"
#include "../../one/core/one_kv.hpp"
#include "../../one/core/one_mover.hpp"
#include "../../one/core/one_place.hpp"
#include "../ink_one_rows.hpp"
#include "../ink_trace.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace strata::ink {

struct InkKvOps {
    static constexpr int kMaxFails = 3;

    InkCudaModel& m;
    InkCudaRunner& r;
    ::one_graph_cache::DropAll<::one_graph_cache::CudaApi> clear_graphs{r};
    InkDSpark* dsp = nullptr;
    int state = 0;                        // 0 off, 1 standby, 2 active
    int tier = 2;                         // 1 = pinned mapped arena, 2 = pageable arena
    cudaStream_t cst = nullptr;
    int base = 0;
    int hstride = 0;
    int ship = 0;
    int max_ctx = 0, slots = 1, n_arr = 2;
    size_t row[4] = {};
    int dev[kInkVisits] = {};
    uint8_t* hraw[kInkVisits][4] = {};
    uint8_t* hdev[kInkVisits][4] = {};
    int hiwater = 0;
    ink_trace::TestMode test{};
    int kv_phase = 0;
    int fails = 0;
    std::vector<int> tm1_hw;
    long long tm1_resets = 0;

    int64_t (*pool_reclaim_cb)(void* ctx, int64_t need_chunks) = nullptr;
    int64_t (*pool_promote_cb)(void* ctx, uint64_t avail_b) = nullptr;
    void* pool_cb_ctx = nullptr;
    int promote_refused = 0;              // review rank 17 item 5: promotes that the core pool refused for the room (not counted in fails)
    // FIX-INK-POOL17 item 3: the E2 is armed while it is active (state 2) and its moves are not stopped (kMaxFails). Only then does the family hold the pool hooks of the core.
    bool armed() const noexcept { return state == 2 && fails < kMaxFails; }

    InkKvOps(InkCudaModel& model, InkCudaRunner& runner, InkDSpark* drafter) : m(model), r(runner), dsp(drafter) {}
    InkKvOps(const InkKvOps&) = delete;
    InkKvOps& operator=(const InkKvOps&) = delete;
    ~InkKvOps() {
        if (cst) {
            cudaStreamSynchronize(cst);
            cudaStreamDestroy(cst);
            cst = nullptr;
        }
    }

    static double ms_now() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    double vfree_mib() const {
        size_t vf = 0, vt = 0;
        if (ink_cuda_mem_info(&vf, &vt, m.primary_gpu) != cudaSuccess) return -1.0;
        return static_cast<double>(vf) / 1048576.0;
    }
    int hyb_layers() const {
        int n = 0;
        for (uint8_t f : m.layer_has_host) n += f ? 1 : 0;
        return n;
    }
    long long off_card() const { return static_cast<long long>(m.n_host_experts + m.n_t1_experts); }

    // ink/pfm v2: long-read floor hint
    int64_t pfm_reserve_b = 0;
    bool pfm_held_room = false;
    void pfm_set_read_hint(int rem_tokens) {
        if (state != 2 || test.mode != 0) { pfm_reserve_b = 0; return; }
        const int W = static_cast<int>(ink_one_rows::rowi("pair.pf_macro.w"));
        const int64_t mr = static_cast<int64_t>(ink_one_rows::rowi("pair.pf_macro.reserve_mib")) << 20;
        if (rem_tokens > W && mr > 0) {
            pfm_reserve_b = std::max<int64_t>(ink_one_rows::e2_promo_margin_b(), mr);
            if (tier == 1 && m.hybrid.e2_arena_kind >= ink_trace::kArenaHugetlb) {
                const one_plan::PlanIn in = make_in(one_plan::kReset, 0, 0);
                const int64_t need_b = std::max<int64_t>(0, pfm_reserve_b - in.free_b);
                const uint64_t gran = m.e2_chunk_bytes();
                const int need = (need_b > 0 && gran > 0) ? static_cast<int>((need_b + gran - 1) / gran) : 0;
                const double t0 = ms_now();
                const int done = (need > 0 && !pfm_held_room) ? demote_chunks(need, "pfm") : 0;
                if (done > 0) pfm_held_room = true;
                if (done > 0)
                    ink_trace::pfm_run(0, done, 0, static_cast<double>(pfm_reserve_b) / 1048576.0, vfree_mib(),
                                       ms_now() - t0, m.hybrid.e2_arena_kind, m.hybrid.e2_arena_short ? 1 : 0);
            }
        } else {
            pfm_reserve_b = 0;
        }
    }

    // ---- visit descriptor helpers (ink/kvc1 v2: per-visit)
    bool f16() const { return r.kv_dtype == InkKvDtype::FP16; }
    bool vf16(int v) const { return r.kv_desc[v].kv_fmt == 0; }
    int vnarr(int v) const { return vf16(v) ? 2 : 4; }
    size_t vrow(int v, int a) const {
        const size_t kvd = static_cast<size_t>(kInkKVHeads) * kInkHeadDim;
        if (vf16(v)) return kvd * 2u;
        if (a == 0) return kvd;
        if (a == 1) return (r.kv_desc[v].kv_fmt == 3) ? (kvd / 2u) : kvd;
        return static_cast<size_t>(kInkKVHeads) * sizeof(float);
    }
    uint8_t* dptr(int v, int a) const {
        const InkKvVisitDesc& d = r.kv_desc[v];
        if (vf16(v)) return a == 0 ? reinterpret_cast<uint8_t*>(d.k_f16) : reinterpret_cast<uint8_t*>(d.v_f16);
        if (a == 0) return d.k_f8;
        if (a == 1) return d.v_f8;
        return a == 2 ? reinterpret_cast<uint8_t*>(d.k_sc) : reinterpret_cast<uint8_t*>(d.v_sc);
    }
    void set_dptr(int v, int a, uint8_t* p) {
        InkKvVisitDesc& d = r.kv_desc[v];
        if (vf16(v)) {
            if (a == 0) d.k_f16 = reinterpret_cast<__half*>(p); else d.v_f16 = reinterpret_cast<__half*>(p);
            return;
        }
        if (a == 0) d.k_f8 = p;
        else if (a == 1) d.v_f8 = p;
        else if (a == 2) d.k_sc = reinterpret_cast<float*>(p);
        else d.v_sc = reinterpret_cast<float*>(p);
    }
    uint8_t* hptr(int v, int a) const {
        const InkKvVisitDesc& d = r.kv_desc[v];
        if (vf16(v)) return a == 0 ? reinterpret_cast<uint8_t*>(d.h_k_f16) : reinterpret_cast<uint8_t*>(d.h_v_f16);
        if (a == 0) return d.h_k_f8;
        if (a == 1) return d.h_v_f8;
        return a == 2 ? reinterpret_cast<uint8_t*>(d.h_k_sc) : reinterpret_cast<uint8_t*>(d.h_v_sc);
    }
    void set_hptr(int v, int a, uint8_t* p) {
        InkKvVisitDesc& d = r.kv_desc[v];
        if (vf16(v)) {
            if (a == 0) d.h_k_f16 = reinterpret_cast<__half*>(p); else d.h_v_f16 = reinterpret_cast<__half*>(p);
            return;
        }
        if (a == 0) d.h_k_f8 = p;
        else if (a == 1) d.h_v_f8 = p;
        else if (a == 2) d.h_k_sc = reinterpret_cast<float*>(p);
        else d.h_v_sc = reinterpret_cast<float*>(p);
    }
    static float kvc1_fp16_to_f32(uint16_t h) noexcept {
        const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
        const uint32_t e = (h >> 10) & 0x1Fu;
        const uint32_t m = h & 0x3FFu;
        uint32_t bits = 0;
        if (e == 0) {
            if (m == 0) { bits = s; }
            else {
                uint32_t mm = m, ee = 113u;
                while ((mm & 0x400u) == 0u) { mm <<= 1; --ee; }
                bits = s | (ee << 23) | ((mm & 0x3FFu) << 13);
            }
        } else if (e == 31u) {
            bits = s | 0x7F800000u | (m << 13);
        } else {
            bits = s | ((e + 112u) << 23) | (m << 13);
        }
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    }
    static void kvc1_quant_fp16_rows(const uint16_t* src, int n_rows, bool is_k, InkKvDtype dst_dt,
                                     std::vector<uint8_t>& out_q, std::vector<float>& out_sc) {
        const bool q4 = (!is_k && dst_dt == InkKvDtype::K8V4);
        const size_t row_q = q4 ? ((size_t)kInkKVDim / 2u) : (size_t)kInkKVDim;
        out_q.assign((size_t)n_rows * row_q, 0);
        out_sc.assign((size_t)n_rows * kInkKVHeads, 1.0f);
        for (int p = 0; p < n_rows; ++p) {
            for (int h = 0; h < kInkKVHeads; ++h) {
                const size_t hbase = (size_t)p * kInkKVHeads + (size_t)h;
                const uint16_t* in_h = src + hbase * kInkHeadDim;
                float vals[kInkHeadDim];
                float am = 0.0f;
                for (int d = 0; d < kInkHeadDim; ++d) {
                    const float fv = kvc1_fp16_to_f32(in_h[d]);
                    vals[d] = fv;
                    const float af = std::fabs(fv);
                    if (af > am) am = af;
                }
                if (!q4) {
                    const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 1.0f;
                    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                    out_sc[hbase] = sc;
                    uint8_t* dq = out_q.data() + hbase * kInkHeadDim;
                    for (int d = 0; d < kInkHeadDim; ++d) {
                        const int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(vals[d] * inv))));
                        dq[d] = static_cast<uint8_t>(static_cast<int8_t>(q));
                    }
                } else {
                    const float sc = (am > 0.0f) ? (am * (1.0f / 7.0f)) : 1.0f;
                    const float inv = (am > 0.0f) ? (7.0f / am) : 0.0f;
                    out_sc[hbase] = sc;
                    uint8_t* dq = out_q.data() + hbase * (kInkHeadDim / 2);
                    for (int d = 0; d < kInkHeadDim; d += 2) {
                        const uint32_t q0 = static_cast<uint32_t>(std::max(-7, std::min(7, static_cast<int>(std::lrintf(vals[d] * inv)))) + 8);
                        const uint32_t q1 = static_cast<uint32_t>(std::max(-7, std::min(7, static_cast<int>(std::lrintf(vals[d + 1] * inv)))) + 8);
                        dq[d >> 1] = static_cast<uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4));
                    }
                }
            }
        }
    }
    bool kvc1_active = false, kvc1_logged = false;
    bool kvc1_convert_to_quant(int pos_max) {
        if (kvc1_active || slots != 1 || r.kv_dtype != InkKvDtype::FP16) return false;
        const double t0 = ms_now();
        INK_CK(cudaStreamSynchronize(r.st));
        const int hw = std::min(hiwater, max_ctx);
        const size_t kvd = static_cast<size_t>(kInkKVHeads) * kInkHeadDim;
        int nq = 0, ng = 0;
        size_t ppb = 0;
        std::vector<uint16_t> hk, hv;
        std::vector<uint8_t> qk, qv;
        std::vector<float> qks, qvs;
        for (int v = 0; v < kInkVisits; ++v) {
            InkKvVisitDesc& d = r.kv_desc[v];
            if (d.is_swa) continue;
            ++ng;
            const InkKvDtype vdt = r.kvc1_target_dtype(v);
            if (vdt == InkKvDtype::FP16 || d.kv_fmt != 0) {
                ppb += InkCudaRunner::kv_bytes_per_visit_pos(static_cast<InkKvDtype>(d.kv_fmt));
                continue;
            }
            const int d0 = dev[v];
            const int d_hw = std::min(d0, hw);
            const int h_hw = (hw > d0) ? (hw - d0) : 0;
            if (hw > 0) {
                hk.resize(static_cast<size_t>(hw) * kvd);
                hv.resize(static_cast<size_t>(hw) * kvd);
                if (d_hw > 0) {
                    INK_CK(cudaMemcpyAsync(hk.data(), d.k_f16, static_cast<size_t>(d_hw) * kvd * sizeof(uint16_t), cudaMemcpyDeviceToHost, r.st));
                    INK_CK(cudaMemcpyAsync(hv.data(), d.v_f16, static_cast<size_t>(d_hw) * kvd * sizeof(uint16_t), cudaMemcpyDeviceToHost, r.st));
                    INK_CK(cudaStreamSynchronize(r.st));
                }
                if (h_hw > 0 && hstride > 0 && hraw[v][0] && hraw[v][1]) {
                    const size_t hoff = static_cast<size_t>(d0 - base) * kvd * sizeof(uint16_t);
                    std::memcpy(hk.data() + static_cast<size_t>(d0) * kvd, hraw[v][0] + hoff, static_cast<size_t>(h_hw) * kvd * sizeof(uint16_t));
                    std::memcpy(hv.data() + static_cast<size_t>(d0) * kvd, hraw[v][1] + hoff, static_cast<size_t>(h_hw) * kvd * sizeof(uint16_t));
                }
                kvc1_quant_fp16_rows(hk.data(), hw, true, vdt, qk, qks);
                kvc1_quant_fp16_rows(hv.data(), hw, false, vdt, qv, qvs);
            }
            if (d.k_f16) { cudaFree(d.k_f16); d.k_f16 = nullptr; }
            if (d.v_f16) { cudaFree(d.v_f16); d.v_f16 = nullptr; }
            r.free_host_kv_visit(v);
            const size_t v_el = (vdt == InkKvDtype::K8V4) ? (kvd / 2u) : kvd;
            uint8_t* nk = nullptr; uint8_t* nv = nullptr; float* nks = nullptr; float* nvs = nullptr;
            if (d0 > 0) {
                INK_CK(cudaMalloc(&nk, static_cast<size_t>(d0) * kvd));
                INK_CK(cudaMalloc(&nv, static_cast<size_t>(d0) * v_el));
                INK_CK(cudaMalloc(&nks, static_cast<size_t>(d0) * kInkKVHeads * sizeof(float)));
                INK_CK(cudaMalloc(&nvs, static_cast<size_t>(d0) * kInkKVHeads * sizeof(float)));
            }
            d.k_f8 = nk; d.v_f8 = nv; d.k_sc = nks; d.v_sc = nvs;
            const size_t he = static_cast<size_t>(hstride) * kvd;
            const size_t hve = static_cast<size_t>(hstride) * v_el;
            const size_t hsc = static_cast<size_t>(hstride) * kInkKVHeads;
            bool hok = true;
            if (hstride > 0) {
                hok = r.alloc_mapped_host<uint8_t>(he, r.host_kv_raw_k[v], d.h_k_f8)
                   && r.alloc_mapped_host<uint8_t>(hve, r.host_kv_raw_v[v], d.h_v_f8)
                   && r.alloc_mapped_host<float>(hsc, r.host_kv_raw_ksc[v], d.h_k_sc)
                   && r.alloc_mapped_host<float>(hsc, r.host_kv_raw_vsc[v], d.h_v_sc);
            }
            if (!hok) { std::fprintf(stderr, "[ink-kvc1] FATAL host alloc failed on visit %d\n", v); return false; }
            d.kv_fmt = static_cast<uint8_t>(vdt);
            d.dev_cap = d0; d.host_cap = hstride; d.cap_pos = (hstride == 0) ? d0 : max_ctx;
            for (int a = 0; a < 4; ++a) {
                hraw[v][a] = raw_of(v, a);
                hdev[v][a] = hptr(v, a);
                if (hstride > 0 && hdev[v][a]) set_hptr(v, a, hdev[v][a] + static_cast<size_t>(d0 - base) * vrow(v, a));
            }
            if (d_hw > 0) {
                INK_CK(cudaMemcpyAsync(d.k_f8, qk.data(), static_cast<size_t>(d_hw) * kvd, cudaMemcpyHostToDevice, r.st));
                INK_CK(cudaMemcpyAsync(d.v_f8, qv.data(), static_cast<size_t>(d_hw) * v_el, cudaMemcpyHostToDevice, r.st));
                INK_CK(cudaMemcpyAsync(d.k_sc, qks.data(), static_cast<size_t>(d_hw) * kInkKVHeads * sizeof(float), cudaMemcpyHostToDevice, r.st));
                INK_CK(cudaMemcpyAsync(d.v_sc, qvs.data(), static_cast<size_t>(d_hw) * kInkKVHeads * sizeof(float), cudaMemcpyHostToDevice, r.st));
            }
            if (h_hw > 0 && hstride > 0 && hraw[v][0] && hraw[v][1] && hraw[v][2] && hraw[v][3]) {
                const size_t off0 = static_cast<size_t>(d0 - base) * vrow(v, 0);
                const size_t off1 = static_cast<size_t>(d0 - base) * vrow(v, 1);
                const size_t off2 = static_cast<size_t>(d0 - base) * vrow(v, 2);
                std::memcpy(hraw[v][0] + off0, qk.data() + static_cast<size_t>(d0) * kvd, static_cast<size_t>(h_hw) * kvd);
                std::memcpy(hraw[v][1] + off1, qv.data() + static_cast<size_t>(d0) * v_el, static_cast<size_t>(h_hw) * v_el);
                std::memcpy(hraw[v][2] + off2, qks.data() + static_cast<size_t>(d0) * kInkKVHeads, static_cast<size_t>(h_hw) * kInkKVHeads * sizeof(float));
                std::memcpy(hraw[v][3] + off2, qvs.data() + static_cast<size_t>(d0) * kInkKVHeads, static_cast<size_t>(h_hw) * kInkKVHeads * sizeof(float));
            }
            ++nq;
            ppb += InkCudaRunner::kv_bytes_per_visit_pos(vdt);
        }
        INK_CK(cudaStreamSynchronize(r.st));
        INK_CK(cudaMemcpy(r.d_kv_desc_arr, r.kv_desc, sizeof(r.kv_desc), cudaMemcpyHostToDevice));
        clear_graphs();
        kvc1_active = (nq > 0);
        if (kvc1_active && !kvc1_logged) {
            kvc1_logged = true;
            ink_trace::kvc1_run(ink_trace::kvc1(), pos_max, ink_trace::kvc1_min_ctx(), hw, nq, ng, ppb, r.kv_dev_ctx, r.kv_host_ctx, ms_now() - t0);
            ink_trace::kvc1_place(r.kv_dev_ctx, r.kv_host_ctx);
        }
        return kvc1_active;
    }
    void kvc1_revert_to_fp16() {
        if (!kvc1_active || slots != 1 || r.kv_dtype != InkKvDtype::FP16) return;
        INK_CK(cudaStreamSynchronize(r.st));
        const size_t kvd = static_cast<size_t>(kInkKVHeads) * kInkHeadDim;
        for (int v = 0; v < kInkVisits; ++v) {
            InkKvVisitDesc& d = r.kv_desc[v];
            if (d.is_swa) continue;
            if (d.kv_fmt == 0 && dev[v] > base) {
                if (d.k_f16) { cudaFree(d.k_f16); d.k_f16 = nullptr; }
                if (d.v_f16) { cudaFree(d.v_f16); d.v_f16 = nullptr; }
                if (base > 0) {
                    INK_CK(cudaMalloc(&d.k_f16, static_cast<size_t>(base) * kvd * sizeof(__half)));
                    INK_CK(cudaMalloc(&d.v_f16, static_cast<size_t>(base) * kvd * sizeof(__half)));
                }
                d.dev_cap = base;
                if (hstride == 0) d.cap_pos = base;
                dev[v] = base;
                if (hstride > 0) { set_hptr(v, 0, hdev[v][0]); set_hptr(v, 1, hdev[v][1]); }
                else if (ink_trace::kvoc()) {
                    r.free_host_kv_visit(v);
                    for (int a = 0; a < 4; ++a) { hraw[v][a] = nullptr; hdev[v][a] = nullptr; }
                }
                continue;
            }
            if (d.kv_fmt == 0) continue;
            if (d.k_f8) { cudaFree(d.k_f8); d.k_f8 = nullptr; }
            if (d.v_f8) { cudaFree(d.v_f8); d.v_f8 = nullptr; }
            if (d.k_sc) { cudaFree(d.k_sc); d.k_sc = nullptr; }
            if (d.v_sc) { cudaFree(d.v_sc); d.v_sc = nullptr; }
            r.free_host_kv_visit(v);
            if (base > 0) {
                INK_CK(cudaMalloc(&d.k_f16, static_cast<size_t>(base) * kvd * sizeof(__half)));
                INK_CK(cudaMalloc(&d.v_f16, static_cast<size_t>(base) * kvd * sizeof(__half)));
            }
            if (hstride > 0) {
                const size_t he = static_cast<size_t>(hstride) * kvd;
                INK_CK((r.alloc_mapped_host<__half>(he, r.host_kv_raw_k[v], d.h_k_f16) && r.alloc_mapped_host<__half>(he, r.host_kv_raw_v[v], d.h_v_f16)) ? cudaSuccess : cudaErrorMemoryAllocation);
            }
            d.kv_fmt = 0;
            d.dev_cap = base; d.host_cap = hstride; d.cap_pos = (hstride == 0) ? base : max_ctx;
            dev[v] = base;
            hraw[v][0] = raw_of(v, 0); hraw[v][1] = raw_of(v, 1); hraw[v][2] = nullptr; hraw[v][3] = nullptr;
            hdev[v][0] = hptr(v, 0);   hdev[v][1] = hptr(v, 1);   hdev[v][2] = nullptr; hdev[v][3] = nullptr;
        }
        INK_CK(cudaMemcpy(r.d_kv_desc_arr, r.kv_desc, sizeof(r.kv_desc), cudaMemcpyHostToDevice));
        clear_graphs();
        r.kv_dev_ctx = base;
        if (hstride > 0) {
            r.kv_host_ctx = max_ctx - base;
        } else {
            r.kv_alloc_ctx = base;
            r.kv_host_ctx = 0;
        }
        hiwater = 0;
        kvc1_active = false;
    }
    uint8_t* raw_of(int v, int a) const {
        void* p = (a == 0) ? r.host_kv_raw_k[v] : (a == 1) ? r.host_kv_raw_v[v] : (a == 2) ? r.host_kv_raw_ksc[v] : r.host_kv_raw_vsc[v];
        return static_cast<uint8_t*>(p);
    }

    bool activate(std::string& why) {
        if (!m.e2_loaded) { why = m.e2_why.empty() ? "the experts were not loaded in the E2 layout" : m.e2_why; return false; }
        if (ink_trace::pfdet_a4() && m.hybrid.e2_arena_mixed()) {
            why = "INK_PFDET_A4=1: the mixed 2 MB + 4 KB arena (ink/e2arena2 kind 4) stays in D1-standby";
            return false;
        }
        const bool kvoc_on = ink_trace::kvoc();
        if ((r.max_slots != 1 && !ink_trace::msfe2_slots(r.max_slots) && !ink_trace::ms3()) || r.kv_offload_mode != 0 || m.ls_active || m.ep2_active) {
            why = "KV ops need one slot (or MSFE2 slots), --kv-offload auto and one GPU";
            return false;
        }
        if (!kvoc_on) {
            if (r.kv_dev_ctx <= 0 || r.kv_host_ctx <= 0 || r.kv_alloc_ctx != r.max_ctx || r.kv_dev_ctx + r.kv_host_ctx != r.max_ctx) {
                why = "no host KV after init (the context fits the card), so there is nothing to move";
                return false;
            }
        } else {
            const bool split_ok = (r.kv_host_ctx > 0)
                ? (r.kv_dev_ctx >= 0 && r.kv_alloc_ctx == r.max_ctx && r.kv_dev_ctx + r.kv_host_ctx == r.max_ctx)
                : (r.kv_dev_ctx >= 0 && r.kv_alloc_ctx == r.kv_dev_ctx && r.kv_dev_ctx <= r.max_ctx);
            if (!split_ok) {
                why = "KVOC init split mismatch";
                return false;
            }
            if (r.kv_host_ctx == 0 && r.kv_dev_ctx >= r.max_ctx) {
                why = "full max_ctx already fits on the card (0 host KV, no growth needed)";
                return false;
            }
        }
        if (m.e2_chunk_bytes() == 0 || m.e2_cold_chunks() <= 0) { why = "no VMM cold chunks exist in the pool"; return false; }
        base = r.kv_dev_ctx;
        max_ctx = r.max_ctx;
        slots = r.max_slots;
        hstride = (r.kv_host_ctx > 0) ? (max_ctx - base) : 0;
        const InkKvDtype dt = r.kv_dtype;
        const size_t kvd = static_cast<size_t>(kInkKVHeads) * kInkHeadDim;
        n_arr = f16() ? 2 : 4;
        if (f16()) {
            row[0] = row[1] = kvd * sizeof(__half);
        } else {
            row[0] = kvd;
            row[1] = (dt == InkKvDtype::K8V4) ? (kvd / 2u) : kvd;
            row[2] = row[3] = static_cast<size_t>(kInkKVHeads) * sizeof(float);
        }
        int ng = 0;
        for (int v = 0; v < kInkVisits; ++v) {
            const InkKvVisitDesc& d = r.kv_desc[v];
            if (d.is_swa) continue;
            ++ng;
            const int expect_cap = (kvoc_on && hstride == 0) ? r.kv_alloc_ctx : max_ctx;
            if (d.dev_cap != base || d.host_cap != hstride || d.cap_pos != expect_cap) { why = "a global visit's KV is not the init split"; return false; }
            for (int a = 0; a < n_arr; ++a) {
                hraw[v][a] = raw_of(v, a);
                hdev[v][a] = hptr(v, a);
                if ((hstride > 0 && (!hraw[v][a] || !hdev[v][a])) || (base > 0 && !dptr(v, a))) {
                    why = "a global visit lacks its host or card array";
                    return false;
                }
            }
            dev[v] = base;
        }
        const int64_t ppg = static_cast<int64_t>(ng) * slots * static_cast<int64_t>(InkCudaRunner::kv_bytes_per_visit_pos(r.kv_dtype)) +
                            (m.man.has_dspark ? 4096 : 0);
        if (ink_trace::kv_set()) {
            std::vector<strata_kv_layer> kvtab;
            for (int v = 0; v < kInkVisits; ++v) {
                strata_kv_layer lay;
                const int ip = ink_visit_phys(v);
                lay.bytes_fp16 = r.kv_desc[v].is_swa ? 0 : static_cast<long long>(InkCudaRunner::kv_bytes_per_visit_pos(InkKvDtype::FP16));
                lay.cls = (ip >= m.man.c.core_start && ip < m.man.c.core_end) ? 1 : 2;
                kvtab.push_back(lay);
            }
            (void) ink_trace::kv_decide(slots, 0, kvtab.data(), static_cast<int>(kvtab.size()), 0, r.kv_dtype != InkKvDtype::FP16 ? 1 : 0, 1);
        }
        ship = base;
        if (m.e2_overhead_b > 0 && ppg > 0) {
            const int64_t add = (3 * static_cast<int64_t>(m.e2_overhead_b) / 4 + ppg - 1) / ppg;
            ship = static_cast<int>(std::min<int64_t>(max_ctx, (static_cast<int64_t>(base) + add + 255) / 256 * 256));
        }
        if (cudaStreamCreateWithFlags(&cst, cudaStreamNonBlocking) != cudaSuccess) {
            (void)cudaGetLastError();
            cst = nullptr;
            why = "cannot create the copy stream";
            return false;
        }
        return true;
    }
    void start() {
        test = ink_trace::e2_test_mode();
        init_mover();
        const int64_t es3_off = m.e2_off_card_chunks();
        std::string why;
        if (!activate(why)) {
            state = 1;
            if (ink_trace::pfdet() && ink_trace::df2() && m.e2_loaded && m.e2_tier1 && m.hybrid.e2_arena != nullptr) {
                tier = 1;
                e2_bind_.evict_tier = tier;
                e2_bind_.max_ctx = r.max_ctx;
                char pfsb[224];
                std::snprintf(pfsb, sizeof(pfsb), "\"at\":\"%s\",\"arena_kind\":%d,\"arena_mixed\":%d,\"arena_short\":%d,\"slabs\":%lld,\"es3_off\":%lld",
                              "activate", m.hybrid.e2_arena_kind, m.hybrid.e2_arena_mixed() ? 1 : 0, m.hybrid.e2_arena_short ? 1 : 0,
                              (long long)m.e2_cold_chunks(), (long long)es3_off);
                ink_trace::pfdet_rec("D1_STANDBY", pfsb);
            } else if (es3_off == 0) m.hybrid.e2_free_arena();
            else std::fprintf(stderr, "[ink-e2] standby with %lld chunks off the card from the load: the arena stays (tier 1)\n", (long long)es3_off);
            std::fprintf(stderr, "[ink-e2] standby: %s; the run takes the shipped path (arena released, experts stay on the card)\n", why.c_str());
            if (ink_trace::on()) ink_trace::t9("standby", -1, -1, 0, r.kv_dev_ctx, r.kv_dev_ctx, 0.0, 0, off_card(), 0, vfree_mib(), 0, 0, "standby");
            return;
        }
        if (ink_trace::auto_on() && !ink_trace::kvoc()) {
            const int thr = std::max(base, ship);
            if (max_ctx <= thr) {
                state = 1;
                if (cst) { cudaStreamDestroy(cst); cst = nullptr; }
                if (ink_trace::pfdet() && ink_trace::df2() && m.e2_loaded && m.e2_tier1 && m.hybrid.e2_arena != nullptr) {
                    tier = 1;
                    e2_bind_.evict_tier = tier;
                    e2_bind_.max_ctx = max_ctx;
                    char pfsb[224];
                    std::snprintf(pfsb, sizeof(pfsb), "\"at\":\"%s\",\"arena_kind\":%d,\"arena_mixed\":%d,\"arena_short\":%d,\"slabs\":%lld,\"es3_off\":%lld",
                                  "auto", m.hybrid.e2_arena_kind, m.hybrid.e2_arena_mixed() ? 1 : 0, m.hybrid.e2_arena_short ? 1 : 0,
                                  (long long)m.e2_cold_chunks(), (long long)es3_off);
                    ink_trace::pfdet_rec("D1_STANDBY", pfsb);
                } else if (es3_off == 0) m.hybrid.e2_free_arena();
                else std::fprintf(stderr, "[ink-e2] standby with %lld chunks off the card from the load: the arena stays (tier 1)\n", (long long)es3_off);
                std::fprintf(stderr, "[ink-e2] auto: standby: max context %d <= the move threshold %d (card part %d, shipped card part %d); "
                                     "no step can move (arena released, experts stay on the card)\n", max_ctx, thr, base, ship);
                if (ink_trace::on()) ink_trace::t9("standby", -1, -1, 0, r.kv_dev_ctx, r.kv_dev_ctx, 0.0, 0, off_card(), 0, vfree_mib(), 0, 0, "auto");
                return;
            }
            std::fprintf(stderr, "[ink-e2] auto: active, moves above %d positions (card part %d, shipped card part %d, max context %d)\n",
                         thr, base, ship, max_ctx);
        }
        state = 2;
        tier = m.e2_tier1 ? 1 : 2;
        e2_bind_.evict_tier = tier;
        e2_bind_.max_ctx = max_ctx;
        e2_bind_.st = cst;
        std::fprintf(stderr, "[ink-e2] active: card part %d of %d positions (host rows from %d; moves above %d); %lld chunks of %llu MiB "
                             "(%s); arena %.2f GB %s; demoted experts are tier %d; test %s\n",
                     base, max_ctx, base, ship, (long long)m.e2_cold_chunks(), (unsigned long long)(m.e2_chunk_bytes() >> 20), m.e2_order_src.c_str(),
                     static_cast<double>(m.hybrid.e2_arena_bytes) / 1e9, m.hybrid.e2_arena_kind >= 2 ? "pinned 2 MB" : "pageable", tier,
                     test.mode == 1 ? "kv" : (test.mode == 2 ? "demote" : "none"));
        if (ink_trace::on()) ink_trace::t9("init", -1, -1, tier, base, ship, 0.0, static_cast<long long>(m.e2_overhead_b), off_card(), 0, vfree_mib(), 0, 0, "init");
        if (test.mode == 2 && test.k > 0) (void)demote_chunks(test.k, "test");
    }

    InkCudaModel::E2MoverBind e2_bind_{};
    strata::one::mover::Mover mover_;
    void init_mover() {
        e2_bind_.m = &m;
        e2_bind_.evict_tier = m.e2_tier1 ? 1 : 2;
        e2_bind_.max_ctx = max_ctx > 0 ? max_ctx : r.max_ctx;
        e2_bind_.st = cst;
        e2_bind_.sync_fn = [this]() { sync_all(); if (cst) INK_CK(cudaStreamSynchronize(cst)); };   // INK-POOL: h2d_reload copies on cst; sync_all does not wait for it, and restore_publish follows the sync
        e2_bind_.pxc_fn = [this](int il) { return ::one_pxc::on() && pxc_upload(il); };
        e2_bind_.clear_graphs_fn = [this]() { clear_graphs(); };
        e2_bind_.bind_into(mover_);
    }
    std::vector<uint32_t> pxc_body;
    bool pxc_upload(int il) {
        const size_t NE = static_cast<size_t>(m.man.c.n_experts);
        const size_t n = static_cast<size_t>(kInkPhysLayers) * NE;
        if (m.hybrid.e2_tier.size() < n || m.hybrid.host_meta.size() < n) return false;
        if (pxc_body.size() != n) {
            pxc_body.assign(n, 0u);
            for (size_t k = 0; k < n; ++k) pxc_body[k] = m.hybrid.host_meta[k].body_bytes;
        }
        return ::one_pxc_g().on_upload(il, m.d_experts, kInkPhysLayers, static_cast<int>(NE), m.d_sec4, pxc_body.data(), m.hybrid.e2_tier.data(),
                                       m.e2_max_exp, ink_one_rows::floor_bytes());
    }
    void sync_all() {
        INK_CK(cudaStreamSynchronize(r.st));
        if (cst) INK_CK(cudaStreamSynchronize(cst));
        if (m.hybrid.active) {
            if (m.hybrid.promo_st) INK_CK(cudaStreamSynchronize(m.hybrid.promo_st));
            if (m.hybrid.pf_dma_st) INK_CK(cudaStreamSynchronize(m.hybrid.pf_dma_st));
        }
    }
    static const char* ink_h2_kind(const void* p) {
        if (p == nullptr) return "none";
        cudaPointerAttributes a{};
        if (cudaPointerGetAttributes(&a, p) != cudaSuccess) { (void)cudaGetLastError(); return "unknown"; }
        if (a.type == cudaMemoryTypeHost) return "pinned";
        if (a.type == cudaMemoryTypeDevice) return "device";
        if (a.type == cudaMemoryTypeManaged) return "managed";
        return "pageable";
    }
    const char* ink_h2_kv_kind() const {
        for (int v = 0; v < kInkVisits; ++v) if (!r.kv_desc[v].is_swa && hraw[v][0] != nullptr) return ink_h2_kind(hraw[v][0]);
        return "none";
    }

    int demote_chunks(int want_chunks, const char* why) {
        if (want_chunks <= 0) return 0;
        const int64_t avail = m.e2_res_chunks();
        const int64_t req = std::min<int64_t>(want_chunks, avail);
        if (req <= 0) return 0;
        const double t0 = ms_now();
        r.d2pf_flush(false);
        e2_bind_.st = cst ? cst : r.st;
        e2_bind_.evict_tier = tier;
        e2_bind_.max_ctx = max_ctx > 0 ? max_ctx : r.max_ctx;
        const int64_t before_off = off_card();
        const int64_t got = pool_reclaim_cb
            ? pool_reclaim_cb(pool_cb_ctx, req)
            : ((mover_.bound() && m.elastic_sec4.active())
                   ? strata::one::mover::reclaim_n(m.elastic_sec4, mover_, req, /*release_to_os=*/true)
                   : 0);
        if (got <= 0) return 0;
        reserve_memo_clear();   // the pool gave slab chunks back to the host: the card room changed
        if (tier == 2 && !m.hybrid.d_pf_stage[0] && !m.hybrid.pf_open(m.e2_max_exp)) {
            std::fprintf(stderr, "[ink-e2] demote %lld chunks: no VRAM for the stage buffers; undoing\n", (long long)got);
            ++fails;
            if (pool_promote_cb) (void)pool_promote_cb(pool_cb_ctx, static_cast<uint64_t>(got) * m.e2_chunk_bytes());
            else if (mover_.bound() && m.elastic_sec4.active()) (void)strata::one::mover::return_to_pool(m.elastic_sec4, mover_, got, /*allow_os_alloc=*/true);
            return 0;
        }
        const long long bytes = static_cast<long long>(got) * static_cast<long long>(m.e2_chunk_bytes());
        const double ms = ms_now() - t0;
        std::fprintf(stderr, "[ink-e2] demote %lld chunks (%s): %lld experts moved off card, %.1f MiB freed, %.1f ms; off the card %lld, tier %d\n",
                     (long long)got, why, (long long)(off_card() - before_off), static_cast<double>(bytes) / 1048576.0, ms, off_card(), tier);
        if (ink_trace::on()) ink_trace::t9x_set(ms, 0.0, 0.0, bytes, "none");
        if (ink_trace::on()) ink_trace::t9("demote", static_cast<int>(m.e2_off_card_chunks()), -1, tier, r.kv_dev_ctx, r.kv_dev_ctx, ms, 0,
                                           off_card(), hyb_layers(), vfree_mib(), 0, 0, why);
        return static_cast<int>(got);
    }
    int promote_chunks(int want_chunks, const char* why) {
        if (want_chunks <= 0) return 0;
        const int64_t off_c = m.e2_off_card_chunks();
        const int64_t req = std::min<int64_t>(want_chunks, off_c);
        if (req <= 0) return 0;
        const double t0 = ms_now();
        r.d2pf_flush(true);
        e2_bind_.st = cst ? cst : r.st;
        e2_bind_.evict_tier = tier;
        e2_bind_.max_ctx = max_ctx > 0 ? max_ctx : r.max_ctx;
        const int was = m.n_host_experts > 0 ? 2 : 1;
        const int64_t before_off = off_card();
        const uint64_t chunk_b = m.e2_chunk_bytes();
        const int64_t got = pool_promote_cb
            ? pool_promote_cb(pool_cb_ctx, static_cast<uint64_t>(req) * chunk_b)
            : ((mover_.bound() && m.elastic_sec4.active())
                   ? strata::one::mover::return_to_pool(m.elastic_sec4, mover_, req, /*allow_os_alloc=*/true)
                   : 0);
        if (got <= 0) {
            // Review rank 17 item 5: the core pool refuses a promote that does not fit the card room after its reserve. That is a refusal, not a failed move.
            // A refusal counts in promote_refused and never in fails (kMaxFails stops all moves, also the KV growth). The standalone mover keeps the old count.
            if (pool_promote_cb) ++promote_refused; else ++fails;
            std::fprintf(stderr, "[ink-e2] promote %lld chunks: %s; staying on host (failed moves %d of %d, refused promotes %d)\n", (long long)req,
                         pool_promote_cb ? "the pool refused: no card room after its reserve" : "no VRAM or copy failed", fails, kMaxFails, promote_refused);
            return 0;
        }
        reserve_memo_clear();   // slab chunks came back to the card: the card room changed
        const long long bytes = static_cast<long long>(got) * static_cast<long long>(chunk_b);
        const double ms = ms_now() - t0;
        std::fprintf(stderr, "[ink-e2] promote %lld chunks (%s): %lld experts back, %.1f MiB mapped, %.1f ms; off the card %lld\n",
                     (long long)got, why, (long long)(before_off - off_card()), static_cast<double>(bytes) / 1048576.0, ms, off_card());
        if (ink_trace::on()) ink_trace::t9x_set(0.0, ms, ms, bytes, "pinned");
        if (ink_trace::on()) ink_trace::t9("promote", static_cast<int>(m.e2_off_card_chunks()), -1, was, r.kv_dev_ctx, r.kv_dev_ctx, ms, bytes,
                                           off_card(), hyb_layers(), vfree_mib(), 0, 0, why);
        return static_cast<int>(got);
    }
    int promote_within_budget(const char* why, int64_t avail_b) {
        if (avail_b <= 0 || m.e2_off_card_chunks() <= 0) return 0;
        r.d2pf_flush(true);
        e2_bind_.st = cst ? cst : r.st;
        e2_bind_.evict_tier = tier;
        e2_bind_.max_ctx = max_ctx > 0 ? max_ctx : r.max_ctx;
        (void)why;
        reserve_memo_clear();   // a promote to a budget changes the card room
        if (pool_promote_cb) return static_cast<int>(pool_promote_cb(pool_cb_ctx, static_cast<uint64_t>(avail_b)));
        if (!mover_.bound() || !m.elastic_sec4.active()) return 0;
        return static_cast<int>(strata::one::mover::promote_to_budget(
            m.elastic_sec4, mover_, static_cast<uint64_t>(avail_b), 0ull, 0, /*allow_os_alloc=*/true));
    }

    unsigned long long kv_hash() {
        unsigned long long h = ink_trace::hash_seed();
        const int hw = std::min(hiwater, max_ctx);
        std::vector<uint8_t> buf;
        for (int v = 0; v < kInkVisits; ++v) {
            if (r.kv_desc[v].is_swa) continue;
            const int na = vnarr(v);
            for (int a = 0; a < na; ++a) {
                const size_t R = vrow(v, a);
                buf.resize(R);
                uint8_t* dp = dptr(v, a);
                for (int sl = 0; sl < slots; ++sl) {
                    const int dc = std::min(dev[v], hw);
                    for (int p = 0; p < dc; ++p) {
                        INK_CK(cudaMemcpy(buf.data(), dp + (static_cast<size_t>(sl) * static_cast<size_t>(dev[v]) + static_cast<size_t>(p)) * R,
                                          R, cudaMemcpyDeviceToHost));
                        h = ink_trace::hash_bytes(h, buf.data(), R);
                    }
                    for (int p = dev[v]; p < hw; ++p) {
                        const uint8_t* src = hraw[v][a] + (static_cast<size_t>(sl) * static_cast<size_t>(hstride) + static_cast<size_t>(p - base)) * R;
                        h = ink_trace::hash_bytes(h, src, R);
                    }
                }
            }
        }
        return h;
    }

    bool kv_move(int d1, const char* why, bool do_hash) {
        const strata_kv_move_plan mp0 = strata_kv_plan_move(base, d1, base, max_ctx, hiwater, hstride > 0 ? 1 : 0);
        d1 = mp0.d1;
        bool need = false;
        for (int v = 0; v < kInkVisits; ++v) if (!r.kv_desc[v].is_swa && dev[v] != d1) need = true;
        if (!need) return true;
        if (ink_trace::kvoc() && hstride == 0 && r.kv_host_ctx > 0) return false;
        const int old = r.kv_dev_ctx;
        r.d2pf_flush(true);
        INK_CK(cudaStreamSynchronize(r.st));
        const unsigned long long h0 = do_hash ? kv_hash() : 0ULL;
        const double t0 = ms_now();
        long long bytes = 0;
        bool ok = true;
        int bad_v = -1;
        double ink_h2_kv_alloc = 0.0, ink_h2_kv_copy = 0.0, ink_h2_kv_free = 0.0;
        const bool per_arr = kvc1_active;
        for (int v = 0; v < kInkVisits && ok; ++v) {
            if (r.kv_desc[v].is_swa || dev[v] == d1) continue;
            const strata_kv_move_plan mp = strata_kv_plan_move(dev[v], d1, base, max_ctx, hiwater, hstride > 0 ? 1 : 0);
            const int d0 = mp.d0;
            const int na = vnarr(v);
            auto copy_slot_arr = [&](uint8_t* dst_dev, uint8_t* od, int a, const size_t R) {
                for (int sl = 0; sl < slots; ++sl) {
                    const size_t s0 = static_cast<size_t>(sl) * static_cast<size_t>(d0) * R;
                    const size_t s1 = static_cast<size_t>(sl) * static_cast<size_t>(mp.d1) * R;
                    const size_t hs = static_cast<size_t>(sl) * static_cast<size_t>(hstride) * R;
                    if (od && mp.keep_rows > 0) {
                        INK_CK(cudaMemcpyAsync(dst_dev + s1, od + s0, static_cast<size_t>(mp.keep_rows) * R, cudaMemcpyDeviceToDevice, r.st));
                        bytes += static_cast<long long>(mp.keep_rows) * static_cast<long long>(R);
                    }
                    if (hstride > 0 && hraw[v][a]) {
                        if (mp.h2d_rows > 0) {
                            INK_CK(cudaMemcpyAsync(dst_dev + s1 + static_cast<size_t>(mp.h2d_start) * R,
                                                   hraw[v][a] + hs + static_cast<size_t>(mp.h2d_start - base) * R,
                                                   static_cast<size_t>(mp.h2d_rows) * R, cudaMemcpyHostToDevice, r.st));
                            bytes += static_cast<long long>(mp.h2d_rows) * static_cast<long long>(R);
                        } else if (mp.d2h_rows > 0) {
                            INK_CK(cudaMemcpyAsync(hraw[v][a] + hs + static_cast<size_t>(mp.d2h_start - base) * R,
                                                   od + s0 + static_cast<size_t>(mp.d2h_start) * R,
                                                   static_cast<size_t>(mp.d2h_rows) * R, cudaMemcpyDeviceToHost, r.st));
                            bytes += static_cast<long long>(mp.d2h_rows) * static_cast<long long>(R);
                        }
                    }
                }
            };
            if (per_arr) {
                int moved_a = 0;
                for (int a = 0; a < na; ++a) {
                    const size_t R = vrow(v, a);
                    uint8_t* nw = nullptr;
                    const double a0 = ink_trace::on() ? ms_now() : 0.0;
                    if (cudaMalloc(&nw, static_cast<size_t>(slots) * static_cast<size_t>(mp.d1) * R) != cudaSuccess) {
                        (void)cudaGetLastError();
                        ok = false; bad_v = v;
                        if (ink_trace::on()) ink_h2_kv_alloc += ms_now() - a0;
                        break;
                    }
                    if (ink_trace::on()) ink_h2_kv_alloc += ms_now() - a0;
                    const double c0 = ink_trace::on() ? ms_now() : 0.0;
                    uint8_t* od = dptr(v, a);
                    copy_slot_arr(nw, od, a, R);
                    INK_CK(cudaStreamSynchronize(r.st));
                    const double f0 = ink_trace::on() ? ms_now() : 0.0;
                    if (ink_trace::on()) ink_h2_kv_copy += f0 - c0;
                    if (od) cudaFree(od);
                    set_dptr(v, a, nw);
                    if (hstride > 0 && hdev[v][a]) set_hptr(v, a, hdev[v][a] + static_cast<size_t>(mp.host_off) * R);
                    if (ink_trace::on()) ink_h2_kv_free += ms_now() - f0;
                    ++moved_a;
                }
                if (!ok) {
                    for (int a = 0; a < moved_a; ++a) {
                        const size_t R = vrow(v, a);
                        uint8_t* cur = dptr(v, a);
                        if (d0 == 0) {
                            if (cur) cudaFree(cur);
                            set_dptr(v, a, nullptr);
                            if (hstride > 0 && hdev[v][a]) set_hptr(v, a, hdev[v][a]);
                            continue;
                        }
                        uint8_t* rb = nullptr;
                        if (cudaMalloc(&rb, static_cast<size_t>(slots) * static_cast<size_t>(d0) * R) == cudaSuccess) {
                            for (int sl = 0; sl < slots; ++sl) {
                                INK_CK(cudaMemcpyAsync(rb + static_cast<size_t>(sl) * static_cast<size_t>(d0) * R,
                                                       cur + static_cast<size_t>(sl) * static_cast<size_t>(mp.d1) * R,
                                                       static_cast<size_t>(mp.keep_rows) * R, cudaMemcpyDeviceToDevice, r.st));
                            }
                            INK_CK(cudaStreamSynchronize(r.st));
                            cudaFree(cur);
                            set_dptr(v, a, rb);
                            if (hstride > 0 && hdev[v][a]) set_hptr(v, a, hdev[v][a] + static_cast<size_t>(d0 - base) * R);
                        } else { (void)cudaGetLastError(); }
                    }
                    break;
                }
            } else {
                uint8_t* nw[4] = {};
                const double a0 = ink_trace::on() ? ms_now() : 0.0;
                for (int a = 0; a < na; ++a) {
                    if (cudaMalloc(&nw[a], static_cast<size_t>(slots) * static_cast<size_t>(mp.d1) * vrow(v, a)) != cudaSuccess) {
                        (void)cudaGetLastError();
                        nw[a] = nullptr;
                        for (int b = 0; b < a; ++b) cudaFree(nw[b]);
                        ok = false; bad_v = v;
                        break;
                    }
                }
                if (ink_trace::on()) ink_h2_kv_alloc += ms_now() - a0;
                if (!ok) break;
                const double c0 = ink_trace::on() ? ms_now() : 0.0;
                for (int a = 0; a < na; ++a) copy_slot_arr(nw[a], dptr(v, a), a, vrow(v, a));
                INK_CK(cudaStreamSynchronize(r.st));
                const double f0 = ink_trace::on() ? ms_now() : 0.0;
                if (ink_trace::on()) ink_h2_kv_copy += f0 - c0;
                for (int a = 0; a < na; ++a) {
                    if (dptr(v, a)) cudaFree(dptr(v, a));
                    set_dptr(v, a, nw[a]);
                    if (hstride > 0 && hdev[v][a]) set_hptr(v, a, hdev[v][a] + static_cast<size_t>(mp.host_off) * vrow(v, a));
                }
                if (ink_trace::on()) ink_h2_kv_free += ms_now() - f0;
            }
            r.kv_desc[v].dev_cap = mp.d1;
            if (hstride == 0) r.kv_desc[v].cap_pos = mp.d1;
            dev[v] = mp.d1;
        }
        INK_CK(cudaMemcpy(r.d_kv_desc_arr, r.kv_desc, sizeof(r.kv_desc), cudaMemcpyHostToDevice));
        clear_graphs();
        int lo = max_ctx;
        for (int v = 0; v < kInkVisits; ++v) if (!r.kv_desc[v].is_swa) lo = std::min(lo, dev[v]);
        r.kv_dev_ctx = lo;
        if (hstride > 0) {
            r.kv_host_ctx = max_ctx - lo;
        } else {
            r.kv_alloc_ctx = lo;
            r.kv_host_ctx = 0;
        }
        const double ms = ms_now() - t0;
        const unsigned long long h1 = do_hash ? kv_hash() : 0ULL;
        if (!ok) {
            ++fails;
            std::fprintf(stderr, "[ink-e2] kv %s: no VRAM for visit %d's card array; it keeps its boundary\n", why, bad_v);
        }
        std::fprintf(stderr, "[ink-e2] kv %s: card part %d -> %d positions (hiwater %d), %.1f MiB copied, %.1f ms%s\n", why, old, lo, hiwater,
                     static_cast<double>(bytes) / 1048576.0, ms, do_hash ? (h0 == h1 ? "; row hash equal" : "; ROW HASH DIFFERS") : "");
        if (ink_trace::on()) ink_trace::t9x_set(ink_h2_kv_free, ink_h2_kv_alloc, ink_h2_kv_copy, -1, ink_h2_kv_kind());
        if (ink_trace::on()) ink_trace::t9("kv", -1, -1, 0, old, lo, ms, bytes, off_card(), hyb_layers(), vfree_mib(), h0, h1, ok ? why : "short");
        reserve_memo_clear();   // the card KV length changed
        return ok;
    }

    one_plan::PlanIn make_in(int event, int pos_max, int M) const {
        one_plan::PlanIn in;
        in.event = event;
        in.pos_max = pos_max;
        in.M = M;
        in.kv_dev = r.kv_dev_ctx;
        in.kv_base = base;
        in.kv_ship = ship;
        in.max_ctx = max_ctx;
        in.tier = tier;
        size_t vf = 0, vt = 0;
        res_last_vf = -1;
        if (ink_cuda_mem_info(&vf, &vt, m.primary_gpu) == cudaSuccess) { in.free_b = static_cast<int64_t>(vf); res_last_vf = in.free_b; }
        in.free_b += static_cast<int64_t>(r.d2pf_slack_bytes());
        in.floor_b = ink_one_rows::plan_floor_bytes();
        in.stage_b = (tier == 1 || m.hybrid.d_pf_stage[0]) ? 0 : static_cast<int64_t>(2 * one_stage::pf_slot_bytes(m.e2_max_exp, InkHybridEngine::pf_policy()));
        if (ink_trace::t1stage() > 0 && tier == 1 && !m.hybrid.t1s_ready)
            in.stage_b = static_cast<int64_t>(InkHybridEngine::t1s_need(m.e2_max_exp));
        if (::one_pxc::on() && tier == 1 && !::one_pxc_g().ready)
            in.stage_b += static_cast<int64_t>(::one_pxc::Stage::need_bytes(m.e2_max_exp, kInkPhysLayers * m.man.c.n_experts));
        int64_t per_pos_sum = 0, max_peak_b = 0;
        for (int v = 0; v < kInkVisits; ++v) {
            if (r.kv_desc[v].is_swa) continue;
            const int64_t vb = static_cast<int64_t>(InkCudaRunner::kv_bytes_per_visit_pos(static_cast<InkKvDtype>(r.kv_desc[v].kv_fmt))) * slots;
            per_pos_sum += vb;
            int64_t pk = vb;
            if (kvc1_active) {
                pk = 0;
                for (int a = 0; a < vnarr(v); ++a) pk = std::max(pk, static_cast<int64_t>(vrow(v, a)) * slots);
            }
            max_peak_b = std::max(max_peak_b, pk);
        }
        in.per_pos_b = per_pos_sum;
        in.visit_pos_b = max_peak_b;
        if (dsp && dsp->ready && !dsp->nods) {
            int ngd = 0, cap = 0;
            const int nl = std::min(3, static_cast<int>(m.man.c.dspark_is_swa.size()));
            for (int il = 0; il < nl; ++il) {
                if (m.man.c.dspark_is_swa[static_cast<size_t>(il)] != 0) continue;
                ++ngd;
                cap = dsp->ctx_cap[il];
            }
            in.dsp_pos_b = static_cast<int64_t>(ngd) * kInkKVHeads * kInkHeadDim * static_cast<int64_t>(sizeof(__half)) * 2;
            in.dsp_cap = cap;
            in.dsp_max = dsp->max_ctx;
        }
        const int64_t cold_n = m.e2_cold_chunks();
        const int64_t off_n = m.e2_off_card_chunks();
        const int64_t chunk_b = static_cast<int64_t>(m.e2_chunk_bytes());
        in.slabs.reserve(static_cast<size_t>(std::max<int64_t>(0, cold_n)));
        for (int64_t oi = 0; oi < cold_n; ++oi) {
            one_plan::SlabIn x;
            x.bytes = chunk_b;
            x.state = (oi < off_n) ? 1 : 0;
            in.slabs.push_back(x);
        }
        in.fixed = (test.mode != 0);
        in.kvoc = ink_trace::kvoc();
        return ink_one_rows::plan_sizes(in);
    }

    void tm1_note(int slot, int pos) {
        if (state != 2 || slot < 0 || slot >= slots) return;
        if (tm1_hw.size() < static_cast<size_t>(slots)) tm1_hw.resize(static_cast<size_t>(slots), 0);
        int& h = tm1_hw[static_cast<size_t>(slot)];
        h = std::max(h, std::min(max_ctx, pos + 1));
    }
    void tm1_forget(int slot) {
        if (slot >= 0 && slot < static_cast<int>(tm1_hw.size())) tm1_hw[static_cast<size_t>(slot)] = 0;
    }
    bool tm1_reset() {
        if (state != 2 || test.mode != 0) return false;
        reserve_memo_clear();   // a reset of a session
        int keep = 0;
        for (const int h : tm1_hw) keep = std::max(keep, h);
        if (keep <= 0) return false;
        one_plan::PlanIn in = make_in(one_plan::kReset, 0, 0);
        in.kv_base = ink_trace::tm1_hold(in, keep);
        const one_plan::PlanOut o = one_plan::plan(in);
        const int old = r.kv_dev_ctx;
        if (o.kv_target > 0 && o.kv_target < r.kv_dev_ctx) kv_move(o.kv_target, "tm1-reset", false);
        const int done = promote_chunks(o.n_promote, "tm1-reset");
        if (fails < kMaxFails) fails = 0;
        ++tm1_resets;
        const int resident = static_cast<int>(m.e2_res_chunks());
        std::fprintf(stderr, "[ink-tm1] reset: other slots need %d positions; card part %d -> %d (hold %d), %d chunks back, "
                             "off the card %lld, resets %lld\n", keep, old, r.kv_dev_ctx, in.kv_base, done, off_card(), tm1_resets);
        if (ink_trace::on()) ink_trace::t9("reset", resident, -1, 0, old, r.kv_dev_ctx, 0.0, 0, off_card(), hyb_layers(), vfree_mib(), 0, 0, "tm1");
        return true;
    }

    int res_n_last = 1;
    // FIX-INK-RESERVE-MEMO (review rank 15, round 3; Fable ruling INKRESTORE section 2): ONE memo of the last reserve plan, used by the step entry and the restore entry.
    int res_m_target = -1;         // the plan target of the last plan (-1 = no memo)
    int res_m_s = -1;              // the sessions of the last plan
    int res_m_kv = -1;             // the card KV length at the last plan
    int64_t res_m_chunks = -1;     // the resident slab chunks at the last plan
    int64_t res_m_vf = -1;         // the free card bytes after the last plan (-1 = not read)
    bool res_m_step_demoted = false;   // trace only: the last step plan moved slabs, so its free-byte read is stale
    mutable int64_t res_last_vf = -1;   // the raw free card bytes of the last make_in read (make_in reads the card anyway)
    int64_t res_plan_vf = -1;      // the free card bytes that the last plan read; -1 = the plan did not read, or it moved memory after the read
    bool res_held_last = false;
    std::function<size_t()> reserve_lend_cb;
    std::function<size_t()> reserve_lent_cb;
    bool res_ready = false;
    int64_t res_v_t1_b = 0;
    int64_t res_slab_res_t1_b = 0;
    int res_kv_t1 = 0;
    void reserve_anchor(int n_load) {
        if (state != 2) return;
        res_n_last = one_admit::work_load_n(n_load);
        reserve_memo_clear();
        size_t vf = 0, vt = 0;
        if (ink_cuda_mem_info(&vf, &vt, m.primary_gpu) != cudaSuccess) { (void)cudaGetLastError(); return; }
        res_v_t1_b = static_cast<int64_t>(vf);
        res_slab_res_t1_b = m.e2_res_chunks() * static_cast<int64_t>(m.e2_chunk_bytes());
        res_kv_t1 = r.kv_dev_ctx;
        res_ready = true;
        std::fprintf(stderr, "[ink-e2] reserve: anchor V_T1 %lld MiB n_load %d\n", static_cast<long long>(res_v_t1_b >> 20), n_load);
    }
    void reserve_live_set(int n_open, int64_t c_tokens) {
        one_admit::WorkLiveState& l = one_admit::work_live_state();
        l.n_active = std::max(1, n_open);
        l.c_max = c_tokens;
        l.c_alloc = r.kv_dev_ctx;
        l.i_t1 = (tier == 1 && ink_trace::t1stage() > 0 && !m.hybrid.t1s_ready && (m.n_t1_experts > 0 || n_open > 1)) ? 1 : 0;
        l.i_grow = (c_tokens > r.kv_dev_ctx && r.kv_dev_ctx < max_ctx) ? 1 : 0;
        l.i_swap = ink_trace::swap() ? 1 : 0;
        l.s_cap = slots;
    }
    // The plan target of a reserve plan: need plus reserve, rounded UP to the align value, not above max_ctx. reserve_state and reserve_covered use this one value.
    int reserve_target(int64_t c_tokens) const {
        const int al = std::max(1, ink_one_rows::e2_align_tokens());
        return static_cast<int>(std::min<int64_t>(max_ctx, (c_tokens + ink_one_rows::e2_reserve_tokens() + al - 1) / al * al));
    }
    void reserve_memo_clear() { res_m_target = -1; res_m_s = -1; res_m_kv = -1; res_m_chunks = -1; res_m_vf = -1; res_m_step_demoted = false; }
    // The ONE test of both entries (step and restore). True when the last plan covers this call: the target and the sessions are not above the last plan,
    // and the card KV length and the resident slab chunks are the values of the last plan. read_free (restore only): the free card bytes are not below the value after the last plan.
    bool reserve_covered(int s_live, int64_t c_tokens, bool read_free) {
        if (res_m_target < 0) return false;
        if (reserve_target(c_tokens) > res_m_target || s_live > res_m_s) return false;
        if (r.kv_dev_ctx != res_m_kv || m.e2_res_chunks() != res_m_chunks) return false;
        if (!read_free) return true;
        if (res_m_vf < 0) return false;
        size_t vf = 0, vt = 0;
        return ink_cuda_mem_info(&vf, &vt, m.primary_gpu) == cudaSuccess && static_cast<int64_t>(vf) >= res_m_vf;
    }
    // Write the memo after a plan. read_free (restore entry): read the free card bytes now. Not read_free (step entry): take the value that the plan read itself (res_plan_vf); no device call.
    void reserve_memo_set(int s_live, int64_t c_tokens, bool read_free) {
        res_m_target = reserve_target(c_tokens);
        res_m_s = s_live;
        res_m_kv = r.kv_dev_ctx;
        res_m_chunks = m.e2_res_chunks();
        if (!read_free) { res_m_vf = res_plan_vf; return; }   // the step entry: no new device call; the value is from the plan itself (-1 = the next restore plans)
        size_t vf = 0, vt = 0;
        res_m_vf = (ink_cuda_mem_info(&vf, &vt, m.primary_gpu) == cudaSuccess) ? static_cast<int64_t>(vf) : -1;
    }
    one_plan::ReserveState reserve_state(int64_t reserve_b, int64_t c_tokens) const {
        one_plan::ReserveState rs;
        const one_plan::PlanIn in = make_in(one_plan::kReset, 0, 0);
        const int64_t slab_res_now = m.e2_res_chunks() * static_cast<int64_t>(m.e2_chunk_bytes());
        const int64_t delta_kv = in.per_pos_b * static_cast<int64_t>(r.kv_dev_ctx - res_kv_t1);
        const int64_t lent_b = reserve_lent_cb ? static_cast<int64_t>(reserve_lent_cb()) : 0;
        rs.v_clean_b = one_admit::v_clean_b(res_v_t1_b, slab_res_now, res_slab_res_t1_b, delta_kv, lent_b);
        rs.free_b = in.free_b;
        rs.reserve_b = reserve_b;
        rs.slabs = in.slabs;
        const strata_oc_facts* f = strata_one_params_facts();
        double g = 0.0;
        // FIX-G2HOOKS-R18K: enforce pair.reserve.swap_guard_mib whenever present (not only when swap trace is on), so 2 MiB INK-POOL falls never drain VRAM below the guard.
        if (f != nullptr && strata_oc_get_dbl(f, "pair.reserve.swap_guard_mib", &g)) rs.g_swap_b = static_cast<int64_t>(g * 1048576.0);
        const int tgt = reserve_target(c_tokens);
        if (tgt > r.kv_dev_ctx) {
            rs.step_inc_b = in.per_pos_b * static_cast<int64_t>(tgt - r.kv_dev_ctx);
            rs.step_move_b = in.visit_pos_b * static_cast<int64_t>(r.kv_dev_ctx);
        }
        return rs;
    }
    enum class ReserveEntry { Step, Restore, Rise };
    int ensure_reserve_before_step(int S_new, int64_t C_new, int64_t ring_back_b = 0, ReserveEntry entry = ReserveEntry::Step) {
        res_plan_vf = -1;
        if (!res_ready || state != 2 || test.mode != 0) return 0;
        reserve_live_set(S_new, C_new);
        const one_admit::WorkReserveRow rr = ink_one_rows::live_reserve_row();
        if (!rr.dyn) return 0;
        one_plan::ReserveState rs = reserve_state(rr.row_b, C_new);
        const int64_t vf_plan = res_last_vf;   // the read of this plan (reserve_state calls make_in once)
        rs.step_inc_b += ring_back_b;
        const one_plan::ReserveOut o = one_plan::plan_reserve_rise(rs);
        const bool after_step_demote = res_m_step_demoted;   // demote_chunks can clear the memo
        int done = 0;
        if (o.n_demote > 0) done = demote_chunks(o.n_demote, "reserve");
        res_m_step_demoted = entry == ReserveEntry::Step && done > 0;
        if (ink_trace::on()) {
            const char* source = entry == ReserveEntry::Step ? "step" : (entry == ReserveEntry::Restore ? "restore" : "rise");
            std::fprintf(stderr, "[ink-e2] reserve: plan entry=%s N=%d requested=%d done=%d after_step_demote=%d C=%lld reserve_mib=%lld short=%d off_card=%lld\n",
                         source, S_new, o.n_demote, done, int(after_step_demote), static_cast<long long>(C_new),
                         static_cast<long long>(rr.row_b >> 20), int(o.short_), off_card());
        } else if (o.n_demote > 0)
            std::fprintf(stderr, "[ink-e2] reserve: N=%d C=%lld reserve %lld MiB: %d slabs demoted before the step%s; off the card %lld\n", S_new, static_cast<long long>(C_new),
                         static_cast<long long>(rr.row_b >> 20), done, o.short_ ? " (the budget is still short)" : "", off_card());
        reserve_presize_logits(S_new);
        res_plan_vf = (done == 0) ? vf_plan : -1;   // a demote gave memory back after the read: the value is stale, so the next restore plans
        return done;
    }
    void reserve_presize_logits(int S) {
        int rows = 0;
        const int rc = one_place_logit_rows(strata_one_params_facts(), S, &rows, stderr);
        if (rc < 0) { strata_one_fatal_exit(2); std::exit(2); }
        if (rc == 0) r.ensure_logits(rows);
    }
    int64_t reserve_shrink_kv(int64_t c_tokens) {
        if (kvc1_active) return 0;
        const int al = std::max(1, ink_one_rows::e2_align_tokens());
        const int64_t need = c_tokens + ink_one_rows::e2_reserve_tokens();
        const int tgt = static_cast<int>(std::min<int64_t>(max_ctx, std::max<int64_t>(base, (need + al - 1) / al * al)));
        if (tgt >= r.kv_dev_ctx) return 0;
        const int old = r.kv_dev_ctx;
        if (!kv_move(tgt, "reserve", false)) return 0;
        const one_plan::PlanIn in = make_in(one_plan::kReset, 0, 0);
        return in.per_pos_b * static_cast<int64_t>(std::max(0, old - r.kv_dev_ctx));
    }
    void reserve_session_change(int n_now, int queue_depth) {
        const int old = res_n_last;
        reserve_memo_clear();   // the session count changes: the next plan uses the new count
        const int64_t c_live = one_admit::session_ctx(n_now, old, hiwater, base);
        reserve_live_set(n_now, c_live);
        const one_admit::WorkReserveRow rr = ink_one_rows::live_reserve_row();
        strata::one::mover::FallState fs;
        fs.res_ready = res_ready;
        fs.active_ok = (state == 2 && test.mode == 0);
        fs.res_held_last = res_held_last;
        fs.dyn = rr.dyn;
        fs.res_n_last = res_n_last;
        fs.hiwater = hiwater;
        fs.base = base;
        fs.reserve_b = rr.row_b;
        {
            one_admit::WorkLiveState& lv = one_admit::work_live_state();
            if (n_now == 1 && lv.i_t1.load() == 1) {
                lv.i_t1 = 0;
                const one_admit::WorkReserveRow r0 = ink_one_rows::live_reserve_row();
                lv.i_t1 = 1;
                if (r0.dyn) fs.reserve_after_b = r0.row_b;
            }
        }
        if (m.hybrid.t1s_ready) fs.t1stage_b = static_cast<int64_t>(InkHybridEngine::t1s_need(m.e2_max_exp));
        const strata_oc_facts* f = strata_one_params_facts();
        if (f != nullptr) {
            strata_oc_get_dbl(f, "pair.reserve.slot_mib", &fs.slot_mib);
            strata_oc_get_dbl(f, "pair.reserve.graph_cap_slots", &fs.graph_cap_slots);
        }
        strata::one::mover::FallCallbacks cb;
        cb.vfree_mib = [this]() { return vfree_mib(); };
        cb.graph_count = [this]() { return static_cast<int>(r.graph_cache.size()); };
        cb.prune_graphs = [this](int s_new) { return r.prune_graphs_above(s_new); };
        cb.lend_rings = [this]() { return reserve_lend_cb ? reserve_lend_cb() : size_t(0); };
        cb.lent_bytes = [this]() { return reserve_lent_cb ? reserve_lent_cb() : size_t(0); };
        cb.shrink_kv = [this](int64_t ct) { return reserve_shrink_kv(ct); };
        cb.build_state = [this](int64_t rb, int64_t ct, int qd) {
            one_plan::ReserveState x = reserve_state(rb, ct);
            x.queue_depth = qd;
            if (m.hybrid.t1s_ready) x.t1stage_b = static_cast<int64_t>(InkHybridEngine::t1s_need(m.e2_max_exp));
            return x;
        };
        cb.sync_device = []() { (void)cudaDeviceSynchronize(); };
        cb.clear_graphs = [this]() { clear_graphs(); };
        cb.trim_graph_mem = [this]() {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 11040) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIPCC__)
            (void)cudaDeviceGraphMemTrim(m.primary_gpu);
#endif
            (void)cudaGetLastError();
        };
        cb.free_t1stage = [this]() { if (ink_trace::t1stage() > 0) m.hybrid.t1s_free(); };
        cb.ensure_t1stage_freed = [this]() { if (ink_trace::t1stage() > 0 && m.n_t1_experts == 0) m.hybrid.t1s_free(); };
        cb.n_slabs = [this]() { return static_cast<int>(m.e2_cold_chunks()); };
        cb.slab_demoted = [this](int oi) { return oi >= 0 && static_cast<int64_t>(oi) < m.e2_off_card_chunks(); };
        cb.promote_slab = [this](int oi) { (void)oi; return promote_chunks(1, "reserve") > 0; };
        cb.ensure_rise = [this](int nn, int64_t ct, int64_t lb) { return ensure_reserve_before_step(nn, ct, lb, ReserveEntry::Rise); };
        cb.on_same_n = [this](int nn, int64_t ct) { reserve_live_set(nn, ct); };
        const strata::one::mover::FallResult fr = strata::one::mover::reserve_session_change(fs, cb, n_now, queue_depth);
        res_n_last = fs.res_n_last;
        res_held_last = fs.res_held_last;
        if (fs.res_ready && fs.active_ok && fs.dyn && n_now < old) {
            if (fr.held) {
                std::fprintf(stderr, "[ink-e2] reserve: N %d -> %d held: queue_depth %d\n", old, n_now, queue_depth);
            } else {
                const int64_t rem_b = one_plan::reserve_rem_b(fr.rs_used, fr.rs_used.v_clean_b, fr.rs_used.free_b);
                std::fprintf(stderr, "[ink-e2] reserve: N %d -> %d reserve %lld MiB: %d graphs pruned, %lld MiB of rings lent, %lld MiB of kv_dev freed, %d slabs back; off the card %lld"
                                     "; plan v_clean %lld MiB free %lld MiB rem %lld MiB lent_now %lld MiB plan_reserve %lld MiB%s%s\n", old, n_now,
                             static_cast<long long>(rr.row_b >> 20), fr.pruned, static_cast<long long>(fr.lent_b >> 20), static_cast<long long>(fr.kv_back_b >> 20), fr.done, off_card(),
                             static_cast<long long>(fr.rs_used.v_clean_b >> 20), static_cast<long long>(fr.rs_used.free_b >> 20), static_cast<long long>(rem_b >> 20), static_cast<long long>(fr.lent_now_b >> 20),
                             static_cast<long long>(fr.plan_reserve_b >> 20), fr.used_after ? " (reserve of the state after the promote)" : "", fr.trace_tail.c_str());
            }
        }
    }
    void reserve_checkpoint(int pos_max) {
        if (!res_ready) return;
        const int need = pos_max + 1 + ink_one_rows::e2_reserve_tokens();
        if (reserve_covered(res_n_last, need, /*read_free=*/false)) return;   // no device call: this runs at each decode step
        ensure_reserve_before_step(res_n_last, need);
        reserve_memo_set(res_n_last, need, /*read_free=*/false);
    }
    // FIX-INK-RES-ORDER (Fable ESC8 Section 3): ensure reserve BEFORE checkpoint/park restore takes or uses card memory.
    int reserve_before_restore(int S_new, int seq_len) {
        if (!res_ready || state != 2 || test.mode != 0 || seq_len <= 0) return 0;
        const int need = seq_len + ink_one_rows::e2_reserve_tokens();
        const int s_live = std::max(S_new, res_n_last);   // the max stays: without it a restore can plan for one session too few (Fable reserve-order ruling)
        if (reserve_covered(s_live, need, /*read_free=*/true)) {
            // The old binary wrote the live state at each restore, and the promote margins read it (live_reserve_row). Write it again with the value that a plan writes.
            reserve_live_set(s_live, need);
            // The plan presizes the logits only if the reserve is dynamic (ensure_reserve_before_step returns before the presize when dyn is false). The covered restore does the same: with a user STRATA_ONE_RESERVE_MIB it must not grow d_logits where the base did not.
            if (ink_one_rows::live_reserve_row().dyn) reserve_presize_logits(s_live);   // the old binary presized the logits at each restore (inside the plan); the covered restore keeps it (host-side check, grows only when the rows grow)
            return 0;
        }
        const int done = ensure_reserve_before_step(s_live, need, 0, ReserveEntry::Restore);
        reserve_memo_set(s_live, need, /*read_free=*/true);
        return done;
    }

    int on_step(int pos_max, int M) {
        if (state != 2) return 0;
        const int read_m = ink_one_rows::e2_read_m();
        if (strata_kv_kvt_clamp(M, read_m, 128, pos_max, r.kv_dev_ctx) != 0 && ink_trace::kvt() && test.mode == 0) {
            ink_trace::kvt_ran(M, pos_max, r.kv_dev_ctx);
            M = read_m;
        }
        if (!kvc1_active && test.mode == 0 && r.kv_dtype == InkKvDtype::FP16 &&
            strata_kv_trigger(ink_trace::kvc1(), pos_max, ink_trace::kvc1_min_ctx())) {
            if (slots == 1) r.d2pf_flush(true);
            kvc1_convert_to_quant(pos_max);
        }
        hiwater = std::max(hiwater, std::min(max_ctx, pos_max + 1));
        if (test.mode == 0) reserve_checkpoint(pos_max);
        if (test.mode == 2) return 0;
        if (test.mode == 1) { kv_test(M); return 0; }
        if (fails >= kMaxFails) return 0;
        if (!ink_trace::kvoc() && ink_trace::auto_on() && std::min(max_ctx, pos_max + 1 + ink_one_rows::e2_reserve_tokens()) <= std::max(r.kv_dev_ctx, ship)) {
            return 0;
        }
        const one_plan::PlanIn in = make_in(one_plan::kStep, pos_max, M);
        const one_plan::PlanOut o = one_plan::plan(in);
        if (o.n_demote <= 0 && o.kv_target <= r.kv_dev_ctx) {
            if (in.kvoc && o.code == one_plan::kShort) {
                const int res_slabs = static_cast<int>(m.e2_res_chunks());
                ink_trace::kvoc_stop(r.kv_dev_ctx, pos_max, res_slabs, in.free_b >> 20, in.floor_b >> 20);
            }
            return 0;
        }
        r.d2pf_flush(true);
        const int done = demote_chunks(o.n_demote, "plan");
        int target = o.kv_target;
        if (done < o.n_demote) {
            if (!in.kvoc || done <= 0) return 0;
            const one_plan::PlanIn in2 = make_in(one_plan::kStep, pos_max, M);
            const int N2 = std::min(in2.max_ctx, pos_max + 1 + in2.reserve_tokens);
            const int want2 = std::min(in2.max_ctx, (N2 + in2.grow_quantum + in2.align_tokens - 1) / in2.align_tokens * in2.align_tokens);
            int64_t dsp2 = 0;
            if (in2.dsp_pos_b > 0) {
                const int t2 = std::min(in2.dsp_max, (N2 + in2.dsp_step - 1) / in2.dsp_step * in2.dsp_step);
                if (t2 > in2.dsp_cap) dsp2 = in2.dsp_pos_b * static_cast<int64_t>(t2);
            }
            target = one_plan::best_dev(in2, want2, in2.free_b, dsp2);
            if (target <= r.kv_dev_ctx) return 0;
        }
        if (target > r.kv_dev_ctx) {
            const bool moved = kv_move(target, (o.code == one_plan::kShort || done < o.n_demote) ? "short" : "plan", false);
            if (in.kvoc && moved) ink_trace::kvoc_ran(r.kv_dev_ctx, done, M, pos_max, off_card());
        }
        if (fails >= kMaxFails) std::fprintf(stderr, "[ink-e2] %d failed moves: no more moves in this process\n", fails);
        return 0;
    }
    void on_reset() {
        if (::one_pxc::on()) ::one_pxc_g().report("reset");
        if (state != 2) return;
        reserve_memo_clear();   // a reset of a session
        r.d2pf_flush(true);
        kv_phase = 0;
        if (test.mode != 0) return;
        const int old = r.kv_dev_ctx;
        if (kvc1_active) kvc1_revert_to_fp16();
        one_plan::PlanIn pfm_in = make_in(one_plan::kReset, 0, 0);
        const bool pfm_hold = ink_trace::pf_macro_v2() && pfm_reserve_b > 0 && tier == 1 && m.hybrid.e2_arena_kind >= ink_trace::kArenaHugetlb;
        if (pfm_hold) {
            const int64_t extra = std::max<int64_t>(0, pfm_reserve_b - ink_one_rows::e2_promo_margin_b());
            pfm_in.free_b = std::max<int64_t>(0, pfm_in.free_b - extra);
        }
        const one_plan::PlanOut o = one_plan::plan(pfm_in);
        if (o.kv_target > 0 && o.kv_target < r.kv_dev_ctx) kv_move(o.kv_target, "reset", false);
        const int done = promote_chunks(o.n_promote, "reset");
        if (pfm_hold) {
            int pfm_dem = 0;
            size_t vf = 0, vt = 0;
            if (ink_cuda_mem_info(&vf, &vt, m.primary_gpu) == cudaSuccess && static_cast<int64_t>(vf) < pfm_reserve_b) {
                const uint64_t gran = m.e2_chunk_bytes();
                const int need = gran > 0 ? static_cast<int>((pfm_reserve_b - static_cast<int64_t>(vf) + gran - 1) / gran) : 0;
                pfm_dem = demote_chunks(need, "pfm");
            } else {
                (void)cudaGetLastError();
            }
            pfm_held_room = (off_card() > 0);
            ink_trace::pfm_room(pfm_dem > 0 ? "demote" : "hold", static_cast<double>(pfm_reserve_b) / 1048576.0, vfree_mib(),
                                pfm_dem, done, m.hybrid.e2_arena_kind, m.hybrid.e2_arena_short ? 1 : 0);
        } else {
            pfm_held_room = false;
        }
        if (o.kv_target > 0 || done > 0) {
            if (fails < kMaxFails) fails = 0;
            const int resident = static_cast<int>(m.e2_res_chunks());
            std::fprintf(stderr, "[ink-e2] reset: card part %d -> %d, %d chunks back, %d of %lld chunks on the card, off the card %lld\n", old,
                         r.kv_dev_ctx, done, resident, (long long)m.e2_cold_chunks(), off_card());
            if (ink_trace::on()) ink_trace::t9("reset", resident, -1, 0, old, r.kv_dev_ctx, 0.0, 0, off_card(), hyb_layers(), vfree_mib(), 0, 0, "reset");
        }
    }
    int promote_slabs(const char* why = "msf2") {
        if (state != 2 || test.mode != 0) return 0;
        const one_plan::PlanIn in = make_in(one_plan::kReset, 0, 0);
        const int64_t margin_b = ink_one_rows::e2_msf2_promo_margin_b();
        const int done = promote_within_budget(why, in.free_b - margin_b);
        if (done > 0) {
            if (fails < kMaxFails) fails = 0;
            const int resident = static_cast<int>(m.e2_res_chunks());
            std::fprintf(stderr, "[ink-e2] promote-only (%s): %d chunks back, %d of %lld chunks on the card, off the card %lld\n",
                         why, done, resident, (long long)m.e2_cold_chunks(), off_card());
            if (ink_trace::on()) ink_trace::t9("promote", resident, -1, 0, r.kv_dev_ctx, r.kv_dev_ctx, 0.0, 0, off_card(), hyb_layers(), vfree_mib(), 0, 0, why);
        }
        return done;
    }
    void kv_test(int M) {
        if (M > ink_one_rows::e2_read_m()) return;
        if (kv_phase == 0) {
            const int al = ink_one_rows::e2_align_tokens();
            if (hiwater <= base + al || r.kv_dev_ctx != base) return;
            one_plan::PlanIn in = make_in(one_plan::kStep, hiwater - 1, M);
            in.floor_b = ink_one_rows::e2_test_floor_b();
            const int want = std::min(max_ctx, std::min(base + 2048, (hiwater + al - 1) / al * al));
            const int d1 = one_plan::best_dev(in, want, in.free_b, 0);
            if (d1 <= base) return;
            kv_move(d1, "test", true);
            kv_phase = 1;
        } else if (kv_phase == 1) {
            kv_move(base, "test", true);
            kv_phase = 2;
        }
    }
};

}  // namespace strata::ink
