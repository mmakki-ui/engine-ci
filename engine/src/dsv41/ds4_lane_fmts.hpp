// src/dsv41/ds4_lane_fmts.hpp - WP6F, 29 Nov 2026 (it replaces ds4_lane_rows.hpp). ASD-STE100. The DeepSeek module of the one CPU expert lane: MODEL DATA only.
// The job is the core job (core/one_lane.hpp). This file registers the DeepSeek formats as rows of the ONE interface (core/kernels/cpu/one_cpu_kernels.hpp):
//   MXFP4 (gg::kFmtMXFP4): the rows of ds4_gguf_cpu.cpp (mx_rows, mx_quant, mx_quant_blocks). IQ1_M, IQ2_XS, IQ2_XXS: the rows of ds4_gg_cpu.cpp (iq_cpu_gate_up, iq_cpu_down, iq_cpu_quant).
//   The row functions are thin: each calls the parent function with the arguments of the parent call and nothing else (no new math).
//   OWED (FABLE-CPU-FOLD.md section 1.1): the text of these rows moves into core/kernels/cpu/rows_e2m1_q8.* and rows_ggml.*; the old files are not owned by a package in table 2.2 of stack_check.py (grant).
//   OWED: the EXL3 loop (4 rounds with the K slices and a rotation) does not fit the two-round job: see HANDBACK.wp6f.md finding F2.
// The ggml type ids of the low-bit formats are DeepSeek data (ds4_gg_cpu.cpp:629, :644, :738).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>

#include "ds4_gguf_cpu.hpp"
#include "../one/core/one_lane.hpp"
#include "../one/fmt/uqk/rows_uqk.hpp"   // one/univ-uqk: the UQK lane rows (STRATA_ONE_UQK=1; unset = no row)
#include "../one/fmt/iqk/rows_iqk.hpp"   // one/gap-laneparts: the iqk rows of ik_llama.cpp (STRATA_ONE_LANE_IQK; unset = no effect)

namespace ds4_lane_fmts {

namespace gg = ::strata::ds4::gguf;
namespace L = ::strata::one::lane;

constexpr int kTypeIq1M = 29, kTypeIq2Xs = 17, kTypeIq2Xxs = 16;
constexpr int kMxfp4Id = 2;   // x3::ExpertLayout::fmt kFmtMXFP4 (ds4_gguf.cuh:28); ds4_model.cu has a static_assert on it
inline bool is_iq_type(int t) noexcept { return t == kTypeIq1M || t == kTypeIq2Xs || t == kTypeIq2Xxs; }

// ---- MXFP4: the int8 rows in the arithmetic of the device
inline size_t mx_act_bytes_fn(const one_cpu_fmt*, int k) { return gg::mx_act_bytes(k); }
inline void mx_prep(const one_cpu_fmt*, const float* x, int k, void* xs) { gg::mx_quant(x, k, xs); }
inline void mx_prep_blocks(const one_cpu_fmt*, const float* x, int b0, int b1, void* xs, int k) { gg::mx_quant_blocks(x, b0, b1, xs, k); }
inline void mx_rows_fn(const one_cpu_fmt*, const one_mat* m, int r0, int r1, const float* const*, const void* const* xs, int n, float* const* y) {
    gg::mx_rows(m->w, m->row_stride, m->k, r0, r1, xs, n, y);   // m->w: the rows of the part, rb = m->row_stride bytes apart; y[i][r - r0]
}
inline one_cpu_fmt mx_fmt(int id) {
    one_cpu_fmt f{};
    f.id = id; f.name = "MXFP4"; f.blk_vals = 32; f.code_bits = 4; f.blk_bytes = 17; f.scale_lut = nullptr; f.code_off = 0.0f;
    f.act_bytes = &mx_act_bytes_fn; f.prep = &mx_prep; f.prep_blocks = &mx_prep_blocks; f.rows = &mx_rows_fn;
    f.max_n = gg::kMxCpuMaxN; f.prep_round_min = 0; f.self_check = nullptr;
    f.source = "ds4_gguf_cpu.cpp mx_rows, mx_quant, mx_quant_blocks (ds4_mx_kern.inc)";
    return f;
}

// ---- IQ1_M, IQ2_XS, IQ2_XXS: ggml-cpu's arithmetic (gate + up + the clamped swiglu in one call, down in one call). The matrix view holds the IqCpu in aux.
// The activation type of a weight type is a property of the type (ggml's vec_dot_type): the table is made once for each type at the first group.
struct IqAct { int type = -1; int act = 0; };
inline IqAct& iq_act(int t) {
    static IqAct tab[3];
    return tab[t == kTypeIq1M ? 0 : (t == kTypeIq2Xs ? 1 : 2)];
}
inline size_t iq_act_bytes_fn(const one_cpu_fmt* f, int k) {
    gg::IqCpu fm;
    std::string err;
    if (!gg::iq_cpu_fmt(f->id, f->id, k, k, fm, err)) return 0;
    return fm.act_bytes;   // (the activation of k values, for this weight type)
}
inline void iq_prep(const one_cpu_fmt* f, const float* x, int k, void* xs) { gg::iq_cpu_quant(iq_act(f->id).act, x, k, xs); }
inline void iq_gu(const one_cpu_fmt*, const one_mat* gate, const one_mat* up, int r0, int r1, const void* const* xs, int n, float* const* act, float lim) {
    const gg::IqCpu& fm = *static_cast<const gg::IqCpu*>(gate->aux);
    float* ff[16];
    for (int i = 0; i < n; ++i) ff[i] = act[i] - r0;   // the parent call writes ff[t][r] (the row number, not the offset from r0)
    gg::iq_cpu_gate_up(fm, gate->w, up->w, xs, n, ff, r0, r1, lim);
}
inline void iq_dn(const one_cpu_fmt*, const one_mat* m, int r0, int r1, const float* const*, const void* const* xs, int n, float* const* y) {
    const gg::IqCpu& fm = *static_cast<const gg::IqCpu*>(m->aux);
    float* out[16];
    for (int i = 0; i < n; ++i) out[i] = y[i] - r0;
    gg::iq_cpu_down(fm, m->w, xs, n, out, r0, r1);
}
inline one_cpu_fmt iq_fmt(int type, const char* name) {
    one_cpu_fmt f{};
    f.id = type; f.name = name; f.blk_vals = 256; f.code_bits = 0; f.blk_bytes = 0; f.scale_lut = nullptr; f.code_off = 0.0f;
    f.act_bytes = &iq_act_bytes_fn; f.prep = &iq_prep; f.prep_blocks = nullptr; f.rows = &iq_dn; f.gu_fused = &iq_gu;
    f.max_n = 16; f.prep_round_min = 0; f.self_check = nullptr;   // LANEFIX F2: the parent entry holds kWin = 16 tokens in ONE call (ds4_model.cu ent_cap)
    f.source = "ds4_gg_cpu.cpp iq_cpu_gate_up, iq_cpu_down, iq_cpu_quant";
    return f;
}
// ---- one/gap-laneparts (L12): the same formats with the iqk rows of ik_llama.cpp (core/kernels/cpu/rows_iqk.hpp). The input is the parent
// input (iq_cpu_quant, Q8_K) in the ik block layout; the gate/up epilogue is the parent text. Class B by the float order (lp_test: <= 2.1e-2 of 1e-4 rms).
namespace IQK = ::strata::one::cpu::iqk;
constexpr int kTypeQ8K = 15;   // ggml GGML_TYPE_Q8_K: the vec_dot_type of IQ1_M, IQ2_XS, IQ2_XXS (ggml-cpu.c:340, :346, :377)
inline size_t iqk_act_bytes_fn(const one_cpu_fmt*, int k) { return IQK::act_bytes(k); }
inline void iqk_prep(const one_cpu_fmt* f, const float* x, int k, void* xs) {
    thread_local std::vector<uint8_t> pq;
    pq.resize((size_t)(k / 256) * 292 + 64);
    gg::iq_cpu_quant(iq_act(f->id).act, x, k, pq.data());
    IQK::from_parent_q8k(pq.data(), k, xs);
}
inline void iqk_gu(const one_cpu_fmt*, const one_mat* gate, const one_mat* up, int r0, int r1, const void* const* xs, int n, float* const* act, float lim) {
    const gg::IqCpu& fm = *static_cast<const gg::IqCpu*>(gate->aux);
    IQK::gate_up(fm.tg, gate->w, up->w, fm.gu_row, fm.n_embd, r0, r1, xs, n, act, lim);
}
inline void iqk_dn(const one_cpu_fmt*, const one_mat* m, int r0, int r1, const float* const*, const void* const* xs, int n, float* const* y) {
    const gg::IqCpu& fm = *static_cast<const gg::IqCpu*>(m->aux);
    IQK::rows(fm.td, m->w, fm.d_row, fm.n_ff, r0, r1, xs, n, y);
}
inline one_cpu_fmt iqk_fmt(int type, const char* name) {
    one_cpu_fmt f = iq_fmt(type, name);
    f.act_bytes = &iqk_act_bytes_fn; f.prep = &iqk_prep; f.rows = &iqk_dn; f.gu_fused = &iqk_gu;
    f.source = "core/kernels/cpu/rows_iqk.hpp (ik_llama.cpp 7c00f87 iqk_gemm_iquants.cpp:3332, iqk_gemm_1bit.cpp:2382)";
    return f;
}
// the row of a type: the iqk row when STRATA_ONE_LANE_IQK=1 and this build has it, else the parent row (unset: iq_fmt, no iqk call)
inline one_cpu_fmt iq_row(int type, const char* name) {
    if (IQK::on() && IQK::ok(type)) return iqk_fmt(type, name);
    return iq_fmt(type, name);
}

// Register the rows once (thread safe). mx_id = gg::kFmtMXFP4. The IQ activation types are learned from the layer's IqCpu (note_iq).
inline bool ensure_rows(int mx_id) {
    static std::once_flag once;
    static int ok = 1;
    std::call_once(once, [&] {
        ok &= L::register_fmt(mx_fmt(mx_id), stderr);
        ::strata::one::cpu::uqk::register_missing(stderr);   // one/univ-uqk: off = returns 0 at once, no line (ids 0x5500 + type: no IQ row id)
        ok &= L::register_fmt(iq_row(kTypeIq1M, "IQ1_M"), stderr);   // one/gap-laneparts: iq_row = iq_fmt when STRATA_ONE_LANE_IQK is unset
        ok &= L::register_fmt(iq_row(kTypeIq2Xs, "IQ2_XS"), stderr);
        ok &= L::register_fmt(iq_row(kTypeIq2Xxs, "IQ2_XXS"), stderr);
    });
    return ok == 1;
}
// The activation type of the gate type and of the down type of the layer (from the IqCpu that the layer made).
inline void note_iq(const gg::IqCpu& fm) {
    iq_act(fm.tg).type = fm.tg; iq_act(fm.tg).act = fm.gu_act;
    iq_act(fm.td).type = fm.td; iq_act(fm.td).act = fm.d_act;
    if (IQK::on())   // one/gap-laneparts: the iqk rows read a Q8_K input only; another input type -> the parent row of that type, one line
        for (int t : {fm.tg, fm.td}) {
            const int a = t == fm.tg ? fm.gu_act : fm.d_act;
            const one_cpu_fmt* cur = L::find_fmt(t);
            if (a != kTypeQ8K && cur != nullptr && cur->prep == &iqk_prep) {
                std::fprintf(stderr, "[one-fault] lane format %s: input type %d is not Q8_K, the parent row is used\n", cur->name, a);
                L::register_fmt(iq_fmt(t, cur->name), stderr);
            }
        }
}

}  // namespace ds4_lane_fmts
