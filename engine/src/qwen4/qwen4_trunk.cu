// qwen4_trunk.cu - U-B3b-4 (step B3b, DESIGN-QWEN4.md lines 380-403). ASD-STE100. CUDA C++17.
// Parts:
//   (1) the hyper-connection read and write: in qwen4_hc.cu (own file, so that the desk emulator can compile it alone).
//   (2) head_logits_init (B0-26): the [M_max, V] logits buffer and the MEM row.
//   (3) qsa_layer_step and gdn_layer_step: the sparse indexer + attention step and the GDN conv + recurrence step, on the existing kernels. NOT compiled by nvcc on the desk
//       (no nvcc); the host side is checked with g++ -fsyntax-only (tests/one/b3b4cuda/run_syntax.sh).
// No model or PC number: every shape is an argument that the caller derived from m.* (qwen4_trunk.cuh).
#define QWEN4_TRUNK_DEVICE 1
#include "qwen4/qwen4_trunk.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa_pattn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/verify_kernels.hpp"

namespace qwen4 {

// ---- (2) B0-26 ---------------------------------------------------------------------------------------------------------------------------------------
void head_logits_free(HeadBuffers* h) {
    if (h->weights != nullptr) cudaFree(h->weights);
    if (h->logits != nullptr) cudaFree(h->logits);
    *h = HeadBuffers();
}
HeadBuffers head_logits_init(const TrunkDims& d, const void* head_host, int64_t head_bytes, std::FILE* out, std::string* why) {
    HeadBuffers b;
    auto fail = [&](const std::string& s) { if (why != nullptr) *why = s; head_logits_free(&b); return b; };
    if (head_host == nullptr || head_bytes <= 0) return fail("lm_head has no bytes (bind_head gave no tensor)");
    b.mem = head_mem_plan(d, head_bytes);   // head_weights_b = the bytes of the tensor
    if (cudaMalloc(&b.weights, (size_t) head_bytes) != cudaSuccess) { cudaGetLastError(); return fail("cudaMalloc of lm_head (" + std::to_string((long long) head_bytes) + " bytes) failed"); }
    if (cudaMemcpy(b.weights, head_host, (size_t) head_bytes, cudaMemcpyHostToDevice) != cudaSuccess) { cudaGetLastError(); return fail("the copy of lm_head to the card failed"); }
    void* p = nullptr;
    if (cudaMalloc(&p, (size_t) b.mem.logits_buf_b) != cudaSuccess) { cudaGetLastError(); return fail("cudaMalloc of the logits buffer (" + std::to_string((long long) b.mem.logits_buf_b) + " bytes) failed"); }
    b.logits = (float*) p;
    std::fprintf(out != nullptr ? out : stderr, "%s\n", head_mem_line(b.mem).c_str());
    return b;
}

// ---- (3) the sparse QSA step -----------------------------------------------------------------------------------------------------------------------
void qsa_layer_step(const QsaStepArgs& a, void* stream) {
    using namespace strata::kernels;
    if (a.n_tok < 1 || !a.q || !a.q_idx || !a.raw_idx || !a.idx_gamma || !a.steps || !a.scores || !a.ids || !a.attn_scratch || !a.attn || a.cap < 1 ||
        a.shapes.idx_top_k < 1 || a.cap > a.shapes.idx_top_k * a.shapes.idx_block) {
        std::fprintf(stderr, "[one-fault] qsa_layer_step: invalid arguments\n");
        std::exit(2);
    }
    // The indexer takes the position of CELL 0 of the sequence (qsa.hpp:247: cell j sits at pos_base + j), a whole number of blocks. a.pos_base is the position of token 0, which sits in cell a.p0.
    const int32_t cell0_pos = a.pos_base - (int32_t) a.p0;
    // 1. the raw indexer keys of the window enter the cache (the batch form: leaves the buffers as n single appends would)
    // L7b: native_qsa_indexer_append_batch takes the host position p0 (include/strata/kernels/native_qsa_indexer.hpp:36: "Host-side positions (not for a captured graph)"): it branches on p0 == 0, it sizes its grid from p0 and it passes p0 to the
    // kernels. With dev_pos (a captured or replayed step) the existing device-position form runs instead: native_qsa_indexer_append_steps reads the cell of each step from the step records (kStepPos), as n single appends.
    if (a.idx_snap == nullptr) {
        if (a.dev_pos)
            native_qsa_indexer_append_steps(a.raw_idx, a.steps + kStepPos, kStepCount, a.n_tok, cell0_pos, a.idx_gamma, a.eps, a.idx, a.shapes, a.max_cells, a.scaling, stream);
        else
            native_qsa_indexer_append_batch(a.raw_idx, a.n_tok, a.p0, cell0_pos, a.idx_gamma, a.eps, a.idx, a.shapes, a.max_cells, a.scaling, stream);
    } else {
        // U-B3b-5, a verify window: token by token, with the indexer state (tail, dead, block count) kept after each token (qsa_idx_restore). The result equals the batch append (the batch form leaves the
        // buffers as n single appends would, native_qsa_indexer.hpp).
        const int64_t tail_b = (a.shapes.idx_block - 1) * a.shapes.idx_dim * (int64_t) sizeof(float), dead_b = a.shapes.idx_dim * (int64_t) sizeof(float), snap_b = qsa_idx_snap_bytes(a.shapes);
        for (int t = 0; t < a.n_tok; ++t) {
            if (a.dev_pos)
                native_qsa_indexer_append_steps(a.raw_idx + (int64_t) t * a.shapes.idx_dim, a.steps + (int64_t) t * kStepCount + kStepPos, 0, 1, cell0_pos, a.idx_gamma, a.eps, a.idx, a.shapes, a.max_cells, a.scaling, stream);
            else
                native_qsa_indexer_append_batch(a.raw_idx + (int64_t) t * a.shapes.idx_dim, 1, a.p0 + t, cell0_pos, a.idx_gamma, a.eps, a.idx, a.shapes, a.max_cells, a.scaling, stream);
            uint8_t* s = a.idx_snap + (int64_t) t * snap_b;
            cudaMemcpyAsync(s, a.idx.tail, (size_t) tail_b, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
            cudaMemcpyAsync(s + tail_b, a.idx.dead, (size_t) dead_b, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
            cudaMemcpyAsync(s + tail_b + dead_b, a.idx.block_pos, sizeof(int32_t), cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
        }
        if (cudaGetLastError() != cudaSuccess) {
            std::fprintf(stderr, "[one-fault] qsa_layer_step: the indexer snapshot copy failed\n");
            std::exit(2);
        }
    }
    // 2. block scores of every row, then the top_k selection (a.cap cells)
    qsa_block_scores(a.idx.pooled, a.idx.dead, a.q_idx, a.steps, a.n_tok, a.max_blocks, a.shapes, a.scores, stream);
    qsa_block_topk(a.scores, a.steps, a.n_tok, a.max_blocks, a.cap, a.shapes, a.ids, stream);
    // 3. the attention over the selected cells: opt-in prompt kernels for non-verify steps, else windows of at most kQsaAttnMaxSlots rows (Conflict C3, option A)
    const int64_t q_row = a.shapes.n_head * a.shapes.head_dim;
    const int64_t scratch_row = (int64_t) qsa_decode_attn_scratch_floats(a.cap, a.shapes);
    if (a.prompt_attn && a.idx_snap == nullptr) {
        const uint64_t pattn_scratch_floats = (uint64_t) (a.n_tok < kQsaAttnMaxSlots ? a.n_tok : kQsaAttnMaxSlots) * (uint64_t) scratch_row;
        if (pattn_mode() > 0 && qsa_pattn_batch(a.q, a.pools, a.ids, a.steps, a.cap, a.shapes, a.attn_scratch, pattn_scratch_floats, a.attn, a.n_tok, stream)) return;
        if (qsa_prompt_attn_batch(a.q, a.pools, a.ids, a.steps, a.cap, a.shapes, a.attn, a.n_tok, stream)) return;
    }
    for (int t0 = 0; t0 < a.n_tok; t0 += kQsaAttnMaxSlots) {
        const int m = a.n_tok - t0 < kQsaAttnMaxSlots ? a.n_tok - t0 : kQsaAttnMaxSlots;
        qsa_decode_attn_batch(a.q + t0 * q_row, a.pools, a.ids + (int64_t) t0 * a.cap, a.steps + (int64_t) t0 * kStepCount, a.cap, a.shapes,
                              a.attn_scratch, a.attn + t0 * q_row, m, stream);
    }
}

// U-B3b-5: the indexer state after token j of a verify window comes back (the window kept j + 1 tokens).
void qsa_idx_restore(const strata::kernels::QsaIndexerBuffers& idx, const strata::kernels::QsaShapes& s, const uint8_t* snap, int j, void* stream) {
    const int64_t tail_b = (s.idx_block - 1) * s.idx_dim * (int64_t) sizeof(float), dead_b = s.idx_dim * (int64_t) sizeof(float), snap_b = qsa_idx_snap_bytes(s);
    const uint8_t* p = snap + (int64_t) j * snap_b;
    cudaMemcpyAsync(idx.tail, p, (size_t) tail_b, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    cudaMemcpyAsync(idx.dead, p + tail_b, (size_t) dead_b, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    cudaMemcpyAsync(idx.block_pos, p + tail_b + dead_b, sizeof(int32_t), cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    if (cudaGetLastError() != cudaSuccess) {
        std::fprintf(stderr, "[one-fault] qsa_idx_restore: the indexer state copy failed\n");
        std::exit(2);
    }
}

// ---- the GDN step ----------------------------------------------------------------------------------------------------------------------------------
void gdn_layer_step(const GdnStepArgs& a, void* stream) {
    using namespace strata::kernels;
    if (a.n_tok < 1 || a.channels < 1 || a.qk_heads < 1 || a.v_heads < 1 || a.state_size < 1 || !a.conv_hist || !a.qkv || !a.conv_w || !a.h || !a.x ||
        !a.state || !a.z || !a.gamma || !a.y || !a.gate || !a.beta || !a.w_alpha || !a.w_beta || !a.dt || !a.ssm_a || a.n_embd < 1 ||
        (!a.verify && a.n_tok > 1 && a.n_keep_dev == nullptr) || (a.verify && (a.keep_qkv == nullptr || a.n_tok > kVerifyLongT))) {
        std::fprintf(stderr, "[one-fault] gdn_layer_step: invalid arguments\n");
        std::exit(2);
    }
    if (a.state_size != gdn_compiled_state_size() || a.state_size != fused_gdn_compiled_state_size()) {
        std::fprintf(stderr, "[one-fault] gdn_layer_step: state size %d, the kernels are compiled for %d\n", a.state_size, gdn_compiled_state_size());
        std::exit(2);
    }
    if (a.conv_kernel != gdn_compiled_conv_kernel()) {   // review row 4: another conv width gave a silent wrong result
        std::fprintf(stderr, "[one-fault] gdn_layer_step: m.ssm.conv_kernel %d, the conv kernels are compiled for %d\n", a.conv_kernel, gdn_compiled_conv_kernel());
        std::exit(2);
    }
    if (a.verify) {
        // U-B3b-5, a verify window (the existing engine split, verify_kernels.hpp:3-12): the verify half writes only the per-token outputs. The conv history and the state stay as they were;
        // gdn_layer_commit writes them for the kept tokens, from a.h, a.gate, a.beta (the keep buffers of the layer) and keep_qkv.
        gdn_conv_l2_multi(a.conv_hist, a.qkv, a.conv_w, a.h, a.channels, 2 * a.qk_heads, a.conv_eps, a.n_tok, stream, 0, false);
        cudaMemcpyAsync(a.keep_qkv, a.qkv, (size_t) a.n_tok * (size_t) a.channels * sizeof(float), cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
        for (int i = 0; i < gdn_chunk_count(a.n_tok); ++i) {
            const GdnChunk c = gdn_chunk(a.n_tok, i);
            gdn_ab_multi(a.x + (int64_t) c.t0 * a.n_embd, a.w_alpha, a.w_beta, a.dt, a.ssm_a, a.gate + (int64_t) c.t0 * a.v_heads, a.beta + (int64_t) c.t0 * a.v_heads, a.n_embd, a.v_heads, c.n, stream);
        }
        gdn_step_norm_multi(a.state, a.h, a.channels, a.gate, a.beta, a.z, a.gamma, a.norm_eps, a.y, a.qk_heads, a.v_heads, a.n_tok, nullptr, stream);
        return;
    }
    // conv + L2 + alpha/beta gates for the whole window: fused gdn_conv_ab_multi when prefill_fast is enabled (LG-20), else separate conv + ab (default G3)
    const bool one = a.n_tok == 1;
    if (a.prefill_fast && a.channels % a.state_size == 0 && a.n_embd % 8 == 0) {
        for (int i = 0; i < gdn_chunk_count(a.n_tok); ++i) {
            const GdnChunk c = gdn_chunk(a.n_tok, i);
            gdn_conv_ab_multi(a.conv_hist, a.qkv, a.conv_w, a.h, a.channels, 2 * a.qk_heads, a.conv_eps, c.n, c.t0, one,
                              a.x + (int64_t) c.t0 * a.n_embd, a.w_alpha, a.w_beta, a.dt, a.ssm_a,
                              a.gate + (int64_t) c.t0 * a.v_heads, a.beta + (int64_t) c.t0 * a.v_heads, a.n_embd, a.v_heads, stream);
        }
        if (!one) gdn_conv_commit(a.conv_hist, a.qkv, a.channels, a.n_keep_dev, stream);
    } else {
        gdn_conv_l2_multi(a.conv_hist, a.qkv, a.conv_w, a.h, a.channels, 2 * a.qk_heads, a.conv_eps, a.n_tok, stream, 0, one);
        // a window of more than one token does not advance the history in the kernel: the commit launch does, with the token count read from the device
        if (!one) gdn_conv_commit(a.conv_hist, a.qkv, a.channels, a.n_keep_dev, stream);
        // the gates, in chunks of at most kVerifyMaxT columns (gdn_ab_multi refuses more)
        for (int i = 0; i < gdn_chunk_count(a.n_tok); ++i) {
            const GdnChunk c = gdn_chunk(a.n_tok, i);
            gdn_ab_multi(a.x + (int64_t) c.t0 * a.n_embd, a.w_alpha, a.w_beta, a.dt, a.ssm_a, a.gate + (int64_t) c.t0 * a.v_heads, a.beta + (int64_t) c.t0 * a.v_heads,
                         a.n_embd, a.v_heads, c.n, stream);
        }
    }
    // the recurrence: under prefill_fast use chunked gdn_step_norm_multi (LG-1); otherwise keep the default per-token fused_gdn_step_norm (sigmoid(z), unit Q4-OUTPUT).
    const int64_t qk = (int64_t) a.qk_heads * a.state_size, vz = (int64_t) a.v_heads * a.state_size;
    if (a.prefill_fast && (a.chunk_keep != nullptr || (a.n_tok <= kVerifyMaxT && a.n_keep_dev != nullptr))) {
        for (int i = 0; i < gdn_chunk_count(a.n_tok); ++i) {
            const GdnChunk c = gdn_chunk(a.n_tok, i);
            const int32_t* nk = (a.n_tok <= kVerifyMaxT && a.n_keep_dev != nullptr) ? a.n_keep_dev : (a.chunk_keep + c.n);
            gdn_step_norm_multi(a.state, a.h + (int64_t) c.t0 * a.channels, a.channels,
                                a.gate + (int64_t) c.t0 * a.v_heads, a.beta + (int64_t) c.t0 * a.v_heads,
                                a.z + (int64_t) c.t0 * vz, a.gamma, a.norm_eps, a.y + (int64_t) c.t0 * vz,
                                a.qk_heads, a.v_heads, c.n, nk, stream);
        }
        return;
    }
    for (int t = 0; t < a.n_tok; ++t) {
        const float* h = a.h + (int64_t) t * a.channels;
        fused_gdn_step_norm(a.state, h, h + qk, h + 2 * qk, a.gate + (int64_t) t * a.v_heads, a.beta + (int64_t) t * a.v_heads, a.z + (int64_t) t * vz, a.gamma,
                            a.norm_eps, a.y + (int64_t) t * vz, a.qk_heads, a.v_heads, stream);
    }
}

// U-B3b-5: the commit half of a verify window (see GdnCommitArgs in qwen4_trunk.cuh).
void gdn_layer_commit(const GdnCommitArgs& a, void* stream) {
    using namespace strata::kernels;
    if (a.n_max < 1 || a.n_max > kVerifyLongT || a.channels < 1 || a.qk_heads < 1 || a.v_heads < 1 || !a.conv_hist || !a.state || !a.keep_qkv || !a.keep_h || !a.keep_gate || !a.keep_beta ||
        !a.z_scratch || !a.gamma || !a.y_scratch || !a.n_keep_dev) {
        std::fprintf(stderr, "[one-fault] gdn_layer_commit: invalid arguments\n");
        std::exit(2);
    }
    gdn_conv_commit(a.conv_hist, a.keep_qkv, a.channels, a.n_keep_dev, stream);
    gdn_step_norm_multi(a.state, a.keep_h, a.channels, a.keep_gate, a.keep_beta, a.z_scratch, a.gamma, a.norm_eps, a.y_scratch, a.qk_heads, a.v_heads, a.n_max, a.n_keep_dev, stream, a.n_max, nullptr);
}

// ---- Qwen4TrunkState (continuation 1, item 2) ---------------------------------------------------------------------------------------------------------
void trunk_state_free(TrunkBuffers* b) {
    float** all[] = {&b->hc_stream, &b->hc_xn, &b->hc_lo, &b->hc_inject, &b->hc_mixed, &b->gdn_h, &b->qsa_q, &b->gdn_state,
                     &b->ple_qn, &b->ple_gated, &b->ple_gate, &b->ple_hist, &b->ple_snap};
    for (float** p : all) {
        if (*p != nullptr) cudaFree(*p);
        *p = nullptr;
    }
}
bool trunk_state_alloc(const TrunkDims& d, TrunkBuffers* out, std::string* why) {
    *out = TrunkBuffers();
    out->plan = trunk_plan(d);
    out->alloc = trunk_alloc_plan(d, out->plan);
    const TrunkPlan& p = out->plan;
    struct Item { float** dst; int64_t bytes; const char* name; };
    const Item items[] = {
        {&out->hc_stream, p.hc_stream_b, "hc_stream"}, {&out->hc_xn, p.hc_xn_b, "hc_xn"}, {&out->hc_lo, p.hc_lo_b, "hc_lo"},
        {&out->hc_inject, p.hc_inject_b, "hc_inject"}, {&out->hc_mixed, p.hc_mixed_b, "hc_mixed"}, {&out->gdn_h, p.gdn_h_b, "gdn_h"},
        // Pack [state | conv_hist] contiguously per GDN layer so gdn_commit_layers walks uniform layer_stride.
        {&out->qsa_q, p.qsa_q_b, "qsa_q"}, {&out->gdn_state, out->alloc.n_gdn * (p.gdn_state_b + p.gdn_conv_hist_b), "gdn_state"},
        // fix turn 2: the PLE postops scratch, and the history (zero at the start, as the GDN history) and the snapshots of each PLE layer
        {&out->ple_qn, p.ple_qn_b, "ple_qn"}, {&out->ple_gated, p.ple_gated_b, "ple_gated"}, {&out->ple_gate, p.ple_gate_b, "ple_gate"},
        {&out->ple_hist, out->alloc.n_ple * p.ple_hist_b, "ple_hist"}, {&out->ple_snap, out->alloc.n_ple * p.ple_snap_b, "ple_snap"},
    };
    for (const Item& it : items) {
        if (it.bytes <= 0) continue;   // a trunk with no GDN layer has no GDN buffer; a trunk with no PLE layer has no PLE buffer
        void* q = nullptr;
        if (cudaMalloc(&q, (size_t) it.bytes) != cudaSuccess || cudaMemset(q, 0, (size_t) it.bytes) != cudaSuccess) {
            cudaGetLastError();
            if (q != nullptr) cudaFree(q);
            if (why != nullptr) *why = std::string("cudaMalloc of ") + it.name + " (" + std::to_string((long long) it.bytes) + " bytes) failed";
            trunk_state_free(out);
            return false;
        }
        *it.dst = (float*) q;
    }
    return true;
}

}  // namespace qwen4
