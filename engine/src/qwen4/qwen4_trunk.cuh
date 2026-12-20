// qwen4_trunk.cuh - U-B3b-4 (step B3b, DESIGN-QWEN4.md lines 380-403). ASD-STE100. C++17. The first half is a HOST header (no CUDA type): it holds the
// dimensions, the layer rule, the M-RoPE stream rule, the buffer plan and the B0-26 MEM row of the Qwen4 trunk. It has NO model number: each value comes from the
// facts m.* (Qwen4Facts of qwen4_loader.hpp, or any type with num() and get()) and from the data row m.reserve.m_forest_cap.
// The second half (inside #ifdef QWEN4_TRUNK_DEVICE) declares the CUDA entry points of qwen4_trunk.cu. The hyper-connection struct HcArgs and its two entry points
// (qwen4_hc.cu) are plain host declarations, visible in both builds.
// Sources of the rules (read in this tree):
//   - a layer il of the trunk is a QSA (full attention) layer when il % interval == interval - 1: include/strata/artifact/gguf_reader.hpp:700.
//   - the GDN conv width C = 2 * ssm.state_size * ssm.group_count + ssm.inner_size: include/strata/artifact/gguf_reader.hpp:848.
//   - the GDN q, k, v of one token are h, h + HK*S, h + 2*HK*S: src/core/layer.cpp:365.
//   - the hyper-connection read and write (per-stream RMSNorm, lo = silu(down . xn / hc), gate = sigmoid(up . lo), mean over streams, inject = inject . xn,
//     write R += bo * 2 sigmoid(inj / hc)): include/strata/kernels/fused_gr.hpp:7-15 and src/kernels/gr_parity.cpp:72-134 (the ref/gr.py transcription).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "strata/core/geometry.hpp"   // kCompiledGeometry: the one shape that the kernel libraries are compiled for

namespace qwen4 {

// The hyper-connection with run-time dimensions (the fused_gr kernels are compiled for 2560 / 4 / 320 and fused_gr_supported refuses another geometry).
// Weights are BF16 (uint16 bits). Layouts as fused_gr.hpp: w_down [low_rank][hc*hidden], w_up [(c*hidden + d)][low_rank], w_inject [hc][hc*hidden].
struct HcArgs {
    int n_tok = 0, hidden = 0, hc = 0, low_rank = 0;
    float eps = 0.0f;
    const float* R = nullptr;            // [n_tok, hc*hidden]
    const float* w_norm = nullptr;       // [hc*hidden]
    const uint16_t* w_down = nullptr;
    const uint16_t* w_up = nullptr;
    const uint16_t* w_inject = nullptr;  // null: no injection (the final mixer)
    float* xn = nullptr;                 // scratch [n_tok, hc*hidden]
    float* lo = nullptr;                 // scratch [n_tok, low_rank]
    float* mixed = nullptr;              // out [n_tok, hidden]
    float* inject = nullptr;             // out [n_tok, hc] (when w_inject)
};
void hc_read(const HcArgs& a, void* stream);
// R[t, c, d] += bo[t, d] * 2 sigmoid(inj[t, c] / hc)
void hc_write(float* R, const float* bo, const float* inj, int n_tok, int hidden, int hc, void* stream);

// The three elementwise kernels of the hook bodies (qwen4_hc.cu; tested by the thread emulator, tests/one/b3b4cuda). Plain F32, run-time sizes.
//   gate_mul_f32:           y[r * ldy + c] *= sigmoid(g[r * ldg + c])                       (the attention gate: attention x sigmoid(gate))
//   row_sigmoid_scale_f32:  y[r * cols + c] *= sigmoid(s[r])                                 (the shared expert gate)
//   swiglu_f32:             out[i] = silu(g[i]) * u[i]                                       (the shared expert activation)
void gate_mul_f32(float* y, int64_t ldy, const float* g, int64_t ldg, int rows, int cols, void* stream);
void row_sigmoid_scale_f32(float* y, int cols, const float* s, int rows, void* stream);
void swiglu_f32(const float* g, const float* u, float* out, int64_t n, void* stream);
// U-B3c-2 fix turn 3 (R23): the mark of the PLE row upload for a kernel trace (O12, tools/one/adapters/qwen4.kt.py). It launches the kernel ple_rows_h2d_mark_kernel (one block,
// one thread, no work) on the stream. A trace record of a copy has no name, and the kernel after the upload is the hc read of layer 0 (the PLE block runs at a layer of
// m.ple.layers), so only this mark tells the PLE upload from the other host to device copies. Call it directly in front of the upload, with no other launch between them.
void ple_rows_h2d_mark(void* stream);

// U-B3b-5 (the MTP block, qwen4_mtp.cuh), plain F32, run-time sizes (qwen4_hc.cu; tested by the thread emulator):
//   rms_norm_streams_f32:  out[r, c, :] = x[r, c, :] * rsqrt(mean(x[r, c, :]^2) + eps) * gamma[c, :]   (per row r and stream c; streams = 1 is the plain row RMSNorm)
//   mtp_concat_f32:        out[(r * streams + c), :] = [ e[r, :] | hn[r, c, :] ]                       (2 * hidden values: the input row of nextn.eh_proj for stream c of row r)
//   argmax_rows_f32:       out[r] = the index of the largest of x[r, 0 .. cols - 1] (a tie: the lowest index; no finite value: 0)
void rms_norm_streams_f32(const float* x, const float* gamma, float* out, int n_rows, int streams, int width, float eps, void* stream);
void mtp_concat_f32(const float* e, const float* hn, float* out, int n_rows, int streams, int hidden, void* stream);
void argmax_rows_f32(const float* x, int n_rows, int cols, int32_t* out, void* stream);

// Unit Q4-ONE-RUN / U-GGUF-TYPES (qwen4_hc.cu): y[t, o] = sum_i w[o, i] * x[t, i] for F32 / F16 matrices [n_in, n_out] and n_tok rows.
void f32_matmul(const float* w, const float* x, float* y, int n_in, int n_out, int n_tok, void* stream);
void f16_matmul(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok, void* stream);

// ---- the dimensions of the trunk (all from m.*) --------------------------------------------------------------------------------------------------
struct TrunkDims {
    int64_t num_hidden_layers = 0, drafter_layers = 0, n_trunk = 0;
    int64_t hidden = 0, hc_count = 0, hc_low_rank = 0, full_attn_interval = 0;
    int64_t attn_heads = 0, attn_kv_heads = 0, attn_key_len = 0, attn_value_len = 0;
    int64_t idx_heads = 0, idx_key_len = 0, idx_top_k = 0;
    int64_t n_routed = 0, n_used = 0, ffn = 0, ffn_shared = 0;
    int64_t vocab = 0;
    int64_t rope_dim = 0;
    int64_t rope_sections[4] = {0, 0, 0, 0};
    int64_t ssm_state = 0, ssm_groups = 0, ssm_rank = 0, ssm_inner = 0, ssm_conv = 0;
    int64_t m_forest_cap = 0;   // the row m.reserve.m_forest_cap (M_max): the widest verify forest (tokens in one verify window)
    int64_t step_cap = 0;       // plain prefill/decode step row capacity (>= m_forest_cap; pair.serve.read_chunk or STRATA_ONE_READ_CHUNK)
    int64_t batch_cap() const { return step_cap > m_forest_cap ? step_cap : m_forest_cap; }
    double rms_eps = 0.0, rope_base = 0.0;
    // the PLE (fix turn 2, DESIGN-QWEN4.md:388): the trunk layers that run the PLE postops before their attention block (m.ple.layers, ascending), the conv
    // width (m.ple.conv_kernel) and the n-gram window (m.ple.ngram_size). The history of a PLE layer is (conv_kernel - 1) x ngram_size rows (qwen4_ple.hpp:7, ngram.hpp history_len).
    std::vector<int64_t> ple_layers;
    int64_t ple_conv_kernel = 0, ple_ngram = 0;
    int64_t ssm_conv_channels() const { return 2 * ssm_state * ssm_groups + ssm_inner; }
    int64_t hc_dim() const { return hc_count * hidden; }
    int64_t ple_history() const { return (ple_conv_kernel - 1) * ple_ngram; }
    int64_t n_ple() const { return (int64_t) ple_layers.size(); }
};

inline double fact_double(const std::string* s, double dflt) {
    if (s == nullptr || s->empty()) return dflt;
    char* end = nullptr;
    const double v = std::strtod(s->c_str(), &end);
    return (*end == '\0') ? v : dflt;
}

inline bool trunk_dims_valid(const TrunkDims& d, std::string* why);

// Reads the dimensions. F has num(key, dflt) and get(key) (Qwen4Facts). false: `why` names the missing or bad fact.
template <class F>
inline bool trunk_dims_from_facts(const F& f, int64_t m_forest_cap, TrunkDims& d, std::string* why, int64_t step_cap = 0) {
    auto need = [&](const char* k, int64_t& out) -> bool {
        const long long v = f.num(k, -1);
        if (v <= 0) { if (why) *why = std::string("the fact m.") + k + " is missing or not positive"; return false; }
        out = v;
        return true;
    };
    d = TrunkDims();
    if (!need("num_hidden_layers", d.num_hidden_layers) || !need("hidden_size", d.hidden) || !need("hc.count", d.hc_count) ||
        !need("hc.low_rank", d.hc_low_rank) || !need("attn.heads", d.attn_heads) || !need("attn.kv_heads", d.attn_kv_heads) ||
        !need("attn.key_length", d.attn_key_len) || !need("attn.value_length", d.attn_value_len) || !need("indexer.heads", d.idx_heads) ||
        !need("indexer.key_length", d.idx_key_len) || !need("indexer.top_k", d.idx_top_k) || !need("n_routed_experts", d.n_routed) ||
        !need("num_experts_per_tok", d.n_used) || !need("intermediate_size", d.ffn) || !need("shared_intermediate_size", d.ffn_shared) ||
        !need("rope.dim", d.rope_dim) || !need("ssm.state_size", d.ssm_state) || !need("ssm.group_count", d.ssm_groups) ||
        !need("ssm.time_step_rank", d.ssm_rank) || !need("ssm.inner_size", d.ssm_inner) || !need("ssm.conv_kernel", d.ssm_conv))
        return false;
    d.drafter_layers = f.num("drafter.layers", 0);
    d.full_attn_interval = f.num("full_attn_interval", 0);
    d.n_trunk = d.num_hidden_layers - d.drafter_layers;
    const long long vu = f.num("vocab_unpadded", -1);
    d.vocab = vu > 0 ? vu : f.num("vocab_size", -1);   // m.vocab_unpadded, else m.vocab_size
    const std::vector<long long> sec = f.list("rope.sections");
    for (size_t i = 0; i < sec.size() && i < 4; ++i) d.rope_sections[i] = sec[i];
    d.rms_eps = fact_double(f.get("rms_eps"), 0.0);
    d.rope_base = fact_double(f.get("rope.freq_base"), 0.0);
    d.m_forest_cap = m_forest_cap;
    d.step_cap = step_cap > m_forest_cap ? step_cap : m_forest_cap;
    // the PLE layers (fix turn 2). m.ple.layers is optional in the loader (qwen4_loader.hpp:79), but a model with a PLE geometry (m.ple.dim) and no
    // m.ple.layers is refused: the trunk would run without its PLE block (a different model, generate.cpp:6194-6195).
    if (f.get("ple.layers") != nullptr) {
        for (long long v : f.list("ple.layers")) d.ple_layers.push_back((int64_t) v);
        if (!d.ple_layers.empty()) {
            d.ple_conv_kernel = f.num("ple.conv_kernel", -1);
            d.ple_ngram = f.num("ple.ngram_size", -1);
        }
    } else if (f.get("ple.dim") != nullptr) {
        if (why) *why = "the fact m.ple.layers is missing, but the model has a PLE geometry (m.ple.dim): the PLE postop hooks need m.ple.layers";
        return false;
    }
    return trunk_dims_valid(d, why);
}

inline bool trunk_dims_valid(const TrunkDims& d, std::string* why) {
    auto bad = [&](const std::string& s) { if (why) *why = s; return false; };
    if (d.n_trunk <= 0) return bad("n_trunk = m.num_hidden_layers - m.drafter.layers is not positive");
    if (d.full_attn_interval < 2) return bad("m.full_attn_interval is missing or below 2 (the GDN / QSA pattern)");
    if (d.vocab <= 0) return bad("m.vocab_unpadded and m.vocab_size are both missing");
    if (d.m_forest_cap <= 0) return bad("m.reserve.m_forest_cap is missing or not positive");
    if (d.attn_kv_heads <= 0 || d.attn_heads % d.attn_kv_heads != 0) return bad("m.attn.heads is not a multiple of m.attn.kv_heads");
    if (d.ssm_inner != d.ssm_state * d.ssm_rank) return bad("m.ssm.inner_size != m.ssm.state_size x m.ssm.time_step_rank");
    if (d.ssm_rank % d.ssm_groups != 0) return bad("m.ssm.time_step_rank is not a multiple of m.ssm.group_count");
    if (d.idx_top_k <= 0 || d.rope_dim <= 0 || d.rope_dim % 2 != 0) return bad("m.indexer.top_k or m.rope.dim is not valid");
    if (d.n_used <= 0 || d.n_used > d.n_routed) return bad("m.num_experts_per_tok is not in 1 .. m.n_routed_experts");
    for (size_t i = 0; i < d.ple_layers.size(); ++i) {
        const int64_t il = d.ple_layers[i];
        if (il < 0 || il >= d.n_trunk) return bad("m.ple.layers holds layer " + std::to_string((long long) il) + ", not a trunk layer (0 .. n_trunk - 1 = " + std::to_string((long long) (d.n_trunk - 1)) + ")");
        if (i > 0 && il <= d.ple_layers[i - 1]) return bad("m.ple.layers is not in ascending order without repeats");
    }
    if (!d.ple_layers.empty()) {
        if (d.ple_conv_kernel < 2) return bad("m.ple.conv_kernel is missing or below 2 (the PLE conv needs a history)");
        if (d.ple_ngram < 1) return bad("m.ple.ngram_size is missing or not positive");
    }
    return true;
}

// A layer of the trunk is QSA (full attention) at every interval-th place; the others are GDN. A drafter layer (il >= n_trunk) is neither (U-B3b-5).
inline bool layer_is_qsa(const TrunkDims& d, int64_t il) {
    return il >= 0 && il < d.n_trunk && d.full_attn_interval >= 2 && (il % d.full_attn_interval == d.full_attn_interval - 1);
}
inline int64_t n_qsa_layers(const TrunkDims& d) { int64_t n = 0; for (int64_t il = 0; il < d.n_trunk; ++il) n += layer_is_qsa(d, il) ? 1 : 0; return n; }
inline int64_t n_gdn_layers(const TrunkDims& d) { return d.n_trunk - n_qsa_layers(d); }
// A trunk layer runs the PLE postops (before its attention block) when it is in m.ple.layers. ple_index: its place in m.ple.layers, -1 when it is not there.
inline int ple_index(const TrunkDims& d, int64_t il) {
    for (size_t i = 0; i < d.ple_layers.size(); ++i) if (d.ple_layers[i] == il) return (int) i;
    return -1;
}
inline bool layer_is_ple(const TrunkDims& d, int64_t il) { return il >= 0 && il < d.n_trunk && ple_index(d, il) >= 0; }

// ---- M-RoPE (interleaved, ggml rope_multi with is_imrope) ------------------------------------------------------------------------------------
// The stream of rotary pair `pair` (0 .. rope_dim/2 - 1): 0 time, 1 height, 2 width, 3 extra. Sector s = pair % 3 picks the candidate; the pair keeps that
// stream while pair < 3 * sections[s]; any other pair takes the extra stream (3). With sections 11/11/10/0 and 32 pairs this is pair % 3 (mrope.hpp:49-51).
inline int mrope_stream(int pair, const int64_t sections[4]) {
    const int s = pair % 3;
    return pair < 3 * sections[s] ? s : 3;
}

// Step scratch capacity for non-verify reads (M_step): max(m_forest_cap, step_cap) via d.batch_cap(). Verify-only keep/snapshot buffers stay at m_forest_cap.
inline int64_t trunk_step_cap(const TrunkDims& d) { return d.batch_cap(); }

// ---- the buffer plan (bytes), every shape from m.* and M_max ---------------------------------------------------------------------------------------
struct TrunkPlan {
    int64_t hc_stream_b = 0;     // [M_max, hc * hidden] f32: the HyperConnection stream R
    int64_t hc_xn_b = 0;         // [M_max, hc * hidden] f32: the normed stream (the scratch of the read)
    int64_t hc_lo_b = 0;         // [M_max, low_rank] f32
    int64_t hc_inject_b = 0;     // [M_max, hc] f32 (and a second one for the fold of the previous half)
    int64_t hc_mixed_b = 0;      // [M_max, hidden] f32
    int64_t gdn_conv_hist_b = 0; // [conv_channels, conv_kernel - 1] f32 a GDN layer, one slot
    int64_t gdn_state_b = 0;     // [rank, state, state] f32 a GDN layer, one slot (0 B/token of KV growth)
    int64_t gdn_keep_b = 0;      // U-B3b-5: [M_max, 2 * channels + 2 * rank] f32 a GDN layer: the verify keep buffers (qkv, h, gate, beta); one slot. NOT in total_b: qwen4_mtp.cu allocates them (mtp_state_alloc)
    int64_t gdn_h_b = 0;         // [M_max, conv_channels] f32
    int64_t qsa_q_b = 0;         // [M_max, heads * key_len] f32
    // the PLE (fix turn 2): 0 when m.ple.layers is empty. The postops scratch is shared by the PLE layers; the history and the snapshots exist once a PLE layer.
    int64_t ple_qn_b = 0;        // [M_max, hc * hidden] f32: the normed hidden, then the normed gated values (native_ple_postops_batch_snap query_norm)
    int64_t ple_gated_b = 0;     // [M_max, hc * hidden] f32
    int64_t ple_gate_b = 0;      // [M_max, hc] f32
    int64_t ple_hist_b = 0;      // [ple_history, hc * hidden] f32 a PLE layer, one slot (row-fastest, ple.hpp:99-101)
    int64_t ple_snap_b = 0;      // [M_max, ple_history, hc * hidden] f32 a PLE layer: the history after each token (the rollback of U-B3b-5, DESIGN-QWEN4.md:422)
    int64_t total_b = 0;
};
// The conv width comes from the dims (m.ssm.conv_kernel, read by trunk_dims_from_facts): the history of a GDN layer is width - 1 columns.
inline TrunkPlan trunk_plan(const TrunkDims& d) {
    TrunkPlan p;
    const int64_t M = d.batch_cap(), MF = d.m_forest_cap, F = (int64_t) sizeof(float);
    p.hc_stream_b = M * d.hc_dim() * F;
    p.hc_xn_b = M * d.hc_dim() * F;
    p.hc_lo_b = M * d.hc_low_rank * F;
    p.hc_inject_b = 2 * M * d.hc_count * F;
    p.hc_mixed_b = M * d.hidden * F;
    p.gdn_conv_hist_b = d.ssm_conv_channels() * (d.ssm_conv - 1) * F;
    p.gdn_state_b = d.ssm_rank * d.ssm_state * d.ssm_state * F;
    p.gdn_keep_b = MF * (2 * d.ssm_conv_channels() + 2 * d.ssm_rank) * F;
    p.gdn_h_b = M * d.ssm_conv_channels() * F;
    p.qsa_q_b = M * d.attn_heads * d.attn_key_len * F;
    if (d.n_ple() > 0) {
        p.ple_qn_b = M * d.hc_dim() * F;
        p.ple_gated_b = M * d.hc_dim() * F;
        p.ple_gate_b = M * d.hc_count * F;
        p.ple_hist_b = d.ple_history() * d.hc_dim() * F;
        p.ple_snap_b = MF * d.ple_history() * d.hc_dim() * F;
    }
    p.total_b = p.hc_stream_b + p.hc_xn_b + p.hc_lo_b + p.hc_inject_b + p.hc_mixed_b + p.gdn_h_b + p.qsa_q_b + p.ple_qn_b + p.ple_gated_b + p.ple_gate_b;
    return p;
}

// ---- B0-26 (S21-T-HEADLOGITS): the MEM row of lm_head and of the logits buffer ---------------------------------------------------------------------
struct HeadMem {
    int64_t head_weights_b = 0;   // the bytes of lm_head [hidden, V] as the file holds them (the caller reads them from the tensor)
    int64_t logits_buf_b = 0;     // M_max * V * sizeof(float)
    int64_t vocab = 0;
    int64_t m_max = 0;
};
inline HeadMem head_mem_plan(const TrunkDims& d, int64_t head_weights_bytes) {
    HeadMem h;
    const int64_t M = d.batch_cap();
    h.head_weights_b = head_weights_bytes;
    h.vocab = d.vocab;
    h.m_max = M;
    h.logits_buf_b = M * d.vocab * (int64_t) sizeof(float);
    return h;
}
inline std::string head_mem_line(const HeadMem& h) {
    char b[256];
    std::snprintf(b, sizeof b, "[one-mem] MEM head_weights_b=%lld logits_buf_b=%lld vocab=%lld m_max=%lld", (long long) h.head_weights_b,
                  (long long) h.logits_buf_b, (long long) h.vocab, (long long) h.m_max);
    return b;
}

// ---- the layer loop (item 1 of the continuation): the order of the trunk forward, with the tensor binding behind a hook type ---------------------------------
// H is Qwen4Hooks (qwen4_hooks.hpp, fix turn 1 of U-B3b-4): it holds the bodies. It binds the tensors of layer il, runs RMSNorm, the QKV + gate MMVQ and the M-RoPE calls, and then calls qsa_layer_step or
// gdn_layer_step (qwen4_trunk.cu). The loop owns the ORDER and the guards only: each layer runs the attention block (QSA or GDN by layer_is_qsa), then the FFN
// block. A hook returns false for a fault; the loop stops at the first one and names the layer.
// Fix turn 2 (DESIGN-QWEN4.md:388): a layer of m.ple.layers runs the PLE block FIRST: the PLE postops update the stream R before the attention block reads it
// (the order of the existing engine: src/core/layer.cpp:1485-1489 and :1504-1535, the PLE at the start of the PLE layer, before its own hyper-connection read).
//   bool ple_block(int64_t il, int n_tok)   bool attn_block(int64_t il, bool is_qsa, int n_tok)   bool ffn_block(int64_t il, int n_tok)
template <class H>
inline bool trunk_layer_loop(const TrunkDims& d, H& h, int n_tok, std::string* why) {
    if (n_tok < 1 || n_tok > d.batch_cap()) {
        if (why) *why = "n_tok " + std::to_string((long long) n_tok) + " is not in 1 .. step batch cap (" + std::to_string((long long) d.batch_cap()) + ")";
        return false;
    }
    for (int64_t il = 0; il < d.n_trunk; ++il) {
        if (layer_is_ple(d, il) && !h.ple_block(il, n_tok)) { if (why) *why = "layer " + std::to_string((long long) il) + ": the PLE block failed"; return false; }
        if (!h.attn_block(il, layer_is_qsa(d, il), n_tok)) { if (why) *why = "layer " + std::to_string((long long) il) + ": the attention block failed"; return false; }
        if (!h.ffn_block(il, n_tok)) { if (why) *why = "layer " + std::to_string((long long) il) + ": the FFN block failed"; return false; }
    }
    return true;
}

// The per-slot GDN buffers exist once per GDN layer (conv history and state), so the device allocation needs the layer counts (item 2).
struct TrunkAllocPlan {
    int64_t n_gdn = 0;              // n_gdn_layers(d)
    int64_t gdn_conv_hist_b = 0;    // per layer
    int64_t gdn_state_b = 0;        // per layer
    int64_t n_ple = 0;              // the layers of m.ple.layers (fix turn 2)
    int64_t ple_hist_b = 0;         // per PLE layer
    int64_t ple_snap_b = 0;         // per PLE layer
    int64_t shared_b = 0;           // TrunkPlan::total_b
    int64_t total_b = 0;            // shared_b + n_gdn * (conv + state) + n_ple * (history + snapshots)
};
inline TrunkAllocPlan trunk_alloc_plan(const TrunkDims& d, const TrunkPlan& p) {
    TrunkAllocPlan a;
    a.n_gdn = n_gdn_layers(d);
    a.gdn_conv_hist_b = p.gdn_conv_hist_b;
    a.gdn_state_b = p.gdn_state_b;
    a.n_ple = d.n_ple();
    a.ple_hist_b = p.ple_hist_b;
    a.ple_snap_b = p.ple_snap_b;
    a.shared_b = p.total_b;
    a.total_b = p.total_b + a.n_gdn * (p.gdn_conv_hist_b + p.gdn_state_b) + a.n_ple * (p.ple_hist_b + p.ple_snap_b);
    return a;
}

// ---- the startup guards (one rule: [one-fault] + exit 2) ----------------------------------------------------------------------------------------------
// The GDN kernels are compiled for ONE state size (verify_kernels.cu S, fused_gdn.cu S). A model with another m.ssm.state_size is refused here.
inline bool state_size_ok(const TrunkDims& d, int compiled_state_size, std::string* why) {
    if (d.ssm_state != compiled_state_size) {
        if (why) *why = "m.ssm.state_size = " + std::to_string((long long) d.ssm_state) + " but the GDN kernels are compiled for " + std::to_string(compiled_state_size);
        return false;
    }
    return true;
}
// The GDN conv kernels are compiled for ONE width (verify_kernels.cu: a history of 3 columns, so a width of 4). Another m.ssm.conv_kernel is refused here (review row 4).
inline bool conv_kernel_ok(const TrunkDims& d, int compiled_conv_kernel, std::string* why) {
    if (d.ssm_conv != compiled_conv_kernel) {
        if (why) *why = "m.ssm.conv_kernel = " + std::to_string((long long) d.ssm_conv) + " but the GDN conv kernels are compiled for " + std::to_string(compiled_conv_kernel);
        return false;
    }
    return true;
}
// The kernel libraries are compiled for ONE shape (engine/cmake/strata_geometry.cmake: strata-qwen4 takes -DSTRATA_GEOMETRY=q4_lite). A model of another shape is refused here, before the first
// kernel call: a kernel of another shape stops in a step, and the process does not end (card run 4 of 14 Dec 2026, qsa_decode_attn_batch).
inline bool geometry_ok(const TrunkDims& d, const strata::core::ModelGeometry& g, const char* name, std::string* why) {
    const struct { const char* fact; int64_t model, built; } rows[] = {
        {"hidden_size", d.hidden, g.n_embd}, {"attn.heads", d.attn_heads, g.n_head}, {"attn.kv_heads", d.attn_kv_heads, g.n_head_kv}, {"attn.key_length", d.attn_key_len, g.head_dim},
        {"rope.dim", d.rope_dim, g.n_rot}, {"hc.count", d.hc_count, g.hc}, {"hc.low_rank", d.hc_low_rank, g.hc_lr}, {"indexer.heads", d.idx_heads, g.idx_q_heads},
        {"indexer.key_length", d.idx_key_len, g.idx_key_dim}, {"n_routed_experts", d.n_routed, g.n_expert}, {"num_experts_per_tok", d.n_used, g.n_expert_used},
        {"intermediate_size", d.ffn, g.n_ff}, {"shared_intermediate_size", d.ffn_shared, g.n_ff_shexp}, {"ssm.state_size", d.ssm_state, g.ssm_state_size},
        {"ssm.group_count", d.ssm_groups, g.ssm_k_heads}, {"ssm.time_step_rank", d.ssm_rank, g.ssm_v_heads}};
    for (const auto& r : rows)
        if (r.model != r.built) {
            if (why) *why = std::string("m.") + r.fact + " = " + std::to_string((long long) r.model) + " but the kernels are compiled for " + std::to_string((long long) r.built) + " (geometry " + name + ")";
            return false;
        }
    return true;
}
[[noreturn]] inline void trunk_fault(const char* what, const std::string& why) {
    std::fprintf(stderr, "[one-fault] %s: %s\n", what, why.c_str());
    std::fflush(stderr);
    std::exit(2);
}

}  // namespace qwen4

#ifdef QWEN4_TRUNK_DEVICE
// ---- the CUDA entry points (qwen4_trunk.cu) ----------------------------------------------------------------------------------------------------------
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/rope_scaling.hpp"

namespace qwen4 {

// The B0-26 allocation (review row 3): lm_head is taken from the tensor (bind_head of qwen4_layer_bind.hpp gives the mapped bytes and their size): this allocates the card copy of
// lm_head [m.hidden_size, V] with exactly the bytes of the tensor, copies it, allocates the [M_max, V] f32 logits, and prints the MEM row with head_weights_b = the tensor bytes.
// weights == nullptr on a failed cudaMalloc or copy (the caller exits 2); `why` names the buffer.
struct HeadBuffers {
    void* weights = nullptr;   // the bytes of lm_head, as the file holds them (the type is the type of the tensor)
    float* logits = nullptr;   // [M_max, V]
    HeadMem mem;
};
HeadBuffers head_logits_init(const TrunkDims& d, const void* head_host, int64_t head_bytes, std::FILE* out, std::string* why);
void head_logits_free(HeadBuffers* h);

// The sparse QSA step of one layer for n_tok tokens whose q (rows [n_tok, heads*key_len], already normed and rotated), indexer q and raw indexer key were computed.
// It appends the raw indexer keys, scores, selects top_k, and runs the attention over the selected cells in windows of at most kQsaAttnMaxSlots rows (Conflict C3, option A).
struct QsaStepArgs {
    strata::kernels::QsaShapes shapes;
    strata::kernels::RopeScaling scaling;
    const float* q = nullptr;            // [n_tok, heads, head_dim]
    const float* q_idx = nullptr;        // [n_tok, idx_heads, idx_dim]
    const float* raw_idx = nullptr;      // [n_tok, idx_dim]
    const float* idx_gamma = nullptr;
    float eps = 0.0f;
    strata::kernels::QsaIndexerBuffers idx;   // tail, dead, pooled, block_pos
    int64_t p0 = 0, max_cells = 0, max_blocks = 0, cap = 0;   // first cell of the window, capacity of cells, of blocks, of selected cells
    int32_t pos_base = 0;                // position of token 0 (cell p0); qsa_layer_step gives the indexer the position of cell 0
    const int32_t* steps = nullptr;      // [n_tok] the block count of each token
    float* scores = nullptr;             // scratch
    int32_t* ids = nullptr;              // scratch [n_tok, top_k]
    float* attn_scratch = nullptr;       // qsa_decode_attn_scratch_floats(cap, shapes)
    strata::kernels::QsaAttnPools pools;
    float* attn = nullptr;               // out [n_tok, heads, value_dim]
    int n_tok = 0;
    uint8_t* idx_snap = nullptr;         // U-B3b-5: verify window: [n_tok, qsa_idx_snap_bytes(shapes)]: the indexer state (tail, dead, block count) after each token; null = one batch append, no snapshot
    bool prompt_attn = false;            // FIX-15 (opt-in Rule 8): try qsa_pattn_batch / qsa_prompt_attn_batch when non-verify (idx_snap == nullptr)
    bool dev_pos = false;                // L7b: the indexer append takes the cell positions from the device step records (steps[t * kStepCount + kStepPos]): no host position in a launch, so a captured graph replays at another position
};
void qsa_layer_step(const QsaStepArgs& a, void* stream);
// U-B3b-5: the bytes of one indexer snapshot (tail [idx_block - 1, idx_dim] f32, dead [idx_dim] f32, block_pos int32: the sizes of conversation_state.cpp:127-131) and the restore of snapshot j.
inline int64_t qsa_idx_snap_bytes(const strata::kernels::QsaShapes& s) { return (s.idx_block - 1) * s.idx_dim * (int64_t) sizeof(float) + s.idx_dim * (int64_t) sizeof(float) + (int64_t) sizeof(int32_t); }
void qsa_idx_restore(const strata::kernels::QsaIndexerBuffers& idx, const strata::kernels::QsaShapes& s, const uint8_t* snap, int j, void* stream);

// The GDN step of one layer: conv + L2 (chunks of at most kVerifyMaxT tokens, Conflict C4), alpha / beta gates, then the recurrence token by token (the state advances in place).
struct GdnStepArgs {
    int n_tok = 0, channels = 0, qk_heads = 0, v_heads = 0, n_embd = 0;
    float conv_eps = 0.0f, norm_eps = 0.0f;
    float* conv_hist = nullptr;          // [channels, 3]
    const float* qkv = nullptr;          // [n_tok, channels]
    const float* conv_w = nullptr;
    float* h = nullptr;                  // [n_tok, channels]
    const float* x = nullptr;            // [n_tok, n_embd] for the gates
    const uint16_t* w_alpha = nullptr;
    const uint16_t* w_beta = nullptr;
    const float* dt = nullptr;
    const float* ssm_a = nullptr;
    float* gate = nullptr;               // [n_tok, v_heads]
    float* beta = nullptr;               // [n_tok, v_heads]
    float* state = nullptr;              // [v_heads, S, S]
    const float* z = nullptr;            // [n_tok, v_heads * S]
    const float* gamma = nullptr;        // ssm norm
    float* y = nullptr;                  // out [n_tok, v_heads * S]
    int state_size = 0;
    int conv_kernel = 0;                 // m.ssm.conv_kernel: the conv kernels are compiled for one width (gdn_compiled_conv_kernel); another one exits 2
    const int32_t* n_keep_dev = nullptr;  // device int32 = n_tok; needed when n_tok > 1 (the conv history advances by gdn_conv_commit)
    bool verify = false;                 // U-B3b-5: a verify window: conv history and state are read, not written. h, gate and beta are then the KEEP buffers of the layer (the commit replays from them)
    float* keep_qkv = nullptr;           // verify: [n_tok, channels]: the conv input, kept for gdn_conv_commit
    bool prefill_fast = false;           // FIX-15 (opt-in Rule 8): use gdn_conv_ab_multi + chunked gdn_step_norm_multi instead of per-token fused_gdn_step_norm
    const int32_t* chunk_keep = nullptr; // optional device array [0..kVerifyMaxT] with chunk_keep[k] == k for chunked gdn_step_norm_multi (> kVerifyMaxT)
};
void gdn_layer_step(const GdnStepArgs& a, void* stream);

// U-B3b-5: the commit half of a verify window for one GDN layer: the conv history takes the first *n_keep_dev tokens of [history | keep_qkv]; the recurrence replays the first *n_keep_dev tokens from
// keep_h, keep_gate and keep_beta and writes the state (verify_kernels.hpp: gdn_conv_commit, gdn_step_norm_multi with n_keep set). z_scratch, y_scratch: [n_max, v_heads * state_size] scratch (no output is used).
struct GdnCommitArgs {
    int channels = 0, qk_heads = 0, v_heads = 0, state_size = 0, n_max = 0;
    float norm_eps = 0.0f;
    float* conv_hist = nullptr;
    float* state = nullptr;
    const float *keep_qkv = nullptr, *keep_h = nullptr, *keep_gate = nullptr, *keep_beta = nullptr;
    const float* z_scratch = nullptr;
    const float* gamma = nullptr;
    float* y_scratch = nullptr;
    const int32_t* n_keep_dev = nullptr;
};
void gdn_layer_commit(const GdnCommitArgs& a, void* stream);

// Qwen4TrunkState (item 2): the device buffers of TrunkPlan. One cudaMalloc each, zero filled (the GDN history and state start at zero). The GDN arrays hold
// n_gdn slices: the slice of GDN layer k is `base + k * bytes`. false: a cudaMalloc failed; every buffer made so far is freed and `why` names the buffer.
// Fix turn 2: the PLE arrays hold n_ple slices in the same way (ple_hist + k * ple_hist_b, ple_snap + k * ple_snap_b for PLE layer k); the postops scratch is shared.
struct TrunkBuffers {
    float *hc_stream = nullptr, *hc_xn = nullptr, *hc_lo = nullptr, *hc_inject = nullptr, *hc_mixed = nullptr, *gdn_h = nullptr, *qsa_q = nullptr;
    float *gdn_state = nullptr;   // [state | conv_hist] of each GDN layer, packed (the conv history has no buffer of its own)
    float *ple_qn = nullptr, *ple_gated = nullptr, *ple_gate = nullptr, *ple_hist = nullptr, *ple_snap = nullptr;
    TrunkPlan plan;
    TrunkAllocPlan alloc;
};
bool trunk_state_alloc(const TrunkDims& d, TrunkBuffers* out, std::string* why);
void trunk_state_free(TrunkBuffers* b);

}  // namespace qwen4
#endif
