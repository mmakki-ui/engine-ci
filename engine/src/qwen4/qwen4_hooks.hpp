// qwen4_hooks.hpp - U-B3b-4 fix turn 1 (review row 1; DESIGN-QWEN4.md lines 382 and 390). ASD-STE100. Host header, C++17, no CUDA type.
// The BODIES of the layer hooks of trunk_layer_loop (qwen4_trunk.cuh): attn_block and ffn_block of Qwen4Hooks. They hold the dataflow of one layer:
//   QSA layer:  hc_read -> one matmul of the merged attn_qkv_gate (per head [q | gate], then k, then v) -> split -> per-head RMSNorm + M-RoPE of q and k
//               -> indexer projections (k, q) and the norm + rope of the indexer q -> KV append -> sparse attention (indexer, top_k, attention: qsa_layer_step)
//               -> attention x sigmoid(gate) -> wo -> hc_write.
//   GDN layer:  hc_read -> one matmul of the merged attn_qkv_gate (conv channels, then z) -> split -> GDN step (conv + L2, gates, recurrence: gdn_layer_step)
//               -> ssm_out -> hc_write.
//   FFN block:  hc_read -> router matmul -> top-k -> routed experts (MoeRunner: the movers of qwen4_moe_mover.hpp) -> shared expert (gate, up, swiglu, down)
//               x sigmoid(shared gate) -> combine -> hc_write.
//   PLE block (fix turn 2, DESIGN-QWEN4.md:388; only at a layer of m.ple.layers, BEFORE its attention block): ple_key . emb and ple_value . emb of the rows that stage_ple
//               gathered for the step -> PLE postops (U-B3b-3 native_ple_postops_batch_snap with NativePleGeom) on the stream R in place.
// The kernels are behind TrunkOps (qwen4_trunk_ops.cu implements it on the card; tests/one/qwen4_trunk_hooks_test.cpp implements it with a recording object).
// The order and the arguments of every call are tested on the desk. The arithmetic of the kernels on the card is NOT (card check q4-id-1, U-B3b-4 CARD/BOX OWED).
// No model or PC number: each size comes from TrunkDims (the facts m.*).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "qwen4_layer_bind.hpp"
#include "qwen4_trunk.cuh"

namespace qwen4 {

// The inputs of the sparse attention of one QSA layer for n_tok tokens (q, indexer q and raw indexer key already computed).
struct QsaIo {
    const float* q = nullptr;           // [n_tok, heads, head_dim] normed and rotated
    const float* q_idx = nullptr;       // [n_tok, idx_heads, idx_dim] normed and rotated
    const float* raw_idx = nullptr;     // [n_tok, idx_dim] raw (the indexer append norms and rotates it)
    const Wt* idx_gamma = nullptr;      // indexer.k_norm
    float* attn = nullptr;              // out [n_tok, heads, head_dim]
    int n_tok = 0;
    int32_t pos_base = 0;               // position of token 0
    int64_t p0 = 0;                     // first cell of the window
};
// The inputs of the GDN step of one layer.
struct GdnIo {
    const float* qkv = nullptr;         // [n_tok, conv channels]
    const float* x = nullptr;           // [n_tok, hidden] the layer input (for the alpha / beta gates)
    const float* z = nullptr;           // [n_tok, inner]
    const Wt *conv = nullptr, *dt = nullptr, *a = nullptr, *norm = nullptr, *alpha = nullptr, *beta = nullptr;
    float* y = nullptr;                 // out [n_tok, inner]
    int n_tok = 0;
    bool verify = false;                // U-B3b-5: a verify window: the conv history and the recurrent state are READ and not written; window_commit(n_keep) writes them for the kept tokens
};

// The inputs of the PLE postops of one PLE layer (fix turn 2, DESIGN-QWEN4.md:388). The postops of U-B3b-3 (native_ple_postops_batch_snap with NativePleGeom) on the card.
struct PleIo {
    float* key = nullptr;               // [n_tok, hc*hidden] the projected key (normed in place by the postops)
    const float* value = nullptr;       // [n_tok, hidden] the projected value
    float* hidden = nullptr;            // [n_tok, hc*hidden] the stream R: the postops write hidden + gated + silu(conv) in place
    const Wt *norm_key = nullptr, *norm_query = nullptr, *norm_conv = nullptr, *conv = nullptr;
    int n_tok = 0;
};

// Segment coordinates for a multi-slot trunk step (row slice, row count, token position base, KV cell base).
struct BatchSeg {
    int row0 = 0;
    int rows = 0;
    int32_t pos_base = 0;
    int64_t p0 = 0;
    bool verify = false;
};

// The device primitives. A method returns void: a device fault is fatal inside it ([one-fault], exit 2), as the kernels of qwen4_trunk.cu.
class TrunkOps {
public:
    virtual ~TrunkOps() = default;
    // Per step, before the layers: n_tok tokens at the positions pos_base .. pos_base + n_tok - 1, in the KV cells p0 .. p0 + n_tok - 1.
    virtual void begin_step(int n_tok, int32_t pos_base, int64_t p0) = 0;
    // y[t, o] = W[o] . x[t] for t < n_tok (x [n_tok, n_in], y [n_tok, n_out]); the weight type decides the kernel.
    virtual void matmul(const Wt& w, const float* x, float* y, int n_tok) = 0;
    // dst[r * ld_dst + c] = src[r * ld_src + c], r < rows, c < cols.
    virtual void copy_rows(float* dst, int64_t ld_dst, const float* src, int64_t ld_src, int rows, int cols) = 0;
    // Per-head RMSNorm with `gamma` (m.rms_eps) and M-RoPE, rows_per_tok rows of head_dim values for each of n_tok tokens; row r of the input is at x + r * in_stride; the position of
    // token t is pos_base + t. out may equal x when in_stride == head_dim.
    virtual void norm_rope(const float* x, int in_stride, const Wt& gamma, float* out, int n_tok, int rows_per_tok, int head_dim) = 0;
    // y[r * ldy + c] *= sigmoid(g[r * ldg + c])
    virtual void gate_mul(float* y, int64_t ldy, const float* g, int64_t ldg, int rows, int cols) = 0;
    virtual void hc_read(const HcArgs& a) = 0;
    virtual void hc_write(float* R, const float* bo, const float* inj, int n_tok, int hidden, int hc) = 0;
    // QSA layer number qsa_idx (0 .. n_qsa - 1): the cells of the window enter the KV cache.
    virtual void kv_append(int qsa_idx, const float* k, const float* v, int n_tok, int32_t pos_base) = 0;
    virtual void qsa_attention(int qsa_idx, const QsaIo& io) = 0;
    // GDN layer number gdn_idx (0 .. n_gdn - 1).
    virtual void gdn_step(int gdn_idx, const GdnIo& io) = 0;
    virtual void router_topk(const float* logits, int32_t* ids, float* w, int n_tok) = 0;
    virtual void swiglu(const float* g, const float* u, float* out, int64_t n) = 0;                      // out = silu(g) * u
    virtual void row_sigmoid_scale(float* y, int cols, const float* s, int rows) = 0;                    // y[r, :] *= sigmoid(s[r])
    virtual void moe_combine(const float* parts, const float* w, const float* shared, float* out, int n_tok) = 0;   // out = sum_j w[j] * parts[j] + shared
    // Fix turn 2, the PLE. ple_gather is a HOST step (the n-gram hash and the table read are host work, src/core/layer.cpp:1491-1499): it must run once a step
    // BEFORE a graph capture or replay. tokens [n_tok]; prev [n_tok, n_prev] the predecessors, oldest first (n_prev = m.ple.ngram_size - 1, ngram.hpp ngram_rows);
    // emb [n_tok, hidden] (device) is written with the gathered table rows.
    virtual void ple_gather(const int32_t* tokens, const int32_t* prev, int n_tok, int n_prev, float* emb) = 0;
    // PLE layer number ple_idx (0 .. n_ple - 1, the place in m.ple.layers): the postops on the stream; the history of the layer advances by n_tok and its snapshots are written.
    virtual void ple_postops(int ple_idx, const PleIo& io) = 0;
    // U-B3b-5 (DESIGN-QWEN4.md:422): after a verify window (GdnIo::verify = true in every GDN layer), acceptance is known: keep the first n_keep (>= 1) tokens of the window. A GDN layer replays
    // n_keep tokens from the inputs that the verify half kept and writes the conv history and the state; a PLE layer takes the history after token n_keep - 1 from its snapshots; a QSA layer
    // takes the indexer state (tail, dead, block count) after token n_keep - 1 from its snapshots. The default does nothing (a recording object in a host test).
    virtual void window_commit(int n_keep) { (void) n_keep; }
    // U-B3b-5: the steps that follow are verify windows (1) or ordinary steps (0). A QSA layer keeps its indexer state after each token only in a verify window. Default: nothing.
    virtual void set_window_verify(bool v) { (void) v; }
    // MS-CORE (NEON-MSQ-r0.md 2.2, GRAPH-REPLAY-r0.md 77-83): pre-upload per-segment position/step/n_keep tables once for the whole step, then switch active slice via stage_tag(seg_idx) without sync.
    virtual void begin_batch(int n_tok, const BatchSeg* segs, int n_segs) {
        if (n_segs > 0) begin_step(n_tok, segs[0].pos_base, segs[0].p0);
    }
    virtual void stage_tag(int seg_idx) { (void) seg_idx; }
    // Multi-slot batched fast paths for QSA and GDN across 2..8 segments; default false keeps per-segment loop fallback.
    virtual bool can_batch_slots() const { return false; }
    virtual void bind_batch_seg(int seg_idx) { (void) seg_idx; }
    virtual bool qsa_attention_slots(int qsa_idx, const QsaIo& io, const BatchSeg* segs, int n_segs) {
        (void) qsa_idx; (void) io; (void) segs; (void) n_segs;
        return false;
    }
    virtual bool gdn_step_slots(int gdn_idx, const GdnIo& io, const BatchSeg* segs, int n_segs) {
        (void) gdn_idx; (void) io; (void) segs; (void) n_segs;
        return false;
    }
};

// The routed experts of one layer (qwen4_moe_mover.hpp ExpertRunner). x [n_tok, hidden]; ids and w [n_tok, n_used] (device); parts [n_tok, n_used, hidden] (device) is written.
class MoeRunner {
public:
    virtual ~MoeRunner() = default;
    virtual bool run(int il, int n_tok, const float* x, const int32_t* ids, const float* w, float* parts, std::string* why) = 0;
};

// ---- the scratch of the hook bodies: ONE float array, carved by the dims ------------------------------------------------------------------------------
struct HookScratch {
    float *proj = nullptr, *qg = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *q_idx_raw = nullptr, *q_idx = nullptr, *raw_idx = nullptr, *attn = nullptr, *bo = nullptr;
    float *gdn_qkv = nullptr, *gdn_z = nullptr, *gdn_y = nullptr, *logits = nullptr, *weights = nullptr, *parts = nullptr;
    float *sh_g = nullptr, *sh_u = nullptr, *sh_h = nullptr, *sh_o = nullptr, *sh_gate = nullptr, *ffn_out = nullptr;
    float *ple_emb = nullptr, *ple_key = nullptr, *ple_val = nullptr;   // fix turn 2: [M, hidden], [M, hc*hidden], [M, hidden]; null when m.ple.layers is empty
    int32_t* ids = nullptr;
};
namespace hook_detail {
// The sizes (floats) of each buffer, in carve order; a null base gives the total only.
inline int64_t carve(const TrunkDims& d, float* base, HookScratch* s) {
    const int64_t M = d.batch_cap(), Q = d.attn_heads * d.attn_key_len, K = d.attn_kv_heads * d.attn_key_len, V = d.attn_kv_heads * d.attn_value_len;
    const int64_t qsa_rows = 2 * Q + K + V, gdn_rows = d.ssm_conv_channels() + d.ssm_inner;
    int64_t off = 0;
    // FIX-SW1-T3: align every slice to 4 floats (16 bytes) so odd M (e.g. m_max=9) keeps every buffer 8-byte (native_bf16.cu:417) and 16-byte (native_moe.cu:175) aligned.
    auto take = [&](float** dst, int64_t n) {
        off = (off + 3) & ~(int64_t) 3;
        if (base != nullptr && dst != nullptr) *dst = base + off;
        off += n;
    };
    take(s ? &s->proj : nullptr, M * (qsa_rows > gdn_rows ? qsa_rows : gdn_rows));
    take(s ? &s->qg : nullptr, M * 2 * Q); take(s ? &s->q : nullptr, M * Q); take(s ? &s->k : nullptr, M * K); take(s ? &s->v : nullptr, M * V);
    take(s ? &s->q_idx_raw : nullptr, M * d.idx_heads * d.idx_key_len); take(s ? &s->q_idx : nullptr, M * d.idx_heads * d.idx_key_len);
    take(s ? &s->raw_idx : nullptr, M * d.idx_key_len); take(s ? &s->attn : nullptr, M * Q); take(s ? &s->bo : nullptr, M * d.hidden);
    take(s ? &s->gdn_qkv : nullptr, M * d.ssm_conv_channels()); take(s ? &s->gdn_z : nullptr, M * d.ssm_inner); take(s ? &s->gdn_y : nullptr, M * d.ssm_inner);
    take(s ? &s->logits : nullptr, M * d.n_routed); take(s ? &s->weights : nullptr, M * d.n_used); take(s ? &s->parts : nullptr, M * d.n_used * d.hidden);
    take(s ? &s->sh_g : nullptr, M * d.ffn_shared); take(s ? &s->sh_u : nullptr, M * d.ffn_shared); take(s ? &s->sh_h : nullptr, M * d.ffn_shared);
    take(s ? &s->sh_o : nullptr, M * d.hidden); take(s ? &s->sh_gate : nullptr, M); take(s ? &s->ffn_out : nullptr, M * d.hidden);
    if (d.n_ple() > 0) { take(s ? &s->ple_emb : nullptr, M * d.hidden); take(s ? &s->ple_key : nullptr, M * d.hc_dim()); take(s ? &s->ple_val : nullptr, M * d.hidden); }
    float* ids = nullptr;
    take(&ids, M * d.n_used);   // int32 ids share the float array (4 bytes each)
    if (s != nullptr) s->ids = reinterpret_cast<int32_t*>(ids);
    return (off + 3) & ~(int64_t) 3;
}
}  // namespace hook_detail
inline int64_t hook_scratch_floats(const TrunkDims& d) { return hook_detail::carve(d, nullptr, nullptr); }
inline HookScratch hook_scratch_carve(const TrunkDims& d, float* base) { HookScratch s; hook_detail::carve(d, base, &s); return s; }

// The hyper-connection buffers (TrunkBuffers of qwen4_trunk.cuh): R is the stream [M_max, hc * hidden].
struct HcBufs { float *R = nullptr, *xn = nullptr, *lo = nullptr, *inject = nullptr, *mixed = nullptr; };

class Qwen4Hooks {
public:
    Qwen4Hooks(const TrunkDims& d, TrunkOps& ops, MoeRunner& moe, const std::vector<LayerW>& layers, const HookScratch& s, const HcBufs& hc)
        : d_(d), ops_(ops), moe_(moe), layers_(layers), s_(s), hc_(hc) {}

    // Before trunk_layer_loop: the window of n_tok tokens at pos_base; p0 is the first cell of the window in the KV cache.
    void begin_step(int n_tok, int32_t pos_base, int64_t p0) { pos_base_ = pos_base; p0_ = p0; step_n_ = n_tok; ple_staged_ = 0; ops_.begin_step(n_tok, pos_base, p0); }
    const std::string& why() const { return why_; }
    // U-B3b-5: 1 = the GDN layers of this step run as a verify window (the state is not written; ops.window_commit(n_keep) writes it). 0 (default) = the state advances in place.
    void set_verify(bool v) { verify_ = v; ops_.set_window_verify(v); }
    bool verify() const { return verify_; }

    // Fix turn 2 (DESIGN-QWEN4.md:388): after begin_step and before trunk_layer_loop (and before a graph capture or replay): the PLE rows of the n_tok tokens of the step.
    // tokens [n_tok], prev [n_tok, m.ple.ngram_size - 1] oldest first (TOKEN_NULL = -1 where there is none). A trunk without PLE layers does nothing here.
    bool stage_ple(const int32_t* tokens, const int32_t* prev, int n_tok) {
        if (n_tok != step_n_) return fail("stage_ple: n_tok " + std::to_string(n_tok) + " is not the n_tok of begin_step (" + std::to_string(step_n_) + ")");
        if (d_.n_ple() == 0) { ple_staged_ = n_tok; return true; }
        if (tokens == nullptr || (prev == nullptr && d_.ple_ngram > 1)) return fail("stage_ple: no tokens or no predecessors");
        ops_.ple_gather(tokens, prev, n_tok, (int) (d_.ple_ngram - 1), s_.ple_emb);
        ple_staged_ = n_tok;
        return true;
    }
    // The PLE block of a layer of m.ple.layers (trunk_layer_loop calls it before attn_block): key = ple_key . emb, value = ple_value . emb, then the postops update R in place.
    bool ple_block(int64_t il, int n_tok) {
        if (!check(il, n_tok)) return false;
        const int pi = ple_index(d_, il);
        const LayerW& L = layers_[(size_t) il];
        if (pi < 0 || !L.ple) return fail("layer " + std::to_string((long long) il) + " is not in m.ple.layers (or its PLE tensors are not bound)");
        if (ple_staged_ != n_tok) return fail("layer " + std::to_string((long long) il) + ": the PLE rows of this step were not staged (stage_ple after begin_step)");
        const PleW& p = L.p;
        ops_.matmul(p.key, s_.ple_emb, s_.ple_key, n_tok);
        ops_.matmul(p.value, s_.ple_emb, s_.ple_val, n_tok);
        PleIo io;
        io.key = s_.ple_key; io.value = s_.ple_val; io.hidden = hc_.R; io.n_tok = n_tok;
        io.norm_key = &p.norm_key; io.norm_query = &p.norm_query; io.norm_conv = &p.norm_conv; io.conv = &p.conv;
        ops_.ple_postops(pi, io);
        return true;
    }

    bool attn_block(int64_t il, bool is_qsa, int n_tok) {
        if (!check(il, n_tok)) return false;
        const LayerW& L = layers_[(size_t) il];
        if (L.qsa != is_qsa) return fail("layer " + std::to_string((long long) il) + ": the binding and the layer rule disagree on the layer kind");
        return is_qsa ? qsa_block(il, L, n_tok) : gdn_block(il, L, n_tok);
    }
    bool ffn_block(int64_t il, int n_tok) {
        if (!check(il, n_tok)) return false;
        const LayerW& L = layers_[(size_t) il];
        const FfnW& f = L.f;
        const int64_t H = d_.hidden;
        float* x = hc_.mixed;
        read(L.hc_ffn, n_tok);
        ops_.matmul(f.router, x, s_.logits, n_tok);
        ops_.router_topk(s_.logits, s_.ids, s_.weights, n_tok);
        if (!moe_.run((int) il, n_tok, x, s_.ids, s_.weights, s_.parts, &why_)) { why_ = "layer " + std::to_string((long long) il) + ": the routed experts: " + why_; return false; }
        ops_.matmul(f.sh_gate, x, s_.sh_g, n_tok);
        ops_.matmul(f.sh_up, x, s_.sh_u, n_tok);
        ops_.swiglu(s_.sh_g, s_.sh_u, s_.sh_h, (int64_t) n_tok * d_.ffn_shared);
        ops_.matmul(f.sh_down, s_.sh_h, s_.sh_o, n_tok);
        ops_.matmul(f.sh_router, x, s_.sh_gate, n_tok);
        ops_.row_sigmoid_scale(s_.sh_o, (int) H, s_.sh_gate, n_tok);
        ops_.moe_combine(s_.parts, s_.weights, s_.sh_o, s_.ffn_out, n_tok);
        ops_.hc_write(hc_.R, s_.ffn_out, hc_.inject, n_tok, (int) H, (int) d_.hc_count);
        return true;
    }

private:
    bool fail(const std::string& s) { why_ = s; return false; }
    bool check(int64_t il, int n_tok) {
        if (il < 0 || il >= (int64_t) layers_.size() || il >= d_.n_trunk) return fail("layer " + std::to_string((long long) il) + " is not bound");
        const int64_t cap = verify_ ? d_.m_forest_cap : d_.batch_cap();
        if (n_tok < 1 || n_tok > cap) {
            return fail("n_tok " + std::to_string(n_tok) + " is not in 1 .. " + (verify_ ? "m.reserve.m_forest_cap (" : "step batch cap (") + std::to_string((long long) cap) + ")");
        }
        return true;
    }
    // The HC read: R -> mixed (the sublayer input) and the injection.
    void read(const HcW& w, int n_tok) {
        HcArgs a;
        a.n_tok = n_tok; a.hidden = (int) d_.hidden; a.hc = (int) d_.hc_count; a.low_rank = (int) d_.hc_low_rank; a.eps = (float) d_.rms_eps;
        a.R = hc_.R; a.w_norm = static_cast<const float*>(w.norm.p); a.w_down = static_cast<const uint16_t*>(w.down.p); a.w_up = static_cast<const uint16_t*>(w.up.p);
        a.w_inject = static_cast<const uint16_t*>(w.inject.p); a.xn = hc_.xn; a.lo = hc_.lo; a.mixed = hc_.mixed; a.inject = hc_.inject;
        ops_.hc_read(a);
    }
    int qsa_index(int64_t il) const { int n = 0; for (int64_t i = 0; i < il; ++i) n += layer_is_qsa(d_, i) ? 1 : 0; return n; }
    int gdn_index(int64_t il) const { return (int) il - qsa_index(il); }

    bool qsa_block(int64_t il, const LayerW& L, int n_tok) {
        const QsaW& q = L.q;
        const int64_t kl = d_.attn_key_len, Q = d_.attn_heads * kl, K = d_.attn_kv_heads * kl, V = d_.attn_kv_heads * d_.attn_value_len;
        const int64_t PW = 2 * Q + K + V;   // the row of the merged projection
        const int qi = qsa_index(il);
        read(L.hc_attn, n_tok);
        const float* x = hc_.mixed;
        if (q.wq.ok()) {   // U-B3b-5: the MTP block has the separate tensors attn_q (per head [q | gate]), attn_k, attn_v: the same three row groups, three matmuls, no split copies
            ops_.matmul(q.wq, x, s_.qg, n_tok);
            ops_.matmul(q.wk, x, s_.k, n_tok);
            ops_.matmul(q.wv, x, s_.v, n_tok);
        } else {
            ops_.matmul(q.qkv_gate, x, s_.proj, n_tok);
            // the row of a token: per head [q (kl) | gate (kl)], then k (kv_heads x kl), then v
            ops_.copy_rows(s_.qg, 2 * Q, s_.proj, PW, n_tok, (int) (2 * Q));
            ops_.copy_rows(s_.k, K, s_.proj + 2 * Q, PW, n_tok, (int) K);
            ops_.copy_rows(s_.v, V, s_.proj + 2 * Q + K, PW, n_tok, (int) V);
        }
        ops_.norm_rope(s_.qg, (int) (2 * kl), q.q_norm, s_.q, n_tok, (int) d_.attn_heads, (int) kl);
        ops_.norm_rope(s_.k, (int) kl, q.k_norm, s_.k, n_tok, (int) d_.attn_kv_heads, (int) kl);
        // the indexer: raw key (normed and rotated by the append), query normed and rotated here
        ops_.matmul(q.idx_k, x, s_.raw_idx, n_tok);
        ops_.matmul(q.idx_q, x, s_.q_idx_raw, n_tok);
        ops_.norm_rope(s_.q_idx_raw, (int) d_.idx_key_len, q.idx_q_norm, s_.q_idx, n_tok, (int) d_.idx_heads, (int) d_.idx_key_len);
        ops_.kv_append(qi, s_.k, s_.v, n_tok, pos_base_);
        QsaIo io;
        io.q = s_.q; io.q_idx = s_.q_idx; io.raw_idx = s_.raw_idx; io.idx_gamma = &q.idx_k_norm; io.attn = s_.attn; io.n_tok = n_tok; io.pos_base = pos_base_; io.p0 = p0_;
        ops_.qsa_attention(qi, io);
        // attention x sigmoid(gate): the gate of head h is the second half of the row (h) of qg
        ops_.gate_mul(s_.attn, d_.attn_value_len, s_.qg + kl, 2 * kl, (int) (n_tok * d_.attn_heads), (int) d_.attn_value_len);
        ops_.matmul(q.wo, s_.attn, s_.bo, n_tok);
        ops_.hc_write(hc_.R, s_.bo, hc_.inject, n_tok, (int) d_.hidden, (int) d_.hc_count);
        return true;
    }
    bool gdn_block(int64_t il, const LayerW& L, int n_tok) {
        const GdnW& g = L.g;
        const int64_t C = d_.ssm_conv_channels(), I = d_.ssm_inner, PW = C + I;
        const int gi = gdn_index(il);
        read(L.hc_attn, n_tok);
        const float* x = hc_.mixed;
        ops_.matmul(g.qkv_gate, x, s_.proj, n_tok);
        ops_.copy_rows(s_.gdn_qkv, C, s_.proj, PW, n_tok, (int) C);        // qkv: the conv channels
        ops_.copy_rows(s_.gdn_z, I, s_.proj + C, PW, n_tok, (int) I);      // z: the output gate
        GdnIo io;
        io.qkv = s_.gdn_qkv; io.x = x; io.z = s_.gdn_z; io.conv = &g.conv; io.dt = &g.dt; io.a = &g.a; io.norm = &g.norm; io.alpha = &g.alpha; io.beta = &g.beta; io.y = s_.gdn_y; io.n_tok = n_tok; io.verify = verify_;
        ops_.gdn_step(gi, io);
        ops_.matmul(g.out, s_.gdn_y, s_.bo, n_tok);
        ops_.hc_write(hc_.R, s_.bo, hc_.inject, n_tok, (int) d_.hidden, (int) d_.hc_count);
        return true;
    }

    const TrunkDims& d_;
    TrunkOps& ops_;
    MoeRunner& moe_;
    const std::vector<LayerW>& layers_;
    HookScratch s_;
    HcBufs hc_;
    int32_t pos_base_ = 0;
    int64_t p0_ = 0;
    int step_n_ = 0;       // n_tok of begin_step
    int ple_staged_ = 0;   // n_tok of the last stage_ple of this step (0: not staged)
    bool verify_ = false;  // U-B3b-5: the GDN layers run as a verify window
    std::string why_;
};

}  // namespace qwen4
