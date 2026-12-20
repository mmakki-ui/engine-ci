// qwen4_mtp.cuh - U-B3b-5 (step B3b, DESIGN-QWEN4.md lines 404-438: the MTP block blk.<n_trunk>). ASD-STE100. C++17. The first part is a HOST header (no CUDA type). The part inside
// #ifdef QWEN4_MTP_DEVICE declares the CUDA entry points of qwen4_mtp.cu.
// What is here:
//   (1) the MTP block as a layer: the tensor binding of blk.<n_trunk> (bind_mtp) and the block dims (mtp_block_dims). The MTP block is ONE QSA layer + MoE layer with the SEPARATE tensors attn_q, attn_k, attn_v
//       and six nextn.* tensors. Its dataflow runs on the hook bodies of the trunk (Qwen4Hooks: QsaW::wq / wk / wv).
//   (2) MtpRunner: the order of one MTP row set (embed, norms, nextn.eh_proj on each stream, the block, the head mixer, lm_head, greedy token) on TrunkOps and MtpPrims. Desk-tested with recording objects.
// Unit Q-REMOVE removed the depth rule and the drafter port of this file: the core holds them (opt/one_chain.hpp; the family gives the 3 chain calls, qwen4_family.hpp) and the core table holds the KV.
// UNVERIFIED (named in the report): (a) the exact graph of the nextn tensors. The tensor shapes of the old-MTP load log (enorm 2048, hnorm 8192 = hc.count x hidden, eh_proj 2 x hidden -> hidden, hc_head_*
// as the HC mixer) fit ONE reading: for each hyper-connection stream c, x_c = eh_proj([enorm(embed(tok)) | hnorm_c(h_c)]) with a per-stream RMSNorm; the block runs on the streams; the head is the HC mixer
// (nextn.hc_head_*), the output RMSNorm of the trunk (output_norm.weight) and the shared lm_head. A reference run against llama.cpp (the draft logits of one step) is owed (CARD/BOX OWED).
// (b) the tensor names: they come from the load log of the old MTP (the same 30 tensors). A wrong name or shape gives [one-fault] QWEN4_BIND naming the tensor.
// No model or PC number: every size is TrunkDims (m.*); the depth and cost rows are read by the core chain.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "qwen4_hooks.hpp"
#include "qwen4_layer_bind.hpp"
#include "qwen4_one_hub.hpp"
#include "qwen4_trunk.cuh"

namespace qwen4 {

// ===================================================================== (1) the MTP block ======================================================================
// The dims of the MTP block as a layer of the hook bodies: layer number n_trunk (one more than the trunk), at most rows_cap rows in a step (M_max of the block is the MTP row cap, not the trunk's).
inline TrunkDims mtp_block_dims(const TrunkDims& d, int64_t rows_cap) {
    TrunkDims m = d;
    m.n_trunk = d.n_trunk + 1;
    m.m_forest_cap = rows_cap;
    return m;
}
inline bool mtp_dims_ok(const TrunkDims& d, std::string* why) {
    if (d.drafter_layers != 1) {
        if (why) *why = "m.drafter.layers is " + std::to_string((long long) d.drafter_layers) + ", the mtp-q4 port serves one MTP block (m.drafter.layers = 1)";
        return false;
    }
    if (d.attn_value_len != d.attn_key_len) {
        if (why) *why = "m.attn.value_length != m.attn.key_length: the QSA attention kernel has one head width";
        return false;
    }
    return true;
}

struct MtpHeadW { Wt eh_proj, enorm, hnorm, hc_head_norm, hc_head_down, hc_head_up; };
struct MtpW { LayerW layer; MtpHeadW h; };

// Binds the tensors of blk.<n_trunk>. Names: the load log of the old MTP (desk/qwen4/bench-logs/traces/Q4-BENCH-LL-IQ2-20261206-134240/Q4-BENCH-LL-IQ2.01.A.off.step0.log:8-37, the same 30 tensors).
// The shapes come from the dims. false: `why` names the tensor and the fault.
inline bool bind_mtp(const Qwen4Loader& L, const TrunkDims& d, const Resolver& res, const TypeOk& tok, MtpW* out, std::string* why) {
    if (!mtp_dims_ok(d, why)) return false;
    *out = MtpW();
    bind_detail::Binder b{L, res, tok, why, (int) d.n_trunk};
    LayerW& ly = out->layer;
    ly.qsa = true;
    const int64_t Q = d.attn_heads * d.attn_key_len, K = d.attn_kv_heads * d.attn_key_len, V = d.attn_kv_heads * d.attn_value_len;
    QsaW& q = ly.q;
    if (!b.hc("hc_attn_", d, &ly.hc_attn) || !b.hc("hc_ffn_", d, &ly.hc_ffn)) return false;
    if (!b.get("attn_q.weight", d.hidden, 2 * Q, 0, &q.wq) || !b.get("attn_k.weight", d.hidden, K, 0, &q.wk) || !b.get("attn_v.weight", d.hidden, V, 0, &q.wv) ||
        !b.get("attn_q_norm.weight", d.attn_key_len, 1, 2, &q.q_norm) || !b.get("attn_k_norm.weight", d.attn_key_len, 1, 2, &q.k_norm) ||
        !b.get("attn_output.weight", d.attn_heads * d.attn_value_len, d.hidden, 0, &q.wo) || !b.get("indexer.q_proj.weight", d.hidden, d.idx_heads * d.idx_key_len, 0, &q.idx_q) ||
        !b.get("indexer.k_proj.weight", d.hidden, d.idx_key_len, 0, &q.idx_k) || !b.get("indexer.q_norm.weight", d.idx_key_len, 1, 2, &q.idx_q_norm) ||
        !b.get("indexer.k_norm.weight", d.idx_key_len, 1, 2, &q.idx_k_norm))
        return false;
    FfnW& f = ly.f;
    if (!b.get("ffn_gate_inp.weight", d.hidden, d.n_routed, 0, &f.router) || !b.get("ffn_gate_inp_shexp.weight", d.hidden, 1, 0, &f.sh_router) ||
        !b.get("ffn_gate_shexp.weight", d.hidden, d.ffn_shared, 0, &f.sh_gate) || !b.get("ffn_up_shexp.weight", d.hidden, d.ffn_shared, 0, &f.sh_up) ||
        !b.get("ffn_down_shexp.weight", d.ffn_shared, d.hidden, 0, &f.sh_down) || !b.experts(d, &f.exp))
        return false;
    MtpHeadW& h = out->h;
    return b.get("nextn.eh_proj.weight", 2 * d.hidden, d.hidden, 0, &h.eh_proj) && b.get("nextn.enorm.weight", d.hidden, 1, 2, &h.enorm) && b.get("nextn.hnorm.weight", d.hc_dim(), 1, 2, &h.hnorm) &&
           b.get("nextn.hc_head_norm.weight", d.hc_dim(), 1, 2, &h.hc_head_norm) && b.get("nextn.hc_head_down.weight", d.hc_dim(), d.hc_low_rank, 1, &h.hc_head_down) &&
           b.get("nextn.hc_head_up.weight", d.hc_low_rank, d.hc_dim(), 1, &h.hc_head_up);
}
// ===================================================================== (2) the MTP row set ====================================================================
// One row of an MTP step: the slot, the position of the row in the sequence, the input token and where the previous hidden stream comes from:
//   tap_row >= 0: row tap_row of the slot's tap window (the stream after the last trunk layer, one row for each token of the last verify window)
//   kTapChain:    the chain stream of the slot (the output of its last MTP row: the input of draft step d + 1)
//   kTapPrev:     the stream of the trunk row just before the tap window (kept when the window was committed)
//   kTapZero:     zeros (the very first position of a sequence has no previous hidden)
constexpr int kTapChain = -1, kTapPrev = -2, kTapZero = -3;
struct MtpRow { int slot = 0; int64_t pos = 0; int32_t tok = 0; int tap_row = 0; };
// The rows of ONE slot at consecutive positions (pos, pos + 1, ...): one segment of a batch.
struct MtpSeg { int slot = 0; std::vector<MtpRow> rows; bool need_tok = true; };   // need_tok = false: only the KV of the rows is wanted (a prefill chunk, the catch-up of a plain step): no head, no lm_head

// What HeadState (qwen4_family_mem.hpp) needs of the MTP block. The card implementation is MtpRunner (below) on CudaTrunkOps; a desk test gives a recording object.
class MtpEngine {
public:
    virtual ~MtpEngine() = default;
    // The tap window of the slot takes n rows (trunk stream rows, device pointer, hc.count x hidden values each): window rows 0 .. n - 1. last_n: how many rows of the window the slot keeps afterwards
    // is the caller's business (commit_taps).
    virtual bool store_taps(int slot, const float* taps, int n, std::string* why) = 0;
    // After a commit of n_keep tokens: row n_keep - 1 of the window becomes the "previous" stream (kTapPrev) of the next window.
    virtual bool keep_prev_tap(int slot, int row, std::string* why) = 0;
    // One MTP step for the segments of one batch (every slot at most one segment). Each segment writes the KV of its rows (positions) and gives the greedy token for the position AFTER its last row.
    // Segments of different slots form the [S_d, ...] batch of draft step d (the card code may run them one after the other: the per-slot KV state is bound for each).
    virtual bool run_batch(const std::vector<MtpSeg>& segs, std::vector<int32_t>* next_tok, std::string* why) = 0;
};

// The card primitives that TrunkOps does not have (qwen4_mtp.cu implements them on qwen4_hc.cu and iq_embed_rows).
class MtpPrims {
public:
    virtual ~MtpPrims() = default;
    virtual bool bind_slot(int slot, std::string* why) = 0;                                       // the device state (KV pages, GDN, PLE) of this slot becomes the current one
    virtual bool embed(const int32_t* tok, int n, float* emb, std::string* why) = 0;               // token_embd rows -> emb [n, hidden]
    virtual void rms_norm_streams(const float* x, const Wt& gamma, float* out, int n_rows, int streams, int width) = 0;   // qwen4::rms_norm_streams_f32 with m.rms_eps
    virtual void concat(const float* e, const float* hn, float* out, int n_rows, int streams, int hidden) = 0;           // qwen4::mtp_concat_f32
    virtual void argmax(const float* logits, int n_rows, int cols, int32_t* out_host) = 0;         // qwen4::argmax_rows_f32, the result copied to the host
};

struct MtpBufs {
    float *emb = nullptr, *emb_n = nullptr;     // [rows_cap, hidden]
    float *hprev = nullptr, *hprev_n = nullptr; // [rows_cap, hc_dim]
    float* cat = nullptr;                       // [rows_cap * hc.count, 2 * hidden]
    float* mixed_n = nullptr;                   // [1, hidden]
    float* logits = nullptr;                    // [1, vocab]
    float* tap_win = nullptr;                   // [max_slots, win_cap, hc_dim]
    float* chain = nullptr;                     // [max_slots, hc_dim]
    float* prev = nullptr;                      // [max_slots, hc_dim]
    float* zero = nullptr;                      // [hc_dim] zeros
};

// The order of one MTP segment (the dataflow of the unverified graph, see the head of this file). Everything goes through TrunkOps / MtpPrims: the desk test records the order and the strides.
class MtpRunner : public MtpEngine {
public:
    // d: the trunk dims. rows_cap: most rows of one segment (<= win_cap). layers: n_trunk + 1 entries, the last one is the MTP block (layers[n_trunk] = w.layer). hc: the stream buffers of the block.
    MtpRunner(const TrunkDims& d, int rows_cap, int max_slots, int win_cap, TrunkOps& ops, MoeRunner& moe, MtpPrims& prims, const MtpW& w, const Wt& out_norm, const Wt& lm_head,
              const MtpBufs& b, const HookScratch& s, const HcBufs& hc)
        : d_(d), dm_(mtp_block_dims(d, rows_cap)), rows_cap_(rows_cap), slots_(max_slots), win_(win_cap), ops_(ops), prims_(prims), w_(w), out_norm_(out_norm), lm_head_(lm_head), b_(b), hc_(hc),
          layers_((size_t) d.n_trunk + 1), hooks_(dm_, ops, moe, layers_, s, hc) {
        layers_[(size_t) d.n_trunk] = w.layer;
    }
    bool store_taps(int slot, const float* taps, int n, std::string* why) override {
        if (!slot_ok(slot, why)) return false;
        if (n < 1 || n > win_) return fail(why, "store_taps: " + std::to_string(n) + " rows, the tap window holds 1 .. " + std::to_string(win_));
        ops_.copy_rows(b_.tap_win + (int64_t) slot * win_ * d_.hc_dim(), d_.hc_dim(), taps, d_.hc_dim(), n, (int) d_.hc_dim());
        return true;
    }
    bool keep_prev_tap(int slot, int row, std::string* why) override {
        if (!slot_ok(slot, why)) return false;
        if (row < 0 || row >= win_) return fail(why, "keep_prev_tap: row " + std::to_string(row) + " is not in the tap window");
        ops_.copy_rows(b_.prev + (int64_t) slot * d_.hc_dim(), d_.hc_dim(), b_.tap_win + ((int64_t) slot * win_ + row) * d_.hc_dim(), d_.hc_dim(), 1, (int) d_.hc_dim());
        return true;
    }
    bool run_batch(const std::vector<MtpSeg>& segs, std::vector<int32_t>* next_tok, std::string* why) override {
        next_tok->assign(segs.size(), -1);
        for (size_t i = 0; i < segs.size(); ++i) {
            int32_t t = -1;
            if (!run_segment(segs[i], &t, why)) return false;
            (*next_tok)[i] = t;
        }
        return true;
    }

private:
    bool fail(std::string* why, const std::string& s) { if (why) *why = s; return false; }
    bool slot_ok(int slot, std::string* why) { return slot >= 0 && slot < slots_ ? true : fail(why, "slot " + std::to_string(slot) + " is not in 0 .. max_slots - 1"); }
    const float* tap_src(const MtpRow& r) const {
        const int64_t H = d_.hc_dim();
        if (r.tap_row >= 0) return b_.tap_win + ((int64_t) r.slot * win_ + r.tap_row) * H;
        if (r.tap_row == kTapChain) return b_.chain + (int64_t) r.slot * H;
        if (r.tap_row == kTapPrev) return b_.prev + (int64_t) r.slot * H;
        return b_.zero;
    }
    bool run_segment(const MtpSeg& sg, int32_t* tok_out, std::string* why) {
        const int n = (int) sg.rows.size();
        const int64_t H = d_.hc_dim(), E = d_.hidden;
        if (!slot_ok(sg.slot, why)) return false;
        if (n < 1 || n > rows_cap_) return fail(why, "an MTP segment of " + std::to_string(n) + " rows (1 .. " + std::to_string(rows_cap_) + ")");
        std::vector<int32_t> tok((size_t) n);
        for (int i = 0; i < n; ++i) {
            const MtpRow& r = sg.rows[(size_t) i];
            if (r.slot != sg.slot || r.pos != sg.rows[0].pos + i) return fail(why, "the rows of an MTP segment are one slot at consecutive positions");
            if (r.tap_row >= win_) return fail(why, "tap row " + std::to_string(r.tap_row) + " is not in the tap window");
            tok[(size_t) i] = r.tok;
        }
        if (!prims_.bind_slot(sg.slot, why)) return false;
        // 1. e = enorm(embed(tok))
        if (!prims_.embed(tok.data(), n, b_.emb, why)) return false;
        prims_.rms_norm_streams(b_.emb, w_.h.enorm, b_.emb_n, n, 1, (int) E);
        // 2. the previous stream of each row, normed for each stream with its own weights (hnorm)
        for (int i = 0; i < n; ++i) ops_.copy_rows(b_.hprev + (int64_t) i * H, H, tap_src(sg.rows[(size_t) i]), H, 1, (int) H);
        prims_.rms_norm_streams(b_.hprev, w_.h.hnorm, b_.hprev_n, n, (int) d_.hc_count, (int) E);
        // 3. x_c = eh_proj . [e | hn_c] for each stream c: the new stream R of the n rows (row-major [n, hc, hidden] = [n * hc, hidden])
        prims_.concat(b_.emb_n, b_.hprev_n, b_.cat, n, (int) d_.hc_count, (int) E);
        ops_.matmul(w_.h.eh_proj, b_.cat, hc_.R, n * (int) d_.hc_count);
        // 4. the block: QSA layer then MoE layer (the hook bodies); the KV of the rows is written at their positions
        const int64_t pos0 = sg.rows[0].pos;
        // The MTP segment is an ordinary step, never a verify window. The ops object is the SAME object that the trunk ran through (qwen4_family_step.cu: the batch ops and this runner both hold
        // *ops_), and the trunk batch ops set its verify flag for each trunk segment (qwen4_sched_batch.hpp enter). The MTP block has no indexer snapshot buffer (qwen4_family_step.cu bind_slot),
        // so a flag that the last trunk verify step left on makes qsa_attention fault (qwen4_trunk_ops.cu). The owner of a step sets the flag for it: the trunk batch ops set it before each of its
        // ops, so the next trunk step needs no restore.
        hooks_.set_verify(false);
        hooks_.begin_step(n, (int32_t) pos0, pos0);
        if (!hooks_.attn_block(d_.n_trunk, true, n) || !hooks_.ffn_block(d_.n_trunk, n)) return fail(why, "MTP block: " + hooks_.why());
        // 5. the chain stream of the slot: the output stream of the LAST row (the next draft step takes it as its previous stream)
        float* last = hc_.R + (int64_t) (n - 1) * H;
        ops_.copy_rows(b_.chain + (int64_t) sg.slot * H, H, last, H, 1, (int) H);
        // 6. the head for the last row only: the HC mixer (nextn.hc_head_*), the output RMSNorm, lm_head, the greedy token. A segment that only fills the KV skips it.
        if (!sg.need_tok) { *tok_out = -1; return true; }
        HcArgs a;
        a.n_tok = 1; a.hidden = (int) E; a.hc = (int) d_.hc_count; a.low_rank = (int) d_.hc_low_rank; a.eps = (float) d_.rms_eps;
        a.R = last; a.w_norm = static_cast<const float*>(w_.h.hc_head_norm.p); a.w_down = static_cast<const uint16_t*>(w_.h.hc_head_down.p); a.w_up = static_cast<const uint16_t*>(w_.h.hc_head_up.p);
        a.w_inject = nullptr; a.xn = hc_.xn; a.lo = hc_.lo; a.mixed = hc_.mixed; a.inject = nullptr;
        ops_.hc_read(a);
        const float* head_x = hc_.mixed;   // no output_norm in the file (bind_out_norm): the mixer is the output norm, as for the trunk head
        if (out_norm_.ok()) { prims_.rms_norm_streams(hc_.mixed, out_norm_, b_.mixed_n, 1, 1, (int) E); head_x = b_.mixed_n; }
        ops_.matmul(lm_head_, head_x, b_.logits, 1);
        prims_.argmax(b_.logits, 1, (int) d_.vocab, tok_out);
        return true;
    }

    const TrunkDims d_, dm_;
    int rows_cap_, slots_, win_;
    TrunkOps& ops_;
    MtpPrims& prims_;
    MtpW w_;
    Wt out_norm_, lm_head_;
    MtpBufs b_;
    HcBufs hc_;
    std::vector<LayerW> layers_;
    Qwen4Hooks hooks_;
};

}  // namespace qwen4

#ifdef QWEN4_MTP_DEVICE
// ===================================================================== the CUDA entry points (qwen4_mtp.cu) ===================================================
#include "qwen4_trunk_ops.hpp"

namespace qwen4 {

// The MTP buffers (MtpBufs) and the verify keep buffers of the GDN layers (GdnLayerState::keep), allocated once, zero filled. false: a cudaMalloc failed (every buffer made is freed; `why` names it).
struct MtpDevice {
    MtpBufs bufs;
    float* gdn_keep = nullptr;        // n_gdn x TrunkPlan::gdn_keep_b
    int64_t bytes = 0;
};
bool mtp_state_alloc(const TrunkDims& d, int rows_cap, int max_slots, int win_cap, MtpDevice* out, std::string* why);
void mtp_state_free(MtpDevice* m);

// MtpPrims on the card: bind_slot (bind_slot_state of the CudaTrunkOps), embed (iq_embed_rows on token_embd), the three kernels of qwen4_hc.cu.
class CudaMtpPrims : public MtpPrims {
public:
    struct Init {
        CudaTrunkOps* ops = nullptr;
        const HeadTensor* embed = nullptr;       // token_embd.weight (mapped host bytes or device bytes)
        float eps = 0.0f;
        int64_t hidden = 0;
        int32_t* tok_dev = nullptr;              // [rows_cap] device scratch for the token ids
        void* stream = nullptr;
        std::function<bool(int slot, std::string* why)> bind;   // sets the per-slot state of ops (bind_slot_state) from the KvDevice and the GDN / PLE slices of the slot
    };
    explicit CudaMtpPrims(const Init& i) : in_(i) {}
    ~CudaMtpPrims() override;
    CudaMtpPrims(const CudaMtpPrims&) = delete;
    CudaMtpPrims& operator=(const CudaMtpPrims&) = delete;
    bool bind_slot(int slot, std::string* why) override;
    bool embed(const int32_t* tok, int n, float* emb, std::string* why) override;
    void rms_norm_streams(const float* x, const Wt& gamma, float* out, int n_rows, int streams, int width) override;
    void concat(const float* e, const float* hn, float* out, int n_rows, int streams, int hidden) override;
    void argmax(const float* logits, int n_rows, int cols, int32_t* out_host) override;
private:
    Init in_;
    int32_t* res_dev_ = nullptr;
};

}  // namespace qwen4
#endif
