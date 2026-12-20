// qwen4_sched_batch.hpp - the rows of ONE trunk pass of the Qwen4 family. ASD-STE100. Host header, C++17, no CUDA type.
// Unit U-B3b-6 wrote this file with a scheduler, an admit rule and an HTTP server. Unit Q-REMOVE removed those bodies: the core owns them (core/one_sched.hpp, one_admit.hpp,
// one_serve.hpp). What stays is the family's own math of one pass (the list of desk/qwen4/plan/reviews/E4-Q-STEP-r0.md section 8):
//   Seg, BatchPlan   the plan of one pass: CardOps::step (qwen4_family_step.hpp) makes it from the rows of the core batch.
//   ple_prev_rows    the PLE predecessors of the rows of one segment.
//   BatchOps         a TrunkOps that gives the hook bodies (qwen4_hooks.hpp) the M_total rows as ONE step. The ops that work on rows (matmul, router, MoE, hyper-connection) get all
//                    rows at once. The ops that hold per-slot state (norm_rope with the positions, kv_append, qsa_attention, gdn_step, ple_postops, window_commit) run for each
//                    slot segment on its rows, after the slot state of that slot is bound.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "qwen4_hooks.hpp"

namespace qwen4 {

// The rows of one slot in the batch.
struct Seg {
    int slot = 0;
    int row0 = 0;             // the first row of the slot in the batch
    int rows = 0;
    int depth = 0;            // a verify window: rows - 1
    bool verify = false;      // a verify window: the GDN and indexer state of the slot is written by the commit, not by the step
    int64_t pos0 = 0, p0 = 0;
};
struct BatchPlan {
    std::vector<Seg> segs;
    int m_total = 0;          // sum (1 + depth_s) of the decode slots plus the prompt rows
    std::vector<int> row_slot;            // [m_total]
    std::vector<int64_t> row_pos;         // [m_total]
};

// The PLE predecessors of the rows of one segment (oldest first, -1 where there is none): row k at position pos0 + k has the n_prev tokens at pos0 + k - n_prev .. pos0 + k - 1.
// seq_before: the n_before = pos0 tokens of the slot before the window; rows_tok: the tokens of the window. out: [rows, n_prev].
inline void ple_prev_rows(const int32_t* seq_before, int64_t n_before, const int32_t* rows_tok, int rows, int n_prev, int32_t* out) {
    for (int k = 0; k < rows; ++k)
        for (int i = 0; i < n_prev; ++i) {
            const int64_t j = (int64_t) k - n_prev + i;   // relative to pos0
            int32_t v = -1;
            if (j >= 0) v = rows_tok[j];
            else if (n_before + j >= 0 && seq_before != nullptr) v = seq_before[n_before + j];
            out[(int64_t) k * n_prev + i] = v;
        }
}

// ============================================================ the batch ops =============================================================================================
// A TrunkOps for the hook bodies of the M_total rows of a BatchPlan. The hooks are made on this object; hooks.begin_step(M_total, 0, 0) starts the step.
// bind(slot): the device state of the slot becomes the current one (CudaTrunkOps::bind_slot_state). The state of a verify segment (the GDN keep buffers, the indexer snapshots, the PLE snapshots)
// is part of the slot state, so that the commit of one slot does not meet the window of another (a precondition of the card code: one state set for each slot).
class BatchOps : public TrunkOps {
public:
    using BindFn = std::function<bool(int slot, std::string* why)>;
    BatchOps(TrunkOps& inner, const TrunkDims& d, BindFn bind) : in_(inner), d_(d), bind_(std::move(bind)) {}
    void set_plan(const BatchPlan* p) { plan_ = p; cur_ = -1; bound_ = -1; }
    bool ok() const { return why_.empty(); }
    const std::string& why() const { return why_; }
    void clear_fault() { why_.clear(); }
    long long seg_calls() const { return seg_calls_; }       // calls of a per-slot op (a launch for each segment)
    long long row_calls() const { return row_calls_; }       // calls of a row op (one for all rows)
    long long binds() const { return binds_; }

    // After the verify pass: slot `slot` keeps the first n_keep rows of its window (TrunkOps::window_commit on its state).
    bool commit_slot(int slot, int n_keep, std::string* why) {
        if (plan_ == nullptr) return fail_to(why, "commit_slot: no plan");
        int idx = -1;
        for (size_t i = 0; i < plan_->segs.size(); ++i) if (plan_->segs[i].slot == slot) idx = (int) i;
        if (idx < 0) return fail_to(why, "commit_slot: slot " + std::to_string(slot) + " is not in the batch");
        const Seg& s = plan_->segs[(size_t) idx];
        if (!s.verify) return fail_to(why, "commit_slot: slot " + std::to_string(slot) + " ran a plain step (no verify window)");
        if (n_keep < 1 || n_keep > s.rows) return fail_to(why, "commit_slot: n_keep " + std::to_string(n_keep) + " is not in 1 .. " + std::to_string(s.rows));
        if (!enter(idx, true, why)) return false;
        in_.window_commit(n_keep);
        ++seg_calls_;
        return true;
    }

    void begin_step(int n_tok, int32_t pos_base, int64_t p0) override {
        (void) pos_base; (void) p0;
        if (plan_ == nullptr) { note("begin_step: no plan"); return; }
        if (n_tok != plan_->m_total) { note("begin_step: n_tok " + std::to_string(n_tok) + " is not M_total " + std::to_string(plan_->m_total)); return; }
        cur_ = -1; bound_ = -1; segs_bound_ = false;
        if (!plan_->segs.empty()) {
            segs_.resize(plan_->segs.size());
            for (size_t i = 0; i < plan_->segs.size(); ++i) {
                const Seg& s = plan_->segs[i];
                segs_[i] = BatchSeg{s.row0, s.rows, (int32_t) s.pos0, s.p0, s.verify};
            }
            in_.begin_batch(n_tok, segs_.data(), (int) segs_.size());
        }
    }
    // ---- the row ops: all rows at once ----
    void matmul(const Wt& w, const float* x, float* y, int n_tok) override { ++row_calls_; in_.matmul(w, x, y, n_tok); }
    void copy_rows(float* dst, int64_t ld_dst, const float* src, int64_t ld_src, int rows, int cols) override { ++row_calls_; in_.copy_rows(dst, ld_dst, src, ld_src, rows, cols); }
    void gate_mul(float* y, int64_t ldy, const float* g, int64_t ldg, int rows, int cols) override { ++row_calls_; in_.gate_mul(y, ldy, g, ldg, rows, cols); }
    void hc_read(const HcArgs& a) override { ++row_calls_; in_.hc_read(a); }
    void hc_write(float* R, const float* bo, const float* inj, int n_tok, int hidden, int hc) override { ++row_calls_; in_.hc_write(R, bo, inj, n_tok, hidden, hc); }
    void router_topk(const float* logits, int32_t* ids, float* w, int n_tok) override { ++row_calls_; in_.router_topk(logits, ids, w, n_tok); }
    void swiglu(const float* g, const float* u, float* out, int64_t n) override { ++row_calls_; in_.swiglu(g, u, out, n); }
    void row_sigmoid_scale(float* y, int cols, const float* s, int rows) override { ++row_calls_; in_.row_sigmoid_scale(y, cols, s, rows); }
    void moe_combine(const float* parts, const float* w, const float* shared, float* out, int n_tok) override { ++row_calls_; in_.moe_combine(parts, w, shared, out, n_tok); }
    void ple_gather(const int32_t* tokens, const int32_t* prev, int n_tok, int n_prev, float* emb) override { ++row_calls_; in_.ple_gather(tokens, prev, n_tok, n_prev, emb); }
    // ---- the per-slot ops: one call for each segment, on its rows ----
    void norm_rope(const float* x, int in_stride, const Wt& gamma, float* out, int n_tok, int rows_per_tok, int head_dim) override {
        if (!check_rows(n_tok, "norm_rope")) return;
        for (size_t i = 0; i < plan_->segs.size(); ++i) {
            const Seg& s = plan_->segs[i];
            if (!enter((int) i, false, nullptr)) return;
            in_.norm_rope(x + (int64_t) s.row0 * rows_per_tok * in_stride, in_stride, gamma, out + (int64_t) s.row0 * rows_per_tok * head_dim, s.rows, rows_per_tok, head_dim);
            ++seg_calls_;
        }
    }
    void kv_append(int qsa_idx, const float* k, const float* v, int n_tok, int32_t pos_base) override {
        (void) pos_base;
        if (!check_rows(n_tok, "kv_append")) return;
        const int64_t K = d_.attn_kv_heads * d_.attn_key_len, V = d_.attn_kv_heads * d_.attn_value_len;
        for (size_t i = 0; i < plan_->segs.size(); ++i) {
            const Seg& s = plan_->segs[i];
            if (!enter((int) i, true, nullptr)) return;
            in_.kv_append(qsa_idx, k + (int64_t) s.row0 * K, v + (int64_t) s.row0 * V, s.rows, (int32_t) s.pos0);
            ++seg_calls_;
        }
    }
    void qsa_attention(int qsa_idx, const QsaIo& io) override {
        if (!check_rows(io.n_tok, "qsa_attention")) return;
        if (plan_->segs.size() >= 2 && in_.can_batch_slots()) {
            if (!ensure_segs_bound()) return;
            if (in_.qsa_attention_slots(qsa_idx, io, segs_.data(), (int) segs_.size())) {
                ++row_calls_;
                return;
            }
        }
        const int64_t Q = d_.attn_heads * d_.attn_key_len, A = d_.attn_heads * d_.attn_value_len, QI = d_.idx_heads * d_.idx_key_len;
        for (size_t i = 0; i < plan_->segs.size(); ++i) {
            const Seg& s = plan_->segs[i];
            if (!enter((int) i, true, nullptr)) return;
            QsaIo x = io;
            x.q = io.q + (int64_t) s.row0 * Q; x.q_idx = io.q_idx + (int64_t) s.row0 * QI; x.raw_idx = io.raw_idx + (int64_t) s.row0 * d_.idx_key_len;
            x.attn = io.attn + (int64_t) s.row0 * A; x.n_tok = s.rows; x.pos_base = (int32_t) s.pos0; x.p0 = s.p0;
            in_.qsa_attention(qsa_idx, x);
            ++seg_calls_;
        }
    }
    void gdn_step(int gdn_idx, const GdnIo& io) override {
        if (!check_rows(io.n_tok, "gdn_step")) return;
        if (plan_->segs.size() >= 2 && in_.can_batch_slots()) {
            if (!ensure_segs_bound()) return;
            if (in_.gdn_step_slots(gdn_idx, io, segs_.data(), (int) segs_.size())) {
                ++row_calls_;
                return;
            }
        }
        const int64_t C = d_.ssm_conv_channels(), I = d_.ssm_inner;
        for (size_t i = 0; i < plan_->segs.size(); ++i) {
            const Seg& s = plan_->segs[i];
            if (!enter((int) i, true, nullptr)) return;
            GdnIo x = io;
            x.qkv = io.qkv + (int64_t) s.row0 * C; x.x = io.x + (int64_t) s.row0 * d_.hidden; x.z = io.z + (int64_t) s.row0 * I; x.y = io.y + (int64_t) s.row0 * I;
            x.n_tok = s.rows; x.verify = s.verify;   // the step of the segment decides: a plain segment advances its state in place
            in_.gdn_step(gdn_idx, x);
            ++seg_calls_;
        }
    }
    void ple_postops(int ple_idx, const PleIo& io) override {
        if (!check_rows(io.n_tok, "ple_postops")) return;
        for (size_t i = 0; i < plan_->segs.size(); ++i) {
            const Seg& s = plan_->segs[i];
            if (!enter((int) i, true, nullptr)) return;
            PleIo x = io;
            x.key = io.key + (int64_t) s.row0 * d_.hc_dim(); x.value = io.value + (int64_t) s.row0 * d_.hidden; x.hidden = io.hidden + (int64_t) s.row0 * d_.hc_dim(); x.n_tok = s.rows;
            in_.ple_postops(ple_idx, x);
            ++seg_calls_;
        }
    }
    // The commit goes through commit_slot (each slot has its own n_keep). A call here is a mistake of the caller.
    void window_commit(int n_keep) override { (void) n_keep; note("window_commit: use commit_slot (each slot has its own n_keep)"); }
    void set_window_verify(bool v) override { (void) v; }   // the verify flag is the flag of each segment

private:
    void note(const std::string& s) { if (why_.empty()) why_ = s; }
    static bool fail_to(std::string* why, const std::string& s) { if (why != nullptr) *why = s; return false; }
    bool check_rows(int n_tok, const char* op) {
        if (plan_ == nullptr) { note(std::string(op) + ": no plan"); return false; }
        if (n_tok != plan_->m_total) { note(std::string(op) + ": n_tok " + std::to_string(n_tok) + " is not M_total " + std::to_string(plan_->m_total)); return false; }
        return true;
    }
    // The segment becomes the current one: its slot state is bound (need_slot) and its window is the window of the inner ops.
    bool enter(int idx, bool need_slot, std::string* why) {
        const Seg& s = plan_->segs[(size_t) idx];
        bool rebound = false;
        if (need_slot && bound_ != s.slot) {
            std::string w;
            if (!bind_(s.slot, &w)) { note("bind of slot " + std::to_string(s.slot) + ": " + w); if (why != nullptr) *why = why_; return false; }
            bound_ = s.slot; ++binds_; rebound = true;
        }
        if (cur_ != idx || (rebound && plan_->segs.size() >= 2)) { in_.stage_tag(idx); cur_ = idx; }
        in_.set_window_verify(s.verify);
        return true;
    }
    bool ensure_segs_bound() {
        if (segs_bound_) return true;
        for (size_t i = 0; i < plan_->segs.size(); ++i) {
            const Seg& s = plan_->segs[i];
            if (bound_ != s.slot) {
                std::string w;
                if (!bind_(s.slot, &w)) { note("bind of slot " + std::to_string(s.slot) + ": " + w); return false; }
                bound_ = s.slot; ++binds_;
            }
            in_.bind_batch_seg((int) i);
        }
        segs_bound_ = true;
        return true;
    }
    TrunkOps& in_;
    const TrunkDims d_;
    BindFn bind_;
    const BatchPlan* plan_ = nullptr;
    int cur_ = -1, bound_ = -1;
    bool segs_bound_ = false;
    std::vector<BatchSeg> segs_;
    std::string why_;
    long long seg_calls_ = 0, row_calls_ = 0, binds_ = 0;
};

}  // namespace qwen4
