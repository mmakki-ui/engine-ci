// qwen4_trunk_ops.hpp - U-B3b-4 fix turn 1 (review rows 1 and 2) and fix turn 2 (review r1 row 1: the PLE postops). ASD-STE100. Host header, C++17 (no CUDA type: every stream is a void*).
// The card side of the hook bodies: CudaTrunkOps implements TrunkOps (qwen4_hooks.hpp) on the existing kernels, CudaMoeBackend implements MoeBackend (qwen4_moe_mover.hpp) for the
// expert set (qwen4_family_exp.hpp). The code is in qwen4_trunk_ops.cu (NOT compiled by nvcc on the desk: g++ -fsyntax-only against the real headers, tests/one/b3b4cuda/run_syntax.sh).
// The per-layer device STATE is owned by the caller and handed in here: the KV pool of a QSA layer (QsaLayerState: pools, page table, the indexer buffers, the selection scratch;
// the KV pages are the range of the core: KvCard, qwen4_family_mem.hpp) and the GDN conv history and recurrent state (GdnLayerState: slices of TrunkBuffers, qwen4_trunk.cuh).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "qwen4_hooks.hpp"
#include "qwen4_layer_bind.hpp"
#include "qwen4_kv_fmt.hpp"
#include "qwen4_moe_mover.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/rope_scaling.hpp"

namespace qwen4 {

struct QsaLayerState {
    strata::kernels::QsaShapes shapes;              // n_head, n_head_kv, head_dim, n_rot, idx_n_head, idx_dim, idx_block, idx_top_k, page_size: every field from m.*
    // The KV pools of the layer, by the format `fmt` (qwen4_kv_fmt.hpp, U-B3b-5 fix turn 1): format 0 uses k_pool and v_pool (fp16), format 1 and 2 use k_q, v_q, k_scale, v_scale (int8 codes and fp16
    // scales, kv_q8.hpp), format 3 uses k_q, k_scale and v_q4 (K8V4). The layout of every array is [page][kv_head][page_size][...]. qsa_state_set_pools fills them from the arrays of the pool.
    int fmt = 0;
    uint16_t* k_pool = nullptr;                     // fp16 pools [page][kv_head][page_size][head_dim] (format 0)
    uint16_t* v_pool = nullptr;
    int8_t* k_q = nullptr;                          // formats 1, 2, 3
    int8_t* v_q = nullptr;                          // formats 1, 2
    uint16_t* k_scale = nullptr;                    // formats 1, 2, 3 [page][kv_head][page_size][head_dim / 64]
    uint16_t* v_scale = nullptr;                    // formats 1, 2
    uint8_t* v_q4 = nullptr;                        // format 3: block_q4_0 [page][kv_head][page_size][head_dim / 32 * 18], V rotated by the Hadamard matrix
    int32_t* page_table = nullptr;
    strata::kernels::QsaIndexerBuffers idx;         // tail, dead, pooled, block_pos
    int64_t max_cells = 0, max_blocks = 0, cap = 0; // cells of the cache, indexer blocks (>= max_cells / idx_block + 2), selected cells (qsa_selection_width)
    float* scores = nullptr;                        // scratch [n_tok_max, max_blocks]
    int32_t* ids = nullptr;                         // scratch [n_tok_max, cap]
    float* attn_scratch = nullptr;                  // n_tok_max x qsa_decode_attn_scratch_floats(cap, shapes)
    uint8_t* idx_snap = nullptr;                    // U-B3b-5: [M_max, qsa_idx_snap_bytes(shapes)] the indexer state after each token of a verify window; null = the layer cannot verify windows
};
// The kernel view of the pools of a layer (the pointer set that qsa_decode_attn reads; the kernel picks its mode from the pointers, qsa_decode_attn.cu:1000).
inline strata::kernels::QsaAttnPools qsa_pools_of(const QsaLayerState& s) {
    strata::kernels::QsaAttnPools p;
    p.page_table = s.page_table;
    if (s.fmt == 0) { p.k_pool = s.k_pool; p.v_pool = s.v_pool; }
    else if (s.fmt == 3) { p.k_q = s.k_q; p.k_scale = s.k_scale; p.v_q4 = s.v_q4; }
    else { p.k_q = s.k_q; p.v_q = s.v_q; p.k_scale = s.k_scale; p.v_scale = s.v_scale; }
    return p;
}
// Puts the arrays of one layer (in the order of KvParts: role[i] names array i) into the typed fields and sets `fmt`.
inline void qsa_state_set_pools(QsaLayerState* s, const KvParts& parts, void* const arr[4]) {
    s->fmt = parts.fmt;
    s->k_pool = nullptr; s->v_pool = nullptr; s->k_q = nullptr; s->v_q = nullptr; s->k_scale = nullptr; s->v_scale = nullptr; s->v_q4 = nullptr;
    for (int i = 0; i < parts.n; ++i) {
        switch (parts.role[i]) {
            case kRoleKFp16:  s->k_pool = static_cast<uint16_t*>(arr[i]); break;
            case kRoleVFp16:  s->v_pool = static_cast<uint16_t*>(arr[i]); break;
            case kRoleKCode:  s->k_q = static_cast<int8_t*>(arr[i]); break;
            case kRoleVCode:  s->v_q = static_cast<int8_t*>(arr[i]); break;
            case kRoleKScale: s->k_scale = static_cast<uint16_t*>(arr[i]); break;
            case kRoleVScale: s->v_scale = static_cast<uint16_t*>(arr[i]); break;
            case kRoleVQ4:    s->v_q4 = static_cast<uint8_t*>(arr[i]); break;
        }
    }
}
// true: the layer holds every pointer that its format needs and the head width fits the kernels of the format (the append and the attention call this at the card).
inline bool qsa_state_pools_ok(const QsaLayerState& s, std::string* why) {
    auto bad = [&](const std::string& m) { if (why != nullptr) *why = m; return false; };
    if (s.page_table == nullptr) return bad("no page table");
    switch (s.fmt) {
        case 0: if (s.k_pool == nullptr || s.v_pool == nullptr) return bad("format 0 needs the fp16 pools k_pool and v_pool"); return true;
        case 1: case 2:
            if (s.k_q == nullptr || s.v_q == nullptr || s.k_scale == nullptr || s.v_scale == nullptr) return bad("format " + std::to_string(s.fmt) + " (q8_0) needs k_q, v_q, k_scale and v_scale");
            if (s.shapes.head_dim % strata::kernels::KV_Q8_GROUP != 0) return bad("format " + std::to_string(s.fmt) + " (q8_0) needs a head width that is a multiple of 64");
            return true;
        case 3:
            if (s.k_q == nullptr || s.k_scale == nullptr || s.v_q4 == nullptr) return bad("format 3 (K8V4) needs k_q, k_scale and v_q4");
            if (s.shapes.head_dim != 256) return bad("format 3 (K8V4) needs a head width of 256 (the Hadamard rotation)");
            return true;
        default: return bad("the KV format " + std::to_string(s.fmt) + " is not in 0 .. 3");
    }
}

struct GdnLayerState {
    float* conv_hist = nullptr;                     // [channels, conv_kernel - 1]
    float* state = nullptr;                         // [rank, state, state]
    float* keep = nullptr;                          // U-B3b-5: [M_max, 2 * channels + 2 * rank] the verify keep buffers: qkv, h, gate, beta (TrunkPlan::gdn_keep_b); null = the layer cannot verify windows
};

// Fix turn 2 (DESIGN-QWEN4.md:388): the state of one PLE layer: slices of TrunkBuffers::ple_hist and ::ple_snap.
struct PleLayerState {
    float* hist = nullptr;                          // [ple_history, hc*hidden] row-fastest (ple.hpp:99-101), zero at the start
    float* snap = nullptr;                          // [M_max, ple_history, hc*hidden]: the history after each token of the step (the rollback of U-B3b-5)
};

struct OpsInit {
    TrunkDims dims;
    void* stream = nullptr;                         // one ordered, non-null CUDA stream
    std::vector<QsaLayerState> qsa;                 // one for each QSA layer of the trunk, in layer order
    std::vector<GdnLayerState> gdn;                 // one for each GDN layer of the trunk, in layer order
    float* gdn_h = nullptr;                         // [M_max, conv channels] (TrunkBuffers::gdn_h)
    strata::kernels::RopeScaling scaling;           // the process rope scaling (rope_scaling())
    // fix turn 2, the PLE (all unused when m.ple.layers is empty). The geometry and the hash constants come from qwen4::ple::geometry_from_facts (qwen4_ple.hpp:59-94, U-B3b-3);
    // the table is the PleTable that U-B3b-3 opens (make_io_options, qwen4_ple.hpp:162-169). The owner keeps the table open while the ops live.
    std::vector<PleLayerState> ple;                 // one for each layer of m.ple.layers, in list order
    float *ple_qn = nullptr, *ple_gated = nullptr, *ple_gate = nullptr;   // the postops scratch (TrunkBuffers)
    strata::kernels::NativePleGeom ple_geom;        // n_embd = m.hidden_size, hc = m.hc.count, conv_kernel = m.ple.conv_kernel, history_len, rms_eps = m.rms_eps
    strata::kernels::PleConsts ple_consts;          // the hash constants and the table geometry
    strata::kernels::PleTable* ple_table = nullptr;
    bool batch_slots = false;                       // AB.3 (pair.serve.batch_slots): default OFF; enables multi-slot QSA/GDN kernels only (the batched GDN commit has its own row, gdn_commit_batched)
    bool gdn_commit_batched = false;                // Q4DRAFT rank 9 (pair.serve.gdn_commit_batched): default OFF; ONE gdn_commit_layers launch for all GDN layers of a verify commit; independent of batch_slots (it serves 1 slot too)
    bool prefill_fast = false;                      // pair.serve.prefill_fast (data row; the switch STRATA_Q4_PREFILL_FAST overrides it): chunked GDN, prompt QSA, INT8 TC dense prefill. Default OFF = the old binary
};

// true: the card can multiply a matrix of this GGUF type (BF16, the native MMVQ types, the i-quants). Pass it to bind_layer as the TypeOk.
bool trunk_ops_type_ok(int ggml_type);

// Position kind index (0: attn_heads, 1: attn_kv_heads, 2: idx_heads) for norm_rope row counts.
inline int pos_kind_slot(const TrunkDims& d, int rows_per_tok) {
    if (rows_per_tok == d.attn_heads) return 0;
    if (rows_per_tok == d.attn_kv_heads) return 1;
    if (rows_per_tok == d.idx_heads) return 2;
    return -1;
}

// Element offset into pos[slot] for segment starting at row0 with rows_per_tok rows per token.
inline int64_t pos_slice_offset(int pos_off, int rows_per_tok) {
    return (int64_t) pos_off * (int64_t) rows_per_tok;
}

// Fill host position tables pos_h[0..2] for all segments of one step (shared by CudaTrunkOps and host tests).
inline bool fill_batch_pos_tables(const TrunkDims& d, int n_tok, const BatchSeg* segs, int n_segs, std::vector<int> pos_h[3]) {
    if (segs == nullptr || n_segs < 1 || n_tok < 1) return false;
    const int64_t kinds[3] = {d.attn_heads, d.attn_kv_heads, d.idx_heads};
    for (int i = 0; i < 3; ++i) {
        if ((int64_t) pos_h[i].size() < kinds[i] * n_tok) return false;
    }
    for (int si = 0; si < n_segs; ++si) {
        const BatchSeg& s = segs[si];
        if (s.row0 < 0 || s.rows < 1 || s.row0 + s.rows > n_tok) return false;
        for (int i = 0; i < 3; ++i) {
            for (int t = 0; t < s.rows; ++t)
                for (int64_t r = 0; r < kinds[i]; ++r)
                    pos_h[i][(size_t) ((s.row0 + t) * kinds[i] + r)] = s.pos_base + t;
        }
    }
    return true;
}

class CudaTrunkOps : public TrunkOps {
public:
    explicit CudaTrunkOps(const OpsInit& init);
    ~CudaTrunkOps() override;
    CudaTrunkOps(const CudaTrunkOps&) = delete;
    CudaTrunkOps& operator=(const CudaTrunkOps&) = delete;
    // Allocates the scratch (q8_1 images, positions, steps, gates). false: `why` names the buffer.
    bool init(std::string* why);

    void begin_step(int n_tok, int32_t pos_base, int64_t p0) override;
    void begin_batch(int n_tok, const BatchSeg* segs, int n_segs) override;
    void stage_tag(int seg_idx) override;
    bool can_batch_slots() const override;
    void bind_batch_seg(int seg_idx) override;
    bool qsa_attention_slots(int qsa_idx, const QsaIo& io, const BatchSeg* segs, int n_segs) override;
    bool gdn_step_slots(int gdn_idx, const GdnIo& io, const BatchSeg* segs, int n_segs) override;
    void matmul(const Wt& w, const float* x, float* y, int n_tok) override;
    void copy_rows(float* dst, int64_t ld_dst, const float* src, int64_t ld_src, int rows, int cols) override;
    void norm_rope(const float* x, int in_stride, const Wt& gamma, float* out, int n_tok, int rows_per_tok, int head_dim) override;
    void gate_mul(float* y, int64_t ldy, const float* g, int64_t ldg, int rows, int cols) override;
    void hc_read(const HcArgs& a) override;
    void hc_write(float* R, const float* bo, const float* inj, int n_tok, int hidden, int hc) override;
    void kv_append(int qsa_idx, const float* k, const float* v, int n_tok, int32_t pos_base) override;
    void qsa_attention(int qsa_idx, const QsaIo& io) override;
    void gdn_step(int gdn_idx, const GdnIo& io) override;
    void router_topk(const float* logits, int32_t* ids, float* w, int n_tok) override;
    void swiglu(const float* g, const float* u, float* out, int64_t n) override;
    void row_sigmoid_scale(float* y, int cols, const float* s, int rows) override;
    void moe_combine(const float* parts, const float* w, const float* shared, float* out, int n_tok) override;
    void ple_gather(const int32_t* tokens, const int32_t* prev, int n_tok, int n_prev, float* emb) override;
    void ple_postops(int ple_idx, const PleIo& io) override;
    // U-B3b-5: the commit of a verify window (TrunkOps::window_commit): GDN conv + state replay, PLE history, indexer state.
    void window_commit(int n_keep) override;
    void set_window_verify(bool v) override;
    // U-B3b-5: the per-slot device state (KV pool pages, GDN, PLE) of the slot that runs next. The vectors have the sizes of OpsInit (one state for each QSA layer, GDN layer, PLE layer).
    // The MTP block is one more QSA layer: qsa[n_qsa_layers(dims)] (qwen4_mtp.cuh).
    bool bind_slot_state(const std::vector<QsaLayerState>& q, const std::vector<GdnLayerState>& g, const std::vector<PleLayerState>& p, std::string* why);
    // TRACE-Q4: the calls of the device methods since the last take (one count for each call of a method, not for each kernel); the count goes back to 0.
    long long take_calls();
    // L7b GRAPH-REPLAY: true while a step is captured or replayed (CardDev sets it around the capture/replay call). Then begin_step writes the positions, the QSA step records and n_keep into ONE fixed pinned
    // buffer (the copy nodes of the graph read it), and the indexer append reads its positions from the device step records (no host position in a kernel launch). False: the per-shape buffers of before.
    void set_graph_scope(bool on);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// Fix turn 2: the PLE part of CudaTrunkOps::init (inline host code, tested on the desk by tests/one/qwen4_trunk_hooks_test.cpp case 7). Checks that the OpsInit PLE state fits
// the dims: one state for each layer of m.ple.layers with a history and a snapshot array, the scratch, a table, a geometry that equals the dims (n_embd, hc, conv_kernel,
// history_len) and that native_ple_geom_valid accepts, and hash constants whose gathered row is m.hidden_size values. (The head count and head width of the open table
// are checked in CudaTrunkOps::init: PleTable is not linked into the desk test.) A trunk without PLE layers passes. false: `why` names the fault.
inline bool ple_ops_init_check(const OpsInit& in, std::string* why) {
    auto bad = [&](const std::string& s) { if (why != nullptr) *why = "PLE: " + s; return false; };
    const TrunkDims& d = in.dims;
    if (d.n_ple() == 0) return true;
    if ((int64_t) in.ple.size() != d.n_ple()) return bad("OpsInit holds " + std::to_string(in.ple.size()) + " PLE layer states, m.ple.layers has " + std::to_string((long long) d.n_ple()));
    for (size_t i = 0; i < in.ple.size(); ++i)
        if (in.ple[i].hist == nullptr || in.ple[i].snap == nullptr) return bad("PLE layer " + std::to_string(i) + " has no history or no snapshot array");
    if (in.ple_qn == nullptr || in.ple_gated == nullptr || in.ple_gate == nullptr) return bad("the postops scratch is null");
    if (in.ple_table == nullptr) return bad("no PLE table (U-B3b-3 PleTable)");
    std::string err;
    if (!strata::kernels::native_ple_geom_valid(in.ple_geom, err)) return bad("NativePleGeom: " + err);
    const strata::kernels::NativePleGeom& g = in.ple_geom;
    if (g.n_embd != d.hidden || g.hc != d.hc_count || g.conv_kernel != d.ple_conv_kernel || g.history_len != d.ple_history())
        return bad("NativePleGeom (n_embd " + std::to_string(g.n_embd) + ", hc " + std::to_string(g.hc) + ", conv_kernel " + std::to_string(g.conv_kernel) + ", history " +
                   std::to_string(g.history_len) + ") differs from the dims (" + std::to_string((long long) d.hidden) + ", " + std::to_string((long long) d.hc_count) + ", " +
                   std::to_string((long long) d.ple_conv_kernel) + ", " + std::to_string((long long) d.ple_history()) + ")");
    if (in.ple_consts.row_values() != d.hidden || in.ple_consts.ngram_size != d.ple_ngram)
        return bad("the hash constants give rows of " + std::to_string(in.ple_consts.row_values()) + " values and a window of " + std::to_string(in.ple_consts.ngram_size) +
                   ", the dims say m.hidden_size " + std::to_string((long long) d.hidden) + " and m.ple.ngram_size " + std::to_string((long long) d.ple_ngram));
    return true;
}

class CudaMoeBackend : public MoeBackend {
public:
    // layers: the ExpertW of each trunk layer (the types decide the NativeExpertLayout); n_used = m.num_experts_per_tok; m_max = M_max.
    CudaMoeBackend(const TrunkDims& dims, const std::vector<const ExpertW*>& layers, void* stream, bool prefill_fast_row = false);   // prefill_fast_row = pair.serve.prefill_fast
    ~CudaMoeBackend() override;
    CudaMoeBackend(const CudaMoeBackend&) = delete;
    CudaMoeBackend& operator=(const CudaMoeBackend&) = delete;
    // Checks that every layer has expert kernels (native_expert_supported) and that the blob layout of NativeExpertLayout is [gate | up | down] with the byte sizes of the file;
    // allocates the group tables and the scratch.
    bool init(std::string* why);

    bool fetch_routes(const int32_t* ids_dev, int n, std::vector<int32_t>* out, std::string* why) override;
    bool alloc_dev(int64_t bytes, uint64_t* base, std::string* why) override;
    bool put_dev(uint64_t dst, const void* src, int64_t n, std::string* why) override;
    bool sync(std::string* why) override;
    bool alloc_stage(int slots, int64_t slot_bytes, uint64_t* base, std::string* why) override;
    bool stage_put(uint64_t dst, const void* src, int64_t n, std::string* why) override;
    bool run_dev(int il, const std::vector<DevGroup>& groups, const float* x, int n_tok, float* parts, std::string* why) override;
    bool run_lane(const LaneBatch& batch, const float* x, int n_tok, float* parts, std::string* why) override;
    int dev_route_max_entries() const override;
    bool run_dev_resident(int il, const float* x, int n_tok, const int32_t* ids_dev, uint64_t base, int64_t stride, float* parts, std::string* why) override;
    // TRACE-Q4: the calls of run_dev, run_dev_resident and run_lane since the last take; the count goes back to 0.
    long long take_calls();

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace qwen4
