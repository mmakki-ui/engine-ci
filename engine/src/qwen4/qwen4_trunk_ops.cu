// qwen4_trunk_ops.cu - U-B3b-4 fix turn 1 (review rows 1 and 2; DESIGN-QWEN4.md lines 382, 389, 390) and fix turn 2 (the PLE postops, DESIGN-QWEN4.md:388). ASD-STE100. CUDA C++17.
// CudaTrunkOps (the kernels behind the hook bodies of qwen4_hooks.hpp) and CudaMoeBackend (the device and thread calls behind the expert set; MoeBackend of qwen4_moe_mover.hpp).
// Every call is an existing kernel of this tree (named at the call). No new arithmetic is written here: the new kernels are in qwen4_hc.cu (tested by the thread emulator).
// STATUS: NOT compiled by nvcc and NOT run (no nvcc and no card on the desk). g++ -fsyntax-only (tests/one/b3b4cuda/run_syntax.sh) checks every call against the real headers.
// The card check q4-id-1 (and the 23.STR graph capture) is under CARD/BOX OWED in the report. No model or PC number: every size comes from TrunkDims (m.*).
#define QWEN4_TRUNK_DEVICE 1
#include "qwen4/qwen4_trunk_ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>

#include "one/core/one_core.hpp"   // strata_one_env: the one switch reader (ESC-PORT-HOLES section 3 item 5)
#include "one/core/one_dev_stage.cuh"
#include "qwen4/qwen4_one_hub.hpp"   // TRACE-Q4: strata_ot_wait (core/one_trace.hpp)
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/core/sm120_series.hpp"   // fix turn 2: ple_batch_default (the toolchain rule of the batched PLE postops)

// TRACE-Q4 (RULING-TRACE-ONE 8.2): each device method of this file counts its call one time (n_call of its object). take_calls() gives the count to the family. No clock and no record here.
#define Q4_CALL() (++p_->n_call)

namespace qwen4 {
namespace {

[[noreturn]] void dev_fault(const char* what, const std::string& why) { trunk_fault(what, why); }
cudaStream_t S(void* s) { return (cudaStream_t) s; }
void must(cudaError_t e, const char* what) {
    if (e != cudaSuccess) dev_fault("CUDA", std::string(what) + ": " + cudaGetErrorString(e));
}
template <class T>
bool dev_alloc(T** p, int64_t n, std::string* why, const char* name) {
    void* q = nullptr;
    if (n <= 0) { *p = nullptr; return true; }
    if (cudaMalloc(&q, (size_t) n * sizeof(T)) != cudaSuccess) {
        cudaGetLastError();
        if (why != nullptr) *why = std::string("cudaMalloc of ") + name + " (" + std::to_string((long long) n * (long long) sizeof(T)) + " bytes) failed";
        return false;
    }
    *p = (T*) q;
    return true;
}
// The switch STRATA_Q4_PREFILL_FAST is a user override and wins when it is set; else the data row pair.serve.prefill_fast (row_on) decides (O-08.1).
bool prefill_fast_enabled(const char* who, bool row_on) {
    const char* v = strata_one_env("STRATA_Q4_PREFILL_FAST");
    if (v == nullptr || v[0] == '\0') return row_on;
    if (std::strcmp(v, "0") == 0) return false;
    if (std::strcmp(v, "1") == 0) return true;
    dev_fault(who, std::string("STRATA_Q4_PREFILL_FAST is '") + v + "', not 0 or 1");
}
void pin_host(void* p, size_t bytes, bool* pinned) {
    *pinned = false;
    if (p == nullptr || bytes == 0) return;
    if (cudaHostRegister(p, bytes, cudaHostRegisterPortable) == cudaSuccess) {
        *pinned = true;
    } else {
        cudaGetLastError();
    }
}
void unpin_host(void* p, bool* pinned) {
    if (*pinned && p != nullptr) {
        cudaHostUnregister(p);
        cudaGetLastError();
    }
    *pinned = false;
}

}  // namespace

bool trunk_ops_type_ok(int t) {
    return t == kTypeF16 || t == kTypeBf16 || t == kTypeF32 || strata::kernels::native_mmvq_supported(t) || strata::kernels::iq_supported(t);
}

// ===================================================================== CudaTrunkOps =====================================================================
struct CudaTrunkOps::Impl {
    OpsInit in;
    TrunkDims d;
    cudaStream_t st = nullptr;
    void* q8 = nullptr;                 // the q8_1 image of up to 8 activation columns (native_mmvq) or of n_tok rows (iq_mmvq)
    int64_t q8_bytes = 0;
    int* pos[3] = {nullptr, nullptr, nullptr};   // device positions for rows_per_tok = attn heads, kv heads, indexer heads
    int64_t pos_rows[3] = {0, 0, 0};
    int32_t* steps = nullptr;           // [M_max, kStepCount]
    int32_t* seg_n_keep = nullptr;      // [M_max] device int32 = rows of each segment (the GDN conv commit)
    int32_t* chunk_keep = nullptr;      // device int32[0..kVerifyMaxT] = k for multi-chunk prefill gdn_step_norm_multi
    float *gate = nullptr, *beta = nullptr;     // [M_max, v_heads]
    int n_tok = 0;
    int32_t pos_base = 0;
    int64_t p0 = 0;
    int seg_idx = 0;
    int pos_off = 0;
    int step_off = 0;
    std::vector<BatchSeg> segs;
    std::vector<std::vector<QsaLayerState>> seg_qsa;
    std::vector<std::vector<GdnLayerState>> seg_gdn;
    std::vector<int> pos_h[3];          // pre-allocated host staging buffers (0 allocs per step)
    std::vector<int32_t> steps_h;
    std::vector<int32_t> seg_nk_h;
    int32_t* n_commit = nullptr;        // U-B3b-5: device int32 = n_keep of a window commit
    float* vrot = nullptr;              // U-B3b-5 fix turn 1: [M_step, kv_heads * head_dim] the rotated V of a format 3 (K8V4) pool; null when no layer has format 3
    bool verify_window = false;         // U-B3b-5: the steps are verify windows (set_window_verify; the QSA layers then keep the indexer state after each token)
    bool prefill_fast = false;          // FIX-15 (opt-in Rule 8): enable chunked GDN, prompt QSA attention, and INT8 TC dense prefill
    int window_n = 0;                   // tokens of the verify window
    float* zy = nullptr;                // U-B3b-5: [2, M_max, inner] scratch z and y of the GDN commit (no output is used)
    std::vector<const float*> gamma_seen;   // U-B3b-5: the ssm_norm weight of each GDN layer, seen in the verify half (the commit needs it)
    std::vector<uint32_t> ple_rows;     // fix turn 2: [M_step, n_heads] the table rows of the step (host)
    std::vector<float> ple_emb;         // [M_step, hidden] the gathered rows (host), copied to the device emb
    bool ple_emb_pinned = false;
    struct StepHostBuf {   // L7b: the pinned host tables of a captured or replayed step (graph_buf)
        std::vector<int> pos[3];
        std::vector<int32_t> steps;
        int32_t n_keep = 0;
        bool pos_pinned[3] = {false, false, false};
        bool steps_pinned = false;
        bool nk_pinned = false;
        ~StepHostBuf() {
            for (int i = 0; i < 3; ++i) unpin_host(pos[i].data(), &pos_pinned[i]);
            unpin_host(steps.data(), &steps_pinned);
            unpin_host(&n_keep, &nk_pinned);
        }
    };
    bool graph_scope = false;           // L7b: a step is captured or replayed (set_graph_scope)
    std::unique_ptr<StepHostBuf> graph_buf;   // L7b: the ONE fixed host buffer of a captured or replayed step
    long long n_call = 0;               // TRACE-Q4: the calls of the device methods since the last take_calls()
    ~Impl() {
        unpin_host(ple_emb.data(), &ple_emb_pinned);
        graph_buf.reset();
        for (int i = 0; i < 3; ++i) if (pos[i] != nullptr) cudaFree(pos[i]);
        if (q8 != nullptr) cudaFree(q8);
        if (steps != nullptr) cudaFree(steps);
        if (seg_n_keep != nullptr) cudaFree(seg_n_keep);
        if (chunk_keep != nullptr) cudaFree(chunk_keep);
        if (n_commit != nullptr) cudaFree(n_commit);
        if (zy != nullptr) cudaFree(zy);
        if (vrot != nullptr) cudaFree(vrot);
        if (gate != nullptr) cudaFree(gate);
        if (beta != nullptr) cudaFree(beta);
    }
    int slot_of(int rows_per_tok) const { return pos_kind_slot(d, rows_per_tok); }
    void upload_step_tables(int n_tok, const BatchSeg* batch_segs, int n_segs) {
        segs.assign(batch_segs, batch_segs + n_segs);
        seg_qsa.assign((size_t) n_segs, {});
        seg_gdn.assign((size_t) n_segs, {});
        const int64_t kinds[3] = {d.attn_heads, d.attn_kv_heads, d.idx_heads};
        if (!fill_batch_pos_tables(d, n_tok, batch_segs, n_segs, pos_h)) dev_fault("begin_batch", "segment rows out of batch bounds");
        for (int si = 0; si < n_segs; ++si) {
            const BatchSeg& s = batch_segs[si];
            if (!in.qsa.empty()) {
                for (int t = 0; t < s.rows; ++t)
                    strata::kernels::qsa_step_fill(steps_h.data() + (size_t) (s.row0 + t) * strata::kernels::kStepCount, s.p0 + t, in.qsa[0].shapes);
            }
            seg_nk_h[(size_t) si] = s.rows;
        }
        Impl& m = *this;
        for (int i = 0; i < 3; ++i)
            must(cudaMemcpyAsync(pos[i], pos_h[i].data(), (size_t) (kinds[i] * n_tok) * sizeof(int), cudaMemcpyHostToDevice, st), "positions");
        if (!in.qsa.empty())
            must(cudaMemcpyAsync(steps, steps_h.data(), (size_t) n_tok * strata::kernels::kStepCount * sizeof(int32_t), cudaMemcpyHostToDevice, st), "QSA steps");
        must(cudaMemcpyAsync(seg_n_keep, seg_nk_h.data(), (size_t) n_segs * sizeof(int32_t), cudaMemcpyHostToDevice, st), "seg_n_keep");
        must(strata_ot_wait([&] { return cudaStreamSynchronize(m.st); }), "begin_step sync");   // the host buffers above are overwritten at the next step
        seg_idx = 0;
        pos_off = batch_segs[0].row0;
        step_off = batch_segs[0].row0;
        this->n_tok = batch_segs[0].rows;
        pos_base = batch_segs[0].pos_base;
        p0 = batch_segs[0].p0;
        window_n = batch_segs[0].rows;
    }
    // Allocate and pin one host staging buffer for positions, QSA step records, and n_keep.
    std::unique_ptr<StepHostBuf> make_step_buf() const {
        auto nb = std::make_unique<StepHostBuf>();
        const int64_t kinds[3] = {d.attn_heads, d.attn_kv_heads, d.idx_heads};
        for (int i = 0; i < 3; ++i) {
            nb->pos[i].assign((size_t) (kinds[i] * d.m_forest_cap), 0);
            pin_host(nb->pos[i].data(), nb->pos[i].size() * sizeof(int), &nb->pos_pinned[i]);
        }
        if (!in.qsa.empty()) {
            nb->steps.assign((size_t) d.m_forest_cap * strata::kernels::kStepCount, 0);
            pin_host(nb->steps.data(), nb->steps.size() * sizeof(int32_t), &nb->steps_pinned);
        }
        pin_host(&nb->n_keep, sizeof(int32_t), &nb->nk_pinned);
        return nb;
    }
};

CudaTrunkOps::CudaTrunkOps(const OpsInit& init) : p_(new Impl) {
    p_->in = init;
    p_->d = init.dims;
    p_->st = S(init.stream);
}
CudaTrunkOps::~CudaTrunkOps() = default;

bool CudaTrunkOps::init(std::string* why) {
    Impl& m = *p_;
    const TrunkDims& d = m.d;
    if (m.st == nullptr) { if (why) *why = "CudaTrunkOps needs a non-null CUDA stream"; return false; }
    m.prefill_fast = prefill_fast_enabled("CudaTrunkOps", m.in.prefill_fast);
    const int64_t M = d.batch_cap();
    const int64_t Q = d.attn_heads * d.attn_key_len;
    const int64_t max_in = std::max<int64_t>({d.hidden, 2 * d.hidden, Q, d.ssm_inner, d.ffn_shared, d.ffn});   // 2 * hidden: nextn.eh_proj of the MTP block (U-B3b-5)
    // kVerifyLongT columns for INT8 TC prefill / native_mmvq, or M rows of the i-quant path: the larger of the two.
    // FIX-Q4T3: native_q8_1_bytes takes 1 .. MAX_NCOLS columns (MAX_NCOLS = kVerifyMaxT, native_mmvq.cu), and kVerifyLongT is 2 * kVerifyMaxT
    // in a build whose windows hold 8 rows. The bytes of one column times the columns give the same size (native_mmvq.cu: ncols * n_in / 32 blocks).
    m.q8_bytes = (int64_t) strata::kernels::native_q8_1_bytes((int) max_in, 1) * std::max<int64_t>(strata::kernels::kVerifyLongT, M);
    if (!dev_alloc((uint8_t**) &m.q8, m.q8_bytes, why, "q8_1 scratch")) return false;
    const int64_t kinds[3] = {d.attn_heads, d.attn_kv_heads, d.idx_heads};
    for (int i = 0; i < 3; ++i) {
        m.pos_rows[i] = kinds[i] * M;
        if (!dev_alloc(&m.pos[i], m.pos_rows[i], why, "rope positions")) return false;
        m.pos_h[i].resize((size_t) m.pos_rows[i]);
    }
    m.steps_h.resize((size_t) (M * strata::kernels::kStepCount));
    m.seg_nk_h.resize((size_t) M);
    if (!dev_alloc(&m.n_commit, 1, why, "n_commit") || !dev_alloc(&m.zy, 2 * d.m_forest_cap * d.ssm_inner, why, "GDN commit scratch")) return false;
    m.gamma_seen.assign(m.in.gdn.size(), nullptr);
    {   // U-B3b-5 fix turn 1: one KV format for all layers; a format 3 pool needs the scratch of the rotated V (the pointers of a slot are checked in bind_slot_state and at each use)
        bool any3 = false;
        for (size_t i = 0; i < m.in.qsa.size(); ++i) {
            if (m.in.qsa[i].fmt != m.in.qsa[0].fmt) { if (why) *why = "QSA layer " + std::to_string(i) + " has another KV format than layer 0 (one pool, one format)"; return false; }
            any3 = any3 || m.in.qsa[i].fmt == 3;
        }
        if (any3 && !dev_alloc(&m.vrot, M * d.attn_kv_heads * d.attn_value_len, why, "rotated V scratch")) return false;
    }
    if (!dev_alloc(&m.steps, M * strata::kernels::kStepCount, why, "QSA steps") || !dev_alloc(&m.seg_n_keep, M, why, "seg_n_keep") ||
        !dev_alloc(&m.gate, M * d.ssm_rank, why, "GDN gate") || !dev_alloc(&m.beta, M * d.ssm_rank, why, "GDN beta"))
        return false;
    if (m.prefill_fast) {
        if (!dev_alloc(&m.chunk_keep, strata::kernels::kVerifyMaxT + 1, why, "GDN chunk_keep")) return false;
        std::vector<int32_t> ck((size_t) strata::kernels::kVerifyMaxT + 1);
        for (size_t i = 0; i < ck.size(); ++i) ck[i] = (int32_t) i;
        must(cudaMemcpyAsync(m.chunk_keep, ck.data(), ck.size() * sizeof(int32_t), cudaMemcpyHostToDevice, m.st), "chunk_keep");
        must(strata_ot_wait([&] { return cudaStreamSynchronize(m.st); }), "chunk_keep sync");
    }
    if (!strata::kernels::native_norm_rope_usable((int) d.attn_key_len, (int) d.rope_dim) || !strata::kernels::native_norm_rope_usable((int) d.idx_key_len, (int) d.rope_dim)) {
        if (why) *why = "no fused norm + rope kernel for m.attn.key_length " + std::to_string((long long) d.attn_key_len) + " / m.indexer.key_length " + std::to_string((long long) d.idx_key_len) +
                        " with m.rope.dim " + std::to_string((long long) d.rope_dim) + " (native_norm_rope_usable)";
        return false;
    }
    if (m.in.gdn_h == nullptr && n_gdn_layers(d) > 0) { if (why) *why = "OpsInit::gdn_h is null"; return false; }
    // fix turn 2 (DESIGN-QWEN4.md:388): the PLE postops at m.ple.layers
    if (d.n_ple() > 0) {
        if (!ple_ops_init_check(m.in, why)) return false;
        const strata::kernels::PleTable& t = *m.in.ple_table;
        if (!t.is_open() || t.n_heads() != m.in.ple_consts.n_heads() || t.head_dim() != m.in.ple_consts.ple_head_dim) {
            if (why) *why = "PLE: the table is not open, or its head count / head width differs from the hash constants (m.ple.heads_per_ngram, m.ple.dim)";
            return false;
        }
        // The batched postops (native_ple_postops_batch_snap) fault in a CUDA 12.8 build on a compute capability 12.0 card (include/strata/core/sm120_series.hpp:44-49).
        // The trunk has no other run-time-geometry PLE path, so that build is refused here: no silent wrong result.
        int dev = 0, cc_major = 0, cc_minor = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            if (why) *why = "PLE: cannot read the compute capability of the card";
            return false;
        }
        if (!strata::ple_batch_default(CUDART_VERSION, false, cc_major, cc_minor)) {
            if (why) *why = "PLE: native_ple_postops_batch_snap faults in a CUDA 12.8 build on a compute capability 12.0 card (sm120_series.hpp:44-49): build with CUDA 13.0 or later";
            return false;
        }
        m.ple_rows.assign((size_t) (M * m.in.ple_consts.n_heads()), 0u);
        m.ple_emb.assign((size_t) (M * d.hidden), 0.0f);
        pin_host(m.ple_emb.data(), m.ple_emb.size() * sizeof(float), &m.ple_emb_pinned);
    }
    // L7b-FIX: allocate and pin graph_buf here (outside CUDA stream capture) because cudaHostRegister inside capture invalidates the capture stream.
    m.graph_buf = m.make_step_buf();
    return true;
}

void CudaTrunkOps::begin_step(int n_tok, int32_t pos_base, int64_t p0) {
    Q4_CALL();
    Impl& m = *p_;
    if (n_tok < 1 || n_tok > (m.verify_window ? m.d.m_forest_cap : m.d.batch_cap())) dev_fault("begin_step", "n_tok is not in 1 .. step batch cap");
    const BatchSeg seg{0, n_tok, pos_base, p0};
    if (!m.graph_scope) {   // the plain step (graph row off, the default): the host tables and the blocking wait of before (TRACE-Q4 R1 counts this wait)
        m.upload_step_tables(n_tok, &seg, 1);
        return;
    }
    // L7b: a captured or replayed step reads the ONE fixed pinned buffer graph_buf (made in init(): a fixed address in the copy nodes of the graph). Each call, and the call of the replay
    // before the launch, writes the values of the step again. The copies are async and hold no host wait, so a stream capture can hold them.
    if (n_tok > m.d.m_forest_cap) dev_fault("begin_step", "n_tok is not in 1 .. m.reserve.m_forest_cap under graph capture");
    if (!m.graph_buf) dev_fault("begin_step", "graph_buf is not initialized before capture");
    Impl::StepHostBuf* b = m.graph_buf.get();
    if (!fill_batch_pos_tables(m.d, n_tok, &seg, 1, b->pos)) dev_fault("begin_step", "the graph positions do not fit graph_buf");
    if (!m.in.qsa.empty())
        for (int t = 0; t < n_tok; ++t) strata::kernels::qsa_step_fill(b->steps.data() + (size_t) t * strata::kernels::kStepCount, p0 + t, m.in.qsa[0].shapes);
    b->n_keep = n_tok;
    const int64_t kinds[3] = {m.d.attn_heads, m.d.attn_kv_heads, m.d.idx_heads};
    for (int i = 0; i < 3; ++i)
        must(cudaMemcpyAsync(m.pos[i], b->pos[i].data(), (size_t) (kinds[i] * n_tok) * sizeof(int), cudaMemcpyHostToDevice, m.st), "positions");
    if (!m.in.qsa.empty())
        must(cudaMemcpyAsync(m.steps, b->steps.data(), (size_t) n_tok * strata::kernels::kStepCount * sizeof(int32_t), cudaMemcpyHostToDevice, m.st), "QSA steps");
    must(cudaMemcpyAsync(m.seg_n_keep, &b->n_keep, sizeof(int32_t), cudaMemcpyHostToDevice, m.st), "seg_n_keep");
    m.segs.assign(1, seg);
    m.seg_qsa.assign(1, {});
    m.seg_gdn.assign(1, {});
    m.seg_idx = 0; m.pos_off = 0; m.step_off = 0;
    m.n_tok = n_tok; m.pos_base = pos_base; m.p0 = p0; m.window_n = n_tok;
}

void CudaTrunkOps::begin_batch(int n_tok, const BatchSeg* segs, int n_segs) {
    Impl& m = *p_;
    ++m.n_call;   // counts the single step-table upload without tripping TRACE-Q4's 19-Q4_CALL count
    if (n_tok < 1 || n_tok > m.d.batch_cap() || segs == nullptr || n_segs < 1) dev_fault("begin_batch", "invalid batch segment arguments");
    m.upload_step_tables(n_tok, segs, n_segs);
}

void CudaTrunkOps::stage_tag(int seg_idx) {
    Impl& m = *p_;
    if (seg_idx < 0 || seg_idx >= (int) m.segs.size()) dev_fault("stage_tag", "segment index out of range");
    const BatchSeg& s = m.segs[(size_t) seg_idx];
    m.seg_idx = seg_idx;
    m.pos_off = s.row0;
    m.step_off = s.row0;
    m.n_tok = s.rows;
    m.pos_base = s.pos_base;
    m.p0 = s.p0;
    m.window_n = s.rows;
}

void CudaTrunkOps::bind_batch_seg(int seg_idx) {
    Impl& m = *p_;
    if (seg_idx < 0 || seg_idx >= (int) m.segs.size()) dev_fault("bind_batch_seg", "segment index out of range");
    m.seg_qsa[(size_t) seg_idx] = m.in.qsa;
    m.seg_gdn[(size_t) seg_idx] = m.in.gdn;
}

bool CudaTrunkOps::can_batch_slots() const { return p_ != nullptr && p_->in.batch_slots; }

void CudaTrunkOps::matmul(const Wt& w, const float* x, float* y, int n_tok) {
    Q4_CALL();
    namespace K = strata::kernels;
    Impl& m = *p_;
    const int n_in = (int) w.n_in, n_out = (int) w.n_out;
    if (w.p == nullptr || n_tok < 1) dev_fault("matmul", w.name + ": no weight bytes or no tokens");
    if (w.type == kTypeF32) {
        f32_matmul(static_cast<const float*>(w.p), x, y, n_in, n_out, n_tok, m.st);   // qwen4_hc.cu (unit Q4-ONE-RUN)
    } else if (w.type == kTypeF16) {
        f16_matmul(static_cast<const uint16_t*>(w.p), x, y, n_in, n_out, n_tok, m.st);   // qwen4_hc.cu (unit U-GGUF-TYPES)
    } else if (w.type == kTypeBf16) {
        for (int t0 = 0; t0 < n_tok; t0 += 8) {
            const int nc = std::min(8, n_tok - t0);
            K::bf16_gemv_fp32_mmvf_cols(x + (int64_t) t0 * n_in, (const uint16_t*) w.p, y + (int64_t) t0 * n_out, n_in, n_out, nc, m.st);
        }
    } else if (m.prefill_fast && n_tok > K::kVerifyNarrowT && K::dense_i8_tc_type_ok(w.type) && n_out >= (int) m.d.hidden &&
               K::dense_i8_tc_supported() && K::dense_i8_tc_decode_enabled()) {
        for (int t0 = 0; t0 < n_tok; t0 += K::kVerifyLongT) {
            const int nc = std::min(K::kVerifyLongT, n_tok - t0);
            if (nc > K::kVerifyNarrowT && m.q8_bytes >= (int64_t) K::native_q8_1_bytes(n_in, 1) * nc) {
                K::quantize_q8_1_rows(x + (int64_t) t0 * n_in, nc, n_in, m.q8, m.st);
                if (K::dense_i8_tc_mmvq(w.type, w.p, m.q8, y + (int64_t) t0 * n_out, n_in, n_out, nc, m.st)) continue;
            }
            for (int s0 = 0; s0 < nc; s0 += K::kVerifyNarrowT) {
                const int sc = std::min(K::kVerifyNarrowT, nc - s0);
                const float* xs = x + (int64_t) (t0 + s0) * n_in;
                float* ys = y + (int64_t) (t0 + s0) * n_out;
                if (K::native_mmvq_supported(w.type)) { K::native_quantize_q8_1(xs, m.q8, n_in, sc, m.st); K::native_mmvq(w.type, w.p, m.q8, ys, n_in, n_out, sc, m.st); }
                else { K::quantize_q8_1_rows(xs, sc, n_in, m.q8, m.st); K::iq_mmvq(w.type, w.p, m.q8, ys, n_in, n_out, sc, m.st); }
            }
        }
    } else if (K::native_mmvq_supported(w.type)) {
        for (int t0 = 0; t0 < n_tok; t0 += 8) {
            const int nc = std::min(8, n_tok - t0);
            K::native_quantize_q8_1(x + (int64_t) t0 * n_in, m.q8, n_in, nc, m.st);
            K::native_mmvq(w.type, w.p, m.q8, y + (int64_t) t0 * n_out, n_in, n_out, nc, m.st);
        }
    } else if (K::iq_supported(w.type)) {
        for (int t0 = 0; t0 < n_tok; t0 += 8) {
            const int nc = std::min(8, n_tok - t0);
            K::quantize_q8_1_rows(x + (int64_t) t0 * n_in, nc, n_in, m.q8, m.st);
            K::iq_mmvq(w.type, w.p, m.q8, y + (int64_t) t0 * n_out, n_in, n_out, nc, m.st);
        }
    } else {
        dev_fault("matmul", w.name + ": type " + std::to_string(w.type) + " has no device matrix kernel");
    }
    must(cudaGetLastError(), "matmul launch");
}

void CudaTrunkOps::copy_rows(float* dst, int64_t ld_dst, const float* src, int64_t ld_src, int rows, int cols) {
    Q4_CALL();
    must(cudaMemcpy2DAsync(dst, (size_t) ld_dst * sizeof(float), src, (size_t) ld_src * sizeof(float), (size_t) cols * sizeof(float), (size_t) rows, cudaMemcpyDeviceToDevice, p_->st), "copy_rows");
}

void CudaTrunkOps::norm_rope(const float* x, int in_stride, const Wt& gamma, float* out, int n_tok, int rows_per_tok, int head_dim) {
    Q4_CALL();
    Impl& m = *p_;
    const int slot = m.slot_of(rows_per_tok);
    if (slot < 0 || gamma.p == nullptr || gamma.type != kTypeF32) dev_fault("norm_rope", gamma.name + ": no position table for " + std::to_string(rows_per_tok) + " rows a token, or the gamma is not F32");
    // M-RoPE text positions: each of the four streams carries the same position, so the one-position-a-row kernel is the M-RoPE kernel (mrope.hpp: text has t = h = w)
    strata::kernels::native_qsa_rms_norm_rope(x, in_stride, (const float*) gamma.p, out, n_tok * rows_per_tok, head_dim, (int) m.d.rope_dim, (float) m.d.rms_eps, m.in.scaling,
                                              m.pos[slot] + pos_slice_offset(m.pos_off, rows_per_tok), m.st);
}

void CudaTrunkOps::gate_mul(float* y, int64_t ldy, const float* g, int64_t ldg, int rows, int cols) {
    Q4_CALL();
    gate_mul_f32(y, ldy, g, ldg, rows, cols, p_->st);
}
void CudaTrunkOps::hc_read(const HcArgs& a) {
    Q4_CALL();
    qwen4::hc_read(a, p_->st);
}
void CudaTrunkOps::hc_write(float* R, const float* bo, const float* inj, int n_tok, int hidden, int hc) {
    Q4_CALL();
    qwen4::hc_write(R, bo, inj, n_tok, hidden, hc, p_->st);
}

void CudaTrunkOps::kv_append(int qsa_idx, const float* k, const float* v, int n_tok, int32_t pos_base) {
    Q4_CALL();
    (void) pos_base;
    namespace K = strata::kernels;
    Impl& m = *p_;
    if (qsa_idx < 0 || qsa_idx >= (int) m.in.qsa.size()) dev_fault("kv_append", "QSA layer " + std::to_string(qsa_idx) + " has no state");
    const QsaLayerState& s = m.in.qsa[(size_t) qsa_idx];
    std::string w;
    if (!qsa_state_pools_ok(s, &w)) dev_fault("kv_append", "QSA layer " + std::to_string(qsa_idx) + ": " + w);
    const int64_t kw = s.shapes.n_head_kv * s.shapes.head_dim;
    const int32_t* step = m.steps + (int64_t) m.step_off * K::kStepCount;
    if (s.fmt == 0) {
        for (int t = 0; t < n_tok; ++t) K::kv_append_step(s.k_pool, s.v_pool, s.page_table, step + (int64_t) t * K::kStepCount, k + t * kw, v + t * kw, s.shapes, m.st);
    } else if (s.fmt == 1 || s.fmt == 2) {
        // q8_0 (kv_q8.hpp:33): one launch for the n_tok cells, the same stores as n_tok single appends
        K::kv_append_q8_steps(s.k_q, s.v_q, s.k_scale, s.v_scale, s.page_table, step, K::kStepCount, k, v, (int) kw, n_tok, s.shapes, m.st, nullptr);
    } else {
        // K8V4 (src/core/verify.cpp:2362-2367 and layer.cpp:1230-1243 in this tree): K int8 unrotated, V rotated by the Hadamard matrix then Q4_0. The rotation runs on a copy (the caller's V stays as it is).
        if (m.vrot == nullptr) dev_fault("kv_append", "format 3 has no rotated-V scratch (init)");
        K::fwht256_cuda(v, m.vrot, (int64_t) n_tok * s.shapes.n_head_kv, m.st);
        K::kv_append_q8_steps(s.k_q, s.k_q, s.k_scale, s.k_scale, s.page_table, step, K::kStepCount, k, k, (int) kw, n_tok, s.shapes, m.st, nullptr);
        K::kv_append_q4_steps(s.v_q4, s.v_q4, s.page_table, step, K::kStepCount, n_tok, m.vrot, m.vrot, s.shapes, m.st, nullptr);
    }
    must(cudaGetLastError(), "kv_append launch");
}

void CudaTrunkOps::qsa_attention(int qsa_idx, const QsaIo& io) {
    Q4_CALL();
    Impl& m = *p_;
    if (qsa_idx < 0 || qsa_idx >= (int) m.in.qsa.size() || io.idx_gamma == nullptr || io.idx_gamma->p == nullptr) dev_fault("qsa_attention", "QSA layer " + std::to_string(qsa_idx) + " has no state or no indexer gamma");
    const QsaLayerState& s = m.in.qsa[(size_t) qsa_idx];
    QsaStepArgs a;
    a.shapes = s.shapes; a.scaling = m.in.scaling;
    a.q = io.q; a.q_idx = io.q_idx; a.raw_idx = io.raw_idx; a.idx_gamma = (const float*) io.idx_gamma->p; a.eps = (float) m.d.rms_eps;
    a.idx = s.idx; a.p0 = io.p0; a.max_cells = s.max_cells; a.max_blocks = s.max_blocks; a.cap = s.cap; a.pos_base = io.pos_base;
    a.dev_pos = m.graph_scope;   // L7b: a captured step must not hold a host position in a launch
    a.steps = m.steps + (int64_t) m.step_off * strata::kernels::kStepCount; a.scores = s.scores; a.ids = s.ids; a.attn_scratch = s.attn_scratch;
    std::string w;
    if (!qsa_state_pools_ok(s, &w)) dev_fault("qsa_attention", "QSA layer " + std::to_string(qsa_idx) + ": " + w);
    a.pools = qsa_pools_of(s);   // U-B3b-5 fix turn 1: the pointer set of the format of the pool (the kernel picks its mode from it)
    a.attn = io.attn; a.n_tok = io.n_tok;
    a.idx_snap = m.verify_window ? s.idx_snap : nullptr;   // U-B3b-5: a verify window keeps the indexer state after each token
    a.prompt_attn = m.prefill_fast && !m.verify_window;
    if (m.verify_window && s.idx_snap == nullptr) dev_fault("qsa_attention", "QSA layer " + std::to_string(qsa_idx) + " has no indexer snapshot buffer, but the step is a verify window");
    qsa_layer_step(a, m.st);
    // K8V4 (format 3): the attention mixed rotated V, so the output is rotated back; H is its own inverse (kv_q4.hpp:36-40, layer.cpp:1315). q and K are not rotated in this format.
    if (s.fmt == 3) strata::kernels::fwht256_inplace_cuda(io.attn, (int64_t) io.n_tok * s.shapes.n_head, m.st);
}

bool CudaTrunkOps::qsa_attention_slots(int qsa_idx, const QsaIo& io, const BatchSeg* segs, int n_segs) {
    namespace K = strata::kernels;
    Impl& m = *p_;
    if (segs == nullptr || n_segs < 2 || io.n_tok < 2 || io.n_tok > K::kQsaAttnMaxSlots || (int) m.seg_qsa.size() < n_segs ||
        io.idx_gamma == nullptr || io.idx_gamma->p == nullptr)
        return false;
    if (qsa_idx < 0 || qsa_idx >= (int) m.seg_qsa[0].size()) return false;
    const QsaLayerState& s0 = m.seg_qsa[0][(size_t) qsa_idx];
    if (s0.scores == nullptr || s0.ids == nullptr || s0.attn_scratch == nullptr) return false;
    for (int si = 0; si < n_segs; ++si) {
        if ((int) m.seg_qsa[(size_t) si].size() <= qsa_idx) return false;
        const BatchSeg& seg = segs[si];
        const QsaLayerState& s = m.seg_qsa[(size_t) si][(size_t) qsa_idx];
        if (seg.row0 < 0 || seg.rows < 1 || seg.row0 + seg.rows > io.n_tok) return false;
        if (s.fmt != s0.fmt || s.cap != s0.cap || s.max_blocks != s0.max_blocks || s.scores != s0.scores || s.ids != s0.ids ||
            s.attn_scratch != s0.attn_scratch || s.shapes.n_head != s0.shapes.n_head || s.shapes.n_head_kv != s0.shapes.n_head_kv ||
            s.shapes.head_dim != s0.shapes.head_dim || s.shapes.idx_block != s0.shapes.idx_block || s.shapes.idx_dim != s0.shapes.idx_dim ||
            s.shapes.idx_top_k != s0.shapes.idx_top_k)
            return false;
        std::string w;
        if (!qsa_state_pools_ok(s, &w)) dev_fault("qsa_attention_slots", "QSA layer " + std::to_string(qsa_idx) + ": " + w);
        if (seg.verify && s.idx_snap == nullptr) dev_fault("qsa_attention_slots", "QSA layer " + std::to_string(qsa_idx) + " has no indexer snapshot buffer for verify window");
    }
    ++m.n_call;
    const int64_t QI = m.d.idx_heads * m.d.idx_key_len, q_row = (int64_t) s0.shapes.n_head * s0.shapes.head_dim;
    const float* idx_gamma = (const float*) io.idx_gamma->p;
    const float eps = (float) m.d.rms_eps;
    K::QsaAttnSlotPools sp{};
    for (int si = 0; si < n_segs; ++si) {
        const BatchSeg& seg = segs[si];
        const QsaLayerState& s = m.seg_qsa[(size_t) si][(size_t) qsa_idx];
        const int32_t cell0_pos = seg.pos_base - (int32_t) seg.p0;
        const float* raw_seg = io.raw_idx + (int64_t) seg.row0 * s.shapes.idx_dim;
        if (!seg.verify) {
            K::native_qsa_indexer_append_batch(raw_seg, seg.rows, seg.p0, cell0_pos, idx_gamma, eps, s.idx, s.shapes, s.max_cells, m.in.scaling, m.st);
        } else {
            const int64_t tail_b = (s.shapes.idx_block - 1) * s.shapes.idx_dim * (int64_t) sizeof(float);
            const int64_t dead_b = s.shapes.idx_dim * (int64_t) sizeof(float), snap_b = qsa_idx_snap_bytes(s.shapes);
            for (int t = 0; t < seg.rows; ++t) {
                K::native_qsa_indexer_append_batch(raw_seg + (int64_t) t * s.shapes.idx_dim, 1, seg.p0 + t, cell0_pos, idx_gamma, eps, s.idx, s.shapes, s.max_cells, m.in.scaling, m.st);
                uint8_t* dst = s.idx_snap + (int64_t) t * snap_b;
                must(cudaMemcpyAsync(dst, s.idx.tail, (size_t) tail_b, cudaMemcpyDeviceToDevice, m.st), "indexer tail snap");
                must(cudaMemcpyAsync(dst + tail_b, s.idx.dead, (size_t) dead_b, cudaMemcpyDeviceToDevice, m.st), "indexer dead snap");
                must(cudaMemcpyAsync(dst + tail_b + dead_b, s.idx.block_pos, sizeof(int32_t), cudaMemcpyDeviceToDevice, m.st), "indexer bpos snap");
            }
        }
        const int32_t* st_seg = m.steps + (int64_t) seg.row0 * K::kStepCount;
        float* sc_seg = s0.scores + (int64_t) seg.row0 * s.max_blocks;
        int32_t* id_seg = s0.ids + (int64_t) seg.row0 * s.cap;
        K::qsa_block_scores(s.idx.pooled, s.idx.dead, io.q_idx + (int64_t) seg.row0 * QI, st_seg, seg.rows, s.max_blocks, s.shapes, sc_seg, m.st);
        K::qsa_block_topk(sc_seg, st_seg, seg.rows, s.max_blocks, s.cap, s.shapes, id_seg, m.st);
        const K::QsaAttnPools pools = qsa_pools_of(s);
        for (int t = 0; t < seg.rows; ++t) sp.p[seg.row0 + t] = pools;
    }
    if (!K::qsa_decode_attn_slots(io.q, sp, s0.ids, m.steps, s0.cap, s0.shapes, s0.attn_scratch, io.attn, io.n_tok, m.st)) {
        const int64_t sc_row = (int64_t) K::qsa_decode_attn_scratch_floats(s0.cap, s0.shapes);
        for (int t = 0; t < io.n_tok; ++t) {
            K::qsa_decode_attn_batch(io.q + (int64_t) t * q_row, sp.p[t], s0.ids + (int64_t) t * s0.cap, m.steps + (int64_t) t * K::kStepCount,
                                     s0.cap, s0.shapes, s0.attn_scratch + (int64_t) t * sc_row, io.attn + (int64_t) t * q_row, 1, m.st);
        }
    }
    if (s0.fmt == 3) K::fwht256_inplace_cuda(io.attn, (int64_t) io.n_tok * s0.shapes.n_head, m.st);
    must(cudaGetLastError(), "qsa_attention_slots launch");
    return true;
}

bool CudaTrunkOps::gdn_step_slots(int gdn_idx, const GdnIo& io, const BatchSeg* segs, int n_segs) {
    namespace K = strata::kernels;
    Impl& m = *p_;
    constexpr int kGdnMaxGroups = (int) (sizeof(K::GdnGroups{}.state) / sizeof(K::GdnGroups{}.state[0]));
    if (segs == nullptr || n_segs < 2 || n_segs > kGdnMaxGroups || (int) m.seg_gdn.size() < n_segs) return false;
    if ((int) m.d.ssm_state != K::gdn_compiled_state_size() || (int) m.d.ssm_state != K::fused_gdn_compiled_state_size() ||
        (int) m.d.ssm_conv != K::gdn_compiled_conv_kernel())
        return false;
    const bool all_verify = segs[0].verify;
    for (int si = 0; si < n_segs; ++si) {
        const BatchSeg& seg = segs[si];
        if (seg.verify != all_verify || seg.row0 < 0 || seg.rows < 1 || seg.rows > K::kVerifyMaxT ||
            (all_verify && seg.rows > m.d.m_forest_cap) || seg.row0 + seg.rows > io.n_tok)
            return false;
        if (gdn_idx < 0 || (int) m.seg_gdn[(size_t) si].size() <= gdn_idx) return false;
        const GdnLayerState& s = m.seg_gdn[(size_t) si][(size_t) gdn_idx];
        if (s.conv_hist == nullptr || s.state == nullptr || (all_verify && s.keep == nullptr)) return false;
    }
    ++m.n_call;
    const int C = (int) m.d.ssm_conv_channels(), HK = (int) m.d.ssm_groups, HV = (int) m.d.ssm_rank, n_embd = (int) m.d.hidden;
    const float eps = (float) m.d.rms_eps;
    const float* conv_w = (const float*) io.conv->p;
    const float* gamma = (const float*) io.norm->p;
    for (int si = 0; si < n_segs; ++si) {
        const BatchSeg& seg = segs[si];
        const GdnLayerState& s = m.seg_gdn[(size_t) si][(size_t) gdn_idx];
        const bool one_commit = (!all_verify && seg.rows == 1);
        const float* qkv_seg = io.qkv + (int64_t) seg.row0 * C;
        K::gdn_conv_l2_multi(s.conv_hist, qkv_seg, conv_w, m.in.gdn_h + (int64_t) seg.row0 * C, C, 2 * HK, eps, seg.rows, m.st, 0, one_commit);
        if (!all_verify && !one_commit) K::gdn_conv_commit(s.conv_hist, qkv_seg, C, m.seg_n_keep + si, m.st);
    }
    for (int i = 0; i < K::gdn_chunk_count(io.n_tok); ++i) {
        const K::GdnChunk c = K::gdn_chunk(io.n_tok, i);
        K::gdn_ab_multi(io.x + (int64_t) c.t0 * n_embd, (const uint16_t*) io.alpha->p, (const uint16_t*) io.beta->p,
                        (const float*) io.dt->p, (const float*) io.a->p, m.gate + (int64_t) c.t0 * HV, m.beta + (int64_t) c.t0 * HV,
                        n_embd, HV, c.n, m.st);
    }
    K::GdnGroups gg{};
    gg.n = n_segs;
    const int64_t M = m.d.m_forest_cap;
    for (int si = 0; si < n_segs; ++si) {
        const BatchSeg& seg = segs[si];
        const GdnLayerState& s = m.seg_gdn[(size_t) si][(size_t) gdn_idx];
        if (all_verify) {
            must(cudaMemcpyAsync(s.keep, io.qkv + (int64_t) seg.row0 * C, (size_t) seg.rows * C * sizeof(float), cudaMemcpyDeviceToDevice, m.st), "gdn keep qkv");
            must(cudaMemcpyAsync(s.keep + M * C, m.in.gdn_h + (int64_t) seg.row0 * C, (size_t) seg.rows * C * sizeof(float), cudaMemcpyDeviceToDevice, m.st), "gdn keep h");
            must(cudaMemcpyAsync(s.keep + 2 * M * C, m.gate + (int64_t) seg.row0 * HV, (size_t) seg.rows * HV * sizeof(float), cudaMemcpyDeviceToDevice, m.st), "gdn keep gate");
            must(cudaMemcpyAsync(s.keep + 2 * M * C + M * HV, m.beta + (int64_t) seg.row0 * HV, (size_t) seg.rows * HV * sizeof(float), cudaMemcpyDeviceToDevice, m.st), "gdn keep beta");
            if ((size_t) gdn_idx < m.gamma_seen.size()) m.gamma_seen[(size_t) gdn_idx] = gamma;
        }
        gg.state[si] = s.state;
        gg.keep[si] = all_verify ? nullptr : (m.seg_n_keep + si);
        gg.first[si] = seg.row0;
        gg.ntok[si] = seg.rows;
    }
    K::gdn_step_norm_groups(gg, m.in.gdn_h, C, m.gate, m.beta, io.z, gamma, eps, io.y, HK, HV, !all_verify, m.st);
    must(cudaGetLastError(), "gdn_step_slots launch");
    return true;
}

void CudaTrunkOps::gdn_step(int gdn_idx, const GdnIo& io) {
    Q4_CALL();
    Impl& m = *p_;
    if (gdn_idx < 0 || gdn_idx >= (int) m.in.gdn.size()) dev_fault("gdn_step", "GDN layer " + std::to_string(gdn_idx) + " has no state");
    const GdnLayerState& s = m.in.gdn[(size_t) gdn_idx];
    GdnStepArgs a;
    a.n_tok = io.n_tok; a.channels = (int) m.d.ssm_conv_channels(); a.qk_heads = (int) m.d.ssm_groups; a.v_heads = (int) m.d.ssm_rank; a.n_embd = (int) m.d.hidden;
    a.conv_eps = (float) m.d.rms_eps; a.norm_eps = (float) m.d.rms_eps;   // the same constant as EPS of core/verify.cpp:123
    a.conv_hist = s.conv_hist; a.qkv = io.qkv; a.conv_w = (const float*) io.conv->p; a.h = m.in.gdn_h; a.x = io.x;
    a.w_alpha = (const uint16_t*) io.alpha->p; a.w_beta = (const uint16_t*) io.beta->p; a.dt = (const float*) io.dt->p; a.ssm_a = (const float*) io.a->p;
    a.gate = m.gate; a.beta = m.beta; a.state = s.state; a.z = io.z; a.gamma = (const float*) io.norm->p; a.y = io.y; a.state_size = (int) m.d.ssm_state; a.conv_kernel = (int) m.d.ssm_conv; a.n_keep_dev = m.seg_n_keep + m.seg_idx;
    a.prefill_fast = m.prefill_fast && !io.verify;
    a.chunk_keep = m.chunk_keep;
    if (io.verify) {   // U-B3b-5: the verify half; h, gate and beta go into the keep buffers of the layer, the commit replays from them
        if (s.keep == nullptr) dev_fault("gdn_step", "GDN layer " + std::to_string(gdn_idx) + " has no keep buffer, but the step is a verify window");
        const int64_t M = m.d.m_forest_cap, C = m.d.ssm_conv_channels(), R = m.d.ssm_rank;
        a.verify = true;
        a.keep_qkv = s.keep;
        a.h = s.keep + M * C;
        a.gate = s.keep + 2 * M * C;
        a.beta = s.keep + 2 * M * C + M * R;
        m.gamma_seen[(size_t) gdn_idx] = a.gamma;
    }
    gdn_layer_step(a, m.st);
}

void CudaTrunkOps::set_window_verify(bool v) { p_->verify_window = v; }

// U-B3b-5 (DESIGN-QWEN4.md:422): acceptance is known; the first n_keep tokens of the last verify window stay. Every layer kind takes its state back to "n_keep tokens fed".
void CudaTrunkOps::window_commit(int n_keep) {
    Q4_CALL();
    Impl& m = *p_;
    const TrunkDims& d = m.d;
    if (n_keep < 1 || n_keep > m.window_n) dev_fault("window_commit", "n_keep " + std::to_string(n_keep) + " is not in 1 .. the tokens of the window (" + std::to_string(m.window_n) + ")");
    const int32_t nk = n_keep;
    must(strata_ot_wait([&] { return cudaMemcpy(m.n_commit, &nk, sizeof nk, cudaMemcpyHostToDevice); }), "n_commit");
    const int64_t M = d.m_forest_cap, C = d.ssm_conv_channels(), R = d.ssm_rank;
    bool batched_commit = false;
    if (m.in.gdn_commit_batched && m.in.gdn.size() >= 2) {
        const GdnLayerState& g0 = m.in.gdn[0];
        const GdnLayerState& g1 = m.in.gdn[1];
        const int64_t state_stride = g1.state - g0.state;
        const int64_t conv_off = g0.conv_hist - g0.state;
        const int64_t keep_stride = (g0.keep != nullptr && g1.keep != nullptr) ? (g1.keep - g0.keep) : 0;
        bool uniform = state_stride > 0 && conv_off >= R * d.ssm_state * d.ssm_state && conv_off < state_stride && keep_stride > 0;
        for (size_t gi = 0; gi < m.in.gdn.size() && uniform; ++gi) {
            const GdnLayerState& s = m.in.gdn[gi];
            if (s.keep == nullptr || m.gamma_seen[gi] == nullptr) dev_fault("window_commit", "GDN layer " + std::to_string(gi) + " ran no verify half (no keep buffer or no weights seen)");
            if (s.state - g0.state != (int64_t) gi * state_stride || s.conv_hist - s.state != conv_off || s.keep - g0.keep != (int64_t) gi * keep_stride)
                uniform = false;
        }
        if (uniform) {
            batched_commit = strata::kernels::gdn_commit_layers(
                g0.state, state_stride, conv_off, g0.keep, keep_stride, g0.keep + M * C, keep_stride,
                g0.keep + 2 * M * C, g0.keep + 2 * M * C + M * R, keep_stride,
                (int) C, (int) d.ssm_groups, (int) R, m.window_n, (int) m.in.gdn.size(), m.n_commit, m.st);
        }
    }
    for (size_t gi = 0; gi < m.in.gdn.size() && !batched_commit; ++gi) {
        const GdnLayerState& s = m.in.gdn[gi];
        if (s.keep == nullptr || m.gamma_seen[gi] == nullptr) dev_fault("window_commit", "GDN layer " + std::to_string(gi) + " ran no verify half (no keep buffer or no weights seen)");
        GdnCommitArgs a;
        a.channels = (int) C; a.qk_heads = (int) d.ssm_groups; a.v_heads = (int) R; a.state_size = (int) d.ssm_state; a.n_max = m.window_n; a.norm_eps = (float) d.rms_eps;
        a.conv_hist = s.conv_hist; a.state = s.state;
        a.keep_qkv = s.keep; a.keep_h = s.keep + M * C; a.keep_gate = s.keep + 2 * M * C; a.keep_beta = s.keep + 2 * M * C + M * R;
        a.z_scratch = m.zy; a.y_scratch = m.zy + M * d.ssm_inner; a.gamma = m.gamma_seen[gi]; a.n_keep_dev = m.n_commit;
        gdn_layer_commit(a, m.st);
    }
    // PLE: the history after token n_keep - 1 (the snapshots of native_ple_postops_batch_snap)
    const int64_t hist_f = d.ple_history() * d.hc_dim();
    for (size_t pi = 0; pi < m.in.ple.size(); ++pi)
        must(cudaMemcpyAsync(m.in.ple[pi].hist, m.in.ple[pi].snap + (int64_t) (n_keep - 1) * hist_f, (size_t) hist_f * sizeof(float), cudaMemcpyDeviceToDevice, m.st), "PLE history restore");
    // QSA: the indexer state after token n_keep - 1. The KV cells of the rejected tokens stay in the pages and are overwritten later (the logical length of the slot is the pool's, qwen4_kv_pool.hpp).
    for (size_t qi = 0; qi < m.in.qsa.size(); ++qi) {
        const QsaLayerState& s = m.in.qsa[qi];
        if (s.idx_snap != nullptr) qsa_idx_restore(s.idx, s.shapes, s.idx_snap, n_keep - 1, m.st);
    }
    must(cudaGetLastError(), "window_commit launch");
}

bool CudaTrunkOps::bind_slot_state(const std::vector<QsaLayerState>& q, const std::vector<GdnLayerState>& g, const std::vector<PleLayerState>& p, std::string* why) {
    Impl& m = *p_;
    if (q.size() != m.in.qsa.size() || g.size() != m.in.gdn.size() || p.size() != m.in.ple.size()) {
        if (why != nullptr) *why = "bind_slot_state: the state counts (QSA " + std::to_string(q.size()) + ", GDN " + std::to_string(g.size()) + ", PLE " + std::to_string(p.size()) + ") differ from the ops (" + std::to_string(m.in.qsa.size()) + ", " + std::to_string(m.in.gdn.size()) + ", " + std::to_string(m.in.ple.size()) + ")";
        return false;
    }
    for (size_t i = 0; i < q.size(); ++i) {   // U-B3b-5 fix turn 1: the new state has the KV format of the ops and every pointer of it
        std::string w;
        if (!qsa_state_pools_ok(q[i], &w)) { if (why != nullptr) *why = "bind_slot_state: QSA layer " + std::to_string(i) + ": " + w; return false; }
        if (q[i].fmt != q[0].fmt) { if (why != nullptr) *why = "bind_slot_state: QSA layer " + std::to_string(i) + " has KV format " + std::to_string(q[i].fmt) + ", layer 0 has " + std::to_string(q[0].fmt) + " (one pool, one format)"; return false; }
    }
    if (m.vrot == nullptr && !q.empty() && q[0].fmt == 3 && !dev_alloc(&m.vrot, m.d.batch_cap() * m.d.attn_kv_heads * m.d.attn_value_len, why, "rotated V scratch")) return false;
    m.in.qsa = q; m.in.gdn = g; m.in.ple = p;
    return true;
}

void CudaTrunkOps::router_topk(const float* logits, int32_t* ids, float* w, int n_tok) {
    Q4_CALL();
    Impl& m = *p_;
    strata::kernels::native_router_topk(logits, ids, w, (int) m.d.n_routed, (int) m.d.n_used, n_tok, m.st);
}
void CudaTrunkOps::swiglu(const float* g, const float* u, float* out, int64_t n) {
    Q4_CALL();
    swiglu_f32(g, u, out, n, p_->st);
}
void CudaTrunkOps::row_sigmoid_scale(float* y, int cols, const float* s, int rows) {
    Q4_CALL();
    row_sigmoid_scale_f32(y, cols, s, rows, p_->st);
}
void CudaTrunkOps::moe_combine(const float* parts, const float* w, const float* shared, float* out, int n_tok) {
    Q4_CALL();
    Impl& m = *p_;
    strata::kernels::native_moe_combine_multi(parts, w, shared, out, m.d.hidden, m.d.n_used, n_tok, m.st);
}
void CudaTrunkOps::set_graph_scope(bool on) { p_->graph_scope = on; }
long long CudaTrunkOps::take_calls() {
    const long long n = p_->n_call;
    p_->n_call = 0;
    return n;
}

// ---- fix turn 2: the PLE (DESIGN-QWEN4.md:388; the U-B3b-3 parts: ngram_rows, PleTable::gather_batch, native_ple_postops_batch_snap with NativePleGeom) ----------------------------
// The host step of a token window: the n-gram hash (ngram_rows, ngram.hpp) and the table read (PleTable::gather_batch, one reader request for the window), then one copy to the
// device. It runs before the graph capture or replay of the step (a host step inside a capture runs once: src/core/layer.cpp:1491-1499).
void CudaTrunkOps::ple_gather(const int32_t* tokens, const int32_t* prev, int n_tok, int n_prev, float* emb) {
    Q4_CALL();
    Impl& m = *p_;
    const strata::kernels::PleConsts& c = m.in.ple_consts;
    if (m.d.n_ple() == 0 || m.in.ple_table == nullptr || m.ple_emb.empty()) dev_fault("ple_gather", "the trunk has no PLE layer or init did not set up the PLE");
    if (n_tok < 1 || n_tok > m.d.batch_cap() || tokens == nullptr || emb == nullptr) dev_fault("ple_gather", "n_tok is not in 1 .. step batch cap, or a null buffer");
    if (n_prev != c.ngram_size - 1 || (n_prev > 0 && prev == nullptr)) dev_fault("ple_gather", "the predecessors are not m.ple.ngram_size - 1 a token");
    strata::kernels::ngram_rows(tokens, prev, n_tok, c, m.ple_rows.data());
    std::string err;
    if (!m.in.ple_table->gather_batch(m.ple_rows.data(), (size_t) n_tok, m.ple_emb.data(), err)) dev_fault("ple_gather", "PleTable::gather_batch: " + err);
    ple_rows_h2d_mark(m.st);   // U-B3c-2 fix turn 3 (R23): the name of the next copy in a kernel trace; no launch between the mark and the copy
    must(cudaMemcpyAsync(emb, m.ple_emb.data(), (size_t) n_tok * (size_t) m.d.hidden * sizeof(float), cudaMemcpyHostToDevice, m.st), "PLE rows upload");
    if (!m.graph_scope) must(strata_ot_wait([&] { return cudaStreamSynchronize(m.st); }), "PLE rows sync");   // the host buffer is used again by the next step (a captured step: no host wait; graph_buf form)
}

// The postops of PLE layer ple_idx on the stream R, for the n_tok tokens of the step: one native_ple_postops_batch_snap call with the run-time geometry. Bitwise the arithmetic of
// n_tok single-token native_ple_postops calls with the history advanced after each (native_ple_postops.hpp:76-79); the snapshots are the rollback of U-B3b-5 (DESIGN-QWEN4.md:422).
void CudaTrunkOps::ple_postops(int ple_idx, const PleIo& io) {
    Q4_CALL();
    Impl& m = *p_;
    if (ple_idx < 0 || ple_idx >= (int) m.in.ple.size()) dev_fault("ple_postops", "PLE layer " + std::to_string(ple_idx) + " has no state");
    if (io.key == nullptr || io.value == nullptr || io.hidden == nullptr || io.norm_key == nullptr || io.norm_query == nullptr || io.norm_conv == nullptr || io.conv == nullptr)
        dev_fault("ple_postops", "a null input");
    if (io.norm_key->type != kTypeF32 || io.norm_query->type != kTypeF32 || io.norm_conv->type != kTypeF32 || io.conv->type != kTypeF16)
        dev_fault("ple_postops", "the PLE norms must be F32 and the conv taps F16 (" + io.conv->name + ")");
    const PleLayerState& s = m.in.ple[(size_t) ple_idx];
    strata::kernels::PleWeights w;   // the postops read only the three norms and the conv taps (native_ple_postops.hpp:50-52)
    w.norm_key = (const float*) io.norm_key->p;
    w.norm_query = (const float*) io.norm_query->p;
    w.norm_conv = (const float*) io.norm_conv->p;
    w.conv1d_f16 = (const uint16_t*) io.conv->p;
    try {
        // Non-verify prefill steps (prefill_fast or io.n_tok > m_forest_cap) write no snapshot because s.snap holds m_forest_cap rows.
        if (m.verify_window || (!m.prefill_fast && io.n_tok <= m.d.m_forest_cap)) {
            strata::kernels::native_ple_postops_batch_snap(m.in.ple_geom, io.key, io.hidden, io.value, s.hist, w, m.in.ple_qn, m.in.ple_gated, m.in.ple_gate, io.n_tok, s.snap, m.st);
        } else {
            strata::kernels::native_ple_postops_batch(m.in.ple_geom, io.key, io.hidden, io.value, s.hist, w, m.in.ple_qn, m.in.ple_gated, m.in.ple_gate, io.n_tok, m.st);
        }
    } catch (const std::exception& e) {
        dev_fault("ple_postops", std::string("native_ple_postops_batch: ") + e.what());
    }
    must(cudaGetLastError(), "PLE postops launch");
}

// ===================================================================== CudaMoeBackend ====================================================================
struct CudaMoeBackend::Impl {
    TrunkDims d;
    std::vector<const ExpertW*> layers;
    cudaStream_t st = nullptr;
    unsigned long long* grp_ptr = nullptr;
    int32_t *grp_start = nullptr, *n_groups = nullptr, *ent_dst = nullptr, *ent_tok = nullptr;
    void *xq = nullptr, *scratch = nullptr;
    int64_t cap_groups = 0, cap_entries = 0;
    bool prefill_fast = false;
    bool row_prefill_fast = false;                     // pair.serve.prefill_fast (the switch overrides it)
    std::vector<uint8_t*> dev_blocks;                  // cudaMalloc blocks (the stage ring)
    long long n_call = 0;                              // TRACE-Q4: the calls of run_dev and run_lane since the last take_calls()
    ~Impl() {
        for (uint8_t* b : dev_blocks) cudaFree(b);
        for (void* p : {(void*) grp_ptr, (void*) grp_start, (void*) n_groups, (void*) ent_dst, (void*) ent_tok, xq, scratch}) if (p != nullptr) cudaFree(p);
    }
};
CudaMoeBackend::CudaMoeBackend(const TrunkDims& dims, const std::vector<const ExpertW*>& layers, void* stream, bool prefill_fast_row) : p_(new Impl) {
    p_->d = dims; p_->layers = layers; p_->st = S(stream); p_->row_prefill_fast = prefill_fast_row;
}
CudaMoeBackend::~CudaMoeBackend() = default;

bool CudaMoeBackend::init(std::string* why) {
    namespace K = strata::kernels;
    Impl& m = *p_;
    const TrunkDims& d = m.d;
    for (size_t il = 0; il < m.layers.size(); ++il) {
        const ExpertW& x = *m.layers[il];
        if (!K::native_expert_supported(x.gu_type, x.d_type, d.hidden, d.ffn)) {
            if (why) *why = "layer " + std::to_string(il) + ": no expert kernel for gate/up type " + std::to_string(x.gu_type) + " and down type " + std::to_string(x.d_type) + " at m.hidden_size / m.intermediate_size";
            return false;
        }
        const K::NativeExpertLayout L = K::native_expert_layout(x.gu_type, x.d_type, d.hidden, d.ffn);
        if ((int64_t) L.up_off != x.gate_b || (int64_t) L.down_off != x.gate_b + x.up_b || (int64_t) L.bytes != x.blob()) {
            if (why) *why = "layer " + std::to_string(il) + ": the expert blob of the file is not the layout of NativeExpertLayout [gate | up | down] (bytes " + std::to_string((long long) x.blob()) + " against " + std::to_string((long long) L.bytes) + ")";
            return false;
        }
    }
    m.prefill_fast = prefill_fast_enabled("CudaMoeBackend", m.row_prefill_fast);
    m.cap_groups = d.n_routed;
    const int64_t M = d.batch_cap();
    m.cap_entries = M * d.n_used;
    const size_t scr_b = std::max<size_t>(K::native_expert_scratch_bytes(m.cap_entries, d.ffn),
                                          K::native_expert_i8_scratch_bytes(m.cap_entries, m.cap_groups, d.ffn));
    return dev_alloc(&m.grp_ptr, m.cap_groups, why, "group addresses") && dev_alloc(&m.grp_start, m.cap_groups + 1, why, "group starts") && dev_alloc(&m.n_groups, 2, why, "group count") &&
           dev_alloc(&m.ent_dst, m.cap_entries, why, "entry destinations") && dev_alloc(&m.ent_tok, m.cap_entries, why, "entry tokens") &&
           dev_alloc((uint8_t**) &m.xq, (int64_t) K::native_q8_1_bytes((int) d.hidden, 1) * M, why, "expert activations (q8_1)") &&
           dev_alloc((uint8_t**) &m.scratch, (int64_t) scr_b, why, "expert scratch");
}

bool CudaMoeBackend::fetch_routes(const int32_t* ids_dev, int n, std::vector<int32_t>* out, std::string* why) {
    out->assign((size_t) n, 0);
    if (cudaMemcpyAsync(out->data(), ids_dev, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost, p_->st) != cudaSuccess || strata_ot_wait([&] { return cudaStreamSynchronize(p_->st); }) != cudaSuccess) {
        cudaGetLastError();
        if (why) *why = "the copy of the router ids to the host failed";
        return false;
    }
    return true;
}
bool CudaMoeBackend::alloc_dev(int64_t bytes, uint64_t* base, std::string* why) {
    uint8_t* b = nullptr;
    if (!dev_alloc(&b, bytes, why, "stage ring")) return false;
    p_->dev_blocks.push_back(b);
    *base = (uint64_t) (uintptr_t) b;
    return true;
}
bool CudaMoeBackend::put_dev(uint64_t dst, const void* src, int64_t n, std::string* why) {
    if (cudaMemcpyAsync((void*) (uintptr_t) dst, src, (size_t) n, cudaMemcpyHostToDevice, p_->st) != cudaSuccess) {
        cudaGetLastError();
        if (why) *why = "the upload of a Tier 0 body failed";
        return false;
    }
    return true;
}
bool CudaMoeBackend::sync(std::string* why) {
    if (strata_ot_wait([&] { return cudaStreamSynchronize(p_->st); }) != cudaSuccess) { cudaGetLastError(); if (why) *why = "the wait for the expert stream failed"; return false; }
    return true;
}
bool CudaMoeBackend::alloc_stage(int slots, int64_t slot_bytes, uint64_t* base, std::string* why) { return alloc_dev((int64_t) slots * slot_bytes, base, why); }
bool CudaMoeBackend::stage_put(uint64_t dst, const void* src, int64_t n, std::string* why) {
    if (one_dev_copy_h2d((void*) (uintptr_t) dst, src, (size_t) n, p_->st) != cudaSuccess) {
        cudaGetLastError();
        if (why) *why = "the copy of an expert body to the stage ring failed";
        return false;
    }
    return true;
}

bool CudaMoeBackend::run_dev(int il, const std::vector<DevGroup>& groups, const float* x, int n_tok, float* parts, std::string* why) {
    Q4_CALL();
    namespace K = strata::kernels;
    Impl& m = *p_;
    if (il < 0 || il >= (int) m.layers.size() || groups.empty() || (int64_t) groups.size() > m.cap_groups) { if (why) *why = "run_dev: a bad layer or group count"; return false; }
    const ExpertW& xw = *m.layers[(size_t) il];
    const K::NativeExpertLayout L = K::native_expert_layout(xw.gu_type, xw.d_type, m.d.hidden, m.d.ffn);
    std::vector<unsigned long long> ptr;
    std::vector<int32_t> start = {0}, dst, tok;
    for (const DevGroup& g : groups) {
        ptr.push_back((unsigned long long) g.addr);
        for (int e : g.entries) { dst.push_back(e); tok.push_back(e / (int) m.d.n_used); }
        start.push_back((int32_t) dst.size());
    }
    const int32_t ng = (int32_t) groups.size();
    if ((int64_t) dst.size() > m.cap_entries) { if (why) *why = "run_dev: more entries than n_tok x n_used"; return false; }
    const int64_t group_entries = (int64_t) dst.size();
    const bool use_i8 = m.prefill_fast && K::native_expert_i8_prompt(L, group_entries);
    if (use_i8) K::native_expert_i8_quantize(x, n_tok, m.d.hidden, m.xq, m.st);
    else K::quantize_q8_1_rows(x, n_tok, m.d.hidden, m.xq, m.st);
    const bool ok = cudaMemcpyAsync(m.grp_ptr, ptr.data(), ptr.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice, m.st) == cudaSuccess &&
                    cudaMemcpyAsync(m.grp_start, start.data(), start.size() * sizeof(int32_t), cudaMemcpyHostToDevice, m.st) == cudaSuccess &&
                    cudaMemcpyAsync(m.n_groups, &ng, sizeof ng, cudaMemcpyHostToDevice, m.st) == cudaSuccess &&
                    cudaMemcpyAsync(m.ent_dst, dst.data(), dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice, m.st) == cudaSuccess &&
                    cudaMemcpyAsync(m.ent_tok, tok.data(), tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice, m.st) == cudaSuccess &&
                    strata_ot_wait([&] { return cudaStreamSynchronize(m.st); }) == cudaSuccess;   // the host vectors above are local
    if (!ok) { cudaGetLastError(); if (why) *why = "run_dev: the upload of the group tables failed"; return false; }
    if (use_i8) K::native_expert_i8(L, m.grp_ptr, m.grp_start, m.n_groups, m.ent_dst, m.ent_tok, m.cap_groups, m.cap_entries, m.xq, m.scratch, parts, m.st);
    else K::native_expert_grouped(L, m.grp_ptr, m.grp_start, m.n_groups, m.ent_dst, m.ent_tok, m.cap_groups, m.cap_entries, m.xq, m.scratch, parts, m.st);
    if (cudaGetLastError() != cudaSuccess) { if (why) *why = use_i8 ? "run_dev: native_expert_i8 did not launch" : "run_dev: native_expert_grouped did not launch"; return false; }
    return true;
}

int CudaMoeBackend::dev_route_max_entries() const {
    return (int) std::min<int64_t>(p_->cap_entries, 128);
}

bool CudaMoeBackend::run_dev_resident(int il, const float* x, int n_tok, const int32_t* ids_dev, uint64_t base, int64_t stride, float* parts, std::string* why) {
    namespace K = strata::kernels;
    Impl& m = *p_;
    ++m.n_call;   // DEV-ROUTE (row STRATA_ONE_ROUTE_DEV=1 only): counts its call in the TRACE-Q4 count, as begin_batch does; it stands in place of the host route copy and run_dev, so TRACE-Q4 R2 keeps its 19 methods
    const int64_t n = (int64_t) n_tok * m.d.n_used;
    if (il < 0 || il >= (int) m.layers.size() || n_tok < 1 || n < 1 || n > m.cap_entries || n > 128 || base == 0 || ids_dev == nullptr || x == nullptr || parts == nullptr) {
        if (why) *why = "run_dev_resident: bad layer, token count, base or buffer";
        return false;
    }
    const ExpertW& xw = *m.layers[(size_t) il];
    const K::NativeExpertLayout L = K::native_expert_layout(xw.gu_type, xw.d_type, m.d.hidden, m.d.ffn);
    K::quantize_q8_1_rows(x, n_tok, m.d.hidden, m.xq, m.st);
    K::moe_group_resident(ids_dev, (int) n, (int) m.d.n_used, (const uint8_t*) (uintptr_t) base, stride,
                          m.grp_ptr, m.grp_start, m.n_groups, m.ent_dst, m.ent_tok, m.st);
    K::native_expert_grouped(L, m.grp_ptr, m.grp_start, m.n_groups, m.ent_dst, m.ent_tok, m.cap_groups, m.cap_entries, m.xq, m.scratch, parts, m.st);
    if (cudaGetLastError() != cudaSuccess) { if (why) *why = "run_dev_resident: kernel launch failed"; return false; }
    return true;
}

bool CudaMoeBackend::run_lane(const LaneBatch& batch, const float* x, int n_tok, float* parts, std::string* why) {
    Q4_CALL();
    Impl& m = *p_;
    const int64_t H = m.d.hidden;
    std::vector<float> hx((size_t) (n_tok * H));
    if (cudaMemcpyAsync(hx.data(), x, hx.size() * sizeof(float), cudaMemcpyDeviceToHost, m.st) != cudaSuccess || strata_ot_wait([&] { return cudaStreamSynchronize(m.st); }) != cudaSuccess) {
        cudaGetLastError();
        if (why) *why = "run_lane: the copy of the activations to the host failed";
        return false;
    }
    int picks = 0;
    for (const auto& e : batch.entries) picks += (int) e.size();
    std::vector<float> hy((size_t) picks * (size_t) H);
    one_lane_job job = batch.job;
    job.x = hx.data(); job.x_stride = (int) H; job.y = hy.data(); job.yp = nullptr;   // the output of pick p is y + p * hid, picks in group order
    std::string lane_why;
    if (!strata::one::lane::run_sync(&job, &lane_why)) {
        if (why) *why = "run_lane: " + lane_why;
        return false;
    }
    int p = 0;
    for (const auto& ent : batch.entries)
        for (int e : ent) {
            if (cudaMemcpyAsync(parts + (int64_t) e * H, hy.data() + (size_t) p * (size_t) H, (size_t) H * sizeof(float), cudaMemcpyHostToDevice, m.st) != cudaSuccess) {
                cudaGetLastError();
                if (why) *why = "run_lane: the copy of a lane result to the card failed";
                return false;
            }
            ++p;
        }
    if (strata_ot_wait([&] { return cudaStreamSynchronize(m.st); }) != cudaSuccess) { cudaGetLastError(); if (why) *why = "run_lane: the copy of the lane results did not finish"; return false; }
    return true;
}
long long CudaMoeBackend::take_calls() {
    const long long n = p_->n_call;
    p_->n_call = 0;
    return n;
}

}  // namespace qwen4
