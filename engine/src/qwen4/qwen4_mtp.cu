// qwen4_mtp.cu - U-B3b-5 (step B3b, DESIGN-QWEN4.md lines 404-438). ASD-STE100. CUDA C++17.
// The card side of the MTP block (qwen4_mtp.cuh):
//   (1) mtp_state_alloc: the MTP buffers (embedding rows, previous streams, the concatenated rows of nextn.eh_proj, the tap window, the chain and previous streams of each slot, the logits row) and the
//       verify KEEP buffers of the GDN layers (qkv, h, gate, beta of one window, for each slot and GDN layer).
//   (2) CudaMtpPrims: the primitives that TrunkOps does not have: the per-slot state bind, the embedding rows (iq_embed_rows), the per-stream RMSNorm, the concat and the argmax (qwen4_hc.cu).
// Unit Q-REMOVE removed the device KV of the old pool (kv_dev_*): the KV pages are the range of the core, the card state of a slot is KvCard (qwen4_family_mem.cu).
// The arithmetic runs in existing kernels (named at each call) and in the three kernels of qwen4_hc.cu (tested by the thread emulator, tests/one/b3b4cuda).
// STATUS: NOT compiled by nvcc and NOT run (no nvcc and no card on the desk). g++ -fsyntax-only (tests/one/b3b4cuda/run_syntax.sh) checks every call against the real headers and the CUDA stub.
// The card check q4-id-1 (d = 0, 2, 3, 4 at 64 then 512 tokens) is under CARD/BOX OWED in the report. No model or PC number: every size is TrunkDims (m.*) or an argument.
#define QWEN4_TRUNK_DEVICE 1
#define QWEN4_MTP_DEVICE 1
#include "qwen4/qwen4_mtp.cuh"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <unordered_map>

#include "strata/kernels/iq_kernels.hpp"

namespace qwen4 {
namespace {

// A cudaMalloc that the caller frees through `owned`; zero filled. false: `why` names the buffer.
bool dev_zero(void** p, int64_t bytes, std::vector<void*>* owned, int64_t* total, const char* name, std::string* why) {
    *p = nullptr;
    if (bytes <= 0) return true;
    if (cudaMalloc(p, (size_t) bytes) != cudaSuccess || cudaMemset(*p, 0, (size_t) bytes) != cudaSuccess) {
        cudaGetLastError();
        if (*p != nullptr) cudaFree(*p);
        *p = nullptr;
        if (why != nullptr) *why = std::string("cudaMalloc of ") + name + " (" + std::to_string((long long) bytes) + " bytes) failed";
        return false;
    }
    owned->push_back(*p);
    *total += bytes;
    return true;
}
[[noreturn]] void dev_fault(const char* what, const std::string& why) { trunk_fault(what, why); }
void must(cudaError_t e, const char* what) {
    if (e != cudaSuccess) dev_fault("CUDA", std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

// ===================================================================== (1) the MTP buffers ===================================================================
static std::vector<void*>& mtp_owned() {   // the blocks of mtp_state_alloc (one MtpDevice at a time in the engine; the list is freed by mtp_state_free)
    static std::vector<void*> v;
    return v;
}
bool mtp_state_alloc(const TrunkDims& d, int rows_cap, int max_slots, int win_cap, MtpDevice* out, std::string* why) {
    *out = MtpDevice();
    std::vector<void*> owned;
    int64_t total = 0;
    const int64_t F = (int64_t) sizeof(float), H = d.hc_dim(), E = d.hidden, R = rows_cap, S = max_slots, W = win_cap;
    if (rows_cap < 1 || max_slots < 1 || win_cap < 1) { if (why) *why = "mtp_state_alloc: rows_cap, max_slots and win_cap must be positive"; return false; }
    struct Item { float** dst; int64_t floats; const char* name; };
    MtpBufs& b = out->bufs;
    const TrunkPlan plan = trunk_plan(d);
    const int64_t n_gdn = n_gdn_layers(d);
    const Item items[] = {
        {&b.emb, R * E, "MTP emb"}, {&b.emb_n, R * E, "MTP emb_n"}, {&b.hprev, R * H, "MTP hprev"}, {&b.hprev_n, R * H, "MTP hprev_n"}, {&b.cat, R * d.hc_count * 2 * E, "MTP cat"},
        {&b.mixed_n, E, "MTP mixed_n"}, {&b.logits, d.vocab, "MTP logits"}, {&b.tap_win, S * W * H, "MTP tap window"}, {&b.chain, S * H, "MTP chain"}, {&b.prev, S * H, "MTP prev"},
        {&b.zero, H, "MTP zero row"}, {&out->gdn_keep, n_gdn * S * (plan.gdn_keep_b / F), "GDN keep buffers"},
    };
    for (const Item& it : items) {
        void* q = nullptr;
        if (!dev_zero(&q, it.floats * F, &owned, &total, it.name, why)) {
            for (void* p : owned) cudaFree(p);
            *out = MtpDevice();
            return false;
        }
        *it.dst = static_cast<float*>(q);
    }
    out->bytes = total;
    mtp_owned() = owned;
    return true;
}
void mtp_state_free(MtpDevice* m) {
    for (void* p : mtp_owned()) cudaFree(p);
    mtp_owned().clear();
    *m = MtpDevice();
}

// ===================================================================== (2) CudaMtpPrims =====================================================================
namespace {
std::unordered_map<const CudaMtpPrims*, int> g_res_cap;
}
CudaMtpPrims::~CudaMtpPrims() {
    g_res_cap.erase(this);
    if (res_dev_ != nullptr) cudaFree(res_dev_);
}
bool CudaMtpPrims::bind_slot(int slot, std::string* why) {
    if (!in_.bind) { if (why) *why = "CudaMtpPrims: no bind callback"; return false; }
    return in_.bind(slot, why);
}
bool CudaMtpPrims::embed(const int32_t* tok, int n, float* emb, std::string* why) {
    namespace K = strata::kernels;
    const HeadTensor* t = in_.embed;
    if (t == nullptr || t->host == nullptr || in_.tok_dev == nullptr || n < 1) { if (why) *why = "embed: no table, no token buffer or no tokens"; return false; }
    if (!K::embed_type_supported(t->type)) {
        if (why) *why = "embed: token_embd has the GGUF type " + std::to_string(t->type) + ", iq_embed_rows reads the i-quants and BF16 only (a host row reader for this type is owed)";
        return false;
    }
    if (t->n_in != in_.hidden) { if (why) *why = "embed: the row of token_embd is not m.hidden_size values"; return false; }
    for (int i = 0; i < n; ++i)
        if (tok[i] < 0 || tok[i] >= t->n_rows) { if (why) *why = "embed: token " + std::to_string(tok[i]) + " is outside the table"; return false; }
    if (strata_ot_wait([&] { return cudaMemcpy(in_.tok_dev, tok, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice); }) != cudaSuccess) { cudaGetLastError(); if (why) *why = "embed: the copy of the token ids failed"; return false; }
    K::iq_embed_rows(t->type, t->host, K::iq_row_bytes(t->type, t->n_in), in_.tok_dev, n, t->n_in, emb, in_.stream);
    if (cudaGetLastError() != cudaSuccess) { if (why) *why = "embed: iq_embed_rows failed"; return false; }
    return true;
}
void CudaMtpPrims::rms_norm_streams(const float* x, const Wt& gamma, float* out, int n_rows, int streams, int width) {
    if (gamma.p == nullptr || gamma.type != kTypeF32) dev_fault("rms_norm_streams", gamma.name + ": no weights, or not F32");
    rms_norm_streams_f32(x, static_cast<const float*>(gamma.p), out, n_rows, streams, width, in_.eps, in_.stream);
}
void CudaMtpPrims::concat(const float* e, const float* hn, float* out, int n_rows, int streams, int hidden) { mtp_concat_f32(e, hn, out, n_rows, streams, hidden, in_.stream); }
void CudaMtpPrims::argmax(const float* logits, int n_rows, int cols, int32_t* out_host) {
    if (n_rows < 1) dev_fault("argmax", "n_rows " + std::to_string(n_rows) + " is below 1");
    int& cap = g_res_cap[this];
    if (res_dev_ == nullptr || n_rows > cap) {
        if (res_dev_ != nullptr) { cudaFree(res_dev_); res_dev_ = nullptr; cap = 0; }
        void* p = nullptr;
        if (cudaMalloc(&p, (size_t) n_rows * sizeof(int32_t)) != cudaSuccess) { cudaGetLastError(); dev_fault("argmax", "cudaMalloc of the result buffer failed"); }
        res_dev_ = static_cast<int32_t*>(p);
        cap = n_rows;
    }
    argmax_rows_f32(logits, n_rows, cols, res_dev_, in_.stream);
    must(cudaMemcpy(out_host, res_dev_, (size_t) n_rows * sizeof(int32_t), cudaMemcpyDeviceToHost), "argmax result");
}

}  // namespace qwen4
