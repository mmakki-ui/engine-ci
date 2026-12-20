// qwen4_trunk_hooks_test.cpp - U-B3b-4 fix turn 1 host test (review rows 1 to 5 of desk/qwen4/plan/b3b/U-B3B-4-REVIEW.md). ASD-STE100. Needs g++ only (no CUDA, no model, no box).
// Build (from engine/): g++ -std=c++17 -O1 -Wall -Wextra -Werror -pthread -I src -I include tests/one/qwen4_trunk_hooks_test.cpp -o t      Run: t <scratch dir>
// Case 1  (row 4) the conv width: trunk_dims_from_facts reads m.ssm.conv_kernel; conv_kernel_ok refuses a width that the GDN kernels are not compiled for; trunk_plan takes the width from the dims.
// Case 3  (row 3) lm_head: bind_head finds output.weight (else the tied token_embd.weight), checks its shape against m.*, and takes its bytes from the tensor; head_logits_plan.
// Case 4  (row 1) the layer binding: bind_layer binds every tensor of a QSA layer and of a GDN layer from a toy GGUF (the loader of U-B3b-1); the faults (missing tensor, wrong type, wrong shape).
// Case 5  (row 1) the hook bodies on a recording TrunkOps: the QSA block, the GDN block and the FFN block (order of the calls, the strides, the gate, wo, the HC write; real arithmetic where the weight is F32).
// (case 2, the startup asserts, and case 6, the 3-tier movers, left with their bodies: unit Q-REMOVE; the expert set has tests/one/e4/Q-EXP.sh)
// Case 7  (fix turn 2, review r1 row 1, DESIGN-QWEN4.md:388) the PLE postop hook at m.ple.layers: the dims read m.ple.layers (and the faults), the binding of the six blk.<il>.ple_* tensors,
//         the PLE block (stage of the rows, key and value matmuls, postops on the stream R), and its place in trunk_layer_loop: at the m.ple.layers layers only, before the attention block.
// Case 9  (unit Q4FIX2 / U-GGUF-TYPES) a NaN of the file stays a NaN after load-time conversion (Q8_0 -> BF16, BF16 -> F16) and kind == 0 converts unsupported dense types via BF16.
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "qwen4/qwen4_hooks.hpp"
#include "qwen4/qwen4_layer_bind.hpp"
#include "qwen4/qwen4_loader.hpp"
#include "qwen4/qwen4_trunk.cuh"
#include "qwen4/qwen4_trunk_ops.hpp"

static int fails = 0;
#define CHECK(c, m) do { if (c) std::printf("ok   %s\n", m); else { std::printf("FAIL %s (line %d)\n", m, __LINE__); ++fails; } } while (0)
static std::string g_tmp;

// ---- a GGUF v3 writer (same format as tests/one/qwen4_loader_guard_test.cpp) --------------------------------------------------------------------------
namespace {
struct Kv { std::string key; uint32_t type; std::vector<uint8_t> val; };
struct Tn { std::string name; std::vector<uint64_t> shape; uint32_t type; std::vector<uint8_t> data; };
void put32(std::vector<uint8_t>& b, uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back((uint8_t) (v >> (8 * i))); }
void put64(std::vector<uint8_t>& b, uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back((uint8_t) (v >> (8 * i))); }
void putstr(std::vector<uint8_t>& b, const std::string& s) { put64(b, s.size()); b.insert(b.end(), s.begin(), s.end()); }
Kv kv_u32(const std::string& k, uint32_t v) { Kv e{k, 4, {}}; put32(e.val, v); return e; }
Kv kv_f32(const std::string& k, float v) { Kv e{k, 6, {}}; uint32_t u; std::memcpy(&u, &v, 4); put32(e.val, u); return e; }
Kv kv_str(const std::string& k, const std::string& v) { Kv e{k, 8, {}}; putstr(e.val, v); return e; }
Kv kv_arr_u32(const std::string& k, const std::vector<uint32_t>& v) { Kv e{k, 9, {}}; put32(e.val, 4); put64(e.val, v.size()); for (uint32_t x : v) put32(e.val, x); return e; }
Kv kv_arr_str(const std::string& k, int n) { Kv e{k, 9, {}}; put32(e.val, 8); put64(e.val, (uint64_t) n); for (int i = 0; i < n; ++i) putstr(e.val, "t" + std::to_string(i)); return e; }
bool write_gguf(const std::string& path, const std::vector<Kv>& kvs, const std::vector<Tn>& tns) {
    std::vector<uint8_t> h = {'G', 'G', 'U', 'F'};
    put32(h, 3); put64(h, tns.size()); put64(h, kvs.size());
    for (const Kv& k : kvs) { putstr(h, k.key); put32(h, k.type); h.insert(h.end(), k.val.begin(), k.val.end()); }
    uint64_t off = 0;
    for (const Tn& t : tns) {
        putstr(h, t.name); put32(h, (uint32_t) t.shape.size());
        for (uint64_t d : t.shape) put64(h, d);
        put32(h, t.type); put64(h, off);
        off += (t.data.size() + 31) / 32 * 32;
    }
    while (h.size() % 32 != 0) h.push_back(0);
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return false;
    std::fwrite(h.data(), 1, h.size(), f);
    for (const Tn& t : tns) {
        std::fwrite(t.data.data(), 1, t.data.size(), f);
        const size_t pad = (32 - t.data.size() % 32) % 32;
        const std::vector<uint8_t> z(pad, 0);
        if (pad != 0) std::fwrite(z.data(), 1, pad, f);
    }
    return std::fclose(f) == 0;
}
// the GGUF type ids and the bytes of one row (written here on purpose, not taken from the code under test)
constexpr uint32_t T_F32 = 0, T_F16 = 1, T_Q8_0 = 8, T_Q4_K = 12, T_IQ3_XXS = 18, T_IQ2_S = 22, T_BF16 = 30;
uint64_t row_b(uint32_t type, uint64_t ne0) {
    switch (type) {
    case T_Q8_0: return ne0 / 32 * 34;
    case T_Q4_K: return ne0 / 256 * 144;
    case T_F32: return ne0 * 4;
    case T_F16: return ne0 * 2;
    case T_BF16: return ne0 * 2;
    case T_IQ3_XXS: return ne0 / 256 * 98;
    case T_IQ2_S: return ne0 / 256 * 82;
    }
    return 0;
}
void putf(std::vector<uint8_t>& d, float v) { uint8_t b[4]; std::memcpy(b, &v, 4); d.insert(d.end(), b, b + 4); }
// A 2-D tensor [ne0, rows]. F32: row r = (r + 1) in element 0 and 0 elsewhere (so y[r] = (r + 1) * x[0]), unless `diag`: element (r % ne0) = 1. Other types: the byte 0x11.
Tn tn2(const std::string& name, uint64_t ne0, uint64_t rows, uint32_t type, bool diag = false) {
    Tn t{name, {ne0, rows}, type, {}};
    if (type == T_F32) {
        for (uint64_t r = 0; r < rows; ++r)
            for (uint64_t i = 0; i < ne0; ++i) putf(t.data, diag ? (i == r % ne0 ? 1.0f : 0.0f) : (i == 0 ? (float) (r + 1) : 0.0f));
    } else {
        t.data.assign(row_b(type, ne0) * rows, 0x11);
    }
    return t;
}
Tn tn1(const std::string& name, uint64_t ne0, uint32_t type) { Tn t{name, {ne0}, type, {}}; if (type == T_F32) for (uint64_t i = 0; i < ne0; ++i) putf(t.data, 1.0f); else t.data.assign(row_b(type, ne0), 0x11); return t; }
// a 3-D expert tensor [ne0, ne1, E]: expert e holds the byte (mark + e) in every byte
Tn tn3(const std::string& name, uint64_t ne0, uint64_t ne1, uint64_t E, uint32_t type, uint8_t mark) {
    Tn t{name, {ne0, ne1, E}, type, {}};
    for (uint64_t e = 0; e < E; ++e) t.data.insert(t.data.end(), row_b(type, ne0) * ne1, (uint8_t) (mark + e));
    return t;
}

// ---- the toy model (NOT the Qwen4 dimensions) ----------------------------------------------------------------------------------------------------------
struct Toy {
    uint32_t layers = 5, drafter = 1, hidden = 256, heads = 2, kvh = 1, kl = 16, vl = 16, idx_heads = 2, idx_len = 8, top_k = 4, E = 4, used = 2, ff = 256, ffsh = 32;
    uint32_t rope = 8, hc = 2, lr = 3, state = 8, group = 2, rank = 4, conv = 4, interval = 2, vocab = 40;
    uint32_t ple_layer = 1, ple_conv = 3;   // m.ple.layers = {1}; m.ple.conv_kernel = 3 (the toy kvs), m.ple.ngram_size = 2: history (3 - 1) x 2 = 4
    uint32_t inner() const { return state * rank; }
    uint32_t q() const { return heads * kl; }
    uint32_t qkv_gate_rows() const { return 2 * q() + kvh * kl + kvh * vl; }
    uint32_t conv_ch() const { return 2 * state * group + inner(); }
    uint32_t gdn_rows() const { return conv_ch() + inner(); }
    bool is_qsa(uint32_t il) const { return il % interval == interval - 1; }
};
std::vector<Kv> toy_kvs(const Toy& m, uint32_t conv_kernel) {
    const std::string a = "toyarch.";
    std::vector<Kv> k = {kv_str("general.architecture", "toyarch"), kv_str("general.name", "toy"),
        kv_u32(a + "block_count", m.layers), kv_u32(a + "embedding_length", m.hidden), kv_u32(a + "embedding_length_per_layer_input", 32), kv_u32(a + "context_length", 4096),
        kv_u32(a + "attention.head_count", m.heads), kv_u32(a + "attention.head_count_kv", m.kvh), kv_u32(a + "attention.key_length", m.kl),
        kv_u32(a + "attention.value_length", m.vl), kv_f32(a + "attention.layer_norm_rms_epsilon", 1e-5f), kv_u32(a + "attention.indexer.head_count", m.idx_heads),
        kv_u32(a + "attention.indexer.key_length", m.idx_len), kv_u32(a + "attention.indexer.top_k", m.top_k), kv_u32(a + "expert_count", m.E),
        kv_u32(a + "expert_used_count", m.used), kv_u32(a + "expert_feed_forward_length", m.ff), kv_u32(a + "expert_shared_feed_forward_length", m.ffsh),
        kv_u32(a + "rope.dimension_count", m.rope), kv_f32(a + "rope.freq_base", 10000.0f), kv_u32(a + "nextn_predict_layers", m.drafter),
        kv_u32(a + "ple.conv_kernel", 3), kv_u32(a + "ple.eos_token_id", 7), kv_u32(a + "ple.heads_per_ngram", 2), kv_u32(a + "ple.image_token_id", 9), kv_u32(a + "ple.ngram_size", 2),
        kv_u32(a + "hyper_connection.count", m.hc), kv_u32(a + "hyper_connection.low_rank", m.lr), kv_arr_u32(a + "rope.dimension_sections", {2, 1, 1, 0}),
        kv_u32(a + "ssm.conv_kernel", conv_kernel), kv_u32(a + "ssm.group_count", m.group), kv_u32(a + "ssm.inner_size", m.inner()), kv_u32(a + "ssm.state_size", m.state),
        kv_u32(a + "ssm.time_step_rank", m.rank), kv_u32(a + "full_attention_interval", m.interval), kv_arr_str("tokenizer.ggml.tokens", (int) m.vocab),
        kv_arr_u32(a + "ple.layers", {m.ple_layer})};
    return k;
}
// What to leave out or to change, for the fault cases.
struct Fault { std::string drop; uint32_t hc_type = T_BF16; uint32_t qkv_rows_delta = 0; bool no_output = false; uint32_t ple_conv_type = T_F16; };
std::vector<Tn> toy_tensors(const Toy& m, const Fault& f) {
    std::vector<Tn> t;
    t.push_back(tn2("token_embd.weight", m.hidden, m.vocab, T_BF16));
    if (!f.no_output) t.push_back(tn2("output.weight", m.hidden, m.vocab, T_BF16));
    const uint32_t trunk = m.layers - m.drafter;
    for (uint32_t il = 0; il < trunk; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        for (const char* h : {"hc_attn_", "hc_ffn_"}) {
            t.push_back(tn1(b + h + "norm.weight", m.hc * m.hidden, T_F32));
            t.push_back(tn2(b + h + "up.weight", m.lr, m.hc * m.hidden, f.hc_type));
            t.push_back(tn2(b + h + "down_inject.weight", m.hc * m.hidden, m.lr + m.hc, f.hc_type));
        }
        if (m.is_qsa(il)) {
            t.push_back(tn2(b + "attn_qkv_gate.weight", m.hidden, m.qkv_gate_rows() + f.qkv_rows_delta, T_F32));
            t.push_back(tn1(b + "attn_q_norm.weight", m.kl, T_F32));
            t.push_back(tn1(b + "attn_k_norm.weight", m.kl, T_F32));
            t.push_back(tn2(b + "attn_output.weight", m.q(), m.hidden, T_F32, true));   // wo: row o = unit vector (o % Q)
            t.push_back(tn2(b + "indexer.q_proj.weight", m.hidden, m.idx_heads * m.idx_len, T_BF16));
            t.push_back(tn2(b + "indexer.k_proj.weight", m.hidden, m.idx_len, T_BF16));
            t.push_back(tn1(b + "indexer.q_norm.weight", m.idx_len, T_F32));
            t.push_back(tn1(b + "indexer.k_norm.weight", m.idx_len, T_F32));
        } else {
            t.push_back(tn2(b + "attn_qkv_gate.weight", m.hidden, m.gdn_rows(), T_F32));
            t.push_back(tn2(b + "ssm_beta_alpha.weight", m.hidden, 2 * m.rank, T_BF16));
            t.push_back(tn2(b + "ssm_conv1d.weight", m.conv, m.conv_ch(), T_F32));
            t.push_back(tn1(b + "ssm_dt.bias", m.rank, T_F32));
            t.push_back(tn1(b + "ssm_a", m.rank, T_F32));
            t.push_back(tn1(b + "ssm_norm.weight", m.state, T_F32));
            t.push_back(tn2(b + "ssm_out.weight", m.inner(), m.hidden, T_F32, true));
        }
        t.push_back(tn2(b + "ffn_gate_inp.weight", m.hidden, m.E, T_F32));
        t.push_back(tn2(b + "ffn_gate_inp_shexp.weight", m.hidden, 1, T_F32));
        t.push_back(tn2(b + "ffn_gate_shexp.weight", m.hidden, m.ffsh, T_F32));
        t.push_back(tn2(b + "ffn_up_shexp.weight", m.hidden, m.ffsh, T_F32));
        t.push_back(tn2(b + "ffn_down_shexp.weight", m.ffsh, m.hidden, T_F32, true));
        t.push_back(tn3(b + "ffn_gate_exps.weight", m.hidden, m.ff, m.E, T_IQ3_XXS, (uint8_t) (16 * il + 1)));
        t.push_back(tn3(b + "ffn_up_exps.weight", m.hidden, m.ff, m.E, T_IQ3_XXS, (uint8_t) (16 * il + 5)));
        t.push_back(tn3(b + "ffn_down_exps.weight", m.ff, m.hidden, m.E, T_IQ2_S, (uint8_t) (16 * il + 9)));
        if (il == m.ple_layer) {   // the six PLE tensors (names: src/program/generate.cpp:6187-6192)
            t.push_back(tn2(b + "ple_key.weight", m.hidden, m.hc * m.hidden, T_BF16));
            t.push_back(tn2(b + "ple_value.weight", m.hidden, m.hidden, T_BF16));
            t.push_back(tn1(b + "ple_norm_key.weight", m.hc * m.hidden, T_F32));
            t.push_back(tn1(b + "ple_norm_query.weight", m.hc * m.hidden, T_F32));
            t.push_back(tn1(b + "ple_norm_conv.weight", m.hc * m.hidden, T_F32));
            t.push_back(tn2(b + "ple_conv1d.weight", m.ple_conv, m.hc * m.hidden, f.ple_conv_type));
        }
    }
    for (uint32_t il = trunk; il < m.layers; ++il) t.push_back(tn2("blk." + std::to_string(il) + ".nextn_proj.weight", m.hidden, 8, T_BF16));
    if (!f.drop.empty()) t.erase(std::remove_if(t.begin(), t.end(), [&](const Tn& x) { return x.name == f.drop; }), t.end());
    return t;
}
std::string make_model(const Toy& m, const Fault& f, const std::string& tag, uint32_t conv_kernel = 4) {
    const std::string p = g_tmp + "/toy_" + tag + ".gguf";
    if (!write_gguf(p, toy_kvs(m, conv_kernel), toy_tensors(m, f))) { std::printf("FAIL cannot write %s\n", p.c_str()); std::exit(1); }
    return p;
}

// ---- a recording TrunkOps: real arithmetic where the weight is F32 and the step is simple, a log for the rest ------------------------------------------------
float sigm(float x) { return 1.0f / (1.0f + std::exp(-x)); }
struct Rec : qwen4::TrunkOps {
    std::vector<std::string> log;
    const Toy* m = nullptr;
    std::vector<float> seen_q, seen_k, seen_attn_in, wo_in, hc_write_bo, ffn_bo;
    int n_hc_write = 0;
    std::map<std::string, std::vector<int>> shapes;
    int begin_n = -1;
    int32_t begin_pos = -1;
    void begin_step(int n_tok, int32_t pos_base, int64_t) override { begin_n = n_tok; begin_pos = pos_base; log.push_back("begin"); }
    void matmul(const qwen4::Wt& w, const float* x, float* y, int n_tok) override {
        log.push_back("mm:" + w.name);
        shapes[w.name] = {(int) w.n_in, (int) w.n_out, n_tok};
        if (w.type != 0) { for (int t = 0; t < n_tok; ++t) for (int64_t o = 0; o < w.n_out; ++o) y[t * w.n_out + o] = 0.0f; return; }
        const float* W = (const float*) w.p;
        for (int t = 0; t < n_tok; ++t)
            for (int64_t o = 0; o < w.n_out; ++o) {
                float s = 0.0f;
                for (int64_t i = 0; i < w.n_in; ++i) s += W[o * w.n_in + i] * x[(int64_t) t * w.n_in + i];
                y[(int64_t) t * w.n_out + o] = s;
            }
    }
    void copy_rows(float* dst, int64_t ld_dst, const float* src, int64_t ld_src, int rows, int cols) override {
        log.push_back("copy");
        for (int r = 0; r < rows; ++r) std::memcpy(dst + r * ld_dst, src + r * ld_src, (size_t) cols * 4);
    }
    void norm_rope(const float* x, int in_stride, const qwen4::Wt& gamma, float* out, int n_tok, int rows_per_tok, int head_dim) override {
        log.push_back("nr:" + gamma.name);
        const int rows = n_tok * rows_per_tok;
        std::vector<float> tmp((size_t) rows * head_dim);
        for (int r = 0; r < rows; ++r) std::memcpy(&tmp[(size_t) r * head_dim], x + (size_t) r * in_stride, (size_t) head_dim * 4);
        std::memcpy(out, tmp.data(), tmp.size() * 4);
    }
    void gate_mul(float* y, int64_t ldy, const float* g, int64_t ldg, int rows, int cols) override {
        log.push_back("gate");
        for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c) y[r * ldy + c] *= sigm(g[r * ldg + c]);
    }
    void hc_read(const qwen4::HcArgs& a) override {
        log.push_back("hc_read");
        for (int t = 0; t < a.n_tok; ++t) { a.mixed[(int64_t) t * a.hidden] = 1.0f; for (int d = 1; d < a.hidden; ++d) a.mixed[(int64_t) t * a.hidden + d] = 0.0f; }
        if (a.inject) for (int i = 0; i < a.n_tok * a.hc; ++i) a.inject[i] = 0.0f;
    }
    void hc_write(float* R, const float* bo, const float* inj, int n_tok, int hidden, int hc) override {
        (void) R; (void) inj;
        log.push_back("hc_write");
        ++n_hc_write;
        hc_write_bo.assign(bo, bo + (size_t) n_tok * hidden);
        (void) hc;
    }
    void kv_append(int qsa_idx, const float* k, const float* v, int n_tok, int32_t pos_base) override {
        (void) v; (void) pos_base;
        log.push_back("kv:" + std::to_string(qsa_idx));
        seen_k.assign(k, k + (size_t) n_tok * m->kvh * m->kl);
    }
    void qsa_attention(int qsa_idx, const qwen4::QsaIo& io) override {
        log.push_back("qsa:" + std::to_string(qsa_idx));
        seen_q.assign(io.q, io.q + (size_t) io.n_tok * m->q());
        for (int i = 0; i < io.n_tok * (int) m->q(); ++i) io.attn[i] = 2.0f;
        shapes["qsa_idx_gamma"] = {(int) io.idx_gamma->n_in};
    }
    void gdn_step(int gdn_idx, const qwen4::GdnIo& io) override {
        log.push_back("gdn:" + std::to_string(gdn_idx));
        for (int t = 0; t < io.n_tok; ++t) for (int i = 0; i < (int) m->inner(); ++i) io.y[(size_t) t * m->inner() + i] = io.z[(size_t) t * m->inner() + i] + 100.0f * (float) io.qkv[(size_t) t * m->conv_ch()];
    }
    void router_topk(const float* logits, int32_t* ids, float* w, int n_tok) override {
        (void) logits;
        log.push_back("router");
        for (int t = 0; t < n_tok; ++t) for (int j = 0; j < (int) m->used; ++j) { ids[t * m->used + j] = (t + j) % (int) m->E; w[t * m->used + j] = 0.5f; }
    }
    void swiglu(const float* g, const float* u, float* out, int64_t n) override {
        log.push_back("swiglu");
        for (int64_t i = 0; i < n; ++i) out[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
    }
    void row_sigmoid_scale(float* y, int cols, const float* s, int rows) override {
        log.push_back("rowscale");
        for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c) y[r * cols + c] *= sigm(s[r]);
    }
    // the PLE: the gather writes a mark (token id + 0.5) in element 0 of each emb row; the postops records its inputs
    std::vector<int32_t> ple_tokens, ple_prev;
    const float* ple_emb_seen = nullptr;
    qwen4::PleIo ple_io_seen;
    int ple_idx_seen = -1;
    void ple_gather(const int32_t* tokens, const int32_t* prev, int n_tok, int n_prev, float* emb) override {
        log.push_back("ple_gather");
        ple_tokens.assign(tokens, tokens + n_tok);
        ple_prev.assign(prev, prev + (size_t) n_tok * n_prev);
        ple_emb_seen = emb;
        for (int t = 0; t < n_tok; ++t) { for (int d = 0; d < (int) m->hidden; ++d) emb[(size_t) t * m->hidden + d] = 0.0f; emb[(size_t) t * m->hidden] = (float) tokens[t] + 0.5f; }
    }
    void ple_postops(int ple_idx, const qwen4::PleIo& io) override {
        log.push_back("ple:" + std::to_string(ple_idx));
        ple_idx_seen = ple_idx;
        ple_io_seen = io;
    }
    void moe_combine(const float* parts, const float* w, const float* shared, float* out, int n_tok) override {
        log.push_back("combine");
        const int k = (int) m->used, H = (int) m->hidden;
        for (int t = 0; t < n_tok; ++t) for (int d = 0; d < H; ++d) {
            float s = 0.0f;
            for (int j = 0; j < k; ++j) s += w[t * k + j] * parts[((size_t) t * k + j) * H + d];
            out[(size_t) t * H + d] = s + shared[(size_t) t * H + d];
        }
    }
};
// the MoE runner of the hook test: parts row (t, j) = 10 * (expert + 1) in element 0 (a mark that the combine can sum)
struct FakeMoe : qwen4::MoeRunner {
    std::vector<std::string> log;
    bool run(int il, int n_tok, const float* x, const int32_t* ids, const float* w, float* parts, std::string* why) override {
        (void) x; (void) w; (void) why;
        log.push_back("moe:" + std::to_string(il));
        const int k = 2, H = 256;
        for (int t = 0; t < n_tok; ++t) for (int j = 0; j < k; ++j) { float* p = parts + ((size_t) t * k + j) * H; std::memset(p, 0, (size_t) H * 4); p[0] = 10.0f * (float) (ids[t * k + j] + 1); }
        return true;
    }
};

struct World {
    Toy m;
    qwen4::Qwen4Loader ldr;
    qwen4::TrunkDims d;
    std::vector<qwen4::LayerW> layers;
};
bool load_world(World& w, const std::string& path, std::string* why, int64_t m_cap = 6) {
    if (!w.ldr.open({path}, why)) { std::printf("   load: %s\n", why->c_str()); return false; }
    if (!qwen4::trunk_dims_from_facts(w.ldr.facts(), m_cap, w.d, why)) { std::printf("   dims: %s\n", why->c_str()); return false; }
    return true;
}
const qwen4::Resolver kHostResolver = [](const qwen4::ld::OneTensorDesc& t) -> const void* { return t.data; };
const qwen4::TypeOk kAnyType = [](int) { return true; };
}  // namespace

// ---- case 1: the conv width (row 4) ------------------------------------------------------------------------------------------------------------------
static void case1() {
    World w;
    std::string why;
    const std::string p = make_model(w.m, Fault(), "c1");
    CHECK(load_world(w, p, &why), "the toy model loads");
    CHECK(w.d.ssm_conv == 4, "trunk_dims_from_facts reads m.ssm.conv_kernel");
    CHECK(qwen4::conv_kernel_ok(w.d, 4, &why), "conv width 4 = the compiled width: ok");
    CHECK(!qwen4::conv_kernel_ok(w.d, 5, &why) && why.find("m.ssm.conv_kernel = 4") != std::string::npos && why.find("compiled for 5") != std::string::npos, "another compiled width is refused and named");
    World w2;
    const std::string p2 = make_model(w2.m, Fault(), "c1b", 5);
    CHECK(load_world(w2, p2, &why) && w2.d.ssm_conv == 5 && !qwen4::conv_kernel_ok(w2.d, 4, &why) && why.find("m.ssm.conv_kernel = 5") != std::string::npos,
          "a model with conv width 5 gives a fault, not a silent wrong result");
    const qwen4::TrunkPlan pl = qwen4::trunk_plan(w.d);
    CHECK(pl.gdn_conv_hist_b == w.d.ssm_conv_channels() * (w.d.ssm_conv - 1) * 4, "trunk_plan takes the conv width from the dims (history = width - 1)");
    const qwen4::TrunkPlan pl5 = qwen4::trunk_plan(w2.d);
    CHECK(pl5.gdn_conv_hist_b == w2.d.ssm_conv_channels() * 4 * 4, "trunk_plan of a width 5 model: history 4");
}

// ---- case 3: lm_head (row 3) -------------------------------------------------------------------------------------------------------------------------
static void case3() {
    World w;
    std::string why;
    load_world(w, make_model(w.m, Fault(), "c3"), &why);
    qwen4::HeadTensor h;
    CHECK(qwen4::bind_head(w.ldr, w.d, &h, &why) && h.name == "output.weight" && h.bytes == 40LL * 256 * 2 && h.host != nullptr && h.n_in == 256 && h.n_rows == 40,
          "bind_head: output.weight, bytes from the tensor (hidden x vocab x 2 for BF16)");
    World w2;
    Fault nf; nf.no_output = true;
    load_world(w2, make_model(w2.m, nf, "c3b"), &why);
    qwen4::HeadTensor h2;
    CHECK(qwen4::bind_head(w2.ldr, w2.d, &h2, &why) && h2.name == "token_embd.weight" && h2.bytes == 40LL * 256 * 2, "bind_head: no output.weight: the tied token_embd.weight");
    World w3;
    load_world(w3, make_model(w3.m, Fault(), "c3c"), &why);
    w3.d.hidden = 128;
    qwen4::HeadTensor h3;
    CHECK(!qwen4::bind_head(w3.ldr, w3.d, &h3, &why) && why.find("m.hidden_size") != std::string::npos, "bind_head: a row width that is not m.hidden_size is refused");
    World w4;
    load_world(w4, make_model(w4.m, Fault(), "c3d"), &why);
    w4.d.vocab = 41;
    CHECK(!qwen4::bind_head(w4.ldr, w4.d, &h3, &why) && why.find("rows") != std::string::npos, "bind_head: fewer rows than the vocabulary is refused");
    const qwen4::HeadLogitsPlan lp = qwen4::head_logits_plan(w.d, h);
    CHECK(lp.head_bytes == h.bytes && lp.logits_bytes == 6LL * 40 * 4 && lp.mem.head_weights_b == h.bytes && lp.mem.logits_buf_b == lp.logits_bytes,
          "head_logits_plan: the MEM row takes head_weights_b from the tensor, logits_buf_b = M_max x V x 4");
}

// ---- case 4: the layer binding (row 1) -------------------------------------------------------------------------------------------------------------------
static void case4() {
    World w;
    std::string why;
    load_world(w, make_model(w.m, Fault(), "c4"), &why);
    qwen4::LayerW l1, l0;
    CHECK(qwen4::bind_layer(w.ldr, 1, w.d, kHostResolver, kAnyType, &l1, &why) && l1.qsa, "bind_layer: layer 1 is a QSA layer");
    CHECK(l1.q.qkv_gate.n_in == 256 && l1.q.qkv_gate.n_out == 96 && l1.q.qkv_gate.type == 0 && l1.q.qkv_gate.name == "blk.1.attn_qkv_gate.weight" && l1.q.qkv_gate.p != nullptr,
          "QSA: the merged qkv+gate matrix [hidden, 2Q + K + V] (96 rows)");
    CHECK(l1.q.wo.n_in == 32 && l1.q.wo.n_out == 256 && l1.q.idx_q.n_out == 16 && l1.q.idx_k.n_out == 8 && l1.q.q_norm.n_in == 16 && l1.q.idx_k_norm.n_in == 8, "QSA: wo, the indexer matrices and the norms");
    CHECK(l1.hc_attn.norm.n_in == 512 && l1.hc_attn.up.n_in == 3 && l1.hc_attn.up.n_out == 512 && l1.hc_attn.down.n_out == 3 && l1.hc_attn.inject.n_out == 2 && l1.hc_attn.down.n_in == 512,
          "HC: norm [hc x hidden], up [low_rank, hc x hidden], down and inject are the row slices of hc_attn_down_inject");
    const uint64_t drow = 512 * 2;   // BF16 row
    CHECK((const uint8_t*) l1.hc_attn.inject.p == (const uint8_t*) l1.hc_attn.down.p + 3 * drow, "HC: the inject slice starts low_rank rows after the down slice (a view, not a copy)");
    CHECK(l1.f.router.n_out == 4 && l1.f.sh_router.n_out == 1 && l1.f.sh_gate.n_out == 32 && l1.f.sh_down.n_in == 32 && l1.f.sh_down.n_out == 256, "FFN: the router, the shared gate and the shared expert");
    CHECK(l1.f.exp.gu_type == 18 && l1.f.exp.d_type == 22 && l1.f.exp.gate_b == 256LL * 98 && l1.f.exp.up_b == 256LL * 98 && l1.f.exp.down_b == 256LL * 82 && l1.f.exp.n_routed == 4,
          "FFN: the expert tensors: bytes of one expert (gate, up, down) and the types");
    CHECK(l1.f.exp.gate[1 * l1.f.exp.gate_b] == (uint8_t) (16 * 1 + 1 + 1) && l1.f.exp.down[3 * l1.f.exp.down_b] == (uint8_t) (16 * 1 + 9 + 3), "FFN: expert e starts at e x bytes (the marks of experts 1 and 3)");
    CHECK(qwen4::bind_layer(w.ldr, 0, w.d, kHostResolver, kAnyType, &l0, &why) && !l0.qsa, "bind_layer: layer 0 is a GDN layer");
    CHECK(l0.g.qkv_gate.n_out == 96 && l0.g.conv.n_in == 4 && l0.g.conv.n_out == 64 && l0.g.out.n_in == 32 && l0.g.norm.n_in == 8 && l0.g.dt.n_in == 4 && l0.g.a.n_in == 4, "GDN: the merged qkv+gate, the conv, ssm_out, the norm, dt and a");
    CHECK(l0.g.beta.n_out == 4 && l0.g.alpha.n_out == 4 && (const uint8_t*) l0.g.alpha.p == (const uint8_t*) l0.g.beta.p + 4 * 256 * 2, "GDN: beta and alpha are the two row slices of ssm_beta_alpha");
    // faults
    qwen4::LayerW x;
    World wm;
    Fault f1; f1.drop = "blk.3.indexer.k_norm.weight";
    load_world(wm, make_model(wm.m, f1, "c4m"), &why);
    CHECK(!qwen4::bind_layer(wm.ldr, 3, wm.d, kHostResolver, kAnyType, &x, &why) && why.find("blk.3.indexer.k_norm.weight") != std::string::npos, "bind_layer: a missing tensor is named");
    World wt;
    Fault f2; f2.hc_type = T_F32;
    load_world(wt, make_model(wt.m, f2, "c4t"), &why);
    CHECK(!qwen4::bind_layer(wt.ldr, 0, wt.d, kHostResolver, kAnyType, &x, &why) && why.find("BF16") != std::string::npos && why.find("hc_attn") != std::string::npos, "bind_layer: an HC tensor that is not BF16 is refused with its name");
    World ws;
    Fault f3; f3.qkv_rows_delta = 1;
    load_world(ws, make_model(ws.m, f3, "c4s"), &why);
    CHECK(!qwen4::bind_layer(ws.ldr, 1, ws.d, kHostResolver, kAnyType, &x, &why) && why.find("attn_qkv_gate") != std::string::npos, "bind_layer: a merged tensor of another shape is refused");
    const qwen4::TypeOk no_bf16 = [](int t) { return t != 30; };
    CHECK(!qwen4::bind_layer(w.ldr, 1, w.d, kHostResolver, no_bf16, &x, &why) && why.find("type 30") != std::string::npos, "bind_layer: a matrix type that the device cannot multiply is refused with its name and type");
    CHECK(!qwen4::bind_layer(w.ldr, 4, w.d, kHostResolver, kAnyType, &x, &why), "bind_layer: a drafter layer is not a trunk layer");
}

// ---- case 5: the hook bodies ---------------------------------------------------------------------------------------------------------------------------
struct Bufs {
    std::vector<float> scratch, R, xn, lo, inject, mixed;
    std::vector<qwen4::LayerW> layers;
    qwen4::HookScratch hs;
    qwen4::HcBufs hc;
};
static void make_bufs(World& w, Bufs& b) {
    const int64_t n = qwen4::hook_scratch_floats(w.d);
    b.scratch.assign((size_t) n, -7.0f);
    b.hs = qwen4::hook_scratch_carve(w.d, b.scratch.data());
    const int64_t M = w.d.m_forest_cap;
    b.R.assign((size_t) (M * w.d.hc_dim()), 0.0f); b.xn.assign((size_t) (M * w.d.hc_dim()), 0.0f); b.lo.assign((size_t) (M * w.d.hc_low_rank), 0.0f);
    b.inject.assign((size_t) (M * w.d.hc_count), 0.0f); b.mixed.assign((size_t) (M * w.d.hidden), 0.0f);
    b.hc.R = b.R.data(); b.hc.xn = b.xn.data(); b.hc.lo = b.lo.data(); b.hc.inject = b.inject.data(); b.hc.mixed = b.mixed.data();
    b.layers = qwen4::bind_trunk_or_exit(w.ldr, w.d, kHostResolver, kAnyType);   // a fault here is [one-fault] QWEN4_BIND and exit 2
}
static void case5() {
    World w;
    std::string why;
    load_world(w, make_model(w.m, Fault(), "c5"), &why);
    Bufs b;
    make_bufs(w, b);
    CHECK(qwen4::hook_scratch_floats(w.d) > 0 && b.hs.proj != nullptr && b.hs.ids != nullptr, "hook scratch: one carve gives every buffer");
    Rec ops; ops.m = &w.m;
    FakeMoe moe;
    qwen4::Qwen4Hooks hooks(w.d, ops, moe, b.layers, b.hs, b.hc);
    hooks.begin_step(2, 10, 10);
    CHECK(ops.begin_n == 2 && ops.begin_pos == 10, "begin_step passes n_tok and pos_base to the ops");
    // --- the QSA block of layer 1
    ops.log.clear();
    CHECK(hooks.attn_block(1, true, 2), "QSA block runs");
    const std::vector<std::string> want_q = {"hc_read", "mm:blk.1.attn_qkv_gate.weight", "copy", "copy", "copy", "nr:blk.1.attn_q_norm.weight", "nr:blk.1.attn_k_norm.weight",
                                             "mm:blk.1.indexer.k_proj.weight", "mm:blk.1.indexer.q_proj.weight", "nr:blk.1.indexer.q_norm.weight", "kv:0", "qsa:0", "gate",
                                             "mm:blk.1.attn_output.weight", "hc_write"};
    CHECK(ops.log == want_q, "QSA block: order = hc_read, qkv+gate matmul, split, norm+rope q and k, indexer, KV append, attention, sigmoid gate, wo, HC write");
    if (ops.log != want_q) { for (const auto& s : ops.log) std::printf("   got %s\n", s.c_str()); }
    // proj row r = (r + 1) (the weight row r has (r + 1) in column 0 and x[0] = 1): per head [q (16) | gate (16)], then k (16), then v (16)
    bool q_ok = ops.seen_q.size() == 2 * 32;
    for (int t = 0; q_ok && t < 2; ++t)
        for (int h = 0; h < 2; ++h) for (int c = 0; c < 16; ++c) q_ok = q_ok && ops.seen_q[(size_t) t * 32 + h * 16 + c] == (float) (h * 32 + c + 1);
    CHECK(q_ok, "QSA block: q of head h = rows h x 2 key_length .. +key_length of the projection (the [q | gate] per head order)");
    bool k_ok = ops.seen_k.size() == 2 * 16;
    for (int t = 0; k_ok && t < 2; ++t) for (int c = 0; c < 16; ++c) k_ok = k_ok && ops.seen_k[(size_t) t * 16 + c] == (float) (64 + c + 1);
    CHECK(k_ok, "QSA block: k = the rows after the 2 x heads x key_length rows");
    // attn = 2 * sigmoid(gate): gate of element (h, c) = row h*32 + 16 + c -> value (h*32+16+c+1); wo row o = unit vector (o % 32)
    bool bo_ok = ops.hc_write_bo.size() == 2 * 256;
    for (int t = 0; bo_ok && t < 2; ++t)
        for (int o = 0; o < 256 && bo_ok; ++o) {
            const int i = o % 32, h = i / 16, c = i % 16;
            const float want = 2.0f * sigm((float) (h * 32 + 16 + c + 1));
            bo_ok = std::fabs(ops.hc_write_bo[(size_t) t * 256 + o] - want) < 1e-5f;
        }
    CHECK(bo_ok, "QSA block: wo takes attention x sigmoid(gate) of the SAME head and channel (the gate rows are the second half of each head)");
    CHECK(ops.shapes["blk.1.attn_qkv_gate.weight"] == std::vector<int>({256, 96, 2}) && ops.shapes["blk.1.attn_output.weight"] == std::vector<int>({32, 256, 2}) && ops.shapes["qsa_idx_gamma"] == std::vector<int>({8}),
          "QSA block: n_in, n_out, n_tok of the matmuls; the indexer gamma is indexer.k_norm");
    // --- the GDN block of layer 0
    ops.log.clear(); ops.hc_write_bo.clear();
    CHECK(hooks.attn_block(0, false, 2), "GDN block runs");
    const std::vector<std::string> want_g = {"hc_read", "mm:blk.0.attn_qkv_gate.weight", "copy", "copy", "gdn:0", "mm:blk.0.ssm_out.weight", "hc_write"};
    CHECK(ops.log == want_g, "GDN block: order = hc_read, qkv+gate matmul, split (qkv, z), GDN step, ssm_out, HC write");
    // z = rows 64..95 (value row + 1), qkv[0] = 1: y = z + 100; ssm_out row o = unit (o % 32)
    bool g_ok = ops.hc_write_bo.size() == 2 * 256;
    for (int t = 0; g_ok && t < 2; ++t) for (int o = 0; o < 256 && g_ok; ++o) g_ok = std::fabs(ops.hc_write_bo[(size_t) t * 256 + o] - ((float) (64 + o % 32 + 1) + 100.0f)) < 1e-4f;
    CHECK(g_ok, "GDN block: z = the rows after the conv channels; the step output goes through ssm_out");
    // the GDN index counts the GDN layers before it
    ops.log.clear();
    hooks.attn_block(2, false, 1);
    CHECK(std::find(ops.log.begin(), ops.log.end(), "gdn:1") != ops.log.end(), "GDN block: layer 2 is GDN number 1");
    ops.log.clear();
    hooks.attn_block(3, true, 1);
    CHECK(std::find(ops.log.begin(), ops.log.end(), "qsa:1") != ops.log.end() && std::find(ops.log.begin(), ops.log.end(), "kv:1") != ops.log.end(), "QSA block: layer 3 is QSA number 1");
    // --- the FFN block of layer 1
    ops.log.clear(); ops.hc_write_bo.clear();
    CHECK(hooks.ffn_block(1, 2), "FFN block runs");
    const std::vector<std::string> want_f = {"hc_read", "mm:blk.1.ffn_gate_inp.weight", "router", "moe:1", "mm:blk.1.ffn_gate_shexp.weight", "mm:blk.1.ffn_up_shexp.weight", "swiglu",
                                             "mm:blk.1.ffn_down_shexp.weight", "mm:blk.1.ffn_gate_inp_shexp.weight", "rowscale", "combine", "hc_write"};
    CHECK(ops.log.size() == want_f.size() - 1 && moe.log.size() == 1 && moe.log[0] == "moe:1", "FFN block: the routed experts run on the MoE runner (once, for layer 1)");
    std::vector<std::string> ops_want = want_f; ops_want.erase(ops_want.begin() + 3);
    CHECK(ops.log == ops_want, "FFN block: order = hc_read, router matmul, top-k, [experts], shared gate and up, swiglu, shared down, shared gate, sigmoid scale, combine, HC write");
    // x[0] = 1, so gate_shexp and up_shexp row r give (r + 1); h[r] = silu(r + 1) * (r + 1); down row o = unit (o % 32): so[o] = h[o % 32]; the shared gate (row 0) gives 1.
    auto shared_at = [&](int o) { const float v = (float) (o % 32 + 1); return sigm(1.0f) * (v * sigm(v) * v); };
    // token 0: experts 0 and 1 (marks 10 and 20, weight 0.5 each) -> 15 in element 0; token 1: experts 1 and 2 -> 25
    CHECK(std::fabs(ops.hc_write_bo[0] - (15.0f + shared_at(0))) < 1e-4f && std::fabs(ops.hc_write_bo[5] - shared_at(5)) < 1e-4f && std::fabs(ops.hc_write_bo[256] - (25.0f + shared_at(0))) < 1e-4f &&
          std::fabs(ops.hc_write_bo[256 + 40] - shared_at(40)) < 1e-4f,
          "FFN block: out = sum(weight x expert part) + sigmoid(shared gate) x shared expert; token 1 has experts 1 and 2");
    // a failing MoE runner stops the block with a reason
    struct BadMoe : qwen4::MoeRunner { bool run(int, int, const float*, const int32_t*, const float*, float*, std::string* why) override { *why = "a mover fault"; return false; } } bad;
    qwen4::Qwen4Hooks hooks2(w.d, ops, bad, b.layers, b.hs, b.hc);
    hooks2.begin_step(1, 0, 0);
    CHECK(!hooks2.ffn_block(1, 1) && hooks2.why().find("a mover fault") != std::string::npos, "FFN block: a mover fault stops the block and keeps the reason");
    // the loop of the layer order uses the hooks
    ops.log.clear(); moe.log.clear();
    const int32_t tok5[2] = {3, 4}, prev5[2] = {2, 3};   // m.ple.ngram_size = 2: one predecessor a token
    CHECK(hooks.stage_ple(tok5, prev5, 2), "stage_ple: the PLE rows of the step (the toy has m.ple.layers = {1})");
    CHECK(qwen4::trunk_layer_loop(w.d, hooks, 2, &why) && moe.log.size() == 4 && ops.n_hc_write >= 8, "trunk_layer_loop runs the hook bodies of the 4 trunk layers (4 expert calls, 8 HC writes)");
    // the guard: more tokens than the buffers hold
    CHECK(!hooks.attn_block(1, true, 7) && hooks.why().find("n_tok") != std::string::npos, "a block refuses n_tok above m.reserve.m_forest_cap");
}

// ---- case 7: the PLE postop hook at m.ple.layers (fix turn 2, review r1 row 1) ------------------------------------------------------------------------
static void case7() {
    World w;
    std::string why;
    CHECK(load_world(w, make_model(w.m, Fault(), "c7"), &why), "case 7: the toy model with m.ple.layers = {1} loads");
    // (a) the dims
    CHECK(w.d.ple_layers == std::vector<int64_t>({1}), "trunk_dims_from_facts reads m.ple.layers");
    CHECK(w.d.ple_conv_kernel == 3 && w.d.ple_ngram == 2 && w.d.ple_history() == 4, "trunk_dims_from_facts reads m.ple.conv_kernel and m.ple.ngram_size: history = (conv_kernel - 1) x ngram_size");
    CHECK(qwen4::layer_is_ple(w.d, 1) && !qwen4::layer_is_ple(w.d, 0) && !qwen4::layer_is_ple(w.d, 2) && !qwen4::layer_is_ple(w.d, 3), "layer_is_ple: only the layers of m.ple.layers");
    CHECK(qwen4::ple_index(w.d, 1) == 0 && qwen4::ple_index(w.d, 0) == -1, "ple_index: the place of the layer in m.ple.layers");
    qwen4::TrunkDims x;
    qwen4::Qwen4Facts f = w.ldr.facts();
    f.kv["ple.layers"] = "4";
    CHECK(!qwen4::trunk_dims_from_facts(f, 6, x, &why) && why.find("m.ple.layers") != std::string::npos, "a PLE layer outside the trunk (4 >= n_trunk) is refused and named");
    f.kv["ple.layers"] = "1,1";
    CHECK(!qwen4::trunk_dims_from_facts(f, 6, x, &why) && why.find("m.ple.layers") != std::string::npos, "a PLE layer that is not in ascending order (a repeat) is refused");
    f.kv.erase("ple.layers");
    CHECK(!qwen4::trunk_dims_from_facts(f, 6, x, &why) && why.find("m.ple.layers is missing") != std::string::npos, "m.ple.layers missing while the model has m.ple.dim: refused (no silent model without its PLE)");
    f.kv.erase("ple.dim");
    CHECK(qwen4::trunk_dims_from_facts(f, 6, x, &why) && x.ple_layers.empty(), "a model with no PLE facts has no PLE layer");
    f = w.ldr.facts(); f.kv["ple.conv_kernel"] = "1";
    CHECK(!qwen4::trunk_dims_from_facts(f, 6, x, &why) && why.find("m.ple.conv_kernel") != std::string::npos, "m.ple.conv_kernel below 2 is refused");
    // (b) the plan
    const qwen4::TrunkPlan pl = qwen4::trunk_plan(w.d);
    CHECK(pl.ple_hist_b == 4LL * 512 * 4 && pl.ple_snap_b == 6LL * 4 * 512 * 4 && pl.ple_qn_b == 6LL * 512 * 4 && pl.ple_gated_b == 6LL * 512 * 4 && pl.ple_gate_b == 6LL * 2 * 4,
          "trunk_plan: PLE history [history x hc x hidden], snapshots [M_max x history x hc x hidden], postops scratch");
    const qwen4::TrunkAllocPlan ap = qwen4::trunk_alloc_plan(w.d, pl);
    CHECK(ap.n_ple == 1 && ap.total_b == pl.total_b + ap.n_gdn * (pl.gdn_conv_hist_b + pl.gdn_state_b) + ap.n_ple * (pl.ple_hist_b + pl.ple_snap_b), "trunk_alloc_plan: one history and one snapshot array for each PLE layer");
    // (c) the binding
    qwen4::LayerW l1, l0;
    CHECK(qwen4::bind_layer(w.ldr, 1, w.d, kHostResolver, kAnyType, &l1, &why) && l1.ple, "bind_layer: layer 1 is a PLE layer");
    CHECK(l1.p.key.n_in == 256 && l1.p.key.n_out == 512 && l1.p.value.n_in == 256 && l1.p.value.n_out == 256 && l1.p.norm_key.n_in == 512 && l1.p.norm_query.n_in == 512 &&
          l1.p.norm_conv.n_in == 512 && l1.p.conv.n_in == 3 && l1.p.conv.n_out == 512 && l1.p.conv.type == 1 && l1.p.key.name == "blk.1.ple_key.weight",
          "bind_layer: ple_key [hidden, hc x hidden], ple_value [hidden, hidden], three norms [hc x hidden] F32, ple_conv1d [ple.conv_kernel, hc x hidden] F16");
    CHECK(qwen4::bind_layer(w.ldr, 0, w.d, kHostResolver, kAnyType, &l0, &why) && !l0.ple && l0.p.key.p == nullptr, "bind_layer: layer 0 is not a PLE layer (no PLE tensor bound)");
    World wd; Fault fd; fd.drop = "blk.1.ple_conv1d.weight";
    load_world(wd, make_model(wd.m, fd, "c7d"), &why);
    qwen4::LayerW lx;
    CHECK(!qwen4::bind_layer(wd.ldr, 1, wd.d, kHostResolver, kAnyType, &lx, &why) && why.find("blk.1.ple_conv1d.weight") != std::string::npos, "bind_layer: a missing PLE tensor is named");
    World wc; Fault fc; fc.ple_conv_type = T_F32;
    load_world(wc, make_model(wc.m, fc, "c7c"), &why);
    CHECK(!qwen4::bind_layer(wc.ldr, 1, wc.d, kHostResolver, kAnyType, &lx, &why) && why.find("F16") != std::string::npos, "bind_layer: a ple_conv1d that is not F16 is refused (the postops conv reads F16)");
    // (d) the PLE block on the recording ops
    Bufs b;
    make_bufs(w, b);
    CHECK(b.hs.ple_emb != nullptr && b.hs.ple_key != nullptr && b.hs.ple_val != nullptr, "hook scratch: the PLE emb, key and value buffers are carved");
    Rec ops; ops.m = &w.m;
    FakeMoe moe;
    qwen4::Qwen4Hooks hooks(w.d, ops, moe, b.layers, b.hs, b.hc);
    hooks.begin_step(2, 20, 20);
    CHECK(!hooks.ple_block(1, 2) && hooks.why().find("stage_ple") != std::string::npos, "ple_block: the rows of the step were not staged: refused");
    const int32_t tok[2] = {11, 12}, prev[2] = {10, 11};
    CHECK(!hooks.stage_ple(tok, prev, 3) && hooks.why().find("n_tok") != std::string::npos, "stage_ple: another token count than begin_step is refused");
    ops.log.clear();
    CHECK(hooks.stage_ple(tok, prev, 2) && ops.log == std::vector<std::string>({"ple_gather"}) && ops.ple_tokens == std::vector<int32_t>({11, 12}) &&
          ops.ple_prev == std::vector<int32_t>({10, 11}) && ops.ple_emb_seen == b.hs.ple_emb, "stage_ple: one gather of the step tokens and their m.ple.ngram_size - 1 predecessors into the emb buffer");
    ops.log.clear();
    CHECK(hooks.ple_block(1, 2), "ple_block runs at layer 1");
    const std::vector<std::string> want_p = {"mm:blk.1.ple_key.weight", "mm:blk.1.ple_value.weight", "ple:0"};
    CHECK(ops.log == want_p, "PLE block: order = key matmul, value matmul (both of the gathered rows), postops");
    if (ops.log != want_p) { for (const auto& s : ops.log) std::printf("   got %s\n", s.c_str()); }
    CHECK(ops.shapes["blk.1.ple_key.weight"] == std::vector<int>({256, 512, 2}) && ops.shapes["blk.1.ple_value.weight"] == std::vector<int>({256, 256, 2}), "PLE block: key [n_tok, hc x hidden] and value [n_tok, hidden]");
    const qwen4::PleIo& io = ops.ple_io_seen;
    CHECK(ops.ple_idx_seen == 0 && io.n_tok == 2 && io.hidden == b.hc.R && io.key == b.hs.ple_key && io.value == b.hs.ple_val && io.norm_key == &b.layers[1].p.norm_key &&
          io.norm_query == &b.layers[1].p.norm_query && io.norm_conv == &b.layers[1].p.norm_conv && io.conv == &b.layers[1].p.conv,
          "PLE block: the postops update the stream R in place with the layer's norms and conv taps (PLE number 0)");
    CHECK(!hooks.ple_block(0, 2) && hooks.why().find("m.ple.layers") != std::string::npos, "ple_block on a layer that is not in m.ple.layers is refused");
    // (e) the place in the loop: once a step, at layer 1 only, after the FFN of layer 0 and before the attention of layer 1
    hooks.begin_step(2, 22, 22);
    hooks.stage_ple(tok, prev, 2);
    ops.log.clear();
    CHECK(qwen4::trunk_layer_loop(w.d, hooks, 2, &why), "trunk_layer_loop with a PLE layer runs");
    int n_ple = 0; long at_ple = -1, at_ffn0 = -1, at_attn1 = -1;
    for (size_t i = 0; i < ops.log.size(); ++i) {
        if (ops.log[i].rfind("ple:", 0) == 0) { ++n_ple; at_ple = (long) i; }
        if (ops.log[i] == "mm:blk.0.ffn_down_shexp.weight") at_ffn0 = (long) i;
        if (ops.log[i] == "mm:blk.1.attn_qkv_gate.weight" && at_attn1 < 0) at_attn1 = (long) i;
    }
    CHECK(n_ple == 1, "trunk_layer_loop: one PLE postops call a step (m.ple.layers has one layer)");
    CHECK(at_ffn0 >= 0 && at_attn1 >= 0 && at_ffn0 < at_ple && at_ple < at_attn1 && ops.log[(size_t) at_ple - 2] == "mm:blk.1.ple_key.weight",
          "trunk_layer_loop: the PLE block of layer 1 runs after the FFN block of layer 0 and before the attention block of layer 1");
    // (f) a step that was not staged stops the loop at the PLE layer
    hooks.begin_step(2, 24, 24);
    CHECK(!qwen4::trunk_layer_loop(w.d, hooks, 2, &why) && why.find("layer 1") != std::string::npos && why.find("PLE") != std::string::npos, "trunk_layer_loop: no stage_ple for the step: the loop stops at layer 1 and names the PLE block");
    // (g) the card init check of the PLE state (ple_ops_init_check, qwen4_trunk_ops.hpp): the geometry must equal the dims
    qwen4::OpsInit oi;
    oi.dims = w.d;
    std::vector<float> hist(4 * 512), snap(6 * 4 * 512), qn(6 * 512), gated(6 * 512), gate(12);
    CHECK(!qwen4::ple_ops_init_check(oi, &why) && why.find("PLE layer states") != std::string::npos, "ple_ops_init_check: no state for the layer of m.ple.layers is refused");
    oi.ple.push_back({hist.data(), snap.data()});
    oi.ple_qn = qn.data(); oi.ple_gated = gated.data(); oi.ple_gate = gate.data();
    CHECK(!qwen4::ple_ops_init_check(oi, &why) && why.find("table") != std::string::npos, "ple_ops_init_check: no PLE table is refused");
    int table_mark = 0;
    oi.ple_table = reinterpret_cast<strata::kernels::PleTable*>(&table_mark);   // not read by the check
    oi.ple_geom.n_embd = 256; oi.ple_geom.hc = 2; oi.ple_geom.conv_kernel = 3; oi.ple_geom.history_len = 4; oi.ple_geom.rms_eps = 1e-5f;
    oi.ple_consts.ngram_size = 2; oi.ple_consts.heads_per_ngram = 2; oi.ple_consts.ple_head_dim = 128;   // (2 - 1) x 2 heads x 128 = 256 = m.hidden_size
    CHECK(qwen4::ple_ops_init_check(oi, &why), "ple_ops_init_check: a geometry from the dims passes");
    qwen4::OpsInit o2 = oi; o2.ple_geom.history_len = 6;   // a compiled history (dilation 3) on a model whose window is 2
    CHECK(!qwen4::ple_ops_init_check(o2, &why) && why.find("differs from the dims") != std::string::npos, "ple_ops_init_check: a NativePleGeom history that is not (conv_kernel - 1) x ngram_size is refused");
    o2 = oi; o2.ple_geom = strata::kernels::NativePleGeom{};   // the compiled defaults (2560 / 4 / 4 / 9) on another model
    CHECK(!qwen4::ple_ops_init_check(o2, &why) && why.find("differs from the dims") != std::string::npos, "ple_ops_init_check: the compiled default geometry on another model is refused (no compiled 2560 / 4)");
    o2 = oi; o2.ple_consts.ple_head_dim = 96;
    CHECK(!qwen4::ple_ops_init_check(o2, &why) && why.find("hash constants") != std::string::npos, "ple_ops_init_check: hash constants whose row is not m.hidden_size values are refused");
    o2 = oi; o2.dims.ple_layers.clear();
    CHECK(qwen4::ple_ops_init_check(o2, &why), "ple_ops_init_check: a trunk without PLE layers passes");
}

// ---- case 8 (unit Q4-ONE-RUN, the first card run): the tensor forms and types of the real GSQ-RCO file -----------------------------------------------------------
// The file holds attn_q / attn_k / attn_v of a full-attention layer apart (no attn_qkv_gate), the HC matrices in Q8_0 (the HC kernels read BF16) and the PLE conv in
// BF16 (the postops read F16). The binder converts at load; a resolver copies the bytes that it gets (a converted tensor lives only during the call).
static std::vector<std::vector<uint8_t> > g_kept;
const qwen4::Resolver kCopyResolver = [](const qwen4::ld::OneTensorDesc& t) -> const void* {
    g_kept.emplace_back(t.data, t.data + t.bytes);
    return g_kept.back().data();
};
static float bf16_value(const void* p, size_t i) { uint16_t h; std::memcpy(&h, (const uint8_t*) p + 2 * i, 2); const uint32_t u = (uint32_t) h << 16; float f; std::memcpy(&f, &u, 4); return f; }
static void case8() {
    std::string why;
    World w;   // the toy model with the tensor forms of the real file
    w.m.lr = 32;   // a row of up = 1 block of Q8_0
    Fault f;
    f.hc_type = T_Q8_0;
    std::vector<Tn> t = toy_tensors(w.m, f);
    const Toy& m = w.m;
    t.erase(std::remove_if(t.begin(), t.end(), [](const Tn& x) { return x.name == "blk.1.attn_qkv_gate.weight"; }), t.end());
    t.push_back(tn2("blk.1.attn_q.weight", m.hidden, 2 * m.q(), T_BF16));
    t.push_back(tn2("blk.1.attn_k.weight", m.hidden, m.kvh * m.kl, T_BF16));
    t.push_back(tn2("blk.1.attn_v.weight", m.hidden, m.kvh * m.vl, T_BF16));
    for (Tn& x : t) {
        if (x.name == "blk.1.hc_attn_up.weight") {   // Q8_0 blocks: half d = 0.5 (0x3800), q = the index mod 32 minus 16
            for (size_t b = 0; b * 34 < x.data.size(); ++b) {
                x.data[b * 34] = 0x00; x.data[b * 34 + 1] = 0x38;
                for (int j = 0; j < 32; ++j) x.data[b * 34 + 2 + j] = (uint8_t) (int8_t) (j - 16);
            }
        }
        if (x.name == "blk.1.ple_conv1d.weight") {
            x.type = T_BF16;
            x.data.assign(row_b(T_BF16, m.hc * m.hidden) * m.ple_conv, 0);
            x.data[0] = 0xC0; x.data[1] = 0x3F;   // 1.5
            x.data[2] = 0x80; x.data[3] = 0xBE;   // -0.25
        }
    }
    const std::string path = g_tmp + "/toy_c8.gguf";
    CHECK(write_gguf(path, toy_kvs(m, 4), t) && load_world(w, path, &why), "case 8: the toy model in the forms of the real file loads");
    qwen4::LayerW l1;
    const bool ok = qwen4::bind_layer(w.ldr, 1, w.d, kCopyResolver, kAnyType, &l1, &why);
    CHECK(ok, ("case 8: bind_layer of a full-attention layer with attn_q / attn_k / attn_v apart and Q8_0 HC: " + why).c_str());
    if (!ok) return;
    CHECK(!l1.q.qkv_gate.ok() && l1.q.wq.ok() && l1.q.wk.ok() && l1.q.wv.ok() && l1.q.wq.n_out == (int64_t) (2 * m.q()) && l1.q.wk.n_out == (int64_t) (m.kvh * m.kl) && l1.q.wv.n_out == (int64_t) (m.kvh * m.vl),
          "case 8: QSA binds wq (2Q rows), wk, wv and no merged matrix");
    CHECK(l1.hc_attn.up.type == (int) T_BF16 && l1.hc_attn.down.type == (int) T_BF16 && l1.hc_attn.inject.type == (int) T_BF16 && l1.hc_ffn.up.type == (int) T_BF16,
          "case 8: the Q8_0 HC matrices are bound as BF16 (up, down, inject)");
    CHECK(bf16_value(l1.hc_attn.up.p, 0) == -8.0f && bf16_value(l1.hc_attn.up.p, 17) == 0.5f && bf16_value(l1.hc_attn.up.p, 31) == 7.5f && bf16_value(l1.hc_attn.up.p, 32) == -8.0f,
          "case 8: the converted values are d x q (d = 0.5, q = j - 16)");
    CHECK(l1.p.conv.type == (int) T_F16 && ((const uint16_t*) l1.p.conv.p)[0] == 0x3E00 && ((const uint16_t*) l1.p.conv.p)[1] == 0xB400,
          "case 8: the BF16 PLE conv is bound as F16 (1.5 = 0x3E00, -0.25 = 0xB400)");
    // the real file has no output_norm.weight (the final mixer is the output norm): the head norm binds empty; a file that holds it binds it
    qwen4::Wt on;
    CHECK(qwen4::bind_out_norm(w.ldr, w.d, kCopyResolver, &on, &why) && !on.ok(), "case 8: no output_norm.weight in the file: the head takes the mixer output (empty Wt)");
    std::vector<Tn> to = toy_tensors(w.m, f);
    to.push_back(tn1("output_norm.weight", w.m.hidden, T_F32));
    World wo;
    wo.m = w.m;
    const std::string po = g_tmp + "/toy_c8o.gguf";
    CHECK(write_gguf(po, toy_kvs(wo.m, 4), to) && load_world(wo, po, &why) && qwen4::bind_out_norm(wo.ldr, wo.d, kCopyResolver, &on, &why) && on.ok() && on.n_in == (int64_t) w.m.hidden,
          "case 8: a file with output_norm.weight binds it");
    // Q4_K (the MTP block of the file): 256-value blocks convert; a type with no decoder is still refused
    World wk;
    wk.m.lr = 256;   // a row of up = 1 block of Q4_K, a row of down_inject (hc x hidden = 512 values) = 2 blocks
    Fault fk; fk.hc_type = T_Q4_K;
    const std::vector<Tn> tk = toy_tensors(wk.m, fk);
    const std::string pk = g_tmp + "/toy_c8k.gguf";
    CHECK(write_gguf(pk, toy_kvs(wk.m, 4), tk) && load_world(wk, pk, &why), "case 8: the Q4_K toy loads");
    qwen4::LayerW l0;
    const bool okk = qwen4::bind_layer(wk.ldr, 0, wk.d, kCopyResolver, kAnyType, &l0, &why);
    CHECK(okk && l0.hc_attn.up.type == (int) T_BF16 && std::isfinite(bf16_value(l0.hc_attn.up.p, 255)), ("case 8: a Q4_K HC up matrix is bound as BF16: " + why).c_str());
}

// ---- case 9 (unit Q4FIX2 + U-GGUF-TYPES): NaN preservation on conversion and kind==0 BF16 fallback ----
static void case9() {
    std::string why;
    World w;
    w.m.lr = 32;
    Fault f;
    f.hc_type = T_Q8_0;
    std::vector<Tn> t = toy_tensors(w.m, f);
    const Toy& m = w.m;
    const uint16_t nan_d[3] = {0x7FFF, 0xFFFF, 0x7C01};
    for (Tn& x : t) {
        if (x.name == "blk.1.hc_attn_up.weight") {
            for (size_t b = 0; b < 3 && b * 34 + 34 <= x.data.size(); ++b) {
                x.data[b * 34] = (uint8_t) (nan_d[b] & 0xFF); x.data[b * 34 + 1] = (uint8_t) (nan_d[b] >> 8);
                for (int j = 0; j < 32; ++j) x.data[b * 34 + 2 + j] = (uint8_t) (int8_t) (j + 1);
            }
        }
        if (x.name == "blk.1.ple_conv1d.weight") {
            x.type = T_BF16;
            x.data.assign(row_b(T_BF16, m.hc * m.hidden) * m.ple_conv, 0);
            x.data[0] = 0xFF; x.data[1] = 0x7F;   // BF16 0x7FFF
            x.data[2] = 0xFF; x.data[3] = 0xFF;   // BF16 0xFFFF
        }
        if (x.name == "blk.1.attn_output.weight") {
            // Convert kind==0 matrix to Q4_1 (type 3: 20 bytes per 32 values), then require BF16 fallback when tok(3) is false
            const int64_t cols = (int64_t) x.shape[0], rows = (int64_t) x.shape[1];
            x.type = 3u;
            x.data.assign((size_t) (cols / 32) * 20u * (size_t) rows, 0);
            for (int64_t r = 0; r < rows; ++r) {
                uint8_t* row = x.data.data() + (size_t) r * (size_t) (cols / 32) * 20u;
                for (int64_t b = 0; b < cols / 32; ++b) {
                    uint8_t* blk = row + (size_t) b * 20u;
                    blk[0] = 0x00; blk[1] = 0x38; // d = 0.5
                    blk[2] = 0x00; blk[3] = 0xB4; // m = -0.25
                    for (int j = 0; j < 16; ++j) blk[4 + j] = 0x31u; // lo=1, hi=3
                }
            }
        }
    }
    const std::string path = g_tmp + "/toy_c9.gguf";
    CHECK(write_gguf(path, toy_kvs(m, 4), t) && load_world(w, path, &why), "case 9: the toy model with NaN and Q4_1 loads");
    auto f32_bf16 = [](int gt) { return gt == 0 || gt == (int) T_BF16; };
    qwen4::LayerW l1;
    const bool ok = qwen4::bind_layer(w.ldr, 1, w.d, kCopyResolver, f32_bf16, &l1, &why);
    CHECK(ok, ("case 9: bind_layer of the toy model with NaN and Q4_1 values: " + why).c_str());
    if (!ok) return;
    bool nan[3] = {true, true, true};
    for (int b = 0; b < 3; ++b)
        for (int j = 0; j < 32; ++j) nan[b] = nan[b] && std::isnan(bf16_value(l1.hc_attn.up.p, (size_t) (32 * b + j)));
    CHECK(nan[0], "case 9: Q8_0 with d = 0x7FFF converts to BF16 NaN (not -0.0)");
    CHECK(nan[1], "case 9: Q8_0 with d = 0xFFFF converts to BF16 NaN (not +0.0)");
    CHECK(nan[2], "case 9: Q8_0 with d = 0x7C01 converts to BF16 NaN");
    const uint16_t* c = (const uint16_t*) l1.p.conv.p;
    auto f16_nan = [](uint16_t v) { return (v & 0x7C00u) == 0x7C00u && (v & 0x3FFu) != 0; };
    CHECK(f16_nan(c[0]) && f16_nan(c[1]), "case 9: a BF16 NaN of the PLE conv converts to an F16 NaN");
    // Q4_1: d=0.5, m=-0.25 => w[0] = 0.5*1 + (-0.25) = 0.25, w[16] = 0.5*3 + (-0.25) = 1.25
    CHECK(l1.q.wo.type == (int) T_BF16 && std::fabs(bf16_value(l1.q.wo.p, 0) - 0.25f) < 1e-3f && std::fabs(bf16_value(l1.q.wo.p, 16) - 1.25f) < 1e-3f,
          "case 9: kind==0 Q4_1 matrix converts via BF16 when device kernel is absent");
}

// ---- case 10 (FIX-SW1-T3): odd batch_cap() (e.g. m_max=9 on fin-r18i-q4-t3) must keep every HookScratch slice 16-byte aligned ----
static void case10() {
    World w;
    std::string why;
    load_world(w, make_model(w.m, Fault(), "c10"), &why);
    const int64_t caps[] = {1, 7, 8, 9, 33, 36};
    for (int64_t cap : caps) {
        qwen4::TrunkDims d = w.d;
        d.step_cap = cap;
        const int64_t n = qwen4::hook_scratch_floats(d);
        // 256-byte aligned base matching cudaMalloc
        std::vector<uint8_t> raw((size_t) n * sizeof(float) + 256, 0);
        uintptr_t addr = (reinterpret_cast<uintptr_t>(raw.data()) + 255u) & ~(uintptr_t) 255u;
        float* base = reinterpret_cast<float*>(addr);
        const qwen4::HookScratch hs = qwen4::hook_scratch_carve(d, base);
        const void* ptrs[] = {hs.proj, hs.qg, hs.q, hs.k, hs.v, hs.q_idx_raw, hs.q_idx, hs.raw_idx, hs.attn, hs.bo,
                              hs.gdn_qkv, hs.gdn_z, hs.gdn_y, hs.logits, hs.weights, hs.parts,
                              hs.sh_g, hs.sh_u, hs.sh_h, hs.sh_o, hs.sh_gate, hs.ffn_out,
                              hs.ple_emb, hs.ple_key, hs.ple_val, hs.ids};
        bool all16 = true, all_in = true;
        for (const void* p : ptrs) {
            if (p == nullptr) continue;
            const uintptr_t u = reinterpret_cast<uintptr_t>(p);
            if ((u & 15u) != 0) all16 = false;
            if (u < addr || u >= addr + (size_t) n * sizeof(float)) all_in = false;
        }
        CHECK(all16, ("case 10: m_max=" + std::to_string((long long) cap) + " HookScratch pointers must be 16-byte aligned (native_bf16.cu:417 & native_moe.cu:175)").c_str());
        CHECK(all_in, ("case 10: m_max=" + std::to_string((long long) cap) + " HookScratch pointers lie inside hook_scratch_floats").c_str());
        if (cap == 9) {
            // Reproduce exact fin-r18i-q4-t3 P1 crash: 5-token PLE matmul passes s_.ple_emb to bf16_gemv_fp32_mmvf_multi
            struct AlignGuardOps : Rec {
                bool threw = false;
                void matmul(const qwen4::Wt& wt, const float* x, float* y, int n_tok) override {
                    if ((reinterpret_cast<uintptr_t>(x) & 7u) != 0 || n_tok < 1) {
                        threw = true;
                        return;
                    }
                    Rec::matmul(wt, x, y, n_tok);
                }
            };
            AlignGuardOps ops;
            ops.m = &w.m;
            FakeMoe moe;
            std::vector<float> R((size_t) (cap * d.hc_dim()), 0.0f), xn((size_t) (cap * d.hc_dim()), 0.0f),
                lo((size_t) (cap * d.hc_low_rank), 0.0f), inj((size_t) (2 * cap * d.hc_count), 0.0f),
                mixed((size_t) (cap * d.hidden), 0.0f);
            qwen4::HcBufs hc{R.data(), xn.data(), lo.data(), inj.data(), mixed.data()};
            auto layers = qwen4::bind_trunk_or_exit(w.ldr, d, kHostResolver, kAnyType);
            qwen4::Qwen4Hooks hooks(d, ops, moe, layers, hs, hc);
            hooks.begin_step(5, 0, 0);
            const int32_t toks[5] = {1, 2, 3, 4, 5};
            const int32_t prev[10] = {-1, -1, 1, -1, 1, 2, 2, 3, 3, 4};
            CHECK(hooks.stage_ple(toks, prev, 5) && hooks.ple_block(1, 5), "case 10: m_max=9 P1 5-token PLE block runs");
            CHECK(!ops.threw, "case 10: m_max=9 PLE matmul s_.ple_emb satisfies native_bf16.cu:417 8-byte alignment");
        }
    }
}

int main(int argc, char** argv) {
    g_tmp = argc > 1 ? argv[1] : "/tmp";
    case1(); case3(); case4(); case5(); case7(); case8(); case9(); case10();
    if (fails != 0) { std::printf("%d FAIL\n", fails); return 1; }
    std::printf("ALL PASS\n");
    return 0;
}
