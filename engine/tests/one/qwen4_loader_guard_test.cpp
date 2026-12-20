// qwen4_loader_guard_test.cpp - U-B3b-1 host test (DESIGN-QWEN4.md section 5, "3. Host test"). ASD-STE100. Needs g++ only (no CUDA, no model, no box).
// 1. A synthetic 2-shard GGUF v3 fixture with TOY dimensions that are not the Qwen4 dimensions (5 layers, drafter.layers 1, hidden 512, an architecture name that is not
//    the Qwen4 name, merged attn_qkv_gate / ssm_beta_alpha / hc_*_down_inject, blk.4 Q4_K + BF16 as the MTP block, shard 2 per_layer_token_embd.weight Q8_0) loads through
//    Qwen4Loader and slices correctly: the loader holds 0 Qwen4 constants. A missing tensor makes require_tensor() exit 2.
// 2. The facts of the fixture are exported as m.*; qwen4_one_sizes::guard() with the compiled sizes passes, with a changed m.hidden_size it prints [one-fault] and exits 2.
// 3. Each file under one/core and the read split must appear exactly once in the hub.
// Usage: qwen4_loader_guard_test <engine/src folder> [temp folder]
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "qwen4/qwen4_loader.hpp"
#include "qwen4/qwen4_one_sizes.hpp"

namespace {

int g_fail = 0;
void ck(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

// ---- a GGUF v3 writer ----------------------------------------------------------------------------------------------------------------------------
struct Kv { std::string key; uint32_t type; std::vector<uint8_t> val; };
struct Tn { std::string name; std::vector<uint64_t> shape; uint32_t type; std::vector<uint8_t> data; };

void put32(std::vector<uint8_t>& b, uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back((uint8_t) (v >> (8 * i))); }
void put64(std::vector<uint8_t>& b, uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back((uint8_t) (v >> (8 * i))); }
void putstr(std::vector<uint8_t>& b, const std::string& s) { put64(b, s.size()); b.insert(b.end(), s.begin(), s.end()); }

Kv kv_u32(const std::string& k, uint32_t v) { Kv e{k, 4, {}}; put32(e.val, v); return e; }
Kv kv_f32(const std::string& k, float v) { Kv e{k, 6, {}}; uint32_t u; std::memcpy(&u, &v, 4); put32(e.val, u); return e; }
Kv kv_str(const std::string& k, const std::string& v) { Kv e{k, 8, {}}; putstr(e.val, v); return e; }
Kv kv_arr_u32(const std::string& k, const std::vector<uint32_t>& v) {
    Kv e{k, 9, {}}; put32(e.val, 4); put64(e.val, v.size()); for (uint32_t x : v) put32(e.val, x); return e;
}
Kv kv_arr_str(const std::string& k, int n) {
    Kv e{k, 9, {}}; put32(e.val, 8); put64(e.val, (uint64_t) n);
    for (int i = 0; i < n; ++i) putstr(e.val, "t" + std::to_string(i));
    return e;
}

bool write_gguf(const std::string& path, const std::vector<Kv>& kvs, const std::vector<Tn>& tns) {
    std::vector<uint8_t> h;
    h.push_back('G'); h.push_back('G'); h.push_back('U'); h.push_back('F');
    put32(h, 3); put64(h, tns.size()); put64(h, kvs.size());
    for (const Kv& k : kvs) { putstr(h, k.key); put32(h, k.type); h.insert(h.end(), k.val.begin(), k.val.end()); }
    uint64_t off = 0;
    std::vector<uint64_t> offs;
    for (const Tn& t : tns) {
        offs.push_back(off);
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

// byte sizes of the types that the fixture uses (the GGUF block sizes; written here on purpose, not taken from the code under test)
constexpr uint32_t T_F32 = 0, T_Q8_0 = 8, T_Q4_K = 12, T_BF16 = 30;
uint64_t row_b(uint32_t type, uint64_t ne0) {
    switch (type) {
    case T_F32: return ne0 * 4;
    case T_BF16: return ne0 * 2;
    case T_Q8_0: return ne0 / 32 * 34;
    case T_Q4_K: return ne0 / 256 * 144;
    }
    return 0;
}
// A tensor whose row r holds the byte marker(r) in every byte of the row: a slice is checked by its first byte.
uint8_t marker(uint64_t r) { return (uint8_t) ((r * 7 + 3) & 0xFF); }
Tn tn2(const std::string& name, uint64_t ne0, uint64_t rows, uint32_t type) {
    Tn t{name, {ne0, rows}, type, {}};
    const uint64_t rb = row_b(type, ne0);
    for (uint64_t r = 0; r < rows; ++r) t.data.insert(t.data.end(), rb, marker(r));
    return t;
}
Tn tn1(const std::string& name, uint64_t ne0, uint32_t type) { Tn t{name, {ne0}, type, {}}; t.data.assign(row_b(type, ne0), 0x11); return t; }

// ---- the toy model: NOT the Qwen4 dimensions, NOT the Qwen4 architecture name ------------------------------------------------------------------------
struct Toy {
    uint32_t layers = 5, drafter = 1, hidden = 512, heads = 3, kvh = 1, klen = 16, vlen = 8;
    uint32_t ssm_state = 8, ssm_group = 2, ssm_inner = 48, ssm_rank = 6, hc = 3, hc_lr = 5, vocab = 37;
    const char* arch = "toyarch";
    uint32_t q() const { return heads * klen; }
    uint32_t full_rows() const { return 2 * q() + kvh * klen + kvh * vlen; }
    uint32_t gdn_rows() const { return 2 * ssm_state * ssm_group + 2 * ssm_inner; }
};

std::vector<Kv> toy_kvs(const Toy& m, int split_no, int tensors_total) {
    const std::string a = std::string(m.arch) + ".";
    std::vector<Kv> k;
    if (split_no == 0) {
        k.push_back(kv_str("general.architecture", m.arch));
        k.push_back(kv_str("general.name", "toy model"));
        k.push_back(kv_u32(a + "block_count", m.layers));
        k.push_back(kv_u32(a + "embedding_length", m.hidden));
        k.push_back(kv_u32(a + "embedding_length_per_layer_input", 32));
        k.push_back(kv_u32(a + "context_length", 4096));
        k.push_back(kv_u32(a + "attention.head_count", m.heads));
        k.push_back(kv_u32(a + "attention.head_count_kv", m.kvh));
        k.push_back(kv_u32(a + "attention.key_length", m.klen));
        k.push_back(kv_u32(a + "attention.value_length", m.vlen));
        k.push_back(kv_f32(a + "attention.layer_norm_rms_epsilon", 1e-5f));
        k.push_back(kv_u32(a + "attention.indexer.head_count", 2));
        k.push_back(kv_u32(a + "attention.indexer.key_length", 16));
        k.push_back(kv_u32(a + "attention.indexer.top_k", 8));
        k.push_back(kv_u32(a + "expert_count", 6));
        k.push_back(kv_u32(a + "expert_used_count", 2));
        k.push_back(kv_u32(a + "expert_feed_forward_length", 64));
        k.push_back(kv_u32(a + "expert_shared_feed_forward_length", 64));
        k.push_back(kv_u32(a + "rope.dimension_count", 8));
        k.push_back(kv_f32(a + "rope.freq_base", 10000.0f));
        k.push_back(kv_u32(a + "nextn_predict_layers", m.drafter));
        k.push_back(kv_u32(a + "ple.conv_kernel", 3));
        k.push_back(kv_u32(a + "ple.eos_token_id", 7));
        k.push_back(kv_u32(a + "ple.heads_per_ngram", 2));
        k.push_back(kv_u32(a + "ple.image_token_id", 9));
        k.push_back(kv_u32(a + "ple.ngram_size", 2));
        k.push_back(kv_u32(a + "hyper_connection.count", m.hc));
        k.push_back(kv_u32(a + "hyper_connection.low_rank", m.hc_lr));
        k.push_back(kv_arr_u32(a + "rope.dimension_sections", {2, 2, 2, 0}));
        k.push_back(kv_u32(a + "ssm.conv_kernel", 3));
        k.push_back(kv_u32(a + "ssm.group_count", m.ssm_group));
        k.push_back(kv_u32(a + "ssm.inner_size", m.ssm_inner));
        k.push_back(kv_u32(a + "ssm.state_size", m.ssm_state));
        k.push_back(kv_u32(a + "ssm.time_step_rank", m.ssm_rank));
        k.push_back(kv_u32(a + "full_attention_interval", 4));
        k.push_back(kv_arr_u32(a + "ple.layers", {1}));
        k.push_back(kv_arr_u32(a + "ple.head_offsets", {0, 100}));
        k.push_back(kv_arr_u32(a + "ple.head_vocab_sizes", {100, 101}));
        k.push_back(kv_arr_u32(a + "ple.layer_multipliers", {5, 7}));
        k.push_back(kv_u32("tokenizer.ggml.eos_token_id", 3));
        k.push_back(kv_u32("tokenizer.ggml.padding_token_id", 4));
        k.push_back(kv_arr_str("tokenizer.ggml.tokens", (int) m.vocab));
    }
    k.push_back(kv_u32("split.no", (uint32_t) split_no));
    k.push_back(kv_u32("split.count", 2));
    k.push_back(kv_u32("split.tensors.count", (uint32_t) tensors_total));
    return k;
}

std::vector<Tn> shard1_tensors(const Toy& m) {
    std::vector<Tn> t;
    t.push_back(tn2("token_embd.weight", m.hidden, m.vocab, T_BF16));
    const uint32_t trunk = m.layers - m.drafter;
    for (uint32_t il = 0; il < trunk; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        const bool full = (il + 1) % 4 == 0;   // the toy full-attention rule (every 4th layer)
        t.push_back(tn2(b + "attn_qkv_gate.weight", m.hidden, full ? m.full_rows() : m.gdn_rows(), T_Q4_K));
        if (!full) t.push_back(tn2(b + "ssm_beta_alpha.weight", m.hidden, 2 * m.ssm_rank, il % 2 ? T_Q4_K : T_BF16));
        t.push_back(tn2(b + "hc_attn_down_inject.weight", m.hc * m.hidden, m.hc_lr + m.hc, T_Q4_K));
        t.push_back(tn2(b + "hc_ffn_down_inject.weight", m.hc * m.hidden, m.hc_lr + m.hc, T_Q4_K));
        t.push_back(tn1(b + "attn_norm.weight", m.hidden, T_F32));
    }
    for (uint32_t il = trunk; il < m.layers; ++il) {   // the MTP block: Q4_K and BF16 tensors only
        const std::string b = "blk." + std::to_string(il) + ".";
        t.push_back(tn2(b + "nextn_proj.weight", m.hidden, 8, T_Q4_K));
        t.push_back(tn2(b + "ffn_down_shexp.weight", 64, 8, T_BF16));
        t.push_back(tn2(b + "ffn_gate_inp.weight", m.hidden, 6, T_BF16));
        t.push_back(tn2(b + "ffn_up_shexp.weight", m.hidden, 8, T_Q4_K));
    }
    return t;
}
std::vector<Tn> shard2_tensors() { return {tn2("per_layer_token_embd.weight", 32, 20, T_Q8_0)}; }

// ---- a child process: the exit code and the stderr text ------------------------------------------------------------------------------------------
int run_child(const std::function<void()>& fn, std::string* err_text) {
    int pe[2];
    if (pipe(pe) != 0) return -1;
    std::fflush(stdout); std::fflush(stderr);
    const pid_t pid = fork();
    if (pid == 0) {
        dup2(pe[1], 2); close(pe[0]); close(pe[1]);
        fn();
        std::fflush(stderr);
        _exit(0);
    }
    close(pe[1]);
    char buf[512];
    ssize_t r;
    err_text->clear();
    while ((r = read(pe[0], buf, sizeof buf)) > 0) err_text->append(buf, (size_t) r);
    close(pe[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -2;
}

bool has(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

std::string slurp(const std::string& p) { std::ifstream f(p, std::ios::binary); std::stringstream ss; ss << f.rdbuf(); return ss.str(); }

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <engine/src folder> [temp folder]\n", argv[0]); return 2; }
    const std::string src = argv[1];
    std::string tmp;
    if (argc > 2) tmp = argv[2];
    else { const char* t = std::getenv("TMPDIR"); std::string tpl = std::string(t != nullptr && *t != '\0' ? t : "/tmp") + "/qwen4_ld_test.XXXXXX"; std::vector<char> b(tpl.begin(), tpl.end()); b.push_back(0); if (mkdtemp(b.data()) == nullptr) return 2; tmp = b.data(); }
    ::mkdir(tmp.c_str(), 0755);

    // ---- fixture ----
    Toy toy;
    auto t1 = shard1_tensors(toy);
    auto t2 = shard2_tensors();
    const int total = (int) (t1.size() + t2.size());
    const std::string p1 = tmp + "/toy-00001-of-00002.gguf", p2 = tmp + "/toy-ngram-Q8_0.gguf";
    ck(write_gguf(p1, toy_kvs(toy, 0, total), t1) && write_gguf(p2, toy_kvs(toy, 1, total), t2), "the 2-shard toy GGUF v3 fixture is written (hidden 512, 5 layers, drafter.layers 1)");

    // ---- 1. load ----
    qwen4::Qwen4Loader L;
    std::string why;
    const bool opened = L.open({p1, p2}, &why);
    ck(opened, "Qwen4Loader opens shard 1 + shard 2 (" + why + ")");
    if (!opened) { std::printf("FAILED %d\n", g_fail); return 1; }
    ck(L.dir().file_count() == 2, "the directory has 2 files");
    ck(L.dir().size() == (size_t) total, "the directory has every tensor of both shards");
    ck(L.n_layers() == 5 && L.n_drafter() == 1 && L.n_trunk() == 4, "n_trunk = num_hidden_layers - drafter.layers = 4 (from the file, not a constant)");
    ck(L.facts().arch == "toyarch", "the architecture name is read from the file");
    ck(L.facts().num("hidden_size") == 512 && L.facts().num("ssm.time_step_rank") == 6 && L.facts().num("hc.count") == 3 && L.facts().num("vocab_size") == 37,
       "facts: hidden_size 512, ssm.time_step_rank 6, hc.count 3, vocab_size 37 (length of the token list)");
    ck(L.facts().list("rope.sections").size() == 4 && L.facts().list("ple.head_offsets").size() == 2 && L.facts().num("eos_token_id") == 3 && L.facts().num("pad_token_id") == 4,
       "facts: rope.sections and ple.head_offsets are lists; eos_token_id 3, pad_token_id 4");
    {   // export
        strata_one_facts f = {nullptr, 0, 0};
        L.export_facts(&f);
        ck(strata_one_fact_num(&f, "m.hidden_size", -1) == 512 && std::strcmp(strata_one_get(&f, "m.container"), "gguf") == 0 && strata_one_fact_num(&f, "m.vocab", -1) == 37 && strata_one_fact_num(&f, "m.attn.heads", -1) == 3,
           "export: m.hidden_size, m.attn.heads, m.vocab (key map of m.vocab_size), m.container = gguf");
        strata_one_facts_free(&f);
    }
    for (int il = 0; il < L.n_trunk(); ++il) if (L.trunk_layer(il).empty()) ck(false, "trunk layer is empty");
    ck(L.drafter_layer(0).size() == 4 && L.drafter_tensor_count() == 4, "blk.4 (blk.<n_trunk>) is the drafter view: 4 tensors");
    {
        int q4k = 0, bf16 = 0;
        for (const auto* t : L.drafter_layer(0)) { if (t->native == (int) T_Q4_K) ++q4k; if (t->native == (int) T_BF16) ++bf16; }
        ck(q4k == 2 && bf16 == 2, "the drafter view has Q4_K (12) and BF16 (30) tensors");
    }
    {
        const auto* ple = L.dir().find("per_layer_token_embd.weight");
        ck(ple != nullptr && ple->native == (int) T_Q8_0 && ple->file_idx == 1 && ple->bytes == 20 * 34, "per_layer_token_embd.weight is Q8_0 in shard 2");
        bool in_global = false;
        for (const auto* t : L.global_tensors()) if (t == ple) in_global = true;
        ck(in_global, "per_layer_token_embd.weight is a tensor of no block");
    }

    // ---- 2. the merged tensors: zero-copy views ----
    {   // full attention (layer 3): [q | gate] for each head, then k, then v
        const auto& m = L.layer_tensor(3, "attn_qkv_gate.weight");
        ck(L.qkv_gate_form(m) == 1, "the layer-3 attn_qkv_gate has the full-attention width (2Q + KV_k + KV_v rows)");
        const auto v = L.split_attn_qkv_gate(m);
        const uint64_t rb = row_b(T_Q4_K, 512);
        bool ok = v.wq.size() == 3 && v.w_gate.size() == 3;
        for (uint32_t h = 0; ok && h < toy.heads; ++h) {
            ok = ok && v.wq[h].shape[1] == (int64_t) toy.klen && v.w_gate[h].shape[1] == (int64_t) toy.klen
                 && v.wq[h].data == m.data + (uint64_t) (h * 2 * toy.klen) * rb && v.w_gate[h].data == m.data + (uint64_t) (h * 2 * toy.klen + toy.klen) * rb
                 && v.wq[h].data[0] == marker(h * 2 * toy.klen) && v.w_gate[h].data[0] == marker(h * 2 * toy.klen + toy.klen)
                 && v.wq[h].off == m.off + (uint64_t) (h * 2 * toy.klen) * rb && v.wq[h].bytes == (uint64_t) toy.klen * rb;
        }
        ck(ok, "wq / w_gate: heads views of key_length rows, de-interleaved, zero-copy (data, off, bytes, first row marker)");
        ck(v.wk.shape[1] == (int64_t) (toy.kvh * toy.klen) && v.wk.data == m.data + (uint64_t) (2 * toy.q()) * rb && v.wk.data[0] == marker(2 * toy.q()),
           "wk: kv_heads * key_length rows after the 2Q rows");
        ck(v.wv.shape[1] == (int64_t) (toy.kvh * toy.vlen) && v.wv.data == m.data + (uint64_t) (2 * toy.q() + toy.kvh * toy.klen) * rb && v.wv.data[0] == marker(2 * toy.q() + toy.kvh * toy.klen)
               && v.wv.bytes == (uint64_t) (toy.kvh * toy.vlen) * rb && v.wk.bytes + v.wv.bytes + 2 * (uint64_t) toy.q() * rb == m.bytes,
           "wv: kv_heads * value_length rows; the parts add up to the merged bytes");
    }
    {   // GDN (layer 0)
        const auto& m = L.layer_tensor(0, "attn_qkv_gate.weight");
        ck(L.qkv_gate_form(m) == 2, "the layer-0 attn_qkv_gate has the GDN width (2 * state * group + 2 * inner rows)");
        const auto v = L.split_gdn_qkv_gate(m);
        const uint64_t rb = row_b(T_Q4_K, 512);
        const uint32_t qkv = 2 * toy.ssm_state * toy.ssm_group + toy.ssm_inner;
        ck(v.attn_qkv.shape[1] == (int64_t) qkv && v.attn_gate.shape[1] == (int64_t) toy.ssm_inner && v.attn_gate.data == m.data + (uint64_t) qkv * rb && v.attn_gate.data[0] == marker(qkv),
           "attn_qkv_gate (GDN): qkv rows then gate rows");
    }
    {   // ssm_beta_alpha: both a Q4_K (layer 1) and a BF16 (layer 0) tensor
        for (int il = 0; il < 2; ++il) {
            const auto& m = L.layer_tensor(il, "ssm_beta_alpha.weight");
            const auto v = L.split_ssm_beta_alpha(m);
            const uint64_t rb = row_b((uint32_t) m.native, 512);
            ck(v.first.shape[1] == (int64_t) toy.ssm_rank && v.second.shape[1] == (int64_t) toy.ssm_rank && v.second.data == m.data + (uint64_t) toy.ssm_rank * rb && v.second.data[0] == marker(toy.ssm_rank),
               std::string("ssm_beta_alpha of layer ") + std::to_string(il) + " (" + m.type_name + "): beta and alpha, time_step_rank rows each");
        }
    }
    {
        for (const char* nm : {"hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"}) {
            const auto& m = L.layer_tensor(2, nm);
            const auto v = L.split_hc_down_inject(m);
            const uint64_t rb = row_b(T_Q4_K, (uint64_t) toy.hc * toy.hidden);
            ck(v.first.shape[1] == (int64_t) toy.hc_lr && v.second.shape[1] == (int64_t) toy.hc && v.second.off == m.off + (uint64_t) toy.hc_lr * rb && v.second.data[0] == marker(toy.hc_lr) && v.first.bytes + v.second.bytes == m.bytes,
               std::string(nm) + ": down (low_rank rows) and inject (hc.count rows)");
        }
    }
    {   // slice_rows_view alone
        const auto& m = L.layer_tensor(3, "attn_qkv_gate.weight");
        const auto v = qwen4::slice_rows_view(m, 5, 2);
        ck(v.off == m.off + 5 * row_b(T_Q4_K, 512) && v.shape[0] == 512 && v.shape[1] == 2 && v.bytes == 2 * row_b(T_Q4_K, 512) && v.native == (int) T_Q4_K && v.file_idx == m.file_idx,
           "slice_rows_view: off = merged.off + row0 * row_bytes(native, shape[0])");
    }

    // ---- 3. faults ----
    std::string e;
    int rc = run_child([&] { (void) L.require_tensor("blk.0.no_such_tensor.weight"); }, &e);
    ck(rc == 2 && has(e, "[one-fault]") && has(e, "QWEN4_LOAD") && has(e, "blk.0.no_such_tensor.weight"), "require_tensor() of a missing tensor: [one-fault] QWEN4_LOAD and exit 2");
    rc = run_child([&] { (void) L.require_tensor("token_embd.weight"); std::fprintf(stderr, "found\n"); }, &e);
    ck(rc == 0 && has(e, "found"), "require_tensor() of a tensor that is there returns");
    rc = run_child([&] { (void) qwen4::slice_rows_view(L.layer_tensor(3, "attn_qkv_gate.weight"), 100, 50); }, &e);
    ck(rc == 2 && has(e, "[one-fault]") && has(e, "outside"), "slice_rows_view() out of range: exit 2");
    rc = run_child([&] { (void) L.split_attn_qkv_gate(L.layer_tensor(0, "attn_qkv_gate.weight")); }, &e);
    ck(rc == 2 && has(e, "[one-fault]") && has(e, "the facts say"), "split of a merged tensor of another shape: exit 2");
    {
        qwen4::Qwen4Loader bad;
        std::string w2;
        const std::string pbad = tmp + "/toy-bad.gguf";
        auto kb = toy_kvs(toy, 0, 1);
        kb.erase(std::remove_if(kb.begin(), kb.end(), [](const Kv& k) { return k.key == "split.no" || k.key == "split.count" || k.key == "split.tensors.count" || k.key == "toyarch.ssm.time_step_rank"; }), kb.end());
        write_gguf(pbad, kb, {tn2("token_embd.weight", 512, 4, T_BF16)});
        ck(!bad.open({pbad}, &w2) && has(w2, "toyarch.ssm.time_step_rank"), "a file without a required key is refused and the key is named");
        rc = run_child([&] { qwen4::Qwen4Loader b2; b2.open_or_exit({pbad}); }, &e);
        ck(rc == 2 && has(e, "[one-fault]") && has(e, "QWEN4_LOAD"), "open_or_exit() of a bad file: exit 2");
    }

    // ---- 4. the size guard ----
    {
        strata_one_facts f = {nullptr, 0, 0};
        for (int i = 0; i < qwen4_one_sizes::kGuardCount; ++i) strata_one_set_num(&f, qwen4_one_sizes::kQwen4SizesGuard[i].key, (long long) qwen4_one_sizes::kQwen4SizesGuard[i].compiled);
        ck(qwen4_one_sizes::check(&f, stderr) == 0, "guard: the facts equal to the compiled sizes agree");
        ck(qwen4_one_sizes::guard(&f, stderr) == 0, "guard() returns 0 when the facts agree");
        strata_one_set_num(&f, "m.hidden_size", 512);   // mutate m.hidden_size
        char path[512];
        std::snprintf(path, sizeof path, "%s/guard.err", tmp.c_str());
        std::FILE* log = std::fopen(path, "w");
        const int n = qwen4_one_sizes::check(&f, log);
        std::fclose(log);
        const std::string line = slurp(path);
        ck(n == 1 && has(line, "[one-fault] STRATA_ONE_GUARD") && has(line, "m.hidden_size is 512") && has(line, "kQwen4Hidden"), "guard: a changed m.hidden_size prints the [one-fault] line (1 size differs)");
        rc = run_child([&] { qwen4_one_sizes::guard(&f, stderr); std::fprintf(stderr, "went on\n"); }, &e);
        ck(rc == 2 && has(e, "[one-fault]") && !has(e, "went on"), "guard(): a changed m.hidden_size exits 2");
        strata_one_facts_free(&f);
        strata_one_facts toyf = {nullptr, 0, 0};
        L.export_facts(&toyf);
        ck(qwen4_one_sizes::check(&toyf, nullptr) > 0, "guard: the toy facts (hidden 512) differ from the compiled Qwen4 sizes");
        strata_one_facts_free(&toyf);
    }

    // ---- 5. the hub and the source files ----
    {
        const std::filesystem::path core = src + "/one/core";
        std::multiset<std::string> files, includes;
        for (const auto& en : std::filesystem::recursive_directory_iterator(core)) {
            if (en.is_regular_file()) files.insert("../one/core/" + en.path().lexically_relative(core).generic_string());
        }
        ck(files.size() == qwen4_one_hub::kCoreHeaders && qwen4_one_hub::kCoreHeaders == 60,
           "the hub count matches all files under one/core (" + std::to_string(files.size()) + ")");

        std::istringstream hub(slurp(src + "/qwen4/qwen4_one_hub.hpp"));
        int read_split = 0;
        for (std::string line; std::getline(hub, line);) {
            std::istringstream row(line);
            std::string directive, target;
            if (!(row >> directive >> std::quoted(target)) || directive != "#include") continue;
            if (target == "../one/opt/one_read_split.hpp") ++read_split;
            else includes.insert(target);
        }
        ck(includes.size() == qwen4_one_hub::kCoreHeaders && includes == files,
           "the hub includes each core path exactly once (" + std::to_string(includes.size()) + ")");
        ck(read_split == 1, "the hub includes one_read_split.hpp exactly once");
        const char* bad[] = {"qwen4exp", "2048", "4096", "8192", "9216", "12288", "248320", "248046", "248044", "10000019", "1048576"};
        for (const char* f : {"qwen4_loader.hpp", "qwen4_one_hub.hpp", "qwen4_one_sizes.hpp"}) {
            const std::string s = slurp(src + "/qwen4/" + f);
            bool clean = !s.empty();
            for (const char* b : bad) if (has(s, b)) { clean = false; std::printf("     %s holds the literal %s\n", f, b); }
            ck(clean, std::string(f) + " holds no Qwen4 literal (name, size, id)");
        }
    }

    std::printf(g_fail == 0 ? "ALL PASS\n" : "FAILED %d\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
