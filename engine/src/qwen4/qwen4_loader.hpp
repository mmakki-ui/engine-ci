// qwen4_loader.hpp - U-B3b-1 (step B3b, DESIGN-QWEN4.md section 5). ASD-STE100. Host header, C++17.
// The multi-shard GGUF loader of strata-qwen4, on loader::OneTensorDir (core/one_loader.hpp).
// Holds NO model name, NO model size and NO PC constant. Each number comes from the GGUF metadata of the file (struct Qwen4Facts, the facts m.*).
// The schema names of the GGUF keys (<arch>.block_count, ...) are the data table kKeyRows below (the same table as QWEN4_KEY_MAP of tools/one/s1_model_facts.py).
// Parts:
//   (1) Qwen4Facts: the facts of the file (key -> text), exported to strata_one_facts as m.<key>, with m.container = gguf.
//   (2) Qwen4Loader: opens shard 1 (the patched GSQ-RCO file) and the companion shards (the side table, ngram-Q8_0.gguf) through strata::GgufModel and
//       OneTensorDir::add_gguf(); n_trunk = m.num_hidden_layers - m.drafter.layers; blk.0..blk.<n_trunk-1> = trunk, blk.<n_trunk>..blk.<num_hidden_layers-1> = the drafter view.
//   (3) require_tensor(): a tensor that is not in the directory is a fault: [one-fault] QWEN4_LOAD and exit 2.
//   (4) slice_rows_view(): a zero-copy view of rows of a merged row-major tensor. The widths of the merged tensors come from m.* only (Conflict C2: the file has the
//       merged tensors of llama.cpp: attn_qkv_gate, ssm_beta_alpha, hc_attn_down_inject, hc_ffn_down_inject). Zero offline conversion file.
#pragma once

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "qwen4_one_hub.hpp"
#include "strata/artifact/gguf_reader.hpp"

namespace qwen4 {

namespace ld = strata::one::loader;

// ---- the fault (one rule: one [one-fault] line, exit 2) ----------------------------------------------------------------------------------------
[[noreturn]] inline void die(std::FILE* err, const std::string& why) {
    strata_one_fault(err != nullptr ? err : stderr, "QWEN4_LOAD", why.c_str());
    std::fflush(err != nullptr ? err : stderr);
    strata_one_fatal_exit(2);
    std::abort();   // not reached: strata_one_fatal_exit does not return
}

// ---- (1) the facts ------------------------------------------------------------------------------------------------------------------------------
// One row: the GGUF key (arch_prefix 1: "<general.architecture>.<gguf>"; 0: the key as it is), the fact key (m.<fact>), required 1/0.
struct KeyRow { const char* gguf; const char* fact; int arch_prefix; int required; };
inline const KeyRow kKeyRows[] = {
    // the base keys (the 24 keys of desk/qwen4/box-reads/read4-gguf-header.txt)
    {"block_count", "num_hidden_layers", 1, 1},
    {"embedding_length", "hidden_size", 1, 1},
    {"embedding_length_per_layer_input", "ple.dim", 1, 1},
    {"context_length", "context_length", 1, 1},
    {"attention.head_count", "attn.heads", 1, 1},
    {"attention.head_count_kv", "attn.kv_heads", 1, 1},
    {"attention.key_length", "attn.key_length", 1, 1},
    {"attention.value_length", "attn.value_length", 1, 1},
    {"attention.layer_norm_rms_epsilon", "rms_eps", 1, 1},
    {"attention.indexer.head_count", "indexer.heads", 1, 1},
    {"attention.indexer.key_length", "indexer.key_length", 1, 1},
    {"attention.indexer.top_k", "indexer.top_k", 1, 1},
    {"expert_count", "n_routed_experts", 1, 1},
    {"expert_used_count", "num_experts_per_tok", 1, 1},
    {"expert_feed_forward_length", "intermediate_size", 1, 1},
    {"expert_shared_feed_forward_length", "shared_intermediate_size", 1, 1},
    {"rope.dimension_count", "rope.dim", 1, 1},
    {"rope.freq_base", "rope.freq_base", 1, 1},
    {"nextn_predict_layers", "drafter.layers", 1, 1},
    {"ple.conv_kernel", "ple.conv_kernel", 1, 1},
    {"ple.eos_token_id", "ple.eos_token_id", 1, 1},
    {"ple.heads_per_ngram", "ple.heads_per_ngram", 1, 1},
    {"ple.image_token_id", "ple.image_token_id", 1, 1},
    {"ple.ngram_size", "ple.ngram_size", 1, 1},
    // the extended keys that the slicer, the cache and the PLE tables need (required: the model loader of llama.cpp stops without them)
    {"hyper_connection.count", "hc.count", 1, 1},
    {"hyper_connection.low_rank", "hc.low_rank", 1, 1},
    {"rope.dimension_sections", "rope.sections", 1, 1},
    {"ssm.conv_kernel", "ssm.conv_kernel", 1, 1},
    {"ssm.group_count", "ssm.group_count", 1, 1},
    {"ssm.inner_size", "ssm.inner_size", 1, 1},
    {"ssm.state_size", "ssm.state_size", 1, 1},
    {"ssm.time_step_rank", "ssm.time_step_rank", 1, 1},
    // optional: written when the file has the key
    {"full_attention_interval", "full_attn_interval", 1, 0},
    {"ple.layers", "ple.layers", 1, 0},
    {"ple.head_offsets", "ple.head_offsets", 1, 0},
    {"ple.head_vocab_sizes", "ple.head_vocab_sizes", 1, 0},
    {"ple.layer_multipliers", "ple.layer_multipliers", 1, 0},
    {"vocab_size", "vocab_size", 1, 0},                          // else the length of tokenizer.ggml.tokens
    {"tokenizer.ggml.eos_token_id", "eos_token_id", 0, 0},
    {"tokenizer.ggml.padding_token_id", "pad_token_id", 0, 0},
};
inline constexpr const char* kTokensKey = "tokenizer.ggml.tokens";

// The text of one GGUF value. A number is text; an array of numbers is "a,b,c". A string or a nested array: "" (not a fact).
inline std::string meta_text(const strata::MetaValue& v) {
    using strata::MetaType;
    char b[64];
    switch (v.type) {
    case MetaType::F32: case MetaType::F64:
        std::snprintf(b, sizeof b, "%.17g", v.f);
        return b;
    case MetaType::I8: case MetaType::I16: case MetaType::I32: case MetaType::I64:
        std::snprintf(b, sizeof b, "%" PRId64, (int64_t) v.u);
        return b;
    case MetaType::BOOL: case MetaType::U8: case MetaType::U16: case MetaType::U32: case MetaType::U64:
        std::snprintf(b, sizeof b, "%" PRIu64, v.u);
        return b;
    case MetaType::STRING:
        return v.s;
    case MetaType::ARRAY: {
        if (v.items.empty() || v.items.size() != v.count) return "";   // a cut array is not a fact
        std::string s;
        for (size_t i = 0; i < v.items.size(); ++i) {
            if (v.items[i].type == MetaType::STRING || v.items[i].type == MetaType::ARRAY) return "";
            if (i != 0) s += ',';
            s += meta_text(v.items[i]);
        }
        return s;
    }
    }
    return "";
}

struct Qwen4Facts {
    std::string arch;                          // general.architecture (read from the file)
    std::map<std::string, std::string> kv;     // fact key (without "m.") -> text

    bool has(const std::string& k) const { return kv.find(k) != kv.end(); }
    const std::string* get(const std::string& k) const { const auto it = kv.find(k); return it == kv.end() ? nullptr : &it->second; }
    // The integer of a fact, or `dflt` when the fact is missing or is not a whole number.
    long long num(const std::string& k, long long dflt = -1) const {
        const std::string* s = get(k);
        if (s == nullptr || s->empty()) return dflt;
        char* end = nullptr;
        const long long v = std::strtoll(s->c_str(), &end, 10);
        return (*end == '\0') ? v : dflt;
    }
    // The numbers of a list fact ("a,b,c"); empty when the fact is missing.
    std::vector<long long> list(const std::string& k) const {
        std::vector<long long> out;
        const std::string* s = get(k);
        if (s == nullptr) return out;
        size_t p = 0;
        while (p <= s->size()) {
            const size_t q = s->find(',', p);
            const std::string t = s->substr(p, q == std::string::npos ? std::string::npos : q - p);
            out.push_back(std::strtoll(t.c_str(), nullptr, 10));
            if (q == std::string::npos) break;
            p = q + 1;
        }
        return out;
    }

    // Reads the facts from the metadata shard (shard 1) of a model. false: `why` names the missing or bad key.
    bool read(const strata::GgufModel& m, std::string* why) {
        const strata::GgufFile& g = m.meta();
        const strata::MetaValue* a = g.get("general.architecture");
        if (a == nullptr || a->type != strata::MetaType::STRING || a->s.empty()) {
            if (why != nullptr) *why = "shard 1 has no general.architecture";
            return false;
        }
        arch = a->s;
        kv.clear();
        kv["arch"] = arch;
        for (const KeyRow& r : kKeyRows) {
            const std::string key = r.arch_prefix ? arch + "." + r.gguf : std::string(r.gguf);
            const strata::MetaValue* v = g.get(key);
            const std::string t = v != nullptr ? meta_text(*v) : std::string();
            if (t.empty()) {
                if (r.required) {
                    if (why != nullptr) *why = "shard 1 has no usable metadata key " + key + " (the fact m." + r.fact + ")";
                    return false;
                }
                continue;
            }
            kv[r.fact] = t;
        }
        if (!has("vocab_size")) {   // the vocabulary size is the length of the token list
            const strata::MetaValue* tk = g.get(kTokensKey);
            if (tk != nullptr && tk->type == strata::MetaType::ARRAY && tk->count > 0) kv["vocab_size"] = std::to_string(tk->count);
        }
        return true;
    }

    // Exports every fact as m.<key> and sets m.container = gguf (loader::set_container_fact).
    void export_to(strata_one_facts* f) const {
        for (const auto& e : kv) strata_one_set(f, ("m." + e.first).c_str(), e.second.c_str());
        ld::set_container_fact(f, ld::Format::Gguf);
    }
};

// ---- (4) row slices ----------------------------------------------------------------------------------------------------------------------------
// The bytes of one row (shape[0] elements) of a tensor of the GGUF type `native`; 0 when the type has no block geometry or the row is not whole blocks.
inline uint64_t row_bytes(int native, int64_t ne0) {
    int be = 0, bb = 0;
    if (native < 0 || ne0 <= 0 || !strata::block_geometry((uint32_t) native, be, bb) || be <= 0 || ne0 % be != 0) return 0;
    return (uint64_t) (ne0 / be) * (uint64_t) bb;
}

// Rows [row0, row0 + nrows) of a 2-D row-major tensor, as a view: same file, offset = merged.off + row0 * row_bytes(merged.native, merged.shape[0]), same mapped bytes.
// A quantized row is self-contained (it is blocked along shape[0]), so a slice is a byte-exact range of the source rows, not a re-quantization.
// false: `why` names the reason (a tensor that is not 2-D, a bad range, a row that is not whole blocks, or bytes that do not match the shape).
inline bool try_slice_rows(const ld::OneTensorDesc& merged, int64_t row0, int64_t nrows, ld::OneTensorDesc* out, std::string* why) {
    auto fail = [&](const std::string& s) { if (why != nullptr) *why = merged.name + ": " + s; return false; };
    if (merged.ndim != 2) return fail("a row slice needs a 2-D tensor, it has " + std::to_string(merged.ndim) + " dimensions");
    const int64_t rows = merged.shape[1];
    if (row0 < 0 || nrows <= 0 || row0 > rows || nrows > rows - row0)
        return fail("rows " + std::to_string(row0) + ".." + std::to_string(row0 + nrows) + " are outside the " + std::to_string(rows) + " rows");
    const uint64_t rb = row_bytes(merged.native, merged.shape[0]);
    if (rb == 0) return fail("the row of " + std::to_string(merged.shape[0]) + " elements of type " + merged.type_name + " is not whole blocks");
    if (rb * (uint64_t) rows != merged.bytes) return fail("the bytes of the tensor do not match its shape");
    ld::OneTensorDesc v = merged;
    v.name = merged.name + "[" + std::to_string(row0) + "+" + std::to_string(nrows) + "]";
    v.shape[1] = nrows;
    v.off = merged.off + (uint64_t) row0 * rb;
    v.bytes = (uint64_t) nrows * rb;
    v.data = merged.data != nullptr ? merged.data + (uint64_t) row0 * rb : nullptr;
    *out = v;
    return true;
}
// The same, and a bad slice is a fault (exit 2).
inline ld::OneTensorDesc slice_rows_view(const ld::OneTensorDesc& merged, int64_t row0, int64_t nrows, std::FILE* err = stderr) {
    ld::OneTensorDesc v;
    std::string why;
    if (!try_slice_rows(merged, row0, nrows, &v, &why)) die(err, why);
    return v;
}

// The parts of a merged full-attention tensor: wq and w_gate are lists of m.attn.heads views of m.attn.key_length rows (the file holds [q | gate] for each head); wk, wv one view.
struct QkvGateViews {
    std::vector<ld::OneTensorDesc> wq, w_gate;
    ld::OneTensorDesc wk, wv;
};
// The parts of a merged GDN tensor (qkv then gate, llama.cpp create_merged order): the widths come from m.ssm.*.
struct GdnQkvViews { ld::OneTensorDesc attn_qkv, attn_gate; };
struct PairViews { ld::OneTensorDesc first, second; };

// ---- (2) the loader -----------------------------------------------------------------------------------------------------------------------------
class Qwen4Loader {
public:
    Qwen4Loader() = default;
    Qwen4Loader(const Qwen4Loader&) = delete;
    Qwen4Loader& operator=(const Qwen4Loader&) = delete;

    // Closes the open shards and clears all directory, metadata, and layer state so the next open starts empty.
    void close() {
        global_.clear();
        layers_.clear();
        n_layers_ = 0;
        n_trunk_ = 0;
        n_drafter_ = 0;
        facts_ = Qwen4Facts();
        dir_.clear();
        model_.reset();
    }

    // Opens the shards (shard 1 first, then the companion shards) and builds the directory, the facts and the layer binding. false: `why` names the reason.
    bool open(const std::vector<std::string>& paths, std::string* why = nullptr) {
        close();
        auto fail = [&](const std::string& s) { close(); if (why != nullptr) *why = s; return false; };
        if (paths.empty()) return fail("no GGUF shard path");
        try {
            model_ = std::make_unique<strata::GgufModel>(paths);
        } catch (const std::exception& e) {
            return fail(std::string("cannot open the shards: ") + e.what());
        }
        std::string w;
        if (!facts_.read(*model_, &w)) return fail(w);
        if (dir_.add_gguf(*model_, &w) != 0) return fail(w);
        n_layers_ = (int) facts_.num("num_hidden_layers", -1);
        n_drafter_ = (int) facts_.num("drafter.layers", -1);
        if (n_layers_ < 1 || n_drafter_ < 0 || n_drafter_ >= n_layers_)
            return fail("m.num_hidden_layers " + std::to_string(n_layers_) + " and m.drafter.layers " + std::to_string(n_drafter_) + " do not give a trunk");
        n_trunk_ = n_layers_ - n_drafter_;   // n_trunk = m.num_hidden_layers - m.drafter.layers
        layers_.assign((size_t) n_layers_, {});
        global_.clear();
        for (size_t i = 0; i < dir_.size(); ++i) {
            const ld::OneTensorDesc& t = dir_.at(i);
            const int il = block_index(t.name);
            if (il == -1) { global_.push_back(&t); continue; }
            if (il < 0 || il >= n_layers_) return fail("tensor " + t.name + " is in a block outside block_count " + std::to_string(n_layers_));
            layers_[(size_t) il].push_back(&t);
        }
        for (int il = 0; il < n_layers_; ++il)
            if (layers_[(size_t) il].empty()) return fail("block " + std::to_string(il) + " has no tensor");
        return true;
    }
    // The same; a failure is a fault (exit 2).
    void open_or_exit(const std::vector<std::string>& paths, std::FILE* err = stderr) {
        std::string why;
        if (!open(paths, &why)) die(err, why);
    }

    const Qwen4Facts& facts() const { return facts_; }
    const ld::OneTensorDir& dir() const { return dir_; }
    int n_layers() const { return n_layers_; }
    int n_trunk() const { return n_trunk_; }
    int n_drafter() const { return n_drafter_; }
    // Exports the facts as m.* and sets m.container.
    void export_facts(strata_one_facts* f) const { facts_.export_to(f); }

    // The tensors of trunk layer il (0..n_trunk-1) and of drafter layer j (0..n_drafter-1 = block n_trunk + j). The tensors that are in no block (token_embd, output, the PLE table).
    const std::vector<const ld::OneTensorDesc*>& trunk_layer(int il) const { return layers_.at((size_t) il); }
    const std::vector<const ld::OneTensorDesc*>& drafter_layer(int j) const { return layers_.at((size_t) (n_trunk_ + j)); }
    const std::vector<const ld::OneTensorDesc*>& global_tensors() const { return global_; }

    // True when `name` is a routed expert tensor inside a block (blk.<L>.ffn_{gate,up,down}_exps.weight).
    static bool is_routed_expert_tensor(const std::string& name) {
        if (block_index(name) < 0) return false;
        auto ends_with = [&](const char* sfx) {
            const size_t n = std::strlen(sfx);
            return name.size() >= n && name.compare(name.size() - n, n, sfx) == 0;
        };
        return ends_with(".ffn_gate_exps.weight") || ends_with(".ffn_up_exps.weight") || ends_with(".ffn_down_exps.weight");
    }

    // Reads shard-1 metadata and sums routed expert bytes across all GGUF shards into out_facts (CPU only).
    static bool probe_gguf(const std::vector<std::string>& paths, strata_one_facts* out_facts, std::string* why = nullptr) {
        auto fail = [&](const std::string& s) { if (why != nullptr) *why = s; return false; };
        if (out_facts == nullptr) return fail("no facts destination");
        if (paths.empty()) return fail("no GGUF shard path");
        std::unique_ptr<strata::GgufModel> m;
        try {
            m = std::make_unique<strata::GgufModel>(paths);
        } catch (const std::exception& e) {
            return fail(std::string("cannot open the shards: ") + e.what());
        }
        Qwen4Facts facts;
        std::string w;
        if (!facts.read(*m, &w)) return fail(w);
        uint64_t exp_bytes = 0;
        for (size_t si = 0; si < m->size(); ++si) {
            const strata::GgufFile& g = m->shard(si);
            for (const strata::TensorInfo& t : g.tensors()) {
                if (!is_routed_expert_tensor(t.name)) continue;
                const uint64_t b = strata::tensor_payload_bytes(t);
                if (b == 0 || !m->in_bounds(t, si)) return fail("routed expert tensor " + t.name + " is outside its shard bounds");
                exp_bytes += b;
            }
        }
        facts.export_to(out_facts);
        char eb[32], egb[32];
        std::snprintf(eb, sizeof eb, "%llu", (unsigned long long) exp_bytes);
        std::snprintf(egb, sizeof egb, "%.6f", (double) exp_bytes / (double) (1ULL << 30));
        strata_one_set(out_facts, "m.expert_bytes", eb);
        strata_one_set(out_facts, "m.experts_gb", egb);
        return true;
    }
    size_t drafter_tensor_count() const { size_t n = 0; for (int j = 0; j < n_drafter_; ++j) n += drafter_layer(j).size(); return n; }

    // The tensor `name`; a missing tensor is a fault (exit 2).
    const ld::OneTensorDesc& require_tensor(const std::string& name, std::FILE* err = stderr) const {
        const ld::OneTensorDesc* t = dir_.find(name);
        if (t == nullptr) die(err, "tensor " + name + " is not in the model files");
        return *t;
    }
    // blk.<il>.<suffix>
    const ld::OneTensorDesc& layer_tensor(int il, const std::string& suffix, std::FILE* err = stderr) const {
        return require_tensor("blk." + std::to_string(il) + "." + suffix, err);
    }

    // ---- the merged tensors (every width from m.*; a fact that is missing, or a tensor of another shape, is a fault) ----
    // attn_qkv_gate of a full-attention layer: [m.hidden_size, 2 * Q + KV_k + KV_v], Q = heads * key_length, KV_k = kv_heads * key_length, KV_v = kv_heads * value_length.
    QkvGateViews split_attn_qkv_gate(const ld::OneTensorDesc& merged, std::FILE* err = stderr) const {
        const int64_t heads = need("attn.heads", err), kvh = need("attn.kv_heads", err), kl = need("attn.key_length", err), vl = need("attn.value_length", err);
        check_in(merged, "hidden_size", 2 * heads * kl + kvh * kl + kvh * vl, err);
        QkvGateViews v;
        for (int64_t h = 0; h < heads; ++h) {   // the rows of head h: key_length rows of q, then key_length rows of the gate
            v.wq.push_back(slice_rows_view(merged, h * 2 * kl, kl, err));
            v.w_gate.push_back(slice_rows_view(merged, h * 2 * kl + kl, kl, err));
        }
        v.wk = slice_rows_view(merged, 2 * heads * kl, kvh * kl, err);
        v.wv = slice_rows_view(merged, 2 * heads * kl + kvh * kl, kvh * vl, err);
        return v;
    }
    // attn_qkv_gate of a GDN layer: [m.hidden_size, (2 * state * group + inner) + inner] -> attn_qkv, attn_gate (m.ssm.state_size, group_count, inner_size).
    GdnQkvViews split_gdn_qkv_gate(const ld::OneTensorDesc& merged, std::FILE* err = stderr) const {
        const int64_t qkv = gdn_qkv_rows(err), gate = need("ssm.inner_size", err);
        check_in(merged, "hidden_size", qkv + gate, err);
        GdnQkvViews v;
        v.attn_qkv = slice_rows_view(merged, 0, qkv, err);
        v.attn_gate = slice_rows_view(merged, qkv, gate, err);
        return v;
    }
    // Which form a merged attn_qkv_gate has: 1 = full attention, 2 = GDN, 0 = neither (or both: the widths are equal, the layer kind must say).
    int qkv_gate_form(const ld::OneTensorDesc& merged) const {
        const long long heads = facts_.num("attn.heads"), kvh = facts_.num("attn.kv_heads"), kl = facts_.num("attn.key_length"), vl = facts_.num("attn.value_length");
        const long long inner = facts_.num("ssm.inner_size"), state = facts_.num("ssm.state_size"), group = facts_.num("ssm.group_count");
        if (merged.ndim != 2) return 0;
        const bool full = heads > 0 && kvh > 0 && kl > 0 && vl > 0 && merged.shape[1] == 2 * heads * kl + kvh * kl + kvh * vl;
        const bool gdn = inner > 0 && state > 0 && group > 0 && merged.shape[1] == 2 * state * group + 2 * inner;
        return (full == gdn) ? 0 : (full ? 1 : 2);
    }
    // ssm_beta_alpha: [m.hidden_size, 2 * m.ssm.time_step_rank] -> ssm_beta, ssm_alpha (time_step_rank rows each).
    PairViews split_ssm_beta_alpha(const ld::OneTensorDesc& merged, std::FILE* err = stderr) const {
        const int64_t r = need("ssm.time_step_rank", err);
        check_in(merged, "hidden_size", 2 * r, err);
        return {slice_rows_view(merged, 0, r, err), slice_rows_view(merged, r, r, err)};
    }
    // hc_attn_down_inject / hc_ffn_down_inject: [m.hc.count * m.hidden_size, m.hc.low_rank + m.hc.count] -> down (hc.low_rank rows), inject (hc.count rows).
    PairViews split_hc_down_inject(const ld::OneTensorDesc& merged, std::FILE* err = stderr) const {
        const int64_t hc = need("hc.count", err), lr = need("hc.low_rank", err), hid = need("hidden_size", err);
        if (merged.ndim != 2 || merged.shape[0] != hc * hid) die(err, merged.name + ": the row is " + std::to_string(merged.shape[0]) + " elements, m.hc.count * m.hidden_size is " + std::to_string(hc * hid));
        if (merged.shape[1] != lr + hc) die(err, merged.name + ": it has " + std::to_string(merged.shape[1]) + " rows, m.hc.low_rank + m.hc.count is " + std::to_string(lr + hc));
        return {slice_rows_view(merged, 0, lr, err), slice_rows_view(merged, lr, hc, err)};
    }

private:
    // The block number of "blk.<n>.<rest>"; -1 = the name has no block prefix; -2 = a bad block number.
    static int block_index(const std::string& name) {
        if (name.compare(0, 4, "blk.") != 0) return -1;
        size_t p = 4;
        long long n = 0;
        if (p >= name.size() || name[p] < '0' || name[p] > '9') return -2;
        while (p < name.size() && name[p] >= '0' && name[p] <= '9') { n = n * 10 + (name[p] - '0'); if (n > 1000000) return -2; ++p; }
        if (p >= name.size() || name[p] != '.') return -2;
        return (int) n;
    }
    int64_t need(const char* key, std::FILE* err) const {
        const long long v = facts_.num(key, -1);
        if (v <= 0) die(err, std::string("the fact m.") + key + " is missing or is not a positive number");
        return v;
    }
    int64_t gdn_qkv_rows(std::FILE* err) const { return 2 * need("ssm.state_size", err) * need("ssm.group_count", err) + need("ssm.inner_size", err); }
    // The merged tensor must have the row m.<row_fact> and `rows` rows.
    void check_in(const ld::OneTensorDesc& merged, const char* row_fact, int64_t rows, std::FILE* err) const {
        const int64_t row = need(row_fact, err);
        if (merged.ndim != 2 || merged.shape[0] != row || merged.shape[1] != rows)
            die(err, merged.name + ": shape [" + std::to_string(merged.shape[0]) + ", " + std::to_string(merged.shape[1]) + "], the facts say [" + std::to_string(row) + ", " + std::to_string(rows) + "]");
    }

    std::unique_ptr<strata::GgufModel> model_;   // owns the mapped files: OneTensorDesc::data points into them
    ld::OneTensorDir dir_;
    Qwen4Facts facts_;
    int n_layers_ = 0, n_trunk_ = 0, n_drafter_ = 0;
    std::vector<std::vector<const ld::OneTensorDesc*>> layers_;
    std::vector<const ld::OneTensorDesc*> global_;
};

}  // namespace qwen4
