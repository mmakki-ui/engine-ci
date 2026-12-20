// qwen4_layer_bind.hpp - U-B3b-4 fix turn 1 (review row 1 and row 3; DESIGN-QWEN4.md lines 382, 390, 392). ASD-STE100. Host header, C++17, no CUDA type.
// The tensor binding of the trunk: for each trunk layer il it finds the tensors in the loader (qwen4_loader.hpp, U-B3b-1), checks type and shape against the dims m.*, and
// gives the hook bodies (qwen4_hooks.hpp) one `Wt` for each matrix or vector. It holds NO model number: every width comes from TrunkDims (the facts m.*).
// A `Wt` has `p`: the bytes as the Resolver returns them. The engine resolver uploads the tensor to the card and returns the device pointer; the desk test returns the mapped host
// bytes. The expert tensors are NOT resolved here: the movers (qwen4_moe_mover.hpp) read them from the mapped file and place them by tier.
// Tensor names (all in the table below): the names of the merged tensors of the GSQ-RCO file come from the loader (DESIGN C2: attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject);
// the other names come from the llama.cpp load log of the MTP block (desk/qwen4/bench-logs/traces/Q4-BENCH-LL-IQ2-20261206-134240/Q4-BENCH-LL-IQ2.01.A.off.step0.log:8-37, the
// block blk.40 of the UD-IQ2_XS file). UNVERIFIED against the GSQ-RCO shard 1 tensor list: a name that is not in the file gives a [one-fault] naming the tensor (bind_layer, why).
#pragma once

#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "../one/core/one_convert.hpp"
#include "qwen4_loader.hpp"
#include "qwen4_trunk.cuh"

namespace qwen4 {

constexpr int kTypeF32 = 0;     // GGUF type ids (ggml): F32, F16, BF16
constexpr int kTypeF16 = 1;
constexpr int kTypeBf16 = 30;

// ---- a type that a kernel does not read is converted at load through core one_convert (unit Q4-ONE-RUN, Q4FIX2, U-GGUF-TYPES) ----
// Weight values come from strata::one::loader::convert_tensor in core (one/core/one_convert.hpp) and are rounded to the kernel type (NaN preserved).
// The converted bytes live only during the Resolver call: a resolver copies them.

// One matrix [n_in, n_out] (n_out rows of n_in values) or one vector (n_out = 1).
struct Wt {
    const void* p = nullptr;
    int type = -1;
    int64_t n_in = 0, n_out = 0;
    std::string name;
    bool ok() const { return p != nullptr; }
    // Rows [r0, r0 + n) as a view of the same bytes (a row is whole blocks, so a slice is a byte range).
    Wt rows(int64_t r0, int64_t n) const {
        Wt v = *this;
        v.p = static_cast<const uint8_t*>(p) + (uint64_t) r0 * row_bytes(type, n_in);
        v.n_out = n;
        v.name = name + "[" + std::to_string((long long) r0) + "+" + std::to_string((long long) n) + "]";
        return v;
    }
};
using Resolver = std::function<const void*(const ld::OneTensorDesc&)>;
using TypeOk = std::function<bool(int ggml_type)>;   // true: the device can multiply a matrix of this type

struct HcW { Wt norm, up, down, inject; };   // norm [hc*hidden] F32; up [low_rank, hc*hidden] BF16; down and inject: row slices of hc_*_down_inject (BF16)
// U-B3b-5: wq (with the gate: per head [q | gate]), wk and wv are the SEPARATE tensors of the MTP block (blk.<n_trunk>.attn_q, attn_k, attn_v: the load log of the old MTP shows them unmerged);
// a trunk layer has the merged qkv_gate and leaves wq, wk, wv empty.
struct QsaW { Wt qkv_gate, q_norm, k_norm, wo, idx_q, idx_k, idx_q_norm, idx_k_norm, wq, wk, wv; };
struct GdnW { Wt qkv_gate, beta, alpha, conv, dt, a, norm, out; };
struct ExpertW {   // the routed experts of one layer, as the file holds them (host, mapped): expert e starts at e * bytes
    const uint8_t* gate = nullptr;
    const uint8_t* up = nullptr;
    const uint8_t* down = nullptr;
    int64_t gate_b = 0, up_b = 0, down_b = 0;   // bytes of ONE expert
    int gu_type = -1, d_type = -1;
    int n_routed = 0;
    uint64_t off[3] = {0, 0, 0};   // (unit U4) the offset of expert 0 of gate, up and down from the start of its file: the file rows of the core store
    int file[3] = {0, 0, 0};       // (unit U4) the file of each of the 3 tensors (index in OneTensorDir::file())
    int64_t blob() const { return gate_b + up_b + down_b; }
};
struct FfnW { Wt router, sh_router, sh_gate, sh_up, sh_down; ExpertW exp; };
// Fix turn 2 (DESIGN-QWEN4.md:388): the six PLE tensors of a layer of m.ple.layers (names: src/program/generate.cpp:6187-6192). key [hidden, hc*hidden] and value [hidden, hidden]:
// device matrices (the gathered rows -> the projected key and value); norm_key, norm_query, norm_conv [hc*hidden] F32; conv [ple.conv_kernel, hc*hidden] F16 (the postops conv reads
// F16, ple.hpp:61 and generate.cpp:6222-6231). UNVERIFIED against the GSQ-RCO shard tensor list and types (box read, CARD/BOX OWED): a name or type that differs is a [one-fault].
struct PleW { Wt key, value, norm_key, norm_query, norm_conv, conv; };
struct LayerW { bool qsa = false; bool ple = false; HcW hc_attn, hc_ffn; QsaW q; GdnW g; FfnW f; PleW p; };

namespace bind_detail {

struct Binder {
    const Qwen4Loader& L;
    const Resolver& res;
    const TypeOk& tok;
    std::string* why;
    int il;
    bool fail(const std::string& s) { if (why != nullptr) *why = s; return false; }
    std::string nm(const std::string& suffix) const { return "blk." + std::to_string(il) + "." + suffix; }
    // kind: 0 = a matrix that the device multiplies (type_ok); 1 = BF16 only; 2 = F32 only; 3 = F16 only
    bool get(const std::string& suffix, int64_t n_in, int64_t n_out, int kind, Wt* out) {
        const std::string name = nm(suffix);
        const ld::OneTensorDesc* t = L.dir().find(name);
        if (t == nullptr) return fail("tensor " + name + " is not in the model files");
        const bool vec = n_out == 1 && t->ndim == 1;
        if (!vec && (t->ndim != 2 || t->shape[1] != n_out)) return fail(name + ": it has " + std::to_string(t->ndim) + " dimensions and " + std::to_string((long long) (t->ndim > 1 ? t->shape[1] : 1)) + " rows, the facts say " + std::to_string((long long) n_out) + " rows");
        if (t->shape[0] != n_in) return fail(name + ": the row is " + std::to_string((long long) t->shape[0]) + " values, the facts say " + std::to_string((long long) n_in));
        const int want_tgt = kind == 1 ? kTypeBf16 : (kind == 3 ? kTypeF16 : -1);   // the one type that the kernel of this tensor reads
        const bool conv = (want_tgt >= 0 && t->native != want_tgt && ld::can_convert(t->native, want_tgt))
                          || (kind == 0 && !tok(t->native) && tok(kTypeBf16) && ld::can_convert(t->native, kTypeBf16));
        const int target = conv ? (kind == 0 ? kTypeBf16 : want_tgt) : t->native;
        if (kind == 1 && t->native != kTypeBf16 && !conv) return fail(name + ": type " + std::to_string(t->native) + " (" + t->type_name + "), the kernel reads BF16 (type 30)");
        if (kind == 2 && t->native != kTypeF32) return fail(name + ": type " + std::to_string(t->native) + " (" + t->type_name + "), the kernel reads F32 (type 0)");
        if (kind == 3 && t->native != kTypeF16 && !conv) return fail(name + ": type " + std::to_string(t->native) + " (" + t->type_name + "), the kernel reads F16 (type 1)");
        if (kind == 0 && !tok(t->native) && !conv) return fail(name + ": type " + std::to_string(t->native) + " (" + t->type_name + ") has no device matrix kernel");
        const uint64_t rb = row_bytes(t->native, n_in);
        if (rb == 0 || rb * (uint64_t) n_out != t->bytes) return fail(name + ": the bytes of the tensor do not match its shape");
        return put(*t, target, n_in, n_out, name, out);
    }
    // The bytes of `t` as type `type` through the resolver (a converted tensor is in a buffer that lives only during the call).
    bool put(const ld::OneTensorDesc& t, int type, int64_t n_in, int64_t n_out, const std::string& name, Wt* out) {
        const void* p = nullptr;
        if (type != t.native) {
            std::vector<uint8_t> bytes;
            ld::OneTensorDesc c;
            if (!ld::convert_tensor(t, n_in, type, &bytes, &c)) return fail(name + ": no conversion from type " + std::to_string(t.native) + " to type " + std::to_string(type));
            p = res(c);
        } else {
            p = res(t);
        }
        if (p == nullptr) return fail(name + ": the resolver gave no bytes");
        out->p = p; out->type = type; out->n_in = n_in; out->n_out = n_out; out->name = name;
        return true;
    }
    // down_inject: [hc*hidden, low_rank + hc] BF16 (or a type that is converted) -> two slices (resolved one by one)
    bool pair_slices(const std::string& suffix, int64_t n_in, int64_t r0, int64_t r1, Wt* a, Wt* b) {
        const std::string name = nm(suffix);
        const ld::OneTensorDesc* t = L.dir().find(name);
        if (t == nullptr) return fail("tensor " + name + " is not in the model files");
        if (t->ndim != 2 || t->shape[0] != n_in || t->shape[1] != r0 + r1)
            return fail(name + ": shape [" + std::to_string((long long) t->shape[0]) + ", " + std::to_string((long long) (t->ndim > 1 ? t->shape[1] : 1)) + "], the facts say [" + std::to_string((long long) n_in) + ", " + std::to_string((long long) (r0 + r1)) + "]");
        if (t->native != kTypeBf16 && !ld::can_convert(t->native, kTypeBf16))
            return fail(name + ": type " + std::to_string(t->native) + " (" + t->type_name + "), the kernel reads BF16 (type 30)");
        ld::OneTensorDesc va, vb;
        std::string w;
        if (!try_slice_rows(*t, 0, r0, &va, &w) || !try_slice_rows(*t, r0, r1, &vb, &w)) return fail(w);
        return put(va, kTypeBf16, n_in, r0, va.name, a) && put(vb, kTypeBf16, n_in, r1, vb.name, b);
    }
    bool hc(const char* which, const TrunkDims& d, HcW* h) {
        const std::string w = which;   // "hc_attn_" or "hc_ffn_"
        return get(w + "norm.weight", d.hc_dim(), 1, 2, &h->norm) && get(w + "up.weight", d.hc_low_rank, d.hc_dim(), 1, &h->up) &&
               pair_slices(w + "down_inject.weight", d.hc_dim(), d.hc_low_rank, d.hc_count, &h->down, &h->inject);
    }
    bool experts(const TrunkDims& d, ExpertW* x) {
        struct One { const char* suffix; int64_t ne0, ne1; const uint8_t** ptr; int64_t* bytes; int* type; };
        const One list[] = {{"ffn_gate_exps.weight", d.hidden, d.ffn, &x->gate, &x->gate_b, &x->gu_type},
                            {"ffn_up_exps.weight", d.hidden, d.ffn, &x->up, &x->up_b, &x->gu_type},
                            {"ffn_down_exps.weight", d.ffn, d.hidden, &x->down, &x->down_b, &x->d_type}};
        for (int i = 0; i < 3; ++i) {
            const One& o = list[i];
            const std::string name = nm(o.suffix);
            const ld::OneTensorDesc* t = L.dir().find(name);
            if (t == nullptr) return fail("tensor " + name + " is not in the model files");
            if (t->ndim != 3 || t->shape[0] != o.ne0 || t->shape[1] != o.ne1 || t->shape[2] != d.n_routed)
                return fail(name + ": shape [" + std::to_string((long long) t->shape[0]) + ", " + std::to_string((long long) t->shape[1]) + ", " + std::to_string((long long) t->shape[2]) + "], the facts say [" + std::to_string((long long) o.ne0) + ", " + std::to_string((long long) o.ne1) + ", " + std::to_string((long long) d.n_routed) + "]");
            const uint64_t rb = row_bytes(t->native, o.ne0);
            if (rb == 0 || rb * (uint64_t) o.ne1 * (uint64_t) d.n_routed != t->bytes) return fail(name + ": the bytes of the tensor do not match its shape");
            if (t->data == nullptr) return fail(name + ": the file is not mapped");
            if (i == 1 && t->native != x->gu_type) return fail(name + ": the up type differs from the gate type");
            *o.ptr = t->data;
            *o.bytes = (int64_t) (rb * (uint64_t) o.ne1);
            *o.type = t->native;
            x->off[i] = t->off;
            x->file[i] = t->file_idx;
        }
        x->n_routed = (int) d.n_routed;
        return true;
    }
};

}  // namespace bind_detail

// Binds the tensors of trunk layer il. false: `why` names the tensor and the fault (the caller prints [one-fault] and exits 2).
inline bool bind_layer(const Qwen4Loader& L, int il, const TrunkDims& d, const Resolver& res, const TypeOk& tok, LayerW* out, std::string* why) {
    if (il < 0 || il >= d.n_trunk) { if (why) *why = "layer " + std::to_string(il) + " is not a trunk layer (n_trunk = " + std::to_string((long long) d.n_trunk) + ")"; return false; }
    *out = LayerW();
    bind_detail::Binder b{L, res, tok, why, il};
    out->qsa = layer_is_qsa(d, il);
    if (!b.hc("hc_attn_", d, &out->hc_attn) || !b.hc("hc_ffn_", d, &out->hc_ffn)) return false;
    if (out->qsa) {
        if (d.attn_value_len != d.attn_key_len) return b.fail("m.attn.value_length != m.attn.key_length: the QSA attention kernel has one head width");
        const int64_t Q = d.attn_heads * d.attn_key_len, K = d.attn_kv_heads * d.attn_key_len, V = d.attn_kv_heads * d.attn_value_len;
        QsaW& q = out->q;
        // The GSQ-RCO file holds attn_q (per head [q | gate]), attn_k and attn_v of a full-attention layer apart, as the MTP block does (unit Q4-ONE-RUN: the tensor list of the
        // IQ3_XXS shard). A merged attn_qkv_gate is read when the file holds it. The hooks run both forms (qwen4_hooks.hpp, q.wq.ok()).
        if (L.dir().find(b.nm("attn_qkv_gate.weight")) != nullptr) {
            if (!b.get("attn_qkv_gate.weight", d.hidden, 2 * Q + K + V, 0, &q.qkv_gate)) return false;
        } else if (!b.get("attn_q.weight", d.hidden, 2 * Q, 0, &q.wq) || !b.get("attn_k.weight", d.hidden, K, 0, &q.wk) || !b.get("attn_v.weight", d.hidden, V, 0, &q.wv)) {
            return false;
        }
        if (!b.get("attn_q_norm.weight", d.attn_key_len, 1, 2, &q.q_norm) ||
            !b.get("attn_k_norm.weight", d.attn_key_len, 1, 2, &q.k_norm) || !b.get("attn_output.weight", d.attn_heads * d.attn_value_len, d.hidden, 0, &q.wo) ||
            !b.get("indexer.q_proj.weight", d.hidden, d.idx_heads * d.idx_key_len, 0, &q.idx_q) || !b.get("indexer.k_proj.weight", d.hidden, d.idx_key_len, 0, &q.idx_k) ||
            !b.get("indexer.q_norm.weight", d.idx_key_len, 1, 2, &q.idx_q_norm) || !b.get("indexer.k_norm.weight", d.idx_key_len, 1, 2, &q.idx_k_norm))
            return false;
    } else {
        GdnW& g = out->g;
        Wt ba;
        if (!b.get("attn_qkv_gate.weight", d.hidden, d.ssm_conv_channels() + d.ssm_inner, 0, &g.qkv_gate) || !b.get("ssm_beta_alpha.weight", d.hidden, 2 * d.ssm_rank, 1, &ba) ||
            !b.get("ssm_conv1d.weight", d.ssm_conv, d.ssm_conv_channels(), 2, &g.conv) || !b.get("ssm_dt.bias", d.ssm_rank, 1, 2, &g.dt) || !b.get("ssm_a", d.ssm_rank, 1, 2, &g.a) ||
            !b.get("ssm_norm.weight", d.ssm_state, 1, 2, &g.norm) || !b.get("ssm_out.weight", d.ssm_inner, d.hidden, 0, &g.out))
            return false;
        g.beta = ba.rows(0, d.ssm_rank);        // ssm_beta_alpha: beta rows first, then alpha rows (loader: split_ssm_beta_alpha)
        g.alpha = ba.rows(d.ssm_rank, d.ssm_rank);
    }
    out->ple = layer_is_ple(d, il);
    if (out->ple) {   // fix turn 2: the PLE tensors of a layer of m.ple.layers
        PleW& p = out->p;
        if (!b.get("ple_key.weight", d.hidden, d.hc_dim(), 0, &p.key) || !b.get("ple_value.weight", d.hidden, d.hidden, 0, &p.value) ||
            !b.get("ple_norm_key.weight", d.hc_dim(), 1, 2, &p.norm_key) || !b.get("ple_norm_query.weight", d.hc_dim(), 1, 2, &p.norm_query) ||
            !b.get("ple_norm_conv.weight", d.hc_dim(), 1, 2, &p.norm_conv) || !b.get("ple_conv1d.weight", d.ple_conv_kernel, d.hc_dim(), 3, &p.conv))
            return false;
    }
    FfnW& f = out->f;
    return b.get("ffn_gate_inp.weight", d.hidden, d.n_routed, 0, &f.router) && b.get("ffn_gate_inp_shexp.weight", d.hidden, 1, 0, &f.sh_router) &&
           b.get("ffn_gate_shexp.weight", d.hidden, d.ffn_shared, 0, &f.sh_gate) && b.get("ffn_up_shexp.weight", d.hidden, d.ffn_shared, 0, &f.sh_up) &&
           b.get("ffn_down_shexp.weight", d.ffn_shared, d.hidden, 0, &f.sh_down) && b.experts(d, &f.exp);
}

// All trunk layers; the first fault is [one-fault] QWEN4_BIND with the reason, exit 2 (the one rule of the loader).
inline std::vector<LayerW> bind_trunk_or_exit(const Qwen4Loader& L, const TrunkDims& d, const Resolver& res, const TypeOk& tok) {
    std::vector<LayerW> v((size_t) d.n_trunk);
    for (int il = 0; il < (int) d.n_trunk; ++il) {
        std::string why;
        if (!bind_layer(L, il, d, res, tok, &v[(size_t) il], &why)) trunk_fault("QWEN4_BIND", why);
    }
    return v;
}

// ---- the final RMSNorm of the trunk (unit Q4-ONE-RUN) ------------------------------------------------------------------------------------------------------
// A hyper-connection model has none: the final mixer (output_hc_*) is the output norm (third_party/strata-llama/src/models/qwen4exp.cpp: "there is no output_norm"), and the GSQ-RCO
// file holds no output_norm.weight. true with an empty Wt then (the head takes the mixer output); a file that holds the tensor binds it (F32, [m.hidden_size]).
inline bool bind_out_norm(const Qwen4Loader& L, const TrunkDims& d, const Resolver& res, Wt* out, std::string* why) {
    *out = Wt();
    const ld::OneTensorDesc* t = L.dir().find("output_norm.weight");
    if (t == nullptr) return true;
    auto fail = [&](const std::string& s) { if (why) *why = t->name + ": " + s; return false; };
    if (t->shape[0] != d.hidden || (t->ndim > 1 && t->shape[1] != 1)) return fail("it is not [m.hidden_size]");
    if (t->native != kTypeF32) return fail("type " + std::to_string(t->native) + " (" + t->type_name + "), the kernel reads F32 (type 0)");
    const void* p = res(*t);
    if (p == nullptr) return fail("the resolver gave no bytes");
    *out = Wt{p, t->native, d.hidden, 1, t->name};
    return true;
}

// ---- lm_head (review row 3, DESIGN-QWEN4.md:392) --------------------------------------------------------------------------------------------------------
struct HeadTensor {
    std::string name;
    const unsigned char* host = nullptr;   // the mapped bytes
    int64_t bytes = 0, n_in = 0, n_rows = 0;
    int type = -1;
};
// output.weight, else the tied token_embd.weight. Row = m.hidden_size values; at least m.vocab_unpadded (m.vocab_size) rows (the file may pad the vocabulary).
inline bool bind_head(const Qwen4Loader& L, const TrunkDims& d, HeadTensor* out, std::string* why) {
    auto fail = [&](const std::string& s) { if (why) *why = s; return false; };
    const ld::OneTensorDesc* t = L.dir().find("output.weight");
    if (t == nullptr) t = L.dir().find("token_embd.weight");
    if (t == nullptr) return fail("neither output.weight nor token_embd.weight is in the model files (lm_head)");
    if (t->ndim != 2) return fail(t->name + ": lm_head needs a 2-D tensor");
    if (t->shape[0] != d.hidden) return fail(t->name + ": the row is " + std::to_string((long long) t->shape[0]) + " values, m.hidden_size is " + std::to_string((long long) d.hidden));
    if (t->shape[1] < d.vocab) return fail(t->name + ": it has " + std::to_string((long long) t->shape[1]) + " rows, the vocabulary has " + std::to_string((long long) d.vocab));
    if (t->data == nullptr) return fail(t->name + ": the file is not mapped");
    out->name = t->name; out->host = t->data; out->bytes = (int64_t) t->bytes; out->n_in = t->shape[0]; out->n_rows = t->shape[1]; out->type = t->native;
    return true;
}

// The B0-26 plan: the bytes of lm_head come from the tensor, the logits buffer is [M_max, V] f32.
struct HeadLogitsPlan { int64_t head_bytes = 0, logits_bytes = 0; HeadMem mem; };
inline HeadLogitsPlan head_logits_plan(const TrunkDims& d, const HeadTensor& h) {
    HeadLogitsPlan p;
    p.mem = head_mem_plan(d, h.bytes);
    p.head_bytes = h.bytes;
    p.logits_bytes = p.mem.logits_buf_b;
    return p;
}

}  // namespace qwen4
