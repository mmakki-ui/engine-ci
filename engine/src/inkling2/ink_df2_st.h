// ink_df2_st.h - ink/df2 (lane DF2-ENG, 27 Nov 2026): the reader of the DFlash2 drafter file of Inkling 2 Mini. Host code only (no CUDA include).
// Two forms of one drafter (incoai/Inkling-2-Mini-DFlash2, Apache-2.0; NOTICE beside the files):
//   original  model.safetensors, 81 tensors, all BF16;
//   mix       "strata-dflash2-q1" (make_mix_from_original.py): q_proj / o_proj as int8 rows with one F32 scale a row (.q, .s);
//             gate / up / down as SF4 (.q E2M1 codes, two a byte, the first value in the low nibble; .s one E4M3 byte for 16 values;
//             .o one F32 w_outer); norms and convolution base kernels as F32; the rest BF16; codebooks cut to 200058 rows.
// The reader gives each LOGICAL tensor in a card form: BF16 [rows, cols] (102), F32 (101), Q8_ROW = [rows] F32 scales then
// [rows, cols] int8 (100, the engine layout of ink_kernels.cuh k_ink_embed_norm), SF4 = [16 bytes: F32 w_outer + 12 zero bytes]
// [rows * cols / 16 scale bytes][rows * cols / 2 code bytes] (15). Format codes: cuda/ink_cuda.cuh InkFmt.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <map>
#include <string>
#include <vector>

#include "ink_json.h"

namespace ink_df2 {

constexpr int kFmtSF4 = 15, kFmtQ8Row = 100, kFmtF32 = 101, kFmtBF16 = 102;
#define INK_SIZES_DF2   // one/wp3
#include "ink_sizes.gen.h"
#undef INK_SIZES_DF2
constexpr float kRopeTheta = 10000.0f, kEps = 1e-6f, kSoftcap = 30.0f;

struct StTensor {
    std::string name, dtype;
    std::vector<int64_t> shape;
    uint64_t off = 0, bytes = 0;   // off from the start of the file
    int64_t elems() const { int64_t n = 1; for (int64_t s : shape) n *= s; return n; }
};

struct StFile {
    std::string path, format, variant;
    uint64_t file_bytes = 0, data_base = 0, data_bytes = 0;
    std::vector<StTensor> t;
    std::map<std::string, int> by_name;
    const StTensor* find(const std::string& n) const { auto it = by_name.find(n); return it == by_name.end() ? nullptr : &t[(size_t)it->second]; }
};

inline int st_dtype_bytes(const std::string& d) {
    if (d == "BF16" || d == "F16") return 2;
    if (d == "F32") return 4;
    if (d == "I8" || d == "U8") return 1;
    return 0;
}

inline bool st_seek(std::FILE* fp, uint64_t off) {
#if defined(_WIN32)
    return _fseeki64(fp, (__int64)off, SEEK_SET) == 0;
#else
    return fseeko(fp, (off_t)off, SEEK_SET) == 0;
#endif
}

inline uint64_t st_size(std::FILE* fp) {
#if defined(_WIN32)
    return _fseeki64(fp, 0, SEEK_END) == 0 ? (uint64_t)_ftelli64(fp) : 0;
#else
    return fseeko(fp, 0, SEEK_END) == 0 ? (uint64_t)ftello(fp) : 0;
#endif
}

inline uint64_t fnv1a64(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

// Open: the 8-byte header length, the JSON header, then the checks of each entry (dtype known, bytes = elements x size, the ranges
// in file order with no hole and no overlap, the last range ends at the end of the file).
inline bool st_open(const std::string& path, StFile& f, std::string& err) {
    f = StFile{};
    f.path = path;
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) { err = "cannot open " + path; return false; }
    uint64_t n = 0;
    bool ok = std::fread(&n, 1, 8, fp) == 8 && n >= 2 && n <= (64ull << 20);
    std::string js;
    if (ok) { js.resize((size_t)n); ok = std::fread(&js[0], 1, (size_t)n, fp) == (size_t)n; }
    if (ok) { f.file_bytes = st_size(fp); ok = f.file_bytes > 0; }
    std::fclose(fp);
    if (!ok) { err = "not a safetensors file (the header is cut): " + path; return false; }
    f.data_base = 8 + n;
    try {
        const ink2::JVal root = ink2::json_parse(js);
        if (root.t != ink2::JVal::OBJ) { err = "the header is not a JSON object"; return false; }
        for (const auto& kv : root.o) {
            if (kv.first == "__metadata__") {
                if (const ink2::JVal* v = kv.second.get("format")) f.format = v->str();
                if (const ink2::JVal* v = kv.second.get("variant")) f.variant = v->str();
                continue;
            }
            StTensor t;
            t.name = kv.first;
            t.dtype = kv.second.at("dtype").str();
            for (const auto& s : kv.second.at("shape").a) t.shape.push_back(s.i());
            const auto& d = kv.second.at("data_offsets").a;
            if (d.size() != 2) { err = "bad data_offsets of " + t.name; return false; }
            const int64_t a = d[0].i(), b = d[1].i();
            const int eb = st_dtype_bytes(t.dtype);
            if (eb == 0) { err = "dtype " + t.dtype + " of " + t.name + " is not known"; return false; }
            if (a < 0 || b < a || (uint64_t)(b - a) != (uint64_t)t.elems() * (uint64_t)eb) { err = "the byte range of " + t.name + " does not agree with its shape"; return false; }
            t.off = f.data_base + (uint64_t)a;
            t.bytes = (uint64_t)(b - a);
            f.t.push_back(std::move(t));
        }
    } catch (const std::exception& e) { err = std::string("header: ") + e.what(); return false; }
    std::vector<int> ord(f.t.size());
    for (size_t i = 0; i < ord.size(); ++i) ord[i] = (int)i;
    for (size_t i = 1; i < ord.size(); ++i)   // insertion sort by offset (a file has about 100 entries)
        for (size_t j = i; j > 0 && f.t[(size_t)ord[j]].off < f.t[(size_t)ord[j - 1]].off; --j) std::swap(ord[j], ord[j - 1]);
    uint64_t at = f.data_base;
    for (int i : ord) {
        if (f.t[(size_t)i].off != at) { err = "a hole or an overlap before " + f.t[(size_t)i].name; return false; }
        at += f.t[(size_t)i].bytes;
    }
    if (at != f.file_bytes) { err = "the data ends at " + std::to_string(at) + " but the file has " + std::to_string(f.file_bytes) + " bytes"; return false; }
    f.data_bytes = at - f.data_base;
    for (size_t i = 0; i < f.t.size(); ++i) f.by_name[f.t[i].name] = (int)i;
    return true;
}

inline bool st_read(const StFile& f, const StTensor& t, uint64_t skip, void* dst, uint64_t bytes, std::string& err) {
    if (skip + bytes > t.bytes) { err = "read past the end of " + t.name; return false; }
    std::FILE* fp = std::fopen(f.path.c_str(), "rb");
    if (!fp) { err = "cannot open " + f.path; return false; }
    const bool ok = st_seek(fp, t.off + skip) && std::fread(dst, 1, (size_t)bytes, fp) == (size_t)bytes;
    std::fclose(fp);
    if (!ok) err = "short read of " + t.name;
    return ok;
}

// ---- the drafter's logical tensors
enum Kind { K_MAT, K_VEC, K_BASE, K_CODEBOOK, K_ATTN_Q8, K_FF_SF4 };   // the mix form of each (the original is BF16 everywhere)
struct Df2Ent {
    std::string name;
    Kind kind = K_MAT;
    int64_t rows = 0, cols = 0;   // K_VEC: rows = 1, cols = the length; K_BASE: rows = 4 ([side][tap]), cols = hidden
    int fmt = 0;                  // the card form
    uint64_t card_bytes = 0;
};
struct Df2Plan {
    bool mix = false;
    std::vector<Df2Ent> e;
    uint64_t card_bytes = 0;
    const Df2Ent* find(const std::string& n) const { for (const auto& x : e) if (x.name == n) return &x; return nullptr; }
};

inline std::vector<Df2Ent> df2_expected() {
    std::vector<Df2Ent> v;
    auto add = [&](const std::string& n, Kind k, int64_t r, int64_t c) { Df2Ent x; x.name = n; x.kind = k; x.rows = r; x.cols = c; v.push_back(x); };
    add("fc.weight", K_MAT, kHid, (int64_t)kTaps * kHid);
    add("hidden_norm.weight", K_VEC, 1, kHid);
    add("norm.weight", K_VEC, 1, kHid);
    add("candidate_selector.hidden_projection.weight", K_MAT, kRank, kHid);
    add("candidate_selector.predecessor_codebook", K_CODEBOOK, kVocab, kRank);
    add("candidate_selector.successor_codebook", K_CODEBOOK, kVocab, kRank);
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        add(p + "self_attn.k_proj.weight", K_MAT, kKVDim, kHid);
        add(p + "self_attn.v_proj.weight", K_MAT, kKVDim, kHid);
        add(p + "attention_conv.kernel_projection.weight", K_MAT, kDyn, kHid);
        add(p + "mlp_conv.kernel_projection.weight", K_MAT, kDyn, kHid);
        add(p + "attention_conv.base_kernel", K_BASE, 4, kHid);
        add(p + "mlp_conv.base_kernel", K_BASE, 4, kHid);
        add(p + "input_layernorm.weight", K_VEC, 1, kHid);
        add(p + "post_attention_layernorm.weight", K_VEC, 1, kHid);
        add(p + "self_attn.q_norm.weight", K_VEC, 1, kHeadDim);
        add(p + "self_attn.k_norm.weight", K_VEC, 1, kHeadDim);
        add(p + "self_attn.q_proj.weight", K_ATTN_Q8, kQDim, kHid);
        add(p + "self_attn.o_proj.weight", K_ATTN_Q8, kHid, kQDim);
        add(p + "mlp.gate_proj.weight", K_FF_SF4, kFF, kHid);
        add(p + "mlp.up_proj.weight", K_FF_SF4, kFF, kHid);
        add(p + "mlp.down_proj.weight", K_FF_SF4, kHid, kFF);
    }
    return v;
}

inline bool df2_shape_is(const StTensor* t, const char* dt, std::initializer_list<int64_t> s) {
    return t != nullptr && t->dtype == dt && t->shape == std::vector<int64_t>(s);
}

// Check every expected tensor of the file (dtype, shape) and set the card form. No tensor may be missing; no other tensor may exist.
inline bool df2_plan(const StFile& f, Df2Plan& pl, std::string& err) {
    pl = Df2Plan{};
    pl.mix = (f.format == "strata-dflash2-q1");
    if (!f.format.empty() && !pl.mix && f.format != "pt") { err = "format \"" + f.format + "\" is not strata-dflash2-q1"; return false; }
    if (pl.mix && f.variant != "mix") { err = "variant \"" + f.variant + "\" is not mix"; return false; }
    size_t used = 0;
    for (Df2Ent x : df2_expected()) {
        const StTensor* t = f.find(x.name);
        const uint64_t nel = (uint64_t)x.rows * (uint64_t)x.cols;
        bool ok = false;
        if (x.kind == K_MAT) { ok = df2_shape_is(t, "BF16", {x.rows, x.cols}); x.fmt = kFmtBF16; x.card_bytes = nel * 2; used += 1; }
        else if (x.kind == K_VEC) { ok = df2_shape_is(t, pl.mix ? "F32" : "BF16", {x.cols}); x.fmt = kFmtF32; x.card_bytes = nel * 4; used += 1; }
        else if (x.kind == K_BASE) { ok = df2_shape_is(t, pl.mix ? "F32" : "BF16", {2, 2, x.cols}); x.fmt = kFmtF32; x.card_bytes = nel * 4; used += 1; }
        else if (x.kind == K_CODEBOOK) {
            ok = t != nullptr && t->dtype == "BF16" && t->shape.size() == 2 && t->shape[1] == x.cols && (pl.mix ? t->shape[0] == x.rows : t->shape[0] >= x.rows);
            x.fmt = kFmtBF16; x.card_bytes = nel * 2; used += 1;
        } else if (!pl.mix) { ok = df2_shape_is(t, "BF16", {x.rows, x.cols}); x.fmt = kFmtBF16; x.card_bytes = nel * 2; used += 1; }
        else if (x.kind == K_ATTN_Q8) {
            ok = df2_shape_is(f.find(x.name + ".q"), "I8", {x.rows * x.cols}) && df2_shape_is(f.find(x.name + ".s"), "F32", {x.rows});
            x.fmt = kFmtQ8Row; x.card_bytes = (uint64_t)x.rows * 4 + nel; used += 2;
        } else {
            ok = df2_shape_is(f.find(x.name + ".q"), "U8", {x.rows * x.cols / 2}) && df2_shape_is(f.find(x.name + ".s"), "U8", {x.rows * x.cols / 16}) &&
                 df2_shape_is(f.find(x.name + ".o"), "F32", {1});
            x.fmt = kFmtSF4; x.card_bytes = 16 + nel / 16 + nel / 2; used += 3;
        }
        if (!ok) { err = "tensor " + x.name + " is missing or has another dtype or shape"; return false; }
        pl.card_bytes += x.card_bytes;
        pl.e.push_back(x);
    }
    if (used != f.t.size()) { err = "the file has " + std::to_string(f.t.size()) + " tensors, the drafter uses " + std::to_string(used); return false; }
    return true;
}

inline void df2_bf16_to_f32(const uint8_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) { uint16_t h; std::memcpy(&h, src + 2 * i, 2); const uint32_t u = (uint32_t)h << 16; std::memcpy(dst + i, &u, 4); }
}

// One logical tensor in its card form (out.size() == e.card_bytes).
inline bool df2_load(const StFile& f, const Df2Plan& pl, const Df2Ent& e, std::vector<uint8_t>& out, std::string& err) {
    out.assign((size_t)e.card_bytes, 0);
    if (e.fmt == kFmtBF16) {
        const StTensor* t = f.find(e.name);
        return st_read(f, *t, 0, out.data(), e.card_bytes, err);   // a codebook of the original: the first kVocab rows
    }
    if (e.fmt == kFmtF32) {
        const StTensor* t = f.find(e.name);
        if (pl.mix) return st_read(f, *t, 0, out.data(), e.card_bytes, err);
        std::vector<uint8_t> raw((size_t)t->bytes);
        if (!st_read(f, *t, 0, raw.data(), t->bytes, err)) return false;
        df2_bf16_to_f32(raw.data(), reinterpret_cast<float*>(out.data()), raw.size() / 2);
        return true;
    }
    if (e.fmt == kFmtQ8Row) {
        const StTensor* s = f.find(e.name + ".s");
        const StTensor* q = f.find(e.name + ".q");
        return st_read(f, *s, 0, out.data(), s->bytes, err) && st_read(f, *q, 0, out.data() + s->bytes, q->bytes, err);
    }
    if (e.fmt == kFmtSF4) {
        const StTensor* o = f.find(e.name + ".o");
        const StTensor* s = f.find(e.name + ".s");
        const StTensor* q = f.find(e.name + ".q");
        return st_read(f, *o, 0, out.data(), 4, err) && st_read(f, *s, 0, out.data() + 16, s->bytes, err) &&
               st_read(f, *q, 0, out.data() + 16 + s->bytes, q->bytes, err);
    }
    err = "no card form for " + e.name;
    return false;
}

// ---- decode of the mix forms to F32 (the host self-test, and the reference of a later card kernel)
inline float df2_e4m3(uint8_t c) {   // make_mix_from_original.py e4m3_byte: bias 7, 3 mantissa bits, subnormals in steps of 2^-9
    const int e = (c >> 3) & 15, m = c & 7;
    return e == 0 ? std::ldexp((float)m, -9) : std::ldexp(1.0f + (float)m * 0.125f, e - 7);
}
inline float df2_e2m1(uint8_t c) {   // 4-bit code: bit 3 = the sign; 0 0.5 1 1.5 2 3 4 6
    static const float v[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (c & 8) ? -v[c & 7] : v[c & 7];
}
inline void df2_decode_row(const Df2Ent& e, const uint8_t* card, int64_t row, float* dst) {   // one row of a card tensor -> F32 [cols]
    if (e.fmt == kFmtBF16) df2_bf16_to_f32(card + (size_t)row * e.cols * 2, dst, (size_t)e.cols);
    else if (e.fmt == kFmtF32) std::memcpy(dst, card + (size_t)row * e.cols * 4, (size_t)e.cols * 4);
    else if (e.fmt == kFmtQ8Row) {
        float sc; std::memcpy(&sc, card + (size_t)row * 4, 4);
        const int8_t* q = reinterpret_cast<const int8_t*>(card + (size_t)e.rows * 4) + (size_t)row * e.cols;
        for (int64_t c = 0; c < e.cols; ++c) dst[c] = (float)q[c] * sc;
    } else {
        float wo; std::memcpy(&wo, card, 4);
        const uint8_t* s = card + 16 + (size_t)row * (e.cols / 16);
        const uint8_t* q = card + 16 + (size_t)e.rows * (e.cols / 16) + (size_t)row * (e.cols / 2);
        for (int64_t c = 0; c < e.cols; ++c) {
            const uint8_t code = (c & 1) ? (uint8_t)(q[c >> 1] >> 4) : (uint8_t)(q[c >> 1] & 15);
            dst[c] = df2_e2m1(code) * (wo * df2_e4m3(s[c >> 4]));
        }
    }
}

}  // namespace ink_df2
