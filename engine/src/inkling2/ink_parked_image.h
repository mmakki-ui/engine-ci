// ink_parked_image.h - one/conv (UB-T3, B3b2): the host side of park_slot / unpark_slot / serialize of the CUDA backend. ASD-STE100.
// No CUDA call and no model name here. The backend (cuda/ink_cuda_backend.cu, park region) copies card memory into and out of a ParkedImage.
// This file holds: the image, its byte form (serialize / parse), the size rules for a layout (so a damaged file cannot make the backend read outside a buffer),
// and the identity text. A host test can run all of it (x5/B3b2/).
// REUSE: the state is the one of save_prompt_checkpoint / restore_prompt_checkpoint (prompt_ckpts_) plus the global K/V rows [0, seq_len) of each global visit.
// The row form per kv_fmt is the one of dps2_arrays (ink_cuda_backend.cu) and InkKvVisitDesc (ink_attn.cuh).
// Byte form: little endian host order (x86 and ARM64 hosts), magic + version, length-prefixed blocks, a 64-bit FNV-1a sum of all earlier bytes at the end.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "ink_backend.h"

namespace ink2 {

/// What the backend tells the size rules about the loaded model. All values come from the backend (no model constant here).
struct ParkLayout {
    int visits = 0;                       // visits of the forward (kInkVisits)
    int kv_dim = 0;                       // K/V elements of one row (heads * head_dim)
    int kv_heads = 0;                     // heads (one scale float each per row)
    int sconv_ch = 0;                     // ShortConv channels (3 x per visit)
    int hidden = 0;                       // f_rnn row floats
    int swa_win = 0;                      // SWA window of the main model
    int dspark_swa_win = 0;               // SWA window of the drafter context
    bool dspark_is_swa[3] = {false, false, false};
    std::vector<uint8_t> is_swa;          // per visit
    std::vector<uint8_t> kv_fmt;          // per visit: 0 FP16, 1 FP8, 2 K8V8, 3 K8V4
    std::vector<int> cap_pos;             // per visit: rows allocated now (a global visit: dev_cap + host_cap)
};

/// The arrays of one visit: how many, and the bytes of one row of each (the order is K, V, K scale, V scale).
inline int park_arrays(const ParkLayout& l, int v, size_t rb[4]) {
    const size_t kvd = static_cast<size_t>(l.kv_dim);
    if (l.kv_fmt[static_cast<size_t>(v)] == 0) { rb[0] = rb[1] = kvd * 2; return 2; }
    rb[0] = kvd;
    rb[1] = (l.kv_fmt[static_cast<size_t>(v)] == 3) ? kvd / 2 : kvd;
    rb[2] = rb[3] = static_cast<size_t>(l.kv_heads) * sizeof(float);
    return 4;
}

struct ParkedImage {
    int32_t seq_len = 0;
    int32_t swa_start = 0;
    int32_t swa_len = 0;
    bool has_dspark = false;
    std::vector<float> sconv;
    std::vector<uint8_t> swa_k, swa_v, swa_ksc, swa_vsc;
    std::vector<uint8_t> dspark_k, dspark_v;
    std::vector<float> dspark_frnn;
    std::vector<uint8_t> df2;
    // Global K/V rows [0, seq_len): one byte vector for each array of each global visit, in visit order, then array order (4 or 2 a visit).
    std::vector<std::vector<uint8_t>> glob;

    size_t bytes() const {
        size_t b = sconv.size() * sizeof(float) + swa_k.size() + swa_v.size() + swa_ksc.size() + swa_vsc.size() + dspark_k.size() + dspark_v.size() +
                   dspark_frnn.size() * sizeof(float) + df2.size();
        for (const auto& g : glob) b += g.size();
        return b;
    }
};

namespace park_detail {
constexpr char kMagic[8] = {'I', 'N', 'K', 'P', 'K', 'I', 'M', '1'};
constexpr uint32_t kVersion = 1;
constexpr uint32_t kMaxArrays = 4096;          // global arrays in a file (8 visits x 4 in practice)
inline uint64_t fnv(const uint8_t* p, size_t n, uint64_t h = 1469598103934665603ull) {
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}
inline void put(std::vector<uint8_t>& o, const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    o.insert(o.end(), b, b + n);
}
inline void put_u64(std::vector<uint8_t>& o, uint64_t v) { put(o, &v, sizeof v); }
template <class V> inline void put_block(std::vector<uint8_t>& o, const V& v) {
    put_u64(o, static_cast<uint64_t>(v.size() * sizeof(typename V::value_type)));
    if (!v.empty()) put(o, v.data(), v.size() * sizeof(typename V::value_type));
}
struct Reader {
    const uint8_t* p; size_t n; size_t off = 0; bool ok = true;
    bool take(void* d, size_t k) { if (!ok || k > n - off) { ok = false; return false; } if (k) std::memcpy(d, p + off, k); off += k; return true; }
    uint64_t u64() { uint64_t v = 0; take(&v, sizeof v); return v; }
    template <class V> bool block(V& v) {
        const uint64_t len = u64();
        if (!ok || len > n - off || len % sizeof(typename V::value_type) != 0) { ok = false; return false; }
        v.resize(static_cast<size_t>(len / sizeof(typename V::value_type)));
        return take(v.data(), static_cast<size_t>(len));
    }
};
}  // namespace park_detail

inline void parked_image_write(const ParkedImage& im, std::vector<uint8_t>& out) {
    using namespace park_detail;
    out.clear();
    out.reserve(im.bytes() + 256);
    put(out, kMagic, sizeof kMagic);
    const uint32_t ver = kVersion;
    put(out, &ver, sizeof ver);
    put(out, &im.seq_len, sizeof im.seq_len);
    put(out, &im.swa_start, sizeof im.swa_start);
    put(out, &im.swa_len, sizeof im.swa_len);
    const uint32_t flags = im.has_dspark ? 1u : 0u;
    put(out, &flags, sizeof flags);
    put_block(out, im.sconv);
    put_block(out, im.swa_k); put_block(out, im.swa_v); put_block(out, im.swa_ksc); put_block(out, im.swa_vsc);
    put_block(out, im.dspark_k); put_block(out, im.dspark_v); put_block(out, im.dspark_frnn);
    put_block(out, im.df2);
    const uint32_t ng = static_cast<uint32_t>(im.glob.size());
    put(out, &ng, sizeof ng);
    for (const auto& g : im.glob) put_block(out, g);
    put_u64(out, fnv(out.data(), out.size()));
}

/// false: the bytes are not an image of this format (magic, version, a length, or the sum is wrong). `im` is then unspecified.
inline bool parked_image_read(const uint8_t* p, size_t n, ParkedImage& im) {
    using namespace park_detail;
    if (!p || n < sizeof kMagic + 8) return false;
    uint64_t want = 0;
    std::memcpy(&want, p + n - 8, 8);
    if (fnv(p, n - 8) != want) return false;
    Reader r{p, n - 8};
    char mg[8];
    uint32_t ver = 0, flags = 0, ng = 0;
    r.take(mg, sizeof mg);
    if (!r.ok || std::memcmp(mg, kMagic, sizeof kMagic) != 0) return false;
    r.take(&ver, sizeof ver);
    if (!r.ok || ver != kVersion) return false;
    r.take(&im.seq_len, sizeof im.seq_len);
    r.take(&im.swa_start, sizeof im.swa_start);
    r.take(&im.swa_len, sizeof im.swa_len);
    r.take(&flags, sizeof flags);
    im.has_dspark = (flags & 1u) != 0;
    r.block(im.sconv);
    r.block(im.swa_k); r.block(im.swa_v); r.block(im.swa_ksc); r.block(im.swa_vsc);
    r.block(im.dspark_k); r.block(im.dspark_v); r.block(im.dspark_frnn);
    r.block(im.df2);
    r.take(&ng, sizeof ng);
    if (!r.ok || ng > kMaxArrays) return false;
    im.glob.assign(ng, std::vector<uint8_t>());
    for (uint32_t i = 0; i < ng && r.ok; ++i) r.block(im.glob[i]);
    return r.ok && r.off == r.n;
}

/// Check the image against the layout of the loaded model. "" = it fits. Else the reason. Every size the restore code reads is checked here.
/// `dspark_usable`: the drafter context of this load can take the image (ready, with buffers). An image with a drafter state needs it.
inline std::string parked_image_check(const ParkedImage& im, const ParkLayout& l, int seq_len, bool dspark_usable) {
    if (l.visits <= 0 || l.kv_dim <= 0 || static_cast<int>(l.is_swa.size()) != l.visits || static_cast<int>(l.kv_fmt.size()) != l.visits ||
        static_cast<int>(l.cap_pos.size()) != l.visits)
        return "layout not given";
    if (seq_len <= 0 || im.seq_len != seq_len) return "length differs";
    const int start = seq_len > l.swa_win ? seq_len - l.swa_win : 0;
    if (im.swa_start != start || im.swa_len != seq_len - start) return "SWA window differs";
    const size_t n_pos = static_cast<size_t>(im.swa_len);
    if (im.sconv.size() != static_cast<size_t>(l.visits) * 3 * static_cast<size_t>(l.sconv_ch)) return "ShortConv size differs";
    size_t nk = 0, nv = 0, nks = 0, nvs = 0, ng = 0;
    for (int v = 0; v < l.visits; ++v) {
        size_t rb[4];
        const int na = park_arrays(l, v, rb);
        if (l.is_swa[static_cast<size_t>(v)]) {
            nk += n_pos * rb[0]; nv += n_pos * rb[1];
            if (na == 4) { nks += n_pos * rb[2]; nvs += n_pos * rb[3]; }
        } else {
            if (seq_len > l.cap_pos[static_cast<size_t>(v)]) return "the card has fewer K/V rows than the image";
            for (int a = 0; a < na; ++a, ++ng) {
                if (ng >= im.glob.size() || im.glob[ng].size() != static_cast<size_t>(seq_len) * rb[a]) return "global K/V size differs";
            }
        }
    }
    if (ng != im.glob.size()) return "global array count differs";
    if (im.swa_k.size() != nk || im.swa_v.size() != nv || im.swa_ksc.size() != nks || im.swa_vsc.size() != nvs) return "SWA K/V size differs";
    if (im.has_dspark) {
        if (!dspark_usable) return "the image has a drafter state, this load has no drafter";
        size_t nd = 0;
        const int s0 = seq_len > l.dspark_swa_win ? seq_len - l.dspark_swa_win : 0;
        for (int il = 0; il < 3; ++il) if (l.dspark_is_swa[il]) nd += static_cast<size_t>(seq_len - s0) * static_cast<size_t>(l.kv_dim) * 2;
        if (im.dspark_k.size() != nd || im.dspark_v.size() != nd) return "drafter context size differs";
        if (im.dspark_frnn.size() != static_cast<size_t>(l.hidden)) return "drafter f_rnn size differs";
    } else if (!im.dspark_k.empty() || !im.dspark_v.empty() || !im.dspark_frnn.empty()) {
        return "drafter bytes without the drafter flag";
    }
    return std::string();
}

/// The meaning of the bytes on this backend. Two loads with equal text can swap files. "" = this load cannot export a conversation.
inline std::string parked_identity(const ParkLayout& l, int kv_dtype, bool dspark_usable, bool df2_usable) {
    int glob = 0;
    for (size_t v = 0; v < l.is_swa.size(); ++v) glob += l.is_swa[v] ? 0 : 1;
    char b[256];
    std::snprintf(b, sizeof b, "park1;visits=%d;glob=%d;kvdim=%d;heads=%d;kvdtype=%d;swa=%d;sconv=%d;hidden=%d;dsw=%d;dsm=%d%d%d;dspark=%d;df2=%d;", l.visits, glob, l.kv_dim, l.kv_heads,
                  kv_dtype, l.swa_win, l.sconv_ch, l.hidden, l.dspark_swa_win, l.dspark_is_swa[0] ? 1 : 0, l.dspark_is_swa[1] ? 1 : 0, l.dspark_is_swa[2] ? 1 : 0,
                  dspark_usable ? 1 : 0, df2_usable ? 1 : 0);
    return std::string(b);
}

/// The parked state of a backend whose park hooks use ParkedImage (the CUDA backend; a second GPU backend can use it too).
struct ImageParked : InkBackend::ParkedState {
    ParkedImage im;
    size_t bytes() const override { return im.bytes(); }
    bool serialize(std::vector<uint8_t>& out) const override { parked_image_write(im, out); return true; }
};

inline std::unique_ptr<InkBackend::ParkedState> parked_image_from_bytes(const uint8_t* p, size_t n) {
    auto s = std::make_unique<ImageParked>();
    if (!parked_image_read(p, n, s->im)) return nullptr;
    return s;
}

}  // namespace ink2
