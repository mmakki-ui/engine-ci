// qwen4_ple.hpp - U-B3b-3 (step B3b, DESIGN-QWEN4.md section 5, unit U-B3b-3). ASD-STE100. Host header, C++17.
// The Qwen4 side of the PLE (per-layer embedding) table and of the PLE postops: it builds the RUN-TIME geometry from the model facts, it chooses how the table is read,
// and it checks the table before it is used. Holds NO model name, NO model size and NO PC constant (Conflict C4: no compiled 2560 / 4 / 160 / 320,001,536).
// Parts:
//   (1) geometry_from_facts(): PleConsts (ngram.hpp) and NativePleGeom (native_ple_postops.hpp) from the facts m.hidden_size, m.hc.count, m.ple.dim, m.ple.ngram_size,
//       m.ple.heads_per_ngram, m.ple.conv_kernel, m.ple.eos_token_id, m.ple.head_offsets, m.ple.head_vocab_sizes, m.ple.layer_multipliers, m.ple.layers, m.rms_eps.
//       history_len = (m.ple.conv_kernel - 1) * m.ple.ngram_size.
//   (2) choose_ple_io(): the I/O of the table. STRATA_ONE_PLE_IO = auto (default) | mmap | direct. auto = Mmap when ple_bytes + host_arena_b + min_floor_b <= avail_ram_b,
//       else Direct. STRATA_ONE_PLE_WARM = 0 | 1 (Mmap only): touch every page of the table once at load, so the decode reads no SSD.
//   (3) validate_geometry(): head width a multiple of 32, n_heads * head width == m.hidden_size, rows * (head width / 32) * 34 == tensor bytes (a Q8_0 table, DESIGN 4).
//       Any mismatch, and any value of a switch that is not in its list, is [one-fault] QWEN4_PLE and exit 2.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "qwen4_loader.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/ngram.hpp"

namespace qwen4::ple {

namespace K = ::strata::kernels;

inline constexpr double kGiB = 1073741824.0;   // pc.mem.avail_gb is read as GiB (a unit, not a PC value)

// ---- the fault: one [one-fault] line, exit 2 ----------------------------------------------------------------------------------------------------------------
[[noreturn]] inline void die(std::FILE* err, const std::string& why) {
    strata_one_fault(err != nullptr ? err : stderr, "QWEN4_PLE", why.c_str());
    std::fflush(err != nullptr ? err : stderr);
    strata_one_fatal_exit(2);
    std::abort();   // not reached
}

// ---- (1) the geometry from the facts ---------------------------------------------------------------------------------------------------------------------------
struct PleGeometry {
    K::PleConsts consts{};         // hash constants and table geometry (ngram_size, heads_per_ngram, ple_head_dim, eos_token_id, total_rows)
    K::NativePleGeom geom{};       // postops geometry (n_embd, hc, conv_kernel, history_len, rms_eps)
    std::vector<long long> layers; // m.ple.layers: the trunk layers that run the PLE block
    int64_t hidden_size = 0;
};

inline std::vector<uint64_t> to_u64(const std::vector<long long>& v) {
    std::vector<uint64_t> o;
    o.reserve(v.size());
    for (long long x : v) o.push_back((uint64_t) x);
    return o;
}

// total_rows = rows of the table tensor (its shape[1]); 0 = the end of the last head range (the largest offset + vocabulary size).
// false: `why` names the fact that is missing or wrong.
inline bool geometry_from_facts(const qwen4::Qwen4Facts& m, uint64_t total_rows, PleGeometry* out, std::string* why) {
    auto bad = [&](const std::string& s) { if (why != nullptr) *why = s; return false; };
    static const char* const need[] = {"hidden_size", "hc.count", "ple.dim", "ple.ngram_size", "ple.heads_per_ngram", "ple.conv_kernel",
                                       "ple.eos_token_id", "ple.head_offsets", "ple.head_vocab_sizes", "ple.layer_multipliers", "rms_eps"};
    for (const char* k : need)
        if (!m.has(k)) return bad(std::string("the fact m.") + k + " is missing");
    PleGeometry g;
    g.hidden_size = m.num("hidden_size");
    const long long hc = m.num("hc.count"), dim = m.num("ple.dim"), ng = m.num("ple.ngram_size"), hpn = m.num("ple.heads_per_ngram");
    const long long ck = m.num("ple.conv_kernel"), eos = m.num("ple.eos_token_id");
    if (g.hidden_size <= 0 || hc <= 0 || dim <= 0 || ng <= 0 || hpn <= 0 || ck <= 0 || eos < 0 || hc > 1024 || g.hidden_size > (1 << 24))
        return bad("a PLE fact is not a positive whole number");
    const std::vector<uint64_t> mult = to_u64(m.list("ple.layer_multipliers")), vocab = to_u64(m.list("ple.head_vocab_sizes")),
                                offs = to_u64(m.list("ple.head_offsets"));
    uint64_t rows = total_rows;
    if (rows == 0)
        for (size_t h = 0; h < offs.size() && h < vocab.size(); ++h) rows = std::max<uint64_t>(rows, offs[h] + vocab[h]);
    K::PleConsts geom{};
    geom.ngram_size = (int) ng;
    geom.heads_per_ngram = (int) hpn;
    geom.ple_head_dim = (int) dim;
    geom.eos_token_id = (int32_t) eos;
    geom.total_rows = rows;
    std::string err;
    if (!K::ple_geometry_valid(geom, g.hidden_size, err)) return bad(err);
    if (!K::ple_consts_make(geom, mult, vocab, offs, g.consts, err)) return bad(err);
    g.geom.n_embd = (int) g.hidden_size;
    g.geom.hc = (int) hc;
    g.geom.conv_kernel = (int) ck;
    g.geom.history_len = g.consts.history_len((int) ck);
    g.geom.rms_eps = (float) std::strtod(m.get("rms_eps")->c_str(), nullptr);
    if (!K::native_ple_geom_valid(g.geom, err)) return bad(err);
    g.layers = m.list("ple.layers");
    *out = g;
    return true;
}

// ---- (3) the checks of the table ------------------------------------------------------------------------------------------------------------------------------
// hidden_size > 0. tensor_bytes = bytes of per_layer_token_embd.weight in the file (any K::ple_formats() type). false: `why` names the mismatch.
inline bool validate_geometry(const K::PleConsts& c, int64_t hidden_size, uint64_t tensor_bytes, std::string* why, int native_type = 8,
                              const char* ple_fmt = nullptr) {
    std::string err;
    if (!K::ple_geometry_valid(c, hidden_size, err)) { if (why != nullptr) *why = err; return false; }
    const char* tname = ::strata::ggml_type_name((uint32_t) native_type);
    const K::PleFormatInfo* fmt = (std::strcmp(tname, "I8") == 0 && ple_fmt != nullptr && std::strcmp(ple_fmt, "nvfp4x16") == 0)
        ? &K::ple_format_info(K::PleFormat::NVFP4)
        : K::ple_format_for_type(tname);
    const uint64_t rb = fmt != nullptr ? (uint64_t) fmt->row_bytes_for(c.ple_head_dim) : 0u;
    if (rb == 0u) {
        if (why != nullptr) *why = std::string("unsupported PLE table type ") + tname + " (" + std::to_string(native_type) + ")";
        return false;
    }
    const uint64_t want = c.total_rows * rb;
    if (want != tensor_bytes) {
        if (why != nullptr)
            *why = "the table has " + std::to_string(tensor_bytes) + " bytes, the geometry (" + std::to_string(c.total_rows) + " rows x " +
                   std::to_string(rb) + " B) says " + std::to_string(want);
        return false;
    }
    return true;
}
inline void require_geometry(const K::PleConsts& c, int64_t hidden_size, uint64_t tensor_bytes, std::FILE* err = stderr, int native_type = 8,
                             const char* ple_fmt = nullptr) {
    std::string why;
    if (!validate_geometry(c, hidden_size, tensor_bytes, &why, native_type, ple_fmt)) die(err, "PLE table: " + why);
}

// ---- (2) the switches and the choice of the I/O ------------------------------------------------------------------------------------------------------------
enum class IoPref { Auto, Mmap, Direct };

// STRATA_ONE_PLE_IO: unset or "auto" = Auto, "mmap", "direct". Any other text is a fault (exit 2).
inline IoPref io_pref_from_env(std::FILE* err = stderr) {
    const char* v = strata_one_env("STRATA_ONE_PLE_IO");
    if (v == nullptr || v[0] == '\0' || std::strcmp(v, "auto") == 0) return IoPref::Auto;
    if (std::strcmp(v, "mmap") == 0) return IoPref::Mmap;
    if (std::strcmp(v, "direct") == 0) return IoPref::Direct;
    die(err, std::string("STRATA_ONE_PLE_IO=") + v + " is not auto, mmap or direct");
}
// STRATA_ONE_PLE_WARM: unset = 0; "0" or "1". Any other text is a fault (exit 2).
inline bool warm_from_env(std::FILE* err = stderr) {
    const char* v = strata_one_env("STRATA_ONE_PLE_WARM");
    if (v == nullptr || v[0] == '\0' || std::strcmp(v, "0") == 0) return false;
    if (std::strcmp(v, "1") == 0) return true;
    die(err, std::string("STRATA_ONE_PLE_WARM=") + v + " is not 0 or 1");
}
// The RAM that the table may use, in bytes, from pc.mem.avail_gb (GiB); < 0: the fact is missing.
inline int64_t avail_ram_bytes(const strata_oc_facts* pc) {
    double gb = 0.0;
    if (pc == nullptr || !strata_oc_get_dbl(pc, "pc.mem.avail_gb", &gb) || gb <= 0.0) return -1;
    return (int64_t) (gb * kGiB);
}
// The floor of free RAM that must stay free, in bytes, from owner.min_avail_ram_gb (GiB, owner data, no literal); < 0: missing.
inline int64_t min_floor_bytes(const strata_oc_facts* pc) {
    double gb = 0.0;
    if (pc == nullptr || !strata_oc_get_dbl(pc, "owner.min_avail_ram_gb", &gb) || gb <= 0.0) return -1;
    return (int64_t) (gb * kGiB);
}

// Auto: Mmap when ple_bytes + host_arena_b + min_floor_b <= avail_ram_b (the sum cannot wrap: a sum that does not fit is "does not fit"), else Direct.
// A forced mode (mmap / direct) is kept as it is: the owner chose it.
inline K::PleIo choose_ple_io(int64_t ple_bytes, int64_t avail_ram_b, int64_t min_floor_b, int64_t host_arena_b, IoPref pref) {
    if (pref == IoPref::Mmap) return K::PleIo::Mmap;
    if (pref == IoPref::Direct) return K::PleIo::Direct;
    if (ple_bytes < 0 || avail_ram_b < 0 || min_floor_b < 0 || host_arena_b < 0) return K::PleIo::Direct;   // a missing fact: no RAM is assumed
    const uint64_t need = (uint64_t) ple_bytes;
    const uint64_t extra = (uint64_t) host_arena_b + (uint64_t) min_floor_b;
    if (need > (uint64_t) INT64_MAX || extra > (uint64_t) INT64_MAX - need) return K::PleIo::Direct;
    return need + extra <= (uint64_t) avail_ram_b ? K::PleIo::Mmap : K::PleIo::Direct;
}
inline K::PleIo choose_ple_io(int64_t ple_bytes, int64_t avail_ram_b, int64_t min_floor_b, int64_t host_arena_b) {
    return choose_ple_io(ple_bytes, avail_ram_b, min_floor_b, host_arena_b, io_pref_from_env());
}

// The options of PleTable::open for this model. io = the I/O of choose_ple_io; warm only for Mmap (a warm Direct table is a fault: Direct has no pages to touch).
inline K::PleIoOptions make_io_options(const K::PleConsts* consts, K::PleIo io, bool warm, std::FILE* err = stderr) {
    if (warm && io != K::PleIo::Mmap) die(err, "STRATA_ONE_PLE_WARM=1 needs the Mmap I/O (the table is read direct)");
    K::PleIoOptions o;
    o.mode = io;
    o.consts = consts;
    o.warm = warm;
    return o;
}

}  // namespace qwen4::ple
