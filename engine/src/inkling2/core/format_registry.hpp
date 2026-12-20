// core/format_registry.hpp - ink/one-fr1 (ONE ENGINE, ONE-ENGINE-DESIGN-v3.md section 3(b)): the format registry, part 1.
// The format id table and, for each lever, the formats it can act on (the format condition in that lever's code). The census of
// a loaded model says, for each switched-on lever, how many layers or matrices it can act on, or why it cannot (R-ENG: strata AND
// GGUF). The runtime gates of a lever (M range, compute capability, layer split) stay in its code; this is the format part only.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
#include "../../one/core/one_reader.hpp"   // LD2: the format ids of the shared loader layer (STRATA_RD_FMT_*)

namespace ink_core {

// The weight format ids: the strata ids (cuda/ink_cuda.cuh InkFmt = ink_manifest.h WFmt). One table, one meaning each.
enum FmtId : int {
    kS1_25 = 0, kS1_5 = 1, kS2_K = 2, kS3_K = 3, kS4_K = 4, kS5_K = 5, kS6_K = 6, kS8_K = 8,
    kSF4 = 15, kMX8 = 16, kGGUF_RAW = 20, kQ8ROW = 100, kF32 = 101, kBF16 = 102, kF16 = 103,
};

// LD2: the loader layer (one/core/one_loader.hpp) names a tensor format with the ids of one_reader.hpp. One id, one meaning: both tables must agree.
static_assert((int) kS1_25 == (int) STRATA_RD_FMT_S1_25 && (int) kS1_5 == (int) STRATA_RD_FMT_S1_5 && (int) kS2_K == (int) STRATA_RD_FMT_S2_K && (int) kS3_K == (int) STRATA_RD_FMT_S3_K &&
              (int) kS4_K == (int) STRATA_RD_FMT_S4_K && (int) kS5_K == (int) STRATA_RD_FMT_S5_K && (int) kS6_K == (int) STRATA_RD_FMT_S6_K && (int) kS8_K == (int) STRATA_RD_FMT_S8_K,
              "format ids of the S_K family differ from one_reader.hpp");
static_assert((int) kSF4 == (int) STRATA_RD_FMT_SF4 && (int) kMX8 == (int) STRATA_RD_FMT_MX8 && (int) kGGUF_RAW == (int) STRATA_RD_FMT_GGUF_RAW && (int) kQ8ROW == (int) STRATA_RD_FMT_Q8_ROW,
              "format ids of SF4 / MX8 / GGUF_RAW / Q8_ROW differ from one_reader.hpp");
static_assert((int) kF32 == (int) STRATA_RD_FMT_F32 && (int) kBF16 == (int) STRATA_RD_FMT_BF16 && (int) kF16 == (int) STRATA_RD_FMT_F16,
              "format ids of F32 / BF16 / F16 differ from one_reader.hpp");

inline const char* fmt_label(int f) {
    switch (f) {
        case kS1_25: return "S1_25"; case kS1_5: return "S1_5"; case kS2_K: return "S2_K"; case kS3_K: return "S3_K";
        case kS4_K: return "S4_K"; case kS5_K: return "S5_K"; case kS6_K: return "S6_K"; case kS8_K: return "S8_K";
        case kSF4: return "SF4"; case kMX8: return "MX8"; case kGGUF_RAW: return "GGUF_RAW"; case kQ8ROW: return "Q8_ROW";
        case kF32: return "F32"; case kBF16: return "BF16"; case kF16: return "F16";
        default: return "UNKNOWN";
    }
}
inline bool fmt_is_sk(int f) {
    return f == kS1_25 || f == kS1_5 || f == kS2_K || f == kS3_K || f == kS4_K || f == kS5_K || f == kS6_K || f == kS8_K;
}

// The census of a loaded model: expert layers by the flags the MoE dispatch reads, matrices (2-D, both sides > 1) by format.
struct FmtCensus {
    std::string source;          // strata / gguf / safetensors
    int layers = 0;              // physical layers
    int l_sf4mx8 = 0;            // layers with SF4 or MX8 experts
    int l_sk = 0;                // layers with S_K experts
    int l_gguf = 0;              // layers with GGUF_RAW experts
    int l_sk_and_sf4mx8 = 0;     // layers with S_K beside SF4/MX8 experts
    int t_q8row = 0, t_bf16 = 0, t_f32 = 0, t_sk = 0, t_other = 0;   // trunk matrices
    int d_sk56 = 0;              // drafter matrices in S5_K or S6_K
    int head_fmt = -1;           // the head (model.llm.unembed.weight); -1: none
    void add_layer(bool sf4, bool mx8, bool sk, bool gguf) {
        const bool sm = sf4 || mx8;
        l_sf4mx8 += sm ? 1 : 0;
        l_sk += sk ? 1 : 0;
        l_gguf += gguf ? 1 : 0;
        l_sk_and_sf4mx8 += (sk && sm) ? 1 : 0;
    }
    void add_trunk(int f, int64_t rows, int64_t cols) {
        if (rows <= 1 || cols <= 1) return;
        if (f == kQ8ROW) ++t_q8row;
        else if (f == kBF16) ++t_bf16;
        else if (f == kF32) ++t_f32;
        else if (fmt_is_sk(f)) ++t_sk;
        else ++t_other;
    }
    void add_drafter(int f, int64_t rows, int64_t cols) {
        if (rows >= 1 && cols > 1 && (f == kS5_K || f == kS6_K)) ++d_sk56;
    }
};

// The switches of the levers in the registry (the caller reads them from ink_trace).
struct LeverOn {
    bool ot5 = false, skc = false, sf4pd = false, q8l = false, denset = false, denset_bf16 = false, mxg = false;
    bool hc2 = false, hc2p = false, hc2d = false, hc2dl = false, f32t = false;
    bool any() const { return ot5 || skc || sf4pd || q8l || denset || mxg || hc2 || hc2p || hc2d || hc2dl || f32t; }
};

struct LeverCap {
    const char* lever;
    bool on;
    int acts;           // layers or matrices the lever can act on by format (0 = not on this model)
    const char* unit;   // "layers" or "matrices" or "head"
    const char* why;    // the format reason when acts == 0
};

// The format rule of each lever = the format condition in its code (one_fr1_selftest.py check 5 holds each to its source line).
inline std::vector<LeverCap> lever_caps(const FmtCensus& c, const LeverOn& o) {
    const int head_s6 = (c.head_fmt == kS6_K) ? 1 : 0;
    std::vector<LeverCap> v;
    v.push_back({"OT5", o.ot5, c.l_sf4mx8, "layers", "no SF4/MX8 expert layer (GGUF_RAW and S_K experts take other kernels)"});
    v.push_back({"SKC", o.skc, c.l_sk_and_sf4mx8, "layers", "no layer with S_K experts beside SF4/MX8 experts"});
    v.push_back({"SF4PD", o.sf4pd, c.l_sf4mx8, "layers", "no SF4/MX8 expert layer"});
    v.push_back({"Q8L", o.q8l, c.t_bf16 + c.t_q8row, "matrices", "no BF16 or Q8_ROW trunk matrix"});
    v.push_back({"DENSET", o.denset, c.t_q8row + (o.denset_bf16 ? c.t_bf16 : 0), "matrices",
                 "no Q8_ROW trunk matrix (the BF16 form needs INK_DENSET_BF16=1)"});
    v.push_back({"MXG", o.mxg, (c.t_q8row > 0 && c.t_bf16 > 0) ? c.t_q8row : 0, "matrices",
                 "the trunk has not both BF16 and Q8_ROW matrices"});
    v.push_back({"HC2", o.hc2, head_s6, "head", "the head is not S6_K"});
    v.push_back({"HC2P", o.hc2p, head_s6, "head", "the head is not S6_K"});
    v.push_back({"HC2D", o.hc2d, head_s6, "head", "the head is not S6_K"});
    v.push_back({"HC2DL", o.hc2dl, c.d_sk56, "matrices", "no S5_K or S6_K drafter matrix"});
    v.push_back({"F32T", o.f32t, c.t_f32, "matrices", "no F32 trunk matrix"});
    return v;
}

// One JSON line; "" when no lever of the registry is on (then the caller writes nothing: identity off).
inline std::string fmt_census_line(const FmtCensus& c, const LeverOn& o) {
    if (!o.any()) return std::string();
    char b[512];
    std::string s = "[ink-fmt] {\"v\":1,\"seq\":0,\"tp\":\"CENSUS\",\"src\":\"" + c.source + "\"";
    std::snprintf(b, sizeof(b), ",\"layers\":%d,\"l_sf4mx8\":%d,\"l_sk\":%d,\"l_gguf\":%d,\"l_sk_sf4mx8\":%d,\"t_q8row\":%d,\"t_bf16\":%d,"
                  "\"t_f32\":%d,\"t_sk\":%d,\"t_other\":%d,\"d_sk56\":%d,\"head\":\"%s\",\"levers\":[",
                  c.layers, c.l_sf4mx8, c.l_sk, c.l_gguf, c.l_sk_and_sf4mx8, c.t_q8row, c.t_bf16, c.t_f32, c.t_sk, c.t_other, c.d_sk56,
                  c.head_fmt < 0 ? "none" : fmt_label(c.head_fmt));
    s += b;
    bool first = true;
    for (const auto& l : lever_caps(c, o)) {
        if (!l.on) continue;
        std::snprintf(b, sizeof(b), "%s{\"lever\":\"%s\",\"acts\":%d,\"unit\":\"%s\",\"why\":\"%s\"}", first ? "" : ",", l.lever, l.acts,
                      l.unit, l.acts > 0 ? "" : l.why);
        s += b;
        first = false;
    }
    s += "]}\n";
    return s;
}

}  // namespace ink_core
