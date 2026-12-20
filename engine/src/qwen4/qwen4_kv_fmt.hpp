// qwen4_kv_fmt.hpp - U-B3b-5 fix turn 1 (review row 1: the quantised KV formats of the card pool, DESIGN-QWEN4.md:424). ASD-STE100. Host header, C++17, no CUDA type.
// One table says which arrays a KV pool of one layer holds for each format of STRATA_ONE_KV_FMT, and how many bytes one position (one cell) takes in each array. The byte count of a
// position (kv_bytes_per_pos, qwen4_kv_pool.hpp), the page layout of KvCard (qwen4_family_mem.hpp) and the pointer sets of the kernels (qsa_pools_of, qwen4_trunk_ops.hpp) all read this
// table: there is no second copy of the sizes.
//   format 0      : FP16.             arrays K fp16, V fp16.                                  kv_append_step (existing).
//   format 1 and 2: q8_0 (K8V8).      arrays K codes int8, V codes int8, K scales, V scales.  kv_append_q8_steps (kv_q8.hpp:33); attention mode 1 (qsa_decode_attn.hpp:23-26).
//   format 3      : K8V4 (hybrid).    arrays K codes int8, K scales, V Q4_0 blocks.           kv_append_q8_steps for K, V rotated by fwht256 then kv_append_q4_steps (kv_q4.hpp:50);
//                                                                                             attention mode 3: K is not rotated, V is rotated, the caller rotates the output back
//                                                                                             (src/core/layer.cpp:1230-1241, :1315). Same as the core engine of this tree.
// The core names format 3 K8V4 (one_kv.hpp:220). A pure Q4_0 K and V pool (attention mode 2) has no number in STRATA_ONE_KV_FMT and is not wired.
// Format 1 and 2 differ only in the layers of the core that they shrink (one_kv.hpp:220-228): the Qwen4 KV layers are all of class 1, so they have the same pool.
#pragma once

#include <cstdint>
#include <string>

#include "qwen4_trunk.cuh"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"

namespace qwen4 {

enum KvRole { kRoleKFp16 = 0, kRoleVFp16, kRoleKCode, kRoleVCode, kRoleKScale, kRoleVScale, kRoleVQ4 };

struct KvParts {
    int fmt = 0;
    int n = 0;                       // arrays of one layer
    KvRole role[4] = {kRoleKFp16, kRoleKFp16, kRoleKFp16, kRoleKFp16};
    int64_t per_cell[4] = {0, 0, 0, 0};   // bytes of one cell (one position of one layer) in each array
    int64_t cell_bytes() const { int64_t s = 0; for (int i = 0; i < n; ++i) s += per_cell[i]; return s; }
};

// false: `why` names the fault (a format outside 0 .. 3, or a head width that the kernels of the format do not take).
inline bool kv_fmt_parts(const TrunkDims& d, int fmt, KvParts* out, std::string* why) {
    auto bad = [&](const std::string& s) { if (why != nullptr) *why = s; return false; };
    *out = KvParts();
    if (fmt < 0 || fmt > 3) return bad("the KV format " + std::to_string(fmt) + " is not in 0 .. 3");
    const int64_t kvh = d.attn_kv_heads, hk = d.attn_key_len, hv = d.attn_value_len;
    if (kvh < 1 || hk < 1 || hv < 1) return bad("m.attn.kv_heads, m.attn.key_length and m.attn.value_length must be positive");
    out->fmt = fmt;
    if (fmt == 0) {
        out->n = 2;
        out->role[0] = kRoleKFp16; out->per_cell[0] = kvh * hk * (int64_t) sizeof(uint16_t);
        out->role[1] = kRoleVFp16; out->per_cell[1] = kvh * hv * (int64_t) sizeof(uint16_t);
        return true;
    }
    namespace K = strata::kernels;
    if (hk != hv) return bad("the quantised KV pools take m.attn.key_length = m.attn.value_length (the kernels use one head width)");
    if (hk % K::KV_Q8_GROUP != 0) return bad("the q8_0 KV pool needs m.attn.key_length to be a multiple of " + std::to_string(K::KV_Q8_GROUP));
    const int64_t scale_b = kvh * (hk / K::KV_Q8_GROUP) * (int64_t) sizeof(uint16_t);
    if (fmt == 1 || fmt == 2) {
        out->n = 4;
        out->role[0] = kRoleKCode;  out->per_cell[0] = kvh * hk;
        out->role[1] = kRoleVCode;  out->per_cell[1] = kvh * hv;
        out->role[2] = kRoleKScale; out->per_cell[2] = scale_b;
        out->role[3] = kRoleVScale; out->per_cell[3] = scale_b;
        return true;
    }
    if (hk != 256) return bad("the K8V4 KV pool (format 3) needs m.attn.key_length = 256 (the Hadamard rotation of kv_q4.hpp works on rows of 256)");
    out->n = 3;
    out->role[0] = kRoleKCode;  out->per_cell[0] = kvh * hk;
    out->role[1] = kRoleKScale; out->per_cell[1] = scale_b;
    out->role[2] = kRoleVQ4;    out->per_cell[2] = kvh * (int64_t) K::kv_q4_bytes_per_head((int) hv);
    return true;
}

}  // namespace qwen4
