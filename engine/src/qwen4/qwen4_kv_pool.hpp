// qwen4_kv_pool.hpp - the bytes of one position of the Qwen4 KV (family math; qwen4_family.hpp calls it). ASD-STE100. Host header, C++17, no CUDA type.
// Unit U-B3b-5 wrote this file with a paged pool and a prefix cache. Unit Q-REMOVE removed them and the switch reader: the core owns the block table, the pool,
// the KV switches and the kept starts (core/one_session_mem.hpp, core/one_kv.hpp, core/one_prefix.hpp). The device side of one slot is KvCard (qwen4_family_mem.cu).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "qwen4_kv_fmt.hpp"
#include "qwen4_one_hub.hpp"
#include "qwen4_trunk.cuh"

namespace qwen4 {

// ---- the bytes of one position ------------------------------------------------------------------------------------------------------------------------
// The layer table of the KV (one_kv.hpp strata_kv_layer): each QSA layer of the trunk and each drafter layer holds K and V of kv_heads x key_length / value_length for each position.
// Fix turn 1 (review row 1): the bytes of a position in a layer are the bytes that the card pools hold (kv_fmt_parts, qwen4_kv_fmt.hpp: FP16, q8_0 int8 codes + fp16 scales, K8V4), not the
// estimate of strata_kv_plan (which gives 1 / 2 and 12 / 32 of FP16, a few bytes under the real pools). The layer table only counts the layers.
inline std::vector<strata_kv_layer> kv_layer_table(const TrunkDims& d) {
    std::vector<strata_kv_layer> t;
    const int64_t per_layer = 2 * d.attn_kv_heads * (d.attn_key_len + d.attn_value_len);
    for (int64_t il = 0; il < d.n_trunk; ++il) if (layer_is_qsa(d, il)) t.push_back(strata_kv_layer{per_layer, 1});
    for (int64_t j = 0; j < d.drafter_layers; ++j) t.push_back(strata_kv_layer{per_layer, 1});   // the MTP block is a QSA layer (m.drafter.layers = 1)
    return t;
}
// The indexer holds one pooled key (idx_key_length f32) for each idx_block cells (qsa.hpp QsaIndexerBuffers: pooled). DEVIATION from DESIGN-QWEN4.md:424 and :431 (a q8_0 K-only indexer cache):
// the kernels of this tree read the pooled f32 blocks (native_qsa_indexer.hpp, qsa.hpp:219); a q8_0 indexer cache needs a new kernel. No unit of DESIGN-QWEN4.md section 5 or 6 owns that kernel:
// the open ruling is named in U-B3B-5-REPORT.md (fix turn 1, row 3). The bytes here are the bytes of the kernels that exist.
inline int64_t kv_idx_bytes_per_pos(const TrunkDims& d, int idx_block) {
    if (idx_block < 1) return 0;
    return (d.idx_key_len * (int64_t) sizeof(float) + idx_block - 1) / idx_block;
}
struct KvBytes {
    int64_t kv_pos_b = 0;     // K and V of all QSA layers (trunk and MTP) for one position, in the format
    int64_t idx_pos_b = 0;    // the indexer of the same layers for one position
    int64_t pos_b = 0;        // kv_pos_b + idx_pos_b
    int n_layers = 0;         // the QSA layers that hold a KV (trunk + MTP)
    std::string err;          // not empty: the format does not fit the head width (kv_fmt_parts); the bytes are 0
};
inline KvBytes kv_bytes_per_pos(const TrunkDims& d, int fmt, int idx_block) {
    KvBytes b;
    KvParts parts;
    if (!kv_fmt_parts(d, fmt < 0 ? 0 : fmt, &parts, &b.err)) return b;
    b.n_layers = (int) kv_layer_table(d).size();
    b.kv_pos_b = (int64_t) b.n_layers * parts.cell_bytes();
    b.idx_pos_b = kv_idx_bytes_per_pos(d, idx_block) * b.n_layers;
    b.pos_b = b.kv_pos_b + b.idx_pos_b;
    return b;
}

}  // namespace qwen4
