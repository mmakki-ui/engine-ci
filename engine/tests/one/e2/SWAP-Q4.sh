#!/bin/bash
# SWAP-Q4.sh - unit HS-5 (hot swap, Qwen4): host test of engine/src/qwen4/qwen4_loader.hpp, qwen4_family.hpp, qwen4_family_exp.hpp, qwen4_family_step.hpp, qwen4_family_step.cu.
# Needs g++ and python3 only (no CUDA, no nvcc, no card). Prints one CASE <name> PASS or FAIL line per case, and PASS SWAP-Q4 at the end. ASD-STE100.
# Cases:
#   sq4_parts (headers + recording StepDevice):
#     LOADER-CLOSE     Qwen4Loader::close() clears dir/facts/layers/model; re-open on different shards works without duplicate tensor fault.
#     PROBE-MULTI      probe_file reads shard-1 GGUF metadata and sums m.expert_bytes and m.experts_gb across all shards (ignores non-expert tensors).
#     PROBE-REFUSE     probe_file refuses missing shard, bad magic, missing metadata, mismatched compiled size, and out-of-bounds shard; zero device calls.
#     EXP-RESET        ExpertSet::reset() clears layout, pointers, backend, addr_, on_card_, err_ and ready() state cleanly.
#     FAM-REBIND       Family::cb_close() clears bound_kv_/open_slots_/rows_; CardOps::close() clears set_/store_/kv_/head_/runner_; second open rebinds KV on same SessionMem*.
#     STALE-AFTER-CLOSE Family::cb_close() and CardOps::close() reset accepted_/dims_/idx_block_ so open()/spec()/kv_pos_bytes() after close() require accepts() and spec().
#     FAIL-OPEN-CLEAN  CardOps::fail_open() resets FileStore (0 leaked FDs), ExpertSet, cfg_, and device cleanly on both open_trunk and open_weights failure so the next open succeeds.
#   sq4_cu (real qwen4_family_step.cu + CUDA/kernel stubs):
#     DEVREAD-GUARD    strata_one_dev_read before open and after close returns later=0 with no SIGFPE (child fork guard); while open later>0.
#     READER-CLOSE     strata_one_open_reader sets out->close which calls the_loader().close() and clears the_shards().
#     CU-PROBE-WIRE    strata_one_family()->probe_file works through the compiled step.cu build.
#     DEV-RESWAP       Full strata_one_family open -> slot_open -> close -> rd.close -> open(B) -> slot_open(B) -> close -> rd.close.
#     OPEN-WEIGHTS-FAIL CardDev::open_weights failure mid-load releases all CUDA allocs, streams, HeadBuffers, and PleTable; next open recovers cleanly.
#   sq4_main (real one_main.cpp + real qwen4_family_step.cu + stubs):
#     E2E-SWAP         Boot on 2-shard Model A -> GEN -> SWAP_MODEL 2-shard Model B -> SWAPOK + probe_file experts_gb -> refused swap -> GEN -> QUIT.
# SWAP_Q4: test hook folder holding Qwen4 files (default: engine/src/qwen4).
set -u
trap '' PIPE
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
S=$(cd "$D/../../../.." && pwd)
E="$S/engine"
Q4=${SWAP_Q4:-$E/src/qwen4}
T=$(mktemp -d "${TMPDIR:-/tmp}/swap-q4.XXXXXX") || exit 2
trap 'rm -rf "$T"' EXIT
NFAIL=0

# Local CUDA stub layered over repo syntax/cuda_runtime.h (allows host link + execution of qwen4_family_step.cu).
cat > "$T/cuda_runtime.h" <<CPP
#pragma once
#include "$E/tests/one/b3b4cuda/syntax/cuda_runtime.h"
#include <cstdlib>
#include <cstring>
namespace sq4_cuda {
extern int g_live_allocs;
extern int g_live_streams;
extern int g_live_hb;
extern int g_live_ple;
extern bool g_fail_ops_init;
extern bool g_fail_be_init;
inline void* stub_malloc(size_t n) {
    // Keep small buffers host-readable (for logits/tokens copy) and tag large weight allocs with a small backing block.
    const size_t cap = (n > (size_t) (4U << 20)) ? (size_t) 4096U : (n ? n : 16U);
    void* p = std::malloc(cap);
    if (p) { std::memset(p, 0, cap); ++g_live_allocs; }
    return p;
}
inline void stub_free(void* p) {
    if (p) { --g_live_allocs; std::free(p); }
}
}
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = (cudaStream_t) 1; ++sq4_cuda::g_live_streams; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t s) { if (s) --sq4_cuda::g_live_streams; return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemGetInfo(size_t* fr, size_t* tot) {
    if (fr) *fr = (size_t) 16ULL << 30;
    if (tot) *tot = (size_t) 24ULL << 30;
    return cudaSuccess;
}
#undef cudaMalloc
#undef cudaFree
#undef cudaMemset
#undef cudaMemcpy
#undef cudaMemcpyAsync
#undef cudaHostAlloc
#undef cudaFreeHost
#define cudaMalloc(p, n) (([&]() -> cudaError_t { *(p) = sq4_cuda::stub_malloc((n)); return *(p) ? cudaSuccess : cudaErrorMemoryAllocation; })())
#define cudaFree(p) (sq4_cuda::stub_free((p)), cudaSuccess)
#define cudaMemset(p, v, n) ((void)(p), (void)(v), (void)(n), cudaSuccess)
#define cudaMemcpy(d, s, n, k) ((void)(d), (void)(s), (void)(n), (void)(k), cudaSuccess)
#define cudaMemcpyAsync(d, s, n, k, st) ((void)(d), (void)(s), (void)(n), (void)(k), (void)(st), cudaSuccess)
#define cudaHostAlloc(p, n, f) ((void)(f), (*(p) = std::calloc(1, (n) ? (n) : 1)) ? cudaSuccess : cudaErrorMemoryAllocation)
#define cudaFreeHost(p) (std::free((p)), cudaSuccess)
CPP
# Drop duplicate inline defs from included syntax/cuda_runtime.h? Preprocessor macros override calls in qwen4_family_step.cu cleanly!

mkdir -p "$T/geo/strata/core"
cat > "$T/geo/strata/core/geometry_selected.hpp" <<HPP
#pragma once
#include "$E/include/strata/core/geometries/q4_lite.hpp"
HPP

INC=(-I "$Q4" -I "$(dirname "$Q4")" -I "$E/src/qwen4" -I "$E/src/one" -I "$E/src/one/core" -I "$E/src" -I "$T/geo" -I "$E/include")
CU_INC=(-I "$T" "${INC[@]}")

# ---- Shared synthetic sparse multi-shard Qwen4 GGUF builder ----
cat > "$T/q4_test_gguf.hpp" <<'CPP'
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include "gen/qwen4_sizes.gen.h"
#include "qwen4_one_sizes.hpp"

namespace sq4 {

namespace sq4_z {
#define QWEN4_SIZES_KERNELS
#define QWEN4_SIZES_GEOMETRY
#include "gen/qwen4_sizes.gen.h"
#undef QWEN4_SIZES_KERNELS
#undef QWEN4_SIZES_GEOMETRY
}

enum GgmlType {
    kF32 = 0,
    kF16 = 1,
    kQ4_0 = 2,
    kQ8_0 = 8,
    kIQ3_XXS = 18,
    kIQ2_S = 22,
    kBF16 = 30
};

inline uint64_t type_row_bytes(int t, int64_t ne0) {
    if (t == kF32) return (uint64_t) ne0 * 4ULL;
    if (t == kF16 || t == kBF16) return (uint64_t) ne0 * 2ULL;
    if (t == kQ8_0) return (uint64_t) (ne0 / 32) * 34ULL;
    if (t == kQ4_0) return (uint64_t) (ne0 / 32) * 18ULL;
    if (t == kIQ3_XXS) return (uint64_t) (ne0 / 256) * 98ULL;
    if (t == kIQ2_S) return (uint64_t) (ne0 / 256) * 82ULL;
    return 0;
}

class GgufWriter {
public:
    struct Kv {
        std::string key;
        uint32_t type = 0; // 4=u32, 5=i32, 6=f32, 8=str, 9=arr
        uint32_t elem_type = 0;
        uint32_t u32 = 0;
        int32_t i32 = 0;
        float f32 = 0.0f;
        std::string str;
        std::vector<int32_t> iarr;
        std::vector<uint64_t> u64arr;
    };
    struct Tensor {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type = kF32;
        uint64_t off = 0;
        uint64_t nbytes = 0;
    };

    void add_str(const std::string& k, const std::string& v) { Kv x; x.key = k; x.type = 8; x.str = v; kvs_.push_back(x); }
    void add_u32(const std::string& k, uint32_t v) { Kv x; x.key = k; x.type = 4; x.u32 = v; kvs_.push_back(x); }
    void add_i32(const std::string& k, int32_t v) { Kv x; x.key = k; x.type = 5; x.i32 = v; kvs_.push_back(x); }
    void add_f32(const std::string& k, float v) { Kv x; x.key = k; x.type = 6; x.f32 = v; kvs_.push_back(x); }
    void add_i32_arr(const std::string& k, const std::vector<int32_t>& v) { Kv x; x.key = k; x.type = 9; x.elem_type = 5; x.iarr = v; kvs_.push_back(x); }
    void add_u64_arr(const std::string& k, const std::vector<uint64_t>& v) { Kv x; x.key = k; x.type = 9; x.elem_type = 10; x.u64arr = v; kvs_.push_back(x); }

    void add_tensor(const std::string& name, std::vector<uint64_t> dims, uint32_t type, uint64_t custom_bytes = 0) {
        Tensor t;
        t.name = name;
        t.dims = dims;
        t.type = type;
        if (custom_bytes > 0) {
            t.nbytes = custom_bytes;
        } else {
            uint64_t rb = type_row_bytes((int) type, (int64_t) dims[0]);
            uint64_t rows = 1;
            for (size_t i = 1; i < dims.size(); ++i) rows *= dims[i];
            t.nbytes = rb * rows;
        }
        cur_off_ = (cur_off_ + 31ULL) & ~31ULL;
        t.off = cur_off_;
        cur_off_ += t.nbytes;
        tensors_.push_back(t);
    }

    bool write(const std::string& path, bool truncate_short = false) const {
        std::vector<uint8_t> buf;
        auto push_bytes = [&](const void* p, size_t n) {
            const uint8_t* b = static_cast<const uint8_t*>(p);
            buf.insert(buf.end(), b, b + n);
        };
        auto push_u32 = [&](uint32_t v) { push_bytes(&v, 4); };
        auto push_i32 = [&](int32_t v) { push_bytes(&v, 4); };
        auto push_u64 = [&](uint64_t v) { push_bytes(&v, 8); };
        auto push_f32 = [&](float v) { push_bytes(&v, 4); };
        auto push_str = [&](const std::string& s) { push_u64((uint64_t) s.size()); push_bytes(s.data(), s.size()); };

        push_bytes("GGUF", 4);
        push_u32(3);
        push_u64((uint64_t) tensors_.size());
        push_u64((uint64_t) kvs_.size());
        for (const Kv& k : kvs_) {
            push_str(k.key);
            push_u32(k.type);
            if (k.type == 4) push_u32(k.u32);
            else if (k.type == 5) push_i32(k.i32);
            else if (k.type == 6) push_f32(k.f32);
            else if (k.type == 8) push_str(k.str);
            else if (k.type == 9 && k.elem_type == 5) {
                push_u32(k.elem_type);
                push_u64((uint64_t) k.iarr.size());
                for (int32_t v : k.iarr) push_i32(v);
            } else if (k.type == 9 && k.elem_type == 10) {
                push_u32(k.elem_type);
                push_u64((uint64_t) k.u64arr.size());
                for (uint64_t v : k.u64arr) push_u64(v);
            }
        }
        for (const Tensor& t : tensors_) {
            push_str(t.name);
            push_u32((uint32_t) t.dims.size());
            for (uint64_t d : t.dims) push_u64(d);
            push_u32(t.type);
            push_u64(t.off);
        }
        while (buf.size() % 32 != 0) buf.push_back(0);
        int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) return false;
        const ssize_t wn = ::write(fd, buf.data(), buf.size());
        if (wn != (ssize_t) buf.size()) { ::close(fd); return false; }
        const off_t total = truncate_short ? (off_t) (buf.size() + 64) : (off_t) (buf.size() + (cur_off_ > 0 ? cur_off_ : 64));
        const int tr = ::ftruncate(fd, total);
        ::close(fd);
        return tr == 0;
    }

private:
    std::vector<Kv> kvs_;
    std::vector<Tensor> tensors_;
    uint64_t cur_off_ = 0;
};

inline void add_qwen4_meta(GgufWriter& w, int hidden_override = -1, int vocab = sq4_z::kQwen4Vocab, int eos = 2,
                           bool include_vocab = true, int rope_dim_override = -1, const std::string& arch = "qwen4exp") {
    namespace Z = sq4_z;
    const int hidden = hidden_override > 0 ? hidden_override : Z::kQwen4Hidden;
    const int rope_dim = rope_dim_override > 0 ? rope_dim_override : Z::kQwen4RopeDim;
    const std::string p = arch + ".";
    w.add_str("general.architecture", arch);
    w.add_u32("general.alignment", 32);
    w.add_u32(p + "block_count", (uint32_t) Z::kQwen4Layers);
    w.add_u32(p + "embedding_length", (uint32_t) hidden);
    w.add_u32(p + "embedding_length_per_layer_input", (uint32_t) Z::kQwen4PleDim);
    w.add_u32(p + "context_length", 4096);
    w.add_u32(p + "attention.head_count", (uint32_t) Z::kQwen4Heads);
    w.add_u32(p + "attention.head_count_kv", (uint32_t) Z::kQwen4KVHeads);
    w.add_u32(p + "attention.key_length", (uint32_t) Z::kQwen4KeyLen);
    w.add_u32(p + "attention.value_length", (uint32_t) Z::kQwen4ValLen);
    w.add_f32(p + "attention.layer_norm_rms_epsilon", 1e-6f);
    w.add_u32(p + "attention.indexer.head_count", (uint32_t) Z::kQwen4IdxHeads);
    w.add_u32(p + "attention.indexer.key_length", (uint32_t) Z::kQwen4IdxKeyLen);
    w.add_u32(p + "attention.indexer.top_k", (uint32_t) Z::kQwen4IdxTopK);
    w.add_u32(p + "expert_count", (uint32_t) Z::kQwen4Experts);
    w.add_u32(p + "expert_used_count", (uint32_t) Z::kQwen4TopK);
    w.add_u32(p + "expert_feed_forward_length", (uint32_t) Z::kQwen4Inter);
    w.add_u32(p + "expert_shared_feed_forward_length", (uint32_t) Z::kQwen4SharedInter);
    w.add_u32(p + "rope.dimension_count", (uint32_t) rope_dim);
    w.add_f32(p + "rope.freq_base", 1000000.0f);
    w.add_u32(p + "nextn_predict_layers", (uint32_t) Z::kQwen4DrafterLayers);
    w.add_u32(p + "ple.conv_kernel", (uint32_t) Z::kQwen4PleConvKernel);
    w.add_u32(p + "ple.eos_token_id", (uint32_t) eos);
    w.add_u32(p + "ple.heads_per_ngram", (uint32_t) Z::kQwen4PleHeadsPerNgram);
    w.add_u32(p + "ple.image_token_id", 3);
    w.add_u32(p + "ple.ngram_size", (uint32_t) Z::kQwen4PleNgram);
    w.add_u32(p + "hyper_connection.count", (uint32_t) Z::kQwen4HcCount);
    w.add_u32(p + "hyper_connection.low_rank", (uint32_t) Z::kQwen4HcLowRank);
    w.add_i32_arr(p + "rope.dimension_sections", {11, 11, 10, 0});
    w.add_u32(p + "ssm.conv_kernel", (uint32_t) Z::kQwen4SsmConvKernel);
    w.add_u32(p + "ssm.group_count", (uint32_t) Z::kQwen4SsmGroups);
    w.add_u32(p + "ssm.inner_size", (uint32_t) Z::kQwen4SsmInner);
    w.add_u32(p + "ssm.state_size", (uint32_t) Z::kQwen4SsmState);
    w.add_u32(p + "ssm.time_step_rank", (uint32_t) Z::kQwen4SsmRank);
    w.add_u32(p + "full_attention_interval", (uint32_t) Z::kQwen4FullAttnInterval);
    w.add_i32_arr(p + "ple.layers", {1});
    std::vector<uint64_t> offs(16), vbs(16, 4ULL);
    for (int i = 0; i < 16; ++i) offs[(size_t) i] = (uint64_t) i * 4ULL;
    w.add_u64_arr(p + "ple.head_offsets", offs);
    w.add_u64_arr(p + "ple.head_vocab_sizes", vbs);
    w.add_u64_arr(p + "ple.layer_multipliers", {1ULL, 2ULL, 3ULL});
    if (include_vocab) w.add_u32(p + "vocab_size", (uint32_t) vocab);
    w.add_u32("tokenizer.ggml.eos_token_id", (uint32_t) eos);
    w.add_u32("tokenizer.ggml.padding_token_id", 0);
}

inline void add_trunk_layer(GgufWriter& w, int il, uint32_t exp_type) {
    namespace Z = sq4_z;
    const std::string p = "blk." + std::to_string(il) + ".";
    const uint64_t H = Z::kQwen4Hidden, HC = (uint64_t) Z::kQwen4HcCount * H, HR = Z::kQwen4HcLowRank;
    w.add_tensor(p + "hc_attn_norm.weight", {HC}, kF32);
    w.add_tensor(p + "hc_attn_up.weight", {HR, HC}, kBF16);
    w.add_tensor(p + "hc_attn_down_inject.weight", {HC, HR + Z::kQwen4HcCount}, kBF16);
    w.add_tensor(p + "hc_ffn_norm.weight", {HC}, kF32);
    w.add_tensor(p + "hc_ffn_up.weight", {HR, HC}, kBF16);
    w.add_tensor(p + "hc_ffn_down_inject.weight", {HC, HR + Z::kQwen4HcCount}, kBF16);
    const bool qsa = (il % Z::kQwen4FullAttnInterval) == (Z::kQwen4FullAttnInterval - 1);
    if (qsa) {
        const uint64_t Q = (uint64_t) Z::kQwen4Heads * Z::kQwen4KeyLen;
        const uint64_t K = (uint64_t) Z::kQwen4KVHeads * Z::kQwen4KeyLen;
        const uint64_t V = (uint64_t) Z::kQwen4KVHeads * Z::kQwen4ValLen;
        w.add_tensor(p + "attn_qkv_gate.weight", {H, 2 * Q + K + V}, kF16);
        w.add_tensor(p + "attn_q_norm.weight", {Z::kQwen4KeyLen}, kF32);
        w.add_tensor(p + "attn_k_norm.weight", {Z::kQwen4KeyLen}, kF32);
        w.add_tensor(p + "attn_output.weight", {(uint64_t) Z::kQwen4Heads * Z::kQwen4ValLen, H}, kF16);
        w.add_tensor(p + "indexer.q_proj.weight", {H, (uint64_t) Z::kQwen4IdxHeads * Z::kQwen4IdxKeyLen}, kF16);
        w.add_tensor(p + "indexer.k_proj.weight", {H, Z::kQwen4IdxKeyLen}, kF16);
        w.add_tensor(p + "indexer.q_norm.weight", {Z::kQwen4IdxKeyLen}, kF32);
        w.add_tensor(p + "indexer.k_norm.weight", {Z::kQwen4IdxKeyLen}, kF32);
    } else {
        const uint64_t CC = 2ULL * Z::kQwen4SsmState * Z::kQwen4SsmGroups + Z::kQwen4SsmInner;
        w.add_tensor(p + "attn_qkv_gate.weight", {H, CC + Z::kQwen4SsmInner}, kF16);
        w.add_tensor(p + "ssm_beta_alpha.weight", {H, 2ULL * Z::kQwen4SsmRank}, kBF16);
        w.add_tensor(p + "ssm_conv1d.weight", {Z::kQwen4SsmConvKernel, CC}, kF32);
        w.add_tensor(p + "ssm_dt.bias", {Z::kQwen4SsmRank}, kF32);
        w.add_tensor(p + "ssm_a", {Z::kQwen4SsmRank}, kF32);
        w.add_tensor(p + "ssm_norm.weight", {Z::kQwen4SsmState}, kF32);
        w.add_tensor(p + "ssm_out.weight", {Z::kQwen4SsmInner, H}, kF16);
    }
    w.add_tensor(p + "ffn_gate_inp.weight", {H, Z::kQwen4Experts}, kF16);
    w.add_tensor(p + "ffn_gate_inp_shexp.weight", {H, 1}, kF16);
    w.add_tensor(p + "ffn_gate_shexp.weight", {H, Z::kQwen4SharedInter}, kF16);
    w.add_tensor(p + "ffn_up_shexp.weight", {H, Z::kQwen4SharedInter}, kF16);
    w.add_tensor(p + "ffn_down_shexp.weight", {Z::kQwen4SharedInter, H}, kF16);
    w.add_tensor(p + "ffn_gate_exps.weight", {H, Z::kQwen4Inter, Z::kQwen4Experts}, exp_type);
    w.add_tensor(p + "ffn_up_exps.weight", {H, Z::kQwen4Inter, Z::kQwen4Experts}, exp_type);
    w.add_tensor(p + "ffn_down_exps.weight", {Z::kQwen4Inter, H, Z::kQwen4Experts}, exp_type);
    if (il == 0 || il == 1) {
        w.add_tensor(p + "ple_key.weight", {H, HC}, kF16);
        w.add_tensor(p + "ple_value.weight", {H, H}, kF16);
        w.add_tensor(p + "ple_norm_key.weight", {HC}, kF32);
        w.add_tensor(p + "ple_norm_query.weight", {HC}, kF32);
        w.add_tensor(p + "ple_norm_conv.weight", {HC}, kF32);
        w.add_tensor(p + "ple_conv1d.weight", {Z::kQwen4PleConvKernel, HC}, kF16);
    }
}

inline void add_mtp_layer(GgufWriter& w, int il, uint32_t exp_type) {
    namespace Z = sq4_z;
    const std::string p = "blk." + std::to_string(il) + ".";
    const uint64_t H = Z::kQwen4Hidden, HC = (uint64_t) Z::kQwen4HcCount * H, HR = Z::kQwen4HcLowRank;
    w.add_tensor(p + "hc_attn_norm.weight", {HC}, kF32);
    w.add_tensor(p + "hc_attn_up.weight", {HR, HC}, kBF16);
    w.add_tensor(p + "hc_attn_down_inject.weight", {HC, HR + Z::kQwen4HcCount}, kBF16);
    w.add_tensor(p + "hc_ffn_norm.weight", {HC}, kF32);
    w.add_tensor(p + "hc_ffn_up.weight", {HR, HC}, kBF16);
    w.add_tensor(p + "hc_ffn_down_inject.weight", {HC, HR + Z::kQwen4HcCount}, kBF16);
    const uint64_t Q = (uint64_t) Z::kQwen4Heads * Z::kQwen4KeyLen;
    const uint64_t K = (uint64_t) Z::kQwen4KVHeads * Z::kQwen4KeyLen;
    const uint64_t V = (uint64_t) Z::kQwen4KVHeads * Z::kQwen4ValLen;
    w.add_tensor(p + "attn_q.weight", {H, 2 * Q}, kF16);
    w.add_tensor(p + "attn_k.weight", {H, K}, kF16);
    w.add_tensor(p + "attn_v.weight", {H, V}, kF16);
    w.add_tensor(p + "attn_q_norm.weight", {Z::kQwen4KeyLen}, kF32);
    w.add_tensor(p + "attn_k_norm.weight", {Z::kQwen4KeyLen}, kF32);
    w.add_tensor(p + "attn_output.weight", {(uint64_t) Z::kQwen4Heads * Z::kQwen4ValLen, H}, kF16);
    w.add_tensor(p + "indexer.q_proj.weight", {H, (uint64_t) Z::kQwen4IdxHeads * Z::kQwen4IdxKeyLen}, kF16);
    w.add_tensor(p + "indexer.k_proj.weight", {H, Z::kQwen4IdxKeyLen}, kF16);
    w.add_tensor(p + "indexer.q_norm.weight", {Z::kQwen4IdxKeyLen}, kF32);
    w.add_tensor(p + "indexer.k_norm.weight", {Z::kQwen4IdxKeyLen}, kF32);
    w.add_tensor(p + "ffn_gate_inp.weight", {H, Z::kQwen4Experts}, kF16);
    w.add_tensor(p + "ffn_gate_inp_shexp.weight", {H, 1}, kF16);
    w.add_tensor(p + "ffn_gate_shexp.weight", {H, Z::kQwen4SharedInter}, kF16);
    w.add_tensor(p + "ffn_up_shexp.weight", {H, Z::kQwen4SharedInter}, kF16);
    w.add_tensor(p + "ffn_down_shexp.weight", {Z::kQwen4SharedInter, H}, kF16);
    w.add_tensor(p + "ffn_gate_exps.weight", {H, Z::kQwen4Inter, Z::kQwen4Experts}, exp_type);
    w.add_tensor(p + "ffn_up_exps.weight", {H, Z::kQwen4Inter, Z::kQwen4Experts}, exp_type);
    w.add_tensor(p + "ffn_down_exps.weight", {Z::kQwen4Inter, H, Z::kQwen4Experts}, exp_type);
    w.add_tensor(p + "nextn.eh_proj.weight", {2 * H, H}, kF16);
    w.add_tensor(p + "nextn.enorm.weight", {H}, kF32);
    w.add_tensor(p + "nextn.hnorm.weight", {HC}, kF32);
    w.add_tensor(p + "nextn.hc_head_norm.weight", {HC}, kF32);
    w.add_tensor(p + "nextn.hc_head_down.weight", {HC, HR}, kBF16);
    w.add_tensor(p + "nextn.hc_head_up.weight", {HR, HC}, kBF16);
}

inline bool write_full_2shard_model(const std::string& s0, const std::string& s1, uint32_t exp_type, int vocab, int eos) {
    namespace Z = sq4_z;
    const uint64_t H = Z::kQwen4Hidden, HC = (uint64_t) Z::kQwen4HcCount * H, HR = Z::kQwen4HcLowRank;
    GgufWriter w0, w1;
    add_qwen4_meta(w0, -1, vocab, eos);
    w0.add_u32("split.count", 2); w0.add_u32("split.no", 0);
    w0.add_tensor("token_embd.weight", {H, (uint64_t) vocab}, kF16);
    w0.add_tensor("per_layer_token_embd.weight", {(uint64_t) Z::kQwen4PleDim, 64}, kBF16);
    w0.add_tensor("output_hc_norm.weight", {HC}, kF32);
    w0.add_tensor("output_hc_down.weight", {HC, HR}, kBF16);
    w0.add_tensor("output_hc_up.weight", {HR, HC}, kBF16);
    w0.add_tensor("output_norm.weight", {H}, kF32);
    w0.add_tensor("output.weight", {H, (uint64_t) vocab}, kF16);
    for (int il = 0; il < 20; ++il) add_trunk_layer(w0, il, exp_type);
    w1.add_str("general.architecture", "qwen4exp");
    w1.add_u32("split.count", 2); w1.add_u32("split.no", 1);
    for (int il = 20; il < Z::kQwen4Layers - 1; ++il) add_trunk_layer(w1, il, exp_type);
    add_mtp_layer(w1, Z::kQwen4Layers - 1, exp_type);
    return w0.write(s0) && w1.write(s1);
}

}  // namespace sq4
CPP

# ================================================================== Program 1: headers & unit contracts
cat > "$T/sq4_parts.cpp" <<'CPP'
#include "qwen4_family_step.hpp"
#include "qwen4_family.hpp"
#include "qwen4_family_exp.hpp"
#include "qwen4_loader.hpp"
#include "q4_test_gguf.hpp"
#include "one_facts.hpp"
#include "one_session_mem.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

static int count_open_fds() {
    DIR* d = ::opendir("/proc/self/fd");
    if (!d) return -1;
    int n = 0;
    while (::readdir(d) != nullptr) ++n;
    ::closedir(d);
    return n;
}

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)
struct Case {
    const char* name; int before;
    explicit Case(const char* n) : name(n), before(g_fail) {}
    ~Case() { std::printf("CASE %s %s\n", name, g_fail == before ? "PASS" : "FAIL"); }
};

// SFINAE shims so SWAP-Q4.sh builds and fails cleanly on base before HS-5 methods exist.
template <class L> auto call_loader_close(L& l, int) -> decltype(l.close(), bool()) { l.close(); return true; }
template <class L> bool call_loader_close(L&, long) { return false; }

template <class E> auto call_exp_reset(E& e, int) -> decltype(e.reset(), bool()) { e.reset(); return true; }
template <class E> bool call_exp_reset(E&, long) { return false; }

template <class O> auto call_is_open(const O& o, int) -> decltype(o.is_open(), int()) { return o.is_open() ? 1 : 0; }
template <class O> int call_is_open(const O&, long) { return -1; }

struct RecDev : qwen4::StepDevice {
    int open_w = 0, close_n = 0, start_n = 0, trunk_n = 0, clear_n = 0, step_n = 0, commit_n = 0;
    bool fail_open_trunk = false, fail_open_weights = false;
    std::vector<std::string> files;
    std::vector<qwen4::ExpertW> exps;
    RecDev() {
        exps.resize(41);
        for (auto& e : exps) { e.n_routed = 256; e.gu_type = 0; e.d_type = 0; e.gate_b = 128; e.up_b = 128; e.down_b = 128; }
    }
    int64_t snap_bytes(const strata::kernels::QsaShapes&) const override { return 64; }
    int lane_fmt_of_type(int) const override { return 0; }
    bool open_weights(const qwen4::TrunkDims&, const strata::kernels::QsaShapes&, int, std::string* why) override {
        if (fail_open_weights) { if (why) *why = "injected open_weights fault"; return false; }
        ++open_w; return true;
    }
    std::vector<const qwen4::ExpertW*> expert_layers() const override {
        std::vector<const qwen4::ExpertW*> v;
        for (const auto& e : exps) v.push_back(&e);
        return v;
    }
    std::vector<std::string> model_files() const override { return files; }
    qwen4::MoeBackend* moe_backend() override {
        struct StubBe : qwen4::MoeBackend {
            bool fetch_routes(const int32_t*, int, std::vector<int32_t>*, std::string*) override { return true; }
            bool alloc_dev(int64_t, uint64_t* base, std::string*) override { *base = 0x1000; return true; }
            bool put_dev(uint64_t, const void*, int64_t, std::string*) override { return true; }
            bool alloc_stage(int, int64_t, uint64_t* base, std::string*) override { *base = 0x2000; return true; }
            bool stage_put(uint64_t, const void*, int64_t, std::string*) override { return true; }
            bool run_dev(int, const std::vector<qwen4::DevGroup>&, const float*, int, float*, std::string*) override { return true; }
            bool run_lane(const qwen4::LaneBatch&, const float*, int, float*, std::string*) override { return true; }
        };
        static StubBe be;
        return &be;
    }
    bool lane_start(std::string*) override { ++start_n; return true; }
    bool open_trunk(qwen4::MoeRunner&, const qwen4::KvCard&, std::string* why) override {
        if (fail_open_trunk) { if (why) *why = "injected trunk open fault"; return false; }
        ++trunk_n; return true;
    }
    qwen4::MtpEngine* mtp_engine() override {
        struct StubMtp : qwen4::MtpEngine {
            bool store_taps(int, const float*, int, std::string*) override { return true; }
            bool keep_prev_tap(int, int, std::string*) override { return true; }
            bool run_batch(const std::vector<qwen4::MtpSeg>& segs, std::vector<int32_t>* next_tok, std::string*) override {
                if (next_tok) next_tok->assign(segs.size(), 1);
                return true;
            }
        };
        static StubMtp m;
        return &m;
    }
    void close() override { ++close_n; }
    bool slot_clear(int, std::string*) override { ++clear_n; return true; }
    bool trunk_pass(const qwen4::BatchPlan&, const std::vector<int32_t>& tok, const std::vector<int32_t>&, const std::vector<int>& want, bool, qwen4::StepResult* r, std::string*) override {
        ++step_n;
        int n_out = 0;
        for (int w : want) if (w != 0) ++n_out;
        r->logits.assign((size_t) n_out * 64ULL, 0.0f);
        r->tok.assign((size_t) n_out, 1);
        r->finite.assign((size_t) n_out, 0);
        (void) tok;
        return true;
    }
    bool commit_slot(int, int, std::string*) override { ++commit_n; return true; }
    bool slot_save(int, void*, size_t, size_t*, std::string*) override { return false; }
    bool slot_restore(int, const void*, size_t, std::string*) override { return false; }
};

static int g_kv_open_n = 0, g_kv_close_n = 0;
namespace qwen4 {
bool KvCard::open(const KvCardCfg&, std::string*) { ++g_kv_open_n; return true; }
void KvCard::close() { ++g_kv_close_n; }
bool KvCard::sync_slot(int, const std::vector<int>&, std::string*) { return true; }
void KvCard::reset_slot(int) {}
const std::vector<QsaLayerState>& KvCard::slot_state(int) const { static const std::vector<QsaLayerState> v; return v; }
bool KvCard::save_slot(int, int64_t, uint8_t*, size_t, size_t*, std::string*) const { return false; }
void kv_card_set_io_stream(const KvCard*, void*) {}   // CFIX rank 4: the new symbol of qwen4_family_mem.cu adds no link fault
bool KvCard::restore_slot(int, int64_t, const uint8_t*, size_t, std::string*) { return false; }
}

static qwen4::CardOps::RowsFn empty_rows_fn() {
    return [](qwen4::StepRows* r, std::string*) {
        r->rb_gu = 1; r->rb_dn = 1; r->has_lane = false; r->has_stage = false;
        return true;
    };
}

static void fill_min_facts(strata_one_facts* f, int vocab = sq4::sq4_z::kQwen4Vocab, int eos = 2) {
    namespace Z = qwen4_one_sizes;
    std::memset(f, 0, sizeof(*f));
    for (int i = 0; i < Z::kGuardCount; ++i) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.9g", Z::kQwen4SizesGuard[i].compiled);
        strata_one_set(f, Z::kQwen4SizesGuard[i].key, buf);
    }
    strata_one_set(f, "m.indexer.block", "16");
    strata_one_set(f, "m.reserve.m_forest_cap", "16");
    strata_one_set(f, "m.ple.layers", "1");
    strata_one_set(f, "m.ple.head_offsets", "0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60");
    strata_one_set(f, "m.ple.head_vocab_sizes", "4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4");
    strata_one_set(f, "m.ple.layer_multipliers", "1,2,3");
    strata_one_set(f, "m.vocab_size", std::to_string(vocab).c_str());
    strata_one_set(f, "m.eos_token_id", std::to_string(eos).c_str());
    strata_one_set(f, "m.rope.dim", std::to_string(sq4::sq4_z::kQwen4RopeDim).c_str());
    strata_one_set(f, "m.rope.freq_base", "1000000");
    strata_one_set(f, "m.rms_eps", "1e-6");
    strata_one_set(f, "m.ple.eos_token_id", std::to_string(eos).c_str());
    strata_one_set(f, "m.ple.image_token_id", "3");
    strata_one_set(f, "m.hc.count", std::to_string(sq4::sq4_z::kQwen4HcCount).c_str());
    strata_one_set(f, "m.rope.sections", "11,11,10,0");
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string dir = argc > 1 ? argv[1] : "/tmp";

    // Write small sparse test GGUFs for loader and probe tests
    const std::string pA0 = dir + "/A0.gguf", pA1 = dir + "/A1.gguf";
    const std::string pB0 = dir + "/B0.gguf", pB1 = dir + "/B1.gguf";
    const std::string pBadArch = dir + "/bad_arch.gguf", pWrongArch = dir + "/wrong_arch.gguf", pBadHid = dir + "/bad_hid.gguf";
    const std::string pTrunc = dir + "/trunc.gguf", pNoVocab = dir + "/no_vocab.gguf", pBadRope = dir + "/bad_rope.gguf", pNoExp = dir + "/no_exp.gguf";
    const std::string pTxt = dir + "/not_gguf.bin";
    {
        sq4::GgufWriter a0, a1;
        sq4::add_qwen4_meta(a0, -1, 248320, 111);
        a0.add_u32("split.count", 2); a0.add_u32("split.no", 0);
        a0.add_tensor("blk.0.ffn_gate_exps.weight", {1ULL << 28}, sq4::kF32);   // 1 GiB expert on shard 0
        a0.add_tensor("blk.0.attn_norm.weight", {256}, sq4::kF32, 4096);             // non-expert ignored
        a1.add_str("general.architecture", "qwen4exp");
        a1.add_u32("split.count", 2); a1.add_u32("split.no", 1);
        a1.add_tensor("blk.1.ffn_up_exps.weight", {1ULL << 29}, sq4::kF32);     // 2 GiB expert on shard 1
        a1.add_tensor("blk.1.ffn_norm.weight", {256}, sq4::kF32, 8192);              // non-expert ignored
        for (int l = 2; l < 41; ++l) a1.add_tensor("blk." + std::to_string(l) + ".attn_norm.weight", {32}, sq4::kF32, 128);
        a0.write(pA0); a1.write(pA1);

        sq4::GgufWriter b0, b1;
        sq4::add_qwen4_meta(b0, -1, 248320, 222);
        b0.add_u32("split.count", 2); b0.add_u32("split.no", 0);
        b0.add_tensor("blk.0.ffn_down_exps.weight", {1ULL << 27}, sq4::kF32);   // 0.5 GiB
        b1.add_str("general.architecture", "qwen4exp");
        b1.add_u32("split.count", 2); b1.add_u32("split.no", 1);
        b1.add_tensor("blk.2.ffn_gate_exps.weight", {1ULL << 27}, sq4::kF32);   // 0.5 GiB
        for (int l = 1; l < 41; ++l) if (l != 2) b1.add_tensor("blk." + std::to_string(l) + ".attn_norm.weight", {32}, sq4::kF32, 128);
        b0.write(pB0); b1.write(pB1);

        sq4::GgufWriter ba;
        ba.add_str("general.architecture", "llama");
        ba.write(pBadArch);

        sq4::GgufWriter wa;
        sq4::add_qwen4_meta(wa, -1, sq4::sq4_z::kQwen4Vocab, 2, true, -1, "llama");
        wa.add_tensor("blk.0.ffn_gate_exps.weight", {1024}, sq4::kF32, 1ULL << 20);
        wa.write(pWrongArch);

        sq4::GgufWriter bh;
        sq4::add_qwen4_meta(bh, 4096, sq4::sq4_z::kQwen4Vocab, 2); // wrong hidden_size != compiled 2048
        bh.add_tensor("blk.0.ffn_gate_exps.weight", {1024}, sq4::kF32, 1ULL << 20);
        bh.write(pBadHid);

        sq4::GgufWriter bt;
        sq4::add_qwen4_meta(bt, -1, sq4::sq4_z::kQwen4Vocab, 2); // valid vocab so check_sizes passes and in_bounds decides
        bt.add_tensor("blk.0.ffn_gate_exps.weight", {1024}, sq4::kF32, 1ULL << 28);
        bt.write(pTrunc, true);

        sq4::GgufWriter nv;
        sq4::add_qwen4_meta(nv, -1, sq4::sq4_z::kQwen4Vocab, 2, false); // omits vocab_size
        nv.add_tensor("blk.0.ffn_gate_exps.weight", {1024}, sq4::kF32, 1ULL << 20);
        nv.write(pNoVocab);

        sq4::GgufWriter br;
        sq4::add_qwen4_meta(br, -1, sq4::sq4_z::kQwen4Vocab, 2, true, 63); // odd rope_dim invalid in trunk_dims_from_facts
        br.add_tensor("blk.0.ffn_gate_exps.weight", {1024}, sq4::kF32, 1ULL << 20);
        br.write(pBadRope);

        sq4::GgufWriter ne;
        sq4::add_qwen4_meta(ne, -1, sq4::sq4_z::kQwen4Vocab, 2);
        ne.add_tensor("blk.0.attn_norm.weight", {256}, sq4::kF32, 4096); // 0 routed experts
        ne.write(pNoExp);

        FILE* f = std::fopen(pTxt.c_str(), "wb"); std::fputs("NOTGGUF0123456789", f); std::fclose(f);
    }

    // ---- LOADER-CLOSE ----
    {
        Case c("LOADER-CLOSE");
        qwen4::Qwen4Loader loader;
        std::string why;
        CHECK(loader.open({pA0, pA1}, &why));
        CHECK(loader.dir().size() == 43);
        CHECK(call_loader_close(loader, 0));
        CHECK(loader.dir().size() == 0);
        CHECK(loader.n_layers() == 0);
        CHECK(loader.open({pB0, pB1}, &why));
        CHECK(loader.dir().size() == 41);
        CHECK(loader.dir().find("blk.0.attn_norm.weight") == nullptr);
        CHECK(loader.dir().find("blk.1.ffn_up_exps.weight") == nullptr);
        CHECK(loader.dir().find("blk.2.ffn_gate_exps.weight") != nullptr);
        // open(A) directly after open(B) without manual close() must also swap cleanly
        CHECK(loader.open({pA0, pA1}, &why));
        CHECK(loader.dir().size() == 43);
        // Failed open clears old state cleanly
        CHECK(!loader.open({pBadArch}, &why));
        CHECK(loader.dir().size() == 0);
    }

    // ---- PROBE-MULTI & PROBE-REFUSE ----
    {
        Case c1("PROBE-MULTI");
        RecDev dev;
        qwen4::CardOps ops(&dev, empty_rows_fn());
        qwen4::Family fam(&ops);
        qwen4::card_family_bind(fam, ops);
        strata_family* fp = fam.port();
        CHECK(fp->probe_file != nullptr);
        if (fp->probe_file != nullptr) {
            const char* sA[2] = {pA0.c_str(), pA1.c_str()};
            strata_one_facts fa; std::memset(&fa, 0, sizeof fa);
            char why[256] = {};
            int rc = fp->probe_file(fp, sA, 2, &fa, why, sizeof why);
            CHECK(rc == 0);
            const char* arch = strata_one_get_any(&fa, "m.arch");
            const char* voc = strata_one_get_any(&fa, "m.vocab_size");
            const char* eos = strata_one_get_any(&fa, "m.eos_token_id");
            const char* eb = strata_one_get_any(&fa, "m.expert_bytes");
            const char* egb = strata_one_get_any(&fa, "m.experts_gb");
            CHECK(arch != nullptr && std::string(arch) == "qwen4exp");
            CHECK(voc != nullptr && std::string(voc) == "248320");
            CHECK(eos != nullptr && std::string(eos) == "111");
            CHECK(eb != nullptr && std::stoull(eb) == (3ULL << 30));
            CHECK(egb != nullptr && std::fabs(std::strtod(egb, nullptr) - 3.0) < 1e-4);
            strata_one_facts_free(&fa);

            const char* sB[2] = {pB0.c_str(), pB1.c_str()};
            std::memset(&fa, 0, sizeof fa);
            rc = fp->probe_file(fp, sB, 2, &fa, why, sizeof why);
            CHECK(rc == 0);
            eb = strata_one_get_any(&fa, "m.expert_bytes");
            egb = strata_one_get_any(&fa, "m.experts_gb");
            CHECK(eb != nullptr && std::stoull(eb) == (1ULL << 30));
            CHECK(egb != nullptr && std::fabs(std::strtod(egb, nullptr) - 1.0) < 1e-4);
            const char* eosB = strata_one_get_any(&fa, "m.eos_token_id");
            CHECK(eosB != nullptr && std::string(eosB) == "222");
            strata_one_facts_free(&fa);
        }
        CHECK(dev.open_w == 0 && dev.close_n == 0);
    }
    {
        Case c2("PROBE-REFUSE");
        RecDev dev;
        qwen4::CardOps ops(&dev, empty_rows_fn());
        qwen4::Family fam(&ops);
        qwen4::card_family_bind(fam, ops);
        strata_family* fp = fam.port();
        CHECK(fp->probe_file != nullptr);
        if (fp->probe_file != nullptr) {
            char why[256] = {};
            strata_one_facts fa; std::memset(&fa, 0, sizeof fa);
            CHECK(fp->probe_file(fp, nullptr, 0, &fa, why, sizeof why) == -1); CHECK(why[0] != '\0');
            const char* sMissing[1] = {"/nonexistent/path/shard0.gguf"};
            why[0] = '\0'; CHECK(fp->probe_file(fp, sMissing, 1, &fa, why, sizeof why) == -1); CHECK(why[0] != '\0');
            const char* sTxt[1] = {pTxt.c_str()};
            why[0] = '\0'; CHECK(fp->probe_file(fp, sTxt, 1, &fa, why, sizeof why) == -1); CHECK(why[0] != '\0');
            const char* sArch[1] = {pBadArch.c_str()};
            why[0] = '\0'; CHECK(fp->probe_file(fp, sArch, 1, &fa, why, sizeof why) == -1); CHECK(why[0] != '\0');
            const char* sWrong[1] = {pWrongArch.c_str()};
            why[0] = '\0'; CHECK(fp->probe_file(fp, sWrong, 1, &fa, why, sizeof why) == -1);
            CHECK(std::string(why).find("qwen4exp") != std::string::npos);
            const char* sHid[1] = {pBadHid.c_str()};
            why[0] = '\0'; CHECK(fp->probe_file(fp, sHid, 1, &fa, why, sizeof why) == -1);
            CHECK(std::string(why).find("m.hidden_size") != std::string::npos);
            const char* sTr[1] = {pTrunc.c_str()};
            why[0] = '\0'; CHECK(fp->probe_file(fp, sTr, 1, &fa, why, sizeof why) == -1);
            CHECK(std::string(why).find("bounds") != std::string::npos);
            const char* sNv[1] = {pNoVocab.c_str()};
            why[0] = '\0'; CHECK(fp->probe_file(fp, sNv, 1, &fa, why, sizeof why) == -1);
            CHECK(std::string(why).find("vocab_size") != std::string::npos);
            const char* sBr[1] = {pBadRope.c_str()};
            why[0] = '\0'; CHECK(fp->probe_file(fp, sBr, 1, &fa, why, sizeof why) == -1);
            CHECK(std::string(why).find("rope.dim") != std::string::npos);
            const char* sNe[1] = {pNoExp.c_str()};
            why[0] = '\0'; CHECK(fp->probe_file(fp, sNe, 1, &fa, why, sizeof why) == -1); CHECK(why[0] != '\0');
            strata_one_facts_free(&fa);
        }
        CHECK(dev.open_w == 0);
    }

    // ---- EXP-RESET ----
    {
        Case c("EXP-RESET");
        qwen4::ExpCfg cfg;
        cfg.n_layers = 2; cfg.n_routed = 4; cfg.n_used = 2; cfg.hidden = 64; cfg.ff = 32;
        qwen4::ExpertW ew[2];
        for (int i = 0; i < 2; ++i) { ew[i].n_routed = 4; ew[i].gu_type = 0; ew[i].d_type = 0; ew[i].gate_b = 128; ew[i].up_b = 128; ew[i].down_b = 128; }
        std::vector<const qwen4::ExpertW*> ls = {&ew[0], &ew[1]};
        struct MockBe : qwen4::MoeBackend {
            bool fetch_routes(const int32_t*, int, std::vector<int32_t>*, std::string*) override { return true; }
            bool alloc_dev(int64_t, uint64_t* base, std::string*) override { *base = 0x1000; return true; }
            bool put_dev(uint64_t, const void*, int64_t, std::string*) override { return true; }
            bool alloc_stage(int, int64_t, uint64_t* base, std::string*) override { *base = 0x2000; return true; }
            bool stage_put(uint64_t, const void*, int64_t, std::string*) override { return true; }
            bool run_dev(int, const std::vector<qwen4::DevGroup>&, const float*, int, float*, std::string*) override { return true; }
            bool run_lane(const qwen4::LaneBatch&, const float*, int, float*, std::string*) override { return true; }
        } be;
        qwen4::ExpertSet set;
        std::string w;
        int nr = -1;
        CHECK(set.init(cfg, ls, 0, nullptr, &be, &w));
        CHECK(set.rows(&nr) != nullptr && nr == 8);
        const int keys[2] = {0, 1};
        const uint64_t offs[2] = {0, 512};
        set.restore(reinterpret_cast<void*>(0x1000), keys, offs, 2);
        CHECK(set.on_card() == 2 && set.addr(0) == 0x1000 && set.addr(1) == 0x1200);
        CHECK(!set.reload(nullptr, 0, 0, 0) && !set.last_error().empty());
        CHECK(call_exp_reset(set, 0));
        nr = -1;
        CHECK(set.rows(&nr) == nullptr && nr == 0);
        CHECK(set.on_card() == 0);
        CHECK(set.addr(0) == 0 && set.addr(1) == 0);
        CHECK(set.last_error().empty());
        set.sync();
        CHECK(!set.last_error().empty());
        CHECK(set.init(cfg, ls, 0, nullptr, &be, &w));
        CHECK(set.rows(&nr) != nullptr && nr == 8);
    }

    // ---- FAM-REBIND ----
    {
        Case c("FAM-REBIND");
        g_kv_open_n = 0; g_kv_close_n = 0;
        RecDev dev;
        qwen4::CardOps ops(&dev, empty_rows_fn());
        qwen4::Family fam(&ops);
        qwen4::card_family_bind(fam, ops);
        strata_family* fp = fam.port();
        fp->max_slots = 2; fp->max_ctx = 64;

        strata::one::SessionMem::Cfg mc;
        mc.align = 16; mc.pos_b[0] = 4096; mc.max_slots = 2; mc.room_b = 1LL << 28;
        strata::one::SessionMem mem;
        std::string mw;
        CHECK(mem.init(mc, &mw));
        fp->kv_table = &mem;
        fp->kv_base = reinterpret_cast<void*>(0x1000);
        fp->expert_base = reinterpret_cast<void*>(0x2000);

        strata_one_facts fa; fill_min_facts(&fa, 248320, 2);
        char why[256] = {};
        int nr_spec = 0;
        CHECK(fp->accepts(fp, &fa, why, sizeof why) == 0);
        CHECK(fp->spec(fp, &nr_spec) != nullptr && nr_spec > 0);
        strata_reader rd{}; rd.container = "gguf";
        CHECK(fp->open(fp, &rd, why, sizeof why) == 0);
        CHECK(call_is_open(ops, 0) == 1);
        CHECK(mem.open_slot(0, 64, &mw));
        CHECK(mem.ensure(0, 1, &mw));
        CHECK(fp->slot_open(fp, 0) == 0);
        CHECK(dev.open_w == 1 && g_kv_open_n == 1 && dev.clear_n == 1);
        const strata_fam_row row{0, 0, 5, STRATA_FAM_WANT_TOKEN, 0, 0, 0};
        const strata_fam_batch bat{1, &row, 1, nullptr, 0};
        strata_fam_out out{};
        CHECK(fp->step(fp, &bat, &out) == 0);
        CHECK(dev.step_n == 1);
        fp->slot_reset(fp, 0);
        mem.close_slot(0);
        fp->close(fp);
        CHECK(dev.close_n == 1 && g_kv_close_n == 2); // bind_kv closes before opening, then Family::close closes again
        CHECK(call_is_open(ops, 0) == 0);

        // Second model on the EXACT SAME SessionMem* pointer: bound_kv_ and open_slots_ must have cleared in cb_close!
        CHECK(fp->accepts(fp, &fa, why, sizeof why) == 0);
        CHECK(fp->spec(fp, &nr_spec) != nullptr && nr_spec > 0);
        CHECK(fp->open(fp, &rd, why, sizeof why) == 0);
        CHECK(mem.open_slot(0, 64, &mw));
        CHECK(mem.ensure(0, 1, &mw));
        CHECK(fp->step(fp, &bat, &out) != 0); // slot 0 is not open yet in Family::open_slots_ after close() + 2nd open()
        CHECK(fp->slot_open(fp, 0) == 0);
        CHECK(dev.open_w == 2);
        CHECK(g_kv_open_n == 2);
        fp->slot_reset(fp, 0);
        mem.close_slot(0);
        fp->close(fp);
        strata_one_facts_free(&fa);
    }

    // ---- STALE-AFTER-CLOSE ----
    {
        Case c("STALE-AFTER-CLOSE");
        RecDev dev;
        qwen4::CardOps ops(&dev, empty_rows_fn());
        qwen4::Family fam(&ops);
        qwen4::card_family_bind(fam, ops);
        strata_family* fp = fam.port();
        fp->max_slots = 2; fp->max_ctx = 64;
        fp->expert_base = reinterpret_cast<void*>(0x2000);
        strata_one_facts fa; fill_min_facts(&fa, 248320, 2);
        char why[256] = {};
        int nr = 0;
        CHECK(fp->accepts(fp, &fa, why, sizeof why) == 0);
        CHECK(fp->spec(fp, &nr) != nullptr && nr > 0);
        strata_reader rd{}; rd.container = "gguf";
        CHECK(fp->open(fp, &rd, why, sizeof why) == 0);
        fp->close(fp);
        CHECK(!fam.accepted());
        CHECK(fam.dims().hidden == 0);
        CHECK(ops.idx_block() == 0);
        CHECK(ops.dims().hidden == 0);
        why[0] = '\0';
        CHECK(fp->open(fp, &rd, why, sizeof why) != 0);
        CHECK(std::string(why).find("accepts") != std::string::npos);
        CHECK(fp->spec(fp, &nr) == nullptr);
        CHECK(fp->kv_pos_bytes(fp, 0, why, sizeof why) < 0);
        CHECK(fp->accepts(fp, &fa, why, sizeof why) == 0);
        why[0] = '\0';
        CHECK(fp->open(fp, &rd, why, sizeof why) != 0); // open after accepts without spec must be refused
        CHECK(std::string(why).find("spec") != std::string::npos);
        CHECK(fp->spec(fp, &nr) != nullptr && nr > 0);
        CHECK(fp->open(fp, &rd, why, sizeof why) == 0);
        fp->close(fp);
        strata_one_facts_free(&fa);
    }

    // ---- FAIL-OPEN-CLEAN ----
    {
        Case c("FAIL-OPEN-CLEAN");
        const std::string store_file = dir + "/store_backing.bin";
        {
            int sfd = ::open(store_file.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
            CHECK(sfd >= 0);
            if (sfd >= 0) { CHECK(::ftruncate(sfd, 65536) == 0); ::close(sfd); }
        }
        RecDev dev;
        dev.files = {store_file};
        qwen4::CardOps ops(&dev, empty_rows_fn());
        qwen4::Family fam(&ops);
        qwen4::card_family_bind(fam, ops);
        strata_family* fp = fam.port();
        fp->max_slots = 2; fp->max_ctx = 64;
        fp->expert_base = reinterpret_cast<void*>(0x2000);
        strata_one_facts fa; fill_min_facts(&fa, 248320, 2);
        char why[256] = {};
        CHECK(fp->accepts(fp, &fa, why, sizeof why) == 0);
        int nr_spec2 = 0;
        CHECK(fp->spec(fp, &nr_spec2) != nullptr && nr_spec2 > 0);
        strata_reader rd{}; rd.container = "gguf";
        const int fds0 = count_open_fds();
        dev.fail_open_trunk = true;
        CHECK(fp->open(fp, &rd, why, sizeof why) != 0);
        CHECK(dev.close_n == 1);
        CHECK(call_is_open(ops, 0) == 0);
        CHECK(ops.file_store().get() == nullptr);
        int nr_after = -1;
        CHECK(ops.expert_set().rows(&nr_after) == nullptr && nr_after == 0);
        CHECK(count_open_fds() == fds0);
        CHECK(ops.exp_cfg().n_layers == 0);
        CHECK(ops.dims().hidden == 0);
        // open_weights failure must also call fail_open() -> dev_->close()
        dev.fail_open_trunk = false;
        dev.fail_open_weights = true;
        CHECK(fp->open(fp, &rd, why, sizeof why) != 0);
        CHECK(dev.close_n == 2);
        CHECK(call_is_open(ops, 0) == 0);
        dev.fail_open_weights = false;
        CHECK(fp->open(fp, &rd, why, sizeof why) == 0);
        CHECK(call_is_open(ops, 0) == 1);
        fp->close(fp);
        CHECK(ops.file_store().get() == nullptr);
        CHECK(count_open_fds() == fds0);
        strata_one_facts_free(&fa);
    }

    std::printf("PARTS_FAIL=%d\n", g_fail);
    return g_fail ? 1 : 0;
}
CPP

# ---- Shared kernel + VMM stubs for linking real qwen4_family_step.cu on host ----
python3 - "$T/cu_stubs.cpp" <<'PY'
import sys
outp = sys.argv[1]
stubs = '''#define QWEN4_TRUNK_DEVICE
#define QWEN4_MTP_DEVICE
#include "qwen4_family_step.hpp"
#include "qwen4_mtp.cuh"
#include "qwen4_trunk_ops.hpp"
#include "qwen4_family_mem.hpp"
#include "strata/core/vmm.hpp"
#include <cstdlib>
#include <cstring>

namespace sq4_cuda {
int g_live_allocs = 0;
int g_live_streams = 0;
int g_live_hb = 0;
int g_live_ple = 0;
bool g_fail_ops_init = false;
bool g_fail_be_init = false;
}

namespace strata {
namespace kernels {
int gdn_compiled_state_size() { return 128; }
int gdn_compiled_conv_kernel() { return 4; }
bool native_router_topk_supported(int, int) { return true; }
bool embed_type_supported(int) noexcept { return true; }
size_t iq_row_bytes(int, int64_t n) noexcept { return (size_t) n * 2U; }
void iq_embed_rows(int, const void*, size_t, const int32_t*, int64_t, int64_t, float*, void*) {}
uint64_t qsa_decode_attn_scratch_floats(int64_t, const QsaShapes&) { return 64; }
const RopeScaling& rope_scaling() { static RopeScaling r; return r; }
void rope_scaling_set(const RopeScaling&) {}
void broadcast_streams(const float*, float*, int64_t, int, int, void*) {}
void logits_nonfinite_rows(const float*, int, int, uint32_t*, void*) {}
static uint32_t stub_ple_rb(int hd) { return (uint32_t) hd * 2U; }
static void stub_ple_dq(const uint8_t*, float, float*) {}
static void stub_ple_dq_hd(const uint8_t*, float, float*, int) {}
static const PleFormatInfo& stub_ple_fmt() {
    static const PleFormatInfo f{PleFormat::BF16, "BF16", "BF16", 320, false, stub_ple_dq, stub_ple_rb, stub_ple_dq_hd};
    return f;
}
const PleFormatInfo& ple_format_info(PleFormat) { return stub_ple_fmt(); }
const PleFormatInfo* ple_format_for_type(const char*) { return &stub_ple_fmt(); }
bool ple_consts_make(const PleConsts& c, const std::vector<uint64_t>&, const std::vector<uint64_t>&, const std::vector<uint64_t>&, PleConsts& o, std::string&) { o = c; return true; }
bool ple_geometry_valid(const PleConsts&, int64_t, std::string&) { return true; }
PleTable::PleTable() { ++sq4_cuda::g_live_ple; }
PleTable::~PleTable() { --sq4_cuda::g_live_ple; }
bool PleTable::open(const std::string&, std::string&, const PleIoOptions&) { return true; }
namespace cpu { int iq256_gather_setting() { return 0; } bool cpu_gather_fast_here() { return false; } }
}
}

namespace qwen4 {
bool trunk_ops_type_ok(int) { return true; }
void kv_card_set_stream(const KvCard*, void*) {}
bool trunk_state_alloc(const TrunkDims&, TrunkBuffers* out, std::string*) { *out = TrunkBuffers(); return true; }
void trunk_state_free(TrunkBuffers* out) { *out = TrunkBuffers(); }

bool mtp_state_alloc(const TrunkDims&, int, int, int, MtpDevice* out, std::string*) { *out = MtpDevice(); return true; }
void mtp_state_free(MtpDevice* m) { if (m) *m = MtpDevice(); }

HeadBuffers head_logits_init(const TrunkDims& d, const void*, long, std::FILE*, std::string*) {
    HeadBuffers h;
    h.weights = std::calloc(1, 64);
    h.logits = static_cast<float*>(std::calloc((size_t) (d.vocab > 0 ? d.vocab : 64) * (size_t) (d.m_forest_cap > 0 ? d.m_forest_cap : 16), sizeof(float)));
    if (h.weights != nullptr || h.logits != nullptr) ++sq4_cuda::g_live_hb;
    return h;
}
void head_logits_free(HeadBuffers* h) {
    if (h) {
        if (h->weights != nullptr || h->logits != nullptr) --sq4_cuda::g_live_hb;
        std::free(h->weights); std::free(h->logits); *h = HeadBuffers();
    }
}
void argmax_rows_f32(const float*, int, int, int*, void*) {}

CudaMtpPrims::~CudaMtpPrims() = default;
bool CudaMtpPrims::bind_slot(int, std::string*) { return true; }
bool CudaMtpPrims::embed(const int32_t*, int, float*, std::string*) { return true; }
void CudaMtpPrims::rms_norm_streams(const float*, const Wt&, float*, int, int, int) {}
void CudaMtpPrims::concat(const float*, const float*, float*, int, int, int) {}
void CudaMtpPrims::argmax(const float*, int, int, int32_t* out_host) { if (out_host) out_host[0] = 0; }

struct CudaMoeBackend::Impl {};
CudaMoeBackend::CudaMoeBackend(const TrunkDims&, const std::vector<const ExpertW*>&, void*, bool) {}
CudaMoeBackend::~CudaMoeBackend() = default;
bool CudaMoeBackend::init(std::string* why) {
    if (sq4_cuda::g_fail_be_init) { if (why) *why = "injected be->init failure"; return false; }
    return true;
}
bool CudaMoeBackend::fetch_routes(const int32_t*, int n, std::vector<int32_t>* out, std::string*) {
    if (out) out->assign((size_t) (n > 0 ? n : 0), 0);
    return true;
}
bool CudaMoeBackend::alloc_dev(int64_t, uint64_t* base, std::string*) { *base = 0x1000; return true; }
bool CudaMoeBackend::put_dev(uint64_t, const void*, int64_t, std::string*) { return true; }
bool CudaMoeBackend::sync(std::string*) { return true; }
bool CudaMoeBackend::alloc_stage(int, int64_t, uint64_t* base, std::string*) { *base = 0x2000; return true; }
bool CudaMoeBackend::stage_put(uint64_t, const void*, int64_t, std::string*) { return true; }
bool CudaMoeBackend::run_dev(int, const std::vector<DevGroup>&, const float*, int, float*, std::string*) { return true; }
bool CudaMoeBackend::run_lane(const LaneBatch&, const float*, int, float*, std::string*) { return true; }
long long CudaMoeBackend::take_calls() { return 0; }
int CudaMoeBackend::dev_route_max_entries() const { return 0; }
bool CudaMoeBackend::run_dev_resident(int, const float*, int, const int32_t*, uint64_t, int64_t, float*, std::string*) { return true; }

struct CudaTrunkOps::Impl {};
CudaTrunkOps::CudaTrunkOps(const OpsInit&) {}
CudaTrunkOps::~CudaTrunkOps() = default;
bool CudaTrunkOps::init(std::string* why) {
    if (sq4_cuda::g_fail_ops_init) { if (why) *why = "injected ops->init failure"; return false; }
    return true;
}
void CudaTrunkOps::begin_step(int, int32_t, int64_t) {}
void CudaTrunkOps::begin_batch(int, const BatchSeg*, int) {}
void CudaTrunkOps::stage_tag(int) {}
bool CudaTrunkOps::can_batch_slots() const { return false; }
void CudaTrunkOps::bind_batch_seg(int) {}
bool CudaTrunkOps::qsa_attention_slots(int, const QsaIo&, const BatchSeg*, int) { return false; }
bool CudaTrunkOps::gdn_step_slots(int, const GdnIo&, const BatchSeg*, int) { return false; }
void CudaTrunkOps::matmul(const Wt&, const float*, float*, int) {}
void CudaTrunkOps::copy_rows(float*, int64_t, const float*, int64_t, int, int) {}
void CudaTrunkOps::norm_rope(const float*, int, const Wt&, float*, int, int, int) {}
void CudaTrunkOps::gate_mul(float*, int64_t, const float*, int64_t, int, int) {}
void CudaTrunkOps::hc_read(const HcArgs&) {}
void CudaTrunkOps::hc_write(float*, const float*, const float*, int, int, int) {}
void CudaTrunkOps::kv_append(int, const float*, const float*, int, int32_t) {}
void CudaTrunkOps::qsa_attention(int, const QsaIo&) {}
void CudaTrunkOps::gdn_step(int, const GdnIo&) {}
void CudaTrunkOps::router_topk(const float*, int32_t*, float*, int) {}
void CudaTrunkOps::swiglu(const float*, const float*, float*, int64_t) {}
void CudaTrunkOps::row_sigmoid_scale(float*, int, const float*, int) {}
void CudaTrunkOps::moe_combine(const float*, const float*, const float*, float*, int) {}
void CudaTrunkOps::ple_gather(const int32_t*, const int32_t*, int, int, float*) {}
void CudaTrunkOps::ple_postops(int, const PleIo&) {}
void CudaTrunkOps::window_commit(int) {}
void CudaTrunkOps::set_window_verify(bool) {}
void CudaTrunkOps::set_graph_scope(bool) {}
bool CudaTrunkOps::bind_slot_state(const std::vector<QsaLayerState>&, const std::vector<GdnLayerState>&, const std::vector<PleLayerState>&, std::string*) { return true; }
long long CudaTrunkOps::take_calls() { return 0; }

bool KvCard::open(const KvCardCfg&, std::string*) { return true; }
void KvCard::close() {}
bool KvCard::sync_slot(int, const std::vector<int>&, std::string*) { return true; }
void KvCard::reset_slot(int) {}
const std::vector<QsaLayerState>& KvCard::slot_state(int) const { static const std::vector<QsaLayerState> v; return v; }
bool KvCard::save_slot(int, int64_t, uint8_t*, size_t, size_t*, std::string*) const { return false; }
void kv_card_set_io_stream(const KvCard*, void*) {}   // CFIX rank 4: the new symbol of qwen4_family_mem.cu adds no link fault
bool KvCard::restore_slot(int, int64_t, const uint8_t*, size_t, std::string*) { return false; }
}
namespace strata::core {
bool vmm_available() { return true; }
uint64_t vmm_granularity() { return 2097152; }
VmmChunk vmm_chunk_new() { static unsigned long long c = 1; return (VmmChunk) (c++); }
void vmm_chunk_free(VmmChunk) {}
bool vmm_copy_d2d(void*, const void*, uint64_t) { return false; }
bool VmmRange::reserve(uint64_t bytes) {
    base_ = 0x10000000ULL;
    h_.assign((size_t) ((bytes + 2097151ULL) / 2097152ULL), 0);
    return true;
}
void VmmRange::release() { base_ = 0; h_.clear(); }
VmmChunk VmmRange::unmap(int64_t i) {
    if (i < 0 || (size_t) i >= h_.size()) return 0;
    VmmChunk o = h_[(size_t) i]; h_[(size_t) i] = 0; return o;
}
bool VmmRange::map_one(int64_t i, VmmChunk h) {
    if (i < 0 || (size_t) i >= h_.size()) return false;
    h_[(size_t) i] = h; return true;
}
bool VmmRange::commit_run(int64_t, int64_t) { return true; }
}
'''
with open(outp, "w") as f:
    f.write(stubs)
PY

# ---- Program 2: real qwen4_family_step.cu tests (DEVREAD-GUARD, READER-CLOSE, CU-PROBE-WIRE, DEV-RESWAP) ----
cat > "$T/sq4_cu.cpp" <<'CPP'
#include "qwen4_loader.hpp"
#include "q4_test_gguf.hpp"
#include "one_facts.hpp"
#include "one_session_mem.hpp"
#include "core/one_admit.hpp"
#include "cuda_runtime.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

strata_family* strata_one_family(void);
int strata_one_open_reader(const std::vector<std::string>& shards, strata_reader* out, std::string* why);
bool strata_one_dev_read(one_admit::AdmitIn* in, int64_t* pool_room_b, std::string* why);

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

static bool run_devread_forked(int64_t* out_room, int64_t* out_free, int* out_sig) {
    int pfd[2];
    if (pipe(pfd) != 0) return false;
    pid_t pid = fork();
    if (pid == 0) {
        close(pfd[0]);
        one_admit::AdmitIn in;
        int64_t room = -1;
        std::string w;
        bool ok = strata_one_dev_read(&in, &room, &w);
        int64_t res[3] = {ok ? 1 : 0, room, in.free_b};
        ssize_t unused = write(pfd[1], res, sizeof res);
        (void) unused;
        close(pfd[1]);
        _exit(0);
    }
    close(pfd[1]);
    int st = 0;
    waitpid(pid, &st, 0);
    int64_t res[3] = {0, -1, -1};
    ssize_t n = read(pfd[0], res, sizeof res);
    close(pfd[0]);
    if (WIFSIGNALED(st)) { *out_sig = WTERMSIG(st); return false; }
    *out_sig = 0;
    if (n != (ssize_t) sizeof res) return false;
    *out_room = res[1]; *out_free = res[2];
    return res[0] == 1 && WIFEXITED(st) && WEXITSTATUS(st) == 0;
}

static void fill_facts(strata_one_facts* f, int vocab = sq4::sq4_z::kQwen4Vocab, int eos = 2) {
    namespace Z = qwen4_one_sizes;
    std::memset(f, 0, sizeof(*f));
    for (int i = 0; i < Z::kGuardCount; ++i) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.9g", Z::kQwen4SizesGuard[i].compiled);
        strata_one_set(f, Z::kQwen4SizesGuard[i].key, buf);
    }
    strata_one_set(f, "m.indexer.block", "16");
    strata_one_set(f, "m.reserve.m_forest_cap", "16");
    strata_one_set(f, "m.ple.layers", "1");
    strata_one_set(f, "m.ple.head_offsets", "0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60");
    strata_one_set(f, "m.ple.head_vocab_sizes", "4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4");
    strata_one_set(f, "m.ple.layer_multipliers", "1,2,3");
    strata_one_set(f, "m.vocab_size", std::to_string(vocab).c_str());
    strata_one_set(f, "m.eos_token_id", std::to_string(eos).c_str());
    strata_one_set(f, "m.rope.dim", std::to_string(sq4::sq4_z::kQwen4RopeDim).c_str());
    strata_one_set(f, "m.rope.freq_base", "1000000");
    strata_one_set(f, "m.rms_eps", "1e-6");
    strata_one_set(f, "m.ple.eos_token_id", std::to_string(eos).c_str());
    strata_one_set(f, "m.ple.image_token_id", "3");
    strata_one_set(f, "m.hc.count", std::to_string(sq4::sq4_z::kQwen4HcCount).c_str());
    strata_one_set(f, "m.rope.sections", "11,11,10,0");
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    setenv("STRATA_ONE_UQK", "1", 1);
    const std::string dir = argc > 1 ? argv[1] : "/tmp";
    const std::string A0 = dir + "/fullA0.gguf", A1 = dir + "/fullA1.gguf";
    const std::string B0 = dir + "/fullB0.gguf", B1 = dir + "/fullB1.gguf";
    if (!sq4::write_full_2shard_model(A0, A1, sq4::kIQ3_XXS, sq4::sq4_z::kQwen4Vocab, 2) ||
        !sq4::write_full_2shard_model(B0, B1, sq4::kIQ2_S, sq4::sq4_z::kQwen4Vocab, 5)) {
        std::printf("CASE SETUP FAIL\n"); return 1;
    }

    // Install data env vars for CardOps rows lookup if needed
    strata_family* fam = strata_one_family();
    fam->max_slots = 2; fam->max_ctx = 64;
    strata::one::SessionMem mem;
    strata::one::SessionMem::Cfg mc;
    mc.align = 16; mc.pos_b[0] = 4096; mc.max_slots = 2; mc.room_b = 1LL << 28;
    std::string mw;
    mem.init(mc, &mw);
    fam->kv_table = &mem;
    fam->kv_base = reinterpret_cast<void*>(0x2000);
    fam->expert_base = reinterpret_cast<void*>(0x3000);

    // ---- DEVREAD-GUARD (before open) ----
    int b0 = g_fail;
    strata_one_facts fa; fill_facts(&fa, sq4::sq4_z::kQwen4Vocab, 2);
    char why[256] = {};
    CHECK(fam->accepts(fam, &fa, why, sizeof why) == 0);
    int nr_cu = 0;
    CHECK(fam->spec(fam, &nr_cu) != nullptr && nr_cu > 0);
    {
        int64_t room = 0, freeb = 0; int sig = 0;
        bool ok = run_devread_forked(&room, &freeb, &sig);
        if (sig == SIGFPE) { std::printf("  FAIL: SIGFPE in strata_one_dev_read before open (idx_block==0 division)\n"); ++g_fail; }
        CHECK(ok && room == freeb);
    }

    // ---- READER-CLOSE + CU-PROBE-WIRE + DEVREAD-GUARD (open & after close) + DEV-RESWAP ----
    strata_reader rd{};
    std::string rw;
    CHECK(strata_one_open_reader({A0, A1}, &rd, &rw) == 0);
    // rd.self points to qwen4::the_loader()
    const qwen4::Qwen4Loader* ldr = static_cast<const qwen4::Qwen4Loader*>(rd.self);
    CHECK(ldr != nullptr && ldr->dir().file_count() == 2);

    if (fam->open(fam, &rd, why, sizeof why) != 0) {
        std::printf("  FAIL fam->open(A): %s\n", why); ++g_fail;
    } else {
        int64_t room = 0, freeb = 0; int sig = 0;
        CHECK(run_devread_forked(&room, &freeb, &sig));
        CHECK(room < freeb); // open: later > 0
        CHECK(fam->slot_open(fam, 0) == 0);
        fam->slot_reset(fam, 0);
        fam->close(fam);
    }
    if (rd.close) rd.close(&rd);
    int rc_close_fail = g_fail - b0;
    // Check reader closed the loader (on base, rd.close is empty -> ldr still holds A0/A1 tensors!)
    const bool closed_ldr = (ldr != nullptr && ldr->dir().size() == 0 && ldr->dir().file_count() == 0);
    CHECK(closed_ldr);
    std::printf("CASE READER-CLOSE %s\n", closed_ldr ? "PASS" : "FAIL");

    // DEVREAD-GUARD after close
    {
        int64_t room = 0, freeb = 0; int sig = 0;
        bool ok = run_devread_forked(&room, &freeb, &sig);
        if (sig == SIGFPE) { std::printf("  FAIL: SIGFPE in strata_one_dev_read after close\n"); ++g_fail; }
        CHECK(ok && room == freeb);
    }
    std::printf("CASE DEVREAD-GUARD %s\n", (g_fail == b0 + (closed_ldr ? 0 : 1)) && rc_close_fail == 0 ? "PASS" : "FAIL");

    // CU-PROBE-WIRE
    int b_pr = g_fail;
    CHECK(fam->probe_file != nullptr);
    if (fam->probe_file != nullptr) {
        const char* sA[2] = {A0.c_str(), A1.c_str()};
        const char* sB[2] = {B0.c_str(), B1.c_str()};
        strata_one_facts pA{}, pB{};
        CHECK(fam->probe_file(fam, sA, 2, &pA, why, sizeof why) == 0);
        CHECK(fam->probe_file(fam, sB, 2, &pB, why, sizeof why) == 0);
        const double gA = std::strtod(strata_one_get_any(&pA, "m.experts_gb"), nullptr);
        const double gB = std::strtod(strata_one_get_any(&pB, "m.experts_gb"), nullptr);
        CHECK(gA > gB && gB > 0.5);
        strata_one_facts_free(&pA); strata_one_facts_free(&pB);
    }
    std::printf("CASE CU-PROBE-WIRE %s\n", g_fail == b_pr ? "PASS" : "FAIL");

    // DEV-RESWAP
    int b_sw = g_fail;
    strata_one_facts fb; fill_facts(&fb, sq4::sq4_z::kQwen4Vocab, 5);
    CHECK(fam->accepts(fam, &fb, why, sizeof why) == 0);
    nr_cu = 0;
    CHECK(fam->spec(fam, &nr_cu) != nullptr && nr_cu > 0);
    strata_reader rdB{};
    CHECK(strata_one_open_reader({B0, B1}, &rdB, &rw) == 0);
    CHECK(ldr->dir().file_count() == 2);
    if (fam->open(fam, &rdB, why, sizeof why) != 0) {
        std::printf("  FAIL fam->open(B): %s\n", why); ++g_fail;
    } else {
        CHECK(fam->slot_open(fam, 0) == 0);
        fam->slot_reset(fam, 0);
        fam->close(fam);
    }
    if (rdB.close) rdB.close(&rdB);
    CHECK(ldr != nullptr && ldr->dir().size() == 0);
    std::printf("CASE DEV-RESWAP %s\n", g_fail == b_sw ? "PASS" : "FAIL");

    // OPEN-WEIGHTS-FAIL: mid-open_weights failure must release all CardDev allocs, streams, HeadBuffers, and PleTable
    int b_ow = g_fail;
    CHECK(sq4_cuda::g_live_allocs == 0 && sq4_cuda::g_live_streams == 0 && sq4_cuda::g_live_hb == 0 && sq4_cuda::g_live_ple == 0);
    strata_reader rdOw{};
    CHECK(strata_one_open_reader({A0, A1}, &rdOw, &rw) == 0);
    CHECK(fam->accepts(fam, &fa, why, sizeof why) == 0);
    nr_cu = 0;
    CHECK(fam->spec(fam, &nr_cu) != nullptr && nr_cu > 0);
    sq4_cuda::g_fail_ops_init = true;
    why[0] = '\0';
    CHECK(fam->open(fam, &rdOw, why, sizeof why) != 0);
    CHECK(why[0] != '\0');
    CHECK(sq4_cuda::g_live_allocs == 0);
    CHECK(sq4_cuda::g_live_streams == 0);
    CHECK(sq4_cuda::g_live_hb == 0);
    CHECK(sq4_cuda::g_live_ple == 0);
    sq4_cuda::g_fail_ops_init = false;

    sq4_cuda::g_fail_be_init = true;
    why[0] = '\0';
    CHECK(fam->open(fam, &rdOw, why, sizeof why) != 0);
    CHECK(why[0] != '\0');
    CHECK(sq4_cuda::g_live_allocs == 0);
    CHECK(sq4_cuda::g_live_streams == 0);
    CHECK(sq4_cuda::g_live_hb == 0);
    CHECK(sq4_cuda::g_live_ple == 0);
    sq4_cuda::g_fail_be_init = false;

    // Clean recovery after open_weights failure
    CHECK(fam->open(fam, &rdOw, why, sizeof why) == 0);
    CHECK(sq4_cuda::g_live_allocs > 0 && sq4_cuda::g_live_streams == 1 && sq4_cuda::g_live_hb == 1 && sq4_cuda::g_live_ple == 1);
    CHECK(fam->slot_open(fam, 0) == 0);
    fam->close(fam);
    if (rdOw.close) rdOw.close(&rdOw);
    CHECK(sq4_cuda::g_live_allocs == 0 && sq4_cuda::g_live_streams == 0 && sq4_cuda::g_live_hb == 0 && sq4_cuda::g_live_ple == 0);
    strata_one_facts_free(&fa); strata_one_facts_free(&fb);
    std::printf("CASE OPEN-WEIGHTS-FAIL %s\n", g_fail == b_ow ? "PASS" : "FAIL");
    return g_fail ? 1 : 0;
}
CPP

# ---- Small GGUF generator for E2E sq4_main ----
cat > "$T/mk_e2e.cpp" <<'CPP'
#include "q4_test_gguf.hpp"
#include <cstdio>
#include <string>
int main(int argc, char** argv) {
    if (argc < 2) return 1;
    const std::string dir = argv[1];
    if (!sq4::write_full_2shard_model(dir + "/A0.gguf", dir + "/A1.gguf", sq4::kIQ3_XXS, sq4::sq4_z::kQwen4Vocab, 2)) return 1;
    if (!sq4::write_full_2shard_model(dir + "/B0.gguf", dir + "/B1.gguf", sq4::kIQ2_S, sq4::sq4_z::kQwen4Vocab, 5)) return 1;
    std::FILE* bad = std::fopen((dir + "/bad.gguf").c_str(), "wb");
    if (!bad) return 1;
    std::fputs("BAD", bad); std::fclose(bad);
    return 0;
}
CPP

build_obj() {
    nice -n 19 g++ -std=c++17 -O1 -Wall -Wextra -Werror -pthread "$@"
}

if ! build_obj "${INC[@]}" "$T/sq4_parts.cpp" -o "$T/sq4_parts" 2> "$T/parts.err"; then
    echo "CASE sq4_parts FAIL (does not build: $(grep -m1 'error:' "$T/parts.err" | cut -c1-180))"
    NFAIL=$((NFAIL + 1))
else
    mkdir -p "$T/d1"
    "$T/sq4_parts" "$T/d1" > "$T/parts.out" 2>&1
    rc=$?
    cat "$T/parts.out"
    if [ $rc -ne 0 ] || grep -q '^  FAIL\|^CASE .* FAIL' "$T/parts.out"; then NFAIL=$((NFAIL + 1)); fi
fi

# Compile cu.o, cu_stubs.o, and real iq_avx2.o once for sq4_cu and sq4_main
CU_BUILT=0
if build_obj "${CU_INC[@]}" -x c++ -c "$Q4/qwen4_family_step.cu" -o "$T/cu.o" 2> "$T/cu.err" &&
   build_obj "${CU_INC[@]}" -c "$T/cu_stubs.cpp" -o "$T/cu_stubs.o" 2>> "$T/cu.err" &&
   build_obj -mavx2 -mfma -mf16c -I "$E/include" -I "$E/src" -I "$E/third_party/strata-llama/ggml/src" -I "$E/third_party/strata-llama/ggml/include" \
       -c "$E/src/kernels/cpu/iq_avx2.cpp" -o "$T/iq_avx2.o" 2>> "$T/cu.err"; then
    CU_BUILT=1
else
    echo "CASE step_cu FAIL (does not build: $(grep -m1 'error:' "$T/cu.err" | cut -c1-180))"
    NFAIL=$((NFAIL + 1))
fi

if [ $CU_BUILT -eq 1 ]; then
    if build_obj "${CU_INC[@]}" "$T/sq4_cu.cpp" "$T/cu.o" "$T/cu_stubs.o" "$T/iq_avx2.o" -o "$T/sq4_cu" 2> "$T/sq4cu.err"; then
        mkdir -p "$T/d2"
        "$T/sq4_cu" "$T/d2" > "$T/sq4cu.out" 2>&1
        rc=$?
        cat "$T/sq4cu.out"
        if [ $rc -ne 0 ] || grep -q '^  FAIL\|^CASE .* FAIL' "$T/sq4cu.out"; then
            [ $rc -gt 128 ] && echo "CASE sq4_cu FAIL (signal $((rc - 128)))"
            NFAIL=$((NFAIL + 1))
        fi
    else
        echo "CASE sq4_cu FAIL (link error: $(grep -m1 -E 'error|undefined' "$T/sq4cu.err" | cut -c1-180))"
        NFAIL=$((NFAIL + 1))
    fi

    # Build real one_main + qwen4_family_step.cu binary for E2E-SWAP
    E2E_PC="$T/pc.txt"
    printf 'pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\npc.ram_gb 32\npc.ram_avail_gb 24\npc.owner_min_ram_gb 4\n' > "$E2E_PC"
    E2E_PAIR="$T/pair.txt"
    cp "$E/data/one/pair-msi-stealth16-a1vig-q4.txt" "$E2E_PAIR"
    printf '\npair.lane.row 1 1 1 1 1 1 1\npair.lane.ref_bytes 1\npair.kv.range_mib 1024\npair.pool.slots_max 4\n' >> "$E2E_PAIR"
    E2E_FA="$T/factsA.txt"
    cp "$E/src/qwen4/gen/qwen4.model-facts.txt" "$E2E_FA"
    sed -i 's/^eos_token_id .*/eos_token_id 2/' "$E2E_FA"
    E2E_FB="$T/factsB.txt"
    cp "$E/src/qwen4/gen/qwen4.model-facts.txt" "$E2E_FB"
    sed -i 's/^eos_token_id .*/eos_token_id 5/' "$E2E_FB"
    grep -q '^ple.layers ' "$E2E_FA" || { echo 'ple.layers' >> "$E2E_FA"; echo 'ple.layers' >> "$E2E_FB"; }

    mkdir -p "$T/e2e_m"
    if build_obj "${INC[@]}" "$T/mk_e2e.cpp" -o "$T/mk_e2e" 2> "$T/e2e.err" && "$T/mk_e2e" "$T/e2e_m" 2>> "$T/e2e.err" &&
       build_obj "${CU_INC[@]}" "$E/src/one/one_main.cpp" "$T/cu.o" "$T/cu_stubs.o" "$T/iq_avx2.o" -o "$T/sq4_main" 2>> "$T/e2e.err"; then
        mkfifo "$T/e2e.fifo"
        : > "$T/e2e.out"; : > "$T/e2e.log"; : > "$T/e2e.rc"
        ( timeout 15 env -i STRATA_ONE_PROFILE="$E/data/one/one-profile.txt" STRATA_ONE_PC="$E2E_PC" STRATA_ONE_PAIR="$E2E_PAIR" \
            "$T/sq4_main" --model "$T/e2e_m/A0.gguf" --model "$T/e2e_m/A1.gguf" --model-facts "$E2E_FA" --max-slots 2 --max-context 512 \
            < "$T/e2e.fifo" > "$T/e2e.out" 2> "$T/e2e.log"; echo $? > "$T/e2e.rc" ) &
        E2E_PID=$!
        exec 7> "$T/e2e.fifo"
        wait_pat() {
            local pat=$1 want=$2 k=0 stream=${3:-e2e}
            until [ "$(grep -c -- "$pat" "$T/$stream.out" 2>/dev/null)" -ge "$want" ]; do
                [ "$k" -lt 200 ] && [ ! -s "$T/$stream.rc" ] || return 1
                sleep 0.05; k=$((k + 1))
            done
        }
        wait_pat '^READY ' 1
        printf 'GEN 2 1,2\n' >&7; wait_pat '^DONE ' 1
        printf 'SWAP_MODEL --model %s --model %s\n' "$T/e2e_m/B0.gguf" "$T/e2e_m/B1.gguf" >&7; wait_pat '^SWAPOK ' 1
        printf 'SWAP_MODEL %s\n' "$T/e2e_m/bad.gguf" >&7; wait_pat '^SWAPERR ' 1
        printf 'GEN 2 3,4\n' >&7; wait_pat '^DONE ' 2
        printf 'QUIT\n' >&7
        exec 7>&-
        wait "$E2E_PID"
        RC=$(cat "$T/e2e.rc" 2>/dev/null || echo 99)
        E2E_OK=1
        [ "$RC" = 0 ] || { E2E_OK=0; echo "  FAIL e2e rc=$RC log=$(tail -n 3 "$T/e2e.log" | tr '\n' ' ')"; }
        [ "$(grep -c '^DONE ' "$T/e2e.out")" = 2 ] || { E2E_OK=0; echo "  FAIL e2e expected 2 DONE lines: $(cat "$T/e2e.out")"; }
        grep -q '^SWAPOK ' "$T/e2e.out" || { E2E_OK=0; echo "  FAIL e2e missing SWAPOK: $(cat "$T/e2e.out")"; }
        grep -q '^SWAPERR ' "$T/e2e.out" || { E2E_OK=0; echo "  FAIL e2e missing SWAPERR on bad gguf: $(cat "$T/e2e.out")"; }
        grep -q '^SWAPOK .*B0.gguf' "$T/e2e.out" || { E2E_OK=0; echo "  FAIL e2e SWAPOK did not update to B0.gguf: $(cat "$T/e2e.out")"; }
        grep -q '^SWAPOK .*stop_ids=5,248044' "$T/e2e.out" || { E2E_OK=0; echo "  FAIL e2e SWAPOK did not update stop_ids to 5,248044: $(cat "$T/e2e.out")"; }
        if [ $E2E_OK -eq 1 ]; then echo "CASE E2E-SWAP PASS"; else echo "CASE E2E-SWAP FAIL"; NFAIL=$((NFAIL + 1)); fi
        # C27: real Q4 callbacks and a valid MTP block. dspark is globally
        # registered, but must never open on this chain, even beside lookup.
        check_chain_kind() {
            local kind=$1
            local -a args=("$T/sq4_main" --model "$T/e2e_m/A0.gguf" --model "$T/e2e_m/A1.gguf" --model-facts "$E2E_FA" --max-slots 2 --max-context 512)
            # A slow boot can queue multiple swaps before the first drain.
            # Reuse the model-swap FIFO and wait for each protocol reply.
            : > "$T/kind.out"; : > "$T/kind.rc"
            ( timeout 20 env -i STRATA_ONE_PROFILE="$E/data/one/one-profile.txt" STRATA_ONE_PC="$E2E_PC" STRATA_ONE_PAIR="$E2E_PAIR" \
                STRATA_ONE_ALIAS="$E/data/one/one-alias.txt" STRATA_ONE_DRAFTER="$kind" "${args[@]}" \
                < "$T/e2e.fifo" > "$T/kind.out" 2> "$T/kind.log"; echo $? > "$T/kind.rc" ) &
            local pid=$!
            exec 7> "$T/e2e.fifo"
            if wait_pat '^READY ' 1 kind; then
                local request n=0
                for request in off dspark on; do
                    printf 'SWAP_DRAFTER %s\n' "$request" >&7
                    n=$((n + 1))
                    wait_pat '^SWAP' "$n" kind || break
                done
                printf 'QUIT\n' >&7
            fi
            exec 7>&-
            wait "$pid"
            python3 -IB "$D/../battery/swap.py" "$kind" "$T"
        }
        for kind in dspark lookup,dspark mtp-q4,dspark mtp-q4 lookup mtp-q4,lookup; do
            if check_chain_kind "$kind"; then echo "CASE C27 PASS $kind"
            else echo "CASE C27 FAIL $kind"; tail -3 "$T/kind.log"; NFAIL=$((NFAIL + 1)); fi
        done
    else
        echo "CASE E2E-SWAP FAIL (build error: $(grep -m1 -E 'error|undefined' "$T/e2e.err" | cut -c1-180))"
        NFAIL=$((NFAIL + 1))
    fi
fi

if [ $NFAIL -eq 0 ]; then
    echo "PASS SWAP-Q4"
    exit 0
fi
echo "FAIL SWAP-Q4 ($NFAIL failed)"
exit 1
