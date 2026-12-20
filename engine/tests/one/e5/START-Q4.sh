#!/bin/bash
# START-Q4.sh - E5/pilot-switch start-path host test for Qwen4 (PLAN-LEAN-15dec.md D row 3, PILOT-SWITCH-15dec.md C.1 row 65). ASD-STE100.
# Builds real engine/src/one/one_main.cpp with the real Qwen4 family seam (qwen4_family.hpp, qwen4_family_step.hpp, qwen4_loader.hpp, qwen4_layer_bind.hpp,
# qwen4_mtp.cuh, qwen4_lane_fmts.hpp, qwen4_family_exp.hpp, qwen4_family_mem.hpp) on a host stub with -fsanitize=address.
# Reuses write_gguf/toy_kvs from qwen4_mtp_drafter_test.cpp to write two tiny toy GGUF files carrying the real tensor names and role types of both pilot headers:
#   File 1 (Q3_K_XXS): output.weight Q5_K, token_embd BF16, trunk expert pairs (42,10) (42,42) (42,12) (10,11) (10,10) (11,11), GDN/QSA/PLE tensors, Q4_K block 8 (MTP).
#   File 2 (Q3_K):     output.weight Q6_K, token_embd BF16, trunk expert pairs (42,11) (42,10) (10,10) (10,11) (11,11) (11,10) (11,42) (13,10), GDN/QSA/PLE tensors, Q4_K block 8 (MTP).
# Reads the REAL data files (pair-msi-stealth16-a1vig-q4.txt, qwen4.model-facts.txt, one-profile.txt, one-alias.txt) and each kit leg (T3, T3A, T9A, T9B) from
# start-q4.json, extracted from desk/qwen4/kit-u0q4-15dec/u0q4-rows.json. Checks READY, 1 DONE line, 0 [one-fault] lines, 0 ASan lines. On pass writes START-Q4.<sha>.ok.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)
WT=$(cd "$S/.." && pwd)
KIT_JSON=${ONE_Q4_KIT_JSON:-$D/start-q4.json}
MAIN=${ONE_Q4_MAIN:-$S/src/one/one_main.cpp}
PAIR=${ONE_Q4_PAIR:-$S/data/one/pair-msi-stealth16-a1vig-q4.txt}
FACTS=${ONE_Q4_FACTS:-$S/src/qwen4/gen/qwen4.model-facts.txt}
PROFILE=${ONE_Q4_PROFILE:-$S/data/one/one-profile.txt}
ALIAS=${ONE_Q4_ALIAS:-$S/data/one/one-alias.txt}
IQ_CU=${ONE_Q4_IQ_CU:-$S/src/kernels/cuda/iq_kernels.cu}
MMVQ_CU=${ONE_Q4_MMVQ_CU:-$S/src/kernels/cuda/native_mmvq.cu}

fail() { echo "FAIL START-Q4: $*"; exit 1; }
for f in "$KIT_JSON" "$MAIN" "$PAIR" "$FACTS" "$PROFILE" "$ALIAS" "$IQ_CU" "$MMVQ_CU" "$S/tests/one/qwen4_mtp_drafter_test.cpp"; do
    [ -f "$f" ] || fail "missing file: $f"
done

O=$(mktemp -d "${TMPDIR:-/tmp}/start_q4.XXXXXX")
OK_DIR=${START_Q4_OK_DIR:-$O}
trap 'rm -rf "$O"' EXIT

# 1. Extract real CUDA type lists from iq_kernels.cu and native_mmvq.cu (single source of truth, no hardcoded copy)
python3 -I -B - "$IQ_CU" "$MMVQ_CU" > "$O/cuda_types.inc" <<'PY' || fail "extract CUDA type tables"
import re, sys
iq = open(sys.argv[1], encoding="utf-8").read()
mv = open(sys.argv[2], encoding="utf-8").read()

def macro_types(name, text):
    m = re.search(rf"#define\s+{name}\(X\)\s*([^\n]+)", text)
    if not m:
        raise RuntimeError(f"missing {name}")
    return [int(x) for x in re.findall(r"X\((\d+)\)", m.group(1))]

def fn_types(sig, text):
    m = re.search(sig + r"(?:\s+noexcept)?\s*\{(.*?)\n\}", text, re.S)
    if not m:
        raise RuntimeError(f"missing {sig}")
    return sorted(set(int(x) for x in re.findall(r"==\s*(\d+)", m.group(1))))

gu = macro_types("STRATA_GU_FMTS", iq)
dn = macro_types("STRATA_D_FMTS", iq)
is_iq = fn_types(r"bool\s+is_iq\s*\(\s*int\s+t\s*\)", iq)
mmvq = fn_types(r"bool\s+native_mmvq_supported\s*\(\s*int\s+ggml_type\s*\)", mv)

def emit(name, vals):
    print(f"static bool {name}(int t) {{ switch (t) {{ " + " ".join(f"case {v}:" for v in vals) + " return true; default: return false; } }")

emit("cuda_is_iq", is_iq)
emit("cuda_gu_fmt", gu)
emit("cuda_d_fmt", dn)
emit("cuda_mmvq_ok", mmvq)
PY

# 2. Reuse write_gguf / toy_kvs from qwen4_mtp_drafter_test.cpp (lines 228-271, 275-291)
sed -n '229,272p;276,292p' "$S/tests/one/qwen4_mtp_drafter_test.cpp" > "$O/toy_gguf.inc"
grep -q 'bool write_gguf(' "$O/toy_gguf.inc" || fail "write_gguf slice not found in qwen4_mtp_drafter_test.cpp"

# 3. Toy GGUF generator for File 1 (Q3_K_XXS) and File 2 (Q3_K) role types + Q4_K block 8 (MTP)
cat > "$O/make_toys.cpp" <<'CPP'
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {
#include "toy_gguf.inc"

constexpr uint32_t T_Q8_0 = 8, T_Q2_K = 10, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_Q2_0 = 42;
uint64_t row_b_pilot(uint32_t type, uint64_t ne0) {
    switch (type) {
    case T_F32: return ne0 * 4;
    case T_F16: return ne0 * 2;
    case T_BF16: return ne0 * 2;
    case T_Q8_0: return ne0 / 32 * 34;
    case T_Q2_K: return ne0 / 256 * 84;
    case T_Q3_K: return ne0 / 256 * 110;
    case T_Q4_K: return ne0 / 256 * 144;
    case T_Q5_K: return ne0 / 256 * 176;
    case T_Q6_K: return ne0 / 256 * 210;
    case T_Q2_0: return ne0 / 64 * 18;
    default: return row_b(type, ne0);
    }
}
Tn ptn2(const std::string& name, uint64_t ne0, uint64_t rows, uint32_t type) { Tn t{name, {ne0, rows}, type, {}}; t.data.assign(row_b_pilot(type, ne0) * rows, 0); return t; }
Tn ptn1(const std::string& name, uint64_t ne0, uint32_t type) { Tn t{name, {ne0}, type, {}}; t.data.assign(row_b_pilot(type, ne0), 0); return t; }
Tn ptn3(const std::string& name, uint64_t ne0, uint64_t ne1, uint64_t E, uint32_t type) { Tn t{name, {ne0, ne1, E}, type, {}}; t.data.assign(row_b_pilot(type, ne0) * ne1 * E, 0); return t; }

struct PilotToy : ToyM {
    PilotToy() {
        layers = 9; drafter = 1; hidden = 256; heads = 4; kvh = 2; kl = 64; vl = 64;
        idx_heads = 2; idx_len = 32; top_k = 4; E = 4; used = 2; ff = 256; ffsh = 256;
        rope = 16; hc = 2; lr = 256; state = 8; group = 2; rank = 4; conv = 4; interval = 4; vocab = 64;
    }
};

std::vector<Kv> pilot_kvs(const PilotToy& m) {
    std::vector<Kv> k = toy_kvs(m);
    for (Kv& e : k) {
        if (e.key == "toyarch.rope.dimension_sections") e = kv_arr_u32("toyarch.rope.dimension_sections", {4, 4, 4, 0});
    }
    return k;
}

std::vector<Tn> pilot_tensors(const PilotToy& m, uint32_t head_type, const std::vector<std::pair<uint32_t, uint32_t>>& pairs) {
    std::vector<Tn> t;
    const uint64_t hcd = (uint64_t) m.hc * m.hidden;
    t.push_back(ptn2("token_embd.weight", m.hidden, m.vocab, T_BF16));
    t.push_back(ptn2("output.weight", m.hidden, m.vocab, head_type));
    t.push_back(ptn1("output_hc_norm.weight", hcd, T_F32));
    t.push_back(ptn2("output_hc_down.weight", hcd, m.lr, T_BF16));
    t.push_back(ptn2("output_hc_up.weight", m.lr, hcd, T_BF16));
    for (uint32_t il = 0; il + m.drafter < m.layers; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        for (const char* h : {"hc_attn_", "hc_ffn_"}) {
            t.push_back(ptn1(b + h + "norm.weight", hcd, T_F32));
            t.push_back(ptn2(b + h + "up.weight", m.lr, hcd, T_Q8_0));
            t.push_back(ptn2(b + h + "down_inject.weight", hcd, m.lr + m.hc, T_Q8_0));
        }
        if (il % m.interval == m.interval - 1) {
            t.push_back(ptn2(b + "attn_q.weight", m.hidden, 2 * m.Q(), T_Q8_0));
            t.push_back(ptn2(b + "attn_k.weight", m.hidden, m.kvh * m.kl, T_BF16));
            t.push_back(ptn2(b + "attn_v.weight", m.hidden, m.kvh * m.vl, T_BF16));
            t.push_back(ptn1(b + "attn_q_norm.weight", m.kl, T_F32));
            t.push_back(ptn1(b + "attn_k_norm.weight", m.kl, T_F32));
            t.push_back(ptn2(b + "attn_output.weight", m.Q(), m.hidden, T_Q8_0));
            t.push_back(ptn2(b + "indexer.q_proj.weight", m.hidden, m.idx_heads * m.idx_len, T_BF16));
            t.push_back(ptn2(b + "indexer.k_proj.weight", m.hidden, m.idx_len, T_BF16));
            t.push_back(ptn1(b + "indexer.q_norm.weight", m.idx_len, T_F32));
            t.push_back(ptn1(b + "indexer.k_norm.weight", m.idx_len, T_F32));
        } else {
            const uint64_t conv_ch = 2 * (uint64_t) m.state * m.group + (uint64_t) m.state * m.rank;
            const uint64_t inner = (uint64_t) m.state * m.rank;
            t.push_back(ptn2(b + "attn_qkv_gate.weight", m.hidden, conv_ch + inner, T_Q8_0));
            t.push_back(ptn2(b + "ssm_beta_alpha.weight", m.hidden, 2 * m.rank, T_BF16));
            t.push_back(ptn2(b + "ssm_conv1d.weight", m.conv, conv_ch, T_F32));
            t.push_back(ptn1(b + "ssm_dt.bias", m.rank, T_F32));
            t.push_back(ptn1(b + "ssm_a", m.rank, T_F32));
            t.push_back(ptn1(b + "ssm_norm.weight", m.state, T_F32));
            t.push_back(ptn2(b + "ssm_out.weight", inner, m.hidden, T_Q8_0));
        }
        if (il == 1) {
            t.push_back(ptn2(b + "ple_conv1d.weight", 3, hcd, T_BF16));
            t.push_back(ptn2(b + "ple_key.weight", m.hidden, hcd, T_BF16));
            t.push_back(ptn2(b + "ple_value.weight", m.hidden, m.hidden, T_BF16));
            t.push_back(ptn1(b + "ple_norm_conv.weight", hcd, T_F32));
            t.push_back(ptn1(b + "ple_norm_key.weight", hcd, T_F32));
            t.push_back(ptn1(b + "ple_norm_query.weight", hcd, T_F32));
        }
        const auto pr = pairs[il % pairs.size()];
        t.push_back(ptn2(b + "ffn_gate_inp.weight", m.hidden, m.E, T_F32));
        t.push_back(ptn1(b + "ffn_gate_inp_shexp.weight", m.hidden, T_F32));
        t.push_back(ptn2(b + "ffn_gate_shexp.weight", m.hidden, m.ffsh, T_Q8_0));
        t.push_back(ptn2(b + "ffn_up_shexp.weight", m.hidden, m.ffsh, T_Q8_0));
        t.push_back(ptn2(b + "ffn_down_shexp.weight", m.ffsh, m.hidden, T_Q8_0));
        t.push_back(ptn3(b + "ffn_gate_exps.weight", m.hidden, m.ff, m.E, pr.first));
        t.push_back(ptn3(b + "ffn_up_exps.weight", m.hidden, m.ff, m.E, pr.first));
        t.push_back(ptn3(b + "ffn_down_exps.weight", m.ff, m.hidden, m.E, pr.second));
    }
    // Block 8 = MTP block (the 30 tensors of blk.40 in HX:98-127 / HK:100-129, Q4_K + BF16 + F32)
    const std::string b = "blk." + std::to_string(m.layers - m.drafter) + ".";
    for (const char* h : {"hc_attn_", "hc_ffn_"}) {
        t.push_back(ptn1(b + h + "norm.weight", hcd, T_F32));
        t.push_back(ptn2(b + h + "up.weight", m.lr, hcd, T_Q4_K));
        t.push_back(ptn2(b + h + "down_inject.weight", hcd, m.lr + m.hc, T_Q4_K));
    }
    t.push_back(ptn2(b + "attn_q.weight", m.hidden, 2 * m.Q(), T_Q4_K));
    t.push_back(ptn2(b + "attn_k.weight", m.hidden, m.kvh * m.kl, T_Q4_K));
    t.push_back(ptn2(b + "attn_v.weight", m.hidden, m.kvh * m.vl, T_Q4_K));
    t.push_back(ptn1(b + "attn_q_norm.weight", m.kl, T_F32));
    t.push_back(ptn1(b + "attn_k_norm.weight", m.kl, T_F32));
    t.push_back(ptn2(b + "attn_output.weight", m.Q(), m.hidden, T_Q4_K));
    t.push_back(ptn2(b + "indexer.q_proj.weight", m.hidden, m.idx_heads * m.idx_len, T_BF16));
    t.push_back(ptn2(b + "indexer.k_proj.weight", m.hidden, m.idx_len, T_BF16));
    t.push_back(ptn1(b + "indexer.q_norm.weight", m.idx_len, T_F32));
    t.push_back(ptn1(b + "indexer.k_norm.weight", m.idx_len, T_F32));
    t.push_back(ptn2(b + "ffn_gate_inp.weight", m.hidden, m.E, T_F32));
    t.push_back(ptn1(b + "ffn_gate_inp_shexp.weight", m.hidden, T_F32));
    t.push_back(ptn2(b + "ffn_gate_shexp.weight", m.hidden, m.ffsh, T_Q4_K));
    t.push_back(ptn2(b + "ffn_up_shexp.weight", m.hidden, m.ffsh, T_Q4_K));
    t.push_back(ptn2(b + "ffn_down_shexp.weight", m.ffsh, m.hidden, T_Q4_K));
    t.push_back(ptn3(b + "ffn_gate_exps.weight", m.hidden, m.ff, m.E, T_Q4_K));
    t.push_back(ptn3(b + "ffn_up_exps.weight", m.hidden, m.ff, m.E, T_Q4_K));
    t.push_back(ptn3(b + "ffn_down_exps.weight", m.ff, m.hidden, m.E, T_Q4_K));
    t.push_back(ptn2(b + "nextn.eh_proj.weight", 2 * m.hidden, m.hidden, T_Q4_K));
    t.push_back(ptn1(b + "nextn.enorm.weight", m.hidden, T_F32));
    t.push_back(ptn1(b + "nextn.hnorm.weight", hcd, T_F32));
    t.push_back(ptn1(b + "nextn.hc_head_norm.weight", hcd, T_F32));
    t.push_back(ptn2(b + "nextn.hc_head_down.weight", hcd, m.lr, T_Q4_K));
    t.push_back(ptn2(b + "nextn.hc_head_up.weight", m.lr, hcd, T_Q4_K));
    return t;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    PilotToy m;
    const std::vector<std::pair<uint32_t, uint32_t>> f1_pairs = {
        {T_Q2_0, T_Q2_K}, {T_Q2_0, T_Q2_0}, {T_Q2_0, T_Q4_K}, {T_Q2_K, T_Q3_K}, {T_Q2_K, T_Q2_K}, {T_Q3_K, T_Q3_K}
    };
    const std::vector<std::pair<uint32_t, uint32_t>> f2_pairs = {
        {T_Q2_0, T_Q3_K}, {T_Q2_0, T_Q2_K}, {T_Q2_K, T_Q2_K}, {T_Q2_K, T_Q3_K},
        {T_Q3_K, T_Q3_K}, {T_Q3_K, T_Q2_K}, {T_Q3_K, T_Q2_0}, {T_Q5_K, T_Q2_K}
    };
    if (!write_gguf(argv[1], pilot_kvs(m), pilot_tensors(m, T_Q5_K, f1_pairs))) return 1;
    if (!write_gguf(argv[2], pilot_kvs(m), pilot_tensors(m, T_Q6_K, f2_pairs))) return 1;
    return 0;
}
CPP

nice -n 19 g++ -std=c++17 -O1 -Wall -Wextra -Werror -I "$O" -I "$S/src" -I "$S/include" "$O/make_toys.cpp" -o "$O/make_toys" || fail "build make_toys"
"$O/make_toys" "$O/toy_q3_k_xxs.gguf" "$O/toy_q3_k.gguf" || fail "generate toy GGUF files"

# 4. Real Qwen4 family seam on host stub (linking against real one_main.cpp)
cat > "$O/qwen4_seam_stub.cpp" <<'CPP'
#include "qwen4/qwen4_family_step.hpp"
#include "qwen4/qwen4_lane_fmts.hpp"
#include "qwen4/qwen4_layer_bind.hpp"
#include "qwen4/qwen4_loader.hpp"
#include "qwen4/qwen4_mtp.cuh"
#include "one/core/one_admit.hpp"
#include "one/core/one_state.hpp"
#include "one/fmt/iq256/rows_iq256.hpp"
#include "strata/core/vmm.hpp"
#include "cuda_types.inc"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

// Host VMM stub (the form of tests/one/e2/MEM.sh:96-111)
namespace strata::core {
static constexpr uint64_t kGran = 2ull << 20;
static unsigned long long g_next_chunk = 100;
bool vmm_available() { return true; }
uint64_t vmm_granularity() { return kGran; }
VmmChunk vmm_chunk_new() { return ++g_next_chunk; }
void vmm_chunk_free(VmmChunk) {}
bool vmm_copy_d2d(void*, const void*, uint64_t) { return false; }
bool VmmRange::reserve(uint64_t bytes) { h_.assign((size_t) ((bytes + kGran - 1) / kGran), 0); base_ = 4096; return true; }
void VmmRange::release() { h_.clear(); base_ = 0; }
int64_t VmmRange::mapped_count() const { int64_t n = 0; for (VmmChunk h : h_) n += h != 0 ? 1 : 0; return n; }
VmmChunk VmmRange::unmap(int64_t i) { if (!mapped(i)) return 0; const VmmChunk h = h_[(size_t) i]; h_[(size_t) i] = 0; return h; }
bool VmmRange::map_one(int64_t i, VmmChunk h) { h_[(size_t) i] = h; return true; }
bool VmmRange::set_access(int64_t, int64_t) { return true; }
bool VmmRange::commit_run(int64_t, int64_t) { return true; }
}  // namespace strata::core

namespace strata::kernels::cpu {
int iq256_gather_setting() { return 0; }
bool cpu_gather_fast_here() { return false; }
}  // namespace strata::kernels::cpu

// KvCard stub enforcing layout and indexer snapshot contract (qwen4_family_step.cu:351, PLAN-LEAN D.3)
namespace qwen4 {
static std::vector<std::vector<QsaLayerState>> g_kv_states;
static std::vector<std::vector<int>> g_kv_blocks;
static bool g_kv_open = false;
static KvCardCfg g_kv_cfg;
static uint8_t g_snap_dummy = 1;

bool KvCard::open(const KvCardCfg& c, std::string* why) {
    close();
    if (c.kv_base == nullptr) { if (why) *why = "strata_family.kv_base is NULL"; return false; }
    std::string w;
    if (!kv_layout(c.d, c.fmt, (int) c.shapes.page_size, c.align, c.table_block_b, &layout_, &w)) { if (why) *why = w; return false; }
    g_kv_cfg = c;
    g_kv_states.assign((size_t) c.max_slots, std::vector<QsaLayerState>((size_t) layout_.n_layers));
    for (int s = 0; s < c.max_slots; ++s) {
        for (int l = 0; l < layout_.n_layers; ++l) {
            QsaLayerState& qs = g_kv_states[(size_t) s][(size_t) l];
            qs.shapes = c.shapes;
            qs.fmt = c.fmt;
            qs.idx_snap = &g_snap_dummy;   // every trunk QSA layer has an indexer snapshot buffer
        }
    }
    g_kv_blocks.assign((size_t) c.max_slots, {});
    g_kv_open = true;
    open_ = true;
    return true;
}
void KvCard::close() { g_kv_states.clear(); g_kv_blocks.clear(); g_kv_open = false; open_ = false; }
bool KvCard::sync_slot(int slot, const std::vector<int>& blocks, std::string*) {
    if (!g_kv_open || slot < 0 || slot >= (int) g_kv_blocks.size()) return false;
    g_kv_blocks[(size_t) slot] = blocks;
    return true;
}
void KvCard::reset_slot(int slot) {
    if (slot >= 0 && slot < (int) g_kv_blocks.size()) g_kv_blocks[(size_t) slot].clear();
}
const std::vector<QsaLayerState>& KvCard::slot_state(int slot) const {
    return g_kv_states.at((size_t) slot);
}
bool KvCard::save_slot(int, int64_t, uint8_t*, size_t, size_t*, std::string*) const { return false; }
bool KvCard::restore_slot(int, int64_t, const uint8_t*, size_t, std::string*) { return false; }
}  // namespace qwen4

namespace {

static bool cuda_embed_ok(int t) { return cuda_is_iq(t) || t == 1 || t == 30 || t == 14; }
static bool cuda_trunk_tok_ok(int t) { return t == 0 || t == 1 || t == 30 || cuda_mmvq_ok(t) || cuda_is_iq(t); }
static bool cuda_expert_ok(int gu, int dn, int64_t hidden, int64_t ff) {
    auto bvals = [](int t) -> int { return t == 42 ? 64 : (t == 2 || t == 3 || t == 6 || t == 7 || t == 8 || t == 20 ? 32 : 256); };
    return cuda_is_iq(gu) && cuda_is_iq(dn) && cuda_gu_fmt(gu) && cuda_d_fmt(dn) &&
           (hidden % bvals(gu) == 0) && (ff % bvals(dn) == 0) && (hidden % 256 == 0) && ((ff * hidden) % 256 == 0);
}

static qwen4::Qwen4Loader& the_loader() { static qwen4::Qwen4Loader L; return L; }

struct StubBack : qwen4::MoeBackend {
    bool fetch_routes(const int32_t*, int, std::vector<int32_t>*, std::string*) override { return true; }
    bool alloc_dev(int64_t, uint64_t* base, std::string*) override { *base = 0x500000; return true; }
    bool put_dev(uint64_t, const void*, int64_t, std::string*) override { return true; }
    bool alloc_stage(int, int64_t, uint64_t* base, std::string*) override { *base = 0x600000; return true; }
    bool stage_put(uint64_t, const void*, int64_t, std::string*) override { return true; }
    bool run_dev(int, const std::vector<qwen4::DevGroup>&, const float*, int, float*, std::string*) override { return true; }
    bool run_lane(const qwen4::LaneBatch&, const float*, int, float*, std::string*) override { return true; }
    bool sync(std::string*) override { return true; }
};

struct StubMtpEngine : qwen4::MtpEngine {
    int64_t V = 0;
    const bool* verify_flag = nullptr;
    bool store_taps(int, const float*, int, std::string*) override { return true; }
    bool keep_prev_tap(int, int, std::string*) override { return true; }
    bool run_batch(const std::vector<qwen4::MtpSeg>& segs, std::vector<int32_t>* next_tok, std::string* why) override {
        // Contract assertion (BOX-Q4ROWS-r0 section 7.1 / Q4-MTP-FIX): MTP block has no idx_snap and must not run with verify_window left true
        if (verify_flag != nullptr && *verify_flag) {
            if (why) *why = "MtpEngine::run_batch called while trunk verify_window flag is true";
            return false;
        }
        next_tok->clear();
        for (const qwen4::MtpSeg& s : segs) {
            if (s.need_tok) next_tok->push_back((s.rows.back().tok + 1) % (int32_t) V);
        }
        return true;
    }
};

struct StubDev : qwen4::StepDevice {
    StubBack be;
    StubMtpEngine eng;
    qwen4::TrunkDims d_;
    qwen4::TrunkDims toy_d_;
    strata::kernels::QsaShapes sh_;
    const qwen4::KvCard* kv_ = nullptr;
    std::vector<std::vector<uint8_t>> resolved_bufs_;
    std::vector<uint8_t> dummy_exp_;
    std::vector<qwen4::ExpertW> exp_w_;
    std::vector<const qwen4::ExpertW*> exp_ptrs_;
    bool verify_window_ = false;
    float tap_dummy_ = 1.0f;

    int64_t snap_bytes(const strata::kernels::QsaShapes& s) const override {
        return (s.idx_block - 1) * s.idx_dim * 4 + s.idx_dim * 4 + 4;
    }
    int lane_fmt_of_type(int t) const override { return qwen4::lane_fmts::row_id_of_type(t); }

    bool open_weights(const qwen4::TrunkDims& d, const strata::kernels::QsaShapes& shapes, int, std::string* why) override {
        d_ = d; sh_ = shapes; eng.V = d.vocab; eng.verify_flag = &verify_window_;
        resolved_bufs_.clear();
        const qwen4::Qwen4Loader& L = the_loader();
        if (L.n_layers() < 1) { if (why) *why = "loader has no layers"; return false; }

        // 1. Lane format registration and real first_missing_row check on the toy GGUF
        const strata_oc_facts* pf = strata_one_params_facts();
        const char* tt = pf != nullptr ? strata_oc_get(pf, "m.fmt.tensor_types") : nullptr;
        strata::one::cpu::iq256::register_all(stderr, tt != nullptr && std::strcmp(tt, "none") != 0 ? tt : nullptr);
        const std::string miss = qwen4::lane_fmts::first_missing_row(L);
        if (!miss.empty()) { if (why) *why = miss; return false; }

        // 2. Bind EVERY trunk layer and the MTP block of the toy GGUF (verifies real tensor names, shapes, conversions, role types)
        if (!qwen4::trunk_dims_from_facts(L.facts(), d.m_forest_cap, toy_d_, why)) return false;
        const qwen4::Resolver res = [this](const qwen4::ld::OneTensorDesc& t) -> const void* {
            if (t.data == nullptr || t.bytes == 0) return nullptr;
            resolved_bufs_.emplace_back(t.data, t.data + t.bytes);
            return resolved_bufs_.back().data();
        };
        const qwen4::TypeOk tok = [](int t) { return cuda_trunk_tok_ok(t); };
        std::vector<qwen4::LayerW> toy_layers((size_t) toy_d_.n_trunk);
        for (int il = 0; il < (int) toy_d_.n_trunk; ++il) {
            if (!qwen4::bind_layer(L, il, toy_d_, res, tok, &toy_layers[(size_t) il], why)) return false;
            const qwen4::ExpertW& ex = toy_layers[(size_t) il].f.exp;
            if (!cuda_expert_ok(ex.gu_type, ex.d_type, d.hidden, d.ffn)) {
                if (why) *why = "layer " + std::to_string(il) + ": no CUDA expert kernel for (" + std::to_string(ex.gu_type) + "," + std::to_string(ex.d_type) + ")";
                return false;
            }
        }
        qwen4::MtpW mtp_w;
        if (toy_d_.drafter_layers > 0) {
            if (!qwen4::bind_mtp(L, toy_d_, res, tok, &mtp_w, why)) return false;
            const qwen4::ExpertW& ex = mtp_w.layer.f.exp;
            if (!cuda_expert_ok(ex.gu_type, ex.d_type, d.hidden, d.ffn)) {
                if (why) *why = "MTP block: no CUDA expert kernel for (" + std::to_string(ex.gu_type) + "," + std::to_string(ex.d_type) + ")";
                return false;
            }
        }
        // 3. Global output_hc_*, head (Q5_K / Q6_K), token_embd (BF16)
        for (const char* gn : {"output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight"}) {
            if (L.dir().find(gn) == nullptr) { if (why) *why = std::string("missing global tensor ") + gn; return false; }
        }
        qwen4::Wt out_norm;
        if (!qwen4::bind_out_norm(L, toy_d_, res, &out_norm, why)) return false;
        qwen4::HeadTensor head;
        if (!qwen4::bind_head(L, toy_d_, &head, why)) return false;
        if (!cuda_mmvq_ok(head.type) && head.type != 1 && head.type != 30 && head.type != 0) {
            if (why) *why = "lm_head type " + std::to_string(head.type) + " not supported by native_mmvq";
            return false;
        }
        const qwen4::ld::OneTensorDesc* emb = L.dir().find("token_embd.weight");
        if (emb == nullptr || !cuda_embed_ok(emb->native)) {
            if (why) *why = "token_embd.weight missing or unsupported type";
            return false;
        }

        // 4. Populate ExpertW table matching d.n_trunk + d.drafter_layers and d.n_routed so CardOps / ExpertSet / ExpertRunner run on real dimensions
        const size_t n_exp_layers = (size_t) (d.n_trunk + d.drafter_layers);
        dummy_exp_.assign((size_t) d.n_routed * 16u, 1u);
        exp_w_.assign(n_exp_layers, qwen4::ExpertW());
        exp_ptrs_.clear();
        for (size_t il = 0; il < n_exp_layers; ++il) {
            const qwen4::ExpertW& src = (il < toy_layers.size()) ? toy_layers[il].f.exp : mtp_w.layer.f.exp;
            qwen4::ExpertW& x = exp_w_[il];
            x.gate = dummy_exp_.data(); x.up = dummy_exp_.data(); x.down = dummy_exp_.data();
            x.gate_b = 16; x.up_b = 16; x.down_b = 16;
            x.gu_type = src.gu_type; x.d_type = src.d_type;
            x.n_routed = (int) d.n_routed;
            exp_ptrs_.push_back(&x);
        }
        return true;
    }
    std::vector<const qwen4::ExpertW*> expert_layers() const override { return exp_ptrs_; }
    qwen4::MoeBackend* moe_backend() override { return &be; }
    bool lane_start(std::string*) override { return true; }
    bool open_trunk(qwen4::MoeRunner&, const qwen4::KvCard& kv, std::string*) override { kv_ = &kv; return true; }
    qwen4::MtpEngine* mtp_engine() override { return &eng; }
    void close() override { kv_ = nullptr; exp_ptrs_.clear(); exp_w_.clear(); resolved_bufs_.clear(); }
    bool slot_clear(int, std::string*) override { return true; }

    bool trunk_pass(const qwen4::BatchPlan& plan, const std::vector<int32_t>& row_tok, const std::vector<int32_t>&,
                    const std::vector<int>& row_want, bool want_taps, qwen4::StepResult* res, std::string* why) override {
        if (kv_ == nullptr) { if (why) *why = "trunk_pass before open_trunk"; return false; }
        bool any_verify = false;
        for (const qwen4::Seg& seg : plan.segs) {
            if (seg.verify) any_verify = true;
            const auto& qs = kv_->slot_state(seg.slot);
            if (qs.empty()) { if (why) *why = "slot has no QSA state"; return false; }
            // Contract check (PLAN-LEAN D.3): trunk QSA layers must have an indexer snapshot buffer for a verify window
            if (seg.verify && qs[0].idx_snap == nullptr) {
                if (why) *why = "verify window requires indexer snapshot buffer on trunk QSA layers";
                return false;
            }
        }
        verify_window_ = any_verify;
        int n_out = 0;
        for (int w : row_want) if (w != 0) ++n_out;
        res->logits.assign((size_t) n_out * (size_t) d_.vocab, 0.0f);
        res->tok.clear(); res->finite.clear();
        int k = 0;
        for (size_t i = 0; i < row_want.size(); ++i) {
            if (row_want[i] == 0) continue;
            const int32_t nxt = (row_tok[i] + 1) % (int32_t) d_.vocab;
            res->logits[(size_t) k * (size_t) d_.vocab + (size_t) nxt] = 1.0f;
            ++k;
        }
        verify_window_ = false;   // reset after trunk pass so MTP block does not inherit stale verify flag
        res->taps = want_taps ? &tap_dummy_ : nullptr;
        return true;
    }
    bool commit_slot(int, int, std::string*) override { return true; }
    bool slot_save(int, void*, size_t, size_t*, std::string*) override { return false; }
    bool slot_restore(int, const void*, size_t, std::string*) override { return false; }
};

struct Build {
    StubDev dev;
    qwen4::CardOps ops;
    qwen4::Family fam;
    Build() : dev(), ops(&dev), fam(&ops) { qwen4::card_family_bind(fam, ops); }
};
Build& the_build() { static Build b; return b; }

}  // namespace

// Inject a real want after the load check, or fail a slot through the family contract.
strata_family* strata_one_family(void) {
    auto* f = the_build().fam.port();
    // Toy GGUF uses toyarch. As at startup take geometry from the supplied facts.
    if (std::getenv("TEST_Q4_SWAP")) f->probe_file = nullptr;
    static auto head = f->chain_head;
    if (std::getenv("TEST_Q4_PORTS")) f->chain_head = [](strata_family* port, const int* slots, const int64_t* pos,
            const int32_t* tok, int n, int depth, int32_t* next) {
        if (depth == 1) std::puts("MTP");
        return head(port, slots, pos, tok, n, depth, next);
    };
    static auto step = f->step;
    if (std::getenv("TEST_Q4_STEP")) f->step = [](strata_family* port, const strata_fam_batch* b, strata_fam_out* out) -> int {
        const int rc = step(port, b, out);
        if (rc != 0) return rc;
        const std::string mode = std::getenv("TEST_Q4_STEP");
        if (mode == "kind") strata_one_state_str("drafter", "kind", "wrong");
        else if (mode == "pair") strata_one_state_str("drafter", "kind", std::getenv("TEST_OBSERVED"));
        else if (mode == "active") strata_one_state_num("drafter", "active", 0);
        else if (mode == "parity") strata_one_state_num("drafter", "active", 1);
        else if (mode == "via") strata_one_state_str("drafter", "via", "wrong");
        else if (mode == "missing") strata_one_state_want("main", "absent", "1");
        else if (mode == "reader") {
            for (int i = 0; i <= STRATA_ONE_RD_MAX; ++i) strata_one_read_note(("test" + std::to_string(i)).c_str());
        } else if (mode == "state") {
            for (int i = 0; i <= STRATA_ONE_ST_MAX; ++i) strata_one_state_num("test", std::to_string(i).c_str(), i);
        } else if (mode == "wants") {
            strata_one_state_group_via("test");  // isolate overflow from the missing-via rule
            for (int i = 0; i <= STRATA_ONE_WANT_MAX; ++i) {
                const auto key = std::to_string(i);
                strata_one_state_num("test", key.c_str(), 1);
                strata_one_state_want("test", key.c_str(), "1");
            }
        } else if (mode != "fault") strata_one_state_want("main", "max_slots", "99");
        if (mode != "fault" && mode != "bad_fault") return 0;
        static strata_fam_slot_fault fault;
        fault.slot = b->rows[0].slot;
        fault.code = STRATA_FAM_FAULT_REQUEST;
        fault.why = "test fault";
        out->faults = &fault;
        out->n_faults = 1;
        return STRATA_FAM_STEP_FAULT;
    };
    return f;
}
int strata_one_open_reader(const std::vector<std::string>& shards, strata_reader* out, std::string* why) {
    static int opens = 0;
    const char* swap = std::getenv("TEST_Q4_SWAP");
    if (++opens == 2 && swap && std::strcmp(swap, "bad") == 0) strata_one_state_want("main", "max_slots", "99");
    if (swap && std::strcmp(swap, "fail") == 0 && opens == 2) { *why = "injected load failure"; return -1; }
    if (shards.empty()) { if (why) *why = "no model file"; return -1; }
    std::string w;
    if (!the_loader().open(shards, &w)) { if (why) *why = w; return -1; }
    std::memset(out, 0, sizeof(*out));
    out->container = "gguf";
    out->count = [](const strata_reader*) -> int { return 0; };
    out->meta = [](const strata_reader*, const char*) -> const char* { return nullptr; };
    out->at = [](const strata_reader*, int) -> const strata_rd_tensor* { return nullptr; };
    out->find = [](const strata_reader*, const char*) -> const strata_rd_tensor* { return nullptr; };
    out->read = [](const strata_reader*, const strata_rd_tensor*, uint64_t, void*, uint64_t) -> int { return -1; };
    out->close = [](strata_reader*) {};
    out->self = &the_loader();
    return 0;
}
bool strata_one_dev_read(one_admit::AdmitIn* in, int64_t* pool_room_b, std::string* why) {
    (void) why;
    const int64_t mib = 1048576LL;
    in->free_b = 15500LL * mib;
    in->v_clean_b = 15500LL * mib;
    if (pool_room_b != nullptr) *pool_room_b = 1200LL * mib;
    return true;
}
CPP

echo "[START-Q4] building iq_avx2 + one_main + Qwen4 seam with -fsanitize=address..."
printf '#include "%s"\n#include "%s"\n' "$D/../e2/lookup_spy.hpp" "$MAIN" > "$O/probe_main.cpp"
nice -n 19 g++ -std=c++17 -O1 -g -fsanitize=address -fno-omit-frame-pointer -mavx2 -mfma -mf16c \
    -I "$S/include" -I "$S/src" -I "$S/third_party/ggml" \
    -c "$S/src/kernels/cpu/iq_avx2.cpp" -o "$O/iq_avx2.o" || fail "iq_avx2 build failed"
nice -n 19 g++ -std=c++17 -O1 -g -fsanitize=address -fno-omit-frame-pointer -Wall -Wextra -Werror -pthread \
    -I "$O" -I "$S/src/one" -I "$S/src" -I "$S/include" \
    "$O/probe_main.cpp" "$O/qwen4_seam_stub.cpp" "$O/iq_avx2.o" -o "$O/start_q4" || fail "ASan build failed"

# 5. Prepare PC file and extract kit legs T3, T3A, T9A, T9B from u0q4-rows.json
printf 'pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\n' > "$O/pc.txt"

python3 -I -B - "$KIT_JSON" "$PAIR" "$O/legs" <<'PY' || fail "parse kit legs from u0q4-rows.json"
import json, os, sys
rows = json.load(open(sys.argv[1], encoding="utf-8"))
base_pair = open(sys.argv[2], encoding="utf-8").read()
out_dir = sys.argv[3]
os.makedirs(out_dir, exist_ok=True)
fixed_env = rows["engine"].get("env_fixed", {})
pair_add = rows["engine"].get("pair_add", {})
want = {"T3", "T3A", "T9A", "T9B"}
seen = set()
for leg in rows["modes"]["SMOKE6"]["legs"]:
    name = leg["name"]
    if name not in want:
        continue
    seen.add(name)
    ldir = os.path.join(out_dir, name)
    os.makedirs(ldir, exist_ok=True)
    # Pair file: real pair file + pair_add (when absent) + leg pair overrides
    p_lines = base_pair.splitlines()
    ov = dict(pair_add)
    ov.update(leg.get("pair", {}))
    out_lines = []
    replaced = set()
    for ln in p_lines:
        s = ln.strip()
        if s and not s.startswith("#"):
            k = s.split()[0]
            if k in ov:
                out_lines.append(f"{k} {ov[k]}")
                replaced.add(k)
                continue
        out_lines.append(ln)
    for k, v in ov.items():
        if k not in replaced:
            out_lines.append(f"{k} {v}")
    open(os.path.join(ldir, "pair.txt"), "w", encoding="utf-8").write("\n".join(out_lines) + "\n")
    # Env file
    env = dict(fixed_env)
    env.update(leg.get("env", {}))
    with open(os.path.join(ldir, "env.sh"), "w", encoding="utf-8") as ef:
        for k, v in env.items():
            vv = str(v).replace("@LEG@", ldir)
            ef.write(f'{k}="{vv}"\n')
assert seen == want, f"missing legs: {want - seen}"
PY

run_leg() {
    local tag=$1 model=$2 leg=$3
    local ldir="$O/legs/$leg"
    local rdir="$O/run_${tag}_${leg}"
    mkdir -p "$rdir"
    local rc=0
    (
        set -a
        source "$ldir/env.sh"
        set +a
        export STRATA_ONE_PROFILE="$PROFILE"
        export STRATA_ONE_PC="$O/pc.txt"
        export STRATA_ONE_PAIR="$ldir/pair.txt"
        export STRATA_ONE_ALIAS="$ALIAS"
        export ASAN_OPTIONS="detect_leaks=0:halt_on_error=1"
        printf 'GEN 4 1,2,3,4\nQUIT\n' | nice -n 19 "$O/start_q4" \
            --model "$model" --model-facts "$FACTS" --max-slots 1 --max-context 32768 \
            > "$rdir/out.txt" 2> "$rdir/err.txt"
    ) || rc=$?
    [ "$rc" = 0 ] || { cat "$rdir/err.txt" >&2; fail "$tag $leg exited $rc"; }
    grep -q '^READY ' "$rdir/out.txt" || { cat "$rdir/out.txt" >&2; fail "$tag $leg missing READY"; }
    local n_done n_fault n_asan
    n_done=$(grep -c '^DONE ' "$rdir/out.txt" || true)
    n_fault=$(grep -c '\[one-fault\]' "$rdir/err.txt" || true)
    n_asan=$(grep -cE 'AddressSanitizer|LeakSanitizer|runtime error:' "$rdir/err.txt" || true)
    [ "$n_done" = 1 ] || { cat "$rdir/out.txt" >&2; fail "$tag $leg expected 1 DONE line, got $n_done"; }
    [ "$n_fault" = 0 ] || { cat "$rdir/err.txt" >&2; fail "$tag $leg printed $n_fault [one-fault] lines"; }
    [ "$n_asan" = 0 ] || { cat "$rdir/err.txt" >&2; fail "$tag $leg printed $n_asan ASan lines"; }
    if [ "$leg" = "T9A" ] || [ "$leg" = "T9B" ]; then
        grep -q 'drafting=mtp-q4' "$rdir/out.txt" || fail "$tag $leg did not enable mtp-q4 drafting"
        grep -qE '"tp":"STATE".*"offered":"?[1-9]' "$rdir/err.txt" || { cat "$rdir/err.txt" >&2; fail "$tag $leg did not exercise drafter (offered == 0)"; }
    fi
    echo "[START-Q4] ok $tag $leg: READY, DONE=1, [one-fault]=0, ASan=0"
}

for leg in T3 T3A T9A T9B; do
    run_leg "Q3_K_XXS" "$O/toy_q3_k_xxs.gguf" "$leg"
    run_leg "Q3_K"     "$O/toy_q3_k.gguf"     "$leg"
done

# The same host binary and real family, with strict on and off.
(
    set -a
    source "$O/legs/T3/env.sh"
    set +a
    STRATA_ONE_PROFILE="$PROFILE" STRATA_ONE_PC="$O/pc.txt" STRATA_ONE_PAIR="$O/legs/T3/pair.txt" STRATA_ONE_ALIAS="$ALIAS" \
        ASAN_OPTIONS="detect_leaks=0:halt_on_error=1" python3 -IB "$D/q4_strict.py" "$O" "$FACTS"
)

SHA=$(git -C "$WT" rev-parse HEAD 2>/dev/null || echo "unknown")
mkdir -p "$OK_DIR"
printf 'PASS START-Q4 %s\n' "$SHA" > "$OK_DIR/START-Q4.${SHA}.ok"
echo "PASS START-Q4"
