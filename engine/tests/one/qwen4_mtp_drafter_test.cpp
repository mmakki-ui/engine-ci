// qwen4_mtp_drafter_test.cpp - U-B3b-5 host test (DESIGN-QWEN4.md lines 404-438). ASD-STE100. Needs g++ only (no CUDA, no model, no box).
// Build (from engine/): g++ -std=c++17 -O1 -Wall -Wextra -Werror -pthread -I src -I include tests/one/qwen4_mtp_drafter_test.cpp -o t
// Run: t <scratch dir> <one-alias.txt> <one-profile.txt>
// Case 1  strata_dr_resolve_nodes_live (one_drafter.hpp): the transitions (1, 8K) -> (1, 128K) -> (4, 32K) -> (9, 128K) -> (1, 8K) re-evaluate the depth; the precedence user > profile row > pair.draft.depth_table;
//         the clamp to d_fit; the strict fault text and exit; the faults of a bad value and of a bad table; the shipped profile row and the shipped KIND row.
// Case 4  the tensor binding of blk.<n_trunk> (a toy GGUF through the real loader) and the order of the calls of one MTP segment (recording objects).
// (case 2, the depth rule, case 3, the old KV pool, and case 5, the old drafter port, left with their bodies: unit Q-REMOVE; the core chain has tests/one/e2/CHAIN.sh and
//         the core table tests/one/e2/MEM.sh)
// Case 7  (Q4-MTP-FIX, fault B) the verify flag of the card ops after a trunk verify window: the MTP block must not run with it (a recording ops object that has the flag and the fault of CudaTrunkOps).
// Case 6  (fix turn 1, review row 1) the quantised KV formats 1 to 3: the table of the arrays and their bytes against the kernel headers (kv_q8.hpp, kv_q4.hpp), the pointer sets of the
//         kernels (qsa_pools_of), the faults of a pool that lacks a pointer or has a head width that the format does not take.
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "qwen4/qwen4_kv_pool.hpp"
#include "qwen4/qwen4_loader.hpp"
#include "qwen4/qwen4_mtp.cuh"
#include "qwen4/qwen4_sched_batch.hpp"
#include "qwen4/qwen4_trunk_ops.hpp"

static int fails = 0;
#define CHECK(c, m) do { if (c) std::printf("ok   %s\n", m); else { std::printf("FAIL %s (line %d)\n", m, __LINE__); ++fails; } } while (0)
static std::string g_tmp, g_alias, g_profile;

namespace {
// ---- helpers ------------------------------------------------------------------------------------------------------------------------------------------
std::string slurp(FILE* f) {
    std::fflush(f);
    std::rewind(f);
    std::string s;
    char b[512];
    size_t n;
    while ((n = std::fread(b, 1, sizeof b, f)) > 0) s.append(b, n);
    return s;
}
bool has(const std::string& s, const std::string& t) { return s.find(t) != std::string::npos; }
void put_file(const std::string& path, const std::string& txt) { FILE* f = std::fopen(path.c_str(), "wb"); std::fwrite(txt.data(), 1, txt.size(), f); std::fclose(f); }
struct Env {   // a set of environment variables that the destructor removes
    std::vector<std::string> keys;
    void set(const char* k, const char* v) { setenv(k, v, 1); keys.push_back(k); }
    ~Env() { for (const std::string& k : keys) unsetenv(k.c_str()); }
};
struct Facts {
    strata_oc_facts f;
    Facts() { strata_oc_facts_init(&f); }
    ~Facts() { strata_oc_facts_free(&f); }
    void s(const char* k, const char* v) { strata_oc_set(&f, k, v); }
    void n(const char* k, long long v) { strata_oc_set_ll(&f, k, v); }
};
// A child process: runs fn, its stderr goes to a file; returns the exit code, the text in *err.
template <class F>
int child(F fn, std::string* err) {
    const std::string path = g_tmp + "/child_err.txt";
    std::fflush(stdout);   // the child may flush stdout when it exits (strata_one_fatal_exit): the buffer must be empty before the fork
    const pid_t pid = fork();
    if (pid == 0) {
        std::FILE* f = std::freopen(path.c_str(), "wb", stderr);
        if (f == nullptr) _exit(99);
        fn();
        std::fflush(stderr);
        _exit(0);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    FILE* f = std::fopen(path.c_str(), "rb");
    std::string s;
    if (f != nullptr) { s = slurp(f); std::fclose(f); }
    if (err != nullptr) *err = s;
    return WIFEXITED(st) ? WEXITSTATUS(st) : 100;
}

// ---- the dims --------------------------------------------------------------------------------------------------------------------------------------------
qwen4::TrunkDims toy_dims() {   // 8 trunk layers (QSA at 3 and 7), 1 MTP block
    qwen4::TrunkDims d;
    d.num_hidden_layers = 9; d.drafter_layers = 1; d.n_trunk = 8; d.hidden = 256; d.hc_count = 2; d.hc_low_rank = 3; d.full_attn_interval = 4;
    d.attn_heads = 2; d.attn_kv_heads = 1; d.attn_key_len = 16; d.attn_value_len = 16; d.idx_heads = 2; d.idx_key_len = 8; d.idx_top_k = 4;
    d.n_routed = 4; d.n_used = 2; d.ffn = 256; d.ffn_shared = 32; d.vocab = 40; d.rope_dim = 8; d.m_forest_cap = 16;
    d.ssm_state = 8; d.ssm_groups = 2; d.ssm_rank = 4; d.ssm_inner = 32; d.ssm_conv = 4; d.rms_eps = 1e-6;
    return d;
}
qwen4::TrunkDims real_dims() {   // the order of size of the real model (the numbers are in this TEST only; the code under test reads dims)
    qwen4::TrunkDims d = toy_dims();
    d.num_hidden_layers = 41; d.n_trunk = 40; d.hidden = 2048; d.hc_count = 4; d.attn_heads = 16; d.attn_kv_heads = 2; d.attn_key_len = 256; d.attn_value_len = 256;
    d.idx_heads = 4; d.idx_key_len = 128; d.idx_top_k = 2048; d.vocab = 248044; d.m_forest_cap = 45;
    return d;
}
}  // namespace

// ============================================================================ case 1 ==========================================================================
static void case1() {
    Env env;
    env.set("STRATA_ONE_ALIAS", g_alias.c_str());
    env.set("STRATA_ONE_DRAFTER", "mtp-q4");
    const std::string prof = g_tmp + "/c1_profile.txt";
    put_file(prof,
        "FORM|one-profile-1\n"
        "FAMILY|flat-moe|m.n_routed_experts>0\n"
        "SET|STRATA_ONE_DRAFT_NODES|5|m.drafter.layers>0,m.arch=qwen4exp,r.parallel<=1,r.ctx<=8192|row A (d = 4)\n"
        "SET|STRATA_ONE_DRAFT_NODES|4|m.drafter.layers>0,m.arch=qwen4exp,r.parallel<=1,r.ctx<=131072|row B (d = 3)\n"
        "SET|STRATA_ONE_DRAFT_NODES|3|m.drafter.layers>0,m.arch=qwen4exp,r.parallel<=4,r.ctx<=32768|row C (d = 2)\n"
        "SET|STRATA_ONE_DRAFT_NODES|2|m.drafter.layers>0,m.arch=qwen4exp,r.parallel<=9,r.ctx<=131072|row D (d = 1)\n");
    Facts f;
    f.s("m.arch", "qwen4exp"); f.n("m.drafter.layers", 1); f.n("m.n_routed_experts", 256);
    f.n("pair.reserve_fallback_mib", 200);   // INT-17 merge (U-B3b-5 + U-ADAPT-CORE): strict resolve needs a reserve row
    FILE* log = std::tmpfile();
    struct Step { int S; long long C; int d_fit; int want; };
    const Step steps[] = {{1, 8192, 8, 5}, {1, 131072, 8, 4}, {4, 32768, 8, 3}, {9, 131072, 8, 2}, {1, 8192, 8, 5}};
    bool all = true;
    for (const Step& st : steps) {
        int nodes = -1;
        const int rc = strata_dr_resolve_nodes_live(&f.f, prof.c_str(), st.S, st.C, st.d_fit, &nodes, log);
        const bool ok = rc == 0 && nodes == st.want;
        if (!ok) std::printf("   step (%d, %lld): rc %d nodes %d, want %d\n", st.S, st.C, rc, nodes, st.want);
        all = all && ok;
    }
    CHECK(all, "the live depth follows the transitions (1, 8K) -> (1, 128K) -> (4, 32K) -> (9, 128K) -> (1, 8K): nodes 5, 4, 3, 2, 5 (rows of the profile, no recompile)");
    CHECK(strata_oc_get(&f.f, "r.parallel") != nullptr && std::string(strata_oc_get(&f.f, "r.parallel")) == "1" && std::string(strata_oc_get(&f.f, "r.ctx")) == "8192", "the facts r.parallel and r.ctx hold the last regime");
    int nodes = -1;
    CHECK(strata_dr_resolve_nodes_live(&f.f, prof.c_str(), 1, 8192, 2, &nodes, log) == 0 && nodes == 3, "the row (5 nodes, d = 4) is clamped to the card room d_fit = 2: 3 nodes");
    CHECK(strata_dr_resolve_nodes_live(&f.f, prof.c_str(), 1, 8192, 0, &nodes, log) == 0 && nodes == 1, "d_fit = 0: 1 node (no draft)");
    const std::string text = slurp(log);
    CHECK(has(text, "\"tp\":\"NODES\",\"src\":\"profile\",\"parallel\":4,\"ctx\":32768,\"row_nodes\":3,\"d_fit\":8,\"nodes\":3,\"clamped\":0") && has(text, "\"row_nodes\":5,\"d_fit\":2,\"nodes\":3,\"clamped\":1"),
          "the [one-drafter] NODES record names the source, the regime, the row, d_fit and the clamp");
    // outside every row: no data (rc 1) without the strict lane, the fault line with it
    CHECK(strata_dr_resolve_nodes_live(&f.f, prof.c_str(), 9, 262144, 8, &nodes, log) == 1, "no row holds for (9, 256K) and the strict lane is off: rc 1 (the engine limit stands)");
    {
        FILE* l2 = std::tmpfile();
        Env e2;
        e2.set("STRATA_ONE_STRICT", "1");
        const int rc = strata_dr_resolve_nodes_live(&f.f, prof.c_str(), 9, 262144, 8, &nodes, l2);
        const std::string t2 = slurp(l2);
        CHECK(rc == -1 && has(t2, "[one-fault] one-drafter: missing or invalid STRATA_ONE_DRAFT_NODES row for (r.parallel=9, r.ctx=262144): stop (exit 2)"), "STRATA_ONE_STRICT=1 and no row: the [one-fault] line of the design, rc -1");
        std::fclose(l2);
    }
    // user value wins; a bad one is a fault
    {
        Env e3;
        e3.set("STRATA_ONE_DRAFT_NODES", "3");
        CHECK(strata_dr_resolve_nodes_live(&f.f, prof.c_str(), 1, 8192, 8, &nodes, log) == 0 && nodes == 3, "the user value STRATA_ONE_DRAFT_NODES=3 wins over the profile row (5)");
        unsetenv("STRATA_ONE_DRAFT_NODES");
        e3.set("STRATA_ONE_DRAFT_NODES", "65");
        FILE* l4 = std::tmpfile();
        CHECK(strata_dr_resolve_nodes_live(&f.f, prof.c_str(), 1, 8192, 8, &nodes, l4) == -1 && has(slurp(l4), "STRATA_ONE_DRAFT_NODES=\"65\" is not in 1..64"), "the user value 65 is a fault (1..STRATA_DR_MAX_TREE)");
        std::fclose(l4);
    }
    // the table (CS2) when no row holds
    {
        Facts g;
        g.s("m.arch", "qwen4exp"); g.n("m.drafter.layers", 1);
        g.s("pair.draft.depth_table", "1:8192:4,1:131072:3,4:32768:2,9:131072:1");
        bool ok = true;
        const Step ts[] = {{1, 8192, 8, 5}, {1, 100000, 8, 4}, {3, 20000, 8, 3}, {9, 131072, 8, 2}};
        for (const Step& st : ts) ok = ok && strata_dr_resolve_nodes_live(&g.f, nullptr, st.S, st.C, st.d_fit, &nodes, log) == 0 && nodes == st.want;
        CHECK(ok, "pair.draft.depth_table gives the depth when there is no profile: the first entry with S <= N_hi and C <= C_hi");
        int none = 0;
        CHECK(strata_dr_resolve_nodes_live(&g.f, nullptr, 9, 262144, 8, &none, log) == 1, "the table has no entry for (9, 256K): rc 1");
        g.s("pair.draft.depth_table", "1:8192:4,oops");
        FILE* l5 = std::tmpfile();
        CHECK(strata_dr_resolve_nodes_live(&g.f, nullptr, 1, 8192, 8, &none, l5) == -1 && has(slurp(l5), "pair.draft.depth_table \"1:8192:4,oops\" is not a list of N_hi:C_hi:d entries"), "a bad table is a fault");
        g.s("pair.draft.depth_table", "1:8192:64");
        CHECK(strata_dr_resolve_nodes_live(&g.f, nullptr, 1, 8192, 8, &none, l5) == -1, "an entry with 1 + d above STRATA_DR_MAX_TREE is a fault");
        std::fclose(l5);
        // a row beats the table
        g.s("pair.draft.depth_table", "1:8192:1");
        CHECK(strata_dr_resolve_nodes_live(&g.f, prof.c_str(), 1, 8192, 8, &none, log) == 0 && none == 5, "a profile row wins over pair.draft.depth_table");
    }
    // the profile does not resolve: the fault carries the reason
    {
        const std::string bad = g_tmp + "/c1_bad_profile.txt";
        put_file(bad, "FORM|not-a-form\n");
        FILE* l6 = std::tmpfile();
        Facts g;
        g.s("m.arch", "qwen4exp");
        const int rc = strata_dr_resolve_nodes_live(&g.f, bad.c_str(), 1, 8192, 8, &nodes, l6);
        const std::string t6 = slurp(l6);
        CHECK(rc == -1 && has(t6, "does not resolve for (r.parallel=1, r.ctx=8192)"), "a profile that does not resolve is a fault with the resolver's line first");
        std::fclose(l6);
    }
    // a drafter that is off: 1 node
    {
        unsetenv("STRATA_ONE_DRAFTER");
        CHECK(strata_dr_resolve_nodes_live(&f.f, prof.c_str(), 4, 32768, 8, &nodes, log) == 0 && nodes == 1, "STRATA_ONE_DRAFTER unset: 1 node, rc 0 (the parent path)");
        setenv("STRATA_ONE_DRAFTER", "mtp-q4", 1);
    }
    // the shipped rows
    {
        Facts r;
        r.s("m.arch", "qwen4exp"); r.n("m.drafter.layers", 1); r.n("m.n_routed_experts", 256);
        r.s("pair.lane.row", "1"); r.s("pair.lane.ref_bytes", "1");   // the rows of the lane that the shipped profile reads (a real run has the pair file)
        bool ok = true;
        const Step ts[] = {{1, 8192, 8, 4}, {1, 131072, 8, 4}, {4, 32768, 8, 4}, {9, 131072, 8, 4}, {1, 131073, 8, 4}, {1, 262144, 8, 4}, {9, 409600, 8, 4}};
        for (const Step& st : ts) ok = ok && strata_dr_resolve_nodes_live(&r.f, g_profile.c_str(), st.S, st.C, st.d_fit, &nodes, log) == 0 && nodes == st.want;
        if (!ok) { FILE* dl = std::tmpfile(); strata_dr_resolve_nodes_live(&r.f, g_profile.c_str(), 1, 8192, 8, &nodes, dl); std::printf("   %s", slurp(dl).c_str()); std::fclose(dl); }
        CHECK(ok, "the shipped one-profile.txt: the provisional rows (ISTA default d = 3) give 4 nodes for N <= 9 and C <= 400K (C = 131073, 262144, 409600 included)");
        CHECK(strata_dr_resolve_nodes_live(&r.f, g_profile.c_str(), 10, 8192, 8, &nodes, log) == 1 && strata_dr_resolve_nodes_live(&r.f, g_profile.c_str(), 1, 409601, 8, &nodes, log) == 1,
              "the shipped rows hold no further: (10 slots) and (C = 409601) have no row");
        Facts other;   // a model that is not qwen4exp is not touched by the row
        other.s("m.arch", "inkling2"); other.n("m.drafter.layers", 1); other.n("m.n_routed_experts", 256);
        other.s("pair.lane.row", "1"); other.s("pair.lane.ref_bytes", "1");
        CHECK(strata_dr_resolve_nodes_live(&other.f, g_profile.c_str(), 1, 8192, 8, &nodes, log) == 1, "the shipped row names m.arch = qwen4exp: another model gets no row");
    }
    // the KIND row of the alias file
    {
        const strata_dr_kind* k = strata_dr_kind_find("mtp-q4");
        CHECK(k != nullptr && k->supported == 1 && k->needs_file == 0 && std::string(k->containers) == "gguf", "the KIND row mtp-q4 (gguf, needs no file, supported) is in one-alias.txt");
        strata_dr_cfg cfg;
        FILE* l7 = std::tmpfile();
        CHECK(strata_dr_cfg_load(&cfg, l7) == 0 && cfg.active == 1 && cfg.n_kinds == 1 && std::string(cfg.kinds[0]) == "mtp-q4", "STRATA_ONE_DRAFTER=mtp-q4 loads (the kind is known)");
        std::fclose(l7);
    }
    std::fclose(log);
}

// ============================================================================ case 4 (the binding and the order of a segment) ================================
namespace {
struct Kv { std::string key; uint32_t type; std::vector<uint8_t> val; };
struct Tn { std::string name; std::vector<uint64_t> shape; uint32_t type; std::vector<uint8_t> data; };
void put32(std::vector<uint8_t>& b, uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back((uint8_t) (v >> (8 * i))); }
void put64(std::vector<uint8_t>& b, uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back((uint8_t) (v >> (8 * i))); }
void putstr(std::vector<uint8_t>& b, const std::string& s) { put64(b, s.size()); b.insert(b.end(), s.begin(), s.end()); }
Kv kv_u32(const std::string& k, uint32_t v) { Kv e{k, 4, {}}; put32(e.val, v); return e; }
Kv kv_f32(const std::string& k, float v) { Kv e{k, 6, {}}; uint32_t u; std::memcpy(&u, &v, 4); put32(e.val, u); return e; }
Kv kv_str(const std::string& k, const std::string& v) { Kv e{k, 8, {}}; putstr(e.val, v); return e; }
Kv kv_arr_u32(const std::string& k, const std::vector<uint32_t>& v) { Kv e{k, 9, {}}; put32(e.val, 4); put64(e.val, v.size()); for (uint32_t x : v) put32(e.val, x); return e; }
Kv kv_arr_str(const std::string& k, int n) { Kv e{k, 9, {}}; put32(e.val, 8); put64(e.val, (uint64_t) n); for (int i = 0; i < n; ++i) putstr(e.val, "t" + std::to_string(i)); return e; }
bool write_gguf(const std::string& path, const std::vector<Kv>& kvs, const std::vector<Tn>& tns) {
    std::vector<uint8_t> h = {'G', 'G', 'U', 'F'};
    put32(h, 3); put64(h, tns.size()); put64(h, kvs.size());
    for (const Kv& k : kvs) { putstr(h, k.key); put32(h, k.type); h.insert(h.end(), k.val.begin(), k.val.end()); }
    uint64_t off = 0;
    for (const Tn& t : tns) {
        putstr(h, t.name); put32(h, (uint32_t) t.shape.size());
        for (uint64_t d : t.shape) put64(h, d);
        put32(h, t.type); put64(h, off);
        off += (t.data.size() + 31) / 32 * 32;
    }
    while (h.size() % 32 != 0) h.push_back(0);
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return false;
    std::fwrite(h.data(), 1, h.size(), f);
    for (const Tn& t : tns) {
        std::fwrite(t.data.data(), 1, t.data.size(), f);
        const size_t pad = (32 - t.data.size() % 32) % 32;
        const std::vector<uint8_t> z(pad, 0);
        if (pad != 0) std::fwrite(z.data(), 1, pad, f);
    }
    return std::fclose(f) == 0;
}
constexpr uint32_t T_F32 = 0, T_F16 = 1, T_IQ3_XXS = 18, T_IQ2_S = 22, T_BF16 = 30;
uint64_t row_b(uint32_t type, uint64_t ne0) {
    switch (type) {
    case T_F32: return ne0 * 4;
    case T_F16: return ne0 * 2;
    case T_BF16: return ne0 * 2;
    case T_IQ3_XXS: return ne0 / 256 * 98;
    case T_IQ2_S: return ne0 / 256 * 82;
    }
    return 0;
}
Tn tn2(const std::string& name, uint64_t ne0, uint64_t rows, uint32_t type) { Tn t{name, {ne0, rows}, type, {}}; t.data.assign(row_b(type, ne0) * rows, 0x11); return t; }
Tn tn1(const std::string& name, uint64_t ne0, uint32_t type) { Tn t{name, {ne0}, type, {}}; t.data.assign(row_b(type, ne0), 0x11); return t; }
Tn tn3(const std::string& name, uint64_t ne0, uint64_t ne1, uint64_t E, uint32_t type) { Tn t{name, {ne0, ne1, E}, type, {}}; t.data.assign(row_b(type, ne0) * ne1 * E, 0x22); return t; }
struct ToyM {
    uint32_t layers = 5, drafter = 1, hidden = 256, heads = 2, kvh = 1, kl = 16, vl = 16, idx_heads = 2, idx_len = 8, top_k = 4, E = 4, used = 2, ff = 256, ffsh = 32;
    uint32_t rope = 8, hc = 2, lr = 3, state = 8, group = 2, rank = 4, conv = 4, interval = 2, vocab = 40;
    uint32_t Q() const { return heads * kl; }
};
std::vector<Kv> toy_kvs(const ToyM& m) {
    const std::string a = "toyarch.";
    return {kv_str("general.architecture", "toyarch"), kv_str("general.name", "toy"), kv_u32(a + "block_count", m.layers), kv_u32(a + "embedding_length", m.hidden),
        kv_u32(a + "embedding_length_per_layer_input", 32), kv_u32(a + "context_length", 4096), kv_u32(a + "attention.head_count", m.heads), kv_u32(a + "attention.head_count_kv", m.kvh),
        kv_u32(a + "attention.key_length", m.kl), kv_u32(a + "attention.value_length", m.vl), kv_f32(a + "attention.layer_norm_rms_epsilon", 1e-5f), kv_u32(a + "attention.indexer.head_count", m.idx_heads),
        kv_u32(a + "attention.indexer.key_length", m.idx_len), kv_u32(a + "attention.indexer.top_k", m.top_k), kv_u32(a + "expert_count", m.E), kv_u32(a + "expert_used_count", m.used),
        kv_u32(a + "expert_feed_forward_length", m.ff), kv_u32(a + "expert_shared_feed_forward_length", m.ffsh), kv_u32(a + "rope.dimension_count", m.rope), kv_f32(a + "rope.freq_base", 10000.0f),
        kv_u32(a + "nextn_predict_layers", m.drafter), kv_u32(a + "ple.conv_kernel", 3), kv_u32(a + "ple.eos_token_id", 7), kv_u32(a + "ple.heads_per_ngram", 2), kv_u32(a + "ple.image_token_id", 9),
        kv_u32(a + "ple.ngram_size", 2), kv_arr_u32(a + "ple.layers", {1}), kv_u32(a + "hyper_connection.count", m.hc), kv_u32(a + "hyper_connection.low_rank", m.lr), kv_arr_u32(a + "rope.dimension_sections", {2, 1, 1, 0}),
        kv_u32(a + "ssm.conv_kernel", m.conv), kv_u32(a + "ssm.group_count", m.group), kv_u32(a + "ssm.inner_size", m.state * m.rank), kv_u32(a + "ssm.state_size", m.state),
        kv_u32(a + "ssm.time_step_rank", m.rank), kv_u32(a + "full_attention_interval", m.interval), kv_arr_str("tokenizer.ggml.tokens", (int) m.vocab)};
}
// the 30 tensors of blk.<n_trunk> and the tensors outside the blocks
std::vector<Tn> toy_tensors(const ToyM& m, const std::string& drop, uint32_t head_type) {
    std::vector<Tn> t;
    t.push_back(tn2("token_embd.weight", m.hidden, m.vocab, T_BF16));
    t.push_back(tn2("output.weight", m.hidden, m.vocab, T_BF16));
    t.push_back(tn1("output_norm.weight", m.hidden, T_F32));
    for (uint32_t il = 0; il + m.drafter < m.layers; ++il) t.push_back(tn1("blk." + std::to_string(il) + ".dummy.weight", 8, T_F32));   // the loader wants a tensor in each trunk block (the trunk tensors are not bound here)
    const std::string b = "blk." + std::to_string(m.layers - m.drafter) + ".";
    const uint64_t hcd = (uint64_t) m.hc * m.hidden;
    for (const char* h : {"hc_attn_", "hc_ffn_"}) {
        t.push_back(tn1(b + h + "norm.weight", hcd, T_F32));
        t.push_back(tn2(b + h + "up.weight", m.lr, hcd, T_BF16));
        t.push_back(tn2(b + h + "down_inject.weight", hcd, m.lr + m.hc, T_BF16));
    }
    t.push_back(tn2(b + "attn_q.weight", m.hidden, 2 * m.Q(), T_BF16));
    t.push_back(tn2(b + "attn_k.weight", m.hidden, m.kvh * m.kl, T_BF16));
    t.push_back(tn2(b + "attn_v.weight", m.hidden, m.kvh * m.vl, T_BF16));
    t.push_back(tn1(b + "attn_q_norm.weight", m.kl, T_F32));
    t.push_back(tn1(b + "attn_k_norm.weight", m.kl, T_F32));
    t.push_back(tn2(b + "attn_output.weight", m.Q(), m.hidden, T_BF16));
    t.push_back(tn2(b + "indexer.q_proj.weight", m.hidden, m.idx_heads * m.idx_len, T_BF16));
    t.push_back(tn2(b + "indexer.k_proj.weight", m.hidden, m.idx_len, T_BF16));
    t.push_back(tn1(b + "indexer.q_norm.weight", m.idx_len, T_F32));
    t.push_back(tn1(b + "indexer.k_norm.weight", m.idx_len, T_F32));
    t.push_back(tn2(b + "ffn_gate_inp.weight", m.hidden, m.E, T_BF16));
    t.push_back(tn2(b + "ffn_gate_inp_shexp.weight", m.hidden, 1, T_BF16));
    t.push_back(tn2(b + "ffn_gate_shexp.weight", m.hidden, m.ffsh, T_BF16));
    t.push_back(tn2(b + "ffn_up_shexp.weight", m.hidden, m.ffsh, T_BF16));
    t.push_back(tn2(b + "ffn_down_shexp.weight", m.ffsh, m.hidden, T_BF16));
    t.push_back(tn3(b + "ffn_gate_exps.weight", m.hidden, m.ff, m.E, T_IQ3_XXS));
    t.push_back(tn3(b + "ffn_up_exps.weight", m.hidden, m.ff, m.E, T_IQ3_XXS));
    t.push_back(tn3(b + "ffn_down_exps.weight", m.ff, m.hidden, m.E, T_IQ2_S));
    t.push_back(tn2(b + "nextn.eh_proj.weight", 2 * m.hidden, m.hidden, T_BF16));
    t.push_back(tn1(b + "nextn.enorm.weight", m.hidden, T_F32));
    t.push_back(tn1(b + "nextn.hnorm.weight", hcd, T_F32));
    t.push_back(tn1(b + "nextn.hc_head_norm.weight", hcd, T_F32));
    t.push_back(tn2(b + "nextn.hc_head_down.weight", hcd, m.lr, head_type));
    t.push_back(tn2(b + "nextn.hc_head_up.weight", m.lr, hcd, T_BF16));
    if (!drop.empty()) t.erase(std::remove_if(t.begin(), t.end(), [&](const Tn& x) { return x.name == drop; }), t.end());
    return t;
}
const qwen4::Resolver kHostResolver = [](const qwen4::ld::OneTensorDesc& t) -> const void* { return t.data; };
const qwen4::TypeOk kAnyType = [](int) { return true; };

// a recording TrunkOps (no arithmetic): the order of the calls of one MTP segment
struct RecOps : qwen4::TrunkOps {
    std::vector<std::string> log;
    std::map<std::string, std::vector<int>> shapes;
    void begin_step(int n, int32_t pos, int64_t p0) override { log.push_back("begin:" + std::to_string(n) + "@" + std::to_string(pos) + "/" + std::to_string((long long) p0)); }
    void matmul(const qwen4::Wt& w, const float*, float*, int n) override { log.push_back("mm:" + w.name); shapes[w.name] = {(int) w.n_in, (int) w.n_out, n}; }
    void copy_rows(float*, int64_t, const float*, int64_t, int rows, int cols) override { log.push_back("copy:" + std::to_string(rows) + "x" + std::to_string(cols)); }
    void norm_rope(const float*, int, const qwen4::Wt& g, float*, int, int, int) override { log.push_back("nr:" + g.name); }
    void gate_mul(float*, int64_t, const float*, int64_t, int, int) override { log.push_back("gate"); }
    void hc_read(const qwen4::HcArgs& a) override { log.push_back(std::string("hc_read") + (a.w_inject == nullptr ? "(head)" : "")); }
    void hc_write(float*, const float*, const float*, int, int, int) override { log.push_back("hc_write"); }
    void kv_append(int qi, const float*, const float*, int, int32_t) override { log.push_back("kv:" + std::to_string(qi)); }
    void qsa_attention(int qi, const qwen4::QsaIo&) override { log.push_back("qsa:" + std::to_string(qi)); }
    bool gdn_verify_seen = false;
    void gdn_step(int gi, const qwen4::GdnIo& io) override { log.push_back("gdn:" + std::to_string(gi)); gdn_verify_seen = io.verify; }
    void set_window_verify(bool v) override { log.push_back(std::string("verify:") + (v ? "1" : "0")); }
    void window_commit(int n) override { log.push_back("commit:" + std::to_string(n)); }
    void router_topk(const float*, int32_t*, float*, int) override { log.push_back("router"); }
    void swiglu(const float*, const float*, float*, int64_t) override { log.push_back("swiglu"); }
    void row_sigmoid_scale(float*, int, const float*, int) override { log.push_back("rowscale"); }
    void moe_combine(const float*, const float*, const float*, float*, int) override { log.push_back("combine"); }
    void ple_gather(const int32_t*, const int32_t*, int, int, float*) override { log.push_back("ple_gather"); }
    void ple_postops(int, const qwen4::PleIo&) override { log.push_back("ple"); }
};
struct RecMoe : qwen4::MoeRunner {
    std::vector<std::string>* log = nullptr;
    bool run(int il, int, const float*, const int32_t*, const float*, float*, std::string*) override { log->push_back("moe:" + std::to_string(il)); return true; }
};
struct RecPrims : qwen4::MtpPrims {
    std::vector<std::string>* log = nullptr;
    int32_t tok = 17;
    bool bind_slot(int slot, std::string*) override { log->push_back("bind:" + std::to_string(slot)); return true; }
    bool embed(const int32_t* t, int n, float*, std::string*) override { std::string s = "embed:"; for (int i = 0; i < n; ++i) s += std::to_string(t[i]) + (i + 1 < n ? "," : ""); log->push_back(s); return true; }
    void rms_norm_streams(const float*, const qwen4::Wt& g, float*, int rows, int streams, int width) override { log->push_back("rms:" + g.name + ":" + std::to_string(rows) + "x" + std::to_string(streams) + "x" + std::to_string(width)); }
    void concat(const float*, const float*, float*, int rows, int streams, int hidden) override { log->push_back("concat:" + std::to_string(rows) + "x" + std::to_string(streams) + "x" + std::to_string(hidden)); }
    void argmax(const float*, int rows, int cols, int32_t* out) override { log->push_back("argmax:" + std::to_string(rows) + "x" + std::to_string(cols)); out[0] = tok; }
};
// The recording ops of the card ops (CudaTrunkOps): the flag verify_window (set_window_verify, qwen4_trunk_ops.cu:326) and the fault of qsa_attention (:295-296): a QSA layer without an
// indexer snapshot buffer (the MTP block: qwen4_family_step.cu:351) must not run while the flag is on.
struct FlagOps : RecOps {
    bool wv = false;                 // verify_window
    int mtp_qsa = -1;                // the QSA layer without a snapshot buffer
    int mtp_qsa_calls = 0;
    std::vector<std::string> faults;
    void set_window_verify(bool v) override { wv = v; RecOps::set_window_verify(v); }
    void qsa_attention(int qi, const qwen4::QsaIo& io) override {
        RecOps::qsa_attention(qi, io);
        if (qi != mtp_qsa) return;
        ++mtp_qsa_calls;
        if (wv) faults.push_back("QSA layer " + std::to_string(qi) + " has no indexer snapshot buffer, but the step is a verify window");
    }
};
}  // namespace

static void case4() {
    ToyM m;
    std::string why;
    const std::string p = g_tmp + "/toy_mtp.gguf";
    if (!write_gguf(p, toy_kvs(m), toy_tensors(m, "", T_BF16))) { CHECK(false, "write the toy model"); return; }
    qwen4::Qwen4Loader L;
    qwen4::TrunkDims d;
    if (!L.open({p}, &why) || !qwen4::trunk_dims_from_facts(L.facts(), 6, d, &why)) { std::printf("   load: %s\n", why.c_str()); CHECK(false, "the toy model loads"); return; }
    CHECK(d.n_trunk == 4 && d.drafter_layers == 1, "the toy model: 4 trunk layers and 1 MTP block (blk.4)");
    qwen4::MtpW w;
    CHECK(qwen4::bind_mtp(L, d, kHostResolver, kAnyType, &w, &why), "bind_mtp binds the 30 tensors of blk.<n_trunk>");
    const qwen4::QsaW& q = w.layer.q;
    CHECK(w.layer.qsa && q.wq.name == "blk.4.attn_q.weight" && q.wq.n_in == 256 && q.wq.n_out == 2 * 32 && q.wk.n_out == 16 && q.wv.n_out == 16 && !q.qkv_gate.ok(), "the MTP block has the separate attn_q (with the gate: 2 x heads x key_length rows), attn_k, attn_v and no merged tensor");
    CHECK(w.h.eh_proj.n_in == 512 && w.h.eh_proj.n_out == 256 && w.h.enorm.n_out == 1 && w.h.enorm.n_in == 256 && w.h.hnorm.n_in == 2 * 256 && w.h.hc_head_down.n_in == 512 && w.h.hc_head_down.n_out == 3 &&
          w.h.hc_head_up.n_in == 3 && w.h.hc_head_up.n_out == 512, "the nextn shapes come from the dims: eh_proj [2 x hidden -> hidden], enorm [hidden], hnorm [hc x hidden], hc_head_down [hc_dim -> low_rank], hc_head_up [low_rank -> hc_dim]");
    // faults name the tensor
    {
        qwen4::Qwen4Loader L2;
        write_gguf(g_tmp + "/toy_mtp_drop.gguf", toy_kvs(m), toy_tensors(m, "blk.4.nextn.eh_proj.weight", T_BF16));
        qwen4::TrunkDims d2; qwen4::MtpW w2;
        L2.open({g_tmp + "/toy_mtp_drop.gguf"}, &why);
        qwen4::trunk_dims_from_facts(L2.facts(), 6, d2, &why);
        CHECK(!qwen4::bind_mtp(L2, d2, kHostResolver, kAnyType, &w2, &why) && has(why, "blk.4.nextn.eh_proj.weight"), "a missing tensor is a fault that names it");
        qwen4::Qwen4Loader L3;
        write_gguf(g_tmp + "/toy_mtp_type.gguf", toy_kvs(m), toy_tensors(m, "", T_F32));
        qwen4::TrunkDims d3; qwen4::MtpW w3;
        L3.open({g_tmp + "/toy_mtp_type.gguf"}, &why);
        qwen4::trunk_dims_from_facts(L3.facts(), 6, d3, &why);
        CHECK(!qwen4::bind_mtp(L3, d3, kHostResolver, kAnyType, &w3, &why) && has(why, "nextn.hc_head_down.weight") && has(why, "BF16"), "a head tensor of the wrong type is a fault that names it");
        qwen4::TrunkDims d4 = d; d4.drafter_layers = 2;
        CHECK(!qwen4::mtp_dims_ok(d4, &why) && has(why, "m.drafter.layers"), "m.drafter.layers != 1 is refused");
    }
    // the order of one segment of 2 rows
    {
        RecOps ops;
        RecMoe moe; moe.log = &ops.log;
        RecPrims prims; prims.log = &ops.log;
        qwen4::MtpBufs b;
        std::vector<float> mem(1 << 16, 0.0f);
        b.emb = mem.data(); b.emb_n = b.emb + 100; b.hprev = b.emb_n + 100; b.hprev_n = b.hprev + 100; b.cat = b.hprev_n + 100; b.mixed_n = b.cat + 100; b.logits = b.mixed_n + 100;
        b.tap_win = b.logits + 100; b.chain = b.tap_win + 4000; b.prev = b.chain + 100; b.zero = b.prev + 100;
        const int rows_cap = 4;
        std::vector<float> hs((size_t) 1 << 15);
        qwen4::HookScratch s = qwen4::hook_scratch_carve(qwen4::mtp_block_dims(d, rows_cap), hs.data());
        qwen4::HcBufs hc;
        std::vector<float> R(4096), xn(4096), lo(256), inj(64), mixed(4096);
        hc.R = R.data(); hc.xn = xn.data(); hc.lo = lo.data(); hc.inject = inj.data(); hc.mixed = mixed.data();
        qwen4::Wt out_norm, head;
        out_norm.p = (const void*) 1; out_norm.name = "output_norm.weight"; out_norm.n_in = 256; out_norm.n_out = 1; out_norm.type = qwen4::kTypeF32;
        head.p = (const void*) 1; head.name = "output.weight"; head.n_in = 256; head.n_out = 40; head.type = qwen4::kTypeBf16;
        qwen4::MtpRunner run(d, rows_cap, 2, 4, ops, moe, prims, w, out_norm, head, b, s, hc);
        qwen4::MtpSeg sg;
        sg.slot = 1;
        for (int i = 0; i < 2; ++i) { qwen4::MtpRow r; r.slot = 1; r.pos = 10 + i; r.tok = 5 + i; r.tap_row = i == 0 ? qwen4::kTapPrev : 0; sg.rows.push_back(r); }
        std::vector<int32_t> nt;
        CHECK(run.run_batch({sg}, &nt, &why) && nt.size() == 1 && nt[0] == 17, "run_batch runs one segment and returns the greedy token");
        const std::vector<std::string> want = {"bind:1", "embed:5,6", "rms:blk.4.nextn.enorm.weight:2x1x256", "copy:1x512", "copy:1x512", "rms:blk.4.nextn.hnorm.weight:2x2x256", "concat:2x2x256", "mm:blk.4.nextn.eh_proj.weight", "verify:0",
            "begin:2@10/10", "hc_read", "mm:blk.4.attn_q.weight", "mm:blk.4.attn_k.weight", "mm:blk.4.attn_v.weight", "nr:blk.4.attn_q_norm.weight", "nr:blk.4.attn_k_norm.weight", "mm:blk.4.indexer.k_proj.weight",
            "mm:blk.4.indexer.q_proj.weight", "nr:blk.4.indexer.q_norm.weight", "kv:2", "qsa:2", "gate", "mm:blk.4.attn_output.weight", "hc_write", "hc_read", "mm:blk.4.ffn_gate_inp.weight", "router", "moe:4",
            "mm:blk.4.ffn_gate_shexp.weight", "mm:blk.4.ffn_up_shexp.weight", "swiglu", "mm:blk.4.ffn_down_shexp.weight", "mm:blk.4.ffn_gate_inp_shexp.weight", "rowscale", "combine", "hc_write",
            "copy:1x512", "hc_read(head)", "rms:output_norm.weight:1x1x256", "mm:output.weight", "argmax:1x40"};
        const bool same = ops.log == want;
        if (!same) { for (size_t i = 0; i < std::max(ops.log.size(), want.size()); ++i) std::printf("   [%zu] got %s | want %s\n", i, i < ops.log.size() ? ops.log[i].c_str() : "-", i < want.size() ? want[i].c_str() : "-"); }
        CHECK(same, "the order of one MTP segment: embed, enorm, the previous streams, hnorm, concat, eh_proj on each stream, the block (QSA at index n_qsa, MoE), the chain copy, the head, lm_head, argmax");
        CHECK(ops.shapes["blk.4.nextn.eh_proj.weight"] == std::vector<int>({512, 256, 4}) && ops.shapes["output.weight"] == std::vector<int>({256, 40, 1}), "eh_proj runs on n x hc = 4 rows, lm_head on 1 row (the last)");
        // a segment that needs no token skips the head
        ops.log.clear();
        sg.need_tok = false;
        nt.clear();
        CHECK(run.run_batch({sg}, &nt, &why) && nt[0] == -1 && std::find(ops.log.begin(), ops.log.end(), "mm:output.weight") == ops.log.end() && std::find(ops.log.begin(), ops.log.end(), "hc_read(head)") == ops.log.end(), "a KV-only segment skips the head and lm_head");
        // the verify mode of the hooks: set_verify tells the ops, and the GDN step of a layer gets GdnIo::verify (the verify half: the state is read, not written)
        {
            ops.log.clear();
            std::vector<qwen4::LayerW> tl((size_t) d.n_trunk);
            qwen4::LayerW& g0 = tl[0];
            g0.qsa = false;
            auto dummy = [](const char* n, int ni, int no) { qwen4::Wt w; w.p = (const void*) 1; w.name = n; w.n_in = ni; w.n_out = no; w.type = qwen4::kTypeF32; return w; };
            g0.hc_attn.norm = dummy("hn", 512, 1); g0.hc_attn.up = dummy("hu", 3, 512); g0.hc_attn.down = dummy("hd", 512, 3); g0.hc_attn.inject = dummy("hi", 512, 2);
            g0.g.qkv_gate = dummy("g.qkv", 256, 200); g0.g.out = dummy("g.out", 32, 256);
            g0.g.conv = dummy("g.conv", 4, 80); g0.g.dt = dummy("g.dt", 4, 1); g0.g.a = dummy("g.a", 4, 1); g0.g.norm = dummy("g.norm", 8, 1); g0.g.alpha = dummy("g.alpha", 256, 4); g0.g.beta = dummy("g.beta", 256, 4);
            std::vector<float> hs2((size_t) 1 << 15), R2(8192), xn2(8192), lo2(512), inj2(128), mixed2(8192);
            qwen4::HookScratch s2 = qwen4::hook_scratch_carve(d, hs2.data());
            qwen4::HcBufs hc2;
            hc2.R = R2.data(); hc2.xn = xn2.data(); hc2.lo = lo2.data(); hc2.inject = inj2.data(); hc2.mixed = mixed2.data();
            qwen4::Qwen4Hooks hk(d, ops, moe, tl, s2, hc2);
            hk.begin_step(2, 0, 0);
            CHECK(hk.attn_block(0, false, 2) && !ops.gdn_verify_seen, "the GDN step of an ordinary step has verify = false");
            hk.set_verify(true);
            CHECK(hk.verify() && std::find(ops.log.begin(), ops.log.end(), "verify:1") != ops.log.end(), "set_verify(true) tells the ops (set_window_verify)");
            hk.begin_step(2, 2, 2);
            CHECK(hk.attn_block(0, false, 2) && ops.gdn_verify_seen, "in a verify window the GDN step gets GdnIo::verify = true");
            hk.set_verify(false);
            ops.window_commit(1);
            CHECK(ops.log.back() == "commit:1" && !hk.verify(), "set_verify(false) ends the mode; window_commit(n_keep) reaches the ops");
        }
        ops.log.clear();
        // a bad segment
        qwen4::MtpSeg bad = sg; bad.rows[1].pos = 99;
        CHECK(!run.run_batch({bad}, &nt, &why) && has(why, "consecutive positions"), "the rows of a segment must be consecutive positions of one slot");
        qwen4::MtpSeg big = sg; big.rows.resize(5, sg.rows[0]);
        for (size_t i = 0; i < big.rows.size(); ++i) big.rows[i].pos = 10 + (int64_t) i;
        CHECK(!run.run_batch({big}, &nt, &why) && has(why, "1 .. 4"), "a segment above rows_cap is refused");
    }
}

// ============================================================================ case 6 (fix turn 1, review row 1) ===============================================
static void case6() {
    namespace K = strata::kernels;
    const qwen4::TrunkDims d = real_dims();
    std::string why;
    K::QsaShapes sh;   // the shapes of the real layer: 2 KV heads of 256 values (the test only; the code reads the dims)
    sh.n_head = 16; sh.n_head_kv = 2; sh.head_dim = 256; sh.page_size = 4; sh.idx_block = 4; sh.idx_dim = 128;
    // 1. the table against the kernel headers
    qwen4::KvParts p0, p1, p2, p3;
    CHECK(qwen4::kv_fmt_parts(d, 0, &p0, &why) && qwen4::kv_fmt_parts(d, 1, &p1, &why) && qwen4::kv_fmt_parts(d, 2, &p2, &why) && qwen4::kv_fmt_parts(d, 3, &p3, &why), "the table of the KV arrays holds the formats 0 to 3");
    CHECK(p0.n == 2 && p0.cell_bytes() == 2 * 2 * 256 * 2 && p1.n == 4 && p2.n == 4 && p3.n == 3, "format 0: K and V fp16 (2048 B for a cell of a layer); formats 1 and 2: 4 arrays; format 3: 3 arrays");
    CHECK((uint64_t) p1.cell_bytes() == K::kv_q8_bytes_per_cell(sh) && p1.cell_bytes() == p2.cell_bytes(), "format 1 and 2 take the bytes of kv_q8_bytes_per_cell (kv_q8.hpp:25): 1056 B");
    const uint64_t hyb = (uint64_t) sh.n_head_kv * sh.head_dim + (uint64_t) sh.n_head_kv * (sh.head_dim / K::KV_Q8_GROUP) * 2 + (uint64_t) sh.n_head_kv * K::kv_q4_bytes_per_head((int) sh.head_dim);
    CHECK((uint64_t) p3.cell_bytes() == hyb && p3.cell_bytes() == 816, "format 3 takes the bytes of the K8V4 pool of the core (src/core/layer.cpp:757-762: K codes + K scales + Q4_0 V): 816 B");
    CHECK(p1.cell_bytes() < p0.cell_bytes() && p3.cell_bytes() < p1.cell_bytes(), "each format is smaller than the one before");
    // 2. the pointer sets of the kernels: the mode that qsa_decode_attn.cu:1000 picks from them
    {
        auto mode = [](const K::QsaAttnPools& p) { return p.k_q4 != nullptr ? 2 : (p.k_q != nullptr && p.v_q4 != nullptr ? 3 : (p.k_q != nullptr ? 1 : 0)); };
        static char blob[8][16];
        void* arr[4] = {blob[0], blob[1], blob[2], blob[3]};
        int32_t pt = 0;
        const qwen4::KvParts* ps[4] = {&p0, &p1, &p2, &p3};
        const int want[4] = {0, 1, 1, 3};
        for (int f = 0; f < 4; ++f) {
            qwen4::QsaLayerState st; st.shapes = sh; st.page_table = &pt;
            qwen4::qsa_state_set_pools(&st, *ps[f], arr);
            const K::QsaAttnPools kp = qwen4::qsa_pools_of(st);
            bool right = false;
            if (f == 0) right = kp.k_pool == (uint16_t*) blob[0] && kp.v_pool == (uint16_t*) blob[1] && kp.k_q == nullptr;
            if (f == 1 || f == 2) right = kp.k_q == (int8_t*) blob[0] && kp.v_q == (int8_t*) blob[1] && kp.k_scale == (uint16_t*) blob[2] && kp.v_scale == (uint16_t*) blob[3] && kp.k_pool == nullptr && kp.v_q4 == nullptr;
            if (f == 3) right = kp.k_q == (int8_t*) blob[0] && kp.k_scale == (uint16_t*) blob[1] && kp.v_q4 == (uint8_t*) blob[2] && kp.v_q == nullptr && kp.v_scale == nullptr && kp.k_pool == nullptr;
            CHECK(right && mode(kp) == want[f] && kp.page_table == &pt && st.fmt == f && qwen4::qsa_state_pools_ok(st, &why), (std::string("format ") + std::to_string(f) + ": the arrays go to the pointer fields of the kernel (attention mode " + std::to_string(want[f]) + ")").c_str());
        }
        // a missing pointer, a head width that the format does not take, a format outside 0 .. 3
        qwen4::QsaLayerState a; a.shapes = sh; a.page_table = &pt;
        qwen4::qsa_state_set_pools(&a, p1, arr);
        a.v_scale = nullptr;
        CHECK(!qwen4::qsa_state_pools_ok(a, &why) && has(why, "k_q, v_q, k_scale and v_scale"), "a q8_0 layer without the V scales is refused with the names");
        qwen4::QsaLayerState b; b.shapes = sh; b.page_table = &pt;
        qwen4::qsa_state_set_pools(&b, p3, arr);
        b.shapes.head_dim = 128;
        CHECK(!qwen4::qsa_state_pools_ok(b, &why) && has(why, "256"), "a K8V4 layer with a head width of 128 is refused (the Hadamard rotation takes 256)");
        qwen4::QsaLayerState c; c.shapes = sh; c.page_table = &pt; c.fmt = 4;
        CHECK(!qwen4::qsa_state_pools_ok(c, &why), "a format outside 0 .. 3 is refused");
        qwen4::QsaLayerState e; e.shapes = sh; e.fmt = 0; e.k_pool = (uint16_t*) blob[0]; e.v_pool = (uint16_t*) blob[1];
        CHECK(!qwen4::qsa_state_pools_ok(e, &why) && has(why, "page table"), "a layer without a page table is refused");
    }
    // 3. a head width that the format does not take: the table refuses it with the name of the fact
    {
        qwen4::TrunkDims d128 = d; d128.attn_key_len = 128; d128.attn_value_len = 128;
        qwen4::KvParts px;
        CHECK(qwen4::kv_fmt_parts(d128, 1, &px, &why) && px.cell_bytes() == 2 * 128 * 2 + 2 * 2 * 2 * 2 && !qwen4::kv_fmt_parts(d128, 3, &px, &why) && has(why, "m.attn.key_length = 256"), "q8_0 takes a head width of 128 (multiple of 64); K8V4 does not (names m.attn.key_length)");
        qwen4::TrunkDims d96 = d; d96.attn_key_len = 96; d96.attn_value_len = 96;
        CHECK(!qwen4::kv_fmt_parts(d96, 1, &px, &why) && has(why, "multiple of 64") && qwen4::kv_fmt_parts(d96, 0, &px, &why), "q8_0 refuses a head width of 96; FP16 takes it");
        qwen4::TrunkDims dkv = d; dkv.attn_value_len = 128;
        CHECK(!qwen4::kv_fmt_parts(dkv, 1, &px, &why) && has(why, "key_length = m.attn.value_length") && qwen4::kv_fmt_parts(dkv, 0, &px, &why) && px.cell_bytes() == 2 * 2 * 256 + 2 * 2 * 128, "a quantised pool needs key length = value length; FP16 takes both");
        CHECK(!qwen4::kv_fmt_parts(d, 4, &px, &why) && !qwen4::kv_fmt_parts(d, -1, &px, &why), "a format outside 0 .. 3 has no table row");
    }
    // 4. the 1 + 8 regime of the design in the bytes of the card: 128K + 8 x 32K positions = 384K, q8_0 against FP16
    {
        const int64_t pos = 128 * 1024 + 8 * 32 * 1024;
        const qwen4::KvBytes f0 = qwen4::kv_bytes_per_pos(d, 0, 4), f1 = qwen4::kv_bytes_per_pos(d, 1, 4), f3 = qwen4::kv_bytes_per_pos(d, 3, 4);
        CHECK(f1.kv_pos_b * pos < f0.kv_pos_b * pos * 53 / 100 && f3.kv_pos_b * pos < f1.kv_pos_b * pos, "384K positions: the q8_0 KV is 52 % of the FP16 KV, the K8V4 KV is smaller again (the bytes that the card allocates)");
    }
}

// ============================================================================ case 7 (Q4-MTP-FIX, fault B) ====================================================================
// reviews/BOX-Q4ROWS-r0.md section 7.1. On the card the MTP block faulted at the first window: "QSA layer 10 has no indexer snapshot buffer, but the step is a verify window"
// (qwen4_trunk_ops.cu:296). The flag verify_window is set by BatchOps::enter for each trunk segment (qwen4_sched_batch.hpp:179, from Seg::verify). The MTP runner gets the SAME ops
// object (qwen4_family_step.cu:183-190: the batch ops and the MTP runner both hold *ops_), runs its block through it and did not set the flag: the flag of the last trunk verify step
// stayed on. The family gives the MTP block no indexer snapshot on purpose (qwen4_family_step.cu:351). FlagOps has the flag and that fault.
static void case7() {
    ToyM m;
    std::string why;
    const std::string p = g_tmp + "/toy_mtp7.gguf";
    if (!write_gguf(p, toy_kvs(m), toy_tensors(m, "", T_BF16))) { CHECK(false, "case 7: write the toy model"); return; }
    qwen4::Qwen4Loader L;
    qwen4::TrunkDims d;
    if (!L.open({p}, &why) || !qwen4::trunk_dims_from_facts(L.facts(), 6, d, &why)) { std::printf("   load: %s\n", why.c_str()); CHECK(false, "case 7: the toy model loads"); return; }
    qwen4::MtpW w;
    if (!qwen4::bind_mtp(L, d, kHostResolver, kAnyType, &w, &why)) { std::printf("   bind: %s\n", why.c_str()); CHECK(false, "case 7: bind_mtp"); return; }
    FlagOps ops;
    ops.mtp_qsa = 2;   // the MTP block is the QSA layer 2 of this toy (case 4: "kv:2", "qsa:2"); the trunk has 2 QSA layers (0 and 1), which have snapshot buffers
    RecMoe moe; moe.log = &ops.log;
    RecPrims prims; prims.log = &ops.log;
    qwen4::MtpBufs b;
    std::vector<float> mem(1 << 16, 0.0f);
    b.emb = mem.data(); b.emb_n = b.emb + 100; b.hprev = b.emb_n + 100; b.hprev_n = b.hprev + 100; b.cat = b.hprev_n + 100; b.mixed_n = b.cat + 100; b.logits = b.mixed_n + 100;
    b.tap_win = b.logits + 100; b.chain = b.tap_win + 4000; b.prev = b.chain + 100; b.zero = b.prev + 100;
    const int rows_cap = 4;
    std::vector<float> hs((size_t) 1 << 15);
    qwen4::HookScratch s = qwen4::hook_scratch_carve(qwen4::mtp_block_dims(d, rows_cap), hs.data());
    qwen4::HcBufs hc;
    std::vector<float> R(4096), xn(4096), lo(256), inj(64), mixed(4096);
    hc.R = R.data(); hc.xn = xn.data(); hc.lo = lo.data(); hc.inject = inj.data(); hc.mixed = mixed.data();
    qwen4::Wt out_norm, head;
    out_norm.p = (const void*) 1; out_norm.name = "output_norm.weight"; out_norm.n_in = 256; out_norm.n_out = 1; out_norm.type = qwen4::kTypeF32;
    head.p = (const void*) 1; head.name = "output.weight"; head.n_in = 256; head.n_out = 40; head.type = qwen4::kTypeBf16;
    // the wiring of qwen4_family_step.cu:183-190: the batch ops (the trunk) and the MTP runner on the SAME ops object
    qwen4::BatchOps bops(ops, d, [](int, std::string*) { return true; });
    qwen4::MtpRunner run(d, rows_cap, 2, 4, ops, moe, prims, w, out_norm, head, b, s, hc);
    auto seg_of = [](int slot, int rows, int64_t pos0, bool verify) { qwen4::Seg g; g.slot = slot; g.row0 = 0; g.rows = rows; g.depth = verify ? rows - 1 : 0; g.verify = verify; g.pos0 = pos0; g.p0 = pos0; return g; };
    std::vector<float> xs(1 << 14, 0.0f);
    qwen4::Wt gam;
    // a trunk step of the plan `pl`: the batch ops make the segment the current one and set the flag from Seg::verify
    auto trunk_step = [&](const qwen4::BatchPlan& pl) {
        bops.set_plan(&pl);
        bops.begin_step(pl.m_total, 0, 0);
        bops.norm_rope(xs.data(), 8, gam, xs.data() + 4096, pl.m_total, 1, 8);
    };
    qwen4::MtpSeg sg;
    sg.slot = 1;
    for (int i = 0; i < 2; ++i) { qwen4::MtpRow r; r.slot = 1; r.pos = 10 + i; r.tok = 5 + i; r.tap_row = i == 0 ? qwen4::kTapPrev : 0; sg.rows.push_back(r); }
    std::vector<int32_t> nt;

    qwen4::BatchPlan verify_plan, plain_plan;
    verify_plan.segs = {seg_of(1, 3, 10, true)}; verify_plan.m_total = 3;     // a verify window: the anchor and 2 draft tokens
    plain_plan.segs = {seg_of(1, 1, 13, false)}; plain_plan.m_total = 1;      // an ordinary step

    // 1. a trunk verify window, then the MTP block of the same ops object (the chain head after the window: chain_observe, chain_catch_up, chain_head)
    trunk_step(verify_plan);
    CHECK(ops.wv, "case 7: after a trunk verify window the flag of the ops is on (BatchOps::enter, qwen4_sched_batch.hpp:179)");
    ops.log.clear();
    const bool ran1 = run.run_batch({sg}, &nt, &why);
    CHECK(ran1 && nt.size() == 1 && nt[0] == 17, "case 7: the MTP segment runs after a verify window and gives the greedy token");
    CHECK(ops.mtp_qsa_calls == 1 && std::find(ops.log.begin(), ops.log.end(), "qsa:2") != ops.log.end(), "case 7: the MTP block made its QSA call (layer 2)");
    CHECK(ops.faults.empty(), "case 7: the MTP block runs with the verify flag cleared: no \"QSA layer 2 has no indexer snapshot buffer, but the step is a verify window\" (qwen4_trunk_ops.cu:296)");
    if (!ops.faults.empty()) std::printf("   fault of the ops: %s\n", ops.faults[0].c_str());

    // 2. the next trunk step sets the flag itself: the MTP segment needs no restore of the flag
    ops.faults.clear();
    trunk_step(verify_plan);
    CHECK(ops.wv, "case 7: the next trunk verify window sets the flag again (the batch ops set it for each segment)");
    trunk_step(plain_plan);
    CHECK(!ops.wv, "case 7: an ordinary trunk step clears it");

    // 3. the MTP block after an ordinary step, and a second draft step after another verify window: no fault
    ops.faults.clear(); ops.mtp_qsa_calls = 0;
    CHECK(run.run_batch({sg}, &nt, &why) && ops.faults.empty() && ops.mtp_qsa_calls == 1, "case 7: the MTP block after an ordinary trunk step: no fault");
    trunk_step(verify_plan);
    CHECK(run.run_batch({sg}, &nt, &why) && run.run_batch({sg}, &nt, &why) && ops.faults.empty() && ops.mtp_qsa_calls == 3, "case 7: 2 draft steps after the next verify window (the chain of depth 2): no fault");

    // 4. a segment that only fills the KV (need_tok = false: the catch-up of chain_catch_up) runs the same block: it needs the flag cleared too
    trunk_step(verify_plan);
    qwen4::MtpSeg kv_only = sg;
    kv_only.need_tok = false;
    ops.faults.clear(); ops.mtp_qsa_calls = 0;
    CHECK(run.run_batch({kv_only}, &nt, &why) && nt.size() == 1 && nt[0] == -1 && ops.faults.empty() && ops.mtp_qsa_calls == 1, "case 7: a KV-only segment after a verify window: the block runs with the flag cleared");
}

// ============================================================================ main ============================================================================
int main(int argc, char** argv) {
    if (argc < 4) { std::printf("usage: %s <scratch dir> <one-alias.txt> <one-profile.txt>\n", argv[0]); return 2; }
    g_tmp = argv[1]; g_alias = argv[2]; g_profile = argv[3];
    case1();
    case4();
    case6();
    case7();
    std::printf("%s\n", fails == 0 ? "ALL PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}
