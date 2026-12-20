// qwen4_batch_ops_test.cpp - the rows of one Qwen4 trunk pass (qwen4_sched_batch.hpp). ASD-STE100. Needs g++ only (no CUDA, no model, no box).
// Build (from engine/): g++ -std=c++17 -O1 -Wall -Wextra -Werror -pthread -I src -I include tests/one/qwen4_batch_ops_test.cpp -o t
// Run: t
// Unit Q-REMOVE made this file from qwen4_multislot_s9_test.cpp (U-B3b-6): the cases of the scheduler, the admit rule and the HTTP server left with those bodies (the core owns them).
// Case 1  the PLE predecessors of the rows of a segment (ple_prev_rows).
// Case 2  BatchOps: the order, the arguments and the offsets of the calls on a recording inner object (row ops once for all rows; per-slot ops once for each segment, after the bind of
//         the slot); the verify flag of each segment; commit_slot; the faults.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "qwen4/qwen4_sched_batch.hpp"
#include "qwen4/qwen4_trunk_ops.hpp"

static int fails = 0;
#define CHECK(c, m) do { if (c) std::printf("ok   %s\n", m); else { std::printf("FAIL %s (line %d)\n", m, __LINE__); ++fails; } } while (0)

namespace {
using namespace qwen4;

bool has(const std::string& s, const std::string& t) { return s.find(t) != std::string::npos; }
TrunkDims toy_dims() {
    TrunkDims d;
    d.num_hidden_layers = 9; d.drafter_layers = 1; d.n_trunk = 8; d.hidden = 256; d.hc_count = 2; d.hc_low_rank = 3; d.full_attn_interval = 4;
    d.attn_heads = 2; d.attn_kv_heads = 1; d.attn_key_len = 16; d.attn_value_len = 16; d.idx_heads = 2; d.idx_key_len = 8; d.idx_top_k = 4;
    d.n_routed = 4; d.n_used = 2; d.ffn = 256; d.ffn_shared = 32; d.vocab = 40; d.rope_dim = 8; d.m_forest_cap = 128;
    d.ssm_state = 8; d.ssm_groups = 2; d.ssm_rank = 4; d.ssm_inner = 32; d.ssm_conv = 4; d.rms_eps = 1e-6;
    return d;
}
Seg seg_of(int slot, int row0, int rows, int64_t pos0, bool verify) {
    Seg s;
    s.slot = slot; s.row0 = row0; s.rows = rows; s.depth = verify ? rows - 1 : 0; s.verify = verify; s.pos0 = pos0; s.p0 = pos0;
    return s;
}

// ---- case 1 -----------------------------------------------------------------------------------------------------------------------------------------------
void case_ple() {
    std::printf("-- case 1: PLE rows\n");
    {   // PLE predecessors: seq before = [10, 11, 12], window [20, 21], n_prev 3
        const int32_t before[3] = {10, 11, 12}, rows[2] = {20, 21};
        int32_t out[6];
        ple_prev_rows(before, 3, rows, 2, 3, out);
        CHECK(out[0] == 10 && out[1] == 11 && out[2] == 12 && out[3] == 11 && out[4] == 12 && out[5] == 20, "the PLE predecessors of the rows: the history, then the rows of the window");
        int32_t o2[3];
        ple_prev_rows(nullptr, 0, rows, 1, 3, o2);
        CHECK(o2[0] == -1 && o2[1] == -1 && o2[2] == -1, "no history: -1 (TOKEN_NULL) for each predecessor");
    }
}

// ---- case 2 -----------------------------------------------------------------------------------------------------------------------------------------------
struct Rec : TrunkOps {
    std::vector<std::string> log;
    const float* base = nullptr;
    std::vector<bool> verify_seen;
    int begin_calls = 0;
    int sync_calls = 0;
    int stage_tags = 0;
    int last_tag = -1;
    long off(const float* p) const { return p == nullptr ? -1 : (long) (p - base); }
    void add(const std::string& s) { log.push_back(s); }
    void begin_step(int n, int32_t pos, int64_t p0) override {
        ++begin_calls; ++sync_calls;
        add("begin " + std::to_string(n) + " " + std::to_string(pos) + " " + std::to_string((long long) p0));
    }
    void stage_tag(int tag) override { ++stage_tags; last_tag = tag; add("tag " + std::to_string(tag)); }
    void matmul(const Wt&, const float*, float*, int n) override { add("matmul " + std::to_string(n)); }
    void copy_rows(float*, int64_t, const float*, int64_t, int rows, int) override { add("copy " + std::to_string(rows)); }
    void norm_rope(const float* x, int, const Wt&, float* out, int n, int rpt, int) override { add("norm_rope " + std::to_string(off(x)) + " " + std::to_string(off(out)) + " " + std::to_string(n) + " " + std::to_string(rpt)); }
    void gate_mul(float*, int64_t, const float*, int64_t, int rows, int) override { add("gate_mul " + std::to_string(rows)); }
    void hc_read(const HcArgs& a) override { add("hc_read " + std::to_string(a.n_tok)); }
    void hc_write(float*, const float*, const float*, int n, int, int) override { add("hc_write " + std::to_string(n)); }
    void kv_append(int qi, const float* k, const float* v, int n, int32_t pos) override { add("kv_append " + std::to_string(qi) + " " + std::to_string(off(k)) + " " + std::to_string(off(v)) + " " + std::to_string(n) + " " + std::to_string(pos)); }
    void qsa_attention(int qi, const QsaIo& io) override {
        add("qsa " + std::to_string(qi) + " q" + std::to_string(off(io.q)) + " qi" + std::to_string(off(io.q_idx)) + " ri" + std::to_string(off(io.raw_idx)) + " a" + std::to_string(off(io.attn)) + " n" + std::to_string(io.n_tok) +
            " pos" + std::to_string(io.pos_base) + " p0_" + std::to_string((long long) io.p0));
    }
    void gdn_step(int gi, const GdnIo& io) override {
        add("gdn " + std::to_string(gi) + " qkv" + std::to_string(off(io.qkv)) + " x" + std::to_string(off(io.x)) + " z" + std::to_string(off(io.z)) + " y" + std::to_string(off(io.y)) + " n" + std::to_string(io.n_tok) + (io.verify ? " V" : " P"));
    }
    void router_topk(const float*, int32_t*, float*, int n) override { add("router " + std::to_string(n)); }
    void swiglu(const float*, const float*, float*, int64_t n) override { add("swiglu " + std::to_string((long long) n)); }
    void row_sigmoid_scale(float*, int, const float*, int rows) override { add("rss " + std::to_string(rows)); }
    void moe_combine(const float*, const float*, const float*, float*, int n) override { add("combine " + std::to_string(n)); }
    void ple_gather(const int32_t*, const int32_t*, int n, int, float*) override { add("ple_gather " + std::to_string(n)); }
    void ple_postops(int pi, const PleIo& io) override { add("ple_post " + std::to_string(pi) + " k" + std::to_string(off(io.key)) + " v" + std::to_string(off(io.value)) + " h" + std::to_string(off(io.hidden)) + " n" + std::to_string(io.n_tok)); }
    void window_commit(int n_keep) override { add("commit " + std::to_string(n_keep)); }
    void set_window_verify(bool v) override { add(v ? "verify 1" : "verify 0"); }
};

void case_ops() {
    std::printf("-- case 2: BatchOps\n");
    const TrunkDims d = toy_dims();
    BatchPlan p;   // slot 2: a verify window of depth 2; slot 5: a plain row; slot 7: a prompt chunk of 4 rows (the form that CardOps::step makes)
    p.segs = {seg_of(2, 0, 3, 50, true), seg_of(5, 3, 1, 70, false), seg_of(7, 4, 4, 0, false)};
    p.m_total = 8;
    std::string why;
    Rec rec;
    std::vector<float> buf(1 << 20, 0.0f);
    rec.base = buf.data();
    std::vector<int> bound;
    BatchOps ops(rec, d, [&](int slot, std::string*) { bound.push_back(slot); return true; });
    ops.set_plan(&p);
    Wt w;
    const float* B = buf.data();
    ops.begin_step(p.m_total, 0, 0);
    CHECK(p.m_total == 8 && rec.log.size() == 1 && rec.log[0] == "begin 8 50 50", "begin_step(M_total): one begin of the batch (the first segment's position)");
    rec.log.clear();
    ops.matmul(w, B, buf.data(), 8);
    ops.router_topk(B, nullptr, nullptr, 8);
    HcArgs hc; hc.n_tok = 8;
    ops.hc_read(hc);
    CHECK(rec.log.size() == 3 && rec.log[0] == "matmul 8" && rec.log[1] == "router 8" && rec.log[2] == "hc_read 8", "the row ops get all 8 rows in one call each");
    rec.log.clear();
    // norm_rope: rows_per_tok 2 (heads), in_stride 32, head_dim 16: the segment slices (stage_tag, no enter begin_step sync)
    ops.norm_rope(B + 1000, 32, w, buf.data() + 5000, 8, 2, 16);
    {
        const std::vector<std::string> want = {"tag 0", "verify 1", "norm_rope 1000 5000 3 2",
                                               "tag 1", "verify 0", "norm_rope " + std::to_string(1000 + 3 * 2 * 32) + " " + std::to_string(5000 + 3 * 2 * 16) + " 1 2",
                                               "tag 2", "verify 0", "norm_rope " + std::to_string(1000 + 4 * 2 * 32) + " " + std::to_string(5000 + 4 * 2 * 16) + " 4 2"};
        CHECK(rec.log == want, "norm_rope: one call for each segment with stage_tag, verify flag and row offsets (no begin_step)");
    }
    CHECK(bound.empty(), "norm_rope needs no slot state: no bind");
    rec.log.clear();
    const int64_t K = d.attn_kv_heads * d.attn_key_len, V = d.attn_kv_heads * d.attn_value_len;
    ops.kv_append(1, B + 100, B + 200, 8, 0);
    CHECK(bound.size() == 3 && bound[0] == 2 && bound[1] == 5 && bound[2] == 7, "kv_append binds the slots in segment order (2, 5, 7)");
    CHECK(rec.log.size() == 9, "kv_append: stage_tag, verify flag and call for each of the 3 segments");
    {   // the exact lines
        std::vector<std::string> want = {"tag 0", "verify 1", "kv_append 1 100 200 3 50", "tag 1", "verify 0", "kv_append 1 " + std::to_string(100 + 3 * K) + " " + std::to_string(200 + 3 * V) + " 1 70",
                                         "tag 2", "verify 0", "kv_append 1 " + std::to_string(100 + 4 * K) + " " + std::to_string(200 + 4 * V) + " 4 0"};
        CHECK(rec.log == want, "kv_append: stage_tag, verify flag, k and v offsets by the row of the segment (no begin_step)");
    }
    rec.log.clear();
    QsaIo io;
    io.q = B + 10; io.q_idx = B + 20; io.raw_idx = B + 30; io.attn = buf.data() + 40; io.n_tok = 8; io.pos_base = 0; io.p0 = 0;
    ops.qsa_attention(0, io);
    const int64_t Q = d.attn_heads * d.attn_key_len, A = d.attn_heads * d.attn_value_len, QI = d.idx_heads * d.idx_key_len;
    CHECK(rec.log.size() >= 3 && has(rec.log[2], "qsa 0 q" + std::to_string(10) + " qi" + std::to_string(20) + " ri" + std::to_string(30) + " a" + std::to_string(40) + " n3 pos50 p0_50"), "qsa_attention: segment 0 with its pos_base and p0");
    {
        bool found = false;
        for (const std::string& s : rec.log) if (s == "qsa 0 q" + std::to_string(10 + 3 * Q) + " qi" + std::to_string(20 + 3 * QI) + " ri" + std::to_string(30 + 3 * d.idx_key_len) + " a" + std::to_string(40 + 3 * A) + " n1 pos70 p0_70") found = true;
        bool found2 = false;
        for (const std::string& s : rec.log) if (s == "qsa 0 q" + std::to_string(10 + 4 * Q) + " qi" + std::to_string(20 + 4 * QI) + " ri" + std::to_string(30 + 4 * d.idx_key_len) + " a" + std::to_string(40 + 4 * A) + " n4 pos0 p0_0") found2 = true;
        CHECK(found && found2, "qsa_attention: the row offsets of the segments 1 and 2 (q, indexer q, raw indexer key, attention)");
    }
    rec.log.clear();
    GdnIo g;
    g.qkv = B + 1; g.x = B + 2; g.z = B + 3; g.y = buf.data() + 4; g.n_tok = 8; g.verify = true;   // the hook flag is true: the segment decides
    ops.gdn_step(0, g);
    const int64_t C = d.ssm_conv_channels(), I = d.ssm_inner;
    {
        int v = 0, pl = 0;
        for (const std::string& s : rec.log) { if (has(s, "gdn 0") && has(s, " V")) ++v; if (has(s, "gdn 0") && has(s, " P")) ++pl; }
        bool off1 = false;
        for (const std::string& s : rec.log) if (s == "gdn 0 qkv" + std::to_string(1 + 3 * C) + " x" + std::to_string(2 + 3 * d.hidden) + " z" + std::to_string(3 + 3 * I) + " y" + std::to_string(4 + 3 * I) + " n1 P") off1 = true;
        CHECK(v == 1 && pl == 2 && off1, "gdn_step: verify only on the segment that has a window (the other two advance in place); the row offsets of qkv, x, z, y");
    }
    rec.log.clear();
    PleIo pio;
    pio.key = buf.data() + 6; pio.value = buf.data() + 7; pio.hidden = buf.data() + 8; pio.n_tok = 8;
    ops.ple_postops(1, pio);
    {
        bool f = false;
        for (const std::string& s : rec.log) if (s == "ple_post 1 k" + std::to_string(6 + 3 * d.hc_dim()) + " v" + std::to_string(7 + 3 * d.hidden) + " h" + std::to_string(8 + 3 * d.hc_dim()) + " n1") f = true;
        CHECK(f, "ple_postops: the offsets of key, value and the stream R for the segment of slot 5");
    }
    // commit
    rec.log.clear(); bound.clear();
    ops.begin_step(8, 0, 0);
    rec.log.clear();
    CHECK(ops.commit_slot(2, 2, &why), "commit_slot(2, 2) on the verify segment");
    CHECK(rec.log == std::vector<std::string>({"tag 0", "verify 1", "commit 2"}), "the commit binds the slot, sets its tag and window, and calls window_commit(2)");
    CHECK(bound.size() == 1 && bound[0] == 2, "the commit bound slot 2");
    CHECK(!ops.commit_slot(5, 1, &why) && has(why, "plain step"), "commit_slot on a plain segment is refused");
    CHECK(!ops.commit_slot(9, 1, &why) && has(why, "not in the batch"), "commit_slot on a slot that is not in the batch is refused");
    CHECK(!ops.commit_slot(2, 4, &why) && has(why, "1 .. 3"), "commit_slot with n_keep above the rows is refused");
    CHECK(!ops.commit_slot(2, 0, &why), "commit_slot with n_keep 0 is refused");
    ops.window_commit(1);
    CHECK(!ops.ok() && has(ops.why(), "commit_slot"), "window_commit on BatchOps is a fault of the caller (each slot has its own n_keep)");
    ops.clear_fault();
    ops.begin_step(7, 0, 0);
    CHECK(!ops.ok() && has(ops.why(), "M_total"), "begin_step with another row count than M_total is a fault");
    ops.clear_fault();
    ops.matmul(w, B, buf.data(), 8);
    CHECK(ops.seg_calls() > 0 && ops.row_calls() > 0 && ops.binds() > 0, "the counters of the ops");
    {   // a bind that fails
        BatchOps bad(rec, d, [&](int, std::string* w2) { if (w2 != nullptr) *w2 = "no state"; return false; });
        bad.set_plan(&p);
        bad.kv_append(0, B, B, 8, 0);
        CHECK(!bad.ok() && has(bad.why(), "bind of slot 2: no state"), "a failed bind of the slot state is a fault that names the slot");
    }
}

void case_sync_storm() {
    std::printf("-- case 3: one table sync per step for 1, 2 and 4 slots\n");
    const TrunkDims d = toy_dims();
    std::vector<float> buf(1 << 20, 0.0f);
    Wt w;
    for (int S : {1, 2, 4}) {
        BatchPlan p;
        for (int s = 0; s < S; ++s) p.segs.push_back(seg_of(s, s, 1, 43, false));
        p.m_total = S;
        Rec rec;
        rec.base = buf.data();
        BatchOps ops(rec, d, [](int, std::string*) { return true; });
        ops.set_plan(&p);
        ops.begin_step(S, 0, 0);
        QsaIo qio; qio.q = buf.data(); qio.q_idx = buf.data(); qio.raw_idx = buf.data(); qio.attn = buf.data(); qio.n_tok = S;
        GdnIo gio; gio.qkv = buf.data(); gio.x = buf.data(); gio.z = buf.data(); gio.y = buf.data(); gio.n_tok = S;
        PleIo pio; pio.key = buf.data(); pio.value = buf.data(); pio.hidden = buf.data(); pio.n_tok = S;
        // 81 per-slot ops across 40 trunk layers (10 QSA x (3 norm_rope + kv_append + qsa_attention) = 50, 30 GDN = 30, 1 PLE = 1).
        for (int i = 0; i < 30; ++i) ops.norm_rope(buf.data(), 32, w, buf.data(), S, 2, 16);
        for (int i = 0; i < 10; ++i) ops.kv_append(i, buf.data(), buf.data(), S, 0);
        for (int i = 0; i < 10; ++i) ops.qsa_attention(i, qio);
        for (int i = 0; i < 30; ++i) ops.gdn_step(i, gio);
        ops.ple_postops(0, pio);
        const int want_tags = (S == 1) ? 1 : 81 * S;
        std::printf("   S=%d begin_calls=%d sync_calls=%d stage_tags=%d\n", S, rec.begin_calls, rec.sync_calls, rec.stage_tags);
        CHECK(rec.begin_calls == 1 && rec.sync_calls == 1, "one table sync per step (not 81*S)");
        CHECK(rec.stage_tags == want_tags, "stage_tag switches slice without sync");
    }
}

void case_unequal_pos_slices() {
    std::printf("-- case 4: norm_rope position table slices for 2 segments of unequal size\n");
    TrunkDims d = toy_dims();
    d.attn_heads = 16; d.attn_kv_heads = 2; d.idx_heads = 4;
    const BatchSeg segs[2] = {{0, 3, 50, 50}, {3, 5, 10, 100}};
    const int n_tok = 8;
    std::vector<int> pos_h[3];
    pos_h[0].assign((size_t) (d.attn_heads * n_tok), -1);
    pos_h[1].assign((size_t) (d.attn_kv_heads * n_tok), -1);
    pos_h[2].assign((size_t) (d.idx_heads * n_tok), -1);
    CHECK(fill_batch_pos_tables(d, n_tok, segs, 2, pos_h), "fill_batch_pos_tables succeeds for unequal segments (3, 5)");
    const int kinds[3] = {(int) d.attn_heads, (int) d.attn_kv_heads, (int) d.idx_heads};
    for (int rpt : kinds) {
        const int slot = pos_kind_slot(d, rpt);
        CHECK(slot >= 0, "pos_kind_slot resolves each kind");
        for (int si = 0; si < 2; ++si) {
            const int* base = pos_h[slot].data() + pos_slice_offset(segs[si].row0, rpt);
            bool ok = true;
            for (int t = 0; t < segs[si].rows; ++t)
                for (int r = 0; r < rpt; ++r)
                    if (base[t * rpt + r] != segs[si].pos_base + t) ok = false;
            CHECK(ok, "pos[slot] + pos_off * rows_per_tok matches seg pos_base + t across all heads");
        }
    }
    BatchPlan p;
    p.segs = {seg_of(0, 0, 3, 50, false), seg_of(1, 3, 5, 10, false)};
    p.m_total = 8;
    Rec rec;
    std::vector<float> buf(1 << 18, 0.0f);
    rec.base = buf.data();
    BatchOps ops(rec, d, [](int, std::string*) { return true; });
    ops.set_plan(&p);
    ops.begin_step(8, 0, 0);
    rec.log.clear();
    Wt w;
    ops.norm_rope(buf.data() + 100, 128, w, buf.data() + 2000, 8, (int) d.attn_heads, 128);
    const std::vector<std::string> want = {
        "tag 0", "verify 0", "norm_rope 100 2000 3 16",
        "tag 1", "verify 0", "norm_rope " + std::to_string(100 + 3 * 16 * 128) + " " + std::to_string(2000 + 3 * 16 * 128) + " 5 16"
    };
    CHECK(rec.log == want, "BatchOps::norm_rope slices unequal segments (3, 5) with stage_tag");
}

std::string q4_src_dir() {
    std::string p = __FILE__;
    const size_t k = p.rfind("tests/one/qwen4_batch_ops_test.cpp");
    if (k != std::string::npos) return p.substr(0, k) + "src/qwen4/";
    return "src/qwen4/";
}

std::string slurp_text(const std::string& path) {
    std::ifstream in(path);
    if (!in.is_open()) return {};
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void case_ms_wiring() {
    std::printf("-- case 5: FIX-14 multi-slot QSA/GDN kernel wiring\n");
    const std::string dir = q4_src_dir();
    const std::string ops_cu = slurp_text(dir + "qwen4_trunk_ops.cu");
    const std::string sched_hpp = slurp_text(dir + "qwen4_sched_batch.hpp");
    const std::string hooks_hpp = slurp_text(dir + "qwen4_hooks.hpp");
    const std::string trunk_cu = slurp_text(dir + "qwen4_trunk.cu");
    const std::string step_cu = slurp_text(dir + "qwen4_family_step.cu");
    CHECK(!ops_cu.empty() && !sched_hpp.empty() && !hooks_hpp.empty(), "qwen4 adapter source files exist relative to test");
    CHECK(ops_cu.find("gdn_step_norm_groups(") != std::string::npos, "qwen4_trunk_ops.cu calls gdn_step_norm_groups");
    CHECK(ops_cu.find("qsa_decode_attn_slots(") != std::string::npos, "qwen4_trunk_ops.cu calls qsa_decode_attn_slots");
    CHECK(ops_cu.find("gdn_commit_layers(") != std::string::npos, "qwen4_trunk_ops.cu calls gdn_commit_layers");
    CHECK(hooks_hpp.find("qsa_attention_slots(") != std::string::npos && hooks_hpp.find("gdn_step_slots(") != std::string::npos,
          "qwen4_hooks.hpp exposes TrunkOps multi-slot hooks");
    CHECK(sched_hpp.find("qsa_attention_slots(") != std::string::npos && sched_hpp.find("gdn_step_slots(") != std::string::npos,
          "qwen4_sched_batch.hpp dispatches multi-slot fast path in BatchOps");
    CHECK(trunk_cu.find("p.gdn_state_b + p.gdn_conv_hist_b") != std::string::npos &&
          step_cu.find("p.gdn_state_b + p.gdn_conv_hist_b") != std::string::npos,
          "qwen4_trunk.cu and qwen4_family_step.cu pack uniform GDN [state|conv_hist] stride for gdn_commit_layers");
    CHECK(ops_cu.find("void CudaTrunkOps::bind_batch_seg(int seg_idx)") != std::string::npos &&
          ops_cu.find("seg.rows > m.d.m_forest_cap") != std::string::npos,
          "qwen4_trunk_ops.cu binds segment state in bind_batch_seg and guards all_verify <= m_forest_cap");
}

struct BatchRec : Rec {
    bool allow_qsa_slots = true;
    bool allow_gdn_slots = true;
    int qsa_slot_calls = 0;
    int gdn_slot_calls = 0;
    int active_slot = -1;
    std::vector<int> seg_bound_slots;
    std::vector<BatchSeg> last_segs;
    bool can_batch_slots() const override { return true; }
    void begin_batch(int n_tok, const BatchSeg* segs, int n_segs) override {
        last_segs.assign(segs, segs + n_segs);
        seg_bound_slots.assign((size_t) n_segs, -1);
        Rec::begin_batch(n_tok, segs, n_segs);
    }
    void bind_batch_seg(int seg_idx) override {
        if (seg_idx >= 0 && seg_idx < (int) seg_bound_slots.size()) seg_bound_slots[(size_t) seg_idx] = active_slot;
    }
    bool qsa_attention_slots(int qi, const QsaIo& io, const BatchSeg* segs, int n_segs) override {
        if (!allow_qsa_slots || n_segs > 8) return false;
        ++qsa_slot_calls;
        add("qsa_slots " + std::to_string(qi) + " S" + std::to_string(n_segs) + " n" + std::to_string(io.n_tok));
        for (int i = 0; i < n_segs; ++i) last_segs[(size_t) i] = segs[i];
        return true;
    }
    bool gdn_step_slots(int gi, const GdnIo& io, const BatchSeg* segs, int n_segs) override {
        if (!allow_gdn_slots || n_segs > 8) return false;
        ++gdn_slot_calls;
        add("gdn_slots " + std::to_string(gi) + " S" + std::to_string(n_segs) + " n" + std::to_string(io.n_tok) +
            (segs[0].verify ? " V" : " P"));
        return true;
    }
};

void case_ms_dispatch_and_fallback() {
    std::printf("-- case 6: multi-slot dispatch and loop fallback\n");
    const TrunkDims d = toy_dims();
    std::vector<float> buf(1 << 18, 0.0f);
    const float* B = buf.data();
    {
        BatchPlan p;
        for (int s = 0; s < 4; ++s) p.segs.push_back(seg_of(s, s, 1, 20 + s, s == 1));
        p.m_total = 4;
        BatchRec rec;
        rec.base = B;
        std::vector<int> bound;
        BatchOps ops(rec, d, [&](int slot, std::string*) { rec.active_slot = slot; bound.push_back(slot); return true; });
        ops.set_plan(&p);
        ops.begin_step(4, 0, 0);
        CHECK(rec.last_segs.size() == 4 && !rec.last_segs[0].verify && rec.last_segs[1].verify,
              "BatchSeg carries per-segment verify flags in begin_batch");
        Wt w;
        // norm_rope runs stage_tag(0..3) without bind; slot bindings must stay uncorrupted across norm_rope.
        ops.norm_rope(B + 100, 32, w, buf.data() + 200, 4, 2, 16);
        QsaIo qio; qio.q = B + 10; qio.q_idx = B + 20; qio.raw_idx = B + 30; qio.attn = buf.data() + 40; qio.n_tok = 4;
        GdnIo gio; gio.qkv = B + 1; gio.x = B + 2; gio.z = B + 3; gio.y = buf.data() + 4; gio.n_tok = 4;
        ops.qsa_attention(0, qio);
        ops.norm_rope(B + 100, 32, w, buf.data() + 200, 4, 2, 16);
        ops.gdn_step(0, gio);
        CHECK(rec.qsa_slot_calls == 1 && rec.gdn_slot_calls == 1, "4-slot QSA and GDN dispatch through multi-slot hooks once");
        CHECK(ops.row_calls() == 2 && ops.seg_calls() == 8, "multi-slot QSA and GDN count as batched row_calls (8 norm_rope seg_calls)");
        CHECK(bound == std::vector<int>({0, 1, 2, 3}), "ensure_segs_bound binds all 4 slots in segment order");
        CHECK(rec.seg_bound_slots == std::vector<int>({0, 1, 2, 3}), "norm_rope stage_tag before/between multi-slot ops does not clobber slot bindings");

        rec.allow_qsa_slots = false;
        rec.allow_gdn_slots = false;
        rec.log.clear();
        ops.qsa_attention(0, qio);
        ops.gdn_step(0, gio);
        CHECK(ops.seg_calls() == 16, "declined multi-slot hooks fall back cleanly to 4+4 per-segment calls");
    }
    {
        BatchPlan p9;
        for (int s = 0; s < 9; ++s) p9.segs.push_back(seg_of(s, s, 1, 10 + s, false));
        p9.m_total = 9;
        BatchRec rec9;
        rec9.base = B;
        BatchOps ops9(rec9, d, [](int, std::string*) { return true; });
        ops9.set_plan(&p9);
        ops9.begin_step(9, 0, 0);
        QsaIo qio; qio.q = B; qio.q_idx = B; qio.raw_idx = B; qio.attn = buf.data(); qio.n_tok = 9;
        GdnIo gio; gio.qkv = B; gio.x = B; gio.z = B; gio.y = buf.data(); gio.n_tok = 9;
        ops9.qsa_attention(0, qio);
        ops9.gdn_step(0, gio);
        CHECK(rec9.qsa_slot_calls == 0 && rec9.gdn_slot_calls == 0 && ops9.seg_calls() == 18,
              "S=9 (>8) falls back cleanly to 9+9 per-segment calls");
    }
    {   // AB.3 default-off gate: when can_batch_slots() is false (pair.serve.batch_slots 0), 4-slot QSA and GDN run per-segment
        struct DefaultOffRec : BatchRec {
            bool can_batch_slots() const override { return false; }
        };
        BatchPlan p4;
        for (int s = 0; s < 4; ++s) p4.segs.push_back(seg_of(s, s, 1, 10 + s, false));
        p4.m_total = 4;
        DefaultOffRec rec_off;
        rec_off.base = B;
        BatchOps ops_off(rec_off, d, [](int, std::string*) { return true; });
        ops_off.set_plan(&p4);
        ops_off.begin_step(4, 0, 0);
        QsaIo qio; qio.q = B; qio.q_idx = B; qio.raw_idx = B; qio.attn = buf.data(); qio.n_tok = 4;
        GdnIo gio; gio.qkv = B; gio.x = B; gio.z = B; gio.y = buf.data(); gio.n_tok = 4;
        ops_off.qsa_attention(0, qio);
        ops_off.gdn_step(0, gio);
        CHECK(rec_off.qsa_slot_calls == 0 && rec_off.gdn_slot_calls == 0 && ops_off.seg_calls() == 8,
              "can_batch_slots() == false skips multi-slot QSA/GDN hooks and runs 4+4 per-segment calls");
    }
}

void case_ab3_batch_slots_row() {
    std::printf("-- case 7: AB.3 pair.serve.batch_slots 0 default gate\n");
    const std::string dir = q4_src_dir();
    const std::string ops_cu = slurp_text(dir + "qwen4_trunk_ops.cu");
    const std::string step_cu = slurp_text(dir + "qwen4_family_step.cu");
    const std::string eng_root = dir.size() >= 10 ? dir.substr(0, dir.size() - 10) : "";
    const std::string pair_q4 = slurp_text(eng_root + "data/one/pair-msi-stealth16-a1vig-q4.txt");
    CHECK(ops_cu.find("bool CudaTrunkOps::can_batch_slots() const { return true; }") == std::string::npos,
          "qwen4_trunk_ops.cu must not hardcode can_batch_slots() = true (AB.3 / O-08.1)");
    CHECK(ops_cu.find("p_->in.batch_slots") != std::string::npos,
          "qwen4_trunk_ops.cu reads in.batch_slots in can_batch_slots()");
    CHECK(ops_cu.find("if (m.in.gdn_commit_batched && m.in.gdn.size() >= 2)") != std::string::npos,
          "qwen4_trunk_ops.cu gates gdn_commit_layers on its own row m.in.gdn_commit_batched (Q4DRAFT rank 9)");
    CHECK(ops_cu.find("if (m.in.batch_slots && m.in.gdn.size() >= 2)") == std::string::npos,
          "batch_slots 0 does not turn off the batched gdn_commit_layers (Q4DRAFT rank 9)");
    CHECK(ops_cu.find("p_->in.batch_slots") != std::string::npos && ops_cu.find("m.in.batch_slots") == std::string::npos,
          "batch_slots keeps gating only the multi-slot QSA/GDN kernels (can_batch_slots)");
    CHECK(ops_cu.find("if (m.prefill_fast)") != std::string::npos &&
          ops_cu.find("if (m.prefill_fast) {\n        if (!dev_alloc(&m.chunk_keep") != std::string::npos,
          "qwen4_trunk_ops.cu gates chunk_keep alloc/sync on m.prefill_fast (AB.3 L-ON-04)");
    CHECK(step_cu.find("pair.serve.batch_slots") != std::string::npos,
          "qwen4_family_step.cu reads pair.serve.batch_slots data row (O-08.1)");
    CHECK(pair_q4.find("\npair.serve.batch_slots 0\n") != std::string::npos,
          "pair-msi-stealth16-a1vig-q4.txt sets pair.serve.batch_slots 0 (AB.3 default OFF)");
    CHECK(step_cu.find("pair.serve.gdn_commit_batched") != std::string::npos,
          "qwen4_family_step.cu reads the data row pair.serve.gdn_commit_batched (Q4DRAFT rank 9, O-08.1)");
    CHECK(pair_q4.find("\npair.serve.gdn_commit_batched 0\n") != std::string::npos,
          "pair-q4 sets pair.serve.gdn_commit_batched 0 (the old behavior of batch_slots 0 stays the default until the card leg)");
    // Q4DRAFT rank 8: the chain batch port has a caller (the core adds it beside the one-tree port), so a forest round of 2 or more slots runs one batched chain pass.
    const std::string main_cpp = slurp_text(eng_root + "src/one/one_main.cpp");
    CHECK(main_cpp.find("draft.add(chain->port(), chain->batch(), fam->drafter_kind);") != std::string::npos,
          "one_main.cpp adds the chain drafter with its batch verb (forest >= 2 works for 2 or more slots)");
    CHECK(main_cpp.find("draft.add(chain->port());") == std::string::npos,
          "one_main.cpp has no add of the chain port without the batch verb");
    CHECK(pair_q4.find("\npair.draft.forest 0\n") != std::string::npos,
          "pair-q4 keeps pair.draft.forest 0 (row default until the MS2 and MS4 MTP card legs)");
    // Q4READ wiring: the row pair.serve.prefill_fast goes to OpsInit and to the CudaMoeBackend argument (O-08.1).
    CHECK(step_cu.find("strata_oc_get_dbl(pf, \"pair.serve.prefill_fast\", &pff_row)") != std::string::npos,
          "qwen4_family_step.cu reads the pair.serve.prefill_fast row");
    CHECK(step_cu.find("pair.serve.prefill_fast is not 0 or 1") != std::string::npos,
          "qwen4_family_step.cu rejects a prefill_fast value that is not 0 or 1");
    CHECK(step_cu.find("in.prefill_fast = pff_row == 1.0;") != std::string::npos,
          "qwen4_family_step.cu sets OpsInit.prefill_fast from the row");
    CHECK(step_cu.find("new CudaMoeBackend(d, exp_ptrs_, st_, in.prefill_fast)") != std::string::npos,
          "qwen4_family_step.cu passes the row value to the CudaMoeBackend");
}

}  // namespace

int main() {
    case_ple();
    case_ops();
    case_sync_storm();
    case_unequal_pos_slices();
    case_ms_wiring();
    case_ms_dispatch_and_fallback();
    case_ab3_batch_slots_row();
    std::printf("%s\n", fails == 0 ? "ALL PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}
