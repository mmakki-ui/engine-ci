// qwen4_indexer_hc_test.cpp - U-B3b-4 host test (DESIGN-QWEN4.md unit U-B3b-4, "3. Host test"). ASD-STE100. Needs g++ only (no CUDA, no model, no box).
// Build (from engine/):
//   g++ -std=c++17 -O1 -Wall -Wextra -Werror -pthread -I src -I src/one/core -I include -I tests/one/stub -I tests/one/b3b4cuda tests/one/qwen4_indexer_hc_test.cpp -o t
// Run: t <scratch dir>
// Case 1  TrunkDims from facts for TWO configurations (hidden_size, top_k, hc, state size all differ): no hardcoded number; the layer rule; the faults of bad facts.
// Case 2  M-RoPE streams: m.rope.sections 11/11/10/0 (= pair % 3 over 32 pairs, mrope.hpp:49-51) and a second table; CPU rotation: text positions = plain RoPE, an image position changes only its streams.
// Case 3  hyper-connection CPU oracle, two configurations: properties (a zero injection is a residual add; scale invariance of the norm; mean over the streams, not the sum).
// Case 4  sparse top_k indexer CPU reference for two (idx_dim, top_k): per-head ReLU, the 1e9 tail bias, ties by ascending index, identity under the bound, two independent selections agree.
// Case 5  B0-26: MEM row accounting (logits_buf_b == M_max * V * 4 from m.vocab_size and m.reserve.m_forest_cap), the row text, the STATE "mem" fields; a missing row is a fault.
// (case 6, the placement, and case 8, the graph switch, left with their bodies: unit Q-REMOVE)
// Case 7  the GDN chunk plan of Conflict C4 (gdn_chunk) and the state-size guard.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <string>
#include <vector>

#include "hc_oracle.hpp"
#include "qwen4/qwen4_trunk.cuh"
#include "strata/kernels/verify_kernels.hpp"

static int fails = 0;
#define CHECK(c, m) do { if (c) std::printf("ok   %s\n", m); else { std::printf("FAIL %s (line %d)\n", m, __LINE__); ++fails; } } while (0)
static uint32_t rng = 7;
static float frand() { rng = rng * 1664525u + 1013904223u; return ((float) ((rng >> 8) & 0xffff) / 65535.0f) * 2.0f - 1.0f; }

// a Facts type with the two methods the template needs
struct Facts {
    std::map<std::string, std::string> kv;
    const std::string* get(const std::string& k) const { const auto it = kv.find(k); return it == kv.end() ? nullptr : &it->second; }
    long long num(const std::string& k, long long dflt = -1) const {
        const std::string* s = get(k);
        if (s == nullptr || s->empty()) return dflt;
        char* e = nullptr; const long long v = std::strtoll(s->c_str(), &e, 10);
        return *e == '\0' ? v : dflt;
    }
    std::vector<long long> list(const std::string& k) const {
        std::vector<long long> o; const std::string* s = get(k);
        if (s == nullptr) return o;
        size_t p = 0;
        while (p <= s->size()) { const size_t q = s->find(',', p); o.push_back(std::strtoll(s->substr(p, q == std::string::npos ? std::string::npos : q - p).c_str(), nullptr, 10)); if (q == std::string::npos) break; p = q + 1; }
        return o;
    }
};
static Facts make_facts(int layers, int hidden, int interval, int top_k, int hc, int lr, int state, int groups, int rank, int vocab) {
    Facts f;
    auto s = [&](const char* k, long long v) { f.kv[k] = std::to_string(v); };
    s("num_hidden_layers", layers); s("hidden_size", hidden); s("hc.count", hc); s("hc.low_rank", lr); s("attn.heads", 8); s("attn.kv_heads", 2);
    s("attn.key_length", 32); s("attn.value_length", 32); s("indexer.heads", 4); s("indexer.key_length", 16); s("indexer.top_k", top_k);
    s("n_routed_experts", 16); s("num_experts_per_tok", 4); s("intermediate_size", 48); s("shared_intermediate_size", 96); s("rope.dim", 16);
    s("ssm.state_size", state); s("ssm.group_count", groups); s("ssm.time_step_rank", rank); s("ssm.inner_size", (long long) state * rank);
    s("ssm.conv_kernel", 4); s("drafter.layers", 1); s("full_attn_interval", interval); s("vocab_size", vocab);
    f.kv["rope.sections"] = "3,3,2,0"; f.kv["rms_eps"] = "1e-06"; f.kv["rope.freq_base"] = "10000000";
    return f;
}

static void case1() {
    qwen4::TrunkDims a, b;
    std::string why;
    const Facts fa = make_facts(13, 64, 4, 32, 3, 8, 16, 2, 4, 1000);
    const Facts fb = make_facts(9, 96, 3, 64, 4, 12, 32, 1, 2, 777);
    CHECK(qwen4::trunk_dims_from_facts(fa, 12, a, &why), "dims A from facts");
    CHECK(qwen4::trunk_dims_from_facts(fb, 6, b, &why), "dims B from facts");
    CHECK(a.hidden == 64 && b.hidden == 96 && a.idx_top_k == 32 && b.idx_top_k == 64 && a.hc_count == 3 && b.hc_count == 4, "A and B differ in hidden_size, top_k and hc (nothing is a compiled number)");
    CHECK(a.n_trunk == 12 && b.n_trunk == 8, "n_trunk = num_hidden_layers - drafter.layers");
    CHECK(a.ssm_conv_channels() == 2 * 16 * 2 + 64 && b.ssm_conv_channels() == 2 * 32 * 1 + 64, "conv channels = 2 * state * groups + inner (gguf_reader.hpp:848)");
    // layer rule: il % interval == interval - 1, trunk layers only
    std::vector<int> qa, qb;
    for (int il = 0; il < 13; ++il) if (qwen4::layer_is_qsa(a, il)) qa.push_back(il);
    for (int il = 0; il < 9; ++il) if (qwen4::layer_is_qsa(b, il)) qb.push_back(il);
    CHECK((qa == std::vector<int>{3, 7, 11}) && (qb == std::vector<int>{2, 5}), "QSA layers: A (interval 4) 3, 7, 11; B (interval 3) 2, 5; the drafter layer is neither");
    CHECK(qwen4::n_qsa_layers(a) + qwen4::n_gdn_layers(a) == a.n_trunk, "QSA + GDN layers = n_trunk");
    Facts bad = fa; bad.kv.erase("hc.count");
    qwen4::TrunkDims x;
    CHECK(!qwen4::trunk_dims_from_facts(bad, 12, x, &why) && why.find("hc.count") != std::string::npos, "a missing fact is refused and named");
    CHECK(!qwen4::trunk_dims_from_facts(fa, 0, x, &why) && why.find("m_forest_cap") != std::string::npos, "m.reserve.m_forest_cap = 0 is refused");
    Facts bi = fa; bi.kv["full_attn_interval"] = "1";
    CHECK(!qwen4::trunk_dims_from_facts(bi, 12, x, &why), "interval below 2 is refused");
    Facts vu = fa; vu.kv["vocab_unpadded"] = "990";
    CHECK(qwen4::trunk_dims_from_facts(vu, 12, x, &why) && x.vocab == 990, "m.vocab_unpadded wins over m.vocab_size");
}

// ---- case 2: M-RoPE ----
static void rope_apply(std::vector<double>& x, const int64_t sec[4], const int pos[4], int rope_dim, double base) {   // NEOX pairs: (i, i + rope_dim/2)
    const int half = rope_dim / 2;
    for (int i = 0; i < half; ++i) {
        const double ang = (double) pos[qwen4::mrope_stream(i, sec)] * std::pow(base, -2.0 * i / rope_dim);
        const double c = std::cos(ang), s = std::sin(ang), x0 = x[(size_t) i], x1 = x[(size_t) (i + half)];
        x[(size_t) i] = x0 * c - x1 * s;
        x[(size_t) (i + half)] = x0 * s + x1 * c;
    }
}
static void case2() {
    const int64_t sec_a[4] = {11, 11, 10, 0};
    bool ok = true;
    for (int p = 0; p < 32; ++p) ok = ok && qwen4::mrope_stream(p, sec_a) == p % 3;
    CHECK(ok, "sections 11/11/10/0 over 32 pairs: stream = pair % 3 (the table of mrope.hpp:49-51)");
    const int64_t sec_b[4] = {2, 2, 1, 0};   // 8 pairs: pair 0..5 -> t,h,w,t,h,(w: 5 < 3*1 false -> extra), pair 6,7 -> t? 6 < 6 false -> extra
    const int want_b[8] = {0, 1, 2, 0, 1, 3, 3, 3};
    ok = true;
    for (int p = 0; p < 8; ++p) ok = ok && qwen4::mrope_stream(p, sec_b) == want_b[p];
    CHECK(ok, "sections 2/2/1/0 over 8 pairs: 0 1 2 0 1 3 3 3 (a pair past its section takes the extra stream)");
    const int rd = 16; const double base = 1e7;
    std::vector<double> x(rd), y;
    for (auto& v : x) v = frand();
    // text: t = h = w -> the plain rope with one position
    std::vector<double> t1 = x, t2 = x;
    const int ptext[4] = {5, 5, 5, 5}, pimg[4] = {5, 9, 7, 5};
    rope_apply(t1, sec_b, ptext, rd, base);
    // plain rope with position 5 on every pair
    const int half = rd / 2;
    for (int i = 0; i < half; ++i) {
        const double ang = 5.0 * std::pow(base, -2.0 * i / rd), c = std::cos(ang), s = std::sin(ang);
        const double x0 = x[(size_t) i], x1 = x[(size_t) (i + half)];
        t2[(size_t) i] = x0 * c - x1 * s; t2[(size_t) (i + half)] = x0 * s + x1 * c;
    }
    double d = 0; for (int i = 0; i < rd; ++i) d = std::fmax(d, std::fabs(t1[(size_t) i] - t2[(size_t) i]));
    CHECK(d < 1e-12, "text positions (t = h = w) give the plain RoPE");
    y = x; rope_apply(y, sec_b, pimg, rd, base);
    int changed = 0, same_pairs = 0;
    for (int i = 0; i < half; ++i) {
        const bool diff = std::fabs(y[(size_t) i] - t1[(size_t) i]) > 1e-9 || std::fabs(y[(size_t) (i + half)] - t1[(size_t) (i + half)]) > 1e-9;
        const int st = qwen4::mrope_stream(i, sec_b);
        if (diff) { ++changed; if (st != 1 && st != 2) ok = false; } else ++same_pairs;
    }
    CHECK(ok && changed == 3 && same_pairs == 5, "an image position (h = 9, w = 7) changes only the pairs of the h and w streams (3 of 8)");
}

// ---- case 3: hyper-connection oracle ----
static void case3() {
    struct G { int hidden, hc, lr; };
    for (const G g : {G{24, 3, 5}, G{40, 4, 7}}) {
        const int dim = g.hc * g.hidden;
        std::vector<float> R((size_t) dim), wn((size_t) dim), bo((size_t) g.hidden);
        std::vector<uint16_t> wd((size_t) g.lr * dim), wu((size_t) dim * g.lr), wi((size_t) g.hc * dim);
        for (auto& v : R) { v = frand() * 2; }
        for (auto& v : wn) { v = 0.5f + std::fabs(frand()); }
        for (auto& v : bo) { v = frand(); }
        for (auto& v : wd) { v = hc_oracle::f_to_bf16(frand() * 0.3f); }
        for (auto& v : wu) { v = hc_oracle::f_to_bf16(frand() * 0.8f); }
        for (auto& v : wi) { v = hc_oracle::f_to_bf16(frand() * 0.3f); }
        std::vector<double> m1, i1, m2, i2;
        hc_oracle::read_one(R.data(), wn.data(), wd.data(), wu.data(), wi.data(), 1e-12f, g.hidden, g.hc, g.lr, m1, i1);
        std::vector<float> R2 = R; for (auto& v : R2) v *= 16.0f;
        hc_oracle::read_one(R2.data(), wn.data(), wd.data(), wu.data(), wi.data(), 1e-12f, g.hidden, g.hc, g.lr, m2, i2);
        double dm = 0; for (int d = 0; d < g.hidden; ++d) dm = std::fmax(dm, std::fabs(m1[(size_t) d] - m2[(size_t) d]));
        CHECK(dm < 1e-6, ("RMSNorm is scale invariant: R x 16 gives the same mixed (hidden " + std::to_string(g.hidden) + ", hc " + std::to_string(g.hc) + ")").c_str());
        // the mean over the streams: with identical streams and identical gates the mixed equals one stream's gated xn, not hc times it
        std::vector<float> Rs((size_t) dim), wns((size_t) dim);
        for (int c = 0; c < g.hc; ++c) for (int d = 0; d < g.hidden; ++d) { Rs[(size_t) (c * g.hidden + d)] = R[(size_t) d]; wns[(size_t) (c * g.hidden + d)] = 1.0f; }
        std::vector<uint16_t> wz((size_t) dim * g.lr, 0);   // zero up weights: gate = sigmoid(0) = 0.5 everywhere
        std::vector<double> m3, i3;
        hc_oracle::read_one(Rs.data(), wns.data(), wd.data(), wz.data(), nullptr, 1e-6f, g.hidden, g.hc, g.lr, m3, i3);
        double ms = 0; for (int d = 0; d < g.hidden; ++d) ms += (double) R[(size_t) d] * R[(size_t) d]; ms /= g.hidden;
        const double rs = 1.0 / std::sqrt(ms + (double) 1e-6f);
        double dmean = 0; for (int d = 0; d < g.hidden; ++d) dmean = std::fmax(dmean, std::fabs(m3[(size_t) d] - 0.5 * R[(size_t) d] * rs));
        if (!(dmean < 1e-9)) std::printf("  dmean %g i3.size %zu i3[0] %g\n", dmean, i3.size(), i3.empty() ? -1.0 : i3[0]);
        CHECK(dmean < 1e-9 && i3.size() == (size_t) g.hc && i3[0] == 0.0, "mean over streams (not the sum): equal streams, gate 0.5 give 0.5 * xn; no w_inject gives no injection");
        std::vector<double> Rd(R.begin(), R.end()); std::vector<float> zero((size_t) g.hc, 0.0f);
        hc_oracle::write_one(Rd.data(), bo.data(), zero.data(), g.hidden, g.hc);
        bool plain = true; for (int c = 0; c < g.hc; ++c) for (int d = 0; d < g.hidden; ++d) plain = plain && std::fabs(Rd[(size_t) (c * g.hidden + d)] - ((double) R[(size_t) (c * g.hidden + d)] + bo[(size_t) d])) < 1e-12;
        CHECK(plain, "write with a zero injection is a plain residual add (2 sigmoid(0) = 1)");
    }
}

// ---- case 4: the sparse top_k indexer ----
// cell scores: score[j] = sum_h relu(dot(pooled[cb], q[h])), cb = min(j / r, n_bid); += 1e9 for the cells of the incomplete tail (qsa.hpp:253-262)
static std::vector<float> index_scores(const std::vector<float>& pooled, int n_bid, const std::vector<float>& q, int heads, int dim, int r, int n_kv, bool relu_of_sum) {
    std::vector<float> s((size_t) n_kv);
    for (int j = 0; j < n_kv; ++j) {
        const int cb = std::min(j / r, n_bid);
        double acc = 0, sum_dots = 0;
        for (int h = 0; h < heads; ++h) {
            double dot = 0; for (int d = 0; d < dim; ++d) dot += (double) pooled[(size_t) cb * dim + d] * q[(size_t) h * dim + d];
            acc += std::fmax(dot, 0.0); sum_dots += dot;
        }
        s[(size_t) j] = (float) (relu_of_sum ? std::fmax(sum_dots, 0.0) : acc);
        if (j >= (n_kv / r) * r) s[(size_t) j] += 1e9f;
    }
    return s;
}
// the selection, form 1: sort by (score descending, index ascending), take width, sort the ids ascending
static std::vector<int> select_sort(const std::vector<float>& s, int width) {
    std::vector<int> idx(s.size()); std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return s[(size_t) a] > s[(size_t) b]; });
    idx.resize((size_t) width); std::sort(idx.begin(), idx.end());
    return idx;
}
// form 2: the threshold form: the width-th largest value T; all cells above T, then the cells equal to T by ascending index until the width is full
static std::vector<int> select_threshold(const std::vector<float>& s, int width) {
    std::vector<float> c = s; std::nth_element(c.begin(), c.begin() + (width - 1), c.end(), std::greater<float>());
    const float T = c[(size_t) (width - 1)];
    std::vector<int> o; int need = width;
    for (size_t j = 0; j < s.size(); ++j) if (s[j] > T) { o.push_back((int) j); --need; }
    for (size_t j = 0; j < s.size() && need > 0; ++j) if (s[j] == T) { o.push_back((int) j); --need; }
    std::sort(o.begin(), o.end());
    return o;
}
static void case4() {
    struct C { int dim, heads, top_k, r, n_kv; };
    for (const C c : {C{16, 4, 12, 4, 61}, C{24, 3, 40, 4, 203}}) {
        const int n_bid = c.n_kv / c.r;
        std::vector<float> pooled((size_t) (n_bid + 1) * c.dim), q((size_t) c.heads * c.dim);
        for (auto& v : pooled) { v = frand(); }
        for (auto& v : q) { v = frand(); }
        const int width = std::min(c.n_kv, c.top_k + c.r - 1);   // qsa_selection_width (qsa.hpp:133-136)
        const std::string tag = " (idx_dim " + std::to_string(c.dim) + ", top_k " + std::to_string(c.top_k) + ", n_kv " + std::to_string(c.n_kv) + ")";
        const std::vector<float> s = index_scores(pooled, n_bid, q, c.heads, c.dim, c.r, c.n_kv, false);
        const std::vector<int> a = select_sort(s, width), b = select_threshold(s, width);
        CHECK(a == b && (int) a.size() == width, ("two independent selections agree, width = min(n_kv, top_k + r - 1)" + tag).c_str());
        bool asc = std::is_sorted(a.begin(), a.end()) && std::adjacent_find(a.begin(), a.end()) == a.end();
        CHECK(asc, ("the ids are ascending and unique" + tag).c_str());
        bool tail = true; for (int j = (c.n_kv / c.r) * c.r; j < c.n_kv; ++j) tail = tail && std::binary_search(a.begin(), a.end(), j);
        CHECK(tail, ("the cells of the incomplete tail are always selected (1e9 bias)" + tag).c_str());
        // the per-head ReLU differs from the ReLU of the sum
        const std::vector<float> s2 = index_scores(pooled, n_bid, q, c.heads, c.dim, c.r, c.n_kv, true);
        int differ = 0; for (size_t j = 0; j < s.size(); ++j) differ += s[j] != s2[j];
        CHECK(differ > 0, ("per-head ReLU is not the ReLU of the sum on this data" + tag).c_str());
        // ties: all scores equal -> the lowest indexes win (ascending-index rule)
        std::vector<float> flat((size_t) c.n_kv, 1.0f);
        const std::vector<int> t = select_sort(flat, width);
        bool low = true; for (int i = 0; i < width; ++i) low = low && t[(size_t) i] == i;
        CHECK(low && select_threshold(flat, width) == t, ("ties break by ascending index" + tag).c_str());
    }
    // under the bound the selection is the identity (qsa.hpp:128-131)
    const int n_kv = 20, top_k = 40, r = 4;
    std::vector<float> s((size_t) n_kv); for (auto& v : s) v = frand();
    const std::vector<int> id = select_sort(s, std::min(n_kv, top_k + r - 1));
    bool ident = (int) id.size() == n_kv; for (int i = 0; i < n_kv && ident; ++i) ident = id[(size_t) i] == i;
    CHECK(ident, "n_kv below top_k + r - 1: the selection is the identity");
}

// ---- case 5: B0-26 ----
static void case5() {
    qwen4::TrunkDims a, b; std::string why;
    qwen4::trunk_dims_from_facts(make_facts(13, 64, 4, 32, 3, 8, 16, 2, 4, 1000), 12, a, &why);
    qwen4::trunk_dims_from_facts(make_facts(9, 96, 3, 64, 4, 12, 32, 1, 2, 777), 6, b, &why);
    const qwen4::HeadMem ha = qwen4::head_mem_plan(a, 64LL * 1000 * 34 / 32), hb = qwen4::head_mem_plan(b, 123456789);
    CHECK(ha.logits_buf_b == 12LL * 1000 * 4 && hb.logits_buf_b == 6LL * 777 * 4, "logits_buf_b == M_max * V * sizeof(float) for two (V, M_max)");
    CHECK(ha.head_weights_b == 64LL * 1000 * 34 / 32 && hb.head_weights_b == 123456789 && ha.vocab == 1000 && hb.m_max == 6, "head_weights_b, vocab, m_max are carried");
    const std::string line = qwen4::head_mem_line(hb);
    CHECK(line == "[one-mem] MEM head_weights_b=123456789 logits_buf_b=18648 vocab=777 m_max=6", "the MEM row text");
    qwen4::TrunkDims c;
    qwen4::trunk_dims_from_facts(make_facts(9, 96, 3, 64, 4, 12, 32, 1, 2, 777), 8, c, &why, 36);
    const qwen4::HeadMem hc = qwen4::head_mem_plan(c, 123456789);
    CHECK(hc.m_max == 36 && hc.logits_buf_b == 36LL * 777 * 4, "head_mem_plan sizes logits_buf_b and m_max by batch_cap()");
    CHECK(qwen4::head_mem_line(hc) == "[one-mem] MEM head_weights_b=123456789 logits_buf_b=111888 vocab=777 m_max=36", "MEM room line shows batch_cap()");
    const qwen4::TrunkPlan pl = qwen4::trunk_plan(a);
    CHECK(pl.hc_stream_b == 12LL * 3 * 64 * 4 && pl.gdn_state_b == 4LL * 16 * 16 * 4 && pl.gdn_conv_hist_b == (2 * 16 * 2 + 64) * 3LL * 4, "the buffer plan: stream [M_max, hc * hidden], GDN state [rank, S, S], conv history [C, kernel - 1]");
}

// ---- case 7: Conflict C4 ----
static void case7() {
    namespace K = strata::kernels;
    const int KM = K::kVerifyMaxT;
    bool ok = true;
    for (int n : {1, KM, KM + 1, 3 * KM + 5}) { int next = 0; for (int i = 0; i < K::gdn_chunk_count(n); ++i) { const K::GdnChunk c = K::gdn_chunk(n, i); ok = ok && c.t0 == next && c.n >= 1 && c.n <= KM; next += c.n; } ok = ok && next == n; }
    CHECK(ok, "gdn_chunk: no chunk holds more than kVerifyMaxT tokens, the chunks cover the window");
    CHECK(K::gdn_chunk_count(0) == 0 && K::gdn_chunk_count(1) == 1 && K::gdn_chunk_count(KM + 1) == 2, "gdn_chunk_count at the edges");
    qwen4::TrunkDims a; std::string why;
    qwen4::trunk_dims_from_facts(make_facts(13, 64, 4, 32, 3, 8, 128, 2, 4, 1000), 12, a, &why);
    CHECK(qwen4::state_size_ok(a, 128, &why) && !qwen4::state_size_ok(a, 64, &why) && why.find("128") != std::string::npos, "state-size guard: m.ssm.state_size must equal the compiled state size");
}

// ---- case 9: continuation 1: the layer loop, the allocation plan ----
struct FakeHooks {
    std::vector<std::string> log;
    int64_t fail_attn = -1, fail_ffn = -1;
    bool attn_block(int64_t il, bool is_qsa, int) { log.push_back(std::string(is_qsa ? "Q" : "G") + std::to_string((long long) il) + "a"); return il != fail_attn; }
    bool ffn_block(int64_t il, int) { log.push_back("f" + std::to_string((long long) il)); return il != fail_ffn; }
    bool ple_block(int64_t il, int) { log.push_back("p" + std::to_string((long long) il)); return true; }   // fix turn 2: the PLE hook (m.ple.layers)
};
static void case9() {
    qwen4::TrunkDims a; std::string why;
    qwen4::trunk_dims_from_facts(make_facts(13, 64, 4, 32, 3, 8, 128, 2, 4, 1000), 12, a, &why);   // 12 trunk layers + 1 drafter, QSA at 3, 7, 11
    FakeHooks h;
    CHECK(qwen4::trunk_layer_loop(a, h, 5, &why) && (int) h.log.size() == 24, "layer loop: attention block then FFN block of each of the n_trunk layers (24 calls)");
    CHECK(h.log[0] == "G0a" && h.log[1] == "f0" && h.log[6] == "Q3a" && h.log[7] == "f3" && h.log[22] == "Q11a", "layer loop: order G0 f0 ..., QSA at layers 3, 7, 11, the drafter layer is not run");
    FakeHooks h2; h2.fail_ffn = 5;
    CHECK(!qwen4::trunk_layer_loop(a, h2, 5, &why) && why.find("layer 5") != std::string::npos && h2.log.back() == "f5", "layer loop: the first failed block stops the loop and names the layer");
    FakeHooks h3;
    CHECK(!qwen4::trunk_layer_loop(a, h3, 13, &why) && !qwen4::trunk_layer_loop(a, h3, 0, &why) && h3.log.empty(), "layer loop: n_tok above m_forest_cap or below 1 is refused before any block runs");
    // fix turn 2: the PLE hook at m.ple.layers = {1, 5} (a second configuration): p<il> before the attention block of that layer only
    Facts fp = make_facts(13, 64, 4, 32, 3, 8, 128, 2, 4, 1000);
    fp.kv["ple.layers"] = "1,5"; fp.kv["ple.conv_kernel"] = "4"; fp.kv["ple.ngram_size"] = "3";
    qwen4::TrunkDims ap5;
    CHECK(qwen4::trunk_dims_from_facts(fp, 12, ap5, &why) && ap5.ple_layers == std::vector<int64_t>({1, 5}) && ap5.ple_history() == 9, "dims: m.ple.layers = {1, 5}, history (4 - 1) x 3 = 9");
    FakeHooks hp;
    CHECK(qwen4::trunk_layer_loop(ap5, hp, 5, &why) && (int) hp.log.size() == 26 && hp.log[2] == "p1" && hp.log[3] == "G1a" && hp.log[11] == "p5" && hp.log[12] == "G5a",
          "layer loop: the PLE hook runs at layers 1 and 5 only, each time before the attention block of its layer (26 calls)");
    const qwen4::TrunkPlan p = qwen4::trunk_plan(a);
    const qwen4::TrunkAllocPlan ap = qwen4::trunk_alloc_plan(a, p);
    CHECK(ap.n_gdn == 9 && ap.total_b == p.total_b + 9 * (p.gdn_conv_hist_b + p.gdn_state_b) && ap.total_b > p.total_b, "alloc plan: the GDN conv history and state exist once per GDN layer (9 of 12)");
}

int main(int argc, char** argv) {
    (void) argc; (void) argv;
    case1(); case2(); case3(); case4(); case5(); case7(); case9();
    std::printf("%s\n", fails == 0 ? "ALL PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}
