// ds_adapt_test.cpp - U-ADAPT-DS4 (15 Dec 2026): the policy values of the DeepSeek rules are data rows of the pair file. ASD-STE100.
// Orders of Mo (15 Dec 2026): "Levers need to work adaptively for different models and hardware pcs" and "Not hardcoded".
// Run by e5/DS-ADAPT.sh: ds_adapt_test <engine/data/one folder> <work folder>. Host test: g++ only (no CUDA, no model file, no card).
// What it checks:
//   TABLE  each row of ds4_one_rows::defs() that is needed is in the real DeepSeek pair file and in its range; load() accepts the real file.
//   FAULT  a pair file without a needed row, with a row out of range, or no pair file: load() refuses and the text names each row.
//   SAME   with the rows of the real pair file, each rule gives the answer of the OLD formula (the formulas of 7236b851 are copied below with their literals) on a grid: the value of today is kept.
//   ADAPT  with rows of invented values (primes), each rule follows the rows; the rules hold no number of their own.
// The old formulas below are the only place where the old numbers stay: they are the reference of the SAME case (a test may hold literals).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "dsv41/ds4_one_rows.hpp"

static int g_fail = 0, g_ok = 0;
static void check(bool c, const char* what) {
    if (c) { ++g_ok; return; }
    ++g_fail;
    std::printf("FAIL %s\n", what);
}
#define CHECK(c) check((c), #c)

// ---- the OLD rules of 7236b851 (ds4_experts_rule.hpp, ds4_ring_link.hpp) with their literals: the reference of the SAME case.
static int old_experts(int requested, uint64_t vram_bytes, int model_k, bool integrated) {   // :94-97, the box case (no RDNA4 card)
    if (model_k <= 1) return model_k;
    int n = requested;
    if (n < 1) n = integrated || (vram_bytes != 0 && vram_bytes <= (16ull << 30)) ? 5 : model_k;
    if (n > model_k) n = model_k;
    return n < 1 ? 1 : n;
}
static int old_chunk(bool own_default, double gpu_share, bool gguf_copy, bool file_experts, bool hip, uint64_t min_vram, int big, bool multi_tp, bool v026) {   // :84-97
    if (v026) multi_tp = false;
    if ((own_default || multi_tp) && gpu_share >= 0.5) return 1024;
    if (gguf_copy && !hip && min_vram >= (10ull << 30)) return 4096;
    if (file_experts && !hip && min_vram != 0 && min_vram < (16ull << 30)) return 4096;
    return file_experts ? big : 2048;
}
static int old_ring(double share, double room_bytes, int n_dev, bool integrated, bool hip, bool v026) {   // :156-165
    if (v026) return share >= 1.0 / 1.3 ? 16 : 400;
    const double GB = 1e9;
    const double per_dev = n_dev > 0 ? room_bytes / (double) n_dev : 0.0;
    const double streamed = std::min(1200.0, std::max(400.0, room_bytes / GB * 64.0));
    if (integrated || !hip) return share >= 1.0 / 1.3 ? 16 : (int) streamed;
    if (share >= 0.82) return 16;
    if (share >= 0.5) return (int) std::min(512.0, std::max(128.0, per_dev / GB * 8.0));
    return (int) streamed;
}
static int old_slab(int env, int chunk, int base, double spare, double bpr, double share, bool v026) {   // :127-141
    auto clampn = [&](int a) { return std::max(64, std::min(chunk, a) / 64 * 64); };
    if (v026 && env < 0) env = 0;
    if (env == 0) return base;
    if (env > 0) return clampn(env);
    int rows = base;
    if (share >= 0.5) rows = std::max(rows, clampn(1024));
    const int target = clampn(2048);
    if (target > rows) {
        const double extra = (double) (target - base) * bpr;
        if (spare >= extra * 1.25 + (256.0 * 1048576.0)) rows = target;
    }
    return rows;
}
static size_t old_base_mb(bool unified, size_t env_mb, bool v026) { return env_mb != 0 ? env_mb : (!v026 && unified ? 32 : 8); }   // :178-181
static int old_slots(double link, size_t stride, double room, int parts) {   // ds4_ring_link.hpp:20-33
    if (stride == 0 || parts <= 0) return parts;
    const double cap_b = std::min((double) ((size_t) 400 << 20), room > 0 ? room / 16.0 : 1e300);
    const int cap = std::max(1, (int) (cap_b / (double) stride) / parts);
    const int want = link <= 0 ? cap : (double) stride / link >= 0.001 ? 1 : (int) (link * 0.010 / (double) stride);
    return std::max(1, std::min(cap, want)) * parts;
}

// group 2: the old formulas of ds4_model.cu (7236b851) with their literals.
static double old_commit_margin(uint64_t ram) { return std::max(8.0 * (double) (1ull << 30), ram == ~uint64_t{0} ? 0.0 : 0.1 * (double) ram); }   // :1759
static double old_uma_extra(double ctx) { return (4.0 + 2.0e-4 * std::max(0.0, ctx - 16384.0)) * (double) (1ull << 30); }   // :6704
static double old_uma_store(double ctx) { return 1.1e-4 * std::max(0.0, ctx - 16384.0); }   // :7592
static size_t old_watch(int tick, uint64_t avail) {   // :11272-11275 (the caller counts the tick)
    if (tick % 16 != 0) return 0;
    if (avail == ~uint64_t{0} || avail >= (4ull << 30)) return 0;
    return 1 + (size_t) (((5ull << 30) - avail) / (700ull << 20));
}
static double old_scratch_par(bool par) { return (par ? 1.5 : 0.4) * (1 << 30); }   // :3205
static double old_scratch_chunk() { return 400.0 * (1 << 20) + 1.1 * (1 << 30); }   // :3440 (the two terms that the line subtracts)
static double old_scratch_cache() { return 1.5 * (1 << 30); }   // :4372

// group 4: the old rules with the names of GPUs (ds4_experts_rule.hpp at 7236b851: 215-218, 221-224, 252-255).
static bool old_fast_attn(int env, bool gfx12, bool gfx1151win, bool v026) { if (env >= 0) return env != 0; return !v026 && (gfx12 || gfx1151win); }
static float old_dspark_cum(bool has_env, float env_value, bool gfx12, bool v026) { if (has_env) return env_value; return !v026 && gfx12 ? 0.5f : 0.0f; }
static bool old_dq_old(int env, bool gfx11, bool v026) { if (env >= 0) return env != 0; return v026 || gfx11; }   // the caller of 7236b851 (ds4_iq.cu:1672-1674) took a gfx11 device out first: env == 1

static std::string slurp(const std::string& p) {
    std::string s;
    if (FILE* f = std::fopen(p.c_str(), "rb")) {
        char b[4096];
        size_t n;
        while ((n = std::fread(b, 1, sizeof b, f)) > 0) s.append(b, n);
        std::fclose(f);
    }
    return s;
}
static void write(const std::string& p, const std::string& t) {
    if (FILE* f = std::fopen(p.c_str(), "wb")) { std::fputs(t.c_str(), f); std::fclose(f); }
}

// The rows of a pair file text (the reader of the engine: strata_op_pair_facts with a profile).
static bool load_text(const std::string& data, const std::string& work, const std::string& text, ds4_one_rows::Rows* out, std::string* why) {
    const std::string pf = work + "/pair.txt";
    write(pf, text);
    strata_one_facts f = {nullptr, 0, 0};
    const int rc = strata_op_pair_facts(&f, (data + "/one-profile.txt").c_str(), pf.c_str(), stderr);
    if (rc != 0) { strata_one_facts_free(&f); *why = "the pair file cannot be read"; return false; }
    *out = ds4_one_rows::from_facts(&f);
    strata_one_facts_free(&f);
    *why = ds4_one_rows::check(*out);
    return why->empty();
}

static std::string without_row(const std::string& text, const char* key) {   // the text with the line of one row removed
    std::string out, line;
    const std::string k = std::string(key) + " ";
    for (size_t i = 0; i <= text.size(); ++i) {
        if (i == text.size() || text[i] == '\n') {
            if (line.compare(0, k.size(), k) != 0) out += line + (i < text.size() ? "\n" : "");
            line.clear();
        } else line += text[i];
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::printf("usage: ds_adapt_test <engine/data/one> <work folder>\n"); return 64; }
    const std::string data = argv[1], work = argv[2];
    const std::string text = slurp(data + "/pair-msi-stealth16-a1vig-ds.txt");
    CHECK(!text.empty());

    // ---- TABLE: the real file
    ds4_one_rows::Rows real;
    std::string why;
    const bool real_ok = load_text(data, work, text, &real, &why);
    if (!real_ok) std::printf("FAIL TABLE the real DeepSeek pair file: %s\n", why.c_str());
    CHECK(real_ok);
    int needed = 0;
    for (const ds4_one_rows::Def& d : ds4_one_rows::defs()) {
        if (!d.need) continue;
        ++needed;
        char what[200];
        std::snprintf(what, sizeof what, "TABLE row %s is in the pair file with a CARRIED comment line before it", d.key);
        const size_t at = text.find(std::string("\n") + d.key + " ");
        bool commented = false;
        if (at != std::string::npos) {
            // a comment line of the group names the row or its group: a line that starts with "# " and holds "CARRIED" stands above the row, within 40 lines
            size_t from = text.rfind("# ---- U-ADAPT-DS4", at);
            commented = from != std::string::npos && text.find("CARRIED", from) != std::string::npos && text.find("CARRIED", from) < at;
        }
        check(commented, what);
    }
    CHECK(needed >= 28);

    // ---- FAULT
    {
        ds4_one_rows::Rows r;
        std::string w;
        CHECK(!load_text(data, work, without_row(text, "pair.stage.fit_mb"), &r, &w));
        CHECK(w.find("pair.stage.fit_mb") != std::string::npos);
        CHECK(!load_text(data, work, without_row(without_row(text, "pair.chunk.mid"), "pair.link.room_div"), &r, &w));
        CHECK(w.find("pair.chunk.mid") != std::string::npos && w.find("pair.link.room_div") != std::string::npos);
        CHECK(!load_text(data, work, text + "pair.chunk.share_min 7\n", &r, &w));   // the last row wins: 7 is out of 0 .. 1
        CHECK(w.find("pair.chunk.share_min") != std::string::npos);
        CHECK(!load_text(data, work, "", &r, &w));   // no row at all: every needed row is named
        CHECK(w.find("pair.pool.min_mib") != std::string::npos && w.find("pair.slab.base_mb") != std::string::npos);
        // an optional row is no fault when it is not there, and a good value is no fault
        CHECK(load_text(data, work, without_row(text, "pair.experts.active"), &r, &w));
        CHECK(!r.has("pair.experts.active"));
        // the start call: load() refuses with one [one-fault] line, and keeps the old rows
        strata_one_facts f = {nullptr, 0, 0};
        FILE* lg = std::tmpfile();
        CHECK(!ds4_one_rows::load(&f, lg));
        std::rewind(lg);
        char b[1024] = {0};
        const size_t n = std::fread(b, 1, sizeof b - 1, lg);
        b[n] = 0;
        std::fclose(lg);
        CHECK(std::strstr(b, "[one-fault] ds4:") != nullptr && std::strstr(b, "pair.stage.fit_mb") != nullptr);
        strata_one_facts_free(&f);
    }

    // ---- SAME: the rows of the real file give the answer of the old formulas
    const strata::ds4::ChunkRows cr = ds4_one_rows::chunk_rows(real);
    const strata::ds4::StageRows sr = ds4_one_rows::stage_rows(real);
    const strata::ds4::SlabRows lr = ds4_one_rows::slab_rows(real);
    const strata::ds4::LinkRows kr = ds4_one_rows::link_rows(real);
    {
        int bad = 0, n = 0;
        // experts a word: the box has a card of 16 GiB or less (the row says 5); every request and model count
        for (int req : {-1, 0, 1, 3, 5, 6, 9})
            for (int k : {1, 2, 5, 6, 8})
                for (uint64_t gib : {8ull, 12ull, 16ull}) {
                    ++n;
                    if (strata::ds4::experts_per_word(req, k, ds4_one_rows::experts_active(real, false)) != old_experts(req, gib << 30, k, false)) ++bad;
                    if (strata::ds4::experts_per_word(req, k, ds4_one_rows::experts_active(real, true)) != old_experts(req, gib << 30, k, false)) ++bad;   // v026: the same 5 on the box
                }
        CHECK(bad == 0 && n == 7 * 5 * 3);
        // the prompt chunk
        bad = n = 0;
        for (int own = 0; own < 2; ++own)
            for (double sh : {0.0, 0.3, 0.5, 0.86, 1.0})
                for (int gc = 0; gc < 2; ++gc)
                    for (int fe = 0; fe < 2; ++fe)
                        for (int hip = 0; hip < 2; ++hip)
                            for (uint64_t mv : {0ull, 6ull << 30, 10ull << 30, 12ull << 30, 16ull << 30, 24ull << 30})
                                for (int mt = 0; mt < 2; ++mt)
                                    for (int v = 0; v < 2; ++v) {
                                        ++n;
                                        if (strata::ds4::prefill_chunk_default(own, sh, gc, fe, hip, mv, 8192, cr, mt, v) != old_chunk(own, sh, gc, fe, hip, mv, 8192, mt, v)) ++bad;
                                    }
        CHECK(bad == 0 && n == 2 * 5 * 2 * 2 * 2 * 6 * 2 * 2);
        // the staging ring
        bad = n = 0;
        for (double sh : {0.0, 0.3, 0.5, 0.7, 0.7692, 0.7693, 0.81, 0.82, 0.9, 1.0})
            for (double room : {0.0, 2e9, 5e9, 6.4e9, 10e9, 13e9, 19e9, 40e9, 120e9})
                for (int nd : {0, 1, 2, 4})
                    for (int integ = 0; integ < 2; ++integ)
                        for (int hip = 0; hip < 2; ++hip)
                            for (int v = 0; v < 2; ++v) {
                                ++n;
                                if (strata::ds4::staging_ring_mb(sh, room, nd, integ, hip, sr, v) != old_ring(sh, room, nd, integ, hip, v)) ++bad;
                            }
        CHECK(bad == 0 && n == 10 * 9 * 4 * 2 * 2 * 2);
        // the attention slab
        bad = n = 0;
        for (int env : {-1, 0, 100, 4096})
            for (int chunk : {64, 1024, 2048, 4096, 8192})
                for (int base : {64, 256, 1024})
                    for (double spare : {-1e9, 0.0, 3e8, 1e9, 5e9, 1e12})
                        for (double bpr : {1e4, 2e5})
                            for (double sh : {0.0, 0.5, 0.9})
                                for (int v = 0; v < 2; ++v) {
                                    ++n;
                                    if (strata::ds4::attn_slab_rows(env, chunk, base, spare, bpr, sh, lr, v) != old_slab(env, chunk, base, spare, bpr, sh, v)) ++bad;
                                }
        CHECK(bad == 0 && n == 4 * 5 * 3 * 6 * 2 * 3 * 2);
        bad = n = 0;
        const size_t bmb = (size_t) real.get("pair.slab.base_mb"), umb = (size_t) real.get("pair.slab.base_mb_unified");
        for (int un = 0; un < 2; ++un)
            for (size_t env : {(size_t) 0, (size_t) 5})
                for (int v = 0; v < 2; ++v) {
                    ++n;
                    if (strata::ds4::attn_slab_base_mb(un, env, bmb, umb, v) != old_base_mb(un, env, v)) ++bad;
                }
        CHECK(bad == 0 && n == 8);
        // the ring of the host link
        bad = n = 0;
        for (double link : {0.0, 1e8, 1e9, 6e9, 25e9, 100e9})
            for (size_t stride : {(size_t) 0, (size_t) 3000000, (size_t) 19000000})
                for (double room : {0.0, 1e9, 13e9, 80e9})
                    for (int parts : {0, 1, 4}) {
                        ++n;
                        if (strata::ds4::ring_slots(link, stride, room, parts, kr) != old_slots(link, stride, room, parts)) ++bad;
                    }
        CHECK(bad == 0 && n == 6 * 3 * 4 * 3);
        // the three plain rows
        CHECK((uint64_t) real.get("pair.conv.min_free_mib") << 20 == (uint64_t) 8 << 30);
        CHECK((long long) real.get("pair.pool.min_mib") == 1536);
        // group 2: the arithmetic of ds4_model.cu
        bad = n = 0;
        for (uint64_t ram : {(uint64_t) 0, (uint64_t) 16e9, (uint64_t) 64e9, (uint64_t) 80e9, (uint64_t) 250e9, ~uint64_t{0}}) {
            ++n;
            if (ds4_one_rows::commit_margin_bytes(real, ram) != old_commit_margin(ram)) ++bad;
        }
        for (double ctx : {0.0, 4096.0, 16384.0, 16385.0, 32768.0, 100000.0, 400000.0}) {
            n += 2;
            if (ds4_one_rows::uma_gpu_extra_bytes(real, ctx) != old_uma_extra(ctx)) ++bad;
            if (ds4_one_rows::uma_store_ctx_gb(real, ctx) != old_uma_store(ctx)) ++bad;
        }
        for (int tick = 1; tick <= 64; ++tick)
            for (uint64_t avail : {(uint64_t) 0, (uint64_t) 1e9, (uint64_t) 3e9, (uint64_t) (4ull << 30) - 1, (uint64_t) (4ull << 30), (uint64_t) 9e9, ~uint64_t{0}}) {
                ++n;
                if (ds4_one_rows::store_watch_chunks(real, tick, avail) != old_watch(tick, avail)) ++bad;
            }
        for (int tick = 1; tick <= 64; ++tick) { ++n; if (ds4_one_rows::store_watch_due(real, tick) != (tick % 16 == 0)) ++bad; }   // the old text: ++tick % 16 != 0 returned before the read of the free RAM
        for (int par = 0; par < 2; ++par) { ++n; if (ds4_one_rows::scratch_par_bytes(real, par) != old_scratch_par(par)) ++bad; }
        n += 2;
        if (ds4_one_rows::scratch_chunk_bytes(real) != old_scratch_chunk()) ++bad;
        if (ds4_one_rows::scratch_cache_bytes(real) != old_scratch_cache()) ++bad;
        CHECK(bad == 0 && n == 6 + 14 + 64 * 7 + 64 + 2 + 2);
        // the plain rows hold the old values
        CHECK(ds4_one_rows::ram_margin_bytes(real) == (uint64_t) 8 << 30);
        CHECK(real.get("pair.store.threads") == 8 && real.get("pair.store.reserve_slots") == 192 && real.get("pair.store.leave_extra_slots") == 64 && real.get("pair.store.zc_percent") == 50);
        CHECK(real.get("pair.store.cap_parent_gb") == 48 && real.get("pair.store.os_reserve_gb") == 12 && real.get("pair.store.min_gb") == 4);
        CHECK(real.get("pair.mem.uma_headroom_gib") == 6 && real.get("pair.flow.readers") == 8 && real.get("pair.spec.waste") == 0.2);
        CHECK(real.get("pair.pick.max_tokens") == 2048 && real.get("pair.pick.res_share") == 0.9 && real.get("pair.dsload.reserve_mib") == 600);
        CHECK((float) real.get("pair.cache.margin") == 1.25f && (float) real.get("pair.cache.bonus") == 1.0f && (float) real.get("pair.cache.decay") == 0.9f);
        CHECK(real.get("pair.cache.inflight") == 8 && real.get("pair.cache.decay_every") == 256 && real.get("pair.cache.lru_need") == 1 && real.get("pair.cache.lru_win") == 8);
        CHECK(real.get("pair.cache.recent_fills") == 2 && real.get("pair.cache.recent_need") == 2 && real.get("pair.cache.recent_win") == 8);
        // group 4: on this PC (a CUDA build, no AMD GPU) each rule gives the answer of the old code with its "no AMD GPU" arguments
        {
            const bool row_fast = real.get("pair.attn.fast") != 0.0, row_dq = real.get("pair.dq.old_in_026") != 0.0;
            const float row_cum = (float) real.get("pair.draft.cum_min");
            bad = n = 0;
            for (int env = -1; env <= 1; ++env)
                for (int v = 0; v < 2; ++v) {
                    ++n; if (strata::ds4::fast_attn_default(env, row_fast, v != 0) != old_fast_attn(env, false, false, v != 0)) ++bad;
                    ++n; if (strata::ds4::dq_old_default(env, row_dq, v != 0) != old_dq_old(env, false, v != 0)) ++bad;
                    for (int he = 0; he < 2; ++he) {
                        ++n; if (strata::ds4::dspark_cum_value(he != 0, 0.37f, row_cum, v != 0) != old_dspark_cum(he != 0, 0.37f, false, v != 0)) ++bad;
                    }
                }
            CHECK(bad == 0 && n == 3 * 2 * 4);
            CHECK(real.get("pair.hw.rdna4_class") == 0.0);
            // the pinned copy: the share is compared with the row (the old text compared it with 0.5)
            bad = n = 0;
            for (double share : {0.0, 0.49, 0.4999999, 0.5, 0.5000001, 0.8, 1.0})
                for (int rd = 0; rd < 2; ++rd)
                    for (int huge = 0; huge < 2; ++huge)
                        for (int chunks = 0; chunks < 2; ++chunks)
                            for (int v = 0; v < 2; ++v)
                                for (int env = -1; env <= 1; ++env) {
                                    ++n;
                                    const bool oldr = env >= 0 ? env != 0 : (v ? false : ((huge != 0 || (rd != 0 && share >= 0.5)) && chunks != 0));
                                    if (strata::ds4::copy_pin_default(env, huge != 0, rd != 0, share, real.get("pair.copy.pin_share_min"), chunks != 0, v != 0) != oldr) ++bad;
                                }
            CHECK(bad == 0 && n == 7 * 2 * 2 * 2 * 2 * 3);
        }
    }

    // ---- ADAPT: invented rows (primes) move each rule; a rule holds no number of its own
    {
        std::string t = text;
        t += "pair.experts.active 3\npair.chunk.small 1031\npair.chunk.mid 4099\npair.chunk.dflt 2053\npair.chunk.share_min 0.53\n";
        t += "pair.stage.fit_mb 17\npair.stage.fit_share 0.59\npair.stage.streamed_min_mb 401\npair.stage.streamed_max_mb 1213\npair.stage.streamed_mb_per_gb 67\n";
        t += "pair.slab.rows_share 1088\npair.slab.rows_auto 2112\npair.slab.base_mb 11\npair.slab.base_mb_unified 37\n";
        t += "pair.link.max_mb 401\npair.link.room_div 17\npair.pool.min_mib 1537\npair.conv.min_free_mib 8209\n";
        ds4_one_rows::Rows r;
        std::string w;
        CHECK(load_text(data, work, t, &r, &w));
        // experts a word: the row (3) is the default; the request wins; the model count caps; no row = the model count
        CHECK(strata::ds4::experts_per_word(-1, 6, ds4_one_rows::experts_active(r, false)) == 3);
        CHECK(strata::ds4::experts_per_word(4, 6, ds4_one_rows::experts_active(r, false)) == 4);
        CHECK(strata::ds4::experts_per_word(-1, 2, ds4_one_rows::experts_active(r, false)) == 2);
        CHECK(strata::ds4::experts_per_word(-1, 6, 0) == 6);
        CHECK(strata::ds4::experts_per_word(-1, 6) == 6);   // the call of the ADAPT-2X2 case: no row, no limit of the card
        const strata::ds4::ChunkRows c2 = ds4_one_rows::chunk_rows(r);
        CHECK(strata::ds4::prefill_chunk_default(true, 0.6, false, false, false, 0, 8192, c2) == 1031);
        CHECK(strata::ds4::prefill_chunk_default(true, 0.52, false, false, false, 0, 8192, c2) == 2053);
        CHECK(strata::ds4::prefill_chunk_default(false, 0.0, true, true, false, 12ull << 30, 8192, c2) == 4099);
        const strata::ds4::StageRows s2 = ds4_one_rows::stage_rows(r);
        CHECK(strata::ds4::staging_ring_mb(0.6, 1e9, 1, false, false, s2) == 17);
        CHECK(strata::ds4::staging_ring_mb(0.1, 1e9, 1, false, false, s2) == 401);       // 1 GB x 67 = 67 -> the least 401
        CHECK(strata::ds4::staging_ring_mb(0.1, 40e9, 1, false, false, s2) == 1213);     // 40 GB x 67 -> the most 1213
        CHECK(strata::ds4::staging_ring_mb(0.1, 10e9, 1, false, false, s2) == 670);      // 10 GB x 67
        const strata::ds4::SlabRows l2 = ds4_one_rows::slab_rows(r);
        CHECK(strata::ds4::attn_slab_rows(-1, 8192, 256, 0.0, 1.0, 0.6, l2) == 1088);
        CHECK(strata::ds4::attn_slab_rows(-1, 8192, 256, 1e12, 1.0, 0.0, l2) == 2112);
        CHECK(strata::ds4::attn_slab_base_mb(true, 0, 11, 37) == 37 && strata::ds4::attn_slab_base_mb(false, 0, 11, 37) == 11);
        const strata::ds4::LinkRows k2 = ds4_one_rows::link_rows(r);
        CHECK(strata::ds4::ring_slots(0.0, 1048576, 1e15, 1, k2) == 401);   // no link read: the cap: 401 MiB of 1 MiB slots
        CHECK(strata::ds4::ring_slots(0.0, 1048576, 17.0 * 1048576.0 * 5, 1, k2) == 5);   // room / 17 = 5 slots
        // a measured ring of the pair wins over the rule, also under DS4_DEFAULTS=026
        std::string t3 = text + "pair.stage.ring_mib 777\n";
        ds4_one_rows::Rows r3;
        CHECK(load_text(data, work, t3, &r3, &w));
        const strata::ds4::StageRows s3 = ds4_one_rows::stage_rows(r3);
        CHECK(strata::ds4::staging_ring_mb(0.0, 1e9, 1, false, false, s3) == 777);
        CHECK(strata::ds4::staging_ring_mb(1.0, 1e9, 1, true, true, s3, true) == 777);
        // group 2: rows of invented values move the rules
        std::string t4 = text;
        t4 += "pair.store.floor_mib 1031\npair.store.commit_frac 0.37\npair.uma.gpu_base_gib 7\npair.uma.gpu_per_tok_gib 0.001\npair.uma.ctx_base_tok 1000\npair.uma.store_per_tok_gib 0.002\n";
        t4 += "pair.store.watch_every 3\npair.store.watch_low_mib 4099\npair.store.watch_to_mib 5101\npair.store.watch_step_mib 701\npair.scratch.par_gib 2\npair.scratch.nopar_gib 1\npair.scratch.chunk_mib 10\npair.scratch.chunk_gib 3\npair.scratch.cache_gib 5\n";
        ds4_one_rows::Rows r4;
        CHECK(load_text(data, work, t4, &r4, &w));
        CHECK(ds4_one_rows::ram_margin_bytes(r4) == (uint64_t) 1031 << 20);
        CHECK(ds4_one_rows::commit_margin_bytes(r4, (uint64_t) 100 << 20) == (double) ((uint64_t) 1031 << 20));       // the floor is larger than 0.37 of 100 MiB
        CHECK(ds4_one_rows::commit_margin_bytes(r4, (uint64_t) 10000 << 20) == 0.37 * (double) ((uint64_t) 10000 << 20));   // 0.37 of the RAM is larger than the floor
        CHECK(ds4_one_rows::uma_gpu_extra_bytes(r4, 1500.0) == (7.0 + 0.001 * 500.0) * 1073741824.0);
        CHECK(ds4_one_rows::uma_gpu_extra_bytes(r4, 900.0) == 7.0 * 1073741824.0);
        CHECK(ds4_one_rows::uma_store_ctx_gb(r4, 1500.0) == 0.002 * 500.0);
        CHECK(ds4_one_rows::store_watch_chunks(r4, 4, 1ull << 20) == 0 && ds4_one_rows::store_watch_chunks(r4, 3, 5000ull << 20) == 0);   // not a tick of 3; free above the low mark of 4099 MiB
        CHECK(ds4_one_rows::store_watch_chunks(r4, 3, 4000ull << 20) == 1 + (size_t) ((5101ull - 4000ull) / 701ull));           // 1 + 1101 / 701 = 2
        CHECK(ds4_one_rows::scratch_par_bytes(r4, true) == 2.0 * 1073741824.0 && ds4_one_rows::scratch_par_bytes(r4, false) == 1.0 * 1073741824.0);
        CHECK(strata::ds4::copy_pin_default(-1, false, true, 0.3, 0.25, true) && !strata::ds4::copy_pin_default(-1, false, true, 0.3, 0.35, true));   // a row of 0.25 or 0.35 moves the cut
        CHECK(ds4_one_rows::scratch_chunk_bytes(r4) == 10.0 * 1048576.0 + 3.0 * 1073741824.0 && ds4_one_rows::scratch_cache_bytes(r4) == 5.0 * 1073741824.0);
        // group 4: the rows of an RDNA4 PC and of a gfx11 PC give the answers that the old code gave for those GPUs (the table of the old rules, all arguments)
        {
            int bad = 0, n = 0;
            for (int env = -1; env <= 1; ++env)
                for (int v = 0; v < 2; ++v) {
                    ++n; if (strata::ds4::fast_attn_default(env, true, v != 0) != old_fast_attn(env, true, false, v != 0)) ++bad;     // an RDNA4 PC: pair.attn.fast 1
                    ++n; if (strata::ds4::fast_attn_default(env, true, v != 0) != old_fast_attn(env, false, true, v != 0)) ++bad;    // a Windows gfx1151 PC: pair.attn.fast 1
                    ++n; if (strata::ds4::dq_old_default(env, false, v != 0) != (env >= 0 ? env == 1 : false)) ++bad;               // a gfx11 PC: pair.dq.old_in_026 0 (the old early return: env == 1)
                    for (int he = 0; he < 2; ++he) {
                        ++n; if (strata::ds4::dspark_cum_value(he != 0, 0.37f, 0.5f, v != 0) != old_dspark_cum(he != 0, 0.37f, true, v != 0)) ++bad;   // an RDNA4 PC: pair.draft.cum_min 0.5
                    }
                }
            CHECK(bad == 0 && n == 3 * 2 * 5);
            // a number that no old code had moves the rule (the row is read, not a name)
            CHECK(strata::ds4::dspark_cum_value(false, 0.0f, 0.731f, false) == 0.731f && strata::ds4::dspark_cum_value(false, 0.0f, 0.731f, true) == 0.0f);
            CHECK(strata::ds4::dspark_cum_value(true, 0.11f, 0.731f, false) == 0.11f);
        }
    }

    // ---- HOT (DSTICK): the values of each tick and layer are baked by load(); a second load() call re-reads them (the engine calls load() one time at the start; the swap path does not call it); no map lookup on the hot path
    {
        auto live_load = [&](const std::string& t) {
            write(work + "/pair-hot.txt", t);
            strata_one_facts f = {nullptr, 0, 0};
            bool ok = strata_op_pair_facts(&f, (data + "/one-profile.txt").c_str(), (work + "/pair-hot.txt").c_str(), stderr) == 0 && ds4_one_rows::load(&f, stderr);
            strata_one_facts_free(&f);
            return ok;
        };
        const std::string a = text + "pair.hw.rdna4_class 1\npair.spec.waste 0.25\n"
                                     "pair.attn.fast 1\npair.dq.old_in_026 1\npair.cache.inflight 7\npair.store.watch_every 3\npair.store.watch_low_mib 1000\npair.store.watch_to_mib 2000\npair.store.watch_step_mib 100\n";
        const std::string b = text + "pair.hw.rdna4_class 0\npair.spec.waste 0.75\n"
                                     "pair.attn.fast 0\npair.dq.old_in_026 0\npair.cache.inflight 11\npair.store.watch_every 5\npair.store.watch_low_mib 3000\npair.store.watch_to_mib 4000\npair.store.watch_step_mib 250\n";
        const char* key = "DS4_SPEC_WASTE";
        const char* original = std::getenv(key);
        const bool was_set = original != nullptr;
        const std::string saved = was_set ? original : "";
        CHECK(unsetenv(key) == 0);
        CHECK(live_load(a));
        CHECK(ds4_one_rows::attn_fast() && ds4_one_rows::dq_old_in_026() && ds4_one_rows::cache_inflight() == 7);
        CHECK(ds4_one_rows::rowi("pair.hw.rdna4_class") == 1 && ds4_one_rows::rdna4_class());
        CHECK(ds4_one_rows::row("pair.spec.waste") == 0.25 && ds4_one_rows::spec_waste() == 0.25);
        CHECK(!ds4_one_rows::store_watch_due(1) && !ds4_one_rows::store_watch_due(2) && ds4_one_rows::store_watch_due(3));
        CHECK(ds4_one_rows::store_watch_chunks(3, 500ull << 20) == 1 + (size_t) ((1500ull << 20) / (100ull << 20)));
        CHECK(ds4_one_rows::store_watch_chunks(3, 1500ull << 20) == 0 && ds4_one_rows::store_watch_chunks(1, 500ull << 20) == 0);
        CHECK(live_load(b));   // a second load() call in the same process, other rows (not the swap path)
        CHECK(!ds4_one_rows::attn_fast() && !ds4_one_rows::dq_old_in_026() && ds4_one_rows::cache_inflight() == 11);
        CHECK(ds4_one_rows::rowi("pair.hw.rdna4_class") == 0 && !ds4_one_rows::rdna4_class());
        CHECK(ds4_one_rows::row("pair.spec.waste") == 0.75 && ds4_one_rows::spec_waste() == 0.75);
        CHECK(!ds4_one_rows::store_watch_due(3) && ds4_one_rows::store_watch_due(5));
        CHECK(ds4_one_rows::store_watch_chunks(5, 2000ull << 20) == 1 + (size_t) ((2000ull << 20) / (250ull << 20)));
        int bad = 0;   // the hot form gives the same answer as the map form of the same rows
        for (int t = 1; t < 40; ++t)
            for (uint64_t mib : {0ull, 500ull, 2999ull, 3000ull, 9000ull}) {
                if (ds4_one_rows::store_watch_chunks(t, mib << 20) != ds4_one_rows::store_watch_chunks(ds4_one_rows::live(), t, mib << 20)) ++bad;
                if (ds4_one_rows::store_watch_due(t) != ds4_one_rows::store_watch_due(ds4_one_rows::live(), t)) ++bad;
            }
        CHECK(bad == 0);

        // The override wins at load time and stays baked until the next load.
        CHECK(setenv(key, "0.5", 1) == 0);
        CHECK(live_load(a));
        CHECK(ds4_one_rows::row("pair.spec.waste") == 0.25 && ds4_one_rows::spec_waste() == 0.5);
        CHECK(setenv(key, "0.125", 1) == 0);
        CHECK(ds4_one_rows::spec_waste() == 0.5);
        CHECK(live_load(b));
        CHECK(ds4_one_rows::row("pair.spec.waste") == 0.75 && ds4_one_rows::spec_waste() == 0.125);
        CHECK(unsetenv(key) == 0);
        CHECK(ds4_one_rows::spec_waste() == 0.125);
        CHECK(live_load(b));
        CHECK(ds4_one_rows::spec_waste() == 0.75);
        if (was_set) CHECK(setenv(key, saved.c_str(), 1) == 0);
    }

    std::printf("ds_adapt: %d ok, %d fail\n", g_ok, g_fail);
    return g_fail == 0 ? 0 : 1;
}
