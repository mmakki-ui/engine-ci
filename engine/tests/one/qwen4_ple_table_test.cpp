// qwen4_ple_table_test.cpp - U-B3b-3 host test (DESIGN-QWEN4.md section 5, unit U-B3b-3, "3. Host test"). ASD-STE100. Needs g++ only (no CUDA, no model, no box).
// 1. ngram_mixed + ngram_rows + PleTable (Q8_0) with two RUNTIME geometries that are not the compiled one (2560 / 4 / 160 / 320,001,536):
//      A: a toy table, head width 64, 4 heads per n-gram (8 heads), 6000 rows.
//      B: the shape of the GSQ-RCO files (PR/LL-GSQ3.gguf-metadata.txt:41-48): hidden 2048, head width 128, 16 heads, the real multipliers, vocabulary sizes and offsets,
//         160,003,086 rows (a SPARSE file: only the rows that the test reads are written).
//    The gathered FP32 rows are bit identical between PleIo::Mmap (with and without the warm touch) and PleIo::Direct (row cache hits and misses), across the EOS history cuts,
//    and equal to an oracle that decodes Q8_0 in this file.
// 2. choose_ple_io picks Mmap at pc.mem.avail_gb = 57.71 and Direct at 24.0; the switches STRATA_ONE_PLE_IO and STRATA_ONE_PLE_WARM; a bad value is [one-fault] and exit 2.
// 3. The geometry checks (head width % 32, heads * width == hidden size, rows * blocks * 34 == tensor bytes), the STATE record, the format table for any head width.
// 4. The source of the engine files of this unit holds no compiled dimension (2560, 160, 320001536) where the unit removed it.
// Usage: qwen4_ple_table_test <engine/src folder> [temp folder]
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <fcntl.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

#include "qwen4/qwen4_ple.hpp"

namespace {

int g_fail = 0;
void ck(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

namespace K = ::strata::kernels;
namespace P = ::qwen4::ple;

// ---- a GGUF v3 writer: one tensor, the data section is a hole (sparse) that the test fills row by row ------------------------------------------------------------
void put32(std::vector<uint8_t>& b, uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back((uint8_t) (v >> (8 * i))); }
void put64(std::vector<uint8_t>& b, uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back((uint8_t) (v >> (8 * i))); }
void putstr(std::vector<uint8_t>& b, const std::string& s) { put64(b, s.size()); b.insert(b.end(), s.begin(), s.end()); }

// returns the file offset of the data section, 0 on error. type 8 = Q8_0; the tensor is [ne0, rows], the file is truncated to the exact size.
uint64_t write_table_file(const std::string& path, uint64_t ne0, uint64_t rows, uint32_t type, uint64_t row_b) {
    std::vector<uint8_t> h = {'G', 'G', 'U', 'F'};
    put32(h, 3); put64(h, 1); put64(h, 1);
    putstr(h, "general.architecture"); put32(h, 8); putstr(h, "qwen4toy");
    putstr(h, "per_layer_token_embd.weight"); put32(h, 2); put64(h, ne0); put64(h, rows); put32(h, type); put64(h, 0);
    while (h.size() % 32 != 0) h.push_back(0);
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return 0;
    std::fwrite(h.data(), 1, h.size(), f);
    std::fclose(f);
    if (::truncate(path.c_str(), (off_t) (h.size() + rows * row_b)) != 0) return 0;
    return h.size();
}
bool write_at(const std::string& path, uint64_t off, const uint8_t* p, size_t n) {
    const int fd = ::open(path.c_str(), O_WRONLY);
    if (fd < 0) return false;
    const ssize_t w = ::pwrite(fd, p, n, (off_t) off);
    ::close(fd);
    return w == (ssize_t) n;
}

// ---- Q8_0 rows, written here on purpose (not taken from the code under test) ---------------------------------------------------------------------------------------
uint16_t f32_to_f16(float f) {   // values used here are small multiples of 0.01 .. 0.13: round to nearest even
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u; int e = (int) ((x >> 23) & 0xffu) - 127 + 15; uint32_t m = x & 0x7fffffu;
    if (e <= 0 || e >= 31) return (uint16_t) s;
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) (s | h);
}
float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16; const int e = (h >> 10) & 31; const uint32_t m = h & 0x3ffu;
    uint32_t x;
    if (e == 0) { if (m == 0) x = s; else { float v = std::ldexp((float) m, -24); uint32_t t; std::memcpy(&t, &v, 4); x = s | t; } }
    else x = s | ((uint32_t) (e - 15 + 127) << 23) | (m << 13);
    float f; std::memcpy(&f, &x, 4); return f;
}
std::vector<uint8_t> make_row_q8(uint64_t row, int head_dim) {
    std::vector<uint8_t> o;
    for (int b = 0; b < head_dim / 32; ++b) {
        const uint16_t d = f32_to_f16((float) ((row * 7 + (uint64_t) b) % 13 + 1) * 0.01f);
        o.push_back((uint8_t) (d & 0xff)); o.push_back((uint8_t) (d >> 8));
        for (int i = 0; i < 32; ++i) o.push_back((uint8_t) (int8_t) ((int) ((row * 31 + (uint64_t) b * 17 + (uint64_t) i * 5) % 251) - 125));
    }
    return o;
}
void oracle_row_q8(uint64_t row, int head_dim, float* out) {
    const std::vector<uint8_t> r = make_row_q8(row, head_dim);
    for (int b = 0; b < head_dim / 32; ++b) {
        const uint16_t d = (uint16_t) (r[(size_t) b * 34] | (r[(size_t) b * 34 + 1] << 8));
        const float df = f16_to_f32(d);
        for (int i = 0; i < 32; ++i) out[b * 32 + i] = df * (float) (int8_t) r[(size_t) b * 34 + 2 + (size_t) i];
    }
}

// ---- the oracle of the hash: an independent form of the rule (the whole history list, then the cut) ------------------------------------------------------------
void oracle_rows(const std::vector<int32_t>& tok, const std::vector<int32_t>& prev, const K::PleConsts& c, std::vector<uint32_t>* out) {
    const int ng = c.ngram_size, nh = c.n_heads(), n_prev = ng - 1;
    out->assign(tok.size() * (size_t) nh, 0);
    for (size_t i = 0; i < tok.size(); ++i) {
        std::vector<int64_t> hist;             // [own token, newest predecessor, ..., oldest predecessor]
        hist.push_back(tok[i]);
        for (int s = 1; s < ng; ++s) hist.push_back(prev[i * (size_t) n_prev + (size_t) (n_prev - s)]);
        for (int j = 1; j < ng; ++j)           // the first missing or EOS predecessor and every older one become EOS
            if (hist[(size_t) j] < 0 || hist[(size_t) j] == c.eos_token_id) { for (int k = j; k < ng; ++k) hist[(size_t) k] = c.eos_token_id; break; }
        for (int n = 2; n <= ng; ++n) {
            uint64_t mixed = 0;
            for (int k = 0; k < n; ++k) mixed ^= (uint64_t) hist[(size_t) k] * c.mult[k];
            for (int g = 0; g < c.heads_per_ngram; ++g) {
                const int h = (n - 2) * c.heads_per_ngram + g;
                (*out)[i * (size_t) nh + (size_t) h] = (uint32_t) (mixed % c.vocab[h] + c.offset[h]);
            }
        }
    }
}

uint32_t g_rng = 12345;
uint32_t rnd() { g_rng = g_rng * 1664525u + 1013904223u; return g_rng >> 8; }

bool same_bits(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

// ---- a child process: the exit code and the stderr text -----------------------------------------------------------------------------------------------------------
int run_child(const std::function<void()>& fn, std::string* err_text) {
    int pe[2];
    if (pipe(pe) != 0) return -1;
    std::fflush(stdout); std::fflush(stderr);
    const pid_t pid = fork();
    if (pid == 0) {
        dup2(pe[1], 2); close(pe[0]); close(pe[1]);
        fn();
        std::fflush(stderr);
        _exit(0);
    }
    close(pe[1]);
    char buf[512];
    ssize_t r;
    err_text->clear();
    while ((r = read(pe[0], buf, sizeof buf)) > 0) err_text->append(buf, (size_t) r);
    close(pe[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -2;
}
bool has(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

// ---- one geometry, whole check -------------------------------------------------------------------------------------------------------------------------------------
struct Case {
    const char* name;
    bool run_warm;
    K::PleConsts c;
    int64_t hidden;
    int n_tokens;
};

void run_case(const Case& cs, const std::string& tmp) {
    const std::string tag = cs.name;
    const K::PleConsts& c = cs.c;
    const int nh = c.n_heads(), hd = c.ple_head_dim;
    ck(nh * hd == cs.hidden, tag + ": n_heads * head width = hidden size (" + std::to_string(nh) + " x " + std::to_string(hd) + ")");
    std::string err;
    ck(K::ple_geometry_valid(c, cs.hidden, err), tag + ": ple_geometry_valid says yes: " + err);

    // tokens: random ids, id 0 (a real token), the EOS id, and runs; prev oldest first, -1 before the start of the text
    const int T = cs.n_tokens;
    std::vector<int32_t> tok((size_t) T), prev((size_t) T * (size_t) (c.ngram_size - 1), -1);
    for (int i = 0; i < T; ++i) {
        const uint32_t r = rnd() % 23;
        tok[(size_t) i] = r == 0 ? 0 : (r == 1 ? c.eos_token_id : (int32_t) (rnd() % 200000));
    }
    for (int i = 0; i < T; ++i)
        for (int s = 1; s < c.ngram_size; ++s) {
            const int j = i - s;                      // the predecessor s positions back
            prev[(size_t) i * (size_t) (c.ngram_size - 1) + (size_t) (c.ngram_size - 1 - s)] = j >= 0 ? tok[(size_t) j] : -1;
        }
    std::vector<uint32_t> rows((size_t) T * (size_t) nh), want;
    K::ngram_rows(tok.data(), prev.data(), T, c, rows.data());
    oracle_rows(tok, prev, c, &want);
    ck(rows == want, tag + ": ngram_rows equals the oracle (" + std::to_string(T) + " tokens, EOS and id 0 inside)");
    bool in_range = true;
    for (size_t i = 0; i < rows.size(); ++i) {
        const int h = (int) (i % (size_t) nh);
        if (rows[i] < c.offset[h] || (uint64_t) rows[i] >= c.offset[h] + c.vocab[h] || (uint64_t) rows[i] >= c.total_rows) in_range = false;
    }
    ck(in_range, tag + ": every row index is inside its head range and inside the table");
    {   // the cut: a token whose predecessor is EOS gives the same rows whatever lies before the EOS
        std::vector<int32_t> t2 = {7, c.eos_token_id, 9}, p2(4, -1), p3(4, -1);
        p2[0] = 100; p2[1] = c.eos_token_id; p2[2] = c.eos_token_id; p2[3] = 9;      // tokens[1] is EOS; its predecessors: 100 ... (only the shape of prev is used)
        std::vector<int32_t> a = {55}, pa = {1111, c.eos_token_id}, pb = {2222, c.eos_token_id};
        std::vector<uint32_t> ra((size_t) nh), rb((size_t) nh);
        if (c.ngram_size == 3) {
            K::ngram_rows(a.data(), pa.data(), 1, c, ra.data());
            K::ngram_rows(a.data(), pb.data(), 1, c, rb.data());
            ck(ra == rb, tag + ": an EOS predecessor cuts the older history (the rows do not depend on the id before it)");
        }
        (void) t2; (void) p3;
    }

    // ---- the files and the tables
    const uint64_t row_b = (uint64_t) (hd / 32) * 34u;
    const std::string path = tmp + "/ple_" + tag + ".gguf";
    const uint64_t data_off = write_table_file(path, (uint64_t) hd, c.total_rows, 8, row_b);
    ck(data_off != 0, tag + ": the sparse GGUF file with a table of " + std::to_string(c.total_rows) + " rows x " + std::to_string(row_b) + " B is written");
    // write the rows that the test reads (and one more, at the end of the table)
    std::vector<uint32_t> uniq = rows;
    uniq.push_back((uint32_t) (c.total_rows - 1));
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    bool wrote = true;
    for (uint32_t r : uniq) { const auto b = make_row_q8(r, hd); wrote = wrote && write_at(path, data_off + (uint64_t) r * row_b, b.data(), b.size()); }
    ck(wrote, tag + ": " + std::to_string(uniq.size()) + " rows written into the table");

    const size_t vals = (size_t) T * (size_t) nh * (size_t) hd;
    std::vector<float> oracle(vals);
    for (size_t i = 0; i < rows.size(); ++i) oracle_row_q8(rows[i], hd, oracle.data() + i * (size_t) hd);

    struct Arm { const char* nm; K::PleIo io; bool warm; bool lock; uint64_t cache_rows; };
    const Arm arms[] = {{"mmap", K::PleIo::Mmap, false, false, 0}, {"mmap+warm", K::PleIo::Mmap, true, false, 0}, {"direct", K::PleIo::Direct, false, false, 64},
                        {"direct (big cache)", K::PleIo::Direct, false, false, 1u << 14}};
    std::vector<std::vector<float>> by_batch, by_token;
    for (const Arm& a : arms) {
        if (a.warm && !cs.run_warm) { by_batch.push_back(by_batch.empty() ? std::vector<float>() : by_batch[0]); by_token.push_back(by_token.empty() ? std::vector<float>() : by_token[0]); continue; }   // B: a warm touch of a 21 GB hole costs minutes of page faults
        K::PleTable t;
        K::PleIoOptions io;
        io.mode = a.io; io.consts = &c; io.warm = a.warm; io.cache_rows = a.cache_rows; io.max_inflight = 64;
        std::string e;
        const bool ok = t.open(path, e, io);
        ck(ok, tag + " " + a.nm + ": PleTable::open with the runtime geometry: " + e);
        if (!ok) continue;
        ck(t.head_dim() == hd && t.n_heads() == nh && t.row_bytes() == row_b && t.rows() == c.total_rows && std::strcmp(t.format(), "Q8_0") == 0,
           tag + " " + a.nm + ": head_dim, n_heads, row_bytes, rows, format = " + std::to_string(t.head_dim()) + ", " + std::to_string(t.n_heads()) + ", " + std::to_string(t.row_bytes()) + ", " +
               std::to_string(t.rows()) + ", " + t.format());
        ck(t.warm() == a.warm && t.mode() == a.io, tag + " " + a.nm + ": warm() and mode() report what was asked");

        // gather_batch of all the tokens (n_tokens * n_heads rows; the mmap arm takes the threaded form when n >= 2048)
        std::vector<float> gb(vals, -1.0f);
        std::string ge;
        const bool okb = t.gather_batch(rows.data(), (size_t) T, gb.data(), ge);
        ck(okb && same_bits(gb.data(), oracle.data(), vals), tag + " " + a.nm + ": gather_batch equals the Q8_0 oracle, bit for bit, [T, n_heads * head width] (" + std::to_string(vals) + " values)" + ge);
        // token by token: gather (issue + collect) and the prefetch + issue/collect form
        std::vector<float> gt(vals, -1.0f), one((size_t) nh * hd);
        for (int i = 0; i < T; ++i) {
            if (i % 3 == 0) t.prefetch_rows(rows.data() + (size_t) i * nh);
            std::string ce;
            bool okk = true;
            if (i % 2 == 0) { t.gather(rows.data() + (size_t) i * nh, one.data()); }
            else { okk = t.issue(rows.data() + (size_t) i * nh) && t.collect(one.data(), ce); }
            if (!okk) { ck(false, tag + " " + a.nm + ": token " + std::to_string(i) + " issue/collect: " + ce); break; }
            std::memcpy(gt.data() + (size_t) i * nh * hd, one.data(), (size_t) nh * hd * sizeof(float));
        }
        t.wait_prefetches();
        ck(same_bits(gt.data(), oracle.data(), vals), tag + " " + a.nm + ": gather / issue + collect (with prefetch) equal the oracle, bit for bit");
        // the second pass: the direct arm with a row cache answers from the cache (hits), the same bits
        std::vector<float> gb2(vals, -2.0f);
        const bool okb2 = t.gather_batch(rows.data(), (size_t) T, gb2.data(), ge);
        ck(okb2 && same_bits(gb2.data(), oracle.data(), vals), tag + " " + a.nm + ": a second gather_batch (row cache hits for the direct arm) gives the same bits");
        if (a.io == K::PleIo::Direct) {
            const std::string rep = t.io_report();
            ck(!rep.empty() && has(rep, "cache"), tag + " " + a.nm + ": io_report: " + rep);
            if (a.cache_rows >= (1u << 14)) ck(has(rep, "row-cache hits") && rep.find(" 0.0% row-cache hits") == std::string::npos, tag + " " + a.nm + ": the row cache served rows (hits > 0)");
        }
        // a row past the table reads as zeros; the last row reads
        std::vector<uint32_t> edge(nh, (uint32_t) (c.total_rows - 1));
        edge[0] = (uint32_t) (c.total_rows + 5 > 0xFFFFFFFFu ? 0xFFFFFFF0u : c.total_rows + 5);
        std::vector<float> ge2((size_t) nh * hd, 3.0f), want2((size_t) nh * hd, 0.0f);
        for (int h = 1; h < nh; ++h) oracle_row_q8(c.total_rows - 1, hd, want2.data() + (size_t) h * hd);
        std::string ee;
        const bool oke = t.gather_batch(edge.data(), 1, ge2.data(), ee);
        ck(oke && same_bits(ge2.data(), want2.data(), want2.size()), tag + " " + a.nm + ": a row past the table is zeros, the last row of the table is read " + ee);
        by_batch.push_back(gb);
        by_token.push_back(gt);
        t.close();
        ck(!t.is_open(), tag + " " + a.nm + ": close()");
    }
    bool all_same = by_batch.size() == 4;
    for (size_t i = 1; i < by_batch.size(); ++i) all_same = all_same && same_bits(by_batch[0].data(), by_batch[i].data(), vals) && same_bits(by_token[0].data(), by_token[i].data(), vals);
    ck(all_same, tag + ": Mmap, Mmap warm and Direct (cache of 64 rows, cache of 16384 rows) give identical FP32 gathers");

    // ---- the guards of open
    {
        K::PleConsts wrong = c;
        wrong.ple_head_dim = hd + 32;       // another head width than the file's
        K::PleTable t; K::PleIoOptions io; io.consts = &wrong; io.mode = K::PleIo::Mmap;
        std::string e;
        { const bool r_ = !t.open(path, e, io) && has(e, "unexpected shape"); ck(r_, tag + ": a head width that is not the file's: open refuses (" + e + ")"); }
        K::PleConsts rows_bad = c;
        rows_bad.total_rows = c.total_rows + 1;
        K::PleIoOptions io2; io2.consts = &rows_bad; io2.mode = K::PleIo::Mmap;
        { const bool r_ = !t.open(path, e, io2) && has(e, "rows"); ck(r_, tag + ": a row count that is not the file's: open refuses (" + e + ")"); }
        K::PleConsts w33 = c;
        w33.ple_head_dim = 33;
        K::PleIoOptions io3; io3.consts = &w33; io3.mode = K::PleIo::Mmap;
        { const bool r_ = !t.open(path, e, io3) && has(e, "multiple of 32"); ck(r_, tag + ": a head width of 33 (not a multiple of 32): open refuses (" + e + ")"); }
    }
    ::unlink(path.c_str());
}

// the real metadata arrays of PR/LL-GSQ3.gguf-metadata.txt lines 41-48
const std::vector<uint64_t> kRealOffsets = {0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747};
const std::vector<uint64_t> kRealVocab = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
const std::vector<uint64_t> kRealMult = {23703573157769ull, 20109073645365ull, 8052911324071ull};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <engine/src folder> [temp folder]\n", argv[0]); return 2; }
    const std::string src = argv[1];
    std::string tmp;
    if (argc > 2) tmp = argv[2];
    else { const char* t = std::getenv("TMPDIR"); std::string tpl = std::string(t != nullptr && *t != '\0' ? t : "/tmp") + "/qwen4_ple_test.XXXXXX"; std::vector<char> b(tpl.begin(), tpl.end()); b.push_back(0); if (mkdtemp(b.data()) == nullptr) return 2; tmp = b.data(); }
    ::mkdir(tmp.c_str(), 0755);

    // ---- geometry A (toy) and B (the shape of the GSQ-RCO files) ----
    K::PleConsts a{};
    {
        K::PleConsts g{};
        g.ngram_size = 3; g.heads_per_ngram = 4; g.ple_head_dim = 64; g.eos_token_id = 4242; g.total_rows = 6000;
        // 8 heads, vocabulary sizes 701 ... (not a power of two, each head its own range), offsets = the running sum
        std::vector<uint64_t> voc, off;
        uint64_t at = 0;
        for (int h = 0; h < 8; ++h) { off.push_back(at); voc.push_back(701 + 6 * (uint64_t) h); at += voc.back(); }
        std::string e;
        ck(K::ple_consts_make(g, {1000003ull, 998244353ull, 12345678901ull}, voc, off, a, e), "geometry A: ple_consts_make: " + e);
    }
    K::PleConsts b{};
    {
        K::PleConsts g{};
        g.ngram_size = 3; g.heads_per_ngram = 8; g.ple_head_dim = 128; g.eos_token_id = 248044; g.total_rows = 160003086ull;
        std::string e;
        ck(K::ple_consts_make(g, kRealMult, kRealVocab, kRealOffsets, b, e), "geometry B (real GSQ-RCO metadata): ple_consts_make: " + e);
        ck(kRealOffsets.back() + kRealVocab.back() == g.total_rows, "geometry B: the last head range ends at row 160003086 = the table's rows");
    }
    ck(a.n_heads() != b.n_heads() && a.ple_head_dim != b.ple_head_dim && a.total_rows != b.total_rows && a.ngram_size == 3, "the two geometries differ in heads, head width and rows (and from the compiled 16 / 160 / 320001536)");
    ck(a.n_heads() != K::PLE_N_HEADS && b.ple_head_dim != K::PLE_HEAD_DIM && b.total_rows != K::PLE_TABLE_ROWS, "neither geometry is the compiled geometry");

    run_case({"A", true, a, 512, 300}, tmp);       // 300 tokens x 8 heads = 2400 rows: the threaded mmap batch path
    run_case({"B", false, b, 2048, 150}, tmp);      // 150 tokens x 16 heads = 2400 rows

    // ---- the compiled geometry is the default of PleConsts, and the legacy artifact constants still work ----
    {
        K::PleConsts d{};
        ck(d.ngram_size == K::NGRAM_SIZE && d.heads_per_ngram == K::HEADS_PER_NGRAM && d.ple_head_dim == K::PLE_HEAD_DIM && d.eos_token_id == K::PLE_EOS_TOKEN_ID && d.n_heads() == K::PLE_N_HEADS,
           "a PleConsts that a legacy caller fills (arrays only) keeps the compiled geometry");
        const K::PleConsts art = K::ple_artifact_consts();
        std::vector<int32_t> t = {5, 6, 7}, p = {-1, -1, 5, -1, 5, 6};
        std::vector<uint32_t> r(3 * 16), w;
        K::ngram_rows(t.data(), p.data(), 3, art, r.data());
        oracle_rows(t, p, art, &w);
        ck(r == w, "ple_artifact_consts + ngram_rows (the legacy call) equals the oracle");
    }

    // ---- ple_consts_make and ple_geometry_valid: the refusals ----
    {
        K::PleConsts g{}, out{};
        g.ngram_size = 3; g.heads_per_ngram = 8; g.ple_head_dim = 128; g.eos_token_id = 1; g.total_rows = 160003086ull;
        std::string e;
        { const bool r_ = !K::ple_consts_make(g, {1, 2}, kRealVocab, kRealOffsets, out, e) && has(e, "multipliers"); ck(r_, "ple_consts_make: 2 multipliers for a window of 3 -> refused (" + e + ")"); }
        std::vector<uint64_t> v0 = kRealVocab; v0[3] = 0;
        { const bool r_ = !K::ple_consts_make(g, kRealMult, v0, kRealOffsets, out, e) && has(e, "modulus of 0"); ck(r_, "ple_consts_make: a vocabulary size of 0 -> refused (" + e + ")"); }
        std::vector<uint64_t> o2 = kRealOffsets; o2[15] = 160003086ull;
        { const bool r_ = !K::ple_consts_make(g, kRealMult, kRealVocab, o2, out, e) && has(e, "reaches past"); ck(r_, "ple_consts_make: a head range past the table -> refused (" + e + ")"); }
        K::PleConsts g2 = g; g2.ple_head_dim = 100;
        { const bool r_ = !K::ple_geometry_valid(g2, 0, e) && has(e, "multiple of 32"); ck(r_, "ple_geometry_valid: head width 100 -> refused (" + e + ")"); }
        K::PleConsts g3 = g; g3.ngram_size = 1;
        { const bool r_ = !K::ple_geometry_valid(g3, 0, e); ck(r_, "ple_geometry_valid: ngram_size 1 -> refused (" + e + ")"); }
        K::PleConsts g4 = g; g4.heads_per_ngram = 100;
        { const bool r_ = !K::ple_geometry_valid(g4, 0, e); ck(r_, "ple_geometry_valid: more heads than the capacity -> refused (" + e + ")"); }
        { const bool r_ = !K::ple_geometry_valid(g, 2000, e) && has(e, "hidden size"); ck(r_, "ple_geometry_valid: 16 x 128 against hidden size 2000 -> refused (" + e + ")"); }
        ck(K::ple_geometry_valid(g, 2048, e), "ple_geometry_valid: 16 x 128 against hidden size 2048 -> ok");
    }

    // ---- the geometry from the facts ----
    {
        qwen4::Qwen4Facts m;
        auto join = [](const std::vector<uint64_t>& v) { std::string s; for (size_t i = 0; i < v.size(); ++i) { if (i) s += ','; s += std::to_string(v[i]); } return s; };
        m.kv["hidden_size"] = "2048"; m.kv["hc.count"] = "4"; m.kv["ple.dim"] = "128"; m.kv["ple.ngram_size"] = "3"; m.kv["ple.heads_per_ngram"] = "8";
        m.kv["ple.conv_kernel"] = "4"; m.kv["ple.eos_token_id"] = "248044"; m.kv["rms_eps"] = "1.0000000000000001e-06"; m.kv["ple.layers"] = "1";
        m.kv["ple.head_offsets"] = join(kRealOffsets); m.kv["ple.head_vocab_sizes"] = join(kRealVocab); m.kv["ple.layer_multipliers"] = join(kRealMult);
        P::PleGeometry g;
        std::string why;
        const bool ok = P::geometry_from_facts(m, 0, &g, &why);
        ck(ok, "geometry_from_facts: the facts of the GSQ-RCO files give a geometry: " + why);
        ck(ok && g.consts.total_rows == 160003086ull && g.consts.n_heads() == 16 && g.consts.ple_head_dim == 128 && g.geom.n_embd == 2048 && g.geom.hc == 4 && g.geom.conv_kernel == 4 &&
               g.geom.history_len == 9 && g.geom.dilation() == 3 && g.geom.stream_dim() == 8192 && g.layers.size() == 1 && g.layers[0] == 1 && std::fabs(g.geom.rms_eps - 1e-6f) < 1e-12f,
           "geometry_from_facts: rows (end of the last head range), 16 heads, width 128, n_embd 2048, hc 4, conv kernel 4, history_len = (4 - 1) * 3 = 9, dilation 3, D 8192, layers [1], eps 1e-6");
        ck(ok && std::memcmp(g.consts.mult, kRealMult.data(), 3 * sizeof(uint64_t)) == 0 && g.consts.vocab[15] == 10000339ull && g.consts.offset[15] == 150002747ull, "geometry_from_facts: multipliers, vocabulary sizes and offsets are the file's");
        // history_len follows ngram_size: another model with ngram_size 4, conv kernel 3 -> 6
        qwen4::Qwen4Facts m2 = m;
        m2.kv["ple.ngram_size"] = "4"; m2.kv["ple.conv_kernel"] = "3"; m2.kv["ple.heads_per_ngram"] = "4"; m2.kv["hidden_size"] = "1536"; m2.kv["ple.dim"] = "128";   // 3 * 4 = 12 heads x 128 = 1536
        m2.kv["ple.layer_multipliers"] = "3,5,7,11";
        std::vector<uint64_t> o12, v12; uint64_t at = 0;
        for (int h = 0; h < 12; ++h) { o12.push_back(at); v12.push_back(1009 + 2 * (uint64_t) h); at += v12.back(); }
        m2.kv["ple.head_offsets"] = join(o12); m2.kv["ple.head_vocab_sizes"] = join(v12);
        P::PleGeometry g2;
        const bool ok2 = P::geometry_from_facts(m2, 0, &g2, &why);
        ck(ok2 && g2.geom.history_len == (3 - 1) * 4, "geometry_from_facts: history_len = (conv_kernel - 1) * ngram_size = 8 for conv kernel 3 and ngram_size 4 (value " + std::to_string(g2.geom.history_len) + ")");
        qwen4::Qwen4Facts m3 = m; m3.kv.erase("ple.head_offsets");
        { const bool r_ = !P::geometry_from_facts(m3, 0, &g, &why) && has(why, "m.ple.head_offsets"); ck(r_, "geometry_from_facts: a missing fact is named: " + why); }
        qwen4::Qwen4Facts m4 = m; m4.kv["hidden_size"] = "2000";
        { const bool r_ = !P::geometry_from_facts(m4, 0, &g, &why) && has(why, "hidden size"); ck(r_, "geometry_from_facts: heads * width != hidden size is refused: " + why); }
    }

    // ---- validate_geometry (tensor bytes) ----
    {
        std::string why;
        ck(P::validate_geometry(b, 2048, 160003086ull * 4u * 34u, &why), "validate_geometry: rows * (128 / 32) * 34 = the tensor bytes -> ok");
        { const bool r_ = !P::validate_geometry(b, 2048, 160003086ull * 4u * 34u + 1, &why) && has(why, "bytes"); ck(r_, "validate_geometry: one byte more -> refused (" + why + ")"); }
        std::string e;
        const int rc = run_child([&] { P::require_geometry(b, 2048, 1234); }, &e);
        ck(rc == 2 && has(e, "[one-fault]") && has(e, "QWEN4_PLE"), "require_geometry with wrong tensor bytes: [one-fault] QWEN4_PLE, exit 2 (rc " + std::to_string(rc) + ")");
    }

    // ---- choose_ple_io: pc.mem.avail_gb = 57.71 -> Mmap; 24.0 -> Direct ----
    {
        strata_oc_facts pc;
        strata_oc_facts_init(&pc);
        strata_oc_set(&pc, "pc.mem.avail_gb", "57.71");
        strata_oc_set(&pc, "owner.min_avail_ram_gb", "6.0");
        const int64_t avail = P::avail_ram_bytes(&pc), floor_b = P::min_floor_bytes(&pc);
        ck(avail == (int64_t) (57.71 * 1073741824.0) && floor_b == 6 * 1073741824ll, "avail_ram_bytes and min_floor_bytes read pc.mem.avail_gb and owner.min_avail_ram_gb");
        const int64_t ple_b = (int64_t) (b.total_rows * (uint64_t) (b.ple_head_dim / 32) * 34u);       // 21.76e9 B (a Q8_0 table of geometry B)
        const int64_t arena = 8ll * 1073741824ll;                                                          // test data: a host arena of 8 GiB
        ::unsetenv("STRATA_ONE_PLE_IO");
        ck(P::choose_ple_io(ple_b, avail, floor_b, arena) == K::PleIo::Mmap, "choose_ple_io: avail 57.71 GiB (table 21.76e9 B + arena 8 GiB + floor 6 GiB) -> Mmap");
        strata_oc_set(&pc, "pc.mem.avail_gb", "24.0");
        const int64_t avail24 = P::avail_ram_bytes(&pc);
        ck(P::choose_ple_io(ple_b, avail24, floor_b, arena) == K::PleIo::Direct, "choose_ple_io: avail 24.0 GiB -> Direct");
        ck(P::choose_ple_io(100, 150, 30, 20) == K::PleIo::Mmap && P::choose_ple_io(100, 149, 30, 20) == K::PleIo::Direct, "choose_ple_io: the sum 100 + 30 + 20 = 150 fits an avail of 150, not of 149");
        ck(P::choose_ple_io(INT64_MAX, INT64_MAX, 1, 1) == K::PleIo::Direct, "choose_ple_io: a sum that does not fit in 63 bits is 'does not fit' (Direct)");
        ck(P::choose_ple_io(ple_b, -1, floor_b, arena) == K::PleIo::Direct, "choose_ple_io: a missing pc.mem.avail_gb gives Direct (no RAM is assumed)");
        ::setenv("STRATA_ONE_PLE_IO", "direct", 1);
        ck(P::choose_ple_io(ple_b, avail, floor_b, arena) == K::PleIo::Direct, "STRATA_ONE_PLE_IO=direct forces Direct on a 57.71 GiB box");
        ::setenv("STRATA_ONE_PLE_IO", "mmap", 1);
        ck(P::choose_ple_io(ple_b, avail24, floor_b, arena) == K::PleIo::Mmap, "STRATA_ONE_PLE_IO=mmap forces Mmap (the owner chose it)");
        ::setenv("STRATA_ONE_PLE_IO", "auto", 1);
        ck(P::choose_ple_io(ple_b, avail24, floor_b, arena) == K::PleIo::Direct, "STRATA_ONE_PLE_IO=auto is the default");
        ::setenv("STRATA_ONE_PLE_IO", "ram", 1);
        std::string e;
        int rc = run_child([&] { (void) P::io_pref_from_env(); }, &e);
        ck(rc == 2 && has(e, "STRATA_ONE_PLE_IO=ram"), "STRATA_ONE_PLE_IO=ram: [one-fault], exit 2 (rc " + std::to_string(rc) + ")");
        ::unsetenv("STRATA_ONE_PLE_IO");
        ::setenv("STRATA_ONE_PLE_WARM", "yes", 1);
        rc = run_child([&] { (void) P::warm_from_env(); }, &e);
        ck(rc == 2 && has(e, "STRATA_ONE_PLE_WARM=yes"), "STRATA_ONE_PLE_WARM=yes: [one-fault], exit 2 (rc " + std::to_string(rc) + ")");
        ::setenv("STRATA_ONE_PLE_WARM", "1", 1);
        ck(P::warm_from_env(), "STRATA_ONE_PLE_WARM=1 -> warm");
        ::setenv("STRATA_ONE_PLE_WARM", "0", 1);
        ck(!P::warm_from_env(), "STRATA_ONE_PLE_WARM=0 -> not warm");
        ::unsetenv("STRATA_ONE_PLE_WARM");
        ck(!P::warm_from_env(), "STRATA_ONE_PLE_WARM unset -> not warm");
        rc = run_child([&] { (void) P::make_io_options(&b, K::PleIo::Direct, true); }, &e);
        ck(rc == 2 && has(e, "STRATA_ONE_PLE_WARM=1 needs the Mmap"), "warm with the Direct I/O: [one-fault], exit 2 (rc " + std::to_string(rc) + ")");
        const K::PleIoOptions o = P::make_io_options(&b, K::PleIo::Mmap, true);
        ck(o.consts == &b && o.warm && o.mode == K::PleIo::Mmap, "make_io_options gives the geometry, the mode and the warm touch to PleTable::open");
        strata_oc_facts_free(&pc);
    }

    // ---- the format table for any head width ----
    {
        bool all = true;
        for (int i = 0; i < K::ple_format_count(); ++i) {
            const K::PleFormatInfo& f = K::ple_formats()[i];
            std::vector<uint8_t> row(f.row_bytes + 16, 0);
            for (size_t j = 0; j < row.size(); ++j) row[j] = (uint8_t) (j * 37 + 11);
            if (f.id == K::PleFormat::IQ4_NL || f.id == K::PleFormat::Q4_0 || f.id == K::PleFormat::Q5_0 || f.id == K::PleFormat::Q5_1 || f.id == K::PleFormat::Q8_0)
                for (int b2 = 0; b2 < K::PLE_HEAD_DIM / 32; ++b2) {   // a finite scale in each block (f16 0x2c00 = 0.0625)
                    const size_t bb = (size_t) b2 * (f.row_bytes / (K::PLE_HEAD_DIM / 32));
                    row[bb] = 0x00; row[bb + 1] = 0x2c;
                }
            std::vector<float> w1(K::PLE_HEAD_DIM), w2(K::PLE_HEAD_DIM);
            f.dequant(row.data(), 0.5f, w1.data());
            f.dequant_hd(row.data(), 0.5f, w2.data(), K::PLE_HEAD_DIM);
            const bool same = f.row_bytes_for(K::PLE_HEAD_DIM) == f.row_bytes && std::memcmp(w1.data(), w2.data(), w1.size() * sizeof(float)) == 0;
            all = all && same;
            if (!same) std::printf("      format %s: dequant_hd(160) differs from dequant\n", f.name);
        }
        ck(all, "every format: row_bytes_for(160) = row_bytes and dequant_hd(160) = dequant (bitwise)");
        const K::PleFormatInfo& q8 = K::ple_format_info(K::PleFormat::Q8_0);
        const K::PleFormatInfo& nv = K::ple_format_info(K::PleFormat::NVFP4);
        ck(q8.row_bytes_for(128) == 136 && q8.row_bytes_for(64) == 68 && q8.row_bytes_for(100) == 0 && K::ple_format_info(K::PleFormat::BF16).row_bytes_for(128) == 256 &&
               nv.row_bytes_for(128) == 72 && nv.row_bytes_for(120) == 0 && K::ple_format_info(K::PleFormat::F8_E4M3).row_bytes_for(128) == 128,
           "row_bytes_for: Q8_0 128 -> 136, 64 -> 68, 100 -> 0; BF16 128 -> 256; NVFP4 128 -> 72, 120 -> 0; FP8 128 -> 128");
    }

    // ---- no compiled dimension left where the unit removed it ----
    {
        auto slurp = [](const std::string& p) { std::ifstream f(p, std::ios::binary); std::stringstream ss; ss << f.rdbuf(); return ss.str(); };
        const std::string cu = slurp(src + "/kernels/cuda/native_ple_postops.cu");
        const std::string hdr = slurp(src + "/qwen4/qwen4_ple.hpp");
        ck(!cu.empty(), "native_ple_postops.cu is readable");
        auto nonum = [&](const std::string& s) {
            // a number token of the compiled geometry as a whole word (not inside a longer number)
            for (const char* w : {"2560", "10240", "320001536", "160", "128", "2048"}) {
                size_t at = 0;
                while ((at = s.find(w, at)) != std::string::npos) {
                    const bool l = at > 0 && std::isalnum((unsigned char) s[at - 1]);
                    const bool r = at + std::strlen(w) < s.size() && std::isalnum((unsigned char) s[at + std::strlen(w)]);
                    if (!l && !r) return std::string(w);
                    at += std::strlen(w);
                }
            }
            return std::string();
        };
        // strip comment lines: a comment may name the old value
        auto code_only = [](const std::string& s) { std::stringstream in(s); std::string line, out; while (std::getline(in, line)) { const size_t c = line.find("//"); out += line.substr(0, c) + "\n"; } return out; };
        ck(nonum(code_only(cu)).empty(), "native_ple_postops.cu: no 2560 / 10240 / 160 / 128 / 2048 / 320001536 in the code (found: '" + nonum(code_only(cu)) + "')");
        ck(nonum(code_only(hdr)).empty(), "qwen4_ple.hpp: no compiled dimension in the code (found: '" + nonum(code_only(hdr)) + "')");
        ck(cu.find("kCompiledGeometry") == std::string::npos && cu.find("constexpr int N") == std::string::npos, "native_ple_postops.cu: no kCompiledGeometry and no constexpr N / H / D");
    }

    std::printf("%s\n", g_fail == 0 ? "ALL PASS" : "FAILED");
    if (g_fail != 0) std::printf("FAILED %d\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
