// qwen4_picks_test.cpp - the pick recorder of the Qwen4 experts (qwen4_trace.hpp). ASD-STE100. Needs g++ and python3 only (no CUDA, no model, no box).
// Build (from engine/): g++ -std=c++17 -O1 -Wall -Wextra -Werror -pthread -I src -I include tests/one/qwen4_picks_test.cpp -o t
// Run: t <tree root> [scratch dir]      (the tree root holds tools/one/clean_check.py)
// Unit Q-REMOVE made this file from qwen4_trace_schema_test.cpp (U-B3c-1): the cases of the T record writer and of its loader left with those bodies (the one trace: core/one_trace.hpp).
// Case 1  the picks off: the recorder keeps no table, counts no step of the union and writes no file.
// Case 2  the pick table: add_picks and add_counts, picks.bin read by one_profile_read (the n_trunk rows) and one_profile_read_rows (with the drafter row); one_plan::cold_order on the file equals
//         the order on the oracle counts; the union histogram file; the u32 clamp; an id outside the range is counted in bad_ids; the acc totals of the draft positions.
// Case 3  the source of qwen4_trace.hpp holds no model or PC number; clean_check.py lint-names has 0 names without a row.
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "qwen4/qwen4_one_hub.hpp"   // one_profile_read, one_plan::cold_order (the core headers of the family)
#include "qwen4/qwen4_trace.hpp"

namespace {

int g_fail = 0;
void ck(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}
std::string slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
bool has(const std::string& s, const std::string& t) { return s.find(t) != std::string::npos; }
std::string run(const std::string& cmd, int* rc) {
    std::string out;
    std::FILE* p = ::popen((cmd + " 2>&1").c_str(), "r");
    if (p == nullptr) { *rc = -1; return out; }
    char b[512];
    while (std::fgets(b, sizeof b, p) != nullptr) out += b;
    const int st = ::pclose(p);
    *rc = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    return out;
}
namespace T = ::qwen4_trace;
using T::AccPos;

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: qwen4_picks_test <tree root> [scratch dir]\n"); return 2; }
    const std::string tree = argv[1];
    const char* tmpd = argc > 2 ? argv[2] : std::getenv("TMPDIR");
    const std::string tmp = std::string(tmpd != nullptr ? tmpd : "/tmp") + "/q4picks." + std::to_string((long) ::getpid());
    ::mkdir(tmp.c_str(), 0755);
    const std::string pk = tmp + "/picks.bin";
    const int NL = 9 /* m.num_hidden_layers */, NDR = 1 /* m.drafter.layers */, NE = 8 /* m.n_routed_experts */, TOPK = 2 /* m.num_experts_per_tok */, NT = NL - NDR;

    // ---------------------------------------------------------------- case 1: the picks off
    {
        T::recorder().configure(NL, NE, TOPK, 4);
        const int32_t ids[2] = {1, 2};
        T::recorder().add_picks(0, ids, 2);
        std::string why;
        ck(!T::pick_on() && T::recorder().picks().empty() && T::recorder().add_step_union(0, 3, 20) && T::recorder().union_hist().empty(), "off: no pick table, no union count");
        ck(!T::recorder().write_picks(tmp + "/never.bin", nullptr, &why) && has(why, "no pick table") && ::access((tmp + "/never.bin").c_str(), F_OK) != 0, "off: write_picks returns false, names the cause and writes no file");
    }

    T::pick_out() = pk;
    ck(T::pick_on(), "on: a path in pick_out() turns the recorder on");
    // ---------------------------------------------------------------- case 2: the pick table
    {
        // the oracle
        std::vector<uint64_t> oracle((size_t) NL * NE, 0ULL);
        std::srand(5);
        T::recorder().configure(NL, NE, TOPK, 4);   // a fresh table (the earlier ids0 call is dropped)
        for (int rep = 0; rep < 40; ++rep) {
            for (int layer = 0; layer < NL; ++layer) {
                int32_t ids[8];
                const int n = 2 + (rep + layer) % 7;
                for (int i = 0; i < n; ++i) {
                    ids[i] = (int32_t) ((std::rand() % NE) * ((layer % 3 == 0) ? 1 : (std::rand() % 2)));   // layers 1, 2, 4 .. skew to expert 0
                    ++oracle[(size_t) layer * NE + (size_t) ids[i]];
                }
                T::recorder().add_picks(layer, ids, n);
            }
        }
        const int32_t badids[3] = {-1, NE, 5};
        T::recorder().add_picks(2, badids, 3);
        ++oracle[(size_t) 2 * NE + 5];
        ck(T::recorder().picks() == oracle && T::recorder().bad_ids() == 2, "add_picks: the table equals the oracle; 2 ids outside 0 .. n_experts - 1 are counted in bad_ids");
        // a device table added through add_counts
        std::vector<uint64_t> dev((size_t) NL * NE, 0ULL);
        dev[(size_t) 4 * NE + 3] = 1000;
        T::recorder().add_counts(dev.data(), dev.size());
        oracle[(size_t) 4 * NE + 3] += 1000;
    }
    {
        // the file: write, read through the readers of the one core, the cold order
        std::string why;
        long long clamped = -1;
        T::recorder().configure(NL, NE, TOPK, 4);
        std::vector<uint64_t> oracle((size_t) NL * NE, 0ULL);
        for (int layer = 0; layer < NL; ++layer)
            for (int e = 0; e < NE; ++e) oracle[(size_t) layer * NE + e] = (uint64_t) ((layer * 7 + e * 13) % 11) * (e + 1) + (uint64_t) (e == layer % NE ? 5 : 0);
        oracle[(size_t) 2 * NE + 1] = 5000000000ULL;   // above u32: the clamp
        std::vector<uint64_t> feed = oracle;
        T::recorder().add_counts(feed.data(), feed.size());
        ck(T::recorder().add_step_union(0, 3, 20) && T::recorder().add_step_union(0, 3, 20) && T::recorder().add_step_union(1, 8, 20) && !T::recorder().add_step_union(1, 9, 20) && !T::recorder().add_step_union(1, 0, 20) &&
               !T::recorder().add_step_union(1, 3, 1) && T::recorder().add_step_union(1, 2, 1),
           "add_step_union: u in 1 .. min(n_experts, M_total * top_k): 3 steps taken; u = 9 (above n_experts), u = 0 and u = 3 at M_total = 1 (top_k 2) are refused");
        const std::string pf = tmp + "/picks2.bin";
        ck(T::recorder().write_picks(pf, &clamped, &why) && clamped == 1, "write_picks: the file is written, 1 count above u32 is clamped :: " + why);
        struct stat sb;
        ck(::stat(pf.c_str(), &sb) == 0 && (uint64_t) sb.st_size == (uint64_t) 4 * NL * NE, "the pick table has 4 x n_layers x n_experts bytes (no header: the rows form of the picks file)");
        std::vector<unsigned long long> got((size_t) NT * NE, 0ULL);
        char w[ONE_WHY_BYTES] = {0};
        const int rc1 = one_profile_read(pf.c_str(), NT, NE, got.data(), w);
        bool same = rc1 == 0;
        for (int k = 0; k < NT * NE && same; ++k) same = got[(size_t) k] == std::min<uint64_t>(oracle[(size_t) k], 0xFFFFFFFFULL);
        ck(same, std::string("one_profile_read(picks, n_trunk, n_experts) takes the first n_trunk rows and equals the counts (clamped) :: ") + w);
        std::vector<unsigned long long> got2((size_t) NL * NE, 0ULL);
        const int rc2 = one_profile_read_rows(pf.c_str(), NT, NE, NDR, got2.data(), w);
        bool same2 = rc2 == 0;
        for (int k = 0; k < NL * NE && same2; ++k) same2 = got2[(size_t) k] == std::min<uint64_t>(oracle[(size_t) k], 0xFFFFFFFFULL);
        ck(same2, std::string("one_profile_read_rows(.., extra_rows = m.drafter.layers) also gives the drafter row :: ") + w);
        // cold_order: the file against the oracle
        one_plan::Layout L;
        L.n_phys = NT; L.core_start = 2; L.core_end = 6; L.n_experts = NE;
        std::vector<unsigned long long> po((size_t) NT * NE);
        for (int k = 0; k < NT * NE; ++k) po[(size_t) k] = std::min<uint64_t>(oracle[(size_t) k], 0xFFFFFFFFULL);
        std::vector<int64_t> bytes((size_t) NT * NE, 4096);
        for (int k = 0; k < NT * NE; k += 5) bytes[(size_t) k] = 8192;
        const std::vector<int> o_file = one_plan::cold_order(got, bytes, L);
        const std::vector<int> o_orac = one_plan::cold_order(po, bytes, L);
        std::vector<int> sorted = o_file;
        std::sort(sorted.begin(), sorted.end());
        bool perm = (int) sorted.size() == NT * NE;
        for (int k = 0; k < (int) sorted.size() && perm; ++k) perm = sorted[(size_t) k] == k;
        ck(!o_file.empty() && perm && o_file == o_orac, "one_plan::cold_order on the file gives a full order that equals the order on the oracle counts (round trip of picks.bin)");
        // the coldest key has the least picks per byte; the hottest key is the clamped one
        ck(o_file.back() == 2 * NE + 1, "the hottest expert of the order (the last key) is the one with the largest count (layer 2, expert 1 = the clamped count)");
        // the union file
        const std::string uf = slurp(pf + ".union");
        uint32_t h[2] = {0, 0};
        if (uf.size() >= 8) std::memcpy(h, uf.data(), 8);
        uint64_t c0 = 0, c1 = 0;
        if (uf.size() >= 8 + 8 * (size_t) NL * NE) {   // layer 0, u = 3 -> column 2; layer 1, u = 8 -> column 7
            std::memcpy(&c0, uf.data() + 8 + 8 * ((size_t) 0 * h[1] + 2), 8);
            std::memcpy(&c1, uf.data() + 8 + 8 * ((size_t) 1 * h[1] + 7), 8);
        }
        ck(h[0] == (uint32_t) NL && h[1] == (uint32_t) NE && c0 == 2 && c1 == 1 && uf.size() == 8 + 8 * (size_t) NL * NE, "the union histogram file: header (n_layers, union_max), 2 steps with |U| = 3 at layer 0, 1 step with |U| = 8 at layer 1");
    }
    {
        T::recorder().configure(NL, NE, TOPK, 4);
        T::recorder().add_acc({{2, 2}, {2, 1}});
        T::recorder().add_acc({{2, 1}});
        const std::vector<AccPos> tot = T::recorder().acc();
        ck(tot.size() == 4 && tot[0].drafted == 4 && tot[0].accepted == 3 && tot[1].drafted == 2 && tot[1].accepted == 1 && T::recorder().steps() == 2 && T::LayoutPicksRecorder::alpha(tot[0]) == 0.75,
           "the acc totals of the draft positions and alpha = accepted / drafted");
    }

    // ---------------------------------------------------------------- case 3: the source
    {
        const std::string src = slurp(tree + "/engine/src/qwen4/qwen4_trace.hpp");
        bool clean = !src.empty();
        for (const char* w : {"2560", "320001536", "Qwen3", "qwen3", "GSQ", "IQ3_XXS", "IQ2_S", "16376", "RTX", "4080"}) clean = clean && !has(src, w);
        ck(clean, "the source of qwen4_trace.hpp holds no model or PC number (no 2560, 320001536, GSQ, IQ3_XXS, IQ2_S, 16376, RTX)");
        int rc = 0;
        const std::string out = run("python3 -I -B " + tree + "/tools/one/clean_check.py lint-names --root " + tree, &rc);
        ck(rc == 0 && has(out, "PASS") && has(out, "0 without a row"), "clean_check.py lint-names: 0 names without a row :: " + out.substr(0, 120));
    }
    std::string rm = "rm -rf " + tmp;
    (void) !std::system(rm.c_str());
    std::printf(g_fail == 0 ? "ALL PASS\n" : "%d FAIL\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
