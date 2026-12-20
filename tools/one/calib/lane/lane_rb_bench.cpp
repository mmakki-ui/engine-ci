// lane_rb_bench.cpp - U-LANE-ROWS (16 Dec 2026). ASD-STE100. Host program, g++ only (no CUDA, no card, no model file).
// It MEASURES the 2 data rows pair.lane.rb_gu and pair.lane.rb_dn of the CPU lane: the rows of one job of the gate/up round and of the down round
// (core/one_lane.hpp: jobs::plan(..., rb_gu / rb_dn, tail, threads) at :185-186). The tool writes records of the kind "lane_rb" into a lanebench-*.jsonl file;
// the calibration kit (tools/one/calib/kit/one_calib.py, parser p_lane_rb) turns them into the 2 rows. The tool writes NO row and holds NO measured number.
// It uses the code of the engine, not a copy: the lane (core/one_lane.hpp: init_pool, run_sync), the format rows (one/fmt/iq256/rows_iq256.hpp register_all and the type-to-row
// rule of qwen4/qwen4_lane_fmts.hpp), and the measure loop of the core (lane::tune_measure: rounds taken in turns, the median of each round, the best round).
// The thread count is the one of the engine: init_pool(facts of STRATA_ONE_PC and STRATA_ONE_PAIR, P-core list of the PC facts); STRATA_ONE_LANE_THREADS wins.
//
// Candidates of a role (from the code, not from a guess):
//   bv    = the values in one block of the DOWN format of a type pair (one_cpu_fmt::blk_vals): one_lane.hpp:225-226 lets the gate/up jobs make the blocks of h only when rb_gu is a multiple of bv.
//   unit  = the least common multiple of the bv of all type pairs of the pairs file (the pair file has ONE row for all pairs, so every pair measures the same list).
//   list  = unit, 2 unit, 3 unit, ... up to the first multiple that is not below n (n = the rows of one part: ff for gu, hidden for dn). From rb >= n a part is ONE job
//           (one_lane_jobs.hpp:45-46: len = min(RB, n - r)), so a larger value cuts nothing more. Each value is a multiple of the bv of each pair.
//   dedup = a candidate whose job list (jobs::plan with the real ne, n, tail, threads) is the list of a smaller candidate is not timed: it gets a "dup" line.
//   try   = --try-rb gu:LIST or dn:LIST adds values by hand; a value off the lattice is REFUSED here (never timed), a value below 1 is refused by the lane itself (ticket -1).
// Parity: the jobs change the partition, not a sum (one_lane.hpp:6: each output element is the whole sum of ONE job). Each candidate must give the SAME output bits as the first one.
// A difference is a FAULT: the record gets same_bits false, one line goes to stderr, exit 3.
//
// Exit: 0 written; 2 a fault of the arguments, the facts or a file; 3 parity fault; 5 NO VERDICT (a type has no lane row, the lane refused the job).
// Build (from the engine folder; the flags are those of the engine build, cmake/backends/cpu.cmake:334 for the kernel file and the Release type for the rest).
// expert_layout.o gives 2 symbols to iq_avx2.o and holds many kernels that the bench does not call: the sections are cut at link time (the same recipe is in tools/one/calib/lane/lane_rb_cmd.sh):
//   g++ -std=c++17 -O3 -DNDEBUG -ffunction-sections -fdata-sections -mavx2 -mfma -mf16c -I include -I src -I third_party/ggml -c src/kernels/cpu/iq_avx2.cpp -o iq_avx2.o
//   g++ -std=c++17 -O3 -DNDEBUG -ffunction-sections -fdata-sections -mavx2 -mfma -mf16c -I include -I src -I third_party/ggml -c src/kernels/cpu/expert_layout.cpp -o expert_layout.o
//   g++ -std=c++17 -O3 -DNDEBUG -pthread -I include -I src -I third_party/ggml ../tools/one/calib/lane/lane_rb_bench.cpp iq_avx2.o expert_layout.o -Wl,--gc-sections -o lane_rb_bench
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include "qwen4/qwen4_lane_fmts.hpp"   // the type-to-row rule of the family of the pilot files (row_id_of_type); it includes the rows of the core
#include "one/core/one_io.hpp"         // one_cpu_list (the P-core list)

namespace {

namespace LF = ::qwen4::lane_fmts;
namespace IQ = ::strata::one::cpu::iq256;
namespace SL = ::strata::one::lane;

constexpr float kSentinel = -12345.0f;

[[noreturn]] void die(int rc, const std::string& s) {
    std::fprintf(stderr, "[lane-rb-fault] %s\n", s.c_str());
    std::fflush(stderr);
    std::exit(rc);
}

struct Args {
    int hidden = 0, ff = 0, groups = 0, picks = 0, cold_mb = -1;
    std::string pairs_file, out;
    int rounds = -1, calls = -1, warm_ms = -1, busy_ms = -1, rest_ms = -1;
    std::vector<int> try_gu, try_dn;
    unsigned seed = 1;
};

std::vector<int> int_list(const std::string& s) {
    std::vector<int> v;
    size_t p = 0;
    while (p <= s.size()) {
        size_t e = s.find(',', p);
        if (e == std::string::npos) e = s.size();
        if (e > p) v.push_back(std::atoi(s.substr(p, e - p).c_str()));
        p = e + 1;
    }
    return v;
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> const char* { if (i + 1 >= argc) die(2, "the option " + k + " has no value"); return argv[++i]; };
        if (k == "--hidden") a.hidden = std::atoi(val());
        else if (k == "--ff") a.ff = std::atoi(val());
        else if (k == "--groups") a.groups = std::atoi(val());
        else if (k == "--picks") a.picks = std::atoi(val());
        else if (k == "--cold-mb") a.cold_mb = std::atoi(val());
        else if (k == "--pairs-file") a.pairs_file = val();
        else if (k == "--out") a.out = val();
        else if (k == "--rounds") a.rounds = std::atoi(val());
        else if (k == "--calls") a.calls = std::atoi(val());
        else if (k == "--warm-ms") a.warm_ms = std::atoi(val());
        else if (k == "--busy-ms") a.busy_ms = std::atoi(val());
        else if (k == "--rest-ms") a.rest_ms = std::atoi(val());
        else if (k == "--seed") a.seed = (unsigned) std::atoi(val());
        else if (k == "--try-rb") {
            const std::string t = val();
            if (t.compare(0, 3, "gu:") == 0) a.try_gu = int_list(t.substr(3));
            else if (t.compare(0, 3, "dn:") == 0) a.try_dn = int_list(t.substr(3));
            else die(2, "--try-rb takes gu:LIST or dn:LIST");
        } else die(2, "unknown option " + k);
    }
    if (a.hidden < 1 || a.ff < 1 || a.groups < 1 || a.picks < 1 || a.cold_mb < 0 || a.pairs_file.empty())
        die(2, "usage: lane_rb_bench --hidden N --ff N --groups N --picks N --cold-mb N --pairs-file FILE [--out FILE] [--rounds R --calls C --warm-ms M --busy-ms M --rest-ms M] [--try-rb gu:LIST|dn:LIST]");
    return a;
}

// the file of the type pairs: "<type of gate and up> <type of down> <label>" per line, # = a comment (tests/one/data/qwen4_pilot_pairs.txt)
std::vector<std::pair<int, int>> read_pairs(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (f == nullptr) die(2, "cannot read the pairs file " + path);
    std::vector<std::pair<int, int>> v;
    char line[512];
    while (std::fgets(line, sizeof line, f) != nullptr) {
        const char* p = line;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '#' || *p == '\n' || *p == '\0') continue;
        int tg = -1, td = -1;
        if (std::sscanf(p, "%d %d", &tg, &td) != 2 || tg < 0 || td < 0) { std::fclose(f); die(2, std::string("bad line in the pairs file: ") + line); }
        v.emplace_back(tg, td);
    }
    std::fclose(f);
    if (v.empty()) die(2, "the pairs file has no pair: " + path);
    return v;
}

// ---- synthetic weights: random blocks with finite f16 scales (the layout facts of tests/one/qwen4_dual_quant_parity_test.cpp make_blocks) -----------------------------------
int bytes_of_block(int type) { int bv = 0, bb = 0; return ::strata::block_geometry((uint32_t) type, bv, bb) ? bb : 0; }
int vals_of_block(int type) { int bv = 0, bb = 0; return ::strata::block_geometry((uint32_t) type, bv, bb) ? bv : 0; }
void make_blocks(int type, int nblocks, uint64_t seed, uint8_t* out) {
    IQ::Lcg g(seed);
    const int bb = bytes_of_block(type);
    for (int b = 0; b < nblocks; ++b) {
        uint8_t* p = out + (size_t) b * (size_t) bb;
        for (int i = 0; i < bb; ++i) p[i] = (uint8_t) (g.next() >> 3);
        const uint16_t d = IQ::f32_to_f16(0.002f + 0.00005f * (float) (g.next() & 63u));
        const uint16_t m = IQ::f32_to_f16(0.001f + 0.00002f * (float) (g.next() & 63u));
        if (type == 10) { std::memcpy(p + 80, &d, 2); std::memcpy(p + 82, &m, 2); }
        else if (type == 11) { std::memcpy(p + 108, &d, 2); }
        else if (type == 12 || type == 13) { std::memcpy(p, &d, 2); std::memcpy(p + 2, &m, 2); }
        else { std::memcpy(p, &d, 2); }
    }
}

std::FILE* g_out = nullptr;
void emit(const std::string& line) {
    std::fputs(line.c_str(), g_out);
    std::fputc('\n', g_out);
    std::fflush(g_out);
}
std::string hex16(unsigned long long h) { char b[24]; std::snprintf(b, sizeof b, "%016llx", h); return b; }
std::string jstr(const std::string& s) {   // no control character and no quote in our own texts; a quote or a backslash is made safe
    std::string o = "\"";
    for (char c : s) { if (c == '"' || c == '\\') o += '\\'; o += (c == '\n' ? ' ' : c); }
    return o + "\"";
}

// ---- one expert type pair on cold memory -----------------------------------------------------------------------------------------------------------------------------------------------
struct Expert {
    int tg = 0, td = 0, idg = 0, idd = 0;
    size_t gate_b = 0, down_b = 0, rs_gu = 0, rs_dn = 0, one_b = 0;
    int copies = 0;
    uint8_t* mem = nullptr;   // copies x [gate | up | down]; each part 64-byte aligned
    ~Expert() { std::free(mem); }
    const uint8_t* gate(int c) const { return mem + (size_t) c * one_b; }
    const uint8_t* up(int c) const { return mem + (size_t) c * one_b + gate_b; }
    const uint8_t* down(int c) const { return mem + (size_t) c * one_b + 2 * gate_b; }
};
size_t up64(size_t v) { return (v + 63) & ~(size_t) 63; }

bool build_expert(Expert* e, int tg, int td, int hidden, int ff, int cold_mb, int groups, unsigned seed, std::string* why) {
    e->tg = tg; e->td = td;
    e->idg = LF::row_id_of_type(tg); e->idd = LF::row_id_of_type(td);
    if (e->idg < 0 || e->idd < 0 || SL::find_fmt(e->idg) == nullptr || SL::find_fmt(e->idd) == nullptr) {
        *why = "the lane has no row for the type " + std::to_string(e->idg < 0 || SL::find_fmt(e->idg) == nullptr ? tg : td);
        return false;
    }
    const int bvg = vals_of_block(tg), bvd = vals_of_block(td);
    if (bvg < 1 || bvd < 1 || hidden % bvg != 0 || ff % bvd != 0) { *why = "hidden or ff is not a whole number of blocks of the type"; return false; }
    e->rs_gu = (size_t) (hidden / bvg) * (size_t) bytes_of_block(tg);
    e->rs_dn = (size_t) (ff / bvd) * (size_t) bytes_of_block(td);
    e->gate_b = up64(e->rs_gu * (size_t) ff);
    e->down_b = up64(e->rs_dn * (size_t) hidden);
    e->one_b = 2 * e->gate_b + e->down_b;
    const size_t want = (size_t) cold_mb * (size_t) 1048576;
    e->copies = std::max(groups, (int) (want / e->one_b + 1));
    e->mem = static_cast<uint8_t*>(std::aligned_alloc(64, up64((size_t) e->copies * e->one_b)));
    if (e->mem == nullptr) { *why = "no memory for the cold set"; return false; }
    std::memset(e->mem, 0, (size_t) e->copies * e->one_b);
    make_blocks(tg, (int) (e->rs_gu * (size_t) ff / (size_t) bytes_of_block(tg)), seed * 7u + 1u, const_cast<uint8_t*>(e->gate(0)));
    make_blocks(tg, (int) (e->rs_gu * (size_t) ff / (size_t) bytes_of_block(tg)), seed * 7u + 2u, const_cast<uint8_t*>(e->up(0)));
    make_blocks(td, (int) (e->rs_dn * (size_t) hidden / (size_t) bytes_of_block(td)), seed * 7u + 3u, const_cast<uint8_t*>(e->down(0)));
    for (int c = 1; c < e->copies; ++c) std::memcpy(e->mem + (size_t) c * e->one_b, e->mem, e->one_b);   // the same bytes in each copy: the bits of the output are the same on each copy
    return true;
}

struct Run {   // the shape of one lane call
    int hidden, ff, groups, picks;
    std::vector<float> x, y;
    std::vector<int> rows;
    std::vector<one_lane_group> g;
};

// one call on the copies c0 .. c0 + groups - 1 (mod copies) with the chunk rows rb_gu and rb_dn; ticket check as the engine does (run_sync)
bool run_call(const Expert& e, Run* r, int c0, int rb_gu, int rb_dn, std::string* why) {
    r->g.assign((size_t) r->groups, one_lane_group{});
    for (int k = 0; k < r->groups; ++k) {
        const int c = (c0 + k) % e.copies;
        one_lane_group& G = r->g[(size_t) k];
        G.expert = k; G.fmt = e.idg; G.fmt_dn = e.idd; G.n = r->picks; G.rows = r->rows.data();
        G.units = r->ff; G.hid = r->hidden; G.nh = 1;
        G.gate[0] = one_mat{e.gate(c), e.rs_gu, nullptr, 0, r->hidden, 1.0f, 1, nullptr};
        G.up[0] = one_mat{e.up(c), e.rs_gu, nullptr, 0, r->hidden, 1.0f, 1, nullptr};
        G.down[0] = one_mat{e.down(c), e.rs_dn, nullptr, 0, r->ff, 1.0f, 1, nullptr};
        G.act_kind = 0; G.lim = 0.0f; G.cap_g = 0.0f; G.cap_u = 0.0f; G.post_f16 = nullptr; G.rb_gu = rb_gu; G.rb_dn = rb_dn;
    }
    one_lane_job job{0, r->groups, r->g.data(), r->x.data(), r->hidden, r->y.data(), nullptr};
    return SL::run_sync(&job, why);
}

unsigned long long hash_of(const std::vector<float>& y) { return SL::hash_bits(y.data(), y.size()); }

struct Cand { int rb = 0; double ms = 0.0; unsigned long long hash = 0; int jobs = 0; };
struct Ref { std::vector<float> y; };

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse(argc, argv);
    g_out = stdout;
    if (!a.out.empty()) {
        g_out = std::fopen(a.out.c_str(), "a");
        if (g_out == nullptr) die(2, "cannot write " + a.out);
    }
    // ---- the facts and the lane: the way of the engine (one_main.cpp:395-448; qwen4_family_step.cu:155-158) ----
    const char* pcp = strata_one_env("STRATA_ONE_PC");
    const char* pairp = strata_one_env("STRATA_ONE_PAIR");
    strata_oc_facts facts;
    strata_oc_facts_init(&facts);
    if ((pcp != nullptr && *pcp != '\0') || (pairp != nullptr && *pairp != '\0')) {
        if (strata_oc_load_three(&facts, pcp, nullptr, pairp, stderr) != 0) die(2, "cannot read STRATA_ONE_PC or STRATA_ONE_PAIR");
        strata_op_facts_snap_set(&facts);
    }
    const strata_oc_facts* pf = strata_one_params_facts();
    if (strata_one_env("STRATA_ONE_UQK") == nullptr) ::setenv("STRATA_ONE_UQK", "1", 0);   // the profile row SET|STRATA_ONE_UQK|1|m.arch=qwen4exp (data/one/one-profile.txt:95)
    IQ::register_all(stderr, nullptr);                                                       // the rows of the engine (qwen4_family_step.cu:70)
    SL::Lane* lane = SL::init_pool(pf, ::strata::one::one_cpu_list(SL::pcore_text(pf)), stderr);
    if (lane == nullptr) die(2, "the lane did not start");
    const int threads = lane->threads();
    const int tail = SL::jobs::tail_rows();

    // ---- the measure rows: a flag wins; else the row of the pair file (pair.lane.tune.*: the rows of lane::tune_rows) ----
    SL::TuneRows tr;
    {
        auto row = [&](const char* key, int flag, int lo, int* out) {
            if (flag >= lo) { *out = flag; return; }
            double v = 0.0;
            if (pf == nullptr || !strata_oc_get_dbl(pf, key, &v) || v != std::floor(v) || v < lo) die(5, std::string("NO VERDICT: no flag and no valid row ") + key);
            *out = (int) v;
        };
        row("pair.lane.tune.rounds", a.rounds, 1, &tr.rounds);
        row("pair.lane.tune.calls", a.calls, 2, &tr.calls);
        row("pair.lane.tune.warm_ms", a.warm_ms, 0, &tr.warm_ms);
        row("pair.lane.tune.busy_ms", a.busy_ms, 0, &tr.busy_ms);
        row("pair.lane.tune.rest_ms", a.rest_ms, 0, &tr.rest_ms);
        if (tr.calls % 2 != 0) die(2, "the calls of a round must be even (the median of the 2 middle calls)");
        tr.per = 1; tr.sets = 2; tr.gain = 0.0; tr.why = nullptr;
    }
    const std::vector<std::pair<int, int>> pairs = read_pairs(a.pairs_file);
    {
        char tm[32];
        const std::time_t t = std::time(nullptr);
        std::strftime(tm, sizeof tm, "%Y-%m-%dT%H:%M:%S", std::localtime(&t));
        emit(std::string("{\"kind\": \"lane_rb_run\", \"tool\": \"lane_rb_bench\", \"time\": \"") + tm + "\", \"threads\": " + std::to_string(threads) + ", \"tail\": " + std::to_string(tail) +
             ", \"pcores\": " + std::to_string(::strata::one::one_cpu_list(SL::pcore_text(pf)).size()) + ", \"facts\": \"" + (pf != nullptr ? "pc+pair" : "none") + "\", \"hidden\": " + std::to_string(a.hidden) +
             ", \"ff\": " + std::to_string(a.ff) + ", \"groups\": " + std::to_string(a.groups) + ", \"picks\": " + std::to_string(a.picks) + ", \"cold_mb\": " + std::to_string(a.cold_mb) +
             ", \"rounds\": " + std::to_string(tr.rounds) + ", \"calls\": " + std::to_string(tr.calls) + ", \"warm_ms\": " + std::to_string(tr.warm_ms) + ", \"busy_ms\": " + std::to_string(tr.busy_ms) +
             ", \"rest_ms\": " + std::to_string(tr.rest_ms) + ", \"pairs\": " + std::to_string(pairs.size()) + "}");
    }
    Run run;
    run.hidden = a.hidden; run.ff = a.ff; run.groups = a.groups; run.picks = a.picks;
    {
        IQ::Lcg g(a.seed * 31u + 5u);
        run.x.resize((size_t) a.picks * (size_t) a.hidden);
        for (float& v : run.x) v = g.unit();
        run.rows.resize((size_t) a.picks);
        for (int i = 0; i < a.picks; ++i) run.rows[(size_t) i] = i;
        run.y.assign((size_t) a.groups * (size_t) a.picks * (size_t) a.hidden, kSentinel);
    }
    const bool dedup_on = true;
    // The pair file holds ONE row for all type pairs. The candidates of every pair are the multiples of ONE unit = the least common multiple of the bv of the down formats of all
    // pairs of the file (the block sizes are powers of 2: the largest). A candidate is then a multiple of the bv of each pair, and the same list is measured for each pair (the parser
    // uses the candidates that every pair holds): no time goes to a value that the row cannot take.
    int unit = 1;
    for (const auto& pr : pairs) {
        const one_cpu_fmt* f = SL::find_fmt(LF::row_id_of_type(pr.second));
        const int v = f != nullptr ? f->blk_vals : 0;
        if (v > 0) unit = std::lcm(unit, v);   // a pair that has no row is a fault in build_expert, below
    }
    for (const auto& pr : pairs) {
        Expert e;
        std::string why;
        if (!build_expert(&e, pr.first, pr.second, a.hidden, a.ff, a.cold_mb, a.groups, a.seed, &why)) {
            emit(std::string("{\"kind\": \"lane_rb_fault\", \"pair\": \"") + std::to_string(pr.first) + ":" + std::to_string(pr.second) + "\", \"why\": " + jstr(why) + "}");
            die(5, "NO VERDICT: type pair " + std::to_string(pr.first) + ":" + std::to_string(pr.second) + ": " + why);
        }
        const one_cpu_fmt* fd = SL::find_fmt(e.idd);
        const int bv = fd->blk_vals;
        if (bv < 1) die(5, "NO VERDICT: the down format has no block size");
        for (int role = 0; role < 2; ++role) {   // 0 = gu (rows: ff), 1 = dn (rows: hidden)
            const char* rname = role == 0 ? "gu" : "dn";
            const int n = role == 0 ? a.ff : a.hidden;
            const std::vector<int>& tryv = role == 0 ? a.try_gu : a.try_dn;
            // the lattice, and the values that came by hand
            std::vector<int> lat;
            for (int rb = unit; ; rb += unit) { lat.push_back(rb); if (rb >= n) break; }
            const int other_rb = unit;   // the other role stays at the smallest value of the lattice (its round is the same in each candidate)
            std::vector<std::string> refused;
            auto add_refusal = [&](int rb, const std::string& w, int lane_ok) {
                refused.push_back("{\"rb\": " + std::to_string(rb) + ", \"why\": " + jstr(w) + ", \"lane_accepts\": " + (lane_ok < 0 ? "null" : (lane_ok ? "true" : "false")) + "}");
            };
            for (int rb : tryv) {
                if (rb > 0 && rb % unit == 0) { if (std::find(lat.begin(), lat.end(), rb) == lat.end()) lat.push_back(rb); continue; }
                // a value off the lattice is never timed. What the lane itself says is read once (a ticket check, no time kept):
                std::string lw;
                const bool ok = run_call(e, &run, 0, role == 0 ? rb : other_rb, role == 1 ? rb : other_rb, &lw);
                add_refusal(rb, rb <= 0 ? ("the lane refused it: " + lw) : ("not a multiple of the unit " + std::to_string(unit) + " (the bv of the down formats; the band form of one_lane.hpp:226 needs a multiple of bv)"), ok ? 1 : 0);
            }
            std::sort(lat.begin(), lat.end());
            // dedup by the real job list
            std::vector<int> dist;
            std::vector<std::vector<SL::jobs::Job>> plans;
            std::vector<std::string> dups;
            for (int rb : lat) {
                std::vector<SL::jobs::Job> pl;
                SL::jobs::plan(pl, a.groups, n, rb, tail, threads);   // ne = groups x nh (nh is 1): one_lane.hpp:185-186
                int same = -1;
                if (dedup_on)
                    for (size_t i = 0; i < plans.size(); ++i) {
                        if (plans[i].size() != pl.size()) continue;
                        bool eq = true;
                        for (size_t j = 0; j < pl.size() && eq; ++j) eq = plans[i][j].e == pl[j].e && plans[i][j].r0 == pl[j].r0 && plans[i][j].r1 == pl[j].r1;
                        if (eq) { same = dist[i]; break; }
                    }
                if (same >= 0) { dups.push_back("{\"rb\": " + std::to_string(rb) + ", \"same_plan_as\": " + std::to_string(same) + "}"); continue; }
                dist.push_back(rb);
                plans.push_back(pl);
            }
            std::vector<Cand> cand(dist.size());
            for (size_t i = 0; i < dist.size(); ++i) { cand[i].rb = dist[i]; cand[i].jobs = (int) plans[i].size(); }
            // ---- parity: the same bits for each candidate (the first one is the reference) ----
            bool same_bits = true;
            std::vector<float> ref;
            for (size_t i = 0; i < cand.size(); ++i) {
                std::fill(run.y.begin(), run.y.end(), kSentinel);
                std::string w;
                if (!run_call(e, &run, 0, role == 0 ? cand[i].rb : other_rb, role == 1 ? cand[i].rb : other_rb, &w)) {
                    emit(std::string("{\"kind\": \"lane_rb_fault\", \"pair\": \"") + std::to_string(pr.first) + ":" + std::to_string(pr.second) + "\", \"role\": \"" + rname + "\", \"rb\": " + std::to_string(cand[i].rb) + ", \"why\": " + jstr(w) + "}");
                    die(5, "NO VERDICT: the lane refused the candidate rb " + std::to_string(cand[i].rb) + ": " + w);
                }
                for (float v : run.y) if (v == kSentinel) die(5, "NO VERDICT: the lane did not write all its output (candidate rb " + std::to_string(cand[i].rb) + ")");
                // the candidate must have reached the slot of its role: the lane cut the round of the role into the number of jobs that jobs::plan gives
                const int lane_jobs = role == 0 ? lane->jobs_gu() : lane->jobs_dn();
                if (lane_jobs != cand[i].jobs) die(3, std::string("the lane ran ") + std::to_string(lane_jobs) + " jobs for the role " + rname + " and the plan of rb " + std::to_string(cand[i].rb) + " has " + std::to_string(cand[i].jobs));
                cand[i].hash = hash_of(run.y);
                if (i == 0) ref = run.y;
                else if (std::memcmp(ref.data(), run.y.data(), ref.size() * sizeof(float)) != 0) same_bits = false;
            }
            // ---- the times: the measure loop of the core, the candidates in turns ----
            // The clock of the loop is the time that the LANE reports for the round of this role (the per-call counter of core/one_lane.hpp, Lane::prof: the gate/up span and the
            // h quantization for gu, the down round for dn). The round of the other role, the prep of x and the call overhead are not in it. tune_measure reads the clock before and
            // after each call and sleeps for rest_ms; its loops end when the clock has moved, so a call that reports no time is a fault, not a loop.
            size_t active = 0;
            int call_no = 0;
            double vclock = 0.0;
            std::string err;
            const std::vector<double> best = SL::tune_measure(
                cand.size(), 0, tr, 2,
                [&] {
                    const int rb = cand[active].rb;
                    lane->prof = SL::Prof();
                    lane->prof.on = true;
                    if (!run_call(e, &run, (call_no++ * a.groups) % e.copies, role == 0 ? rb : other_rb, role == 1 ? rb : other_rb, &err)) die(5, "NO VERDICT: the lane refused a timed call: " + err);
                    const double dt = role == 0 ? lane->prof.gu + lane->prof.hq : lane->prof.dn;
                    if (!(dt > 0.0)) die(5, std::string("NO VERDICT: the lane reported no time for the round of the role ") + rname + " (the early form STRATA_ONE_LANE_DOWN_EARLY has one round)");
                    vclock += dt;
                },
                [&](size_t i) { active = (active == i) ? 0 : i; }, [&] { return vclock; },
                [](int ms) { if (ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(ms)); });
            lane->prof = SL::Prof();
            for (size_t i = 0; i < cand.size(); ++i) cand[i].ms = best[i];
            size_t bi = 0, wi = 0;
            for (size_t i = 1; i < cand.size(); ++i) { if (cand[i].ms < cand[bi].ms) bi = i; if (cand[i].ms > cand[wi].ms) wi = i; }
            const double spread = cand[bi].ms > 0.0 ? (cand[wi].ms - cand[bi].ms) / cand[bi].ms : 0.0;
            std::string cj;
            for (size_t i = 0; i < cand.size(); ++i) {
                char b[160];
                std::snprintf(b, sizeof b, "%s{\"rb\": %d, \"ms\": %.5f, \"jobs\": %d, \"hash\": \"%s\"}", i ? ", " : "", cand[i].rb, cand[i].ms, cand[i].jobs, hex16(cand[i].hash).c_str());
                cj += b;
            }
            std::string dj, rj;
            for (size_t i = 0; i < dups.size(); ++i) dj += (i ? ", " : "") + dups[i];
            for (size_t i = 0; i < refused.size(); ++i) rj += (i ? ", " : "") + refused[i];
            const char* edge = cand.size() < 3 ? "" : (bi == 0 ? "low" : (bi + 1 == cand.size() ? "high" : ""));   // the best value is the smallest or the largest candidate of a list of 3 or more: a value below the unit is not tested (the list is the multiples of the unit)
            char head[440];
            std::snprintf(head, sizeof head, "{\"kind\": \"lane_rb\", \"tool\": \"lane_rb_bench\", \"type_gu\": %d, \"type_dn\": %d, \"pair\": \"%d:%d\", \"role\": \"%s\", \"hidden\": %d, \"ff\": %d, \"groups\": %d, \"picks\": %d, \"threads\": %d, \"tail\": %d, \"bv\": %d, \"unit\": %d, \"rows\": %d, \"other_rb\": %d, ",
                          pr.first, pr.second, pr.first, pr.second, rname, a.hidden, a.ff, a.groups, a.picks, threads, tail, bv, unit, n, other_rb);
            char tailp[240];
            std::snprintf(tailp, sizeof tailp, "\"best\": %d, \"best_ms\": %.5f, \"spread\": %.4f, \"edge\": \"%s\", \"same_bits\": %s}", cand[bi].rb, cand[bi].ms, spread, edge, same_bits ? "true" : "false");
            emit(std::string(head) + "\"cands\": [" + cj + "], \"dups\": [" + dj + "], \"refused\": [" + rj + "], " + tailp);
            if (!same_bits) die(3, std::string("PARITY: the pair ") + std::to_string(pr.first) + ":" + std::to_string(pr.second) + " role " + rname + ": a candidate gave other output bits than the first one");
        }
    }
    if (g_out != stdout) std::fclose(g_out);
    return 0;
}
