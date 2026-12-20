#!/usr/bin/env bash
# engine/tests/one/e4/RATE.sh - unit U3 RATE (desk/qwen4/plan/rulings/CORE-REDESIGN-14dec.md sections 4.2, 4.4, 10.1 and 10.8). ASD-STE100.
# engine/src/one/core/one_place.hpp: the start probe as a calibration job (strata::one::rate). It writes the rate rows and max_stage of a class of a pair.
# Done-test: this script prints "PASS RATE" and exits 0. It needs g++ and python3 in WSL or Linux. No CUDA, no card, no box.
# The fake machine copies real records. Each case names its record:
#   LOG = desk/qwen4/box-steps-14dec-dsstream/ds-stream-on-1/a.u1.engine.log   (the DeepSeek box log of the stream lane, lines 69, 75, 77 and 142)
#   TOK = desk/qwen4/plan/reviews/DS-STREAM-TEST-r0.md                         (the ms of a token with the stream unset and on, lines 45 to 48)
# What it does:
#   B  host run with a fake probe (fake times, no clock, no card):
#      1 rates out: the 6 fields are the times of the machine (the least of the rounds), and the route table of the rates is the table of LOG:142
#      2 a STAGE that is slower in a whole token gives max_stage 0 (TOK:45-48); a faster one gives the room; the gain row is the limit
#      3 a stored row that a short run confirms is kept: no probe, no token run; 40 % off, on one lane or on both, is measured again
#      4 the record of the times file that did not hold (LOG:69) is measured again
#      5 room 0 runs nothing; a failed call gives max_stage 0 and writes no row; a pair with no t_link is refused
#      6 the verdict "off" is kept for the next start; the file round trip; another build id is another class
#   M  mutations of a copy of one_place.hpp: each must make case B fail in the named check.
set -u
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
E=$(cd "$D/../../.." && pwd)
T=$(mktemp -d /tmp/rate-u3.XXXXXX)
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL RATE: $*"; exit 1; }
CXX="nice -n 19 g++ -std=c++17 -O0 -Wall -Wextra -Werror"
INC="-I $E/src -I $E/include"

# ---- B. the behaviour (the first 2 lines also prove that the header builds alone and has its guard) ----------------------------------------
cat > "$T/rate.cpp" <<'CPP'
#include "one/core/one_place.hpp"
#include "one/core/one_place.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::one::rate;
static int n_bad = 0;
#define CHK(c, msg) do { if (!(c)) { std::printf("FAIL RATE B: %s (line %d)\n", msg, __LINE__); ++n_bad; } } while (0)
static bool near(double a, double b) { return std::fabs(a - b) <= 1e-5 * std::fabs(b); }   // a stored row keeps 6 digits (strata_oc_set_dbl)

// The probe of the test. The times are the times of one class (ms). A scale makes the machine slower or faster than the stored row.
struct Fake {
    double c = 0, oc = 0, p = 0, op = 0, g = 0, disk = 0;
    std::vector<double> tok_cpu, tok_stage;
    double scale_cpu = 1.0, scale_stage = 1.0;
    bool noisy = false;                // every third call is 50 % slower: interference only adds time
    bool stage_fails = false;
    int n_cpu = 0, n_stage = 0, n_card = 0, n_disk = 0, n_tok = 0, n_bodies = 8, max_stage_n = 0;
    size_t i_c = 0, i_s = 0;
    double jit(int k) const { return noisy && k % 3 == 0 ? 1.5 : 1.0; }
    double cpu_ms(int n, int) { ++n_cpu; return (oc + n * c) * scale_cpu * jit(n_cpu); }
    double stage_ms(int n, int) { ++n_stage; max_stage_n = n > max_stage_n ? n : max_stage_n; return stage_fails ? -1.0 : (op + n * p) * scale_stage * jit(n_stage); }
    double card_ms(int n) { ++n_card; return 0.2 + n * g; }
    double disk_ms() { ++n_disk; return disk; }
    int bodies() const { return n_bodies; }
    double token_ms(const OnePairRates& r) {
        ++n_tok;
        const std::vector<double>& v = r.max_stage == 0 ? tok_cpu : tok_stage;
        size_t& i = r.max_stage == 0 ? i_c : i_s;
        return v[i++ % v.size()];
    }
};

// The class IQ2_XXS/IQ2_XXS/IQ1_M 8687616 B of LOG: line 75 (oc, p, op, g, disk) and line 142 (c after the retime in decode).
static const long long kBytes = 8687616;
static Fake machine_x() {
    Fake m;
    m.c = 0.198; m.oc = 0.036; m.p = 0.962; m.op = 0.519; m.g = 0.008; m.disk = 4.01;
    m.tok_cpu = {53.64, 54.90};        // TOK:45 and :48: the 2 legs with the stream unset (the processor computes the cold bodies)
    m.tok_stage = {66.39, 64.93};      // TOK:46 and :47: the 2 legs with the stream on (STAGE)
    return m;
}
static Fake stage_wins(Fake m) { std::swap(m.tok_cpu, m.tok_stage); return m; }   // the same numbers, the other way (no record has a faster STAGE of this class)

// The file rows of the pair that stay (section 10.8): t_link is the placeholder 0.1 of one_route_split_costs (the tag ds-stream-lane-14dec, one_place.hpp:885).
static OnePairRates file_rows() { OnePairRates r{}; r.t_link = 0.1; return r; }
// The data rows: the values of the DeepSeek code of the tag (ds4_model.cu:13541 rounds, :13539 warm-up, :13702 tolerance, :13289 gain; the reps of :13542).
static void data_rows(strata_oc_facts* f) {
    strata_oc_set(f, "pair.rate.rounds", "5");
    strata_oc_set(f, "pair.rate.reps", "4");
    strata_oc_set(f, "pair.rate.warm_ms", "50");
    strata_oc_set(f, "pair.rate.tol", "0.35");
    strata_oc_set(f, "pair.rate.gain", "0.03");
}
// How many of n picks (n = 0 to 8, all in memory, one row each) the route stages: the table of the box log.
static std::string table(const OnePairRates& r) {
    std::string s;
    for (int n = 0; n <= 8; ++n) {
        OneColdPick in[8];
        int out[8] = {};
        for (int i = 0; i < n; ++i) in[i] = OneColdPick{i, 1, 2, kBytes};
        if (one_route_exact(in, n, 1, &r, out) != 0) return "refused";
        int k = 0;
        for (int i = 0; i < n; ++i) k += out[i] == ONE_STAGE ? 1 : 0;
        s += (n ? " " : "") + std::to_string(k);
    }
    return s;
}
static std::string slurp(FILE* f) {
    std::string s;
    char b[256];
    std::rewind(f);
    while (std::fgets(b, sizeof b, f)) s += b;
    std::fseek(f, 0, SEEK_END);   // the next write of the stream goes to its end
    return s;
}

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] : "rate-rows.txt";
    const std::string kx = key("build-A", "pack-A", "CUDA0", "IQ2_XXS/IQ2_XXS/IQ1_M 8687616 B", 14, 2);   // 14 threads: LOG:60; 2 readers: LOG:80
    FILE* lg = std::tmpfile();
    strata_oc_facts f;
    strata_oc_facts_init(&f);
    data_rows(&f);
    Rows w;
    CHK(rows_read(&f, &w, lg), "0 the data rows pair.rate.* are read");
    CHK(w.rounds == 5 && w.reps == 4 && w.warm_ms == 50.0 && w.tol == 0.35 && w.gain == 0.03 && w.disk_bps == 0.0, "0 each data row has its value");

    // ---- 1. rates out, with the interference of a loaded PC; the STAGE of the record is slower in a token
    OnePairRates r = file_rows();
    Fake m = machine_x();
    m.noisy = true;
    CHK(start(m, w, kx, kBytes, 16, &f, &r, lg) == kMeasured, "1 a class with no stored row is measured");
    CHK(near(r.r_cpu, kBytes / 0.198) && near(r.o_cpu, 0.036), "1 the CPU rates are the least of the rounds: r_cpu = bytes / c, o_cpu");
    CHK(near(r.r_link, kBytes / 0.962) && near(r.o_stage, 0.519), "1 the STAGE rates are the least of the rounds: r_link = bytes / p, o_stage");
    CHK(near(r.t_card, 0.008) && near(r.disk, 4.01), "1 t_card is the step from 0 to n bodies, disk is the timed read");
    CHK(r.t_link == 0.1 && r.t_row == 0.0, "1 the fields that are not probed stay the file rows");
    CHK(m.n_disk == 1 && m.n_card == 2 && m.n_tok == 2 * w.rounds && m.max_stage_n == 8, "1 one disk read, 2 card runs, 2 x rounds token runs, at most bodies() bodies");
    OnePairRates q = r;
    q.max_stage = 16;
    CHK(table(q) == "0 0 0 0 0 0 0 0 1", "1 the route table of the rates is the table of LOG:142");
    CHK(r.max_stage == 0, "2 a STAGE that is slower in a whole token (TOK:45-48) gives max_stage 0");
    double on_row = -1.0;
    CHK(strata_oc_get_dbl(&f, row(kx, "stage_on").c_str(), &on_row) && on_row == 0.0, "2 the verdict is a row");

    // ---- 2. the token check: a faster STAGE gives the room; the gain row is the limit
    {
        strata_oc_facts g; strata_oc_facts_init(&g); data_rows(&g);
        OnePairRates r2 = file_rows();
        Fake m2 = stage_wins(machine_x());
        CHK(start(m2, w, kx, kBytes, 16, &g, &r2, lg) == kMeasured && r2.max_stage == 16, "2 a STAGE that is faster in a whole token gives the room");
        CHK(near(r2.r_cpu, kBytes / 0.198), "2 the rates do not depend on the token times");
        for (double share : {0.98, 0.96}) {
            strata_oc_facts h; strata_oc_facts_init(&h); data_rows(&h);
            OnePairRates r3 = file_rows();
            Fake m3 = machine_x();
            m3.tok_cpu = {53.64};
            m3.tok_stage = {53.64 * share};   // 2 % and 4 % faster (derived from TOK:45)
            CHK(start(m3, w, kx, kBytes, 16, &h, &r3, lg) == kMeasured, "2 the gain case is measured");
            CHK(r3.max_stage == (share < 0.97 ? 16 : 0), "2 STAGE must be faster by the row gain: 2 % is off, 4 % is on");
            strata_oc_facts_free(&h);
        }
        strata_oc_facts_free(&g);
    }

    // ---- 3. a stored row: kept when a short run agrees inside tol, else measured again
    // The start row of the class: the machine of LOG with a STAGE that is faster in a token (verdict on).
    auto stored_on = [&](strata_oc_facts* g) {
        strata_oc_facts_init(g);
        data_rows(g);
        OnePairRates rr = file_rows();
        Fake mm = stage_wins(machine_x());
        return start(mm, w, kx, kBytes, 16, g, &rr, lg) == kMeasured && rr.max_stage == 16;
    };
    strata_oc_facts s;
    CHK(stored_on(&s), "3 the start row (STAGE on) is made");
    const int rows_n = s.n;
    for (double k : {1.3, 1.0 / 1.3}) {
        OnePairRates r4 = file_rows();
        Fake m4 = stage_wins(machine_x());
        m4.scale_cpu = m4.scale_stage = k;   // 30 % off: inside the 35 %
        CHK(start(m4, w, kx, kBytes, 16, &s, &r4, lg) == kKept, "3 a stored row that is 30 % off is kept");
        CHK(m4.n_cpu == 2 && m4.n_stage == 2 && m4.n_card == 0 && m4.n_tok == 0 && m4.n_disk == 0, "3 a kept row costs 2 calls on each lane and no card run, no token run, no disk read");
        CHK(near(r4.r_cpu, kBytes / 0.198) && near(r4.r_link, kBytes / 0.962) && r4.max_stage == 16, "3 a kept row gives the stored rates and the room");
    }
    CHK(s.n == rows_n, "3 a kept row writes no row");
    struct Off { double sc, ss; const char* what; };
    const Off offs[] = {{1.4, 1.4, "both lanes 40 % slower"}, {1.0 / 1.4, 1.0 / 1.4, "both lanes 40 % faster"}, {1.0, 1.4, "the stage lane 40 % slower"}, {1.4, 1.0, "the CPU lane 40 % slower"}, {1.0, 1.0 / 1.4, "the stage lane 40 % faster"}};
    for (const Off& o : offs) {
        strata_oc_facts g;
        CHK(stored_on(&g), "3 the start row is made");
        OnePairRates r5 = file_rows();
        Fake m5 = stage_wins(machine_x());
        m5.scale_cpu = o.sc; m5.scale_stage = o.ss;
        CHK(start(m5, w, kx, kBytes, 16, &g, &r5, lg) == kMeasured, o.what);
        CHK(m5.n_card == 2 && m5.n_tok == 2 * w.rounds, "3 a stored row that is 40 % off is measured again (card and token runs)");
        CHK(near(r5.r_cpu, kBytes / (0.198 * o.sc)) && near(r5.r_link, kBytes / (0.962 * o.ss)), "3 the new rates replace the old ones");
        double rowv = 0;
        CHK(strata_oc_get_dbl(&g, row(kx, "r_cpu").c_str(), &rowv) && near(rowv, r5.r_cpu), "3 the new rates are in the rows");
        strata_oc_facts_free(&g);
    }

    // ---- 4. the record of a times file that did not hold: LOG:69 (stored 0.70 / 3.53 ms for 3 bodies on the CPU / streamed, now 1.22 / 3.87), class of LOG:69 and :77
    {
        const long long by = 9517056;
        Fake a;
        a.oc = 0.040; a.c = (0.70 - 0.040) / 3; a.op = 0.621; a.p = (3.53 - 0.621) / 3; a.g = 0.008; a.disk = 4.40;   // oc, op, g, disk of LOG:77
        a.tok_cpu = {53.64}; a.tok_stage = {40.0};
        Fake b = a;
        b.c = (1.22 - 0.040) / 3; b.p = (3.87 - 0.621) / 3;
        strata_oc_facts g; strata_oc_facts_init(&g); data_rows(&g);
        OnePairRates ra = file_rows(), rb = file_rows();
        const std::string ky = key("build-A", "pack-A", "CUDA0", "IQ2_XXS/IQ2_XXS/IQ2_XS 9517056 B", 14, 2);
        CHK(start(a, w, ky, by, 16, &g, &ra, lg) == kMeasured, "4 the stored row of LOG:69 is made");
        CHK(start(b, w, ky, by, 16, &g, &rb, lg) == kMeasured, "4 the record of LOG:69 (0.70 / 3.53 against 1.22 / 3.87) is measured again");
        CHK(near(rb.r_cpu, by / ((1.22 - 0.040) / 3)), "4 the new CPU rate is the rate of the 1.22 ms machine");
        strata_oc_facts_free(&g);
    }

    // ---- 5. room 0 runs nothing; a failed call; a pair with no t_link
    {
        strata_oc_facts g; strata_oc_facts_init(&g); data_rows(&g);
        const int n0 = g.n;
        OnePairRates r7 = file_rows();
        r7.max_stage = 9;
        Fake m7 = machine_x();
        CHK(start(m7, w, kx, kBytes, 0, &g, &r7, lg) == kNoProbe, "5 room 0 is no probe");
        CHK(m7.n_cpu + m7.n_stage + m7.n_card + m7.n_disk + m7.n_tok == 0 && g.n == n0 && r7.max_stage == 0, "5 room 0 runs no call, writes no row and gives max_stage 0");
        OnePairRates r8 = file_rows();
        Fake m8 = machine_x();
        m8.stage_fails = true;
        std::fflush(lg);
        const size_t before = slurp(lg).size();
        CHK(start(m8, w, kx, kBytes, 16, &g, &r8, lg) == kFault, "5 a failed call of the stage lane is a fault");
        CHK(g.n == n0 && r8.max_stage == 0, "5 a fault writes no row and gives max_stage 0");
        const std::string all = slurp(lg);
        CHK(all.size() > before && all.find("[one-rate]", before) != std::string::npos, "5 a fault is one [one-rate] line");
        OnePairRates r9 = file_rows();
        Fake m9 = machine_x();
        m9.tok_cpu = {-1.0};
        CHK(start(m9, w, kx, kBytes, 16, &g, &r9, lg) == kFault && g.n == n0 && r9.max_stage == 0, "5 a failed token run is a fault, with no row");
        OnePairRates r10 = file_rows();
        r10.t_link = 0.0;
        Fake m10 = machine_x();
        CHK(start(m10, w, kx, kBytes, 16, &g, &r10, lg) == kFault && g.n == n0, "5 rates that are not valid (no t_link in the file rows) are a fault, with no row");
        strata_oc_facts_free(&g);
    }

    // ---- 6. the verdict off is kept; the file; the key
    {
        OnePairRates r11 = file_rows();
        Fake m11 = machine_x();   // f holds the verdict "off" of case 1 (the STAGE of the record is slower)
        CHK(start(m11, w, kx, kBytes, 16, &f, &r11, lg) == kKept && r11.max_stage == 0 && m11.n_tok == 0, "6 the verdict off is kept for the next start: max_stage 0 and no token run");
        CHK(row(kx, "r_cpu").find_first_of(" |\t") == std::string::npos && row(kx, "r_cpu").find("build-A") != std::string::npos, "6 a row name has no space and no bar, and names the build");
        CHK(save(&s, path.c_str(), [](const std::string& a, const std::string& b) { return std::rename(a.c_str(), b.c_str()) == 0; }), "6 the rows are saved");
        FILE* fp = std::fopen(path.c_str(), "r");
        int lines = 0, bad = 0;
        char b[512];
        while (fp != nullptr && std::fgets(b, sizeof b, fp)) { ++lines; int sp = 0; for (const char* c = b; *c != 0; ++c) sp += *c == ' ' ? 1 : 0; bad += sp == 1 ? 0 : 1; }
        if (fp != nullptr) std::fclose(fp);
        CHK(lines == 7 && bad == 0, "6 the file has 7 lines, each one name and one value");
        strata_oc_facts g; strata_oc_facts_init(&g); data_rows(&g);
        CHK(strata_oc_load_kv(&g, path.c_str(), "pair.", "pair.") == 7, "6 the loader of the core reads the file");
        OnePairRates r12 = file_rows();
        Fake m12 = stage_wins(machine_x());
        CHK(start(m12, w, kx, kBytes, 16, &g, &r12, lg) == kKept && r12.max_stage == 16 && m12.n_card == 0, "6 the rows of the file are the start value of the next start");
        OnePairRates r13 = file_rows();
        Fake m13 = stage_wins(machine_x());
        const std::string kb = key("build-B", "pack-A", "CUDA0", "IQ2_XXS/IQ2_XXS/IQ1_M 8687616 B", 14, 2);
        CHK(start(m13, w, kb, kBytes, 16, &g, &r13, lg) == kMeasured, "6 another build id is another class: it is measured");
        strata_oc_facts_free(&g);
    }

    // ---- 7. the data rows
    {
        strata_oc_facts g; strata_oc_facts_init(&g); data_rows(&g);
        strata_oc_set(&g, "pair.rate.tol", "0");
        FILE* l2 = std::tmpfile();
        Rows w2;
        CHK(!rows_read(&g, &w2, l2) && slurp(l2).find("pair.rate.tol") != std::string::npos, "7 a row that is not valid is refused with its name");
        strata_oc_facts h; strata_oc_facts_init(&h);
        CHK(!rows_read(&h, &w2, l2) && slurp(l2).find("pair.rate.rounds") != std::string::npos, "7 a row that is not there is refused with its name");
        std::fclose(l2);
        strata_oc_facts_free(&g);
        strata_oc_facts_free(&h);
    }
    strata_oc_facts_free(&f);
    strata_oc_facts_free(&s);
    std::fclose(lg);
    if (n_bad != 0) return 1;
    std::printf("RATE B: probe, rows, verdict, stored row and file: OK\n");
    return 0;
}
CPP
$CXX $INC "$T/rate.cpp" -o "$T/rate" 2> "$T/rate.err" || { grep -m8 -E 'error|Error' "$T/rate.err"; fail "B the test program does not build"; }
timeout 60 "$T/rate" "$T/rows.txt" > "$T/rate.out" 2>&1; rc=$?
cat "$T/rate.out"
[ "$rc" = 0 ] || fail "B rc=$rc"

# ---- D, R, Q: unit U7 checks (real pair.rate.* rows, one_route_exact legal search, real Qwen4 6 probe hooks & CardOps::open) -----------
U7_FAIL=0

# ---- D. real Qwen4 pair file has the 5 pair.rate.* rows through strata_op_resolve + rate::rows_read -------------------------------------
cat > "$T/q4rows.cpp" <<'CPP'
#include "one/core/one_params.hpp"
#include "one/core/one_place.hpp"
#include <cmath>
#include <cstdio>

int main(int argc, char** argv) {
    if (argc < 5) return 64;
    strata_oc_facts f; strata_oc_facts_init(&f);
    if (strata_op_resolve(argv[1], argv[2], argv[3], argv[4], "B", &f, strata_op_global(), stderr) != 0) {
        std::printf("FAIL RATE D: strata_op_resolve failed\n");
        strata_oc_facts_free(&f);
        return 1;
    }
    strata::one::rate::Rows rw;
    if (!strata::one::rate::rows_read(strata_one_params_facts(), &rw, stderr)) {
        std::printf("FAIL RATE D: missing or invalid pair.rate.* rows in real Qwen4 pair file\n");
        strata_oc_facts_free(&f);
        return 1;
    }
    if (rw.rounds != 5 || rw.reps != 4 || std::fabs(rw.warm_ms - 50.0) > 1e-6 || std::fabs(rw.tol - 0.35) > 1e-6 || std::fabs(rw.gain - 0.03) > 1e-6) {
        std::printf("FAIL RATE D: unexpected pair.rate.* values rounds=%d reps=%d warm=%.3f tol=%.3f gain=%.3f\n",
                    rw.rounds, rw.reps, rw.warm_ms, rw.tol, rw.gain);
        strata_oc_facts_free(&f);
        return 1;
    }
    std::printf("RATE D: real pair.rate.* rows resolved: rounds=%d reps=%d warm_ms=%.1f tol=%.2f gain=%.2f\n",
                rw.rounds, rw.reps, rw.warm_ms, rw.tol, rw.gain);
    strata_oc_facts_free(&f);
    return 0;
}
CPP
if ! $CXX $INC "$T/q4rows.cpp" -o "$T/q4rows" 2> "$T/q4rows.err"; then
    grep -m8 -E 'error|Error' "$T/q4rows.err"
    echo "FAIL RATE D: q4rows does not build"
    U7_FAIL=1
elif ! printf 'gpu.alloc_gran_mib 8\n' > "$T/rpc.txt" || ! env -i STRATA_ONE_LANE=off timeout 30 "$T/q4rows" "$E/data/one/one-profile.txt" "$T/rpc.txt" "$E/src/qwen4/gen/qwen4.model-facts.txt" "$E/data/one/pair-msi-stealth16-a1vig-q4.txt" > "$T/q4rows.out" 2>&1; then
    cat "$T/q4rows.out"
    U7_FAIL=1
else
    cat "$T/q4rows.out"
fi

# ---- R. one_route_exact legal-ways search: 20000 random cases parity + n=8 time bound (CR row U7, section 10.3) -------------------------
cat > "$T/legal.cpp" <<'CPP'
#include "one/core/one_place.hpp"
#include <chrono>
#include <cstdio>
#include <random>

static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static int ref_3n(const OneColdPick* in, int n, int phase_rows, const OnePairRates* r, int* out) {
    int code, total = 1, best_code = 0, best_off = 0, c, i, ok, off, nst;
    int cur[12];
    double best = -1.0, t;
    if (one_route_check(in, n, phase_rows, r, out) != 0 || n > 12) return 2;
    if (n == 0) return 0;
    for (i = 0; i < n; ++i) total *= 3;
    for (code = 0; code < total; ++code) {
        c = code; ok = 1; off = 0; nst = 0;
        for (i = 0; i < n; ++i) {
            cur[i] = one_route_digit(c % 3); c /= 3;
            if (cur[i] == ONE_LINK && in[i].tier != 1) ok = 0;
            if (cur[i] != ONE_CPU) ++off;
            if (cur[i] == ONE_STAGE) ++nst;
        }
        if (!ok || nst > r->max_stage) continue;
        t = one_route_time_ms(in, n, r, cur);
        if (best < 0 || t < best - 1e-9 || (t <= best + 1e-9 && off < best_off)) { best = t; best_code = code; best_off = off; }
    }
    for (i = 0, c = best_code; i < n; ++i) { out[i] = one_route_digit(c % 3); c /= 3; }
    return 0;
}

int main() {
    std::mt19937 g(12345);
    OnePairRates r{};
    int bad = 0;
    const int cases = 20000;
    for (int c = 0; c < cases; ++c) {
        OneColdPick in[8];
        int a[8], b[8];
        const int n = 1 + (int) (g() % 8);
        r.t_link = 0.05 + (g() % 100) / 200.0; r.r_link = 1e6 * (2 + g() % 20); r.t_card = (g() % 20) / 100.0; r.o_cpu = (g() % 10) / 10.0;
        r.r_cpu = 1e6 * (5 + g() % 60); r.t_row = (g() % 10) / 10.0; r.disk = (g() % 50) / 10.0; r.o_stage = (g() % 10) / 10.0;
        r.r_inpl = (g() % 3 == 0) ? 1e6 * (1 + g() % 20) : 0.0;
        const int ms[5] = {0, 1, 2, 4, 16};
        r.max_stage = ms[g() % 5];
        for (int i = 0; i < n; ++i) { in[i].expert = i; in[i].picks = 1 + (int) (g() % 4); in[i].tier = 1 + (int) (g() % 3); in[i].bytes = 1000000 + (long long) (g() % 9000000); }
        const int ra = one_route_exact(in, n, 1, &r, a), rb = ref_3n(in, n, 1, &r, b);
        if (ra != rb) { ++bad; continue; }
        for (int i = 0; i < n; ++i) if (a[i] != b[i]) { ++bad; break; }
    }
    if (bad != 0) { std::printf("FAIL RATE R: %d/%d cases differed\n", bad, cases); return 1; }
    r.t_link = 0.2; r.r_link = 12.4e6; r.t_card = 0.05; r.o_cpu = 0.3; r.r_cpu = 33e6; r.t_row = 0.4; r.disk = 2.33; r.o_stage = 0.2; r.r_inpl = 0;
    volatile int sink = 0;
    double us_f0 = 0.0, us_f1 = 0.0, us_ref1 = 0.0;
    for (int form = 0; form < 2; ++form) {   // form 0: tiers 2/3, max_stage 0; form 1: tiers 2/3, max_stage 16
        OneColdPick in[8];
        int out[8];
        const int n = 8;
        for (int i = 0; i < n; ++i) { in[i].expert = i * 3; in[i].picks = 1 + (i % 3); in[i].tier = (i % 4 == 0) ? 3 : 2; in[i].bytes = 7800000 + 1000 * i; }
        r.max_stage = form == 0 ? 0 : 16;
        const int reps = 500;
        const double t0 = now_us();
        for (int k = 0; k < reps; ++k) { in[0].picks = 1 + (k & 1); sink += one_route_exact(in, n, 1, &r, out) + out[n - 1]; }
        const double t1 = now_us();
        if (form == 1) {
            for (int k = 0; k < reps; ++k) { in[0].picks = 1 + (k & 1); sink += ref_3n(in, n, 1, &r, out) + out[n - 1]; }
            us_ref1 = (now_us() - t1) / reps;
        }
        const double us = (t1 - t0) / reps;
        if (form == 0) us_f0 = us; else us_f1 = us;
    }
    (void) sink;
    if (us_f0 > 10.0 || us_f1 > 80.0 || us_f1 * 3.0 >= us_ref1) {
        std::printf("FAIL RATE R: one_route_exact n=8 too slow (form0=%.2f us, form1=%.2f us vs ref=%.2f us)\n", us_f0, us_f1, us_ref1);
        return 1;
    }
    std::printf("RATE R: %d cases 0 diffs; n=8 form0=%.2f us form1=%.2f us (vs ref=%.2f us): OK\n", cases, us_f0, us_f1, us_ref1);
    return 0;
}
CPP
if ! nice -n 19 g++ -std=c++17 -O2 -Wall -Wextra -Werror $INC "$T/legal.cpp" -o "$T/legal" 2> "$T/legal.err"; then
    grep -m8 -E 'error|Error' "$T/legal.err"
    echo "FAIL RATE R: legal does not build"
    U7_FAIL=1
elif ! timeout 30 "$T/legal" > "$T/legal.out" 2>&1; then
    cat "$T/legal.out"
    U7_FAIL=1
else
    cat "$T/legal.out"
fi

# ---- Q. real Qwen4 6 probe hooks (RateProbe + CardOps::open + ExpertRunner) -------------------------------------------------------------
cat > "$T/q4rate.cpp" <<'CPP'
#include "qwen4/qwen4_family_step.hpp"
#include "one/core/one_place.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace qwen4;
namespace R = strata::one::rate;

namespace qwen4 {
bool KvCard::open(const KvCardCfg&, std::string*) { return true; }
void KvCard::close() {}
bool KvCard::sync_slot(int, const std::vector<int>&, std::string*) { return true; }
void KvCard::reset_slot(int) {}
const std::vector<QsaLayerState>& KvCard::slot_state(int) const { static std::vector<QsaLayerState> e; return e; }
bool KvCard::save_slot(int, int64_t, uint8_t*, size_t, size_t*, std::string*) const { return false; }
bool KvCard::restore_slot(int, int64_t, const uint8_t*, size_t, std::string*) { return false; }
}

static int n_bad_q = 0;
#define QCHK(c, msg) do { if (!(c)) { std::printf("FAIL RATE Q: %s (line %d)\n", msg, __LINE__); ++n_bad_q; } } while (0)

static void spin_us(int us) {
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() < (double) us) {
    }
}

struct ProbeBack : MoeBackend {
    int stage_put_us = 20, run_dev_us = 20, run_lane_us = 450;
    int sync_calls = 0, stage_put_calls = 0, run_dev_calls = 0, run_lane_calls = 0, alloc_stage_calls = 0;
    int stage_slots = 0;
    std::vector<std::vector<uint8_t>> stage_mem;
    std::vector<DevGroup> last_dev;
    int last_lane_groups = 0;

    bool fetch_routes(const int32_t* ids_dev, int n, std::vector<int32_t>* out, std::string*) override {
        out->assign(ids_dev, ids_dev + n);
        return true;
    }
    bool alloc_dev(int64_t, uint64_t* base, std::string*) override { *base = 0x10000ULL; return true; }
    bool put_dev(uint64_t, const void*, int64_t, std::string*) override { return true; }
    bool alloc_stage(int slots, int64_t slot_bytes, uint64_t* base, std::string*) override {
        ++alloc_stage_calls;
        stage_slots = slots;
        stage_mem.assign((size_t) slots, std::vector<uint8_t>((size_t) slot_bytes, 0));
        *base = 0x20000ULL;
        return true;
    }
    bool stage_put(uint64_t dst, const void* src, int64_t n, std::string*) override {
        ++stage_put_calls;
        spin_us(stage_put_us);
        (void) dst; (void) src; (void) n;
        return true;
    }
    bool run_dev(int, const std::vector<DevGroup>& groups, const float*, int, float*, std::string*) override {
        ++run_dev_calls;
        last_dev = groups;
        spin_us(run_dev_us * (int) groups.size());
        return true;
    }
    bool run_lane(const LaneBatch& batch, const float*, int, float*, std::string*) override {
        ++run_lane_calls;
        last_lane_groups = batch.job.n_groups;
        spin_us(run_lane_us * std::max(1, batch.job.n_groups));
        return true;
    }
    bool sync(std::string*) override { ++sync_calls; return true; }
};

struct ProbeDev : StepDevice {
    ProbeBack be;
    std::vector<ExpertW> exs;
    std::vector<const ExpertW*> ptrs;
    std::vector<std::vector<uint8_t>> blobs;
    std::vector<std::string> files;
    std::vector<float> hx, hparts;
    std::vector<int32_t> hids;
    int probe_buf_calls = 0, probe_free_calls = 0;

    void setup(const std::string& path_a, bool make_files) {
        exs.assign(2, ExpertW{});
        blobs.resize(2);
        const int E = 8;
        const int64_t gb[2] = {512, 768};
        const int gu[2] = {42, 12}, dn[2] = {10, 12};
        for (int il = 0; il < 2; ++il) {
            ExpertW& x = exs[(size_t) il];
            x.n_routed = E; x.gu_type = gu[il]; x.d_type = dn[il];
            x.gate_b = gb[il]; x.up_b = gb[il]; x.down_b = gb[il];
            blobs[(size_t) il].assign((size_t) E * (size_t) x.blob(), (uint8_t) (il + 1));
            const uint8_t* p = blobs[(size_t) il].data();
            x.gate = p; x.up = p + (size_t) E * (size_t) x.gate_b; x.down = p + (size_t) E * (size_t) (x.gate_b + x.up_b);
            x.file[0] = x.file[1] = x.file[2] = 0;
            x.off[0] = 0; x.off[1] = (uint64_t) E * (uint64_t) x.gate_b; x.off[2] = (uint64_t) E * (uint64_t) (x.gate_b + x.up_b);
        }
        ptrs = {&exs[0], &exs[1]};
        files.clear();
        if (make_files) files.push_back(path_a);
    }

    int64_t snap_bytes(const strata::kernels::QsaShapes&) const override { return 64; }
    int lane_fmt_of_type(int t) const override { return t; }
    bool open_weights(const TrunkDims&, const strata::kernels::QsaShapes&, int, std::string*) override { return true; }
    std::vector<const ExpertW*> expert_layers() const override { return ptrs; }
    std::vector<std::string> model_files() const override { return files; }
    MoeBackend* moe_backend() override { return &be; }
    bool lane_start(std::string*) override { return true; }
    int lane_threads() const override { return 4; }
    bool probe_bufs(int n_tok, const std::vector<int32_t>& ids, ProbeBufs* out, std::string*) override {
        ++probe_buf_calls;
        hx.assign((size_t) n_tok * 64u, 0.25f);
        hparts.assign((size_t) n_tok * 4u * 64u, 0.0f);
        hids = ids;
        out->x = hx.data();
        out->parts = hparts.data();
        out->ids_dev = hids.data();
        return true;
    }
    void probe_free() override { ++probe_free_calls; }
    bool open_trunk(MoeRunner&, const KvCard&, std::string*) override { return true; }
    MtpEngine* mtp_engine() override { return nullptr; }
    void close() override {}
    bool slot_clear(int, std::string*) override { return true; }
    bool trunk_pass(const BatchPlan&, const std::vector<int32_t>&, const std::vector<int32_t>&, const std::vector<int>&, bool, StepResult*, std::string*) override { return true; }
    bool commit_slot(int, int, std::string*) override { return true; }
    bool slot_save(int, void*, size_t, size_t*, std::string*) override { return false; }
    bool slot_restore(int, const void*, size_t, std::string*) override { return false; }
};

static void write_file(const std::string& p, size_t bytes) {
    std::FILE* f = std::fopen(p.c_str(), "wb");
    if (f) { std::vector<char> z(bytes, 7); std::fwrite(z.data(), 1, z.size(), f); std::fclose(f); }
}

static int count_rate_keys(const strata_oc_facts* f) {
    int n = 0;
    for (int i = 0; i < f->n; ++i)
        if (std::strncmp(f->a[i].k, R::kPrefix, sizeof R::kPrefix - 1) == 0) ++n;
    return n;
}

int main(int argc, char** argv) {
    if (argc < 3) return 64;
    const std::string dir = argv[1];
    const std::string pair_path = argv[2];
    const std::string shard_a = dir + "/shard_q3_xxs.gguf";
    const std::string shard_b = dir + "/shard_q3_k.gguf";
    write_file(shard_a, 8192);
    write_file(shard_b, 12288);

    // 1. Direct RateProbe check across all 6 hooks
    {
        ProbeDev dev;
        dev.setup(shard_a, false);
        ExpCfg c;
        c.n_layers = 2; c.n_routed = 8; c.n_used = 4; c.hidden = 64; c.ff = 64; c.rb_gu = 1; c.rb_dn = 1;   // INT-17 merge (U7 RATE + U-LANE-LOUD)
        c.fmt_of_type = [&dev](int t) { return dev.lane_fmt_of_type(t); };
        ExpertSet set;
        std::string w;
        QCHK(set.init(c, dev.ptrs, 0, nullptr, &dev.be, &w), ("set.init: " + w).c_str());
        ExpertRunner run(c, set, dev.ptrs, dev.be);
        QCHK(run.init_stage(3, &w), ("init_stage: " + w).c_str());
        auto bufs_fn = [&dev](int nt, const std::vector<int32_t>& ids, ProbeBufs* out, std::string* why) {
            return dev.probe_bufs(nt, ids, out, why);
        };
        RateProbe p(c, set, dev.ptrs, dev.be, run, nullptr, bufs_fn, 0, 3);
        QCHK(p.bodies() == 8, "1 bodies() returns count of cold experts");
        const double c1 = p.cpu_ms(1, 2), c3 = p.cpu_ms(3, 2);
        const double s1 = p.stage_ms(1, 2), s3 = p.stage_ms(3, 2), s5 = p.stage_ms(5, 1);
        const double g0 = p.card_ms(0), g3 = p.card_ms(3);
        const double dk = p.disk_ms();
        OnePairRates r0{}; r0.t_link = 0.1; r0.r_link = 1e6; r0.r_cpu = 1e3; r0.max_stage = 0;
        const double t0 = p.token_ms(r0);
        r0.max_stage = 3;
        const double t3 = p.token_ms(r0);
        QCHK(c1 > 0 && c3 > 0, "1 cpu_ms measures positive ms");
        QCHK(s1 > 0 && s3 > 0 && s5 > 0, "1 stage_ms handles n=1,3 and wrapping n>room");
        QCHK(g0 == 0.0 && g3 > 0.0, "1 card_ms(0)==0 and card_ms(3)>0");
        QCHK(dk == 0.0, "1 disk_ms()==0 without FileStore");
        QCHK(t0 > 0 && t3 > 0, "1 token_ms runs both max_stage=0 and max_stage=3");
        QCHK(dev.be.sync_calls > 0 && dev.be.stage_put_calls > 0 && dev.be.run_dev_calls > 0 && dev.be.run_lane_calls > 0, "1 all backend paths hit");
    }

    // 2. CardOps::open with real pair.rate.* rows loaded from pair_path (max_stage=4, no STRATA_ONE_PAIR_LANE)
    strata_oc_facts f; strata_oc_facts_init(&f);
    strata_oc_load_kv(&f, pair_path.c_str(), "pair.", "pair.");
    strata_oc_set(&f, "pair.rate.warm_ms", "2");   // keep host unit test sub-second while keeping rounds=5, reps=4, tol=0.35, gain=0.03 from pair file
    strata_oc_set(&f, "pair.route.max_stage", "4");
    strata_oc_set(&f, "pair.lane.rb_gu", "1");   // INT-17 merge (U7 RATE + U-LANE-LOUD)
    strata_oc_set(&f, "pair.lane.rb_dn", "1");
    strata_oc_set(&f, "pc.gpu.name", "RTX_TEST");

    TrunkDims d{};
    d.n_trunk = 2; d.drafter_layers = 0; d.n_routed = 8; d.n_used = 4; d.hidden = 64; d.ffn = 64; d.m_forest_cap = 4; d.vocab = 32;
    strata_reader rd{};

    // 2a. STAGE faster than CPU -> measured, max_stage == 4
    ProbeDev dev;
    dev.setup(shard_a, true);
    {
        CardOps ops(&dev, [&](StepRows* sr, std::string* w) { return step_rows_read(&f, sr, w); });
        ops.set_facts(&f);
        strata_family fam{}; fam.max_slots = 1; fam.max_ctx = 8;
        ops.set_port(&fam);
        ops.idx_state_bytes(d, 64);
        std::string w;
        QCHK(ops.open(&rd, d, &w), ("2a CardOps::open: " + w).c_str());
        QCHK(ops.exp_cfg().rates_ok && ops.exp_cfg().rates.max_stage == 4, "2a stage wins -> rates_ok=true and max_stage=4");
        QCHK(ops.exp_cfg().layer_rates.size() == 2 && ops.exp_cfg().layer_rates[1].max_stage == 4, "2a both layer classes calibrated");
        QCHK(count_rate_keys(&f) == 14, "2a 2 classes x 7 fields = 14 pair.rate.k.* rows written");
        QCHK(dev.probe_free_calls >= 1, "2a temporary probe device buffers freed after open");
        ops.close();
    }

    // 2b. Re-open with same shard_a -> kKept (0 token_ms runs!)
    const int tok_before = dev.be.run_dev_calls;
    dev.be.run_dev_calls = 0; dev.be.run_lane_calls = 0;
    {
        CardOps ops(&dev, [&](StepRows* sr, std::string* w) { return step_rows_read(&f, sr, w); });
        ops.set_facts(&f);
        strata_family fam{}; fam.max_slots = 1; fam.max_ctx = 8;
        ops.set_port(&fam);
        ops.idx_state_bytes(d, 64);
        std::string w;
        QCHK(ops.open(&rd, d, &w), ("2b CardOps::open kept: " + w).c_str());
        QCHK(ops.exp_cfg().rates_ok && ops.exp_cfg().rates.max_stage == 4, "2b kept verdict max_stage=4");
        QCHK(dev.be.run_dev_calls == 0 && dev.be.run_lane_calls > 0, "2b stored row checked by holds() only (no token_ms)");
        ops.close();
    }
    (void) tok_before;

    // 2c. Shard swap (shard_b): CR:653 key includes shard name+bytes -> re-measures -> 28 keys
    dev.setup(shard_b, true);
    dev.be.stage_put_us = 450; dev.be.run_dev_us = 200; dev.be.run_lane_us = 20;   // CPU faster on this second class test
    {
        CardOps ops(&dev, [&](StepRows* sr, std::string* w) { return step_rows_read(&f, sr, w); });
        ops.set_facts(&f);
        strata_family fam{}; fam.max_slots = 1; fam.max_ctx = 8;
        ops.set_port(&fam);
        ops.idx_state_bytes(d, 64);
        std::string w;
        QCHK(ops.open(&rd, d, &w), ("2c CardOps::open shard_b: " + w).c_str());
        QCHK(ops.exp_cfg().rates_ok && ops.exp_cfg().rates.max_stage == 0, "2c CPU faster -> verdict max_stage=0");
        QCHK(count_rate_keys(&f) == 28, "2c different shard creates distinct key (+14 keys = 28)");
        ops.close();
    }

    strata_oc_facts_free(&f);
    if (n_bad_q != 0) return 1;
    std::printf("RATE Q: real Qwen4 6 probe hooks, CardOps::open rate::start, shard key, kept & cpu verdicts: OK\n");
    return 0;
}
CPP
if ! $CXX -pthread $INC "$T/q4rate.cpp" -o "$T/q4rate" 2> "$T/q4rate.err"; then
    head -25 "$T/q4rate.err"
    echo "FAIL RATE Q: q4rate does not build"
    U7_FAIL=1
elif ! timeout 30 "$T/q4rate" "$T" "$E/data/one/pair-msi-stealth16-a1vig-q4.txt" > "$T/q4rate.out" 2>&1; then
    cat "$T/q4rate.out"
    U7_FAIL=1
else
    cat "$T/q4rate.out"
fi

[ "$U7_FAIL" = 0 ] || fail "U7 checks (D/R/Q) did not pass"

# ---- M. mutations: each must make case B fail in the named check ----------------------------------------------------------------------------
mutate() {   # $1 name  $2 old text  $3 new text  $4 a word of the check that must fail
    local m="$T/mut-$1"
    mkdir -p "$m/one/core"
    ln -s "$E"/src/one/core/* "$m/one/core/"   # one process for all the links
    rm "$m/one/core/one_place.hpp"
    python3 -I - "$E/src/one/core/one_place.hpp" "$m/one/core/one_place.hpp" "$2" "$3" <<'PY' || fail "M $1: the text to change is not there one time"
import sys
src, dst, old, new = sys.argv[1:5]
t = open(src, encoding="utf-8").read()
if t.count(old) != 1:
    sys.exit(1)
open(dst, "w", encoding="utf-8").write(t.replace(old, new))
PY
    $CXX -I "$m" $INC "$T/rate.cpp" -o "$m/rate" 2> "$m/build.err" || { head -20 "$m/build.err"; fail "M $1 does not build"; }
    timeout 20 "$m/rate" "$m/rows.txt" > "$m/out" 2>&1 && fail "M mutation $1 is not caught"
    grep -q -- "$4" "$m/out" || { cat "$m/out"; fail "M mutation $1 is caught by another check, not '$4'"; }
    echo "RATE M: mutation $1 is caught: $(grep -m1 -- "$4" "$m/out")"
}
# At most 2 builds at a time (rule 4 of the common brief); the results print in the order of the calls.
NM=0
mutate_bg() { NM=$((NM + 1)); ( mutate "$@" ) > "$T/res-$NM" 2>&1 & if [ $((NM % 2)) = 0 ]; then wait; fi; }
mutate_bg tol-ignored 'f = 1.0 + w.tol;' 'f = 1.0e9;' '40 % off'
mutate_bg stage-lane-unchecked ' && ts < f * ws && ts > ws / f;' ' && ws > 0;' 'stage lane 40 %'
mutate_bg no-least 't1 = std::min(t1, a); t3 = std::min(t3, b);' 't1 = a; t3 = b;' 'least of the rounds'
mutate_bg gain-ignored 'on = b <= a * (1.0 - w.gain);' 'on = b <= a;' 'row gain'
mutate_bg room0-runs 'if (room < 1) return kNoProbe;' 'if (room < 0) return kNoProbe;' 'room 0'
mutate_bg verdict-lost 't.max_stage = on ? room : 0;' 't.max_stage = room;' 'verdict off is kept'
mutate_bg key-no-build 'return std::string(build) + " | " + pack' 'return std::string(build, 0) + " | " + pack' 'another build id'
mutate_bg bodies-ignored 'std::min(room, p.bodies())' 'room' 'at most bodies()'
wait
for i in $(seq 1 "$NM"); do cat "$T/res-$i"; done
if grep -q "^FAIL RATE" "$T"/res-*; then fail "M a mutation check did not hold"; fi
echo "PASS RATE"
