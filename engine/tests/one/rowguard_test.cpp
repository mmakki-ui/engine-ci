// rowguard_test.cpp - unit ROWGUARD (18 Dec 2026, MERGE-REVIEW-18DEC-r0.md ranks 16, 22, 25, 28, 39): a missing row is a loud line, not a silent value. ASD-STE100.
// Host test: g++ only (no CUDA, no card). Run: rowguard_test <engine/data/one folder> <engine/src folder>
//   R16  the Inkling2 pair file has pair.verify.ctx_slope_us (1..2000) and the DS and Q4 files do not (no reader), so STRATA_ONE_TREE_COST=auto does not fall back to the parent.
//   R22  ds4_one_rows::load with no pair rows gives one line that names STRATA_ONE_PROFILE and STRATA_ONE_PAIR.
//   R25  Missing owner.pin_cap_gb makes one_huge_cap_default print [one-pin] WARNING. eval_auto warns on soft runs and stops hard runs.
//   R28  the tier step names the CPU route when the lane rates are not valid (source check: the line is in one_tier.hpp).
//   R39  the ring rows are in the DeepSeek pair file and in defs(); the stage pick launch has the DS guard and the launch check (source check).
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>

#include "one_core.hpp"
#include "one_params.hpp"
#include "one_huge.hpp"
#include "dsv41/ds4_one_rows.hpp"

static int g_fail = 0, g_ok = 0;
#define CHECK(c) do { if (c) ++g_ok; else { ++g_fail; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

static std::string slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
// the value of "key value" at a line start, or "" (a comment line does not count)
static std::string row_of(const std::string& text, const char* key) {
    std::istringstream is(text);
    std::string line;
    const std::string k = std::string(key) + " ";
    while (std::getline(is, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.compare(0, k.size(), k) == 0) return line.substr(k.size());
    }
    return "";
}
static std::string capture(FILE* f) {
    std::rewind(f);
    char b[4096] = {0};
    const size_t n = std::fread(b, 1, sizeof b - 1, f);
    b[n] = 0;
    return std::string(b);
}

int main(int argc, char** argv) {
    if (argc < 3) { std::printf("usage: rowguard_test <data/one> <src>\n"); return 2; }
    const std::string data = argv[1], src = argv[2];

    // ---- R16
    const char* pf[] = {"pair-msi-stealth16-a1vig-ds.txt", "pair-msi-stealth16-a1vig-ink.txt", "pair-msi-stealth16-a1vig-q4.txt"};
    // MN-4: only Inkling2 reads the row (one_tree_cost.hpp:10-11: DeepSeek and Qwen4 are N/A), so only its pair file holds it; the DS and Q4 files must not
    for (const char* f : pf) {
        const std::string v = row_of(slurp(data + "/" + f), "pair.verify.ctx_slope_us");
        const double x = v.empty() ? 0.0 : std::atof(v.c_str());
        if (std::strstr(f, "-ink.txt") != nullptr) {
            CHECK(x >= 1.0 && x <= 2000.0);
            CHECK(v == "46");  // one/opt/one_tree_cost.hpp:5-7, R4 carried 0.046 ms per 1000
        } else CHECK(v.empty());
    }

    // ---- R22
    {
        strata_one_facts f = {nullptr, 0, 0};
        FILE* lg = std::tmpfile();
        CHECK(!ds4_one_rows::load(&f, lg));
        const std::string t = capture(lg);
        std::fclose(lg);
        CHECK(t.find("STRATA_ONE_PROFILE and STRATA_ONE_PAIR") != std::string::npos);
        CHECK(t.find("pair.stage.fit_mb") != std::string::npos);   // each missing row is still named
        strata_one_facts_free(&f);
    }

    // ---- R25 (a): the ledger cap, params active, no row
    {
        strata_op_global()->active = 1;   // a profile is loaded; it holds no STRATA_ONE_PIN_CAP_BYTES
        FILE* keep = stderr;
        std::fflush(stderr);
        FILE* tmp = std::tmpfile();
        const int saved = dup(fileno(stderr));
        dup2(fileno(tmp), fileno(stderr));
        const long long cap = one_huge_cap_default();
        std::fflush(stderr);
        dup2(saved, fileno(stderr));
        close(saved);
        (void) keep;
        const std::string t = capture(tmp);
        std::fclose(tmp);
        CHECK(cap == 0);
        CHECK(t.find("[one-pin] WARNING") != std::string::npos && t.find("owner.pin_cap_gb") != std::string::npos);
        strata_op_global()->active = 0;
    }
    // ---- R25 (b): eval_auto: a hard run with the PC facts and no pin cap row stops; a soft run says it and goes on
    {
        for (int hard = 0; hard <= 1; ++hard) {
            strata_oc_facts f;
            strata_oc_facts_init(&f);
            strata_oc_set(&f, "pc.mem.avail_gb", "40");
            strata_oc_set(&f, "owner.min_avail_ram_gb", "4");
            strata_oc_set(&f, "pair.reserve_mib", "7");   // isolate the pin fault even under STRATA_ONE_STRICT
            strata_op_table t;
            std::memset(&t, 0, sizeof t);
            FILE* lg = std::tmpfile();
            const int rc = strata_op_eval_auto(&f, &t, 3, hard, lg);
            const std::string s = capture(lg);
            std::fclose(lg);
            CHECK(s.find("owner.pin_cap_gb") != std::string::npos);
            CHECK(hard ? rc == -1 : rc == 0);
            const std::string reason = " one-params: owner.pin_cap_gb missing or not above 0: the pin cap is 0 and no pin is booked";
            CHECK(s == (hard ? "[one-fault]" + reason + ": stop (exit 2)\n" : "[one-pin] WARNING" + reason + "\n"));
            CHECK(strata_op_table_get(&t, "STRATA_ONE_PIN_CAP_BYTES") == nullptr);
            strata_op_table_free(&t);
            strata_oc_facts_free(&f);
        }
    }

    // ---- R28 (source check; the run of the step with no rates is in e4/TIER-STEP.sh R9, which reads the one [one-tier] line)
    {
        const std::string t = slurp(src + "/one/core/one_tier.hpp");
        CHECK(t.find("[one-tier] no valid lane rates") != std::string::npos);
    }

    // ---- R39
    {
        const std::string ds = slurp(data + "/pair-msi-stealth16-a1vig-ds.txt");
        CHECK(row_of(ds, "pair.lane.ring_spin_ms") == "250");
        CHECK(row_of(ds, "pair.lane.ring_nap_us") == "20");
        int seen = 0;
        for (const auto& d : ds4_one_rows::defs()) if (!std::strcmp(d.key, "pair.lane.ring_spin_ms") || !std::strcmp(d.key, "pair.lane.ring_nap_us")) ++seen;
        CHECK(seen == 2);
        for (const auto& d : ds4_one_rows::defs())
            if (!std::strcmp(d.key, "pair.lane.ring_spin_ms") || !std::strcmp(d.key, "pair.lane.ring_nap_us")) CHECK(d.need);   // M2: a required row
        const std::string m = slurp(src + "/dsv41/ds4_model.cu");
        CHECK(m.find("int nap_us() const { return 20; }") == std::string::npos);   // no code constant
        CHECK(m.find(": 250L)") == std::string::npos && m.find("rowi(\"pair.lane.ring_nap_us\") : 20") == std::string::npos);   // M2: no 250 and no 20 fallback
        const std::string p = slurp(src + "/one/opt/one_stage_pick.cuh");
        const std::string launch = slurp(src + "/dsv41/ds4_launch.h");
        const std::string guard = row_of(launch, "#if");
        CHECK(guard.find("!defined(STRATA_METAL)") != std::string::npos);
        CHECK(p.find("#if " + guard + "\n#define ONE_STAGE_PICK_DEV 1") != std::string::npos);
        CHECK(p.find("defined(__HIPCC__)") != std::string::npos);                    // the HIP guard
        CHECK(p.find("cudaPeekAtLastError()") != std::string::npos);                 // the launch check
        CHECK(p.find("cudaGetLastError()") == std::string::npos);                    // M1: the check does not clear the error of the caller
        const std::string rt = slurp(src + "/dsv41/ds4_read_trace.hpp");             // M3: the dead pool points and the Making struct are gone
        CHECK(rt.find("kPoolBegin") == std::string::npos && rt.find("struct Making") == std::string::npos);
    }

    // ---- R25 round 2 (M5): the Inkling2 arena books use the one cap
    {
        const std::string r = slurp(src + "/inkling2/cuda/ink_runner.cuh");
        CHECK(r.find("ink_trace::kPinCapBytes") == std::string::npos);
        CHECK(r.find("ink_trace::arena_cap_bytes()") != std::string::npos);
    }

    // ---- R16 (M4): each literal one_row key of the sources has a row. A pair.* key is in at least one pair file, and in each pair file unless the gap is in the table below.
    // The table is the list of the gaps that stand at round 2 (19 Dec 2026). A new gap fails here. A listed gap that now has its row fails too (remove it from the table).
    {
        const char* fam[3] = {"ds", "ink", "q4"};
        std::string pt[3];
        for (int i = 0; i < 3; ++i) pt[i] = slurp(data + "/pair-msi-stealth16-a1vig-" + fam[i] + ".txt");
        std::map<std::string, std::set<std::string>> gap;   // key -> the families that have no row
        // Q4DEAD (243e0e06) removed the Qwen4 cache and lend rows and their readers (S1 qwen4_family_exp.hpp:293,406).
        // The 10 pair.cache.* keys and pair.lend.keep_free_mib of the old gap list have no one_row literal now: the scan cannot see them.
        // lru_k and recent_n: one_row at one_cache.hpp:103,106; the only callers are ds4_model.cu:1561,1793,3356 (no Qwen4 caller).
        gap["pair.cache.lru_k"] = {"q4"};
        gap["pair.cache.recent_n"] = {"q4"};
        gap["pair.verify.ctx_slope_us"] = {"ds", "q4"};   // MN-4: only Inkling2 reads it (ink_df2.cuh includes one_tree_cost.hpp)
        gap["pair.kv.read_m_max"] = {"q4"};     // read by one_pxc.hpp (Inkling2, DeepSeek); Qwen4 does not include it
        gap["pair.lane.ref_bytes"] = {"q4"};    // read by one_pxc.hpp auto_slots_from_facts
        gap["pair.pool.arm_pad_mib"] = {"ds", "q4"};   // read by ink_one_rows.hpp (Inkling2 only)
        gap["pair.graph_host.max_experts"] = {"ds", "ink", "q4"};   // optional by design: no row = no limit (one_graph_host.hpp, max_exp >= 1)
        std::set<std::string> keys;
        for (const auto& e : std::filesystem::recursive_directory_iterator(src)) {
            if (!e.is_regular_file()) continue;
            const std::string ext = e.path().extension().string();
            if (ext != ".hpp" && ext != ".h" && ext != ".cpp" && ext != ".cu" && ext != ".cuh") continue;
            const std::string t = slurp(e.path().string());
            for (size_t pos = 0; (pos = t.find("one_row", pos)) != std::string::npos; pos += 7) {
                size_t q = pos + 7;
                if (t.compare(q, 4, "_num") == 0) q += 4;
                if (t.compare(q, 2, "(\"") != 0) continue;
                const size_t e2 = t.find('"', q + 2);
                if (e2 == std::string::npos) continue;
                const std::string k = t.substr(q + 2, e2 - q - 2);
                if (k.compare(0, 5, "pair.") == 0) keys.insert(k);
            }
        }
        CHECK(keys.size() > 40);   // the scan found the keys
        for (const std::string& k : keys) {
            for (int i = 0; i < 3; ++i) {
                const bool has = !row_of(pt[i], k.c_str()).empty();
                const bool listed = gap.count(k) != 0 && gap[k].count(fam[i]) != 0;
                if (has == listed) std::printf("ROW GAP: %s in pair-%s: %s\n", k.c_str(), fam[i], has ? "has a row but is in the gap table" : "has no row and is not in the gap table");
                CHECK(has != listed);
            }
        }
    }

    std::printf("ROWGUARD: %d ok, %d fail\n", g_ok, g_fail);
    return g_fail == 0 ? 0 : 1;
}
