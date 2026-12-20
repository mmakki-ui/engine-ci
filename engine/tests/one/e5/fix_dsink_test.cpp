// fix_dsink_test.cpp - host tests for FIX-DSINK DeepSeek items 1..3 after 08:22 EST merge of 2373d14a (item 4 moved to h-fixq4t3b; item 5 moved to h-fixink). ASD-STE100.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "one_core.hpp"
#include "one_facts.hpp"
#include "one_params.hpp"
#include "one_parked.hpp"
#include "one_park.hpp"
#include "one_serve_keep.hpp"
#include "one_serve_slots.hpp"
#include "one_serve_step.hpp"
#include "ds4_one_rows.hpp"
#include "ds4_one_conv.hpp"
#include "ds4_family.hpp"

namespace sv = strata::one::serve;
namespace fs = std::filesystem;

static int g_fail = 0;
#define CK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL fix_dsink_test:%d: %s\n", __LINE__, (msg)); ++g_fail; } \
    else { std::fprintf(stdout, "ok   %s\n", (msg)); } \
} while (0)

static std::string read_all(const fs::path& p) {
    std::ifstream ifs(p);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static bool load_pair_file(const fs::path& p, strata_one_facts* out) {
    std::memset(out, 0, sizeof(*out));
    std::ifstream ifs(p);
    if (!ifs) return false;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        if (line.rfind("FORM|", 0) == 0 || line.rfind("KEY|", 0) == 0 || line.rfind("KIND|", 0) == 0 ||
            line.rfind("JOB|", 0) == 0 || line.rfind("PROBES|", 0) == 0 || line.rfind("RECORD|", 0) == 0 ||
            line.rfind("VAL|", 0) == 0 || line.rfind("NOVERDICT|", 0) == 0) continue;
        const size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        strata_one_set(out, line.substr(0, sp).c_str(), line.substr(sp + 1).c_str());
    }
    return true;
}

// ---- Test 1: Item 1 (LENS-CARDROOM fault 4: DeepSeek opt-in reserve slack + ZC stage buffer) ----
static void test_item1_reserve_slack(const fs::path& eng) {
    strata_one_facts f;
    CK(load_pair_file(eng / "data/one/pair-msi-stealth16-a1vig-ds.txt", &f), "item1: read pair-ds.txt");
    double slack = -1.0, zc_sl = -1.0;
    const bool has_row = strata_one_fact_dbl(&f, "pair.dsload.alloc_slack_mib", &slack);
    const bool has_zc = strata_one_fact_dbl(&f, "pair.dsload.zc_reserve_slack", &zc_sl);
    CK(has_row && slack == 0.0 && has_zc && zc_sl == 0.0,
       "item1: default pair.dsload.{alloc_slack_mib,zc_reserve_slack} are 0/0 (preserves frozen Side A placement hash on all 5 DeepSeek gates)");
    bool in_defs = false, zc_in_defs = false;
    for (const auto& d : ds4_one_rows::defs()) {
        if (std::strcmp(d.key, "pair.dsload.alloc_slack_mib") == 0) in_defs = true;
        if (std::strcmp(d.key, "pair.dsload.zc_reserve_slack") == 0) zc_in_defs = true;
    }
    CK(in_defs && zc_in_defs, "item1: pair.dsload.{alloc_slack_mib,zc_reserve_slack} declared in ds4_one_rows::defs()");
    const std::string cu = read_all(eng / "src/dsv41/ds4_model.cu");
    CK(cu.find("dsload_extra_reserve_bytes") != std::string::npos,
       "item1: ds4_model.cu place_experts uses ds4_one_rows::dsload_extra_reserve_bytes");
    // Default rows (0/0) subtract 0 bytes so frozen Side A placement hashes remain bit-identical.
    ds4_one_rows::Rows rows = ds4_one_rows::from_facts(&f);
    CK(ds4_one_rows::dsload_extra_reserve_bytes(rows, false, 10274612u, 8, 7680u * 8u) == 0.0 &&
       ds4_one_rows::dsload_extra_reserve_bytes(rows, true, 10274612u, 8, 7680u * 8u) == 0.0,
       "item1: default 0/0 rows subtract 0 bytes (bit-identical frozen Side A placement)");
    // Opt-in rows (48/1) cover g4-b/c (-38 MiB), ds-t2 (-32 MiB), and ds-t2zc (-110.4 MiB = 48 + 78.41 MiB).
    rows.v["pair.dsload.alloc_slack_mib"] = 48.0;
    rows.v["pair.dsload.zc_reserve_slack"] = 1.0;
    const double extra_no_zc = ds4_one_rows::dsload_extra_reserve_bytes(rows, false, 10274612u, 8, 7680u * 8u);
    const double extra_zc = ds4_one_rows::dsload_extra_reserve_bytes(rows, true, 10274612u, 8, 7680u * 8u);
    CK(extra_no_zc >= (double)(48ull << 20), "item1: opt-in 48/1 dsload_extra_reserve_bytes(want_zc=false) >= 48 MiB");
    CK(extra_zc >= (double)(126ull << 20), "item1: opt-in 48/1 dsload_extra_reserve_bytes(want_zc=true) >= 126 MiB (48 MiB slack + 78.4 MiB ZC stage)");
}

// ---- Test 2: Item 2 (PREFAULT-gates fault 5: DeepSeek conversation parking via core ParkStore) ----
struct FakeDs4Model {
    static constexpr uint64_t kMagic = 0x31544f4c53345344ull;
    struct Seq {
        std::vector<int32_t> toks;
        std::vector<int64_t> cks;
    };
    std::vector<Seq> seqs{2};
    int cur = 0;
    int save_calls = 0;
    int load_calls = 0;
    int restore_calls = 0;

    int seq_count() const { return (int)seqs.size(); }
    int64_t max_context() const { return 131072; }
    void seq_bind(int s) { cur = s; }
    int64_t seq_pos(int s) const { return (int64_t)seqs[(size_t)s].toks.size(); }
    std::string slot_identity() const { return "fake-ds4-v1"; }
    std::vector<int64_t> check_positions() const { return seqs[(size_t)cur].cks; }
    void reset() { seqs[(size_t)cur].toks.clear(); seqs[(size_t)cur].cks.clear(); }
    void checkpoint(int) {
        const int64_t p = (int64_t)seqs[(size_t)cur].toks.size();
        if (p > 0) seqs[(size_t)cur].cks.push_back(p);
    }
    int64_t restorable(int64_t lim) const {
        int64_t best = -1;
        for (int64_t c : seqs[(size_t)cur].cks) if (c <= lim && c > best) best = c;
        return best;
    }
    bool restore(int64_t lim) {
        const int64_t p = restorable(lim);
        if (p < 0) return false;
        ++restore_calls;
        seqs[(size_t)cur].toks.resize((size_t)p);
        auto& ck = seqs[(size_t)cur].cks;
        ck.erase(std::remove_if(ck.begin(), ck.end(), [p](int64_t x) { return x > p; }), ck.end());
        return true;
    }
    uint64_t slot_save(std::vector<uint8_t>& out, std::string& err, int64_t at = -1) {
        ++save_calls;
        const Seq& q = seqs[(size_t)cur];
        const int64_t ep = at < 0 ? (int64_t)q.toks.size() : at;
        if (ep <= 0 || ep > (int64_t)q.toks.size()) { err = "bad pos"; return 0; }
        std::vector<int64_t> cks;
        for (int64_t c : q.cks) if (c > 0 && c <= ep) cks.push_back(c);
        const std::string id = slot_identity();
        const uint64_t il = (uint64_t)id.size();
        const uint64_t ntok = (uint64_t)ep;
        const uint64_t nck = (uint64_t)cks.size();
        out.resize(8 + 8 + (size_t)il + 8 + (size_t)ntok * 4 + 8 + (size_t)nck * 8 + 8);
        size_t off = 0;
        auto put = [&](const void* p, size_t b) { std::memcpy(out.data() + off, p, b); off += b; };
        const uint64_t m = kMagic;
        put(&m, 8); put(&il, 8); put(id.data(), (size_t)il); put(&ntok, 8);
        put(q.toks.data(), (size_t)ntok * 4);
        put(&nck, 8);
        if (nck > 0) put(cks.data(), (size_t)nck * 8);
        put(&m, 8);
        return (uint64_t)out.size();
    }
    bool slot_load(const uint8_t* data, size_t bytes, int64_t n_pos, std::string& err) {
        ++load_calls;
        if (bytes < 40) { err = "short"; return false; }
        uint64_t m0 = 0, il = 0, m1 = 0, ntok = 0, nck = 0;
        std::memcpy(&m0, data, 8);
        std::memcpy(&il, data + 8, 8);
        std::memcpy(&m1, data + bytes - 8, 8);
        if (m0 != kMagic || m1 != kMagic || 24 + il > bytes) { err = "bad header"; return false; }
        const std::string id(reinterpret_cast<const char*>(data + 16), (size_t)il);
        if (id != slot_identity()) { err = "id mismatch"; return false; }
        size_t off = 16 + (size_t)il;
        std::memcpy(&ntok, data + off, 8); off += 8;
        if ((int64_t)ntok != n_pos) { err = "pos mismatch"; return false; }
        Seq& q = seqs[(size_t)cur];
        q.toks.resize((size_t)ntok);
        std::memcpy(q.toks.data(), data + off, (size_t)ntok * 4);
        off += (size_t)ntok * 4;
        std::memcpy(&nck, data + off, 8); off += 8;
        q.cks.resize((size_t)nck);
        if (nck > 0) std::memcpy(q.cks.data(), data + off, (size_t)nck * 8);
        return true;
    }
};

static void test_item2_park_port(const fs::path& eng, const fs::path& work) {
    strata_one_facts f;
    CK(load_pair_file(eng / "data/one/pair-msi-stealth16-a1vig-ds.txt", &f), "item2: read pair-ds.txt");
    double ram_mib = -1.0;
    CK(strata_one_fact_dbl(&f, "pair.park.ram_mib", &ram_mib) && ram_mib > 0.0,
       "item2: pair.park.ram_mib > 0 in pair-ds.txt");
    const std::string ds4_main = read_all(eng / "src/dsv41/ds4_main.cpp");
    CK(ds4_main.find("return on(\"STRATA_DS4_SLOT_KEEP\") ?") == std::string::npos,
       "item2: ds4_main.cpp no longer refuses STRATA_DS4_SLOT_KEEP=1");
    const std::string ds4_fam = read_all(eng / "src/dsv41/ds4_family.hpp");
    CK(ds4_fam.find("make_park_port") != std::string::npos,
       "item2: ds4_family.hpp provides make_park_port for core ParkStore");

    // Check core ParkedState supports checkpoints() and ParkStore::find() matches checkpoint prefix
    const std::string parked_h = read_all(eng / "src/one/core/one_parked.hpp");
    CK(parked_h.find("checkpoints()") != std::string::npos,
       "item2: core one_parked.hpp ParkedState exposes virtual checkpoints()");

    // Verify ds4_model.cu slot_save searches ck[0..2] in addition to mk and preserves explicit_at
    const std::string cu = read_all(eng / "src/dsv41/ds4_model.cu");
    const size_t p_ss = cu.find("uint64_t slot_save(std::vector<uint8_t>& out");
    const size_t p_sl = cu.find("bool slot_load(const uint8_t* data", p_ss);
    const std::string ss_body = (p_ss != std::string::npos && p_sl != std::string::npos) ? cu.substr(p_ss, p_sl - p_ss) : std::string();
    CK(ss_body.find("explicit_at") != std::string::npos && ss_body.find("check_at(i)") != std::string::npos,
       "item2: ds4_model.cu slot_save searches ck[0..2] and mk via check_at(i) and honors explicit_at");

    // End-to-end runtime test: ds4_family::make_park_port + core ParkStore (RAM repeat checkpoint + continuation + disk round-trip)
    FakeDs4Model fm;
    sv::ParkStore ps;
    sv::ParkConfig pc;
    pc.ram_bytes = 64ll << 20;
    pc.min_tokens = 1024;
    pc.dir = (work / "park_disk").string();
    pc.cap_bytes = 64ll << 20;
    pc.tag = "ds4-test";
    pc.identity = []() { return std::string("test-ds4-pack|"); };
    ps.start(ds4_family::make_park_port(&fm), pc, {}, nullptr);
    CK(ps.on() && ps.disk_on(), "item2: ParkStore initializes with ds4_family::make_park_port (RAM + disk)");

    // Build Conversation A (prompt 6124 -> checkpoint at 6123, generated 43 -> total 6167) and Conversation B (2000 tokens).
    std::vector<int32_t> convA(6167), convB(2000);
    for (int i = 0; i < 6167; ++i) convA[(size_t)i] = 100 + (i % 997);
    for (int i = 0; i < 2000; ++i) convB[(size_t)i] = 2000 + (i % 991);

    fm.seq_bind(0);
    fm.seqs[0].toks = convA;
    fm.seqs[0].cks = {6123};
    CK(ps.park_current(0, convA), "item2: park_current saves full DeepSeek conversation A (6167 toks, ckpt 6123)");

    // Overwrite slot 0 with Conversation B and park it too.
    fm.seqs[0].toks = convB;
    fm.seqs[0].cks = {1999};
    CK(ps.park_current(0, convB), "item2: park_current saves full DeepSeek conversation B (2000 toks)");

    // Repeat prompt A (6124 tokens): ParkStore::find must hit checkpoint 6123 inside parked A (6167) and unpark + restore(6123)!
    std::vector<int32_t> repeatA(convA.begin(), convA.begin() + 6124);
    sv::Parked taken;
    int pl = 0;
    CK(ps.find(0, repeatA, 0, taken, pl) && pl == 6123,
       "item2: ParkStore::find matches checkpoint 6123 inside parked 6167-token conversation A on repeat prompt");
    CK(ps.unpark(0, pl, taken) && fm.seq_pos(0) == 6123 && fm.restore_calls == 1,
       "item2: ParkStore::unpark restores DeepSeek slot 0 to exact checkpoint 6123");

    // Continuation of B (2000 + 20 new tokens): ParkStore::find hits full 2000-token B and unparks without restore!
    std::vector<int32_t> contB = convB;
    for (int i = 0; i < 20; ++i) contB.push_back(9000 + i);
    sv::Parked takenB;
    int plB = 0;
    CK(ps.find(0, contB, 0, takenB, plB) && plB == 2000,
       "item2: ParkStore::find matches full 2000-token conversation B on multi-turn continuation");
    CK(ps.unpark(0, plB, takenB) && fm.seq_pos(0) == 2000,
       "item2: ParkStore::unpark loads full 2000-token conversation B into slot 0");

    // Disk stop_pass + fresh ParkStore reload test:
    CK(ps.park_current(0, convB), "item2: re-park B before stop_pass");
    ps.stop_pass(1, [](int) -> const std::vector<int32_t>* { return nullptr; });
    sv::ParkStore ps2;
    sv::ParkConfig pc2 = pc;
    pc2.ram_bytes = 0;   // disk-only reload
    pc2.tag = "ds4-test-disk";
    ps2.start(ds4_family::make_park_port(&fm), pc2, {}, nullptr);
    fm.reset();
    sv::Parked takenDisk;
    int plDisk = 0;
    CK(ps2.find(0, contB, 0, takenDisk, plDisk) && plDisk == 2000 && ps2.unpark(0, plDisk, takenDisk) && fm.seq_pos(0) == 2000,
       "item2: DeepSeek conversation survives disk stop_pass and reloads via make_park_port::from_bytes");
}

// ---- Test 3: Item 3 (PREFAULT-gates fault 6: pair.serve.read_chunk = 131072 for YOCO) ----
static void test_item3_read_chunk_yoco(const fs::path& eng) {
    strata_one_facts f;
    CK(load_pair_file(eng / "data/one/pair-msi-stealth16-a1vig-ds.txt", &f), "item3: read pair-ds.txt");
    double rc = 0.0;
    CK(strata_one_fact_dbl(&f, "pair.serve.read_chunk", &rc) && rc >= 131072.0,
       "item3: pair.serve.read_chunk >= 131072 in pair-ds.txt so 111K prefill keeps YOCO layer skipping");
    // Simulate ds4_model.cu:14654-14657 YOCO skip arithmetic on 111534 tokens:
    // yoco = 20, nl = 40, win = 16 -> keep = (40 - 20) * (16 - 1) + 16 = 316, kYocoMin = 2048.
    const int n_total = 111534;
    const int chunk = (int)rc;
    const int n_calls = (n_total + chunk - 1) / chunk;
    CK(n_calls == 1, "item3: 111534-token prompt enters m.feed() in 1 call (YOCO active across full prompt)");
}

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    const fs::path eng(argv[1]);
    const fs::path work(argv[2]);
    test_item1_reserve_slack(eng);
    test_item2_park_port(eng, work);
    test_item3_read_chunk_yoco(eng);
    if (g_fail > 0) {
        std::fprintf(stderr, "fix_dsink_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::fprintf(stdout, "fix_dsink_test: all checks passed\n");
    return 0;
}
