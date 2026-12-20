// DSPARK-PARK: a conversation whose state is bigger than the RAM park cache goes to a file one time. A repeat of the same prefix copies nothing off the card.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "one_core.hpp"
#include "one_parked.hpp"
#include "one_park.hpp"

namespace sv = strata::one::serve;
namespace fs = std::filesystem;

static int g_fail = 0;
#define CK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL dspark_park_test:%d: %s\n", __LINE__, (msg)); ++g_fail; } else { std::fprintf(stdout, "ok   %s\n", (msg)); } } while (0)

struct BigState : sv::ParkedState {
    explicit BigState(size_t n) : d(n, 7) {}
    size_t bytes() const override { return d.size(); }
    bool serialize(std::vector<uint8_t>& out) const override { if (!ser_ok()) return false; out = d; return true; }
    std::unique_ptr<sv::ParkedState> clone() const override { return std::unique_ptr<sv::ParkedState>(new BigState(d.size())); }
    std::vector<uint8_t> d;
    static bool& ser_ok() { static bool v = true; return v; }
};

int main(int, char** argv) {
    const fs::path dir = fs::path(argv[1]) / "dspark_park_disk";
    fs::remove_all(dir);
    int park_calls = 0;
    size_t state_b = 2u << 20;   // 2 MiB: bigger than the 1 MiB RAM cache
    sv::ParkPort port;
    port.park_full_prefix = true;
    port.can_park = []() { return true; };
    port.layout_identity = []() { return std::string("stub"); };
    port.park = [&](int, int) -> std::unique_ptr<sv::ParkedState> { ++park_calls; return std::unique_ptr<sv::ParkedState>(new BigState(state_b)); };
    port.from_bytes = [](const uint8_t*, size_t n) -> std::unique_ptr<sv::ParkedState> { return std::unique_ptr<sv::ParkedState>(new BigState(n)); };
    port.unpark = [](int, int, sv::ParkedState&) { return true; };
    sv::ParkStore ps;
    sv::ParkConfig pc;
    pc.ram_bytes = 1 << 20;
    pc.min_tokens = 16;
    pc.dir = dir.string();
    pc.cap_bytes = 64ll << 20;
    pc.identity = []() { return std::string("t|"); };
    ps.start(port, pc, {}, nullptr);
    CK(ps.on() && ps.disk_on(), "store starts with RAM and disk");
    std::vector<int32_t> a(64);
    for (int i = 0; i < 64; ++i) a[(size_t)i] = 100 + i;
    ps.park_current(0, a);
    CK(park_calls == 1, "first park copies the state once");
    CK(ps.parked_count() == 0, "the oversize state is not in RAM");
    ps.park_current(0, a);
    CK(park_calls == 1, "repeat of the same prefix: no second copy off the card (oversize and on disk)");
    CK(!ps.has_prefix(a), "has_prefix keeps the old rule: a RAM store does not answer from a file");
    // a small state is still parked in RAM
    state_b = 64u << 10;
    std::vector<int32_t> b(32);
    for (int i = 0; i < 32; ++i) b[(size_t)i] = 900 + i;
    ps.park_current(0, b);
    CK(park_calls == 2 && ps.parked_count() == 1, "a short state still goes to RAM");
    // a prefix that the file does not cover still parks
    std::vector<int32_t> c(a);
    c.push_back(5);
    state_b = 2u << 20;
    ps.park_current(0, c);
    CK(park_calls == 3, "a different prefix is parked");
    // round 2, case 1: the park_slot form. Y80 on file, then cached Y80 with checkpoint Y40: the Y40 checkpoint must still park.
    {
        fs::remove_all(dir);
        park_calls = 0;
        sv::ParkStore q;
        state_b = 20u << 10;   // 20 KiB per token
        port.park = [&](int, int n) -> std::unique_ptr<sv::ParkedState> { ++park_calls; return std::unique_ptr<sv::ParkedState>(new BigState((size_t)n * state_b)); };
        q.start(port, pc, {}, nullptr);
        std::vector<int32_t> x(64), y(80);
        for (int i = 0; i < 64; ++i) x[(size_t)i] = 300 + i;
        for (int i = 0; i < 80; ++i) y[(size_t)i] = 500 + i;
        std::vector<int32_t> y40(y.begin(), y.begin() + 40);
        q.park_current(0, x);   // 64 tokens = 1.25 MiB: oversize
        q.park_current(0, y);   // oversize, to file
        const int before = park_calls;
        // park_slot form
        if (q.has_prefix(y) || q.park_current(0, y)) {} else q.park_current(0, y40);
        CK(park_calls == before + 1, "park_slot form: the repeat of Y80 copies nothing, the Y40 checkpoint copies once");
        CK(q.parked_count() == 1, "the Y40 checkpoint is in RAM");
    }
    // round 2, case 2: disk off (the DeepSeek default): a repeat of an oversize state copies nothing
    {
        park_calls = 0;
        sv::ParkStore q;
        sv::ParkConfig nd = pc;
        nd.dir.clear();
        q.start(port, nd, {}, nullptr);
        CK(q.on() && !q.disk_on(), "RAM only store");
        std::vector<int32_t> x(64);
        for (int i = 0; i < 64; ++i) x[(size_t)i] = 300 + i;
        q.park_current(0, x);
        q.park_current(0, x);
        CK(park_calls == 1, "disk off: the repeat of an oversize state copies nothing");
        std::vector<int32_t> s(20);
        for (int i = 0; i < 20; ++i) s[(size_t)i] = 700 + i;
        q.park_current(0, s);
        CK(park_calls == 2 && q.parked_count() == 1, "disk off: a short state still goes to RAM");
    }
    // round 3: the skip reads the measured size of the prefix, never a token count. A smaller state at a larger token count must park.
    {
        park_calls = 0;
        sv::ParkStore q;
        sv::ParkConfig nd = pc;
        nd.dir.clear();
        // the state size is set by the token count n of the call: n == 40 = big (2 MiB), any other n = small (16 KiB), whatever the tokens
        port.park = [&](int, int n) -> std::unique_ptr<sv::ParkedState> { ++park_calls; return std::unique_ptr<sv::ParkedState>(new BigState(n == 40 ? (2u << 20) : (16u << 10))); };
        q.start(port, nd, {}, nullptr);
        std::vector<int32_t> big(40), small(80);
        for (int i = 0; i < 40; ++i) big[(size_t)i] = 1000 + i;
        for (int i = 0; i < 80; ++i) small[(size_t)i] = 2000 + i;
        q.park_current(0, big);
        CK(q.parked_count() == 0 && q.oversize_skips() == 0, "round 3: the big state of 40 tokens is oversize and not in RAM");
        q.park_current(0, small);
        CK(park_calls == 2 && q.parked_count() == 1, "round 3: a smaller state at a larger token count is parked, not skipped");
        q.park_current(0, big);
        CK(park_calls == 2 && q.oversize_skips() == 1, "round 3: the repeat of the measured oversize prefix is skipped and counted");
    }
    // round 4 (DSPARK review minor 5): the log line, the oversize_keep eviction, and a disk layer whose file is not written.
    {
        std::FILE* lf = std::tmpfile();
        CK(lf != nullptr, "round 4: a log file opens");
        park_calls = 0;
        sv::ParkStore q;
        sv::ParkConfig nd = pc;
        nd.dir.clear();
        nd.oversize_keep = 2;
        port.park = [&](int, int) -> std::unique_ptr<sv::ParkedState> { ++park_calls; return std::unique_ptr<sv::ParkedState>(new BigState(2u << 20)); };
        q.start(port, nd, {}, lf);
        std::vector<int32_t> p1(20), p2(21), p3(22);
        for (int i = 0; i < 20; ++i) p1[(size_t)i] = 10 + i;
        for (int i = 0; i < 21; ++i) p2[(size_t)i] = 50 + i;
        for (int i = 0; i < 22; ++i) p3[(size_t)i] = 90 + i;
        q.park_current(0, p1);
        q.park_current(0, p2);
        q.park_current(0, p3);   // the list holds 2: p1 is out
        CK(park_calls == 3, "round 4: 3 different oversize prefixes are copied once each");
        q.park_current(0, p3);
        q.park_current(0, p2);
        CK(park_calls == 3 && q.oversize_skips() == 2, "round 4: the 2 newest prefixes are skipped");
        q.park_current(0, p1);
        CK(park_calls == 4 && q.oversize_skips() == 2, "round 4: the oldest prefix left the list: it is copied again");
        std::fflush(lf);
        std::rewind(lf);
        char line[512];
        int skip_lines = 0;
        while (std::fgets(line, sizeof line, lf) != nullptr) {
            if (std::strstr(line, "oversize skip 1:") != nullptr && std::strstr(line, "no disk layer") != nullptr) ++skip_lines;
            if (std::strstr(line, "oversize skip 2:") != nullptr) ++skip_lines;
        }
        CK(skip_lines == 2, "round 4: the log has the 2 oversize skip lines with the count");
        std::fclose(lf);
    }
    // round 5 (DSPARK round 2): the data row pair.park.oversize_keep enters ParkConfig through set_oversize_keep_row,
    // the one call of ds4_one_seam.hpp and one_main.cpp. A row value of 3 is not the store default 64.
    {
        sv::ParkConfig rc;
        CK(rc.oversize_keep == 64, "round 5: the store default is 64");
        rc.set_oversize_keep_row(0.0);
        CK(rc.oversize_keep == 64, "round 5: a row value 0 keeps the default");
        rc.set_oversize_keep_row(3.0);
        CK(rc.oversize_keep == 3, "round 5: a row value 3 sets oversize_keep to 3");
        park_calls = 0;
        sv::ParkStore q;
        sv::ParkConfig nd = pc;
        nd.dir.clear();
        nd.oversize_keep = rc.oversize_keep;
        port.park = [&](int, int) -> std::unique_ptr<sv::ParkedState> { ++park_calls; return std::unique_ptr<sv::ParkedState>(new BigState(2u << 20)); };
        q.start(port, nd, {}, nullptr);
        std::vector<int32_t> ps[4];
        for (int k = 0; k < 4; ++k) { ps[k].resize((size_t)(20 + k)); for (size_t i = 0; i < ps[k].size(); ++i) ps[k][i] = (int32_t)(1000 * (k + 1) + (int)i); }
        for (int k = 0; k < 4; ++k) q.park_current(0, ps[k]);   // 4 prefixes: with keep 3 the first is out
        CK(park_calls == 4, "round 5: 4 different oversize prefixes are copied once each");
        q.park_current(0, ps[3]);
        q.park_current(0, ps[2]);
        q.park_current(0, ps[1]);
        CK(park_calls == 4 && q.oversize_skips() == 3, "round 5: the 3 newest prefixes are skipped (keep 3)");
        q.park_current(0, ps[0]);
        CK(park_calls == 5 && q.oversize_skips() == 3, "round 5: the oldest prefix left the list of 3: it is copied again");
    }
    {
        fs::remove_all(dir);
        park_calls = 0;
        sv::ParkStore q;
        port.park = [&](int, int) -> std::unique_ptr<sv::ParkedState> { ++park_calls; return std::unique_ptr<sv::ParkedState>(new BigState(2u << 20)); };
        q.start(port, pc, {}, nullptr);
        CK(q.disk_on(), "round 4: the disk layer is on");
        BigState::ser_ok() = false;   // the file write fails
        std::vector<int32_t> x(64);
        for (int i = 0; i < 64; ++i) x[(size_t)i] = 400 + i;
        q.park_current(0, x);
        q.park_current(0, x);
        BigState::ser_ok() = true;
        CK(park_calls == 2 && q.oversize_skips() == 0, "round 4: the file was not written: the repeat is copied again, no skip");
    }
    // round 6 (DSPARK review minor, one_park.hpp prefix_hash comment): the sample that the comment names. 4096 prefixes of ONE length (24 tokens) that differ in 1 to 4 tokens
    // (12 bits of the number k, 3 bits in each of 4 positions). The list holds all 4096. First pass: each prefix is new, so no skip may happen (a skip = a false match of n, h1 and h2).
    // Second pass: each prefix is known, so each is skipped. This is a sample of near-equal prefixes. It does not prove that the 2 hashes never collide together.
    {
        const int N = 4096;
        park_calls = 0;
        sv::ParkStore q;
        sv::ParkConfig nd = pc;
        nd.dir.clear();
        nd.oversize_keep = (size_t)N;
        port.park = [&](int, int) -> std::unique_ptr<sv::ParkedState> { ++park_calls; return std::unique_ptr<sv::ParkedState>(new BigState(2u << 20)); };
        q.start(port, nd, {}, nullptr);
        CK(q.oversize_keep_cap() == (size_t)N, "round 6: the store keeps 4096 oversize prefixes");
        auto mk = [](int k) { std::vector<int32_t> v(24, 777); for (int j = 0; j < 4; ++j) v[(size_t)(5 + 6 * j)] = 100 + ((k >> (3 * j)) & 7); return v; };
        for (int k = 0; k < N; ++k) q.park_current(0, mk(k));
        CK(park_calls == N && q.oversize_skips() == 0, "round 6: 4096 different prefixes of one length: each is copied, no false skip");
        for (int k = 0; k < N; ++k) q.park_current(0, mk(k));
        CK(park_calls == N && q.oversize_skips() == (uint64_t)N, "round 6: the 4096 repeats are all skipped");
    }
    // round 7 (DSPARK round 3): the cap of the store after start is the row value (round 5 checked the config member only).
    {
        sv::ParkStore q;
        sv::ParkConfig nd = pc;
        nd.dir.clear();
        nd.set_oversize_keep_row(7.0);
        q.start(port, nd, {}, nullptr);
        CK(q.oversize_keep_cap() == 7, "round 7: ParkStore::start takes oversize_keep 7 from the config");
        sv::ParkStore q0;
        sv::ParkConfig d0 = pc;
        d0.dir.clear();
        q0.start(port, d0, {}, nullptr);
        CK(q0.oversize_keep_cap() == 64, "round 7: no row (the store default) gives 64");
    }
    fs::remove_all(dir);
    if (g_fail) { std::fprintf(stderr, "dspark_park_test: %d failed\n", g_fail); return 1; }
    return 0;
}
